"""Fast exact static candidates under the audited owned immutable CPU epoch.

Cache mask/XYZ remain private read-only storage: the complete audited frontend
method never mutates them and returns a copied NumPy array. New writers must
invalidate the shared epoch. Arbitrary private .data/NumPy writes without that
contract are unsupported in normal mode; shared strict debug detects them.
"""
import json
import math
import struct
import sys
from types import MethodType
import torch
from main.runtime.owned_cpu_snapshot import owned_cpu_snapshot_epoch

OPTION='use_lio_static_candidate_cache'
ATTRIBUTE='_lio_static_candidate_cache'
MAX_BYTES=128*1024*1024
SHADOW_FIRST_HITS=3
READ_METHODS=('_lio_local_map_points','_lio_scan_to_map_history_ids',
              '_world_points_non_ground_mask',
              '_world_points_above_lidar_ground_mask','_sample_mask_torch')


def _state(owner):
    value=getattr(owner,ATTRIBUTE,None)
    if value is None:
        value=dict(entry=None,disabled_epoch=None,shadows_left=SHADOW_FIRST_HITS,
            stats=dict(calls=0,hit=0,miss=0,bypass=0,shadow_checks=0,
                       shadow_failures=0,entry_bytes=0))
        setattr(owner,ATTRIBUTE,value)
    return value


def _record(owner,state,event,reason,force=False):
    s=state['stats'];s['calls']+=1;s[event]+=1
    s['entry_bytes']=state['entry']['bytes'] if state['entry'] is not None else 0
    if force or s['calls']==1 or s['calls']%100==0:
        print('LIOStaticCandidateCache '+json.dumps(dict(s,
            frame=int(getattr(owner,'_lio_local_map_query_frame_uid',-1)),
            reason=reason,fast_immutable_epoch=True),separators=(',',':')),flush=True)


def _context(owner):
    cfg=owner.config['Training']
    cls=getattr(sys.modules.get('utils.slam_frontend'),'FrontEnd',None)
    if (type(owner) is not cls or cfg.get(OPTION,False) is not True
            or cfg.get('lio_debug',True) or cfg.get('lio_scan_to_map_history_debug',True)):
        raise ValueError('unknown frontend or diagnostic context')
    methods=[]
    for name in READ_METHODS:
        current=getattr(owner,name)
        current=current.__func__ if isinstance(current,MethodType) else current
        expected=getattr(cls,name)
        if current is not expected:
            raise ValueError('unknown candidate consumer or history callback')
        methods.append(current)
    if type(owner.current_window) not in (list,tuple) or type(owner.kf_indices) not in (list,tuple):
        raise ValueError('unknown ownership containers')
    return cfg,tuple(methods)


def _bits_equal(a,b):
    return (a.dtype==b.dtype and a.shape==b.shape and a.stride()==b.stride()
            and torch.equal(a.view(torch.uint8),b.view(torch.uint8)))


def _disabled(owner,state,epoch,reason):
    state['entry']=None;state['disabled_epoch']=epoch
    state['stats']['shadow_failures']+=1
    _record(owner,state,'bypass',reason,force=True)
    return None



def _freeze(value):
    if value is None or type(value) in (str, bool, int):
        return (type(value).__name__, value)
    if type(value) is float:
        if not math.isfinite(value):
            raise ValueError('nonfinite selection configuration')
        return ('float64', struct.pack('=d', value))
    if type(value) in (list, tuple):
        return (type(value).__name__, tuple(_freeze(x) for x in value))
    if type(value) is dict and all(type(k) is str for k in value):
        return ('dict', tuple((k, _freeze(v)) for k, v in sorted(value.items())))
    raise ValueError('unknown mutable selection configuration')

def _selection(owner, x, ids, dynamic, history_ids):
    """Pure transcription of original pre-ground operations, same order/dtypes."""
    cfg = owner.config['Training']
    mask = torch.ones((x.shape[0],), dtype=torch.bool, device=x.device)
    if history_ids is not None:
        if cfg.get('use_lio_history_membership_lut', False):
            from main.lio.lio_history_membership import history_membership
            mask &= history_membership(ids, history_ids)
        else:
            allowed = torch.as_tensor(history_ids, device=ids.device, dtype=ids.dtype)
            mask &= torch.isin(ids, allowed)
    if cfg.get('lio_local_map_static_only', True):
        mask = torch.logical_and(mask, ~dynamic.to(device=x.device))
    box = bool(cfg.get('use_lio_local_map_box', False))
    front = cfg.get('use_lio_local_map_front_only', False)
    radius = cfg.get('use_lio_local_map_recent_kf_radius', False)
    recent = int(cfg.get('lio_local_map_recent_kf', 8)); recent_ids = []
    if len(owner.current_window) > 0:
        if recent == -1:
            recent_ids = [min(owner.current_window)]
        elif recent > 0:
            sorted_recent_ids = sorted(owner.current_window, reverse=True)
            if recent == 1:
                requested_rank = int(cfg.get('lio_local_map_recent_kf_id', 1))
                requested_rank = max(1, requested_rank)
                selected_idx = min(requested_rank - 1, len(sorted_recent_ids) - 1)
                recent_ids = [sorted_recent_ids[selected_idx]]
            else:
                recent_ids = sorted_recent_ids[:recent]
    if recent_ids and not box and not front and not radius:
        recent_mask = torch.zeros_like(mask)
        for uid in recent_ids:
            recent_mask = torch.logical_or(recent_mask, ids == int(uid))
        mask = torch.logical_and(mask, recent_mask)
    return (mask, x[mask], ids, recent_ids, box, front, radius)

def lookup(owner,gaussian_xyz):
    state=_state(owner)
    try:
        epoch=owned_cpu_snapshot_epoch(owner,owner.gaussians)
        if epoch is None or state['disabled_epoch']==epoch:
            state['entry']=None
            _record(owner,state,'bypass','uncertified_or_disabled_epoch');return None
        cfg,methods=_context(owner)
        raw=(owner.gaussians._xyz,owner.gaussians.unique_kfIDs,owner.gaussians.dygs)
        if (gaussian_xyz.data_ptr()!=raw[0].data_ptr()
                or gaussian_xyz.shape!=raw[0].shape or gaussian_xyz.dtype!=raw[0].dtype):
            raise ValueError('derived geometry')
        history_ids=owner._lio_scan_to_map_history_ids()
        key=(epoch,_freeze(cfg),_freeze(history_ids),_freeze(owner.current_window),
             _freeze(owner.kf_indices),methods)
        entry=state['entry']
        if entry is not None and entry['key']==key:
            result=entry['result']
            if entry['versions']!=(result[0]._version,result[1]._version):
                return _disabled(owner,state,epoch,'READ_ONLY_RESULT_MUTATED_DISABLED_EPOCH')
            shadow=((state['shadows_left']>0 and not entry['shadowed'])
                    or (state['stats']['calls']+1)%100==0)
            if shadow:
                reference=_selection(owner,*raw,history_ids)
                state['stats']['shadow_checks']+=1
                if not entry['shadowed'] and state['shadows_left']>0:
                    state['shadows_left']-=1
                entry['shadowed']=True
                if not (_bits_equal(reference[0],result[0]) and _bits_equal(reference[1],result[1])):
                    return _disabled(owner,state,epoch,'SHADOW_MISMATCH_DISABLED_EPOCH')
            _record(owner,state,'hit','certified_immutable_epoch_and_full_selection_key')
            return (result[0],result[1],raw[1],list(result[3]),result[4],result[5],result[6])
        state['entry']=None
        if raw[0].numel()*raw[0].element_size()+len(raw[0])>MAX_BYTES:
            _record(owner,state,'bypass','capacity');return None
        result=_selection(owner,*raw,history_ids)
        size=result[0].numel()*result[0].element_size()+result[1].numel()*result[1].element_size()
        if (size>MAX_BYTES or result[0]._base is not None or result[1]._base is not None
                or result[0].is_shared() or result[1].is_shared()):
            _record(owner,state,'bypass','unknown_result_ownership_or_capacity');return None
        cached=(result[0],result[1],None,list(result[3]),result[4],result[5],result[6])
        state['entry']=dict(key=key,result=cached,bytes=size,
            versions=(result[0]._version,result[1]._version),shadowed=False)
        _record(owner,state,'miss','new_owned_epoch_or_selection')
        return result
    except (AttributeError,TypeError,ValueError,RuntimeError,OverflowError):
        state['entry']=None
        _record(owner,state,'bypass','invalid_or_unknown_context')
        return None
