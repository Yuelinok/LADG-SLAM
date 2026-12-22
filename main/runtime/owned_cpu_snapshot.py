"""Explicit immutable epoch for the audited frontend-owned CPU Gaussian clone.

Writers: FrontEnd replaces its map only in sync_backend; invalidate BEFORE that
move, then certify AFTER all sync/world processing. Backend geometry writers
live in a separate process and publish independent snapshots. Frontend static
consumers only read these four arrays; inference/GUI/periodic work copies/gathers.
No raw storage is published to an IPC writer. Caller must invalidate before any
new writer introduced later. Arbitrary external .numpy/.data writes to private
internal storage without invalidation are outside this explicit contract.

This module does NOT import GaussianModel/native/CUDA. It recognizes the class
already loaded by the application and returns None for unknown representations.
"""
import os
import sys
import threading

import torch

ATTRIBUTE = '_owned_cpu_gaussian_snapshot'
FIELDS = ('_xyz', '_scaling', 'unique_kfIDs', 'dygs')
INTEGER_DTYPES = (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64)
STRICT_OPTION = 'owned_cpu_snapshot_strict_debug'


def _known_type():
    module = sys.modules.get('gaussian_splatting.scene.gaussian_model')
    return getattr(module, 'GaussianModel', None) if module is not None else None


def _raw(model):
    return tuple(getattr(model, k, None) for k in FIELDS)


def _metadata(t):
    return (type(t), str(t.dtype), tuple(t.shape), tuple(t.stride()),
            t.storage_offset(), t.device.type, t.device.index, t.data_ptr(),
            t._base is None, t.is_shared(), t.requires_grad)


def _valid_arrays(values):
    if not all(type(t) is torch.Tensor for t in values):
        return False
    if not all(t.device.type == 'cpu' and t.layout == torch.strided
               and t.is_contiguous() and t._base is None and not t.is_shared()
               and not t.requires_grad and t.storage_offset() == 0 for t in values):
        return False
    x, scale, ids, dynamic = values
    n = len(x) if x.ndim else -1
    return (x.dtype == torch.float32 and x.shape == (n, 3)
            and scale.dtype == torch.float32 and scale.shape == (n, 3)
            and ids.dtype in INTEGER_DTYPES and ids.shape == (n,)
            and dynamic.dtype == torch.bool and dynamic.shape == (n,))


def _world(owner, model):
    a, b = getattr(owner, '_loop_pose_version', 0), getattr(model, 'loop_map_version', 0)
    if type(a) is not int or type(b) is not int:
        raise ValueError('unknown world version')
    return a, b


def _getter_token(model):
    cls = type(model)
    # Bind the actual class getter implementations, not only data pointers.
    names = ('get_xyz', '_dynamic_xyz', 'get_scaling')
    return tuple(getattr(cls, name, None) for name in names)


def _controlled(owner, model):
    cfg = owner.config.get('Training', {})
    return (type(model) is _known_type() and model is owner.gaussians
            and not cfg.get('use_dynamic_gaussians', False)
            and not cfg.get('use_gaussian_chunk_cache', False)
            and getattr(model, 'active_dynamic_obj_poses', None) is None
            and getattr(model, 'scaling_activation', None) is torch.exp
            and torch.get_num_threads() == 1)


def invalidate_owned_cpu_snapshot(owner, reason='writer'):
    """Call before any map replacement/in-place/world writer; O(1), no scan."""
    previous = getattr(owner, ATTRIBUTE, None)
    serial = (previous.get('serial', 0) if type(previous) is dict else 0) + 1
    setattr(owner, ATTRIBUTE, dict(serial=serial, certificate=None, reason=str(reason)))


def before_owned_cpu_snapshot_move(model):
    """Retain original tensor refs across the original recursive CPU clone."""
    if type(model) is not _known_type():
        return None
    return _raw(model)


def certify_owned_cpu_snapshot_after_sync(owner, previous):
    """Certify new nonshared storage AFTER normal sync and world transactions.

    This is an ownership assertion with verified clone boundaries + audited
    writers, not a claim that Tensor pointer/version detects arbitrary writes.
    Strict debug additionally owns/checks byte snapshots of all four arrays.
    """
    state = getattr(owner, ATTRIBUTE, None)
    if type(state) is not dict:
        invalidate_owned_cpu_snapshot(owner, 'certify_without_prior_marker')
        state = getattr(owner, ATTRIBUTE)
    state['certificate'] = None
    try:
        model = owner.gaussians
        if not _controlled(owner, model) or previous is None or len(previous) != len(FIELDS):
            return False
        raw = _raw(model)
        if not _valid_arrays(raw):
            return False
        for old, new in zip(previous, raw):
            if (not torch.is_tensor(old) or old is new
                    or (new.numel() and old.data_ptr() == new.data_ptr())):
                return False
        # The supported static get_xyz path must expose exactly the owned raw
        # geometry. Its class getter tokens and dynamic state are later checked.
        xyz = model.get_xyz
        if (not torch.is_tensor(xyz) or _metadata(xyz) != _metadata(raw[0])
                or xyz.data_ptr() != raw[0].data_ptr()):
            return False
        epoch = owner._frontend_gaussian_sync_version
        if type(epoch) is not int or epoch < 1:
            return False
        strict = owner.config['Training'].get(STRICT_OPTION, False) is True
        immutable = ('owned_cpu_gaussian_v1', os.getpid(), threading.get_ident(),
                     state['serial'], epoch, _world(owner, model), id(model),
                     tuple((id(t), t.data_ptr(), t._version, _metadata(t)) for t in raw))
        state['certificate'] = dict(model=model, raw=raw, token=immutable,
            metadata=tuple(_metadata(t) for t in raw), versions=tuple(t._version for t in raw),
            world=_world(owner, model), getters=_getter_token(model),
            pid=os.getpid(), thread=threading.get_ident(), epoch=epoch,
            strict=strict, strict_values=tuple(t.clone() for t in raw) if strict else None)
        state['reason'] = 'certified_owned_cpu_clone_static_readers'
        return True
    except (AttributeError, ValueError, TypeError, RuntimeError):
        state['reason'] = 'unsupported_ownership_or_representation'
        return False


def owned_cpu_snapshot_epoch(owner, model):
    """Return immutable tuple or None. Normal mode is metadata-only/O(1).

    The tuple is usable as part of a complete consumer selection key. It does
    not certify external masks, camera poses, config or arbitrary other tensors.
    Consumers must bind those separately and shadow their own cached results.
    """
    state = getattr(owner, ATTRIBUTE, None)
    cert = state.get('certificate') if type(state) is dict else None
    if cert is None:
        return None
    try:
        raw = _raw(model)
        valid = (_controlled(owner, model) and cert['model'] is model
            and cert['pid'] == os.getpid() and cert['thread'] == threading.get_ident()
            and cert['epoch'] == owner._frontend_gaussian_sync_version
            and cert['world'] == _world(owner, model)
            and cert['getters'] == _getter_token(model)
            and all(a is b for a, b in zip(raw, cert['raw']))
            and cert['metadata'] == tuple(_metadata(t) for t in raw)
            and cert['versions'] == tuple(t._version for t in raw)
            and cert['strict'] == (owner.config['Training'].get(STRICT_OPTION, False) is True))
        if not valid:
            invalidate_owned_cpu_snapshot(owner, 'ownership_world_or_known_mutation_changed')
            return None
        if cert['strict'] and not all(torch.equal(a.view(torch.uint8), b.view(torch.uint8))
                                      for a, b in zip(raw, cert['strict_values'])):
            invalidate_owned_cpu_snapshot(owner, 'STRICT_DEBUG_INPUT_BYTES_CHANGED')
            print('OwnedCPUSnapshotInvalid strict_debug_input_bytes_changed', flush=True)
            return None
        return cert['token']
    except (AttributeError, ValueError, TypeError, RuntimeError):
        invalidate_owned_cpu_snapshot(owner, 'unknown_metadata_or_mutation_version')
        return None
