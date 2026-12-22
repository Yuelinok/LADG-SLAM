"""Bound Gaussian appearance anchors; no images, geometry, or pose authority.

Anchors contain RAW SH DC and opacity-logit differences from an immutable
parent. Queries use original camera timestamps, not the residual MLP's UID
clock. Ordinary effective-DC mapping, sigmoid, visibility, and filtering remain
the Gaussian model's responsibility. This table is inference state, not a
replacement for the original measured training observations.
"""
from collections import OrderedDict
import copy
import hashlib
import math
import re

import torch


SCHEMA = 'monogs_temporal_appearance_v1'
_SHA = re.compile(r'^[0-9a-f]{64}$')


def _sha(value, name):
    if not isinstance(value, str) or not _SHA.fullmatch(value):
        raise ValueError(name + ' must be a lowercase SHA256')
    return value


def _integer(value, name):
    if type(value) is not int or value < 0:
        raise ValueError(name + ' must be a nonnegative integer')
    return value


def _positive(value, name, *, zero=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(name + ' must be finite')
    value = float(value)
    if not math.isfinite(value) or (value < 0 if zero else value <= 0):
        raise ValueError(name + ' must be finite and ' + ('nonnegative' if zero else 'positive'))
    return value


def _tensor_hash(tensor):
    tensor = tensor.detach().cpu().contiguous()
    digest = hashlib.sha256(str((str(tensor.dtype), tuple(tensor.shape))).encode())
    digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def _clone(value):
    if torch.is_tensor(value):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {key: _clone(child) for key, child in value.items()}
    if isinstance(value, list):
        return [_clone(child) for child in value]
    return copy.deepcopy(value)


def _array(value, shape, dtype, name):
    if not torch.is_tensor(value) or tuple(value.shape) != tuple(shape) or value.dtype != dtype:
        raise ValueError(name + ' has an invalid shape or dtype')
    if value.is_floating_point() and not bool(torch.isfinite(value).all()):
        raise ValueError(name + ' contains nonfinite values')
    return value.detach().cpu().clone()


def _model_binding(model, parent_sha256):
    dc, opacity = model._features_dc, model._opacity
    if (not torch.is_tensor(dc) or dc.ndim != 3 or tuple(dc.shape[1:]) != (1, 3)
            or not dc.is_floating_point() or opacity.dtype != dc.dtype):
        raise ValueError('Temporal appearance needs aligned floating raw DC/logit opacity')
    n = len(dc)
    _array(dc, (n, 1, 3), dc.dtype, 'base DC')
    _array(opacity, (n, 1), dc.dtype, 'base opacity')
    owners = model.dynamic_obj_ids
    if not torch.is_tensor(owners) or owners.dtype not in (torch.int32, torch.int64):
        raise ValueError('Ordered owner IDs must be int32 or int64')
    owners = _array(owners, (n,), owners.dtype, 'ordered owners')
    dynamic = _array(model.dygs, (n,), torch.bool, 'ordered dynamic flags')
    points = getattr(model, '_chunk_point_ids', None)
    if points is not None:
        points = _array(points, (n,), torch.int64, 'ordered point IDs')
    return dict(parent_sha256=_sha(parent_sha256, 'parent_sha256'), row_count=n,
                raw_dtype=str(dc.dtype), ordered_owner_ids=owners, ordered_dynamic=dynamic,
                ordered_point_ids=points, base_dc_sha256=_tensor_hash(dc),
                base_opacity_sha256=_tensor_hash(opacity))


def _equal_binding(expected, actual):
    if set(expected) != set(actual):
        raise ValueError('Temporal row binding fields differ')
    for key, value in expected.items():
        other = actual[key]
        equal = (torch.is_tensor(other) and value.dtype == other.dtype
                 and value.shape == other.shape and torch.equal(value, other)) if torch.is_tensor(value) else value == other
        if not equal:
            raise ValueError('Temporal parent/topology/base binding mismatch: ' + key)


class FrameTimeAxis:
    """Convert residual-MLP UID time to the original camera's elapsed seconds."""
    def __init__(self, frame_timestamps, time_scale):
        self.time_scale = _positive(time_scale, 'time_scale')
        if self.time_scale < 1:
            raise ValueError('time_scale must match the production clock clamp (>=1)')
        if not isinstance(frame_timestamps, dict) or not frame_timestamps:
            raise ValueError('Original frame timestamps are required')
        timestamps = {}
        for uid, timestamp in frame_timestamps.items():
            uid = _integer(uid, 'frame UID')
            if isinstance(timestamp, bool) or not isinstance(timestamp, (int, float)) or not math.isfinite(timestamp):
                raise ValueError('Original frame timestamp must be finite')
            timestamps[uid] = float(timestamp)
        self.uids = tuple(sorted(timestamps))
        self.timestamps = tuple(timestamps[uid] for uid in self.uids)
        if any(right <= left for left, right in zip(self.timestamps, self.timestamps[1:])):
            raise ValueError('Original timestamps must increase with frame UID')
        self.origin = self.timestamps[0]
        self.elapsed = {uid: timestamp-self.origin for uid, timestamp in zip(self.uids, self.timestamps)}

    def uid_from_active_time(self, active_time):
        if torch.is_tensor(active_time):
            if active_time.numel() != 1:
                raise ValueError('active_dynamic_time must be a scalar')
            active_time = float(active_time.detach().cpu())
        if isinstance(active_time, bool) or not isinstance(active_time, (int, float)) or not math.isfinite(active_time):
            raise ValueError('active_dynamic_time must be finite')
        uid_float = float(active_time)*self.time_scale
        uid = round(uid_float)
        # Accommodate a float32 UID/scale without accepting fractional views.
        if abs(uid_float-uid) > max(1e-5, abs(uid_float)*2e-7) or uid not in self.elapsed:
            raise ValueError('active_dynamic_time does not identify a known original frame UID')
        return uid

    def state_dict(self):
        return dict(time_scale=self.time_scale,
                    frame_uids=torch.tensor(self.uids, dtype=torch.int64),
                    original_timestamps=torch.tensor(self.timestamps, dtype=torch.float64))

    @classmethod
    def from_state_dict(cls, state):
        if not isinstance(state, dict) or set(state) != {'time_scale', 'frame_uids', 'original_timestamps'}:
            raise ValueError('Invalid temporal time-axis fields')
        uids, timestamps = state['frame_uids'], state['original_timestamps']
        if not torch.is_tensor(uids) or uids.ndim != 1 or not len(uids):
            raise ValueError('Invalid time-axis frame UIDs')
        uids = _array(uids, uids.shape, torch.int64, 'time-axis frame UIDs')
        timestamps = _array(timestamps, uids.shape, torch.float64, 'time-axis timestamps')
        uid_values = uids.tolist()
        if uid_values != sorted(set(uid_values)):
            raise ValueError('Time-axis frame UIDs must be unique and sorted')
        return cls(dict(zip(uid_values, timestamps.tolist())), state['time_scale'])


class TemporalAppearanceTable:
    """Immutable-parent, row-supported raw appearance anchors.

    ``support`` is independent of the target RGB residual (for example positive
    SAM contribution derivatives). ``*_updated`` records actual raw changes
    from this anchor's own optimization, separately for DC and opacity. A
    supported zero correction is valid; an unsupported unchanged zero is not.
    Without contribution support, updated rows provide a conservative fallback.
    """
    @classmethod
    def create(cls, model, *, parent_sha256, frame_timestamps, time_scale,
               max_gap_s=.6, edge_hold_s=.2):
        result = cls()
        result._binding = _model_binding(model, parent_sha256)
        result.axis = FrameTimeAxis(frame_timestamps, time_scale)
        result.max_gap_s = _positive(max_gap_s, 'max_gap_s')
        result.edge_hold_s = _positive(edge_hold_s, 'edge_hold_s', zero=True)
        if result.max_gap_s > .6 or result.edge_hold_s > .2:
            raise ValueError('Temporal appearance permits gap <=.6s and exterior hold <=.2s')
        result._anchors, result._cache, result._token = {}, OrderedDict(), None
        result.validate_model(model, expected_parent_sha256=parent_sha256)
        return result

    @property
    def parent_sha256(self):
        return self._binding['parent_sha256']

    def rows_for_object(self, object_id):
        object_id = _integer(object_id, 'object_id')
        return torch.nonzero(self._binding['ordered_dynamic'] &
            (self._binding['ordered_owner_ids'] == object_id), as_tuple=False).flatten()

    @staticmethod
    def _authority(authority, uid, object_id):
        if not isinstance(authority, dict):
            raise ValueError('Original measured-SAM authority receipt is required')
        required = dict(status='measured', mask_source='original_training_sam',
                        camera_uid=uid, object_id=object_id, predicted=False,
                        render_only_measurement=False, rejected=False)
        for key, value in required.items():
            if authority.get(key) != value or (isinstance(value, bool) and type(authority.get(key)) is not bool):
                raise ValueError('Illegal measured-SAM authority: ' + key)
            if type(value) is int and type(authority.get(key)) is not int:
                raise ValueError('Measured-SAM authority IDs must be integers')
        _sha(authority.get('sam_mask_sha256'), 'sam_mask_sha256')
        _sha(authority.get('backend_checkpoint_sha256'), 'backend_checkpoint_sha256')
        # A primitive receipt is intentional: no camera, mask, or evaluation-cache
        # object may be smuggled into the model via an authority field.
        if any(not isinstance(value, (str, int, float, bool, type(None))) for value in authority.values()):
            raise ValueError('Authority fields must be primitive metadata')
        if any(type(value) is float and not math.isfinite(value) for value in authority.values()):
            raise ValueError('Authority fields must be finite')
        return dict(authority)

    def add_anchor(self, uid, object_id, rows, dc_delta, opacity_delta, support,
                   dc_updated, opacity_updated, *, authority):
        uid, object_id = _integer(uid, 'uid'), _integer(object_id, 'object_id')
        if uid not in self.axis.elapsed:
            raise ValueError('Anchor UID is absent from the original timestamp axis')
        if (object_id, uid) in self._anchors:
            raise ValueError('Duplicate same-object time anchor')
        expected_rows = self.rows_for_object(object_id)
        if not len(expected_rows):
            raise ValueError('Anchor object has no owned dynamic rows')
        rows = _array(rows, expected_rows.shape, torch.int64, 'anchor rows')
        if not torch.equal(rows, expected_rows):
            raise ValueError('Anchor rows must equal the full ordered parent owner rows')
        n = len(rows)
        dtype = getattr(torch, self._binding['raw_dtype'].split('.')[-1])
        dc_delta = _array(dc_delta, (n, 1, 3), dtype, 'DC delta')
        opacity_delta = _array(opacity_delta, (n, 1), dtype, 'opacity delta')
        support = _array(support, (n,), torch.bool, 'support')
        dc_updated = _array(dc_updated, (n,), torch.bool, 'DC updated')
        opacity_updated = _array(opacity_updated, (n,), torch.bool, 'opacity updated')
        if not torch.equal(dc_updated, dc_delta.ne(0).flatten(1).any(1)):
            raise ValueError('DC updated must record actual per-row changes from the parent')
        if not torch.equal(opacity_updated, opacity_delta.ne(0).flatten(1).any(1)):
            raise ValueError('Opacity updated must record actual per-row changes from the parent')
        authority = self._authority(authority, uid, object_id)
        self._anchors[(object_id, uid)] = dict(uid=uid, object_id=object_id, rows=rows,
            dc_delta=dc_delta, opacity_delta=opacity_delta, support=support,
            dc_updated=dc_updated, opacity_updated=opacity_updated, authority=authority)
        self._cache.clear()

    @staticmethod
    def _model_token(model):
        values = []
        for name in ('_features_dc', '_opacity', 'dynamic_obj_ids', 'dygs', '_chunk_point_ids'):
            value = getattr(model, name, None)
            if value is None:
                values.append(None)
                continue
            try:
                version = value._version
            except RuntimeError:  # inference-mode tensors have no counter
                version = None
            values.append((id(value), value.data_ptr(), tuple(value.shape), str(value.dtype), str(value.device), version))
        config = getattr(model, 'config', None)
        values.append(repr(config.get('Training', {}).get('dynamic_residual_time_scale', 100.))
                      if isinstance(config, dict) else None)
        return tuple(values)

    def validate_model(self, model, *, expected_parent_sha256=None):
        if expected_parent_sha256 is not None and expected_parent_sha256 != self.parent_sha256:
            raise ValueError('Unexpected temporal parent checkpoint SHA')
        config = getattr(model, 'config', None)
        if isinstance(config, dict):
            configured = max(float(config.get('Training', {}).get('dynamic_residual_time_scale', 100.)), 1.)
            if not math.isfinite(configured) or configured != self.axis.time_scale:
                raise ValueError('Temporal time scale differs from the model residual-MLP clock')
        actual = _model_binding(model, self.parent_sha256)
        _equal_binding(self._binding, actual)
        self._token = self._model_token(model)
        self._cache.clear()
        return self

    def _check_model(self, model):
        # Tensor movement/copying may legitimately change identity; prove the
        # full binding again before using any previously derived device cache.
        current = self._model_token(model)
        unversioned = any(item is not None and item[-1] is None for item in current[:-1])
        if current != self._token or unversioned:
            self.validate_model(model)

    def _interpolate(self, records, query_s, kind):
        n = len(records[0]['rows'])
        values = torch.stack([item[kind + '_delta'] for item in records])
        valid = torch.stack([item['support'] | item[kind + '_updated'] for item in records])
        times = torch.tensor([self.axis.elapsed[item['uid']] for item in records], dtype=torch.float64)
        indices = torch.arange(len(records), dtype=torch.int64)[:, None].expand(-1, n)
        left = torch.where(valid & (times[:, None] <= query_s), indices, -1).max(0).values
        right = torch.where(valid & (times[:, None] >= query_s), indices, len(records)).min(0).values
        has_left, has_right = left >= 0, right < len(records)
        li, ri = left.clamp(0, len(records)-1), right.clamp(0, len(records)-1)
        columns = torch.arange(n)
        t_left, t_right = times[li], times[ri]
        gap = t_right-t_left
        # A few ulps of subtraction at KITTI's Unix epoch are handled in elapsed
        # seconds, without rounding timestamps or changing the gap convention.
        epsilon = 1e-7
        both = has_left & has_right & (gap <= self.max_gap_s+epsilon)
        exact = both & (li == ri)
        interpolate = both & ~exact
        hold_left = has_left & ~has_right & (query_s-t_left <= self.edge_hold_s+epsilon)
        hold_right = has_right & ~has_left & (t_right-query_s <= self.edge_hold_s+epsilon)
        result = torch.zeros_like(values[0])
        choose_left = exact | hold_left
        result[choose_left] = values[li[choose_left], columns[choose_left]]
        result[hold_right] = values[ri[hold_right], columns[hold_right]]
        if bool(interpolate.any()):
            weight = ((query_s-t_left[interpolate])/gap[interpolate]).to(values.dtype)[:, None, None]
            lv, rv = values[li[interpolate], columns[interpolate]], values[ri[interpolate], columns[interpolate]]
            if values.ndim == 3:  # opacity [anchors, rows, 1]
                weight = weight[:, :, 0]
            # A difference of opposite finite extremes can overflow even when
            # their convex combination is representable (e.g. +/-3e38 fp32).
            result[interpolate] = lv*(1-weight)+rv*weight
        if not bool(torch.isfinite(result).all()):
            raise ValueError('Temporal interpolation produced nonfinite raw deltas')
        modes = torch.zeros(n, dtype=torch.int8)
        modes[exact], modes[interpolate] = 1, 2
        modes[hold_left | hold_right] = 3
        return result, modes

    def deltas_at_uid(self, uid, *, device='cpu', dtype=None):
        """Derived compact deltas and per-parameter modes (0/base,1/anchor,2/lerp,3/hold)."""
        uid = _integer(uid, 'query UID')
        if uid not in self.axis.elapsed:
            raise ValueError('Unknown original query UID')
        dtype = dtype or getattr(torch, self._binding['raw_dtype'].split('.')[-1])
        key = (uid, str(device), str(dtype))
        if key not in self._cache:
            rows, dc, opacity, dc_modes, opacity_modes = [], [], [], [], []
            object_ids = sorted({key[0] for key in self._anchors})
            for object_id in object_ids:
                records = sorted((item for (owner, _), item in self._anchors.items() if owner == object_id), key=lambda item: item['uid'])
                d, dm = self._interpolate(records, self.axis.elapsed[uid], 'dc')
                o, om = self._interpolate(records, self.axis.elapsed[uid], 'opacity')
                rows.append(records[0]['rows'])
                dc.append(d)
                opacity.append(o)
                dc_modes.append(dm)
                opacity_modes.append(om)
            if rows:
                value = dict(rows=torch.cat(rows).to(device=device), dc_delta=torch.cat(dc).to(device=device, dtype=dtype),
                    opacity_delta=torch.cat(opacity).to(device=device, dtype=dtype),
                    dc_mode=torch.cat(dc_modes).to(device=device), opacity_mode=torch.cat(opacity_modes).to(device=device))
            else:
                value = dict(rows=torch.empty(0, dtype=torch.int64, device=device),
                    dc_delta=torch.empty((0, 1, 3), dtype=dtype, device=device),
                    opacity_delta=torch.empty((0, 1), dtype=dtype, device=device),
                    dc_mode=torch.empty(0, dtype=torch.int8, device=device), opacity_mode=torch.empty(0, dtype=torch.int8, device=device))
            self._cache[key] = value
            # Features/opacity reuse the same frame. Bound memory across full
            # sequence export instead of retaining one full GPU table per UID.
            while len(self._cache) > 4:
                self._cache.popitem(last=False)
        else:
            self._cache.move_to_end(key)
        # Callers cannot mutate the cache or persistent anchor arrays through
        # this public diagnostics API. raw_at uses this owned temporary only.
        return {name: value.clone() for name, value in self._cache[key].items()}

    def raw_at(self, model, active_time):
        self._check_model(model)
        if active_time is None:
            raise ValueError('Enabled temporal appearance requires an explicit original-frame time')
        uid = self.axis.uid_from_active_time(active_time)
        dc, opacity = model._features_dc, model._opacity
        value = self.deltas_at_uid(uid, device=dc.device, dtype=dc.dtype)
        rows = value['rows']
        if not len(rows):
            return dc, opacity
        # Index-copy only changing rows: static/unowned/fallback rows preserve
        # their bytes, including signed zero. The immutable base is never written.
        dc_changed = value['dc_delta'].ne(0).flatten(1).any(1)
        op_changed = value['opacity_delta'].ne(0).flatten(1).any(1)
        out_dc, out_opacity = dc, opacity
        if bool(dc_changed.any()):
            selected = rows[dc_changed]
            changed = dc.index_select(0, selected)+value['dc_delta'][dc_changed]
            if not bool(torch.isfinite(changed).all()):
                raise ValueError('Temporal base plus DC delta is nonfinite')
            out_dc = dc.index_copy(0, selected, changed)
        if bool(op_changed.any()):
            selected = rows[op_changed]
            changed = opacity.index_select(0, selected)+value['opacity_delta'][op_changed]
            if not bool(torch.isfinite(changed).all()):
                raise ValueError('Temporal base plus opacity delta is nonfinite')
            out_opacity = opacity.index_copy(0, selected, changed)
        return out_dc, out_opacity

    def install(self, model):
        self.validate_model(model)
        model._temporal_appearance = self
        return self

    def state_dict(self):
        return dict(schema=SCHEMA, binding=_clone(self._binding), time_axis=self.axis.state_dict(),
            max_gap_s=self.max_gap_s, edge_hold_s=self.edge_hold_s,
            evidence_policy='per_parameter_original_sam_support_or_actual_raw_update',
            anchors=[_clone(self._anchors[key]) for key in sorted(self._anchors)])

    def __getstate__(self):
        # Multiprocessing/deepcopy must not transfer a renderer's derived device
        # buffers or retain tensor identities from another model process.
        return self.state_dict()

    def __setstate__(self, state):
        # Class pickle/deepcopy is not the public checkpoint protocol. Rebuild
        # through from_state_dict when a concrete model is available. The model
        # rows are deliberately absent here, and raw_at rebinds before use.
        self._binding = _clone(state['binding'])
        self.axis = FrameTimeAxis.from_state_dict(state['time_axis'])
        self.max_gap_s, self.edge_hold_s = state['max_gap_s'], state['edge_hold_s']
        self._anchors = {(item['object_id'], item['uid']): _clone(item) for item in state['anchors']}
        self._cache, self._token = OrderedDict(), None

    @classmethod
    def from_state_dict(cls, state, model, *, expected_parent_sha256=None):
        required = {'schema', 'binding', 'time_axis', 'max_gap_s', 'edge_hold_s', 'evidence_policy', 'anchors'}
        if not isinstance(state, dict) or set(state) != required or state.get('schema') != SCHEMA:
            raise ValueError('Invalid temporal appearance state/schema')
        if state['evidence_policy'] != 'per_parameter_original_sam_support_or_actual_raw_update':
            raise ValueError('Unknown temporal appearance evidence policy')
        binding = state['binding']
        if not isinstance(binding, dict):
            raise ValueError('Invalid temporal parent binding')
        parent = binding.get('parent_sha256')
        if expected_parent_sha256 is not None and parent != expected_parent_sha256:
            raise ValueError('Unexpected temporal parent checkpoint SHA')
        axis = FrameTimeAxis.from_state_dict(state['time_axis'])
        result = cls.create(model, parent_sha256=parent,
            frame_timestamps=dict(zip(axis.uids, axis.timestamps)), time_scale=axis.time_scale,
            max_gap_s=state['max_gap_s'], edge_hold_s=state['edge_hold_s'])
        _equal_binding(binding, result._binding)
        if not isinstance(state['anchors'], list):
            raise ValueError('Temporal anchors must be a list')
        fields = {'uid', 'object_id', 'rows', 'dc_delta', 'opacity_delta', 'support', 'dc_updated', 'opacity_updated', 'authority'}
        for item in state['anchors']:
            if not isinstance(item, dict) or set(item) != fields:
                raise ValueError('Invalid temporal anchor fields')
            result.add_anchor(**item)
        return result


def validate_temporal_appearance(model, *, expected_parent_sha256=None):
    table = getattr(model, '_temporal_appearance', None)
    if table is None:
        return None
    if not isinstance(table, TemporalAppearanceTable):
        raise ValueError('Enabled temporal appearance must be a validated table')
    return table.validate_model(model, expected_parent_sha256=expected_parent_sha256)


def raw_temporal_appearance(model):
    """The disabled path preserves original tensor objects and performs no work."""
    table = getattr(model, '_temporal_appearance', None)
    if table is None:
        return model._features_dc, model._opacity
    if not isinstance(table, TemporalAppearanceTable):
        raise ValueError('Enabled temporal appearance must be a validated table')
    return table.raw_at(model, getattr(model, 'active_dynamic_time', None))
