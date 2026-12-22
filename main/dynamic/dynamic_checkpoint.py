"""Versioned dynamic scene state and explicit-time, world-baked PLY exports.

Checkpoints contain CPU tensors and primitive containers, never live models,
modules, optimizers, camera objects or CUDA/storage-cache handles. They restore
the dynamic map and optional optimizers, not an entire SLAM process or dataset.
"""
import copy
import inspect
import json
import math
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import weakref
from collections.abc import Mapping

import numpy as np
import torch
from torch import nn

from main.mapping.gaussian_chunk_cache import PARAMETERS, ROW_ATTRS, CPU_ATTRS
from utils.config_utils import upgrade_mapping_keys


SCHEMA_VERSION = 1
FORMAT = 'monogs_dynamic_scene'
_MODEL_FIELDS = (
    'max_sh_degree', 'active_sh_degree', 'isotropic', 'spatial_lr_scale', 'percent_dense',
    'loop_map_version', 'active_dynamic_obj_poses', 'active_dynamic_time',
    '_chunk_next_id', 'split_xyz_optimizer', 'use_sparse_gaussian_adam',
    'lr_init', 'lr_final', 'lr_delay_mult', 'max_steps',
    '_dynamic_recovery_started', '_dynamic_recovery_latest_real_uid',
    '_training_frozen_dynamic_obj_ids', '_recovery_render_only_obj_ids',
    '_final_vehicle_recovery',
)
_RUNTIME_FIELDS = ('dynamic_objects', 'dynamic_track_to_obj', 'next_dynamic_obj_id',
                   'current_window', '_dynamic_pose_sync_pending', 'loop_map_version')
_CAMERA_FIELDS = ('uid', 'timestamp', 'R', 'T', 'R_gt', 'T_gt', 'projection_matrix',
    'fx', 'fy', 'cx', 'cy', 'FoVx', 'FoVy', 'image_width', 'image_height',
    'exposure_a', 'exposure_b', 'dynamic_obj_poses', 'dynamic_boxes3d', 'render_only_dynamic_obj_ids',
    '_dynamic_objects_resolved', '_dynamic_pose_uid', '_dynamic_pose_frame_time',
    '_dynamic_pose_loop_version', 'loop_pose_version', '_dynamic_pose_quality_stats',
    '_dynamic_pose_camera_to_world', '_dynamic_eval_observations')


def _encode(value):
    if torch.is_tensor(value):
        return value.detach().to(device='cpu', copy=True)
    if isinstance(value, np.ndarray):
        if value.dtype.hasobject:
            raise TypeError('Object numpy arrays are not valid checkpoint state')
        array = np.ascontiguousarray(value)
        return {'__monogs_type__': 'numpy', 'dtype': array.dtype.str,
                'shape': list(array.shape), 'bytes': torch.from_numpy(np.frombuffer(array.tobytes(), np.uint8).copy())}
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Mapping):
        return {key: _encode(child) for key, child in value.items()}
    if isinstance(value, (set, frozenset)):
        return {'__monogs_type__': 'frozenset' if isinstance(value, frozenset) else 'set',
                'values': [_encode(child) for child in sorted(value)]}
    if isinstance(value, tuple):
        return tuple(_encode(child) for child in value)
    if isinstance(value, list):
        return [_encode(child) for child in value]
    if value is None or isinstance(value, (str, bytes, int, float, bool)):
        return value
    raise TypeError('Unsupported checkpoint state: ' + type(value).__name__)


def _decode(value):
    if isinstance(value, dict):
        tag = value.get('__monogs_type__')
        if tag == 'numpy':
            data = value['bytes'].contiguous().numpy().tobytes()
            dtype, shape = np.dtype(value['dtype']), tuple(value['shape'])
            if dtype.hasobject or len(data) != int(np.prod(shape)) * dtype.itemsize:
                raise ValueError('Invalid numpy checkpoint state')
            return np.frombuffer(data, dtype=dtype).copy().reshape(shape)
        if tag in ('set', 'frozenset'):
            return (frozenset if tag == 'frozenset' else set)(_decode(child) for child in value['values'])
        return {key: _decode(child) for key, child in value.items()}
    if isinstance(value, tuple):
        return tuple(_decode(child) for child in value)
    if isinstance(value, list):
        return [_decode(child) for child in value]
    return value


def _network_state(network):
    if network is None:
        return None
    linear = [layer for layer in getattr(network, 'net', ()) if isinstance(layer, nn.Linear)]
    if len(linear) < 2 or linear[0].in_features != 5 or linear[-1].out_features != 3:
        raise ValueError('Checkpoint supports DynamicResidualMLP architecture only')
    return dict(architecture='DynamicResidualMLP', hidden_dim=linear[0].out_features,
                num_layers=len(linear)-1, max_residual=float(network.max_residual),
                obj_id_scale=float(network.obj_id_scale), state_dict=_encode(network.state_dict()),
                requires_grad={key: parameter.requires_grad for key, parameter in network.named_parameters()},
                training=bool(network.training))


def _restore_network(state, device, template=None):
    if state is None:
        return None
    if state.get('architecture') != 'DynamicResidualMLP':
        raise ValueError('Unsupported checkpoint network architecture')
    if template is None:
        from gaussian_splatting.scene.gaussian_model import DynamicResidualMLP
        network = DynamicResidualMLP(**{key: state[key] for key in
            ('hidden_dim', 'num_layers', 'max_residual', 'obj_id_scale')})
    else:
        network = copy.deepcopy(template).cpu()
    floating = next((value for value in state['state_dict'].values()
                     if torch.is_tensor(value) and value.is_floating_point()), None)
    if floating is not None:
        network = network.to(dtype=floating.dtype)
    network.load_state_dict(state['state_dict'], strict=True)
    network.max_residual, network.obj_id_scale = state['max_residual'], state['obj_id_scale']
    for key, parameter in network.named_parameters():
        parameter.requires_grad_(bool(state['requires_grad'][key]))
    return network.to(device).train(state['training'])


def _row_parts(model):
    cache = getattr(model, '_chunk_cache', None)
    resident = {name: _encode(getattr(model, name)) for name in ROW_ATTRS
                if torch.is_tensor(getattr(model, name, None))}
    count = len(model._xyz)
    for name, value in resident.items():
        if value.ndim == 0 or len(value) != count:
            raise ValueError('Checkpoint row alignment error: ' + name)
    cold = [] if cache is None else [(key, _encode(value)) for key, value in sorted(cache.cold.items())]
    return resident, cold


def _merge_rows(resident, cold):
    parts = [resident] + [part for _, part in cold]
    names = set().union(*(set(part).intersection(ROW_ATTRS) for part in parts))
    rows = {}
    for name in names:
        example = next(part[name] for part in parts if name in part)
        values = []
        for part in parts:
            count = len(part['_xyz'])
            value = part.get(name)
            if value is None:
                # Only a row with no learned/cached value gets its neutral
                # default. Existing values are never truncated or discarded.
                default = -1 if name in ('dynamic_obj_ids', 'unique_kfIDs') else 0
                value = torch.full((count,) + example.shape[1:], default, dtype=example.dtype)
            if value.shape != (count,) + example.shape[1:] or value.dtype != example.dtype:
                raise ValueError('Cold checkpoint row schema mismatch: ' + name)
            values.append(value)
        rows[name] = values[0] if len(values) == 1 else torch.cat(values)
    return rows


def _optimizer_state(optimizer, model, cold):
    if optimizer is None:
        return None
    kind = type(optimizer).__name__
    if kind not in ('SparseGaussianAdam', 'Adam'):
        raise ValueError('Unsupported checkpoint optimizer: ' + kind)
    bindings = {id(getattr(model, name, None)): name for name in PARAMETERS.values()}
    network = getattr(model, 'dynamic_residual_mlp', None)
    if network is not None:
        bindings.update({id(parameter): 'mlp/' + key for key, parameter in network.named_parameters()})
    groups, states = [], {}
    for group in optimizer.param_groups:
        names = []
        for parameter in group['params']:
            name = bindings.get(id(parameter))
            if name is None:
                raise ValueError('Optimizer parameter is not a persisted Gaussian/MLP binding')
            names.append(name)
            state = _encode(optimizer.state.get(parameter, {}))
            if name in PARAMETERS.values() and cold:
                prefix = 'optim/' + str(group.get('name', '')) + '/'
                row_keys = {key[len(prefix):] for _, part in cold for key in part if key.startswith(prefix)}
                row_keys.update(key for key, value in state.items() if torch.is_tensor(value)
                                and value.ndim and len(value) == len(parameter))
                if row_keys and 'step' not in state:
                    raise ValueError('Cold optimizer buffers have no recoverable scalar clock')
                for key in row_keys:
                    example = state.get(key)
                    if example is None:
                        example = next(part[prefix+key] for _, part in cold if prefix+key in part)
                    values = [state.get(key, torch.zeros((len(parameter),) + example.shape[1:], dtype=example.dtype))]
                    for _, part in cold:
                        values.append(part.get(prefix+key, torch.zeros((len(part['_xyz']),) + example.shape[1:], dtype=example.dtype)))
                    state[key] = torch.cat(values)
            states[name] = state
        groups.append(dict(options=_encode({key: value for key, value in group.items() if key != 'params'}),
                           parameters=names))
    return dict(kind=kind, defaults=_encode(optimizer.defaults), groups=groups, state=states,
                exact_cuda=bool(getattr(optimizer, '_exact_cuda', False)))


def _payload(model, backend=None, cameras=None, *, optimizers=True):
    resident, cold = _row_parts(model)
    state = dict(format=FORMAT, schema_version=SCHEMA_VERSION,
        scope='dynamic map and optional optimizer state; not complete SLAM resume',
        config=_encode(getattr(model, 'config', {}) or {}),
        rows=_merge_rows(resident, cold), row_requires_grad={name: bool(getattr(model, name).requires_grad)
            for name in PARAMETERS.values() if torch.is_tensor(getattr(model, name, None))},
        model=_encode({name: getattr(model, name) for name in _MODEL_FIELDS if hasattr(model, name)}),
        residual_mlp=_network_state(getattr(model, 'dynamic_residual_mlp', None)),
        recovery_mlps={int(key): _network_state(network) for key, network in
                       (getattr(model, '_dynamic_recovery_mlps', None) or {}).items()},
        cpu_archive=_encode(getattr(model, 'cpu_archive', {}) or {}),
        cold_chunks=cold, storage=dict(resident_rows=len(model._xyz),
            cold_rows=sum(len(part['_xyz']) for _, part in cold), flattened_order='resident_then_sorted_cold_chunks'),
        runtime=_encode({name: getattr(backend, name) for name in _RUNTIME_FIELDS
                         if backend is not None and hasattr(backend, name)}), cameras={})
    if cameras is None and backend is not None:
        cameras = getattr(backend, 'viewpoints', None)
    iterable = (cameras or {}).items() if isinstance(cameras, Mapping) else ((camera.uid, camera) for camera in cameras or [])
    for key, camera in iterable:
        state['cameras'][int(key)] = _encode({name: getattr(camera, name) for name in _CAMERA_FIELDS if hasattr(camera, name)})
    state['optimizers'] = {name: _optimizer_state(getattr(model, name, None), model, cold) for name in
                           ('optimizer', 'xyz_optimizer', 'dynamic_residual_optimizer')} if optimizers else {}
    temporal = getattr(model, '_temporal_appearance', None)
    if temporal is not None:
        # Persist CPU tensors/primitives only. The table's runtime/device
        # caches and its Python class are not checkpoint authorities.
        state['temporal_appearance'] = _encode(temporal.state_dict())
    _validate(state)
    return state


def _validate(state):
    if not isinstance(state, dict) or state.get('format') != FORMAT or state.get('schema_version') != SCHEMA_VERSION:
        raise ValueError('Unsupported dynamic scene checkpoint schema')
    for key in ('config', 'model', 'cpu_archive', 'runtime', 'cameras', 'optimizers'):
        if not isinstance(state.get(key), dict):
            raise ValueError('Invalid checkpoint mapping: ' + key)
    rows = state.get('rows')
    if not isinstance(rows, dict) or not torch.is_tensor(rows.get('_xyz')) or rows['_xyz'].ndim != 2 or rows['_xyz'].shape[1] != 3:
        raise ValueError('Invalid checkpoint xyz rows')
    count = len(rows['_xyz'])
    for name, value in rows.items():
        if name not in ROW_ATTRS or not torch.is_tensor(value) or value.ndim == 0 or len(value) != count:
            raise ValueError('Invalid checkpoint row alignment: ' + name)
        if value.is_floating_point() and not bool(torch.isfinite(value).all()):
            raise ValueError('Nonfinite checkpoint rows: ' + name)
    for name, tail in (('_rotation', (4,)), ('_features_dc', (1, 3)), ('_opacity', (1,))):
        if name not in rows or rows[name].shape[1:] != tail:
            raise ValueError('Invalid checkpoint row shape: ' + name)
    for name in ('_features_rest', '_scaling'):
        if name not in rows:
            raise ValueError('Missing checkpoint row: ' + name)
    for name in ('dygs', 'dynamic_obj_ids', 'dynamic_obj_local_xyz'):
        if name not in rows:
            raise ValueError('Missing dynamic metadata: ' + name)
    if rows['dygs'].shape != (count,) or rows['dynamic_obj_ids'].shape != (count,) or rows['dynamic_obj_local_xyz'].shape != (count, 3):
        raise ValueError('Invalid dynamic checkpoint metadata shape')
    if '_dynamic_local_delta' in rows and rows['_dynamic_local_delta'].shape != (count, 3):
        raise ValueError('Invalid canonical checkpoint parameter')
    meta = _decode(state.get('model', {}))
    degree = int(meta.get('max_sh_degree', round(math.sqrt(rows['_features_rest'].shape[1]+1)-1)))
    if rows['_features_rest'].shape != (count, (degree+1)**2-1, 3):
        raise ValueError('Invalid checkpoint SH layout')
    if not 0 <= int(meta.get('active_sh_degree', 0)) <= degree <= 4:
        raise ValueError('Invalid checkpoint SH degree')
    poses = meta.get('active_dynamic_obj_poses')
    if poses is not None:
        _validate_poses(poses)
    if 'temporal_appearance' in state:
        from main.dynamic.dynamic_temporal_appearance import TemporalAppearanceTable
        # Validate against the complete persisted row order before changing a
        # caller-provided model, including packed resident/cold row order.
        TemporalAppearanceTable.from_state_dict(
            _decode(state['temporal_appearance']),
            SimpleNamespace(config=_decode(state['config']), **rows))
    for optimizer in state.get('optimizers', {}).values():
        if optimizer is None:
            continue
        if optimizer.get('kind') not in ('Adam', 'SparseGaussianAdam'):
            raise ValueError('Unsupported checkpoint optimizer kind')
        for group in optimizer['groups']:
            for binding in group['parameters']:
                if binding not in rows and not binding.startswith('mlp/'):
                    raise ValueError('Unknown checkpoint optimizer binding')
                for key, value in optimizer['state'].get(binding, {}).items():
                    if binding in rows and torch.is_tensor(value) and value.ndim and len(value) != count:
                        raise ValueError('Optimizer state row mismatch: ' + binding + '/' + key)


def _validate_poses(poses):
    if not isinstance(poses, Mapping):
        raise ValueError('Object poses must be a mapping; {} denotes no active object')
    for key, pose in poses.items():
        if int(key) < 0 or not isinstance(pose, (tuple, list)) or len(pose) != 2:
            raise ValueError('Invalid object pose entry')
        rotation, translation = (torch.as_tensor(value) for value in pose)
        if (rotation.shape != (3, 3) or translation.shape != (3,)
                or not bool(torch.isfinite(rotation).all() & torch.isfinite(translation).all())
                or not torch.allclose(rotation.T @ rotation, torch.eye(3, dtype=rotation.dtype, device=rotation.device), atol=1e-3, rtol=1e-3)
                or float(torch.det(rotation)) <= 0):
            raise ValueError('Invalid rigid object pose')


def _atomic_save(state, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(prefix=path.name+'.', suffix='.tmp', dir=str(path.parent))
    try:
        with os.fdopen(handle, 'wb') as stream:
            torch.save(state, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def save_dynamic_scene(model, path, backend=None, cameras=None):
    state = _payload(model, backend, cameras)
    _atomic_save(state, path)
    return dict(path=str(path), schema_version=SCHEMA_VERSION, rows=len(state['rows']['_xyz']),
                cameras=len(state['cameras']), runtime_available=bool(state['runtime']),
                training_state_available=any(state['optimizers'].values()))


def _empty_model():
    # GaussianModel.__init__ allocates CUDA tensors unconditionally. Restoring a
    # CPU scene must not initialize CUDA or change the user's environment.
    from gaussian_splatting.scene.gaussian_model import GaussianModel
    from gaussian_splatting.utils.general_utils import inverse_sigmoid
    model = GaussianModel.__new__(GaussianModel)
    model.scaling_activation, model.scaling_inverse_activation = torch.exp, torch.log
    model.opacity_activation, model.inverse_opacity_activation = torch.sigmoid, inverse_sigmoid
    model.rotation_activation = torch.nn.functional.normalize
    model.covariance_activation = model.build_covariance_from_scaling_rotation
    model.isotropic, model.ply_input = False, None
    model._temporal_appearance = None
    return model


def _build_optimizer(state, rows, network):
    if state is None:
        return None
    bindings = dict(rows)
    if network is not None:
        bindings.update({'mlp/'+key: value for key, value in network.named_parameters()})
    groups = []
    for group in state['groups']:
        options = _decode(group['options'])
        groups.append(dict(options, params=[bindings[key] for key in group['parameters']]))
    if state['kind'] == 'SparseGaussianAdam':
        from gaussian_splatting.scene.gaussian_model import SparseGaussianAdam
        cls = SparseGaussianAdam
    else:
        cls = torch.optim.Adam
    defaults = _decode(state['defaults'])
    accepted = inspect.signature(cls.__init__).parameters
    optimizer = cls(groups, **{key: value for key, value in defaults.items() if key in accepted})
    for binding, values in state['state'].items():
        parameter = bindings[binding]
        restored = {}
        for key, value in values.items():
            if torch.is_tensor(value):
                if value.is_floating_point() and not bool(torch.isfinite(value).all()):
                    raise ValueError('Nonfinite optimizer state: ' + binding + '/' + key)
                if key in ('exp_avg', 'exp_avg_sq', 'max_exp_avg_sq') and value.shape != parameter.shape:
                    raise ValueError('Optimizer moment shape mismatch: ' + binding + '/' + key)
                if key == 'recovery_step_debt' and value.shape != (len(parameter), 1):
                    raise ValueError('Optimizer recovery debt shape mismatch')
                value = value.clone()
                if value.ndim:
                    value = value.to(parameter.device)
            restored[key] = value
        optimizer.state[parameter] = restored
    if hasattr(optimizer, '_exact_cuda'):
        optimizer._exact_cuda = state.get('exact_cuda', False)
    return optimizer


def _restore(state, model, device, backend, restore_optimizers):
    _validate(state)
    if restore_optimizers and not any(state.get('optimizers', {}).values()):
        raise ValueError('Checkpoint has no optimizer state; training restoration is unavailable')
    # Decode and construct every stateful object BEFORE mutating a caller's
    # model/backend, including architecture and optimizer binding validation.
    meta, config = _decode(state['model']), _decode(state['config'])
    target = _empty_model() if model is None else model
    rows = {name: nn.Parameter(value.to(device).clone(), requires_grad=state.get('row_requires_grad', {}).get(name, True))
            if name in PARAMETERS.values() else value.to('cpu' if name in CPU_ATTRS else device).clone()
            for name, value in state['rows'].items()}
    if '_dynamic_local_delta' not in rows:
        rows['_dynamic_local_delta'] = nn.Parameter(torch.zeros_like(rows['_xyz']))
    network = _restore_network(state.get('residual_mlp'), device,
        template=getattr(model, 'dynamic_residual_mlp', None) if model is not None else None)
    recovery = {int(key): _restore_network(value, device, template=network) for key, value in state.get('recovery_mlps', {}).items()}
    optimizers = {name: _build_optimizer(value, rows, network) for name, value in state.get('optimizers', {}).items()} if restore_optimizers else {}
    archive, runtime, cameras = _decode(state['cpu_archive']), _decode(state['runtime']), _decode(state['cameras'])
    for name, value in rows.items():
        setattr(target, name, value)
    for name, value in meta.items():
        setattr(target, name, value)
    target._final_vehicle_recovery = meta.get('_final_vehicle_recovery')
    target.config = config
    if hasattr(target, 'build_covariance_from_scaling_rotation'):
        target.covariance_activation = target.build_covariance_from_scaling_rotation
    target.max_sh_degree = int(meta.get('max_sh_degree', round(math.sqrt(rows['_features_rest'].shape[1]+1)-1)))
    target.active_sh_degree = int(meta.get('active_sh_degree', 0))
    target.active_dynamic_obj_poses = meta.get('active_dynamic_obj_poses')
    target.active_dynamic_time = meta.get('active_dynamic_time')
    target._chunk_cache, target._last_dynamic_residual = None, None
    target.dynamic_residual_mlp, target._dynamic_recovery_mlps = network, recovery
    target.cpu_archive = archive
    if 'temporal_appearance' in state:
        from main.dynamic.dynamic_temporal_appearance import TemporalAppearanceTable
        # This row identity is optional in legacy parents. A reused model
        # must not contribute its previous table's point IDs to the new map.
        if '_chunk_point_ids' not in rows:
            target._chunk_point_ids = None
        target._temporal_appearance = TemporalAppearanceTable.from_state_dict(
            _decode(state['temporal_appearance']), target)
    else:
        # A legacy checkpoint must also clear a table on a reused target.
        target._temporal_appearance = None
    for name in ('optimizer', 'xyz_optimizer', 'dynamic_residual_optimizer'):
        setattr(target, name, optimizers.get(name))
    for optimizer in (target.optimizer, target.xyz_optimizer):
        if hasattr(optimizer, '_recovery_clock_update'):
            optimizer._recovery_owner = weakref.ref(target)
    for name, dtype, shape in (('max_radii2D', rows['_xyz'].dtype, (len(rows['_xyz']),)),
            ('xyz_gradient_accum', rows['_xyz'].dtype, (len(rows['_xyz']), 1)),
            ('denom', rows['_xyz'].dtype, (len(rows['_xyz']), 1)),
            ('filter_3D', rows['_xyz'].dtype, (len(rows['_xyz']), 1))):
        if name not in rows:
            setattr(target, name, torch.zeros(shape, dtype=dtype, device=device))
    target._dynamic_recovery_started = meta.get('_dynamic_recovery_started', {})
    target._dynamic_recovery_latest_real_uid = meta.get('_dynamic_recovery_latest_real_uid', {})
    target.split_xyz_optimizer = bool(meta.get('split_xyz_optimizer', False))
    target.use_sparse_gaussian_adam = bool(meta.get('use_sparse_gaussian_adam', False))
    if all(name in meta for name in ('lr_init', 'lr_final', 'lr_delay_mult', 'max_steps')):
        from gaussian_splatting.utils.general_utils import get_expon_lr_func
        target.xyz_scheduler_args = get_expon_lr_func(lr_init=meta['lr_init'], lr_final=meta['lr_final'],
            lr_delay_mult=meta['lr_delay_mult'], max_steps=meta['max_steps'])
    if backend is not None:
        for name, value in runtime.items():
            setattr(backend, name, value)
    return dict(model=target, cameras=cameras, runtime=runtime,
        optimizer_restore=dict(status='restored' if restore_optimizers else 'not_requested',
            available=[name for name, value in state.get('optimizers', {}).items() if value is not None]),
        schema_version=SCHEMA_VERSION, scope='dynamic_map_and_optional_optimizer_state; not complete SLAM resume')


def load_dynamic_scene(path, model=None, device='cpu', backend=None, restore_optimizers=False):
    # weights_only rejects arbitrary pickled modules/classes. All numpy/set
    # values have explicit primitive tags and are decoded after validation.
    state = torch.load(path, map_location='cpu', weights_only=True)
    if isinstance(state, dict) and isinstance(state.get('config'), dict):
        upgrade_mapping_keys(state['config'])
    return _restore(state, model, device, backend, restore_optimizers)


@torch.no_grad()
def export_scene_ply(model, path, object_poses=None, frame_time=None):
    """Write one explicitly posed scene, baking canonical geometry and SH to world."""
    from plyfile import PlyData, PlyElement
    from gaussian_splatting.utils.sh_utils import SH2RGB
    from main.loop.gaussian_loop_correction import rotate_sh
    payload = _payload(model, optimizers=False)
    # Copying only the shell avoids cloning live optimizer/CUDA cache handles;
    # all persistent state used below is replaced by independent CPU tensors.
    snapshot = _restore(payload, copy.copy(model), 'cpu', None, False)['model']
    if snapshot.cpu_archive and len(snapshot.cpu_archive.get('xyz', ())):
        snapshot.materialize_cpu_archive()
    flags = snapshot.dygs.bool()
    poses = object_poses if object_poses is not None else getattr(snapshot, 'active_dynamic_obj_poses', None)
    time = frame_time if frame_time is not None else getattr(snapshot, 'active_dynamic_time', None)
    if bool(flags.any()) and (poses is None or (bool(poses) and time is None)):
        raise ValueError('Dynamic PLY export requires object poses and frame_time; use a full dynamic checkpoint for pose-free storage')
    poses = {} if poses is None else _decode(_encode(poses))
    _validate_poses(poses)
    if time is not None and not math.isfinite(float(time)):
        raise ValueError('PLY frame_time must be finite')
    time = None if time is None else float(time)
    if getattr(snapshot, '_temporal_appearance', None) is not None and time is None:
        raise ValueError('Temporal appearance PLY export requires an explicit frame_time; a PLY is one time snapshot')
    snapshot.set_active_dynamic_obj_poses(poses, frame_time=time)
    selected = ~flags
    for obj_id in poses:
        selected |= flags & (snapshot.dynamic_obj_ids == int(obj_id))
    xyz, rotation = snapshot.get_xyz.detach().cpu()[selected], snapshot.get_rotation.detach().cpu()[selected]
    dc = snapshot.get_effective_features_dc().detach().cpu()
    from main.mapping.gaussian_sh_guard import effective_sh_rest, ply_appearance_metadata
    rest = effective_sh_rest(snapshot._features_rest, snapshot.config).detach().cpu().clone()
    if snapshot.config.get('Training', {}).get('dynamic_local_appearance', True) and rest.shape[1]:
        for obj_id, (rigid, _) in poses.items():
            rows = flags & (snapshot.dynamic_obj_ids == int(obj_id))
            if bool(rows.any()):
                rest[rows] = rotate_sh(dc[rows], rest[rows], torch.as_tensor(rigid).cpu().numpy())
    dc, rest = dc[selected], rest[selected]
    raw_opacity = snapshot._opacity
    if getattr(snapshot, '_temporal_appearance', None) is not None:
        from main.dynamic.dynamic_temporal_appearance import raw_temporal_appearance
        _, raw_opacity = raw_temporal_appearance(snapshot)
    values = [xyz, torch.zeros_like(xyz), dc.transpose(1, 2).flatten(1), rest.transpose(1, 2).flatten(1),
        raw_opacity.detach().cpu()[selected], snapshot._scaling.detach().cpu()[selected], rotation,
        snapshot.filter_3D.detach().cpu()[selected]]
    names = ['x', 'y', 'z', 'nx', 'ny', 'nz'] + ['f_dc_'+str(i) for i in range(values[2].shape[1])]
    names += ['f_rest_'+str(i) for i in range(values[3].shape[1])] + ['opacity']
    names += ['scale_'+str(i) for i in range(values[5].shape[1])]
    names += ['rot_'+str(i) for i in range(4)] + ['filter_3D']
    if any(len(value) != len(xyz) or not bool(torch.isfinite(value).all()) for value in values):
        raise ValueError('PLY attribute shape or finiteness mismatch')
    combined = torch.cat(values, 1).numpy()
    colors = (SH2RGB(dc[:, 0]).clamp(0., 1.) * 255.).to(torch.uint8).numpy()
    elements = np.empty(len(xyz), dtype=[('red', 'u1'), ('green', 'u1'), ('blue', 'u1')] + [(name, 'f4') for name in names])
    for i, name in enumerate(('red', 'green', 'blue')):
        elements[name] = colors[:, i]
    for i, name in enumerate(names):
        elements[name] = combined[:, i]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(prefix=path.name+'.', suffix='.tmp', dir=str(path.parent))
    os.close(handle)
    try:
        PlyData([PlyElement.describe(elements, 'vertex')]).write(temporary)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    time_scale = max(float(snapshot.config.get('Training', {}).get('dynamic_residual_time_scale', 100.)), 1.)
    inferred_uid = None if time is None else round(time * time_scale)
    if inferred_uid is not None and not math.isclose(time * time_scale, inferred_uid, abs_tol=1e-5):
        inferred_uid = None
    sidecar = dict(schema_version=1, representation='world_baked_gaussians', frame_time=time,
        frame_uid=inferred_uid, frame_time_scale=time_scale,
        active_object_ids=sorted(map(int, poses)), exported_rows=len(xyz),
        dynamic_rows=int(flags[selected].sum()), object_ids=snapshot.dynamic_obj_ids[selected].tolist(),
        source_rows=torch.nonzero(selected).flatten().tolist(),
        directional_appearance='dynamic_SH_baked_to_world',
        object_poses={str(key): dict(rotation=torch.as_tensor(value[0]).tolist(),
            translation=torch.as_tensor(value[1]).tolist()) for key, value in poses.items()})
    sidecar.update(ply_appearance_metadata(snapshot.config))
    if getattr(snapshot, '_temporal_appearance', None) is not None:
        sidecar.update(temporal_appearance_baked=True, is_temporal_model=False,
            temporal_snapshot_frame_time=time)
    from utils.output_utils import atomic_write_text
    atomic_write_text(path.with_suffix(path.suffix+'.json'), json.dumps(sidecar, indent=2, allow_nan=False)+'\n')
    return sidecar
