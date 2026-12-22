"""Read-only recovery renders and persistent residual-network snapshots."""
import copy
import torch


_UNSUPPLIED = object()


def render_only_object_ids(camera):
    """A depth estimate can supply a render pose even when there is no LiDAR box."""
    ids = set(getattr(camera, 'render_only_dynamic_obj_ids', ()))
    ids.update(int(box['id']) for box in (getattr(camera, 'dynamic_boxes3d', None) or [])
               if box.get('_observation_recovery_render_only', False) and int(box.get('id', -1)) >= 0)
    return frozenset(ids)


def recovery_rows(model, *, training=False):
    name = '_training_frozen_dynamic_obj_ids' if training else '_recovery_render_only_obj_ids'
    frozen = getattr(model, name, None) or ()
    if training:
        started = getattr(model, '_dynamic_recovery_started', None)
        if isinstance(started, dict):
            # Leaves share this dictionary; their transient frozenset is not a
            # valid global clock after a later trusted leaf releases an object.
            frozen = set(started)
    ids = getattr(model, 'dynamic_obj_ids', None)
    dynamic = getattr(model, 'dygs', None)
    if not frozen or not torch.is_tensor(ids) or len(ids) != len(model._xyz):
        return None
    mask = torch.zeros(len(ids), device=model._xyz.device, dtype=torch.bool)
    ids = ids.to(mask.device)
    for obj_id in frozen:
        mask |= ids == int(obj_id)
    if torch.is_tensor(dynamic) and len(dynamic) == len(mask):
        mask &= dynamic.to(mask.device).bool()
    return mask


def combined_recovery_rows(model):
    """Union the current camera exclusion and persistent recovery freeze."""
    mask = recovery_rows(model)
    persistent = recovery_rows(model, training=True)
    if persistent is not None:
        mask = persistent if mask is None else mask | persistent
    return mask


def freeze_recovery_tensor(model, value, *, mask=_UNSUPPLIED):
    if not torch.is_tensor(value) or value.ndim == 0 or not value.requires_grad:
        return value
    if mask is _UNSUPPLIED:
        mask = combined_recovery_rows(model)
    if mask is None or len(mask) != len(value):
        return value
    mask = mask.to(value.device).reshape((len(mask),) + (1,) * (value.ndim - 1))
    return torch.where(mask, value.detach(), value)


def prepare_recovery_training(model, viewpoint, trusted_ids=()):
    """A frozen copy prevents training other objects changing recovered shape.

    Copies survive the recovery interval, even when another camera trains the
    shared network. A trusted real observation releases that object's snapshot.
    The dictionary is shared by local leaves and the global model.
    """
    frozen = frozenset(getattr(model, '_recovery_render_only_obj_ids', None) or ())
    poses = getattr(viewpoint, 'dynamic_obj_poses', None) or {}
    frozen = frozen | (set(poses) - set(trusted_ids))
    uid = int(getattr(viewpoint, 'uid', -1))
    started = getattr(model, '_dynamic_recovery_started', None)
    if started is None:
        started = model._dynamic_recovery_started = {}
    latest_real = getattr(model, '_dynamic_recovery_latest_real_uid', None)
    if latest_real is None:
        latest_real = model._dynamic_recovery_latest_real_uid = {}
    networks = getattr(model, '_dynamic_recovery_mlps', None)
    if networks is None:
        networks = model._dynamic_recovery_mlps = {}
    network = getattr(model, 'dynamic_residual_mlp', None)
    for obj_id in frozen:
        if uid <= latest_real.get(int(obj_id), -1):
            continue
        started.setdefault(int(obj_id), uid)
        if network is not None and int(obj_id) not in networks:
            snapshot = copy.deepcopy(network).eval()
            for parameter in snapshot.parameters():
                parameter.requires_grad_(False)
            networks[int(obj_id)] = snapshot
    for obj_id in trusted_ids:
        obj_id = int(obj_id)
        latest_real[obj_id] = max(uid, latest_real.get(obj_id, -1))
        if obj_id not in frozen and uid > started.get(obj_id, uid):
            started.pop(obj_id, None)
            networks.pop(obj_id, None)
    model._training_frozen_dynamic_obj_ids = frozenset(started)


def release_trusted_recovery(model, trusted_ids):
    networks = getattr(model, '_dynamic_recovery_mlps', None)
    if networks:
        for obj_id in trusted_ids:
            networks.pop(int(obj_id), None)


def residual_network(model, obj_id):
    if (int(obj_id) in (getattr(model, '_recovery_render_only_obj_ids', None) or ())
            or int(obj_id) in (getattr(model, '_dynamic_recovery_started', None) or {})):
        network = (getattr(model, '_dynamic_recovery_mlps', None) or {}).get(
            int(obj_id), getattr(model, 'dynamic_residual_mlp', None))
        if network is not None:
            network = network.to(device=model._xyz.device, dtype=model._xyz.dtype)
        return network
    return getattr(model, 'dynamic_residual_mlp', None)
