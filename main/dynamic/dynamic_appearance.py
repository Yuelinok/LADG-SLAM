"""Object-local directional appearance, alongside static world-space radiance."""
import torch


def uses_local_dynamic_appearance(model):
    cfg = getattr(model, 'config', None) or {}
    if not cfg.get('Training', {}).get('dynamic_local_appearance', True):
        return False
    poses = getattr(model, 'active_dynamic_obj_poses', None)
    flags = getattr(model, 'dygs', None)
    ids = getattr(model, 'dynamic_obj_ids', None)
    if not poses or not torch.is_tensor(flags) or not torch.is_tensor(ids) or len(flags) != len(ids):
        return False
    # Metadata is normally CPU-resident. Do not copy large SH tensors to host.
    select = getattr(model, 'dynamic_object_rows', None)
    if select is not None:
        return any(select(obj_id).numel() for obj_id in poses)
    ids = ids.to(flags.device)
    return any(bool((flags.bool() & (ids == int(obj_id))).any()) for obj_id in poses)


def appearance_directions(model, world_directions):
    """Rotate view directions into each observed object's canonical frame.

    Object-local SH/SG coefficients stay fixed as the rigid pose changes. Static
    rows retain world-space directions. Camera-delta equivalent geometry uses
    its original world direction before this function, as before.
    """
    if not uses_local_dynamic_appearance(model):
        return world_directions
    result = world_directions.clone()
    select = getattr(model, 'dynamic_object_rows', None)
    if select is None:
        flags = model.dygs.to(device=world_directions.device, dtype=torch.bool)
        ids = model.dynamic_obj_ids.to(world_directions.device)
    for obj_id, (rotation, _) in model.active_dynamic_obj_poses.items():
        if select is None:
            selected = flags & (ids == int(obj_id))
        else:
            selected = select(obj_id)
            if not selected.numel():
                continue
        selected = selected.to(world_directions.device)
        rotation = torch.as_tensor(rotation, device=result.device, dtype=result.dtype)
        result[selected] = world_directions[selected] @ rotation
    return result
