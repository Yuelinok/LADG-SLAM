"""Read-only per-frame evidence for dynamic objects in final evaluation."""
import torch

from main.dynamic.dynamic_scene_render import scene_render_state


@torch.no_grad()
def dynamic_eval_diagnostics(camera, model, config):
    """Inspect this frame's already-activated poses without altering rendering."""
    state = scene_render_state(camera, model, config)
    state['timestamp'] = float(getattr(camera, 'timestamp', camera.uid))
    state['objects'] = {}
    boxes = getattr(camera, 'dynamic_boxes3d', None) or []
    object_ids = sorted(set(state['observed_object_ids']).union(
        int(box.get('id', -1)) for box in boxes if int(box.get('id', -1)) >= 0))
    if not object_ids:
        return state
    dynamic = model.dygs.to(device=model._xyz.device, dtype=torch.bool)
    ids = model.dynamic_obj_ids.to(model._xyz.device)
    world = model.get_xyz
    rotation = camera.R.to(world)
    translation = camera.T.to(world)
    for object_id in object_ids:
        rows = dynamic & (ids == object_id)
        object_boxes = [box for box in boxes if int(box.get('id', -1)) == object_id]
        status = ('missing_model' if not bool(rows.any()) else
                  'missing_pose' if object_id not in state['observed_object_ids'] else 'active')
        if status != 'active':
            state['objects'][str(object_id)] = dict(status=status, gaussians=int(rows.sum()),
                pose_quality=[dict(box.get('_dynamic_pose_quality', {})) for box in object_boxes])
            continue
        points = world[rows] @ rotation.T + translation
        finite = torch.isfinite(points).all(1)
        front = finite & (points[:, 2] > .1)
        uv = points[front, :2] / points[front, 2:3]
        uv = uv * uv.new_tensor([camera.fx, camera.fy]) + uv.new_tensor([camera.cx, camera.cy])
        visible = ((uv[:, 0] >= 0) & (uv[:, 0] < camera.image_width)
                   & (uv[:, 1] >= 0) & (uv[:, 1] < camera.image_height))
        opacity = model._opacity.detach()[rows].sigmoid().reshape(-1)
        finite_opacity = opacity[torch.isfinite(opacity)]
        info = dict(status=status, gaussians=int(rows.sum()), finite_camera_points=int(finite.sum()),
                    pose_quality=[dict(box.get('_dynamic_pose_quality', {})) for box in object_boxes],
                    projected_centers_in_image=int(visible.sum()),
                    nonfinite_opacity=int((~torch.isfinite(opacity)).sum()),
                    opacity_min=float(finite_opacity.min()) if len(finite_opacity) else None,
                    opacity_max=float(finite_opacity.max()) if len(finite_opacity) else None)
        if bool(finite.any()):
            info['camera_min'] = points[finite].amin(0).cpu().tolist()
            info['camera_max'] = points[finite].amax(0).cpu().tolist()
        if len(uv):
            info['projected_min'] = uv.amin(0).cpu().tolist()
            info['projected_max'] = uv.amax(0).cpu().tolist()
        local = getattr(model, 'dynamic_obj_local_xyz', None)
        if torch.is_tensor(local) and len(local) == len(rows):
            values = local[rows.to(local.device)]
            finite_local = torch.isfinite(values).all(1)
            if bool(finite_local.any()):
                info['local_min'] = values[finite_local].amin(0).cpu().tolist()
                info['local_max'] = values[finite_local].amax(0).cpu().tolist()
        filt = getattr(model, 'filter_3D', None)
        if torch.is_tensor(filt) and len(filt) == len(rows):
            values = filt[rows.to(filt.device)]
            if bool(torch.isfinite(values).all()):
                info['filter3D_max'] = float(values.max())
        state['objects'][str(object_id)] = info
    return state
