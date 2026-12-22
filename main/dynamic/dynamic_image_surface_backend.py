"""Insert derived image/plane model seeds without changing measured surfaces."""
import math

import numpy as np
import torch


def _limit(cfg, name, default, ceiling):
    value = float(cfg.get(name, default))
    if not math.isfinite(value) or value < 0 or not value.is_integer():
        raise ValueError(name + ' must be a finite nonnegative integer')
    return min(int(value), ceiling)


@torch.no_grad()
def complete_dynamic_image_surfaces(model, camera, config, *, kf_id=None):
    cfg = config.get('Training', {})
    stats = dict(status='disabled', added=0, objects={}, is_measured=False)
    if not (cfg.get('use_dynamic_gaussians', False)
            and cfg.get('use_dynamic_image_surface_completion', False)):
        return stats
    from main.lio.lio_mapping_guard import decision
    admission = decision(config, camera)
    if not admission['allowed']:
        stats.update(status='motion_quarantined', admission_reason=admission['reason'])
        return stats
    if int(getattr(camera, '_dynamic_pose_loop_version', getattr(camera, 'loop_pose_version', 0))) != int(getattr(model, 'loop_map_version', 0)):
        stats['status'] = 'stale_camera_loop_version'
        return stats
    from main.dynamic.dynamic_image_surface import dynamic_image_surface_seeds
    from main.dynamic.dynamic_densifier import _counts_and_coverage
    from main.dynamic.dynamic_training import dynamic_render_context
    from main.dynamic.dynamic_recovery_freeze import residual_network
    from gaussian_splatting.utils.sh_utils import RGB2SH
    from scipy.spatial import cKDTree

    total, counts, coverage = _counts_and_coverage(model)
    budget = min(_limit(cfg, 'dynamic_image_surface_max_new_points', 4096, 4096),
        max(0, _limit(cfg, 'dynamic_image_surface_max_total_dynamic_points', 131072, 262144)
            - sum(counts.values())),
        max(0, _limit(cfg, 'dynamic_image_surface_max_total_points', 2000000, 2000000) - total))
    object_cap = _limit(cfg, 'dynamic_image_surface_max_points_per_object', 16384, 32768)
    per_call = _limit(cfg, 'dynamic_image_surface_max_new_points_per_object', 2048, 2048)
    stats.update(status='no_supported_holes', budget=budget)
    if not budget:
        stats['status'] = 'budget_exhausted'
        return stats
    poses = getattr(camera, 'dynamic_obj_poses', None) or {}
    seen = set()
    camera_rotation = torch.as_tensor(camera.R, device=model._xyz.device, dtype=model._xyz.dtype)
    camera_translation = torch.as_tensor(camera.T, device=model._xyz.device, dtype=model._xyz.dtype)
    frame_time = float(camera.uid) / max(1., float(cfg.get('dynamic_residual_time_scale', 100.)))
    dedup = float(cfg.get('dynamic_image_surface_dedup_distance', .03))
    pixel_sigma = float(cfg.get('dynamic_image_surface_pixel_sigma', 2.))
    opacity = float(cfg.get('dynamic_image_surface_initial_opacity', .6))
    if not math.isfinite(dedup) or dedup <= 0.:
        raise ValueError('dynamic_image_surface_dedup_distance must be finite and positive')
    if not math.isfinite(pixel_sigma) or pixel_sigma <= 0.:
        raise ValueError('dynamic_image_surface_pixel_sigma must be finite and positive')
    if not math.isfinite(opacity) or not 0. < opacity < 1.:
        raise ValueError('dynamic_image_surface_initial_opacity must be in (0,1)')
    dedup = max(.005, dedup)
    for box in getattr(camera, 'dynamic_boxes3d', None) or []:
        obj_id = int(box.get('id', -1))
        if obj_id in seen or obj_id not in poses or obj_id not in counts:
            continue
        seen.add(obj_id)
        if obj_id in (getattr(model, '_dynamic_recovery_started', None) or {}):
            # The ordinary trusted-observation training protocol releases a
            # recovery snapshot. Insertion must not invert a frozen network
            # that that protocol would subsequently replace with the live one.
            continue
        available = min(per_call, budget - stats['added'], max(0, object_cap - counts[obj_id]))
        if available <= 0:
            continue
        seeds = dynamic_image_surface_seeds(camera, box, config, max_new_points=available,
                                            candidate_budget=4096)
        info = dict(seeds['diagnostics'])
        stats['objects'][obj_id] = info
        cam = torch.as_tensor(seeds['xyz_camera'], device=model._xyz.device, dtype=model._xyz.dtype)
        if not len(cam):
            continue
        world = (cam - camera_translation) @ torch.linalg.inv(camera_rotation).T
        rotation, center = (value.to(world) for value in poses[obj_id])
        # New model seeds must land on their supported surface in this frame,
        # even when the existing residual network already predicts a shift.
        target_local = (world - center) @ rotation
        local = target_local.clone()
        network = residual_network(model, obj_id)
        ids_device = torch.full((len(local),), obj_id, device=local.device, dtype=torch.int)
        if network is not None:
            for _ in range(8):
                local = target_local - network(local, ids_device, frame_time)
            inverse_error = (local + network(local, ids_device, frame_time) - target_local).norm(dim=1)
            keep = torch.isfinite(local).all(dim=1) & (inverse_error <= .005)
        else:
            keep = torch.isfinite(local).all(dim=1)
        with dynamic_render_context(model, camera, config):
            object_xyz = getattr(model, 'dynamic_object_world_xyz', None)
            if cfg.get('dynamic_image_surface_object_rows', False) and callable(object_xyz):
                existing = object_xyz(obj_id)
            else:
                rows = model.dygs.to(model._xyz.device).bool() & (model.dynamic_obj_ids.to(model._xyz.device) == obj_id)
                existing = model.get_xyz[rows]
            existing = existing.detach().cpu().numpy()
        candidate = world.detach().cpu().numpy()
        finite_existing = existing[np.isfinite(existing).all(axis=1)]
        novelty = np.full(len(candidate), np.inf)
        if len(finite_existing):
            novelty = cKDTree(finite_existing).query(candidate)[0]
            keep &= torch.as_tensor(novelty > dedup, device=keep.device)
        # Cold/archive rows also own their canonical occupancy. This extra
        # conservative gate prevents inserting the same derived surface while
        # its existing model row is not resident in the render tensor.
        canonical_existing = torch.cat(coverage[obj_id]).detach().cpu().numpy()
        canonical_existing = canonical_existing[np.isfinite(canonical_existing).all(axis=1)]
        if len(canonical_existing):
            keep &= torch.as_tensor(cKDTree(canonical_existing).query(local.cpu().numpy())[0] > dedup,
                                    device=keep.device)
        selected = torch.nonzero(keep, as_tuple=False).flatten()
        if not len(selected):
            info['accepted_model_points'] = 0
            continue
        # Grid pixels can converge on nearly the same 3D location on an oblique
        # plane. Keep one deterministic representative per fine model voxel.
        values = candidate[selected.cpu().numpy()]
        _, unique = np.unique(np.floor(values / dedup).astype(np.int64), axis=0, return_index=True)
        selected = selected[torch.as_tensor(np.sort(unique), device=selected.device)]
        # Spend the model budget on actual geometric holes first. Selecting
        # the samples nearest raw returns here would exhaust the budget on
        # the already represented lower body and leave the missing roof empty.
        priority = np.argsort(-novelty[selected.cpu().numpy()], kind='stable')
        selected = selected[torch.as_tensor(priority, device=selected.device)][:available]
        world, local, cam = world[selected], local[selected], cam[selected]
        colors = torch.as_tensor(seeds['colors'], device=world.device, dtype=world.dtype)[selected]
        number = len(world)
        sigma = (cam[:, 2] / max(float(camera.fx), float(camera.fy))
                 * pixel_sigma).clamp(.005, .15)
        scaling = sigma[:, None].expand(-1, model._scaling.shape[1]).log().clone()
        orientations = world.new_zeros((number, 4))
        orientations[:, 0] = 1.
        start = len(model._xyz)
        model.densification_postfix(world, RGB2SH(colors)[:, None],
            world.new_zeros((number,) + tuple(model._features_rest.shape[1:])),
            world.new_full((number, 1), math.log(opacity/(1.-opacity))), scaling, orientations,
            new_base_rgb=colors,
            new_kf_ids=torch.full((number,), int(camera.uid if kf_id is None else kf_id), dtype=torch.int),
            new_n_obs=torch.zeros(number, dtype=torch.int),
            new_dygs=torch.ones(number, dtype=torch.bool),
            new_densified_once=torch.ones(number, dtype=torch.bool),
            new_surface_merged_once=torch.zeros(number, dtype=torch.bool))
        model.set_dynamic_object_data(start, [obj_id] * number, local.cpu())
        info.update(accepted_model_points=number, is_measured=False,
                    kind='lidar_plane_model_completion')
        pixels = np.asarray(seeds['pixels'])[selected.cpu().numpy()] if 'pixels' in seeds else None
        if pixels is not None and len(pixels):
            info['accepted_pixel_y_quantiles'] = np.quantile(pixels[:, 1], [0., .25, .5, .75, 1.]).tolist()
        stats['added'] += number
        if stats['added'] >= budget:
            break
    if stats['added']:
        stats['status'] = 'completed_model_surface'
    return stats
