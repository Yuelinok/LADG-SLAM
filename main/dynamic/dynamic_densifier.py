"""Bounded interpolation of LiDAR-supported object-local Gaussian surfaces.

Call once per keyframe after assignment/pruning and before any forward graph.
This path never uses a world-space random split or reuses an interpolated child
as a new source. Visibility/index caches must be invalidated when ``changed``.
The default-off switch is ``Training.use_dynamic_surface_densification``.
Distances below are metres; all neighborhood queries use bounded torch blocks.
"""
import math

import torch


_PREFIX = "dynamic_surface_"


def _value(cfg, name, default, *, integer=False, ceiling=None):
    value = float(cfg.get(_PREFIX + name, default))
    if not math.isfinite(value) or value < 0:
        raise ValueError(_PREFIX + name + " must be finite and nonnegative")
    if ceiling is not None:
        value = min(value, ceiling)
    return int(value) if integer else value


def _nearest(query, reference, k=1):
    """Keep distance storage bounded even for a large object support cloud."""
    k = min(k, len(reference))
    distances, indices = [], []
    for block in query.split(128):
        # World coordinates can be hundreds of metres: direct differences
        # avoid the squared-norm cancellation of cdist's matrix-multiply path.
        matrix = torch.cdist(block, reference, compute_mode="donot_use_mm_for_euclid_dist")
        values, rows = matrix.topk(k, dim=1, largest=False, sorted=True)
        distances.append(values)
        indices.append(rows)
    return torch.cat(distances), torch.cat(indices)


def _other_rows(model):
    archive = getattr(model, "cpu_archive", None)
    if isinstance(archive, dict) and archive.get("dygs") is not None:
        yield archive
    cache = getattr(model, "_chunk_cache", None)
    if cache is not None:
        yield from getattr(cache, "cold", {}).values()


def _counts_and_coverage(model):
    """Include archived/cold rows in both hard budgets and canonical coverage."""
    sources = [dict(dygs=model.dygs, dynamic_obj_ids=model.dynamic_obj_ids,
                    dynamic_obj_local_xyz=model.dynamic_obj_local_xyz)]
    sources.extend(_other_rows(model))
    total, counts, coverage = 0, {}, {}
    for source in sources:
        dynamic = source["dygs"].detach().cpu().bool()
        ids = source.get("dynamic_obj_ids")
        local = source.get("dynamic_obj_local_xyz")
        if (not torch.is_tensor(ids) or ids.shape != dynamic.shape
                or not torch.is_tensor(local) or local.shape != (len(dynamic), 3)):
            raise ValueError("Dynamic surface archive metadata lost row alignment")
        total += len(dynamic)
        ids, local = ids.detach().cpu(), local.detach().cpu()
        for obj_id in torch.unique(ids[dynamic]).tolist():
            rows = dynamic & (ids == obj_id)
            counts[int(obj_id)] = counts.get(int(obj_id), 0) + int(rows.sum())
            coverage.setdefault(int(obj_id), []).append(local[rows])
    return total, counts, coverage


def _world(model, local, obj_id, pose, frame_time):
    deformed = local
    mlp = getattr(model, "dynamic_residual_mlp", None)
    if mlp is not None:
        ids = torch.full((len(local),), obj_id, dtype=torch.int, device=local.device)
        deformed = local + mlp(local, ids, frame_time)
    rotation, translation = (value.to(local) for value in pose)
    return deformed @ rotation.T + translation


def _visible(camera, points):
    valid = torch.isfinite(points).all(dim=1) & (points[:, 2] > .1)
    if all(hasattr(camera, key) for key in ("fx", "fy", "cx", "cy", "image_width", "image_height")):
        depth = points[:, 2].clamp_min(.1)
        u = float(camera.fx) * points[:, 0] / depth + float(camera.cx)
        v = float(camera.fy) * points[:, 1] / depth + float(camera.cy)
        valid &= (u >= 0) & (u < int(camera.image_width)) & (v >= 0) & (v < int(camera.image_height))
    return valid


def _lidar_support(camera, cfg, device, dtype):
    """Use only current, object-assigned raw returns, with insertion's ground gate."""
    lidar = getattr(camera, "lidar", None)
    extrinsic = getattr(camera, "lidar_extrinsic", None)
    if lidar is None or extrinsic is None or not len(lidar):
        return {}, None, None
    rotation = torch.as_tensor(camera.R, device=device, dtype=dtype)
    translation = torch.as_tensor(camera.T, device=device, dtype=dtype).reshape(3)
    extrinsic = torch.as_tensor(extrinsic, device=device, dtype=dtype)
    lidar = torch.as_tensor(lidar, device=device, dtype=dtype)[:, :3]
    if (rotation.shape != (3, 3) or extrinsic.shape != (4, 4)
            or not torch.isfinite(rotation).all() or not torch.isfinite(translation).all()
            or not torch.isfinite(extrinsic).all()):
        return {}, None, None
    inverse = torch.linalg.inv(rotation)
    grouped = {}
    ground_margin = float(cfg.get("dynamic_lidar_ground_filter_margin", .25))
    for box in getattr(camera, "dynamic_boxes3d", []) or []:
        if box.get('_observation_recovery_render_only', False):
            continue
        obj_id = int(box.get("id", -1))
        if obj_id < 0:
            continue
        point_indices = box.get("point_indices")
        if point_indices is None:
            continue
        rows = torch.as_tensor(point_indices, device=device, dtype=torch.long).flatten()
        rows = rows[(rows >= 0) & (rows < len(lidar))]
        if not len(rows):
            continue
        if cfg.get("dynamic_filter_ground_points", True) and ground_margin > 0:
            ground_keep = None
            if cfg.get("use_sam2_dynamic", False):
                from main.dynamic.sam2_geometry import sam2_surface_ground_keep
                ground_keep = sam2_surface_ground_keep(
                    lidar[rows].detach().cpu().numpy(), box, int(camera.uid), cfg)
            if ground_keep is None:
                lower = box.get("box_min", [0., 0., -float("inf")])
                rows = rows[lidar[rows, 2] > float(lower[2]) + ground_margin]
            else:
                rows = rows[torch.as_tensor(ground_keep, device=device, dtype=torch.bool)]
        if len(rows):
            grouped.setdefault(obj_id, []).append(rows)
    clouds = {}
    maximum = _value(cfg, "max_support_points", 8192, integer=True, ceiling=16384)
    for obj_id, rows in grouped.items():
        rows = torch.unique(torch.cat(rows), sorted=True)
        if not maximum:
            continue
        if len(rows) > maximum:
            rows = rows[torch.linspace(0, len(rows) - 1, maximum, device=device).long()]
        cam = lidar[rows] @ extrinsic[:3, :3].T + extrinsic[:3, 3]
        cam = cam[_visible(camera, cam)]
        if len(cam) >= 3:
            clouds[obj_id] = (cam - translation) @ inverse.T
    return clouds, rotation, translation


def _on_lidar_surface(midpoints, support, cfg):
    """Reject isolated lines, thick/depth-discontinuous neighborhoods and off-plane points."""
    distances, neighbors = _nearest(midpoints, support, k=12)
    valid = distances <= _value(cfg, "support_radius", .2)
    weights = valid.to(midpoints.dtype)
    count = weights.sum(dim=1).clamp_min(1)
    samples = support[neighbors]
    mean = (samples * weights[:, :, None]).sum(dim=1) / count[:, None]
    centered = (samples - mean[:, None]) * weights[:, :, None]
    covariance = centered.transpose(1, 2) @ centered / count[:, None, None]
    eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
    plane_distance = ((midpoints - mean) * eigenvectors[:, :, 0]).sum(dim=1).abs()
    span = _value(cfg, "min_surface_span", .02)
    thickness = _value(cfg, "max_plane_distance", .025)
    planar_ratio = _value(cfg, "max_planarity_ratio", .15)
    return ((valid.sum(dim=1) >= 3) & (eigenvalues[:, 1] >= span ** 2)
            & (eigenvalues[:, 0].clamp_min(0) <= planar_ratio * eigenvalues[:, 1])
            & (eigenvalues[:, 0].clamp_min(0).sqrt() <= thickness)
            & (plane_distance <= thickness))


@torch.no_grad()
def densify_dynamic_objects(gaussians, viewpoint, config, *, max_new_points=None):
    """Append canonical midpoints through the model's optimizer-aware topology API.

    Default limits: 512 children/call, 256/object/call, 4096 total/object,
    16384 dynamic rows and two million map rows including archive/cold chunks.
    The configured object limit can grow to 16384, so objects with 8192 real
    insertion anchors can still refine supported gaps. Global row budgets keep
    counting every object, including archived/cold rows. Zero never disables a
    limit. Child owners are
    this keyframe UID, observation counts start at zero, and interpolated children
    have ``densified_once=True`` so they cannot recursively become sources.
    No poses, residual optimizer or existing source rows are modified.
    """
    cfg = (config or {}).get("Training", {})
    stats = dict(changed=False, added=0, selected=0, candidate_pairs=0,
                 supported_objects=0, active_objects=0, source_points=0,
                 per_object={}, rejected={}, status="disabled")
    def reject(name, mask):
        stats["rejected"][name] = stats["rejected"].get(name, 0) + int(mask.sum())
    if not cfg.get("use_dynamic_surface_densification", False) or not cfg.get("use_dynamic_gaussians", False):
        return stats
    if getattr(viewpoint, "is_mapping_nonkeyframe", False):
        stats["status"] = "nonkeyframe"
        return stats
    from main.dynamic.dynamic_scene_render import scene_render_state
    state = scene_render_state(viewpoint, gaussians, config)
    stats.update(status=state["status"], active_objects=len(state["active_object_ids"]))
    if not state["ready"]:
        return stats
    model_version = state.get("model_loop_version", 0)
    if state.get("camera_loop_version", model_version) != model_version:
        stats["status"] = "stale_camera_loop_version"
        return stats
    limit = _value(cfg, "max_new_points", 512, integer=True, ceiling=1024)
    if max_new_points is not None:
        limit = min(limit, max(0, int(max_new_points)))
    total, counts, coverage = _counts_and_coverage(gaussians)
    limit = min(limit,
        max(0, _value(cfg, "max_total_dynamic_points", 16384, integer=True, ceiling=65536) - sum(counts.values())),
        max(0, _value(cfg, "max_total_points", 2000000, integer=True, ceiling=2000000) - total))
    stats["budget"] = limit
    if not limit:
        stats["status"] = "budget_exhausted"
        return stats
    device, dtype = gaussians._xyz.device, gaussians._xyz.dtype
    supports, camera_rotation, camera_translation = _lidar_support(viewpoint, cfg, device, dtype)
    if not supports:
        stats["status"] = "no_lidar_surface_support"
        return stats
    per_call = _value(cfg, "max_new_points_per_object", 256, integer=True, ceiling=1024)
    per_object = _value(cfg, "max_points_per_object", 4096, integer=True, ceiling=16384)
    gap = _value(cfg, "max_gap", .4)
    dedup = max(_value(cfg, "dedup_distance", .025), 1e-4)
    min_gap = max(_value(cfg, "min_gap", 2.05 * dedup), 2. * dedup)
    near_support = _value(cfg, "endpoint_support_radius", .08)
    dynamic = gaussians.dygs.to(device=device).bool()
    ids = gaussians.dynamic_obj_ids.to(device=device)
    local = gaussians.dynamic_obj_local_xyz.to(device=device, dtype=dtype)
    scales = gaussians._scaling.detach().exp()
    base = gaussians._ensure_base_rgb().detach()
    effective_dc = (gaussians.get_effective_features_dc() if hasattr(gaussians, "get_effective_features_dc")
                    else gaussians._features_dc).detach()
    colors = effective_dc[:, 0, :] * .28209479177387814 + .5
    source = (dynamic & ~gaussians.densified_once.to(device=device).bool()
              & torch.isfinite(local).all(dim=1) & torch.isfinite(scales).all(dim=1)
              & (scales > 0).all(dim=1) & torch.isfinite(colors).all(dim=1)
              & torch.isfinite(base).all(dim=1)
              & torch.isfinite(gaussians._features_rest).flatten(start_dim=1).all(dim=1)
              & torch.isfinite(gaussians._rotation).all(dim=1)
              & (gaussians._rotation.norm(dim=1) > 1e-8)
              & (gaussians._opacity.detach().sigmoid().flatten() >= _value(cfg, "min_opacity", .05)))
    parent_a, parent_b, child_local, child_world, child_ids = [], [], [], [], []
    added = 0
    poses = {int(obj_id): pose for obj_id, pose in viewpoint.dynamic_obj_poses.items()}
    for obj_id in sorted(state["active_object_ids"]):
        allowance = min(per_call, max(0, per_object - counts.get(obj_id, 0)), limit - added)
        if not allowance:
            stats["rejected"]["object_budget"] = stats["rejected"].get("object_budget", 0) + 1
            continue
        if obj_id not in supports:
            stats["rejected"]["missing_support"] = stats["rejected"].get("missing_support", 0) + 1
            continue
        support = supports[obj_id]
        rows = torch.nonzero(source & (ids == obj_id), as_tuple=False).flatten()
        if len(rows) < 2:
            stats["rejected"]["insufficient_sources"] = stats["rejected"].get("insufficient_sources", 0) + 1
            continue
        stats["source_points"] += len(rows)
        stats["supported_objects"] += 1
        pose = poses[obj_id]
        world = _world(gaussians, local[rows], obj_id, pose, state["frame_time"])
        finite = torch.isfinite(world).all(dim=1)
        reject("invalid_world", ~finite)
        rows, world = rows[finite], world[finite]
        if len(rows) < 2:
            continue
        cam = world @ camera_rotation.T + camera_translation
        distance, _ = _nearest(world, support)
        visible = _visible(viewpoint, cam)
        reject("endpoint_view", ~visible)
        reject("endpoint_support", distance[:, 0] > near_support)
        rows = rows[visible & (distance[:, 0] <= near_support)]
        if len(rows) < 2:
            continue
        points = local[rows]
        _, neighbors = _nearest(points, points, k=min(5, len(rows)))
        pairs = torch.stack((torch.arange(len(rows), device=device)[:, None].expand_as(neighbors), neighbors), dim=-1).reshape(-1, 2)
        pairs = torch.sort(pairs, dim=1).values
        pairs = torch.unique(pairs[pairs[:, 0] != pairs[:, 1]], dim=0)
        a, b = rows[pairs[:, 0]], rows[pairs[:, 1]]
        stats["candidate_pairs"] += len(a)
        separation = (local[a] - local[b]).norm(dim=1)
        keep = (separation > min_gap) & (separation <= gap)
        appearance = (colors[a] - colors[b]).norm(dim=1) <= _value(cfg, "max_color_difference", .25)
        ratio = torch.maximum(scales[a] / scales[b], scales[b] / scales[a]).amax(dim=1)
        scale_compatible = ratio <= max(1., _value(cfg, "max_scale_ratio", 2.))
        reject("gap", ~keep)
        reject("appearance", ~appearance)
        reject("scale", ~scale_compatible)
        keep &= appearance & scale_compatible
        a, b, separation = a[keep], b[keep], separation[keep]
        if not len(a):
            continue
        midpoint = (local[a] + local[b]) * .5
        mid_world = _world(gaussians, midpoint, obj_id, pose, state["frame_time"])
        endpoints = _world(gaussians, torch.cat((local[a], local[b])), obj_id, pose, state["frame_time"])
        cam_end = endpoints @ camera_rotation.T + camera_translation
        cam_a, cam_b = cam_end.chunk(2)
        delta = cam_a - cam_b
        length = delta.norm(dim=1).clamp_min(1e-8)
        depth = delta[:, 2].abs() <= _value(cfg, "max_depth_difference", .15)
        tangent = delta[:, 2].abs() / length <= _value(cfg, "max_ray_cosine", .5)
        reject("depth", ~depth)
        reject("view_ray", ~tangent)
        keep = (length <= gap) & depth & tangent
        keep &= _visible(viewpoint, mid_world @ camera_rotation.T + camera_translation)
        finite = torch.isfinite(mid_world).all(dim=1)
        supported = torch.zeros_like(keep)
        if bool(finite.any()):
            supported[finite] = _on_lidar_surface(mid_world[finite], support, cfg)
        reject("surface", ~supported)
        keep &= supported
        existing = torch.cat(coverage[obj_id]).to(device=device, dtype=dtype)
        existing = existing[torch.isfinite(existing).all(dim=1)]
        distance, _ = _nearest(midpoint, existing)
        reject("coverage", distance[:, 0] <= dedup)
        keep &= distance[:, 0] > dedup
        candidates = torch.nonzero(keep, as_tuple=False).flatten()
        stats["selected"] += len(candidates)
        candidates = candidates[torch.argsort(separation[candidates], descending=True)]
        accepted = []
        for index in candidates.tolist():
            if len(accepted) >= allowance:
                break
            if accepted and bool(((midpoint[accepted] - midpoint[index]).norm(dim=1) <= dedup).any()):
                stats["rejected"]["batch_coverage"] = stats["rejected"].get("batch_coverage", 0) + 1
                continue
            accepted.append(index)
        if not accepted:
            continue
        selected = torch.tensor(accepted, device=device, dtype=torch.long)
        canonical = midpoint[selected]
        rotation, translation = (value.to(canonical) for value in pose)
        parent_a.append(a[selected])
        parent_b.append(b[selected])
        child_local.append(canonical)
        child_world.append(canonical @ rotation.T + translation)
        child_ids.extend([obj_id] * len(selected))
        added += len(selected)
        stats["per_object"][obj_id] = len(selected)
        if added == limit:
            break
    if not added:
        stats["status"] = "no_supported_gap"
        return stats
    a, b = torch.cat(parent_a), torch.cat(parent_b)
    def average(value):
        return (value[a] + value[b]) * .5
    opacity = average(gaussians._opacity.detach().sigmoid()).clamp(1e-6, 1. - 1e-6)
    filter_rows = average(gaussians._ensure_3D_filter().detach()).clone()
    start = len(gaussians._xyz)
    gaussians.densification_postfix(torch.cat(child_world),
        average(gaussians._features_dc.detach()), average(gaussians._features_rest.detach()),
        torch.logit(opacity), average(scales).log(), gaussians._rotation.detach()[a].clone(),
        new_base_rgb=average(base), new_kf_ids=torch.full((added,), int(viewpoint.uid), dtype=torch.int),
        new_n_obs=torch.zeros(added, dtype=torch.int), new_dygs=torch.ones(added, dtype=torch.bool),
        new_densified_once=torch.ones(added, dtype=torch.bool),
        new_surface_merged_once=torch.zeros(added, dtype=torch.bool))
    # Rotations above are already canonical: passing object_poses here would
    # inverse-rotate a second time and corrupt the rendered covariance.
    gaussians.set_dynamic_object_data(start, child_ids, torch.cat(child_local).cpu())
    gaussians.filter_3D[start:] = filter_rows
    stats.update(changed=True, added=added, status="densified")
    return stats
