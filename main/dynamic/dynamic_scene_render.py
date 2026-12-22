"""Read-only scene display using one shared static/dynamic rasterization.

Display waits for the requested camera's object observation.  It never reuses
the tracking subset or the latest object's pose as a substitute for that frame.
The caller supplies a complete inference model (or its complete resident scene
selection), not a model already restricted to a static tracking visibility mask.
"""

from collections.abc import Mapping
import math

import torch

from main.dynamic.dynamic_training import dynamic_render_context


_MODES = ("static", "dynamic", "composite")


def _training(config):
    return config.get("Training", {}) if isinstance(config, dict) else {}


def _rows(model):
    xyz = getattr(model, "_xyz", None)
    if not torch.is_tensor(xyz) or xyz.ndim != 2 or xyz.shape[1] != 3:
        raise ValueError("Scene rendering requires model._xyz with shape [N, 3]")
    count = len(xyz)
    dynamic = getattr(model, "dygs", None)
    obj_ids = getattr(model, "dynamic_obj_ids", None)
    if dynamic is None and obj_ids is None:
        return torch.zeros(count, device=xyz.device, dtype=torch.bool), None
    if not torch.is_tensor(dynamic) or dynamic.ndim != 1 or dynamic.numel() != count:
        raise ValueError("Scene dynamic flags must have exactly one row per Gaussian")
    dynamic = dynamic.to(device=xyz.device, dtype=torch.bool)
    if not torch.is_tensor(obj_ids) or obj_ids.ndim != 1 or obj_ids.numel() != count:
        raise ValueError("Scene object IDs must have exactly one row per Gaussian")
    if obj_ids.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8):
        raise ValueError("Scene object IDs must use an integer dtype")
    if bool(dynamic.any()):
        local = getattr(model, "dynamic_obj_local_xyz", None)
        if not torch.is_tensor(local) or local.shape != (count, 3):
            raise ValueError("Scene canonical coordinates must have shape [N, 3]")
    return dynamic, obj_ids


def _pose_ids(poses):
    if poses is None:
        return []
    if not isinstance(poses, Mapping):
        raise ValueError("Scene object poses must be a mapping from object IDs to (R, t)")
    ids = []
    for obj_id, pose in poses.items():
        try:
            identifier = int(obj_id)
        except (TypeError, ValueError):
            raise ValueError("Scene object IDs must be integers") from None
        if identifier < 0:
            raise ValueError("Scene object pose IDs must be nonnegative")
        if not isinstance(pose, (tuple, list)) or len(pose) != 2:
            raise ValueError("Scene object poses must contain a rotation and translation")
        rotation, center = pose
        if (not torch.is_tensor(rotation) or rotation.shape != (3, 3)
                or not torch.is_tensor(center) or center.shape != (3,)):
            raise ValueError("Scene object poses require tensor R[3, 3] and t[3]")
        if not bool(torch.isfinite(rotation).all()) or not bool(torch.isfinite(center).all()):
            raise ValueError("Scene object poses must be finite")
        ids.append(identifier)
    return sorted(set(ids))


def _version(value):
    if value is None:
        return None
    if torch.is_tensor(value):
        if value.numel() != 1:
            raise ValueError("Scene version metadata must be scalar")
        value = value.detach().cpu().item()
    return int(value)


def scene_render_state(viewpoint, model, config):
    """Return JSON-safe readiness and identity diagnostics without changing state.

    ``ready`` describes the requested frame's observation, including a resolved
    empty pose map. Malformed Gaussian/pose metadata is reported separately and
    rejected by ``render_scene``. Old packets without optional UID/version
    markers remain compatible when ``_dynamic_objects_resolved`` is true.
    """
    cfg = _training(config)
    enabled = bool(cfg.get("use_dynamic_gaussians", False))
    uid = int(getattr(viewpoint, "uid", 0))
    scale = float(cfg.get("dynamic_residual_time_scale", 100.0))
    if not math.isfinite(scale):
        raise ValueError("Scene dynamic time scale must be finite")
    frame_time = uid / max(scale, 1.0)
    resolved = bool(getattr(viewpoint, "_dynamic_objects_resolved", False))
    state = dict(ready=True, status="dynamic_disabled" if not enabled else "ready",
                 frame_uid=uid, frame_time=frame_time, dynamic_enabled=enabled,
                 pose_resolved=resolved, modeled_object_ids=[], observed_object_ids=[],
                 active_object_ids=[], unmodeled_object_ids=[], inactive_object_ids=[],
                 map_gaussians=0, static_gaussians=0, dynamic_gaussians=0,
                 active_dynamic_gaussians=0, unassigned_dynamic_gaussians=0)
    for key, value in (("model_loop_version", getattr(model, "loop_map_version", None)),
                       ("camera_loop_version", getattr(viewpoint, "loop_pose_version", None)),
                       ("pose_loop_version", getattr(viewpoint, "_dynamic_pose_loop_version", None)),
                       ("pose_frame_uid", getattr(viewpoint, "_dynamic_pose_uid", None))):
        converted = _version(value)
        if converted is not None:
            state[key] = converted
    recorded_time = getattr(viewpoint, "_dynamic_pose_frame_time", None)
    if recorded_time is not None:
        recorded_time = float(recorded_time)
        state["pose_frame_time"] = recorded_time if math.isfinite(recorded_time) else None
    if enabled:
        if not resolved:
            state.update(ready=False, status="waiting_for_object_poses")
        elif state.get("pose_frame_uid", uid) != uid:
            state.update(ready=False, status="stale_object_pose_uid")
        elif recorded_time is not None and (
                not math.isfinite(recorded_time)
                or not math.isclose(recorded_time, frame_time, rel_tol=1e-6, abs_tol=1e-6)):
            state.update(ready=False, status="stale_object_pose_time")
        elif ("pose_loop_version" in state and "model_loop_version" in state
                and state["pose_loop_version"] != state["model_loop_version"]):
            state.update(ready=False, status="stale_object_pose_version")
    try:
        dynamic, obj_ids = _rows(model)
        count = len(dynamic)
        state.update(map_gaussians=count, static_gaussians=int((~dynamic).sum()),
                     dynamic_gaussians=int(dynamic.sum()))
        if obj_ids is not None:
            labels = obj_ids[dynamic.to(obj_ids.device)]
            modeled = sorted(int(i) for i in torch.unique(labels[labels >= 0]).detach().cpu().tolist())
            state["modeled_object_ids"] = modeled
            state["unassigned_dynamic_gaussians"] = int((labels < 0).sum())
        else:
            modeled = []
        observed = _pose_ids(getattr(viewpoint, "dynamic_obj_poses", None)) if enabled else []
        active = sorted(set(modeled).intersection(observed))
        state.update(observed_object_ids=observed, active_object_ids=active,
                     unmodeled_object_ids=sorted(set(observed).difference(modeled)),
                     inactive_object_ids=sorted(set(modeled).difference(observed)))
        if active and obj_ids is not None:
            ids = torch.as_tensor(active, device=obj_ids.device, dtype=obj_ids.dtype)
            state["active_dynamic_gaussians"] = int((dynamic.to(obj_ids.device)
                & torch.isin(obj_ids, ids)).sum())
        if enabled and state["ready"]:
            if not observed:
                state["status"] = "ready_empty"
            elif not active:
                state["status"] = "ready_unmodeled"
            elif state["unmodeled_object_ids"]:
                state["status"] = "ready_partial"
    except ValueError as error:
        state["metadata_error"] = str(error)
        if state["ready"]:
            state.update(ready=False, status="invalid_metadata")
    return state


def scene_candidate_mask(model, candidate_mask=None, *, mode="composite"):
    """Select static candidates and/or every active dynamic Gaussian.

    Call with this frame's poses already activated. A static depth/spatial gate
    may restrict static rows, but must never remove active object rows.
    """
    if mode not in _MODES:
        raise ValueError("Scene rendering mode must be static, dynamic, or composite")
    dynamic, obj_ids = _rows(model)
    count = len(dynamic)
    if candidate_mask is None:
        candidate = torch.ones(count, device=dynamic.device, dtype=torch.bool)
    else:
        candidate = torch.as_tensor(candidate_mask, device=dynamic.device)
        if candidate.ndim != 1 or candidate.numel() != count:
            raise ValueError("Scene candidate mask must have shape [number of Gaussians]")
        if candidate.dtype != torch.bool and not bool(((candidate == 0) | (candidate == 1)).all()):
            raise ValueError("Scene candidate mask must contain only boolean values")
        candidate = candidate.bool()
    active_dynamic = torch.zeros_like(dynamic)
    poses = getattr(model, "active_dynamic_obj_poses", None)
    if poses and obj_ids is not None:
        ids = torch.as_tensor(_pose_ids(poses), device=obj_ids.device, dtype=obj_ids.dtype)
        active_dynamic = dynamic & torch.isin(obj_ids, ids).to(dynamic.device)
    if mode == "dynamic":
        return active_dynamic
    static = candidate & ~dynamic
    return static if mode == "static" else static | active_dynamic


def _empty_scene(viewpoint, model, background):
    """Avoid passing an empty selected set through the native rasterizer."""
    xyz = model._xyz
    height, width = int(viewpoint.image_height), int(viewpoint.image_width)
    color = torch.as_tensor(background, device=xyz.device, dtype=xyz.dtype)
    if color.numel() != 3:
        raise ValueError("Scene background must contain three RGB values")
    depth = xyz.new_zeros((1, height, width))
    radii = xyz.new_zeros(len(xyz))
    return dict(render=color.reshape(3, 1, 1).expand(3, height, width).clone(),
                viewspace_points=xyz.new_zeros(xyz.shape),
                visibility_filter=torch.zeros(len(xyz), dtype=torch.bool, device=xyz.device),
                radii=radii, depth=depth, median_depth=depth,
                opacity=depth, render_alpha=depth, mask=depth,
                normal=xyz.new_zeros((3, height, width)),
                n_touched=torch.zeros(len(xyz), dtype=torch.int32, device=xyz.device),
                metric_counts=None)


@torch.no_grad()
def render_scene(renderer, viewpoint, model, pipeline_params, background, config,
                 *, mode="composite", candidate_mask=None):
    """Render one frame from its own pose/time; never update map or optimizers.

    Unresolved/stale observations return ``None`` without invoking the renderer.
    Resolved cameras with no observed dynamic objects still render their static
    scene. Invalid row metadata or candidate shapes raise ``ValueError``.
    """
    if mode not in _MODES:
        raise ValueError("Scene rendering mode must be static, dynamic, or composite")
    state = scene_render_state(viewpoint, model, config)
    if state["status"] == "invalid_metadata":
        raise ValueError(state["metadata_error"])
    if not state["ready"]:
        return None
    with dynamic_render_context(model, viewpoint, config):
        mask = scene_candidate_mask(model, candidate_mask, mode=mode)
        state.update(mode=mode, selected_gaussians=int(mask.sum()))
        if not state["dynamic_enabled"]:
            # A disabled feature cannot resurrect dynamic rows from a loaded
            # snapshot's last active pose. This only changes row selection.
            dynamic, _ = _rows(model)
            mask &= ~dynamic
            state["selected_gaussians"] = int(mask.sum())
        if state["selected_gaussians"] == 0:
            package = _empty_scene(viewpoint, model, background)
        else:
            package = renderer(viewpoint, model, pipeline_params, background, mask=mask)
        if package is not None:
            package["_scene_render"] = state
        return package
