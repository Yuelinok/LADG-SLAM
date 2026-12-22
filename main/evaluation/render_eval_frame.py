"""Frame evaluation contracts independent of the CUDA rasterizer.

An empty scene is a background image, not a reason to change the selected frame
population. Invalid render output is explicit in the returned status record.
"""
from contextlib import contextmanager

import torch

from main.dynamic.dynamic_recovery_freeze import render_only_object_ids


@contextmanager
def evaluation_frame_state(frame, model, config, *, camera_pose=None,
                           pose_source="backend_final", dynamic_pose=True):
    """Restore camera and active object state even if rendering raises."""
    previous_r, previous_t = frame.R.detach().clone(), frame.T.detach().clone()
    previous_poses = getattr(model, "active_dynamic_obj_poses", None)
    previous_time = getattr(model, "active_dynamic_time", None)
    previous_recovery = getattr(model, "_recovery_render_only_obj_ids", None)
    setter = getattr(model, "set_active_dynamic_obj_poses", None)
    try:
        if camera_pose is not None:
            frame.update_RT(*camera_pose, source="eval_rendering_" + pose_source + "_pose")
        if dynamic_pose and setter is not None:
            model._recovery_render_only_obj_ids = render_only_object_ids(frame)
            scale = max(float(config.get("Training", {}).get(
                "dynamic_residual_time_scale", 100.)), 1.)
            setter(getattr(frame, "dynamic_obj_poses", None) or {},
                   frame_time=float(getattr(frame, "uid", 0)) / scale)
        yield
    finally:
        if dynamic_pose and setter is not None:
            setter(previous_poses, frame_time=previous_time)
            if previous_recovery is None:
                model.__dict__.pop('_recovery_render_only_obj_ids', None)
            else:
                model._recovery_render_only_obj_ids = previous_recovery
        if camera_pose is not None:
            frame.update_RT(previous_r, previous_t, source="eval_rendering_restore_pose")


def background_package(frame, model, background):
    xyz = model._xyz
    height, width = int(frame.image_height), int(frame.image_width)
    depth = xyz.new_zeros((1, height, width))
    return dict(render=torch.as_tensor(background, device=xyz.device, dtype=xyz.dtype)
                .reshape(3, 1, 1).expand(3, height, width).clone(), depth=depth,
                render_alpha=depth,
                visibility_filter=torch.zeros(len(xyz), device=xyz.device, dtype=torch.bool))


@torch.no_grad()
def render_evaluation_package(renderer, frame, model, pipeline, background, *,
                              current_view_visible_subset=False):
    """Return a scoreable image and its explicit rendering outcome.

    Renderer exceptions propagate after the caller's frame-state context restores
    its state. A renderer returning None or nonfinite pixels has an explicit
    failure status and scores the background, rather than silently disappearing.
    """
    status = dict(render_status="rendered", background_fallback=False,
                  nonfinite_rgb_values=0, visible_gaussians=None)
    package = None
    if len(model._xyz) == 0:
        status.update(render_status="empty_map", background_fallback=True,
                      visible_gaussians=0)
    elif current_view_visible_subset:
        package = renderer(frame, model, pipeline, background)
        if package is not None:
            visible = package.get("visibility_filter")
            if visible is not None:
                visible = visible.detach().bool()
                status["visible_gaussians"] = int(visible.sum())
                if bool(visible.any()):
                    package = renderer(frame, model, pipeline, background, mask=visible)
                else:
                    # The preview is the correct background render. Keep it in
                    # the same metric population as frames with visible rows.
                    status["render_status"] = "no_visible_gaussians"
    else:
        package = renderer(frame, model, pipeline, background)
    if package is None:
        if status["render_status"] != "empty_map":
            status["render_status"] = "renderer_returned_none"
        status["background_fallback"] = True
        return background_package(frame, model, background), status
    image = package.get("render")
    expected = (3, int(frame.image_height), int(frame.image_width))
    if not torch.is_tensor(image) or tuple(image.shape) != expected:
        status.update(render_status="invalid_render_shape", background_fallback=True)
        return background_package(frame, model, background), status
    nonfinite = int((~torch.isfinite(image)).sum())
    if nonfinite:
        status.update(render_status="nonfinite_render", background_fallback=True,
                      nonfinite_rgb_values=nonfinite)
        return background_package(frame, model, background), status
    return package, status
