"""Per-camera dynamic rendering and its independent reconstruction objective.

Camera poses are immutable observations supplied by the backend.  Rendering a
historical camera must never mutate the live object registry.  Packed models
and indexed leaves share the residual network; its optimizer always belongs to
the global model and is advanced separately from row-wise Gaussian Adam.
"""

from contextlib import contextmanager

import cv2
import numpy as np
import torch

from main.dynamic.dynamic_recovery_freeze import render_only_object_ids


def _training(config):
    return config.get("Training", {}) if isinstance(config, dict) else {}


@contextmanager
def dynamic_render_context(model, viewpoint, config):
    """Activate this camera's object poses/time and restore state on every exit.

    An empty dictionary is intentional: no observed objects means no dynamic
    Gaussians are visible. ``None`` is reserved for pose-free map snapshots.
    """
    setter = getattr(model, "set_active_dynamic_obj_poses", None)
    if setter is None or not _training(config).get("use_dynamic_gaussians", False):
        yield model
        return
    previous_poses = getattr(model, "active_dynamic_obj_poses", None)
    previous_time = getattr(model, "active_dynamic_time", None)
    previous_recovery = getattr(model, '_recovery_render_only_obj_ids', None)
    previous_rows = getattr(model, "_dynamic_render_row_cache", None)
    scale = max(float(_training(config).get("dynamic_residual_time_scale", 100.0)), 1.0)
    poses = getattr(viewpoint, "dynamic_obj_poses", None) or {}
    try:
        model._dynamic_render_row_cache = {}
        model._recovery_render_only_obj_ids = render_only_object_ids(viewpoint)
        setter(poses, frame_time=float(getattr(viewpoint, "uid", 0)) / scale)
        yield model
    finally:
        setter(previous_poses, frame_time=previous_time)
        if previous_rows is None:
            model.__dict__.pop("_dynamic_render_row_cache", None)
        else:
            model._dynamic_render_row_cache = previous_rows
        if previous_recovery is None:
            model.__dict__.pop('_recovery_render_only_obj_ids', None)
        else:
            model._recovery_render_only_obj_ids = previous_recovery


def _numpy(value):
    return value.detach().cpu().numpy() if torch.is_tensor(value) else np.asarray(value)


def _tensor_version(value):
    try:
        return getattr(value, "_version", None)
    except RuntimeError:
        # Inference snapshots intentionally do not maintain version counters.
        return None


def modeled_dynamic_image_mask(viewpoint, modeled_obj_ids, config):
    """CPU mask of observed boxes whose object already has a Gaussian model.

    Box coordinates and calibration are immutable camera observations. Keep one
    cached mask per camera, replacing it when the modeled set or camera payload
    changes, rather than retaining every set seen during a long map lifetime.
    Lightweight callers without box metadata retain the original mask.
    """
    if _training(config).get("use_dynamic_reconstruction_mask", False):
        from main.dynamic.dynamic_masks import reconstruction_dynamic_mask
        return reconstruction_dynamic_mask(
            viewpoint, config, object_ids=modeled_obj_ids, include_candidates=False)
    original = getattr(viewpoint, "dynamic_image_mask", None)
    if original is None:
        return None
    boxes = getattr(viewpoint, "dynamic_boxes3d", None)
    if boxes is None:
        return original
    height, width = int(viewpoint.image_height), int(viewpoint.image_width)
    dataset_cfg = config.get("Dataset", {})
    radius = max(0, int(dataset_cfg.get(
        "dynamic_image_mask_dilate", dataset_cfg.get("dynamic_box_dilate", 0))))
    modeled_ids = tuple(sorted(int(obj_id) for obj_id in modeled_obj_ids))
    extrinsic = getattr(viewpoint, "lidar_extrinsic", None)
    key = (modeled_ids, id(boxes), len(boxes), id(original),
           _tensor_version(original), id(extrinsic),
           height, width, float(viewpoint.fx), float(viewpoint.fy),
           float(viewpoint.cx), float(viewpoint.cy), radius)
    cached = getattr(viewpoint, "_dynamic_training_mask_cache", None)
    if cached is not None and cached[0] == key:
        return cached[1]

    mask = np.zeros((height, width), dtype=np.uint8)
    if extrinsic is not None:
        transform = _numpy(extrinsic).astype(np.float32, copy=False)
        if transform.shape == (4, 4):
            for box in boxes:
                if box.get('_observation_recovery_render_only', False):
                    continue
                if int(box.get("id", -1)) not in modeled_ids:
                    continue
                corners = box.get("corners", None)
                if corners is None:
                    continue
                corners = _numpy(corners).astype(np.float32, copy=False)
                if corners.ndim != 2 or corners.shape[1] != 3 or len(corners) < 3:
                    continue
                homogeneous = np.concatenate((corners, np.ones((len(corners), 1), np.float32)), axis=1)
                points_camera = (transform @ homogeneous.T).T[:, :3]
                valid = np.isfinite(points_camera).all(axis=1) & (points_camera[:, 2] > .1)
                if np.count_nonzero(valid) < 3:
                    continue
                points_camera = points_camera[valid]
                u = float(viewpoint.fx) * points_camera[:, 0] / points_camera[:, 2] + float(viewpoint.cx)
                v = float(viewpoint.fy) * points_camera[:, 1] / points_camera[:, 2] + float(viewpoint.cy)
                if u.max() < 0 or u.min() >= width or v.max() < 0 or v.min() >= height:
                    continue
                projected = np.stack((np.clip(u, 0, width - 1),
                                      np.clip(v, 0, height - 1)), axis=1).astype(np.int32)
                cv2.fillConvexPoly(mask, cv2.convexHull(projected), 1)
    if radius and mask.any():
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
        mask = cv2.dilate(mask, kernel, iterations=1)
    base_mask = _numpy(original)
    mask = mask.astype(bool)
    if base_mask.size == height * width:
        mask &= base_mask.reshape(height, width).astype(bool)
    else:
        mask.fill(False)
    viewpoint._dynamic_training_mask_cache = (key, mask)
    return mask


def _loss_image_window(value, shape, window):
    if value is None or window is None:
        return value
    if not torch.is_tensor(value):
        value = np.asarray(value)
    pixels = value.numel() if torch.is_tensor(value) else value.size
    if pixels != shape[0] * shape[1]:
        return None
    # Slice CPU depth and supervision masks before transferring them to CUDA.
    return value.reshape(shape)[window]


def dynamic_reconstruction_loss(package, viewpoint, config, mask=None, *, defer_stats=False,
                                bounds=None):
    """Supervise dynamic pixels independently of the static mapping mask.

    Invalid pixels are selected out before arithmetic so masked NaNs cannot
    leak into the loss or gradients. Measured raw LiDAR depth takes precedence
    over completed depth, whose dynamic region may already have been removed.
    """
    image = package["render"]
    zero = image.reshape(-1)[:0].sum()
    if mask is None:
        mask = getattr(viewpoint, "dynamic_image_mask", None)
    if mask is None:
        return zero, {}
    shape = image.shape[-2:]
    window = None
    exposure = bool(config.get("Backend", {}).get("Mapping", {}).get("apply_exposure", False))
    target = getattr(viewpoint, "original_image", None)
    if bounds is not None and target is not None and target.shape[-2:] == shape:
        # Only scalar exposure broadcasts unchanged over a cropped image.
        scalar_exposure = not exposure or all(
            getattr(value, "numel", lambda: 1)() == 1
            for value in (viewpoint.exposure_a, viewpoint.exposure_b)
        )
        x0, y0, x1, y1 = bounds
        if scalar_exposure and 0 <= x0 < x1 <= shape[1] and 0 <= y0 < y1 <= shape[0]:
            window = (slice(y0, y1), slice(x0, x1))
            image = image[..., window[0], window[1]]
            target = target[..., window[0], window[1]]
    mask = _loss_image_window(mask, shape, window)
    if mask is None:
        return zero, {}
    mask = torch.as_tensor(mask, dtype=torch.bool, device=image.device)
    if mask.numel() != image.shape[-2] * image.shape[-1]:
        return zero, {}
    mask = mask.reshape(1, *image.shape[-2:])
    target = target.to(image).clamp(0.0, 1.0)
    finite_rgb = torch.isfinite(target).all(dim=0, keepdim=True)
    rgb_mask = mask & finite_rgb
    cfg = _training(config)
    predicted = image
    if exposure:
        predicted = torch.exp(viewpoint.exposure_a) * torch.where(rgb_mask, image, 0.0) + viewpoint.exposure_b
    rgb_error = torch.where(rgb_mask, predicted, 0.0) - torch.where(rgb_mask, target, 0.0)
    rgb_loss = rgb_error.abs().sum() / (rgb_mask.sum().clamp_min(1) * image.shape[0])
    rgb_mse = rgb_error.square().sum() / (rgb_mask.sum().clamp_min(1) * image.shape[0])
    from main.dynamic.dynamic_config import dynamic_rgb_mse_weight
    mse_weight = dynamic_rgb_mse_weight(cfg)
    depth_loss = zero
    alpha_loss = zero
    valid_depth = 0
    rendered_depth = package.get("depth", None)
    depth_value = next((getattr(viewpoint, name, None)
                        for name in ("lidar_depth_raw", "lidar_depth", "depth")
                        if getattr(viewpoint, name, None) is not None), None)
    rendered_depth = _loss_image_window(rendered_depth, shape, window)
    depth_value = _loss_image_window(depth_value, shape, window)
    if rendered_depth is not None and depth_value is not None:
        target_depth = torch.as_tensor(depth_value, device=image.device, dtype=image.dtype)
        if target_depth.numel() == mask.numel() and rendered_depth.numel() == mask.numel():
            target_depth = target_depth.reshape_as(mask)
            prediction_depth = rendered_depth.reshape_as(mask)
            depth_mask = mask & torch.isfinite(target_depth) & (target_depth > 0)
            # A missing render still has an error; do not let the model hide a
            # difficult measured pixel by returning depth zero.
            depth_error = (torch.where(depth_mask, prediction_depth, 0.0)
                           - torch.where(depth_mask, target_depth, 0.0))
            depth_loss = depth_error.abs().sum() / depth_mask.sum().clamp_min(1)
            valid_depth = depth_mask.sum().detach()
    # Joint alpha can be close to one solely because of the static background.
    # Only a labeled contribution pass measures this object's visible coverage.
    alpha = package.get("dynamic_contribution_alpha")
    alpha_available = int(alpha is not None)
    alpha = _loss_image_window(alpha, shape, window)
    if (float(cfg.get("dynamic_alpha_loss_weight", 0.0)) > 0.0
            and alpha is not None and alpha.numel() == mask.numel()):
        # Coverage is supervised only on the tight, observed object foreground.
        # The separate static objective owns the surrounding wall and ground.
        alpha = alpha.reshape_as(mask)
        target_alpha = min(max(float(cfg.get("dynamic_alpha_target", .9)), 0.0), 1.0)
        deficit = (target_alpha - torch.where(rgb_mask, alpha, target_alpha)).clamp_min(0)
        alpha_loss = deficit.sum() / rgb_mask.sum().clamp_min(1)
    loss = (float(cfg.get("dynamic_rgb_loss_weight", 1.0)) * rgb_loss
            + float(cfg.get("dynamic_depth_loss_weight", 0.005)) * depth_loss
            + float(cfg.get("dynamic_alpha_loss_weight", 0.0)) * alpha_loss)
    # Keep the disabled path byte-for-byte compatible in its arithmetic:
    # even a finite L1 error can overflow when squared, and 0 * inf is NaN.
    weighted_mse = zero
    if mse_weight > 0.0:
        weighted_mse = mse_weight * rgb_mse
        loss = loss + weighted_mse
    stats = dict(dynamic_rgb_l1=rgb_loss.detach(),
                 dynamic_rgb_mse=rgb_mse.detach(),
                 dynamic_rgb_mse_weighted=weighted_mse.detach(),
                 dynamic_depth_l1=depth_loss.detach(),
                 dynamic_alpha_deficit=alpha_loss.detach(),
                 dynamic_alpha_available=alpha_available,
                 dynamic_valid_pixels=rgb_mask.sum().detach(),
                 dynamic_valid_depth_pixels=valid_depth)
    return loss, (stats if defer_stats else _read_dynamic_stats(stats))


def _read_dynamic_stats(stats):
    # Logging counts and scalar losses in one device read avoids synchronizing
    # CUDA separately for every vehicle and every term.
    names = [key for key, value in stats.items() if torch.is_tensor(value)]
    if not names:
        return stats
    example = next(value for key, value in stats.items() if torch.is_tensor(value))
    values = torch.stack([stats[key].to(device=example.device, dtype=torch.float64)
                          for key in names]).detach().cpu().tolist()
    return dict(stats, **{key: int(value) if key.endswith("_pixels") else value
                          for key, value in zip(names, values)})


def _trusted_object_ids(viewpoint, modeled_ids):
    """Predicted/rejected observations may occlude, but cannot own supervision."""
    blocked = set(getattr(viewpoint, 'render_only_dynamic_obj_ids', ()))
    for box in (getattr(viewpoint, 'dynamic_boxes3d', None) or []):
        quality = box.get('_dynamic_pose_quality') or {}
        status = quality.get('status') if isinstance(quality, dict) else None
        if (box.get('predicted', False) or box.get('_observation_recovery_render_only', False)
                or status in ('predicted', 'unavailable', 'rejected')):
            blocked.add(int(box.get('id', -1)))
    return tuple(obj_id for obj_id in modeled_ids if obj_id not in blocked)


def _owned_reconstruction_loss(renderer, viewpoint, model, pipeline_params, background,
                               config, package, modeled_ids):
    from main.dynamic.dynamic_owned_render import render_owned_dynamic

    settings = _training(config)
    use_roi = settings.get("dynamic_training_loss_roi", False)
    height, width = package["render"].shape[-2:]
    masks = []
    for obj_id in modeled_ids:
        value = modeled_dynamic_image_mask(viewpoint, [obj_id], config)
        if value is None:
            continue
        mask = np.asarray(_numpy(value), dtype=bool)
        count = int(np.count_nonzero(mask))
        if not count:
            continue
        bounds = None
        if use_roi and mask.size == height * width:
            support = np.ascontiguousarray(mask.reshape(height, width)).view(np.uint8)
            x, y, w, h = cv2.boundingRect(support)
            bounds = (x, y, x + w, y + h)
        masks.append((obj_id, mask, count, bounds))
    if not masks:
        return package['render'].reshape(-1)[:0].sum(), {}
    # All occluders in raster tiles that can reach a loss pixel participate.
    loss_roi = None
    boxes = [bounds for _, _, _, bounds in masks]
    if getattr(renderer, "supports_loss_roi", False) and all(box is not None for box in boxes):
        loss_roi = (min(b[0] for b in boxes), min(b[1] for b in boxes),
                    max(b[2] for b in boxes), max(b[3] for b in boxes))
    full_view_visibility = None
    if (settings.get("dynamic_training_compact_auxiliary", False)
            and getattr(renderer, "supports_auxiliary_visibility", False)):
        # The fixed-camera primary render uses the same geometry and a full
        # image. Any row with radius zero cannot intersect an auxiliary ROI.
        visibility = package['visibility_filter']
        minimum_rows = int(settings.get("dynamic_training_compact_min_points", 0))
        if visibility.numel() >= minimum_rows:
            minimum_free_mib = int(settings.get("dynamic_training_compact_minimum_free_mib", 0))
            if (minimum_free_mib <= 0
                    or (visibility.is_cuda
                        and torch.cuda.mem_get_info(visibility.device)[0] < minimum_free_mib * 1024**2)):
                full_view_visibility = visibility
    owned_package, contributions = render_owned_dynamic(
        renderer, viewpoint, model, pipeline_params, background,
        [obj_id for obj_id, _, _, _ in masks], viewspace_points=package.get('viewspace_points'),
        loss_roi=loss_roi,
        marker_color_only=settings.get("dynamic_training_marker_color_only", False),
        reuse_geometry=settings.get("dynamic_training_reuse_geometry", False),
        full_view_visibility=full_view_visibility,
        share_owned_storage=(settings.get("dynamic_training_share_owned_storage", False)
                             and getattr(renderer, "supports_auxiliary_visibility", False)))
    if owned_package is None:
        return package['render'].reshape(-1)[:0].sum(), {}
    # Old payloads may have only a union mask and no instance observations.
    # Do not incorrectly demand that every object covers that same union.
    if getattr(viewpoint, 'dynamic_boxes3d', None) is None and len(masks) > 1:
        owned_package['dynamic_contribution_alpha'] = sum(contributions.values())
        loss, stats = dynamic_reconstruction_loss(
            owned_package, viewpoint, config, mask=masks[0][1], defer_stats=True,
            bounds=masks[0][3])
    else:
        total = sum(count for _, _, count, _ in masks)
        loss = package['render'].reshape(-1)[:0].sum()
        stats = {}
        object_stats = []
        for obj_id, mask, count, bounds in masks:
            owned_package['dynamic_contribution_alpha'] = contributions[obj_id]
            obj_loss, values = dynamic_reconstruction_loss(
                owned_package, viewpoint, config, mask=mask, defer_stats=True, bounds=bounds)
            weight = count / total
            loss = loss + weight * obj_loss
            object_stats.append((weight, values))
        # Accumulate the reporting values with their original Python precision.
        for key in object_stats[0][1]:
            values = [v[key] for _, v in object_stats]
            if all(not torch.is_tensor(v) for v in values):
                stats[key] = sum(v if key.endswith('_pixels') else weight * v
                                 for (weight, _), v in zip(object_stats, values))
            else:
                weighted = [
                    torch.as_tensor(v, device=loss.device, dtype=torch.float64)
                    * (1.0 if key.endswith('_pixels') else weight)
                    for (weight, _), v in zip(object_stats, values)
                ]
                stats[key] = sum(weighted)
    stats['dynamic_supervised_objects'] = len(masks)
    stats['dynamic_auxiliary_passes'] = 1 + (len(masks) + 2) // 3
    return loss, stats


def render_static_training_state(renderer, viewpoint, model, pipeline_params, background):
    """Render the static objective alone on steps assigned to background mapping."""
    previous = getattr(model, "active_dynamic_obj_poses", None)
    time = getattr(model, "active_dynamic_time", None)
    recovery = getattr(model, "_recovery_render_only_obj_ids", None)
    try:
        model.set_active_dynamic_obj_poses({}, frame_time=time)
        model._recovery_render_only_obj_ids = frozenset()
        return renderer(viewpoint, model, pipeline_params, background)
    finally:
        model.set_active_dynamic_obj_poses(previous, frame_time=time)
        if recovery is None:
            model.__dict__.pop("_recovery_render_only_obj_ids", None)
        else:
            model._recovery_render_only_obj_ids = recovery


def render_with_dynamic_state(renderer, viewpoint, model, pipeline_params,
                              background, config, *, training=False):
    """Render and build dynamic losses while the camera's poses remain active."""
    with dynamic_render_context(model, viewpoint, config):
        cfg = _training(config)
        if training and cfg.get('use_dynamic_gaussians', False):
            from main.dynamic.dynamic_recovery_freeze import prepare_recovery_training
            poses = getattr(model, 'active_dynamic_obj_poses', None) or {}
            prepare_recovery_training(model, viewpoint, _trusted_object_ids(viewpoint, tuple(poses)))
        package = renderer(viewpoint, model, pipeline_params, background)
        if package is not None and training and cfg.get("use_dynamic_gaussians", False):
            poses = getattr(model, "active_dynamic_obj_poses", None)
            dynamic = getattr(model, "dygs", None)
            obj_ids = getattr(model, "dynamic_obj_ids", None)
            modeled_ids = ()
            if poses and torch.is_tensor(dynamic) and torch.is_tensor(obj_ids) and len(dynamic) == len(obj_ids):
                select = getattr(model, "dynamic_object_rows", None)
                if select is not None:
                    modeled_ids = tuple(i for i in sorted(poses) if select(i).numel())
                else:
                    ids = torch.as_tensor(list(poses), device=obj_ids.device, dtype=obj_ids.dtype)
                    active = dynamic.to(obj_ids.device).bool() & torch.isin(obj_ids, ids)
                    modeled_ids = tuple(int(i) for i in torch.unique(obj_ids[active]).cpu().tolist())
            modeled_ids = _trusted_object_ids(viewpoint, modeled_ids)
            frozen = getattr(model, '_training_frozen_dynamic_obj_ids', None) or ()
            modeled_ids = tuple(i for i in modeled_ids if i not in frozen)
            if not modeled_ids:
                return package
            loss, stats = _owned_reconstruction_loss(
                renderer, viewpoint, model, pipeline_params, background, config, package, modeled_ids)
            regularizer = getattr(model, "dynamic_residual_regularization", None)
            if regularizer is not None and cfg.get("use_dynamic_residual_mlp", False):
                # A recovery/failed pose cannot authorize residual regularization
                # merely by being present in the joint render's active poses.
                all_poses = getattr(model, 'active_dynamic_obj_poses', None)
                all_time = getattr(model, 'active_dynamic_time', None)
                setter = getattr(model, 'set_active_dynamic_obj_poses', None)
                try:
                    if setter is not None:
                        setter({i: all_poses[i] for i in modeled_ids}, frame_time=all_time)
                    residual_loss = regularizer()
                finally:
                    if setter is not None:
                        setter(all_poses, frame_time=all_time)
                loss = loss + float(cfg.get("dynamic_residual_reg_weight", 0.1)) * residual_loss
                stats["dynamic_residual_l2"] = residual_loss.detach()
            canonical_regularizer = getattr(model, 'dynamic_canonical_regularization', None)
            if canonical_regularizer is not None:
                all_poses, all_time = model.active_dynamic_obj_poses, model.active_dynamic_time
                try:
                    model.set_active_dynamic_obj_poses({i: all_poses[i] for i in modeled_ids}, frame_time=all_time)
                    canonical_loss = canonical_regularizer()
                finally:
                    model.set_active_dynamic_obj_poses(all_poses, frame_time=all_time)
                loss = loss + float(cfg.get('dynamic_canonical_reg_weight', 1.)) * canonical_loss
                stats['dynamic_canonical_l2'] = canonical_loss.detach()
            package["_dynamic_training_loss"] = loss
            package["_dynamic_training_stats"] = _read_dynamic_stats(stats)
        return package


def zero_dynamic_residual_grads(model):
    optimizer = getattr(model, "dynamic_residual_optimizer", None)
    if optimizer is not None:
        optimizer.zero_grad(set_to_none=True)


def step_dynamic_residual(model):
    """Advance the shared MLP once per image update, including indexed leaves."""
    optimizer = getattr(model, "dynamic_residual_optimizer", None)
    if optimizer is not None:
        try:
            optimizer.step()
        finally:
            optimizer.zero_grad(set_to_none=True)


@contextmanager
def dynamic_optimizer_scope(model):
    """Prevent partial/failed training rounds from retaining residual graphs."""
    zero_dynamic_residual_grads(model)
    try:
        yield
    finally:
        zero_dynamic_residual_grads(model)
