import torch

from utils.logging_utils import Log
from tracking.tracking_depth_cache import lidar_depth_tensor


def _to_depth_tensor(depth_like, device):
    if depth_like is None:
        return None
    if isinstance(depth_like, torch.Tensor):
        depth_tensor = depth_like.to(dtype=torch.float32, device=device)
    else:
        depth_tensor = torch.from_numpy(depth_like).to(dtype=torch.float32, device=device)
    if depth_tensor.ndim == 2:
        depth_tensor = depth_tensor.unsqueeze(0)
    return depth_tensor


def _use_lidar_depth_supervision(config):
    training_cfg = config.get("Training", {}) if isinstance(config, dict) else {}
    return bool(training_cfg.get("use_lidar_depth_supervision", True))


def _get_supervision_depth(viewpoint, device, prefer_lidar=True):
    # Prefer lidar depth when configured and available; otherwise fall back.
    # Returns (depth_tensor, used_lidar_flag)
    if prefer_lidar:
        lidar_depth = getattr(viewpoint, "lidar_depth", None)
        if lidar_depth is not None:
            return lidar_depth_tensor(viewpoint, lidar_depth, device, _to_depth_tensor), True
    return _to_depth_tensor(getattr(viewpoint, "depth", None), device), False


def _depth_valid_mask(gt_depth, shape):
    if gt_depth is None:
        return None
    return (gt_depth > 0.01).view(*shape)


def _nonfinite_tensor_summary(name, tensor):
    """Return a compact tensor diagnostic, evaluated only after a bad loss."""
    if tensor is None:
        return f"{name}=None"
    if not torch.is_tensor(tensor):
        return f"{name}=non_tensor({type(tensor).__name__})"
    detached = tensor.detach()
    finite = torch.isfinite(detached)
    total = int(detached.numel())
    finite_count = int(finite.sum().item())
    if finite_count:
        values = detached[finite]
        return (
            f"{name}(finite={finite_count}/{total}, "
            f"min={float(values.min().item()):.4g}, "
            f"max={float(values.max().item()):.4g})"
        )
    return f"{name}(finite=0/{total})"


def _log_nonfinite_mapping_loss(config, loss, viewpoint, loss_name, tensors):
    """Emit expensive mapping diagnostics only when explicitly enabled."""
    training_cfg = config.get("Training", {}) if isinstance(config, dict) else {}
    if not training_cfg.get("mapping_nonfinite_debug", False):
        return loss
    if torch.isfinite(loss).all():
        return loss
    details = ", ".join(
        _nonfinite_tensor_summary(name, tensor) for name, tensor in tensors
    )
    Log(
        "Non-finite mapping loss component: "
        f"frame={getattr(viewpoint, 'uid', '?')}, component={loss_name}, "
        f"loss={_nonfinite_tensor_summary('loss', loss)}, {details}",
        tag="Mapping",
    )
    return loss


def _no_depth_mask(config, gt_depth, shape):
    depth_pixel_mask = _depth_valid_mask(gt_depth, shape)
    if depth_pixel_mask is None:
        return None

    mode = str(config["Training"].get("no_depth_mask_mode", "sky_like")).lower()
    no_depth_mask = torch.logical_not(depth_pixel_mask)
    if mode == "strict":
        return no_depth_mask

    # For sparse LiDAR, no-depth does not always mean sky. Treat only pixels
    # above the first valid depth in each image column as sky-like no-depth.
    seen_depth_above = depth_pixel_mask.to(torch.int32).cumsum(dim=1) > 0
    return torch.logical_and(no_depth_mask, torch.logical_not(seen_depth_above))


def _rgb_valid_mask(config, gt_image, shape, gt_depth=None, extra_mask=None):
    rgb_boundary_threshold = config["Training"]["rgb_boundary_threshold"]
    rgb_pixel_mask = (gt_image.sum(dim=0) > rgb_boundary_threshold).view(*shape)
    if (
        config["Training"].get("use_no_depth_mask_for_rgb_loss", False)
        and gt_depth is not None
    ):
        no_depth_mask = _no_depth_mask(config, gt_depth, shape)
        if str(config["Training"].get("no_depth_mask_mode", "sky_like")).lower() == "strict":
            depth_pixel_mask = _depth_valid_mask(gt_depth, shape)
            rgb_pixel_mask = torch.logical_and(rgb_pixel_mask, depth_pixel_mask)
        else:
            rgb_pixel_mask = torch.logical_and(
                rgb_pixel_mask, torch.logical_not(no_depth_mask)
            )
    if extra_mask is not None:
        rgb_pixel_mask = torch.logical_and(rgb_pixel_mask, extra_mask.view(*shape))
    return rgb_pixel_mask


def _static_dynamic_mask(config, viewpoint, shape, stage, device):
    training_cfg = config.get("Training", {}) if isinstance(config, dict) else {}
    if not training_cfg.get(f"use_dynamic_mask_for_{stage}", True):
        return None

    dynamic_mask = getattr(viewpoint, "dynamic_image_mask", None)
    if dynamic_mask is None:
        return None

    if isinstance(dynamic_mask, torch.Tensor):
        dynamic_mask = dynamic_mask.to(device=device, dtype=torch.bool)
    else:
        dynamic_mask = torch.from_numpy(dynamic_mask).to(device=device, dtype=torch.bool)
    return torch.logical_not(dynamic_mask.view(*shape))


def _combine_masks(shape, *masks):
    combined = None
    for mask in masks:
        if mask is None:
            continue
        mask = mask.view(*shape)
        combined = mask if combined is None else torch.logical_and(combined, mask)
    return combined


def _no_depth_alpha_loss(config, opacity, gt_depth, shape, extra_mask=None):
    if not config["Training"].get("use_no_depth_alpha_loss", False):
        return opacity.sum() * 0.0
    no_depth_mask = _no_depth_mask(config, gt_depth, shape)
    if no_depth_mask is None:
        return opacity.sum() * 0.0
    if extra_mask is not None:
        no_depth_mask = torch.logical_and(no_depth_mask, extra_mask.view(*shape))

    if no_depth_mask.sum() == 0:
        return opacity.sum() * 0.0

    weight = config["Training"].get("no_depth_alpha_weight", 0.05)
    return float(weight) * opacity[no_depth_mask].mean()


def _horizontal_observation_lifetime_weight(training_cfg, shape, device, dtype):
    _, h, w = shape
    center_weight = float(
        training_cfg.get("observation_lifetime_center_weight", 0.8)
    )
    side_weight = float(training_cfg.get("observation_lifetime_side_weight", 2.0))
    side_start = float(training_cfg.get("observation_lifetime_side_start", 0.55))
    curve_power = float(training_cfg.get("observation_lifetime_curve_power", 1.5))
    side_start = min(max(side_start, 0.0), 0.99)
    curve_power = max(curve_power, 0.1)

    x = torch.linspace(-1.0, 1.0, w, device=device, dtype=dtype).abs()
    ramp = ((x - side_start) / max(1.0 - side_start, 1e-6)).clamp(0.0, 1.0)
    ramp = ramp.pow(curve_power)
    return (center_weight + (side_weight - center_weight) * ramp).view(
        1, 1, w
    ).expand(1, h, w)


def _pose_matrix_from_rt(R, T, device, dtype):
    mat = torch.eye(4, device=device, dtype=dtype)
    mat[:3, :3] = R.to(device=device, dtype=dtype)
    mat[:3, 3] = T.to(device=device, dtype=dtype)
    return mat


def _depth_egomotion_observation_lifetime_weight(
    config, viewpoint, depth, shape, device, dtype
):
    training_cfg = config.get("Training", {}) if isinstance(config, dict) else {}
    if viewpoint is None or depth is None:
        return None

    prev_R = getattr(viewpoint, "observation_lifetime_prev_R", None)
    prev_T = getattr(viewpoint, "observation_lifetime_prev_T", None)
    if prev_R is None or prev_T is None:
        return None

    _, h, w = shape
    depth = depth.detach().to(device=device, dtype=dtype).view(*shape)
    valid_depth = depth > float(
        training_cfg.get("observation_lifetime_min_depth", 0.1)
    )
    max_depth = float(training_cfg.get("observation_lifetime_max_depth", 80.0))
    if max_depth > 0:
        valid_depth = torch.logical_and(valid_depth, depth < max_depth)
    if not torch.any(valid_depth):
        return None

    R_cur = getattr(viewpoint, "R", None)
    T_cur = getattr(viewpoint, "T", None)
    if R_cur is None or T_cur is None:
        return None

    w2c_cur = _pose_matrix_from_rt(R_cur, T_cur, device, dtype)
    w2c_prev = _pose_matrix_from_rt(prev_R, prev_T, device, dtype)
    prev_to_cur = w2c_cur @ torch.linalg.inv(w2c_prev)

    motion_norm = torch.linalg.norm(prev_to_cur[:3, 3])
    if motion_norm < float(
        training_cfg.get("observation_lifetime_min_motion", 1e-4)
    ):
        return None

    ys, xs = torch.meshgrid(
        torch.arange(h, device=device, dtype=dtype),
        torch.arange(w, device=device, dtype=dtype),
        indexing="ij",
    )
    fx = float(getattr(viewpoint, "fx", 1.0))
    fy = float(getattr(viewpoint, "fy", 1.0))
    cx = float(getattr(viewpoint, "cx", (w - 1) * 0.5))
    cy = float(getattr(viewpoint, "cy", (h - 1) * 0.5))

    z = depth[0]
    x_cam = (xs - cx) / max(fx, 1e-6) * z
    y_cam = (ys - cy) / max(fy, 1e-6) * z
    points_cur = torch.stack(
        [x_cam, y_cam, z, torch.ones_like(z)], dim=-1
    ).reshape(-1, 4)
    points_next = (prev_to_cur @ points_cur.T).T[:, :3].reshape(h, w, 3)
    z_next = points_next[..., 2]
    valid_next = z_next > 1e-4

    u_next = fx * points_next[..., 0] / z_next.clamp_min(1e-4) + cx
    v_next = fy * points_next[..., 1] / z_next.clamp_min(1e-4) + cy
    flow_u = u_next - xs
    flow_v = v_next - ys
    flow_mag = torch.sqrt(flow_u.square() + flow_v.square()).clamp_min(1e-4)

    dist_x = torch.where(flow_u >= 0, (w - 1) - xs, xs)
    dist_y = torch.where(flow_v >= 0, (h - 1) - ys, ys)
    time_x = dist_x / flow_u.abs().clamp_min(1e-4)
    time_y = dist_y / flow_v.abs().clamp_min(1e-4)
    time_to_boundary = torch.minimum(time_x, time_y)

    short_time = float(training_cfg.get("observation_lifetime_short_frames", 3.0))
    long_time = float(training_cfg.get("observation_lifetime_long_frames", 15.0))
    long_time = max(long_time, short_time + 1e-3)
    short_lifetime = 1.0 - (
        (time_to_boundary - short_time) / (long_time - short_time)
    ).clamp(0.0, 1.0)

    min_flow = float(training_cfg.get("observation_lifetime_min_flow", 0.05))
    valid = valid_depth[0] & valid_next & (flow_mag >= min_flow)
    if not torch.any(valid):
        return None

    center_weight = float(
        training_cfg.get("observation_lifetime_center_weight", 0.8)
    )
    side_weight = float(training_cfg.get("observation_lifetime_side_weight", 2.0))
    weights = center_weight + (side_weight - center_weight) * short_lifetime

    fallback = _horizontal_observation_lifetime_weight(
        training_cfg, shape, device, dtype
    )[0]
    weights = torch.where(valid, weights, fallback)
    return weights.view(1, h, w)


def _mapping_observation_lifetime_weight(
    config,
    shape,
    device,
    dtype=torch.float32,
    initialization=False,
    viewpoint=None,
    depth=None,
    allow_lidar_sampling=False,
    mode_override=None,
):
    training_cfg = config.get("Training", {}) if isinstance(config, dict) else {}
    use_mapping = training_cfg.get("use_observation_lifetime_mapping_loss", False)
    use_lidar_sampling = training_cfg.get(
        "use_observation_lifetime_lidar_sampling", False
    )
    if not use_mapping and not (allow_lidar_sampling and use_lidar_sampling):
        return None
    if initialization and not training_cfg.get(
        "observation_lifetime_apply_initialization", False
    ):
        return None

    mode = str(
        mode_override
        if mode_override is not None
        else training_cfg.get("observation_lifetime_mode", "horizontal")
    ).lower()
    weights = None
    if mode in {"depth_egomotion", "egomotion", "depth"}:
        weights = _depth_egomotion_observation_lifetime_weight(
            config, viewpoint, depth, shape, device, dtype
        )
    if weights is None:
        weights = _horizontal_observation_lifetime_weight(
            training_cfg, shape, device, dtype
        )

    if training_cfg.get("observation_lifetime_normalize_weight", True):
        weights = weights / weights.mean().clamp_min(1e-6)
    min_weight = float(training_cfg.get("observation_lifetime_min_weight", 0.0))
    max_weight = float(training_cfg.get("observation_lifetime_max_weight", 0.0))
    if min_weight > 0.0 or max_weight > 0.0:
        lower = min_weight if min_weight > 0.0 else -float("inf")
        upper = max_weight if max_weight > 0.0 else float("inf")
        weights = weights.clamp(min=lower, max=upper)
        if training_cfg.get("observation_lifetime_normalize_weight", True):
            weights = weights / weights.mean().clamp_min(1e-6)
    return weights


def get_observation_lifetime_weight(
    config,
    viewpoint,
    depth,
    shape,
    device,
    dtype=torch.float32,
    initialization=False,
):
    training_cfg = config.get("Training", {}) if isinstance(config, dict) else {}
    return _mapping_observation_lifetime_weight(
        config,
        shape,
        device,
        dtype=dtype,
        initialization=initialization,
        viewpoint=viewpoint,
        depth=depth,
        allow_lidar_sampling=True,
        mode_override=training_cfg.get("observation_lifetime_lidar_sampling_mode"),
    )


def _weighted_masked_mean(loss, weights=None, mask=None):
    if weights is None:
        return loss.mean()
    weights = weights.to(device=loss.device, dtype=loss.dtype)
    if mask is not None:
        mask = mask.to(device=loss.device, dtype=loss.dtype)
        weights = weights * mask
    weights = weights.expand_as(loss)
    denom = weights.sum().clamp_min(1e-6)
    return (loss * weights).sum() / denom


def image_gradient(image):
    # Compute image gradient using Scharr Filter
    c = image.shape[0]
    conv_y = torch.tensor(
        [[3, 0, -3], [10, 0, -10], [3, 0, -3]], dtype=torch.float32, device="cuda"
    )
    conv_x = torch.tensor(
        [[3, 10, 3], [0, 0, 0], [-3, -10, -3]], dtype=torch.float32, device="cuda"
    )
    normalizer = 1.0 / torch.abs(conv_y).sum()
    p_img = torch.nn.functional.pad(image, (1, 1, 1, 1), mode="reflect")[None]
    img_grad_v = normalizer * torch.nn.functional.conv2d(
        p_img, conv_x.view(1, 1, 3, 3).repeat(c, 1, 1, 1), groups=c
    )
    img_grad_h = normalizer * torch.nn.functional.conv2d(
        p_img, conv_y.view(1, 1, 3, 3).repeat(c, 1, 1, 1), groups=c
    )
    return img_grad_v[0], img_grad_h[0]


def image_gradient_mask(image, eps=0.01):
    # Compute image gradient mask
    c = image.shape[0]
    conv_y = torch.ones((1, 1, 3, 3), dtype=torch.float32, device="cuda")
    conv_x = torch.ones((1, 1, 3, 3), dtype=torch.float32, device="cuda")
    p_img = torch.nn.functional.pad(image, (1, 1, 1, 1), mode="reflect")[None]
    p_img = torch.abs(p_img) > eps
    img_grad_v = torch.nn.functional.conv2d(
        p_img.float(), conv_x.repeat(c, 1, 1, 1), groups=c
    )
    img_grad_h = torch.nn.functional.conv2d(
        p_img.float(), conv_y.repeat(c, 1, 1, 1), groups=c
    )

    return img_grad_v[0] == torch.sum(conv_x), img_grad_h[0] == torch.sum(conv_y)


def depth_reg(depth, gt_image, huber_eps=0.1, mask=None):
    mask_v, mask_h = image_gradient_mask(depth)
    gray_grad_v, gray_grad_h = image_gradient(gt_image.mean(dim=0, keepdim=True))
    depth_grad_v, depth_grad_h = image_gradient(depth)
    gray_grad_v, gray_grad_h = gray_grad_v[mask_v], gray_grad_h[mask_h]
    depth_grad_v, depth_grad_h = depth_grad_v[mask_v], depth_grad_h[mask_h]

    w_h = torch.exp(-10 * gray_grad_h**2)
    w_v = torch.exp(-10 * gray_grad_v**2)
    err = (w_h * torch.abs(depth_grad_h)).mean() + (
        w_v * torch.abs(depth_grad_v)
    ).mean()
    return err


def get_loss_tracking(config, image, depth, opacity, viewpoint, initialization=False):
    image_ab = (torch.exp(viewpoint.exposure_a)) * image + viewpoint.exposure_b
    gt_depth, used_lidar = _get_supervision_depth(
        viewpoint,
        image.device,
        prefer_lidar=_use_lidar_depth_supervision(config),
    )
    if gt_depth is not None:
        # if used_lidar:
        #     Log(
        #         f"Tracking: Using lidar_depth supervision (frame {getattr(viewpoint, 'uid', '?')})",
        #         tag="Tracking",
        #     )
        return get_loss_tracking_rgbd(
            config, image_ab, depth, opacity, viewpoint, gt_depth=gt_depth
        )
    if config["Training"]["monocular"]:
        return get_loss_tracking_rgb(config, image_ab, depth, opacity, viewpoint)
    return get_loss_tracking_rgbd(config, image_ab, depth, opacity, viewpoint)


def get_loss_tracking_rgb(config, image, depth, opacity, viewpoint):
    gt_image = viewpoint.original_image.to(image.device)
    _, h, w = gt_image.shape
    mask_shape = (1, h, w)
    static_mask = _static_dynamic_mask(
        config, viewpoint, mask_shape, "tracking", gt_image.device
    )
    extra_mask = _combine_masks(mask_shape, viewpoint.grad_mask, static_mask)
    rgb_pixel_mask = _rgb_valid_mask(
        config, gt_image, mask_shape, extra_mask=extra_mask
    )
    l1 = opacity * torch.abs(image * rgb_pixel_mask - gt_image * rgb_pixel_mask)
    return l1.mean()


def get_loss_tracking_rgbd(
    config, image, depth, opacity, viewpoint, initialization=False, gt_depth=None
):
    alpha = config["Training"]["alpha"] if "alpha" in config["Training"] else 0.95

    if gt_depth is None:
        gt_depth = _to_depth_tensor(getattr(viewpoint, "depth", None), image.device)
    if gt_depth is None:
        return get_loss_tracking_rgb(config, image, depth, opacity, viewpoint)

    depth_pixel_mask = _depth_valid_mask(gt_depth, depth.shape)
    opacity_threshold = config["Training"].get("depth_opacity_threshold", 0.95)
    opacity_mask = (opacity > opacity_threshold).view(*depth.shape)

    gt_image = viewpoint.original_image.to(image.device)
    static_mask = _static_dynamic_mask(
        config, viewpoint, depth.shape, "tracking", gt_image.device
    )
    extra_mask = _combine_masks(depth.shape, viewpoint.grad_mask, static_mask)
    rgb_pixel_mask = _rgb_valid_mask(
        config, gt_image, depth.shape, gt_depth=gt_depth, extra_mask=extra_mask
    )
    l1_rgb = opacity * torch.abs(image * rgb_pixel_mask - gt_image * rgb_pixel_mask)
    depth_mask = depth_pixel_mask * opacity_mask
    if static_mask is not None:
        depth_mask = torch.logical_and(depth_mask, static_mask)
    if config["Training"].get("use_tracking_depth_normalization", False):
        from tracking.tracking_depth import normalized_depth_loss
        depth_loss = normalized_depth_loss(depth, gt_depth, depth_mask, config["Training"])
        return (alpha * l1_rgb.mean()
                + float(config["Training"].get("tracking_depth_loss_weight", .005)) * depth_loss)
    l1_depth = torch.abs(depth * depth_mask - gt_depth * depth_mask)
    return alpha * l1_rgb.mean() + (1 - alpha) * l1_depth.mean()


def get_loss_mapping(config, image, depth, viewpoint, opacity, initialization=False):
    if initialization:
        image_ab = image
    else:
        image_ab = (torch.exp(viewpoint.exposure_a)) * image + viewpoint.exposure_b
    gt_depth, used_lidar = _get_supervision_depth(
        viewpoint,
        image.device,
        prefer_lidar=_use_lidar_depth_supervision(config),
    )
    if gt_depth is not None:
        # if used_lidar:
        #     Log(
        #         f"Mapping: Using lidar_depth supervision (frame {getattr(viewpoint, 'uid', '?')})",
        #         tag="Mapping",
        #     )
        return get_loss_mapping_rgbd(
            config,
            image_ab,
            depth,
            viewpoint,
            opacity,
            initialization=initialization,
            gt_depth=gt_depth,
        )
    if config["Training"]["monocular"]:
        return get_loss_mapping_rgb(
            config, image_ab, depth, viewpoint, initialization=initialization
        )
    return get_loss_mapping_rgbd(
        config, image_ab, depth, viewpoint, initialization=initialization
    )


def get_loss_mapping_rgb(config, image, depth, viewpoint, initialization=False):
    gt_image = viewpoint.original_image.cuda()
    _, h, w = gt_image.shape
    mask_shape = (1, h, w)

    static_mask = _static_dynamic_mask(
        config, viewpoint, mask_shape, "mapping", gt_image.device
    )
    rgb_pixel_mask = _rgb_valid_mask(
        config, gt_image, mask_shape, extra_mask=static_mask
    )
    l1_rgb = torch.abs(image * rgb_pixel_mask - gt_image * rgb_pixel_mask)
    region_weight = None
    if config["Training"].get("observation_lifetime_weight_rgb_loss", True):
        region_weight = _mapping_observation_lifetime_weight(
            config,
            mask_shape,
            gt_image.device,
            image.dtype,
            initialization=initialization,
            viewpoint=viewpoint,
            depth=depth,
        )

    loss = _weighted_masked_mean(l1_rgb, weights=region_weight, mask=rgb_pixel_mask)
    return _log_nonfinite_mapping_loss(
        config,
        loss,
        viewpoint,
        "rgb",
        (
            ("image", image),
            ("depth", depth),
            ("gt_image", gt_image),
            ("rgb_mask", rgb_pixel_mask),
            ("region_weight", region_weight),
        ),
    )


def get_loss_mapping_rgbd(
    config, image, depth, viewpoint, opacity=None, initialization=False, gt_depth=None
):
    alpha = config["Training"]["alpha"] if "alpha" in config["Training"] else 0.95

    gt_image = viewpoint.original_image.cuda()

    if gt_depth is None:
        gt_depth = _to_depth_tensor(getattr(viewpoint, "depth", None), image.device)
    if gt_depth is None:
        return get_loss_mapping_rgb(
            config, image, depth, viewpoint, initialization=initialization
        )

    static_mask = _static_dynamic_mask(
        config, viewpoint, depth.shape, "mapping", gt_image.device
    )
    rgb_pixel_mask = _rgb_valid_mask(
        config, gt_image, depth.shape, gt_depth=gt_depth, extra_mask=static_mask
    )
    depth_pixel_mask = _depth_valid_mask(gt_depth, depth.shape)
    if static_mask is not None:
        depth_pixel_mask = torch.logical_and(depth_pixel_mask, static_mask)

    l1_rgb = torch.abs(image * rgb_pixel_mask - gt_image * rgb_pixel_mask)
    l1_depth = torch.abs(depth * depth_pixel_mask - gt_depth * depth_pixel_mask)
    region_weight = _mapping_observation_lifetime_weight(
        config,
        depth.shape,
        gt_image.device,
        image.dtype,
        initialization=initialization,
        viewpoint=viewpoint,
        depth=depth,
    )
    alpha_loss = (
        _no_depth_alpha_loss(config, opacity, gt_depth, depth.shape, extra_mask=static_mask)
        if opacity is not None
        else image.sum() * 0.0
    )

    rgb_weight = (
        region_weight
        if config["Training"].get("observation_lifetime_weight_rgb_loss", True)
        else None
    )
    depth_weight = (
        region_weight
        if config["Training"].get("observation_lifetime_weight_depth_loss", True)
        else None
    )
    rgb_loss = _weighted_masked_mean(
        l1_rgb, weights=rgb_weight, mask=rgb_pixel_mask
    )
    depth_loss = _weighted_masked_mean(
        l1_depth, weights=depth_weight, mask=depth_pixel_mask
    )
    loss = alpha * rgb_loss + (1 - alpha) * depth_loss + alpha_loss
    return _log_nonfinite_mapping_loss(
        config,
        loss,
        viewpoint,
        "rgbd",
        (
            ("rgb_loss", rgb_loss),
            ("depth_loss", depth_loss),
            ("alpha_loss", alpha_loss),
            ("image", image),
            ("depth", depth),
            ("opacity", opacity),
            ("gt_image", gt_image),
            ("gt_depth", gt_depth),
            ("rgb_mask", rgb_pixel_mask),
            ("depth_mask", depth_pixel_mask),
            ("region_weight", region_weight),
        ),
    )


def get_median_depth(depth, opacity=None, mask=None, return_std=False):
    depth = depth.detach().clone()
    opacity = opacity.detach()
    valid = depth > 0
    if opacity is not None:
        valid = torch.logical_and(valid, opacity > 0.95)
    if mask is not None:
        valid = torch.logical_and(valid, mask)
    valid_depth = depth[valid]
    if return_std:
        return valid_depth.median(), valid_depth.std(), valid
    return valid_depth.median()
