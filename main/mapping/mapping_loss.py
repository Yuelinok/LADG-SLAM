"""Photometric and depth objective used by the Gaussian mapper."""

import math
from typing import Any, Optional, Tuple

import torch

from gaussian_splatting.utils.loss_utils import masked_ssim


def _depth_tensor(value: Any, reference: torch.Tensor) -> Optional[torch.Tensor]:
    if value is None:
        return None
    value = torch.as_tensor(value, dtype=reference.dtype, device=reference.device)
    while value.ndim > 2 and value.shape[0] == 1:
        value = value[0]
    if value.ndim != 2:
        return None
    return value.unsqueeze(0)


def measured_sky_depth(viewpoint):
    """Prefer the unfiltered sparse scan. Older cameras may only carry mapping LiDAR."""
    if hasattr(viewpoint, "lidar_depth_measured"):
        return viewpoint.lidar_depth_measured
    raw = getattr(viewpoint, "lidar_depth_raw", None)
    return raw if raw is not None else getattr(viewpoint, "lidar_depth", None)


def sky_free_space_mask(depth: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
    """Pixels above the first measured LiDAR return in each column (H×W or 1×H×W).

    An empty column is exterior if other columns have returns, matching the
    mapper's sky_like rule. An entirely missing scan supplies no free-space evidence.
    """
    if depth is None:
        return None
    if depth.ndim != 2 and not (depth.ndim == 3 and depth.shape[0] == 1):
        raise ValueError("Expected one H×W LiDAR depth map")
    valid = torch.isfinite(depth) & (depth > 0.01)
    return (valid.cumsum(dim=-2, dtype=torch.int32) == 0) & valid.any()


def _sky_optical_loss(alpha, sky, target_transmittance):
    """Mean one-sided optical-depth excess, with its tangent past alpha = 0.5.

    The tangent bounds the derivative with respect to rendered alpha by two
    while retaining a positive gradient even for an opaque foreground splat.
    """
    if not 0.0 < target_transmittance <= 1.0:
        raise ValueError("sky_free_space_target_transmittance must be in (0, 1]")
    selected = torch.where(sky, alpha, 0.0)
    if selected.dtype in (torch.float16, torch.bfloat16):
        selected = selected.float()
    optical = -torch.log1p(-selected.clamp_max(0.5)) + 2.0 * (selected - 0.5).relu()
    limit = 1.0 - target_transmittance
    target = -math.log1p(-min(limit, 0.5)) + 2.0 * max(0.0, limit - 0.5)
    count = sky.sum()
    denominator = count.clamp_min(1)
    return (optical - target).relu().sum() / denominator, count, selected.sum() / denominator


def _dilate_pixels(mask, radius):
    if radius == 0:
        return mask
    width = 2 * radius + 1
    # The two one-dimensional passes give the same square neighborhood with
    # less work on full-resolution images.
    data = mask.unsqueeze(0).float()
    data = torch.nn.functional.max_pool2d(data, (1, width), stride=1, padding=(0, radius))
    data = torch.nn.functional.max_pool2d(data, (width, 1), stride=1, padding=(radius, 0))
    return data.squeeze(0).bool()


def _exterior_rgb_mask(measured, alpha, foreground, semantic_sky, options):
    """Use current-frame sparse LiDAR and detached coverage to select RGB supervision."""
    if measured is None or measured.shape != alpha.shape:
        return None
    hits = torch.isfinite(measured) & (measured > .1)
    coverage = alpha.detach()
    exterior = (foreground & ~_dilate_pixels(hits, 3) & hits.any()
                & torch.isfinite(coverage)
                & (coverage >= options.get("non_sky_exterior_min_alpha", .9)))
    margin = options.get("non_sky_exterior_sky_margin_down_px", 0)
    if margin:
        # Pad above so a sky pixel excludes only rows below it in the same column.
        sky = torch.nn.functional.pad(semantic_sky.unsqueeze(0).float(), (0, 0, margin, 0))
        expanded = torch.nn.functional.max_pool2d(sky, (margin + 1, 1), stride=1)
        exterior &= ~expanded.squeeze(0).bool()
    return exterior


def _semantic_sky_terms(viewpoint, alpha, rgb, reference, semantic_sky, static, options, diagnostics):
    if semantic_sky is None:
        raise ValueError("Semantic free-space training requires an observed SAM2 sky mask")
    if alpha.shape != semantic_sky.shape:
        raise ValueError("Semantic free-space training requires full-image native alpha")

    sky = ~_dilate_pixels(~semantic_sky, options["sky_boundary_px"])
    rim = _dilate_pixels(semantic_sky, options["non_sky_rim_px"]) & ~semantic_sky
    if static is not None:
        sky = sky & static
        rim = rim & static
    exterior_weight = options.get("non_sky_exterior_rgb_weight", 0.)
    measured = None
    if options["veto_measured_lidar"] or exterior_weight:
        measured = getattr(viewpoint, "lidar_depth_measured",
                           getattr(viewpoint, "lidar_depth_raw", None))
        measured = _depth_tensor(measured, alpha)
    if options["veto_measured_lidar"]:
        if measured is not None and measured.shape == sky.shape:
            returns = torch.isfinite(measured) & (measured > .01)
            sky = sky & ~_dilate_pixels(returns, 1)

    free_weight = options["free_space_weight"]
    if free_weight > 0 and torch.is_grad_enabled() and not alpha.requires_grad:
        raise ValueError("Semantic free-space training requires differentiable native alpha")
    sky_loss, sky_count, sky_mean = _sky_optical_loss(
        alpha, sky, options["free_space_target_transmittance"]
    )
    foreground = ~semantic_sky & torch.isfinite(rgb.detach()).all(dim=0, keepdim=True)
    if static is not None:
        foreground = foreground & static
    rim = rim & foreground
    # A fixed SAM2 foreground population protects color even when the
    # mapping-rendered depth changes or becomes invalid at a silhouette.
    color_mask = foreground if options["non_sky_full_weight"] else rim
    exterior = None
    if exterior_weight:
        exterior = _exterior_rgb_mask(measured, alpha, foreground, semantic_sky, options)
        if exterior is not None and not options["non_sky_full_weight"]:
            color_mask = color_mask | exterior
    difference = torch.where(color_mask, rgb, 0.).clamp(0, 1) - torch.where(color_mask, reference, 0.)
    squared = difference.square()
    rim_count = rim.sum()
    rim_mse = torch.where(rim, squared, 0.).sum() / (rim_count.clamp_min(1) * rgb.shape[0])
    loss = free_weight * sky_loss + options["non_sky_rim_weight"] * rim_mse
    if options["non_sky_full_weight"]:
        foreground_mse = squared.sum() / (foreground.sum().clamp_min(1) * rgb.shape[0])
        loss = loss + options["non_sky_full_weight"] * foreground_mse
    exterior_stats = ()
    if exterior_weight:
        exterior_count = sky_count.new_zeros(())
        exterior_mse = rim_mse.new_zeros(())
        if exterior is not None:
            exterior_count = exterior.sum()
            exterior_mse = torch.where(exterior, squared, 0.).sum() / (
                exterior_count.clamp_min(1) * rgb.shape[0])
            loss = loss + exterior_weight * exterior_mse
        exterior_stats = (exterior_mse.detach(), exterior_count.to(alpha.dtype))
    if not diagnostics:
        return loss, {}
    occupied = ((alpha.detach() > .05) & sky).sum() / sky_count.clamp_min(1)
    values = torch.stack((sky_loss.detach(), sky_mean.detach(), occupied,
                          rim_mse.detach(), sky_count.to(alpha.dtype),
                          rim_count.to(alpha.dtype), *exterior_stats)).cpu().tolist()
    stats = dict(semantic_sky_loss=values[0], semantic_sky_mean_alpha=values[1],
                 semantic_sky_occupied=values[2], semantic_non_sky_rim_mse=values[3],
                 semantic_sky_rays=int(values[4]), semantic_non_sky_rim_rays=int(values[5]))
    if exterior_stats:
        stats.update(semantic_exterior_rgb_mse=values[6], semantic_exterior_rgb_pixels=int(values[7]))
    return loss, stats


def _static_mask(viewpoint: Any, reference: torch.Tensor) -> Optional[torch.Tensor]:
    bound_config = getattr(viewpoint, "_dynamic_reconstruction_config", {})
    if bound_config.get("Training", {}).get("use_dynamic_reconstruction_mask", False):
        from main.dynamic.dynamic_masks import reconstruction_dynamic_mask
        value = reconstruction_dynamic_mask(viewpoint, bound_config)
    else:
        value = getattr(viewpoint, "dynamic_image_mask", None)
    if value is None:
        return None
    value = torch.as_tensor(value, dtype=torch.bool, device=reference.device)
    if tuple(value.shape[-2:]) != tuple(reference.shape[-2:]):
        return None
    return ~value.view(1, *reference.shape[-2:])


def build_reconstruction_mask(
    gt_image: torch.Tensor,
    gt_depth: Optional[torch.Tensor],
    rendered_depth: torch.Tensor,
    rendered_alpha: torch.Tensor,
    viewpoint: Any,
    rgb_boundary_threshold: float = 0.01,
    no_depth_mode: str = "sky_like",
    far_depth_max: float = 0.0,
    use_rendered_far_mask: bool = True,
    apply_grad_mask: bool = True,
    semantic_sky_mask: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Build the RGB supervision mask and the region whose alpha must be removed.

    ``sky_like`` treats only no-depth pixels above the first valid depth in
    each column as sky.  ``strict`` treats every no-depth pixel as invalid.
    A semantic sky mask replaces the no-return rule for color supervision.
    Sky opacity is then handled by the separate online sky optimizer.
    ``apply_grad_mask=True`` preserves the original helper's hard gradient
    mask. Gaussian mapping explicitly disables it by default so static,
    low-texture surfaces receive color supervision too.
    """

    shape = (1, gt_image.shape[-2], gt_image.shape[-1])
    rgb_mask = (gt_image.sum(dim=0) > float(rgb_boundary_threshold)).view(*shape)
    grad_mask = getattr(viewpoint, "grad_mask", None)
    if apply_grad_mask and grad_mask is not None:
        grad_mask = torch.as_tensor(
            grad_mask, dtype=torch.bool, device=gt_image.device
        ).view(*shape)
        rgb_mask &= grad_mask
    static_mask = _static_mask(viewpoint, gt_image)
    if static_mask is not None:
        rgb_mask &= static_mask
    if semantic_sky_mask is not None:
        rgb_mask &= ~semantic_sky_mask

    invalid_alpha = torch.zeros(shape, dtype=torch.bool, device=gt_image.device)
    if gt_depth is not None:
        depth_valid = torch.isfinite(gt_depth) & (gt_depth > 0.01)
        if semantic_sky_mask is None:
            no_depth = ~depth_valid
            mode = str(no_depth_mode).strip().lower()
            if mode == "strict":
                invalid_no_depth = no_depth
            else:
                seen_depth_above = depth_valid.to(torch.int32).cumsum(dim=1) > 0
                invalid_no_depth = no_depth & ~seen_depth_above
            rgb_mask &= ~invalid_no_depth
            invalid_alpha |= invalid_no_depth

        if float(far_depth_max) > 0.0:
            far_gt = depth_valid & (gt_depth > float(far_depth_max))
            rgb_mask &= ~far_gt
            invalid_alpha |= far_gt

    if use_rendered_far_mask and float(far_depth_max) > 0.0:
        far_rendered = (
            torch.isfinite(rendered_depth)
            & (rendered_depth > float(far_depth_max))
            & (rendered_alpha > 0)
        )
        rgb_mask &= ~far_rendered
        invalid_alpha |= far_rendered
    if static_mask is not None:
        invalid_alpha &= static_mask
    return rgb_mask, invalid_alpha


def mapping_loss(
    rendered_image: torch.Tensor,
    rendered_depth: torch.Tensor,
    rendered_alpha: torch.Tensor,
    viewpoint: Any,
    lambda_dssim: float = 0.2,
    use_masked_rgb_mse: bool = False,
    lambda_rgb_l2: float = 0.1,
    optimize_depth: bool = True,
    lambda_depth: float = 0.005,
    masked_training: bool = True,
    apply_exposure: bool = False,
    use_reconstruction_mask: bool = True,
    rgb_boundary_threshold: float = 0.01,
    no_depth_mode: str = "sky_like",
    far_depth_max: float = 0.0,
    use_rendered_far_mask: bool = True,
    invalid_region_alpha_weight: float = 0.05,
    compute_quality_stats: bool = False,
    compute_depth_diagnostics: bool = False,
    depth_outlier_abs_threshold: float = 0.3,
    depth_outlier_rel_threshold: float = 0.1,
    mapping_use_grad_mask: bool = False,
    batch_stats_readback: bool = False,
    compute_ssim: bool = True,
    sky_free_space_weight: float = 0.0,
    sky_free_space_target_transmittance: float = 0.99,
    semantic_sky_mask: Optional[Any] = None,
    semantic_sky_options: Optional[dict] = None,
    semantic_sky_diagnostics: bool = False,
) -> Tuple[torch.Tensor, dict]:
    """Return the masked RGB, DSSIM, depth and alpha objectives.

    Explicit SSIM bypass requires zero DSSIM weight; it reports ``ssim=None``
    and ``ssim_computed=False``. The default objective/statistics stay intact.
    """

    if not compute_ssim and float(lambda_dssim) != 0.0:
        raise ValueError("compute_ssim=False requires lambda_dssim=0")

    gt_image = viewpoint.original_image.to(
        device=rendered_image.device, dtype=rendered_image.dtype
    ).clamp(0.0, 1.0)
    if semantic_sky_mask is not None:
        semantic_sky_mask = torch.as_tensor(
            semantic_sky_mask, dtype=torch.bool, device=gt_image.device
        )
        if semantic_sky_mask.ndim == 2:
            semantic_sky_mask = semantic_sky_mask.unsqueeze(0)
        if semantic_sky_mask.shape != (1, *gt_image.shape[-2:]):
            raise ValueError("Semantic sky mask must match the camera image dimensions")
    if apply_exposure:
        image = (
            torch.exp(viewpoint.exposure_a) * rendered_image
            + viewpoint.exposure_b
        )
    else:
        image = rendered_image

    gt_depth_value = getattr(viewpoint, "lidar_depth", None)
    if gt_depth_value is None:
        gt_depth_value = getattr(viewpoint, "depth", None)
    gt_depth = _depth_tensor(gt_depth_value, rendered_depth)
    static_mask = _static_mask(viewpoint, gt_image)
    if masked_training and use_reconstruction_mask:
        image_mask, invalid_alpha_mask = build_reconstruction_mask(
            gt_image,
            gt_depth,
            rendered_depth,
            rendered_alpha,
            viewpoint,
            rgb_boundary_threshold=rgb_boundary_threshold,
            no_depth_mode=no_depth_mode,
            far_depth_max=far_depth_max,
            use_rendered_far_mask=use_rendered_far_mask,
            apply_grad_mask=mapping_use_grad_mask,
            semantic_sky_mask=semantic_sky_mask,
        )
    else:
        image_mask = torch.ones(
            (1, gt_image.shape[-2], gt_image.shape[-1]),
            dtype=torch.bool,
            device=gt_image.device,
        )
        invalid_alpha_mask = torch.zeros_like(image_mask)
        if masked_training:
            grad_mask = getattr(viewpoint, "grad_mask", None)
            if mapping_use_grad_mask and grad_mask is not None:
                image_mask &= torch.as_tensor(
                    grad_mask, dtype=torch.bool, device=gt_image.device
                ).view_as(image_mask)
            if static_mask is not None:
                image_mask &= static_mask
        if semantic_sky_mask is not None:
            image_mask &= ~semantic_sky_mask

    sky = None
    if sky_free_space_weight > 0.0:
        # Use measured LiDAR only, even when the standard photometric loss can
        # fall back to another depth source. Rendered depth never selects sky.
        measured = measured_sky_depth(viewpoint)
        measured_depth = gt_depth if measured is gt_depth_value else _depth_tensor(measured, rendered_depth)
        if measured_depth is not None and measured_depth.shape == image_mask.shape:
            sky = sky_free_space_mask(measured_depth)
        if sky is None:
            sky = torch.zeros_like(image_mask)
        image_mask = image_mask & ~sky
        if static_mask is not None:
            sky = sky & static_mask

    image_weight = image_mask.to(dtype=image.dtype)
    valid_rgb = image_weight.sum().clamp_min(1.0) * image.shape[0]
    reconstruction_image = image
    if apply_exposure:
        # Mask before exposure multiplication as well: otherwise a masked NaN
        # can still yield NaN exposure gradients via the product's backward.
        reconstruction_image = (
            torch.exp(viewpoint.exposure_a) * torch.where(image_mask, rendered_image, 0.0)
            + viewpoint.exposure_b
        )
    # Mask before nonlinear operations: NaN/Inf outside the ROI must not leak
    # into RGB values or gradients through multiplication by zero.
    rgb_error = torch.where(image_mask, reconstruction_image, 0.0) - torch.where(image_mask, gt_image, 0.0)
    l1_rgb = (torch.abs(rgb_error) * image_weight).sum() / valid_rgb
    rgb_mse = (rgb_error.square() * image_weight).sum() / valid_rgb
    ssim_value = masked_ssim(
        reconstruction_image.unsqueeze(0),
        gt_image.unsqueeze(0),
        image_mask.unsqueeze(0),
    ) if compute_ssim else None
    loss = (1.0 - float(lambda_dssim)) * l1_rgb
    if compute_ssim:
        loss = loss + float(lambda_dssim) * (1.0 - ssim_value)
    if use_masked_rgb_mse and float(lambda_rgb_l2) > 0.0:
        loss = loss + float(lambda_rgb_l2) * rgb_mse

    depth_l1 = rendered_depth.reshape(-1)[:0].sum()
    valid_depth_count = 0
    if optimize_depth and gt_depth is not None:
        valid = (
            torch.isfinite(gt_depth)
            & (gt_depth > 0)
            & torch.isfinite(rendered_depth)
            & (rendered_depth > 0)
            & (rendered_alpha > 0)
        )
        if float(far_depth_max) > 0.0:
            valid &= gt_depth <= float(far_depth_max)
        if masked_training and static_mask is not None:
            valid &= static_mask
        valid_depth_count = int(valid.sum().item())
        if valid_depth_count:
            depth_l1 = torch.abs(rendered_depth[valid] - gt_depth[valid]).mean()
            loss = loss + float(lambda_depth) * depth_l1

    alpha_loss = rendered_alpha.reshape(-1)[:0].sum()
    invalid_alpha_count = int(invalid_alpha_mask.sum().item())
    if invalid_alpha_count and float(invalid_region_alpha_weight) > 0.0:
        alpha_loss = rendered_alpha[invalid_alpha_mask].mean()
        loss = loss + float(invalid_region_alpha_weight) * alpha_loss

    sky_stats = ()
    if sky is not None:
        sky_loss, sky_count, sky_mean_alpha = _sky_optical_loss(
            rendered_alpha, sky, sky_free_space_target_transmittance
        )
        loss = loss + sky_free_space_weight * sky_loss
        sky_stats = (sky_loss, sky_count, sky_mean_alpha)
    semantic_stats = {}
    if semantic_sky_options is not None:
        semantic_loss, semantic_stats = _semantic_sky_terms(
            viewpoint, rendered_alpha, rendered_image, gt_image, semantic_sky_mask, static_mask,
            semantic_sky_options, semantic_sky_diagnostics,
        )
        loss = loss + semantic_loss

    if batch_stats_readback:
        # Only diagnostic scalar transport changes. The objective and its
        # finite/empty-region branches above remain in their original order.
        # float64 preserves both floating scalar values and pixel counts when
        # packaging mixed float/integer statistics into one CPU transfer.
        with torch.no_grad():
            scalar_stats = (
                l1_rgb, rgb_mse,
                float(lambda_rgb_l2) * rgb_mse if use_masked_rgb_mse else rgb_mse.new_zeros(()),
                ssim_value, depth_l1, image_mask.sum(), alpha_loss, *sky_stats,
            )
            values = torch.stack([
                value.detach().to(dtype=torch.float64) for value in scalar_stats
                if value is not None
            ]).to(device="cpu").tolist()
        # An omitted SSIM scalar is not transported or represented as a score.
        tail = 4 if compute_ssim else 3
        stats = {
            "rgb_l1": float(values[0]),
            "rgb_mse": float(values[1]),
            "rgb_mse_loss": float(values[2]),
            "ssim": float(values[3]) if compute_ssim else None,
            "depth_l1": float(values[tail]),
            "valid_depth": valid_depth_count,
            "valid_rgb": int(values[tail + 1]),
            "invalid_alpha": invalid_alpha_count,
            "alpha_loss": float(values[tail + 2]),
        }
    else:
        stats = {
            "rgb_l1": float(l1_rgb.detach().item()),
            "rgb_mse": float(rgb_mse.detach().item()),
            "rgb_mse_loss": float(
                (float(lambda_rgb_l2) * rgb_mse).detach().item()
                if use_masked_rgb_mse
                else 0.0
            ),
            "ssim": float(ssim_value.detach().item()) if compute_ssim else None,
            "depth_l1": float(depth_l1.detach().item()),
            "valid_depth": valid_depth_count,
            "valid_rgb": int(image_mask.sum().item()),
            "invalid_alpha": invalid_alpha_count,
            "alpha_loss": float(alpha_loss.detach().item()),
        }
    if sky_stats:
        sky_values = values[-3:] if batch_stats_readback else torch.stack([
            value.detach().to(torch.float64) for value in sky_stats
        ]).cpu().tolist()
        stats.update(sky_free_space_loss=sky_values[0], sky_free_space_rays=int(sky_values[1]),
                     sky_free_space_mean_alpha=sky_values[2])
    stats.update(semantic_stats)
    if not compute_ssim:
        stats["ssim_computed"] = False
    if compute_quality_stats or compute_depth_diagnostics:
        # Training can discard pixels based on its current rendering. Retirement
        # must instead use a fixed target region, otherwise missing/far geometry
        # could make a poorly reconstructed frame appear to have converged.
        with torch.no_grad():
            quality_mask, _ = build_reconstruction_mask(
                gt_image,
                gt_depth,
                rendered_depth,
                rendered_alpha,
                viewpoint,
                rgb_boundary_threshold=rgb_boundary_threshold,
                no_depth_mode=no_depth_mode,
                far_depth_max=far_depth_max,
                use_rendered_far_mask=False,
                apply_grad_mask=mapping_use_grad_mask,
                semantic_sky_mask=semantic_sky_mask,
            )
            quality_mask &= torch.isfinite(gt_image).all(dim=0, keepdim=True)
            quality_pixels = int(quality_mask.sum().item())
            quality_mse = float("inf")
            quality_coverage = 0.0
            if quality_pixels:
                error = (image.detach() - gt_image)[quality_mask.expand_as(image)]
                if bool(torch.isfinite(error).all()):
                    quality_mse = float(error.square().mean().item())
                covered = (
                    torch.isfinite(rendered_alpha)
                    & (rendered_alpha >= 0.8)
                    & quality_mask
                )
                quality_coverage = float(covered.sum().item()) / quality_pixels

            quality_depth_pixels = 0
            quality_depth_invalid_pixels = 0
            quality_depth_evaluated_pixels = 0
            quality_depth_l1 = 0.0
            if optimize_depth and gt_depth is not None:
                measured = quality_mask & torch.isfinite(gt_depth) & (gt_depth > 0)
                quality_depth_pixels = int(measured.sum().item())
                if quality_depth_pixels:
                    predicted = rendered_depth.detach()[measured]
                    prediction_valid = torch.isfinite(predicted) & (predicted > 0)
                    quality_depth_invalid_pixels = int((~prediction_valid).sum().item())
                    quality_depth_evaluated_pixels = (
                        quality_depth_pixels - quality_depth_invalid_pixels
                    )
                    if quality_depth_evaluated_pixels:
                        quality_depth_l1 = float(
                            (predicted[prediction_valid]
                             - gt_depth[measured][prediction_valid]).abs().mean().item()
                        )
                    else:
                        quality_depth_l1 = float("inf")
                if compute_depth_diagnostics:
                    from main.mapping.depth_diagnostics import build_depth_diagnostics

                    # Reuse the exact retirement mask. These summaries only
                    # describe errors; they never change the loss or gates.
                    stats["quality_depth_diagnostics"] = build_depth_diagnostics(
                        gt_depth, rendered_depth, rendered_alpha, measured,
                        outlier_abs_threshold=depth_outlier_abs_threshold,
                        outlier_rel_threshold=depth_outlier_rel_threshold,
                    )
            stats.update(
                quality_rgb_mse=quality_mse,
                quality_image_pixels=quality_mask.numel(),
                quality_valid_pixels=quality_pixels,
                quality_coverage=quality_coverage,
                quality_depth_l1=quality_depth_l1,
                quality_depth_valid_pixels=quality_depth_pixels,
                # Measure accuracy and missing geometry separately: prediction
                # holes retain the fixed GT denominator and cannot disappear
                # from the controller's missing-depth gate.
                quality_depth_evaluated_pixels=quality_depth_evaluated_pixels,
                quality_depth_invalid_pixels=quality_depth_invalid_pixels,
                quality_depth_invalid_fraction=(
                    quality_depth_invalid_pixels / quality_depth_pixels
                    if quality_depth_pixels else 0.0
                ),
            )
    return loss, stats
