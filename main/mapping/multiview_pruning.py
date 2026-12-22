"""Multi-view contribution scoring and pruning helpers.

The optional high-error scoring rule follows the FastGS approach.

The metric-aware CUDA rasterizer attributes *high-error pixels* to the
Gaussians that actually contributed to them. Without that binary extension,
the existing color backward pass supplies an alpha*T-weighted attribution.
These helpers build each view's error map and combine cross-view scores.
"""

import math

import torch

from gaussian_splatting.utils.loss_utils import ssim


@torch.no_grad()
def build_high_error_metric_map(
    rendered_image: torch.Tensor,
    gt_image: torch.Tensor,
    loss_threshold: float,
    valid_mask: torch.Tensor = None,
):
    """Return a CUDA-compatible HxW int32 mask and photometric loss.

    Error-map min/max are computed over valid pixels.  Flat error maps have no
    high-error pixels, avoiding the upstream implementation's zero division.
    """

    if rendered_image.shape != gt_image.shape or rendered_image.ndim != 3:
        raise ValueError("VCP images must have matching CxHxW shapes")
    error = (rendered_image - gt_image).abs().mean(dim=0)
    valid = torch.isfinite(error)
    if valid_mask is not None:
        if tuple(valid_mask.shape[-2:]) != tuple(error.shape):
            raise ValueError("VCP valid mask must match the image size")
        valid &= valid_mask.to(device=error.device, dtype=torch.bool).reshape_as(error)
    metric_map = torch.zeros_like(error, dtype=torch.int32)
    if not bool(valid.any()):
        return metric_map, error.new_zeros(())

    valid_error = error[valid]
    min_error = valid_error.min()
    error_range = valid_error.max() - min_error
    if bool(error_range > 0):
        metric_map[valid] = (
            ((valid_error - min_error) / error_range) > float(loss_threshold)
        ).to(torch.int32)

    image_mask = valid.unsqueeze(0)
    rendered_masked = torch.where(image_mask, rendered_image, 0.0)
    gt_masked = torch.where(image_mask, gt_image, 0.0)
    l1 = (rendered_masked - gt_masked).abs().sum() / (
        valid.sum().clamp_min(1) * rendered_image.shape[0]
    )
    photo_loss = 0.8 * l1 + 0.2 * (
        1.0 - ssim(rendered_masked.unsqueeze(0), gt_masked.unsqueeze(0))
    )
    return metric_map.contiguous(), torch.nan_to_num(
        photo_loss, nan=0.0, posinf=0.0, neginf=0.0
    ).clamp_min(0.0)


@torch.no_grad()
def normalize_pruning_scores(weighted_counts: torch.Tensor) -> torch.Tensor:
    """Global min/max normalization, safe for a uniform score map."""

    if weighted_counts.ndim != 1:
        raise ValueError("VCP weighted counts must be a one-dimensional tensor")
    scores = torch.nan_to_num(weighted_counts.float(), nan=0.0, posinf=0.0, neginf=0.0)
    if scores.numel() == 0:
        return scores
    score_range = scores.max() - scores.min()
    if not bool(score_range > 0):
        return torch.zeros_like(scores)
    return (scores - scores.min()) / score_range


@torch.no_grad()
def summarize_vcp_scores(values: torch.Tensor, sample_limit: int = 65536) -> dict:
    """Exact extrema/counts and bounded, deterministic CPU quantiles.

    Quantiles are approximate when the population exceeds sample_limit. No
    training RNG is consumed and no full-map sort is allocated on the GPU.
    """
    values = values.detach().reshape(-1)
    count = int(values.numel())
    if not count:
        return dict(count=0, sample_count=0, approximate=False, min=None, max=None,
                    p50=None, p90=None, p95=None, p99=None, p999=None)
    limit = max(1, int(sample_limit))
    if count > limit:
        indices = torch.linspace(0, count - 1, limit, device=values.device).long()
        sampled = values[indices]
    else:
        sampled = values
    quantiles = torch.quantile(sampled.float().cpu(),
                              torch.tensor([.5, .9, .95, .99, .999])).tolist()
    result = dict(count=count, sample_count=int(sampled.numel()), approximate=count > limit,
                  min=float(values.min().item()), max=float(values.max().item()))
    result.update(zip(('p50', 'p90', 'p95', 'p99', 'p999'), quantiles))
    return result


@torch.no_grad()
def build_vcp_diagnostics(weighted_counts, raw_scores, scores, supporting_views,
                          opacities, owner_mask, age_mask, static_mask,
                          prune_mask, params) -> dict:
    """Explain the existing decision without modifying any scores or masks."""
    threshold = float(params.vcp_score_threshold)
    high = raw_scores > threshold
    supported_high = scores > threshold
    low = opacities.reshape(-1) < float(params.vcp_opacity_threshold)
    owned_high = supported_high & owner_mask
    aged_high = owned_high & age_mask
    eligible = owner_mask & age_mask & static_mask
    eligible_high = supported_high & eligible
    candidates = supported_high | low
    before_cap = candidates & eligible
    counts = {
        'points': raw_scores.numel(),
        'positive_contribution': (weighted_counts > 0).sum(),
        'supported_points': (supporting_views >= params.vcp_min_views).sum(),
        'high_raw': high.sum(),
        'high_after_views': supported_high.sum(),
        'high_after_owner': owned_high.sum(),
        'high_after_age': aged_high.sum(),
        'high_after_static': eligible_high.sum(),
        'high_after_cap': (prune_mask & supported_high).sum(),
        'candidates_after_views': candidates.sum(),
        'candidates_after_owner': (candidates & owner_mask).sum(),
        'candidates_after_age': (candidates & owner_mask & age_mask).sum(),
        'candidates_before_cap': before_cap.sum(),
        'eligible_points': eligible.sum(),
        'low_opacity_before_cap': (low & eligible).sum(),
        'removed_high_only': (prune_mask & supported_high & ~low).sum(),
        'removed_low_only': (prune_mask & low & ~supported_high).sum(),
        'removed_both': (prune_mask & low & supported_high).sum(),
        'removed_total': prune_mask.sum(),
    }
    names = list(counts)
    values = torch.stack([torch.as_tensor(counts[k], device=raw_scores.device)
                          for k in names]).cpu().tolist()
    result = dict(zip(names, map(int, values)))
    fraction = float(params.vcp_max_prune_fraction)
    result['cap_limit'] = (max(1, math.floor(result['eligible_points'] * fraction))
                           if 0.0 < fraction < 1.0 else None)
    result['cap_active'] = result['candidates_before_cap'] > result['removed_total']
    result['thresholds'] = dict(score=threshold, opacity=params.vcp_opacity_threshold,
        min_views=params.vcp_min_views, min_age_frames=params.vcp_min_age_frames,
        static_only=params.vcp_static_only, max_prune_fraction=fraction,
        pixel_error=params.vcp_loss_threshold)
    result['score_all_before_views'] = summarize_vcp_scores(raw_scores)
    result['score_positive_before_views'] = summarize_vcp_scores(raw_scores[weighted_counts > 0])
    weights = torch.nan_to_num(weighted_counts.float(), nan=0., posinf=0., neginf=0.)
    if weights.numel():
        lo, hi = float(weights.min().item()), float(weights.max().item())
        index = int(weights.argmax().item())
        result['weighted_count_min_max'] = [lo, hi]
        result['weighted_count_cutoff'] = lo + threshold * (hi - lo)
        result['max_weight_point'] = dict(index=index, supporting_views=int(supporting_views[index].item()),
            owner_allowed=bool(owner_mask[index]), age_allowed=bool(age_mask[index]),
            static_allowed=bool(static_mask[index]))
    return result


def estimate_masked_gaussian_contributions(
    render_fn,
    viewpoint,
    gaussians,
    pipeline_params,
    background,
    metric_map: torch.Tensor,
) -> torch.Tensor:
    """Estimate VCP attribution using the installed rasterizer's color gradient.

    Each Gaussian receives the sum of its compositing weights ``alpha * T``
    over the supplied pixel mask. Unlike an integer pixel count, this is a
    visibility-weighted contribution, but it uses the *actual* renderer and
    works with the pre-VCP binary extension.  ``autograd.grad`` only queries
    disposable probe colors; it does not write optimizer parameter gradients.
    """

    xyz = gaussians.get_xyz
    if metric_map.ndim != 2:
        raise ValueError("VCP metric map must be HxW")
    mask = metric_map.to(device=xyz.device, dtype=xyz.dtype)
    with torch.enable_grad():
        probe_colors = torch.zeros(
            (xyz.shape[0], 3),
            dtype=xyz.dtype,
            device=xyz.device,
            requires_grad=True,
        )
        package = render_fn(
            viewpoint,
            gaussians,
            pipeline_params,
            background,
            override_color=probe_colors,
        )
        image = package["render"]
        if tuple(image.shape[-2:]) != tuple(mask.shape):
            raise ValueError("VCP metric map must match the rendered image size")
        # One channel gives sum(alpha * transmittance) per Gaussian; summing
        # all RGB channels would only multiply that quantity by three.
        objective = (image[0] * mask).sum()
        contribution = torch.autograd.grad(
            objective, probe_colors, retain_graph=False, create_graph=False
        )[0][:, 0]
    return torch.nan_to_num(
        contribution.detach(), nan=0.0, posinf=0.0, neginf=0.0
    ).clamp_min(0.0)


@torch.no_grad()
def build_vcp_prune_mask(
    scores: torch.Tensor,
    opacities: torch.Tensor,
    score_threshold: float,
    opacity_threshold: float,
    eligible_mask: torch.Tensor = None,
    max_prune_fraction: float = 0.0,
) -> torch.Tensor:
    """Apply the high-score OR low-opacity criterion to eligible points.

    ``max_prune_fraction=0`` disables the optional online-SLAM safety cap.
    """

    opacity = opacities.reshape(-1)
    if scores.ndim != 1 or scores.numel() != opacity.numel():
        raise ValueError("VCP scores and opacities must have the same point count")
    candidates = (scores > float(score_threshold)) | (
        opacity < float(opacity_threshold)
    )
    if eligible_mask is not None:
        if eligible_mask.numel() != scores.numel():
            raise ValueError("VCP eligibility mask must match the point count")
        candidates &= eligible_mask.to(device=scores.device, dtype=torch.bool).reshape(-1)
    fraction = float(max_prune_fraction)
    if not 0.0 < fraction < 1.0 or not bool(candidates.any()):
        return candidates
    eligible_count = (
        scores.numel() if eligible_mask is None else int(eligible_mask.sum().item())
    )
    limit = max(1, math.floor(eligible_count * fraction))
    candidate_indices = torch.nonzero(candidates, as_tuple=False).reshape(-1)
    if candidate_indices.numel() <= limit:
        return candidates
    priority = scores[candidate_indices] + (
        float(opacity_threshold) - opacity[candidate_indices]
    ).clamp_min(0)
    selected = candidate_indices[torch.argsort(priority, descending=True, stable=True)[:limit]]
    capped = torch.zeros_like(candidates)
    capped[selected] = True
    return capped
