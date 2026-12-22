"""Low-memory anomaly detection for active Gaussian map points."""

import math
from typing import Any, Dict, Tuple

import torch

from main.mapping.mapping_config import MappingConfig


_SH_C0 = 0.28209479177387814


@torch.no_grad()
def build_gaussian_outlier_mask(
    gaussians: Any,
    params: MappingConfig,
    current_frame: int,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Return a prune mask for pathological scale and primary-color points.

    Detection is chunked because this routine is specifically intended to run
    while GPU memory is under pressure. Archived CPU points are intentionally
    excluded: they cannot affect online rendering and are preserved for final
    map export.
    """

    log_scaling = gaussians._scaling.detach()
    device = log_scaling.device
    point_count = int(log_scaling.shape[0])
    empty = torch.zeros((point_count,), dtype=torch.bool, device=device)
    if point_count == 0:
        return empty, {
            "total": 0.0,
            "scale": 0.0,
            "color": 0.0,
            "nonfinite": 0.0,
            "scale_threshold": float(params.outlier_scale_abs_max),
        }

    # Estimate the robust scale threshold from a bounded deterministic sample.
    sample_limit = max(1024, int(params.outlier_prune_chunk_size))
    sample_stride = max(1, int(math.ceil(point_count / sample_limit)))
    sampled_log_scale = log_scaling[::sample_stride].amax(dim=1)
    finite_sample = sampled_log_scale[torch.isfinite(sampled_log_scale)]
    robust_scale = 0.0
    if finite_sample.numel() > 0 and params.outlier_scale_quantile > 0.0:
        robust_log_scale = torch.quantile(
            finite_sample.float(), float(params.outlier_scale_quantile)
        )
        robust_scale = float(torch.exp(robust_log_scale).item())
    effective_scale_threshold = max(
        float(params.outlier_scale_abs_max),
        robust_scale * float(params.outlier_scale_quantile_multiplier),
    )
    log_scale_threshold = (
        math.log(effective_scale_threshold)
        if effective_scale_threshold > 0.0
        else float("inf")
    )

    effective_dc = getattr(gaussians, "get_effective_features_dc", None)
    features_dc = (
        effective_dc().detach()
        if callable(effective_dc)
        else gaussians._features_dc.detach()
    )
    features_rest = gaussians._features_rest.detach()
    opacity_logits = gaussians._opacity.detach().view(-1)
    unique_kf_ids = getattr(gaussians, "unique_kfIDs", None)
    dynamic_mask = getattr(gaussians, "dygs", None)
    prune_mask = empty
    scale_count = 0
    color_count = 0
    nonfinite_count = 0
    chunk_size = max(1024, int(params.outlier_prune_chunk_size))

    for start in range(0, point_count, chunk_size):
        end = min(point_count, start + chunk_size)
        log_scale = log_scaling[start:end]
        dc = features_dc[start:end]
        rest = features_rest[start:end]
        opacity_logit = opacity_logits[start:end]

        finite = (
            torch.isfinite(log_scale).all(dim=1)
            & torch.isfinite(dc).flatten(1).all(dim=1)
            & torch.isfinite(rest).flatten(1).all(dim=1)
            & torch.isfinite(opacity_logit)
        )
        nonfinite = ~finite
        max_log_scale = log_scale.amax(dim=1)
        scale_outlier = finite & (max_log_scale > log_scale_threshold)

        rgb = dc[:, 0, :] * _SH_C0 + 0.5
        sorted_rgb = torch.sort(rgb, dim=1, descending=True).values
        primary = sorted_rgb[:, 0]
        secondary = sorted_rgb[:, 1]
        out_of_range = (
            (primary > 1.0 + params.outlier_color_out_of_range_margin)
            | (sorted_rgb[:, 2] < -params.outlier_color_out_of_range_margin)
        )
        primary_color_outlier = (
            finite
            & out_of_range
            & (secondary <= params.outlier_color_other_channel_max)
            & ((primary - secondary) >= params.outlier_color_dominance_min)
            & (torch.sigmoid(opacity_logit) >= params.outlier_color_opacity_min)
        )
        sh_color_outlier = torch.zeros_like(primary_color_outlier)
        if rest.numel() > 0 and params.outlier_sh_rest_abs_max > 0.0:
            channel_energy = torch.sqrt(rest.square().sum(dim=1))
            sorted_energy = torch.sort(
                channel_energy, dim=1, descending=True
            ).values
            rest_abs_max = rest.abs().flatten(1).amax(dim=1)
            sh_color_outlier = (
                finite
                & (rest_abs_max >= params.outlier_sh_rest_abs_max)
                & (
                    (sorted_energy[:, 0] - sorted_energy[:, 1])
                    >= params.outlier_sh_channel_dominance_min
                )
                & (torch.sigmoid(opacity_logit) >= params.outlier_color_opacity_min)
            )

        eligible = torch.ones((end - start,), dtype=torch.bool, device=device)
        if unique_kf_ids is not None and unique_kf_ids.numel() == point_count:
            ids = unique_kf_ids[start:end].to(device=device)
            eligible &= ids >= 0
            if params.outlier_prune_min_age_frames > 0:
                eligible &= ids <= int(current_frame) - int(
                    params.outlier_prune_min_age_frames
                )
        if (
            params.outlier_prune_static_only
            and dynamic_mask is not None
            and dynamic_mask.numel() == point_count
        ):
            eligible &= ~dynamic_mask[start:end].to(device=device, dtype=torch.bool)

        # Non-finite values are never safe to keep, even when a point is young.
        color_outlier = primary_color_outlier | sh_color_outlier
        chunk_mask = nonfinite | (eligible & (scale_outlier | color_outlier))
        prune_mask[start:end] = chunk_mask
        scale_count += int((eligible & scale_outlier).sum().item())
        color_count += int((eligible & color_outlier).sum().item())
        nonfinite_count += int(nonfinite.sum().item())

    return prune_mask, {
        "total": float(prune_mask.sum().item()),
        "scale": float(scale_count),
        "color": float(color_count),
        "nonfinite": float(nonfinite_count),
        "scale_threshold": float(effective_scale_threshold),
        "robust_scale": float(robust_scale),
    }
