"""Depth-error summaries for infrequent diagnostics, independent of training gates."""

import json
import math
from time import perf_counter

import torch


def _json_safe(value):
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _summary(gt, predicted, abs_threshold, rel_threshold):
    measured = int(gt.numel())
    valid = torch.isfinite(predicted) & (predicted > 0)
    valid_count = int(valid.sum().item())
    invalid_count = measured - valid_count
    result = dict(
        measured_pixels=measured,
        valid_pixels=valid_count,
        invalid_pixels=invalid_count,
        invalid_fraction=invalid_count / measured if measured else None,
        abs_err_mean_m=None,
        abs_err_median_m=None,
        abs_err_p90_m=None,
        signed_err_mean_m=None,
        signed_err_median_m=None,
        relative_abs_err_median=None,
        relative_abs_err_p90=None,
        abs_outlier_fraction=None,
        rel_outlier_fraction=None,
        pred_in_front_fraction=None,
        pred_behind_fraction=None,
    )
    if not valid_count:
        return result

    error = predicted[valid] - gt[valid]
    absolute = error.abs()
    relative = absolute / gt[valid]
    quantiles = torch.tensor([0.5, 0.9], dtype=torch.float64)
    absolute_quantiles = torch.quantile(absolute, quantiles)
    relative_quantiles = torch.quantile(relative, quantiles)
    result.update(
        abs_err_mean_m=float(absolute.mean().item()),
        abs_err_median_m=float(absolute_quantiles[0].item()),
        abs_err_p90_m=float(absolute_quantiles[1].item()),
        signed_err_mean_m=float(error.mean().item()),
        signed_err_median_m=float(torch.quantile(error, 0.5).item()),
        relative_abs_err_median=float(relative_quantiles[0].item()),
        relative_abs_err_p90=float(relative_quantiles[1].item()),
        abs_outlier_fraction=int((absolute > abs_threshold).sum().item()) / valid_count,
        rel_outlier_fraction=int((relative > rel_threshold).sum().item()) / valid_count,
        pred_in_front_fraction=int((error < -abs_threshold).sum().item()) / valid_count,
        pred_behind_fraction=int((error > abs_threshold).sum().item()) / valid_count,
    )
    return result


@torch.no_grad()
def build_depth_diagnostics(
    gt_depth,
    rendered_depth,
    rendered_alpha,
    measured_mask,
    *,
    outlier_abs_threshold=0.3,
    outlier_rel_threshold=0.1,
):
    """Summarize a fixed GT measurement mask without retaining tensors.

    Inputs have matching shapes and devices. ``measured_mask`` must select only
    finite, positive GT depths. Distances are GT camera-z depths, not ray ranges.
    Counts use every selected pixel; error statistics use finite, positive
    predictions. Quantiles use linear interpolation, including the median.
    """
    started = perf_counter()
    for name, threshold in (
        ("outlier_abs_threshold", outlier_abs_threshold),
        ("outlier_rel_threshold", outlier_rel_threshold),
    ):
        if not math.isfinite(threshold) or threshold < 0:
            raise ValueError(name + " must be finite and nonnegative")
    if not (
        gt_depth.shape == rendered_depth.shape == rendered_alpha.shape == measured_mask.shape
    ):
        raise ValueError("depth, alpha, and measurement mask shapes must match")
    if measured_mask.dtype != torch.bool:
        raise ValueError("measured_mask must be boolean")

    # Copy only measured pixels, with a single GPU-to-CPU transfer. All grouping
    # and exact quantiles run on the CPU; no full-resolution images are copied.
    compact = torch.stack(
        (
            gt_depth.detach()[measured_mask],
            rendered_depth.detach()[measured_mask],
            rendered_alpha.detach()[measured_mask],
        )
    ).to(device="cpu", dtype=torch.float64)
    gt, predicted, alpha = compact.unbind(dim=0)
    if not bool((torch.isfinite(gt) & (gt > 0)).all().item()):
        raise ValueError("measured_mask must select only finite positive GT depths")
    abs_threshold = float(outlier_abs_threshold)
    rel_threshold = float(outlier_rel_threshold)

    def summarize(mask):
        return _summary(gt[mask], predicted[mask], abs_threshold, rel_threshold)

    distance_groups = []
    distance_edges = (0.0, 10.0, 20.0, 40.0, 80.0)
    for index, lower in enumerate(distance_edges):
        upper = distance_edges[index + 1] if index + 1 < len(distance_edges) else None
        mask = gt >= lower
        if upper is not None:
            mask &= gt < upper
        label = "[{:g},{})".format(lower, "{:g}".format(upper) if upper is not None else "inf")
        distance_groups.append(dict(
            label=label,
            lower_m=lower,
            upper_m=upper,
            upper_inclusive=False,
            **summarize(mask),
        ))

    alpha_groups = []
    alpha_edges = (0.0, 0.55, 0.8, 0.95, 1.0)
    # Match comparisons on the original alpha tensor: nominal float32 0.95 is
    # slightly below mathematical 0.95 after promotion to float64. Promote its
    # representable thresholds too, keeping exact boundary values in the bin
    # they would occupy before the compact transfer.
    alpha_dtype = rendered_alpha.dtype if rendered_alpha.is_floating_point() else torch.float64
    alpha_comparison_edges = torch.tensor(alpha_edges, dtype=alpha_dtype).to(torch.float64)
    valid_alpha = torch.isfinite(alpha) & (alpha >= 0) & (alpha <= 1)
    for index in range(len(alpha_edges) - 1):
        lower, upper = alpha_edges[index:index + 2]
        compare_lower, compare_upper = alpha_comparison_edges[index:index + 2]
        inclusive = index == len(alpha_edges) - 2
        mask = valid_alpha & (alpha >= compare_lower) & (
            (alpha <= compare_upper) if inclusive else (alpha < compare_upper)
        )
        alpha_groups.append(dict(
            label="[{:g},{:g}{}".format(lower, upper, "]" if inclusive else ")"),
            lower=lower,
            upper=upper,
            upper_inclusive=inclusive,
            **summarize(mask),
        ))
    alpha_groups.append(dict(
        label="nonfinite_or_out_of_range",
        lower=None,
        upper=None,
        upper_inclusive=None,
        **summarize(~valid_alpha),
    ))

    record = _json_safe(dict(
        schema_version=1,
        analysis_only=True,
        depth_coordinate="camera_z",
        depth_unit="m",
        distance_source="ground_truth",
        signed_error="predicted_minus_gt",
        error_scope="finite_positive_predictions",
        invalid_fraction_denominator="measured_pixels",
        error_fraction_denominator="valid_pixels",
        quantile_interpolation="linear",
        alpha_comparison_dtype=str(alpha_dtype).replace("torch.", ""),
        abs_outlier_threshold_m=abs_threshold,
        rel_outlier_threshold=rel_threshold,
        outlier_comparison="strict_greater_than",
        overall=_summary(gt, predicted, abs_threshold, rel_threshold),
        distance_groups=distance_groups,
        alpha_groups=alpha_groups,
    ))
    record["duration_ms"] = (perf_counter() - started) * 1000.0
    return record


def emit_depth_diagnostics(record):
    """Print one parseable JSON line even when a terminal uses Rich wrapping."""
    print(
        "Mapping: TrainingDepthDiag " + json.dumps(
            _json_safe(record), allow_nan=False, separators=(",", ":")
        ),
        flush=True,
    )
