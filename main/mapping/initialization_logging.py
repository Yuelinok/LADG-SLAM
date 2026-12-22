"""Single-line JSON diagnostics, independent of terminal width and Rich."""
import json
import math


def finite_record(value):
    if isinstance(value, dict):
        return {key: finite_record(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [finite_record(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def emit_initialization_log(event, record):
    # rich.print wraps long JSON, making captures difficult to parse reliably.
    print("Mapping: " + event + " " + json.dumps(finite_record(record), allow_nan=False), flush=True)


def quality_record(stats):
    mse = stats.get("quality_rgb_mse")
    psnr = -10.0 * math.log10(mse) if mse is not None and math.isfinite(mse) and mse > 0 else None
    return finite_record(dict(
        rgb_mse=mse, psnr_db=psnr,
        coverage=stats.get("quality_coverage"),
        depth_l1=stats.get("quality_depth_l1") if stats.get("quality_depth_valid_pixels", 0) else None,
        valid_pixels=stats.get("quality_valid_pixels", 0),
        valid_depth_pixels=stats.get("quality_depth_valid_pixels", 0),
        depth_evaluated_pixels=stats.get("quality_depth_evaluated_pixels"),
        depth_invalid_pixels=stats.get("quality_depth_invalid_pixels"),
        depth_invalid_fraction=stats.get("quality_depth_invalid_fraction"),
        depth_l1_scope="valid_predictions",
    ))
