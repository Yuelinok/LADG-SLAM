"""Resolve dynamic reconstruction switches before recording the run config."""

import math


def dynamic_rgb_mse_weight(training):
    """Read the independent dynamic MSE weight, preserving the L1-only default."""
    try:
        weight = float(training.get("dynamic_rgb_mse_weight", 0.0))
    except (TypeError, ValueError) as error:
        raise ValueError("dynamic_rgb_mse_weight must be finite and nonnegative") from error
    if not math.isfinite(weight) or weight < 0.0:
        raise ValueError("dynamic_rgb_mse_weight must be finite and nonnegative")
    return weight


def configure_dynamic_mode(config, cli_dynamic=False):
    training = config.setdefault("Training", {})
    # Validate before saving the effective configuration or starting workers.
    training["dynamic_rgb_mse_weight"] = dynamic_rgb_mse_weight(training)
    from main.dynamic.dynamic_mapping import dynamic_mapping_settings
    mapping = dynamic_mapping_settings(training)
    training['dynamic_mapping_extra_iterations'] = mapping['iterations']
    training['dynamic_mapping_recent_frames'] = mapping['recent_frames']
    enabled = bool(cli_dynamic or training.get("use_dynamic_gaussians", False))
    training["use_dynamic_gaussians"] = enabled
    sam2_enabled = bool(training.get("use_sam2_dynamic", False))
    if enabled or sam2_enabled:
        # Dynamic reconstruction requires boxes/masks from the same LiDAR
        # labels; a single --dynamic flag must activate the complete input path.
        config.setdefault("Dataset", {})["use_motionbev_dynamic_mask"] = True
    if sam2_enabled:
        # Per-instance SAM masks belong to the foreground-aware mapping path.
        # The separate --dynamic switch still controls Gaussian object models.
        training["use_dynamic_reconstruction_mask"] = True
    return enabled
