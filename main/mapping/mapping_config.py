"""Typed mapping settings from a resolved per-drive snapshot.

The paper profile is assembled once by utils.config_utils. Fallback values
remain available for partial configurations in isolated mapping tests.
"""

from dataclasses import dataclass
from math import isfinite
from typing import Any, Dict


def _as_bool(value: Any, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    return bool(value)


def sky_free_space_schedule(config):
    """Resolve the online sky loss weight and pruning interval for the same run."""
    from main.depth.monocular_static_depth import dense_depth_enabled

    if dense_depth_enabled(config):
        return 0.0, 0
    settings = (config.get("Backend") or {}).get("Mapping") or {}
    switch = settings.get("use_sky_free_space")
    if switch is not None and not _as_bool(switch):
        return 0.0, 0

    # Opting in selects the KITTI 04 recipe. Older YAMLs control each term
    # independently and leave unspecified terms disabled.
    weight = float(settings.get("sky_free_space_weight", 0.2 if switch is not None else 0.0))
    if not isfinite(weight):
        raise ValueError("sky_free_space_weight must be finite")
    every = int(settings.get("sky_prune_every_keyframes", 10 if switch is not None else 0))
    return max(0.0, weight), max(0, every)


@dataclass(frozen=True)
class MappingConfig:
    init_iterations: int = 100
    keyframe_iterations: int = 100
    use_nonkeyframe_mapping: bool = False
    nonkeyframe_sample_count: int = 3
    nonkeyframe_sampling_policy: str = "uniform"
    nonkeyframe_loss_mode: str = "inherit"
    use_nonkeyframe_hole_insertion: bool = False
    nonkeyframe_insert_max_points: int = 500
    use_nonkeyframe_hole_spatial_dedup: bool = False
    nonkeyframe_hole_voxel_size: float = 0.20
    idle_iterations: int = 0
    refinement_iterations: int = 1000
    max_train_keyframes: int = 100
    use_history_window: bool = False
    history_window_keyframes: int = 200
    force_recent_mapping: bool = False
    mapping_recent_keyframes: int = 10
    mapping_recent_iterations: int = 30
    use_training_quality_filter: bool = False
    quality_min_observations: int = 8
    quality_patience: int = 3
    quality_ema_decay: float = 0.8
    quality_rgb_mse_threshold: float = 0.001
    quality_depth_l1_threshold: float = 0.3
    quality_max_depth_invalid_fraction: float = 0.05
    quality_min_depth_pixels: int = 16
    quality_min_valid_pixels: int = 256
    quality_min_coverage: float = 0.9
    quality_reactivate_ratio: float = 1.5
    quality_review_interval: int = 20
    quality_review_count: int = 2
    quality_max_active_views: int = 200
    quality_history_cache_size: int = 40
    quality_max_nonkeyframes: int = 200
    use_training_depth_diagnostics: bool = False
    training_depth_diagnostic_every: int = 200
    training_depth_outlier_abs_threshold: float = 0.3
    training_depth_outlier_rel_threshold: float = 0.1
    max_depth: float = 80.0
    min_depth: float = 0.1
    alpha_insert_threshold: float = 0.99
    keyframe_insert_voxel_dedup: bool = False
    keyframe_insert_voxel_size: float = 0.08
    use_lidar_seed_positions: bool = False
    lidar_seed_depth_abs_tolerance: float = 0.05
    lidar_seed_depth_rel_tolerance: float = 0.005
    use_lidar_geometry_init: bool = False
    geometry_init_neighbors: int = 12
    geometry_init_min_neighbors: int = 6
    geometry_init_radius: float = 1.0
    geometry_init_planarity_ratio: float = 0.1
    geometry_init_linearity_ratio: float = 0.1
    geometry_init_depth_abs_tolerance: float = 0.3
    geometry_init_depth_rel_tolerance: float = 0.03
    geometry_init_normal_scale_ratio: float = 0.2
    geometry_init_min_scale: float = 0.001
    geometry_init_max_scale: float = 0.3
    geometry_init_max_projected_sigma: float = 8.0
    geometry_init_max_axis_ratio: float = 10.0
    geometry_init_chunk_size: int = 4096
    geometry_init_linear_retry: bool = False
    geometry_init_retry_neighbors: int = 48
    geometry_init_spacing_compensation: bool = False
    geometry_init_spacing_max_range: float = 20.0
    geometry_init_spacing_max_factor: float = 1.5
    initialization_dedup_before_geometry: bool = True
    use_initialization_diagnostics: bool = False
    initialization_diagnostic_every_keyframes: int = 10
    use_geometry_diagnostics: bool = False
    geometry_diagnostic_max_spacing_queries: int = 256
    use_rgb_residual_insertion: bool = False
    rgb_insert_l1_threshold: float = 0.15
    rgb_insert_depth_abs_tolerance: float = 0.5
    rgb_insert_depth_rel_tolerance: float = 0.03
    rgb_insert_max_points_per_keyframe: int = 5000
    use_flow_densification: bool = False
    flow_keyframe_interval: int = 7
    flow_reference_keyframe_gap: int = 1
    flow_num_samples: int = 2000
    flow_max_insert_points: int = 1000
    flow_only_fill_low_alpha: bool = True
    flow_alpha_threshold: float = 0.95
    flow_fb_consistency_threshold: float = 1.0
    flow_min_parallax_deg: float = 1.0
    flow_max_reprojection_error: float = 1.5
    flow_check_lidar_depth: bool = True
    flow_lidar_depth_abs_tolerance: float = 1.0
    flow_lidar_depth_rel_tolerance: float = 0.08
    flow_voxel_size: float = 0.08
    use_clone_split: bool = False
    clone_split_every_iterations: int = 100
    clone_split_grad_threshold: float = 0.0002
    clone_split_scale_threshold: float = 0.06
    clone_split_min_opacity: float = 0.01
    clone_split_min_observations: int = 2
    clone_split_children: int = 2
    clone_split_max_points_per_event: int = 5000
    clone_split_static_only: bool = True
    scaling_scale: float = 1.0
    initial_opacity: float = 0.1
    position_lr: float = 0.00016
    feature_lr: float = 0.005
    opacity_lr: float = 0.05
    scaling_lr: float = 0.005
    rotation_lr: float = 0.001
    # The backend owns its mapping loop, so this explicitly opts it into the
    # shared post-optimizer geometry repair.
    post_step_geometry_stabilization: bool = False
    apply_exposure: bool = False
    exposure_lr: float = 0.001
    lambda_dssim: float = 0.2
    use_training_ssim: bool = True
    use_masked_rgb_mse: bool = False
    lambda_rgb_l2: float = 0.1
    optimize_depth: bool = True
    lambda_depth: float = 0.005
    masked_training: bool = True
    use_reconstruction_mask: bool = True
    # Tracking's hard gradient mask must not hide flat surfaces from mapping.
    mapping_use_grad_mask: bool = False
    far_depth_max: float = 0.0
    use_rendered_far_mask: bool = True
    invalid_region_alpha_weight: float = 0.05
    sky_free_space_weight: float = 0.0
    sky_free_space_target_transmittance: float = 0.99
    sky_prune_every_keyframes: int = 0
    sky_prune_num_views: int = 6
    opacity_prune_threshold: float = 0.01
    opacity_prune_every_keyframes: int = 1
    use_vcp: bool = False
    vcp_mode: str = "high_error"
    vcp_candidate_fraction: float = 0.01
    vcp_max_candidates: int = 128
    vcp_validation_batch_size: int = 32
    vcp_history_views: int = 4
    vcp_validation_rgb_tolerance: float = 0.001
    vcp_validation_depth_tolerance: float = 0.02
    vcp_validation_patch_size: int = 16
    vcp_start_keyframes: int = 150
    vcp_end_keyframes: int = 300
    vcp_every_keyframes: int = 30
    vcp_num_views: int = 10
    vcp_loss_threshold: float = 0.1
    vcp_score_threshold: float = 0.9
    vcp_opacity_threshold: float = 0.1
    vcp_min_age_frames: int = 20
    vcp_static_only: bool = True
    vcp_min_views: int = 2
    vcp_max_prune_fraction: float = 0.05
    outlier_prune_every_frames: int = 100
    outlier_prune_min_age_frames: int = 20
    outlier_prune_static_only: bool = True
    outlier_scale_abs_max: float = 0.5
    outlier_scale_quantile: float = 0.995
    outlier_scale_quantile_multiplier: float = 4.0
    outlier_color_out_of_range_margin: float = 0.1
    outlier_color_other_channel_max: float = 0.2
    outlier_color_dominance_min: float = 0.8
    outlier_color_opacity_min: float = 0.1
    outlier_sh_rest_abs_max: float = 3.0
    outlier_sh_channel_dominance_min: float = 2.0
    outlier_prune_chunk_size: int = 262144
    depth_completion: bool = False
    depth_completion_iterations: int = 24
    depth_completion_edge_threshold: float = 0.1
    sky_depth_mask: bool = True
    sky_depth_mask_margin: int = 5
    sparse_optimizer: bool = True
    use_pose_ba: bool = True
    pose_ba_iterations: int = 15
    initial_pose_ba_iterations: int = 300
    pose_ba_window: int = 15
    pose_ba_lr_scale: float = 0.5
    pose_ba_optimize_exposure: bool = False
    pose_ba_exposure_lr: float = 0.01
    add_new_points_after_pose_ba: bool = True
    random_background: bool = False
    white_background: bool = False
    initialization_window_size: int = 4
    seed: int = 0
    debug: bool = False

    @classmethod
    def from_dict(cls, config: Dict[str, Any]) -> "MappingConfig":
        backend = config.get("Backend", {}) or {}
        values = backend.get("Mapping", {}) or {}
        training = config.get("Training", {}) or {}
        dataset = config.get("Dataset", {}) or {}
        results = config.get("Results", {}) or {}

        def value(name: str, fallback: Any) -> Any:
            return values.get(name, fallback)

        def quality_float(name, fallback, lower=0.0, upper=None):
            result = float(value(name, fallback))
            if not isfinite(result):
                raise ValueError(f"{name} must be finite")
            result = max(lower, result)
            return min(upper, result) if upper is not None else result

        vcp_mode = str(value("vcp_mode", "high_error")).strip().lower()
        if vcp_mode not in {"high_error", "validated_low_contribution"}:
            raise ValueError(f"Unknown vcp_mode: {vcp_mode}")
        hole_voxel_size = float(value("nonkeyframe_hole_voxel_size", 0.20))
        if not isfinite(hole_voxel_size) or hole_voxel_size <= 0:
            raise ValueError("nonkeyframe_hole_voxel_size must be finite and positive")
        nonkeyframe_policy = str(value("nonkeyframe_sampling_policy", "uniform")).strip().lower()
        if nonkeyframe_policy not in {"uniform", "coverage"}:
            raise ValueError("Unknown nonkeyframe_sampling_policy: " + nonkeyframe_policy)
        nonkeyframe_loss_mode = str(value("nonkeyframe_loss_mode", "inherit")).strip().lower()
        if nonkeyframe_loss_mode not in {"inherit", "rgb"}:
            raise ValueError("Unknown nonkeyframe_loss_mode: " + nonkeyframe_loss_mode)
        sky_weight, sky_prune_every = sky_free_space_schedule(config)
        sky_transmittance = float(value("sky_free_space_target_transmittance", 0.99))
        if not 0.0 < sky_transmittance <= 1.0:
            raise ValueError("sky_free_space_target_transmittance must be in (0, 1]")
        return cls(
            init_iterations=max(0, int(value("init_iterations", 100))),
            keyframe_iterations=max(1, int(value("keyframe_iterations", 100))),
            use_nonkeyframe_mapping=_as_bool(
                value("use_nonkeyframe_mapping", False)
            ),
            nonkeyframe_sample_count=max(
                0, int(value("nonkeyframe_sample_count", 3))
            ),
            nonkeyframe_sampling_policy=nonkeyframe_policy,
            nonkeyframe_loss_mode=nonkeyframe_loss_mode,
            use_nonkeyframe_hole_insertion=_as_bool(
                value("use_nonkeyframe_hole_insertion", False)
            ),
            nonkeyframe_insert_max_points=max(
                0, int(value("nonkeyframe_insert_max_points", 500))
            ),
            use_nonkeyframe_hole_spatial_dedup=_as_bool(value("use_nonkeyframe_hole_spatial_dedup", False)),
            nonkeyframe_hole_voxel_size=hole_voxel_size,
            idle_iterations=max(0, int(value("idle_iterations", 0))),
            refinement_iterations=max(
                0, int(value("refinement_iterations", 1000))
            ),
            max_train_keyframes=max(
                1, int(value("max_train_keyframes", 100))
            ),
            use_history_window=_as_bool(value("use_history_window", False)),
            history_window_keyframes=max(
                1, int(value("history_window_keyframes", 200))
            ),
            force_recent_mapping=_as_bool(
                value("force_recent_mapping", False)
            ),
            mapping_recent_keyframes=max(
                1, int(value("mapping_recent_keyframes", 10))
            ),
            mapping_recent_iterations=max(
                0, int(value("mapping_recent_iterations", 30))
            ),
            use_training_quality_filter=_as_bool(
                value("use_training_quality_filter", False)
            ),
            quality_min_observations=max(1, int(value("quality_min_observations", 8))),
            quality_patience=max(1, int(value("quality_patience", 3))),
            quality_ema_decay=quality_float("quality_ema_decay", 0.8, upper=0.999),
            quality_rgb_mse_threshold=quality_float("quality_rgb_mse_threshold", 0.001),
            quality_depth_l1_threshold=quality_float("quality_depth_l1_threshold", 0.3),
            quality_max_depth_invalid_fraction=quality_float(
                "quality_max_depth_invalid_fraction", 0.05, upper=1.0),
            quality_min_depth_pixels=max(1, int(value("quality_min_depth_pixels", 16))),
            quality_min_valid_pixels=max(1, int(value("quality_min_valid_pixels", 256))),
            quality_min_coverage=quality_float("quality_min_coverage", 0.9, upper=1.0),
            quality_reactivate_ratio=quality_float("quality_reactivate_ratio", 1.5, lower=1.0),
            quality_review_interval=max(1, int(value("quality_review_interval", 20))),
            quality_review_count=max(0, int(value("quality_review_count", 2))),
            quality_max_active_views=max(1, int(value("quality_max_active_views", 200))),
            quality_history_cache_size=max(0, int(value("quality_history_cache_size", 40))),
            quality_max_nonkeyframes=max(0, int(value("quality_max_nonkeyframes", 200))),
            use_training_depth_diagnostics=_as_bool(
                value("use_training_depth_diagnostics", False)
            ),
            training_depth_diagnostic_every=max(
                1, int(value("training_depth_diagnostic_every", 200))
            ),
            training_depth_outlier_abs_threshold=quality_float(
                "training_depth_outlier_abs_threshold", 0.3
            ),
            training_depth_outlier_rel_threshold=quality_float(
                "training_depth_outlier_rel_threshold", 0.1
            ),
            max_depth=float(
                value("max_depth", dataset.get("lidar_depth_max", 80.0))
            ),
            min_depth=max(0.0, float(value("min_depth", 0.1))),
            alpha_insert_threshold=float(
                value("alpha_insert_threshold", 0.99)
            ),
            keyframe_insert_voxel_dedup=_as_bool(
                value("keyframe_insert_voxel_dedup", False)
            ),
            keyframe_insert_voxel_size=max(
                0.0, float(value("keyframe_insert_voxel_size", 0.08))
            ),
            use_lidar_seed_positions=_as_bool(value("use_lidar_seed_positions", False)),
            lidar_seed_depth_abs_tolerance=quality_float("lidar_seed_depth_abs_tolerance", 0.05),
            lidar_seed_depth_rel_tolerance=quality_float("lidar_seed_depth_rel_tolerance", 0.005),
            use_lidar_geometry_init=_as_bool(value("use_lidar_geometry_init", False)),
            geometry_init_neighbors=max(3, int(value("geometry_init_neighbors", 12))),
            geometry_init_min_neighbors=max(3, int(value("geometry_init_min_neighbors", 6))),
            geometry_init_radius=quality_float("geometry_init_radius", 1.0, lower=1e-6),
            geometry_init_planarity_ratio=quality_float("geometry_init_planarity_ratio", 0.1, upper=1.0),
            geometry_init_linearity_ratio=quality_float("geometry_init_linearity_ratio", 0.1, upper=1.0),
            geometry_init_depth_abs_tolerance=quality_float("geometry_init_depth_abs_tolerance", 0.3),
            geometry_init_depth_rel_tolerance=quality_float("geometry_init_depth_rel_tolerance", 0.03),
            geometry_init_normal_scale_ratio=quality_float("geometry_init_normal_scale_ratio", 0.2, lower=1e-6, upper=1.0),
            geometry_init_min_scale=quality_float("geometry_init_min_scale", 0.001, lower=1e-7),
            geometry_init_max_scale=quality_float("geometry_init_max_scale", 0.3, lower=1e-7),
            geometry_init_max_projected_sigma=quality_float("geometry_init_max_projected_sigma", 8.0, lower=1e-6),
            geometry_init_max_axis_ratio=quality_float("geometry_init_max_axis_ratio", 10.0, lower=1.0),
            geometry_init_chunk_size=max(1, int(value("geometry_init_chunk_size", 4096))),
            geometry_init_linear_retry=_as_bool(value("geometry_init_linear_retry", False)),
            geometry_init_retry_neighbors=max(3, min(128, int(value("geometry_init_retry_neighbors", 48)))),
            geometry_init_spacing_compensation=_as_bool(value("geometry_init_spacing_compensation", False)),
            geometry_init_spacing_max_range=quality_float("geometry_init_spacing_max_range", 20.0, lower=1e-6),
            geometry_init_spacing_max_factor=quality_float("geometry_init_spacing_max_factor", 1.5, lower=1.0, upper=2.0),
            initialization_dedup_before_geometry=_as_bool(value("initialization_dedup_before_geometry", True)),
            use_initialization_diagnostics=_as_bool(value("use_initialization_diagnostics", False)),
            initialization_diagnostic_every_keyframes=max(1, int(value("initialization_diagnostic_every_keyframes", 10))),
            use_geometry_diagnostics=_as_bool(value("use_geometry_diagnostics", False)),
            geometry_diagnostic_max_spacing_queries=max(1, min(4096, int(value("geometry_diagnostic_max_spacing_queries", 256)))),
            use_rgb_residual_insertion=_as_bool(
                value("use_rgb_residual_insertion", False)
            ),
            rgb_insert_l1_threshold=max(
                0.0, float(value("rgb_insert_l1_threshold", 0.15))
            ),
            rgb_insert_depth_abs_tolerance=max(
                0.0,
                float(value("rgb_insert_depth_abs_tolerance", 0.5)),
            ),
            rgb_insert_depth_rel_tolerance=max(
                0.0,
                float(value("rgb_insert_depth_rel_tolerance", 0.03)),
            ),
            rgb_insert_max_points_per_keyframe=max(
                0,
                int(value("rgb_insert_max_points_per_keyframe", 5000)),
            ),
            use_flow_densification=_as_bool(
                value("use_flow_densification", False)
            ),
            flow_keyframe_interval=max(
                1, int(value("flow_keyframe_interval", 7))
            ),
            flow_reference_keyframe_gap=max(
                1, int(value("flow_reference_keyframe_gap", 1))
            ),
            flow_num_samples=max(
                0, int(value("flow_num_samples", 2000))
            ),
            flow_max_insert_points=max(
                0, int(value("flow_max_insert_points", 1000))
            ),
            flow_only_fill_low_alpha=_as_bool(
                value("flow_only_fill_low_alpha", True), True
            ),
            flow_alpha_threshold=min(
                1.0,
                max(0.0, float(value("flow_alpha_threshold", 0.95))),
            ),
            flow_fb_consistency_threshold=max(
                0.0,
                float(value("flow_fb_consistency_threshold", 1.0)),
            ),
            flow_min_parallax_deg=max(
                0.0, float(value("flow_min_parallax_deg", 1.0))
            ),
            flow_max_reprojection_error=max(
                0.0,
                float(value("flow_max_reprojection_error", 1.5)),
            ),
            flow_check_lidar_depth=_as_bool(
                value("flow_check_lidar_depth", True), True
            ),
            flow_lidar_depth_abs_tolerance=max(
                0.0,
                float(value("flow_lidar_depth_abs_tolerance", 1.0)),
            ),
            flow_lidar_depth_rel_tolerance=max(
                0.0,
                float(value("flow_lidar_depth_rel_tolerance", 0.08)),
            ),
            flow_voxel_size=max(
                0.0, float(value("flow_voxel_size", 0.08))
            ),
            use_clone_split=_as_bool(value("use_clone_split", False)),
            clone_split_every_iterations=max(
                1, int(value("clone_split_every_iterations", 100))
            ),
            clone_split_grad_threshold=max(
                0.0, float(value("clone_split_grad_threshold", 0.0002))
            ),
            clone_split_scale_threshold=max(
                1e-7, float(value("clone_split_scale_threshold", 0.06))
            ),
            clone_split_min_opacity=min(
                1.0,
                max(0.0, float(value("clone_split_min_opacity", 0.01))),
            ),
            clone_split_min_observations=max(
                1, int(value("clone_split_min_observations", 2))
            ),
            clone_split_children=max(
                2, int(value("clone_split_children", 2))
            ),
            clone_split_max_points_per_event=max(
                0, int(value("clone_split_max_points_per_event", 5000))
            ),
            clone_split_static_only=_as_bool(
                value("clone_split_static_only", True), True
            ),
            scaling_scale=max(1e-6, float(value("scaling_scale", 1.0))),
            initial_opacity=min(
                1.0 - 1e-6,
                max(1e-6, float(value("initial_opacity", 0.1))),
            ),
            position_lr=max(0.0, float(value("position_lr", 0.00016))),
            feature_lr=max(0.0, float(value("feature_lr", 0.005))),
            opacity_lr=max(0.0, float(value("opacity_lr", 0.05))),
            scaling_lr=max(0.0, float(value("scaling_lr", 0.005))),
            rotation_lr=max(0.0, float(value("rotation_lr", 0.001))),
            post_step_geometry_stabilization=_as_bool(
                value("post_step_geometry_stabilization", False)
            ),
            apply_exposure=_as_bool(value("apply_exposure", False)),
            exposure_lr=max(0.0, float(value("exposure_lr", 0.001))),
            lambda_dssim=min(
                1.0, max(0.0, float(value("lambda_dssim", 0.2)))
            ),
            use_training_ssim=_as_bool(value("use_training_ssim", True), True),
            use_masked_rgb_mse=_as_bool(
                value("use_masked_rgb_mse", False)
            ),
            lambda_rgb_l2=max(
                0.0, float(value("lambda_rgb_l2", 0.1))
            ),
            optimize_depth=_as_bool(value("optimize_depth", True), True),
            lambda_depth=max(0.0, float(value("lambda_depth", 0.005))),
            masked_training=_as_bool(
                value("masked_training", results.get("eval_rendering_mask", True)),
                True,
            ),
            use_reconstruction_mask=_as_bool(
                value(
                    "use_reconstruction_mask",
                    training.get("use_no_depth_mask_for_rgb_loss", True),
                ),
                True,
            ),
            mapping_use_grad_mask=_as_bool(value("mapping_use_grad_mask", False)),
            far_depth_max=max(
                0.0,
                float(
                    value(
                        "far_depth_max",
                        dataset.get("lidar_depth_max", 0.0) or 0.0,
                    )
                ),
            ),
            use_rendered_far_mask=_as_bool(
                value("use_rendered_far_mask", True), True
            ),
            invalid_region_alpha_weight=max(
                0.0,
                float(
                    value(
                        "invalid_region_alpha_weight",
                        training.get("no_depth_alpha_weight", 0.05),
                    )
                ),
            ),
            sky_free_space_weight=sky_weight,
            sky_free_space_target_transmittance=sky_transmittance,
            sky_prune_every_keyframes=sky_prune_every,
            sky_prune_num_views=max(3, int(value("sky_prune_num_views", 6))),
            opacity_prune_threshold=max(
                0.0, float(value("opacity_prune_threshold", 0.01))
            ),
            opacity_prune_every_keyframes=max(
                0, int(value("opacity_prune_every_keyframes", 1))
            ),
            use_vcp=_as_bool(value("use_vcp", False)),
            vcp_mode=vcp_mode,
            vcp_candidate_fraction=min(1.0, max(0.0, float(
                value("vcp_candidate_fraction", 0.01)))),
            vcp_max_candidates=max(0, int(value("vcp_max_candidates", 128))),
            vcp_validation_batch_size=max(1, int(value("vcp_validation_batch_size", 32))),
            vcp_history_views=max(0, int(value("vcp_history_views", 4))),
            vcp_validation_rgb_tolerance=max(0.0, float(
                value("vcp_validation_rgb_tolerance", 0.001))),
            vcp_validation_depth_tolerance=max(0.0, float(
                value("vcp_validation_depth_tolerance", 0.02))),
            vcp_validation_patch_size=max(1, int(
                value("vcp_validation_patch_size", 16))),
            vcp_start_keyframes=max(
                0, int(value("vcp_start_keyframes", 150))
            ),
            vcp_end_keyframes=max(
                0, int(value("vcp_end_keyframes", 300))
            ),
            vcp_every_keyframes=max(
                1, int(value("vcp_every_keyframes", 30))
            ),
            vcp_num_views=max(
                2, int(value("vcp_num_views", 10))
            ),
            vcp_loss_threshold=min(
                1.0, max(0.0, float(value("vcp_loss_threshold", 0.1)))
            ),
            vcp_score_threshold=min(
                1.0, max(0.0, float(value("vcp_score_threshold", 0.9)))
            ),
            vcp_opacity_threshold=min(
                1.0, max(0.0, float(value("vcp_opacity_threshold", 0.1)))
            ),
            vcp_min_age_frames=max(
                0, int(value("vcp_min_age_frames", 20))
            ),
            vcp_static_only=_as_bool(
                value("vcp_static_only", True), True
            ),
            vcp_min_views=max(
                1, int(value("vcp_min_views", 2))
            ),
            vcp_max_prune_fraction=min(
                1.0,
                max(0.0, float(value("vcp_max_prune_fraction", 0.05))),
            ),
            outlier_prune_every_frames=max(
                0, int(value("outlier_prune_every_frames", 100))
            ),
            outlier_prune_min_age_frames=max(
                0, int(value("outlier_prune_min_age_frames", 20))
            ),
            outlier_prune_static_only=_as_bool(
                value("outlier_prune_static_only", True), True
            ),
            outlier_scale_abs_max=max(
                0.0, float(value("outlier_scale_abs_max", 0.5))
            ),
            outlier_scale_quantile=min(
                1.0,
                max(0.0, float(value("outlier_scale_quantile", 0.995))),
            ),
            outlier_scale_quantile_multiplier=max(
                0.0,
                float(value("outlier_scale_quantile_multiplier", 4.0)),
            ),
            outlier_color_out_of_range_margin=max(
                0.0,
                float(value("outlier_color_out_of_range_margin", 0.1)),
            ),
            outlier_color_other_channel_max=float(
                value("outlier_color_other_channel_max", 0.2)
            ),
            outlier_color_dominance_min=max(
                0.0, float(value("outlier_color_dominance_min", 0.8))
            ),
            outlier_color_opacity_min=min(
                1.0,
                max(0.0, float(value("outlier_color_opacity_min", 0.1))),
            ),
            outlier_sh_rest_abs_max=max(
                0.0, float(value("outlier_sh_rest_abs_max", 3.0))
            ),
            outlier_sh_channel_dominance_min=max(
                0.0,
                float(value("outlier_sh_channel_dominance_min", 2.0)),
            ),
            outlier_prune_chunk_size=max(
                1024, int(value("outlier_prune_chunk_size", 262144))
            ),
            depth_completion=_as_bool(value("depth_completion", False)),
            depth_completion_iterations=max(
                1, int(value("depth_completion_iterations", 24))
            ),
            depth_completion_edge_threshold=max(
                0.0, float(value("depth_completion_edge_threshold", 0.1))
            ),
            sky_depth_mask=_as_bool(value("sky_depth_mask", True), True),
            sky_depth_mask_margin=max(
                0, int(value("sky_depth_mask_margin", 5))
            ),
            sparse_optimizer=_as_bool(value("sparse_optimizer", True), True),
            use_pose_ba=_as_bool(value("use_pose_ba", True), True),
            pose_ba_iterations=max(
                0,
                int(
                    value(
                        "pose_ba_iterations",
                        training.get("mapping_itr_num", 15),
                    )
                ),
            ),
            initial_pose_ba_iterations=max(
                0, int(value("initial_pose_ba_iterations", 300))
            ),
            pose_ba_window=max(
                1,
                int(
                    value(
                        "pose_ba_window",
                        training.get("pose_window", 3),
                    )
                ),
            ),
            pose_ba_lr_scale=max(
                0.0, float(value("pose_ba_lr_scale", 0.5))
            ),
            pose_ba_optimize_exposure=_as_bool(
                value("pose_ba_optimize_exposure", False)
            ),
            pose_ba_exposure_lr=max(
                0.0, float(value("pose_ba_exposure_lr", 0.01))
            ),
            add_new_points_after_pose_ba=_as_bool(
                value(
                    "add_new_points_after_pose_ba",
                    training.get("add_new_points_after_pose_opt", True),
                ),
                True,
            ),
            random_background=_as_bool(value("random_background", False)),
            white_background=_as_bool(value("white_background", False)),
            initialization_window_size=max(
                1,
                int(
                    value(
                        "initialization_window_size",
                        training.get(
                            "initialization_window_size",
                            training.get("window_size", 4),
                        ),
                    )
                ),
            ),
            seed=int(value("seed", 0)),
            debug=_as_bool(value("debug", False)),
        )
