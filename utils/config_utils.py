"""One public KITTI configuration, compiled to an independent snapshot per drive."""
import copy
import math
from pathlib import Path

import yaml

from main.dynamic.dynamic_defaults import DYNAMIC
from main.runtime.kitti_defaults import DATASET, LARGE_MAP, MODEL, PIPELINE, RESULTS, TRAINING
from main.lio.lio_defaults import LIO
from main.mapping.mapping_defaults import MAPPER_DEFAULTS, MAPPING, OPTIMIZER

LARGE_MAP_SEQUENCES = {"00", "02", "08"}
LARGE_MAP_VARIANT = "large_map_far150"
LEGACY_LARGE_MAP_VARIANT = "kitti08_far150"
FIELDS = {
    "run": "sequences dynamic use_gui eval_rendering save_trj_tum show_progress_bar",
    "paths": "dataset_root gt_root motionbev_root output_root cache_root sam2_checkpoint depth_repo depth_checkpoint",
    "tracking": "tracking_itr_num kf_interval kf_rotation_deg kf_translation kf_min_translation kf_overlap window_size loop_cooldown_s",
    "mapping": "init_iterations keyframe_iterations max_train_keyframes mapping_recent_iterations nonkeyframe_sample_count min_depth max_depth feature_lr clone_split_every_iterations",
    "dynamic": "dynamic_mapping_extra_iterations dynamic_mapping_recent_frames dynamic_rgb_mse_weight sam2_window_frames sam2_max_objects",
}


class UniqueLoader(yaml.SafeLoader):
    """Reject accidental shadowing instead of silently retaining the last key."""

    def construct_mapping(self, node, deep=False):
        result = super().construct_mapping(node, deep=deep)
        if len(result) != len(node.value):
            raise ValueError(f"Duplicate YAML key in block starting at line {node.start_mark.line + 1}")
        return result


def read_settings(path):
    settings = yaml.load(Path(path).read_text(encoding="utf-8"), Loader=UniqueLoader)
    if not isinstance(settings, dict) or settings.keys() != FIELDS.keys():
        raise ValueError("Expected KITTI settings with sections: " + ", ".join(FIELDS))
    for group, fields in FIELDS.items():
        values = settings[group]
        if not isinstance(values, dict):
            raise ValueError(f"{group} must be a mapping")
        mismatch = set(fields.split()) ^ values.keys()
        if mismatch:
            raise ValueError(f"{group} missing or unknown keys: {sorted(mismatch, key=str)}")
    for key, value in settings["run"].items():
        if key == "sequences":
            if not isinstance(value, list) or not value:
                raise ValueError("run.sequences must be a nonempty list of sequence IDs")
        elif not isinstance(value, bool):
            raise ValueError(f"run.{key} must be true or false")
    for key, value in settings["paths"].items():
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"paths.{key} must not be empty")
    for group in ("tracking", "mapping", "dynamic"):
        for key, value in settings[group].items():
            if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                raise ValueError(f"{group}.{key} must be finite and nonnegative")
    for group, keys in (
        ("tracking", ("tracking_itr_num", "kf_interval", "window_size")),
        ("mapping", ("init_iterations", "keyframe_iterations", "max_train_keyframes",
                     "mapping_recent_iterations", "nonkeyframe_sample_count", "clone_split_every_iterations")),
        ("dynamic", ("dynamic_mapping_extra_iterations", "dynamic_mapping_recent_frames",
                     "sam2_window_frames", "sam2_max_objects")),
    ):
        for key in keys:
            value = settings[group][key]
            optional = key in {"nonkeyframe_sample_count", "mapping_recent_iterations", "dynamic_mapping_extra_iterations"}
            if type(value) is not int or (not optional and value == 0):
                raise ValueError(f"{group}.{key} must be a {'nonnegative' if optional else 'positive'} integer")
    dynamic = settings["dynamic"]
    if dynamic["dynamic_mapping_extra_iterations"] > 256:
        raise ValueError("dynamic.dynamic_mapping_extra_iterations must not exceed 256")
    if not 2 <= dynamic["sam2_window_frames"] <= 16:
        raise ValueError("dynamic.sam2_window_frames must be between 2 and 16")
    if dynamic["sam2_max_objects"] > 8:
        raise ValueError("dynamic.sam2_max_objects must not exceed 8")
    if settings["mapping"]["max_depth"] <= settings["mapping"]["min_depth"]:
        raise ValueError("mapping.max_depth must exceed min_depth")
    init_size = max(TRAINING["initialization_window_size"], MAPPER_DEFAULTS["initialization_window_size"])
    if settings["tracking"]["window_size"] < init_size:
        raise ValueError(f"tracking.window_size must hold at least {init_size} initial keyframes")
    if settings["tracking"]["kf_overlap"] > 1:
        raise ValueError("tracking.kf_overlap must not exceed 1")
    return settings


def build_config(settings, sequence):
    """Resolve the recipe before input checks, independently of the YAML's filename."""
    paths = settings["paths"]
    run = settings["run"]
    training = {**TRAINING, **LIO, **MAPPING, **DYNAMIC, **settings["tracking"], **settings["dynamic"]}
    training.update(use_dynamic_gaussians=run["dynamic"], monocular=True,
                    history_view_cache_directory=paths["cache_root"], sam2_checkpoint=paths["sam2_checkpoint"])
    results = dict(RESULTS, save_dir=paths["output_root"], trajectory_reference_root=paths["gt_root"])
    for key in ("use_gui", "eval_rendering", "save_trj_tum", "show_progress_bar"):
        results[key] = run[key]
    mapping = copy.deepcopy(MAPPER_DEFAULTS)
    mapping.update(settings["mapping"])
    mapping["monocular_static_depth"].update(repo_path=paths["depth_repo"], checkpoint=paths["depth_checkpoint"])
    pipeline = dict(PIPELINE)
    if sequence in LARGE_MAP_SEQUENCES:
        pipeline["native_rasterizer_variant"] = LARGE_MAP_VARIANT
        training.update(LARGE_MAP)
        results["release_backend_before_final_render"] = True
    elif sequence == "01":
        mapping["online_sky_cleanup"]["top_gap_prune_delay_mono_keyframes"] = 75
    return copy.deepcopy({
        "Dataset": dict(DATASET, motionbev_prediction_path=paths["motionbev_root"]),
        "Backend": {"type": "gaussian_mapping", "Mapping": mapping},
        "Training": training,
        "Results": results,
        "opt_params": OPTIMIZER,
        "model_params": MODEL,
        "pipeline_params": pipeline,
    })


def upgrade_mapping_keys(config):
    """Translate pre-rename worker snapshots and checkpoint settings in memory."""
    def rename(section, old, new):
        if old not in section:
            return
        if new in section and section[new] != section[old]:
            raise ValueError(f"Conflicting mapping settings: {old} and {new}")
        section[new] = section.pop(old)

    backend = config.get("Backend") or {}
    if backend.get("type") in ("gaussian_lic", "gaussian-lic", "lic"):
        backend["type"] = "gaussian_mapping"
    rename(backend, "GaussianLIC", "Mapping")

    mapping = backend.get("Mapping") or {}
    rename(mapping, "use_monogs_reconstruction_mask", "use_reconstruction_mask")
    for key in list(mapping):
        if key == "use_fastgs_vcp" or (isinstance(key, str) and key.startswith("fastgs_vcp_")):
            new = key.replace("fastgs_vcp", "vcp", 1)
            if new in MAPPER_DEFAULTS:
                rename(mapping, key, new)

    pipeline = config.get("pipeline_params") or {}
    rename(pipeline, "gggs_kernel_size", "rasterizer_kernel_size")
    rename(pipeline, "gggs_require_depth", "rasterizer_require_depth")
    rename(pipeline, "gggs_calibrated_pixel_centers", "calibrated_pixel_centers")
    if pipeline.get("native_rasterizer_variant") == LEGACY_LARGE_MAP_VARIANT:
        pipeline["native_rasterizer_variant"] = LARGE_MAP_VARIANT

    training = config.get("Training") or {}
    rename(training, "use_lio_patchworkpp_ground_source", "use_lio_polar_ground_source")
    rename(training, "use_lio_patchworkpp_ground_local_map", "use_lio_polar_ground_local_map")
    rename(training, "lidar_icp_patchworkpp_ground_source", "lidar_icp_polar_ground_source")
    for key in list(training):
        if not isinstance(key, str):
            continue
        if key.startswith("lidar_kiss_icp_"):
            new = key.replace("lidar_kiss_icp_", "robust_icp_", 1)
            if new in TRAINING or new in ("robust_icp_fixed_threshold", "robust_icp_kernel_scale"):
                rename(training, key, new)
        elif key.startswith("lio_patchworkpp_"):
            new = key.replace("lio_patchworkpp_", "lio_ground_", 1)
            if new in LIO:
                rename(training, key, new)
        elif key.startswith(("gaussian_lic_", "use_gaussian_lic_")):
            new = key.replace("gaussian_lic_", "mapping_", 1)
            if key == "gaussian_lic_mapping_timing_sync":
                new = "mapping_timing_sync"
            if new in MAPPING or new in LARGE_MAP:
                rename(training, key, new)


def load_config(path):
    """The worker only accepts a resolved snapshot, never another template."""
    config = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(config, dict) or "dataset_path" not in config.get("Dataset", {}):
        raise ValueError("Run python scripts/run_kitti_sequences.py first; the worker expects a resolved per-drive snapshot")
    upgrade_mapping_keys(config)
    if config["Backend"]["type"] != "gaussian_mapping" or not config["Training"]["use_lio_frontend_pose"]:
        raise ValueError("Expected KITTI LIO + Gaussian mapping")
    return config
