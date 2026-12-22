"""Current-frame metric depth for non-sky static Gaussian insertion."""

import importlib
import importlib.machinery
from pathlib import Path
import sys
from types import ModuleType

import numpy as np
import torch


_PROJECT = Path(__file__).resolve().parents[2]
_PACKAGE = "_metric_depth_model"
_MIN_DEPTH = .5
_MAX_DEPTH = 80.
_ARCHITECTURES = {
    "vits": (64, (48, 96, 192, 384)),
    "vitb": (128, (96, 192, 384, 768)),
}


def dense_depth_settings(config):
    backend = config.get("Backend") or {}
    settings = (backend.get("Mapping") or {}).get("monocular_static_depth")
    if settings is None:
        return {}
    if not isinstance(settings, dict):
        raise ValueError("Backend.Mapping.monocular_static_depth must be a mapping")
    return settings


def dense_depth_enabled(config):
    settings = dense_depth_settings(config)
    enabled = settings.get("enabled", False)
    if type(enabled) is not bool:
        raise ValueError("monocular_static_depth.enabled must be true or false")
    target = settings.get("target_drive")
    if not enabled or target is None:
        return enabled
    if not isinstance(target, str) or not target or Path(target).name != target:
        raise ValueError("monocular_static_depth.target_drive must be a dataset directory name")
    dataset_path = (config.get("Dataset") or {}).get("dataset_path") or ""
    return target in Path(dataset_path).parts


def _path(settings, key):
    value = settings.get(key)
    if not value:
        raise ValueError(f"monocular_static_depth.{key} must name a local path")
    return (_PROJECT / Path(value).expanduser()).resolve()


def _metric_module(repo):
    metric = repo / "metric_depth" if (repo / "metric_depth").is_dir() else repo
    source = metric / "depth_anything_v2"
    if not (source / "dpt.py").is_file():
        raise FileNotFoundError(f"Depth Anything V2 metric code was not found in {metric}")
    package = sys.modules.get(_PACKAGE)
    if package is None:
        # Import the metric checkout without shadowing a relative-depth
        # checkpoint's Python package or changing the global search path.
        package = ModuleType(_PACKAGE)
        package.__path__ = [str(source)]
        package.__spec__ = importlib.machinery.ModuleSpec(_PACKAGE, None, is_package=True)
        package.__spec__.submodule_search_locations = package.__path__
        sys.modules[_PACKAGE] = package
    elif package.__path__ != [str(source)]:
        raise RuntimeError("A different Depth Anything V2 metric checkout is already imported")
    return importlib.import_module(f"{_PACKAGE}.dpt")


def _array(value):
    return value.detach().cpu().numpy() if torch.is_tensor(value) else np.asarray(value)


def _image_field(value, shape, label):
    array = _array(value)
    if array.shape != shape:
        raise ValueError(f"{label} shape {array.shape} does not match camera shape {shape}")
    return array


def _camera_rgb(camera, shape):
    rgb = _array(camera.original_image)
    if rgb.shape == (3, *shape):
        rgb = rgb.transpose(1, 2, 0)
    if rgb.shape != (*shape, 3):
        raise ValueError(f"Invalid RGB for dense depth camera {camera.uid}: {rgb.shape}")
    if rgb.dtype != np.uint8:
        if not np.isfinite(rgb).all() or np.any((rgb < 0) | (rgb > 1)):
            raise ValueError("Dense depth camera RGB must be uint8 or finite floating point in [0, 1]")
        rgb = np.rint(rgb * 255).astype(np.uint8)
    return np.ascontiguousarray(rgb)


def _metric_anchor_mask(predicted, measured, excluded):
    from scipy.ndimage import minimum_filter

    hits = np.isfinite(measured) & (measured > .1)
    nearest = minimum_filter(np.where(hits, measured, np.inf), size=5,
                             mode="constant", cval=np.inf)
    gap = np.zeros_like(measured)
    np.subtract(measured, nearest, out=gap, where=hits)
    return (hits & (measured >= _MIN_DEPTH) & (measured <= _MAX_DEPTH)
            & (gap <= np.maximum(.5, .05 * measured))
            & ~excluded & np.isfinite(predicted) & (predicted > 0))


def fit_metric_affine(predicted, measured, excluded):
    """Fit camera-z = scale * prediction + bias to visible paired returns."""
    return _fit_metric_affine(predicted, measured, _metric_anchor_mask(predicted, measured, excluded))


def _fit_metric_affine(predicted, measured, anchors):
    from scipy.optimize import least_squares

    x = predicted[anchors].astype(np.float64)
    y = measured[anchors].astype(np.float64)
    stats = {"anchors": len(x), "scale": None, "bias_m": None}
    if len(x) < 30 or np.ptp(x) < 1:
        return None, stats
    design = np.column_stack((x, np.ones_like(x)))
    result = least_squares(
        lambda params: design @ params - y, (1., 0.), jac=lambda _: design.copy(),
        bounds=((.001, -np.inf), (np.inf, np.inf)), loss="huber", f_scale=1.,
        ftol=1e-12, xtol=1e-12, gtol=1e-12, max_nfev=200,
    )
    if not result.success or not np.isfinite(result.x).all():
        return None, stats
    scale, bias = result.x
    stats.update(scale=float(scale), bias_m=float(bias))
    return (np.float32(scale), np.float32(bias)), stats


class DenseStaticDepth:
    """Lazy local Depth Anything V2 Metric with optional LiDAR correction."""

    def __init__(self, settings):
        self.repo = _path(settings, "repo_path")
        self.checkpoint = _path(settings, "checkpoint")
        if not self.checkpoint.is_file():
            raise FileNotFoundError(f"Depth Anything V2 checkpoint was not found: {self.checkpoint}")
        self.device = torch.device(settings.get("device") or "cuda")
        self.input_size = int(settings.get("input_size", 518))
        if self.input_size < 14 or self.input_size % 14:
            raise ValueError("monocular_static_depth.input_size must be a positive multiple of 14")
        self.correction_method = settings.get("correction_method", "metric_affine")
        if self.correction_method not in ("none", "metric_affine", "adaptive_surface_12"):
            raise ValueError(
                "monocular_static_depth.correction_method must be none, metric_affine, or adaptive_surface_12"
            )
        self.surface_rank_policy = settings.get("surface_rank_policy")
        if self.surface_rank_policy not in (None, "upper_tile"):
            raise ValueError("monocular_static_depth.surface_rank_policy must be upper_tile or null")
        self.encoder = settings.get("encoder", "vits")
        if self.encoder not in ("vits", "vitb"):
            raise ValueError("monocular_static_depth.encoder must be vits or vitb")
        self.model = None
        self.preprocess = None
        self.last_fit = None

    def close(self):
        self.model = self.preprocess = None

    def _load(self):
        from torchvision.transforms import Compose

        module = _metric_module(self.repo)
        # Model initialization runs in the SLAM process. Restore its RNG for
        # tracking and mapping even if a checkpoint fails validation.
        devices = [self.device] if self.device.type == "cuda" else []
        features, channels = _ARCHITECTURES[self.encoder]
        with torch.random.fork_rng(devices=devices):
            model = module.DepthAnythingV2(encoder=self.encoder, features=features,
                                          out_channels=channels, max_depth=_MAX_DEPTH)
        state = torch.load(self.checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict(state, strict=True)
        self.model = model.to(self.device).eval()
        self.preprocess = Compose([
            module.Resize(width=self.input_size, height=self.input_size, resize_target=False,
                          keep_aspect_ratio=True, ensure_multiple_of=14,
                          resize_method="lower_bound", image_interpolation_method=module.cv2.INTER_CUBIC),
            module.NormalizeImage(mean=[.485, .456, .406], std=[.229, .224, .225]),
            module.PrepareForNet(),
        ])

    @torch.inference_mode()
    def predict(self, camera, sky_mask, *, measured_depth=None, dynamic_mask=None,
                rgb=None, visual_observation=None):
        """Predict masked metric depth with the configured correction."""
        shape = (int(camera.image_height), int(camera.image_width))
        excluded = _image_field(sky_mask, shape, "Sky mask").astype(bool, copy=True)
        if dynamic_mask is not None:
            excluded |= _image_field(dynamic_mask, shape, "Dynamic mask").astype(bool, copy=False)
        correct_with_lidar = self.correction_method != "none"
        surface = self.correction_method == "adaptive_surface_12"
        self.last_fit = dict(anchors=0, scale=None, bias_m=None,
                             correction_method=self.correction_method, surface_modes=0,
                             surface_status="no_affine_fit" if surface else "not_requested")
        if excluded.all():
            return np.zeros(shape, np.float32)
        if correct_with_lidar:
            if measured_depth is None:
                measured_depth = getattr(camera, "lidar_depth_measured", None)
            if measured_depth is None:
                return np.zeros(shape, np.float32)
            measured = _image_field(measured_depth, shape, "Measured LiDAR depth").astype(np.float32, copy=False)
            observed = np.isfinite(measured) & (measured >= _MIN_DEPTH) & (measured <= _MAX_DEPTH) & ~excluded
            if np.count_nonzero(observed) < 30:
                return np.zeros(shape, np.float32)

        if self.model is None:
            self._load()
        if rgb is None:
            rgb = _camera_rgb(camera, shape)
        # The upstream BGR entry point converts to RGB before this transform.
        image = self.preprocess({"image": rgb / 255.})["image"]
        tensor = torch.from_numpy(image).unsqueeze(0).to(self.device)
        predicted = torch.nn.functional.interpolate(self.model(tensor)[:, None], shape,
                                                    mode="bilinear", align_corners=True)[0, 0]
        predicted = predicted.float().cpu().numpy()
        depth = predicted
        if correct_with_lidar:
            anchors = _metric_anchor_mask(predicted, measured, excluded)
            fit, affine_stats = _fit_metric_affine(predicted, measured, anchors)
            self.last_fit.update(affine_stats)
            if fit is None:
                return np.zeros(shape, np.float32)
            scale, bias = fit
            depth = predicted * scale + bias
            if surface:
                from main.depth.adaptive_surface_depth import refine_metric_depth

                intrinsics = tuple(float(getattr(camera, name)) for name in ("fx", "fy", "cx", "cy"))
                visual_anchors = None if visual_observation is None else visual_observation(depth)
                depth, surface_stats = refine_metric_depth(
                    rgb, predicted, depth, measured, anchors, excluded, intrinsics,
                    visual_anchors=visual_anchors, rank_policy=self.surface_rank_policy)
                self.last_fit.update(surface_stats)
        valid = ~excluded & np.isfinite(depth) & (depth >= _MIN_DEPTH) & (depth <= _MAX_DEPTH)
        return np.where(valid, depth, 0.).astype(np.float32, copy=False)
