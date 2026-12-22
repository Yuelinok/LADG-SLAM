"""Bounded initialization for object LiDAR Gaussians, independent of CUDA."""

from dataclasses import dataclass
import math

import numpy as np


@dataclass(frozen=True)
class DynamicSurfaceInitialization:
    valid_mask: np.ndarray
    world_sigma: np.ndarray
    opacity: float


def _positive(training, name, default):
    value = float(training.get(name, default))
    if not math.isfinite(value) or value <= 0:
        raise ValueError(name + " must be finite and positive")
    return value


def dynamic_surface_initialization(points_camera, fx, fy, training):
    """Return aligned valid rows and isotropic world-space standard deviations.

    A three-neighbor RMS spacing supplies the coverage estimate. Projection
    bounds use both focal lengths, so the larger projected axis is capped and
    the smaller axis reaches the requested floor when feasible. Meter limits
    take priority when depth makes the pixel interval infeasible. No box size
    or image colors are used to enlarge geometry.

    Missing SciPy falls back to the bounded pixel floor without a quadratic
    pairwise-distance allocation. Invalid/behind-camera observations are
    excluded only in this opt-in initialization path.
    """
    points = np.asarray(points_camera, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("Dynamic camera points must have shape [N,3]")
    fx, fy = float(fx), float(fy)
    if not (math.isfinite(fx) and math.isfinite(fy) and fx > 0 and fy > 0):
        raise ValueError("Dynamic initialization requires finite positive focal lengths")
    pixel_min = _positive(training, "dynamic_gaussian_min_pixel_sigma", 1.0)
    pixel_max = _positive(training, "dynamic_gaussian_max_pixel_sigma", 3.0)
    scale_min = _positive(training, "dynamic_gaussian_min_scale", .005)
    scale_max = _positive(training, "dynamic_gaussian_max_scale", .15)
    neighbor_scale = _positive(training, "dynamic_gaussian_neighbor_scale", .7)
    opacity = _positive(training, "dynamic_gaussian_initial_opacity", .5)
    if pixel_min > pixel_max or scale_min > scale_max:
        raise ValueError("Dynamic initialization minimum must not exceed maximum")
    if not (opacity < 1 and 0 < np.float32(opacity) < 1):
        raise ValueError("dynamic_gaussian_initial_opacity must remain between zero and one in float32")
    if not (np.float32(scale_min) > 0 and scale_max <= np.finfo(np.float32).max):
        raise ValueError("Dynamic initialization scale bounds must be representable in float32")

    valid = np.isfinite(points).all(axis=1) & (points[:, 2] > .1)
    points = points[valid]
    if not len(points):
        return DynamicSurfaceInitialization(valid, np.empty(0, dtype=np.float32), opacity)
    spacing = np.zeros(len(points), dtype=np.float64)
    if len(points) > 1:
        try:
            from scipy.spatial import cKDTree
        except ImportError:
            pass
        else:
            distances, _ = cKDTree(points).query(points, k=min(4, len(points)))
            # RMS of up to three other observations, matching the spacing
            # interpretation of the legacy squared-neighbor-distance seed.
            spacing = np.linalg.norm(distances[:, 1:], axis=1) / math.sqrt(distances.shape[1] - 1)

    depth = points[:, 2]
    lower = np.clip(pixel_min * depth / min(fx, fy), scale_min, scale_max)
    upper = np.clip(pixel_max * depth / max(fx, fy), scale_min, scale_max)
    # Extremely unequal focal lengths can also make the two pixel constraints
    # incompatible. Keep the upper projected-axis cap within the meter bounds.
    lower = np.minimum(lower, upper)
    sigma = np.minimum(np.maximum(spacing * neighbor_scale, lower), upper)
    return DynamicSurfaceInitialization(valid, sigma.astype(np.float32), opacity)
