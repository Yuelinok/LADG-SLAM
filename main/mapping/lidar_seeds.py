"""Project original LiDAR returns without quantizing their 3D positions.

The seed builder needs only NumPy and works without a renderer or CUDA.  The
camera extrinsic maps LiDAR directly to the rectified image camera: KITTI's
image_02 offset is already absorbed by ``_load_kitti_lidar_calibration``.
"""

from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import numpy as np


@dataclass(frozen=True)
class LidarSeeds:
    points_camera: np.ndarray
    pixels: np.ndarray  # [v, u], one nearest return per rounded pixel
    uv: np.ndarray  # [u, v], original subpixel projection for color sampling
    source_indices: np.ndarray


def _numpy(value: Any, dtype=None) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value, dtype=dtype)


def _empty_seeds() -> LidarSeeds:
    return LidarSeeds(
        np.empty((0, 3), dtype=np.float32),
        np.empty((0, 2), dtype=np.int64),
        np.empty((0, 2), dtype=np.float32),
        np.empty((0,), dtype=np.int64),
    )


def build_lidar_seeds(
    viewpoint: Any,
    prepared_depth: np.ndarray,
    min_depth: float,
    max_depth: float,
    depth_abs_tolerance: float = 0.05,
    depth_rel_tolerance: float = 0.005,
) -> Tuple[Optional[LidarSeeds], Dict[str, Any]]:
    """Return static, visible original returns and JSON-compatible diagnostics.

    ``None`` means that original-return metadata is unavailable or invalid,
    allowing callers to fall back to depth backprojection. An empty seed set
    means the inputs were valid but all returns were rejected; it must NOT
    trigger fallback. The nearest positive-depth return wins before masking,
    so deleting a dynamic foreground return cannot expose a hidden background.

    Prepared depth remains authoritative for initialization eligibility.
    Agreement uses ``abs_tolerance + rel_tolerance * camera_z``. Bilinear
    footprints crossing a dynamic image mask or a known depth discontinuity
    are rejected. Missing sparse neighbor depths alone do not reject a seed.
    """
    stats = {
        "fallback_reason": "",
        "input_points": 0,
        "finite_positive_points": 0,
        "projected_points": 0,
        "zbuffer_points": 0,
        "duplicate_pixel_rejected": 0,
        "depth_range_rejected": 0,
        "dynamic_lidar_rejected": 0,
        "dynamic_image_rejected": 0,
        "depth_agreement_rejected": 0,
        "footprint_dynamic_rejected": 0,
        "footprint_depth_rejected": 0,
        "kept_points": 0,
        "pixel_backprojection_error_mean_m": 0.0,
        "pixel_backprojection_error_p95_m": 0.0,
        "pixel_backprojection_error_max_m": 0.0,
    }

    def unavailable(reason):
        stats["fallback_reason"] = reason
        return None, stats

    raw = getattr(viewpoint, "lidar", None)
    if raw is None:
        return unavailable("missing_lidar")
    extrinsic = getattr(viewpoint, "lidar_extrinsic", None)
    if extrinsic is None:
        return unavailable("missing_lidar_extrinsic")
    try:
        raw = _numpy(raw, np.float64)
        if raw.ndim != 2 or raw.shape[1] < 3:
            return unavailable("invalid_lidar_shape")
        stats["input_points"] = int(raw.shape[0])
        extrinsic = _numpy(extrinsic, np.float64)
        if (
            extrinsic.shape != (4, 4)
            or not np.isfinite(extrinsic).all()
            or not np.allclose(extrinsic[3], [0.0, 0.0, 0.0, 1.0])
            or not np.allclose(
                extrinsic[:3, :3].T @ extrinsic[:3, :3], np.eye(3), atol=1e-3
            )
            or np.linalg.det(extrinsic[:3, :3]) <= 0
        ):
            return unavailable("invalid_lidar_extrinsic")
        depth = _numpy(prepared_depth, np.float32)
        if depth.ndim != 2 or 0 in depth.shape:
            return unavailable("invalid_prepared_depth")
        height, width = depth.shape
        if (
            int(getattr(viewpoint, "image_height", height)) != height
            or int(getattr(viewpoint, "image_width", width)) != width
        ):
            return unavailable("depth_image_size_mismatch")
        fx, fy, cx, cy = [float(getattr(viewpoint, key)) for key in ("fx", "fy", "cx", "cy")]
        if not np.isfinite([fx, fy, cx, cy]).all() or min(fx, fy) <= 0:
            return unavailable("invalid_camera_intrinsics")
        limits = [min_depth, max_depth, depth_abs_tolerance, depth_rel_tolerance]
        if (
            not np.isfinite(limits).all()
            or min_depth < 0
            or max_depth <= min_depth
            or min(depth_abs_tolerance, depth_rel_tolerance) < 0
        ):
            return unavailable("invalid_depth_limits")

        from main.dynamic.dynamic_masks import reconstruction_dynamic_mask
        mask_config = getattr(viewpoint, "_dynamic_reconstruction_config", {})
        tight_enabled = bool(mask_config.get("Training", {}).get("use_dynamic_reconstruction_mask", False))
        dynamic_lidar = np.zeros(raw.shape[0], dtype=bool)
        # Raw labels distinguish the observed object from adjacent static
        # returns inside an expanded box. Keep the box fallback for old inputs.
        lidar_keys = (("dynamic_lidar_mask",) if tight_enabled
            and getattr(viewpoint, "dynamic_lidar_mask", None) is not None
            else ("dynamic_lidar_mask", "dynamic_lidar_box_mask"))
        for key in lidar_keys:
            mask = getattr(viewpoint, key, None)
            if mask is None:
                continue
            mask = _numpy(mask, bool).reshape(-1)
            if mask.shape != dynamic_lidar.shape:
                return unavailable("invalid_" + key)
            dynamic_lidar |= mask
        dynamic_image = np.zeros(depth.shape, dtype=bool)
        image_masks = (("reconstruction_dynamic_mask", reconstruction_dynamic_mask(viewpoint)),) if tight_enabled else (
            (key, getattr(viewpoint, key, None)) for key in ("dynamic_image_mask", "dynamic_init_image_mask"))
        for key, mask in image_masks:
            if mask is None:
                continue
            mask = _numpy(mask, bool)
            while mask.ndim > 2 and mask.shape[0] == 1:
                mask = mask[0]
            if mask.shape != depth.shape:
                return unavailable("invalid_" + key)
            dynamic_image |= mask
        if tight_enabled:
            mask_stats = getattr(viewpoint, "_dynamic_reconstruction_mask_stats", {}) or {}
            stats["reconstruction_mask_status"] = mask_stats.get("status", "unavailable")
            stats["reconstruction_mask_fallback_reason"] = mask_stats.get("fallback_reason", "")
    except (AttributeError, TypeError, ValueError, RuntimeError, OverflowError):
        return unavailable("invalid_lidar_metadata")

    # Filter nonfinite input before matrix multiplication to avoid NaN warnings.
    source = np.flatnonzero(np.isfinite(raw[:, :3]).all(axis=1))
    points = raw[source, :3] @ extrinsic[:3, :3].T + extrinsic[:3, 3]
    positive = np.isfinite(points).all(axis=1) & (points[:, 2] > 0)
    source, points = source[positive], points[positive]
    stats["finite_positive_points"] = int(len(source))
    if not len(source):
        return _empty_seeds(), stats

    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        uv = points[:, :2] / points[:, 2:3]
        uv = uv * [fx, fy] + [cx, cy]
    # Require subpixel coordinates inside the image, not merely rounded pixels.
    in_bounds = (
        np.isfinite(uv).all(axis=1)
        & (uv[:, 0] >= 0)
        & (uv[:, 0] <= width - 1)
        & (uv[:, 1] >= 0)
        & (uv[:, 1] <= height - 1)
    )
    source, points, uv = source[in_bounds], points[in_bounds], uv[in_bounds]
    stats["projected_points"] = int(len(source))
    if not len(source):
        return _empty_seeds(), stats

    pixels = np.rint(uv).astype(np.int64)[:, ::-1].copy()
    flat_pixels = pixels[:, 0] * width + pixels[:, 1]
    # lexsort: row-major pixel first, camera depth second, source index for ties.
    order = np.lexsort((source, points[:, 2], flat_pixels))
    ordered_pixels = flat_pixels[order]
    winners = order[np.r_[True, ordered_pixels[1:] != ordered_pixels[:-1]]]
    source, points, uv, pixels = (
        source[winners], points[winners], uv[winners], pixels[winners]
    )
    stats["zbuffer_points"] = int(len(source))
    stats["duplicate_pixel_rejected"] = int(len(order) - len(source))

    v, u = pixels[:, 0], pixels[:, 1]
    z = points[:, 2]
    keep = np.ones(len(source), dtype=bool)

    def reject(mask, key):
        stats[key] = int(np.count_nonzero(keep & mask))
        keep[mask] = False

    reject((z <= min_depth) | (z > max_depth), "depth_range_rejected")
    reject(dynamic_lidar[source], "dynamic_lidar_rejected")
    reject(dynamic_image[v, u], "dynamic_image_rejected")
    measured = depth[v, u]
    tolerance = depth_abs_tolerance + depth_rel_tolerance * z
    reject(
        ~np.isfinite(measured)
        | (measured <= min_depth)
        | (measured > max_depth)
        | (np.abs(measured - z) > tolerance),
        "depth_agreement_rejected",
    )

    # Check only corners carrying positive interpolation weight, so a return
    # exactly on a pixel center is not rejected by an unrelated adjacent pixel.
    x0, y0 = np.floor(uv[:, 0]).astype(np.int64), np.floor(uv[:, 1]).astype(np.int64)
    x1, y1 = np.minimum(x0 + 1, width - 1), np.minimum(y0 + 1, height - 1)
    dx, dy = uv[:, 0] - x0, uv[:, 1] - y0
    footprint_dynamic = np.zeros(len(source), dtype=bool)
    footprint_depth = np.zeros(len(source), dtype=bool)
    for x, y, weight in (
        (x0, y0, (1 - dx) * (1 - dy)),
        (x1, y0, dx * (1 - dy)),
        (x0, y1, (1 - dx) * dy),
        (x1, y1, dx * dy),
    ):
        active = weight > 0
        footprint_dynamic |= active & dynamic_image[y, x]
        neighbor_depth = depth[y, x]
        known = np.isfinite(neighbor_depth) & (neighbor_depth > 0)
        footprint_depth |= active & known & (np.abs(neighbor_depth - z) > tolerance)
    reject(footprint_dynamic, "footprint_dynamic_rejected")
    reject(footprint_depth, "footprint_depth_rejected")

    source, points, uv, pixels = source[keep], points[keep], uv[keep], pixels[keep]
    stats["kept_points"] = int(len(source))
    if len(source):
        error_xy = (uv - pixels[:, ::-1]) * points[:, 2:3] / [fx, fy]
        errors = np.linalg.norm(error_xy, axis=1)
        stats["pixel_backprojection_error_mean_m"] = float(np.mean(errors))
        stats["pixel_backprojection_error_p95_m"] = float(np.percentile(errors, 95))
        stats["pixel_backprojection_error_max_m"] = float(np.max(errors))
    return LidarSeeds(
        points.astype(np.float32), pixels, uv.astype(np.float32), source
    ), stats


def sample_image_bilinear(image, uv):
    """Sample a ``C,H,W`` tensor at ``N,2`` [u,v] positions, returning ``N,C``.

    Coordinates are clamped to image edges, including images with a single row
    or column. Seed eligibility / dynamic-boundary checks happen in the builder.
    """
    import torch

    if image.ndim != 3 or min(image.shape[1:]) < 1:
        raise ValueError("image must have shape (C, H, W) with positive dimensions")
    if uv.ndim != 2 or uv.shape[1] != 2:
        raise ValueError("uv must have shape (N, 2)")
    if not image.is_floating_point():
        raise ValueError("image must be a floating point tensor")
    uv = uv.to(device=image.device, dtype=image.dtype)
    height, width = image.shape[1:]
    x, y = uv[:, 0].clamp(0, width - 1), uv[:, 1].clamp(0, height - 1)
    x0, y0 = torch.floor(x).long(), torch.floor(y).long()
    x1, y1 = (x0 + 1).clamp_max(width - 1), (y0 + 1).clamp_max(height - 1)
    dx, dy = (x - x0).unsqueeze(1), (y - y0).unsqueeze(1)
    return (
        image[:, y0, x0].T * (1 - dx) * (1 - dy)
        + image[:, y0, x1].T * dx * (1 - dy)
        + image[:, y1, x0].T * (1 - dx) * dy
        + image[:, y1, x1].T * dx * dy
    )
