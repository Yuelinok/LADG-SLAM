"""Conservative optical-flow densification for the Gaussian mapper.

Dense flow only proposes 2D correspondences.  A point is inserted after
forward/backward consistency, two-view triangulation, cheirality, parallax,
reprojection, static-region, LiDAR-depth, and voxel-duplicate checks pass.
"""

from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np

from main.mapping.mapping_config import MappingConfig
from main.mapping.depth_processing import build_sky_like_depth_mask


@dataclass(frozen=True)
class FlowDensificationResult:
    points_world: np.ndarray
    target_pixels: np.ndarray
    target_depth: np.ndarray
    stats: Dict[str, float]


def _empty_result(stats: Optional[Dict[str, float]] = None) -> FlowDensificationResult:
    return FlowDensificationResult(
        points_world=np.empty((0, 3), dtype=np.float32),
        target_pixels=np.empty((0, 2), dtype=np.float32),
        target_depth=np.empty((0,), dtype=np.float32),
        stats=stats or {},
    )


def _tensor_numpy(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def camera_matrices(viewpoint: Any) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return K, world-to-camera, and projection matrices."""

    intrinsic = np.array(
        [
            [float(viewpoint.fx), 0.0, float(viewpoint.cx)],
            [0.0, float(viewpoint.fy), float(viewpoint.cy)],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    world_to_camera = np.eye(4, dtype=np.float64)
    world_to_camera[:3, :3] = _tensor_numpy(viewpoint.R).astype(
        np.float64, copy=False
    )
    world_to_camera[:3, 3] = _tensor_numpy(viewpoint.T).reshape(3).astype(
        np.float64, copy=False
    )
    projection = intrinsic @ world_to_camera[:3, :]
    return intrinsic, world_to_camera, projection


def triangulate_and_filter_correspondences(
    source_pixels: np.ndarray,
    target_pixels: np.ndarray,
    source_viewpoint: Any,
    target_viewpoint: Any,
    min_depth: float,
    max_depth: float,
    min_parallax_deg: float,
    max_reprojection_error: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, float]]:
    """Triangulate matches and return world points, target depths, and keep mask."""

    source_pixels = np.asarray(source_pixels, dtype=np.float64).reshape(-1, 2)
    target_pixels = np.asarray(target_pixels, dtype=np.float64).reshape(-1, 2)
    count = int(source_pixels.shape[0])
    keep = np.zeros((count,), dtype=bool)
    stats = {
        "triangulated": float(count),
        "cheirality_depth": 0.0,
        "parallax": 0.0,
        "reprojection": 0.0,
    }
    if count == 0 or target_pixels.shape[0] != count:
        return (
            np.empty((0, 3), dtype=np.float32),
            np.empty((0,), dtype=np.float32),
            keep,
            stats,
        )

    _, source_w2c, source_projection = camera_matrices(source_viewpoint)
    _, target_w2c, target_projection = camera_matrices(target_viewpoint)
    homogeneous = cv2.triangulatePoints(
        source_projection,
        target_projection,
        source_pixels.T,
        target_pixels.T,
    ).T
    valid_h = np.all(np.isfinite(homogeneous), axis=1) & (
        np.abs(homogeneous[:, 3]) > 1e-10
    )
    points_world = np.zeros((count, 3), dtype=np.float64)
    points_world[valid_h] = (
        homogeneous[valid_h, :3] / homogeneous[valid_h, 3:4]
    )

    def camera_points(world_to_camera: np.ndarray) -> np.ndarray:
        return (
            points_world @ world_to_camera[:3, :3].T
            + world_to_camera[:3, 3]
        )

    source_camera = camera_points(source_w2c)
    target_camera = camera_points(target_w2c)
    source_z = source_camera[:, 2]
    target_z = target_camera[:, 2]
    keep = (
        valid_h
        & np.all(np.isfinite(points_world), axis=1)
        & np.isfinite(source_z)
        & np.isfinite(target_z)
        & (source_z > float(min_depth))
        & (target_z > float(min_depth))
        & (source_z <= float(max_depth))
        & (target_z <= float(max_depth))
    )
    stats["cheirality_depth"] = float(np.count_nonzero(keep))

    source_center = -source_w2c[:3, :3].T @ source_w2c[:3, 3]
    target_center = -target_w2c[:3, :3].T @ target_w2c[:3, 3]
    source_ray = points_world - source_center[None, :]
    target_ray = points_world - target_center[None, :]
    source_norm = np.linalg.norm(source_ray, axis=1)
    target_norm = np.linalg.norm(target_ray, axis=1)
    ray_valid = (source_norm > 1e-10) & (target_norm > 1e-10)
    cosine = np.ones((count,), dtype=np.float64)
    cosine[ray_valid] = np.sum(
        source_ray[ray_valid] * target_ray[ray_valid], axis=1
    ) / (source_norm[ray_valid] * target_norm[ray_valid])
    parallax = np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0)))
    keep &= ray_valid & (parallax >= float(min_parallax_deg))
    stats["parallax"] = float(np.count_nonzero(keep))

    def project(camera: np.ndarray, viewpoint: Any) -> np.ndarray:
        safe_z = np.where(np.abs(camera[:, 2]) > 1e-10, camera[:, 2], 1.0)
        return np.stack(
            (
                float(viewpoint.fx) * camera[:, 0] / safe_z
                + float(viewpoint.cx),
                float(viewpoint.fy) * camera[:, 1] / safe_z
                + float(viewpoint.cy),
            ),
            axis=1,
        )

    source_reprojection = np.linalg.norm(
        project(source_camera, source_viewpoint) - source_pixels, axis=1
    )
    target_reprojection = np.linalg.norm(
        project(target_camera, target_viewpoint) - target_pixels, axis=1
    )
    keep &= (
        np.isfinite(source_reprojection)
        & np.isfinite(target_reprojection)
        & (source_reprojection <= float(max_reprojection_error))
        & (target_reprojection <= float(max_reprojection_error))
    )
    stats["reprojection"] = float(np.count_nonzero(keep))
    return (
        points_world.astype(np.float32),
        target_z.astype(np.float32),
        keep,
        stats,
    )


def deduplicate_voxels(
    points_world: np.ndarray, voxel_size: float
) -> np.ndarray:
    """Return a deterministic mask retaining the first point in each voxel."""

    points = np.asarray(points_world, dtype=np.float64).reshape(-1, 3)
    keep = np.zeros((points.shape[0],), dtype=bool)
    if points.shape[0] == 0:
        return keep
    if float(voxel_size) <= 0.0:
        keep[:] = True
        return keep
    voxels = np.floor(points / float(voxel_size)).astype(np.int64)
    _, first = np.unique(voxels, axis=0, return_index=True)
    keep[np.sort(first)] = True
    return keep


class FlowDensifier:
    """Generate bounded, geometry-checked Gaussian seeds from dense flow."""

    def __init__(self, params: MappingConfig):
        self.params = params
        self.rng = np.random.default_rng(int(params.seed))
        self.last_stats: Dict[str, float] = {}

    @staticmethod
    def _image_numpy(viewpoint: Any) -> np.ndarray:
        image = _tensor_numpy(viewpoint.original_image).astype(
            np.float32, copy=False
        )
        if image.ndim == 3 and image.shape[0] in (1, 3, 4):
            image = np.transpose(image, (1, 2, 0))
        return np.clip(image[..., :3], 0.0, 1.0)

    @classmethod
    def _gray_uint8(cls, viewpoint: Any) -> np.ndarray:
        cached = getattr(viewpoint, "gray_image_uint8", None)
        if cached is not None:
            gray = _tensor_numpy(cached)
            if gray.ndim == 2:
                return np.ascontiguousarray(gray.astype(np.uint8, copy=False))
        rgb = cls._image_numpy(viewpoint)
        return cv2.cvtColor(
            np.ascontiguousarray((rgb * 255.0).astype(np.uint8)),
            cv2.COLOR_RGB2GRAY,
        )

    @staticmethod
    def _mask(value: Any, shape: Tuple[int, int]) -> Optional[np.ndarray]:
        if value is None:
            return None
        mask = _tensor_numpy(value).astype(bool, copy=False)
        while mask.ndim > 2 and mask.shape[0] == 1:
            mask = mask[0]
        return mask if mask.shape == shape else None

    def _static_region_mask(
        self,
        source_viewpoint: Any,
        target_viewpoint: Any,
        source_depth: np.ndarray,
        target_depth: np.ndarray,
        source_pixels: np.ndarray,
        target_pixels: np.ndarray,
    ) -> np.ndarray:
        height, width = target_depth.shape
        source_u = np.rint(source_pixels[:, 0]).astype(np.int64)
        source_v = np.rint(source_pixels[:, 1]).astype(np.int64)
        target_u = np.rint(target_pixels[:, 0]).astype(np.int64)
        target_v = np.rint(target_pixels[:, 1]).astype(np.int64)
        keep = np.ones((source_pixels.shape[0],), dtype=bool)
        for viewpoint, u, v in (
            (source_viewpoint, source_u, source_v),
            (target_viewpoint, target_u, target_v),
        ):
            mask_config = getattr(viewpoint, "_dynamic_reconstruction_config", {})
            if mask_config.get("Training", {}).get("use_dynamic_reconstruction_mask", False):
                from main.dynamic.dynamic_masks import reconstruction_dynamic_mask
                mask_value = reconstruction_dynamic_mask(viewpoint, mask_config)
            else:
                mask_value = getattr(viewpoint, "dynamic_image_mask", None)
            dynamic = self._mask(
                mask_value, (height, width)
            )
            if dynamic is not None:
                keep &= ~dynamic[v, u]

        if self.params.sky_depth_mask:
            for depth, u, v in (
                (source_depth, source_u, source_v),
                (target_depth, target_u, target_v),
            ):
                if np.any(np.asarray(depth) > 0.0):
                    region = build_sky_like_depth_mask(
                        depth,
                        self.params.max_depth,
                        self.params.sky_depth_mask_margin,
                    )
                    keep &= region[v, u]
        return keep

    def _lidar_consistency_mask(
        self,
        source_depth: np.ndarray,
        target_depth: np.ndarray,
        source_pixels: np.ndarray,
        target_pixels: np.ndarray,
        triangulated_source_depth: np.ndarray,
        triangulated_target_depth: np.ndarray,
    ) -> np.ndarray:
        keep = np.ones((source_pixels.shape[0],), dtype=bool)
        if not self.params.flow_check_lidar_depth:
            return keep
        for depth_map, pixels, predicted in (
            (source_depth, source_pixels, triangulated_source_depth),
            (target_depth, target_pixels, triangulated_target_depth),
        ):
            u = np.rint(pixels[:, 0]).astype(np.int64)
            v = np.rint(pixels[:, 1]).astype(np.int64)
            measured = depth_map[v, u]
            has_measurement = np.isfinite(measured) & (measured > 0.0)
            tolerance = float(self.params.flow_lidar_depth_abs_tolerance) + (
                float(self.params.flow_lidar_depth_rel_tolerance) * measured
            )
            agrees = np.abs(predicted - measured) <= tolerance
            keep &= ~has_measurement | agrees
        return keep

    def densify(
        self,
        source_viewpoint: Any,
        target_viewpoint: Any,
        source_depth: np.ndarray,
        target_depth: np.ndarray,
        target_alpha: Optional[np.ndarray],
    ) -> FlowDensificationResult:
        stats: Dict[str, float] = {
            "pixels": 0.0,
            "candidates": 0.0,
            "fb_consistent": 0.0,
            "static": 0.0,
            "lidar_consistent": 0.0,
            "voxel_unique": 0.0,
            "selected": 0.0,
        }
        if (
            not self.params.use_flow_densification
            or self.params.flow_num_samples <= 0
            or self.params.flow_max_insert_points <= 0
            or getattr(source_viewpoint, "original_image", None) is None
            or getattr(target_viewpoint, "original_image", None) is None
        ):
            self.last_stats = stats
            return _empty_result(stats)

        source_gray = self._gray_uint8(source_viewpoint)
        target_gray = self._gray_uint8(target_viewpoint)
        if source_gray.shape != target_gray.shape:
            self.last_stats = stats
            return _empty_result(stats)
        height, width = source_gray.shape
        if height < 2 or width < 2:
            self.last_stats = stats
            return _empty_result(stats)
        source_depth = np.asarray(source_depth, dtype=np.float32)
        target_depth = np.asarray(target_depth, dtype=np.float32)
        if source_depth.shape != (height, width) or target_depth.shape != (
            height,
            width,
        ):
            self.last_stats = stats
            return _empty_result(stats)

        dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
        dis.setUseSpatialPropagation(True)
        forward = dis.calc(source_gray, target_gray, None)
        backward = dis.calc(target_gray, source_gray, None)

        grid_u, grid_v = np.meshgrid(
            np.arange(width, dtype=np.float32),
            np.arange(height, dtype=np.float32),
        )
        target_u = grid_u + forward[..., 0]
        target_v = grid_v + forward[..., 1]
        candidate_mask = (
            np.isfinite(target_u)
            & np.isfinite(target_v)
            & (target_u >= 0.0)
            & (target_v >= 0.0)
            & (target_u <= float(width - 1))
            & (target_v <= float(height - 1))
        )
        if self.params.flow_only_fill_low_alpha:
            if target_alpha is None or target_alpha.shape != (height, width):
                self.last_stats = stats
                return _empty_result(stats)
            alpha_at_target = cv2.remap(
                target_alpha.astype(np.float32, copy=False),
                target_u,
                target_v,
                interpolation=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=1.0,
            )
            candidate_mask &= alpha_at_target < float(
                self.params.flow_alpha_threshold
            )

        candidate_flat = np.flatnonzero(candidate_mask.reshape(-1))
        stats["pixels"] = float(candidate_flat.size)
        if candidate_flat.size == 0:
            self.last_stats = stats
            return _empty_result(stats)
        sample_count = min(
            int(candidate_flat.size), int(self.params.flow_num_samples)
        )
        if candidate_flat.size > sample_count:
            candidate_flat = self.rng.choice(
                candidate_flat, size=sample_count, replace=False
            )
        source_v, source_u = np.unravel_index(
            candidate_flat, (height, width)
        )
        source_pixels = np.stack((source_u, source_v), axis=1).astype(np.float32)
        target_pixels = np.stack(
            (target_u[source_v, source_u], target_v[source_v, source_u]), axis=1
        ).astype(np.float32)
        stats["candidates"] = float(source_pixels.shape[0])

        backward_at_target = np.stack(
            (
                cv2.remap(
                    backward[..., 0],
                    target_pixels[:, 0].reshape(-1, 1),
                    target_pixels[:, 1].reshape(-1, 1),
                    interpolation=cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_CONSTANT,
                    borderValue=np.nan,
                ).reshape(-1),
                cv2.remap(
                    backward[..., 1],
                    target_pixels[:, 0].reshape(-1, 1),
                    target_pixels[:, 1].reshape(-1, 1),
                    interpolation=cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_CONSTANT,
                    borderValue=np.nan,
                ).reshape(-1),
            ),
            axis=1,
        )
        forward_selected = target_pixels - source_pixels
        fb_error = np.linalg.norm(forward_selected + backward_at_target, axis=1)
        keep = np.isfinite(fb_error)
        if self.params.flow_fb_consistency_threshold > 0.0:
            keep &= fb_error <= float(
                self.params.flow_fb_consistency_threshold
            )
        source_pixels = source_pixels[keep]
        target_pixels = target_pixels[keep]
        stats["fb_consistent"] = float(source_pixels.shape[0])
        if source_pixels.shape[0] == 0:
            self.last_stats = stats
            return _empty_result(stats)

        keep = self._static_region_mask(
            source_viewpoint,
            target_viewpoint,
            source_depth,
            target_depth,
            source_pixels,
            target_pixels,
        )
        source_pixels = source_pixels[keep]
        target_pixels = target_pixels[keep]
        stats["static"] = float(source_pixels.shape[0])
        if source_pixels.shape[0] == 0:
            self.last_stats = stats
            return _empty_result(stats)

        points_world, triangulated_target_depth, keep, geometry_stats = (
            triangulate_and_filter_correspondences(
                source_pixels,
                target_pixels,
                source_viewpoint,
                target_viewpoint,
                self.params.min_depth,
                self.params.max_depth,
                self.params.flow_min_parallax_deg,
                self.params.flow_max_reprojection_error,
            )
        )
        stats.update(geometry_stats)
        source_pixels = source_pixels[keep]
        target_pixels = target_pixels[keep]
        points_world = points_world[keep]
        triangulated_target_depth = triangulated_target_depth[keep]
        if points_world.shape[0] == 0:
            self.last_stats = stats
            return _empty_result(stats)

        _, source_w2c, _ = camera_matrices(source_viewpoint)
        source_camera = (
            points_world @ source_w2c[:3, :3].T + source_w2c[:3, 3]
        )
        keep = self._lidar_consistency_mask(
            source_depth,
            target_depth,
            source_pixels,
            target_pixels,
            source_camera[:, 2],
            triangulated_target_depth,
        )
        source_pixels = source_pixels[keep]
        target_pixels = target_pixels[keep]
        points_world = points_world[keep]
        triangulated_target_depth = triangulated_target_depth[keep]
        stats["lidar_consistent"] = float(points_world.shape[0])

        keep = deduplicate_voxels(points_world, self.params.flow_voxel_size)
        target_pixels = target_pixels[keep]
        points_world = points_world[keep]
        triangulated_target_depth = triangulated_target_depth[keep]
        stats["voxel_unique"] = float(points_world.shape[0])

        max_points = int(self.params.flow_max_insert_points)
        if points_world.shape[0] > max_points:
            selected = self.rng.choice(
                points_world.shape[0], size=max_points, replace=False
            )
            points_world = points_world[selected]
            target_pixels = target_pixels[selected]
            triangulated_target_depth = triangulated_target_depth[selected]
        stats["selected"] = float(points_world.shape[0])
        self.last_stats = stats
        return FlowDensificationResult(
            points_world=points_world.astype(np.float32, copy=False),
            target_pixels=target_pixels.astype(np.float32, copy=False),
            target_depth=triangulated_target_depth.astype(np.float32, copy=False),
            stats=stats,
        )
