"""Bounded raw-LiDAR history used only to validate Gaussian pose corrections.

Both scores use one frozen history, source sample and correspondence policy.
Missing correspondences receive a penalty over the original source count.
Scans retain their input reference time (no candidate-dependent deskew).
"""

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.spatial import cKDTree


def camera_w2c(camera):
    """Copy the committed camera R/T without an inverse/inverse round trip.

    All validation callers use these exact values so one unchanged camera has
    one cache key. Do not round poses: even small real updates need a new score.
    This does not include pending optimizer deltas or modify the camera.
    """
    pose = np.eye(4, dtype=np.float64)
    pose[:3, :3] = camera.R.detach().cpu().numpy()
    pose[:3, 3] = camera.T.detach().cpu().numpy()
    return pose


@dataclass
class ValidationSnapshot:
    source: np.ndarray
    sectors: np.ndarray
    target: np.ndarray
    tree: Any
    camera_from_lidar: np.ndarray
    before: dict
    history_ids: tuple
    scores: dict = field(default_factory=dict)
    score_computations: int = 0
    score_cache_hits: int = 0


class TrackingLidarValidator:
    def __init__(self, training):
        self.config = training
        self.scans = {}

    @property
    def enabled(self):
        return bool(self.config.get("use_gaussian_tracking_lidar_validation", False))

    @property
    def diagnostics_enabled(self):
        # Collect bounded history without enabling the production rollback gate.
        return bool(self.config.get("tracking_convergence_enabled", False)
                    and self.config.get("tracking_convergence_lidar_validation", False))

    @property
    def checkpoint_guard_enabled(self):
        return bool(self.config.get("tracking_checkpoint_guard_enabled", False))

    def option(self, name, default):
        return self.config.get("gaussian_tracking_lidar_validation_" + name, default)

    def clear(self):
        self.scans.clear()

    @staticmethod
    def _sample(points, voxel_size, limit):
        if len(points) and voxel_size > 0:
            voxels = np.floor(points / voxel_size).astype(np.int64)
            # Lexicographic sorting is stable, so equal voxels retain their
            # original first point. Restore source order before the sample cap.
            order = np.lexsort((voxels[:, 2], voxels[:, 1], voxels[:, 0]))
            sorted_voxels = voxels[order]
            first = np.ones(len(order), dtype=bool)
            first[1:] = np.any(sorted_voxels[1:] != sorted_voxels[:-1], axis=1)
            points = points[np.sort(order[first])]
        if len(points) > limit:
            points = points[np.linspace(0, len(points) - 1, limit, dtype=np.int64)]
        return np.asarray(points, dtype=np.float64).copy()

    def scan_points(self, camera, limit):
        raw = getattr(camera, "lidar", None)
        if raw is None:
            return np.empty((0, 3))
        raw = np.asarray(raw)
        if raw.ndim != 2 or raw.shape[1] < 3:
            return np.empty((0, 3))
        points = np.asarray(raw[:, :3], dtype=np.float64)
        keep = np.isfinite(points).all(axis=1)
        # Apply available point labels and object boxes independently of the
        # LIO ground-removal settings. Ground provides useful pose support.
        for name in ("dynamic_lidar_mask", "dynamic_lidar_box_mask"):
            mask = getattr(camera, name, None)
            if mask is not None:
                if hasattr(mask, "detach"):
                    mask = mask.detach().cpu().numpy()
                mask = np.asarray(mask, dtype=bool).reshape(-1)
                if len(mask) != len(points):
                    return np.empty((0, 3))
                keep &= ~mask
        distance = np.linalg.norm(points, axis=1)
        keep &= distance >= float(self.option("min_range", 1.5))
        keep &= distance <= float(self.option("max_range", 50.0))
        return self._sample(
            points[keep], float(self.option("voxel_size", 0.3)), max(1, int(limit))
        )

    def add_keyframe(self, camera):
        if not (self.enabled or self.diagnostics_enabled or self.checkpoint_guard_enabled):
            return
        points = self.scan_points(camera, self.option("max_points_per_keyframe", 6000))
        if len(points) < int(self.option("min_correspondences", 100)):
            return
        self.scans[int(camera.uid)] = points
        limit = max(1, int(self.option("max_keyframes", 5)))
        for uid in sorted(self.scans)[:-limit]:
            self.scans.pop(uid)

    @staticmethod
    def _valid_transform(value):
        if value is None:
            return False
        value = np.asarray(value)
        if value.shape != (4, 4) or not np.isfinite(value).all():
            return False
        rotation = value[:3, :3]
        return (
            np.allclose(value[3], [0, 0, 0, 1], atol=1e-5)
            and np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-4)
            and abs(np.linalg.det(rotation) - 1.0) < 1e-4
        )

    def prepare(self, camera, initial_w2c, camera_from_lidar, history_poses, diagnostic=False,
                checkpoint_guard=False):
        """Freeze raw history before tracking; never use this/future frames."""
        if not (self.enabled or (diagnostic and self.diagnostics_enabled)
                or (checkpoint_guard and self.checkpoint_guard_enabled)):
            return None, "disabled"
        if not self._valid_transform(initial_w2c) or not self._valid_transform(camera_from_lidar):
            return None, "invalid_pose_or_extrinsic"
        source = self.scan_points(camera, self.option("max_source_points", 1500))
        if len(source) < int(self.option("min_correspondences", 100)):
            return None, "insufficient_source"
        camera_from_lidar = np.asarray(camera_from_lidar, dtype=np.float64).copy()
        center = (np.linalg.inv(initial_w2c) @ camera_from_lidar)[:3, 3]
        chunks, ids = [], []
        for uid, points in sorted(self.scans.items()):
            if uid >= int(camera.uid) or uid not in history_poses:
                continue
            world_from_camera = history_poses[uid]
            if not self._valid_transform(world_from_camera):
                continue
            world_from_lidar = world_from_camera @ camera_from_lidar
            world = points @ world_from_lidar[:3, :3].T + world_from_lidar[:3, 3]
            world = world[np.linalg.norm(world - center, axis=1) <= float(self.option("max_range", 50.0))]
            if len(world):
                chunks.append(world)
                ids.append(uid)
        if not chunks:
            return None, "no_history"
        target = self._sample(
            np.concatenate(chunks), float(self.option("voxel_size", 0.3)),
            max(1, int(self.option("max_target_points", 30000))),
        )
        if len(target) < max(3, int(self.option("plane_knn", 8))):
            return None, "insufficient_history"
        azimuth = np.arctan2(source[:, 1], source[:, 0])
        sectors = np.clip(((azimuth + np.pi) / (2 * np.pi) * 12).astype(int), 0, 11)
        snapshot = ValidationSnapshot(
            source, sectors, target, cKDTree(target), camera_from_lidar, {}, tuple(ids)
        )
        snapshot.before = self.score(snapshot, initial_w2c)
        # Return the snapshot even when baseline support is insufficient so
        # diagnostics can distinguish lack of evidence from a worsening fit.
        return snapshot, "ready"

    def score(self, snapshot, w2c):
        if not self._valid_transform(w2c):
            return None
        # Cache only within this frozen frame snapshot, keyed by the exact pose.
        # Different history, extrinsics or source samples create a new snapshot.
        key = np.asarray(w2c, dtype=np.float64).tobytes()
        if key in snapshot.scores:
            snapshot.score_cache_hits += 1
            return dict(snapshot.scores[key])
        snapshot.score_computations += 1
        world_from_lidar = np.linalg.inv(w2c) @ snapshot.camera_from_lidar
        world = snapshot.source @ world_from_lidar[:3, :3].T + world_from_lidar[:3, 3]
        knn = max(3, int(self.option("plane_knn", 8)))
        distances, indices = snapshot.tree.query(world, k=knn)
        neighbors = snapshot.target[indices]
        centers = neighbors.mean(axis=1)
        centered = neighbors - centers[:, None, :]
        covariance = np.einsum("nki,nkj->nij", centered, centered) / (knn - 1)
        values, vectors = np.linalg.eigh(covariance)
        normals = vectors[:, :, 0]
        correspondence_distance = float(self.option("max_correspondence_distance", 1.0))
        plane_error = np.abs(np.einsum("nki,ni->nk", centered, normals)).max(axis=1)
        valid = (
            (distances[:, 0] <= correspondence_distance)
            & (distances[:, -1] <= float(self.option("plane_radius", 1.5)))
            & (values[:, 1] > 1e-8)
            & (values[:, 1] >= 0.05 * values[:, 2])  # reject line-like neighborhoods
            & (values[:, 0] <= 0.08 * values[:, 1])
            & (plane_error <= float(self.option("plane_max_error", 0.15)))
        )
        residual = np.abs(np.einsum("ni,ni->n", world - centers, normals))
        valid &= residual <= correspondence_distance
        # Never reward disappearance: the denominator is the frozen source
        # count and unmatched points have the maximum residual penalty.
        penalized = np.where(valid, residual, correspondence_distance)
        delta = max(1e-6, float(self.option("huber_delta", 0.2)))
        robust = np.where(penalized <= delta, 0.5 * penalized**2 / delta, penalized - 0.5 * delta)
        sector_counts = np.bincount(snapshot.sectors[valid], minlength=12)
        matched_residual = residual[valid]
        result = {
            "points": int(len(world)), "inliers": int(valid.sum()),
            "ratio": float(valid.mean()), "score": float(robust.mean()),
            # Quantiles describe actual matched geometry; the score above and
            # ratio gate separately penalize disappearing points. Including
            # unmatched penalties here would saturate p90 on sparse scans.
            "median": float(np.median(matched_residual)) if len(matched_residual) else correspondence_distance,
            "p90": float(np.quantile(matched_residual, 0.9)) if len(matched_residual) else correspondence_distance,
            "sectors": int((sector_counts >= 5).sum()),
        }
        if len(snapshot.scores) >= 32:
            snapshot.scores.pop(next(iter(snapshot.scores)))
        snapshot.scores[key] = dict(result)
        return result

    def _supported(self, stats):
        return (
            stats is not None
            and stats["inliers"] >= int(self.option("min_correspondences", 100))
            and stats["ratio"] >= float(self.option("min_inlier_ratio", 0.2))
            and stats["sectors"] >= int(self.option("min_sectors", 3))
        )

    def check(self, snapshot, candidate_w2c, unavailable_reason="no_history"):
        if snapshot is None:
            return {"accepted": False, "reason": unavailable_reason, "before": None, "after": None}
        before, after = snapshot.before, self.score(snapshot, candidate_w2c)
        reason = "passed"
        if after is None:
            reason = "invalid_candidate_pose"
        elif not self._supported(before):
            reason = "insufficient_baseline_support"
        elif not self._supported(after):
            reason = "insufficient_candidate_support"
        elif after["ratio"] < before["ratio"] - float(self.option("max_inlier_ratio_drop", 0.05)):
            reason = "correspondence_loss"
        elif after["sectors"] < np.ceil(before["sectors"] * 0.75):
            reason = "spatial_support_loss"
        else:
            relative = float(self.option("max_relative_increase", 0.1))
            for metric, default in (("score", 0.01), ("median", 0.02), ("p90", 0.05)):
                tolerance = float(self.option("max_" + metric + "_increase", default))
                if after[metric] > before[metric] * (1.0 + relative) + tolerance:
                    reason = metric + "_worsened"
                    break
        return {"accepted": reason == "passed", "reason": reason, "before": before, "after": after}
