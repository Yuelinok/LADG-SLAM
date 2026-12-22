"""Pose comparisons and bounded local planes used by frontend tracking."""

import numpy as np
from scipy.spatial import cKDTree


def rotation_difference_deg(first, second):
    """SO(3) distance for rotations expressed in the same source/target frames.

    Accept either rotation matrices or homogeneous transforms. Unlike a
    difference of rotation magnitudes, this retains the rotation axis and sign.
    atan2 also avoids acos sensitivity near zero rotation.
    """
    first = np.asarray(first, dtype=np.float64)[:3, :3]
    second = np.asarray(second, dtype=np.float64)[:3, :3]
    relative = first @ second.T
    cosine = np.clip((np.trace(relative) - 1.0) * 0.5, -1.0, 1.0)
    skew = np.array([
        relative[2, 1] - relative[1, 2],
        relative[0, 2] - relative[2, 0],
        relative[1, 0] - relative[0, 1],
    ])
    sine = 0.5 * np.linalg.norm(skew)
    return float(np.rad2deg(np.arctan2(sine, cosine)))


def median_neighbor_spacing(points, samples):
    """Median second-neighbor spacing, excluding duplicate/isolated samples."""
    points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    samples = np.asarray(samples, dtype=np.float64).reshape(-1, 3)
    points = points[np.isfinite(points).all(axis=1)]
    samples = samples[np.isfinite(samples).all(axis=1)]
    if len(points) < 2 or not len(samples):
        return None
    distances, _ = cKDTree(points).query(samples, k=2)
    spacing = distances[:, 1]
    valid = np.isfinite(spacing) & (spacing**2 > 1e-12)
    return float(np.median(spacing[valid])) if valid.any() else None


class LocalPlaneSearch:
    """Build one target tree, then batch KNN/PCA for each ESKF iteration.

    Correspondences require a two-dimensional neighborhood, a bounded radius,
    and a plane explaining every neighbor. All returned arrays use source order
    and float64, so the caller can retain its existing signed residual/Jacobian.
    """

    def __init__(self, target_points):
        target = np.asarray(target_points, dtype=np.float64).reshape(-1, 3)
        self.points = target[np.isfinite(target).all(axis=1)]
        self.tree = cKDTree(self.points) if len(self.points) else None
        self.track_stage_ids = False

    def query(self, source_world, *, knn, max_distance, plane_radius,
              max_eigen_ratio, min_second_eigen_ratio, max_plane_error,
              max_residual):
        source = np.asarray(source_world, dtype=np.float64).reshape(-1, 3)
        knn = max(3, int(knn))
        # Cumulative survivors, reset even on empty/invalid input. Fitness keeps
        # its original denominator (all sampled source points), not just planes.
        counts = self.last_counts = dict(
            source=len(source), finite_source=0, nearest=0, radius=0,
            finite_geometry=0, nondegenerate=0, non_line=0, planar=0,
            plane_fit=0, residual=0,
        )
        empty = (np.empty(0, dtype=np.int64), np.empty((0, 3)), np.empty(0))
        stage_ids = None
        if self.track_stage_ids:
            stage_ids = self.last_stage_ids = {key: empty[0] for key in counts
                                              if key not in ("source", "finite_source")}
        source_ids = np.flatnonzero(np.isfinite(source).all(axis=1))
        counts["finite_source"] = int(len(source_ids))
        if self.tree is None or len(self.points) < knn:
            return empty
        if not len(source_ids):
            return empty
        distances, neighbor_ids = self.tree.query(source[source_ids], k=knn)
        nearby = distances[:, 0] <= max_distance
        counts["nearest"] = int(np.count_nonzero(nearby))
        if stage_ids is not None:
            stage_ids["nearest"] = source_ids[nearby]
        nearby &= distances[:, -1] <= plane_radius
        counts["radius"] = int(np.count_nonzero(nearby))
        source_ids = source_ids[nearby]
        if stage_ids is not None:
            stage_ids["radius"] = source_ids
        if not len(source_ids):
            return empty
        neighbors = self.points[neighbor_ids[nearby]]
        centers = neighbors.mean(axis=1)
        centered = neighbors - centers[:, None, :]
        covariance = np.einsum("nki,nkj->nij", centered, centered) / (knn - 1)
        values, vectors = np.linalg.eigh(covariance)
        normals = vectors[:, :, 0]
        plane_error = np.abs(np.einsum("nki,ni->nk", centered, normals)).max(axis=1)
        residuals = np.einsum("ni,ni->n", source[source_ids] - centers, normals)
        valid = np.isfinite(values).all(axis=1) & np.isfinite(residuals)
        counts["finite_geometry"] = int(np.count_nonzero(valid))
        if stage_ids is not None:
            stage_ids["finite_geometry"] = source_ids[valid]
        for name, passed in (
            ("nondegenerate", values[:, 1] > 1e-8),
            ("non_line", values[:, 1] >= min_second_eigen_ratio * values[:, 2]),
            ("planar", values[:, 0] <= max_eigen_ratio * values[:, 1]),
            ("plane_fit", plane_error <= max_plane_error),
            ("residual", np.abs(residuals) <= max_residual),
        ):
            valid &= passed
            counts[name] = int(np.count_nonzero(valid))
            if stage_ids is not None:
                stage_ids[name] = source_ids[valid]
        return source_ids[valid], normals[valid], residuals[valid]
