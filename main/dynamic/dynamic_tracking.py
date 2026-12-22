"""Static scan registration used before a frontend camera pose is available.

The returned transform maps previous LiDAR coordinates into current LiDAR
coordinates. Neither navigation/ground-truth poses nor object points are used.
"""

import numpy as np

try:
    from scipy.spatial import cKDTree
except ImportError:
    cKDTree = None


def ego_options(dataset_cfg):
    defaults = dict(enabled=True, voxel_size=0.4, max_points=6000, min_points=100,
                    min_range=2.0, max_range=80.0, max_correspondence=1.2,
                    min_fitness=0.35, max_rmse=0.45, max_translation=5.0,
                    max_rotation_deg=20.0, iterations=30, coarse_translation_retry=False, query_workers=1, bound_queries=False)
    return {name: dataset_cfg.get("dynamic_track_ego_" + name, default)
            for name, default in defaults.items()}


def static_scan_points(raw_points, dynamic_mask, options):
    """Fail closed when labels are unavailable; bound deterministic CPU work."""
    if raw_points is None:
        return None, "missing_lidar"
    if dynamic_mask is None:
        return None, "missing_dynamic_labels"
    points = np.asarray(raw_points)
    dynamic_mask = np.asarray(dynamic_mask, dtype=bool).reshape(-1)
    if points.ndim != 2 or points.shape[1] < 3 or len(dynamic_mask) != len(points):
        return None, "invalid_lidar_or_labels"
    xyz = np.asarray(points[:, :3], dtype=np.float64)
    ranges = np.linalg.norm(xyz, axis=1)
    valid = (~dynamic_mask & np.isfinite(xyz).all(axis=1)
             & (ranges >= float(options["min_range"]))
             & (ranges <= float(options["max_range"])))
    xyz = xyz[valid]
    voxel_size = float(options["voxel_size"])
    if len(xyz) and voxel_size > 0.0:
        _, indices = np.unique(np.floor(xyz / voxel_size), axis=0, return_index=True)
        xyz = xyz[np.sort(indices)]
    maximum = max(3, int(options["max_points"]))
    if len(xyz) > maximum:
        xyz = xyz[np.linspace(0, len(xyz) - 1, maximum, dtype=np.int64)]
    if len(xyz) < max(3, int(options["min_points"])):
        return None, "insufficient_static_points"
    return xyz.copy(), "ok"


def transform_points(points, transform):
    return np.asarray(points) @ transform[:3, :3].T + transform[:3, 3]


def _rigid_fit(source, target):
    source_center, target_center = source.mean(axis=0), target.mean(axis=0)
    u, singular, vt = np.linalg.svd((source - source_center).T @ (target - target_center))
    # A line does not constrain all three rotation axes.
    if singular[1] <= max(1e-10, singular[0] * 1e-8):
        return None
    rotation = vt.T @ u.T
    if np.linalg.det(rotation) < 0.0:
        vt[-1] *= -1.0
        rotation = vt.T @ u.T
    transform = np.eye(4)
    transform[:3, :3] = rotation
    transform[:3, 3] = target_center - rotation @ source_center
    return transform


def _register_static_scans(previous, current, options, initial=None, frame_gap=1):
    """Bounded, trimmed point-to-point ICP with symmetric acceptance gates."""
    diagnostics = dict(accepted=False, reason="missing_static_scan", fitness=0.0,
                       rmse=None, inliers=0, source_count=0, target_count=0)
    if previous is None or current is None:
        return None, diagnostics
    previous = np.asarray(previous, dtype=np.float64)
    current = np.asarray(current, dtype=np.float64)
    diagnostics.update(source_count=len(previous), target_count=len(current))
    minimum = max(3, int(options["min_points"]))
    if min(len(previous), len(current)) < minimum:
        diagnostics["reason"] = "insufficient_static_points"
        return None, diagnostics
    if cKDTree is None:
        diagnostics["reason"] = "scipy_kdtree_unavailable"
        return None, diagnostics
    transform = np.eye(4) if initial is None else np.asarray(initial, dtype=np.float64).copy()
    tree = cKDTree(current)
    distance_gate = max(1e-3, float(options["max_correspondence"]))
    iterations = max(2, int(options["iterations"]))
    workers = max(1, min(8, int(options.get("query_workers", 1))))
    query_args = {"workers": workers} if workers > 1 else {}
    bound = bool(options.get("bound_queries", False))

    def nearest(index, points, gate):
        if bound:
            # An infinite distance is observed only outside our closed gate.
            # nextafter preserves hits exactly on that boundary.
            return index.query(points, distance_upper_bound=np.nextafter(gate, np.inf), **query_args)
        return index.query(points, **query_args)

    try:
        for iteration in range(iterations):
            moved = transform_points(previous, transform)
            # A broad first stage lets a moderate ego translation converge.
            gate = distance_gate * (3.0 if iteration < iterations // 2 else 1.0)
            distances, indices = nearest(tree, moved, gate)
            valid = distances <= gate
            if np.count_nonzero(valid) < minimum:
                diagnostics["reason"] = "insufficient_correspondences"
                return None, diagnostics
            # Remove the worst fifth of correspondences once there is enough support.
            cutoff = np.quantile(distances[valid], 0.8)
            trimmed = valid & (distances <= cutoff)
            if np.count_nonzero(trimmed) >= minimum:
                valid = trimmed
            delta = _rigid_fit(moved[valid], current[indices[valid]])
            if delta is None:
                diagnostics["reason"] = "degenerate_static_geometry"
                return None, diagnostics
            transform = delta @ transform
            if (iteration >= iterations // 2
                    and np.linalg.norm(delta[:3, 3]) < 1e-5
                    and np.linalg.norm(delta[:3, :3] - np.eye(3)) < 1e-5):
                break

        moved = transform_points(previous, transform)
        forward, _ = nearest(tree, moved, distance_gate)
        reverse, _ = nearest(cKDTree(moved), current, distance_gate)
        forward_valid, reverse_valid = forward <= distance_gate, reverse <= distance_gate
        inliers = min(int(forward_valid.sum()), int(reverse_valid.sum()))
        fitness = min(float(forward_valid.mean()), float(reverse_valid.mean()))
        rmse = (max(float(np.sqrt(np.mean(forward[forward_valid] ** 2))),
                    float(np.sqrt(np.mean(reverse[reverse_valid] ** 2))))
                if inliers else float("inf"))
        rotation_deg = float(np.rad2deg(np.arccos(np.clip(
            (np.trace(transform[:3, :3]) - 1.0) * 0.5, -1.0, 1.0))))
        translation = float(np.linalg.norm(transform[:3, 3]))
        diagnostics.update(fitness=fitness, rmse=rmse, inliers=inliers,
                           translation=translation, rotation_deg=rotation_deg)
        if not np.isfinite(transform).all() or not np.isfinite(rmse):
            reason = "nonfinite_registration"
        elif inliers < minimum:
            reason = "insufficient_inliers"
        elif fitness < float(options["min_fitness"]):
            reason = "low_fitness"
        elif rmse > float(options["max_rmse"]):
            reason = "high_rmse"
        elif translation > float(options["max_translation"]) * max(1, frame_gap):
            reason = "excessive_translation"
        elif rotation_deg > float(options["max_rotation_deg"]) * max(1, frame_gap):
            reason = "excessive_rotation"
        else:
            diagnostics.update(accepted=True, reason="accepted")
            return transform, diagnostics
        diagnostics["reason"] = reason
    except (ValueError, np.linalg.LinAlgError) as error:
        diagnostics.update(reason="registration_error", error=str(error))
    return None, diagnostics


def _coarse_static_translation(previous, current, options, frame_gap):
    """Estimate a translation seed from elevated static structure in both measured scans."""
    import cv2

    radius = float(options["max_range"])
    if not np.isfinite(radius) or radius <= 0:
        return None
    cell_size = max(0.25, radius / 320.0)
    half_width = int(np.ceil(radius / cell_size))
    shape = (2 * half_width + 1, 2 * half_width + 1)

    def birdseye(points):
        points = np.asarray(points)
        # KITTI Velodyne coordinates. Exclude flat road, whose density pattern
        # follows the scanner even when the vehicle moves several metres.
        structural = points[(points[:, 2] > -0.85) & (np.abs(points[:, :2]).max(axis=1) < radius)]
        if len(structural) < int(options["min_points"]):
            return None
        xy = np.floor(structural[:, :2] / cell_size).astype(np.int32) + half_width
        occupancy = np.zeros(shape, dtype=np.float32)
        np.add.at(occupancy, (xy[:, 1], xy[:, 0]), 1.0)
        return np.log1p(occupancy)

    left, right = birdseye(previous), birdseye(current)
    if left is None or right is None:
        return None
    shift, strength = cv2.phaseCorrelate(left, right)
    displacement = np.asarray(shift) * cell_size
    if (not np.isfinite(strength) or strength < 0.25 or not np.isfinite(displacement).all()
            or np.linalg.norm(displacement) > float(options["max_translation"]) * max(1, frame_gap)):
        return None
    seed = np.eye(4)
    seed[:2, 3] = displacement
    return seed


def register_static_scans(previous, current, options, initial=None, frame_gap=1):
    """Retry a rejected ICP from an independently measured static bird's-eye displacement."""
    transform, original = _register_static_scans(previous, current, options, initial, frame_gap)
    if (transform is not None or not options.get("coarse_translation_retry", False)
            or original["reason"] not in {"high_rmse", "low_fitness", "insufficient_correspondences"}):
        return transform, original
    seed = _coarse_static_translation(previous, current, options, frame_gap)
    if seed is None:
        return None, original
    transform, refined = _register_static_scans(previous, current, options, seed, frame_gap)
    refined.update(initial_registration_reason=original["reason"], initial_rmse=original["rmse"],
                   coarse_static_translation_m=seed[:2, 3].tolist())
    return transform, refined
