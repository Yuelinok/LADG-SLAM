"""Conservative, CPU-side LiDAR surface initialization for Gaussian splats.

Each accepted Gaussian uses local axes [major tangent, minor tangent, normal].
The returned rotation is in world coordinates and uses the renderer's wxyz
quaternion convention.  Unreliable patches retain the caller's exact legacy
isotropic scale and identity rotation, including when a scale clamp would
otherwise change them.  Thus the geometry switch only changes reliable patches.
"""

from time import perf_counter
from typing import Any, Dict, Tuple

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation


def _estimate_surface_geometry(
    points_camera: np.ndarray,
    support_points_camera: np.ndarray,
    camera_to_world_rotation: np.ndarray,
    focal: float,
    base_scales: np.ndarray,
    params: Any,
    diagnostics=None,
    tree=None,
    center_plane_gate=False,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any], np.ndarray, np.ndarray, Any]:
    """Estimate surface-aligned scales/rotations using bounded local PCA.

    Radius-limited k-nearest-neighbor queries and PCA are processed in chunks;
    no candidate-by-support distance matrix is constructed.  The tangent scale
    comes from half the estimated spacing at the local sample density, adjusted
    by the fourth root of the tangent covariance ratio.  Using covariance radii
    directly would make the splat grow with the number of queried neighbors.

    Depth discontinuities, poorly sampled patches, nonplanar neighborhoods and
    nearly collinear scanlines fall back to legacy initialization.  The depth
    gate is deliberately conservative and can also reject grazing surfaces.
    """
    started = perf_counter()
    points = np.asarray(points_camera, dtype=np.float64)
    support = np.asarray(support_points_camera, dtype=np.float64)
    rotation = np.asarray(camera_to_world_rotation, dtype=np.float64)
    base = np.asarray(base_scales)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("points_camera must have shape (N, 3)")
    if support.ndim != 2 or support.shape[1] != 3:
        raise ValueError("support_points_camera must have shape (M, 3)")
    if base.shape != (len(points),):
        raise ValueError("base_scales must have shape (N,)")
    if not np.all(np.isfinite(base) & (base > 0)):
        raise ValueError("base_scales must be finite and positive")
    if not np.isfinite(focal) or focal <= 0:
        raise ValueError("focal must be finite and positive")
    if (
        rotation.shape != (3, 3)
        or not np.all(np.isfinite(rotation))
        or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-4)
        or not np.isclose(np.linalg.det(rotation), 1.0, atol=1e-4)
    ):
        raise ValueError("camera_to_world_rotation must be a proper rotation")

    def option(name, default):
        if isinstance(params, dict):
            return params.get(name, default)
        return getattr(params, name, default)

    neighbors = max(3, int(option("geometry_init_neighbors", 12)))
    minimum_neighbors = max(3, int(option("geometry_init_min_neighbors", 6)))
    radius = float(option("geometry_init_radius", 1.0))
    planarity = float(option("geometry_init_planarity_ratio", 0.1))
    linearity = float(option("geometry_init_linearity_ratio", 0.1))
    depth_abs = float(option("geometry_init_depth_abs_tolerance", 0.3))
    depth_rel = float(option("geometry_init_depth_rel_tolerance", 0.03))
    normal_ratio = float(option("geometry_init_normal_scale_ratio", 0.2))
    minimum_scale = float(option("geometry_init_min_scale", 0.001))
    maximum_scale = float(option("geometry_init_max_scale", 0.3))
    maximum_projected = float(option("geometry_init_max_projected_sigma", 8.0))
    maximum_ratio = float(option("geometry_init_max_axis_ratio", 10.0))
    chunk_size = max(1, int(option("geometry_init_chunk_size", 4096)))
    values = (radius, planarity, linearity, depth_abs, depth_rel, normal_ratio,
              minimum_scale, maximum_scale, maximum_projected, maximum_ratio)
    if (
        not np.all(np.isfinite(values))
        or radius <= 0 or not 0 <= planarity <= 1 or not 0 <= linearity <= 1
        or depth_abs < 0 or depth_rel < 0 or not 0 < normal_ratio <= 1
        or minimum_scale <= 0 or maximum_scale < minimum_scale
        or maximum_projected <= 0 or maximum_ratio < 1
    ):
        raise ValueError("invalid geometry initialization bounds")

    # Preserve legacy precision and values exactly for rejected neighborhoods.
    dtype = base.dtype if np.issubdtype(base.dtype, np.floating) else np.float64
    scales = np.repeat(base.astype(dtype, copy=False)[:, None], 3, axis=1)
    quaternions = np.zeros((len(points), 4), dtype=dtype)
    quaternions[:, 0] = 1.0
    accepted_mask = np.zeros(len(points), dtype=bool)
    # 1 = original linear fallback, 2 = rank-one degenerate fallback.
    retry_reasons = np.zeros(len(points), dtype=np.uint8)
    support_valid = np.all(np.isfinite(support), axis=1) & (support[:, 2] > 0)
    support = support[support_valid]
    stats = {
        "candidates": len(points),
        "support_points": len(support),
        "invalid_support": int(np.count_nonzero(~support_valid)),
        "accepted": 0,
        "fallback_nonfinite": 0,
        "fallback_insufficient_neighbors": 0,
        "fallback_depth_discontinuity": 0,
        "fallback_nonplanar": 0,
        "fallback_linear": 0,
        "fallback_degenerate": 0,
        "fallback_numeric": 0,
        "fallback_incompatible_bounds": 0,
        "fallback_center_plane": 0,
        "clamped_world": 0,
        "clamped_projected": 0,
        "clamped_axis_ratio": 0,
    }

    def finish():
        stats["fallback"] = len(points) - stats["accepted"]
        stats["accepted_fraction"] = stats["accepted"] / max(len(points), 1)
        selected = scales[accepted_mask]
        stats["tangent_scale_median"] = (
            float(np.median(selected[:, :2])) if len(selected) else 0.0
        )
        stats["normal_scale_median"] = (
            float(np.median(selected[:, 2])) if len(selected) else 0.0
        )
        stats["time_ms"] = (perf_counter() - started) * 1000.0
        return scales, quaternions, stats, accepted_mask, retry_reasons, tree

    valid = np.all(np.isfinite(points), axis=1) & (points[:, 2] > 0)
    stats["fallback_nonfinite"] = int(np.count_nonzero(~valid))
    if diagnostics is not None:
        diagnostics.reject(np.flatnonzero(~valid), 'nonfinite')
    candidates = np.flatnonzero(valid)
    if len(support) < minimum_neighbors or neighbors < minimum_neighbors:
        stats["fallback_insufficient_neighbors"] = len(candidates)
        if diagnostics is not None:
            diagnostics.reject(candidates, 'insufficient_neighbors')
        return finish()
    if not len(candidates):
        return finish()
    tree = cKDTree(support) if tree is None else tree
    k = min(neighbors, len(support))
    for start in range(0, len(candidates), chunk_size):
        ids = candidates[start:start + chunk_size]
        centers = points[ids]
        distances, indices = tree.query(centers, k=k, distance_upper_bound=radius)
        present = np.isfinite(distances)
        counts = present.sum(axis=1)
        # The sentinel index for missing neighbors is len(support).
        patches = support[np.minimum(indices, len(support) - 1)]
        alive = counts >= minimum_neighbors
        stats["fallback_insufficient_neighbors"] += int(np.count_nonzero(~alive))
        depth_tolerance = depth_abs + depth_rel * centers[:, 2]
        if diagnostics is not None:
            diagnostics.neighbors(ids, distances, present, patches, depth_tolerance)
            diagnostics.reject(ids[~alive], 'insufficient_neighbors')
        depth_jump = np.any(
            present & (np.abs(patches[:, :, 2] - centers[:, None, 2])
                       > depth_tolerance[:, None]), axis=1
        )
        stats["fallback_depth_discontinuity"] += int(np.count_nonzero(alive & depth_jump))
        if diagnostics is not None:
            diagnostics.reject(ids[alive & depth_jump], 'depth_discontinuity')
        alive &= ~depth_jump
        if not np.any(alive):
            continue
        ids = ids[alive]
        patches = patches[alive]
        present = present[alive]
        counts = counts[alive]
        distances = distances[alive]
        weights = present[:, :, None]
        mean = (patches * weights).sum(axis=1) / counts[:, None]
        centered = (patches - mean[:, None, :]) * weights
        covariance = np.einsum("nki,nkj->nij", centered, centered) / counts[:, None, None]
        try:
            eigenvalues, eigenvectors = np.linalg.eigh(covariance)
        except np.linalg.LinAlgError:
            stats["fallback_numeric"] += len(ids)
            if diagnostics is not None:
                diagnostics.reject(ids, 'numeric')
            continue
        finite = np.all(np.isfinite(eigenvalues), axis=1)
        stats["fallback_numeric"] += int(np.count_nonzero(~finite))
        # Relative eigenvalue tests alone cannot reject coincident points.
        degenerate = (eigenvalues[:, 2] <= 1e-16) | (eigenvalues[:, 1] <= 1e-16)
        stats["fallback_degenerate"] += int(np.count_nonzero(finite & degenerate))
        good = finite & ~degenerate
        if diagnostics is not None:
            diagnostics.reject(ids[~finite], 'numeric')
            diagnostics.reject(ids[finite & degenerate], 'degenerate')
            diagnostics.pca(ids, eigenvalues, eigenvectors, mean, good)
        linear = eigenvalues[:, 1] < linearity * eigenvalues[:, 2]
        retry_reasons[ids[good & linear]] = 1
        retry_reasons[ids[finite & degenerate & (eigenvalues[:, 2] > 1e-16) & linear]] = 2
        stats["fallback_linear"] += int(np.count_nonzero(good & linear))
        if diagnostics is not None:
            diagnostics.reject(ids[good & linear], 'linear')
        good &= ~linear
        nonplanar = np.maximum(eigenvalues[:, 0], 0) > planarity * eigenvalues[:, 1]
        stats["fallback_nonplanar"] += int(np.count_nonzero(good & nonplanar))
        if diagnostics is not None:
            diagnostics.reject(ids[good & nonplanar], 'nonplanar')
        good &= ~nonplanar
        if center_plane_gate:
            residual = np.abs(np.einsum('ni,ni->n', points[ids]-mean, eigenvectors[:, :, 0]))
            off_plane = residual > np.maximum(.01, 3*np.sqrt(np.maximum(eigenvalues[:, 0], 0)))
            stats['fallback_center_plane'] += int(np.count_nonzero(good & off_plane))
            if diagnostics is not None:
                diagnostics.reject(ids[good & off_plane], 'center_plane')
            good &= ~off_plane
        if not np.any(good):
            continue
        ids = ids[good]
        eigenvalues = eigenvalues[good]
        # Largest eigenvector is the major tangent; smallest is the normal.
        basis = eigenvectors[good, :, ::-1].copy()
        basis[:, :, 1] = np.cross(basis[:, :, 2], basis[:, :, 0])
        distances = distances[good]
        present = present[good]
        positive = present & (distances > 1e-8)
        sample_count = np.maximum(positive.sum(axis=1), 1)
        patch_radius = np.max(np.where(present, distances, 0), axis=1)
        spacing_sigma = 0.5 * np.sqrt(np.pi / sample_count) * patch_radius
        if diagnostics is not None:
            diagnostics.record(ids, support_spacing_proxy_m=2*spacing_sigma)
        tangent_aspect = np.power(eigenvalues[:, 2] / eigenvalues[:, 1], 0.25)
        major = spacing_sigma * tangent_aspect
        minor = spacing_sigma / tangent_aspect
        normal = minor * normal_ratio
        initialized = np.column_stack((major, minor, normal))
        world_clamped = np.any(
            (initialized < minimum_scale) | (initialized > maximum_scale), axis=1
        )
        initialized = np.clip(initialized, minimum_scale, maximum_scale)
        projected_limit = maximum_projected * points[ids, 2] / float(focal)
        # Both bounds cannot be met for a patch closer than min_scale*f/sigma.
        feasible = projected_limit >= minimum_scale
        stats["fallback_incompatible_bounds"] += int(np.count_nonzero(~feasible))
        if diagnostics is not None:
            diagnostics.reject(ids[~feasible], 'incompatible_bounds')
        if not np.any(feasible):
            continue
        ids = ids[feasible]
        initialized = initialized[feasible]
        projected_limit = projected_limit[feasible]
        basis = basis[feasible]
        stats["clamped_world"] += int(np.count_nonzero(world_clamped[feasible]))
        stats["clamped_projected"] += int(np.count_nonzero(
            np.any(initialized > projected_limit[:, None], axis=1)
        ))
        initialized = np.minimum(initialized, projected_limit[:, None])
        ratio_floor = initialized.max(axis=1) / maximum_ratio
        stats["clamped_axis_ratio"] += int(np.count_nonzero(
            np.any(initialized < ratio_floor[:, None], axis=1)
        ))
        initialized = np.maximum(initialized, ratio_floor[:, None])
        world_basis = rotation[None, :, :] @ basis
        quaternion_xyzw = Rotation.from_matrix(world_basis).as_quat()
        quaternion_wxyz = quaternion_xyzw[:, [3, 0, 1, 2]]
        # q and -q encode the same rotation; use a stable sign in diagnostics.
        quaternion_wxyz *= np.where(quaternion_wxyz[:, :1] < 0, -1.0, 1.0)
        scales[ids] = initialized
        quaternions[ids] = quaternion_wxyz
        accepted_mask[ids] = True
        stats["accepted"] += len(ids)
        if diagnostics is not None:
            diagnostics.accepted(ids, basis, initialized)
    return finish()


def initialize_surface_geometry(
    points_camera, support_points_camera, camera_to_world_rotation, focal,
    base_scales, params, diagnostics=None,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Initialize surfaces, optionally retrying only rank-one/linear patches.

    The retry reuses the support tree, radius and all original safety gates.
    A failed retry preserves the original fallback exactly. Existing accepted
    patches are never recomputed; no random state is consumed.
    """
    started = perf_counter()
    options = dict(params) if isinstance(params, dict) else vars(params).copy()
    enabled = bool(options.get('geometry_init_linear_retry', False))
    neighbors = max(3, min(128, int(options.get('geometry_init_retry_neighbors', 48))))
    result = _estimate_surface_geometry(
        points_camera, support_points_camera, camera_to_world_rotation, focal,
        base_scales, params, diagnostics=diagnostics)
    scales, quaternions, stats, accepted, retry_reasons, tree = result
    stats.update(linear_retry_enabled=enabled, linear_retry_neighbors=neighbors,
                 linear_retry_attempted=0, linear_retry_accepted=0, linear_retry_time_ms=0.)
    ids = np.flatnonzero(retry_reasons) if enabled else np.empty(0, dtype=np.int64)
    if len(ids) and neighbors > max(3, int(options.get('geometry_init_neighbors', 12))):
        retry_started = perf_counter()
        options['geometry_init_neighbors'] = neighbors
        retry_trace = None
        if diagnostics is not None:
            from main.mapping.surface_diagnostics import SurfaceDiagnostics
            retry_trace = SurfaceDiagnostics(np.asarray(points_camera)[ids])
        retried = _estimate_surface_geometry(
            np.asarray(points_camera)[ids], support_points_camera, camera_to_world_rotation,
            focal, np.asarray(base_scales)[ids], options, diagnostics=retry_trace,
            tree=tree, center_plane_gate=True)
        retry_scales, retry_rotations, retry_stats, success, _, _ = retried
        recovered = ids[success]
        scales[recovered] = retry_scales[success]
        quaternions[recovered] = retry_rotations[success]
        accepted[recovered] = True
        stats['accepted'] += len(recovered)
        stats['fallback_linear'] -= int(np.count_nonzero(retry_reasons[recovered] == 1))
        stats['fallback_degenerate'] -= int(np.count_nonzero(retry_reasons[recovered] == 2))
        for name in ('clamped_world', 'clamped_projected', 'clamped_axis_ratio'):
            stats[name] += retry_stats[name]
        stats.update(linear_retry_attempted=len(ids), linear_retry_accepted=len(recovered))
        stats.update({'linear_retry_'+key: value for key,value in retry_stats.items()
                      if key.startswith('fallback_')})
        if diagnostics is not None:
            diagnostics.merge_retry(ids, retry_trace, success)
        stats['linear_retry_time_ms'] = (perf_counter()-retry_started)*1000
    stats['fallback'] = len(scales)-stats['accepted']
    stats['accepted_fraction'] = stats['accepted']/max(len(scales), 1)
    stats['tangent_scale_median'] = float(np.median(scales[accepted, :2])) if accepted.any() else 0.
    stats['normal_scale_median'] = float(np.median(scales[accepted, 2])) if accepted.any() else 0.
    stats['time_ms'] = (perf_counter()-started)*1000
    return scales, quaternions, stats
