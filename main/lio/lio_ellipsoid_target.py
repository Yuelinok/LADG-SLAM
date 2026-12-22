"""Match a current metric scan to surfaces carried by the map's learned ellipsoids."""
import numpy as np
import torch
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation


class EllipsoidPlaneSearch:
    """Static map snapshot. Scales are positive standard deviations in metres.

    Quaternions use the Gaussian renderer's wxyz convention. query() accepts
    LocalPlaneSearch's arguments; max_eigen_ratio and min_second_eigen_ratio
    are PCA-specific and do not enter this method. last_counts counts source
    points with at least one surviving candidate at each cumulative stage.
    target_counts describes prefiltering of Gaussian rows. All returned rows
    refer to the current scan and follow source order.
    """
    thresholds = {
        "max_short_to_middle": 0.50,
        "min_middle_to_long": 0.35,
        "max_neighbors": 5,
        "max_normal_angle_deg": 30.0,
        "tangent_sigma": 3.0,
        "sensor_sigma_m": 0.15,
        "distinct_center_epsilon_m": 1e-8,
    }

    def __init__(self, xyz, scales, quats):
        xyz, scales, quats = [np.asarray(a, dtype=np.float64)
                              for a in (xyz, scales, quats)]
        if xyz.ndim != 2 or xyz.shape[1] != 3 or scales.shape != xyz.shape:
            raise ValueError("xyz and activated scales must both have shape (N, 3)")
        if quats.shape != (len(xyz), 4):
            raise ValueError("quaternions wxyz must have shape (N, 4)")
        quat_norm = np.linalg.norm(quats, axis=1)
        finite = (np.isfinite(xyz).all(axis=1) & np.isfinite(scales).all(axis=1)
                  & (scales > 0).all(axis=1) & np.isfinite(quat_norm)
                  & (quat_norm > 1e-12))
        rows = np.flatnonzero(finite)
        axis_order = np.argsort(scales[rows], axis=1, kind="stable")
        lengths = np.take_along_axis(scales[rows], axis_order, axis=1)
        thin = lengths[:, 0] <= self.thresholds["max_short_to_middle"] * lengths[:, 1]
        planar = thin & (lengths[:, 1] > self.thresholds["min_middle_to_long"] * lengths[:, 2])
        self.target_counts = dict(input=len(xyz), finite_positive=int(finite.sum()),
                                  thin=int(thin.sum()), planar=int(planar.sum()))
        rows = rows[planar]
        self.points = xyz[rows]
        self.scales = lengths[planar]
        self.tree = cKDTree(self.points) if len(rows) else None
        self.normals = np.empty((0, 3))
        self.tangents = np.empty((0, 3, 2))
        self._support_key = None
        self._support_tables = None
        if self.tree is None:
            return
        rotation = Rotation.from_quat(quats[rows][:, [1, 2, 3, 0]]).as_matrix()
        axes = np.take_along_axis(rotation, axis_order[planar, None, :], axis=2)
        self.normals = axes[:, :, 0].copy()
        # Canonical sign only fixes the sign of residuals/Jacobians. Agreement
        # and geometric acceptance are invariant to both signs of either normal.
        dominant = np.abs(self.normals).argmax(axis=1)
        self.normals *= np.sign(self.normals[np.arange(len(rows)), dominant])[:, None]
        self.tangents = axes[:, :, 1:]
        # Store just the support tests for the five nearest other centers.
        # Duplicated centers (e.g. clones) cannot certify a planar surface.
        width = min(len(rows), self.thresholds["max_neighbors"] + 1)
        distances, neighbors = self.tree.query(self.points, k=list(range(1, width + 1)))
        delta = self.points[neighbors] - self.points[:, None, :]
        other_normals = self.normals[neighbors]
        cosines = np.abs(np.einsum("ni,nki->nk", self.normals, other_normals))
        self._orientation = ((distances > self.thresholds["distinct_center_epsilon_m"])
                             & (cosines >= np.cos(np.deg2rad(self.thresholds["max_normal_angle_deg"]))))
        self._support_distance = distances
        self._support_error = np.maximum(
            np.abs(np.einsum("ni,nki->nk", self.normals, delta)),
            np.abs(np.einsum("nki,nki->nk", other_normals, delta)),
        )

    def _support(self, radius, max_error):
        key = (radius, max_error)
        if self._support_key != key:
            nearby = self._support_distance <= radius
            aligned = self._orientation & nearby
            self._support_tables = (aligned.any(axis=1),
                                    (aligned & (self._support_error <= max_error)).any(axis=1))
            self._support_key = key
        return self._support_tables

    def query(self, source_world, *, knn, max_distance, plane_radius,
              max_eigen_ratio, min_second_eigen_ratio, max_plane_error, max_residual):
        source = np.asarray(source_world, dtype=np.float64).reshape(-1, 3)
        src = np.flatnonzero(np.isfinite(source).all(axis=1))
        counts = self.last_counts = dict(
            source=len(source), finite_source=len(src), nearest=0, radius=0,
            finite_geometry=0, nondegenerate=0, non_line=0, planar=0, normal_agreement=0,
            plane_fit=0, tangent_ellipse=0, residual=0,
        )
        self.last_normal_variance = np.empty(0)
        if not len(src) or self.tree is None:
            return np.empty(0, dtype=np.int64), np.empty((0, 3)), np.empty(0)

        k = min(len(self.points), max(1, int(knn)), self.thresholds["max_neighbors"])
        distance, ids = self.tree.query(source[src], k=list(range(1, k + 1)))
        valid = distance <= max_distance
        counts["nearest"] = int(valid.any(axis=1).sum())
        valid &= distance <= plane_radius
        counts["radius"] = int(valid.any(axis=1).sum())
        # Every indexed candidate has already passed the model-side shape tests.
        for name in ("finite_geometry", "nondegenerate", "non_line", "planar"):
            counts[name] = counts["radius"]
        aligned, supported = self._support(plane_radius, max_plane_error)
        valid &= aligned[ids]
        counts["normal_agreement"] = int(valid.any(axis=1).sum())
        valid &= supported[ids]
        counts["plane_fit"] = int(valid.any(axis=1).sum())
        delta = source[src, None, :] - self.points[ids]
        tangent = np.einsum("nki,nkij->nkj", delta, self.tangents[ids])
        scaled = tangent / self.scales[ids, 1:]
        valid &= np.einsum("nkj,nkj->nk", scaled, scaled) <= self.thresholds["tangent_sigma"] ** 2
        counts["tangent_ellipse"] = int(valid.any(axis=1).sum())
        normal = self.normals[ids]
        signed = np.einsum("nki,nki->nk", delta, normal)
        valid &= np.abs(signed) <= max_residual
        out = np.flatnonzero(valid.any(axis=1))
        counts["residual"] = int(len(out))
        variance = self.scales[ids, 0] ** 2 + self.thresholds["sensor_sigma_m"] ** 2
        # KD query returns rows in increasing distance; equal scores prefer the
        # smaller center distance. Variance ranks associations; this search
        # does not alter the ESKF observation noise or its robustifier.
        score = np.where(valid, signed ** 2 / variance, np.inf)
        chosen = np.argmin(score[out], axis=1)
        self.last_normal_variance = variance[out, chosen]
        return src[out], normal[out, chosen], signed[out, chosen]


class SupplementalPlaneSearch:
    """Prefer native center fits. Check the saved real ellipsoids for unmatched returns."""
    def __init__(self, centers, ellipsoids):
        self.center = centers
        self.ellipsoid = ellipsoids

    def query(self, xyz, **options):
        idx, normals, residuals = self.center.query(xyz, **options)
        missing = np.ones(len(xyz), dtype=bool)
        missing[idx] = False
        missing_rows = np.flatnonzero(missing)
        local, more_normals, more_residuals = self.ellipsoid.query(xyz[missing_rows], **options)
        merged = np.concatenate((idx, missing_rows[local]))
        order = np.argsort(merged)
        self.last_counts = {key: int(count) + len(idx) for key, count in self.ellipsoid.last_counts.items()}
        self.last_counts.update(center_matches=len(idx), ellipsoid_matches=len(local))
        return (merged[order], np.concatenate((normals, more_normals))[order],
                np.concatenate((residuals, more_residuals))[order])


def voxel_representatives(xyz, ids, native, voxel):
    """One actual row per retained Open3D centroid, ordered as the native direct target."""
    xyz = np.asarray(xyz, dtype=np.float64)
    native = np.asarray(native, dtype=np.float64)
    if voxel <= 0:
        dist, remap = cKDTree(xyz).query(native)
        if np.any(dist > 1e-5) or len(np.unique(remap)) != len(remap):
            raise ValueError("ambiguous native target without voxelization")
        return remap
    origin = xyz.min(axis=0) - 0.5 * voxel
    cells = np.floor((xyz - origin) / voxel).astype(np.int64)
    shape = cells.max(axis=0) + 1
    keys = np.ravel_multi_index(cells.T, tuple(shape))
    occupied, groups, counts = np.unique(keys, return_inverse=True, return_counts=True)
    means = np.column_stack([np.bincount(groups, weights=col, minlength=len(counts)) for col in xyz.T]) / counts[:, None]
    d2 = np.sum((xyz-means[groups])**2, axis=1)
    order = np.lexsort((ids, d2, groups))
    representatives = order[np.r_[True, np.diff(groups[order]) != 0]]

    native_cells = np.floor((native-origin)/voxel).astype(np.int64)
    native_keys = np.ravel_multi_index(native_cells.T, tuple(shape), mode="clip")
    remap = np.searchsorted(occupied, native_keys).clip(max=len(occupied)-1)
    native_means = means.astype(np.float32).astype(np.float64)
    invalid = np.linalg.norm(native_means[remap]-native, axis=1) > 1e-5
    # Rounding the centroid to native float32 can move it across a cell boundary.
    if invalid.any() or len(np.unique(remap)) != len(remap):
        distances, remap = cKDTree(native_means).query(native)
        if distances.max() > 1e-5 or len(np.unique(remap)) != len(remap):
            raise ValueError("native and Gaussian voxel rows disagree")
    return representatives[remap]


def build_retry_search(owner, viewpoint, registration_inputs, native_target_points, native_plane_search):
    """Lazy, frame-bound map query. Versions and sampled rows are bound at preparation."""
    saved = registration_inputs.get("ellipsoid_retry_rows")
    if saved is None:
        return None
    uid, sync, loop, ids, xyz = saved
    if (uid != int(viewpoint.uid) or sync != int(getattr(owner, "_frontend_gaussian_sync_version", 0))
            or loop != int(getattr(owner, "_loop_pose_version", 0))
            or getattr(owner, "_last_lio_local_map_source", None) != "gaussian"):
        return None
    model = owner.gaussians
    ids_cpu = ids.detach().cpu().numpy()
    take = voxel_representatives(xyz, ids_cpu, native_target_points, float(registration_inputs["voxel_size"]))
    representatives = ids_cpu[take]
    if np.unique(representatives).size != len(representatives):
        raise ValueError("duplicate representative Gaussian rows")

    def gather(field):
        index = torch.as_tensor(representatives, device=field.device)
        return field.detach().index_select(0, index)

    centers = gather(model._xyz).cpu().numpy()
    if not np.array_equal(centers, xyz[take]):
        raise ValueError("selected Gaussian geometry changed during this direct observation")
    scales = model.scaling_activation(gather(model._scaling))
    if scales.shape[1] == 1:
        scales = scales.expand(-1, 3)
    quats = model.rotation_activation(gather(model._rotation))
    return SupplementalPlaneSearch(native_plane_search, EllipsoidPlaneSearch(
        centers, scales.cpu().numpy(), quats.cpu().numpy()))
