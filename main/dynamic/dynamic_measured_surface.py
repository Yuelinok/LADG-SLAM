"""Physical object surfaces, independent of learned/rendered Gaussian rows.

Only admitted current raw LiDAR memberships may enter these CPU caches.  A
Gaussian clone, split, learned displacement or static conversion is never a
measurement.  Points keep their original object-local coordinates and source
UID/row; loop correction transports object poses, not these coordinates.
"""
import numpy as np


SURFACE = '_measured_surface'
INSERTIONS = '_measured_insertions'
SCHEMA = 1


def _numpy(value):
    if hasattr(value, 'detach'):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def _empty():
    return dict(schema_version=SCHEMA, points_local=np.empty((0, 3), np.float32),
                observation_uids=np.empty(0, np.int64), raw_indices=np.empty(0, np.int64),
                original_motionbev=np.empty(0, bool))


def local_points(owner, obj_id, inserted=False):
    """Return a copy; callers cannot mutate the physical source with training."""
    state = owner.dynamic_objects.get(int(obj_id), {})
    cache = state.get(INSERTIONS if inserted else SURFACE)
    if not isinstance(cache, dict) or cache.get('schema_version') != SCHEMA:
        return np.empty((0, 3), np.float32)
    points = np.asarray(cache.get('points_local', ()), np.float32).reshape(-1, 3)
    return points[np.isfinite(points).all(1)].copy()


def _limit(owner, inserted):
    cfg = owner.config.get('Training', {})
    # Tracking samples may be spatially replaced. The insertion ledger cannot
    # evict accepted measurements: it is also the physical occupancy index.
    key = 'dynamic_nonkeyframe_max_object_points' if inserted else 'dynamic_measured_surface_max_points'
    return max(0 if inserted else 1, int(cfg.get(key, 8192)))


def balanced_indices(points, maximum):
    """Keep spatial representatives before filling a bounded source sample."""
    points = np.asarray(points, np.float64).reshape(-1, 3)
    maximum = max(1, int(maximum))
    if len(points) <= maximum:
        return np.arange(len(points), dtype=np.int64)
    voxel = .03
    selected = np.arange(len(points), dtype=np.int64)
    for _ in range(64):
        grid = np.floor(points/voxel).astype(np.int64)
        _, selected = np.unique(grid, axis=0, return_index=True)
        selected = np.sort(selected)
        if len(selected) <= maximum:
            break
        voxel *= 2.
    if len(selected) < maximum:
        remaining = np.setdiff1d(np.arange(len(points)), selected, assume_unique=True)
        count = min(maximum-len(selected), len(remaining))
        selected = np.r_[selected, remaining[np.linspace(0, len(remaining)-1, count, dtype=np.int64)]]
    return np.sort(selected[:maximum])


def _merge(owner, obj_id, points, rows, uid, original, inserted=False):
    state = owner.dynamic_objects.get(int(obj_id))
    if state is None or not len(points):
        return 0
    key = INSERTIONS if inserted else SURFACE
    previous = state.get(key, _empty())
    if previous.get('schema_version') != SCHEMA:
        previous = _empty()
    old = np.asarray(previous['points_local'], np.float32).reshape(-1, 3)
    old_count = len(old)
    values = dict(points_local=np.concatenate((old, points)).astype(np.float32),
        observation_uids=np.r_[previous['observation_uids'], np.full(len(points), int(uid), np.int64)],
        raw_indices=np.r_[previous['raw_indices'], rows].astype(np.int64),
        original_motionbev=np.r_[previous['original_motionbev'], original].astype(bool))
    if inserted:
        # Every actually represented raw position belongs to the occupancy
        # ledger. A tracking voxel's single representative is insufficient for
        # an exact distance gate: two positions in one .03 m voxel can still
        # be farther than .03 m apart. Repeated commits of one position are
        # idempotent, without dropping other accepted points in that voxel.
        _, representatives = np.unique(values['points_local'], axis=0, return_index=True)
    else:
        voxel = max(1e-4, float(owner.config.get('Training', {}).get('dynamic_measured_surface_voxel_size', .03)))
        quantized = np.floor(values['points_local'].astype(np.float64)/voxel).astype(np.int64)
        _, representatives = np.unique(quantized, axis=0, return_index=True)
    selected = np.sort(representatives)
    maximum = _limit(owner, inserted)
    if len(selected) > maximum:
        if not inserted:
            # Keep actual representatives rather than voxel centroids. Old
            # positions and source provenance remain untouched.
            selected = selected[balanced_indices(values['points_local'][selected], maximum)]
    state[key] = dict(schema_version=SCHEMA, **{name: value[selected].copy() for name, value in values.items()})
    return int(np.count_nonzero(selected >= old_count))


def insertion_rows(owner, camera, box, pose, rows, maximum_distance=None):
    """Shared KF/non-KF admission against accepted *measured* occupancy.

    A clone, split, static conversion or learned displacement cannot spend the
    measurement budget. Accepted raw surfaces never disappear from this index,
    even when an older caller/checkpoint has already exceeded today's budget.
    """
    obj_id = int(box.get('id', -1))
    existing = local_points(owner, obj_id, inserted=True)
    support = local_points(owner, obj_id)
    raw = _numpy(getattr(camera, 'lidar', None))
    rows = np.asarray(rows, np.int64).reshape(-1)
    if raw.ndim != 2 or raw.shape[1] < 3:
        return rows[:0], len(existing)
    rows = np.unique(rows[(rows >= 0) & (rows < len(raw))])
    rows = rows[np.isfinite(raw[rows, :3]).all(1)]
    if not len(rows) or (maximum_distance is not None and not len(support)):
        return rows[:0], len(existing)
    extrinsic = _numpy(getattr(camera, 'lidar_extrinsic', None))
    transform = _numpy(owner._camera_to_world_matrix(camera)).astype(np.float64)
    rotation, center = (_numpy(value).astype(np.float64) for value in pose)
    if (extrinsic.shape != (4, 4) or transform.shape != (4, 4)
            or rotation.shape != (3, 3) or center.shape != (3,)
            or not all(np.isfinite(value).all() for value in (extrinsic, transform, rotation, center))):
        return rows[:0], len(existing)
    matrix = transform @ extrinsic
    world = np.asarray(raw[rows, :3], np.float64) @ matrix[:3, :3].T + matrix[:3, 3]
    local = (world-center) @ rotation
    from scipy.spatial import cKDTree
    cfg = owner.config.get('Training', {})
    tolerance = max(1e-4, float(cfg.get('dynamic_gaussian_duplicate_distance', .03)))
    novel = np.isfinite(local).all(1)
    if len(existing):
        novel &= cKDTree(existing).query(local, k=1)[0] > tolerance
    if maximum_distance is not None:
        novel &= cKDTree(support).query(local, k=1)[0] <= maximum_distance
    return rows[novel], len(existing)


def insertion_capacity(owner, obj_id):
    """Remaining real surface rows, shared by every insertion route."""
    return max(0, _limit(owner, True)-len(local_points(owner, obj_id, inserted=True)))


def keyframe_insertion_view(owner, camera):
    """Limit keyframe raw memberships without mutating the observation."""
    import copy
    view = copy.copy(camera)
    view.dynamic_boxes3d = []
    reserved = {}
    for box in getattr(camera, 'dynamic_boxes3d', None) or []:
        obj_id = int(box.get('id', -1))
        pose = (getattr(camera, 'dynamic_obj_poses', None) or {}).get(obj_id)
        if (pose is None or box.get('predicted', False)
                or box.get('_observation_recovery_render_only', False)
                or box.get('_dynamic_pose_quality', {}).get('status', 'measured') != 'measured'):
            continue
        rows, count = insertion_rows(owner, camera, box, pose, box.get('point_indices', ()))
        remaining = max(0, insertion_capacity(owner, obj_id)-reserved.get(obj_id, 0))
        if not remaining or not len(rows):
            continue
        if len(rows) > remaining:
            # Deterministic representatives spread this last quota across the
            # actual visible surface, rather than retaining a scan prefix.
            rotation, center = (_numpy(value) for value in pose)
            matrix = _numpy(owner._camera_to_world_matrix(camera)) @ _numpy(camera.lidar_extrinsic)
            world = _numpy(camera.lidar)[rows, :3] @ matrix[:3, :3].T+matrix[:3, 3]
            local = (world-center) @ rotation
            rows = rows[balanced_indices(local, remaining)]
        view.dynamic_boxes3d.append(dict(box, point_indices=rows.copy(), point_count=len(rows)))
        reserved[obj_id] = reserved.get(obj_id, 0)+len(rows)
    return view


def record_box(owner, camera, box, pose=None, rows=None, inserted=False):
    """Accumulate finite raw measurements using this observation's admitted pose."""
    if (box.get('predicted', False) or box.get('_observation_recovery_render_only', False)
            or box.get('_dynamic_pose_quality', {}).get('status', 'measured') != 'measured'):
        return 0
    obj_id = int(box.get('id', -1))
    if obj_id not in owner.dynamic_objects:
        return 0
    from main.lio.lio_mapping_guard import decision
    first_uid = min(getattr(owner, 'viewpoints', {}) or {int(camera.uid): None})
    if not decision(owner.config, camera, initialization=int(camera.uid) == int(first_uid))['allowed']:
        return 0
    if pose is None:
        pose = (getattr(camera, 'dynamic_obj_poses', None) or {}).get(obj_id, box.get('pose_world'))
    if pose is None:
        return 0
    rotation, center = (_numpy(value).astype(np.float64) for value in pose)
    if (rotation.shape != (3, 3) or center.shape != (3,)
            or not np.isfinite(rotation).all() or not np.isfinite(center).all()
            or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-3, rtol=1e-3)
            or np.linalg.det(rotation) <= 0):
        return 0
    raw = _numpy(getattr(camera, 'lidar', None))
    extrinsic = _numpy(getattr(camera, 'lidar_extrinsic', None))
    if raw.ndim != 2 or raw.shape[1] < 3 or extrinsic.shape != (4, 4) or not np.isfinite(extrinsic).all():
        return 0
    membership = np.asarray(box.get('point_indices', ()), np.int64).reshape(-1)
    selected = membership if rows is None else np.intersect1d(membership, np.asarray(rows, np.int64).reshape(-1))
    selected = np.unique(selected[(selected >= 0) & (selected < len(raw))])
    selected = selected[np.isfinite(raw[selected, :3]).all(1)]
    cfg = owner.config.get('Training', {})
    # Explicit insertion rows have already survived Gaussian initialization's
    # filtering. Reapplying a different box floor would lose accepted lower SAM
    # surfaces and let their later returns evade the measured seed budget.
    if cfg.get('dynamic_filter_ground_points', True) and not (inserted and rows is not None):
        margin = max(0., float(cfg.get('dynamic_lidar_ground_filter_margin', .25)))
        if margin > 0:
            from main.dynamic.sam2_geometry import sam2_surface_ground_keep
            keep = sam2_surface_ground_keep(raw[selected, :3], box, int(camera.uid), cfg)
            if keep is None:
                floor = float(np.asarray(box.get('box_min', [0., 0., -np.inf]))[2])
                keep = raw[selected, 2] > floor+margin
            selected = selected[keep]
    if not len(selected):
        return 0
    matrix = _numpy(owner._camera_to_world_matrix(camera)).astype(np.float64) @ extrinsic
    if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
        return 0
    world = np.asarray(raw[selected, :3], np.float64) @ matrix[:3, :3].T+matrix[:3, 3]
    with np.errstate(over='ignore', invalid='ignore'):
        local = ((world-center) @ rotation).astype(np.float32)
    finite = np.isfinite(local).all(1)
    local, selected = local[finite], selected[finite]
    if not len(local):
        return 0
    original = np.isin(selected, np.asarray(box.get('motionbev_point_indices', membership), np.int64))
    return _merge(owner, obj_id, local, selected, camera.uid, original, inserted=inserted)


def record_camera(owner, camera):
    for box in getattr(camera, 'dynamic_boxes3d', None) or []:
        record_box(owner, camera, box)


def record_insertions(owner, camera, start_idx, end_idx):
    """Commit only raw returns represented by surviving newly initialized rows.

    Static-converted and synthetic children never invoke this path. A Gaussian
    has no authority to create a measurement: it must match today's raw row.
    """
    model = owner.gaussians
    end_idx = min(int(end_idx), len(model._xyz))
    start_idx = max(0, int(start_idx))
    if end_idx <= start_idx:
        return
    world = _numpy(model._xyz[start_idx:end_idx]).astype(np.float64)
    ids = _numpy(model.dynamic_obj_ids[start_idx:end_idx]).astype(np.int64)
    raw = _numpy(getattr(camera, 'lidar', None))
    extrinsic = _numpy(getattr(camera, 'lidar_extrinsic', None))
    if raw.ndim != 2 or raw.shape[1] < 3 or extrinsic.shape != (4, 4):
        return
    matrix = _numpy(owner._camera_to_world_matrix(camera)).astype(np.float64) @ extrinsic
    from scipy.spatial import cKDTree
    for box in getattr(camera, 'dynamic_boxes3d', None) or []:
        obj_id = int(box.get('id', -1))
        current = world[(ids == obj_id) & np.isfinite(world).all(1)]
        if not len(current):
            continue
        rows = np.asarray(box.get('point_indices', ()), np.int64).reshape(-1)
        rows = np.unique(rows[(rows >= 0) & (rows < len(raw))])
        rows = rows[np.isfinite(raw[rows, :3]).all(1)]
        raw_world = np.asarray(raw[rows, :3], np.float64) @ matrix[:3, :3].T+matrix[:3, 3]
        rows = rows[cKDTree(current).query(raw_world, k=1)[0] <= 1e-3]
        record_box(owner, camera, box, rows=rows, inserted=True)
