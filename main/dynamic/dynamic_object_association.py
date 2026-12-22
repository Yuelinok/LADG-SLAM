"""Measured-surface gates for dynamic grouping and new-source association.

No model, environment or CUDA initialization occurs in this module. All local
surface reads refer to the physical measurement library, independent of learned
Gaussian centers or their cloned/split multiplicity. Final pose admission also
checks stable source identities in ``dynamic_pose_quality``.
"""
import numpy as np


def _numpy(value):
    if hasattr(value, 'detach'):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def enabled(owner):
    return bool(owner.config.get('Training', {}).get('dynamic_object_strict_association', False))


def original_points(viewpoint, box):
    """Use original MotionBEV membership, never SAM-completed bridge points."""
    raw = getattr(viewpoint, 'lidar', None)
    if raw is None:
        return np.empty((0, 3), dtype=np.float64)
    raw = _numpy(raw)
    if raw.ndim != 2 or raw.shape[1] < 3:
        return np.empty((0, 3), dtype=np.float64)
    rows = np.asarray(box.get('motionbev_point_indices', box.get('point_indices', ())),
                      dtype=np.int64).reshape(-1)
    rows = np.unique(rows[(rows >= 0) & (rows < len(raw))])
    points = np.asarray(raw[rows, :3], dtype=np.float64)
    return points[np.isfinite(points).all(axis=1)]


def mapped_object_ids(owner, box):
    """Existing identities carried by this observation, independent of order."""
    return {int(owner.dynamic_track_to_obj[source])
            for source in owner._dynamic_box_source_track_ids(box)
            if source in owner.dynamic_track_to_obj
            and int(owner.dynamic_track_to_obj[source]) in owner.dynamic_objects}


def split_conflicting_groups(owner, viewpoint, boxes):
    """Separate externally grouped established identities without retiring any.

    Ordinary fragment grouping is prevented before it loses source membership.
    An already combined input has only a union of rows; partition those actual
    rows by each identity's predicted canonical surface. Do not copy its shared
    image silhouette into both reconstructed instances.
    """
    result = []
    for box in boxes:
        identities = sorted(mapped_object_ids(owner, box))
        if len(identities) <= 1:
            result.append(box)
            continue
        raw = getattr(viewpoint, 'lidar', None)
        extrinsic = getattr(viewpoint, 'lidar_extrinsic', None)
        if raw is None or extrinsic is None:
            # Keep all historical models; bounded recovery can still decide
            # visibility. A combined identity without measurements cannot fit.
            continue
        rows = np.asarray(box.get('point_indices', ()), dtype=np.int64).reshape(-1)
        rows = np.unique(rows[(rows >= 0) & (rows < len(raw))])
        rows = rows[np.isfinite(np.asarray(raw)[rows, :3]).all(1)]
        if not len(rows):
            continue
        matrix = _numpy(owner._camera_to_world_matrix(viewpoint)) @ _numpy(extrinsic)
        world = np.asarray(raw)[rows, :3] @ matrix[:3, :3].T+matrix[:3, 3]
        distances = []
        from scipy.spatial import cKDTree
        for obj_id in identities:
            state = owner.dynamic_objects[obj_id]
            from main.dynamic.dynamic_pose_quality import _anchor
            anchor_uid, pose = _anchor(owner, viewpoint, obj_id)
            local = owner._dynamic_object_local_points(obj_id)
            if pose is None or local is None or not len(local):
                distances.append(np.full(len(rows), np.inf))
                continue
            rotation, center = (_numpy(value).astype(np.float64, copy=True) for value in pose)
            velocity = state.get('_quality_velocity_world', state.get('velocity_world'))
            if velocity is not None:
                if state.get('_quality_velocity_local') is not None:
                    velocity = _numpy(state['_quality_velocity_local']) @ rotation.T
                age = max(0, int(viewpoint.uid)-anchor_uid)
                shift = _numpy(velocity)*age
                bound = max(0., float(owner.config.get('Training', {}).get(
                    'dynamic_object_icp_previous_max_center_shift', 6.)))
                norm = np.linalg.norm(shift)
                if np.isfinite(shift).all() and norm > 0:
                    center += shift*min(1., bound/norm)
            distances.append(cKDTree(_numpy(local)).query((world-center) @ rotation, k=1)[0])
        distances = np.asarray(distances)
        assignments = distances.argmin(axis=0)
        original = set(map(int, box.get('motionbev_point_indices', rows)))
        for index, obj_id in enumerate(identities):
            selected = rows[(assignments == index) & np.isfinite(distances[index])]
            if len(selected) < 3:
                continue
            sources = sorted(source for source in owner._dynamic_box_source_track_ids(box)
                             if owner.dynamic_track_to_obj.get(source) == obj_id)
            points = np.asarray(raw)[selected, :3]
            low, high = points.min(0), points.max(0)
            child = dict(id=-1, track_id=min(sources), source_track_ids=sources,
                         point_indices=selected.copy(), point_count=len(selected),
                         motionbev_point_indices=np.asarray([row for row in selected if int(row) in original], np.int64),
                         box_min=low.astype(np.float32), box_max=high.astype(np.float32),
                         center=((low+high)*.5).astype(np.float32),
                         _identity_conflict_split=True)
            result.append(child)
    return result


def current_surfaces_touch(viewpoint, first, second, training):
    """Require several actual nearby returns before merging current fragments.

    Distinct SAM instances can still be disconnected visible fragments of one
    object. A measured 3D contact permits that case; disjoint image silhouettes
    alone do not create a merger, and broad overlapping AABBs are insufficient.
    """
    left, right = original_points(viewpoint, first), original_points(viewpoint, second)
    if not len(left) or not len(right):
        return False
    from scipy.spatial import cKDTree
    tolerance = max(1e-4, float(training.get('dynamic_object_group_surface_distance', .6)))
    required = min(max(1, int(training.get('dynamic_object_group_min_surface_points', 3))),
                   len(left), len(right))
    left_distance = cKDTree(right).query(left, k=1)[0]
    if np.count_nonzero(left_distance <= tolerance) < required:
        return False
    right_distance = cKDTree(left).query(right, k=1)[0]
    return bool(np.count_nonzero(right_distance <= tolerance) >= required)


def reserve_current_objects(owner, boxes):
    """Reserve known identities before iteration, independently of box order."""
    if not enabled(owner):
        return {}
    reservations = {}
    for box in boxes:
        sources = tuple(sorted(owner._dynamic_box_source_track_ids(box)))
        for source in sources:
            obj_id = owner.dynamic_track_to_obj.get(source)
            if obj_id not in owner.dynamic_objects:
                continue
            obj_id = int(obj_id)
            # Oldest source wins if a preexisting corrupt many-to-one mapping
            # is encountered. Other disjoint current candidates can start a
            # separate object without deleting that old object's geometry.
            reservations[obj_id] = min(sources, reservations.get(obj_id, sources))
    return reservations


def excluded_current_objects(owner, box, reservations, resolved):
    if not enabled(owner):
        return set()
    sources = tuple(sorted(owner._dynamic_box_source_track_ids(box)))
    excluded = {int(obj_id) for obj_id, reserved in reservations.items()
                if reserved != sources}
    excluded.update(int(item['id']) for item in resolved if int(item.get('id', -1)) >= 0)
    return excluded


def bind_sources(owner, obj_id, sources):
    """Move source ownership without leaving foreign IDs in old metadata."""
    for source in sources:
        source = int(source)
        previous = owner.dynamic_track_to_obj.get(source)
        if enabled(owner) and previous is not None and int(previous) != int(obj_id):
            old_state = owner.dynamic_objects.get(int(previous))
            if old_state is not None:
                old_state['source_track_ids'] = set(old_state.get('source_track_ids', ())) - {source}
        owner.dynamic_track_to_obj[source] = int(obj_id)
        state = owner.dynamic_objects.get(int(obj_id))
        if state is not None:
            state.setdefault('source_track_ids', set()).add(source)


def match_unmapped_object(owner, viewpoint, box, excluded=()):
    """Match a new detector ID to nearby *predicted measured geometry*.

    A generous center cap remains a coarse gate. At least the existing ICP
    fitness fraction of the current original returns must also fall within
    its correspondence tolerance of the old model transported to this frame.
    Current stable mapped IDs bypass this association search and still pass
    the shared current-observation pose admission before use.
    """
    training = owner.config.get('Training', {})
    if training.get('dynamic_measured_continuation', False):
        from main.dynamic.dynamic_rgb_lidar_continuation import match_current_source
        continued_id = match_current_source(owner, viewpoint, box, excluded)
        if continued_id is not None:
            return continued_id
    points = original_points(viewpoint, box)
    extrinsic = getattr(viewpoint, 'lidar_extrinsic', None)
    if not len(points) or extrinsic is None:
        return None
    matrix = _numpy(owner._camera_to_world_matrix(viewpoint)) @ _numpy(extrinsic)
    world = points @ matrix[:3, :3].T + matrix[:3, 3]
    center = world.mean(axis=0)
    max_distance = max(0., float(training.get('dynamic_object_match_max_world_distance',
                                training.get('dynamic_object_match_max_distance', 8.))))
    tolerance = max(1e-4, float(training.get('dynamic_object_match_surface_distance',
                                training.get('dynamic_object_icp_max_correspondence', 1.2))))
    fraction = min(1., max(0., float(training.get('dynamic_object_match_min_surface_fraction',
                                training.get('dynamic_object_icp_min_fitness', .25)))))
    required = min(len(world), max(3, int(training.get('dynamic_object_group_min_surface_points', 3))))
    max_shift = max(0., float(training.get('dynamic_object_icp_previous_max_center_shift', 6.)))
    from scipy.spatial import cKDTree
    best_id, best_score = None, None
    for obj_id, state in owner.dynamic_objects.items():
        if int(obj_id) in excluded:
            continue
        observation = None
        if training.get('dynamic_object_observation_recovery', False):
            from main.dynamic.dynamic_observation_recovery import observation_anchor
            observation = observation_anchor(owner, int(obj_id), int(viewpoint.uid))
            if observation is None:
                continue
            age = int(viewpoint.uid)-int(observation['uid'])
            if not 0 < age <= max(0, int(training.get('dynamic_object_prediction_max_missed', 5))):
                continue
        previous = (observation['pose'] if observation is not None else
                    state.get('last_detected_pose', state.get('last_pose')))
        if previous is None:
            continue
        local = owner._dynamic_object_local_points(int(obj_id))
        if local is None:
            continue
        local = np.asarray(_numpy(local), dtype=np.float64).reshape(-1, 3)
        local = local[np.isfinite(local).all(axis=1)]
        if not len(local):
            continue
        rotation, predicted_center = (_numpy(value).astype(np.float64, copy=True) for value in previous)
        velocity = (observation.get('velocity_world') if observation is not None else
                    state.get('velocity_world'))
        if velocity is not None:
            anchor_uid = (int(observation['uid']) if observation is not None else
                          int(state.get('last_detected_frame', viewpoint.uid)))
            delta = max(0, int(viewpoint.uid)-anchor_uid)
            shift = _numpy(velocity).astype(np.float64) * delta
            norm = np.linalg.norm(shift)
            if np.isfinite(shift).all() and norm > 0:
                predicted_center += shift * min(1., max_shift/norm)
        if np.linalg.norm(center-predicted_center) > max_distance:
            continue
        model = local @ rotation.T + predicted_center
        distance = cKDTree(model).query(world, k=1)[0]
        support = distance <= tolerance
        if int(support.sum()) < required or float(support.mean()) < fraction:
            continue
        score = (float(np.mean(distance[support])), -float(support.mean()), int(obj_id))
        if best_score is None or score < best_score:
            best_id, best_score = int(obj_id), score
    return best_id
