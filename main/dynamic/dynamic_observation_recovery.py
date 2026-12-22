"""Causal, measured recovery of already modeled objects during detector gaps.

Recovery observations render existing geometry only. They cannot refresh the
real-observation clock, initialize surfaces, or enlarge a reconstruction mask
beyond the small footprint of their current visible measured returns.
"""
import numpy as np
import torch


MARKER = '_observation_recovery_render_only'


def enabled(owner):
    return bool(owner.config.get('Training', {}).get('dynamic_object_observation_recovery', False))


def _numpy(value):
    if hasattr(value, 'detach'):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def record_observations(owner, camera):
    """Remember two actual arrivals without spending keyframe lifecycle hits."""
    config = getattr(owner, 'config', None) or {}
    training = config.get('Training', {})
    scan = None
    if training.get('use_dynamic_gaussians', False) and training.get('dynamic_measured_continuation', False):
        from main.dynamic.dynamic_rgb_lidar_continuation import track_current
        scan = track_current(owner, camera)
    from main.dynamic.dynamic_measured_surface import record_camera
    record_camera(owner, camera)
    if (config.get('Training', {}).get('use_dynamic_gaussians', False)
            and config.get('Results', {}).get('eval_rendering_dynamic_metrics', True)):
        from main.dynamic.dynamic_eval_observations import capture_eval_observations
        capture_eval_observations(camera, config)
    if not enabled(owner):
        return
    uid = int(camera.uid)
    poses = getattr(camera, 'dynamic_obj_poses', None) or {}
    for box in getattr(camera, 'dynamic_boxes3d', None) or []:
        obj_id = int(box.get('id', -1))
        state = owner.dynamic_objects.get(obj_id)
        if state is None or obj_id not in poses or box.get('predicted', False) or box.get(MARKER, False):
            continue
        if box.get('_dynamic_pose_quality', {}).get('status', 'measured') != 'measured':
            continue
        if not len(box.get('point_indices', ())):
            continue
        history = set(map(int, state.get('_recovery_observation_uids', ())))
        history.add(uid)
        state['_recovery_observation_uids'] = tuple(sorted(history)[-2:])
        # Only the surface actually visible in this real observation can
        # support a later recovery. An accumulated Gaussian model can retain
        # old or distorted surfaces after a vehicle has left the image.
        if scan is None:
            scan = _visible_scan(camera)
        local = np.empty((0, 3), np.float32)
        if scan is not None:
            raw, camera_xyz, _, visible = scan
            rows = np.asarray(box.get('motionbev_point_indices',
                                      box.get('point_indices', ())), np.int64).reshape(-1)
            rows = np.intersect1d(rows, visible)
            if len(rows):
                matrix = _numpy(owner._camera_to_world_matrix(camera)).astype(np.float64)
                world = camera_xyz[rows] @ matrix[:3, :3].T + matrix[:3, 3]
                rotation, center = (_numpy(value).astype(np.float64) for value in poses[obj_id])
                local = ((world-center) @ rotation).astype(np.float32)
                local = local[np.isfinite(local).all(1)]
                if len(local) > 1200:
                    local = local[np.linspace(0, len(local)-1, 1200, dtype=np.int64)]
        surfaces = state.setdefault('_recovery_measured_surfaces', {})
        surfaces[uid] = local.copy()
        for previous in list(surfaces):
            if previous not in state['_recovery_observation_uids']:
                del surfaces[previous]


def observation_anchor(owner, obj_id, current_uid):
    """Return ``dict(uid, pose, velocity_world)`` from causal real Cameras.

    Pose and velocity are torch tensors in the current world coordinates.
    Historical Camera observations are rebased before use. Predicted views can
    never become an anchor, including a recovery from the preceding frame.
    """
    state = owner.dynamic_objects.get(int(obj_id))
    if state is None:
        return None
    uids = set(map(int, state.get('_recovery_observation_uids', ())))
    uids.add(int(state.get('last_detected_frame', -1)))
    uids.add(int(state.get('_visual_observation_uid', -1)))
    observations = []
    for uid in sorted(uids):
        if uid < 0 or uid >= int(current_uid):
            continue
        camera = owner.viewpoints.get(uid)
        if camera is None:
            continue
        boxes = [box for box in (getattr(camera, 'dynamic_boxes3d', None) or [])
                 if int(box.get('id', -1)) == int(obj_id)
                 and not box.get('predicted', False) and not box.get(MARKER, False)
                 and box.get('_dynamic_pose_quality', {}).get('status', 'measured') == 'measured']
        # Retired training payloads release raw LiDAR and boxes. A recorded
        # real surface cache proves this UID's provenance even after clean();
        # the lightweight Camera pose still transports it through loop/BA.
        recorded_surface = uid in state.get('_recovery_measured_surfaces', {})
        if not boxes and not recorded_surface:
            continue
        owner._rebase_dynamic_view(camera)
        pose = (getattr(camera, 'dynamic_obj_poses', None) or {}).get(int(obj_id))
        if pose is None:
            continue
        rotation, center = (torch.as_tensor(value, device=owner.device, dtype=torch.float32)
                            .detach().clone() for value in pose)
        if (rotation.shape != (3, 3) or center.shape != (3,)
                or not bool(torch.isfinite(rotation).all() & torch.isfinite(center).all())):
            continue
        observations.append((uid, (rotation, center)))
    if not observations:
        return None
    uid, pose = observations[-1]
    velocity = state.get('velocity_world')
    if len(observations) >= 2:
        old_uid, old_pose = observations[-2]
        velocity = (pose[1]-old_pose[1]) / float(uid-old_uid)
    if velocity is not None:
        velocity = torch.as_tensor(velocity, device=owner.device, dtype=torch.float32).detach().clone()
        maximum = float(owner.config['Training'].get('dynamic_visual_max_translation_per_frame', 3.))
        if velocity.shape != (3,) or not bool(torch.isfinite(velocity).all()) or float(velocity.norm()) > maximum:
            velocity = None
    measured = state.get('_recovery_measured_surfaces', {}).get(uid)
    if measured is not None:
        measured = np.asarray(measured, np.float64).reshape(-1, 3)
        measured = measured[np.isfinite(measured).all(1)]
    return dict(uid=uid, pose=pose, velocity_world=velocity, measured_local_points=measured)


def _visible_scan(camera):
    """Nearest current measured returns; no depth interpolation or RGB fill."""
    raw = _numpy(getattr(camera, 'lidar', None))
    extrinsic = _numpy(getattr(camera, 'lidar_extrinsic', None))
    if raw.ndim != 2 or raw.shape[1] < 3 or extrinsic.shape != (4, 4):
        return None
    if not np.isfinite(extrinsic).all():
        return None
    xyz = np.asarray(raw[:, :3], np.float64)
    points = xyz @ extrinsic[:3, :3].T + extrinsic[:3, 3]
    with np.errstate(divide='ignore', invalid='ignore'):
        uv = np.c_[camera.fx*points[:, 0]/points[:, 2]+camera.cx,
                   camera.fy*points[:, 1]/points[:, 2]+camera.cy]
    pixels = np.rint(np.nan_to_num(uv, nan=-1e8, posinf=-1e8, neginf=-1e8)).astype(np.int64)
    height, width = int(camera.image_height), int(camera.image_width)
    valid = (np.isfinite(points).all(1) & np.isfinite(uv).all(1) & (points[:, 2] > .1)
             & (pixels[:, 0] >= 0) & (pixels[:, 0] < width)
             & (pixels[:, 1] >= 0) & (pixels[:, 1] < height))
    rows = np.flatnonzero(valid)
    zbuffer = np.full(height*width, np.inf)
    flat = pixels[rows, 1]*width+pixels[rows, 0]
    np.minimum.at(zbuffer, flat, points[rows, 2])
    rows = rows[points[rows, 2] <= zbuffer[flat]+.1]
    return xyz, points, pixels, rows


def _whole_surface_support(owner, camera, model, rotation, center, world, rows, pixels, gate):
    """A tiny current patch cannot authorize rendering a complete old body.

    Both directions use physical raw surfaces. In particular, the visible
    render, alpha and synthetic Gaussian population cannot certify recovery.
    Reserved returns of other current objects were removed before this call.
    """
    import cv2
    from scipy.spatial import cKDTree
    height, width = int(camera.image_height), int(camera.image_width)
    rigid_world = model @ _numpy(rotation).T+_numpy(center)
    projected = _numpy(owner._world_to_camera_points(torch.as_tensor(
        rigid_world, device=owner.device, dtype=torch.float32), camera)).astype(np.float64)
    valid = np.isfinite(projected).all(1) & (projected[:, 2] > .1)
    with np.errstate(divide='ignore', invalid='ignore'):
        uv = np.c_[camera.fx*projected[:, 0]/projected[:, 2]+camera.cx,
                   camera.fy*projected[:, 1]/projected[:, 2]+camera.cy]
    valid &= (np.isfinite(uv).all(1) & (uv[:, 0] >= 0) & (uv[:, 0] < width)
              & (uv[:, 1] >= 0) & (uv[:, 1] < height))
    visible = np.flatnonzero(valid)
    info = dict(projected_physical_points=len(visible), current_raw_points=len(rows))
    if len(visible) < 6:
        return False, 'insufficient_projected_physical_surface', info
    distance = cKDTree(world[rows]).query(rigid_world[visible], k=1)[0]
    fraction = float(np.mean(distance <= gate))
    model_mask = np.zeros((height, width), np.uint8)
    support_mask = np.zeros_like(model_mask)
    model_uv = np.rint(uv[visible]).astype(np.int32)
    model_uv[:, 0] = np.clip(model_uv[:, 0], 0, width-1)
    model_uv[:, 1] = np.clip(model_uv[:, 1], 0, height-1)
    cv2.fillConvexPoly(model_mask, cv2.convexHull(model_uv), 1)
    cv2.fillConvexPoly(support_mask, cv2.convexHull(pixels[rows].astype(np.int32)), 1)
    model_area = int(model_mask.sum())
    overlap = int(np.count_nonzero(model_mask & support_mask))
    area_fraction = float(overlap/max(1, model_area))
    cfg = owner.config.get('Training', {})
    minimum = min(1., max(0., float(cfg.get('dynamic_recovery_min_surface_fraction', .2))))
    minimum_area = min(1., max(0., float(cfg.get('dynamic_recovery_min_footprint_fraction', .15))))
    info.update(supported_physical_fraction=fraction, physical_footprint_pixels=model_area,
                measured_hull_overlap_pixels=overlap, measured_footprint_fraction=area_fraction,
                minimum_surface_fraction=minimum, minimum_footprint_fraction=minimum_area)
    if fraction < minimum:
        return False, 'insufficient_whole_surface_raw_support', info
    if area_fraction < minimum_area:
        return False, 'insufficient_whole_surface_footprint', info
    return True, 'supported_whole_surface', info


def predict_missing(owner, camera, active_obj_ids, observed_boxes=None):
    """Recover a bounded existing pose only when today's raw surface supports it."""
    cfg = owner.config.get('Training', {})
    if not cfg.get('use_dynamic_object_prediction', False):
        return []
    scan = _visible_scan(camera)
    if scan is None:
        return []
    xyz, camera_xyz, pixels, visible = scan
    uid = int(camera.uid)
    minimum = max(3, int(cfg.get('dynamic_object_prediction_min_lidar_points', 20)))
    horizon = max(0, int(cfg.get('dynamic_object_prediction_max_missed', 5)))
    gate = float(cfg.get('dynamic_object_prediction_lidar_gate', .6))
    maximum_shift = max(0., float(cfg.get('dynamic_object_icp_previous_max_center_shift', 6.)))
    stats = dict(uid=uid, recovered_object_ids=[], rejected_objects={}, raw_support={},
                 support_quality={}, synthetic_points_created=0)
    camera._dynamic_observation_recovery_stats = stats
    if not np.isfinite(gate) or gate <= 0:
        return []
    used = set()
    observed = (observed_boxes if observed_boxes is not None else
                (getattr(camera, 'dynamic_boxes3d', None) or []))
    owned_pixels = np.zeros((int(camera.image_height), int(camera.image_width)), bool)
    from main.dynamic.sam2_geometry import unpack_instance_mask
    for box in observed:
        used.update(map(int, box.get('point_indices', ())))
        if (box.get('predicted', False) or box.get(MARKER, False)
                or box.get('_dynamic_pose_quality', {}).get('status', 'measured') != 'measured'):
            continue
        mask = unpack_instance_mask(box, shape=owned_pixels.shape, uid=uid)
        if mask is not None:
            owned_pixels |= mask
    visible = visible[~np.isin(visible, list(used))]
    # Instance ownership covers all measured rays inside a current accepted
    # foreground, including returns its completion budget did not select.
    # They cannot simultaneously resurrect a departed object's body.
    visible = visible[~owned_pixels[pixels[visible, 1], pixels[visible, 0]]]
    c2w = _numpy(owner._camera_to_world_matrix(camera)).astype(np.float64)
    if c2w.shape != (4, 4) or not np.isfinite(c2w).all():
        return []
    world = camera_xyz @ c2w[:3, :3].T + c2w[:3, 3]
    recovered = []
    from scipy.spatial import cKDTree
    for obj_id in sorted(owner.dynamic_objects):
        obj_id = int(obj_id)
        if obj_id in active_obj_ids:
            continue
        def reject(reason):
            stats['rejected_objects'][obj_id] = reason
        anchor = observation_anchor(owner, obj_id, uid)
        if anchor is None:
            reject('no_causal_real_observation'); continue
        age = uid-int(anchor['uid'])
        if not 0 < age <= horizon:
            reject('real_observation_expired'); continue
        measured = anchor.get('measured_local_points')
        if measured is None or len(measured) < minimum:
            reject('insufficient_visible_original_anchor_surface'); continue
        measured_tree = cKDTree(measured)
        rotation, center = (value.detach().clone() for value in anchor['pose'])
        velocity = anchor['velocity_world']
        if velocity is not None:
            shift = velocity*age
            if float(shift.norm()) > maximum_shift:
                reject('prediction_displacement_limit'); continue
            center += shift
        center_cam = owner._world_to_camera_points(center[None], camera)[0]
        if (not bool(torch.isfinite(center_cam).all())
                or float(center_cam[2]) <= float(cfg.get('dynamic_object_prediction_stop_z', .1))
                or float(center_cam.norm()) > float(cfg.get('dynamic_object_prediction_max_range', 80.))):
            reject('out_of_view_or_range'); continue
        model = owner._dynamic_object_local_points(obj_id)
        if model is None:
            reject('missing_model'); continue
        model = np.asarray(_numpy(model), np.float64).reshape(-1, 3)
        model = model[np.isfinite(model).all(1)]
        if len(model) < minimum:
            reject('insufficient_model'); continue
        # Work in local coordinates; float32 world-space cdist can erase small
        # distances at KITTI's large world translations.
        local = (world-_numpy(center)) @ _numpy(rotation)
        rows = visible[~np.isin(visible, list(used))]
        if cfg.get('dynamic_filter_ground_points', True):
            margin = max(0., float(cfg.get('dynamic_lidar_ground_filter_margin', .25)))
            rows = rows[local[rows, 2] > model[:, 2].min()+margin]
        if len(rows) < minimum:
            reject('insufficient_visible_raw_support'); continue
        distance = cKDTree(model).query(local[rows], k=1)[0]
        measured_distance = measured_tree.query(local[rows], k=1)[0]
        rows = rows[(distance <= gate) & (measured_distance <= gate)]
        if len(rows) < minimum:
            reject('insufficient_near_surface_support'); continue
        target = torch.as_tensor(world[rows], device=owner.device, dtype=torch.float32)
        fitted = owner._dynamic_icp_pose_world(obj_id, target, rotation, center)
        method = 'measured_supported_bounded_prior'
        if fitted is not None:
            fit_rotation, fit_center = (torch.as_tensor(value, device=owner.device, dtype=torch.float32)
                                         .detach().clone() for value in fitted)
            cosine = ((torch.trace(fit_rotation @ rotation.T)-1)*.5).clamp(-1, 1)
            angle = float(torch.rad2deg(torch.acos(cosine)))
            if (bool(torch.isfinite(fit_rotation).all() & torch.isfinite(fit_center).all())
                    and float((fit_center-center).norm()) <= gate
                    and angle <= float(cfg.get('dynamic_visual_max_icp_rotation_degrees', 5.))):
                rotation, center, method = fit_rotation, fit_center, 'current_raw_surface_icp'
        local = (world[rows]-_numpy(center)) @ _numpy(rotation)
        distance = cKDTree(model).query(local, k=1)[0]
        measured_distance = measured_tree.query(local, k=1)[0]
        keep = (distance <= gate) & (measured_distance <= gate)
        rows, distance, measured_distance = rows[keep], distance[keep], measured_distance[keep]
        footprint = pixels[rows]
        if (len(rows) < minimum or len(np.unique(footprint, axis=0)) < 6
                or np.any(np.ptp(footprint, axis=0) < 2)):
            reject('insufficient_independent_visible_support'); continue
        if method != 'current_raw_surface_icp' and float(np.median(distance)) > gate*.5:
            reject('weak_prior_surface_support'); continue
        supported, reason, quality = _whole_surface_support(
            owner, camera, model, rotation, center, world, rows, pixels, gate)
        stats['support_quality'][obj_id] = quality
        if not supported:
            reject(reason); continue
        pose = (rotation, center)
        box = owner._make_dynamic_box_from_lidar_points(
            xyz[rows], rows, obj_id, predicted=True, pose_world=pose)
        if box is None:
            reject('invalid_recovered_box'); continue
        box.update({MARKER: True, 'recovery_anchor_uid': int(anchor['uid']),
                    'recovery_age_frames': age, 'recovery_method': method})
        from main.dynamic.dynamic_pose_quality import publish
        publish(camera, box, obj_id, dict(status='predicted', current_uid=uid,
            reason='current_raw_supported_recovery', anchor_uid=int(anchor['uid']),
            age_frames=age))
        # These few measured pixels are useful for static exclusion. They never
        # become the old expanded 3D rectangle or an unverified SAM silhouette.
        import cv2
        mask = np.zeros((int(camera.image_height), int(camera.image_width)), np.uint8)
        mask[footprint[:, 1], footprint[:, 0]] = 1
        mask = cv2.dilate(mask, np.ones((3, 3), np.uint8)).astype(bool)
        from main.dynamic.sam2_geometry import pack_instance_mask
        box.update(pack_instance_mask(mask, uid))
        recovered.append(box)
        used.update(map(int, rows))
        stats['recovered_object_ids'].append(obj_id)
        stats['raw_support'][obj_id] = dict(points=len(rows), pixels=int(mask.sum()),
            median_surface_distance_m=float(np.median(distance)), method=method,
            visible_original_anchor_points=len(measured),
            median_measured_surface_distance_m=float(np.median(measured_distance)),
            anchor_uid=int(anchor['uid']), age_frames=age)
        stats['raw_support'][obj_id].update(quality)
    return recovered


def recover_nonkeyframe(owner, camera, boxes, poses):
    """Apply the same measured recovery before either ordinary-frame ACK."""
    if not enabled(owner):
        return boxes, poses
    for box in predict_missing(owner, camera, set(poses), observed_boxes=boxes):
        boxes.append(box)
        poses[int(box['id'])] = tuple(value.detach().clone() for value in box['pose_world'])
    return boxes, poses
