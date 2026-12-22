"""Final current-observation admission, independent of detector ID ownership.

A source ID is an association hint, never evidence of a measured rigid pose.
Only admitted measurements advance the real-observation anchor. Short visual
predictions keep the existing render-only contract and cannot authorize learning.
"""
import numpy as np
import torch


FIELD = '_dynamic_pose_quality'
STATS = '_dynamic_pose_quality_stats'


def _numpy(value):
    if hasattr(value, 'detach'):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def _anchor(owner, camera, obj_id):
    state = owner.dynamic_objects.get(int(obj_id), {})
    uid = int(state.get('_quality_observation_uid',
                        state.get('last_detected_frame', -1)))
    pose = state.get('_quality_observation_pose',
                     state.get('last_detected_pose', state.get('last_pose')))
    previous = owner.viewpoints.get(uid)
    if previous is not None and uid < int(camera.uid):
        rebase = getattr(owner, '_rebase_dynamic_view', None)
        if rebase is not None:
            rebase(previous)
        pose = (getattr(previous, 'dynamic_obj_poses', None) or {}).get(int(obj_id), pose)
    return uid, pose


def publish(camera, box, obj_id, quality):
    box[FIELD] = dict(quality)
    stats = getattr(camera, STATS, None)
    if stats is None:
        stats = {}
        setattr(camera, STATS, stats)
    stats[int(obj_id)] = dict(quality)
    if quality['status'] == 'predicted':
        box['predicted'] = True
        box['_observation_recovery_render_only'] = True


def measured_speed_supported(owner, camera, obj_id, box, pose, previous, anchor_uid, stats):
    """Beyond the ordinary displacement limit, require measured motion and surface agreement."""
    state = owner.dynamic_objects[int(obj_id)]
    reference = state.get('_motion_consistency_reference')
    anchor = owner.viewpoints.get(anchor_uid)
    gap = int(camera.uid) - anchor_uid
    if (not reference or reference['uid'] != anchor_uid or reference['count'] < 3
            or not 1 <= gap <= 5 or anchor is None or box.get('predicted', False)):
        return False
    now, then = getattr(camera, 'timestamp', None), getattr(anchor, 'timestamp', None)
    if now is None or then is None:
        return False
    dt = float(now) - float(then)
    prior_dt = state.get('_quality_dt_per_frame')
    if prior_dt is None or not 0. < dt < 1. or not .01 < prior_dt < .5:
        return False
    velocity = np.asarray(reference['velocity_local']) @ _numpy(previous[0]).T / prior_dt
    translation = _numpy(pose[1]) - _numpy(previous[1])
    innovation = np.linalg.norm(translation - velocity*dt)
    if (not np.isfinite(innovation) or np.linalg.norm(translation) / dt > 55.
            or innovation > .65 + .1*gap):
        return False
    from main.dynamic.dynamic_visual_motion import _measurements
    if getattr(camera, 'lidar', None) is None or getattr(camera, 'lidar_extrinsic', None) is None:
        return False
    _, world, _ = _measurements(camera, box, original=True)
    model = owner._dynamic_object_local_points(obj_id)
    if len(world) < 6 or model is None or len(model) < 6:
        return False
    from scipy.spatial import cKDTree
    local = (world-_numpy(pose[1])) @ _numpy(pose[0])
    distances = cKDTree(_numpy(model)).query(local)[0]
    gate = float(owner.config['Training'].get('dynamic_pose_fallback_surface_distance', .3))
    support = int((distances <= gate).sum())
    if support < max(6, .35*len(world)):
        return False
    stats.update(speed_anchor_dt_s=dt, measured_velocity_innovation_m=float(innovation),
                 observed_surface_inliers=support, current_speed_mps=float(np.linalg.norm(translation)/dt))
    return True


def admit(owner, camera, box, obj_id, pose, icp_pose=None, visual_stats=None):
    """Accept a measured pose, mark a bounded prediction, or return ``None``.

    Independent visual motion and valid ICP remain first-class measurements.
    A centroid-only fallback additionally needs actual canonical-surface support
    and a small innovation around the last measured velocity. The same finite,
    rigid and displacement checks apply to known and newly relinked sources.
    """
    cfg = owner.config.get('Training', {})
    uid = int(camera.uid)
    stats = dict(current_uid=uid, status='unavailable', reason='invalid_pose')
    def finish(status, reason):
        stats.update(status=status, reason=reason)
        publish(camera, box, obj_id, stats)
        return pose if status != 'unavailable' else None
    rotation, center = (torch.as_tensor(value, device=owner.device, dtype=torch.float32)
                        for value in pose)
    pose = rotation, center
    if (rotation.shape != (3, 3) or center.shape != (3,)
            or not bool(torch.isfinite(rotation).all() & torch.isfinite(center).all())
            or not torch.allclose(rotation.T @ rotation, torch.eye(3, device=rotation.device),
                                  atol=1e-3, rtol=1e-3)
            or float(torch.linalg.det(rotation)) <= 0):
        return finish('unavailable', 'invalid_rigid_pose')
    from main.dynamic.dynamic_object_association import original_points
    original = original_points(camera, box)
    stats['original_points'] = len(original)
    anchor_uid, previous = _anchor(owner, camera, obj_id)
    state = owner.dynamic_objects.get(int(obj_id), {})
    if previous is None:
        if len(original) < 3:
            return finish('unavailable', 'insufficient_original_birth_support')
        return finish('measured', 'first_measured_surface')
    gap = uid-anchor_uid
    if gap <= 0:
        # Repeated estimation of this exact observation is not a new arrival.
        previous_quality = getattr(camera, STATS, {}).get(int(obj_id))
        if previous_quality is not None:
            publish(camera, box, obj_id, previous_quality)
            return pose if previous_quality['status'] != 'unavailable' else None
        return finish('unavailable', 'noncausal_observation')
    previous_center = torch.as_tensor(previous[1], device=center.device, dtype=center.dtype)
    displacement = float((center-previous_center).norm())
    maximum = max(.01, float(cfg.get('dynamic_visual_max_translation_per_frame', 3.)))
    stats.update(anchor_uid=anchor_uid, age_frames=gap, displacement_m=displacement,
                 maximum_displacement_m=maximum*gap)
    if displacement > maximum*gap+1e-4:
        if (not cfg.get('dynamic_measured_continuation', False)
                or (icp_pose is None and (visual_stats or {}).get('status') != 'accepted')
                or not measured_speed_supported(owner, camera, obj_id, box, pose, previous, anchor_uid, stats)):
            return finish('unavailable', 'translation_exceeds_motion_bound')
    visual = visual_stats or {}
    current_visual = int(visual.get('current_uid', -1)) == uid
    previous_visual_uid = int(visual.get('previous_uid', -1))
    causal_visual = (current_visual and previous_visual_uid >= 0
        and 0 < uid-previous_visual_uid <= max(1, int(cfg.get('dynamic_visual_max_frame_gap', 3))))
    if (causal_visual and visual.get('status') == 'accepted'
            and visual.get('reason') in ('independent_measured_flow_translation',
                                         'independent_measured_flow_upright')
            and not visual.get('synthetic_depth_created', False)):
        return finish('measured', 'independent_current_visual_motion')
    if visual.get('status') == 'predicted':
        from main.dynamic.dynamic_visual_motion import _trusted_motion
        trusted = _trusted_motion(owner, obj_id)
        trusted_uid = int(visual.get('trusted_anchor_uid', -1))
        age = uid-trusted_uid
        horizon = max(1, int(cfg.get('dynamic_visual_max_prediction_frames', 3)))
        if (not causal_visual or visual.get('reason') != 'bounded_recent_measured_velocity_prediction'
                or trusted_uid < 0 or age != int(visual.get('prediction_frames', -1))
                or not 0 < age <= horizon or trusted is None
                or trusted['uid'] != trusted_uid or trusted['count'] < 2
                or visual.get('independent_current_measurement', False)):
            return finish('unavailable', 'expired_or_unverified_visual_prediction')
        # Agreement with an expired extrapolation cannot create a new measured
        # clock. Its original trusted anchor, not the last predicted Camera,
        # sets both age and displacement limits.
        prediction_distance = float(np.linalg.norm(_numpy(center)-trusted['pose'][1]))
        if (not np.isfinite(prediction_distance)
                or prediction_distance > float(cfg.get('dynamic_visual_max_prediction_distance', 6.))):
            return finish('unavailable', 'visual_prediction_displacement_limit')
        stats.update(prediction_anchor_uid=trusted_uid, prediction_age_frames=age)
        return finish('predicted', 'bounded_visual_prediction')
    if icp_pose is not None:
        # A good partial-surface ICP score is not an independent motion clock:
        # planar overlap can fit an old pose after the vehicle has moved away.
        from main.dynamic.dynamic_motion_consistency import admit_motion_change, recent_motion
        if recent_motion(owner, camera, obj_id) is not None:
            previous_camera = owner.viewpoints.get(anchor_uid)
            previous_boxes = [] if previous_camera is None else [item for item in
                (getattr(previous_camera, 'dynamic_boxes3d', None) or [])
                if int(item.get('id', -1)) == int(obj_id) and not item.get('predicted', False)]
            velocity = (_numpy(center)-_numpy(previous_center))/max(1, gap)
            if not admit_motion_change(owner, camera, box, obj_id, pose, velocity,
                    gap, previous_camera, previous_boxes[0] if previous_boxes else {}, previous, stats):
                return finish('unavailable', 'icp_conflicts_with_recent_measured_motion')
        return finish('measured', 'current_surface_icp')
    if len(original) < 6:
        return finish('unavailable', 'insufficient_original_fallback_support')
    local = owner._dynamic_object_local_points(int(obj_id))
    if local is None or len(local) < 6:
        return finish('unavailable', 'missing_canonical_fallback_support')
    extrinsic = getattr(camera, 'lidar_extrinsic', None)
    if extrinsic is None:
        return finish('unavailable', 'missing_fallback_extrinsic')
    matrix = _numpy(owner._camera_to_world_matrix(camera)) @ _numpy(extrinsic)
    world = original @ matrix[:3, :3].T+matrix[:3, 3]
    current_local = (world-_numpy(center)) @ _numpy(rotation)
    from scipy.spatial import cKDTree
    distance = cKDTree(_numpy(local)).query(current_local, k=1)[0]
    tolerance = max(.01, float(cfg.get('dynamic_pose_fallback_surface_distance', .3)))
    fraction = float(np.mean(distance <= tolerance))
    stats.update(surface_fraction=fraction, median_surface_distance_m=float(np.median(distance)))
    minimum_fraction = min(1., max(0., float(cfg.get('dynamic_pose_fallback_min_surface_fraction',
                                                   cfg.get('dynamic_object_icp_min_fitness', .25)))))
    if np.count_nonzero(distance <= tolerance) < 6 or fraction < minimum_fraction:
        return finish('unavailable', 'unsupported_centroid_fallback')
    velocity = state.get('_quality_velocity_world', state.get('velocity_world'))
    if velocity is not None:
        # Store velocity in the anchor's local frame so loop/BA transport rotates it.
        velocity_local = state.get('_quality_velocity_local')
        velocity = (torch.as_tensor(velocity_local, device=center.device) @
                    torch.as_tensor(previous[0], device=center.device).T
                    if velocity_local is not None else
                    torch.as_tensor(velocity, device=center.device, dtype=center.dtype))
        if velocity.shape != (3,) or not bool(torch.isfinite(velocity).all()):
            velocity = None
    predicted = previous_center if velocity is None else previous_center+velocity*gap
    innovation = float((center-predicted).norm())
    bound = max(.01, float(cfg.get('dynamic_pose_fallback_max_innovation',
                                  cfg.get('dynamic_object_icp_max_correspondence', 1.2))))
    stats.update(innovation_m=innovation, maximum_fallback_innovation_m=bound)
    if innovation > bound+1e-4:
        return finish('unavailable', 'centroid_conflicts_with_measured_motion')
    return finish('measured', 'supported_small_measured_translation')


def sparse_birth_translation(owner, camera, box, obj_id):
    """Register two adjacent, observed partial surfaces with translation only."""
    from main.dynamic.dynamic_visual_motion import _measurements
    from main.dynamic.sam2_geometry import unpack_instance_mask
    state = owner.dynamic_objects.get(int(obj_id), {})
    uid = int(camera.uid)
    if (state.get('hits') != 1 or box.get('predicted', False)
            or not owner._dynamic_box_source_track_ids(box).intersection(state.get('source_track_ids', ()))
            or getattr(camera, 'lidar', None) is None or getattr(camera, 'lidar_extrinsic', None) is None):
        return None
    anchor_uid, prior = _anchor(owner, camera, obj_id)
    source = state.get('_recovery_measured_surfaces', {}).get(anchor_uid)
    if prior is None or uid != anchor_uid + 1 or source is None or not 6 <= len(source) <= 96:
        return None
    # The range classifier and current RGB mask are independent evidence.
    # A touching silhouette border may exclude real range returns. Fit the
    # complete visible moving surface, then check current image support.
    mask = unpack_instance_mask(box, shape=(camera.image_height, camera.image_width), uid=uid)
    if mask is None:
        return None
    uv, target, _ = _measurements(camera, dict(box, sam2_mask_valid=False), original=True)
    pixels = np.rint(uv).astype(int)
    target_in_mask = mask[pixels[:, 1], pixels[:, 0]]
    if not 6 <= len(target) <= 96:
        return None
    rotation, center = map(_numpy, prior)
    source = np.asarray(source, np.float64) @ rotation.T + center
    # Distinguish a translation supported by reciprocal, distinct range
    # returns from a moving centroid caused by partial occlusion.
    tol = owner.config['Training'].get('dynamic_pose_fallback_surface_distance', .3)
    offsets = target[:, None] - source[None, :]
    centroid = target.mean(0) - source.mean(0)
    proposals = offsets[np.linalg.norm(offsets-centroid, axis=2) <= 2*tol]
    best = None
    for shift in proposals:
        squared = np.sum((offsets - shift)**2, axis=2)
        target_of_source = np.argmin(squared, axis=0)
        source_of_target = np.argmin(squared, axis=1)
        ds = squared[target_of_source, np.arange(len(source))]
        dt = squared[np.arange(len(target)), source_of_target]
        pairs = (source_of_target[target_of_source] == np.arange(len(source))) & (ds <= tol**2)
        count = int(pairs.sum())
        mask_pairs = int(np.sum(target_in_mask[target_of_source[pairs]]))
        if count < 6 or mask_pairs < max(3, int(np.ceil(count*.35))):
            continue
        if min(np.mean(ds <= tol**2), np.mean(dt <= tol**2)) < .40:
            continue
        if np.linalg.norm(np.ptp(source[pairs], axis=0)) < .60:
            continue
        score = (count, -float(ds[pairs].mean()), -float(np.linalg.norm(shift-centroid)))
        if best is None or score > best[0]:
            best = score, np.median(offsets[target_of_source[pairs], np.flatnonzero(pairs)], axis=0)
    if best is None:
        return None
    return tuple(torch.as_tensor(v, device=owner.device, dtype=torch.float32)
                 for v in (rotation, center + best[1]))


def record(owner, camera, obj_id, pose, quality):
    """Advance only the independent measured clock; never consume lifecycle hits."""
    if quality.get('status') != 'measured':
        return
    state = owner.dynamic_objects.get(int(obj_id))
    if state is None:
        return
    uid = int(camera.uid)
    previous_uid, previous = _anchor(owner, camera, obj_id)
    if uid <= int(state.get('_quality_observation_uid', -1)):
        return
    if previous is not None and uid > previous_uid:
        velocity = (pose[1]-torch.as_tensor(previous[1], device=pose[1].device,
                                          dtype=pose[1].dtype))/(uid-previous_uid)
        if owner.config.get('Training', {}).get('dynamic_measured_continuation', False):
            now = getattr(camera, 'timestamp', None)
            then = getattr(owner.viewpoints.get(previous_uid), 'timestamp', None)
            state['_quality_dt_per_frame'] = ((float(now) - float(then))/(uid-previous_uid)
                                              if now is not None and then is not None else None)
        state['_quality_velocity_world'] = velocity.detach().clone()
        state['_quality_velocity_local'] = (velocity @ pose[0]).detach().clone()
        # Keep measurement validation current during long textureless/occluded
        # intervals. This is deliberately separate from visual prediction:
        # admitted ICP may refresh consistency, but never its render horizon.
        reference = state.get('_motion_consistency_reference')
        horizon = max(1, int(owner.config.get('Training', {}).get(
            'dynamic_visual_measurement_history_frames', 12)))
        count = (int(reference['count'])+1 if reference is not None
                 and 0 < uid-int(reference['uid']) <= horizon else 1)
        state['_motion_consistency_reference'] = dict(uid=uid, count=count,
            pose=tuple(value.detach().clone() for value in pose),
            velocity_local=state['_quality_velocity_local'].detach().cpu().tolist())
    state['_quality_observation_uid'] = uid
    state['_quality_observation_pose'] = tuple(value.detach().clone() for value in pose)
