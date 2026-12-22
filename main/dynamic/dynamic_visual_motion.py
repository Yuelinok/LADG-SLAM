"""Causal image motion anchored to independently measured LiDAR in both frames."""
import math

import cv2
import numpy as np


def _np(value):
    if hasattr(value, 'detach'):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def _gray(camera):
    value = getattr(camera, 'original_image', None)
    if value is None:
        raise ValueError('image_payload_unavailable')
    rgb = _np(value)
    if rgb.ndim != 3:
        raise ValueError('invalid_image_shape')
    if rgb.shape[0] == 3:
        rgb = rgb.transpose(1, 2, 0)
    if rgb.dtype != np.uint8:
        rgb = (np.clip(rgb, 0, 1)*255).astype(np.uint8)
    return cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2GRAY)


def _measurements(camera, box, original):
    raw = getattr(camera, 'lidar', None)
    extrinsic = getattr(camera, 'lidar_extrinsic', None)
    if raw is None or extrinsic is None:
        raise ValueError('raw_measurement_unavailable')
    raw, extrinsic = _np(raw), _np(extrinsic).astype(np.float64)
    key = 'motionbev_point_indices' if original and 'motionbev_point_indices' in box else 'point_indices'
    rows = np.asarray(box.get(key, ()), dtype=np.int64).reshape(-1)
    rows = np.unique(rows[(rows >= 0) & (rows < len(raw))])
    xyz = np.asarray(raw[rows, :3], dtype=np.float64)
    camera_points = xyz @ extrinsic[:3, :3].T + extrinsic[:3, 3]
    z = camera_points[:, 2]
    with np.errstate(divide='ignore', invalid='ignore'):
        uv = np.c_[camera.fx*camera_points[:, 0]/z+camera.cx,
                   camera.fy*camera_points[:, 1]/z+camera.cy]
    keep = (np.isfinite(camera_points).all(1) & np.isfinite(uv).all(1) & (z > .01)
            & (uv[:, 0] >= 0) & (uv[:, 0] < camera.image_width)
            & (uv[:, 1] >= 0) & (uv[:, 1] < camera.image_height))
    pixels = np.rint(np.nan_to_num(uv, nan=-1e8, posinf=-1e8, neginf=-1e8)).astype(np.int64)
    keep &= ((pixels[:, 0] >= 0) & (pixels[:, 0] < camera.image_width)
             & (pixels[:, 1] >= 0) & (pixels[:, 1] < camera.image_height))
    pixels[:, 0] = np.clip(pixels[:, 0], 0, camera.image_width-1)
    pixels[:, 1] = np.clip(pixels[:, 1], 0, camera.image_height-1)
    # Membership alone cannot establish visibility. Original seeds as well as
    # SAM-added returns must be nearest to this frame's full measured scan.
    all_camera = np.asarray(raw[:, :3], np.float64) @ extrinsic[:3, :3].T + extrinsic[:3, 3]
    with np.errstate(divide='ignore', invalid='ignore'):
        all_uv = np.c_[camera.fx*all_camera[:, 0]/all_camera[:, 2]+camera.cx,
                       camera.fy*all_camera[:, 1]/all_camera[:, 2]+camera.cy]
    all_pixels = np.rint(np.nan_to_num(all_uv, nan=-1e8, posinf=-1e8, neginf=-1e8)).astype(np.int64)
    visible = (np.isfinite(all_camera).all(1) & np.isfinite(all_uv).all(1) & (all_camera[:, 2] > .01)
        & (all_pixels[:, 0] >= 0) & (all_pixels[:, 0] < camera.image_width)
        & (all_pixels[:, 1] >= 0) & (all_pixels[:, 1] < camera.image_height))
    zbuffer = np.full(int(camera.image_height)*int(camera.image_width), np.inf, np.float64)
    np.minimum.at(zbuffer, all_pixels[visible, 1]*int(camera.image_width)+all_pixels[visible, 0],
                  all_camera[visible, 2])
    keep &= z <= zbuffer[pixels[:, 1]*int(camera.image_width)+pixels[:, 0]]+.1
    # An accepted mask belongs to this exact observation. Never use a stale
    # instance silhouette or a wide tracking rectangle for motion matches.
    from main.dynamic.sam2_geometry import unpack_instance_mask
    mask = unpack_instance_mask(box, shape=(int(camera.image_height), int(camera.image_width)),
                                uid=int(camera.uid))
    if mask is not None:
        keep &= mask[pixels[:, 1], pixels[:, 0]]
    world = (camera_points-_np(camera.T)) @ _np(camera.R)
    return uv[keep].astype(np.float32), world[keep], rows[keep]


def robust_translation(source_world, target_world, source_uv, cfg, diagnostics=None):
    """Translation only, with bounded MAD and independent measured matches."""
    stats = diagnostics if diagnostics is not None else {}
    minimum = max(3, int(cfg.get('dynamic_visual_min_correspondences', 6)))
    stats['unique_correspondences'] = len(source_world)
    if len(source_world) < minimum:
        stats['reason'] = 'insufficient_unique_3d_correspondences'
        return None
    delta = np.asarray(target_world, np.float64)-np.asarray(source_world, np.float64)
    median = np.median(delta, axis=0)
    residual = np.linalg.norm(delta-median, axis=1)
    median_residual = float(np.median(residual))
    mad = float(np.median(np.abs(residual-median_residual)))
    cap = max(.01, float(cfg.get('dynamic_visual_max_inlier_residual', .25)))
    radius = min(cap, max(.08, median_residual+3*1.4826*mad))
    inliers = residual <= radius
    fraction = float(inliers.mean())
    stats.update(median_residual_m=median_residual, mad_m=mad,
                 inlier_radius_m=radius, inlier_count=int(inliers.sum()), inlier_fraction=fraction)
    if (int(inliers.sum()) < minimum or fraction < float(cfg.get('dynamic_visual_min_inlier_fraction', .75))
            or median_residual > float(cfg.get('dynamic_visual_max_median_residual', .12))
            or mad > float(cfg.get('dynamic_visual_max_mad', .08))):
        stats['reason'] = 'inconsistent_measured_translation'
        return None
    span = np.ptp(source_uv[inliers], axis=0)
    stats['source_inlier_uv_span_px'] = span.tolist()
    if float(span.max()) < 8. or float(span.min()) < 4.:
        stats['reason'] = 'insufficient_image_support_span'
        return None
    translation = np.median(delta[inliers], axis=0)
    stats['delta_world'] = translation.tolist()
    return translation


def estimate_motion(previous, current, previous_box, current_box, previous_pose, cfg):
    stats = dict(status='rejected', reason='invalid_observation', previous_uid=int(previous.uid),
                 current_uid=int(current.uid), synthetic_depth_created=False,
                 source_membership='original_motionbev', target_membership='current_accepted_raw')
    gap = int(current.uid)-int(previous.uid)
    if int(previous_box.get('id', -1)) != int(current_box.get('id', -1)):
        stats['reason'] = 'different_object_identity'
        return None, stats
    if gap <= 0 or gap > max(1, int(cfg.get('dynamic_visual_max_frame_gap', 3))):
        stats['reason'] = 'noncausal_or_stale_previous_frame'
        return None, stats
    if (not math.isfinite(float(getattr(previous, 'timestamp', previous.uid)))
            or not math.isfinite(float(getattr(current, 'timestamp', current.uid)))
            or float(getattr(current, 'timestamp', current.uid)) <= float(getattr(previous, 'timestamp', previous.uid))):
        stats['reason'] = 'nonincreasing_timestamp'
        return None, stats
    try:
        gray0, gray1 = _gray(previous), _gray(current)
        if gray0.shape != gray1.shape:
            raise ValueError('image_shape_changed')
        source_uv, source_world, _ = _measurements(previous, previous_box, original=True)
        target_uv, target_world, _ = _measurements(current, current_box, original=False)
        stats.update(visible_source_points=len(source_uv), visible_target_points=len(target_uv))
        minimum_flow = max(6, int(cfg.get('dynamic_visual_min_flow_points', 12)))
        if len(source_uv) < minimum_flow or not len(target_uv):
            raise ValueError('insufficient_visible_measurements')
        cap = max(minimum_flow, int(cfg.get('dynamic_visual_max_source_points', 1024)))
        if len(source_uv) > cap:
            sample = np.linspace(0, len(source_uv)-1, cap, dtype=np.int64)
            source_uv, source_world = source_uv[sample], source_world[sample]
        options = dict(winSize=(31, 31), maxLevel=4,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 40, .001))
        p = source_uv[:, None]
        q, forward_status, error = cv2.calcOpticalFlowPyrLK(gray0, gray1, p, None, **options)
        if q is None:
            raise ValueError('no_forward_flow')
        back, backward_status, backward_error = cv2.calcOpticalFlowPyrLK(gray1, gray0, q, None, **options)
        if back is None:
            raise ValueError('no_backward_flow')
        flow = q[:, 0]
        fb = np.linalg.norm(back[:, 0]-source_uv, axis=1)
        valid = (forward_status.ravel().astype(bool) & backward_status.ravel().astype(bool)
            & np.isfinite(flow).all(1) & np.isfinite(back[:, 0]).all(1)
            & np.isfinite(error.ravel()) & np.isfinite(backward_error.ravel())
            & (fb < 1.) & (error.ravel() < 25.)
            & (flow[:, 0] >= 0) & (flow[:, 0] < current.image_width)
            & (flow[:, 1] >= 0) & (flow[:, 1] < current.image_height))
        reliable = int(valid.sum())
        stats['reliable_flow_points'] = reliable
        if reliable < minimum_flow:
            raise ValueError('insufficient_forward_backward_flow')
        from scipy.spatial import cKDTree
        distance, target_rows = cKDTree(target_uv).query(np.where(np.isfinite(flow), flow, -1e8), k=1)
        max_uv = min(3., max(.1, float(cfg.get('dynamic_visual_max_correspondence_px', 3.))))
        rows = np.flatnonzero(valid & (distance <= max_uv))
        # Multiple tracks landing on one raw return are one 3D measurement.
        order = rows[np.argsort(distance[rows], kind='stable')]
        _, first = np.unique(target_rows[order], return_index=True)
        rows = order[first]
        stats.update(raw_uv_matches=int(len(order)), unique_correspondences=int(len(rows)),
                     depth_match_fraction=float(len(rows)/reliable),
                     median_forward_backward_error_px=float(np.median(fb[valid])))
        # A small translation-only patch needs strong independent image
        # support. Larger measured 3D sets are judged by their inlier tests.
        if len(rows) < 12 and reliable < int(cfg.get('dynamic_visual_small_patch_min_flow_points', 80)):
            raise ValueError('insufficient_flow_for_small_3d_patch')
        if len(rows)/reliable < float(cfg.get('dynamic_visual_min_depth_match_fraction', .05)):
            raise ValueError('insufficient_measured_depth_support')
        delta = robust_translation(source_world[rows], target_world[target_rows[rows]],
                                   source_uv[rows], cfg, stats)
        if cfg.get('dynamic_visual_upright_rotation', False):
            from main.dynamic.dynamic_visual_rigid_motion import measured_upright_motion
            rigid_stats = {}
            rigid_pose = measured_upright_motion(
                source_world[rows], target_world[target_rows[rows]], source_uv[rows],
                previous_pose, cfg, frame_gap=gap,
                dt_s=float(getattr(current, 'timestamp', current.uid))
                     - float(getattr(previous, 'timestamp', previous.uid)),
                diagnostics=rigid_stats)
            stats['rigid_motion'] = rigid_stats
            if rigid_pose is not None:
                stats.update(status='accepted', reason='independent_measured_flow_upright',
                             delta_world=rigid_stats['delta_world'])
                return rigid_pose, stats
        if delta is None:
            return None, stats
        if np.linalg.norm(delta) > max(.01, float(cfg.get('dynamic_visual_max_translation_per_frame', 3.)))*gap:
            raise ValueError('translation_exceeds_motion_bound')
        rotation, center = (_np(value).astype(np.float64, copy=True) for value in previous_pose)
        if rotation.shape != (3, 3) or center.shape != (3,) or not np.isfinite(rotation).all() or not np.isfinite(center).all():
            raise ValueError('invalid_previous_object_pose')
        stats.update(status='accepted', reason='independent_measured_flow_translation')
        return (rotation, center+delta), stats
    except (ValueError, cv2.error) as error:
        stats['reason'] = str(error)
        return None, stats


def prior_for_observation(owner, camera, box, obj_id):
    cfg = owner.config.get('Training', {})
    state = owner.dynamic_objects[int(obj_id)]
    previous_uid = int(state.get('_visual_observation_uid', state.get('last_detected_frame', -1)))
    stats = dict(status='rejected', reason='previous_observation_unavailable',
                 previous_uid=previous_uid, current_uid=int(camera.uid), synthetic_depth_created=False)
    previous = owner.viewpoints.get(previous_uid)
    if previous is None or previous_uid >= int(camera.uid):
        return None, stats
    rebase = getattr(owner, '_rebase_dynamic_view', None)
    if rebase is not None:
        rebase(previous)
    pose = (getattr(previous, 'dynamic_obj_poses', None) or {}).get(int(obj_id))
    if pose is None:
        return None, stats
    candidates = [item for item in (getattr(previous, 'dynamic_boxes3d', ()) or ())
                  if int(item.get('id', -1)) == int(obj_id) and not item.get('predicted', False)]
    if not candidates:
        return None, stats
    prior, stats = estimate_motion(previous, camera, candidates[0], box, pose, cfg)
    trusted = _trusted_motion(owner, obj_id)
    horizon = max(1, int(cfg.get('dynamic_visual_max_prediction_frames', 3)))
    age = int(camera.uid)-int(trusted['uid']) if trusted is not None else horizon+1
    if prior is not None:
        # A prediction expiring does not erase measurement consistency. Fixed
        # shadows on a white moving vehicle can otherwise reseed zero velocity.
        from main.dynamic.dynamic_motion_consistency import admit_motion_change
        gap = int(camera.uid)-int(previous.uid)
        velocity = np.asarray(stats['delta_world'], np.float64)/gap
        if not admit_motion_change(owner, camera, box, obj_id, prior, velocity,
                                   gap, previous, candidates[0], pose, stats):
            stats.update(status='rejected', reason='conflicts_with_recent_measured_velocity')
            prior = None
    if trusted is not None and int(trusted['count']) >= 2 and 0 < age <= horizon:
        if prior is None:
            shift = trusted['velocity']*age
            distance = float(np.linalg.norm(shift))
            if distance <= float(cfg.get('dynamic_visual_max_prediction_distance', 6.)):
                stats.update(status='predicted', measured_reason=stats.get('reason'),
                    reason='bounded_recent_measured_velocity_prediction',
                    trusted_anchor_uid=int(trusted['uid']), prediction_frames=age,
                    predicted_delta_world=shift.tolist(), independent_current_measurement=False)
                return (trusted['pose'][0], trusted['pose'][1]+shift), stats
    return prior, stats


def _trusted_motion(owner, obj_id):
    state = owner.dynamic_objects[int(obj_id)]
    trusted = state.get('_visual_trusted_motion')
    if trusted is None:
        return None
    anchor = owner.viewpoints.get(int(trusted['uid']))
    pose = None
    if anchor is not None:
        rebase = getattr(owner, '_rebase_dynamic_view', None)
        if rebase is not None:
            rebase(anchor)
        pose = (getattr(anchor, 'dynamic_obj_poses', None) or {}).get(int(obj_id))
    if pose is None:
        pose = trusted['pose']
    pose = tuple(_np(value).astype(np.float64, copy=True) for value in pose)
    velocity = np.asarray(trusted['velocity_local'], np.float64) @ pose[0].T
    return dict(uid=int(trusted['uid']), count=int(trusted['count']), pose=pose, velocity=velocity)


def update_trusted_motion(owner, camera, obj_id, pose, stats):
    """Only independent accepted measurements can refresh the short predictor."""
    if stats.get('status') != 'accepted':
        return
    cfg = owner.config.get('Training', {})
    previous = _trusted_motion(owner, obj_id)
    gap = max(1, int(stats['current_uid'])-int(stats['previous_uid']))
    velocity = np.asarray(stats['delta_world'], np.float64)/gap
    count = 1
    horizon = max(1, int(cfg.get('dynamic_visual_max_prediction_frames', 3)))
    if previous is not None and 0 < int(camera.uid)-int(previous['uid']) <= horizon:
        bound = float(cfg.get('dynamic_visual_max_velocity_change_per_frame', .4))
        if float(np.linalg.norm(velocity-previous['velocity'])) <= bound*gap:
            count = int(previous['count'])+1
            velocity = .5*previous['velocity']+.5*velocity
    rotation, center = (_np(value).astype(np.float64, copy=True) for value in pose)
    owner.dynamic_objects[int(obj_id)]['_visual_trusted_motion'] = dict(uid=int(camera.uid),
        count=count, pose=(rotation, center), velocity_local=(velocity @ rotation).tolist())
    stats.update(trusted_measurement_count=count, trusted_velocity_world=velocity.tolist())


def choose_pose(prior, fitted, cfg, stats):
    if fitted is None:
        stats.update(icp_prior_fallback=True, icp_reason='icp_rejected')
        return prior
    rotation, center = (_np(value) for value in fitted)
    cosine = np.clip((np.trace(rotation @ prior[0].T)-1)*.5, -1., 1.)
    angle = math.degrees(math.acos(float(cosine)))
    shift = float(np.linalg.norm(center-prior[1]))
    fallback = (not np.isfinite(shift+angle) or shift > float(cfg.get('dynamic_visual_max_icp_center_deviation', .25))
                or angle > float(cfg.get('dynamic_visual_max_icp_rotation_degrees', 5.)))
    stats.update(icp_center_deviation_m=shift, icp_rotation_deviation_deg=angle,
                 icp_prior_fallback=bool(fallback), icp_reason='deviates_from_measured_visual_prior' if fallback else 'consistent')
    return prior if fallback else (rotation, center)
