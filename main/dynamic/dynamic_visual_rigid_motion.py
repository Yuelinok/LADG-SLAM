"""Fit observable road-object turns from independent measured 3D matches.

The caller supplies the same forward/backward image tracks and real LiDAR
correspondences used by the translation prior.  This module creates no depth,
changes no object coordinates, and returns None when yaw has too little
independent support.  The existing translation prior remains the fallback.
"""
import math

import numpy as np


def _numpy(value):
    if hasattr(value, 'detach'):
        value = value.detach().cpu().numpy()
    return np.asarray(value, dtype=np.float64)


def _basis(up):
    up = up / np.linalg.norm(up)
    seed = np.eye(3)[int(np.argmin(np.abs(up)))]
    horizontal = seed-up*np.dot(seed, up)
    horizontal /= np.linalg.norm(horizontal)
    return np.column_stack((horizontal, np.cross(up, horizontal), up))


def _fit(source, target):
    a, b = source.mean(0), target.mean(0)
    source, target = source-a, target-b
    cosine = float(np.sum(source[:, :2]*target[:, :2]))
    sine = float(np.sum(source[:, 0]*target[:, 1]-source[:, 1]*target[:, 0]))
    if math.hypot(cosine, sine) <= 1e-10:
        return None
    angle = math.atan2(sine, cosine)
    cosine, sine = math.cos(angle), math.sin(angle)
    rotation = np.array(((cosine, -sine, 0.), (sine, cosine, 0.), (0., 0., 1.)))
    return rotation, b-a@rotation.T, angle


def current_motion_is_validated(camera, obj_id, pose, cfg):
    """Whether this pose already follows a current, checked visual motion prior.

    Keyframe lifecycle smoothing must not blend a continuous observation back
    toward the object's last *keyframe* pose.  Stale metadata, unavailable
    image/depth evidence, and expired predictions keep the old smoothing path.
    """
    try:
        uid = int(camera.uid)
        stats = (getattr(camera, '_dynamic_visual_motion_stats', None) or {}).get(int(obj_id), {})
        previous = int(stats.get('previous_uid', -1))
        if (int(stats.get('current_uid', -1)) != uid or previous < 0
                or not 0 < uid-previous <= max(1, int(cfg.get('dynamic_visual_max_frame_gap', 3)))):
            return False
        if stats.get('status') == 'accepted':
            if stats.get('reason') not in ('independent_measured_flow_translation',
                                            'independent_measured_flow_upright'):
                return False
        elif stats.get('status') == 'predicted':
            anchor = int(stats.get('trusted_anchor_uid', -1))
            age = uid-anchor
            if (stats.get('reason') != 'bounded_recent_measured_velocity_prediction'
                    or anchor < 0 or age != int(stats.get('prediction_frames', -1))
                    or not 0 < age <= max(1, int(cfg.get('dynamic_visual_max_prediction_frames', 3)))):
                return False
        else:
            return False
        signature = tuple((id(value), getattr(value, '_version', 0))
                          for value in (camera.R, camera.T))
        cached = (getattr(camera, '_dynamic_visual_pose_cache', None) or {}).get(int(obj_id))
        if cached is None or cached[0] != signature:
            return False
        rotation, center = map(_numpy, pose)
        return bool(rotation.shape == (3, 3) and center.shape == (3,)
                    and np.isfinite(rotation).all() and np.isfinite(center).all()
                    and np.allclose(rotation.T@rotation, np.eye(3), atol=1e-3, rtol=1e-3)
                    and np.linalg.det(rotation) > 0
                    and np.allclose(rotation, cached[1], atol=1e-5, rtol=1e-5)
                    and np.allclose(center, cached[2], atol=1e-5, rtol=1e-5))
    except (ValueError, TypeError, IndexError, AttributeError):
        return False


def measured_upright_motion(source_world, target_world, source_uv, previous_pose,
                            cfg, *, frame_gap, dt_s, diagnostics=None):
    """Return canonical->world pose after a supported yaw+translation update.

    Rotation is about the object's established world up axis.  Its canonical
    origin is transported by the *same* rigid transform as the matched LiDAR
    surface; using the surface's centroid as the new object origin is invalid.
    A deterministic robust fit must explain most independent matches and
    improve on translation over the identical inliers before yaw is used.
    """
    stats = diagnostics if diagnostics is not None else {}
    stats.update(status='rejected', reason='invalid_inputs', synthetic_depth_created=False)
    try:
        source, target, uv = map(_numpy, (source_world, target_world, source_uv))
        rotation0, center0 = map(_numpy, previous_pose)
        if (source.ndim != 2 or source.shape[1:] != (3,) or target.shape != source.shape
                or uv.shape != (len(source), 2) or rotation0.shape != (3, 3)
                or center0.shape != (3,) or frame_gap <= 0 or not math.isfinite(dt_s) or dt_s <= 0
                or not all(np.isfinite(x).all() for x in (source, target, uv, rotation0, center0))
                or not np.allclose(rotation0.T@rotation0, np.eye(3), atol=1e-3, rtol=1e-3)
                or np.linalg.det(rotation0) <= 0):
            return None
        minimum = max(6, int(cfg.get('dynamic_visual_min_rotation_correspondences', 12)))
        # Repeated copies of one raw return do not constitute independent 3D
        # evidence, even if their image tracks differ slightly.
        _, source_first = np.unique(source, axis=0, return_index=True)
        _, target_first = np.unique(target, axis=0, return_index=True)
        rows = np.intersect1d(source_first, target_first)
        source, target, uv = source[rows], target[rows], uv[rows]
        stats['independent_correspondences'] = len(source)
        if len(source) < minimum:
            stats['reason'] = 'insufficient_independent_rotation_correspondences'
            return None
        basis = _basis(rotation0[:, 2])
        origin = source.mean(0)
        a, b = (source-origin)@basis, (target-origin)@basis
        radius = max(.01, min(float(cfg.get('dynamic_visual_max_inlier_residual', .25)),
                              float(cfg.get('dynamic_visual_rotation_inlier_radius', .12))))
        trials = min(128, max(8, int(cfg.get('dynamic_visual_rotation_ransac_trials', 64))))
        rng = np.random.RandomState(31)
        best = None
        for trial in range(trials+1):
            selected = np.arange(len(a)) if trial == 0 else rng.choice(len(a), 3, replace=False)
            fitted = _fit(a[selected], b[selected])
            if fitted is None:
                continue
            rotation, translation, _ = fitted
            residual = np.linalg.norm(a@rotation.T+translation-b, axis=1)
            mask = residual <= radius
            score = (int(mask.sum()), -float(np.median(residual[mask])) if mask.any() else -math.inf)
            if best is None or score > best[0]:
                best = score, mask
        if best is None or best[0][0] < minimum:
            stats['reason'] = 'insufficient_rigid_consensus'
            return None
        mask = best[1]
        # Refit once on the consensus, then evaluate every independent match.
        fitted = _fit(a[mask], b[mask])
        if fitted is None:
            stats['reason'] = 'unobservable_yaw'
            return None
        rotation, translation, angle = fitted
        residual = np.linalg.norm(a@rotation.T+translation-b, axis=1)
        mask = residual <= radius
        fraction = float(mask.mean())
        stats.update(inlier_count=int(mask.sum()), inlier_fraction=fraction,
                     inlier_radius_m=radius, yaw_degrees=math.degrees(angle))
        if (int(mask.sum()) < minimum
                or fraction < float(cfg.get('dynamic_visual_min_rotation_inlier_fraction', .75))):
            stats['reason'] = 'insufficient_rigid_consensus'
            return None
        fitted = _fit(a[mask], b[mask])
        if fitted is None:
            stats['reason'] = 'unobservable_yaw'
            return None
        rotation, translation, angle = fitted
        # A refit can move borderline matches outside the radius.  All gates
        # and reported support must describe this final returned transform,
        # never the consensus mask of its preceding hypothesis.
        residual = np.linalg.norm(a@rotation.T+translation-b, axis=1)
        mask = residual <= radius
        fraction = float(mask.mean())
        stats.update(inlier_count=int(mask.sum()), inlier_fraction=fraction)
        if (int(mask.sum()) < minimum
                or fraction < float(cfg.get('dynamic_visual_min_rotation_inlier_fraction', .75))):
            stats['reason'] = 'insufficient_final_rigid_consensus'
            return None
        yaw = math.degrees(angle)
        stats['yaw_degrees'] = yaw
        bound = min(float(cfg.get('dynamic_visual_max_rotation_degrees_per_frame', 6.))*frame_gap,
                    float(cfg.get('dynamic_visual_max_rotation_degrees_per_second', 60.))*dt_s)
        stats['rotation_bound_degrees'] = bound
        if not math.isfinite(bound) or bound <= 0 or abs(yaw) > bound:
            stats['reason'] = 'rotation_exceeds_motion_bound'
            return None
        span = np.ptp(a[mask, :2], axis=0)
        horizontal_rms = float(np.sqrt(np.mean(np.sum(
            (a[mask, :2]-a[mask, :2].mean(0))**2, axis=1))))
        uv_span = np.ptp(uv[mask], axis=0)
        stats.update(horizontal_span_m=span.tolist(), horizontal_rms_m=horizontal_rms,
                     source_inlier_uv_span_px=uv_span.tolist())
        if (float(span.max()) < float(cfg.get('dynamic_visual_rotation_min_span_m', 1.2))
                or horizontal_rms < float(cfg.get('dynamic_visual_rotation_min_rms_m', .35))
                or float(uv_span.max()) < 16. or float(uv_span.min()) < 6.):
            stats['reason'] = 'insufficient_rotation_support_span'
            return None
        rigid_residual = np.linalg.norm(a[mask]@rotation.T+translation-b[mask], axis=1)
        delta = b[mask]-a[mask]
        translation_residual = np.linalg.norm(delta-np.median(delta, axis=0), axis=1)
        rigid_rmse = float(np.sqrt(np.mean(rigid_residual**2)))
        translation_rmse = float(np.sqrt(np.mean(translation_residual**2)))
        median = float(np.median(rigid_residual))
        mad = float(np.median(np.abs(rigid_residual-median)))
        stats.update(rigid_rmse_m=rigid_rmse, translation_rmse_same_inliers_m=translation_rmse,
                     rmse_improvement_m=translation_rmse-rigid_rmse,
                     median_residual_m=median, mad_m=mad)
        if (median > float(cfg.get('dynamic_visual_max_median_residual', .12))
                or mad > float(cfg.get('dynamic_visual_max_mad', .08))):
            stats['reason'] = 'inconsistent_rigid_measurements'
            return None
        if (abs(yaw) < float(cfg.get('dynamic_visual_min_observable_rotation_degrees', .5))
                or translation_rmse-rigid_rmse < float(cfg.get('dynamic_visual_rotation_min_rmse_improvement', .008))
                or rigid_rmse > translation_rmse*float(cfg.get('dynamic_visual_rotation_max_rmse_ratio', .92))):
            stats['reason'] = 'rotation_does_not_improve_translation'
            return None
        delta_rotation = basis@rotation@basis.T
        rotation1 = delta_rotation@rotation0
        center1 = origin+((center0-origin)@basis@rotation.T+translation)@basis.T
        shift = center1-center0
        if (not np.isfinite(rotation1).all() or not np.isfinite(center1).all()
                or np.linalg.norm(shift) > float(cfg.get('dynamic_visual_max_translation_per_frame', 3.))*frame_gap):
            stats['reason'] = 'translation_exceeds_motion_bound'
            return None
        stats.update(status='accepted', reason='independent_measured_upright_motion',
                     delta_world=shift.tolist(), delta_rotation_world=delta_rotation.tolist())
        return rotation1, center1
    except (ValueError, TypeError, np.linalg.LinAlgError):
        return None
