"""Validate abrupt motion changes using more than a local image texture patch.

Shadows on a moving planar surface can provide a strong, stationary LK/3D
consensus. Keep a longer measurement clock than the short prediction clock,
and require independent whole-surface evidence before replacing that motion.
"""
import numpy as np


def recent_motion(owner, camera, obj_id):
    cfg = owner.config.get('Training', {})
    from main.dynamic.dynamic_visual_motion import _trusted_motion
    horizon = max(1, int(cfg.get('dynamic_visual_measurement_history_frames', 12)))
    references = [_trusted_motion(owner, obj_id)]
    measured = owner.dynamic_objects[int(obj_id)].get('_motion_consistency_reference')
    if measured is not None:
        anchor = owner.viewpoints.get(int(measured['uid']))
        if anchor is not None:
            rebase = getattr(owner, '_rebase_dynamic_view', None)
            if rebase is not None:
                rebase(anchor)
        pose = ((getattr(anchor, 'dynamic_obj_poses', None) or {}).get(int(obj_id))
                if anchor is not None else None)
        pose = measured['pose'] if pose is None else pose
        pose = tuple(_array(value).astype(np.float64, copy=True) for value in pose)
        references.append(dict(uid=int(measured['uid']), count=int(measured['count']),
            pose=pose, velocity=np.asarray(measured['velocity_local']) @ pose[0].T))
    references = [item for item in references if item is not None and item['count'] >= 2
                  and 0 < int(camera.uid)-item['uid'] <= horizon]
    return max(references, key=lambda item:item['uid']) if references else None


def _array(value):
    return value.detach().cpu().numpy() if hasattr(value, 'detach') else np.asarray(value)


def measured_icp_initializer(owner, camera, obj_id):
    """Seed registration from remembered motion, without authorizing a pose.

    The prediction render horizon stays unchanged: this seed must subsequently
    fit actual current raw returns and pass the normal observation admission.
    """
    reference = recent_motion(owner, camera, obj_id)
    if reference is None:
        return None
    age = int(camera.uid)-reference['uid']
    rotation = reference['pose'][0]
    center = reference['pose'][1]+reference['velocity']*age
    return (rotation, center) if np.isfinite(rotation).all() and np.isfinite(center).all() else None


def _project(world, camera):
    points = world @ _array(camera.R).T + _array(camera.T)
    with np.errstate(divide='ignore', invalid='ignore'):
        uv = np.c_[camera.fx*points[:, 0]/points[:, 2]+camera.cx,
                   camera.fy*points[:, 1]/points[:, 2]+camera.cy]
    keep = (np.isfinite(uv).all(1) & (points[:, 2] > .1)
            & (uv[:, 0] >= 0) & (uv[:, 0] < camera.image_width)
            & (uv[:, 1] >= 0) & (uv[:, 1] < camera.image_height))
    return uv[keep]


def whole_surface_evidence(previous, current, previous_box, current_box,
                           previous_pose, candidate, continuation, cfg):
    """Compare visible measured foreground extents, never synthesize depth.

    Quantile edges use the complete independent LiDAR foreground rather than
    the few texture tracks. Evidence is unavailable for sparse/tiny surfaces.
    It authorizes a change only when it clearly improves on continued motion.
    """
    from main.dynamic.dynamic_visual_motion import _measurements
    stats = dict(status='unavailable', reason='insufficient_visible_surface')
    try:
        _, source, _ = _measurements(previous, previous_box, original=True)
        target_uv, _, _ = _measurements(current, current_box, original=True)
        minimum = max(12, int(cfg.get('dynamic_motion_change_min_surface_points', 20)))
        stats.update(source_points=len(source), target_points=len(target_uv))
        if len(source) < minimum or len(target_uv) < minimum:
            return False, stats
        source_rotation, source_center = map(_array, previous_pose)
        local = (source-source_center) @ source_rotation
        target_edges = np.quantile(target_uv, [.02, .98], axis=0)
        span = target_edges[1]-target_edges[0]
        stats['target_span_px'] = span.tolist()
        if np.any(span < [12., 8.]):
            return False, stats
        errors = []
        for pose in (candidate, continuation):
            rotation, center = map(_array, pose)
            uv = _project(local @ rotation.T+center, current)
            if len(uv) < minimum:
                errors.append(np.array([np.inf, np.inf]))
            else:
                edges = np.quantile(uv, [.02, .98], axis=0)
                errors.append(np.max(np.abs(edges-target_edges), axis=0))
        candidate_error, continued_error = errors
        tolerance = np.maximum(float(cfg.get('dynamic_motion_change_edge_tolerance_px', 15.)),
                               span*float(cfg.get('dynamic_motion_change_edge_tolerance_fraction', .15)))
        scale = np.maximum(span, 15.)
        candidate_score = float(np.max(candidate_error/scale))
        continued_score = float(np.max(continued_error/scale))
        supported = bool(np.all(candidate_error <= tolerance)
            and continued_score-candidate_score >= float(cfg.get('dynamic_motion_change_min_edge_improvement', .08)))
        stats.update(status='supported' if supported else 'rejected',
            reason='whole_surface_supports_changed_motion' if supported else 'changed_motion_lacks_whole_surface_support',
            candidate_edge_error_px=candidate_error.tolist(),
            continued_edge_error_px=continued_error.tolist(), edge_tolerance_px=tolerance.tolist(),
            candidate_edge_score=candidate_score, continued_edge_score=continued_score)
        return supported, stats
    except (ValueError, TypeError, AttributeError, KeyError):
        return False, stats


def admit_motion_change(owner, camera, box, obj_id, candidate, velocity, gap,
                        previous, previous_box, previous_pose, diagnostics):
    """Do not reseed motion from a shadow; allow consistently observed stops.

    Confirmation counts distinct causal arrivals, so visual and ICP tests in
    the same frame cannot manufacture two independent confirmations.
    """
    reference = recent_motion(owner, camera, obj_id)
    if reference is None:
        return True
    cfg = owner.config.get('Training', {})
    velocity = np.asarray(velocity, np.float64)
    difference = float(np.linalg.norm(velocity-reference['velocity']))
    # ``velocity`` is already divided by the frame gap. Multiplying this gate
    # by that gap lets three failed frames authorize an unsupported full stop.
    bound = float(cfg.get('dynamic_visual_max_velocity_change_per_frame', .4))
    diagnostics.update(measurement_motion_anchor_uid=reference['uid'],
        measurement_velocity_difference_m_per_frame=difference,
        measurement_velocity_change_bound=bound)
    if np.isfinite(difference) and difference <= bound:
        return True
    age = int(camera.uid)-reference['uid']
    continuation = (reference['pose'][0], reference['pose'][1]+reference['velocity']*age)
    supported, evidence = whole_surface_evidence(
        previous, camera, previous_box, box, previous_pose, candidate, continuation, cfg)
    diagnostics['motion_change_surface'] = evidence
    state = owner.dynamic_objects[int(obj_id)]
    pending = state.get('_motion_change_candidate')
    uid = int(camera.uid)
    if not supported:
        if pending is not None and uid > int(pending['uid']):
            state.pop('_motion_change_candidate', None)
        diagnostics['motion_change_confirmations'] = 0
        return False
    count = 1
    if pending is not None:
        delta = uid-int(pending['uid'])
        if delta == 0:
            count = int(pending['count'])
        elif (0 < delta <= max(1, int(cfg.get('dynamic_visual_max_frame_gap', 3)))
                and np.linalg.norm(velocity-np.asarray(pending['velocity'])) <=
                    float(cfg.get('dynamic_visual_max_velocity_change_per_frame', .4))*max(1, delta)):
            count = int(pending['count'])+1
    state['_motion_change_candidate'] = dict(uid=uid, count=count, velocity=velocity.tolist())
    diagnostics['motion_change_confirmations'] = count
    return count >= max(2, int(cfg.get('dynamic_motion_change_confirmation_frames', 2)))
