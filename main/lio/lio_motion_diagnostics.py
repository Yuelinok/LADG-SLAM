"""Bounded motion diagnostics; no measurement enters tracking or mapping.

The shadow registration maps current LiDAR points into the previous LiDAR
frame. It has its own clouds/ICP call and never uses the frontend ICP helper,
map, GT, registration statistics, point caches or random generators. Its
current scan may already be deskewed with the prediction: this is an
independent map reference, not an independent inertial/deskew reference.
"""
import json
from time import perf_counter

import numpy as np
from scipy.spatial.transform import Rotation

from main.evaluation.trajectory_reference import valid_pose


SWITCH = 'use_lio_motion_diagnostics'
ICP_SWITCH = 'use_lio_motion_independent_icp'
PREFIX = 'lio_motion_diagnostics_'
DEFAULTS = dict(start_frame=1700, end_frame=2400, interval=10,
                max_source_points=6000, max_target_points=12000,
                voxel_size=.3, max_iterations=20,
                max_correspondence_distance=1.2, min_points=150)
_PENDING = '_lio_motion_diagnostics_pending'


def validate_config(config):
    cfg = config.get('Training', {})
    if not isinstance(cfg.get(SWITCH, False), bool):
        raise ValueError(SWITCH + ' must be boolean')
    if not cfg.get(SWITCH, False):
        return
    if not isinstance(cfg.get(ICP_SWITCH, False), bool):
        raise ValueError(ICP_SWITCH + ' must be boolean')
    opt = {key: cfg.get(PREFIX + key, default) for key, default in DEFAULTS.items()}
    for key, value in opt.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value):
            raise ValueError(PREFIX + key + ' must be finite numeric')
        if value < 0 or (key not in ('start_frame', 'end_frame') and value <= 0):
            raise ValueError(PREFIX + key + ' is out of range')
        if key not in ('voxel_size', 'max_correspondence_distance') and value != int(value):
            raise ValueError(PREFIX + key + ' must be integer')
    if opt['end_frame'] < opt['start_frame']:
        raise ValueError('motion diagnostic end_frame precedes start_frame')
    if opt['min_points'] < 3 or min(opt['max_source_points'], opt['max_target_points']) < opt['min_points']:
        raise ValueError('motion diagnostic point budgets must cover min_points >= 3')


def is_due(owner, frame):
    cfg = owner.config.get('Training', {})
    if not cfg.get(SWITCH, False):
        return False
    validate_config(owner.config)
    first = int(cfg.get(PREFIX + 'start_frame', DEFAULTS['start_frame']))
    last = int(cfg.get(PREFIX + 'end_frame', DEFAULTS['end_frame']))
    every = int(cfg.get(PREFIX + 'interval', DEFAULTS['interval']))
    return first <= int(frame) <= last and (int(frame) - first) % every == 0


def _json_value(value):
    """Copy tensors/arrays into JSON values; never retain a live state view."""
    if hasattr(value, 'detach'):
        value = value.detach().cpu().numpy()
    if isinstance(value, np.ndarray):
        return _json_value(value.tolist())
    if isinstance(value, np.generic):
        return _json_value(value.item())
    if isinstance(value, dict):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_value(item) for item in value]
    if isinstance(value, float):
        return value if np.isfinite(value) else None
    if value is None or isinstance(value, (str, bool, int)):
        return value
    return str(value)


def snapshot_state(state, full=False):
    """Pure snapshot. Full covariance is emitted only by the one-time init log."""
    if state is None:
        return None
    if full:
        return _json_value(state)
    keys = ('R_w_c', 'p_w_c', 'velocity_world', 'bg', 'ba', 'gravity_world',
            'last_uid', 'bias_initialized', 'propagation_start_uid',
            'propagation_start_velocity_world', 'last_gyro_cam', 'last_omega_cam')
    result = {key: _json_value(state[key]) for key in keys if key in state}
    if 'velocity_world' in state:
        result['speed_mps'] = _json_value(float(np.linalg.norm(state['velocity_world'])))
    if 'P' in state:
        P = np.asarray(state['P'], dtype=np.float64)
        if P.ndim == 2 and P.shape[0] == P.shape[1]:
            result['covariance'] = dict(size=len(P), diagonal=_json_value(np.diag(P)))
            for name, a, b in (('position_velocity', 6, 3), ('position_ba', 6, 12),
                               ('position_gravity', 6, 15), ('velocity_ba', 3, 12),
                               ('ba_gravity', 12, 15)):
                if max(a, b) + 3 <= len(P):
                    result['covariance'][name + '_cross_max_abs'] = _json_value(
                        float(np.max(np.abs(P[a:a+3, b:b+3]))))
    return result


def _pose(owner, view):
    if view is None:
        return None
    return np.asarray(owner._camera_to_T_w_c_np(view), dtype=np.float64).copy()


def _motion(previous, pose):
    if pose is None or previous is None or not valid_pose(pose) or not valid_pose(previous):
        return dict(available=False, reason='missing_or_invalid_pose')
    delta = np.linalg.inv(previous) @ np.asarray(pose, dtype=np.float64)
    vector = delta[:3, 3]
    rotation = Rotation.from_matrix(delta[:3, :3]).as_rotvec()
    return dict(available=True, translation_prev_camera_m=vector.tolist(),
                distance_m=float(np.linalg.norm(vector)), forward_z_m=float(vector[2]),
                rotation_deg=float(np.degrees(np.linalg.norm(rotation))),
                rotvec_prev_camera_deg=np.degrees(rotation).tolist())


def _sample(points, maximum):
    if len(points) <= maximum:
        return points.copy()
    return points[np.linspace(0, len(points)-1, maximum, dtype=np.int64)].copy()


def _raw_points(owner, view):
    """Match frontend dynamic/range policy without its counters or RNG sampling."""
    raw = getattr(view, 'lidar', None)
    if raw is None:
        return None, dict(reason='missing_raw_lidar')
    raw = np.asarray(raw)
    if raw.ndim != 2 or raw.shape[1] < 3:
        return None, dict(reason='invalid_raw_lidar_shape')
    points = np.asarray(raw[:, :3], dtype=np.float64)
    mask = np.isfinite(points).all(axis=1)
    cfg = owner.config.get('Training', {})
    metadata = dict(input_count=len(points), finite_count=int(mask.sum()),
                    ground_sampling='not_applied_to_previous_raw_scan')
    if cfg.get('lidar_icp_filter_dynamic', True):
        dynamic = getattr(view, 'dynamic_lidar_mask', None)
        if dynamic is None:
            dynamic = getattr(view, 'dynamic_lidar_box_mask', None)
        if dynamic is not None:
            dynamic = np.asarray(dynamic).reshape(-1)
            if len(dynamic) != len(points):
                return None, dict(metadata, reason='invalid_dynamic_mask_length')
            mask &= ~dynamic.astype(bool)
    ranges = np.linalg.norm(points, axis=1)
    minimum = float(cfg.get('lio_lidar_min_range', 1.5))
    maximum = cfg.get('loose_lio_lidar_depth_max', owner.config.get('Dataset', {}).get('lidar_depth_max'))
    if minimum > 0:
        mask &= ranges >= minimum
    if maximum is not None and float(maximum) > 0:
        mask &= ranges < float(maximum)
    metadata.update(filtered_count=int(mask.sum()), min_range_m=minimum,
                    max_range_m=None if maximum is None else float(maximum), reason='filtered')
    return points[mask].copy(), metadata


def _translation_information(source, target_normals, pairs, transform, extrinsic):
    """Unweighted geometric information; not a calibrated covariance or gate."""
    forward = np.asarray(extrinsic, dtype=np.float64)[:3, :3].T @ np.array([0., 0., 1.])
    result = dict(available=False, reason='no_valid_correspondences',
        coordinate_frame='previous_lidar', model='unit_normal_unweighted_point_to_plane',
        correspondence_count=0, schur_eigenvalues=[0., 0., 0.], schur_min_max_ratio=0.,
        information_rank=0, forward_axis_prev_lidar=forward.tolist(),
        forward_projected_information=0., forward_fraction_of_max_information=0.,
        forward_nullspace_fraction=1.,
        normal_dominant_axis_counts_prev_lidar=dict(x=0, y=0, z=0),
        normal_dominant_axis_counts_prev_camera=dict(x=0, y=0, z=0))
    pairs = np.asarray(pairs, dtype=np.int64)
    if not pairs.size:
        return result
    pairs = pairs.reshape(-1, 2)
    source = np.asarray(source, dtype=np.float64)
    normals = np.asarray(target_normals, dtype=np.float64)
    valid = ((pairs[:, 0] >= 0) & (pairs[:, 0] < len(source))
             & (pairs[:, 1] >= 0) & (pairs[:, 1] < len(normals)))
    pairs = pairs[valid]
    if not len(pairs):
        return result
    p = source[pairs[:, 0]] @ transform[:3, :3].T + transform[:3, 3]
    n = normals[pairs[:, 1]].copy()
    lengths = np.linalg.norm(n, axis=1)
    valid = np.isfinite(p).all(axis=1) & np.isfinite(n).all(axis=1) & (lengths > 1e-8)
    p, n, lengths = p[valid], n[valid], lengths[valid]
    if not len(p):
        return result
    n /= lengths[:, None]
    rotation_jacobian = np.cross(p, n)
    A = rotation_jacobian.T @ rotation_jacobian
    B = rotation_jacobian.T @ n
    C = n.T @ n
    schur = C - B.T @ np.linalg.pinv(A, rcond=1e-10, hermitian=True) @ B
    schur = .5 * (schur + schur.T)
    values, vectors = np.linalg.eigh(schur)
    # The Schur complement of this Gram matrix is PSD. Clamp only numerical
    # roundoff after aggregation, including the zero-information boundary.
    values = np.maximum(values, 0.)
    maximum = float(values[-1])
    tolerance = max(float(np.max(np.abs(C))), 1.) * 1e-10
    if maximum <= tolerance:
        values[:] = 0.
        maximum = 0.
    else:
        values[values < maximum * 1e-10] = 0.
    forward_components = vectors.T @ forward
    projection = float(np.sum(values * forward_components**2))
    weak = values <= max(maximum * 1e-8, tolerance)
    result.update(available=True, reason='measured', correspondence_count=len(p),
        schur_eigenvalues=values.tolist(),
        schur_min_max_ratio=float(values[0] / maximum) if maximum else 0.,
        information_rank=int(np.count_nonzero(~weak)),
        forward_projected_information=projection,
        forward_fraction_of_max_information=projection / maximum if maximum else 0.,
        forward_nullspace_fraction=float(np.clip(np.sum(forward_components[weak]**2), 0., 1.)))
    for name, values in [('prev_lidar', n), ('prev_camera', n @ extrinsic[:3, :3].T)]:
        counts = np.bincount(np.argmax(np.abs(values), axis=1), minlength=3)
        result['normal_dominant_axis_counts_' + name] = dict(zip(('x', 'y', 'z'), counts.tolist()))
    return result


def _shadow_icp(owner, prev, view, previous, prediction, inputs, opt):
    started = perf_counter()
    result = dict(available=False, reference='adjacent_previous_raw_lidar_scan',
                  available_definition='valid ICP transform and minimum correspondence count; not proof of observable/accurate motion or ground truth',
                  estimator='open3d_point_to_plane', pose_initialized=True,
                  fitness_definition='euclidean_inlier_correspondences / source_count',
                  rmse_definition='Open3D inlier Euclidean nearest-correspondence RMSE; not plane RMSE',
                  target_deskew='previous raw scan is not additionally deskewed',
                  max_iterations=int(opt['max_iterations']))
    try:
        if previous is None or not valid_pose(previous) or not valid_pose(prediction):
            result['reason'] = 'missing_or_invalid_pose'
            return result
        inputs = inputs or {}
        extrinsic = inputs.get('lidar_extrinsic')
        if extrinsic is None:
            extrinsic = getattr(getattr(owner, 'dataset', None), 'lidar_extrinsic', None)
        if extrinsic is None or not valid_pose(extrinsic):
            result['reason'] = 'missing_or_invalid_lidar_extrinsic'
            return result
        extrinsic = np.asarray(extrinsic, dtype=np.float64).copy()
        target, target_filter = _raw_points(owner, prev)
        result['target_filter'] = target_filter
        if inputs.get('source_points') is None:
            source, source_filter = _raw_points(owner, view)
            result.update(source_preparation='raw_filtered_without_extra_deskew', source_filter=source_filter)
        else:
            source = np.asarray(inputs['source_points'], dtype=np.float64).reshape(-1, 3).copy()
            source = source[np.isfinite(source).all(axis=1)]
            result['source_preparation'] = 'prepared_registration_source_including_existing_deskew'
        if source is None or target is None:
            result['reason'] = 'missing_or_invalid_scan'
            return result
        result.update(source_filtered_count=len(source), target_filtered_count=len(target))
        if min(len(source), len(target)) < opt['min_points']:
            result['reason'] = 'insufficient_scan_points'
            return result
        o3d = inputs.get('o3d')
        if o3d is None:
            import open3d as o3d
        clouds = []
        for points, limit, name in ((source, opt['max_source_points'], 'source'),
                                    (target, opt['max_target_points'], 'target')):
            cloud = o3d.geometry.PointCloud()
            cloud.points = o3d.utility.Vector3dVector(points.copy())
            cloud = cloud.voxel_down_sample(float(opt['voxel_size']))
            down = np.asarray(cloud.points, dtype=np.float64)
            result[name + '_voxel_count'] = len(down)
            bounded = _sample(down, int(limit))
            cloud = o3d.geometry.PointCloud()
            cloud.points = o3d.utility.Vector3dVector(bounded)
            result[name + '_count'] = len(bounded)
            clouds.append(cloud)
        source_cloud, target_cloud = clouds
        if min(result['source_count'], result['target_count']) < opt['min_points']:
            result['reason'] = 'insufficient_voxel_points'
            return result
        target_cloud.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(
            radius=max(3 * float(opt['voxel_size']), .5), max_nn=30))
        normals = np.asarray(target_cloud.normals)
        normal_ok = (normals.shape == (result['target_count'], 3)
                     and np.isfinite(normals).all()
                     and np.count_nonzero(np.linalg.norm(normals, axis=1) > 1e-8) >= opt['min_points'])
        if not normal_ok:
            result['reason'] = 'insufficient_target_normals'
            return result
        initial = np.linalg.inv(previous @ extrinsic) @ (np.asarray(prediction) @ extrinsic)
        reg = o3d.pipelines.registration
        estimate = reg.registration_icp(source_cloud, target_cloud,
            float(opt['max_correspondence_distance']), initial.copy(),
            reg.TransformationEstimationPointToPlane(),
            reg.ICPConvergenceCriteria(max_iteration=int(opt['max_iterations'])))
        delta_lidar = np.asarray(estimate.transformation, dtype=np.float64).copy()
        result.update(fitness=float(estimate.fitness), inlier_rmse_euclidean_m=float(estimate.inlier_rmse),
                      inliers=len(estimate.correspondence_set),
                      correspondence_distance_m=float(opt['max_correspondence_distance']))
        if not valid_pose(delta_lidar) or not np.isfinite([estimate.fitness, estimate.inlier_rmse]).all():
            result['reason'] = 'invalid_icp_result'
            return result
        delta_camera = extrinsic @ delta_lidar @ np.linalg.inv(extrinsic)
        result['motion'] = _motion(np.eye(4), delta_camera)
        try:
            result['translation_information'] = _translation_information(
                np.asarray(source_cloud.points), np.asarray(target_cloud.normals),
                estimate.correspondence_set, delta_lidar, extrinsic)
        except Exception as exc:
            # Information summaries never accept/reject even this shadow ICP.
            result['translation_information'] = dict(available=False, reason='aggregation_failed',
                error_type=type(exc).__name__, error=str(exc)[:240])
        result['available'] = result['inliers'] >= opt['min_points']
        result['reason'] = 'measured' if result['available'] else 'insufficient_icp_inliers'
        return result
    except Exception as exc:
        result.update(reason='shadow_icp_failed', error_type=type(exc).__name__, error=str(exc)[:240])
        return result
    finally:
        result['host_ms'] = (perf_counter() - started) * 1000


def _quality(owner, frame, view=None):
    result = dict(map_source=getattr(owner, '_last_lio_local_map_source', 'unknown'),
                  fitness=None, inliers=None, rmse_m=None, scope='no_current_registration')
    plane = getattr(owner, '_last_lio_direct_eskf_diagnostics', None)
    committed = getattr(view, 'lio_registration_quality', None) or {}
    if committed.get('frame') == int(frame):
        result.update(scope='committed', fitness=_json_value(committed.get('fitness')),
                      inliers=_json_value(committed.get('inliers')),
                      rmse_m=_json_value(committed.get('rmse')))
    elif plane is not None and plane.get('frame') == int(frame):
        result.update(scope='current_attempt', fitness=_json_value(plane.get('fitness')),
                      inliers=_json_value(plane.get('inliers')), rmse_m=_json_value(plane.get('rmse')))
    if plane is not None and plane.get('frame') == int(frame):
        iterations = plane.get('iterations', [])
        result['direct'] = {key: _json_value(plane.get(key)) for key in (
            'accepted', 'reason', 'fitness', 'inliers', 'rmse', 'failed_gates',
            'source_count', 'target_count', 'min_fitness')}
        result['direct']['last_counts'] = _json_value(iterations[-1].get('counts')) if iterations else None
        dof = getattr(owner, '_last_lio_direct_eskf_degenerate_dof', None)
        result['direct'].update(degenerate_dof=_json_value(dof),
            has_weak_pose_directions=None if dof is None else bool(dof),
            condition=_json_value(getattr(owner, '_last_lio_direct_eskf_condition', None)))
    return result


def begin(owner, prev, view, pred_T_w_c, registration_inputs=None, *,
          start_state=None, previous_T_w_c=None, predicted_state=None, **metadata):
    pending = getattr(owner, _PENDING, None)
    if pending is not None and pending['frame'] != int(view.uid):
        setattr(owner, _PENDING, None)
    if not is_due(owner, view.uid):
        return None
    cfg = owner.config.get('Training', {})
    opt = {key: cfg.get(PREFIX + key, default) for key, default in DEFAULTS.items()}
    previous = _pose(owner, prev) if previous_T_w_c is None else np.asarray(previous_T_w_c).copy()
    context = dict(frame=int(view.uid), previous_frame=None if prev is None else int(prev.uid),
        timestamp=_json_value(getattr(view, 'timestamp', None)),
        coordinate_basis='all motion translations/rotvecs in previous camera; forward=+z',
        previous_pose_scope='caller-provided common previous reference; defaults to previous final Gaussian camera',
        metadata=_json_value(metadata),
        previous_final_gaussian_T_w_c=_json_value(previous),
        start_state=_json_value(start_state),
        predicted_state=snapshot_state(getattr(owner, 'lio_state', None)) if predicted_state is None else _json_value(predicted_state),
        motions=dict(prediction=_motion(previous, pred_T_w_c)), stages={})
    context['shadow_icp'] = (_shadow_icp(owner, prev, view, previous, pred_T_w_c, registration_inputs, opt)
                             if cfg.get(ICP_SWITCH, False)
                             else dict(available=False, reason='disabled'))
    setattr(owner, _PENDING, context)
    return context


def observe(owner, view, stage, T_w_c=None, state=None, **metadata):
    context = getattr(owner, _PENDING, None)
    if context is None or context['frame'] != int(view.uid):
        return None
    previous = context['previous_final_gaussian_T_w_c']
    row = dict(metadata=_json_value(metadata), registration=_quality(owner, view.uid, view))
    if (stage == 'pose_observation'
            and metadata.get('source') in ('scan_to_map_icp', 'frame_to_frame_icp', 'mixed')):
        # Retain failed direct details, but do not label them as ICP quality.
        row['registration'].update(scope='current_pose_observation',
            fitness=_json_value(getattr(owner, '_last_lio_icp_fitness', None)),
            inliers=_json_value(getattr(owner, '_last_lio_icp_inliers', None)),
            rmse_m=_json_value(getattr(owner, '_last_lio_icp_rmse', None)))
    if T_w_c is not None:
        context['motions'][stage] = _motion(previous, T_w_c)
    if state is not None:
        row['state'] = snapshot_state(state)
    context['stages'][stage] = row
    return row


def _emit(prefix, record):
    # Rich's multi-argument Log call can still wrap a no_wrap Text object.
    # Emit one physical JSON line regardless of terminal width or log styles.
    print('Frontend: ' + prefix + ' ' + json.dumps(
        _json_value(record), separators=(',', ':'), allow_nan=False), flush=True)


def finish(owner, view, final_T_w_c=None, *, route=None, final_lio_T_w_c=None,
           direct_candidate_T_w_c=None, final_state=None):
    context = getattr(owner, _PENDING, None)
    if context is None or context['frame'] != int(view.uid):
        return None
    try:
        if direct_candidate_T_w_c is not None:
            observe(owner, view, 'direct_candidate', direct_candidate_T_w_c)
        if final_lio_T_w_c is not None:
            observe(owner, view, 'final_lio', final_lio_T_w_c, state=final_state)
        observe(owner, view, 'final_gaussian', _pose(owner, view) if final_T_w_c is None else final_T_w_c,
                state=final_state)
        context['route'] = route if route is not None else context['stages'].get('final_lio', {}).get('metadata', {}).get('route')
        context['registration'] = context['stages'].get('final_lio', {}).get('registration', _quality(owner, view.uid, view))
        shadow_motion = context['shadow_icp'].get('motion', {})
        context['forward_gaps_to_shadow_m'] = {}
        if context['shadow_icp']['available'] and shadow_motion.get('available'):
            for name, motion in context['motions'].items():
                if motion.get('available'):
                    context['forward_gaps_to_shadow_m'][name] = motion['forward_z_m'] - shadow_motion['forward_z_m']
        _emit('LIOMotionDiag', context)
        return context
    finally:
        # No pose/state history or point clouds survive this diagnostic frame.
        setattr(owner, _PENDING, None)


def init_state_logger(owner, frame):
    if (not owner.config.get('Training', {}).get(SWITCH, False)
            or getattr(owner, '_lio_motion_initial_state_logged', False)):
        return None
    state = getattr(owner, 'lio_state', None)
    if state is None or not state.get('bias_initialized', False):
        return None
    record = dict(frame=int(frame), event='first_initialized_state',
                  state_order='theta_rad,v_mps,p_m,bg_radps,ba_mps2,g_world_mps2',
                  state=snapshot_state(state, full=True))
    _emit('LIOInitState', record)
    owner._lio_motion_initial_state_logged = True
    return record
