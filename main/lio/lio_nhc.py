"""One soft vehicle-vertical velocity observation at the LIO/visual boundary.

State: right camera rotation, world camera velocity/position, camera bg/ba,
world gravity. No world-height, pitch=0 or forward-speed observation is added.
T_b_i maps IMU coordinates to the configured forward/left/up vehicle frame;
its origin is the NHC reference point. Identity uses the IMU as an approximate
vehicle reference, not an assumed rear-axle calibration.
"""
import json

import numpy as np
from scipy.spatial.transform import Rotation

from main.lio.lio_inertial import (exp, skew, right_jacobian, inject_gravity,
                               inertial_update_rejection)
from main.evaluation.trajectory_reference import valid_pose

SWITCH = 'use_lio_nhc'
MOTION = 'nhc_motion'
PREFIX = 'lio_nhc_'
DEFAULTS = dict(vertical_std_m_s=.25, min_speed_m_s=2., max_dt_s=.25,
    accel_scale_m_s2=1.5, tilt_rate_scale_deg_s=5., max_noise_scale=25.,
    max_nis=25., max_rotation_step_deg=.25, max_velocity_step_m_s=.5,
    max_position_step_m=.25, log_interval=10)


def options(cfg):
    return {k: cfg.get(PREFIX+k, v) for k, v in DEFAULTS.items()}


def validate_config(config):
    cfg = config.get('Training', {})
    if not isinstance(cfg.get(SWITCH, False), bool):
        raise ValueError(SWITCH + ' must be a boolean')
    if not cfg.get(SWITCH, False):
        return
    for key, value in options(cfg).items():
        if isinstance(value, bool) or not np.isfinite(value) or value <= 0:
            raise ValueError(PREFIX + key + ' must be finite and positive')
        if key == 'log_interval' and int(value) != value:
            raise ValueError(PREFIX + key + ' must be an integer')
    if options(cfg)['max_noise_scale'] < 1:
        raise ValueError('lio_nhc_max_noise_scale must be >= 1')
    if not valid_pose(cfg.get('lio_nhc_body_from_imu', np.eye(4))):
        raise ValueError('lio_nhc_body_from_imu must be a rigid 4x4 body-from-IMU transform')


def capture_motion(owner, previous_frame, frame, samples):
    """Cache raw inputs once during propagation, BEFORE any registration update."""
    if not owner.config['Training'].get(SWITCH, False):
        return
    state = owner.lio_state
    state[MOTION] = None
    dt = np.asarray([s['dt'] for s in samples], dtype=float)
    gyro = np.asarray([s['gyro_cam'] for s in samples], dtype=float)
    accel = np.asarray([s['accel_cam'] for s in samples], dtype=float)
    if (not len(dt) or not np.isfinite(dt).all() or (dt <= 0).any()
            or gyro.shape != (len(dt), 3) or accel.shape != gyro.shape
            or not np.isfinite(gyro).all() or not np.isfinite(accel).all()):
        return
    mean = np.average(accel, axis=0, weights=dt)
    state[MOTION] = dict(frame=int(frame), previous_frame=int(previous_frame),
        dt=float(dt.sum()), max_sample_dt=float(dt.max()), gyro=gyro[-1].copy(),
        accel_mean=mean, accel_spread=float(np.sqrt(np.average(
            np.sum((accel-mean)**2, axis=1), weights=dt))),
        bg_start=np.array(state['bg'], copy=True))


def camera_from_body(dataset, cfg):
    # Dataset loaders sometimes substitute identity on missing calibration.
    # Such a fallback is not permission to impose a vehicle-axis constraint.
    T = getattr(dataset, 'oxts_cam_from_imu', None)
    if not getattr(dataset, 'oxts_cam_from_imu_calibrated', False) or T is None or not valid_pose(T):
        return None
    return np.asarray(T, dtype=float) @ np.linalg.inv(
        np.asarray(cfg.get('lio_nhc_body_from_imu', np.eye(4)), dtype=float))


def observation(state, raw_gyro, T_c_b):
    """Vehicle-reference velocity and analytical Jacobian in the camera ESKF.

    lever = camera -> body reference in CAMERA axes. Its velocity is therefore
    v_c + omega_c x lever (a PLUS sign). H uses a RIGHT rotation perturbation.
    """
    R = np.asarray(state['R_w_c'])
    C, lever = T_c_b[:3, :3].T, T_c_b[:3, 3]
    velocity_cam = R.T @ state['velocity_world']
    omega = raw_gyro - state['bg']
    velocity_body = C @ (velocity_cam + np.cross(omega, lever))
    H = np.zeros((1, len(state['P'])))
    H[0, :3] = C[2] @ skew(velocity_cam)
    H[0, 3:6] = C[2] @ R.T
    H[0, 9:12] = C[2] @ skew(lever)
    return velocity_body, H


def _publish(owner, view, record):
    from main.lio.lio_bias_diagnostics import _clean
    view._lio_nhc_diagnostic = _clean(record)
    owner._last_lio_nhc = view._lio_nhc_diagnostic
    if int(view.uid) % int(options(owner.config['Training'])['log_interval']) == 0:
        from utils.logging_utils import Log
        from rich.text import Text
        Log(Text('LIONHC ' + json.dumps(view._lio_nhc_diagnostic, allow_nan=False)), tag='Frontend')


def _snapshot(state, T_c_b, motion):
    return dict(R_w_c=state['R_w_c'].copy(), velocity_world=state['velocity_world'].copy(),
        bg=state['bg'].copy(), P=state['P'].copy(), T_c_b=T_c_b.copy(), gyro=motion['gyro'].copy())


def apply(owner, view, using_lio):
    """One final update after ALL direct/ICP fallbacks and dynamic initialization.

    Called before feedback frame conversion/export and before visual tracking.
    Rejected candidates never commit a nominal state or covariance.
    """
    cfg = owner.config['Training']
    if not cfg.get(SWITCH, False) or not using_lio:
        return False
    state, frame, opt = owner.lio_state, int(view.uid), options(cfg)
    if state is None or state.get('last_uid') != frame:
        return False
    if state.get('nhc_last_attempt_frame') == frame:
        return False
    state['nhc_last_attempt_frame'] = frame
    quality = getattr(view, 'lio_registration_quality', None) or {}
    record = dict(frame=frame, phase='before_tracking', accepted=False, source=quality.get('source', 'prediction'),
        axes=['body_z'], body_from_imu=cfg.get('lio_nhc_body_from_imu', np.eye(4)))

    def reject(reason):
        record['reason'] = reason
        _publish(owner, view, record)
        return False

    if not state.get('bias_initialized', False):
        return reject('awaiting_initialization')
    motion = state.get(MOTION)
    if not motion or motion['frame'] != frame:
        return reject('missing_current_imu')
    if not 0 < motion['dt'] <= opt['max_dt_s'] or motion['max_sample_dt'] > opt['max_dt_s']:
        return reject('imu_gap')
    T_c_b = camera_from_body(owner.dataset, cfg)
    if T_c_b is None:
        return reject('missing_calibrated_camera_imu_transform')
    v_body, H = observation(state, motion['gyro'], T_c_b)
    if not np.isfinite(v_body).all() or not np.isfinite(state['P']).all():
        return reject('nonfinite_state')
    view._lio_nhc_snapshot = _snapshot(state, T_c_b, motion)
    record.update(velocity_body_before_m_s=v_body,
                  gyro_bias_before=state['bg'], vertical_before_m_s=float(v_body[2]))
    if abs(v_body[0]) < opt['min_speed_m_s']:
        return reject('low_forward_speed')
    omega_body = T_c_b[:3, :3].T @ (motion['gyro'] - state['bg'])
    tilt_rate = float(np.rad2deg(np.linalg.norm(omega_body[:2])))
    accel_deviation = abs(float(np.linalg.norm(motion['accel_mean']-state['ba']))
                          - float(cfg.get('lio_eskf_gravity_norm', 9.81)))
    dynamics = np.array([accel_deviation/opt['accel_scale_m_s2'],
        motion['accel_spread']/opt['accel_scale_m_s2'], tilt_rate/opt['tilt_rate_scale_deg_s']])
    record.update(tilt_rate_deg_s=tilt_rate, accel_norm_deviation_m_s2=accel_deviation,
                  accel_spread_m_s2=motion['accel_spread'])
    if np.max(dynamics) > 4.:
        return reject('excessive_dynamics')
    metric = quality.get('frame') == frame and quality.get('metric_translation', False)
    noise_scale = min(opt['max_noise_scale'], (1.+float(dynamics @ dynamics)) * (1. if metric else 4.))
    gyro_noise = float(cfg.get('lio_eskf_gyro_noise', .01))
    lever_gyro = T_c_b[:3, :3].T[2] @ skew(T_c_b[:3, 3])
    variance = opt['vertical_std_m_s']**2 * noise_scale + gyro_noise**2 * (lever_gyro @ lever_gyro)
    P = np.asarray(state['P'])
    innovation = np.array([-v_body[2]])
    S = float((H @ P @ H.T)[0, 0] + variance)
    if not np.isfinite(S) or S <= 0:
        return reject('invalid_innovation_covariance')
    nis = float(innovation[0]**2 / S)
    record.update(noise_scale=noise_scale, effective_std_m_s=float(np.sqrt(variance)), nis=nis)
    if nis > opt['max_nis']:
        return reject('innovation_gate')
    K = P @ H.T / S
    from main.lio.lio_bias_trust import BiasTrust
    # NHC cannot create fresh map-calibration evidence. Reuse only accepted
    # geometry from this frame and the existing raw-gyro excitation policy.
    bias_guard = BiasTrust(owner, frame, 'nhc', P)
    geometry = state.get('gyro_bias_geometry', {})
    weight = geometry.get('matrix') if geometry.get('frame') == frame else None
    bias_guard.prepare(None, (K @ innovation)[:3], geometry_weight=weight)
    direct = getattr(owner, '_last_lio_direct_rotation_guard', {}) or {}
    axis_scale = None
    if direct.get('frame') == frame and direct.get('accepted') and direct.get('iterations'):
        axis_scale = direct['iterations'][-1].get('window_axis_bias_scale')
        if axis_scale is not None:
            axis_scale = np.asarray(axis_scale)
    K = bias_guard.filter_gain(K, innovation, window_scale=axis_scale)
    before_remaining = (K @ innovation)[9:12].copy()
    # Registration may already have spent this frame's complete bg budget.
    # The second observation must not quietly double the per-frame rate cap.
    budget = bias_guard.opt['max_rate_rad_s2'] * motion['dt']
    remaining = max(0., budget - float(np.linalg.norm(state['bg']-motion['bg_start'])))
    bg_scale = min(1., remaining / max(float(np.linalg.norm((K @ innovation)[9:12])), 1e-15))
    K[9:12] *= bg_scale
    dx = K @ innovation
    scale = 1.
    for part, limit in ((dx[:3], np.deg2rad(opt['max_rotation_step_deg'])),
                       (dx[3:6], opt['max_velocity_step_m_s']), (dx[6:9], opt['max_position_step_m'])):
        scale = min(scale, limit / max(float(np.linalg.norm(part)), 1e-15))
    K *= scale
    dx = K @ innovation
    bias_guard.iterations[-1].update(applied_delta_bg=dx[9:12],
        delta_bg_before_remaining_budget=before_remaining,
        remaining_gain_scale=bg_scale, pose_gain_scale=scale)
    rejection = inertial_update_rejection(state, dx, cfg)
    if rejection is not None:
        return reject(rejection)
    A = np.eye(len(P)) - K @ H
    covariance = A @ P @ A.T + variance * K @ K.T
    reset = np.eye(len(P)); reset[:3, :3] = right_jacobian(dx[:3])
    covariance = reset @ covariance @ reset.T
    candidate = dict(state)
    candidate.update(R_w_c=state['R_w_c'] @ exp(dx[:3]),
        velocity_world=state['velocity_world']+dx[3:6], p_w_c=state['p_w_c']+dx[6:9],
        bg=state['bg']+dx[9:12], ba=state['ba']+dx[12:15])
    from main.lio.lio_rotation_budget import registration_active, RotationBudget, PREDICTION, record_stage
    rotation_budget = None
    if registration_active(owner, frame):
        rotation_budget = RotationBudget(owner, frame, state[PREDICTION]['R'], True)
        check = rotation_budget.check_rotation(candidate['R_w_c'])
        rotation_budget.record['total_output_check'] = check
        record['rotation_budget'] = check
        if not check['accepted']:
            record_stage(owner, frame, 'nhc', rotation_budget, False, 'rotation_budget')
            return reject('rotation_budget')
    candidate['P'] = inject_gravity(candidate, covariance,
        dx[15:18] if len(P) >= 18 else np.zeros(3), float(cfg.get('lio_eskf_gravity_norm', 9.81)))
    if not np.isfinite(candidate['P']).all():
        return reject('nonfinite_covariance')
    candidate['last_omega_cam'] = motion['gyro'] - candidate['bg']
    candidate['T_w_c'] = np.eye(4)
    candidate['T_w_c'][:3, :3], candidate['T_w_c'][:3, 3] = candidate['R_w_c'], candidate['p_w_c']
    after, _ = observation(candidate, motion['gyro'], T_c_b)
    if not np.isfinite(after).all() or abs(after[2]) > abs(v_body[2])+1e-9:
        return reject('nonlinear_residual_increase')
    schedule_receipt = None
    if cfg.get('lio_tracking_keyframe_interval', 0):
        from main.lio.lio_keyframe_schedule import begin_nhc_commit, finish_nhc_commit
        schedule_receipt = begin_nhc_commit(owner, view, candidate)
    if schedule_receipt is None:
        camera_assigned = owner._set_camera_from_T_w_c_np(view, candidate['T_w_c'])
    else:
        camera_assigned = owner._set_camera_from_T_w_c_np(
            view, candidate['T_w_c'], schedule_commit=schedule_receipt)
    if not camera_assigned:
        return reject('camera_commit_failed')
    import torch
    view.lidar_icp_prior_w2c = torch.as_tensor(np.linalg.inv(candidate['T_w_c']),
        dtype=view.R.dtype, device=view.R.device)
    state.update(candidate)
    if schedule_receipt is not None:
        record['tracking_seed_refreshed'] = finish_nhc_commit(owner, view, schedule_receipt)
    if rotation_budget is not None:
        record_stage(owner, frame, 'nhc', rotation_budget, True)
    view._lio_nhc_snapshot = _snapshot(state, T_c_b, motion)
    record.update(accepted=True, reason='accepted', vertical_after_m_s=float(after[2]),
        velocity_body_after_m_s=after, delta_rotation_camera_deg=np.rad2deg(dx[:3]),
        delta_velocity_world_m_s=dx[3:6], delta_position_world_m=dx[6:9], delta_bg_rad_s=dx[9:12],
        delta_ba_m_s2=dx[12:15], gyro_bias_after=state['bg'], gain_scale=scale,
        bg_remaining_budget_rad_s=remaining, bg_remaining_gain_scale=bg_scale,
        bias_trust=bias_guard.iterations[-1], state_variance_before=np.diag(P),
        state_variance_after=np.diag(state['P']))
    _publish(owner, view, record)
    return True


def diagnose_tracking(owner, view, initial_w2c):
    """Read-only: express final visual rotation in the saved LIO world.

    Works in both shared-world and feedback-isolated modes. Velocity is held
    at its pre-tracking LIO value, never inferred from visual pose differences.
    """
    if not owner.config['Training'].get(SWITCH, False) or initial_w2c is None:
        return
    snapshot = getattr(view, '_lio_nhc_snapshot', None)
    if snapshot is None:
        return
    final_pose = owner._camera_to_T_w_c_np(view)
    delta = np.asarray(initial_w2c)[:3, :3] @ final_pose[:3, :3]
    after = dict(snapshot, R_w_c=snapshot['R_w_c'] @ delta)
    before_v, _ = observation(snapshot, snapshot['gyro'], snapshot['T_c_b'])
    after_v, _ = observation(after, snapshot['gyro'], snapshot['T_c_b'])
    record = dict(view._lio_nhc_diagnostic)
    record['tracking'] = dict(vertical_before_m_s=float(before_v[2]),
        vertical_after_m_s=float(after_v[2]), abs_vertical_increase_m_s=float(abs(after_v[2])-abs(before_v[2])),
        delta_rotation_camera_deg=np.rad2deg(Rotation.from_matrix(delta).as_rotvec()),
        velocity_reference='frozen_pre_tracking_lio', read_only=True)
    # Same record tag with an explicit phase; consumers must group by frame.
    record['phase'] = 'after_tracking'
    _publish(owner, view, record)
    view._lio_nhc_snapshot = None
