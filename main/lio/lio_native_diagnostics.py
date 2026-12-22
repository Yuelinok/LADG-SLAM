"""Sampled read-only native LIO diagnostics, independent of metric policies.

State order: right camera attitude, world velocity/position, camera gyro/accel
bias, optional world gravity. No GT, state injection, RNG, registration, cache,
environment changes, or master-consistency enablement occurs here.
"""
import json

import numpy as np
from scipy.spatial.transform import Rotation


SWITCH = 'use_lio_native_motion_diagnostics'
PREFIX = 'lio_native_motion_diagnostics_'
BLOCKS = (('theta', 0), ('velocity', 3), ('position', 6),
          ('gyro_bias', 9), ('accel_bias', 12), ('gravity', 15))
VECTOR_KEYS = ('p_w_c', 'velocity_world', 'bg', 'ba', 'gravity_world', 'last_gyro_cam')


def selected(owner, frame):
    """Off returns before inspecting frame/state or allocating NumPy arrays."""
    cfg = owner.config.get('Training', {})
    if not cfg.get(SWITCH, False):
        return False
    try:
        uid = int(frame)
        extra = cfg.get(PREFIX + 'extra_frames', (71, 1000))
        if uid in extra:
            return True
        first = int(cfg.get(PREFIX + 'start_frame', 1700))
        last = int(cfg.get(PREFIX + 'end_frame', 2000))
        interval = max(1, int(cfg.get(PREFIX + 'interval', 10)))
        return first <= uid <= last and (uid - first) % interval == 0
    except (TypeError, ValueError, OverflowError):
        return False


def snapshot_state(state):
    """Own only small filter arrays; no caches/clouds or reference aliases."""
    result = {}
    for key in ('R_w_c', 'P') + VECTOR_KEYS:
        if key in state:
            result[key] = (None if state[key] is None else np.array(state[key], dtype=float, copy=True))
    for key in ('last_uid', 'bias_initialized', 'last_propagation_dt'):
        if key in state:
            result[key] = state[key]
    return result


def _vec(value, name):
    a = np.asarray(value, dtype=float)
    if a.shape != (3,):
        raise ValueError(name + ' must have shape(3,)')
    return a


def _rotation(value):
    a = np.asarray(value, dtype=float)
    if a.shape != (3, 3) or not np.isfinite(a).all():
        raise ValueError('R_w_c must be finite3x3')
    return a


def _state_record(state):
    R = _rotation(state['R_w_c'])
    P = np.asarray(state['P'], dtype=float)
    if P.ndim != 2 or P.shape[0] != P.shape[1] or P.shape[0] < 15:
        raise ValueError('P must be square with >=15states')
    active = [(name, i) for name, i in BLOCKS if i + 3 <= len(P)]
    cross = {f'{a}__{b}': P[i:i + 3, j:j + 3].copy()
             for k, (a, i) in enumerate(active) for b, j in active[k + 1:]}
    record = dict(R_w_c=R.copy(), p_w_c=_vec(state['p_w_c'], 'p_w_c').copy(),
        velocity_world=_vec(state['velocity_world'], 'velocity_world').copy(),
        bg_camera_rad_s=_vec(state['bg'], 'bg').copy(),
        ba_camera_m_s2=_vec(state['ba'], 'ba').copy(),
        P_diagonal=np.diag(P).copy(),
        P_diagonal_blocks={name: P[i:i + 3, i:i + 3].copy() for name, i in active},
        P_cross_blocks=cross, P_asymmetry_max=float(np.max(np.abs(P - P.T))),
        R_orthogonality_max=float(np.max(np.abs(R.T @ R - np.eye(3)))),
        R_determinant=float(np.linalg.det(R)),
        velocity_current_camera_m_s=R.T @ np.asarray(state['velocity_world']),
        last_raw_gyro_camera_rad_s=(None if state.get('last_gyro_cam') is None
                                   else np.array(state['last_gyro_cam'], copy=True)),
        last_uid=state.get('last_uid'), bias_initialized=state.get('bias_initialized'))
    if state.get('gravity_world') is not None:
        g = _vec(state['gravity_world'], 'gravity_world')
        record.update(gravity_world_m_s2=g.copy(), gravity_current_camera_m_s2=R.T @ g,
                      gravity_norm_m_s2=float(np.linalg.norm(g)))
    return record


def _delta(start, state, previous_pose):
    R0, R1 = _rotation(start['R_w_c']), _rotation(state['R_w_c'])
    dv = _vec(state['velocity_world'], 'v') - _vec(start['velocity_world'], 'v0')
    out = dict(delta_velocity_world_m_s=dv, delta_velocity_start_camera_m_s=R0.T @ dv,
        delta_position_world_m=np.asarray(state['p_w_c']) - np.asarray(start['p_w_c']),
        delta_rotation_start_camera_rad=Rotation.from_matrix(R0.T @ R1).as_rotvec(),
        delta_bg_camera_rad_s=np.asarray(state['bg']) - np.asarray(start['bg']),
        delta_ba_camera_m_s2=np.asarray(state['ba']) - np.asarray(start['ba']),
        P_diagonal_change=np.diag(np.asarray(state['P']) - np.asarray(start['P'])))
    if 'gravity_world' in start and 'gravity_world' in state:
        out['delta_gravity_world_m_s2'] = np.asarray(state['gravity_world']) - np.asarray(start['gravity_world'])
    if previous_pose is not None:
        ref = np.asarray(previous_pose, dtype=float)
        if ref.shape != (4, 4):
            raise ValueError('previous_pose must be4x4')
        Q = ref[:3, :3].T
        out.update(delta_velocity_previous_camera_m_s=Q @ dv,
            start_velocity_previous_camera_m_s=Q @ np.asarray(start['velocity_world']),
            end_velocity_previous_camera_m_s=Q @ np.asarray(state['velocity_world']))
    return out


def _propagation(start, state, samples, lever, use_accel, elapsed):
    """Recompute only nominal attribution from the exact supplied interval."""
    from main.lio.lio_inertial import propagate_sample, exp
    R = _rotation(start['R_w_c']).copy()
    p, v = (np.array(start[k], dtype=float, copy=True) for k in ('p_w_c', 'velocity_world'))
    bg, ba, g = (np.array(start[k], dtype=float, copy=True) for k in ('bg', 'ba', 'gravity_world'))
    previous = start.get('last_gyro_cam')
    previous = None if previous is None else np.array(previous, dtype=float, copy=True)
    lever = np.zeros(3) if lever is None else _vec(lever, 'lever_arm_camera')
    terms = {name: np.zeros(3) for name in ('raw_specific_force', 'accel_bias', 'gravity', 'lever_arm')}
    duration, count, records = 0., 0, []
    gyro_integral, accel_integral = np.zeros(3), np.zeros(3)
    for sample in samples:
        dt = float(sample['dt'])
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError('diagnostic IMU interval must be positive')
        gyro, accel = _vec(sample['gyro_cam'], 'gyro_cam'), _vec(sample['accel_cam'], 'accel_cam')
        if count < 64:
            records.append(dict(dt_s=dt, gyro_camera_rad_s=gyro.copy(), accel_camera_m_s2=accel.copy()))
        if previous is None:
            previous = gyro.copy()
        omega, omega0 = gyro - bg, previous - bg
        Rn, pn, vn, _, _ = propagate_sample(R, p, v, bg, ba, g, gyro, accel, previous,
                                           dt, lever, bool(use_accel), len(start['P']))
        if use_accel:
            midpoint = R @ exp(omega * (.5 * dt))
            terms['raw_specific_force'] += midpoint @ accel * dt
            terms['accel_bias'] -= midpoint @ ba * dt
            terms['gravity'] += g * dt
            terms['lever_arm'] += R @ np.cross(omega0, lever) - Rn @ np.cross(omega, lever)
        count += 1
        duration += dt
        gyro_integral += gyro * dt
        accel_integral += accel * dt
        R, p, v, previous = Rn, pn, vn, gyro.copy()
    if not count:
        dt = float(elapsed or 0.)
        p = p + v * dt
    actual_dv = np.asarray(state['velocity_world']) - np.asarray(start['velocity_world'])
    explained = sum(terms.values(), np.zeros(3))
    return dict(model='midpoint_imu' if count and use_accel else 'world_constant_velocity',
        imu_samples=count, imu_duration_s=duration, supplied_interval_s=elapsed,
        imu_sample_records=records, imu_sample_records_truncated=count > len(records),
        accel_translation_applied=bool(count and use_accel), lever_arm_camera_m=lever.copy(),
        gyro_camera_mean_rad_s=gyro_integral / duration if duration else None,
        accel_camera_mean_m_s2=accel_integral / duration if duration else None,
        gyro_raw_integral_camera_rad=gyro_integral,
        gyro_bias_integral_camera_rad=-bg * duration,
        delta_velocity_terms_world_m_s=terms,
        delta_velocity_terms_start_camera_m_s={key: np.asarray(start['R_w_c']).T @ value for key, value in terms.items()},
        delta_velocity_terms_sum_world_m_s=explained,
        delta_velocity_reconstruction_error_m_s=float(np.linalg.norm(actual_dv - explained)),
        replay_velocity_error_m_s=float(np.linalg.norm(np.asarray(state['velocity_world']) - v)),
        replay_position_error_m=float(np.linalg.norm(np.asarray(state['p_w_c']) - p)),
        replay_rotation_error_deg=float(np.degrees(Rotation.from_matrix(R.T @ np.asarray(state['R_w_c'])).magnitude())),
        note='Actual model attribution; gravity/ba/attitude are correlated estimates, not truth. Camera gyro/accel were transformed by loader calibration.')


def _symmetric(a):
    return .5 * (a + a.T)


def _directional(information, state, previous_pose, reference_label='current_state'):
    a = np.asarray(information, dtype=float)
    if a.ndim != 2 or a.shape[0] != a.shape[1] or a.shape[0] < 6:
        raise ValueError('pose information must be6x6 or full state square')
    ids = np.arange(6) if len(a) == 6 else np.r_[0:3, 6:9]
    a = _symmetric(a[np.ix_(ids, ids)])
    A, B, C = a[:3, :3], a[:3, 3:], a[3:, 3:]
    rotation = _symmetric(A - B @ np.linalg.pinv(C, rcond=1e-10) @ B.T)
    translation = _symmetric(C - B.T @ np.linalg.pinv(A, rcond=1e-10) @ B)
    te, tv = np.linalg.eigh(translation)
    re, rv = np.linalg.eigh(rotation)
    Q = np.asarray(state['R_w_c']) if previous_pose is None else np.asarray(previous_pose)[:3, :3]
    tc = Q.T @ translation @ Q
    return dict(pose_information=a, rotation_schur_camera=rotation,
        rotation_eigenvalues=re, rotation_axes_camera=rv,
        translation_schur_world=translation, translation_schur_reference_camera=tc,
        translation_eigenvalues=te, translation_axes_world=tv,
        translation_axes_reference_camera=Q.T @ tv,
        reference_camera=reference_label if previous_pose is None else 'previous_camera',
        forward_translation_information=float(tc[2, 2]),
        translation_min_max_ratio=float(te[0] / max(abs(float(te[-1])), 1e-30)),
        note='Schur removes rotation/translation nuisance separately. Mixed6D eigenvalues are not a calibrated observability test.')


def _measurement(state, start, previous_pose, H, R, K, innovation, plane_information, metadata):
    result = {}
    # Fusion has already injected its new nominal; H and information still
    # differentiate the solve's prior. Keep that chart explicit in diagnostics.
    linearization = state if start is None else start
    reference_label = 'current_state' if start is None else 'solve_prior'
    if plane_information is not None:
        result['plane_normal_information'] = _directional(plane_information, linearization, previous_pose, reference_label)
        precision = metadata.get('point_precision_sum')
        if precision is not None and np.isfinite(float(precision)) and float(precision) > 0:
            result['plane_normal_information_normalized'] = _directional(
                np.asarray(plane_information, dtype=float) / float(precision), linearization, previous_pose, reference_label)
            result['plane_normalization_precision_sum'] = float(precision)
            result['plane_normalized_semantics'] = 'Weighted geometry divided by actual sumprecision; not a covariance or extra information.'
    h = None if H is None else np.asarray(H, dtype=float)
    noise = None if R is None else np.asarray(R, dtype=float)
    gain = None if K is None else np.asarray(K, dtype=float)
    if h is not None:
        if h.ndim != 2 or h.shape[1] != len(state['P']):
            raise ValueError('H dimensions disagree with state')
        result.update(H_shape=list(h.shape), H=h.copy() if len(h) <= 12 else None)
        if (innovation is None and 'measurement_rhs' in metadata
                and 'linearization_delta' in metadata and len(h) <= 12):
            rhs = np.asarray(metadata['measurement_rhs'], dtype=float)
            y = np.linalg.lstsq(h.T, rhs, rcond=1e-12)[0]
            error = float(np.linalg.norm(h.T @ y - rhs))
            result['compressed_rhs_reconstruction_error'] = error
            if error <= 1e-7 * max(1., float(np.linalg.norm(rhs))):
                innovation = y + h @ np.asarray(metadata['linearization_delta'], dtype=float)
                result['innovation_origin'] = 'compressed_rhs_plus_H_linearization_delta'
            else:
                result['innovation_unavailable_reason'] = 'rhs_outside_compressed_information_support'
    if noise is not None:
        result.update(R_shape=list(noise.shape), R=noise.copy() if len(noise) <= 12 else None)
    if gain is not None:
        if gain.ndim != 2 or gain.shape[0] != len(state['P']):
            raise ValueError('K dimensions disagree with state')
        result.update(K_shape=list(gain.shape), K=gain.copy() if gain.shape[1] <= 12 else None,
            K_row_blocks={name: dict(frobenius=float(np.linalg.norm(gain[i:i + 3])),
                max_abs=float(np.max(np.abs(gain[i:i + 3]))) if gain.shape[1] else 0.)
                for name, i in BLOCKS if i + 3 <= len(gain)})
        if innovation is not None:
            r = np.asarray(innovation, dtype=float)
            result['innovation'] = r.copy() if r.size <= 12 else None
            result['K_innovation'] = gain @ r
        if h is not None:
            response = gain @ h
            result['K_H_theta_position_response_blocks'] = {
                f'{name}__{column}': response[i:i + 3, j:j + 3].copy()
                for name, i in BLOCKS if i + 3 <= len(gain)
                for column, j in (('theta', 0), ('position', 6))}
    if h is not None and noise is not None and len(h) <= 12 and len(h):
        if noise.shape != (len(h), len(h)):
            raise ValueError('R dimensions disagree with H')
        weighted = np.linalg.pinv(_symmetric(noise), rcond=1e-12)
        info = _symmetric(h.T @ weighted @ h)
        result['effective_measurement_information'] = _directional(info, linearization, previous_pose, reference_label)
        if start is not None:
            result['prior_innovation_covariance'] = h @ np.asarray(start['P']) @ h.T
    return result


def _clean(value):
    if isinstance(value, np.ndarray):
        return _clean(value.tolist())
    if isinstance(value, np.generic):
        return _clean(value.item())
    if isinstance(value, float):
        return value if np.isfinite(value) else None
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    if value is None or isinstance(value, (str, int, bool)):
        return value
    return str(value)[:256]


def capture(owner, frame, stage, state, *, start=None, previous_pose=None, dt=None,
            metadata=None, H=None, R=None, K=None, innovation=None, plane_information=None):
    """Safe diagnostic boundary. Return the independent record, or None.

    Only this optional diagnostic catches its errors; propagation/fusion calls
    must remain outside this function. No attributes of owner/state are written.
    """
    if not selected(owner, frame):
        return None
    try:
        meta = {} if metadata is None else dict(metadata)
        samples = meta.pop('imu_samples', None)
        record = dict(schema_version=1, frame=int(frame), stage=str(stage),
            world_version=int(getattr(owner, '_loop_pose_version', 0)),
            coordinate_convention=dict(attitude='R_world_camera; right camera error',
                velocity_position_gravity='world coordinates', gyro_accel_bias='calibrated camera-rig coordinates',
                forward_axis='camera(0,0,1); gravity direction is not assumed'),
            state=_state_record(state), dt_s=dt, metadata=meta)
        if start is not None:
            record['start'] = _state_record(start)
            record['change'] = _delta(start, state, previous_pose)
        if str(stage) == 'propagation' and start is not None:
            if samples is None or isinstance(samples, (int, np.integer)):
                record['propagation'] = dict(available=False, reason='actual_samples_not_supplied', imu_samples=samples)
            else:
                record['propagation'] = _propagation(start, state, samples,
                    meta.get('lever_arm_camera'), bool(meta.get('use_accel_translation', False)), dt)
        measurement = _measurement(state, start, previous_pose, H, R, K, innovation, plane_information, meta)
        if measurement:
            record['measurement'] = measurement
        independent = _clean(record)
        print('Frontend: NativeMotionDiag ' + json.dumps(independent, allow_nan=False, separators=(',', ':')), flush=True)
        return independent
    except Exception as error:
        try:
            print('Frontend: NativeMotionDiagError ' + json.dumps(dict(frame=int(frame), stage=str(stage),
                error_type=type(error).__name__, error=str(error)[:256]), separators=(',', ':')), flush=True)
        except Exception:
            pass
        return None
