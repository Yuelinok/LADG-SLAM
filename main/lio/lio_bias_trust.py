"""Conservative directional gyro-bias learning, with a consistent Joseph update.

Motion diversity is a *permission to learn*, not proof of observability. In a
moving vehicle a smooth map error is indistinguishable from a gyro bias using
only the map residual. Require changing raw angular rates and angular geometry
before allowing that residual to calibrate the IMU. Static calibration remains
the responsibility of the existing stationary initializer.
"""
import json
import numpy as np

SWITCH = 'use_lio_bias_trust'
PREFIX = 'lio_bias_trust_'
HISTORY = 'gyro_bias_motion_history'
DEFAULTS = dict(window_frames=30, min_frames=10, min_duration_s=1.,
                excitation_floor_deg_s=.2, excitation_full_deg_s=1.,
                geometry_ratio=.1, innovation_deg=.5,
                max_rate_rad_s2=.0002, online_rate_scale=1., init_fit_std_rad_s=.005,
                min_icp_fitness=.6, max_icp_rmse_m=.3,
                log_interval=10)


def enabled(cfg):
    return bool(cfg.get(SWITCH, False) and not cfg.get('use_lio_fixed_gyro_bias', False)
                and not cfg.get('use_lio_gyro_rotation_only', False))


def options(cfg):
    return {k: cfg.get(PREFIX + k, v) for k, v in DEFAULTS.items()}


def validate_config(config):
    cfg = config['Training']
    if not isinstance(cfg.get(SWITCH, False), bool):
        raise ValueError(SWITCH + ' must be boolean')
    if not cfg.get(SWITCH, False):
        return
    opt = options(cfg)
    for key, value in opt.items():
        if isinstance(value, bool) or not np.isfinite(value) or value <= 0:
            raise ValueError(PREFIX + key + ' must be finite and positive')
        if key.endswith('frames') or key == 'log_interval':
            if int(value) != value:
                raise ValueError(PREFIX + key + ' must be an integer')
    if (opt['min_frames'] > opt['window_frames'] or opt['geometry_ratio'] > 1 or opt['min_icp_fitness'] > 1
            or opt['excitation_floor_deg_s'] >= opt['excitation_full_deg_s']):
        raise ValueError('Invalid gyro bias trust window or directional thresholds')
    if cfg.get('use_lio_eskf_roll_stability_constraint', False):
        raise ValueError(SWITCH + ' cannot use post-solve roll replacement')


def capture_motion(owner, previous_frame, frame, samples):
    cfg, state = owner.config['Training'], owner.lio_state
    if not enabled(cfg):
        return
    owner._gyro_bias_icp_geometry = []
    history = state.get(HISTORY, [])
    if history and history[-1][0] != int(previous_frame):
        history = []
    dt = np.asarray([s['dt'] for s in samples], dtype=float)
    rates = np.asarray([s['gyro_cam'] for s in samples], dtype=float)
    if (not len(dt) or not np.isfinite(dt).all() or (dt <= 0).any()
            or rates.shape != (len(dt), 3) or not np.isfinite(rates).all()):
        state[HISTORY] = []
        return
    # One independent time interval per frame; ICP retries/IEKF iterations do
    # not extend this window. A constant gyro bias cancels when centering rates.
    history = history + [(int(frame), float(dt.sum()), np.average(rates, axis=0, weights=dt))]
    state[HISTORY] = history[-int(options(cfg)['window_frames']):]


def excitation(rates, durations, opt):
    rates, durations = np.asarray(rates), np.asarray(durations)
    if len(rates) < opt['min_frames'] or durations.sum() < opt['min_duration_s']:
        return np.zeros((3, 3)), np.zeros(3)
    centered = rates - np.average(rates, axis=0, weights=durations)
    C = (centered.T * durations) @ centered / durations.sum()
    values, axes = np.linalg.eigh(.5 * (C + C.T))
    std = np.rad2deg(np.sqrt(np.maximum(values, 0.)))
    weights = np.clip((std - opt['excitation_floor_deg_s']) /
                      (opt['excitation_full_deg_s'] - opt['excitation_floor_deg_s']), 0., 1.)
    # Return the square root; E G E restricts learning to the excited subspace.
    return (axes * np.sqrt(weights)) @ axes.T, std


def geometry(pose_information, opt):
    from main.lio.lio_direct_rotation import angular_geometry
    if pose_information is None:
        return np.zeros((3, 3)), np.zeros(3)
    values, axes, weakness = angular_geometry(pose_information, opt['geometry_ratio'])
    return (axes * (1. - weakness)) @ axes.T, values


def log_record(owner, record, force=False):
    owner._last_lio_bias_trust = record
    cfg = owner.config['Training']
    if force or (cfg.get('lio_detailed_guard_logs', True)
                 and record['frame'] % int(options(cfg)['log_interval']) == 0):
        from main.lio.lio_bias_diagnostics import _clean
        from utils.logging_utils import Log
        from rich.text import Text
        Log(Text('LIOBiasTrust ' + json.dumps(_clean(record), allow_nan=False)), tag='Frontend')


class BiasTrust:
    def __init__(self, owner, frame, source, prior_P):
        self.owner, self.frame, self.source = owner, int(frame), source
        self.state, self.opt = owner.lio_state, options(owner.config['Training'])
        # Limit accumulated map-driven bias updates while leaving initialization unchanged.
        self.opt['max_rate_rad_s2'] *= self.opt['online_rate_scale']
        self.P = np.array(prior_P, copy=True)
        self.bg = np.array(self.state['bg'], copy=True)
        history = self.state.get(HISTORY, [])
        self.fresh = bool(history and history[-1][0] == self.frame)
        self.history_frames = len(history)
        self.window_duration = sum(e[1] for e in history)
        self.E, self.std = excitation([e[2] for e in history], [e[1] for e in history], self.opt)
        self.dt = history[-1][1] if self.fresh else 0.
        self.G = np.zeros((3, 3))
        self.window_scale = None
        self.iterations = []

    @classmethod
    def create(cls, owner, frame, source, prior_P):
        return cls(owner, frame, source, prior_P) if enabled(owner.config['Training']) else None

    def prepare(self, pose_information, rotation_innovation, *, geometry_weight=None):
        # Auxiliary constraints may reuse this frame's accepted calibration
        # evidence, but must not invent angular map information of their own.
        if geometry_weight is None:
            self.G, self.values = geometry(pose_information, self.opt)
            self.geometry_kind = 'angular_information'
        else:
            self.G = np.array(geometry_weight, dtype=float, copy=True)
            self.values = np.linalg.eigvalsh(self.G)
            self.geometry_kind = 'reused_directional_weight'
        quality_ok = True
        if self.source == 'pose_observation_eskf':
            fitness = float(getattr(self.owner, '_last_lio_icp_fitness', 0.))
            rmse = float(getattr(self.owner, '_last_lio_icp_rmse', float('inf')))
            quality_ok = bool(np.isfinite(fitness) and np.isfinite(rmse)
                and fitness >= self.opt['min_icp_fitness'] and rmse <= self.opt['max_icp_rmse_m'])
            if not quality_ok:
                self.G[:] = 0.
        self.M = self.E @ self.G @ self.E
        # Keep covariance-aware pose fusion intact; only calibration gain rows
        # are attenuated. Missing geometry must never mean 'all axes reliable'.
        reason = 'directional'
        if not self.state.get('bias_initialized', False):
            self.M[:] = 0.; reason = 'awaiting_initialization'
        elif not self.fresh:
            self.M[:] = 0.; reason = 'missing_current_imu'
        elif pose_information is None and geometry_weight is None:
            reason = 'missing_angular_geometry'
        elif not quality_ok:
            reason = 'icp_calibration_quality'
        elif np.linalg.norm(self.M) < 1e-12:
            reason = 'no_supported_excitation'
        angle = np.linalg.norm(rotation_innovation)
        self.M *= min(1., np.deg2rad(self.opt['innovation_deg']) / max(angle, 1e-12))
        self.reason = reason

    def filter_gain(self, gain, innovation, window_scale=None):
        gain = gain.copy()
        raw = gain[9:12] @ innovation
        gain[9:12] = self.M @ gain[9:12]
        candidate = gain[9:12] @ innovation
        # Bound TOTAL bias change from the fixed propagated prior, not the
        # individual IEKF increment. Apply the bound to gain, before Joseph.
        limit = self.opt['max_rate_rad_s2'] * self.dt
        scale = min(1., limit / max(float(np.linalg.norm(candidate)), 1e-15))
        gain[9:12] *= scale
        before_window = gain[9:12] @ innovation
        self.window_scale = None if window_scale is None else np.array(window_scale, copy=True)
        if self.window_scale is not None:
            # Attenuating before the rate cap would have no effect whenever
            # both candidates still saturate it. Never rescale back up after
            # this directional reduction. Mean and Joseph use this final K.
            gain[9:12] *= self.window_scale[:, None]
        self.iterations.append(dict(reason=self.reason, raw_delta_bg=raw,
            applied_delta_bg=gain[9:12] @ innovation, gain_rate_scale=scale,
            delta_bg_before_rotation_window=before_window,
            rotation_window_axis_scale=self.window_scale if self.window_scale is not None else np.ones(3),
            geometry_kind=self.geometry_kind,
            learning_matrix=self.M, angular_information_eigenvalues=self.values,
            excitation_std_deg_s=self.std))
        return gain

    def finish(self, accepted, reason, parts=None):
        if accepted:
            geometry = self.G.copy()
            if self.window_scale is not None:
                root = np.sqrt(self.window_scale)
                geometry = root[:, None] * geometry * root[None, :]
            self.state['gyro_bias_geometry'] = dict(frame=self.frame, matrix=geometry)
        record = dict(frame=self.frame, source=self.source, accepted=bool(accepted), reason=reason,
            initialized=bool(self.state.get('bias_initialized')), iterations=self.iterations,
            motion_frames=self.history_frames, motion_duration_s=self.window_duration, frame_dt_s=self.dt,
            prior_bg=self.bg, retained_bg=self.state['bg'],
            prior_bg_variance=np.diag(self.P)[9:12],
            retained_bg_variance=np.diag(self.state['P'])[9:12])
        if parts is not None:
            record['bg_delta_from_rotation_rhs'] = parts[9:12, 0]
            record['bg_delta_from_translation_rhs'] = parts[9:12, 1]
            record['bg_delta_from_prior_rhs'] = parts[9:12, 2]
        log_record(self.owner, record)


def initialize_bias(owner, frame, candidates, rates, durations, poses, noise_cov):
    """Partial gyro calibration, separate from acceptance of v/gravity/ba.

    Uses the propagated bias as prior. Scatter is not divided by sqrt(N):
    consecutive registrations share a map and are not independent samples.
    """
    state, opt = owner.lio_state, options(owner.config['Training'])
    E, std = excitation(rates, durations, opt)
    geometries = [p.get('bg_geometry', np.zeros((3, 3))) for p in poses[1:]]
    G = np.mean(geometries, axis=0) if geometries else np.zeros((3, 3))
    candidates = np.asarray(candidates)
    estimate = np.median(candidates, axis=0)
    scatter = np.sqrt(np.mean((candidates - estimate)**2, axis=0))
    fit = np.minimum(1., opt['init_fit_std_rad_s'] / np.maximum(scatter, 1e-12))**2
    M = E @ G @ E
    # Symmetric attenuation retains the excited subspace.
    M = M @ np.diag(fit) @ M
    prior = np.asarray(state['P'])[9:12, 9:12]
    noise = noise_cov + np.diag(scatter**2)
    gain = M @ np.linalg.solve(prior + noise, prior).T
    innovation = estimate - state['bg']
    scale = min(1., opt['max_rate_rad_s2'] * sum(durations) /
                max(float(np.linalg.norm(gain @ innovation)), 1e-15))
    gain *= scale
    bg = state['bg'] + gain @ innovation
    A = np.eye(3) - gain
    covariance = A @ prior @ A.T + gain @ noise @ gain.T
    record = dict(frame=int(frame), source='dynamic_initialization', accepted=True,
        prior_bg=np.asarray(state['bg']).copy(), candidate_bg=estimate, retained_bg=bg,
        learning_matrix=M, applied_gain=gain, fit_std_rad_s=scatter,
        excitation_std_deg_s=std, gain_rate_scale=scale,
        prior_bg_variance=np.diag(prior), retained_bg_variance=np.diag(covariance))
    return bg, .5 * (covariance + covariance.T), record


def initialization_joint_covariance(state, gain, bg_covariance, endpoint_R, pose_rot_std):
    """Retain prior attitude/bg correlation through partial initialization.

    The endpoint clone adds attitude uncertainty rather than being treated as
    independent evidence that erases the prior's gyro calibration correlation.
    """
    from main.lio.lio_inertial import right_jacobian
    from scipy.spatial.transform import Rotation
    reset = right_jacobian(Rotation.from_matrix(state['R_w_c'].T @ endpoint_R).as_rotvec())
    P = np.asarray(state['P'])
    joint = np.zeros((6, 6))
    joint[:3, :3] = reset @ P[:3, :3] @ reset.T + np.eye(3) * pose_rot_std**2
    joint[:3, 3:] = reset @ P[:3, 9:12] @ (np.eye(3) - gain).T
    joint[3:, :3] = joint[:3, 3:].T
    joint[3:, 3:] = bg_covariance
    return joint


def remember_icp_geometry(owner, frame, result, source_points, target_normals,
                          extrinsic, T_target_camera, T_world_camera):
    """Reuse accepted ICP correspondences; no extra nearest-neighbor search.

    Only point-to-plane fits supply directional evidence here. Robust
    point-to-point, custom or subsequently mixed observations defer bias
    learning until a path with explicit angular geometry succeeds.
    """
    if not enabled(owner.config['Training']):
        return
    pairs = np.asarray(getattr(result, 'correspondence_set', []), dtype=int)
    normals = np.asarray(target_normals)
    if pairs.ndim != 2 or len(pairs) < 6 or normals.ndim != 2 or len(normals) == 0:
        return
    points = np.asarray(source_points)[pairs[:, 0]] @ extrinsic[:3, :3].T + extrinsic[:3, 3]
    normals = normals[pairs[:, 1]]
    J = np.column_stack((np.cross(points, normals @ T_target_camera[:3, :3]), normals))
    if not np.isfinite(J).all():
        return
    records = [r for r in getattr(owner, '_gyro_bias_icp_geometry', []) if r['frame'] == int(frame)]
    records.append(dict(frame=int(frame), pose=np.array(T_world_camera, copy=True), information=J.T @ J))
    owner._gyro_bias_icp_geometry = records[-4:]


def icp_geometry(owner, frame, pose):
    for record in reversed(getattr(owner, '_gyro_bias_icp_geometry', [])):
        if record['frame'] == int(frame) and np.allclose(record['pose'], pose, atol=1e-8, rtol=0.):
            return record['information']
    return None
