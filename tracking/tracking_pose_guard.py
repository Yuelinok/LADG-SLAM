"""Gyro-relative visual rotation prior and transactional output validation.

No ground truth is read. The gyro reference is captured BEFORE registration;
its relative covariance excludes the shared absolute attitude uncertainty.
"""
import json

import numpy as np
import torch
from scipy.spatial.transform import Rotation

GYRO = 'use_tracking_gyro_constraint'
DEPTH = 'use_tracking_depth_guard'
HISTORY = 'tracking_rotation_history'
CONTEXT = '_tracking_pose_guard'


def validate_config(config):
    cfg = config.get('Training', {})
    flags = (GYRO, DEPTH, 'use_tracking_depth_normalization', 'use_lio_tracking_adaptive_covariance',
             'use_tracking_common_depth_guard')
    for key in flags:
        if not isinstance(cfg.get(key, False), bool):
            raise ValueError(key + ' must be boolean')
    defaults = dict(tracking_gyro_std_floor_deg=.08, tracking_gyro_prior_weight=.01,
        tracking_gyro_gate_sigma=3., tracking_gyro_gate_min_deg=.25,
        tracking_gyro_window_frames=30, tracking_gyro_window_min_frames=5,
        tracking_gyro_window_deg=.30, tracking_gyro_window_weight=.01,
        tracking_gyro_window_coherence=.60, tracking_gyro_max_gap_frames=5,
        tracking_pose_guard_log_interval=10, tracking_depth_huber_m=.10,
        tracking_depth_min_pixels=100, tracking_depth_loss_weight=.005,
        tracking_depth_guard_error_cap_m=2., tracking_depth_guard_abs_m=.03,
        tracking_depth_guard_relative=.03, tracking_depth_guard_invalid_increase=.01,
        tracking_common_depth_abs_m=.03, tracking_common_depth_relative=.03,
        tracking_common_depth_max_lost_fraction=.01,
        lio_tracking_sync_rot_noise_deg_sqrt_s=.05,
        lio_tracking_sync_pos_noise_m_sqrt_s=.02, lio_tracking_sync_delta_scale=1.)
    if not any(cfg.get(k, False) for k in flags) and not cfg.get('use_lio_direct_rotation_budget', False):
        return
    if cfg.get('use_tracking_common_depth_guard', False) and not cfg.get(DEPTH, False):
        raise ValueError('Common depth guard requires ' + DEPTH)
    if cfg.get('tracking_common_depth_max_lost_fraction', .01) > 1.:
        raise ValueError('tracking_common_depth_max_lost_fraction must be <= 1')
    for key, default in defaults.items():
        value = cfg.get(key, default)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value) or value <= 0:
            raise ValueError(key + ' must be finite and positive')
        if (key.endswith('frames') or key.endswith('pixels') or key.endswith('interval')) and int(value) != value:
            raise ValueError(key + ' must be an integer')
    if not 0 < cfg.get('tracking_gyro_window_coherence', .6) <= 1:
        raise ValueError('tracking_gyro_window_coherence must be in (0, 1]')
    if cfg.get('tracking_gyro_window_min_frames', 5) >= cfg.get('tracking_gyro_window_frames', 30):
        raise ValueError('tracking_gyro_window_min_frames must be smaller than window_frames')
    if cfg.get(GYRO, False) and cfg.get('use_gaussian_tracking_fixed_rotation', False):
        raise ValueError('Gyro visual constraint and fixed tracking rotation are separate experiments')


def capture_gyro_relative(owner, previous_frame, frame, start_R, prior_bg_cov, samples):
    """Propagate [relative right-attitude error, camera gyro-bias error]."""
    from main.lio.lio_inertial import right_jacobian
    cfg, state = owner.config['Training'], owner.lio_state
    record = dict(frame=int(frame), previous_frame=int(previous_frame), valid=False, reason='missing_imu')
    state['tracking_gyro_prediction'] = record
    if not samples:
        return
    covariance = np.zeros((6, 6)); covariance[3:, 3:] = prior_bg_cov
    bg = np.asarray(state['bg'], dtype=float)
    sigma_g = float(cfg.get('lio_eskf_gyro_noise', .01))
    sigma_bg = 0. if cfg.get('use_lio_fixed_gyro_bias', False) else float(cfg.get('lio_eskf_gyro_bias_noise', .0005))
    total_dt = 0.
    for sample in samples:
        dt, gyro = float(sample['dt']), np.asarray(sample['gyro_cam'], dtype=float)
        if dt <= 0 or gyro.shape != (3,) or not np.isfinite(np.r_[dt, gyro]).all():
            record['reason'] = 'invalid_imu'; return
        omega_dt = (gyro - bg) * dt
        dR = Rotation.from_rotvec(omega_dt).as_matrix(); Jr = right_jacobian(omega_dt)
        F = np.eye(6); F[:3, :3] = dR.T; F[:3, 3:] = -Jr * dt
        Q = np.zeros((6, 6)); Q[:3, :3] = sigma_g**2 * dt**2 * (Jr @ Jr.T)
        Q[3:, 3:] = sigma_bg**2 * dt * np.eye(3)
        covariance = F @ covariance @ F.T + Q; total_dt += dt
    relative = np.asarray(start_R).T @ state['R_w_c']
    if not np.isfinite(covariance).all() or not np.isfinite(relative).all():
        record['reason'] = 'invalid_prediction'; return
    record.update(valid=True, reason='propagated', delta_R=relative.copy(), start_R=np.array(start_R, copy=True),
                  covariance=.5 * (covariance[:3, :3] + covariance[:3, :3].T), dt=total_dt)


def so3_log_tensor(R):
    """Stable single-matrix log, including identity and rotations near pi.

    Select the quaternion formula with the largest denominator on device;
    all unselected sqrt/division branches remain finite for autograd.
    """
    d = R.diagonal()
    sq = torch.stack((1+d[0]+d[1]+d[2], 1+d[0]-d[1]-d[2],
                      1-d[0]+d[1]-d[2], 1-d[0]-d[1]+d[2])).clamp_min(1e-12)
    a, b, c = R[2, 1]-R[1, 2], R[0, 2]-R[2, 0], R[1, 0]-R[0, 1]
    xy, xz, yz = R[0, 1]+R[1, 0], R[0, 2]+R[2, 0], R[1, 2]+R[2, 1]
    candidates = torch.stack((torch.stack((sq[0], a, b, c)), torch.stack((a, sq[1], xy, xz)),
                              torch.stack((b, xy, sq[2], yz)), torch.stack((c, xz, yz, sq[3]))))
    candidates = candidates / (2 * torch.sqrt(sq)[:, None])
    q = candidates[sq.argmax()]
    q = torch.where(q[0] < 0, -q, q)
    sine = q[1:].square().sum().clamp_min(1e-16).sqrt()
    return q[1:] * (2 * torch.atan2(sine, q[0]) / sine)


class TrackingPoseGuard:
    @classmethod
    def begin(cls, owner, previous, view, using_lio):
        cfg = owner.config['Training']
        if not using_lio or getattr(owner, 'use_oxts_pose', False) or not (
                cfg.get(GYRO, False) or cfg.get(DEPTH, False)
                or cfg.get('use_lio_direct_rotation_budget', False)):
            return None
        obj = cls(owner, previous, view)
        setattr(view, CONTEXT, obj)
        return obj

    def __init__(self, owner, previous, view):
        from tracking.tracking_checkpoint_guard import save_state
        from tracking.tracking_lidar_validation import camera_w2c
        from tracking.tracking_depth import FixedDepthCheck
        self.owner, self.view, self.cfg = owner, view, owner.config['Training']
        self.frame = int(view.uid); self.state = owner.lio_state
        self.initial_state = save_state(view); self.initial_w2c = camera_w2c(view)
        from main.lio.lio_rotation_budget import VisualRotationBudget
        self.rotation_budget = VisualRotationBudget.create(owner, view, self.initial_w2c)
        self.depth = FixedDepthCheck(view, owner.config) if self.cfg.get(DEPTH, False) else None
        self.R = None; self.history = []; self.cache_pose = None; self.cache_result = None
        self.cache_package = None
        self.gyro_reason = 'disabled'; self.reset_reason = None
        self.version = int(getattr(owner, '_loop_pose_version', 0))
        pred = self.state.get('tracking_gyro_prediction', {})
        if self.cfg.get(GYRO, False):
            self.gyro_reason = pred.get('reason', 'missing_prediction')
            if (pred.get('valid') and pred.get('frame') == self.frame
                    and pred.get('previous_frame') == int(previous.uid)):
                # Relative gyro motion also works with separate LIO/Gaussian
                # worlds: never copy an absolute independent LIO rotation.
                previous_R = camera_w2c(previous)[:3, :3].T
                self.R = previous_R @ pred['delta_R']
                covariance = pred['covariance'] + np.eye(3) * np.deg2rad(self.cfg.get('tracking_gyro_std_floor_deg', .08))**2
                values, axes = np.linalg.eigh(.5 * (covariance + covariance.T))
                covariance = (axes * np.maximum(values, 1e-12)) @ axes.T
                self.sigma = np.sqrt(np.diag(covariance))
                self.precision = torch.as_tensor(np.linalg.inv(covariance), device=view.R.device, dtype=view.R.dtype)
                self.R_tensor = torch.as_tensor(self.R.copy(), device=view.R.device, dtype=view.R.dtype)
                gravity = previous_R @ pred['start_R'].T @ np.asarray(self.state['gravity_world'])
                up = -gravity / max(np.linalg.norm(gravity), 1e-12)
                forward = self.R[:, 2] - up * (up @ self.R[:, 2])
                if np.linalg.norm(forward) < 1e-6:
                    forward = self.R[:, 0] - up * (up @ self.R[:, 0])
                forward /= np.linalg.norm(forward)
                self.basis = np.column_stack((np.cross(forward, up), forward, up))
                history = self.state.get(HISTORY, {})
                self.history = history.get('entries', [])
                if (history.get('version') != self.version or history.get('initialized') != bool(self.state.get('bias_initialized'))):
                    self.history = []; self.reset_reason = 'world_or_initialization_changed'
                elif self.history and not 0 < self.frame-self.history[-1][0] <= self.cfg.get('tracking_gyro_max_gap_frames', 5):
                    self.history = []; self.reset_reason = 'frame_gap_or_replay'
                self.history = [e for e in self.history if self.frame-e[0] < self.cfg.get('tracking_gyro_window_frames', 30)]
                projected = np.array([self.basis.T @ e[1] for e in self.history]).reshape(-1, 3)
                self.past = projected.sum(axis=0)
                coherence = np.abs(self.past) / np.maximum(np.abs(projected).sum(axis=0), 1e-12)
                self.directions = (coherence >= self.cfg.get('tracking_gyro_window_coherence', .6)) & (
                    len(self.history) >= self.cfg.get('tracking_gyro_window_min_frames', 5))
                self.basis_tensor = torch.as_tensor(self.basis.T @ self.R, device=view.R.device, dtype=view.R.dtype)
                self.sign = torch.as_tensor(np.sign(self.past), device=view.R.device, dtype=view.R.dtype)
                self.remaining = np.maximum(np.deg2rad(self.cfg.get('tracking_gyro_window_deg', .3))-np.abs(self.past), 0.)
                self.remaining_tensor = torch.as_tensor(self.remaining, device=view.R.device, dtype=view.R.dtype)
                self.direction_tensor = torch.as_tensor(self.directions, device=view.R.device)
                self.baseline_error = Rotation.from_matrix(self.R.T @ self.initial_w2c[:3, :3].T).as_rotvec()
                self.gyro_reason = 'relative_gyro'
            elif pred.get('valid'):
                self.gyro_reason = 'stale_prediction'

    def loss(self, current_w2c):
        budget_loss = None
        if self.rotation_budget is not None:
            budget_loss = self.cfg.get('tracking_gyro_window_weight', .01) * self.rotation_budget.loss(
                current_w2c) / np.deg2rad(self.cfg.get('tracking_gyro_std_floor_deg', .08))**2
        if self.R is None:
            return budget_loss
        error = so3_log_tensor(self.R_tensor.T @ current_w2c[:3, :3].T)
        prior = self.cfg.get('tracking_gyro_prior_weight', .01) * (error @ self.precision @ error) / 3.
        axis_error = self.basis_tensor @ error
        over = torch.relu(self.sign * axis_error - self.remaining_tensor)
        window = torch.where(self.direction_tensor, over, torch.zeros_like(over)).square().sum()
        if budget_loss is not None:
            return prior + budget_loss
        return prior + self.cfg.get('tracking_gyro_window_weight', .01) * window / np.deg2rad(
            self.cfg.get('tracking_gyro_std_floor_deg', .08))**2

    def rotation_check(self, w2c):
        if w2c.shape != (4, 4) or not np.isfinite(w2c).all():
            return dict(accepted=False, reason='invalid_pose', available=False)
        budget = self.rotation_budget.check(w2c) if self.rotation_budget is not None else None
        if self.R is None:
            if budget is not None:
                return dict(accepted=budget['accepted'], available=budget['available'],
                            reason=budget['reason'], rotation_budget=budget)
            return dict(accepted=True, reason=self.gyro_reason, available=False)
        error = Rotation.from_matrix(self.R.T @ w2c[:3, :3].T).as_rotvec()
        # If registration already lies outside the gyro gate, permit visual
        # recovery but never allow it to push further outside in that direction.
        gate = np.maximum(np.deg2rad(self.cfg.get('tracking_gyro_gate_min_deg', .25)),
                          self.cfg.get('tracking_gyro_gate_sigma', 3.) * self.sigma)
        frame_ok = np.all(np.abs(error) <= np.maximum(gate, np.abs(self.baseline_error)) + 1e-6)
        projection = self.basis.T @ self.R
        axis, baseline = projection @ error, projection @ self.baseline_error
        allowed = np.maximum(self.remaining, np.sign(self.past) * baseline)
        window_ok = np.all(~self.directions | (np.sign(self.past)*axis <= allowed + np.deg2rad(.005)))
        # Use ONE committed net history across registration and tracking.
        # Preserve the existing per-frame gyro innovation gate.
        if budget is not None:
            window_ok = budget['accepted']
        return dict(accepted=bool(frame_ok and window_ok), available=True,
                    reason='passed' if frame_ok and window_ok else 'gyro_frame' if not frame_ok else
                        'rotation_budget' if budget is not None else 'gyro_window',
                    innovation_deg=np.rad2deg(error).tolist(), relative_std_deg=np.rad2deg(self.sigma).tolist(),
                    axis_window_deg=np.rad2deg(self.past+axis).tolist(), constrained_axes=self.directions.tolist(),
                    window_mode='shared_rotation_budget' if budget is not None else 'tracking_history',
                    rotation_budget=budget)

    def evaluate(self, package, pose=None):
        from tracking.tracking_lidar_validation import camera_w2c
        pose = camera_w2c(self.view) if pose is None else np.asarray(pose)
        rotation = self.rotation_check(pose)
        depth = self.depth.check(package) if self.depth is not None else dict(accepted=True, reason='disabled')
        accepted = rotation['accepted'] and depth['accepted']
        result = dict(accepted=bool(accepted), reason='passed' if accepted else
                      rotation['reason'] if not rotation['accepted'] else depth['reason'], rotation=rotation, depth=depth)
        if package is None or package.get('render_failed', False):
            result.update(accepted=False, reason='render_failed')
        self.cache_pose, self.cache_result = pose.copy(), result
        self.cache_package = None if package is None else {
            key: value.detach() if torch.is_tensor(value) else value for key, value in package.items()}
        return result

    def observe_initial(self, package):
        if self.depth is not None and self.depth.baseline is None:
            self.evaluate(package, self.initial_w2c)

    @torch.no_grad()
    def finalize(self, package):
        """Validate the actual final/rolled-back pose, then commit history once."""
        from tracking.tracking_checkpoint_guard import restore_state
        from tracking.tracking_lidar_validation import camera_w2c
        pose = camera_w2c(self.view)
        if self.cache_pose is None or not np.array_equal(self.cache_pose, pose):
            package = self.owner._render_tracking_viewpoint(self.view, remap_visibility=False)
            result = self.evaluate(package, pose)
        else:
            result = self.cache_result
            package = self.cache_package
        rejected = not result['accepted']
        if rejected:
            restore_state(self.view, self.initial_state)
            pose = camera_w2c(self.view)
            package = self.owner._render_tracking_viewpoint(self.view, remap_visibility=False)
        # Commit ONLY the final accepted pose. Includes direct/ICP and visual
        # contributions relative to the same gyro prediction, even on rollback.
        if self.R is not None:
            prior = self.state.get(HISTORY, {}).get('entries', [])
            if not prior or prior[-1][0] != self.frame:
                residual = Rotation.from_matrix(self.R.T @ pose[:3, :3].T).as_rotvec()
                entries = self.history + [(self.frame, self.R @ residual)]
                self.state[HISTORY] = dict(entries=entries, version=self.version,
                    initialized=bool(self.state.get('bias_initialized')))
        else:
            self.state.pop(HISTORY, None)
        # Covariance describes the committed pose, not the rejected candidate.
        depth = (self.depth.check(package) if rejected and self.depth is not None else result['depth'])
        quality = 2.
        if depth.get('before', {}).get('available') and depth.get('after', {}).get('available'):
            increase = max(0., depth['after']['score_m'] - depth['before']['score_m'])
            quality = 1. + min(3., increase/max(depth.get('allowance_m', .03), 1e-6))
            common = depth['after'].get('common', {})
            if common.get('available', False):
                increase = max(0., common['after_l1_m'] - common['before_l1_m'])
                quality = max(quality, 1. + min(3., increase/max(common['allowance_m'], 1e-6)))
        self.view._tracking_sync_quality_scale = quality
        diagnostic = dict(frame=self.frame, gyro_reason=self.gyro_reason, history_frames=len(self.history),
                          history_reset=self.reset_reason, rolled_back=rejected, validation=result,
                          final_rotation=self.rotation_check(pose), sync_quality_scale=quality)
        self.view._tracking_pose_guard_diagnostic = diagnostic
        full_log = self.cfg.get('tracking_pose_guard_log', True)
        if rejected or (full_log and self.frame % int(self.cfg.get('tracking_pose_guard_log_interval', 10)) == 0):
            console = diagnostic if full_log else dict(
                frame=self.frame, rolled_back=True, gyro_reason=self.gyro_reason,
                validation=dict(accepted=False, reason=result['reason']))
            print('Frontend: TrackingPoseGuard ' + json.dumps(console, allow_nan=False), flush=True)
        return package, ('tracking_' + result['reason'] if rejected else None)


def log_tracking_sync(frame, cfg, record):
    if (cfg.get('use_lio_tracking_sync_diagnostics', True)
            and int(frame) % int(cfg.get('tracking_pose_guard_log_interval', 10)) == 0):
        print('Frontend: LIOTrackingSync ' + json.dumps(dict(frame=int(frame), **record), allow_nan=False), flush=True)
