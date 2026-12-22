"""Rotation uncertainty for direct point-to-plane updates (no extra gyro factor).

The propagated prior already contains gyro information. A shared uncertain map
rotation adds correlated measurement noise, R = I + H_theta C_map H_theta.T,
to the compressed (at most six row) LiDAR observation. This avoids treating
thousands of points from one biased map as independent attitude evidence.
Translation rows, lever arms and all inertial cross-covariances remain present.
"""
import json

import numpy as np
from scipy.spatial.transform import Rotation

SWITCH = 'use_lio_direct_rotation_guard'
AXIS_SWITCH = 'use_lio_direct_rotation_axis_window'
HISTORY = 'direct_rotation_guard_history'
POSE_IDS = np.r_[0:3, 6:9]
DEFAULTS = dict(
    map_std_deg=0.10,
    weak_std_deg=0.50,
    weak_eigen_ratio=0.05,
    innovation_deg=0.50,
    window_frames=30,
    window_deg=0.30,
    window_std_deg=0.50,
    window_coherence=0.60,
    max_gap_frames=5,
    log_interval=10,
)
PREFIX = 'lio_direct_rotation_'


def validate_config(config):
    from main.lio.lio_rotation_budget import validate_config as validate_budget
    validate_budget(config)
    cfg = config.get('Training', {})
    for switch in (SWITCH, AXIS_SWITCH):
        if not isinstance(cfg.get(switch, False), bool):
            raise ValueError(switch + ' must be a boolean')
    if cfg.get(AXIS_SWITCH, False) and not cfg.get(SWITCH, False):
        raise ValueError(AXIS_SWITCH + ' requires ' + SWITCH)
    if not cfg.get(SWITCH, False):
        return
    for key, default in DEFAULTS.items():
        value = cfg.get(PREFIX + key, default)
        if isinstance(value, bool) or not np.isfinite(float(value)) or float(value) <= 0:
            raise ValueError(PREFIX + key + ' must be finite and positive')
        if key in ('window_frames', 'max_gap_frames', 'log_interval') and int(value) != value:
            raise ValueError(PREFIX + key + ' must be an integer')
        if key in ('weak_eigen_ratio', 'window_coherence') and float(value) > 1:
            raise ValueError(PREFIX + key + ' must be <= 1')


def compress(information, rhs):
    """H.T H = information, H.T y = rhs on the observable pose subspace."""
    block = information[np.ix_(POSE_IDS, POSE_IDS)]
    values, vectors = np.linalg.eigh(.5 * (block + block.T))
    keep = values > max(float(values[-1]) * 1e-12, 1e-14)
    root = np.sqrt(values[keep])
    H = np.zeros((len(root), len(information)))
    H[:, POSE_IDS] = root[:, None] * vectors[:, keep].T
    projection = np.zeros((len(root), len(information)))
    projection[:, POSE_IDS] = vectors[:, keep].T / root[:, None]
    return H, projection @ rhs, projection


def angular_geometry(pose_information, ratio):
    """Rotation observability after marginalizing translation, all in rad^-2.

    A mixed metre/radian six-dimensional condition number cannot identify
    which camera rotation is weak. The Schur complement removes the part
    of the angular evidence that can be explained by changing translation.
    """
    A, B, C = pose_information[:3, :3], pose_information[:3, 3:], pose_information[3:, 3:]
    schur = A - B @ np.linalg.pinv(C, rcond=1e-10) @ B.T
    values, axes = np.linalg.eigh(.5 * (schur + schur.T))
    values = np.maximum(values, 0.)
    weakness = np.clip(1. - values / max(float(values[-1]) * ratio, 1e-12), 0., 1.)
    return values, axes, weakness


def measurement_update(P, H, innovation, noise, rotation_limit=0., translation_limit=0., gain_filter=None,
                       velocity_limit=0.):
    """Fixed-prior Kalman mean and Joseph covariance, including step limiting.

    Limits bound the TOTAL correction about the propagated prior. If a trust
    limit is hit we shorten the entire coupled gain, before computing either
    mean or covariance. Iteration is relinearization, never repeated fusion.
    """
    S = noise + H @ P @ H.T
    gain = np.linalg.solve(S, H @ P).T
    if gain_filter is not None:
        gain = gain_filter(gain, innovation)
    candidate = gain @ innovation
    scale = 1.
    for part, limit in ((candidate[:3], rotation_limit), (candidate[6:9], translation_limit),
                        (candidate[3:6], velocity_limit)):
        length = float(np.linalg.norm(part))
        if limit > 0. and length > limit:
            scale = min(scale, limit / length)
    gain *= scale
    mean = gain @ innovation
    residual = np.eye(len(P)) - gain @ H
    posterior = residual @ P @ residual.T + gain @ noise @ gain.T
    return mean, .5 * (posterior + posterior.T), gain, scale


class DirectRotationGuard:
    def __init__(self, owner, frame, prior_P):
        self.owner, self.state, self.frame = owner, owner.lio_state, int(frame)
        cfg = owner.config['Training']
        self.rotation_enabled = bool(cfg.get(SWITCH, False))
        self.axis_window_enabled = self.rotation_enabled and bool(cfg.get(AXIS_SWITCH, False))
        from main.lio.lio_bias_trust import BiasTrust
        self.bias_guard = BiasTrust.create(owner, frame, 'direct', prior_P)
        self.options = {k: cfg.get(PREFIX + k, v) for k, v in DEFAULTS.items()}
        self.P = np.array(prior_P, dtype=np.float64, copy=True)
        self.R = np.array(self.state['R_w_c'], dtype=np.float64, copy=True)
        prediction = self.state.get('gyro_rotation_prediction', {})
        self.gyro_valid = (prediction.get('frame') == self.frame
                           and prediction.get('imu_samples', 0) > 0
                           and np.allclose(prediction['R'], self.R, atol=1e-9, rtol=0.))
        # State replacement resets the history; initialization changes and long
        # fallback gaps also invalidate it. Failed/duplicate solves never append.
        history = self.state.get(HISTORY, {})
        entries = history.get('entries', [])
        self.reset_reason = None
        if history.get('bias_initialized') != bool(self.state.get('bias_initialized', False)):
            entries, self.reset_reason = [], 'initialization_changed'
        elif entries and not 0 < self.frame - entries[-1][0] <= self.options['max_gap_frames']:
            entries, self.reset_reason = [], 'frame_gap_or_replay'
        if not self.gyro_valid:
            entries, self.reset_reason = [], 'no_matching_gyro_prediction'
        if cfg.get('use_lio_direct_rotation_budget', False):
            from main.lio.lio_rotation_budget import PREDICTION
            prediction = self.state.get(PREDICTION, {})
            if prediction.get('frame') == self.frame and prediction.get('reset_reason'):
                entries, self.reset_reason = [], prediction['reset_reason']
        self.history = [e for e in entries if self.frame - e[0] < self.options['window_frames']]
        # Bias is expressed in the rig camera axes. Transport EVERY accepted
        # world correction to the CURRENT prior camera before summing any
        # component; past body axes are different while the vehicle turns.
        # Cache the history reductions once per frame, not per IEKF iteration.
        self.history_axis_sum = np.zeros(3)
        self.history_axis_length = np.zeros(3)
        if self.axis_window_enabled and self.history:
            rotations = np.array([e[1] for e in self.history])
            vectors = Rotation.from_matrix(rotations).as_rotvec() @ self.R
            self.history_axis_sum = vectors.sum(axis=0)
            self.history_axis_length = np.abs(vectors).sum(axis=0)
        self.iterations = []
        self.parts = None
        self.budget = None
        if cfg.get('use_lio_direct_rotation_budget', False):
            from main.lio.lio_rotation_budget import RotationBudget
            self.budget = RotationBudget(owner, self.frame, self.R, self.gyro_valid)

    def _axis_window(self, candidate):
        """Small-angle component accumulation, not Euler angles or vehicle turn.

        Independent per-axis lengths prevent oscillation on other axes from
        hiding a coherent drift. Reversing a drift remains free on that axis.
        """
        opt = self.options
        total = self.history_axis_sum + candidate
        length = self.history_axis_length + np.abs(candidate)
        coherence = np.clip(np.abs(total) / np.maximum(length, 1e-12), 0., 1.)
        active = ((np.abs(total) > np.deg2rad(opt['window_deg']))
                  & (coherence >= opt['window_coherence']) & (total * candidate > 0.))
        excess = np.where(active, np.clip(np.abs(total) / np.deg2rad(opt['window_deg']) - 1., 0., 10.), 0.)
        variance = (np.deg2rad(opt['window_std_deg']) * excess)**2
        return total, coherence, active, variance

    def _filter_gain(self, gain, innovation, window_scale):
        if self.bias_guard is not None:
            gain = self.bias_guard.filter_gain(gain, innovation, window_scale=window_scale)
        # The axis guard also protects online bg when the general bias trust
        # switch is off. Deterministic/fixed biases already have zero gain.
        elif window_scale is not None:
            gain = gain.copy()
            gain[9:12] *= window_scale[:, None]
        if self.budget is not None:
            gain = self.budget.filter_gain(gain, innovation)
            if self.bias_guard is not None:
                # Publish the same final directional trust to initialization
                # and NHC. The budget follows, never precedes, the bg rate cap.
                scales = np.asarray(self.budget.record['gain_scale'])
                combined = scales * (np.ones(3) if window_scale is None else window_scale)
                self.bias_guard.window_scale = combined
                self.bias_guard.iterations[-1].update(
                    rotation_noise_window_axis_scale=window_scale if window_scale is not None else np.ones(3),
                    rotation_budget_axis_scale=scales, rotation_window_axis_scale=combined)
        return gain

    @classmethod
    def create(cls, owner, frame, prior_P):
        cfg = owner.config['Training']
        from main.lio.lio_bias_trust import enabled as bias_enabled
        if not cfg.get(SWITCH, False) and not bias_enabled(cfg):
            return None
        return cls(owner, frame, prior_P)

    def solve(self, information, rhs, delta, geometry_information,
              rotation_limit, translation_limit):
        opt = self.options
        H, y, projection = compress(information, rhs)
        innovation = y + H @ delta
        identity = np.eye(len(y))
        raw, _, _, _ = measurement_update(self.P, H, innovation, identity)
        values, axes, weakness = angular_geometry(geometry_information, opt['weak_eigen_ratio'])
        recovery = (self.budget.recovery_axes(raw[:3], axes, weakness)
                    if self.budget is not None else np.zeros(3, dtype=bool))
        variance = np.deg2rad(opt['map_std_deg'])**2 * np.eye(3)
        variance += np.deg2rad(opt['weak_std_deg'])**2 * (axes * weakness) @ axes.T
        raw_angle = float(np.linalg.norm(raw[:3]))
        innovation_excess = 0.
        window_angle, coherence, window_downweighted = 0., 0., False
        axis_total, axis_coherence, axis_variance = np.zeros(3), np.zeros(3), np.zeros(3)
        axis_active = np.zeros(3, dtype=bool)
        window_bias_scale = None
        if self.gyro_valid:
            # The difference is relative to this frame's gyro-propagated pose,
            # not the vehicle's physical turn since the previous image.
            innovation_excess = max(0., raw_angle - np.deg2rad(opt['innovation_deg']))
            if raw_angle > 1e-12:
                direction = raw[:3] / raw_angle
                variance += innovation_excess**2 * np.outer(direction, direction)
            # Compose world-axis corrections, then express the result in the
            # CURRENT prior camera. Rotating cars must not sum stale body axes.
            product, length = np.eye(3), raw_angle
            for _, correction, angle in self.history:
                product = correction @ product
                length += angle
            current = self.R @ Rotation.from_rotvec(raw[:3]).as_matrix() @ self.R.T
            window = self.R.T @ Rotation.from_matrix(current @ product).as_rotvec()
            window_angle = float(np.linalg.norm(window))
            coherence = window_angle / max(length, 1e-12)
            if self.axis_window_enabled:
                axis_total, axis_coherence, axis_active, axis_variance = self._axis_window(raw[:3])
                # Direct-only history can oppose the final fused history
                # (e.g. visual/NHC corrections). Release its noise only for
                # restoring directions supported by geometry and accepted
                # common-depth visual evidence. The net budget still applies.
                axis_variance = np.where(recovery, 0., axis_variance)
                axis_active = axis_active & ~recovery
                # Use the same added angular uncertainty to attenuate bg in
                # the same camera direction. This conservative information
                # ratio is applied AFTER the bias rate cap, before Joseph.
                base_variance = np.diag(variance).copy()
                window_bias_scale = base_variance / (base_variance + axis_variance)
                variance += np.diag(axis_variance)
                window_downweighted = bool(axis_active.any())
            elif (coherence >= opt['window_coherence'] and window_angle > 1e-12
                    and float(window @ raw[:3]) > 0.):
                excess = np.clip(window_angle / np.deg2rad(opt['window_deg']) - 1., 0., 10.)
                direction = window / window_angle
                variance += (np.deg2rad(opt['window_std_deg']) * excess)**2 * np.outer(direction, direction)
                window_downweighted = bool(excess > 0.)
        if not self.rotation_enabled:
            variance[:] = 0.
        noise = identity + H[:, :3] @ variance @ H[:, :3].T
        if self.bias_guard is not None:
            self.bias_guard.prepare(geometry_information, raw[:3])
        gain_filter = ((lambda K, r: self._filter_gain(K, r, window_bias_scale))
                       if (self.bias_guard is not None or window_bias_scale is not None
                           or self.budget is not None) else None)
        mean, posterior, gain, trust_scale = measurement_update(
            self.P, H, innovation, noise, rotation_limit, translation_limit,
            gain_filter=gain_filter)
        self.last_model = dict(H=H, R=noise, K=gain, S=noise+H@self.P@H.T,
            mean=mean, translation_source='gaussian', rotation_source='gaussian',
            noise_model='compressed_gaussian_shared_map')
        if self.budget is not None and not self.budget.assess(mean):
            raise np.linalg.LinAlgError('direct rotation budget acceptance failed')
        if self.bias_guard is not None:
            self.bias_guard.iterations[-1].update(applied_delta_bg=mean[9:12],
                                                 pose_gain_scale=trust_scale)
        # Decompose the actual gain for existing bias diagnostics, including
        # shortened steps. Do not report a gain from the unconstrained solve.
        response = gain @ projection
        self.parts = np.column_stack((response[:, :3] @ rhs[:3],
                                      response[:, 6:9] @ rhs[6:9],
                                      (gain @ H - np.eye(len(delta))) @ delta))
        if self.bias_guard is not None:
            self.bias_guard.iterations[-1].update(
                decomposition_scope='iteration_increment',
                bg_delta_from_rotation_rhs=self.parts[9:12, 0],
                bg_delta_from_translation_rhs=self.parts[9:12, 1],
                bg_delta_from_prior_rhs=self.parts[9:12, 2],
                delta_before_bg=delta[9:12].copy())
        self.iterations.append(dict(
            angular_information_eigenvalues=values.tolist(),
            angular_axes_camera=axes.tolist(), weak_direction_weights=weakness.tolist(),
            unguarded_rotation_deg=np.rad2deg(raw[:3]).tolist(),
            guarded_rotation_deg=np.rad2deg(mean[:3]).tolist(),
            gyro_innovation_excess_deg=float(np.rad2deg(innovation_excess)),
            window_rotation_deg=float(np.rad2deg(window_angle)), window_coherence=coherence,
            window_mode='camera_axes' if self.axis_window_enabled else 'rotation_vector',
            window_axis_rotation_deg=np.rad2deg(axis_total).tolist(),
            window_axis_coherence=axis_coherence.tolist(),
            window_axis_downweighted=axis_active.tolist(),
            window_axis_std_deg=np.rad2deg(np.sqrt(axis_variance)).tolist(),
            window_axis_bias_scale=(window_bias_scale if window_bias_scale is not None else np.ones(3)).tolist(),
            window_downweighted=window_downweighted,
            map_rotation_std_deg=np.rad2deg(np.sqrt(np.maximum(np.diag(variance), 0.))).tolist(),
            trust_gain_scale=trust_scale))
        if self.budget is not None:
            self.iterations[-1]['rotation_budget'] = self.budget.record
        return mean - delta, posterior

    def finish(self, accepted, reason, delta):
        if self.budget is not None:
            from main.lio.lio_rotation_budget import record_stage
            record_stage(self.owner, self.frame, 'direct', self.budget, accepted, reason)
        if self.bias_guard is not None:
            self.bias_guard.finish(accepted, reason, self.parts)
        if not self.rotation_enabled:
            return
        if accepted:
            stored = self.state.get(HISTORY, {}).get('entries', [])
            duplicate = stored and stored[-1][0] == self.frame
            if not duplicate:
                entries = list(self.history)
                if self.gyro_valid:
                    correction = self.R @ Rotation.from_rotvec(delta[:3]).as_matrix() @ self.R.T
                    entries.append((self.frame, correction, float(np.linalg.norm(delta[:3]))))
                self.state[HISTORY] = dict(entries=entries,
                    bias_initialized=bool(self.state.get('bias_initialized', False)))
        record = dict(frame=self.frame, accepted=bool(accepted), reason=reason,
                      gyro_reference_valid=bool(self.gyro_valid), history_frames=len(self.history),
                      history_reset=self.reset_reason, iterations=self.iterations,
                      retained_bg=np.asarray(self.state['bg']).tolist(),
                      prior_rotation_std_deg=np.rad2deg(np.sqrt(np.maximum(np.diag(self.P)[:3], 0.))).tolist(),
                      retained_rotation_std_deg=np.rad2deg(np.sqrt(np.maximum(np.diag(self.state['P'])[:3], 0.))).tolist())
        self.owner._last_lio_direct_rotation_guard = record
        if (self.owner.config['Training'].get('lio_detailed_guard_logs', True)
                and (not accepted or self.frame % int(self.options['log_interval']) == 0)):
            from main.lio.lio_bias_diagnostics import _clean
            from utils.logging_utils import Log
            from rich.text import Text
            Log(Text('LIODirectRotation ' + json.dumps(_clean(record), allow_nan=False)), tag='Frontend')
