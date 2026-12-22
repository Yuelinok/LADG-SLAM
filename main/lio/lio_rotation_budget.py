"""Shared update budgets against committed gyro-relative motion.

No GT, extra registration, rendering, or inertial factor is used. Histories
contain FINAL accepted motion, including ICP/NHC/visual corrections. Solves
only read history; failed candidates and IEKF iterations never commit.
"""
import json

import numpy as np
from scipy.spatial.transform import Rotation

SWITCH = 'use_lio_direct_rotation_budget'
HISTORY = 'lio_rotation_budget_history'
PREDICTION = 'lio_rotation_budget_prediction'
PREFIX = 'lio_direct_rotation_budget_'
DEFAULTS = dict(long_frames=120, long_deg=.60, min_frames=5,
                recovery_visual_frames=3)
POSE_TOLERANCE = np.deg2rad(.0001)  # float32 camera storage, not a drift allowance


def options(cfg):
    return {k: cfg.get(PREFIX+k, v) for k, v in DEFAULTS.items()}


def validate_config(config):
    cfg = config.get('Training', {})
    if not isinstance(cfg.get(SWITCH, False), bool):
        raise ValueError(SWITCH + ' must be boolean')
    if not cfg.get(SWITCH, False):
        return
    if not (cfg.get('use_lio_direct_rotation_guard', False)
            and cfg.get('use_lio_direct_rotation_axis_window', False)):
        raise ValueError(SWITCH + ' requires the direct rotation guard and axis window')
    if cfg.get('use_lio_gyro_rotation_only', False) or cfg.get('use_oxts_pose', False):
        raise ValueError(SWITCH + ' is incompatible with gyro-only or GT pose experiments')
    opt = options(cfg)
    for key, v in opt.items():
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not np.isfinite(v) or v <= 0:
            raise ValueError(PREFIX + key + ' must be finite and positive')
        if key.endswith('frames') and int(v) != v:
            raise ValueError(PREFIX + key + ' must be an integer')
    short = cfg.get('lio_direct_rotation_window_frames', 30)
    if not opt['min_frames'] < short < opt['long_frames']:
        raise ValueError('rotation budget requires min_frames < window_frames < long_frames')
    if opt['recovery_visual_frames'] >= short:
        raise ValueError('recovery_visual_frames must be smaller than window_frames')
    if opt['long_deg'] < cfg.get('lio_direct_rotation_window_deg', .3):
        raise ValueError('long rotation budget must be >= the short window budget')


def _rotvec(R):
    return Rotation.from_matrix(np.asarray(R).copy()).as_rotvec()


def registration_active(owner, frame):
    """Whether this frame has a live, initialized gyro budget reference."""
    if not owner.config['Training'].get(SWITCH, False):
        return False
    state = getattr(owner, 'lio_state', None) or {}
    pred = state.get(PREDICTION, {})
    return bool(pred.get('valid') and pred.get('frame') == int(frame)
        and pred.get('initialized') == bool(state.get('bias_initialized', False))
        and pred.get('version') == int(getattr(owner, '_loop_pose_version', 0)))


def record_stage(owner, frame, source, budget, accepted, reason='accepted'):
    """Log attempted and retained solver corrections without committing history."""
    pred = owner.lio_state.get(PREDICTION, {})
    if budget is None or pred.get('frame') != int(frame):
        return
    pred.setdefault('stages', {})[source] = dict(
        solver_accepted=bool(accepted), reason=reason, budget=budget.record)


def capture_prediction(owner, previous_frame, frame, start_R, samples):
    """Called once after gyro propagation and BEFORE any registration/init."""
    cfg, state = owner.config['Training'], owner.lio_state
    if not cfg.get(SWITCH, False):
        return
    from main.lio.lio_feedback import active
    initialized = bool(state.get('bias_initialized', False))
    version = int(getattr(owner, '_loop_pose_version', 0))
    isolated = active(owner)
    hist = state.get(HISTORY, {})
    entries, reason = hist.get('entries', []), None
    if (hist.get('initialized') != initialized or hist.get('version') != version
            or hist.get('isolated') != isolated):
        entries, reason = [], 'world_or_initialization_changed'
    elif entries and (hist.get('frame') != int(previous_frame)
            or not 0 < int(frame)-hist['frame'] <= cfg.get('lio_direct_rotation_max_gap_frames', 5)):
        entries, reason = [], 'frame_gap_or_replay'
    elif entries and np.linalg.norm(_rotvec(np.asarray(hist['final_R']).T @ start_R)) > np.deg2rad(.001):
        # An external backend rotation is not a new gyro-relative observation.
        entries, reason = [], 'external_pose_change'
    valid = (initialized and bool(samples) and np.isfinite(start_R).all()
             and np.isfinite(state['R_w_c']).all())
    if valid:
        valid = all(np.isfinite(float(s.get('dt', np.nan))) and float(s.get('dt', 0)) > 0
                    and np.asarray(s.get('gyro_cam', [])).shape == (3,)
                    and np.isfinite(s['gyro_cam']).all() for s in samples)
    if not valid:
        entries, reason = [], 'waiting_for_initialization_or_valid_gyro'
    entries = [e for e in entries if int(frame)-e['frame'] < options(cfg)['long_frames']]
    # Snapshot history and its epoch. Neither candidate solves nor a duplicate
    # finalization may add another observation for this frame.
    state[PREDICTION] = dict(frame=int(frame), valid=bool(valid), R=state['R_w_c'].copy(),
        entries=entries, initialized=initialized, version=version, isolated=isolated,
        reset_reason=reason)


def capture_registration(owner, view):
    """Save the actual retained direct/ICP/NHC state before Gaussian conversion."""
    state = owner.lio_state
    if state is None or not owner.config['Training'].get(SWITCH, False):
        return
    pred = state.get(PREDICTION, {})
    if pred.get('frame') != int(view.uid):
        return
    if state.get('last_uid') != int(view.uid):
        pred.update(valid=False, reset_reason='registration_not_committed')
        return
    if pred.get('initialized') != bool(state.get('bias_initialized', False)):
        pred.update(valid=False, reset_reason='initialization_changed_after_prediction')
    pred['registration_R'] = state['R_w_c'].copy()
    quality = getattr(view, 'lio_registration_quality', None) or {}
    pred['source'] = quality.get('source', 'prediction') if quality.get('frame') == int(view.uid) else 'prediction'
    if pred.get('valid'):
        budget = RotationBudget(owner, view.uid, pred['R'], True)
        pred['registration_check'] = budget.check_rotation(pred['registration_R'])


def _visual_trusted(view):
    """Accepted common-depth evidence, not photometric improvement alone."""
    diag = getattr(view, '_tracking_pose_guard_diagnostic', None) or {}
    check = diag.get('validation', {})
    depth = check.get('depth', {})
    common = depth.get('after', {}).get('common', {})
    return bool(not diag.get('rolled_back', True) and check.get('accepted', False)
        and depth.get('accepted', False) and common.get('available', False)
        and common.get('pixels', 0) > 0
        and common.get('after_l1_m', np.inf) <= common.get('before_l1_m', -np.inf))


def commit_final(owner, view, initial_w2c, final_w2c, rejection_reason=None):
    """Observe final retained motion once, after ALL tracking acceptance gates.

    The visual relative delta transports between Gaussian and LIO coordinates.
    In isolated mode visual motion is diagnostic only, never in LIO budgets.
    Rejected visual candidates cannot supply recovery evidence.
    """
    cfg, state = owner.config['Training'], owner.lio_state
    if not cfg.get(SWITCH, False) or state is None:
        return
    frame = int(view.uid)
    if state.get(HISTORY, {}).get('frame') == frame:
        return
    pred = state.get(PREDICTION, {})
    if (not pred.get('valid') or pred.get('frame') != frame or 'registration_R' not in pred
            or pred['initialized'] != bool(state.get('bias_initialized', False))
            or pred['version'] != int(getattr(owner, '_loop_pose_version', 0))):
        state.pop(HISTORY, None)
        return
    relative = np.asarray(initial_w2c)[:3, :3] @ np.asarray(final_w2c)[:3, :3].T
    R0, Rreg = pred['R'], pred['registration_R']
    Rfinal = Rreg if pred['isolated'] else Rreg @ relative
    if not np.isfinite(Rfinal).all():
        state.pop(HISTORY, None)
        return
    net = R0 @ _rotvec(R0.T @ Rfinal)
    visual = np.zeros(3) if pred['isolated'] else Rreg @ _rotvec(relative)
    entry = dict(frame=frame, net=net, visual=visual, source=pred.get('source', 'prediction'),
        visual_trusted=bool(not pred['isolated'] and rejection_reason is None and _visual_trusted(view)))
    entries = pred['entries'] + [entry]
    state[HISTORY] = dict(entries=entries, frame=frame, final_R=Rfinal.copy(),
        initialized=pred['initialized'], version=pred['version'], isolated=pred['isolated'])
    if (cfg.get('lio_detailed_guard_logs', True)
            and frame % int(cfg.get('lio_direct_rotation_log_interval', 10)) == 0):
        sums = {}
        for name, count in [('short', cfg.get('lio_direct_rotation_window_frames', 30)),
                            ('long', options(cfg)['long_frames'])]:
            subset = [e for e in entries if frame-e['frame'] < count]
            sums[name] = np.rad2deg(np.array([e['net'] for e in subset]).sum(axis=0) @ R0).tolist()
        record = dict(frame=frame, source=entry['source'], isolated=pred['isolated'],
            reset_reason=pred['reset_reason'], history_frames=len(entries),
            net_rotation_camera_deg=np.rad2deg(R0.T @ net).tolist(),
            registration_rotation_camera_deg=np.rad2deg(_rotvec(R0.T @ Rreg)).tolist(),
            visual_rotation_camera_deg=np.rad2deg(R0.T @ visual).tolist(),
            visual_recovery_evidence=entry['visual_trusted'], accepted_window_deg=sums,
            stages=pred.get('stages', {}), registration_check=pred.get('registration_check'),
            final_check=RotationBudget(owner, frame, R0, True).check_rotation(Rfinal),
            visual_check=(getattr(view, '_tracking_pose_guard_diagnostic', None) or {}).get(
                'final_rotation', {}).get('rotation_budget'))
        print('Frontend: LIORotationBudget ' + json.dumps(record, allow_nan=False), flush=True)


class RotationBudget:
    """Per-solve, read-only history with bounds applied to Kalman gain rows."""
    def __init__(self, owner, frame, R, gyro_valid):
        self.cfg, self.R = owner.config['Training'], R
        self.opt = options(self.cfg)
        pred = owner.lio_state.get(PREDICTION, {})
        self.valid = bool(gyro_valid and registration_active(owner, frame)
                          and np.allclose(pred['R'], R, atol=1e-9, rtol=0.))
        self.reason = 'ready' if self.valid else pred.get('reset_reason') or 'missing_matching_gyro_history'
        self.windows = []
        self.visual = np.empty((0, 3))
        if self.valid:
            for name, count, deg in [('short', self.cfg.get('lio_direct_rotation_window_frames', 30),
                                     self.cfg.get('lio_direct_rotation_window_deg', .3)),
                                    ('long', self.opt['long_frames'], self.opt['long_deg'])]:
                entries = [e for e in pred['entries'] if frame-e['frame'] < count]
                vectors = np.array([e['net'] for e in entries]).reshape(-1, 3) @ R
                self.windows.append(dict(name=name, count=len(entries), budget=np.deg2rad(deg),
                    total=vectors.sum(axis=0), length=np.abs(vectors).sum(axis=0)))
                if name == 'short':
                    self.visual = np.array([e['visual'] for e in entries if e['visual_trusted']]).reshape(-1, 3) @ R
        self.recovery = np.zeros(3, dtype=bool)
        self.bounds = (np.full(3, -np.inf), np.full(3, np.inf))
        self.record = {}

    def recovery_axes(self, candidate, axes, weakness):
        """Release old direct-only noise for independently supported recovery.

        A large net error alone is not proof of map reliability. Require
        observable angular geometry AND multiple accepted depth-supported
        visual corrections agreeing with this restoring direction.
        """
        evidence = np.sum((self.visual * candidate > 0.) &
            (np.abs(self.visual) > np.deg2rad(.001)), axis=0) >= self.opt['recovery_visual_frames']
        weak_axis = np.diag((axes * weakness) @ axes.T)
        recovering, harmful = np.zeros(3, bool), np.zeros(3, bool)
        for w in self.windows:
            if w['count'] < self.opt['min_frames']:
                continue
            # An accumulated excess remains an excess when intervening
            # corrections oscillate. Recovery must use the same boundary.
            over = np.abs(w['total']) > w['budget']
            recovering |= over & (w['total'] * candidate < 0)
            harmful |= np.abs(w['total'] + candidate) > np.maximum(w['budget'], np.abs(w['total'])) + 1e-12
        self.recovery = recovering & ~harmful & evidence & (weak_axis < .5)
        return self.recovery

    def interval(self, candidate):
        """Common bounds for direct, pose-observation ESKF and visual output.

        Coherence can activate a direction early. It cannot disable the
        boundary when history or the proposed total is already over budget.
        ``None`` returns the box for a differentiable visual penalty.
        """
        lower, upper = np.full(3, -np.inf), np.full(3, np.inf)
        records = []
        for w in self.windows:
            step = np.zeros(3) if candidate is None else candidate
            total = w['total'] + step
            coherence = np.abs(total) / np.maximum(w['length'] + np.abs(step), 1e-12)
            previous_coherence = np.abs(w['total']) / np.maximum(w['length'], 1e-12)
            over = np.abs(w['total']) >= w['budget']
            crossing = np.abs(total) > w['budget']
            active = (w['count'] >= self.opt['min_frames']) & (
                (np.maximum(coherence, previous_coherence) >= self.cfg.get('lio_direct_rotation_window_coherence', .6))
                | over | crossing | (candidate is None))
            # Zero correction is always feasible. Outside the budget, permit
            # movement back towards it, but never another outward increment.
            lo = np.minimum(-w['budget'], w['total']) - w['total']
            hi = np.maximum(w['budget'], w['total']) - w['total']
            lower = np.maximum(lower, np.where(active, lo, -np.inf))
            upper = np.minimum(upper, np.where(active, hi, np.inf))
            records.append(dict(name=w['name'], frames=w['count'], budget_deg=float(np.rad2deg(w['budget'])),
                before_deg=np.rad2deg(w['total']).tolist(), candidate_deg=np.rad2deg(total).tolist(),
                coherence=coherence.tolist(), previous_coherence=previous_coherence.tolist(),
                history_over_budget=over.tolist(), candidate_over_budget=crossing.tolist(),
                constrained_axes=active.tolist()))
        return lower, upper, records

    def check_rotation(self, R):
        """Read-only acceptance in the original propagated camera tangent."""
        if not self.valid:
            return dict(available=False, accepted=True, reason=self.reason)
        if np.shape(R) != (3, 3) or not np.isfinite(R).all():
            return dict(available=True, accepted=False, reason='invalid_rotation')
        candidate = _rotvec(self.R.T @ R)
        lower, upper, records = self.interval(candidate)
        accepted = bool(np.all(candidate >= lower-POSE_TOLERANCE)
                        and np.all(candidate <= upper+POSE_TOLERANCE))
        return dict(available=True, accepted=accepted,
            reason='passed' if accepted else 'rotation_budget',
            rotation_deg=np.rad2deg(candidate).tolist(), windows=records)

    def filter_gain(self, gain, innovation):
        candidate = gain[:3] @ innovation
        lower, upper, records = self.interval(candidate)
        desired = np.clip(candidate, lower, upper)
        scales = np.ones(3)
        nonzero = np.abs(candidate) > 1e-15
        scales[nonzero] = np.clip(desired[nonzero]/candidate[nonzero], 0., 1.)
        filtered = gain.copy()
        filtered[:3] *= scales[:, None]
        # A disallowed attitude direction must not be learnt as gyro bias
        # through a translation/rotation cross block instead.
        filtered[9:12] *= scales[:, None]
        self.bounds = lower, upper
        self.record = dict(available=self.valid, reason=self.reason, windows=records,
            recovery_axes=self.recovery.tolist(), gain_scale=scales.tolist(),
            before_rotation_deg=np.rad2deg(candidate).tolist(),
            limited_rotation_deg=np.rad2deg(filtered[:3] @ innovation).tolist())
        return filtered

    def assess(self, mean):
        lo, hi = self.bounds
        accepted = bool(np.isfinite(mean[:3]).all() and np.all(mean[:3] >= lo-1e-12) and np.all(mean[:3] <= hi+1e-12))
        self.record.update(accepted=accepted, actual_rotation_deg=np.rad2deg(mean[:3]).tolist())
        for w, r in zip(self.windows, self.record.get('windows', [])):
            r['accepted_deg'] = np.rad2deg(w['total'] + mean[:3]).tolist()
        return accepted


class VisualRotationBudget:
    """Transport a Gaussian candidate to the shared LIO gyro reference.

    Candidate validation is part of checkpoint/final pose acceptance, before
    camera feedback and covariance synchronization. No post-hoc R overwrite.
    """
    @classmethod
    def create(cls, owner, view, initial_w2c):
        if not registration_active(owner, view.uid):
            return None
        pred = owner.lio_state[PREDICTION]
        if pred.get('isolated') or 'registration_R' not in pred:
            return None
        return cls(owner, view, initial_w2c, pred)

    def __init__(self, owner, view, initial_w2c, pred):
        import torch
        self.budget = RotationBudget(owner, view.uid, pred['R'], True)
        self.to_lio = pred['registration_R'] @ np.asarray(initial_w2c)[:3, :3]
        self.relative = torch.as_tensor(pred['R'].T @ self.to_lio,
            dtype=view.R.dtype, device=view.R.device)
        lo, hi, _ = self.budget.interval(None)
        # Avoid infinities in autograd; inactive components have zero penalty.
        active = np.isfinite(lo) & np.isfinite(hi)
        self.lower = torch.as_tensor(np.where(active, lo, 0.), dtype=view.R.dtype, device=view.R.device)
        self.upper = torch.as_tensor(np.where(active, hi, 0.), dtype=view.R.dtype, device=view.R.device)
        self.active = torch.as_tensor(active, device=view.R.device)

    def check(self, w2c):
        return self.budget.check_rotation(self.to_lio @ w2c[:3, :3].T)

    def loss(self, w2c):
        import torch
        from tracking.tracking_pose_guard import so3_log_tensor
        error = so3_log_tensor(self.relative @ w2c[:3, :3].T)
        violation = torch.relu(self.lower-error) + torch.relu(error-self.upper)
        return torch.where(self.active, violation, torch.zeros_like(violation)).square().sum()
