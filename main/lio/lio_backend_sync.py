"""Backend pose commits without multiplying inertial uncertainty on every sync."""
import json

import numpy as np
from scipy.spatial.transform import Rotation


def _pose_delta(old_R, old_p, new_R, new_p):
    # Orthogonalize the small rotation blocks, never a translated float32 4x4
    # matrix. Fast tracking commits can leave a few ulps of SO(3) drift.
    old = Rotation.from_matrix(old_R)
    new = Rotation.from_matrix(new_R)
    return np.r_[(old.inv() * new).as_rotvec(), new_p - old_p]


def _variance_blocks(P):
    diagonal = np.diag(P)
    blocks = dict(theta=diagonal[:3].tolist(), position=diagonal[6:9].tolist(),
                  bg=diagonal[9:12].tolist(), ba=diagonal[12:15].tolist())
    if len(diagonal) >= 18:
        blocks['gravity'] = diagonal[15:18].tolist()
    return blocks


def synchronize_backend_pose(state, pose, cfg, *, camera_before=None,
                             loop_correction=False):
    """Transport the existing world state and add only pose uncertainty.

    Keep the established backend world-frame transport of v/g and all cross
    blocks. A correlated BA result is not an independent IMU measurement:
    neither bias marginal may be inflated by repeated map notifications.
    The additive PSD pose term is proportional to the actual camera correction,
    with no per-message floor. Loop transactions only transport coordinates.
    """
    pose = np.asarray(pose, dtype=np.float64)
    R, p = pose[:3, :3], pose[:3, 3]
    old_R = np.asarray(state['R_w_c'], dtype=np.float64)
    old_p = np.asarray(state['p_w_c'], dtype=np.float64)
    P = np.asarray(state['P'], dtype=np.float64)
    before_R, before_p = ((old_R, old_p) if camera_before is None else
                         (camera_before[:3, :3], camera_before[:3, 3]))
    delta = _pose_delta(before_R, before_p, R, p)
    state_delta = _pose_delta(old_R, old_p, R, p)
    rotation_deg = float(np.rad2deg(np.linalg.norm(delta[:3])))
    translation_m = float(np.linalg.norm(delta[3:]))
    rotation_limit = max(0., float(cfg.get('lio_eskf_backend_sync_min_rot_deg', .05)))
    translation_limit = max(0., float(cfg.get('lio_eskf_backend_sync_min_trans', .005)))
    material = rotation_deg >= rotation_limit or translation_m >= translation_limit
    # Legacy 2.0 now means one delta*delta^T term, never P *= 2. Legacy 1.0
    # still disables extra uncertainty. The new explicit option takes priority.
    noise_scale = max(0., float(cfg.get('lio_eskf_backend_sync_pose_noise_scale',
        float(cfg.get('lio_eskf_backend_sync_cov_inflation', 2.)) - 1.)))
    record = dict(mode='loop_transport' if loop_correction else 'backend_pose',
                  delta_rotation_deg=rotation_deg, delta_translation_m=translation_m,
                  state_delta_rotation_deg=float(np.rad2deg(np.linalg.norm(state_delta[:3]))),
                  state_delta_translation_m=float(np.linalg.norm(state_delta[3:])),
                  min_rotation_deg=rotation_limit, min_translation_m=translation_limit,
                  material_correction=bool(material), pose_noise_scale=noise_scale,
                  covariance_before=_variance_blocks(P),
                  added_pose_variance=[0.] * 6)
    if np.array_equal(before_R, R) and np.array_equal(before_p, p):
        record.update(reason='camera_unchanged', material_correction=False,
                      covariance_after=record['covariance_before'])
        return record

    world_rotation = (Rotation.from_matrix(R) * Rotation.from_matrix(old_R).inv()).as_matrix()
    transport = np.eye(P.shape[0])
    transport[3:6, 3:6] = world_rotation
    transport[6:9, 6:9] = world_rotation
    if P.shape[0] >= 18:
        transport[15:18, 15:18] = world_rotation
    P = transport @ P @ transport.T
    record['reason'] = 'loop_transport' if loop_correction else 'below_material_threshold'
    if material and not loop_correction:
        pose_ids = np.r_[0:3, 6:9]
        addition = noise_scale * np.outer(delta, delta)
        P[np.ix_(pose_ids, pose_ids)] += addition
        record.update(reason='pose_additive' if noise_scale else 'pose_noise_disabled',
                      added_pose_variance=np.diag(addition).tolist())
    state['P'] = .5 * (P + P.T)
    state['velocity_world'] = world_rotation @ state['velocity_world']
    state['gravity_world'] = world_rotation @ state['gravity_world']
    state['R_w_c'] = R.copy()
    state['p_w_c'] = p.copy()
    # Direct rotation history belongs to the old map. Reusing it through a
    # material BA/loop change would diagnose a coordinate correction as drift.
    if material or loop_correction:
        state.pop('direct_rotation_guard_history', None)
        state.pop('tracking_rotation_history', None)
    elif 'direct_rotation_guard_history' in state:
        history = state['direct_rotation_guard_history']
        history['entries'] = [(frame, world_rotation @ correction @ world_rotation.T, angle)
                              for frame, correction, angle in history['entries']]
    if 'tracking_rotation_history' in state:
        history = state['tracking_rotation_history']
        history['entries'] = [(frame, world_rotation @ vector) for frame, vector in history['entries']]
    record['covariance_after'] = _variance_blocks(state['P'])
    return record


def log_backend_sync(owner, record, message, log):
    cfg = owner.config.get('Training', {})
    if not cfg.get('use_lio_backend_sync_diagnostics', cfg.get('lio_debug', True)):
        return
    sequence = int(owner._frontend_gaussian_sync_version)
    interval = max(1, int(cfg.get('lio_backend_sync_diagnostics_interval', 10)))
    if not record['material_correction'] and record['mode'] != 'loop_transport' and sequence % interval:
        return
    record = dict(record, frame=int(owner.lio_state.get('last_uid', -1)),
                  sync_sequence=sequence, loop_version=int(getattr(owner, '_loop_pose_version', 0)),
                  message=str(message))
    log('LIOBackendSync ' + json.dumps(record, allow_nan=False), tag='Frontend')
