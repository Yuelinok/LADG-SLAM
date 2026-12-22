"""Record pre- and post-tracking trajectories in the shared map frame."""
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from main.evaluation.trajectory_reference import valid_pose, pose_errors


DIAGNOSTICS = 'use_lio_feedback_diagnostics'


def branch(owner):
    value = getattr(owner, '_lio_feedback_branch', None)
    if value is None:
        value = owner._lio_feedback_branch = dict(pending=None, exported_frame=-1, exported_timestamp=None)
    return value


def active(owner):
    """Loop and rotation-budget diagnostics use a shared coordinate frame."""
    return False


def enabled(owner):
    cfg = owner.config.get('Training', {})
    return bool(cfg.get(DIAGNOSTICS, False))


def complete_initialization(owner, current, using_lio):
    """Record the LIO estimate before Gaussian pose optimization."""
    if not enabled(owner):
        return
    b = branch(owner)
    pose = owner._camera_to_T_w_c_np(current)
    state = getattr(owner, 'lio_state', None)
    if using_lio and state is not None and int(state.get('last_uid', -1)) == int(current.uid):
        pose = np.eye(4)
        pose[:3, :3], pose[:3, 3] = state['R_w_c'], state['p_w_c']
    if not valid_pose(pose):
        raise RuntimeError('Invalid pose at LIO/Gaussian feedback boundary')
    b['pending'] = dict(frame=int(current.uid), using_lio=bool(using_lio), pose=pose.copy(),
                        visual_initial=owner._camera_to_T_w_c_np(current).copy())


def tum_line(timestamp, pose):
    values = np.r_[pose[:3, 3], Rotation.from_matrix(pose[:3, :3]).as_quat()]
    return f'{timestamp:.9f} ' + ' '.join(f'{v:.12f}' for v in values) + '\n'


def record_frame(owner, view):
    """Append synchronous, online trajectories; neither is rewritten by BA.

    Before LIO activation both use the shared bootstrap output. Afterwards,
    lio.tum is the *pre-tracking* result with historical Gaussian feedback.
    """
    if not enabled(owner):
        return
    b = branch(owner)
    uid = int(view.uid)
    visual = owner._camera_to_T_w_c_np(view)
    pending = b['pending'] if b['pending'] and b['pending']['frame'] == uid else None
    using_lio = bool(pending and pending['using_lio'])
    lio = pending['pose'] if using_lio else visual
    initial = pending['visual_initial'] if pending else visual
    if not getattr(owner, 'save_results', False) or not getattr(owner, 'save_dir', None):
        return
    # Multiple calls for the same online frame must not create duplicate TUM rows.
    if uid <= b['exported_frame']:
        return
    stamp = float(getattr(view, 'timestamp', uid))
    if not np.isfinite(stamp) or (b['exported_timestamp'] is not None and stamp <= b['exported_timestamp']):
        raise ValueError('Feedback trajectory timestamps must increase')
    quality = getattr(view, 'lio_registration_quality', None) or {}
    dt, dr = pose_errors(initial, visual)
    payload = dict(frame=uid, timestamp=stamp, isolated=False, using_lio=using_lio,
                   activation_frame=None, source=quality.get('source', 'prediction_or_initial'),
                   map_source=getattr(owner, '_last_lio_local_map_source', 'none'),
                   tracking_translation_m=dt, tracking_rotation_deg=dr,
                   loop_version=int(getattr(owner, '_loop_pose_version', 0)))
    payload.update(getattr(view, '_tracking_rotation_diagnostic', {}))
    state = getattr(owner, 'lio_state', None)
    if state is not None and using_lio:
        payload['bg'] = np.asarray(state['bg']).tolist()
        payload['ba'] = np.asarray(state['ba']).tolist()
        from main.lio.lio_gyro_bias import bias_diagnostic
        payload.update(bias_diagnostic(state, owner.config['Training']))
        from main.lio.lio_gyro_rotation import diagnostic
        payload.update(diagnostic(state, owner.config['Training'], uid))
    folder = Path(owner.save_dir) / 'feedback'
    folder.mkdir(parents=True, exist_ok=True)
    first = b['exported_frame'] < 0
    mode = 'w' if first else 'a'
    for name, pose in (('lio', lio), ('gaussian', visual)):
        with (folder / (name + '.tum')).open(mode) as stream:
            if first:
                stream.write('# online world-from-camera; timestamp tx ty tz qx qy qz qw\n')
            stream.write(tum_line(stamp, pose))
    with (folder / 'frames.jsonl').open(mode) as stream:
        stream.write(json.dumps(payload, allow_nan=False) + '\n')
    b['exported_frame'], b['exported_timestamp'] = uid, stamp
    interval = max(1, int(owner.config['Training'].get('lio_feedback_log_interval', 10)))
    if (owner.config['Training'].get('lio_feedback_console_log', True)
            and uid % interval == 0):
        from utils.logging_utils import Log
        from rich.text import Text
        Log(Text('LIOFeedbackDiag ' + json.dumps(payload, allow_nan=False)), tag='Frontend')
