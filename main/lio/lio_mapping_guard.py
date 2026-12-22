"""Motion admission for map mutation, independent of photometric quality.

Rejected cameras remain in backend history/queues for loop registration and
synchronization. Their immutable frame admission is never promoted by a new
world version, later raw recovery, or a successful render. No Gaussian-sized
mask is allocated: this module only filters camera references.
"""
from collections import Counter
import json
import math
from numbers import Integral, Real


SWITCH = 'use_lio_gaussian_consistency'


def enabled(config):
    return bool((config or {}).get('Training', {}).get(SWITCH, False))


def _integer(value):
    return isinstance(value, Integral) and not isinstance(value, bool) and value >= 0


def decision(config, view, *, initialization=False):
    """Validate the FE's final-frame stamp; off does not inspect the camera.

    Only a missing stamp in an explicit initialization call is allowed for
    legacy bootstrap fixtures. An explicit false stamp always stays false.
    world_version is diagnostic: trusted historical views survive loop epochs.
    """
    if not enabled(config):
        return dict(allowed=True, reason='disabled', mode='legacy', frame=None)
    uid = getattr(view, 'uid', None)
    if not _integer(uid):
        return dict(allowed=False, reason='invalid_camera_frame', mode='quarantine', frame=None)
    uid = int(uid)
    quality = getattr(view, 'lio_registration_quality', None)
    if isinstance(quality, dict) and (not _integer(quality.get('frame')) or int(quality['frame']) != uid):
        return dict(allowed=False, reason='stale_registration_frame', mode='quarantine', frame=uid)
    stamp = getattr(view, 'lio_motion_admission', None)
    if stamp is None:
        return dict(allowed=bool(initialization), reason='initialization_without_stamp' if initialization else 'missing_motion_admission',
                    mode='bootstrap' if initialization else 'quarantine', frame=uid)
    invalid = None
    if not isinstance(stamp, dict):
        invalid = 'invalid_motion_admission'
    elif not _integer(stamp.get('frame')) or int(stamp['frame']) != uid:
        invalid = 'motion_admission_frame_mismatch'
    elif type(stamp.get('mapping_allowed')) is not bool:
        invalid = 'invalid_mapping_allowed'
    elif not isinstance(stamp.get('reason'), str) or not stamp['reason']:
        invalid = 'invalid_admission_reason'
    elif not isinstance(stamp.get('mode'), str) or not stamp['mode']:
        invalid = 'invalid_admission_mode'
    elif not _integer(stamp.get('world_version')):
        invalid = 'invalid_admission_world_version'
    else:
        age = stamp.get('reference_age_s')
        if age is not None and (isinstance(age, bool) or not isinstance(age, Real)
                                or not math.isfinite(float(age)) or age < 0):
            invalid = 'invalid_reference_age'
    if invalid:
        return dict(allowed=False, reason=invalid, mode='quarantine', frame=uid)
    return dict(allowed=stamp['mapping_allowed'], reason=stamp['reason'][:160],
                mode=stamp['mode'][:80], frame=uid, reference_age_s=stamp.get('reference_age_s'),
                world_version=int(stamp['world_version']))


def _report(owner, stage, allowed, blocked):
    """Bounded aggregate logging; optional output must never affect mapping."""
    try:
        counters = getattr(owner, '_lio_mapping_guard_counts', None)
        if not isinstance(counters, dict):
            counters = {};owner._lio_mapping_guard_counts = counters
        state = counters.setdefault(str(stage), dict(calls=0, allowed=0, blocked=0, reasons={}))
        state['calls'] += 1;state['allowed'] += int(allowed);state['blocked'] += len(blocked)
        for row in blocked:
            reason = row['reason']
            if reason not in state['reasons'] and len(state['reasons']) >= 32:
                reason = 'other'
            state['reasons'][reason] = state['reasons'].get(reason, 0)+1
        signature = (int(allowed), len(blocked), tuple(sorted(Counter(r['reason'] for r in blocked).items())))
        changed = signature != state.get('last_signature')
        state['last_signature'] = signature
        if not changed and state['calls'] % 50:
            return
        record = dict(stage=str(stage), allowed_views=int(allowed), quarantined_views=len(blocked),
            reasons=dict(Counter(r['reason'] for r in blocked)),
            quarantined_frames=[r['frame'] for r in blocked[:8]], calls=state['calls'],
            cumulative_allowed=state['allowed'], cumulative_quarantined=state['blocked'])
        print('LIOMappingAdmission '+json.dumps(record,allow_nan=False,separators=(',',':')),flush=True)
    except Exception:
        pass


def allow(owner, view, stage, *, initialization=False):
    config = getattr(owner, 'config', {})
    if not enabled(config):
        return True
    result = decision(config, view, initialization=initialization)
    _report(owner, stage, int(result['allowed']), [] if result['allowed'] else [result])
    return result['allowed']


def filter_inputs(owner, viewpoints, candidate_ids, current_window=None, *, initialization=False, stage='mapping'):
    """Filter ALL RGB and alternate-constraint camera sources in one boundary.

    Returning the original objects when off preserves generator consumption,
    duplicate candidate order and the legacy RNG path exactly.
    """
    config = getattr(owner, 'config', {})
    if not enabled(config):
        return viewpoints, candidate_ids, current_window
    admitted = {};blocked = []
    for uid, view in viewpoints.items():
        result = decision(config, view, initialization=initialization)
        if result['allowed']:
            admitted[uid] = view
        else:
            blocked.append(result)
    ids = [int(uid) for uid in candidate_ids if int(uid) in admitted]
    window = None if current_window is None else [int(uid) for uid in current_window if int(uid) in admitted]
    _report(owner, stage, len(admitted), blocked)
    return admitted, ids, window
