"""Optional metric-LIO keyframe cadence and matching photo-tracking schedule.

This deliberately changes keyframe/mapping frequency. It does not drop images,
lower a candidate's photo budget, replace observations, or bypass final guards.
"""
import math
from numbers import Integral

OPTION = 'lio_tracking_keyframe_interval'
CERTIFICATE = '_lio_schedule_observation'
DECISION = '_lio_keyframe_schedule'
PENDING_NATIVE = '_lio_schedule_pending_native_assignment'
NATIVE_CERTIFICATE = '_lio_schedule_native_seed_certificate'
BOUND_NATIVE_SEED = '_lio_schedule_bound_native_seed'
PENDING_NHC = '_lio_schedule_pending_nhc_commit'
SOURCES = {'direct', 'tight', 'scan_to_map_icp', 'frame_to_frame_icp', 'validated_raw_pair'}


def interval(config):
    value = config.get('Training', {}).get(OPTION, 0)
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
        raise ValueError(OPTION + ' must be a nonnegative integer')
    return int(value)


def begin(owner, view):
    if not interval(owner.config):
        return
    setattr(view, CERTIFICATE, None)
    setattr(view, DECISION, None)
    setattr(view, PENDING_NATIVE, None)
    setattr(view, NATIVE_CERTIFICATE, None)
    setattr(view, BOUND_NATIVE_SEED, None)
    setattr(view, PENDING_NHC, None)


def accept_observation(owner, view, *args, **kwargs):
    """Call the original commit hook, then capture its actual coordinate epoch."""
    from main.lio.lio_submap import accept_observation as original
    quality = original(owner, view, *args, **kwargs)
    if not interval(owner.config):
        return quality
    state = getattr(owner, 'lio_state', None)
    frame = int(view.uid)
    if (not isinstance(state, dict) or state.get('last_uid') != frame
            or quality.get('frame') != frame):
        return quality
    import numpy as np
    rotation, position = state.get('R_w_c'), state.get('p_w_c')
    if rotation is None or position is None:
        return quality
    pose = np.eye(4)
    pose[:3, :3], pose[:3, 3] = rotation, position
    proof = dict(frame=frame,
        version=int(getattr(owner, '_loop_pose_version', 0)), quality=quality,
        initialized=state.get('bias_initialized') is True,
        state_identity=id(state), filtered_pose=pose)
    setattr(view, CERTIFICATE, proof)
    _promote_native_assignment(owner, view, proof)
    return quality


def _metric(view, version):
    proof = getattr(view, CERTIFICATE, None)
    quality = getattr(view, 'lio_registration_quality', None)
    if (not isinstance(proof, dict) or not isinstance(quality, dict)
            or proof.get('frame') != int(view.uid) or quality.get('frame') != int(view.uid)
            or proof.get('quality') is not quality):
        return None, 'missing_current_metric_commit'
    if proof.get('version') != version or quality.get('pose_version', version) != version:
        return None, 'observation_epoch_mismatch'
    if (quality.get('source') not in SOURCES or quality.get('metric_translation') is not True
            or quality.get('translation_source') == 'prediction'):
        return None, 'nonmetric_observation'
    if quality['source'] == 'validated_raw_pair' and quality.get('consistency_validated') is not True:
        return None, 'unvalidated_raw_pair'
    try:
        values = [float(quality[key]) for key in ('fitness', 'inliers', 'rmse')]
    except (KeyError, TypeError, ValueError, OverflowError):
        return None, 'missing_observation_quality'
    if not all(math.isfinite(x) for x in values) or values[0] <= 0 or values[1] <= 0 or values[2] < 0:
        return None, 'invalid_observation_quality'
    if proof.get('initialized') is not True:
        return None, 'observation_before_imu_initialization'
    return proof, 'metric_commit'


def _array_stamp(value):
    import numpy as np
    value = np.asarray(value)
    return value.dtype.str, tuple(value.shape), value.tobytes(order='C')


def _camera_token(view):
    # Metadata only: never copy camera tensor values from CUDA. Current camera
    # writers replace R/T or advance Tensor._version; raw .data/storage writes
    # are outside that controlled assignment contract.
    try:
        values = [getattr(view, name) for name in ('R', 'T')]
        if tuple(values[0].shape) != (3, 3) or tuple(values[1].shape) != (3,):
            return None
        return tuple((id(value), int(value._version), tuple(value.shape), str(value.dtype))
                     for value in values)
    except (AttributeError, TypeError, ValueError, RuntimeError):
        return None


def _state_stamp(state):
    return (id(state), state.get('last_uid'), state.get('bias_initialized'),
            _array_stamp(state['R_w_c']), _array_stamp(state['p_w_c']))


def _quality_stamp(quality):
    """Freeze every supported provenance field, including the raw pose array."""
    import numpy as np
    fields = []
    for key in sorted(quality):
        if not isinstance(key, str):
            raise ValueError('unsupported quality key')
        value = quality[key]
        if isinstance(value, np.ndarray):
            item = ('array', _array_stamp(value))
        elif isinstance(value, np.generic) and value.dtype.kind in 'biuf':
            item = ('numpy_scalar', _array_stamp(value))
        elif value is None or type(value) in (str, int, bool):
            item = (type(value).__name__, value)
        elif type(value) is float:
            item = ('float', value.hex())
        else:
            raise ValueError('unsupported quality value')
        fields.append((key, item))
    return id(quality), tuple(fields)


def _proof_stamp(proof):
    return (id(proof), proof['frame'], proof['version'], proof['initialized'],
            proof['state_identity'], _array_stamp(proof['filtered_pose']),
            _quality_stamp(proof['quality']))


def _same_physical_pose(first, second):
    import numpy as np
    return (first.shape == (4, 4) and second.shape == (4, 4)
            and np.isfinite(first).all() and np.isfinite(second).all()
            and np.allclose(first[:3, :3], second[:3, :3], atol=1e-4, rtol=0)
            and np.allclose(first[:3, 3], second[:3, 3], atol=1e-3, rtol=0))


def begin_native_camera_assignment(owner, view, native_pose, assigned_w2c, *, observation_accepted):
    """Check the native input before the existing Camera.update_RT assignment.

    The accepted provenance does not exist yet. The original commit wrapper
    must later promote this pending evidence with the actual current quality.
    """
    if not interval(owner.config):
        return None
    for name in (PENDING_NATIVE, NATIVE_CERTIFICATE, BOUND_NATIVE_SEED):
        setattr(view, name, None)
    if observation_accepted is not True:
        return None
    import numpy as np
    try:
        state = owner.lio_state
        if (not isinstance(state, dict) or state.get('last_uid') != int(view.uid)
                or state.get('bias_initialized') is not True):
            return None
        native = np.asarray(native_pose, dtype=np.float64)
        expected = np.eye(4, dtype=np.float64)
        expected[:3, :3], expected[:3, 3] = state['R_w_c'], state['p_w_c']
        if not _same_physical_pose(native, expected):
            return None
        # Verify the exact pre-sanitization float32 array used by the caller,
        # without reading the already-created CUDA tensor back to the host.
        assigned = np.asarray(assigned_w2c)
        if (assigned.dtype != np.float32 or assigned.shape != (4, 4)
                or not np.array_equal(assigned, np.linalg.inv(native).astype(np.float32))):
            return None
        return dict(frame=int(view.uid), version=int(getattr(owner, '_loop_pose_version', 0)),
                    state=_state_stamp(state), native_pose=native.copy(),
                    previous_camera_token=_camera_token(view))
    except Exception:
        return None


def finish_native_camera_assignment(owner, view, pending, assignment_accepted):
    if not interval(owner.config) or pending is None or assignment_accepted is not True:
        return
    try:
        if (pending['frame'] != int(view.uid)
                or pending['version'] != int(getattr(owner, '_loop_pose_version', 0))
                or pending['state'] != _state_stamp(owner.lio_state)):
            return
        token = _camera_token(view)
        if token is None or token == pending['previous_camera_token']:
            return
        pending['camera_token'] = token
        setattr(view, PENDING_NATIVE, pending)
    except Exception:
        return


def _promote_native_assignment(owner, view, proof):
    pending = getattr(view, PENDING_NATIVE, None)
    setattr(view, PENDING_NATIVE, None)  # A native assignment certifies one commit only.
    setattr(view, NATIVE_CERTIFICATE, None)
    setattr(view, BOUND_NATIVE_SEED, None)
    if pending is None:
        return
    try:
        version = int(getattr(owner, '_loop_pose_version', 0))
        current, _ = _metric(view, version)
        if (current is not proof or pending['frame'] != int(view.uid)
                or pending['version'] != version
                or pending['state'] != _state_stamp(owner.lio_state)
                or pending['camera_token'] != _camera_token(view)
                or not _same_physical_pose(pending['native_pose'], proof['filtered_pose'])):
            return
        certificate = dict(frame=int(view.uid), version=version,
            camera_token=pending['camera_token'], state=pending['state'],
            proof=_proof_stamp(proof))
        setattr(view, NATIVE_CERTIFICATE, certificate)
    except Exception:
        return


def _native_certificate_current(owner, view, proof, certificate):
    if not isinstance(certificate, dict):
        return False, 'missing_native_assignment'
    if (certificate['frame'] != int(view.uid)
            or certificate['version'] != int(getattr(owner, '_loop_pose_version', 0))):
        return False, 'native_assignment_epoch_or_frame'
    if certificate['camera_token'] != _camera_token(view):
        return False, 'native_assignment_camera_changed'
    if certificate['state'] != _state_stamp(owner.lio_state):
        return False, 'native_assignment_state_changed'
    if certificate['proof'] != _proof_stamp(proof):
        return False, 'native_assignment_proof_or_quality_changed'
    return True, 'verified_native_camera_assignment'


def begin_nhc_commit(owner, view, candidate):
    """Start one filtered-posterior receipt, without creating an observation.

    The physical NHC solver calls this only after all of its rejection gates.
    A receipt can preserve an existing metric observation's provenance; it
    cannot manufacture provenance for a prediction or an unverified camera.
    """
    if not interval(owner.config) or not owner.config['Training'].get('use_lio_nhc', False):
        return None
    setattr(view, PENDING_NHC, None)
    import numpy as np
    try:
        version = int(getattr(owner, '_loop_pose_version', 0))
        proof, _ = _metric(view, version)
        certificate = getattr(view, NATIVE_CERTIFICATE, None)
        valid, _ = _native_certificate_current(owner, view, proof, certificate)
        state = owner.lio_state
        motion = state.get('nhc_motion')
        if (not valid or proof['state_identity'] != id(state)
                or state.get('last_uid') != int(view.uid)
                or state.get('bias_initialized') is not True
                or not isinstance(motion, dict) or motion.get('frame') != int(view.uid)
                or not getattr(owner.dataset, 'oxts_cam_from_imu_calibrated', False)):
            return None
        from main.evaluation.trajectory_reference import valid_pose
        calibration = getattr(owner.dataset, 'oxts_cam_from_imu', None)
        if calibration is None or not valid_pose(calibration):
            return None
        pose = np.asarray(candidate['T_w_c'], dtype=np.float64)
        if (candidate.get('last_uid') != int(view.uid)
                or candidate.get('bias_initialized') is not True
                or not valid_pose(pose)
                or not np.array_equal(pose[:3, :3], candidate['R_w_c'])
                or not np.array_equal(pose[:3, 3], candidate['p_w_c'])):
            return None
        receipt = dict(frame=int(view.uid), version=version,
            state_before=_state_stamp(state), proof_before=_proof_stamp(proof),
            certificate_identity=id(certificate), certificate_before=dict(certificate),
            motion_before=_quality_stamp(motion), calibration_before=_array_stamp(calibration),
            native_pose=pose.copy(),
            previous_camera_token=_camera_token(view))
        setattr(view, PENDING_NHC, receipt)
        return receipt
    except Exception:
        return None


def note_nhc_camera_conversion(owner, view, receipt, native_pose, assigned_w2c):
    """Verify the existing setter's actual CPU conversion, before CUDA upload."""
    if not interval(owner.config):
        return
    import numpy as np
    try:
        if (getattr(view, PENDING_NHC, None) is not receipt
                or receipt['frame'] != int(view.uid)
                or receipt['version'] != int(getattr(owner, '_loop_pose_version', 0))
                or receipt['state_before'] != _state_stamp(owner.lio_state)
                or receipt['previous_camera_token'] != _camera_token(view)):
            return
        pose, assigned = np.asarray(native_pose), np.asarray(assigned_w2c)
        if (not np.array_equal(pose, receipt['native_pose'])
                or assigned.dtype != np.float32 or assigned.shape != (4, 4)
                or not np.array_equal(assigned, np.linalg.inv(pose).astype(np.float32))):
            return
        receipt['conversion_verified'] = True
    except Exception:
        return


def finish_nhc_camera_assignment(owner, view, receipt, assignment_accepted):
    if not interval(owner.config) or assignment_accepted is not True:
        return
    try:
        if (getattr(view, PENDING_NHC, None) is not receipt
                or receipt.get('conversion_verified') is not True
                or receipt['frame'] != int(view.uid)
                or receipt['version'] != int(getattr(owner, '_loop_pose_version', 0))
                or receipt['state_before'] != _state_stamp(owner.lio_state)):
            return
        token = _camera_token(view)
        if token is not None and token != receipt['previous_camera_token']:
            receipt['camera_token'] = token
    except Exception:
        return


def finish_nhc_commit(owner, view, receipt):
    """Refresh only after both the real camera assignment and state commit."""
    if not interval(owner.config) or receipt is None:
        return False
    try:
        if getattr(view, PENDING_NHC, None) is not receipt:
            return False
        setattr(view, PENDING_NHC, None)  # A successful receipt is single-use.
        proof, _ = _metric(view, int(getattr(owner, '_loop_pose_version', 0)))
        state = owner.lio_state
        if (receipt['frame'] != int(view.uid)
                or receipt['version'] != int(getattr(owner, '_loop_pose_version', 0))
                or receipt['proof_before'] != _proof_stamp(proof)
                or receipt['certificate_identity'] != id(getattr(view, NATIVE_CERTIFICATE, None))
                or receipt['certificate_before'] != getattr(view, NATIVE_CERTIFICATE, None)
                or id(state) != receipt['state_before'][0]
                or state.get('last_uid') != int(view.uid)
                or state.get('bias_initialized') is not True
                or receipt['motion_before'] != _quality_stamp(state.get('nhc_motion'))
                or not getattr(owner.dataset, 'oxts_cam_from_imu_calibrated', False)
                or receipt['calibration_before'] != _array_stamp(owner.dataset.oxts_cam_from_imu)
                or receipt.get('camera_token') is None
                or receipt['camera_token'] != _camera_token(view)):
            return False
        import numpy as np
        pose = receipt['native_pose']
        if (not np.array_equal(state['R_w_c'], pose[:3, :3])
                or not np.array_equal(state['p_w_c'], pose[:3, 3])
                or not np.array_equal(state['T_w_c'], pose)):
            return False
        proof['filtered_pose'] = pose.copy()
        setattr(view, BOUND_NATIVE_SEED, None)
        setattr(view, NATIVE_CERTIFICATE, dict(frame=int(view.uid), version=receipt['version'],
            camera_token=receipt['camera_token'], state=_state_stamp(state), proof=_proof_stamp(proof)))
        return True
    except Exception:
        return False


def bind_initial_seed(owner, view, initial_w2c):
    """Bind only the CPU array the tracking path already captured once."""
    if not interval(owner.config):
        return False
    setattr(view, BOUND_NATIVE_SEED, None)
    try:
        proof, _ = _metric(view, int(getattr(owner, '_loop_pose_version', 0)))
        certificate = getattr(view, NATIVE_CERTIFICATE, None)
        valid, _ = _native_certificate_current(owner, view, proof, certificate)
        if not valid:
            return False
        setattr(view, BOUND_NATIVE_SEED, dict(certificate_identity=id(certificate),
            # Immutable bytes copy: subsequent writes to the caller's CPU
            # array cannot silently rewrite the certified initial seed.
            seed=_array_stamp(initial_w2c)))
        return True
    except Exception:
        return False


def _bound_native_seed(owner, view, proof, initial_w2c):
    try:
        certificate = getattr(view, NATIVE_CERTIFICATE, None)
        valid, reason = _native_certificate_current(owner, view, proof, certificate)
        if not valid:
            return valid, reason
        bound = getattr(view, BOUND_NATIVE_SEED, None)
        if not isinstance(bound, dict) or bound['certificate_identity'] != id(certificate):
            return False, 'native_assignment_seed_not_bound'
        if bound['seed'] != _array_stamp(initial_w2c):
            return False, 'native_assignment_seed_array_changed'
        return True, reason
    except Exception:
        return False, 'invalid_native_assignment_certificate'


def _seed_mismatch_diagnostics(view, initial_w2c, seed, expected, raw_expected):
    """CPU-only measurements after rejection; never repair or accept a seed."""
    import numpy as np
    def finite(value):
        value = float(value)
        return value if math.isfinite(value) else None
    def norm(value):
        return finite(math.hypot(*(float(x) for x in value.reshape(-1))))
    def dtype(value):
        result = getattr(value, 'dtype', None)
        return str(result) if result is not None else None
    with np.errstate(all='ignore'):
        translation = seed[:3, 3] - expected[:3, 3]
        rotation = seed[:3, :3] - expected[:3, :3]
        return dict(translation_norm_m=norm(translation),
            translation_max_component_m=finite(np.abs(translation).max()),
            translation_components_m=[finite(x) for x in translation],
            rotation_max_component=finite(np.abs(rotation).max()),
            rotation_frobenius=norm(rotation),
            seed_position_norm_m=norm(seed[:3, 3]),
            expected_position_norm_m=norm(expected[:3, 3]),
            initial_w2c_dtype=dtype(initial_w2c),
            inverted_seed_dtype=dtype(seed), expected_pose_dtype=dtype(raw_expected),
            camera_R_dtype=dtype(getattr(view, 'R', None)),
            camera_T_dtype=dtype(getattr(view, 'T', None)))


def prepare(owner, previous, view, *, using_lio, initial_w2c, reference):
    spacing = interval(owner.config)
    if not spacing:
        return False
    frame, version = int(view.uid), int(getattr(owner, '_loop_pose_version', 0))
    record = dict(frame=frame, version=version, interval=spacing, active=False,
                  reason='not_ready', reference=reference, photo_skip=False,
                  pre_candidate=None, final_candidate=None, exception=None,
                  phase='tracking_complete')
    setattr(view, DECISION, record)
    def fail(reason):
        record['reason'] = reason
        return False
    if not using_lio or getattr(owner, 'use_oxts_pose', False):
        return fail('not_lio_initialization')
    if not getattr(owner, 'monocular', False) or not getattr(owner, 'initialized', False):
        return fail('mono_map_initialization')
    state = getattr(owner, 'lio_state', None)
    if (not isinstance(state, dict) or state.get('last_uid') != frame
            or state.get('bias_initialized') is not True):
        return fail('imu_initialization')
    proof, reason = _metric(view, version)
    if proof is None:
        return fail(reason)
    record['source'] = view.lio_registration_quality['source']
    if proof.get('state_identity') != id(state):
        return fail('state_replaced')
    if getattr(owner, '_lio_pending_recovery_plan', None) is not None:
        return fail('pending_metric_recovery')
    old = getattr(previous, CERTIFICATE, None)
    if isinstance(old, dict) and old.get('version') != version:
        return fail('epoch_transition')
    previous_proof, _ = _metric(previous, version)
    if previous_proof is None:
        return fail('metric_recovery')
    if int(view.uid)-int(previous.uid) != int(getattr(owner, 'use_every_n_frames', 1)):
        return fail('processed_frame_gap')
    if reference is None or not hasattr(owner, 'median_depth'):
        return fail('missing_keyframe_reference')
    if getattr(owner, 'requested_keyframe', 0) > 0:
        return fail('pending_keyframe')
    import numpy as np
    try:
        seed = np.asarray(initial_w2c, dtype=np.float64)
        expected = np.asarray(proof['filtered_pose'], dtype=np.float64)
        if seed.shape != (4, 4) or expected.shape != (4, 4) or not np.isfinite(seed).all() or not np.isfinite(expected).all():
            return fail('invalid_photo_seed')
        seed = np.linalg.inv(seed)
    except (TypeError, ValueError, np.linalg.LinAlgError):
        return fail('invalid_photo_seed')
    if (not np.allclose(seed[:3, :3], expected[:3, :3], atol=1e-4, rtol=0)
            or not np.allclose(seed[:3, 3], expected[:3, 3], atol=1e-3, rtol=0)):
        try:
            record['seed_mismatch'] = _seed_mismatch_diagnostics(
                view, initial_w2c, seed, expected, proof['filtered_pose'])
        except Exception as error:
            # Diagnostic failures cannot change the original refusal/fallback.
            record['seed_mismatch_error'] = type(error).__name__
        certified, certificate_reason = _bound_native_seed(owner, view, proof, initial_w2c)
        record['native_seed_certificate'] = certified
        record['native_seed_certificate_reason'] = certificate_reason
        if not certified:
            return fail('photo_seed_world_mismatch')
        record['numerical_seed_recovery'] = True
    record.update(active=True, reason='metric_lio_schedule')
    return True


def candidate(owner, frame, reference, original, *, precheck=False,
              rotation=False, forced=False, render_failed=False):
    """One spacing policy for preview and final; retain legacy exceptions."""
    if not interval(owner.config):
        return original
    view = owner.cameras.get(int(frame))
    record = getattr(view, DECISION, None)
    if (not isinstance(record, dict) or not record.get('active')
            or record.get('frame') != int(frame)
            or record.get('version') != int(getattr(owner, '_loop_pose_version', 0))):
        return original
    exception = ('render_failed' if render_failed else 'forced_keyframe' if forced
                 else 'large_rotation' if rotation else None)
    if not precheck and exception is None:
        # A preview failure/turn already retained full photo tracking. Keep
        # this frame's protected path consistent if the final render recovers.
        exception = record.get('exception')
    decision = bool(original)
    if exception is None and int(frame)-int(reference) < record['interval']:
        decision = False
    # A noncandidate used only the LIO seed. Re-evaluating after median_depth
    # changes must not promote an ordinary KF which never ran photo tracking.
    if not precheck and exception is None and record.get('photo_skip'):
        decision = False
    if precheck:
        record.update(pre_candidate=decision, pre_reference=int(reference), exception=exception)
    else:
        record.update(final_candidate=decision, final_exception=exception)
    return decision


def skip_photo(view, candidate):
    record = getattr(view, DECISION, None)
    if not isinstance(record, dict) or not record.get('active'):
        return not candidate
    skip = not bool(candidate) and record.get('exception') is None
    record['photo_skip'] = bool(skip)
    return skip


def finish(owner, view, steps, skipped, rejection):
    if not interval(owner.config):
        return
    record = getattr(view, DECISION, None)
    if not isinstance(record, dict):
        return
    record.update(completed_steps=int(steps), tracking_skipped=bool(skipped), rejection=rejection)
    stats = getattr(owner, '_lio_keyframe_schedule_stats', None)
    if stats is None:
        stats = dict(calls=0, active=0, photo_skipped=0, photo_steps=0,
                     native_seed_recoveries=0, reasons={})
        owner._lio_keyframe_schedule_stats = stats
    stats['calls'] += 1; stats['active'] += int(record['active'])
    stats['photo_skipped'] += int(record.get('photo_skip', False))
    stats['photo_steps'] += int(steps)
    stats['native_seed_recoveries'] = stats.get('native_seed_recoveries', 0) + int(record.get('numerical_seed_recovery', False))
    reason = record['reason']
    first = reason not in stats['reasons']
    stats['reasons'][reason] = stats['reasons'].get(reason, 0)+1
    if first or stats['calls'] % 25 == 0:
        import json
        print('Frontend: LIOKeyframeSchedule ' + json.dumps(dict(record, cumulative=stats),
              allow_nan=False, separators=(',', ':')), flush=True)
