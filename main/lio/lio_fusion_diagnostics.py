"""Read-only diagnostics for the pose-observation ESKF fallback update."""
import json
import numpy as np


def safe_log_pose_fusion(owner, frame, *args, **kwargs):
    """Keep optional serialization/output failures outside the state update."""
    try:
        return log_pose_fusion(owner, frame, *args, **kwargs)
    except Exception as error:
        print('Frontend: LIOFusionDiagError ' + json.dumps(
            dict(frame=int(frame), stage='pose_fusion_logging', error_type=type(error).__name__,
                 error=str(error)[:240]), separators=(',', ':')), flush=True)
        return None


def _step_motion(position, reference_rotation, reference_position, dt):
    """Describe each pose against the same previous camera, never another branch."""
    world = np.asarray(position) - reference_position
    camera = reference_rotation.T @ world
    return dict(translation_world_m=world,
                translation_reference_camera_m=camera,
                translation_norm_m=float(np.linalg.norm(world)),
                forward_translation_m=float(camera[2]),
                step_average_velocity_world_mps=world / dt if dt is not None else None,
                step_average_velocity_reference_camera_mps=camera / dt if dt is not None else None)


def log_pose_fusion(owner, frame, pred_input, obs, residual=None, H=None,
                    R_meas=None, S=None, K=None, dx=None, noise=None, *,
                    reference_pose=None, reference_frame=None, dt=None,
                    observation_source=None):
    """Log before injection; ``fused_*`` are the planned nominal-state update.

    ``reference_pose`` is the previous final camera-to-world pose. All relative
    prediction/observation/fused motions use that single origin and orientation.
    Step-average velocity is displacement / supplied positive dt; it is not an
    independent velocity observation and differs from the ESKF velocity state.
    No state, optimizer, history or random generator is changed here.
    """
    cfg = owner.config.get('Training', {})
    if not cfg.get('use_lio_fusion_diagnostics', False):
        return
    start = int(cfg.get('lio_fusion_diagnostics_start_frame', 0))
    end = int(cfg.get('lio_fusion_diagnostics_end_frame', -1))
    interval = max(1, int(cfg.get('lio_fusion_diagnostics_interval', 1)))
    if frame < start or (end >= 0 and frame > end) or (frame - start) % interval:
        return
    state = owner.lio_state
    p = np.asarray(state['p_w_c'])
    velocity = np.asarray(state['velocity_world'])
    prediction = np.asarray(pred_input)
    rotation = np.asarray(state['R_w_c'])
    covariance = np.asarray(state['P'])
    vp_ids = np.arange(3, 9)
    input_rotation_cos = (np.trace(rotation.T @ prediction[:3, :3]) - 1.) / 2.
    record = dict(schema_version=2, frame=int(frame), path='pose_observation_eskf',
                  phase='before_state_injection',
                  fused_state_semantics='planned_prediction_plus_state_correction',
                  observation_available=obs is not None, observation_source=observation_source,
                  state_order='theta_rad,v_mps,p_m,bg_radps,ba_mps2'
                  + (',g_world_mps2' if state['P'].shape[0] >= 18 else ''),
                  residual_order='rotation_local_rad,translation_world_m',
                  pred_position=p, pred_velocity=velocity,
                  gravity_world=state.get('gravity_world'), bg=state['bg'], ba=state['ba'],
                  bias_initialized=bool(state.get('bias_initialized', False)),
                  input_prediction_position=prediction[:3, 3],
                  input_state_prediction_translation_gap_m=float(np.linalg.norm(prediction[:3, 3] - p)),
                  input_state_prediction_rotation_gap_deg=float(np.rad2deg(np.arccos(np.clip(input_rotation_cos, -1., 1.)))),
                  fitness=getattr(owner, '_last_lio_icp_fitness', None),
                  rmse=getattr(owner, '_last_lio_icp_rmse', None),
                  translation_fallback=bool(getattr(owner, '_lio_translation_fallback_active', False)),
                  prior_state_variance=np.diag(covariance),
                  prior_velocity_position_covariance=covariance[np.ix_(vp_ids, vp_ids)],
                  prior_velocity_position_order='velocity_world_mps,position_world_m')
    fused_position = p
    dt_s = float(dt) if dt is not None and np.isfinite(dt) and float(dt) > 0. else None
    reference = np.asarray(reference_pose) if reference_pose is not None else None
    if obs is not None:
        r = np.asarray(residual)
        correction = np.asarray(dx)
        pos_delta = correction[6:9]
        vel_delta = correction[3:6]
        gap = r[3:6]
        gap_sq = float(gap @ gap)
        position_from_rotation = K[6:9, :3] @ r[:3]
        position_from_translation = K[6:9, 3:6] @ gap
        velocity_from_rotation = K[3:6, :3] @ r[:3]
        velocity_from_translation = K[3:6, 3:6] @ gap
        fused_position = p + pos_delta
        gravity = np.asarray(state.get('gravity_world', [0., 0., 0.]))
        gravity_norm = float(np.linalg.norm(gravity))
        up = -gravity / gravity_norm if gravity_norm > 1e-8 else None
        try:
            nis = float(r @ np.linalg.solve(S, r))
        except np.linalg.LinAlgError:
            nis = None
        record.update(obs_position=np.asarray(obs)[:3, 3], innovation=r,
                      noise=noise, prior_pose_covariance=H @ state['P'] @ H.T,
                      measurement_covariance=R_meas, innovation_covariance=S,
                      kalman_gain=K, state_correction=correction,
                      fused_position=fused_position,
                      fused_velocity=velocity + vel_delta,
                      fused_bg=np.asarray(state['bg']) + correction[9:12],
                      fused_ba=np.asarray(state['ba']) + correction[12:15],
                      bg_delta_from_rotation_rhs=K[9:12, :3] @ r[:3],
                      bg_delta_from_translation_rhs=K[9:12, 3:6] @ gap,
                      bg_decomposition_error=float(np.linalg.norm(
                          K[9:12, :3] @ r[:3] + K[9:12, 3:6] @ gap - correction[9:12])),
                      position_correction_from_rotation=position_from_rotation,
                      position_correction_from_translation=position_from_translation,
                      position_decomposition_error_m=float(np.linalg.norm(position_from_rotation + position_from_translation - pos_delta)),
                      velocity_correction_from_rotation=velocity_from_rotation,
                      velocity_correction_from_translation=velocity_from_translation,
                      velocity_decomposition_error_mps=float(np.linalg.norm(velocity_from_rotation + velocity_from_translation - vel_delta)),
                      translation_gap_m=float(np.linalg.norm(gap)),
                      position_correction_m=float(np.linalg.norm(pos_delta)),
                      remaining_translation_gap_m=float(np.linalg.norm(gap - pos_delta)),
                      correction_along_gap_fraction=float(pos_delta @ gap) / gap_sq if gap_sq > 1e-12 else None,
                      correction_norm_response_ratio_not_gain=float(np.linalg.norm(pos_delta) / np.sqrt(gap_sq)) if gap_sq > 1e-12 else None,
                      response_ratio_semantics='Includes rotation and cross-axis contributions; response fractions/norm ratios are not Kalman gain entries.',
                      gravity_up_innovation_m=float(up @ gap) if up is not None else None,
                      gravity_up_correction_m=float(up @ pos_delta) if up is not None else None,
                      nis=nis)
        # Project the actual translation-observation gain, not the ratio of
        # step lengths. Rotation observations and other translation axes can
        # make the observed scalar response differ greatly from this entry.
        forward = (reference[:3, 2] if reference is not None else rotation[:, 2])
        forward_gap = float(forward @ gap)
        forward_correction = float(forward @ pos_delta)
        record['forward_response'] = dict(
            axis_basis='reference_camera_z' if reference is not None else 'prediction_camera_z',
            axis_world=forward,
            translation_innovation_m=forward_gap,
            position_correction_m=forward_correction,
            position_correction_from_rotation_m=float(forward @ position_from_rotation),
            position_correction_from_translation_m=float(forward @ position_from_translation),
            velocity_correction_mps=float(forward @ vel_delta),
            velocity_correction_from_rotation_mps=float(forward @ velocity_from_rotation),
            velocity_correction_from_translation_mps=float(forward @ velocity_from_translation),
            position_translation_kalman_gain=float(forward @ K[6:9, 3:6] @ forward),
            velocity_translation_kalman_gain_per_s=float(forward @ K[3:6, 3:6] @ forward),
            total_position_response_fraction_not_gain=forward_correction / forward_gap if abs(forward_gap) > 1e-12 else None,
        )
    if reference is not None:
        reference_rotation, reference_position = reference[:3, :3], reference[:3, 3]
        record['relative_motion'] = dict(
            reference_frame=int(reference_frame) if reference_frame is not None else None,
            reference_semantics='previous_final_camera_pose',
            reference_position_world_m=reference_position,
            reference_rotation_camera_to_world=reference_rotation,
            dt_s=dt_s,
            velocity_semantics='displacement_over_dt_not_an_independent_velocity_observation',
            prediction=_step_motion(p, reference_rotation, reference_position, dt_s),
            observation=_step_motion(np.asarray(obs)[:3, 3], reference_rotation, reference_position, dt_s) if obs is not None else None,
            fused=_step_motion(fused_position, reference_rotation, reference_position, dt_s),
        )
    def clean(value):
        if isinstance(value, np.ndarray):
            return clean(value.tolist())
        if isinstance(value, dict):
            return {k: clean(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [clean(v) for v in value]
        if isinstance(value, (float, np.floating)):
            return round(float(value), 10) if np.isfinite(value) else None
        return value
    from utils.logging_utils import Log
    Log('LIOFusionDiag ' + json.dumps(clean(record), allow_nan=False), tag='Frontend')
