"""Read-only diagnostics for direct point-to-plane ESKF bias feedback."""
import json
import numpy as np


def enabled(owner, frame):
    cfg = owner.config.get('Training', {})
    start = int(cfg.get('lio_fusion_diagnostics_start_frame', 0))
    end = int(cfg.get('lio_fusion_diagnostics_end_frame', -1))
    interval = max(1, int(cfg.get('lio_fusion_diagnostics_interval', 1)))
    return (bool(cfg.get('use_lio_bias_diagnostics', False)) and frame >= start
            and (end < 0 or frame <= end) and (frame - start) % interval == 0)


def _clean(value):
    if isinstance(value, np.ndarray):
        return _clean(value.tolist())
    if isinstance(value, dict):
        return {k: _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, np.integer):
        return int(value)
    return value


class DirectBiasDiagnostic:
    def __init__(self, owner, frame, prior_P):
        self.owner = owner
        state = owner.lio_state
        self.record = dict(frame=int(frame), path='direct_scan_to_map_eskf',
                           state_order='theta_rad,v_mps,p_m,bg_radps,ba_mps2'
                           + (',g_world_mps2' if prior_P.shape[0] >= 18 else ''),
                           prior_covariance=np.array(prior_P, copy=True),
                           prior_covariance_eigenvalues=np.linalg.eigvalsh(prior_P),
                           prior={k: np.array(state[k], copy=True) for k in
                                  ('R_w_c', 'p_w_c', 'velocity_world', 'bg', 'ba', 'gravity_world')},
                           bias_initialized=bool(state.get('bias_initialized', False)),
                           iterations=[])
        from main.lio.lio_gyro_bias import bias_diagnostic
        self.record.update(bias_diagnostic(state, owner.config['Training']))

    def iteration(self, info_post, prior_info, rhs_meas, delta_before,
                  raw_dx, applied_dx, residuals, eigenvalues, weak_mask,
                  update_parts=None):
        # Information-vector response, NOT a Kalman gain for individual points.
        rhs = np.zeros((info_post.shape[0], 3))
        rhs[:3, 0] = rhs_meas[:3]
        rhs[6:9, 1] = rhs_meas[6:9]
        rhs[:, 2] = -prior_info @ delta_before
        if update_parts is not None:
            parts = update_parts
            self.record['direct_rotation_guard'] = True
        else:
            parts = np.linalg.solve(info_post, rhs)
        residuals = np.asarray(residuals)
        self.record['iterations'].append(dict(
            index=len(self.record['iterations']), correspondences=int(residuals.size),
            residual_rmse=float(np.sqrt(np.mean(residuals ** 2))),
            residual_mean=float(np.mean(residuals)),
            pose_info_eigenvalues=eigenvalues.copy(), weak_mask=weak_mask.tolist(),
            raw_dx=raw_dx.copy(), applied_dx=applied_dx.copy(),
            delta_before=delta_before.copy(),
            pose_step_clipped=bool(np.any(raw_dx != applied_dx)),
            ba_delta_from_rotation_rhs=parts[12:15, 0],
            ba_delta_from_translation_rhs=parts[12:15, 1],
            ba_delta_from_prior_rhs=parts[12:15, 2],
            bg_delta_from_rotation_rhs=parts[9:12, 0],
            bg_delta_from_translation_rhs=parts[9:12, 1],
            bg_delta_from_prior_rhs=parts[9:12, 2],
            decomposition_error=float(np.linalg.norm(parts.sum(axis=1) - raw_dx))))

    def finish(self, accepted, reason, delta_total):
        state = self.owner.lio_state
        record = self.record
        record.update(accepted=bool(accepted), reason=reason,
                      candidate_delta=delta_total,
                      candidate_ba=record['prior']['ba'] + delta_total[12:15],
                      candidate_bg=record['prior']['bg'] + delta_total[9:12],
                      retained_ba=state['ba'], retained_bg=state['bg'],
                      retained_velocity=state['velocity_world'],
                      retained_gravity=state['gravity_world'],
                      retained_covariance_diagonal=np.diag(state['P']),
                      fitness=getattr(self.owner, '_last_lio_icp_fitness', None),
                      rmse=getattr(self.owner, '_last_lio_icp_rmse', None))
        record['retained_ba_norm'] = float(np.linalg.norm(state['ba']))
        from utils.logging_utils import Log
        from rich.text import Text
        # Boolean arrays otherwise look like Rich markup and disappear from JSON.
        Log(Text('LIOBiasDiag ' + json.dumps(_clean(record), allow_nan=False)), tag='Frontend')
