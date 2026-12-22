"""Diagnostic summary of estimated camera-frame gyro bias uncertainty."""
import numpy as np


def bias_diagnostic(state, cfg):
    record = dict(gyro_bias_mode='estimated', gyro_bias_prior_cam=None)
    if state is not None and 'P' in state:
        P = np.asarray(state['P'])
        active = np.r_[0:9, 12:P.shape[0]]
        record.update(bg_cov_diag=np.diag(P)[9:12].tolist(),
                      bg_cross_cov_max=float(np.max(np.abs(P[9:12, active]))))
    return record
