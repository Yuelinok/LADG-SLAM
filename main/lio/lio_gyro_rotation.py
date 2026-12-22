"""Per-frame gyro prediction and rotation diagnostics for the LIO filter."""

import numpy as np


def validate_config(config):
    if config.get('Training', {}).get("use_lio_gyro_rotation_only", False):
        raise ValueError("KITTI LIO always estimates rotation and translation together")

def capture_prediction(owner, frame, imu_samples):
    """Retain a reference BEFORE any LiDAR update, for per-frame audits."""
    state = owner.lio_state
    state['gyro_rotation_prediction'] = dict(
        frame=int(frame), R=np.asarray(state['R_w_c']).copy(),
        covariance=np.asarray(state['P'])[:3, :3].copy(), imu_samples=len(imu_samples))


def diagnostic(state, cfg, frame):
    prediction = state.get('gyro_rotation_prediction')
    if prediction is None or prediction['frame'] != int(frame):
        return {}
    from scipy.spatial.transform import Rotation
    gap = float(np.degrees(Rotation.from_matrix(prediction['R'].T @ state['R_w_c']).magnitude()))
    covariance = np.asarray(state['P'])[:3, :3]
    return dict(gyro_rotation_only=False,
                lidar_rotation_correction_deg=gap,
                gyro_rotation_covariance_change_max=float(np.max(np.abs(covariance - prediction['covariance']))),
                gyro_rotation_prior_std_deg=np.degrees(np.sqrt(np.maximum(np.diag(prediction['covariance']), 0.))).tolist(),
                gyro_rotation_retained_std_deg=np.degrees(np.sqrt(np.maximum(np.diag(covariance), 0.))).tolist(),
                gyro_rotation_imu_samples=prediction['imu_samples'])
