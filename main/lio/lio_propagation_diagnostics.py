"""Read-only attribution of the nominal IMU propagation on sampled frames.

The terms describe the model actually used, not ground-truth acceleration or
independent sensors. In particular, gravity and accelerometer bias are coupled.
"""
import numpy as np
from scipy.spatial.transform import Rotation


class PropagationDiagnostic:
    @classmethod
    def create(cls, owner, previous, current, state):
        if not owner.config.get('Training', {}).get('use_lio_motion_diagnostics', False):
            return None
        from main.lio.lio_motion_diagnostics import is_due
        if not is_due(owner, int(current.uid)):
            return None
        return cls(owner, previous, current, state)

    def __init__(self, owner, previous, current, state):
        from main.lio.lio_motion_diagnostics import snapshot_state
        self.owner, self.frame = owner, int(current.uid)
        self.previous_frame = int(previous.uid)
        self.start = snapshot_state(state)
        self.start_velocity = np.array(state['velocity_world'], dtype=float, copy=True)
        self.start_position = np.array(state['p_w_c'], dtype=float, copy=True)
        self.terms = {name: np.zeros(3) for name in ('raw_specific_force', 'accel_bias', 'gravity', 'lever_arm')}
        self.samples, self.duration = 0, 0.
        self.gyro_integral, self.accel_integral = np.zeros(3), np.zeros(3)

    def sample(self, R_before, R_after, gyro, previous_gyro, accel, bg, ba, gravity,
               lever, dt, use_accel):
        dt = float(dt)
        self.samples += 1
        self.duration += dt
        self.gyro_integral += np.asarray(gyro) * dt
        self.accel_integral += np.asarray(accel) * dt
        if not use_accel:
            return
        omega, omega0 = np.asarray(gyro) - bg, np.asarray(previous_gyro) - bg
        midpoint = np.asarray(R_before) @ Rotation.from_rotvec(omega * (.5 * dt)).as_matrix()
        self.terms['raw_specific_force'] += midpoint @ np.asarray(accel) * dt
        self.terms['accel_bias'] -= midpoint @ np.asarray(ba) * dt
        self.terms['gravity'] += np.asarray(gravity) * dt
        self.terms['lever_arm'] += (np.asarray(R_before) @ np.cross(omega0, lever)
                                    - np.asarray(R_after) @ np.cross(omega, lever))

    def finish(self, state, elapsed, use_accel):
        delta_v = np.asarray(state['velocity_world']) - self.start_velocity
        explained = sum(self.terms.values(), np.zeros(3))
        self.start['propagation'] = dict(
            frame=self.frame, previous_frame=self.previous_frame,
            dt_s=float(elapsed), imu_samples=self.samples,
            imu_duration_s=self.duration, accel_translation_enabled=bool(use_accel),
            model='midpoint_imu' if self.samples and use_accel else 'constant_velocity',
            gyro_camera_mean_rad_s=(self.gyro_integral / self.duration if self.duration else None),
            accel_camera_mean_m_s2=(self.accel_integral / self.duration if self.duration else None),
            delta_velocity_world_m_s=delta_v.copy(),
            delta_velocity_terms_world_m_s={k: v.copy() for k, v in self.terms.items()},
            delta_velocity_decomposition_error_m_s=float(np.linalg.norm(delta_v - explained)),
            displacement_world_m=(np.asarray(state['p_w_c']) - self.start_position).copy(),
            note='Nominal-model attribution; gravity and bias terms are correlated estimates, not independent truth.',
        )
        self.owner._lio_motion_start_state = dict(frame=self.frame, state=self.start)
