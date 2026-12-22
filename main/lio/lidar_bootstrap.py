"""Bounded scan registration and camera velocity history for moving starts.

All deltas map the current sensor into the previous sensor. Only measured,
validated LiDAR deltas enter the history: neither visual poses, IMU acceleration,
OXTS navigation velocity nor a predicted fallback is a velocity measurement.
"""

import numpy as np
from scipy.spatial.transform import Rotation

from tracking.tracking_geometry import LocalPlaneSearch, rotation_difference_deg


def valid_transform(T):
    if T is None:
        return False
    T = np.asarray(T)
    return (T.shape == (4, 4) and np.isfinite(T).all()
            and np.allclose(T[3], [0., 0., 0., 1.], atol=1e-6)
            and np.allclose(T[:3, :3].T @ T[:3, :3], np.eye(3), atol=1e-4)
            and abs(np.linalg.det(T[:3, :3]) - 1.) < 1e-4)


def frame_dt(dataset, first, last, fallback=.1):
    """Do not disguise corrupt/present timestamps as a valid .1 second pair."""
    if first < 0 or last <= first:
        return None
    for name in ('oxts_timestamps', 'image_timestamps'):
        ts = getattr(dataset, name, None)
        if ts is None:
            continue
        if last >= len(ts):
            return None
        dt = float(ts[last] - ts[first])
        return dt if np.isfinite(dt) and dt > 0. else None
    return float(fallback) * (last - first)


def gyro_rotation(samples, duration):
    """Short raw-gyro rotation; intentionally never integrates acceleration."""
    R, elapsed = np.eye(3), 0.
    if not samples or duration is None or not np.isfinite(duration) or duration <= 0.:
        return None
    for sample in samples:
        dt = float(sample['dt'])
        gyro = np.asarray(sample['gyro_cam'], dtype=np.float64)
        if (not np.isfinite(dt) or not 0. < dt <= .5 or gyro.shape != (3,)
                or not np.isfinite(gyro).all() or np.linalg.norm(gyro) > 10.):
            return None
        R = R @ Rotation.from_rotvec(gyro * dt).as_matrix()
        elapsed += dt
    if abs(elapsed - duration) > max(.002, .02 * duration):
        return None
    return R


class LidarMotionBootstrap:
    def __init__(self, config):
        self.cfg = config
        self.history = []
        self.diag = {}
        self.attempts = 0

    def begin(self, previous, current, dt, samples=(), imu_lever=None):
        self.previous, self.current, self.dt = int(previous), int(current), dt
        self.diag = dict(frame=self.current, previous_frame=self.previous,
                         accepted=False, velocity_evidence=False, reason='not_registered')
        self.seed = np.eye(4)
        self.gyro = gyro_rotation(samples, dt)
        if self.history and self.history[-1]['current'] != previous:
            self.history.clear()
        self.attempts += 1
        if (dt is None or not np.isfinite(dt) or not 0. < dt <= self.cfg.get('lidar_bootstrap_max_dt', .5)
                or current <= previous):
            self.reject('invalid_time_interval')
            return False
        if self.attempts > int(self.cfg.get('lidar_bootstrap_max_frames', 30)):
            self.reject('startup_budget_exhausted')
            return False
        velocity, _, _ = self.velocity(previous, min_pairs=1)
        if self.history:
            last = self.history[-1]
            self.seed[:3, :3] = Rotation.from_rotvec(
                Rotation.from_matrix(last['delta'][:3, :3]).as_rotvec() * dt / last['dt']).as_matrix()
        if self.gyro is not None:
            self.seed[:3, :3] = self.gyro
        if velocity is not None:
            self.seed[:3, 3] = velocity * dt
        elif self.gyro is not None and imu_lever is not None:
            lever = np.asarray(imu_lever, dtype=np.float64)
            if lever.shape == (3,) and np.isfinite(lever).all():
                # With no metric motion yet, rotate about the IMU origin.
                self.seed[:3, 3] = (np.eye(3) - self.gyro) @ lever
        self.diag.update(dt_s=float(dt), gyro_seed=self.gyro is not None,
                         velocity_seed=velocity is not None,
                         seed_translation_m=float(np.linalg.norm(self.seed[:3, 3])))
        return True

    def reject(self, reason):
        self.diag.update(accepted=False, reason=reason, velocity_evidence=False)
        # Do not carry velocity across missing/rejected measurements.
        self.history.clear()

    @staticmethod
    def _bounded(cloud, maximum):
        n = len(cloud.points)
        if n > maximum:
            return cloud.select_by_index(np.linspace(0, n - 1, maximum, dtype=np.int64))
        return cloud

    def register(self, o3d, source, target, camera_from_lidar):
        """Startup-only coarse/fine GICP, then symmetric geometric validation."""
        E = np.asarray(camera_from_lidar, dtype=np.float64)
        if not valid_transform(E):
            self.reject('invalid_lidar_extrinsic')
            return None
        if min(len(source.points), len(target.points)) < int(self.cfg.get('lidar_icp_min_points', 120)):
            self.reject('insufficient_points')
            return None
        reg = o3d.pipelines.registration
        transform = np.linalg.inv(E) @ self.seed @ E
        source_limit = max(120, int(self.cfg.get('lidar_bootstrap_source_points', 6000)))
        target_limit = max(120, int(self.cfg.get('lidar_bootstrap_target_points', 20000)))
        fine_distance = float(self.cfg.get('lidar_icp_max_correspondence_distance', 1.2))
        try:
            for voxel, distance, iterations in (
                (max(.8, 3. * float(self.cfg.get('lidar_icp_voxel_size', .3))),
                 max(3., 2. * fine_distance), 30),
                (0., fine_distance, 20),
            ):
                s = source.voxel_down_sample(voxel) if voxel else source
                t = target.voxel_down_sample(voxel) if voxel else target
                s, t = self._bounded(s, source_limit), self._bounded(t, target_limit)
                if min(len(s.points), len(t.points)) < 30:
                    self.reject('insufficient_coarse_points')
                    return None
                result = reg.registration_generalized_icp(
                    s, t, distance, transform,
                    reg.TransformationEstimationForGeneralizedICP(),
                    reg.ICPConvergenceCriteria(max_iteration=iterations))
                transform = np.asarray(result.transformation)
                if not valid_transform(transform):
                    self.reject('invalid_registration_transform')
                    return None
            # Match validation density in the two directions; a sparse source
            # otherwise makes the reverse fitness depend on the point budget.
            s, t = self._bounded(source, target_limit), self._bounded(target, target_limit)
            forward = reg.evaluate_registration(s, t, fine_distance, transform)
            reverse = reg.evaluate_registration(t, s, fine_distance, np.linalg.inv(transform))
        except (RuntimeError, ValueError, np.linalg.LinAlgError) as error:
            self.reject('registration_error:' + type(error).__name__)
            return None
        camera_delta = E @ transform @ np.linalg.inv(E)
        speed = float(np.linalg.norm(camera_delta[:3, 3]) / self.dt)
        gyro_gap = (rotation_difference_deg(camera_delta, self.gyro)
                    if self.gyro is not None else None)
        self.diag.update(fitness=float(forward.fitness), rmse_m=float(forward.inlier_rmse),
                         inliers=len(forward.correspondence_set), reverse_fitness=float(reverse.fitness),
                         reverse_rmse_m=float(reverse.inlier_rmse), gyro_gap_deg=gyro_gap,
                         speed_mps=speed, translation_m=float(np.linalg.norm(camera_delta[:3, 3])))
        numbers = [forward.fitness, forward.inlier_rmse, reverse.fitness, reverse.inlier_rmse, speed]
        if (not np.isfinite(numbers).all()
                or min(forward.fitness, reverse.fitness) < self.cfg.get('lidar_bootstrap_min_fitness', .6)
                or max(forward.inlier_rmse, reverse.inlier_rmse) > self.cfg.get('lidar_bootstrap_max_rmse', .6)
                or len(forward.correspondence_set) < self.cfg.get('lidar_bootstrap_min_inliers', 300)):
            self.reject('registration_quality')
            return None
        if speed > self.cfg.get('lidar_bootstrap_max_speed', 60.):
            self.reject('speed_limit')
            return None
        if gyro_gap is not None and gyro_gap > self.cfg.get('lidar_bootstrap_max_gyro_gap_deg', 1.5):
            self.reject('gyro_rotation_disagreement')
            return None
        # Point-to-point fitness alone can be high on a sliding road plane.
        # This 3x3 normal information tests translation, with no mixed units.
        points = np.asarray(s.points)
        points = points[np.linspace(0, len(points) - 1, min(1024, len(points)), dtype=np.int64)]
        query = points @ transform[:3, :3].T + transform[:3, 3]
        _, normals, _ = LocalPlaneSearch(np.asarray(t.points)).query(
            query, knn=5, max_distance=fine_distance, plane_radius=2.5,
            max_eigen_ratio=.15, min_second_eigen_ratio=.05,
            max_plane_error=.2, max_residual=.35)
        values = np.linalg.eigvalsh(normals.T @ normals) if len(normals) else np.zeros(3)
        ratio = float(values[0] / max(values[-1], 1e-12))
        self.diag.update(plane_count=len(normals), translation_eigen_ratio=ratio)
        if len(normals) < 50 or ratio < self.cfg.get('lidar_bootstrap_min_translation_eigen_ratio', .001):
            self.reject('weak_translation_geometry')
            return None
        self.diag.update(accepted=True, reason='accepted')
        self.registered_camera_delta = camera_delta.copy()
        return transform.copy()

    def commit(self, camera_delta):
        """Called only after the measured pose was usable by the frontend."""
        if not self.diag.get('accepted'):
            self.history.clear()
            if self.diag.get('reason') == 'not_registered':
                self.diag['reason'] = 'registration_unavailable'
            return
        if (not valid_transform(camera_delta)
                or not np.allclose(camera_delta, self.registered_camera_delta, atol=2e-5)):
            self.reject('measurement_changed_after_registration')
            return
        self.history.append(dict(previous=self.previous, current=self.current,
                                 dt=self.dt, delta=np.asarray(camera_delta).copy()))
        self.history = self.history[-max(3, int(self.cfg.get('lidar_bootstrap_history_pairs', 5))):]
        self.diag['velocity_evidence'] = True
        self.diag['history_pairs'] = len(self.history)

    def velocity(self, current, min_pairs=None):
        """Median recent camera-center velocities, all expressed at current."""
        required = max(1, int(min_pairs if min_pairs is not None else
                              self.cfg.get('lidar_bootstrap_velocity_min_pairs', 3)))
        if not self.history or self.history[-1]['current'] != int(current):
            return None, None, 'no_current_measurement'
        if len(self.history) < required:
            return None, None, 'insufficient_history'
        velocities, to_current = [], np.eye(3)
        next_uid = int(current)
        for item in reversed(self.history):
            if item['current'] != next_uid:
                return None, None, 'noncontiguous_history'
            delta = item['delta']
            to_current = to_current @ delta[:3, :3].T
            velocities.append(to_current @ delta[:3, 3] / item['dt'])
            next_uid = item['previous']
        velocities = np.asarray(velocities)
        median = np.median(velocities, axis=0)
        scatter = np.sqrt(np.mean(np.sum((velocities - median)**2, axis=1)))
        if scatter > self.cfg.get('lidar_bootstrap_max_velocity_scatter', 3.):
            return None, None, 'inconsistent_velocity'
        if np.linalg.norm(median) > self.cfg.get('lidar_bootstrap_max_speed', 60.):
            return None, None, 'speed_limit'
        return median, float(scatter), 'accepted'


def seed_lio_velocity(state, bootstrap, camera_uid, config):
    """One-time handoff; preserves gravity/bias gates and conservative P_vv."""
    velocity, scatter, reason = bootstrap.velocity(camera_uid)
    diag = dict(frame=int(camera_uid), initialized=velocity is not None,
                reason=reason, history_pairs=len(bootstrap.history))
    if velocity is None:
        return diag
    world = state['R_w_c'] @ velocity
    std = max(float(config.get('lio_eskf_init_vel_std', 2.)), scatter,
              float(config.get('lidar_bootstrap_velocity_std_floor', 2.)))
    state['velocity_world'] = world
    state['P'][3:6, 3:6] = np.eye(3) * std**2
    diag.update(velocity_world_mps=world.tolist(), speed_mps=float(np.linalg.norm(world)),
                scatter_mps=scatter, velocity_std_mps=std)
    return diag
