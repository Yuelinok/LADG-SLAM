import copy

import numpy as np
import torch

from main.runtime.stage_timing import stage, timed_stage
from utils.logging_utils import Log


class InertialMixin:
    """IMU propagation, motion-based initialization and pose updates in the camera frame."""

    @staticmethod
    def _clone_lio_state_dict(state):
        if state is None:
            return None
        cloned = {}
        for key, value in state.items():
            if isinstance(value, np.ndarray):
                cloned[key] = value.copy()
            else:
                cloned[key] = copy.deepcopy(value)
        return cloned

    @staticmethod
    def _skew_np(vec):
        x, y, z = np.asarray(vec, dtype=np.float64).reshape(3)
        return np.array(
            [[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]], dtype=np.float64
        )

    @staticmethod
    def _so3_exp_np(omega):
        omega = np.asarray(omega, dtype=np.float64).reshape(3)
        theta = float(np.linalg.norm(omega))
        wx = InertialMixin._skew_np(omega)
        if theta < 1e-8:
            return np.eye(3, dtype=np.float64) + wx
        wx2 = wx @ wx
        return (
            np.eye(3, dtype=np.float64)
            + (np.sin(theta) / theta) * wx
            + ((1.0 - np.cos(theta)) / (theta * theta)) * wx2
        )

    @staticmethod
    def _so3_log_np(rotation):
        rotation = np.asarray(rotation, dtype=np.float64).reshape(3, 3)
        cos_theta = (np.trace(rotation) - 1.0) * 0.5
        cos_theta = float(np.clip(cos_theta, -1.0, 1.0))
        theta = float(np.arccos(cos_theta))
        if theta < 1e-8:
            return np.array(
                [
                    0.5 * (rotation[2, 1] - rotation[1, 2]),
                    0.5 * (rotation[0, 2] - rotation[2, 0]),
                    0.5 * (rotation[1, 0] - rotation[0, 1]),
                ],
                dtype=np.float64,
            )
        return (
            theta
            / (2.0 * np.sin(theta))
            * np.array(
                [
                    rotation[2, 1] - rotation[1, 2],
                    rotation[0, 2] - rotation[2, 0],
                    rotation[1, 0] - rotation[0, 1],
                ],
                dtype=np.float64,
            )
        )

    @staticmethod
    def _so3_right_jacobian_np(rotation_vector):
        """Right Jacobian for covariance reset after a right SO(3) injection."""
        rotation_vector = np.asarray(rotation_vector, dtype=np.float64).reshape(3)
        theta = float(np.linalg.norm(rotation_vector))
        skew = InertialMixin._skew_np(rotation_vector)
        if theta < 1e-6:
            return np.eye(3, dtype=np.float64) - 0.5 * skew + (skew @ skew) / 6.0
        theta_sq = theta * theta
        return (
            np.eye(3, dtype=np.float64)
            - ((1.0 - np.cos(theta)) / theta_sq) * skew
            + ((theta - np.sin(theta)) / (theta_sq * theta)) * (skew @ skew)
        )

    def _frame_dt(self, prev_uid, cur_uid):
        fallback_dt = float(self.config["Training"].get("raw_imu_fallback_dt", 0.1))
        timestamp_sources = []
        if hasattr(self.dataset, "oxts_timestamps") and self.dataset.oxts_timestamps is not None:
            timestamp_sources.append(self.dataset.oxts_timestamps)
        if hasattr(self.dataset, "image_timestamps") and self.dataset.image_timestamps is not None:
            timestamp_sources.append(self.dataset.image_timestamps)

        for timestamps in timestamp_sources:
            if 0 <= int(prev_uid) < len(timestamps) and 0 <= int(cur_uid) < len(timestamps):
                dt = float(timestamps[int(cur_uid)] - timestamps[int(prev_uid)])
                if 0.0 < dt <= 1.0:
                    return dt
        return fallback_dt

    def _lio_reset_state(self, camera):
        self._lio_motion_initial_state_logged = False
        self._lio_motion_start_state = None
        self._lio_motion_diagnostics_pending = None
        training_cfg = self.config["Training"]
        c2w = self._camera_to_T_w_c_np(camera)
        pos_std = float(training_cfg.get("lio_eskf_init_pos_std", 0.5))
        vel_std = float(training_cfg.get("lio_eskf_init_vel_std", 2.0))
        rot_std_deg = float(training_cfg.get("lio_eskf_init_rot_std_deg", 5.0))
        bg_std = float(training_cfg.get("lio_eskf_init_bg_std", 0.05))
        ba_std = float(training_cfg.get("lio_eskf_init_ba_std", 0.5))
        rot_std = np.deg2rad(rot_std_deg)
        P = np.zeros((18, 18), dtype=np.float64)
        P[0:3, 0:3] = np.eye(3, dtype=np.float64) * (rot_std**2)
        P[3:6, 3:6] = np.eye(3, dtype=np.float64) * (vel_std**2)
        P[6:9, 6:9] = np.eye(3, dtype=np.float64) * (pos_std**2)
        P[9:12, 9:12] = np.eye(3, dtype=np.float64) * (bg_std**2)
        P[12:15, 12:15] = np.eye(3, dtype=np.float64) * (ba_std**2)
        P[15:18, 15:18] = np.eye(3) * 1e-9  # Gravity is unavailable until initialization.
        self.lio_state = {
            "R_w_c": c2w[:3, :3].astype(np.float64),
            "p_w_c": c2w[:3, 3].astype(np.float64),
            "velocity_world": np.zeros(3, dtype=np.float64),
            "bg": np.zeros(3, dtype=np.float64),
            "ba": np.zeros(3, dtype=np.float64),
            "gravity_world": np.array(
                [0.0, 0.0, -float(training_cfg.get("lio_eskf_gravity_norm", 9.81))],
                dtype=np.float64,
            ),
            # The state is expressed at the camera origin.  This is retained
            # to compensate the IMU-to-camera lever arm during acceleration
            # propagation once gravity and biases have been initialized.
            "last_omega_cam": np.zeros(3, dtype=np.float64),
            "last_gyro_cam": None,
            "P": P,
            "last_uid": int(camera.uid),
            "bias_initialized": False,
        }
        bootstrap = getattr(self, "_lidar_motion_bootstrap", None)
        if bootstrap is not None:
            # Consume measured startup motion once, at the exact handoff frame.
            # A later state reset must not resurrect stale startup velocity.
            from main.lio.lidar_bootstrap import seed_lio_velocity
            import json

            diagnostic = seed_lio_velocity(
                self.lio_state, bootstrap, int(camera.uid), training_cfg
            )
            self._lidar_motion_bootstrap = None
            if training_cfg.get("lidar_bootstrap_debug", True):
                Log("LidarBootstrapVelocity " + json.dumps(diagnostic), tag="Frontend")
        self._last_lio_dynamic_init_attempt_frame = -1
        self._last_lio_dynamic_init_reject_log_frame = -1
        self._last_lio_dynamic_init_reject_reason = ""
        self._lio_dynamic_init_history = []
        self._lio_update_pose_cache()
        if (not getattr(self, "_lio_dynamic_only_logged", False)
                and (training_cfg.get("lio_debug", True)
                     or training_cfg.get("use_lio_initialization_summary", False))):
            Log("LIO initialization mode=dynamic_only: static initialization disabled; "
                "waiting for qualified LiDAR poses and IMU excitation", tag="Frontend")
            self._lio_dynamic_only_logged = True

    def _lio_update_pose_cache(self):
        if self.lio_state is None:
            return
        T_w_c = np.eye(4, dtype=np.float64)
        T_w_c[:3, :3] = np.asarray(self.lio_state["R_w_c"], dtype=np.float64)
        T_w_c[:3, 3] = np.asarray(self.lio_state["p_w_c"], dtype=np.float64)
        self.lio_state["T_w_c"] = T_w_c

    def _update_lio_bg_convergence(self):
        state = self.lio_state
        if state is None or not state.get("bias_initialized", False):
            return False

        training_cfg = self.config["Training"]
        if not training_cfg.get("use_lio_bg_convergence_check", True):
            return False

        bg = np.asarray(state.get("bg", None), dtype=np.float64)
        if bg.shape != (3,):
            return False

        self.lio_bg_history.append(bg.copy())
        max_samples = int(training_cfg.get("lio_bg_convergence_max_samples", 50))
        if len(self.lio_bg_history) > max_samples:
            self.lio_bg_history = self.lio_bg_history[-max_samples:]

        window = int(training_cfg.get("lio_bg_convergence_window", 15))
        if len(self.lio_bg_history) < window:
            self.lio_bg_last_state = False
            return False

        bg_window = np.asarray(self.lio_bg_history[-window:], dtype=np.float64)
        bg_std = np.std(bg_window, axis=0)
        bg_std_norm = float(np.linalg.norm(bg_std))
        bg_mean = np.mean(bg_window, axis=0)
        bg_mean_norm = float(np.linalg.norm(bg_mean))
        bg_delta_norm = float(np.linalg.norm(bg_window[-1] - bg_window[0]))

        max_std = float(training_cfg.get("lio_bg_convergence_max_std", 0.002))
        max_delta = float(training_cfg.get("lio_bg_convergence_max_delta", 0.005))
        max_cov_std = float(training_cfg.get("lio_bg_convergence_max_cov_std", 0.02))

        cov_std_norm = float("inf")
        P = state.get("P", None)
        if P is not None:
            P = np.asarray(P, dtype=np.float64)
            if P.shape[0] >= 12 and P.shape[1] >= 12:
                bg_cov_diag = np.clip(np.diag(P[9:12, 9:12]), 0.0, None)
                cov_std_norm = float(np.linalg.norm(np.sqrt(bg_cov_diag)))

        converged = (
            bg_std_norm <= max_std
            and bg_delta_norm <= max_delta
            and cov_std_norm <= max_cov_std
        )

        if (
            converged
            and training_cfg.get("lio_debug", True)
            and not self.lio_bg_converged_logged
        ):
            Log(
                "LIO ESKF gyro bias converged: "
                f"|bg|={bg_mean_norm:.6f}, "
                f"std_norm={bg_std_norm:.6f}, "
                f"delta_norm={bg_delta_norm:.6f}, "
                f"cov_std_norm={cov_std_norm:.6f}, "
                f"window={window}",
                tag="Frontend",
            )
            self.lio_bg_converged_logged = True
        if (
            converged
            and training_cfg.get("lio_debug", True)
            and training_cfg.get("lio_obs_rotation_consistency_use_convergence", False)
            and not self.lio_rot_consistency_switched_logged
        ):
            base_threshold = float(
                training_cfg.get("lio_obs_rotation_consistency_deg", 3.0)
            )
            switched_threshold = float(
                training_cfg.get(
                    "lio_obs_rotation_consistency_deg_after_cov",
                    base_threshold,
                )
            )
            Log(
                "LIO rotation consistency threshold switched after bg convergence: "
                f"{base_threshold:.3f}deg -> {switched_threshold:.3f}deg",
                tag="Frontend",
            )
            self.lio_rot_consistency_switched_logged = True
        self.lio_bg_last_state = converged
        return converged

    def _lio_rotation_consistency_threshold_deg(self):
        training_cfg = self.config["Training"]
        base_threshold = float(
            training_cfg.get("lio_obs_rotation_consistency_deg", 3.0)
        )
        if not training_cfg.get("lio_obs_rotation_consistency_use_convergence", False):
            return base_threshold
        if not self.lio_bg_last_state:
            return base_threshold
        return float(
            training_cfg.get(
                "lio_obs_rotation_consistency_deg_after_cov",
                base_threshold,
            )
        )

    def _lio_log_dynamic_init_reject(self, frame_idx, reason):
        """Log one dynamic-init rejection per reason within a frame interval."""
        training_cfg = self.config["Training"]
        if not (training_cfg.get("lio_debug", True)
                or training_cfg.get("use_lio_initialization_summary", False)):
            return
        frame_idx = int(frame_idx)
        interval = max(
            1,
            int(
                training_cfg.get(
                    "lio_dynamic_init_reject_log_interval_frames", 20
                )
            ),
        )
        reason_key = str(reason).split(" ", 1)[0]
        same_reason = reason_key == self._last_lio_dynamic_init_reject_reason
        if (
            same_reason
            and self._last_lio_dynamic_init_reject_log_frame >= 0
            and frame_idx - self._last_lio_dynamic_init_reject_log_frame < interval
        ):
            return
        Log(
            f"LIO dynamic init rejected: frame={frame_idx}, reason={reason}",
            tag="Frontend",
        )
        self._last_lio_dynamic_init_reject_log_frame = frame_idx
        self._last_lio_dynamic_init_reject_reason = reason_key

    def _lio_record_dynamic_init_pose(self, viewpoint, pose_T_w_c):
        """Keep only high-confidence metric LiDAR poses for dynamic IMU init."""
        if (
            self.lio_state is None
            or self.lio_state.get("bias_initialized", False)
            or pose_T_w_c is None
        ):
            return False

        training_cfg = self.config["Training"]
        min_fitness = float(training_cfg.get("lio_dynamic_init_min_fitness", 0.7))
        min_inliers = int(training_cfg.get("lio_dynamic_init_min_inliers", 500))
        max_rmse = float(training_cfg.get("lio_dynamic_init_max_rmse", 0.5))
        if (
            self._last_lio_icp_fitness < min_fitness
            or self._last_lio_icp_inliers < min_inliers
            or not np.isfinite(self._last_lio_icp_rmse)
            or self._last_lio_icp_rmse > max_rmse
        ):
            self._lio_log_dynamic_init_reject(
                int(viewpoint.uid),
                "low_lidar_quality "
                f"fitness={self._last_lio_icp_fitness:.4f}/{min_fitness:.4f}, "
                f"inliers={self._last_lio_icp_inliers}/{min_inliers}, "
                f"rmse={self._last_lio_icp_rmse:.4f}/{max_rmse:.4f}",
            )
            return False

        pose_T_w_c = np.asarray(pose_T_w_c, dtype=np.float64)
        if pose_T_w_c.shape != (4, 4) or not np.all(np.isfinite(pose_T_w_c)):
            self._lio_log_dynamic_init_reject(
                int(viewpoint.uid),
                f"invalid_lidar_pose shape={pose_T_w_c.shape}",
            )
            return False
        uid = int(viewpoint.uid)
        item = {"uid": uid, "T_w_c": pose_T_w_c.copy()}
        if training_cfg.get("use_lio_bias_trust", False):
            geometry = self.lio_state.get("gyro_bias_geometry", {})
            if geometry.get("frame") == uid:
                item["bg_geometry"] = np.array(geometry["matrix"], copy=True)
        if self._lio_dynamic_init_history and self._lio_dynamic_init_history[-1]["uid"] == uid:
            self._lio_dynamic_init_history[-1] = item
        else:
            self._lio_dynamic_init_history.append(item)

        max_poses = max(int(training_cfg.get("lio_dynamic_init_max_poses", 30)), 2)
        if len(self._lio_dynamic_init_history) > max_poses:
            self._lio_dynamic_init_history = self._lio_dynamic_init_history[-max_poses:]
        return True

    def _lio_try_dynamic_initialize(self, viewpoint):
        """Initialize v, g, and biases from metric LiDAR poses plus IMU data.

        This is intentionally a bounded, LiDAR-aided counterpart to OpenVINS'
        dynamic initializer: LiDAR supplies metric pose clones, while a window
        of IMU samples supplies the inertial constraints.  It is used only
        while biases are uninitialized, on well-conditioned motion windows.
        """
        if self.lio_state is None or self.lio_state.get("bias_initialized", False):
            return False

        from main.lio.lio_inertial import (camera_imu_lever_arm, solve_gravity_velocity_bias,
                                       endpoint_covariance, inject_gravity)

        training_cfg = self.config["Training"]
        current_uid = int(viewpoint.uid)
        retry_interval = max(
            1, int(training_cfg.get("lio_dynamic_init_retry_interval_frames", 5))
        )
        if (
            self._last_lio_dynamic_init_attempt_frame >= 0
            and current_uid - self._last_lio_dynamic_init_attempt_frame < retry_interval
        ):
            return False
        self._last_lio_dynamic_init_attempt_frame = current_uid

        def reject(reason):
            self._lio_log_dynamic_init_reject(current_uid, reason)
            return False

        poses = list(self._lio_dynamic_init_history)
        min_poses = max(int(training_cfg.get("lio_dynamic_init_min_poses", 12)), 3)
        if len(poses) < min_poses:
            return reject(f"insufficient_poses poses={len(poses)}/{min_poses}")

        total_translation = float(
            np.linalg.norm(poses[-1]["T_w_c"][:3, 3] - poses[0]["T_w_c"][:3, 3])
        )
        min_translation = float(
            training_cfg.get("lio_dynamic_init_min_translation", 1.0)
        )
        if total_translation < min_translation:
            return reject(
                "insufficient_translation "
                f"translation={total_translation:.3f}m/{min_translation:.3f}m"
            )

        lever = camera_imu_lever_arm(self.dataset, training_cfg)
        first_T = np.asarray(poses[0]["T_w_c"], dtype=np.float64)
        first_imu_position = first_T[:3, 3] + first_T[:3, :3] @ lever

        # x = [v_IMU_at_first_pose, gravity_world, accel_bias_cam].  Propagate the
        # linear coefficient and constant terms through every IMU sample, and
        # constrain the resulting positions by the metric LiDAR pose clones.
        coeff_p = np.zeros((3, 9), dtype=np.float64)
        const_p = np.zeros(3, dtype=np.float64)
        coeff_v = np.zeros((3, 9), dtype=np.float64)
        coeff_v[:, 0:3] = np.eye(3, dtype=np.float64)
        const_v = np.zeros(3, dtype=np.float64)
        rows = []
        rhs = []
        gyro_bias_candidates = []
        gyro_segment_rates, gyro_segment_durations = [], []
        total_rotation_deg = 0.0
        last_gyro_cam = None
        valid_segments = 0

        for pose_a, pose_b in zip(poses[:-1], poses[1:]):
            uid_a = int(pose_a["uid"])
            uid_b = int(pose_b["uid"])
            imu_samples = self._lio_get_imu_samples(uid_a, uid_b)
            if not imu_samples:
                return reject(f"missing_imu_segment frames={uid_a}:{uid_b}")
            T_a = np.asarray(pose_a["T_w_c"], dtype=np.float64)
            T_b = np.asarray(pose_b["T_w_c"], dtype=np.float64)
            R_a = T_a[:3, :3]
            rotvec_a_b = self._so3_log_np(R_a.T @ T_b[:3, :3])
            segment_dt = float(sum(float(sample["dt"]) for sample in imu_samples))
            if segment_dt <= 1e-6:
                return reject("invalid_imu_segment_duration")
            total_rotation_deg += float(np.rad2deg(np.linalg.norm(rotvec_a_b)))
            gyro_mean = sum(
                np.asarray(sample["gyro_cam"], dtype=np.float64) * float(sample["dt"])
                for sample in imu_samples
            ) / segment_dt
            gyro_bias_candidates.append(gyro_mean - rotvec_a_b / segment_dt)
            gyro_segment_rates.append(gyro_mean)
            gyro_segment_durations.append(segment_dt)

            elapsed = 0.0
            for sample in imu_samples:
                dt = float(sample["dt"])
                fraction = (elapsed + 0.5 * dt) / segment_dt
                R_mid = R_a @ self._so3_exp_np(rotvec_a_b * fraction)
                accel_world_without_bias = R_mid @ np.asarray(
                    sample["accel_cam"], dtype=np.float64
                )
                accel_coeff = np.zeros((3, 9), dtype=np.float64)
                accel_coeff[:, 3:6] = np.eye(3, dtype=np.float64)
                accel_coeff[:, 6:9] = -R_mid
                coeff_p = coeff_p + coeff_v * dt + 0.5 * accel_coeff * (dt**2)
                const_p = const_p + const_v * dt + 0.5 * accel_world_without_bias * (dt**2)
                coeff_v = coeff_v + accel_coeff * dt
                const_v = const_v + accel_world_without_bias * dt
                elapsed += dt
                last_gyro_cam = np.asarray(sample["gyro_cam"], dtype=np.float64)

            rows.append(coeff_p.copy())
            # coeff_p/const_p describe displacement from the first pose.
            rhs.append(T_b[:3, 3] + T_b[:3, :3] @ lever - first_imu_position - const_p)
            valid_segments += 1

        min_rotation_deg = float(training_cfg.get("lio_dynamic_init_min_rotation_deg", 2.0))
        if (
            valid_segments < min_poses - 1
            or len(rows) < 3
            or total_rotation_deg < min_rotation_deg
            or not gyro_bias_candidates
        ):
            return reject(
                "insufficient_imu_excitation "
                f"segments={valid_segments}/{min_poses - 1}, rows={len(rows)}, "
                f"rotation={total_rotation_deg:.3f}deg/{min_rotation_deg:.3f}deg, "
                f"gyro_segments={len(gyro_bias_candidates)}"
            )

        A = np.vstack(rows)
        b = np.concatenate(rhs, axis=0)
        gravity_norm = float(training_cfg.get("lio_eskf_gravity_norm", 9.81))
        pos_noise = float(training_cfg.get("lio_dynamic_init_position_noise", 0.1))
        try:
            x_final, covariance_x, condition = solve_gravity_velocity_bias(
                A, b, gravity_norm, pos_noise,
                float(training_cfg.get("lio_dynamic_init_max_accel_bias", 3.0)))
        except (ValueError, np.linalg.LinAlgError) as error:
            return reject(f"constrained_initialization_failed {error}")
        max_condition = float(training_cfg.get("lio_dynamic_init_max_condition", 1e5))
        if not np.isfinite(condition) or condition > max_condition:
            return reject(f"ill_conditioned_constrained_system condition={condition:.3e}/{max_condition:.3e}")
        velocity_first, gravity_world, accel_bias = np.split(x_final, 3)
        x_final = np.concatenate([velocity_first, gravity_world, accel_bias], axis=0)
        residual = A @ x_final - b
        position_rmse = float(
            np.sqrt(np.mean(np.sum(residual.reshape(-1, 3) ** 2, axis=1)))
        )
        max_position_rmse = float(
            training_cfg.get("lio_dynamic_init_max_position_rmse", 0.25)
        )
        max_accel_bias = float(
            training_cfg.get("lio_dynamic_init_max_accel_bias", 3.0)
        )
        gyro_bias = np.median(np.asarray(gyro_bias_candidates), axis=0)
        bias_init_record = None
        trusted_bg_covariance = None
        from main.lio.lio_bias_trust import enabled as bias_trust_enabled, initialize_bias
        if bias_trust_enabled(training_cfg):
            gyro_candidates = np.asarray(gyro_bias_candidates, dtype=np.float64)
            bg_std = np.maximum(gyro_candidates.std(axis=0) / np.sqrt(len(gyro_candidates)),
                float(training_cfg.get("lio_dynamic_init_bg_std_floor", 0.01)))
            gyro_bias, trusted_bg_covariance, bias_init_record = initialize_bias(
                self, current_uid, gyro_bias_candidates, gyro_segment_rates,
                gyro_segment_durations, poses, np.diag(bg_std**2))
        max_gyro_bias = float(
            training_cfg.get("lio_dynamic_init_max_gyro_bias", 0.2)
        )
        if (
            not np.isfinite(position_rmse)
            or position_rmse > max_position_rmse
            or float(np.linalg.norm(accel_bias)) > max_accel_bias
            or float(np.linalg.norm(gyro_bias)) > max_gyro_bias
        ):
            return reject(
                "solution_validation_failed "
                f"pos_rmse={position_rmse:.3f}m/{max_position_rmse:.3f}m, "
                f"bg={np.linalg.norm(gyro_bias):.4f}/{max_gyro_bias:.4f}rad_s, "
                f"ba={np.linalg.norm(accel_bias):.4f}/{max_accel_bias:.4f}m_s2"
            )

        # Recover velocity at the last pose from the same discrete model.
        last_pose = np.array(poses[-1]["T_w_c"], dtype=np.float64, copy=True)
        last_omega = last_gyro_cam - gyro_bias
        velocity_last = (coeff_v @ x_final + const_v
                         - last_pose[:3, :3] @ np.cross(last_omega, lever))
        pose_pos_std = float(training_cfg.get("lio_dynamic_init_pose_pos_std", 0.15))
        pose_rot_std = np.deg2rad(
            float(training_cfg.get("lio_dynamic_init_pose_rot_std_deg", 1.5))
        )
        vel_std_floor = float(training_cfg.get("lio_dynamic_init_vel_std_floor", 0.2))
        ba_std_floor = float(training_cfg.get("lio_dynamic_init_ba_std_floor", 0.1))
        gyro_candidates = np.asarray(gyro_bias_candidates, dtype=np.float64)
        bg_std_floor = float(training_cfg.get("lio_dynamic_init_bg_std_floor", 0.01))
        bg_std = np.maximum(
            gyro_candidates.std(axis=0) / np.sqrt(max(gyro_candidates.shape[0], 1)),
            bg_std_floor,
        )
        bg_covariance = np.diag(bg_std**2)
        attitude_bg_covariance = None
        if trusted_bg_covariance is not None:
            bg_covariance = trusted_bg_covariance.copy()
            from main.lio.lio_bias_trust import initialization_joint_covariance
            attitude_bg_covariance = initialization_joint_covariance(
                self.lio_state, bias_init_record['applied_gain'], trusted_bg_covariance,
                last_pose[:3, :3], pose_rot_std)
            # endpoint_covariance applies a common inflation. The gyro prior
            # was already propagated; do not multiply that marginal again.
            bg_covariance /= max(float(training_cfg.get("lio_dynamic_init_cov_inflation", 2.0)), 1.)
        P = endpoint_covariance(
            covariance_x, coeff_v, last_pose[:3, :3], last_omega, lever,
            pose_rot_std, pose_pos_std, bg_covariance, vel_std_floor,
            ba_std_floor, float(training_cfg.get("lio_dynamic_init_cov_inflation", 2.0)),
            attitude_bg_cov=attitude_bg_covariance)
        ba_std_max = float(np.sqrt(np.linalg.eigvalsh(P[12:15, 12:15])[-1]))
        gravity_std_deg = float(np.rad2deg(
            np.sqrt(max(np.linalg.eigvalsh(P[15:18, 15:18])[-1], 0.0)) / gravity_norm))
        max_ba_std = float(training_cfg.get("lio_dynamic_init_max_ba_std", 0.5))
        max_g_std = float(training_cfg.get("lio_dynamic_init_max_gravity_std_deg", 5.0))
        if ba_std_max > max_ba_std or gravity_std_deg > max_g_std:
            return reject("uncertain_gravity_bias "
                          f"ba_std={ba_std_max:.3f}/{max_ba_std:.3f}m_s2, "
                          f"gravity_std={gravity_std_deg:.3f}/{max_g_std:.3f}deg")

        state = self.lio_state
        native_diagnostic_start = None
        if training_cfg.get('use_lio_native_motion_diagnostics', False):
            from main.lio.lio_native_diagnostics import selected, snapshot_state
            if selected(self, int(viewpoint.uid)):
                native_diagnostic_start = snapshot_state(state)
        state["R_w_c"] = last_pose[:3, :3].copy()
        state["p_w_c"] = last_pose[:3, 3].copy()
        state["velocity_world"] = velocity_last
        state["gravity_world"] = gravity_world
        state["bg"] = gyro_bias
        state["ba"] = accel_bias
        state["last_omega_cam"] = (
            last_gyro_cam - gyro_bias
            if last_gyro_cam is not None
            else np.zeros(3, dtype=np.float64)
        )
        state["last_gyro_cam"] = last_gyro_cam.copy()
        state["P"] = inject_gravity(state, P, np.zeros(3), gravity_norm)
        state["last_uid"] = int(poses[-1]["uid"])
        state["bias_initialized"] = True
        if bias_init_record is not None:
            from main.lio.lio_bias_trust import log_record
            log_record(self, bias_init_record, force=True)
        self.lio_bg_history = []
        self._lio_update_pose_cache()
        if native_diagnostic_start is not None:
            from main.lio.lio_native_diagnostics import capture
            capture(self, current_uid, 'dynamic_initialization', state,
                start=native_diagnostic_start,
                metadata=dict(first_frame=int(poses[0]['uid']),
                    final_frame=int(poses[-1]['uid']), poses=len(poses),
                    lever_arm_camera=lever))
        if training_cfg.get("use_lio_motion_diagnostics", False):
            from main.lio.lio_motion_diagnostics import init_state_logger
            try:
                init_state_logger(self, current_uid)
            except Exception as error:
                Log(f"LIOMotionDiagError frame={current_uid} stage=dynamic_init error={error}", tag="Frontend")
        if int(viewpoint.uid) == int(poses[-1]["uid"]):
            w2c = np.linalg.inv(state["T_w_c"]).astype(np.float32)
            w2c_torch = torch.from_numpy(w2c).to(device=self.device, dtype=torch.float32)
            viewpoint.update_RT(w2c_torch[:3, :3], w2c_torch[:3, 3])
            viewpoint.lidar_icp_prior_w2c = w2c_torch.detach().clone()
        if (training_cfg.get("lio_debug", True)
                or training_cfg.get("use_lio_initialization_summary", False)):
            Log(
                "LIO dynamic init accepted: "
                f"frames={len(poses)}, "
                f"translation={total_translation:.3f}m, rotation={total_rotation_deg:.2f}deg, "
                f"condition={condition:.2e}, pos_rmse={position_rmse:.3f}m, "
                f"|bg|={np.linalg.norm(gyro_bias):.4f}, |ba|={np.linalg.norm(accel_bias):.4f}, "
                f"ba_std_max={ba_std_max:.3f}, gravity_std_deg={gravity_std_deg:.3f}, "
                f"lever_arm_m={np.linalg.norm(lever):.3f}",
                tag="Frontend",
            )
        return True

    def _lio_get_imu_samples(self, prev_uid, cur_uid):
        packets = getattr(self.dataset, "oxts_packets", None)
        timestamps = getattr(self.dataset, "oxts_timestamps", None)
        vector_fn = getattr(self.dataset, "_oxts_vector", None)
        cam_from_imu = getattr(self.dataset, "oxts_cam_from_imu", None)
        if packets is None or vector_fn is None or cam_from_imu is None:
            return []
        if cur_uid <= prev_uid or prev_uid < 0 or cur_uid >= len(packets):
            return []

        training_cfg = self.config["Training"]
        gyro_fields = training_cfg.get("raw_imu_gyro_fields", "gyro_flu")
        accel_fields = training_cfg.get("raw_imu_accel_fields", "accel_flu")
        fallback_dt = float(training_cfg.get("raw_imu_fallback_dt", 0.1))
        gyro_scale = float(training_cfg.get("raw_imu_initial_gyro_scale", 1.0))
        R_c_i = np.asarray(cam_from_imu[:3, :3], dtype=np.float64)
        samples = []
        for idx in range(int(prev_uid), int(cur_uid)):
            if idx + 1 >= len(packets):
                break
            if timestamps is not None and idx + 1 < len(timestamps):
                dt = float(timestamps[idx + 1] - timestamps[idx])
            else:
                dt = fallback_dt
            if dt <= 0.0 or dt > 1.0:
                dt = fallback_dt
            packet_a = packets[idx]
            packet_b = packets[idx + 1]
            gyro_imu = 0.5 * (
                vector_fn(packet_a, gyro_fields) + vector_fn(packet_b, gyro_fields)
            )
            accel_imu = 0.5 * (
                vector_fn(packet_a, accel_fields) + vector_fn(packet_b, accel_fields)
            )
            samples.append(
                {
                    "dt": float(dt),
                    "gyro_cam": (R_c_i @ gyro_imu) * float(gyro_scale),
                    "accel_cam": R_c_i @ accel_imu,
                }
            )
        return samples

    @timed_stage("tracking_imu")
    def _lio_propagate(self, prev, viewpoint):
        from main.lio.lio_inertial import (camera_imu_lever_arm, accel_translation_enabled,
                                       propagate_sample, constant_velocity_process_noise)

        if self.lio_state is None or int(prev.uid) != int(self.lio_state.get("last_uid", -1)):
            self._lio_reset_state(prev)
        state = self.lio_state
        R_w_c = np.asarray(state["R_w_c"], dtype=np.float64).copy()
        p_w_c = np.asarray(state["p_w_c"], dtype=np.float64).copy()
        v_w = np.asarray(state["velocity_world"], dtype=np.float64).copy()
        bg = np.asarray(state["bg"], dtype=np.float64).copy()
        ba = np.asarray(state["ba"], dtype=np.float64).copy()
        g_w = np.asarray(state["gravity_world"], dtype=np.float64).copy()
        previous_gyro_cam = state.get("last_gyro_cam")
        P = np.asarray(state["P"], dtype=np.float64).copy()
        imu_samples = self._lio_get_imu_samples(int(prev.uid), int(viewpoint.uid))
        training_cfg = self.config["Training"]
        native_diagnostic_start = None
        if training_cfg.get('use_lio_native_motion_diagnostics', False):
            from main.lio.lio_native_diagnostics import selected, snapshot_state
            if selected(self, int(viewpoint.uid)):
                native_diagnostic_start = snapshot_state(state)
        # Capture the pre-registration relative attitude, not the absolute
        # attitude uncertainty shared with the previous Gaussian camera.
        tracking_gyro_start = None
        rotation_budget_start = (R_w_c.copy() if training_cfg.get(
            "use_lio_direct_rotation_budget", False) else None)
        if training_cfg.get("use_tracking_gyro_constraint", False):
            tracking_gyro_start = (R_w_c.copy(), P[9:12, 9:12].copy())
        sigma_g = float(training_cfg.get("lio_eskf_gyro_noise", 0.01))
        sigma_a = float(training_cfg.get("lio_eskf_accel_noise", 0.2))
        sigma_bg = float(training_cfg.get("lio_eskf_gyro_bias_noise", 0.0005))
        sigma_ba = float(training_cfg.get("lio_eskf_accel_bias_noise", 0.01))
        requested_accel_translation = bool(
            training_cfg.get("raw_imu_use_accel_translation", False)
        )
        use_accel_translation = accel_translation_enabled(state, training_cfg)
        propagation_diagnostic = None
        if training_cfg.get("use_lio_motion_diagnostics", False):
            from main.lio.lio_propagation_diagnostics import PropagationDiagnostic
            try:
                propagation_diagnostic = PropagationDiagnostic.create(self, prev, viewpoint, state)
            except Exception as error:
                Log(f"LIOMotionDiagError frame={int(viewpoint.uid)} stage=propagation_begin error={error}", tag="Frontend")
        if requested_accel_translation and not use_accel_translation:
            gate_reason = "waiting_for_static_gravity_bias_initialization"
            if gate_reason != self._last_lio_accel_gate_reason and training_cfg.get(
                "lio_debug", True
            ):
                Log(
                    "LIO acceleration translation propagation is disabled: " + gate_reason,
                    tag="Frontend",
                )
            self._last_lio_accel_gate_reason = gate_reason
        else:
            self._last_lio_accel_gate_reason = None

        lever_arm_c_i = camera_imu_lever_arm(self.dataset, training_cfg)
        state_size = P.shape[0]
        # Deskew starts from the SAME inertial velocity and previous raw gyro.
        state["propagation_start_velocity_world"] = v_w.copy()
        state["propagation_start_gyro_cam"] = (None if previous_gyro_cam is None
                                                else np.asarray(previous_gyro_cam).copy())
        state["propagation_start_uid"] = int(prev.uid)
        total_dt = 0.0
        if imu_samples:
            for sample in imu_samples:
                dt = float(sample["dt"])
                total_dt += dt
                gyro = np.asarray(sample["gyro_cam"], dtype=np.float64)
                accel = np.asarray(sample["accel_cam"], dtype=np.float64)
                if previous_gyro_cam is None:
                    previous_gyro_cam = gyro.copy()
                diagnostic_R_before = R_w_c if propagation_diagnostic is not None else None
                R_w_c, p_w_c, v_w, F, L = propagate_sample(
                    R_w_c, p_w_c, v_w, bg, ba, g_w, gyro, accel,
                    previous_gyro_cam, dt, lever_arm_c_i, use_accel_translation, state_size)
                if propagation_diagnostic is not None:
                    try:
                        propagation_diagnostic.sample(
                            diagnostic_R_before, R_w_c, gyro, previous_gyro_cam,
                            accel, bg, ba, g_w, lever_arm_c_i, dt, use_accel_translation)
                    except Exception as error:
                        propagation_diagnostic = None
                        Log(f"LIOMotionDiagError frame={int(viewpoint.uid)} stage=propagation_sample error={error}", tag="Frontend")
                previous_gyro_cam = gyro.copy()
                measurement_cov = np.diag([sigma_g**2] * 3 + [sigma_a**2] * 3)
                Q = L @ measurement_cov @ L.T
                if not use_accel_translation:
                    Q += constant_velocity_process_noise(
                        dt, float(training_cfg.get("lio_eskf_const_vel_accel_noise", 2.0)), state_size)
                    Q[6:9, 6:9] += np.eye(3) * (
                        float(training_cfg.get("lio_eskf_const_vel_noise", 0.2)) * dt)**2
                Q[9:12, 9:12] += np.eye(3) * sigma_bg**2 * dt
                Q[12:15, 12:15] += np.eye(3) * sigma_ba**2 * dt
                P = F @ P @ F.T + Q
        else:
            dt = self._frame_dt(prev.uid, viewpoint.uid)
            total_dt = dt
            p_w_c = p_w_c + v_w * dt
            F = np.eye(state_size, dtype=np.float64)
            F[6:9, 3:6] = np.eye(3, dtype=np.float64) * dt
            q_cv = float(training_cfg.get("lio_eskf_const_vel_noise", 0.2)) ** 2
            Q = constant_velocity_process_noise(
                dt, float(training_cfg.get("lio_eskf_const_vel_accel_noise", 2.0)), state_size)
            Q[6:9, 6:9] += np.eye(3, dtype=np.float64) * q_cv * (dt**2)
            P = F @ P @ F.T + Q

        state["R_w_c"] = R_w_c
        state["p_w_c"] = p_w_c
        state["velocity_world"] = v_w
        state["bg"] = bg
        state["ba"] = ba
        state["gravity_world"] = g_w
        state["last_gyro_cam"] = previous_gyro_cam
        state["last_omega_cam"] = (previous_gyro_cam - bg if previous_gyro_cam is not None
                                   else np.zeros(3))
        state["P"] = 0.5 * (P + P.T)
        state["last_propagation_dt"] = total_dt
        if native_diagnostic_start is not None:
            from main.lio.lio_native_diagnostics import capture
            capture(self, int(viewpoint.uid), 'propagation', state,
                start=native_diagnostic_start, dt=total_dt,
                metadata=dict(previous_frame=int(prev.uid), imu_samples=imu_samples,
                    lever_arm_camera=lever_arm_c_i,
                    use_accel_translation=bool(use_accel_translation)))
        if propagation_diagnostic is not None:
            try:
                propagation_diagnostic.finish(state, total_dt, use_accel_translation)
            except Exception as error:
                Log(f"LIOMotionDiagError frame={int(viewpoint.uid)} stage=propagation_finish error={error}", tag="Frontend")
        from main.lio.lio_nhc import capture_motion as capture_nhc_motion
        capture_nhc_motion(self, prev.uid, viewpoint.uid, imu_samples)
        from main.lio.lio_bias_trust import capture_motion
        capture_motion(self, prev.uid, viewpoint.uid, imu_samples)
        if tracking_gyro_start is not None:
            from tracking.tracking_pose_guard import capture_gyro_relative
            capture_gyro_relative(self, prev.uid, viewpoint.uid, *tracking_gyro_start, imu_samples)
        if (training_cfg.get("use_lio_direct_rotation_guard", False)
                or training_cfg.get("use_lio_feedback_diagnostics", False)):
            from main.lio.lio_gyro_rotation import capture_prediction
            capture_prediction(self, viewpoint.uid, imu_samples)
        if rotation_budget_start is not None:
            from main.lio.lio_rotation_budget import capture_prediction as capture_rotation_budget
            capture_rotation_budget(self, prev.uid, viewpoint.uid, rotation_budget_start, imu_samples)
        self._lio_update_pose_cache()
        return np.array(state["T_w_c"], dtype=np.float64, copy=True)

    @timed_stage("tracking_pose_fusion")
    def _lio_eskf_update(self, viewpoint, pred_T_w_c, obs_T_w_c, *, translation_observed=True):
        """Fuse real pose channels; prediction-filled p carries no measurement.

        The default preserves existing measured callers, including exact zero
        displacement/residual. Only explicit provenance may disable position;
        a generic fallback flag or a small residual cannot identify its source.
        """
        training_cfg = self.config["Training"]
        accepted = obs_T_w_c is not None
        translation_source = 'gaussian' if accepted else 'prediction'
        if not translation_observed:
            translation_source = 'prediction'
        prediction_translation = not translation_observed
        state = self.lio_state
        native_diagnostic_start = None
        if training_cfg.get('use_lio_native_motion_diagnostics', False):
            from main.lio.lio_native_diagnostics import selected, snapshot_state
            if selected(self, int(viewpoint.uid)):
                native_diagnostic_start = snapshot_state(state)
        state_size = state["P"].shape[0]
        pred_R = np.asarray(state["R_w_c"], dtype=np.float64)
        pred_p = np.asarray(state["p_w_c"], dtype=np.float64)
        pred_v = np.asarray(state["velocity_world"], dtype=np.float64)
        P = np.asarray(state["P"], dtype=np.float64)
        updated_R = pred_R.copy()
        updated_p = pred_p.copy()
        updated_v = pred_v.copy()
        from main.lio.lio_bias_trust import BiasTrust, icp_geometry
        bias_guard = BiasTrust.create(self, viewpoint.uid, 'pose_observation_eskf', P)
        rotation_budget = None
        if training_cfg.get("use_lio_direct_rotation_budget", False):
            from main.lio.lio_rotation_budget import RotationBudget
            rotation_budget = RotationBudget(self, viewpoint.uid, pred_R, True)

        if accepted:
            obs_T_w_c = np.asarray(obs_T_w_c, dtype=np.float64)
            obs_R = obs_T_w_c[:3, :3]
            obs_p = obs_T_w_c[:3, 3]
            rot_residual = self._so3_log_np(pred_R.T @ obs_R)
            trans_residual = obs_p - pred_p
            residual = np.concatenate([rot_residual, trans_residual], axis=0)

            H = np.zeros((6, state_size), dtype=np.float64)
            H[0:3, 0:3] = np.eye(3, dtype=np.float64)
            H[3:6, 6:9] = np.eye(3, dtype=np.float64)
            if prediction_translation:
                # A copied prediction is not a position sensor. A finite R
                # with zero residual would still invent information in P/v.
                H[3:] = 0.
                residual[3:] = 0.

            base_rot_std = np.deg2rad(
                float(training_cfg.get("lio_eskf_pose_rot_std_deg", 1.0))
            )
            base_trans_std = float(training_cfg.get("lio_eskf_pose_trans_std", 0.25))
            rmse_scale = float(training_cfg.get("lio_eskf_pose_rmse_scale", 1.0))
            fitness = max(float(self._last_lio_icp_fitness), 1e-3)
            trans_std = max(
                base_trans_std,
                float(self._last_lio_icp_rmse) * rmse_scale / np.sqrt(fitness),
            )
            rot_std = max(
                base_rot_std,
                np.deg2rad(
                    float(training_cfg.get("lio_eskf_pose_rot_rmse_deg", 0.5))
                ),
            )
            trans_std_from_rmse = trans_std
            low_fitness_scale = 1.0
            rot_gap_scale = 1.0
            low_fitness_threshold = float(
                training_cfg.get("lio_eskf_low_fitness_threshold", 0.6)
            )
            if fitness < low_fitness_threshold:
                low_fitness_scale = max(
                    1.0,
                    low_fitness_threshold / fitness,
                )
                low_fitness_scale = min(
                    low_fitness_scale,
                    float(training_cfg.get("lio_eskf_low_fitness_max_scale", 4.0)),
                )
                trans_std *= low_fitness_scale
                rot_std *= np.sqrt(low_fitness_scale)
            rot_gap_threshold_deg = self._lio_rotation_consistency_threshold_deg()
            rot_gap_deg = float(np.rad2deg(np.linalg.norm(rot_residual)))
            if rot_gap_deg > rot_gap_threshold_deg:
                rot_gap_scale = max(
                    1.0,
                    rot_gap_deg / max(rot_gap_threshold_deg, 1e-6),
                )
                rot_gap_scale = min(
                    rot_gap_scale,
                    float(training_cfg.get("lio_eskf_rot_gap_max_scale", 6.0)),
                )
                rot_std *= np.sqrt(rot_gap_scale)
                trans_std *= min(np.sqrt(rot_gap_scale), 2.0)
            if self._lio_translation_fallback_active:
                trans_std *= float(
                    training_cfg.get("lio_eskf_translation_fallback_scale", 2.5)
                )
            R_meas = np.zeros((6, 6), dtype=np.float64)
            R_meas[0:3, 0:3] = np.eye(3, dtype=np.float64) * (rot_std**2)
            R_meas[3:6, 3:6] = np.eye(3, dtype=np.float64) * (trans_std**2)

            S = H @ P @ H.T + R_meas
            K = P @ H.T @ np.linalg.inv(S)
            if bias_guard is not None:
                bias_guard.prepare(icp_geometry(self, viewpoint.uid, obs_T_w_c), rot_residual)
                K = bias_guard.filter_gain(K, residual)
            if rotation_budget is not None:
                K = rotation_budget.filter_gain(K, residual)
                if bias_guard is not None:
                    scale = np.asarray(rotation_budget.record['gain_scale'])
                    bias_guard.window_scale = scale
                    bias_guard.iterations[-1].update(rotation_budget_axis_scale=scale,
                        rotation_window_axis_scale=scale, applied_delta_bg=(K @ residual)[9:12])
            dx = K @ residual
            if rotation_budget is not None:
                from main.lio.lio_rotation_budget import record_stage
                if not rotation_budget.assess(dx):
                    record_stage(self, viewpoint.uid, 'pose_observation_eskf', rotation_budget,
                                 False, 'rotation_budget')
                    if bias_guard is not None:
                        bias_guard.finish(False, 'rotation_budget')
                    if training_cfg.get("use_lio_motion_diagnostics", False):
                        self._observe_lio_motion_diagnostic(
                            viewpoint, "pose_fusion_rejected", reason="rotation_budget")
                    return self._lio_eskf_update(viewpoint, pred_T_w_c, None)
            from main.lio.lio_inertial import inertial_update_rejection
            rejection = inertial_update_rejection(state, dx, training_cfg)
            if rejection is not None:
                if rotation_budget is not None:
                    record_stage(self, viewpoint.uid, 'pose_observation_eskf', rotation_budget, False, rejection)
                if bias_guard is not None:
                    bias_guard.finish(False, rejection)
                if (training_cfg.get("lio_debug", True)
                        or training_cfg.get("use_lio_motion_diagnostics", False)):
                    from utils.logging_utils import Log
                    Log(f"LIO ESKF rejected inertial update: frame={int(viewpoint.uid)}, reason={rejection}", tag="Frontend")
                if training_cfg.get("use_lio_motion_diagnostics", False):
                    self._observe_lio_motion_diagnostic(
                        viewpoint, "pose_fusion_rejected", reason=rejection)
                return self._lio_eskf_update(viewpoint, pred_T_w_c, None)
            if training_cfg.get("use_lio_fusion_diagnostics", False):
                from main.lio.lio_fusion_diagnostics import safe_log_pose_fusion as log_pose_fusion
                reference = getattr(self, "_lio_fusion_reference", {})
                reference_args = (dict(reference_pose=reference["pose"],
                                       reference_frame=reference["previous_frame"],
                                       dt=reference["dt"],
                                       observation_source=reference.get("source"))
                                  if reference.get("frame") == int(viewpoint.uid) else {})
                with stage(self, "tracking_fusion_diagnostics", synchronize=False):
                    log_pose_fusion(
                        self, int(viewpoint.uid), pred_T_w_c, obs_T_w_c,
                        residual, H, R_meas, S, K, dx,
                        noise=dict(base_trans_std_m=base_trans_std,
                                   trans_std_after_rmse_m=trans_std_from_rmse,
                                   base_rot_std_rad=base_rot_std,
                                   low_fitness_scale=low_fitness_scale,
                                   rot_gap_deg=rot_gap_deg,
                                   rot_gap_threshold_deg=rot_gap_threshold_deg,
                                   rot_gap_scale=rot_gap_scale,
                                   translation_fallback_scale=float(training_cfg.get(
                                       "lio_eskf_translation_fallback_scale", 2.5))
                                       if self._lio_translation_fallback_active else 1.0,
                                   final_trans_std_m=trans_std,
                                   final_rotation_std_rad=np.sqrt(np.diag(R_meas)[:3])),
                        **reference_args,
                    )
            I_KH = np.eye(state_size, dtype=np.float64) - K @ H
            P = I_KH @ P @ I_KH.T + K @ R_meas @ K.T

            # ESKF injection moves the nominal rotation to a new tangent
            # point.  Apply the right-Jacobian reset used by OpenVINS-style
            # error-state filters so P remains consistent with R Exp(dx).
            G_reset = np.eye(state_size, dtype=np.float64)
            G_reset[0:3, 0:3] = self._so3_right_jacobian_np(dx[0:3])
            P = G_reset @ P @ G_reset.T

            updated_R = pred_R @ self._so3_exp_np(dx[0:3])
            updated_v = pred_v + dx[3:6]
            updated_p = pred_p + dx[6:9]
            state["bg"] = np.asarray(state["bg"], dtype=np.float64) + dx[9:12]
            state["ba"] = np.asarray(state["ba"], dtype=np.float64) + dx[12:15]
        else:
            if training_cfg.get("use_lio_fusion_diagnostics", False):
                from main.lio.lio_fusion_diagnostics import safe_log_pose_fusion as log_pose_fusion
                reference = getattr(self, "_lio_fusion_reference", {})
                reference_args = (dict(reference_pose=reference["pose"],
                                       reference_frame=reference["previous_frame"],
                                       dt=reference["dt"], observation_source="prediction_only")
                                  if reference.get("frame") == int(viewpoint.uid) else {})
                with stage(self, "tracking_fusion_diagnostics", synchronize=False):
                    log_pose_fusion(self, int(viewpoint.uid), pred_T_w_c, None, **reference_args)
            P = np.asarray(P, dtype=np.float64)

        state["R_w_c"] = updated_R
        state["p_w_c"] = updated_p
        state["velocity_world"] = updated_v
        from main.lio.lio_inertial import inject_gravity
        state["P"] = inject_gravity(
            state, P, dx[15:18] if accepted and state_size >= 18 else np.zeros(3),
            float(training_cfg.get("lio_eskf_gravity_norm", 9.81)))
        if rotation_budget is not None and accepted:
            record_stage(self, viewpoint.uid, 'pose_observation_eskf', rotation_budget, True)
        if bias_guard is not None:
            parts = (np.column_stack((K[:, :3] @ residual[:3], K[:, 3:6] @ residual[3:6],
                                      np.zeros(state_size))) if accepted else None)
            bias_guard.finish(accepted, 'accepted' if accepted else 'no_observation', parts)
        self._lio_update_pose_cache()
        if accepted:
            self._update_lio_bg_convergence()
        updated_T_w_c = np.array(self.lio_state["T_w_c"], dtype=np.float64, copy=True)
        self.lio_state["last_uid"] = int(viewpoint.uid)
        w2c = np.linalg.inv(updated_T_w_c).astype(np.float32)
        if training_cfg.get("lio_tracking_keyframe_interval", 0):
            from main.lio.lio_keyframe_schedule import begin_native_camera_assignment, finish_native_camera_assignment
            native_seed_assignment = begin_native_camera_assignment(
                self, viewpoint, updated_T_w_c, w2c, observation_accepted=accepted)
        w2c_torch = torch.from_numpy(w2c).to(device=self.device, dtype=torch.float32)
        native_pose_assigned = viewpoint.update_RT(w2c_torch[:3, :3], w2c_torch[:3, 3])
        if training_cfg.get("lio_tracking_keyframe_interval", 0):
            finish_native_camera_assignment(self, viewpoint, native_seed_assignment, native_pose_assigned)
        viewpoint.lidar_icp_prior_w2c = w2c_torch.detach().clone()
        if native_diagnostic_start is not None:
            from main.lio.lio_native_diagnostics import capture
            capture(self, int(viewpoint.uid), 'pose_commit' if accepted else 'prediction', state,
                start=native_diagnostic_start, dt=state.get('last_propagation_dt'),
                H=H if accepted else None, R=R_meas if accepted else None,
                K=K if accepted else None, innovation=residual if accepted else None,
                metadata=dict(accepted=bool(accepted), translation_source=translation_source,
                    translation_fallback=bool(self._lio_translation_fallback_active),
                    observation_pose=obs_T_w_c,
                    actual_delta=dx if accepted else None))
        return accepted

    @timed_stage("tracking_state_sync")
    def _sync_lio_state_from_viewpoint(self, prev, viewpoint, tracking_init_w2c=None):
        if self.lio_state is None:
            self._lio_reset_state(viewpoint)
            return
        from main.lio.lio_rotation_budget import registration_active as budget_registration_active
        if tracking_init_w2c is None and budget_registration_active(self, viewpoint.uid):
            # Frame ICP already committed the bounded gain and Joseph
            # covariance. Do not overwrite it from a float32 camera.
            if int(self.lio_state.get("last_uid", -1)) != int(viewpoint.uid):
                raise RuntimeError("Budgeted LIO fallback did not commit a filtered observation")
            return

        from main.lio.lio_inertial import synchronize_camera_pose

        cur_T_w_c = self._camera_to_T_w_c_np(viewpoint)
        if not np.isfinite(cur_T_w_c).all():
            return
        # The old lio_preserve_velocity_without_tracking_correction switch is
        # superseded: preserving inertial velocity is required even when the
        # visual pose changed or an ICP fallback supplied the pose.
        native_diagnostic_start = None
        if self.config['Training'].get('use_lio_native_motion_diagnostics', False):
            from main.lio.lio_native_diagnostics import selected, snapshot_state
            if selected(self, int(viewpoint.uid)):
                native_diagnostic_start = snapshot_state(self.lio_state)
        sync_record = synchronize_camera_pose(
            self.lio_state, cur_T_w_c, self.config.get("Training", {}),
            visual_correction=tracking_init_w2c is not None,
            quality_scale=getattr(viewpoint, "_tracking_sync_quality_scale", 2.))
        if sync_record is not None:
            from tracking.tracking_pose_guard import log_tracking_sync
            log_tracking_sync(viewpoint.uid, self.config["Training"], sync_record)
        self.lio_state["last_uid"] = int(viewpoint.uid)
        self._lio_update_pose_cache()
        if native_diagnostic_start is not None:
            from main.lio.lio_native_diagnostics import capture
            capture(self, int(viewpoint.uid), 'camera_sync', self.lio_state,
                start=native_diagnostic_start,
                dt=self.lio_state.get('last_propagation_dt'),
                metadata=dict(visual_correction=tracking_init_w2c is not None,
                    synchronization=sync_record))
