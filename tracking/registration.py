import numpy as np
import torch

from gaussian_splatting.utils.graphics_utils import getWorld2View2
from main.runtime.stage_timing import stage, timed_stage
from tracking.tracking_geometry import rotation_difference_deg
from utils.logging_utils import Log


class RegistrationMixin:
    """LiDAR registration: direct scan-to-map, ICP fallback and bootstrap."""

    def _clear_lio_observation_stats(self):
        self._last_lio_icp_fitness = 0.0
        self._last_lio_icp_rmse = 0.0
        self._last_lio_icp_inliers = 0

    def _set_lio_observation_stats_from_lidar_icp(self):
        self._last_lio_icp_fitness = float(self._last_lidar_icp_fitness)
        self._last_lio_icp_rmse = float(self._last_lidar_icp_rmse)
        self._last_lio_icp_inliers = int(self._last_lidar_icp_inliers)

    @timed_stage("tracking_scan_match")
    def _estimate_lio_scan_to_map_pose(self, viewpoint, registration_inputs):
        # The direct ESKF and ICP fallback use the same frame, prediction and
        # local map. Pass the prepared inputs explicitly; never cache scans
        # across frames or backend map updates.
        o3d = registration_inputs["o3d"]
        source_points = registration_inputs["source_points"]
        target_points = registration_inputs["target_points"]
        T_w_l_init = registration_inputs["T_w_l_init"]
        lidar_extrinsic = registration_inputs["lidar_extrinsic"]
        voxel_size = registration_inputs["voxel_size"]
        training_cfg = self.config["Training"]
        threshold = float(training_cfg.get("lio_icp_max_correspondence_distance", 1.0))
        estimation_type = str(training_cfg.get("lio_icp_estimation", "point_to_point")).lower()
        # Open3D stores doubles; bulk conversion avoids pybind scalar copies.
        source = o3d.geometry.PointCloud()
        target = o3d.geometry.PointCloud()
        source.points = o3d.utility.Vector3dVector(np.asarray(source_points, dtype=np.float64))
        target.points = o3d.utility.Vector3dVector(np.asarray(target_points, dtype=np.float64))
        if estimation_type in ("point_to_plane", "plane"):
            normal_radius = float(training_cfg.get("lio_icp_normal_radius", max(2.0 * voxel_size, 0.8)))
            normal_max_nn = int(training_cfg.get("lio_icp_normal_max_nn", 30))
            from main.lio.lio_open3d_threads import open3d_thread_scope
            with open3d_thread_scope(self):
                target.estimate_normals(
                    o3d.geometry.KDTreeSearchParamHybrid(radius=normal_radius, max_nn=normal_max_nn)
                )
            estimation = o3d.pipelines.registration.TransformationEstimationPointToPlane()
        else:
            estimation = o3d.pipelines.registration.TransformationEstimationPointToPoint()
        from main.lio.lio_open3d_threads import open3d_thread_scope
        with open3d_thread_scope(self):
            result = o3d.pipelines.registration.registration_icp(
                source, target, threshold, T_w_l_init, estimation,
            )
        self._last_lio_icp_fitness = float(result.fitness)
        self._last_lio_icp_rmse = float(result.inlier_rmse)
        self._last_lio_icp_inliers = int(
            np.asarray(result.correspondence_set).shape[0]
            if hasattr(result, "correspondence_set")
            else 0
        )
        min_fitness = float(training_cfg.get("lio_icp_min_fitness", 0.12))
        min_inliers = int(training_cfg.get("lio_icp_min_inliers", 80))
        max_rmse = float(training_cfg.get("lio_icp_max_rmse", 1.0))
        if (
            result.fitness < min_fitness
            or self._last_lio_icp_inliers < min_inliers
            or result.inlier_rmse > max_rmse
        ):
            return None
        T_w_l = np.asarray(result.transformation, dtype=np.float64)
        T_l_c = np.linalg.inv(np.asarray(lidar_extrinsic, dtype=np.float64))
        T_w_c = T_w_l @ T_l_c
        if training_cfg.get("use_lio_bias_trust", False):
            from main.lio.lio_bias_trust import remember_icp_geometry
            remember_icp_geometry(self, viewpoint.uid, result, source_points,
                np.asarray(target.normals) if estimation_type in ("point_to_plane", "plane") else [],
                lidar_extrinsic, T_w_c, T_w_c)
        return T_w_c

    def _lio_use_initialization_registration(self):
        """Use standard direct matching and ICP while collecting IMU calibration poses."""
        return (
            self.config["Training"].get(
                "lio_standard_registration_during_imu_initialization", False
            )
            and not (self.lio_state or {}).get("bias_initialized", False)
        )

    @timed_stage("tracking_direct_eskf")
    def _lio_direct_scan_to_map_eskf_update(
        self,
        viewpoint,
        registration_inputs,
        predicted_translation=0.0,
    ):
        if (self.config["Training"].get("use_lio_gaussian_lidar_map_fusion", False)
                and self._last_lio_local_map_source == "gaussian"
                and not self._lio_use_initialization_registration()):
            from main.lio.lio_gaussian_lidar_fusion import try_fused_registration
            accepted, pose = try_fused_registration(
                self, viewpoint, registration_inputs, predicted_translation
            )
            if accepted:
                return True, pose
        return self._lio_direct_scan_to_map_once(
            viewpoint, registration_inputs, predicted_translation)

    def _lio_direct_scan_to_map_once(
        self, viewpoint, registration_inputs, predicted_translation, plane_search_override=None
    ):
        """Update the propagated ESKF state directly from point-to-plane residuals.

        This is the loose-LIO counterpart of the tight-LIO update above.  It
        deliberately consumes a bounded, voxelized scan and local map so that
        enabling it does not turn the normal frontend path into an unbounded
        raw-point optimizer.  The state is assumed to have already been IMU
        propagated to ``viewpoint``.
        """
        training_cfg = self.config["Training"]
        from tracking.tracking_geometry import LocalPlaneSearch, median_neighbor_spacing
        from main.lio.lio_plane_diagnostics import DirectPlaneDiagnostics
        source_points = self._uniform_subsample_np(
            registration_inputs["source_points"],
            int(training_cfg.get("lio_direct_eskf_max_source_points", 3000)),
        ).astype(np.float64, copy=False)
        target_points = self._uniform_subsample_np(
            registration_inputs["target_points"],
            int(training_cfg.get("lio_direct_eskf_max_target_points", 20000)),
        ).astype(np.float64, copy=False)
        lidar_extrinsic = np.asarray(
            registration_inputs["lidar_extrinsic"], dtype=np.float64
        )
        voxel_size = float(registration_inputs["voxel_size"])
        plane_diag = DirectPlaneDiagnostics(
            self, viewpoint.uid, len(source_points), len(target_points)
        )
        if source_points.shape[0] == 0 or target_points.shape[0] == 0:
            plane_diag.finish(False, "empty_input")
            return False, None

        threshold = float(
            training_cfg.get(
                "lio_direct_eskf_max_correspondence_distance",
                training_cfg.get("lio_icp_max_correspondence_distance", 1.0),
            )
        )
        if training_cfg.get("lio_direct_eskf_adaptive_correspondence", True):
            spacing_samples = self._uniform_subsample_np(
                source_points,
                int(training_cfg.get("lio_direct_eskf_density_samples", 256)),
            )
            spacing = median_neighbor_spacing(source_points, spacing_samples)
            if spacing is not None:
                threshold = (
                    spacing
                    * float(training_cfg.get("lio_direct_eskf_density_distance_scale", 3.0))
                    + float(predicted_translation)
                    * float(training_cfg.get("lio_direct_eskf_motion_distance_scale", 0.25))
                )
                threshold = float(
                    np.clip(
                        threshold,
                        float(training_cfg.get("lio_direct_eskf_min_correspondence_distance", 0.4)),
                        float(training_cfg.get("lio_direct_eskf_max_correspondence_distance", 1.2)),
                    )
                )
        self._last_lio_direct_eskf_correspondence_distance = float(threshold)
        max_iterations = max(
            1, int(training_cfg.get("lio_direct_eskf_max_iterations", 3))
        )
        huber_delta = float(
            training_cfg.get("lio_direct_eskf_huber_delta", max(0.5 * voxel_size, 0.2))
        )
        damping = max(
            0.0, float(training_cfg.get("lio_direct_eskf_damping", 1e-4))
        )
        min_corr = max(
            1,
            int(
                training_cfg.get(
                    "lio_direct_eskf_min_correspondences",
                    training_cfg.get("lio_icp_min_inliers", 80),
                )
            ),
        )
        max_plane_residual = float(
            training_cfg.get("lio_direct_eskf_max_plane_residual", threshold)
        )
        plane_knn = max(
            3, int(training_cfg.get("lio_direct_eskf_plane_knn", 5))
        )
        # A plane needs two supported tangent directions. Compare the smallest
        # eigenvalue to the middle one; smallest/largest alone also accepts lines.
        plane_max_eigen_ratio = float(
            training_cfg.get("lio_direct_eskf_plane_max_eigen_ratio", 0.08)
        )
        plane_radius = float(training_cfg.get("lio_direct_eskf_plane_radius", 1.5))
        plane_max_error = float(training_cfg.get("lio_direct_eskf_plane_max_error", 0.15))
        plane_min_second_eigen_ratio = float(
            training_cfg.get("lio_direct_eskf_plane_min_second_eigen_ratio", 0.05)
        )
        plane_std = max(
            1e-4,
            float(
                training_cfg.get(
                    "lio_direct_eskf_plane_residual_std",
                    max(0.5 * voxel_size, 0.1),
                )
            ),
        )
        max_step_translation = float(
            training_cfg.get("lio_direct_eskf_max_step_translation", 0.5)
        )
        max_step_rotation = np.deg2rad(
            float(training_cfg.get("lio_direct_eskf_max_step_rotation_deg", 5.0))
        )

        plane_search = (LocalPlaneSearch(target_points) if plane_search_override is None
                        else plane_search_override)
        retry_enabled = (plane_search_override is None
                         and training_cfg.get("use_lio_ellipsoid_retry", False)
                         and getattr(self, "_last_lio_local_map_source", None) == "gaussian"
                         and not self._lio_use_initialization_registration())

        state = self.lio_state
        native_diagnostic_start = None
        if training_cfg.get('use_lio_native_motion_diagnostics', False):
            from main.lio.lio_native_diagnostics import selected, snapshot_state
            if selected(self, int(viewpoint.uid)):
                native_diagnostic_start = snapshot_state(state)
        pred_R = np.asarray(state["R_w_c"], dtype=np.float64).copy()
        pred_p = np.asarray(state["p_w_c"], dtype=np.float64).copy()
        pred_v = np.asarray(state["velocity_world"], dtype=np.float64).copy()
        pred_bg = np.asarray(state["bg"], dtype=np.float64).copy()
        pred_ba = np.asarray(state["ba"], dtype=np.float64).copy()
        prior_P = np.asarray(state["P"], dtype=np.float64).copy()
        prior_P = 0.5 * (prior_P + prior_P.T)
        state_size = prior_P.shape[0]
        from main.lio.lio_direct_rotation import DirectRotationGuard
        rotation_guard = DirectRotationGuard.create(self, viewpoint.uid, prior_P)
        try:
            prior_info = np.linalg.inv(
                prior_P + np.eye(state_size, dtype=np.float64) * 1e-9
            )
        except np.linalg.LinAlgError:
            plane_diag.finish(False, "prior_inverse_failed")
            if rotation_guard is not None:
                rotation_guard.finish(False, "prior_inverse_failed", np.zeros(state_size))
            return False, None

        # A right attitude error is expressed in the camera frame.  Keep the
        # LiDAR points in that frame for the Jacobian: J_theta = q_c x R^T n.
        source_points_c = (
            lidar_extrinsic[:3, :3] @ source_points.T
        ).T + lidar_extrinsic[:3, 3][None, :]
        delta_total = np.zeros((state_size,), dtype=np.float64)
        correspondence_count = 0
        prev_rmse = None
        last_info_post = prior_info
        self._last_lio_direct_eskf_degenerate_dof = 0
        self._last_lio_direct_eskf_condition = float("nan")

        bias_diag = None
        if training_cfg.get("use_lio_bias_diagnostics", False):
            from main.lio.lio_bias_diagnostics import DirectBiasDiagnostic, enabled
            if enabled(self, int(viewpoint.uid)):
                bias_diag = DirectBiasDiagnostic(self, viewpoint.uid, prior_P)

        for _ in range(max_iterations):
            cur_R = pred_R @ self._so3_exp_np(delta_total[0:3])
            cur_p = pred_p + delta_total[6:9]
            rotation_chart = self._so3_right_jacobian_np(delta_total[:3])
            src_world = (cur_R @ source_points_c.T).T + cur_p[None, :]
            source_ids, normals, residuals = plane_search.query(
                src_world, knn=plane_knn, max_distance=threshold,
                plane_radius=plane_radius, max_eigen_ratio=plane_max_eigen_ratio,
                min_second_eigen_ratio=plane_min_second_eigen_ratio,
                max_plane_error=plane_max_error, max_residual=max_plane_residual,
            )
            correspondence_count = len(source_ids)
            rmse = float(np.sqrt(np.mean(residuals ** 2))) if correspondence_count else float("inf")
            plane_diag.iteration(plane_search.last_counts, rmse)
            # Preserve the right-error Jacobian, Huber weight and measurement
            # variance; batching only changes floating-point summation order.
            J = np.zeros((correspondence_count, state_size), dtype=np.float64)
            J[:, 0:3] = np.cross(source_points_c[source_ids], normals @ cur_R) @ rotation_chart
            J[:, 6:9] = normals
            weights = np.ones(correspondence_count, dtype=np.float64)
            if huber_delta > 1e-8:
                outliers = np.abs(residuals) > huber_delta
                weights[outliers] = huber_delta / np.abs(residuals[outliers])
            precision = weights / (plane_std * plane_std)
            weighted_J = J * precision[:, None]
            info_meas = J.T @ weighted_J
            rhs_meas = -(weighted_J.T @ residuals)

            if correspondence_count < min_corr:
                if retry_enabled:
                    from main.lio.lio_ellipsoid_retry import retry_rejected_update
                    accepted, pose = retry_rejected_update(
                        self, viewpoint, registration_inputs, predicted_translation,
                        target_points, plane_search, "insufficient_correspondences")
                    if accepted:
                        return True, pose
                plane_diag.finish(False, "insufficient_correspondences")
                if rotation_guard is not None:
                    rotation_guard.finish(False, "insufficient_correspondences", delta_total)
                if bias_diag is not None:
                    bias_diag.finish(False, "insufficient_correspondences", delta_total)
                return False, None
            pose_indices = np.r_[0:3, 6:9]
            pose_info = info_meas[np.ix_(pose_indices, pose_indices)]
            pose_eigenvalues, pose_eigenvectors = np.linalg.eigh(pose_info)
            max_pose_eigenvalue = max(float(pose_eigenvalues[-1]), 1e-12)
            weak_ratio = float(
                training_cfg.get("lio_direct_eskf_degeneracy_eigen_ratio", 1e-3)
            )
            weak_mask = pose_eigenvalues < weak_ratio * max_pose_eigenvalue
            self._last_lio_direct_eskf_degenerate_dof = int(np.count_nonzero(weak_mask))
            self._last_lio_direct_eskf_condition = float(
                max_pose_eigenvalue / max(float(pose_eigenvalues[0]), 1e-12)
            )
            if np.any(weak_mask):
                weak_weight = float(
                    training_cfg.get("lio_direct_eskf_degenerate_measurement_weight", 0.1)
                )
                scales = np.where(weak_mask, weak_weight, 1.0)
                scale_matrix = (
                    pose_eigenvectors @ np.diag(scales) @ pose_eigenvectors.T
                )
                info_meas[np.ix_(pose_indices, pose_indices)] = (
                    pose_eigenvectors
                    @ np.diag(pose_eigenvalues * scales)
                    @ pose_eigenvectors.T
                )
                rhs_meas[pose_indices] = scale_matrix @ rhs_meas[pose_indices]
            info_post = (
                prior_info
                + info_meas
                + np.eye(state_size, dtype=np.float64) * damping
            )
            try:
                if rotation_guard is not None:
                    dx, guarded_P = rotation_guard.solve(
                        info_meas, rhs_meas, delta_total, pose_info,
                        max_step_rotation, max_step_translation)
                else:
                    dx = np.linalg.solve(
                        info_post, rhs_meas - prior_info @ delta_total
                    )
            except np.linalg.LinAlgError:
                plane_diag.finish(False, "solve_failed")
                if rotation_guard is not None:
                    rotation_guard.finish(False, "solve_failed", delta_total)
                if bias_diag is not None:
                    bias_diag.finish(False, "solve_failed", delta_total)
                return False, None
            if bias_diag is not None:
                raw_dx_diag = dx.copy()
            from main.lio.lio_inertial import limit_error_step
            if rotation_guard is None:
                dx = limit_error_step(dx, max_step_rotation, max_step_translation)
            if bias_diag is not None:
                with stage(self, "tracking_fusion_diagnostics", synchronize=False):
                    bias_diag.iteration(
                        info_post, prior_info, rhs_meas, delta_total,
                        raw_dx_diag, dx, residuals, pose_eigenvalues, weak_mask,
                        update_parts=rotation_guard.parts if rotation_guard is not None else None)
            delta_total += dx
            last_info_post = info_post
            if (prev_rmse is not None and abs(prev_rmse - rmse) < 1e-5) or float(
                np.linalg.norm(dx[0:9])
            ) < 1e-5:
                prev_rmse = rmse
                break
            prev_rmse = rmse

        self._last_lio_icp_inliers = int(correspondence_count)
        self._last_lio_icp_rmse = float(prev_rmse if prev_rmse is not None else 0.0)
        self._last_lio_icp_fitness = float(
            correspondence_count / max(int(source_points.shape[0]), 1)
        )
        min_fitness = plane_diag.record["min_fitness"]
        motion_context = getattr(self, "_lio_motion_diagnostics_pending", None)
        if (motion_context is not None
                and motion_context.get("frame") == int(viewpoint.uid)):
            candidate_pose = np.eye(4, dtype=np.float64)
            candidate_pose[:3, :3] = pred_R @ self._so3_exp_np(delta_total[:3])
            candidate_pose[:3, 3] = pred_p + delta_total[6:9]
            self._observe_lio_motion_diagnostic(
                viewpoint, "direct_candidate", candidate_pose,
                candidate_state_delta=delta_total.copy(),
                note="Candidate before quality/inertial gates; final acceptance is reported separately.")
        min_inliers = int(
            training_cfg.get(
                "lio_direct_eskf_min_inliers",
                training_cfg.get("lio_icp_min_inliers", 80),
            )
        )
        max_rmse = float(
            training_cfg.get(
                "lio_direct_eskf_max_rmse",
                training_cfg.get("lio_icp_max_rmse", 1.0),
            )
        )
        failed_gates = []
        if not np.isfinite(self._last_lio_icp_fitness) or self._last_lio_icp_fitness < min_fitness:
            failed_gates.append("fitness")
        if correspondence_count < min_inliers:
            failed_gates.append("inliers")
        if not np.isfinite(self._last_lio_icp_rmse) or self._last_lio_icp_rmse > max_rmse:
            failed_gates.append("rmse")
        if failed_gates:
            if retry_enabled:
                from main.lio.lio_ellipsoid_retry import retry_rejected_update
                accepted, pose = retry_rejected_update(
                    self, viewpoint, registration_inputs, predicted_translation,
                    target_points, plane_search, "quality_gate:" + ",".join(failed_gates))
                if accepted:
                    return True, pose
            plane_diag.finish(False, "quality_gate", failed_gates)
            if rotation_guard is not None:
                rotation_guard.finish(False, "quality_gate", delta_total)
            if bias_diag is not None:
                bias_diag.finish(False, "quality_gate", delta_total)
            return False, None

        from main.lio.lio_inertial import inertial_update_rejection
        rejection = inertial_update_rejection(state, delta_total, training_cfg)
        if rejection is not None:
            plane_diag.finish(False, rejection)
            if rotation_guard is not None:
                rotation_guard.finish(False, rejection, delta_total)
            if bias_diag is not None:
                bias_diag.finish(False, rejection, delta_total)
            return False, None

        try:
            updated_P = guarded_P if rotation_guard is not None else np.linalg.inv(last_info_post)
        except np.linalg.LinAlgError:
            plane_diag.finish(False, "covariance_inverse_failed")
            if bias_diag is not None:
                bias_diag.finish(False, "covariance_inverse_failed", delta_total)
            return False, None
        updated_R = pred_R @ self._so3_exp_np(delta_total[0:3])
        state["R_w_c"] = updated_R
        state["p_w_c"] = pred_p + delta_total[6:9]
        state["velocity_world"] = pred_v + delta_total[3:6]
        state["bg"] = pred_bg + delta_total[9:12]
        state["ba"] = pred_ba + delta_total[12:15]
        G_reset = np.eye(state_size, dtype=np.float64)
        G_reset[0:3, 0:3] = self._so3_right_jacobian_np(delta_total[0:3])
        updated_P = G_reset @ updated_P @ G_reset.T
        from main.lio.lio_inertial import inject_gravity
        state["P"] = inject_gravity(
            state, updated_P, delta_total[15:18] if state_size >= 18 else np.zeros(3),
            float(training_cfg.get("lio_eskf_gravity_norm", 9.81)))
        self._lio_update_pose_cache()
        self._update_lio_bg_convergence()
        updated_T_w_c = np.array(state["T_w_c"], dtype=np.float64, copy=True)
        state["last_uid"] = int(viewpoint.uid)
        w2c = np.linalg.inv(updated_T_w_c).astype(np.float32)
        if training_cfg.get("lio_tracking_keyframe_interval", 0):
            from main.lio.lio_keyframe_schedule import begin_native_camera_assignment, finish_native_camera_assignment
            native_seed_assignment = begin_native_camera_assignment(
                self, viewpoint, updated_T_w_c, w2c, observation_accepted=True)
        w2c_torch = torch.from_numpy(w2c).to(device=self.device, dtype=torch.float32)
        native_pose_assigned = viewpoint.update_RT(w2c_torch[:3, :3], w2c_torch[:3, 3])
        if training_cfg.get("lio_tracking_keyframe_interval", 0):
            finish_native_camera_assignment(self, viewpoint, native_seed_assignment, native_pose_assigned)
        viewpoint.lidar_icp_prior_w2c = w2c_torch.detach().clone()
        plane_diag.finish(True, "accepted")
        if rotation_guard is not None:
            rotation_guard.finish(True, "accepted", delta_total)
        if bias_diag is not None:
            bias_diag.finish(True, "accepted", delta_total)
        if native_diagnostic_start is not None:
            from main.lio.lio_native_diagnostics import capture
            native_model = getattr(rotation_guard, 'last_model', None) or {}
            capture(self, int(viewpoint.uid), 'direct_commit', state,
                start=native_diagnostic_start,
                dt=state.get('last_propagation_dt'),
                H=native_model.get('H'), R=native_model.get('R'),
                K=native_model.get('K'), innovation=native_model.get('innovation'),
                plane_information=info_meas,
                metadata=dict(route='_lio_direct_scan_to_map_eskf_update',
                    delta_total=delta_total, linearization_delta=delta_total-dx,
                    measurement_rhs=rhs_meas, correspondences=correspondence_count,
                    point_plane_std=plane_std, point_precision_sum=float(np.sum(precision)),
                    pose_geometry_information=pose_info))
        return True, updated_T_w_c

    def _begin_lio_motion_diagnostic(self, prev, viewpoint, prediction, registration_inputs=None):
        if not self.config["Training"].get("use_lio_motion_diagnostics", False):
            return
        from main.lio.lio_motion_diagnostics import begin
        start = getattr(self, "_lio_motion_start_state", None)
        start_state = start.get("state") if start and start.get("frame") == int(viewpoint.uid) else None
        try:
            begin(self, prev, viewpoint, prediction, registration_inputs,
                  start_state=start_state, previous_T_w_c=self._camera_to_T_w_c_np(prev))
        except Exception as error:
            self._lio_motion_diagnostics_pending = None
            Log(f"LIOMotionDiagError frame={int(viewpoint.uid)} stage=begin error={error}", tag="Frontend")

    def _observe_lio_motion_diagnostic(self, viewpoint, label, pose=None, state=None, **metadata):
        if not self.config["Training"].get("use_lio_motion_diagnostics", False):
            return
        from main.lio.lio_motion_diagnostics import observe
        try:
            observe(self, viewpoint, label, pose, state=state, **metadata)
        except Exception as error:
            Log(f"LIOMotionDiagError frame={int(viewpoint.uid)} stage={label} error={error}", tag="Frontend")

    def _finish_lio_motion_diagnostic(self, viewpoint, tracking_rejection_reason=None):
        if not self.config["Training"].get("use_lio_motion_diagnostics", False):
            return
        context = getattr(self, "_lio_motion_diagnostics_pending", None)
        if context is None or context.get("frame") != int(viewpoint.uid):
            return
        from main.lio.lio_motion_diagnostics import finish
        try:
            context["tracking_rejection_reason"] = tracking_rejection_reason
            context["tracking_lidar_validation"] = getattr(self, "_last_tracking_lidar_validation", None)
            pose = self._camera_to_T_w_c_np(viewpoint)
            quality = getattr(viewpoint, "lio_registration_quality", None) or {}
            reference = getattr(self, "_lio_fusion_reference", {})
            default_route = (reference.get("source", "prediction")
                             if reference.get("frame") == int(viewpoint.uid) else "prediction")
            if reference.get("frame") == int(viewpoint.uid) and reference.get("accepted") is False:
                default_route = "prediction_after_rejected_observation"
            finish(self, viewpoint, pose, route=quality.get("source", default_route),
                   final_state=getattr(self, "lio_state", None))
        except Exception as error:
            self._lio_motion_diagnostics_pending = None
            Log(f"LIOMotionDiagError frame={int(viewpoint.uid)} stage=finish error={error}", tag="Frontend")

    @timed_stage("tracking_pose_init_other")
    def _initialize_pose_from_lio(self, prev, viewpoint):
        training_cfg = self.config["Training"]
        from main.lio.lio_submap import accept_observation, insertion_quality, note_scan_outcome
        if training_cfg.get("lio_tracking_keyframe_interval", 0):
            from main.lio.lio_keyframe_schedule import accept_observation
        translation_source = 'gaussian'
        viewpoint.lio_registration_quality = None
        self._lio_translation_fallback_active = False
        self._last_lio_direct_eskf_diagnostics = None
        prev_T_w_c = self._camera_to_T_w_c_np(prev)
        pred_T_w_c = self._lio_propagate(prev, viewpoint)
        if (training_cfg.get("use_lio_fusion_diagnostics", False)
                or training_cfg.get("use_lio_motion_diagnostics", False)):
            self._lio_fusion_reference = dict(
                frame=int(viewpoint.uid), previous_frame=int(prev.uid),
                pose=prev_T_w_c.copy(),
                dt=float(self.lio_state.get("last_propagation_dt", 0.0)),
                source="pose_observation")
        pred_delta_prev_cur = (
            np.linalg.inv(prev_T_w_c) @ np.asarray(pred_T_w_c, dtype=np.float64)
        ).astype(np.float32)

        registration_inputs = self._prepare_lio_scan_to_map_registration(
            prev,
            viewpoint,
            pred_T_w_c=pred_T_w_c,
        )
        if training_cfg.get("use_lio_motion_diagnostics", False):
            self._begin_lio_motion_diagnostic(prev, viewpoint, pred_T_w_c, registration_inputs)
        if registration_inputs is not None:
            accepted, updated_T_w_c = self._lio_direct_scan_to_map_eskf_update(
                viewpoint,
                registration_inputs,
                predicted_translation=self._translation_norm_np(
                    pred_delta_prev_cur
                ),
            )
            if accepted:
                updated_delta_prev_cur = np.linalg.inv(prev_T_w_c) @ np.asarray(
                    updated_T_w_c, dtype=np.float64
                )
                accept_observation(self, viewpoint, "direct", updated_T_w_c)
                note_scan_outcome(self, viewpoint.uid, True)
                self._lio_record_dynamic_init_pose(viewpoint, updated_T_w_c)
                self._lio_try_dynamic_initialize(viewpoint)
                if (
                    training_cfg.get("lio_debug", True)
                    and int(viewpoint.uid) != self._last_lio_status_log_frame
                ):
                    Log(
                        "LIO direct scan-to-map ESKF accepted: "
                        f"frame={int(viewpoint.uid)}, "
                        f"pred_t={self._translation_norm_np(pred_delta_prev_cur):.4f}m, "
                        f"pred_r={np.rad2deg(self._rotation_angle_np(pred_delta_prev_cur)):.3f}deg, "
                        f"obs_t={self._translation_norm_np(updated_delta_prev_cur):.4f}m, "
                        f"obs_r={np.rad2deg(self._rotation_angle_np(updated_delta_prev_cur)):.3f}deg, "
                        f"fitness={self._last_lio_icp_fitness:.4f}, "
                        f"inliers={self._last_lio_icp_inliers}, "
                        f"rmse={self._last_lio_icp_rmse:.4f}, "
                        f"corr={self._last_lio_direct_eskf_correspondence_distance:.3f}m, "
                        f"degenerate_dof={self._last_lio_direct_eskf_degenerate_dof}, "
                        f"condition={self._last_lio_direct_eskf_condition:.2e}",
                        tag="Frontend",
                    )
                    self._last_lio_status_log_frame = int(viewpoint.uid)
                self._request_extra_backend_mapping_if_needed(
                    frame_idx=int(viewpoint.uid),
                    trigger_r_deg=np.rad2deg(
                        self._rotation_angle_np(updated_delta_prev_cur)
                    ),
                    source_tag="direct_scan_to_map_eskf",
                    trigger_fitness=self._last_lio_icp_fitness,
                    fitness_name="scan-to-map fitness",
                )
                return True
            if training_cfg.get("lio_debug", True):
                Log(
                    "LIO direct scan-to-map ESKF rejected, falling back to ICP observation path: "
                    f"frame={int(viewpoint.uid)}, "
                    f"fitness={self._last_lio_icp_fitness:.4f}, "
                    f"inliers={self._last_lio_icp_inliers}, "
                    f"rmse={self._last_lio_icp_rmse:.4f}, "
                    f"corr={getattr(self, '_last_lio_direct_eskf_correspondence_distance', float('nan')):.3f}m, "
                    "reuse_inputs=1",
                    tag="Frontend",
                )
        scan_obs_T_w_c = None
        obs_T_w_c = None
        scan_obs_r_deg_for_trigger = None
        # Reuse the direct ESKF's inputs for ICP. If preparation failed, fall
        # back to frame registration instead of repeating the same map query.
        if registration_inputs is not None:
            scan_obs_T_w_c = self._estimate_lio_scan_to_map_pose(viewpoint, registration_inputs)
            obs_T_w_c = scan_obs_T_w_c
            if scan_obs_T_w_c is not None:
                scan_obs_delta_prev_cur = np.linalg.inv(prev_T_w_c) @ np.asarray(
                    scan_obs_T_w_c, dtype=np.float64
                )
                scan_obs_r_deg_for_trigger = self._delta_rotation_deg(
                    scan_obs_delta_prev_cur
                )
        frame_delta_prev_cur = None
        if obs_T_w_c is not None and training_cfg.get(
            "use_lio_obs_rotation_consistency_check", True
        ):
            obs_delta_prev_cur = np.linalg.inv(prev_T_w_c) @ np.asarray(
                obs_T_w_c, dtype=np.float64
            )
            pred_r_deg = self._delta_rotation_deg(pred_delta_prev_cur)
            obs_r_deg = self._delta_rotation_deg(obs_delta_prev_cur)
            rot_gap_deg = rotation_difference_deg(pred_delta_prev_cur, obs_delta_prev_cur)
            self._last_lio_scan_gap_deg = float(rot_gap_deg)
            rot_gap_threshold_deg = self._lio_rotation_consistency_threshold_deg()
            if rot_gap_deg > rot_gap_threshold_deg:
                if self.config["Training"].get(
                    "use_rot_gap_keyframe_density_boost", False
                ):
                    self._last_rot_gap_keyframe_boost_frame = int(viewpoint.uid)
                    if training_cfg.get("lio_debug", True):
                        Log(
                            "Rot-gap keyframe density boost activated: "
                            f"frame={int(viewpoint.uid)}, "
                            f"rot_gap={rot_gap_deg:.3f}deg, "
                            f"threshold={rot_gap_threshold_deg:.3f}deg",
                            tag="Frontend",
                        )
                frame_check_delta_prev_cur = self._estimate_lidar_icp_delta(
                    prev, viewpoint, init_delta=pred_delta_prev_cur,
                )
                try_visual_fallback = False
                frame_obs_r_deg = None
                frame_gap_deg = None
                if frame_check_delta_prev_cur is not None:
                    frame_obs_r_deg = self._delta_rotation_deg(frame_check_delta_prev_cur)
                    frame_gap_deg = rotation_difference_deg(
                        pred_delta_prev_cur, frame_check_delta_prev_cur
                    )
                    if frame_gap_deg <= rot_gap_threshold_deg:
                        frame_delta_prev_cur = np.asarray(
                            frame_check_delta_prev_cur, dtype=np.float64
                        ).copy()
                        selected_obs_delta_prev_cur = np.asarray(
                            obs_delta_prev_cur, dtype=np.float64
                        ).copy()
                        if scan_obs_T_w_c is not None:
                            scan_obs_delta_prev_cur = np.linalg.inv(
                                prev_T_w_c
                            ) @ np.asarray(scan_obs_T_w_c, dtype=np.float64)
                            selected_obs_delta_prev_cur[:3, 3] = (
                                scan_obs_delta_prev_cur[:3, 3]
                            )
                            translation_source = 'gaussian'
                        selected_obs_delta_prev_cur[:3, :3] = np.asarray(
                            frame_check_delta_prev_cur, dtype=np.float64
                        )[:3, :3]
                        obs_T_w_c = self._build_pose_from_prev_delta(
                            prev_T_w_c, selected_obs_delta_prev_cur
                        )
                        if training_cfg.get("lio_debug", True):
                            Log(
                                "LIO chose frame-to-frame ICP rotation with scan-to-map translation: "
                                f"frame={int(viewpoint.uid)}, "
                                f"pred_r={pred_r_deg:.3f}deg, "
                                f"scan_r={obs_r_deg:.3f}deg, "
                                f"frame_r={frame_obs_r_deg:.3f}deg, "
                                f"scan_gap={rot_gap_deg:.3f}deg",
                                f"rotation_source=frame_to_frame_icp, "
                                f"translation_source=scan_to_map",
                                tag="Frontend",
                            )
                    else:
                        try_visual_fallback = True
                        if training_cfg.get("lio_debug", True):
                            Log(
                                "LIO frame-to-frame ICP rotation also inconsistent, trying visual fallback: "
                                f"frame={int(viewpoint.uid)}, "
                                f"pred_r={pred_r_deg:.3f}deg, "
                                f"scan_r={obs_r_deg:.3f}deg, "
                                f"frame_r={frame_obs_r_deg:.3f}deg, "
                                f"frame_gap={frame_gap_deg:.3f}deg, "
                                f"threshold={rot_gap_threshold_deg:.3f}deg",
                                tag="Frontend",
                            )
                else:
                    try_visual_fallback = True
                    if training_cfg.get("lio_debug", True):
                        Log(
                            "LIO frame-to-frame ICP rotation fallback unavailable: "
                            f"frame={int(viewpoint.uid)}, "
                            f"pred_r={pred_r_deg:.3f}deg, "
                            f"scan_r={obs_r_deg:.3f}deg, "
                            f"scan_gap={rot_gap_deg:.3f}deg, "
                            f"reason={self._last_lidar_icp_unavailable_reason or 'unknown'}, "
                            f"source_before_voxel={int(self._last_lidar_icp_source_points_before_voxel)}, "
                            f"target_before_voxel={int(self._last_lidar_icp_target_points_before_voxel)}, "
                            f"source_after_voxel={int(self._last_lidar_icp_source_points_after_voxel)}, "
                            f"target_after_voxel={int(self._last_lidar_icp_target_points_after_voxel)}",
                            tag="Frontend",
                        )
                if try_visual_fallback:
                    visual_fallback_delta = self._build_visual_rotation_fallback_delta(
                        prev,
                        viewpoint,
                        base_translation_delta_prev_cur=pred_delta_prev_cur,
                    )
                    if visual_fallback_delta is not None:
                        fallback_obs_r_deg = self._delta_rotation_deg(
                            visual_fallback_delta
                        )
                        fallback_gap_deg = rotation_difference_deg(
                            pred_delta_prev_cur, visual_fallback_delta
                        )
                        fallback_obs_t = self._delta_translation_norm(
                            visual_fallback_delta
                        )
                        scan_score = float(rot_gap_deg)
                        frame_score = (
                            float(frame_gap_deg)
                            if frame_gap_deg is not None
                            else float("inf")
                        )
                        visual_score = float(fallback_gap_deg)
                        use_visual_rotation = (
                            fallback_gap_deg <= rot_gap_threshold_deg
                            or fallback_gap_deg < min(scan_score, frame_score)
                        )
                        if use_visual_rotation:
                            obs_T_w_c = self._build_pose_from_prev_delta(
                                prev_T_w_c, visual_fallback_delta
                            )
                            translation_source = 'prediction'
                            if training_cfg.get("lio_debug", True):
                                Log(
                                    "LIO selected visual rotation with ESKF predicted translation: "
                                    f"frame={int(viewpoint.uid)}, "
                                    f"pred_r={pred_r_deg:.3f}deg, "
                                    f"scan_r={obs_r_deg:.3f}deg, "
                                    f"visual_r={fallback_obs_r_deg:.3f}deg, "
                                    f"visual_t={fallback_obs_t:.4f}m, "
                                    f"scan_gap={scan_score:.3f}deg, "
                                    f"frame_gap={(frame_score if np.isfinite(frame_score) else float('nan')):.3f}deg, "
                                    f"visual_gap={visual_score:.3f}deg, "
                                    f"rotation_source=visual, "
                                    f"translation_source=eskf_prediction",
                                    tag="Frontend",
                                )
                        else:
                            best_rot_source = "scan_to_map"
                            best_rot_delta = np.asarray(
                                obs_delta_prev_cur, dtype=np.float64
                            ).copy()
                            best_rot_score = scan_score
                            if (
                                frame_check_delta_prev_cur is not None
                                and frame_score < best_rot_score
                            ):
                                best_rot_source = "frame_to_frame_icp"
                                best_rot_delta = np.asarray(
                                    frame_check_delta_prev_cur, dtype=np.float64
                                ).copy()
                                best_rot_score = frame_score
                            selected_obs_delta_prev_cur = np.asarray(
                                pred_delta_prev_cur, dtype=np.float64
                            ).copy()
                            selected_obs_delta_prev_cur[:3, :3] = best_rot_delta[:3, :3]
                            obs_T_w_c = self._build_pose_from_prev_delta(
                                prev_T_w_c, selected_obs_delta_prev_cur
                            )
                            translation_source = 'prediction'
                            if training_cfg.get("lio_debug", True):
                                Log(
                                    "LIO visual rotation fallback still inconsistent, selected best available rotation with ESKF predicted translation: "
                                    f"frame={int(viewpoint.uid)}, "
                                    f"pred_r={pred_r_deg:.3f}deg, "
                                    f"scan_r={obs_r_deg:.3f}deg, "
                                    f"visual_r={fallback_obs_r_deg:.3f}deg, "
                                    f"visual_t={fallback_obs_t:.4f}m, "
                                    f"scan_gap={scan_score:.3f}deg, "
                                    f"frame_gap={(frame_score if np.isfinite(frame_score) else float('nan')):.3f}deg, "
                                    f"visual_gap={visual_score:.3f}deg, "
                                    f"rotation_source={best_rot_source}, "
                                    f"translation_source=eskf_prediction",
                                    tag="Frontend",
                                )
                    elif training_cfg.get("lio_debug", True):
                        Log(
                            "LIO visual rotation fallback unavailable, keeping current observation: "
                            f"frame={int(viewpoint.uid)}, "
                            f"pred_r={pred_r_deg:.3f}deg, "
                            f"scan_r={obs_r_deg:.3f}deg, "
                            f"scan_gap={rot_gap_deg:.3f}deg",
                            tag="Frontend",
                        )
        if obs_T_w_c is not None and training_cfg.get(
            "use_lio_obs_translation_consistency_check", True
        ):
            obs_delta_prev_cur = np.linalg.inv(prev_T_w_c) @ np.asarray(
                obs_T_w_c, dtype=np.float64
            )
            pred_t = self._delta_translation_norm(pred_delta_prev_cur)
            obs_t = self._delta_translation_norm(obs_delta_prev_cur)
            trans_gap = abs(obs_t - pred_t)
            trans_gap_threshold = float(
                training_cfg.get("lio_obs_translation_consistency", 0.4)
            )
            if trans_gap > trans_gap_threshold and frame_delta_prev_cur is not None:
                frame_t = self._delta_translation_norm(frame_delta_prev_cur)
                frame_gap = abs(frame_t - pred_t)
                if frame_gap > trans_gap_threshold:
                    selected_obs_T_w_c = np.asarray(obs_T_w_c, dtype=np.float64).copy()
                    selected_obs_T_w_c[:3, 3] = (
                        prev_T_w_c[:3, :3]
                        @ np.asarray(pred_delta_prev_cur, dtype=np.float64)[:3, 3]
                        + prev_T_w_c[:3, 3]
                    )
                    obs_T_w_c = selected_obs_T_w_c
                    self._lio_translation_fallback_active = True
                    translation_source = 'prediction'
                    if training_cfg.get("lio_debug", True):
                        Log(
                            "LIO frame-to-frame ICP translation also inconsistent, using ESKF predicted translation with reduced confidence: "
                            f"frame={int(viewpoint.uid)}, "
                            f"pred_t={pred_t:.4f}m, "
                            f"scan_t={obs_t:.4f}m, "
                            f"frame_t={frame_t:.4f}m, "
                            f"scan_gap={trans_gap:.4f}m, "
                            f"frame_gap={frame_gap:.4f}m",
                            tag="Frontend",
                        )
                else:
                    selected_obs_T_w_c = np.asarray(obs_T_w_c, dtype=np.float64).copy()
                    selected_obs_T_w_c[:3, 3] = (
                        prev_T_w_c[:3, :3]
                        @ np.asarray(frame_delta_prev_cur, dtype=np.float64)[:3, 3]
                        + prev_T_w_c[:3, 3]
                    )
                    obs_T_w_c = selected_obs_T_w_c
                    self._lio_translation_fallback_active = True
                    translation_source = 'frame_icp'
                    if training_cfg.get("lio_debug", True):
                        Log(
                            "LIO chose frame-to-frame ICP translation with reduced confidence: "
                            f"frame={int(viewpoint.uid)}, "
                            f"pred_t={pred_t:.4f}m, "
                            f"scan_t={obs_t:.4f}m, "
                            f"frame_t={frame_t:.4f}m, "
                            f"scan_gap={trans_gap:.4f}m, "
                            f"frame_gap={frame_gap:.4f}m",
                            tag="Frontend",
                        )
        if obs_T_w_c is not None:
            if (training_cfg.get("use_lio_motion_diagnostics", False)
                    or training_cfg.get("use_lio_fusion_diagnostics", False)):
                diagnostic_observation_source = ("scan_to_map_icp" if scan_obs_T_w_c is not None
                                                 else "frame_to_frame_icp")
                if (scan_obs_T_w_c is not None
                        and not np.allclose(obs_T_w_c, scan_obs_T_w_c, atol=1e-6, rtol=0.)):
                    diagnostic_observation_source = "mixed"
                if training_cfg.get("use_lio_motion_diagnostics", False):
                    self._observe_lio_motion_diagnostic(
                        viewpoint, "pose_observation", obs_T_w_c,
                        source=diagnostic_observation_source)
                reference = getattr(self, "_lio_fusion_reference", None)
                if reference and reference.get("frame") == int(viewpoint.uid):
                    reference["source"] = diagnostic_observation_source
            observation_accepted = self._lio_eskf_update(
                viewpoint, pred_T_w_c, obs_T_w_c,
                translation_observed=translation_source != 'prediction')
            reference = getattr(self, "_lio_fusion_reference", None)
            if reference and reference.get("frame") == int(viewpoint.uid):
                reference["accepted"] = bool(observation_accepted)
            if observation_accepted:
                source = "scan_to_map_icp" if scan_obs_T_w_c is not None else "frame_to_frame_icp"
                metric = not self._lio_translation_fallback_active
                registration_pose = scan_obs_T_w_c
                if registration_pose is None and frame_delta_prev_cur is not None:
                    registration_pose = prev_T_w_c @ np.asarray(frame_delta_prev_cur, dtype=np.float64)
                if registration_pose is None or not np.allclose(obs_T_w_c, registration_pose, atol=1e-6, rtol=0.):
                    source, metric = "mixed", False
                accept_observation(self, viewpoint, source, obs_T_w_c, metric_translation=metric)
            note_scan_outcome(self, viewpoint.uid, bool(observation_accepted)
                              and insertion_quality(training_cfg, viewpoint)[0])
            # Dynamic initialization uses only poses that passed the normal
            # LiDAR observation path.  If translation was replaced by a
            # fallback prediction, it is not metric LiDAR evidence and must
            # not enter the initialization window.
            if observation_accepted and viewpoint.lio_registration_quality["metric_translation"]:
                self._lio_record_dynamic_init_pose(viewpoint, obs_T_w_c)
                self._lio_try_dynamic_initialize(viewpoint)
            obs_delta_prev_cur = np.linalg.inv(prev_T_w_c) @ np.asarray(obs_T_w_c, dtype=np.float64)
            fitness_label = ("scan-to-map fitness" if scan_obs_r_deg_for_trigger is not None
                             else "observation fitness")
            if (
                training_cfg.get("lio_debug", True)
                and int(viewpoint.uid) != self._last_lio_status_log_frame
            ):
                pred_delta_prev_cur = np.linalg.inv(prev_T_w_c) @ np.asarray(
                    pred_T_w_c, dtype=np.float64
                )
                obs_delta_prev_cur = np.linalg.inv(prev_T_w_c) @ np.asarray(
                    obs_T_w_c, dtype=np.float64
                )
                obs_label = "scan-to-map" if scan_obs_r_deg_for_trigger is not None else "observation"
                Log(
                    f"LIO {obs_label} {'accepted' if observation_accepted else 'state update rejected'}: "
                    f"frame={int(viewpoint.uid)}, "
                    f"pred_t={self._translation_norm_np(pred_delta_prev_cur):.4f}m, "
                    f"pred_r={np.rad2deg(self._rotation_angle_np(pred_delta_prev_cur)):.3f}deg, "
                    f"obs_t={self._translation_norm_np(obs_delta_prev_cur):.4f}m, "
                    f"obs_r={np.rad2deg(self._rotation_angle_np(obs_delta_prev_cur)):.3f}deg, "
                    f"fitness={self._last_lio_icp_fitness:.4f}, "
                    f"inliers={self._last_lio_icp_inliers}, "
                    f"rmse={self._last_lio_icp_rmse:.4f}",
                    tag="Frontend",
                )
                self._last_lio_status_log_frame = int(viewpoint.uid)
            self._request_extra_backend_mapping_if_needed(
                frame_idx=int(viewpoint.uid),
                trigger_r_deg=(
                    scan_obs_r_deg_for_trigger
                    if scan_obs_r_deg_for_trigger is not None
                    else np.rad2deg(self._rotation_angle_np(obs_delta_prev_cur))
                ),
                source_tag="loose_lio",
                log_name=(
                    "scan_r"
                    if scan_obs_r_deg_for_trigger is not None
                    else "obs_r"
                ),
                trigger_fitness=self._last_lio_icp_fitness,
                fitness_name=fitness_label,
            )
            return True

        note_scan_outcome(self, viewpoint.uid, False)
        fallback_ok = self._initialize_pose_from_lidar_icp(
            prev, viewpoint, init_delta=pred_delta_prev_cur)
        if fallback_ok:
            self._sync_lio_state_from_viewpoint(prev, viewpoint)
            from main.lio.lio_submap import initialize_from_frame_observation
            initialize_from_frame_observation(self, viewpoint)
            if (
                training_cfg.get("lio_debug", True)
                and int(viewpoint.uid) != self._last_lio_fallback_log_frame
            ):
                Log(
                    "LIO scan-to-map rejected, fallback to frame-to-frame ICP: "
                    f"frame={int(viewpoint.uid)}, "
                    f"source={(viewpoint.lio_registration_quality or {}).get('source', 'non_lidar')}, "
                    f"init=lio_prediction, "
                    f"fitness={self._last_lio_icp_fitness:.4f}, "
                    f"inliers={self._last_lio_icp_inliers}, "
                    f"rmse={self._last_lio_icp_rmse:.4f}",
                    tag="Frontend",
                )
                self._last_lio_fallback_log_frame = int(viewpoint.uid)
                self._last_lio_status_log_frame = int(viewpoint.uid)
            return True

        self._clear_lio_observation_stats()
        self._lio_eskf_update(viewpoint, pred_T_w_c, None)
        if (
            training_cfg.get("lio_debug", True)
            and int(viewpoint.uid) != self._last_lio_fallback_log_frame
        ):
            Log(
                "LIO running on prediction only: "
                f"frame={int(viewpoint.uid)}, "
                f"fitness={self._last_lio_icp_fitness:.4f}, "
                f"inliers={self._last_lio_icp_inliers}, "
                f"rmse={self._last_lio_icp_rmse:.4f}",
                tag="Frontend",
            )
            self._last_lio_fallback_log_frame = int(viewpoint.uid)
            self._last_lio_status_log_frame = int(viewpoint.uid)
        return True

    @staticmethod
    def _rotation_angle_np(transform):
        transform = np.asarray(transform)
        rotation = transform[:3, :3]
        cos_angle = (float(np.trace(rotation)) - 1.0) * 0.5
        cos_angle = max(-1.0, min(1.0, cos_angle))
        return float(np.arccos(cos_angle))

    @staticmethod
    def _translation_norm_np(transform):
        transform = np.asarray(transform)
        return float(np.linalg.norm(transform[:3, 3]))

    def _estimate_robust_icp_transform(
        self, o3d, source_points, target_points, initial_transform
    ):
        """Robust point-to-point registration for two scans.

        KISS-ICP's registration core uses nearest-neighbour point-to-point
        residuals and a Geman--McClure kernel.  The original project applies
        this to a voxel-hash local map; here the target is the previous scan,
        because this function is the frame-to-frame fallback path.
        """
        training_cfg = self.config["Training"]
        max_source_points = int(
            training_cfg.get("robust_icp_max_source_points", 3000)
        )
        max_target_points = int(
            training_cfg.get("robust_icp_max_target_points", 20000)
        )
        source_points = self._uniform_subsample_np(
            np.asarray(source_points, dtype=np.float64), max_source_points
        )
        target_points = self._uniform_subsample_np(
            np.asarray(target_points, dtype=np.float64), max_target_points
        )
        if source_points.shape[0] == 0 or target_points.shape[0] == 0:
            self._last_lidar_icp_unavailable_reason = "robust_icp_empty_cloud"
            return None

        initial_threshold = max(
            1e-3,
            float(
                training_cfg.get(
                    "robust_icp_initial_threshold",
                    training_cfg.get("lidar_icp_max_correspondence_distance", 1.2),
                )
            ),
        )
        if self._robust_icp_model_sse is None:
            self._robust_icp_model_sse = initial_threshold * initial_threshold
            self._robust_icp_model_samples = 1
        fixed_threshold = training_cfg.get("robust_icp_fixed_threshold", None)
        if fixed_threshold is None:
            threshold = np.sqrt(
                self._robust_icp_model_sse
                / max(int(self._robust_icp_model_samples), 1)
            )
        else:
            threshold = float(fixed_threshold)
        threshold = float(
            np.clip(
                threshold,
                float(training_cfg.get("robust_icp_min_threshold", 0.2)),
                float(training_cfg.get("robust_icp_max_threshold", 2.0)),
            )
        )
        self._last_robust_icp_threshold = threshold
        kernel_scale = max(
            1e-4,
            float(training_cfg.get("robust_icp_kernel_scale", threshold)),
        )
        max_iterations = max(
            1, int(training_cfg.get("robust_icp_max_iterations", 12))
        )
        convergence = max(
            0.0, float(training_cfg.get("robust_icp_convergence", 1e-4))
        )
        damping = max(
            0.0, float(training_cfg.get("robust_icp_damping", 1e-6))
        )
        min_correspondences = max(
            3,
            int(
                training_cfg.get(
                    "robust_icp_min_correspondences",
                    training_cfg.get("lidar_icp_min_points", 120),
                )
            ),
        )

        target = o3d.geometry.PointCloud()
        target.points = o3d.utility.Vector3dVector(target_points)
        target_tree = o3d.geometry.KDTreeFlann(target)
        try:
            from scipy.spatial import cKDTree

            scipy_target_tree = cKDTree(target_points)
        except ImportError:
            # Open3D remains the mandatory dependency for this frontend; use
            # its KD tree when SciPy is absent rather than disabling robust ICP.
            scipy_target_tree = None
        transform = np.asarray(initial_transform, dtype=np.float64).copy()
        current_source = (
            transform[:3, :3] @ source_points.T
        ).T + transform[:3, 3][None, :]
        residual_sq = None
        correspondence_count = 0

        for _ in range(max_iterations):
            if scipy_target_tree is not None:
                distances, indices = scipy_target_tree.query(
                    current_source, k=1, distance_upper_bound=threshold
                )
                valid = np.isfinite(distances) & (indices < target_points.shape[0])
                source_corr = current_source[valid]
                target_corr = target_points[indices[valid]]
            else:
                source_corr = []
                target_corr = []
                for point in current_source:
                    k, indices, dist2 = target_tree.search_knn_vector_3d(point, 1)
                    if k >= 1 and float(dist2[0]) <= threshold * threshold:
                        source_corr.append(point)
                        target_corr.append(target_points[int(indices[0])])
                source_corr = np.asarray(source_corr, dtype=np.float64)
                target_corr = np.asarray(target_corr, dtype=np.float64)
            correspondence_count = int(source_corr.shape[0])
            if correspondence_count < min_correspondences:
                self._last_lidar_icp_unavailable_reason = (
                    "robust_icp_insufficient_correspondences:"
                    f"inliers={correspondence_count},min={min_correspondences},"
                    f"threshold={threshold:.3f}"
                )
                return None

            residual = source_corr - target_corr
            residual_sq = np.sum(residual * residual, axis=1)
            # Same Geman--McClure weight as KISS-ICP's Registration.cpp.
            weights = (kernel_scale * kernel_scale) / np.square(
                kernel_scale + residual_sq
            )
            skew_source = np.zeros((correspondence_count, 3, 3), dtype=np.float64)
            skew_source[:, 0, 1] = -source_corr[:, 2]
            skew_source[:, 0, 2] = source_corr[:, 1]
            skew_source[:, 1, 0] = source_corr[:, 2]
            skew_source[:, 1, 2] = -source_corr[:, 0]
            skew_source[:, 2, 0] = -source_corr[:, 1]
            skew_source[:, 2, 1] = source_corr[:, 0]
            jacobian = np.zeros((correspondence_count, 3, 6), dtype=np.float64)
            jacobian[:, :, 0:3] = np.eye(3, dtype=np.float64)
            jacobian[:, :, 3:6] = -skew_source
            H = np.einsum("n,nij,nik->jk", weights, jacobian, jacobian)
            gradient = np.einsum("n,nij,ni->j", weights, jacobian, residual)
            try:
                dx = np.linalg.solve(
                    H + np.eye(6, dtype=np.float64) * damping, -gradient
                )
            except np.linalg.LinAlgError:
                self._last_lidar_icp_unavailable_reason = "robust_icp_singular_system"
                return None
            increment = np.eye(4, dtype=np.float64)
            increment[:3, :3] = self._so3_exp_np(dx[3:6])
            increment[:3, 3] = dx[0:3]
            transform = increment @ transform
            current_source = (
                increment[:3, :3] @ current_source.T
            ).T + increment[:3, 3][None, :]
            if float(np.linalg.norm(dx)) < convergence:
                break

        self._last_lidar_icp_inliers = int(correspondence_count)
        self._last_lidar_icp_fitness = float(
            correspondence_count / max(int(source_points.shape[0]), 1)
        )
        self._last_lidar_icp_rmse = float(
            np.sqrt(np.mean(residual_sq)) if residual_sq is not None else float("inf")
        )
        min_fitness = float(training_cfg.get("lidar_icp_min_fitness", 0.08))
        if self._last_lidar_icp_fitness < min_fitness:
            self._last_lidar_icp_unavailable_reason = (
                "robust_icp_fitness_below_threshold:"
                f"fitness={self._last_lidar_icp_fitness:.4f},"
                f"threshold={min_fitness:.4f},"
                f"inliers={self._last_lidar_icp_inliers},"
                f"rmse={self._last_lidar_icp_rmse:.4f}"
            )
            return None

        # KISS-ICP adapts the next correspondence threshold from the motion
        # model deviation, rather than from the current scan residual alone.
        deviation = np.linalg.inv(initial_transform) @ transform
        deviation_angle = self._rotation_angle_np(deviation)
        max_range = float(
            training_cfg.get(
                "robust_icp_max_range",
                self.config["Dataset"].get("lidar_depth_max", 80.0),
            )
        )
        model_error = float(np.linalg.norm(deviation[:3, 3])) + 2.0 * max_range * np.sin(
            0.5 * deviation_angle
        )
        min_motion = float(training_cfg.get("robust_icp_min_motion_th", 0.1))
        if fixed_threshold is None and model_error > min_motion:
            self._robust_icp_model_sse += model_error * model_error
            self._robust_icp_model_samples += 1
        return transform

    @timed_stage("tracking_frame_icp")
    def _estimate_lidar_icp_delta(self, prev, viewpoint, init_delta=None, bootstrap=None):
        try:
            import open3d as o3d
        except ImportError:
            self._last_lidar_icp_unavailable_reason = "open3d_import_failed"
            return None

        source_points = self._get_lidar_icp_points_for_frame(viewpoint, prefer_cache=False)
        target_points = self._get_lidar_icp_points_for_frame(prev, prefer_cache=True)
        min_points = self.config["Training"].get("lidar_icp_min_points", 120)
        self._last_lidar_icp_unavailable_reason = ""
        self._last_lidar_icp_fitness = 0.0
        self._last_lidar_icp_rmse = 0.0
        self._last_lidar_icp_inliers = 0
        self._last_lidar_icp_source_points_before_voxel = (
            0 if source_points is None else int(source_points.shape[0])
        )
        self._last_lidar_icp_target_points_before_voxel = (
            0 if target_points is None else int(target_points.shape[0])
        )
        self._last_lidar_icp_source_points_after_voxel = 0
        self._last_lidar_icp_target_points_after_voxel = 0
        if (
            source_points is None
            or target_points is None
            or source_points.shape[0] < min_points
            or target_points.shape[0] < min_points
        ):
            self._last_lidar_icp_unavailable_reason = (
                "insufficient_points_before_voxel:"
                f"source={self._last_lidar_icp_source_points_before_voxel},"
                f"target={self._last_lidar_icp_target_points_before_voxel},"
                f"min={int(min_points)}"
            )
            return None

        lidar_extrinsic = getattr(self.dataset, "lidar_extrinsic", None)
        icp_init_delta = None
        if init_delta is not None:
            init_delta = np.asarray(init_delta, dtype=np.float64)
            if lidar_extrinsic is not None:
                T_c_l = np.asarray(lidar_extrinsic, dtype=np.float64)
                T_l_c = np.linalg.inv(T_c_l)
                icp_init_delta = T_l_c @ init_delta @ T_c_l
            else:
                icp_init_delta = init_delta

        voxel_size = self.config["Training"].get("lidar_icp_voxel_size", 0.4)
        source = o3d.geometry.PointCloud()
        target = o3d.geometry.PointCloud()
        source.points = o3d.utility.Vector3dVector(source_points)
        target.points = o3d.utility.Vector3dVector(target_points)
        if voxel_size > 0:
            source = source.voxel_down_sample(voxel_size)
            target = target.voxel_down_sample(voxel_size)

        self._last_lidar_icp_source_points_after_voxel = int(len(source.points))
        self._last_lidar_icp_target_points_after_voxel = int(len(target.points))

        if len(source.points) < min_points or len(target.points) < min_points:
            self._last_lidar_icp_unavailable_reason = (
                "insufficient_points_after_voxel:"
                f"source={self._last_lidar_icp_source_points_after_voxel},"
                f"target={self._last_lidar_icp_target_points_after_voxel},"
                f"min={int(min_points)}"
            )
            return None

        lidar_delta = None
        if bootstrap is not None:
            lidar_delta = bootstrap.register(
                o3d, source, target,
                np.eye(4) if lidar_extrinsic is None else lidar_extrinsic,
            )
            if lidar_delta is not None:
                self._last_lidar_icp_fitness = bootstrap.diag["fitness"]
                self._last_lidar_icp_rmse = bootstrap.diag["rmse_m"]
                self._last_lidar_icp_inliers = bootstrap.diag["inliers"]

        if lidar_delta is None:
            lidar_delta = self._estimate_robust_icp_transform(
                o3d,
                np.asarray(source.points, dtype=np.float64),
                np.asarray(target.points, dtype=np.float64),
                np.eye(4, dtype=np.float64)
                if icp_init_delta is None
                else icp_init_delta,
            )
            if lidar_delta is None:
                return None
        if lidar_extrinsic is not None:
            T_c_l = np.asarray(lidar_extrinsic, dtype=np.float64)
            T_l_c = np.linalg.inv(T_c_l)
            camera_delta = T_c_l @ lidar_delta @ T_l_c
        else:
            camera_delta = lidar_delta
        return camera_delta

    def _build_pose_from_prev_delta(self, prev_T_w_c, delta_prev_cur):
        if delta_prev_cur is None:
            return None
        return np.asarray(prev_T_w_c, dtype=np.float64) @ np.asarray(
            delta_prev_cur, dtype=np.float64
        )

    def _delta_rotation_deg(self, delta):
        if delta is None:
            return 0.0
        return float(np.rad2deg(self._rotation_angle_np(np.asarray(delta, dtype=np.float64))))

    def _delta_translation_norm(self, delta):
        if delta is None:
            return 0.0
        delta = np.asarray(delta, dtype=np.float64)
        return float(np.linalg.norm(delta[:3, 3]))

    @timed_stage("tracking_pose_init_other")
    def _initialize_pose_from_lidar_icp(self, prev, viewpoint, init_delta=None):
        from main.lio.lio_submap import accept_observation
        if self.config["Training"].get("lio_tracking_keyframe_interval", 0):
            from main.lio.lio_keyframe_schedule import accept_observation
        from main.lio.lidar_bootstrap import valid_transform
        viewpoint.lio_registration_quality = None
        if init_delta is not None and not valid_transform(np.asarray(init_delta)):
            return False
        training_cfg = self.config["Training"]
        from main.lio.lio_rotation_budget import registration_active as budget_registration_active
        if budget_registration_active(self, viewpoint.uid):
            # During LIO the frame fallback must pass through the active
            # rotation budget. Startup bootstrap has no live budget.
            delta = self._estimate_lidar_icp_delta(prev, viewpoint, init_delta=init_delta)
            if delta is None:
                return False
            self._set_lio_observation_stats_from_lidar_icp()
            obs = self._camera_to_T_w_c_np(prev) @ np.asarray(delta, dtype=np.float64)
            pred = np.array(self.lio_state["T_w_c"], copy=True)
            if not self._lio_eskf_update(viewpoint, pred, obs):
                return False
            accept_observation(self, viewpoint, "frame_to_frame_icp", obs)
            return True
        icp_init_delta = None if init_delta is None else np.array(init_delta, dtype=np.float64)
        bootstrap = None
        bootstrap_active = False
        if (training_cfg.get("use_lidar_motion_bootstrap", False)
                and not self.initialized and self.lio_state is None):
            from main.lio.lidar_bootstrap import LidarMotionBootstrap, frame_dt

            bootstrap = getattr(self, "_lidar_motion_bootstrap", None)
            if bootstrap is None:
                bootstrap = self._lidar_motion_bootstrap = LidarMotionBootstrap(training_cfg)
            dt = frame_dt(self.dataset, int(prev.uid), int(viewpoint.uid),
                          training_cfg.get("raw_imu_fallback_dt", .1))
            imu_samples = self._lio_get_imu_samples(int(prev.uid), int(viewpoint.uid))
            cam_from_imu = getattr(self.dataset, "oxts_cam_from_imu", None)
            bootstrap_active = bootstrap.begin(
                prev.uid, viewpoint.uid, dt, imu_samples,
                None if cam_from_imu is None else np.asarray(cam_from_imu)[:3, 3],
            )
            if bootstrap_active:
                icp_init_delta = bootstrap.seed
        delta_prev_cur = self._estimate_lidar_icp_delta(
            prev, viewpoint, init_delta=icp_init_delta,
            bootstrap=bootstrap if bootstrap_active else None,
        )
        if delta_prev_cur is None:
            if bootstrap is not None:
                import json

                bootstrap.reject("no_usable_pose")
                if training_cfg.get("lidar_bootstrap_debug", True):
                    Log("LidarBootstrap " + json.dumps(bootstrap.diag), tag="Frontend")
            return False

        prev_w2c = getWorld2View2(prev.R, prev.T).detach().cpu().numpy()
        cur_w2c = np.linalg.inv(delta_prev_cur).astype(np.float32) @ prev_w2c
        cur_w2c = torch.from_numpy(cur_w2c).to(device=self.device, dtype=torch.float32)
        updated = viewpoint.update_RT(cur_w2c[:3, :3], cur_w2c[:3, 3])
        if updated is False and bootstrap is None:
            return False
        if bootstrap is not None:
            import json

            if updated is False:
                bootstrap.reject("camera_pose_rejected")
            else:
                bootstrap.commit(delta_prev_cur)
            bootstrap.diag["fallback_used"] = not bootstrap.diag.get("accepted", False)
            if training_cfg.get("lidar_bootstrap_debug", True):
                Log("LidarBootstrap " + json.dumps(bootstrap.diag), tag="Frontend")
            if updated is False:
                return False
        source = "bootstrap" if bootstrap is not None and bootstrap.diag.get("accepted", False) else "frame_to_frame_icp"
        accept_observation(self, viewpoint, source,
                           np.linalg.inv(prev_w2c.astype(np.float64)) @ np.asarray(delta_prev_cur),
                           metric_translation=True)
        viewpoint.lidar_icp_prior_w2c = cur_w2c.detach().clone()
        return True
