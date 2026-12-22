import cv2
import numpy as np
import torch

from gaussian_splatting.gaussian_renderer import render
from gui import gui_utils
from main.runtime.frontend_latency_diagnostics import (
    latency_operation,
    latency_phase,
    latency_count,
    latency_metadata,
)
from tracking.gaussian_tracking_rotation import tracking_rotation_scope
from main.runtime.stage_timing import stage, timed_stage
from tracking.tracking_convergence_diagnostics import start_probe
from tracking.tracking_depth_cache import tracking_depth_scope
from tracking.tracking_lidar_validation import camera_w2c
from utils.logging_utils import Log
from utils.multiprocessing_utils import clone_obj, move_obj_to_device, inference_subset
from utils.pose_utils import SE3_exp, update_pose
from utils.slam_utils import get_loss_tracking, get_median_depth


class VisualTrackingMixin:
    """Gaussian pose refinement, tracking subsets and visual rotation fallback."""

    def _viewpoint_gray_uint8(self, viewpoint):
        gray_cache = getattr(viewpoint, "gray_image_uint8", None)
        if gray_cache is not None:
            if isinstance(gray_cache, torch.Tensor):
                gray_cache = gray_cache.detach().cpu().numpy()
            else:
                gray_cache = np.asarray(gray_cache)
            if gray_cache.ndim == 3:
                gray_cache = gray_cache[0]
            if gray_cache.dtype != np.uint8:
                gray_cache = np.clip(gray_cache, 0.0, 255.0).astype(np.uint8)
            return gray_cache
        image = getattr(viewpoint, "original_image", None)
        if image is None:
            return None
        if isinstance(image, torch.Tensor):
            image_np = image.detach().cpu().numpy()
            if image_np.ndim == 3:
                image_np = np.transpose(image_np, (1, 2, 0))
        else:
            image_np = np.asarray(image)
        if image_np.ndim == 2:
            gray = image_np
        else:
            if image_np.shape[2] == 1:
                gray = image_np[..., 0]
            else:
                gray = cv2.cvtColor(
                    np.clip(image_np * 255.0, 0.0, 255.0).astype(np.uint8),
                    cv2.COLOR_RGB2GRAY,
                )
                return gray
        if gray.dtype != np.uint8:
            gray = np.clip(gray * 255.0, 0.0, 255.0).astype(np.uint8)
        return gray

    def _viewpoint_dynamic_mask_numpy(self, viewpoint):
        if not self.config["Training"].get("visual_feature_pose_exclude_dynamic", True):
            return None
        dynamic_mask = getattr(viewpoint, "dynamic_image_mask", None)
        if dynamic_mask is None:
            dynamic_mask = getattr(viewpoint, "dynamic_init_image_mask", None)
        if dynamic_mask is None:
            return None
        if isinstance(dynamic_mask, torch.Tensor):
            dynamic_mask = dynamic_mask.detach().cpu().numpy()
        else:
            dynamic_mask = np.asarray(dynamic_mask)
        if dynamic_mask.ndim == 3:
            dynamic_mask = dynamic_mask[0]
        return dynamic_mask.astype(bool, copy=False)

    def _visual_feature_debug_enabled(self):
        training_cfg = self.config["Training"]
        return bool(
            training_cfg.get("visual_feature_pose_debug_log", False)
            or training_cfg.get("lio_debug", False)
        )

    def _log_visual_feature_debug(self, viewpoint, status, detail=""):
        if not self._visual_feature_debug_enabled():
            return
        frame_id = int(getattr(viewpoint, "uid", -1))
        status_key = f"{status}|{detail}"
        if (
            frame_id == self._last_visual_feature_debug_frame
            and status_key == self._last_visual_feature_debug_status
        ):
            return
        message = f"Visual feature delta {status}: frame={frame_id}"
        if detail:
            message += f", {detail}"
        Log(message, tag="Frontend")
        self._last_visual_feature_debug_frame = frame_id
        self._last_visual_feature_debug_status = status_key

    @timed_stage("tracking_features")
    def _estimate_visual_feature_delta(self, prev, viewpoint):
        training_cfg = self.config["Training"]
        prev_gray = self._viewpoint_gray_uint8(prev)
        cur_gray = self._viewpoint_gray_uint8(viewpoint)
        if prev_gray is None or cur_gray is None:
            self._log_visual_feature_debug(viewpoint, "unavailable", "gray_image_missing")
            return None

        orb = cv2.ORB_create(
            nfeatures=int(training_cfg.get("visual_feature_pose_orb_nfeatures", 1200)),
            fastThreshold=int(
                training_cfg.get("visual_feature_pose_orb_fast_threshold", 12)
            ),
        )
        prev_kp, prev_desc = orb.detectAndCompute(prev_gray, None)
        cur_kp, cur_desc = orb.detectAndCompute(cur_gray, None)
        if prev_desc is None or cur_desc is None or len(prev_kp) == 0 or len(cur_kp) == 0:
            self._log_visual_feature_debug(
                viewpoint,
                "unavailable",
                f"no_orb_descriptors prev_kp={len(prev_kp) if prev_kp is not None else 0}, "
                f"cur_kp={len(cur_kp) if cur_kp is not None else 0}",
            )
            return None

        matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
        matches_knn = matcher.knnMatch(prev_desc, cur_desc, k=2)
        ratio = float(training_cfg.get("visual_feature_pose_match_ratio", 0.75))
        matches = []
        for pair in matches_knn:
            if len(pair) < 2:
                continue
            m, n = pair
            if m.distance < ratio * n.distance:
                matches.append(m)
        min_matches = int(training_cfg.get("visual_feature_pose_min_matches", 40))
        if len(matches) < min_matches:
            self._log_visual_feature_debug(
                viewpoint,
                "unavailable",
                f"matches_too_few matches={len(matches)}, min_matches={min_matches}",
            )
            return None

        prev_dynamic = self._viewpoint_dynamic_mask_numpy(prev)
        cur_dynamic = self._viewpoint_dynamic_mask_numpy(viewpoint)

        prev_points = []
        cur_points = []
        for match in matches:
            u_prev, v_prev = prev_kp[match.queryIdx].pt
            u_cur, v_cur = cur_kp[match.trainIdx].pt
            ui_prev = int(round(u_prev))
            vi_prev = int(round(v_prev))
            ui_cur = int(round(u_cur))
            vi_cur = int(round(v_cur))
            if (
                ui_prev < 0
                or vi_prev < 0
                or ui_prev >= prev.image_width
                or vi_prev >= prev.image_height
                or ui_cur < 0
                or vi_cur < 0
                or ui_cur >= viewpoint.image_width
                or vi_cur >= viewpoint.image_height
            ):
                continue
            if prev_dynamic is not None and prev_dynamic[vi_prev, ui_prev]:
                continue
            if cur_dynamic is not None and cur_dynamic[vi_cur, ui_cur]:
                continue
            prev_points.append([u_prev, v_prev])
            cur_points.append([u_cur, v_cur])

        min_inliers = int(
            training_cfg.get(
                "visual_feature_pose_min_inliers",
                training_cfg.get("visual_feature_pose_min_depth_matches", 24),
            )
        )
        if len(prev_points) < min_inliers:
            self._log_visual_feature_debug(
                viewpoint,
                "unavailable",
                f"filtered_points_too_few points={len(prev_points)}, min_inliers={min_inliers}",
            )
            return None

        prev_points = np.asarray(prev_points, dtype=np.float32)
        cur_points = np.asarray(cur_points, dtype=np.float32)
        camera_matrix = np.array(
            [
                [float(viewpoint.fx), 0.0, float(viewpoint.cx)],
                [0.0, float(viewpoint.fy), float(viewpoint.cy)],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float32,
        )
        essential, inlier_mask = cv2.findEssentialMat(
            prev_points,
            cur_points,
            camera_matrix,
            method=cv2.RANSAC,
            prob=float(
                training_cfg.get("visual_feature_pose_pnp_confidence", 0.999)
            ),
            threshold=float(
                training_cfg.get("visual_feature_pose_pnp_reproj_error", 3.0)
            ),
            maxIters=int(
                training_cfg.get("visual_feature_pose_pnp_iterations", 100)
            ),
        )
        if essential is None or inlier_mask is None:
            self._log_visual_feature_debug(
                viewpoint,
                "unavailable",
                f"essential_failed points={len(prev_points)}",
            )
            return None
        if essential.ndim == 2 and essential.shape == (3, 3):
            essential_candidates = [essential]
        else:
            essential_candidates = [
                essential[:, i : i + 3]
                for i in range(0, essential.shape[1], 3)
                if essential[:, i : i + 3].shape == (3, 3)
            ]
        best_inliers = -1
        best_pose = None
        for essential_candidate in essential_candidates:
            recovered, rot_prev_to_cur, trans_prev_to_cur, pose_mask = cv2.recoverPose(
                essential_candidate,
                prev_points,
                cur_points,
                camera_matrix,
            )
            if not recovered or pose_mask is None:
                continue
            num_inliers = int((pose_mask.ravel() > 0).sum())
            if num_inliers < min_inliers or num_inliers <= best_inliers:
                continue
            best_inliers = num_inliers
            best_pose = (rot_prev_to_cur, trans_prev_to_cur.reshape(3))
        if best_pose is None:
            self._log_visual_feature_debug(
                viewpoint,
                "unavailable",
                f"recover_pose_failed min_inliers={min_inliers}",
            )
            return None

        rot_prev_to_cur, trans_prev_to_cur = best_pose
        prev_to_cur = np.eye(4, dtype=np.float64)
        prev_to_cur[:3, :3] = rot_prev_to_cur
        if training_cfg.get("visual_feature_pose_use_translation", False):
            translation_scale = float(
                training_cfg.get("visual_feature_pose_translation_scale", 1.0)
            )
            prev_to_cur[:3, 3] = trans_prev_to_cur * translation_scale
        else:
            prev_to_cur[:3, 3] = 0.0
        visual_delta = np.linalg.inv(prev_to_cur).astype(np.float32)
        self._log_visual_feature_debug(
            viewpoint,
            "ready",
            f"matches={len(matches)}, filtered_points={len(prev_points)}, "
            f"inliers={best_inliers}, rot={self._delta_rotation_deg(visual_delta):.3f}deg",
        )
        return visual_delta

    def _build_visual_rotation_fallback_delta(
        self,
        prev,
        viewpoint,
        base_translation_delta_prev_cur,
    ):
        visual_delta_prev_cur = self._estimate_visual_feature_delta(prev, viewpoint)
        if visual_delta_prev_cur is None:
            return None
        fallback_delta = np.asarray(visual_delta_prev_cur, dtype=np.float64).copy()
        if base_translation_delta_prev_cur is not None:
            fallback_delta[:3, 3] = np.asarray(
                base_translation_delta_prev_cur, dtype=np.float64
            )[:3, 3]
        return fallback_delta.astype(np.float32)

    def _current_w2c_with_delta(self, viewpoint):
        tau = torch.cat(
            [
                viewpoint.cam_trans_delta.reshape(-1),
                viewpoint.cam_rot_delta.reshape(-1),
            ],
            dim=0,
        )
        base_w2c = torch.eye(4, device=self.device, dtype=viewpoint.R.dtype)
        base_w2c[:3, :3] = viewpoint.R
        base_w2c[:3, 3] = viewpoint.T
        return SE3_exp(tau) @ base_w2c

    def _lidar_icp_tracking_prior_loss(self, viewpoint):
        training_cfg = self.config["Training"]
        guard = getattr(viewpoint, "_tracking_pose_guard", None)
        prior_w2c = (getattr(viewpoint, "lidar_icp_prior_w2c", None)
                     if training_cfg.get("use_lidar_icp_tracking_prior", False) else None)
        if prior_w2c is None and guard is None:
            return None
        cur_w2c = self._current_w2c_with_delta(viewpoint)
        loss = None if guard is None else guard.loss(cur_w2c)
        if prior_w2c is None:
            return loss
        prior_w2c = prior_w2c.to(device=cur_w2c.device, dtype=cur_w2c.dtype)
        mode = str(training_cfg.get("lidar_icp_tracking_prior_mode", "se3")).lower()

        loss = cur_w2c.new_tensor(0.0) if loss is None else loss
        if mode in ("se3", "rotation", "rot"):
            rot_rel = cur_w2c[:3, :3] @ prior_w2c[:3, :3].transpose(0, 1)
            identity = torch.eye(3, device=cur_w2c.device, dtype=cur_w2c.dtype)
            rot_loss = torch.mean((rot_rel - identity) ** 2)
            loss = loss + float(
                training_cfg.get("lidar_icp_tracking_prior_rot_weight", 0.05)
            ) * rot_loss

        if mode in ("se3", "translation", "trans"):
            # w2c translation is -R @ camera_center, not a world position.
            # Comparing camera centers avoids penalizing an in-place rotation
            # increasingly strongly as the camera moves from the world origin.
            cur_center = -(cur_w2c[:3, :3].transpose(0, 1) @ cur_w2c[:3, 3])
            prior_center = -(prior_w2c[:3, :3].transpose(0, 1) @ prior_w2c[:3, 3])
            trans_loss = torch.mean((cur_center - prior_center) ** 2)
            loss = loss + float(
                training_cfg.get("lidar_icp_tracking_prior_trans_weight", 0.01)
            ) * trans_loss

        return loss

    @staticmethod
    def _restore_tracking_pose(viewpoint, initial_R, initial_T, initial_exposure):
        from tracking.gaussian_tracking_rotation import active, restore_pose
        if active(viewpoint):
            if not restore_pose(viewpoint, initial_R, initial_T):
                raise RuntimeError('Tracking rollback violates fixed rotation')
        else:
            viewpoint.update_RT(initial_R.clone(), initial_T.clone())
        if initial_exposure is not None:
            with torch.no_grad():
                viewpoint.exposure_a.copy_(initial_exposure[0])
                viewpoint.exposure_b.copy_(initial_exposure[1])
                viewpoint.cam_rot_delta.zero_()
                viewpoint.cam_trans_delta.zero_()

    @timed_stage("tracking_lidar_validation")
    def _finish_tracking_lidar_validation(
        self, viewpoint, snapshot, unavailable_reason, initial_w2c,
        initial_R, initial_T, initial_exposure,
    ):
        candidate_w2c = camera_w2c(viewpoint)
        if (
            unavailable_reason != "render_failed"
            and np.isfinite(candidate_w2c).all()
            and np.allclose(candidate_w2c, initial_w2c, rtol=0.0, atol=1e-7)
        ):
            result = {"accepted": True, "reason": "unchanged", "before": None, "after": None}
        else:
            result = self._tracking_lidar_validator.check(
                snapshot, candidate_w2c, unavailable_reason
            )
        self._last_tracking_lidar_validation = result
        if not result["accepted"]:
            self._restore_tracking_pose(viewpoint, initial_R, initial_T, initial_exposure)
        if self.config["Training"].get("gaussian_tracking_lidar_validation_debug", True):
            Log(
                "Gaussian tracking LiDAR validation: "
                f"frame={int(viewpoint.uid)}, accepted={result['accepted']}, "
                f"reason={result['reason']}, "
                f"history={snapshot.history_ids if snapshot is not None else ()}, "
                f"before={result['before']}, after={result['after']}",
                tag="Frontend",
            )
        return result["accepted"]

    def _empty_tracking_render_package(self, viewpoint):
        ref_kf_idx = self._tracking_keyframe_reference_idx()
        visibility = self.occ_aware_visibility.get(ref_kf_idx, None)
        count = int(visibility.numel()) if visibility is not None else 0
        shape = (1, viewpoint.image_height, viewpoint.image_width)
        return {
            "render": torch.zeros((3, *shape[1:]), device=self.device),
            "depth": torch.zeros(shape, device=self.device),
            "opacity": torch.zeros(shape, device=self.device),
            "n_touched": torch.zeros(count, dtype=torch.int32, device=self.device),
            "visibility_filter": torch.zeros(count, dtype=torch.bool, device=self.device),
            "render_failed": True,
        }

    @timed_stage("tracking_other")
    @tracking_rotation_scope
    @tracking_depth_scope
    def tracking(self, cur_frame_idx, viewpoint):
        if self.config["Training"].get("lio_tracking_keyframe_interval", 0):
            from main.lio.lio_keyframe_schedule import begin
            begin(self, viewpoint)
        prev = self.cameras[cur_frame_idx - self.use_every_n_frames]
        # The first diagnostic/render prepares this frame's frozen subset. Every
        # following tracking iteration reuses it until the map/reference changes.
        self._tracking_render_frame_cache = None
        self._last_tracking_lidar_validation = None
        self._last_lio_scan_gap_deg = float("nan")
        tracking_keyframe_only = bool(
            self.config["Training"].get("gaussian_tracking_keyframe_only", False)
        )
        viewpoint.update_RT(prev.R, prev.T)
        viewpoint.lidar_icp_prior_w2c = None
        from main.lio.lio_feedback import complete_initialization
        # Bootstrap from consecutive LiDAR scans until the initial map exists.
        used_lio_frontend_pose = bool(self.initialized)
        if used_lio_frontend_pose:
            self._initialize_pose_from_lio(prev, viewpoint)
        else:
            self._initialize_pose_from_lidar_icp(prev, viewpoint)
        if self.config["Training"].get("use_lio_nhc", False) and used_lio_frontend_pose:
            from main.lio.lio_nhc import apply as apply_nhc
            with stage(self, "tracking_nhc", synchronize=False):
                apply_nhc(self, viewpoint, used_lio_frontend_pose)
        if self.config["Training"].get("use_lio_direct_rotation_budget", False) and used_lio_frontend_pose:
            from main.lio.lio_rotation_budget import capture_registration
            capture_registration(self, viewpoint)
        if (used_lio_frontend_pose
                and self.config["Training"].get("use_lio_motion_diagnostics", False)):
            state = getattr(self, "lio_state", None)
            lio_pose = self._camera_to_T_w_c_np(viewpoint)
            if state is not None and int(state.get("last_uid", -1)) == int(viewpoint.uid):
                lio_pose = np.eye(4, dtype=np.float64)
                lio_pose[:3, :3], lio_pose[:3, 3] = state["R_w_c"], state["p_w_c"]
            self._observe_lio_motion_diagnostic(viewpoint, "final_lio", lio_pose, state=state)
        complete_initialization(self, viewpoint, used_lio_frontend_pose)
        tracking_init_R = viewpoint.R.clone()
        tracking_init_T = viewpoint.T.clone()
        tracking_init_w2c = self._pose_to_w2c_np(viewpoint)
        if self.config["Training"].get("lio_tracking_keyframe_interval", 0):
            from main.lio.lio_keyframe_schedule import bind_initial_seed
            bind_initial_seed(self, viewpoint, tracking_init_w2c)
        prev_w2c = self._pose_to_w2c_np(prev)
        tracking_init_delta_prev_cur = prev_w2c @ np.linalg.inv(tracking_init_w2c)

        training_cfg = self.config["Training"]
        from tracking.gaussian_tracking_rotation import begin as begin_fixed_rotation
        fixed_tracking_rotation = begin_fixed_rotation(self, viewpoint, used_lio_frontend_pose)
        from tracking.tracking_pose_guard import TrackingPoseGuard
        tracking_pose_guard = TrackingPoseGuard.begin(self, prev, viewpoint, used_lio_frontend_pose)
        skip_gaussian_tracking = False
        effective_tracking_itr_num = int(self.tracking_itr_num)
        render_pkg = None
        low_fitness_no_tracking_threshold = float(
            training_cfg.get("low_fitness_no_tracking_threshold", 0.5)
        )
        from main.lio.lio_plane_diagnostics import downstream_fitness_threshold
        low_fitness_no_tracking_threshold = downstream_fitness_threshold(
            self, viewpoint.uid, low_fitness_no_tracking_threshold
        )
        low_fitness_no_tracking_cooldown = int(
            training_cfg.get("low_fitness_no_tracking_cooldown", 0)
        )
        max_scan_gap_no_tracking_deg = float(
            training_cfg.get("gaussian_tracking_skip_scan_gap_deg", 0.0)
        )
        if (
            used_lio_frontend_pose
            and training_cfg.get("low_fitness_no_tracking", False)
            and float(self._last_lio_icp_fitness) < low_fitness_no_tracking_threshold
            and (
                int(viewpoint.uid) - int(self._last_low_fitness_no_tracking_frame)
                >= low_fitness_no_tracking_cooldown
            )
        ):
            skip_gaussian_tracking = True
            self._last_low_fitness_no_tracking_frame = int(viewpoint.uid)
            if training_cfg.get("lio_debug", True):
                Log(
                    "Skipping Gaussian tracking due to low LIO fitness: "
                    f"frame={int(viewpoint.uid)}, "
                    f"fitness={float(self._last_lio_icp_fitness):.4f}, "
                    f"threshold={low_fitness_no_tracking_threshold:.4f}, "
                    f"cooldown={low_fitness_no_tracking_cooldown}",
                    tag="Frontend",
                )
        elif (
            used_lio_frontend_pose
            and training_cfg.get("use_tracking_itr_num_fitness_scale", False)
        ):
            tracking_fitness = float(np.clip(self._last_lio_icp_fitness, 0.0, 1.0))
            min_tracking_itr_num = int(
                training_cfg.get("tracking_itr_num_min_scaled", 1)
            )
            scaled_tracking_itr_num = int(
                np.floor(float(self.tracking_itr_num) * tracking_fitness)
            )
            effective_tracking_itr_num = max(
                min_tracking_itr_num,
                min(int(self.tracking_itr_num), scaled_tracking_itr_num),
            )
            if training_cfg.get("lio_debug", True):
                Log(
                    "Scaled Gaussian tracking iterations by LIO fitness: "
                    f"frame={int(viewpoint.uid)}, "
                    f"base_iters={int(self.tracking_itr_num)}, "
                    f"fitness={tracking_fitness:.4f}, "
                    f"effective_iters={int(effective_tracking_itr_num)}, "
                    f"min_iters={int(min_tracking_itr_num)}",
                    tag="Frontend",
                )

        if (
            used_lio_frontend_pose
            and max_scan_gap_no_tracking_deg > 0.0
            and np.isfinite(self._last_lio_scan_gap_deg)
            and float(self._last_lio_scan_gap_deg) > max_scan_gap_no_tracking_deg
        ):
            skip_gaussian_tracking = True
            if training_cfg.get("lio_debug", True):
                Log(
                    "Skipping Gaussian tracking due to large scan-to-map rotation gap: "
                    f"frame={int(viewpoint.uid)}, "
                    f"scan_gap={float(self._last_lio_scan_gap_deg):.3f}deg, "
                    f"threshold={max_scan_gap_no_tracking_deg:.3f}deg",
                    tag="Frontend",
                )
        keyframe_ref_idx = self._tracking_keyframe_reference_idx()
        lio_schedule_ready = False
        if training_cfg.get("lio_tracking_keyframe_interval", 0):
            from main.lio.lio_keyframe_schedule import prepare
            lio_schedule_ready = prepare(self, prev, viewpoint,
                using_lio=used_lio_frontend_pose, initial_w2c=tracking_init_w2c,
                reference=keyframe_ref_idx)
            tracking_keyframe_only = tracking_keyframe_only or lio_schedule_ready
        keyframe_only_ready = (
            tracking_keyframe_only
            and keyframe_ref_idx is not None
            and hasattr(self, "median_depth")
        )
        if keyframe_only_ready:
            if self.requested_keyframe > 0:
                skip_gaussian_tracking = True
                if training_cfg.get("lio_debug", True):
                    Log(
                        "Skipping Gaussian tracking while waiting for backend keyframe sync: "
                        f"frame={int(viewpoint.uid)}, "
                        f"pending={int(self.requested_keyframe)}",
                        tag="Frontend",
                    )
            else:
                if lio_schedule_ready:
                    # Preview has no backward consumer. A true candidate gets
                    # a fresh differentiable render in its original loop.
                    with torch.no_grad():
                        render_pkg = self._render_tracking_viewpoint(viewpoint)
                    if render_pkg is None:
                        render_pkg = self._empty_tracking_render_package(viewpoint)
                    _, create_kf = self._evaluate_keyframe_candidate(
                        cur_frame_idx, render_pkg, last_keyframe_idx=keyframe_ref_idx,
                        schedule_precheck=True)
                    from main.lio.lio_keyframe_schedule import skip_photo
                    skip_candidate_tracking = skip_photo(viewpoint, create_kf)
                else:
                    render_pkg = self._render_tracking_viewpoint(viewpoint)
                    _, create_kf = self._evaluate_keyframe_candidate(
                        cur_frame_idx, render_pkg, last_keyframe_idx=keyframe_ref_idx)
                    skip_candidate_tracking = not create_kf
                if skip_candidate_tracking:
                    skip_gaussian_tracking = True
                    if training_cfg.get("lio_debug", True):
                        Log(
                            "Skipping Gaussian tracking on non-keyframe candidate: "
                            f"frame={int(viewpoint.uid)}",
                            tag="Frontend",
                        )
        elif tracking_keyframe_only and training_cfg.get("lio_debug", True):
            Log(
                "Gaussian keyframe-only tracking gate is not ready yet, falling back to normal tracking: "
                f"frame={int(viewpoint.uid)}",
                tag="Frontend",
            )

        opt_params = []
        if not fixed_tracking_rotation:
            opt_params.append(
                {
                    "params": [viewpoint.cam_rot_delta],
                    "lr": self.config["Training"]["lr"]["cam_rot_delta"],
                    "name": "rot_{}".format(viewpoint.uid),
                }
            )
        opt_params.append(
            {
                "params": [viewpoint.cam_trans_delta],
                "lr": self.config["Training"]["lr"]["cam_trans_delta"],
                "name": "trans_{}".format(viewpoint.uid),
            }
        )
        opt_params.append(
            {
                "params": [viewpoint.exposure_a],
                "lr": 0.01,
                "name": "exposure_a_{}".format(viewpoint.uid),
            }
        )
        opt_params.append(
            {
                "params": [viewpoint.exposure_b],
                "lr": 0.01,
                "name": "exposure_b_{}".format(viewpoint.uid),
            }
        )

        lidar_validation_active = (
            used_lio_frontend_pose
            and not skip_gaussian_tracking
            and tracking_init_w2c is not None
            and self._tracking_lidar_validator.enabled
        )
        lidar_validation_snapshot = None
        lidar_validation_reason = "disabled"
        lidar_validation_initial_w2c = None
        tracking_init_exposure = None
        if training_cfg.get("tracking_checkpoint_guard_enabled", False):
            tracking_init_exposure = (
                viewpoint.exposure_a.detach().clone(), viewpoint.exposure_b.detach().clone(),
            )
        if lidar_validation_active:
            with stage(self, "tracking_lidar_validation"):
                # Match the diagnostic/guard pose exactly. Keep tracking_init_w2c
                # unchanged for the existing LIO and rotation-limit paths.
                lidar_validation_initial_w2c = camera_w2c(viewpoint)
                tracking_init_exposure = (
                    viewpoint.exposure_a.detach().clone(),
                    viewpoint.exposure_b.detach().clone(),
                )
                history_poses = {
                    uid: self._camera_to_T_w_c_np(self.cameras[uid])
                    for uid in self._tracking_lidar_validator.scans
                    if uid < int(viewpoint.uid) and uid in self.cameras
                }
                lidar_validation_snapshot, lidar_validation_reason = self._tracking_lidar_validator.prepare(
                    viewpoint, lidar_validation_initial_w2c,
                    getattr(self.dataset, "lidar_extrinsic", None), history_poses,
                )

        pose_optimizer = None if skip_gaussian_tracking else torch.optim.Adam(opt_params)
        with stage(self, "tracking_convergence_diagnostics", synchronize=False):
            convergence_probe = start_probe(
                self, viewpoint, effective_tracking_itr_num, used_lio_frontend_pose,
                skipped=skip_gaussian_tracking,
                lidar_reference=(lidar_validation_snapshot, lidar_validation_reason) if lidar_validation_active else None,
            )
        tracking_completed_steps = 0
        tracking_stop_reason = "budget"
        tracking_rejection_reason = None
        if skip_gaussian_tracking:
            if render_pkg is None:
                render_pkg = self._render_tracking_viewpoint(viewpoint, remap_visibility=False)
            if render_pkg is None:
                ref_kf_idx = self._tracking_keyframe_reference_idx()
                num_points = 0
                if (
                    ref_kf_idx is not None
                    and ref_kf_idx in self.occ_aware_visibility
                ):
                    num_points = int(self.occ_aware_visibility[ref_kf_idx].numel())
                if training_cfg.get("lio_debug", True):
                    Log(
                        "Gaussian render returned no active points during tracking fallback; using empty render package: "
                        f"frame={int(viewpoint.uid)}, "
                        f"ref_kf={int(ref_kf_idx) if ref_kf_idx is not None else -1}, "
                        f"active_points={int(self.gaussians.get_xyz.shape[0]) if self.gaussians is not None else 0}",
                        tag="Frontend",
                    )
                render_pkg = {
                    "render": torch.zeros(
                        (3, viewpoint.image_height, viewpoint.image_width),
                        dtype=torch.float32,
                        device=self.device,
                    ),
                    "depth": torch.zeros(
                        (1, viewpoint.image_height, viewpoint.image_width),
                        dtype=torch.float32,
                        device=self.device,
                    ),
                    "opacity": torch.zeros(
                        (1, viewpoint.image_height, viewpoint.image_width),
                        dtype=torch.float32,
                        device=self.device,
                    ),
                    "n_touched": torch.zeros(
                        (num_points,), dtype=torch.int32, device=self.device
                    ),
                    "visibility_filter": torch.zeros(
                        (num_points,), dtype=torch.bool, device=self.device
                    ),
                    "render_failed": True,
                }
            image, depth, opacity = (
                render_pkg["render"],
                render_pkg["depth"],
                render_pkg["opacity"],
            )
            with stage(self, "tracking_visualization"):
                self._put_visualization_packet(
                    int(viewpoint.uid), lambda: gui_utils.GaussianPacket(
                        current_frame=viewpoint,
                        gtcolor=viewpoint.original_image,
                        gtdepth=viewpoint.depth
                        if not self.monocular
                        else np.zeros((viewpoint.image_height, viewpoint.image_width)),
                        lidar_depth=getattr(viewpoint, "lidar_depth", None),
                    )
                )
        else:
            if training_cfg.get("lio_debug", True):
                Log(
                    "Running Gaussian tracking pose refinement: "
                    f"frame={int(viewpoint.uid)}, "
                    f"iters={int(effective_tracking_itr_num)}",
                    tag="Frontend",
                )
            for tracking_itr in range(effective_tracking_itr_num):
                render_pkg = self._render_tracking_viewpoint(viewpoint, remap_visibility=False)
                if tracking_pose_guard is not None and tracking_itr == 0:
                    tracking_pose_guard.observe_initial(render_pkg)
                if render_pkg is None:
                    ref_kf_idx = self._tracking_keyframe_reference_idx()
                    num_points = 0
                    if (
                        ref_kf_idx is not None
                        and ref_kf_idx in self.occ_aware_visibility
                    ):
                        num_points = int(self.occ_aware_visibility[ref_kf_idx].numel())
                    if training_cfg.get("lio_debug", True):
                        Log(
                            "Gaussian render returned no active points; aborting Gaussian tracking refinement and using empty render package: "
                            f"frame={int(viewpoint.uid)}, "
                            f"iter={int(tracking_itr)}, "
                            f"ref_kf={int(ref_kf_idx) if ref_kf_idx is not None else -1}, "
                            f"active_points={int(self.gaussians.get_xyz.shape[0]) if self.gaussians is not None else 0}",
                            tag="Frontend",
                        )
                    render_pkg = {
                        "render": torch.zeros(
                            (3, viewpoint.image_height, viewpoint.image_width),
                            dtype=torch.float32,
                            device=self.device,
                        ),
                        "depth": torch.zeros(
                            (1, viewpoint.image_height, viewpoint.image_width),
                            dtype=torch.float32,
                            device=self.device,
                        ),
                        "opacity": torch.zeros(
                            (1, viewpoint.image_height, viewpoint.image_width),
                            dtype=torch.float32,
                            device=self.device,
                        ),
                        "n_touched": torch.zeros(
                            (num_points,), dtype=torch.int32, device=self.device
                        ),
                        "visibility_filter": torch.zeros(
                            (num_points,), dtype=torch.bool, device=self.device
                        ),
                        "render_failed": True,
                    }
                    skip_gaussian_tracking = True
                    tracking_stop_reason = "render_failed"
                    break
                image, depth, opacity = (
                    render_pkg["render"],
                    render_pkg["depth"],
                    render_pkg["opacity"],
                )
                if convergence_probe is not None and getattr(convergence_probe, 'adaptive_enabled', False):
                    # This render is the exact post-update state from the
                    # preceding iteration. Reuse it before another backward.
                    with stage(self, "tracking_checkpoint_guard", synchronize=False):
                        decision = convergence_probe.observe_checkpoint(
                            tracking_itr, render_pkg, pose_optimizer)
                    if decision.get('stop'):
                        tracking_stop_reason = decision['reason']
                        break
                with stage(self, "tracking_loss"):
                    pose_optimizer.zero_grad()
                    loss_tracking = get_loss_tracking(
                        self.config, image, depth, opacity, viewpoint
                    )
                    lidar_icp_prior_loss = self._lidar_icp_tracking_prior_loss(viewpoint)
                    if lidar_icp_prior_loss is not None:
                        loss_tracking = loss_tracking + lidar_icp_prior_loss
                with stage(self, "tracking_backward"):
                    loss_tracking.backward()

                with stage(self, "tracking_optimizer"):
                    with torch.no_grad():
                        pose_optimizer.step()
                        if convergence_probe is not None and convergence_probe.policy["enabled"]:
                            with stage(self, "tracking_convergence_diagnostics", synchronize=False):
                                convergence_probe.observe_update(tracking_itr + 1, loss_tracking)
                        converged = update_pose(
                            viewpoint,
                            source="frontend_tracking_update_pose",
                        )

                tracking_completed_steps = tracking_itr + 1
                if (convergence_probe is not None
                        and not getattr(convergence_probe, 'adaptive_enabled', False)
                        and tracking_completed_steps in convergence_probe.steps):
                    with stage(self, "tracking_convergence_diagnostics", synchronize=False):
                        convergence_probe.after_step(tracking_completed_steps)

                if tracking_itr % 10 == 0:
                    with stage(self, "tracking_visualization"):
                        self._put_visualization_packet(
                            int(viewpoint.uid), lambda: gui_utils.GaussianPacket(
                                current_frame=viewpoint,
                                gtcolor=viewpoint.original_image,
                                gtdepth=viewpoint.depth
                                if not self.monocular
                                else np.zeros((viewpoint.image_height, viewpoint.image_width)),
                                lidar_depth=getattr(viewpoint, "lidar_depth", None),
                            )
                        )
                if converged:
                    tracking_stop_reason = "converged"
                    break

        if convergence_probe is not None:
            with stage(self, "tracking_convergence_diagnostics", synchronize=False):
                convergence_probe.end_optimization(tracking_completed_steps, tracking_stop_reason)
            if getattr(convergence_probe, 'adaptive_enabled', False):
                final_package = convergence_probe.final_render_package
                render_pkg = (final_package if final_package is not None
                              else self._empty_tracking_render_package(viewpoint))
                image, depth, opacity = (
                    render_pkg["render"], render_pkg["depth"], render_pkg["opacity"],
                )
            if convergence_probe.protection:
                with stage(self, "tracking_checkpoint_guard", synchronize=False):
                    restored_package = convergence_probe.protect_output()
                if restored_package is not None:
                    render_pkg = restored_package
                    image, depth, opacity = (
                        render_pkg["render"], render_pkg["depth"], render_pkg["opacity"],
                    )

        if lidar_validation_active:
            if render_pkg is None or render_pkg.get("render_failed", False):
                lidar_validation_snapshot = None
                lidar_validation_reason = "render_failed"
            if not self._finish_tracking_lidar_validation(
                viewpoint, lidar_validation_snapshot, lidar_validation_reason,
                lidar_validation_initial_w2c, tracking_init_R, tracking_init_T,
                tracking_init_exposure,
            ):
                tracking_rejection_reason = "lidar_validation"
                render_pkg = self._render_tracking_viewpoint(viewpoint, remap_visibility=False)
                if render_pkg is None:
                    render_pkg = self._empty_tracking_render_package(viewpoint)
                image, depth, opacity = (
                    render_pkg["render"], render_pkg["depth"], render_pkg["opacity"]
                )

        max_tracking_delta_r_deg = float(
            training_cfg.get("gaussian_tracking_max_delta_r_deg", 0.0)
        )
        if (
            not skip_gaussian_tracking
            and max_tracking_delta_r_deg > 0.0
            and tracking_init_w2c is not None
            and tracking_init_R is not None
            and tracking_init_T is not None
        ):
            final_w2c = self._pose_to_w2c_np(viewpoint)
            tracking_refine_delta = tracking_init_w2c @ np.linalg.inv(final_w2c)
            tracking_delta_r_deg = float(
                np.rad2deg(self._rotation_angle_np(tracking_refine_delta))
            )
            if tracking_delta_r_deg > max_tracking_delta_r_deg:
                tracking_rejection_reason = "rotation_limit"
                if training_cfg.get("lio_debug", True):
                    Log(
                        "Rejecting Gaussian tracking refinement due to large rotation delta: "
                        f"frame={int(viewpoint.uid)}, "
                        f"track_delta_r={tracking_delta_r_deg:.3f}deg, "
                        f"threshold={max_tracking_delta_r_deg:.3f}deg",
                        tag="Frontend",
                    )
                self._last_track_delta_r_reject_frame = int(viewpoint.uid)
                if training_cfg.get(
                    "use_track_delta_r_extra_backend_mapping", False
                ):
                    self._request_backend_mapping(
                        frame_idx=int(viewpoint.uid),
                        extra_iters=int(
                            training_cfg.get("track_delta_r_extra_mapping_iters", 10)
                        ),
                        reason="track_delta_r_reject",
                    )
                self._restore_tracking_pose(
                    viewpoint, tracking_init_R, tracking_init_T, tracking_init_exposure
                )
                render_pkg = self._render_tracking_viewpoint(viewpoint, remap_visibility=False)
                if render_pkg is None:
                    ref_kf_idx = self._tracking_keyframe_reference_idx()
                    num_points = 0
                    if (
                        ref_kf_idx is not None
                        and ref_kf_idx in self.occ_aware_visibility
                    ):
                        num_points = int(self.occ_aware_visibility[ref_kf_idx].numel())
                    if training_cfg.get("lio_debug", True):
                        Log(
                            "Gaussian render returned no active points after tracking rejection fallback; using empty render package: "
                            f"frame={int(viewpoint.uid)}",
                            tag="Frontend",
                        )
                    render_pkg = {
                        "render": torch.zeros(
                            (3, viewpoint.image_height, viewpoint.image_width),
                            dtype=torch.float32,
                            device=self.device,
                        ),
                        "depth": torch.zeros(
                            (1, viewpoint.image_height, viewpoint.image_width),
                            dtype=torch.float32,
                            device=self.device,
                        ),
                        "opacity": torch.zeros(
                            (1, viewpoint.image_height, viewpoint.image_width),
                            dtype=torch.float32,
                            device=self.device,
                        ),
                        "n_touched": torch.zeros(
                            (num_points,), dtype=torch.int32, device=self.device
                        ),
                        "visibility_filter": torch.zeros(
                            (num_points,), dtype=torch.bool, device=self.device
                        ),
                        "render_failed": True,
                    }
                image, depth, opacity = (
                    render_pkg["render"],
                    render_pkg["depth"],
                    render_pkg["opacity"],
                )

        if tracking_pose_guard is not None:
            with stage(self, "tracking_pose_guard", synchronize=False):
                render_pkg, pose_guard_rejection = tracking_pose_guard.finalize(render_pkg)
            if pose_guard_rejection is not None:
                tracking_rejection_reason = pose_guard_rejection
            if render_pkg is None:
                render_pkg = self._empty_tracking_render_package(viewpoint)
            image, depth, opacity = render_pkg["render"], render_pkg["depth"], render_pkg["opacity"]

        with stage(self, "tracking_depth_stats"):
            try:
                self.median_depth = get_median_depth(depth, opacity)
            except Exception:
                self.median_depth = torch.tensor(1.0, device=self.device)
        if used_lio_frontend_pose:
            if training_cfg.get("use_lio_nhc", False):
                from main.lio.lio_nhc import diagnose_tracking as diagnose_nhc_tracking
                diagnose_nhc_tracking(self, viewpoint, tracking_init_w2c)
            self._sync_lio_state_from_viewpoint(
                prev, viewpoint, tracking_init_w2c=tracking_init_w2c
            )
            if tracking_init_w2c is not None:
                prev_w2c = self._pose_to_w2c_np(prev)
                final_w2c = self._pose_to_w2c_np(viewpoint)
                if training_cfg.get("use_lio_direct_rotation_budget", False):
                    from main.lio.lio_rotation_budget import commit_final as commit_rotation_budget
                    commit_rotation_budget(self, viewpoint, tracking_init_w2c,
                                          final_w2c, tracking_rejection_reason)
                final_delta_prev_cur = prev_w2c @ np.linalg.inv(final_w2c)
                tracking_refine_delta = tracking_init_w2c @ np.linalg.inv(final_w2c)
                if training_cfg.get("lio_debug", True):
                    Log(
                        "LIO tracking pose refinement: "
                        f"frame={int(viewpoint.uid)}, "
                        f"init_t={self._translation_norm_np(tracking_init_delta_prev_cur):.4f}m, "
                        f"init_r={np.rad2deg(self._rotation_angle_np(tracking_init_delta_prev_cur)):.3f}deg, "
                        f"final_t={self._translation_norm_np(final_delta_prev_cur):.4f}m, "
                        f"final_r={np.rad2deg(self._rotation_angle_np(final_delta_prev_cur)):.3f}deg, "
                        f"track_delta_t={self._translation_norm_np(tracking_refine_delta):.4f}m, "
                        f"track_delta_r={np.rad2deg(self._rotation_angle_np(tracking_refine_delta)):.3f}deg",
                        tag="Frontend",
                    )
            if (
                training_cfg.get("lio_debug", True)
                and int(viewpoint.uid) != self._last_lio_status_log_frame
            ):
                prev_w2c = self._pose_to_w2c_np(prev)
                cur_w2c = self._pose_to_w2c_np(viewpoint)
                final_delta_prev_cur = prev_w2c @ np.linalg.inv(cur_w2c)
                Log(
                    "LIO final tracking pose: "
                    f"frame={int(viewpoint.uid)}, "
                    f"final_t={self._translation_norm_np(final_delta_prev_cur):.4f}m, "
                    f"final_r={np.rad2deg(self._rotation_angle_np(final_delta_prev_cur)):.3f}deg",
                    tag="Frontend",
                )
                self._last_lio_status_log_frame = int(viewpoint.uid)
        if convergence_probe is not None:
            with stage(self, "tracking_convergence_diagnostics", synchronize=False):
                convergence_probe.finish(tracking_rejection_reason)
        if used_lio_frontend_pose and training_cfg.get("use_lio_motion_diagnostics", False):
            self._finish_lio_motion_diagnostic(viewpoint, tracking_rejection_reason)
        if training_cfg.get("lio_tracking_keyframe_interval", 0):
            from main.lio.lio_keyframe_schedule import finish
            finish(self, viewpoint, tracking_completed_steps, skip_gaussian_tracking,
                   tracking_rejection_reason)
        return self._finalize_tracking_render_package(render_pkg)

    def _tracking_keyframe_reference_idx(self):
        for kf_idx in self.current_window:
            if kf_idx in self.occ_aware_visibility and kf_idx in self.cameras:
                return kf_idx
        return None

    def _use_tracking_visible_gaussian_gpu_subset(self):
        if self.config["Training"].get("use_gaussian_chunk_cache", False):
            return True
        return bool(
            self.config["Training"].get(
                "frontend_render_current_visible_gaussians_only_on_gpu", False
            )
        )

    def _clear_tracking_render_gaussians_cache(self):
        cache = getattr(self, "_tracking_chunk_cache", None)
        if cache is not None:
            cache.log(force=True, extra="frontend_cache_reset")
            self._chunk_motion_predictor = cache.predictor
            cache.close()
        self._tracking_chunk_cache = None
        self._chunk_render_full_indices = None
        distance_filter = getattr(self, '_tracking_distance_filter', None)
        if (self.config.get('Training', {}).get('tracking_distance_prepare_cache', False)
                and callable(getattr(distance_filter, 'invalidate_snapshot', None))):
            # Snapshot/frame data must be discarded, but initial shadow checks
            # are a run-wide budget rather than a cost paid after every sync.
            distance_filter.invalidate_snapshot()
        else:
            self._tracking_distance_filter = None
        self._tracking_distance_chunk_key = None
        self._tracking_distance_chunk_model = None
        self._render_tracking_gaussians_cache = None
        self._render_tracking_gaussians_cache_key = None
        self._render_tracking_gaussians_cache_full_mask = None
        self._render_tracking_gaussians_cache_full_rows = None
        self._render_tracking_gaussians_cache_source_key = None
        self._tracking_render_frame_cache = None

    def _tracking_render_visibility_mask(self, ref_kf_idx=None):
        if self.gaussians is None:
            return None, None
        if ref_kf_idx is None:
            ref_kf_idx = self._tracking_keyframe_reference_idx()
        if ref_kf_idx is None:
            return None, None
        visibility = self.occ_aware_visibility.get(ref_kf_idx, None)
        if visibility is None:
            return None, ref_kf_idx
        # Row count is invariant under object motion in the CPU snapshot.
        # Computing world-space dynamic centers would clone/transform rows.
        gaussian_xyz = getattr(self.gaussians, "_xyz", None)
        if gaussian_xyz is None:
            gaussian_xyz = getattr(self.gaussians, "get_xyz", None)
        if gaussian_xyz is None:
            return None, ref_kf_idx
        if visibility.numel() != gaussian_xyz.shape[0]:
            return None, ref_kf_idx
        return visibility.to(device="cpu", dtype=torch.bool).view(-1), ref_kf_idx

    def _tracking_apply_distance_filter(self, viewpoint, model, mask, token):
        from tracking.tracking_distance_filter import TrackingDistanceFilter
        if getattr(self, "_tracking_distance_filter", None) is None:
            self._tracking_distance_filter = TrackingDistanceFilter()
        distance_cfg = self.config["Training"]
        distance_kwargs = {}
        if distance_cfg.get('tracking_distance_prepare_cache', False):
            from main.runtime.owned_cpu_snapshot import owned_cpu_snapshot_epoch
            distance_kwargs['certified_epoch'] = owned_cpu_snapshot_epoch(self, model)
        mask, stats = self._tracking_distance_filter.select(
            model, viewpoint, mask, token, distance_cfg, **distance_kwargs
        )
        frame = int(viewpoint.uid)
        if distance_cfg.get('tracking_distance_prepare_cache', False):
            previous = getattr(self, '_tracking_distance_prepare_log_frame', None)
            if previous is None or frame < previous or frame - previous >= 100:
                Log('TrackingDistancePrepareCache '
                    + str(dict(frame=frame,
                        certified=distance_kwargs.get('certified_epoch') is not None,
                        **self._tracking_distance_filter.prepared.diagnostics())),
                    tag='Frontend')
                self._tracking_distance_prepare_log_frame = frame
        last = getattr(self, "_tracking_distance_log_frame", None)
        interval = max(1, int(self.config["Training"].get("tracking_render_distance_log_interval", 100)))
        if self.config["Training"].get("tracking_render_distance_debug", True) and (
            last is None or frame < last or frame - last >= interval
        ):
            Log(f"TrackingRenderDistance frame={frame} before={stats[0]} kept={stats[1]} "
                f"max_distance_m={stats[2]} pose_margin_m={stats[3]} support_sigma={stats[4]}", tag="Frontend")
            self._tracking_distance_log_frame = frame
        return mask

    @staticmethod
    def _tracking_tensor_token(value):
        if value is None:
            return None
        try:
            version = value._version
        except RuntimeError:  # Inference tensors do not track in-place versions.
            version = None
        return id(value), version, tuple(value.shape)

    def _tracking_render_frame_key(self, viewpoint, visible_only, distance_enabled):
        """Constant-size identity checks; never scan or transfer a map tensor."""
        cfg = self.config["Training"]
        ref = self._tracking_keyframe_reference_idx() if visible_only else -1
        visibility = self.occ_aware_visibility.get(ref) if visible_only else None
        return (
            int(viewpoint.uid), id(viewpoint), int(self._frontend_gaussian_sync_version),
            id(self.gaussians), self._tracking_tensor_token(self.gaussians._xyz),
            ref, self._tracking_tensor_token(visibility), visible_only, distance_enabled,
            float(cfg.get("tracking_render_max_distance", 100.0)),
            float(cfg.get("tracking_render_distance_margin", 5.0)),
            float(cfg.get("tracking_render_distance_sigma", 3.0)),
            bool(cfg.get("tracking_subset_direct_rows", False)),
        )

    @timed_stage("tracking_render_subset")
    @latency_operation("subset")
    def _tracking_render_gaussians(self, viewpoint):
        if self.gaussians is None:
            return None
        latency_metadata(self, total_points=len(self.gaussians._xyz),
                         sync_version=int(self._frontend_gaussian_sync_version))
        if self.config["Training"].get("use_gaussian_chunk_cache", False):
            from main.mapping.gaussian_chunk_cache import GaussianChunkCache
            cache = getattr(self, "_tracking_chunk_cache", None)
            if cache is None:
                cache = GaussianChunkCache.for_inference(
                    self.gaussians, self.config, self.device, role="frontend")
                if getattr(self, "_chunk_motion_predictor", None) is not None:
                    cache.predictor = self._chunk_motion_predictor
                self._tracking_chunk_cache = cache
            latency_count(self, "subset_chunk_calls")
            with latency_phase(self, "subset_chunk_prepare"):
                model = cache.prepare([viewpoint], motion_camera=viewpoint)
            # Snapshot rows and resident rows have independent orderings.
            # Reuse the map until paging actually changes the packed rows.
            with latency_phase(self, "subset_chunk_indices"):
                self._chunk_render_full_indices = cache.snapshot_row_indices()
            model.active_dynamic_obj_poses = self.gaussians.active_dynamic_obj_poses
            model.active_dynamic_time = self.gaussians.active_dynamic_time
            distance_enabled = self.config["Training"].get("use_tracking_render_distance_filter", False)
            monocular_depth_seed = getattr(model, "_monocular_depth_seed", None)
            if distance_enabled or monocular_depth_seed is not None:
                token = (int(self._frontend_gaussian_sync_version), "chunk", id(model._xyz))
                mask = (torch.ones(len(model._xyz), dtype=torch.bool)
                        if monocular_depth_seed is None else ~monocular_depth_seed.cpu())
                if distance_enabled:
                    with latency_phase(self, "subset_chunk_distance"):
                        mask = self._tracking_apply_distance_filter(viewpoint, model, mask, token)
                if not mask.any():
                    return None
                cache_key = (token, int(viewpoint.uid))
                if getattr(self, "_tracking_distance_chunk_key", None) != cache_key:
                    latency_count(self, "subset_chunk_distance_miss")
                    # Clone the CPU snapshot, not the resident cache model:
                    # clone_obj(cache_model) also recalls archived rows.
                    if self.config["Training"].get("tracking_subset_direct_rows", False):
                        with latency_phase(self, "subset_gather_rows"):
                            rows = torch.sort(self._chunk_render_full_indices.detach().cpu()[mask.cpu()]).values
                            self._tracking_distance_chunk_model = inference_subset(self.gaussians, rows, self.device)
                        latency_count(self, "subset_direct_rows_builds")
                        latency_count(self, "subset_direct_selected_rows", len(rows))
                        latency_count(self, "subset_direct_source_rows", len(self.gaussians._xyz))
                    else:
                        with latency_phase(self, "subset_clone_cpu"):
                            subset = clone_obj(self.gaussians, device="cpu")
                        with latency_phase(self, "subset_keep_points"):
                            full_keep = torch.zeros(len(self.gaussians._xyz), dtype=torch.bool)
                            full_keep[self._chunk_render_full_indices.detach().cpu()[mask]] = True
                            subset.keep_only_points(full_keep, clear_cpu_archive=True)
                        with latency_phase(self, "subset_to_device"):
                            self._tracking_distance_chunk_model = move_obj_to_device(subset, self.device)
                    self._tracking_distance_chunk_key = cache_key
                else:
                    latency_count(self, "subset_chunk_distance_hit")
                self._chunk_render_full_indices = torch.sort(self._chunk_render_full_indices[
                    mask.to(self._chunk_render_full_indices.device)]).values
                return self._tracking_distance_chunk_model
            return model
        distance_enabled = self.config["Training"].get("use_tracking_render_distance_filter", False)
        visible_only = self._use_tracking_visible_gaussian_gpu_subset()
        monocular_depth_seed = getattr(self.gaussians, "_monocular_depth_seed", None)
        if not visible_only and not distance_enabled and monocular_depth_seed is None:
            latency_count(self, "subset_full_map")
            return self.gaussians
        frame_key = self._tracking_render_frame_key(viewpoint, visible_only, distance_enabled)
        frame_cache = getattr(self, "_tracking_render_frame_cache", None)
        if (frame_cache is not None and frame_cache[0] == frame_key
                and frame_cache[1] is self._render_tracking_gaussians_cache):
            latency_count(self, "subset_cache_hit")
            latency_count(self, "subset_frame_cache_hit")
            return frame_cache[1]
        source_key = frame_key[2:5]
        with latency_phase(self, "subset_visibility"):
            if visible_only:
                visible_mask, ref_kf_idx = self._tracking_render_visibility_mask()
            else:
                visible_mask = torch.ones(len(self.gaussians._xyz), dtype=torch.bool)
                ref_kf_idx = -1
            if visible_mask is not None and monocular_depth_seed is not None:
                visible_mask = visible_mask & ~monocular_depth_seed.cpu()
        with latency_phase(self, "subset_distance"):
            if distance_enabled and visible_mask is not None:
                visible_mask = self._tracking_apply_distance_filter(
                    viewpoint, self.gaussians, visible_mask,
                    frame_key[2:7])
        with latency_phase(self, "subset_cache_check"):
            selected_count = 0 if visible_mask is None else int(visible_mask.count_nonzero().item())
            if selected_count <= 0:
                latency_count(self, "subset_empty")
                return None
            cache_key = (
                int(self._frontend_gaussian_sync_version),
                int(ref_kf_idx),
                selected_count,
            )
            cache_hit = (
                self._render_tracking_gaussians_cache is not None
                and self._render_tracking_gaussians_cache_key == cache_key
                and getattr(self, "_render_tracking_gaussians_cache_source_key", None) == source_key
                and torch.equal(visible_mask, self._render_tracking_gaussians_cache_full_mask)
            )
        latency_metadata(self, kept_points=cache_key[2], ref_kf=cache_key[1], cache_hit=cache_hit)
        if cache_hit:
            latency_count(self, "subset_cache_hit")
            self._tracking_render_frame_cache = (frame_key, self._render_tracking_gaussians_cache)
            return self._render_tracking_gaussians_cache

        old_key = self._render_tracking_gaussians_cache_key
        reason = ("empty" if self._render_tracking_gaussians_cache is None or old_key is None else
                  "sync_version" if old_key[0] != cache_key[0] else
                  "reference" if old_key[1] != cache_key[1] else
                  "point_count" if old_key[2] != cache_key[2] else "mask_changed")
        if (reason == "empty" and getattr(self, "_tracking_last_subset_sync_version", cache_key[0])
                != cache_key[0]):
            reason = "sync_version"
        latency_count(self, "subset_cache_miss_" + reason)
        latency_metadata(self, cache_miss_reason=reason)
        if self.config["Training"].get("tracking_subset_direct_rows", False):
            with latency_phase(self, "subset_gather_rows"):
                rows = torch.nonzero(visible_mask, as_tuple=False).flatten()
                subset_gaussians = inference_subset(self.gaussians, rows, self.device)
            latency_count(self, "subset_direct_rows_builds")
            latency_count(self, "subset_direct_selected_rows", cache_key[2])
            latency_count(self, "subset_direct_source_rows", len(self.gaussians._xyz))
        else:
            with latency_phase(self, "subset_clone_cpu"):
                subset_gaussians = clone_obj(self.gaussians, device="cpu")
            with latency_phase(self, "subset_keep_points"):
                subset_gaussians.keep_only_points(visible_mask, clear_cpu_archive=True)
            with latency_phase(self, "subset_to_device"):
                subset_gaussians = move_obj_to_device(subset_gaussians, self.device)
            rows = torch.nonzero(visible_mask, as_tuple=False).flatten()
        self._render_tracking_gaussians_cache = subset_gaussians
        self._render_tracking_gaussians_cache_key = cache_key
        self._tracking_last_subset_sync_version = cache_key[0]
        self._render_tracking_gaussians_cache_full_mask = visible_mask.clone()
        self._render_tracking_gaussians_cache_full_rows = rows.to(device=self.device, dtype=torch.long)
        self._render_tracking_gaussians_cache_source_key = source_key
        self._tracking_render_frame_cache = (frame_key, subset_gaussians)
        if self.config["Training"].get("lio_debug", True):
            Log(
                "Frontend tracking render visible-only GPU subset: "
                f"frame={int(getattr(viewpoint, 'uid', -1))}, "
                f"ref_kf={int(ref_kf_idx)}, "
                f"kept={int(cache_key[2])}, "
                f"total={int(visible_mask.numel())}",
                tag="Frontend",
            )
        return subset_gaussians

    @timed_stage("tracking_render_remap")
    def _render_tracking_viewpoint(self, viewpoint, remap_visibility=True):
        render_gaussians = self._tracking_render_gaussians(viewpoint)
        if render_gaussians is None:
            return None
        from main.dynamic.dynamic_training import dynamic_render_context
        # A new tracking frame has no backend object observation yet. Its empty
        # pose map hides dynamics, instead of reusing the last keyframe's pose
        # where a moving object could cover otherwise valid static pixels.
        with stage(self, "tracking_render"), dynamic_render_context(
                render_gaussians, viewpoint, self.config):
            render_pkg = render(
                viewpoint, render_gaussians, self.pipeline_params, self.background
            )
        if render_pkg is not None and self.config["Training"].get("use_tracking_subset_diagnostics", False):
            from tracking.tracking_subset_diagnostics import TrackingSubsetDiagnostics
            if not hasattr(self, "_tracking_subset_diagnostics"):
                self._tracking_subset_diagnostics = TrackingSubsetDiagnostics()
            with stage(self, "tracking_subset_diagnostics", synchronize=False):
                self._tracking_subset_diagnostics.observe(self, viewpoint, render_gaussians, render_pkg)
        if render_pkg is None:
            return None
        rows = None
        if self.config["Training"].get("use_gaussian_chunk_cache", False):
            # Chunk paging may change during later checkpoint renders. Keep the
            # row ordering belonging to THIS render, independent of later paging.
            rows = self._chunk_render_full_indices.detach().clone()
        elif (self._use_tracking_visible_gaussian_gpu_subset()
              or self.config["Training"].get("use_tracking_render_distance_filter", False)
              or getattr(self.gaussians, "_monocular_depth_seed", None) is not None):
            rows = self._render_tracking_gaussians_cache_full_rows
        if rows is not None:
            render_pkg["_tracking_visibility_rows"] = rows
            render_pkg["_tracking_visibility_count"] = len(self.gaussians._xyz)
        if remap_visibility:
            return self._finalize_tracking_render_package(render_pkg)
        return render_pkg

    @timed_stage("tracking_visibility_finalize")
    def _finalize_tracking_render_package(self, render_pkg):
        """Expand visibility only when a caller consumes the full-map result."""
        if render_pkg is None or "_tracking_visibility_rows" not in render_pkg:
            return render_pkg
        rows = render_pkg.pop("_tracking_visibility_rows")
        count = render_pkg.pop("_tracking_visibility_count")
        rows = rows.to(device=render_pkg["n_touched"].device, dtype=torch.long)
        for name in ("n_touched", "visibility_filter"):
            local = render_pkg[name]
            full = local.new_zeros(count)
            full.index_copy_(0, rows, local)
            render_pkg[name] = full
        return render_pkg
