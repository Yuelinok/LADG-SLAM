import os
import sys
import time

import numpy as np
import torch
import torch.multiprocessing as mp

from gaussian_splatting.utils.graphics_utils import getProjectionMatrix2, getWorld2View2
from gui import gui_utils
from tracking.frontend_camera_cache import FrontendCameraCache, cpu_camera_snapshot
from main.runtime.frontend_latency_diagnostics import (
    latency_operation,
    latency_phase,
    latency_count,
    report_frontend_latency,
)
from main.runtime.memory_pressure_reclaim import PressureMemoryReclaimer
from main.runtime.stage_timing import StageTimer, stage, timed_stage
from tracking.tracking_lidar_validation import TrackingLidarValidator
from utils.camera_utils import Camera
from utils.eval_utils import (
    eval_ate,
    export_tum_trajectory,
    export_tum_trajectory_all,
    save_gaussians,
)
from utils.logging_utils import Log
from utils.multiprocessing_utils import clone_obj, move_obj_to_device, FakeQueue
from utils.output_utils import atomic_write_image
from utils.slam_utils import get_median_depth

from tracking.inertial import InertialMixin
from tracking.local_map import LocalMapMixin
from tracking.registration import RegistrationMixin
from tracking.visual import VisualTrackingMixin


class FrontEnd(InertialMixin, LocalMapMixin, RegistrationMixin, VisualTrackingMixin, mp.Process):
    """Coordinate frame processing, keyframes, backend synchronization and final evaluation."""

    def __init__(self, config):
        super().__init__()
        self.config = config
        from tracking.gaussian_tracking_rotation import validate_config as validate_tracking_rotation
        validate_tracking_rotation(config)
        from main.lio.lio_direct_rotation import validate_config as validate_direct_rotation
        validate_direct_rotation(config)
        from main.lio.lio_bias_trust import validate_config as validate_bias_trust
        validate_bias_trust(config)
        from main.lio.lio_nhc import validate_config as validate_nhc
        validate_nhc(config)
        from tracking.tracking_pose_guard import validate_config as validate_tracking_pose_guard
        validate_tracking_pose_guard(config)
        from main.lio.lio_motion_diagnostics import validate_config as validate_motion_diagnostics
        validate_motion_diagnostics(config)
        self._lio_feedback_branch = None
        self._stage_timer = StageTimer(config, "frontend")
        self._memory_pressure_reclaimer = PressureMemoryReclaimer(config["Training"])
        self._camera_cache = FrontendCameraCache(config["Training"])
        self.background = None
        self.pipeline_params = None
        self.frontend_queue = None
        self.backend_queue = None
        self.q_main2vis = None
        self.q_vis2main = None

        self.initialized = False
        self.kf_indices = []
        self.monocular = config["Training"]["monocular"]
        self.iteration_count = 0
        self.occ_aware_visibility = {}
        self.current_window = []

        self.reset = True
        self.requested_init = False
        self.requested_keyframe = 0
        self.requested_extra_mapping = 0
        self.requested_nonkeyframe_mapping = 0
        self.use_every_n_frames = 1
        self.backend_slam_initialized = False

        self.gaussians = None
        self.cameras = dict()
        self.device = "cuda:0"
        self.pause = False
        self.lio_bg_history = []
        self.lio_bg_converged_logged = False
        self.lio_bg_last_state = False
        self.lio_rot_consistency_switched_logged = False
        self._last_lio_dynamic_init_attempt_frame = -1
        self._last_lio_dynamic_init_reject_log_frame = -1
        self._last_lio_dynamic_init_reject_reason = ""
        self._lio_dynamic_init_history = []
        self._last_lio_accel_gate_reason = None
        self._last_lio_nis = float("nan")
        self.lio_state = None
        self._last_lio_icp_fitness = 0.0
        self._last_lio_icp_rmse = 0.0
        self._last_lio_icp_inliers = 0
        self._last_lio_scan_gap_deg = float("nan")
        self._last_lidar_icp_fitness = 0.0
        self._last_lidar_icp_rmse = 0.0
        self._last_lidar_icp_inliers = 0
        self._last_lidar_icp_unavailable_reason = ""
        self._last_lidar_icp_source_points_before_voxel = 0
        self._last_lidar_icp_target_points_before_voxel = 0
        self._last_lidar_icp_source_points_after_voxel = 0
        self._last_lidar_icp_target_points_after_voxel = 0
        self._last_robust_icp_threshold = float("nan")
        self._robust_icp_model_sse = None
        self._robust_icp_model_samples = 0
        self._lidar_motion_bootstrap = None
        self._lidar_icp_points_cache = {}
        self.show_progress_bar = False
        self.progress_bar_width = 30
        self.progress_bar_refresh_sec = 0.2
        self._progress_last_update_time = 0.0
        self._progress_last_line = ""
        self._last_lio_fallback_log_frame = -1
        self._last_lio_status_log_frame = -1
        self._last_lio_local_map_ref_log_frame = -1
        self._last_lio_local_map_size_log_frame = -1
        self._last_visual_feature_debug_frame = -1
        self._last_visual_feature_debug_status = ""
        self._lio_translation_fallback_active = False
        self._lio_local_map_query_frame_uid = -1
        # Independent LiDAR submap.  Entries stay in their keyframe LiDAR
        # coordinates; world points are rebuilt from the latest keyframe poses
        # whenever the submap is queried, so backend BA corrections are safe.
        self._lio_lidar_submap_keyframes = {}
        self._lio_submap_health = None
        self._tracking_lidar_validator = TrackingLidarValidator(config["Training"])
        self._last_tracking_lidar_validation = None
        self._last_lio_lidar_submap_keyframe_count = 0
        self._last_lio_local_map_source = "gaussian"
        self._last_lio_local_map_candidate_count = 0
        self._last_lio_local_map_used_count = 0
        self._last_lio_local_map_voxelized_count = 0
        self._last_source_ground_points_before = 0
        self._last_source_ground_points_after = 0
        self._last_local_ground_points_before = 0
        self._last_local_ground_points_after = 0
        self._last_source_points_before_sampling = 0
        self._last_source_points_after_sampling = 0
        self._last_source_points_after_voxel = 0
        self._last_local_points_before_sampling = 0
        self._last_local_points_after_sampling = 0
        self._last_high_obs_rotation_extra_map_frame = -1000000
        self._last_low_fitness_no_tracking_frame = -1000000
        self._last_track_delta_r_reject_frame = -1000000
        self._last_rot_gap_keyframe_boost_frame = -1000000
        self._pending_keyframe_wait_start_time = None
        self._pending_keyframe_wait_start_frame = -1
        self._last_pending_keyframe_wait_log_time = 0.0
        self._pending_extra_mapping_wait_start_time = None
        self._pending_extra_mapping_wait_start_frame = -1
        self._last_pending_extra_mapping_wait_log_time = 0.0
        self._pending_nonkeyframe_mapping_wait_start_time = None
        self._pending_nonkeyframe_mapping_wait_start_frame = -1
        self._last_pending_nonkeyframe_mapping_wait_log_time = 0.0
        self._frontend_gaussian_sync_version = 0
        self._tracking_distance_filter = None
        self._tracking_distance_chunk_key = None
        self._tracking_distance_chunk_model = None
        self._render_tracking_gaussians_cache = None
        self._render_tracking_gaussians_cache_key = None
        self._render_tracking_gaussians_cache_full_mask = None
        self._render_tracking_gaussians_cache_full_rows = None
        self._render_tracking_gaussians_cache_source_key = None
        self._tracking_render_frame_cache = None
        self.online_tracking_poses = {}
        self._online_tracking_pose_file_initialized = False

    @latency_operation("visualization")
    def _put_visualization_packet(self, frame, packet_factory):
        if self.q_main2vis is None or isinstance(self.q_main2vis, FakeQueue):
            latency_count(self, "visualization_skipped_no_consumer")
            return
        with latency_phase(self, "visualization_build"):
            packet = packet_factory()
        with latency_phase(self, "visualization_cpu_copy"):
            if hasattr(packet, "cpu_clone"):
                packet = packet.cpu_clone()
        self.q_main2vis.put(packet)

    def _record_online_tracking_pose(self, cur_frame_idx, viewpoint, ref_kf_idx=None):
        from main.lio.lio_feedback import record_frame
        record_frame(self, viewpoint)
        pose_R = viewpoint.R.detach().cpu().clone()
        pose_T = viewpoint.T.detach().cpu().clone()
        self.online_tracking_poses[int(cur_frame_idx)] = {
            "R": pose_R,
            "T": pose_T,
            "ref_kf": None if ref_kf_idx is None else int(ref_kf_idx),
        }
        if not self.save_results or not self.save_dir:
            return
        export_dir = os.path.join(self.save_dir, "gui_render_auto")
        os.makedirs(export_dir, exist_ok=True)
        pose_path = os.path.join(export_dir, "online_tracking_poses_w2c.txt")
        mode = "a" if self._online_tracking_pose_file_initialized else "w"
        timestamp = float(getattr(viewpoint, "timestamp", float(cur_frame_idx)))
        ref_value = -1 if ref_kf_idx is None else int(ref_kf_idx)
        values = torch.cat((pose_R.reshape(-1), pose_T.reshape(-1))).tolist()
        with open(pose_path, mode, encoding="utf-8") as pose_file:
            if not self._online_tracking_pose_file_initialized:
                pose_file.write(
                    "# frame timestamp ref_kf "
                    "r00 r01 r02 r10 r11 r12 r20 r21 r22 tx ty tz\n"
                )
            pose_file.write(
                f"{int(cur_frame_idx)} {timestamp:.6f} {ref_value} "
                + " ".join(f"{float(value):.9f}" for value in values)
                + "\n"
            )
        self._online_tracking_pose_file_initialized = True

    def set_hyperparams(self):
        self.save_dir = self.config["Results"]["save_dir"]
        self.save_results = self.config["Results"]["save_results"]
        self.save_trj = self.config["Results"]["save_trj"]
        self.save_trj_tum = self.config["Results"].get("save_trj_tum", False)
        self.save_trj_kf_intv = self.config["Results"]["save_trj_kf_intv"]
        self.show_progress_bar = self.config["Results"].get("show_progress_bar", True)
        self.progress_bar_width = int(
            self.config["Results"].get("progress_bar_width", 30)
        )
        self.progress_bar_refresh_sec = float(
            self.config["Results"].get("progress_bar_refresh_sec", 0.2)
        )
        self.frontend_max_fps = float(
            self.config["Results"].get("frontend_max_fps", 0.0)
        )

        self.tracking_itr_num = self.config["Training"]["tracking_itr_num"]
        self.kf_interval = self.config["Training"]["kf_interval"]
        self.window_size = self.config["Training"]["window_size"]
        self.single_thread = self.config["Training"]["single_thread"]

    def _should_wait_for_extra_backend_mapping(self):
        return bool(
            self.config["Training"].get("wait_for_extra_backend_mapping", False)
        )

    def _use_nonkeyframe_backend_mapping(self):
        backend_cfg = self.config.get("Backend", {}) or {}
        mapping_cfg = backend_cfg.get("Mapping", {}) or {}
        return bool(mapping_cfg.get("use_nonkeyframe_mapping", False))

    def _progress_line(self, cur_frame_idx, total_frames, status="running"):
        total_frames = max(int(total_frames), 1)
        current = min(max(int(cur_frame_idx), 0), total_frames)
        ratio = float(current) / float(total_frames)
        width = max(10, int(self.progress_bar_width))
        filled = min(width, int(round(ratio * width)))
        bar = "#" * filled + "-" * (width - filled)
        percent = 100.0 * ratio
        return (
            f"\r[Frontend] {status:<16} "
            f"[{bar}] {current:>5}/{total_frames:<5} "
            f"{percent:6.2f}% "
            f"kf={len(self.kf_indices):<4} "
            f"win={len(self.current_window):<2} "
            f"pending={self.requested_keyframe:<2}"
        )

    def _log_pending_wait(self, *args, **kwargs):
        if self.config.get("Training", {}).get("lio_pending_wait_debug", True):
            Log(*args, **kwargs)

    def _print_progress(self, cur_frame_idx, total_frames, status="running", force=False):
        if not self.show_progress_bar:
            return
        now = time.time()
        line = self._progress_line(cur_frame_idx, total_frames, status=status)
        if (
            not force
            and line == self._progress_last_line
            and (now - self._progress_last_update_time) < self.progress_bar_refresh_sec
        ):
            return
        if (
            not force
            and (now - self._progress_last_update_time) < self.progress_bar_refresh_sec
            and status == "running"
        ):
            return
        sys.stdout.write(line)
        sys.stdout.flush()
        self._progress_last_update_time = now
        self._progress_last_line = line

    def _finish_progress(self, cur_frame_idx, total_frames, status="done"):
        if not self.show_progress_bar:
            return
        self._print_progress(cur_frame_idx, total_frames, status=status, force=True)
        sys.stdout.write("\n")
        sys.stdout.flush()
        self._progress_last_line = ""

    def _throttle_frontend_fps(self, frame_duration_ms):
        max_fps = float(getattr(self, "frontend_max_fps", 0.0))
        if max_fps <= 0.0:
            return
        target_duration_sec = 1.0 / max_fps
        sleep_sec = target_duration_sec - max(float(frame_duration_ms) / 1000.0, 0.0)
        if sleep_sec > 0.0:
            time.sleep(sleep_sec)

    @staticmethod
    def _pose_to_w2c_np(camera):
        # State estimation consumes the actual camera R/T, not a rendering
        # matrix round-trip. One transfer, then all pose arithmetic in float64.
        values = torch.cat((camera.R.detach().reshape(-1),
                            camera.T.detach().reshape(-1))).cpu().numpy().astype(np.float64)
        w2c = np.eye(4, dtype=np.float64)
        w2c[:3, :3] = values[:9].reshape(3, 3)
        w2c[:3, 3] = values[9:12]
        return w2c

    def _camera_to_T_w_c_np(self, camera):
        return np.linalg.inv(self._pose_to_w2c_np(camera)).astype(np.float64)

    def _set_camera_from_w2c_np(self, camera, w2c):
        w2c = np.asarray(w2c, dtype=np.float64)
        if w2c.shape != (4, 4) or not np.isfinite(w2c).all():
            return False
        w2c_torch = torch.from_numpy(w2c.astype(np.float32)).to(
            device=self.device, dtype=torch.float32
        )
        updated = bool(
            camera.update_RT(
                w2c_torch[:3, :3],
                w2c_torch[:3, 3],
                source="frontend_set_camera_from_w2c_np",
            )
        )
        if updated:
            camera.reset_pose_deltas()
        return updated

    def _set_camera_from_T_w_c_np(self, camera, T_w_c, *, schedule_commit=None):
        try:
            w2c = np.linalg.inv(np.asarray(T_w_c, dtype=np.float64)).astype(np.float32)
        except np.linalg.LinAlgError:
            return False
        if schedule_commit is not None:
            from main.lio.lio_keyframe_schedule import note_nhc_camera_conversion, finish_nhc_camera_assignment
            note_nhc_camera_conversion(self, camera, schedule_commit, T_w_c, w2c)
        assigned = self._set_camera_from_w2c_np(camera, w2c)
        if schedule_commit is not None:
            finish_nhc_camera_assignment(self, camera, schedule_commit, assigned)
        return assigned

    def _apply_backend_pose_correction_to_nonkeyframes(
        self,
        old_keyframe_w2c,
        new_keyframe_w2c,
    ):
        if not old_keyframe_w2c or not new_keyframe_w2c:
            return 0, 0

        all_keyframes = sorted(
            int(kf_id) for kf_id in self.kf_indices if int(kf_id) in self.cameras
        )
        if not all_keyframes:
            return 0, 0

        keyframe_set = set(all_keyframes)
        updated_ids = sorted(
            int(kf_id)
            for kf_id in new_keyframe_w2c.keys()
            if int(kf_id) in old_keyframe_w2c and int(kf_id) in keyframe_set
        )
        if not updated_ids:
            return 0, 0

        corrected = 0
        skipped = 0
        skipped_ids = []
        # Backend history may include directly corrected non-keyframes. They
        # must neither act as anchors nor receive the anchor correction again.
        updated_set = set(int(uid) for uid in new_keyframe_w2c)
        max_frame_id = max(int(frame_id) for frame_id in self.cameras.keys())

        next_keyframe_after = {}
        for idx, kf_id in enumerate(all_keyframes):
            next_keyframe_after[kf_id] = (
                all_keyframes[idx + 1] if (idx + 1) < len(all_keyframes) else max_frame_id + 1
            )

        for kf_id in updated_ids:
            old_anchor_w2c = np.asarray(old_keyframe_w2c[kf_id], dtype=np.float64)
            new_anchor_w2c = np.asarray(new_keyframe_w2c[kf_id], dtype=np.float64)
            if np.array_equal(old_anchor_w2c, new_anchor_w2c):
                continue
            try:
                old_anchor_c2w = np.linalg.inv(old_anchor_w2c)
            except np.linalg.LinAlgError:
                skipped += 1
                skipped_ids.append(int(kf_id))
                continue
            segment_end = int(next_keyframe_after.get(kf_id, max_frame_id + 1))

            for frame_id in range(int(kf_id) + 1, segment_end):
                if frame_id not in self.cameras:
                    continue
                if frame_id in keyframe_set or frame_id in updated_set:
                    continue
                frame = self.cameras[frame_id]
                old_frame_w2c = self._pose_to_w2c_np(frame)
                new_frame_w2c = old_frame_w2c @ old_anchor_c2w @ new_anchor_w2c
                if self._set_camera_from_w2c_np(frame, new_frame_w2c):
                    corrected += 1
                else:
                    skipped += 1
                    skipped_ids.append(int(frame_id))

        if skipped_ids and self.config["Training"].get("lio_debug", True):
            preview = ",".join(str(fid) for fid in skipped_ids[:10])
            suffix = "..." if len(skipped_ids) > 10 else ""
            Log(
                "Skipped backend non-keyframe pose correction frames: "
                f"count={int(len(skipped_ids))}, frames=[{preview}{suffix}]",
                tag="Frontend",
            )
        return corrected, skipped

    def add_new_keyframe(self, cur_frame_idx, depth=None, opacity=None, init=False):
        rgb_boundary_threshold = self.config["Training"]["rgb_boundary_threshold"]
        self.kf_indices.append(cur_frame_idx)
        viewpoint = self.cameras[cur_frame_idx]
        self._lio_add_lidar_submap_keyframe(viewpoint, init=init)
        if (self._tracking_lidar_validator.enabled or self._tracking_lidar_validator.diagnostics_enabled
                or self._tracking_lidar_validator.checkpoint_guard_enabled):
            with stage(self, "tracking_lidar_history", synchronize=False):
                self._tracking_lidar_validator.add_keyframe(viewpoint)
        gt_img = viewpoint.original_image.cuda()
        valid_rgb = (gt_img.sum(dim=0) > rgb_boundary_threshold)[None]
        use_dynamic_init_mask = self.config.get("Training", {}).get(
            "use_dynamic_mask_for_initialization", True
        )

        def zero_dynamic_depth(depth_tensor):
            if self.config.get("Training", {}).get("use_dynamic_reconstruction_mask", False):
                from main.dynamic.dynamic_masks import reconstruction_dynamic_mask
                dynamic_mask = reconstruction_dynamic_mask(viewpoint, self.config)
            else:
                dynamic_mask = getattr(viewpoint, "dynamic_init_image_mask", None)
                if dynamic_mask is None:
                    dynamic_mask = getattr(viewpoint, "dynamic_image_mask", None)
            if not use_dynamic_init_mask or dynamic_mask is None:
                return depth_tensor
            if isinstance(dynamic_mask, torch.Tensor):
                dynamic_mask = dynamic_mask.to(
                    device=depth_tensor.device, dtype=torch.bool
                )
            else:
                dynamic_mask = torch.from_numpy(dynamic_mask).to(
                    device=depth_tensor.device, dtype=torch.bool
                )
            depth_tensor[dynamic_mask.view(1, *dynamic_mask.shape[-2:])] = 0
            return depth_tensor

        if self.monocular:
            # Control whether lidar depth should be used for keyframe depth via config
            use_lidar_depth = self.config.get("Training", {}).get(
                "use_lidar_depth_for_initialization", True
            )
            if getattr(viewpoint, "lidar_depth", None) is not None and use_lidar_depth:
                if init:
                    Log("Using lidar_depth for monocular initialization!", tag="Frontend")
                else:
                    Log("Using lidar_depth for monocular keyframe depth!", tag="Frontend")
                depth = torch.from_numpy(np.array(viewpoint.lidar_depth, copy=True)).unsqueeze(0)
                depth[~valid_rgb.cpu()] = 0
                depth = zero_dynamic_depth(depth)
                return depth[0].numpy()
            elif init and getattr(viewpoint, "lidar_depth", None) is not None and not use_lidar_depth:
                Log("Skipping lidar_depth for initialization (config)", tag="Frontend")
            if depth is None:
                initial_depth = 2 * torch.ones(1, gt_img.shape[1], gt_img.shape[2])
                initial_depth += torch.randn_like(initial_depth) * 0.3
            else:
                depth = depth.detach().clone()
                opacity = opacity.detach()
                use_inv_depth = False
                if use_inv_depth:
                    inv_depth = 1.0 / depth
                    inv_median_depth, inv_std, valid_mask = get_median_depth(
                        inv_depth, opacity, mask=valid_rgb, return_std=True
                    )
                    invalid_depth_mask = torch.logical_or(
                        inv_depth > inv_median_depth + inv_std,
                        inv_depth < inv_median_depth - inv_std,
                    )
                    invalid_depth_mask = torch.logical_or(
                        invalid_depth_mask, ~valid_mask
                    )
                    inv_depth[invalid_depth_mask] = inv_median_depth
                    inv_initial_depth = inv_depth + torch.randn_like(
                        inv_depth
                    ) * torch.where(invalid_depth_mask, inv_std * 0.5, inv_std * 0.2)
                    initial_depth = 1.0 / inv_initial_depth
                else:
                    median_depth, std, valid_mask = get_median_depth(
                        depth, opacity, mask=valid_rgb, return_std=True
                    )
                    invalid_depth_mask = torch.logical_or(
                        depth > median_depth + std, depth < median_depth - std
                    )
                    invalid_depth_mask = torch.logical_or(
                        invalid_depth_mask, ~valid_mask
                    )
                    depth[invalid_depth_mask] = median_depth
                    initial_depth = depth + torch.randn_like(depth) * torch.where(
                        invalid_depth_mask, std * 0.5, std * 0.2
                    )

                initial_depth[~valid_rgb] = 0  # Ignore the invalid rgb pixels
            initial_depth = zero_dynamic_depth(initial_depth)
            return initial_depth.cpu().numpy()[0]
        # use the observed depth
        initial_depth = torch.from_numpy(np.array(viewpoint.depth, copy=True)).unsqueeze(0)
        initial_depth[~valid_rgb.cpu()] = 0  # Ignore the invalid rgb pixels
        initial_depth = zero_dynamic_depth(initial_depth)
        return initial_depth[0].numpy()

    def initialize(self, cur_frame_idx, viewpoint):
        self._lio_motion_initial_state_logged = False
        self._lio_motion_diagnostics_pending = None
        self._lio_motion_start_state = None
        self._tracking_reference_context = None
        self._loop_pose_version = 0
        self.initialized = not self.monocular
        self.backend_slam_initialized = False
        self.kf_indices = []
        self.iteration_count = 0
        self.requested_extra_mapping = 0
        self.requested_nonkeyframe_mapping = 0
        self._last_high_obs_rotation_extra_map_frame = -1000000
        self._last_low_fitness_no_tracking_frame = -1000000
        self._last_track_delta_r_reject_frame = -1000000
        self._last_rot_gap_keyframe_boost_frame = -1000000
        self._pending_extra_mapping_wait_start_time = None
        self._pending_extra_mapping_wait_start_frame = -1
        self._last_pending_extra_mapping_wait_log_time = 0.0
        self._pending_nonkeyframe_mapping_wait_start_time = None
        self._pending_nonkeyframe_mapping_wait_start_frame = -1
        self._last_pending_nonkeyframe_mapping_wait_log_time = 0.0
        self.occ_aware_visibility = {}
        self.current_window = []
        self.online_tracking_poses = {}
        self.lio_state = None
        self._lio_lidar_submap_keyframes = {}
        self._lio_submap_health = None
        self._lio_feedback_branch = None
        self._tracking_lidar_validator.clear()
        self._last_tracking_lidar_validation = None
        self._last_lio_lidar_submap_keyframe_count = 0
        self._last_lio_local_map_source = "gaussian"
        self._robust_icp_model_sse = None
        self._robust_icp_model_samples = 0
        self._last_robust_icp_threshold = float("nan")
        self._lidar_motion_bootstrap = None
        self._lidar_icp_points_cache.clear()
        self.lio_bg_history = []
        self.lio_bg_converged_logged = False
        self.lio_bg_last_state = False
        self.lio_rot_consistency_switched_logged = False
        # remove everything from the queues
        while not self.backend_queue.empty():
            self.backend_queue.get()

        # Initialise the frame at the ground truth pose
        viewpoint.update_RT(viewpoint.R_gt, viewpoint.T_gt)

        self.kf_indices = []
        depth_map = self.add_new_keyframe(cur_frame_idx, init=True)
        self.request_init(cur_frame_idx, viewpoint, depth_map)
        self.reset = False

    def _evaluate_keyframe_candidate(
        self, cur_frame_idx, render_pkg, last_keyframe_idx=None, *, schedule_precheck=False
    ):
        if last_keyframe_idx is None:
            last_keyframe_idx = self._tracking_keyframe_reference_idx()
        if last_keyframe_idx is None:
            raise RuntimeError(
                "No keyframe with synchronized visibility is available for candidate evaluation."
            )
        kf_policy = self._keyframe_policy(cur_frame_idx, last_keyframe_idx)
        check_time = (
            cur_frame_idx - last_keyframe_idx
        ) >= int(kf_policy["kf_interval"])
        if render_pkg.get("render_failed", False):
            curr_visibility = torch.zeros_like(
                self.occ_aware_visibility[last_keyframe_idx]
            ).long()
            if self.config["Training"].get("lio_debug", True):
                Log(
                    "Keyframe forced because Gaussian render returned no active points: "
                    f"frame={int(cur_frame_idx)}, "
                    f"last_kf={int(last_keyframe_idx)}",
                    tag="Frontend",
                )
            create_kf = True
            if self.config["Training"].get("lio_tracking_keyframe_interval", 0):
                from main.lio.lio_keyframe_schedule import candidate
                create_kf = candidate(self, cur_frame_idx, last_keyframe_idx, create_kf,
                    precheck=schedule_precheck, render_failed=True)
            return curr_visibility, create_kf
        curr_visibility = (render_pkg["n_touched"] > 0).long()
        if self.config["Training"].get(
            "force_all_frames_keyframes", False
        ):
            if self.config["Training"].get("lio_debug", True):
                Log(
                    "Keyframe forced by all-frames mode: "
                    f"frame={int(cur_frame_idx)}, "
                    f"last_kf={int(last_keyframe_idx)}",
                    tag="Frontend",
                )
            create_kf = True
            if self.config["Training"].get("lio_tracking_keyframe_interval", 0):
                from main.lio.lio_keyframe_schedule import candidate
                create_kf = candidate(self, cur_frame_idx, last_keyframe_idx, create_kf,
                    precheck=schedule_precheck, forced=True)
            return curr_visibility, create_kf
        create_kf, kf_debug = self.is_keyframe(
            cur_frame_idx,
            last_keyframe_idx,
            curr_visibility,
            self.occ_aware_visibility,
            kf_policy=kf_policy,
            return_debug=True,
        )
        if len(self.current_window) < self.window_size:
            point_ratio = self._visibility_overlap_ratio(
                curr_visibility,
                self.occ_aware_visibility.get(last_keyframe_idx, None),
                context=f"evaluate_keyframe_candidate:frame_{int(cur_frame_idx)}",
            )
            if point_ratio is not None:
                create_kf = check_time and point_ratio < float(kf_policy["kf_overlap"])
        if self.single_thread:
            create_kf = check_time and create_kf
        force_keyframe = self._should_force_keyframe(cur_frame_idx, last_keyframe_idx)
        if force_keyframe:
            create_kf = True
        if self.config["Training"].get("lio_tracking_keyframe_interval", 0):
            from main.lio.lio_keyframe_schedule import candidate
            create_kf = candidate(self, cur_frame_idx, last_keyframe_idx, create_kf,
                precheck=schedule_precheck, rotation=bool(kf_debug["rotation_check"]),
                forced=bool(force_keyframe))
        if self.config["Training"].get("lio_debug", True):
            Log(
                "Keyframe decision stats: "
                f"frame={int(cur_frame_idx)}, "
                f"last_kf={int(last_keyframe_idx)}, "
                f"dist={float(kf_debug['dist']):.4f}m, "
                f"dist_past={float(kf_debug['dist_past']):.4f}m, "
                f"kf_translation_depth={float(kf_debug['kf_translation_depth']):.4f}m, "
                f"kf_min_translation_depth={float(kf_debug['kf_min_translation_depth']):.4f}m, "
                f"point_ratio_2={float(kf_debug['point_ratio_2']):.4f}, "
                f"kf_overlap={float(kf_debug['kf_overlap']):.4f}, "
                f"rotation_check={bool(kf_debug['rotation_check'])}, "
                f"dist_check={bool(kf_debug['dist_check'])}, "
                f"dist_check2={bool(kf_debug['dist_check2'])}, "
                f"check_time={bool(check_time)}, "
                f"force_keyframe={bool(force_keyframe)}, "
                f"create_kf={bool(create_kf)}",
                tag="Frontend",
            )
        return curr_visibility, create_kf

    def _measured_visibility_pair(self, visibility_a, visibility_b):
        """Use the same static, measured row population for both overlap masks."""
        model = getattr(self, "gaussians", None)
        if model is None:
            return visibility_a, visibility_b
        row_count = visibility_a.numel()
        device = visibility_a.device
        excluded = getattr(model, "_monocular_depth_seed", None)
        if excluded is not None and excluded.numel() == row_count:
            excluded = excluded.to(device=device, dtype=torch.bool).reshape(-1)
        else:
            excluded = None
        training = self.config.get("Training", {})
        if (training.get("use_dynamic_gaussians", False)
                and training.get("dynamic_measured_keyframe_overlap", False)):
            dynamic = getattr(model, "dygs", None)
            if dynamic is not None and dynamic.numel() == row_count:
                dynamic = dynamic.to(device=device, dtype=torch.bool).reshape(-1)
                excluded = dynamic if excluded is None else excluded | dynamic
        if excluded is None:
            return visibility_a, visibility_b
        # Candidate masks have snapshot row order after visibility expansion.
        # Mask both in place conceptually, retaining their shape and row ordering.
        # This also avoids constructing two compacted index arrays on CUDA.
        excluded = excluded.reshape_as(visibility_a)
        return (torch.logical_and(visibility_a, ~excluded),
                torch.logical_and(visibility_b, ~excluded.reshape_as(visibility_b)))

    def _visibility_overlap_ratio(self, visibility_a, visibility_b, context=""):
        if visibility_a is None or visibility_b is None:
            return None
        if visibility_b.device != visibility_a.device:
            visibility_b = visibility_b.to(device=visibility_a.device)
        if visibility_a.numel() != visibility_b.numel():
            if self.config["Training"].get("lio_debug", True):
                Log(
                    "Skipping visibility-overlap check due to mismatched visibility sizes: "
                    f"context={context}, "
                    f"len_a={int(visibility_a.numel())}, "
                    f"len_b={int(visibility_b.numel())}",
                    tag="Frontend",
                )
            return None
        training = self.config["Training"]
        chunk = int(training.get("frontend_visibility_count_chunk_size", 0))
        minimum = int(training.get("frontend_visibility_count_min_points", 0))
        if chunk > 0 and visibility_a.numel() >= max(chunk, minimum):
            from main.mapping.visibility_overlap_counts import overlap_counts

            intersection, denominator = overlap_counts(
                visibility_a, visibility_b, getattr(self, "gaussians", None), training, chunk,
                simpson=False,
            )
            if int(denominator.item()) <= 0:
                return visibility_a.new_tensor(1.0, dtype=torch.float32)
            return intersection.float() / denominator.float()
        visibility_a, visibility_b = self._measured_visibility_pair(visibility_a, visibility_b)
        union = torch.logical_or(visibility_a, visibility_b).count_nonzero()
        if int(union.item()) <= 0:
            return visibility_a.new_tensor(1.0, dtype=torch.float32)
        intersection = torch.logical_and(visibility_a, visibility_b).count_nonzero()
        return intersection.float() / union.float()

    def _visibility_szymkiewicz_simpson_ratio(
        self, visibility_a, visibility_b, context=""
    ):
        if visibility_a is None or visibility_b is None:
            return None
        if visibility_b.device != visibility_a.device:
            visibility_b = visibility_b.to(device=visibility_a.device)
        if visibility_a.numel() != visibility_b.numel():
            if self.config["Training"].get("lio_debug", True):
                Log(
                    "Skipping visibility window-overlap check due to mismatched visibility sizes: "
                    f"context={context}, "
                    f"len_a={int(visibility_a.numel())}, "
                    f"len_b={int(visibility_b.numel())}",
                    tag="Frontend",
                )
            return None
        training = self.config["Training"]
        chunk = int(training.get("frontend_visibility_count_chunk_size", 0))
        minimum = int(training.get("frontend_visibility_count_min_points", 0))
        if chunk > 0 and visibility_a.numel() >= max(chunk, minimum):
            from main.mapping.visibility_overlap_counts import overlap_counts

            intersection, denominator = overlap_counts(
                visibility_a, visibility_b, getattr(self, "gaussians", None), training, chunk,
                simpson=True,
            )
            if int(denominator.item()) <= 0:
                return visibility_a.new_tensor(1.0, dtype=torch.float32)
            return intersection.float() / denominator.float()
        visibility_a, visibility_b = self._measured_visibility_pair(visibility_a, visibility_b)
        denom = min(
            int(visibility_a.count_nonzero().item()),
            int(visibility_b.count_nonzero().item()),
        )
        if denom <= 0:
            return visibility_a.new_tensor(1.0, dtype=torch.float32)
        intersection = torch.logical_and(visibility_a, visibility_b).count_nonzero()
        return intersection.float() / float(denom)

    def _should_force_keyframe(self, cur_frame_idx, last_keyframe_idx):
        force_interval = int(
            self.config["Training"].get("force_keyframe_interval", 0)
        )
        if force_interval <= 0:
            return False
        return (int(cur_frame_idx) - int(last_keyframe_idx)) >= force_interval

    def is_keyframe(
        self,
        cur_frame_idx,
        last_keyframe_idx,
        cur_frame_visibility_filter,
        occ_aware_visibility,
        kf_policy=None,
        return_debug=False,
    ):
        kf_translation = self.config["Training"]["kf_translation"]
        kf_min_translation = self.config["Training"]["kf_min_translation"]
        if kf_policy is None:
            kf_policy = self._keyframe_policy(cur_frame_idx, last_keyframe_idx)
        kf_overlap = float(kf_policy["kf_overlap"])
        kf_rotation_deg = float(kf_policy["kf_rotation_deg"])

        curr_frame = self.cameras[cur_frame_idx]
        last_kf = self.cameras[last_keyframe_idx]
        pose_CW = getWorld2View2(curr_frame.R, curr_frame.T)
        last_kf_CW = getWorld2View2(last_kf.R, last_kf.T)
        last_kf_WC = torch.linalg.inv(last_kf_CW)
        dist = torch.norm((pose_CW @ last_kf_WC)[0:3, 3])
        dist_check = dist > kf_translation * self.median_depth
        dist_check2 = dist > kf_min_translation * self.median_depth
        
        dist_check = False
        dist_past = 0.0
        if cur_frame_idx - 1 in self.cameras:
            curr_frame_past = self.cameras[cur_frame_idx - 1]
            pose_past_CW = getWorld2View2(curr_frame_past.R, curr_frame_past.T)
            dist_past = torch.norm((pose_past_CW @ last_kf_WC)[0:3, 3])
            dist_check = dist_past > kf_translation

        point_ratio_2 = self._visibility_overlap_ratio(
            cur_frame_visibility_filter,
            occ_aware_visibility.get(last_keyframe_idx, None),
            context=f"is_keyframe:frame_{int(cur_frame_idx)}",
        )
        if point_ratio_2 is None:
            point_ratio_2 = cur_frame_visibility_filter.new_tensor(
                1.0, dtype=torch.float32
            )
        rotation_check = float(kf_policy["rot_deg"]) > kf_rotation_deg
        create_kf = rotation_check or (
            (point_ratio_2 < kf_overlap and dist_check2) or dist_check
        )
        if not return_debug:
            return create_kf
        return create_kf, {
            "dist": float(dist.item()),
            "dist_past": float(dist_past),
            "kf_translation_depth": float((kf_translation * self.median_depth).item()),
            "kf_min_translation_depth": float(
                (kf_min_translation * self.median_depth).item()
            ),
            "point_ratio_2": float(point_ratio_2.item()),
            "kf_overlap": float(kf_overlap),
            "rotation_check": bool(rotation_check),
            "dist_check": bool(dist_check.item()),
            "dist_check2": bool(dist_check2.item()),
        }

    def _keyframe_policy(self, cur_frame_idx, last_keyframe_idx):
        training_cfg = self.config["Training"]
        curr_frame = self.cameras[cur_frame_idx]
        last_kf = self.cameras[last_keyframe_idx]
        pose_CW = getWorld2View2(curr_frame.R, curr_frame.T).detach().cpu().numpy()
        last_kf_CW = getWorld2View2(last_kf.R, last_kf.T).detach().cpu().numpy()
        rel_pose = pose_CW @ np.linalg.inv(last_kf_CW)
        rot_deg = float(np.rad2deg(self._rotation_angle_np(rel_pose)))

        base_interval = int(training_cfg.get("kf_interval", 5))
        base_overlap = float(training_cfg.get("kf_overlap", 0.9))
        rotation_trigger_deg = float(training_cfg.get("kf_rotation_deg", 3.0))
        use_turn_adaptive = bool(training_cfg.get("use_turn_keyframe_adaptive", True))
        is_turning = use_turn_adaptive and rot_deg > rotation_trigger_deg

        effective_interval = base_interval
        effective_overlap = base_overlap
        if is_turning:
            effective_interval = max(
                1,
                int(round(base_interval * float(training_cfg.get("turn_kf_interval_scale", 0.6)))),
            )
            effective_overlap = min(
                0.99,
                base_overlap + float(training_cfg.get("turn_kf_overlap_boost", 0.05)),
            )

        recent_track_delta_r_reject = (
            int(cur_frame_idx) - int(self._last_track_delta_r_reject_frame)
        ) <= int(training_cfg.get("track_delta_r_keyframe_boost_frames", 0))
        if recent_track_delta_r_reject:
            effective_interval = max(
                1,
                int(
                    round(
                        effective_interval
                        * float(
                            training_cfg.get(
                                "track_delta_r_kf_interval_scale",
                                training_cfg.get("turn_kf_interval_scale", 0.6),
                            )
                        )
                    )
                ),
            )
            effective_overlap = min(
                0.99,
                effective_overlap
                + float(
                    training_cfg.get(
                        "track_delta_r_kf_overlap_boost",
                        training_cfg.get("turn_kf_overlap_boost", 0.05),
                    )
                ),
            )

        recent_rot_gap_boost = (
            int(cur_frame_idx) - int(self._last_rot_gap_keyframe_boost_frame)
        ) <= int(
            training_cfg.get(
                "rot_gap_keyframe_boost_frames",
                training_cfg.get("track_delta_r_keyframe_boost_frames", 0),
            )
        )
        if recent_rot_gap_boost:
            effective_interval = max(
                1,
                int(
                    round(
                        effective_interval
                        * float(
                            training_cfg.get(
                                "rot_gap_kf_interval_scale",
                                training_cfg.get(
                                    "track_delta_r_kf_interval_scale",
                                    training_cfg.get("turn_kf_interval_scale", 0.6),
                                ),
                            )
                        )
                    )
                ),
            )
            effective_overlap = min(
                0.99,
                effective_overlap
                + float(
                    training_cfg.get(
                        "rot_gap_kf_overlap_boost",
                        training_cfg.get(
                            "track_delta_r_kf_overlap_boost",
                            training_cfg.get("turn_kf_overlap_boost", 0.05),
                        ),
                    )
                ),
            )

        return {
            "rot_deg": rot_deg,
            "is_turning": bool(is_turning),
            "recent_track_delta_r_reject": bool(recent_track_delta_r_reject),
            "recent_rot_gap_boost": bool(recent_rot_gap_boost),
            "kf_interval": int(effective_interval),
            "kf_overlap": float(effective_overlap),
            "kf_rotation_deg": rotation_trigger_deg,
        }

    def add_to_window(
        self, cur_frame_idx, cur_frame_visibility_filter, occ_aware_visibility, window
    ):
        N_dont_touch = 2
        window = [cur_frame_idx] + window
        # remove frames which has little overlap with the current frame
        curr_frame = self.cameras[cur_frame_idx]
        to_remove = []
        removed_frame = None
        for i in range(N_dont_touch, len(window)):
            kf_idx = window[i]
            # szymkiewicz–simpson coefficient
            point_ratio_2 = self._visibility_szymkiewicz_simpson_ratio(
                cur_frame_visibility_filter,
                occ_aware_visibility.get(kf_idx, None),
                context=f"add_to_window:frame_{int(cur_frame_idx)}:kf_{int(kf_idx)}",
            )
            if point_ratio_2 is None:
                continue
            cut_off = (
                self.config["Training"]["kf_cutoff"]
                if "kf_cutoff" in self.config["Training"]
                else 0.4
            )
            if not self.initialized:
                cut_off = self.config["Training"].get("init_kf_cutoff", cut_off)
            if point_ratio_2 <= cut_off:
                to_remove.append(kf_idx)

        if to_remove:
            window.remove(to_remove[-1])
            removed_frame = to_remove[-1]
        kf_0_WC = torch.linalg.inv(getWorld2View2(curr_frame.R, curr_frame.T))

        if len(window) > self.config["Training"]["window_size"]:
            # we need to find the keyframe to remove...
            inv_dist = []
            for i in range(N_dont_touch, len(window)):
                inv_dists = []
                kf_i_idx = window[i]
                kf_i = self.cameras[kf_i_idx]
                kf_i_CW = getWorld2View2(kf_i.R, kf_i.T)
                for j in range(N_dont_touch, len(window)):
                    if i == j:
                        continue
                    kf_j_idx = window[j]
                    kf_j = self.cameras[kf_j_idx]
                    kf_j_WC = torch.linalg.inv(getWorld2View2(kf_j.R, kf_j.T))
                    T_CiCj = kf_i_CW @ kf_j_WC
                    inv_dists.append(1.0 / (torch.norm(T_CiCj[0:3, 3]) + 1e-6).item())
                T_CiC0 = kf_i_CW @ kf_0_WC
                k = torch.sqrt(torch.norm(T_CiC0[0:3, 3])).item()
                inv_dist.append(k * sum(inv_dists))

            idx = np.argmax(inv_dist)
            removed_frame = window[N_dont_touch + idx]
            window.remove(removed_frame)

        return window, removed_frame

    @timed_stage("camera_send")
    def _put_backend_camera_message(self, message):
        from main.depth.monocular_static_depth import dense_depth_enabled, dense_depth_settings
        from main.depth.online_sky_cleanup import semantic_sky_enabled

        depth_settings = dense_depth_settings(self.config)
        use_seed_reference = (
            message[0] == "keyframe"
            and depth_settings.get("geometry_frontend_seed_reference", False)
            and depth_settings.get("correction_method") != "none"
            and dense_depth_enabled(self.config)
        )
        if self.config.get('Training', {}).get('use_loop_closure', False):
            from main.loop.loop_runtime import prepare_camera
            message = prepare_camera(self, message)
        elif self._camera_cache.enabled or use_seed_reference:
            started = time.perf_counter()
            message = list(message)
            message[2] = cpu_camera_snapshot(message[2])
            self._camera_cache.transport_calls += 1
            self._camera_cache.transport_ms += (time.perf_counter() - started) * 1000.0
        if use_seed_reference:
            from main.depth.monocular_seed_geometry import tracked_seed_reference

            packet = message[2]
            packet._monocular_seed_reference = tracked_seed_reference(
                self.cameras, getattr(self, "_monocular_seed_sky_masks", {}),
                int(message[1]), int(getattr(packet, "loop_pose_version", 0)), self.config,
            )
        observation = getattr(self, "_online_sky_observation", None)
        mapping_mask = message[0] in ("init", "keyframe") or (
            message[0] == "nonkeyframe"
            and (dense_depth_enabled(self.config) or semantic_sky_enabled(self.config)))
        if observation is not None and mapping_mask:
            uid, mask = observation
            if uid != int(message[1]):
                raise RuntimeError(f"Sky mask for {uid} does not match camera {message[1]}")
            message = [*message, mask]
        self.backend_queue.put(message)

    @timed_stage("camera_cache")
    def _maintain_frontend_camera_cache(self, cur_frame_idx):
        cache = self._camera_cache
        if not cache.enabled:
            return
        # Previous frame supports ICP/optical flow; local-window images support
        # tracking/keyframe decisions. Other historical reads accept CPU data.
        protected = set(self.current_window)
        protected.update((cur_frame_idx, cur_frame_idx - self.use_every_n_frames))
        if self.kf_indices:
            protected.add(self.kf_indices[-1])
        protected.intersection_update(self.cameras)
        cache.maintain(self.cameras, protected, self.device)
        if cache.calls == 1 or cache.calls % cache.log_every == 0:
            Log(cache.summary(self.cameras, protected), tag="Frontend")

    def request_keyframe(self, cur_frame_idx, viewpoint, current_window, depthmap):
        msg = ["keyframe", cur_frame_idx, viewpoint, current_window, depthmap]
        self._put_backend_camera_message(msg)
        self.requested_keyframe += 1

    def request_nonkeyframe_mapping(
        self, cur_frame_idx, viewpoint, current_window
    ):
        self._put_backend_camera_message(
            ["nonkeyframe", cur_frame_idx, viewpoint, list(current_window)]
        )
        self.requested_nonkeyframe_mapping += 1
        self._pending_nonkeyframe_mapping_wait_start_frame = int(cur_frame_idx)

    def _request_extra_backend_mapping_if_needed(
        self,
        frame_idx,
        trigger_r_deg,
        source_tag,
        log_name="obs_r",
        trigger_fitness=None,
        fitness_name="observation fitness",
    ):
        training_cfg = self.config["Training"]
        use_high_rotation = training_cfg.get(
            "use_lio_high_obs_rotation_extra_backend_mapping", False
        )
        use_low_fitness = training_cfg.get(
            "use_lio_obs_low_fitness_extra_backend_mapping", False
        )
        if not use_high_rotation and not use_low_fitness:
            return
        if not self.initialized:
            return
        trigger_reason = None
        threshold_deg = float(
            training_cfg.get("lio_high_obs_rotation_extra_mapping_deg", 5.0)
        )
        low_fitness_threshold = float(
            training_cfg.get(
                "lio_obs_low_fitness_extra_mapping_fitness_threshold", 0.5
            )
        )
        if source_tag == "direct_scan_to_map_eskf":
            from main.lio.lio_plane_diagnostics import downstream_fitness_threshold
            low_fitness_threshold = downstream_fitness_threshold(
                self, frame_idx, low_fitness_threshold
            )
        if use_high_rotation and float(trigger_r_deg) > threshold_deg:
            trigger_reason = "high_obs_rotation"
        if (
            trigger_reason is None
            and use_low_fitness
            and trigger_fitness is not None
            and float(trigger_fitness) < low_fitness_threshold
        ):
            trigger_reason = "low_fitness"
        if trigger_reason is None:
            return
        cooldown_frames = int(
            training_cfg.get("lio_high_obs_rotation_extra_mapping_cooldown", 5)
        )
        frame_idx = int(frame_idx)
        if frame_idx - int(self._last_high_obs_rotation_extra_map_frame) < cooldown_frames:
            return
        if self.requested_keyframe > 0:
            return
        if self.backend_queue is None or not self.backend_queue.empty():
            return
        extra_iters = int(
            training_cfg.get("lio_high_obs_rotation_extra_mapping_iters", 10)
        )
        if extra_iters <= 0:
            return
        self.backend_queue.put(
            [
                "map",
                frame_idx,
                extra_iters,
                f"{source_tag}_{trigger_reason}",
            ]
        )
        if self._should_wait_for_extra_backend_mapping():
            self.requested_extra_mapping += 1
        self._last_high_obs_rotation_extra_map_frame = frame_idx
        if training_cfg.get("lio_debug", True):
            if trigger_reason == "high_obs_rotation":
                Log(
                    "Requested extra backend mapping for high scan-to-map rotation: "
                    f"frame={frame_idx}, "
                    f"{str(log_name)}={float(trigger_r_deg):.3f}deg, "
                    f"threshold={threshold_deg:.3f}deg, "
                    f"iters={extra_iters}, "
                    f"source={source_tag}",
                    tag="Frontend",
                )
            else:
                Log(
                    f"Requested extra backend mapping for low {fitness_name}: "
                    f"frame={frame_idx}, "
                    f"fitness={float(trigger_fitness):.4f}, "
                    f"threshold={low_fitness_threshold:.4f}, "
                    f"iters={extra_iters}, "
                    f"source={source_tag}",
                    tag="Frontend",
                )

    def _request_backend_mapping(
        self,
        frame_idx,
        extra_iters,
        reason,
        cooldown_frames=None,
    ):
        if not self.initialized:
            return False
        if extra_iters <= 0:
            return False
        frame_idx = int(frame_idx)
        if cooldown_frames is None:
            cooldown_frames = int(
                self.config["Training"].get(
                    "track_delta_r_extra_mapping_cooldown",
                    self.config["Training"].get(
                        "lio_high_obs_rotation_extra_mapping_cooldown", 5
                    ),
                )
            )
        if frame_idx - int(self._last_high_obs_rotation_extra_map_frame) < cooldown_frames:
            return False
        if self.requested_keyframe > 0:
            return False
        if self.backend_queue is None or not self.backend_queue.empty():
            return False
        self.backend_queue.put(["map", frame_idx, int(extra_iters), str(reason)])
        if self._should_wait_for_extra_backend_mapping():
            self.requested_extra_mapping += 1
        self._last_high_obs_rotation_extra_map_frame = frame_idx
        if self.config["Training"].get("lio_debug", True):
            Log(
                "Requested extra backend mapping: "
                f"frame={frame_idx}, "
                f"iters={int(extra_iters)}, "
                f"reason={reason}",
                tag="Frontend",
            )
        return True

    def request_init(self, cur_frame_idx, viewpoint, depth_map):
        msg = ["init", cur_frame_idx, viewpoint, depth_map]
        self._put_backend_camera_message(msg)
        self.requested_init = True

    @timed_stage("sync_apply")
    @latency_operation("sync")
    def sync_backend(self, data):
        loop_correction = (data[5].get('correction') if len(data) > 5
                           and isinstance(data[5], dict) else None)
        loop_old_state = None
        loop_old_cameras = {}
        if len(data) > 5 and isinstance(data[5], dict) and 'loop_version' in data[5]:
            from main.loop.loop_runtime import check_frontend_packet
            if not check_frontend_packet(self, data):
                return
        if loop_correction:
            import copy
            loop_old_state = copy.deepcopy(self.lio_state)
            loop_old_cameras = {int(k): self._camera_to_T_w_c_np(v).copy()
                                for k, v in self.cameras.items()}
        gaussian_target_device = (
            "cpu" if self._use_tracking_visible_gaussian_gpu_subset() else self.device
        )
        occ_target_device = (
            "cpu" if self._use_tracking_visible_gaussian_gpu_subset() else self.device
        )
        owned_snapshot_previous = None
        owned_snapshot_requested = (
            self.config['Training'].get('use_lio_static_candidate_cache', False)
            or self.config['Training'].get('tracking_distance_prepare_cache', False)
        )
        if owned_snapshot_requested:
            from main.runtime.owned_cpu_snapshot import (
                before_owned_cpu_snapshot_move, invalidate_owned_cpu_snapshot,
            )
            invalidate_owned_cpu_snapshot(self, 'sync_backend_begin')
            owned_snapshot_previous = before_owned_cpu_snapshot_move(data[1])
        with latency_phase(self, "sync_snapshot_move"):
            self.gaussians = move_obj_to_device(data[1], gaussian_target_device)
        with latency_phase(self, "sync_visibility_move"):
            occ_aware_visibility = move_obj_to_device(data[2], occ_target_device)
        keyframes = data[3]
        self.backend_slam_initialized = bool(data[4]) if len(data) > 4 else False
        self.occ_aware_visibility = occ_aware_visibility
        self._frontend_gaussian_sync_version += 1
        latency_count(self, "subset_cache_invalidation_backend_sync")
        with latency_phase(self, "sync_cache_release"):
            self._clear_tracking_render_gaussians_cache()
        if data[0] == "init":
            self._chunk_motion_predictor = None

        lio_camera_before = None
        if self.lio_state is not None:
            last_uid = int(self.lio_state.get("last_uid", -1))
            if last_uid in self.cameras:
                lio_camera_before = self._camera_to_T_w_c_np(self.cameras[last_uid])

        # Cache only this packet's poses. A duplicate payload is a no-op only
        # while the camera still equals its last committed value; tracking or
        # a new backend correction invalidates that match automatically.
        pose_cache = getattr(self, "_backend_pose_sync_cache", {}) if data[0] != "init" else {}
        next_pose_cache = {}
        old_keyframe_w2c = {}
        new_keyframe_w2c = {}
        for kf_id, kf_R, kf_T in keyframes:
            kf_id = int(kf_id)
            if kf_id in self.cameras:
                old_keyframe_w2c[kf_id] = self._pose_to_w2c_np(self.cameras[kf_id])
            kf_R_np = move_obj_to_device(kf_R, "cpu").detach().numpy()
            kf_T_np = move_obj_to_device(kf_T, "cpu").detach().numpy()
            new_w2c = np.eye(4, dtype=np.float64)
            new_w2c[:3, :3] = np.asarray(kf_R_np, dtype=np.float64)
            new_w2c[:3, 3] = np.asarray(kf_T_np, dtype=np.float64)
            previous = pose_cache.get(kf_id)
            current = old_keyframe_w2c.get(kf_id)
            unchanged = np.array_equal(current, new_w2c) or (
                previous is not None and np.array_equal(previous[0], new_w2c)
                and np.array_equal(previous[1], current))
            if not unchanged:
                kf_R = move_obj_to_device(kf_R, self.device)
                kf_T = move_obj_to_device(kf_T, self.device)
                self.cameras[kf_id].update_RT(
                    kf_R.clone(), kf_T.clone(), source="frontend_sync_backend_keyframe")
            self.cameras[kf_id].reset_pose_deltas()
            # Propagate the pose actually accepted/sanitized by Camera, not the
            # raw packet. Otherwise repeat packets reapply its rounding error
            # to every non-keyframe attached to this anchor.
            committed = current if unchanged else self._pose_to_w2c_np(self.cameras[kf_id])
            new_keyframe_w2c[kf_id] = committed
            next_pose_cache[kf_id] = (new_w2c, committed)
        self._backend_pose_sync_cache = next_pose_cache

        corrected_non_kf = 0
        skipped_non_kf = 0
        if self.config["Training"].get(
            "apply_backend_pose_correction_to_nonkeyframes", False
        ) or loop_correction:
            corrected_non_kf, skipped_non_kf = self._apply_backend_pose_correction_to_nonkeyframes(
                old_keyframe_w2c,
                new_keyframe_w2c,
            )
            if (
                corrected_non_kf > 0 or skipped_non_kf > 0
            ) and self.config["Training"].get("lio_debug", True):
                Log(
                    "Applied backend pose correction to non-keyframes: "
                    f"corrected={int(corrected_non_kf)}, "
                    f"skipped={int(skipped_non_kf)}, "
                    f"updated_keyframes={len(new_keyframe_w2c)}",
                    tag="Frontend",
                )

        if lio_camera_before is not None:
            last_uid = int(self.lio_state.get("last_uid", -1))
            if last_uid in self.cameras:
                from main.lio.lio_backend_sync import synchronize_backend_pose, log_backend_sync
                T_w_c = self._camera_to_T_w_c_np(self.cameras[last_uid])
                sync_record = synchronize_backend_pose(
                    self.lio_state, T_w_c, self.config["Training"],
                    camera_before=lio_camera_before, loop_correction=bool(loop_correction))
                self._lio_update_pose_cache()
                log_backend_sync(self, sync_record, data[0], Log)

        if loop_correction:
            from main.loop.loop_runtime import finish_frontend_correction
            finish_frontend_correction(self, data, loop_old_state, loop_old_cameras)
        if len(data) > 5 and isinstance(data[5], dict) and "dynamic_obj_poses" in data[5]:
            from main.dynamic.dynamic_object_backend import apply_dynamic_pose_packet
            apply_dynamic_pose_packet(
                self.cameras, data[5]["dynamic_obj_poses"], self.device,
                pose_status=data[5].get("dynamic_pose_status"))
        if owned_snapshot_requested:
            from main.runtime.owned_cpu_snapshot import certify_owned_cpu_snapshot_after_sync
            certify_owned_cpu_snapshot_after_sync(self, owned_snapshot_previous)

    def _accept_nonkeyframe_cached(self, data):
        """Install the acknowledged frame's object observation before cleanup."""
        completed_uid = int(data[1])
        expected_uid = int(self._pending_nonkeyframe_mapping_wait_start_frame)
        if expected_uid >= 0 and completed_uid != expected_uid:
            raise RuntimeError(
                "Non-keyframe acknowledgement UID mismatch: "
                f"expected={expected_uid}, received={completed_uid}")
        metadata = data[2] if len(data) > 2 and isinstance(data[2], dict) else {}
        if "dynamic_obj_poses" in metadata:
            packet = metadata["dynamic_obj_poses"]
            if any(int(uid) != completed_uid for uid in packet):
                raise RuntimeError("Non-keyframe object poses belong to a different frame")
            from main.dynamic.dynamic_object_backend import apply_dynamic_pose_packet
            apply_dynamic_pose_packet(
                self.cameras, packet, self.device,
                pose_status=metadata.get("dynamic_pose_status"))
        return completed_uid

    def cleanup(self, cur_frame_idx):
        self.cameras[cur_frame_idx].clean()
        if cur_frame_idx % 10 == 0:
            torch.cuda.empty_cache()

    def _report_pipeline_timing(self, frame, final=False):
        message = self._stage_timer.report(frame, final=final)
        if message is None:
            return
        Log(message, tag="PipelineTiming")
        report_frontend_latency(self, frame, final=final)
        # FIFO marker: the backend reports after all preceding frame requests.
        # This is diagnostic only; it requests no mapping and needs no reply.
        self.backend_queue.put(["timing_report", int(frame), bool(final)])

    def _observe_sam2_dynamic(self, viewpoint):
        if not self.config.get('Training', {}).get('use_sam2_dynamic', False):
            return None
        from main.dynamic.sam2_frontend import observe_sam2_dynamic
        self._sam2_logger = Log
        with stage(self, 'sam2_dynamic', synchronize=False):
            return observe_sam2_dynamic(self, viewpoint)

    def close_sam2_dynamic(self):
        session = getattr(self, '_sam2_dynamic_session', None)
        if session is not None:
            session.close()

    @staticmethod
    def _prepare_prefetched_observations(viewpoint, sky_stream, sam2_session):
        if sky_stream is not None:
            viewpoint._prefetched_sky_mask = sky_stream.process_camera(viewpoint)
        if sam2_session is not None:
            sam2_session.observe(viewpoint)

    def _observe_online_sky(self, viewpoint, output_directory=None):
        if hasattr(viewpoint, '_prefetched_sky_mask'):
            mask = viewpoint._prefetched_sky_mask
            del viewpoint._prefetched_sky_mask
        else:
            from main.depth.online_sky_cleanup import online_sky_enabled, sky_settings
            from main.depth.monocular_static_depth import dense_depth_enabled

            if not (output_directory is not None or online_sky_enabled(self.config)
                    or dense_depth_enabled(self.config)):
                return
            from main.depth.final_sky_masks import SkyMaskStream

            if not hasattr(self, "_online_sky_stream"):
                self._online_sky_stream = SkyMaskStream(self.config, sky_settings(self.config))
            mask = self._online_sky_stream.process_camera(viewpoint)
        uid = int(viewpoint.uid)
        self._online_sky_observation = (uid, mask)
        if output_directory is not None:
            atomic_write_image(output_directory / f"{uid:010d}.png", mask.astype(np.uint8) * 255)

    def run(self):
        try:
            return self._run_main()
        finally:
            try:
                prefetch = getattr(self, "_frontend_camera_prefetch", None)
                if prefetch is not None:
                    self._frontend_camera_prefetch = None
                    prefetch.close()
                    Log(f"CameraPrefetch scheduled={prefetch.scheduled} consumed={prefetch.consumed} "
                        f"load_s={prefetch.load_s:.3f} join_s={prefetch.join_s:.3f} "
                        f"prepared_s={prefetch.prepared_s:.3f} "
                        f"finish_wait_s={prefetch.finish_wait_s:.3f}", tag="Frontend")
            finally:
                self.close_sam2_dynamic()
                stream = getattr(self, "_online_sky_stream", None)
                if stream is not None:
                    stream.close()

    def _run_main(self):
        self._stage_timer.start()
        self._memory_pressure_reclaimer.announce(Log)
        cur_frame_idx = 0
        total_frames = len(self.dataset)
        projection_matrix = getProjectionMatrix2(
            znear=0.01,
            zfar=100.0,
            fx=self.dataset.fx,
            fy=self.dataset.fy,
            cx=self.dataset.cx,
            cy=self.dataset.cy,
            W=self.dataset.width,
            H=self.dataset.height,
        ).transpose(0, 1)
        projection_matrix = projection_matrix.to(device=self.device)
        prefetch = None
        training = getattr(self, "config", {}).get("Training", {})
        from main.depth.monocular_static_depth import dense_depth_enabled, dense_depth_settings
        from utils.render_metrics import sam2_sky_mask_directory

        sky_mask_output = sam2_sky_mask_directory(self.config, self.save_dir, for_export=True)
        dense_depth_active = dense_depth_enabled(self.config)
        depth_settings = dense_depth_settings(self.config)
        use_seed_reference = (
            dense_depth_active
            and depth_settings.get("geometry_frontend_seed_reference", False)
            and depth_settings.get("correction_method") != "none"
        )
        prefetch_sam2 = bool(training.get("frontend_prefetch_sam2", False))
        prefetch_sky = bool(training.get("frontend_prefetch_sky", False))
        if training.get("frontend_prefetch_camera", False):
            from utils.dataset import KITTIDataset
            if (type(self.dataset) is KITTIDataset
                    and getattr(self.dataset, "lidar_extrinsic", None) is not None
                    and torch.device(self.device) == torch.device(self.dataset.device)):
                from tracking.frontend_camera_prefetch import FrontendCameraPrefetch
                # Use the original stream even in the producer thread. The
                # projection is already queued on it; the frontend will
                # consume all Camera tensors on the same stream.
                stream = torch.cuda.current_stream(self.device)
                prefetch = FrontendCameraPrefetch(
                    lambda uid: Camera.init_from_dataset(self.dataset, uid, projection_matrix),
                    total_frames, context=lambda: torch.cuda.stream(stream))
                self._frontend_camera_prefetch = prefetch
        tic = torch.cuda.Event(enable_timing=True)
        toc = torch.cuda.Event(enable_timing=True)

        while True:
            if self.frontend_queue.empty():
                from main.runtime.backend_health import ensure_backend_alive
                try:
                    ensure_backend_alive(self, cur_frame_idx)
                except RuntimeError:
                    self._finish_progress(cur_frame_idx, total_frames, status="failed")
                    self._report_pipeline_timing(cur_frame_idx, final=True)
                    raise
            if (self._stage_timer.due(cur_frame_idx)
                    and not self.requested_init
                    and self.requested_keyframe <= 0
                    and self.requested_extra_mapping <= 0
                    and self.requested_nonkeyframe_mapping <= 0):
                self._report_pipeline_timing(cur_frame_idx)
            if self.q_vis2main.empty():
                if self.pause and self.frontend_queue.empty():
                    continue
            else:
                data_vis2main = self.q_vis2main.get()
                self.pause = data_vis2main.flag_pause
                if self.pause:
                    self.backend_queue.put(["pause"])
                    if self.frontend_queue.empty():
                        continue
                else:
                    self.backend_queue.put(["unpause"])

            if self.frontend_queue.empty():
                tic.record()
                if cur_frame_idx >= len(self.dataset):
                    # The last camera may still be mapping or committing a
                    # coordinate repair. Save only its acknowledged snapshot.
                    if (self.requested_init or self.requested_keyframe > 0
                            or self.requested_nonkeyframe_mapping > 0
                            or self.requested_extra_mapping > 0):
                        self._print_progress(cur_frame_idx, total_frames, status="waiting_final_sync")
                        with stage(self, "pending_wait", synchronize=False):
                            time.sleep(0.01)
                        continue
                    if self.save_results:
                        eval_ate(
                            self.cameras,
                            self.kf_indices,
                            self.save_dir,
                            0,
                            final=True,
                            monocular=self.monocular,
                            config=self.config, dataset=self.dataset,
                        )
                        from main.depth.online_sky_cleanup import sky_inference_map

                        save_gaussians(
                            sky_inference_map(self.gaussians), self.save_dir, "final", final=True
                        )
                    self._finish_progress(cur_frame_idx, total_frames, status="done")
                    break

                if prefetch is not None and (
                        self.requested_init or self.requested_keyframe > 0
                        or self.requested_extra_mapping > 0
                        or self.requested_nonkeyframe_mapping > 0):
                    prepare = None
                    session = getattr(self, "_sam2_dynamic_session", None) if prefetch_sam2 and not self.reset else None
                    sky = getattr(self, "_online_sky_stream", None) if prefetch_sky else None
                    if sky is not None and sky._stream is None:
                        sky = None  # Initial model load and RNG ownership stay on the main thread.
                    if session is not None or sky is not None:
                        # One worker preserves observation order and the original sky/SAM2 order.
                        from functools import partial
                        prepare = partial(self._prepare_prefetched_observations, sky_stream=sky, sam2_session=session)
                    prefetch.start(cur_frame_idx, prepare=prepare)

                if self.requested_init:
                    self._print_progress(
                        cur_frame_idx, total_frames, status="waiting_init"
                    )
                    with stage(self, "pending_wait", synchronize=False):
                        time.sleep(0.01)
                    continue

                if self.requested_nonkeyframe_mapping > 0:
                    now = time.time()
                    if self._pending_nonkeyframe_mapping_wait_start_time is None:
                        self._pending_nonkeyframe_mapping_wait_start_time = now
                        self._last_pending_nonkeyframe_mapping_wait_log_time = 0.0
                        Log(
                            "Pending non-keyframe mapping wait started: "
                            f"frame={int(self._pending_nonkeyframe_mapping_wait_start_frame)}, "
                            f"pending={int(self.requested_nonkeyframe_mapping)}",
                            tag="Frontend",
                        )
                    waited_sec = now - float(
                        self._pending_nonkeyframe_mapping_wait_start_time
                    )
                    if (
                        now
                        - float(
                            self._last_pending_nonkeyframe_mapping_wait_log_time
                        )
                    ) >= 0.5:
                        Log(
                            "Pending non-keyframe mapping wait: "
                            f"frame={int(self._pending_nonkeyframe_mapping_wait_start_frame)}, "
                            f"pending={int(self.requested_nonkeyframe_mapping)}, "
                            f"waited={waited_sec:.3f}s",
                            tag="Frontend",
                        )
                        self._last_pending_nonkeyframe_mapping_wait_log_time = now
                    self._print_progress(
                        cur_frame_idx, total_frames, status="waiting_non_kf_map"
                    )
                    with stage(self, "pending_wait", synchronize=False):
                        time.sleep(0.01)
                    continue

                if self.requested_extra_mapping > 0 and self.requested_keyframe <= 0:
                    now = time.time()
                    if self._pending_extra_mapping_wait_start_time is None:
                        self._pending_extra_mapping_wait_start_time = now
                        self._pending_extra_mapping_wait_start_frame = int(cur_frame_idx)
                        self._last_pending_extra_mapping_wait_log_time = 0.0
                        self._log_pending_wait(
                            "Pending extra mapping wait started: "
                            f"frame={int(cur_frame_idx)}, "
                            f"pending={int(self.requested_extra_mapping)}",
                            tag="Frontend",
                        )
                    waited_sec = now - float(self._pending_extra_mapping_wait_start_time)
                    if (
                        now - float(self._last_pending_extra_mapping_wait_log_time)
                    ) >= 0.5:
                        self._log_pending_wait(
                            "Pending extra mapping wait: "
                            f"frame={int(cur_frame_idx)}, "
                            f"pending={int(self.requested_extra_mapping)}, "
                            f"waited={waited_sec:.3f}s",
                            tag="Frontend",
                        )
                        self._last_pending_extra_mapping_wait_log_time = now
                    self._print_progress(
                        cur_frame_idx, total_frames, status="waiting_map"
                    )
                    with stage(self, "pending_wait", synchronize=False):
                        time.sleep(0.01)
                    continue

                if self.requested_keyframe > 0:
                    now = time.time()
                    if self._pending_keyframe_wait_start_time is None:
                        self._pending_keyframe_wait_start_time = now
                        self._pending_keyframe_wait_start_frame = int(cur_frame_idx)
                        self._last_pending_keyframe_wait_log_time = 0.0
                        self._log_pending_wait(
                            "Pending keyframe wait started: "
                            f"frame={int(cur_frame_idx)}, "
                            f"pending={int(self.requested_keyframe)}",
                            tag="Frontend",
                        )
                    waited_sec = now - float(self._pending_keyframe_wait_start_time)
                    if (
                        now - float(self._last_pending_keyframe_wait_log_time)
                    ) >= 0.5:
                        self._log_pending_wait(
                            "Pending keyframe wait: "
                            f"frame={int(cur_frame_idx)}, "
                            f"pending={int(self.requested_keyframe)}, "
                            f"waited={waited_sec:.3f}s",
                            tag="Frontend",
                        )
                        self._last_pending_keyframe_wait_log_time = now
                    self._print_progress(
                        cur_frame_idx, total_frames, status="waiting_kf"
                    )
                    with stage(self, "pending_wait", synchronize=False):
                        time.sleep(0.01)
                    continue

                # No pending mapping/init requests or queued frontend message;
                # reclaim memory, when enabled/due, before loading the next camera.
                self._memory_pressure_reclaimer.maybe_run(self, cur_frame_idx, Log)
                self._print_progress(cur_frame_idx, total_frames, status="tracking")
                with stage(self, "camera_load"):
                    viewpoint = (
                        prefetch.take(cur_frame_idx) if prefetch is not None
                        else Camera.init_from_dataset(self.dataset, cur_frame_idx, projection_matrix)
                    )
                    self._observe_online_sky(viewpoint, sky_mask_output)
                    if use_seed_reference:
                        observation = getattr(self, "_online_sky_observation", None)
                        if observation is not None and int(viewpoint.uid) == observation[0]:
                            uid, mask = observation
                            recent = getattr(self, "_monocular_seed_sky_masks", {})
                            self._monocular_seed_sky_masks = {
                                old: value for old, value in recent.items() if old >= uid - 4
                            }
                            self._monocular_seed_sky_masks[uid] = torch.as_tensor(mask, dtype=torch.bool)
                    if (not prefetch_sam2 or self.reset or getattr(viewpoint, "_sam2_observed_uid", None) != int(viewpoint.uid)):
                        self._observe_sam2_dynamic(viewpoint)
                    viewpoint.compute_grad_mask(self.config)

                self.cameras[cur_frame_idx] = viewpoint
                self._maintain_frontend_camera_cache(cur_frame_idx)

                if self.reset:
                    self.initialize(cur_frame_idx, viewpoint)
                    self.current_window.append(cur_frame_idx)
                    self._record_online_tracking_pose(
                        cur_frame_idx, viewpoint, ref_kf_idx=None
                    )
                    self._print_progress(
                        cur_frame_idx + 1, total_frames, status="initialized", force=True
                    )
                    cur_frame_idx += 1
                    continue

                init_window_size = int(
                    self.config["Training"].get(
                        "initialization_window_size",
                        self.window_size,
                    )
                )
                self.initialized = self.initialized or (
                    len(self.current_window) >= init_window_size
                )

                # Tracking
                render_pkg = self.tracking(cur_frame_idx, viewpoint)
                tracking_ref_kf_idx = self._tracking_keyframe_reference_idx()
                self._record_online_tracking_pose(
                    cur_frame_idx,
                    viewpoint,
                    ref_kf_idx=tracking_ref_kf_idx,
                )
                current_window_dict = {}
                current_window_dict[self.current_window[0]] = self.current_window[1:]
                keyframes = [self.cameras[kf_idx] for kf_idx in self.current_window]

                self._put_visualization_packet(
                    int(viewpoint.uid), lambda: gui_utils.GaussianPacket(
                        gaussians=clone_obj(self.gaussians, device="cpu"),
                        current_frame=viewpoint,
                        keyframes=keyframes,
                        kf_window=current_window_dict,
                        lidar_depth=getattr(viewpoint, "lidar_depth", None),
                    )
                )

                # Keep a tiny ICP cache for the most recent frames before Camera.clean()
                # clears LiDAR buffers. Frame-to-frame ICP needs prev as target on the next frame.
                self._cache_lidar_icp_points_for_frame(viewpoint)

                if self.requested_keyframe > 0:
                    self.cleanup(cur_frame_idx)
                    cur_frame_idx += 1
                    continue

                curr_visibility, create_kf = self._evaluate_keyframe_candidate(
                    cur_frame_idx, render_pkg
                )
                last_keyframe_idx = self.current_window[0]
                kf_policy = self._keyframe_policy(
                    cur_frame_idx, last_keyframe_idx
                )
                force_keyframe = self._should_force_keyframe(
                    cur_frame_idx, last_keyframe_idx
                )
                if create_kf:
                    if (
                        kf_policy["is_turning"]
                        and self.config["Training"].get("lio_debug", True)
                    ):
                        Log(
                            "Turn-aware keyframe added: "
                            f"frame={int(cur_frame_idx)}, "
                            f"rot={float(kf_policy['rot_deg']):.3f}deg, "
                            f"kf_interval={int(kf_policy['kf_interval'])}, "
                            f"kf_overlap={float(kf_policy['kf_overlap']):.3f}",
                            tag="Frontend",
                        )
                    if force_keyframe and self.config["Training"].get("lio_debug", True):
                        Log(
                            "Forced keyframe by frame interval: "
                            f"frame={int(cur_frame_idx)}, "
                            f"last_keyframe={int(last_keyframe_idx)}, "
                            f"interval={int(cur_frame_idx) - int(last_keyframe_idx)}",
                            tag="Frontend",
                        )
                    self._print_progress(
                        cur_frame_idx, total_frames, status="keyframe", force=True
                    )
                    self.current_window, removed = self.add_to_window(
                        cur_frame_idx,
                        curr_visibility,
                        self.occ_aware_visibility,
                        self.current_window,
                    )
                    if self.monocular and not self.initialized and removed is not None:
                        self.reset = True
                        Log(
                            "Keyframes lacks sufficient overlap to initialize the map, resetting."
                        )
                        continue
                    depth_map = self.add_new_keyframe(
                        cur_frame_idx,
                        depth=render_pkg["depth"],
                        opacity=render_pkg["opacity"],
                        init=False,
                    )
                    self.request_keyframe(
                        cur_frame_idx, viewpoint, self.current_window, depth_map
                    )
                else:
                    if self._use_nonkeyframe_backend_mapping():
                        self.request_nonkeyframe_mapping(
                            cur_frame_idx, viewpoint, self.current_window
                        )
                    else:
                        self.cleanup(cur_frame_idx)
                self._maintain_frontend_camera_cache(cur_frame_idx)
                cur_frame_idx += 1
                self._print_progress(cur_frame_idx, total_frames, status="running")

                save_interval_hit = (
                    create_kf
                    and self.save_trj_kf_intv > 0
                    and len(self.kf_indices) % self.save_trj_kf_intv == 0
                )
                reference_interval = int(self.config.get("Results", {}).get("trajectory_reference_eval_interval", 0))
                if (self.save_results and reference_interval > 0 and cur_frame_idx % reference_interval == 0
                        and self.config.get("Results", {}).get("trajectory_reference_path")
                        and not (save_interval_hit and self.save_trj)):
                    with stage(self, "trajectory_reference_eval", synchronize=False):
                        eval_ate(self.cameras, self.kf_indices, self.save_dir, cur_frame_idx,
                                 monocular=self.monocular, config=self.config, dataset=self.dataset)
                if self.save_results and save_interval_hit:
                    if self.save_trj:
                        Log("Evaluating ATE at frame: ", cur_frame_idx)
                        eval_ate(
                            self.cameras,
                            self.kf_indices,
                            self.save_dir,
                            cur_frame_idx,
                            monocular=self.monocular,
                            config=self.config, dataset=self.dataset,
                        )
                    if self.save_trj_tum and not getattr(self, "_trajectory_output_disabled", False):
                        try:
                            export_tum_trajectory(
                                self.cameras,
                                self.kf_indices,
                                self.save_dir,
                                "{:04}".format(cur_frame_idx),
                            )
                            export_tum_trajectory_all(
                                self.cameras,
                                self.save_dir,
                                "{:04}".format(cur_frame_idx),
                            )
                        except OSError as error:
                            self._trajectory_output_disabled = True
                            Log(f"Trajectory save failed: {error}; periodic trajectory output disabled "
                                "for this run; previous complete files retained", tag="Frontend")
                toc.record()
                torch.cuda.synchronize()
                duration = tic.elapsed_time(toc)
                self._throttle_frontend_fps(duration)
            else:
                with stage(self, "sync_receive"):
                    data = self.frontend_queue.get()
                if prefetch is not None and data[0] not in ("backend_error", "stop"):
                    with stage(self, "camera_prefetch_join", synchronize=False):
                        prefetch.wait_before_dataset_reads()
                if data[0] == "sync_backend":
                    self.sync_backend(data)

                elif data[0] in ("nonkeyframe_mapping", "nonkeyframe_cached"):
                    if data[0] == "nonkeyframe_mapping":
                        self.sync_backend(data)
                    else:
                        self._accept_nonkeyframe_cached(data)
                    pending_before_decrement = int(
                        self.requested_nonkeyframe_mapping
                    )
                    completed_frame = int(
                        self._pending_nonkeyframe_mapping_wait_start_frame
                    )
                    if completed_frame in self.cameras:
                        self.cleanup(completed_frame)
                    if self.requested_nonkeyframe_mapping > 0:
                        self.requested_nonkeyframe_mapping -= 1
                    waited_sec = (
                        time.time()
                        - float(self._pending_nonkeyframe_mapping_wait_start_time)
                        if self._pending_nonkeyframe_mapping_wait_start_time
                        is not None
                        else 0.0
                    )
                    Log(
                        "Pending non-keyframe mapping wait finished: "
                        f"frame={completed_frame}, waited={waited_sec:.3f}s, "
                        f"pending_before_finish={pending_before_decrement}",
                        tag="Frontend",
                    )
                    self._pending_nonkeyframe_mapping_wait_start_time = None
                    self._pending_nonkeyframe_mapping_wait_start_frame = -1
                    self._last_pending_nonkeyframe_mapping_wait_log_time = 0.0

                elif data[0] == "extra_mapping":
                    self.sync_backend(data)
                    pending_before_decrement = int(self.requested_extra_mapping)
                    if self.requested_extra_mapping > 0:
                        self.requested_extra_mapping -= 1
                    if self.requested_extra_mapping <= 0:
                        if self._pending_extra_mapping_wait_start_time is not None:
                            waited_sec = (
                                time.time()
                                - float(self._pending_extra_mapping_wait_start_time)
                            )
                            self._log_pending_wait(
                                "Pending extra mapping wait finished: "
                                f"frame={int(self._pending_extra_mapping_wait_start_frame)}, "
                                f"waited={waited_sec:.3f}s, "
                                f"pending_before_finish={pending_before_decrement}",
                                tag="Frontend",
                            )
                        self._pending_extra_mapping_wait_start_time = None
                        self._pending_extra_mapping_wait_start_frame = -1
                        self._last_pending_extra_mapping_wait_log_time = 0.0

                elif data[0] == "keyframe":
                    self.sync_backend(data)
                    pending_before_decrement = int(self.requested_keyframe)
                    self.requested_keyframe -= 1
                    if self.requested_keyframe <= 0:
                        if self._pending_keyframe_wait_start_time is not None:
                            waited_sec = (
                                time.time()
                                - float(self._pending_keyframe_wait_start_time)
                            )
                            self._log_pending_wait(
                                "Pending keyframe wait finished: "
                                f"frame={int(self._pending_keyframe_wait_start_frame)}, "
                                f"waited={waited_sec:.3f}s, "
                                f"pending_before_finish={pending_before_decrement}",
                                tag="Frontend",
                            )
                        self._pending_keyframe_wait_start_time = None
                        self._pending_keyframe_wait_start_frame = -1
                        self._last_pending_keyframe_wait_log_time = 0.0

                elif data[0] == "init":
                    self.sync_backend(data)
                    self.requested_init = False

                elif data[0] == "backend_error":
                    self._finish_progress(cur_frame_idx, total_frames, status="failed")
                    self._report_pipeline_timing(cur_frame_idx, final=True)
                    raise RuntimeError("Mapping backend failed:\n" + str(data[1]))

                elif data[0] == "stop":
                    self._finish_progress(cur_frame_idx, total_frames, status="stopped")
                    Log("Frontend Stopped.")
                    break

        self._report_pipeline_timing(cur_frame_idx, final=True)
