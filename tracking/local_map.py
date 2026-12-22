import numpy as np
import torch

from main.runtime.stage_timing import timed_stage
from utils.logging_utils import Log


class LocalMapMixin:
    """Build the local registration map from LiDAR scans and the latest Gaussian snapshot."""

    def _lidar_icp_points_in_lidar(self, viewpoint):
        lidar_points = getattr(viewpoint, "lidar", None)
        if lidar_points is None:
            return None
        points_xyz = np.asarray(lidar_points[:, :3], dtype=np.float32)
        if points_xyz.size == 0:
            return None

        training_cfg = self.config["Training"]
        if training_cfg.get("lidar_icp_filter_dynamic", True):
            dynamic_mask = getattr(viewpoint, "dynamic_lidar_mask", None)
            if dynamic_mask is None:
                dynamic_mask = getattr(viewpoint, "dynamic_lidar_box_mask", None)
            if dynamic_mask is not None:
                dynamic_mask = np.asarray(dynamic_mask).astype(bool)
                if dynamic_mask.shape[0] == points_xyz.shape[0]:
                    points_xyz = points_xyz[~dynamic_mask]
                    if points_xyz.size == 0:
                        return None

        min_range = float(
            training_cfg.get(
                "lidar_icp_min_range", training_cfg.get("lio_lidar_min_range", 1.5)
            )
        )
        if min_range > 0.0:
            ranges = np.linalg.norm(points_xyz, axis=1)
            points_xyz = points_xyz[ranges >= min_range]
            if points_xyz.size == 0:
                return None

        max_depth = float(
            training_cfg.get(
                "lidar_icp_depth_max",
                self.config["Dataset"].get("lidar_depth_max", 0.0),
            )
        )
        if max_depth > 0.0:
            ranges = np.linalg.norm(points_xyz, axis=1)
            points_xyz = points_xyz[ranges < max_depth]
            if points_xyz.size == 0:
                return None

        if training_cfg.get("lidar_icp_remove_ground_source", False):
            below_keep_ratio = float(
                training_cfg.get("lidar_icp_ground_source_below_keep_ratio", 0.8)
            )
            above_keep_ratio = float(
                training_cfg.get("lidar_icp_ground_source_above_keep_ratio", 1.0)
            )
            if training_cfg.get("lidar_icp_polar_ground_source", False):
                if training_cfg.get("use_lio_raw_ground_mask_cache", False):
                    from main.lio.lio_raw_ground_mask_cache import raw_ground_mask
                    ground_mask = raw_ground_mask(
                        self, points_xyz, max_range=max_depth,
                        frame_uid=int(getattr(viewpoint, "uid", -1)),
                    )
                else:
                    ground_mask = self._polar_ground_mask_np(
                        points_xyz, max_range=max_depth
                    )
                below_mask = ground_mask
                above_mask = ~ground_mask
            else:
                min_lidar_z = float(
                    training_cfg.get(
                        "lidar_icp_ground_source_min_lidar_z",
                        training_cfg.get("lio_ground_source_min_lidar_z", -1.45),
                    )
                )
                below_mask = points_xyz[:, 2] <= min_lidar_z
                above_mask = ~below_mask
            sampled_mask = np.logical_or(
                self._sample_mask_numpy(below_mask, below_keep_ratio),
                self._sample_mask_numpy(above_mask, above_keep_ratio),
            )
            points_xyz = points_xyz[sampled_mask]
            if points_xyz.size == 0:
                return None

        return points_xyz

    def _cache_lidar_icp_points_for_frame(self, viewpoint):
        if viewpoint is None:
            return None
        uid = int(getattr(viewpoint, "uid", -1))
        if uid < 0:
            return None
        points_xyz = self._lidar_icp_points_in_lidar(viewpoint)
        if points_xyz is None:
            return None
        self._lidar_icp_points_cache[uid] = np.asarray(points_xyz, dtype=np.float32).copy()
        min_keep_uid = uid - 3
        stale_ids = [kf_uid for kf_uid in self._lidar_icp_points_cache.keys() if kf_uid < min_keep_uid]
        for stale_uid in stale_ids:
            self._lidar_icp_points_cache.pop(stale_uid, None)
        return self._lidar_icp_points_cache[uid]

    def _get_lidar_icp_points_for_frame(self, viewpoint, prefer_cache=False):
        if viewpoint is None:
            return None
        uid = int(getattr(viewpoint, "uid", -1))
        if prefer_cache and uid in self._lidar_icp_points_cache:
            return self._lidar_icp_points_cache[uid]
        points_xyz = self._lidar_icp_points_in_lidar(viewpoint)
        if points_xyz is not None:
            self._lidar_icp_points_cache[uid] = np.asarray(points_xyz, dtype=np.float32).copy()
            return self._lidar_icp_points_cache[uid]
        return self._lidar_icp_points_cache.get(uid, None)

    def _lidar_points_in_lidar(self, viewpoint, max_depth_override=None):
        lidar_points = getattr(viewpoint, "lidar", None)
        if lidar_points is None:
            return None
        points_xyz = np.asarray(lidar_points[:, :3], dtype=np.float32)
        if points_xyz.size == 0:
            return None
        training_cfg = self.config["Training"]
        if training_cfg.get("lidar_icp_filter_dynamic", True):
            dynamic_mask = getattr(viewpoint, "dynamic_lidar_mask", None)
            if dynamic_mask is None:
                dynamic_mask = getattr(viewpoint, "dynamic_lidar_box_mask", None)
            if dynamic_mask is not None:
                dynamic_mask = np.asarray(dynamic_mask).astype(bool)
                if dynamic_mask.shape[0] == points_xyz.shape[0]:
                    points_xyz = points_xyz[~dynamic_mask]
                    if points_xyz.size == 0:
                        return None
        min_range = float(training_cfg.get("lio_lidar_min_range", 1.5))
        if min_range > 0.0:
            ranges = np.linalg.norm(points_xyz, axis=1)
            points_xyz = points_xyz[ranges >= min_range]
            if points_xyz.size == 0:
                return None
        max_depth = (
            max_depth_override
            if max_depth_override is not None
            else self.config["Dataset"].get("lidar_depth_max", None)
        )
        if max_depth is not None and max_depth > 0:
            ranges = np.linalg.norm(points_xyz, axis=1)
            points_xyz = points_xyz[ranges < float(max_depth)]
            if points_xyz.size == 0:
                return None
        self._last_source_points_before_sampling = int(points_xyz.shape[0])
        self._last_source_ground_points_before = 0
        self._last_source_ground_points_after = 0
        if training_cfg.get("use_lio_remove_ground_source", False):
            below_keep_ratio = float(
                training_cfg.get("lio_ground_source_below_keep_ratio", 0.3)
            )
            above_keep_ratio = float(
                training_cfg.get("lio_ground_source_above_keep_ratio", 0.7)
            )
            if training_cfg.get("use_lio_polar_ground_source", False):
                if training_cfg.get("use_lio_raw_ground_mask_cache", False):
                    from main.lio.lio_raw_ground_mask_cache import raw_ground_mask
                    ground_mask = raw_ground_mask(
                        self, points_xyz, max_range=max_depth,
                        frame_uid=int(getattr(viewpoint, "uid", -1)),
                    )
                else:
                    ground_mask = self._polar_ground_mask_np(
                        points_xyz, max_range=max_depth
                    )
                below_mask = ground_mask
                above_mask = ~ground_mask
            else:
                min_lidar_z = float(
                    training_cfg.get("lio_ground_source_min_lidar_z", -1.45)
                )
                below_mask = points_xyz[:, 2] <= min_lidar_z
                above_mask = ~below_mask
            self._last_source_ground_points_before = int(
                np.count_nonzero(below_mask)
            )
            sampled_mask = np.logical_or(
                self._sample_mask_numpy(below_mask, below_keep_ratio),
                self._sample_mask_numpy(above_mask, above_keep_ratio),
            )
            self._last_source_ground_points_after = int(
                np.count_nonzero(np.logical_and(sampled_mask, below_mask))
            )
            points_xyz = points_xyz[sampled_mask]
            if points_xyz.size == 0:
                return None
        self._last_source_points_after_sampling = int(points_xyz.shape[0])
        return points_xyz

    def _camera_to_T_w_l_np(self, camera):
        lidar_extrinsic = getattr(self.dataset, "lidar_extrinsic", None)
        if lidar_extrinsic is None:
            return None
        return (
            self._camera_to_T_w_c_np(camera) @ np.asarray(lidar_extrinsic, dtype=np.float64)
        ).astype(np.float64)

    def _world_points_above_lidar_ground_mask(
        self, points_world, T_w_l, min_lidar_z, device
    ):
        if points_world is None or points_world.shape[0] == 0 or T_w_l is None:
            return None
        T_l_w = np.linalg.inv(np.asarray(T_w_l, dtype=np.float64))
        rot_l_w = torch.as_tensor(
            T_l_w[:3, :3], dtype=points_world.dtype, device=device
        )
        trans_l_w = torch.as_tensor(
            T_l_w[:3, 3], dtype=points_world.dtype, device=device
        )
        points_lidar = points_world @ rot_l_w.T + trans_l_w
        return points_lidar[:, 2] > float(min_lidar_z)

    def _polar_ground_mask_np(self, points_xyz, max_range=None):
        # Inspired by Patchwork++, fit ground profiles in local polar bins.
        points_xyz = np.asarray(points_xyz, dtype=np.float32)
        if points_xyz.ndim != 2 or points_xyz.shape[0] == 0:
            return np.zeros((0,), dtype=bool)

        training_cfg = self.config["Training"]
        if max_range is None:
            max_range = float(
                training_cfg.get("lio_ground_max_range", 80.0)
            )
        min_range = float(training_cfg.get("lio_ground_min_range", 1.0))
        num_rings = max(1, int(training_cfg.get("lio_ground_num_rings", 20)))
        num_sectors = max(
            1, int(training_cfg.get("lio_ground_num_sectors", 60))
        )
        min_bin_points = max(
            3, int(training_cfg.get("lio_ground_min_points_per_bin", 8))
        )
        max_seed_height = float(
            training_cfg.get("lio_ground_seed_height_thresh", 0.35)
        )
        max_fit_residual = float(
            training_cfg.get("lio_ground_fit_residual_thresh", 0.2)
        )
        max_slope = float(training_cfg.get("lio_ground_max_slope", 0.25))
        max_flat_height = float(
            training_cfg.get("lio_ground_flat_height_thresh", 0.18)
        )
        refine_iters = max(
            1, int(training_cfg.get("lio_ground_refine_iters", 2))
        )

        xy = points_xyz[:, :2]
        ranges = np.linalg.norm(xy, axis=1)
        azimuth = np.mod(np.arctan2(points_xyz[:, 1], points_xyz[:, 0]), 2.0 * np.pi)
        valid = ranges >= min_range
        if max_range > 0.0:
            valid = np.logical_and(valid, ranges <= max_range)

        ground_mask = np.zeros((points_xyz.shape[0],), dtype=bool)
        if not np.any(valid):
            return ground_mask

        ring_edges = np.linspace(min_range, max_range, num_rings + 1, dtype=np.float32)
        sector_scale = float(num_sectors) / (2.0 * np.pi)

        valid_idx = np.flatnonzero(valid)
        ring_ids = np.clip(
            np.searchsorted(ring_edges, ranges[valid], side="right") - 1,
            0,
            num_rings - 1,
        )
        sector_ids = np.clip(
            np.floor(azimuth[valid] * sector_scale).astype(np.int32),
            0,
            num_sectors - 1,
        )

        from main.lio.lio_ground_partition import patch_positions
        for patch_indices in patch_positions(
            ring_ids, sector_ids, num_rings, num_sectors,
            enabled=bool(training_cfg.get("use_lio_batched_ground_partition", False)),
        ):
            idx = valid_idx[patch_indices]
            if idx.size < min_bin_points:
                continue
            local_r = ranges[idx]
            local_z = points_xyz[idx, 2]
            order = np.argsort(local_z)
            idx = idx[order]
            local_r = local_r[order]
            local_z = local_z[order]
            z_min = float(local_z[0])
            seed_mask = local_z <= (z_min + max_seed_height)
            if seed_mask.sum() < 3:
                seed_mask = np.zeros_like(seed_mask, dtype=bool)
                seed_mask[: min(5, seed_mask.shape[0])] = True
            current_mask = seed_mask.copy()
            for _ in range(refine_iters):
                fit_r = local_r[current_mask]
                fit_z = local_z[current_mask]
                if fit_r.size < 2:
                    break
                A = np.stack(
                    [fit_r.astype(np.float64), np.ones_like(fit_r, dtype=np.float64)],
                    axis=1,
                )
                try:
                    slope, intercept = np.linalg.lstsq(
                        A, fit_z.astype(np.float64), rcond=None
                    )[0]
                except np.linalg.LinAlgError:
                    break
                slope = float(np.clip(slope, -max_slope, max_slope))
                pred_z = slope * local_r + intercept
                residual = np.abs(local_z - pred_z)
                current_mask = residual <= max_fit_residual
            if current_mask.sum() == 0:
                if float(local_z.max() - local_z.min()) <= max_flat_height:
                    current_mask[:] = True
                else:
                    continue
            ground_mask[idx[current_mask]] = True

        return ground_mask

    def _world_points_non_ground_mask(
        self, points_world, T_w_l, max_range=None
    ):
        if points_world is None or points_world.shape[0] == 0 or T_w_l is None:
            return None
        cache_ticket = None
        cache_config = getattr(self, "config", None)
        cache_training = (
            cache_config.get("Training", {}) if isinstance(cache_config, dict) else {}
        )
        if isinstance(cache_training, dict) and cache_training.get(
            "use_lio_ground_map_mask_cache", False
        ):
            from main.lio.lio_ground_mask_cache import prepare_ground_mask_cache
            cache_ticket = prepare_ground_mask_cache(
                self, points_world, T_w_l, max_range=max_range
            )
            if cache_ticket is not None and cache_ticket.cached_result is not None:
                return cache_ticket.cached_result
        points_world_np = points_world.detach().cpu().numpy().astype(np.float32)
        T_l_w = np.linalg.inv(np.asarray(T_w_l, dtype=np.float64))
        rot_l_w = T_l_w[:3, :3].astype(np.float32)
        trans_l_w = T_l_w[:3, 3].astype(np.float32)
        points_lidar = points_world_np @ rot_l_w.T + trans_l_w[None, :]
        ground_mask = self._polar_ground_mask_np(
            points_lidar, max_range=max_range
        )
        non_ground_mask = torch.from_numpy(~ground_mask).to(
            device=points_world.device, dtype=torch.bool
        )
        if cache_ticket is not None:
            cache_ticket.store(non_ground_mask)
        return non_ground_mask

    @staticmethod
    def _sample_mask_numpy(mask, keep_ratio):
        mask = np.asarray(mask, dtype=bool)
        keep_ratio = float(np.clip(keep_ratio, 0.0, 1.0))
        idx = np.flatnonzero(mask)
        if idx.size == 0:
            return np.zeros_like(mask, dtype=bool)
        keep_num = int(np.ceil(idx.size * keep_ratio))
        keep_num = max(0, min(keep_num, idx.size))
        if keep_num == 0:
            return np.zeros_like(mask, dtype=bool)
        if keep_num == idx.size:
            out = np.zeros_like(mask, dtype=bool)
            out[idx] = True
            return out
        chosen = np.random.permutation(idx)[:keep_num]
        out = np.zeros_like(mask, dtype=bool)
        out[chosen] = True
        return out

    @staticmethod
    def _sample_mask_torch(mask, keep_ratio):
        keep_ratio = float(np.clip(keep_ratio, 0.0, 1.0))
        idx = torch.nonzero(mask, as_tuple=False).flatten()
        if idx.numel() == 0:
            return torch.zeros_like(mask, dtype=torch.bool)
        keep_num = int(np.ceil(idx.numel() * keep_ratio))
        keep_num = max(0, min(keep_num, int(idx.numel())))
        if keep_num == 0:
            return torch.zeros_like(mask, dtype=torch.bool)
        if keep_num == int(idx.numel()):
            out = torch.zeros_like(mask, dtype=torch.bool)
            out[idx] = True
            return out
        perm = torch.randperm(idx.numel(), device=idx.device)[:keep_num]
        chosen = idx[perm]
        out = torch.zeros_like(mask, dtype=torch.bool)
        out[chosen] = True
        return out

    @staticmethod
    def _voxel_downsample_points_np(points, voxel_size):
        """Keep one deterministic representative per Cartesian voxel."""
        points = np.asarray(points, dtype=np.float32)
        if points.ndim != 2 or points.shape[0] == 0 or voxel_size <= 0.0:
            return points
        voxels = np.floor(points / float(voxel_size)).astype(np.int64)
        if voxels.shape[1] == 3:
            # Stable lexicographic order preserves the first input row per voxel.
            order = np.lexsort((voxels[:, 2], voxels[:, 1], voxels[:, 0]))
            ordered_voxels = voxels[order]
            first = np.empty(len(order), dtype=bool)
            first[0] = True
            first[1:] = np.any(ordered_voxels[1:] != ordered_voxels[:-1], axis=1)
            first_indices = order[first]
        else:
            _, first_indices = np.unique(voxels, axis=0, return_index=True)
        return points[np.sort(first_indices)]

    def _lio_add_lidar_submap_keyframe(self, viewpoint, init=False):
        """Store a quality-gated keyframe scan in LiDAR coordinates."""
        training_cfg = self.config["Training"]
        if viewpoint is None or not training_cfg.get("use_lio_gaussian_lidar_map_fusion", False):
            return False
        uid = int(getattr(viewpoint, "uid", -1))
        if uid < 0:
            return False
        allow_init = bool(
            training_cfg.get("lio_lidar_local_map_allow_init_keyframe", True)
        )
        if not init:
            from main.lio.lio_submap import insertion_quality
            quality_ok, reason = insertion_quality(
                training_cfg, viewpoint, self._camera_to_T_w_c_np(viewpoint))
            if not quality_ok:
                if training_cfg.get("lio_debug", True):
                    quality = getattr(viewpoint, "lio_registration_quality", None) or {}
                    Log(
                        "LIO LiDAR submap keyframe skipped due to registration quality: "
                        f"frame={uid}, reason={reason}, source={quality.get('source', 'none')}, "
                        f"fitness={quality.get('fitness')}, inliers={quality.get('inliers')}, "
                        f"rmse={quality.get('rmse')}",
                        tag="Frontend",
                    )
                return False
        elif not allow_init:
            return False

        points_lidar = self._lidar_points_in_lidar(viewpoint)
        if points_lidar is None:
            return False
        points_lidar = self._voxel_downsample_points_np(
            points_lidar,
            float(training_cfg.get("lio_lidar_local_map_keyframe_voxel_size", 0.3)),
        )
        max_points = int(
            training_cfg.get("lio_lidar_local_map_max_points_per_keyframe", 3500)
        )
        points_lidar = self._uniform_subsample_np(points_lidar, max_points).astype(
            np.float32, copy=False
        )
        min_points = int(training_cfg.get("lio_lidar_min_points", 150))
        if points_lidar.shape[0] < min_points:
            return False
        self._lio_lidar_submap_keyframes[uid] = points_lidar.copy()
        from main.lio.lio_submap import health_state
        health_state(self).update(failures=0, retry_after=-1)
        max_keyframes = max(
            1, int(training_cfg.get("lio_lidar_local_map_max_keyframes", 12))
        )
        stale_uids = sorted(self._lio_lidar_submap_keyframes)[:-max_keyframes]
        for stale_uid in stale_uids:
            self._lio_lidar_submap_keyframes.pop(stale_uid, None)
        if training_cfg.get("lio_debug", True):
            Log(
                "LIO LiDAR submap keyframe inserted: "
                f"frame={uid}, points={points_lidar.shape[0]}, "
                f"keyframes={len(self._lio_lidar_submap_keyframes)}, "
                f"init={int(init)}, source="
                f"{(getattr(viewpoint, 'lio_registration_quality', None) or {}).get('source', 'initial')}",
                tag="Frontend",
            )
        return True

    def _lio_scan_to_map_history_ids(self):
        """Temporal membership uses registered keyframes, not visible map IDs."""
        cfg = self.config["Training"]
        if not cfg.get("use_lio_scan_to_map_history_window", False):
            return None
        count = int(cfg.get("lio_scan_to_map_history_keyframes", 200))
        if count <= 0:
            raise ValueError("lio_scan_to_map_history_keyframes must be positive")
        frame = int(getattr(self, "_lio_local_map_query_frame_uid", -1))
        ids = sorted({int(uid) for uid in self.kf_indices
                      if frame < 0 or int(uid) <= frame})
        return ids[-count:]

    def _log_lio_scan_to_map_history(self, source, ids, before, after, reason="ok"):
        cfg = self.config["Training"]
        if ids is None or not cfg.get("lio_scan_to_map_history_debug", True):
            return
        frame = int(getattr(self, "_lio_local_map_query_frame_uid", -1))
        interval = max(1, int(cfg.get("lio_scan_to_map_history_log_interval", 100)))
        last = getattr(self, "_lio_history_window_log_frames", {})
        if source in last and frame >= last[source] and frame - last[source] < interval:
            return
        last[source] = frame
        self._lio_history_window_log_frames = last
        after = after() if callable(after) else after
        Log(
            f"LIO scan-to-map history: frame={frame} source={source} "
            f"window={int(cfg.get('lio_scan_to_map_history_keyframes', 200))} "
            f"selected_kf={len(ids)} oldest={ids[0] if ids else -1} "
            f"newest={ids[-1] if ids else -1} points_before={before} "
            f"points_after_time={after} reason={reason}", tag="Frontend",
        )

    def _lio_lidar_local_map_points(self, pred_T_w_c, skip_max_points=False, *, publish_diagnostics=True):
        """Rebuild the active LiDAR submap under the latest backend poses."""
        from main.lio.lio_submap import submap_health, log_health
        if not self._lio_lidar_submap_keyframes:
            return None
        lidar_extrinsic = getattr(self.dataset, "lidar_extrinsic", None)
        if lidar_extrinsic is None:
            return None
        training_cfg = self.config["Training"]
        max_keyframes = max(
            1, int(training_cfg.get("lio_lidar_local_map_max_keyframes", 12))
        )
        selected_uids = sorted(self._lio_lidar_submap_keyframes)[-max_keyframes:]
        history_ids = self._lio_scan_to_map_history_ids()
        if history_ids is not None:
            before = sum(len(self._lio_lidar_submap_keyframes[i]) for i in selected_uids)
            allowed = set(history_ids)
            selected_uids = [uid for uid in selected_uids if uid in allowed]
            after = sum(len(self._lio_lidar_submap_keyframes[i]) for i in selected_uids)
            self._log_lio_scan_to_map_history("lidar_submap", history_ids, before, after)

        # Do not let a nonempty but old/sparse map suppress the Gaussian fallback.
        selected_uids = [uid for uid in selected_uids if self.cameras.get(uid) is not None
                         and len(self._lio_lidar_submap_keyframes[uid]) > 0]
        frame = int(getattr(self, "_lio_local_map_query_frame_uid", -1))
        reason = submap_health(self, frame, selected_uids)
        if reason != "healthy":
            log_health(self, frame, reason, selected_uids)
            return None
        world_chunks = []
        anchor_distances = []
        pred_lidar_center = (np.asarray(pred_T_w_c, dtype=np.float64)
                             @ np.asarray(lidar_extrinsic, dtype=np.float64))[:3, 3]
        for uid in selected_uids:
            camera = self.cameras.get(int(uid), None)
            points_lidar = self._lio_lidar_submap_keyframes.get(int(uid), None)
            if camera is None or points_lidar is None or points_lidar.shape[0] == 0:
                continue
            T_w_l = self._camera_to_T_w_c_np(camera) @ np.asarray(
                lidar_extrinsic, dtype=np.float64
            )
            points_world = (T_w_l[:3, :3] @ points_lidar.T).T + T_w_l[:3, 3]
            world_chunks.append(points_world.astype(np.float32, copy=False))
            anchor_distances.append(float(np.linalg.norm(T_w_l[:3, 3] - pred_lidar_center)))
        if publish_diagnostics:
            self._last_lio_lidar_submap_keyframe_count = len(world_chunks)
        if not world_chunks:
            return None
        points_world = np.concatenate(world_chunks, axis=0)
        if publish_diagnostics:
            self._last_local_points_before_sampling = int(points_world.shape[0])
            self._last_local_ground_points_before = 0
            self._last_local_ground_points_after = 0
        pred_T_w_l = np.asarray(pred_T_w_c, dtype=np.float64) @ np.asarray(
            lidar_extrinsic, dtype=np.float64
        )
        local_coords = (
            pred_T_w_l[:3, :3].T
            @ (points_world.astype(np.float64) - pred_T_w_l[:3, 3]).T
        ).T
        local_radius = float(training_cfg.get("lio_lidar_local_map_radius", 60.0))
        if local_radius > 0.0:
            points_world = points_world[
                np.linalg.norm(local_coords, axis=1) <= local_radius
            ]
        if points_world.shape[0] == 0:
            log_health(self, frame, "insufficient_target_coverage", selected_uids)
            return None
        points_world = self._voxel_downsample_points_np(
            points_world,
            float(training_cfg.get("lio_lidar_local_map_voxel_size", 0.3)),
        )
        max_points = 0 if skip_max_points else int(
            training_cfg.get("lio_lidar_local_map_max_points", 30000)
        )
        points_world = self._uniform_subsample_np(points_world, max_points)
        min_points = int(training_cfg.get("lio_lidar_min_points", 150))
        reason = submap_health(self, frame, selected_uids,
                               points=len(points_world), nearest_anchor=min(anchor_distances))
        log_health(self, frame, reason, selected_uids)
        if points_world.shape[0] < min_points or reason != "healthy":
            return None
        if publish_diagnostics:
            self._last_local_points_after_sampling = int(points_world.shape[0])
            self._last_lio_local_map_candidate_count = int(points_world.shape[0])
            self._last_lio_local_map_source = "lidar_submap"
        return points_world.astype(np.float32, copy=False)

    @timed_stage("tracking_map_query")
    def _lio_local_map_points(self, pred_T_w_c, skip_max_points=False):
        training_cfg = self.config["Training"]
        self._last_lio_local_map_source = "none"
        self._ellipsoid_retry_rows = None
        shape_rows = None
        need_shape = (
            bool(training_cfg.get("use_lio_ellipsoid_retry", False))
            and not self._lio_use_initialization_registration()
        )
        self._last_lio_lidar_submap_keyframe_count = 0
        if self.gaussians is None:
            return None
        gaussian_xyz = getattr(self.gaussians, "get_xyz", None)
        if gaussian_xyz is None:
            return None
        gaussian_xyz = gaussian_xyz.detach()
        if gaussian_xyz.numel() == 0:
            return None
        self._last_lio_local_map_source = "gaussian"
        monocular_depth_seed = getattr(self.gaussians, "_monocular_depth_seed", None)
        cached_candidates = None
        # The legacy cache certifies position/ownership/dynamic arrays only.
        if monocular_depth_seed is None and training_cfg.get('use_lio_static_candidate_cache', False):
            from main.lio.lio_candidate_cache import lookup
            cached_candidates = lookup(self, gaussian_xyz)
        if cached_candidates is None:
            candidate_mask = torch.ones(
                (gaussian_xyz.shape[0],), dtype=torch.bool, device=gaussian_xyz.device
            )
            if monocular_depth_seed is not None:
                candidate_mask &= ~monocular_depth_seed.to(device=gaussian_xyz.device)
            unique_kf_ids = getattr(self.gaussians, "unique_kfIDs", None)
            if unique_kf_ids is None or unique_kf_ids.numel() != candidate_mask.numel():
                unique_kf_ids = None
            else:
                unique_kf_ids = unique_kf_ids.to(gaussian_xyz.device)
            history_ids = self._lio_scan_to_map_history_ids()
            if history_ids is not None:
                if unique_kf_ids is None:
                    self._log_lio_scan_to_map_history(
                        "gaussian", history_ids, len(gaussian_xyz), 0, "missing_point_kf_ids"
                    )
                    return None
                if training_cfg.get("use_lio_history_membership_lut", False):
                    from main.lio.lio_history_membership import history_membership
                    candidate_mask &= history_membership(unique_kf_ids, history_ids)
                else:
                    allowed = torch.as_tensor(history_ids, device=unique_kf_ids.device,
                                              dtype=unique_kf_ids.dtype)
                    candidate_mask &= torch.isin(unique_kf_ids, allowed)
                self._log_lio_scan_to_map_history(
                    "gaussian", history_ids, len(gaussian_xyz), lambda: int(candidate_mask.sum().item())
                )
            if training_cfg.get("lio_local_map_static_only", True):
                dygs = getattr(self.gaussians, "dygs", None)
                if dygs is not None and dygs.numel() == candidate_mask.numel():
                    candidate_mask = torch.logical_and(
                        candidate_mask, ~dygs.to(device=gaussian_xyz.device)
                    )
            use_local_map_box = bool(training_cfg.get("use_lio_local_map_box", False))
            use_front_only = training_cfg.get("use_lio_local_map_front_only", False)
            use_recent_kf_radius = training_cfg.get(
                "use_lio_local_map_recent_kf_radius", False
            )
            recent_kf = int(training_cfg.get("lio_local_map_recent_kf", 8))
            recent_ids = []
            if len(self.current_window) > 0:
                if recent_kf == -1:
                    recent_ids = [min(self.current_window)]
                elif recent_kf > 0:
                    sorted_recent_ids = sorted(self.current_window, reverse=True)
                    requested_rank = None
                    if recent_kf == 1:
                        requested_rank = int(
                            training_cfg.get("lio_local_map_recent_kf_id", 1)
                        )
                        requested_rank = max(1, requested_rank)
                        selected_idx = min(requested_rank - 1, len(sorted_recent_ids) - 1)
                        recent_ids = [sorted_recent_ids[selected_idx]]
                    else:
                        recent_ids = sorted_recent_ids[:recent_kf]
            if recent_ids:
                current_uid = int(getattr(self, "_lio_local_map_query_frame_uid", -1))
                if current_uid < 0 and self.lio_state is not None:
                    current_uid = int(self.lio_state.get("last_uid", -1))
                if (
                    training_cfg.get("lio_debug", True)
                    and current_uid != self._last_lio_local_map_ref_log_frame
                ):
                    rank_msg = ""
                    if recent_kf == 1:
                        rank_msg = (
                            f", requested_rank={int(training_cfg.get('lio_local_map_recent_kf_id', 1))}"
                        )
                    Log(
                        "LIO local map reference keyframes: "
                        f"frame={current_uid}, "
                        f"recent_kf={recent_kf}, "
                        f"ref_ids={recent_ids}{rank_msg}",
                        tag="Frontend",
                    )
                    self._last_lio_local_map_ref_log_frame = current_uid
                if (
                    unique_kf_ids is not None
                    and not use_local_map_box
                    and not use_front_only
                    and not use_recent_kf_radius
                ):
                    recent_mask = torch.zeros_like(candidate_mask)
                    for kf_id in recent_ids:
                        recent_mask = torch.logical_or(recent_mask, unique_kf_ids == int(kf_id))
                    candidate_mask = torch.logical_and(candidate_mask, recent_mask)
            if need_shape:
                shape_rows = torch.nonzero(candidate_mask, as_tuple=True)[0]
                candidate_xyz = gaussian_xyz.index_select(0, shape_rows)
            else:
                candidate_xyz = gaussian_xyz[candidate_mask]
        else:
            (candidate_mask, candidate_xyz, unique_kf_ids, recent_ids,
             use_local_map_box, use_front_only, use_recent_kf_radius) = cached_candidates
            if need_shape:
                shape_rows = torch.nonzero(candidate_mask, as_tuple=True)[0]
        if candidate_xyz.shape[0] == 0:
            return None
        # Keep the legacy path for every unsupported representation/spatial mode.
        # Ground classification still needs the same materialized XYZ input;
        # only the later spherical selection is deferred until after its cap.
        sparse_target_gather = bool(
            training_cfg.get("use_lio_sparse_target_gather", False)
            and type(gaussian_xyz) is torch.Tensor
            and gaussian_xyz.device.type == "cpu"
            and gaussian_xyz.dtype == torch.float32
            and gaussian_xyz.layout == torch.strided
            and gaussian_xyz.ndim == 2
            and gaussian_xyz.shape[1] == 3
            and not use_local_map_box
            and not use_front_only
            and float(training_cfg.get("lio_local_map_radius", 35.0)) > 0.0
        )
        # These ownership rows are not consumed after candidate admission.
        # Preserve their legacy gathers when the optimization is disabled.
        candidate_kf_ids = (
            unique_kf_ids[candidate_mask]
            if unique_kf_ids is not None and not sparse_target_gather else None
        )
        self._last_local_points_before_sampling = int(candidate_xyz.shape[0])
        self._last_local_ground_points_before = 0
        self._last_local_ground_points_after = 0
        if training_cfg.get("use_lio_remove_ground_local_map", False):
            below_keep_ratio = float(
                training_cfg.get("lio_ground_local_map_below_keep_ratio", 0.3)
            )
            above_keep_ratio = float(
                training_cfg.get("lio_ground_local_map_above_keep_ratio", 0.7)
            )
            above_mask = None
            if training_cfg.get("use_lio_polar_ground_local_map", False):
                ground_max_range = float(
                    training_cfg.get(
                        "lio_ground_max_range",
                        training_cfg.get("lio_local_map_radius", 35.0),
                    )
                )
                if recent_ids:
                    for kf_id in recent_ids:
                        if kf_id not in self.cameras:
                            continue
                        T_w_l = self._camera_to_T_w_l_np(self.cameras[kf_id])
                        if T_w_l is None:
                            continue
                        ref_above_mask = self._world_points_non_ground_mask(
                            candidate_xyz, T_w_l, max_range=ground_max_range
                        )
                        if ref_above_mask is None:
                            continue
                        above_mask = (
                            ref_above_mask
                            if above_mask is None
                            else torch.logical_or(above_mask, ref_above_mask)
                        )
                else:
                    lidar_extrinsic = getattr(self.dataset, "lidar_extrinsic", None)
                    if lidar_extrinsic is not None:
                        T_w_l = np.asarray(pred_T_w_c, dtype=np.float64) @ np.asarray(
                            lidar_extrinsic, dtype=np.float64
                        )
                        above_mask = self._world_points_non_ground_mask(
                            candidate_xyz, T_w_l, max_range=ground_max_range
                        )
            else:
                min_lidar_z = float(
                    training_cfg.get("lio_ground_local_map_min_lidar_z", -1.45)
                )
                if recent_ids:
                    for kf_id in recent_ids:
                        if kf_id not in self.cameras:
                            continue
                        T_w_l = self._camera_to_T_w_l_np(self.cameras[kf_id])
                        if T_w_l is None:
                            continue
                        ref_above_mask = self._world_points_above_lidar_ground_mask(
                            candidate_xyz,
                            T_w_l,
                            min_lidar_z,
                            candidate_xyz.device,
                        )
                        if ref_above_mask is None:
                            continue
                        above_mask = (
                            ref_above_mask
                            if above_mask is None
                            else torch.logical_or(above_mask, ref_above_mask)
                        )
                else:
                    lidar_extrinsic = getattr(self.dataset, "lidar_extrinsic", None)
                    if lidar_extrinsic is not None:
                        T_w_l = np.asarray(pred_T_w_c, dtype=np.float64) @ np.asarray(
                            lidar_extrinsic, dtype=np.float64
                        )
                        above_mask = self._world_points_above_lidar_ground_mask(
                            candidate_xyz,
                            T_w_l,
                            min_lidar_z,
                            candidate_xyz.device,
                        )
            if above_mask is not None:
                below_mask = ~above_mask
                self._last_local_ground_points_before = int(
                    below_mask.count_nonzero().item()
                )
                sampled_mask = torch.logical_or(
                    self._sample_mask_torch(below_mask, below_keep_ratio),
                    (
                        above_mask.clone()
                        if training_cfg.get("use_lio_ground_map_mask_cache", False)
                        and above_keep_ratio >= 1.0
                        else self._sample_mask_torch(above_mask, above_keep_ratio)
                    ),
                )
                self._last_local_ground_points_after = int(
                    torch.logical_and(sampled_mask, below_mask).count_nonzero().item()
                )
                candidate_xyz = candidate_xyz[sampled_mask]
                if shape_rows is not None:
                    shape_rows = shape_rows[sampled_mask]
                if candidate_xyz.shape[0] == 0:
                    return None
                if candidate_kf_ids is not None:
                    candidate_kf_ids = candidate_kf_ids[sampled_mask]
        if use_local_map_box:
            default_radius = float(training_cfg.get("lio_local_map_radius", 35.0))
            default_back = float(training_cfg.get("lio_local_map_back_radius", 0.0))
            box_min_x = float(
                training_cfg.get("lio_local_map_box_min_x", -default_radius)
            )
            box_max_x = float(
                training_cfg.get("lio_local_map_box_max_x", default_radius)
            )
            box_min_y = float(
                training_cfg.get("lio_local_map_box_min_y", -default_radius)
            )
            box_max_y = float(
                training_cfg.get("lio_local_map_box_max_y", default_radius)
            )
            box_min_z = float(
                training_cfg.get("lio_local_map_box_min_z", -default_back)
            )
            box_max_z = float(
                training_cfg.get("lio_local_map_box_max_z", default_radius)
            )
            box_mask = torch.zeros(
                (candidate_xyz.shape[0],), dtype=torch.bool, device=candidate_xyz.device
            )
            if recent_ids:
                for kf_id in recent_ids:
                    if kf_id not in self.cameras:
                        continue
                    kf_w2c = self._pose_to_w2c_np(self.cameras[kf_id])
                    rot_c_w = torch.as_tensor(
                        kf_w2c[:3, :3],
                        dtype=candidate_xyz.dtype,
                        device=candidate_xyz.device,
                    )
                    trans_c_w = torch.as_tensor(
                        kf_w2c[:3, 3],
                        dtype=candidate_xyz.dtype,
                        device=candidate_xyz.device,
                    )
                    xyz_cam = candidate_xyz @ rot_c_w.T + trans_c_w
                    ref_mask = (
                        (xyz_cam[:, 0] >= box_min_x)
                        & (xyz_cam[:, 0] <= box_max_x)
                        & (xyz_cam[:, 1] >= box_min_y)
                        & (xyz_cam[:, 1] <= box_max_y)
                        & (xyz_cam[:, 2] >= box_min_z)
                        & (xyz_cam[:, 2] <= box_max_z)
                    )
                    box_mask = torch.logical_or(box_mask, ref_mask)
            else:
                pred_T_w_c = np.asarray(pred_T_w_c, dtype=np.float64)
                pred_w2c = np.linalg.inv(pred_T_w_c)
                rot_c_w = torch.as_tensor(
                    pred_w2c[:3, :3],
                    dtype=candidate_xyz.dtype,
                    device=candidate_xyz.device,
                )
                trans_c_w = torch.as_tensor(
                    pred_w2c[:3, 3],
                    dtype=candidate_xyz.dtype,
                    device=candidate_xyz.device,
                )
                xyz_cam = candidate_xyz @ rot_c_w.T + trans_c_w
                box_mask = (
                    (xyz_cam[:, 0] >= box_min_x)
                    & (xyz_cam[:, 0] <= box_max_x)
                    & (xyz_cam[:, 1] >= box_min_y)
                    & (xyz_cam[:, 1] <= box_max_y)
                    & (xyz_cam[:, 2] >= box_min_z)
                    & (xyz_cam[:, 2] <= box_max_z)
                )
            candidate_xyz = candidate_xyz[box_mask]
            if shape_rows is not None:
                shape_rows = shape_rows[box_mask]
            if candidate_xyz.shape[0] == 0:
                return None
        elif use_front_only:
            min_cam_z = float(training_cfg.get("lio_local_map_front_min_cam_z", 0.1))
            front_radius = float(training_cfg.get("lio_local_map_radius", 35.0))
            back_radius = float(training_cfg.get("lio_local_map_back_radius", 0.0))
            front_mask = torch.zeros(
                (candidate_xyz.shape[0],), dtype=torch.bool, device=candidate_xyz.device
            )
            if recent_ids:
                for kf_id in recent_ids:
                    if kf_id not in self.cameras:
                        continue
                    kf_center = self._camera_to_T_w_c_np(self.cameras[kf_id])[:3, 3]
                    kf_w2c = self._pose_to_w2c_np(self.cameras[kf_id])
                    rot_c_w = torch.as_tensor(
                        kf_w2c[:3, :3],
                        dtype=candidate_xyz.dtype,
                        device=candidate_xyz.device,
                    )
                    trans_c_w = torch.as_tensor(
                        kf_w2c[:3, 3],
                        dtype=candidate_xyz.dtype,
                        device=candidate_xyz.device,
                    )
                    xyz_cam = candidate_xyz @ rot_c_w.T + trans_c_w
                    dists = torch.linalg.norm(
                        candidate_xyz
                        - torch.as_tensor(
                            kf_center,
                            dtype=candidate_xyz.dtype,
                            device=candidate_xyz.device,
                        ),
                        dim=1,
                    )
                    keep_front = (xyz_cam[:, 2] > min_cam_z) & (
                        (dists < front_radius) if front_radius > 0.0 else torch.ones_like(dists, dtype=torch.bool)
                    )
                    keep_back = (xyz_cam[:, 2] <= min_cam_z) & (
                        (dists < back_radius) if back_radius > 0.0 else torch.zeros_like(dists, dtype=torch.bool)
                    )
                    front_mask = torch.logical_or(front_mask, torch.logical_or(keep_front, keep_back))
            else:
                pred_T_w_c = np.asarray(pred_T_w_c, dtype=np.float64)
                center_world = pred_T_w_c[:3, 3]
                pred_w2c = np.linalg.inv(pred_T_w_c)
                rot_c_w = torch.as_tensor(
                    pred_w2c[:3, :3],
                    dtype=candidate_xyz.dtype,
                    device=candidate_xyz.device,
                )
                trans_c_w = torch.as_tensor(
                    pred_w2c[:3, 3],
                    dtype=candidate_xyz.dtype,
                    device=candidate_xyz.device,
                )
                candidate_xyz_cam = candidate_xyz @ rot_c_w.T + trans_c_w
                dists = torch.linalg.norm(
                    candidate_xyz
                    - torch.as_tensor(
                        center_world,
                        dtype=candidate_xyz.dtype,
                        device=candidate_xyz.device,
                    ),
                    dim=1,
                )
                keep_front = (candidate_xyz_cam[:, 2] > min_cam_z) & (
                    (dists < front_radius) if front_radius > 0.0 else torch.ones_like(dists, dtype=torch.bool)
                )
                keep_back = (candidate_xyz_cam[:, 2] <= min_cam_z) & (
                    (dists < back_radius) if back_radius > 0.0 else torch.zeros_like(dists, dtype=torch.bool)
                )
                front_mask = torch.logical_or(keep_front, keep_back)
            candidate_xyz = candidate_xyz[front_mask]
            if shape_rows is not None:
                shape_rows = shape_rows[front_mask]
            if candidate_xyz.shape[0] == 0:
                return None
        radius_rows = None
        max_radius = float(training_cfg.get("lio_local_map_radius", 35.0))
        if max_radius > 0.0 and not use_local_map_box and not use_front_only:
            if use_recent_kf_radius and recent_ids:
                radius_mask = torch.zeros(
                    (candidate_xyz.shape[0],),
                    dtype=torch.bool,
                    device=candidate_xyz.device,
                )
                for kf_id in recent_ids:
                    if kf_id not in self.cameras:
                        continue
                    kf_center = self._camera_to_T_w_c_np(self.cameras[kf_id])[:3, 3]
                    dists = torch.linalg.norm(
                        candidate_xyz
                        - torch.as_tensor(
                            kf_center,
                            dtype=candidate_xyz.dtype,
                            device=candidate_xyz.device,
                        ),
                        dim=1,
                    )
                    radius_mask = torch.logical_or(radius_mask, dists < max_radius)
                if sparse_target_gather:
                    radius_rows = torch.nonzero(radius_mask, as_tuple=True)[0]
                else:
                    candidate_xyz = candidate_xyz[radius_mask]
                    if shape_rows is not None:
                        shape_rows = shape_rows[radius_mask]
            else:
                center_world = pred_T_w_c[:3, 3]
                dists = torch.linalg.norm(
                    candidate_xyz
                    - torch.as_tensor(
                        center_world,
                        dtype=candidate_xyz.dtype,
                        device=candidate_xyz.device,
                    ),
                    dim=1,
                )
                if sparse_target_gather:
                    radius_rows = torch.nonzero(dists < max_radius, as_tuple=True)[0]
                else:
                    candidate_xyz = candidate_xyz[dists < max_radius]
                    if shape_rows is not None:
                        shape_rows = shape_rows[dists < max_radius]
            if (radius_rows.numel() if radius_rows is not None else candidate_xyz.shape[0]) == 0:
                return None
        candidate_count = int(
            radius_rows.numel() if radius_rows is not None else candidate_xyz.shape[0]
        )
        self._last_local_points_after_sampling = candidate_count
        self._last_lio_local_map_candidate_count = candidate_count
        max_points = 0 if skip_max_points else int(
            training_cfg.get("lio_local_map_max_points", 12000)
        )
        if max_points > 0 and candidate_count > max_points:
            sample_idx = torch.randperm(
                candidate_count, device=candidate_xyz.device
            )[:max_points]
            if radius_rows is not None:
                radius_rows = radius_rows[sample_idx]
            else:
                candidate_xyz = candidate_xyz[sample_idx]
                if shape_rows is not None:
                    shape_rows = shape_rows[sample_idx]
        if radius_rows is not None:
            candidate_xyz = candidate_xyz.index_select(0, radius_rows)
            if shape_rows is not None:
                shape_rows = shape_rows.index_select(0, radius_rows)
        self._last_lio_local_map_used_count = int(candidate_xyz.shape[0])
        xyz = candidate_xyz.detach().cpu().numpy().astype(np.float32)
        if shape_rows is not None:
            self._ellipsoid_retry_rows = (
                int(self._lio_local_map_query_frame_uid),
                int(getattr(self, "_frontend_gaussian_sync_version", 0)),
                int(getattr(self, "_loop_pose_version", 0)), shape_rows, xyz)
        return xyz

    @timed_stage("tracking_registration_prepare")
    def _prepare_lio_scan_to_map_registration(
        self,
        prev,
        viewpoint,
        pred_T_w_c=None,
    ):
        # An early failure before the map query is not a failed registration
        # against the previous frame's map source.
        self._last_lio_local_map_source = "none"
        self._last_lio_lidar_submap_keyframe_count = 0
        try:
            import open3d as o3d
        except ImportError:
            return None

        self._lio_local_map_query_frame_uid = int(viewpoint.uid)

        depth_max_override = self.config["Training"].get(
            "loose_lio_lidar_depth_max",
            self.config["Dataset"].get("lidar_depth_max", None),
        )
        source_points = self._lidar_points_in_lidar(
            viewpoint, max_depth_override=depth_max_override
        )
        if source_points is None:
            return None
        if pred_T_w_c is None:
            pred_T_w_c = self._lio_propagate(prev, viewpoint)
        voxel_size = float(self.config["Training"].get("lio_lidar_voxel_size", 0.3))
        if voxel_size > 0.0:
            source_pcd = o3d.geometry.PointCloud()
            # NumPy performs the exact float32-to-double conversion in bulk.
            source_pcd.points = o3d.utility.Vector3dVector(np.asarray(source_points, dtype=np.float64))
            source_pcd = source_pcd.voxel_down_sample(voxel_size)
            source_points = np.asarray(source_pcd.points, dtype=np.float32)
        self._last_source_points_after_voxel = int(source_points.shape[0])
        min_points = int(self.config["Training"].get("lio_lidar_min_points", 150))
        if source_points is None or source_points.shape[0] < min_points:
            return None

        target_points = self._lio_local_map_points(pred_T_w_c)
        if target_points is None or target_points.shape[0] < min_points:
            return None

        target = o3d.geometry.PointCloud()
        target.points = o3d.utility.Vector3dVector(np.asarray(target_points, dtype=np.float64))
        if voxel_size > 0.0:
            target = target.voxel_down_sample(voxel_size)
        target_points = np.asarray(target.points, dtype=np.float32)
        max_voxelized_points = int(
            self.config["Training"].get("lio_local_map_max_voxelized_points", 20000)
        )
        if max_voxelized_points > 0 and target_points.shape[0] > max_voxelized_points:
            target_points = self._uniform_subsample_np(
                target_points, max_voxelized_points
            ).astype(np.float32, copy=False)
        self._last_lio_local_map_voxelized_count = int(target_points.shape[0])
        if target_points.shape[0] < min_points:
            return None
        if (
            self.config["Training"].get("lio_debug", True)
            and int(viewpoint.uid) != self._last_lio_local_map_size_log_frame
        ):
            Log(
                "LIO local map stats: "
                f"frame={int(viewpoint.uid)}, "
                f"source_points_before_sampling={int(self._last_source_points_before_sampling)}, "
                f"source_ground_points_before={int(self._last_source_ground_points_before)}, "
                f"source_ground_points_after={int(self._last_source_ground_points_after)}, "
                f"source_points_after_sampling={int(self._last_source_points_after_sampling)}, "
                f"source_points_after_voxel={int(self._last_source_points_after_voxel)}, "
                f"local_map_source={self._last_lio_local_map_source}, "
                f"lidar_submap_keyframes={int(self._last_lio_lidar_submap_keyframe_count)}, "
                f"local_points_before_sampling={int(self._last_local_points_before_sampling)}, "
                f"local_ground_points_before={int(self._last_local_ground_points_before)}, "
                f"local_ground_points_after={int(self._last_local_ground_points_after)}, "
                f"local_points_after_sampling={int(self._last_local_points_after_sampling)}, "
                f"local_map_candidates={int(self._last_lio_local_map_candidate_count)}, "
                f"local_map_used={int(self._last_lio_local_map_used_count)}, "
                f"local_map_voxelized={int(self._last_lio_local_map_voxelized_count)}",
                tag="Frontend",
            )
            self._last_lio_local_map_size_log_frame = int(viewpoint.uid)

        lidar_extrinsic = getattr(self.dataset, "lidar_extrinsic", None)
        if lidar_extrinsic is None:
            return None
        T_w_l_init = np.asarray(pred_T_w_c, dtype=np.float64) @ np.asarray(
            lidar_extrinsic, dtype=np.float64
        )
        return {
            "o3d": o3d,
            "source_points": np.asarray(source_points, dtype=np.float32),
            "target_points": np.asarray(target_points, dtype=np.float32),
            "ellipsoid_retry_rows": getattr(self, "_ellipsoid_retry_rows", None),
            "pred_T_w_c": np.asarray(pred_T_w_c, dtype=np.float64),
            "T_w_l_init": T_w_l_init.astype(np.float64),
            "lidar_extrinsic": np.asarray(lidar_extrinsic, dtype=np.float64),
            "voxel_size": float(voxel_size),
            "min_points": int(min_points),
        }

    @staticmethod
    def _uniform_subsample_np(points, max_points):
        points = np.asarray(points)
        max_points = int(max_points)
        if max_points <= 0 or points.shape[0] <= max_points:
            return points
        sample_idx = np.linspace(
            0, points.shape[0] - 1, num=max_points, dtype=np.int64
        )
        return points[sample_idx]
