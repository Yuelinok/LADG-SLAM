"""Dynamic object lifecycle, association and observation replay for dynamic mapping.

Per-camera poses are immutable observations of object motion, never a lookup
of the registry's newest pose during replay.
"""

import copy

import numpy as np
import torch

from utils.logging_utils import Log


def _copy_eval_observations(value):
    """Small CPU-only evaluation metadata, independent of live camera storage."""
    if torch.is_tensor(value):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {key: _copy_eval_observations(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_copy_eval_observations(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_copy_eval_observations(item) for item in value)
    return copy.deepcopy(value)


class DynamicObjectBackendMixin:
    def _dynamic_enabled(self):
        training = self.config.get("Training", {})
        return bool(training.get("use_dynamic_gaussians", False)) and not (
            self.monocular and not self.initialized
            and training.get("defer_dynamic_gaussians_until_initialized", True)
        )

    @staticmethod
    def _dynamic_camera_signature(viewpoint):
        return tuple((id(value), getattr(value, "_version", 0))
                     for value in (viewpoint.R, viewpoint.T))

    def _rebase_dynamic_view(self, viewpoint):
        """Transport observations after camera BA; loop transport updates the anchor."""
        if not getattr(viewpoint, "_dynamic_objects_resolved", False):
            return
        signature = self._dynamic_camera_signature(viewpoint)
        if signature == getattr(viewpoint, "_dynamic_camera_signature", None):
            return
        current = self._camera_to_world_matrix(viewpoint).detach()
        previous = viewpoint._dynamic_pose_camera_to_world.to(current)
        correction = current @ torch.linalg.inv(previous)
        from main.loop.gaussian_loop_correction import correct_object_poses
        correct_object_poses(viewpoint, correction.cpu().numpy())
        viewpoint._dynamic_pose_camera_to_world = current.clone()
        viewpoint._dynamic_camera_signature = signature
        self._dynamic_pose_sync_pending.add(int(viewpoint.uid))

    def _refresh_dynamic_registry_poses(self):
        # Loop closure can change every historical camera independently. Reuse
        # its transported object observation before associating the next frame.
        for obj_id, state in self.dynamic_objects.items():
            view = self.viewpoints.get(int(state.get("last_frame", -1)))
            if view is not None:
                self._rebase_dynamic_view(view)
                pose = getattr(view, "dynamic_obj_poses", {}).get(obj_id)
                if pose is not None:
                    old_pose = state.get("last_pose")
                    if old_pose is not None and state.get("velocity_world") is not None:
                        rotation = pose[0].to(self.device) @ old_pose[0].to(self.device).T
                        state["velocity_world"] = rotation @ state["velocity_world"].to(self.device)
                    state["last_pose"] = tuple(x.detach().to(self.device).clone() for x in pose)
                    state["last_center_world"] = state["last_pose"][1].clone()
            detected = self.viewpoints.get(int(state.get("last_detected_frame", -1)))
            if detected is not None:
                self._rebase_dynamic_view(detected)
                pose = getattr(detected, "dynamic_obj_poses", {}).get(obj_id)
                if pose is not None:
                    state["last_detected_pose"] = tuple(x.detach().to(self.device).clone() for x in pose)

    def _resolve_dynamic_object_boxes(self, viewpoint):
        if getattr(viewpoint, "_dynamic_objects_resolved", False):
            self._rebase_dynamic_view(viewpoint)
            return getattr(viewpoint, "dynamic_boxes3d", []) or []
        self._refresh_dynamic_registry_poses()
        boxes = self._associate_dynamic_keyframe_boxes(viewpoint)
        poses = {}
        for box in boxes:
            obj_id = int(box["id"])
            pose = box.get("pose_world", self.dynamic_objects.get(obj_id, {}).get("last_pose"))
            if pose is None:
                continue
            pose = tuple(x.detach().clone() for x in pose)
            box["pose_world"] = pose
            poses[obj_id] = pose
        viewpoint.dynamic_obj_poses = poses
        viewpoint._dynamic_objects_resolved = True
        viewpoint._dynamic_pose_camera_to_world = self._camera_to_world_matrix(viewpoint).detach().clone()
        viewpoint._dynamic_camera_signature = self._dynamic_camera_signature(viewpoint)
        self._dynamic_pose_sync_pending.add(int(viewpoint.uid))
        from main.dynamic.dynamic_observation_recovery import record_observations
        record_observations(self, viewpoint)
        return boxes

    def _dynamic_object_poses_world(self, viewpoint):
        self._resolve_dynamic_object_boxes(viewpoint)
        return {int(obj_id): tuple(x.to(device=self.device, dtype=torch.float32) for x in pose)
                for obj_id, pose in viewpoint.dynamic_obj_poses.items()}

    def _invalidate_dynamic_rows(self):
        # Bootstrap replacement/identity merging can prune and append in one
        # transaction, even leaving the point count unchanged. Rebuild row maps.
        self.occ_aware_visibility.clear()
        runtime = getattr(self.mapper, "_indexed_runtime", None)
        if runtime is not None:
            self.mapper._indexed_runtime = None

    def _prepare_dynamic_keyframe(self, viewpoint):
        if not self._dynamic_enabled():
            return False
        self._resolve_dynamic_object_boxes(viewpoint)
        self._invalidate_dynamic_rows()
        return True

    def _prepare_dynamic_nonkeyframe(self, viewpoint):
        """Observe known objects without changing keyframe model lifecycle.

        A cached image may be trained much later. Estimate its pose on arrival,
        without registering new objects or spending a bootstrap/replacement hit.
        """
        if not self._dynamic_enabled():
            return
        if self.config.get('Training', {}).get('dynamic_object_initialize_on_nonkeyframes', False):
            from main.dynamic.dynamic_nonkeyframe import observe_and_initialize_nonkeyframe
            return observe_and_initialize_nonkeyframe(self, viewpoint)
        self._refresh_dynamic_registry_poses()
        boxes = self._filter_dynamic_object_boxes(viewpoint,
            getattr(viewpoint, "dynamic_boxes3d", []) or [])
        poses, resolved = {}, []
        boxes = self._group_current_dynamic_boxes(boxes, viewpoint=viewpoint)
        from main.dynamic.dynamic_object_association import reserve_current_objects, excluded_current_objects
        reservations = reserve_current_objects(self, boxes)
        for box in boxes:
            excluded = excluded_current_objects(self, box, reservations, resolved)
            mapped = [self.dynamic_track_to_obj[track_id]
                for track_id in self._dynamic_box_source_track_ids(box)
                if track_id in self.dynamic_track_to_obj
                and self.dynamic_track_to_obj[track_id] not in excluded]
            obj_id = mapped[0] if mapped else self._match_dynamic_object(viewpoint, box, excluded_obj_ids=excluded)
            if obj_id not in self.dynamic_objects:
                continue
            box = self._copy_dynamic_box(box, obj_id)
            pose = self._dynamic_box_pose_world(viewpoint, box)
            if pose is None:
                continue
            _, rotation, center = pose
            poses[int(obj_id)] = (rotation.detach().clone(), center.detach().clone())
            box["pose_world"] = poses[int(obj_id)]
            resolved.append(box)
        from main.dynamic.dynamic_observation_recovery import recover_nonkeyframe
        resolved, poses = recover_nonkeyframe(self, viewpoint, resolved, poses)
        viewpoint.dynamic_boxes3d = resolved
        viewpoint.dynamic_obj_poses = poses
        viewpoint._dynamic_objects_resolved = True
        viewpoint._dynamic_pose_camera_to_world = self._camera_to_world_matrix(viewpoint).detach().clone()
        viewpoint._dynamic_camera_signature = self._dynamic_camera_signature(viewpoint)
        self._dynamic_pose_sync_pending.add(int(viewpoint.uid))

        from main.dynamic.dynamic_observation_recovery import record_observations
        record_observations(self, viewpoint)

    def _add_dynamic_keyframe(self, frame_idx, viewpoint, static_start, static_end, init=False):
        training = self.config.get("Training", {})
        if training.get("dynamic_object_convert_static_gaussians", True):
            self._assign_dynamic_gaussian_objects(viewpoint, static_start, static_end,
                mark_dynamic=True, prefer_model_distance=True)
        obj_ids = [int(box["id"]) for box in getattr(viewpoint, "dynamic_boxes3d", [])
                   if int(box.get("id", -1)) >= 0
                   and not box.get('_observation_recovery_render_only', False)]
        if obj_ids and training.get("replace_dynamic_gaussians_per_keyframe", True):
            self.gaussians.prune_dynamic_objects(obj_ids)
            for obj_id in obj_ids:
                self.dynamic_objects.get(obj_id, {}).pop('_measured_insertions', None)
        from main.dynamic.dynamic_measured_surface import keyframe_insertion_view
        insertion_view = keyframe_insertion_view(self, viewpoint)
        start = len(self.gaussians._xyz)
        depth = getattr(viewpoint, "lidar_depth_raw", None)
        if depth is None:
            depth = getattr(viewpoint, "depth", None)
        self.gaussians.extend_from_pcd_seq(insertion_view, kf_id=frame_idx, init=init,
            depthmap=depth, add_dygs=True)
        end = len(self.gaussians._xyz)
        if end > start:
            self._assign_dynamic_gaussian_objects(insertion_view, start, end)
            self._prune_duplicate_dynamic_gaussians(start, end)
            self._record_dynamic_measured_insertions(insertion_view, start, len(self.gaussians._xyz))
        if training.get("use_dynamic_gaussian_pruning", False):
            self.prune_dynamic_gaussians(viewpoint, use_init_boxes=init)
        if training.get("use_dynamic_surface_densification", False):
            from main.dynamic.dynamic_densifier import densify_dynamic_objects
            stats = densify_dynamic_objects(self.gaussians, viewpoint, self.config)
            viewpoint._dynamic_densification_stats = stats
            if stats.get("added", 0):
                from main.mapping.gaussian_map_growth_diagnostics import record_map_growth
                record_map_growth(self.mapper, self.gaussians, "dynamic_surface",
                                  added=int(stats["added"]))
                Log("DynamicSurface frame={} added={} points={}".format(
                    frame_idx, stats["added"], int(self.gaussians.dygs.sum())), tag="Mapping")
        if training.get('use_dynamic_image_surface_completion', False):
            self._complete_dynamic_image_surface(viewpoint, kf_id=frame_idx)
        self._invalidate_dynamic_rows()
        Log("DynamicMap frame={} objects={} active={} gaussians={}".format(
            frame_idx, len(self.dynamic_objects), len(viewpoint.dynamic_obj_poses),
            int(self.gaussians.dygs.sum().item())), tag="Mapping")

    def _complete_dynamic_image_surface(self, viewpoint, kf_id=None):
        if not self.config.get('Training', {}).get('use_dynamic_image_surface_completion', False):
            return 0
        from main.dynamic.dynamic_image_surface_backend import complete_dynamic_image_surfaces
        stats = complete_dynamic_image_surfaces(self.gaussians, viewpoint, self.config, kf_id=kf_id)
        viewpoint._dynamic_image_surface_stats = stats
        added = int(stats['added'])
        if added:
            from main.mapping.gaussian_map_growth_diagnostics import record_map_growth
            record_map_growth(self.mapper, self.gaussians, 'dynamic_image_surface_model', added=added)
            self._invalidate_dynamic_rows()
            Log('DynamicImageSurface frame={} added={} measured=False'.format(
                viewpoint.uid, added), tag='Mapping')
        return added

    def _dynamic_pose_metadata(self, full_history=False, frame_ids=None, consume_pending=True):
        """Copy per-frame observations, including an explicit empty/pending state.

        Non-keyframe acknowledgements request only their own UID and leave the
        pending sync set intact. No Gaussian snapshot or registry state crosses
        this lightweight path.
        """
        from main.dynamic.dynamic_recovery_freeze import render_only_object_ids

        ids = (set(map(int, frame_ids)) if frame_ids is not None else
               set(self.viewpoints) if full_history else
               set(self.current_window) | self._dynamic_pose_sync_pending)
        poses, statuses = {}, {}
        scale = max(float(self.config.get("Training", {}).get(
            "dynamic_residual_time_scale", 100.0)), 1.0)
        version = int(getattr(self.gaussians, "loop_map_version", 0))
        for uid in ids:
            view = self.viewpoints.get(int(uid))
            if view is None:
                continue
            resolved = bool(getattr(view, "_dynamic_objects_resolved", False))
            if resolved:
                self._rebase_dynamic_view(view)
                poses[int(uid)] = {int(obj_id): tuple(x.detach().cpu().clone() for x in pose)
                    for obj_id, pose in view.dynamic_obj_poses.items()}
            else:
                poses[int(uid)] = {}
            statuses[int(uid)] = dict(uid=int(view.uid), resolved=resolved,
                frame_time=float(view.uid) / scale, loop_version=version)
            if resolved:
                render_only = render_only_object_ids(view).intersection(poses[int(uid)])
                if render_only:
                    statuses[int(uid)]['render_only_ids'] = tuple(sorted(render_only))
            observations = getattr(view, '_dynamic_eval_observations', None)
            if resolved and isinstance(observations, dict) and observations.get('uid') == int(uid):
                statuses[int(uid)]['eval_observations'] = _copy_eval_observations(observations)
        if consume_pending:
            self._dynamic_pose_sync_pending.difference_update(ids)
        return dict(dynamic_obj_poses=poses, dynamic_pose_status=statuses)

    def _dynamic_pose_packet(self, full_history=False):
        """Legacy pose-only API: unresolved frames are never claimed as empty."""
        metadata = self._dynamic_pose_metadata(full_history=full_history)
        return {uid: poses for uid, poses in metadata["dynamic_obj_poses"].items()
                if metadata["dynamic_pose_status"][uid]["resolved"]}

    def _reset_dynamic_object_registry(self):
        self.dynamic_objects = {}
        self.dynamic_track_to_obj = {}
        self.next_dynamic_obj_id = 1

    def _world_to_camera_points(self, points_world, viewpoint):
        w2c = torch.eye(4, dtype=torch.float32, device=self.device)
        w2c[:3, :3] = viewpoint.R.to(self.device)
        w2c[:3, 3] = viewpoint.T.to(self.device)
        points_h = torch.cat(
            [points_world, torch.ones((points_world.shape[0], 1), device=self.device)],
            dim=1,
        )
        return (w2c @ points_h.T).T[:, :3]

    def _camera_to_world_matrix(self, viewpoint):
        w2c = torch.eye(4, dtype=torch.float32, device=self.device)
        w2c[:3, :3] = viewpoint.R.to(self.device)
        w2c[:3, 3] = viewpoint.T.to(self.device)
        return torch.linalg.inv(w2c)

    def _dynamic_object_local_points(self, obj_id):
        """Physical raw surface; render topology and learned deltas are excluded."""
        from main.dynamic.dynamic_measured_surface import local_points
        measured = local_points(self, obj_id)
        return (torch.as_tensor(measured, device=self.device, dtype=torch.float32)
                if len(measured) else None)

    def _record_dynamic_measured_insertions(self, viewpoint, start_idx, end_idx):
        from main.dynamic.dynamic_measured_surface import record_insertions
        record_insertions(self, viewpoint, start_idx, end_idx)

    @staticmethod
    def _rigid_transform_local_to_world(source_local, target_world):
        source_center = source_local.mean(dim=0)
        target_center = target_world.mean(dim=0)
        source_zero = source_local - source_center[None, :]
        target_zero = target_world - target_center[None, :]
        cov = source_zero.T @ target_zero / max(source_local.shape[0] - 1, 1)
        u, _, vh = torch.linalg.svd(cov)
        rot = vh.T @ u.T
        if torch.det(rot) < 0:
            vh[-1, :] *= -1
            rot = vh.T @ u.T
        center = target_center - source_center @ rot.T
        return rot, center

    def _dynamic_icp_pose_world(
        self, obj_id, points_world, init_rot_world_obj, init_center_world
    ):
        if int(obj_id) < 0:
            return None
        training_cfg = self.config.get("Training", {})
        if str(training_cfg.get("dynamic_object_pose_method", "icp")).lower() != "icp":
            return None

        source_local = self._dynamic_object_local_points(obj_id)
        if source_local is None:
            return None
        min_points = int(training_cfg.get("dynamic_object_icp_min_points", 20))
        if source_local.shape[0] < min_points or points_world.shape[0] < min_points:
            return None

        max_source_points = int(training_cfg.get("dynamic_object_icp_max_source_points", 1200))
        max_target_points = int(training_cfg.get("dynamic_object_icp_max_target_points", 500))
        if source_local.shape[0] > max_source_points:
            from main.dynamic.dynamic_measured_surface import balanced_indices
            source_local = source_local[torch.as_tensor(
                balanced_indices(source_local.detach().cpu().numpy(), max_source_points),
                device=self.device, dtype=torch.long)]
        if points_world.shape[0] > max_target_points:
            points_world = points_world[
                torch.linspace(
                    0,
                    points_world.shape[0] - 1,
                    max_target_points,
                    device=self.device,
                ).long()
            ]

        if training_cfg.get("dynamic_object_icp_upright", False):
            from main.dynamic.dynamic_upright_icp import upright_icp_pose_world
            diagnostics = {}
            pose = upright_icp_pose_world(
                source_local, points_world, init_rot_world_obj, init_center_world,
                iters=int(training_cfg.get("dynamic_object_icp_iters", 8)),
                min_points=min_points,
                max_correspondence=float(training_cfg.get("dynamic_object_icp_max_correspondence", 1.2)),
                min_fitness=float(training_cfg.get("dynamic_object_icp_min_fitness", 0.25)),
                max_rmse=float(training_cfg.get("dynamic_object_icp_max_rmse", 0.8)),
                trim_fraction=float(training_cfg.get("dynamic_object_icp_trim_fraction", 0.85)),
                diagnostics=diagnostics,
            )
            self._last_dynamic_icp_stats = dict(obj_id=int(obj_id), **diagnostics)
            if training_cfg.get("dynamic_object_debug", False):
                Log(f"Dynamic upright ICP obj_id={obj_id}: {diagnostics}", tag="Backend")
            return pose

        rot = init_rot_world_obj
        center = init_center_world
        max_corr = float(training_cfg.get("dynamic_object_icp_max_correspondence", 1.2))
        max_corr2 = max_corr * max_corr
        iters = int(training_cfg.get("dynamic_object_icp_iters", 8))
        min_fitness = float(training_cfg.get("dynamic_object_icp_min_fitness", 0.25))
        max_rmse = float(training_cfg.get("dynamic_object_icp_max_rmse", 0.8))

        best_pose = None
        for _ in range(max(1, iters)):
            source_world = source_local @ rot.T + center[None, :]
            distances = torch.cdist(points_world, source_world) ** 2
            min_dist2, nn_idx = torch.min(distances, dim=1)
            valid = min_dist2 < max_corr2
            if int(valid.sum().item()) < min_points:
                break

            matched_source = source_local[nn_idx[valid]]
            matched_target = points_world[valid]
            try:
                rot, center = self._rigid_transform_local_to_world(
                    matched_source, matched_target
                )
            except Exception:
                break
            rmse = float(torch.sqrt(torch.mean(min_dist2[valid])).item())
            fitness = float(valid.float().mean().item())
            best_pose = (rot, center, fitness, rmse)

        if best_pose is None:
            return None
        rot, center, fitness, rmse = best_pose
        if fitness < min_fitness or rmse > max_rmse:
            if training_cfg.get("dynamic_object_debug", False):
                Log(
                    f"Dynamic ICP rejected obj_id={obj_id}: "
                    f"fitness={fitness:.2f}, rmse={rmse:.2f}",
                    tag="Backend",
                )
            return None
        if training_cfg.get("dynamic_object_debug", False):
            Log(
                f"Dynamic ICP accepted obj_id={obj_id}: "
                f"fitness={fitness:.2f}, rmse={rmse:.2f}",
                tag="Backend",
            )
        return rot, center

    def _dynamic_box_pose_world(self, viewpoint, box, require_id=True, initial_pose=None):
        obj_id = int(box.get("id", -1))
        if require_id and obj_id < 0:
            return None
        visual_observation = (
            self.config['Training'].get('dynamic_object_visual_motion_prior', False)
            and int(obj_id) in self.dynamic_objects
            and bool(box.get('_backend_resolved', False))
            and not bool(box.get('predicted', False)))
        visual_signature = (tuple((id(value), getattr(value, '_version', 0))
                                  for value in (viewpoint.R, viewpoint.T))
                            if visual_observation else None)
        if visual_observation:
            cached = getattr(viewpoint, '_dynamic_visual_pose_cache', {}).get(int(obj_id))
            if cached is not None and cached[0] == visual_signature:
                from main.dynamic.dynamic_pose_quality import STATS, publish
                quality = getattr(viewpoint, STATS, {}).get(int(obj_id))
                if quality is not None:
                    publish(viewpoint, box, obj_id, quality)
                    if quality['status'] == 'unavailable':
                        return None
                return (obj_id, *(torch.as_tensor(value, device=self.device, dtype=torch.float32)
                                  for value in cached[1:3]))
        lidar = getattr(viewpoint, "lidar", None)
        lidar_extrinsic = getattr(viewpoint, "lidar_extrinsic", None)
        if lidar is None or lidar_extrinsic is None:
            return None

        point_indices = box.get("point_indices", None)
        if point_indices is not None and len(point_indices) > 0:
            points_lidar = np.asarray(lidar[point_indices, :3], dtype=np.float32)
        else:
            points_lidar = np.asarray(box["center"], dtype=np.float32).reshape(1, 3)
        if points_lidar.shape[0] == 0:
            return None

        anchor_points = points_lidar
        if self.config.get('Training', {}).get('use_sam2_dynamic', False):
            original = np.asarray(box.get('motionbev_point_indices', []), dtype=np.int64).reshape(-1)
            original = original[(original >= 0) & (original < len(lidar))]
            if len(original):
                measured = np.asarray(lidar[original, :3], dtype=np.float32)
                measured = measured[np.isfinite(measured).all(axis=1)]
                if len(measured):
                    anchor_points = measured
        # Completion supplies richer ICP targets below. It must not redefine
        # an object's canonical origin/PCA merely by changing sample density.
        center_lidar = anchor_points.mean(axis=0)
        yaw = 0.0
        if anchor_points.shape[0] >= 3:
            xy = anchor_points[:, :2] - center_lidar[None, :2]
            cov = xy.T @ xy / max(anchor_points.shape[0] - 1, 1)
            try:
                eigvals, eigvecs = np.linalg.eigh(cov)
                direction = eigvecs[:, int(np.argmax(eigvals))]
                yaw = float(np.arctan2(direction[1], direction[0]))
            except Exception:
                yaw = 0.0
        cos_yaw = float(np.cos(yaw))
        sin_yaw = float(np.sin(yaw))
        rot_lidar_obj = torch.tensor(
            [
                [cos_yaw, -sin_yaw, 0.0],
                [sin_yaw, cos_yaw, 0.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=torch.float32,
            device=self.device,
        )

        lidar_extrinsic = torch.as_tensor(
            lidar_extrinsic, dtype=torch.float32, device=self.device
        )
        c2w = self._camera_to_world_matrix(viewpoint)
        lidar_to_world = c2w @ lidar_extrinsic
        center_lidar_h = torch.tensor(
            [center_lidar[0], center_lidar[1], center_lidar[2], 1.0],
            dtype=torch.float32,
            device=self.device,
        )
        center_world = (lidar_to_world @ center_lidar_h)[:3]
        rot_world_obj = lidar_to_world[:3, :3] @ rot_lidar_obj
        fallback_rot_world_obj = rot_world_obj
        fallback_center_world = center_world
        if int(obj_id) >= 0:
            obj_state = self.dynamic_objects.get(int(obj_id), None)
            previous_pose = None if obj_state is None else obj_state.get("last_pose", None)
            if previous_pose is not None and str(
                self.config["Training"].get(
                    "dynamic_object_icp_init", "previous_rotation"
                )
            ).lower() in ("previous", "previous_pose", "previous_rotation"):
                prev_rot, prev_center = previous_pose
                prev_rot = prev_rot.to(device=self.device, dtype=torch.float32)
                prev_center = prev_center.to(device=self.device, dtype=torch.float32)
                if str(
                    self.config["Training"].get(
                        "dynamic_object_icp_init", "previous_rotation"
                    )
                ).lower() in ("previous", "previous_pose"):
                    center_shift = center_world - prev_center
                    max_shift = float(
                        self.config["Training"].get(
                            "dynamic_object_icp_previous_max_center_shift", 6.0
                        )
                    )
                    if float(torch.linalg.norm(center_shift).item()) <= max_shift:
                        center_world = prev_center
                    else:
                        center_world = center_world
                rot_world_obj = prev_rot
                fallback_rot_world_obj = prev_rot
                fallback_center_world = center_world
        if initial_pose is not None:
            initial_rotation, initial_center = initial_pose
            initial_rotation = torch.as_tensor(
                initial_rotation, device=self.device, dtype=torch.float32
            ).detach().clone()
            initial_center = torch.as_tensor(
                initial_center, device=self.device, dtype=torch.float32
            ).detach().clone()
            if (initial_rotation.shape != (3, 3) or initial_center.shape != (3,)
                    or not bool(torch.isfinite(initial_rotation).all())
                    or not bool(torch.isfinite(initial_center).all())):
                raise ValueError("Dynamic initial pose must contain a finite 3x3 rotation and 3-vector center")
            rot_world_obj, center_world = initial_rotation, initial_center
            fallback_rot_world_obj, fallback_center_world = initial_rotation, initial_center
        visual_prior, visual_stats, icp_pose = None, None, None
        if visual_observation:
            from main.dynamic.dynamic_visual_motion import prior_for_observation
            visual_prior, visual_stats = prior_for_observation(self, viewpoint, box, obj_id)
            if visual_prior is not None:
                rot_world_obj, center_world = (
                    torch.as_tensor(value, device=self.device, dtype=torch.float32)
                    for value in visual_prior)
                fallback_rot_world_obj, fallback_center_world = rot_world_obj, center_world
            else:
                # An expired image prediction may still seed current measured
                # registration. This seed alone never authorizes rendering or
                # refreshes a measured anchor.
                from main.dynamic.dynamic_motion_consistency import measured_icp_initializer
                motion_seed = measured_icp_initializer(self, viewpoint, obj_id)
                if motion_seed is not None:
                    rot_world_obj, center_world = (torch.as_tensor(
                        value, device=self.device, dtype=torch.float32) for value in motion_seed)
        if int(obj_id) >= 0:
            points_lidar_t = torch.as_tensor(
                points_lidar, dtype=torch.float32, device=self.device
            )
            points_lidar_h = torch.cat(
                [
                    points_lidar_t,
                    torch.ones((points_lidar_t.shape[0], 1), device=self.device),
                ],
                dim=1,
            )
            points_world = (lidar_to_world @ points_lidar_h.T).T[:, :3]
            icp_pose = self._dynamic_icp_pose_world(
                obj_id, points_world, rot_world_obj, center_world
            )
            if visual_prior is not None:
                from main.dynamic.dynamic_visual_motion import choose_pose
                selected = choose_pose(visual_prior, icp_pose, self.config['Training'], visual_stats)
                rot_world_obj, center_world = (
                    torch.as_tensor(value, device=self.device, dtype=torch.float32)
                    for value in selected)
            elif icp_pose is not None:
                rot_world_obj, center_world = icp_pose
            else:
                rot_world_obj = fallback_rot_world_obj
                center_world = fallback_center_world
        from main.dynamic.dynamic_pose_quality import FIELD, admit, record
        admitted_icp = (icp_pose if visual_prior is None or
                        not (visual_stats or {}).get('icp_prior_fallback', True) else None)
        admitted_pose = admit(self, viewpoint, box, obj_id,
            (rot_world_obj, center_world), icp_pose=admitted_icp, visual_stats=visual_stats)
        if (admitted_pose is None and visual_prior is None and icp_pose is None
                and self.config['Training'].get('dynamic_sparse_birth_registration', False)):
            from main.dynamic.dynamic_pose_quality import sparse_birth_translation, publish
            proposal = sparse_birth_translation(self, viewpoint, box, obj_id)
            if proposal is not None:
                admitted_pose = admit(self, viewpoint, box, obj_id, proposal, icp_pose=proposal)
                if admitted_pose is not None:
                    rot_world_obj, center_world = admitted_pose
                    quality = dict(box[FIELD], reason='registered_sparse_birth_surfaces')
                    publish(viewpoint, box, obj_id, quality)
        quality = box[FIELD]
        if visual_observation:
            state = self.dynamic_objects[int(obj_id)]
            from main.dynamic.dynamic_visual_motion import update_trusted_motion
            if quality['status'] == 'measured':
                if quality['reason'] == 'independent_current_visual_motion':
                    update_trusted_motion(self, viewpoint, obj_id, (rot_world_obj, center_world), visual_stats)
                if int(viewpoint.uid) > int(state.get('_visual_observation_uid', -1)):
                    state['_visual_observation_uid'] = int(viewpoint.uid)
            state['visual_motion_stats'] = visual_stats
            stats = getattr(viewpoint, '_dynamic_visual_motion_stats', None)
            if stats is None:
                stats = viewpoint._dynamic_visual_motion_stats = {}
            stats[int(obj_id)] = visual_stats
            self._last_dynamic_visual_motion_stats = dict(obj_id=int(obj_id), **visual_stats)
            cache = getattr(viewpoint, '_dynamic_visual_pose_cache', None)
            if cache is None:
                cache = viewpoint._dynamic_visual_pose_cache = {}
            cache[int(obj_id)] = (visual_signature,
                rot_world_obj.detach().cpu().numpy().copy(), center_world.detach().cpu().numpy().copy())
        if admitted_pose is None:
            return None
        record(self, viewpoint, obj_id, admitted_pose, quality)
        return obj_id, rot_world_obj, center_world

    def _lidar_points_world_with_indices(self, viewpoint):
        lidar = getattr(viewpoint, "lidar", None)
        lidar_extrinsic = getattr(viewpoint, "lidar_extrinsic", None)
        if lidar is None or lidar_extrinsic is None or len(lidar) == 0:
            return None, None, None

        points_lidar = torch.as_tensor(
            lidar[:, :3], dtype=torch.float32, device=self.device
        )
        lidar_extrinsic = torch.as_tensor(
            lidar_extrinsic, dtype=torch.float32, device=self.device
        )
        c2w = self._camera_to_world_matrix(viewpoint)
        lidar_to_world = c2w @ lidar_extrinsic
        points_h = torch.cat(
            [points_lidar, torch.ones((points_lidar.shape[0], 1), device=self.device)],
            dim=1,
        )
        points_world = (lidar_to_world @ points_h.T).T[:, :3]
        indices = torch.arange(points_lidar.shape[0], dtype=torch.long, device=self.device)
        return points_lidar, points_world, indices

    def _world_points_to_lidar(self, points_world, viewpoint):
        lidar_extrinsic = getattr(viewpoint, "lidar_extrinsic", None)
        if lidar_extrinsic is None or points_world is None or points_world.numel() == 0:
            return None
        points_cam = self._world_to_camera_points(points_world, viewpoint)
        lidar_extrinsic = torch.as_tensor(
            lidar_extrinsic, dtype=torch.float32, device=self.device
        )
        cam_to_lidar = torch.linalg.inv(lidar_extrinsic)
        points_cam_h = torch.cat(
            [points_cam, torch.ones((points_cam.shape[0], 1), device=self.device)], dim=1
        )
        return (cam_to_lidar @ points_cam_h.T).T[:, :3]

    def _project_lidar_points_to_dynamic_mask(self, viewpoint, points_lidar, dilate=None):
        if points_lidar is None:
            return
        if isinstance(points_lidar, torch.Tensor):
            points_lidar = points_lidar.detach().cpu().numpy()
        points_lidar = np.asarray(points_lidar, dtype=np.float32).reshape(-1, 3)
        if points_lidar.shape[0] == 0:
            return

        lidar_extrinsic = getattr(viewpoint, "lidar_extrinsic", None)
        if lidar_extrinsic is None:
            return
        lidar_extrinsic = np.asarray(lidar_extrinsic, dtype=np.float32)
        points_h = np.concatenate(
            [points_lidar, np.ones((points_lidar.shape[0], 1), dtype=np.float32)],
            axis=1,
        )
        points_cam = (lidar_extrinsic @ points_h.T).T[:, :3]
        z = points_cam[:, 2]
        valid_z = z > 0.1
        if not np.any(valid_z):
            return

        z_safe = np.maximum(z, 1e-6)
        u = viewpoint.fx * points_cam[:, 0] / z_safe + viewpoint.cx
        v = viewpoint.fy * points_cam[:, 1] / z_safe + viewpoint.cy
        visible = (
            valid_z
            & (u >= 0)
            & (u < viewpoint.image_width)
            & (v >= 0)
            & (v < viewpoint.image_height)
        )
        if not np.any(visible):
            return

        if dilate is None:
            dilate = self.config["Training"].get(
                "dynamic_prediction_box_dilate",
                self.config["Dataset"].get("dynamic_box_dilate", 0),
            )
        dilate = int(dilate)
        x0 = max(0, int(np.floor(np.min(u[visible]))) - dilate)
        x1 = min(viewpoint.image_width - 1, int(np.ceil(np.max(u[visible]))) + dilate)
        y0 = max(0, int(np.floor(np.min(v[visible]))) - dilate)
        y1 = min(viewpoint.image_height - 1, int(np.ceil(np.max(v[visible]))) + dilate)
        if x1 < x0 or y1 < y0:
            return

        base_mask = getattr(viewpoint, "dynamic_image_mask", None)
        if base_mask is None:
            mask = np.zeros(
                (viewpoint.image_height, viewpoint.image_width), dtype=bool
            )
        else:
            if isinstance(base_mask, torch.Tensor):
                base_mask = base_mask.detach().cpu().numpy()
            mask = np.asarray(base_mask, dtype=bool).copy()
            if mask.shape != (viewpoint.image_height, viewpoint.image_width):
                mask = np.zeros(
                    (viewpoint.image_height, viewpoint.image_width), dtype=bool
                )
        mask[y0 : y1 + 1, x0 : x1 + 1] = True
        viewpoint.dynamic_image_mask = mask

        init_mask = getattr(viewpoint, "dynamic_init_image_mask", None)
        if init_mask is None:
            viewpoint.dynamic_init_image_mask = mask.copy()
            return
        if isinstance(init_mask, torch.Tensor):
            init_mask = init_mask.detach().cpu().numpy()
        init_mask = np.asarray(init_mask, dtype=bool).copy()
        if init_mask.shape == mask.shape:
            init_mask[y0 : y1 + 1, x0 : x1 + 1] = True
            viewpoint.dynamic_init_image_mask = init_mask
        else:
            viewpoint.dynamic_init_image_mask = mask.copy()

    def _make_dynamic_box_from_lidar_points(
        self, points_lidar, point_indices, obj_id, predicted=False, pose_world=None
    ):
        if points_lidar is None:
            return None
        if isinstance(points_lidar, torch.Tensor):
            points_lidar_np = points_lidar.detach().cpu().numpy()
        else:
            points_lidar_np = np.asarray(points_lidar, dtype=np.float32)
        points_lidar_np = points_lidar_np.reshape(-1, 3)
        if points_lidar_np.shape[0] == 0:
            return None

        margin = np.asarray(
            self.config["Dataset"].get("dynamic_box3d_margin", [0.3, 0.3, 0.2]),
            dtype=np.float32,
        )
        scale = float(
            self.config["Training"].get("dynamic_object_prediction_box_scale", 1.2)
        )
        box_min = points_lidar_np.min(axis=0)
        box_max = points_lidar_np.max(axis=0)
        center = 0.5 * (box_min + box_max)
        half_size = 0.5 * (box_max - box_min) * max(scale, 1.0) + margin
        min_size = np.asarray(
            self.config["Dataset"].get("dynamic_box3d_min_size", [0.8, 0.6, 0.6]),
            dtype=np.float32,
        )
        half_size = np.maximum(half_size, 0.5 * min_size)
        box_min = (center - half_size).astype(np.float32)
        box_max = (center + half_size).astype(np.float32)
        if point_indices is None:
            point_indices = np.empty((0,), dtype=np.int64)
        elif isinstance(point_indices, torch.Tensor):
            point_indices = point_indices.detach().cpu().numpy()
        point_indices = np.asarray(point_indices, dtype=np.int64).reshape(-1)
        box = {
            "id": int(obj_id),
            "track_id": -1,
            "source_track_ids": [],
            "_backend_resolved": True,
            "center": center.astype(np.float32),
            "box_min": box_min,
            "box_max": box_max,
            "corners": self._dynamic_box_corners(box_min, box_max),
            "point_indices": point_indices,
            "point_count": int(point_indices.size),
            "predicted": bool(predicted),
        }
        if pose_world is not None:
            box["pose_world"] = pose_world
        return box

    def _predict_missing_dynamic_objects(self, viewpoint, active_obj_ids):
        training_cfg = self.config.get("Training", {})
        if training_cfg.get('dynamic_object_observation_recovery', False):
            from main.dynamic.dynamic_observation_recovery import predict_missing
            return predict_missing(self, viewpoint, active_obj_ids)
        if not training_cfg.get("use_dynamic_object_prediction", False):
            return []
        if not self.dynamic_objects:
            return []

        frame_idx = int(getattr(viewpoint, "uid", -1))
        max_missed = int(training_cfg.get("dynamic_object_prediction_max_missed", 5))
        stop_z = float(training_cfg.get("dynamic_object_prediction_stop_z", 0.1))
        max_range = float(training_cfg.get("dynamic_object_prediction_max_range", 80.0))
        gate = float(training_cfg.get("dynamic_object_prediction_lidar_gate", 1.5))
        min_points = int(training_cfg.get("dynamic_object_prediction_min_lidar_points", 20))

        points_lidar, points_world, point_indices = self._lidar_points_world_with_indices(
            viewpoint
        )
        if points_lidar is None or points_world is None:
            return []

        predicted_boxes = []
        for obj_id, obj_state in self.dynamic_objects.items():
            obj_id = int(obj_id)
            if obj_id in active_obj_ids:
                continue
            last_pose = obj_state.get(
                "last_detected_pose", obj_state.get("last_pose", None)
            )
            if last_pose is None:
                continue
            source_local = self._dynamic_object_local_points(obj_id)
            if source_local is None or source_local.shape[0] < min_points:
                continue

            last_detected = int(
                obj_state.get("last_detected_frame", obj_state.get("last_frame", frame_idx))
            )
            missed = max(frame_idx - last_detected, 1)
            if missed > max_missed:
                obj_state["active"] = False
                continue

            rot_world_obj, center_world = last_pose
            rot_world_obj = rot_world_obj.to(device=self.device, dtype=torch.float32)
            center_world = center_world.to(device=self.device, dtype=torch.float32)
            velocity_world = obj_state.get("velocity_world", None)
            if velocity_world is not None:
                velocity_world = velocity_world.to(device=self.device, dtype=torch.float32)
                center_world = center_world + velocity_world * float(missed)

            center_cam = self._world_to_camera_points(center_world[None, :], viewpoint)[0]
            if float(center_cam[2].item()) <= stop_z:
                obj_state["active"] = False
                continue
            if float(torch.linalg.norm(center_cam).item()) > max_range:
                obj_state["active"] = False
                continue

            local_min = source_local.min(dim=0).values - gate
            local_max = source_local.max(dim=0).values + gate
            lidar_local = (points_world - center_world[None, :]) @ rot_world_obj
            coarse_mask = torch.all(
                (lidar_local >= local_min[None, :]) & (lidar_local <= local_max[None, :]),
                dim=1,
            )
            candidate_indices = torch.nonzero(coarse_mask, as_tuple=False).view(-1)
            if candidate_indices.numel() < min_points:
                obj_state["active"] = False
                continue

            source_world = source_local @ rot_world_obj.T + center_world[None, :]
            max_model_points = int(
                training_cfg.get("dynamic_object_prediction_max_model_points", 800)
            )
            if source_world.shape[0] > max_model_points:
                sample_idx = torch.linspace(
                    0,
                    source_world.shape[0] - 1,
                    max_model_points,
                    device=self.device,
                ).long()
                source_world_for_match = source_world[sample_idx]
            else:
                source_world_for_match = source_world

            candidate_world = points_world[candidate_indices]
            distances = torch.cdist(candidate_world, source_world_for_match)
            nearest = torch.min(distances, dim=1).values
            near_mask = nearest <= gate
            selected = candidate_indices[near_mask]
            if training_cfg.get("dynamic_filter_ground_points", True):
                ground_margin = float(
                    training_cfg.get("dynamic_lidar_ground_filter_margin", 0.25)
                )
                if ground_margin > 0.0 and selected.numel() > 0:
                    source_floor = torch.min(source_local[:, 2]) + ground_margin
                    selected_local = lidar_local[selected]
                    selected = selected[selected_local[:, 2] > source_floor]
            if selected.numel() < min_points:
                obj_state["active"] = False
                continue

            selected_world = points_world[selected]
            pose = self._dynamic_icp_pose_world(
                obj_id, selected_world, rot_world_obj, center_world
            )
            if pose is None:
                pose = (rot_world_obj, center_world)
            pred_rot, pred_center = pose
            model_lidar = self._world_points_to_lidar(
                source_local @ pred_rot.T + pred_center[None, :], viewpoint
            )
            selected_lidar = points_lidar[selected]
            box_points_lidar = (
                selected_lidar if selected_lidar.shape[0] >= min_points else model_lidar
            )
            predicted_box = self._make_dynamic_box_from_lidar_points(
                box_points_lidar,
                point_indices[selected],
                obj_id,
                predicted=True,
                pose_world=(pred_rot.detach(), pred_center.detach()),
            )
            if predicted_box is None:
                continue

            obj_state["active"] = True
            obj_state["last_frame"] = int(frame_idx)
            obj_state["last_pose"] = (pred_rot.detach(), pred_center.detach())
            obj_state["last_center_world"] = pred_center.detach()
            predicted_boxes.append(predicted_box)
            self._project_lidar_points_to_dynamic_mask(viewpoint, box_points_lidar)

        if predicted_boxes and training_cfg.get("dynamic_object_debug", False):
            Log(
                f"Predicted {len(predicted_boxes)} dynamic objects at frame {frame_idx}",
                tag="Backend",
            )
        return predicted_boxes

    @staticmethod
    def _dynamic_box_corners(box_min, box_max):
        x0, y0, z0 = box_min
        x1, y1, z1 = box_max
        return np.asarray(
            [
                [x0, y0, z0],
                [x1, y0, z0],
                [x1, y1, z0],
                [x0, y1, z0],
                [x0, y0, z1],
                [x1, y0, z1],
                [x1, y1, z1],
                [x0, y1, z1],
            ],
            dtype=np.float32,
        )

    @staticmethod
    def _dynamic_box_stats(box_a, box_b):
        min_a = np.asarray(box_a["box_min"], dtype=np.float32)
        max_a = np.asarray(box_a["box_max"], dtype=np.float32)
        min_b = np.asarray(box_b["box_min"], dtype=np.float32)
        max_b = np.asarray(box_b["box_max"], dtype=np.float32)

        inter_min = np.maximum(min_a, min_b)
        inter_max = np.minimum(max_a, max_b)
        inter_size = np.maximum(inter_max - inter_min, 0.0)
        inter_vol = float(np.prod(inter_size))
        size_a = np.maximum(max_a - min_a, 1e-6)
        size_b = np.maximum(max_b - min_b, 1e-6)
        vol_a = float(np.prod(size_a))
        vol_b = float(np.prod(size_b))
        union = max(vol_a + vol_b - inter_vol, 1e-6)
        iou = inter_vol / union
        containment = inter_vol / max(min(vol_a, vol_b), 1e-6)

        gap = np.maximum(np.maximum(min_a - max_b, min_b - max_a), 0.0)
        center_a = 0.5 * (min_a + max_a)
        center_b = 0.5 * (min_b + max_b)
        center_distance = float(np.linalg.norm(center_a - center_b))
        bev_center_distance = float(np.linalg.norm(center_a[:2] - center_b[:2]))
        bev_gap = float(np.linalg.norm(gap[:2]))
        z_gap = float(gap[2])
        return iou, containment, center_distance, bev_center_distance, bev_gap, z_gap

    def _dynamic_boxes_match(self, box, reference_box):
        training_cfg = self.config.get("Training", {})
        dataset_cfg = self.config.get("Dataset", {})
        max_distance = float(
            training_cfg.get(
                "dynamic_object_match_max_distance",
                dataset_cfg.get("dynamic_track_max_3d_distance", 3.5),
            )
        )
        min_iou = float(training_cfg.get("dynamic_object_match_min_iou", 0.01))
        min_containment = float(
            training_cfg.get("dynamic_object_match_min_containment", 0.45)
        )
        max_gap = float(
            training_cfg.get(
                "dynamic_object_match_max_gap",
                dataset_cfg.get("dynamic_object_merge_distance", 1.8),
            )
        )
        max_z_gap = float(
            training_cfg.get(
                "dynamic_object_match_max_z_gap",
                dataset_cfg.get("dynamic_object_merge_z_gap", 1.0),
            )
        )
        (
            iou,
            containment,
            center_distance,
            bev_center_distance,
            bev_gap,
            z_gap,
        ) = self._dynamic_box_stats(box, reference_box)
        matched = (
            iou >= min_iou
            or containment >= min_containment
            or bev_center_distance <= max_distance
            or (bev_gap <= max_gap and z_gap <= max_z_gap)
        )
        score = bev_center_distance - 2.0 * max_distance * max(iou, containment)
        return matched, score

    def _dynamic_boxes_same_current_object(self, box, reference_box, viewpoint=None):
        from main.dynamic.dynamic_object_association import mapped_object_ids
        left_ids, right_ids = mapped_object_ids(self, box), mapped_object_ids(self, reference_box)
        if left_ids and right_ids and len(left_ids | right_ids) > 1:
            return False
        training_cfg = self.config.get("Training", {})
        dataset_cfg = self.config.get("Dataset", {})
        max_distance = float(
            training_cfg.get(
                "dynamic_object_group_max_distance",
                training_cfg.get("dynamic_object_match_max_distance", 6.0),
            )
        )
        max_gap = float(
            training_cfg.get(
                "dynamic_object_group_max_gap",
                dataset_cfg.get("dynamic_object_merge_distance", 4.0),
            )
        )
        max_z_gap = float(
            training_cfg.get(
                "dynamic_object_group_max_z_gap",
                dataset_cfg.get("dynamic_object_merge_z_gap", 1.5),
            )
        )
        min_iou = float(training_cfg.get("dynamic_object_group_min_iou", 0.0))
        min_containment = float(
            training_cfg.get(
                "dynamic_object_group_min_containment",
                training_cfg.get("dynamic_object_match_min_containment", 0.3),
            )
        )
        (
            iou,
            containment,
            center_distance,
            bev_center_distance,
            bev_gap,
            z_gap,
        ) = self._dynamic_box_stats(box, reference_box)
        matched = (
            iou > min_iou
            or containment >= min_containment
            or bev_center_distance <= max_distance
            or (bev_gap <= max_gap and z_gap <= max_z_gap)
        )
        if matched and training_cfg.get('dynamic_object_strict_association', False):
            from main.dynamic.dynamic_object_association import current_surfaces_touch
            return current_surfaces_touch(viewpoint, box, reference_box, training_cfg)
        return matched

    def _dynamic_box_world_pose_for_matching(self, viewpoint, box):
        pose = self._dynamic_box_pose_world(viewpoint, box, require_id=False)
        if pose is None:
            return None
        _, rot_world_obj, center_world = pose
        return rot_world_obj, center_world

    def _match_dynamic_object(self, viewpoint, box, excluded_obj_ids=()):
        if self.config.get('Training', {}).get('dynamic_object_strict_association', False):
            from main.dynamic.dynamic_object_association import match_unmapped_object
            return match_unmapped_object(self, viewpoint, box, excluded_obj_ids)
        if not self.dynamic_objects:
            return None
        pose = self._dynamic_box_world_pose_for_matching(viewpoint, box)
        if pose is None:
            return None
        _, center_world = pose

        max_distance = float(
            self.config.get("Training", {}).get(
                "dynamic_object_match_max_world_distance",
                self.config.get("Training", {}).get(
                    "dynamic_object_match_max_distance", 8.0
                ),
            )
        )

        best_obj_id = None
        best_score = None
        for obj_id, obj_state in self.dynamic_objects.items():
            last_center_world = obj_state.get("last_center_world", None)
            if last_center_world is None:
                continue
            last_center_world = last_center_world.to(
                device=center_world.device, dtype=center_world.dtype
            )
            distance = float(torch.linalg.norm(center_world - last_center_world).item())
            if distance > max_distance:
                continue
            if best_score is None or distance < best_score:
                best_score = distance
                best_obj_id = int(obj_id)
        return best_obj_id

    def _match_current_resolved_object(self, box, resolved_boxes):
        best_obj_id = None
        best_score = None
        for resolved_box in resolved_boxes:
            matched, score = self._dynamic_boxes_match(box, resolved_box)
            if not matched:
                continue
            obj_id = int(resolved_box.get("id", -1))
            if obj_id < 0:
                continue
            if best_score is None or score < best_score:
                best_score = score
                best_obj_id = obj_id
        return best_obj_id

    @staticmethod
    def _dynamic_box_source_track_ids(box):
        if "source_track_ids" in box:
            return {
                int(track_id)
                for track_id in box.get("source_track_ids", [])
                if int(track_id) >= 0
            }
        source_track_id = int(box.get("track_id", box.get("id", -1)))
        if source_track_id < 0:
            return set()
        return {source_track_id}

    def _copy_dynamic_box(self, box, obj_id):
        box_min = np.asarray(box["box_min"], dtype=np.float32).copy()
        box_max = np.asarray(box["box_max"], dtype=np.float32).copy()
        center = 0.5 * (box_min + box_max)
        point_indices = np.asarray(
            box.get("point_indices", []), dtype=np.int64
        ).reshape(-1)
        source_track_ids = self._dynamic_box_source_track_ids(box)
        source_track_id = min(source_track_ids) if source_track_ids else -1
        result = {
            "id": int(obj_id),
            "track_id": source_track_id,
            "source_track_ids": sorted(source_track_ids),
            "_backend_resolved": True,
            "center": center.astype(np.float32),
            "box_min": box_min,
            "box_max": box_max,
            "corners": self._dynamic_box_corners(box_min, box_max),
            "point_indices": point_indices.copy(),
            "point_count": int(box.get("point_count", point_indices.size)),
        }
        from main.dynamic.sam2_geometry import copy_instance_mask_fields
        result.update(copy_instance_mask_fields(box))
        for name in ('predicted', '_observation_recovery_render_only', '_dynamic_pose_quality'):
            if name in box:
                result[name] = copy.deepcopy(box[name])
        for name in ('motionbev_point_indices', 'sam2_added_point_indices'):
            if name in box:
                result[name] = np.asarray(box[name], dtype=np.int64).reshape(-1).copy()
        if 'sam2_source_track_ids' in box:
            result['sam2_source_track_ids'] = tuple(map(int, box['sam2_source_track_ids']))
        for name in ('sam2_ground_plane', 'sam2_geometry_min'):
            dtype = np.float64 if name == 'sam2_ground_plane' else np.float32
            value = np.asarray(box.get(name, []), dtype=dtype).reshape(-1)
            if value.shape == (3,) and np.isfinite(value).all():
                result[name] = value.copy()
        return result

    def _merge_dynamic_box_pair(self, box_a, box_b, obj_id=None):
        if obj_id is None:
            obj_id = int(box_a.get("id", -1))
        box_min = np.minimum(box_a["box_min"], box_b["box_min"]).astype(np.float32)
        box_max = np.maximum(box_a["box_max"], box_b["box_max"]).astype(np.float32)
        center = (0.5 * (box_min + box_max)).astype(np.float32)
        point_indices = np.unique(
            np.concatenate(
                [
                    np.asarray(box_a.get("point_indices", []), dtype=np.int64),
                    np.asarray(box_b.get("point_indices", []), dtype=np.int64),
                ]
            )
        )
        source_track_ids = sorted(
            self._dynamic_box_source_track_ids(box_a)
            | self._dynamic_box_source_track_ids(box_b)
        )
        track_id = min(source_track_ids) if source_track_ids else -1
        result = {
            "id": int(obj_id),
            "track_id": int(track_id),
            "source_track_ids": source_track_ids,
            "_backend_resolved": True,
            "center": center,
            "box_min": box_min,
            "box_max": box_max,
            "corners": self._dynamic_box_corners(box_min, box_max),
            "point_indices": point_indices,
            "point_count": int(point_indices.size),
        }
        from main.dynamic.sam2_geometry import merge_instance_mask_fields
        result.update(merge_instance_mask_fields(box_a, box_b))
        for name in ('motionbev_point_indices', 'sam2_added_point_indices'):
            if name in box_a or name in box_b:
                result[name] = np.unique(np.concatenate([
                    np.asarray(box.get(name, box.get('point_indices', [])
                        if name == 'motionbev_point_indices' else []), dtype=np.int64).reshape(-1)
                    for box in (box_a, box_b)]))
        if 'sam2_source_track_ids' in box_a or 'sam2_source_track_ids' in box_b:
            result['sam2_source_track_ids'] = tuple(sorted(set(box_a.get('sam2_source_track_ids', ()))
                                                              | set(box_b.get('sam2_source_track_ids', ()))))
        for name in ('sam2_ground_plane', 'sam2_geometry_min'):
            dtype = np.float64 if name == 'sam2_ground_plane' else np.float32
            values = [np.asarray(box.get(name, []), dtype=dtype).reshape(-1) for box in (box_a, box_b)]
            values = [value for value in values if value.shape == (3,) and np.isfinite(value).all()]
            if values:
                if name == 'sam2_geometry_min':
                    result[name] = np.minimum.reduce(values).copy()
                elif len(values) == 1 or np.allclose(values[0], values[1], rtol=0., atol=1e-3):
                    result[name] = np.mean(values, axis=0).astype(dtype)
        return result

    def _group_current_dynamic_boxes(self, boxes, viewpoint=None):
        from main.dynamic.dynamic_object_association import split_conflicting_groups
        boxes = split_conflicting_groups(self, viewpoint, boxes)
        if len(boxes) <= 1:
            return [self._copy_dynamic_box(box, int(box.get("id", -1))) for box in boxes]

        grouped = [self._copy_dynamic_box(box, -1) for box in boxes]
        changed = True
        while changed:
            changed = False
            next_boxes = []
            used = np.zeros((len(grouped),), dtype=bool)
            for i, box in enumerate(grouped):
                if used[i]:
                    continue
                current = box
                used[i] = True
                for j in range(i + 1, len(grouped)):
                    if used[j]:
                        continue
                    if self._dynamic_boxes_same_current_object(current, grouped[j], viewpoint=viewpoint):
                        current = self._merge_dynamic_box_pair(current, grouped[j], -1)
                        used[j] = True
                        changed = True
                next_boxes.append(current)
            grouped = next_boxes
        return grouped

    def _dynamic_box_group_summary(self, boxes):
        if len(boxes) <= 1:
            return None
        min_bev_center = None
        min_bev_gap = None
        max_iou = 0.0
        max_containment = 0.0
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                (
                    iou,
                    containment,
                    center_distance,
                    bev_center_distance,
                    bev_gap,
                    z_gap,
                ) = self._dynamic_box_stats(boxes[i], boxes[j])
                min_bev_center = (
                    bev_center_distance
                    if min_bev_center is None
                    else min(min_bev_center, bev_center_distance)
                )
                min_bev_gap = bev_gap if min_bev_gap is None else min(min_bev_gap, bev_gap)
                max_iou = max(max_iou, iou)
                max_containment = max(max_containment, containment)
        return min_bev_center, min_bev_gap, max_iou, max_containment

    def _dynamic_box_projection_stats(self, viewpoint, box):
        lidar_extrinsic = getattr(viewpoint, "lidar_extrinsic", None)
        if lidar_extrinsic is None:
            return 0, False, float("inf")

        lidar = getattr(viewpoint, "lidar", None)
        point_indices = box.get("point_indices", None)
        if (
            lidar is not None
            and point_indices is not None
            and len(point_indices) > 0
        ):
            points_lidar = np.asarray(lidar[point_indices, :3], dtype=np.float32)
        else:
            points_lidar = self._dynamic_box_corners(
                np.asarray(box["box_min"], dtype=np.float32),
                np.asarray(box["box_max"], dtype=np.float32),
            )
        if points_lidar.shape[0] == 0:
            return 0, False, float("inf")

        lidar_extrinsic_np = np.asarray(lidar_extrinsic, dtype=np.float32)
        points_h = np.concatenate(
            [points_lidar, np.ones((points_lidar.shape[0], 1), dtype=np.float32)],
            axis=1,
        )
        points_cam = (lidar_extrinsic_np @ points_h.T).T[:, :3]
        z = points_cam[:, 2]
        front_mask = z > 0.1
        range_m = float(np.linalg.norm(points_cam.mean(axis=0)))
        if not np.any(front_mask):
            return 0, False, range_m

        z_safe = np.maximum(z, 1e-6)
        u = viewpoint.fx * points_cam[:, 0] / z_safe + viewpoint.cx
        v = viewpoint.fy * points_cam[:, 1] / z_safe + viewpoint.cy
        visible_mask = (
            front_mask
            & (u >= 0)
            & (u < viewpoint.image_width)
            & (v >= 0)
            & (v < viewpoint.image_height)
        )
        visible_count = int(np.count_nonzero(visible_mask))
        return visible_count, True, range_m

    def _filter_dynamic_object_boxes(self, viewpoint, boxes):
        training_cfg = self.config.get("Training", {})
        region = str(training_cfg.get("dynamic_object_filter_region", "all")).lower()
        min_points = int(training_cfg.get("dynamic_object_filter_min_points", 0))
        min_visible_points = int(
            training_cfg.get("dynamic_object_filter_min_visible_points", 1)
        )
        max_range = training_cfg.get("dynamic_object_filter_max_range", None)
        max_candidates = int(training_cfg.get("dynamic_object_filter_max_candidates", 0))
        debug = bool(training_cfg.get("dynamic_object_debug", True))

        if region not in ("all", "front", "visible"):
            region = "all"
        if region == "all" and min_points <= 0 and max_range is None and max_candidates <= 0:
            return boxes

        kept = []
        removed = []
        for box in boxes:
            visible_count, in_front, range_m = self._dynamic_box_projection_stats(
                viewpoint, box
            )
            point_count = int(box.get("point_count", 0))
            remove_reason = None
            if min_points > 0 and point_count < min_points:
                remove_reason = f"points {point_count} < {min_points}"
            elif max_range is not None and range_m > float(max_range):
                remove_reason = f"range {range_m:.1f} > {float(max_range):.1f}"
            elif region == "front" and not in_front:
                remove_reason = "not in camera front"
            elif region == "visible" and visible_count < min_visible_points:
                remove_reason = (
                    f"visible_points {visible_count} < {min_visible_points}"
                )

            if remove_reason is None:
                box = self._copy_dynamic_box(box, int(box.get("id", -1)))
                box["_visible_count"] = visible_count
                box["_range_m"] = range_m
                kept.append(box)
            else:
                removed.append((box, remove_reason, visible_count, range_m))

        if max_candidates > 0 and len(kept) > max_candidates:
            kept = sorted(
                kept,
                key=lambda box: (
                    -int(box.get("_visible_count", 0)),
                    float(box.get("_range_m", float("inf"))),
                    -int(box.get("point_count", 0)),
                ),
            )
            removed.extend(
                [
                    (
                        box,
                        f"exceeds max_candidates {max_candidates}",
                        int(box.get("_visible_count", 0)),
                        float(box.get("_range_m", float("inf"))),
                    )
                    for box in kept[max_candidates:]
                ]
            )
            kept = kept[:max_candidates]

        if debug and (removed or len(kept) != len(boxes)):
            frame_idx = getattr(viewpoint, "uid", "?")
            for box, reason, visible_count, range_m in removed:
                center = np.asarray(box.get("center", [0.0, 0.0, 0.0]), dtype=np.float32)
                Log(
                    "Filtered dynamic object candidate "
                    f"at frame {frame_idx}: reason={reason}, "
                    f"center_lidar=({center[0]:.1f},{center[1]:.1f},{center[2]:.1f}), "
                    f"range={range_m:.1f}m, points={int(box.get('point_count', 0))}, "
                    f"visible_points={visible_count}",
                    tag="Backend",
                )
        return kept

    def _merge_dynamic_boxes_for_same_object(self, boxes):
        merged = {}
        for box in boxes:
            obj_id = int(box.get("id", -1))
            if obj_id < 0:
                continue
            if obj_id not in merged:
                merged[obj_id] = self._copy_dynamic_box(box, obj_id)
                continue

            merged[obj_id] = self._merge_dynamic_box_pair(merged[obj_id], box, obj_id)
        return list(merged.values())

    def _update_dynamic_object_state(self, obj_id, box, frame_idx, viewpoint):
        if obj_id not in self.dynamic_objects:
            cfg = self.config['Training']
            if cfg.get('dynamic_sparse_birth_registration', False):
                from main.dynamic.dynamic_object_association import original_points
                minimum = max(3, int(cfg.get('dynamic_nonkeyframe_min_initial_points', 12)))
                if len(original_points(viewpoint, box)) < minimum and not box.get('sam2_mask_valid', False):
                    return False
            self.dynamic_objects[obj_id] = {
                "id": int(obj_id),
                "first_frame": int(frame_idx),
                "last_frame": int(frame_idx),
                "hits": 0,
                "active": True,
                "last_box": None,
                "last_center_world": None,
                "last_pose": None,
                "last_detected_pose": None,
                "last_detected_frame": int(frame_idx),
                "velocity_world": None,
                "bootstrap_rebuilt": False,
                "bootstrap_preserved": False,
                "source_track_ids": set(),
            }
            Log(
                f"Registered stable dynamic object obj_id={obj_id} "
                f"at frame {frame_idx}",
                tag="Backend",
            )

        obj_state = self.dynamic_objects[obj_id]
        pose = self._dynamic_box_world_pose_for_matching(viewpoint, box)
        if pose is None:
            if int(obj_state.get("hits", 0)) == 0:
                self.dynamic_objects.pop(obj_id, None)
            return False
        quality = box.get('_dynamic_pose_quality', {})
        if quality.get('status') == 'predicted':
            box['pose_world'] = tuple(value.detach().clone() for value in pose)
            return True
        obj_state["hits"] += 1
        obj_state["last_frame"] = int(frame_idx)
        obj_state["active"] = True
        current_hits = int(obj_state["hits"])
        previous_center_world = obj_state.get("last_center_world", None)
        previous_frame = obj_state.get("last_detected_frame", obj_state.get("last_frame", frame_idx))
        obj_state["last_box"] = {
            "box_min": np.asarray(box["box_min"], dtype=np.float32).copy(),
            "box_max": np.asarray(box["box_max"], dtype=np.float32).copy(),
            "center": np.asarray(box["center"], dtype=np.float32).copy(),
            "point_count": int(box.get("point_count", 0)),
        }
        if pose is not None:
            rot_world_obj, center_world = pose
            rot_alpha = float(
                self.config["Training"].get("dynamic_object_pose_smooth_alpha", 0.7)
            )
            center_alpha = float(
                self.config["Training"].get(
                    "dynamic_object_center_smooth_alpha", 0.0
                )
            )
            rot_alpha = max(0.0, min(rot_alpha, 0.98))
            center_alpha = max(0.0, min(center_alpha, 0.98))
            smooth_start_hits = int(
                self.config["Training"].get("dynamic_object_pose_smooth_start_hits", 3)
            )
            if current_hits < smooth_start_hits:
                rot_alpha = 0.0
                center_alpha = 0.0
            if (self.config['Training'].get('dynamic_visual_upright_rotation', False)
                    and self.config['Training'].get('dynamic_object_visual_motion_prior', False)):
                from main.dynamic.dynamic_visual_rigid_motion import current_motion_is_validated
                if current_motion_is_validated(
                        viewpoint, obj_id, (rot_world_obj, center_world), self.config['Training']):
                    # The prior already follows the preceding real observation.
                    # last_pose here is the previous keyframe, potentially ten
                    # frames old; blending it rewinds a correctly tracked turn.
                    rot_alpha = 0.0
                    center_alpha = 0.0
            previous_pose = obj_state.get("last_pose", None)
            if previous_pose is not None:
                prev_rot, prev_center = previous_pose
                prev_rot = prev_rot.to(device=rot_world_obj.device, dtype=rot_world_obj.dtype)
                prev_center = prev_center.to(
                    device=center_world.device, dtype=center_world.dtype
                )
                center_world = (
                    center_alpha * prev_center + (1.0 - center_alpha) * center_world
                )
                rot_blend = rot_alpha * prev_rot + (1.0 - rot_alpha) * rot_world_obj
                try:
                    u, _, vh = torch.linalg.svd(rot_blend)
                    rot_world_obj = u @ vh
                except Exception:
                    rot_world_obj = prev_rot
            obj_state["last_center_world"] = center_world.detach()
            obj_state["last_pose"] = (
                rot_world_obj.detach(),
                center_world.detach(),
            )
            obj_state["last_detected_pose"] = (
                rot_world_obj.detach(),
                center_world.detach(),
            )
            if previous_center_world is not None:
                previous_center_world = previous_center_world.to(
                    device=center_world.device, dtype=center_world.dtype
                )
                frame_delta = max(int(frame_idx) - int(previous_frame), 1)
                measured_velocity = (center_world - previous_center_world) / float(frame_delta)
                prev_velocity = obj_state.get("velocity_world", None)
                if prev_velocity is not None:
                    prev_velocity = prev_velocity.to(
                        device=center_world.device, dtype=center_world.dtype
                    )
                    vel_alpha = float(
                        self.config["Training"].get(
                            "dynamic_object_velocity_smooth_alpha", 0.5
                        )
                    )
                    vel_alpha = max(0.0, min(vel_alpha, 0.98))
                    measured_velocity = (
                        vel_alpha * prev_velocity + (1.0 - vel_alpha) * measured_velocity
                    )
                obj_state["velocity_world"] = measured_velocity.detach()
            obj_state["last_detected_frame"] = int(frame_idx)
            if (
                current_hits == 2
                and self.config["Training"].get(
                    "dynamic_object_rebootstrap_on_second_hit", True
                )
                and not obj_state.get("bootstrap_rebuilt", False)
                and not obj_state.get("bootstrap_preserved", False)
            ):
                preserve = self.config["Training"].get(
                    "dynamic_object_preserve_bootstrap", False
                ) and not self.config["Training"].get(
                    "replace_dynamic_gaussians_per_keyframe", True
                )
                if preserve:
                    # The first view may contain surfaces missing from the
                    # second. Keep its canonical rows and optimizer history;
                    # normal insertion adds/deduplicates the new observation.
                    # This does not change the measured poses or hit counter.
                    obj_state["bootstrap_preserved"] = True
                    Log(
                        "Preserved dynamic object bootstrap "
                        f"obj_id={obj_id}: accumulating second-hit surfaces",
                        tag="Backend",
                    )
                else:
                    num_removed = 0
                    if self.gaussians is not None and hasattr(
                        self.gaussians, "prune_dynamic_objects"
                    ):
                        num_removed = self.gaussians.prune_dynamic_objects([int(obj_id)])
                        # Physical observations survive a render-model rebuild;
                        # the represented seed ledger must follow that rebuild.
                        obj_state.pop('_measured_insertions', None)
                    obj_state["bootstrap_rebuilt"] = True
                    if num_removed > 0:
                        Log(
                            "Rebuilt dynamic object bootstrap "
                            f"obj_id={obj_id}: removed {num_removed} first-hit Gaussians",
                            tag="Backend",
                        )
        for source_track_id in self._dynamic_box_source_track_ids(box):
            obj_state["source_track_ids"].add(int(source_track_id))
        from main.dynamic.dynamic_measured_surface import record_box
        record_box(self, viewpoint, box, pose=obj_state.get('last_pose'))
        return True

    def _associate_dynamic_keyframe_boxes(self, viewpoint):
        boxes = getattr(viewpoint, "dynamic_boxes3d", None)
        frame_idx = int(getattr(viewpoint, "uid", -1))
        if not boxes:
            if not self.config["Training"].get(
                "dynamic_object_lifecycle_persistent", True
            ):
                self.dynamic_objects = {}
                self.dynamic_track_to_obj = {}
            for obj_state in self.dynamic_objects.values():
                obj_state["active"] = False
            predicted_boxes = self._predict_missing_dynamic_objects(viewpoint, set())
            viewpoint.dynamic_boxes3d = predicted_boxes
            return predicted_boxes
        if all(bool(box.get("_backend_resolved", False)) for box in boxes) and all(
            int(box.get("id", -1)) in self.dynamic_objects for box in boxes
        ):
            return boxes

        raw_box_count = len(boxes)
        boxes = self._filter_dynamic_object_boxes(viewpoint, boxes)
        if not boxes:
            for obj_state in self.dynamic_objects.values():
                obj_state["active"] = False
            predicted_boxes = self._predict_missing_dynamic_objects(viewpoint, set())
            viewpoint.dynamic_boxes3d = predicted_boxes
            return predicted_boxes
        boxes = self._group_current_dynamic_boxes(boxes, viewpoint=viewpoint)
        if len(boxes) < raw_box_count:
            Log(
                f"Grouped {raw_box_count} stable dynamic boxes into "
                f"{len(boxes)} object candidates at frame {frame_idx}",
                tag="Backend",
            )
        elif raw_box_count > 1 and self.config["Training"].get(
            "dynamic_object_debug", True
        ):
            summary = self._dynamic_box_group_summary(boxes)
            if summary is not None:
                min_bev_center, min_bev_gap, max_iou, max_containment = summary
                Log(
                    "Dynamic object grouping kept "
                    f"{raw_box_count} candidates at frame {frame_idx}: "
                    f"min_bev_center={min_bev_center:.2f}m, "
                    f"min_bev_gap={min_bev_gap:.2f}m, "
                    f"max_iou={max_iou:.3f}, "
                    f"max_containment={max_containment:.3f}",
                    tag="Backend",
                )
        resolved_boxes = []
        active_obj_ids = set()
        from main.dynamic.dynamic_object_association import reserve_current_objects, excluded_current_objects, bind_sources
        reservations = reserve_current_objects(self, boxes)
        for box in boxes:
            excluded = excluded_current_objects(self, box, reservations, resolved_boxes)
            source_track_ids = self._dynamic_box_source_track_ids(box)
            mapped_obj_ids = [
                int(self.dynamic_track_to_obj[track_id])
                for track_id in source_track_ids
                if track_id in self.dynamic_track_to_obj
                and int(self.dynamic_track_to_obj[track_id]) in self.dynamic_objects
                and int(self.dynamic_track_to_obj[track_id]) not in excluded
            ]
            obj_id = None
            if mapped_obj_ids:
                obj_id = min(
                    mapped_obj_ids,
                    key=lambda candidate_id: self.dynamic_objects[candidate_id].get(
                        "first_frame", 10**9
                    ),
                )
                # Grouping splits conflicts before association. Keep every old
                # canonical model and historical Camera identity intact.
            if obj_id is None or obj_id not in self.dynamic_objects:
                obj_id = self._match_dynamic_object(viewpoint, box, excluded_obj_ids=excluded)
            if obj_id is None and not self.config['Training'].get('dynamic_object_strict_association', False):
                obj_id = self._match_current_resolved_object(box, resolved_boxes)
            if obj_id is None:
                obj_id = self.next_dynamic_obj_id
                self.next_dynamic_obj_id += 1
            resolved_box = self._copy_dynamic_box(box, obj_id)
            resolved_boxes.append(resolved_box)
            active_obj_ids.add(int(obj_id))

        candidates = self._merge_dynamic_boxes_for_same_object(resolved_boxes)
        resolved_boxes, rejected_boxes = [], []
        for resolved_box in candidates:
            obj_id = int(resolved_box["id"])
            if self._update_dynamic_object_state(obj_id, resolved_box, frame_idx, viewpoint):
                resolved_boxes.append(resolved_box)
                if not resolved_box.get('predicted', False):
                    bind_sources(self, obj_id, self._dynamic_box_source_track_ids(resolved_box))
            else:
                rejected_boxes.append(self._copy_dynamic_box(resolved_box, -1))
        active_obj_ids = {int(box["id"]) for box in resolved_boxes}
        for obj_id, obj_state in self.dynamic_objects.items():
            obj_state["active"] = int(obj_id) in active_obj_ids
        # Rejected membership cannot consume the raw returns needed by bounded
        # measured recovery, nor masquerade as an active modeled observation.
        viewpoint.dynamic_boxes3d = resolved_boxes
        predicted_boxes = self._predict_missing_dynamic_objects(
            viewpoint, active_obj_ids
        )
        if predicted_boxes:
            resolved_boxes.extend(predicted_boxes)
            active_obj_ids.update(int(box["id"]) for box in predicted_boxes)
            for obj_id, obj_state in self.dynamic_objects.items():
                obj_state["active"] = int(obj_id) in active_obj_ids
        if rejected_boxes:
            viewpoint.dynamic_init_boxes3d = list(getattr(viewpoint, 'dynamic_init_boxes3d', ()) or ()) + rejected_boxes
        viewpoint.dynamic_boxes3d = resolved_boxes
        return resolved_boxes

    def _assign_dynamic_gaussian_objects(
        self,
        viewpoint,
        start_idx,
        end_idx,
        mark_dynamic=False,
        prefer_model_distance=False,
    ):
        boxes = [box for box in (getattr(viewpoint, "dynamic_boxes3d", None) or [])
                 if not box.get('_observation_recovery_render_only', False)]
        lidar_extrinsic = getattr(viewpoint, "lidar_extrinsic", None)
        if not boxes or lidar_extrinsic is None or end_idx <= start_idx:
            return 0

        xyz_world = self.gaussians._xyz.detach()[start_idx:end_idx]
        xyz_cam = self._world_to_camera_points(xyz_world, viewpoint)
        lidar_extrinsic = torch.as_tensor(
            lidar_extrinsic, dtype=torch.float32, device=self.device
        )
        cam_to_lidar = torch.linalg.inv(lidar_extrinsic)
        xyz_cam_h = torch.cat(
            [xyz_cam, torch.ones((xyz_cam.shape[0], 1), device=self.device)], dim=1
        )
        xyz_lidar = (cam_to_lidar @ xyz_cam_h.T).T[:, :3]

        obj_ids = torch.full(
            (xyz_lidar.shape[0],), -1, dtype=torch.int, device=self.device
        )
        conversion_support = None
        if mark_dynamic and self.config["Training"].get("use_dynamic_reconstruction_mask", False):
            from main.dynamic.dynamic_masks import reconstruction_dynamic_prune_mask
            conversion_support = torch.as_tensor(
                reconstruction_dynamic_prune_mask(viewpoint, xyz_lidar, self.config),
                dtype=torch.bool, device=self.device)
        poses = self._dynamic_object_poses_world(viewpoint)
        use_model_assignment = bool(
            prefer_model_distance
            or self.config["Training"].get("dynamic_object_use_model_assignment", False)
        )
        model_distance = float(
            self.config["Training"].get("dynamic_object_model_assignment_distance", 0.6)
        )
        model_distance2 = model_distance * model_distance
        for box in boxes:
            obj_id = int(box.get("id", -1))
            if obj_id < 0:
                continue
            inside = None
            if use_model_assignment and int(obj_id) in poses:
                source_local = self._dynamic_object_local_points(obj_id)
                if source_local is not None and source_local.shape[0] > 0:
                    rot_world_obj, center_world = poses[int(obj_id)]
                    rot_world_obj = rot_world_obj.to(
                        device=self.device, dtype=torch.float32
                    )
                    center_world = center_world.to(
                        device=self.device, dtype=torch.float32
                    )
                    candidate_local = (xyz_world - center_world[None, :]) @ rot_world_obj
                    local_min = source_local.min(dim=0).values - model_distance
                    local_max = source_local.max(dim=0).values + model_distance
                    coarse = torch.all(
                        (candidate_local >= local_min[None, :])
                        & (candidate_local <= local_max[None, :]),
                        dim=1,
                    )
                    if self.config["Training"].get("dynamic_filter_ground_points", True):
                        ground_margin = float(
                            self.config["Training"].get(
                                "dynamic_lidar_ground_filter_margin", 0.25
                            )
                        )
                        if ground_margin > 0.0:
                            source_floor = torch.min(source_local[:, 2]) + ground_margin
                            coarse = torch.logical_and(
                                coarse, candidate_local[:, 2] > source_floor
                            )
                    inside = torch.zeros(
                        (xyz_world.shape[0],), dtype=torch.bool, device=self.device
                    )
                    candidate_indices = torch.nonzero(coarse, as_tuple=False).view(-1)
                    if candidate_indices.numel() > 0:
                        chunk_size = 2048
                        for chunk_start in range(0, candidate_indices.numel(), chunk_size):
                            chunk_indices = candidate_indices[
                                chunk_start : chunk_start + chunk_size
                            ]
                            distances2 = (
                                torch.cdist(candidate_local[chunk_indices], source_local)
                                ** 2
                            )
                            inside[chunk_indices] = (
                                torch.min(distances2, dim=1).values <= model_distance2
                            )
            if inside is None:
                box_min = torch.as_tensor(
                    box["box_min"], dtype=torch.float32, device=self.device
                )
                box_max = torch.as_tensor(
                    box["box_max"], dtype=torch.float32, device=self.device
                )
                inside = torch.all(
                    (xyz_lidar >= box_min[None, :]) & (xyz_lidar <= box_max[None, :]),
                    dim=1,
                )
                if self.config["Training"].get("dynamic_filter_ground_points", True):
                    ground_margin = float(
                        self.config["Training"].get(
                            "dynamic_lidar_ground_filter_margin", 0.25
                        )
                    )
                    if ground_margin > 0.0:
                        inside = torch.logical_and(
                            inside, xyz_lidar[:, 2] > box_min[2] + ground_margin
                        )
            if conversion_support is not None:
                # A loose model-distance association must not take back wall
                # and ground rows that tight reconstruction just preserved.
                inside &= conversion_support
            if not mark_dynamic and self.config['Training'].get('use_sam2_dynamic', False):
                from main.dynamic.sam2_geometry import unpack_instance_mask
                shape = (int(viewpoint.image_height), int(viewpoint.image_width))
                if unpack_instance_mask(box, shape=shape, uid=int(viewpoint.uid)) is not None:
                    # These are new dynamic rows initialized from the exact
                    # current raw returns already accepted by SAM geometry.
                    # Old canonical extents/floors must not orphan recovered
                    # legs/head outside the association box. Static conversion
                    # above retains its independent strict evidence gate.
                    raw = getattr(viewpoint, 'lidar', None)
                    rows = np.asarray(box.get('point_indices', []), dtype=np.int64).reshape(-1)
                    if raw is not None:
                        rows = rows[(rows >= 0) & (rows < len(raw))]
                        reference = np.asarray(raw[rows, :3], dtype=np.float32)
                        reference = reference[np.isfinite(reference).all(axis=1)]
                        if len(reference):
                            from scipy.spatial import cKDTree
                            candidate = xyz_lidar.detach().cpu().numpy()
                            finite = np.isfinite(candidate).all(axis=1)
                            matched = np.zeros(len(candidate), bool)
                            matched[finite] = cKDTree(reference).query(candidate[finite], k=1)[0] <= 1e-3
                            inside |= torch.as_tensor(matched, dtype=torch.bool, device=self.device)
            obj_ids[inside] = obj_id

        local_xyz = torch.zeros_like(xyz_world)
        for obj_id, (rot_world_obj, center_world) in poses.items():
            obj_mask = obj_ids == int(obj_id)
            if not torch.any(obj_mask):
                continue
            local_xyz[obj_mask] = (
                (xyz_world[obj_mask] - center_world[None, :]) @ rot_world_obj
            )

        self.gaussians.set_dynamic_object_data(
            start_idx,
            obj_ids.detach().cpu().numpy(),
            local_xyz.detach().cpu().numpy(),
            object_poses=poses,
        )
        assigned_mask = obj_ids >= 0
        assigned_count = int(assigned_mask.sum().item())
        if mark_dynamic and assigned_count > 0:
            dygs = getattr(self.gaussians, "dygs", None)
            if dygs is not None and dygs.numel() >= end_idx:
                dygs_slice = self.gaussians.dygs[start_idx:end_idx]
                dygs_slice[assigned_mask.detach().cpu()] = True
                self.gaussians.dygs[start_idx:end_idx] = dygs_slice
        return assigned_count

    def _prune_duplicate_dynamic_gaussians(self, start_idx, end_idx):
        threshold = float(
            self.config["Training"].get("dynamic_gaussian_duplicate_distance", 0.15)
        )
        if threshold <= 0.0 or end_idx <= start_idx:
            return 0
        dygs = getattr(self.gaussians, "dygs", None)
        obj_ids = getattr(self.gaussians, "dynamic_obj_ids", None)
        local_xyz = getattr(self.gaussians, "dynamic_obj_local_xyz", None)
        if dygs is None or obj_ids is None or local_xyz is None:
            return 0
        if dygs.numel() != self.gaussians._xyz.shape[0]:
            return 0

        dygs = dygs.cpu().bool()
        obj_ids = obj_ids.cpu().int()
        local_xyz = local_xyz.cpu().float()
        total = dygs.numel()
        start_idx = max(0, min(int(start_idx), total))
        end_idx = max(start_idx, min(int(end_idx), total))
        new_mask = torch.zeros((total,), dtype=torch.bool)
        new_mask[start_idx:end_idx] = True
        new_mask = torch.logical_and(new_mask, dygs)

        prune_mask = torch.logical_and(new_mask, obj_ids < 0)
        threshold2 = threshold * threshold
        for obj_id in torch.unique(obj_ids[new_mask]).tolist():
            obj_id = int(obj_id)
            if obj_id < 0:
                continue
            new_obj_mask = torch.logical_and(new_mask, obj_ids == obj_id)
            if not torch.any(new_obj_mask):
                continue

            new_indices = torch.nonzero(new_obj_mask, as_tuple=False).view(-1)
            from main.dynamic.dynamic_measured_surface import local_points
            # This is a persistent index of every accepted raw insertion, not
            # the bounded ICP sample or the learned/duplicated render rows.
            old_points = torch.as_tensor(local_points(self, obj_id, inserted=True), dtype=torch.float32)
            if old_points.numel() == 0:
                continue

            duplicate_chunks = []
            chunk_size = 2048
            for chunk_start in range(0, new_indices.numel(), chunk_size):
                chunk_indices = new_indices[chunk_start : chunk_start + chunk_size]
                new_points = local_xyz[chunk_indices]
                distances2 = torch.cdist(new_points, old_points) ** 2
                duplicate_chunks.append(torch.min(distances2, dim=1).values < threshold2)
            if duplicate_chunks:
                duplicate_mask = torch.cat(duplicate_chunks, dim=0)
                prune_mask[new_indices[duplicate_mask]] = True

        num_pruned = int(prune_mask.sum().item())
        if num_pruned > 0:
            self.gaussians.prune_points(prune_mask.to(device=self.gaussians._xyz.device))
            Log(
                f"Dynamic Gaussian accumulation skipped {num_pruned} duplicate/invalid points",
                tag="Backend",
            )
        return num_pruned

    def prune_dynamic_gaussians(self, viewpoint, use_init_boxes=False):
        if not self.config["Training"].get("use_dynamic_gaussian_pruning", False):
            return 0

        dynamic_boxes = getattr(viewpoint, "dynamic_boxes3d", None)
        if use_init_boxes or (
            not dynamic_boxes
            and self.config["Training"].get(
                "use_untracked_dynamic_boxes_for_pruning", True
            )
        ):
            dynamic_boxes = getattr(viewpoint, "dynamic_init_boxes3d", None)
        lidar_extrinsic = getattr(viewpoint, "lidar_extrinsic", None)
        if not dynamic_boxes or lidar_extrinsic is None:
            return 0

        gaussian_xyz = self.gaussians.get_xyz.detach()
        if gaussian_xyz.shape[0] == 0:
            return 0

        recent_kf = self.config["Training"].get(
            "dynamic_prune_recent_kf",
            self.config["Training"].get("lidar_prune_recent_kf", 3),
        )
        if recent_kf > 0 and len(self.current_window) > 0:
            recent_ids = sorted(self.current_window, reverse=True)[:recent_kf]
            min_recent_id = min(recent_ids)
            candidate_mask = self.gaussians.unique_kfIDs >= min_recent_id
        else:
            candidate_mask = self.gaussians.unique_kfIDs >= 0
        candidate_mask = candidate_mask.to(device=self.device)
        if self.config["Training"].get("use_dynamic_gaussians", False):
            dygs = getattr(self.gaussians, "dygs", None)
            if dygs is not None and dygs.numel() == candidate_mask.numel():
                candidate_mask = torch.logical_and(
                    candidate_mask, ~dygs.to(device=self.device)
                )

        gaussian_cam = self._world_to_camera_points(gaussian_xyz, viewpoint)
        radius = self.config["Training"].get(
            "dynamic_prune_radius", self.config["Dataset"].get("lidar_depth_max", 30.0)
        )
        if radius is not None:
            in_range = torch.linalg.norm(gaussian_cam, dim=1) < float(radius)
            candidate_mask = torch.logical_and(candidate_mask, in_range)
        candidate_mask = torch.logical_and(candidate_mask, gaussian_cam[:, 2] > 0.1)

        candidate_indices = torch.nonzero(candidate_mask, as_tuple=False).view(-1)
        if candidate_indices.numel() == 0:
            return 0

        lidar_extrinsic = torch.as_tensor(
            lidar_extrinsic, dtype=torch.float32, device=self.device
        )
        cam_to_lidar = torch.linalg.inv(lidar_extrinsic)
        candidate_cam = gaussian_cam[candidate_indices]
        candidate_cam_h = torch.cat(
            [
                candidate_cam,
                torch.ones((candidate_cam.shape[0], 1), device=self.device),
            ],
            dim=1,
        )
        candidate_lidar = (cam_to_lidar @ candidate_cam_h.T).T[:, :3]

        local_prune = torch.zeros(
            (candidate_lidar.shape[0],), dtype=torch.bool, device=self.device
        )
        for box in dynamic_boxes:
            if "box_min" not in box or "box_max" not in box:
                continue
            box_min = torch.as_tensor(
                box["box_min"], dtype=torch.float32, device=self.device
            )
            box_max = torch.as_tensor(
                box["box_max"], dtype=torch.float32, device=self.device
            )
            inside = torch.all(
                (candidate_lidar >= box_min[None, :])
                & (candidate_lidar <= box_max[None, :]),
                dim=1,
            )
            local_prune = torch.logical_or(local_prune, inside)

        if self.config["Training"].get("use_dynamic_reconstruction_mask", False):
            from main.dynamic.dynamic_masks import reconstruction_dynamic_prune_mask
            supported = reconstruction_dynamic_prune_mask(
                viewpoint, candidate_lidar, self.config)
            # With the new policy, missing raw evidence explicitly skips
            # pruning; a broad AABB must not undo the tighter static insertion.
            local_prune &= torch.as_tensor(supported, dtype=torch.bool, device=self.device)

        if not torch.any(local_prune):
            return 0

        prune_mask = torch.zeros(
            gaussian_xyz.shape[0], dtype=torch.bool, device=self.device
        )
        prune_mask[candidate_indices] = local_prune
        num_pruned = int(prune_mask.sum().item())
        self.gaussians.prune_points(prune_mask)
        Log(
            f"Dynamic box pruning removed {num_pruned} Gaussians "
            f"(frame {getattr(viewpoint, 'uid', '?')})",
            tag="Backend",
        )
        return num_pruned


def apply_dynamic_pose_packet(cameras, packet, device, pose_status=None):
    """Install a backend observation, distinguishing empty from unresolved.

    Pose-only messages predate the status schema: the presence of a UID in
    those messages means it was resolved, including an empty object map.
    """
    for uid, poses in packet.items():
        uid = int(uid)
        status = (pose_status.get(uid, pose_status.get(str(uid)))
                  if pose_status is not None else None)
        if status is not None and int(status.get("uid", uid)) != uid:
            raise ValueError("Dynamic pose status UID does not match its packet UID")
        camera = cameras.get(uid)
        if camera is None:
            continue
        if int(getattr(camera, "uid", uid)) != uid:
            raise ValueError("Dynamic pose camera UID does not match its packet UID")
        resolved = bool(status.get("resolved", True)) if status is not None else True
        observations = status.get('eval_observations') if status is not None else None
        if observations is not None:
            if (not isinstance(observations, dict) or observations.get('schema_version') != 1
                    or observations.get('uid') != uid or not isinstance(observations.get('objects'), dict)):
                raise ValueError('Dynamic evaluation observation UID/schema does not match its packet UID')
            if ('shape' in observations and hasattr(camera, 'image_height')
                    and tuple(observations['shape']) != (int(camera.image_height), int(camera.image_width))):
                raise ValueError('Dynamic evaluation observation image shape mismatch')
            observations = _copy_eval_observations(observations)
            observations['object_ids_resolved'] = True
        camera.dynamic_obj_poses = ({int(obj_id): tuple(x.detach().to(device=device).clone() for x in pose)
                                   for obj_id, pose in poses.items()} if resolved else {})
        camera.render_only_dynamic_obj_ids = tuple(
            obj_id for obj_id in (status or {}).get('render_only_ids', ()) if obj_id in camera.dynamic_obj_poses)
        if resolved and observations is not None:
            camera._dynamic_eval_observations = observations
        elif not resolved or not poses:
            camera.__dict__.pop('_dynamic_eval_observations', None)
        camera._dynamic_objects_resolved = resolved
        camera._dynamic_pose_uid = uid
        for field, key in (("_dynamic_pose_frame_time", "frame_time"),
                           ("_dynamic_pose_loop_version", "loop_version")):
            if status is not None and key in status:
                setattr(camera, field, float(status[key]) if key == "frame_time" else int(status[key]))
            elif hasattr(camera, field):
                delattr(camera, field)
