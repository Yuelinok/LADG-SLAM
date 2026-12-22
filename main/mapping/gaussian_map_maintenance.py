"""Geometry repair and memory-pressure management for the Gaussian map."""

import numpy as np
import torch

from utils.logging_utils import Log


class GaussianMapMaintenanceMixin:
    """Maintain active Gaussian rows, their optimizer state and the CPU archive."""

    def _stabilize_gaussian_geometry(self, stage="unknown", return_changes=False,
                                     updated_ids=None):
        """Project geometry and reset its Adam moments on the requested rows.

        ``updated_ids=None`` conservatively scans the full map. Otherwise IDs
        must be unique global row indices from the optimizer transaction; the
        caller is responsible for full audits after external/topology changes.
        Returned spatial dirty IDs always address the global map.
        """
        from main.mapping.mapping_diagnostics import span as diagnostic_span, count as diagnostic_count
        diagnostic_prefix = "geometry.lidar" if "lidar" in stage else "geometry.photo"
        training_cfg = self.config.get("Training", {})
        if (
            self.gaussians is None
            or not training_cfg.get("gaussian_geometry_stabilization", False)
        ):
            return 0

        min_scale = max(float(training_cfg.get("gaussian_geometry_min_scale", 1e-4)), 1e-8)
        max_scale = max(
            float(training_cfg.get("gaussian_geometry_max_scale", 5.0)), min_scale
        )
        max_ratio = max(
            float(training_cfg.get("gaussian_geometry_max_scale_ratio", 100.0)),
            1.0,
        )
        max_opacity = min(
            max(float(training_cfg.get("gaussian_geometry_max_opacity", 0.9999)), 0.0),
            1.0 - 1e-7,
        )
        min_rotation_norm = max(
            float(training_cfg.get("gaussian_geometry_min_rotation_norm", 1e-4)),
            1e-12,
        )
        log_min_scale = float(np.log(min_scale))
        log_max_scale = float(np.log(max_scale))
        max_opacity_logit = float(np.log(max_opacity / (1.0 - max_opacity)))

        rows = updated_ids
        if rows is not None:
            if not torch.is_tensor(rows) or rows.ndim != 1 or rows.dtype != torch.long:
                raise ValueError("Geometry repair updated_ids must be unique one-dimensional int64 indices")
            rows = rows.to(device=self.gaussians._scaling.device)

        def selected(value):
            return value if rows is None else value.index_select(0, rows)

        def global_ids(local_ids):
            return local_ids if rows is None else rows.index_select(0, local_ids)

        with torch.no_grad():
            with diagnostic_span(diagnostic_prefix + '.scale_scan'):
                scaling_global = self.gaussians._scaling.data
                scaling_raw = selected(scaling_global)
                scale_raw_rows = torch.logical_or(
                    ~torch.isfinite(scaling_raw).all(dim=1),
                    torch.logical_or(
                        (scaling_raw < log_min_scale).any(dim=1),
                        (scaling_raw > log_max_scale).any(dim=1),
                    ),
                )
                bounded_raw = torch.nan_to_num(
                    scaling_raw, nan=log_min_scale, neginf=log_min_scale,
                    posinf=log_max_scale,
                ).clamp(min=log_min_scale, max=log_max_scale)
                scales = torch.exp(bounded_raw)
                del bounded_raw
                row_floor = torch.maximum(
                    torch.full_like(scales[:, :1], min_scale),
                    scales.amax(dim=1, keepdim=True) / max_ratio,
                )
                safe_scales = torch.maximum(scales, row_floor)
                scale_rows = torch.logical_or(
                    scale_raw_rows, torch.any(safe_scales != scales, dim=1)
                )
            with diagnostic_span(diagnostic_prefix + '.scale_compact'):
                local_scale_ids = torch.nonzero(scale_rows).flatten()
                scale_ids = global_ids(local_scale_ids)
            with diagnostic_span(diagnostic_prefix + '.scale_project'):
                spatial_rows = scale_ids
                if len(scale_ids):
                    repaired = torch.log(safe_scales.index_select(0, local_scale_ids))
                    if return_changes:
                        # Boundary exp/log roundoff can trigger the constraint yet
                        # round back to the identical stored log-scale. Keep the
                        # original constraint/Adam semantics; only actual parameter
                        # changes need spatial-index maintenance. NaN/Inf originals
                        # compare unequal to the finite repaired values as required.
                        actual = (repaired != scaling_raw.index_select(0, local_scale_ids)).any(dim=1)
                        spatial_rows = scale_ids[actual]
                    scaling_global.index_copy_(0, scale_ids, repaired)

            with diagnostic_span(diagnostic_prefix + '.opacity'):
                opacity_global = self.gaussians._opacity.data
                opacity_raw = selected(opacity_global)
                opacity_rows = torch.logical_or(
                    ~torch.isfinite(opacity_raw).view(-1),
                    opacity_raw.view(-1) > max_opacity_logit,
                )
                local_opacity_ids = torch.nonzero(opacity_rows).flatten()
                opacity_ids = global_ids(local_opacity_ids)
                if len(opacity_ids):
                    repaired = torch.nan_to_num(
                        opacity_raw.index_select(0, local_opacity_ids),
                        nan=0.0,
                        neginf=-20.0,
                        posinf=max_opacity_logit,
                    ).clamp(max=max_opacity_logit)
                    opacity_global.index_copy_(0, opacity_ids, repaired)

            with diagnostic_span(diagnostic_prefix + '.rotation'):
                rotation_global = self.gaussians._rotation.data
                rotation_raw = selected(rotation_global)
                rotation_finite = torch.isfinite(rotation_raw).all(dim=1)
                rotation_norm = torch.linalg.vector_norm(rotation_raw, dim=1)
                rotation_rows = torch.logical_or(
                    ~rotation_finite, rotation_norm < min_rotation_norm
                )
                rotation_ids = global_ids(torch.nonzero(rotation_rows).flatten())
                if len(rotation_ids):
                    repaired = rotation_raw.new_zeros((len(rotation_ids), rotation_raw.shape[1]))
                    repaired[:, 0] = 1.0
                    rotation_global.index_copy_(0, rotation_ids, repaired)

            def reset_adam_rows(param, ids):
                if not len(ids):
                    return
                for optimizer in (
                    getattr(self.gaussians, "optimizer", None),
                    getattr(self.gaussians, "xyz_optimizer", None),
                ):
                    if optimizer is None:
                        continue
                    state = optimizer.state.get(param, None)
                    if not state:
                        continue
                    for value in state.values():
                        if torch.is_tensor(value) and value.shape == param.shape:
                            value.index_fill_(0, ids.to(value.device), 0.0)

            with diagnostic_span(diagnostic_prefix + '.adam_reset'):
                reset_adam_rows(self.gaussians._scaling, scale_ids)
                reset_adam_rows(self.gaussians._opacity, opacity_ids)
                reset_adam_rows(self.gaussians._rotation, rotation_ids)

        with diagnostic_span(diagnostic_prefix + '.counts_readback'):
            counts = dict(scale_rows=len(scale_ids), opacity_rows=len(opacity_ids),
                          rotation_rows=len(rotation_ids))
        diagnostic_count(geometry_calls=1, geometry_scan_rows=len(scaling_raw),
                         geometry_scale_triggers=counts["scale_rows"],
                         geometry_opacity_triggers=counts["opacity_rows"],
                         geometry_rotation_triggers=counts["rotation_rows"])
        changed = sum(counts.values())
        if (
            changed
            and training_cfg.get("gaussian_geometry_stabilization_debug", False)
        ):
            Log(
                "Stabilized Gaussian geometry: "
                f"stage={stage}, scale_rows={counts['scale_rows']}, "
                f"opacity_rows={counts['opacity_rows']}, "
                f"rotation_rows={counts['rotation_rows']}",
                tag="Backend",
            )
        if return_changes:
            # Rotation does not change the max-scale sphere used by the index.
            # Constraint triggers still control Adam projection above, while
            # spatial_rows excludes identical stored-parameter writes.
            return dict(changed=changed, spatial_rows=spatial_rows,
                        scale_actual_changed_rows=len(spatial_rows),
                        scale_roundoff_only_rows=len(scale_ids)-len(spatial_rows),
                        scanned_rows=len(scaling_raw), full_scan=rows is None, **counts)
        return changed

    def _reset_gpu_archive_state(self):
        self.global_keyframe_queue = []
        self.kf_since_gpu_archive_check = 0
        # Permanent for one map lifetime: emergency topology simplification is
        # intentionally a one-shot operation, unlike reversible CPU archiving.
        self._gaussian_memory_simplified = False
        # Edge-trigger state for the optional periodic merge-only mode.  It
        # re-arms only after utilization falls below the configured hysteresis
        # value, so a sustained >80% period cannot repeatedly merge the map.
        self._gaussian_memory_periodic_merge_armed = True

    def _gpu_memory_simplification_candidate_mask(self, exclude_merged_once=False):
        """Return map rows eligible for one-shot GPU-memory simplification."""
        if self.gaussians is None or self.gaussians.get_xyz.shape[0] == 0:
            return None
        training_cfg = self.config.get("Training", {})
        xyz_world = (
            self.gaussians.get_xyz_without_dynamic_residual
            if hasattr(self.gaussians, "get_xyz_without_dynamic_residual")
            else self.gaussians.get_xyz
        ).detach()
        point_count = int(xyz_world.shape[0])
        mask = torch.ones((point_count,), dtype=torch.bool, device=xyz_world.device)
        if exclude_merged_once:
            merged_once = getattr(self.gaussians, "surface_merged_once", None)
            if torch.is_tensor(merged_once) and merged_once.numel() == point_count:
                mask &= ~merged_once.to(device=xyz_world.device, dtype=torch.bool)
        # Emergency mode can deliberately include the entire active map.  This
        # avoids a large current-window/front-facing protection union leaving
        # no candidate rows when GPU memory is already exhausted.  Dynamic
        # Gaussians remain excluded because merging/culling them corrupts their
        # object-specific lifetime and motion representation.
        if bool(training_cfg.get("gaussian_memory_simplification_all_points", False)):
            dynamic = getattr(self.gaussians, "dygs", None)
            if torch.is_tensor(dynamic) and dynamic.numel() == point_count:
                mask &= ~dynamic.to(device=xyz_world.device, dtype=torch.bool)
            return mask
        unique_ids = getattr(self.gaussians, "unique_kfIDs", None)
        if torch.is_tensor(unique_ids) and unique_ids.numel() == point_count:
            mask &= unique_ids.to(device=xyz_world.device) >= 0
        if bool(training_cfg.get("gaussian_memory_simplification_static_only", True)):
            dynamic = getattr(self.gaussians, "dygs", None)
            if torch.is_tensor(dynamic) and dynamic.numel() == point_count:
                mask &= ~dynamic.to(device=xyz_world.device, dtype=torch.bool)
        min_observations = max(
            0, int(training_cfg.get("gaussian_memory_simplification_min_n_obs", 2))
        )
        observations = getattr(self.gaussians, "n_obs", None)
        if torch.is_tensor(observations) and observations.numel() == point_count:
            mask &= observations.to(device=xyz_world.device) >= min_observations

        ones = torch.ones(
            (point_count, 1), dtype=xyz_world.dtype, device=xyz_world.device
        )
        xyz_h = torch.cat((xyz_world, ones), dim=1)
        protected = self._current_window_front_protection_mask(xyz_world, xyz_h)
        if protected is not None:
            mask &= ~protected
        if bool(
            training_cfg.get(
                "gaussian_memory_simplification_outside_lio_local_map_only", True
            )
        ):
            outside = self._gaussian_cpu_archive_outside_lio_local_map_mask(
                xyz_world, xyz_h
            )
            if outside is not None:
                mask &= outside.to(device=xyz_world.device, dtype=torch.bool)
        return mask

    def _merge_gaussian_memory_candidates(self, candidate_mask, training_cfg):
        candidate_count = (
            int(candidate_mask.sum().item()) if candidate_mask is not None else 0
        )
        if candidate_count < 2:
            return {"groups": 0, "removed": 0}, candidate_count
        merge_stats = self.gaussians.merge_surface_compatible_points(
            candidate_mask,
            voxel_size=float(
                training_cfg.get("gaussian_memory_simplification_voxel_size", 0.20)
            ),
            normal_distance_max=float(
                training_cfg.get("gaussian_memory_simplification_normal_distance_max", 0.05)
            ),
            color_bin_size=float(
                training_cfg.get("gaussian_memory_simplification_color_bin_size", 0.25)
            ),
            affine_energy_max=float(
                training_cfg.get("gaussian_memory_simplification_affine_energy_max", 0.01)
            ),
            surface_coverage_min=float(
                training_cfg.get("gaussian_memory_simplification_surface_coverage_min", 0.60)
            ),
            planarity_ratio_max=float(
                training_cfg.get("gaussian_memory_simplification_planarity_ratio_max", 0.10)
            ),
            normal_thickness_growth_max=float(
                training_cfg.get(
                    "gaussian_memory_simplification_normal_thickness_growth_max", 1.25
                )
            ),
            min_group_size=int(
                training_cfg.get("gaussian_memory_simplification_min_group_size", 4)
            ),
            max_groups=int(
                training_cfg.get("gaussian_memory_simplification_max_merge_groups", 20000)
            ),
        )
        if merge_stats["removed"] > 0:
            self._stabilize_gaussian_geometry("gpu_memory_surface_merge")
        return merge_stats, candidate_count

    def _maybe_periodically_merge_gaussian_map_for_gpu_memory(
        self, gpu_util, total_bytes
    ):
        """Merge once per upward threshold crossing, without value trimming."""
        training_cfg = self.config.get("Training", {})
        if self.gaussians is None or total_bytes <= 0:
            return {"merged": 0, "trimmed": 0, "before": gpu_util, "after": gpu_util}
        trigger = min(
            max(
                float(
                    training_cfg.get(
                        "gaussian_memory_periodic_merge_trigger",
                        training_cfg.get("gaussian_memory_simplification_trigger", 0.80),
                    )
                ),
                0.0,
            ),
            1.0,
        )
        rearm_below = min(
            max(
                float(
                    training_cfg.get(
                        "gaussian_memory_periodic_merge_rearm_below", trigger - 0.05
                    )
                ),
                0.0,
            ),
            trigger,
        )
        if gpu_util < rearm_below:
            self._gaussian_memory_periodic_merge_armed = True
            return {"merged": 0, "trimmed": 0, "before": gpu_util, "after": gpu_util}
        if gpu_util < trigger or not self._gaussian_memory_periodic_merge_armed:
            return {"merged": 0, "trimmed": 0, "before": gpu_util, "after": gpu_util}

        # Consume this crossing even when all candidates are guarded out;
        # otherwise a sustained high-memory state would retry every keyframe.
        self._gaussian_memory_periodic_merge_armed = False
        before = float(gpu_util)
        candidate_mask = self._gpu_memory_simplification_candidate_mask(
            exclude_merged_once=True
        )
        merge_stats, candidate_count = self._merge_gaussian_memory_candidates(
            candidate_mask, training_cfg
        )
        torch.cuda.empty_cache()
        after, _, _, after_mem_ok, memory_info = self._gpu_memory_utilization()
        if training_cfg.get("gaussian_memory_simplification_debug", True):
            Log(
                "GPU memory periodic surface merge: "
                f"util={before:.4f}->{after:.4f}, trigger={trigger:.4f}, "
                f"rearm_below={rearm_below:.4f}, candidate={candidate_count}, "
                f"merge_groups={merge_stats['groups']}, merged={merge_stats['removed']}, "
                f"armed={self._gaussian_memory_periodic_merge_armed}, "
                f"gpu_state={'ok' if after_mem_ok else memory_info}",
                tag="Backend",
            )
        return {
            "merged": int(merge_stats["removed"]),
            "trimmed": 0,
            "before": before,
            "after": float(after),
        }

    def _estimate_active_gaussian_bytes_per_point(self):
        if self.gaussians is None:
            return 0.0
        point_count = int(self.gaussians.get_xyz.shape[0])
        if point_count <= 0:
            return 0.0
        total_bytes = float(self.gaussians.active_point_storage_bytes())
        for optimizer in (
            getattr(self.gaussians, "optimizer", None),
            getattr(self.gaussians, "xyz_optimizer", None),
        ):
            if optimizer is None:
                continue
            for group in optimizer.param_groups:
                for param in group.get("params", []):
                    state = optimizer.state.get(param, {})
                    for value in state.values():
                        if (
                            torch.is_tensor(value)
                            and value.ndim > 0
                            and value.shape[0] == point_count
                        ):
                            total_bytes += float(value.numel() * value.element_size())
        return total_bytes / float(point_count)

    def _maybe_simplify_gaussian_map_for_gpu_memory(
        self, gpu_util, total_bytes
    ):
        """One-shot topology reduction for a real GPU-memory emergency."""
        training_cfg = self.config.get("Training", {})
        # Periodic mode is intentionally exclusive: it performs only one
        # guarded merge per threshold crossing and never chases a 60% target
        # through value pruning.
        if training_cfg.get("use_gaussian_memory_periodic_merge", False):
            return self._maybe_periodically_merge_gaussian_map_for_gpu_memory(
                gpu_util, total_bytes
            )
        if (
            not training_cfg.get("use_gaussian_memory_simplification", False)
            or self._gaussian_memory_simplified
            or self.gaussians is None
            or total_bytes <= 0
        ):
            return {"merged": 0, "trimmed": 0, "before": gpu_util, "after": gpu_util}
        trigger = min(
            max(float(training_cfg.get("gaussian_memory_simplification_trigger", 0.80)), 0.0),
            1.0,
        )
        target = min(
            max(float(training_cfg.get("gaussian_memory_simplification_target", 0.60)), 0.0),
            trigger,
        )
        if gpu_util < trigger:
            return {"merged": 0, "trimmed": 0, "before": gpu_util, "after": gpu_util}

        candidate_mask = self._gpu_memory_simplification_candidate_mask()
        before = float(gpu_util)
        merge_stats, candidate_count = self._merge_gaussian_memory_candidates(
            candidate_mask, training_cfg
        )
        torch.cuda.empty_cache()
        after_merge, _, total_after_merge, mem_ok, _ = self._gpu_memory_utilization()
        trimmed = 0
        if mem_ok and after_merge > target:
            candidate_mask = self._gpu_memory_simplification_candidate_mask()
            candidate_count = (
                int(candidate_mask.sum().item()) if candidate_mask is not None else 0
            )
            bytes_per_point = self._estimate_active_gaussian_bytes_per_point()
            bytes_to_release = max(0.0, (after_merge - target) * total_after_merge)
            requested = (
                int(np.ceil(bytes_to_release / bytes_per_point))
                if bytes_per_point > 0.0
                else 0
            )
            max_fraction = min(
                max(
                    float(
                        training_cfg.get(
                            "gaussian_memory_simplification_max_trim_fraction", 0.80
                        )
                    ),
                    0.0,
                ),
                1.0,
            )
            requested = min(requested, int(candidate_count * max_fraction))
            if requested > 0:
                trimmed = int(
                    self.gaussians.prune_low_value_points(candidate_mask, requested)
                )
                torch.cuda.empty_cache()
        after, _, _, after_mem_ok, memory_info = self._gpu_memory_utilization()
        # A simplification attempt that changed topology is never repeated on
        # this map.  CPU archiving remains available independently.
        if merge_stats["removed"] > 0 or trimmed > 0:
            self._gaussian_memory_simplified = True
        if training_cfg.get("gaussian_memory_simplification_debug", True):
            Log(
                "GPU memory map simplification: "
                f"util={before:.4f}->{after:.4f}, target={target:.4f}, "
                f"candidate={candidate_count}, merge_groups={merge_stats['groups']}, "
                f"merged={merge_stats['removed']}, trimmed={trimmed}, "
                f"one_shot_done={self._gaussian_memory_simplified}, "
                f"gpu_state={'ok' if after_mem_ok else memory_info}",
                tag="Backend",
            )
        return {
            "merged": int(merge_stats["removed"]),
            "trimmed": int(trimmed),
            "before": before,
            "after": float(after),
        }

    def _register_global_keyframe(self, frame_idx):
        frame_idx = int(frame_idx)
        if frame_idx not in self.global_keyframe_queue:
            self.global_keyframe_queue.append(frame_idx)
            self.kf_since_gpu_archive_check += 1

    def _gpu_memory_utilization(self):
        if not torch.cuda.is_available():
            return 0.0, 0, 0, False, "cuda_unavailable"
        device_index = None
        try:
            if isinstance(self.device, torch.device):
                if self.device.type == "cuda":
                    device_index = (
                        self.device.index
                        if self.device.index is not None
                        else torch.cuda.current_device()
                    )
            elif isinstance(self.device, str) and self.device.startswith("cuda"):
                if ":" in self.device:
                    device_index = int(self.device.split(":", 1)[1])
                else:
                    device_index = torch.cuda.current_device()
            elif isinstance(self.device, int):
                device_index = int(self.device)
            else:
                device_index = torch.cuda.current_device()

            free_bytes, total_bytes = torch.cuda.mem_get_info(device_index)
        except Exception as exc:
            try:
                free_bytes, total_bytes = torch.cuda.mem_get_info()
            except Exception as fallback_exc:
                return 0.0, 0, 0, False, (
                    f"mem_get_info_failed(primary={exc}, fallback={fallback_exc})"
                )
        if total_bytes <= 0:
            return 0.0, int(free_bytes), int(total_bytes), False, "invalid_total_bytes"
        util = 1.0 - float(free_bytes) / float(total_bytes)
        device_label = (
            f"cuda:{device_index}" if device_index is not None else "cuda:current"
        )
        return float(util), int(free_bytes), int(total_bytes), True, device_label

    def _archive_old_keyframe_gaussians(self, keyframe_ids):
        if self.gaussians is None or len(keyframe_ids) == 0:
            return 0
        active_count = int(self.gaussians.get_xyz.shape[0])
        if active_count == 0:
            return 0

        behind_union = torch.zeros(
            (active_count,), dtype=torch.bool, device=self.device
        )
        valid_views = 0
        with torch.no_grad():
            xyz_world = (
                self.gaussians.get_xyz_without_dynamic_residual
                if hasattr(self.gaussians, "get_xyz_without_dynamic_residual")
                else self.gaussians.get_xyz
            ).to(device=self.device)
            ones = torch.ones(
                (xyz_world.shape[0], 1),
                dtype=xyz_world.dtype,
                device=xyz_world.device,
            )
            xyz_h = torch.cat((xyz_world, ones), dim=1)
            for kf_id in keyframe_ids:
                viewpoint = self.viewpoints.get(int(kf_id), None)
                if viewpoint is None:
                    continue
                valid_views += 1
                viewmatrix = viewpoint.world_view_transform.to(
                    device=xyz_world.device, dtype=xyz_world.dtype
                )
                xyz_cam = xyz_h @ viewmatrix
                behind_union = torch.logical_or(
                    behind_union,
                    xyz_cam[:, 2] <= 0.0,
                )

        if valid_views == 0 or not torch.any(behind_union):
            return 0

        num_archived, _, _, _ = self._archive_with_masks(
            xyz_world,
            xyz_h,
            behind_union,
        )
        return num_archived

    def _current_window_front_protection_mask(self, xyz_world, xyz_h):
        if xyz_world is None or xyz_world.numel() == 0:
            return None
        protected_front_visible = torch.zeros(
            (xyz_world.shape[0],), dtype=torch.bool, device=xyz_world.device
        )
        with torch.no_grad():
            for kf_idx in self.current_window:
                viewpoint = self.viewpoints.get(int(kf_idx), None)
                if viewpoint is None:
                    continue
                viewmatrix = viewpoint.world_view_transform.to(
                    device=xyz_world.device, dtype=xyz_world.dtype
                )
                xyz_cam = xyz_h @ viewmatrix
                protected_front_visible = torch.logical_or(
                    protected_front_visible, xyz_cam[:, 2] > 0.2
                )
        return protected_front_visible

    def _archive_with_masks(self, xyz_world, xyz_h, base_archive_mask):
        if base_archive_mask is None or not torch.any(base_archive_mask):
            return 0, 0, 0, 0

        archive_mask = torch.logical_and(
            base_archive_mask,
            (self.gaussians.unique_kfIDs.to(device=self.device) >= 0),
        )
        base_count = int(archive_mask.count_nonzero().item())
        protected_front_visible = self._current_window_front_protection_mask(
            xyz_world, xyz_h
        )
        protected_count = (
            int(protected_front_visible.count_nonzero().item())
            if protected_front_visible is not None
            else 0
        )
        if protected_front_visible is not None:
            archive_mask = torch.logical_and(archive_mask, ~protected_front_visible)
        final_count = int(archive_mask.count_nonzero().item())
        num_archived = int(self.gaussians.archive_points_to_cpu(archive_mask))
        if num_archived <= 0:
            return 0, base_count, protected_count, final_count

        keep_mask_cpu = (~archive_mask).detach().cpu()
        for kf_id, visibility in list(self.occ_aware_visibility.items()):
            if visibility is None or visibility.numel() != keep_mask_cpu.numel():
                continue
            self.occ_aware_visibility[kf_id] = visibility[keep_mask_cpu]
        torch.cuda.empty_cache()
        return num_archived, base_count, protected_count, final_count

    def _lio_local_map_reference_ids(self):
        training_cfg = self.config.get("Training", {})
        recent_kf = int(training_cfg.get("lio_local_map_recent_kf", 8))
        recent_ids = []
        if len(self.current_window) > 0:
            if recent_kf == -1:
                recent_ids = [min(self.current_window)]
            elif recent_kf > 0:
                sorted_recent_ids = sorted(self.current_window, reverse=True)
                if recent_kf == 1:
                    requested_rank = int(
                        training_cfg.get("lio_local_map_recent_kf_id", 1)
                    )
                    requested_rank = max(1, requested_rank)
                    selected_idx = min(requested_rank - 1, len(sorted_recent_ids) - 1)
                    recent_ids = [sorted_recent_ids[selected_idx]]
                else:
                    recent_ids = sorted_recent_ids[:recent_kf]
        return recent_ids

    def _gaussian_cpu_archive_outside_lio_local_map_mask(self, xyz_world, xyz_h):
        training_cfg = self.config.get("Training", {})
        if not training_cfg.get(
            "use_gaussian_cpu_archive_outside_lio_local_map", False
        ):
            return None
        if xyz_world is None or xyz_world.numel() == 0:
            return None

        use_local_map_box = bool(training_cfg.get("use_lio_local_map_box", False))
        use_recent_kf_radius = bool(
            training_cfg.get("use_lio_local_map_recent_kf_radius", False)
        )
        if not use_local_map_box and not use_recent_kf_radius:
            return None

        recent_ids = self._lio_local_map_reference_ids()
        if len(recent_ids) == 0:
            return None

        inside_mask = torch.zeros(
            (xyz_world.shape[0],), dtype=torch.bool, device=xyz_world.device
        )
        margin = float(
            training_cfg.get("gaussian_cpu_archive_lio_local_map_margin", 5.0)
        )

        if use_local_map_box:
            default_radius = float(training_cfg.get("lio_local_map_radius", 35.0))
            default_back = float(training_cfg.get("lio_local_map_back_radius", 0.0))
            box_min_x = float(
                training_cfg.get("lio_local_map_box_min_x", -default_radius)
            ) - margin
            box_max_x = float(
                training_cfg.get("lio_local_map_box_max_x", default_radius)
            ) + margin
            box_min_y = float(
                training_cfg.get("lio_local_map_box_min_y", -default_radius)
            ) - margin
            box_max_y = float(
                training_cfg.get("lio_local_map_box_max_y", default_radius)
            ) + margin
            box_min_z = float(
                training_cfg.get("lio_local_map_box_min_z", -default_back)
            ) - margin
            box_max_z = float(
                training_cfg.get("lio_local_map_box_max_z", default_radius)
            ) + margin
            for kf_id in recent_ids:
                viewpoint = self.viewpoints.get(int(kf_id), None)
                if viewpoint is None:
                    continue
                viewmatrix = viewpoint.world_view_transform.to(
                    device=xyz_world.device, dtype=xyz_world.dtype
                )
                xyz_cam = xyz_h @ viewmatrix
                ref_mask = (
                    (xyz_cam[:, 0] >= box_min_x)
                    & (xyz_cam[:, 0] <= box_max_x)
                    & (xyz_cam[:, 1] >= box_min_y)
                    & (xyz_cam[:, 1] <= box_max_y)
                    & (xyz_cam[:, 2] >= box_min_z)
                    & (xyz_cam[:, 2] <= box_max_z)
                )
                inside_mask = torch.logical_or(inside_mask, ref_mask)
        elif use_recent_kf_radius:
            max_radius = float(training_cfg.get("lio_local_map_radius", 35.0)) + margin
            for kf_id in recent_ids:
                viewpoint = self.viewpoints.get(int(kf_id), None)
                if viewpoint is None:
                    continue
                center_world = viewpoint.camera_center.to(
                    device=xyz_world.device, dtype=xyz_world.dtype
                )
                dists = torch.linalg.norm(xyz_world - center_world, dim=1)
                inside_mask = torch.logical_or(inside_mask, dists < max_radius)

        return ~inside_mask if torch.any(inside_mask) else None

    def _archive_outside_lio_local_map_gaussians(self):
        if self.gaussians is None:
            return 0, 0, 0, 0
        active_count = int(self.gaussians.get_xyz.shape[0])
        if active_count == 0:
            return 0, 0, 0, 0
        with torch.no_grad():
            xyz_world = (
                self.gaussians.get_xyz_without_dynamic_residual
                if hasattr(self.gaussians, "get_xyz_without_dynamic_residual")
                else self.gaussians.get_xyz
            ).to(device=self.device)
            ones = torch.ones(
                (xyz_world.shape[0], 1),
                dtype=xyz_world.dtype,
                device=xyz_world.device,
            )
            xyz_h = torch.cat((xyz_world, ones), dim=1)
            outside_local_map_mask = self._gaussian_cpu_archive_outside_lio_local_map_mask(
                xyz_world, xyz_h
            )
        if outside_local_map_mask is None:
            return 0, 0, 0, 0
        return self._archive_with_masks(xyz_world, xyz_h, outside_local_map_mask)

    def _archive_under_memory_pressure(self):
        training_cfg = self.config["Training"]
        check_every = int(training_cfg.get("gaussian_cpu_archive_check_every_kf", 30))
        if check_every <= 0 or self.kf_since_gpu_archive_check < check_every:
            return 0
        self.kf_since_gpu_archive_check = 0
        use_gaussian_cpu_archive = bool(
            training_cfg.get("use_gaussian_cpu_archive", False)
        )

        gpu_util, free_bytes, total_bytes, gpu_mem_ok, gpu_mem_info = (
            self._gpu_memory_utilization()
        )
        initial_gpu_util = gpu_util
        initial_free_bytes = free_bytes
        initial_total_bytes = total_bytes
        initial_gpu_mem_ok = gpu_mem_ok
        initial_gpu_mem_info = gpu_mem_info
        self._maybe_simplify_gaussian_map_for_gpu_memory(gpu_util, total_bytes)
        gpu_util, free_bytes, total_bytes, gpu_mem_ok, gpu_mem_info = (
            self._gpu_memory_utilization()
        )
        threshold = float(training_cfg.get("gaussian_cpu_archive_gpu_util_threshold", 0.92))
        use_outside_local_map_mode = bool(
            training_cfg.get("use_gaussian_cpu_archive_outside_lio_local_map", False)
        )
        archive_mode = (
            "outside_local_map_mode" if use_outside_local_map_mode else "queue_mode"
        )
        min_queue_left = max(
            0, int(training_cfg.get("gaussian_cpu_archive_min_queue_left", 30))
        )
        active_storage_gb = 0.0
        archive_storage_gb = 0.0
        outside_local_map_count = 0
        protected_front_count = 0
        final_archive_count = 0
        if self.gaussians is not None:
            if hasattr(self.gaussians, "active_point_storage_bytes"):
                active_storage_gb = float(self.gaussians.active_point_storage_bytes()) / (
                    1024 ** 3
                )
            if hasattr(self.gaussians, "cpu_archive_storage_bytes"):
                archive_storage_gb = float(self.gaussians.cpu_archive_storage_bytes()) / (
                    1024 ** 3
                )
        if not use_gaussian_cpu_archive:
            if training_cfg.get("gaussian_cpu_archive_debug", True):
                if gpu_mem_ok:
                    Log(
                        "GPU memory monitor: "
                        f"gpu_util={initial_gpu_util:.4f}, "
                        f"threshold={threshold:.4f}, "
                        f"check_every_kf={check_every}, "
                        f"queue_left={len(self.global_keyframe_queue)}, "
                        f"cpu_archive_points={int(self.gaussians.cpu_archive_count())}, "
                        f"active_left={int(self.gaussians.get_xyz.shape[0])}, "
                        f"active_storage_gb={active_storage_gb:.2f}, "
                        f"archive_storage_gb={archive_storage_gb:.2f}, "
                        f"free_gb={free_bytes / (1024 ** 3):.2f}, "
                        f"total_gb={total_bytes / (1024 ** 3):.2f}, "
                        f"device={gpu_mem_info}",
                        tag="Backend",
                    )
                else:
                    Log(
                        "GPU memory monitor: "
                        f"check_every_kf={check_every}, "
                        f"queue_left={len(self.global_keyframe_queue)}, "
                        f"cpu_archive_points={int(self.gaussians.cpu_archive_count())}, "
                        f"active_left={int(self.gaussians.get_xyz.shape[0])}, "
                        f"active_storage_gb={active_storage_gb:.2f}, "
                        f"archive_storage_gb={archive_storage_gb:.2f}, "
                        f"gpu_mem_state={gpu_mem_info}",
                        tag="Backend",
                    )
            return 0
        if not gpu_mem_ok:
            if training_cfg.get("gaussian_cpu_archive_debug", True):
                Log(
                    "Gaussian CPU archive summary: "
                    f"rounds=0, "
                    f"archived_total=0, "
                    f"mode={archive_mode}, "
                    f"threshold={threshold:.4f}, "
                    f"min_queue_left={min_queue_left}, "
                    f"queue_left={len(self.global_keyframe_queue)}, "
                    f"outside_local_map_count={outside_local_map_count}, "
                    f"protected_front_count={protected_front_count}, "
                    f"final_archive_count={final_archive_count}, "
                    f"cpu_archive_points={int(self.gaussians.cpu_archive_count())}, "
                    f"active_left={int(self.gaussians.get_xyz.shape[0])}, "
                    f"active_storage_gb={active_storage_gb:.2f}, "
                    f"archive_storage_gb={archive_storage_gb:.2f}, "
                    f"gpu_mem_state={gpu_mem_info}",
                    tag="Backend",
                )
            return 0
        if gpu_util < threshold:
            if training_cfg.get("gaussian_cpu_archive_debug", True):
                Log(
                    "Gaussian CPU archive summary: "
                    f"rounds=0, "
                    f"archived_total=0, "
                    f"mode={archive_mode}, "
                    f"gpu_util_before={initial_gpu_util:.4f}, "
                    f"gpu_util_after={gpu_util:.4f}, "
                    f"threshold={threshold:.4f}, "
                    f"min_queue_left={min_queue_left}, "
                    f"queue_left={len(self.global_keyframe_queue)}, "
                    f"outside_local_map_count={outside_local_map_count}, "
                    f"protected_front_count={protected_front_count}, "
                    f"final_archive_count={final_archive_count}, "
                    f"cpu_archive_points={int(self.gaussians.cpu_archive_count())}, "
                    f"active_left={int(self.gaussians.get_xyz.shape[0])}, "
                    f"active_storage_gb={active_storage_gb:.2f}, "
                    f"archive_storage_gb={archive_storage_gb:.2f}, "
                    f"free_gb={free_bytes / (1024 ** 3):.2f}, "
                    f"total_gb={total_bytes / (1024 ** 3):.2f}, "
                    f"device={gpu_mem_info}",
                    tag="Backend",
                )
            return 0

        total_archived = 0
        rounds = 0
        if use_outside_local_map_mode:
            rounds = 1
            (
                total_archived,
                outside_local_map_count,
                protected_front_count,
                final_archive_count,
            ) = self._archive_outside_lio_local_map_gaussians()
            if self.gaussians is not None and hasattr(
                self.gaussians, "check_main_attribute_consistency"
            ):
                self.gaussians.check_main_attribute_consistency(
                    context="_maybe_archive_gaussians_to_cpu:outside_local_map_mode"
                )
            gpu_util, free_bytes, total_bytes, gpu_mem_ok, gpu_mem_info = (
                self._gpu_memory_utilization()
            )
        else:
            batch_size = int(training_cfg.get("gaussian_cpu_archive_batch_kf", 30))
            if batch_size <= 0 or len(self.global_keyframe_queue) <= min_queue_left:
                return 0
            while gpu_util >= threshold and len(self.global_keyframe_queue) > min_queue_left:
                archivable_queue = len(self.global_keyframe_queue) - min_queue_left
                current_batch_size = min(batch_size, archivable_queue)
                if current_batch_size <= 0:
                    break
                archive_kf_ids = list(self.global_keyframe_queue[:current_batch_size])
                num_archived = self._archive_old_keyframe_gaussians(archive_kf_ids)
                del self.global_keyframe_queue[:current_batch_size]
                total_archived += int(num_archived)
                rounds += 1

                if self.gaussians is not None and hasattr(
                    self.gaussians, "check_main_attribute_consistency"
                ):
                    self.gaussians.check_main_attribute_consistency(
                        context=f"_maybe_archive_gaussians_to_cpu:round_{rounds}"
                    )

                if num_archived <= 0:
                    break

                gpu_util, free_bytes, total_bytes, gpu_mem_ok, gpu_mem_info = (
                    self._gpu_memory_utilization()
                )
                if not gpu_mem_ok:
                    break

        if training_cfg.get("gaussian_cpu_archive_debug", True):
            if gpu_mem_ok:
                Log(
                    "Gaussian CPU archive summary: "
                    f"rounds={rounds}, "
                    f"archived_total={int(total_archived)}, "
                    f"mode={archive_mode}, "
                    f"gpu_util_before={initial_gpu_util:.4f}, "
                    f"gpu_util_after={gpu_util:.4f}, "
                    f"threshold={threshold:.4f}, "
                    f"min_queue_left={min_queue_left}, "
                    f"queue_left={len(self.global_keyframe_queue)}, "
                    f"outside_local_map_count={outside_local_map_count}, "
                    f"protected_front_count={protected_front_count}, "
                    f"final_archive_count={final_archive_count}, "
                    f"cpu_archive_points={int(self.gaussians.cpu_archive_count())}, "
                    f"active_left={int(self.gaussians.get_xyz.shape[0])}, "
                    f"active_storage_gb={float(self.gaussians.active_point_storage_bytes()) / (1024 ** 3):.2f}, "
                    f"archive_storage_gb={float(self.gaussians.cpu_archive_storage_bytes()) / (1024 ** 3):.2f}, "
                    f"free_gb_before={initial_free_bytes / (1024 ** 3):.2f}, "
                    f"free_gb_after={free_bytes / (1024 ** 3):.2f}, "
                    f"total_gb={initial_total_bytes / (1024 ** 3):.2f}, "
                    f"device={gpu_mem_info}",
                    tag="Backend",
                )
            else:
                Log(
                    "Gaussian CPU archive summary: "
                    f"rounds={rounds}, "
                    f"archived_total={int(total_archived)}, "
                    f"mode={archive_mode}, "
                    f"min_queue_left={min_queue_left}, "
                    f"queue_left={len(self.global_keyframe_queue)}, "
                    f"outside_local_map_count={outside_local_map_count}, "
                    f"protected_front_count={protected_front_count}, "
                    f"final_archive_count={final_archive_count}, "
                    f"cpu_archive_points={int(self.gaussians.cpu_archive_count())}, "
                    f"active_left={int(self.gaussians.get_xyz.shape[0])}, "
                    f"active_storage_gb={float(self.gaussians.active_point_storage_bytes()) / (1024 ** 3):.2f}, "
                    f"archive_storage_gb={float(self.gaussians.cpu_archive_storage_bytes()) / (1024 ** 3):.2f}, "
                    f"gpu_mem_state_before={initial_gpu_mem_info if not initial_gpu_mem_ok else 'ok'}, "
                    f"gpu_mem_state_after={gpu_mem_info}",
                    tag="Backend",
                )
        return total_archived
