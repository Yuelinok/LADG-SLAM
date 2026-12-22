"""Map extension and sparse optimization. See THIRD_PARTY.md for port attribution."""

import json
import random
import time
from typing import Any, Callable, Dict, Iterable, List, Optional

import numpy as np
import torch

from gaussian_splatting.gaussian_renderer import render_fixed_camera as render
from gaussian_splatting.utils.general_utils import inverse_sigmoid
from gaussian_splatting.utils.sh_utils import RGB2SH
from utils.logging_utils import Log

from main.runtime.stage_timing import stage, timed_stage
from main.mapping.visibility_utils import OnDemandVisibility, invalidate_history_visibility, remap_visibility_masks
from main.mapping.gaussian_local_training import LocalTrainingIndex, LocalTrainingSession, select_training_rows, expand_visibility
from main.mapping.mapping_config import MappingConfig
from main.mapping.depth_processing import (
    apply_depth_validity,
    build_sky_like_depth_mask,
    complete_sparse_depth,
)
from main.mapping.mapping_loss import mapping_loss
from main.depth.delayed_sky_seed_prune import DelayedSkySeedPruner
from main.depth.online_sky_cleanup import semantic_sky_settings
from main.mapping.lidar_constraints import (
    LidarConstraints,
    LidarConstraintResult,
)
from main.mapping.point_insertion import select_rgb_residual_insertions
from main.mapping.densification import CloneSplitDensifier
from main.mapping.optical_flow import FlowDensifier
from main.mapping.view_sampling import choose_mapping_viewpoint_ids


def _gaussian_coordinate_storage(model):
    coordinates = getattr(model, "_xyz", None)
    if coordinates is None:
        return model.get_xyz
    return coordinates


class GaussianMapper:
    def __init__(self, config: dict, params: MappingConfig):
        self.config = config
        self.params = params
        self._semantic_sky_options = semantic_sky_settings(config)
        self._delayed_top_gap_pruner = DelayedSkySeedPruner.from_config(config)
        depth_settings = ((config.get("Backend") or {}).get("Mapping") or {}).get("monocular_static_depth") or {}
        self._monocular_depth_weight = float(depth_settings.get("render_depth_supervision_weight", 0.0))
        self._monocular_ray_weight = float(depth_settings.get("render_ray_supervision_weight", 0.0))
        if not np.isfinite(self._monocular_ray_weight) or self._monocular_ray_weight < 0.0:
            raise ValueError("monocular_static_depth.render_ray_supervision_weight must be finite and nonnegative")
        if not np.isfinite(self._monocular_depth_weight) or self._monocular_depth_weight < 0:
            raise ValueError("monocular_static_depth.render_depth_supervision_weight must be finite and nonnegative")
        self.rng = random.Random(params.seed)
        self.iteration = 0
        self.last_stats: Dict[str, float] = {}
        self.last_insertion_stats: Dict[str, Any] = {}
        self.exposure_optimizers: Dict[int, torch.optim.Optimizer] = {}
        self.lidar_constraints = LidarConstraints(config)
        self.clone_split = CloneSplitDensifier(params)
        self.flow_densifier = FlowDensifier(params)

    def _background(self, reference: torch.Tensor) -> torch.Tensor:
        if self.params.random_background:
            return torch.rand(3, dtype=reference.dtype, device=reference.device)
        value = 1.0 if self.params.white_background else 0.0
        return torch.full(
            (3,), value, dtype=reference.dtype, device=reference.device
        )

    @staticmethod
    def _image_numpy(viewpoint: Any) -> np.ndarray:
        image = viewpoint.original_image.detach().float().cpu().numpy()
        return np.transpose(image, (1, 2, 0))

    def prepare_depth(self, viewpoint: Any, depth_map: Any) -> np.ndarray:
        if depth_map is None:
            depth_map = getattr(viewpoint, "lidar_depth", None)
        if depth_map is None:
            depth_map = getattr(viewpoint, "depth", None)
        if depth_map is None:
            return np.zeros(
                (viewpoint.image_height, viewpoint.image_width), dtype=np.float32
            )
        if torch.is_tensor(depth_map):
            depth = depth_map.detach().float().cpu().numpy()
        else:
            depth = np.asarray(depth_map, dtype=np.float32)
        while depth.ndim > 2 and depth.shape[0] == 1:
            depth = depth[0]
        region_mask = None
        if self.params.sky_depth_mask:
            region_mask = build_sky_like_depth_mask(
                depth, self.params.max_depth, self.params.sky_depth_mask_margin
            )
        depth = apply_depth_validity(
            depth,
            self.params.min_depth,
            self.params.max_depth,
            region_mask,
        )
        if self.params.depth_completion and np.any(depth > 0):
            completed = complete_sparse_depth(
                depth,
                self._image_numpy(viewpoint),
                iterations=self.params.depth_completion_iterations,
                edge_threshold=self.params.depth_completion_edge_threshold,
                region_mask=region_mask,
            )
            completed = apply_depth_validity(
                completed,
                self.params.min_depth,
                self.params.max_depth,
                region_mask,
            )
            # The mapper accepts completion only when it agrees with measured depth.
            measured = depth > 0
            if measured.any() and abs(
                float(np.mean(completed[measured] - depth[measured]))
            ) < 0.1:
                depth = completed
        return depth

    def _point_tensors(
        self,
        viewpoint: Any,
        gaussians: Any,
        depth_map: Any,
        init: bool,
        render_alpha: Optional[torch.Tensor],
        rendered_image: Optional[torch.Tensor] = None,
        rendered_depth: Optional[torch.Tensor] = None,
        holes_only: bool = False,
        filter_candidates: bool = False,
        max_points: int = 0,
    ):
        from main.mapping.lidar_seeds import build_lidar_seeds, sample_image_bilinear

        self._last_surface_diagnostics = None
        surface_diagnostic = None
        self.last_insertion_stats = dict(sampled=0, alpha=0, rgb_residual=0, selected=0,
                                         seed_source="depth_backprojection",
                                         intra_voxel_rejected=0, voxel_rejected=0,
                                         post_batch_dedup=0, post_map_dedup=0,
                                         budget_rejected=0, voxel_kept=0,
                                         dedup_host_ms=0.0, geometry_host_ms=0.0,
                                         geometry_candidates=0, geometry_time_ms=0.0)
        dedup_first = filter_candidates and self.params.initialization_dedup_before_geometry
        self.last_insertion_stats["geometry_candidate_scope"] = (
            "after_selection" if dedup_first else "before_selection")
        depth_np = self.prepare_depth(viewpoint, depth_map)
        depth = torch.from_numpy(depth_np).to(device=_gaussian_coordinate_storage(gaussians).device, dtype=torch.float32)
        if holes_only:
            # A failed/mismatched render is not evidence of a hole.
            if render_alpha is None:
                self.last_insertion_stats["empty_reason"] = "missing_alpha"
                return None
            alpha = render_alpha.detach().squeeze(0) if render_alpha.ndim == 3 else render_alpha.detach()
            if alpha.shape != depth.shape:
                self.last_insertion_stats["empty_reason"] = "alpha_shape"
                return None
        valid = depth > 0
        if self.config.get("Training", {}).get("use_dynamic_reconstruction_mask", False):
            from main.dynamic.dynamic_masks import reconstruction_dynamic_mask
            dynamic_masks = (reconstruction_dynamic_mask(viewpoint, self.config),)
        else:
            dynamic_masks = (getattr(viewpoint, name, None)
                             for name in ("dynamic_init_image_mask", "dynamic_image_mask"))
        for dynamic_mask in dynamic_masks:
            if dynamic_mask is not None:
                dynamic_mask = torch.as_tensor(dynamic_mask, dtype=torch.bool, device=depth.device)
                if dynamic_mask.numel() == valid.numel():
                    valid &= ~dynamic_mask.reshape_as(valid)

        raw_seeds = None
        raw_requested = self.params.use_lidar_seed_positions
        if raw_requested or self.params.use_lidar_geometry_init:
            raw_seeds, raw_stats = build_lidar_seeds(
                viewpoint, depth_np, self.params.min_depth, self.params.max_depth,
                self.params.lidar_seed_depth_abs_tolerance,
                self.params.lidar_seed_depth_rel_tolerance,
            )
            self.last_insertion_stats.update({"lidar_" + key: value for key, value in raw_stats.items()})
        use_raw = raw_requested and raw_seeds is not None
        if use_raw:
            coords = torch.as_tensor(raw_seeds.pixels, device=depth.device, dtype=torch.long)
            points_camera = torch.as_tensor(raw_seeds.points_camera, device=depth.device, dtype=torch.float32)
            uv = torch.as_tensor(raw_seeds.uv, device=depth.device, dtype=torch.float32)
            # The frontend may have removed additional initialization pixels.
            permitted = valid[coords[:, 0], coords[:, 1]]
            coords, points_camera, uv = coords[permitted], points_camera[permitted], uv[permitted]
            self.last_insertion_stats["seed_source"] = "raw_lidar"
        else:
            coords = torch.nonzero(valid, as_tuple=False)
            points_camera = uv = None
            if raw_requested:
                self.last_insertion_stats["seed_source"] = "depth_fallback"
        if coords.numel() == 0:
            self.last_insertion_stats["empty_reason"] = "no_valid_seeds"
            return None

        downsample = max(1, int(self.config.get("Dataset", {}).get(
            "pcd_downsample_init" if init else "pcd_downsample", 1)))
        coords = coords[::downsample]
        if use_raw:
            points_camera, uv = points_camera[::downsample], uv[::downsample]
        v, u = coords[:, 0], coords[:, 1]
        z = points_camera[:, 2] if use_raw else depth[v, u]
        image = viewpoint.original_image.to(device=depth.device, dtype=torch.float32).clamp(0.0, 1.0)
        colors = sample_image_bilinear(image, uv) if use_raw else image[:, v, u].T

        alpha_insert_mask = residual_insert_mask = None
        if render_alpha is not None:
            alpha = render_alpha.detach()
            while alpha.ndim > 2 and alpha.shape[0] == 1:
                alpha = alpha[0]
            if alpha.shape == depth.shape:
                sampled_alpha = (sample_image_bilinear(alpha.unsqueeze(0), uv)[:, 0]
                                 if use_raw else alpha[v, u])
                alpha_insert_mask = sampled_alpha < float(self.params.alpha_insert_threshold)
                keep = alpha_insert_mask
                if (not holes_only and self.params.use_rgb_residual_insertion
                        and rendered_image is not None and rendered_depth is not None):
                    rendered_rgb = rendered_image.detach()
                    while rendered_rgb.ndim > 3 and rendered_rgb.shape[0] == 1:
                        rendered_rgb = rendered_rgb[0]
                    rendered_z = rendered_depth.detach()
                    while rendered_z.ndim > 2 and rendered_z.shape[0] == 1:
                        rendered_z = rendered_z[0]
                    if self.params.apply_exposure:
                        rendered_rgb = torch.exp(viewpoint.exposure_a) * rendered_rgb + viewpoint.exposure_b
                    if rendered_rgb.shape == image.shape and rendered_z.shape == depth.shape:
                        sampled_rgb = (sample_image_bilinear(rendered_rgb, uv) if use_raw
                                       else rendered_rgb[:, v, u].T)
                        rgb_l1_error = torch.abs(sampled_rgb - colors).mean(dim=1)
                        keep, residual_insert_mask = select_rgb_residual_insertions(
                            alpha_insert_mask, rgb_l1_error, rendered_z[v, u], z,
                            self.params.rgb_insert_l1_threshold,
                            self.params.rgb_insert_depth_abs_tolerance,
                            self.params.rgb_insert_depth_rel_tolerance,
                            self.params.rgb_insert_max_points_per_keyframe,
                        )
                v, u, z, colors = v[keep], u[keep], z[keep], colors[keep]
                if use_raw:
                    points_camera, uv = points_camera[keep], uv[keep]
        self.last_insertion_stats.update(
            sampled=int(coords.shape[0]),
            alpha=int(alpha_insert_mask.count_nonzero().item()) if alpha_insert_mask is not None else int(coords.shape[0]),
            rgb_residual=int(residual_insert_mask.count_nonzero().item()) if residual_insert_mask is not None else 0,
            selected=int(z.shape[0]),
        )
        if z.numel() == 0:
            self.last_insertion_stats["empty_reason"] = "render_gate"
            return None

        rounded_points = torch.stack(((u.float() - float(viewpoint.cx)) * z / float(viewpoint.fx),
                                      (v.float() - float(viewpoint.cy)) * z / float(viewpoint.fy), z), dim=1)
        if not use_raw:
            points_camera = rounded_points
        elif self.params.use_initialization_diagnostics:
            shift = torch.linalg.vector_norm(points_camera - rounded_points, dim=1)
            self.last_insertion_stats.update(
                avoided_roundtrip_mean_m=float(shift.mean().item()),
                avoided_roundtrip_p95_m=float(torch.quantile(shift, .95).item()),
            )
        from main.runtime.rigid_camera import camera_to_world_rigid
        c2w = camera_to_world_rigid(
            viewpoint.R.to(device=depth.device, dtype=torch.float32),
            viewpoint.T.to(device=depth.device, dtype=torch.float32))
        points_world = points_camera @ c2w[:3, :3].T + c2w[:3, 3]

        if dedup_first:
            indices = self._select_insertion_indices(points_world, gaussians, holes_only, max_points)
            if not indices.numel():
                return None
            points_world, points_camera, z, colors = (
                value[indices] for value in (points_world, points_camera, z, colors)
            )

        degree_count = (int(gaussians.max_sh_degree) + 1) ** 2
        features = torch.zeros((z.shape[0], 3, degree_count), dtype=torch.float32, device=depth.device)
        features[:, :, 0] = RGB2SH(colors.clamp(0.0, 1.0))
        focal = max(1e-6, (float(viewpoint.fx) + float(viewpoint.fy)) * 0.5)
        base_scales = (self.params.scaling_scale * z / focal).clamp_min(1e-7)
        scales = torch.log(base_scales).unsqueeze(1).repeat(1, 3)
        rotations = torch.zeros((z.shape[0], 4), device=depth.device)
        rotations[:, 0] = 1.0
        if self.params.use_lidar_geometry_init:
            from main.mapping.surface_geometry import initialize_surface_geometry
            geometry_started = time.perf_counter()
            # Use ALL eligible raw returns as support, even when only a few
            # centers survive dedup. Thinning support would change the PCA.
            support = (raw_seeds.points_camera if raw_seeds is not None
                       else np.empty((0, 3), dtype=np.float32))
            camera_points_cpu = points_camera.detach().cpu().numpy()
            if (getattr(self, '_surface_diagnostic_probe', False)
                    or self.params.geometry_init_spacing_compensation):
                from main.mapping.surface_diagnostics import SurfaceDiagnostics
                surface_diagnostic = SurfaceDiagnostics(camera_points_cpu)
            linear, quaternions, geometry_stats = initialize_surface_geometry(
                camera_points_cpu, support,
                c2w[:3, :3].detach().cpu().numpy(), focal,
                base_scales.detach().cpu().numpy(), self.params,
                diagnostics=surface_diagnostic,
            )
            scales = torch.as_tensor(linear, device=depth.device, dtype=torch.float32).clamp_min(1e-7).log()
            rotations = torch.as_tensor(quaternions, device=depth.device, dtype=torch.float32)
            self.last_insertion_stats.update({"geometry_" + key: value for key, value in geometry_stats.items()})
            self.last_insertion_stats["geometry_host_ms"] = (time.perf_counter() - geometry_started) * 1000
        opacities = inverse_sigmoid(torch.full(
            (z.shape[0], 1), self.params.initial_opacity, device=depth.device))
        tensors = (points_world, features, scales, rotations, opacities)
        retained = None
        if filter_candidates and not dedup_first:
            indices = self._select_insertion_indices(points_world, gaussians, holes_only, max_points)
            if surface_diagnostic is not None:
                retained = indices.detach().cpu().numpy()
            if not indices.numel():
                if surface_diagnostic is not None and getattr(self, '_surface_diagnostic_probe', False):
                    self._last_surface_diagnostics = surface_diagnostic.report(retained, self.params)
                return None
            tensors = tuple(value[indices] for value in tensors)
        if surface_diagnostic is not None:
            if retained is None:
                retained = np.arange(len(linear))
            if self.params.geometry_init_spacing_compensation:
                from main.mapping.surface_spacing import compensate_surface_spacing
                spacing_stats = compensate_surface_spacing(surface_diagnostic, retained, focal, self.params)
                self.last_insertion_stats.update({'geometry_spacing_'+key: value for key,value in spacing_stats.items()})
                adjusted = linear[retained].copy()
                reliable = surface_diagnostic.reasons[retained] == 'accepted'
                adjusted[reliable] = surface_diagnostic.scales[retained[reliable]]
                adjusted = torch.as_tensor(adjusted, device=depth.device, dtype=torch.float32).clamp_min(1e-7).log()
                tensors = (tensors[0], tensors[1], adjusted, tensors[3], tensors[4])
            if getattr(self, '_surface_diagnostic_probe', False):
                self._last_surface_diagnostics = surface_diagnostic.report(retained, self.params)
        return tensors

    def _select_insertion_indices(self, points_world, gaussians, holes_only, max_points):
        """Keep the original dedup/cap order and RNG draws in either A/B path."""
        started = time.perf_counter()
        indices = torch.arange(len(points_world), device=points_world.device)
        dedup = holes_only or self.params.keyframe_insert_voxel_dedup
        spatial_holes = bool(holes_only and getattr(self.params, 'use_nonkeyframe_hole_spatial_dedup', False))
        voxel_size = (self.params.nonkeyframe_hole_voxel_size if spatial_holes
                      else self.params.keyframe_insert_voxel_size)
        if spatial_holes:
            indices = indices[torch.isfinite(points_world).all(dim=1)]
            if voxel_size > 0:
                first = self._unique_voxel_indices(points_world[indices], voxel_size)
                indices = indices[first]
        elif dedup and voxel_size > 0:
            indices = self._unique_voxel_indices(points_world, voxel_size)
        after_batch = int(indices.numel())
        if dedup:
            if spatial_holes:
                from main.mapping.gaussian_hole_spatial_dedup import exclude_occupied
                keep, spatial_stats = exclude_occupied(points_world[indices], gaussians, voxel_size)
                self.last_insertion_stats.update({'hole_spatial_'+k: v for k,v in spatial_stats.items()})
            else:
                keep = self._exclude_existing_voxels(points_world[indices], gaussians.get_xyz, voxel_size)
            indices = indices[keep]
        after_map = int(indices.numel())
        if max_points > 0 and after_map > max_points:
            sampled = torch.tensor(self.rng.sample(range(after_map), int(max_points)),
                                   device=indices.device, dtype=torch.long)
            indices = indices[sampled]
        self.last_insertion_stats.update(
            intra_voxel_rejected=len(points_world) - after_batch,
            post_batch_dedup=after_batch,
            voxel_rejected=after_batch - after_map,
            post_map_dedup=after_map,
            budget_rejected=after_map - int(indices.numel()),
            voxel_kept=int(indices.numel()),
            dedup_host_ms=(time.perf_counter() - started) * 1000,
        )
        if not after_map:
            self.last_insertion_stats["empty_reason"] = "occupied_voxels"
        return indices

    @torch.no_grad()
    def add_keyframe(
        self,
        gaussians: Any,
        viewpoint: Any,
        frame_idx: int,
        depth_map: Any,
        pipeline_params: Any,
        init: bool = False,
        holes_only: bool = False,
        max_points: int = 0,
    ) -> int:
        from main.dynamic.dynamic_training import render_with_dynamic_state

        insertion_started = time.perf_counter()
        if not holes_only:
            self._surface_diagnostic_keyframes = (0 if init else
                getattr(self, '_surface_diagnostic_keyframes', 0) + 1)
            self._diagnostic_keyframe = int(frame_idx)
        self._surface_diagnostic_probe = bool(
            self.params.use_initialization_diagnostics and self.params.use_geometry_diagnostics
            and not holes_only and (init or self._surface_diagnostic_keyframes %
                                   self.params.initialization_diagnostic_every_keyframes == 0))
        before = int(_gaussian_coordinate_storage(gaussians).shape[0])
        render_alpha = None
        rendered_image = None
        rendered_depth = None
        render_started = time.perf_counter()
        if not init and before:
            package = render_with_dynamic_state(
                render, viewpoint, gaussians, pipeline_params,
                self._background(_gaussian_coordinate_storage(gaussians)), self.config,
            )
            if package is not None:
                render_alpha = package["render_alpha"]
                rendered_image = package.get("render", None)
                rendered_depth = package.get("depth", None)
        render_host_ms = (time.perf_counter() - render_started) * 1000
        point_started = time.perf_counter()
        tensors = self._point_tensors(
            viewpoint,
            gaussians,
            depth_map,
            init,
            render_alpha,
            rendered_image,
            rendered_depth,
            holes_only=holes_only,
            filter_candidates=True,
            max_points=max_points,
        )
        self.last_insertion_stats.update(
            render_host_ms=render_host_ms,
            selection_and_init_host_ms=(time.perf_counter() - point_started) * 1000,
            append_host_ms=0.0,
        )
        if tensors is None:
            self._log_seed_initialization(viewpoint, frame_idx, init, holes_only, before, 0, insertion_started)
            return 0
        append_started = time.perf_counter()
        previous_stats = {}
        if holes_only:
            # extend_from_pcd resets these buffers. Insertion happens inside a
            # training round, so retain evidence gathered by earlier views.
            for name in ("xyz_gradient_accum", "denom", "max_radii2D"):
                value = getattr(gaussians, name, None)
                if torch.is_tensor(value) and value.shape[0] == before:
                    previous_stats[name] = value
        runtime = getattr(self, "_indexed_runtime", None)
        append_index = runtime.index if runtime is not None and runtime.index.tracked(gaussians) else None
        gaussians.extend_from_pcd(*tensors, kf_id=int(frame_idx))
        for name, value in previous_stats.items():
            getattr(gaussians, name)[:before].copy_(value)
        if append_index is not None:
            append_index.appended(gaussians, before)
            runtime.clear_plan()
        added = int(_gaussian_coordinate_storage(gaussians).shape[0]) - before
        from main.mapping.gaussian_map_growth_diagnostics import record_map_growth
        record_map_growth(self, gaussians, 'nonkeyframe_seeds' if holes_only else 'keyframe_seeds', added=added)
        self.last_insertion_stats["append_host_ms"] = (time.perf_counter() - append_started) * 1000
        self._log_seed_initialization(viewpoint, frame_idx, init, holes_only, before, added,
                                      insertion_started, tensors)
        Log(
            f"Inserted {added} Gaussians "
            + (f"from non-keyframe {viewpoint.uid} holes (anchor={frame_idx})"
               if holes_only else f"at keyframe {frame_idx}")
            + (
                ", candidates={sampled:.0f}, alpha={alpha:.0f}, "
                "rgb_residual={rgb_residual:.0f}, "
                "voxel_rejected={voxel_rejected:.0f}, "
                "voxel_kept={voxel_kept:.0f}".format(
                    **self.last_insertion_stats
                )
                if self.params.debug and hasattr(self, "last_insertion_stats")
                else ""
            ),
            tag="Mapping",
        )
        return added

    @torch.no_grad()
    def add_monocular_static_depth(self, gaussians, viewpoint, pipeline_params, reference_view=None):
        """Add RGB-D seeds above the measured scan boundary to the render map."""
        from main.dynamic.dynamic_masks import reconstruction_dynamic_mask
        from main.dynamic.dynamic_training import render_with_dynamic_state
        from main.mapping.gaussian_map_growth_diagnostics import record_map_growth
        from main.runtime.rigid_camera import camera_to_world_rigid
        from main.depth.monocular_static_depth import (
            DenseStaticDepth, _MAX_DEPTH, _MIN_DEPTH, _camera_rgb, dense_depth_settings,
        )

        settings = dense_depth_settings(self.config)
        configured_max_depth = settings.get("max_seed_depth")
        if configured_max_depth is not None and (
            type(configured_max_depth) not in (int, float)
            or not _MIN_DEPTH <= configured_max_depth <= _MAX_DEPTH
        ):
            raise ValueError(
                f"monocular_static_depth.max_seed_depth must be a number "
                f"between {_MIN_DEPTH:g} and {_MAX_DEPTH:g} meters"
            )
        max_seed_depth = self.params.max_depth if configured_max_depth is None else configured_max_depth
        geometry = bool(settings.get("geometry_seed_refinement", False))
        refine_depth = geometry and settings.get("correction_method") != "none"
        tracked_reference = refine_depth and bool(settings.get("geometry_frontend_seed_reference", False))
        transported = viewpoint.__dict__.pop("_monocular_seed_reference", None) if tracked_reference else None
        measured = getattr(viewpoint, "lidar_depth_measured", None)
        # Sparse KITTI cameras keep one shared raw/measurement array.
        if (not hasattr(viewpoint, "lidar_depth_measured")
                and self.config.get("Dataset", {}).get("lidar_depth_densify_method") == "none"):
            measured = getattr(viewpoint, "lidar_depth_raw", None)
        if measured is None:
            return 0
        measured = torch.as_tensor(measured).detach().cpu().numpy()
        hits = np.isfinite(measured) & (measured > 0.1)
        if not hits.any():
            return 0

        stride = int(settings.get("pixel_stride", 5))
        budget = int(settings.get("max_points_per_keyframe", 6000))
        max_alpha = float(settings.get("max_existing_alpha", 0.85))
        if stride < 1 or budget < 1 or not 0 < max_alpha <= 1:
            raise ValueError("Invalid monocular static seed stride, budget, or alpha threshold")
        if not hasattr(self, "_monocular_static_depth"):
            self._monocular_static_depth = DenseStaticDepth(settings)
        estimator = self._monocular_static_depth
        sky = viewpoint.semantic_sky_mask
        dynamic = reconstruction_dynamic_mask(viewpoint, self.config)
        use_visual_graph = refine_depth and bool(settings.get("geometry_visual_anchors", False))
        previous = current = rgb = flow_cache = None
        if refine_depth:
            from main.depth.monocular_seed_geometry import TRACKED_SEED_REFERENCE_GAPS, seed_observation

            rgb = _camera_rgb(viewpoint, measured.shape)
            excluded = torch.as_tensor(sky).detach().cpu().numpy().astype(bool)
            if dynamic is not None:
                excluded = excluded | torch.as_tensor(dynamic).detach().cpu().numpy().astype(bool)
            current = seed_observation(viewpoint, rgb, excluded)
            previous = getattr(self, "_previous_monocular_seed_observation", None)
            if (transported is not None and transported.epoch == current.epoch
                    and current.uid - transported.uid in TRACKED_SEED_REFERENCE_GAPS):
                previous = transported
            elif (reference_view is not None and reference_view.original_image is not None
                  and getattr(reference_view, "semantic_sky_mask", None) is not None):
                prior_rgb = np.ascontiguousarray(
                    np.rint(255. * self._image_numpy(reference_view)).astype(np.uint8))
                prior_excluded = torch.as_tensor(reference_view.semantic_sky_mask).detach().cpu().numpy().astype(bool)
                prior_dynamic = reconstruction_dynamic_mask(reference_view, self.config)
                if prior_dynamic is not None:
                    prior_excluded |= torch.as_tensor(prior_dynamic).detach().cpu().numpy().astype(bool)
                previous = seed_observation(reference_view, prior_rgb, prior_excluded)
            self._previous_monocular_seed_observation = current

        above = np.logical_and.accumulate(~hits, axis=0)
        visual_callback = None
        if use_visual_graph and previous is not None:
            from main.depth.monocular_seed_geometry import refine_seed_depth, seed_flow

            flow_cache = seed_flow(previous, current)
            if flow_cache is not None:
                def visual_callback(prior):
                    valid_visual = (above & ~current.excluded & np.isfinite(prior)
                                    & (prior >= 1.5) & (prior <= self.params.max_depth))
                    offset = int(viewpoint.uid) % 5
                    rows, columns = np.nonzero(valid_visual[offset::5, offset::5])
                    rows, columns = rows * 5 + offset, columns * 5 + offset
                    fit, keep = refine_seed_depth(previous, current, rows, columns,
                                                  prior[rows, columns], flow_cache=flow_cache)
                    return rows[keep], columns[keep], fit[keep]

        depth = estimator.predict(viewpoint, sky, measured_depth=measured, dynamic_mask=dynamic,
                                  rgb=rgb, visual_observation=visual_callback)
        candidate = (depth >= max(_MIN_DEPTH, self.params.min_depth)) & (depth <= max_seed_depth)
        if geometry:
            import cv2

            support = cv2.dilate(hits.astype(np.uint8), np.ones((7, 7), dtype=np.uint8)).astype(bool)
            open_region = ~support & ~above & (depth > 1.5)
            candidate &= above | open_region
        else:
            candidate &= above
        sky_margin = settings.get("seed_sky_margin_down_px", 0)
        if type(sky_margin) is not int or sky_margin < 0:
            raise ValueError("monocular_static_depth.seed_sky_margin_down_px must be a nonnegative integer")
        if sky_margin:
            from main.depth.monocular_render_depth import sky_mask_downward

            candidate &= ~sky_mask_downward(sky, sky_margin)
        if self._monocular_depth_weight > 0:
            from main.depth.monocular_render_depth import cache_render_depth_targets

            cache_render_depth_targets(viewpoint, depth, candidate, hits, stride, budget)
        if not candidate.any():
            return 0
        reference = gaussians.get_xyz
        image = viewpoint.original_image.to(device=reference.device, dtype=reference.dtype).clamp(0, 1)
        valid = torch.as_tensor(candidate, device=reference.device)
        valid &= image.sum(dim=0) > float(self.config.get("Training", {}).get("rgb_boundary_threshold", .01))
        if len(reference):
            package = render_with_dynamic_state(render, viewpoint, gaussians, pipeline_params,
                                                self._background(reference), self.config)
            if package is not None:
                alpha = package["render_alpha"].reshape_as(valid)
                valid &= alpha < max_alpha
                if geometry:
                    upper = torch.as_tensor(above, device=reference.device)
                    valid &= upper | (alpha < .45)

        uid = int(viewpoint.uid)
        offset_y, offset_x = uid % stride, (uid // stride) % stride
        rows, columns = valid[offset_y::stride, offset_x::stride].nonzero().unbind(1)
        if not rows.numel():
            return 0
        if rows.numel() > budget:
            keep = torch.arange(budget, device=reference.device) * rows.numel() // budget
            rows, columns = rows[keep], columns[keep]
        v, u = rows * stride + offset_y, columns * stride + offset_x
        triangulated_candidates = 0
        if refine_depth:
            from main.depth.monocular_seed_geometry import refine_seed_depth

            rows_cpu, cols_cpu = v.cpu().numpy(), u.cpu().numpy()
            fit, two_view = refine_seed_depth(previous, current, rows_cpu, cols_cpu,
                                              depth[rows_cpu, cols_cpu], flow_cache=flow_cache)
            if configured_max_depth is not None:
                within_limit = fit <= max_seed_depth
                if not within_limit.all():
                    if not within_limit.any():
                        return 0
                    keep = torch.as_tensor(within_limit, device=reference.device)
                    v, u = v[keep], u[keep]
                    fit, two_view = fit[within_limit], two_view[within_limit]
            z = torch.as_tensor(fit, device=reference.device, dtype=reference.dtype)
            triangulated_candidates = int(two_view.sum())
        else:
            z = torch.as_tensor(depth, device=reference.device)[v, u]
        points = torch.stack(((u - viewpoint.cx) * z / viewpoint.fx,
                              (v - viewpoint.cy) * z / viewpoint.fy, z), dim=1)
        c2w = camera_to_world_rigid(viewpoint.R.to(reference), viewpoint.T.to(reference))
        xyz = points @ c2w[:3, :3].T + c2w[:3, 3]
        if self.params.keyframe_insert_voxel_dedup:
            size = self.params.keyframe_insert_voxel_size
            if size > 0:
                rows = self._unique_voxel_indices(xyz, size)
                rows = rows[self._exclude_existing_voxels(xyz[rows], reference, size)]
                xyz, z, v, u = xyz[rows], z[rows], v[rows], u[rows]
        if not len(xyz):
            return 0

        features = xyz.new_zeros((len(xyz), 3, (int(gaussians.max_sh_degree) + 1) ** 2))
        features[:, :, 0] = RGB2SH(image[:, v, u].T)
        focal = (viewpoint.fx + viewpoint.fy) * .5
        sigma_pixels = max(self.params.scaling_scale, .55 * stride)
        scales = ((sigma_pixels / focal) * z).log()[:, None].expand(-1, 3).contiguous()
        rotations = xyz.new_zeros((len(xyz), 4))
        rotations[:, 0] = 1
        if geometry:
            from main.depth.monocular_seed_geometry import seed_surface_rotation

            linear = (sigma_pixels / focal) * z.detach().cpu().numpy()
            seed_rows, seed_columns = v.cpu().numpy(), u.cpu().numpy()
            array, quaternions, planar = seed_surface_rotation(
                viewpoint, depth, seed_rows, seed_columns,
                z.detach().cpu().numpy(), c2w[:3, :3].detach().cpu().numpy(), linear,
                preserve_image_footprint=bool(settings.get("preserve_seed_image_footprint", False)))
            scales = torch.as_tensor(array, device=reference.device, dtype=reference.dtype).log()
            rotations = torch.as_tensor(quaternions, device=reference.device, dtype=reference.dtype)
            estimator.last_fit.update(triangulated_candidates=triangulated_candidates,
                                      surface_aligned_seeds=int(planar.sum()))
            if tracked_reference:
                estimator.last_fit["reference_uid"] = None if previous is None else int(previous.uid)
        opacity = inverse_sigmoid(xyz.new_full((len(xyz), 1), self.params.initial_opacity))

        runtime = getattr(self, "_indexed_runtime", None)
        append_index = runtime.index if runtime is not None and runtime.index.tracked(gaussians) else None
        before = len(reference)
        added = len(xyz)
        gaussians.extend_from_pcd(xyz, features, scales, rotations, opacity,
                                  kf_id=uid, monocular_depth_seed=True)
        if append_index is not None:
            append_index.appended(gaussians, before)
            runtime.clear_plan()
        delayed = getattr(self, "_delayed_top_gap_pruner", None)
        if delayed is not None:
            if not geometry:
                seed_rows, seed_columns = v.cpu().numpy(), u.cpu().numpy()
            if rgb is None:
                rgb = _camera_rgb(viewpoint, measured.shape)
            raw_sky = torch.as_tensor(sky).detach().cpu().numpy().astype(bool, copy=False)
            delayed.record_owner(uid, seed_rows, seed_columns, rgb, raw_sky, hits)
        record_map_growth(self, gaussians, "monocular_static_seeds", added=added)
        print("DenseStaticDepth " + json.dumps(dict(frame=uid, added=added, **estimator.last_fit),
                                              separators=(",", ":")), flush=True)
        return added

    def _log_seed_initialization(self, viewpoint, frame_idx, init, holes_only,
                                 before, added, started, tensors=None):
        if not self.params.use_initialization_diagnostics:
            return
        from main.mapping.initialization_logging import emit_initialization_log

        stats = dict(self.last_insertion_stats)
        stats.update(
            schema_version=2,
            dedup_before_geometry=self.params.initialization_dedup_before_geometry,
            geometry_linear_retry_enabled=self.params.geometry_init_linear_retry,
            geometry_spacing_enabled=self.params.geometry_init_spacing_compensation,
            voxel_size_m=(self.params.nonkeyframe_hole_voxel_size if holes_only and
                getattr(self.params, 'use_nonkeyframe_hole_spatial_dedup', False) else self.params.keyframe_insert_voxel_size),
            candidate_retention_fraction=added / max(stats.get("selected", 0), 1),
            geometry_candidates_avoided=(max(0, stats.get("selected", 0) - stats.get("geometry_candidates", 0))
                                         if self.params.use_lidar_geometry_init else 0),
            timing_scope="host_wall_no_cuda_sync",
        )
        if tensors is not None and tensors[2].numel():
            linear = tensors[2].detach().exp()
            largest = linear.max(dim=1).values
            ratio = largest / linear.min(dim=1).values.clamp_min(1e-12)
            stats.update(inserted_scale_median_m=float(largest.median().item()),
                         inserted_scale_p95_m=float(torch.quantile(largest, .95).item()),
                         inserted_axis_ratio_p95=float(torch.quantile(ratio, .95).item()),
                         inserted_anisotropic=int((ratio > 1.001).sum().item()))
            xyz = tensors[0]
            camera_z = xyz @ viewpoint.R[2].to(xyz) + viewpoint.T[2].to(xyz)
            focal = (float(viewpoint.fx) + float(viewpoint.fy)) * 0.5
            projected = focal * largest / camera_z.clamp_min(1e-7)
            stats.update(
                inserted_projected_sigma_proxy_median_px=float(projected.median().item()),
                inserted_projected_sigma_proxy_p95_px=float(torch.quantile(projected, .95).item()),
            )
        stats.update(frame=int(viewpoint.uid), anchor=int(frame_idx), init=bool(init),
                     nonkeyframe=bool(holes_only), raw_positions=self.params.use_lidar_seed_positions,
                     geometry=self.params.use_lidar_geometry_init,
                     before=int(before), inserted=int(added), after=int(before + added),
                     host_ms=(time.perf_counter() - started) * 1000)
        stats.setdefault("intra_voxel_rejected", 0)
        stats.setdefault("voxel_rejected", 0)
        # Keep scalar records only; never retain source point clouds or images.
        self.last_insertion_stats = stats
        emit_initialization_log("GSInitSeeds", stats)
        if getattr(self, '_surface_diagnostic_probe', False):
            details = getattr(self, '_last_surface_diagnostics', None)
            emit_initialization_log('GSInitGeometry', dict(
                details or {}, frame=int(viewpoint.uid), anchor=int(frame_idx),
                dedup_before_geometry=self.params.initialization_dedup_before_geometry,
                candidate_scope=stats.get('geometry_candidate_scope'),
                retained_scope='final_inserted_seeds',
                skipped_reason='' if details is not None else stats.get('empty_reason', 'geometry_disabled')))
            self._last_surface_diagnostics = None

    @staticmethod
    def _voxel_hash(points: torch.Tensor, voxel_size: float) -> torch.Tensor:
        voxels = torch.floor(points / float(voxel_size)).to(torch.int64)
        return (
            (voxels[:, 0] * 73856093)
            ^ (voxels[:, 1] * 19349663)
            ^ (voxels[:, 2] * 83492791)
        )

    @staticmethod
    def _unique_voxel_indices(
        points_world: torch.Tensor, voxel_size: float
    ) -> torch.Tensor:
        """Select the first seed in each exact voxel, in input order.

        A hash alone is insufficient here: different integer XYZ cells may
        collide. Stable sorting the exact-cell inverse indices also makes the
        chosen point/color deterministic when several LiDAR returns share a
        cell.
        """
        count = int(points_world.shape[0])
        if count == 0 or float(voxel_size) <= 0.0:
            return torch.arange(count, dtype=torch.long, device=points_world.device)
        voxels = torch.floor(points_world.detach() / float(voxel_size)).to(torch.int64)
        _, inverse = torch.unique(voxels, dim=0, return_inverse=True)
        order = torch.argsort(inverse, stable=True)
        ordered_cells = inverse[order]
        first = torch.ones_like(ordered_cells, dtype=torch.bool)
        first[1:] = ordered_cells[1:] != ordered_cells[:-1]
        return torch.sort(order[first]).values

    @classmethod
    def _exclude_existing_voxels(
        cls,
        points_world: torch.Tensor,
        existing_world: torch.Tensor,
        voxel_size: float,
    ) -> torch.Tensor:
        """Reject every seed sharing an exact integer XYZ voxel with the map.

        Only the candidate cells are sorted. Map cells are streamed in bounded
        chunks; hashes accelerate lookup, while integer coordinates resolve
        collisions. Candidate duplicates share one occupancy flag.
        """

        count = int(points_world.shape[0])
        keep = torch.ones((count,), dtype=torch.bool, device=points_world.device)
        if count == 0 or existing_world.numel() == 0 or float(voxel_size) <= 0.0:
            return keep
        candidate_voxels = torch.floor(
            points_world.detach() / float(voxel_size)
        ).to(torch.int64)
        unique_voxels, inverse = torch.unique(
            candidate_voxels, dim=0, return_inverse=True
        )

        def hash_voxels(voxels):
            return (
                (voxels[:, 0] * 73856093)
                ^ (voxels[:, 1] * 19349663)
                ^ (voxels[:, 2] * 83492791)
            )

        sorted_candidate, order = torch.sort(hash_voxels(unique_voxels))
        sorted_voxels = unique_voxels[order]
        cell_min = unique_voxels.amin(dim=0)
        cell_max = unique_voxels.amax(dim=0)
        _, hash_counts = torch.unique_consecutive(sorted_candidate, return_counts=True)
        max_collisions = int(hash_counts.max().item())
        duplicate_sorted = torch.zeros(
            (len(unique_voxels),), dtype=torch.bool, device=points_world.device
        )
        # Do not allocate/sort an N-map hash tensor: active maps commonly
        # contain millions of Gaussians and may already be near the VRAM cap.
        chunk_size = 262144
        for start in range(0, int(existing_world.shape[0]), chunk_size):
            existing_voxels = torch.floor(
                existing_world.detach()[start : start + chunk_size] / float(voxel_size)
            ).to(torch.int64)
            # A cell outside the integer bounds cannot equal a candidate cell.
            included = ((existing_voxels >= cell_min) & (existing_voxels <= cell_max)).all(dim=1)
            existing_voxels = existing_voxels[included]
            if not existing_voxels.numel():
                continue
            existing_hash = hash_voxels(existing_voxels)
            positions = torch.searchsorted(sorted_candidate, existing_hash)
            in_bounds = positions < sorted_candidate.numel()
            matched_positions = positions[in_bounds]
            matched_hashes = existing_hash[in_bounds]
            hash_match = sorted_candidate[matched_positions] == matched_hashes
            matched_positions = matched_positions[hash_match]
            matched_hashes = matched_hashes[hash_match]
            matched_voxels = existing_voxels[in_bounds][hash_match]
            # Almost always one iteration. Distinct candidate cells with the
            # same hash require examining every entry of that hash bucket.
            for offset in range(max_collisions):
                indices = matched_positions + offset
                bounded = indices < sorted_candidate.numel()
                indices = indices[bounded]
                exact_match = (
                    (sorted_candidate[indices] == matched_hashes[bounded])
                    & torch.all(sorted_voxels[indices] == matched_voxels[bounded], dim=1)
                )
                duplicate_sorted[indices[exact_match]] = True
            if bool(torch.all(duplicate_sorted)):
                break
        duplicate = torch.zeros_like(duplicate_sorted)
        duplicate[order] = duplicate_sorted
        return ~duplicate[inverse]

    @torch.no_grad()
    def add_flow_keyframe(
        self,
        gaussians: Any,
        source_viewpoint: Any,
        target_viewpoint: Any,
        frame_idx: int,
        target_depth_map: Any,
        pipeline_params: Any,
    ) -> int:
        """Insert geometry-checked flow seeds as already-consumed Gaussians."""

        from main.dynamic.dynamic_training import render_with_dynamic_state

        before = int(_gaussian_coordinate_storage(gaussians).shape[0])
        if not self.params.use_flow_densification or before == 0:
            return 0
        target_alpha = None
        package = render_with_dynamic_state(
            render, target_viewpoint, gaussians, pipeline_params,
            self._background(_gaussian_coordinate_storage(gaussians)), self.config,
        )
        if package is not None and package.get("render_alpha", None) is not None:
            alpha = package["render_alpha"].detach().float().cpu().numpy()
            while alpha.ndim > 2 and alpha.shape[0] == 1:
                alpha = alpha[0]
            target_alpha = alpha

        source_depth = self.prepare_depth(source_viewpoint, None)
        target_depth = self.prepare_depth(target_viewpoint, target_depth_map)
        result = self.flow_densifier.densify(
            source_viewpoint,
            target_viewpoint,
            source_depth,
            target_depth,
            target_alpha,
        )
        if result.points_world.shape[0] == 0:
            if self.params.debug:
                Log(
                    f"Flow densification inserted 0 Gaussians at keyframe "
                    f"{frame_idx}, stats={result.stats}",
                    tag="Mapping",
                )
            return 0

        device = _gaussian_coordinate_storage(gaussians).device
        points_world = torch.from_numpy(result.points_world).to(
            device=device, dtype=torch.float32
        )
        keep = self._exclude_existing_voxels(
            points_world,
            gaussians.get_xyz,
            self.params.flow_voxel_size,
        )
        points_world = points_world[keep]
        target_pixels = torch.from_numpy(result.target_pixels).to(
            device=device, dtype=torch.float32
        )[keep]
        target_depth_tensor = torch.from_numpy(result.target_depth).to(
            device=device, dtype=torch.float32
        )[keep]
        result.stats["map_unique"] = float(points_world.shape[0])
        if points_world.shape[0] == 0:
            if self.params.debug:
                Log(
                    f"Flow densification inserted 0 Gaussians at keyframe "
                    f"{frame_idx}; all candidates occupied existing voxels",
                    tag="Mapping",
                )
            return 0

        u = torch.round(target_pixels[:, 0]).long().clamp(
            0, int(target_viewpoint.image_width) - 1
        )
        v = torch.round(target_pixels[:, 1]).long().clamp(
            0, int(target_viewpoint.image_height) - 1
        )
        image = target_viewpoint.original_image.to(
            device=device, dtype=torch.float32
        )
        colors = image[:, v, u].T.clamp(0.0, 1.0)
        degree_count = (int(gaussians.max_sh_degree) + 1) ** 2
        features = torch.zeros(
            (points_world.shape[0], 3, degree_count),
            dtype=torch.float32,
            device=device,
        )
        features[:, :, 0] = RGB2SH(colors)
        focal = max(
            1e-6,
            (float(target_viewpoint.fx) + float(target_viewpoint.fy)) * 0.5,
        )
        scales = torch.log(
            (
                self.params.scaling_scale * target_depth_tensor / focal
            ).clamp_min(1e-7)
        ).unsqueeze(1).repeat(1, 3)
        rotations = torch.zeros(
            (points_world.shape[0], 4), dtype=torch.float32, device=device
        )
        rotations[:, 0] = 1.0
        opacities = inverse_sigmoid(
            torch.full(
                (points_world.shape[0], 1),
                self.params.initial_opacity,
                dtype=torch.float32,
                device=device,
            )
        )
        gaussians.extend_from_pcd(
            points_world,
            features,
            scales,
            rotations,
            opacities,
            kf_id=int(frame_idx),
            densified_once=True,
        )
        added = int(_gaussian_coordinate_storage(gaussians).shape[0]) - before
        source_frame = int(getattr(source_viewpoint, "uid", -1))
        from main.mapping.gaussian_map_growth_diagnostics import record_map_growth
        record_map_growth(self, gaussians, 'flow', added=added)
        Log(
            "Optical-flow densification: "
            f"source={source_frame}, frame={frame_idx}, "
            f"gap={self.params.flow_reference_keyframe_gap}, "
            f"points={before}->{before + added}, "
            f"added={added}, candidates={int(result.stats.get('candidates', 0))}, "
            f"fb={int(result.stats.get('fb_consistent', 0))}, "
            f"depth={int(result.stats.get('cheirality_depth', 0))}, "
            f"parallax={int(result.stats.get('parallax', 0))}, "
            f"reprojection={int(result.stats.get('reprojection', 0))}, "
            f"lidar={int(result.stats.get('lidar_consistent', 0))}, "
            f"voxel={int(result.stats.get('map_unique', 0))}, "
            "clone_split_eligible=false",
            tag="Mapping",
        )
        return added

    def choose_viewpoints(
        self, viewpoints: Dict[int, Any], candidate_ids: Iterable[int], steps: int,
        apply_history_window: bool = True,
    ) -> List[Any]:
        valid_ids = [int(i) for i in candidate_ids if int(i) in viewpoints]
        if (self.params.use_nonkeyframe_mapping
                and getattr(self.params, "nonkeyframe_sampling_policy", "uniform") == "coverage"):
            from main.mapping.nonkeyframe_training_coverage import choose_coverage_viewpoint_ids
            selected_ids = choose_coverage_viewpoint_ids(
                self, viewpoints, valid_ids, steps, apply_history_window)
            return [viewpoints[frame_idx] for frame_idx in selected_ids]
        selected_ids = choose_mapping_viewpoint_ids(
            valid_ids,
            steps,
            self.params.max_train_keyframes,
            self.params.force_recent_mapping,
            self.params.mapping_recent_keyframes,
            self.params.mapping_recent_iterations,
            self.rng,
            use_history_window=(apply_history_window and self.params.use_history_window),
            history_window_keyframes=self.params.history_window_keyframes,
            nonkeyframe_ids=[
                uid for uid in valid_ids
                if getattr(viewpoints[uid], "is_mapping_nonkeyframe", False)
            ],
            nonkeyframe_sample_count=(
                self.params.nonkeyframe_sample_count
                if self.params.use_nonkeyframe_mapping else 0
            ),
        )
        return [viewpoints[frame_idx] for frame_idx in selected_ids]

    @staticmethod
    def _point_optimizers(gaussians: Any):
        optimizers = []
        xyz_optimizer = getattr(gaussians, "xyz_optimizer", None)
        if xyz_optimizer is not None:
            optimizers.append(xyz_optimizer)
        optimizer = getattr(gaussians, "optimizer", None)
        if optimizer is not None:
            optimizers.append(optimizer)
        return optimizers

    @classmethod
    def _zero_point_grads(cls, gaussians: Any):
        for optimizer in cls._point_optimizers(gaussians):
            optimizer.zero_grad(set_to_none=True)

    @staticmethod
    def _merge_active_mask(
        base_mask: torch.Tensor, result: Optional[LidarConstraintResult]
    ) -> torch.Tensor:
        if result is None or result.active_mask is None:
            return base_mask
        if result.active_mask.numel() != base_mask.numel():
            return base_mask
        return torch.logical_or(
            base_mask.bool(),
            result.active_mask.to(device=base_mask.device, dtype=torch.bool),
        )

    def _constraint_viewpoint(
        self,
        selected_viewpoint: Any,
        viewpoints: Dict[int, Any],
        current_window: Optional[Iterable[int]],
        use_random_viewpoints: bool,
        iteration=None,
    ):
        if use_random_viewpoints or not current_window:
            return selected_viewpoint
        current_ids = [
            int(frame_idx)
            for frame_idx in current_window
            if int(frame_idx) in viewpoints
            and getattr(viewpoints[int(frame_idx)], "lidar_depth", None) is not None
        ]
        if not current_ids:
            return None
        selected_uid = int(getattr(selected_viewpoint, "uid", -1))
        if selected_uid in current_ids:
            return selected_viewpoint
        return viewpoints[current_ids[(self.iteration if iteration is None else iteration) % len(current_ids)]]

    def _run_separate_lidar_step(
        self,
        gaussians: Any,
        result: Optional[LidarConstraintResult],
        weight: float,
        learning_rate_scales: Dict[str, float],
        post_step_geometry_callback: Optional[Callable[[str], Any]] = None,
        stage: str = "lidar",
    ) -> bool:
        if result is None or result.active_mask is None:
            return False
        weighted_loss = float(weight) * result.loss
        if (
            not torch.isfinite(weighted_loss)
            or float(weighted_loss.detach().item()) <= 0.0
        ):
            return False
        optimizers = self._point_optimizers(gaussians)
        if not optimizers:
            return False

        self._zero_point_grads(gaussians)
        saved_lrs = []
        for optimizer in optimizers:
            for group in optimizer.param_groups:
                old_lr = float(group.get("lr", 0.0))
                saved_lrs.append((group, old_lr))
                group["lr"] = old_lr * float(
                    learning_rate_scales.get(group.get("name", ""), 0.0)
                )
        try:
            weighted_loss.backward()
            if hasattr(gaussians, "freeze_lidar_nonvisible_fill_geometry_grads"):
                gaussians.freeze_lidar_nonvisible_fill_geometry_grads()
            gaussians.set_optimizer_visibility(
                result.active_mask,
                num_rows=int(_gaussian_coordinate_storage(gaussians).shape[0]),
            )
            for optimizer in optimizers:
                optimizer.step()
            if post_step_geometry_callback is not None:
                post_step_geometry_callback(stage)
        finally:
            self._zero_point_grads(gaussians)
            gaussians.clear_optimizer_visibility()
            for group, old_lr in saved_lrs:
                group["lr"] = old_lr
        return True

    def _mapping_frequency_hit(self, config_name: str, default: int, iteration=None) -> bool:
        every = max(
            1,
            int(
                self.config.get("Training", {}).get(config_name, default)
            ),
        )
        return (self.iteration if iteration is None else iteration) % every == 0

    def _run_surface_plane_step(self, gaussians, viewpoint, current_window,
                                initialized=True, post_step_geometry_callback=None):
        """Independent, visibility-restricted xyz step after stochastic solid."""
        cfg = self.config.get('Training', {})
        if not cfg.get('use_lio_gaussian_consistency', False):
            return None
        result = self.lidar_constraints.surface_plane_loss(
            gaussians, viewpoint, current_window, initialized=initialized)
        updated = False
        if result.active_mask is not None:
            optimizers = self._point_optimizers(gaussians)
            # Ordinary Adam advances inactive xyz moments even for zero row
            # gradients. Do not let an optional geometry step move those rows.
            if not optimizers or any(not hasattr(opt, 'set_visibility') for opt in optimizers):
                result.stats['surface_plane_skip'] = 'requires_sparse_optimizer'
            else:
                updated = self._run_separate_lidar_step(gaussians, result,
                    float(cfg.get('lio_gaussian_surface_weight', 1.)),
                    {'xyz': float(cfg.get('lio_gaussian_surface_xyz_lr_scale', 1.))},
                    post_step_geometry_callback=post_step_geometry_callback,
                    stage='lidar_surface_plane')
                self.lidar_constraints.surface_plane_after_step(gaussians, result, viewpoint)
        self.lidar_constraints.report_surface_plane_step(result, viewpoint, self.iteration, updated)
        return result

    def _initial_stochastic_frequency_hit(self, local_step: int) -> bool:
        training_cfg = self.config.get("Training", {})
        every = max(
            1, int(training_cfg.get("lidar_stochastic_init_step_every", 5))
        )
        return (
            bool(training_cfg.get("lidar_stochastic_init_step", True))
            and local_step % every == 0
        )

    def _lidar_step_views(self, viewpoint, viewpoints, current_window, local_step, initialization, iteration=None):
        """Select once before paging; losses must use these same cameras."""
        training_cfg = self.config.get("Training", {})
        run_free_space = (
            not initialization
            and bool(
                training_cfg.get("use_lidar_ray_free_space_loss", False)
            )
            and self._mapping_frequency_hit(
                "lidar_ray_free_space_mapping_step_every", 1, iteration
            )
        )
        # The surface constraint shares this existing view/cadence and paging
        # population, while retaining the stochastic opacity/scale step.
        run_stochastic = bool(
            training_cfg.get("use_lidar_stochastic_solid_loss", False)
            or training_cfg.get('use_lio_gaussian_consistency', False)
        ) and (
            self._initial_stochastic_frequency_hit(local_step)
            if initialization
            else self._mapping_frequency_hit(
                "lidar_stochastic_mapping_step_every", 1, iteration
            )
        )
        free_viewpoint = None
        if run_free_space:
            free_viewpoint = self._constraint_viewpoint(
                viewpoint,
                viewpoints,
                current_window,
                bool(
                    training_cfg.get(
                        "lidar_ray_free_space_use_random_viewpoints", False
                    )
                ),
                iteration=iteration,
            )
        stochastic_viewpoint = None
        if run_stochastic:
            stochastic_viewpoint = self._constraint_viewpoint(
                viewpoint,
                viewpoints,
                current_window,
                bool(
                    training_cfg.get(
                        "lidar_stochastic_use_random_viewpoints", False
                    )
                ),
                iteration=iteration,
            )

        return free_viewpoint, stochastic_viewpoint

    def _local_batch_rows(self, gaussians, selected, start, viewpoints, current_window,
                          initialization, index, inserted_views, allow_densification,
                          nonkeyframe_insert_callback, chunk_prepare_callback):
        """Plan a conservative union without reordering training or random draws."""
        cfg = self.config.get("Training", {})
        size = max(1, int(cfg.get("mapping_local_batch_steps", 1)))
        if chunk_prepare_callback is not None:
            size = 1  # Residency changes must see the complete resident model.
        stop = min(len(selected), start + size)
        params = self.clone_split.params
        if allow_densification and params.use_clone_split:
            until_split = params.clone_split_every_iterations - self.iteration % params.clone_split_every_iterations
            if self.iteration % params.clone_split_every_iterations == 0:
                until_split = 0
            stop = min(stop, start + until_split + 1)
        count = len(_gaussian_coordinate_storage(gaussians))
        ratio_limit = float(cfg.get("mapping_local_batch_max_ratio", 0.5))
        block_mode = bool(cfg.get("mapping_local_block_candidates", False))
        union, end, seen = None, start, set()
        for offset in range(start, stop):
            view = selected[offset]
            if (offset > start and allow_densification and nonkeyframe_insert_callback is not None
                    and getattr(view, "is_mapping_nonkeyframe", False)
                    and int(view.uid) not in inserted_views):
                break
            free, stochastic = self._lidar_step_views(
                view, viewpoints, current_window, offset, initialization,
                iteration=self.iteration + offset - start)
            key = (id(view), id(free), id(stochastic))
            if key not in seen:
                rows = select_training_rows(gaussians, view, cfg, free, stochastic,
                                            current_window=current_window, index=index, return_blocks=block_mode)
                # Preserve the empty-view fallback of the single-step path.
                if not len(rows):
                    rows = torch.arange(len(index.low) if block_mode else count, device=_gaussian_coordinate_storage(gaussians).device)
                candidate = rows if union is None else torch.unique(torch.cat((union, rows)), sorted=True)
                candidate_count = min(count, len(candidate) * index.block_size) if block_mode else len(candidate)
                if offset > start and candidate_count > count * ratio_limit:
                    break
                union = candidate
                seen.add(key)
            end = offset + 1
        # Union block IDs, not hundreds of thousands of individual row IDs.
        return (index.expand_blocks(union) if block_mode else union), end

    def _mapping_loss(self, package, viewpoint, compute_quality_stats=None,
                      training_observation=False, semantic_sky_training=False,
                      monocular_depth_training=False):
        # Only rendered online training observations advance this counter.
        # Read-only probes, initialization and final refinement do not sample.
        depth_diagnostics_due = False
        if (training_observation
                and getattr(self.params, "use_training_quality_filter", False)
                and getattr(self.params, "use_training_depth_diagnostics", False)
                and self.params.optimize_depth):
            self._training_depth_diagnostic_observations = (
                getattr(self, "_training_depth_diagnostic_observations", 0) + 1
            )
            interval = max(1, int(self.params.training_depth_diagnostic_every))
            depth_diagnostics_due = (
                (self._training_depth_diagnostic_observations - 1) % interval == 0
            )
        stats_kwargs = {}
        if self.config.get("Training", {}).get("use_mapping_batched_loss_stats", False):
            stats_kwargs["batch_stats_readback"] = True
        from main.depth.monocular_static_depth import dense_depth_enabled

        semantic_options = getattr(self, "_semantic_sky_options", None)
        if dense_depth_enabled(self.config) or semantic_options is not None:
            sky_mask = getattr(viewpoint, "semantic_sky_mask", None)
            if sky_mask is None:
                raise ValueError(f"Missing semantic sky mask for mapping frame {viewpoint.uid}")
            stats_kwargs["semantic_sky_mask"] = sky_mask
        if semantic_sky_training:
            stats_kwargs["semantic_sky_options"] = semantic_options
            stats_kwargs["semantic_sky_diagnostics"] = getattr(self, "_semantic_sky_steps", 0) % 128 == 0
        rgb_only = (not getattr(self.params, "use_training_ssim", True)
                    or (getattr(self.params, "nonkeyframe_loss_mode", "inherit") == "rgb"
                        and bool(getattr(viewpoint, "is_mapping_nonkeyframe", False))))
        if rgb_only:
            stats_kwargs["compute_ssim"] = False
        loss, stats = mapping_loss(
            package["render"],
            package["depth"],
            package["render_alpha"],
            viewpoint,
            lambda_dssim=0.0 if rgb_only else self.params.lambda_dssim,
            use_masked_rgb_mse=True if rgb_only else self.params.use_masked_rgb_mse,
            lambda_rgb_l2=self.params.lambda_rgb_l2,
            optimize_depth=self.params.optimize_depth,
            lambda_depth=self.params.lambda_depth,
            masked_training=self.params.masked_training,
            apply_exposure=self.params.apply_exposure,
            use_reconstruction_mask=self.params.use_reconstruction_mask,
            mapping_use_grad_mask=self.params.mapping_use_grad_mask,
            rgb_boundary_threshold=float(
                self.config.get("Training", {}).get(
                    "rgb_boundary_threshold", 0.01
                )
            ),
            no_depth_mode=str(
                self.config.get("Training", {}).get(
                    "no_depth_mask_mode", "sky_like"
                )
            ),
            far_depth_max=self.params.far_depth_max,
            use_rendered_far_mask=self.params.use_rendered_far_mask,
            invalid_region_alpha_weight=(
                self.params.invalid_region_alpha_weight
            ),
            sky_free_space_weight=(0.0 if semantic_options is not None
                                   else getattr(self.params, "sky_free_space_weight", 0.0)),
            sky_free_space_target_transmittance=getattr(
                self.params, "sky_free_space_target_transmittance", 0.99),
            compute_quality_stats=(bool(getattr(self.params, "use_training_quality_filter", False))
                                   if compute_quality_stats is None else bool(compute_quality_stats)),
            compute_depth_diagnostics=depth_diagnostics_due,
            depth_outlier_abs_threshold=getattr(
                self.params, "training_depth_outlier_abs_threshold", 0.3),
            depth_outlier_rel_threshold=getattr(
                self.params, "training_depth_outlier_rel_threshold", 0.1),
            **stats_kwargs,
        )
        if ("sky_free_space_rays" in stats and torch.is_grad_enabled()
                and (self.iteration == 1 or self.iteration % 256 == 0)):
            Log("SkyFreeSpace " + json.dumps(dict(
                frame=int(viewpoint.uid), iteration=int(self.iteration),
                rays=stats["sky_free_space_rays"], mean_alpha=stats["sky_free_space_mean_alpha"],
                loss=stats["sky_free_space_loss"], weight=self.params.sky_free_space_weight,
            )), tag="Mapping")
        # Do not retain nested diagnostic records in optimizer/controller stats.
        depth_diagnostics = stats.pop("quality_depth_diagnostics", None)
        if depth_diagnostics is not None:
            from main.mapping.depth_diagnostics import emit_depth_diagnostics

            depth_diagnostics.update(
                uid=int(viewpoint.uid), iteration=int(self.iteration),
                observation=self._training_depth_diagnostic_observations,
                sample_every=int(self.params.training_depth_diagnostic_every),
                is_keyframe=not bool(getattr(viewpoint, "is_mapping_nonkeyframe", False)),
                phase="pre_update",
                finite_reconstruction_loss=bool(torch.isfinite(loss.detach()).all().item()),
                quality_rgb_mse=stats.get("quality_rgb_mse"),
                quality_coverage=stats.get("quality_coverage"),
                quality_depth_l1=stats.get("quality_depth_l1"),
                thresholds={
                    "rgb_mse": self.params.quality_rgb_mse_threshold,
                    "coverage": self.params.quality_min_coverage,
                    "depth_l1_m": self.params.quality_depth_l1_threshold,
                    "depth_invalid_fraction": self.params.quality_max_depth_invalid_fraction,
                    "min_depth_pixels": self.params.quality_min_depth_pixels,
                },
            )
            emit_depth_diagnostics(depth_diagnostics)
        if monocular_depth_training and getattr(viewpoint, "monocular_depth_indices", None) is not None:
            from main.depth.monocular_render_depth import monocular_render_depth_loss

            depth_loss, valid_count = monocular_render_depth_loss(package, viewpoint)
            loss = loss + self._monocular_depth_weight * depth_loss
            updates = getattr(self, "_monocular_depth_updates", 0) + 1
            self._monocular_depth_updates = updates
            if updates == 1 or updates % 256 == 0:
                Log("MonocularRenderDepth " + json.dumps(dict(
                    frame=int(viewpoint.uid), updates=updates,
                    targets=int(viewpoint.monocular_depth_indices.numel()),
                    valid=int(valid_count.item()), loss=float(depth_loss.detach().item()),
                    weight=self._monocular_depth_weight)), tag="Mapping")
        if "_dynamic_training_loss" in package:
            loss = loss + package["_dynamic_training_loss"]
            stats.update(package.get("_dynamic_training_stats", {}))
        return loss, stats

    def _record_semantic_sky_step(self, view, stats):
        self._semantic_sky_steps = getattr(self, "_semantic_sky_steps", 0) + 1
        if "semantic_sky_rays" not in stats:
            return
        values = {name: value for name, value in stats.items() if name.startswith("semantic_")}
        print("SemanticSkyFreeSpace " + json.dumps(dict(
            frame=int(view.uid), iteration=int(self.iteration), steps=self._semantic_sky_steps,
            is_nonkeyframe=bool(getattr(view, "is_mapping_nonkeyframe", False)), **values,
        ), separators=(",", ":")), flush=True)

    @torch.no_grad()
    def evaluate_view_quality(self, gaussians, viewpoint, pipeline_params, force_quality_stats=False):
        """Probe a prepared view without optimizer updates or random sampling."""
        from main.dynamic.dynamic_training import render_with_dynamic_state

        background = torch.full(
            (3,), 1.0 if self.params.white_background else 0.0,
            dtype=_gaussian_coordinate_storage(gaussians).dtype, device=_gaussian_coordinate_storage(gaussians).device,
        )
        package = render_with_dynamic_state(
            render, viewpoint, gaussians, pipeline_params, background, self.config,
        )
        if package is None:
            return {}
        if force_quality_stats:
            _, stats = self._mapping_loss(package, viewpoint, compute_quality_stats=True)
        else:
            _, stats = self._mapping_loss(package, viewpoint)
        return stats

    def _mapping_densify(self, gaussians, visibility, current_window, allow_densification,
                         viewpoint=None):
        from contextlib import nullcontext
        from main.dynamic.dynamic_training import dynamic_render_context

        pose_context = (dynamic_render_context(gaussians, viewpoint, self.config)
                        if (viewpoint is not None and not self.params.clone_split_static_only)
                        else nullcontext())
        with stage(self, "densify"), pose_context:
            densify_stats = (
                self.clone_split.maybe_densify(gaussians, self.iteration)
                if allow_densification
                else {}
            )
        if densify_stats.get("clone", 0.0) + densify_stats.get("split", 0.0) > 0:
            from main.mapping.gaussian_map_growth_diagnostics import record_map_growth
            record_map_growth(self, gaussians, 'clone_split',
                              added=int(densify_stats['children']), removed=int(densify_stats['split']))
            with stage(self, "visibility_remap"):
                invalidate_history_visibility(visibility, current_window or ())
                if self.config.get("Training", {}).get("use_visibility_remap_index_cache", False):
                    self._last_remap_index_transfers = remap_visibility_masks(
                        visibility, self.clone_split._last_keep_mask,
                        self.clone_split._last_child_sources,
                    )
                else:
                    for frame_idx, old_visibility in list(visibility.items()):
                        if old_visibility is None:
                            visibility.pop(frame_idx, None)
                            continue
                        transformed = self.clone_split.transform_visibility(
                            old_visibility
                        )
                        if transformed.numel() != _gaussian_coordinate_storage(gaussians).shape[0]:
                            visibility.pop(frame_idx, None)
                        else:
                            visibility[frame_idx] = transformed
            Log(
                "One-shot clone/split: "
                f"iteration={self.iteration}, "
                f"points={int(densify_stats['before'])}->"
                f"{int(densify_stats['after'])}, "
                f"cloned={int(densify_stats['clone'])}, "
                f"split={int(densify_stats['split'])}, "
                f"children={int(densify_stats['children'])}",
                tag="Mapping",
            )

    @timed_stage("train")
    def optimize(
        self,
        gaussians: Any,
        viewpoints: Dict[int, Any],
        candidate_ids: Iterable[int],
        pipeline_params: Any,
        steps: int,
        visibility: Dict[int, torch.Tensor],
        current_window: Optional[Iterable[int]] = None,
        initialized: bool = True,
        initialization: bool = False,
        post_step_geometry_callback: Optional[Callable[[str], Any]] = None,
        allow_densification: bool = True,
        viewpoint_prepare_callback: Optional[Callable[[Any], None]] = None,
        visibility_store_callback: Optional[
            Callable[[int, torch.Tensor], Optional[torch.Tensor]]
        ] = None,
        chunk_prepare_callback=None,
        apply_history_window: bool = True,
        nonkeyframe_insert_callback: Optional[Callable[[Any], int]] = None,
        quality_observer: Optional[Callable[[int, dict], None]] = None,
        view_plan=None,
    ) -> int:
        from main.dynamic.dynamic_training import (render_with_dynamic_state,
            dynamic_optimizer_scope, zero_dynamic_residual_grads, step_dynamic_residual)
        from main.mapping.nonkeyframe_training_coverage import record_mapping_success, finish_coverage_round

        # RGB candidates are not the only camera source: free-space/stochastic
        # constraints can choose independently from current_window. Restrict
        # the entire local dictionary before full/packed/indexed dispatch.
        from main.lio.lio_mapping_guard import filter_inputs, enabled
        viewpoints, candidate_ids, current_window = filter_inputs(
            self, viewpoints, candidate_ids, current_window,
            initialization=initialization, stage='mapper_training')
        explicit_ids = None
        if view_plan is not None:
            from main.dynamic.dynamic_mapping import validate_dynamic_view_plan
            candidate_ids = list(candidate_ids)
            explicit_ids = validate_dynamic_view_plan(viewpoints, candidate_ids, steps, view_plan, self.config)
        if enabled(self.config) and not candidate_ids:
            return 0
        from main.mapping.gaussian_sh_schedule import prepare_round, record_step
        online_mapping = apply_history_window or quality_observer is not None
        prepare_round(self, gaussians, initialization=initialization,
                      online=online_mapping, steps=steps)
        semantic_sky_training = (getattr(self, "_semantic_sky_options", None) is not None
                                 and online_mapping and initialized and not initialization)
        training_kwargs = {"semantic_sky_training": True} if semantic_sky_training else {}
        if (getattr(self, "_monocular_depth_weight", 0.0) > 0
                and online_mapping and initialized and not initialization):
            training_kwargs["monocular_depth_training"] = True
        if (self.config.get("Training", {}).get("use_mapping_local_training", False)
                and self.config.get("Training", {}).get("mapping_local_implementation", "packed") == "indexed"):
            from main.mapping.gaussian_indexed_training import optimize_indexed
            return optimize_indexed(self, gaussians, viewpoints, candidate_ids, pipeline_params,
                steps, visibility, current_window=current_window, initialized=initialized,
                initialization=initialization, post_step_geometry_callback=post_step_geometry_callback,
                allow_densification=allow_densification, viewpoint_prepare_callback=viewpoint_prepare_callback,
                visibility_store_callback=visibility_store_callback, chunk_prepare_callback=chunk_prepare_callback,
                apply_history_window=apply_history_window, nonkeyframe_insert_callback=nonkeyframe_insert_callback,
                quality_observer=quality_observer,
                **training_kwargs,
                **({'view_plan': view_plan} if view_plan is not None else {}))
        selected = ([viewpoints[uid] for uid in explicit_ids] if explicit_ids is not None else
            self.choose_viewpoints(viewpoints, candidate_ids, int(steps), apply_history_window))
        if not selected or (_gaussian_coordinate_storage(gaussians).shape[0] == 0 and chunk_prepare_callback is None):
            return 0
        visible_total = 0
        last_stats: Dict[str, float] = {}
        training_cfg = self.config.get("Training", {})
        inserted_views = set()
        timing_sync = bool(training_cfg.get("mapping_timing_sync", False)) and gaussians.get_xyz.is_cuda
        if timing_sync:
            torch.cuda.synchronize(_gaussian_coordinate_storage(gaussians).device)
        round_started = time.perf_counter()
        local_requested = bool(training_cfg.get("use_mapping_local_training", False))
        minimum_points = max(0, int(training_cfg.get("mapping_local_min_points", 0)))
        local_enabled = local_requested and len(_gaussian_coordinate_storage(gaussians)) >= minimum_points
        local_index = LocalTrainingIndex(training_cfg) if local_enabled else None
        point_counts, resident_counts = [], []
        skipped_masks = 0
        batch_end = 0
        with LocalTrainingSession(gaussians, local_index, self) as session, dynamic_optimizer_scope(gaussians):
            for local_step, viewpoint in enumerate(selected):
                if session.active and local_step >= batch_end:
                    session.finish()
                if viewpoint_prepare_callback is not None:
                    viewpoint_prepare_callback(viewpoint)
                self.iteration += 1
                free_viewpoint, stochastic_viewpoint = self._lidar_step_views(
                    viewpoint, viewpoints, current_window, local_step, initialization
                )
                if chunk_prepare_callback is not None:
                    chunk_prepare_callback(
                        viewpoint, selected[local_step + 1:local_step + 2],
                        constraint_views=(() if free_viewpoint is None else (free_viewpoint,)),
                        stochastic_views=(() if stochastic_viewpoint is None else (stochastic_viewpoint,)),
                    )
                if (
                    allow_densification
                    and nonkeyframe_insert_callback is not None
                    and getattr(viewpoint, "is_mapping_nonkeyframe", False)
                    and int(viewpoint.uid) not in inserted_views
                ):
                    session.finish()
                    before_insert = len(_gaussian_coordinate_storage(gaussians))
                    nonkeyframe_insert_callback(viewpoint)
                    if local_index is not None:
                        with stage(self, "local_index_update"):
                            local_index.appended(gaussians, before_insert)
                    inserted_views.add(int(viewpoint.uid))
                if _gaussian_coordinate_storage(gaussians).shape[0] == 0:
                    self.iteration -= 1
                    continue
                if local_enabled:
                    if not session.active:
                        with stage(self, "local_select"):
                            local_rows, batch_end = self._local_batch_rows(
                                gaussians, selected, local_step, viewpoints, current_window,
                                initialization, local_index, inserted_views, allow_densification,
                                nonkeyframe_insert_callback, chunk_prepare_callback)
                        if allow_densification:
                            self.clone_split._ensure_state(gaussians)
                        session.start(local_rows)
                    else:
                        session.reused_steps += 1
                    resident_count, local_rows = session.count, session.rows
                else:
                    resident_count, local_rows = len(_gaussian_coordinate_storage(gaussians)), None
                point_counts.append(resident_count if local_rows is None else len(local_rows))
                resident_counts.append(resident_count)
                exposure_optimizer = None
                if self.params.apply_exposure:
                    exposure_optimizer = self.exposure_optimizers.get(
                        int(viewpoint.uid)
                    )
                    if exposure_optimizer is None:
                        exposure_optimizer = torch.optim.Adam(
                            [viewpoint.exposure_a, viewpoint.exposure_b],
                            lr=self.params.exposure_lr,
                        )
                        self.exposure_optimizers[int(viewpoint.uid)] = (
                            exposure_optimizer
                        )
                zero_dynamic_residual_grads(gaussians)
                with stage(self, "train_render"):
                    package = render_with_dynamic_state(
                        render, viewpoint, gaussians, pipeline_params,
                        self._background(_gaussian_coordinate_storage(gaussians)), self.config, training=True,
                    )
                if package is None:
                    if quality_observer is not None:
                        # Failed observations invalidate earlier good evidence;
                        # a reason without metrics cannot earn training credit.
                        quality_observer(int(viewpoint.uid), {
                            "quality_failure_reason": "render_failed",
                        })
                    continue
                visible = package["visibility_filter"]
                with stage(self, "train_loss"):
                    loss, last_stats = self._mapping_loss(
                        package, viewpoint, training_observation=quality_observer is not None,
                        **training_kwargs)

                free_result = None
                stochastic_result = None
                optimizer_visibility = visible.bool()

                free_separate = bool(
                    training_cfg.get("lidar_ray_free_space_separate_step", True)
                )
                stochastic_separate = bool(
                    training_cfg.get("lidar_stochastic_separate_step", True)
                )
                if free_viewpoint is not None and not free_separate:
                    with stage(self, "train_lidar"):
                        free_result = self.lidar_constraints.free_space_loss(
                            gaussians, free_viewpoint, current_window
                        )
                        loss = loss + float(
                            training_cfg.get("lidar_ray_free_space_weight", 0.005)
                        ) * free_result.loss
                        optimizer_visibility = self._merge_active_mask(
                            optimizer_visibility, free_result
                        )
                        last_stats.update(free_result.stats)
                if stochastic_viewpoint is not None and not stochastic_separate:
                    with stage(self, "train_lidar"):
                        stochastic_result = self.lidar_constraints.stochastic_solid_loss(
                            gaussians,
                            stochastic_viewpoint,
                            current_window,
                            initialized=initialized,
                        )
                        loss = loss + float(
                            training_cfg.get("lidar_stochastic_weight", 0.05)
                        ) * stochastic_result.loss
                        optimizer_visibility = self._merge_active_mask(
                            optimizer_visibility, stochastic_result
                        )
                        last_stats.update(stochastic_result.stats)
                if not torch.isfinite(loss):
                    Log(
                        f"Skipping non-finite mapping loss at frame {viewpoint.uid}",
                        tag="Mapping",
                    )
                    self._zero_point_grads(gaussians)
                    zero_dynamic_residual_grads(gaussians)
                    if exposure_optimizer is not None:
                        exposure_optimizer.zero_grad(set_to_none=True)
                    if quality_observer is not None:
                        quality_observer(int(viewpoint.uid), {
                            "quality_failure_reason": "nonfinite_loss",
                        })
                    continue
                with stage(self, "train_backward"):
                    loss.backward()
                if allow_densification:
                    self.clone_split.accumulate(
                        gaussians,
                        package.get("viewspace_points", None),
                        visible,
                    )
                gaussians.set_optimizer_visibility(
                    optimizer_visibility, num_rows=int(_gaussian_coordinate_storage(gaussians).shape[0])
                )
                with stage(self, "train_optimizer"):
                    gaussians.optimizer.step()
                    if getattr(gaussians, "xyz_optimizer", None) is not None:
                        gaussians.xyz_optimizer.step()
                    step_dynamic_residual(gaussians)
                if post_step_geometry_callback is not None:
                    post_step_geometry_callback("mapping")
                gaussians.optimizer.zero_grad(set_to_none=True)
                if getattr(gaussians, "xyz_optimizer", None) is not None:
                    gaussians.xyz_optimizer.zero_grad(set_to_none=True)
                if exposure_optimizer is not None:
                    exposure_optimizer.step()
                    exposure_optimizer.zero_grad(set_to_none=True)
                gaussians.clear_optimizer_visibility()
                record_step(self, gaussians, last_stats)
                if semantic_sky_training:
                    self._record_semantic_sky_step(viewpoint, last_stats)
                record_mapping_success(self, viewpoint, last_stats)
                if quality_observer is not None:
                    quality_observer(int(viewpoint.uid), dict(last_stats))

                if free_viewpoint is not None and free_separate:
                    with stage(self, "train_lidar"):
                        free_result = self.lidar_constraints.free_space_loss(
                            gaussians, free_viewpoint, current_window
                        )
                        if self._run_separate_lidar_step(
                            gaussians,
                            free_result,
                            float(
                                training_cfg.get(
                                    "lidar_ray_free_space_weight", 0.005
                                )
                            ),
                            {
                                "opacity": float(
                                    training_cfg.get(
                                        "lidar_ray_free_space_opacity_lr_scale", 1.0
                                    )
                                )
                            },
                            post_step_geometry_callback=post_step_geometry_callback,
                            stage="lidar_free_space",
                        ):
                            last_stats.update(free_result.stats)
                if stochastic_viewpoint is not None and stochastic_separate:
                    with stage(self, "train_lidar"):
                        stochastic_result = self.lidar_constraints.stochastic_solid_loss(
                            gaussians,
                            stochastic_viewpoint,
                            current_window,
                            initialized=initialized,
                        )
                        if self._run_separate_lidar_step(
                            gaussians,
                            stochastic_result,
                            float(training_cfg.get("lidar_stochastic_weight", 0.05)),
                            {
                                "xyz": float(
                                    training_cfg.get(
                                        "lidar_stochastic_xyz_lr_scale", 0.05
                                    )
                                ),
                                "opacity": float(
                                    training_cfg.get(
                                        "lidar_stochastic_opacity_lr_scale", 0.2
                                    )
                                ),
                                "scaling": float(
                                    training_cfg.get(
                                        "lidar_stochastic_scale_lr_scale", 0.05
                                    )
                                ),
                            },
                            post_step_geometry_callback=post_step_geometry_callback,
                            stage="lidar_stochastic_solid",
                        ):
                            last_stats.update(stochastic_result.stats)
                if (stochastic_viewpoint is not None
                        and training_cfg.get('use_lio_gaussian_consistency', False)):
                    with stage(self, 'train_lidar_surface'):
                        surface_result = self._run_surface_plane_step(
                            gaussians, stochastic_viewpoint, current_window,
                            initialized=initialized,
                            post_step_geometry_callback=post_step_geometry_callback)
                        last_stats.update(surface_result.stats)
                with stage(self, "visibility_store"):
                    uid = int(viewpoint.uid)
                    if (isinstance(visibility, OnDemandVisibility)
                            and training_cfg.get("mapping_skip_history_visibility", True)
                            and uid not in (current_window or ())):
                        # No consumer needs this mask now. Do not allocate N rows,
                        # clone them or send them to CPU just to invalidate them.
                        visibility.pop(uid, None)
                        visibility.stale.add(uid)
                        skipped_masks += 1
                    else:
                        stored_visibility = expand_visibility(visible.detach(), local_rows, resident_count)
                        if visibility_store_callback is not None:
                            stored_visibility = visibility_store_callback(uid, stored_visibility)
                        else:
                            stored_visibility = stored_visibility.clone()
                        if stored_visibility is None:
                            visibility.pop(uid, None)
                        else:
                            visibility[uid] = stored_visibility
                densify_due = (allow_densification and self.clone_split.params.use_clone_split
                               and self.iteration % self.clone_split.params.clone_split_every_iterations == 0)
                if densify_due or local_step + 1 >= batch_end:
                    session.finish()
                self._mapping_densify(gaussians, visibility, current_window, allow_densification,
                                      viewpoint=viewpoint)
                visible_total += int(visible.sum().item())
        if timing_sync:
            torch.cuda.synchronize(_gaussian_coordinate_storage(gaussians).device)
        self.last_mapping_profile = dict(
            steps=len(point_counts), local=int(local_enabled),
            local_requested=int(local_requested), local_min_points=minimum_points,
            resident_points=max(resident_counts, default=0),
            train_points_mean=sum(point_counts) / max(1, len(point_counts)),
            train_points_max=max(point_counts, default=0),
            active_ratio=sum(point_counts) / max(1, sum(resident_counts)),
            history_masks_skipped=skipped_masks,
            local_index_rebuilds=(local_index.rebuilds if local_index is not None else 0),
            local_index_updates=(local_index.updates if local_index is not None else 0),
            local_append_updates=(local_index.append_updates if local_index is not None else 0),
            local_batches=session.batches, local_reused_steps=session.reused_steps,
            timing_mode=("completed" if timing_sync else "host"),
            wall_ms=(time.perf_counter() - round_started) * 1000,
        )
        self.last_stats = last_stats
        finish_coverage_round(self)
        return visible_total // max(1, len(selected))
