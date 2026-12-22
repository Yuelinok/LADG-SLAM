"""LiDAR solid/free-space constraints shared with the Gaussian mapper.

The formulas intentionally follow the legacy MonoGS backend, while keeping the
implementation independent from its mapping loop so it can run on CPU in unit
tests and on the mapping backend's active device in production.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, Optional

import torch

from main.mapping.mapping_diagnostics import span as diagnostic_span, count as diagnostic_count


@dataclass
class LidarConstraintResult:
    loss: torch.Tensor
    active_mask: Optional[torch.Tensor] = None
    stats: Dict[str, float] = field(default_factory=dict)
    global_ids: Optional[torch.Tensor] = None
    local_model: Any = None
    surface_measurement: Any = None


class LidarConstraints:
    def __init__(self, config: dict):
        self.config = config

    @property
    def training(self) -> dict:
        return self.config.get("Training", {}) or {}

    @property
    def dataset(self) -> dict:
        return self.config.get("Dataset", {}) or {}

    @staticmethod
    def _zero(gaussians: Any) -> torch.Tensor:
        return gaussians.get_xyz.sum() * 0.0

    @staticmethod
    def _world_to_camera_points(
        points_world: torch.Tensor, viewpoint: Any
    ) -> torch.Tensor:
        device = points_world.device
        dtype = points_world.dtype
        w2c = torch.eye(4, dtype=dtype, device=device)
        w2c[:3, :3] = viewpoint.R.to(device=device, dtype=dtype)
        w2c[:3, 3] = viewpoint.T.to(device=device, dtype=dtype)
        points_h = torch.cat(
            (
                points_world,
                torch.ones(
                    (points_world.shape[0], 1), dtype=dtype, device=device
                ),
            ),
            dim=1,
        )
        return (w2c @ points_h.T).T[:, :3]

    @staticmethod
    def _depth_tensor(viewpoint: Any, device: torch.device):
        lidar_depth = getattr(viewpoint, "lidar_depth", None)
        if lidar_depth is None:
            return None
        if isinstance(lidar_depth, torch.Tensor):
            lidar_depth = lidar_depth.to(device=device, dtype=torch.float32)
        else:
            lidar_depth = torch.as_tensor(
                lidar_depth, device=device, dtype=torch.float32
            )
        if lidar_depth.ndim == 3:
            lidar_depth = lidar_depth[0]
        if lidar_depth.ndim != 2 or lidar_depth.numel() == 0:
            return None
        return lidar_depth

    @staticmethod
    def _dynamic_image_mask(
        viewpoint: Any, device: torch.device, expected_shape
    ):
        bound_config = getattr(viewpoint, "_dynamic_reconstruction_config", {})
        if bound_config.get("Training", {}).get("use_dynamic_reconstruction_mask", False):
            from main.dynamic.dynamic_masks import reconstruction_dynamic_mask
            dynamic_mask = reconstruction_dynamic_mask(viewpoint, bound_config)
        else:
            dynamic_mask = getattr(viewpoint, "dynamic_image_mask", None)
        if dynamic_mask is None:
            return None
        dynamic_mask = torch.as_tensor(
            dynamic_mask, device=device, dtype=torch.bool
        )
        if dynamic_mask.ndim == 3:
            dynamic_mask = dynamic_mask[0]
        if tuple(dynamic_mask.shape) != tuple(expected_shape):
            return None
        return dynamic_mask

    @staticmethod
    def _apply_static_filter(
        gaussians: Any, mask: torch.Tensor, enabled: bool
    ) -> torch.Tensor:
        if not enabled:
            return mask
        dygs = getattr(gaussians, "dygs", None)
        if dygs is not None and dygs.numel() == mask.numel():
            if dygs.device != mask.device:
                diagnostic_count(lidar_metadata_transfer_bytes=dygs.numel()*dygs.element_size())
            mask = mask & (~dygs.to(device=mask.device, dtype=torch.bool))
        return mask

    @staticmethod
    def _apply_recent_keyframe_filter(
        gaussians: Any,
        mask: torch.Tensor,
        current_window: Optional[Iterable[int]],
        recent_count: int,
    ) -> torch.Tensor:
        if recent_count <= 0 or not current_window:
            return mask
        recent_ids = sorted(
            (int(frame_idx) for frame_idx in current_window), reverse=True
        )[:recent_count]
        if not recent_ids:
            return mask
        keyframe_ids = getattr(gaussians, "unique_kfIDs", None)
        if keyframe_ids is None or keyframe_ids.numel() != mask.numel():
            return mask
        if keyframe_ids.device != mask.device:
            diagnostic_count(lidar_metadata_transfer_bytes=keyframe_ids.numel()*keyframe_ids.element_size())
        return mask & (
            keyframe_ids.to(device=mask.device).view(-1) >= min(recent_ids)
        )

    @staticmethod
    def _sample_indices(indices: torch.Tensor, maximum: int) -> torch.Tensor:
        if maximum > 0 and indices.numel() > maximum:
            order = torch.randperm(indices.numel(), device=indices.device)[:maximum]
            return indices[order]
        return indices

    def surface_plane_loss(
        self, gaussians: Any, viewpoint: Any,
        current_window: Optional[Iterable[int]] = None, indexed_factory=None,
        initialized: bool = True,
    ) -> LidarConstraintResult:
        """Anchor supported Gaussian centers to measured local surfaces.

        This deliberately uses sparse LiDAR *measurements*, not prepared or
        completed depth. Correspondences/PCA are detached; only the selected
        Gaussian xyz receives gradients. Tangential location, opacity, scale,
        rotation and the RGB objective are left to their existing optimizers.
        Unreliable/occlusion-edge neighborhoods are skipped, never replaced by
        a nearest-point attraction. Both local-leaf and ordinary optimizers use
        the exact same support selection and residual.
        """
        cfg = self.training
        if not cfg.get('use_lio_gaussian_consistency', False):
            return LidarConstraintResult(torch.zeros((), requires_grad=True))
        xyz = gaussians.get_xyz
        zero = xyz.detach().new_zeros((), requires_grad=True)
        stats = dict(surface_plane_enabled=1., surface_plane_candidates=0.,
                     surface_plane_supported=0., surface_plane_loss=0.)

        def empty(reason):
            return LidarConstraintResult(zero, stats=dict(stats, surface_plane_skip=reason))

        if not initialized:
            return empty('awaiting_pose_initialization')
        quality = getattr(viewpoint, 'lio_registration_quality', None)
        if not quality or quality.get('frame') != int(viewpoint.uid):
            return empty('missing_current_metric_pose')
        if not quality.get('metric_translation', False):
            return empty('nonmetric_registration_pose')
        if (quality.get('source') == 'validated_raw_pair'
                and not quality.get('consistency_validated', False)):
            return empty('unvalidated_raw_registration_pose')
        import math
        validated_raw = quality.get('source') == 'validated_raw_pair'
        if validated_raw and quality.get('consistency_plane_rmse') is None:
            return empty('missing_validated_plane_quality')
        fitness = float(quality.get('fitness', 0.))
        rmse = float(quality['consistency_plane_rmse'] if validated_raw
                     else quality.get('rmse', float('inf')))
        stats.update(surface_plane_pose_rmse_m=rmse,
                     surface_plane_pose_residual_kind=('validated_raw_plane' if validated_raw
                                                       else quality.get('residual_kind', 'registration')))
        if (not math.isfinite(fitness) or not math.isfinite(rmse)
                or fitness < float(cfg.get('lio_gaussian_surface_min_pose_fitness', .3))
                or rmse > float(cfg.get('lio_gaussian_surface_max_pose_rmse_m', .35))):
            return empty('registration_pose_quality')
        accepted_pose = quality.get('pose')
        if accepted_pose is None:
            return empty('missing_registration_pose')
        with torch.no_grad():
            accepted_pose = torch.as_tensor(accepted_pose, device=xyz.device, dtype=xyz.dtype)
            R = viewpoint.R.detach().to(xyz)
            T = viewpoint.T.detach().to(xyz).reshape(3)
            if accepted_pose.shape != (4, 4) or not torch.isfinite(accepted_pose).all():
                return empty('invalid_registration_pose')
            center = -(R.T @ T)
            translation_change = torch.linalg.vector_norm(center-accepted_pose[:3, 3])
            cosine = ((torch.trace(R.T @ accepted_pose[:3, :3].T)-1.)*.5).clamp(-1., 1.)
            rotation_change = torch.rad2deg(torch.acos(cosine))
            if (translation_change > float(cfg.get('lio_gaussian_surface_max_pose_change_m', .2))
                    or rotation_change > float(cfg.get('lio_gaussian_surface_max_pose_change_deg', 2.))):
                return empty('pose_changed_since_registration')
        # Dataset.read_lidar_depthmap may densify; lidar_depth_raw only changes
        # dynamic filtering and is also densified. Neither name proves that a
        # nonzero pixel is a sensor return. Require the actual sparse setting.
        if str(self.dataset.get('lidar_depth_densify_method', 'inpaint')).lower() != 'none':
            return empty('non_sparse_lidar_depth')
        depth = self._depth_tensor(viewpoint, xyz.device)
        if depth is None or not len(xyz):
            return empty('missing_depth_or_gaussians')
        import numpy as np
        from scipy.spatial import cKDTree

        def option(name, default):
            return cfg.get('lio_gaussian_surface_' + name, default)

        knn = max(3, int(option('knn', 12)))
        minimum = max(3, int(option('min_neighbors', 8)))
        radius = float(option('radius_m', 1.5))
        nearest_limit = float(option('max_distance_m', .75))
        max_residual = float(option('max_residual_m', .4))
        planar_ratio = float(option('planarity_ratio', .03))
        linear_ratio = float(option('min_middle_ratio', .1))
        plane_error = float(option('max_plane_error_m', .08))
        jump_abs, jump_rel = float(option('depth_jump_abs_m', .3)), float(option('depth_jump_rel', .02))
        maximum_support = max(knn, int(option('max_support', 12000)))
        maximum_gaussians = max(1, int(option('max_gaussians', 2048)))
        minimum_support = max(minimum, int(option('min_support', 80)))
        beta = max(1e-6, float(option('huber_beta_m', .1)))
        # Stay inside the existing stochastic z-slab residency selection. The
        # surface step reuses that scheduled view, without another map page-in.
        far_limits = [float(x) for x in (self.dataset.get('lidar_depth_max', 80.),
            cfg.get('lidar_stochastic_max_depth', 80.), option('max_depth_m', 80.))
            if x is not None and float(x) > 0.]
        maximum_depth = min(far_limits) if far_limits else float('inf')
        with torch.no_grad():
            valid_depth = torch.isfinite(depth) & (depth > .1) & (depth < maximum_depth)
            if cfg.get('use_dynamic_reconstruction_mask', False):
                from main.dynamic.dynamic_masks import reconstruction_dynamic_mask
                dynamic_masks = (reconstruction_dynamic_mask(viewpoint, self.config),)
            else:
                dynamic_masks = (getattr(viewpoint, name, None)
                                 for name in ('dynamic_image_mask', 'dynamic_init_image_mask'))
            for mask in dynamic_masks:
                if mask is not None:
                    mask = torch.as_tensor(mask, dtype=torch.bool, device=depth.device).squeeze()
                    if tuple(mask.shape) != tuple(depth.shape):
                        return empty('invalid_dynamic_mask')
                    valid_depth &= ~mask
            measured = torch.where(valid_depth, depth, torch.zeros_like(depth))
            pixels = torch.nonzero(valid_depth, as_tuple=False)
            stats['surface_plane_measured_pixels'] = float(len(pixels))
            if len(pixels) < minimum_support or knn < minimum:
                return empty('insufficient_measured_support')
            # Deterministic bounded work; no extra draws from training RNGs.
            if len(pixels) > maximum_support:
                take = torch.linspace(0, len(pixels)-1, maximum_support,
                                      device=pixels.device).long()
                pixels = pixels[take]
            z = depth[pixels[:, 0], pixels[:, 1]]
            support = torch.stack(((pixels[:, 1]-float(viewpoint.cx))*z/float(viewpoint.fx),
                (pixels[:, 0]-float(viewpoint.cy))*z/float(viewpoint.fy), z), dim=1)
            candidate_mask = torch.isfinite(xyz.detach()).all(dim=1)
            candidate_mask = self._apply_static_filter(gaussians, candidate_mask, True)
            candidate_mask = self._apply_recent_keyframe_filter(gaussians, candidate_mask,
                current_window, int(cfg.get('lidar_stochastic_recent_kf', 5)))
            ids = torch.nonzero(candidate_mask, as_tuple=False).flatten()
            if not len(ids):
                return empty('no_static_candidates')
            camera = self._world_to_camera_points(xyz.detach()[ids], viewpoint)
            safe_z = camera[:, 2].clamp_min(.1)
            u = torch.round(float(viewpoint.fx)*camera[:, 0]/safe_z+float(viewpoint.cx)).long()
            v = torch.round(float(viewpoint.fy)*camera[:, 1]/safe_z+float(viewpoint.cy)).long()
            keep = ((camera[:, 2] > .1) & (camera[:, 2] < maximum_depth)
                    & (u >= 0) & (u < depth.shape[1]) & (v >= 0) & (v < depth.shape[0]))
            ids, camera, u, v = ids[keep], camera[keep], u[keep], v[keep]
            stats['surface_plane_candidates'] = float(len(ids))
            if not len(ids):
                return empty('no_visible_candidates')
            if len(ids) > maximum_gaussians:
                take = torch.linspace(0, len(ids)-1, maximum_gaussians, device=ids.device).long()
                ids, camera, u, v = ids[take], camera[take], u[take], v[take]
            # A local image footprint catches a depth boundary even when the
            # farther surface lies outside the 3-D KNN radius.
            pixel_radius = max(0, int(option('depth_edge_radius_px', 2)))
            offsets = torch.arange(-pixel_radius, pixel_radius+1, device=ids.device)
            dy, dx = torch.meshgrid(offsets, offsets, indexing='ij')
            uu, vv = u[:, None]+dx.flatten(), v[:, None]+dy.flatten()
            inside = (uu >= 0) & (uu < depth.shape[1]) & (vv >= 0) & (vv < depth.shape[0])
            patch = measured[vv.clamp(0, depth.shape[0]-1), uu.clamp(0, depth.shape[1]-1)]
            present = inside & (patch > 0)
            low = torch.where(present, patch, torch.full_like(patch, float('inf'))).amin(dim=1)
            high = torch.where(present, patch, torch.zeros_like(patch)).amax(dim=1)
            edge = (present.sum(dim=1) >= 2) & ((high-low) > jump_abs+jump_rel*low)
            stats['surface_plane_depth_edge_rejected'] = float(edge.sum().item())
            ids, camera = ids[~edge], camera[~edge]
            if not len(ids):
                return empty('depth_discontinuity')
            support_np = support.cpu().numpy().astype(np.float64)
            centers_np = camera.cpu().numpy().astype(np.float64)
            distances, neighbors = cKDTree(support_np).query(centers_np,
                k=min(knn, len(support_np)), distance_upper_bound=radius)
            present_np = np.isfinite(distances)
            count = present_np.sum(axis=1)
            patches = support_np[np.minimum(neighbors, len(support_np)-1)]
            mean = (patches*present_np[:, :, None]).sum(axis=1)/np.maximum(count[:, None], 1)
            centered = (patches-mean[:, None])*present_np[:, :, None]
            covariance = np.einsum('nki,nkj->nij', centered, centered)/np.maximum(count[:, None, None], 1)
            values, vectors = np.linalg.eigh(covariance)
            normals = vectors[:, :, 0]
            residual = np.einsum('ni,ni->n', centers_np-mean, normals)
            patch_error = np.where(present_np, np.abs(np.einsum('nki,ni->nk', centered, normals)), 0.).max(axis=1)
            zlow = np.where(present_np, patches[:, :, 2], np.inf).min(axis=1)
            zhigh = np.where(present_np, patches[:, :, 2], -np.inf).max(axis=1)
            reliable = ((count >= minimum) & (distances[:, 0] <= nearest_limit)
                & np.isfinite(values).all(axis=1) & (values[:, 1] > 1e-8)
                & (values[:, 1] >= linear_ratio*values[:, 2])
                & (values[:, 0] <= planar_ratio*values[:, 1])
                & (patch_error <= plane_error) & (np.abs(residual) <= max_residual)
                & ((zhigh-zlow) <= jump_abs+jump_rel*np.maximum(mean[:, 2], .1)))
            stats['surface_plane_support_points'] = float(len(support_np))
            stats['surface_plane_supported'] = float(reliable.sum())
            if not reliable.any():
                return empty('no_reliable_planes')
            selected = torch.as_tensor(np.flatnonzero(reliable), device=ids.device)
            ids = ids[selected]
            normal = torch.as_tensor(normals[reliable], device=xyz.device, dtype=xyz.dtype)
            anchor = torch.as_tensor(mean[reliable], device=xyz.device, dtype=xyz.dtype)
        local = indexed_factory(ids) if indexed_factory is not None else None
        selected_xyz = local.get_xyz if local is not None else xyz[ids]
        selected_camera = selected_xyz @ viewpoint.R.detach().to(selected_xyz).T + viewpoint.T.detach().to(selected_xyz).reshape(3)
        signed_distance = ((selected_camera-anchor)*normal).sum(dim=1)
        loss = torch.nn.functional.smooth_l1_loss(signed_distance,
            torch.zeros_like(signed_distance), beta=beta)
        distance = float(signed_distance.detach().abs().mean().item())
        stats.update(surface_plane_loss=float(loss.detach().item()),
                     surface_plane_abs_distance_m=distance,
                     surface_plane_abs_distance_before_m=distance,
                     surface_plane_active_fraction=float(len(ids)/max(len(xyz), 1)),
                     surface_plane_candidate_support_fraction=float(len(ids)/max(stats['surface_plane_candidates'], 1)))
        active = torch.ones(len(ids), dtype=torch.bool, device=xyz.device) if local is not None else torch.zeros(len(xyz), dtype=torch.bool, device=xyz.device)
        if local is None:
            active[ids] = True
        return LidarConstraintResult(loss, active, stats, ids if local is not None else None, local,
                                     dict(ids=ids, normal=normal, anchor=anchor))

    @staticmethod
    def surface_plane_after_step(gaussians, result, viewpoint):
        """Measure the same detached planes after the independent xyz step."""
        measurement = result.surface_measurement
        if measurement is None:
            return
        with torch.no_grad():
            xyz = gaussians.get_xyz[measurement['ids']]
            camera = xyz @ viewpoint.R.detach().to(xyz).T + viewpoint.T.detach().to(xyz).reshape(3)
            distance = ((camera-measurement['anchor'])*measurement['normal']).sum(dim=1).abs().mean()
            result.stats['surface_plane_abs_distance_after_m'] = float(distance.item())

    @staticmethod
    def report_surface_plane_step(result, viewpoint, iteration, updated):
        import json
        import math
        stats = {key: (None if isinstance(value, float) and not math.isfinite(value) else value)
                 for key, value in result.stats.items()}
        print('Mapping: GaussianSurfacePlane ' + json.dumps(
            dict(frame=int(viewpoint.uid), iteration=int(iteration), updated=bool(updated), **stats),
            separators=(',', ':'), allow_nan=False), flush=True)

    def free_space_loss(
        self,
        gaussians: Any,
        viewpoint: Any,
        current_window: Optional[Iterable[int]] = None,
        indexed_factory=None,
    ) -> LidarConstraintResult:
        zero = (gaussians.get_xyz.detach().new_zeros((), requires_grad=True)
                if indexed_factory is not None else self._zero(gaussians))
        if not self.training.get("use_lidar_ray_free_space_loss", False):
            return LidarConstraintResult(zero)

        # Selection is graph-free; only sampled points get local leaf tensors.
        gaussian_xyz = gaussians.get_xyz.detach() if indexed_factory is not None else gaussians.get_xyz
        device = gaussian_xyz.device
        with diagnostic_span('lidar.free.depth_load'):
            lidar_depth = self._depth_tensor(viewpoint, device)
        if lidar_depth is None or gaussian_xyz.shape[0] == 0:
            return LidarConstraintResult(zero)

        with diagnostic_span('lidar.free.depth_prepare'):
            dilate = max(
                0, int(self.training.get("lidar_ray_free_space_dilate", 2))
            )
            if dilate > 0:
                invalid = torch.full_like(lidar_depth, float("inf"))
                depth_for_min = torch.where(
                    lidar_depth > 0.01, lidar_depth, invalid
                )
                depth_for_min = -torch.nn.functional.max_pool2d(
                    -depth_for_min[None, None],
                    kernel_size=2 * dilate + 1,
                    stride=1,
                    padding=dilate,
                )[0, 0]
                lidar_depth = torch.where(
                    torch.isfinite(depth_for_min), depth_for_min, lidar_depth
                )

        diagnostic_count(lidar_free_scan_rows=len(gaussian_xyz))
        with diagnostic_span('lidar.free.full_projection'):
            gaussian_cam = self._world_to_camera_points(gaussian_xyz, viewpoint)
            z = gaussian_cam[:, 2]
            u = torch.round(
                float(viewpoint.fx) * gaussian_cam[:, 0] / z.clamp_min(1e-6)
                + float(viewpoint.cx)
            ).long()
            v = torch.round(
                float(viewpoint.fy) * gaussian_cam[:, 1] / z.clamp_min(1e-6)
                + float(viewpoint.cy)
            ).long()
            image_height, image_width = lidar_depth.shape
            valid = (
                (z > 0.1)
                & (u >= 0)
                & (u < image_width)
                & (v >= 0)
                & (v < image_height)
            )
            radius = float(
                self.training.get(
                    "lidar_ray_free_space_radius",
                    self.dataset.get("lidar_depth_max", 30.0),
                )
            )
            if radius > 0.0:
                valid &= z < radius
        with diagnostic_span('lidar.free.metadata_filter'):
            valid = self._apply_static_filter(
                gaussians,
                valid,
                bool(self.training.get("lidar_ray_free_space_static_only", True)),
            )
            valid = self._apply_recent_keyframe_filter(
                gaussians,
                valid,
                current_window,
                int(self.training.get("lidar_ray_free_space_recent_kf", 5)),
            )

            if self.training.get("lidar_ray_free_space_exclude_dynamic", True):
                dynamic_mask = self._dynamic_image_mask(
                    viewpoint, device, lidar_depth.shape
                )
                if dynamic_mask is not None:
                    projected = torch.nonzero(valid, as_tuple=False).view(-1)
                    if projected.numel() > 0:
                        valid[projected] &= ~dynamic_mask[v[projected], u[projected]]

        with diagnostic_span('lidar.free.compact_sample'):
            valid_indices = torch.nonzero(valid, as_tuple=False).view(-1)
            candidate_count = len(valid_indices)
            diagnostic_count(lidar_free_candidates=candidate_count)
            valid_indices = self._sample_indices(
                valid_indices,
                int(self.training.get("lidar_ray_free_space_max_gaussians", 4000)),
            )
            if valid_indices.numel() == 0:
                return LidarConstraintResult(zero)

            lidar_at_pixel = lidar_depth[v[valid_indices], u[valid_indices]]
            has_lidar = lidar_at_pixel > 0.01
            valid_indices = valid_indices[has_lidar]
            lidar_at_pixel = lidar_at_pixel[has_lidar]
            if valid_indices.numel() == 0:
                return LidarConstraintResult(zero)

            margin = float(
                self.training.get("lidar_ray_free_space_margin", 0.3)
            )
            penetration = lidar_at_pixel - margin - z[valid_indices]
            front_mask = penetration > 0.0
            if not torch.any(front_mask):
                return LidarConstraintResult(zero)

            front_indices = valid_indices[front_mask]
        diagnostic_count(lidar_free_sampled_rows=len(front_indices))
        with diagnostic_span('lidar.free.leaf_prepare'):
            local_model = None
            if indexed_factory is not None:
                local_model = indexed_factory(front_indices)
                local_z = self._world_to_camera_points(local_model.get_xyz, viewpoint)[:, 2]
                penetration_weight = (lidar_at_pixel[front_mask] - margin - local_z).clamp_min(0.0)
            else:
                penetration_weight = penetration[front_mask].clamp_min(0.0)
        with diagnostic_span('lidar.free.loss'):
            max_penetration = float(
                self.training.get("lidar_ray_free_space_max_penetration", 2.0)
            )
            if max_penetration > 0.0:
                penetration_weight = penetration_weight.clamp_max(max_penetration)
            if self.training.get("lidar_ray_free_space_opacity_only", True):
                penetration_weight = penetration_weight.detach()

            opacity = (local_model.get_opacity.view(-1) if local_model is not None
                       else gaussians.get_opacity.view(-1)[front_indices])
            loss = (opacity * penetration_weight).mean()
            active = torch.ones(len(front_indices), dtype=torch.bool, device=device) if local_model is not None else torch.zeros_like(valid)
            if local_model is None:
                active[front_indices] = True
        with diagnostic_span('lidar.free.stats_readback'):
            return LidarConstraintResult(
                loss,
                active,
                {
                    "free_space_loss": float(loss.detach().item()),
                    "free_space_gaussians": float(front_indices.numel()),
                    "free_space_candidates": float(candidate_count),
                },
                global_ids=front_indices if local_model is not None else None,
                local_model=local_model,
            )

    def stochastic_solid_loss(
        self,
        gaussians: Any,
        viewpoint: Any,
        current_window: Optional[Iterable[int]] = None,
        initialized: bool = True,
        indexed_factory=None,
        *, monocular_rays=None, sampling_seed=0,
    ) -> LidarConstraintResult:
        zero = (gaussians.get_xyz.detach().new_zeros((), requires_grad=True)
                if indexed_factory is not None else self._zero(gaussians))
        if monocular_rays is None and not self.training.get("use_lidar_stochastic_solid_loss", False):
            return LidarConstraintResult(zero)

        # Selection is graph-free; only sampled points get local leaf tensors.
        gaussian_xyz = gaussians.get_xyz.detach() if indexed_factory is not None else gaussians.get_xyz
        device = gaussian_xyz.device
        if monocular_rays is None:
            with diagnostic_span('lidar.stochastic.depth_load'):
                lidar_depth = self._depth_tensor(viewpoint, device)
            if lidar_depth is None or gaussian_xyz.shape[0] == 0:
                return LidarConstraintResult(zero)

            with diagnostic_span('lidar.stochastic.ray_prepare'):
                min_depth = float(
                    self.training.get("lidar_stochastic_min_depth", 0.1)
                )
                max_depth = float(
                    self.training.get(
                        "lidar_stochastic_max_depth",
                        self.dataset.get("lidar_depth_max", 30.0),
                    )
                )
                valid_depth = lidar_depth > min_depth
                if max_depth > 0.0:
                    valid_depth &= lidar_depth < max_depth
                else:
                    max_depth = float("inf")

                if self.training.get("lidar_stochastic_exclude_dynamic", True):
                    dynamic_mask = self._dynamic_image_mask(
                        viewpoint, device, lidar_depth.shape
                    )
                    if dynamic_mask is not None:
                        valid_depth &= ~dynamic_mask

                ray_pixels = torch.nonzero(valid_depth, as_tuple=False)
                min_rays = max(
                    0, int(self.training.get("lidar_stochastic_min_rays", 32))
                )
                if ray_pixels.shape[0] < min_rays:
                    return LidarConstraintResult(zero)
                max_rays = int(self.training.get("lidar_stochastic_max_rays", 512))
                if max_rays > 0 and ray_pixels.shape[0] > max_rays:
                    sample_idx = None
                    use_lifetime = bool(
                        self.training.get(
                            "lidar_stochastic_use_lifetime_sampling", True
                        )
                    )
                    use_lifetime = use_lifetime and bool(
                        self.training.get("use_observation_lifetime_mapping_loss", False)
                        or self.training.get(
                            "use_observation_lifetime_lidar_sampling", False
                        )
                    )
                    if (
                        use_lifetime
                        and self.training.get(
                            "lidar_stochastic_lifetime_sampling_after_initialized", True
                        )
                        and not initialized
                    ):
                        use_lifetime = False
                    if use_lifetime:
                        from utils.slam_utils import get_observation_lifetime_weight

                        lifetime_weight = get_observation_lifetime_weight(
                            self.config,
                            viewpoint,
                            lidar_depth.unsqueeze(0),
                            (1, lidar_depth.shape[0], lidar_depth.shape[1]),
                            device,
                            dtype=torch.float32,
                            initialization=False,
                        )
                        if lifetime_weight is not None:
                            ray_weights = lifetime_weight[
                                0, ray_pixels[:, 0], ray_pixels[:, 1]
                            ].clamp_min(0.0)
                            power = float(
                                self.training.get(
                                    "lidar_stochastic_lifetime_sampling_power", 1.0
                                )
                            )
                            if power != 1.0:
                                ray_weights = ray_weights.clamp_min(1e-6).pow(power)
                            if (
                                torch.isfinite(ray_weights).all()
                                and float(ray_weights.sum().item()) > 0.0
                            ):
                                sample_idx = torch.multinomial(
                                    ray_weights, max_rays, replacement=False
                                )
                    if sample_idx is None:
                        sample_idx = torch.randperm(
                            ray_pixels.shape[0], device=device
                        )[:max_rays]
                    ray_pixels = ray_pixels[sample_idx]

                ray_v = ray_pixels[:, 0].to(dtype=torch.float32)
                ray_u = ray_pixels[:, 1].to(dtype=torch.float32)
                ray_depth = lidar_depth[ray_pixels[:, 0], ray_pixels[:, 1]]
        else:
            indices, targets = monocular_rays
            indices = indices.to(device=device, non_blocking=True)
            ray_depth = targets.to(device=device, dtype=torch.float32, non_blocking=True)
            if gaussian_xyz.shape[0] == 0:
                return LidarConstraintResult(zero)
            height, width = int(viewpoint.image_height), int(viewpoint.image_width)
            max_depth = float(self.training.get("lidar_stochastic_max_depth", 80.0))
            if max_depth <= 0.0:
                max_depth = float("inf")
            min_depth = float(self.training.get("lidar_stochastic_min_depth", 0.1))
            valid = torch.isfinite(ray_depth) & (ray_depth > min_depth) & (ray_depth < max_depth)
            dynamic_mask = self._dynamic_image_mask(viewpoint, device, (height, width))
            if dynamic_mask is not None:
                valid &= ~dynamic_mask.reshape(-1)[indices]
            indices, ray_depth = indices[valid], ray_depth[valid]
            if indices.numel() < int(self.training.get("lidar_stochastic_min_rays", 32)):
                return LidarConstraintResult(zero)
            generator = torch.Generator(device=device).manual_seed(sampling_seed)
            max_rays = int(self.training.get("lidar_stochastic_max_rays", 512))
            if max_rays > 0 and indices.numel() > max_rays:
                selected = torch.randperm(indices.numel(), device=device, generator=generator)[:max_rays]
                indices, ray_depth = indices[selected], ray_depth[selected]
            ray_v = torch.div(indices, width, rounding_mode="floor").to(dtype=torch.float32)
            ray_u = indices.remainder(width).to(dtype=torch.float32)
        ray_x = (ray_u - float(viewpoint.cx)) / float(viewpoint.fx)
        ray_y = (ray_v - float(viewpoint.cy)) / float(viewpoint.fy)

        diagnostic_count(lidar_stochastic_scan_rows=len(gaussian_xyz), lidar_stochastic_rays=len(ray_depth))
        with diagnostic_span('lidar.stochastic.full_projection'):
            gaussian_cam = self._world_to_camera_points(gaussian_xyz, viewpoint)
            z = gaussian_cam[:, 2]
            candidate_mask = (z > 0.1) & (z < max_depth)
        with diagnostic_span('lidar.stochastic.metadata_filter'):
            candidate_mask = self._apply_static_filter(
                gaussians,
                candidate_mask,
                bool(self.training.get("lidar_stochastic_static_only", True)),
            )
            candidate_mask = self._apply_recent_keyframe_filter(
                gaussians,
                candidate_mask,
                current_window,
                int(self.training.get("lidar_stochastic_recent_kf", 5)),
            )
        with diagnostic_span('lidar.stochastic.compact_sample'):
            candidate_indices = torch.nonzero(
                candidate_mask, as_tuple=False
            ).view(-1)
            candidate_count = len(candidate_indices)
            diagnostic_count(lidar_stochastic_candidates=candidate_count)
            max_gaussians = int(self.training.get("lidar_stochastic_max_gaussians", 3500))
            if monocular_rays is None:
                candidate_indices = self._sample_indices(candidate_indices, max_gaussians)
            elif max_gaussians > 0 and candidate_count > max_gaussians:
                selected = torch.randperm(candidate_count, device=device, generator=generator)[:max_gaussians]
                candidate_indices = candidate_indices[selected]
            if candidate_indices.numel() == 0:
                return LidarConstraintResult(zero)

        diagnostic_count(lidar_stochastic_sampled_rows=len(candidate_indices))
        with diagnostic_span('lidar.stochastic.leaf_prepare'):
            local_model = indexed_factory(candidate_indices) if indexed_factory is not None else None
            g_cam = (self._world_to_camera_points(local_model.get_xyz, viewpoint)
                     if local_model is not None else gaussian_cam[candidate_indices])
            g_z = g_cam[:, 2].clamp_min(1e-4)
            g_x = g_cam[:, 0] / g_z
            g_y = g_cam[:, 1] / g_z
            scaling = local_model.get_scaling if local_model is not None else gaussians.get_scaling[candidate_indices]
            scale = (
                scaling
                if scaling.ndim == 1
                else scaling.max(dim=1).values
            )
            scale = scale.clamp_min(
                float(self.training.get("lidar_stochastic_min_sigma", 0.05))
            )
            opacity = (local_model.get_opacity.view(-1) if local_model is not None
                       else gaussians.get_opacity.view(-1)[candidate_indices])

        with diagnostic_span('lidar.stochastic.ray_loss'):
            sigma_perp = scale * float(
                self.training.get("lidar_stochastic_sigma_perp", 1.5)
            )
            sigma_depth = scale * float(
                self.training.get("lidar_stochastic_sigma_depth", 2.0)
            )
            surface_target = float(
                self.training.get("lidar_stochastic_surface_target", 0.5)
            )
            free_target = float(
                self.training.get("lidar_stochastic_free_target", 0.9)
            )
            free_margin = float(
                self.training.get("lidar_stochastic_free_margin", 0.4)
            )
            use_free_space = bool(
                self.training.get("lidar_stochastic_use_free_space", True)
            )
            support_threshold = float(
                self.training.get("lidar_stochastic_support_threshold", 1e-4)
            )
            chunk_size = max(
                1, int(self.training.get("lidar_stochastic_ray_chunk_size", 64))
            )
            losses = []
            supported_rays = 0

            for chunk_start in range(0, ray_depth.shape[0], chunk_size):
                chunk_end = chunk_start + chunk_size
                chunk_x = ray_x[chunk_start:chunk_end]
                chunk_y = ray_y[chunk_start:chunk_end]
                chunk_z = ray_depth[chunk_start:chunk_end]
                if chunk_z.numel() == 0:
                    continue

                dx_m = (g_x[None, :] - chunk_x[:, None]) * g_z[None, :]
                dy_m = (g_y[None, :] - chunk_y[:, None]) * g_z[None, :]
                radial2 = dx_m.square() + dy_m.square()
                radial_weight = torch.exp(
                    -0.5
                    * radial2
                    / (sigma_perp[None, :].square()).clamp_min(1e-6)
                )
                depth_delta = (chunk_z[:, None] - g_z[None, :]) / sigma_depth[
                    None, :
                ].clamp_min(1e-6)
                depth_cdf = torch.sigmoid(depth_delta)
                alpha_surface = (
                    opacity[None, :] * radial_weight * depth_cdf
                ).clamp(min=0.0, max=0.95)
                support = alpha_surface.sum(dim=1)
                supported = support > support_threshold
                if not torch.any(supported):
                    continue
                supported_rays += int(supported.sum().item())

                trans_surface = torch.exp(
                    torch.log1p(-alpha_surface.clamp_max(0.999)).sum(dim=1)
                )
                losses.append(
                    torch.nn.functional.smooth_l1_loss(
                        trans_surface[supported],
                        torch.full_like(trans_surface[supported], surface_target),
                        reduction="mean",
                    )
                )
                if use_free_space and free_margin > 0.0:
                    free_z = (chunk_z - free_margin).clamp_min(0.01)
                    free_delta = (free_z[:, None] - g_z[None, :]) / sigma_depth[
                        None, :
                    ].clamp_min(1e-6)
                    alpha_free = (
                        opacity[None, :]
                        * radial_weight
                        * torch.sigmoid(free_delta)
                    ).clamp(min=0.0, max=0.95)
                    trans_free = torch.exp(
                        torch.log1p(-alpha_free.clamp_max(0.999)).sum(dim=1)
                    )
                    free_violation = torch.relu(
                        free_target - trans_free[supported]
                    )
                    if free_violation.numel() > 0:
                        free_weight = float(
                            self.training.get(
                                "lidar_stochastic_free_weight", 0.25
                            )
                        )
                        losses.append(free_weight * free_violation.square().mean())
                elif free_margin > 0.0:
                    # Keep the surface term's original weight in the mean.
                    losses.append(trans_surface.new_zeros(()))

            if not losses:
                return LidarConstraintResult(zero)
            loss = torch.stack(losses).mean()
            active = torch.ones(len(candidate_indices), dtype=torch.bool, device=device) if local_model is not None else torch.zeros_like(candidate_mask)
            if local_model is None:
                active[candidate_indices] = True
        with diagnostic_span('lidar.stochastic.stats_readback'):
            stats = {
                "stochastic_solid_loss": float(loss.detach().item()),
                "stochastic_rays": float(ray_depth.numel()),
                "stochastic_supported_rays": float(supported_rays),
                "stochastic_gaussians": float(candidate_indices.numel()),
                "stochastic_candidates": float(candidate_count),
            }
            if monocular_rays is not None and use_free_space and free_margin > 0.0:
                stats["hit_loss"] = float(torch.stack(losses[::2]).detach().mean().item())
                stats["free_loss"] = float(torch.stack(losses[1::2]).detach().mean().item())
            return LidarConstraintResult(
                loss, active, stats,
                global_ids=candidate_indices if local_model is not None else None,
                local_model=local_model,
            )
