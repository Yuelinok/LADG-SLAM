"""One-shot gradient-driven clone/split for the mapping backend."""

from dataclasses import dataclass
from typing import Any, Dict

import torch

from main.mapping.mapping_config import MappingConfig


@dataclass(frozen=True)
class CloneSplitSelection:
    clone_mask: torch.Tensor
    split_mask: torch.Tensor
    gradients: torch.Tensor


def _build_rotation(quaternions: torch.Tensor) -> torch.Tensor:
    """Build rotation matrices without the CUDA-only allocation in MonoGS."""

    q = torch.nn.functional.normalize(quaternions, dim=1)
    w, x, y, z = q.unbind(dim=1)
    rotation = torch.empty(
        (q.shape[0], 3, 3), dtype=q.dtype, device=q.device
    )
    rotation[:, 0, 0] = 1 - 2 * (y * y + z * z)
    rotation[:, 0, 1] = 2 * (x * y - w * z)
    rotation[:, 0, 2] = 2 * (x * z + w * y)
    rotation[:, 1, 0] = 2 * (x * y + w * z)
    rotation[:, 1, 1] = 1 - 2 * (x * x + z * z)
    rotation[:, 1, 2] = 2 * (y * z - w * x)
    rotation[:, 2, 0] = 2 * (x * z - w * y)
    rotation[:, 2, 1] = 2 * (y * z + w * x)
    rotation[:, 2, 2] = 1 - 2 * (x * x + y * y)
    return rotation


def select_clone_split_candidates(
    gradients: torch.Tensor,
    observations: torch.Tensor,
    scales: torch.Tensor,
    opacities: torch.Tensor,
    densified_once: torch.Tensor,
    grad_threshold: float,
    scale_threshold: float,
    min_opacity: float,
    min_observations: int,
    max_points: int = 0,
    eligible_mask: torch.Tensor = None,
) -> CloneSplitSelection:
    """Select one-shot clone/split sources, optionally keeping the top gradients."""

    gradients = gradients.reshape(-1)
    device = gradients.device
    count = int(gradients.numel())
    observations = observations.reshape(-1).to(device=device)
    opacities = opacities.reshape(-1).to(device=device)
    densified_once = densified_once.reshape(-1).to(device=device, dtype=torch.bool)
    if scales.ndim == 1:
        max_scales = scales.to(device=device)
    else:
        max_scales = scales.to(device=device).max(dim=1).values

    if not all(
        value.numel() == count
        for value in (observations, opacities, densified_once, max_scales)
    ):
        empty = torch.zeros((count,), dtype=torch.bool, device=device)
        return CloneSplitSelection(empty, empty.clone(), gradients)

    eligible = (
        torch.isfinite(gradients)
        & torch.isfinite(max_scales)
        & torch.isfinite(opacities)
        & (gradients >= float(grad_threshold))
        & (observations >= int(min_observations))
        & (opacities >= float(min_opacity))
        & (~densified_once)
    )
    if eligible_mask is not None and eligible_mask.numel() == count:
        eligible &= eligible_mask.to(device=device, dtype=torch.bool).reshape(-1)

    max_points = int(max_points)
    selected_count = int(eligible.sum().item())
    if max_points > 0 and selected_count > max_points:
        candidate_indices = torch.nonzero(eligible, as_tuple=False).reshape(-1)
        top_local = torch.topk(
            gradients[candidate_indices], k=max_points, sorted=False
        ).indices
        limited = torch.zeros_like(eligible)
        limited[candidate_indices[top_local]] = True
        eligible = limited

    clone_mask = eligible & (max_scales <= float(scale_threshold))
    split_mask = eligible & (~clone_mask)
    return CloneSplitSelection(clone_mask, split_mask, gradients)


class CloneSplitDensifier:
    """Accumulate screen-space gradients and densify every source at most once."""

    def __init__(self, params: MappingConfig):
        self.params = params
        self.last_stats: Dict[str, float] = {}
        self._last_keep_mask = None
        self._last_child_sources = None

    def transform_visibility(self, visibility: torch.Tensor) -> torch.Tensor:
        """Apply the most recent split/remove/append operation to a visibility mask."""

        if self._last_keep_mask is None or self._last_child_sources is None:
            return visibility
        if visibility.numel() != self._last_keep_mask.numel():
            return visibility
        keep = self._last_keep_mask.to(device=visibility.device)
        child_sources = self._last_child_sources.to(device=visibility.device)
        return torch.cat((visibility[keep], visibility[child_sources]), dim=0)

    @staticmethod
    def _ensure_state(gaussians: Any) -> None:
        count = int(gaussians.get_xyz.shape[0])
        device = gaussians.get_xyz.device
        if (
            not torch.is_tensor(getattr(gaussians, "xyz_gradient_accum", None))
            or gaussians.xyz_gradient_accum.shape != (count, 1)
        ):
            gaussians.xyz_gradient_accum = torch.zeros(
                (count, 1), dtype=torch.float32, device=device
            )
        if (
            not torch.is_tensor(getattr(gaussians, "denom", None))
            or gaussians.denom.shape != (count, 1)
        ):
            gaussians.denom = torch.zeros(
                (count, 1), dtype=torch.float32, device=device
            )
        flag = getattr(gaussians, "densified_once", None)
        if not torch.is_tensor(flag) or flag.numel() != count:
            gaussians.densified_once = torch.zeros(
                (count,), dtype=torch.bool, device="cpu"
            )

    @torch.no_grad()
    def accumulate(
        self,
        gaussians: Any,
        viewspace_points: torch.Tensor,
        visibility_filter: torch.Tensor,
    ) -> None:
        if not self.params.use_clone_split or viewspace_points is None:
            return
        gradient = getattr(viewspace_points, "grad", None)
        if gradient is None:
            return
        self._ensure_state(gaussians)
        count = int(gaussians.get_xyz.shape[0])
        if gradient.shape[0] != count or visibility_filter.numel() != count:
            return
        visible = visibility_filter.to(device=gradient.device, dtype=torch.bool)
        from main.dynamic.dynamic_recovery_freeze import recovery_rows
        frozen = recovery_rows(gaussians, training=True)
        if frozen is not None:
            visible &= ~frozen.to(visible.device)
        if not torch.any(visible):
            return
        screen_gradient = torch.linalg.vector_norm(
            gradient[visible, :2], dim=-1, keepdim=True
        )
        screen_gradient = torch.nan_to_num(
            screen_gradient, nan=0.0, posinf=0.0, neginf=0.0
        )
        gaussians.xyz_gradient_accum[visible] += screen_gradient
        gaussians.denom[visible] += 1

    @staticmethod
    def _metadata(gaussians: Any, name: str, mask: torch.Tensor) -> torch.Tensor:
        value = getattr(gaussians, name)
        return value[mask.detach().cpu()]

    @torch.no_grad()
    def accumulate_rows(self, gaussians, global_ids, viewspace_points, visibility_filter):
        """Scatter only visible screen-gradient evidence into global buffers."""
        if not self.params.use_clone_split or viewspace_points is None or viewspace_points.grad is None:
            return
        self._ensure_state(gaussians)
        gradient = viewspace_points.grad
        visible_mask = visibility_filter.to(gradient.device).bool()
        from main.dynamic.dynamic_recovery_freeze import recovery_rows
        frozen = recovery_rows(gaussians, training=True)
        if frozen is not None:
            local_frozen = frozen if global_ids is None else frozen[global_ids]
            visible_mask &= ~local_frozen.to(visible_mask.device)
        visible = torch.nonzero(visible_mask).flatten()
        rows = visible if global_ids is None else global_ids[visible]
        evidence = torch.linalg.vector_norm(gradient[visible, :2], dim=-1, keepdim=True)
        evidence = torch.nan_to_num(evidence, nan=0., posinf=0., neginf=0.)
        gaussians.xyz_gradient_accum.index_add_(0, rows, evidence)
        gaussians.denom.index_add_(0, rows, torch.ones_like(evidence))

    @torch.no_grad()
    def maybe_densify(self, gaussians: Any, iteration: int) -> Dict[str, float]:
        self._last_keep_mask = None
        self._last_child_sources = None
        if (
            not self.params.use_clone_split
            or int(iteration) % self.params.clone_split_every_iterations != 0
        ):
            return {}
        self._ensure_state(gaussians)
        before = int(gaussians.get_xyz.shape[0])
        if before == 0:
            return {}

        observations = gaussians.denom.detach().reshape(-1)
        gradients = gaussians.xyz_gradient_accum.detach().reshape(-1) / (
            observations.clamp_min(1.0)
        )
        eligible = torch.ones((before,), dtype=torch.bool, device=gradients.device)
        kf_ids = getattr(gaussians, "unique_kfIDs", None)
        if torch.is_tensor(kf_ids) and kf_ids.numel() == before:
            eligible &= kf_ids.to(device=gradients.device) >= 0
        dynamic = getattr(gaussians, "dygs", None)
        if torch.is_tensor(dynamic) and dynamic.numel() == before:
            dynamic = dynamic.to(device=gradients.device, dtype=torch.bool)
            if self.params.clone_split_static_only:
                eligible &= ~dynamic
            elif bool(dynamic.any()):
                # Dynamic offsets need a valid canonical frame and this
                # observation's pose. An empty pose map means not visible.
                ids = getattr(gaussians, "dynamic_obj_ids", None)
                local = getattr(gaussians, "dynamic_obj_local_xyz", None)
                visible_dynamic = torch.zeros_like(dynamic)
                if (torch.is_tensor(ids) and ids.numel() == before
                        and torch.is_tensor(local) and local.shape == (before, 3)):
                    ids = ids.to(device=gradients.device)
                    finite = torch.isfinite(local).all(dim=1).to(gradients.device)
                    for obj_id, (rotation, center) in (getattr(
                            gaussians, "active_dynamic_obj_poses", None) or {}).items():
                        frozen = set(getattr(gaussians, '_recovery_render_only_obj_ids', None) or ()) | set(
                            getattr(gaussians, '_dynamic_recovery_started', None) or {})
                        if int(obj_id) in frozen:
                            continue
                        if (int(obj_id) >= 0 and rotation.shape == (3, 3)
                                and center.shape == (3,)
                                and bool(torch.isfinite(rotation).all())
                                and bool(torch.isfinite(center).all())):
                            visible_dynamic |= (ids == int(obj_id)) & finite
                eligible &= ~dynamic | visible_dynamic

        selection = select_clone_split_candidates(
            gradients,
            observations,
            gaussians.get_scaling.detach(),
            gaussians.get_opacity.detach(),
            gaussians.densified_once,
            self.params.clone_split_grad_threshold,
            self.params.clone_split_scale_threshold,
            self.params.clone_split_min_opacity,
            self.params.clone_split_min_observations,
            self.params.clone_split_max_points_per_event,
            eligible,
        )
        clone_mask = selection.clone_mask
        split_mask = selection.split_mask
        clone_count = int(clone_mask.sum().item())
        split_count = int(split_mask.sum().item())
        source_count = clone_count + split_count
        if source_count == 0:
            gaussians.xyz_gradient_accum.zero_()
            gaussians.denom.zero_()
            self.last_stats = {
                "before": float(before),
                "clone": 0.0,
                "split": 0.0,
                "added": 0.0,
                "after": float(before),
            }
            return self.last_stats

        # The retained clone sources are consumed too. Split sources are
        # removed below, while all generated children start as consumed.
        consumed_sources = clone_mask | split_mask
        flag_cpu = gaussians.densified_once.detach().cpu().clone()
        flag_cpu[consumed_sources.detach().cpu()] = True
        gaussians.densified_once = flag_cpu

        child_xyz = []
        child_f_dc = []
        child_base_rgb = []
        child_f_rest = []
        child_opacity = []
        child_scaling = []
        child_rotation = []
        child_kf_ids = []
        child_n_obs = []
        child_dygs = []
        child_obj_ids = []
        child_local_xyz = []

        base_rgb = getattr(gaussians, "get_base_rgb", None)
        if not torch.is_tensor(base_rgb) or base_rgb.shape != (
            gaussians._features_dc.shape[0],
            3,
        ):
            # Compatibility for lightweight test doubles / old GaussianModel
            # instances.  Production GaussianModel always supplies base_rgb.
            base_rgb = gaussians._features_dc.detach()[:, 0, :] * 0.28209479177387814 + 0.5

        def append_metadata(mask: torch.Tensor, repeat: int,
                            local_offsets: torch.Tensor = None) -> None:
            child_kf_ids.append(
                self._metadata(gaussians, "unique_kfIDs", mask).repeat(repeat)
            )
            child_n_obs.append(
                self._metadata(gaussians, "n_obs", mask).repeat(repeat)
            )
            child_dygs.append(
                self._metadata(gaussians, "dygs", mask).repeat(repeat)
            )
            child_obj_ids.append(
                self._metadata(gaussians, "dynamic_obj_ids", mask).repeat(repeat)
            )
            local = self._metadata(gaussians, "dynamic_obj_local_xyz", mask).repeat(repeat, 1)
            if local_offsets is not None:
                dynamic_children = child_dygs[-1].bool() & (child_obj_ids[-1] >= 0)
                local[dynamic_children] += local_offsets.detach().cpu()[dynamic_children]
            child_local_xyz.append(local)

        if clone_count:
            child_xyz.append(gaussians._xyz[clone_mask])
            child_f_dc.append(gaussians._features_dc[clone_mask])
            child_base_rgb.append(base_rgb[clone_mask])
            child_f_rest.append(gaussians._features_rest[clone_mask])
            child_opacity.append(gaussians._opacity[clone_mask])
            child_scaling.append(gaussians._scaling[clone_mask])
            child_rotation.append(gaussians._rotation[clone_mask])
            append_metadata(clone_mask, 1)

        if split_count:
            children = self.params.clone_split_children
            physical_scale = gaussians.get_scaling[split_mask]
            sample_scale = (
                physical_scale.repeat(1, 3)
                if physical_scale.shape[1] == 1
                else physical_scale
            )
            sample_scale = sample_scale.repeat(children, 1)
            samples = torch.randn_like(sample_scale) * sample_scale
            rotations = _build_rotation(gaussians._rotation[split_mask]).repeat(
                children, 1, 1
            )
            # Raw dynamic orientations are object-local. Preserve that basis
            # for canonical children, and rotate only the world-space offset.
            offsets = torch.bmm(rotations, samples.unsqueeze(-1)).squeeze(-1)
            world_offsets = offsets.clone()
            split_dynamic = self._metadata(gaussians, "dygs", split_mask).repeat(children).bool()
            split_ids = self._metadata(gaussians, "dynamic_obj_ids", split_mask).repeat(children)
            for obj_id, (rotation, _) in (getattr(
                    gaussians, "active_dynamic_obj_poses", None) or {}).items():
                selected = (split_dynamic & (split_ids == int(obj_id))).to(offsets.device)
                if bool(selected.any()):
                    world_offsets[selected] = offsets[selected] @ rotation.to(offsets).T
            centers = getattr(gaussians, "get_xyz_without_dynamic_residual", gaussians._xyz)
            split_xyz = centers[split_mask].repeat(children, 1) + world_offsets
            split_scale = gaussians.scaling_inverse_activation(
                physical_scale.repeat(children, 1) / (0.8 * children)
            )
            child_xyz.append(split_xyz)
            child_f_dc.append(
                gaussians._features_dc[split_mask].repeat(children, 1, 1)
            )
            child_base_rgb.append(base_rgb[split_mask].repeat(children, 1))
            child_f_rest.append(
                gaussians._features_rest[split_mask].repeat(children, 1, 1)
            )
            child_opacity.append(
                gaussians._opacity[split_mask].repeat(children, 1)
            )
            child_scaling.append(split_scale)
            child_rotation.append(
                gaussians._rotation[split_mask].repeat(children, 1)
            )
            append_metadata(split_mask, children, local_offsets=offsets)

        new_xyz = torch.cat(child_xyz, dim=0)
        from main.dynamic.dynamic_canonical import cloned_canonical_delta
        child_delta = []
        if clone_count:
            child_delta.append(cloned_canonical_delta(gaussians, clone_mask, jitter=True))
        if split_count:
            child_delta.append(cloned_canonical_delta(gaussians, split_mask, self.params.clone_split_children))
        new_obj_ids = torch.cat(child_obj_ids, dim=0)
        new_local_xyz = torch.cat(child_local_xyz, dim=0)
        monocular_depth_seed = getattr(gaussians, "_monocular_depth_seed", None)
        provenance = {}
        if monocular_depth_seed is not None:
            child_seed = [monocular_depth_seed[clone_mask.cpu()]]
            if split_count:
                child_seed.append(monocular_depth_seed[split_mask.cpu()].repeat(
                    self.params.clone_split_children))
            provenance["new_monocular_depth_seed"] = torch.cat(child_seed)
        gaussians.densification_postfix(
            new_xyz,
            torch.cat(child_f_dc, dim=0),
            torch.cat(child_f_rest, dim=0),
            torch.cat(child_opacity, dim=0),
            torch.cat(child_scaling, dim=0),
            torch.cat(child_rotation, dim=0),
            new_base_rgb=torch.cat(child_base_rgb, dim=0),
            new_kf_ids=torch.cat(child_kf_ids, dim=0),
            new_n_obs=torch.cat(child_n_obs, dim=0),
            new_dygs=torch.cat(child_dygs, dim=0),
            new_densified_once=torch.ones(
                (new_xyz.shape[0],), dtype=torch.bool, device="cpu"
            ),
            new_dynamic_local_delta=torch.cat(child_delta, dim=0),
            **provenance,
        )
        if new_obj_ids.numel():
            gaussians.dynamic_obj_ids[-new_obj_ids.numel() :] = new_obj_ids.cpu()
            gaussians.dynamic_obj_local_xyz[-new_local_xyz.shape[0] :] = (
                new_local_xyz.cpu()
            )

        if split_count:
            prune_mask = torch.cat(
                (
                    split_mask,
                    torch.zeros(
                        (new_xyz.shape[0],),
                        dtype=torch.bool,
                        device=split_mask.device,
                    ),
                )
            )
            gaussians.prune_points(prune_mask)

        clone_sources = torch.nonzero(clone_mask, as_tuple=False).reshape(-1)
        split_sources = torch.nonzero(split_mask, as_tuple=False).reshape(-1)
        self._last_keep_mask = (~split_mask).detach().cpu()
        self._last_child_sources = torch.cat(
            (
                clone_sources,
                split_sources.repeat(self.params.clone_split_children),
            )
        ).detach().cpu()

        after = int(gaussians.get_xyz.shape[0])
        self.last_stats = {
            "before": float(before),
            "clone": float(clone_count),
            "split": float(split_count),
            "children": float(new_xyz.shape[0]),
            "added": float(after - before),
            "after": float(after),
        }
        return self.last_stats
