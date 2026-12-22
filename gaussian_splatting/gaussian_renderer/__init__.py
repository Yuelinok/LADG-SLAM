#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

import inspect
import math
import os
import sys
from pathlib import Path

import torch

_RASTERIZER_ROOT = (
    Path(__file__).resolve().parents[2] / "submodules" / "rasterizer"
)
# The isolated build can opt in without replacing the environment's extension.
_isolated_rasterizer = os.environ.get("MONOGS_RASTERIZER_ROOT")
if _isolated_rasterizer:
    _RASTERIZER_ROOT = Path(_isolated_rasterizer).resolve()
if _RASTERIZER_ROOT.is_dir():
    rasterizer_root = str(_RASTERIZER_ROOT)
    if rasterizer_root not in sys.path:
        sys.path.insert(0, rasterizer_root)

import diff_gaussian_rasterization as _native_rasterizer  # noqa: E402
from diff_gaussian_rasterization import (  # noqa: E402
    GaussianRasterizationSettings,
    GaussianRasterizer,
)

from gaussian_splatting.scene.gaussian_model import GaussianModel
from gaussian_splatting.utils.sh_utils import eval_sh
from main.runtime.camera_delta_geometry import camera_delta_geometry
from main.runtime.fixed_camera import fixed_camera_matrices
from main.runtime.calibrated_pixel_centers import (
    announce_calibrated_projection,
    corrected_full_projection,
)


def _get_pipe_value(pipe, name, default):
    if pipe is None:
        return default
    if isinstance(pipe, dict):
        return pipe.get(name, default)
    return getattr(pipe, name, default)


def _supports_keyword(obj, name):
    fields = getattr(obj, "_fields", None)
    if fields is not None:
        return name in fields
    try:
        return name in inspect.signature(obj).parameters
    except (TypeError, ValueError):
        return False


def _apply_mapping_static_dropgaussian(opacity, pc: GaussianModel):
    training_cfg = pc.config.get("Training", {}) if pc.config is not None else {}
    if not training_cfg.get("use_mapping_dropgaussian_for_nonvisible", False):
        return opacity

    drop_rate = float(training_cfg.get("mapping_dropgaussian_static_rate", 0.0))
    if drop_rate <= 0.0:
        return opacity
    drop_rate = min(max(drop_rate, 0.0), 0.95)

    num_points = opacity.shape[0]
    eligible = torch.ones((num_points,), dtype=torch.bool, device=opacity.device)

    unique_kf_ids = getattr(pc, "unique_kfIDs", None)
    if unique_kf_ids is not None and unique_kf_ids.numel() == num_points:
        # non-visible LiDAR fill uses kf_id < 0 and must stay visible.
        eligible = torch.logical_and(
            eligible,
            unique_kf_ids.to(device=opacity.device) >= 0,
        )

    dygs = getattr(pc, "dygs", None)
    if dygs is not None and dygs.numel() == num_points:
        # Only drop ordinary static Gaussians; keep dynamic objects stable.
        eligible = torch.logical_and(eligible, ~dygs.to(device=opacity.device).bool())

    if not torch.any(eligible):
        return opacity

    keep = torch.ones((num_points,), dtype=opacity.dtype, device=opacity.device)
    random_keep = torch.rand((int(eligible.sum().item()),), device=opacity.device)
    random_keep = (random_keep >= drop_rate).to(dtype=opacity.dtype)
    if training_cfg.get("mapping_dropgaussian_compensate", True):
        random_keep = random_keep / max(1.0 - drop_rate, 1e-6)
    keep[eligible] = random_keep
    return opacity * keep[:, None]


def _stabilize_render_geometry(scales, opacity, pc: GaussianModel):
    """Keep degenerate Gaussians out of the rasterizer's backward pass.

    Scale is log-parameterized in ``GaussianModel`` and opacity is a sigmoid.
    A nearly zero scale combined with saturated opacity creates an ill-
    conditioned covariance whose rasterizer derivatives can become NaN/Inf.
    The detached floor intentionally gives boundary-clamped components zero
    gradient; the backend repair then moves their raw parameters back into the
    same safe range after the optimizer step.
    """
    training_cfg = pc.config.get("Training", {}) if pc.config is not None else {}
    if not training_cfg.get("gaussian_render_geometry_guard", False):
        return scales, opacity

    max_opacity = float(training_cfg.get("gaussian_render_max_opacity", 0.9999))
    max_opacity = min(max(max_opacity, 0.0), 1.0 - 1e-7)
    opacity = opacity.clamp(max=max_opacity)

    if scales is None:
        return scales, opacity

    min_scale = max(
        float(training_cfg.get("gaussian_render_min_scale", 1e-4)), 1e-8
    )
    max_ratio = max(
        float(training_cfg.get("gaussian_render_max_scale_ratio", 100.0)), 1.0
    )
    detached_max = scales.detach().amax(dim=1, keepdim=True)
    scale_floor = torch.maximum(
        torch.full_like(detached_max, min_scale), detached_max / max_ratio
    )
    return torch.maximum(scales, scale_floor), opacity


def render(
    viewpoint_camera,
    pc: GaussianModel,
    pipe,
    bg_color: torch.Tensor,
    scaling_modifier=1.0,
    override_color=None,
    mask=None,
    apply_mapping_dropgaussian=False,
    metric_map=None,
    fixed_camera=False,
    viewspace_points=None,
    loss_roi=None,
    color_only=False,
    geometry_replay=None,
    visibility_only=False,
    auxiliary_indices=None,
):
    """
    Render the scene.

    Background tensor (bg_color) must be on GPU!
    """

    # Create zero tensor. We will use it to make pytorch return gradients of the 2D (screen-space) means
    xyz = pc.get_xyz
    if xyz.shape[0] == 0:
        return None
    from functools import partial
    from main.dynamic.dynamic_recovery_freeze import (
        combined_recovery_rows, freeze_recovery_tensor, recovery_rows,
    )

    training_cfg = pc.config.get("Training", {}) if pc.config is not None else {}
    reuse_recovery_mask = (not visibility_only and
                           training_cfg.get("dynamic_training_reuse_recovery_mask", False))
    freeze = partial(freeze_recovery_tensor, pc)
    if reuse_recovery_mask:
        # Recovery ownership is stable within this render. Take a fresh
        # snapshot on the next call, after any pose or lifecycle changes.
        frozen_rows = combined_recovery_rows(pc)
        freeze = partial(freeze, mask=frozen_rows)

    screenspace_points = None
    if visibility_only:
        if not render.supports_visibility_only or not fixed_camera:
            raise ValueError("Visibility-only rendering requires a native fixed-camera radius query")
        if any(value is not None for value in (loss_roi, metric_map, geometry_replay, viewspace_points)):
            raise ValueError("Visibility-only rendering queries the full-view projected radii")
        if apply_mapping_dropgaussian:
            raise ValueError("Visibility-only rendering cannot apply training dropout")
    else:
        if viewspace_points is None:
            screenspace_points = (
                torch.zeros_like(
                    xyz, dtype=xyz.dtype, requires_grad=True, device="cuda"
                )
                + 0
            )
        else:
            # Auxiliary dynamic RGB/contribution passes share this observation's
            # screen-gradient leaf so clone/split sees their actual image evidence.
            if (viewspace_points.shape != xyz.shape
                    or viewspace_points.device != xyz.device
                    or viewspace_points.dtype != xyz.dtype):
                raise ValueError('Shared viewspace points must match rendered Gaussian rows')
            screenspace_points = viewspace_points
        screenspace_points = freeze(screenspace_points)
        if reuse_recovery_mask:
            frozen_screen = frozen_rows
        else:
            frozen_screen = recovery_rows(pc, training=True)
            current_frozen = recovery_rows(pc)
            if current_frozen is not None:
                frozen_screen = current_frozen if frozen_screen is None else frozen_screen | current_frozen
        if frozen_screen is not None and screenspace_points.requires_grad:
            # retain_grad observes the rasterizer's input gradient before the
            # detach branch. Also zero that evidence for clone/split diagnostics.
            screenspace_points.register_hook(lambda grad: grad.masked_fill(frozen_screen[:, None], 0.))
        try:
            screenspace_points.retain_grad()
        except Exception:
            pass

    # Set up rasterization configuration
    tanfovx = math.tan(viewpoint_camera.FoVx * 0.5)
    tanfovy = math.tan(viewpoint_camera.FoVy * 0.5)

    if fixed_camera:
        view_matrix, projection_matrix, camera_center = fixed_camera_matrices(
            viewpoint_camera, xyz
        )
    else:
        view_matrix = viewpoint_camera.world_view_transform
        projection_matrix = viewpoint_camera.full_proj_transform
        camera_center = viewpoint_camera.camera_center

    calibrated_pixel_centers = bool(
        _get_pipe_value(pipe, "calibrated_pixel_centers", False)
    )
    supports_calibrated_pixels = _supports_keyword(
        GaussianRasterizationSettings, "calibrated_pixel_centers"
    )
    if calibrated_pixel_centers and not supports_calibrated_pixels:
        raise RuntimeError(
            "calibrated_pixel_centers requires the paired rasterizer wrapper and native extension"
        )
    projection_matrix = corrected_full_projection(
        projection_matrix, viewpoint_camera.image_width,
        viewpoint_camera.image_height, calibrated_pixel_centers,
    )

    raster_settings_kwargs = {
        "image_height": int(viewpoint_camera.image_height),
        "image_width": int(viewpoint_camera.image_width),
        "tanfovx": tanfovx,
        "tanfovy": tanfovy,
        "bg": bg_color,
        "scale_modifier": scaling_modifier,
        "viewmatrix": view_matrix,
        "projmatrix": projection_matrix,
        "sh_degree": pc.active_sh_degree,
        "campos": camera_center,
        "prefiltered": False,
        "debug": bool(_get_pipe_value(pipe, "debug", False)),
    }
    if _supports_keyword(GaussianRasterizationSettings, "kernel_size"):
        raster_settings_kwargs["kernel_size"] = float(
            _get_pipe_value(pipe, "rasterizer_kernel_size", 0.0)
        )
    if _supports_keyword(GaussianRasterizationSettings, "sg_degree"):
        raster_settings_kwargs["sg_degree"] = int(
            getattr(pc, "active_sg_degree", 0)
        )
    if _supports_keyword(GaussianRasterizationSettings, "require_depth"):
        raster_settings_kwargs["require_depth"] = bool(
            _get_pipe_value(pipe, "rasterizer_require_depth", True)
        ) and not color_only

    if supports_calibrated_pixels:
        raster_settings_kwargs["calibrated_pixel_centers"] = calibrated_pixel_centers

    if loss_roi is not None:
        if not render.supports_loss_roi:
            raise RuntimeError("Selected rasterizer cannot perform exact tile ROI clipping")
        raster_settings_kwargs["loss_roi"] = loss_roi

    if geometry_replay is not None:
        if not render.supports_geometry_replay:
            raise RuntimeError("This rasterizer does not support reusing tile sorting")
        raster_settings_kwargs["geometry_replay"] = geometry_replay

    raster_settings = GaussianRasterizationSettings(**raster_settings_kwargs)

    rasterizer = GaussianRasterizer(raster_settings=raster_settings)

    original_means3D = freeze(xyz)
    camera_delta = (None if fixed_camera else
                    camera_delta_geometry(viewpoint_camera, original_means3D))
    means3D = original_means3D if camera_delta is None else camera_delta.means(original_means3D)
    means2D = screenspace_points
    opacity = pc.get_opacity
    if apply_mapping_dropgaussian:
        opacity = _apply_mapping_static_dropgaussian(opacity, pc)

    # If precomputed 3d covariance is provided, use it. If not, then it will be computed from
    # scaling / rotation by the rasterizer.
    scales = None
    rotations = None
    cov3D_precomp = None
    if pipe.compute_cov3D_python:
        cov3D_precomp = pc.get_covariance(scaling_modifier)
        if camera_delta is not None:
            cov3D_precomp = camera_delta.covariance(cov3D_precomp)
    else:
        # check if the covariance is isotropic
        if bool(_get_pipe_value(pipe, "use_3d_filter", True)) and hasattr(
            pc, "get_scaling_n_opacity_with_3D_filter"
        ):
            scales, opacity = pc.get_scaling_n_opacity_with_3D_filter
            if apply_mapping_dropgaussian:
                opacity = _apply_mapping_static_dropgaussian(opacity, pc)
        else:
            scales = pc.get_scaling
            if scales.shape[-1] == 1:
                scales = scales.repeat(1, 3)
        rotations = pc.get_rotation
        if camera_delta is not None:
            rotations = camera_delta.rotations(rotations)

    scales, opacity = _stabilize_render_geometry(scales, opacity, pc)
    from main.mapping.gaussian_projected_scale import limit_static_projected_scale
    scales, cov3D_precomp = limit_static_projected_scale(
        scales, cov3D_precomp, means3D, view_matrix,
        getattr(viewpoint_camera, "fx", viewpoint_camera.image_width / (2. * tanfovx)),
        getattr(viewpoint_camera, "fy", viewpoint_camera.image_height / (2. * tanfovy)),
        training_cfg.get("gaussian_render_max_static_pixel_sigma", 0.),
        dynamic=getattr(pc, "dygs", None), scaling_modifier=scaling_modifier)

    # Zero opacity alone can still leave a positive projected radius. Exclude
    # inactive object rows from rasterization so visibility/gradient evidence
    # and observation counts agree with the frame's object poses.
    if auxiliary_indices is None:
        dynamic_visibility = getattr(pc, "get_dynamic_visibility", None)
        if dynamic_visibility is not None:
            mask = (dynamic_visibility if mask is None else
                    mask.to(device=dynamic_visibility.device, dtype=torch.bool) & dynamic_visibility)

    if visibility_only:
        active = None if mask is None else mask.to(device=xyz.device, dtype=torch.bool).nonzero().flatten()

        def gather(tensor):
            return tensor if active is None or tensor is None else tensor.index_select(0, active)

        radii = rasterizer.visibility_radii(gather(means3D), gather(scales), gather(rotations),
                                              gather(cov3D_precomp))
        if active is not None:
            full_radii = radii.new_zeros(xyz.shape[0])
            full_radii[active] = radii
            radii = full_radii
        visible = radii > 0
        return {"radii": radii, "visibility_filter": visible, "n_touched": visible.to(torch.int32)}

    # If precomputed colors are provided, use them. Otherwise, if it is desired to precompute colors
    # from SHs in Python, do it. If not, then SH -> RGB conversion will be done by rasterizer.
    shs = None
    colors_precomp = override_color
    if colors_precomp is None:
        from main.dynamic.dynamic_appearance import appearance_directions, uses_local_dynamic_appearance
        # Static radiance stays world-based; directional dynamic appearance
        # follows the object's rigid orientation. SH0/SG0 keeps the CUDA path.
        sg_degree = int(getattr(pc, "active_sg_degree", 0))
        local_appearance = ((pc.active_sh_degree > 0 or sg_degree > 0)
                            and uses_local_dynamic_appearance(pc))
        if pipe.convert_SHs_python or (camera_delta is not None and (
                pc.active_sh_degree > 0 or sg_degree > 0)) or local_appearance:
            shs_view = pc.get_features.transpose(1, 2).view(
                -1, 3, (pc.max_sh_degree + 1) ** 2
            )
            color_camera_center = (camera_center if camera_delta is None
                                   else camera_delta.camera_center)
            dir_pp = original_means3D - color_camera_center
            dir_pp_normalized = dir_pp / dir_pp.norm(dim=1, keepdim=True).clamp_min(1e-12)
            dir_pp_normalized = appearance_directions(pc, dir_pp_normalized)
            sh2rgb = eval_sh(pc.active_sh_degree, shs_view, dir_pp_normalized)
            if sg_degree > 0:
                # Match computeColorFromSHSG, including clamping only after the
                # SH and SG terms have been combined.
                sg_dot = (pc.get_sg_axis[:, :sg_degree] * dir_pp_normalized[:, None]).sum(-1)
                sg_weight = torch.exp(pc.get_sg_sharpness[:, :sg_degree] * (sg_dot - 1))
                sh2rgb = sh2rgb + (pc.get_sg_color[:, :sg_degree] * sg_weight[..., None]).sum(1)
            colors_precomp = torch.clamp_min(sh2rgb + 0.5, 0.0)
        else:
            shs = pc.get_features
    rasterizer_forward_signature = inspect.signature(GaussianRasterizer.forward)
    supports_sg = "sg_axis" in rasterizer_forward_signature.parameters
    if metric_map is not None:
        if "metric_map" not in rasterizer_forward_signature.parameters:
            raise RuntimeError(
                "VCP needs the metric-map rasterizer; rebuild "
                "submodules/rasterizer before enabling it"
            )
        metric_map = torch.as_tensor(
            metric_map, dtype=torch.int32, device=means3D.device
        ).contiguous()
        if tuple(metric_map.shape) != (
            int(viewpoint_camera.image_height), int(viewpoint_camera.image_width)
        ):
            raise ValueError("VCP metric map must have the rendered HxW shape")
    sg_axis = getattr(pc, "get_sg_axis", None)
    sg_sharpness = getattr(pc, "get_sg_sharpness", None)
    sg_color = getattr(pc, "get_sg_color", None)
    if supports_sg:
        sg_axis = sg_axis if sg_axis is not None else torch.empty(
            (means3D.shape[0], 0, 3), dtype=means3D.dtype, device=means3D.device
        )
        sg_sharpness = sg_sharpness if sg_sharpness is not None else torch.empty(
            (means3D.shape[0], 0), dtype=means3D.dtype, device=means3D.device
        )
        sg_color = sg_color if sg_color is not None else torch.empty(
            (means3D.shape[0], 0, 3), dtype=means3D.dtype, device=means3D.device
        )

    # Freeze all row inputs before selecting a visible subset. Checking after
    # slicing would lose the correspondence to the full object's frozen rows.
    means3D = freeze(means3D)
    opacity = freeze(opacity)
    scales = freeze(scales)
    rotations = freeze(rotations)
    cov3D_precomp = freeze(cov3D_precomp)
    shs = freeze(shs)
    colors_precomp = freeze(colors_precomp)
    sg_axis = freeze(sg_axis)
    sg_sharpness = freeze(sg_sharpness)
    sg_color = freeze(sg_color)

    def rasterize(active_indices=None):
        def select_rows(value):
            if active_indices is None or value is None:
                return value
            return value.index_select(0, active_indices)

        raster_kwargs = {
            "means3D": select_rows(means3D),
            "means2D": select_rows(means2D),
            "shs": select_rows(shs),
            "colors_precomp": select_rows(colors_precomp),
            "opacities": select_rows(opacity),
            "scales": select_rows(scales),
            "rotations": select_rows(rotations),
            "cov3Ds_precomp": select_rows(cov3D_precomp),
        }
        if supports_sg:
            raster_kwargs["sg_axis"] = select_rows(sg_axis)
            raster_kwargs["sg_sharpness"] = select_rows(sg_sharpness)
            raster_kwargs["sg_color"] = select_rows(sg_color)
        if metric_map is not None:
            raster_kwargs["metric_map"] = metric_map

        if geometry_replay is not None and override_color is None:
            # The paired pass uses identical projected Gaussians, sorted tile
            # lists, and gradient gates. Only supply the marker RGB channels.
            marker_settings = raster_settings._replace(
                require_depth=False, bg=torch.zeros_like(raster_settings.bg))
            marker_rasterizer = GaussianRasterizer(raster_settings=marker_settings)

            def draw_marker(markers):
                rgb = select_rows(markers)
                inputs = dict(raster_kwargs, shs=None, colors_precomp=rgb)
                return marker_rasterizer(**inputs)[0]

            geometry_replay["draw_marker"] = draw_marker
        raster_outputs = rasterizer(**raster_kwargs)
        if not isinstance(raster_outputs, tuple):
            raster_outputs = (raster_outputs,)
        if len(raster_outputs) == 6:
            return (*raster_outputs, True)
        if len(raster_outputs) == 5:
            if metric_map is not None:
                raise RuntimeError(
                    "VCP rasterizer did not return Gaussian metric counts; "
                    "rebuild submodules/rasterizer"
                )
            return (*raster_outputs, None, True)
        if len(raster_outputs) == 2:
            rendered_image, radii = raster_outputs
            image_h = int(viewpoint_camera.image_height)
            image_w = int(viewpoint_camera.image_width)
            depth = torch.zeros(
                (1, image_h, image_w),
                dtype=rendered_image.dtype,
                device=rendered_image.device,
            )
            alpha = torch.ones_like(depth)
            normal = torch.zeros(
                (3, image_h, image_w),
                dtype=rendered_image.dtype,
                device=rendered_image.device,
            )
            if metric_map is not None:
                raise RuntimeError("This rasterizer does not support VCP")
            return rendered_image, radii, depth, alpha, normal, None, False
        raise RuntimeError(
            f"Unsupported rasterizer output format with {len(raster_outputs)} values"
        )

    # Rasterize visible Gaussians to image using stochastic-solid rendering.
    if auxiliary_indices is not None or mask is not None:
        if auxiliary_indices is None:
            active_mask = mask.to(device=xyz.device, dtype=torch.bool)
            # Compact the row mask once, preserving input order for equal-depth splats.
            active_indices = torch.nonzero(active_mask, as_tuple=False).flatten()
        else:
            active_indices = auxiliary_indices
        (rendered_image, masked_radii, median_depth, render_alpha, rendered_normal,
         masked_metric_counts, render_alpha_is_native) = rasterize(active_indices=active_indices)
        radii = torch.zeros(
            (xyz.shape[0],),
            dtype=masked_radii.dtype,
            device=xyz.device,
        )
        if active_indices.numel() == masked_radii.numel():
            radii[active_indices] = masked_radii
        metric_counts = None
        if masked_metric_counts is not None:
            metric_counts = torch.zeros_like(radii, dtype=torch.int32)
            metric_counts[active_indices] = masked_metric_counts
        n_touched = (radii > 0).to(torch.int32)
    else:
        (rendered_image, radii, median_depth, render_alpha, rendered_normal,
         metric_counts, render_alpha_is_native) = rasterize()
        n_touched = (radii > 0).to(torch.int32)

    if calibrated_pixel_centers:
        announce_calibrated_projection(
            viewpoint_camera.image_width, viewpoint_camera.image_height
        )

    # Those Gaussians that were frustum culled or had a radius of 0 were not visible.
    # They will be excluded from value updates used in the splitting criteria.
    return {
        "render": rendered_image,
        "viewspace_points": screenspace_points,
        "visibility_filter": radii > 0,
        "radii": radii,
        "depth": median_depth,
        "opacity": render_alpha,
        "median_depth": median_depth,
        "render_alpha": render_alpha,
        "render_alpha_is_native": render_alpha_is_native,
        "mask": render_alpha,
        "normal": rendered_normal,
        "n_touched": n_touched,
        "metric_counts": metric_counts,
    }


_auxiliary_rasterization = getattr(_native_rasterizer, "SUPPORTS_AUXILIARY_RASTERIZATION", True)
render.supports_loss_roi = _auxiliary_rasterization and _supports_keyword(
    GaussianRasterizationSettings, "loss_roi")
render.supports_color_only = _supports_keyword(GaussianRasterizationSettings, "require_depth")
render.supports_visibility_only = getattr(_native_rasterizer, "SUPPORTS_VISIBILITY_RADII", False)
render.supports_geometry_replay = _auxiliary_rasterization and _supports_keyword(
    GaussianRasterizationSettings, "geometry_replay")


def render_fixed_camera(*args, **kwargs):
    """Mapping render: retain Gaussian gradients and omit camera-pose graphs.

    Pending pose increments are folded into cached camera matrices. Tracking
    and pose BA keep calling ``render`` to obtain their camera gradients.
    """
    kwargs["fixed_camera"] = True
    return render(*args, **kwargs)


# The mapper uses this camera-fixed entry point with the same native backend.
render_fixed_camera.supports_loss_roi = render.supports_loss_roi
render_fixed_camera.supports_auxiliary_visibility = render.supports_loss_roi
render_fixed_camera.supports_color_only = render.supports_color_only
render_fixed_camera.supports_visibility_only = render.supports_visibility_only
render_fixed_camera.supports_geometry_replay = render.supports_geometry_replay
