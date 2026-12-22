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

from typing import NamedTuple
import torch.nn as nn
import torch
from . import _C

# ROI and geometry replay were added to the same extension ABI.
SUPPORTS_AUXILIARY_RASTERIZATION = hasattr(_C, "replay_gaussian_colors")
SUPPORTS_VISIBILITY_RADII = hasattr(_C, "rasterize_gaussian_radii")


def cpu_deep_copy_tuple(input_tuple):
    copied_tensors = [item.cpu().clone() if isinstance(item, torch.Tensor) else item for item in input_tuple]
    return tuple(copied_tensors)


def rasterize_gaussians(
    means3D,
    means2D,
    sh,
    sg_axis,
    sg_sharpness,
    sg_color,
    colors_precomp,
    opacities,
    scales,
    rotations,
    cov3Ds_precomp,
    raster_settings,
):
    return _RasterizeGaussians.apply(
        means3D,
        means2D,
        sh,
        sg_axis,
        sg_sharpness,
        sg_color,
        colors_precomp,
        opacities,
        scales,
        rotations,
        cov3Ds_precomp,
        raster_settings,
    )


class _RasterizeGaussians(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        means3D,
        means2D,
        sh,
        sg_axis,
        sg_sharpness,
        sg_color,
        colors_precomp,
        opacities,
        scales,
        rotations,
        cov3Ds_precomp,
        raster_settings,
    ):

        # Restructure arguments the way that the C++ lib expects them
        args = (
            raster_settings.bg,
            means3D,
            colors_precomp,
            opacities,
            scales,
            rotations,
            cov3Ds_precomp,
            sh,
            sg_axis,
            sg_sharpness,
            sg_color,
            raster_settings.sh_degree,
            raster_settings.sg_degree,
            raster_settings.scale_modifier,
            raster_settings.viewmatrix,
            raster_settings.projmatrix,
            raster_settings.tanfovx,
            raster_settings.tanfovy,
            raster_settings.kernel_size,
            raster_settings.image_height,
            raster_settings.image_width,
            raster_settings.campos,
            raster_settings.prefiltered,
            raster_settings.require_depth,
            raster_settings.debug,
            getattr(raster_settings, "calibrated_pixel_centers", False),
        )

        holder = None
        if SUPPORTS_AUXILIARY_RASTERIZATION:
            args += (raster_settings.loss_roi,)
            holder = raster_settings.geometry_replay
        reuse = holder is not None and "buffers" in holder
        if holder is not None:
            geometry_layout = (
                means3D.shape[0], means3D.device, raster_settings.image_height,
                raster_settings.image_width, tuple(raster_settings.loss_roi),
                raster_settings.tanfovx, raster_settings.tanfovy,
                raster_settings.calibrated_pixel_centers,
            )
        if reuse:
            num_rendered, radii, geomBuffer, binningBuffer, old_tile_buffer = holder["buffers"]
            if (raster_settings.require_depth or holder["layout"] != geometry_layout
                    or colors_precomp.shape != (geometry_layout[0], 3)):
                raise ValueError("Replay must use matching image geometry and explicit RGB without depth")
            color, alpha, normal, mdepth, imgBuffer, tileBuffer = _C.replay_gaussian_colors(
                raster_settings.bg, colors_precomp, geomBuffer, binningBuffer, old_tile_buffer,
                num_rendered, raster_settings.image_width, raster_settings.image_height,
                raster_settings.tanfovx, raster_settings.tanfovy,
                raster_settings.viewmatrix, raster_settings.projmatrix, raster_settings.debug,
                raster_settings.calibrated_pixel_centers)
        else:
            # Invoke C++/CUDA rasterizer
            if raster_settings.debug:
                cpu_args = cpu_deep_copy_tuple(args)  # Copy them before they can be corrupted
                try:
                    num_rendered, color, alpha, normal, mdepth, radii, geomBuffer, binningBuffer, imgBuffer, tileBuffer = _C.rasterize_gaussians(*args)
                except Exception as ex:
                    torch.save(cpu_args, "snapshot_fw.dump")
                    print("\nAn error occured in forward. Please forward snapshot_fw.dump for debugging.")
                    raise ex
            else:
                num_rendered, color, alpha, normal, mdepth, radii, geomBuffer, binningBuffer, imgBuffer, tileBuffer = _C.rasterize_gaussians(*args)

            if holder is not None:
                holder["layout"] = geometry_layout
                holder["buffers"] = (num_rendered, radii, geomBuffer, binningBuffer, tileBuffer)
        # Keep relevant tensors for backward
        ctx.raster_settings = raster_settings
        ctx.num_rendered = num_rendered
        ctx.save_for_backward(
            means3D,
            colors_precomp,
            opacities,
            scales,
            rotations,
            cov3Ds_precomp,
            sh,
            sg_axis,
            sg_sharpness,
            sg_color,
            alpha,
            normal,
            mdepth,
            radii,
            geomBuffer,
            binningBuffer,
            imgBuffer,
            tileBuffer,
        )
        return color, radii, mdepth, alpha, normal

    @staticmethod
    def backward(ctx, grad_color, grad_radii, grad_mdepth, grad_alpha, grad_normal):
        # Restore necessary values from context
        num_rendered = ctx.num_rendered
        raster_settings = ctx.raster_settings
        (
            means3D,
            colors_precomp,
            opacities,
            scales,
            rotations,
            cov3Ds_precomp,
            sh,
            sg_axis,
            sg_sharpness,
            sg_color,
            alpha,
            normal,
            mdepth,
            radii,
            geomBuffer,
            binningBuffer,
            imgBuffer,
            tileBuffer,
        ) = ctx.saved_tensors

        # Restructure args as C++ method expects them
        args = (
            raster_settings.bg,
            means3D,
            colors_precomp,
            opacities,
            scales,
            rotations,
            cov3Ds_precomp,
            sh,
            sg_axis,
            sg_sharpness,
            sg_color,
            raster_settings.sh_degree,
            raster_settings.sg_degree,
            raster_settings.scale_modifier,
            raster_settings.viewmatrix,
            raster_settings.projmatrix,
            raster_settings.tanfovx,
            raster_settings.tanfovy,
            raster_settings.kernel_size,
            grad_color,
            grad_mdepth,
            grad_alpha,
            grad_normal,
            alpha,
            normal,
            mdepth,
            raster_settings.campos,
            radii,
            geomBuffer,
            num_rendered,
            binningBuffer,
            imgBuffer,
            tileBuffer,
            raster_settings.require_depth,
            raster_settings.debug,
            getattr(raster_settings, "calibrated_pixel_centers", False),
        )

        # Compute gradients for relevant tensors by invoking backward method
        if raster_settings.debug:
            cpu_args = cpu_deep_copy_tuple(args)  # Copy them before they can be corrupted
            try:
                (
                    grad_means2D,
                    grad_colors_precomp,
                    grad_opacities,
                    grad_means3D,
                    grad_cov3Ds_precomp,
                    grad_sh,
                    grad_sg_axis,
                    grad_sg_sharpness,
                    grad_sg_color,
                    grad_scales,
                    grad_rotations,
                ) = _C.rasterize_gaussians_backward(*args)
            except Exception as ex:
                torch.save(cpu_args, "snapshot_bw.dump")
                print("\nAn error occured in backward. Writing snapshot_bw.dump for debugging.\n")
                raise ex
        else:
            (
                grad_means2D,
                grad_colors_precomp,
                grad_opacities,
                grad_means3D,
                grad_cov3Ds_precomp,
                grad_sh,
                grad_sg_axis,
                grad_sg_sharpness,
                grad_sg_color,
                grad_scales,
                grad_rotations,
            ) = _C.rasterize_gaussians_backward(*args)

        grads = (
            grad_means3D,
            grad_means2D,
            grad_sh,
            grad_sg_axis,
            grad_sg_sharpness,
            grad_sg_color,
            grad_colors_precomp,
            grad_opacities,
            grad_scales,
            grad_rotations,
            grad_cov3Ds_precomp,
            None,
        )
        return grads


class GaussianRasterizationSettings(NamedTuple):
    image_height: int
    image_width: int
    tanfovx: float
    tanfovy: float
    kernel_size: float
    bg: torch.Tensor
    scale_modifier: float
    viewmatrix: torch.Tensor
    projmatrix: torch.Tensor
    sh_degree: int
    sg_degree: int
    campos: torch.Tensor
    prefiltered: bool
    require_depth: bool
    debug: bool
    calibrated_pixel_centers: bool = False
    loss_roi: tuple = (0, 0, 0, 0)
    geometry_replay: object = None


class GaussianRasterizer(nn.Module):
    def __init__(self, raster_settings):
        super().__init__()
        self.raster_settings = raster_settings

    def markVisible(self, positions):
        # Mark visible points (based on frustum culling for camera) with a boolean
        with torch.no_grad():
            raster_settings = self.raster_settings
            visible = _C.mark_visible(positions, raster_settings.viewmatrix, raster_settings.projmatrix)

        return visible

    @torch.no_grad()
    def visibility_radii(self, means3D, scales=None, rotations=None, cov3D_precomp=None):
        """Return exact full-render projected radii without pixel composition."""
        if not SUPPORTS_VISIBILITY_RADII:
            raise RuntimeError("Selected rasterizer has no native visibility radius query")
        settings = self.raster_settings
        empty = means3D.new_empty(0)
        return _C.rasterize_gaussian_radii(
            means3D, empty if scales is None else scales, empty if rotations is None else rotations,
            empty if cov3D_precomp is None else cov3D_precomp, settings.viewmatrix, settings.projmatrix,
            settings.scale_modifier, settings.tanfovx, settings.tanfovy, settings.kernel_size,
            settings.image_height, settings.image_width, settings.prefiltered,
        )

    def forward(
        self,
        means3D,
        means2D,
        opacities,
        shs=None,
        sg_axis=None,
        sg_sharpness=None,
        sg_color=None,
        colors_precomp=None,
        scales=None,
        rotations=None,
        cov3Ds_precomp=None,
    ):

        raster_settings = self.raster_settings

        if (shs is None and colors_precomp is None) or (shs is not None and colors_precomp is not None):
            raise Exception("Please provide excatly one of either SHs or precomputed colors!")

        if ((scales is None or rotations is None) and cov3Ds_precomp is None) or (
            (scales is not None or rotations is not None) and cov3Ds_precomp is not None
        ):
            raise Exception("Please provide exactly one of either scale/rotation pair or precomputed 3D covariance!")

        if shs is None:
            shs = torch.Tensor([])
        if colors_precomp is None:
            colors_precomp = torch.Tensor([])

        if scales is None:
            scales = torch.Tensor([])
        if rotations is None:
            rotations = torch.Tensor([])
        if cov3Ds_precomp is None:
            cov3Ds_precomp = torch.Tensor([])

        # Invoke C++/CUDA rasterization routine
        return rasterize_gaussians(
            means3D,
            means2D,
            shs,
            sg_axis,
            sg_sharpness,
            sg_color,
            colors_precomp,
            opacities,
            scales,
            rotations,
            cov3Ds_precomp,
            raster_settings,
        )

    def evaluate_transmittance(
        self,
        points3D,
        means3D,
        opacities,
        scales=None,
        rotations=None,
        cov3Ds_precomp=None,
    ):

        raster_settings = self.raster_settings

        if ((scales is None or rotations is None) and cov3Ds_precomp is None) or (
            (scales is not None or rotations is not None) and cov3Ds_precomp is not None
        ):
            raise Exception("Please provide exactly one of either scale/rotation pair or precomputed 3D covariance!")

        if scales is None:
            scales = torch.Tensor([])
        if rotations is None:
            rotations = torch.Tensor([])
        if cov3Ds_precomp is None:
            cov3Ds_precomp = torch.Tensor([])

        # Invoke C++/CUDA rasterization routine
        # Restructure arguments the way that the C++ lib expects them
        args = (
            points3D,
            means3D,
            opacities,
            scales,
            rotations,
            raster_settings.scale_modifier,
            cov3Ds_precomp,
            raster_settings.viewmatrix,
            raster_settings.projmatrix,
            raster_settings.tanfovx,
            raster_settings.tanfovy,
            0.0,
            raster_settings.image_height,
            raster_settings.image_width,
            raster_settings.campos,
            raster_settings.prefiltered,
            raster_settings.debug,
        )

        # Invoke C++/CUDA rasterizer
        if raster_settings.debug:
            cpu_args = cpu_deep_copy_tuple(args)  # Copy them before they can be corrupted
            try:
                num_rendered, transmittance, inside = _C.evaluate_transmittance_from_signle_view(*args)
            except Exception as ex:
                torch.save(cpu_args, "snapshot_fw.dump")
                print("\nAn error occured in forward. Please forward snapshot_fw.dump for debugging.")
                raise ex
        else:
            num_rendered, transmittance, inside = _C.evaluate_transmittance_from_signle_view(*args)

        return transmittance, inside

    def evaluate_sdf(
        self,
        points3D,
        means3D,
        opacities,
        scales=None,
        rotations=None,
        cov3Ds_precomp=None,
    ):

        raster_settings = self.raster_settings

        if ((scales is None or rotations is None) and cov3Ds_precomp is None) or (
            (scales is not None or rotations is not None) and cov3Ds_precomp is not None
        ):
            raise Exception("Please provide exactly one of either scale/rotation pair or precomputed 3D covariance!")

        if scales is None:
            scales = torch.Tensor([])
        if rotations is None:
            rotations = torch.Tensor([])
        if cov3Ds_precomp is None:
            cov3Ds_precomp = torch.Tensor([])

        # Invoke C++/CUDA rasterization routine
        # Restructure arguments the way that the C++ lib expects them
        args = (
            points3D,
            means3D,
            opacities,
            scales,
            rotations,
            raster_settings.scale_modifier,
            cov3Ds_precomp,
            raster_settings.viewmatrix,
            raster_settings.projmatrix,
            raster_settings.tanfovx,
            raster_settings.tanfovy,
            0.0,
            raster_settings.image_height,
            raster_settings.image_width,
            raster_settings.campos,
            raster_settings.prefiltered,
            raster_settings.debug,
        )

        # Invoke C++/CUDA rasterizer
        if raster_settings.debug:
            cpu_args = cpu_deep_copy_tuple(args)  # Copy them before they can be corrupted
            try:
                num_rendered, depth, sdf, inside = _C.evaluate_sdf_from_signle_view(*args)
            except Exception as ex:
                torch.save(cpu_args, "snapshot_fw.dump")
                print("\nAn error occured in forward. Please forward snapshot_fw.dump for debugging.")
                raise ex
        else:
            num_rendered, depth, sdf, inside = _C.evaluate_sdf_from_signle_view(*args)

        return depth, sdf, inside
    
    def evaluate_color(
        self,
        points3D,
        means3D,
        shs,
        sg_axis,
        sg_sharpness,
        sg_color,
        colors_precomp,
        opacities,
        scales,
        rotations,
        cov3Ds_precomp,
    ):
        raster_settings = self.raster_settings

        if (shs is None and colors_precomp is None) or (shs is not None and colors_precomp is not None):
            raise Exception("Please provide excatly one of either SHs or precomputed colors!")

        if ((scales is None or rotations is None) and cov3Ds_precomp is None) or (
            (scales is not None or rotations is not None) and cov3Ds_precomp is not None
        ):
            raise Exception("Please provide exactly one of either scale/rotation pair or precomputed 3D covariance!")

        if shs is None:
            shs = torch.Tensor([])
        if colors_precomp is None:
            colors_precomp = torch.Tensor([])

        if scales is None:
            scales = torch.Tensor([])
        if rotations is None:
            rotations = torch.Tensor([])
        if cov3Ds_precomp is None:
            cov3Ds_precomp = torch.Tensor([])

        # Invoke C++/CUDA rasterization routine
        # Restructure arguments the way that the C++ lib expects them
        args = (
            points3D,
            raster_settings.bg,
            means3D,
            colors_precomp,
            opacities,
            scales,
            rotations,
            cov3Ds_precomp,
            shs,
            sg_axis,
            sg_sharpness,
            sg_color,
            raster_settings.sh_degree,
            raster_settings.sg_degree,
            raster_settings.scale_modifier,
            raster_settings.viewmatrix,
            raster_settings.projmatrix,
            raster_settings.tanfovx,
            raster_settings.tanfovy,
            0.0,
            raster_settings.image_height,
            raster_settings.image_width,
            raster_settings.campos,
            raster_settings.prefiltered,
            raster_settings.debug,
        )

        # Invoke C++/CUDA rasterizer
        if raster_settings.debug:
            cpu_args = cpu_deep_copy_tuple(args)  # Copy them before they can be corrupted
            try:
                num_rendered, color, inside = _C.evaluate_color_from_signle_view(*args)
            except Exception as ex:
                torch.save(cpu_args, "snapshot_fw.dump")
                print("\nAn error occured in forward. Please forward snapshot_fw.dump for debugging.")
                raise ex
        else:
            num_rendered, color, inside = _C.evaluate_color_from_signle_view(*args)

        return color, inside

    def sample_depth(self, points3D, means3D, opacities, scales=None, rotations=None, cov3Ds_precomp=None):
        if getattr(self.raster_settings, "calibrated_pixel_centers", False):
            raise NotImplementedError(
                "Calibrated pixel centers currently support the primary render path; sample_depth uses legacy rays"
            )
        if ((scales is None or rotations is None) and cov3Ds_precomp is None) or (
            (scales is not None or rotations is not None) and cov3Ds_precomp is not None
        ):
            raise Exception("Please provide exactly one of either scale/rotation pair or precomputed 3D covariance!")

        if scales is None:
            scales = torch.Tensor([])
        if rotations is None:
            rotations = torch.Tensor([])
        if cov3Ds_precomp is None:
            cov3Ds_precomp = torch.Tensor([])
        raster_settings = self.raster_settings
        return _SampleDepth.apply(points3D, means3D, opacities, scales, rotations, cov3Ds_precomp, raster_settings)


class _SampleDepth(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        points3D,
        means3D,
        opacities,
        scales,
        rotations,
        cov3Ds_precomp,
        raster_settings,
    ):

        # Invoke C++/CUDA rasterization routine
        # Restructure arguments the way that the C++ lib expects them
        args = (
            points3D,
            means3D,
            opacities,
            scales,
            rotations,
            raster_settings.scale_modifier,
            cov3Ds_precomp,
            raster_settings.viewmatrix,
            raster_settings.projmatrix,
            raster_settings.tanfovx,
            raster_settings.tanfovy,
            0.0,
            raster_settings.image_height,
            raster_settings.image_width,
            raster_settings.campos,
            raster_settings.prefiltered,
            raster_settings.debug,
        )

        # Invoke C++/CUDA rasterizer
        if raster_settings.debug:
            cpu_args = cpu_deep_copy_tuple(args)  # Copy them before they can be corrupted
            try:
                (
                    num_rendered,
                    num_points,
                    num_duplicated_tiles,
                    camera_points,
                    inside,
                    geomBuffer,
                    binningBuffer,
                    pointBuffer,
                    pointBinningBuffer,
                    tileBuffer,
                    duplicatedTileBuffer,
                ) = _C.sample_rasterized_depth(*args)
            except Exception as ex:
                torch.save(cpu_args, "snapshot_fw.dump")
                print("\nAn error occured in forward. Please forward snapshot_fw.dump for debugging.")
                raise ex
        else:
            (
                num_rendered,
                num_points,
                num_duplicated_tiles,
                camera_points,
                inside,
                geomBuffer,
                binningBuffer,
                pointBuffer,
                pointBinningBuffer,
                tileBuffer,
                duplicatedTileBuffer,
            ) = _C.sample_rasterized_depth(*args)

        ctx.raster_settings = raster_settings
        ctx.num_rendered = num_rendered
        ctx.num_points = num_points
        ctx.num_duplicated_tiles = num_duplicated_tiles
        ctx.save_for_backward(
            points3D,
            means3D,
            opacities,
            scales,
            rotations,
            cov3Ds_precomp,
            inside,
            geomBuffer,
            binningBuffer,
            pointBuffer,
            pointBinningBuffer,
            tileBuffer,
            duplicatedTileBuffer,
        )
        return camera_points, inside

    @staticmethod
    def backward(ctx, grad_camera_points, grad_inside):
        num_rendered = ctx.num_rendered
        num_points = ctx.num_points
        num_duplicated_tiles = ctx.num_duplicated_tiles
        raster_settings = ctx.raster_settings
        (
            points3D,
            means3D,
            opacities,
            scales,
            rotations,
            cov3Ds_precomp,
            inside,
            geomBuffer,
            binningBuffer,
            pointBuffer,
            pointBinningBuffer,
            tileBuffer,
            duplicatedTileBuffer,
        ) = ctx.saved_tensors

        # Restructure args as C++ method expects them
        args = (
            points3D,
            means3D,
            opacities,
            scales,
            rotations,
            raster_settings.scale_modifier,
            cov3Ds_precomp,
            raster_settings.viewmatrix,
            raster_settings.projmatrix,
            inside,
            grad_camera_points,
            raster_settings.tanfovx,
            raster_settings.tanfovy,
            raster_settings.kernel_size,
            raster_settings.image_height,
            raster_settings.image_width,
            raster_settings.campos,
            geomBuffer,
            binningBuffer,
            pointBuffer,
            pointBinningBuffer,
            tileBuffer,
            duplicatedTileBuffer,
            num_rendered,
            num_points,
            num_duplicated_tiles,
            raster_settings.prefiltered,
            raster_settings.debug,
        )

        # Compute gradients for relevant tensors by invoking backward method
        if raster_settings.debug:
            cpu_args = cpu_deep_copy_tuple(args)  # Copy them before they can be corrupted
            try:
                grad_opacities, grad_means3D, grad_cov3Ds_precomp, grad_scales, grad_rotations, grad_points3D = _C.sample_rasterized_depth_backward(
                    *args
                )
            except Exception as ex:
                torch.save(cpu_args, "snapshot_bw.dump")
                print("\nAn error occured in backward. Writing snapshot_bw.dump for debugging.\n")
                raise ex
        else:
            grad_opacities, grad_means3D, grad_cov3Ds_precomp, grad_scales, grad_rotations, grad_points3D = _C.sample_rasterized_depth_backward(*args)

        grads = (
            grad_points3D,
            grad_means3D,
            grad_opacities,
            grad_scales,
            grad_rotations,
            grad_cov3Ds_precomp,
            None,
        )
        return grads
