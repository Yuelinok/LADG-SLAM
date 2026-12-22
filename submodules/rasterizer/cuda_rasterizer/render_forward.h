/*
 * Copyright (C) 2023, Inria
 * GRAPHDECO research group, https://team.inria.fr/graphdeco
 * All rights reserved.
 *
 * This software is free for non-commercial, research and evaluation use
 * under the terms of the LICENSE.md file.
 *
 * For inquiries contact  george.drettakis@inria.fr
 */

#ifndef CUDA_RASTERIZER_FORWARD_H_INCLUDED
#define CUDA_RASTERIZER_FORWARD_H_INCLUDED

#include "cuda_runtime.h"
#include "device_launch_parameters.h"
#include <cuda.h>
#define GLM_FORCE_CUDA
#include <glm/glm.hpp>

namespace FORWARD {
// Produce the full-view per-row radii using the same projection as preprocess.
void preprocess_radii(
    int count, const float* means3D, const glm::vec3* scales, const float4* rotations,
    const float* cov3D, float scale_modifier, const float* viewmatrix, const float* projmatrix,
    int width, int height, float tan_fovx, float tan_fovy, float kernel_size, bool prefiltered,
    int* radii, cudaStream_t stream);

// Perform initial steps for each Gaussian prior to rasterization.
void preprocess(
    const int P, int SHD, int SHM, int SGD, int SGM,
    const float* means3D,
    const float* colors_precomp,
    const float* opacities,
    const glm::vec3* scales,
    const float4* rotations,
    const float* cov3D_precomp,
    const float* shs,
    const float* sg_axis,
    const float* sg_sharpness,
    const float* sg_color,
    const float scale_modifier,
    const float* viewmatrix,
    const float* projmatrix,
    const glm::vec3* cam_pos,
    const int W, const int H,
    const float focal_x, const float focal_y,
    const float tan_fovx, const float tan_fovy,
    const float kernel_size,
    int* radii,
    bool* clamped,
    float2* means2D,
    float* depths,
    float4* ray_planes,
    float3* normals,
    float* rgb,
    float4* conic_opacity,
    const dim3 grid,
    uint32_t* tiles_touched,
    bool prefiltered = false,
    bool integer_pixels = false,
    uint64_t* tile_masks = nullptr,
    uint32_t* wide_mask_count = nullptr,
    uint64_t* wide_tile_masks = nullptr,
    uint32_t* wide_gaussian_ids = nullptr,
    uint4 roi = {0, 0, 0, 0});

// Main rasterization method.
void render(
    const dim3 grid, dim3 block,
    const uint2* ranges,
    const uint32_t* point_list,
    int W, int H,
    const float2* means2D,
    const float4* conic_opacity,
    const float* colors,
    const float4* ray_planes,
    const float3* normals,
    const float focal_x,
    const float focal_y,
    uint32_t* n_contrib,
    uint32_t* max_contributor,
    const float* bg_color,
    float* out_color,
    float* out_alpha,
    float* out_normal,
    float* out_mdepth,
    float* normal_length,
    bool require_depth,
    uint32_t* median_contrib_count,
    uint32_t* median_contrib_indices,
    int median_cache_capacity,
    const float* viewmatrix, const float* projmatrix,
    bool calibrated_pixel_centers);
} // namespace FORWARD

#endif
