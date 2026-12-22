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

#ifndef CUDA_RASTERIZER_CONFIG_H_INCLUDED
#define CUDA_RASTERIZER_CONFIG_H_INCLUDED

#define MEDIAN_DEPTH_INIT

#ifndef CONIC_COOPERATIVE_WIDE_CULL
#define CONIC_COOPERATIVE_WIDE_CULL 0
#endif
#if CONIC_COOPERATIVE_WIDE_CULL != 0 && CONIC_COOPERATIVE_WIDE_CULL != 1
#error "CONIC_COOPERATIVE_WIDE_CULL must be 0 or 1"
#endif

#ifndef CONIC_WIDE_TILE_MASK_CACHE
#define CONIC_WIDE_TILE_MASK_CACHE 0
#endif
#if CONIC_WIDE_TILE_MASK_CACHE != 0 && CONIC_WIDE_TILE_MASK_CACHE != 1
#error "CONIC_WIDE_TILE_MASK_CACHE must be 0 or 1"
#endif
#if CONIC_COOPERATIVE_WIDE_CULL && !CONIC_WIDE_TILE_MASK_CACHE
#error "CONIC_COOPERATIVE_WIDE_CULL requires CONIC_WIDE_TILE_MASK_CACHE"
#endif

constexpr unsigned CONIC_WIDE_MASK_SLOTS = 1024;
constexpr unsigned CONIC_WIDE_MASK_WORDS = 32;

#ifndef CONIC_INTEGER_GLOBAL_SCHUR
#define CONIC_INTEGER_GLOBAL_SCHUR 0
#endif
#if CONIC_INTEGER_GLOBAL_SCHUR != 0 && CONIC_INTEGER_GLOBAL_SCHUR != 1
#error "CONIC_INTEGER_GLOBAL_SCHUR must be 0 or 1"
#endif

// Private opt-in reuse of the preprocess tile-admission decisions. Bit 63
// marks a complete cached bbox (at most 63 tiles); bits 0..62 are y/x ordered.
#ifndef CONIC_TILE_MASK_CACHE
#define CONIC_TILE_MASK_CACHE 0
#endif
#if CONIC_TILE_MASK_CACHE != 0 && CONIC_TILE_MASK_CACHE != 1
#error "CONIC_TILE_MASK_CACHE must be 0 or 1"
#endif
#if CONIC_WIDE_TILE_MASK_CACHE && !CONIC_TILE_MASK_CACHE
#error "CONIC_WIDE_TILE_MASK_CACHE requires CONIC_TILE_MASK_CACHE"
#endif


// Experimental private builds opt in explicitly; ordinary builds keep the
// original image-buffer prefix and uncached median traversal.
#ifndef MEDIAN_CONTRIBUTOR_CACHE_CAPACITY
#define MEDIAN_CONTRIBUTOR_CACHE_CAPACITY 0
#endif
#if MEDIAN_CONTRIBUTOR_CACHE_CAPACITY < 0 || MEDIAN_CONTRIBUTOR_CACHE_CAPACITY > 2147483647
#error "MEDIAN_CONTRIBUTOR_CACHE_CAPACITY must be a nonnegative int"
#endif

// Optional private backward replay; disabled builds keep the original
// reverse gradient traversal even when the forward-owned cache is present.
#ifndef REVERSE_WARP_CONTRIBUTOR_CACHE
#define REVERSE_WARP_CONTRIBUTOR_CACHE 0
#endif
#if REVERSE_WARP_CONTRIBUTOR_CACHE != 0 && REVERSE_WARP_CONTRIBUTOR_CACHE != 1
#error "REVERSE_WARP_CONTRIBUTOR_CACHE must be 0 or 1"
#endif

#if (defined(MEDIAN_DEPTH_INIT) + defined(MEAN_DEPTH_INIT) + defined(MOST_VISIBLE_INIT)) != 1
#error "Must define exactly one of MEDIAN_DEPTH_INIT / MEAN_DEPTH_INIT / MOST_VISIBLE_INIT"
#endif

constexpr int NUM_CHANNELS        = 3;
constexpr int BLOCK_X             = 16;
constexpr int BLOCK_Y             = 16;
constexpr int BLOCK_SIZE          = BLOCK_X * BLOCK_Y;
constexpr int SAMPLE_BATCH_SIZE   = 2;
constexpr float NEAR_PLANE        = 0.2f;
constexpr float FAR_PLANE         = 100.f;
constexpr float NORMALIZE_EPS     = 1.0E-12F;
constexpr float MIN_TRANSMITTANCE = 0.45f;
constexpr int SPLIT               = 8;

constexpr float SAMPLE_RANGE   = 0.4f;
constexpr int SPLIT_ITERATIONS = 5;

constexpr float SAMPLE_RANGE_TESTING   = 100.f;
constexpr int SPLIT_ITERATIONS_TESTING = 8;



#endif
