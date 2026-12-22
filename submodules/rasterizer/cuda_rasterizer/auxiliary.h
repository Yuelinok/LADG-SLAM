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

#ifndef CUDA_RASTERIZER_AUXILIARY_H_INCLUDED
#define CUDA_RASTERIZER_AUXILIARY_H_INCLUDED

#include "config.h"
#include "stdio.h"
#include <glm/glm.hpp>
#include <type_traits>

// R25 is opt-in and leaves public tensor/wrapper ABI unchanged.
#ifndef CONSERVATIVE_CONIC_TILE_CULL
#define CONSERVATIVE_CONIC_TILE_CULL 0
#endif
#if CONSERVATIVE_CONIC_TILE_CULL
// Only the documented bounded finite domain is culled; all other inputs keep
// the original square tile list.  See R25 proof note for the arithmetic bound.
struct ConservativeConicTile {
    double a, b, c, minus_b_over_a, minus_b_over_c, q_cut, beta_lower, beta_x_lower, lambda_lower;
    bool opacity_invisible;
    float2 mean;
    bool supported;
};
__forceinline__ __device__ ConservativeConicTile prepareConicTile(float2 mean, float4 co, int W, int H, bool integer_pixels = false) {
    ConservativeConicTile q;
    q.mean = mean;
    q.a = co.x; q.b = co.y; q.c = co.z;
    const double determinant = q.a * q.c - q.b * q.b;
    q.supported = W > 0 && H > 0 && W <= (1 << 20) && H <= (1 << 20)
        && isfinite(mean.x) && isfinite(mean.y) && fabsf(mean.x) <= 0x1p20f && fabsf(mean.y) <= 0x1p20f
        && isfinite(co.x) && isfinite(co.y) && isfinite(co.z) && isfinite(co.w)
        && q.a >= 0x1p-40 && q.a <= 0x1p40 && q.c >= 0x1p-40 && q.c <= 0x1p40
        && (co.y == 0.f || (fabs(q.b) >= 0x1p-40 && fabs(q.b) <= 0x1p40))
        && determinant > 0. && co.w >= 0.f && co.w <= 1.f;
    q.minus_b_over_a = q.supported ? -q.b / q.a : 0.;
    q.minus_b_over_c = q.supported ? -q.b / q.c : 0.;
    q.opacity_invisible = q.supported && co.w <= 0x1p-8f;
    q.q_cut = 12.;
    q.beta_lower = q.beta_x_lower = q.lambda_lower = 0.;
    if (integer_pixels && q.supported && !q.opacity_invisible) {
        const double det_lower = fmax(0., __dsub_rd(__dmul_rd(q.a, q.c), __dmul_ru(q.b, q.b)));
        q.beta_lower = __ddiv_rd(det_lower, q.a);
#if CONIC_INTEGER_GLOBAL_SCHUR
        q.beta_x_lower = __ddiv_rd(det_lower, q.c);
#endif
        q.lambda_lower = __ddiv_rd(det_lower, __dadd_ru(q.a, q.c));
    }
    if (q.supported && !q.opacity_invisible) {
        // For positive normal opacity >2^-8, compute exact ceil(log2(o))
        // from exponent/mantissa bits, without a logarithm or approximation.
        const unsigned bits = __float_as_uint(co.w);
        const int ceil_exponent = static_cast<int>((bits >> 23) & 255) - 127
            + ((bits & 0x7fffffU) != 0U);
        // nextUp(binary64(log(2))) and directed multiplication ensure
        // q_cut >= 2*(ceil_exponent+8)*real(log(2)).
        q.q_cut = __dmul_ru(2. * (ceil_exponent + 8), 0x1.62e42fefa39f0p-1);
    }
    return q;
}
__forceinline__ __device__ double conicTileValue(const ConservativeConicTile& q, double x, double y) {
    return q.a * x * x + 2. * q.b * x * y + q.c * y * y;
}
__forceinline__ __device__ bool conicTileMayContribute(const ConservativeConicTile& q, int tx, int ty, int W, int H) {
    if (!q.supported) return true;
    if (q.opacity_invisible) return false;
    // RGB has integer pixels.  Public sample APIs have continuous projected
    // points assigned by round((p+.5)/BLOCK).  One extra pixel on either side
    // covers that assignment's float rounding at dimensions <=2^20.
    const float pxlo = static_cast<float>(max(0, tx * BLOCK_X - 1));
    const float pxhi = static_cast<float>(min(W - 1, (tx + 1) * BLOCK_X));
    const float pylo = static_cast<float>(max(0, ty * BLOCK_Y - 1));
    const float pyhi = static_cast<float>(min(H - 1, (ty + 1) * BLOCK_Y));
    // Explicit double outward padding also encloses any flushed binary32
    // subnormal subtraction operands/results under --use_fast_math -ftz.
    const double xl = __dadd_rd(static_cast<double>(__fsub_rd(q.mean.x, pxhi)), -0x1p-100);
    const double xh = __dadd_ru(static_cast<double>(__fsub_ru(q.mean.x, pxlo)), 0x1p-100);
    const double yl = __dadd_rd(static_cast<double>(__fsub_rd(q.mean.y, pyhi)), -0x1p-100);
    const double yh = __dadd_ru(static_cast<double>(__fsub_ru(q.mean.y, pylo)), 0x1p-100);
    if (xl <= 0. && xh >= 0. && yl <= 0. && yh >= 0.) return true;
    const double y0 = fmin(yh, fmax(yl, q.minus_b_over_c * xl));
    const double y1 = fmin(yh, fmax(yl, q.minus_b_over_c * xh));
    const double x0 = fmin(xh, fmax(xl, q.minus_b_over_a * yl));
    const double x1 = fmin(xh, fmax(xl, q.minus_b_over_a * yh));
    const double minimum = fmin(fmin(conicTileValue(q, xl, y0), conicTileValue(q, xh, y1)),
                                fmin(conicTileValue(q, x0, yl), conicTileValue(q, x1, yh)));
    const double mx = fmax(fabs(xl), fabs(xh)), my = fmax(fabs(yl), fabs(yh));
    const double sum_abs = q.a * mx * mx + 2. * fabs(q.b) * mx * my + q.c * my * my;
    // 2^-19 exceeds gamma_16(binary32) and all binary64 minimizer/evaluation
    // error here. 2^-80 covers flushed intermediates. With o<=2^E and
    // power<-(E+8)*ln(2), ideal alpha<1/256. Documented __expf error
    // and final rounding stay strictly below1/255; see dyadic proof note.
    return !(minimum > q.q_cut + 0x1p-19 * sum_abs + 0x1p-80);
}

// Render-only lattice test. Public sample callers retain the continuous test.
__forceinline__ __device__ bool conicIntegerTileMayContribute(const ConservativeConicTile& q, int tx, int ty, int W, int H) {
    if (!q.supported) return true;
    if (q.opacity_invisible) return false;
    const int xlo = tx * BLOCK_X, xhi = min(W - 1, (tx + 1) * BLOCK_X - 1);
    const int ylo = ty * BLOCK_Y, yhi = min(H - 1, (ty + 1) * BLOCK_Y - 1);
    if (xlo > xhi || ylo > yhi) return false;
    const double xl = __dadd_rd(static_cast<double>(__fsub_rd(q.mean.x, static_cast<float>(xhi))), -0x1p-100);
    const double xh = __dadd_ru(static_cast<double>(__fsub_ru(q.mean.x, static_cast<float>(xlo))), 0x1p-100);
    const double yl = __dadd_rd(static_cast<double>(__fsub_rd(q.mean.y, static_cast<float>(yhi))), -0x1p-100);
    const double yh = __dadd_ru(static_cast<double>(__fsub_ru(q.mean.y, static_cast<float>(ylo))), 0x1p-100);
    const double mx = fmax(fabs(xl), fabs(xh)), my = fmax(fabs(yl), fabs(yh));
    const double sum_abs = __dadd_ru(__dadd_ru(__dmul_ru(q.a, __dmul_ru(mx, mx)),
        __dmul_ru(2. * fabs(q.b), __dmul_ru(mx, my))), __dmul_ru(q.c, __dmul_ru(my, my)));
    // Includes original binary32 subtraction/contraction and binary64 error.
    // A separate2^-56 bound covers every FTZ operand/intermediate propagated
    // through bounded coefficients/coordinates; all margin arithmetic rounds up.
    const double limit = __dadd_ru(q.q_cut, __dadd_ru(__dmul_ru(0x1p-17, sum_abs), 0x1p-56));

    // Strict eigenvalue lower bound and nearest integer in each tile axis.
    // This rejects most tiny near-isotropic Gaussians without a row scan.
    const double nx = fmin(static_cast<double>(xhi), fmax(static_cast<double>(xlo), floor(static_cast<double>(q.mean.x) + .5)));
    const double ny = fmin(static_cast<double>(yhi), fmax(static_cast<double>(ylo), floor(static_cast<double>(q.mean.y) + .5)));
    const double ax = q.mean.x >= nx ? __dsub_rd(q.mean.x, nx) : __dsub_rd(nx, q.mean.x);
    const double ay = q.mean.y >= ny ? __dsub_rd(q.mean.y, ny) : __dsub_rd(ny, q.mean.y);
#if CONIC_INTEGER_GLOBAL_SCHUR
    // Q >= (det/a)*dy^2 and Q >= (det/c)*dx^2 for every x/y.
    // The nearest integer is an axis-wide minimum; all operations round down.
    if (__dmul_rd(q.beta_lower, __dmul_rd(ay, ay)) > limit
        || __dmul_rd(q.beta_x_lower, __dmul_rd(ax, ax)) > limit) return false;
#endif
    const double distance2 = __dadd_rd(__dmul_rd(ax, ax), __dmul_rd(ay, ay));
    if (__dmul_rd(q.lambda_lower, distance2) > limit) return false;

    for (int py = ylo; py <= yhi; ++py) {
        const double dy = static_cast<double>(q.mean.y) - py;
        const double row_lower = __dmul_rd(q.beta_lower, __dmul_rd(dy, dy));
        if (row_lower > limit) continue;
        // Clamp the continuous stationary point before floor. In this finite
        // domain an interior stationary point has <2^-28 absolute binary64
        // error; floor-1 through floor+2 encloses the true nearest integers.
        const double stationary = static_cast<double>(q.mean.x) - q.minus_b_over_a * dy;
        const double bounded = fmin(static_cast<double>(xhi), fmax(static_cast<double>(xlo), stationary));
        const int base = static_cast<int>(floor(bounded));
#pragma unroll
        for (int k = -1; k <= 2; ++k) {
            const int px = min(xhi, max(xlo, base + k));
            const double dx = static_cast<double>(q.mean.x) - px;
            if (!(conicTileValue(q, dx, dy) > limit)) return true;
        }
    }
    return false;
}
#endif

// Spherical harmonics coefficients
__device__ const float SH_C0   = 0.28209479177387814f;
__device__ const float SH_C1   = 0.4886025119029199f;
__device__ const float SH_C2[] = {
    1.0925484305920792f,
    -1.0925484305920792f,
    0.31539156525252005f,
    -1.0925484305920792f,
    0.5462742152960396f};
__device__ const float SH_C3[] = {
    -0.5900435899266435f,
    2.890611442640554f,
    -0.4570457994644658f,
    0.3731763325901154f,
    -0.4570457994644658f,
    1.445305721320277f,
    -0.5900435899266435f};

__forceinline__ __device__ float ndc2Pix(float v, int S) {
    return ((v + 1.0) * S - 1.0) * 0.5;
}

// Infer the optical-axis principal point without camera-center subtraction.
// These row-vector tensors encode a rigid world->camera transform and its
// full perspective projection. Homogeneous w=0 removes world translation.
__forceinline__ __device__ float2 projectedPrincipalPoint(
    const float* viewmatrix, const float* projmatrix, int W, int H) {
    const float3 axis = {viewmatrix[2], viewmatrix[6], viewmatrix[10]};
    const float x = projmatrix[0] * axis.x + projmatrix[4] * axis.y + projmatrix[8] * axis.z;
    const float y = projmatrix[1] * axis.x + projmatrix[5] * axis.y + projmatrix[9] * axis.z;
    const float w = projmatrix[3] * axis.x + projmatrix[7] * axis.y + projmatrix[11] * axis.z;
    const float inv_w = 1.0f / w;
    return {ndc2Pix(x * inv_w, W), ndc2Pix(y * inv_w, H)};
}

__forceinline__ __device__ void getRect(const float2 p, int max_radius, uint2& rect_min, uint2& rect_max, dim3 grid,
                                                        uint4 mask_tiles = {0, 0, 0, 0}) {
    rect_min = {
        min(grid.x, max((int)0, (int)((p.x - max_radius) / BLOCK_X))),
        min(grid.y, max((int)0, (int)((p.y - max_radius) / BLOCK_Y)))};
    rect_max = {
        min(grid.x, max((int)0, (int)((p.x + max_radius + BLOCK_X - 1) / BLOCK_X))),
        min(grid.y, max((int)0, (int)((p.y + max_radius + BLOCK_Y - 1) / BLOCK_Y)))};
    // Intersect a training-only ROI expressed in the original tile space.
    if (mask_tiles.z != 0) {
        rect_min.x = max(rect_min.x, mask_tiles.x);
        rect_min.y = max(rect_min.y, mask_tiles.y);
        rect_max.x = max(rect_min.x, min(rect_max.x, mask_tiles.z));
        rect_max.y = max(rect_min.y, min(rect_max.y, mask_tiles.w));
    }
}

__forceinline__ __device__ float3 transformPoint4x3(const float3& p, const float* matrix) {
    float3 transformed = {
        matrix[0] * p.x + matrix[4] * p.y + matrix[8] * p.z + matrix[12],
        matrix[1] * p.x + matrix[5] * p.y + matrix[9] * p.z + matrix[13],
        matrix[2] * p.x + matrix[6] * p.y + matrix[10] * p.z + matrix[14],
    };
    return transformed;
}

__forceinline__ __device__ float4 transformPoint4x4(const float3& p, const float* matrix) {
    float4 transformed = {
        matrix[0] * p.x + matrix[4] * p.y + matrix[8] * p.z + matrix[12],
        matrix[1] * p.x + matrix[5] * p.y + matrix[9] * p.z + matrix[13],
        matrix[2] * p.x + matrix[6] * p.y + matrix[10] * p.z + matrix[14],
        matrix[3] * p.x + matrix[7] * p.y + matrix[11] * p.z + matrix[15]};
    return transformed;
}

__forceinline__ __device__ float3 transformVec4x3(const float3& p, const float* matrix) {
    float3 transformed = {
        matrix[0] * p.x + matrix[4] * p.y + matrix[8] * p.z,
        matrix[1] * p.x + matrix[5] * p.y + matrix[9] * p.z,
        matrix[2] * p.x + matrix[6] * p.y + matrix[10] * p.z,
    };
    return transformed;
}

__forceinline__ __device__ float3 transformVec4x3Transpose(const float3& p, const float* matrix) {
    float3 transformed = {
        matrix[0] * p.x + matrix[1] * p.y + matrix[2] * p.z,
        matrix[4] * p.x + matrix[5] * p.y + matrix[6] * p.z,
        matrix[8] * p.x + matrix[9] * p.y + matrix[10] * p.z,
    };
    return transformed;
}

__forceinline__ __device__ float dnormvdz(float3 v, float3 dv) {
    float sum2     = v.x * v.x + v.y * v.y + v.z * v.z;
    float invsum32 = 1.0f / sqrt(sum2 * sum2 * sum2);
    float dnormvdz = (-v.x * v.z * dv.x - v.y * v.z * dv.y + (sum2 - v.z * v.z) * dv.z) * invsum32;
    return dnormvdz;
}

// __forceinline__ __device__ float3 dnormvdv(float3 v, float3 dv) {
//     float sum2     = v.x * v.x + v.y * v.y + v.z * v.z;
//     float invsum32 = 1.0f / sqrt(sum2 * sum2 * sum2);

//     float3 dnormvdv;
//     dnormvdv.x = ((+sum2 - v.x * v.x) * dv.x - v.y * v.x * dv.y - v.z * v.x * dv.z) * invsum32;
//     dnormvdv.y = (-v.x * v.y * dv.x + (sum2 - v.y * v.y) * dv.y - v.z * v.y * dv.z) * invsum32;
//     dnormvdv.z = (-v.x * v.z * dv.x - v.y * v.z * dv.y + (sum2 - v.z * v.z) * dv.z) * invsum32;
//     return dnormvdv;
// }
__forceinline__ __device__ float3 dnormvdv(float3 v, float3 dv) {
    float inv_norm = rnorm3df(v.x, v.y, v.z);
    float3 vn      = {v.x * inv_norm, v.y * inv_norm, v.z * inv_norm};

    float3 dnormvdv;
    dnormvdv.x = ((+1.f - vn.x * vn.x) * dv.x - vn.y * vn.x * dv.y - vn.z * vn.x * dv.z) * inv_norm;
    dnormvdv.y = (-vn.x * vn.y * dv.x + (1.f - vn.y * vn.y) * dv.y - vn.z * vn.y * dv.z) * inv_norm;
    dnormvdv.z = (-vn.x * vn.z * dv.x - vn.y * vn.z * dv.y + (1.f - vn.z * vn.z) * dv.z) * inv_norm;
    return dnormvdv;
}

__forceinline__ __device__ float4 dnormvdv(float4 v, float4 dv) {
    float sum2     = v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    float invsum32 = 1.0f / sqrt(sum2 * sum2 * sum2);

    float4 vdv    = {v.x * dv.x, v.y * dv.y, v.z * dv.z, v.w * dv.w};
    float vdv_sum = vdv.x + vdv.y + vdv.z + vdv.w;
    float4 dnormvdv;
    dnormvdv.x = ((sum2 - v.x * v.x) * dv.x - v.x * (vdv_sum - vdv.x)) * invsum32;
    dnormvdv.y = ((sum2 - v.y * v.y) * dv.y - v.y * (vdv_sum - vdv.y)) * invsum32;
    dnormvdv.z = ((sum2 - v.z * v.z) * dv.z - v.z * (vdv_sum - vdv.z)) * invsum32;
    dnormvdv.w = ((sum2 - v.w * v.w) * dv.w - v.w * (vdv_sum - vdv.w)) * invsum32;
    return dnormvdv;
}

__forceinline__ __device__ float sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__forceinline__ __device__ bool in_frustum(const float3 p_orig,
                                           const float* viewmatrix,
                                           const float* projmatrix,
                                           bool prefiltered,
                                           float3& p_view) {
    // Bring points to screen space
    // float4 p_hom  = transformPoint4x4(p_orig, projmatrix);
    // float p_w     = 1.0f / (p_hom.w + 0.0000001f);
    // float3 p_proj = {p_hom.x * p_w, p_hom.y * p_w, p_hom.z * p_w};
    p_view = transformPoint4x3(p_orig, viewmatrix);

    if (p_view.z <= 0.2f) // || ((p_proj.x < -1.3 || p_proj.x > 1.3 || p_proj.y < -1.3 || p_proj.y > 1.3)))
    {
        if (prefiltered) {
            printf("Point is filtered although prefiltered is set. This shouldn't happen!");
            __trap();
        }
        return false;
    }
#ifdef MONOGS_CAMERA_FAR_CLIP_150
    if (p_view.z > 150.0f)
        return false;
#endif
    return true;
}

namespace glm_modification {
// Incorporate the transferSign, pythag, equal, and findEigenvaluesSymReal functions from the glm library,
// with small modifications on findEgienvaluesSymReal to ensure numerical stability for big Gaussian kernels.
// https://github.com/g-truc/glm/blob/33b4a621a697a305bc3a7610d290677b96beb181/glm/gtx/pca.inl
// https://github.com/g-truc/glm/blob/33b4a621a697a305bc3a7610d290677b96beb181/glm/ext/scalar_relational.inl
template <typename genType>
__forceinline__ __device__ bool equal(genType const& x, genType const& y, genType const& epsilon) {
    return abs(x - y) <= epsilon;
}

template <typename T>
__forceinline__ __device__ static T transferSign(T const& v, T const& s) {
    return ((s) >= 0 ? glm::abs(v) : -glm::abs(v));
}

template <typename T>
__forceinline__ __device__ static T pythag(T const& a, T const& b) {
    static const T epsilon = static_cast<T>(0.0000001);
    T absa                 = glm::abs(a);
    T absb                 = glm::abs(b);
    if (absa > absb) {
        absb /= absa;
        absb *= absb;
        return absa * glm::sqrt(static_cast<T>(1) + absb);
    }
    if (glm_modification::equal<T>(absb, 0, epsilon))
        return static_cast<T>(0);
    absa /= absb;
    absa *= absa;
    return absb * glm::sqrt(static_cast<T>(1) + absa);
}

template <glm::length_t D, typename T, glm::qualifier Q>
__forceinline__ __device__ unsigned int findEigenvaluesSymReal(
    glm::mat<D, D, T, Q> const& covarMat,
    glm::vec<D, T, Q>& outEigenvalues,
    glm::mat<D, D, T, Q>& outEigenvectors) {

    T a[D * D]; // matrix -- input and workspace for algorithm (will be changed inplace)
    T d[D];     // diagonal elements
    T e[D];     // off-diagonal elements

    for (glm::length_t r = 0; r < D; r++)
        for (glm::length_t c = 0; c < D; c++)
            a[(r)*D + (c)] = covarMat[c][r];

    // 1. Householder reduction.
    glm::length_t l, k, j, i;
    T scale, hh, h, g, f;
    static const T epsilon = static_cast<T>(0.0000001);

    for (i = D; i >= 2; i--) {
        l = i - 1;
        h = scale = 0;
        if (l > 1) {
            for (k = 1; k <= l; k++) {
                scale += glm::abs(a[(i - 1) * D + (k - 1)]);
            }
            if (glm_modification::equal<T>(scale, 0, epsilon)) {
                e[i - 1] = a[(i - 1) * D + (l - 1)];
            } else {
                for (k = 1; k <= l; k++) {
                    a[(i - 1) * D + (k - 1)] /= scale;
                    h += a[(i - 1) * D + (k - 1)] * a[(i - 1) * D + (k - 1)];
                }
                f        = a[(i - 1) * D + (l - 1)];
                g        = ((f >= 0) ? -glm::sqrt(h) : glm::sqrt(h));
                e[i - 1] = scale * g;
                h -= f * g;
                a[(i - 1) * D + (l - 1)] = f - g;
                f                        = 0;
                for (j = 1; j <= l; j++) {
                    a[(j - 1) * D + (i - 1)] = a[(i - 1) * D + (j - 1)] / h;
                    g                        = 0;
                    for (k = 1; k <= j; k++) {
                        g += a[(j - 1) * D + (k - 1)] * a[(i - 1) * D + (k - 1)];
                    }
                    for (k = j + 1; k <= l; k++) {
                        g += a[(k - 1) * D + (j - 1)] * a[(i - 1) * D + (k - 1)];
                    }
                    e[j - 1] = g / h;
                    f += e[j - 1] * a[(i - 1) * D + (j - 1)];
                }
                hh = f / (h + h);
                for (j = 1; j <= l; j++) {
                    f        = a[(i - 1) * D + (j - 1)];
                    e[j - 1] = g = e[j - 1] - hh * f;
                    for (k = 1; k <= j; k++) {
                        a[(j - 1) * D + (k - 1)] -= (f * e[k - 1] + g * a[(i - 1) * D + (k - 1)]);
                    }
                }
            }
        } else {
            e[i - 1] = a[(i - 1) * D + (l - 1)];
        }
        d[i - 1] = h;
    }
    d[0] = 0;
    e[0] = 0;
    for (i = 1; i <= D; i++) {
        l = i - 1;
        if (!glm_modification::equal<T>(d[i - 1], 0, epsilon)) {
            for (j = 1; j <= l; j++) {
                g = 0;
                for (k = 1; k <= l; k++) {
                    g += a[(i - 1) * D + (k - 1)] * a[(k - 1) * D + (j - 1)];
                }
                for (k = 1; k <= l; k++) {
                    a[(k - 1) * D + (j - 1)] -= g * a[(k - 1) * D + (i - 1)];
                }
            }
        }
        d[i - 1]                 = a[(i - 1) * D + (i - 1)];
        a[(i - 1) * D + (i - 1)] = 1;
        for (j = 1; j <= l; j++) {
            a[(j - 1) * D + (i - 1)] = a[(i - 1) * D + (j - 1)] = 0;
        }
    }

    // 2. Calculation of eigenvalues and eigenvectors (QL algorithm)
    glm::length_t m, iter;
    T s, r, p, dd, c, b;
    const glm::length_t MAX_ITER = 30;

    for (i = 2; i <= D; i++) {
        e[i - 2] = e[i - 1];
    }
    e[D - 1] = 0;

    for (l = 1; l <= D; l++) {
        iter = 0;
        do {
            for (m = l; m <= D - 1; m++) {
                dd = glm::abs(d[m - 1]) + glm::abs(d[m - 1 + 1]);
                if (glm_modification::equal<T>(glm::abs(e[m - 1]), 0, epsilon))
                    break;
            }
            if (m != l) {
                if (iter++ == MAX_ITER) {
                    return 0; // Too many iterations in FindEigenvalues
                }
                g = (d[l - 1 + 1] - d[l - 1]) / (2 * e[l - 1]);
                r = pythag<T>(g, 1);
                g = d[m - 1] - d[l - 1] + e[l - 1] / (g + transferSign(r, g));
                s = c = 1;
                p     = 0;
                for (i = m - 1; i >= l; i--) {
                    f            = s * e[i - 1];
                    b            = c * e[i - 1];
                    e[i - 1 + 1] = r = pythag(f, g);
                    if (glm_modification::equal<T>(r, 0, epsilon)) {
                        d[i - 1 + 1] -= p;
                        e[m - 1] = 0;
                        break;
                    }
                    s            = f / r;
                    c            = g / r;
                    g            = d[i - 1 + 1] - p;
                    r            = (d[i - 1] - g) * s + 2 * c * b;
                    d[i - 1 + 1] = g + (p = s * r);
                    g            = c * r - b;
                    for (k = 1; k <= D; k++) {
                        f                            = a[(k - 1) * D + (i - 1 + 1)];
                        a[(k - 1) * D + (i - 1 + 1)] = s * a[(k - 1) * D + (i - 1)] + c * f;
                        a[(k - 1) * D + (i - 1)]     = c * a[(k - 1) * D + (i - 1)] - s * f;
                    }
                }
                if (glm_modification::equal<T>(r, 0, epsilon) && (i >= l))
                    continue;
                d[l - 1] -= p;
                e[l - 1] = g;
                e[m - 1] = 0;
            }
        } while (m != l);
    }

    // 3. output
    for (i = 0; i < D; i++)
        outEigenvalues[i] = d[i];
    for (i = 0; i < D; i++)
        for (j = 0; j < D; j++)
            outEigenvectors[i][j] = a[(j)*D + (i)];

    return D;
}
} // namespace glm_modification

#define CHECK_CUDA(A, debug)                                                                                           \
    A;                                                                                                                 \
    if (debug) {                                                                                                       \
        auto ret = cudaDeviceSynchronize();                                                                            \
        if (ret != cudaSuccess) {                                                                                      \
            std::cerr << "\n[CUDA ERROR] in " << __FILE__ << "\nLine " << __LINE__ << ": " << cudaGetErrorString(ret); \
            throw std::runtime_error(cudaGetErrorString(ret));                                                         \
        }                                                                                                              \
    }

#if defined(__CUDACC_VER_MAJOR__) && defined(__CUDACC_VER_MINOR__)
#define CUDA_VERSION_AT_LEAST_12_9 (__CUDACC_VER_MAJOR__ > 12 || (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 9))
#else
#define CUDA_VERSION_AT_LEAST_12_9 0
#endif

#endif
