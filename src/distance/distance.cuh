#pragma once

#include <cuda_fp16.h>
#include <type_traits>

#include "common/utils.cuh"

/*-------------------------------------------- distance --------------------------------------------*/
/** @brief Four packed halves per lane. Cache slots hold rows padded to a multiple of 4 elements, so 8-byte aligned. */
struct alignas(8) Half4 {
    __half2 lo, hi;
};

template <typename R>
__device__ __forceinline__ float4 load_row4(const R* row, int i) {
    if constexpr (std::is_same_v<R, __half>) {
        const Half4 v = reinterpret_cast<const Half4*>(row)[i];
        const float2 lo = __half22float2(v.lo), hi = __half22float2(v.hi);
        return make_float4(lo.x, lo.y, hi.x, hi.y);
    } else if constexpr (std::is_same_v<R, uint8_t>) {
        const uchar4 v = reinterpret_cast<const uchar4*>(row)[i];
        return make_float4(v.x, v.y, v.z, v.w);
    } else {
        static_assert(std::is_same_v<R, float>);
        return reinterpret_cast<const float4*>(row)[i];
    }
}

/**
 * @brief Squared L2 distance between a float query and a row, on every lane. All 32 lanes of the warp must call it.
 *
 * Lane l accumulates element quads l, l + 32, ..., then a shuffle reduction. A uint8 row gives the bit-identical
 * distance it gives as floats.
 *
 * @param dim vector length, a multiple of 4
 * @param a float query, 16-byte aligned
 * @param b row, 16-byte aligned for float, 8-byte for half and 4-byte aligned for uint8
 */
template <typename R = float>
__device__ __forceinline__ float warp_l2_distance(int dim, const float *a, const R *b) {
    int thread_lane = tidx() & (WARP_SIZE - 1);
    float val = 0.;
    const float4 *a4 = reinterpret_cast<const float4 *>(a);
#pragma unroll 2
    for (int i = thread_lane; i < (dim >> 2); i += WARP_SIZE) {
        const float4 x = a4[i];
        const float4 y = load_row4(b, i);
        val += (x.x - y.x) * (x.x - y.x);
        val += (x.y - y.y) * (x.y - y.y);
        val += (x.z - y.z) * (x.z - y.z);
        val += (x.w - y.w) * (x.w - y.w);
    }
    return __shfl_sync(FULL_MASK, warp_reduce_sum(val), 0);
}

/**
 * @brief Negated inner product of a float query and a row, on every lane; layout, order and alignment as
 * warp_l2_distance. All 32 lanes of the warp must call it.
 */
template <typename R = float>
__device__ __forceinline__ float warp_ip_distance(int dim, const float *a, const R *b) {
    int thread_lane = tidx() & (WARP_SIZE - 1);
    float val = 0.;
    const float4 *a4 = reinterpret_cast<const float4 *>(a);
#pragma unroll 2
    for (int i = thread_lane; i < (dim >> 2); i += WARP_SIZE) {
        const float4 x = a4[i];
        const float4 y = load_row4(b, i);
        val += x.x * y.x;
        val += x.y * y.y;
        val += x.z * y.z;
        val += x.w * y.w;
    }
    return -__shfl_sync(FULL_MASK, warp_reduce_sum(val), 0);
}

/** @brief Exact distance under the search metric, on every lane. All 32 lanes of the warp must call it. */
template <typename R = float>
__device__ __forceinline__ float warp_distance(int dim, const float *a, const R *b, bool use_ip) {
    return use_ip ? warp_ip_distance(dim, a, b) : warp_l2_distance(dim, a, b);
}

/**
 * @brief Exact distances of rows a and b to one float query, on lane 0; half warp h scores row h. All 32 lanes must
 * call it. Alignment as warp_l2_distance.
 *
 * Lane l of a half keeps the sums of warp_distance's lanes l and l + 16 apart and adds them, which is its shuffle by
 * 16; four shuffles within the half finish it, so each result is bit-identical to warp_distance.
 */
template <typename R = float>
__device__ __forceinline__ void warp_distance2(int dim, const float *q, const R *a, const R *b, bool use_ip,
                                               float &da, float &db) {
    constexpr int HALF = WARP_SIZE / 2;
    const int lane = tidx() & (WARP_SIZE - 1);
    const int sub = lane & (HALF - 1);
    const float4 *q4 = reinterpret_cast<const float4 *>(q);
    const R* row = lane < HALF ? a : b;
    const int width = dim >> 2;
    float part[2] = {0., 0.};
    // part k sums the quads warp_distance gives lane sub + k * HALF
#pragma unroll 1
    for (int i = sub; i < width; i += WARP_SIZE) {
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            if (i + k * HALF >= width) continue;
            const float4 x = q4[i + k * HALF];
            const float4 y = load_row4(row, i + k * HALF);
            if (use_ip) {
                part[k] += x.x * y.x; part[k] += x.y * y.y; part[k] += x.z * y.z; part[k] += x.w * y.w;
            } else {
                part[k] += (x.x - y.x) * (x.x - y.x); part[k] += (x.y - y.y) * (x.y - y.y);
                part[k] += (x.z - y.z) * (x.z - y.z); part[k] += (x.w - y.w) * (x.w - y.w);
            }
        }
    }
    // the shuffle by 16 in registers, then 8 to 1 within the half; row b's sum moves to lane 0
    float v = __fadd_rn(part[0], part[1]);
#pragma unroll
    for (int offset = HALF / 2; offset > 0; offset >>= 1) v += __shfl_down_sync(FULL_MASK, v, offset, HALF);
    da = use_ip ? -v : v;
    db = __shfl_sync(FULL_MASK, da, HALF);
}
