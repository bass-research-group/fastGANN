#pragma once
// Shared device constants (warp size, block widths, MAX_INDEX), warp reductions and small CUDA helpers.

#include <cassert>
#include <cfloat>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <type_traits>
#include <vector>

#include <cub/cub.cuh>
#include <cuda_runtime.h>

#include "common/types.hpp"

/*-------------------------------------------- cuda --------------------------------------------*/
/** @brief Active-lane mask for full-warp shuffles and ballots. */
static constexpr unsigned FULL_MASK = 0xffffffffu;

static constexpr int WARP_SIZE = 32;

/**
 * @brief Wide launch width the search kernels are compiled for: the launch bounds, CUB block sorts and per-warp shared
 * arrays are sized for it. The planner launches BLOCK_WIDTH or NARROW_WIDTH threads; loops stride by blockDim.x and
 * per-warp reads stop at block_warps(), so a narrow launch leaves the upper warp slots unused.
 */
static constexpr int BLOCK_WIDTH = 256;
/** @brief Narrow launch width: four warps, for small beams with large batches (see plan_launch). */
static constexpr int NARROW_WIDTH = 4 * WARP_SIZE;

/** @brief Warps of a BLOCK_WIDTH launch, the size of the per-warp shared arrays. */
static constexpr int BLOCK_WARPS = BLOCK_WIDTH / WARP_SIZE;

/**
 * @brief Sentinel node index for empty beam, candidate, and hash-table slots. Its most significant bit is set, so the
 * expanded-flag check in pick_parents never selects it.
 */
static constexpr uint32_t MAX_INDEX = UINT_MAX;

/** @brief Warp sum of x by shuffle-down: the total on lane 0, partial sums elsewhere. All 32 lanes must call it. */
template <typename T>
static __device__ __forceinline__ T warp_reduce_sum(T x) {
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) x += __shfl_down_sync(FULL_MASK, x, offset);
    return x;
}

/** @brief Warp maximum of x by shuffle-down: the result on lane 0, partial maxima elsewhere. All 32 lanes call it. */
static __device__ __forceinline__ float warp_reduce_max(float x) {
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) x = fmaxf(x, __shfl_down_sync(FULL_MASK, x, offset));
    return x;
}

/** @brief Dimension rounded up to a multiple of 4, the float4 width the exact distances and padded queries use. */
__host__ __device__ inline constexpr int pad4(int dim) {
    return (dim + 3) & ~3;
}

/** @brief Clamp value into [lo, hi], lo checked first, so hi wins when lo > hi. */
template <typename T>
__host__ __device__ inline T clamp_to(T value, T lo, T hi) {
    if (value < lo) return lo;
    if (value > hi) return hi;
    return value;
}

/**
 * @brief Resident warps per SM on the architecture being compiled: 48 for sm_86 to sm_89 and sm_120 and above, 64
 * otherwise. Only the device pass defines __CUDA_ARCH__, and only it uses the launch bounds below.
 */
__host__ __device__ constexpr int max_warps_per_sm() {
#if defined(__CUDA_ARCH__) && ((__CUDA_ARCH__ >= 860 && __CUDA_ARCH__ < 900) || __CUDA_ARCH__ >= 1200)
    return 48;
#else
    return 64;
#endif
}

/**
 * @brief Fewest resident BLOCK_WIDTH blocks per SM the search kernels are compiled for: enough to fill the SM's warps,
 * which caps registers per thread (65536 / (6 * 256) = 42 on sm_89, 65536 / (8 * 256) = 32 on sm_80 and sm_90). Used
 * as __launch_bounds__(BLOCK_WIDTH, MIN_BLOCKS_PER_SM).
 */
static constexpr int MIN_BLOCKS_PER_SM = max_warps_per_sm() / BLOCK_WARPS;

/*-------------------------------------------- thread index --------------------------------------------*/
/**
 * @brief Thread index, read afresh on every call: a plain threadIdx.x read is merged into one value that stays live
 * across the whole search loop and is spilled under the register cap; the volatile read keeps each use local.
 */
static __device__ __forceinline__ unsigned tidx() {
    unsigned t;
    asm volatile("mov.u32 %0, %%tid.x;" : "=r"(t));
    return t;
}

/** @brief Warp index within the block, from a fresh thread-index read. */
static __device__ __forceinline__ int warp_idx() {
    return static_cast<int>(tidx() / WARP_SIZE);
}

/** @brief Number of warps participating in this block's launch. */
static __device__ __forceinline__ int block_warps() {
    return static_cast<int>(blockDim.x / WARP_SIZE);
}

/** @brief Lane index within the warp, from a fresh thread-index read. */
static __device__ __forceinline__ int lane_idx() {
    return static_cast<int>(tidx() % WARP_SIZE);
}

/*-------------------------------------------- common --------------------------------------------*/
/** @brief Smallest power of two not below x (1 for x <= 1); sizes the candidate buffers and padded beams. */
__host__ __device__ inline uint32_t round_up_power2_u32(uint32_t x) {
    if (x <= 1)
        return 1;
    --x;
    x |= x >> 1;
    x |= x >> 2;
    x |= x >> 4;
    x |= x >> 8;
    x |= x >> 16;
    return x + 1;
}

/** @brief Round value up to a multiple of a power-of-two alignment; lays out shared-memory regions. */
__host__ __device__ inline uintptr_t align_up_uintptr(uintptr_t value, uintptr_t alignment) {
    return (value + alignment - 1) & ~(alignment - 1);
}

/**
 * @brief Carve an aligned T[count] from the dynamic shared-memory tail and advance tail_base past it; count 0 only
 * aligns tail_base. The search kernel places its int8 query area, transient float query buffer and candidate radix
 * scratch this way.
 */
template <typename T>
static __device__ __forceinline__ T* allocate_shared_tail_array(char*& tail_base, uint32_t count) {
    tail_base = reinterpret_cast<char*>(align_up_uintptr(reinterpret_cast<uintptr_t>(tail_base), alignof(T)));
    T* ptr = reinterpret_cast<T*>(tail_base);
    tail_base = reinterpret_cast<char*>(ptr + count);
    return ptr;
}

/**
 * @brief Barrier over a subset of the block's warps on a named hardware barrier, used by the search kernel's hash-reset
 * warps. Every thread of the participating warps must call it with the same id and threads.
 * @param id named barrier id in 1 .. 15, since 0 is the one __syncthreads uses
 * @param threads participating threads, a multiple of the warp size
 */
static __device__ __forceinline__ void named_sync(int id, int threads) {
    asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(threads) : "memory");
}
