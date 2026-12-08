#pragma once

#include "beam/sort.cuh"

/*-------------------------------------------- runtime dispatchers --------------------------------------------*/
/**
 * @brief Warp-bitonic sort of the candidates, then merge_path into the sorted beam; serves beams above 128 with
 * candidates up to N_1 * 32. Every thread of the block must call it.
 *
 * The beam occupies the first internal_topk slots of both arrays, the candidates follow (as in every function here);
 * live is as candidate_by_bitonic_sort takes it.
 */
template <unsigned N_1>
__device__ __noinline__ void dispatch_topk_candidate_sort_and_merge(
    INDEX_T *result_indices_ptr,
    DISTANCE_T *result_distances_ptr,
    uint32_t CANDIDATE_BUFFER_SIZE,
    uint32_t internal_topk,
    uint32_t live = UINT32_MAX) {
    auto candidate_indices = result_indices_ptr + internal_topk;
    auto candidate_distances = result_distances_ptr + internal_topk;

    candidate_by_bitonic_sort<N_1>(candidate_indices, candidate_distances, CANDIDATE_BUFFER_SIZE, live);
    __syncthreads();

    merge_path(result_indices_ptr, result_distances_ptr, CANDIDATE_BUFFER_SIZE, internal_topk);
}

/**
 * @brief Sort the candidate buffer in place, picking the sort from candidate_buffer_size; also used alone by
 * collect_phase1_candidates_block_scan before its keep-count cut.
 *
 * Warp bitonic up to 256 candidates, block radix above 256. A nonzero MIN_WIDTH (for a power-of-two buffer of at
 * most 128 slots) sorts fixed widths of 32 (or candidate_buffer_size when MIN_WIDTH is below 32), 64 or 128 slots
 * and never takes the radix sort. Every thread of the block must call it.
 * @param candidate_radix_scratch may be nullptr when the radix route is not taken
 */
template <uint32_t MIN_WIDTH = 0>
__device__ inline void dispatch_candidate_sort(
    INDEX_T *candidate_indices,
    DISTANCE_T *candidate_distances,
    uint32_t candidate_buffer_size,
    void *candidate_radix_scratch) {
    const uint32_t warp_items_per_thread =
        (candidate_buffer_size + WARP_SIZE - 1) / WARP_SIZE;
    constexpr bool small = MIN_WIDTH != 0;
    if (warp_items_per_thread <= 1) {
        candidate_by_bitonic_sort<1>(
            candidate_indices, candidate_distances, MIN_WIDTH >= WARP_SIZE ? WARP_SIZE : candidate_buffer_size);
    } else if (warp_items_per_thread <= 2) {
        candidate_by_bitonic_sort<2>(
            candidate_indices, candidate_distances, small ? 2 * WARP_SIZE : candidate_buffer_size);
    } else if (small || warp_items_per_thread <= 4) {
        candidate_by_bitonic_sort<4>(
            candidate_indices, candidate_distances, small ? 4 * WARP_SIZE : candidate_buffer_size);
    } else if constexpr (!small) {
        if (warp_items_per_thread <= 8) {
            candidate_by_bitonic_sort<8>(
                candidate_indices, candidate_distances, candidate_buffer_size);
        } else {
            candidate_by_radix_sort(candidate_indices, candidate_distances,
                                    candidate_buffer_size, candidate_radix_scratch);
        }
    }
}

/**
 * @brief Sort the candidates with dispatch_candidate_sort, then merge_path them into the sorted beam; the route for
 * candidates above 256, at any beam size. Every thread of the block must call it.
 */
static __device__ inline void dispatch_topk_candidate_sort_and_merge(
    INDEX_T *result_indices_ptr,
    DISTANCE_T *result_distances_ptr,
    void *candidate_radix_scratch,
    uint32_t CANDIDATE_BUFFER_SIZE,
    uint32_t internal_topk) {
    auto candidate_indices = result_indices_ptr + internal_topk;
    auto candidate_distances = result_distances_ptr + internal_topk;

    dispatch_candidate_sort(candidate_indices, candidate_distances, CANDIDATE_BUFFER_SIZE,
                                    candidate_radix_scratch);
    __syncthreads();

    merge_path(result_indices_ptr, result_distances_ptr, CANDIDATE_BUFFER_SIZE, internal_topk);
}

/**
 * @brief For candidates up to N_1 * 32, choose the beam merge by internal_topk.
 *
 * Beams up to 32, 64, and 128 use topk_candidate_bitonic_sort_and_merge with 1, 2, and 4 rows, one warp per row;
 * larger beams use the warp-sort plus merge_path route. Every thread of the block must call it.
 * @param first true to sort the beam before merging, warp-bitonic routes only
 */
template <unsigned N_1>
__device__ inline void dispatch_bitonic_beam_width(
    INDEX_T *result_indices_ptr,
    DISTANCE_T *result_distances_ptr,
    uint32_t candidate_buffer_size,
    uint32_t internal_topk,
    bool first,
    uint32_t live = UINT32_MAX) {
    if (internal_topk <= 32) {
        topk_candidate_bitonic_sort_and_merge<N_1, 1>(
            result_indices_ptr, result_distances_ptr,
            candidate_buffer_size, internal_topk, first, live);
    } else if (internal_topk <= 64) {
        topk_candidate_bitonic_sort_and_merge<N_1, 2>(
            result_indices_ptr, result_distances_ptr,
            candidate_buffer_size, internal_topk, first, live);
    } else if (internal_topk <= 128) {
        topk_candidate_bitonic_sort_and_merge<N_1, 4>(
            result_indices_ptr, result_distances_ptr,
            candidate_buffer_size, internal_topk, first, live);
    } else {
        dispatch_topk_candidate_sort_and_merge<N_1>(
            result_indices_ptr, result_distances_ptr,
            candidate_buffer_size, internal_topk, live);
    }
}

/**
 * @brief Sort the candidates and merge them into the beam in place; the per-iteration beam update of the search
 * kernel.
 *
 * Candidates up to 256 go to dispatch_bitonic_beam_width, larger ones to the general sort-and-merge_path route.
 * Every thread of the block must call it; callers add a barrier after.
 * @tparam MIN_WIDTH minimum sort width for a power-of-two buffer of at most 128 slots, or 0 for general sizes
 * @param candidate_radix_scratch may be nullptr for candidates up to 256
 * @param internal_topk padded beam length
 * @param first true on the first iteration, so the warp-bitonic routes sort the beam
 * @param live candidates at the front of the buffer, the rest FLT_MAX / MAX_INDEX, or UINT32_MAX when unknown;
 * only the one-key-per-lane sort uses it, stopping once it is covered
 */
template <uint32_t MIN_WIDTH = 0>
__device__ inline void dispatch_beam_management(
    INDEX_T *result_indices_ptr,
    DISTANCE_T *result_distances_ptr,
    void *candidate_radix_scratch,
    uint32_t candidate_buffer_size,
    uint32_t internal_topk,
    bool first,
    uint32_t live = UINT32_MAX) {
    const uint32_t items_per_thread = (candidate_buffer_size + WARP_SIZE - 1) / WARP_SIZE;
    constexpr bool small = MIN_WIDTH != 0;
    if (items_per_thread <= 1) {
        dispatch_bitonic_beam_width<1>(
            result_indices_ptr, result_distances_ptr,
            MIN_WIDTH >= WARP_SIZE ? WARP_SIZE : candidate_buffer_size, internal_topk, first, live);
    } else if (items_per_thread <= 2) {
        dispatch_bitonic_beam_width<2>(
            result_indices_ptr, result_distances_ptr,
            small ? 2 * WARP_SIZE : candidate_buffer_size, internal_topk, first);
    } else if (small || items_per_thread <= 4) {
        dispatch_bitonic_beam_width<4>(
            result_indices_ptr, result_distances_ptr,
            small ? 4 * WARP_SIZE : candidate_buffer_size, internal_topk, first);
    } else if constexpr (!small) {
        if (items_per_thread <= 8) {
            dispatch_bitonic_beam_width<8>(
                result_indices_ptr, result_distances_ptr,
                candidate_buffer_size, internal_topk, first);
        } else {
            dispatch_topk_candidate_sort_and_merge(
                result_indices_ptr, result_distances_ptr,
                candidate_radix_scratch, candidate_buffer_size, internal_topk);
        }
    }
}
