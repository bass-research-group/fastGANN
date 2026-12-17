#pragma once

#include "beam/sort.cuh"
#include "out_of_core/cache.cuh"
#include "quant/estimate.cuh"

// Delayed fetch: a cache miss enters the beam provisionally on its quantized estimate, lowered by DELAYED_MARGIN, and
// its raw vector is read only when the beam selects it as a parent, in the same round trip as its graph list. The beam
// then mixes exact hit distances with lowered miss estimates, so the results come from a separate exact top K.

/** @brief Beam-id bit of a provisional entry, a cache miss scored by its lowered estimate; node ids stay below it. */
constexpr INDEX_T DELAYED_PROVISIONAL = 0x40000000u;
/** @brief Node bits of a beam id, without the expanded and provisional flags. */
constexpr INDEX_T DELAYED_NODE_MASK = DELAYED_PROVISIONAL - 1u;
/** @brief Capacity of the exact top K a block keeps in shared memory. */
constexpr int DELAYED_MAX_K = 128;
/** @brief Relative margin that lowers a miss estimate, about the mean error of the quantized estimates. */
constexpr float DELAYED_MARGIN = 0.03f;

/**
 * @brief Lower a quantized estimate by DELAYED_MARGIN, so a miss is rarely ranked below its true distance; FLT_MAX
 * when not finite. With use_ip the distance is a negated inner product and may be negative.
 */
static __device__ __forceinline__ DISTANCE_T delayed_lower(DISTANCE_T estimate, bool use_ip) {
    if (!isfinite(estimate) || estimate >= FLT_MAX) return FLT_MAX;
    const DISTANCE_T lowered = estimate - DELAYED_MARGIN * fabsf(estimate);
    return use_ip ? lowered : fmaxf(0.0f, lowered);
}

/** @brief Place a key at the root of a max-heap of packed (distance, node) keys and sift it down; one thread. */
static __device__ __forceinline__ void delayed_sift(uint64_t* heap, int count, uint64_t key) {
    int pos = 0;
    for (int child = 1; child < count; child = 2 * pos + 1) {
        if (child + 1 < count && heap[child + 1] > heap[child]) ++child;
        if (heap[child] <= key) break;
        heap[pos] = heap[child];
        pos = child;
    }
    heap[pos] = key;
}

/**
 * @brief Offer one exact distance to the exact top K (k <= DELAYED_MAX_K); warp 0 calls it with every lane, and it
 * ends with __syncwarp. Lanes look for the node first, since a hash reset can admit a node again; lane 0 updates the
 * heap. node carries no flags.
 */
static __device__ __forceinline__ void delayed_keep(uint64_t* heap, int* count, int k, INDEX_T node, DISTANCE_T distance) {
    if (!isfinite(distance) || distance >= FLT_MAX) return;
    const uint64_t key = pack_key(distance, node);
    const int size = *count;
    if (size == k && key >= heap[0]) return;
    bool seen = false;
    for (int i = lane_idx(); i < size; i += WARP_SIZE) seen |= static_cast<INDEX_T>(heap[i]) == node;
    if (__any_sync(FULL_MASK, seen)) return;
    if (lane_idx() == 0) {
        if (size == k) {
            delayed_sift(heap, size, key);
        } else {
            int pos = size;
            while (pos > 0) {
                const int parent = (pos - 1) / 2;
                if (key <= heap[parent]) break;
                heap[pos] = heap[parent];
                pos = parent;
            }
            heap[pos] = key;
            *count = size + 1;
        }
    }
    __syncwarp();
}

/** @brief Write the exact top K nearest first, padding with MAX_INDEX and FLT_MAX; one thread. Consumes the heap. */
static __device__ __forceinline__ void delayed_write(uint64_t* heap, int count, int k, INDEX_T* ids, float* distances) {
    for (int i = count; i < k; ++i) {
        ids[i] = MAX_INDEX;
        distances[i] = FLT_MAX;
    }
    for (int i = count - 1; i >= 0; --i) {
        const uint64_t key = heap[0];
        ids[i] = static_cast<INDEX_T>(key);
        distances[i] = key_dist(key);
        if (i > 0) delayed_sift(heap, i, heap[i]);
    }
}

/**
 * @brief Gather the selected parents' lists, one warp per parent; a provisional parent also reads its raw vector from
 * mapped host memory in the same round trip and leaves its exact distance and bare id in parents / distances. Other
 * parents read the cached list, or the host list of the uncached entry point. Every thread of the block calls it; it
 * contains no block barrier.
 * @tparam ELEMENT raw-vector element of the rows, float4-padded
 * @tparam LONG whether cache.degree may exceed 2 * WARP_SIZE
 * @param rowdim scored dimension, a multiple of 4
 * @param pairs vector-and-list host reads, counted on lane 0 of the reading warp
 * @param host_lists list-only host reads, block total, added by lane 0 of each warp
 */
template <typename ELEMENT, bool LONG>
static __device__ inline void delayed_parents(
    const CacheView& cache, const float* query, int rowdim, bool use_ip, INDEX_T* parents, DISTANCE_T* distances,
    uint32_t count, INDEX_T* lists, uint32_t& pairs, uint32_t* host_lists) {
    const uint32_t lane = lane_idx();
    uint32_t list_only = 0;
    for (uint32_t p = warp_idx(); p < count; p += block_warps()) {
        const INDEX_T tagged = parents[p];
        const INDEX_T node = tagged & DELAYED_NODE_MASK;
        INDEX_T* const dst = lists + static_cast<size_t>(p) * cache.degree;
        if ((tagged & DELAYED_PROVISIONAL) != 0) {
            const float* row = cache_host_row(cache, node);
            const INDEX_T* neighbors = reinterpret_cast<const INDEX_T*>(row + cache.list_offset);
            // the list loads are issued before the row's and consumed after, so both reads overlap
            const INDEX_T id0 = lane < cache.degree ? neighbors[lane] : MAX_INDEX;
            const INDEX_T id1 = lane + WARP_SIZE < cache.degree ? neighbors[lane + WARP_SIZE] : MAX_INDEX;
            const DISTANCE_T exact = warp_distance(rowdim, query, reinterpret_cast<const ELEMENT*>(row), use_ip);
            if (lane < cache.degree) dst[lane] = id0;
            if (lane + WARP_SIZE < cache.degree) dst[lane + WARP_SIZE] = id1;
            if constexpr (LONG) {
                for (uint32_t j = lane + 2 * WARP_SIZE; j < cache.degree; j += WARP_SIZE) dst[j] = neighbors[j];
            }
            if (lane == 0) {
                parents[p] = node;
                distances[p] = exact;
                ++pairs;
            }
        } else {
            const uint32_t slot = cache_slot(cache, node);
            const INDEX_T* src = slot == CACHE_NONE
                ? reinterpret_cast<const INDEX_T*>(cache_host_row(cache, node) + cache.list_offset)
                : cache.lists + static_cast<size_t>(slot) * cache.degree;
            for (uint32_t j = lane; j < cache.degree; j += WARP_SIZE) dst[j] = src[j];
            list_only += slot == CACHE_NONE;
        }
    }
    if (lane == 0 && list_only != 0) atomicAdd(host_lists, list_only);
}
