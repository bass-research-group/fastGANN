#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>

#include "common/utils.cuh"
#include "hashmap/hash_table.cuh"
#include "beam/sort.cuh"
#include "quant/rotate_query.cuh"

// Search constants (the paper's settings) and the shared-memory layout the planner sizes launches with. Phase 1
// expands PHASE1_THETA parents at a rho keeping PHASE1_KEEP neighbors, raised by expander progress; after
// TOP1_WARMUP_STALL_ITERS iterations with an unchanged beam head, phase 2 expands theta parents at a rho keeping
// PHASE2_KEEP.

static constexpr int MAX_ITERATIONS = 1 << 10;          // hard cap on search-loop iterations
static constexpr int GPU_SEARCH_ITER_CAP = 11;          // iteration cap in tenths of the beam size
static constexpr int SMALL_HASH_RESET_INTERVAL = 16;    // iterations between visited-hash resets
static constexpr int THETA_MAX = 32;                    // most parents per phase-2 iteration, one per active warp
static constexpr int PHASE1_THETA = 1;
static constexpr int PHASE1_KEEP = 16;                  // neighbors per parent phase 1 initially keeps
static constexpr int PHASE2_KEEP = 4;                   // neighbors per parent phase 2 keeps
static constexpr int TOP1_WARMUP_STALL_ITERS = 4;
static constexpr int SHORT_DEGREE_MAX = 64;             // longest neighbor list read in one round
static constexpr int LONG_DEGREE = -1;                  // DEGREE of the kernels for longer lists, see expand_long.cuh
static constexpr int LONG_SLOTS = BLOCK_WARPS * PHASE1_KEEP;  // candidates a longer list holds at once in phase 1

/** @brief Fraction pruned to keep `keep` neighbors per parent, zero if the degree fits. */
static __host__ __device__ inline float rho_for_keep(uint32_t degree, uint32_t keep) {
    return degree <= keep ? 0.0f : 1.0f - static_cast<float>(keep) / static_cast<float>(degree);
}

/** @brief Phase-2 rho (phase2_rho in QuantizationGraph::gpu_search), keeping PHASE2_KEEP neighbors. */
static __host__ __forceinline__ float compute_max_rho_bound(uint32_t degree) {
    return degree <= PHASE2_KEEP ? 0.0f : rho_for_keep(degree, PHASE2_KEEP);
}

/**
 * @brief Candidate buffer entries before rounding to a power of two: theta * PHASE2_KEEP, at least max_degree so one
 * parent's neighbors all fit, or LONG_SLOTS for a longer list, read in rounds. Shared by the kernel, its driver and
 * calculate_shared_mem_size.
 */
static __host__ __device__ inline uint32_t candidate_buffer_capacity(uint32_t max_degree, uint32_t theta) {
    const uint32_t max_capacity = theta * max_degree;
    uint32_t capacity = theta * static_cast<uint32_t>(PHASE2_KEEP);
    const uint32_t held = max_degree <= SHORT_DEGREE_MAX ? max_degree : static_cast<uint32_t>(LONG_SLOTS);
    if (capacity < held) capacity = held;
    if (capacity > max_capacity) capacity = max_capacity;
    return capacity;
}

/**
 * @brief Byte offset of the parents' lists of a LONG_DEGREE cached search, in dynamic shared memory after the parent
 * distances, which end at `end`. The other cached kernels hold their lists in static shared memory (CachedShared).
 */
static __host__ __device__ inline uint32_t long_lists_offset(uint32_t end) { return (end + 15u) & ~15u; }

/** @brief Runtime shared-memory byte offsets and sort bounds passed in kernel parameter memory. */
struct ThetaData {
    uint32_t cand;  // candidate buffer slots, a power of two
    uint32_t beam;  // padded beam slots (effective_sort_beam_size)
    // byte offsets, in this order after the beam and candidate ids at zero: their distances, visited hash, parent ids
    // and distances (theta slots each), then the tail (int8 query area, transient query and radix scratch)
    uint32_t dist;
    uint32_t hash;
    uint32_t node;
    uint32_t pdst;
    uint32_t tail;
    uint32_t keep;  // candidates a phase-2 iteration keeps
    uint32_t head;  // smallest candidate sort width
    float rho0;     // initial phase-1 rho
};

/**
 * @brief Compute the shared-memory layout on the host, keeping derived offsets out of thread-local spills.
 * @param long_lists whether theta lists of `degree` ids follow the parent distances (long_lists_offset)
 */
static __host__ inline ThetaData theta_data(int beam, int degree, int bit_len, int theta, bool long_lists) {
    ThetaData data{};
    data.cand = round_up_power2_u32(candidate_buffer_capacity(degree, theta));
    data.beam = effective_sort_beam_size(beam);
    const uint32_t slots = data.beam + data.cand;
    data.dist = slots * static_cast<uint32_t>(sizeof(INDEX_T));
    data.hash = data.dist + slots * static_cast<uint32_t>(sizeof(DISTANCE_T));
    data.node = data.hash + hashtable_get_size(bit_len) * static_cast<uint32_t>(sizeof(INDEX_T));
    data.pdst = data.node + theta * static_cast<uint32_t>(sizeof(INDEX_T));
    data.tail = data.pdst + theta * static_cast<uint32_t>(sizeof(DISTANCE_T));
    if (long_lists) data.tail = long_lists_offset(data.tail) + theta * degree * static_cast<uint32_t>(sizeof(INDEX_T));
    data.keep = std::min(data.cand, theta * static_cast<uint32_t>(PHASE2_KEEP));
    data.head = std::min(data.cand, static_cast<uint32_t>(WARP_SIZE));
    data.rho0 = rho_for_keep(degree, PHASE1_KEEP);
    return data;
}

/**
 * @brief Dynamic shared memory bytes of QuantizedPrunedBeamSearch: the theta_data regions, then a uint4-aligned region
 * holding the larger of the float query transform and the candidate radix scratch. RaBitQ rotates at offset zero
 * before initializing the search buffers, so its allocation covers the larger of the rotation and the live layout.
 * MSE-only TurboQuant keeps the int8 rotated query and 64 level bytes of prepare_query_tbm, PQ the table of
 * prepare_query_pq.
 * @param subspaces PQ subspaces, unused for the others
 */
static __host__ inline uint32_t calculate_shared_mem_size(int dim, int beam_sz, int max_deg, int bitlen,
                                                          int bits, QuantType quant, int subspaces, int theta,
                                                          bool long_lists) {
    size_t padded_dim = 1ULL << static_cast<size_t>(ceilf(log2f(dim)));
    const bool nodeint = quant == QUANT_RBQ;
    if (nodeint) padded_dim = static_cast<size_t>(node_paddim(dim, bits));
    const size_t candidate_buffer_size = round_up_power2_u32(
        candidate_buffer_capacity(static_cast<uint32_t>(max_deg), static_cast<uint32_t>(theta)));
    const uint32_t padded_beam_size = effective_sort_beam_size(static_cast<uint32_t>(beam_sz));
    const size_t result_buffer_size = static_cast<size_t>(padded_beam_size) + candidate_buffer_size;
    size_t size = 0;
    size += hashtable_get_size(bitlen) * sizeof(INDEX_T);
    size += result_buffer_size * sizeof(INDEX_T);
    size += result_buffer_size * sizeof(DISTANCE_T);
    size += theta * sizeof(INDEX_T);
    size += theta * sizeof(DISTANCE_T);
    if (long_lists) {
        size = long_lists_offset(static_cast<uint32_t>(size)) + static_cast<size_t>(theta) * max_deg * sizeof(INDEX_T);
    }
    size = static_cast<size_t>(align_up_uintptr(size, alignof(uint4)));
    size_t transient = 0;
    if (nodeint) {
        size += node_query_words(bits, static_cast<int>(padded_dim)) * sizeof(int32_t);
        size = static_cast<size_t>(align_up_uintptr(size, alignof(uint4)));
    } else if (quant == QUANT_PQ) {
        size += pq_table_bytes(bits, subspaces);
        transient = static_cast<size_t>(subspaces) * pq_width(dim, subspaces) * sizeof(float);
    } else {
        const int pd = static_cast<int>(padded_dim);
        const int words = bits == 6 ? node_mse_words<6>(pd) : bits == 4 ? node_mse_words<4>(pd) : node_mse_words<2>(pd);
        size += (words + 16) * sizeof(int32_t);
        size = static_cast<size_t>(align_up_uintptr(size, alignof(uint4)));
        transient = padded_dim * sizeof(float);
    }
    if (candidate_buffer_size > 256) {
        const size_t radix = align_up_uintptr(size, candidate_radix_sort_scratch_alignment()) - size
            + candidate_radix_sort_scratch_bytes();
        transient = transient > radix ? transient : radix;
    }
    size += transient;
    if (nodeint) size = std::max(size, padded_dim * sizeof(float));
    return static_cast<uint32_t>(size);
}
