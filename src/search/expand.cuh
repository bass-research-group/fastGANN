#pragma once

#include "search/policy.cuh"
#include "hashmap/hash_table.cuh"
#include "distance/distance.cuh"
#include "beam/dispatch.cuh"
#include "quant/estimate.cuh"

/*-------------------------------------------- warp and block helpers --------------------------------------------*/
/**
 * @brief Block-wide sum of one count per thread, returned on every thread; counts phase-1 estimates within the kth
 * cutoff. Every thread of the block must call it; it holds two __syncthreads.
 * @param warp_counts shared scratch with one counter per active warp
 */
static __device__ __forceinline__ uint32_t block_reduce_sum_u32(uint32_t thread_count, uint32_t *warp_counts) {
    const int lane_id = tidx() & (WARP_SIZE - 1);
    const int warp_id = tidx() / WARP_SIZE;

    const uint32_t sum = warp_reduce_sum(thread_count);
    if (lane_id == 0)
        warp_counts[warp_id] = sum;
    __syncthreads();

    if (warp_id == 0) {
        const uint32_t total = warp_reduce_sum((lane_id < block_warps()) ? warp_counts[lane_id] : 0u);
        if (lane_id == 0)
            warp_counts[0] = total;
    }
    __syncthreads();
    return warp_counts[0];
}

/**
 * @brief Reserve consecutive candidate slots for each warp's accepted children (phase-2 compaction); returns this
 * warp's first slot. Every thread of the block must call it; it holds two __syncthreads. Warps take slots in warp
 * order after the current *compact_count (shared), which grows by the block total.
 * @param accepted_count this warp's accepted children, same on every lane
 * @param warp_counts shared scratch with one counter per active warp
 * @param warp_bases one base per active warp followed by the block base
 */
static __device__ __forceinline__ uint32_t allocate_warp_compact_slots(
    uint32_t accepted_count, uint32_t *compact_count, uint32_t *warp_counts, uint32_t *warp_bases) {
    const int lane_id = tidx() & (WARP_SIZE - 1);
    const int warp_id = tidx() / WARP_SIZE;
    const int warps = block_warps();

    if (lane_id == 0)
        warp_counts[warp_id] = accepted_count;
    __syncthreads();

    if (warp_id == 0) {
        uint32_t count = (lane_id < warps) ? warp_counts[lane_id] : 0u;
        uint32_t inclusive = count;
        for (int offset = 1; offset < WARP_SIZE; offset <<= 1) {
            const uint32_t other = __shfl_up_sync(FULL_MASK, inclusive, offset);
            if (lane_id >= offset)
                inclusive += other;
        }
        if (lane_id < warps) warp_bases[lane_id] = inclusive - count;
        const uint32_t round_total = __shfl_sync(FULL_MASK, inclusive, warps - 1);
        if (lane_id == 0) {
            const uint32_t block_base = *compact_count;
            *compact_count = block_base + round_total;
            warp_bases[warps] = block_base;
        }
    }
    __syncthreads();
    return warp_bases[warps] + warp_bases[warp_id];
}

/**
 * @brief Count the valid entries of a candidate buffer (index not invalid_index, distance below FLT_MAX), returned on
 * every thread; phase 1 uses it to decide whether estimation is needed. Every thread of the block must call it; it
 * holds three __syncthreads.
 * @param warp_counts shared scratch with one counter per active warp
 */
template <typename INDEX_T, typename DISTANCE_T>
static __device__ __forceinline__ uint32_t count_valid_candidates_warp_reduced(
    const INDEX_T *candidate_index, const DISTANCE_T *candidate_distance,
    int candidate_count, INDEX_T invalid_index, uint32_t *warp_counts) {
    const int lane_id = tidx() & (WARP_SIZE - 1);
    const int warp_id = tidx() / WARP_SIZE;

    if (lane_id == 0)
        warp_counts[warp_id] = 0;
    __syncthreads();

    uint32_t warp_valid_count = 0;
    for (int base = warp_id * WARP_SIZE; base < candidate_count; base += blockDim.x) {
        const int i = base + lane_id;
        const bool valid = i < candidate_count && candidate_index[i] != invalid_index && candidate_distance[i] < FLT_MAX;
        warp_valid_count += __popc(__ballot_sync(FULL_MASK, valid));
    }

    if (lane_id == 0)
        warp_counts[warp_id] = warp_valid_count;
    __syncthreads();

    if (warp_id == 0) {
        const uint32_t total = warp_reduce_sum((lane_id < block_warps()) ? warp_counts[lane_id] : 0u);
        if (lane_id == 0)
            warp_counts[0] = total;
    }
    __syncthreads();

    return warp_counts[0];
}

/**
 * @brief Phase-2 selection: which of this lane's SLOTS values are among the keep_k smallest valid values of the warp.
 * Lane l holds positions l, l + 32, ..., l + 32 * (SLOTS - 1); the lower position wins ties. Uses __reduce_min_sync,
 * so it needs sm_80 or newer. Every lane of the warp must call it.
 */
template <int SLOTS>
static __device__ __forceinline__ void warp_keep_top_candidates(const float (&value)[SLOTS], const bool (&valid)[SLOTS],
                                                                int keep_k, bool (&kept)[SLOTS]) {
    const int lane_id = tidx() & (WARP_SIZE - 1);
    // [1] order-preserving keys; + 0.0f folds -0.0f into +0.0f, invalid values take the largest key
    uint32_t key[SLOTS];
    int valid_count = 0;
#pragma unroll
    for (int s = 0; s < SLOTS; ++s) {
        const uint32_t bits = __float_as_uint(value[s] + 0.0f);
        const uint32_t flip = (bits & 0x80000000u) ? 0xffffffffu : 0x80000000u;
        key[s] = valid[s] ? (bits ^ flip) : 0xffffffffu;
        valid_count += __popc(__ballot_sync(FULL_MASK, valid[s]));
        kept[s] = false;
    }
    const int picks = min(keep_k, valid_count);

    // [2] each round keeps the lowest position that holds the smallest remaining key
    for (int round = 0; round < picks; ++round) {
        uint32_t least = key[0];
#pragma unroll
        for (int s = 1; s < SLOTS; ++s) least = min(least, key[s]);
        const uint32_t smallest = __reduce_min_sync(FULL_MASK, least);
        bool taken = false;
#pragma unroll
        for (int s = 0; s < SLOTS; ++s) {
            const uint32_t owners = __ballot_sync(FULL_MASK, key[s] == smallest);
            const bool win = !taken && lane_id == __ffs(owners) - 1;
            taken = taken || owners != 0;
            kept[s] = kept[s] || win;
            key[s] = win ? 0xffffffffu : key[s];
        }
    }
#pragma unroll
    for (int s = 0; s < SLOTS; ++s) kept[s] = kept[s] && valid[s];
}

/*-------------------------------------------- expansion --------------------------------------------*/
/**
 * @brief Phase-1 expansion of QuantizedPrunedBeamSearch, the whole block working on parent_node_list[0].
 *
 * Gathers the unvisited neighbors, estimates and prunes them only when they exceed the keep budget, then inserts the
 * kept children into the visited table, one thread per entry, and compacts them to the front of the candidate buffer
 * with their estimates as distances, or FLT_MAX when estimation was skipped, for the kernel's exact-distance pass.
 * Every other candidate slot ends as MAX_INDEX / FLT_MAX. Only the first blockDim.x entries are inserted, so
 * candidate_buffer_size must not exceed blockDim.x. Every thread of the block must call it; the final compaction
 * writes are not followed by a barrier.
 *
 * @tparam MIN_WIDTH minimum width for a power-of-two buffer of at most 128 slots, or 0 for general sizes
 * @param current_kth_cutoff distance of the K-th beam entry, FLT_MAX when unset
 * @param candidate_radix_scratch radix sort scratch, used above 256 candidates
 * @param warp_stat_counts shared scratch, one count per active warp then one insert count per active warp
 * @param parent_lists neighbor ids of the parents, max_degree apart, with a partial graph; nullptr reads graph
 */
template <int CODEBITS, QuantType QUANT, uint32_t MIN_WIDTH = 0>
static __device__ __forceinline__ void collect_phase1_candidates_block_scan(
    size_t padded_dim, int max_degree,
    const QueryFactors* __restrict__ qf, const GraphView& graph, const CodeView& code,
    INDEX_T* __restrict__ hash_table, int bitlen,
    const INDEX_T* __restrict__ parent_node_list,
    uint32_t candidate_buffer_size,
    const GPUAdaptiveSearchState* __restrict__ adaptive_state,
    DISTANCE_T current_kth_cutoff,
    INDEX_T* __restrict__ candidate_index,
    DISTANCE_T* __restrict__ candidate_distance,
    void* candidate_radix_scratch,
    uint32_t* __restrict__ kth_near_count,
    uint32_t* __restrict__ compact_candidate_count,
    uint32_t* __restrict__ warp_stat_counts,
    const INDEX_T* parent_lists = nullptr)
{
    const int warps = block_warps();
    const uint32_t candidate_work_count = (static_cast<uint32_t>(max_degree) < candidate_buffer_size) ? static_cast<uint32_t>(max_degree) : candidate_buffer_size;
    const INDEX_T parent_node = parent_node_list[0];
    const bool parent_valid = parent_node != MAX_INDEX;
    const float* parent_row = parent_valid ? graph_row(graph, parent_node) : nullptr;
    const INDEX_T* parent_neighbors = !parent_valid ? nullptr : parent_lists != nullptr ? parent_lists
                                    : reinterpret_cast<const INDEX_T*>(parent_row + graph.neighbor_offset);

    // [1] gather the parent's unvisited neighbors into the candidate buffer
    for (int i = tidx(); i < static_cast<int>(candidate_buffer_size); i += blockDim.x) {
        INDEX_T child_id = MAX_INDEX;
        if (i < static_cast<int>(candidate_work_count) && parent_valid) {
            child_id = parent_neighbors[i];
            if (child_id >= graph.num_points || hashtable_contains(hash_table, bitlen, child_id)) {
                child_id = MAX_INDEX;
            }
        }
        candidate_index[i] = child_id;
        candidate_distance[i] = (child_id == MAX_INDEX) ? FLT_MAX : 0.0f;
    }
    __syncthreads();

    // [2] count valid neighbors; estimation is skipped when they all fit the keep budget
    const int keep_count = keep_count_for_expander(candidate_work_count, *adaptive_state);
    const uint32_t valid_candidate_count = count_valid_candidates_warp_reduced(
        candidate_index, candidate_distance, static_cast<int>(candidate_work_count), MAX_INDEX, warp_stat_counts);
    const bool keep_all_valid = keep_count >= static_cast<int>(valid_candidate_count);
    int effective_keep_count = keep_count;

    if (!keep_all_valid) {
        // [3] estimate each valid neighbor, 8 lanes per neighbor (the phase-2 paths use one lane per neighbor)
        constexpr int lanes_per_neighbor = 8;
        constexpr int groups_per_warp = WARP_SIZE / lanes_per_neighbor;
        const int group_lane = lane_idx() & (lanes_per_neighbor - 1);
        const int warp_group = lane_idx() / lanes_per_neighbor;

        for (int base = warp_idx() * groups_per_warp; base < static_cast<int>(candidate_work_count);
             base += warps * groups_per_warp) {
            const int i = base + warp_group;
            bool valid_candidate = i < static_cast<int>(candidate_work_count) && candidate_index[i] != MAX_INDEX;
            DISTANCE_T est_dist = FLT_MAX;
            if (valid_candidate) {
                est_dist = node_estimate<CODEBITS, lanes_per_neighbor, QUANT>(
                    code.codes, code.facts, code.stride, code.fact_stride, candidate_index[i], *qf,
                    static_cast<int>(padded_dim));
                valid_candidate = isfinite(est_dist);
                if (group_lane == 0) {
                    candidate_distance[i] = valid_candidate ? est_dist : FLT_MAX;
                    if (!valid_candidate) {
                        candidate_index[i] = MAX_INDEX;
                    }
                }
            }
        }
        __syncthreads();

        // [4] tighten the keep count by the estimates within current_kth_cutoff, when the beam is full
        const DISTANCE_T kth_cutoff = current_kth_cutoff;
        const bool kth_cutoff_valid = isfinite(static_cast<float>(kth_cutoff)) && kth_cutoff < FLT_MAX;
        if (tidx() == 0) {
            *kth_near_count = 0;
        }
        __syncthreads();

        if (kth_cutoff_valid) {
            uint32_t thread_near_count = 0;
            for (int i = tidx(); i < static_cast<int>(candidate_work_count); i += blockDim.x) {
                const DISTANCE_T dist = candidate_distance[i];
                if (candidate_index[i] != MAX_INDEX && isfinite(dist) && dist <= kth_cutoff) {
                    thread_near_count++;
                }
            }
            const uint32_t block_near_count = block_reduce_sum_u32(thread_near_count, warp_stat_counts);
            if (tidx() == 0) *kth_near_count = block_near_count;
        }
        __syncthreads();

        effective_keep_count = keep_count_for_expander(candidate_work_count, *adaptive_state, kth_cutoff_valid, *kth_near_count);

        // [5] sort the estimates and invalidate entries past the keep count
        dispatch_candidate_sort<MIN_WIDTH>(
            candidate_index, candidate_distance, candidate_buffer_size,
            candidate_radix_scratch);
        __syncthreads();

        for (int i = tidx(); i < static_cast<int>(candidate_buffer_size); i += blockDim.x) {
            if (i >= effective_keep_count) {
                candidate_index[i] = MAX_INDEX;
                candidate_distance[i] = FLT_MAX;
            }
        }
        __syncthreads();
    }

    // [6] one thread per entry inserts its kept child; entries past the keep count are already MAX_INDEX
    INDEX_T child_id = MAX_INDEX;
    DISTANCE_T child_est = FLT_MAX;
    uint32_t inserted = 0;
    if (tidx() < candidate_buffer_size) {
        child_id = candidate_index[tidx()];
        child_est = candidate_distance[tidx()];
        if (child_id != MAX_INDEX && child_est < FLT_MAX) {
            inserted = hashtable_insert(hash_table, bitlen, child_id);
        }
    }
    const uint32_t inserted_mask = __ballot_sync(FULL_MASK, inserted != 0);
    uint32_t* inserted_counts = warp_stat_counts + warps;
    if (lane_idx() == 0) {
        inserted_counts[warp_idx()] = __popc(inserted_mask);
    }
    __syncthreads();

    // [7] compact the inserted children to the front; every slot lies below the total, so clearing
    // entries at or past it never overwrites a compacted child
    uint32_t slot_base = 0;
    uint32_t inserted_total = 0;
    for (int w = 0; w < warps; ++w) {
        const uint32_t count = inserted_counts[w];
        slot_base += (w < warp_idx()) ? count : 0u;
        inserted_total += count;
    }
    if (inserted) {
        const uint32_t slot = slot_base + __popc(inserted_mask & ((1u << lane_idx()) - 1u));
        candidate_index[slot] = child_id;
        candidate_distance[slot] = keep_all_valid ? FLT_MAX : child_est;
    }
    if (tidx() < candidate_buffer_size && tidx() >= inserted_total) {
        candidate_index[tidx()] = MAX_INDEX;
        candidate_distance[tidx()] = FLT_MAX;
    }
    if (tidx() == 0) {
        *compact_candidate_count = inserted_total;
    }
}

/**
 * @brief Phase-1 expansion by warp 0 alone for at most 32 neighbors, the counterpart of
 * collect_phase1_candidates_block_scan, whose parameters it shares.
 *
 * Lane l takes neighbor l and estimates it on its own; the keep rule, the (estimate, node id) order of the kept
 * children and the inserts are those of the block scan, so the candidates are the same set, written to the front
 * with their estimates, or FLT_MAX when estimation was skipped. Slots past the inserted children keep the
 * MAX_INDEX / FLT_MAX the kernel cleared them to. Every thread of the block may call it; only warp 0 works.
 */
template <int CODEBITS, QuantType QUANT>
static __device__ inline void collect_phase1_candidates_warp(
    int padded_dim, int max_degree,
    const QueryFactors* __restrict__ qf, const GraphView& graph, const CodeView& code,
    INDEX_T* __restrict__ hash_table, int bitlen,
    const INDEX_T* __restrict__ parent_node_list,
    uint32_t candidate_buffer_size, const GPUAdaptiveSearchState* __restrict__ adaptive_state,
    DISTANCE_T current_kth_cutoff,
    INDEX_T* __restrict__ candidate_index, DISTANCE_T* __restrict__ candidate_distance,
    uint32_t* __restrict__ compact_candidate_count,
    const INDEX_T* parent_lists = nullptr)
{
    if (warp_idx() != 0) return;
    const int lane = lane_idx();
    const uint32_t work = (static_cast<uint32_t>(max_degree) < candidate_buffer_size) ? static_cast<uint32_t>(max_degree) : candidate_buffer_size;
    const INDEX_T parent_node = parent_node_list[0];
    const bool parent_valid = parent_node != MAX_INDEX;
    const float* parent_row = parent_valid ? graph_row(graph, parent_node) : nullptr;

    // [1] this lane's neighbor, unless visited
    INDEX_T child_id = MAX_INDEX;
    if (parent_valid && static_cast<uint32_t>(lane) < work) {
        child_id = (parent_lists != nullptr ? parent_lists : reinterpret_cast<const INDEX_T*>(parent_row + graph.neighbor_offset))[lane];
        if (child_id >= graph.num_points || hashtable_contains(hash_table, bitlen, child_id)) child_id = MAX_INDEX;
    }
    bool valid = child_id != MAX_INDEX;

    // [2] estimate and select only when the valid neighbors exceed the keep budget
    const int keep_count = keep_count_for_expander(work, *adaptive_state);
    const int valid_count = __popc(__ballot_sync(FULL_MASK, valid));
    bool keep = valid;
    DISTANCE_T est_dist = FLT_MAX;
    if (keep_count < valid_count) {
        est_dist = node_warp<CODEBITS, QUANT>(code.codes, node_fact(code.facts, code.fact_stride, child_id), code.stride,
                                              child_id, valid, *qf, padded_dim);
        valid = valid && isfinite(est_dist);
        if (!valid) est_dist = FLT_MAX;

        // [3] the kth-cutoff budget, then the effective_keep smallest by (estimate, node id)
        const DISTANCE_T kth_cutoff = current_kth_cutoff;
        const bool kth_cutoff_valid = isfinite(static_cast<float>(kth_cutoff)) && kth_cutoff < FLT_MAX;
        const uint32_t near_count = kth_cutoff_valid ? __popc(__ballot_sync(FULL_MASK, valid && est_dist <= kth_cutoff)) : 0u;
        const int effective_keep = keep_count_for_expander(work, *adaptive_state, kth_cutoff_valid, near_count);
        const uint64_t key = valid ? pack_key(est_dist, child_id) : pack_key(FLT_MAX, MAX_INDEX);
        uint64_t sorted[1] = {key};
        INDEX_T unused[1];
        warp_sort<uint64_t, INDEX_T, 1, 32, true>(sorted, unused);
        const uint64_t last_key = __shfl_sync(FULL_MASK, sorted[0], min(effective_keep, WARP_SIZE) - 1);
        keep = valid && key <= last_key && est_dist < FLT_MAX;
    }

    // [4] insert the kept children and compact them to the front
    const uint32_t inserted = keep ? hashtable_insert(hash_table, bitlen, child_id) : 0u;
    const uint32_t inserted_mask = __ballot_sync(FULL_MASK, inserted != 0);
    if (inserted) {
        const uint32_t slot = __popc(inserted_mask & ((1u << lane) - 1u));
        candidate_index[slot] = child_id;
        candidate_distance[slot] = est_dist;
    }
    if (lane == 0) *compact_candidate_count = __popc(inserted_mask);
}

/**
 * @brief Phase-2 expansion of QuantizedPrunedBeamSearch, one warp per parent.
 *
 * Each wave spans the active warps. Warp w takes parent task_base + w, and lane l checks neighbors l, l + 32, ...
 * All warps check and prune before any insert. Inserted children past capacity stay visited, and slot 0's survivors
 * precede slot 1's within each warp. Children are written with their estimates as distances, or FLT_MAX when the
 * parent's estimation was skipped. Every thread of the block must call it; each wave ends with a barrier.
 *
 * @tparam SLOTS neighbors per lane, ceil(parent_work_count / WARP_SIZE)
 * @tparam CHILDREN lanes that may hold a neighbor: WARP_SIZE, or 16 when SLOTS is 1 and parent_work_count <= 16
 * @param max_degree graph degree, the stride between parents' lists in parent_lists
 * @param keep_expanding number of selected parents
 * @param parent_work_count neighbors scanned per parent
 * @param compact_candidate_count shared count of compacted children, may exceed candidate_collect_capacity
 * @param warp_stat_counts one count and one base per active warp followed by the block base
 * @param parent_lists neighbor ids of the parents with a partial graph; nullptr reads graph
 */
template <int SLOTS, int CODEBITS, QuantType QUANT, int CHILDREN = WARP_SIZE>
static __device__ __forceinline__ void collect_phase2_candidates_warp_local(
    size_t padded_dim, int max_degree,
    const QueryFactors* __restrict__ qf, const GraphView& graph, const CodeView& code,
    INDEX_T* __restrict__ hash_table, int bitlen,
    const INDEX_T* __restrict__ parent_node_list,
    uint32_t keep_expanding, uint32_t parent_work_count,
    const GPUAdaptiveSearchState* __restrict__ adaptive_state,
    DISTANCE_T current_kth_cutoff,
    INDEX_T* __restrict__ candidate_index,
    DISTANCE_T* __restrict__ candidate_distance,
    uint32_t* __restrict__ compact_candidate_count,
    uint32_t candidate_collect_capacity,
    uint32_t* __restrict__ warp_stat_counts,
    const INDEX_T* parent_lists = nullptr) {
    const int tid = tidx();
    const int warp_id = tid / WARP_SIZE;
    const int lane_id = tid % WARP_SIZE;
    const int warps = block_warps();

    for (int task_base = 0; task_base < static_cast<int>(keep_expanding); task_base += warps) {
        // [1] check each of this lane's neighbors of this warp's parent against the visited set
        const uint32_t parent_idx = static_cast<uint32_t>(task_base + warp_id);
        const INDEX_T parent_node = (parent_idx < keep_expanding) ? parent_node_list[parent_idx] : MAX_INDEX;
        const bool task_active = parent_idx < keep_expanding && parent_node != MAX_INDEX;
        const float* parent_row = task_active ? graph_row(graph, parent_node) : nullptr;
        const INDEX_T* parent_neighbors = !task_active ? nullptr : parent_lists != nullptr
            ? parent_lists + static_cast<size_t>(parent_idx) * max_degree : reinterpret_cast<const INDEX_T*>(parent_row + graph.neighbor_offset);

        INDEX_T child[SLOTS];
        bool valid[SLOTS];
        int raw_valid_count = 0;
#pragma unroll
        for (int s = 0; s < SLOTS; ++s) {
            const uint32_t neighbor = static_cast<uint32_t>(lane_id + s * WARP_SIZE);
            child[s] = MAX_INDEX;
            valid[s] = false;
            if (task_active && neighbor < parent_work_count) {
                child[s] = parent_neighbors[neighbor];
                valid[s] = child[s] != MAX_INDEX && child[s] < graph.num_points && !hashtable_contains(hash_table, bitlen, child[s]);
            }
            raw_valid_count += __popc(__ballot_sync(FULL_MASK, valid[s]));
        }

        // [2] estimate only when the valid neighbors exceed the keep budget
        const int keep_count = task_active ? keep_count_for_expander(parent_work_count, *adaptive_state) : 0;
        const bool keep_all_valid = keep_count >= raw_valid_count;

        DISTANCE_T estimate[SLOTS];
#pragma unroll
        for (int s = 0; s < SLOTS; ++s) {
            estimate[s] = FLT_MAX;
            if (!keep_all_valid) {
                estimate[s] = node_warp<CODEBITS, QUANT, CHILDREN>(
                    code.codes, node_fact(code.facts, code.fact_stride, child[s]), code.stride, child[s], valid[s],
                    *qf, static_cast<int>(padded_dim));
                valid[s] = valid[s] && isfinite(estimate[s]);
            }
        }

        // [3] tighten the budget by the kth-result cutoff and keep the smallest estimates of the parent
        bool keep[SLOTS];
        if (keep_all_valid) {
#pragma unroll
            for (int s = 0; s < SLOTS; ++s) keep[s] = valid[s];
        } else {
            const DISTANCE_T kth_cutoff = current_kth_cutoff;
            const bool kth_cutoff_valid = isfinite(static_cast<float>(kth_cutoff)) && kth_cutoff < FLT_MAX;
            uint32_t near_count = 0;
#pragma unroll
            for (int s = 0; s < SLOTS; ++s)
                near_count += __popc(__ballot_sync(FULL_MASK, valid[s] && kth_cutoff_valid && estimate[s] <= kth_cutoff));
            const int effective_keep_count =
                keep_count_for_expander(parent_work_count, *adaptive_state, kth_cutoff_valid, near_count);
            warp_keep_top_candidates<SLOTS>(estimate, valid, effective_keep_count, keep);
        }

        // [4] every warp finishes this wave's visited check before any warp inserts
        __syncthreads();
        uint32_t accepted[SLOTS];
        uint32_t total = 0;
#pragma unroll
        for (int s = 0; s < SLOTS; ++s) {
            const uint32_t inserted = keep[s] ? hashtable_insert(hash_table, bitlen, child[s]) : 0u;
            accepted[s] = __ballot_sync(FULL_MASK, inserted != 0);
            total += __popc(accepted[s]);
        }

        // [5] compact through one slot allocation, slot 0's survivors ahead of slot 1's
        const uint32_t base_slot = allocate_warp_compact_slots(
            total, compact_candidate_count, warp_stat_counts, warp_stat_counts + warps);
        const uint32_t lane_mask = (lane_id == 0) ? 0u : ((1u << lane_id) - 1u);
        uint32_t ahead = 0;
#pragma unroll
        for (int s = 0; s < SLOTS; ++s) {
            if ((accepted[s] >> lane_id) & 1u) {
                const uint32_t slot = base_slot + ahead + __popc(accepted[s] & lane_mask);
                if (slot < candidate_collect_capacity) {
                    candidate_index[slot] = child[s];
                    candidate_distance[slot] = estimate[s];
                }
            }
            ahead += __popc(accepted[s]);
        }
        // [6] every warp finishes this wave's inserts before the next wave checks
        __syncthreads();
    }
}
