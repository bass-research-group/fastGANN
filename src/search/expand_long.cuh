#pragma once

#include "search/expand.cuh"

// The expansion for neighbor lists of any length, which the LONG_DEGREE kernels use above SHORT_DEGREE_MAX neighbors. A
// list is read in rounds of one warp, 32 neighbors each, the last round partly full, and only the best children so far
// are carried from round to round, so neither the registers nor the buffers grow with the degree.

/** @brief The best children of a list: on lanes 0 to count - 1 of the warp, in list order; MAX_INDEX elsewhere. */
struct BestChildren {
    INDEX_T child;
    DISTANCE_T estimate;
    bool valid;
    uint32_t valid_count;  // all unvisited neighbors of the rounds, same on every lane
    uint32_t near_count;   // those whose estimate is within the kth cutoff, same on every lane
};

/**
 * @brief Walk every stride-th round of a list from round `first`: check the neighbors against the visited set,
 * estimate them, one lane each, and keep the keep_count smallest estimates. Every lane of the warp must call it.
 * @param neighbors the list, nullptr for none
 * @param keep_count at most 32
 * @param cutoff distance of the K-th result, FLT_MAX when unset
 */
template <int CODEBITS, QuantType QUANT>
static __device__ __forceinline__ BestChildren best_children(
    const INDEX_T* neighbors, uint32_t degree, uint32_t first, uint32_t stride, int keep_count, DISTANCE_T cutoff,
    size_t padded_dim, const QueryFactors& qf, const GraphView& graph, const CodeView& code, INDEX_T* hash, int bitlen) {
    const int lane = lane_idx();
    const bool cutoff_valid = isfinite(static_cast<float>(cutoff)) && cutoff < FLT_MAX;
    // slot 0 carries the best children of the earlier rounds, slot 1 takes this round's neighbors
    INDEX_T child[2] = {MAX_INDEX, MAX_INDEX};
    DISTANCE_T estimate[2] = {FLT_MAX, FLT_MAX};
    bool valid[2] = {false, false};
    uint32_t valid_count = 0;
    uint32_t near_count = 0;
    for (uint32_t base = first * WARP_SIZE; neighbors != nullptr && base < degree; base += stride * WARP_SIZE) {
        // [1] this lane's neighbor, unless visited
        child[1] = base + lane < degree ? neighbors[base + lane] : MAX_INDEX;
        valid[1] = child[1] < graph.num_points && !hashtable_contains(hash, bitlen, child[1]);
        if (!__any_sync(FULL_MASK, valid[1])) continue;
        estimate[1] = node_warp<CODEBITS, QUANT>(code.codes, node_fact(code.facts, code.fact_stride, child[1]), code.stride,
                                                 child[1], valid[1], qf, static_cast<int>(padded_dim));
        valid_count += __popc(__ballot_sync(FULL_MASK, valid[1]));
        valid[1] = valid[1] && isfinite(estimate[1]);
        near_count += __popc(__ballot_sync(FULL_MASK, valid[1] && cutoff_valid && estimate[1] <= cutoff));

        // [2] the smallest estimates so far, moved to the first lanes: the carried ones first, then the new ones
        bool kept[2];
        warp_keep_top_candidates<2>(estimate, valid, keep_count, kept);
        const uint32_t carried = __ballot_sync(FULL_MASK, kept[0]);
        const uint32_t added = __ballot_sync(FULL_MASK, kept[1]);
        const int carried_count = __popc(carried);
        const bool old = lane < carried_count;
        valid[0] = lane < carried_count + __popc(added);
        uint32_t from = old ? carried : added;
        for (int skip = old ? lane : lane - carried_count; valid[0] && skip > 0; --skip) from &= from - 1u;
        const int source = valid[0] ? __ffs(from) - 1 : lane;
        const INDEX_T old_child = __shfl_sync(FULL_MASK, child[0], source);
        const INDEX_T new_child = __shfl_sync(FULL_MASK, child[1], source);
        const DISTANCE_T old_estimate = __shfl_sync(FULL_MASK, estimate[0], source);
        const DISTANCE_T new_estimate = __shfl_sync(FULL_MASK, estimate[1], source);
        child[0] = !valid[0] ? MAX_INDEX : old ? old_child : new_child;
        estimate[0] = !valid[0] ? FLT_MAX : old ? old_estimate : new_estimate;
    }
    return {child[0], estimate[0], valid[0], valid_count, near_count};
}

/**
 * @brief Insert each warp's kept children, at most one per lane, into the visited table and compact the new ones with
 * their estimates into the candidate buffer, at most `capacity` of them. Every thread of the block must call it. It
 * starts with a barrier, so every warp finishes its visited checks before any warp inserts, and ends with one.
 */
static __device__ __forceinline__ void insert_children(INDEX_T child, DISTANCE_T estimate, bool keep, uint32_t capacity,
                                                       const SearchBuffers& buf, int bitlen, SearchState& state) {
    __syncthreads();
    const uint32_t inserted = keep ? hashtable_insert(buf.hash, bitlen, child) : 0u;
    const uint32_t accepted = __ballot_sync(FULL_MASK, inserted != 0);
    const uint32_t base = allocate_warp_compact_slots(__popc(accepted), &state.count, state.warpcounts,
                                                      state.warpcounts + block_warps());
    const uint32_t slot = base + __popc(accepted & ((1u << lane_idx()) - 1u));
    if (inserted != 0 && slot < capacity) {
        buf.cand[slot] = child;
        buf.canddist[slot] = estimate;
    }
    __syncthreads();
}

/**
 * @brief expand for lists of any length. Every thread of the block calls it; it ends with a barrier.
 *
 * Phase 1 deals the rounds of its one parent to the warps and sorts their best children together; phase 2 gives each
 * parent one warp. Children are kept by the rules of the shorter lists, always on their estimates. The candidate
 * buffer needs LONG_SLOTS slots.
 */
template <QuantType QUANT, int CODEBITS, uint32_t MIN_SORT_WIDTH>
static __device__ __forceinline__ void expand_long(size_t padded_dim, int max_degree, int bitlen, const GraphView& graph,
                                                   const CodeView& code, const ThetaData& layout, const SearchBuffers& buf,
                                                   SearchState& state, const INDEX_T* lists) {
    const uint32_t degree = static_cast<uint32_t>(max_degree);
    const int lane = lane_idx();
    const int warps = block_warps();
    const DISTANCE_T cutoff = state.cutoff;
    const bool cutoff_valid = isfinite(static_cast<float>(cutoff)) && cutoff < FLT_MAX;
    const int keep_count = min(keep_count_for_expander(degree, state.policy), PHASE1_KEEP);
    const auto neighbors = [&](uint32_t parent) -> const INDEX_T* {
        const INDEX_T node = parent < state.parents ? buf.parents[parent] : MAX_INDEX;
        if (node == MAX_INDEX) return nullptr;
        return lists != nullptr ? lists + static_cast<size_t>(parent) * degree
                                : reinterpret_cast<const INDEX_T*>(graph_row(graph, node) + graph.neighbor_offset);
    };
    const auto best = [&](const INDEX_T* list, uint32_t first, uint32_t stride) {
        return best_children<CODEBITS, QUANT>(list, degree, first, stride, keep_count, cutoff, padded_dim, state.qf, graph,
                                              code, buf.hash, bitlen);
    };

    // the cutoff tightens the keep count only when the unvisited neighbors exceed it, as for shorter lists
    const auto tightened = [&](uint32_t valid_count, uint32_t near_count) {
        const bool tighten = cutoff_valid && valid_count > static_cast<uint32_t>(keep_count);
        return min(keep_count_for_expander(degree, state.policy, tighten, near_count), PHASE1_KEEP);
    };

    if (state.policy.adaptive_spec_degree == 1) {
        // [1] every warp's best children of its rounds, PHASE1_KEEP slots each, sorted together
        const BestChildren found = best(neighbors(0), warp_idx(), warps);
        if (lane < PHASE1_KEEP) {
            buf.cand[warp_idx() * PHASE1_KEEP + lane] = found.child;
            buf.canddist[warp_idx() * PHASE1_KEEP + lane] = found.estimate;
        }
        const uint32_t valid_count = block_reduce_sum_u32(lane == 0 ? found.valid_count : 0u, state.warpcounts);
        const uint32_t near_count = block_reduce_sum_u32(lane == 0 ? found.near_count : 0u, state.warpcounts + warps);
        const int keep = tightened(valid_count, near_count);
        dispatch_candidate_sort<MIN_SORT_WIDTH>(buf.cand, buf.canddist, layout.cand, buf.radix);
        __syncthreads();

        // [2] warp 0 takes the first `keep` and inserts them
        INDEX_T child = MAX_INDEX;
        DISTANCE_T estimate = FLT_MAX;
        if (tidx() < keep) {
            child = buf.cand[tidx()];
            estimate = buf.canddist[tidx()];
        }
        __syncthreads();
        fill_empty(buf.cand, buf.canddist, 0, layout.cand);
        insert_children(child, estimate, child != MAX_INDEX, layout.cand, buf, bitlen, state);
    } else {
        for (uint32_t wave = 0; wave < state.parents; wave += warps) {
            const BestChildren found = best(neighbors(wave + warp_idx()), 0, 1);
            const int keep = tightened(found.valid_count, found.near_count);
            const DISTANCE_T estimate[1] = {found.estimate};
            const bool valid[1] = {found.valid};
            bool kept[1];
            warp_keep_top_candidates<1>(estimate, valid, keep, kept);
            insert_children(found.child, found.estimate, kept[0], layout.keep, buf, bitlen, state);
        }
        if (tidx() == 0 && state.count > layout.keep) state.count = layout.keep;
        __syncthreads();
    }
}
