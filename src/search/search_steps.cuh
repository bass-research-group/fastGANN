#pragma once

#include "search/expand_long.cuh"

/* Steps of one QuantizedPrunedBeamSearch iteration, each called by every thread of the block; the fetch policies in
 * fetch.cuh do the steps that read rows and lists. */

/**
 * @brief Warp 0 updates the policy and picks this iteration's parents while the other warps periodically reset the
 * visited table to the beam. Every thread of the block calls it; it ends with a barrier.
 * @tparam RECORD whether the picked parents' distances feed the expander progress here (they are exact)
 * @tparam CUTOFF callable returning the distance of the K-th result, run by one thread
 * @param state parents receives the picked count, 0 when the search converged
 * @param flags beam id bits cleared before a visited reinsert
 */
template <bool RECORD, typename CUTOFF>
static __device__ __forceinline__ void pick_step(const SearchArgs& args, const SearchBuffers& buf, SearchState& state,
                                                float rho0, INDEX_T flags, CUTOFF cutoff) {
    if (warp_idx() == 0) {
        if (lane_idx() == 0) {
            state.count = 0;
            state.cutoff = cutoff();
            policy_step(buf.beam, args.phase2_rho, rho0, args.theta, &state.policy);
        }
        __syncwarp();
        state.parents = pick_parents(state.policy.adaptive_spec_degree, args.beam, buf.beam, buf.beamdist, buf.parents,
                                    buf.parentdist);
        __syncwarp();
        if (RECORD && lane_idx() == 0 && state.parents) {
            record_selected_expander_dist(state.parents, buf.parentdist, &state.policy);
        }
    } else if ((state.iter + 1) % SMALL_HASH_RESET_INTERVAL == 0) {
        hashtable_init(buf.hash, args.bitlen, WARP_SIZE);
        named_sync(1, blockDim.x - WARP_SIZE);
        hashtable_restore(buf.hash, args.bitlen, buf.beam, args.beam, WARP_SIZE, flags);
    }
    __syncthreads();
}

/**
 * @brief Expand the picked parents into the candidate buffer. Every thread of the block calls it; it ends with a
 * barrier.
 *
 * A single parent (theta 1) runs on warp 0 alone when neighbors and codes are narrow (RaBitQ, PQ by code bytes, which
 * drive its estimate work), else block-wide; more parents take one warp each, one or two neighbors per lane.
 * @tparam DEGREE graph degree fixed at compile time, 0 for a runtime one up to SHORT_DEGREE_MAX, or LONG_DEGREE, which
 * goes to expand_long
 * @tparam MIN_SORT_WIDTH minimum width for a power-of-two buffer of at most 128 slots, or 0 for general sizes
 * @param state count receives the compacted children, at most layout.keep with several parents
 * @param lists the parents' neighbor ids with a partial graph, nullptr to read graph
 */
template <QuantType QUANT, int CODEBITS, int DEGREE, uint32_t MIN_SORT_WIDTH>
static __device__ __forceinline__ void expand(size_t padded_dim, int max_degree, int bitlen, const GraphView& graph,
                                              const CodeView& code, const ThetaData& layout, const SearchBuffers& buf,
                                              SearchState& state, const INDEX_T* lists) {
    if constexpr (DEGREE == LONG_DEGREE) {
        expand_long<QUANT, CODEBITS, MIN_SORT_WIDTH>(padded_dim, max_degree, bitlen, graph, code, layout, buf, state, lists);
        return;
    }
    const bool single_parent = state.policy.adaptive_spec_degree == 1;
    const bool narrow_code = QUANT != QUANT_TBM ? quant_bytes(padded_dim, CODEBITS) <= 64 : padded_dim <= 8 * WARP_SIZE;
    if (single_parent && narrow_code && max_degree <= WARP_SIZE) {
        collect_phase1_candidates_warp<CODEBITS, QUANT>(
            padded_dim, max_degree, &state.qf, graph, code, buf.hash, bitlen, buf.parents, layout.cand, &state.policy,
            state.cutoff, buf.cand, buf.canddist, &state.count, lists);
    } else if (single_parent) {
        collect_phase1_candidates_block_scan<CODEBITS, QUANT, MIN_SORT_WIDTH>(
            padded_dim, max_degree, &state.qf, graph, code, buf.hash, bitlen, buf.parents, layout.cand, &state.policy,
            state.cutoff, buf.cand, buf.canddist, buf.radix, &state.near_count, &state.count, state.warpcounts, lists);
    } else {
        const uint32_t parent_work_count = min(static_cast<uint32_t>(max_degree), layout.cand);
        auto collect = [&](auto slots, auto children) {
            collect_phase2_candidates_warp_local<decltype(slots)::value, CODEBITS, QUANT, decltype(children)::value>(
                padded_dim, max_degree, &state.qf, graph, code, buf.hash, bitlen, buf.parents, state.parents,
                parent_work_count, &state.policy, state.cutoff, buf.cand, buf.canddist, &state.count, layout.keep,
                state.warpcounts, lists);
        };
        // one or two neighbors per lane; up to 16 neighbors sit on lanes 0 to 15, so the estimates spread them over the
        // whole warp
        using ONE = std::integral_constant<int, 1>;
        using FULL = std::integral_constant<int, WARP_SIZE>;
        if (DEGREE != WARP_SIZE && parent_work_count <= WARP_SIZE / 2) {
            if constexpr (DEGREE != WARP_SIZE) collect(ONE{}, std::integral_constant<int, WARP_SIZE / 2>{});
        } else if (parent_work_count <= WARP_SIZE) {
            collect(ONE{}, FULL{});
        } else {
            collect(std::integral_constant<int, 2>{}, FULL{});
        }
        if (tidx() == 0 && state.count > layout.keep) state.count = layout.keep;
    }
    __syncthreads();
}

/**
 * @brief Write the first K beam entries of one query, one per thread, clearing the expanded bit; empty slots and
 * positions past the beam get MAX_INDEX / FLT_MAX. No repeats: a node enters the beam only through a successful
 * visited insert.
 */
static __device__ __forceinline__ void write_beam(const SearchArgs& args, const SearchBuffers& buf, int query_id) {
    for (int i = tidx(); i < args.K; i += blockDim.x) {
        const INDEX_T id = i < args.beam ? buf.beam[i] : MAX_INDEX;
        args.ids[query_id * args.K + i] = id == MAX_INDEX ? MAX_INDEX : id & 0x7fffffffu;
        args.dists[query_id * args.K + i] = id == MAX_INDEX ? FLT_MAX : buf.beamdist[i];
    }
}
