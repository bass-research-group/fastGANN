#pragma once

#include "search/fetch.cuh"

/**
 * @brief Beam search with exact beam distances and estimate-pruned expansion, launched by gpu_search.
 *
 * Block b serves query b; theta 1 expands its parent with warp 0 or the whole block, larger theta one parent per warp.
 * Dynamic shared memory holds the buffers init_shared_memory lays out; the raw query is read from global memory. Exact
 * distances read float4 rows covering the dimension rounded up to 4, zero-padded in rows and query. The loop ends
 * when no parent is left or after args.max_iter iterations; the iteration count goes to args.iters.
 * @tparam CODEDIM RaBitQ code dimension fixed at compile time, or 0 for runtime padding
 * @tparam DEGREE graph degree fixed at compile time, or graph.degree: 0 for up to SHORT_DEGREE_MAX, LONG_DEGREE above
 * @tparam ELEMENT raw-vector element stored at the start of each row: float, __half or uint8_t (padded to 16 bytes)
 * @tparam FETCH where vectors and lists come from (see Fetch and FetchPolicy): GPU memory, the static cache with direct
 * reads of the missed host rows, or the same with a missed vector deferred until expansion
 * @param graph index rows, empty for a cached search
 * @param cache raw-vector cache view, read unless FETCH_RESIDENT
 */
template <QuantType QUANT, int CODEBITS, int CODEDIM, int DEGREE, typename ELEMENT, Fetch FETCH = FETCH_RESIDENT>
static __global__ __launch_bounds__(BLOCK_WIDTH, MIN_BLOCKS_PER_SM)
void QuantizedPrunedBeamSearch(const SearchArgs args, const GraphView graph, const CodeView code, CacheView cache = {})
{
    using Policy = FetchPolicy<FETCH, ELEMENT, DEGREE>;
    // candidate_buffer_capacity stays within 128 slots at every degree
    constexpr bool SMALL_SORT = (DEGREE == 0 || DEGREE <= 128) && THETA_MAX * PHASE2_KEEP <= 128;
    constexpr uint32_t MIN_SORT_WIDTH = SMALL_SORT ? (DEGREE >= WARP_SIZE || DEGREE == LONG_DEGREE ? WARP_SIZE : 1) : 0;
    static_assert(CODEDIM == 0 || QUANT == QUANT_RBQ);
    const ThetaData layout = args.layout;
    const int query_id = blockIdx.x;
    if (query_id >= args.nq) return;
    const float* query = args.queries + query_id * pad4(args.dim);
    const int max_degree = DEGREE > 0 ? DEGREE : graph.degree;
    size_t padded_dim = CODEDIM;
    if constexpr (CODEDIM == 0) {
        if constexpr (QUANT == QUANT_RBQ) padded_dim = static_cast<size_t>(node_paddim(args.dim, CODEBITS));
        else if constexpr (QUANT == QUANT_PQ) padded_dim = static_cast<size_t>(code.subspaces);
        else padded_dim = 1ULL << static_cast<size_t>(ceilf(log2f(args.dim)));
    }
    const int rowdim = pad4(args.dim);
    const uint32_t candidate_head = DEGREE >= WARP_SIZE || DEGREE == LONG_DEGREE ? static_cast<uint32_t>(WARP_SIZE)
                                                                                 : layout.head;

    // [1] lay out shared memory
    extern __shared__ __align__(16) char shared_memory[];
    const SearchBuffers buf = init_shared_memory<QUANT, CODEBITS, SMALL_SORT>(shared_memory, layout, static_cast<int>(padded_dim));
    __shared__ SearchState state;
    __shared__ typename Policy::Shared fetchshared;
    Policy fetch{cache, fetchshared};

    // [2] initialize the query factors, the policy state and the fetch state
    if (tidx() == 0) {
        state.qf.rotated_query = buf.rotated;
        state.qf.lut = buf.lut;
        state.policy = policy_init(layout.rho0);
        state.count = 0;
        state.iter = 0;
        fetch.start();
        if constexpr (DEGREE == LONG_DEGREE && FETCH != FETCH_RESIDENT) fetchshared.lists = long_lists(buf, args.theta);
    }

    // [3] pack the RaBitQ query before initializing the search buffers that held the rotation
    if constexpr (QUANT == QUANT_RBQ) {
        __syncthreads();
        prepare_query_rbq<CODEBITS>(query, state.qf, code.signs, code.center, args.dim, static_cast<int>(padded_dim),
                                    args.use_ip, buf.nodequery);
    }
    hashtable_init(buf.hash, args.bitlen);
    fill_empty(buf.beam, buf.beamdist, 0, layout.beam);
    fill_empty(buf.cand, buf.canddist, 0, layout.cand);
    fill_empty(buf.parents, buf.parentdist, 0, static_cast<uint32_t>(args.theta));
    __syncthreads();
    fetch.open();

    // [4] warp 0 seeds candidate slot 0 with the entry point and its exact distance
    if (warp_idx() == 0) {
        const DISTANCE_T entry_dist = warp_distance(rowdim, query, fetch.seed(graph), args.use_ip);
        if (lane_idx() == 0) {
            buf.cand[0] = graph.entry;
            buf.canddist[0] = entry_dist;
            state.policy.entry_distance = entry_dist;
            hashtable_insert(buf.hash, args.bitlen, graph.entry);
        }
    }

    // [5] prepare the MSE-only TurboQuant or PQ query
    if constexpr (QUANT == QUANT_TBM) {
        prepare_query_tbm<CODEBITS>(query, state.qf, code.signs, code.levels, code.center, args.dim,
                                    static_cast<int>(padded_dim), args.use_ip);
    } else if constexpr (QUANT == QUANT_PQ) {
        const float* pq_query = args.opq_queries != nullptr ? args.opq_queries + query_id * pad4(args.dim) : query;
        prepare_query_pq<CODEBITS>(pq_query, state.qf, code.signs, code.levels, code.center, args.dim,
                                   static_cast<int>(padded_dim), args.use_ip);
    }
    __syncthreads();

    // [6] iterate; iter lives in shared memory, advanced by thread 0, so no register holds it across the merge
    while (state.iter < args.max_iter) {
        // [7] merge the candidates into the beam (only the slots sort_width covers), then clear the beam tail and
        // the candidates
        dispatch_beam_management<MIN_SORT_WIDTH>(buf.beam, buf.beamdist, buf.radix,
            sort_width(layout.cand, state.count, candidate_head), layout.beam, state.iter == 0, state.count);
        __syncthreads();
        fill_empty(buf.beam, buf.beamdist, static_cast<uint32_t>(args.beam), layout.beam);
        fill_empty(buf.cand, buf.canddist, 0, layout.cand);

        // [8] update the policy and pick the parents
        pick_step<Policy::EXACT_PARENTS>(args, buf, state, layout.rho0, ~Policy::NODE_MASK,
                                        [&] { return fetch.cutoff(args, buf); });
        if (!state.parents) {
            break;
        }

        // [9] fetch what the parents' expansion reads
        fetch.parents(args, buf, state, query, rowdim);

        // [10] expand the parents into estimate-pruned candidates
        expand<QUANT, CODEBITS, DEGREE, MIN_SORT_WIDTH>(padded_dim, max_degree, args.bitlen, graph, code, layout, buf,
                                                        state, fetch.lists());

        // [11] score the compacted children, one warp per child
        fetch.template score<QUANT, CODEBITS>(args, graph, code, buf, state, query, rowdim, padded_dim);
        if (tidx() == 0) {
            state.iter++;
        }
        __syncthreads();
    }

    // [12] finish the beam and the fetch state, then write the K results
    fetch.template finish<MIN_SORT_WIDTH>(layout, buf, state, candidate_head, query_id);
    fetch.write(args, buf, query_id);
    if (tidx() == 0) args.iters[query_id] = static_cast<uint32_t>(state.iter);
}
