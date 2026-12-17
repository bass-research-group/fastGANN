#pragma once

#include <type_traits>

#include "search/search_steps.cuh"
#include "out_of_core/cache.cuh"
#include "out_of_core/delayed_fetch.cuh"

/*-------------------------------------------- fetch policies --------------------------------------------*/
/**
 * @brief Where QuantizedPrunedBeamSearch reads raw vectors and neighbor lists, one type per Fetch mode.
 *
 * Every policy offers the same steps, called by the kernel in this order: start (thread 0, before the first barrier),
 * open (every thread, after it), seed (the entry row), cutoff (one thread per iteration), parents (every thread, after
 * the parents are picked), lists (the gathered lists or nullptr), score (every thread, the children's exact distances),
 * finish (every thread, after the last iteration) and write (every thread). EXACT_PARENTS says whether the picked
 * parents' distances are exact when picked; NODE_MASK clears the beam flags from an id. score's query is the raw
 * query zero-padded to rowdim, the raw dimension rounded up to 4.
 *
 * @tparam DEGREE graph degree fixed at compile time, 0 for a runtime one up to SHORT_DEGREE_MAX, or LONG_DEGREE
 */
template <Fetch FETCH, typename ELEMENT, int DEGREE>
struct FetchPolicy;

/** @brief The whole index in GPU memory: rows and lists read in place, results from the beam. */
template <typename ELEMENT, int DEGREE>
struct FetchPolicy<FETCH_RESIDENT, ELEMENT, DEGREE> {
    static constexpr bool EXACT_PARENTS = true;
    static constexpr INDEX_T NODE_MASK = 0x7fffffffu;
    struct Shared {};

    // the cache view and shared state every policy is constructed with; unused here
    const CacheView& cache;
    Shared& shared;

    __device__ __forceinline__ void start() {}
    __device__ __forceinline__ void open() {}

    /** @brief Raw vector of the entry node, read from its index row. */
    __device__ __forceinline__ const ELEMENT* seed(const GraphView& graph) const {
        return reinterpret_cast<const ELEMENT*>(graph_row(graph, graph.entry));
    }

    /** @brief Keep-count cutoff: the loosened K-th beam distance, or FLT_MAX while the beam is not full. */
    __device__ __forceinline__ DISTANCE_T cutoff(const SearchArgs& args, const SearchBuffers& buf) const {
        return get_current_kth_cutoff(args.K, args.beam, buf.beam, buf.beamdist);
    }

    /** @brief Nothing to fetch for the parents: their lists sit in the index rows. */
    __device__ __forceinline__ void parents(const SearchArgs&, const SearchBuffers&, SearchState&, const float*, int) {}

    /** @brief Return nullptr: there are no gathered lists, the expansion reads the index rows. */
    __device__ __forceinline__ const INDEX_T* lists() const { return nullptr; }

    /**
     * @brief Exact distances of the compacted children from the index rows into canddist, one warp per child; up to
     * 256 dimensions a warp takes a pair of children, i and i + warps. Every thread calls it; it has no barrier.
     */
    template <QuantType QUANT, int CODEBITS>
    __device__ __forceinline__ void score(const SearchArgs& args, const GraphView& graph, const CodeView&,
                                          const SearchBuffers& buf, SearchState& state, const float* query, int rowdim,
                                          size_t) {
        const int warps = block_warps();
        const int count = static_cast<int>(state.count);
        if (args.dim > 8 * WARP_SIZE) {
            for (int i = warp_idx(); i < count; i += warps) {
                const DISTANCE_T dist = warp_distance(
                    rowdim, query, reinterpret_cast<const ELEMENT*>(graph_row(graph, buf.cand[i])), args.use_ip);
                if (lane_idx() == 0) buf.canddist[i] = dist;
            }
        } else {
            for (int i = warp_idx(); i < count; i += 2 * warps) {
                const int j = i + warps;
                const bool second = j < count;
                const INDEX_T first_id = buf.cand[i];
                const INDEX_T second_id = second ? buf.cand[j] : first_id;
                DISTANCE_T first_dist, second_dist;
                warp_distance2(rowdim, query, reinterpret_cast<const ELEMENT*>(graph_row(graph, first_id)),
                               reinterpret_cast<const ELEMENT*>(graph_row(graph, second_id)), args.use_ip, first_dist,
                               second_dist);
                if (lane_idx() == 0) {
                    buf.canddist[i] = first_dist;
                    if (second) buf.canddist[j] = second_dist;
                }
            }
        }
    }

    /**
     * @brief Merge the final candidates into the beam; when the iteration cap ended the loop it merges the last round.
     * After a loop that ended with no parents the candidate buffer is already cleared, so the merge changes nothing.
     * Every thread calls it; it ends with a barrier.
     * @param head smaller of the candidate buffer and WARP_SIZE, for sort_width
     */
    template <uint32_t MIN_SORT_WIDTH>
    __device__ __forceinline__ void finish(const ThetaData& layout, const SearchBuffers& buf, const SearchState& state,
                                           uint32_t head, int) {
        dispatch_beam_management<MIN_SORT_WIDTH>(buf.beam, buf.beamdist, buf.radix,
            sort_width(layout.cand, state.count, head), layout.beam, false, state.count);
        __syncthreads();
    }

    /** @brief Write the first K beam entries. */
    __device__ __forceinline__ void write(const SearchArgs& args, const SearchBuffers& buf, int query_id) const {
        write_beam(args, buf, query_id);
    }
};

/** @brief State every cached search keeps per block: the counters, this block's list buffer and the parents' lists. */
template <int DEGREE>
struct CachedShared {
    uint32_t looks;                        // children scored
    uint32_t list_reads;                    // parent lists read from host memory
    uint32_t list_hits;                     // parent lists found in the list buffer
    uint32_t list_buffer;                   // this block's list buffer, CACHE_NONE when the buffers are off
    uint32_t host_reads[BLOCK_WARPS];       // rows read from host memory, one count per warp
    // one list per picked parent: here, or for LONG_DEGREE a pointer to dynamic shared memory, set by the kernel
    alignas(16) std::conditional_t<DEGREE == LONG_DEGREE, INDEX_T*,
                                   INDEX_T[THETA_MAX * (DEGREE > 0 ? DEGREE : SHORT_DEGREE_MAX)]> lists;
};

/**
 * @brief The steps the direct and the delayed fetch share: the counters, the list buffer, the seed row and the lists.
 * @tparam SHARED per-block shared state, CachedShared or one extending it
 */
template <typename ELEMENT, typename SHARED>
struct CachedFetch {
    const CacheView& cache;
    SHARED& shared;
    uint32_t host_reads = 0;  // rows this lane read from host memory, counted by lane 0 of each warp

    /** @brief Zero the counters and claim a list buffer; thread 0 before the first barrier. */
    __device__ __forceinline__ void start() {
        shared.looks = 0;
        shared.list_reads = 0;
        shared.list_hits = 0;
        shared.list_buffer = cache.list_slots != 0 ? cache_list_acquire(cache) : CACHE_NONE;
    }

    /**
     * @brief Clear the claimed list buffer; thread 0 claimed it in start, so every thread reads it only past the
     * barrier, and the clear finishes before the barrier that ends the seeding.
     */
    __device__ __forceinline__ void open() {
        if (shared.list_buffer != CACHE_NONE) cache_list_clear(cache, shared.list_buffer);
    }

    /** @brief Return the cache's seed row, the entry node's raw vector. */
    __device__ __forceinline__ const ELEMENT* seed(const GraphView&) const {
        return reinterpret_cast<const ELEMENT*>(cache.seed);
    }

    /** @brief The parents' lists gathered into shared memory by parents, max_degree apart. */
    __device__ __forceinline__ const INDEX_T* lists() const { return shared.lists; }

    /**
     * @brief Store the per-query counters and release the list buffer. Every thread calls it; after its one barrier
     * thread 0 sums the per-warp host reads, writes cache.counters[query_id] and releases the list buffer.
     */
    __device__ __forceinline__ void counters(int query_id) {
        if (lane_idx() == 0) shared.host_reads[warp_idx()] = host_reads;
        __syncthreads();
        if (tidx() == 0) {
            uint32_t total = 0;
            for (int warp = 0; warp < block_warps(); ++warp) total += shared.host_reads[warp];
            cache.counters[query_id] = {shared.looks, total, shared.list_reads, shared.list_hits};
            if (shared.list_buffer != CACHE_NONE) cache_list_release(cache, shared.list_buffer);
        }
    }
};

/**
 * @brief The static cache with direct reads of missed rows: a miss reads its host row when scored, and its list with it
 * when the block has a list buffer.
 */
template <typename ELEMENT, int DEGREE>
struct FetchPolicy<FETCH_DIRECT, ELEMENT, DEGREE> : CachedFetch<ELEMENT, CachedShared<DEGREE>> {
    static constexpr bool EXACT_PARENTS = true;
    static constexpr INDEX_T NODE_MASK = 0x7fffffffu;
    using Shared = CachedShared<DEGREE>;
    using Base = CachedFetch<ELEMENT, Shared>;
    using Base::cache;
    using Base::shared;
    using Base::host_reads;

    /** @brief Keep-count cutoff: the loosened K-th beam distance, or FLT_MAX while the beam is not full. */
    __device__ __forceinline__ DISTANCE_T cutoff(const SearchArgs& args, const SearchBuffers& buf) const {
        return get_current_kth_cutoff(args.K, args.beam, buf.beam, buf.beamdist);
    }

    /**
     * @brief Gather the parents' lists from the cache, the list buffer or host memory into shared.lists.
     * Every thread calls it; it ends with a barrier.
     */
    __device__ __forceinline__ void parents(const SearchArgs&, const SearchBuffers& buf, SearchState& state,
                                            const float*, int) {
        cache_parents(cache, buf.parents, state.parents, shared.lists, &shared.list_reads, shared.list_buffer,
                     &shared.list_hits);
        __syncthreads();
    }

    /**
     * @brief Exact distances of the compacted children into canddist, one warp per child, each row from its slot or
     * from mapped host memory. A miss with a list buffer loads the node's list with its row, in the same round trip,
     * and keeps the list when the node enters the beam, which is when it can later be expanded. Lane l loads list ids
     * l and l + 32 (those below cache.degree). Every thread calls it; it has no barrier.
     */
    template <QuantType QUANT, int CODEBITS>
    __device__ __forceinline__ void score(const SearchArgs& args, const GraphView&, const CodeView&,
                                          const SearchBuffers& buf, SearchState& state, const float* query, int rowdim,
                                          size_t) {
        if (tidx() == 0) shared.looks += state.count;
        const bool keeplists = DEGREE != LONG_DEGREE && shared.list_buffer != CACHE_NONE;
        const DISTANCE_T beam_tail = buf.beamdist[args.beam - 1];
        for (int i = warp_idx(); i < static_cast<int>(state.count); i += block_warps()) {
            const INDEX_T node = buf.cand[i];
            const uint32_t slot = cache_slot(cache, node);
            const bool keep = keeplists && slot == CACHE_NONE;
            uint32_t id0 = 0, id1 = 0;
            if (keep) {
                const uint32_t* list = reinterpret_cast<const uint32_t*>(cache_host_row(cache, node) + cache.list_offset);
                if (static_cast<uint32_t>(lane_idx()) < cache.degree) id0 = list[lane_idx()];
                if (static_cast<uint32_t>(lane_idx()) + 32u < cache.degree) id1 = list[lane_idx() + 32];
            }
            const ELEMENT* row = slot == CACHE_NONE
                ? reinterpret_cast<const ELEMENT*>(cache_host_row(cache, node))
                : reinterpret_cast<const ELEMENT*>(cache.rows + static_cast<size_t>(slot) * cache.row_bytes);
            const DISTANCE_T child_dist = warp_distance(rowdim, query, row, args.use_ip);
            if (keep && child_dist < beam_tail) {
                cache_list_keep(cache, shared.list_buffer, node, child_dist, beam_tail, id0, id1);
            }
            if (lane_idx() == 0) {
                host_reads += slot == CACHE_NONE;
                buf.canddist[i] = child_dist;
            }
        }
    }

    /**
     * @brief Merge the final candidates into the beam, then store the counters and release the list buffer.
     * Every thread calls it.
     */
    template <uint32_t MIN_SORT_WIDTH>
    __device__ __forceinline__ void finish(const ThetaData& layout, const SearchBuffers& buf, const SearchState& state,
                                           uint32_t head, int query_id) {
        dispatch_beam_management<MIN_SORT_WIDTH>(buf.beam, buf.beamdist, buf.radix,
            sort_width(layout.cand, state.count, head), layout.beam, false, state.count);
        __syncthreads();
        this->counters(query_id);
    }

    /** @brief Write the first K beam entries. */
    __device__ __forceinline__ void write(const SearchArgs& args, const SearchBuffers& buf, int query_id) const {
        write_beam(args, buf, query_id);
    }
};

/** @brief Delayed-fetch state on top of the cached one: the exact top K of the parents and hits scored so far. */
template <int DEGREE>
struct DelayedShared : CachedShared<DEGREE> {
    uint64_t heap[DELAYED_MAX_K];  // exact top K, a max-heap of packed (distance, node) keys
    int count;                     // entries in heap
};

/**
 * @brief The static cache with a missed vector deferred until expansion: a miss enters the beam on its lowered
 * estimate and is read, row and list together, only when picked as a parent; the results come from an exact top K.
 */
template <typename ELEMENT, int DEGREE>
struct FetchPolicy<FETCH_DELAYED, ELEMENT, DEGREE> : CachedFetch<ELEMENT, DelayedShared<DEGREE>> {
    static constexpr bool EXACT_PARENTS = false;
    static constexpr INDEX_T NODE_MASK = DELAYED_NODE_MASK;
    using Shared = DelayedShared<DEGREE>;
    using Base = CachedFetch<ELEMENT, Shared>;
    using Base::cache;
    using Base::shared;
    using Base::host_reads;

    /** @brief Empty the exact top K, zero the counters and claim a list buffer; thread 0 before the first barrier. */
    __device__ __forceinline__ void start() {
        shared.count = 0;
        Base::start();
    }

    /**
     * @brief Keep-count cutoff from the exact top K: the beam holds lowered estimates, so the cutoff is the exact K-th
     * distance plus DELAYED_MARGIN of its magnitude, or FLT_MAX until the top K holds K entries.
     */
    __device__ __forceinline__ DISTANCE_T cutoff(const SearchArgs& args, const SearchBuffers&) const {
        const DISTANCE_T kth = key_dist(shared.heap[0]);
        return shared.count == args.K ? kth + DELAYED_MARGIN * fabsf(kth) : FLT_MAX;
    }

    /**
     * @brief Read the parents' rows and lists, a provisional parent's row and list in one round trip; the exact parent
     * distances, in parentdist, then feed the expander progress and the exact top K. Every thread calls it; it ends
     * with a barrier.
     */
    __device__ __forceinline__ void parents(const SearchArgs& args, const SearchBuffers& buf, SearchState& state,
                                            const float* query, int rowdim) {
        delayed_parents<ELEMENT, DEGREE == LONG_DEGREE>(cache, query, rowdim, args.use_ip, buf.parents, buf.parentdist,
                                                        state.parents, shared.lists, host_reads, &shared.list_reads);
        __syncthreads();
        if (warp_idx() == 0) {
            if (lane_idx() == 0) record_selected_expander_dist(state.parents, buf.parentdist, &state.policy);
            for (uint32_t p = 0; p < state.parents; ++p) {
                delayed_keep(shared.heap, &shared.count, args.K, buf.parents[p], buf.parentdist[p]);
            }
        }
        __syncthreads();
    }

    /**
     * @brief Score the compacted children: a hit exactly, into the exact top K; a miss keeps the estimate its expansion
     * made, estimated here only when the keep budget skipped estimation, lowered by the margin and flagged provisional
     * in cand. The entry node is always scored exactly, from the seed row when it is not cached. Every thread calls
     * it; one barrier separates the scoring from warp 0's top-K updates, and none follows them.
     */
    template <QuantType QUANT, int CODEBITS>
    __device__ __forceinline__ void score(const SearchArgs& args, const GraphView& graph, const CodeView& code,
                                          const SearchBuffers& buf, SearchState& state, const float* query, int rowdim,
                                          size_t padded_dim) {
        if (tidx() == 0) shared.looks += state.count;
        for (uint32_t i = warp_idx(); i < state.count; i += block_warps()) {
            const INDEX_T node = buf.cand[i];
            const uint32_t slot = cache_slot(cache, node);
            if (slot == CACHE_NONE && node != graph.entry) {
                DISTANCE_T estimate = buf.canddist[i];
                if (estimate >= FLT_MAX) {
                    estimate = node_estimate<CODEBITS, 4, QUANT>(code.codes, code.facts, code.stride,
                                                                         code.fact_stride, node, state.qf,
                                                                         static_cast<int>(padded_dim));
                }
                const DISTANCE_T lowered = delayed_lower(estimate, args.use_ip);
                if (lane_idx() == 0) {
                    buf.cand[i] = node | DELAYED_PROVISIONAL;
                    buf.canddist[i] = lowered;
                }
            } else {
                const ELEMENT* row = reinterpret_cast<const ELEMENT*>(slot == CACHE_NONE ? cache.seed
                    : cache.rows + static_cast<size_t>(slot) * cache.row_bytes);
                const DISTANCE_T exact = warp_distance(rowdim, query, row, args.use_ip);
                if (lane_idx() == 0) buf.canddist[i] = exact;
            }
        }
        __syncthreads();
        if (warp_idx() == 0) {
            for (uint32_t i = 0; i < state.count; ++i) {
                const INDEX_T node = buf.cand[i];
                if ((node & DELAYED_PROVISIONAL) == 0) delayed_keep(shared.heap, &shared.count, args.K, node, buf.canddist[i]);
            }
        }
    }

    /**
     * @brief Store the counters and release the list buffer; the results come from the exact top K, so the beam needs
     * no final merge. Every thread calls it.
     */
    template <uint32_t MIN_SORT_WIDTH>
    __device__ __forceinline__ void finish(const ThetaData&, const SearchBuffers&, const SearchState&, uint32_t,
                                           int query_id) {
        this->counters(query_id);
    }

    /** @brief Write the exact top K; thread 0 alone writes. */
    __device__ __forceinline__ void write(const SearchArgs& args, const SearchBuffers&, int query_id) {
        if (tidx() == 0) delayed_write(shared.heap, shared.count, args.K, args.ids + query_id * args.K,
                                      args.dists + query_id * args.K);
    }
};
