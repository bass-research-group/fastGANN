#pragma once

#include <cuda_runtime.h>

#include "common/utils.cuh"
#include "beam/dispatch.cuh"
#include "quant/rotate_query.cuh"
#include "planner/search_config.cuh"

/*-------------------------------------------- kernel arguments --------------------------------------------*/
/** @brief The index rows on the GPU, each the raw vector followed by the neighbor ids; no rows for a cached search. */
struct GraphView {
    const float* rows = nullptr;  // index rows, nullptr when the cache serves them
    size_t row_offset = 0;        // row stride in floats
    size_t neighbor_offset = 0;   // offset of the neighbor ids within a row, in floats
    size_t num_points = 0;           // indexed points; neighbor ids at or above it are skipped
    int degree = 0;
    INDEX_T entry = 0;            // start node
};

/** @brief The quantized codes and what the query rotation and the estimates read. */
struct CodeView {
    const uint8_t* codes = nullptr;  // code buffer, one stride slot per node
    const float* facts = nullptr;    // node 0's {f_add, f_rescale}
    uint32_t stride = 0;             // code slot bytes
    uint32_t fact_stride = 0;         // bytes between consecutive nodes' factor pairs
    const float* signs = nullptr;    // the FWHT signs of RaBitQ codes, TurboQuant's Haar rows, PQ's codewords
    const float* levels = nullptr;   // TurboQuant levels, PQ's codeword spans, nullptr for RaBitQ
    const float* center = nullptr;   // global centroid: rotated for RaBitQ and OPQ codes, raw for the others
    int subspaces = 0;               // PQ subspaces
};

/** @brief One launch: the queries, the outputs and the search settings. */
struct SearchArgs {
    const float* queries = nullptr;  // nq rows of dim floats zero-padded to a multiple of 4
    const float* opq_queries = nullptr;  // OPQ: the queries rotated by R, laid out like queries; nullptr otherwise
    INDEX_T* ids = nullptr;          // result ids, nq x K, padded with MAX_INDEX
    float* dists = nullptr;          // result distances, nq x K, padded with FLT_MAX
    uint32_t* iters = nullptr;       // iteration count per query
    int K = 0;                       // results per query
    int nq = 0;                      // queries; blocks past nq exit
    int dim = 0;                     // raw dimension
    int beam = 0;
    int bitlen = 0;                  // visited hash table bit length
    int max_iter = 0;                // iteration cap, min((beam * 11 + 9) / 10, MAX_ITERATIONS)
    int theta = 0;                   // parents per phase-2 iteration, at most THETA_MAX
    float phase2_rho = 0.0f;         // rho of phase 2, from compute_max_rho_bound
    bool use_ip = false;             // whether distances are inner product rather than L2
    ThetaData layout{};              // shared-memory offsets and sort bounds for this theta
};

/** @brief Index row of a node: the raw vector, then the neighbor ids at neighbor_offset. */
static __device__ __forceinline__ const float* graph_row(const GraphView& graph, INDEX_T node) {
    return graph.rows + static_cast<size_t>(node) * graph.row_offset;
}

/*-------------------------------------------- policy state --------------------------------------------*/
/** @brief Adaptive policy state of one query, in QuantizedPrunedBeamSearch's shared memory; warp 0 lane 0 writes it. */
struct GPUAdaptiveSearchState {
    int adaptive_spec_degree;               // theta, parents expanded per iteration
    float adaptive_rho;                     // rho, fraction of each parent's neighbors pruned
    int policy_iters;                       // policy updates so far
    INDEX_T top1_node;                      // beam head at the last iteration, expanded bit cleared
    int top1_stall_iters;                   // consecutive iterations with an unchanged top1_node
    bool warmup_done;                       // whether the policy has switched to phase 2
    DISTANCE_T entry_distance;              // exact entry-point distance, the progress denominator
    DISTANCE_T last_expander_distance;      // distance of the previously selected expander
    DISTANCE_T current_expander_distance;   // distance of the latest selected expander
};

/*-------------------------------------------- search state and shared memory ---------------------------------------*/
/** @brief Per-query scalars in static shared memory, read by all, written by one thread or warp between barriers. */
struct SearchState {
    QueryFactors qf;                         // prepared query
    GPUAdaptiveSearchState policy;           // theta and rho of the adaptive policy
    int iter;                                // iterations done, advanced by thread 0
    uint32_t parents;                        // parents picked this iteration, 0 when the search converged
    uint32_t count;                          // children compacted to the front of the candidate buffer
    DISTANCE_T cutoff;                       // distance of the K-th result, FLT_MAX until there are K
    uint32_t near_count;                      // phase-1 estimates within cutoff
    uint32_t warpcounts[2 * BLOCK_WARPS + 1];  // per-warp counts and bases of the expansion
};

/** @brief The search buffers in dynamic shared memory, laid out by init_shared_memory. */
struct SearchBuffers {
    INDEX_T* beam;          // beam ids, padded beam slots, followed by the candidate ids
    DISTANCE_T* beamdist;   // beam distances, followed by the candidate distances
    INDEX_T* cand;          // candidate ids, layout.cand slots
    DISTANCE_T* canddist;
    INDEX_T* hash;          // visited hash table
    INDEX_T* parents;       // parents picked this iteration
    DISTANCE_T* parentdist; // their distances
    float* rotated;         // rotated query, live through query preparation only
    int32_t* nodequery;     // RaBitQ packed int8 query
    uint8_t* lut;           // MSE-only TurboQuant int8 query and 64 level bytes, or the PQ table
    void* radix;            // radix sort scratch, only above 256 candidates
};

/**
 * @brief Lay out dynamic shared memory: beam + candidate ids, their distances, the visited hash, the parent ids and
 * distances, the int8 query area, then a transient region for query transforms or radix scratch. RaBitQ rotates at
 * offset zero, before the search buffers are initialized.
 * @tparam SMALL_SORT whether the candidate buffer never exceeds 128 slots
 */
template <QuantType QUANT, int CODEBITS, bool SMALL_SORT>
static __device__ __forceinline__ SearchBuffers init_shared_memory(char* shared_memory, const ThetaData& layout, int padded_dim) {
    SearchBuffers buf{};
    buf.beam = reinterpret_cast<INDEX_T*>(shared_memory);
    buf.cand = buf.beam + layout.beam;
    buf.beamdist = reinterpret_cast<DISTANCE_T*>(shared_memory + layout.dist);
    buf.canddist = buf.beamdist + layout.beam;
    buf.hash = reinterpret_cast<INDEX_T*>(shared_memory + layout.hash);
    buf.parents = reinterpret_cast<INDEX_T*>(shared_memory + layout.node);
    buf.parentdist = reinterpret_cast<DISTANCE_T*>(shared_memory + layout.pdst);
    char* tail_base = shared_memory + layout.tail;
    if constexpr (QUANT == QUANT_RBQ) {
        buf.rotated = reinterpret_cast<float*>(shared_memory);
        buf.nodequery = reinterpret_cast<int32_t*>(allocate_shared_tail_array<uint4>(
            tail_base, (node_query_words(CODEBITS, padded_dim) + 3) >> 2));
    } else if constexpr (QUANT == QUANT_PQ) {
        buf.lut = reinterpret_cast<uint8_t*>(
            allocate_shared_tail_array<uint4>(tail_base, pq_table_bytes(CODEBITS, padded_dim) >> 4));
    } else {
        // MSE-only TurboQuant codes read the int8 rotated query of prepare_query_tbm, then 64 level bytes
        const int words = node_mse_words<CODEBITS>(padded_dim) + 16;
        buf.lut = reinterpret_cast<uint8_t*>(allocate_shared_tail_array<uint4>(tail_base, words >> 2));
    }
    char* transient = reinterpret_cast<char*>(allocate_shared_tail_array<uint4>(tail_base, 0));
    if constexpr (QUANT != QUANT_RBQ) buf.rotated = reinterpret_cast<float*>(transient);
    if constexpr (!SMALL_SORT) {
        if (layout.cand > 256) {
            using CandidateRadixSort = cub::BlockRadixSort<DISTANCE_T, BLOCK_WIDTH, 8, INDEX_T>;
            buf.radix = allocate_shared_tail_array<typename CandidateRadixSort::TempStorage>(transient, 1);
        }
    }
    return buf;
}

/** @brief The parents' lists of a LONG_DEGREE cached search, theta * degree ids (long_lists_offset). */
static __device__ __forceinline__ INDEX_T* long_lists(const SearchBuffers& buf, int theta) {
    char* const base = reinterpret_cast<char*>(buf.beam);
    return reinterpret_cast<INDEX_T*>(base + long_lists_offset(
        static_cast<uint32_t>(reinterpret_cast<char*>(buf.parentdist + theta) - base)));
}

/** @brief Mark slots [begin, end) empty (MAX_INDEX, FLT_MAX), block-strided; every thread calls it, no barrier. */
static __device__ __forceinline__ void fill_empty(INDEX_T* ids, DISTANCE_T* dists, uint32_t begin, uint32_t end) {
    for (uint32_t i = begin + tidx(); i < end; i += blockDim.x) {
        ids[i] = MAX_INDEX;
        dists[i] = FLT_MAX;
    }
}

/**
 * @brief Candidate slots the merge sorts: WARP_SIZE or 2 * WARP_SIZE when the live count fits, else the whole buffer;
 * never more than the buffer.
 *
 * The expansion paths compact live candidates to the front; the rest stay MAX_INDEX / FLT_MAX. The bounded sort can
 * specialize on the resulting power-of-two widths to reduce register pressure.
 * @param buffer candidate buffer entries, a power of two
 * @param head smaller of the buffer and WARP_SIZE, computed on the host
 */
static __device__ __forceinline__ uint32_t sort_width(uint32_t buffer, uint32_t live, uint32_t head) {
    if (live <= WARP_SIZE) return head;
    if (live <= 2 * WARP_SIZE && buffer > 2 * WARP_SIZE) return 2 * WARP_SIZE;
    return buffer;
}
