#pragma once
// The fastGANN C++ API, the one include for users: load a quantized graph index on one or more GPUs, or on the CPU,
// and search it.
// Host-only, no CUDA headers.

#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <vector>

namespace fastgann {

/**
 * @brief Console verbosity of the library.
 *
 * A line prints when its level is at or below the process level. Errors and warnings go to stderr, info and debug to
 * stdout. The library starts at warn; set_log_level changes it.
 */
enum class LogLevel : int { error = 0, warn = 1, info = 2, debug = 3 };

/** @brief Raw vector elements. Float16 uses IEEE binary16, with no scaling. */
enum class DataType { Float32, Uint8, Float16, Auto };

/** @brief Infer a vector file's element type from its extension. Unknown extensions default to Float32. */
DataType vector_file_type(const std::string& path);

/**
 * @brief Codebook quantizer for L2 or inner product: RaBitQ, MSE-only TurboQuant, PQ or OPQ (PQ after a learned
 * rotation).
 */
enum class Quantizer { RaBitQ, TurboQuant, PQ, OPQ };

/** @brief Search metric of a codebook. Inner-product distances come back negated, so smaller is nearer. */
enum class Metric { L2, InnerProduct };

/**
 * @brief Where an index shard lives.
 *
 * InMemory keeps the raw vectors, graph and codes on the GPU. OutOfCore keeps only the codes there and reads the raw
 * vectors and adjacency lists from mapped host memory, through a static GPU cache of the nodes its in-path rank puts
 * first. InMemory is a request: a shard that does not fit in its GPU's free memory loads out-of-core.
 */
enum class Placement { InMemory, OutOfCore };

/**
 * @brief How an out-of-core search reads a vector that is not cached.
 *
 * Direct reads it from host memory when its node is scored. Delayed lets the node enter the beam on its quantized
 * estimate and reads the vector, with its adjacency list, only when the node is expanded; it needs k <= 128 and at
 * most 2^30 nodes per shard.
 */
enum class CacheMiss { Direct, Delayed };

/**
 * @brief A cache size meaning as much as fits in the GPU memory left after the codes, the cache metadata and the
 * search buffers, keeping 512 MiB free.
 */
inline constexpr double MAX_CACHE = std::numeric_limits<double>::infinity();

/**
 * @brief Base vectors of one shard: a .fvecs/.hvecs/.bvecs file streamed into the index, or n x dim vectors in host memory.
 *
 * Give exactly one of path and data. The rows must be in the id order of the shard's graph and codebook.
 */
struct Vectors {
    /** @brief A .fvecs (Float32), .hvecs (Float16) or .bvecs (Uint8) file: each row an int32 dimension, then dim values. */
    std::string path;
    /** @brief n x dim row-major vectors of the given type; read during a load or build only. */
    const void* data = nullptr;
    size_t n = 0, dim = 0;                // with data; read from the file with path
    /** @brief Input type, common to all shards. Auto infers from the file or assumes Float32 for a pointer. */
    DataType type = DataType::Auto;
};

/**
 * @brief One shard: its base vectors and graph, in the same id order, and optionally a saved codebook
 * (build_codebook) and cache rank (build_cache_rank); the load builds whichever is missing and needed.
 */
struct Shard {
    /** @brief Base vectors, row i being node i of the graph and the codebook. */
    Vectors vectors;
    /** @brief Fixed-degree graph file: uint32 n, degree, then n x degree neighbor ids. */
    std::string graph;
    /**
     * @brief Saved codebook of these vectors, optional. Its header decides the quantizer, bits, subspaces and metric;
     * without one the load builds a codebook under GpuLoadParams::codebook.
     */
    std::string codebook;
    /** @brief Saved cache rank of this graph, optional; an out-of-core load without one builds it. */
    std::string cache_rank;
};

/**
 * @brief Where codes are stored. PerNode: one code per vector, in a codebook file, searched on the GPU or the CPU.
 * PerEdge: one code per edge, in a file that also holds the vectors and the graph, searched on the CPU only.
 */
enum class CodeLayout { PerNode, PerEdge };

/** @brief How build_codebook, or a load without a saved codebook, quantizes the base vectors. */
struct CodebookParams {
    Quantizer quantizer = Quantizer::RaBitQ;
    // 0: model_bits; else per dimension RaBitQ 1, 2, 4, 6 or 8, TurboQuant 2, 4 or 6; PQ and OPQ, required: 4 or 8
    // per subspace
    int bits = 0;
    Metric metric = Metric::L2;
    // PQ and OPQ only, required: a multiple of 32 (4 bits) or 16 (8 bits), at most the dimension
    int subspaces = 0;
    // PerEdge: RaBitQ (1 bit per dimension) or PQ (4 bits per 4 dimensions), L2, subspaces 0, bits 0 or that width
    CodeLayout layout = CodeLayout::PerNode;
    int threads = 0;                      // CPU threads of the build, 0 for all
};

/**
 * @brief The bits a codebook gets with CodebookParams::bits = 0. RaBitQ follows the dimension, as the qbit model of
 * the fastGANN paper: 4 below 207 dimensions, 2 below 827, else 1. TurboQuant takes 4. PQ and OPQ have none and throw
 * std::invalid_argument: their codebooks need bits and subspaces given.
 */
int model_bits(Quantizer quantizer, size_t dim);

/** @brief How a cache rank orders the nodes an out-of-core cache fills in, best first; lower node ids break ties. */
enum class CacheRankMethod {
    /**
     * Nodes reachable from the entry point first; among them, those within `hops` of it, then those with in-degree at
     * least `in_degree`, then by the count of walks of `path_steps` edges into the node over the first degree/2
     * neighbors of every node.
     */
    HopDegreePath,
    /** By in-degree, highest first. */
    InDegree,
};

/**
 * @brief The builder of build_graph: SymphonyQG's, as for the fastGANN paper's graphs, DiskANN's Vamana, or cuVS's CAGRA
 * on the GPU.
 */
enum class GraphBuilder { SymphonyQG, DiskANN, CAGRA };

/** @brief How build_graph builds a graph; a field that names builders applies to those only. */
struct GraphParams {
    int degree = 32;                      // neighbor ids per node: SymphonyQG a multiple of 32, the others 2 or more
    int ef = 400;                         // SymphonyQG, DiskANN: candidates kept per node while searching; DiskANN's L
    int iterations = 3;                   // SymphonyQG: refinement passes over all nodes, at least 2
    int threads = 0;                      // CPU threads, 0 for all
    float alpha = 1.2f;                   // DiskANN: pruning slack, at least 1; a larger one keeps longer edges
    int intermediate_degree = 128;        // CAGRA: neighbors per node before pruning; at least degree, below n
    GraphBuilder builder = GraphBuilder::SymphonyQG;
};

/** @brief The graph files of other systems that convert_graph reads. */
enum class GraphFormat {
    /** DiskANN's in-memory graph: what build_memory_index writes, not the SSD index of build_disk_index. */
    DiskANN,
    /** A CAGRA index saved by cuVS, or a NumPy .npy file of its n x degree uint32 graph. */
    CAGRA,
};

/** @brief The cache rank's method and, for HopDegreePath, its rule. */
struct CacheRankParams {
    CacheRankMethod method = CacheRankMethod::HopDegreePath;
    int hops = 4;                         // HopDegreePath: hops from the entry point that rank first, 1 to 8
    int in_degree = 0;                    // HopDegreePath: in-degree that ranks next; 0: twice the graph degree
    int path_steps = 2;                   // HopDegreePath: walk length of the in-path count, 1 to 8
};

/**
 * @brief The GPU cache of an out-of-core index.
 *
 * The cache holds the raw vectors and adjacency lists of the nodes its rank puts first, and is filled at the first
 * search. A size above the whole index caches every node; a size above the free GPU memory is clamped to it with a
 * warning.
 */
struct CacheConfig {
    double cache_gib = MAX_CACHE;         // GiB for cached vectors and lists, > 0; MAX_CACHE fills the GPU
    /** @brief How a search reads a vector that is not cached. */
    CacheMiss miss = CacheMiss::Direct;
    CacheRankParams rank;                 // rule of the cache rank; a saved rank must follow the same rule
};

/** @brief How GpuIndex::load places the shards on the GPUs. */
struct GpuLoadParams {
    std::vector<int> devices;             // empty: every visible GPU; shard i runs on devices[i % devices.size()]
    CodebookParams codebook;              // used only for a shard without a saved codebook
    /** @brief Requested placement of every shard; a shard that does not fit in memory loads out-of-core anyway. */
    Placement placement = Placement::InMemory;
    CacheConfig cache;                    // used only by a shard that loads out-of-core
    bool theta_trace = false;             // print the theta planner's choices at each search
    bool cache_trace = false;             // print the cache size and, at each search, its counters
    /** @brief Raw storage on every shard. Auto preserves the input. Queries and scores always use float.
     * Float16 may round values. Conversion to Uint8 requires integers in [0,255]. */
    DataType dtype = DataType::Auto;
};

/** @brief Parameters of one GpuIndex::search. */
struct GpuSearchParams {
    /** @brief Results per query, 1 <= k <= beam. */
    int k = 10;
    /** @brief Beam size of the graph search; a wider beam raises recall and search time. */
    int beam = 64;
    int warmup = 0;                       // timing only: untimed launches before the timed ones
    int repeat = 1;                       // timing only: timed launches; the search time is their median
};

/** @brief Which neighbors CpuIndex::search gives an exact distance, chosen by their code estimates. */
enum class Pruning {
    /** None: the beam is ranked by estimates, and only expanded nodes get an exact distance. */
    Estimate,
    /** Those whose estimate is below threshold times the beam's worst distance; all of them until the beam is full. */
    Tail,
    /** The best part of each node's neighbors by estimate, dropping the part threshold. */
    Ratio,
    /** All of them; the codes are not used. */
    Exact
};

/** @brief Parameters of one CpuIndex::search. */
struct CpuSearchParams {
    /** @brief Results per query, 1 <= k <= beam. */
    int k = 10;
    /** @brief Beam size of the graph search; a wider beam raises recall and search time. */
    int beam = 64;
    Pruning pruning = Pruning::Estimate;
    float threshold = 1.0f;               // Tail: the multiplier, above 0; Ratio: the part dropped, 0 to below 1
    int threads = 0;                      // CPU threads, 0 for all
    int warmup = 0;                       // timing only: untimed runs before the timed ones
    int repeat = 1;                       // timing only: timed runs; the search time is their median
};

/** @brief What one search of a GpuIndex or a CpuIndex measured; a field the other one does not measure stays empty. */
struct SearchStats {
    int beam = 0;                         // the beam the search ran with
    double seconds = 0;                   // the search; GPU: the slowest shard's, transfers excluded
    double merge_seconds = 0;             // GPU: the shard merge, 0 with one shard
    std::vector<double> query_copy;       // GPU: per shard
    std::vector<double> shard_seconds;    // GPU: per shard
    std::vector<double> result_copy;      // GPU: per shard
    std::vector<uint32_t> iters;          // per query; GPU: the most iterations over its shards; CPU: nodes expanded
    std::vector<uint32_t> exact;          // CPU, per query: exact distances
    std::vector<uint32_t> exact_fill;     // CPU, per query: exact distances that fill a result short of k
    std::vector<uint32_t> estimates;      // CPU, per query: code estimates
};

/** @brief Where load and load_from_files put an index. */
enum class Device { GPU, CPU };

/** @brief How load and load_from_files place an index: the device and, on the GPU, the shard's placement. */
struct IndexParams {
    Device device = Device::GPU;
    std::vector<int> devices;             // GPU: empty for every visible GPU; load uses the first
    /** @brief GPU: requested placement; an index that does not fit in GPU memory loads out-of-core anyway. */
    Placement placement = Placement::InMemory;
    DataType dtype = DataType::Auto;      // GPU: raw storage, as GpuLoadParams::dtype
    CacheConfig cache;                    // GPU, out-of-core only
};

/** @brief One search of an Index. The GPU search ignores the fields marked CPU. */
struct SearchParams {
    /** @brief Results per query, 1 <= k <= beam. */
    int k = 10;
    /** @brief Beam size of the graph search; a wider beam raises recall and search time. */
    int beam = 64;
    int threads = 0;                      // CPU: threads, 0 for all
    Pruning pruning = Pruning::Estimate;  // CPU: which neighbors get an exact distance
    float threshold = 1.0f;               // CPU: Tail: the multiplier, above 0; Ratio: the part dropped, 0 to below 1
    int warmup = 0;                       // timing only: untimed runs before the timed ones
    int repeat = 1;                       // timing only: timed runs; the search time is their median
};

/**
 * @brief Every setting of build_index, load and search, in one object.
 *
 * Params{} holds the library defaults. load_params reads a config file over them, and fields set in code override
 * both.
 */
struct Params {
    IndexParams index;
    GraphParams graph;
    CodebookParams codebook;
    SearchParams search;
};

/**
 * @brief Read a config file (a TOML subset) over the defaults: the tables [index], [index.cache],
 * [index.cache.rank], [graph], [codebook] and [search], with the field names of Params. configs/ holds the presets.
 *
 * @throws std::invalid_argument on an unknown table or key or a wrong value, naming its line, or on settings that do
 * not work together; std::runtime_error when the file is missing or cannot be read
 */
Params load_params(const std::string& path);

/**
 * @brief A quantized graph index split into shards, each on a GPU, searched as one index.
 *
 * Create it with load. Node i of shard s has the global id i plus the total size of shards 0 .. s - 1. With two or
 * more shards and shard i on GPU i for every i, the per-shard results merge on the GPUs; otherwise they merge on the
 * host. A GpuIndex is movable, not copyable, and frees its GPU memory when destroyed.
 */
class GpuIndex {
public:
    /**
     * @brief Load the shards, each on its GPU, deciding in-memory or out-of-core per shard.
     *
     * Every shard needs the same data type, dimension, graph degree and metric, and all shards together
     * at most 2^32 - 1 nodes. A shard without a saved codebook gets one built under params.codebook, one shard at a
     * time, before the shards load in parallel; each one goes out-of-core when params.placement asks for it
     * or its raw vectors and codes exceed its GPU's free memory, and then builds the rank unless it has a saved
     * cache_rank. The index is on the GPUs when load returns; an out-of-core shard reads a saved rank and fills its
     * cache at the first search.
     *
     * @param shards the shards, in global id order
     * @throws std::invalid_argument on inconsistent shards or parameters, std::runtime_error on a file, CUDA or
     * memory error
     */
    static GpuIndex load(const std::vector<Shard>& shards, const GpuLoadParams& params = {});
    /**
     * @brief Load a single shard, as load({{vectors, graph, codebook}}, params): an empty codebook is built, and
     * out-of-core, the cache rank is built at load.
     */
    static GpuIndex load(const Vectors& vectors, const std::string& graph, const std::string& codebook,
                      const GpuLoadParams& params = {});

    /**
     * @brief Search nq queries for the k nearest of every shard, merged into global ids.
     *
     * Each query's results come nearest first; slots past the last result found hold UINT32_MAX and FLT_MAX.
     * Inner-product distances come back negated, so smaller is nearer under both metrics. One search at a time per
     * GpuIndex.
     *
     * @param queries nq x dim floats on the host, for all storage types
     * @param nq number of queries, below 2^31
     * @param ids nq x k host buffer of result ids
     * @param dists nq x k host buffer of result distances
     * @param stats receives the timings and iteration counts, unless null
     * @throws std::invalid_argument when k < 1, beam < k or nq is too large, std::runtime_error when a shard's search
     * fails
     */
    void search(const float* queries, size_t nq, const GpuSearchParams& params, uint32_t* ids, float* dists,
                SearchStats* stats = nullptr);

    size_t size() const;                  // nodes over all shards
    size_t dim() const;
    int degree() const;                   // the same for every shard
    bool inner_product() const;           // inner-product rather than L2 search
    size_t shards() const;
    /** @brief What a shard actually loaded as: OutOfCore when InMemory did not fit; throws std::out_of_range past
     * the last shard. */
    Placement placement(size_t shard = 0) const;

    GpuIndex(GpuIndex&&) noexcept;
    GpuIndex& operator=(GpuIndex&&) noexcept;
    ~GpuIndex();

private:
    struct Impl;
    explicit GpuIndex(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};

/**
 * @brief A graph index searched on the CPU, with one code per node or one per edge, for L2 distance.
 *
 * Create it with load. The search is fastest with AVX-512 and VNNI; built on other CPUs, it uses slower AVX2 code. A
 * CpuIndex is movable, not copyable.
 */
class CpuIndex {
public:
    /**
     * @brief Load the codes of a codebook file, per node or per edge, which its contents tell apart.
     *
     * Per-node codes: the base vectors and the graph are read into memory, a graph slot of 0xFFFFFFFF is skipped, and
     * the search starts from the base vector nearest the mean of all vectors, as on the GPU. A per-edge index, from
     * build_codebook with CodeLayout::PerEdge or saved by SymphonyQG with 1-bit codes, holds its own vectors and graph
     * and is read whole; the base vectors give its dimension and the graph its degree, a multiple of 32, which must
     * match the file. Its search starts from the node it stores.
     *
     * @param vectors the base vectors, in the graph's id order; at most 2^31 of them
     * @param graph fixed-degree graph file, as in Shard::graph
     * @param codebook a per-node codebook from build_codebook (RaBitQ, L2, 1, 2 or 4 bits; each vector's code must fill
     * whole 64-byte lines: 4 bits need more than 64 dimensions, 2 bits more than 128, 1 bit more than 256; at most
     * 4096), or a per-edge index
     * @throws std::invalid_argument when the files do not match or are not supported, std::runtime_error on a file error
     */
    static CpuIndex load(const Vectors& vectors, const std::string& graph, const std::string& codebook);

    /**
     * @brief Search nq queries for the k nearest base vectors by L2 distance.
     *
     * Each query's results come nearest first, with squared distances. One search at a time per CpuIndex.
     *
     * @param queries nq x dim floats
     * @param nq number of queries, below 2^31
     * @param ids nq x k result ids
     * @param dists nq x k squared distances
     * @param stats receives the time and, per query, the work counters, unless null. Per-node codes under
     * Pruning::Estimate keep no counters.
     * @throws std::invalid_argument when k < 1, beam < k, k > size(), nq is too large, or a parameter is out of range
     */
    void search(const float* queries, size_t nq, const CpuSearchParams& params, uint32_t* ids, float* dists,
                SearchStats* stats = nullptr);

    size_t size() const;
    size_t dim() const;
    int degree() const;
    int bits() const;                     // bits per code: 1, 2 or 4 per node; 1 for per-edge RaBitQ, 4 for PQ
    uint32_t entry() const;               // the start node of every search
    /** @brief Start every search from this node; throws std::out_of_range past the last node. */
    void set_entry(uint32_t node);

    CpuIndex(CpuIndex&&) noexcept;
    CpuIndex& operator=(CpuIndex&&) noexcept;
    ~CpuIndex();

private:
    struct Impl;
    explicit CpuIndex(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};

/**
 * @brief A GpuIndex or a CpuIndex, from load or load_from_files, searched with SearchParams.
 *
 * An Index is movable, not copyable.
 */
class Index {
public:
    explicit Index(GpuIndex index);
    explicit Index(CpuIndex index);

    /** @brief Search as GpuIndex::search or CpuIndex::search, with the fields of params that the device uses. */
    void search(const float* queries, size_t nq, const SearchParams& params, uint32_t* ids, float* dists,
                SearchStats* stats = nullptr);

    Device device() const;
    size_t size() const;
    size_t dim() const;
    int degree() const;
    GpuIndex* gpu();                      // the GPU index, or null on the CPU
    CpuIndex* cpu();                      // the CPU index, or null on the GPU

private:
    std::unique_ptr<GpuIndex> gpu_;
    std::unique_ptr<CpuIndex> cpu_;
};

/**
 * @brief Build the codes of the base vectors and save them, per node or per edge (CodebookParams::layout).
 *
 * A per-node codebook holds one code per vector; the base streams through in batches, so it need not fit in memory.
 * A per-edge index codes each edge u -> v as v's vector relative to u's and holds the base vectors, the graph and
 * these codes in one file; its codes use a random rotation, so two builds give slightly different results, and a
 * row's unused slots (0xFFFFFFFF) repeat its last neighbor. The file is written under a temporary name and renamed,
 * so a failed build leaves no partial file.
 *
 * @param vectors the base vectors, in the id order of the graph they will load with; per edge 33 to 2048 dimensions,
 * at most 1024 for PQ
 * @param path output file
 * @param graph PerEdge only: fixed-degree graph file, as in Shard::graph, its degree a multiple of 32
 * @throws std::invalid_argument on unsupported bits, subspaces or layout, invalid vectors, or a
 * per-edge graph that does not match, std::runtime_error on a file error
 */
void build_codebook(const Vectors& vectors, const std::string& path, const CodebookParams& params = {},
                    const std::string& graph = "");

/**
 * @brief Build the cache rank of a graph and save it, so out-of-core loads read it rather than build it.
 *
 * The file records the method, the rule and the graph's shape and file size, and for HopDegreePath the entry point,
 * which comes from the base vectors as at search. The rank is read and checked at the first search of an out-of-core
 * load, which throws when any of them differ from the graph, the entry point or GpuLoadParams::cache.rank. The file is
 * written under a temporary name and renamed, so a failed build leaves no partial rank.
 *
 * @param vectors the base vectors the graph was built on, in its id order; read for HopDegreePath only
 * @param graph fixed-degree graph file, as in Shard::graph
 * @param path output .hubrank file
 * @throws std::invalid_argument when params are out of range or the vectors do not match the graph,
 * std::runtime_error on a file error
 */
void build_cache_rank(const Vectors& vectors, const std::string& graph, const std::string& path,
                      const CacheRankParams& params = {});

/**
 * @brief Build a fixed-degree graph of the base vectors for L2 search with params.builder, and save it as a graph file
 * (Shard::graph).
 *
 * SymphonyQG's and DiskANN's builders (third_party/) run on the CPU, cuVS's CAGRA on the current GPU, all with the base
 * vectors in host memory. Two builds give different graphs of the same quality. DiskANN's graph goes through
 * convert_graph, from a temporary file next to <path>, and DiskANN builds in one process run one at a time. The file is
 * written under a temporary name and renamed, so a failed build leaves no partial graph.
 *
 * @param vectors the base vectors, more nodes than params.degree; SymphonyQG takes 33 to 2048 dimensions
 * @param path output graph file
 * @throws std::invalid_argument when params or the vectors are out of range, std::runtime_error on a file error, when
 * the builder fails or when fastGANN was compiled without it
 */
void build_graph(const Vectors& vectors, const std::string& path, const GraphParams& params = {});

/**
 * @brief Convert a graph built by another system to a graph file (Shard::graph).
 *
 * Row i of the graph must be base vector i. Neighbors keep their order; a node with fewer than `degree` neighbors is
 * filled up with 0xFFFFFFFF, which a search skips. The file is written under a temporary name and renamed, so a failed
 * conversion leaves no partial graph.
 *
 * @param input the other system's graph file
 * @param path output graph file
 * @param format the format of input
 * @param degree neighbor ids per node of the output, at least 2; 0 takes the largest degree in input
 * @throws std::invalid_argument when a node has more than `degree` neighbors or degree is out of range,
 * std::runtime_error when input is not a graph of that format or on a file error
 */
void convert_graph(const std::string& input, const std::string& path, GraphFormat format, int degree = 0);

/**
 * @brief Build the files of an index in a folder, as params asks, and record them in its manifest, index.toml.
 *
 * The folder gets a graph (build_graph with params.graph), codes (build_codebook with params.codebook) and, when
 * params.index asks for out-of-core GPU placement, a cache rank (build_cache_rank with params.index.cache.rank). A
 * file whose manifest entry matches the base vectors (their path, size and modification time) and the settings it
 * needs is reused; a changed graph also rebuilds the per-edge codes and the cache rank.
 *
 * @param vectors the base vectors as a file, which load reads again; its absolute path goes in the manifest
 * @param dir the index folder, created if missing
 * @throws std::invalid_argument when the vectors are not a file or params do not work together, and as the build
 * functions do
 */
void build_index(const Vectors& vectors, const std::string& dir, const Params& params = {});

/**
 * @brief Load the index that build_index made in a folder, on params.index.device. Loading never builds a file.
 *
 * The GPU takes per-node codes only. A saved cache rank is used with the rule it was built with.
 *
 * @throws std::invalid_argument when the folder has no manifest, its base file is missing or changed since build_index,
 * or its index does not suit params, and as GpuIndex::load and CpuIndex::load do
 */
Index load(const std::string& dir, const Params& params = {});

/**
 * @brief Load an index from its files, on params.index.device: GpuIndex::load or CpuIndex::load.
 *
 * On the GPU, an empty codebook is built at load under params.codebook, and an out-of-core index builds its cache
 * rank. The CPU needs a saved codebook.
 */
Index load_from_files(const Vectors& vectors, const std::string& graph, const std::string& codebook,
                      const Params& params = {});

/** @brief Rows read from a file: n rows of dim values, row-major in data. */
template <typename T>
struct Rows {
    std::vector<T> data;                  // n x dim values
    size_t n = 0, dim = 0;
};

/**
 * @brief Read a .fvecs, .hvecs or .bvecs file (by its extension) as floats, e.g. the queries of GpuIndex::search.
 *
 * @param path a .fvecs file (rows of an int32 dimension, then dim floats) or its .hvecs or .bvecs equivalent
 * @throws std::runtime_error when the file cannot be read or its rows are not all of one dimension
 */
Rows<float> read_vectors(const std::string& path);

/**
 * @brief Read an .ivecs ground-truth file: per query the ids of its true nearest neighbors, nearest first.
 *
 * @throws std::runtime_error when the file cannot be read or its rows are not all of one length
 */
Rows<uint32_t> read_groundtruth(const std::string& path);

/**
 * @brief Recall@k in percent: of each query's k result ids, the share that are among its first k true neighbors.
 *
 * A result id repeated within a query counts once.
 *
 * @param ids nq x k result ids, as GpuIndex::search returns them
 * @param groundtruth at least nq rows of at least k ids
 * @throws std::invalid_argument when k < 1 or groundtruth has fewer than nq rows or fewer than k ids per row
 */
double recall(const uint32_t* ids, size_t nq, int k, const Rows<uint32_t>& groundtruth);

/** @brief What report printed about one search. */
struct Report {
    size_t queries = 0;
    int k = 0;
    int beam = 0;                         // SearchStats::beam
    double recall = -1;                   // recall@k in percent; -1 without ground truth
    double seconds = 0;                   // SearchStats::seconds
    double qps = 0;                       // queries / seconds
    double end_to_end_seconds = 0;        // GPU: with query and result copies and the merge; CPU: seconds
    double end_to_end_qps = 0;
};

/**
 * @brief Print the queries, top-k, beam, recall when ground truth is given, search time and throughput of one search,
 * and return them.
 *
 * @param ids nq x k result ids of the search
 * @param stats the SearchStats of the search
 * @param groundtruth optional; recall is skipped when null
 */
Report report(const uint32_t* ids, size_t nq, int k, const SearchStats& stats,
              const Rows<uint32_t>* groundtruth = nullptr);

/** @brief Set the library's console verbosity for the whole process: lines at or below `level` print. */
void set_log_level(LogLevel level);

}  // namespace fastgann
