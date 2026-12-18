#pragma once
// QuantizationGraph: one shard's graph, codebook and base vectors, loaded on the host and uploaded to its GPU. The
// search and the cache rank it builds are in index/qg.cu.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <cuda_runtime.h>

#include "common/cuda_check.hpp"
#include "common/host_memory.hpp"
#include "common/log.hpp"
#include "common/types.hpp"
#include "files/codebook_file.hpp"
#include "files/vector_file.hpp"
#include "out_of_core/cache_rank.hpp"
#include "quant/layout.hpp"

class CacheHost;

/** @brief Tag that passes the element type (float or uint8_t) of the raw rows an index loads. */
template <typename T>
struct RowType {};

/**
 * @brief Host quantized graph for the estimate-pruned beam search: one code per node against a global centroid.
 *
 * A node row of row_offset_ floats holds the raw vector (dim floats padded to 4, or dim bytes padded to a 16-byte
 * multiple) and the neighbor ids at get_neighbor_offset; the codes and factors live in their own buffers.
 */
class QuantizationGraph {
public:
    /**
     * @brief Load a codebook (from the codebook builder) and a plain fixed-degree graph; throws on any mismatch.
     *
     * File formats: the codebook in files/codebook_file.hpp; the graph in files/graph_file.hpp.
     *
     * @tparam T raw-vector element, float or uint8_t
     * @param base n x dim raw vectors in the codebook's id order
     * @param metric must match the codebook
     */
    template <typename T>
    QuantizationGraph(size_t n, size_t dim, int degree, const std::string& graph_path,
                      const CodebookSource& codebook, const T* base, MetricType metric)
        : QuantizationGraph(n, dim, degree, graph_path, codebook, metric, RowType<T>{},
                            [base, dim](size_t i, void* row) { std::memcpy(row, base + i * dim, dim * sizeof(T)); }) {}

    /** @brief Load as above, streaming the raw vectors, in the codebook's id order, from their file into the rows. */
    template <typename T>
    QuantizationGraph(size_t n, size_t dim, int degree, const std::string& graph_path,
                      const CodebookSource& codebook, const VectorFile<T>& base, MetricType metric)
        : QuantizationGraph(n, dim, degree, graph_path, codebook, metric, RowType<T>{},
                            VectorRows<T>(base.path, n, dim)) {}

private:
    /**
     * @brief The load both public constructors share.
     * @tparam Source callable source(i, row) that writes node i's raw vector, called for i = 0..n-1 in order
     */
    template <typename T, typename Source>
    QuantizationGraph(size_t n, size_t dim, int degree, const std::string& graph_path, const CodebookSource& codebook,
                      MetricType metric, RowType<T>, Source&& source)
        : num_nodes_(n), dim_(dim), degree_(degree), entry_point_(UINT32_MAX), metric_(metric),
          byte_(std::is_same_v<T, uint8_t>) {
        static_assert(std::is_same_v<T, float> || std::is_same_v<T, uint8_t>, "Node rows hold float or uint8 vectors");
        if (degree <= 0) throw std::runtime_error("The graph degree must be positive, not " + std::to_string(degree));

        // [1] codebook header, rotation and centroid
        const std::string& node_path = codebook.path;
        std::ifstream file;
        std::unique_ptr<ImageBuffer> image;
        std::istream fc(nullptr);
        uint64_t cbytes = 0;
        if (codebook.image) {
            image = std::make_unique<ImageBuffer>(*codebook.image);
            fc.rdbuf(image.get());
            cbytes = codebook.image->size();
        } else {
            file.open(node_path, std::ios::binary | std::ios::ate);
            if (!file) throw std::runtime_error("Cannot open node codebook: " + node_path);
            cbytes = static_cast<uint64_t>(file.tellg());
            file.seekg(0);
            fc.rdbuf(file.rdbuf());
        }
        char magic[8]{};
        uint32_t head[5]{};
        uint64_t seed = 0;
        fc.read(magic, 8);
        fc.read(reinterpret_cast<char*>(head), sizeof(head));
        fc.read(reinterpret_cast<char*>(&seed), sizeof(seed));
        const uint32_t bits = head[3];
        if (fc && !std::memcmp(magic, "FGNODE01", 8) && head[0] == 3)
            throw std::runtime_error("Version 3 node codebook (old TurboQuant quantizer ids), rebuild it with build_codebook: " +
                                     node_path);
        if (!fc || std::memcmp(magic, "FGNODE01", 8) || (head[0] != 2 && head[0] != 4) || head[4] > 1)
            throw std::runtime_error("Invalid or unsupported node-codebook header or version: " + node_path);
        if (head[1] != n || head[2] != dim || head[4] != (metric == METRIC_IP ? 1u : 0u))
            throw std::runtime_error("Node codebook does not match base shape or metric");
        code_bits_ = static_cast<int>(bits);
        uint32_t extra[3] = {0, 0, static_cast<uint32_t>(QUANT_RBQ)};
        fc.read(reinterpret_cast<char*>(extra), head[0] == 4 ? 12 : 8);
        if (!fc || extra[2] > static_cast<uint32_t>(QUANT_PQ))
            throw std::runtime_error("Invalid or unsupported node-codebook quantizer: " + node_path);
        quant_type_ = static_cast<QuantType>(extra[2]);
        const bool turbo = quant_turbo(quant_type_), pq = quant_type_ == QUANT_PQ;
        opq_ = pq && extra[0] == NODE_ROT_OPQ;
        if (extra[0] != node_rotation(quant_type_, opq_))
            throw std::runtime_error("Unsupported node-codebook rotation (RaBitQ needs the FWHT): " + node_path);
        if (!node_valid(quant_type_, code_bits_) || (turbo && head[4] != 0))
            throw std::runtime_error("Unsupported node-codebook bits or metric: " + node_path);
        if (pq && (extra[1] > dim || !pq_shape_valid(static_cast<int>(dim), static_cast<int>(extra[1]), code_bits_)))
            throw std::runtime_error("Unsupported node-codebook subspaces: " + node_path);
        padded_dim_ = turbo ? size_t(1) << static_cast<size_t>(std::ceil(std::log2(dim)))
                    : pq    ? extra[1]
                            : static_cast<size_t>(node_paddim(static_cast<int>(dim), code_bits_));
        const size_t cdim = padded_dim_;
        if (extra[1] != cdim) throw std::runtime_error("Node-codebook code dimension mismatch: " + node_path);
        const size_t jwords = static_cast<size_t>(node_words(static_cast<int>(cdim), code_bits_));
        nodefactn_ = static_cast<uint32_t>(node_factors());
        const uint64_t rbytes = (turbo ? uint64_t(cdim) * dim
                                 : pq  ? pq_words_size(static_cast<int>(dim), static_cast<int>(cdim), code_bits_) +
                                             (opq_ ? uint64_t(dim) * dim : 0)
                                       : cdim) * 4;
        const size_t centers = turbo || pq ? dim : cdim;
        num_levels_ = turbo ? size_t(1) << code_bits_ : pq ? cdim : 0;
        const uint64_t heads = 36 + (head[0] == 4 ? 12 : 8);
        if (cbytes != heads + rbytes + uint64_t(centers) * 4 + uint64_t(num_levels_) * 4 +
                          uint64_t(n) * (jwords + nodefactn_) * 4)
            throw std::runtime_error("Node-codebook size mismatch: " + node_path);
        rotation_.resize(rbytes / 4);
        center_.assign(centers, 0.0f);
        fc.read(reinterpret_cast<char*>(rotation_.data()), rbytes);
        fc.read(reinterpret_cast<char*>(center_.data()), centers * 4);
        for (size_t i = 0; i < rotation_.size(); ++i)
            if (!std::isfinite(rotation_[i])) throw std::runtime_error("Nonfinite node rotation");
        for (size_t j = 0; j < centers; ++j)
            if (!std::isfinite(center_[j])) throw std::runtime_error("Nonfinite node centroid");
        if (num_levels_ > 0) {
            levels_.resize(num_levels_);
            fc.read(reinterpret_cast<char*>(levels_.data()), num_levels_ * 4);
            for (size_t i = 0; pq && i < num_levels_; ++i)
                if (!std::isfinite(levels_[i]) || levels_[i] < 0.0f)
                    throw std::runtime_error("Nonfinite or negative PQ span: " + node_path);
        }

        // [2] graph header
        std::ifstream fg(graph_path, std::ios::binary | std::ios::ate);
        if (!fg || uint64_t(fg.tellg()) != 8 + uint64_t(n) * degree * 4) throw std::runtime_error("Node graph size mismatch");
        fg.seekg(0);
        uint32_t gn = 0, gd = 0;
        fg.read(reinterpret_cast<char*>(&gn), 4);
        fg.read(reinterpret_cast<char*>(&gd), 4);
        if (gn != n || gd != uint32_t(degree)) throw std::runtime_error("Node graph header mismatch");

        // [3] layout: rows of raw vector then neighbors, 16-byte stride for float4 loads; codes in node_slot slots
        bitcode_words_ = quant_words(padded_dim_, code_bits_);
        neighbor_offset_ = byte_ ? ((dim + 15) & ~size_t(15)) / 4 : (dim + 3) & ~size_t(3);
        row_offset_ = (neighbor_offset_ + degree + 3) & ~size_t(3);
        nodestride_ = node_slot(bitcode_words_ * 4);

        // [4] fill rows, codes and factors; the rows stay owned locally until every read succeeds
        const size_t rowbytes = (n * row_offset_ * 4 + 63) & ~size_t(63);
        std::unique_ptr<float, decltype(&free)> rows(huge_rows(rowbytes), &free);
        if (!rows) throw std::bad_alloc();
        std::memset(rows.get(), 0, rowbytes);
        nodecodes_.assign(n * nodestride_, 0);
        nodefacts_.resize(nodefactn_ * n);
        std::vector<uint32_t> record(jwords + nodefactn_);
        for (size_t i = 0; i < n; ++i) {
            float* row = rows.get() + i * row_offset_;
            source(i, row);
            fc.read(reinterpret_cast<char*>(record.data()), record.size() * 4);
            std::memcpy(nodecodes_.data() + i * nodestride_, record.data(), jwords * 4);
            std::memcpy(nodefacts_.data() + nodefactn_ * i, record.data() + jwords, nodefactn_ * 4);
            for (uint32_t s = 0; s < nodefactn_; ++s)
                if (!std::isfinite(nodefacts_[nodefactn_ * i + s])) throw std::runtime_error("Nonfinite node factors");
            fg.read(reinterpret_cast<char*>(row + neighbor_offset_), degree * 4);
        }
        if (!fc) throw std::runtime_error("Truncated node codebook: " + node_path);
        if (!fg) throw std::runtime_error("Truncated node graph");
        data_ = std::move(rows);
        log_info("Loaded index: %s %d-bit, %zu nodes, dim %zu, degree %d, %s rows\n", opq_ ? "opq" : quant_name(quant_type_),
                code_bits_, n, dim, degree, byte_ ? "uint8" : "fp32");
    }

public:
    /** @brief Return the global centroid of the codes: rotated, cdim floats (RaBitQ); raw, dim floats (TurboQuant, PQ). */
    inline const float* get_center() const { return center_.data(); }

    ~QuantizationGraph() {
        gpu_release();
    }

    /** @brief Return the node rows. */
    inline const float* get_data_ptr() const { return data_.get(); }
    inline size_t get_data_bytes() const { return num_nodes_ * row_offset_ * sizeof(float); }
    /** @brief Return the byte size of the rotation. */
    inline size_t get_signs_bytes() const { return rotation_.size() * sizeof(float); }
    inline size_t get_center_bytes() const { return center_.size() * sizeof(float); }
    /** @brief Return the byte size of the host codes and factors, 0 once the first upload has freed them. */
    inline size_t get_node_bytes() const { return nodecodes_.size() + nodefacts_.size() * sizeof(float); }
    /** @brief Return the split codes, one get_node_stride() slot per node; empty after the first upload. */
    inline const std::vector<uint8_t>& get_node_codes() const { return nodecodes_; }
    /** @brief Return the split factors, node_factors() floats per node; empty after the first upload. */
    inline const std::vector<float>& get_node_facts() const { return nodefacts_; }
    /** @brief Return the split code slot bytes. */
    inline uint32_t get_node_stride() const { return nodestride_; }

    /**
     * @brief Return whether codes upload as packed [code | factors] records rather than split slots and factors.
     * Packed when the split factor buffer, 8 bytes per node, outgrows the device's L2, so a factor read would miss
     * on its own instead of riding with the code. A failed L2 query counts as not packed.
     */
    static bool node_pack(size_t n, int device) {
        int l2 = 0;
        if (cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, device) != cudaSuccess) return false;
        return 8 * n > static_cast<size_t>(l2);
    }

    /** @brief Return the packed records of every node: n records of the code then the nodefactn_ factors. */
    std::vector<uint8_t> node_records() const {
        std::vector<uint8_t> records;
        node_records(0, num_nodes_, records);
        return records;
    }

    /** @brief Write the packed records of nodes [first, first + count) into records, resized to count records. */
    void node_records(size_t first, size_t count, std::vector<uint8_t>& records) const {
        const size_t cbytes = bitcode_words_ * 4;
        const size_t rbytes = cbytes + nodefactn_ * 4;
        records.resize(count * rbytes);
#pragma omp parallel for schedule(static)
        for (int64_t k = 0; k < static_cast<int64_t>(count); ++k) {
            const size_t i = first + static_cast<size_t>(k);
            std::memcpy(records.data() + k * rbytes, nodecodes_.data() + i * nodestride_, cbytes);
            std::memcpy(records.data() + k * rbytes + cbytes, nodefacts_.data() + nodefactn_ * i, nodefactn_ * 4);
        }
    }
    /** @brief Return OPQ's rotation R within the uploaded codewords, nullptr for the other codebooks. */
    inline const float* get_opq_rotation(const float* d_words) const {
        return opq_ ? d_words + pq_words_size(static_cast<int>(dim_), static_cast<int>(padded_dim_), code_bits_) : nullptr;
    }
    /** @brief Return the byte size of the TurboQuant levels or PQ spans, 0 when absent. */
    inline size_t get_level_bytes() const { return num_levels_ * sizeof(float); }
    inline MetricType get_metric() const { return metric_; }
    inline QuantType get_quant() const { return quant_type_; }
    inline int get_bits() const { return code_bits_; }
    /** @brief Return whether the rows store the raw vector as uint8. */
    inline bool is_byte() const { return byte_; }

    /** @brief Return the float offset of the neighbor IDs in a row. */
    inline size_t get_neighbor_offset() const { return neighbor_offset_; }
    /** @brief Return the row stride in floats. */
    inline size_t get_row_offset() const { return row_offset_; }
    /** @brief Return the entry point; UINT32_MAX until compute_entry or the first search computes it. */
    inline INDEX_T get_entry_point() const { return entry_point_; }
    /** @brief Compute the entry point from the raw rows at the first call, then return it (index/qg.cu). */
    INDEX_T compute_entry();
    /**
     * @brief Build the cache rank of every node in memory under cache_rule (either method), from the host rows'
     * neighbor lists and, for hop-degree-path, the entry point, into cache_order (index/qg.cu).
     */
    void build_cache_order();

    /** @brief Untimed launches, then timed launches whose median is the search time (timed_search). */
    int warmup = 2;
    int repeat = 3;
    /** @brief Print the theta planner's width choice, candidates and prediction (LoadParams::theta_trace). */
    bool theta_trace = false;
    /** @brief Print the cache size and, per search, its counters and list buffer (LoadParams::cache_trace). */
    bool cache_trace = false;

    /**
     * @brief Run the estimate-pruned GPU beam search on the current device, implemented in index/qg.cu.
     *
     * Searches the resident index or, with cache_budget, GPU-resident codes and a static cache of vectors and
     * adjacency lists, whose misses read the mapped host rows directly, keeping a missed list in a list buffer, or
     * with the delayed fetch on top (cache_fetch). The first call uploads the index, computes the entry point and,
     * with a cache budget, fills the cache; each call times warmup and repeat launches. Results come nearest first,
     * padded with MAX_INDEX and FLT_MAX. Throws on an unsupported kernel configuration, on the delayed-fetch limits
     * (K <= DELAYED_MAX_K, at most 2^30 nodes), and when the buffers or the cache do not fit in free GPU memory.
     *
     * @param queries nq x dim host queries
     * @param result_idx, result_dist nq x K output IDs and distances, host or device
     * @param iters nq host outputs of per-query iteration counts
     * @param elapsed TIMER_COUNT timer slots, seconds
     */
    void gpu_search(int nq, const float* queries, int K, INDEX_T* result_idx, float* result_dist, uint32_t* iters,
                    int beam_sz, double* elapsed);
    /** @brief GPU bytes for paired cache slots: zero keeps the whole index resident, UINT64_MAX fills the device. */
    uint64_t cache_budget = 0;
    /** @brief Path of a saved cache rank (.hubrank) whose first nodes fill the paired cache slots, or empty. */
    std::string cache_preload;
    /** @brief The method and rule the cache rank follows, resolved for this graph's degree. */
    cache_rank::Rule cache_rule;
    /** @brief The cache rank built at load, used instead of cache_preload; the first cached search frees it. */
    cache_rank::Rank cache_order;
    /** @brief Cached search reads: FETCH_DIRECT, or FETCH_DELAYED to defer a missed vector until expansion. */
    Fetch cache_fetch = FETCH_DIRECT;
    /** @brief Vector lookups, mapped vector reads, and mapped list reads of the last cached search. */
    std::array<uint64_t, 3> cache_stats{};

    /**
     * @brief Upload the index to the current device once; later calls return at once.
     * Sends the rotation, centroid, levels, codes (packed or split, node_pack), and the raw rows unless cache_budget
     * is set; the host codes are freed afterwards. Throws when the upload exceeds free GPU memory or a CUDA call fails.
     */
    void gpu_upload();
    /** @brief Free the cache and device copies on their device, restoring the current one; no-op before upload. */
    void gpu_release();

private:
    /**
     * @brief Slot bytes of one code of bytes (a 16-byte multiple) in nodecodes_: the next power of two up to 128, a
     * 128-byte multiple above, so a code never straddles more cache lines than its size needs.
     */
    static uint32_t node_slot(size_t bytes) {
        if (bytes > 128) return static_cast<uint32_t>((bytes + 127) / 128 * 128);
        uint32_t slot = 16;
        while (slot < bytes) slot <<= 1;
        return slot;
    }

    // shape; padded_dim_ is the code dimension, PQ's subspaces; bitcode_words_ counts 32-bit code words per node
    size_t num_nodes_;
    size_t dim_, padded_dim_;
    int degree_;
    size_t bitcode_words_;
    INDEX_T entry_point_;

    // row offsets, in floats
    size_t neighbor_offset_;
    size_t row_offset_;
    std::unique_ptr<float, decltype(&free)> data_{nullptr, &free};  // node rows, from huge_rows
    std::vector<float> levels_;  // TurboQuant levels or PQ spans
    size_t num_levels_ = 0;
    QuantType quant_type_ = QUANT_RBQ;
    int code_bits_ = 1;
    MetricType metric_ = METRIC_L2;
    bool byte_ = false;
    // codes: rotation, centroid (get_center), codes in nodestride_ slots, nodefactn_ factors per node
    std::vector<float> rotation_;  // RaBitQ signs, TurboQuant Haar rows, or PQ codewords (then OPQ's R)
    std::vector<float> center_;
    bool opq_ = false;             // a PQ codebook with OPQ's learned rotation
    std::vector<uint8_t> nodecodes_;
    std::vector<float> nodefacts_;
    uint32_t nodestride_ = 0;
    uint32_t nodefactn_ = 2;
    // the first upload frees nodecodes_ and nodefacts_; a later upload would have nothing to send
    bool node_released_ = false;
    // device code layout, set by gpu_upload: packed records or split slots, and the code / factor strides in bytes
    bool packed_ = false;
    uint32_t codestride_ = 0;
    uint32_t factstride_ = 0;
    // device copies, uploaded by the first search on device_
    int device_ = -1;
    float* d_data_ = nullptr;
    float* d_signs_ = nullptr;
    float* d_level_ = nullptr;
    float* d_center_ = nullptr;
    uint8_t* d_codes_ = nullptr;
    float* d_facts_ = nullptr;
    // the out-of-core cache, built by the first cached search and freed with the device copies
    std::shared_ptr<CacheHost> cachepool_;
};

inline void QuantizationGraph::gpu_upload() {
    if (device_ >= 0) return;
    if (node_released_) throw std::runtime_error("QG upload: the host codes were freed by the first upload");
    // [1] what this upload sends must fit in the free GPU memory
    size_t free_bytes = 0, total_bytes = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
    const bool resident_rows = cache_budget == 0;
    const size_t rows = resident_rows ? get_data_bytes() : 0;
    const size_t need = rows + get_signs_bytes() + get_level_bytes() + get_center_bytes() +
                        get_node_bytes();
    if (need > free_bytes) throw std::runtime_error("QG upload exceeds currently available GPU memory");
    CUDA_CHECK(cudaGetDevice(&device_));

    // [2] Raw rows for cached search stay in host memory.
    if (resident_rows) {
        CUDA_CHECK(cudaMalloc((void**)&d_data_, get_data_bytes()));
        CUDA_CHECK(cudaMemcpy(d_data_, data_.get(), get_data_bytes(), cudaMemcpyHostToDevice));
    }
    CUDA_CHECK(cudaMalloc((void**)&d_signs_, get_signs_bytes()));
    CUDA_CHECK(cudaMemcpy(d_signs_, rotation_.data(), get_signs_bytes(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc((void**)&d_center_, get_center_bytes()));
    CUDA_CHECK(cudaMemcpy(d_center_, center_.data(), get_center_bytes(), cudaMemcpyHostToDevice));
    if (get_level_bytes() > 0) {
        CUDA_CHECK(cudaMalloc((void**)&d_level_, get_level_bytes()));
        CUDA_CHECK(cudaMemcpy(d_level_, levels_.data(), get_level_bytes(), cudaMemcpyHostToDevice));
    }

    // [3] codes, packed (node_pack; d_facts_ stays null, the factors ride in d_codes_) or split. Packed records go up
    // in chunks, so the host never holds a second full copy of the codes.
    {
        packed_ = node_pack(num_nodes_, device_);
        if (packed_) {
            codestride_ = factstride_ = static_cast<uint32_t>((bitcode_words_ + nodefactn_) * 4);
            CUDA_CHECK(cudaMalloc((void**)&d_codes_, num_nodes_ * codestride_));
            constexpr size_t CHUNK_NODES = size_t(1) << 20;
            std::vector<uint8_t> records;
            for (size_t first = 0; first < num_nodes_; first += CHUNK_NODES) {
                const size_t count = std::min(CHUNK_NODES, num_nodes_ - first);
                node_records(first, count, records);
                CUDA_CHECK(cudaMemcpy(d_codes_ + first * codestride_, records.data(), records.size(),
                                      cudaMemcpyHostToDevice));
            }
        } else {
            codestride_ = nodestride_;
            factstride_ = nodefactn_ * 4;
            CUDA_CHECK(cudaMalloc((void**)&d_codes_, nodecodes_.size()));
            CUDA_CHECK(cudaMemcpy(d_codes_, nodecodes_.data(), nodecodes_.size(), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMalloc((void**)&d_facts_, nodefacts_.size() * sizeof(float)));
            CUDA_CHECK(cudaMemcpy(d_facts_, nodefacts_.data(), nodefacts_.size() * sizeof(float),
                                  cudaMemcpyHostToDevice));
        }
        // [4] searches read only the device copy, and gpu_release runs only at destruction, so the host codes go
        std::vector<uint8_t>().swap(nodecodes_);
        std::vector<float>().swap(nodefacts_);
        node_released_ = true;
    }
    log_info("QG uploaded to GPU %d: %.2f GiB\n", device_, static_cast<double>(need) / (1024.0 * 1024.0 * 1024.0));
}

inline void QuantizationGraph::gpu_release() {
    if (device_ < 0) return;
    int current = 0;
    cudaGetDevice(&current);
    cudaSetDevice(device_);
    cachepool_.reset();
    cudaFree(d_data_);
    cudaFree(d_signs_);
    cudaFree(d_level_);
    cudaFree(d_center_);
    cudaFree(d_codes_);
    cudaFree(d_facts_);
    cudaSetDevice(current);
    d_data_ = d_signs_ = d_level_ = d_center_ = d_facts_ = nullptr;
    d_codes_ = nullptr;
    device_ = -1;
}
