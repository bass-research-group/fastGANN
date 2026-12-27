// The C++ API of include/fastgann/fastgann.hpp for a GpuIndex: loading shards (codebooks and cache ranks built when
// not saved), placement on the GPUs, the search over every shard (index/qg.cu) and the merge.
#include "fastgann/fastgann.hpp"

#include <algorithm>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "common/cuda_check.hpp"
#include "common/log.hpp"
#include "common/types.hpp"
#include "common/utils.cuh"
#include "index/entry.hpp"
#include "index/qg.hpp"
#include "io/codebook_file.hpp"
#include "io/graph_file.hpp"
#include "io/vector_file.hpp"
#include "multigpu/gpumerge.cuh"
#include "multigpu/shards.hpp"
#include "preprocessing/cache_rank/build_rank.hpp"
#include "preprocessing/codebook/codebook.hpp"

namespace fastgann {
namespace {

// Only the input row is buffered. Stored rows go straight into their final padded slots.
template <typename In>
void convert_row(const std::vector<In>& row, void* dst, DataType storage, size_t i) {
    for (size_t j = 0; j < row.size(); ++j) {
        const float x = static_cast<float>(row[j]);
        if (storage == DataType::Float32) {
            if (!std::isfinite(x))
                throw std::invalid_argument("Expected a finite value at row " + std::to_string(i) + ", column " +
                                            std::to_string(j));
            static_cast<float*>(dst)[j] = x;
        } else if (storage == DataType::Float16) {
            if (!std::isfinite(x) || std::abs(x) > 65504.0f)
                throw std::invalid_argument("Expected a finite value in FP16 range at row " + std::to_string(i) +
                                            ", column " + std::to_string(j));
            static_cast<__half*>(dst)[j] = __float2half_rn(x);
        } else {
            if (!(x >= 0 && x <= 255 && x == std::trunc(x)))
                throw std::invalid_argument("Uint8 requires integers in [0,255] at row " + std::to_string(i) +
                                            ", column " + std::to_string(j));
            static_cast<uint8_t*>(dst)[j] = static_cast<uint8_t>(x);
        }
    }
}

std::unique_ptr<QuantizationGraph> load_graph(const Shard& shard, const CodebookSource& codebook, size_t n,
                                              size_t dim, int degree, MetricType metric, DataType storage) {
    const auto input = input_type(shard.vectors);
    VectorRows rows(shard.vectors, dim);
    INDEX_T entry = UINT32_MAX;
    auto load = [&](auto&& source) {
        return std::make_unique<QuantizationGraph>(n, dim, degree, shard.graph, codebook, metric, storage, entry, source);
    };
    // Float input always passes through the row buffer, so NaN and infinity are rejected before they reach a row.
    if (input == storage && input == DataType::Uint8) return load(rows);

    if (input != storage) {
        log_info("Converting raw vectors: %s -> %s (%zu -> %zu bytes per vector)\n",
                 dtype_name(input), dtype_name(storage), dim * element_bytes(input), dim * element_bytes(storage));
    }
    if (input == DataType::Float32 && storage == DataType::Float16) {
        log_warn("FP32 -> FP16 rounds base vectors and may reduce recall\n");
        // Saved cache ranks depend on the original entry. Only this conversion can change it.
        entry = compute_entry_point(BaseRows(shard.vectors));
    }
    auto convert = [&]<typename In>() {
        std::vector<In> row(dim);
        return load([&](size_t i, void* dst) {
            rows(i, row.data());
            convert_row(row, dst, storage, i);
        });
    };
    switch (input) {
        case DataType::Float32: return convert.template operator()<float>();
        case DataType::Float16: return convert.template operator()<__half>();
        case DataType::Uint8: return convert.template operator()<uint8_t>();
        default: throw std::invalid_argument("Invalid input dtype");
    }
}

double gib(double bytes) { return bytes / 1073741824.0; }

}  // namespace

/** @brief State of a GpuIndex: the shards' indexes and GPUs, the global id offsets and the merge buffers. */
struct GpuIndex::Impl {
    std::vector<std::unique_ptr<QuantizationGraph>> graphs;  // per shard, on its GPU
    std::vector<int> devices;             // per shard
    std::vector<Placement> placements;    // per shard
    std::vector<size_t> offsets;          // per shard: global id of its node 0
    size_t total = 0, dim = 0;
    int degree = 0;
    MetricType metric = METRIC_L2;
    bool gpumerge = false;                // cleared for good when the GPU merge setup fails
    std::vector<ShardHits> plans;         // per shard: results for the CPU merge (empty with one shard), iterations
    ShardHits merged;                     // CPU merge output
    GpuMerge gpu_merged;

    /** @brief Return the log prefix of a shard, empty for a single-shard index. */
    std::string tag(size_t shard) const {
        return graphs.size() > 1 ? "[shard " + std::to_string(shard) + "] " : std::string();
    }
    ~Impl() { drop_merge(gpu_merged); }
};

GpuIndex::GpuIndex(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
GpuIndex::GpuIndex(GpuIndex&&) noexcept = default;
GpuIndex& GpuIndex::operator=(GpuIndex&&) noexcept = default;
GpuIndex::~GpuIndex() = default;

// Public API below: see fastgann.hpp.
GpuIndex GpuIndex::load(const Vectors& vectors, const std::string& graph, const std::string& codebook,
                  const GpuLoadParams& params) {
    return load(std::vector<Shard>{Shard{vectors, graph, codebook, {}}}, params);
}

GpuIndex GpuIndex::load(const std::vector<Shard>& shards, const GpuLoadParams& params) {
    if (shards.empty()) throw std::invalid_argument("No shards to load");
    auto impl = std::make_unique<Impl>();
    Impl& x = *impl;
    const size_t count = shards.size();
    const DataType type = input_type(shards[0].vectors);
    const DataType storage = params.dtype == DataType::Auto ? type : params.dtype;
    element_bytes(storage);  // validate even if the vectors come from a pointer

    // [1] shapes, degree and metric, the same for every shard; a shard's ids follow the shards before it
    std::vector<size_t> sizes(count);
    for (size_t s = 0; s < count; ++s) {
        const Shard& shard = shards[s];
        const Vectors& v = shard.vectors;
        if (input_type(v) != type) throw std::invalid_argument("Every shard needs the same data type");
        if (v.path.empty() == (v.data == nullptr)) throw std::invalid_argument("Give a vectors path or data, not both");
        size_t n = v.n, dim = v.dim;
        if (!v.path.empty()) file_shape(v.path, element_bytes(type), n, dim);
        if (n == 0 || dim == 0) throw std::invalid_argument("Empty base vectors");
        const LogPrefix tag(count > 1 ? "[shard " + std::to_string(s) + "] " : std::string());
        log_info("Loading data: n=%zu, dim=%zu\n", n, dim);
        const int degree = graph_degree(shard.graph);
        // a saved codebook's header decides its metric; a codebook built at load follows params.codebook
        MetricType metric = METRIC_L2;
        if (shard.codebook.empty()) {
            metric = resolve_codebook(params.codebook, dim).metric == Metric::InnerProduct ? METRIC_IP : METRIC_L2;
        } else {
            metric = codebook_metric(shard.codebook);
        }
        if (s == 0) {
            x.dim = dim;
            x.degree = degree;
            x.metric = metric;
        } else if (dim != x.dim || degree != x.degree || metric != x.metric) {
            throw std::invalid_argument("Shard " + std::to_string(s) + " differs from shard 0 in dim, degree or metric");
        }
        sizes[s] = n;
        x.offsets.push_back(x.total);
        x.total += n;
    }
    if (x.total > static_cast<size_t>(UINT32_MAX)) throw std::invalid_argument("More nodes than 32-bit ids hold");

    // [2] devices: shard i on devices[i % n]
    int visible = 0;
    CUDA_CHECK(cudaGetDeviceCount(&visible));
    if (visible <= 0) throw std::runtime_error("No CUDA devices");
    std::vector<int> devices = params.devices;
    if (devices.empty()) {
        for (int d = 0; d < visible; ++d) devices.push_back(d);
    }
    for (int d : devices) {
        if (d < 0 || d >= visible) throw std::invalid_argument("No CUDA device " + std::to_string(d));
    }
    log_debug("Found %d CUDA devices\n", visible);
    for (size_t s = 0; s < count; ++s) x.devices.push_back(devices[s % devices.size()]);

    // [3] codebooks for the shards without a saved one, one shard at a time so each build uses every thread; then each
    // shard loads on its own thread, picks its placement against its GPU's free memory and uploads
    x.graphs.resize(count);
    std::vector<std::vector<char>> images(count);
    for (size_t s = 0; s < count; ++s) {
        if (!shards[s].codebook.empty()) continue;
        const LogPrefix tag(x.tag(s));
        try {
            images[s] = codebook_image(shards[s].vectors, params.codebook);
        } catch (const std::exception& e) {
            throw std::runtime_error(x.tag(s) + "GpuIndex load failed: " + e.what());
        }
    }
    x.placements.assign(count, Placement::InMemory);
    std::vector<std::string> errors(count);
#pragma omp parallel for schedule(static)
    for (size_t s = 0; s < count; ++s) {
        const LogPrefix tag(x.tag(s));
        try {
            const Shard& shard = shards[s];
            const CodebookSource codebook = shard.codebook.empty() ? CodebookSource(images[s], "the built codebook")
                                                                   : CodebookSource(shard.codebook);
            auto graph = load_graph(shard, codebook, sizes[s], x.dim, x.degree, x.metric, storage);
            std::vector<char>().swap(images[s]);
            graph->theta_trace = params.theta_trace;
            graph->cache_trace = params.cache_trace;
            CUDA_CHECK(cudaSetDevice(x.devices[s]));
            size_t free_bytes = 0, total_bytes = 0;
            CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
            const size_t codes = graph->get_signs_bytes() + graph->get_level_bytes() + graph->get_center_bytes() +
                                 graph->get_node_bytes();
            const size_t resident = graph->get_data_bytes() + codes;
            bool out_of_core = params.placement == Placement::OutOfCore;
            if (!out_of_core && resident > free_bytes) {
                log_warn("Placement: the index needs %.2f GiB, GPU %d has %.2f GiB free; loading out-of-core\n",
                        gib(resident), x.devices[s], gib(free_bytes));
                out_of_core = true;
            }
            if (out_of_core) {
                const double want = params.cache.cache_gib;
                if (!(want > 0)) throw std::invalid_argument("cache_gib must be positive");
                graph->cache_budget = std::isinf(want) ? UINT64_MAX : static_cast<uint64_t>(want * 1073741824.0);
                graph->cache_rule = cache_rank::resolve(params.cache.rank, static_cast<uint32_t>(x.degree));
                graph->cache_preload = shard.cache_rank;
                graph->cache_fetch = params.cache.miss == CacheMiss::Delayed ? FETCH_DELAYED : FETCH_DIRECT;
                x.placements[s] = Placement::OutOfCore;
            }
            log_info("Placement: %s on GPU %d (resident index %.2f GiB, codes %.2f GiB, %.2f GiB free)\n",
                    out_of_core ? "out-of-core" : "in memory", x.devices[s], gib(resident), gib(codes), gib(free_bytes));
            graph->gpu_upload();
            x.graphs[s] = std::move(graph);
        } catch (const std::exception& e) {
            errors[s] = e.what();
        }
    }
    for (size_t s = 0; s < count; ++s) {
        if (!errors[s].empty()) throw std::runtime_error(x.tag(s) + "GpuIndex load failed: " + errors[s]);
    }
    // an out-of-core shard without a saved rank builds it now, one shard at a time so each uses every thread
    for (size_t s = 0; s < count; ++s) {
        if (x.placements[s] != Placement::OutOfCore || !shards[s].cache_rank.empty()) continue;
        const LogPrefix tag(x.tag(s));
        try {
            x.graphs[s]->build_cache_order();
        } catch (const std::exception& e) {
            throw std::runtime_error(x.tag(s) + "GpuIndex load failed: " + e.what());
        }
    }

    // [4] the merge: on the GPUs when shard i is on GPU i (the tree merge's rank layout), else on the CPU
    std::vector<int> distinct = x.devices;
    std::sort(distinct.begin(), distinct.end());
    distinct.erase(std::unique(distinct.begin(), distinct.end()), distinct.end());
    x.gpumerge = count >= 2;
    for (size_t s = 0; s < count; ++s) x.gpumerge = x.gpumerge && x.devices[s] == static_cast<int>(s);
    if (x.gpumerge) {
        log_info("Merge: GPU tree merge (peer copies + device merge, rank 0 copies to host)\n");
    } else if (count >= 2) {
        log_info("Merge: CPU (%zu shards on %zu GPUs; the GPU merge needs shard i on GPU i)\n", count, distinct.size());
    }
    x.plans.resize(count);
    return GpuIndex(std::move(impl));
}

void GpuIndex::search(const float* queries, size_t nq, const GpuSearchParams& params, uint32_t* ids, float* dists,
                   SearchStats* stats) {
    Impl& x = *impl_;
    const int k = params.k;
    if (k < 1 || params.beam < k) throw std::invalid_argument("Search needs 1 <= k <= beam");
    if (nq > static_cast<size_t>(INT32_MAX)) throw std::invalid_argument("Too many queries for one search");
    const size_t count = x.graphs.size();
    if (nq == 0) {
        if (stats != nullptr) {
            *stats = SearchStats{};
            stats->beam = params.beam;
            stats->query_copy.assign(count, 0.0);
            stats->shard_seconds.assign(count, 0.0);
            stats->result_copy.assign(count, 0.0);
        }
        return;
    }
    const bool merging = count > 1;
    if (x.gpumerge) {
        // buffers or peer access the GPU merge cannot get leave the merge to the CPU
        try {
            make_merge(x.gpu_merged, static_cast<int>(count), nq, k);
        } catch (const std::exception& e) {
            log_warn("Merge: CPU (GPU merge setup failed: %s)\n", e.what());
            x.gpumerge = false;
        }
    }
    std::vector<double> elapsed(count * TIMER_COUNT, 0.0);
    for (ShardHits& plan : x.plans) {
        plan.hits.assign(merging ? nq * k : 0, UINT32_MAX);
        plan.dist.assign(merging ? nq * k : 0, FLT_MAX);
        plan.iter.assign(nq, 0);
    }
    std::vector<std::string> errors(count);
#pragma omp parallel for schedule(static)
    for (size_t s = 0; s < count; ++s) {
        const LogPrefix tag(x.tag(s));
        if (nq == 0) continue;
        try {
            CUDA_CHECK(cudaSetDevice(x.devices[s]));
            if (merging) log_debug("Running on GPU %d\n", x.devices[s]);
            ShardHits& plan = x.plans[s];
            INDEX_T* out_hits = !merging ? ids : x.gpumerge ? x.gpu_merged.hitsa[s] : plan.hits.data();
            float* out_dist = !merging ? dists : x.gpumerge ? x.gpu_merged.dista[s] : plan.dist.data();
            QuantizationGraph& graph = *x.graphs[s];
            graph.warmup = params.warmup;
            graph.repeat = params.repeat;
            graph.gpu_search(static_cast<int>(nq), queries, k, out_hits, out_dist, plan.iter.data(), params.beam,
                             elapsed.data() + s * TIMER_COUNT);
        } catch (const std::exception& e) {
            errors[s] = e.what();
        }
    }
    for (size_t s = 0; s < count; ++s) {
        if (!errors[s].empty()) throw std::runtime_error(x.tag(s) + "Search failed: " + errors[s]);
    }

    // merge the per-shard sorted lists by distance into global ids, lower shard first on ties
    double merge_seconds = 0;
    if (merging && x.gpumerge) {
        merge_seconds = tree_merge(x.gpu_merged, x.offsets, ids, dists);
    } else if (merging) {
        size_merge(x.merged, nq, k);
        const auto start = std::chrono::high_resolution_clock::now();
        merge_shards(x.plans, x.offsets, nq, k, x.merged);
        merge_seconds = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - start).count();
        std::copy(x.merged.hits.begin(), x.merged.hits.end(), ids);
        std::copy(x.merged.dist.begin(), x.merged.dist.end(), dists);
    }
    if (stats) {
        *stats = SearchStats{};  // also clears the CPU fields of a reused SearchStats
        stats->beam = params.beam;
        stats->merge_seconds = merge_seconds;
        stats->query_copy.assign(count, 0);
        stats->shard_seconds.assign(count, 0);
        stats->result_copy.assign(count, 0);
        for (size_t s = 0; s < count; ++s) {
            stats->query_copy[s] = elapsed[s * TIMER_COUNT + TIMER_QUERY_TRANSFER];
            stats->shard_seconds[s] = elapsed[s * TIMER_COUNT + TIMER_SEARCH];
            stats->result_copy[s] = elapsed[s * TIMER_COUNT + TIMER_RESULT_COPY];
            stats->seconds = std::max(stats->seconds, stats->shard_seconds[s]);
        }
        stats->iters.assign(nq, 0);
        for (const ShardHits& plan : x.plans) {
            for (size_t q = 0; q < nq; ++q) stats->iters[q] = std::max(stats->iters[q], plan.iter[q]);
        }
    }
}

size_t GpuIndex::size() const { return impl_->total; }
size_t GpuIndex::dim() const { return impl_->dim; }
int GpuIndex::degree() const { return impl_->degree; }
bool GpuIndex::inner_product() const { return impl_->metric == METRIC_IP; }
size_t GpuIndex::shards() const { return impl_->graphs.size(); }
Placement GpuIndex::placement(size_t shard) const { return impl_->placements.at(shard); }

void set_log_level(LogLevel level) { log_level() = level; }

}  // namespace fastgann
