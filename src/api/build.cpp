// The build steps of the public API (include/fastgann/fastgann.hpp) that write files: the codes, per node or per edge,
// the cache rank, and the graph, built or converted. Host-only.

#include "fastgann/fastgann.hpp"

#include <omp.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "common/log.hpp"
#include "common/types.hpp"
#include "index/entry.hpp"
#include "io/graph_file.hpp"
#include "io/output_file.hpp"
#include "io/rank_file.hpp"
#include "io/vector_file.hpp"
#include "preprocessing/cache_rank/build_rank.hpp"
#include "preprocessing/codebook/codebook.hpp"
#include "preprocessing/codebook/edge_codes.hpp"
#include "preprocessing/graph/builders.hpp"
#include "preprocessing/graph/cagra_file.hpp"
#include "preprocessing/graph/diskann_file.hpp"

namespace fastgann {

void build_cache_rank(const Vectors& vectors, const std::string& graph, const std::string& path,
                      const CacheRankParams& params) {
    const auto start = std::chrono::steady_clock::now();
    const GraphFile file(graph);
    const size_t nodes = file.nodes();
    const uint32_t degree = file.degree();

    // the rule, the entry point for hop-degree-path, then the rank of every node with the graph shape, method, entry
    // and rule a load checks it against
    const cache_rank::Rule rule = cache_rank::resolve(params, degree);
    INDEX_T entry = 0;
    if (rule.method == cache_rank::Kind::HOP_DEGREE_PATH) {
        const BaseRows base(vectors);
        if (base.count() != nodes) throw std::invalid_argument("Vectors do not match the graph's node count");
        base.check_finite();
        entry = compute_entry_point(base);
    }
    const uint32_t* adjacency = file.adjacency();
    cache_rank::Rank rank =
        cache_rank::build(rule, nodes, degree, entry, nodes, [&](size_t u) { return adjacency + u * degree; });
    cache_rank::write(path, rank);
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    log_info("Cache rank: built %s for %zu nodes in %.1f s\n",
             rule.method == cache_rank::Kind::HOP_DEGREE_PATH ? "HopDegreePath" : "InDegree", nodes, seconds);
}

namespace {
/** @brief Restore the process's OpenMP thread count on scope exit; the graph and per-edge code builders set it for
 * the build. */
struct OmpThreads {
    int saved = omp_get_max_threads();
    ~OmpThreads() { omp_set_num_threads(saved); }
};
}  // namespace

void build_codebook(const Vectors& vectors, const std::string& path, const CodebookParams& params,
                    const std::string& graph) {
    if (params.layout == CodeLayout::PerNode) {
        const std::vector<char> image = codebook_image(vectors, params);
        write_file(path, [&](std::ofstream& f) { f.write(image.data(), static_cast<std::streamsize>(image.size())); });
        return;
    }
    if (params.layout != CodeLayout::PerEdge) throw std::invalid_argument("Unknown code layout");
    if (params.threads < 0) throw std::invalid_argument("Codebook threads must be 0 (all) or positive");
    const bool pq = params.quantizer == Quantizer::PQ;
    if (!pq && params.quantizer != Quantizer::RaBitQ) throw std::invalid_argument("Per-edge codes are RaBitQ or PQ");
    if (params.metric != Metric::L2) throw std::invalid_argument("Per-edge codes are for L2 distance");
    if (params.subspaces != 0 || (params.bits != 0 && params.bits != (pq ? 4 : 1))) {
        throw std::invalid_argument("Per-edge codes take subspaces 0 and bits 0 or their width: RaBitQ 1 bit, PQ 4 "
                                    "bits per 4 dimensions");
    }
    if (graph.empty()) throw std::invalid_argument("Per-edge codes need the graph file");
    const BaseRows base(vectors);
    base.check_finite();
    const OmpThreads omp_threads;
    const int threads = params.threads > 0 ? params.threads : omp_threads.saved;
    omp_set_num_threads(threads);
    const auto start = std::chrono::steady_clock::now();
    if (pq) build_edge_pq(base, graph, path);
    else build_edge_rabitq(base, graph, path);
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    log_info("Edge index: built %s codes (%d threads) for %zu nodes of dim %zu in %.1f s\n", pq ? "PQ" : "RaBitQ",
             threads, base.count(), base.dim(), seconds);
}

void build_graph(const Vectors& vectors, const std::string& path, const GraphParams& params) {
    const GraphBuilder builder = params.builder;
    if (builder != GraphBuilder::CAGRA && params.ef <= 0) throw std::invalid_argument("Graph ef must be positive");
    // checked here, as DiskANN's builder compiles with -Ofast, which assumes there is no NaN or infinity
    if (builder == GraphBuilder::DiskANN && !(std::isfinite(params.alpha) && params.alpha >= 1.0f)) {
        throw std::invalid_argument("Graph alpha must be a finite number of at least 1");
    }
    if (params.threads < 0) throw std::invalid_argument("Graph threads must be 0 (all) or positive");
    const BaseRows base(vectors);
    base.check_finite();
    const size_t n = base.count();
    if (params.degree > 0 && n <= static_cast<size_t>(params.degree)) {
        throw std::invalid_argument("The graph needs more nodes than its degree");
    }
    if (n > UINT32_MAX) throw std::invalid_argument("The graph file takes at most 2^32 - 1 nodes");

    const auto start = std::chrono::steady_clock::now();
    const OmpThreads omp_threads;
    const int threads = params.threads > 0 ? params.threads : omp_threads.saved;
    std::string built;
    switch (builder) {
        case GraphBuilder::SymphonyQG:
            build_symphonyqg(base, path, params, threads);
            built = "SymphonyQG degree " + std::to_string(params.degree) + ", ef " + std::to_string(params.ef) + ", " +
                    std::to_string(params.iterations) + " iterations";
            break;
        case GraphBuilder::DiskANN:
#ifdef FASTGANN_DISKANN
            build_diskann(base, path, params, threads);
            built = "DiskANN degree " + std::to_string(params.degree) + ", ef " + std::to_string(params.ef);
            break;
#else
            throw std::runtime_error("fastGANN was compiled without DiskANN; see docs/graphs.md");
#endif
        case GraphBuilder::CAGRA:
#ifdef FASTGANN_CAGRA
            build_cagra(base, path, params, threads);
            built = "CAGRA degree " + std::to_string(params.degree) + ", intermediate degree " +
                    std::to_string(params.intermediate_degree);
            break;
#else
            throw std::runtime_error("fastGANN was compiled without CAGRA; see docs/graphs.md");
#endif
        default: throw std::invalid_argument("Unknown graph builder");
    }
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    log_info("Graph: built %s (%d threads) for %zu nodes of dim %zu in %.1f s\n", built.c_str(), threads, n, base.dim(),
             seconds);
}

void convert_graph(const std::string& input, const std::string& path, GraphFormat format, int degree) {
    if (degree != 0 && degree < 2) {
        throw std::invalid_argument("Graph degree must be at least 2, or 0 for the input's, not " + std::to_string(degree));
    }
    // copy_row(u, out) writes node u's neighbors, at most `largest`, and returns their count; called in node order
    const auto convert = [&](size_t nodes, size_t largest, auto copy_row) {
        if (nodes == 0 || largest == 0) throw std::runtime_error("The graph has no edges: " + input);
        const size_t width = degree != 0 ? static_cast<size_t>(degree) : largest;
        if (largest > width || width < 2) {
            const std::string takes = degree != 0 ? "the output takes " + std::to_string(degree) : "fastGANN takes at least 2";
            throw std::invalid_argument("The graph has up to " + std::to_string(largest) + " neighbors per node; " + takes);
        }
        if (nodes > UINT32_MAX) throw std::invalid_argument("The graph file takes at most 2^32 - 1 nodes");
        std::vector<uint32_t> row(width);
        size_t edges = 0, padded = 0;
        write_graph(path, static_cast<uint32_t>(nodes), static_cast<uint32_t>(width), [&](uint32_t u) {
            const size_t count = copy_row(u, row.data());
            std::fill(row.begin() + static_cast<ptrdiff_t>(count), row.end(), cache_rank::PAD);
            edges += count;
            padded += count < width;
            return row.data();
        });
        log_info("Graph: converted %s: %zu nodes, %.1f neighbors per node on average, %zu nodes filled up to degree %zu\n",
                 input.c_str(), nodes, static_cast<double>(edges) / static_cast<double>(nodes), padded, width);
    };

    if (format == GraphFormat::DiskANN) {
        const DiskannGraph graph(input);
        const uint32_t* next = graph.rows();
        convert(graph.nodes(), graph.degree(), [&](uint32_t, uint32_t* out) {
            const size_t count = *next;
            std::copy_n(next + 1, count, out);
            next += 1 + count;
            return count;
        });
    } else if (format == GraphFormat::CAGRA) {
        const CagraGraph graph(input);
        convert(graph.nodes(), graph.degree(), [&](uint32_t u, uint32_t* out) { return graph.copy_row(u, out); });
    } else {
        throw std::invalid_argument("Unknown graph format");
    }
}

}  // namespace fastgann
