// The build steps of the public API (include/fastgann/fastgann.hpp) that write files: the codebook, the cache rank and
// the graph. Host-only.

#include "fastgann/fastgann.hpp"

#include <omp.h>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "common/log.hpp"
#include "common/types.hpp"
#include "files/graph_file.hpp"
#include "files/rank_file.hpp"
#include "files/vector_file.hpp"
#include "index/entry.hpp"
#include "out_of_core/cache_rank.hpp"
#include "quant/codebook.hpp"
#include "symqglib/qg/qg.hpp"
#include "symqglib/qg/qg_builder.hpp"

namespace fastgann {

void build_codebook(const Vectors& vectors, const std::string& path, const CodebookParams& params) {
    const std::vector<char> image = codebook_image(vectors, params);
    // written under a temporary name, then renamed, so a failed write leaves no partial codebook
    const std::string tmp = path + ".tmp";
    {
        std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
        if (!f) throw std::runtime_error("Cannot write " + tmp);
        f.write(image.data(), static_cast<std::streamsize>(image.size()));
        if (!f.flush()) {
            f.close();
            std::remove(tmp.c_str());
            throw std::runtime_error("Write failed: " + tmp);
        }
    }
    if (std::rename(tmp.c_str(), path.c_str()) != 0) {
        std::remove(tmp.c_str());
        throw std::runtime_error("Cannot rename " + tmp + " to " + path);
    }
}

void build_cache_rank(const Vectors& vectors, const std::string& graph, const std::string& path,
                      const CacheRankParams& params) {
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
        entry = compute_entry_point(base);
    }
    const uint32_t* adjacency = file.adjacency();
    cache_rank::Rank rank =
        cache_rank::build(rule, nodes, degree, entry, nodes, [&](size_t u) { return adjacency + u * degree; });
    cache_rank::write(path, rank);
}

namespace {
/** @brief Restore the process's OpenMP thread count on scope exit; SymphonyQG's builder sets it for the build. */
struct OmpThreads {
    int saved = omp_get_max_threads();
    ~OmpThreads() { omp_set_num_threads(saved); }
};
}  // namespace

void build_graph(const Vectors& vectors, const std::string& path, const GraphParams& params) {
    if (params.degree < 32 || params.degree % 32 != 0) {
        throw std::invalid_argument("Graph degree must be a positive multiple of 32, not " + std::to_string(params.degree));
    }
    if (params.ef <= 0) throw std::invalid_argument("Graph ef must be positive");
    if (params.iterations < 2) throw std::invalid_argument("Graph iterations must be at least 2");
    if (params.threads < 0) throw std::invalid_argument("Graph threads must be 0 (all) or positive");
    const BaseRows base(vectors);
    const size_t n = base.count();
    const size_t dim = base.dim();
    if (dim < 33 || dim > 2048) {
        throw std::invalid_argument("SymphonyQG builds graphs of 33 to 2048 dimensions, not " + std::to_string(dim));
    }
    if (n <= static_cast<size_t>(params.degree)) throw std::invalid_argument("The graph needs more nodes than its degree");
    if (n > UINT32_MAX) throw std::invalid_argument("The graph file takes at most 2^32 - 1 nodes");

    // [1] SymphonyQG's builder over the base as one n x dim float array (uint8 rows widened); the graph keeps its own
    // copy of the rows, so the array goes once the build ends
    const auto start = std::chrono::steady_clock::now();
    const OmpThreads omp_threads;
    const size_t threads = params.threads > 0 ? static_cast<size_t>(params.threads) : static_cast<size_t>(omp_threads.saved);
    symqg::QuantizedGraph graph(n, static_cast<size_t>(params.degree), dim);
    {
        std::vector<float> rows(n * dim);
#pragma omp parallel for schedule(static)
        for (size_t i = 0; i < n; ++i) base.read(i, rows.data() + i * dim);
        symqg::QGBuilder builder(graph, static_cast<uint32_t>(params.ef), rows.data(), threads);
        builder.build(static_cast<size_t>(params.iterations));
    }
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    log_info("Graph: built SymphonyQG degree %d (ef %d, %d iterations, %zu threads) for %zu nodes of dim %zu in %.1f s\n",
             params.degree, params.ef, params.iterations, threads, n, dim, seconds);

    // [2] its neighbor lists in node id order
    write_graph(path, static_cast<uint32_t>(n), static_cast<uint32_t>(params.degree),
                [&](uint32_t u) { return graph.neighbors(static_cast<symqg::PID>(u)); });
}

}  // namespace fastgann
