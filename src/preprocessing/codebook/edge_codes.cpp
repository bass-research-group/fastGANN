#include "preprocessing/codebook/edge_codes.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "index/entry.hpp"
#include "io/graph_file.hpp"
#include "io/output_file.hpp"
#include "preprocessing/codebook/qg_edgepq.hpp"
#include "symqglib/qg/qg.hpp"

namespace symqg {

/** @brief The friend of QuantizedGraph (third_party/symphonyqg-neighbors.patch) that fills it from a given graph. */
struct EdgeRabitq {
    static void copy_vectors(QuantizedGraph& qg, const float* rows) { qg.copy_vectors(rows); }
    /** @brief Store u's neighbors and encode the edges to them against u. */
    static void update(QuantizedGraph& qg, PID u, const std::vector<Candidate<float>>& neighbors) {
        qg.update_qg(u, neighbors);
    }
};

}  // namespace symqg

namespace {

/**
 * @brief SymphonyQG's quantized graph of the base over the graph file: the vectors, every row's neighbors and their
 * 1-bit RaBitQ codes, and the entry point.
 */
std::unique_ptr<symqg::QuantizedGraph> quantize_graph(const BaseRows& base, const std::string& path, int threads) {
    const GraphFile graph(path);
    const size_t n = base.count();
    const size_t dim = base.dim();
    const size_t degree = graph.degree();
    if (graph.nodes() != n) {
        throw std::invalid_argument("Graph " + path + " has " + std::to_string(graph.nodes()) + " nodes, the base " +
                                    std::to_string(n));
    }
    if (degree % 32 != 0) {
        throw std::invalid_argument("Per-edge codes need a graph degree that is a multiple of 32, not " +
                                    std::to_string(degree));
    }
    if (dim < 33 || dim > 2048) {
        throw std::invalid_argument("Per-edge codes take 33 to 2048 dimensions, not " + std::to_string(dim));
    }

    auto qg = std::make_unique<symqg::QuantizedGraph>(n, degree, dim);
    {
        std::vector<float> rows(n * dim);
#pragma omp parallel for schedule(static) num_threads(threads)
        for (size_t i = 0; i < n; ++i) base.read(i, rows.data() + i * dim);
        symqg::EdgeRabitq::copy_vectors(*qg, rows.data());
    }

    // each row's neighbors, its unused slots repeating the last one, encoded against the row's node
    const uint32_t* adjacency = graph.adjacency();
    bool empty_row = false, bad_id = false;
#pragma omp parallel for schedule(dynamic, 256) num_threads(threads) reduction(|| : empty_row, bad_id)
    for (size_t u = 0; u < n; ++u) {
        const uint32_t* row = adjacency + u * degree;
        std::vector<symqg::Candidate<float>> neighbors;
        neighbors.reserve(degree);
        bool beyond = false;
        for (size_t j = 0; j < degree; ++j) {
            if (row[j] == UINT32_MAX) continue;
            beyond = beyond || row[j] >= n;
            neighbors.emplace_back(row[j], 0.0F);
        }
        empty_row = empty_row || neighbors.empty();
        bad_id = bad_id || beyond;
        if (neighbors.empty() || beyond) continue;
        while (neighbors.size() < degree) neighbors.push_back(neighbors.back());
        symqg::EdgeRabitq::update(*qg, static_cast<symqg::PID>(u), neighbors);
    }
    if (bad_id) throw std::invalid_argument("Graph " + path + " has a neighbor id beyond the base");
    if (empty_row) throw std::invalid_argument("Graph " + path + " has a node without neighbors");
    qg->set_ep(static_cast<symqg::PID>(compute_entry_point(base)));
    return qg;
}

/** @brief Save the index to a temporary file through save, check its size, then move it to path. */
template <typename Save>
void save_checked(const std::string& path, size_t bytes, Save save) {
    TemporaryFile file(path);
    save(file.path().c_str());
    std::error_code error;
    if (std::filesystem::file_size(file.path(), error) != bytes || error) {
        throw std::runtime_error("Write failed: " + path);
    }
    file.rename(path);
}

}  // namespace

void build_edge_rabitq(const BaseRows& base, const std::string& graph, const std::string& path, int threads) {
    const auto qg = quantize_graph(base, graph, threads);
    // entry point, then per row: the vector, packed codes, three factors and the id of every edge; then the rotation
    const size_t dim = base.dim(), degree = qg->degree_bound();
    const size_t padded = size_t{1} << symqg::ceil_log2(dim);
    const size_t row = dim + padded / 64 * 2 * degree + 4 * degree;
    save_checked(path, sizeof(symqg::PID) + sizeof(float) * (base.count() * row + padded),
                 [&](const char* file) { qg->save_index(file); });
}

void build_edge_pq(const BaseRows& base, const std::string& graph, const std::string& path, int threads) {
    if (base.dim() > 1024) {
        throw std::invalid_argument("Per-edge PQ takes at most 1024 dimensions, not " + std::to_string(base.dim()));
    }
    const auto qg = quantize_graph(base, graph, threads);
    const size_t n = base.count(), dim = base.dim(), degree = qg->degree_bound();
    symqg::QGEdgePQ pq(n, degree, dim);
    pq.build_from(*qg, threads);
    // header, 16 centroids of 4 floats per subspace, the rows, then the rotation
    const size_t padded = size_t{1} << symqg::ceil_log2(dim);
    const size_t row = (4 * (dim + 2 * degree) + degree * padded / 8 + 63) / 64 * 64;
    save_checked(path, 5 * sizeof(uint64_t) + sizeof(float) * 17 * padded + n * row,
                 [&](const char* file) { pq.save_index(file); });
}
