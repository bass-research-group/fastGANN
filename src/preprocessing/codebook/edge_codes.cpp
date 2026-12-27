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

void check_edge_shape(size_t n, size_t dim, bool pq) {
    // the CPU search marks expanded nodes with the high id bit
    if (n > (size_t{1} << 31)) throw std::invalid_argument("Per-edge codes take at most 2^31 nodes");
    if (dim < 33 || dim > 2048) {
        throw std::invalid_argument("Per-edge codes take 33 to 2048 dimensions, not " + std::to_string(dim));
    }
    if (pq && dim > 1024) throw std::invalid_argument("Per-edge PQ takes at most 1024 dimensions, not " + std::to_string(dim));
}

namespace {

/** @brief Both builders' inputs: the base rows, every row's neighbors with no unused slot, and the entry point. */
struct EdgeGraph {
    size_t n = 0, dim = 0, degree = 0;
    std::vector<float> rows;          // n x dim
    std::vector<uint32_t> neighbors;  // n x degree
    uint32_t entry = 0;
};

/**
 * @brief Read the base and the graph file and check them. A row's unused slots (0xFFFFFFFF) repeat its last neighbor,
 * since SymphonyQG's rows are full.
 */
EdgeGraph read_edge_graph(const BaseRows& base, const std::string& path) {
    const GraphFile graph(path);
    EdgeGraph g;
    g.n = base.count();
    g.dim = base.dim();
    g.degree = graph.degree();
    if (graph.nodes() != g.n) {
        throw std::invalid_argument("Graph " + path + " has " + std::to_string(graph.nodes()) + " nodes, the base " +
                                    std::to_string(g.n));
    }
    check_edge_shape(g.n, g.dim, false);
    if (g.degree % 32 != 0) {
        throw std::invalid_argument("Per-edge codes need a graph degree that is a multiple of 32, not " +
                                    std::to_string(g.degree));
    }

    g.rows.resize(g.n * g.dim);
#pragma omp parallel for schedule(static)
    for (size_t i = 0; i < g.n; ++i) base.read(i, g.rows.data() + i * g.dim);
    const uint32_t* adjacency = graph.adjacency();
    g.neighbors.assign(adjacency, adjacency + g.n * g.degree);
    bool empty_row = false, bad_id = false;
#pragma omp parallel for schedule(static) reduction(|| : empty_row, bad_id)
    for (size_t u = 0; u < g.n; ++u) {
        uint32_t* row = g.neighbors.data() + u * g.degree;
        size_t count = 0;
        for (size_t j = 0; j < g.degree; ++j) {
            if (row[j] == UINT32_MAX) continue;
            bad_id = bad_id || row[j] >= g.n;
            row[count++] = row[j];
        }
        empty_row = empty_row || count == 0;
        for (size_t j = count; count > 0 && j < g.degree; ++j) row[j] = row[count - 1];
    }
    if (bad_id) throw std::invalid_argument("Graph " + path + " has a neighbor id beyond the base");
    if (empty_row) throw std::invalid_argument("Graph " + path + " has a node without neighbors");
    g.entry = static_cast<uint32_t>(compute_entry_point(base));
    return g;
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

void build_edge_rabitq(const BaseRows& base, const std::string& graph, const std::string& path) {
    EdgeGraph g = read_edge_graph(base, graph);
    symqg::QuantizedGraph qg(g.n, g.degree, g.dim);
    symqg::EdgeRabitq::copy_vectors(qg, g.rows.data());
    std::vector<float>().swap(g.rows);
    // each row's neighbors, encoded against the row's node
#pragma omp parallel for schedule(dynamic, 256)
    for (size_t u = 0; u < g.n; ++u) {
        const uint32_t* row = g.neighbors.data() + u * g.degree;
        std::vector<symqg::Candidate<float>> neighbors;
        neighbors.reserve(g.degree);
        for (size_t j = 0; j < g.degree; ++j) neighbors.emplace_back(row[j], 0.0F);
        symqg::EdgeRabitq::update(qg, static_cast<symqg::PID>(u), neighbors);
    }
    qg.set_ep(static_cast<symqg::PID>(g.entry));
    // entry point, then per row: the vector, packed codes, three factors and the id of every edge; then the rotation
    const size_t padded = size_t{1} << symqg::ceil_log2(g.dim);
    const size_t row = g.dim + padded / 64 * 2 * g.degree + 4 * g.degree;
    save_checked(path, sizeof(symqg::PID) + sizeof(float) * (g.n * row + padded),
                 [&](const char* file) { qg.save_index(file); });
}

void build_edge_pq(const BaseRows& base, const std::string& graph, const std::string& path) {
    check_edge_shape(base.count(), base.dim(), true);
    const EdgeGraph g = read_edge_graph(base, graph);
    symqg::QGEdgePQ pq(g.n, g.degree, g.dim);
    pq.build_from(g.rows.data(), g.neighbors.data(), g.entry);
    // header, 16 centroids of 4 floats per subspace, the rows, then the rotation
    const size_t padded = size_t{1} << symqg::ceil_log2(g.dim);
    const size_t row = (4 * (g.dim + 2 * g.degree) + g.degree * padded / 8 + 63) / 64 * 64;
    save_checked(path, 5 * sizeof(uint64_t) + sizeof(float) * 17 * padded + g.n * row,
                 [&](const char* file) { pq.save_index(file); });
}
