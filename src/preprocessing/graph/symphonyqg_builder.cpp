#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include "io/graph_file.hpp"
#include "preprocessing/graph/builders.hpp"
#include "symqglib/qg/qg.hpp"
#include "symqglib/qg/qg_builder.hpp"

void build_symphonyqg(const BaseRows& base, const std::string& path, const fastgann::GraphParams& params, int threads) {
    if (params.degree < 32 || params.degree % 32 != 0) {
        throw std::invalid_argument("SymphonyQG's graph degree must be a positive multiple of 32, not " +
                                    std::to_string(params.degree));
    }
    if (params.iterations < 2) throw std::invalid_argument("Graph iterations must be at least 2");
    const size_t n = base.count();
    const size_t dim = base.dim();
    if (dim < 33 || dim > 2048) {
        throw std::invalid_argument("SymphonyQG builds graphs of 33 to 2048 dimensions, not " + std::to_string(dim));
    }

    // [1] the builder over the base as one n x dim float array (uint8 rows widened); the graph keeps its own copy of the
    // rows, so the array goes once the builder is set up
    symqg::QuantizedGraph graph(n, static_cast<size_t>(params.degree), dim);
    {
        std::vector<float> rows(n * dim);
#pragma omp parallel for schedule(static)
        for (size_t i = 0; i < n; ++i) base.read(i, rows.data() + i * dim);
        symqg::QGBuilder builder(graph, static_cast<uint32_t>(params.ef), rows.data(), static_cast<size_t>(threads));
        std::vector<float>().swap(rows);
        builder.build(static_cast<size_t>(params.iterations));
    }

    // [2] its neighbor lists in node id order
    write_graph(path, static_cast<uint32_t>(n), static_cast<uint32_t>(params.degree),
                [&](uint32_t u) { return graph.neighbors(static_cast<symqg::PID>(u)); });
}
