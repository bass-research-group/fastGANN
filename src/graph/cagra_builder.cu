#include <omp.h>

#include <cstdint>
#include <optional>
#include <raft/core/device_resources.hpp>
#include <raft/core/host_mdarray.hpp>
#include <stdexcept>
#include <vector>

#include "files/graph_file.hpp"
#include "graph/builders.hpp"
#include "neighbors/detail/cagra/graph_core.cuh"
#include "neighbors/nn_descent.cuh"

namespace {

/** @brief What cuVS's cagra::build does when it builds the kNN graph by nearest-neighbor descent: n x degree ids. */
template <typename T>
std::vector<uint32_t> build(const BaseRows& base, const fastgann::GraphParams& params) {
    namespace nn_descent = cuvs::neighbors::nn_descent;
    namespace cagra = cuvs::neighbors::cagra::detail::graph;
    const auto metric = cuvs::distance::DistanceType::L2Expanded;
    const auto n = static_cast<int64_t>(base.count());
    std::vector<T> copy;
    const auto rows = raft::make_host_matrix_view<const T, int64_t>(base.array(copy), n, static_cast<int64_t>(base.dim()));
    const raft::device_resources resources;

    // [1] the kNN graph, each row sorted by distance
    nn_descent::index_params knn_params(static_cast<size_t>(params.intermediate_degree), metric);
    knn_params.return_distances = false;
    auto knn = raft::make_host_matrix<uint32_t, int64_t>(n, params.intermediate_degree);
    nn_descent::index<uint32_t> index(resources, knn.view(), std::nullopt, metric);
    nn_descent::build<T, uint32_t>(resources, knn_params, rows, index);
    cagra::sort_knn_graph(resources, metric, rows, knn.view());

    // [2] pruned to the degree, with reverse edges
    std::vector<uint32_t> graph(static_cast<size_t>(n) * params.degree);
    cagra::optimize(resources, knn.view(), raft::make_host_matrix_view<uint32_t, int64_t>(graph.data(), n, params.degree), false);
    return graph;
}

}  // namespace

void build_cagra(const BaseRows& base, const std::string& path, const fastgann::GraphParams& params, int threads) {
    if (params.degree < 2 || params.degree > MAX_GRAPH_DEGREE) {
        throw std::invalid_argument("CAGRA's graph degree must be 2 to 64, not " + std::to_string(params.degree));
    }
    if (params.intermediate_degree < params.degree || base.count() <= static_cast<size_t>(params.intermediate_degree)) {
        throw std::invalid_argument("CAGRA's intermediate degree must be at least the degree and below the node count, not " +
                                    std::to_string(params.intermediate_degree));
    }
    omp_set_num_threads(threads);
    const std::vector<uint32_t> graph = base.bytes() ? build<uint8_t>(base, params) : build<float>(base, params);
    write_graph(path, static_cast<uint32_t>(base.count()), static_cast<uint32_t>(params.degree),
                [&](uint32_t u) { return graph.data() + u * static_cast<size_t>(params.degree); });
}
