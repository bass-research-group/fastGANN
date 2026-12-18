#pragma once
// The SIFT1M files of the examples and the parameters their index files are built with. A built file's name records its
// parameters (sift/sift.deg32.graph, sift/sift.rabitq4.l2.codebook), so files of different settings sit side by side;
// change a parameter here and both build and search follow it.
#include <fastgann/fastgann.hpp>

#include <cstdint>
#include <fstream>
#include <stdexcept>
#include <string>

namespace sift {

inline const std::string base_path = "sift/sift_base.fvecs";
inline const std::string query_path = "sift/sift_query.fvecs";
inline const std::string truth_path = "sift/sift_groundtruth.ivecs";
inline const std::string csv_path = "sift/sift.csv";

/** @brief The base vectors, read from base_path. */
inline fastgann::Vectors base() {
    fastgann::Vectors base;
    base.path = base_path;
    base.type = fastgann::DataType::Float32;  // Float32 for .fvecs, Uint8 for .bvecs
    return base;
}

/** @brief The graph: SymphonyQG's builder, as for the paper's graphs. */
inline fastgann::GraphParams graph_params() {
    fastgann::GraphParams params;
    params.degree = 32;     // out-degree of each node, a multiple of 32
    params.ef = 400;        // candidates kept per node during graph construction
    params.iterations = 3;  // refinement passes over all nodes, at least 2
    params.threads = 0;     // CPU threads, 0 for all
    return params;
}

/** @brief The codebook of the quantized distances. */
inline fastgann::CodebookParams codebook_params() {
    fastgann::CodebookParams params;
    params.quantizer = fastgann::Quantizer::RaBitQ;  // RaBitQ, TurboQuant (L2 only), PQ or OPQ
    params.bits = 0;        // 0 for auto, or RaBitQ 1, 2, 4, 6 or 8; TurboQuant 2, 4 or 6; PQ and OPQ 4 or 8, required
    params.subspaces = 0;   // PQ and OPQ, required: a multiple of 32 (4 bits) or 16 (8 bits), at most the dimension
    params.metric = fastgann::Metric::L2;            // L2 or InnerProduct
    return params;
}

/** @brief Out-of-core only: the cache rank, the order in which nodes enter the GPU cache. */
inline fastgann::CacheRankParams cache_rank_params() {
    fastgann::CacheRankParams params;
    params.method = fastgann::CacheRankMethod::HopDegreePath;  // HopDegreePath or InDegree
    params.hops = 4;        // nodes within this many hops of the entry rank first
    params.in_degree = 0;   // minimum in-degree that ranks next, 0 for twice the graph degree
    params.path_steps = 2;  // length of the walks counted into each node
    return params;
}

/** @brief The dimension of a .fvecs or .bvecs file: the int32 that starts each row. */
inline size_t file_dim(const std::string& path) {
    std::ifstream file(path, std::ios::binary);
    int32_t dim = 0;
    if (!file.read(reinterpret_cast<char*>(&dim), sizeof(dim)) || dim <= 0) {
        throw std::runtime_error("Cannot read the dimension of " + path);
    }
    return size_t(dim);
}

/** @brief The graph file, named by its degree: sift/sift.deg32.graph. */
inline std::string graph_path() { return "sift/sift.deg" + std::to_string(graph_params().degree) + ".graph"; }

/**
 * @brief The codebook file, named by its quantizer, bits, PQ subspaces and metric: sift/sift.rabitq4.l2.codebook,
 * sift/sift.pq8x32.l2.codebook.
 */
inline std::string codebook_path() {
    const fastgann::CodebookParams params = codebook_params();
    static const char* const names[] = {"rabitq", "turbo", "pq", "opq"};
    const std::string name = names[static_cast<int>(params.quantizer)];
    const bool pq = params.quantizer == fastgann::Quantizer::PQ || params.quantizer == fastgann::Quantizer::OPQ;
    // auto bits are named by the width they pick for this base
    const int bits = params.bits != 0 ? params.bits : fastgann::model_bits(params.quantizer, file_dim(base_path));
    const std::string shape = std::to_string(bits) + (pq ? "x" + std::to_string(params.subspaces) : "");
    const std::string metric = params.metric == fastgann::Metric::L2 ? "l2" : "ip";
    return "sift/sift." + name + shape + "." + metric + ".codebook";
}

/** @brief The cache rank file, named by the degree of the graph it ranks: sift/sift.deg32.hubrank. */
inline std::string cache_rank_path() { return "sift/sift.deg" + std::to_string(graph_params().degree) + ".hubrank"; }

}  // namespace sift
