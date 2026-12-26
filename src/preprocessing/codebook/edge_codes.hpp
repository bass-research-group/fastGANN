#pragma once
// Per-edge codes over a given graph: the files RabitqEdgeIndex and PQEdgeIndex (index/) load, for the CPU search's
// rabitq_edge and pq_edge scorers. Free of the third-party headers they use. Each builder encodes every edge u -> v
// of the graph file against u, stores it with the base vectors and neighbor lists, and writes one index file.
// Host-only.

#include <string>

#include "io/vector_file.hpp"

// Both builders run on the process's OpenMP threads and take at most 2^31 nodes, the CPU search's limit.

/**
 * @brief Throw std::invalid_argument unless per-edge codes take n vectors of dim dimensions: at most 2^31 vectors of
 * 33 to 2048 dimensions, at most 1024 for PQ. build_index checks it before it builds the graph.
 */
void check_edge_shape(size_t n, size_t dim, bool pq);

/**
 * @brief Build SymphonyQG's per-edge 1-bit RaBitQ index over a graph, as its own builder encodes the edges it chose.
 *
 * The entry point is the base vector nearest the centroid (index/entry.hpp). A row's unused slots (0xFFFFFFFF) repeat
 * its last neighbor, since SymphonyQG's rows are full.
 *
 * @param graph graph file in the base's id order, its degree a positive multiple of 32
 * @param path output index file, the format of SymphonyQG's QuantizedGraph::save_index
 * @throws std::invalid_argument when the graph does not match the base or a row has no neighbor, or the base has
 * more than 2^31 nodes or a dimension outside 33 to 2048; std::runtime_error on a file error
 */
void build_edge_rabitq(const BaseRows& base, const std::string& graph, const std::string& path);

/**
 * @brief Build the per-edge 4-bit PQ index (QGEdgePQ, EGPQ) over a graph: the same rows as build_edge_rabitq, then 16
 * centroids per 4 rotated dimensions trained on a sample of edge residuals, and one code and one float per edge.
 *
 * @param graph graph file in the base's id order, its degree a positive multiple of 32
 * @param path output index file, QGEdgePQ::save_index's format
 * @throws std::invalid_argument as build_edge_rabitq, or when the dimension is above 1024; std::runtime_error on a file
 * error
 */
void build_edge_pq(const BaseRows& base, const std::string& graph, const std::string& path);
