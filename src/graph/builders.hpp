#pragma once
// The graph builders behind build_graph, free of the third-party headers each one uses. Every builder checks its
// degree, builds from the base vectors and writes a graph file (files/graph_file.hpp). Host-only.

#include <string>

#include "fastgann/fastgann.hpp"
#include "files/vector_file.hpp"

/**
 * @brief Build SymphonyQG's graph on the CPU.
 * @param path output graph file
 * @param params degree, ef and iterations
 * @param threads OpenMP threads, left set
 * @throws std::invalid_argument when params or the base's dimension are out of range
 */
void build_symphonyqg(const BaseRows& base, const std::string& path, const fastgann::GraphParams& params, int threads);

/**
 * @brief Build a Vamana graph on the CPU with DiskANN; compiled with FASTGANN_DISKANN.
 * @param path output graph file; DiskANN saves its own format to a temporary file next to it
 * @param params degree (DiskANN's R), ef (its L) and alpha, which build_graph checks
 * @param threads OpenMP threads, left set
 * @throws std::invalid_argument when params are out of range, std::exception when DiskANN fails
 */
void build_diskann(const BaseRows& base, const std::string& path, const fastgann::GraphParams& params, int threads);

/**
 * @brief Build a CAGRA graph on the current GPU with cuVS; compiled with FASTGANN_CAGRA.
 * @param path output graph file
 * @param params degree and intermediate_degree
 * @param threads OpenMP threads of cuVS's host steps, left set
 * @throws std::invalid_argument when params are out of range, std::exception when cuVS fails, e.g. out of GPU memory
 */
void build_cagra(const BaseRows& base, const std::string& path, const fastgann::GraphParams& params, int threads);
