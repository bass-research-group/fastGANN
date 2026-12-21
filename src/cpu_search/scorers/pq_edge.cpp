// FastScan residual product quantization for SymphonyQG-experiment's EGPQ index.
// Layout and estimates follow QGEdgePQ (78fba17b). Traversal is the common CPU engine.
#include "cpu_search/scorers/pq_edge.hpp"

#include <bit>
#include <cfloat>
#include <cmath>
#include <fstream>
#include <stdexcept>

#include "common/host_memory.hpp"
#include "cpu_search/fastscan_impl.hpp"
#include "cpu_search/utils.h"

namespace cpu_search {

PQGraph::PQGraph(const std::string& path, size_t dimension, size_t neighbors_per_row)
    : dim(dimension), degree(neighbors_per_row), padded(std::bit_ceil(dim)) {
  std::ifstream file(path, std::ios::binary | std::ios::ate);
  const auto size = file.tellg();
  file.seekg(0);
  uint64_t header[5];
  file.read(reinterpret_cast<char*>(header), sizeof(header));
  if (!file || header[0] != 0x51504745 || !header[1] || header[1] > kCheckedMask ||
      header[2] != degree || header[3] != dim || header[4] >= header[1] ||
      padded < 64 || padded > 1024 || degree == 0 || degree % 32 != 0)
    throw std::runtime_error("Invalid or unsupported EGPQ index " + path);
  n = header[1];
  entry = static_cast<vidType>(header[4]);
  stride = (dim + 2 * degree + degree * padded / 32 + 15) & ~size_t{15};
  const size_t prefix = sizeof(header) + 17 * padded * sizeof(float);
  if (size < 0 || size_t(size) < prefix || (size_t(size) - prefix) / n != stride * sizeof(float) ||
      (size_t(size) - prefix) % n != 0)
    throw std::runtime_error("Incorrect EGPQ file size");
  centroids.resize(16 * padded);
  signs.resize(padded);
  file.read(reinterpret_cast<char*>(centroids.data()), centroids.size() * sizeof(float));
  rows.reset(huge_rows(n * stride * sizeof(float)));
  if (!rows) throw std::bad_alloc();
#pragma omp parallel for schedule(static, 1)
  for (size_t i = 0; i < n * stride; i += HUGE_BYTES / sizeof(float)) rows.get()[i] = 0;
  file.read(reinterpret_cast<char*>(rows.get()), n * stride * sizeof(float));
  file.read(reinterpret_cast<char*>(signs.data()), padded * sizeof(float));
  if (!file) throw std::runtime_error("Truncated EGPQ file");
  for (size_t i = 0; i < n; ++i) {
    const auto* ids = get_neighbors(i);
    if (*std::max_element(ids, ids + degree) >= n) throw std::runtime_error("Invalid EGPQ neighbor");
  }
}

void search_pq_edge(const PQGraph& graph, const SearchInput& input, vidType* ids, float* distances, SearchResult* counts) {
  beam_cpu_search<PQEdgeScorer>(graph, input, ids, distances, counts);
}

}  // namespace cpu_search
