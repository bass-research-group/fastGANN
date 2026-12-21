#pragma once
// PQEdgeIndex: the per-edge PQ index of the CPU search, the EGPQ file QGEdgePQ writes
// (preprocessing/codebook/qg_edgepq.hpp), loaded whole into huge pages.

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <string>
#include <vector>

// EGPQ (QGEdgePQ): base vector | neighbor IDs | packed residuals | edge biases.
// Each 4-bit ID selects one centroid in a 4-dimensional rotated subspace.
class PQEdgeIndex {
 public:
  PQEdgeIndex(const std::string& path, size_t dim, size_t degree);
  const float* get_row(size_t id) const { return rows.get() + id * stride; }
  const uint32_t* get_neighbors(size_t id) const { return reinterpret_cast<const uint32_t*>(get_row(id) + dim); }
  const uint8_t* codes(size_t id) const { return reinterpret_cast<const uint8_t*>(get_neighbors(id) + degree); }
  const float* bias(size_t id) const { return get_row(id) + dim + degree + degree * padded / 32; }

  size_t n, dim, degree, padded, stride;
  uint32_t entry;
  std::vector<float> centroids, signs;

 private:
  std::unique_ptr<float, decltype(&std::free)> rows{nullptr, std::free};
};
