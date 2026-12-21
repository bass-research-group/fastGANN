#pragma once

#include <cstdint>
#include <cstdlib>
#include <memory>
#include <string>
#include <vector>

#include <cmath>

#include "cpu_search/search.hpp"
#include "distance/distance.hpp"
#include "index/pq_edge_index.hpp"
#include "quant/fastscan_impl.hpp"
#include "quant/rotate_query.hpp"

namespace cpu_search {

struct PQEdgeScorer {
  static constexpr bool mark_on_score = false;
  static constexpr bool needs_parent_exact = true;

  const PQEdgeIndex& graph;
  std::unique_ptr<float, decltype(&std::free)> rotated;
  std::vector<float> table;
  std::vector<uint8_t> lut;

  explicit PQEdgeScorer(const PQEdgeIndex& index)
      : graph(index), rotated(static_cast<float*>(std::aligned_alloc(64, graph.padded * sizeof(float))), std::free),
        table(4 * graph.padded), lut(table.size()) {
    if (!rotated) throw std::bad_alloc();
  }

  static float exact(const float* row, const float* query, size_t dim) {
    return compute_distance(dim, query, row);
  }

  [[gnu::always_inline]] void prefetch(vidType current, vidType next) const {
    prefetch_edge_rows(graph.get_row(current), graph.get_row(next), graph.stride);
  }

  struct Prepared {
    const PQEdgeScorer& scorer;
    float scale, offset, norm;

    void scan_all_neighbors(vidType cur_node, float exact_dist, const vidType*, size_t degree,
                            const uint8_t*, float* appro_dist) const {
      scan_codes(scorer.graph.codes(cur_node), scorer.graph.bias(cur_node), degree, exact_dist, appro_dist);
    }

    void scan_codes(const uint8_t* codes, const float* bias, size_t degree, float exact_dist, float* appro_dist) const {
      const auto& g = scorer.graph;
      const float base = exact_dist + offset - norm;
      alignas(64) uint16_t sums[32];
      for (size_t b = 0; b < degree; b += 32) {
        accumulate_impl(g.padded, codes + b * g.padded / 8, scorer.lut.data(), sums);
        for (size_t j = 0; j < 32; ++j) appro_dist[b + j] = base + scale * sums[j] + bias[b + j];
      }
    }
  };

  Prepared query_prepare(const float* query) {
    float* qr = rotated.get();
    rotate_vector(query, qr, graph.signs.data(), graph.dim, graph.padded);
    float norm = 0;
    for (size_t i = 0; i < graph.padded; ++i) norm += qr[i] * qr[i];
    float offset = 0, range = 0;
    for (size_t m = 0; m < graph.padded / 4; ++m) {
      float* row = table.data() + 16 * m;
      float low = FLT_MAX;
      for (size_t k = 0; k < 16; ++k) {
        const float* center = graph.centroids.data() + m * 64 + 4 * k;
        float d = 0;
        for (size_t i = 0; i < 4; ++i) {
          const float delta = qr[4 * m + i] - center[i];
          d += delta * delta;
        }
        row[k] = d;
        low = std::min(low, d);
      }
      offset += low;
      for (size_t k = 0; k < 16; ++k) {
        row[k] -= low;
        range = std::max(range, row[k]);
      }
    }
    // At most 256 subspaces, so the sum of the byte lookups fits in uint16.
    const float scale = range > 0 ? range / 255.0f : 1.0f;
    for (size_t i = 0; i < lut.size(); ++i) lut[i] = static_cast<uint8_t>(std::lrintf(table[i] / scale));
    return {*this, scale, offset, norm};
  }
};

void search_pq_edge(const PQEdgeIndex& graph, const SearchInput& input, vidType* ids, float* distances, SearchResult* counts);

}  // namespace cpu_search
