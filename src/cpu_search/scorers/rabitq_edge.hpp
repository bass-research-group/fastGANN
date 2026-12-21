#pragma once

#include "cpu_search/search.hpp"
#include "distance/distance.hpp"
#include "index/rabitq_edge_index.hpp"

namespace cpu_search {

// Each parent supplies its own estimate of a child. Keep duplicate candidates
// until expansion and use the parent's exact L2 in the FastScan estimate.
class RabitqEdgeScorer {
 public:
  static constexpr bool mark_on_score = false;
  static constexpr bool needs_parent_exact = true;

  explicit RabitqEdgeScorer(const RabitqEdgeIndex& index)
      : qg(index), rotated_query(static_cast<float*>(std::aligned_alloc(64, index.get_padded_dim() * sizeof(float))), std::free),
        quantized_query(index.get_padded_dim()), lut(4 * index.get_padded_dim()),
        raw_buf_32(index.get_degree()), result_f_buf(index.get_degree()) {
    if (!rotated_query) throw std::bad_alloc();
  }

  // SymphonyQG's order: one SIMD accumulator, horizontal sum, then the tail.
  static float exact(const float* row, const float* query, size_t dim) {
    return compute_distance(dim, query, row);
  }

  [[gnu::always_inline]] void prefetch(vidType current, vidType next) const {
    prefetch_edge_rows(qg.get_row(current), qg.get_row(next), qg.get_stride());
  }

  struct Prepared {
    RabitqEdgeScorer& worker;
    RabitqEdgeIndex::QueryFactors qf;

    void scan_all_neighbors(vidType cur_node, float exact_dist, const vidType*, size_t,
                            const uint8_t*, float* appro_dist) const {
      worker.qg.scan_all_neighbors_32(cur_node, exact_dist, appro_dist, qf, worker.raw_buf_32.data(), worker.result_f_buf.data());
    }
  };

  Prepared query_prepare(const float* query) {
    const RabitqEdgeIndex::QueryBuffers query_buffers{rotated_query.get(), quantized_query.data(), lut.data()};
    return {*this, qg.query_prepare(query, query_buffers)};
  }

 private:
  const RabitqEdgeIndex& qg;
  std::unique_ptr<float, decltype(&std::free)> rotated_query{nullptr, std::free};
  std::vector<uint8_t> quantized_query, lut;
  std::vector<uint32_t> raw_buf_32;
  std::vector<float> result_f_buf;
};

// Keep FastScan in its own translation unit so node search retains strict floating-point arithmetic.
void search_rabitq_edge(const RabitqEdgeIndex& index, const SearchInput& input,
                        vidType* ids, float* distances, SearchResult* counts);

}  // namespace cpu_search
