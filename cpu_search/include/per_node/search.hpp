#pragma once

#include <search.hpp>
#include "per_node/codes.hpp"
#include "per_node/distance.hpp"
#include "per_node/query.hpp"

namespace per_node {

using cpu_search::SearchInput;

// A node has the same score from every parent. Mark it at scoring time and
// overlap the parent's vector load with the VNNI dots for its unseen children.
template <unsigned Bits>
struct NodeScorer {
  static constexpr bool mark_on_score = true;
  static constexpr bool needs_parent_exact = false;

  const NodeCodes& codes;

  static float exact(const float* row, const float* query, size_t dim) {
    return euclidean_sqr(row, query, dim);
  }

  // GCC 12 can discard this prefetch-only call before it inlines the scorer.
  [[gnu::always_inline]] void prefetch(vidType id) const {
    cpu_search::prefetch_range(codes.code(id), codes.lines * sizeof(CodeLine));
    cpu_search::prefetch_range(&codes.factor(id), sizeof(Factors));
  }

  struct Prepared {
    const NodeCodes& codes;
    QueryCode query;
    VnniDot<Bits> dot;

    Prepared(const NodeCodes& book, const float* row) : codes(book), query(row, book), dot(query.codes(), book.lines) {}

    void scan_all_neighbors(vidType, float, const vidType* neighbors, size_t degree,
                            const uint8_t* admissible, float* appro_dist) const {
      for (size_t j = 0; j < degree; ++j) {
        if (!admissible[j]) continue;
        const auto id = neighbors[j];
        appro_dist[j] = std::max(0.0f, query.score_from_dot(dot(codes.code(id)), codes.factor(id)));
      }
    }
  };

  Prepared query_prepare(const float* row) const {
    return Prepared(codes, row);
  }
};

// Estimate-based node search omits work counters in the timed path.
inline void run_node_rabitq(const NodeCodes& codes, const SearchInput& in, vidType* ids, float* distances, cpu_search::SearchResult* counts) {
  if (in.pruning != cpu_search::Pruning::estimate) {
    if (codes.bits != 4) throw std::invalid_argument("Q-prune requires 4-bit node codes");
    return cpu_search::beam_cpu_search<NodeScorer<4>>(codes, in, ids, distances, counts);
  }
  switch (codes.bits) {
    case 1: return cpu_search::beam_cpu_search<NodeScorer<1>>(codes, in, ids, distances);
    case 2: return cpu_search::beam_cpu_search<NodeScorer<2>>(codes, in, ids, distances);
    case 4: return cpu_search::beam_cpu_search<NodeScorer<4>>(codes, in, ids, distances);
  }
  throw std::invalid_argument("Per-node codes must have 1, 2 or 4 bits");
}

}  // namespace per_node
