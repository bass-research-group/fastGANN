#include "cpu_search/scorers/rabitq_node.hpp"

namespace cpu_search {

void search_rabitq_node(const RabitqNodeIndex& codes, const SearchInput& in, vidType* ids, float* distances, SearchResult* counts) {
  const bool track = in.pruning != Pruning::estimate;
  switch (codes.bits) {
    case 1: return track ? beam_cpu_search<RabitqNodeScorer<1>>(codes, in, ids, distances, counts)
                         : beam_cpu_search<RabitqNodeScorer<1>>(codes, in, ids, distances);
    case 2: return track ? beam_cpu_search<RabitqNodeScorer<2>>(codes, in, ids, distances, counts)
                         : beam_cpu_search<RabitqNodeScorer<2>>(codes, in, ids, distances);
    case 4: return track ? beam_cpu_search<RabitqNodeScorer<4>>(codes, in, ids, distances, counts)
                         : beam_cpu_search<RabitqNodeScorer<4>>(codes, in, ids, distances);
  }
  throw std::invalid_argument("Per-node codes must have 1, 2 or 4 bits");
}

}  // namespace cpu_search
