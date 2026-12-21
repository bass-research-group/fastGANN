#include "cpu_search/scorers/rabitq_edge.hpp"

namespace cpu_search {

void search_rabitq_edge(const QuantizationGraph& index, const SearchInput& input,
                        vidType* ids, float* distances, SearchResult* counts) {
  beam_cpu_search<RabitqEdgeScorer>(index, input, ids, distances, counts);
}

}  // namespace cpu_search
