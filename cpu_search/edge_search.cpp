#include "edge_scorer.hpp"

namespace cpu_search {

void run_symqg_parallel(const QuantizationGraph& index, const SearchInput& input,
                        vidType* ids, float* distances, SearchResult* counts) {
  beam_cpu_search<EdgeScorer>(index, input, ids, distances, counts);
}

}  // namespace cpu_search
