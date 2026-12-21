// The per-edge PQ scorer: estimates neighbor distances with FastScan over a PQEdgeIndex. The traversal is the shared
// beam search of search.hpp.
#include "cpu_search/scorers/pq_edge.hpp"

namespace cpu_search {

void search_pq_edge(const PQEdgeIndex& graph, const SearchInput& input, vidType* ids, float* distances, SearchResult* counts) {
  beam_cpu_search<PQEdgeScorer>(graph, input, ids, distances, counts);
}

}  // namespace cpu_search
