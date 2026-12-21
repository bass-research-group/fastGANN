#pragma once

#include <immintrin.h>
#include <omp.h>

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cfloat>
#include <stdexcept>
#include <type_traits>
#include <vector>

#include "utils.h"
#include "pqueue.hpp"
#include "hash_filter.hpp"

namespace cpu_search {

struct SearchInput {
  const float* base;     // n rows of dim floats
  size_t n;
  size_t dim;
  const vidType* edges;  // n rows of degree neighbor IDs
  size_t degree;
  const float* query_vectors;
  size_t n_query;
  vidType entry_point;
  size_t K;
  size_t beam_size;
  // Strides in elements. Separate files default to contiguous rows.
  size_t base_stride = dim;
  size_t edge_stride = degree;

  const float* get_row(vidType node) const { return base + size_t(node) * base_stride; }
  const vidType* get_neighbors(vidType node) const { return edges + size_t(node) * edge_stride; }
};

// Prefetch every 64-byte line of [address, address + bytes).
[[gnu::always_inline]] inline void prefetch_range(const void* address, size_t bytes) {
  const auto start = reinterpret_cast<uintptr_t>(address);
  for (auto line = start & ~uintptr_t{63}; line < start + bytes; line += 64)
    __builtin_prefetch(reinterpret_cast<const void*>(line));
}

// Start reading the next candidate's head. In a wide row, start a sequential
// stream at each remaining page-sized interval of the current candidate too.
[[gnu::always_inline]] inline void prefetch_edge_rows(const float* current, const float* next, size_t stride) {
  const size_t bytes = stride * sizeof(float);
  prefetch_range(next, std::min(size_t{2048}, bytes));
  for (size_t i = 4096; i < bytes; i += 4096)
    prefetch_range(current + i / sizeof(float), std::min(bytes - i, size_t{512}));
}

// BSC beam_cpu_rabitq generalized to one traversal for all neighbor codes.
// Edge estimates depend on the parent, so only expanded IDs enter the filter.
// Node estimates are reusable and enter the filter when first scored.
// Each query writes straight into its own row of all_results.
template <typename Scorer, typename Index, typename Counts = std::nullptr_t>
void beam_cpu_search(const Index& index, const SearchInput& in, vidType* all_results,
                     float* distances, Counts counts = nullptr) {
  constexpr bool track = !std::is_same_v<Counts, std::nullptr_t>;
  if (in.n > kCheckedMask) throw std::invalid_argument("Node IDs must fit in 31 bits");
  if (in.K == 0 || in.K > in.n) throw std::invalid_argument("K must be in [1, n]");
  if (in.beam_size < in.K) throw std::invalid_argument("Beam must be at least K");
  if (in.entry_point >= in.n) throw std::invalid_argument("Entry point is out of range");

  const size_t vector_bytes = in.dim * sizeof(float);
  const size_t edge_bytes = in.degree * sizeof(vidType);

#pragma omp parallel
  {
    Scorer scorer{index};
    new_pqueue_t<vidType> frontier(in.beam_size), result_pool(in.K);
    const size_t budget = Scorer::mark_on_score ? in.degree : 4;
    hash_filter<vidType> visited(std::min(in.n, in.beam_size * budget));
    std::vector<float> appro_dist(in.degree);
    std::vector<uint8_t> admissible(in.degree);

#pragma omp for schedule(dynamic, 1)
    for (int64_t q = 0; q < int64_t(in.n_query); ++q) {
      SearchResult result;
      const float* d_query = in.query_vectors + size_t(q) * in.dim;
      const auto compute_exact_l2 = [&](vidType id) { return scorer.exact(in.get_row(id), d_query, in.dim); };
      const auto qf = scorer.query_prepare(d_query);
      frontier.clear();
      result_pool.clear();
      visited.clear();
      frontier.push(in.entry_point, FLT_MAX);
      if constexpr (Scorer::mark_on_score) visited.add(in.entry_point);

      while (frontier.has_unexpanded()) {
        const size_t idx = frontier.get_next_index();
        const vidType cur_node = frontier[idx];
        frontier.set_front_expanded();
        if constexpr (track) ++result.iters;
        if constexpr (!Scorer::mark_on_score) {
          if (visited.contains(cur_node)) continue;
        }
        if constexpr (track) ++result.dist_cmps;
        if constexpr (!Scorer::needs_parent_exact) prefetch_range(in.get_row(cur_node), vector_bytes);
        if (frontier.has_unexpanded()) {
          const vidType next_node = frontier[frontier.get_next_index()];
          if constexpr (Scorer::needs_parent_exact) scorer.prefetch(cur_node, next_node);
          else prefetch_range(in.get_neighbors(next_node), edge_bytes);
        }

        float exact_dist = 0;
        if constexpr (Scorer::needs_parent_exact) exact_dist = compute_exact_l2(cur_node);
        const vidType* neighbors = in.get_neighbors(cur_node);
        if constexpr (Scorer::mark_on_score) {
          for (size_t j = 0; j < in.degree; ++j) {
            admissible[j] = visited.add(neighbors[j]);
            if (admissible[j]) scorer.prefetch(neighbors[j]);
          }
        }
        qf.scan_all_neighbors(cur_node, exact_dist, neighbors, in.degree, admissible.data(), appro_dist.data());

        // Test sixteen scores at once. Visit surviving lanes in neighbor order
        // and recheck the cutoff because each insertion can tighten it.
        if constexpr (!Scorer::mark_on_score) {
          for (size_t offset = 0; offset < in.degree; offset += 16) {
            const size_t left = std::min(size_t{16}, in.degree - offset);
            const auto live = static_cast<__mmask16>((1u << left) - 1);
            const auto d = _mm512_maskz_loadu_ps(live, appro_dist.data() + offset);
            const auto limit = _mm512_set1_ps(frontier.cutoff());
            unsigned mask = _mm512_mask_cmp_ps_mask(live, d, limit, _CMP_NGT_UQ);
            while (mask) {
              const size_t j = offset + std::countr_zero(mask);
              mask &= mask - 1;
              if (!frontier.beyond_cutoff(appro_dist[j]) && !visited.contains(neighbors[j]))
                frontier.push(neighbors[j], appro_dist[j]);
            }
          }
        } else {
          // A tied eviction can make a later copy eligible again.
          for (size_t j = 0; j < in.degree; ++j) {
            if (!admissible[j] || frontier.beyond_cutoff(appro_dist[j])) continue;
            const bool full = frontier.is_full();
            const auto tail = frontier.back();
            frontier.push(neighbors[j], appro_dist[j]);
            if (full && (tail.id & kCheckedMask) == 0 && tail.distance == frontier.cutoff()) {
              visited.erase(tail.id);
              const auto* end = neighbors + in.degree;
              const auto* later = std::find(neighbors + j + 1, end, tail.id);
              if (later != end) {
                appro_dist[later - neighbors] = tail.distance;
                admissible[later - neighbors] = 1;
                visited.add(tail.id);
              }
            }
          }
        }
        if constexpr (!Scorer::mark_on_score) visited.add(cur_node);
        if constexpr (!Scorer::needs_parent_exact) exact_dist = compute_exact_l2(cur_node);
        result_pool.push(cur_node, exact_dist);
      }

      // When fewer than k nodes were expanded, add their unexpanded neighbors by exact distance.
      if (!result_pool.is_full()) {
        // The unfilled result buffer contains every expanded vertex. Reuse the
        // visited set, dropping nodes that were only estimated in node mode.
        if constexpr (Scorer::mark_on_score) {
          visited.clear();
          for (const auto& candidate : result_pool) visited.add(candidate.id);
        }
        const std::vector<Candidate> scanned(result_pool.begin(), result_pool.end());
        const auto add_exact = [&](vidType id) {
          if (!visited.add(id)) return;
          if constexpr (track) ++result.extra_dist_cmps;
          result_pool.push(id, compute_exact_l2(id));
        };
        const auto refill_row = [&](vidType id) {
          const vidType* row = in.get_neighbors(id);
          for (size_t j = 0; j < in.degree; ++j) add_exact(row[j]);
        };
        for (const auto& candidate : scanned) {
          refill_row(candidate.id);
          if (result_pool.is_full()) break;
        }
        // SymphonyQG's unused result slots are zero, so its last refill row is node 0.
        // A disconnected graph may still need more distinct IDs to return k results.
        if (!result_pool.is_full()) refill_row(0);
        for (vidType id = 0; !result_pool.is_full() && id < in.n; ++id) add_exact(id);
      }

      if constexpr (track) {
        result.dist_est = result.dist_cmps * in.degree;
        counts[q] = result;
      }
      size_t found = 0;
      for (const auto& candidate : result_pool) {
        all_results[q * in.K + found] = candidate.id;
        distances[q * in.K + found] = candidate.distance;
        ++found;
      }
    }
  }
}

}  // namespace cpu_search
