#pragma once
// The per-node RaBitQ scorer: one code per node (not per edge), from a RabitqNodeIndex, dotted with the query by VNNI.

#include <immintrin.h>

#include <algorithm>
#include <array>
#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "common/host_memory.hpp"
#include "cpu_search/search.hpp"
#include "index/rabitq_node_index.hpp"
#include "quant/rotate_query.hpp"

namespace cpu_search {

// Squared L2 in a fixed summation order: four accumulators over 64-float blocks, then 16-float steps, then a
// masked tail.
inline float euclidean_sqr(const float* a, const float* b, size_t dim) {
#if !defined(__CUDACC__) && defined(__AVX512F__)
  auto step = [&](__m512 sum, size_t at) {
    const __m512 d = _mm512_sub_ps(_mm512_loadu_ps(a + at), _mm512_loadu_ps(b + at));
    return _mm512_fmadd_ps(d, d, sum);
  };
  __m512 s0 = _mm512_setzero_ps(), s1 = s0, s2 = s0, s3 = s0;
  size_t i = 0;
  for (; dim - i >= 64; i += 64) {
    s0 = step(s0, i);
    s1 = step(s1, i + 16);
    s2 = step(s2, i + 32);
    s3 = step(s3, i + 48);
  }
  __m512 sum = _mm512_add_ps(_mm512_add_ps(s0, s1), _mm512_add_ps(s2, s3));
  for (; dim - i >= 16; i += 16) sum = step(sum, i);
  if (i < dim) {
    const auto mask = static_cast<__mmask16>((1U << (dim - i)) - 1);
    const __m512 d = _mm512_sub_ps(_mm512_maskz_loadu_ps(mask, a + i), _mm512_maskz_loadu_ps(mask, b + i));
    sum = _mm512_fmadd_ps(d, d, sum);
  }
  return _mm512_reduce_add_ps(sum);
#else
  float sum = 0;
  for (size_t i = 0; i < dim; ++i) sum += (a[i] - b[i]) * (a[i] - b[i]);
  return sum;
#endif
}

// The rotated query quantized to six bits per coordinate (as RabitqEdgeIndex::query_prepare
// does), with the terms that turn a code/query dot product into an estimated squared distance.
class QueryCode {
 public:
  QueryCode(const float* query, const RabitqNodeIndex& book) : midpoint_(0.5f * ((1u << book.bits) - 1u)) {
    const size_t pad = book.padded_dim;
    alignas(64) std::array<float, kMaxPaddedDim> rotated;
    rotate_vector(query, rotated.data(), book.signs.data(), book.dim, pad);
    float upper = -FLT_MAX;
    lower_ = FLT_MAX;
    for (size_t i = 0; i < pad; ++i) {
      const float delta = rotated[i] - book.centroid[i];
      centroid_distance_ += delta * delta;
      lower_ = std::min(lower_, rotated[i]);
      upper = std::max(upper, rotated[i]);
    }
    width_ = (upper - lower_) * (1.0f / float((1 << QG_BQUERY) - 1));
    const float inverse = width_ == 0.0f ? 0.0f : 1.0f / width_;
    for (size_t i = 0; i < pad; ++i) {
      const float scaled = (rotated[i] - lower_) * inverse;
      const auto value = uint8_t(std::lround(scaled + 0.5f));
      codes_[i] = value;
      sum_ += value;
    }
  }

  const uint8_t* codes() const { return codes_.data(); }

  float score_from_dot(uint32_t dot, const Factors& node) const {
    const float centered = float(dot) - midpoint_ * float(sum_);
    const float bias = std::fma(node.scaled_sum, lower_, node.add + centroid_distance_);
    return bias + (node.scale * width_) * centered;
  }

 private:
  alignas(64) std::array<uint8_t, kMaxPaddedDim> codes_;
  float width_ = 0;
  float lower_ = 0;
  float centroid_distance_ = 0;
  float midpoint_;
  int32_t sum_ = 0;
};

// Dot product of Bits-bit node codes with the query bytes by VNNI: each 64-byte code line
// holds 8 / Bits coordinates per byte, matched with as many transposed query planes.
template <unsigned Bits>
class VnniDot {
 public:
  VnniDot(const uint8_t* query, size_t lines) : lines_(lines) {
    alignas(64) std::array<uint8_t, 64> transposed;
    for (size_t line = 0; line < lines; ++line) {
      for (size_t slot = 0; slot < kSlots; ++slot) {
        for (size_t byte = 0; byte < transposed.size(); ++byte)
          transposed[byte] = query[(line * 64 + byte) * kSlots + slot];
        planes_[line * kSlots + slot] = _mm512_load_si512(transposed.data());
      }
    }
  }

  uint32_t operator()(const CodeLine* lines) const {
    // Issue every line load before the arithmetic, so a node's cache misses overlap.
    __m512i code[kMaxLines];
    for (size_t line = 0; line < lines_; ++line) {
      code[line] = _mm512_load_si512(lines[line].bytes.data());
      asm volatile("" : : "v"(code[line]));
    }
    auto accum = _mm512_setzero_si512();
    for (size_t line = 0; line < lines_; ++line)
      accum = _mm512_add_epi32(accum, dot_line(code[line], planes_ + line * kSlots, std::make_index_sequence<kSlots>{}));
    return _mm512_reduce_add_epi32(accum);
  }

 private:
  static constexpr size_t kSlots = 8 / Bits;
  static constexpr size_t kMaxLines = Bits * kMaxPaddedDim / 512;

  template <size_t... Slot>
  static __m512i dot_line(__m512i code, const __m512i* q, std::index_sequence<Slot...>) {
    const auto mask = _mm512_set1_epi8((1u << Bits) - 1u);
    auto accum = _mm512_setzero_si512();
    ((accum = _mm512_dpbusd_epi32(accum, _mm512_and_si512(_mm512_srli_epi16(code, Bits * Slot), mask), q[Slot])), ...);
    return accum;
  }

  size_t lines_;
  __m512i planes_[kMaxPaddedDim / 64];
};

// A node has the same score from every parent. Mark it at scoring time and
// overlap the parent's vector load with the VNNI dots for its unseen children.
template <unsigned Bits>
struct RabitqNodeScorer {
  static constexpr bool mark_on_score = true;
  static constexpr bool needs_parent_exact = false;

  const RabitqNodeIndex& codes;

  static float exact(const float* row, const float* query, size_t dim) {
    return euclidean_sqr(row, query, dim);
  }

  // GCC 12 can discard this prefetch-only call before it inlines the scorer.
  [[gnu::always_inline]] void prefetch(vidType id) const {
    prefetch_range(codes.code(id), codes.lines * sizeof(CodeLine));
    prefetch_range(&codes.factor(id), sizeof(Factors));
  }

  struct Prepared {
    const RabitqNodeIndex& codes;
    QueryCode query;
    VnniDot<Bits> dot;

    Prepared(const RabitqNodeIndex& book, const float* row) : codes(book), query(row, book), dot(query.codes(), book.lines) {}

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
void search_rabitq_node(const RabitqNodeIndex& codes, const SearchInput& in, vidType* ids, float* distances, SearchResult* counts);

}  // namespace cpu_search
