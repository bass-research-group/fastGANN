#pragma once

#include <immintrin.h>

#include <algorithm>
#include <array>
#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <utility>

#include "utils.h"
#include "per_node/codes.hpp"

namespace per_node {

// The rotated query quantized to six bits per coordinate (as QuantizationGraph::query_prepare
// does), with the terms that turn a code/query dot product into an estimated squared distance.
class QueryCode {
 public:
  QueryCode(const float* query, const NodeCodes& book) : midpoint_(0.5f * ((1u << book.bits) - 1u)) {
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

}  // namespace per_node
