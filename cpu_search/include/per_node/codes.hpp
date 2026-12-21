#pragma once
// One RaBitQ code per node (not per edge), read from an FGNODE01 version 2 codebook
// (src/io/codebook_file.hpp; written by tools/build_codebook).

#include <array>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "huge_vector.hpp"
#include "io/codebook_file.hpp"
#include "quant/layout.hpp"

namespace per_node {

inline constexpr size_t kMaxPaddedDim = 4096;

struct alignas(64) CodeLine {
  std::array<uint8_t, 64> bytes;
};
static_assert(sizeof(CodeLine) == 64);

// Per-node estimator terms: the score is add + scale * (dot - midpoint * sum(query)) after
// folding scaled_sum = scale * (sum(code) - midpoint * padded_dim) into the query bias.
struct Factors {
  float add;
  float scale;
  float scaled_sum;
};

// Codes of every node (lines 64-byte lines each) and their factors, in two arrays.
class NodeCodes {
 public:
  unsigned bits = 0;
  size_t dim = 0;
  size_t padded_dim = 0;
  size_t lines = 0;
  std::vector<float> signs, centroid;  // FWHT signs scaled by 1/sqrt(padded_dim); rotated centroid

  bool empty() const { return factors_.empty(); }
  const CodeLine* code(uint32_t id) const { return code_lines_.data() + size_t(id) * lines; }
  const Factors& factor(uint32_t id) const { return factors_[id]; }

  // Load an L2 RaBitQ codebook of n nodes of base_dim; its code must fill whole 64-byte lines.
  void load(const char* path, size_t n, size_t base_dim) {
    std::ifstream book(path, std::ios::binary);
    std::array<char, 8> magic;
    std::array<uint32_t, 5> head;  // version, n, dim, bits, metric
    uint64_t seed;
    std::array<uint32_t, 2> rotation;  // rotation tag, code dimension
    read(book, magic.data(), magic.size());
    read(book, head.data(), head.size());
    read(book, &seed, 1);
    read(book, rotation.data(), rotation.size());
    bits = head[3];
    dim = base_dim;
    padded_dim = rotation[1];
    if (std::string_view(magic.data(), magic.size()) != "FGNODE01" || head[0] != 2 || head[1] != n ||
        head[2] != base_dim || head[4] != 0 || rotation[0] != NODE_ROT_FWHT || (bits != 1 && bits != 2 && bits != 4) ||
        padded_dim != size_t(node_paddim(int(base_dim), int(bits))) || bits * padded_dim % 512 != 0 ||
        padded_dim > kMaxPaddedDim)
      throw std::runtime_error("Unsupported per-node RaBitQ codebook " + std::string(path));
    lines = bits * padded_dim / 512;
    signs.resize(padded_dim);
    centroid.resize(padded_dim);
    read(book, signs.data(), signs.size());
    read(book, centroid.data(), centroid.size());

    const auto code_mask = (1u << bits) - 1;
    std::array<int, 256> byte_sum{};
    for (unsigned value = 0; value < byte_sum.size(); ++value)
      for (unsigned shift = 0; shift < 8; shift += bits) byte_sum[value] += (value >> shift) & code_mask;
    const float midpoint_sum = 0.5f * code_mask * padded_dim;
    code_lines_.resize(n * lines);
    factors_.resize(n);
    for (size_t node = 0; node < n; ++node) {
      auto* code_lines = code_lines_.data() + node * lines;
      read(book, code_lines, lines);
      std::array<float, node_factors()> factor;
      read(book, factor.data(), factor.size());
      int code_sum = 0;
      for (size_t line = 0; line < lines; ++line)
        for (uint8_t byte : code_lines[line].bytes) code_sum += byte_sum[byte];
      factors_[node] = {factor[0], factor[1], factor[1] * (float(code_sum) - midpoint_sum)};
    }
    if (book.peek() != EOF) throw std::runtime_error("Unexpected codebook tail " + std::string(path));
  }

 private:
  template <typename T>
  static void read(std::istream& input, T* data, size_t count) {
    if (!input.read(reinterpret_cast<char*>(data), count * sizeof(T)))
      throw std::runtime_error("Truncated per-node codebook");
  }

  cpu_search::HugeVector<CodeLine> code_lines_;
  cpu_search::HugeVector<Factors> factors_;
};

}  // namespace per_node
