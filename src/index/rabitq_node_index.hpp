#pragma once
// RabitqNodeIndex: the per-node RaBitQ codes of the CPU search, read from a codebook file (io/codebook_file.hpp,
// written by build_codebook) into huge pages.

#include <array>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "common/host_memory.hpp"
#include "io/codebook_file.hpp"
#include "quant/layout.hpp"

inline constexpr size_t kMaxPaddedDim = 4096;

// Why the CPU search cannot take per-node codes of `bits` bits for `dim` dimensions, or empty when it can: each code
// fills whole 64-byte lines, which build_index checks before it builds and load before it reads.
inline std::string node_lines_problem(size_t dim, unsigned bits) {
  const size_t padded = node_paddim(int(dim), int(bits));
  if (padded > kMaxPaddedDim)
    return "The CPU search takes at most " + std::to_string(kMaxPaddedDim) + " dimensions, not " + std::to_string(dim);
  if (bits * padded % 512 == 0) return "";
  return "The CPU search needs each code to fill whole 64-byte lines: 4-bit codes need more than 64 dimensions, 2-bit "
         "more than 128 and 1-bit more than 256, not " + std::to_string(bits) + "-bit codes of " + std::to_string(dim) +
         " dimensions";
}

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

// RabitqNodeIndex: codes of every node (lines 64-byte lines each) and their factors, in two arrays.
class RabitqNodeIndex {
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
    if (!book) throw std::runtime_error("Cannot open per-node codebook " + std::string(path));
    const NodeHeader head = read_node_header(book, path);
    bits = head.bits;
    dim = base_dim;
    padded_dim = head.cdim;
    if (head.version != 2 || head.n != n || head.dim != base_dim || head.metric != 0 ||
        head.rotation != NODE_ROT_FWHT || (bits != 1 && bits != 2 && bits != 4) ||
        padded_dim != size_t(node_paddim(int(base_dim), int(bits))))
      throw std::runtime_error("Unsupported per-node RaBitQ codebook " + std::string(path));
    if (const std::string problem = node_lines_problem(base_dim, bits); !problem.empty())
      throw std::invalid_argument(problem);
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

  HugeVector<CodeLine> code_lines_;
  HugeVector<Factors> factors_;
};
