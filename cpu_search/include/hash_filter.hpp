#pragma once

#include <algorithm>
#include <bit>
#include <cstddef>
#include <limits>
#include <vector>

namespace cpu_search {

// BSC hash_filter with linear probing instead of a separate overflow set.
// Backward-shift deletion lets node search reconsider an evicted tie.
template <typename T>
class hash_filter {
  static constexpr T empty = std::numeric_limits<T>::max();
  std::vector<T> seen;
  size_t mask;
  size_t used = 0;

  size_t get_hash(T id) const { return (id ^ (id >> 16)) & mask; }

  [[gnu::noinline]] void grow() {
    std::vector<T> old(seen.size() * 2, empty);
    seen.swap(old);
    mask = seen.size() - 1;
    used = 0;
    for (const auto id : old) if (id != empty) add(id);
  }

 public:
  explicit hash_filter(size_t hint)
      : seen(std::bit_ceil(std::clamp(hint, size_t{128}, size_t{65536})), empty), mask(seen.size() - 1) {}

  void clear() {
    std::fill(seen.begin(), seen.end(), empty);
    used = 0;
  }

  bool contains(T id) const {
    size_t i = get_hash(id);
    while (seen[i] != empty && seen[i] != id) i = (i + 1) & mask;
    return seen[i] == id;
  }

  bool add(T id) {
    size_t i = get_hash(id);
    while (seen[i] != empty) {
      if (seen[i] == id) return false;
      i = (i + 1) & mask;
    }
    seen[i] = id;
    if (++used > seen.size() / 2) grow();
    return true;
  }

  void erase(T id) {
    size_t i = get_hash(id);
    while (seen[i] != id) {
      if (seen[i] == empty) return;
      i = (i + 1) & mask;
    }
    --used;
    for (size_t j = (i + 1) & mask; seen[j] != empty; j = (j + 1) & mask) {
      const auto h = get_hash(seen[j]);
      if (((i - h) & mask) < ((j - h) & mask)) {
        seen[i] = seen[j];
        i = j;
      }
    }
    seen[i] = empty;
  }
};

}  // namespace cpu_search
