#pragma once
// The visited set of the CPU search, the host counterpart of hash_table.cuh.

#include <algorithm>
#include <bit>
#include <cstddef>
#include <limits>
#include <vector>

/*-------------------------------------------- hash filter --------------------------------------------*/
/**
 * @brief A set of node IDs with open addressing and linear probing, reused across queries.
 *
 * The table starts at the size hint rounded up to a power of two in [128, 65536] and doubles when more than half
 * full. The largest T marks an empty slot and cannot be stored. erase lets per-node search drop a tied node it
 * evicted, so it can be scored again.
 */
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

  /** @brief Empty the set; the table keeps its size for the next query. */
  void clear() {
    std::fill(seen.begin(), seen.end(), empty);
    used = 0;
  }

  /** @brief Whether id is in the set. */
  bool contains(T id) const {
    size_t i = get_hash(id);
    while (seen[i] != empty && seen[i] != id) i = (i + 1) & mask;
    return seen[i] == id;
  }

  /** @brief Insert id; false if it was already there. */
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

  /** @brief Remove id if present, shifting the rest of its probe run back so lookups still find every entry. */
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
