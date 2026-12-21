#pragma once
// The CPU search's beam: a sorted queue of candidates, the host counterpart of beam/sort.cuh.

#include <immintrin.h>

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <type_traits>
#include <vector>

struct Candidate {
  uint32_t id = 0;
  float distance = std::numeric_limits<float>::max();
  Candidate() = default;
  Candidate(uint32_t candidate, float d) : id(candidate), distance(d) {}
};
static_assert(sizeof(Candidate) == 8 && offsetof(Candidate, distance) == 4);

inline constexpr uint32_t kCheckedMask = uint32_t{1} << 31;

// A sorted queue of packed (ID, distance) entries. The high ID bit marks an
// expanded entry, and a new candidate goes before equal distances. The SIMD
// lookup finds that same slot.
template <typename T>
class new_pqueue_t {
  static_assert(std::is_same_v<T, uint32_t>, "Packed queue requires 32-bit unsigned IDs");

 public:
  explicit new_pqueue_t(size_t capacity) : entries(capacity + 1), queue_capacity(capacity) {}

  void clear() {
    queue_size = 0;
    next_idx = 0;
  }

  // Insert unless the distance is beyond the current cutoff.
  // GCC 12 can otherwise leave the SIMD insertion out of line in node search.
  [[gnu::always_inline]] void push(T id, float distance) {
    if (beyond_cutoff(distance)) return;
    insert_at(lower_bound(distance), id, distance);
  }

  T operator[](size_t i) const { return entries[i].id & ~kCheckedMask; }
  float get_dist(size_t i) const { return entries[i].distance; }
  float get_tail_dist() const { return queue_size ? get_dist(queue_size - 1) : std::numeric_limits<float>::max(); }
  size_t get_next_index() const { return next_idx; }
  bool has_unexpanded() const { return next_idx < queue_size; }

  void set_front_expanded() {
    entries[next_idx].id |= kCheckedMask;
    next_idx = first_unchecked(next_idx + 1);
  }

  size_t size() const { return queue_size; }
  bool is_full() const { return queue_size == queue_capacity; }
  bool beyond_cutoff(float distance) const { return queue_capacity == 0 || distance > cutoff(); }
  // The eviction check needs both the original distance and the expansion bit.
  const Candidate& back() const { return entries[queue_size - 1]; }

  float cutoff() const {
    if (queue_capacity == 0) return std::numeric_limits<float>::lowest();
    return is_full() ? entries[queue_size - 1].distance : std::numeric_limits<float>::max();
  }

  const Candidate* begin() const { return entries.data(); }
  const Candidate* end() const { return entries.data() + queue_size; }

 private:
  void insert_at(size_t slot, uint32_t id, float distance) {
    std::memmove(&entries[slot + 1], &entries[slot], (queue_size - slot) * sizeof(Candidate));
    entries[slot] = Candidate(id, distance);
    queue_size += static_cast<size_t>(queue_size < queue_capacity);
    next_idx = slot < next_idx ? slot : next_idx;
  }

  // Narrow the range with three pivots per step, then compare the last eight entries at once (one by one without
  // AVX-512).
  [[gnu::always_inline]] size_t lower_bound(float score) const {
    size_t lo = 0;
    size_t length = queue_size;
    while (length > 8) {
      const auto step = length / 4;
      const unsigned group = unsigned(entries[lo + step - 1].distance < score) +
                             unsigned(entries[lo + 2 * step - 1].distance < score) +
                             unsigned(entries[lo + 3 * step - 1].distance < score);
      lo += group * step;
      length = step + (length % 4) * unsigned(group == 3);
    }
#ifdef __AVX512F__
    const auto valid = static_cast<__mmask8>((1u << length) - 1);
    const auto block = _mm512_maskz_loadu_epi64(valid, entries.data() + lo);
    const auto matches = _mm512_mask_cmp_ps_mask(0xaaaa, _mm512_castsi512_ps(block),
                                                 _mm512_set1_ps(score), _CMP_LT_OQ);
    const auto lanes = static_cast<__mmask8>(_pext_u32(matches, 0xaaaa));
    return lo + std::popcount(static_cast<unsigned>(lanes & valid));
#else
    size_t below = 0;
    for (size_t i = lo; i < lo + length; ++i) below += entries[i].distance < score;
    return lo + below;
#endif
  }

  size_t first_unchecked(size_t start) const {
#ifdef __AVX512F__
    for (; start + 8 <= queue_size; start += 8) {
      const auto block = _mm512_loadu_si512(entries.data() + start);
      const auto passed = _mm512_test_epi64_mask(block, _mm512_set1_epi64(kCheckedMask));
      if (passed != 0xff) return start + std::countr_zero(static_cast<unsigned>(passed) ^ 0xffu);
    }
#endif
    while (start < queue_size && (entries[start].id & kCheckedMask) != 0) ++start;
    return start;
  }

  // The per-worker queues are small and recreated each batch. Reserve huge
  // pages for the index so these allocations scale with the beam size.
  std::vector<Candidate> entries;
  size_t queue_size = 0;
  size_t next_idx = 0;
  size_t queue_capacity = 0;
};
