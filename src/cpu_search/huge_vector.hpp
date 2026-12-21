#pragma once

#include <cstddef>
#include <cstdlib>
#include <limits>
#include <new>
#include <vector>

#include "common/host_memory.hpp"

namespace cpu_search {

// std::vector storage in huge pages (huge_rows).
template <typename T>
struct HugePageAllocator {
  using value_type = T;

  T* allocate(size_t n) {
    if (n > std::numeric_limits<size_t>::max() / sizeof(T)) throw std::bad_array_new_length();
    auto* rows = reinterpret_cast<T*>(huge_rows(n * sizeof(T)));
    if (rows == nullptr) throw std::bad_alloc();
    return rows;
  }
  void deallocate(T* pointer, size_t) noexcept { std::free(pointer); }
  bool operator==(const HugePageAllocator&) const noexcept { return true; }
};

template <typename T>
using HugeVector = std::vector<T, HugePageAllocator<T>>;

}  // namespace cpu_search
