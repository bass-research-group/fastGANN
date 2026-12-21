#pragma once
// Host allocations in huge pages for the index rows and the CPU search's node arrays. Host-only.

#include <cstddef>
#include <cstdlib>
#include <limits>
#include <new>
#include <vector>

#include <sys/mman.h>

/** @brief Alignment and granule of a transparent huge page. */
static constexpr size_t HUGE_BYTES = size_t(2) << 20;

/** @brief Allocate huge-page-aligned host rows, advised as huge pages before first touch; null on failure. */
static inline float* huge_rows(size_t bytes) {
    const size_t size = (bytes + HUGE_BYTES - 1) & ~(HUGE_BYTES - 1);
    void* rows = aligned_alloc(HUGE_BYTES, size);
    if (rows != nullptr) madvise(rows, size, MADV_HUGEPAGE);
    return static_cast<float*>(rows);
}

/** @brief std::vector allocator whose storage comes from huge_rows. */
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

/** @brief A std::vector in huge pages, as the CPU search keeps its node arrays. */
template <typename T>
using HugeVector = std::vector<T, HugePageAllocator<T>>;
