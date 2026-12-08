#pragma once
// Host allocations for the index rows. Host-only.

#include <cstddef>
#include <cstdlib>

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
