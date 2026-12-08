#pragma once
// The search entry point of a shard, from its raw rows. Host-only.

#include <algorithm>
#include <cfloat>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "common/types.hpp"
#include "files/vector_file.hpp"

/**
 * @brief Search entry point of a shard: the node closest in L2 to the data centroid, for every metric (under inner
 * product the largest dot would favor long vectors, not a central node). Ties go to the lower id.
 *
 * Sums run in double over fixed row chunks, added in chunk order, so the choice does not depend on the thread count;
 * float sums lose enough precision over large bases to pick a different node.
 *
 * @tparam T raw-vector element at the start of each row, float or uint8_t
 * @param first the first row
 * @param stride bytes from one row to the next
 */
template <typename T>
inline INDEX_T compute_entry_point(const void *first, size_t num_points, size_t dim, size_t stride) {
    constexpr size_t CHUNK = size_t(1) << 16;
    const size_t chunks = (num_points + CHUNK - 1) / CHUNK;
    const auto row = [&](size_t i) {
        return reinterpret_cast<const T *>(static_cast<const uint8_t *>(first) + i * stride);
    };
    std::vector<double> partial(chunks * dim, 0.0);
#pragma omp parallel for schedule(static)
    for (int64_t c = 0; c < static_cast<int64_t>(chunks); ++c) {
        double *sum = partial.data() + c * dim;
        const size_t end = std::min(num_points, (c + 1) * CHUNK);
        for (size_t i = c * CHUNK; i < end; ++i) {
            const T *r = row(i);
            for (size_t d = 0; d < dim; ++d) sum[d] += static_cast<double>(r[d]);
        }
    }
    std::vector<double> centroid(dim, 0.0);
    for (size_t c = 0; c < chunks; ++c) {
        for (size_t d = 0; d < dim; ++d) centroid[d] += partial[c * dim + d];
    }
    for (double &value : centroid) value /= static_cast<double>(num_points);

    std::vector<double> best_dist(chunks, DBL_MAX);
    std::vector<INDEX_T> best(chunks, 0);
#pragma omp parallel for schedule(static)
    for (int64_t c = 0; c < static_cast<int64_t>(chunks); ++c) {
        const size_t end = std::min(num_points, (c + 1) * CHUNK);
        for (size_t i = c * CHUNK; i < end; ++i) {
            const T *r = row(i);
            double dist = 0.0;
            for (size_t d = 0; d < dim; ++d) {
                const double diff = static_cast<double>(r[d]) - centroid[d];
                dist += diff * diff;
            }
            if (dist < best_dist[c]) {
                best_dist[c] = dist;
                best[c] = static_cast<INDEX_T>(i);
            }
        }
    }
    size_t win = 0;
    for (size_t c = 1; c < chunks; ++c) {
        if (best_dist[c] < best_dist[win]) win = c;
    }
    return best[win];
}

/** @brief The search entry point of base vectors given by path or host data, computed as a search computes it. */
inline INDEX_T compute_entry_point(const BaseRows& base) {
    return base.bytes() ? compute_entry_point<uint8_t>(base.raw(0), base.count(), base.dim(), base.stride())
                        : compute_entry_point<float>(base.raw(0), base.count(), base.dim(), base.stride());
}
