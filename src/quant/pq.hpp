#pragma once
// Host-side product quantization: the k-means codeword trainer and the node encoder. One code per node against the
// global centroid, as the other quantizers; the kernels read it through a per-query lookup table (estimate.cuh).

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

#include "quant/layout.hpp"

/** @brief Training vectors k-means reads per codeword, Faiss's max_points_per_centroid; a smaller base is read whole. */
inline constexpr size_t PQ_TRAIN_PER_WORD = 256;
/** @brief Lloyd iterations of each subspace's k-means. */
inline constexpr int PQ_TRAIN_ITERS = 25;

/** @brief dst (subspaces x pq_width floats) = x - center split into its subspaces, zero padded. */
inline void pq_split(const float* x, const float* center, int dim, int subspaces, float* dst) {
    const int dsub = pq_width(dim, subspaces);
    for (int m = 0; m < subspaces; ++m) {
        const int begin = pq_begin(m, dim, subspaces), end = pq_begin(m + 1, dim, subspaces);
        for (int d = 0; d < dsub; ++d) dst[m * dsub + d] = begin + d < end ? x[begin + d] - center[begin + d] : 0.0f;
    }
}

/** @brief Index of the codeword nearest to the dsub floats x among the 2^bits at words; the lowest index wins ties. */
inline uint8_t pq_nearest(const float* x, const float* words, size_t dsub, int bits, float* best_sq = nullptr) {
    float best = std::numeric_limits<float>::max();
    int at = 0;
    for (int k = 0; k < (1 << bits); ++k) {
        float sq = 0.0f;
        for (size_t d = 0; d < dsub; ++d) sq += (x[d] - words[k * dsub + d]) * (x[d] - words[k * dsub + d]);
        if (sq < best) {
            best = sq;
            at = k;
        }
    }
    if (best_sq) *best_sq = best;
    return static_cast<uint8_t>(at);
}

/**
 * @brief Train one subspace's 2^bits codewords by Lloyd's k-means from distinct random training vectors; an empty
 * cluster restarts beside the largest one.
 * @param train count x dsub training vectors
 * @param words receives 2^bits x dsub floats
 */
inline void pq_train_subspace(const float* train, size_t count, size_t dsub, int bits, uint32_t seed, float* words) {
    const size_t k = size_t(1) << bits;
    std::mt19937 gen(seed);
    std::vector<size_t> order(count);
    for (size_t i = 0; i < count; ++i) order[i] = i;
    for (size_t j = 0; j < k; ++j) {
        if (j < count) std::swap(order[j], order[std::uniform_int_distribution<size_t>(j, count - 1)(gen)]);
        std::memcpy(words + j * dsub, train + order[j % count] * dsub, dsub * sizeof(float));
    }
    std::vector<double> sum(k * dsub);
    std::vector<size_t> size(k);
    for (int iter = 0; iter < PQ_TRAIN_ITERS; ++iter) {
        std::fill(sum.begin(), sum.end(), 0.0);
        std::fill(size.begin(), size.end(), size_t(0));
        for (size_t i = 0; i < count; ++i) {
            const float* x = train + i * dsub;
            const size_t j = pq_nearest(x, words, dsub, bits);
            ++size[j];
            for (size_t d = 0; d < dsub; ++d) sum[j * dsub + d] += x[d];
        }
        for (size_t j = 0; j < k; ++j) {
            for (size_t d = 0; d < dsub && size[j] > 0; ++d)
                words[j * dsub + d] = static_cast<float>(sum[j * dsub + d] / static_cast<double>(size[j]));
        }
        for (size_t j = 0; j < k; ++j) {
            if (size[j] > 0) continue;
            const size_t big = static_cast<size_t>(std::max_element(size.begin(), size.end()) - size.begin());
            for (size_t d = 0; d < dsub; ++d) {
                const float w = words[big * dsub + d];
                words[j * dsub + d] = w + ((d & 1) ? 1e-3f : -1e-3f) * (std::fabs(w) + 1e-3f);
            }
            size[j] = size[big] / 2;
            size[big] -= size[j];
        }
    }
}

/** @brief Largest distance between two of the 2^bits codewords at words, the span pq_prepare bounds a table row with. */
inline float pq_span(const float* words, size_t dsub, int bits) {
    float best = 0.0f;
    for (int i = 0; i < (1 << bits); ++i) {
        for (int j = 0; j < i; ++j) {
            float sq = 0.0f;
            for (size_t d = 0; d < dsub; ++d) {
                const float gap = words[i * dsub + d] - words[j * dsub + d];
                sq += gap * gap;
            }
            best = std::max(best, sq);
        }
    }
    return std::sqrt(best);
}

/**
 * @brief Encode one node into a PQ record: node_words code words holding one codeword index per subspace, low bits
 * first (subspace m at bit m * bits), then {f_add, f_rescale}.
 *
 * With r the node minus the centroid and r' its codewords, the kernel's estimate is f_add + ||q - c||^2 + f_rescale *
 * <q - c, r'> for L2 and f_add - <q, c> + f_rescale * <q, r'> for the negated inner product. The factors make it the
 * plain PQ distance to the reconstruction c + r', as Faiss's IndexPQ computes: f_add = ||r'||^2 and f_rescale = -2
 * for L2, 0 and -1 for inner product.
 *
 * @param resid the node minus the centroid, split by pq_split
 * @param words subspaces x 2^bits x dsub codewords
 */
inline void encode_node_pq(const float* resid, const float* words, int subspaces, int bits, size_t dsub, bool ip,
                           uint32_t* record) {
    const size_t nwords = static_cast<size_t>(node_words(subspaces, bits));
    std::memset(record, 0, nwords * 4);
    uint8_t* bytes = reinterpret_cast<uint8_t*>(record);
    float norm = 0.0f;
    for (int m = 0; m < subspaces; ++m) {
        const float* x = resid + m * dsub;
        const float* table = words + ((static_cast<size_t>(m) * dsub) << bits);
        const uint8_t code = pq_nearest(x, table, dsub, bits);
        const size_t bit = static_cast<size_t>(m) * bits;
        bytes[bit >> 3] = static_cast<uint8_t>(bytes[bit >> 3] | (code << (bit & 7)));
        for (size_t d = 0; d < dsub; ++d) norm += table[code * dsub + d] * table[code * dsub + d];
    }
    const float facts[2] = {ip ? 0.0f : norm, ip ? -1.0f : -2.0f};
    std::memcpy(record + nwords, facts, sizeof(facts));
}
