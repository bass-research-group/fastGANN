#pragma once
// Host-side OPQ (non-parametric, Ge et al. 2013): the learned rotation in front of a PQ code, trained as Faiss's
// OPQMatrix trains it. The PQ codebook is then built on the rotated vectors (codebook.cpp); the kernels rotate each
// query before building its table (prepare_query_pq).

#include <cstddef>
#include <vector>

#include "files/vector_file.hpp"

/** @brief Whether this build can train OPQ rotations: it found LAPACK and BLAS (FASTGANN_LAPACK). */
bool opq_available();

/**
 * @brief Train the OPQ rotation for a PQ code of `subspaces` subspaces: R, dim x dim row-major, x' = R x. Faiss's
 * OPQMatrix defaults: a random rotation to start, 50 updates, 40 k-means iterations before the first and 4 (hot started)
 * before each later one, 65,536 raw training vectors, and an 8-bit inner PQ whatever the final code's bits.
 * Throws std::runtime_error when the build has no LAPACK.
 */
std::vector<float> opq_train(const BaseRows& base, int subspaces);

/** @brief out (dim floats) = R x. */
inline void opq_rotate(const float* R, size_t dim, const float* x, float* out) {
    for (size_t j = 0; j < dim; ++j) {
        const float* row = R + j * dim;
        float sum = 0.0f;
        for (size_t k = 0; k < dim; ++k) sum += row[k] * x[k];
        out[j] = sum;
    }
}
