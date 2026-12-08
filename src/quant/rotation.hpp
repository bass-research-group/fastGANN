#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <random>
#include <stdexcept>
#include <vector>

/*-------------------------------------------- rotation --------------------------------------------*/
/**
 * @brief Orthonormal random rotation of RaBitQ codebooks: sign flip, then a fast Walsh-Hadamard transform. The
 * codebook stores the signs for rotate_vector_gpu, so both must agree on padding and sign placement.
 */
class FhtRotator {
public:
    /** @param paddim transform length, a power of two at least dim; RaBitQ codes pass node_paddim */
    FhtRotator(size_t dim, size_t paddim, uint32_t seed);

    /** @brief Transform length dim rounded up to a power of two. */
    FhtRotator(size_t dim, uint32_t seed);

    /** @brief dst (paddim floats) = src (dim floats) sign flipped, zero padded, FWHT scaled by 1/sqrt(paddim). */
    void rotate(const float* src, float* dst) const {
        for (size_t i = 0; i < rawdim_; ++i) dst[i] = src[i] * sflips_[i];
        for (size_t i = rawdim_; i < paddim_; ++i) dst[i] = 0.0f;

        for (size_t len = 1; len < paddim_; len <<= 1) {
            for (size_t base = 0; base < paddim_; base += (len << 1)) {
                for (size_t j = 0; j < len; ++j) {
                    const float u = dst[base + j];
                    const float v = dst[base + j + len];
                    dst[base + j] = u + v;
                    dst[base + j + len] = u - v;
                }
            }
        }

        const float scale = 1.0f / std::sqrt(static_cast<float>(paddim_));
        for (size_t i = 0; i < paddim_; ++i) dst[i] *= scale;
    }

    /** @brief The paddim signs, each 1 or -1; stored scaled by 1/sqrt(paddim) for rotate_vector_gpu. */
    inline const float* get_flips() const { return sflips_.data(); }

    inline size_t get_paddim() const { return paddim_; }

private:
    size_t rawdim_;
    size_t paddim_;
    std::vector<float> sflips_;
};

inline FhtRotator::FhtRotator(size_t dim, size_t paddim, uint32_t seed) : rawdim_(dim), paddim_(paddim) {
    if (paddim_ < rawdim_ || paddim_ == 0 || (paddim_ & (paddim_ - 1)) != 0)
        throw std::invalid_argument("FhtRotator length must be a power of two at least dim");
    sflips_.resize(paddim_);
    std::mt19937 gen(seed);
    std::uniform_int_distribution<int> coin(0, 1);
    for (size_t i = 0; i < paddim_; ++i) sflips_[i] = coin(gen) ? 1.0f : -1.0f;
}

/** @brief Smallest power of two at least dim, the default FhtRotator length. */
inline size_t fht_length(size_t dim) {
    size_t len = 1;
    while (len < dim) len <<= 1;
    return len;
}

inline FhtRotator::FhtRotator(size_t dim, uint32_t seed) : FhtRotator(dim, fht_length(dim), seed) {}

/**
 * @brief Haar-random rotation y = Pi x of TurboQuant (arXiv 2504.19874, Section 3.1) over x zero padded to paddim
 * (power of two). Row j of Pi is column j of the Q factor of an i.i.d. N(0, 1) paddim x paddim matrix with a positive
 * R diagonal, cut to the raw_dim entries a padded vector meets, at matrix[j * raw_dim]. GPU side: rotate_haar_gpu.
 */
class HaarRotator {
public:
    HaarRotator(size_t dim, uint32_t seed);

    /** @brief dst (paddim floats) = Pi src (dim floats, zero padded). */
    void rotate(const float* src, float* dst) const;

    /** @brief Write the get_words rows of sqrt(paddim) Pi for rotate_haar_gpu, the unnormalized FWHT's scale. */
    void store(float* packed) const;

    inline size_t get_paddim() const { return paddim_; }

    /** @brief Floats written by store. */
    static inline size_t get_words(size_t dim, size_t paddim) { return paddim * dim; }

private:
    size_t rawdim_;
    size_t paddim_;
    std::vector<float> matrix_;
};

inline HaarRotator::HaarRotator(size_t dim, uint32_t seed) : rawdim_(dim), paddim_(fht_length(dim)) {
    const size_t n = paddim_;
    std::mt19937 gen(seed);
    std::normal_distribution<double> gauss(0.0, 1.0);
    std::vector<double> basis(n * n);
    for (double& x : basis) x = gauss(gen);

    // QR by modified Gram-Schmidt over the columns at basis[i * n], each projected out twice; the positive column
    // norms are R's diagonal, so Q is Haar distributed
    for (size_t i = 0; i < n; ++i) {
        double* col = basis.data() + i * n;
        for (int pass = 0; pass < 2; ++pass) {
            for (size_t p = 0; p < i; ++p) {
                const double* prev = basis.data() + p * n;
                double dot = 0.0;
                for (size_t k = 0; k < n; ++k) dot += prev[k] * col[k];
                for (size_t k = 0; k < n; ++k) col[k] -= dot * prev[k];
            }
        }
        double norm = 0.0;
        for (size_t k = 0; k < n; ++k) norm += col[k] * col[k];
        norm = std::sqrt(norm);
        for (size_t k = 0; k < n; ++k) col[k] /= norm;
    }

    matrix_.resize(n * rawdim_);
    for (size_t j = 0; j < n; ++j)
        for (size_t k = 0; k < rawdim_; ++k) matrix_[j * rawdim_ + k] = static_cast<float>(basis[j * n + k]);
}

inline void HaarRotator::rotate(const float* src, float* dst) const {
    for (size_t j = 0; j < paddim_; ++j) {
        const float* row = matrix_.data() + j * rawdim_;
        double acc = 0.0;
        for (size_t k = 0; k < rawdim_; ++k) acc += static_cast<double>(row[k]) * src[k];
        dst[j] = static_cast<float>(acc);
    }
}

inline void HaarRotator::store(float* packed) const {
    const float lift = std::sqrt(static_cast<float>(paddim_));
    for (size_t i = 0; i < matrix_.size(); ++i) packed[i] = matrix_[i] * lift;
}
