// OPQ rotation training (opq.hpp). Each update alternates k-means codewords per subspace on the rotated training
// vectors with the rotation that best maps the vectors onto their reconstructions: R = U V^T from the SVD of Y^T X
// (orthogonal Procrustes). Needs LAPACK (dgesvd) and BLAS (sgemm); without them opq_train throws.

#include "preprocessing/codebook/opq.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

#include "common/log.hpp"
#include "quant/layout.hpp"

#ifdef FASTGANN_LAPACK
extern "C" void dgesvd_(const char* jobu, const char* jobvt, const int* m, const int* n, double* a, const int* lda,
                        double* s, double* u, const int* ldu, double* vt, const int* ldvt, double* work,
                        const int* lwork, int* info);
extern "C" void sgemm_(const char* transa, const char* transb, const int* m, const int* n, const int* k,
                       const float* alpha, const float* a, const int* lda, const float* b, const int* ldb,
                       const float* beta, float* c, const int* ldc);
#endif

namespace {

constexpr size_t OPQ_TRAIN = 65536;  // training vectors, Faiss's max_train_points
constexpr int OPQ_UPDATES = 50;      // rotation updates, Faiss's niter
constexpr int OPQ_FIRST_ITERS = 40;  // k-means iterations before the first update, Faiss's niter_pq_0
constexpr int OPQ_ITERS = 4;         // k-means iterations before each later update, Faiss's niter_pq
constexpr int OPQ_WORDS = 256;       // codewords per subspace of the inner PQ: 8 bits, as Faiss leaves opq.pq unset
constexpr uint64_t OPQ_SEED = 7;

#ifdef FASTGANN_LAPACK
/** @brief Row-major C (m x n) = op(A) op(B), through column-major sgemm on the transposes. */
void gemm(bool ta, bool tb, int m, int n, int k, const float* a, int lda, const float* b, int ldb, float* c, int ldc) {
    const float one = 1.0f, zero = 0.0f;
    const char na = ta ? 'T' : 'N', nb = tb ? 'T' : 'N';
    sgemm_(&nb, &na, &n, &m, &k, &one, b, &ldb, a, &lda, &zero, c, &ldc);
}

/** @brief The rotation nearest to A (dim x dim, row-major): U V^T for A = U S V^T. */
std::vector<float> polar(const std::vector<double>& A, int dim) {
    // LAPACK reads A^T = V S U^T, so its U' = V and VT' = U^T; P = U' VT' = V U^T = R^T, read back row-major as R
    std::vector<double> a(A), s(dim), u(size_t(dim) * dim), vt(size_t(dim) * dim);
    int lwork = -1, info = 0;
    double query = 0.0;
    dgesvd_("A", "A", &dim, &dim, a.data(), &dim, s.data(), u.data(), &dim, vt.data(), &dim, &query, &lwork, &info);
    if (info != 0 || !(query >= 1.0)) throw std::runtime_error("OPQ: the SVD workspace query failed");
    lwork = static_cast<int>(query);
    std::vector<double> work(static_cast<size_t>(lwork));
    dgesvd_("A", "A", &dim, &dim, a.data(), &dim, s.data(), u.data(), &dim, vt.data(), &dim, work.data(), &lwork, &info);
    if (info != 0) throw std::runtime_error("OPQ: the SVD did not converge");
    std::vector<float> R(size_t(dim) * dim);
#pragma omp parallel for
    for (int j = 0; j < dim; ++j) {
        for (int i = 0; i < dim; ++i) {
            double p = 0.0;
            for (int k = 0; k < dim; ++k) p += u[i + size_t(k) * dim] * vt[k + size_t(j) * dim];
            R[size_t(j) * dim + i] = static_cast<float>(p);
        }
    }
    // a broken LAPACK can return info 0 and garbage: R must be finite and orthogonal, R R^T = I
    double worst = 0.0;
#pragma omp parallel for reduction(max : worst)
    for (int i = 0; i < dim; ++i) {
        for (int j = 0; j < dim; ++j) {
            double p = 0.0;
            for (int k = 0; k < dim; ++k) p += double(R[size_t(i) * dim + k]) * R[size_t(j) * dim + k];
            const double e = std::fabs(p - (i == j ? 1.0 : 0.0));
            worst = std::isfinite(e) ? std::max(worst, e) : HUGE_VAL;
        }
    }
    if (!(worst < 1e-3)) throw std::runtime_error("OPQ: the rotation is not orthogonal (a broken LAPACK or BLAS?)");
    return R;
}

/**
 * @brief One subspace's k-means on columns [begin, begin + w) of the rows x (stride dim), hot started from words
 * (K x w); the last pass only assigns, into code. An empty cluster restarts beside the largest one.
 */
void kmeans(const float* x, size_t n, int dim, int begin, int w, int iters, float* words, uint16_t* code) {
    std::vector<double> sum(size_t(OPQ_WORDS) * w);
    std::vector<size_t> size(OPQ_WORDS);
    for (int it = 0; it <= iters; ++it) {
#pragma omp parallel for schedule(static)
        for (int64_t i = 0; i < static_cast<int64_t>(n); ++i) {
            const float* p = x + size_t(i) * dim + begin;
            float best = std::numeric_limits<float>::max();
            int at = 0;
            for (int k = 0; k < OPQ_WORDS; ++k) {
                float d2 = 0.0f;
                for (int d = 0; d < w; ++d) d2 += (p[d] - words[k * w + d]) * (p[d] - words[k * w + d]);
                if (d2 < best) {
                    best = d2;
                    at = k;
                }
            }
            code[i] = static_cast<uint16_t>(at);
        }
        if (it == iters) break;
        std::fill(sum.begin(), sum.end(), 0.0);
        std::fill(size.begin(), size.end(), size_t(0));
        for (size_t i = 0; i < n; ++i) {
            ++size[code[i]];
            for (int d = 0; d < w; ++d) sum[size_t(code[i]) * w + d] += x[i * dim + begin + d];
        }
        for (int k = 0; k < OPQ_WORDS; ++k) {
            if (size[k] > 0) {
                for (int d = 0; d < w; ++d) words[k * w + d] = static_cast<float>(sum[size_t(k) * w + d] / double(size[k]));
            } else {
                const int big = static_cast<int>(std::max_element(size.begin(), size.end()) - size.begin());
                for (int d = 0; d < w; ++d) words[k * w + d] = words[big * w + d] * (1.0f + ((d & 1) ? 1e-3f : -1e-3f)) + 1e-6f;
            }
        }
    }
}
#endif

}  // namespace

bool opq_available() {
#ifdef FASTGANN_LAPACK
    return true;
#else
    return false;
#endif
}

std::vector<float> opq_train(const BaseRows& base, int subspaces) {
#ifndef FASTGANN_LAPACK
    (void)base;
    (void)subspaces;
    throw std::runtime_error("OPQ codebooks need LAPACK and BLAS, which this build did not find");
#else
    const size_t n = base.count();
    const int dim = static_cast<int>(base.dim());

    // [1] a random rotation to start: the polar factor of a Gaussian matrix
    std::mt19937_64 gen(OPQ_SEED);
    std::normal_distribution<double> normal;
    std::vector<double> G(size_t(dim) * dim);
    for (double& g : G) g = normal(gen);
    std::vector<float> R = polar(G, dim);

    // [2] the training vectors, raw as OPQMatrix takes them; the centered energy only scales the logged distortion
    const size_t count = std::min(n, OPQ_TRAIN);
    std::vector<size_t> order(n);
    for (size_t i = 0; i < n; ++i) order[i] = i;
    for (size_t i = 0; i < count; ++i) std::swap(order[i], order[std::uniform_int_distribution<size_t>(i, n - 1)(gen)]);
    std::vector<float> X(count * dim), XR(count * dim), Y(count * dim);
#pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < static_cast<int64_t>(count); ++i) base.read(order[i], X.data() + size_t(i) * dim);
    std::vector<double> mean(dim, 0.0);
    for (size_t i = 0; i < count; ++i)
        for (int d = 0; d < dim; ++d) mean[d] += X[i * dim + d] / double(count);
    double energy = 0.0;
    for (size_t i = 0; i < count; ++i)
        for (int d = 0; d < dim; ++d) energy += (X[i * dim + d] - mean[d]) * (X[i * dim + d] - mean[d]);

    // [3] alternate the inner PQ and the rotation
    std::vector<std::vector<float>> words(subspaces);
    std::vector<uint16_t> code(size_t(subspaces) * count);
    std::vector<float> A(size_t(dim) * dim);
    double err = 0.0;
    for (int update = 0; update <= OPQ_UPDATES; ++update) {
        gemm(false, true, int(count), dim, dim, X.data(), dim, R.data(), dim, XR.data(), dim);
        err = 0.0;
        for (int m = 0; m < subspaces; ++m) {
            const int begin = pq_begin(m, dim, subspaces), w = pq_begin(m + 1, dim, subspaces) - begin;
            if (words[m].empty()) {  // the first OPQ_WORDS training vectors, a random sample, cycling when fewer
                words[m].resize(size_t(OPQ_WORDS) * w);
                for (int k = 0; k < OPQ_WORDS; ++k)
                    std::memcpy(&words[m][size_t(k) * w], &XR[size_t(k) % count * dim + begin], sizeof(float) * w);
            }
            uint16_t* c = &code[size_t(m) * count];
            kmeans(XR.data(), count, dim, begin, w, update == 0 ? OPQ_FIRST_ITERS : OPQ_ITERS, words[m].data(), c);
            for (size_t i = 0; i < count; ++i) {
                for (int d = 0; d < w; ++d) {
                    Y[i * dim + begin + d] = words[m][size_t(c[i]) * w + d];
                    const double e = XR[i * dim + begin + d] - Y[i * dim + begin + d];
                    err += e * e;
                }
            }
        }
        if (update == OPQ_UPDATES) break;
        gemm(true, false, dim, dim, int(count), Y.data(), dim, X.data(), dim, A.data(), dim);  // A = Y^T X
        R = polar(std::vector<double>(A.begin(), A.end()), dim);
    }
    if (energy > 0.0)
        log_info("OPQ: rotation trained on %zu vectors, inner PQ relative distortion %.5f\n", count, err / energy);
    else
        log_info("OPQ: rotation trained on %zu vectors, constant data (relative distortion undefined)\n", count);
    return R;
#endif
}
