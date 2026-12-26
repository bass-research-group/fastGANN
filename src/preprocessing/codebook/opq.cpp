// OPQ rotation training (opq.hpp). Each update alternates k-means codewords per subspace on the rotated training
// vectors with the rotation that best maps the vectors onto their reconstructions: R = U V^T from the SVD of Y^T X
// (orthogonal Procrustes). The matrix products and the SVD use Eigen, from the SymphonyQG submodule.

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
#include "symqglib/third/Eigen/Dense"

namespace {

constexpr size_t OPQ_TRAIN = 65536;  // training vectors, Faiss's max_train_points
constexpr int OPQ_UPDATES = 50;      // rotation updates, Faiss's niter
constexpr int OPQ_FIRST_ITERS = 40;  // k-means iterations before the first update, Faiss's niter_pq_0
constexpr int OPQ_ITERS = 4;         // k-means iterations before each later update, Faiss's niter_pq
constexpr int OPQ_WORDS = 256;       // codewords per subspace of the inner PQ: 8 bits, as Faiss leaves opq.pq unset
constexpr uint64_t OPQ_SEED = 7;

using RowF = Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
using RowD = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

/** @brief The rotation nearest to A (dim x dim, row-major): U V^T for A = U S V^T. */
std::vector<float> polar(const std::vector<double>& A, int dim) {
    const Eigen::BDCSVD<Eigen::MatrixXd> svd(Eigen::Map<const RowD>(A.data(), dim, dim),
                                             Eigen::ComputeFullU | Eigen::ComputeFullV);
    if (svd.info() != Eigen::Success) throw std::runtime_error("OPQ: the SVD did not converge");
    std::vector<float> R(size_t(dim) * dim);
    Eigen::Map<RowF>(R.data(), dim, dim) = (svd.matrixU() * svd.matrixV().transpose()).cast<float>();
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

}  // namespace

std::vector<float> opq_train(const BaseRows& base, int subspaces) {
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
        const Eigen::Map<const RowF> x(X.data(), count, dim);
        Eigen::Map<RowF>(XR.data(), count, dim).noalias() = x * Eigen::Map<const RowF>(R.data(), dim, dim).transpose();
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
        Eigen::Map<RowF>(A.data(), dim, dim).noalias() = Eigen::Map<const RowF>(Y.data(), count, dim).transpose() * x;
        R = polar(std::vector<double>(A.begin(), A.end()), dim);
    }
    if (energy > 0.0)
        log_info("OPQ: rotation trained on %zu vectors, inner PQ relative distortion %.5f\n", count, err / energy);
    else
        log_info("OPQ: rotation trained on %zu vectors, constant data (relative distortion undefined)\n", count);
    return R;
}
