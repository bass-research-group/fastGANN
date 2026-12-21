// Codebook construction: the RaBitQ, TurboQuant, PQ and OPQ encoders over base vectors, the qbit model, and the params check
// shared by build_codebook (api/build.cpp) and GpuIndex::load (api/index.cu).

#include "preprocessing/codebook/codebook.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "common/log.hpp"
#include "io/codebook_file.hpp"
#include "io/vector_file.hpp"
#include "preprocessing/codebook/opq.hpp"
#include "preprocessing/codebook/pq.hpp"
#include "preprocessing/codebook/rabitq.hpp"
#include "preprocessing/codebook/rotation.hpp"
#include "preprocessing/codebook/turboquant.hpp"
#include "quant/layout.hpp"

namespace fastgann {
namespace {

/** @brief The global centroid in double, summed row after row as the paper's codebooks were. */
std::vector<float> centroid_of(const BaseRows& base) {
    const size_t n = base.count(), dim = base.dim();
    std::vector<double> sum(dim, 0.0);
    std::vector<float> row(dim);
    for (size_t i = 0; i < n; ++i) {
        base.read(i, row.data());
        for (size_t k = 0; k < dim; ++k) sum[k] += row[k];
    }
    std::vector<float> centroid(dim);
    for (size_t k = 0; k < dim; ++k) centroid[k] = static_cast<float>(sum[k] / static_cast<double>(n));
    return centroid;
}

/**
 * @brief A RaBitQ codebook image: every node encoded against the global centroid (encode_node_rbq) after the FWHT
 * over node_paddim with sign flips from seed 0, the rotation the search kernels apply to queries.
 */
std::vector<char> rbq_image(const BaseRows& base, int bits, bool ip) {
    const size_t n = base.count(), dim = base.dim();
    const size_t cdim = static_cast<size_t>(node_paddim(static_cast<int>(dim), bits));
    const size_t words = static_cast<size_t>(node_words(static_cast<int>(cdim), bits) + node_factors());
    const std::vector<float> centroid = centroid_of(base);
    std::vector<float> rotc(cdim), rotation(cdim);
    constexpr uint32_t seed = 0;
    const FhtRotator fht(dim, cdim, seed);
    const float scale = 1.0f / std::sqrt(static_cast<float>(cdim));
    for (size_t j = 0; j < cdim; ++j) rotation[j] = fht.get_flips()[j] * scale;
    fht.rotate(centroid.data(), rotc.data());
    const double t = rabitq_shared_scale(cdim, bits);

    size_t at = 0;
    std::vector<char> image = node_image(static_cast<uint32_t>(n), static_cast<uint32_t>(dim),
                                                            static_cast<uint32_t>(bits), ip ? 1u : 0u, seed, rotation,
                                                            rotc, at);
    uint32_t* records = reinterpret_cast<uint32_t*>(image.data() + at);
#pragma omp parallel
    {
        std::vector<float> x(dim), rotx(cdim), resid(cdim);
        std::vector<uint8_t> codes(cdim);
#pragma omp for schedule(static)
        for (int64_t i = 0; i < static_cast<int64_t>(n); ++i) {
            base.read(static_cast<size_t>(i), x.data());
            fht.rotate(x.data(), rotx.data());
            encode_node_rbq(cdim, bits, t, ip, rotc.data(), rotx.data(), resid.data(), codes.data(),
                            records + static_cast<size_t>(i) * words);
        }
    }
    return image;
}

/**
 * @brief An MSE-only TurboQuant codebook image: every node encoded once against the global centroid
 * (encode_node_tbm) after a Haar rotation from seed 1, with the Lloyd-Max levels of the padded dimension.
 */
std::vector<char> tbm_image(const BaseRows& base, int bits, bool ip) {
    constexpr uint32_t seed = 1;
    BuildSpec spec;
    spec.num_nodes = base.count();
    spec.raw_dim = base.dim();
    spec.code_bits = bits;
    const HaarRotator haar(spec.raw_dim, seed);
    spec.paddim = haar.get_paddim();
    const size_t words = static_cast<size_t>(node_words(static_cast<int>(spec.paddim), bits) + node_factors());
    const std::vector<float> centroid = centroid_of(base);
    std::vector<float> rotc(spec.paddim);
    haar.rotate(centroid.data(), rotc.data());
    const std::vector<float> levels = turbo_levels(spec.paddim, bits);

    // the file holds the levels normalized to [0, 1] and the Haar rows
    const float crange = levels.back() - levels.front();
    std::vector<float> lut_levels(levels.size());
    for (size_t k = 0; k < levels.size(); ++k) lut_levels[k] = (levels[k] - levels.front()) / crange;
    std::vector<float> rotation(HaarRotator::get_words(spec.raw_dim, spec.paddim));
    haar.store(rotation.data());
    size_t at = 0;
    std::vector<char> image = node_image(
        static_cast<uint32_t>(spec.num_nodes), static_cast<uint32_t>(spec.raw_dim), static_cast<uint32_t>(bits),
        ip ? 1u : 0u, seed, rotation, centroid, at, QUANT_TBM, lut_levels);
    float* records = reinterpret_cast<float*>(image.data() + at);
#pragma omp parallel
    {
        std::vector<float> x(spec.raw_dim), rotx(spec.paddim);
        std::vector<uint8_t> codes(spec.paddim);
#pragma omp for schedule(static)
        for (int64_t u = 0; u < static_cast<int64_t>(spec.num_nodes); ++u) {
            base.read(static_cast<size_t>(u), x.data());
            haar.rotate(x.data(), rotx.data());
            encode_node_tbm(spec, ip, rotc.data(), rotx.data(), levels, codes.data(),
                            records + static_cast<size_t>(u) * words);
        }
    }
    return image;
}

/**
 * @brief A PQ codebook image: codewords trained per subspace on distinct random nodes (seed 0) less the global centroid,
 * then every node encoded with them (encode_node_pq). OPQ (a non-empty R, x' = R x) does the same on the rotated
 * nodes and stores R after the codewords, with the rotated centroid.
 */
std::vector<char> pq_image(const BaseRows& base, int bits, int subspaces, bool ip, const std::vector<float>& R = {}) {
    constexpr uint32_t seed = 0;
    const size_t n = base.count();
    const int dim = static_cast<int>(base.dim());
    const size_t dsub = static_cast<size_t>(pq_width(dim, subspaces)), width = subspaces * dsub;
    const size_t words = static_cast<size_t>(node_words(subspaces, bits) + node_factors());
    const bool opq = !R.empty();
    // node i, rotated for OPQ; raw is scratch of dim floats
    const auto read = [&](size_t i, float* x, float* raw) {
        if (!opq) return base.read(i, x);
        base.read(i, raw);
        opq_rotate(R.data(), size_t(dim), raw, x);
    };
    std::vector<float> centroid = centroid_of(base);
    if (opq) {
        const std::vector<float> raw = centroid;
        opq_rotate(R.data(), size_t(dim), raw.data(), centroid.data());
    }

    // [1] the training nodes, split into subspaces
    const size_t count = std::min(n, PQ_TRAIN_PER_WORD << bits);
    std::vector<size_t> order(n);
    std::iota(order.begin(), order.end(), size_t(0));
    std::mt19937_64 gen(seed);
    for (size_t i = 0; i < count; ++i) std::swap(order[i], order[std::uniform_int_distribution<size_t>(i, n - 1)(gen)]);
    std::vector<float> train(count * width);
#pragma omp parallel
    {
        std::vector<float> x(dim), raw(dim);
#pragma omp for schedule(static)
        for (int64_t i = 0; i < static_cast<int64_t>(count); ++i) {
            read(order[i], x.data(), raw.data());
            pq_split(x.data(), centroid.data(), dim, subspaces, train.data() + i * width);
        }
    }

    // [2] each subspace's codewords and their span
    std::vector<float> codewords(pq_words_size(dim, subspaces, bits)), spans(subspaces);
#pragma omp parallel
    {
        std::vector<float> part(count * dsub);
#pragma omp for schedule(dynamic)
        for (int m = 0; m < subspaces; ++m) {
            for (size_t i = 0; i < count; ++i) std::copy_n(train.data() + i * width + m * dsub, dsub, part.data() + i * dsub);
            float* const own = codewords.data() + ((m * dsub) << bits);
            pq_train_subspace(part.data(), count, dsub, bits, static_cast<uint32_t>(m), own);
            spans[m] = pq_span(own, dsub, bits);
        }
    }

    // [3] the file takes the codewords dimension first, then OPQ's R, then the records
    const size_t count_words = size_t(1) << bits;
    std::vector<float> tables(codewords.size());
    for (size_t i = 0; i < codewords.size(); ++i) {
        const size_t d = i % dsub, k = i / dsub % count_words, m = i / dsub / count_words;
        tables[(m * dsub + d) * count_words + k] = codewords[i];
    }
    tables.insert(tables.end(), R.begin(), R.end());
    size_t at = 0;
    std::vector<char> image = node_image(static_cast<uint32_t>(n), static_cast<uint32_t>(dim), static_cast<uint32_t>(bits),
                                         ip ? 1u : 0u, seed, tables, centroid, at, QUANT_PQ, spans, opq);
    uint32_t* records = reinterpret_cast<uint32_t*>(image.data() + at);
#pragma omp parallel
    {
        std::vector<float> x(dim), raw(dim), resid(width);
#pragma omp for schedule(static)
        for (int64_t i = 0; i < static_cast<int64_t>(n); ++i) {
            read(static_cast<size_t>(i), x.data(), raw.data());
            pq_split(x.data(), centroid.data(), dim, subspaces, resid.data());
            encode_node_pq(resid.data(), codewords.data(), subspaces, bits, dsub, ip, records + static_cast<size_t>(i) * words);
        }
    }
    return image;
}

const char* quantizer_name(Quantizer quantizer) {
    return quantizer == Quantizer::TurboQuant ? "TurboQuant"
           : quantizer == Quantizer::PQ       ? "PQ"
           : quantizer == Quantizer::OPQ      ? "OPQ"
                                              : "RaBitQ";
}

}  // namespace

int model_bits(Quantizer quantizer, size_t dim) {
    if (quantizer == Quantizer::TurboQuant) return 4;
    if (quantizer == Quantizer::PQ || quantizer == Quantizer::OPQ) {
        throw std::invalid_argument("PQ and OPQ codebooks have no model bits: give bits and subspaces");
    }
    return dim < 207 ? 4 : dim < 827 ? 2 : 1;
}

CodebookParams resolve_codebook(CodebookParams params, size_t dim) {
    const bool turbo = params.quantizer == Quantizer::TurboQuant;
    const bool pq = params.quantizer == Quantizer::PQ || params.quantizer == Quantizer::OPQ;
    if (!turbo && !pq && params.quantizer != Quantizer::RaBitQ) throw std::invalid_argument("Unknown codebook quantizer");
    if (params.metric != Metric::L2 && params.metric != Metric::InnerProduct) {
        throw std::invalid_argument("Unknown codebook metric");
    }
    if (pq && (params.bits == 0 || params.subspaces == 0)) {
        throw std::invalid_argument("PQ and OPQ codebooks need their shape: bits (4 or 8) and subspaces");
    }
    if (params.bits == 0) params.bits = model_bits(params.quantizer, dim);
    if (!node_valid(turbo ? QUANT_TBM : pq ? QUANT_PQ : QUANT_RBQ, params.bits)) {
        throw std::invalid_argument(turbo ? "TurboQuant codebooks take 2, 4 or 6 bits"
                                    : pq  ? "PQ and OPQ codebooks take 4 or 8 bits"
                                          : "RaBitQ codebooks take 1, 2, 4, 6 or 8 bits");
    }
    if (!pq && params.subspaces != 0) throw std::invalid_argument("Only PQ and OPQ codebooks take subspaces");
    if (pq) {
        const int chunk = pq_chunk(params.bits);
        if (dim > INT32_MAX || !pq_shape_valid(static_cast<int>(dim), params.subspaces, params.bits)) {
            throw std::invalid_argument("PQ and OPQ codebooks of " + std::to_string(params.bits) + " bits take a multiple of " +
                                        std::to_string(chunk) + " subspaces, at most the dimension");
        }
    }
    if (params.quantizer == Quantizer::OPQ && !opq_available()) {
        throw std::invalid_argument("OPQ codebooks need LAPACK and BLAS, which this build did not find");
    }
    if (turbo && fht_length(dim) < 128) {
        throw std::invalid_argument("TurboQuant codebooks need a padded dimension of at least 128");
    }
    return params;
}

std::vector<char> codebook_image(const Vectors& vectors, const CodebookParams& requested) {
    const auto start = std::chrono::steady_clock::now();
    const BaseRows base(vectors);
    // Float rows are checked as Index::load checks them: one NaN or infinity spoils the centroid and every code.
    auto check_finite = [&]<typename T>() {
        auto finite = [&](size_t i, size_t j) {
            const T x = reinterpret_cast<const T*>(base.raw(i))[j];
            if constexpr (std::is_same_v<T, __half>) return std::isfinite(__half2float(x));
            else return std::isfinite(x);
        };
        size_t bad = base.count();
#pragma omp parallel for reduction(min : bad)
        for (size_t i = 0; i < base.count(); ++i)
            for (size_t j = 0; j < base.dim(); ++j)
                if (!finite(i, j)) bad = std::min(bad, i);
        if (bad == base.count()) return;
        size_t col = 0;
        while (finite(bad, col)) ++col;
        throw std::invalid_argument("Expected a finite value at row " + std::to_string(bad) + ", column " +
                                    std::to_string(col));
    };
    if (base.type() == DataType::Float16) check_finite.template operator()<__half>();
    if (base.type() == DataType::Float32) check_finite.template operator()<float>();
    const CodebookParams params = resolve_codebook(requested, base.dim());
    const bool ip = params.metric == Metric::InnerProduct;
    std::vector<char> image;
    if (params.quantizer == Quantizer::TurboQuant) image = tbm_image(base, params.bits, ip);
    else if (params.quantizer == Quantizer::PQ) image = pq_image(base, params.bits, params.subspaces, ip);
    else if (params.quantizer == Quantizer::OPQ)
        image = pq_image(base, params.bits, params.subspaces, ip, opq_train(base, params.subspaces));
    else image = rbq_image(base, params.bits, ip);
    const std::string subspaces = params.subspaces ? " x " + std::to_string(params.subspaces) + " subspaces" : "";
    log_info("Codebook: built %s %d-bit%s%s%s for %zu nodes of dim %zu in %.2f s\n", quantizer_name(params.quantizer),
             params.bits, requested.bits == 0 ? " (model bits)" : "", subspaces.c_str(),
             params.metric == Metric::InnerProduct ? ", inner product" : "", base.count(), base.dim(),
             std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
    return image;
}

}  // namespace fastgann
