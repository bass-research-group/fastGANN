// Codebook construction: the RaBitQ and TurboQuant encoders over base vectors, the qbit model, and the params check
// shared by build_codebook (api/build.cpp) and Index::load (api/index.cu).

#include "quant/codebook.hpp"

#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include "common/log.hpp"
#include "files/codebook_file.hpp"
#include "files/vector_file.hpp"
#include "quant/encode.hpp"
#include "quant/layout.hpp"
#include "quant/rotation.hpp"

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
std::vector<char> tbm_image(const BaseRows& base, int bits) {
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
        static_cast<uint32_t>(spec.num_nodes), static_cast<uint32_t>(spec.raw_dim), static_cast<uint32_t>(bits), 0,
        seed, rotation, centroid, at, QUANT_TBM, lut_levels);
    float* records = reinterpret_cast<float*>(image.data() + at);
#pragma omp parallel
    {
        std::vector<float> x(spec.raw_dim), rotx(spec.paddim);
        std::vector<uint8_t> codes(spec.paddim);
#pragma omp for schedule(static)
        for (int64_t u = 0; u < static_cast<int64_t>(spec.num_nodes); ++u) {
            base.read(static_cast<size_t>(u), x.data());
            haar.rotate(x.data(), rotx.data());
            encode_node_tbm(spec, rotc.data(), rotx.data(), levels, codes.data(),
                            records + static_cast<size_t>(u) * words);
        }
    }
    return image;
}

}  // namespace

int model_bits(Quantizer quantizer, size_t dim) {
    if (quantizer == Quantizer::TurboQuant) return 4;
    return dim < 207 ? 4 : dim < 827 ? 2 : 1;
}

CodebookParams resolve_codebook(CodebookParams params, size_t dim) {
    const bool turbo = params.quantizer == Quantizer::TurboQuant;
    if (!turbo && params.quantizer != Quantizer::RaBitQ) throw std::invalid_argument("Unknown codebook quantizer");
    if (params.metric != Metric::L2 && params.metric != Metric::InnerProduct) {
        throw std::invalid_argument("Unknown codebook metric");
    }
    if (params.bits == 0) params.bits = model_bits(params.quantizer, dim);
    if (!node_valid(turbo ? QUANT_TBM : QUANT_RBQ, params.bits)) {
        throw std::invalid_argument(turbo ? "TurboQuant codebooks take 2, 4 or 6 bits"
                                          : "RaBitQ codebooks take 1, 2, 4, 6 or 8 bits");
    }
    if (turbo && params.metric != Metric::L2) throw std::invalid_argument("TurboQuant codebooks are L2 only");
    if (turbo && fht_length(dim) < 128) {
        throw std::invalid_argument("TurboQuant codebooks need a padded dimension of at least 128");
    }
    return params;
}

std::vector<char> codebook_image(const Vectors& vectors, const CodebookParams& requested) {
    const auto start = std::chrono::steady_clock::now();
    const BaseRows base(vectors);
    const CodebookParams params = resolve_codebook(requested, base.dim());
    const bool turbo = params.quantizer == Quantizer::TurboQuant;
    std::vector<char> image = turbo ? tbm_image(base, params.bits)
                                    : rbq_image(base, params.bits, params.metric == Metric::InnerProduct);
    log_info("Codebook: built %s %d-bit%s%s for %zu nodes of dim %zu in %.2f s\n", turbo ? "TurboQuant" : "RaBitQ",
             params.bits, requested.bits == 0 ? " (model bits)" : "",
             params.metric == Metric::InnerProduct ? ", inner product" : "", base.count(), base.dim(),
             std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
    return image;
}

}  // namespace fastgann
