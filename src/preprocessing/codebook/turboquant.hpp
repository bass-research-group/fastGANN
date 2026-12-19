#pragma once
// Host-side MSE-only TurboQuant encoding: the Lloyd-Max level table and the node encoder.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "quant/layout.hpp"

/*-------------------------------------------- MSE-only TurboQuant --------------------------------------------*/
/**
 * @brief Lloyd-Max levels of MSE-only TurboQuant: the 2^bits levels that minimize the squared error of one coordinate
 * of a uniformly random unit vector in R^paddim, density proportional to (1 - x^2)^((paddim - 3) / 2) on (-1, 1).
 *
 * Integrates on the grid of the levels.py script that made the paper's level files (2,000,001 points with the ends
 * dropped, up to 2000 iterations, stop below 1e-12 change), through prefix sums, and symmetrizes the result.
 */
inline std::vector<float> turbo_levels(size_t paddim, int bits) {
    constexpr size_t GRID = 2000001;
    const size_t count = size_t(1) << bits;
    const size_t points = GRID - 2;
    std::vector<double> x(points);
    std::vector<long double> weight(points + 1, 0.0L), moment(points + 1, 0.0L);
    const double step = 2.0 / static_cast<double>(GRID - 1), power = 0.5 * (static_cast<double>(paddim) - 3.0);
    for (size_t i = 0; i < points; ++i) x[i] = -1.0 + static_cast<double>(i + 1) * step;
    // log densities peak at x = 0 (index points / 2); prefix sums of weight and weight * x over the grid
    const double peak = power * std::log1p(-x[points / 2] * x[points / 2]);
    for (size_t i = 0; i < points; ++i) {
        const double w = std::exp(power * std::log1p(-x[i] * x[i]) - peak);
        weight[i + 1] = weight[i] + w;
        moment[i + 1] = moment[i] + w * x[i];
    }
    const double sd = 1.0 / std::sqrt(static_cast<double>(paddim));
    std::vector<double> level(count), next(count);
    for (size_t j = 0; j < count; ++j)
        level[j] = -2.0 * sd + 4.0 * sd * static_cast<double>(j) / static_cast<double>(count - 1);
    for (int iter = 0; iter < 2000; ++iter) {
        // cell j holds the grid points above the midpoint below it, up to and including the midpoint above it
        size_t lo = 0;
        double change = 0.0;
        for (size_t j = 0; j < count; ++j) {
            const size_t hi = j + 1 < count
                ? static_cast<size_t>(std::upper_bound(x.begin(), x.end(), 0.5 * (level[j] + level[j + 1])) - x.begin())
                : points;
            next[j] = static_cast<double>((moment[hi] - moment[lo]) / (weight[hi] - weight[lo]));
            change = std::max(change, std::fabs(next[j] - level[j]));
            lo = hi;
        }
        if (change < 1e-12) break;  // as levels.py, keeping the levels before the last step
        level.swap(next);
    }
    std::vector<float> levels(count);
    for (size_t j = 0; j < count; ++j) levels[j] = static_cast<float>(0.5 * (level[j] - level[count - 1 - j]));
    return levels;
}

/** @brief Index of the nearest of the ascending levels; a value equal to a midpoint takes the upper level. */
inline uint8_t quantize_level(const std::vector<float>& levels, float value) {
    size_t lo = 0;
    size_t hi = levels.size() - 1;
    while (lo < hi) {
        const size_t mid = (lo + hi + 1) >> 1;
        if (value >= 0.5f * (levels[mid - 1] + levels[mid])) {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    return static_cast<uint8_t>(lo);
}

/** @brief Shape of the codebook being emitted, shared by the codebook builder and the encoders. */
struct BuildSpec {
    size_t num_nodes;
    size_t raw_dim;
    size_t paddim;   // raw_dim rounded up to a power of two
    int code_bits;
};

/**
 * @brief Encode one node against the global centroid into an MSE-only TurboQuant record: the MSE code of the unit
 * residual, then {constant, MSE coefficient} at float quant_words(paddim, code_bits).
 *
 * node_mse dots the int8 rotated query with 255 times the normalized levels and recenters by half the query sum, so
 * the estimate is constant + query term + coefficient * <sqrt(paddim) Pi q, normalized level - 1/2>.
 * The query term is ||q - c||^2 for L2 or -<q, c> for negated inner product. The rotation uses the raw query.
 *
 * @param rotc rotated centroid, paddim floats
 * @param rotx rotated node vector, paddim floats
 * @param levels ascending reconstruction levels of the unit-norm residual, symmetric about zero, 2^code_bits entries
 * @param codes scratch of paddim per-dimension codes
 */
static inline void encode_node_tbm(const BuildSpec& spec, bool ip, const float* rotc, const float* rotx,
                                  const std::vector<float>& levels, uint8_t* codes, float* record) {
    const size_t facoff = quant_words(spec.paddim, spec.code_bits);
    const float crange = levels.back() - levels.front();
    const float fhtfix = 1.0f / std::sqrt(static_cast<float>(spec.paddim));

    float norm_sq = 0.0f;
    for (size_t k = 0; k < spec.paddim; ++k) norm_sq += (rotx[k] - rotc[k]) * (rotx[k] - rotc[k]);
    const float xnorm = std::sqrt(norm_sq);
    const float inv = (xnorm > 0.0f) ? (1.0f / xnorm) : 0.0f;

    float ipc = 0.0f;
    for (size_t k = 0; k < spec.paddim; ++k) {
        codes[k] = quantize_level(levels, (rotx[k] - rotc[k]) * inv);
        ipc += rotc[k] * levels[codes[k]];
    }

    // Only L2 needs the residual norm squared and the correction for rotating q instead of q - c.
    const float l2_constant = xnorm * xnorm + 2.0f * xnorm * ipc;
    record[facoff] = ip ? 0.0f : l2_constant;
    record[facoff + 1] = (ip ? -1.0f : -2.0f) * xnorm * crange * fhtfix;

    uint8_t* code = reinterpret_cast<uint8_t*>(record);
    pack_codes(spec.paddim, spec.code_bits, codes, code);
}
