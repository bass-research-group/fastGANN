#pragma once
// Host-side codebook encoding: code packing, the TurboQuant level table, and the RaBitQ and TurboQuant node encoders.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <queue>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <curand.h>

#include "quant/layout.hpp"

/*-------------------------------------------- code packing --------------------------------------------*/
/**
 * @brief Pack paddim per-dimension codes (each below 2^bits) into quant_bytes(paddim, bits) bytes.
 *
 * 1/2/4 bits: each nibble holds quant_group(bits) dimensions, first dimension in the high bits; even groups in the low
 * nibble, odd groups in the high one. 6 bits (paddim a multiple of 64; RaBitQ and TurboQuant): each 64-dimension unit
 * takes 48 bytes, low 4-bit planes in the first 32, high 2-bit planes in the last 16, as six_word reads. 1/2/4/8-bit
 * RaBitQ records keep Jasper's layout, which encode_node_rbq writes.
 */
inline void pack_codes(size_t paddim, int bits, const uint8_t* codes, uint8_t* packed) {
    for (size_t i = 0; i < quant_bytes(paddim, bits); ++i) packed[i] = 0;
    if (bits == 6) {
        for (size_t d = 0; d < paddim; ++d) {
            uint8_t* unit = packed + (d / 64) * 48;
            const size_t e = d % 64;
            unit[4 * (e / 8) + e % 4] |= static_cast<uint8_t>((codes[d] & 15) << (4 * ((e / 4) % 2)));
            unit[32 + 4 * (e / 16) + e % 4] |= static_cast<uint8_t>((codes[d] >> 4) << (2 * ((e / 4) % 4)));
        }
        return;
    }

    const int group = quant_group(bits);
    const size_t groups = quant_groups(paddim, bits);
    for (size_t gi = 0; gi < groups; ++gi) {
        uint8_t nibble = 0;
        for (int j = 0; j < group; ++j) {
            const int shift = QUANT_NIBBLE_DIMS - (j + 1) * bits;
            nibble = static_cast<uint8_t>(nibble | (codes[gi * group + j] << shift));
        }
        uint8_t& slot = packed[gi >> 1];
        slot = static_cast<uint8_t>(slot | ((gi & 1) ? (nibble << 4) : nibble));
    }
}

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

/*-------------------------------------------- RaBitQ --------------------------------------------*/
// Follows Jasper (jasper/rabitq/quantize.cuh at a0173f4: rabitq_t_const, calc_multi_code and rabitq_quantize_kernel);
// with the same scale it writes Jasper's codes and factors.

/**
 * @brief Scale t shared by every node of a codebook, as Jasper computes it: each coordinate magnitude of a node's unit
 * residual is coded as floor(t * |o|), capped at 2^(bits-1) - 1, beside a sign bit. 0 for sign-only 1-bit codes.
 *
 * After the random rotation a unit vector's coordinates look like those of a normalized Gaussian vector, so the best t
 * depends only on the code dimension and width. Jasper averages, over 1000 Gaussian vectors from cuRAND's default
 * generator with seed 1234, the t that best aligns each vector with its code; this draws the same vectors through
 * cuRAND's host API.
 */
inline double rabitq_shared_scale(size_t cdim, int bits) {
    if (bits <= 1) return 0.0;
    const int magbits = bits - 1;

    // [1] the t maximizing <|o|, code> / ||code|| for one vector's magnitudes, codes centered by 1/2; candidate t are
    // the points where one code steps up, visited in order from a min-heap
    auto fit_scale = [&](const float* mag) {
        constexpr std::array<double, 9> TIGHT_START = {0, 0.15, 0.20, 0.52, 0.59, 0.71, 0.75, 0.77, 0.81};
        constexpr double EPS = 1e-5;
        constexpr int ENUM = 10;
        const double tend = static_cast<double>(((1 << magbits) - 1) + ENUM) / *std::max_element(mag, mag + cdim);
        const double tstart = tend * TIGHT_START[magbits];
        std::vector<int> code(cdim);
        double denom = static_cast<double>(cdim) * 0.25, numer = 0;
        for (size_t i = 0; i < cdim; ++i) {
            const int c = static_cast<int>((tstart * mag[i]) + EPS);
            code[i] = c;
            denom += c * c + c;
            numer += (c + 0.5) * mag[i];
        }
        std::priority_queue<std::pair<double, size_t>, std::vector<std::pair<double, size_t>>, std::greater<>> next;
        for (size_t i = 0; i < cdim; ++i) next.emplace(static_cast<double>(code[i] + 1) / mag[i], i);
        double best = 0, t = 0;
        while (!next.empty()) {
            const auto [cur, id] = next.top();
            next.pop();
            const int c = ++code[id];
            denom += 2 * c;
            numer += mag[id];
            const double ip = numer / std::sqrt(denom);
            if (ip > best) {
                best = ip;
                t = cur;
            }
            if (c < (1 << magbits) - 1) {
                const double tnext = static_cast<double>(c + 1) / mag[id];
                if (tnext < tend) next.emplace(tnext, id);
            }
        }
        return t;
    };

    // [2] Jasper's samples
    constexpr int SAMPLES = 1000;
    std::vector<float> v(SAMPLES * cdim);
    curandGenerator_t gen;
    if (curandCreateGeneratorHost(&gen, CURAND_RNG_PSEUDO_DEFAULT) != CURAND_STATUS_SUCCESS)
        throw std::runtime_error("cannot create the cuRAND host generator");
    curandSetPseudoRandomGeneratorSeed(gen, 1234ULL);
    const curandStatus_t drawn = curandGenerateNormal(gen, v.data(), v.size(), 0.0f, 1.0f);
    curandDestroyGenerator(gen);
    if (drawn != CURAND_STATUS_SUCCESS) throw std::runtime_error("cuRAND failed to draw the scale samples");

    // [3] the mean fitted t over the normalized magnitudes
    double sum = 0;
    std::vector<float> mag(cdim);
    for (int s = 0; s < SAMPLES; ++s) {
        const float* x = v.data() + size_t(s) * cdim;
        double sq = 0;
        for (size_t k = 0; k < cdim; ++k) sq += double(x[k]) * x[k];
        const float inv = 1.0f / static_cast<float>(std::sqrt(sq));
        for (size_t k = 0; k < cdim; ++k) mag[k] = std::fabs(x[k] * inv);
        sum += fit_scale(mag.data());
    }
    return sum / SAMPLES;
}

/**
 * @brief Encode one node against the global centroid into a RaBitQ record, as Jasper's rabitq_quantize_kernel does:
 * node_words(cdim, bits) code words, then {f_add, f_rescale}.
 *
 * Each coordinate of the unit residual gets magnitude floor(t * |o| + 1e-5), capped at 2^(bits-1) - 1, with the sign
 * in the top bit (a negative coordinate stores the complement of its magnitude). 1/2/4/8-bit codes pack low bits
 * first, coordinate i at bit i * bits; 6-bit codes use pack_codes' layout. The factors turn the kernel's code dot
 * product into the L2 distance or the negated inner product.
 *
 * @param cdim code dimension, node_paddim
 * @param t rabitq_shared_scale(cdim, bits)
 * @param resid scratch of cdim floats
 * @param codes scratch of cdim per-coordinate codes
 */
inline void encode_node_rbq(size_t cdim, int bits, double t, bool ip, const float* rotc, const float* rotx, float* resid,
                           uint8_t* codes, uint32_t* record) {
    constexpr double EPS = 1e-5;
    const int top = 1 << (bits - 1);
    const uint32_t mask = static_cast<uint32_t>(top - 1);

    float l2sqr = 0.0f;
    for (size_t j = 0; j < cdim; ++j) {
        resid[j] = rotx[j] - rotc[j];
        l2sqr += resid[j] * resid[j];
    }
    const float l2norm = std::sqrt(l2sqr);

    // magnitudes and their inner product with the unit residual, then the signs
    float ip_norm = 0.0f;
    for (size_t j = 0; j < cdim; ++j) {
        const float mag = l2norm > 0.0f ? std::fabs(resid[j] / l2norm) : 0.0f;
        int c = static_cast<int>((t * mag) + EPS);
        if (c >= top) c = top - 1;
        codes[j] = static_cast<uint8_t>(c);
        ip_norm += (c + 0.5f) * mag;
    }
    const float ip_inv = ip_norm > 0.0f ? 1.0f / ip_norm : 1.0f;
    for (size_t j = 0; j < cdim; ++j) {
        codes[j] = resid[j] >= 0 ? static_cast<uint8_t>(codes[j] + top) : static_cast<uint8_t>(~codes[j] & mask);
    }

    const float cb = -(static_cast<float>(top) - 0.5f);
    float ipresi = 0.0f, ipcent = 0.0f, ipcross = 0.0f;
    for (size_t j = 0; j < cdim; ++j) {
        const float xu = static_cast<float>(codes[j]) + cb;
        ipresi += resid[j] * xu;
        ipcent += rotc[j] * xu;
        ipcross += resid[j] * rotc[j];
    }
    if (ipresi == 0) ipresi = std::numeric_limits<float>::infinity();
    const float fadd = ip ? 1.0f - ipcross + l2sqr * ipcent / ipresi : l2sqr + 2.0f * l2sqr * ipcent / ipresi;
    const float frescale = ip ? ip_inv * -l2norm : ip_inv * -2.0f * l2norm;

    const size_t words = static_cast<size_t>(node_words(static_cast<int>(cdim), bits));
    uint8_t* bytes = reinterpret_cast<uint8_t*>(record);
    std::memset(bytes, 0, words * 4);
    if (bits == 6) {
        pack_codes(cdim, 6, codes, bytes);
    } else {
        for (size_t j = 0; j < cdim; ++j) {
            const size_t bit = j * static_cast<size_t>(bits);
            bytes[bit >> 3] = static_cast<uint8_t>(bytes[bit >> 3] | (codes[j] << (bit & 7)));
        }
    }
    std::memcpy(record + words, &fadd, 4);
    std::memcpy(record + words + 1, &frescale, 4);
}
