#pragma once
// Host-side RaBitQ encoding: the shared scale t and the node encoder.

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
#include <utility>
#include <vector>

#include <curand.h>

#include "quant/layout.hpp"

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
