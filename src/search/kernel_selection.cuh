#pragma once
// The compiled search kernel instances (build flags and shapes) and the runtime pick of one for an index.

#include <cstddef>
#include <cstdint>
#include <iterator>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>

#include "search/adaptive_search.cuh"

typedef void (*SearchKernel)(SearchArgs, GraphView, CodeView, CacheView);

/** @brief RaBitQ code shapes {qbits, code_dims} with a compile-time code dimension, from the qbit model. */
static constexpr int SEARCH_SHAPES[][2] = {{4, 128}, {4, 256}, {2, 256}, {1, 1024}};

/** @brief Runtime description of one search launch; select_kernel maps it to a QuantizedPrunedBeamSearch instance. */
struct KernelKey {
    QuantType quant;
    int qbits;         // code bits per dimension
    int code_dims;     // compile-time code dimension from SEARCH_SHAPES, or 0 for runtime
    int degree;        // graph degree; degree 32, short and long lists have kernels of their own
    bool uint8_rows;   // rows store the raw vector as uint8
};

/**
 * @brief Turn a runtime value into the matching compile-time value of VALUES and call next with it as a
 * std::integral_constant; nullptr when value is not among VALUES.
 */
template <auto... VALUES, typename VALUE, typename NEXT>
static SearchKernel pick(VALUE value, NEXT next) {
    SearchKernel kernel = nullptr;
    ((value == VALUES && (kernel = next(std::integral_constant<decltype(VALUES), VALUES>{}), true)) || ...);
    return kernel;
}

/**
 * @brief Turn a runtime code dimension into 0 or a compile-time SEARCH_SHAPES entry of BITS and call next with it;
 * nullptr when no shape of BITS matches.
 */
template <int BITS, typename NEXT>
static SearchKernel pick_shape(int code_dims, NEXT next) {
    if (code_dims == 0) return next(std::integral_constant<int, 0>{});
    return [&]<size_t... INDEX>(std::index_sequence<INDEX...>) {
        SearchKernel kernel = nullptr;
        ((SEARCH_SHAPES[INDEX][0] == BITS && SEARCH_SHAPES[INDEX][1] == code_dims &&
          (kernel = next(std::integral_constant<int, SEARCH_SHAPES[INDEX][1]>{}), true)) || ...);
        return kernel;
    }(std::make_index_sequence<std::size(SEARCH_SHAPES)>{});
}

/**
 * @brief Whether a combination is compiled.
 *
 * Every width of both quantizers (node_valid) at degree 32, runtime or LONG_DEGREE, float or uint8 rows; SEARCH_SHAPES
 * for RaBitQ float rows. Every instance serves split slots and packed records (node_load).
 * CODEDIM and DEGREE are 0 for runtime; byte means the rows store the raw vector as uint8.
 */
template <QuantType QUANT, int BITS, int CODEDIM, int DEGREE, bool byte>
static constexpr bool compiled() {
    if (DEGREE != 0 && DEGREE != 32 && DEGREE != LONG_DEGREE) return false;
    if constexpr (CODEDIM != 0) {
        if (QUANT != QUANT_RBQ || byte) return false;
        bool shaped = false;
        for (const auto& shape : SEARCH_SHAPES) shaped |= shape[0] == BITS && shape[1] == CODEDIM;
        if (!shaped) return false;
    }
    return node_valid(QUANT, BITS);
}

/**
 * @brief The QuantizedPrunedBeamSearch instance of a combination, or nullptr when compiled() refuses it; every FETCH
 * serves every compiled combination, except LONG_DEGREE, which only FETCH_RESIDENT serves.
 */
template <QuantType QUANT, int BITS, int CODEDIM, int DEGREE, bool byte, Fetch FETCH = FETCH_RESIDENT>
static SearchKernel instance() {
    if constexpr (compiled<QUANT, BITS, CODEDIM, DEGREE, byte>() && (DEGREE != LONG_DEGREE || FETCH == FETCH_RESIDENT)) {
        return QuantizedPrunedBeamSearch<QUANT, BITS, CODEDIM, DEGREE, std::conditional_t<byte, uint8_t, float>, FETCH>;
    } else {
        return nullptr;
    }
}

/**
 * @brief Select the kernel of a key: exact, then with a runtime code dimension, then with a runtime degree as well;
 * nullptr when no compiled combination fits. Degrees above SHORT_DEGREE_MAX map to the LONG_DEGREE kernel, the others
 * except 32 to the runtime-degree one.
 */
template <Fetch FETCH = FETCH_RESIDENT>
static SearchKernel select_kernel(KernelKey key) {
    if (key.degree > SHORT_DEGREE_MAX) {
        if (FETCH != FETCH_RESIDENT) {
            throw std::runtime_error("Out-of-core search supports graph degrees up to " + std::to_string(SHORT_DEGREE_MAX) +
                                     ", not " + std::to_string(key.degree) + "; search in memory");
        }
        key.degree = LONG_DEGREE;
    } else if (key.degree != 32) {
        key.degree = 0;
    }
    auto find = [](const KernelKey& k) {
        return pick<QUANT_RBQ, QUANT_TBM>(k.quant, [&](auto q) {
        return pick<1, 2, 4, 6, 8>(k.qbits, [&](auto b) {
        return pick_shape<decltype(b)::value>(k.code_dims, [&](auto c) {
        return pick<0, 32, LONG_DEGREE>(k.degree, [&](auto d) {
        return pick<false, true>(k.uint8_rows, [&](auto u) {
            return instance<decltype(q)::value, decltype(b)::value, decltype(c)::value, decltype(d)::value,
                            decltype(u)::value, FETCH>();
        }); }); }); }); });
    };
    SearchKernel kernel = find(key);
    if (kernel == nullptr && key.code_dims != 0) {
        key.code_dims = 0;
        kernel = find(key);
    }
    if (kernel == nullptr && key.degree == 32) {
        key.degree = 0;
        kernel = find(key);
    }
    return kernel;
}
