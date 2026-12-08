#pragma once

#include <cstddef>
#include <cstdint>


/** @brief Marks the size helpers below callable from host code and CUDA device code. */
#ifdef __CUDACC__
#define QUANT_HD __host__ __device__
#else
#define QUANT_HD
#endif

/**
 * @brief Quantizer family, one code per node against a global centroid: RaBitQ over a signed uniform grid
 * (encode_node_rbq) or MSE-only TurboQuant (encode_node_tbm). The values are the quantizer id of version 4 codebooks.
 */
enum QuantType { QUANT_RBQ = 0, QUANT_TBM = 1 };

/** @brief Bits of one scan group (a nibble), which holds QUANT_NIBBLE_DIMS / bits dimensions; see quant_group. */
inline constexpr int QUANT_NIBBLE_DIMS = 4;

/** @brief Quantizer family name for log lines. */
inline const char* quant_name(QuantType quant) {
    return quant == QUANT_TBM ? "tbqm" : "rbq";
}

/** @brief Dimensions packed into one 4-bit scan group. */
QUANT_HD inline constexpr int quant_group(int bits) {
    return QUANT_NIBBLE_DIMS / bits;
}

/** @brief 4-bit scan groups spanning one padded vector. */
QUANT_HD inline constexpr size_t quant_groups(size_t paddim, int bits) {
    return (paddim * static_cast<size_t>(bits)) >> 2;
}

/** @brief Packed code bytes of one neighbor. */
QUANT_HD inline constexpr size_t quant_bytes(size_t paddim, int bits) {
    return (paddim * static_cast<size_t>(bits)) >> 3;
}

/** @brief Packed code footprint of one neighbor in floats, the unit of an index row. */
QUANT_HD inline constexpr size_t quant_words(size_t paddim, int bits) {
    return (paddim * static_cast<size_t>(bits)) >> 5;
}

/**
 * @brief Code dimension of a RaBitQ code: the FWHT's power-of-two padded dimension, padded so the code is a 16-byte
 * multiple (a multiple of 128 / bits, or of 64 for 6 bits: one 48-byte unit per 64 dimensions).
 */
QUANT_HD inline constexpr int node_paddim(int dim, int bits) {
    int span = 1;
    while (span < dim) span <<= 1;
    if (bits == 6) return (span + 63) / 64 * 64;
    return ((span * bits + 127) / 128) * 128 / bits;
}

/** @brief Whether a quantizer family rotates with Haar rows and scans against stored reconstruction levels. */
QUANT_HD inline constexpr bool quant_turbo(QuantType quant) {
    return quant == QUANT_TBM;
}

/** @brief Whether a codebook width has a scan, checked by the builders and the index loader. */
QUANT_HD inline constexpr bool node_valid(QuantType quant, int bits) {
    if (quant == QUANT_TBM) return bits == 2 || bits == 4 || bits == 6;
    return quant == QUANT_RBQ && (bits == 1 || bits == 2 || bits == 4 || bits == 6 || bits == 8);
}

/** @brief Factor floats of one record: RaBitQ {f_add, f_rescale}, MSE-only TurboQuant {constant, MSE coefficient}. */
QUANT_HD inline constexpr int node_factors() {
    return 2;
}

/** @brief 32-bit code words of one record, before its factors. */
QUANT_HD inline constexpr int node_words(int cdim, int bits) {
    return (cdim * bits + 31) / 32;
}
