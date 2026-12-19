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
 * (encode_node_rbq), MSE-only TurboQuant (encode_node_tbm) or product quantization (encode_node_pq). The values are the
 * quantizer id of version 4 codebooks. A PQ code has one codeword index of `bits` bits per subspace, so its code
 * dimension is the subspace count.
 */
enum QuantType { QUANT_RBQ = 0, QUANT_TBM = 1, QUANT_PQ = 2 };

/** @brief Bits of one scan group (a nibble), which holds QUANT_NIBBLE_DIMS / bits dimensions; see quant_group. */
inline constexpr int QUANT_NIBBLE_DIMS = 4;

/** @brief Quantizer family name for log lines. */
inline const char* quant_name(QuantType quant) {
    return quant == QUANT_TBM ? "tbqm" : quant == QUANT_PQ ? "pq" : "rbq";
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
    if (quant == QUANT_PQ) return bits == 4 || bits == 8;
    return quant == QUANT_RBQ && (bits == 1 || bits == 2 || bits == 4 || bits == 6 || bits == 8);
}

/** @brief Factor floats of one record: RaBitQ and PQ {f_add, f_rescale}, MSE-only TurboQuant {constant, MSE coefficient}. */
QUANT_HD inline constexpr int node_factors() {
    return 2;
}

/** @brief 32-bit code words of one record, before its factors. */
QUANT_HD inline constexpr int node_words(int cdim, int bits) {
    return (cdim * bits + 31) / 32;
}

/** @brief PQ subspaces one 16-byte code chunk holds; a PQ code has a multiple of it. */
QUANT_HD inline constexpr int pq_chunk(int bits) {
    return 128 / bits;
}

/** @brief First dimension of PQ subspace m; the subspaces split dim as evenly as they can. */
QUANT_HD inline constexpr int pq_begin(int m, int dim, int subspaces) {
    return static_cast<int>(static_cast<int64_t>(m) * dim / subspaces);
}

/** @brief Floats stored per PQ codeword: the widest subspace; a narrower one is zero padded. */
QUANT_HD inline constexpr int pq_width(int dim, int subspaces) {
    return (dim + subspaces - 1) / subspaces;
}

/** @brief Whether a PQ shape has a scan: a supported width, whole 16-byte chunks, and a dimension or more per subspace. */
QUANT_HD inline constexpr bool pq_shape_valid(int dim, int subspaces, int bits) {
    return node_valid(QUANT_PQ, bits) && subspaces > 0 && subspaces <= dim && subspaces % pq_chunk(bits) == 0;
}

/** @brief Floats of a PQ codebook's codewords: subspaces x pq_width x 2^bits. */
QUANT_HD inline constexpr size_t pq_words_size(int dim, int subspaces, int bits) {
    return (static_cast<size_t>(subspaces) * pq_width(dim, subspaces)) << bits;
}

/**
 * @brief Bytes between two chunks' rows of the PQ lookup table (one byte per codeword, subspace after subspace). 4-bit
 * rows span 4 banks of shared memory, so 16 more bytes put the rows that lanes on consecutive chunks read apart.
 */
QUANT_HD inline constexpr int pq_pitch(int bits) {
    return (pq_chunk(bits) << bits) + (bits == 4 ? 16 : 0);
}

/** @brief Bytes of the PQ lookup table of one query, a multiple of 16. */
QUANT_HD inline constexpr int pq_table_bytes(int bits, int subspaces) {
    return subspaces / pq_chunk(bits) * pq_pitch(bits);
}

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
