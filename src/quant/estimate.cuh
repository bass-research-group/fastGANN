#pragma once

#include "quant/rotate_query.cuh"

/*-------------------------------------------- estimation scan --------------------------------------------*/
/**
 * @brief The 6-bit codes of dimensions 4 * slot .. 4 * slot + 3 (slot 0 to 15) of a 48-byte unit, one per byte: the
 * low 4 bits from the unit's first 8 words, the high 2 bits from its last 4.
 */
static __device__ __forceinline__ uint32_t six_word(const uint4 *unit, int slot) {
    const uint32_t words[12] = {unit[0].x, unit[0].y, unit[0].z, unit[0].w, unit[1].x, unit[1].y,
                                unit[1].z, unit[1].w, unit[2].x, unit[2].y, unit[2].z, unit[2].w};
    const uint32_t low = (words[slot / 2] >> (4 * (slot % 2))) & 0x0f0f0f0fu;
    const uint32_t high = (words[8 + slot / 4] >> (2 * (slot % 4))) & 0x03030303u;
    return low | (high << 4);
}

/** @brief c plus the pairwise products of a's 4 unsigned code bytes and b's 4 int8 query bytes, one instruction. */
static __device__ __forceinline__ int byte_dot(uint32_t a, int32_t b, int c) {
    int d;
    asm("dp4a.u32.s32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
}

/** @brief Load 4 int8-query words through a 16-byte aligned 32-bit shared-memory address. */
static __device__ __forceinline__ int4 shared_quad(uint32_t addr) {
    int4 v;
    asm volatile("ld.shared.v4.s32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(addr));
    return v;
}

/**
 * @brief acc plus the integer dot of one packed code unit with its int8 query words at shared address qaddr (16-byte
 * aligned). Widths 1/2/4/8: one 16-byte low-bits-first chunk; width 6: three chunks for 64 dimensions.
 */
template <int CODEBITS>
static __device__ __forceinline__ int chunk_dot(const uint4 *unit, uint32_t qaddr, int acc) {
    constexpr int PL = CODEBITS == 6 ? 1 : 8 / CODEBITS;
    constexpr int QUADS = CODEBITS == 6 ? 4 : PL;
    constexpr uint32_t MASK = ((1u << CODEBITS) - 1u) * 0x01010101u;
    const uint32_t words[4] = {unit[0].x, unit[0].y, unit[0].z, unit[0].w};
#pragma unroll
    for (int q = 0; q < QUADS; ++q) {
        const int4 quad = shared_quad(qaddr + 16 * q);
        const int32_t qv[4] = {quad.x, quad.y, quad.z, quad.w};
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int slot = 4 * q + k;
            uint32_t code;
            if constexpr (CODEBITS == 6) code = six_word(unit, slot);
            else code = (words[slot / PL] >> (CODEBITS * (slot % PL))) & MASK;
            acc = byte_dot(code, qv[k], acc);
        }
    }
    return acc;
}

/**
 * @brief acc plus the integer dot of one 16-byte MSE-only TurboQuant chunk (CODEBITS 2 or 4) with the int8 query words
 * of prepare_query_tbm at qaddr, each code standing for 255 times its normalized level; table is QueryFactors::levels.
 *
 * 2 bits: the code and its high bit, weighted by table[0] and table[1], exact for symmetric levels. 4 bits: two
 * byte_perm lookups of the 16-entry byte table, a third picking by the code's top bit.
 */
template <int CODEBITS>
static __device__ __forceinline__ int level_dot(const uint4 &chunk, uint32_t qaddr, const uint32_t *table, int acc) {
    if constexpr (CODEBITS == 2) {
        const uint32_t words[4] = {chunk.x, chunk.y, chunk.z, chunk.w};
        int code = 0;
        int high = 0;
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int4 quad = shared_quad(qaddr + 16 * q);
            const int32_t qv[4] = {quad.x, quad.y, quad.z, quad.w};
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int slot = 4 * q + k;
                const uint32_t field = words[slot / 4] >> (2 * (slot % 4));
                code = byte_dot(field & 0x03030303u, qv[k], code);
                high = byte_dot((field >> 1) & 0x01010101u, qv[k], high);
            }
        }
        return acc + static_cast<int>(table[0]) * code + static_cast<int>(table[1]) * high;
    } else {
        const uint32_t words[4] = {chunk.x, chunk.y, chunk.z, chunk.w};
#pragma unroll
        for (int q = 0; q < 2; ++q) {
            const int4 quad = shared_quad(qaddr + 16 * q);
            const int32_t qv[4] = {quad.x, quad.y, quad.z, quad.w};
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int slot = 4 * q + k;
                const uint32_t sel = words[slot / 2] >> (16 * (slot % 2));
                const uint32_t low = __byte_perm(table[0], table[1], sel & 0x7777u);
                const uint32_t top = __byte_perm(table[2], table[3], sel & 0x7777u);
                acc = byte_dot(__byte_perm(low, top, ((sel >> 1) & 0x4444u) | 0x3210u), qv[k], acc);
            }
        }
        return acc;
    }
}

/**
 * @brief Load one table byte, zero-extended, through its 32-bit shared-memory address. The table pointer is read from a
 * shared QueryFactors, so the compiler cannot prove it points to shared memory and would emit a 64-bit generic load.
 */
static __device__ __forceinline__ uint32_t lut_byte(uint32_t addr) {
    uint32_t value;
    asm volatile("ld.shared.u8 %0, [%1];" : "=r"(value) : "r"(addr));
    return value;
}

/**
 * @brief acc plus the PQ table entries of one 16-byte chunk's codeword indices (low bits first), from the chunk's rows
 * at the 32-bit shared-memory address taddr of prepare_query_pq's table.
 */
template <int CODEBITS>
static __device__ __forceinline__ int table_sum(const uint4 &chunk, uint32_t taddr, int acc) {
    constexpr int PER = 32 / CODEBITS;
    const uint32_t words[4] = {chunk.x, chunk.y, chunk.z, chunk.w};
#pragma unroll
    for (int w = 0; w < 4; ++w) {
#pragma unroll
        for (int j = 0; j < PER; ++j) {
            const uint32_t index = (words[w] >> (CODEBITS * j)) & ((1u << CODEBITS) - 1u);
            acc += static_cast<int>(lut_byte(taddr + index + (static_cast<uint32_t>(w * PER + j) << CODEBITS)));
        }
    }
    return acc;
}

/** @brief Bytes of prepared query between two consecutive steps of a scan: int8 query words, or PQ table rows. */
template <int CODEBITS, QuantType QUANT>
static __device__ constexpr uint32_t step_pitch() {
    return QUANT == QUANT_PQ ? pq_pitch(CODEBITS) : 4 * query_pitch<CODEBITS>();
}

/**
 * @brief acc plus the integer dot of one 48-byte 6-bit unit with its 16 int8 query words of prepare_query_tbm at qaddr,
 * each code standing for its level byte (255 times its normalized level) in the 64-byte shared table at taddr.
 */
static __device__ __forceinline__ int level_six(const uint4 *unit, uint32_t qaddr, uint32_t taddr, int acc) {
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const int4 quad = shared_quad(qaddr + 16 * q);
        const int32_t qv[4] = {quad.x, quad.y, quad.z, quad.w};
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t codes = six_word(unit, 4 * q + k);
            uint32_t level = 0;
#pragma unroll
            for (int b = 0; b < 4; ++b) level |= lut_byte(taddr + ((codes >> (8 * b)) & 63u)) << (8 * b);
            acc = byte_dot(level, qv[k], acc);
        }
    }
    return acc;
}

/**
 * @brief Load chunk index of a code: one 16-byte load when WIDE (code slots 16-byte aligned: split slots), else two
 * 8-byte loads (packed [code | f_add, f_rescale] records, stride code + 8 bytes). Callers test node_wide once per call
 * and run a scan loop compiled for each width, so one kernel serves both layouts without a branch per load.
 */
template <bool WIDE>
static __device__ __forceinline__ uint4 node_load(const uint8_t *code, int index) {
    if constexpr (WIDE) {
        return __ldg(reinterpret_cast<const uint4 *>(code) + index);
    } else {
        const uint2 *half = reinterpret_cast<const uint2 *>(code) + 2 * index;
        const uint2 lo = __ldg(half);
        const uint2 hi = __ldg(half + 1);
        return make_uint4(lo.x, lo.y, hi.x, hi.y);
    }
}

/** @brief Whether code slots of stride bytes are 16-byte aligned (split slots), not packed code + 8-byte records. */
static __device__ __forceinline__ bool node_wide(uint32_t stride) { return (stride & 15u) == 0; }

/**
 * @brief Node id's {f_add, f_rescale}, fact_stride bytes per node from node 0's pair facts: the split factor buffer
 * (fact_stride 8) or the first record's factor pair (fact_stride the record stride).
 */
static __device__ __forceinline__ const float *node_fact(const float *facts, uint32_t fact_stride, uint32_t id) {
    return reinterpret_cast<const float *>(reinterpret_cast<const uint8_t *>(facts) + static_cast<size_t>(id) * fact_stride);
}

/**
 * @brief Estimate on the exact distance's scale, f.x + node_add + f.y * (node_scale * acc + node_sum), from the node's
 * factors f ({f_add, f_rescale}, or TurboQuant's {constant, MSE coefficient}) and its integer dot acc.
 */
static __device__ __forceinline__ float node_score(float2 f, const QueryFactors &qf, int acc) {
    return f.x + qf.node_add + f.y * (qf.node_scale * static_cast<float>(acc) + qf.node_sum);
}

/**
 * @brief Sum of acc over each group of LANES consecutive lanes (a power of two up to WARP_SIZE), the total on the
 * group's first lane, partial sums elsewhere. Every lane of the group must call it.
 */
template <int LANES>
static __device__ __forceinline__ int group_reduce_sum(int acc, int lane_id, int group_lane) {
    if constexpr (LANES > 1) {
        unsigned group_mask = FULL_MASK;
        if constexpr (LANES != WARP_SIZE) group_mask = ((1u << LANES) - 1u) << (lane_id - group_lane);
        for (int offset = LANES / 2; offset > 0; offset >>= 1) acc += __shfl_down_sync(group_mask, acc, offset, LANES);
    }
    return acc;
}

/**
 * @brief Estimate one node's distance from its MSE-only TurboQuant code (CODEBITS 2, 4 or 6) with the int8 query of
 * prepare_query_tbm, LANES lanes per node; fact is 8-byte aligned. Every lane of the group must call it.
 * @return the estimate on group lane 0, zero on the other lanes
 */
template <int CODEBITS, int LANES>
static __device__ __forceinline__ float node_mse(const uint8_t *code, const float *fact, const QueryFactors &qf,
                                                int padded_dim, bool wide) {
    constexpr int UNIT = node_unit<CODEBITS>();
    const int lane_id = tidx() & (WARP_SIZE - 1);
    const int group_lane = (LANES == 1) ? 0 : (lane_id & (LANES - 1));
    const int count = static_cast<int>(quant_bytes(padded_dim, CODEBITS) >> 4) / UNIT;
    const uint32_t qaddr = static_cast<uint32_t>(__cvta_generic_to_shared(qf.rotated_query));
    const uint32_t table[4] = {qf.levels[0], qf.levels[1], qf.levels[2], qf.levels[3]};

    const auto scan = [&]<bool WIDE>() {
        int acc = 0;
        for (int c = group_lane; c < count; c += LANES) {
            const uint32_t addr = qaddr + 4 * query_pitch<CODEBITS>() * c;
            if constexpr (CODEBITS == 6) {
                const uint4 unit[UNIT] = {node_load<WIDE>(code, UNIT * c), node_load<WIDE>(code, UNIT * c + 1),
                                          node_load<WIDE>(code, UNIT * c + 2)};
                acc = level_six(unit, addr, table[0], acc);
            } else {
                acc = level_dot<CODEBITS>(node_load<WIDE>(code, c), addr, table, acc);
            }
        }
        return acc;
    };
    int acc = wide ? scan.template operator()<true>() : scan.template operator()<false>();
    acc = group_reduce_sum<LANES>(acc, lane_id, group_lane);
    if (LANES > 1 && group_lane != 0) return 0.0f;
    return node_score(__ldg(reinterpret_cast<const float2 *>(fact)), qf, acc);
}

/**
 * @brief Estimate one node's distance from its own RaBitQ or PQ code, one group of LANES (1 to 32) lanes per node;
 * MSE-only TurboQuant goes to node_mse. Every lane of the group must call it.
 *
 * The code spans padded_dim * CODEBITS / 8 bytes (a 16-byte multiple) at the start of its stride-byte slot in codes.
 *
 * @param facts node 0's factors, fact_stride bytes apart (node_fact)
 * @param padded_dim code dimension, node_paddim (the power-of-two padded dimension for TurboQuant, the subspaces of PQ)
 * @return the estimate on group lane 0; other group lanes hold a finite partial value
 */
template <int CODEBITS, int LANES = 1, QuantType QUANT = QUANT_RBQ>
static __device__ __forceinline__ float node_estimate(const uint8_t *codes, const float *facts, uint32_t stride,
                                                      uint32_t fact_stride, uint32_t id, const QueryFactors &qf,
                                                      int padded_dim) {
    if constexpr (QUANT == QUANT_TBM) {
        return node_mse<CODEBITS, LANES>(codes + static_cast<size_t>(id) * stride, node_fact(facts, fact_stride, id), qf,
                                        padded_dim, node_wide(stride));
    }
    const float2 factor = __ldg(reinterpret_cast<const float2 *>(node_fact(facts, fact_stride, id)));
    const uint8_t *chunks = codes + static_cast<size_t>(id) * stride;
    const uint32_t qaddr = static_cast<uint32_t>(__cvta_generic_to_shared(qf.rotated_query));

    const int lane_id = tidx() & (WARP_SIZE - 1);
    const int group_lane = (LANES == 1) ? 0 : (lane_id & (LANES - 1));
    constexpr int UNIT = node_unit<CODEBITS>();
    const int count = static_cast<int>(quant_bytes(padded_dim, CODEBITS) >> 4) / UNIT;
    const auto scan = [&]<bool WIDE>() {
        int acc = 0;
        for (int c = group_lane; c < count; c += LANES) {
            uint4 unit[UNIT];
#pragma unroll
            for (int u = 0; u < UNIT; ++u) unit[u] = node_load<WIDE>(chunks, UNIT * c + u);
            const uint32_t addr = qaddr + step_pitch<CODEBITS, QUANT>() * c;
            if constexpr (QUANT == QUANT_PQ) acc = table_sum<CODEBITS>(unit[0], addr, acc);
            else acc = chunk_dot<CODEBITS>(unit, addr, acc);
        }
        return acc;
    };
    int acc = node_wide(stride) ? scan.template operator()<true>() : scan.template operator()<false>();
    acc = group_reduce_sum<LANES>(acc, lane_id, group_lane);
    return node_score(factor, qf, acc);
}

/**
 * @brief Integer dots of a warp's children over count steps (node_unit 16-byte chunks each) from chunk skip of each
 * code, LANES lanes per child, each sum landing on its owner lane. Every lane of the warp must call it.
 *
 * Children sit on lanes 0 .. CHILDREN - 1, so group g (lanes g * LANES ..) walks children g * K .. g * K + K - 1,
 * K = CHILDREN * LANES / 32, T = min(TILE, K) at a time; per round the group's lanes load consecutive steps of each
 * tile child, then T - 1 xor shuffles leave tile child k's sum over this lane's chunks on lane sub k, and
 * log2(LANES / T) more add the group's other lanes. With K < LANES one shuffle moves each sum to its owner.
 *
 * @tparam LANES lanes per child, a power of two up to 8
 * @tparam QUANT QUANT_RBQ scans through chunk_dot, QUANT_TBM through level_dot (level_six for 6 bits), QUANT_PQ through
 * table_sum
 * @tparam CHILDREN lanes that may hold a child, 32 or 16; 16 needs LANES >= 2
 * @tparam TILE children per tile, a power of two; at most 4 so a tile's loads and partials fit in registers
 * @param needmask lanes whose child is estimated
 * @param qaddr shared-window address of the int8 query words, or PQ table rows, of the pass's first step
 * @param table QueryFactors::levels, read only for QUANT_TBM; for 6 bits table[0] is the level bytes' address
 */
template <int CODEBITS, int LANES, QuantType QUANT, int CHILDREN = WARP_SIZE, int TILE = 4>
static __device__ __forceinline__ int node_pass(const uint8_t *codes, uint32_t stride, uint32_t child, uint32_t needmask,
                                               uint32_t qaddr, const uint32_t *table, int skip, int count) {
    constexpr int K = CHILDREN * LANES / WARP_SIZE;
    static_assert(K >= 1 && K <= LANES);
    constexpr int T = TILE < K ? TILE : K;
    constexpr int UNIT = node_unit<CODEBITS>();
    constexpr int BATCH = T < 2 || UNIT > 1 ? 1 : 2;
    const int lane = tidx() & (WARP_SIZE - 1);
    const int sub = lane & (LANES - 1);
    const int first = (lane / LANES) * K;
    const auto scan = [&]<bool WIDE>() {
        int sum = 0;

#pragma unroll
        for (int tile = 0; tile < K; tile += T) {
            // [1] per round, each tile child's next LANES steps, BATCH loads in flight
            int part[T];
#pragma unroll
            for (int k = 0; k < T; ++k) part[k] = 0;
#pragma unroll 1
            for (int base = 0; base < count; base += LANES) {
                const int index = base + sub;
                const uint32_t addr = qaddr + step_pitch<CODEBITS, QUANT>() * index;
#pragma unroll
                for (int kb = 0; kb < T; kb += BATCH) {
                    uint4 buf[BATCH][UNIT];
                    bool live[BATCH];
#pragma unroll
                    for (int b = 0; b < BATCH; ++b) {
                        const int owner = first + tile + kb + b;
                        const uint8_t *code = codes + static_cast<size_t>(__shfl_sync(FULL_MASK, child, owner)) * stride;
                        live[b] = index < count && ((needmask >> owner) & 1u);
#pragma unroll
                        for (int u = 0; u < UNIT; ++u) {
                            buf[b][u] = make_uint4(0u, 0u, 0u, 0u);
                            if (live[b]) buf[b][u] = node_load<WIDE>(code, skip + UNIT * index + u);
                        }
                    }
#pragma unroll
                    for (int b = 0; b < BATCH; ++b) {
                        if (!live[b]) continue;
                        int &acc = part[kb + b];
                        if constexpr (QUANT == QUANT_PQ) acc = table_sum<CODEBITS>(buf[b][0], addr, acc);
                        else if constexpr (CODEBITS == 6 && QUANT != QUANT_RBQ) acc = level_six(buf[b], addr, table[0], acc);
                        else if constexpr (QUANT != QUANT_RBQ) acc = level_dot<CODEBITS>(buf[b][0], addr, table, acc);
                        else acc = chunk_dot<CODEBITS>(buf[b], addr, acc);
                    }
                }
            }

            // [2] transpose-reduce: halve the partials per step, keeping this lane's bit's half; then add the group
#pragma unroll
            for (int step = T / 2; step > 0; step >>= 1) {
                const bool upper = (sub & step) != 0;
#pragma unroll
                for (int i = 0; i < step; ++i) {
                    const int send = upper ? part[i] : part[i + step];
                    const int keep = upper ? part[i + step] : part[i];
                    part[i] = keep + __shfl_xor_sync(FULL_MASK, send, step);
                }
            }
#pragma unroll
            for (int step = LANES / 2; step >= T; step >>= 1) part[0] += __shfl_xor_sync(FULL_MASK, part[0], step);
            if ((sub & ~(T - 1)) == tile) sum = part[0];
        }
        return sum;
    };
    int sum = node_wide(stride) ? scan.template operator()<true>() : scan.template operator()<false>();
    if constexpr (K < LANES) sum = __shfl_sync(FULL_MASK, sum, (lane / K) * LANES + lane % K);
    return sum;
}

/**
 * @brief MSE-only TurboQuant estimates of a warp's children by one node_pass (LANES, CHILDREN as there), each on its
 * owner lane, FLT_MAX where not needed; facts (this lane's child's) is read only when needed. Every lane of the warp
 * must call it.
 */
template <int CODEBITS, int LANES, int CHILDREN = WARP_SIZE>
static __device__ __forceinline__ float node_mse_group(const uint8_t *codes, const float *facts, uint32_t stride,
                                                     uint32_t child, bool need, const QueryFactors &qf, int padded_dim) {
    const int count = static_cast<int>(quant_bytes(padded_dim, CODEBITS) >> 4) / node_unit<CODEBITS>();
    const uint32_t needmask = __ballot_sync(FULL_MASK, need);
    const uint32_t qaddr = static_cast<uint32_t>(__cvta_generic_to_shared(qf.rotated_query));
    uint32_t table[4] = {qf.levels[0], qf.levels[1], qf.levels[2], qf.levels[3]};
    const int part = node_pass<CODEBITS, LANES, QUANT_TBM, CHILDREN>(codes, stride, child, needmask, qaddr, table, 0, count);
    if (!need) return FLT_MAX;
    return node_score(__ldg(reinterpret_cast<const float2 *>(facts)), qf, part);
}

/** @brief RaBitQ and PQ counterpart of node_mse_group, same contract. */
template <int CODEBITS, int LANES, int CHILDREN = WARP_SIZE, QuantType QUANT = QUANT_RBQ>
static __device__ __forceinline__ float node_group(const uint8_t *codes, const float *facts, uint32_t stride, uint32_t child,
                                                  bool need, const QueryFactors &qf, int padded_dim) {
    const int count = static_cast<int>(quant_bytes(padded_dim, CODEBITS) >> 4) / node_unit<CODEBITS>();
    const uint32_t needmask = __ballot_sync(FULL_MASK, need);
    const uint32_t qaddr = static_cast<uint32_t>(__cvta_generic_to_shared(qf.rotated_query));
    const uint32_t table[4] = {};
    const int part = node_pass<CODEBITS, LANES, QUANT, CHILDREN>(codes, stride, child, needmask, qaddr, table, 0, count);
    if (!need) return FLT_MAX;
    return node_score(__ldg(reinterpret_cast<const float2 *>(facts)), qf, part);
}

/**
 * @brief Estimates of a warp's children (node_group / node_mse_group contract), LANES the largest power of two, at most
 * 8, not above the code's step count (16-byte chunks, 48-byte units for 6 bits). With CHILDREN 16 (children on lanes
 * 0 to 15 only) and LANES >= 2, each group walks LANES / 2 children; a single-lane group uses the 32-child pass.
 */
template <int CODEBITS, QuantType QUANT = QUANT_RBQ, int CHILDREN = WARP_SIZE>
static __device__ __forceinline__ float node_warp(const uint8_t *codes, const float *facts, uint32_t stride, uint32_t child,
                                                 bool need, const QueryFactors &qf, int padded_dim) {
    const auto group = [&]<int LANES>() {
        constexpr int SPREAD = LANES > 1 ? CHILDREN : WARP_SIZE;
        if constexpr (QUANT == QUANT_TBM)
            return node_mse_group<CODEBITS, LANES, SPREAD>(codes, facts, stride, child, need, qf, padded_dim);
        else
            return node_group<CODEBITS, LANES, SPREAD, QUANT>(codes, facts, stride, child, need, qf, padded_dim);
    };
    const size_t chunks = (quant_bytes(padded_dim, CODEBITS) >> 4) / node_unit<CODEBITS>();
    if (chunks >= 8) return group.template operator()<8>();
    if (chunks >= 4) return group.template operator()<4>();
    if (chunks >= 2) return group.template operator()<2>();
    return group.template operator()<1>();
}
