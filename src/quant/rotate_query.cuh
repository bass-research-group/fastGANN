#pragma once

#include <cstddef>

#include <cuda_runtime.h>

#include "common/utils.cuh"
#include "quant/layout.hpp"

/*-------------------------------------------- query factors --------------------------------------------*/
/** @brief Per-query state of the estimate, filled by query preparation and read by every scan. */
struct QueryFactors {
    float *rotated_query;            // padded_dim-float rotation in preparation, then the int8 query
    uint8_t *lut;                    // MSE-only TurboQuant: the packed int8 query area in shared memory; PQ: the table
    float node_add;                  // query additive term for the selected metric and quantizer
    float node_sum;                  // centered-code offset, -(2^bits - 1) / 2 * sum(q_r); PQ: sum of the rows' minima
    float node_scale;                // step of the int8 query, max |q_r| / 127, times its dot's weight; PQ: table step
    uint32_t levels[4];              // MSE-only TurboQuant: levels of level_dot, 255 * normalized level
};

/**
 * @brief Packed query words a thread holds in one pass of prepare_query_rbq; a pass packs NODE_PACK_WORDS *
 * blockDim.x words (16 * blockDim.x dimensions), and a longer query takes several.
 */
static constexpr int NODE_PACK_WORDS = 4;

/*-------------------------------------------- query rotation --------------------------------------------*/
/**
 * @brief dst (padded_dim floats, a power of two) = src (dim floats) sign flipped, zero padded and through an
 * unnormalized FWHT; matches FhtRotator when the signs carry the 1/sqrt(padded_dim) scale, as the codebook stores them.
 * Every thread of the block calls it; it ends with a barrier, so dst is complete on return.
 */
static __device__ inline void rotate_vector_gpu(const float *src, float *dst,
                                                const float *signs, int dim, int padded_dim) {

    int tid = tidx();

    for (size_t i = tid; i < dim; i += blockDim.x) {
        dst[i] = src[i] * signs[i];
    }
    for (int i = dim + tid; i < padded_dim; i += blockDim.x) {
        dst[i] = 0.0f;
    }
    __syncthreads();

    for (size_t len = 1; len < padded_dim; len <<= 1) {
        int pairs = padded_dim >> 1;
        for (int pair_idx = tid; pair_idx < pairs; pair_idx += blockDim.x) {
            int block = pair_idx / len;
            int j = pair_idx % len;
            int base = block * (len << 1);

            int idx1 = base + j;
            int idx2 = idx1 + len;

            float u = dst[idx1];
            float v = dst[idx2];
            dst[idx1] = u + v;
            dst[idx2] = u - v;
        }
        __syncthreads();
    }
}

/**
 * @brief dst = sqrt(padded_dim) Pi src, src zero padded, with matrix the padded_dim rows of dim floats from
 * HaarRotator::store; dst distinct from src. One warp per output row, so each warp reads one contiguous row.
 * Every thread of the block calls it; there is no barrier inside, so the caller synchronizes before dst is read.
 */
static __device__ inline void rotate_haar_gpu(const float *src, float *dst, const float *matrix, int dim, int padded_dim) {
    const int lane = tidx() & (WARP_SIZE - 1);
    const int warps = static_cast<int>(blockDim.x) / WARP_SIZE;

    for (int j = tidx() / WARP_SIZE; j < padded_dim; j += warps) {
        const float *row = matrix + static_cast<size_t>(j) * dim;
        float acc = 0.0f;
        for (int k = lane; k < dim; k += WARP_SIZE) acc += __ldg(row + k) * src[k];
        acc = warp_reduce_sum(acc);
        if (lane == 0) dst[j] = acc;
    }
}

/*-------------------------------------------- query preparation --------------------------------------------*/
/**
 * @brief 32-bit words between the starts of two consecutive chunks' int8 query words: the chunk's 32 / CODEBITS words
 * (16 for a 6-bit unit of 64 dimensions), plus 4 when a chunk spans 8 words or more, so 8 lanes on consecutive chunks
 * start on distinct 4-bank groups. A multiple of 4.
 */
template <int CODEBITS>
static __host__ __device__ constexpr int query_pitch() {
    constexpr int words = CODEBITS == 6 ? 16 : 32 / CODEBITS;
    return words >= 8 ? words + 4 : words;
}

/**
 * @brief 32-bit words of the int8 query prepare_query_rbq packs, up to the end of the last chunk: chunk c's words
 * start at word c * query_pitch. padded_dim is node_paddim.
 */
static __host__ __device__ constexpr int node_query_words(int bits, int padded_dim) {
    const int words = bits == 6 ? 16 : 32 / bits;  // a chunk's words, as in query_pitch
    const int pitch = words >= 8 ? words + 4 : words;
    return ((padded_dim / 4 + words - 1) / words - 1) * pitch + words;
}

/** @brief 16-byte chunks a lane reads per step of a code: one, or the three of a 6-bit unit. */
template <int CODEBITS>
static __host__ __device__ constexpr int node_unit() {
    return CODEBITS == 6 ? 3 : 1;
}

/**
 * @brief The int8 query of a query longer than one pass (over NODE_PACK_WORDS * blockDim.x words), for
 * prepare_query_rbq: it packs at the start of the rotation buffer, pass by pass (word i lands at most 1.5 i words
 * in and reads dims from 4 i - 21 on, so a pass writes below every float a later pass reads), then moves to out from
 * the top down (each pass's target starts at or above its source, so it overwrites only words already moved). Not
 * inlined: the search kernels run under a register cap, and these loops inlined there make them spill (sm_90).
 */
template <int CODEBITS>
static __device__ __noinline__ void node_pack_query_passes(QueryFactors &scratch, int padded_dim, float inv,
                                                            int32_t *out) {
    constexpr int PL = CODEBITS == 6 ? 1 : 8 / CODEBITS;
    constexpr int SLOTS = CODEBITS == 6 ? 16 : 4 * PL;
    constexpr int SPAN = CODEBITS == 6 ? 4 : 32 / CODEBITS;
    const int tid = tidx();
    const int nwords = padded_dim >> 2;
    const int width = static_cast<int>(blockDim.x);
    const int pass = NODE_PACK_WORDS * width;
    int32_t *const rotated = reinterpret_cast<int32_t *>(scratch.rotated_query);
    for (int first = 0; first < nwords; first += pass) {
        int32_t packed[NODE_PACK_WORDS];
#pragma unroll
        for (int r = 0; r < NODE_PACK_WORDS; ++r) {
            const int i = first + tid + r * width;
            int32_t v = 0;
            if (i < nwords) {
                const int d0 = (i / PL) * SPAN + (i % PL);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    v |= (__float2int_rn(scratch.rotated_query[d0 + PL * j] * inv) & 0xff) << (8 * j);
                }
            }
            packed[r] = v;
        }
        __syncthreads();
#pragma unroll
        for (int r = 0; r < NODE_PACK_WORDS; ++r) {
            const int i = first + tid + r * width;
            if (i < nwords) rotated[(i / SLOTS) * query_pitch<CODEBITS>() + i % SLOTS] = packed[r];
        }
        __syncthreads();
    }
    if (out == nullptr) return;
    for (int last = node_query_words(CODEBITS, padded_dim); last > 0; last -= pass) {
        const int first = max(last - pass, 0);
        int32_t held[NODE_PACK_WORDS];
#pragma unroll
        for (int r = 0; r < NODE_PACK_WORDS; ++r) {
            const int i = first + tid + r * width;
            if (i < last) held[r] = rotated[i];
        }
        __syncthreads();
#pragma unroll
        for (int r = 0; r < NODE_PACK_WORDS; ++r) {
            const int i = first + tid + r * width;
            if (i < last) out[i] = held[r];
        }
        __syncthreads();
    }
}

/**
 * @brief Prepare a query for RaBitQ codes against a global centroid: rotate, compute the query factors and pack the
 * int8 rotated query for chunk_dot. The IP additive term is shifted by -1 so estimates share the exact distance's -dot
 * scale rather than 1 - dot. Every thread of the block calls it; it ends with a barrier.
 * Any padded_dim (node_paddim): a query longer than one pass of NODE_PACK_WORDS words per thread packs in place,
 * then moves to out.
 *
 * @param scratch on entry rotated_query is a padded_dim-float workspace; on exit it points at the int8 query, and
 *        node_add, node_sum and node_scale are set
 * @param rotation FWHT sign vector, scaled by 1/sqrt(padded_dim)
 * @param center rotated global centroid, padded_dim floats
 * @param out node_query_words int32 words for the int8 query, or nullptr to pack at the start of the rotation buffer;
 *            it may overlap the rotation buffer when it starts at or above it
 */
template <int CODEBITS>
static __device__ inline void prepare_query_rbq(const float *query_raw, QueryFactors &scratch, const float *rotation,
                                                const float *center, int dim, int padded_dim, bool use_ip,
                                                int32_t *out = nullptr) {
    const int tid = tidx();
    const int lane_id = tid % WARP_SIZE;
    const int warp_id = tid / WARP_SIZE;

    // [1] rotate
    rotate_vector_gpu(query_raw, scratch.rotated_query, rotation, dim, padded_dim);
    __syncthreads();

    // [2] reduce sum(q_r), the additive term and max |q_r| across the block
    __shared__ float warp_sum[BLOCK_WARPS];
    __shared__ float warp_add[BLOCK_WARPS];
    __shared__ float warp_max[BLOCK_WARPS];
    float sum = 0.0f;
    float add = 0.0f;
    float amax = 0.0f;
    for (int i = tid; i < padded_dim; i += blockDim.x) {
        const float x = scratch.rotated_query[i];
        const float c = center[i];
        sum += x;
        add += use_ip ? -x * c : (x - c) * (x - c);
        amax = fmaxf(amax, fabsf(x));
    }
    sum = warp_reduce_sum(sum);
    add = warp_reduce_sum(add);
    amax = warp_reduce_max(amax);
    if (lane_id == 0) {
        warp_sum[warp_id] = sum;
        warp_add[warp_id] = add;
        warp_max[warp_id] = amax;
    }
    __syncthreads();
    if (warp_id == 0) {
        sum = (lane_id < block_warps()) ? warp_sum[lane_id] : 0.0f;
        add = (lane_id < block_warps()) ? warp_add[lane_id] : 0.0f;
        amax = (lane_id < block_warps()) ? warp_max[lane_id] : 0.0f;
        sum = warp_reduce_sum(sum);
        add = warp_reduce_sum(add);
        amax = warp_reduce_max(amax);
        if (lane_id == 0) {
            scratch.node_add = add - (use_ip ? 1.0f : 0.0f);
            scratch.node_sum = -0.5f * static_cast<float>((1 << CODEBITS) - 1) * sum;
            scratch.node_scale = amax > 0.0f ? amax / 127.0f : 1.0f;
        }
    }
    __syncthreads();

    // [3] int8 query: word w * PL + p packs dims w * SPAN + PL * j + p, j = 0..3, the dims of code word w's bit plane p
    // (6 bits: word i packs dims 4i .. 4i + 3); chunk c's SLOTS words start at word c * query_pitch
    constexpr int PL = CODEBITS == 6 ? 1 : 8 / CODEBITS;
    constexpr int SLOTS = CODEBITS == 6 ? 16 : 4 * PL;
    constexpr int SPAN = CODEBITS == 6 ? 4 : 32 / CODEBITS;
    const int nwords = padded_dim >> 2;
    const float inv = 1.0f / scratch.node_scale;
    if (nwords <= NODE_PACK_WORDS * static_cast<int>(blockDim.x)) {
        // one pass: the block reads every float before any write, so the words go straight to out (or in place)
        int32_t *const qi = out ? out : reinterpret_cast<int32_t *>(scratch.rotated_query);
        int32_t packed[NODE_PACK_WORDS];
#pragma unroll
        for (int r = 0; r < NODE_PACK_WORDS; ++r) {
            const int i = tid + r * static_cast<int>(blockDim.x);
            int32_t v = 0;
            if (i < nwords) {
                const int d0 = (i / PL) * SPAN + (i % PL);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    v |= (__float2int_rn(scratch.rotated_query[d0 + PL * j] * inv) & 0xff) << (8 * j);
                }
            }
            packed[r] = v;
        }
        __syncthreads();
#pragma unroll
        for (int r = 0; r < NODE_PACK_WORDS; ++r) {
            const int i = tid + r * static_cast<int>(blockDim.x);
            if (i < nwords) qi[(i / SLOTS) * query_pitch<CODEBITS>() + i % SLOTS] = packed[r];
        }
        __syncthreads();
    } else {
        node_pack_query_passes<CODEBITS>(scratch, padded_dim, inv, out);
    }
    if (out && tid == 0) scratch.rotated_query = reinterpret_cast<float *>(out);
    __syncthreads();
}

/** @brief 32-bit int8-query words of a MSE-only TurboQuant code: query_pitch per 16-byte chunk (48-byte 6-bit unit). */
template <int CODEBITS>
static __host__ __device__ constexpr int node_mse_words(int padded_dim) {
    return static_cast<int>(quant_bytes(padded_dim, CODEBITS) >> 4) / node_unit<CODEBITS>() * query_pitch<CODEBITS>();
}

/**
 * @brief Prepare a query for MSE-only TurboQuant codes (CODEBITS 2, 4 or 6): Haar-rotate it and
 * pack the rotated query as int8 words in the order the codes' pack_codes layout meets them.
 *
 * On entry qf.rotated_query holds a padded_dim-float transient and qf.lut the int8 area: node_mse_words<CODEBITS>
 * words, then 64 level bytes for 6 bits. On exit qf.rotated_query points at the int8 words and the estimate is
 * f0 + node_add + f1 * (node_scale * dot + node_sum), dot pairing the query with 255 * normalized levels: qf.levels as
 * level_dot reads them for 2 and 4 bits; for 6 bits the 64 level bytes, their shared-window address in qf.levels[0].
 * Every thread of the block calls it; it ends with a barrier.
 *
 * @param levels normalized levels, 2^CODEBITS entries spanning [0, 1]
 * @param center raw global centroid, dim floats
 * @param padded_dim a power of two of at least 128
 */
template <int CODEBITS>
static __device__ inline void prepare_query_tbm(const float *query_raw, QueryFactors &qf, const float *rotation,
                                                const float *levels, const float *center, int dim, int padded_dim,
                                                bool use_ip) {
    constexpr int PL = CODEBITS == 6 ? 1 : 8 / CODEBITS;
    constexpr int GROUP = CODEBITS == 6 ? 1 : 4 / CODEBITS;
    constexpr int SLOTS = CODEBITS == 6 ? 16 : 32 / CODEBITS;
    const int tid = tidx();
    const int lane_id = tid % WARP_SIZE;
    const int warp_id = tid / WARP_SIZE;
    const float *y = qf.rotated_query;
    int32_t *qi = reinterpret_cast<int32_t *>(qf.lut);
    uint8_t *tab = reinterpret_cast<uint8_t *>(qi + node_mse_words<CODEBITS>(padded_dim));

    // [1] rotate; the 6-bit level bytes alongside
    rotate_haar_gpu(query_raw, qf.rotated_query, rotation, dim, padded_dim);
    if constexpr (CODEBITS == 6) {
        if (tid < 64) tab[tid] = static_cast<uint8_t>(lroundf(255.0f * levels[tid]));
    }
    __syncthreads();

    // [2] reduce max |y| and the query term (||q - c||^2 or -<q, c>) across the block
    __shared__ float warp_a[BLOCK_WARPS];
    __shared__ float warp_d[BLOCK_WARPS];
    __shared__ float step;
    float amax = 0.0f;
    float dist = 0.0f;
    for (int i = tid; i < padded_dim; i += blockDim.x) amax = fmaxf(amax, fabsf(y[i]));
    for (int i = tid; i < dim; i += blockDim.x) {
        const float q = query_raw[i];
        const float c = __ldg(center + i);
        dist += use_ip ? -q * c : (q - c) * (q - c);
    }
    amax = warp_reduce_max(amax);
    dist = warp_reduce_sum(dist);
    if (lane_id == 0) {
        warp_a[warp_id] = amax;
        warp_d[warp_id] = dist;
    }
    __syncthreads();

    // [3] the int8 step, query term and level table: 255 * level, packed bytes for 4 bits, the weights of the code
    // and its high bit for 2 bits, the level bytes' address for 6 bits
    if (warp_id == 0) {
        amax = (lane_id < block_warps()) ? warp_a[lane_id] : 0.0f;
        dist = (lane_id < block_warps()) ? warp_d[lane_id] : 0.0f;
        amax = warp_reduce_max(amax);
        dist = warp_reduce_sum(dist);
        if (lane_id == 0) {
            step = amax > 0.0f ? amax / 127.0f : 1.0f;
            qf.node_add = dist;
            qf.node_scale = step / 255.0f;
            if constexpr (CODEBITS == 2) {
                const int one = static_cast<int>(lroundf(255.0f * levels[1]));
                const int two = static_cast<int>(lroundf(255.0f * levels[2]));
                qf.levels[0] = static_cast<uint32_t>(one);
                qf.levels[1] = static_cast<uint32_t>(two - 2 * one);
            } else if constexpr (CODEBITS == 4) {
#pragma unroll
                for (int w = 0; w < 4; ++w) {
                    uint32_t word = 0;
#pragma unroll
                    for (int j = 0; j < 4; ++j) word |= static_cast<uint32_t>(lroundf(255.0f * levels[4 * w + j])) << (8 * j);
                    qf.levels[w] = word;
                }
            } else {
                qf.levels[0] = static_cast<uint32_t>(__cvta_generic_to_shared(tab));
            }
        }
    }
    __syncthreads();

    // [4] int8 words: word i of chunk c packs the dims level_dot (level_six) meets in slot i; pack_codes puts dim
    // G * g + j of group g at bit 4 * (g & 1) + (G - 1 - j) * CODEBITS of byte g / 2, 6-bit word i dims 4i .. 4i + 3
    const float inv = 1.0f / step;
    int32_t sum = 0;
    for (int i = tid; i < (padded_dim >> 2); i += blockDim.x) {
        const int c = i / SLOTS, s = i % SLOTS;
        int32_t v = 0;
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            int d;
            if constexpr (CODEBITS == 6) {
                d = 4 * i + b;
            } else if constexpr (CODEBITS == 4) {
                d = 32 * c + 4 * s + b;
            } else {
                const int p = s % PL;
                d = (16 * c + 4 * (s / PL) + b) * PL + (p / GROUP) * GROUP + GROUP - 1 - p % GROUP;
            }
            const int q8 = __float2int_rn(y[d] * inv);
            sum += q8;
            v |= (q8 & 0xff) << (8 * b);
        }
        qi[c * query_pitch<CODEBITS>() + s] = v;
    }

    // [5] reduce the int8 sum into the offset -sum(y) / 2 of the levels centered on zero
    __shared__ int32_t warp_s[BLOCK_WARPS];
    sum = warp_reduce_sum(sum);
    if (lane_id == 0) warp_s[warp_id] = sum;
    __syncthreads();
    if (warp_id == 0) {
        sum = (lane_id < block_warps()) ? warp_s[lane_id] : 0;
        sum = warp_reduce_sum(sum);
        if (lane_id == 0) {
            qf.node_sum = -0.5f * step * static_cast<float>(sum);
            qf.rotated_query = reinterpret_cast<float *>(qi);
        }
    }
    __syncthreads();
}

/**
 * @brief Prepare a query for PQ codes: the table of <y, codeword> for every codeword of every subspace, one byte each,
 * with y = q - c for L2 and q for inner product. A row stores its products less their minimum in steps of node_scale,
 * common to all rows: the largest |y_m| * span over the subspaces m, over 255, which bounds every row's range.
 *
 * For OPQ the query comes rotated, q' = R q (prepare_query_opq), and the centroid is the rotated one, so y = q' - c'
 * (or q'); the raw query still serves the exact distances, as rotation keeps them.
 *
 * On entry qf.rotated_query holds a transient of subspaces * pq_width floats and qf.lut the table area of
 * pq_table_bytes. On exit qf.rotated_query points at the table and node_add, node_sum and node_scale are set. Every
 * thread of the block calls it; it ends with a barrier.
 *
 * @param words codewords, subspaces x pq_width x 2^CODEBITS floats, so the lanes of a row read consecutive ones
 * @param spans largest distance between two codewords of each subspace
 * @param center global centroid, dim floats: raw, or rotated for OPQ
 * @param subspaces a multiple of pq_chunk, so every thread group below takes the same number of rows
 */
template <int CODEBITS>
static __device__ inline void prepare_query_pq(const float *query_raw, QueryFactors &qf, const float *words,
                                               const float *spans, const float *center, int dim, int subspaces,
                                               bool use_ip) {
    constexpr int ROW = 1 << CODEBITS;
    constexpr int LANES = ROW < WARP_SIZE ? ROW : WARP_SIZE;  // lanes sharing a row
    constexpr int EACH = ROW / LANES;                         // entries of a row per lane
    const int tid = tidx();
    const int lane_id = tid % WARP_SIZE;
    const int warp_id = tid / WARP_SIZE;
    const int width = pq_width(dim, subspaces);
    float *y = qf.rotated_query;

    // [1] y split into its subspaces, the additive term and the largest row bound
    __shared__ float warp_a[BLOCK_WARPS];
    __shared__ float warp_b[BLOCK_WARPS];
    float add = 0.0f;
    float bound = 0.0f;
    for (int m = tid; m < subspaces; m += blockDim.x) {
        const int begin = pq_begin(m, dim, subspaces);
        const int end = pq_begin(m + 1, dim, subspaces);
        float sq = 0.0f;
        for (int d = 0; d < width; ++d) {
            const bool inside = begin + d < end;
            const float q = inside ? query_raw[begin + d] : 0.0f;
            const float c = inside ? __ldg(center + begin + d) : 0.0f;
            const float v = use_ip ? q : q - c;
            y[m * width + d] = v;
            sq += v * v;
            if (use_ip) add -= q * c;
        }
        if (!use_ip) add += sq;
        bound = fmaxf(bound, sqrtf(sq) * __ldg(spans + m));
    }
    add = warp_reduce_sum(add);
    bound = warp_reduce_max(bound);
    if (lane_id == 0) {
        warp_a[warp_id] = add;
        warp_b[warp_id] = bound;
    }
    __syncthreads();
    if (warp_id == 0) {
        add = warp_reduce_sum((lane_id < block_warps()) ? warp_a[lane_id] : 0.0f);
        bound = warp_reduce_max((lane_id < block_warps()) ? warp_b[lane_id] : 0.0f);
        if (lane_id == 0) {
            qf.node_add = add;
            qf.node_scale = bound > 0.0f ? bound / 255.0f : 1.0f;
        }
    }
    __syncthreads();

    // [2] the rows, LANES lanes each: the products, less the row's minimum, in steps
    const float inv = 1.0f / qf.node_scale;
    const int groups = static_cast<int>(blockDim.x) / LANES;
    const int first = tid % LANES;
    float sum = 0.0f;
    for (int m = tid / LANES; m < subspaces; m += groups) {
        const float *row = words + static_cast<size_t>(m) * ROW * width;
        float v[EACH] = {};
        for (int d = 0; d < width; ++d) {
            // a dimension's loads go out together: one at a time, each waits a full cache latency
            float word[EACH];
#pragma unroll
            for (int e = 0; e < EACH; ++e) word[e] = __ldg(row + d * ROW + first + e * LANES);
            const float yd = y[m * width + d];
#pragma unroll
            for (int e = 0; e < EACH; ++e) v[e] += yd * word[e];
        }
        float low = v[0];
#pragma unroll
        for (int e = 1; e < EACH; ++e) low = fminf(low, v[e]);
#pragma unroll
        for (int offset = LANES / 2; offset > 0; offset >>= 1) low = fminf(low, __shfl_xor_sync(FULL_MASK, low, offset));
        uint8_t *out = qf.lut + m / pq_chunk(CODEBITS) * pq_pitch(CODEBITS) + m % pq_chunk(CODEBITS) * ROW;
#pragma unroll
        for (int e = 0; e < EACH; ++e) {
            out[first + e * LANES] = static_cast<uint8_t>(min(__float2int_rn((v[e] - low) * inv), 255));
        }
        if (first == 0) sum += low;
    }
    sum = warp_reduce_sum(sum);
    if (lane_id == 0) warp_a[warp_id] = sum;
    __syncthreads();
    if (warp_id == 0) {
        sum = warp_reduce_sum((lane_id < block_warps()) ? warp_a[lane_id] : 0.0f);
        if (lane_id == 0) {
            qf.node_sum = sum;
            qf.rotated_query = reinterpret_cast<float *>(qf.lut);
        }
    }
    __syncthreads();
}

/*-------------------------------------------- OPQ batch rotation --------------------------------------------*/
// OPQ's query rotation for a whole batch, q' = R q for every query, run before the search kernel. One pass over the
// batch reads each tile of R once for 64 queries; the search then builds its PQ table from the rotated rows.

constexpr int OPQ_QUERY_TILE = 64;  // queries and output dimensions of one block
constexpr int OPQ_QUERY_SIDE = 16;  // threads per side of a block: 16 x 16, each writing 4 x 4 outputs

/**
 * @brief Rotate queries by R: out[i][j] = sum_k R[j][k] queries[i][k]. A block computes a 64 x 64 tile of queries x
 * output dimensions through 16-wide slices of k in shared memory; a thread keeps 4 x 4 outputs in registers, so each
 * shared-memory read feeds four multiply-adds. Launch with prepare_query_opq_grid and prepare_query_opq_block. Pad
 * columns of out (dim to stride) are not written.
 *
 * @param queries nq rows of dim floats, stride floats apart
 * @param rotation R, dim x dim row-major
 * @param out nq rows like queries
 */
static __global__ void prepare_query_opq(const float* __restrict__ queries, const float* __restrict__ rotation,
                                          float* __restrict__ out, int nq, int dim, int stride) {
    constexpr int TILE = OPQ_QUERY_TILE, SIDE = OPQ_QUERY_SIDE, EACH = TILE / SIDE, DEPTH = 16;
    __shared__ float q[DEPTH][TILE + 1];
    __shared__ float r[DEPTH][TILE + 1];
    const int tx = threadIdx.x, ty = threadIdx.y, tid = ty * SIDE + tx;
    const int query0 = blockIdx.x * TILE, out0 = blockIdx.y * TILE;
    float acc[EACH][EACH] = {};
    for (int k0 = 0; k0 < dim; k0 += DEPTH) {
        // 16 threads read 16 consecutive k of one query row and one row of R
        for (int e = tid; e < TILE * DEPTH; e += SIDE * SIDE) {
            const int row = e / DEPTH, d = e % DEPTH, k = k0 + d;
            const int query = query0 + row, j = out0 + row;
            q[d][row] = query < nq && k < dim ? queries[static_cast<size_t>(query) * stride + k] : 0.0f;
            r[d][row] = j < dim && k < dim ? rotation[static_cast<size_t>(j) * dim + k] : 0.0f;
        }
        __syncthreads();
#pragma unroll
        for (int d = 0; d < DEPTH; ++d) {
            float a[EACH], b[EACH];
#pragma unroll
            for (int i = 0; i < EACH; ++i) a[i] = q[d][ty + SIDE * i];
#pragma unroll
            for (int c = 0; c < EACH; ++c) b[c] = r[d][tx + SIDE * c];
#pragma unroll
            for (int i = 0; i < EACH; ++i) {
#pragma unroll
                for (int c = 0; c < EACH; ++c) acc[i][c] += a[i] * b[c];
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < EACH; ++i) {
        const int query = query0 + ty + SIDE * i;
#pragma unroll
        for (int c = 0; c < EACH; ++c) {
            const int j = out0 + tx + SIDE * c;
            if (query < nq && j < dim) out[static_cast<size_t>(query) * stride + j] = acc[i][c];
        }
    }
}

/** @brief The grid of prepare_query_opq: query tiles on x, output-dimension tiles on y. */
inline dim3 prepare_query_opq_grid(int nq, int dim) {
    return dim3((nq + OPQ_QUERY_TILE - 1) / OPQ_QUERY_TILE, (dim + OPQ_QUERY_TILE - 1) / OPQ_QUERY_TILE);
}

/** @brief The block of prepare_query_opq. */
inline dim3 prepare_query_opq_block() { return dim3(OPQ_QUERY_SIDE, OPQ_QUERY_SIDE); }
