#pragma once
// OPQ's query rotation for a whole batch, q' = R q for every query, run before the search kernel. One pass over the
// batch reads each tile of R once for 64 queries; the search then builds its PQ table from the rotated rows.

#include <cstddef>

#include <cuda_runtime.h>

constexpr int OPQ_ROTATE_TILE = 64;  // queries and output dimensions of one block
constexpr int OPQ_ROTATE_SIDE = 16;  // threads per side of a block: 16 x 16, each writing 4 x 4 outputs

/**
 * @brief Rotate queries by R: out[i][j] = sum_k R[j][k] queries[i][k]. A block computes a 64 x 64 tile of queries x
 * output dimensions through 16-wide slices of k in shared memory; a thread keeps 4 x 4 outputs in registers, so each
 * shared-memory read feeds four multiply-adds. Launch with opq_rotate_grid and opq_rotate_block. Pad columns of out
 * (dim to stride) are not written.
 *
 * @param queries nq rows of dim floats, stride floats apart
 * @param rotation R, dim x dim row-major
 * @param out nq rows like queries
 */
static __global__ void opq_rotate_queries(const float* __restrict__ queries, const float* __restrict__ rotation,
                                          float* __restrict__ out, int nq, int dim, int stride) {
    constexpr int TILE = OPQ_ROTATE_TILE, SIDE = OPQ_ROTATE_SIDE, EACH = TILE / SIDE, DEPTH = 16;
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

/** @brief The grid of opq_rotate_queries: query tiles on x, output-dimension tiles on y. */
inline dim3 opq_rotate_grid(int nq, int dim) {
    return dim3((nq + OPQ_ROTATE_TILE - 1) / OPQ_ROTATE_TILE, (dim + OPQ_ROTATE_TILE - 1) / OPQ_ROTATE_TILE);
}

/** @brief The block of opq_rotate_queries. */
inline dim3 opq_rotate_block() { return dim3(OPQ_ROTATE_SIDE, OPQ_ROTATE_SIDE); }
