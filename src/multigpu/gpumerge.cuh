#pragma once
// Merge of per-shard top-k lists on the GPUs: shard ids shifted to global ids, then a pairwise tree merge.

#include <cfloat>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <cuda_runtime.h>

#include "common/cuda_check.hpp"
#include "common/types.hpp"

/** @brief Empty slot id (INDEX_T max), usable in device code. */
constexpr INDEX_T MERGE_EMPTY = UINT32_MAX;

/**
 * @brief Per-GPU buffers for a tree merge of sharded top-k lists, the scheme of cuVS's sharded_search_with_tree_merge:
 * every rank shifts its ids by its shard offset, then in rounds of radix 2, 4, ... rank r receives rank r + radix / 2's
 * list over peer copies and merges the two on its GPU; rank 0 copies the result to the host. Each buffer is
 * total x width.
 */
struct GpuMerge {
    int                   ranks = 0;  // one shard each
    size_t                total = 0;  // queries
    int                   width = 0;  // results per query
    std::vector<int>      gpus;       // rank r on GPU r modulo the device count, so ranks can share a GPU
    std::vector<INDEX_T*> hitsa;      // the rank's own, then merged, list
    std::vector<float*>   dista;
    std::vector<INDEX_T*> hitsb;      // the received list
    std::vector<float*>   distb;
    std::vector<INDEX_T*> hitsc;      // merge output, swapped into a after each merge
    std::vector<float*>   distc;
};

/** @brief Add the shard's first global id to every valid id (slot_valid's rule), in place; one thread per slot. */
__global__ static void shift_ids(INDEX_T* hits, const float* dist, size_t count, size_t offset) {
    const size_t at = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (at >= count) return;
    const INDEX_T id = hits[at];
    const float d = dist[at];
    if (id != MERGE_EMPTY && isfinite(d) && d < FLT_MAX) hits[at] = static_cast<INDEX_T>(id + offset);
}

/** @brief Whether a slot holds a real neighbor (same rule as merge_shards). */
__device__ static inline bool slot_valid(INDEX_T id, float d) {
    return id != MERGE_EMPTY && isfinite(d) && d < FLT_MAX;
}

/**
 * @brief Merge two sorted lists per row into the width smallest valid entries, list a first on ties (a holds the lower
 * shards), empty tail as UINT32_MAX / FLT_MAX. One thread per row; row q of every buffer starts at q x width.
 */
__global__ static void merge_pair(const INDEX_T* ahits, const float* adist, const INDEX_T* bhits, const float* bdist,
                                 INDEX_T* ohits, float* odist, size_t rows, int width) {
    const size_t q = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (q >= rows) return;
    const size_t base = q * width;
    int i = 0, j = 0, k = 0;
    while (i < width && !slot_valid(ahits[base + i], adist[base + i])) ++i;
    while (j < width && !slot_valid(bhits[base + j], bdist[base + j])) ++j;
    for (; k < width && (i < width || j < width); ++k) {
        const bool takea = j >= width || (i < width && adist[base + i] <= bdist[base + j]);
        if (takea) {
            ohits[base + k] = ahits[base + i];
            odist[base + k] = adist[base + i];
            for (++i; i < width && !slot_valid(ahits[base + i], adist[base + i]);) ++i;
        } else {
            ohits[base + k] = bhits[base + j];
            odist[base + k] = bdist[base + j];
            for (++j; j < width && !slot_valid(bhits[base + j], bdist[base + j]);) ++j;
        }
    }
    for (; k < width; ++k) {
        ohits[base + k] = MERGE_EMPTY;
        odist[base + k] = FLT_MAX;
    }
}

/** @brief Free every buffer of a possibly partly allocated merge and leave it empty. */
static void drop_merge(GpuMerge& merge) {
    for (size_t r = 0; r < merge.hitsa.size(); ++r) {
        cudaSetDevice(merge.gpus[r]);
        for (void* p : {static_cast<void*>(merge.hitsa[r]), static_cast<void*>(merge.dista[r]), static_cast<void*>(merge.hitsb[r]),
                        static_cast<void*>(merge.distb[r]), static_cast<void*>(merge.hitsc[r]), static_cast<void*>(merge.distc[r])})
            cudaFree(p);
    }
    merge = GpuMerge{};
}

/**
 * @brief Allocate (or keep, when the shape is unchanged) the per-rank buffers; the first allocation also enables peer
 * access between every pair of GPUs that supports it. On a failure it frees what it allocated, leaves merge empty and
 * rethrows, so the caller can fall back to the CPU merge with that memory released.
 */
static void make_merge(GpuMerge& merge, int ranks, size_t total, int width) {
    if (merge.ranks == ranks && merge.total == total && merge.width == width) return;
    const size_t slots = total * static_cast<size_t>(width);
    const bool first = merge.ranks == 0;
    drop_merge(merge);
    try {
        int devices = 0;
        CUDA_CHECK(cudaGetDeviceCount(&devices));
        merge.ranks = ranks, merge.total = total, merge.width = width;
        for (int r = 0; r < ranks; ++r) {
            merge.gpus.push_back(r % devices);
            CUDA_CHECK(cudaSetDevice(merge.gpus[r]));
            // record each slot before allocating it, so drop_merge frees whatever a failure leaves behind
            for (auto* list : {&merge.hitsa, &merge.hitsb, &merge.hitsc}) list->push_back(nullptr);
            for (auto* list : {&merge.dista, &merge.distb, &merge.distc}) list->push_back(nullptr);
            for (auto* list : {&merge.hitsa, &merge.hitsb, &merge.hitsc})
                CUDA_CHECK(cudaMalloc(&list->back(), slots * sizeof(INDEX_T)));
            for (auto* list : {&merge.dista, &merge.distb, &merge.distc})
                CUDA_CHECK(cudaMalloc(&list->back(), slots * sizeof(float)));
        }
        for (int r = 0; first && r < ranks; ++r) {
            CUDA_CHECK(cudaSetDevice(merge.gpus[r]));
            for (int p = 0; p < ranks; ++p) {
                int can = 0;
                const int self = merge.gpus[r], other = merge.gpus[p];
                if (other != self && cudaDeviceCanAccessPeer(&can, self, other) == cudaSuccess && can) {
                    const cudaError_t err = cudaDeviceEnablePeerAccess(other, 0);
                    if (err != cudaSuccess && err != cudaErrorPeerAccessAlreadyEnabled) {
                        cuda_check(err, "cudaDeviceEnablePeerAccess");
                    }
                    cudaGetLastError();
                }
            }
        }
    } catch (...) {
        drop_merge(merge);
        throw;
    }
}

/**
 * @brief Tree-merge the ranks' lists (in hitsa / dista, sorted nearest first per query) into global ids and copy the
 * total x width result to host hits / dist. Returns the seconds from the id shift to the host copy, all ranks
 * synchronized. Throws on a CUDA error.
 */
static double tree_merge(GpuMerge& merge, const std::vector<size_t>& offsets, INDEX_T* hits, float* dist) {
    const size_t slots = merge.total * static_cast<size_t>(merge.width);
    const int threads = 256;
    const auto start = std::chrono::high_resolution_clock::now();
    for (int r = 0; r < merge.ranks; ++r) {
        CUDA_CHECK(cudaSetDevice(merge.gpus[r]));
        shift_ids<<<static_cast<unsigned>((slots + threads - 1) / threads), threads>>>(merge.hitsa[r], merge.dista[r], slots,
                                                                                      offsets[r]);
    }
    for (int radix = 2; radix / 2 < merge.ranks; radix *= 2) {
        for (int r = 0; r < merge.ranks; ++r) {
            CUDA_CHECK(cudaSetDevice(merge.gpus[r]));
            CUDA_CHECK(cudaDeviceSynchronize());
        }
        for (int r = 0; r + radix / 2 < merge.ranks; r += radix) {
            const int s = r + radix / 2;
            const int self = merge.gpus[r], other = merge.gpus[s];
            CUDA_CHECK(cudaSetDevice(self));
            CUDA_CHECK(cudaMemcpyPeerAsync(merge.hitsb[r], self, merge.hitsa[s], other, slots * sizeof(INDEX_T)));
            CUDA_CHECK(cudaMemcpyPeerAsync(merge.distb[r], self, merge.dista[s], other, slots * sizeof(float)));
            merge_pair<<<static_cast<unsigned>((merge.total + threads - 1) / threads), threads>>>(
                merge.hitsa[r], merge.dista[r], merge.hitsb[r], merge.distb[r], merge.hitsc[r], merge.distc[r], merge.total,
                merge.width);
            CUDA_CHECK(cudaGetLastError());  // merge_pair
            std::swap(merge.hitsa[r], merge.hitsc[r]);
            std::swap(merge.dista[r], merge.distc[r]);
        }
    }
    CUDA_CHECK(cudaSetDevice(merge.gpus[0]));
    CUDA_CHECK(cudaMemcpy(hits, merge.hitsa[0], slots * sizeof(INDEX_T), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(dist, merge.dista[0], slots * sizeof(float), cudaMemcpyDeviceToHost));
    for (int r = 0; r < merge.ranks; ++r) {
        CUDA_CHECK(cudaSetDevice(merge.gpus[r]));
        CUDA_CHECK(cudaDeviceSynchronize());
    }
    return std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - start).count();
}
