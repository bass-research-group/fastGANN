#pragma once
// Merge of per-shard top-k lists on the host, used when the shards do not merge on the GPUs.

#include <cmath>
#include <cfloat>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "common/types.hpp"

/** @brief One shard's search over every query; row q of hits, dist and iter belongs to query q. */
struct ShardHits {
    std::vector<INDEX_T>  hits;   // nq x topk ids, shard-local before the merge, global after
    std::vector<float>    dist;   // nq x topk distances
    std::vector<uint32_t> iter;   // per query search iterations
};

/** @brief Size a merge output for nq x topk without touching its contents, so a kept buffer allocates once. */
static void size_merge(ShardHits& merged, size_t nq, int topk) {
    merged.hits.resize(nq * topk);
    merged.dist.resize(nq * topk);
    merged.iter.resize(nq);
}

/**
 * @brief Move a row cursor to its next valid slot (a real id and a finite distance below FLT_MAX), or to topk; return
 * the slot's distance, FLT_MAX when the row is used up.
 */
static inline float skip_head(const INDEX_T* ids, const float* dists, int topk, int& position) {
    for (; position < topk; ++position) {
        const float d = dists[position];
        if (ids[position] != std::numeric_limits<INDEX_T>::max() && std::isfinite(d) && d < FLT_MAX) return d;
    }
    return FLT_MAX;
}

/**
 * @brief Merge each query's per-shard sorted lists by distance, lower shard first on ties, into global ids. merged is
 * sized by size_merge; every slot is written, empty tails as UINT32_MAX / FLT_MAX.
 */
static void merge_shards(const std::vector<ShardHits>& shards, const std::vector<size_t>& offsets, size_t nq, int topk,
                        ShardHits& merged) {
    const int count = static_cast<int>(shards.size());
#pragma omp parallel
    {
        // one set of cursors per thread, one cursor per shard
        std::vector<const INDEX_T*> ids(count);
        std::vector<const float*> dists(count);
        std::vector<int> which(count), positions(count);
        std::vector<float> heads(count);
#pragma omp for schedule(static)
        for (size_t q = 0; q < nq; ++q) {
            // every shard's row of this query: cursors, head distances and the slowest iteration count
            int live = 0;
            uint32_t iters = 0;
            for (int s = 0; s < count; ++s) {
                ids[live] = shards[s].hits.data() + q * topk;
                dists[live] = shards[s].dist.data() + q * topk;
                which[live] = s;
                positions[live] = 0;
                heads[live] = skip_head(ids[live], dists[live], topk, positions[live]);
                ++live;
                iters = std::max(iters, shards[s].iter[q]);
            }
            merged.iter[q] = iters;
            INDEX_T* out_ids = merged.hits.data() + q * topk;
            float* out_dists = merged.dist.data() + q * topk;
            int rank = 0;
            for (; rank < topk; ++rank) {
                // live keeps shard order, so strict < puts the lower shard first on ties
                int best = -1;
                float best_dist = FLT_MAX;
                for (int l = 0; l < live; ++l) {
                    if (heads[l] < best_dist) {
                        best = l;
                        best_dist = heads[l];
                    }
                }
                if (best < 0) break;
                const int s = which[best];
                const INDEX_T local = ids[best][positions[best]++];
                out_ids[rank] = static_cast<INDEX_T>(offsets[s] + local);
                out_dists[rank] = best_dist;
                heads[best] = skip_head(ids[best], dists[best], topk, positions[best]);
            }
            for (; rank < topk; ++rank) {
                out_ids[rank] = std::numeric_limits<INDEX_T>::max();
                out_dists[rank] = FLT_MAX;
            }
        }
    }
}
