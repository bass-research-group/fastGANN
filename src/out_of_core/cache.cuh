#pragma once
// Device side of the out-of-core cache: slot lookup in the cached-node bitmap, host reads of missed rows and lists, and
// the per-block list buffers that keep a missed node's list until its expansion.

#include <cstdint>
#include <cuda_runtime.h>

/** @brief No slot or entry: the node is not cached, the list is not kept, or the block has no list buffer. */
constexpr uint32_t CACHE_NONE = UINT32_MAX;

/** @brief Word of an empty list-buffer entry; a kept entry holds node << 32 | the bits of its exact distance. */
constexpr unsigned long long CACHE_LIST_EMPTY = ~0ull;

/**
 * @brief Cache counters of one query, written by thread 0 at its end: lookups = children scored, vector_reads = rows
 * read from host memory, list_reads = adjacency lists read from host memory alone.
 */
struct CacheCounters {
    uint32_t lookups;
    uint32_t vector_reads;
    uint32_t list_reads;
    uint32_t list_hits;  // parent lists served from the block's list buffer
};

/**
 * @brief Device view of the static cache, passed by value to the kernel; a cached node's vector and list share one
 * immutable slot, slots in node id order. A missed node's row is at hostrows + node * host_stride (mapped host memory),
 * its list list_offset floats into that row. seed is the entry point's row; counters holds one entry per query.
 */
struct CacheView {
    uint8_t* rows = nullptr;
    uint8_t* seed = nullptr;
    size_t row_bytes = 0;
    unsigned long long* bits = nullptr;  // Bit n of word n / 64 marks node n cached.
    uint32_t* ranks = nullptr;           // Cached nodes before each CACHE_RANK_WORDS-word block.
    uint32_t* lists = nullptr;
    const float* hostrows = nullptr;
    size_t host_stride = 0;  // Float words, including the padding of uint8 rows.
    size_t list_offset = 0;
    uint32_t degree = 0;
    CacheCounters* counters = nullptr;
    // List buffers: a vector miss also reads the node's list and keeps it for a later expansion. Each resident block
    // owns one buffer, a hash table of list_slots tags and lists.
    unsigned long long* listtags = nullptr;  // list_buffers x list_slots; node << 32 | distance bits, or empty
    uint32_t* list_ids = nullptr;             // list_buffers x list_slots x degree ids
    uint32_t* list_owners = nullptr;          // one bit per buffer, set while a block owns it
    uint32_t list_slots = 0;                  // power of two; 0 turns the list buffers off
    uint32_t list_buffers = 0;
};

/** @brief Bitmap words per rank block; a block's words share one 64-byte line. */
constexpr uint32_t CACHE_RANK_WORDS = 8;

/**
 * @brief Return a node's slot (its rank among the cached nodes in id order), or CACHE_NONE when it is not cached.
 * Every lane of the warp calls it with the same node; all bitmap loads and the block rank are in flight together.
 */
static __device__ __forceinline__ uint32_t cache_slot(const CacheView& view, uint32_t node) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t word = node >> 6;
    const uint32_t mine = (word & ~(CACHE_RANK_WORDS - 1u)) + lane;
    uint32_t count = 0;
    bool cached = false;
    if (mine < word) {
        count = __popcll(view.bits[mine]);
    } else if (mine == word) {
        const unsigned long long bits = view.bits[mine];
        const uint32_t bit = node & 63u;
        cached = ((bits >> bit) & 1ull) != 0;
        count = __popcll(bits & ((1ull << bit) - 1ull));
    }
    if (lane == 0) count += view.ranks[word / CACHE_RANK_WORDS];
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    count = __reduce_add_sync(0xffffffffu, count);
#else
    for (int offset = 16; offset > 0; offset >>= 1) count += __shfl_xor_sync(0xffffffffu, count, offset);
#endif
    return __any_sync(0xffffffffu, cached) ? count : CACHE_NONE;
}

/** @brief Return a node's row in mapped host memory, its list list_offset floats in. */
static __device__ __forceinline__ const float* cache_host_row(const CacheView& view, uint32_t node) {
    return view.hostrows + static_cast<size_t>(node) * view.host_stride;
}

/** @brief Queue a 16-byte copy from mapped host memory to shared memory; both addresses 16-byte aligned. */
static __device__ __forceinline__ void cache_graph_copy(uint32_t* dst, const uint32_t* src) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t address = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(address), "l"(src) : "memory");
#endif
}

/** @brief Submit the copies this thread queued with cache_graph_copy. */
static __device__ __forceinline__ void cache_copy_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;" ::: "memory");
#endif
}

/** @brief Wait for this thread's submitted copies before consuming their shared rows. */
static __device__ __forceinline__ void cache_copy_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group 0;" ::: "memory");
#endif
}

/** @brief Claim a list buffer for this block; thread 0 only. Buffers cover every resident block, so one is free. */
static __device__ uint32_t cache_list_acquire(const CacheView& view) {
    const uint32_t words = (view.list_buffers + 31u) / 32u;
    for (uint32_t i = 0;; ++i) {
        const uint32_t w = (blockIdx.x + i) % words;
        uint32_t free = ~atomicOr(view.list_owners + w, 0u);
        while (free != 0) {
            const uint32_t bit = static_cast<uint32_t>(__ffs(free)) - 1u;
            const uint32_t old = atomicOr(view.list_owners + w, 1u << bit);
            if ((old & (1u << bit)) == 0) return w * 32u + bit;
            free &= ~old;
        }
    }
}

/** @brief Release this block's list buffer; thread 0 only, after the block's last buffer access. */
static __device__ void cache_list_release(const CacheView& view, uint32_t buffer) {
    __threadfence();
    atomicAnd(view.list_owners + buffer / 32u, ~(1u << (buffer % 32u)));
}

/** @brief Return the first entry a list buffer probes for a node. */
static __device__ __forceinline__ uint32_t cache_list_hash(const CacheView& view, uint32_t node) {
    return (node * 2654435761u) & (view.list_slots - 1u);
}

/** @brief Entry word of a kept list; dist is the node's exact distance, or +inf once it has been expanded. */
static __device__ __forceinline__ unsigned long long cache_list_word(uint32_t node, float dist) {
    return static_cast<unsigned long long>(node) << 32 | __float_as_uint(dist);
}

/** @brief Empty this block's buffer at the start of a query; every thread of the block calls it, between barriers. */
static __device__ __forceinline__ void cache_list_clear(const CacheView& view, uint32_t buffer) {
    unsigned long long* words = view.listtags + static_cast<size_t>(buffer) * view.list_slots;
    for (uint32_t i = threadIdx.x; i < view.list_slots; i += blockDim.x) words[i] = CACHE_LIST_EMPTY;
}

/**
 * @brief Return a node's entry in this block's buffer, or CACHE_NONE; every lane of the warp calls it with the same
 * node. An empty entry ends the probe: a list goes to the first free entry of its probe, and entries only turn empty
 * when the query starts, so no kept list lies past an empty entry.
 */
static __device__ __forceinline__ uint32_t cache_list_find(const CacheView& view, uint32_t buffer, uint32_t node) {
    const uint32_t lane = threadIdx.x & 31u;
    const unsigned long long* words = view.listtags + static_cast<size_t>(buffer) * view.list_slots;
    const uint32_t home = cache_list_hash(view, node);
    for (uint32_t base = 0; base < view.list_slots; base += 32u) {
        const uint32_t entry = (home + base + lane) & (view.list_slots - 1u);
        const unsigned long long word = words[entry];
        const uint32_t hit = __ballot_sync(0xffffffffu, static_cast<uint32_t>(word >> 32) == node);
        if (hit != 0) return __shfl_sync(0xffffffffu, entry, __ffs(hit) - 1);
        if (__any_sync(0xffffffffu, word == CACHE_LIST_EMPTY)) return CACHE_NONE;
    }
    return CACHE_NONE;
}

/**
 * @brief Keep a node's list in this block's buffer; every lane of the warp calls it with the same node, lane l holding
 * ids l (id0) and l + 32 (id1). dist is below beam_tail, the last beam distance before this round's merge.
 *
 * An entry is free when empty or when its distance is above beam_tail: that node has left the beam or was expanded
 * (+inf), so its list is never read again. Live entries (the beam's missed nodes and this round's kept children) are
 * at most beam + candidates, which cache_list_slots covers, so a free entry is always found. Lane 0 claims it with a
 * compare-and-swap, so warps of the block can keep lists concurrently.
 */
static __device__ __forceinline__ void cache_list_keep(const CacheView& view, uint32_t buffer, uint32_t node, float dist,
                                                     float beam_tail, uint32_t id0, uint32_t id1) {
    const uint32_t lane = threadIdx.x & 31u;
    unsigned long long* words = view.listtags + static_cast<size_t>(buffer) * view.list_slots;
    const unsigned long long mine = cache_list_word(node, dist);
    const uint32_t home = cache_list_hash(view, node);
    for (uint32_t base = 0; base < view.list_slots; base += 32u) {
        const uint32_t entry = (home + base + lane) & (view.list_slots - 1u);
        const unsigned long long seen = words[entry];
        const bool free = seen == CACHE_LIST_EMPTY || __uint_as_float(static_cast<uint32_t>(seen)) > beam_tail;
        uint32_t open = __ballot_sync(0xffffffffu, free);
        while (open != 0) {
            const int first = __ffs(open) - 1;
            const unsigned long long expect = __shfl_sync(0xffffffffu, seen, first);
            const uint32_t at = __shfl_sync(0xffffffffu, entry, first);
            unsigned long long old = 0;
            if (lane == 0) old = atomicCAS(words + at, expect, mine);
            old = __shfl_sync(0xffffffffu, old, 0);
            if (old == expect) {
                uint32_t* ids = view.list_ids + (static_cast<size_t>(buffer) * view.list_slots + at) * view.degree;
                if (lane < view.degree) ids[lane] = id0;
                if (lane + 32u < view.degree) ids[lane + 32u] = id1;
                return;
            }
            open &= open - 1u;
        }
    }
}

/**
 * @brief Copy count x degree neighbor ids into ids, one warp per parent (MAX_INDEX parents skipped): from the GPU
 * cache, else this block's list buffer, else host memory. Every thread of the block calls it; there is no block
 * barrier, so the caller synchronizes before reading ids. Aligned host reads go as cp.async copies on sm_80+.
 * @param host_reads incremented by the lists read from host memory
 * @param buffer this block's list buffer, CACHE_NONE without one; a list read from it is marked expanded
 * @param bufferhits incremented by the lists found in the buffer
 */
static __device__ void cache_parents(const CacheView& view, const uint32_t* parents, uint32_t count, uint32_t* ids,
                                    uint32_t* host_reads, uint32_t buffer = CACHE_NONE, uint32_t* bufferhits = nullptr) {
    const uint32_t lane = threadIdx.x & 31u;
    uint32_t reads = 0;
    uint32_t hits = 0;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    bool pending = false;
#endif
    for (uint32_t p = threadIdx.x >> 5; p < count; p += blockDim.x >> 5) {
        const uint32_t node = parents[p];
        if (node == UINT32_MAX) continue;
        const uint32_t slot = cache_slot(view, node);
        if (slot == CACHE_NONE && buffer != CACHE_NONE) {
            const uint32_t entry = cache_list_find(view, buffer, node);
            if (entry != CACHE_NONE) {
                const uint32_t* kept = view.list_ids + (static_cast<size_t>(buffer) * view.list_slots + entry) * view.degree;
                uint32_t* dst = ids + static_cast<size_t>(p) * view.degree;
                for (uint32_t j = lane; j < view.degree; j += 32u) dst[j] = kept[j];
                // a node is expanded once, so its entry is free from now on; keeps run only after the next barrier
                if (lane == 0) {
                    view.listtags[static_cast<size_t>(buffer) * view.list_slots + entry] =
                        cache_list_word(node, __int_as_float(0x7f800000));  // +inf
                }
                hits += 1;
                continue;
            }
        }
        const uint32_t* list = slot == CACHE_NONE
            ? reinterpret_cast<const uint32_t*>(cache_host_row(view, node) + view.list_offset)
            : view.lists + static_cast<size_t>(slot) * view.degree;
        uint32_t* dst = ids + static_cast<size_t>(p) * view.degree;
        reads += slot == CACHE_NONE;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        if (slot == CACHE_NONE && (view.degree & 3u) == 0u &&
            ((reinterpret_cast<uintptr_t>(dst) | reinterpret_cast<uintptr_t>(list)) & 15u) == 0u) {
            for (uint32_t j = lane * 4u; j < view.degree; j += 128u) cache_graph_copy(dst + j, list + j);
            pending = true;
            continue;
        }
#endif
        for (uint32_t j = lane; j < view.degree; j += 32u) dst[j] = list[j];
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if (pending) {
        cache_copy_commit();
        cache_copy_wait();
    }
#endif
    if (lane == 0 && reads != 0) atomicAdd(host_reads, reads);
    if (lane == 0 && hits != 0 && bufferhits != nullptr) atomicAdd(bufferhits, hits);
}
