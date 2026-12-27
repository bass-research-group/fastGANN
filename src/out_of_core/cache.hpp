#pragma once
// Host side of the out-of-core cache: mapped host rows, the GPU slot buffers, the in-path preload and its counters.

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "common/cuda_check.hpp"
#include "io/rank_file.hpp"
#include "out_of_core/cache.cuh"

/** @brief GPU headroom for a cache sized to fill the device. */
constexpr uint64_t CACHE_SPARE = 512ull << 20;

/** @brief Return the GPU bytes of the cached-node bitmap and its block ranks. */
inline uint64_t cache_map_bytes(size_t nodes) {
    const uint64_t words = (nodes + 63) / 64;
    const uint64_t blocks = (words + CACHE_RANK_WORDS - 1) / CACHE_RANK_WORDS;
    return words * sizeof(unsigned long long) + blocks * sizeof(uint32_t);
}

/**
 * @brief Owns the mapped host rows and GPU buffers of the static in-path cache. Built once per uploaded index, on its
 * device; every search sizes its counters (and, with the direct fetch, its list buffers) before passing view().
 */
class CacheHost {
public:
    /**
     * @brief Describe the host rows; nothing is mapped or allocated until preload. List buffers need degree <= 64.
     * @param host node rows, nodes x stride floats, kept alive by the caller
     * @param row_bytes the bytes a slot holds: the raw vector at the start of each row, padded to a multiple of 4
     * elements with the row's zeros
     * @param list_offset float offset of the neighbor ids in a row
     */
    CacheHost(const float* host, size_t stride, size_t nodes, size_t row_bytes, uint32_t degree, size_t list_offset)
        : host_(host), nodes_(nodes) {
        view_.host_stride = stride;
        view_.row_bytes = row_bytes;
        view_.degree = degree;
        view_.list_offset = list_offset;
        // one warp keeps a list in a single pass, lane l holding ids l and l + 32
        listbuffers_ = degree <= 64;
    }

    /** @brief Free the GPU buffers and unregister the host rows. */
    ~CacheHost() {
        cudaFree(view_.listtags);
        cudaFree(view_.list_ids);
        cudaFree(view_.list_owners);
        cudaFree(view_.counters);
        cudaFree(view_.lists);
        cudaFree(view_.bits);
        cudaFree(view_.ranks);
        cudaFree(view_.rows);
        cudaFree(view_.seed);
        if (registered_) cudaHostUnregister(const_cast<float*>(host_));
    }

    CacheHost(const CacheHost&) = delete;
    CacheHost& operator=(const CacheHost&) = delete;

    /** @brief Return the device view the search kernel reads. */
    const CacheView& view() const { return view_; }
    /** @brief Register the host rows as mapped memory, once, and point the view at their device address. */
    void map_rows();
    /**
     * @brief Cache the first slots nodes (at most the rank's entry count) of an in-path rank, in node id order; the
     * entry point's row becomes the seed. Throws on a duplicate node in the rank prefix or a CUDA error.
     */
    void preload(uint32_t entry, size_t slots, const cache_rank::Rank& placement);
    /** @brief Make room for one CacheCounters per query; the buffer only grows. */
    void prepare_counters(size_t queries);
    /** @brief Sum the last search's counters: {lookups, vector_reads, list_reads}. */
    std::array<uint64_t, 3> stats(size_t queries) const;
    /**
     * @brief Size the list buffers (one per resident block, slots from cache_list_slots) and mark them free; leaves
     * them off when the degree is above 64. Returns their GPU bytes, 0 when off.
     */
    uint64_t prepare_lists(size_t buffers, uint32_t slots);
    /** @brief Sum the last search's list-buffer hits. */
    uint64_t list_hits(size_t queries) const;

private:
    const float* host_;
    size_t nodes_;
    CacheView view_;
    size_t counter_capacity_ = 0;  // queries the counters buffer holds
    bool registered_ = false;
    bool listbuffers_ = false;
    size_t list_capacity_ = 0;  // allocated buffers x slots
};

inline void CacheHost::map_rows() {
    if (registered_) return;
    CUDA_CHECK(cudaHostRegister(const_cast<float*>(host_), nodes_ * view_.host_stride * sizeof(float),
                                cudaHostRegisterMapped));
    registered_ = true;
    float* mapped = nullptr;
    CUDA_CHECK(cudaHostGetDevicePointer((void**)&mapped, const_cast<float*>(host_), 0));
    view_.hostrows = mapped;
}

/**
 * @brief Return the entries per list buffer: the power of two at or above beam + candidates (candidates of one round),
 * at least 32. At most that many lists are live at once (cache_list_keep), so a free entry always exists.
 */
inline uint32_t cache_list_slots(uint32_t beam, uint32_t candidates) {
    uint32_t slots = 32;
    while (slots < beam + candidates) slots <<= 1;
    return slots;
}

inline void CacheHost::preload(uint32_t entry, size_t slots, const cache_rank::Rank& placement) {
    const size_t row_bytes = view_.row_bytes;
    const size_t degree = view_.degree;
    const size_t list_bytes = degree * sizeof(uint32_t);
    // mark the top ranked nodes, rank each block, and order the slots by node id
    const size_t words = (nodes_ + 63) / 64;
    const size_t blocks = (words + CACHE_RANK_WORDS - 1) / CACHE_RANK_WORDS;
    std::vector<unsigned long long> bits(words, 0ull);
    for (size_t i = 0; i < slots; ++i) {
        const uint32_t node = placement.entries[i].node;
        const unsigned long long mask = 1ull << (node & 63u);
        if ((bits[node >> 6] & mask) != 0) throw std::runtime_error("Duplicate node in cache preload rank");
        bits[node >> 6] |= mask;
    }
    std::vector<uint32_t> ranks(blocks);
    uint64_t cached = 0;
    for (size_t b = 0; b < blocks; ++b) {
        ranks[b] = static_cast<uint32_t>(cached);
        const size_t end = std::min(words, (b + 1) * CACHE_RANK_WORDS);
        for (size_t w = b * CACHE_RANK_WORDS; w < end; ++w) cached += __builtin_popcountll(bits[w]);
    }
    if (cached != slots) throw std::runtime_error("Cache bitmap does not hold every preload slot");
    std::vector<uint32_t> order(slots);
#pragma omp parallel for schedule(static)
    for (int64_t b = 0; b < static_cast<int64_t>(blocks); ++b) {
        size_t slot = ranks[b];
        const size_t end = std::min(words, static_cast<size_t>(b + 1) * CACHE_RANK_WORDS);
        for (size_t w = static_cast<size_t>(b) * CACHE_RANK_WORDS; w < end; ++w) {
            for (unsigned long long left = bits[w]; left != 0; left &= left - 1) {
                order[slot++] = static_cast<uint32_t>(w * 64 + __builtin_ctzll(left));
            }
        }
    }

    map_rows();

    CUDA_CHECK(cudaMalloc((void**)&view_.rows, slots * row_bytes));
    CUDA_CHECK(cudaMalloc((void**)&view_.lists, slots * list_bytes));
    CUDA_CHECK(cudaMalloc((void**)&view_.bits, words * sizeof(unsigned long long)));
    CUDA_CHECK(cudaMalloc((void**)&view_.ranks, blocks * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc((void**)&view_.seed, row_bytes));
    CUDA_CHECK(cudaMemcpy(view_.bits, bits.data(), words * sizeof(unsigned long long), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(view_.ranks, ranks.data(), blocks * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(view_.seed, host_ + static_cast<size_t>(entry) * view_.host_stride, row_bytes,
                          cudaMemcpyHostToDevice));

    const size_t chunk = std::min(slots, std::max<size_t>(1, (64ull << 20) / (row_bytes + list_bytes)));
    std::vector<uint8_t> rows(chunk * row_bytes);
    std::vector<uint32_t> lists(chunk * degree);
    for (size_t base = 0; base < slots; base += chunk) {
        const size_t take = std::min(chunk, slots - base);
#pragma omp parallel for schedule(static)
        for (int64_t i = 0; i < static_cast<int64_t>(take); ++i) {
            const uint32_t node = order[base + i];
            const float* row = host_ + static_cast<size_t>(node) * view_.host_stride;
            std::memcpy(rows.data() + i * row_bytes, row, row_bytes);
            std::memcpy(lists.data() + i * degree, row + view_.list_offset, list_bytes);
        }
        CUDA_CHECK(cudaMemcpy(view_.rows + base * row_bytes, rows.data(), take * row_bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(view_.lists + base * degree, lists.data(), take * list_bytes, cudaMemcpyHostToDevice));
    }
}

inline void CacheHost::prepare_counters(size_t queries) {
    if (queries <= counter_capacity_) return;
    CacheCounters* counters = nullptr;
    CUDA_CHECK(cudaMalloc((void**)&counters, queries * sizeof(CacheCounters)));
    cudaFree(view_.counters);
    view_.counters = counters;
    counter_capacity_ = queries;
}

inline uint64_t CacheHost::prepare_lists(size_t buffers, uint32_t slots) {
    if (!listbuffers_) {
        view_.list_slots = 0;
        return 0;
    }
    const size_t entries = buffers * slots;
    const size_t words = (buffers + 31) / 32;
    if (entries > list_capacity_ || buffers > view_.list_buffers) {
        cudaFree(view_.listtags);
        cudaFree(view_.list_ids);
        cudaFree(view_.list_owners);
        view_.listtags = nullptr;
        view_.list_ids = nullptr;
        view_.list_owners = nullptr;
        CUDA_CHECK(cudaMalloc((void**)&view_.listtags, entries * sizeof(unsigned long long)));
        CUDA_CHECK(cudaMalloc((void**)&view_.list_ids, entries * view_.degree * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc((void**)&view_.list_owners, words * sizeof(uint32_t)));
        list_capacity_ = entries;
    }
    view_.list_slots = slots;
    view_.list_buffers = static_cast<uint32_t>(buffers);
    // bits past the last buffer stay owned, so no block claims them
    std::vector<uint32_t> owners(words, 0u);
    if (buffers % 32 != 0) owners.back() = ~((1u << (buffers % 32)) - 1u);
    CUDA_CHECK(cudaMemcpy(view_.list_owners, owners.data(), words * sizeof(uint32_t), cudaMemcpyHostToDevice));
    return entries * (sizeof(unsigned long long) + view_.degree * sizeof(uint32_t)) + words * sizeof(uint32_t);
}

inline uint64_t CacheHost::list_hits(size_t queries) const {
    std::vector<CacheCounters> counts(queries);
    CUDA_CHECK(cudaMemcpy(counts.data(), view_.counters, counts.size() * sizeof(CacheCounters),
                          cudaMemcpyDeviceToHost));
    uint64_t hits = 0;
    for (const CacheCounters& count : counts) hits += count.list_hits;
    return hits;
}

inline std::array<uint64_t, 3> CacheHost::stats(size_t queries) const {
    std::vector<CacheCounters> counts(queries);
    CUDA_CHECK(cudaMemcpy(counts.data(), view_.counters, counts.size() * sizeof(CacheCounters),
                          cudaMemcpyDeviceToHost));
    std::array<uint64_t, 3> totals{};
    for (const CacheCounters& count : counts) {
        totals[0] += count.lookups;
        totals[1] += count.vector_reads;
        totals[2] += count.list_reads;
    }
    return totals;
}
