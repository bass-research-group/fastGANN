#pragma once

#include "common/utils.cuh"

/*-------------------------------------------- hash table --------------------------------------------*/
/** @brief Slot count of a visited hash table with 2^bitlen slots; sizes its shared-memory region. */
__host__ __device__ inline uint32_t hashtable_get_size(const uint32_t bitlen) {
    return 1 << bitlen;
}

/**
 * @brief Mark every slot of the visited hash empty (MAX_INDEX), using threads from first_tid up.
 *
 * Threads below first_tid return at once, so the search kernel can reset with warps 1 and up while warp 0 picks
 * parents. No barrier inside. bitlen is log2 of the slot count, here and below.
 */
__device__ inline void hashtable_init(INDEX_T *const table, const unsigned bitlen, unsigned first_tid = 0) {
    if (tidx() < first_tid)
        return;
    for (uint32_t i = tidx() - first_tid; i < hashtable_get_size(bitlen); i += blockDim.x - first_tid) {
        table[i] = MAX_INDEX;
    }
}

/**
 * @brief Insert key into the visited hash; records a node as visited.
 *
 * Open addressing with linear probing; atomicCAS on an empty slot makes concurrent inserts of the same key report
 * exactly one success.
 * @return 1 if key was newly inserted, 0 if already present or the table is full
 */
__device__ inline uint32_t hashtable_insert(INDEX_T *const table, const unsigned bitlen, const INDEX_T key) {
    const uint32_t size = hashtable_get_size(bitlen);
    const uint32_t bit_mask = size - 1;

    INDEX_T index = (key ^ (key >> bitlen)) & bit_mask;
    constexpr uint32_t stride = 1;

    for (unsigned i = 0; i < size; i++) {
        const INDEX_T old = atomicCAS(&table[index], ~static_cast<INDEX_T>(0), key);
        if (old == ~static_cast<INDEX_T>(0)) {
            return 1;
        } else if (old == key) {
            return 0;
        }
        index = (index + stride) & bit_mask;
    }
    return 0;
}

/**
 * @brief Read-only lookup of key in the visited hash; filters already visited neighbors.
 *
 * Probes the same sequence as hashtable_insert without atomics and stops at the first empty slot.
 */
__device__ inline uint32_t hashtable_contains(INDEX_T *const table, const unsigned bitlen, const INDEX_T key) {
    const uint32_t size = hashtable_get_size(bitlen);
    const uint32_t bit_mask = size - 1;

    INDEX_T index = (key ^ (key >> bitlen)) & bit_mask;
    constexpr uint32_t stride = 1;

    uint32_t found = 0;
    bool searching = true;
    for (unsigned i = 0; searching; i++) {
        const INDEX_T old = table[index];
        found = old == key;
        searching = !found && old != ~static_cast<INDEX_T>(0) && i + 1 < size;
        index = (index + stride) & bit_mask;
    }
    return found;
}

/**
 * @brief Reinsert the beam nodes into the visited hash after a reset, using threads from first_tid up.
 *
 * MAX_INDEX entries are skipped, and the bits of index_msb_1_mask (by default the expanded flag, the most significant
 * bit) are cleared before insert. Threads below first_tid return at once. No barrier inside.
 */
__device__ inline void hashtable_restore(
    INDEX_T *const table,
    const unsigned bitlen,
    const INDEX_T *itopk_indices,
    const uint32_t itopk_size,
    const uint32_t first_tid = 0,
    const INDEX_T index_msb_1_mask = 0x80000000) {
    if (tidx() < first_tid)
        return;
    for (unsigned i = tidx() - first_tid; i < itopk_size; i += blockDim.x - first_tid) {
        const auto raw_key = itopk_indices[i];
        if (raw_key == MAX_INDEX) {
            continue;
        }
        auto key = raw_key & ~index_msb_1_mask;
        hashtable_insert(table, bitlen, key);
    }
}

