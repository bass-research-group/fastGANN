#pragma once

#include "common/utils.cuh"

/*-------------------------------------------- beam sizing --------------------------------------------*/
/**
 * @brief Padded beam length that the kernels allocate and pass to dispatch_beam_management.
 *
 * Beams up to 128, the largest of dispatch_bitonic_beam_width's warp-bitonic merge, round up to a power of two, at
 * least WARP_SIZE; larger beams stay as given; 0 stays 0.
 */
__host__ __device__ inline uint32_t effective_sort_beam_size(uint32_t beam_size) {
    if (beam_size == 0)
        return 0;
    const uint32_t rounded = round_up_power2_u32(beam_size);
    if (rounded <= 128) {
        return rounded < WARP_SIZE ? WARP_SIZE : rounded;
    }
    return beam_size;
}

/**
 * @brief Bytes of the shared-memory scratch for candidate_by_radix_sort, sized for 8 items per thread; shared-memory
 * sizing adds it when candidates exceed 256.
 */
__host__ __device__ inline uint32_t candidate_radix_sort_scratch_bytes() {
    using RadixSort = cub::BlockRadixSort<DISTANCE_T, BLOCK_WIDTH, 8, INDEX_T>;
    return static_cast<uint32_t>(sizeof(typename RadixSort::TempStorage));
}

/** @brief Alignment of the scratch sized by candidate_radix_sort_scratch_bytes. */
__host__ __device__ inline uint32_t candidate_radix_sort_scratch_alignment() {
    using RadixSort = cub::BlockRadixSort<DISTANCE_T, BLOCK_WIDTH, 8, INDEX_T>;
    return static_cast<uint32_t>(alignof(typename RadixSort::TempStorage));
}

/*-------------------------------------------- sort --------------------------------------------*/
/**
 * @brief Cross-lane compare-exchange of one bitonic step: trade (k0, v0) with lane ^ lane_offset.
 *
 * Uses full-mask shuffles, so every lane of the warp must call it.
 * @tparam keyonly sort keys alone; v0 is neither exchanged nor read
 * @param asc true keeps the smaller key, false the larger
 */
template <class K, class V, bool keyonly = false>
__device__ inline void swap_if_needed(K &k0, V &v0, const unsigned lane_offset, const bool asc) {
    auto k1 = __shfl_xor_sync(~0u, k0, lane_offset);
    if constexpr (keyonly) {
        if ((k0 != k1) && ((k0 < k1) != asc)) k0 = k1;
    } else {
        auto v1 = __shfl_xor_sync(~0u, v0, lane_offset);
        if ((k0 != k1) && ((k0 < k1) != asc)) {
            k0 = k1;
            v0 = v1;
        }
    }
}

/**
 * @brief In-register compare-exchange of one bitonic step between two pairs held by one lane.
 * @tparam keyonly sort keys alone; v0 and v1 are left untouched
 * @param asc true leaves the smaller key in k0, false the larger
 */
template <class K, class V, bool keyonly = false>
__device__ inline void swap_if_needed(K &k0, V &v0, K &k1, V &v1, const bool asc) {
    if ((k0 != k1) && ((k0 < k1) != asc)) {
        const auto tmp_k = k0;
        k0 = k1;
        k1 = tmp_k;
        if constexpr (!keyonly) {
            const auto tmp_v = v0;
            v0 = v1;
            v1 = tmp_v;
        }
    }
}

/**
 * @brief One bitonic merge stage over runs of range lanes, _N keys per lane.
 *
 * Lane l holds positions _N * l onward. range 1 sorts within each lane; larger ranges exchange across lanes, then
 * within registers. Directions come from lane and position bits, so asc is unused. Every lane of the warp must
 * call it.
 */
template <class K, class V, unsigned _N, unsigned warp_size, bool keyonly = false>
__device__ inline void warp_merge_core(K k[2], V v[2], const std::uint32_t range, const bool asc) {
    if (_N == 1) {
        const auto lane_id = tidx() % warp_size;
        if (range == 1) {
            return;
        }

        const std::uint32_t b = range;
        for (std::uint32_t c = b / 2; c >= 1; c >>= 1) {
            const auto p = static_cast<bool>(lane_id & b) == static_cast<bool>(lane_id & c);
            swap_if_needed<K, V, keyonly>(k[0], v[0], c, p);
        }
    } else if (_N == 2) {
        constexpr unsigned N = 2;
        const auto lane_id = tidx() % warp_size;

        if (range == 1) {
            const auto p = ((lane_id & 1) == 0);
            swap_if_needed<K, V, keyonly>(k[0], v[0], k[1], v[1], p);
            return;
        }

        const std::uint32_t b = range;
        for (std::uint32_t c = b / 2; c >= 1; c >>= 1) {
            const auto p = static_cast<bool>(lane_id & b) == static_cast<bool>(lane_id & c);
#pragma unroll
            for (std::uint32_t i = 0; i < N; i++) {
                swap_if_needed<K, V, keyonly>(k[i], v[i], c, p);
            }
        }
        const auto p = ((lane_id & b) == 0);
        swap_if_needed<K, V, keyonly>(k[0], v[0], k[1], v[1], p);
    } else {
        constexpr unsigned N = _N;
        const auto lane_id = tidx() % warp_size;
        if (range == 1) {
            for (std::uint32_t b = 2; b <= N; b <<= 1) {
                for (std::uint32_t c = b / 2; c >= 1; c >>= 1) {
#pragma unroll
                    for (std::uint32_t i = 0; i < N; i++) {
                        std::uint32_t j = i ^ c;
                        if (i >= j)
                            continue;
                        const auto line_id = i + (N * lane_id);
                        const auto p = static_cast<bool>(line_id & b) == static_cast<bool>(line_id & c);
                        swap_if_needed<K, V, keyonly>(k[i], v[i], k[j], v[j], p);
                    }
                }
            }
            return;
        }

        const std::uint32_t b = range;
        for (std::uint32_t c = b / 2; c >= 1; c >>= 1) {
            const auto p = static_cast<bool>(lane_id & b) == static_cast<bool>(lane_id & c);
#pragma unroll
            for (std::uint32_t i = 0; i < N; i++) {
                swap_if_needed<K, V, keyonly>(k[i], v[i], c, p);
            }
        }
        const auto p = ((lane_id & b) == 0);
        for (std::uint32_t c = N / 2; c >= 1; c >>= 1) {
#pragma unroll
            for (std::uint32_t i = 0; i < N; i++) {
                std::uint32_t j = i ^ c;
                if (i >= j)
                    continue;
                swap_if_needed<K, V, keyonly>(k[i], v[i], k[j], v[j], p);
            }
        }
    }
}

/** @brief One bitonic merge stage of a warp-held sequence (warp_merge_core); every lane of the warp must call it. */
template <class K, class V, unsigned N, unsigned warp_size = 32, bool keyonly = false>
__device__ void warp_merge(K k[N], V v[N], unsigned range, const bool asc = true) {
    warp_merge_core<K, V, N, warp_size, keyonly>(k, v, range, asc);
}

/**
 * @brief Ascending bitonic sort of N * warp_size pairs held by one warp, N per lane.
 *
 * On return lane l holds sorted positions N * l to N * l + N - 1. All 32 lanes of the warp must call it; asc is
 * unused.
 */
template <class K, class V, unsigned N, unsigned warp_size = 32, bool keyonly = false>
__device__ void warp_sort(K k[N], V v[N], const bool asc = true) {
    for (std::uint32_t range = 1; range <= warp_size; range <<= 1) {
        warp_merge<K, V, N, warp_size, keyonly>(k, v, range, asc);
    }
}

/**
 * @brief warp_sort of one key per lane when only lanes below live hold keys and the rest hold one identical sentinel
 * no smaller than any key: stops at the first run covering the live lanes.
 *
 * Each stage sorts the run holding lane 0 ascending; later stages merge it with runs of sentinels and change nothing.
 * Every lane of the warp must call it, with the same live.
 */
template <class K, class V, bool keyonly = false>
__device__ void warp_sort_prefix(K k[1], V v[1], uint32_t live) {
    for (std::uint32_t range = 1; range <= WARP_SIZE; range <<= 1) {
        warp_merge<K, V, 1, WARP_SIZE, keyonly>(k, v, range);
        if (range >= live) break;
    }
}

/**
 * @brief Pack a candidate into one key ordered by distance, then node index.
 *
 * The distance bits are flipped so unsigned order matches float order, negative distances included; the index fills
 * the low half, so equal distances order by index whatever their input order.
 */
static __device__ __forceinline__ uint64_t pack_key(DISTANCE_T dist, INDEX_T index) {
    uint32_t bits = __float_as_uint(dist);
    bits ^= (bits & 0x80000000u) ? 0xffffffffu : 0x80000000u;
    return (static_cast<uint64_t>(bits) << 32) | index;
}

/** @brief Distance of a key made by pack_key, bit for bit. */
static __device__ __forceinline__ DISTANCE_T key_dist(uint64_t key) {
    uint32_t bits = static_cast<uint32_t>(key >> 32);
    bits ^= (bits & 0x80000000u) ? 0x80000000u : 0xffffffffu;
    return __uint_as_float(bits);
}

/*-------------------------------------------- sort and merge primitives --------------------------------------------*/
/**
 * @brief Sort the candidate buffer ascending by distance, equal distances by node index, in place with one
 * warp-bitonic sort.
 *
 * The order does not depend on the input order, which the phase-2 inserts leave to timing. Only warp 0 works; other
 * warps return at once. Requires CANDIDATE_BUFFER_SIZE <= N_1 * 32.
 * @param live candidates at the front of the buffer, the rest FLT_MAX / MAX_INDEX; one-key sorts stop once it is
 * covered
 * @param store sorted candidates written back, the rest left as they were
 */
template <unsigned N_1>
__device__ void candidate_by_bitonic_sort(
    INDEX_T *candidate_indices,
    DISTANCE_T *candidate_distances,
    uint32_t CANDIDATE_BUFFER_SIZE,
    uint32_t live = UINT32_MAX,
    uint32_t store = UINT32_MAX) {
    const unsigned lane_id = tidx() % 32;
    const unsigned warp_id = tidx() / 32;

    if (warp_id > 0)
        return;
    if (CANDIDATE_BUFFER_SIZE > N_1 * WARP_SIZE) {
        printf("CANDIDATE_BUFFER_SIZE must be <= %u\n", N_1 * WARP_SIZE);
        assert(false);
    }
    uint64_t key_1[N_1];
    INDEX_T unused[N_1];

    // load strided by lane; store below is blocked, lane l at positions N_1 * l onward
    for (unsigned i = 0; i < N_1; i++) {
        unsigned j = lane_id + (32 * i);
        key_1[i] = (j < CANDIDATE_BUFFER_SIZE) ? pack_key(candidate_distances[j], candidate_indices[j]) : pack_key(FLT_MAX, MAX_INDEX);
    }
    if constexpr (N_1 == 1) warp_sort_prefix<uint64_t, INDEX_T, true>(key_1, unused, live);
    else warp_sort<uint64_t, INDEX_T, N_1, 32, true>(key_1, unused);
    for (unsigned i = 0; i < N_1; i++) {
        unsigned j = (N_1 * lane_id) + i;
        if (j < CANDIDATE_BUFFER_SIZE && j < store) {
            candidate_distances[j] = key_dist(key_1[i]);
            candidate_indices[j] = static_cast<INDEX_T>(key_1[i]);
        }
    }
}

/**
 * @brief Sort the candidate buffer ascending by distance in place with cub::BlockRadixSort.
 *
 * Stable, so equal distances keep their input order; only buffers above 256 candidates take it, which the candidate
 * budget of at most THETA_MAX * PHASE2_KEEP (128) never produces. Thread t holds positions ITEMS_PER_THREAD * t
 * onward. Every thread of the BLOCK_WIDTH block must call it. Requires
 * candidate_buffer_size <= BLOCK_WIDTH * ITEMS_PER_THREAD. radix_scratch is the shared-memory TempStorage.
 */
template <unsigned ITEMS_PER_THREAD>
__device__ __noinline__ void candidate_by_radix_sort_impl(
    INDEX_T *candidate_indices,
    DISTANCE_T *candidate_distances,
    uint32_t candidate_buffer_size,
    void *radix_scratch) {
    using RadixSort = cub::BlockRadixSort<DISTANCE_T, BLOCK_WIDTH, ITEMS_PER_THREAD, INDEX_T>;
    typename RadixSort::TempStorage &temp_storage =
        *reinterpret_cast<typename RadixSort::TempStorage *>(radix_scratch);
    DISTANCE_T keys[ITEMS_PER_THREAD];
    INDEX_T values[ITEMS_PER_THREAD];
    for (unsigned i = 0; i < ITEMS_PER_THREAD; ++i) {
        const uint32_t pos = tidx() * ITEMS_PER_THREAD + i;
        if (pos < candidate_buffer_size) {
            keys[i] = candidate_distances[pos];
            values[i] = candidate_indices[pos];
        } else {
            keys[i] = FLT_MAX;
            values[i] = MAX_INDEX;
        }
    }
    RadixSort(temp_storage).Sort(keys, values);
    for (unsigned i = 0; i < ITEMS_PER_THREAD; ++i) {
        const uint32_t pos = tidx() * ITEMS_PER_THREAD + i;
        if (pos < candidate_buffer_size) {
            candidate_distances[pos] = keys[i];
            candidate_indices[pos] = values[i];
        }
    }
}

/**
 * @brief Block radix sort of candidate buffers above 256, with 1, 2, 4, or 8 items per thread.
 *
 * Asserts candidate_buffer_size <= 8 * BLOCK_WIDTH. Every thread of the block must call it.
 * @param radix_scratch shared-memory scratch sized by candidate_radix_sort_scratch_bytes
 */
static __device__ __noinline__ void candidate_by_radix_sort(
    INDEX_T *candidate_indices,
    DISTANCE_T *candidate_distances,
    uint32_t candidate_buffer_size,
    void *radix_scratch) {
    const uint32_t items_per_thread =
        (candidate_buffer_size + BLOCK_WIDTH - 1) / BLOCK_WIDTH;
    if (items_per_thread <= 1) {
        candidate_by_radix_sort_impl<1>(candidate_indices, candidate_distances,
                                        candidate_buffer_size, radix_scratch);
    } else if (items_per_thread <= 2) {
        candidate_by_radix_sort_impl<2>(candidate_indices, candidate_distances,
                                        candidate_buffer_size, radix_scratch);
    } else if (items_per_thread <= 4) {
        candidate_by_radix_sort_impl<4>(candidate_indices, candidate_distances,
                                        candidate_buffer_size, radix_scratch);
    } else {
        assert(items_per_thread <= 8);
        candidate_by_radix_sort_impl<8>(candidate_indices, candidate_distances,
                                        candidate_buffer_size, radix_scratch);
    }
}

/**
 * @brief Sort the first iteration's unsorted beam in place with one warp-bitonic sort.
 *
 * Every lane of one warp must call it (warp 0 in topk_candidate_bitonic_sort_and_merge). topk <= ROWS * WARP_SIZE.
 */
template <unsigned ROWS>
static __device__ __forceinline__ void sort_beam(INDEX_T *indices, DISTANCE_T *distances, uint32_t topk) {
    const unsigned lane = lane_idx();
    DISTANCE_T key[ROWS];
    INDEX_T id[ROWS];

    // load row by row; after the sort lane l holds positions ROWS * l onward
#pragma unroll
    for (unsigned r = 0; r < ROWS; ++r) {
        const unsigned p = r * WARP_SIZE + lane;
        key[r] = p < topk ? distances[p] : FLT_MAX;
        id[r] = p < topk ? indices[p] : MAX_INDEX;
    }
    warp_sort<DISTANCE_T, INDEX_T, ROWS>(key, id);

    // store only once every lane has loaded
    __syncwarp();
#pragma unroll
    for (unsigned r = 0; r < ROWS; ++r) {
        const unsigned p = lane * ROWS + r;
        if (p < topk) {
            distances[p] = key[r];
            indices[p] = id[r];
        }
    }
}

/**
 * @brief Merge sorted candidates into a sorted beam of ROWS rows, position = row * WARP_SIZE + lane; warp w owns row w.
 *
 * Bitonic strides of WARP_SIZE and more pair entries of one lane's column: each thread reads its column's keys and
 * halves it per stride down to its own row, carrying the source slot, and reads the id only for the winner; strides
 * 16 to 1 stay in the row and warp_merge finishes them. One entry per thread keeps the registers of the calling
 * kernel free, which needs ROWS <= BLOCK_WARPS. With ROWS > 1 every warp of the block must call it.
 * indices / distances hold the beam (topk <= ROWS * WARP_SIZE), then the sorted candidates, of which the first
 * usable (<= topk) can enter the beam.
 */
template <unsigned ROWS>
static __device__ __forceinline__ void merge_columns(INDEX_T *indices, DISTANCE_T *distances, uint32_t usable,
                                                    uint32_t topk) {
    static_assert((ROWS & (ROWS - 1)) == 0 && ROWS <= BLOCK_WARPS);
    constexpr unsigned PADDED = ROWS * WARP_SIZE;
    const unsigned lane = lane_idx();
    const unsigned row = warp_idx();
    const unsigned p = row * WARP_SIZE + lane;
    DISTANCE_T key = FLT_MAX;
    INDEX_T id = MAX_INDEX;

    if (row < ROWS) {
        // [1] this lane's column keys and slots; an entry facing a reversed candidate keeps the smaller, making the
        // beam bitonic; padding has slot UINT32_MAX
        DISTANCE_T col[ROWS];
        uint32_t slot[ROWS];
#pragma unroll
        for (unsigned r = 0; r < ROWS; ++r) {
            const unsigned q = r * WARP_SIZE + lane;
            const unsigned c = PADDED - 1 - q;
            col[r] = q < topk ? distances[q] : FLT_MAX;
            slot[r] = q < topk ? q : UINT32_MAX;
            if (c < usable && col[r] > distances[topk + c]) {
                col[r] = distances[topk + c];
                slot[r] = topk + c;
            }
        }

        // [2] strides PADDED / 2 down to WARP_SIZE, keeping the half of the column that holds this row
#pragma unroll
        for (unsigned stride = ROWS / 2; stride > 0; stride >>= 1) {
#pragma unroll
            for (unsigned i = 0; i < stride; ++i) {
                swap_if_needed(col[i], slot[i], col[i + stride], slot[i + stride], true);
                if (row & stride) {
                    col[i] = col[i + stride];
                    slot[i] = slot[i + stride];
                }
            }
        }

        // [3] the winner's id, then strides WARP_SIZE / 2 down to 1 in the row
        key = col[0];
        if (slot[0] != UINT32_MAX) id = indices[slot[0]];
        warp_merge<DISTANCE_T, INDEX_T, 1>(&key, &id, WARP_SIZE);
    }

    // [4] store once every merging warp has read the old beam
    if constexpr (ROWS > 1) __syncthreads();
    else __syncwarp();
    if (row < ROWS && p < topk) {
        distances[p] = key;
        indices[p] = id;
    }
}

/**
 * @brief Sort the candidates and merge them into the beam with warp-bitonic steps; serves beams up to N_2 * 32.
 *
 * The beam occupies the first internal_topk slots, the candidates follow. Warp 0 sorts the candidates and, when
 * first is set, the beam; warps 0 to N_2 - 1 then merge, one row each. With N_2 == 1 the other warps return at
 * once; with N_2 > 1 every warp of the block must call it. Requires CANDIDATE_BUFFER_SIZE <= N_1 * 32 and
 * N_2 <= BLOCK_WARPS.
 * @param live candidates at the front of the buffer, the rest FLT_MAX / MAX_INDEX; one-key sorts stop once it is
 * covered
 */
template <unsigned N_1, unsigned N_2>
__device__ __forceinline__ void topk_candidate_bitonic_sort_and_merge(
    INDEX_T *result_indices_ptr,
    DISTANCE_T *result_distances_ptr,
    uint32_t CANDIDATE_BUFFER_SIZE,
    uint32_t internal_topk,
    bool first,
    uint32_t live = UINT32_MAX) {
    INDEX_T *cids = result_indices_ptr + internal_topk;
    DISTANCE_T *ckeys = result_distances_ptr + internal_topk;
    const uint32_t usable = CANDIDATE_BUFFER_SIZE < internal_topk ? CANDIDATE_BUFFER_SIZE : internal_topk;

    if (N_2 == 1 && warp_idx() > 0) return;
    candidate_by_bitonic_sort<N_1>(cids, ckeys, CANDIDATE_BUFFER_SIZE, live, usable);
    if (first && warp_idx() == 0) sort_beam<N_2>(result_indices_ptr, result_distances_ptr, internal_topk);
    if constexpr (N_2 > 1) __syncthreads();
    else __syncwarp();

    merge_columns<N_2>(result_indices_ptr, result_distances_ptr, usable, internal_topk);
}

/**
 * @brief Beam entries among the first `diag` outputs of the stable merge, beam first on ties.
 *
 * A lower-bound search on a monotone predicate, so every diagonal gets the same canonical split even through runs of
 * equal distances. count is the candidate run length.
 */
static __device__ __forceinline__ int merge_split(
    const DISTANCE_T *beam, int topk, const DISTANCE_T *cand, int count, int diag) {
    int low = max(0, diag - count);
    int high = min(diag, topk);
    while (low < high) {
        const int mid = (low + high) >> 1;
        if (beam[mid] <= cand[diag - 1 - mid]) {
            low = mid + 1;
        } else {
            high = mid;
        }
    }
    return low;
}

/**
 * @brief Merge the sorted candidate run, stored after the beam, into the sorted beam in place, OUTS consecutive
 * outputs per thread.
 *
 * Output o comes from beam position at most o, so windows of OUTS * blockDim outputs are merged from the end of the
 * beam backwards: each window reads only positions below those already written. One barrier per window avoids a
 * scratch copy of the beam. Each thread searches the merge diagonal once for its first output, then advances the
 * winning input for the next ones. Every thread of the block must call it; it ends with a barrier.
 */
template <int OUTS>
static __device__ inline void mergepath_windows(
    INDEX_T *indices, DISTANCE_T *distances, uint32_t candidates, uint32_t topk) {
    const INDEX_T *candindex = indices + topk;
    const DISTANCE_T *canddist = distances + topk;
    const int total = static_cast<int>(topk);
    const int count = static_cast<int>(candidates);
    const int wide = OUTS * static_cast<int>(blockDim.x);
    for (int base = ((total - 1) / wide) * wide; base >= 0; base -= wide) {
        // [1] pick this thread's outputs while the positions they depend on are still unwritten; an
        // output whose beam entry is not above the smallest candidate keeps it
        const int first = base + OUTS * static_cast<int>(tidx());
        bool moved[OUTS];
        INDEX_T keepindex[OUTS];
        DISTANCE_T keepdist[OUTS];
        bool any = false;
#pragma unroll
        for (int k = 0; k < OUTS; ++k) {
            moved[k] = first + k < total && count > 0 && distances[first + k] > canddist[0];
            any |= moved[k];
        }
        if (any) {
            int top = merge_split(distances, total, canddist, count, first);
            int cand = first - top;
#pragma unroll
            for (int k = 0; k < OUTS; ++k) {
                const bool fromtop = cand >= count || (top < total && distances[top] <= canddist[cand]);
                keepdist[k] = fromtop ? distances[top] : canddist[cand];
                keepindex[k] = fromtop ? indices[top] : candindex[cand];
                top += fromtop;
                cand += !fromtop;
            }
        }
        __syncthreads();

        // [2] the next window reads only below base, so this write overlaps its reads safely
#pragma unroll
        for (int k = 0; k < OUTS; ++k) {
            if (moved[k]) {
                distances[first + k] = keepdist[k];
                indices[first + k] = keepindex[k];
            }
        }
    }
    __syncthreads();
}

/**
 * @brief Merge the sorted candidate run into the sorted beam in place; beams above blockDim take two outputs per
 * thread, halving the windows and their barriers. Every thread of the block must call it; it ends with a barrier.
 */
static __device__ inline void merge_path(
    INDEX_T *indices, DISTANCE_T *distances, uint32_t candidates, uint32_t topk) {
    if (topk > blockDim.x) {
        mergepath_windows<2>(indices, distances, candidates, topk);
    } else {
        mergepath_windows<1>(indices, distances, candidates, topk);
    }
}
