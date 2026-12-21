#pragma once

#include <cstdint>

/** @brief Node index, used for graph ids and search results on host and GPU. */
typedef uint32_t INDEX_T;

/** @brief Distance type of the search and its results. */
typedef float DISTANCE_T;

/** @brief Slots, in seconds, of a shard's TIMER_COUNT consecutive entries in GpuIndex::search's elapsed array. */
enum Timer : int { TIMER_QUERY_TRANSFER = 0, TIMER_SEARCH = 1, TIMER_RESULT_COPY = 2, TIMER_COUNT = 3 };

/**
 * @brief Where QuantizedPrunedBeamSearch reads raw vectors and adjacency lists. FETCH_RESIDENT: whole index on the GPU.
 * FETCH_DIRECT: a cached node from its GPU slot, a missed one from mapped host memory, its list read with its vector
 * into a list buffer for later expansion. FETCH_DELAYED: as direct, but a missed vector is deferred until expansion.
 */
enum Fetch : int { FETCH_RESIDENT = 0, FETCH_DIRECT = 1, FETCH_DELAYED = 2 };

/** @brief Distance metric: squared L2 or negated inner product. */
enum MetricType { METRIC_L2, METRIC_IP };

