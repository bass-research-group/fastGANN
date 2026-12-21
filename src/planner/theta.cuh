#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>

#include "common/cuda_check.hpp"
#include "common/log.hpp"
#include "planner/search_config.cuh"

/** @brief Fixed cost of a phase-2 iteration in microseconds, calibrated on searches at fixed theta. */
static constexpr double THETA_ALPHA = 2.0;
/** @brief Bytes a neighbor reads beside its code: factors and id. */
static constexpr double NEIGHBOR_BYTES = 8.0 + 4.0;
/** @brief Smallest phase-2 theta the planner scores. */
static constexpr int PLANNED_THETA_MIN = 8;
/** @brief Largest padded beam an automatic four-warp launch serves. */
static constexpr int NARROW_BEAM = 256;

/** @brief One runtime theta and its launch resources. */
struct ThetaPlan {
    int theta;                // parents per phase-2 iteration
    int bit_len;              // visited hash bit length
    uint32_t bytes;           // dynamic shared memory per block
    int ctas_per_sm;          // from the occupancy API, 0 when this theta does not fit
    int width = BLOCK_WIDTH;  // threads per block, BLOCK_WIDTH or NARROW_WIDTH
};

/** @brief The search a launch is planned for: kernel and shape. */
struct ThetaSearch {
    const void* kernel;
    int raw_dim;
    int code_dim;      // dimension expander_bytes counts code bits over, the subspaces of PQ
    int query_dim;     // RaBitQ int8 query dimension (node_paddim), 0 for the others; past one four-warp packing pass
                       // (2048) the launch keeps eight warps
    double row_bytes;  // bytes of one raw-vector row
    int beam_size;
    int degree;
    int code_bits;     // per dimension
    QuantType family;
    int num_queries;
    bool long_lists;   // whether the parents' lists take dynamic shared memory (long_lists_offset)
    bool trace = false;  // GpuLoadParams::theta_trace: print the width choice, every candidate and the prediction
};

/**
 * @brief DRAM bytes of one expander: degree codes with their factors and ids, and the raw rows of its pruning
 * survivors, (1 - rho_hat) * degree = PHASE2_KEEP in phase 2, read for exact distances.
 */
static double expander_bytes(int degree, int codedim, int bits, double rowbytes) {
    return degree * (bits * codedim / 8.0 + NEIGHBOR_BYTES) + PHASE2_KEEP * rowbytes;
}

/** @brief Peak memory bandwidth of a device in GB/s, from its memory clock and bus width. */
static double mem_bandwidth(int device) {
    int mem_clock = 0;
    int bus_width = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&mem_clock, cudaDevAttrMemoryClockRate, device));
    CUDA_CHECK(cudaDeviceGetAttribute(&bus_width, cudaDevAttrGlobalMemoryBusWidth, device));
    return 2.0 * mem_clock * bus_width / 8.0 / 1e6;
}

/**
 * @brief Raise the kernel's maximum dynamic shared memory on the current device to the most the device allows next to
 * its static shared memory, and return that maximum. The limit is only ever raised to this one value, never lowered
 * to a launch's size, so shards that share a GPU and launch the kernel at once never find it below their own size.
 */
static uint32_t open_dynamic_shared(const void* kernel, const cudaDeviceProp& prop) {
    cudaFuncAttributes attr{};
    CUDA_CHECK(cudaFuncGetAttributes(&attr, kernel));
    const size_t optin = prop.sharedMemPerBlockOptin;
    const uint32_t limit = attr.sharedSizeBytes < optin ? static_cast<uint32_t>(optin - attr.sharedSizeBytes) : 0;
    CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(limit)));
    return limit;
}

/**
 * @brief Plan one theta at one block width: visited hash size, dynamic shared memory and resident blocks per SM.
 * ctas_per_sm is 0 when theta is outside [PHASE1_THETA, THETA_MAX] or the shared memory exceeds max_dynamic, the
 * kernel's limit from open_dynamic_shared.
 */
static ThetaPlan theta_plan(const void* kernel, uint32_t max_dynamic, int threads, int dim, int beam, int degree,
                           int bits, QuantType quant, int code_dim, int theta, bool long_lists) {
    ThetaPlan plan{theta, 0, 0, 0};
    plan.width = threads;
    if (theta < PHASE1_THETA || theta > THETA_MAX) return plan;
    const uint32_t padded_beam = effective_sort_beam_size(beam);
    // keys inserted per iteration: only kept children enter the visited hash
    const uint32_t keys = std::max<uint32_t>(theta * PHASE2_KEEP, PHASE1_KEEP);
    // visited hash: twice the padded beam rounded up to a power of two, at least 2^10 slots, 2^11 above 32 keys
    const int floor_bitln = keys <= 32 ? 10 : 11;
    plan.bit_len = std::max(floor_bitln, __builtin_ctz(round_up_power2_u32(2 * padded_beam)));
    plan.bytes = calculate_shared_mem_size(dim, beam, degree, plan.bit_len, bits, quant, code_dim, theta, long_lists);
    if (plan.bytes > max_dynamic) return plan;
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&plan.ctas_per_sm, kernel, threads, plan.bytes));
    return plan;
}

/**
 * @brief Phase-2 microseconds per expansion of one query, divided over the queries resident at once.
 *
 * A query needs beam (1 + theta / beam) expansions in about beam / theta iterations, leaving out the final partial
 * one. Each iteration costs alpha (us), and each expansion costs tvar = resident * bytes / bandwidth (GB/s), the memory
 * time of one expander sharing the bandwidth with the other resident queries. Dropping the beam factor common to every
 * theta and dividing by resident gives (alpha / theta + (1 + theta / beam) tvar) / resident.
 */
static double theta_cost(int beam, int theta, double bytes, double resident, double bandwidth, double alpha) {
    const double tvar = resident * bytes / (1000.0 * bandwidth);
    const double extra = 1.0 + static_cast<double>(theta) / beam;
    return (alpha / theta + extra * tvar) / resident;
}

/**
 * @brief Plan the launch: block width first, then theta and visited hash at that width.
 *
 * A padded beam within NARROW_BEAM sorts and merges without eight warps, so four warps cost little per query and pay
 * off by fitting more queries at once; they are used when the batch is larger than eight warps hold at the smallest
 * theta and the query packing and candidate buffer fit four warps. Each theta is then planned at that width with its
 * own residency (shared memory grows with theta), and the lowest theta_cost wins, the smaller theta on a tie. Throws
 * std::runtime_error when no theta fits.
 */
static ThetaPlan plan_launch(const ThetaSearch& search, int device, const cudaDeviceProp& prop) {
    // [1] block width
    const int sms = prop.multiProcessorCount;
    const int padded = static_cast<int>(effective_sort_beam_size(static_cast<uint32_t>(search.beam_size)));
    const uint32_t max_dynamic = open_dynamic_shared(search.kernel, prop);
    if (search.family == QUANT_PQ) {
        const size_t table = pq_table_bytes(search.code_bits, search.code_dim);
        const size_t query = size_t(search.code_dim) * pq_width(search.raw_dim, search.code_dim) * sizeof(float);
        if (table + query > max_dynamic) {
            throw std::runtime_error("The PQ table (" + std::to_string(table) + " bytes) and query (" +
                                     std::to_string(query) + " bytes) exceed the " + std::to_string(max_dynamic) +
                                     " bytes of shared memory a block gets on this GPU: use fewer subspaces");
        }
    }
    auto sized = [&](int theta, int width) {
        return theta_plan(search.kernel, max_dynamic, width, search.raw_dim, search.beam_size, search.degree,
                          search.code_bits, search.family, search.code_dim, theta, search.long_lists);
    };
    constexpr bool has_narrow_width = NARROW_WIDTH < BLOCK_WIDTH;
    auto fits_narrow = [&](int theta) {
        const uint32_t buffer = round_up_power2_u32(candidate_buffer_capacity(search.degree, theta));
        return padded <= NARROW_BEAM && buffer <= NARROW_WIDTH &&
               search.query_dim <= 4 * NODE_PACK_WORDS * NARROW_WIDTH;
    };
    int width = BLOCK_WIDTH;
    if (has_narrow_width && fits_narrow(PLANNED_THETA_MIN)) {
        const int wide = sized(PLANNED_THETA_MIN, BLOCK_WIDTH).ctas_per_sm;
        if (search.num_queries > sms * wide) width = NARROW_WIDTH;
        if (search.trace) {
            log_trace("Theta trace: block width %d (padded beam=%d, queries=%d, eight-warp resident at theta %d=%d)\n",
                     width, padded, search.num_queries, PLANNED_THETA_MIN, sms * wide);
        }
    }
    const bool narrow = has_narrow_width && width == NARROW_WIDTH;
    auto candidate = [&](int theta) {
        if (narrow && !fits_narrow(theta)) {
            ThetaPlan none{theta, 0, 0, 0};
            none.width = width;
            return none;
        }
        return sized(theta, width);
    };

    // [2] theta: the lowest cost over the power-of-two candidates at this width
    ThetaPlan plan{};
    const double bandwidth = mem_bandwidth(device);
    const double bytes = expander_bytes(search.degree, search.code_dim, search.code_bits, search.row_bytes);
    int theta = PLANNED_THETA_MIN;
    while (theta <= THETA_MAX / 2) theta *= 2;
    double best = HUGE_VAL;
    for (; theta >= PLANNED_THETA_MIN; theta /= 2) {
        const ThetaPlan option = candidate(theta);
        if (option.ctas_per_sm == 0) continue;
        const int resident = std::min(sms * option.ctas_per_sm, search.num_queries);
        const double cost = theta_cost(search.beam_size, theta, bytes, resident, bandwidth, THETA_ALPHA);
        if (search.trace) {
            log_trace("Theta trace: candidate theta=%d hash=%u shared=%u blocks=%d resident=%d cost_us=%.9f width=%d\n",
                     theta, hashtable_get_size(option.bit_len), option.bytes, option.ctas_per_sm, resident, cost, option.width);
        }
        if (cost <= best) {
            best = cost;
            plan = option;
        }
    }
    if (search.trace && plan.ctas_per_sm != 0) {
        log_trace("Theta trace: predicted theta=%d width=%d (bandwidth=%.0f GB/s, resident=%d, expander bytes=%.0f, "
                 "code_dim=%d)\n", plan.theta, plan.width, bandwidth, std::min(sms * plan.ctas_per_sm, search.num_queries), bytes,
                 search.code_dim);
    }
    if (search.long_lists && plan.ctas_per_sm == 0) {
        throw std::runtime_error("The neighbor lists of degree " + std::to_string(search.degree) + " do not fit the GPU's shared "
                                 "memory out-of-core; search in memory or use a graph of a smaller degree");
    }
    if (narrow && plan.ctas_per_sm == 0)
        throw std::runtime_error("Four-warp launch exceeds the beam, candidate, or query packing capacity");
    if (plan.ctas_per_sm == 0) throw std::runtime_error("No feasible theta allocation for this search");

    return plan;
}
