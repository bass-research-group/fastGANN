#pragma once
// Timing of one search launch: untimed warmup runs, then the median of the timed runs.

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

#include "common/cuda_check.hpp"
#include "common/log.hpp"

/**
 * @brief Median seconds of repeat timed runs of launch (one complete device search), after warmup untimed runs that
 * keep lazy module loading and cold caches out. Each run sits between device synchronizations.
 * @param repeat at least 1; with an even count the upper median is returned
 */
template <typename LAUNCH>
static double timed_search(LAUNCH launch, int warmup = 2, int repeat = 3) {
    if (warmup < 0 || repeat < 1) throw std::invalid_argument("Timing needs warmup >= 0 and repeat >= 1");
    std::vector<double> times(static_cast<size_t>(repeat));
    for (int run = -warmup; run < repeat; ++run) {
        CUDA_CHECK(cudaDeviceSynchronize());
        const auto start = std::chrono::steady_clock::now();
        launch();
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
        const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        if (run >= 0) times[run] = seconds;
    }

    // one log call, so parallel shards do not interleave
    std::string repeats;
    for (const double seconds : times) repeats += " " + std::to_string(seconds * 1000.0);
    log_debug("Timing: %d warmups, repeats%s ms\n", warmup, repeats.c_str());
    std::sort(times.begin(), times.end());
    return times[repeat / 2];
}
