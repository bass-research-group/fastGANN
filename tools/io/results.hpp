#pragma once

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <unordered_set>

#include "common/log.hpp"

/** @brief One benchmark row for console and CSV output. */
struct RunStats {
    double runtime = 0.0;       // max shard search time, seconds
    double latency = 0.0;       // milliseconds per query
    double throughput = 0.0;    // queries per second
    double recall = 0.0;        // recall@K, percent
};

/**
 * @brief Print one result line at every verbosity level; K and the beam are on the sweep point's header line above it.
 * @param stats measured runtime, latency, throughput and recall
 */
static inline void print_result(const RunStats& stats) {
    std::printf("Result: recall=%.4f qps=%.1f search_ms=%.6f latency_ms=%.6f\n", stats.recall, stats.throughput,
                stats.runtime * 1000.0, stats.latency);
}

/**
 * @brief Compute recall of row-major top-k results against ground truth, counting each distinct predicted ID once per
 * query among the first min(topk, gt_k) ground-truth IDs.
 *
 * fastgann_bench reports this recall for the merged shard results.
 *
 * @tparam T predicted ID type
 * @param predicted nq x topk predicted IDs
 * @param groundtruth nq x gt_k ground-truth IDs
 * @param nq number of queries
 * @param topk predicted IDs per query
 * @param gt_k ground-truth IDs per query
 * @return matched count divided by nq * topk
 */
template <typename T>
float compute_recall_dedup(const T *predicted, const int *groundtruth, size_t nq, int topk, int gt_k) {
    size_t correct = 0;
    const int eval_k = std::min(topk, gt_k);
    for (size_t i = 0; i < nq; ++i) {
        std::unordered_set<int> final_set;
        final_set.reserve(static_cast<size_t>(topk));
        for (int j = 0; j < topk; ++j) {
            int pred = int(predicted[i * topk + j]);
            if (!final_set.insert(pred).second) {
                continue;
            }
            for (int k = 0; k < eval_k; ++k) {
                int gt = groundtruth[i * gt_k + k];
                if (pred == gt) {
                    ++correct;
                    break;
                }
            }
        }
    }
    return float(correct) / (nq * topk);
}

/**
 * @brief Append one result row to a CSV file, writing the header when the file is new.
 * @param filename CSV path
 * @param k top-K of the run
 * @param beam beam size of the run
 * @param stats measured runtime, latency, throughput and recall
 */
inline void append_run_stats_to_csv(const std::string &filename, int k, int beam, const RunStats &stats) {
    bool file_exists = std::filesystem::exists(filename);

    std::ofstream out(filename, std::ios::app);
    if (!out.is_open()) {
        log_warn("Cannot open CSV file %s; no row written\n", filename.c_str());
        return;
    }

    if (!file_exists) {
        out << "TopK,"
            << "Beam_size,"
            << "Runtime,"
            << "Latency,"
            << "Throughput,"
            << "Recall\n";
    }

    out << k << ","
        << beam << ","
        << stats.runtime << ","
        << stats.latency << ","
        << stats.throughput << ","
        << stats.recall << "\n";

    out.close();
}
