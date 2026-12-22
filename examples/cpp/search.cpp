// Search SIFT1M with the index files that build made, on the GPU or the CPU, and write the recall–QPS curve.
#include "sift_files.hpp"

#include <cstdint>
#include <cstdio>
#include <exception>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

int main(int argc, char** argv) try {
    const std::string_view mode = argc == 2 ? argv[1] : "";
    const bool out_of_core = mode == "out-of-core", cpu = mode == "cpu";
    if (argc > 2 || (argc == 2 && !out_of_core && !cpu)) {
        std::fprintf(stderr, "Usage: %s [out-of-core | cpu]\n", argv[0]);
        return 1;
    }

    const auto queries = fastgann::read_vectors(sift::query_path);
    const auto truth = fastgann::read_groundtruth(sift::truth_path);
    constexpr int k = 100;  // results per query
    constexpr int beams[] = {100, 128, 256, 384, 512, 640, 768, 896, 1024};
    std::vector<uint32_t> ids(queries.n * k);
    std::vector<float> dists(queries.n * k);

    // Search at each beam and write one CSV row per beam; a GpuIndex and a CpuIndex search the same way.
    const auto sweep = [&](auto& index, auto params) {
        if (queries.dim != index.dim()) throw std::runtime_error("Query and base dimensions differ");
        std::FILE* csv = std::fopen(sift::csv_path.c_str(), "w");
        if (csv == nullptr) throw std::runtime_error("Cannot write " + sift::csv_path);
        std::fprintf(csv, "k,beam,recall,qps\n");
        for (int beam : beams) {
            params.k = k;         // results per query
            params.beam = beam;   // beam size, at least k
            params.warmup = 2;    // untimed searches first
            params.repeat = 3;    // timed searches, with the median in stats.seconds
            fastgann::SearchStats stats;
            index.search(queries.data.data(), queries.n, params, ids.data(), dists.data(), &stats);
            const double recall = fastgann::recall(ids.data(), queries.n, k, truth);
            const double qps = queries.n / stats.seconds;
            std::printf("beam %4d  recall %.2f%%  %.0f QPS\n", beam, recall, qps);
            std::fprintf(csv, "%d,%d,%.4f,%.1f\n", k, beam, recall, qps);
        }
        std::fclose(csv);
        std::printf("Wrote %s\n", sift::csv_path.c_str());
    };

    if (cpu) {
        std::printf("Loading %s and %s for the CPU search\n", sift::graph_path().c_str(),
                    sift::codebook_path().c_str());
        auto index = fastgann::CpuIndex::load_node(sift::base(), sift::graph_path(), sift::codebook_path());
        fastgann::CpuSearchParams params;
        params.threads = 0;  // CPU threads, 0 for all
        sweep(index, params);
        return 0;
    }
    fastgann::Shard shard{.vectors = sift::base(), .graph = sift::graph_path(), .codebook = sift::codebook_path()};
    fastgann::GpuLoadParams load_params;
    if (out_of_core) {
        shard.cache_rank = sift::cache_rank_path();
        load_params.placement = fastgann::Placement::OutOfCore;  // keep raw vectors and lists in host memory
        load_params.cache.cache_gib = 4.0;                       // GiB for the GPU cache, or fastgann::MAX_CACHE
        load_params.cache.miss = fastgann::CacheMiss::Direct;    // read a cache miss when scoring the node
        load_params.cache.rank = sift::cache_rank_params();      // the rule the saved rank was built with
    }
    std::printf("Loading %s and %s\n", shard.graph.c_str(), shard.codebook.c_str());
    auto index = fastgann::GpuIndex::load({shard}, load_params);
    std::printf("Placement: %s\n", index.placement() == fastgann::Placement::OutOfCore ? "out-of-core" : "in memory");
    sweep(index, fastgann::GpuSearchParams{});
} catch (const std::exception& error) {
    std::fprintf(stderr, "search: %s\n", error.what());
    return 1;
}
