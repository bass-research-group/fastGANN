// Search the SIFT1M index in sift/index with a config file, and write the recall–QPS curve to sift/sift.csv.
#include <fastgann/fastgann.hpp>

#include <cstdint>
#include <cstdio>
#include <exception>
#include <stdexcept>
#include <string>
#include <vector>

int main(int argc, char** argv) try {
    if (argc > 2) {
        std::fprintf(stderr, "Usage: %s [config]\n", argv[0]);
        return 1;
    }
    const std::string config = argc == 2 ? argv[1] : "../configs/fastgann-gpu.config";
    fastgann::Params params = fastgann::load_params(config);
    fastgann::Index index = fastgann::load("sift/index", params);
    const auto queries = fastgann::read_vectors("sift/sift_query.fvecs");
    const auto truth = fastgann::read_groundtruth("sift/sift_groundtruth.ivecs");

    std::FILE* csv = std::fopen("sift/sift.csv", "w");
    if (csv == nullptr) throw std::runtime_error("Cannot write sift/sift.csv");
    std::fprintf(csv, "k,beam,recall,qps\n");
    for (int beam : {100, 128, 256, 384, 512, 640, 768, 896, 1024}) {
        params.search.k = 100;     // results per query
        params.search.beam = beam;  // a wider beam gives higher recall and a slower search
        params.search.warmup = 2;   // untimed searches first
        params.search.repeat = 3;   // timed searches; the report gives their median
        std::vector<uint32_t> ids(queries.n * params.search.k);
        std::vector<float> dists(queries.n * params.search.k);
        fastgann::SearchStats stats;
        index.search(queries.data.data(), queries.n, params.search, ids.data(), dists.data(), &stats);
        std::printf("\n");  // report prints the beam
        const fastgann::Report result = fastgann::report(ids.data(), queries.n, params.search.k, stats, &truth);
        std::fprintf(csv, "%d,%d,%.4f,%.1f\n", params.search.k, beam, result.recall, result.qps);
    }
    std::fclose(csv);
    std::printf("\nWrote sift/sift.csv\n");
} catch (const std::exception& error) {
    std::fprintf(stderr, "search: %s\n", error.what());
    return 1;
}
