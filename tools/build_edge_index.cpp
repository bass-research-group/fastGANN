// Build a graph's per-edge index for the CPU search, through fastgann::build_edge_index.

#include <cstdio>
#include <cstdlib>
#include <exception>
#include <string>

#include "fastgann/fastgann.hpp"

int main(int argc, char** argv) {
    const auto usage = [&] {
        std::fprintf(stderr,
                     "Usage: %s <base.fvecs|base.bvecs> <graph> <out.index> [-quantizer rabitq|pq] [-threads 0]\n"
                     "  rabitq (default): 1 bit per dimension of each edge; pq: 4 bits per 4 dimensions\n"
                     "  -threads 0 uses all cores\n",
                     argv[0]);
        return 1;
    };
    if (argc < 4 || (argc - 4) % 2 != 0) return usage();
    fastgann::Vectors vectors;
    vectors.path = argv[1];
    vectors.type = vectors.path.ends_with(".bvecs") ? fastgann::DataType::Uint8 : fastgann::DataType::Float32;
    fastgann::EdgeIndexParams params;
    for (int i = 4; i < argc; i += 2) {
        const std::string flag = argv[i], value = argv[i + 1];
        bool ok = true;
        if (flag == "-quantizer") {
            if (value == "rabitq") params.quantizer = fastgann::Quantizer::RaBitQ;
            else if (value == "pq") params.quantizer = fastgann::Quantizer::PQ;
            else ok = false;
        } else if (flag == "-threads") {
            char* end = nullptr;
            const long threads = std::strtol(value.c_str(), &end, 10);
            ok = end != value.c_str() && *end == '\0' && threads >= 0 && threads <= 1000000;
            params.threads = static_cast<int>(threads);
        } else {
            std::fprintf(stderr, "Unknown flag %s\n", flag.c_str());
            return usage();
        }
        if (!ok) {
            std::fprintf(stderr, "Invalid %s value: %s\n", flag.c_str(), value.c_str());
            return 1;
        }
    }
    try {
        fastgann::set_log_level(fastgann::LogLevel::info);
        fastgann::build_edge_index(vectors, argv[2], argv[3], params);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
    std::printf("Wrote %s\n", argv[3]);
    return 0;
}
