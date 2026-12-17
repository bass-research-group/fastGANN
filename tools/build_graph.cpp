// Build a graph of base vectors and save it, through fastgann::build_graph.

#include <cstdio>
#include <cstdlib>
#include <exception>
#include <iterator>
#include <string>

#include "fastgann/fastgann.hpp"

int main(int argc, char** argv) {
    const auto usage = [&] {
        std::fprintf(stderr,
                     "Usage: %s <base.fvecs|base.bvecs> <out.graph> [symphonyqg|diskann|cagra] [degree] [ef]\n"
                     "          [iterations] [threads] [-alpha A] [-intermediate D]\n"
                     "  An L2 graph by SymphonyQG's builder (the default), DiskANN's or CAGRA's: degree (default 32) is a\n"
                     "  multiple of 32 for SymphonyQG, 2 or more for the others; ef (default 400) candidates per node, not\n"
                     "  used by CAGRA;\n"
                     "  iterations (default 3) SymphonyQG's refinement passes; threads (default 0: all CPU threads);\n"
                     "  alpha (default 1.2) DiskANN's pruning slack; intermediate (default 128) CAGRA's degree before\n"
                     "  pruning.\n",
                     argv[0]);
        return 1;
    };
    if (argc < 3) return usage();
    fastgann::Vectors vectors;
    vectors.path = argv[1];
    vectors.type = vectors.path.ends_with(".bvecs") ? fastgann::DataType::Uint8 : fastgann::DataType::Float32;
    fastgann::GraphBuilder builder = fastgann::GraphBuilder::SymphonyQG;
    const std::string name = argc > 3 ? argv[3] : "";
    if (name == "diskann") builder = fastgann::GraphBuilder::DiskANN;
    if (name == "cagra") builder = fastgann::GraphBuilder::CAGRA;
    const bool named = builder != fastgann::GraphBuilder::SymphonyQG || name == "symphonyqg";
    fastgann::GraphParams params;
    int* const fields[] = {&params.degree, &params.ef, &params.iterations, &params.threads};
    size_t field = 0;
    for (int i = named ? 4 : 3; i < argc; ++i) {
        const std::string arg = argv[i];
        char* end = nullptr;
        if (arg == "-intermediate") {
            if (++i == argc) return usage();
            params.intermediate_degree = static_cast<int>(std::strtol(argv[i], &end, 10));
            if (end == argv[i] || *end != '\0') return usage();
            continue;
        }
        if (arg == "-alpha") {
            if (++i == argc) return usage();
            params.alpha = std::strtof(argv[i], &end);
            if (end == argv[i] || *end != '\0') return usage();
            continue;
        }
        const long value = std::strtol(argv[i], &end, 10);
        if (field == std::size(fields) || end == argv[i] || *end != '\0' || value < 0 || value > 1 << 20) return usage();
        *fields[field++] = static_cast<int>(value);
    }
    try {
        fastgann::set_log_level(fastgann::LogLevel::info);
        fastgann::build_graph(vectors, argv[2], builder, params);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
    std::printf("Wrote %s\n", argv[2]);
    return 0;
}
