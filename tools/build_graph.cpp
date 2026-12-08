// Build a graph of base vectors and save it, through fastgann::build_graph.

#include <cstdio>
#include <cstdlib>
#include <exception>
#include <string>

#include "fastgann/fastgann.hpp"

int main(int argc, char** argv) {
    const auto usage = [&] {
        std::fprintf(stderr,
                     "Usage: %s <base.fvecs|base.bvecs> <out.graph> [degree] [ef] [iterations] [threads]\n"
                     "  SymphonyQG's L2 graph: degree a multiple of 32 (default 32), ef (default 400) candidates per\n"
                     "  node, iterations (default 3) refinement passes, threads (default 0: all CPU threads).\n",
                     argv[0]);
        return 1;
    };
    if (argc < 3 || argc > 7) return usage();
    fastgann::Vectors vectors;
    vectors.path = argv[1];
    vectors.type = vectors.path.ends_with(".bvecs") ? fastgann::DataType::Uint8 : fastgann::DataType::Float32;
    fastgann::GraphParams params;
    int* const fields[] = {&params.degree, &params.ef, &params.iterations, &params.threads};
    for (int i = 3; i < argc; ++i) {
        char* end = nullptr;
        const long value = std::strtol(argv[i], &end, 10);
        if (end == argv[i] || *end != '\0' || value < 0 || value > 1 << 20) return usage();
        *fields[i - 3] = static_cast<int>(value);
    }
    try {
        fastgann::set_log_level(fastgann::LogLevel::info);
        fastgann::build_graph(vectors, argv[2], params);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
    std::printf("Wrote %s\n", argv[2]);
    return 0;
}
