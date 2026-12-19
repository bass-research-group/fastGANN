// Build a codebook of base vectors and save it, through fastgann::build_codebook.

#include <climits>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <string>

#include "fastgann/fastgann.hpp"

int main(int argc, char** argv) {
    const auto usage = [&] {
        std::fprintf(stderr,
                     "Usage: %s <base.fvecs|base.bvecs> <out.codebook> [rbq|tbm|pq|opq] [bits|auto] [l2|ip] [subspaces]\n"
                     "  rbq (default): RaBitQ, bits 1, 2, 4, 6 or 8, l2 or ip; auto (default) picks 4 below 207\n"
                     "  dimensions, 2 below 827, else 1. tbm: MSE-only TurboQuant, bits 2, 4 or 6 (auto 4), l2 or ip.\n"
                     "  pq: product quantization, l2 or ip; give both bits (4 or 8 per subspace) and subspaces (a\n"
                     "  multiple of 32 for 4 bits or 16 for 8 bits, at most the dimension), e.g. pq 8 l2 64. opq: PQ\n"
                     "  after a learned rotation (OPQ), the same arguments; needs a build with LAPACK.\n",
                     argv[0]);
        return 1;
    };
    if (argc < 3 || argc > 7) return usage();
    fastgann::Vectors vectors;
    vectors.path = argv[1];
    vectors.type = vectors.path.ends_with(".bvecs") ? fastgann::DataType::Uint8 : fastgann::DataType::Float32;
    fastgann::CodebookParams params;
    const std::string quantizer = argc > 3 ? argv[3] : "rbq";
    const std::string bits = argc > 4 ? argv[4] : "auto";
    const std::string metric = argc > 5 ? argv[5] : "l2";
    if (quantizer != "rbq" && quantizer != "tbm" && quantizer != "pq" && quantizer != "opq") return usage();
    if (metric != "l2" && metric != "ip") return usage();
    params.quantizer = quantizer == "tbm"   ? fastgann::Quantizer::TurboQuant
                       : quantizer == "pq"  ? fastgann::Quantizer::PQ
                       : quantizer == "opq" ? fastgann::Quantizer::OPQ
                                            : fastgann::Quantizer::RaBitQ;
    params.metric = metric == "ip" ? fastgann::Metric::InnerProduct : fastgann::Metric::L2;
    if (bits != "auto") {
        char* end = nullptr;
        const long value = std::strtol(bits.c_str(), &end, 10);
        if (end == bits.c_str() || *end != '\0' || value <= 0 || value > 64) return usage();
        params.bits = static_cast<int>(value);
    }
    if (argc > 6) {
        char* end = nullptr;
        const long value = std::strtol(argv[6], &end, 10);
        const bool pq = quantizer == "pq" || quantizer == "opq";
        if (!pq || end == argv[6] || *end != '\0' || value <= 0 || value > INT_MAX) return usage();
        params.subspaces = static_cast<int>(value);
    }
    try {
        fastgann::set_log_level(fastgann::LogLevel::info);
        fastgann::build_codebook(vectors, argv[2], params);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
    std::printf("Wrote %s\n", argv[2]);
    return 0;
}
