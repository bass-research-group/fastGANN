// Build a codebook of base vectors and save it, through fastgann::build_codebook.

#include <cstdio>
#include <cstdlib>
#include <exception>
#include <string>

#include "fastgann/fastgann.hpp"

int main(int argc, char** argv) {
    const auto usage = [&] {
        std::fprintf(stderr,
                     "Usage: %s <base.fvecs|base.bvecs> <out.codebook> [rbq|tbm] [bits|auto] [l2|ip]\n"
                     "  rbq (default): RaBitQ, bits 1, 2, 4, 6 or 8, l2 or ip; auto (default) picks 4 below 207\n"
                     "  dimensions, 2 below 827, else 1. tbm: MSE-only TurboQuant, bits 2, 4 or 6 (auto 4), l2 only.\n",
                     argv[0]);
        return 1;
    };
    if (argc < 3 || argc > 6) return usage();
    fastgann::Vectors vectors;
    vectors.path = argv[1];
    vectors.type = vectors.path.ends_with(".bvecs") ? fastgann::DataType::Uint8 : fastgann::DataType::Float32;
    fastgann::CodebookParams params;
    const std::string quantizer = argc > 3 ? argv[3] : "rbq";
    const std::string bits = argc > 4 ? argv[4] : "auto";
    const std::string metric = argc > 5 ? argv[5] : "l2";
    if (quantizer != "rbq" && quantizer != "tbm") return usage();
    if (metric != "l2" && metric != "ip") return usage();
    params.quantizer = quantizer == "tbm" ? fastgann::Quantizer::TurboQuant : fastgann::Quantizer::RaBitQ;
    params.metric = metric == "ip" ? fastgann::Metric::InnerProduct : fastgann::Metric::L2;
    if (bits != "auto") {
        char* end = nullptr;
        params.bits = static_cast<int>(std::strtol(bits.c_str(), &end, 10));
        if (end == bits.c_str() || *end != '\0' || params.bits <= 0) return usage();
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
