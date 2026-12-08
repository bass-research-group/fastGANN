// Build a graph's cache rank and save it as a .hubrank file, through fastgann::build_cache_rank.

#include <cstdio>
#include <cstdlib>
#include <exception>
#include <string>

#include "fastgann/fastgann.hpp"

/** @brief Parse an integer flag value; false on anything but a whole decimal number. */
static bool parse_int(const char* text, int& out) {
    char* end = nullptr;
    const long value = std::strtol(text, &end, 10);
    if (end == text || *end != '\0' || value < -1000000000L || value > 1000000000L) return false;
    out = static_cast<int>(value);
    return true;
}

int main(int argc, char** argv) {
    const auto usage = [&] {
        std::fprintf(stderr,
                     "Usage: %s <base.fvecs|base.bvecs> <graph> <out.hubrank> [-method hop-degree-path|in-degree]\n"
                     "       [-hops 4] [-in-degree 2*degree] [-path-steps 2]\n"
                     "  hop-degree-path (default): nodes within -hops of the entry point, then those with in-degree\n"
                     "  at least -in-degree, then by the walks of -path-steps edges into them\n"
                     "  in-degree: by in-degree alone; the base vectors are not read\n",
                     argv[0]);
        return 1;
    };
    if (argc < 4 || (argc - 4) % 2 != 0) return usage();
    fastgann::Vectors vectors;
    vectors.path = argv[1];
    vectors.type = vectors.path.ends_with(".bvecs") ? fastgann::DataType::Uint8 : fastgann::DataType::Float32;
    fastgann::CacheRankParams params;
    for (int i = 4; i < argc; i += 2) {
        const std::string flag = argv[i], value = argv[i + 1];
        bool ok = true;
        if (flag == "-method") {
            if (value == "hop-degree-path") params.method = fastgann::CacheRankMethod::HopDegreePath;
            else if (value == "in-degree") params.method = fastgann::CacheRankMethod::InDegree;
            else ok = false;
        } else if (flag == "-hops") {
            ok = parse_int(argv[i + 1], params.hops);
        } else if (flag == "-in-degree") {
            ok = parse_int(argv[i + 1], params.in_degree);
        } else if (flag == "-path-steps") {
            ok = parse_int(argv[i + 1], params.path_steps);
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
        fastgann::build_cache_rank(vectors, argv[2], argv[3], params);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
    std::printf("Wrote %s\n", argv[3]);
    return 0;
}
