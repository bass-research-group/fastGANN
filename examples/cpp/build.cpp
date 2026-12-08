// Build each index file named in sift_files.hpp, or reuse it if it exists.
#include "sift_files.hpp"

#include <chrono>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <string>
#include <string_view>

/** @brief Run build(path) unless path exists; print which, and how long a build took. */
template <typename BUILD>
static void build_or_reuse(const std::string& path, BUILD build) {
    if (std::filesystem::exists(path)) {
        std::printf("Reusing %s\n", path.c_str());
        return;
    }
    const auto start = std::chrono::steady_clock::now();
    build(path);
    const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - start;
    std::printf("Built %s in %.3f s\n", path.c_str(), elapsed.count());
}

int main(int argc, char** argv) try {
    const bool out_of_core = argc == 2 && std::string_view(argv[1]) == "out-of-core";
    if (argc != 1 && !out_of_core) {
        std::fprintf(stderr, "Usage: %s [out-of-core]\n", argv[0]);
        return 1;
    }

    const fastgann::Vectors base = sift::base();
    build_or_reuse(sift::graph_path(), [&](const std::string& path) {
        fastgann::build_graph(base, path, sift::graph_params());
    });
    build_or_reuse(sift::codebook_path(), [&](const std::string& path) {
        fastgann::build_codebook(base, path, sift::codebook_params());
    });
    if (out_of_core) {  // the order in which an out-of-core search caches nodes on the GPU
        build_or_reuse(sift::cache_rank_path(), [&](const std::string& path) {
            fastgann::build_cache_rank(base, sift::graph_path(), path, sift::cache_rank_params());
        });
    }
} catch (const std::exception& error) {
    std::fprintf(stderr, "build: %s\n", error.what());
    return 1;
}
