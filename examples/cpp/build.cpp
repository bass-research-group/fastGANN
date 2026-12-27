// Build the SIFT1M index in sift/index with a config file, reusing the files that still match it.
#include <fastgann/fastgann.hpp>

#include <cstdio>
#include <exception>
#include <string>

int main(int argc, char** argv) try {
    if (argc > 2) {
        std::fprintf(stderr, "Usage: %s [config]\n", argv[0]);
        return 1;
    }
    const std::string config = argc == 2 ? argv[1] : "../configs/fastgann-gpu.config";
    fastgann::set_log_level(fastgann::LogLevel::info);  // print each file built or reused
    const fastgann::Params params = fastgann::load_params(config);
    fastgann::Vectors base;
    base.path = "sift/sift_base.fvecs";
    fastgann::build_index(base, "sift/index", params);
} catch (const std::exception& error) {
    std::fprintf(stderr, "build: %s\n", error.what());
    return 1;
}
