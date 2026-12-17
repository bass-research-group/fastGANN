// Convert a graph another system built to a fastGANN graph file, through fastgann::convert_graph.

#include <cstdio>
#include <cstdlib>
#include <exception>
#include <string>

#include "fastgann/fastgann.hpp"

int main(int argc, char** argv) {
    char* end = nullptr;
    const long degree = argc == 5 ? std::strtol(argv[4], &end, 10) : 0;
    const bool number = argc != 5 || (end != argv[4] && *end == '\0' && degree >= 0 && degree <= 1 << 20);
    const std::string format = argc > 1 ? argv[1] : "";
    const bool known = format == "diskann" || format == "cagra";
    if (argc < 4 || argc > 5 || !known || !number) {
        std::fprintf(stderr,
                     "Usage: %s <diskann|cagra> <in> <out.graph> [degree]\n"
                     "  diskann: the in-memory graph of DiskANN's build_memory_index; cagra: a CAGRA index saved by\n"
                     "  cuVS, or a .npy file of its graph. degree (default 0: the largest of any\n"
                     "  node) is the output's, and nodes with fewer neighbors are filled up to it.\n",
                     argv[0]);
        return 1;
    }
    try {
        fastgann::set_log_level(fastgann::LogLevel::info);
        fastgann::convert_graph(argv[2], argv[3],
                                format == "cagra" ? fastgann::GraphFormat::CAGRA : fastgann::GraphFormat::DiskANN,
                                static_cast<int>(degree));
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
    std::printf("Wrote %s\n", argv[3]);
    return 0;
}
