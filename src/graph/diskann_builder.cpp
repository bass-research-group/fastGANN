#include <stdlib.h>
#include <unistd.h>

#include <cstdio>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <vector>

#include "common/log.hpp"
#include "files/graph_file.hpp"
#include "graph/builders.hpp"
#include "index.h"

namespace {

/** @brief DiskANN's index with its graph-only save made public; the public save also writes the vectors. */
template <typename T>
struct VamanaIndex : diskann::Index<T, uint32_t, uint32_t> {
    using diskann::Index<T, uint32_t, uint32_t>::Index;
    using diskann::Index<T, uint32_t, uint32_t>::save_graph;
};

template <typename T>
void build(const BaseRows& base, const fastgann::GraphParams& params, int threads, const std::string& path) {
    const size_t n = base.count();
    const size_t dim = base.dim();
    const auto write = std::make_shared<diskann::IndexWriteParameters>(
        diskann::IndexWriteParametersBuilder(static_cast<uint32_t>(params.ef), static_cast<uint32_t>(params.degree))
            .with_alpha(params.alpha)
            .with_num_threads(static_cast<uint32_t>(threads))
            .build());
    VamanaIndex<T> index(diskann::Metric::L2, dim, n, write, nullptr);
    std::vector<T> copy;
    index.build(base.array(copy), n, std::vector<uint32_t>());
    index.save_graph(path);
}

/** @brief Sends DiskANN's progress to the log at debug and its errors at error, in place of its own printing. */
struct DiskannLog {
    DiskannLog() {
        diskann::SetCustomLogger([](diskann::LogLevel level, const char* text) {
            if (*text == '\0') return;
            if (level == diskann::LogLevel::LL_Error) {
                log_error("DiskANN: %s", text);
            } else {
                log_debug("DiskANN: %s", text);
            }
        });
    }
    ~DiskannLog() { diskann::SetCustomLogger(nullptr); }
};

/** @brief A new empty file named `prefix` and six random characters, removed on scope exit. */
struct TemporaryFile {
    std::string path;
    explicit TemporaryFile(const std::string& prefix) : path(prefix + "XXXXXX") {
        const int file = mkstemp(path.data());
        if (file < 0) throw std::runtime_error("Cannot create a temporary file " + path);
        close(file);
    }
    ~TemporaryFile() { std::remove(path.c_str()); }
};

}  // namespace

void build_diskann(const BaseRows& base, const std::string& path, const fastgann::GraphParams& params, int threads) {
    if (params.degree < 2 || params.degree > MAX_GRAPH_DEGREE) {
        throw std::invalid_argument("DiskANN's graph degree must be 2 to 64, not " + std::to_string(params.degree));
    }
    const TemporaryFile native(path + ".diskann.");
    {
        static std::mutex mutex;  // one build at a time, as DiskANN has one logger for the process
        const std::lock_guard lock(mutex);
        const DiskannLog log;
        if (base.bytes()) {
            build<uint8_t>(base, params, threads, native.path);
        } else {
            build<float>(base, params, threads, native.path);
        }
    }
    fastgann::convert_graph(native.path, path, fastgann::GraphFormat::DiskANN, params.degree);
}
