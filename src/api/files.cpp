// The file helpers of the public API (include/fastgann/fastgann.hpp): reading queries and ground truth, and recall.
// Host-only.

#include <cuda_fp16.h>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

#include "fastgann/fastgann.hpp"
#include "io/mapped_file.hpp"

namespace fastgann {

namespace {
/**
 * @brief Copy the rows of a vecs file (each an int32 dimension, then dim values of elem bytes) into out as Out values.
 * @throws std::runtime_error when the file cannot be read or a row's dimension differs from the first's
 */
template <typename In, typename Out>
Rows<Out> read_vecs(const std::string& path) {
    const MappedFile file(path);
    int32_t dim = 0;
    if (file.size() >= sizeof(dim)) std::memcpy(&dim, file.data(), sizeof(dim));
    const size_t stride = sizeof(int32_t) + static_cast<size_t>(dim) * sizeof(In);
    if (dim <= 0 || file.size() % stride != 0) throw std::runtime_error("Invalid vector file " + path);
    Rows<Out> rows;
    rows.n = file.size() / stride;
    rows.dim = static_cast<size_t>(dim);
    rows.data.resize(rows.n * rows.dim);
    for (size_t i = 0; i < rows.n; ++i) {
        const uint8_t* row = file.data() + i * stride;
        int32_t width = 0;
        std::memcpy(&width, row, sizeof(width));
        if (width != dim) throw std::runtime_error("Rows of different dimensions in " + path);
        const In* values = reinterpret_cast<const In*>(row + sizeof(int32_t));
        for (size_t j = 0; j < rows.dim; ++j) rows.data[i * rows.dim + j] = static_cast<Out>(values[j]);
    }
    return rows;
}
}  // namespace

DataType vector_file_type(const std::string& path) {
    if (path.ends_with(".bvecs")) return DataType::Uint8;
    if (path.ends_with(".hvecs")) return DataType::Float16;
    if (path.ends_with(".ivecs")) throw std::invalid_argument("Expected base vectors, got an .ivecs file: " + path);
    return DataType::Float32;
}

Rows<float> read_vectors(const std::string& path) {
    const auto type = vector_file_type(path);
    if (type == DataType::Uint8) return read_vecs<uint8_t, float>(path);
    if (type == DataType::Float16) return read_vecs<__half, float>(path);
    return read_vecs<float, float>(path);
}

Rows<uint32_t> read_groundtruth(const std::string& path) { return read_vecs<uint32_t, uint32_t>(path); }

double recall(const uint32_t* ids, size_t nq, int k, const Rows<uint32_t>& groundtruth) {
    if (k < 1) throw std::invalid_argument("recall needs k >= 1");
    if (groundtruth.n < nq || groundtruth.dim < static_cast<size_t>(k)) {
        throw std::invalid_argument("recall needs ground truth of at least " + std::to_string(nq) + " rows of " +
                                    std::to_string(k) + " ids");
    }
    size_t found = 0;
    for (size_t q = 0; q < nq; ++q) {
        const uint32_t* truth = groundtruth.data.data() + q * groundtruth.dim;
        const std::unordered_set<uint32_t> nearest(truth, truth + k);
        std::unordered_set<uint32_t> seen;
        for (int i = 0; i < k; ++i) {
            const uint32_t id = ids[q * static_cast<size_t>(k) + i];
            if (seen.insert(id).second) found += nearest.count(id);
        }
    }
    return 100.0 * static_cast<double>(found) / (static_cast<double>(nq) * k);
}

}  // namespace fastgann
