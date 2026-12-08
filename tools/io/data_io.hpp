#pragma once

#include <cassert>
#include <cstdint>
#include <stdexcept>
#include <cstddef>
#include <cstdlib>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

#include "common/log.hpp"

/**
 * @brief Row-major vectors read by load_fvecs or load_ivecs.
 * @tparam T element type
 */
template <typename T>
struct LoadedVectors {
    size_t count = 0;        // number of rows
    int dim = 0;             // values per row
    std::vector<T> values;   // count x dim row-major values
};

/**
 * @brief Read a .fvecs-style file, each row an int32 dimension followed by that many T values.
 *
 * fastgann_bench loads vectors with it. The row count comes from the
 * file size and the first row's dimension; the process exits when the file cannot be opened.
 *
 * @tparam T element type
 * @param filename input path
 * @param label name printed in the load message
 * @return the loaded rows
 */
template <typename T>
LoadedVectors<T> load_fvecs(const std::string& filename, const char* label) {
    std::ifstream f(filename, std::ios::binary);
    if (!f.is_open()) {
        log_error("Error: cannot open %s\n", filename.c_str());
        exit(1);
    }

    int dim = 0;
    f.read(reinterpret_cast<char*>(&dim), sizeof(int));
    f.seekg(0, std::ios::end);
    const size_t file_size = static_cast<size_t>(f.tellg());
    const size_t count = file_size / (sizeof(int) + static_cast<size_t>(dim) * sizeof(T));

    LoadedVectors<T> vectors;
    vectors.count = count;
    vectors.dim = dim;
    vectors.values.resize(count * static_cast<size_t>(dim));

    f.seekg(0, std::ios::beg);
    for (size_t i = 0; i < count; ++i) {
        int row_dim = 0;
        f.read(reinterpret_cast<char*>(&row_dim), sizeof(int));
        assert(row_dim == dim);
        f.read(reinterpret_cast<char*>(&vectors.values[i * static_cast<size_t>(dim)]), static_cast<size_t>(dim) * sizeof(T));
    }

    log_info("Loading %s: n=%zu, dim=%d\n", label, count, dim);
    return vectors;
}

/**
 * @brief Read a .ivecs file, each row an int32 dimension followed by that many int32 values.
 *
 * fastgann_bench loads the ground truth with it; behavior otherwise matches load_fvecs.
 *
 * @param filename input path
 * @param label name printed in the load message
 * @return the loaded rows
 */
inline LoadedVectors<int> load_ivecs(const std::string& filename, const char* label) {
    std::ifstream f(filename, std::ios::binary);
    if (!f.is_open()) {
        log_error("Error: cannot open %s\n", filename.c_str());
        exit(1);
    }

    int dim = 0;
    f.read(reinterpret_cast<char*>(&dim), sizeof(int));
    f.seekg(0, std::ios::end);
    const size_t file_size = static_cast<size_t>(f.tellg());
    const size_t count = file_size / (sizeof(int) + static_cast<size_t>(dim) * sizeof(int));

    LoadedVectors<int> vectors;
    vectors.count = count;
    vectors.dim = dim;
    vectors.values.resize(count * static_cast<size_t>(dim));

    f.seekg(0, std::ios::beg);
    for (size_t i = 0; i < count; ++i) {
        int row_dim = 0;
        f.read(reinterpret_cast<char*>(&row_dim), sizeof(int));
        assert(row_dim == dim);
        f.read(reinterpret_cast<char*>(&vectors.values[i * static_cast<size_t>(dim)]), static_cast<size_t>(dim) * sizeof(int));
    }

    log_info("Loading %s: n=%zu, dim=%d\n", label, count, dim);
    return vectors;
}
