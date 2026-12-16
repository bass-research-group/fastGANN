#pragma once
// Base vectors as .fvecs/.bvecs files (each row an int32 dimension, then dim float or uint8 values) or host data:
// the shape of a file, a streaming row reader for the index load, and a row view for the builders. Host-only.

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "files/mapped_file.hpp"
#include "fastgann/fastgann.hpp"

/**
 * @brief Read the shape of a .fvecs/.bvecs file (rows of int32 dim, then dim values of elem bytes) from its size and
 * first row; throws when unreadable.
 */
inline void file_shape(const std::string& path, size_t elem, size_t& n, size_t& dim) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("Cannot open base vectors: " + path);
    const size_t bytes = static_cast<size_t>(f.tellg());
    int32_t d = 0;
    f.seekg(0);
    f.read(reinterpret_cast<char*>(&d), sizeof(d));
    if (!f || d <= 0) throw std::runtime_error("Cannot read base vector header: " + path);
    dim = static_cast<size_t>(d);
    n = bytes / (sizeof(int32_t) + dim * elem);
}

/** @brief An .fvecs-style base file for the index to stream: each row an int32 dimension, then dim T values. */
template <typename T>
struct VectorFile {
    std::string path;
};

/** @brief Reads the rows of a VectorFile in order, so the base never sits in host memory next to the index rows. */
template <typename T>
class VectorRows {
public:
    /** @brief Open the file; throws when its size is not n rows of dim values. */
    VectorRows(const std::string& path, size_t n, size_t dim)
        : in_(path, std::ios::binary | std::ios::ate), path_(path), dim_(dim) {
        if (!in_) throw std::runtime_error("Cannot open base vectors: " + path);
        if (static_cast<uint64_t>(in_.tellg()) != n * (sizeof(int32_t) + dim * sizeof(T))) {
            throw std::runtime_error("Base vector file does not hold n x dim rows: " + path);
        }
        in_.seekg(0);
    }

    /**
     * @brief Read the next row (dim values) into dst; rows must be requested in order, so the row index is ignored.
     * Throws on a truncated file or a row whose dimension is not dim.
     */
    void operator()(size_t, void* dst) {
        int32_t width = 0;
        in_.read(reinterpret_cast<char*>(&width), sizeof(width));
        in_.read(static_cast<char*>(dst), dim_ * sizeof(T));
        if (!in_ || static_cast<size_t>(width) != dim_) throw std::runtime_error("Truncated or malformed base vectors: " + path_);
    }

private:
    std::ifstream in_;
    std::string path_;
    size_t dim_;
};

/** @brief Base vectors given by path (mapped) or host data, row by row. */
class BaseRows {
public:
    explicit BaseRows(const fastgann::Vectors& vectors) : bytes_(vectors.type == fastgann::DataType::Uint8) {
        if (!vectors.path.empty() && vectors.data != nullptr) {
            throw std::invalid_argument("Give a vectors path or data, not both");
        }
        const size_t elem = bytes_ ? 1 : sizeof(float);
        if (vectors.data != nullptr) {
            if (vectors.n == 0 || vectors.dim == 0) throw std::invalid_argument("Empty base vectors");
            n_ = vectors.n;
            dim_ = vectors.dim;
            first_ = static_cast<const uint8_t*>(vectors.data);
            stride_ = dim_ * elem;
            return;
        }
        if (vectors.path.empty()) throw std::invalid_argument("Give the base vectors as a path or data");
        // an .fvecs/.bvecs file: each row an int32 dimension, then dim values
        file_ = std::make_unique<MappedFile>(vectors.path);
        int32_t dim = 0;
        std::memcpy(&dim, file_->data(), sizeof(dim));
        stride_ = sizeof(int32_t) + static_cast<size_t>(dim) * elem;
        if (dim <= 0 || file_->size() % stride_ != 0) throw std::runtime_error("Invalid vector file " + vectors.path);
        n_ = file_->size() / stride_;
        dim_ = static_cast<size_t>(dim);
        first_ = file_->data() + sizeof(int32_t);
    }

    size_t count() const { return n_; }
    size_t dim() const { return dim_; }
    bool bytes() const { return bytes_; }
    size_t stride() const { return stride_; }  // bytes from one row to the next
    /** @brief Row i as stored: dim floats, or dim bytes for Uint8. */
    const uint8_t* raw(size_t i) const { return first_ + i * stride_; }
    /** @brief All rows as one n x dim array of the stored type T: the base's own, or `copy` filled from a file's rows, which
     * carry their dimension. */
    template <typename T>
    const T* array(std::vector<T>& copy) const {
        if (stride_ == dim_ * sizeof(T)) return reinterpret_cast<const T*>(first_);
        copy.resize(n_ * dim_);
#pragma omp parallel for schedule(static)
        for (size_t i = 0; i < n_; ++i) std::memcpy(copy.data() + i * dim_, raw(i), dim_ * sizeof(T));
        return copy.data();
    }
    /** @brief Row i as dim floats. */
    void read(size_t i, float* out) const {
        const uint8_t* r = raw(i);
        if (bytes_) {
            for (size_t k = 0; k < dim_; ++k) out[k] = r[k];
        } else {
            std::memcpy(out, r, dim_ * sizeof(float));
        }
    }

private:
    std::unique_ptr<MappedFile> file_;
    const uint8_t* first_ = nullptr;
    size_t n_ = 0, dim_ = 0, stride_ = 0;
    bool bytes_;
};
