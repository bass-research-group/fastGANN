#pragma once
// Base vectors as .fvecs/.hvecs/.bvecs files (each row an int32 dimension, then dim elements) or host data:
// the shape of a file, a streaming row reader for the index load, and a row view for the builders. Host-only.

#include <cuda_fp16.h>
#include <type_traits>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "io/mapped_file.hpp"
#include "fastgann/fastgann.hpp"

inline fastgann::DataType input_type(const fastgann::Vectors& v) {
    using fastgann::DataType;
    const auto inferred = fastgann::vector_file_type(v.path);
    if (v.type == DataType::Auto) return inferred;
    if ((v.path.ends_with(".fvecs") || v.path.ends_with(".hvecs") || v.path.ends_with(".bvecs")) &&
        inferred != v.type) {
        throw std::invalid_argument("Input type disagrees with " + v.path + ". Set GpuLoadParams.dtype for conversion");
    }
    return v.type;
}

inline size_t element_bytes(fastgann::DataType type) {
    using fastgann::DataType;
    switch (type) {
        case DataType::Float32: return sizeof(float);
        case DataType::Float16: return sizeof(__half);
        case DataType::Uint8: return sizeof(uint8_t);
        default: throw std::invalid_argument("Invalid vector dtype");
    }
}

inline const char* dtype_name(fastgann::DataType type) {
    using fastgann::DataType;
    switch (type) {
        case DataType::Float32: return "fp32";
        case DataType::Float16: return "fp16";
        case DataType::Uint8: return "uint8";
        default: return "auto";
    }
}

/**
 * @brief Read the shape of a .fvecs/.hvecs/.bvecs file (rows of int32 dim, then dim values of elem bytes) from its size and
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
    const size_t stride = sizeof(int32_t) + dim * elem;
    if (bytes % stride) throw std::runtime_error("Invalid vector file size: " + path);
    n = bytes / stride;
}

/** @brief Stream source rows in order, directly into the index or a one-row conversion buffer. */
class VectorRows {
public:
    VectorRows(const fastgann::Vectors& vectors, size_t dim)
        : data_(static_cast<const uint8_t*>(vectors.data)), dim_(dim), bytes_(dim * element_bytes(input_type(vectors))) {
        if (!data_) {
            in_.open(vectors.path, std::ios::binary);
            if (!in_) throw std::runtime_error("Cannot open base vectors: " + vectors.path);
        }
    }

    void operator()(size_t i, void* dst) {
        if (data_) {
            std::memcpy(dst, data_ + i * bytes_, bytes_);
            return;
        }
        int32_t width = 0;
        in_.read(reinterpret_cast<char*>(&width), sizeof(width));
        in_.read(static_cast<char*>(dst), bytes_);
        if (!in_ || static_cast<size_t>(width) != dim_)
            throw std::runtime_error("Truncated or malformed base vector at row " + std::to_string(i));
    }

private:
    const uint8_t* data_;
    size_t dim_, bytes_;
    std::ifstream in_;
};

/** @brief Base vectors given by path (mapped) or host data, row by row. */
class BaseRows {
public:
    explicit BaseRows(const fastgann::Vectors& vectors) : type_(input_type(vectors)) {
        if (!vectors.path.empty() && vectors.data != nullptr) {
            throw std::invalid_argument("Give a vectors path or data, not both");
        }
        const size_t elem = element_bytes(type_);
        if (vectors.data != nullptr) {
            if (vectors.n == 0 || vectors.dim == 0) throw std::invalid_argument("Empty base vectors");
            n_ = vectors.n;
            dim_ = vectors.dim;
            first_ = static_cast<const uint8_t*>(vectors.data);
            stride_ = dim_ * elem;
            return;
        }
        if (vectors.path.empty()) throw std::invalid_argument("Give the base vectors as a path or data");
        // an .fvecs/.hvecs/.bvecs file: each row an int32 dimension, then dim values
        file_ = std::make_unique<MappedFile>(vectors.path);
        int32_t dim = 0;
        if (file_->size() < sizeof(dim)) throw std::runtime_error("Missing vector header: " + vectors.path);
        std::memcpy(&dim, file_->data(), sizeof(dim));
        stride_ = sizeof(int32_t) + static_cast<size_t>(dim) * elem;
        if (dim <= 0 || file_->size() % stride_ != 0) throw std::runtime_error("Invalid vector file " + vectors.path);
        n_ = file_->size() / stride_;
        dim_ = static_cast<size_t>(dim);
        first_ = file_->data() + sizeof(int32_t);
    }

    size_t count() const { return n_; }
    size_t dim() const { return dim_; }
    fastgann::DataType type() const { return type_; }
    bool bytes() const { return type_ == fastgann::DataType::Uint8; }
    size_t stride() const { return stride_; }  // bytes from one row to the next
    /** @brief Row i as stored: dim elements of type(). */
    const uint8_t* raw(size_t i) const { return first_ + i * stride_; }
    /** @brief All rows as one n x dim array of the stored type T: the base's own, or `copy` filled from a file's rows, which
     * carry their dimension. */
    template <typename T>
    const T* array(std::vector<T>& copy) const {
        if (stride_ == dim_ * sizeof(T) && sizeof(T) == element_bytes(type_)) return reinterpret_cast<const T*>(first_);
        copy.resize(n_ * dim_);
#pragma omp parallel for schedule(static)
        for (size_t i = 0; i < n_; ++i) {
            if constexpr (std::is_same_v<T, float>) read(i, copy.data() + i * dim_);
            else std::memcpy(copy.data() + i * dim_, raw(i), dim_ * sizeof(T));
        }
        return copy.data();
    }
    /** @brief Row i as dim floats. */
    void read(size_t i, float* out) const {
        const uint8_t* r = raw(i);
        if (type_ == fastgann::DataType::Float16) {
            for (size_t k = 0; k < dim_; ++k) out[k] = __half2float(reinterpret_cast<const __half*>(r)[k]);
        } else if (bytes()) {
            for (size_t k = 0; k < dim_; ++k) out[k] = r[k];
        } else {
            std::memcpy(out, r, dim_ * sizeof(float));
        }
    }
    /** @brief Throw at the first NaN or infinity, which spoils a codebook, graph or cache rank. UINT8 rows always pass. */
    void check_finite() const {
        if (type_ == fastgann::DataType::Float16) check_finite<__half>();
        if (type_ == fastgann::DataType::Float32) check_finite<float>();
    }

private:
    template <typename T>
    void check_finite() const {
        auto finite = [&](size_t i, size_t j) {
            const T x = reinterpret_cast<const T*>(raw(i))[j];
            if constexpr (std::is_same_v<T, __half>) return std::isfinite(__half2float(x));
            else return std::isfinite(x);
        };
        size_t bad = n_;
#pragma omp parallel for reduction(min : bad)
        for (size_t i = 0; i < n_; ++i)
            for (size_t j = 0; j < dim_; ++j)
                if (!finite(i, j)) bad = std::min(bad, i);
        if (bad == n_) return;
        size_t col = 0;
        while (finite(bad, col)) ++col;
        throw std::invalid_argument("Expected a finite value at row " + std::to_string(bad) + ", column " +
                                    std::to_string(col));
    }

    std::unique_ptr<MappedFile> file_;
    const uint8_t* first_ = nullptr;
    size_t n_ = 0, dim_ = 0, stride_ = 0;
    fastgann::DataType type_;
};
