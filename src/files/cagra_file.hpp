#pragma once
// The graph inside a CAGRA index that cuVS saved, or a NumPy .npy file of one. Host-only.
//
// A saved index is a 4-byte data type, then NumPy arrays back to back: a few scalars (which ones differs between cuVS
// versions), the n x degree uint32 graph, a scalar of content flags, then the vectors if they were saved with it.

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "files/mapped_file.hpp"

/** @brief A CAGRA graph mapped read-only, with every neighbor id checked. */
class CagraGraph {
public:
    explicit CagraGraph(const std::string& path) : file_(path) {
        const auto fail = [&](const std::string& why) {
            throw std::runtime_error("Not a CAGRA graph (" + why + "): " + path);
        };
        // [1] the first array of two dimensions, past the scalars
        const bool index = !is_array(0);
        size_t at = index ? DTYPE_BYTES : 0;
        Array array = read_array(at, fail);
        while (array.shape.empty()) {
            at = array.data + array.item_bytes;
            array = read_array(at, fail);
        }
        if (array.shape.size() != 2 || array.type != "<u4" || array.fortran) fail("no row-major uint32 graph of two dimensions");
        nodes_ = array.shape[0];
        degree_ = array.shape[1];
        const size_t available = (file_.size() - array.data) / sizeof(uint32_t);
        if (nodes_ == 0 || degree_ == 0 || degree_ > available / nodes_) fail("the graph runs past the end");
        data_ = array.data;

        // [2] an index whose rows were reordered carries their original ids
        if (index) {
            const size_t next = data_ + nodes_ * degree_ * sizeof(uint32_t);
            const Array flags = read_array(next, fail);
            if (!flags.shape.empty()) fail("no content flags after the graph");
            if (file_.data()[flags.data] & SOURCE_IDS) fail("its rows are reordered, with separate source ids");
        }
        // [3] the neighbor ids
        std::vector<uint32_t> ids(degree_);
        for (size_t u = 0; u < nodes_; ++u) {
            copy_row(u, ids.data());
            for (const uint32_t id : ids) {
                if (id < nodes_ || id == NO_NEIGHBOR) continue;
                fail("neighbor id " + std::to_string(id) + " of " + std::to_string(nodes_) + " nodes");
            }
        }
    }

    /** @brief How cuVS marks an unused slot of a row. */
    static constexpr uint32_t NO_NEIGHBOR = UINT32_MAX;

    size_t nodes() const { return nodes_; }
    size_t degree() const { return degree_; }
    /** @brief Node u's degree neighbor ids; the file need not align them. */
    void copy_row(size_t u, uint32_t* out) const {
        std::memcpy(out, file_.data() + data_ + u * degree_ * sizeof(uint32_t), degree_ * sizeof(uint32_t));
    }

private:
    static constexpr size_t DTYPE_BYTES = 4;
    static constexpr uint8_t SOURCE_IDS = 2;
    static constexpr char MAGIC[] = "\x93NUMPY";
    static constexpr size_t MAGIC_BYTES = sizeof(MAGIC) - 1;

    /** @brief One NumPy array of the file: its header's fields and the offset of its values. */
    struct Array {
        std::string type;  // e.g. <u4
        size_t item_bytes = 0;
        bool fortran = false;
        std::vector<size_t> shape;  // empty for a scalar
        size_t data = 0;
    };

    bool is_array(size_t at) const {
        return file_.size() - at > MAGIC_BYTES + 4 && std::memcmp(file_.data() + at, MAGIC, MAGIC_BYTES) == 0;
    }

    /** @brief Parse the array at offset `at`: magic, version, header length (2 bytes, 4 from version 2), header. */
    template <typename Fail>
    Array read_array(size_t at, const Fail& fail) const {
        if (at >= file_.size() || !is_array(at)) fail("no NumPy array at byte " + std::to_string(at));
        const uint8_t* p = file_.data() + at + MAGIC_BYTES;
        const size_t length_bytes = p[0] == 1 ? 2 : 4;
        size_t length = 0;
        std::memcpy(&length, p + 2, length_bytes);
        Array array;
        array.data = at + MAGIC_BYTES + 2 + length_bytes + length;
        if (length > 1 << 16 || array.data >= file_.size()) fail("a NumPy header runs past the end");
        const std::string header(reinterpret_cast<const char*>(p + 2 + length_bytes), length);

        const auto value = [&](const std::string& key) {
            const size_t found = header.find("'" + key + "':");
            if (found == std::string::npos) fail("a NumPy header without " + key);
            return header.substr(header.find_first_not_of(' ', found + key.size() + 3));
        };
        const std::string type = value("descr");
        array.type = type.substr(1, type.find('\'', 1) - 1);
        array.item_bytes = array.type.size() > 2 ? std::strtoul(array.type.c_str() + 2, nullptr, 10) : 0;
        if (array.item_bytes == 0) fail("a NumPy header without a plain type");
        array.fortran = value("fortran_order").rfind("True", 0) == 0;
        const std::string shape = value("shape");
        const char* c = shape.c_str() + 1;
        while (*c != ')' && *c != '\0') {
            char* end = nullptr;
            const size_t extent = std::strtoull(c, &end, 10);
            if (end == c) fail("a NumPy header without a shape");
            array.shape.push_back(extent);
            for (c = end; *c == ',' || *c == ' ';) ++c;
        }
        return array;
    }

    MappedFile file_;
    size_t nodes_ = 0;
    size_t degree_ = 0;
    size_t data_ = 0;
};
