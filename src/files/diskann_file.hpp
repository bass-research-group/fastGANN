#pragma once
// DiskANN's in-memory graph file, as its C++ build_memory_index and cuVS's Vamana write it. Host-only.
//
// File, little-endian: a 24-byte header of uint64 file size, uint32 largest degree, uint32 start node and uint64 frozen
// point count; then per node, in row order, a uint32 neighbor count and that many uint32 neighbor ids.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>

#include "files/mapped_file.hpp"

/** @brief A DiskANN in-memory graph file mapped read-only, with every row checked. */
class DiskannGraph {
public:
    explicit DiskannGraph(const std::string& path) : file_(path) {
        const auto fail = [&](const std::string& why) {
            throw std::runtime_error("Not a DiskANN in-memory graph (" + why + "): " + path);
        };
        uint64_t bytes = 0, frozen = 0;
        if (file_.size() < HEADER_BYTES || file_.size() % sizeof(uint32_t) != 0) fail("wrong file size");
        std::memcpy(&bytes, file_.data(), sizeof(bytes));
        std::memcpy(&frozen, file_.data() + 16, sizeof(frozen));
        if (bytes != file_.size()) fail("its header gives another file size; an SSD index is not supported");
        if (frozen != 0) fail("it has frozen points, as a dynamic index does");

        // [1] the node count, which only the rows give
        const uint32_t* const end = rows() + (file_.size() - HEADER_BYTES) / sizeof(uint32_t);
        for (const uint32_t* row = rows(); row != end; row += 1 + size_t(*row)) {
            if (*row >= static_cast<size_t>(end - row)) fail("row " + std::to_string(nodes_) + " runs past the end");
            degree_ = std::max(degree_, *row);
            ++nodes_;
        }
        // [2] the neighbor ids
        for (const uint32_t* row = rows(); row != end; row += 1 + size_t(*row)) {
            for (uint32_t i = 1; i <= *row; ++i) {
                if (row[i] >= nodes_) fail("neighbor id " + std::to_string(row[i]) + " of " + std::to_string(nodes_) + " nodes");
            }
        }
    }

    size_t nodes() const { return nodes_; }
    /** @brief The largest neighbor count of a node. */
    uint32_t degree() const { return degree_; }
    /** @brief Node 0's row: its neighbor count, then its neighbor ids; the next node's row follows. */
    const uint32_t* rows() const { return reinterpret_cast<const uint32_t*>(file_.data() + HEADER_BYTES); }

private:
    static constexpr size_t HEADER_BYTES = 24;
    MappedFile file_;
    size_t nodes_ = 0;
    uint32_t degree_ = 0;
};
