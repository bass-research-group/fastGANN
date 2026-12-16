#pragma once
// The fixed-degree graph file: uint32 n, uint32 degree, then n x degree uint32 neighbor ids, 0xFFFFFFFF filling the rows
// of nodes with fewer neighbors. Host-only.

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <string>

#include "files/mapped_file.hpp"

/** @brief The largest graph degree a search takes. */
constexpr int MAX_GRAPH_DEGREE = 64;

/** @brief Read the degree from a graph file header (uint32 n, degree); throws when unreadable or zero. */
inline int graph_degree(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    uint32_t head[2]{};
    f.read(reinterpret_cast<char*>(head), sizeof(head));
    if (!f || head[1] == 0) throw std::runtime_error("Cannot read graph header: " + path);
    return static_cast<int>(head[1]);
}

/** @brief A graph file mapped read-only and checked: n > 0, degree >= 2, and the size its header gives. */
class GraphFile {
public:
    explicit GraphFile(const std::string& path) : file_(path) {
        if (file_.size() < 8) throw std::runtime_error("Invalid graph file " + path);
        const auto* words = reinterpret_cast<const uint32_t*>(file_.data());
        nodes_ = words[0];
        degree_ = words[1];
        if (nodes_ == 0 || degree_ < 2 || file_.size() != 8 + nodes_ * degree_ * sizeof(uint32_t)) {
            throw std::runtime_error("Invalid graph file " + path);
        }
    }

    size_t nodes() const { return nodes_; }
    uint32_t degree() const { return degree_; }
    /** @brief The n x degree neighbor ids. */
    const uint32_t* adjacency() const { return reinterpret_cast<const uint32_t*>(file_.data()) + 2; }

private:
    MappedFile file_;
    size_t nodes_ = 0;
    uint32_t degree_ = 0;
};

/**
 * @brief Write a graph file, under a temporary name then renamed, so a failed write leaves no partial graph.
 * @param path output file
 * @param nodes node count
 * @param degree neighbor ids per node
 * @param row row(u) gives node u's degree neighbor ids
 */
template <typename Row>
void write_graph(const std::string& path, uint32_t nodes, uint32_t degree, Row row) {
    const std::string tmp = path + ".tmp";
    {
        std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
        if (!f) throw std::runtime_error("Cannot write " + tmp);
        const uint32_t head[2] = {nodes, degree};
        f.write(reinterpret_cast<const char*>(head), sizeof(head));
        for (uint32_t u = 0; u < nodes && f; ++u) {
            f.write(reinterpret_cast<const char*>(row(u)), static_cast<std::streamsize>(degree * sizeof(uint32_t)));
        }
        if (!f.flush()) {
            f.close();
            std::remove(tmp.c_str());
            throw std::runtime_error("Write failed: " + tmp);
        }
    }
    if (std::rename(tmp.c_str(), path.c_str()) != 0) {
        std::remove(tmp.c_str());
        throw std::runtime_error("Cannot rename " + tmp + " to " + path);
    }
}
