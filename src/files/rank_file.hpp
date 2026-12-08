#pragma once
// The .hubrank file: a ranked node list that seeds the out-of-core cache, versioned and stamped with its source graph,
// written by the rank builders (out_of_core/cache_rank.hpp) and read by the out-of-core cache. Host-only.
//
// File, little-endian: a 48-byte header of magic "FGHUBRK1", uint32 version 2, uint32 score kind, uint64 node count,
// uint32 degree, uint32 reserved 0, uint64 entry count and uint64 source graph bytes; then the entries as uint32 node,
// uint32 score; then a uint32 length and that many bytes of JSON trailer. Version 1, which also held the SHA-256 of the
// source graph, is rejected.

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace cache_rank {

constexpr char MAGIC[8] = {'F', 'G', 'H', 'U', 'B', 'R', 'K', '1'};
constexpr uint32_t VERSION = 2;
constexpr size_t HEADER_BYTES = 48;
/** @brief Graph adjacency padding id. */
constexpr uint32_t PAD = UINT32_MAX;
/** @brief Largest provenance trailer a reader accepts, in bytes. */
constexpr uint32_t TRAILER_MAX = 1u << 20;

/** @brief The method that ordered a rank (CacheRankMethod): 1 in-degree, 3 hop-degree-path; 2 is reserved. */
enum class Kind : uint32_t { INDEGREE = 1, HOP_DEGREE_PATH = 3 };

struct Entry { uint32_t node; uint32_t score; };

/** @brief A .hubrank file in memory. */
struct Rank {
    Kind kind = Kind::INDEGREE;
    uint64_t nodes = 0;                 ///< of the source graph
    uint32_t degree = 0;
    uint64_t source_bytes = 0;          ///< byte size of the source graph file
    std::vector<Entry> entries;         ///< score descending, then node ascending; no zero scores
    std::string trailer;                ///< UTF-8 JSON provenance
};

/** @brief Append a little-endian integer of width bytes. */
inline void put(std::string& out, uint64_t value, int width) {
    for (int i = 0; i < width; ++i) out += static_cast<char>((value >> (8 * i)) & 0xff);
}

/** @brief Read a little-endian integer of width bytes. */
inline uint64_t get(const uint8_t* p, int width) {
    uint64_t v = 0;
    for (int i = 0; i < width; ++i) v |= static_cast<uint64_t>(p[i]) << (8 * i);
    return v;
}

/** @brief Check the kind, trailer length, ordering, ID range and nonzero scores of a rank; throws on a violation. */
inline void validate(const Rank& rank) {
    if (rank.kind != Kind::INDEGREE && rank.kind != Kind::HOP_DEGREE_PATH) throw std::runtime_error("unknown hubrank score kind");
    if (rank.trailer.size() > TRAILER_MAX) throw std::runtime_error("hubrank trailer too long");
    for (size_t i = 0; i < rank.entries.size(); ++i) {
        const Entry& e = rank.entries[i];
        if (e.node >= rank.nodes || !e.score) throw std::runtime_error("invalid hubrank entry");
        if (i) {
            const Entry& p = rank.entries[i - 1];
            if (p.score < e.score || (p.score == e.score && p.node >= e.node))
                throw std::runtime_error("hubrank entries out of order");
        }
    }
}

/** @brief Validate and write a rank atomically (temp file, then rename); throws on a write error. */
inline void write(const std::string& path, const Rank& rank) {
    validate(rank);
    std::string out;
    out.append(MAGIC, sizeof(MAGIC));
    put(out, VERSION, 4);
    put(out, static_cast<uint32_t>(rank.kind), 4);
    put(out, rank.nodes, 8);
    put(out, rank.degree, 4);
    put(out, 0, 4);
    put(out, rank.entries.size(), 8);
    put(out, rank.source_bytes, 8);
    if (out.size() != HEADER_BYTES) throw std::logic_error("hubrank header size");
    const std::string tmp = path + ".tmp";
    {
        std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
        if (!f) throw std::runtime_error("cannot write " + tmp);
        f.write(out.data(), static_cast<std::streamsize>(out.size()));
        std::string body;
        body.reserve(1u << 20);
        for (const Entry& e : rank.entries) {
            put(body, e.node, 4);
            put(body, e.score, 4);
            if (body.size() >= (1u << 20)) { f.write(body.data(), static_cast<std::streamsize>(body.size())); body.clear(); }
        }
        put(body, rank.trailer.size(), 4);
        body += rank.trailer;
        f.write(body.data(), static_cast<std::streamsize>(body.size()));
        if (!f.flush()) throw std::runtime_error("write failed: " + tmp);
    }
    if (std::rename(tmp.c_str(), path.c_str())) throw std::runtime_error("cannot rename " + tmp);
}

/**
 * @brief Read a ranked prefix of at most limit entries, validating the header, trailer and all entries returned;
 * throws on any violation.
 */
inline Rank read(const std::string& path, uint64_t limit = UINT64_MAX) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("cannot open " + path);
    const std::streamoff bytes = f.tellg();
    if (bytes < static_cast<std::streamoff>(HEADER_BYTES + 4)) throw std::runtime_error("truncated hubrank file");
    uint8_t header[HEADER_BYTES];
    f.seekg(0);
    if (!f.read(reinterpret_cast<char*>(header), sizeof(header))) throw std::runtime_error("truncated hubrank header");
    if (std::memcmp(header, MAGIC, sizeof(MAGIC))) throw std::runtime_error("not a hubrank file");
    if (get(header + 8, 4) == 1) {
        throw std::runtime_error("hubrank version 1 (with the source SHA-256) is no longer read; rebuild it with "
                                 "build_cache_rank: " + path);
    }
    if (get(header + 8, 4) != VERSION) throw std::runtime_error("unsupported hubrank version");
    if (get(header + 28, 4)) throw std::runtime_error("nonzero hubrank reserved field");

    Rank rank;
    rank.kind = static_cast<Kind>(get(header + 12, 4));
    rank.nodes = get(header + 16, 8);
    rank.degree = static_cast<uint32_t>(get(header + 24, 4));
    rank.source_bytes = get(header + 40, 8);

    const uint64_t count = get(header + 32, 8);
    constexpr size_t entry_bytes = 8;
    if (count > (static_cast<uint64_t>(bytes) - HEADER_BYTES - 4) / entry_bytes)
        throw std::runtime_error("truncated hubrank entries");
    const uint64_t trailer_offset = HEADER_BYTES + count * entry_bytes;
    f.seekg(static_cast<std::streamoff>(trailer_offset));
    uint8_t length[4];
    if (!f.read(reinterpret_cast<char*>(length), sizeof(length))) throw std::runtime_error("truncated hubrank trailer");
    const uint64_t len = get(length, 4);
    if (len > TRAILER_MAX || static_cast<uint64_t>(bytes) - trailer_offset - sizeof(length) != len)
        throw std::runtime_error("bad hubrank trailer length");
    rank.trailer.resize(len);
    if (!f.read(rank.trailer.data(), rank.trailer.size())) throw std::runtime_error("truncated hubrank trailer");

    f.seekg(HEADER_BYTES);
    rank.entries.resize(std::min(count, limit));
    std::array<uint8_t, 64u << 10> entries;
    for (size_t base = 0; base < rank.entries.size();) {
        const size_t take = std::min(rank.entries.size() - base, entries.size() / entry_bytes);
        if (!f.read(reinterpret_cast<char*>(entries.data()), take * entry_bytes))
            throw std::runtime_error("truncated hubrank entries");
        for (size_t i = 0; i < take; ++i) {
            const uint8_t* item = entries.data() + i * entry_bytes;
            rank.entries[base + i] = {static_cast<uint32_t>(get(item, 4)), static_cast<uint32_t>(get(item + 4, 4))};
        }
        base += take;
    }
    validate(rank);
    return rank;
}

}  // namespace cache_rank
