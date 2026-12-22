#pragma once
// The codebook file format: its header tags, the writer (node_image, write_node), the header and metric reads, and a
// codebook to load as a file or an image in memory. QuantizationGraph's constructor (index/qg.hpp) and
// RabitqNodeIndex (index/rabitq_node_index.hpp) read the rest. Host-only.
//
// File: "FGNODE01", uint32 version, n, dim, bits, metric (0 L2, 1 IP), uint64 seed. Version 2, RaBitQ, then
// holds uint32 NODE_ROT_FWHT and the code dimension cdim = node_paddim, the cdim FWHT signs pre-scaled by
// 1/sqrt(cdim), the rotated centroid[cdim], and n records of ceil(cdim * bits / 32) code words and float f_add,
// f_rescale. Version 4 adds the uint32 quantizer after cdim; QUANT_TBM (NODE_ROT_HAAR, cdim the power-of-two
// padded dim) then holds the Haar rows (HaarRotator::store, cdim x dim), the raw centroid[dim], the 2^bits
// normalized levels, and records of node_words code words and the factors {constant, MSE coefficient} for the
// int8 scan; QUANT_PQ (NODE_ROT_NONE, cdim the subspaces) holds the codewords (cdim x pq_width x 2^bits floats), the raw
// centroid[dim], each subspace's largest codeword distance, and records like version 2's. OPQ is QUANT_PQ under
// NODE_ROT_OPQ: its learned rotation R (dim x dim, x' = R x) follows the codewords, and the centroid is rotated.
// Rejected: version 1, dense-rotation RaBitQ (rotation tag 1 under QUANT_RBQ), and version 3, whose TurboQuant files
// carry the old quantizer ids (2 MSE-only, 1 with a QJL sign stage) and need rebuilding.

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <istream>
#include <stdexcept>
#include <streambuf>
#include <string>
#include <utility>
#include <vector>

#include "common/types.hpp"
#include "quant/layout.hpp"

/**
 * @brief Codebook rotation tags: the FWHT signs of RaBitQ codes, the Haar rows of TurboQuant codes, none for PQ codes,
 * and OPQ's learned rotation for PQ codes.
 */
inline constexpr uint32_t NODE_ROT_FWHT = 0;
inline constexpr uint32_t NODE_ROT_HAAR = 1;
inline constexpr uint32_t NODE_ROT_NONE = 2;
inline constexpr uint32_t NODE_ROT_OPQ = 3;

/** @brief The rotation tag of a quantizer's codebooks; opq picks OPQ's for QUANT_PQ. */
inline constexpr uint32_t node_rotation(QuantType quant, bool opq = false) {
    if (quant == QUANT_PQ) return opq ? NODE_ROT_OPQ : NODE_ROT_NONE;
    return quant == QUANT_TBM ? NODE_ROT_HAAR : NODE_ROT_FWHT;
}

/** @brief A codebook to load: a file, or an image in memory in the same format (node_image). */
struct CodebookSource {
    std::string path;                     // the file, or the name an image's errors give
    const std::vector<char>* image = nullptr;
    CodebookSource(const std::string& file) : path(file) {}
    CodebookSource(const char* file) : path(file) {}
    CodebookSource(const std::vector<char>& bytes, std::string name) : path(std::move(name)), image(&bytes) {}
};

/** @brief Read-only stream buffer over a codebook image, so an image parses as a file does. */
class ImageBuffer : public std::streambuf {
public:
    explicit ImageBuffer(const std::vector<char>& bytes) {
        char* first = const_cast<char*>(bytes.data());
        setg(first, first, first + bytes.size());
    }
};

/**
 * @brief Return a codebook image in this format with its n records zeroed, and set records_at to the
 * byte offset of record 0, where an encoder writes the records in place; throws on a wrongly shaped payload.
 * @param metric 0 for L2, 1 for IP
 * @param seed rotation seed, recorded only
 * @param rotation QUANT_RBQ: the cdim = node_paddim FWHT signs scaled by 1/sqrt(cdim); QUANT_TBM: the Haar rows;
 * QUANT_PQ: the codewords, then for OPQ the rotation R (dim x dim)
 * @param centroid QUANT_RBQ: rotated centroid, cdim floats; OPQ: R times the centroid, dim floats; the others: raw
 * centroid, dim floats
 * @param quant QUANT_RBQ writes version 2; the others write version 4 with the levels
 * @param levels MSE-only TurboQuant normalized levels, 2^bits entries; QUANT_PQ: the largest codeword distance of each
 * subspace, which sets the subspace count; empty for QUANT_RBQ
 * @param opq QUANT_PQ only: the codebook is OPQ's, with R after the codewords
 */
inline std::vector<char> node_image(uint32_t n, uint32_t dim, uint32_t bits, uint32_t metric, uint64_t seed,
                                    const std::vector<float>& rotation, const std::vector<float>& centroid,
                                    size_t& records_at, QuantType quant = QUANT_RBQ,
                                    const std::vector<float>& levels = {}, bool opq = false) {
    const bool turbo = quant_turbo(quant), pq = quant == QUANT_PQ;
    const uint32_t cdim = turbo ? uint32_t(1) << static_cast<uint32_t>(std::ceil(std::log2(dim)))
                        : pq    ? static_cast<uint32_t>(levels.size())
                                : static_cast<uint32_t>(node_paddim(int(dim), int(bits)));
    const size_t rsize = turbo ? size_t(cdim) * dim
                       : pq    ? pq_words_size(int(dim), int(cdim), int(bits)) + (opq ? size_t(dim) * dim : 0)
                               : size_t(cdim);
    const size_t nlevel = size_t(1) << bits;
    const bool tail = turbo ? levels.size() == nlevel && metric <= 1 &&
                                  node_valid(quant, static_cast<int>(bits))
                       : pq ? pq_shape_valid(int(dim), int(cdim), int(bits))
                            : quant == QUANT_RBQ && levels.empty();
    if (!tail || (opq && !pq) || rotation.size() != rsize || centroid.size() != (turbo || pq ? dim : cdim))
        throw std::runtime_error("Node-codebook payload shape mismatch");
    const size_t words = static_cast<size_t>(node_words(static_cast<int>(cdim), static_cast<int>(bits)));
    const uint32_t head[5] = {turbo || pq ? 4u : 2u, n, dim, bits, metric};
    const uint32_t extra[3] = {node_rotation(quant, opq), cdim, static_cast<uint32_t>(quant)};
    const size_t extras = turbo || pq ? 12 : 8;
    records_at = 8 + sizeof(head) + sizeof(seed) + extras + (rotation.size() + centroid.size() + levels.size()) * 4;
    std::vector<char> image(records_at + size_t(n) * (words + node_factors()) * 4, 0);
    char* at = image.data();
    const auto put = [&at](const void* src, size_t bytes) {
        std::memcpy(at, src, bytes);
        at += bytes;
    };
    put("FGNODE01", 8);
    put(head, sizeof(head));
    put(&seed, sizeof(seed));
    put(extra, extras);
    put(rotation.data(), rotation.size() * 4);
    put(centroid.data(), centroid.size() * 4);
    put(levels.data(), levels.size() * 4);
    return image;
}

/**
 * @brief Write a codebook in this format (node_image with the records filled); throws on a wrongly
 * shaped payload or a failed write.
 * @param records n records of node_words code words and node_factors float factors
 */
inline void write_node(const std::string& path, uint32_t n, uint32_t dim, uint32_t bits, uint32_t metric, uint64_t seed,
                      const std::vector<float>& rotation, const std::vector<float>& centroid,
                      const std::vector<uint32_t>& records, QuantType quant = QUANT_RBQ,
                      const std::vector<float>& levels = {}) {
    size_t at = 0;
    std::vector<char> image = node_image(n, dim, bits, metric, seed, rotation, centroid, at, quant, levels);
    if (records.size() * 4 != image.size() - at) throw std::runtime_error("Node-codebook payload shape mismatch");
    std::memcpy(image.data() + at, records.data(), records.size() * 4);
    std::ofstream f(path, std::ios::binary);
    f.write(image.data(), static_cast<std::streamsize>(image.size()));
    if (!f) throw std::runtime_error("Cannot write node codebook: " + path);
}

/** @brief The fixed fields at the front of a codebook, up to the rotation payload. */
struct NodeHeader {
    uint32_t version = 0, n = 0, dim = 0, bits = 0, metric = 0;  // metric 0 L2, 1 IP
    uint64_t seed = 0;
    uint32_t rotation = 0;                                       // a NODE_ROT_* tag
    uint32_t cdim = 0;                                           // code dimension
    QuantType quant = QUANT_RBQ;                                 // version 4 stores it; version 2 is RaBitQ
    /** @brief Bytes of the header in the file. */
    size_t bytes() const { return version == 4 ? 48 : 44; }
};

/**
 * @brief Read a codebook's header, leaving the stream at the rotation payload. Callers check the shape and what they
 * support.
 * @throws std::runtime_error on a short read, a wrong magic, version 1 or 3, a metric other than L2 or IP, or an
 * unknown quantizer
 */
inline NodeHeader read_node_header(std::istream& in, const std::string& path) {
    char magic[8]{};
    uint32_t head[5]{};
    NodeHeader h;
    in.read(magic, 8);
    in.read(reinterpret_cast<char*>(head), sizeof(head));
    in.read(reinterpret_cast<char*>(&h.seed), sizeof(h.seed));
    if (in && !std::memcmp(magic, "FGNODE01", 8) && head[0] == 3)
        throw std::runtime_error(
            "Version 3 node codebook (old TurboQuant quantizer ids), rebuild it with build_codebook: " + path);
    if (!in || std::memcmp(magic, "FGNODE01", 8) || (head[0] != 2 && head[0] != 4) || head[4] > 1)
        throw std::runtime_error("Invalid or unsupported node-codebook header or version: " + path);
    h.version = head[0], h.n = head[1], h.dim = head[2], h.bits = head[3], h.metric = head[4];
    uint32_t extra[3] = {0, 0, static_cast<uint32_t>(QUANT_RBQ)};
    in.read(reinterpret_cast<char*>(extra), h.version == 4 ? 12 : 8);
    if (!in || extra[2] > static_cast<uint32_t>(QUANT_PQ))
        throw std::runtime_error("Invalid or unsupported node-codebook quantizer: " + path);
    h.rotation = extra[0], h.cdim = extra[1], h.quant = static_cast<QuantType>(extra[2]);
    return h;
}

/** @brief Read the metric (1 = IP, 0 = L2) from a codebook header: "FGNODE01", uint32 version, n, dim, bits, metric. */
inline MetricType codebook_metric(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    char magic[8]{};
    uint32_t head[5]{};
    f.read(magic, sizeof(magic));
    f.read(reinterpret_cast<char*>(head), sizeof(head));
    if (!f || std::memcmp(magic, "FGNODE01", 8) != 0 || head[4] > 1)
        throw std::runtime_error("Cannot read node-codebook header: " + path);
    return head[4] == 1 ? METRIC_IP : METRIC_L2;
}
