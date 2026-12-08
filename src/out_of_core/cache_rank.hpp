#pragma once
// Building a cache rank under either method (CacheRankMethod): the shared in-degree count, the in-degree rank (nodes
// by in-degree, highest first), the hop-degree-path rank (nodes near the entry point first, then those of high
// in-degree, then by the in-path walks into them), the rule a load or build_cache_rank resolves from CacheRankParams,
// and the trailer a search checks a saved rank against. Host-only, no CUDA.

#include <omp.h>

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "files/rank_file.hpp"
#include "fastgann/fastgann.hpp"

namespace cache_rank {

// ── in-degree ──

/** @brief Return the JSON provenance trailer of an in-degree rank; the rank depends on the graph alone. */
inline std::string in_degree_trailer() { return "{\"score\":\"indegree\"}"; }

/**
 * @brief Return the in-degree of every node. An id counts once per row; ids >= nodes (PAD included) and self edges
 * are skipped.
 * @param neighbors neighbors(u) returns a pointer to node u's degree neighbor ids
 */
template <typename NEIGHBORS>
std::vector<uint32_t> in_degrees(size_t nodes, uint32_t degree, NEIGHBORS neighbors) {
    std::vector<uint32_t> in_degree(nodes, 0);
#pragma omp parallel for schedule(static)
    for (size_t u = 0; u < nodes; ++u) {
        const uint32_t* row = neighbors(u);
        for (uint32_t i = 0; i < degree; ++i) {
            const uint32_t v = row[i];
            if (v >= nodes || v == u || std::find(row, row + i, v) != row + i) continue;
#pragma omp atomic update
            ++in_degree[v];
        }
    }
    return in_degree;
}

/**
 * @brief Rank the nodes of a fixed-degree graph for cache preloading by in-degree, highest first; the lower node id
 * breaks ties.
 * @param slots entries to keep, at most nodes
 * @param neighbors neighbors(u) returns a pointer to node u's degree neighbor ids
 * @return an in-degree Rank of `slots` entries, scored slots down to 1, with its trailer; source_bytes is the size of
 * the graph file
 */
template <typename NEIGHBORS>
Rank in_degree_rank(size_t nodes, uint32_t degree, size_t slots, NEIGHBORS neighbors) {
    if (slots == 0 || slots > nodes || degree == 0) {
        throw std::invalid_argument("Invalid graph or slot count for the cache rank");
    }
    const std::vector<uint32_t> in_degree = in_degrees(nodes, degree, neighbors);

    // a counting sort: bucket 0 holds the highest in-degree, nodes ascending within a bucket
    const uint32_t high = *std::max_element(in_degree.begin(), in_degree.end());
    std::vector<size_t> start(static_cast<size_t>(high) + 2, 0);
    for (const uint32_t d : in_degree) ++start[high - d + 1];
    for (size_t b = 1; b < start.size(); ++b) start[b] += start[b - 1];
    std::vector<uint32_t> order(nodes);
    for (size_t v = 0; v < nodes; ++v) order[start[high - in_degree[v]]++] = static_cast<uint32_t>(v);

    Rank rank;
    rank.kind = Kind::INDEGREE;
    rank.nodes = nodes;
    rank.degree = degree;
    rank.source_bytes = 8 + static_cast<uint64_t>(nodes) * degree * sizeof(uint32_t);
    rank.entries.reserve(slots);
    for (size_t i = 0; i < slots; ++i) rank.entries.push_back({order[i], static_cast<uint32_t>(slots - i)});
    rank.trailer = in_degree_trailer();
    return rank;
}

// ── hop-degree-path ──

/** @brief The rule a hop-degree-path rank orders nodes by. */
struct HopDegreePathRule {
    int hops = 4;                         // first the nodes within this many hops of the entry
    uint32_t in_degree = 0;               // then the nodes with at least this in-degree; 0: twice the graph degree
    int steps = 2;                        // then by the walks of this length into the node over top degree/2 edges
};

/** @brief Return the out-edges per node the in-path walk follows: the first half of each adjacency list. */
inline uint32_t path_neighbors(uint32_t degree) { return degree / 2; }

/**
 * @brief Resolve a rule for a graph of this degree: an in-degree threshold of 0 becomes twice the degree. Throws
 * std::invalid_argument unless hops and steps are in 1..8.
 */
inline HopDegreePathRule resolve(HopDegreePathRule rule, uint32_t degree) {
    if (rule.hops < 1 || rule.hops > 8) throw std::invalid_argument("Cache rank hops must be in 1..8");
    if (rule.steps < 1 || rule.steps > 8) throw std::invalid_argument("Cache rank path steps must be in 1..8");
    if (rule.in_degree == 0) rule.in_degree = 2 * degree;
    return rule;
}

/**
 * @brief Return the JSON provenance trailer of a hop-degree-path rank: the rule and the entry it was built for. A
 * search compares it whole, so a rank built under another rule or entry is rejected. Its "inpath" score name is the
 * file's from before the method had its full name, kept so saved ranks stay valid.
 * @param neighbors out-edges per node the walk follows (path_neighbors)
 */
inline std::string hop_degree_path_trailer(uint32_t entry, uint32_t neighbors, const HopDegreePathRule& rule) {
    return "{\"score\":\"inpath\",\"steps\":" + std::to_string(rule.steps) + ",\"neighbors\":" +
           std::to_string(neighbors) + ",\"priority_hops\":" + std::to_string(rule.hops) +
           ",\"priority_indegree_min\":" + std::to_string(rule.in_degree) + ",\"entry\":" + std::to_string(entry) + "}";
}

/**
 * @brief Rank the nodes of a fixed-degree graph for cache preloading, best first.
 *
 * Reachable nodes come before unreachable ones. Among each, nodes within rule.hops of the entry come first, then
 * nodes with in-degree at least rule.in_degree, then by the count of walks of rule.steps edges into the node, each
 * walk following only the first degree/2 neighbors of every node; the lower node id breaks ties.
 *
 * In-degree is in_degrees. Hops are a breadth-first search from the entry over all edges.
 *
 * @param slots entries to keep, at most nodes
 * @param rule the ordering rule, already resolved for this degree
 * @param neighbors neighbors(u) returns a pointer to node u's degree neighbor ids
 * @return a hop-degree-path Rank of `slots` entries, scored slots down to 1, with its trailer; source_bytes is the
 * size of the graph file
 */
template <typename NEIGHBORS>
Rank hop_degree_path_rank(size_t nodes, uint32_t degree, uint32_t entry, size_t slots, const HopDegreePathRule& rule,
                          NEIGHBORS neighbors) {
    if (entry >= nodes || slots == 0 || slots > nodes || degree < 2) {
        throw std::invalid_argument("Invalid graph, entry or slot count for the cache rank");
    }
    // [1] in-degree
    const std::vector<uint32_t> in_degree = in_degrees(nodes, degree, neighbors);

    // [2] hop distance from the entry, 255 for unreachable nodes
    constexpr uint8_t UNREACHED = 255;
    std::vector<uint8_t> hops(nodes, UNREACHED);
    std::vector<uint32_t> frontier{entry}, next;
    hops[entry] = 0;
    for (int level = 1; !frontier.empty(); ++level) {
        next.clear();
        const uint8_t label = static_cast<uint8_t>(std::min(level, 254));
#pragma omp parallel
        {
            std::vector<uint32_t> local;
#pragma omp for schedule(dynamic, 1024) nowait
            for (size_t f = 0; f < frontier.size(); ++f) {
                const uint32_t* row = neighbors(frontier[f]);
                for (uint32_t i = 0; i < degree; ++i) {
                    const uint32_t v = row[i];
                    if (v >= nodes || hops[v] != UNREACHED) continue;
                    uint8_t expect = UNREACHED;
                    if (__atomic_compare_exchange_n(&hops[v], &expect, label, false, __ATOMIC_RELAXED,
                                                    __ATOMIC_RELAXED)) {
                        local.push_back(v);
                    }
                }
            }
#pragma omp critical
            next.insert(next.end(), local.begin(), local.end());
        }
        frontier.swap(next);
    }

    // [3] walks of rule.steps edges over the first degree/2 neighbors, saturating below the tier bits
    constexpr uint64_t WALK_MAX = (uint64_t(1) << 61) - 1;
    const uint32_t lead = path_neighbors(degree);
    std::vector<uint64_t> score(nodes, 1), walk(nodes);
    for (int step = 0; step < rule.steps; ++step) {
        std::fill(walk.begin(), walk.end(), 0);
#pragma omp parallel for schedule(static)
        for (size_t u = 0; u < nodes; ++u) {
            const uint32_t* row = neighbors(u);
            const uint64_t weight = score[u];
            for (uint32_t i = 0; i < lead; ++i) {
                const uint32_t v = row[i];
                if (v >= nodes || v == u) continue;
#pragma omp atomic update
                walk[v] += weight;
            }
        }
#pragma omp parallel for schedule(static)
        for (size_t v = 0; v < nodes; ++v) walk[v] = std::min(walk[v], WALK_MAX);
        walk.swap(score);
    }

    // [4] the tier in the top three bits: reachable first, then within hops, then in-degree
    std::vector<uint32_t> order(nodes);
#pragma omp parallel for schedule(static)
    for (size_t v = 0; v < nodes; ++v) {
        const bool reachable = hops[v] != UNREACHED;
        const uint64_t tier = 2 * (hops[v] <= rule.hops) + (in_degree[v] >= rule.in_degree) + (reachable ? 2 : 0);
        score[v] |= tier << 61;
        order[v] = static_cast<uint32_t>(v);
    }
    const auto precedes = [&](uint32_t a, uint32_t b) { return score[a] != score[b] ? score[a] > score[b] : a < b; };
    if (slots < nodes) std::nth_element(order.begin(), order.begin() + slots, order.end(), precedes);
    std::sort(order.begin(), order.begin() + slots, precedes);

    Rank rank;
    rank.kind = Kind::HOP_DEGREE_PATH;
    rank.nodes = nodes;
    rank.degree = degree;
    rank.source_bytes = 8 + static_cast<uint64_t>(nodes) * degree * sizeof(uint32_t);
    rank.entries.reserve(slots);
    for (size_t i = 0; i < slots; ++i) rank.entries.push_back({order[i], static_cast<uint32_t>(slots - i)});
    rank.trailer = hop_degree_path_trailer(entry, lead, rule);
    return rank;
}

// ── the method ──

/** @brief The method of a cache rank and, for HOP_DEGREE_PATH, its rule. */
struct Rule {
    Kind method = Kind::HOP_DEGREE_PATH;
    HopDegreePathRule path;               // used by HOP_DEGREE_PATH only
};

/** @brief Return the name of a rank method, as logs and errors print it. */
inline const char* method_name(Kind method) {
    return method == Kind::INDEGREE ? "in-degree" : method == Kind::HOP_DEGREE_PATH ? "hop-degree-path" : "unknown";
}

/**
 * @brief Resolve a rule for a graph of this degree (see resolve(HopDegreePathRule, uint32_t)). Throws
 * std::invalid_argument on an unknown method or a rule out of range.
 */
inline Rule resolve(Rule rule, uint32_t degree) {
    if (rule.method != Kind::INDEGREE && rule.method != Kind::HOP_DEGREE_PATH) {
        throw std::invalid_argument("Unknown cache rank method");
    }
    rule.path = resolve(rule.path, degree);
    return rule;
}

/**
 * @brief Return the resolved rule of the public parameters for a graph of this degree; shared by Index::load and
 * build_cache_rank. Throws std::invalid_argument when they are out of range.
 */
inline Rule resolve(const fastgann::CacheRankParams& params, uint32_t degree) {
    if (params.in_degree < 0) throw std::invalid_argument("Cache rank in_degree must be at least 0");
    Rule rule;
    switch (params.method) {
        case fastgann::CacheRankMethod::HopDegreePath: rule.method = Kind::HOP_DEGREE_PATH; break;
        case fastgann::CacheRankMethod::InDegree: rule.method = Kind::INDEGREE; break;
        default: throw std::invalid_argument("Unknown cache rank method");
    }
    rule.path = {params.hops, static_cast<uint32_t>(params.in_degree), params.path_steps};
    return resolve(rule, degree);
}

/** @brief Return the trailer a rank of this rule, graph degree and entry carries; a search compares it whole. */
inline std::string trailer(const Rule& rule, uint32_t entry, uint32_t degree) {
    return rule.method == Kind::INDEGREE ? in_degree_trailer()
                                         : hop_degree_path_trailer(entry, path_neighbors(degree), rule.path);
}

/**
 * @brief Rank the nodes of a fixed-degree graph for cache preloading under a resolved rule, best first.
 * @param entry the search's entry point; HOP_DEGREE_PATH only
 * @param slots entries to keep, at most nodes
 * @param neighbors neighbors(u) returns a pointer to node u's degree neighbor ids
 */
template <typename NEIGHBORS>
Rank build(const Rule& rule, size_t nodes, uint32_t degree, uint32_t entry, size_t slots, NEIGHBORS neighbors) {
    return rule.method == Kind::INDEGREE ? in_degree_rank(nodes, degree, slots, neighbors)
                                         : hop_degree_path_rank(nodes, degree, entry, slots, rule.path, neighbors);
}

}  // namespace cache_rank
