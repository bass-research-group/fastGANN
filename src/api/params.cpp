// load_params of the public API (include/fastgann/fastgann.hpp) and the tables of Params in config files and in
// build_index's manifest. Host-only.

#include "api/params.hpp"

#include <cmath>
#include <functional>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace fastgann {

namespace {

template <typename E>
using Names = std::vector<std::pair<E, const char*>>;

const Names<Device> DEVICES{{Device::GPU, "gpu"}, {Device::CPU, "cpu"}};
const Names<Placement> PLACEMENTS{{Placement::InMemory, "in_memory"}, {Placement::OutOfCore, "out_of_core"}};
const Names<DataType> TYPES{{DataType::Auto, "auto"}, {DataType::Float32, "float32"}, {DataType::Float16, "float16"},
                            {DataType::Uint8, "uint8"}};
const Names<CacheMiss> MISSES{{CacheMiss::Direct, "direct"}, {CacheMiss::Delayed, "delayed"}};
const Names<CacheRankMethod> METHODS{{CacheRankMethod::HopDegreePath, "hop_degree_path"},
                                     {CacheRankMethod::InDegree, "in_degree"}};
const Names<GraphBuilder> BUILDERS{{GraphBuilder::SymphonyQG, "symphonyqg"}, {GraphBuilder::DiskANN, "diskann"},
                                   {GraphBuilder::CAGRA, "cagra"}};
const Names<Quantizer> QUANTIZERS{{Quantizer::RaBitQ, "rabitq"}, {Quantizer::TurboQuant, "turboquant"},
                                  {Quantizer::PQ, "pq"}, {Quantizer::OPQ, "opq"}};
const Names<CodeLayout> LAYOUTS{{CodeLayout::PerNode, "per_node"}, {CodeLayout::PerEdge, "per_edge"}};
const Names<Metric> METRICS{{Metric::L2, "l2"}, {Metric::InnerProduct, "inner_product"}};
const Names<Pruning> PRUNINGS{{Pruning::Estimate, "estimate"}, {Pruning::Tail, "tail"}, {Pruning::Ratio, "ratio"},
                              {Pruning::Exact, "exact"}};

template <typename E>
std::string name_of(const Names<E>& names, E value) {
    for (const auto& [e, name] : names) {
        if (e == value) return name;
    }
    throw std::invalid_argument("Unknown enum value");
}

/** @brief Reads one value into a field, naming the file, line and key in errors. */
struct Reader {
    const std::string& path;
    const std::string& key;
    const config::Value& value;

    std::invalid_argument wrong(const std::string& what) const {
        return config::error(path, value.line, key + " " + what + ", not " + config::format(value));
    }
    int64_t whole(int64_t low, int64_t high) const {
        const auto* i = std::get_if<int64_t>(&value.data);
        if (!i) throw wrong("must be a whole number");
        if (*i < low || *i > high) {
            throw wrong("must be " + std::to_string(low) + " to " + std::to_string(high));
        }
        return *i;
    }
    void operator()(int& out, int low = 0) const { out = static_cast<int>(whole(low, std::numeric_limits<int>::max())); }
    void operator()(double& out) const {
        if (const auto* i = std::get_if<int64_t>(&value.data)) out = static_cast<double>(*i);
        else if (const auto* d = std::get_if<double>(&value.data)) out = *d;
        else throw wrong("must be a number");
    }
    void operator()(float& out) const {
        double d = 0;
        (*this)(d);
        if (!std::isfinite(d)) throw wrong("must be a finite number");
        out = static_cast<float>(d);
    }
    void operator()(std::vector<int>& out) const {
        const auto* list = std::get_if<std::vector<int64_t>>(&value.data);
        if (!list) throw wrong("must be a list of whole numbers, such as [0, 1]");
        out.clear();
        for (int64_t i : *list) {
            if (i < 0 || i > std::numeric_limits<int>::max()) throw wrong("must hold numbers from 0");
            out.push_back(static_cast<int>(i));
        }
    }
    template <typename E>
    void operator()(E& out, const Names<E>& names) const {
        const auto* s = std::get_if<std::string>(&value.data);
        std::string choices;
        for (const auto& [e, name] : names) {
            if (s && *s == name) {
                out = e;
                return;
            }
            choices += (choices.empty() ? "\"" : ", \"") + std::string(name) + "\"";
        }
        throw wrong("must be one of " + choices);
    }
};

using Field = std::function<void(const Reader&, Params&)>;

/** @brief The tables and keys of a config file, each with the field it sets. */
const std::map<std::string, std::map<std::string, Field>>& fields() {
    static const std::map<std::string, std::map<std::string, Field>> table{
        {"index",
         {{"device", [](const Reader& r, Params& p) { r(p.index.device, DEVICES); }},
          {"devices", [](const Reader& r, Params& p) { r(p.index.devices); }},
          {"placement", [](const Reader& r, Params& p) { r(p.index.placement, PLACEMENTS); }},
          {"dtype", [](const Reader& r, Params& p) { r(p.index.dtype, TYPES); }}}},
        {"index.cache",
         {{"cache_gib", [](const Reader& r, Params& p) {
               r(p.index.cache.cache_gib);
               if (!(p.index.cache.cache_gib > 0)) throw r.wrong("must be above 0, or inf to fill the GPU");
           }},
          {"miss", [](const Reader& r, Params& p) { r(p.index.cache.miss, MISSES); }}}},
        {"index.cache.rank",
         {{"method", [](const Reader& r, Params& p) { r(p.index.cache.rank.method, METHODS); }},
          {"hops", [](const Reader& r, Params& p) { r(p.index.cache.rank.hops, 1); }},
          {"in_degree", [](const Reader& r, Params& p) { r(p.index.cache.rank.in_degree); }},
          {"path_steps", [](const Reader& r, Params& p) { r(p.index.cache.rank.path_steps, 1); }}}},
        {"graph",
         {{"builder", [](const Reader& r, Params& p) { r(p.graph.builder, BUILDERS); }},
          {"degree", [](const Reader& r, Params& p) { r(p.graph.degree, 2); }},
          {"ef", [](const Reader& r, Params& p) { r(p.graph.ef, 1); }},
          {"iterations", [](const Reader& r, Params& p) { r(p.graph.iterations, 1); }},
          {"threads", [](const Reader& r, Params& p) { r(p.graph.threads); }},
          {"alpha", [](const Reader& r, Params& p) { r(p.graph.alpha); }},
          {"intermediate_degree", [](const Reader& r, Params& p) { r(p.graph.intermediate_degree, 1); }}}},
        {"codebook",
         {{"quantizer", [](const Reader& r, Params& p) { r(p.codebook.quantizer, QUANTIZERS); }},
          {"layout", [](const Reader& r, Params& p) { r(p.codebook.layout, LAYOUTS); }},
          {"bits", [](const Reader& r, Params& p) { r(p.codebook.bits); }},
          {"metric", [](const Reader& r, Params& p) { r(p.codebook.metric, METRICS); }},
          {"subspaces", [](const Reader& r, Params& p) { r(p.codebook.subspaces); }},
          {"threads", [](const Reader& r, Params& p) { r(p.codebook.threads); }}}},
        {"search",
         {{"k", [](const Reader& r, Params& p) { r(p.search.k, 1); }},
          {"beam", [](const Reader& r, Params& p) { r(p.search.beam, 1); }},
          {"threads", [](const Reader& r, Params& p) { r(p.search.threads); }},
          {"pruning", [](const Reader& r, Params& p) { r(p.search.pruning, PRUNINGS); }},
          {"threshold", [](const Reader& r, Params& p) { r(p.search.threshold); }},
          {"warmup", [](const Reader& r, Params& p) { r(p.search.warmup); }},
          {"repeat", [](const Reader& r, Params& p) { r(p.search.repeat, 1); }}}},
    };
    return table;
}

config::Value text(const std::string& s) { return {s, 0}; }
config::Value whole(int64_t i) { return {i, 0}; }
config::Value number(double d) { return {d, 0}; }

/** @brief The value of a manifest key; throws std::invalid_argument when it is missing or of another kind. */
template <typename T>
const T& entry(const config::Document& doc, const std::string& table, const std::string& key) {
    const auto t = doc.tables.find(table);
    if (t == doc.tables.end()) throw std::invalid_argument(doc.path + ": missing table [" + table + "]");
    const auto e = t->second.find(key);
    if (e == t->second.end()) throw std::invalid_argument(doc.path + ": missing " + key + " in [" + table + "]");
    const T* value = std::get_if<T>(&e->second.data);
    if (!value) throw config::error(doc.path, e->second.line, key + " has the wrong kind of value");
    return *value;
}

template <typename E>
E enum_entry(const config::Document& doc, const std::string& table, const std::string& key, const Names<E>& names) {
    const std::string& s = entry<std::string>(doc, table, key);
    for (const auto& [e, name] : names) {
        if (s == name) return e;
    }
    throw std::invalid_argument(doc.path + ": unknown " + key + " \"" + s + "\" in [" + table + "]");
}

}  // namespace

Params params_from(const config::Document& doc) {
    Params params;
    for (const auto& [table, entries] : doc.tables) {
        const auto known = fields().find(table);
        if (known == fields().end()) {
            int line = entries.empty() ? 0 : entries.begin()->second.line;
            if (const auto header = doc.table_lines.find(table); header != doc.table_lines.end()) line = header->second;
            if (table.empty()) throw config::error(doc.path, line, "a key must be inside a table, such as [search]");
            throw config::error(doc.path, line, "unknown table [" + table + "]");
        }
        for (const auto& [key, value] : entries) {
            const auto field = known->second.find(key);
            if (field == known->second.end()) {
                throw config::error(doc.path, value.line, "unknown key " + key + " in [" + table + "]");
            }
            field->second(Reader{doc.path, key, value}, params);
        }
    }
    return params;
}

Params load_params(const std::string& path) {
    const Params params = params_from(config::read(path));
    try {
        check_index(params);
        const SearchParams& s = params.search;
        if (s.beam < s.k) throw std::invalid_argument("search needs k at most beam");
        // pruning and its threshold are the CPU search's; the GPU search ignores them
        if (params.index.device == Device::CPU && s.pruning == Pruning::Tail && !(s.threshold > 0)) {
            throw std::invalid_argument("Tail pruning needs a threshold above 0");
        }
        if (params.index.device == Device::CPU && s.pruning == Pruning::Ratio && !(s.threshold >= 0 && s.threshold < 1)) {
            throw std::invalid_argument("Ratio pruning needs a threshold of 0 to below 1");
        }
    } catch (const std::invalid_argument& e) {
        throw std::invalid_argument(path + ": " + e.what());
    }
    return params;
}

void check_index(const Params& params) {
    const CodebookParams& c = params.codebook;
    const bool cpu = params.index.device == Device::CPU;
    if (c.layout == CodeLayout::PerEdge) {
        if (!cpu) throw std::invalid_argument("Per-edge codes are searched on the CPU: set device to \"cpu\"");
        if (c.quantizer != Quantizer::RaBitQ && c.quantizer != Quantizer::PQ) {
            throw std::invalid_argument("Per-edge codes are RaBitQ or PQ");
        }
        if (c.metric != Metric::L2) throw std::invalid_argument("Per-edge codes are for L2 distance");
        if (c.subspaces != 0 || (c.bits != 0 && c.bits != (c.quantizer == Quantizer::PQ ? 4 : 1))) {
            throw std::invalid_argument("Per-edge codes take subspaces 0 and bits 0 or their width: RaBitQ 1 bit, PQ 4 "
                                        "bits per 4 dimensions");
        }
        if (params.graph.degree % 32 != 0) {
            throw std::invalid_argument("Per-edge codes need a graph degree that is a multiple of 32");
        }
    } else if (cpu) {
        if (c.quantizer != Quantizer::RaBitQ || c.metric != Metric::L2) {
            throw std::invalid_argument("The CPU search with per-node codes takes RaBitQ codebooks for L2");
        }
        if (c.bits != 0 && c.bits != 1 && c.bits != 2 && c.bits != 4) {
            throw std::invalid_argument("The CPU search with per-node codes takes 1, 2 or 4 bits, or 0 to pick");
        }
    }
    if (cpu && params.index.placement == Placement::OutOfCore) {
        throw std::invalid_argument("Out-of-core placement is for the GPU: set device to \"gpu\"");
    }
}

GpuLoadParams gpu_load_params(const Params& params) {
    GpuLoadParams load;
    load.devices = params.index.devices;
    load.codebook = params.codebook;
    load.placement = params.index.placement;
    load.cache = params.index.cache;
    load.dtype = params.index.dtype;
    return load;
}

std::map<std::string, config::Value> graph_table(const GraphParams& p) {
    return {{"builder", text(name_of(BUILDERS, p.builder))},
            {"degree", whole(p.degree)},
            {"ef", whole(p.ef)},
            {"iterations", whole(p.iterations)},
            {"alpha", number(p.alpha)},
            {"intermediate_degree", whole(p.intermediate_degree)}};
}

std::map<std::string, config::Value> codebook_table(const CodebookParams& p) {
    return {{"quantizer", text(name_of(QUANTIZERS, p.quantizer))},
            {"layout", text(name_of(LAYOUTS, p.layout))},
            {"bits", whole(p.bits)},
            {"metric", text(name_of(METRICS, p.metric))},
            {"subspaces", whole(p.subspaces)}};
}

std::map<std::string, config::Value> rank_table(const CacheRankParams& p) {
    return {{"method", text(name_of(METHODS, p.method))},
            {"hops", whole(p.hops)},
            {"in_degree", whole(p.in_degree)},
            {"path_steps", whole(p.path_steps)}};
}

CacheRankParams rank_params(const config::Document& doc, const std::string& table) {
    CacheRankParams p;
    p.method = enum_entry(doc, table, "method", METHODS);
    p.hops = static_cast<int>(entry<int64_t>(doc, table, "hops"));
    p.in_degree = static_cast<int>(entry<int64_t>(doc, table, "in_degree"));
    p.path_steps = static_cast<int>(entry<int64_t>(doc, table, "path_steps"));
    return p;
}

std::string layout_name(CodeLayout layout) { return name_of(LAYOUTS, layout); }
std::string type_name(DataType type) { return name_of(TYPES, type); }

DataType type_value(const config::Document& doc, const std::string& table, const std::string& key) {
    return enum_entry(doc, table, key, TYPES);
}

}  // namespace fastgann
