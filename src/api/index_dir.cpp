// The index folders of the public API (include/fastgann/fastgann.hpp): build_index and its manifest, load and
// load_from_files on either device, the Index they return, and report. Host-only.

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "api/params.hpp"
#include "common/log.hpp"
#include "fastgann/fastgann.hpp"
#include "index/rabitq_node_index.hpp"
#include "io/config_file.hpp"
#include "io/output_file.hpp"
#include "io/vector_file.hpp"
#include "preprocessing/cache_rank/build_rank.hpp"
#include "preprocessing/codebook/codebook.hpp"
#include "preprocessing/codebook/edge_codes.hpp"

namespace fastgann {

namespace {

namespace fs = std::filesystem;

constexpr const char* MANIFEST = "index.toml";
constexpr const char* GRAPH = "graph";
constexpr const char* CODEBOOK = "codebook";
constexpr const char* CACHE_RANK = "cache_rank";

using Table = std::map<std::string, config::Value>;

/** @brief Two tables hold the same settings, ignoring their lines and the file name. */
bool same(const Table& a, const Table& b) {
    const auto settings = [](const Table& t) {
        std::map<std::string, std::string> out;
        for (const auto& [key, value] : t) {
            if (key != "file") out[key] = config::format(value);
        }
        return out;
    };
    return settings(a) == settings(b);
}

/** @brief The manifest has this table with these settings, and its file exists in dir. */
bool reusable(const config::Document& old, const std::string& table, const Table& want, const fs::path& dir) {
    const auto t = old.tables.find(table);
    if (t == old.tables.end() || !same(t->second, want)) return false;
    const auto file = t->second.find("file");
    const auto* name = file == t->second.end() ? nullptr : std::get_if<std::string>(&file->second.data);
    return name && fs::is_regular_file(dir / *name);
}

void write_manifest(const fs::path& path, const config::Document& doc) {
    write_file(path.string(), [&](std::ofstream& f) {
        f << "# Written by fastgann::build_index. load reads it, and build_index reuses the files whose settings match.\n";
        for (const char* table : {"base", GRAPH, CODEBOOK, CACHE_RANK}) {
            const auto t = doc.tables.find(table);
            if (t == doc.tables.end()) continue;
            f << "\n[" << table << "]\n";
            for (const auto& [key, value] : t->second) f << key << " = " << config::format(value) << "\n";
        }
    });
}

/** @brief The base file's size and modification time, which stand in for its contents. */
Table base_stamp(const std::string& path) {
    const int64_t bytes = static_cast<int64_t>(fs::file_size(path));
    const int64_t modified = static_cast<int64_t>(fs::last_write_time(path).time_since_epoch().count());
    return {{"bytes", {bytes, 0}}, {"modified", {modified, 0}}};
}

const std::string& text_entry(const config::Document& doc, const std::string& table, const std::string& key) {
    const std::invalid_argument missing(doc.path + ": missing " + key + " in [" + table + "]");
    const auto t = doc.tables.find(table);
    if (t == doc.tables.end()) throw missing;
    const auto v = t->second.find(key);
    if (v == t->second.end() || !std::get_if<std::string>(&v->second.data)) throw missing;
    return std::get<std::string>(v->second.data);
}

}  // namespace

Index::Index(GpuIndex index) : gpu_(std::make_unique<GpuIndex>(std::move(index))) {}
Index::Index(CpuIndex index) : cpu_(std::make_unique<CpuIndex>(std::move(index))) {}

void Index::search(const float* queries, size_t nq, const SearchParams& params, uint32_t* ids, float* dists,
                   SearchStats* stats) {
    if (gpu_) {
        gpu_->search(queries, nq, GpuSearchParams{params.k, params.beam, params.warmup, params.repeat}, ids, dists,
                     stats);
    } else {
        cpu_->search(queries, nq, CpuSearchParams{params.k, params.beam, params.pruning, params.threshold,
                                                  params.threads, params.warmup, params.repeat}, ids, dists, stats);
    }
}

Device Index::device() const { return gpu_ ? Device::GPU : Device::CPU; }
size_t Index::size() const { return gpu_ ? gpu_->size() : cpu_->size(); }
size_t Index::dim() const { return gpu_ ? gpu_->dim() : cpu_->dim(); }
int Index::degree() const { return gpu_ ? gpu_->degree() : cpu_->degree(); }
GpuIndex* Index::gpu() { return gpu_.get(); }
CpuIndex* Index::cpu() { return cpu_.get(); }

void build_index(const Vectors& vectors, const std::string& dir, const Params& params) {
    if (vectors.path.empty() || vectors.data != nullptr) {
        throw std::invalid_argument("build_index needs the base vectors as a file, which load reads again");
    }
    check_index(params);
    if (!fs::is_regular_file(vectors.path)) throw std::invalid_argument("No base vector file " + vectors.path);
    const fs::path folder(dir);
    Vectors base = vectors;
    base.path = fs::canonical(vectors.path).string();
    base.type = input_type(vectors);
    // the folder's own files, and the new ones a rebuild writes first, would overwrite a base of the same name
    for (const std::string name : {"index.toml", "graph", "codebook", "cache_rank", "graph.new", "codebook.new",
                                   "cache_rank.new"}) {
        if (fs::exists(folder / name) && fs::equivalent(folder / name, base.path)) {
            throw std::invalid_argument("The base file " + base.path + " is the index's " + name + " file: keep the "
                                        "base vectors out of the index folder's files in " + dir);
        }
    }
    size_t n = 0, dim = 0;
    {
        const BaseRows rows(base);
        n = rows.count();
        dim = rows.dim();
    }
    // settings the build would reject fail here, before any file of the folder changes
    const bool out_of_core = params.index.device == Device::GPU && params.index.placement == Placement::OutOfCore;
    if (params.codebook.layout == CodeLayout::PerNode) {
        const CodebookParams codes = resolve_codebook(params.codebook, dim);
        if (params.index.device == Device::CPU) {
            if (const std::string problem = node_lines_problem(dim, codes.bits); !problem.empty()) {
                throw std::invalid_argument(problem);
            }
        }
    } else {
        check_edge_shape(n, dim, params.codebook.quantizer == Quantizer::PQ);
    }
    if (out_of_core) cache_rank::resolve(params.index.cache.rank, static_cast<uint32_t>(params.graph.degree));
    fs::create_directories(folder);
    const fs::path manifest = folder / MANIFEST;
    config::Document old;
    if (fs::exists(manifest)) {
        try {
            old = config::read(manifest.string());
        } catch (const std::invalid_argument& e) {
            log_warn("Index: rebuilding every file, as the manifest is unreadable: %s\n", e.what());
        }
    }

    // a rewritten base, of a new size or modification time, rebuilds every file
    config::Document out{manifest.string(), {}, {}};
    out.tables["base"] = base_stamp(base.path);
    out.tables["base"].insert({{"path", {base.path, 0}},
                               {"type", {type_name(base.type), 0}},
                               {"n", {static_cast<int64_t>(n), 0}},
                               {"dim", {static_cast<int64_t>(dim), 0}}});
    const auto base_table = old.tables.find("base");
    const bool same_base = base_table != old.tables.end() && same(base_table->second, out.tables["base"]);
    // new files are built as <name>.new and replace the old ones together once every step succeeds, so a failed
    // build leaves the old index as it was
    std::vector<std::string> fresh;
    const auto file = [&](const char* table) {
        const std::string path = (folder / table).string();
        return std::find(fresh.begin(), fresh.end(), table) != fresh.end() ? path + ".new" : path;
    };
    const auto step = [&](const char* table, Table want, bool keep, const auto& build) {
        want["file"] = {std::string(table), 0};
        if (keep && reusable(old, table, want, folder)) {
            log_info("Index: reusing %s\n", file(table).c_str());
        } else {
            fresh.push_back(table);
            build(file(table));
            keep = false;
        }
        out.tables[table] = std::move(want);
        return keep;
    };
    try {
        const bool same_graph = step(GRAPH, graph_table(params.graph), same_base,
                                     [&](const std::string& path) { build_graph(base, path, params.graph); });
        // per-edge codes and a cache rank belong to their graph
        const bool per_edge = params.codebook.layout == CodeLayout::PerEdge;
        step(CODEBOOK, codebook_table(params.codebook), same_base && (same_graph || !per_edge),
             [&](const std::string& path) { build_codebook(base, path, params.codebook, file(GRAPH)); });
        const auto t = old.tables.find(CACHE_RANK);
        if (out_of_core) {
            step(CACHE_RANK, rank_table(params.index.cache.rank), same_base && same_graph, [&](const std::string& path) {
                build_cache_rank(base, file(GRAPH), path, params.index.cache.rank);
            });
        } else if (same_base && same_graph && t != old.tables.end() && reusable(old, CACHE_RANK, t->second, folder)) {
            out.tables[CACHE_RANK] = t->second;  // one from an earlier build stays while it still matches
        }
    } catch (...) {
        std::error_code ignored;  // the build's own error is the one to report
        for (const auto& table : fresh) fs::remove(folder / (table + ".new"), ignored);
        throw;
    }

    // drop the entries of the files being replaced, swap the files in, then record them: an interrupted swap leaves
    // an index that load refuses, never one that mixes builds
    if (!fresh.empty()) {
        config::Document gap = out;
        for (const auto& table : fresh) gap.tables.erase(table);
        write_manifest(manifest, gap);
        for (const auto& table : fresh) fs::rename(folder / (table + ".new"), folder / table);
    }
    // a cache rank the old manifest listed and the new one drops; a file it never listed is left alone
    if (old.tables.count(CACHE_RANK) && !out.tables.count(CACHE_RANK)) fs::remove(folder / CACHE_RANK);
    write_manifest(manifest, out);
}

Index load(const std::string& dir, const Params& params) {
    const fs::path folder(dir);
    const fs::path manifest = folder / MANIFEST;
    if (!fs::exists(manifest)) {
        throw std::invalid_argument("No index in " + dir + ": build it there with build_index");
    }
    const config::Document doc = config::read(manifest.string());
    Vectors base;
    base.path = text_entry(doc, "base", "path");
    base.type = type_value(doc, "base", "type");
    if (!fs::is_regular_file(base.path)) {
        throw std::invalid_argument("The base file " + base.path + " of the index in " + dir +
                                    " is missing; load reads the vectors from where build_index found them");
    }
    // the graph and codes belong to the base file as build_index read it
    const auto saved = doc.tables.find("base");
    for (const auto& [key, value] : base_stamp(base.path)) {
        const auto entry = saved->second.find(key);
        if (entry == saved->second.end() || config::format(entry->second) != config::format(value)) {
            throw std::invalid_argument("The base file " + base.path + " changed after build_index built " + dir +
                                        ": run build_index again");
        }
    }
    const std::string graph = (folder / text_entry(doc, GRAPH, "file")).string();
    const std::string codebook = (folder / text_entry(doc, CODEBOOK, "file")).string();
    const bool per_edge = text_entry(doc, CODEBOOK, "layout") == layout_name(CodeLayout::PerEdge);
    if (params.index.device == Device::CPU) return Index(CpuIndex::load(base, graph, codebook));
    if (per_edge) {
        throw std::invalid_argument("The index in " + dir + " has per-edge codes, which are searched on the CPU: set "
                                    "device to \"cpu\"");
    }
    GpuLoadParams load = gpu_load_params(params);
    Shard shard{base, graph, codebook, ""};
    if (doc.tables.count(CACHE_RANK)) {
        shard.cache_rank = (folder / text_entry(doc, CACHE_RANK, "file")).string();
        load.cache.rank = rank_params(doc, CACHE_RANK);  // the rule the saved rank was built with
    }
    return Index(GpuIndex::load({shard}, load));
}

Index load_from_files(const Vectors& vectors, const std::string& graph, const std::string& codebook,
                      const Params& params) {
    if (params.index.device == Device::CPU) return Index(CpuIndex::load(vectors, graph, codebook));
    return Index(GpuIndex::load(vectors, graph, codebook, gpu_load_params(params)));
}

Report report(const uint32_t* ids, size_t nq, int k, const SearchStats& stats, const Rows<uint32_t>* groundtruth) {
    Report r;
    r.queries = nq;
    r.k = k;
    r.beam = stats.beam;
    if (groundtruth) r.recall = recall(ids, nq, k, *groundtruth);
    r.seconds = stats.seconds;
    r.end_to_end_seconds = stats.seconds;
    for (size_t s = 0; s < stats.shard_seconds.size(); ++s) {
        const double shard = stats.query_copy.at(s) + stats.shard_seconds[s] + stats.result_copy.at(s);
        r.end_to_end_seconds = std::max(r.end_to_end_seconds, shard + stats.merge_seconds);
    }
    r.qps = r.seconds > 0 ? static_cast<double>(nq) / r.seconds : 0;
    r.end_to_end_qps = r.end_to_end_seconds > 0 ? static_cast<double>(nq) / r.end_to_end_seconds : 0;

    char line[160];
    std::string text;
    const auto add = [&](int length) { text.append(line, static_cast<size_t>(std::max(length, 0))); };
    add(std::snprintf(line, sizeof(line), "Queries       %zu\n", nq));
    add(std::snprintf(line, sizeof(line), "Top-k         %d\n", k));
    if (stats.beam > 0) add(std::snprintf(line, sizeof(line), "Beam          %d\n", stats.beam));
    if (groundtruth) add(std::snprintf(line, sizeof(line), "Recall@%-6d %.2f%%\n", k, r.recall));
    add(std::snprintf(line, sizeof(line), "Search time   %.3f ms, %.0f QPS\n", r.seconds * 1e3, r.qps));
    if (!stats.shard_seconds.empty()) {
        add(std::snprintf(line, sizeof(line), "End to end    %.3f ms, %.0f QPS (with copies and merge)\n",
                          r.end_to_end_seconds * 1e3, r.end_to_end_qps));
    }
    std::cout << text << std::flush;
    return r;
}

}  // namespace fastgann
