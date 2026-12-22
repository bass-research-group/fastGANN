#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <string>
#include <vector>

#include "fastgann/fastgann.hpp"
#include "io/data_io.hpp"
#include "common/log.hpp"
#include "io/results.hpp"

/** @brief One search of a sweep: a top-k and a beam size. */
struct SweepPoint {
    int topk;
    int beam;
};

/**
 * @brief Command-line options: one data file, graph and codebook per shard, and optionally one in-path rank per shard.
 */
struct CliConfig {
    int total_shards = 1;
    std::vector<std::string> data_files;
    std::vector<std::string> graph_files;
    std::vector<std::string> codebooks;   // empty: the load builds them under codebook
    fastgann::CodebookParams codebook;
    bool codebook_flags = false;          // -quantizer, -bits, -subspaces or -metric given
    std::vector<std::string> cache_preloads;
    std::string query_file;
    std::string gt_file;
    std::string csv_file;
    std::string iters_file;
    std::vector<SweepPoint> sweep;
    int degree = 0;  // 0 until read from the graph headers; -degree must match them
    double cache = 0.0;
    std::string miss;  // -miss: direct or delayed; empty takes direct
    std::string cache_rank;  // -cache-rank: hop-degree-path or in-degree; empty takes hop-degree-path
    bool u8 = false;
    fastgann::DataType dtype = fastgann::DataType::Auto;
    int warmup = 2;   // untimed launches per sweep point
    int repeat = 3;   // timed launches per sweep point; the search time is their median
    bool theta_trace = false;
    bool cache_trace = false;
    LogLevel log = LogLevel::info;
};

/**
 * @brief Whether the argument is a positive decimal integer.
 * @param s argument text
 * @return true for a shard count
 */
static bool is_positive_integer(const char* s) {
    if (s == nullptr || *s == '\0') return false;
    for (const char* p = s; *p != '\0'; ++p) {
        if (!std::isdigit(static_cast<unsigned char>(*p))) return false;
    }
    return atoi(s) > 0;
}

/**
 * @brief Split a comma-separated path list.
 * @param files the list
 * @return the paths in order
 */
static std::vector<std::string> split_file_list(const std::string& files) {
    std::vector<std::string> out;
    size_t begin = 0;
    while (begin <= files.size()) {
        const size_t comma = files.find(',', begin);
        const size_t end = (comma == std::string::npos) ? files.size() : comma;
        if (end == begin) throw std::runtime_error("Empty path in comma-separated file list");
        out.emplace_back(files.substr(begin, end - begin));
        if (comma == std::string::npos) break;
        begin = comma + 1;
    }
    return out;
}

/**
 * @brief Print the command line.
 * @param prog program name
 */
static void print_usage(const char* prog) {
    fprintf(stderr,
            "Usage: %s [shards] <data> <query.fvecs> <gt.ivecs> <graph>\n"
            "         -sweep K:b1,b2,... [options]\n"
            "  With shards > 1, data, graph, -node-codebook and -cache-preload take one\n"
            "  comma-separated item per shard.\n"
            "\n"
            "Required:\n"
            "  -sweep K:b1,b2,...      top-k and its beam sizes; repeatable\n"
            "\n"
            "Codebook:\n"
            "  -node-codebook <file>   saved codebook; sets the quantizer, bits, subspaces and metric\n"
            "  -quantizer rbq|tbm|pq|opq  without -node-codebook, the load builds one: RaBitQ (default),\n"
            "                          MSE-only TurboQuant, product quantization, or PQ after a learned\n"
            "                          rotation (OPQ)\n"
            "  -bits <n>|auto          its bits; auto (default) picks from the dimension\n"
            "  -subspaces <n>          its PQ or OPQ subspaces; PQ and OPQ need -bits and -subspaces\n"
            "  -metric l2|ip           its metric (default l2)\n"
            "\n"
            "Search:\n"
            "  -degree <d>             check the graph degree\n"
            "  -u8                     require .bvecs input (default: infer from .fvecs/.hvecs/.bvecs)\n"
            "  -dtype <type>           raw storage: auto (preserve input), fp32, fp16 or uint8\n"
            "\n"
            "Timing:\n"
            "  -warmup <n>             untimed launches per sweep point (default 2)\n"
            "  -repeat <n>             timed launches per sweep point, their median reported (default 3)\n"
            "\n"
            "Cache:\n"
            "  -cache <GiB|max>        GPU budget for cached vectors and lists\n"
            "  -cache-rank <method>    hop-degree-path (default) or in-degree: how the rank orders nodes\n"
            "  -cache-preload <rank>   saved rank of that method that picks the cached nodes; without it the load\n"
            "                          builds it\n"
            "  -miss direct|delayed    read a miss at once (default) or at its expansion\n"
            "\n"
            "Output:\n"
            "  -csv <file>             append one row per sweep point\n"
            "  -iters <prefix>         per-query iterations to <prefix>.k<K>.b<beam>\n"
            "  -v                      also print run inputs, planning and timing\n"
            "  -theta-trace            print the theta planner's choices\n"
            "  -cache-trace            print the cache size and counters\n",
            prog);
}

/**
 * @brief Append the points of one -sweep value, a top-k and its beam list: K:b1,b2,...
 * @param spec the value
 * @param sweep receives one point per beam
 * @return false when the value is not a positive K and positive beams
 */
static bool parse_sweep(const std::string& spec, std::vector<SweepPoint>& sweep) {
    const size_t colon = spec.find(':');
    if (colon == std::string::npos || !is_positive_integer(spec.substr(0, colon).c_str())) return false;
    const int topk = atoi(spec.substr(0, colon).c_str());
    size_t begin = colon + 1;
    while (true) {
        const size_t comma = spec.find(',', begin);
        const std::string beam = spec.substr(begin, comma == std::string::npos ? std::string::npos : comma - begin);
        if (!is_positive_integer(beam.c_str())) return false;
        sweep.push_back({topk, atoi(beam.c_str())});
        if (comma == std::string::npos) return true;
        begin = comma + 1;
    }
}

/**
 * @brief Parse the command line and check that its parts fit together.
 * @param argc argument count
 * @param argv arguments
 * @param cfg receives the options
 * @return false, after printing why, when the arguments do not fit
 */
static bool parse_cli(int argc, char** argv, CliConfig& cfg) {
    // [1] optional shard count, then one comma-separated list per shard file kind
    int arg_idx = 1;
    if (arg_idx < argc && is_positive_integer(argv[arg_idx])) cfg.total_shards = atoi(argv[arg_idx++]);
    if (argc < arg_idx + 4) return false;
    cfg.data_files = split_file_list(argv[arg_idx++]);
    cfg.query_file = argv[arg_idx++];
    cfg.gt_file = argv[arg_idx++];
    cfg.graph_files = split_file_list(argv[arg_idx++]);

    // [2] flags
    for (; arg_idx < argc; ++arg_idx) {
        const std::string arg = argv[arg_idx];
        if (arg == "-u8") {
            cfg.u8 = true;
            continue;
        }
        if (arg == "-theta-trace") {
            cfg.theta_trace = true;
            continue;
        }
        if (arg == "-cache-trace") {
            cfg.cache_trace = true;
            continue;
        }
        if (arg == "-v") {
            cfg.log = LogLevel::debug;
            continue;
        }
        if (arg_idx + 1 >= argc) {
            log_error("Missing value for %s\n", arg.c_str());
            return false;
        }
        const std::string value = argv[++arg_idx];
        if (arg == "-dtype" || arg == "--dtype") {
            if (value == "fp16") cfg.dtype = fastgann::DataType::Float16;
            else if (value == "fp32") cfg.dtype = fastgann::DataType::Float32;
            else if (value == "uint8") cfg.dtype = fastgann::DataType::Uint8;
            else if (value == "auto") cfg.dtype = fastgann::DataType::Auto;
            else {
                log_error("Invalid -dtype: %s (expected auto, fp32, fp16 or uint8)\n", value.c_str());
                return false;
            }
        } else if (arg == "-csv") {
            cfg.csv_file = value;
        } else if (arg == "-iters") {
            cfg.iters_file = value;
        } else if (arg == "-node-codebook") {
            cfg.codebooks = split_file_list(value);
        } else if (arg == "-quantizer") {
            if (value != "rbq" && value != "tbm" && value != "pq" && value != "opq") {
                log_error("Invalid -quantizer: %s (expected rbq, tbm, pq or opq)\n", value.c_str());
                return false;
            }
            cfg.codebook.quantizer = value == "tbm"   ? fastgann::Quantizer::TurboQuant
                                     : value == "pq"  ? fastgann::Quantizer::PQ
                                     : value == "opq" ? fastgann::Quantizer::OPQ
                                                      : fastgann::Quantizer::RaBitQ;
            cfg.codebook_flags = true;
        } else if (arg == "-subspaces") {
            if (!is_positive_integer(value.c_str()) || std::strtol(value.c_str(), nullptr, 10) > INT_MAX) {
                log_error("Invalid -subspaces value: %s\n", value.c_str());
                return false;
            }
            cfg.codebook.subspaces = static_cast<int>(std::strtol(value.c_str(), nullptr, 10));
            cfg.codebook_flags = true;
        } else if (arg == "-bits") {
            if (value != "auto" && !is_positive_integer(value.c_str())) {
                log_error("Invalid -bits value: %s\n", value.c_str());
                return false;
            }
            cfg.codebook.bits = value == "auto" ? 0 : atoi(value.c_str());
            cfg.codebook_flags = true;
        } else if (arg == "-metric") {
            if (value != "l2" && value != "ip") {
                log_error("Invalid -metric: %s (expected l2 or ip)\n", value.c_str());
                return false;
            }
            cfg.codebook.metric = value == "ip" ? fastgann::Metric::InnerProduct : fastgann::Metric::L2;
            cfg.codebook_flags = true;
        } else if (arg == "-cache-preload") {
            cfg.cache_preloads = split_file_list(value);
        } else if (arg == "-degree") {
            if (!is_positive_integer(value.c_str())) {
                log_error("Invalid -degree value: %s\n", value.c_str());
                return false;
            }
            cfg.degree = atoi(value.c_str());
        } else if (arg == "-warmup") {
            if (!is_positive_integer(value.c_str()) && value != "0") {
                log_error("Invalid -warmup value: %s\n", value.c_str());
                return false;
            }
            cfg.warmup = atoi(value.c_str());
        } else if (arg == "-repeat") {
            if (!is_positive_integer(value.c_str())) {
                log_error("Invalid -repeat value: %s\n", value.c_str());
                return false;
            }
            cfg.repeat = atoi(value.c_str());
        } else if (arg == "-sweep") {
            if (!parse_sweep(value, cfg.sweep)) {
                log_error("Invalid -sweep value: %s (expected K:b1,b2,...)\n", value.c_str());
                return false;
            }
        } else if (arg == "-cache") {
            if (value == "max") {
                cfg.cache = -1.0;
            } else {
                char* end = nullptr;
                cfg.cache = std::strtod(value.c_str(), &end);
                if (end == value.c_str() || *end != '\0' || !std::isfinite(cfg.cache) || cfg.cache < 0.0 ||
                    cfg.cache >= 0x1p34) {
                    log_error("Invalid -cache value: %s\n", value.c_str());
                    return false;
                }
            }
        } else if (arg == "-miss") {
            if (value != "direct" && value != "delayed") {
                log_error("Invalid -miss: %s (expected direct or delayed)\n", value.c_str());
                return false;
            }
            cfg.miss = value;
        } else if (arg == "-cache-rank") {
            if (value != "hop-degree-path" && value != "in-degree") {
                log_error("Invalid -cache-rank: %s (expected hop-degree-path or in-degree)\n", value.c_str());
                return false;
            }
            cfg.cache_rank = value;
        } else {
            log_error("Unknown argument: %s\n", arg.c_str());
            return false;
        }
    }

    // [3] required flags, and one item per shard in every list
    if (cfg.sweep.empty()) {
        log_error("Missing -sweep K:b1,b2,...\n");
        return false;
    }
    if (!cfg.codebooks.empty() && cfg.codebook_flags) {
        log_error("-quantizer, -bits, -subspaces and -metric build a codebook at load; a saved -node-codebook sets its own\n");
        return false;
    }
    const size_t shards = static_cast<size_t>(cfg.total_shards);
    const auto fits = [shards](size_t n, bool optional) { return n == shards || (optional && n == 0); };
    if (!fits(cfg.data_files.size(), false) || !fits(cfg.graph_files.size(), false) ||
        !fits(cfg.codebooks.size(), true) || !fits(cfg.cache_preloads.size(), true)) {
        log_error("The data, graph, codebook and -cache-preload lists need one item per shard (%zu)\n", shards);
        return false;
    }
    if (cfg.cache == 0.0 && !cfg.cache_preloads.empty()) {
        log_error("-cache-preload needs -cache\n");
        return false;
    }
    if (!cfg.miss.empty() && cfg.cache == 0.0) {
        log_error("-miss needs -cache\n");
        return false;
    }
    if (!cfg.cache_rank.empty() && cfg.cache == 0.0) {
        log_error("-cache-rank needs -cache\n");
        return false;
    }
    if (cfg.cache_trace && cfg.cache == 0.0) {
        log_error("-cache-trace needs -cache\n");
        return false;
    }

    // [4] keep -u8 as an explicit check for old command lines
    for (const std::string& file : cfg.data_files) {
        if (cfg.u8 && !file.ends_with(".bvecs")) {
            log_error("%s: -u8 takes .bvecs data files\n", file.c_str());
            return false;
        }
    }
    return true;
}

int main(int argc, char** argv) {
    CliConfig cfg;
    try {
        if (!parse_cli(argc, argv, cfg)) {
            print_usage(argv[0]);
            return 1;
        }
    } catch (const std::exception& e) {
        log_error("Error: %s\n", e.what());
        print_usage(argv[0]);
        return 1;
    }
    fastgann::set_log_level(cfg.log);
    // the run's inputs, one per line, then a rule before the loading lines
    log_debug("Run: %d shard(s), %zu sweep points\n", cfg.total_shards, cfg.sweep.size());
    log_debug("  queries:           %s\n", cfg.query_file.c_str());
    log_debug("  ground truth:      %s\n", cfg.gt_file.c_str());
    if (!cfg.csv_file.empty()) log_debug("  csv:               %s\n", cfg.csv_file.c_str());
    for (int shard = 0; shard < cfg.total_shards; ++shard) {
        log_debug("  shard %d data:      %s\n", shard, cfg.data_files[shard].c_str());
        log_debug("  shard %d graph:     %s\n", shard, cfg.graph_files[shard].c_str());
        log_debug("  shard %d codebook:  %s\n", shard,
                  cfg.codebooks.empty() ? "built at load" : cfg.codebooks[shard].c_str());
    }
    log_debug("%s\n", LOG_RULE);

    const LoadedVectors<float> query_vectors = load_fvecs<float>(cfg.query_file, "queries");
    const LoadedVectors<int> groundtruth_vectors = load_ivecs(cfg.gt_file, "ground truth");
    const size_t nq = query_vectors.count;
    const int gt_k = groundtruth_vectors.dim;
    if (groundtruth_vectors.count != nq) {
        log_error("Ground-truth query count %zu does not match query count %zu\n", groundtruth_vectors.count, nq);
        return 1;
    }

    try {
        // [1] one Shard per comma-separated item; -cache asks for an out-of-core index
        std::vector<fastgann::Shard> shards;
        for (int shard = 0; shard < cfg.total_shards; ++shard) {
            fastgann::Shard item;
            item.vectors.path = cfg.data_files[shard];
            item.graph = cfg.graph_files[shard];
            if (!cfg.codebooks.empty()) item.codebook = cfg.codebooks[shard];
            if (!cfg.cache_preloads.empty()) item.cache_rank = cfg.cache_preloads[shard];
            shards.push_back(std::move(item));
        }
        fastgann::GpuLoadParams params;
        params.codebook = cfg.codebook;
        params.dtype = cfg.dtype;
        params.placement = cfg.cache != 0.0 ? fastgann::Placement::OutOfCore : fastgann::Placement::InMemory;
        params.cache.cache_gib = cfg.cache < 0.0 ? fastgann::MAX_CACHE : cfg.cache;
        params.cache.miss = cfg.miss == "delayed" ? fastgann::CacheMiss::Delayed : fastgann::CacheMiss::Direct;
        params.cache.rank.method = cfg.cache_rank == "in-degree" ? fastgann::CacheRankMethod::InDegree
                                                                 : fastgann::CacheRankMethod::HopDegreePath;
        params.theta_trace = cfg.theta_trace;
        params.cache_trace = cfg.cache_trace;
        fastgann::GpuIndex index = fastgann::GpuIndex::load(shards, params);
        if (cfg.degree != 0 && index.degree() != cfg.degree) {
            log_error("The graphs have degree %d, not %d\n", index.degree(), cfg.degree);
            return 1;
        }
        if (static_cast<size_t>(query_vectors.dim) != index.dim()) {
            log_error("Query dimension %d does not match data dimension %zu\n", query_vectors.dim, index.dim());
            return 1;
        }

        // [2] one search per sweep point, timed over -warmup untimed and -repeat timed launches
        for (size_t point_idx = 0; point_idx < cfg.sweep.size(); ++point_idx) {
            const int topk = cfg.sweep[point_idx].topk;
            const int beam = cfg.sweep[point_idx].beam;
            log_info("%s\n", LOG_RULE);
            log_info("Sweep point %zu/%zu: K=%d, beam=%d\n", point_idx + 1, cfg.sweep.size(), topk, beam);
            std::vector<uint32_t> ids(nq * topk);
            std::vector<float> dists(nq * topk);
            fastgann::SearchStats stats;
            const fastgann::GpuSearchParams params{topk, beam, cfg.warmup, cfg.repeat};
            index.search(query_vectors.values.data(), nq, params, ids.data(), dists.data(), &stats);

            // the search time reported is the slowest shard's; transfers and the merge are listed at debug
            for (int shard = 0; shard < cfg.total_shards; ++shard) {
                const LogPrefix tag(cfg.total_shards > 1 ? "[shard " + std::to_string(shard) + "] " : std::string());
                log_debug("Times: query copy %.6f ms, search %.6f ms, result copy %.6f ms\n",
                         stats.query_copy[shard] * 1000.0, stats.shard_seconds[shard] * 1000.0,
                         stats.result_copy[shard] * 1000.0);
            }
            if (cfg.total_shards > 1) log_debug("Merge: %.6f ms\n", stats.merge_seconds * 1000.0);
            const double nqd = static_cast<double>(nq);
            RunStats run_stats;
            run_stats.runtime = stats.seconds;
            run_stats.latency = nq > 0 ? stats.seconds * 1000.0 / nqd : 0.0;
            run_stats.throughput = stats.seconds > 0.0 ? nqd / stats.seconds : 0.0;
            run_stats.recall = compute_recall_dedup(ids.data(), groundtruth_vectors.values.data(), nq, topk, gt_k) * 100.0f;
            print_result(run_stats);

            if (!cfg.csv_file.empty()) {
                append_run_stats_to_csv(cfg.csv_file, topk, beam, run_stats);
                log_debug("Saved CSV row to %s\n", cfg.csv_file.c_str());
            }
            if (!cfg.iters_file.empty()) {
                const std::string iters_path = cfg.iters_file + ".k" + std::to_string(topk) + ".b" + std::to_string(beam);
                FILE* fout = fopen(iters_path.c_str(), "w");
                if (fout == nullptr) {
                    log_error("Cannot open iteration output: %s\n", iters_path.c_str());
                    return 1;
                }
                for (uint32_t count : stats.iters) fprintf(fout, "%u\n", count);
                fclose(fout);
                log_debug("Saved per-query iterations to %s\n", iters_path.c_str());
            }
        }
    } catch (const std::exception& e) {
        log_error("Error: %s\n", e.what());
        return 1;
    }
    return 0;
}
