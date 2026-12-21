// Shared BSC CPU benchmark driver. All reported times exclude loading and result handling.
#include <omp.h>

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "utils.h"
#include "edge_scorer.hpp"
#include "pq_scorer.hpp"
#include "per_node/search.hpp"
#include "io/graph_file.hpp"
#include "index/entry.hpp"

using namespace std;
using namespace cpu_search;

namespace {

struct Options {
    string mode, index, base, graph, codebook, query, gt, csv, ids;
    optional<vidType> entry;
    int k = 100, degree = 32, trials = 5;
    vector<int> beams{128};
    Pruning pruning = Pruning::estimate;
    float threshold = 1.0f;
    bool threshold_set = false;
};

int number(const string& arg, const string& value) {
    int n = 0;
    const auto end = value.data() + value.size();
    const auto result = from_chars(value.data(), end, n);
    if (result.ec != errc{} || result.ptr != end || n < (arg == "-entry" ? 0 : 1))
        throw invalid_argument("Invalid value for " + arg + " " + value);
    return n;
}

Options parse(int argc, char** argv) {
    Options o;
    bool degree_set = false;
    for (int i = 1; i < argc; ++i) {
        const string arg = argv[i];
        if (++i == argc) throw invalid_argument("Missing value for " + arg);
        const string value = argv[i];
        if (arg == "-codes") o.mode = value;
        else if (arg == "-qg") o.index = value;
        else if (arg == "-base") o.base = value;
        else if (arg == "-graph") o.graph = value;
        else if (arg == "-codebook") o.codebook = value;
        else if (arg == "-query") o.query = value;
        else if (arg == "-gt") o.gt = value;
        else if (arg == "-csv") o.csv = value;
        else if (arg == "-ids") o.ids = value;
        else if (arg == "-entry") o.entry = number(arg, value);
        else if (arg == "-k") o.k = number(arg, value);
        else if (arg == "-trials") o.trials = number(arg, value);
        else if (arg == "-pruning") {
            if (value == "tail") o.pruning = Pruning::tail;
            else if (value == "ratio") o.pruning = Pruning::ratio;
            else if (value == "exact") o.pruning = Pruning::exact;
            else if (value == "estimate") o.pruning = Pruning::estimate;
            else throw invalid_argument("Unknown pruning policy");
        } else if (arg == "-threshold") {
            size_t end = 0;
            o.threshold = stof(value, &end);
            if (end != value.size() || !isfinite(o.threshold)) throw invalid_argument("Invalid threshold");
            o.threshold_set = true;
        }
        else if (arg == "-threads") omp_set_num_threads(number(arg, value));
        else if (arg == "-degree") {
            o.degree = number(arg, value);
            degree_set = true;
        } else if (arg == "-beam") {
            o.beams.clear();
            if (value.empty() || value.back() == ',') throw invalid_argument("Empty beam");
            istringstream items(value);
            for (string item; getline(items, item, ',');) o.beams.push_back(number(arg, item));
        } else throw invalid_argument("Unknown option " + arg);
    }
    if (o.mode == "edge" || o.mode == "pq") {
        if (o.index.empty() || o.degree % 32 != 0)
            throw invalid_argument("Edge and PQ modes require -qg and a degree divisible by 32");
        if (!o.base.empty() || !o.graph.empty() || !o.codebook.empty())
            throw invalid_argument("Use -base, -graph and -codebook only with -codes node");
    } else if (o.mode == "node") {
        if (o.base.empty() || o.graph.empty() || o.codebook.empty())
            throw invalid_argument("Node mode requires -base, -graph and -codebook");
        if (!o.index.empty() || degree_set) throw invalid_argument("Use -qg and -degree only with -codes edge or pq");
    } else throw invalid_argument("Specify -codes edge, node or pq");
    if (o.query.empty() || o.gt.empty()) throw invalid_argument("Missing -query or -gt");
    if (*min_element(o.beams.begin(), o.beams.end()) < o.k) throw invalid_argument("Every beam must be at least k");
    if (o.pruning == Pruning::ratio && (!o.threshold_set || o.threshold < 0 || o.threshold >= 1))
        throw invalid_argument("Ratio pruning needs -threshold in [0,1)");
    if (o.pruning == Pruning::tail && o.threshold <= 0) throw invalid_argument("Beam-tail multiplier must be positive");
    if (o.threshold_set && o.pruning != Pruning::tail && o.pruning != Pruning::ratio)
        throw invalid_argument("-threshold requires -pruning tail or ratio");
    return o;
}

// Keep output storage across beams and timing passes, including the untimed warm-up.
struct SearchOutput {
    vector<vidType> all_results;
    vector<float> distances;
    vector<SearchResult> counts;

    SearchOutput(const SearchInput& in, bool track)
        : all_results(in.n_query * in.K), distances(all_results.size()), counts(track ? in.n_query : 0) {}
};

template <typename Search>
RunStats run_ann_experiment(const Options& o, const SearchInput& in, const vidType* groundtruth,
                            size_t dim_gt, const SearchOutput& output, Search run) {
    using Clock = chrono::steady_clock;
    const size_t beam = in.beam_size;
    const auto& [all_results, distances, counts] = output;
    RunStats stats;
    run();
    stats.recall = compute_avg_recall(all_results.data(), groundtruth, in.n_query, in.K, dim_gt);
    if (!o.ids.empty()) write_ids(o.ids, beam, all_results, distances);
    for (const auto& result : counts) {
        stats.total_dc += result.dist_cmps;
        stats.total_ds += result.dist_est;
        stats.total_extra_dc += result.extra_dist_cmps;
        stats.total_iter += result.iters;
    }
    stats.total_full_dc = stats.total_dc + stats.total_extra_dc;

    vector<double> rates;
    for (int trial = 0; trial < o.trials; ++trial) {
        size_t batches = 0;
        const auto start = Clock::now();
        double elapsed;
        do {
            run();
            ++batches;
            elapsed = chrono::duration<double>(Clock::now() - start).count();
        } while (elapsed < 1.0);
        rates.push_back(double(batches) * in.n_query / elapsed);
        cout << "beam=" << beam << " pass=" << trial + 1 << " batches=" << batches << " seconds="
             << fixed << setprecision(6) << elapsed << " qps=" << rates.back() << '\n';
    }
    sort(rates.begin(), rates.end());
    stats.throughput = (rates[(rates.size() - 1) / 2] + rates[rates.size() / 2]) * 0.5;
    stats.qps_lo = rates.front();
    stats.qps_hi = rates.back();
    stats.runtime = in.n_query / stats.throughput;
    stats.latency = 1000.0 / stats.throughput;
    return stats;
}

template <typename Index, typename Search>
void benchmark(const Options& o, SearchInput in, const vidType* groundtruth, size_t dim_gt,
               unsigned bits, const Index& index, Search search_batch) {
    int actual_threads = 1;
#pragma omp parallel
    {
#pragma omp single
        actual_threads = omp_get_num_threads();
    }
    cout << "codes=" << o.mode << " bits=" << bits << " nodes=" << in.n << " dim=" << in.dim
         << " degree=" << in.degree << " entry_point=" << in.entry_point << " threads=" << actual_threads << '\n';
    in.pruning = o.pruning;
    in.threshold = o.threshold;
    SearchOutput output(in, o.mode != "node" || in.pruning != Pruning::estimate);
    ofstream csv;
    if (!o.csv.empty()) csv = open_csv(o.csv);
    for (int beam : o.beams) {
        in.beam_size = beam;
        auto run = [&] { search_batch(index, in, output.all_results.data(), output.distances.data(), output.counts.data()); };
        const RunStats stats = run_ann_experiment(o, in, groundtruth, dim_gt, output, run);
        cout << "beam: " << beam << ", median throughput: " << stats.throughput << " queries/sec, qps_lo: "
             << stats.qps_lo << ", qps_hi: " << stats.qps_hi << ", recall@" << in.K << ": " << stats.recall << endl;
        if (csv.is_open()) append_stats_to_csv(csv, in.K, beam, stats, o.mode, bits, actual_threads, in.entry_point);
    }
}

void run_search(const Options& o) {
    size_t n_query, dim_query, n_gt, dim_gt;
    const auto query_vectors = read_fvecs(o.query, n_query, dim_query);
    const auto groundtruth = read_ivecs(o.gt, n_gt, dim_gt);
    if (n_query != n_gt || dim_gt < size_t(o.k)) throw runtime_error("Queries, ground truth or k do not match");

    if (o.mode == "edge") {
        const QuantizationGraph graph(dim_query, o.degree, o.index);
        const size_t stride = graph.get_stride();
        const SearchInput in{graph.get_row(0), graph.get_num_nodes(), dim_query, graph.get_neighbors(0), size_t(o.degree),
                             query_vectors.data(), n_query, o.entry.value_or(graph.get_entry_point()), size_t(o.k), 0, stride, stride};
        benchmark(o, in, groundtruth.data(), dim_gt, 1, graph, run_symqg_parallel);
    } else if (o.mode == "pq") {
        const PQGraph graph(o.index, dim_query, o.degree);
        const SearchInput in{graph.get_row(0), graph.n, dim_query, graph.get_neighbors(0), graph.degree, query_vectors.data(), n_query,
                             o.entry.value_or(graph.entry), size_t(o.k), 0, graph.stride, graph.stride};
        benchmark(o, in, groundtruth.data(), dim_gt, 4, graph, run_edge_pq);
    } else {
        size_t n, base_dim;
        const auto base = read_fvecs<HugePageAllocator<float>>(o.base, n, base_dim);
        const GraphFile graph(o.graph);
        if (n != graph.nodes() || dim_query != base_dim) throw runtime_error("Base, graph and query dimensions do not match");
        const size_t degree = graph.degree();
        const HugeVector<vidType> edges(graph.adjacency(), graph.adjacency() + n * degree);
        if (*max_element(edges.begin(), edges.end()) >= n) throw runtime_error("Invalid neighbor ID in graph");
        per_node::NodeCodes codes;
        codes.load(o.codebook.c_str(), n, dim_query);
        const vidType entry_point = o.entry ? *o.entry : compute_entry_point<float>(base.data(), n, dim_query, dim_query * sizeof(float));
        const SearchInput in{base.data(), n, dim_query, edges.data(), degree, query_vectors.data(), n_query, entry_point, size_t(o.k), 0};
        benchmark(o, in, groundtruth.data(), dim_gt, codes.bits, codes, per_node::run_node_rabitq);
    }
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2 || string(argv[1]) == "--help") {
        cout << "Usage: " << argv[0] << " -codes edge -qg <index> [-degree 32]\n"
             << "   or: " << argv[0] << " -codes pq -qg <EGPQ index> [-degree 32]\n"
             << "   or: " << argv[0] << " -codes node -base <fvecs> -graph <bin> -codebook <FGNODE01>\n"
             << "All require -query <fvecs> -gt <ivecs> and accept [-entry <id>] [-k 100] [-beam 128,...]\n"
             << "  [-pruning estimate|tail|ratio|exact] [-threshold <tail multiplier or prune fraction>]\n"
             << "  [-threads <n>] [-trials 5] [-csv <path>] [-ids <prefix>]\n";
        return argc < 2;
    }
    try {
        run_search(parse(argc, argv));
    } catch (const exception& e) {
        cerr << "Error: " << e.what() << '\n';
        return 1;
    }
    return 0;
}
