// Benchmark driver of the CPU search. All reported times exclude loading and result handling.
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

#include "cpu_search/scorers/pq_edge.hpp"
#include "cpu_search/scorers/rabitq_edge.hpp"
#include "cpu_search/scorers/rabitq_node.hpp"
#include "fastgann/fastgann.hpp"
#include "index/entry.hpp"
#include "io/data_io.hpp"
#include "io/graph_file.hpp"
#include "io/results.hpp"
#include "io/vector_file.hpp"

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
    if (o.mode == "rabitq_edge" || o.mode == "pq_edge") {
        if (o.index.empty() || o.degree % 32 != 0)
            throw invalid_argument("Per-edge codes require -qg and a degree divisible by 32");
        if (!o.base.empty() || !o.graph.empty() || !o.codebook.empty())
            throw invalid_argument("Use -base, -graph and -codebook only with -codes rabitq_node");
    } else if (o.mode == "rabitq_node") {
        if (o.base.empty() || o.graph.empty() || o.codebook.empty())
            throw invalid_argument("Per-node codes require -base, -graph and -codebook");
        if (!o.index.empty() || degree_set) throw invalid_argument("Use -qg and -degree only with -codes rabitq_edge or pq_edge");
    } else throw invalid_argument("Specify -codes rabitq_edge, pq_edge or rabitq_node");
    if (o.query.empty() || o.gt.empty()) throw invalid_argument("Missing -query or -gt");
    if (*min_element(o.beams.begin(), o.beams.end()) < o.k) throw invalid_argument("Every beam must be at least k");
    if (o.pruning == Pruning::ratio && (!o.threshold_set || o.threshold < 0 || o.threshold >= 1))
        throw invalid_argument("Ratio pruning needs -threshold in [0,1)");
    if (o.pruning == Pruning::tail && o.threshold <= 0) throw invalid_argument("Beam-tail multiplier must be positive");
    if (o.threshold_set && o.pruning != Pruning::tail && o.pruning != Pruning::ratio)
        throw invalid_argument("-threshold requires -pruning tail or ratio");
    return o;
}

// The CSV row of one beam: gpu_fastgann's columns, then the work counters and the code settings.
struct BeamStats : RunStats {
    double qps_lo = 0, qps_hi = 0;
    int64_t total_dc = 0, total_ds = 0, total_extra_dc = 0, total_full_dc = 0, total_iter = 0;
};

void write_ids(const string& prefix, int beam, const vector<vidType>& ids, const vector<float>& distances) {
    ofstream out(prefix + "-" + to_string(beam) + ".ids", ios::binary);
    out.write(reinterpret_cast<const char*>(ids.data()), ids.size() * sizeof(vidType));
    out.write(reinterpret_cast<const char*>(distances.data()), distances.size() * sizeof(float));
    out.close();
    if (!out) throw runtime_error("Cannot write result IDs");
}

ofstream open_csv(const string& path) {
    const string header = "TopK,Beam_size,Runtime,Latency,Throughput,Recall,Total_dist_comp,Total_dist_est,"
                          "Total_extra_dist_comp,Total_full_dist_comp,Total_iter,qps_lo,qps_hi,codes,bits,threads,entry,"
                          "pruning,threshold";
    string first;
    ifstream existing(path);
    if (getline(existing, first) && first != header) throw runtime_error("Incompatible CSV header in " + path);
    ofstream out(path, ios::app);
    if (!out) throw runtime_error("Cannot open CSV " + path);
    if (first.empty()) out << header << '\n';
    out << setprecision(12);
    return out;
}

// threshold is left empty for the policies that take none
void append_stats_to_csv(ofstream& out, size_t k, int beam, const BeamStats& stats, const Options& o,
                         unsigned bits, int threads, vidType entry_point) {
    static constexpr const char* policies[] = {"estimate", "tail", "ratio", "exact"};
    const bool thresholded = o.pruning == Pruning::tail || o.pruning == Pruning::ratio;
    out << k << ',' << beam << ',' << stats.runtime << ',' << stats.latency << ','
        << stats.throughput << ',' << stats.recall << ',' << stats.total_dc << ',' << stats.total_ds << ','
        << stats.total_extra_dc << ',' << stats.total_full_dc << ',' << stats.total_iter << ','
        << stats.qps_lo << ',' << stats.qps_hi << ',' << o.mode << ',' << bits << ',' << threads << ','
        << entry_point << ',' << policies[int(o.pruning)] << ',';
    if (thresholded) out << setprecision(6) << o.threshold << setprecision(12);  // as typed, not the float's digits
    out << endl;
    if (!out) throw runtime_error("Cannot write CSV");
}

// Run every beam: an untimed warm-up for recall, IDs and work counters, then timed passes of
// at least one second each. Output storage is reused across beams and passes.
template <typename Index, typename Search>
void run_ann_experiment(const Options& o, SearchInput in, const Index& index, Search search, unsigned bits,
                        const int* groundtruth, int dim_gt) {
    using Clock = chrono::steady_clock;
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
    const bool track = o.mode != "rabitq_node" || in.pruning != Pruning::estimate;
    vector<vidType> all_results(in.n_query * in.K);
    vector<float> distances(all_results.size());
    vector<SearchResult> counts(track ? in.n_query : 0);
    ofstream csv;
    if (!o.csv.empty()) csv = open_csv(o.csv);

    for (int beam : o.beams) {
        in.beam_size = beam;
        const auto run = [&] { search(index, in, all_results.data(), distances.data(), counts.data()); };
        BeamStats stats;
        run();
        stats.recall = compute_recall_dedup(all_results.data(), groundtruth, in.n_query, int(in.K), dim_gt) * 100.0;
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
        cout << "beam: " << beam << ", median throughput: " << stats.throughput << " queries/sec, qps_lo: "
             << stats.qps_lo << ", qps_hi: " << stats.qps_hi << ", recall@" << in.K << ": " << stats.recall << endl;
        if (csv.is_open()) append_stats_to_csv(csv, in.K, beam, stats, o, bits, actual_threads, in.entry_point);
    }
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2 || string(argv[1]) == "--help") {
        cout << "Usage: " << argv[0] << " -codes rabitq_edge -qg <SymphonyQG index> [-degree 32]\n"
             << "   or: " << argv[0] << " -codes pq_edge -qg <EGPQ index> [-degree 32]\n"
             << "   or: " << argv[0] << " -codes rabitq_node -base <fvecs> -graph <bin> -codebook <FGNODE01>\n"
             << "All require -query <fvecs> -gt <ivecs> and accept [-entry <id>] [-k 100] [-beam 128,...]\n"
             << "  [-pruning estimate|tail|ratio|exact] [-threshold <tail multiplier or prune fraction>]\n"
             << "  [-threads <n>] [-trials 5] [-csv <path>] [-ids <prefix>]\n";
        return argc < 2;
    }
    try {
        const Options o = parse(argc, argv);
        const LoadedVectors<float> queries = load_fvecs<float>(o.query, "queries");
        const LoadedVectors<int> groundtruth = load_ivecs(o.gt, "ground truth");
        const size_t n_query = queries.count, dim_query = size_t(queries.dim);
        const float* query_vectors = queries.values.data();
        const int* gt = groundtruth.values.data();
        const int dim_gt = groundtruth.dim;
        if (n_query == 0 || n_query != groundtruth.count || dim_gt < o.k)
            throw runtime_error("Queries, ground truth or k do not match");

        if (o.mode == "rabitq_edge") {
            const RabitqEdgeIndex graph(dim_query, o.degree, o.index);
            const size_t stride = graph.get_stride();
            const SearchInput in{graph.get_row(0), graph.get_num_nodes(), dim_query, graph.get_neighbors(0), size_t(o.degree),
                                 query_vectors, n_query, o.entry.value_or(graph.get_entry_point()), size_t(o.k), 0, stride, stride};
            run_ann_experiment(o, in, graph, search_rabitq_edge, 1, gt, dim_gt);
        } else if (o.mode == "pq_edge") {
            const PQEdgeIndex graph(o.index, dim_query, o.degree);
            const SearchInput in{graph.get_row(0), graph.n, dim_query, graph.get_neighbors(0), graph.degree, query_vectors, n_query,
                                 o.entry.value_or(graph.entry), size_t(o.k), 0, graph.stride, graph.stride};
            run_ann_experiment(o, in, graph, search_pq_edge, 4, gt, dim_gt);
        } else {
            fastgann::Vectors vectors;
            vectors.path = o.base;
            const BaseRows rows(vectors);
            const size_t n = rows.count();
            const GraphFile graph(o.graph);
            if (n != graph.nodes() || dim_query != rows.dim()) throw runtime_error("Base, graph and query dimensions do not match");
            HugeVector<float> base(n * dim_query);
#pragma omp parallel for schedule(static)
            for (size_t i = 0; i < n; ++i) rows.read(i, base.data() + i * dim_query);
            const size_t degree = graph.degree();
            HugeVector<vidType> edges(graph.adjacency(), graph.adjacency() + n * degree);
            // A padded slot (0xFFFFFFFF) repeats the row's previous neighbor, or the node itself, already visited
            bool bad_id = false;
#pragma omp parallel for schedule(static) reduction(|| : bad_id)
            for (size_t u = 0; u < n; ++u) {
                vidType* row = edges.data() + u * degree;
                vidType last = vidType(u);
                for (size_t j = 0; j < degree; ++j) {
                    if (row[j] == UINT32_MAX) row[j] = last;
                    else if (row[j] >= n) bad_id = true;
                    else last = row[j];
                }
            }
            if (bad_id) throw runtime_error("Invalid neighbor ID in graph");
            RabitqNodeIndex codes;
            codes.load(o.codebook.c_str(), n, dim_query);
            const vidType entry_point = o.entry ? *o.entry : compute_entry_point(rows);
            const SearchInput in{base.data(), n, dim_query, edges.data(), degree, query_vectors, n_query, entry_point, size_t(o.k), 0};
            run_ann_experiment(o, in, codes, search_rabitq_node, codes.bits, gt, dim_gt);
        }
    } catch (const exception& e) {
        cerr << "Error: " << e.what() << '\n';
        return 1;
    }
    return 0;
}
