// Benchmark driver of the CPU search. All reported times exclude loading and result handling.
#include <omp.h>

#include <algorithm>
#include <charconv>
#include <cmath>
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

#include "fastgann/fastgann.hpp"
#include "io/data_io.hpp"
#include "io/results.hpp"

using namespace std;
using fastgann::CpuIndex;
using fastgann::Pruning;

namespace {

struct Options {
    string mode, index, base, graph, codebook, query, gt, csv, ids;
    optional<uint32_t> entry;
    int k = 100, degree = 32, trials = 5;
    vector<int> beams{128};
    Pruning pruning = Pruning::Estimate;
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
            if (value == "tail") o.pruning = Pruning::Tail;
            else if (value == "ratio") o.pruning = Pruning::Ratio;
            else if (value == "exact") o.pruning = Pruning::Exact;
            else if (value == "estimate") o.pruning = Pruning::Estimate;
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
    if (o.pruning == Pruning::Ratio && (!o.threshold_set || o.threshold < 0 || o.threshold >= 1))
        throw invalid_argument("Ratio pruning needs -threshold in [0,1)");
    if (o.pruning == Pruning::Tail && o.threshold <= 0) throw invalid_argument("Beam-tail multiplier must be positive");
    if (o.threshold_set && o.pruning != Pruning::Tail && o.pruning != Pruning::Ratio)
        throw invalid_argument("-threshold requires -pruning tail or ratio");
    return o;
}

// The CSV row of one beam: gpu_fastgann's columns, then the work counters and the code settings.
struct BeamStats : RunStats {
    double qps_lo = 0, qps_hi = 0;
    int64_t total_dc = 0, total_ds = 0, total_extra_dc = 0, total_full_dc = 0, total_iter = 0;
};

void write_ids(const string& prefix, int beam, const vector<uint32_t>& ids, const vector<float>& distances) {
    ofstream out(prefix + "-" + to_string(beam) + ".ids", ios::binary);
    out.write(reinterpret_cast<const char*>(ids.data()), ids.size() * sizeof(uint32_t));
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
                         int bits, int threads, uint32_t entry_point) {
    static constexpr const char* policies[] = {"estimate", "tail", "ratio", "exact"};
    const bool thresholded = o.pruning == Pruning::Tail || o.pruning == Pruning::Ratio;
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
void run_ann_experiment(const Options& o, CpuIndex& index, const float* queries, size_t n_query,
                        const int* groundtruth, int dim_gt) {
    using Clock = chrono::steady_clock;
    int actual_threads = 1;
#pragma omp parallel
    {
#pragma omp single
        actual_threads = omp_get_num_threads();
    }
    cout << "codes=" << o.mode << " bits=" << index.bits() << " nodes=" << index.size() << " dim=" << index.dim()
         << " degree=" << index.degree() << " entry_point=" << index.entry() << " threads=" << actual_threads << '\n';
    fastgann::CpuSearchParams params;
    params.k = o.k;
    params.pruning = o.pruning;
    params.threshold = o.threshold;
    vector<uint32_t> all_results(n_query * size_t(o.k));
    vector<float> distances(all_results.size());
    ofstream csv;
    if (!o.csv.empty()) csv = open_csv(o.csv);

    for (int beam : o.beams) {
        params.beam = beam;
        const auto run = [&] { index.search(queries, n_query, params, all_results.data(), distances.data()); };
        BeamStats stats;
        fastgann::SearchStats counts;
        index.search(queries, n_query, params, all_results.data(), distances.data(), &counts);
        stats.recall = compute_recall_dedup(all_results.data(), groundtruth, n_query, o.k, dim_gt) * 100.0;
        if (!o.ids.empty()) write_ids(o.ids, beam, all_results, distances);
        for (size_t q = 0; q < counts.iters.size(); ++q) {
            stats.total_dc += counts.exact[q];
            stats.total_ds += counts.estimates[q];
            stats.total_extra_dc += counts.exact_fill[q];
            stats.total_iter += counts.iters[q];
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
            rates.push_back(double(batches) * n_query / elapsed);
            cout << "beam=" << beam << " pass=" << trial + 1 << " batches=" << batches << " seconds="
                 << fixed << setprecision(6) << elapsed << " qps=" << rates.back() << '\n';
        }
        sort(rates.begin(), rates.end());
        stats.throughput = (rates[(rates.size() - 1) / 2] + rates[rates.size() / 2]) * 0.5;
        stats.qps_lo = rates.front();
        stats.qps_hi = rates.back();
        stats.runtime = n_query / stats.throughput;
        stats.latency = 1000.0 / stats.throughput;
        cout << "beam: " << beam << ", median throughput: " << stats.throughput << " queries/sec, qps_lo: "
             << stats.qps_lo << ", qps_hi: " << stats.qps_hi << ", recall@" << o.k << ": " << stats.recall << endl;
        if (csv.is_open()) append_stats_to_csv(csv, o.k, beam, stats, o, index.bits(), actual_threads, index.entry());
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

        fastgann::Vectors base{.path = o.base};
        base.type = o.base.ends_with(".bvecs") ? fastgann::DataType::Uint8 : fastgann::DataType::Float32;
        CpuIndex index = o.mode == "rabitq_node"
            ? CpuIndex::load_node(base, o.graph, o.codebook)
            : CpuIndex::load_edge(o.index, o.mode == "pq_edge" ? fastgann::Quantizer::PQ : fastgann::Quantizer::RaBitQ,
                                  dim_query, o.degree);
        if (index.dim() != dim_query) throw runtime_error("Base and query dimensions do not match");
        if (o.entry) index.set_entry(*o.entry);
        run_ann_experiment(o, index, query_vectors, n_query, gt, dim_gt);
    } catch (const exception& e) {
        cerr << "Error: " << e.what() << '\n';
        return 1;
    }
    return 0;
}
