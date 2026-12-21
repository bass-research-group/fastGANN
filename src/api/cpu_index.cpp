// The C++ API of include/fastgann/fastgann.hpp for a CpuIndex: the three CPU indexes (index/) behind one load and
// search, which runs the CPU beam search (cpu_search/) with the matching scorer. Built without the CPU search, the
// loads throw. Host-only.
#include "fastgann/fastgann.hpp"

#include <omp.h>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef FASTGANN_CPU_SEARCH
#include "common/host_memory.hpp"
#include "cpu_search/scorers/pq_edge.hpp"
#include "cpu_search/scorers/rabitq_edge.hpp"
#include "cpu_search/scorers/rabitq_node.hpp"
#include "index/entry.hpp"
#include "io/graph_file.hpp"
#include "io/vector_file.hpp"
#endif

namespace fastgann {

#ifdef FASTGANN_CPU_SEARCH

/** @brief One of the three indexes, its shape and start node, and the per-query counters of the last search. */
struct CpuIndex::Impl {
    /** @brief Per-node codes with the base vectors and the graph they score. */
    struct Node {
        HugeVector<float> base;           // n x dim
        HugeVector<uint32_t> edges;       // n x degree, no unused slot
        RabitqNodeIndex codes;
    };
    std::unique_ptr<RabitqEdgeIndex> rabitq_edge;
    std::unique_ptr<PQEdgeIndex> pq_edge;
    std::unique_ptr<Node> node;
    size_t n = 0, dim = 0, degree = 0;
    int bits = 0;
    uint32_t entry = 0;
    std::vector<cpu_search::SearchResult> counts;
};

CpuIndex CpuIndex::load_node(const Vectors& vectors, const std::string& graph_path, const std::string& codebook) {
    const BaseRows rows(vectors);
    const GraphFile graph(graph_path);
    auto impl = std::make_unique<Impl>();
    const size_t n = rows.count(), dim = rows.dim(), degree = graph.degree();
    if (graph.nodes() != n) {
        throw std::invalid_argument("Graph " + graph_path + " has " + std::to_string(graph.nodes()) +
                                    " nodes, the base " + std::to_string(n));
    }
    // the search marks expanded nodes with the high id bit
    if (n > (size_t{1} << 31)) throw std::invalid_argument("The CPU search takes at most 2^31 nodes");
    auto node = std::make_unique<Impl::Node>();
    node->base.resize(n * dim);
#pragma omp parallel for schedule(static)
    for (size_t i = 0; i < n; ++i) rows.read(i, node->base.data() + i * dim);
    node->edges.assign(graph.adjacency(), graph.adjacency() + n * degree);
    // a padded slot repeats the row's previous neighbor, or the node itself, which is visited before it is expanded
    bool bad_id = false;
#pragma omp parallel for schedule(static) reduction(|| : bad_id)
    for (size_t u = 0; u < n; ++u) {
        uint32_t* row = node->edges.data() + u * degree;
        uint32_t last = static_cast<uint32_t>(u);
        for (size_t j = 0; j < degree; ++j) {
            if (row[j] == UINT32_MAX) row[j] = last;
            else if (row[j] >= n) bad_id = true;
            else last = row[j];
        }
    }
    if (bad_id) throw std::invalid_argument("Graph " + graph_path + " has a neighbor id beyond the base");
    node->codes.load(codebook.c_str(), n, dim);
    impl->n = n;
    impl->dim = dim;
    impl->degree = degree;
    impl->bits = static_cast<int>(node->codes.bits);
    impl->entry = static_cast<uint32_t>(compute_entry_point(rows));
    impl->node = std::move(node);
    return CpuIndex(std::move(impl));
}

CpuIndex CpuIndex::load_edge(const std::string& path, Quantizer quantizer, size_t dim, int degree) {
    if (degree <= 0 || degree % 32 != 0) {
        throw std::invalid_argument("A per-edge index has a degree that is a multiple of 32");
    }
    auto impl = std::make_unique<Impl>();
    impl->dim = dim;
    impl->degree = static_cast<size_t>(degree);
    if (quantizer == Quantizer::RaBitQ) {
        impl->rabitq_edge = std::make_unique<RabitqEdgeIndex>(dim, degree, path);
        impl->n = impl->rabitq_edge->get_num_nodes();
        impl->entry = impl->rabitq_edge->get_entry_point();
        impl->bits = 1;
    } else if (quantizer == Quantizer::PQ) {
        impl->pq_edge = std::make_unique<PQEdgeIndex>(path, dim, static_cast<size_t>(degree));
        impl->n = impl->pq_edge->n;
        impl->entry = impl->pq_edge->entry;
        impl->bits = 4;
    } else {
        throw std::invalid_argument("A per-edge index has RaBitQ or PQ codes");
    }
    if (impl->n > (size_t{1} << 31)) throw std::invalid_argument("The CPU search takes at most 2^31 nodes");
    return CpuIndex(std::move(impl));
}

void CpuIndex::search(const float* queries, size_t nq, const CpuSearchParams& params, uint32_t* ids, float* dists,
                      SearchStats* stats) {
    Impl& x = *impl_;
    if (params.k < 1 || params.beam < params.k) throw std::invalid_argument("Search needs 1 <= k <= beam");
    if (static_cast<size_t>(params.k) > x.n) throw std::invalid_argument("Search needs k at most the number of nodes");
    if (nq >= (size_t{1} << 31)) throw std::invalid_argument("Too many queries for one search");
    if (params.threads < 0 || params.warmup < 0 || params.repeat < 1) {
        throw std::invalid_argument("Search needs threads >= 0, warmup >= 0 and repeat >= 1");
    }
    if (params.pruning == Pruning::Tail && !(params.threshold > 0)) {
        throw std::invalid_argument("Tail pruning needs a threshold above 0");
    }
    if (params.pruning == Pruning::Ratio && !(params.threshold >= 0 && params.threshold < 1)) {
        throw std::invalid_argument("Ratio pruning needs a threshold of 0 to below 1");
    }

    cpu_search::SearchInput in{nullptr, x.n, x.dim, nullptr, x.degree, queries, nq, x.entry,
                               static_cast<size_t>(params.k), static_cast<size_t>(params.beam)};
    if (x.rabitq_edge) {
        in.base = x.rabitq_edge->get_row(0);
        in.edges = x.rabitq_edge->get_neighbors(0);
        in.base_stride = in.edge_stride = x.rabitq_edge->get_stride();
    } else if (x.pq_edge) {
        in.base = x.pq_edge->get_row(0);
        in.edges = x.pq_edge->get_neighbors(0);
        in.base_stride = in.edge_stride = x.pq_edge->stride;
    } else {
        in.base = x.node->base.data();
        in.edges = x.node->edges.data();
    }
    in.pruning = static_cast<cpu_search::Pruning>(params.pruning);
    in.threshold = params.threshold;

    // every search but per-node Estimate writes a counter row for every query
    x.counts.resize(nq);
    const auto run = [&] {
        if (x.rabitq_edge) cpu_search::search_rabitq_edge(*x.rabitq_edge, in, ids, dists, x.counts.data());
        else if (x.pq_edge) cpu_search::search_pq_edge(*x.pq_edge, in, ids, dists, x.counts.data());
        else cpu_search::search_rabitq_node(x.node->codes, in, ids, dists, x.counts.data());
    };
    const int saved_threads = omp_get_max_threads();
    if (params.threads > 0) omp_set_num_threads(params.threads);
    std::vector<double> times;
    try {
        for (int i = 0; i < params.warmup; ++i) run();
        for (int i = 0; i < params.repeat; ++i) {
            const auto start = std::chrono::steady_clock::now();
            run();
            times.push_back(std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
        }
    } catch (...) {
        omp_set_num_threads(saved_threads);
        throw;
    }
    omp_set_num_threads(saved_threads);
    if (stats == nullptr) return;

    *stats = SearchStats{};
    std::sort(times.begin(), times.end());
    stats->seconds = (times[(times.size() - 1) / 2] + times[times.size() / 2]) / 2;
    if (x.node && params.pruning == Pruning::Estimate) return;
    stats->iters.resize(nq);
    stats->exact.resize(nq);
    stats->exact_fill.resize(nq);
    stats->estimates.resize(nq);
    for (size_t q = 0; q < nq; ++q) {
        stats->iters[q] = static_cast<uint32_t>(x.counts[q].iters);
        stats->exact[q] = static_cast<uint32_t>(x.counts[q].dist_cmps);
        stats->exact_fill[q] = static_cast<uint32_t>(x.counts[q].extra_dist_cmps);
        stats->estimates[q] = static_cast<uint32_t>(x.counts[q].dist_est);
    }
}

size_t CpuIndex::size() const { return impl_->n; }
size_t CpuIndex::dim() const { return impl_->dim; }
int CpuIndex::degree() const { return static_cast<int>(impl_->degree); }
int CpuIndex::bits() const { return impl_->bits; }
uint32_t CpuIndex::entry() const { return impl_->entry; }
void CpuIndex::set_entry(uint32_t node) {
    if (node >= impl_->n) throw std::out_of_range("Entry node " + std::to_string(node) + " is past the last node");
    impl_->entry = node;
}

#else  // built without the CPU search

struct CpuIndex::Impl {};

namespace {
[[noreturn]] void no_cpu_search() {
    throw std::runtime_error("fastGANN was built without the CPU search, which needs a CPU with AVX-512 and VNNI");
}
}  // namespace

CpuIndex CpuIndex::load_node(const Vectors&, const std::string&, const std::string&) { no_cpu_search(); }
CpuIndex CpuIndex::load_edge(const std::string&, Quantizer, size_t, int) { no_cpu_search(); }
void CpuIndex::search(const float*, size_t, const CpuSearchParams&, uint32_t*, float*, SearchStats*) {
    no_cpu_search();
}
size_t CpuIndex::size() const { return 0; }
size_t CpuIndex::dim() const { return 0; }
int CpuIndex::degree() const { return 0; }
int CpuIndex::bits() const { return 0; }
uint32_t CpuIndex::entry() const { return 0; }
void CpuIndex::set_entry(uint32_t) { no_cpu_search(); }

#endif

CpuIndex::CpuIndex(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
CpuIndex::CpuIndex(CpuIndex&&) noexcept = default;
CpuIndex& CpuIndex::operator=(CpuIndex&&) noexcept = default;
CpuIndex::~CpuIndex() = default;

}  // namespace fastgann
