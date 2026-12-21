#include <cstdint>
#include <cstring>
#include <exception>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "fastgann/fastgann.hpp"

namespace py = pybind11;
namespace fg = fastgann;

namespace {

fg::GraphBuilder graph_builder(const std::string& name) {
    if (name == "symphonyqg") return fg::GraphBuilder::SymphonyQG;
    if (name == "diskann") return fg::GraphBuilder::DiskANN;
    if (name == "cagra") return fg::GraphBuilder::CAGRA;
    throw std::invalid_argument("Graph builder must be 'symphonyqg', 'diskann' or 'cagra', not '" + name + "'");
}

fg::GraphFormat graph_format(const std::string& name) {
    if (name == "diskann") return fg::GraphFormat::DiskANN;
    if (name == "cagra") return fg::GraphFormat::CAGRA;
    throw std::invalid_argument("Graph format must be 'diskann' or 'cagra', not '" + name + "'");
}

py::array matrix(py::handle input, const std::string& name) {
    if (!py::isinstance<py::array>(input)) {
        throw std::invalid_argument(name + " must be a NumPy array");
    }
    auto array = py::reinterpret_borrow<py::array>(input);
    if (array.ndim() != 2 || !(array.flags() & py::array::c_style)) {
        throw std::invalid_argument(name + " must be a C-contiguous 2-D array");
    }
    return array;
}

template <typename T>
py::array matrix(py::handle input, const std::string& name, const char* dtype) {
    auto array = matrix(input, name);
    if (!array.dtype().equal(py::dtype::of<T>())) {
        throw std::invalid_argument(name + " must have dtype " + dtype);
    }
    return array;
}

struct PythonVectors {
    fg::Vectors value;
    py::object data = py::none();

    PythonVectors(std::string path, fg::DataType type) : value{.path = std::move(path), .type = type} {
        if (value.path.empty()) throw std::invalid_argument("Vectors path must not be empty");
        if (type == fg::DataType::Auto) value.type = fg::vector_file_type(value.path);
    }

    explicit PythonVectors(py::handle input) {
        auto array = matrix(input, "Vectors data");
        if (array.dtype().equal(py::dtype::of<float>())) {
            value.type = fg::DataType::Float32;
        } else if (array.dtype().equal(py::dtype("float16"))) {
            value.type = fg::DataType::Float16;
        } else if (array.dtype().equal(py::dtype::of<uint8_t>())) {
            value.type = fg::DataType::Uint8;
        } else {
            throw std::invalid_argument("Vectors data must have dtype float32, float16 or uint8");
        }
        value.data = array.data();
        value.n = static_cast<size_t>(array.shape(0));
        value.dim = static_cast<size_t>(array.shape(1));
        data = std::move(array);
    }
};

struct PythonShard {
    PythonVectors vectors;
    std::string graph;
    std::string codebook;
    std::string cache_rank;
};

struct PythonGpuIndex {
    explicit PythonGpuIndex(fg::GpuIndex index) : value(std::move(index)) {}

    fg::GpuIndex value;
    std::mutex search_mutex;
};

struct PythonCpuIndex {
    explicit PythonCpuIndex(fg::CpuIndex index) : value(std::move(index)) {}

    fg::CpuIndex value;
    std::mutex search_mutex;
};

/** @brief Run one search of a GpuIndex or a CpuIndex on a NumPy query matrix; returns (ids, dists, stats). */
template <typename Index, typename Params>
py::tuple search_rows(Index& index, py::handle input, const Params& params) {
    const auto queries = matrix<float>(input, "queries", "float32");
    if (static_cast<size_t>(queries.shape(1)) != index.value.dim()) {
        throw std::invalid_argument("queries must have " + std::to_string(index.value.dim()) + " columns");
    }
    const auto nq = queries.shape(0);
    if (nq > std::numeric_limits<int32_t>::max()) {
        throw std::invalid_argument("Too many queries for one search");
    }
    if (params.k < 1 || params.beam < params.k) {
        throw std::invalid_argument("Search needs 1 <= k <= beam");
    }
    const auto k = static_cast<py::ssize_t>(params.k);
    py::array_t<uint32_t> ids({nq, k});
    py::array_t<float> dists({nq, k});
    const auto* query_data = static_cast<const float*>(queries.data());
    auto* id_data = ids.mutable_data();
    auto* dist_data = dists.mutable_data();
    fg::SearchStats stats;
    {
        py::gil_scoped_release release;
        std::lock_guard lock(index.search_mutex);
        index.value.search(query_data, static_cast<size_t>(nq), params, id_data, dist_data, &stats);
    }
    return py::make_tuple(std::move(ids), std::move(dists), std::move(stats));
}

template <typename T>
py::array_t<T> rows_array(fg::Rows<T> rows) {
    auto storage = std::make_unique<fg::Rows<T>>(std::move(rows));
    const auto n = static_cast<py::ssize_t>(storage->n);
    const auto dim = static_cast<py::ssize_t>(storage->dim);
    const T* buffer = storage->data.data();
    py::capsule owner(storage.get(), [](void* ptr) { delete static_cast<fg::Rows<T>*>(ptr); });
    storage.release();
    return py::array_t<T>({n, dim}, buffer, owner);
}

}  // namespace

PYBIND11_MODULE(_fastgann, m) {
    py::register_local_exception_translator([](std::exception_ptr error) {
        if (!error) return;
        try {
            std::rethrow_exception(error);
        } catch (const std::invalid_argument& e) {
            PyErr_SetString(PyExc_ValueError, e.what());
        } catch (const py::error_already_set&) {
            throw;
        } catch (const py::builtin_exception&) {
            throw;
        } catch (const std::exception& e) {
            PyErr_SetString(PyExc_RuntimeError, e.what());
        }
    });

    py::enum_<fg::DataType>(m, "DataType")
        .value("Auto", fg::DataType::Auto)
        .value("Float16", fg::DataType::Float16)
        .value("Float32", fg::DataType::Float32)
        .value("Uint8", fg::DataType::Uint8);
    py::enum_<fg::Quantizer>(m, "Quantizer")
        .value("RaBitQ", fg::Quantizer::RaBitQ)
        .value("TurboQuant", fg::Quantizer::TurboQuant)
        .value("PQ", fg::Quantizer::PQ)
        .value("OPQ", fg::Quantizer::OPQ);
    py::enum_<fg::Metric>(m, "Metric")
        .value("L2", fg::Metric::L2)
        .value("InnerProduct", fg::Metric::InnerProduct);
    py::enum_<fg::Placement>(m, "Placement")
        .value("InMemory", fg::Placement::InMemory)
        .value("OutOfCore", fg::Placement::OutOfCore);
    py::enum_<fg::CacheMiss>(m, "CacheMiss")
        .value("Direct", fg::CacheMiss::Direct)
        .value("Delayed", fg::CacheMiss::Delayed);
    py::enum_<fg::CacheRankMethod>(m, "CacheRankMethod")
        .value("HopDegreePath", fg::CacheRankMethod::HopDegreePath)
        .value("InDegree", fg::CacheRankMethod::InDegree);
    py::enum_<fg::Pruning>(m, "Pruning")
        .value("Estimate", fg::Pruning::Estimate)
        .value("Tail", fg::Pruning::Tail)
        .value("Ratio", fg::Pruning::Ratio)
        .value("Exact", fg::Pruning::Exact);
    py::enum_<fg::LogLevel>(m, "LogLevel")
        .value("error", fg::LogLevel::error)
        .value("warn", fg::LogLevel::warn)
        .value("info", fg::LogLevel::info)
        .value("debug", fg::LogLevel::debug);
    m.attr("MAX_CACHE") = fg::MAX_CACHE;

    const fg::GraphParams graph_defaults;
    py::class_<fg::GraphParams>(m, "GraphParams")
        .def(py::init([](int degree, int ef, int iterations, int threads, float alpha, int intermediate_degree) {
            return fg::GraphParams{degree, ef, iterations, threads, alpha, intermediate_degree};
        }), py::arg("degree") = graph_defaults.degree, py::arg("ef") = graph_defaults.ef,
            py::arg("iterations") = graph_defaults.iterations, py::arg("threads") = graph_defaults.threads,
            py::arg("alpha") = graph_defaults.alpha, py::arg("intermediate_degree") = graph_defaults.intermediate_degree)
        .def("__repr__", [](const fg::GraphParams& params) {
            return py::str("GraphParams(degree={}, ef={}, iterations={}, threads={}, alpha={:.6g}, "
                           "intermediate_degree={})")
                .format(params.degree, params.ef, params.iterations, params.threads, params.alpha,
                        params.intermediate_degree);
        })
        .def_readwrite("degree", &fg::GraphParams::degree)
        .def_readwrite("ef", &fg::GraphParams::ef)
        .def_readwrite("iterations", &fg::GraphParams::iterations)
        .def_readwrite("threads", &fg::GraphParams::threads)
        .def_readwrite("alpha", &fg::GraphParams::alpha)
        .def_readwrite("intermediate_degree", &fg::GraphParams::intermediate_degree);

    const fg::CodebookParams codebook_defaults;
    py::class_<fg::CodebookParams>(m, "CodebookParams")
        .def(py::init([](fg::Quantizer quantizer, int bits, fg::Metric metric, int subspaces) {
            return fg::CodebookParams{quantizer, bits, metric, subspaces};
        }), py::arg("quantizer") = codebook_defaults.quantizer, py::arg("bits") = codebook_defaults.bits,
            py::arg("metric") = codebook_defaults.metric, py::arg("subspaces") = codebook_defaults.subspaces)
        .def("__repr__", [](const fg::CodebookParams& params) {
            return py::str("CodebookParams(quantizer={}, bits={}, metric={}, subspaces={})")
                .format(params.quantizer, params.bits, params.metric, params.subspaces);
        })
        .def_readwrite("quantizer", &fg::CodebookParams::quantizer)
        .def_readwrite("bits", &fg::CodebookParams::bits)
        .def_readwrite("metric", &fg::CodebookParams::metric)
        .def_readwrite("subspaces", &fg::CodebookParams::subspaces);

    const fg::CacheRankParams rank_defaults;
    py::class_<fg::CacheRankParams>(m, "CacheRankParams")
        .def(py::init([](fg::CacheRankMethod method, int hops, int in_degree, int path_steps) {
            return fg::CacheRankParams{method, hops, in_degree, path_steps};
        }), py::arg("method") = rank_defaults.method, py::arg("hops") = rank_defaults.hops,
            py::arg("in_degree") = rank_defaults.in_degree, py::arg("path_steps") = rank_defaults.path_steps)
        .def("__repr__", [](const fg::CacheRankParams& params) {
            return py::str("CacheRankParams(method={}, hops={}, in_degree={}, path_steps={})")
                .format(params.method, params.hops, params.in_degree, params.path_steps);
        })
        .def_readwrite("method", &fg::CacheRankParams::method)
        .def_readwrite("hops", &fg::CacheRankParams::hops)
        .def_readwrite("in_degree", &fg::CacheRankParams::in_degree)
        .def_readwrite("path_steps", &fg::CacheRankParams::path_steps);

    const fg::EdgeIndexParams edge_defaults;
    py::class_<fg::EdgeIndexParams>(m, "EdgeIndexParams")
        .def(py::init([](fg::Quantizer quantizer, int threads) { return fg::EdgeIndexParams{quantizer, threads}; }),
             py::arg("quantizer") = edge_defaults.quantizer, py::arg("threads") = edge_defaults.threads)
        .def("__repr__", [](const fg::EdgeIndexParams& params) {
            return py::str("EdgeIndexParams(quantizer={}, threads={})").format(params.quantizer, params.threads);
        })
        .def_readwrite("quantizer", &fg::EdgeIndexParams::quantizer)
        .def_readwrite("threads", &fg::EdgeIndexParams::threads);

    const fg::CacheConfig cache_defaults;
    py::class_<fg::CacheConfig>(m, "CacheConfig")
        .def(py::init([](double cache_gib, fg::CacheMiss miss, const fg::CacheRankParams& rank) {
            return fg::CacheConfig{cache_gib, miss, rank};
        }), py::arg("cache_gib") = cache_defaults.cache_gib, py::arg("miss") = cache_defaults.miss,
            py::arg("rank") = cache_defaults.rank)
        .def("__repr__", [](const fg::CacheConfig& params) {
            return py::str("CacheConfig(cache_gib={}, miss={}, rank={!r})")
                .format(params.cache_gib, params.miss, params.rank);
        })
        .def_readwrite("cache_gib", &fg::CacheConfig::cache_gib)
        .def_readwrite("miss", &fg::CacheConfig::miss)
        .def_readwrite("rank", &fg::CacheConfig::rank);

    const fg::GpuLoadParams load_defaults;
    py::class_<fg::GpuLoadParams>(m, "GpuLoadParams")
        .def(py::init([](std::vector<int> devices, const fg::CodebookParams& codebook, fg::Placement placement,
                         const fg::CacheConfig& cache, bool theta_trace, bool cache_trace, fg::DataType dtype) {
            return fg::GpuLoadParams{std::move(devices), codebook, placement, cache, theta_trace, cache_trace, dtype};
        }), py::arg("devices") = load_defaults.devices, py::arg("codebook") = load_defaults.codebook,
            py::arg("placement") = load_defaults.placement, py::arg("cache") = load_defaults.cache,
            py::arg("theta_trace") = load_defaults.theta_trace, py::arg("cache_trace") = load_defaults.cache_trace,
            py::arg("dtype") = load_defaults.dtype)
        .def("__repr__", [](const fg::GpuLoadParams& params) {
            return py::str("GpuLoadParams(devices={}, codebook={!r}, placement={}, cache={!r}, theta_trace={}, "
                           "cache_trace={}, dtype={})")
                .format(params.devices, params.codebook, params.placement, params.cache, params.theta_trace,
                        params.cache_trace, params.dtype);
        })
        .def_readwrite("devices", &fg::GpuLoadParams::devices)
        .def_readwrite("codebook", &fg::GpuLoadParams::codebook)
        .def_readwrite("placement", &fg::GpuLoadParams::placement)
        .def_readwrite("cache", &fg::GpuLoadParams::cache)
        .def_readwrite("theta_trace", &fg::GpuLoadParams::theta_trace)
        .def_readwrite("cache_trace", &fg::GpuLoadParams::cache_trace)
        .def_readwrite("dtype", &fg::GpuLoadParams::dtype);

    const fg::GpuSearchParams search_defaults;
    py::class_<fg::GpuSearchParams>(m, "GpuSearchParams")
        .def(py::init([](int k, int beam, int warmup, int repeat) {
            return fg::GpuSearchParams{k, beam, warmup, repeat};
        }), py::arg("k") = search_defaults.k, py::arg("beam") = search_defaults.beam,
            py::arg("warmup") = search_defaults.warmup, py::arg("repeat") = search_defaults.repeat)
        .def("__repr__", [](const fg::GpuSearchParams& params) {
            return py::str("GpuSearchParams(k={}, beam={}, warmup={}, repeat={})")
                .format(params.k, params.beam, params.warmup, params.repeat);
        })
        .def_readwrite("k", &fg::GpuSearchParams::k)
        .def_readwrite("beam", &fg::GpuSearchParams::beam)
        .def_readwrite("warmup", &fg::GpuSearchParams::warmup)
        .def_readwrite("repeat", &fg::GpuSearchParams::repeat);

    const fg::CpuSearchParams cpu_search_defaults;
    py::class_<fg::CpuSearchParams>(m, "CpuSearchParams")
        .def(py::init([](int k, int beam, fg::Pruning pruning, float threshold, int threads, int warmup, int repeat) {
            return fg::CpuSearchParams{k, beam, pruning, threshold, threads, warmup, repeat};
        }), py::arg("k") = cpu_search_defaults.k, py::arg("beam") = cpu_search_defaults.beam,
            py::arg("pruning") = cpu_search_defaults.pruning, py::arg("threshold") = cpu_search_defaults.threshold,
            py::arg("threads") = cpu_search_defaults.threads, py::arg("warmup") = cpu_search_defaults.warmup,
            py::arg("repeat") = cpu_search_defaults.repeat)
        .def("__repr__", [](const fg::CpuSearchParams& params) {
            return py::str("CpuSearchParams(k={}, beam={}, pruning={}, threshold={}, threads={}, warmup={}, repeat={})")
                .format(params.k, params.beam, params.pruning, params.threshold, params.threads, params.warmup,
                        params.repeat);
        })
        .def_readwrite("k", &fg::CpuSearchParams::k)
        .def_readwrite("beam", &fg::CpuSearchParams::beam)
        .def_readwrite("pruning", &fg::CpuSearchParams::pruning)
        .def_readwrite("threshold", &fg::CpuSearchParams::threshold)
        .def_readwrite("threads", &fg::CpuSearchParams::threads)
        .def_readwrite("warmup", &fg::CpuSearchParams::warmup)
        .def_readwrite("repeat", &fg::CpuSearchParams::repeat);

    py::class_<fg::SearchStats>(m, "SearchStats")
        .def_readonly("seconds", &fg::SearchStats::seconds)
        .def_readonly("merge_seconds", &fg::SearchStats::merge_seconds)
        .def_readonly("query_copy", &fg::SearchStats::query_copy)
        .def_readonly("shard_seconds", &fg::SearchStats::shard_seconds)
        .def_readonly("result_copy", &fg::SearchStats::result_copy)
        .def_readonly("iters", &fg::SearchStats::iters)
        .def_readonly("exact", &fg::SearchStats::exact)
        .def_readonly("exact_fill", &fg::SearchStats::exact_fill)
        .def_readonly("estimates", &fg::SearchStats::estimates);

    py::class_<PythonVectors>(m, "Vectors")
        .def(py::init<std::string, fg::DataType>(), py::arg("path"), py::arg("type") = fg::DataType::Auto)
        .def(py::init<py::handle>(), py::arg("data"))
        .def_property_readonly("path", [](const PythonVectors& vectors) { return vectors.value.path; })
        .def_readonly("data", &PythonVectors::data)
        .def_property_readonly("n", [](const PythonVectors& vectors) { return vectors.value.n; })
        .def_property_readonly("dim", [](const PythonVectors& vectors) { return vectors.value.dim; })
        .def_property_readonly("type", [](const PythonVectors& vectors) { return vectors.value.type; });

    py::class_<PythonShard>(m, "Shard")
        .def(py::init([](PythonVectors vectors, std::string graph, std::string codebook, std::string cache_rank) {
            return PythonShard{std::move(vectors), std::move(graph), std::move(codebook), std::move(cache_rank)};
        }), py::arg("vectors"), py::arg("graph"), py::arg("codebook"), py::arg("cache_rank") = "")
        .def_readwrite("vectors", &PythonShard::vectors)
        .def_readwrite("graph", &PythonShard::graph)
        .def_readwrite("codebook", &PythonShard::codebook)
        .def_readwrite("cache_rank", &PythonShard::cache_rank);

    m.def("build_graph",
          [](const PythonVectors vectors, const std::string& path, const std::string& builder, fg::GraphParams params) {
        const fg::GraphBuilder native = graph_builder(builder);
        py::gil_scoped_release release;
        fg::build_graph(vectors.value, path, native, params);
    }, py::arg("vectors"), py::arg("path"), py::arg("builder"), py::arg("params") = fg::GraphParams{});
    m.def("build_graph", [](const PythonVectors vectors, const std::string& path, fg::GraphParams params) {
        py::gil_scoped_release release;
        fg::build_graph(vectors.value, path, params);
    }, py::arg("vectors"), py::arg("path"), py::arg("params") = fg::GraphParams{});
    m.def("convert_graph", [](const std::string& input, const std::string& path, const std::string& format, int degree) {
        const fg::GraphFormat native = graph_format(format);
        py::gil_scoped_release release;
        fg::convert_graph(input, path, native, degree);
    }, py::arg("input"), py::arg("path"), py::arg("format"), py::arg("degree") = 0);
    m.def("build_codebook", [](const PythonVectors vectors, const std::string& path, fg::CodebookParams params) {
        py::gil_scoped_release release;
        fg::build_codebook(vectors.value, path, params);
    }, py::arg("vectors"), py::arg("path"), py::arg("params") = fg::CodebookParams{});
    m.def("build_cache_rank",
          [](const PythonVectors vectors, const std::string& graph, const std::string& path, fg::CacheRankParams params) {
        py::gil_scoped_release release;
        fg::build_cache_rank(vectors.value, graph, path, params);
    }, py::arg("vectors"), py::arg("graph"), py::arg("path"), py::arg("params") = fg::CacheRankParams{});
    m.def("build_edge_index",
          [](const PythonVectors vectors, const std::string& graph, const std::string& path, fg::EdgeIndexParams params) {
        py::gil_scoped_release release;
        fg::build_edge_index(vectors.value, graph, path, params);
    }, py::arg("vectors"), py::arg("graph"), py::arg("path"), py::arg("params") = fg::EdgeIndexParams{});

    py::class_<PythonGpuIndex>(m, "GpuIndex")
        .def_static("load", [](const std::vector<PythonShard>& shards, fg::GpuLoadParams params) {
            std::vector<fg::Shard> native;
            native.reserve(shards.size());
            for (const auto& shard : shards) {
                native.push_back({shard.vectors.value, shard.graph, shard.codebook, shard.cache_rank});
            }
            // The converted shards own any NumPy inputs until the native copies finish.
            py::gil_scoped_release release;
            return std::make_unique<PythonGpuIndex>(fg::GpuIndex::load(native, params));
        }, py::arg("shards"), py::arg("params") = fg::GpuLoadParams{})
        .def_static("load", [](const PythonVectors vectors, const std::string& graph, const std::string& codebook,
                               fg::GpuLoadParams params) {
            py::gil_scoped_release release;
            return std::make_unique<PythonGpuIndex>(fg::GpuIndex::load(vectors.value, graph, codebook, params));
        }, py::arg("vectors"), py::arg("graph"), py::arg("codebook"), py::arg("params") = fg::GpuLoadParams{})
        .def("search", [](PythonGpuIndex& index, py::handle input, fg::GpuSearchParams params) {
            return search_rows(index, input, params);
        }, py::arg("queries"), py::arg("params"))
        .def_property_readonly("size", [](const PythonGpuIndex& index) { return index.value.size(); })
        .def_property_readonly("dim", [](const PythonGpuIndex& index) { return index.value.dim(); })
        .def_property_readonly("degree", [](const PythonGpuIndex& index) { return index.value.degree(); })
        .def_property_readonly("inner_product", [](const PythonGpuIndex& index) { return index.value.inner_product(); })
        .def_property_readonly("shards", [](const PythonGpuIndex& index) { return index.value.shards(); })
        .def("placement", [](const PythonGpuIndex& index, size_t shard) { return index.value.placement(shard); },
             py::arg("shard") = 0);

    py::class_<PythonCpuIndex>(m, "CpuIndex")
        .def_static("load_node",
                    [](const PythonVectors vectors, const std::string& graph, const std::string& codebook) {
            py::gil_scoped_release release;
            return std::make_unique<PythonCpuIndex>(fg::CpuIndex::load_node(vectors.value, graph, codebook));
        }, py::arg("vectors"), py::arg("graph"), py::arg("codebook"))
        .def_static("load_edge", [](const std::string& path, fg::Quantizer quantizer, size_t dim, int degree) {
            py::gil_scoped_release release;
            return std::make_unique<PythonCpuIndex>(fg::CpuIndex::load_edge(path, quantizer, dim, degree));
        }, py::arg("path"), py::arg("quantizer"), py::arg("dim"), py::arg("degree") = 32)
        .def("search", [](PythonCpuIndex& index, py::handle input, fg::CpuSearchParams params) {
            return search_rows(index, input, params);
        }, py::arg("queries"), py::arg("params"))
        .def_property_readonly("size", [](const PythonCpuIndex& index) { return index.value.size(); })
        .def_property_readonly("dim", [](const PythonCpuIndex& index) { return index.value.dim(); })
        .def_property_readonly("degree", [](const PythonCpuIndex& index) { return index.value.degree(); })
        .def_property_readonly("bits", [](const PythonCpuIndex& index) { return index.value.bits(); })
        .def_property("entry", [](const PythonCpuIndex& index) { return index.value.entry(); },
                      [](PythonCpuIndex& index, uint32_t node) { index.value.set_entry(node); });

    m.def("read_vectors", [](const std::string& path) { return rows_array(fg::read_vectors(path)); }, py::arg("path"));
    m.def("read_groundtruth", [](const std::string& path) { return rows_array(fg::read_groundtruth(path)); },
          py::arg("path"));
    m.def("recall", [](py::handle input, py::handle truth) {
        const auto ids = matrix<uint32_t>(input, "ids", "uint32");
        const auto groundtruth = matrix<uint32_t>(truth, "groundtruth", "uint32");
        const auto n = static_cast<size_t>(ids.shape(0));
        if (ids.shape(1) > std::numeric_limits<int>::max()) {
            throw std::invalid_argument("Too many result columns for recall");
        }
        const auto k = static_cast<int>(ids.shape(1));
        fg::Rows<uint32_t> rows;
        rows.n = static_cast<size_t>(groundtruth.shape(0));
        rows.dim = static_cast<size_t>(groundtruth.shape(1));
        rows.data.resize(static_cast<size_t>(groundtruth.size()));
        if (!rows.data.empty()) {
            std::memcpy(rows.data.data(), groundtruth.data(), rows.data.size() * sizeof(uint32_t));
        }
        return fg::recall(static_cast<const uint32_t*>(ids.data()), n, k, rows);
    }, py::arg("ids"), py::arg("groundtruth"));

    m.def("model_bits", &fg::model_bits, py::arg("quantizer"), py::arg("dim"));
    m.def("set_log_level", &fg::set_log_level, py::arg("level"));
}
