// One shard's GPU search on its device (QuantizationGraph::gpu_search), with the entry point and the cache
// rank it builds at load. The search kernels are compiled in search/select_resident.cu, select_direct.cu and
// select_delayed.cu, one file per fetch mode.

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <string>

#include <cuda_runtime.h>

#include "common/cuda_check.hpp"
#include "common/log.hpp"
#include "common/timing.hpp"
#include "common/types.hpp"
#include "index/entry.hpp"
#include "index/qg.hpp"
#include "io/rank_file.hpp"
#include "out_of_core/cache.hpp"
#include "planner/theta.cuh"
#include "preprocessing/cache_rank/build_rank.hpp"
#include "quant/layout.hpp"
#include "quant/rotate_query.cuh"
#include "search/kernel_selection.cuh"

INDEX_T QuantizationGraph::compute_entry() {
    if (entry_point_ == UINT32_MAX) {
        const size_t stride = get_row_offset() * sizeof(float);
        entry_point_ = is_byte() ? compute_entry_point<uint8_t>(get_data_ptr(), num_nodes_, dim_, stride)
                                 : compute_entry_point<float>(get_data_ptr(), num_nodes_, dim_, stride);
    }
    return entry_point_;
}

void QuantizationGraph::build_cache_order() {
    const auto start = std::chrono::steady_clock::now();
    const uint32_t degree = static_cast<uint32_t>(degree_);
    cache_rule = cache_rank::resolve(cache_rule, degree);
    const INDEX_T entry = compute_entry();
    const float* rows = get_data_ptr();
    const size_t stride = get_row_offset(), offset = get_neighbor_offset();
    cache_order = cache_rank::build(cache_rule, num_nodes_, degree, entry, num_nodes_, [&](size_t u) {
        return reinterpret_cast<const uint32_t*>(rows + u * stride + offset);
    });
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    if (cache_rule.method == cache_rank::Kind::INDEGREE) {
        log_info("Cache rank: built in %.2f s (in-degree)\n", seconds);
    } else {
        const cache_rank::HopDegreePathRule& rule = cache_rule.path;
        log_info("Cache rank: built in %.2f s (hop-degree-path: entry %u, hops %d, in-degree %u, path steps %d over "
                 "%u edges)\n",
                 seconds, entry, rule.hops, rule.in_degree, rule.steps, cache_rank::path_neighbors(degree));
    }
}

/**
 * @brief Run one shard's search on the current device (see index/qg.hpp). Uploads the index and builds the cache at
 * the first call. Throws on an unsupported quantizer / bit width / storage combination, on delayed-fetch limits, and
 * when the buffers or the cache do not fit in the free GPU memory.
 */
void QuantizationGraph::gpu_search(
    int nq, const float *queries, int K, INDEX_T *result_idx, float *result_dist, uint32_t *iters,
    int beam_sz, double *elapsed) {
    // [1] fetch path: the whole index on the GPU without a cache budget, else the static cache
    const bool cached = cache_budget > 0;
    const bool delayed = cached && cache_fetch == FETCH_DELAYED;
    const Fetch fetch = !cached ? FETCH_RESIDENT : delayed ? FETCH_DELAYED : FETCH_DIRECT;
    const char* mode = cached ? "cached" : "adaptive";
    if (cached && !cachepool_ && cache_preload.empty() && cache_order.entries.empty()) {
        throw std::invalid_argument("Cached search needs a cache rank: build_cache_order or a saved rank file");
    }
    if (cached && (dim_ & 3) != 0) throw std::runtime_error("The raw-vector cache needs dim % 4 == 0");
    const int padded_beam_size = static_cast<int>(effective_sort_beam_size(static_cast<uint32_t>(beam_sz)));
    log_debug("GPU %s search: nq=%d, padded beam=%d\n", mode, nq, padded_beam_size);
    const float phase2_rho = compute_max_rho_bound(static_cast<uint32_t>(degree_));
    int dev;
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDevice(&dev));
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    log_debug("Device: %s, SMs: %d\n", prop.name, prop.multiProcessorCount);

    // [2] kernel; the upload picks the code layout, so it comes first. The index stays on the device from the first
    // search on (a cached index keeps its rows on the host)
    gpu_upload();
    const bool byte_rows = is_byte();
    const size_t row_bytes = dim_ * (byte_rows ? sizeof(uint8_t) : sizeof(float));
    KernelKey key{};
    key.quant = get_quant();
    key.qbits = get_bits();
    key.code_dims = get_quant() == QUANT_RBQ && !byte_rows ? node_paddim(static_cast<int>(dim_), get_bits()) : 0;
    key.degree = degree_;
    key.uint8_rows = byte_rows;
    if (delayed) {
        // the exact top K lives in shared memory, and node ids leave the provisional bit free
        if (K < 1 || K > DELAYED_MAX_K || num_nodes_ > DELAYED_PROVISIONAL) {
            throw std::runtime_error("Delayed fetch needs K <= " + std::to_string(DELAYED_MAX_K) +
                                     " and at most 2^30 nodes");
        }
    }
    const SearchKernel kernel = fetch == FETCH_RESIDENT ? select_kernel_resident(key)
                              : fetch == FETCH_DIRECT   ? select_kernel_direct(key)
                                                        : select_kernel_delayed(key);
    if (kernel == nullptr) {
        log_error("No %s kernel for quant=%s qbits=%d code_dims=%d degree=%d uint8_rows=%d\n", mode,
                quant_name(key.quant), key.qbits, key.code_dims, key.degree, key.uint8_rows);
        throw std::runtime_error("Unsupported quantizer, bit width and vector storage combination");
    }
    const char* fetchname = fetch == FETCH_RESIDENT ? "" : delayed ? " (delayed fetch)" : " (direct fetch)";
    log_debug("Kernel: %s%s, quant=%s bits=%d code_dims=%d degree=%d rows=%s %s\n", mode, fetchname,
             quant_name(key.quant), key.qbits, key.code_dims, key.degree, byte_rows ? "uint8" : "fp32",
             packed_ ? "packed" : "split");
    const INDEX_T entry_point = compute_entry();
    log_debug("Entry point: %u\n", entry_point);

    // [3] per-call buffers; query rows are padded to a multiple of 4 floats, read as float4 in place
    const size_t query_row = pad4(static_cast<int>(dim_));
    const size_t query_bytes = static_cast<size_t>(nq) * query_row * sizeof(float);
    const float* rotation = get_opq_rotation(d_signs_);  // OPQ: the queries are rotated into a second buffer
    const size_t opq_bytes = rotation != nullptr ? query_bytes : 0;
    const size_t results_bytes = static_cast<size_t>(nq) * K * sizeof(INDEX_T);
    const size_t result_dists_bytes = static_cast<size_t>(nq) * K * sizeof(float);
    const size_t iters_bytes = static_cast<size_t>(nq) * sizeof(uint32_t);
    size_t free_bytes = 0, total_bytes = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
    if (!cached) {
        const size_t required_bytes = query_bytes + opq_bytes + results_bytes + result_dists_bytes + iters_bytes;
        log_debug("GPU memory: free=%.2f GiB, total=%.2f GiB, required=%.2f GiB (queries and results; the index is resident)\n",
               free_bytes / 1073741824.0, total_bytes / 1073741824.0, required_bytes / 1073741824.0);
        if (required_bytes > free_bytes) throw std::runtime_error("Search buffers exceed currently available GPU memory");
    } else if (!cachepool_) {
        // [4] preload the cache once per uploaded index
        const size_t degree = static_cast<size_t>(degree_);
        const uint64_t slot_bytes = row_bytes + degree * sizeof(INDEX_T);
        const uint64_t metadata_bytes = cache_map_bytes(num_nodes_) + row_bytes;
        const uint64_t call_bytes = query_bytes + iters_bytes + static_cast<uint64_t>(nq) *
            (static_cast<uint64_t>(K) * (sizeof(INDEX_T) + sizeof(float)) + sizeof(CacheCounters));
        const bool fill_device = cache_budget == UINT64_MAX;
        const uint64_t reserved = metadata_bytes + call_bytes + (fill_device ? CACHE_SPARE : 0);
        if (free_bytes <= reserved) throw std::runtime_error("No GPU memory left for paired cache slots");
        // a budget larger than the free memory is clamped to it
        const uint64_t room = free_bytes - reserved;
        uint64_t want = fill_device ? room : cache_budget;
        if (want > room) {
            log_warn("Cache: %.3f GiB requested, %.3f GiB free; caching %.3f GiB\n", want / 1073741824.0,
                     room / 1073741824.0, room / 1073741824.0);
            want = room;
        }
        const size_t slots = std::min<uint64_t>(num_nodes_, want / slot_bytes);
        if (slots == 0) throw std::runtime_error("Cache budget holds no paired slots");
        // the rank built at load, else the saved file; either must follow this graph, method, entry and rule
        cache_rank::Rank saved;
        if (cache_order.entries.empty()) saved = cache_rank::read(cache_preload, slots);
        const cache_rank::Rank& placement = cache_order.entries.empty() ? saved : cache_order;
        const uint64_t graph_bytes = 8 + static_cast<uint64_t>(num_nodes_) * degree * sizeof(INDEX_T);
        cache_rule = cache_rank::resolve(cache_rule, static_cast<uint32_t>(degree));
        if (placement.kind != cache_rule.method) {
            throw std::runtime_error(std::string("Cache rank was built by the ") +
                                     cache_rank::method_name(placement.kind) + " method, the load asks for " +
                                     cache_rank::method_name(cache_rule.method));
        }
        const std::string rule = cache_rank::trailer(cache_rule, entry_point, static_cast<uint32_t>(degree));
        if (placement.nodes != num_nodes_ || placement.degree != degree || placement.source_bytes != graph_bytes ||
            placement.trailer != rule) {
            throw std::runtime_error("Cache rank does not match the graph, entry or rule");
        }
        if (placement.entries.size() < slots) throw std::runtime_error("Cache rank has fewer entries than cache slots");
        if (cache_trace) {
            log_trace("Cache trace: %zu slots (%.2f%% of nodes), vectors+lists %.3f GiB, metadata %.3f GiB, "
                     "free %.3f GiB\n",
                     slots, 100.0 * slots / num_nodes_, slots * slot_bytes / 1073741824.0,
                     metadata_bytes / 1073741824.0, free_bytes / 1073741824.0);
        }
        auto pool = std::make_shared<CacheHost>(get_data_ptr(), get_row_offset(), num_nodes_, row_bytes,
                                               static_cast<uint32_t>(degree), get_neighbor_offset());
        pool->preload(entry_point, slots, placement);
        cachepool_ = std::move(pool);
        cache_order = cache_rank::Rank{};
    }
    CacheHost* const pool = cached ? cachepool_.get() : nullptr;
    if (pool) {
        // a later call's buffers come from what the cache left free: CACHE_SPARE with a cache filling the device
        const size_t call_bytes = query_bytes + opq_bytes + results_bytes + result_dists_bytes + iters_bytes +
                                  static_cast<size_t>(nq) * sizeof(CacheCounters);
        CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
        if (call_bytes > free_bytes) {
            char message[256];
            std::snprintf(message, sizeof(message),
                          "This search needs %.3f GiB of GPU buffers, %.3f GiB is free next to the cache; search fewer "
                          "queries per call or give a smaller cache size", call_bytes / 1073741824.0,
                          free_bytes / 1073741824.0);
            throw std::runtime_error(message);
        }
        pool->prepare_counters(nq);
    }
    // this call's buffers, freed on return or a throw
    const DeviceArray<float> d_queries = device_array<float>(query_bytes, "cudaMalloc queries");
    CUDA_CHECK(cudaDeviceSynchronize());
    const auto query_load_start = std::chrono::high_resolution_clock::now();
    CUDA_CHECK(cudaMemset(d_queries.get(), 0, query_bytes));
    CUDA_CHECK(cudaMemcpy2D(d_queries.get(), query_row * sizeof(float), queries, dim_ * sizeof(float),
                            dim_ * sizeof(float), nq, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaDeviceSynchronize());
    elapsed[TIMER_QUERY_TRANSFER] =
        std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - query_load_start).count();
    const DeviceArray<INDEX_T> d_results = device_array<INDEX_T>(results_bytes, "cudaMalloc result ids");
    const DeviceArray<float> d_result_dists = device_array<float>(result_dists_bytes, "cudaMalloc result distances");
    const DeviceArray<uint32_t> d_iters = device_array<uint32_t>(iters_bytes, "cudaMalloc iterations");
    const DeviceArray<float> d_opq_queries = device_array<float>(opq_bytes, "cudaMalloc rotated queries");
    if (opq_bytes > 0) CUDA_CHECK(cudaMemset(d_opq_queries.get(), 0, opq_bytes));
    CUDA_CHECK(cudaDeviceSynchronize());

    // [5] plan theta, block width and the visited hash
    const void* kfunc = reinterpret_cast<const void*>(kernel);
    ThetaSearch search{};
    search.kernel = kfunc;
    search.raw_dim = static_cast<int>(dim_);
    search.code_dim = static_cast<int>(padded_dim_);
    search.query_dim = key.quant == QUANT_RBQ ? node_paddim(static_cast<int>(dim_), get_bits()) : 0;
    search.row_bytes = static_cast<double>(row_bytes);
    search.beam_size = beam_sz;
    search.degree = degree_;
    search.long_lists = cached && degree_ > SHORT_DEGREE_MAX;
    search.code_bits = get_bits();
    search.family = get_quant();
    search.num_queries = nq;
    search.trace = theta_trace;
    const ThetaPlan plan = plan_launch(search, dev, prop);
    const int phase2_theta = plan.theta;
    const int width = plan.width;
    const int bitlen = plan.bit_len;
    const uint32_t shm_size = plan.bytes;
    const uint32_t buffer = round_up_power2_u32(candidate_buffer_capacity(degree_, phase2_theta));
    int blocks_per_sm = 0;
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks_per_sm, kfunc, width, shm_size));
    if (blocks_per_sm != plan.ctas_per_sm) throw std::runtime_error("Search plan occupancy changed before launch");
    log_debug("Hash table: bitlen=%u, size=%u\n", static_cast<unsigned>(bitlen), hashtable_get_size(bitlen));
    log_debug("Runtime allocation: theta=%d width=%d blocks/SM=%d shared=%u candidate_buffer=%u\n", phase2_theta, width,
            blocks_per_sm, shm_size, buffer);
    const ThetaData layout = theta_data(beam_sz, degree_, bitlen, phase2_theta, search.long_lists);
    // one list buffer per resident block; the delayed fetch reads a missed list with its vector on expansion instead
    const size_t list_buffers = static_cast<size_t>(prop.multiProcessorCount) * plan.ctas_per_sm;
    const uint32_t list_slots = cache_list_slots(static_cast<uint32_t>(beam_sz), layout.cand);
    const uint64_t list_bytes = pool && !delayed ? pool->prepare_lists(list_buffers, list_slots) : 0;

    // [6] search, timed over warmups and repeats
    const CacheView cache = pool ? pool->view() : CacheView{};
    SearchArgs args{};
    args.queries = d_queries.get();
    args.opq_queries = d_opq_queries.get();
    args.ids = d_results.get();
    args.dists = d_result_dists.get();
    args.iters = d_iters.get();
    args.K = K;
    args.nq = nq;
    args.dim = static_cast<int>(dim_);
    args.beam = beam_sz;
    args.bitlen = bitlen;
    args.max_iter = std::min((beam_sz * GPU_SEARCH_ITER_CAP + 9) / 10, MAX_ITERATIONS);
    args.theta = phase2_theta;
    args.phase2_rho = phase2_rho;
    args.use_ip = get_metric() == METRIC_IP;
    args.layout = layout;
    GraphView graph{};
    graph.rows = cached ? nullptr : d_data_;
    graph.row_offset = cached ? 0 : get_row_offset();
    graph.neighbor_offset = cached ? 0 : get_neighbor_offset();
    graph.num_points = num_nodes_;
    graph.degree = degree_;
    graph.entry = entry_point;
    CodeView code{};
    code.codes = d_codes_;
    code.facts = packed_ ? reinterpret_cast<const float*>(d_codes_ + bitcode_words_ * 4) : d_facts_;
    code.stride = codestride_;
    code.fact_stride = factstride_;
    code.signs = d_signs_;
    code.levels = d_level_;
    code.center = d_center_;
    code.subspaces = static_cast<int>(padded_dim_);
    // OPQ's batched query rotation runs in the timed launch, before the search on the same stream
    const auto launch = [&]() {
        if (rotation != nullptr) {
            prepare_query_opq<<<prepare_query_opq_grid(nq, args.dim), prepare_query_opq_block()>>>(
                d_queries.get(), rotation, d_opq_queries.get(), nq, args.dim, static_cast<int>(query_row));
        }
        kernel<<<nq, width, shm_size>>>(args, graph, code, cache);
    };
    elapsed[TIMER_SEARCH] = timed_search(launch, warmup, repeat);
    if (pool) {
        cache_stats = pool->stats(nq);
        if (cache_trace) {
            char list_buffer[96] = "off";
            if (pool->view().list_slots != 0) {
                std::snprintf(list_buffer, sizeof(list_buffer), "%zux%u slots %.3f GiB, hits=%llu", list_buffers,
                              list_slots, list_bytes / 1073741824.0,
                              static_cast<unsigned long long>(pool->list_hits(nq)));
            }
            log_trace("Cache trace: lookups=%llu miss_rate=%.4f mapped_reads=%llu host_list_reads=%llu "
                     "list_buffer=%s\n",
                     static_cast<unsigned long long>(cache_stats[0]),
                     cache_stats[0] ? static_cast<double>(cache_stats[1]) / cache_stats[0] : 0.0,
                     static_cast<unsigned long long>(cache_stats[1]), static_cast<unsigned long long>(cache_stats[2]),
                     list_buffer);
        }
    }

    // [7] results to the caller's buffers, host or (for the GPU merge) device
    const auto result_copy_start = std::chrono::high_resolution_clock::now();
    CUDA_CHECK(cudaMemcpy(result_idx, d_results.get(), results_bytes, cudaMemcpyDefault));
    CUDA_CHECK(cudaMemcpy(result_dist, d_result_dists.get(), result_dists_bytes, cudaMemcpyDefault));
    CUDA_CHECK(cudaMemcpy(iters, d_iters.get(), iters_bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaDeviceSynchronize());
    elapsed[TIMER_RESULT_COPY] =
        std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - result_copy_start).count();
}
