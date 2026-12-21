# CPU graph search

`cpu_search` runs squared-L2 beam search with one of three scorers: SymphonyQG per-edge RaBitQ (`rabitq_edge`), per-edge residual PQ (`pq_edge`) or per-node RaBitQ (`rabitq_node`). OpenMP distributes queries across threads. All three use the same beam, visited set, pruning policies and result handling in `src/cpu_search/search.hpp`. Each scorer keeps its header and source together in `src/cpu_search/scorers/`: `<name>.hpp` and `<name>.cpp`.

The visited set is a per-worker, open-addressed hash table with linear probing. In estimate-based search, per-node search starts with a size hint of beam × degree since it records a visit when scoring each neighbor. The two per-edge scorers start with four slots per beam entry since they mark only expanded nodes. The initial capacity is rounded up to a power of two between 128 and 65,536 slots. A table grows when more than half full and reuses its storage across queries. There is no graph-sized bitmap.

## How this extends ScaleANN beam search

- `tools/cpu_search.cpp` follows the ScaleANN CPU driver. `run_ann_experiment` runs a warm-up and timed passes. `src/cpu_search/utils.h` provides `read_fvecs`, `read_ivecs`, `SearchResult`, `RunStats`, `compute_avg_recall` and `append_stats_to_csv`. The readers use the project’s checked vector files. Each query writes its IDs and distances into flat output rows.
- `src/cpu_search/search.hpp` generalizes ScaleANN’s `beam_cpu_rabitq` and the parallel branch’s `symqg_parallel` into `beam_cpu_search`. OpenMP distributes queries across workers. Each worker reuses a `frontier`, a `result_pool`, a visited filter and scorer buffers.
- `src/cpu_search/pqueue.hpp` and `src/cpu_search/hash_filter.hpp` implement the ScaleANN operations used by the loop. `new_pqueue_t<vidType>` keeps packed entries, SIMD insertion and equal-distance ordering. `hash_filter<vidType>` uses linear probing and supports erasing tied evictions. Its size depends on the search workload.
- The scorers `RabitqEdgeScorer`, `PQEdgeScorer` and `RabitqNodeScorer` supply `query_prepare` and `scan_all_neighbors`. The SymphonyQG path uses `QuantizationGraph::QueryBuffers`, `QueryFactors` and `scan_all_neighbors_32`. Node search keeps its own exact L2 summation order for reproducibility.

## Build

The scorers are part of the fastGANN library and `cpu_search` is one of its tools. Search needs an AVX-512 CPU with VNNI. From a configured build directory:

```bash
cmake --build build --target cpu_search
build/bin/cpu_search --help
```

Build on the target host because the library uses `-march=native`. CMake compiles the FastScan scorers in `src/cpu_search/scorers/rabitq_edge.cpp` and `src/cpu_search/scorers/pq_edge.cpp` with `-Ofast`, and the driver and `src/cpu_search/scorers/rabitq_node.cpp` with `-O3`, to preserve their floating-point behavior.

## Per-edge RaBitQ (`rabitq_edge`)

```bash
build/bin/cpu_search -codes rabitq_edge -qg symqg.index -degree 32 \
    -query query.fvecs -gt groundtruth.ivecs -k 100 -beam 128,256 -threads 16 -csv rabitq_edge.csv
```

Use a SymphonyQG FastScan index with 1-bit codes. `build_edge_rabitq` in `src/preprocessing/codebook/edge_codes.hpp` writes one over any graph file. Supply its degree (default 32, a multiple of 32) and queries matching the base dimension. The index stores the entry point, base vectors, packed codes, factors and neighbors. The engine reads the interleaved rows directly. It computes the parent's exact distance in SymphonyQG order before scoring neighbors. A child can receive different estimates from different parents until it is expanded. Zero-residual edges with NaN factors use the parent's exact distance.

## Per-edge PQ (`pq_edge`)

```bash
build/bin/cpu_search -codes pq_edge -qg graph.pq -degree 32 \
    -query query.fvecs -gt groundtruth.ivecs -k 100 -beam 400,500 -threads 16 -csv pq_edge.csv
```

Supply an EGPQ file from SymphonyQG-experiment's `QGEdgePQ` (patch 0002, commit `78fba17b`). `build_edge_pq` in `src/preprocessing/codebook/edge_codes.hpp` writes one over any graph file with that builder.

The file includes its graph, entry ID, vectors, biases, centroids, packed codes and rotation signs. The degree must be a multiple of 32 and the dimension rounded up to a power of two must be 64 through 1024. Each edge uses a 4-bit centroid ID per four rotated residual dimensions and one float bias. This costs one packed bit per padded dimension. The CSV `bits` column gives the 4-bit centroid width in this mode.

By default, the engine ranks the beam by approximate distances, then records exact squared L2 distances for expanded vertices. Use Q-prune to filter neighbors by estimate before scoring them for the beam.

## Per-node RaBitQ (`rabitq_node`)

```bash
build/bin/cpu_search -codes rabitq_node -base base.fvecs -graph graph.bin -codebook node4.codebook \
    -query query.fvecs -gt groundtruth.ivecs -k 100 -beam 128,256 -threads 16 -csv rabitq_node.csv
```

The base vectors, graph rows, codes and ground truth must use the same zero-based node IDs.

- `-graph` takes the binary format from `src/io/graph_file.hpp`. Two uint32 values give the node count and degree, followed by one full row of uint32 neighbor IDs per node. Every neighbor must be a valid node ID.
- `-codebook` takes an FGNODE01 version 2 L2 RaBitQ codebook from `tools/build_codebook` with FWHT rotation and 1, 2 or 4 bits. The padded dimension must be at most 4096 and the code must fill whole 64-byte lines.
- The default entry point is the base vector nearest the centroid. For same-graph comparisons, use the graph extracted from the SymphonyQG index and pass its printed `entry_point` as `-entry <id>`.

A node has the same estimate from every parent. The engine marks it when scored and computes the parent's exact distance in RaBitQ-Library order after scoring the neighbors.

## Q-prune

Every scorer accepts every policy, including per-node codes of 1, 2 or 4 bits. The default is `-pruning estimate`. The following policies rank admitted neighbors by full float32 squared distance.

- `-pruning tail -threshold 1.05` keeps estimates below the multiplier times the worst distance in a full beam. The default multiplier is 1.00.
- `-pruning ratio -threshold 0.75` keeps up to max(1, floor(degree × 0.25)) candidates per expansion. The argument is the fraction to prune, in [0, 1).
- `-pruning exact` disables the estimate filter.

Keep distinct CSV paths for different policies and cutoffs. The existing ScaleANN CSV schema records the code type and beam.

## Common options and output

All modes require `-query` (float fvecs) and `-gt` (ivecs with at least k IDs per query). Use `-entry` to override the default entry point, including with ID 0. The default k is 100 and the default beam is 128. Each value in the comma-separated `-beam` list must be at least k. `-threads` overrides the OpenMP thread count.

Each beam runs one untimed warm-up for recall and optional result output. Each timed pass repeats the complete query batch until at least one second has elapsed. The driver prints the batch count, elapsed seconds and queries per second for each pass. It reports the median QPS of five passes by default. Set `-trials` to change the pass count. Loading, recall and file output are excluded from timing.

- `-ids <prefix>` writes `<prefix>-<beam>.ids` from the warm-up. Each headerless file contains all query-major uint32 IDs followed by all query-major float32 squared distances, with k entries per query in each array.
- `-csv <file>` appends one row per beam. Start a new file if the header differs. `Recall` is the percentage of ground-truth top-k hits. `Throughput`, `qps_lo` and `qps_hi` are median, minimum and maximum QPS. `Runtime` is seconds per original batch and `Latency` is milliseconds per query at median QPS. The legacy work counters cover both per-edge modes during warm-up and are zero for estimate-based per-node search. The last four columns record the `-codes` value, bit width, thread count and entry ID.
