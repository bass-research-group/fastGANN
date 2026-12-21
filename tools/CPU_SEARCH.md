# Searching on the CPU

fastGANN can also run the graph search on CPU cores instead of the GPU. Search from C++ or Python with `CpuIndex`, or with the `cpu_search` tool, which reads the same base vectors, queries and ground truth as the GPU search and reports recall and queries per second.

It scores neighbors with one of three kinds of codes:

| Code type (`cpu_search -codes`) | Codes | Files it reads |
|---|---|---|
| `rabitq_node` | one RaBitQ code per vector, 1, 2 or 4 bits | base vectors, a `.graph` and a RaBitQ codebook, the same files as the GPU search |
| `rabitq_edge` | one 1-bit RaBitQ code per edge, as in [SymphonyQG](https://github.com/gouyt13/SymphonyQG) | one per-edge index file |
| `pq_edge` | one 4-bit PQ code per edge | one per-edge index file |

A per-node code is the same from every parent, so `rabitq_node` scores each node once. A per-edge code is stored with each edge, so it is more accurate, but the index is larger.

## Setup

The CPU search needs AVX-512 with VNNI: an Intel Xeon from Cascade Lake on, or an AMD CPU from Zen 4 on. When you configure fastGANN on such a CPU, `CpuIndex` and `cpu_search` are built with the rest. On other CPUs, CMake prints that it skips the CPU search, `cpu_search` is not built, and `CpuIndex`'s loads throw an error. Everything else builds.

fastGANN compiles for the CPU it is built on, so build on the machine that runs the search. To build only this tool:

```bash
cmake --build build --target cpu_search
```

## Search with per-node codes

Build a graph and a RaBitQ codebook for L2 distance, as for the GPU search.

C++:

```cpp
#include <fastgann/fastgann.hpp>

fastgann::Vectors base;
base.path = "sift/sift_base.fvecs";
fastgann::build_graph(base, "sift/sift.graph");

fastgann::CodebookParams params;
params.bits = 4;
fastgann::build_codebook(base, "sift/sift.rabitq4.l2.codebook", params);
```

Python:

```python
import fastgann

base = fastgann.Vectors(path="sift/sift_base.fvecs")
fastgann.build_graph(base, "sift/sift.graph")
fastgann.build_codebook(base, "sift/sift.rabitq4.l2.codebook", fastgann.CodebookParams(bits=4))
```

Then search:

```bash
build/bin/cpu_search -codes rabitq_node -base sift/sift_base.fvecs -graph sift/sift.graph \
    -codebook sift/sift.rabitq4.l2.codebook -query sift/sift_query.fvecs -gt sift/sift_groundtruth.ivecs \
    -k 100 -beam 128,256
```

What the files need:

- **The same node order.** Node `i` is row `i` of the base vectors, of the graph and of the codebook.
- **A graph from fastGANN,** built or converted (see the [graph guide](../third_party/GRAPHS.md)). Any degree works. Empty slots (`0xFFFFFFFF`) are skipped.
- **A RaBitQ codebook** with 1, 2 or 4 bits, for L2 distance. Each vector's code must fill whole 64-byte lines: 4 bits need more than 64 dimensions, 2 bits more than 128, and 1 bit more than 256. The default bits (`bits = 0`) always fit above 64 dimensions. The dimension can be at most 4096.

## Search with per-edge codes

A per-edge index holds the base vectors, the graph and the codes of every edge in one file. Build it from the base vectors and a graph with a degree that is a multiple of 32.

C++:

```cpp
fastgann::Vectors base;
base.path = "sift/sift_base.fvecs";
fastgann::build_graph(base, "sift/sift.graph");

fastgann::EdgeIndexParams params;   // RaBitQ codes by default
fastgann::build_edge_index(base, "sift/sift.graph", "sift/sift.rabitq_edge.index", params);

params.quantizer = fastgann::Quantizer::PQ;
fastgann::build_edge_index(base, "sift/sift.graph", "sift/sift.pq_edge.index", params);
```

Python:

```python
base = fastgann.Vectors(path="sift/sift_base.fvecs")
fastgann.build_graph(base, "sift/sift.graph")
fastgann.build_edge_index(base, "sift/sift.graph", "sift/sift.rabitq_edge.index")
fastgann.build_edge_index(base, "sift/sift.graph", "sift/sift.pq_edge.index",
                          fastgann.EdgeIndexParams(quantizer=fastgann.Quantizer.PQ))
```

| `EdgeIndexParams` field | Default | Description |
|---|---|---|
| `quantizer` | `RaBitQ` | `RaBitQ` for `-codes rabitq_edge`, `PQ` for `-codes pq_edge`; no others |
| `threads` | 0 | CPU threads, 0 for all |

Each build draws a new random rotation, so two builds of the same graph give slightly different results.

Then search:

```bash
build/bin/cpu_search -codes rabitq_edge -qg sift/sift.rabitq_edge.index -degree 32 \
    -query sift/sift_query.fvecs -gt sift/sift_groundtruth.ivecs -k 100 -beam 128,256

build/bin/cpu_search -codes pq_edge -qg sift/sift.pq_edge.index -degree 32 \
    -query sift/sift_query.fvecs -gt sift/sift_groundtruth.ivecs -k 100 -beam 400,500
```

What the index needs:

- **`-degree`** must match the graph the index was built from: a multiple of 32, 32 by default.
- **The dimension:** `rabitq_edge` takes 33 to 2048 dimensions, `pq_edge` 33 to 1024.
- **`rabitq_edge`** also reads an index saved by SymphonyQG itself, with 1-bit codes.

The index stores its own start node.

## Search from C++ or Python

Load the files of either code type into a `CpuIndex`, then search a batch of queries. The results are the same as `cpu_search` gives for the same settings.

C++:

```cpp
#include <fastgann/fastgann.hpp>

fastgann::Vectors base;
base.path = "sift/sift_base.fvecs";
auto index = fastgann::CpuIndex::load_node(base, "sift/sift.graph", "sift/sift.rabitq4.l2.codebook");
// or, per-edge codes:
// auto index = fastgann::CpuIndex::load_edge("sift/sift.rabitq_edge.index", fastgann::Quantizer::RaBitQ, 128);

fastgann::Rows<float> queries = fastgann::read_vectors("sift/sift_query.fvecs");
fastgann::CpuSearchParams params;
params.k = 10;
params.beam = 128;
std::vector<uint32_t> ids(queries.n * params.k);
std::vector<float> dists(ids.size());
fastgann::SearchStats stats;
index.search(queries.data.data(), queries.n, params, ids.data(), dists.data(), &stats);
```

Python:

```python
import fastgann

base = fastgann.Vectors(path="sift/sift_base.fvecs")
index = fastgann.CpuIndex.load_node(base, "sift/sift.graph", "sift/sift.rabitq4.l2.codebook")
# or, per-edge codes:
# index = fastgann.CpuIndex.load_edge("sift/sift.pq_edge.index", fastgann.Quantizer.PQ, dim=128)

queries = fastgann.read_vectors("sift/sift_query.fvecs")
ids, dists, stats = index.search(queries, fastgann.CpuSearchParams(k=10, beam=128))
```

`load_edge` takes the vector dimension and the graph degree (32 by default), since the file does not store them.

| `CpuSearchParams` field | Default | Description |
|---|---|---|
| `k` | 10 | results per query, 1 ≤ k ≤ beam |
| `beam` | 64 | beam size; a wider beam raises recall and search time |
| `pruning` | `Estimate` | `Estimate`, `Tail`, `Ratio` or `Exact`; see [Pruning](#pruning) |
| `threshold` | 1.0 | `Tail`: the multiplier, above 0. `Ratio`: the part to drop, from 0 up to 1. |
| `threads` | 0 | CPU threads, 0 for all |
| `warmup` | 0 | timing only: untimed runs before the timed ones |
| `repeat` | 1 | timing only: timed runs; the reported time is their median |

`SearchStats` gives the search time in `seconds` and, per query, `iters` (nodes expanded), `exact` (exact distances), `exact_fill` (exact distances to fill a short result) and `estimates` (code estimates). These lists are empty for per-node codes with `Estimate`. The GPU fields stay empty.

`index.entry` is the start node of every search, and `set_entry` (in Python, assigning `index.entry`) changes it.

## Pruning

By default, the search ranks the beam by the estimated distances of the codes. A pruning policy instead computes the exact distance of some neighbors and ranks the beam by those. It costs time and gains recall. Every code type takes every policy. `cpu_search` takes the policy in lower case, `CpuSearchParams::pruning` as `Pruning::Tail` and so on.

| `-pruning` | Which neighbors get an exact distance | `-threshold` |
|---|---|---|
| `estimate` (default) | none; the beam uses estimates | not used |
| `tail` | those whose estimate is below the threshold times the beam's worst distance; all of them until the beam is full | 1.0 by default; 1.05 keeps a little more |
| `ratio` | the best part of each node's neighbors by estimate | required by `cpu_search`: the part to drop, from 0 up to 1; 0.75 keeps the best quarter |
| `exact` | all of them; codes are not used | not used |

## Options

| Option | Default | Meaning |
|---|---|---|
| `-codes` | required | `rabitq_node`, `rabitq_edge` or `pq_edge` |
| `-base`, `-graph`, `-codebook` | required for `rabitq_node` | the base vectors (`.fvecs` or `.bvecs`), the graph and the codebook |
| `-qg` | required for per-edge codes | the per-edge index |
| `-degree` | 32 | neighbors per node in the per-edge index |
| `-query` | required | queries, `.fvecs` |
| `-gt` | required | ground truth, `.ivecs`, at least `k` IDs per query |
| `-k` | 100 | neighbors to return per query |
| `-beam` | 128 | beam sizes, comma-separated, each at least `k` |
| `-pruning`, `-threshold` | `estimate` | see [Pruning](#pruning) |
| `-entry` | see below | the start node of every query |
| `-threads` | all cores | CPU threads; `OMP_NUM_THREADS` works too |
| `-trials` | 5 | timed passes per beam |
| `-ids` | none | write the results to `<prefix>-<beam>.ids` |
| `-csv` | none | add one row per beam to this file |

Without `-entry`, `rabitq_node` starts from the base vector nearest the mean of all vectors, as the GPU search does, and the per-edge codes start from the node stored in the index.

## Output

For each beam, `cpu_search` first runs all queries once to measure recall. Then it runs timed passes, each repeating all queries for at least one second, and reports the median rate. Loading the files and writing the results are not timed.

`-ids` writes one file per beam with no header: the `uint32` IDs of all queries, then their `float` squared distances, `k` per query, query by query.

`-csv` adds one row per beam. A new file gets a header first. If the file exists with a different header, `cpu_search` stops, so use a new file.

| Column | Value |
|---|---|
| `TopK`, `Beam_size` | `k` and the beam |
| `Runtime`, `Latency`, `Throughput` | seconds per pass over all queries, milliseconds per query, and queries per second, all at the median rate |
| `Recall` | percent of the true `k` nearest neighbors found |
| `Total_dist_comp`, `Total_dist_est`, `Total_extra_dist_comp`, `Total_full_dist_comp`, `Total_iter` | over all queries: exact distances, code estimates, exact distances to fill a short result, the sum of both exact counts, and nodes expanded. Zero for `rabitq_node` with `estimate`. |
| `qps_lo`, `qps_hi` | the slowest and fastest pass |
| `codes`, `bits`, `threads`, `entry` | the code type, bits per code (4 for `pq_edge`), threads and start node |
| `pruning`, `threshold` | the policy and its threshold; empty when the policy takes none |
