# Searching on the CPU

fastGANN can also search on CPU cores instead of the GPU, with `CpuIndex`. It scores neighbors with one of three kinds of codes:

| Codes | Build | Load |
|---|---|---|
| RaBitQ per node: one code per vector, 1, 2 or 4 bits | `build_graph`, `build_codebook`: the same files as the GPU search | `CpuIndex::load_node` |
| RaBitQ per edge: one code per edge, 1 bit per dimension, as in [SymphonyQG](https://github.com/gouyt13/SymphonyQG) | `build_graph`, `build_edge_index` | `CpuIndex::load_edge` with `Quantizer::RaBitQ` |
| PQ per edge: one code per edge, 4 bits per 4 dimensions | `build_graph`, `build_edge_index` with `Quantizer::PQ` | `CpuIndex::load_edge` with `Quantizer::PQ` |

A per-node code is the same from every parent, so the per-node search scores each node once. A per-edge code is stored with each edge, so it is more accurate, but the index is larger.

## Setup

The CPU search is built with the rest of fastGANN, so it also needs the CUDA toolkit. It runs fastest with AVX-512 BW and VNNI, such as on an Intel Xeon from Cascade Lake on or an AMD CPU from Zen 4 on. With only AVX2, CMake prints that the CPU search uses slower AVX2 code, and recall stays about the same. fastGANN does not build on a CPU without AVX2 and FMA.

fastGANN compiles for the CPU it is built on, so build on the machine that runs the search.

The snippets on this page run from `examples/`, with SIFT1M downloaded there as in the [quickstart](../examples/README.md). They use the quickstart's file names, so its graph and codebook can be reused.

## Build per-node codes

Build a graph and a RaBitQ codebook for L2 distance, as for the GPU search.

C++:

```cpp
#include <fastgann/fastgann.hpp>

fastgann::Vectors base;
base.path = "sift/sift_base.fvecs";
fastgann::build_graph(base, "sift/sift.deg32.graph");

fastgann::CodebookParams codebook_params;
codebook_params.bits = 4;
fastgann::build_codebook(base, "sift/sift.rabitq4.l2.codebook", codebook_params);
```

Python:

```python
import fastgann

base = fastgann.Vectors(path="sift/sift_base.fvecs")
fastgann.build_graph(base, "sift/sift.deg32.graph")
fastgann.build_codebook(base, "sift/sift.rabitq4.l2.codebook", fastgann.CodebookParams(bits=4))
```

What the files need:

- **The same node order.** Node `i` is row `i` of the base vectors, of the graph and of the codebook.
- **A graph from fastGANN,** built or converted (see the [graph guide](graphs.md)). Any degree from 2 works. Empty slots (`0xFFFFFFFF`) are skipped.
- **A RaBitQ codebook** with 1, 2 or 4 bits, for L2 distance. Each vector's code must fill whole 64-byte lines: 4 bits need more than 64 dimensions, 2 bits more than 128, and 1 bit more than 256. The default bits (`bits = 0`) always fit above 64 dimensions. The dimension can be at most 4096.

## Build per-edge codes

A per-edge index holds the base vectors, the graph and the codes of every edge in one file. Build it from the base vectors and a graph with a degree that is a multiple of 32.

C++:

```cpp
#include <fastgann/fastgann.hpp>

fastgann::Vectors base;
base.path = "sift/sift_base.fvecs";
fastgann::build_graph(base, "sift/sift.deg32.graph");

fastgann::EdgeIndexParams edge_params;   // RaBitQ codes by default
fastgann::build_edge_index(base, "sift/sift.deg32.graph", "sift/sift.rabitq_edge.index", edge_params);

edge_params.quantizer = fastgann::Quantizer::PQ;
fastgann::build_edge_index(base, "sift/sift.deg32.graph", "sift/sift.pq_edge.index", edge_params);
```

Python:

```python
import fastgann

base = fastgann.Vectors(path="sift/sift_base.fvecs")
fastgann.build_graph(base, "sift/sift.deg32.graph")
fastgann.build_edge_index(base, "sift/sift.deg32.graph", "sift/sift.rabitq_edge.index")
fastgann.build_edge_index(base, "sift/sift.deg32.graph", "sift/sift.pq_edge.index",
                          fastgann.EdgeIndexParams(quantizer=fastgann.Quantizer.PQ))
```

| `EdgeIndexParams` field | Default | Description |
|---|---|---|
| `quantizer` | `RaBitQ` | `RaBitQ` or `PQ`; no others |
| `threads` | 0 | CPU threads, 0 for all |

Each build draws a new random rotation, so two builds of the same graph give slightly different results.

What the index needs:

- **The dimension:** RaBitQ per-edge codes take 33 to 2048 dimensions, PQ 33 to 1024.
- **The degree:** a multiple of 32. Pass the same degree to `load_edge`.

A RaBitQ per-edge load also reads an index saved by SymphonyQG itself, with 1-bit codes.

## Search

Load the files into a `CpuIndex`, then search a batch of queries. The C++ snippet continues a build snippet above, with its `base`.

C++:

```cpp
auto index = fastgann::CpuIndex::load_node(base, "sift/sift.deg32.graph", "sift/sift.rabitq4.l2.codebook");
// or, per-edge codes:
// auto index = fastgann::CpuIndex::load_edge("sift/sift.rabitq_edge.index", fastgann::Quantizer::RaBitQ, 128);

fastgann::Rows<float> queries = fastgann::read_vectors("sift/sift_query.fvecs");
fastgann::CpuSearchParams search_params;
search_params.k = 10;
search_params.beam = 128;
std::vector<uint32_t> ids(queries.n * search_params.k);
std::vector<float> dists(ids.size());
fastgann::SearchStats stats;
index.search(queries.data.data(), queries.n, search_params, ids.data(), dists.data(), &stats);
```

Python:

```python
import fastgann

base = fastgann.Vectors(path="sift/sift_base.fvecs")
index = fastgann.CpuIndex.load_node(base, "sift/sift.deg32.graph", "sift/sift.rabitq4.l2.codebook")
# or, per-edge codes:
# index = fastgann.CpuIndex.load_edge("sift/sift.pq_edge.index", fastgann.Quantizer.PQ, dim=128)

queries = fastgann.read_vectors("sift/sift_query.fvecs")
ids, dists, stats = index.search(queries, fastgann.CpuSearchParams(k=10, beam=128))
```

`load_edge` takes the vector dimension and the graph degree (32 by default). A per-edge RaBitQ file does not store them. A PQ file does, and the load stops if they differ.

| `CpuSearchParams` field | Default | Description |
|---|---|---|
| `k` | 10 | results per query, 1 ≤ k ≤ beam, and at most the number of vectors |
| `beam` | 64 | beam size; a wider beam raises recall and search time |
| `pruning` | `Estimate` | `Estimate`, `Tail`, `Ratio` or `Exact`; see [Pruning](#pruning) |
| `threshold` | 1.0 | `Tail`: the multiplier, above 0. `Ratio`: the part to drop, 0 ≤ threshold < 1, so set it below the default. |
| `threads` | 0 | CPU threads, 0 for all |
| `warmup` | 0 | timing only: untimed runs before the timed ones |
| `repeat` | 1 | timing only: timed runs; the reported time is their median |

`SearchStats` gives the search time in `seconds` and, per query, `iters` (nodes expanded), `exact` (exact distances), `exact_fill` (exact distances to fill a short result) and `estimates` (code estimates). These lists are empty for per-node codes with `Estimate`. The GPU fields stay empty.

`index.entry()` (in Python, `index.entry`) is the start node of every search. A per-node index starts from the base vector nearest the mean of all vectors, as the GPU search does. A per-edge index starts from the node it stores. `set_entry` changes it (in Python, assign `index.entry`).

## Pruning

By default, the search ranks the beam by the estimated distances of the codes. A pruning policy instead computes the exact distance of some neighbors and ranks the beam by those. It costs time and gains recall. Every code type takes every policy. Set it in `CpuSearchParams::pruning`, such as `Pruning::Tail` (in Python, `fastgann.Pruning.Tail`).

| `pruning` | Which neighbors get an exact distance | `threshold` |
|---|---|---|
| `Estimate` (default) | none for ranking: the beam is ranked by estimates. Only expanded nodes, and nodes that fill a short result, get an exact distance. | not used |
| `Tail` | those whose estimate is below the threshold times the beam's worst distance; all of them until the beam is full | 1.0 by default; 1.05 keeps a little more |
| `Ratio` | the best part of each node's neighbors by estimate | the part to drop, 0 ≤ threshold < 1; 0.75 keeps the best quarter. Set it, since the default 1.0 is rejected. |
| `Exact` | all of them; codes are not used | not used |
