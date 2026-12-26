# Searching on the CPU

fastGANN can also search on CPU cores instead of the GPU. Set `index.device` to `"cpu"`, as [configs/fastgann-cpu.config](../configs/fastgann-cpu.config) does. The CPU search scores neighbors with one of three kinds of codes, set in `[codebook]`:

| Codes | `[codebook]` settings |
|---|---|
| RaBitQ per node: one code per vector, 1, 2 or 4 bits; the same files as the GPU search | `layout = "per_node"`, `quantizer = "rabitq"` (the defaults) |
| RaBitQ per edge: one code per edge, 1 bit per dimension, as in [SymphonyQG](https://github.com/gouyt13/SymphonyQG) | `layout = "per_edge"`, `quantizer = "rabitq"` |
| PQ per edge: one code per edge, 4 bits per 4 dimensions | `layout = "per_edge"`, `quantizer = "pq"` |

A per-node code is the same from every parent, so the per-node search scores each node once. A per-edge code is stored with each edge, so it is more accurate, but the index is larger.

## Setup

The CPU search is built with the rest of fastGANN, so it also needs the CUDA toolkit. It runs fastest with AVX-512 BW and VNNI, such as on an Intel Xeon from Cascade Lake on or an AMD CPU from Zen 4 on. With only AVX2, CMake prints that the CPU search uses slower AVX2 code, and recall stays about the same. fastGANN does not build on a CPU without AVX2 and FMA.

fastGANN compiles for the CPU it is built on, so build on the machine that runs the search.

The snippets on this page run from `examples/`, with SIFT1M downloaded there as in the [quickstart](../examples/README.md). They use the quickstart's index folder, `sift/index`, so a GPU index built there is reused.

## Build and search

Read the CPU preset, build the index, then load it and search.

Python:

```python
import fastgann

params = fastgann.load_params("../configs/fastgann-cpu.config")
fastgann.build_index("sift/sift_base.fvecs", "sift/index", params)
index = fastgann.load("sift/index", params)

queries = fastgann.read_vectors("sift/sift_query.fvecs")
params.search.beam = 128
ids, dists, stats = index.search(queries, params.search)
```

C++:

```cpp
#include <fastgann/fastgann.hpp>

fastgann::Params params = fastgann::load_params("../configs/fastgann-cpu.config");
fastgann::Vectors base;
base.path = "sift/sift_base.fvecs";
fastgann::build_index(base, "sift/index", params);
fastgann::Index index = fastgann::load("sift/index", params);

fastgann::Rows<float> queries = fastgann::read_vectors("sift/sift_query.fvecs");
params.search.beam = 128;
std::vector<uint32_t> ids(queries.n * params.search.k);
std::vector<float> dists(ids.size());
fastgann::SearchStats stats;
index.search(queries.data.data(), queries.n, params.search, ids.data(), dists.data(), &stats);
```

For per-edge codes, set the layout and the quantizer before `build_index`. Build them in a folder of their own, so the per-node codes in `sift/index` stay as they are.

```python
params.codebook.layout = fastgann.CodeLayout.PerEdge
params.codebook.quantizer = fastgann.Quantizer.PQ  # or fastgann.Quantizer.RaBitQ
fastgann.build_index("sift/sift_base.fvecs", "sift/index_pq_edge", params)
index = fastgann.load("sift/index_pq_edge", params)
```

## What the codes need

Per-node codes need:

- **A graph from fastGANN,** built or converted (see the [graph guide](graphs.md)). Any degree from 2 works. Empty slots (`0xFFFFFFFF`) are skipped.
- **A RaBitQ codebook** with 1, 2 or 4 bits, for L2 distance. Each vector's code must fill whole 64-byte lines: 4 bits need more than 64 dimensions, 2 bits more than 128, and 1 bit more than 256. The default bits (`bits = 0`) always fit above 64 dimensions. The dimension can be at most 4096.

Per-edge codes need:

- **The dimension:** RaBitQ per-edge codes take 33 to 2048 dimensions, PQ 33 to 1024.
- **The degree:** a multiple of 32.

A per-edge file holds the base vectors, the graph and the codes of every edge. Each build draws a new random rotation, so two builds of the same graph give slightly different results.

## Files of your own

`CpuIndex::load(vectors, graph, codebook)` loads files built one at a time, such as with `build_codebook` (see the [API reference](api.md)). It tells per-node from per-edge codes by the file. For per-edge codes, the dimension comes from the vectors and the degree from the graph, and both must match the file. It also reads an index saved by SymphonyQG itself, with 1-bit codes. `load_from_files` does the same when `params.index.device` is `"cpu"`.

Node `i` is row `i` of the base vectors, of the graph and of the codes.

## Search settings

The CPU search uses these fields of `params.search`:

| Field | Default | Description |
|---|---|---|
| `k` | 10 | results per query, 1 ≤ k ≤ beam, and at most the number of vectors |
| `beam` | 64 | beam size; a wider beam raises recall and search time |
| `threads` | 0 | CPU threads, 0 for all |
| `pruning` | `"estimate"` | `"estimate"`, `"tail"`, `"ratio"` or `"exact"`; see [Pruning](#pruning) |
| `threshold` | 1.0 | `"tail"`: the multiplier, above 0. `"ratio"`: the part to drop, 0 ≤ threshold < 1, so set it below the default. |
| `warmup` | 0 | timing only: untimed runs before the timed ones |
| `repeat` | 1 | timing only: timed runs; the reported time is their median |

`SearchStats` gives the search time in `seconds` and, per query, `iters` (nodes expanded), `exact` (exact distances), `exact_fill` (exact distances to fill a short result) and `estimates` (code estimates). These lists are empty for per-node codes with `"estimate"`. The GPU fields stay empty.

A per-node index starts every search from the base vector nearest the mean of all vectors, as the GPU search does. A per-edge index starts from the node it stores. A `CpuIndex` from `CpuIndex::load` gives this node as `entry()` (in Python, `entry`), and `set_entry` changes it (in Python, assign `entry`).

## Pruning

By default, the search ranks the beam by the estimated distances of the codes. A pruning policy instead computes the exact distance of some neighbors and ranks the beam by those. It costs time and gains recall. Every code type takes every policy. Set it in `params.search.pruning`, such as `fastgann.Pruning.Tail` in Python, `fastgann::Pruning::Tail` in C++ or `pruning = "tail"` in a config file.

| `pruning` | Which neighbors get an exact distance | `threshold` |
|---|---|---|
| `"estimate"` (default) | none for ranking: the beam is ranked by estimates. Only expanded nodes, and nodes that fill a short result, get an exact distance. | not used |
| `"tail"` | those whose estimate is below the threshold times the beam's worst distance; all of them until the beam is full | 1.0 by default; 1.05 keeps a little more |
| `"ratio"` | the best part of each node's neighbors by estimate | the part to drop, 0 ≤ threshold < 1; 0.75 keeps the best quarter. Set it, since the default 1.0 is rejected. |
| `"exact"` | all of them; codes are not used | not used |
