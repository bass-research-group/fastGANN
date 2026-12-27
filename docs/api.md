# API reference

The fastGANN API in C++ (`#include <fastgann/fastgann.hpp>`, namespace `fastgann`) and Python (`import fastgann`). The names are the same in both. The [parameter reference](parameters.md) describes every setting.

## Build and search an index

Most programs need only these five functions.

### load_params

`load_params(path)` reads a config file and returns a `Params`. Fields the file leaves out keep their defaults. `Params()` gives the defaults without a file. See [Parameters](parameters.md).

### build_index

`build_index(base, dir, params)` builds the files of an index in the folder `dir`, and creates the folder if needed.

| File | Built by | When |
|---|---|---|
| `graph` | `build_graph` with `params.graph` | always |
| `codebook` | `build_codebook` with `params.codebook` | always, per node or per edge |
| `cache_rank` | `build_cache_rank` with `params.index.cache.rank` | when `params.index` asks for out-of-core GPU placement |
| `index.toml` | | the manifest: the base vectors and the settings of each file |

`base` is the path of a vector file. In C++, pass a `Vectors` with its `path` set. `load` reads the base vectors again, so keep the file where it is.

A file whose settings in `index.toml` still match is reused, so calling `build_index` again builds only what changed. If the base file's size or modification time changes, every file is rebuilt. A new graph also rebuilds the per-edge codes and the cache rank. New files are written next to the old ones and replace them only once every file is built. So if building the graph, codebook or cache rank fails, the old files stay as they were, and the old index loads as long as its base file is unchanged. A rebuild needs disk space for both. `build_index` owns the names `graph`, `codebook`, `cache_rank` and `index.toml` in the folder, and the same names ending in `.new`. Keep other files under other names. The base file cannot be one of them. One folder serves both presets and both GPU placements: a build with out-of-core placement adds a cache rank to it, and the CPU preset reuses the GPU files.

### load

`load(dir, params)` loads the index in `dir` on `params.index.device`, and returns an `Index`. The GPU takes per-node codes only. Loading never builds a file.

On the GPU, `load` uses the first GPU in `params.index.devices`. To split an index over several GPUs, load its shards with `GpuIndex.load`.

If the base file is missing, or changed after `build_index`, `load` fails. Run `build_index` again with the current file.

### search

```python
ids, dists, stats = index.search(queries, params.search)
```

```cpp
std::vector<uint32_t> ids(nq * params.search.k);
std::vector<float> dists(nq * params.search.k);
fastgann::SearchStats stats;
index.search(queries, nq, params.search, ids.data(), dists.data(), &stats);
```

`queries` holds `nq` rows of `dim` float32 values; in Python, a C-contiguous NumPy array. Each query gets `k` IDs and distances, nearest first. On the GPU, slots past the last result found hold `0xFFFFFFFF` and the largest float. Inner-product distances come back negated, so smaller is nearer. One search runs at a time per index.

An `Index` also gives `device`, `size` (the number of vectors), `dim` and `degree`; these are methods in C++.

### report

```python
result = fastgann.report(ids, stats, groundtruth)
```

```cpp
fastgann::Report result = fastgann::report(ids.data(), nq, k, stats, &groundtruth);
```

`report` prints the number of queries, `k`, the beam, the recall when ground truth is given, the search time and the throughput, and returns them. Python returns a dict with `queries`, `k`, `beam`, `recall` (`None` without ground truth), `seconds`, `qps`, `end_to_end_seconds` and `end_to_end_qps`. C++ returns a `Report` with the same fields; its `recall` is -1 without ground truth.

On the GPU, the search time leaves out copying the queries and results and merging the shards. The end-to-end time includes them. On the CPU, both are the same.

## Build one file at a time

These functions build the files of `build_index` one by one, under any names. Each writes under a temporary name and renames the file when done, so a failed build leaves no partial file.

| Function | Builds |
|---|---|
| `build_graph(vectors, path, params.graph)` | a graph, with `params.graph.builder`. See the [graph guide](graphs.md). |
| `convert_graph(input, path, format, degree)` | a graph from a DiskANN or CAGRA graph file. `format` is `GraphFormat::DiskANN` or `CAGRA` in C++, `"diskann"` or `"cagra"` in Python. `degree` 0 keeps the input's largest degree. |
| `build_codebook(vectors, path, params.codebook, graph)` | the codes. Per-edge codes need the graph file; per-node codes ignore it. |
| `build_cache_rank(vectors, graph, path, params.index.cache.rank)` | a cache rank for out-of-core search. See the [cache rank guide](cache-rank.md). |

`vectors` is a `Vectors`: a file path, or in-memory data. A `.fvecs` file holds FP32 values, `.hvecs` IEEE binary16 and `.bvecs` UINT8; each row is an int32 dimension, then that many values. Python also takes a C-contiguous two-dimensional NumPy array of float32, float16 or uint8. In C++, set `data`, `n`, `dim` and `type` for data in memory.

A graph file starts with a `uint32` node count and a `uint32` degree, then node count × degree `uint32` neighbor IDs. `0xFFFFFFFF` fills the rows of nodes with fewer neighbors. Keep the graph, the base vectors and the codes in the same node order.

## Load files

| Function | Loads |
|---|---|
| `load_from_files(vectors, graph, codebook, params)` | an `Index` from its files, on `params.index.device` |
| `GpuIndex::load(shards, load_params)` | a `GpuIndex` from a list of shards, one per GPU or several per GPU |
| `GpuIndex::load(vectors, graph, codebook, load_params)` | a `GpuIndex` of one shard |
| `CpuIndex::load(vectors, graph, codebook)` | a `CpuIndex`. It tells per-node from per-edge codes by the file. |

On the GPU, an empty codebook path builds the codebook at load, with `params.codebook` (`load_params.codebook` for `GpuIndex::load`). An out-of-core GPU load without a saved cache rank builds one at load. The CPU needs a saved codebook.

A `Shard` holds the `vectors`, `graph`, `codebook` and optional `cache_rank` of one part of the base. Node `i` of shard `s` gets the ID `i` plus the sizes of the shards before it. All shards need the same data type, dimension, graph degree and metric, and together hold at most 2³² − 1 vectors. A cache rank passed in a `Shard` must follow `load_params.cache.rank`.

`GpuIndex.search` takes `GpuSearchParams`, and `CpuIndex.search` takes `CpuSearchParams`. Both return results as `index.search` does. `GpuIndex.placement(shard)` tells where a shard loaded. `CpuIndex.entry` is the node every search starts from; set it to start elsewhere.

## Helpers

| Function | What it does |
|---|---|
| `read_vectors(path)` | Read a vector file as float32 rows. |
| `read_groundtruth(path)` | Read an `.ivecs` ground-truth file as uint32 rows. |
| `recall(ids, groundtruth)` | Recall@k in percent, with `k` the number of result columns. C++ also takes `nq` and `k`. |
| `model_bits(quantizer, dim)` | The bits a codebook gets with `bits = 0`. |
| `set_log_level(level)` | Print `error`, `warn` (the default), `info` or `debug` lines. With `info`, `build_index` prints each file it builds or reuses. |
