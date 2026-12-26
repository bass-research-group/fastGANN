# Parameters

`Params` holds every setting of `build_index`, `load` and `index.search`, in four groups: `index`, `graph`, `codebook` and `search`. Each section below covers one group: its table in a config file, then its fields and defaults. A field for only some devices, builders, quantizers or methods names them first, such as `DiskANN:`.

## Set them

Read a config file, then change the fields you want in code.

```python
params = fastgann.load_params("configs/fastgann-gpu.config")
params.search.beam = 128
```

```cpp
fastgann::Params params = fastgann::load_params("configs/fastgann-gpu.config");
params.search.beam = 128;
```

`fastgann.Params()` gives the defaults without a file. A field the file leaves out keeps its default, and a field set in code overrides the file. The field names and defaults are the same in C++, Python and config files.

## Config files

A config file uses a subset of TOML: a table name in brackets, then `key = value` lines. Strings take double quotes. A choice is a lower-case string, such as `builder = "diskann"`. `#` starts a comment.

```toml
[index]
device = "cpu"

[search]
beam = 128
```

The tables are `[index]`, `[index.cache]`, `[index.cache.rank]`, `[graph]`, `[codebook]` and `[search]`. `load_params` names the line of an unknown table or key or a wrong value. It also rejects settings that do not work together, such as per-edge codes on the GPU. [configs/](../configs) holds the presets, and `fastgann-gpu.config` lists every GPU field.

In code, a choice is an enum, such as `fastgann.Device.CPU` in Python or `fastgann::Device::CPU` in C++. The tables below give the config name first, then the enum value.

## Index

`[index]`, the `IndexParams` in `params.index`: where `load` puts the index.

| Field | Default | Description |
|---|---|---|
| `device` | `"gpu"` | `"gpu"` (`GPU`) or `"cpu"` (`CPU`) |
| `devices` | `[]` | GPU: the GPU IDs to use; an empty list selects every visible GPU. `load` puts the index on the first one. To split an index over several GPUs, load its shards with `GpuIndex.load`. |
| `placement` | `"in_memory"` | GPU: `"in_memory"` (`InMemory`) or `"out_of_core"` (`OutOfCore`). An index that does not fit in GPU memory loads out-of-core anyway. Out-of-core needs a dimension that is a multiple of 4, and `build_index` then also builds a cache rank. |
| `dtype` | `"auto"` | GPU: raw storage. `"auto"` (`Auto`) keeps the input type; `"float32"`, `"float16"` or `"uint8"` (`Float32`, `Float16`, `Uint8`) override it. Conversion to FP16 needs finite values in [−65504, 65504], and to UINT8 whole numbers in [0, 255]. |

### Cache

`[index.cache]`, the `CacheConfig` in `params.index.cache`: the GPU cache of an out-of-core index.

| Field | Default | Description |
|---|---|---|
| `cache_gib` | `inf` (`MAX_CACHE`) | Positive size in GiB for cached raw vectors and adjacency lists. `inf` uses the memory left after codes, cache metadata and search buffers, keeping 512 MiB free. |
| `miss` | `"direct"` | `"direct"` (`Direct`) reads an uncached vector when its node is scored. `"delayed"` (`Delayed`) uses the quantized estimate first and reads the vector and adjacency list when the node is expanded. `"delayed"` requires `k ≤ 128` and at most 2³⁰ nodes per shard. |

### Cache rank

`[index.cache.rank]`, the `CacheRankParams` in `params.index.cache.rank`: the order in which nodes enter the cache. See the [cache rank guide](cache-rank.md).

| Field | Default | Description |
|---|---|---|
| `method` | `"hop_degree_path"` | `"hop_degree_path"` (`HopDegreePath`) ranks reachable nodes first. `"in_degree"` (`InDegree`) ranks by decreasing in-degree. Lower node IDs break ties. |
| `hops` | 4 | `HopDegreePath`: nodes within this many hops of the entry point rank first, 1 to 8 |
| `in_degree` | 0 | `HopDegreePath`: nodes with at least this in-degree rank next, 0 for twice the graph degree |
| `path_steps` | 2 | `HopDegreePath`: the length of the walks counted into each node, 1 to 8. Walks use the first half of each node’s neighbor list. |

## Graph

`[graph]`, the `GraphParams` in `params.graph`, used by `build_index` and `build_graph`.

| Field | Default | Description |
|---|---|---|
| `builder` | `"symphonyqg"` | `"symphonyqg"` (`SymphonyQG`), `"diskann"` (`DiskANN`) or `"cagra"` (`CAGRA`). See the [graph guide](graphs.md). |
| `degree` | 32 | neighbor IDs per node: a multiple of 32 for `SymphonyQG` and for per-edge codes, any number from 2 for the others |
| `ef` | 400 | `SymphonyQG`, `DiskANN`: candidates kept per node while it searches for neighbors |
| `iterations` | 3 | `SymphonyQG`: refinement passes over all nodes, at least 2 |
| `alpha` | 1.2 | `DiskANN`: pruning slack, at least 1; a larger one keeps longer edges |
| `intermediate_degree` | 128 | `CAGRA`: neighbors per node before pruning to `degree`; at least `degree` and below the number of vectors |
| `threads` | 0 | CPU threads, 0 for all |

## Codebook

`[codebook]`, the `CodebookParams` in `params.codebook`, used by `build_index` and `build_codebook`, and by a GPU load without a saved codebook.

| Field | Default | Description |
|---|---|---|
| `quantizer` | `"rabitq"` | `"rabitq"` (`RaBitQ`), `"turboquant"` (`TurboQuant`), `"pq"` (`PQ`) or `"opq"` (`OPQ`, PQ after a learned rotation) |
| `layout` | `"per_node"` | `"per_node"` (`PerNode`): one code per vector, searched on the GPU or the CPU. `"per_edge"` (`PerEdge`): one code per edge, searched on the CPU only; see below. |
| `bits` | 0 | 0 picks the bits from the dimension; else RaBitQ 1, 2, 4, 6 or 8, TurboQuant 2, 4 or 6. `PQ` and `OPQ` need 4 or 8. |
| `subspaces` | 0 | `PQ` and `OPQ` need it: a multiple of 32 for 4 bits or 16 for 8 bits, at most the dimension. The search keeps a table of about 2<sup>bits</sup> × `subspaces` bytes in GPU shared memory; a table too large for the GPU fails with a message to use fewer subspaces. |
| `metric` | `"l2"` | `"l2"` (`L2`) or `"inner_product"` (`InnerProduct`) |
| `threads` | 0 | CPU threads of the build, 0 for all |

The CPU search takes per-node codes from RaBitQ for L2, with 1, 2 or 4 bits. Per-edge codes are RaBitQ, 1 bit per dimension, or PQ, 4 bits per 4 dimensions, for L2, with `bits` and `subspaces` left at 0. They need a graph degree that is a multiple of 32. See the [CPU search guide](cpu-search.md).

## Search

`[search]`, the `SearchParams` in `params.search`, used by `index.search`. The GPU search ignores the fields marked CPU.

| Field | Default | Description |
|---|---|---|
| `k` | 10 | results per query, 1 ≤ k ≤ beam; on the CPU, at most the number of vectors |
| `beam` | 64 | beam size; a wider beam raises recall and search time |
| `threads` | 0 | CPU: threads, 0 for all |
| `pruning` | `"estimate"` | CPU: `"estimate"`, `"tail"`, `"ratio"` or `"exact"` (`Estimate`, `Tail`, `Ratio`, `Exact`); see [Pruning](cpu-search.md#pruning) |
| `threshold` | 1.0 | CPU: `Tail`: the multiplier, above 0. `Ratio`: the part to drop, from 0 up to 1, so set it below the default. |
| `warmup` | 0 | timing only: untimed runs before the timed ones |
| `repeat` | 1 | timing only: timed runs; the reported time is their median |

## Settings of the file-level calls

The calls that build or load one file at a time take their own structs. Their fields mean the same as above.

| Struct | Used by | Fields |
|---|---|---|
| `GpuLoadParams` | `GpuIndex::load` | `devices`, `placement`, `dtype` and `cache` as in `[index]`; `codebook`, a `CodebookParams` for a shard without a saved codebook; `theta_trace` and `cache_trace`, both false, to print the theta planner’s choices or the cache counters at each search |
| `GpuSearchParams` | `GpuIndex::search` | `k`, `beam`, `warmup`, `repeat` |
| `CpuSearchParams` | `CpuIndex::search` | `k`, `beam`, `pruning`, `threshold`, `threads`, `warmup`, `repeat` |
| `CacheRankParams` | `build_cache_rank` | as in `[index.cache.rank]` |
