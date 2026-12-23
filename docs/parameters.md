# Parameters

Most calls take their settings in one parameter struct. Each section below covers one struct: the call that takes it, then its fields and defaults. A field for only some builders, quantizers or methods names them first, such as `DiskANN:`.

Set only the fields you want to change.

```cpp
fastgann::GpuSearchParams params;
params.beam = 128;
```

```python
params = fastgann.GpuSearchParams(beam=128)
```

The names and defaults are the same in C++ and Python. [fastgann.config](../fastgann.config) lists these defaults in one file.

## Graph

`GraphParams`, used by `build_graph`. `build_graph` also takes the builder by name: `"symphonyqg"` (the default), `"diskann"` or `"cagra"` in Python, `GraphBuilder::SymphonyQG`, `DiskANN` or `CAGRA` in C++.

| Field | Default | Description |
|---|---|---|
| `degree` | 32 | neighbor IDs per node: a multiple of 32 for `SymphonyQG`, any number from 2 for the others |
| `ef` | 400 | `SymphonyQG`, `DiskANN`: candidates kept per node while it searches for neighbors |
| `iterations` | 3 | `SymphonyQG`: refinement passes over all nodes, at least 2 |
| `alpha` | 1.2 | `DiskANN`: pruning slack, at least 1; a larger one keeps longer edges |
| `intermediate_degree` | 128 | `CAGRA`: neighbors per node before pruning to `degree`; at least `degree` and below the number of vectors |
| `threads` | 0 | CPU threads, 0 for all |

## Codebook

`CodebookParams`, used by `build_codebook`, and by a GPU load without a saved codebook.

| Field | Default | Description |
|---|---|---|
| `quantizer` | `RaBitQ` | `RaBitQ`, `TurboQuant`, `PQ` or `OPQ` (PQ after a learned rotation). Building `OPQ` needs LAPACK. |
| `bits` | 0 | 0 for auto; else RaBitQ 1, 2, 4, 6 or 8, TurboQuant 2, 4 or 6. `PQ` and `OPQ` need 4 or 8. |
| `subspaces` | 0 | `PQ` and `OPQ` need it: a multiple of 32 for 4 bits or 16 for 8 bits, at most the dimension. The search keeps a table of about 2<sup>bits</sup> × `subspaces` bytes in GPU shared memory; a table too large for the GPU fails with a message to use fewer subspaces. |
| `metric` | `L2` | `L2` or `InnerProduct` |

## Cache rank

`CacheRankParams`, used by `build_cache_rank`, and by an out-of-core GPU load through `GpuLoadParams::cache.rank`. See the [cache rank guide](cache-rank.md).

| Field | Default | Description |
|---|---|---|
| `method` | `HopDegreePath` | `HopDegreePath` ranks reachable nodes first. `InDegree` ranks by decreasing in-degree. Lower node IDs break ties. |
| `hops` | 4 | `HopDegreePath`: nodes within this many hops of the entry point rank first, 1 to 8 |
| `in_degree` | 0 | `HopDegreePath`: nodes with at least this in-degree rank next, 0 for twice the graph degree |
| `path_steps` | 2 | `HopDegreePath`: the length of the walks counted into each node, 1 to 8. Walks use the first half of each node’s neighbor list. |

## Edge index

`EdgeIndexParams`, used by `build_edge_index` for the CPU search with per-edge codes.

| Field | Default | Description |
|---|---|---|
| `quantizer` | `RaBitQ` | `RaBitQ`, 1 bit per dimension of each edge, or `PQ`, 4 bits per 4 dimensions |
| `threads` | 0 | CPU threads, 0 for all |

## GPU load

`GpuLoadParams`, used by `GpuIndex::load`.

| Field | Default | Description |
|---|---|---|
| `dtype` | `Auto` | Raw storage for every shard. Choose `Float16`, `Float32` or `Uint8` to override the input type. |
| `devices` | empty list | An empty list selects all visible GPUs. Shard i runs on `devices[i % devices.size()]`. |
| `placement` | `InMemory` | `InMemory` or `OutOfCore`; a shard that does not fit in GPU memory loads out-of-core anyway; out-of-core needs a dimension that is a multiple of 4 |
| `cache.cache_gib` | `MAX_CACHE` | Positive size in GiB for cached raw vectors and adjacency lists. `MAX_CACHE` uses the memory left after codes, cache metadata and search buffers, keeping 512 MiB free. |
| `cache.miss` | `Direct` | `Direct` reads an uncached vector when its node is scored. `Delayed` uses the quantized estimate first and reads the vector and adjacency list when the node is expanded. `Delayed` requires `k ≤ 128` and at most 2³⁰ nodes per shard. |
| `cache.rank` | defaults above | the cache rank's rule; a saved rank must follow the same rule |
| `codebook` | defaults above | used only for a shard without a saved codebook |
| `theta_trace` | false | Print the theta planner’s choices at each search. |
| `cache_trace` | false | Print the cache size and, at each search, the cache counters. |

## GPU search

`GpuSearchParams`, used by `GpuIndex::search`.

| Field | Default | Description |
|---|---|---|
| `k` | 10 | results per query, 1 ≤ k ≤ beam |
| `beam` | 64 | beam size; a wider beam raises recall and search time |
| `warmup` | 0 | timing only: untimed launches before the timed ones |
| `repeat` | 1 | timing only: timed launches; the reported time is their median |

## CPU search

`CpuSearchParams`, used by `CpuIndex::search`. See the [CPU search guide](cpu-search.md).

| Field | Default | Description |
|---|---|---|
| `k` | 10 | results per query, 1 ≤ k ≤ beam, and at most the number of vectors |
| `beam` | 64 | beam size; a wider beam raises recall and search time |
| `pruning` | `Estimate` | `Estimate`, `Tail`, `Ratio` or `Exact`; see [Pruning](cpu-search.md#pruning) |
| `threshold` | 1.0 | `Tail`: the multiplier, above 0. `Ratio`: the part to drop, from 0 up to 1, so set it below the default. |
| `threads` | 0 | CPU threads, 0 for all |
| `warmup` | 0 | timing only: untimed runs before the timed ones |
| `repeat` | 1 | timing only: timed runs; the reported time is their median |
