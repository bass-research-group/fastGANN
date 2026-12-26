# Cache rank: which nodes an out-of-core cache holds

An out-of-core shard keeps its raw vectors and adjacency lists in host memory, and a cache of them on the GPU. The cache rank decides which nodes the cache holds. The rest are read from host memory when the search needs them.

Only out-of-core search uses a cache rank. A shard that loads in memory ignores it. The cache needs a vector dimension that is a multiple of 4.

## Build it with the index

`build_index` builds the rank when `params.index.placement` is out-of-core, or `placement = "out_of_core"` in `[index]` of a config file. It saves the rank in the index folder with the rule it was built with, and `load` uses it with that rule. The rule is `params.index.cache.rank`, or `[index.cache.rank]` in a config file. Each shard fills its cache at its first search.

```python
import fastgann

params = fastgann.load_params("../configs/fastgann-gpu.config")
params.index.placement = fastgann.Placement.OutOfCore
fastgann.build_index("sift/sift_base.fvecs", "sift/index", params)
index = fastgann.load("sift/index", params)
```

Run from `examples/`, this adds a rank to the quickstart's index and reuses its graph and codebook. A new graph also rebuilds the rank.

## Files of your own

A load from files without a saved rank builds one at load, using `GpuLoadParams::cache.rank`. Building a rank takes time on a large graph. To skip it, build the rank once with `build_cache_rank`, then pass it to later loads in `Shard::cache_rank`. Set `GpuLoadParams::cache.rank` to the parameters the rank was built with.

C++:

```cpp
#include <fastgann/fastgann.hpp>

fastgann::Vectors base;
base.path = "sift/sift_base.fvecs";
fastgann::CacheRankParams rank;     // HopDegreePath by default
fastgann::build_cache_rank(base, "my.graph", "my.hubrank", rank);

fastgann::Shard shard{.vectors = base, .graph = "my.graph", .codebook = "my.codebook", .cache_rank = "my.hubrank"};
fastgann::GpuLoadParams params;
params.placement = fastgann::Placement::OutOfCore;
params.cache.rank = rank;
auto index = fastgann::GpuIndex::load({shard}, params);
```

Python:

```python
import fastgann

base = fastgann.Vectors(path="sift/sift_base.fvecs")
rank = fastgann.CacheRankParams()  # HopDegreePath by default
fastgann.build_cache_rank(base, "my.graph", "my.hubrank", rank)

shard = fastgann.Shard(base, "my.graph", "my.codebook", cache_rank="my.hubrank")
params = fastgann.GpuLoadParams()
params.placement = fastgann.Placement.OutOfCore
params.cache.rank = rank
index = fastgann.GpuIndex.load([shard], params)
```

Here `my.graph` and `my.codebook` stand for a graph and a codebook built one at a time (see the [API reference](api.md)). The single-shard `GpuIndex::load(vectors, graph, codebook, params)` and `load_from_files` cannot take a saved rank. They build one when the shard loads out-of-core.

With several shards, give each shard its own rank, built from that shard's graph.

## What a saved rank must match

A saved rank is checked at the first search, not at load. It must match:

- **The graph:** its node count, degree and file size.
- **The rule:** the method and parameters the load uses. `load` takes them from the index folder; a load from files takes `GpuLoadParams::cache.rank`.
- **The entry point,** for `HopDegreePath`. It comes from the base vectors, as at search.

A graph rebuilt with other settings, such as `ef` or `iterations`, keeps the same size. Its old rank can still pass these checks, so rebuild the rank with the graph. `build_index` does this for you.

## Methods

Set the method in `params.index.cache.rank.method`, or `method` in `[index.cache.rank]`. The [parameter reference](parameters.md#cache-rank) lists every field.

- **`HopDegreePath`** (`"hop_degree_path"`, the default). Nodes reachable from the entry point come first. Among them, nodes within `hops` (4) of the entry, then nodes with in-degree at least `in_degree` (0 means twice the graph degree), then by the count of walks of `path_steps` (2) edges into the node. Each walk follows the first half of every node's neighbors. Unreachable nodes follow in the same order.
- **`InDegree`** (`"in_degree"`): by in-degree alone, highest first. It does not read the base vectors.

Both count an ID once per row, and skip padding (`0xFFFFFFFF`) and self edges. The lower node ID breaks ties.
