# Cache rank: which nodes an out-of-core cache holds

An out-of-core shard keeps its raw vectors and adjacency lists in host memory, and a cache of them on the GPU. The cache rank decides which nodes the cache holds. The rest are read from host memory when the search needs them.

Only out-of-core search uses a cache rank. A shard that loads in memory ignores it. The cache needs a vector dimension that is a multiple of 4.

## Let the load build it

You don't need to do anything. An out-of-core load without a saved rank builds one, using `GpuLoadParams::cache.rank`. Each shard fills its cache at its first search.

## Save it and reuse it

Building a rank takes time on a large graph. Build it once with `build_cache_rank`, then pass it to later loads in `Shard::cache_rank`. Set `GpuLoadParams::cache.rank` to the parameters the rank was built with.

The snippets run from `examples/`, after the [quickstart](../examples/README.md) has built its graph and codebook.

C++:

```cpp
#include <fastgann/fastgann.hpp>

fastgann::Vectors base;
base.path = "sift/sift_base.fvecs";
fastgann::CacheRankParams rank;     // HopDegreePath by default
fastgann::build_cache_rank(base, "sift/sift.deg32.graph", "sift/sift.deg32.hubrank", rank);

fastgann::Shard shard{.vectors = base, .graph = "sift/sift.deg32.graph", .codebook = "sift/sift.rabitq4.l2.codebook",
                      .cache_rank = "sift/sift.deg32.hubrank"};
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
fastgann.build_cache_rank(base, "sift/sift.deg32.graph", "sift/sift.deg32.hubrank", rank)

shard = fastgann.Shard(base, "sift/sift.deg32.graph", "sift/sift.rabitq4.l2.codebook",
                       cache_rank="sift/sift.deg32.hubrank")
params = fastgann.GpuLoadParams()
params.placement = fastgann.Placement.OutOfCore
params.cache.rank = rank
index = fastgann.GpuIndex.load([shard], params)
```

The single-shard `GpuIndex::load(vectors, graph, codebook, params)` cannot take a saved rank. It builds one when the shard loads out-of-core.

With several shards, give each shard its own rank, built from that shard's graph.

## What a saved rank must match

A saved rank is checked at the first search, not at load. It must match:

- **The graph:** its node count, degree and file size.
- **The rule:** the method and parameters in `GpuLoadParams::cache.rank`.
- **The entry point,** for `HopDegreePath`. It comes from the base vectors, as at search.

A graph rebuilt with other settings, such as `ef` or `iterations`, keeps the same size. Its old rank can still pass these checks, so rebuild the rank with the graph.

## Methods

Set the method in `CacheRankParams::method`. The [parameter reference](parameters.md#cache-rank) lists every field.

- **`HopDegreePath`** (default). Nodes reachable from the entry point come first. Among them, nodes within `hops` (4) of the entry, then nodes with in-degree at least `in_degree` (0 means twice the graph degree), then by the count of walks of `path_steps` (2) edges into the node. Each walk follows the first half of every node's neighbors. Unreachable nodes follow in the same order.
- **`InDegree`**: by in-degree alone, highest first. It does not read the base vectors.

Both count an ID once per row, and skip padding (`0xFFFFFFFF`) and self edges. The lower node ID breaks ties.
