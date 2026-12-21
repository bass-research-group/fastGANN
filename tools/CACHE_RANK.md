# Cache rank: which nodes an out-of-core cache holds

An out-of-core `GpuIndex::load` fills each GPU's cache with the nodes its cache rank puts first: each cached slot holds
that node's raw vector and adjacency list, and a miss is read from mapped host memory. The rank is built in memory at
load when a shard has no saved rank, or saved ahead of time as a `.hubrank` file.

## Methods (`CacheRankParams::method`, built in `src/preprocessing/cache_rank/build_rank.hpp`)

- **`HopDegreePath`** (default). Nodes reachable from the entry point come first. Among them, nodes within `hops` (4)
  of the entry, then nodes with in-degree at least `in_degree` (0 means twice the graph degree), then by the count of
  walks of `path_steps` (2) edges into the node, each walk following the first half of every node's neighbors (16 at
  degree 32). Unreachable nodes follow under the same order. The entry point comes from the base vectors, as at
  search.
- **`InDegree`**: by in-degree alone, highest first. The base vectors are not read.

Both count in-degree the same way (`cache_rank::in_degrees`): an id counts once per row, and padding (`0xFFFFFFFF`),
ids at or above the node count and self edges are skipped. The lower node id breaks ties. Stored scores encode the
order (slots down to 1).

## Building and using a saved rank

```
build_cache_rank BASE GRAPH OUT.hubrank [-method hop-degree-path|in-degree] [-hops 4] [-in-degree N] [-path-steps 2]
```

or `fastgann::build_cache_rank` from C++. Then search with `gpu_fastgann ... -cache <GiB|max> -cache-rank METHOD
-cache-preload OUT.hubrank`; without `-cache-preload` the load builds the rank of `-cache-rank` (default
hop-degree-path). With shards, pass one rank per shard, comma-separated in shard order, each built from that shard's
graph.

A search reads only the prefix the cache needs and rejects a rank whose method differs from the load's, or whose node
count, degree, graph file size or trailer (the rule and, for hop-degree-path, the entry) differ.

## `.hubrank` format, version 2, little-endian (`src/io/rank_file.hpp`)

| Offset | Bytes | Field |
|---|---|---|
| 0 | 8 | magic `FGHUBRK1` |
| 8 | 4 | `version` = 2 (version 1 also held the source graph's SHA-256 and is rejected) |
| 12 | 4 | method: 1 = in-degree, 3 = hop-degree-path (2 is reserved) |
| 16 | 8 | `n_nodes` of the source graph |
| 24 | 4 | `degree` of the source graph |
| 28 | 4 | reserved, must be 0 |
| 32 | 8 | `n_entries` |
| 40 | 8 | `source_bytes`: size of the source graph file |
| 48 | 8·n_entries | `{uint32 node, uint32 score}`, score descending, then node ascending; no zero scores |
| … | 4 + len | `uint32 len`, then UTF-8 JSON trailer |

Trailers: in-degree `{"score":"indegree"}`; hop-degree-path `{"score":"inpath","steps":…,"neighbors":…,
"priority_hops":…,"priority_indegree_min":…,"entry":…}` (its score name predates the method's full name and is kept so
saved ranks stay valid).

`cache_rank::read` rejects a bad magic, version, method or reserved field, truncated entries, a trailer that does not end
exactly at the end of the file or is over 1 MiB, and out-of-order, zero-score or out-of-range entries. Files are
written under a temporary name and renamed.
