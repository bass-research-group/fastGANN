# Building and converting graphs

fastGANN can build a graph for you, or convert an existing graph into the format it needs.

| Graph | Build it: `build_graph` | Convert an existing file: `convert_graph` |
|---|---|---|
| [SymphonyQG](https://github.com/gouyt13/SymphonyQG) | yes, the default | not needed |
| [DiskANN](https://github.com/microsoft/DiskANN/tree/cpp_main) (Vamana) | yes, if compiled in (needs Boost) | yes, its in-memory graph |
| [CAGRA](https://github.com/rapidsai/cuvs) (cuVS) | yes, on the GPU, if compiled in | yes, an index saved by cuVS or a `.npy` graph |

All give a `.graph` file. The rest of the [API](../README.md#-the-api), codebook, cache rank, load and search, is the same for every graph.

## Setup

The builders are submodules, compiled with fastGANN. fastGANN always needs the SymphonyQG submodule. DiskANN and cuVS are needed only for their builders.

```bash
git submodule update --init
```

DiskANN's builder needs the Boost headers (`libboost-dev` on Ubuntu). Without them, you can't build DiskANN graphs; everything else works. If Boost is in an unusual place, give `-DFASTGANN_BOOST_INCLUDE_DIR=<dir>` to CMake.

CAGRA's builder is off by default. Turn it on when you configure fastGANN:

```bash
cmake -B build -DFASTGANN_CAGRA=ON
```

```bash
pip install . -C cmake.define.FASTGANN_CAGRA=ON
```

It needs CMake 4, and internet access for the first build. You don't need it to convert CAGRA graphs.

## Build a graph

`build_index` builds a graph with `params.graph`. To pick the builder, set `builder` in `[graph]` of a config file, such as `builder = "diskann"`, or `params.graph.builder` in code. `build_graph` builds a graph file on its own, with the same settings.

### C++

```cpp
#include <fastgann/fastgann.hpp>

fastgann::Vectors base;
base.path = "sift/sift_base.fvecs";

fastgann::GraphParams params;
params.builder = fastgann::GraphBuilder::DiskANN;
params.degree = 32;
params.ef = 200;
fastgann::build_graph(base, "sift/sift.diskann.graph", params);
```

The builder is `SymphonyQG` (the default), `DiskANN` or `CAGRA`. Without `params`, `build_graph` takes the defaults below.

### Python

```python
import fastgann

base = fastgann.Vectors(path="sift/sift_base.fvecs")     # or fastgann.Vectors(data=array)
params = fastgann.GraphParams(builder=fastgann.GraphBuilder.DiskANN, degree=32, ef=200)
fastgann.build_graph(base, "sift/sift.diskann.graph", params)
```

In a config file, the names are `"symphonyqg"`, `"diskann"` and `"cagra"`.

### Parameters

| Field | Default | SymphonyQG | DiskANN | CAGRA |
|---|---|---|---|---|
| `degree` | 32 | a multiple of 32 | 2 or more; DiskANN's `R` | 2 or more; cuVS's `graph_degree` |
| `ef` | 400 | candidates kept per node | the same; DiskANN's `L` | not used |
| `iterations` | 3 | refinement passes, at least 2 | not used | not used |
| `alpha` | 1.2 | not used | pruning slack, at least 1; a larger one keeps longer edges | not used |
| `intermediate_degree` | 128 | not used | not used | neighbors per node before pruning; at least `degree` and below the number of vectors |
| `threads` | 0 | CPU threads, 0 for all | the same | the same, for the steps on the CPU |

SymphonyQG takes vectors of 33 to 2048 dimensions. DiskANN and CAGRA have no such limit. All build for L2 distance.

## Convert a DiskANN graph

### Where the file comes from

DiskANN's `build_memory_index`, from its C++ branch [`cpp_main`](https://github.com/microsoft/DiskANN/tree/cpp_main). Build DiskANN as its README describes, then run these from its `build` folder:

```bash
./apps/utils/fvecs_to_bin float sift_base.fvecs sift_base.fbin
./apps/build_memory_index --data_type float --dist_fn l2 --data_path sift_base.fbin --index_path_prefix my_index -R 32 -L 200 --alpha 1.2
```

It writes the graph to `my_index`, the file to convert, and the vectors to `my_index.data`, which fastGANN does not need.

cuVS's Vamana writes the same format: convert the file `vamana.save("my_index", index)` writes.

### Convert it

C++:

```cpp
fastgann::convert_graph("my_index", "my.graph", fastgann::GraphFormat::DiskANN);
```

Python:

```python
fastgann.convert_graph("my_index", "my.graph", "diskann")
```

### Expected format

Little-endian, with no padding between rows:

| Bytes | Type | Value |
|---|---|---|
| 0–7 | `uint64` | size of the whole file in bytes |
| 8–11 | `uint32` | largest neighbor count of any node |
| 12–15 | `uint32` | start node; not used, as fastGANN picks its own entry point |
| 16–23 | `uint64` | number of frozen points; must be 0 |
| from 24, per node | `uint32`, then that many `uint32` | the node's neighbor count, then its neighbor IDs |

The converter rejects an SSD index from `build_disk_index`, and a dynamic index, which has frozen points.

## Convert a CAGRA graph

### Where the file comes from

Either of two files from [cuVS](https://github.com/rapidsai/cuvs), here in Python:

```python
from cuvs.neighbors import cagra
import fastgann
import numpy as np

vectors = fastgann.read_vectors("sift/sift_base.fvecs")
params = cagra.IndexParams(metric="sqeuclidean", intermediate_graph_degree=128, graph_degree=32, build_algo="nn_descent")
index = cagra.build(params, vectors)

cagra.save("my_index.cagra", index, include_dataset=False)     # [1] a saved index
np.save("my_graph.npy", index.graph.copy_to_host())            # [2] only its graph
```

A saved index may include its vectors, which the converter skips. In C++, `cuvs::neighbors::cagra::serialize` writes the same file as `cagra.save`.

### Convert it

C++:

```cpp
fastgann::convert_graph("my_index.cagra", "my.graph", fastgann::GraphFormat::CAGRA);
```

Python:

```python
fastgann.convert_graph("my_index.cagra", "my.graph", "cagra")  # or "my_graph.npy"
```

Both kinds of file work the same way.

### Expected format

**A `.npy` graph** is one NumPy array of shape (nodes, degree), type `uint32` (`<u4`), in row-major (C) order. Row `i` holds the neighbor IDs of node `i`. `0xFFFFFFFF` marks an unused slot.

**A saved index** is the file `cagra.save` writes; cuVS 26.12 is supported. If another version's file can't be read, save the graph as `.npy` instead.

The converter rejects an index with source IDs, because its rows are no longer in the order of your vectors.

## What both converters need

- **The same row order.** Node `i` must be row `i` of the base vectors you load with.
- **Valid IDs.** Every neighbor ID must be below the node count.

An optional last argument, `degree`, sets the neighbor IDs per node in the output. By default it is the largest neighbor count in the input. Pass 32 for a DiskANN graph built with `-R 32`, so the search always uses its faster degree-32 kernel. It must be at least 2, and at least the largest neighbor count in the input. Nodes with fewer neighbors are filled up to the degree.

## Search it

Load the new file with `load_from_files`, in place of any other graph. Run this from `examples/`, with `my.graph` in that folder:

```python
params = fastgann.load_params("../configs/fastgann-gpu.config")
base = fastgann.Vectors("sift/sift_base.fvecs")
queries = fastgann.read_vectors("sift/sift_query.fvecs")
index = fastgann.load_from_files(base, "my.graph", "", params)  # "" builds the codebook at load
ids, dists, stats = index.search(queries, params.search)
```

A per-node codebook depends only on the base vectors, so every graph built from them, in the same row order, can share it. Per-edge codes and a [cache rank](cache-rank.md) depend on the graph, so rebuild them for each graph.

## The `.graph` format

Little-endian `uint32` values: the node count, the degree, then node count × degree neighbor IDs. Nodes with fewer neighbors are filled up with `0xFFFFFFFF`, which the search skips. If you write this file from another tool, use that same value.
