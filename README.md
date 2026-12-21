<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/fastgann-logo-dark.svg">
    <img src="assets/fastgann-logo-light.svg" alt="fastGANN" width="440">
  </picture>
</p>

# fastGANN: Ultra-fast GPU Graph ANNS

[![arXiv](https://img.shields.io/badge/System_Paper-arXiv-blue.svg)](https://arxiv.org/abs/2612.03007) [![Workshop](https://img.shields.io/badge/Workshop_Paper-VecDB_Workshop_2026-blue.svg)](https://openreview.net/forum?id=FiMBPm5JxL)

fastGANN is an ultra-fast approximate nearest neighbor search (ANNS) system on GPUs.

## ⚡ Why fastGANN?

- **Ultra-fast search.** fastGANN is 6.5× faster than cuVS/CAGRA at 95% recall@100 across various million-scale datasets (SIFT, DEEP, GIST, etc.) on an L40S GPU.
- **Billion-scale beyond GPU memory.** fastGANN supports out-of-core and multi-GPU search, and achieves >1M QPS search throughput at 95% recall@100 for billion-scale SIFT1B and DEEP1B datasets using four H200 GPUs.
- **No per-dataset tuning.** fastGANN adjusts its runtime parameters (pruning aggressiveness and speculation width) during each search, reaching near-static-optimal performance without manual tuning.
- **Various graph and quantizer support.** Search any flat graph, e.g., SymQG, DiskANN (Vamana) or CAGRA graphs, built with fastGANN or imported, and pair it with RaBitQ, TurboQuant, PQ or OPQ for GPU-accelerated search.

How fastGANN compares with other GPU ANNS methods (fastGANN's speedup over each, at 95% recall@100):

| Method | Search speed (our speedup) | Scale beyond one GPU | Tuning | Graphs and quantizers |
|---|---|---|---|---|
| [CAGRA (cuVS)](https://github.com/NVIDIA/cuvs) | **6.5×** on L40S, 4.4× on H200 (geomean) | Multi-GPU; no out-of-core: OOM on T2I-1B, 4×H200 | Kernel and team size auto-chosen | Own graph (kNN + rank based pruning), degree 64; fp32/VPQ |
| [PathWeaver](https://github.com/AIS-SNU/PathWeaver) | **5.2×** on L40S, 5.5× on H200 | Multi-GPU; no out-of-core; per-edge codes inflate index: OOM on SIFT100M, 1×A100 | Fixed defaults; best prune ratio and cool-down need a per-dataset sweep | CAGRA graph (degree 64) + per-edge sign vector (1 bit/dim) |
| [Jasper](https://github.com/saltsystemslab/Jasper) | **4.6×** on L40S, 11.0× on H200 | Single GPU, in-memory | Fixed R = 64; block size set by dimension | Own Vamana graph with batch updates; fp16 or 4-bit RaBitQ |
| [IVF-RaBitQ](https://github.com/Stardust-SJF/cuvs_rabitq) | **12.8×** on L40S, 23.7× on H200 | Single GPU, in-memory | Bits/dim set by hand (default 8) | IVF, no graph; extended RaBitQ, no exact rerank |
| [GustANN](https://github.com/thustorage/GustANN) | **1.7×** at 1B on one H200; **3.2–9.2×** at 100M | Single GPU, out-of-core (on SSD); no inner product | I/O knobs (B, T, C) set by hand; per-backend presets | Vamana graph (R = 128); PQ codes |
| **fastGANN** | **Fastest** on every dataset and all 6 GPU models (RTX 2000 Ada to H200) | **Multi-GPU and out-of-core:** 1.47M QPS on SIFT1B, 1.62M on DEEP1B (4×H200), **3.4× over cuVS** | **No hand-tuning needed:** pruning ratio ρ and speculation width θ auto-adapt | **Any flat graph**, e.g., SymQG, Vamana, CAGRA; **diverse quantization**, e.g., PQ, RaBitQ, TurboQuant |

## 🚀 Quick start

The [SIFT1M walkthrough](examples/README.md) covers the C++ and Python examples from downloading the dataset to plotting recall against QPS.

### Compilation

For C++, clone the repository and build it with CMake.

```bash
git clone --recursive https://github.com/bass-research-group/fastGANN.git fastGANN
cd fastGANN
cmake -B build
cmake --build build -j8
```

For Python, install the package from the repository root.

```bash
pip install .
```

The first build compiles the kernels for the detected GPU and takes about 10-15 minutes.

Some parts need extra libraries. Without them, everything else still builds and works.

- **OPQ codebooks** need LAPACK and BLAS, such as `libopenblas-dev` on Ubuntu. CMake finds them on its own. Without them, you can't build OPQ codebooks, but you can still search ones built elsewhere. To use Intel MKL instead, add `-DBLA_VENDOR=Intel10_64lp_seq` to CMake, or `-C cmake.define.BLA_VENDOR=Intel10_64lp_seq` to pip.
- **DiskANN graphs** need the Boost headers, and **CAGRA graphs** need `-DFASTGANN_CAGRA=ON`. See the [graph guide](third_party/GRAPHS.md).

### Run the SIFT1M example

From the repository root, download the dataset.

```bash
cd examples
./download_sift.sh        # SIFT1M into examples/sift/
```

Run the C++ example after compiling.

```bash
../build/examples/build   # build or reuse the graph and codebook; add out-of-core to build the cache rank too
../build/examples/search  # search at 9 beam sizes and write sift/sift.csv (add out-of-core for out-of-core placement)
```

Run the Python example after installing the package.

```bash
python3 python/build.py
python3 python/search.py
```

To search on the CPU instead, add `cpu` to either search command. It uses the same graph and codebook, and runs fastest on a CPU with AVX-512 and VNNI. See the [CPU search guide](tools/CPU_SEARCH.md).

```bash
../build/examples/search cpu   # C++
python3 python/search.py cpu   # Python
```

Optionally, plot recall against QPS and save the curve to `sift/sift.png`.

```bash
python3 plot.py
```

## 🧭 The pipeline

| Stage | What it does | API | Output |
|---|---|---|---|
| Graph | Builds a fixed-degree graph for L2 search with SymphonyQG's or DiskANN's builder on the CPU or cuVS's CAGRA on the GPU, or converts a DiskANN or CAGRA graph you already have ([guide](third_party/GRAPHS.md)) | `build_graph(vectors, path, builder, params)`, `convert_graph(input, path, format)` | `.graph` |
| Codebook | Quantizes the base vectors into RaBitQ, TurboQuant, PQ or OPQ codes | `build_codebook(vectors, path, params)` | `.codebook` |
| Cache rank | Orders the nodes an out-of-core GPU cache holds first; out-of-core only | `build_cache_rank(vectors, graph, path, params)` | `.hubrank` |
| Edge index | Codes every edge of a graph for the CPU search; CPU search only ([guide](tools/CPU_SEARCH.md)) | `build_edge_index(vectors, graph, path, params)` | `.index` |
| Load | Places each shard on its GPU, in memory or out-of-core | `GpuIndex::load(shards, params)` | `GpuIndex` |
| Load on the CPU | Loads per-node or per-edge codes for the CPU search ([guide](tools/CPU_SEARCH.md)) | `CpuIndex::load_node(vectors, graph, codebook)`, `CpuIndex::load_edge(path, quantizer, dim, degree)` | `CpuIndex` |
| Search | Searches a batch of queries for the `k` nearest neighbors per query | `index.search(queries, nq, params, ids, dists)` | IDs and distances |
| Evaluate | Reads the queries and ground truth, and computes Recall@k | `read_vectors`, `read_groundtruth`, `recall` | Recall@k in percent |

Save the graph, codebook and cache rank for reuse. A fixed-degree graph file starts with a `uint32` node count and a `uint32` degree, followed by node count × degree `uint32` neighbor IDs, with `0xFFFFFFFF` filling the rows of nodes with fewer neighbors. Keep the graph, base vectors and codebook in the same node order. A load without a saved codebook builds one using `GpuLoadParams::codebook`. An out-of-core shard builds a cache rank using `GpuLoadParams::cache.rank` when no saved rank is supplied.

### Choose the raw vector precision

By default, the index keeps the input dtype. For a smaller index, load an existing FP32 dataset into FP16 storage.

```python
import fastgann as fg

base = fg.Vectors("base.fvecs")
params = fg.GpuLoadParams(dtype=fg.DataType.Float16)
index = fg.GpuIndex.load(base, "base.graph", "base.codebook", params)
```

The C++ equivalent is `params.dtype = fastgann::DataType::Float16`. The benchmark accepts `-dtype auto|fp32|fp16|uint8`. Conversion runs once at load time, one row at a time. The graph, codebook and cache rank can be reused. Unsaved codebooks and the graph entry point use the original values. Queries, distance accumulation and returned distances stay FP32. FP16 halves the raw vector payload, but rounding can change traversal and recall. Use FP32 when small score differences matter.

`Vectors.type` describes the source. File paths infer `.fvecs` (FP32), `.hvecs` (IEEE binary16) and `.bvecs` (UINT8). Each row starts with an int32 dimension followed by that many elements. Python also accepts contiguous two-dimensional NumPy arrays of these types. For C++ pointers set `Vectors::type` to match the actual buffer, which defaults to FP32. All shards must share the input type.

FP32 to FP16 conversion requires finite values in [−65504, 65504]. Conversion to UINT8 requires integer values in [0, 255]. UINT8 values are exact in either floating-point format. For conversion details, enable info logging with `fg.set_log_level(fg.LogLevel.info)`.

## 🔧 Parameters

The C++ and Python APIs use the same parameter defaults.

`build_graph` takes the builder by name: `"symphonyqg"` (the default), `"diskann"` or `"cagra"` in Python, `GraphBuilder::SymphonyQG`, `DiskANN` or `CAGRA` in C++.

`GraphParams` (`build_graph`)

| Field | Default | Description |
|---|---|---|
| `degree` | 32 | neighbor IDs per node: a multiple of 32 for `SymphonyQG`, any number from 2 for the others |
| `ef` | 400 | `SymphonyQG`, `DiskANN`: candidates kept per node while it searches for neighbors |
| `iterations` | 3 | `SymphonyQG`: refinement passes over all nodes, at least 2 |
| `alpha` | 1.2 | `DiskANN`: pruning slack, at least 1; a larger one keeps longer edges |
| `intermediate_degree` | 128 | `CAGRA`: neighbors per node before pruning to `degree`; at least `degree` and below the number of vectors |
| `threads` | 0 | CPU threads, 0 for all |

`CodebookParams` (`build_codebook`, or a load without a saved codebook)

| Field | Default | Description |
|---|---|---|
| `quantizer` | `RaBitQ` | `RaBitQ`, `TurboQuant`, `PQ` or `OPQ` (PQ after a learned rotation). Building `OPQ` needs LAPACK. |
| `bits` | 0 | 0 for auto; else RaBitQ 1, 2, 4, 6 or 8, TurboQuant 2, 4 or 6. `PQ` and `OPQ` need 4 or 8. |
| `subspaces` | 0 | `PQ` and `OPQ` need it: a multiple of 32 for 4 bits or 16 for 8 bits, at most the dimension. The search keeps a table of about 2<sup>bits</sup> × `subspaces` bytes in GPU shared memory; a table too large for the GPU fails with a message to use fewer subspaces. |
| `metric` | `L2` | `L2` or `InnerProduct` |

`CacheRankParams` (`build_cache_rank`, and `GpuLoadParams::cache.rank`)

| Field | Default | Description |
|---|---|---|
| `method` | `HopDegreePath` | `HopDegreePath` ranks reachable nodes first. `InDegree` ranks by decreasing in-degree. Lower node IDs break ties. |
| `hops` | 4 | `HopDegreePath`: nodes within this many hops of the entry point rank first, 1 to 8 |
| `in_degree` | 0 | `HopDegreePath`: nodes with at least this in-degree rank next, 0 for twice the graph degree |
| `path_steps` | 2 | In `HopDegreePath`, the length of the walks counted into each node, 1 to 8. Walks use the first half of each node’s neighbor list. |

`EdgeIndexParams` (`build_edge_index`)

| Field | Default | Description |
|---|---|---|
| `quantizer` | `RaBitQ` | `RaBitQ`, 1 bit per dimension of each edge, or `PQ`, 4 bits per 4 dimensions |
| `threads` | 0 | CPU threads, 0 for all |

`GpuLoadParams` (`GpuIndex::load`)

| Field | Default | Description |
|---|---|---|
| `dtype` | `Auto` | Raw storage for every shard. Choose `Float16`, `Float32` or `Uint8` to override the input type. |
| `devices` | empty list | An empty list selects all visible GPUs. Shard i runs on `devices[i % devices.size()]`. |
| `placement` | `InMemory` | `InMemory` or `OutOfCore`; a shard that does not fit in GPU memory loads out-of-core anyway |
| `cache.cache_gib` | `MAX_CACHE` | Positive size in GiB for cached raw vectors and adjacency lists. `MAX_CACHE` uses the memory left after codes, cache metadata and search buffers, keeping 512 MiB free. |
| `cache.miss` | `Direct` | `Direct` reads an uncached vector when its node is scored. `Delayed` uses the quantized estimate first and reads the vector and adjacency list when the node is expanded. `Delayed` requires `k ≤ 128` and at most 2³⁰ nodes per shard. |
| `cache.rank` | defaults above | the cache rank's rule; a saved rank must follow the same rule |
| `codebook` | defaults above | used only for a shard without a saved codebook |
| `theta_trace` | false | Print the theta planner’s choices at each search. |
| `cache_trace` | false | Print the cache size and, at each search, the cache counters. |

`GpuSearchParams` (`GpuIndex::search`)

| Field | Default | Description |
|---|---|---|
| `k` | 10 | results per query, 1 ≤ k ≤ beam |
| `beam` | 64 | beam size; a wider beam raises recall and search time |
| `warmup` | 0 | timing only: untimed launches before the timed ones |
| `repeat` | 1 | timing only: timed launches; the reported time is their median |

`CpuSearchParams` (`CpuIndex::search`) has `k`, `beam`, `warmup` and `repeat` as above, and `pruning`, `threshold` and `threads`; see the [CPU search guide](tools/CPU_SEARCH.md).

## 📦 Use fastGANN in your own project

With `fastGANN/` beside your project's `CMakeLists.txt`, include `<fastgann/fastgann.hpp>` in `main.cpp` and link `fastgann`:

```cmake
cmake_minimum_required(VERSION 3.24)
project(my_app LANGUAGES CXX)   # fastGANN enables CUDA; if you enable it too, set CMAKE_CUDA_ARCHITECTURES
add_subdirectory(fastGANN)
add_executable(my_app main.cpp)
target_link_libraries(my_app PRIVATE fastgann)
```

## 🚧 Experimental features

These features are under development right now:

- **Filtered search.** Search only the vectors whose attributes match a filter, including range-filtered and label-filtered search.
- **Declarative search.** Specify a target recall instead of a beam size, and fastGANN adjusts each search to meet it.
- **Efficient large K.** Return thousands of nearest neighbors per query instead of tens or hundreds, which needs a much wider beam and makes each search more costly.
- **Fast indexing.** Build graphs faster than existing construction methods, so large datasets are ready to search sooner.
- **Streaming updates.** Insert and delete vectors in an existing index while it serves queries, without rebuilding it from scratch.
- **Heterogeneous hardware.** Efficient hardware-aware (tensor core, AMX, etc.) search on various vendor CPUs, GPUs, and accelerators (TPU, DPU, etc.).
- **Out-of-distribution queries.** Search with queries from a different distribution than the indexed vectors, such as text queries over image embeddings.

## 📖 Citation

If you use fastGANN in your research, please cite our paper:

```bibtex
@misc{sun2026ultrafastgpugraphanns,
      title={Ultra-fast GPU Graph ANNS via Accuracy-Efficiency Co-design},
      author={ZeAi Sun and Xuhao Chen},
      year={2026},
      eprint={2612.03007},
      archivePrefix={arXiv},
      primaryClass={cs.DB},
      url={https://arxiv.org/abs/2612.03007},
}
```

<!--
```bibtex
@inproceedings{sun2026fastgann,
      title={Fast{GANN}: Marrying Quantization with Pruning for {GPU} {ANNS}},
      author={ZeAi Sun and jinxu Liu},
      booktitle={The 2nd Workshop on Vector Databases},
      year={2026},
      url={https://openreview.net/forum?id=FiMBPm5JxL},
}
```
-->
