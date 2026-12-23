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

How fastGANN compares with other GPU ANNS methods (fastGANN's speedup over each, at 95% recall@100, default graph degree = 32):

| Method | Search speed (our speedup) | Scale beyond one GPU | Tuning | Graphs and quantizers |
|---|---|---|---|---|
| [CAGRA (cuVS)](https://github.com/NVIDIA/cuvs) | **6.5×** on L40S, 4.4× on H200 (geomean) | Multi-GPU; no out-of-core: OOM on T2I-1B, 4×H200 | Kernel and team size auto-chosen | Own graph (kNN + rank based pruning); fp32/VPQ |
| [PathWeaver](https://github.com/AIS-SNU/PathWeaver) | **5.2×** on L40S, 5.5× on H200 | Multi-GPU; no out-of-core; per-edge codes inflate index: OOM on SIFT100M, 1×40GB A100 | Best prune ratio and cool-down need a per-dataset sweep | CAGRA graph + per-edge sign vector (1 bit/dim) |
| [Jasper](https://github.com/saltsystemslab/Jasper) | **4.6×** on L40S, 11.0× on H200 | Single GPU, in-memory | Bits/dim set by hand (default 4) | Own Vamana graph with batch updates; fp16 + optional per-node RaBitQ |
| [IVF-RaBitQ](https://github.com/Stardust-SJF/cuvs_rabitq) | **12.8×** on L40S, 23.7× on H200 | Single GPU, in-memory | Bits/dim set by hand (default 8) | IVF, no graph; extended RaBitQ, no exact rerank |
| [GustANN](https://github.com/thustorage/GustANN) | **1.7×** at 1B on one H200; **3.2–9.2×** at 100M | Single GPU, out-of-core (on DRAM or SSD); no inner product | I/O knobs (B, T, C) set by hand; per-backend presets | Vamana graph; PQ codes |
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

fastGANN needs the CUDA toolkit, an NVIDIA GPU of compute capability 8.0 or newer, a CPU with AVX2 and FMA, and the `patch` program. To build on a machine without that GPU, add `-DCMAKE_CUDA_ARCHITECTURES=<cc>`, such as 90. The first build compiles the kernels for the detected GPU and takes about 20 minutes.

Some parts need extra libraries. Without them, everything else still builds and works.

- **OPQ codebooks** need LAPACK and BLAS, such as `libopenblas-dev` on Ubuntu. CMake finds them on its own. Without them, you can't build OPQ codebooks, but you can still search ones built elsewhere. To use Intel MKL instead, add `-DBLA_VENDOR=Intel10_64lp_seq` to CMake, or `-C cmake.define.BLA_VENDOR=Intel10_64lp_seq` to pip.
- **Building DiskANN graphs** needs the Boost headers, and **building CAGRA graphs** needs `-DFASTGANN_CAGRA=ON`. Converting either kind needs neither. See the [graph guide](docs/graphs.md).

### Run the SIFT1M example

From the repository root, download the dataset.

```bash
cd examples
./download_sift.sh        # SIFT1M into examples/sift/
```

Run the C++ example after compiling.

```bash
../build/examples/build   # build or reuse the graph and codebook; add out-of-core to build the cache rank too
../build/examples/search  # search at 9 beam sizes and write sift/sift.csv (add out-of-core after building with out-of-core)
```

Run the Python example after installing the package.

```bash
python3 python/build.py
python3 python/search.py
```

To search on the CPU instead, add `cpu` to either search command. It uses the same graph and codebook, and runs fastest on a CPU with AVX-512 and VNNI. See the [CPU search guide](docs/cpu-search.md).

```bash
../build/examples/search cpu   # C++
python3 python/search.py cpu   # Python
```

Optionally, plot recall against QPS and save the curve to `sift/sift.png`. This needs matplotlib.

```bash
python3 plot.py
```

## 🧭 The API

Every search needs base vectors, a graph and quantized codes. The codes come from a codebook, or from an edge index for the CPU search with per-edge codes.

| Search on | Build once | Load and search |
|---|---|---|
| GPU | `build_graph`, `build_codebook` (optional) | `GpuIndex::load`, `index.search` |
| CPU, per-node codes | `build_graph`, `build_codebook` | `CpuIndex::load_node`, `index.search` |
| CPU, per-edge codes | `build_graph`, `build_edge_index` | `CpuIndex::load_edge`, `index.search` |

`build_graph` uses SymphonyQG's or DiskANN's builder on the CPU, or cuVS's CAGRA on the GPU. `convert_graph` reads a DiskANN or CAGRA graph you already have. See the [graph guide](docs/graphs.md). The CPU search with per-node codes takes RaBitQ codebooks for L2 with 1, 2 or 4 bits; see the [CPU search guide](docs/cpu-search.md).

The GPU load can build the codebook for you: pass an empty codebook path. An out-of-core shard also needs a cache rank, which picks the nodes its GPU cache holds ([guide](docs/cache-rank.md)). The load builds it too when you pass none. To skip that work on later loads, save them with `build_codebook` and `build_cache_rank`. Pass the codebook path to the load. Pass the cache rank in `Shard::cache_rank`, and load the list of shards.

To measure recall, read the queries and ground truth with `read_vectors` and `read_groundtruth`, and call `recall`.

A fixed-degree graph file starts with a `uint32` node count and a `uint32` degree, followed by node count × degree `uint32` neighbor IDs, with `0xFFFFFFFF` filling the rows of nodes with fewer neighbors. Keep the graph, base vectors and codebook in the same node order.

### Choose the raw vector precision

By default, the index keeps the input dtype. For a smaller index, load an existing FP32 dataset into FP16 storage.

```python
import fastgann as fg

base = fg.Vectors("base.fvecs")
params = fg.GpuLoadParams(dtype=fg.DataType.Float16)
index = fg.GpuIndex.load(base, "base.graph", "base.codebook", params)
```

The C++ equivalent is `params.dtype = fastgann::DataType::Float16`. Conversion runs once at load time, one row at a time. The graph, codebook and cache rank can be reused. Unsaved codebooks and the graph entry point use the original values. Queries, distance accumulation and returned distances stay FP32. FP16 halves the raw vector payload, but rounding can change traversal and recall. Use FP32 when small score differences matter.

`Vectors.type` describes the source. File paths infer `.fvecs` (FP32), `.hvecs` (IEEE binary16) and `.bvecs` (UINT8). Each row starts with an int32 dimension followed by that many elements. Python also accepts C-contiguous two-dimensional NumPy arrays of these types. For C++ pointers set `Vectors::type` to match the actual buffer. Its default, `Auto`, means FP32 for a pointer. All shards must share the input type.

FP32 to FP16 conversion requires finite values in [−65504, 65504]. Conversion to UINT8 requires integer values in [0, 255]. UINT8 values are exact in either floating-point format. For conversion details, enable info logging with `fg.set_log_level(fg.LogLevel.info)`.

## 🔧 Parameters

Every parameter has a default that works, except the PQ and OPQ settings below. The GPU search also adjusts itself while it runs. The one you choose is `beam`: a wider beam gives higher recall and a slower search. `k` sets how many results each query returns, up to `beam`.

A few options change what you build:

- **Graph builder.** `build_graph` uses SymphonyQG by default. It also takes DiskANN or CAGRA.
- **Quantizer.** RaBitQ is the default, and it picks its bits from the dimension. TurboQuant needs no settings either, but it needs more than 64 dimensions. PQ and OPQ need `bits` and `subspaces`.
- **Raw vector precision.** The index keeps the input type. FP16 storage halves the raw vectors; see above.
- **Placement.** A shard loads into GPU memory. When it does not fit, it loads out-of-core on its own. Out-of-core search needs a dimension that is a multiple of 4.

[fastgann.config](fastgann.config) lists the default configuration, which is also the recommended one. Every field is described in the [parameter reference](docs/parameters.md).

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
