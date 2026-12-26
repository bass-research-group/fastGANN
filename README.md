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

Two graph builders need more. **Building DiskANN graphs** needs the Boost headers, and **building CAGRA graphs** needs `-DFASTGANN_CAGRA=ON`. Without them, everything else still builds and works, and converting either kind of graph needs neither. See the [graph guide](docs/graphs.md).

### Run the SIFT1M example

From the repository root, download the dataset.

```bash
cd examples
./download_sift.sh        # SIFT1M into examples/sift/
```

Run the C++ example after compiling.

```bash
../build/examples/build   # build the index in sift/index, or reuse its files
../build/examples/search  # search at 9 beam sizes and write sift/sift.csv
```

Run the Python example after installing the package.

```bash
python3 python/build.py
python3 python/search.py
```

Both programs take a [config file](#-configuration), `../configs/fastgann-gpu.config` by default. To search out-of-core, set `placement = "out_of_core"` in a copy of the GPU config and pass the copy to both. To search on the CPU, pass `../configs/fastgann-cpu.config` to the search. It reuses the GPU index, and runs fastest on a CPU with AVX-512 and VNNI. See the [CPU search guide](docs/cpu-search.md).

```bash
sed 's/^placement = .*/placement = "out_of_core"/' ../configs/fastgann-gpu.config > ooc.config
python3 python/build.py ooc.config
python3 python/search.py ooc.config
python3 python/search.py ../configs/fastgann-cpu.config
```

Optionally, plot recall against QPS and save the curve to `sift/sift.png`. This needs matplotlib.

```bash
python3 plot.py
```

## 🧭 The API

A basic search calls these five functions in order: read a config, build the index, load it, search it and report the results.

| Function | What it does |
|---|---|
| `load_params(path)` | Read a config file. `Params()` gives the defaults without one. |
| `build_index(base, dir, params)` | Build the graph and codes in a folder, reusing the files that still match. |
| `load(dir, params)` | Load the index on the GPU or the CPU, as `params.index.device` says. |
| `index.search(queries, params.search)` | Find the `k` nearest base vectors of each query. |
| `report(ids, stats, groundtruth)` | Print recall, search time and throughput. |

```python
import fastgann as fg

params = fg.load_params("configs/fastgann-gpu.config")
fg.build_index("examples/sift/sift_base.fvecs", "examples/sift/index", params)  # reuses the example's files

index = fg.load("examples/sift/index", params)
queries = fg.read_vectors("examples/sift/sift_query.fvecs")
params.search.warmup = 2  # untimed searches first, so the timing leaves out start-up
ids, dists, stats = index.search(queries, params.search)
fg.report(ids, stats, fg.read_groundtruth("examples/sift/sift_groundtruth.ivecs"))
```

With the GPU preset's settings, `report` prints the output like this; the times depend on the GPU:

```text
Queries       10000
Top-k         10
Beam          64
Recall@10     98.23%
Search time   5.578 ms, 1792910 QPS
End to end    6.095 ms, 1640632 QPS (with copies and merge)
```

Run it from the repository root. It reuses the index that the SIFT1M example built in `examples/sift/index`. The index folder records where the base file is, and `load` reads the vectors from there, so keep that file in place.

In C++, include `<fastgann/fastgann.hpp>` and call the same functions in the `fastgann` namespace. `index.search` writes the results into `ids` and `dists` arrays you allocate; [examples/cpp](examples/cpp) shows the whole workflow. The [API reference](docs/api.md) covers the rest: building or loading each file on its own, other graph builders and quantizers, and searching several GPUs.

### Choose the raw vector precision

The GPU search keeps the base vectors in the type of the base file, such as FP32 for `.fvecs`. To store FP32 vectors as FP16 instead, which halves their memory, set `dtype` before you load the index, and `load` converts them for you:

```python
params.index.dtype = fg.DataType.Float16  # or dtype = "float16" in [index]
index = fg.load("examples/sift/index", params)
```

The index folder stays the same, so nothing is rebuilt. Queries and distances stay FP32. FP16 rounding can lower recall slightly.

## 🔧 Configuration

[configs/](configs) holds the default and recommended configurations.

| File | Searches |
|---|---|
| `fastgann-gpu.config` | on the GPU. It lists every GPU field with its default. With `placement = "out_of_core"`, the raw vectors and graph stay in host memory behind a GPU cache. |
| `fastgann-cpu.config` | on the CPU, with one RaBitQ code per vector |

Read one with `load_params`. To change a setting, edit it in a copy of the file, or change the field in code after loading. Fields the file leaves out keep their defaults.

```python
params = fg.load_params("configs/fastgann-gpu.config")
params.search.k = 10                               # results per query, at most beam
params.search.beam = 64                            # wider: higher recall, slower search
params.index.device = fg.Device.GPU                # or CPU
params.index.placement = fg.Placement.InMemory     # or OutOfCore; an index too big for GPU memory goes out-of-core anyway
params.index.dtype = fg.DataType.Auto              # the base file's type, or Float16 (half the memory of FP32 input)
params.codebook.quantizer = fg.Quantizer.RaBitQ    # bits from the dimension; or TurboQuant (over 64 dimensions),
                                                   # PQ or OPQ (set bits and subspaces)
params.graph.builder = fg.GraphBuilder.SymphonyQG  # or DiskANN, CAGRA
```

The [parameter reference](docs/parameters.md) provides more details about every field and the config file format.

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
