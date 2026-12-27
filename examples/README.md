# fastGANN examples

Run the SIFT1M examples from this directory (`cd examples`). Both languages share the files in `sift/`: the base vectors (`sift/sift_base.fvecs`), queries (`sift/sift_query.fvecs`), ground truth (`sift/sift_groundtruth.ivecs`) and the index folder `sift/index`.

### 0. Compile fastGANN

Run this step from the repository root and the remaining steps from `examples/`. Build the C++ examples, install the Python package, or do both. The first build compiles the kernels for the detected GPU and takes about 20 minutes.

For C++, build the library and the example programs into `build/`:

```bash
cmake -B build
cmake --build build -j8
```

For Python, install the `fastgann` package into a virtual environment, or into an existing Python environment; activate it again in each new terminal:

```bash
python3 -m venv ~/.venvs/fastgann
. ~/.venvs/fastgann/bin/activate
pip install .
pip install matplotlib    # only for plot.py in step 5
```

Then go to the examples:

```bash
cd examples
```

### 1. Download SIFT1M (`download_sift.sh`)

```bash
./download_sift.sh
```

The script reports whether it extracted SIFT1M into `sift/` or reused the existing `sift/sift_base.fvecs`. Each `.fvecs` row stores an `int32` dimension followed by `float32` values. Each `.ivecs` row stores an `int32` count followed by `uint32` neighbor IDs. Recall@k needs at least `k` ground-truth IDs per query.

### 2. Pick a config

Each program takes a config file from [configs/](../configs), `../configs/fastgann-gpu.config` by default. That file lists every GPU setting with its default, and the [parameter reference](../docs/parameters.md) describes each one. To change a setting, copy a preset and edit the copy, then pass its path to both programs.

| Config | Searches |
|---|---|
| `fastgann-gpu.config` | on the GPU: in GPU memory, or with `placement = "out_of_core"` the raw vectors and graph in host memory behind a GPU cache |
| `fastgann-cpu.config` | on the CPU, with the same graph and codebook |

With `bits = 0` in `[codebook]`, RaBitQ picks the bits from the dimension: 4 below 207 dimensions, 2 below 827, else 1. SIFT1M gets 4. TurboQuant takes 4. `"pq"` and `"opq"` have no automatic choice: set both `bits` and `subspaces`, for example 8 and 32 for SIFT1M.

To search a graph built elsewhere, convert it as the [graph guide](../docs/graphs.md) shows, then load it with `load_from_files` (see the [API reference](../docs/api.md)).

### 3. Build the index

Run [`cpp/build.cpp`](cpp/build.cpp) or [`python/build.py`](python/build.py).

```bash
../build/examples/build             # C++
python3 python/build.py             # Python
```

For out-of-core search, set `placement = "out_of_core"` in a copy of the GPU config and build with the copy. The build then adds a cache rank, which picks the nodes whose raw vectors and adjacency lists go into the GPU cache first.

```bash
sed 's/^placement = .*/placement = "out_of_core"/' ../configs/fastgann-gpu.config > ooc.config
../build/examples/build ooc.config  # C++
python3 python/build.py ooc.config  # Python
```

`build_index` writes the folder `sift/index`: the `graph`, the `codebook`, the `cache_rank` for out-of-core search, and `index.toml`, which records the settings of each file. Both languages share it. The program prints each file it builds or reuses. A file is reused when its settings in `index.toml` still match the config, so after you change a setting, only the files it affects are rebuilt. A new graph also rebuilds the cache rank.

### 4. Search the index

Run [`cpp/search.cpp`](cpp/search.cpp) or [`python/search.py`](python/search.py) with the config you built with.

```bash
../build/examples/search             # C++
python3 python/search.py             # Python
```

For out-of-core search:

```bash
../build/examples/search ooc.config  # C++
python3 python/search.py ooc.config  # Python
```

By default the cache fills the free GPU memory, cache misses are read directly from host memory and the saved cache rank is used. An index that exceeds available GPU memory loads out-of-core even with `placement = "in_memory"`.

To search on CPU cores instead of the GPU:

```bash
../build/examples/search ../configs/fastgann-cpu.config  # C++
python3 python/search.py ../configs/fastgann-cpu.config  # Python
```

The CPU search reuses the index in `sift/index` and runs with all CPU threads. It runs fastest on a CPU with AVX-512 BW and VNNI, and needs an L2 RaBitQ codebook with 1, 2 or 4 bits whose code fills whole 64-byte lines. For SIFT1M's 128 dimensions, only 4 bits fit, which is the default. See the [CPU search guide](../docs/cpu-search.md) for per-edge codes and pruning.

The program searches at 9 beam sizes with `k` = 100. It sets `k`, `beam`, `warmup` and `repeat` itself, so it ignores those four fields of the config's `[search]` table. For each beam, `report` prints the number of queries, `k`, the beam, the recall, the search time and the throughput; on the GPU it also prints the end-to-end time, with copies and merging. Each run writes `sift/sift.csv` with the columns `k,beam,recall,qps`.

All queries go to the GPU, or to the CPU threads, as one batch. `ids` and `dists` hold each query's `k` results, nearest first. The codebook sets the metric. With `inner_product`, distances come back negated so smaller values mean nearer neighbors for both metrics. `build_index` takes the base type from the file: `.fvecs` for FP32, `.hvecs` for FP16 or `.bvecs` for UINT8. Queries are floats in all cases, and `read_vectors` converts `.bvecs` queries to floats.

In Python, pass queries as a two-dimensional C-contiguous `float32` array with one column per dimension. `index.search` returns `(ids, dists, stats)`. The two result arrays have shape `(nq, k)`, with `uint32` IDs and `float32` distances. A wrong input dtype or shape raises `ValueError`.

### 5. Plot recall against QPS, optional (`plot.py`)

```bash
python3 plot.py
```

With Matplotlib installed, the script reads the latest `sift/sift.csv`, plots QPS on a log scale, and prints `Wrote sift/sift.png`.
