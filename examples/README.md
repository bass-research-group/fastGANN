# fastGANN examples

Run the SIFT1M examples from this directory (`cd examples`). Both languages share and reuse the files in `sift/`, including the base vectors (`sift/sift_base.fvecs`), queries (`sift/sift_query.fvecs`), ground truth (`sift/sift_groundtruth.ivecs`) and generated index files.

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

### 2. Set the parameters and file names

[`cpp/sift_files.hpp`](cpp/sift_files.hpp) and [`python/sift_files.py`](python/sift_files.py) set the parameters and derive the names of the shared index files.

```cpp
inline fastgann::Vectors base() {
    fastgann::Vectors base;
    base.path = base_path;
    base.type = fastgann::DataType::Float32;  // Float32 for .fvecs, Uint8 for .bvecs
    return base;
}

inline fastgann::GraphParams graph_params() {
    fastgann::GraphParams params;
    params.degree = 32;     // out-degree of each node, a multiple of 32
    params.ef = 400;        // candidates kept per node during graph construction
    params.iterations = 3;  // refinement passes over all nodes, at least 2
    params.threads = 0;     // CPU threads, 0 for all
    return params;
}

inline fastgann::CodebookParams codebook_params() {
    fastgann::CodebookParams params;
    params.quantizer = fastgann::Quantizer::RaBitQ;  // RaBitQ, TurboQuant, PQ or OPQ
    params.bits = 0;        // 0 for auto, or RaBitQ 1, 2, 4, 6 or 8; TurboQuant 2, 4 or 6; PQ and OPQ 4 or 8, required
    params.subspaces = 0;   // PQ and OPQ, required: a multiple of 32 (4 bits) or 16 (8 bits), at most the dimension
    params.metric = fastgann::Metric::L2;            // L2 or InnerProduct
    return params;
}

inline fastgann::CacheRankParams cache_rank_params() {
    fastgann::CacheRankParams params;
    params.method = fastgann::CacheRankMethod::HopDegreePath;  // HopDegreePath or InDegree
    params.hops = 4;        // nodes within this many hops of the entry rank first
    params.in_degree = 0;   // minimum in-degree that ranks next, 0 for twice the graph degree
    params.path_steps = 2;  // length of the walks counted into each node
    return params;
}
```

[`python/sift_files.py`](python/sift_files.py) sets the same values under the same names described in the [parameter reference](../docs/parameters.md).

To reuse a graph built elsewhere, put it at `sift/sift.deg32.graph`. The file starts with a `uint32` node count and `uint32` degree, followed by node count × degree `uint32` neighbor IDs. Refer to [Building and converting graphs](../docs/graphs.md) on how to build and convert DiskANN and CAGRA graphs.

With `bits = 0`, RaBitQ picks the bits from the dimension: 4 below 207 dimensions, 2 below 827, else 1. SIFT1M gets 4. TurboQuant takes 4. `PQ` and `OPQ` have no automatic choice: set both `bits` and `subspaces`, for example 8 and 32 for SIFT1M. To build a codebook on every GPU load, leave `shard.codebook` empty in step 4 (in Python, pass `""`) and set `load_params.codebook` to your `CodebookParams`. The CPU search always needs the saved codebook.

The rank determines which nodes' raw vectors and adjacency lists go into the GPU cache first. The rest stay in host memory. Only an out-of-core search uses it.

### 3. Build or reuse the index files

Run [`cpp/build.cpp`](cpp/build.cpp) or [`python/build.py`](python/build.py).

```bash
../build/examples/build             # C++
python3 python/build.py             # Python
```

For out-of-core search, also build the cache rank.

```bash
../build/examples/build out-of-core  # C++
python3 python/build.py out-of-core  # Python
```

For each file, the program prints its path and build time, or that it reused it. A file is reused whenever its path exists, and the names record only some settings, such as the degree and the bits. After changing `ef` or `iterations`, delete the graph and its cache rank so both are rebuilt. An old rank can still pass the checks at the first search, because the graph's size and degree are unchanged. After changing only the cache rank parameters, delete just the cache rank.

### 4. Search the index

Run [`cpp/search.cpp`](cpp/search.cpp) or [`python/search.py`](python/search.py).

```bash
../build/examples/search             # C++
python3 python/search.py             # Python
```

Use the out-of-core search command after building the cache rank in step 3.

```bash
../build/examples/search out-of-core  # C++
python3 python/search.py out-of-core  # Python
```

The out-of-core example requests a 4 GiB GPU cache, reads cache misses directly from host memory and uses the saved cache rank from step 3. A shard that exceeds available GPU memory loads out-of-core even when placement is set to `InMemory`. An out-of-core load builds a cache rank if `shard.cache_rank` is empty.

Use the CPU search command to search on CPU cores instead of the GPU.

```bash
../build/examples/search cpu  # C++
python3 python/search.py cpu  # Python
```

The CPU example loads the same graph and codebook into a `CpuIndex` and searches with all CPU threads. It runs fastest on a CPU with AVX-512 BW and VNNI, and needs an L2 RaBitQ codebook with 1, 2 or 4 bits whose code fills whole 64-byte lines. For SIFT1M's 128 dimensions, only 4 bits fit, which is the default. See the [CPU search guide](../docs/cpu-search.md) for per-edge codes and pruning.

The program prints the files it loads, the actual placement (GPU only) and one line per beam, such as `beam  100  recall 95.24%  1059672 QPS`. Each run writes `sift/sift.csv` with the columns `k,beam,recall,qps`.

All queries go to the GPU, or to the CPU threads, as one batch. `ids` and `dists` hold each query's `k` results, nearest first. The codebook sets the metric. With `InnerProduct`, distances come back negated so smaller values mean nearer neighbors for both metrics. Use `Float32` for a `.fvecs` base, `Float16` for a `.hvecs` base or `Uint8` for a `.bvecs` base. Queries are floats in both cases, and `read_vectors` converts `.bvecs` queries to floats. Keep the base vectors, graph and codebook in the same node order.

In Python, `fastgann.Vectors(data=array)` takes the base type and dimensions from a two-dimensional C-contiguous NumPy array of `float32`, `float16` or `uint8`. Pass queries as a two-dimensional C-contiguous `float32` array with one column per dimension. `index.search` returns `(ids, dists, stats)`. The two result arrays have shape `(nq, k)`, with `uint32` IDs and `float32` distances. A wrong input dtype or shape raises `ValueError`.

### 5. Plot recall against QPS, optional (`plot.py`)

```bash
python3 plot.py
```

With Matplotlib installed, the script reads the latest `sift/sift.csv`, plots QPS on a log scale, and prints `Wrote sift/sift.png`.
