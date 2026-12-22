"""Search SIFT1M with the index files that build made, on the GPU or the CPU, and write the recall–QPS curve."""

import sys

import fastgann

import sift_files as sift


def main():
    out_of_core = sys.argv[1:] == ["out-of-core"]
    cpu = sys.argv[1:] == ["cpu"]
    if len(sys.argv) != 1 and not out_of_core and not cpu:
        print(f"Usage: {sys.argv[0]} [out-of-core | cpu]", file=sys.stderr)
        return 1

    queries = fastgann.read_vectors(sift.query_path)
    truth = fastgann.read_groundtruth(sift.truth_path)
    if cpu:
        print(f"Loading {sift.graph_path()} and {sift.codebook_path()} for the CPU search")
        index = fastgann.CpuIndex.load_node(sift.base(), sift.graph_path(), sift.codebook_path())
        params = fastgann.CpuSearchParams()
        params.threads = 0  # CPU threads, 0 for all
        return sweep(index, params, queries, truth)

    shard = fastgann.Shard(sift.base(), sift.graph_path(), sift.codebook_path())
    load_params = fastgann.GpuLoadParams()
    if out_of_core:
        shard.cache_rank = sift.cache_rank_path()
        load_params.placement = fastgann.Placement.OutOfCore  # keep raw vectors and lists in host memory
        load_params.cache.cache_gib = 4.0                     # GiB for the GPU cache, or fastgann.MAX_CACHE
        load_params.cache.miss = fastgann.CacheMiss.Direct    # read a cache miss when scoring the node
        load_params.cache.rank = sift.cache_rank_params()     # the rule the saved rank was built with

    print(f"Loading {shard.graph} and {shard.codebook}")
    index = fastgann.GpuIndex.load([shard], load_params)
    placement = "out-of-core" if index.placement() == fastgann.Placement.OutOfCore else "in memory"
    print(f"Placement: {placement}")
    return sweep(index, fastgann.GpuSearchParams(), queries, truth)


def sweep(index, params, queries, truth):
    """Search at each beam and write one CSV row per beam; a GpuIndex and a CpuIndex search the same way."""
    if queries.shape[1] != index.dim:
        raise RuntimeError("Query and base dimensions differ")
    k = 100  # results per query
    beams = [100, 128, 256, 384, 512, 640, 768, 896, 1024]
    try:
        csv = open(sift.csv_path, "w", encoding="utf-8")
    except OSError as error:
        raise RuntimeError(f"Cannot write {sift.csv_path}") from error
    with csv:
        csv.write("k,beam,recall,qps\n")
        for beam in beams:
            params.k = k         # results per query
            params.beam = beam   # beam size, at least k
            params.warmup = 2    # untimed searches first
            params.repeat = 3    # timed searches, with the median in stats.seconds
            ids, dists, stats = index.search(queries, params)
            recall = fastgann.recall(ids, truth)
            qps = len(queries) / stats.seconds
            print(f"beam {beam:4d}  recall {recall:.2f}%  {qps:.0f} QPS")
            csv.write(f"{k:d},{beam:d},{recall:.4f},{qps:.1f}\n")
    print(f"Wrote {sift.csv_path}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as error:
        print(f"search: {error}", file=sys.stderr)
        sys.exit(1)
