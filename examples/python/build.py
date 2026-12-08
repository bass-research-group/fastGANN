"""Build each index file named in sift_files.py, or reuse it if it exists."""

import sys
from pathlib import Path
from time import perf_counter

import fastgann

import sift_files as sift


def build_or_reuse(path, build):
    """Run build(path) unless path exists; print which, and how long a build took."""
    if Path(path).exists():
        print(f"Reusing {path}")
        return
    start = perf_counter()
    build(path)
    print(f"Built {path} in {perf_counter() - start:.3f} s")


def main():
    out_of_core = sys.argv[1:] == ["out-of-core"]
    if len(sys.argv) != 1 and not out_of_core:
        print(f"Usage: {sys.argv[0]} [out-of-core]", file=sys.stderr)
        return 1

    base = sift.base()
    build_or_reuse(sift.graph_path(), lambda path: fastgann.build_graph(base, path, sift.graph_params()))
    build_or_reuse(sift.codebook_path(), lambda path: fastgann.build_codebook(base, path, sift.codebook_params()))
    if out_of_core:  # the order in which an out-of-core search caches nodes on the GPU
        build_or_reuse(sift.cache_rank_path(),
                       lambda path: fastgann.build_cache_rank(base, sift.graph_path(), path, sift.cache_rank_params()))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as error:
        print(f"build: {error}", file=sys.stderr)
        sys.exit(1)
