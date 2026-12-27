"""Search the SIFT1M index in sift/index with a config file, and write the recall–QPS curve to sift/sift.csv."""

import sys

import fastgann


def main():
    if len(sys.argv) > 2:
        print(f"Usage: {sys.argv[0]} [config]", file=sys.stderr)
        return 1
    config = sys.argv[1] if len(sys.argv) == 2 else "../configs/fastgann-gpu.config"
    params = fastgann.load_params(config)
    index = fastgann.load("sift/index", params)
    queries = fastgann.read_vectors("sift/sift_query.fvecs")
    truth = fastgann.read_groundtruth("sift/sift_groundtruth.ivecs")

    with open("sift/sift.csv", "w", encoding="utf-8") as csv:
        csv.write("k,beam,recall,qps\n")
        for beam in [100, 128, 256, 384, 512, 640, 768, 896, 1024]:
            params.search.k = 100     # results per query
            params.search.beam = beam  # a wider beam gives higher recall and a slower search
            params.search.warmup = 2   # untimed searches first
            params.search.repeat = 3   # timed searches; the report gives their median
            ids, dists, stats = index.search(queries, params.search)
            print()  # report prints the beam
            result = fastgann.report(ids, stats, truth)
            csv.write(f"{params.search.k},{beam},{result['recall']:.4f},{result['qps']:.1f}\n")
    print("\nWrote sift/sift.csv")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as error:
        print(f"search: {error}", file=sys.stderr)
        sys.exit(1)
