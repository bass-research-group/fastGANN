"""Build the SIFT1M index in sift/index with a config file, reusing the files that still match it."""

import sys

import fastgann


def main():
    if len(sys.argv) > 2:
        print(f"Usage: {sys.argv[0]} [config]", file=sys.stderr)
        return 1
    config = sys.argv[1] if len(sys.argv) == 2 else "../configs/fastgann-gpu.config"
    fastgann.set_log_level(fastgann.LogLevel.info)  # print each file built or reused
    params = fastgann.load_params(config)
    fastgann.build_index("sift/sift_base.fvecs", "sift/index", params)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as error:
        print(f"build: {error}", file=sys.stderr)
        sys.exit(1)
