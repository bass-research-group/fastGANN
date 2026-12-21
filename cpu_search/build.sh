#!/bin/bash
set -euo pipefail
H=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$H/build"
${CXX:-g++-12} -std=c++17 -Ofast -march=native -fopenmp -pthread -I"$H/../src" -o "$H/build/bench_symqg" "$H/symqg_parallel.cpp"
