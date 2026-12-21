#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p build
cxx=${CXX:-g++-12}
flags=(-std=c++20 -march=native -fopenmp -pthread -Wall -Iinclude -I../src -I../include)
# Preserve the scorers' floating-point settings. Link without fast-math startup flags.
"$cxx" "${flags[@]}" -Ofast -c edge_search.cpp -o build/edge_search.o
"$cxx" "${flags[@]}" -Ofast -c pq_search.cpp -o build/pq_search.o
"$cxx" "${flags[@]}" -O3 cpu_search.cpp build/edge_search.o build/pq_search.o -o build/cpu_search
