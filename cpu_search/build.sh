#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p build
cxx=${CXX:-g++-12}
flags=(-std=c++20 -march=native -fopenmp -pthread -Wall -Iinclude -I../src -I../include)
# Preserve the scorers' floating-point settings. Link without fast-math startup flags.
"$cxx" "${flags[@]}" -Ofast -c include/scorers/rabitq_edge.cpp -o build/rabitq_edge.o
"$cxx" "${flags[@]}" -Ofast -c include/scorers/pq_edge.cpp -o build/pq_edge.o
"$cxx" "${flags[@]}" -O3 -c include/scorers/rabitq_node.cpp -o build/rabitq_node.o
"$cxx" "${flags[@]}" -O3 cpu_search.cpp build/{rabitq_edge,pq_edge,rabitq_node}.o -o build/cpu_search
