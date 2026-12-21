# Parallel SymphonyQG search

Build with CXX=g++ bash cpu_search/build.sh on an AVX-512 CPU. Use the existing ScaleANN beam, packed queue, per-worker hash filter and query buffers with a 1-bit SymphonyQG index.

    cpu_search/build/bench_symqg -qg symqg.index -query query.fvecs -gt gt.ivecs -degree 32 -k 100 -beam 150 -threads 32
