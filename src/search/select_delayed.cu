// The delayed-fetch search kernels, compiled on their own so the three fetch modes build in parallel.
#include "search/kernel_selection.cuh"

SearchKernel select_kernel_delayed(KernelKey& key) { return select_kernel<FETCH_DELAYED>(key); }
