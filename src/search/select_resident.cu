// The resident-fetch search kernels, compiled on their own so the three fetch modes build in parallel.
#include "search/kernel_selection.cuh"

SearchKernel select_kernel_resident(KernelKey& key) { return select_kernel<FETCH_RESIDENT>(key); }
