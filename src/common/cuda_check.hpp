#pragma once
// The CUDA runtime error check of the library, tools and tests: a failed call throws, so a caller of the public API
// can catch it instead of the process exiting; and the owned device arrays that free themselves when it does.

#include <cstddef>
#include <memory>
#include <stdexcept>
#include <string>

#include <cuda_runtime_api.h>

/**
 * @brief Throw std::runtime_error naming `what` and the CUDA error when err is not cudaSuccess. The runtime's last
 * error is cleared first, so a later cudaGetLastError check does not report a failure already thrown here.
 */
inline void cuda_check(cudaError_t err, const char* what) {
    if (err == cudaSuccess) return;
    cudaGetLastError();
    throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(err));
}

/** @brief Check a CUDA runtime call; the error names the call as written. */
#define CUDA_CHECK(call) cuda_check((call), #call)

/** @brief Deleter of DeviceArray: cudaFree, whose error is ignored, as a destructor cannot throw. */
struct CudaFree {
    void operator()(void* p) const noexcept { cudaFree(p); }
};

/** @brief Device memory from cudaMalloc, freed when the owner goes out of scope, a throw included. */
template <typename T>
using DeviceArray = std::unique_ptr<T[], CudaFree>;

/** @brief cudaMalloc of `bytes` as an owned array of T; throws naming `what` on failure. */
template <typename T>
DeviceArray<T> device_array(size_t bytes, const char* what) {
    void* p = nullptr;
    cuda_check(cudaMalloc(&p, bytes), what);
    return DeviceArray<T>(static_cast<T*>(p));
}
