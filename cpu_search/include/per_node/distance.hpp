#pragma once

#include <immintrin.h>

#include <cstddef>

namespace per_node {

// Squared L2 with RaBitQ-Library's summation order (euclidean_sqr in src/simd/space_float_kernels.hpp):
// four accumulators over 64-float blocks, then 16-float steps, then a masked tail. Results match it bit for bit.
inline float euclidean_sqr(const float* a, const float* b, size_t dim) {
#if !defined(__CUDACC__) && defined(__AVX512F__)
  auto step = [&](__m512 sum, size_t at) {
    const __m512 d = _mm512_sub_ps(_mm512_loadu_ps(a + at), _mm512_loadu_ps(b + at));
    return _mm512_fmadd_ps(d, d, sum);
  };
  __m512 s0 = _mm512_setzero_ps(), s1 = s0, s2 = s0, s3 = s0;
  size_t i = 0;
  for (; dim - i >= 64; i += 64) {
    s0 = step(s0, i);
    s1 = step(s1, i + 16);
    s2 = step(s2, i + 32);
    s3 = step(s3, i + 48);
  }
  __m512 sum = _mm512_add_ps(_mm512_add_ps(s0, s1), _mm512_add_ps(s2, s3));
  for (; dim - i >= 16; i += 16) sum = step(sum, i);
  if (i < dim) {
    const auto mask = static_cast<__mmask16>((1U << (dim - i)) - 1);
    const __m512 d = _mm512_sub_ps(_mm512_maskz_loadu_ps(mask, a + i), _mm512_maskz_loadu_ps(mask, b + i));
    sum = _mm512_fmadd_ps(d, d, sum);
  }
  return _mm512_reduce_add_ps(sum);
#else
  float sum = 0;
  for (size_t i = 0; i < dim; ++i) sum += (a[i] - b[i]) * (a[i] - b[i]);
  return sum;
#endif
}

}  // namespace per_node
