#pragma once
// Codebook construction (preprocessing/codebook/codebook.cpp), shared by build_codebook (api/build.cpp) and
// GpuIndex::load (api/index.cu).

#include <cstddef>
#include <vector>

#include "fastgann/fastgann.hpp"

namespace fastgann {

/**
 * @brief Resolve per-node codebook params for base vectors of this dimension: bits 0 becomes model_bits. Throws
 * std::invalid_argument on a per-edge layout, negative threads, unsupported bits or subspaces, missing PQ or OPQ
 * parameters, or a TurboQuant padded dimension below 128.
 */
CodebookParams resolve_codebook(CodebookParams params, size_t dim);

/** @brief Build the codebook of the base vectors as an image in the codebook file format (node_image). */
std::vector<char> codebook_image(const Vectors& vectors, const CodebookParams& params);

}  // namespace fastgann
