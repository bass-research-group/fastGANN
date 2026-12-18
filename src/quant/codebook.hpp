#pragma once
// Codebook construction (quant/codebook.cpp), shared by build_codebook (api/build.cpp) and Index::load (api/index.cu).

#include <cstddef>
#include <vector>

#include "fastgann/fastgann.hpp"

namespace fastgann {

/**
 * @brief Resolve codebook params for base vectors of this dimension: bits 0 becomes model_bits. Throws
 * std::invalid_argument on bits or subspaces the quantizer does not take, PQ without bits and subspaces, TurboQuant with
 * inner product, or TurboQuant below a padded dimension of 128.
 */
CodebookParams resolve_codebook(CodebookParams params, size_t dim);

/** @brief Build the codebook of the base vectors as an image in the codebook file format (node_image). */
std::vector<char> codebook_image(const Vectors& vectors, const CodebookParams& params);

}  // namespace fastgann
