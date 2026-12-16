// The product quantization functions DiskANN's in-memory index refers to but a plain graph build never calls. They
// replace DiskANN's src/pq.cpp, which needs Intel MKL.

#include <stdexcept>
#include <string>
#include <vector>

#include "pq.h"

namespace diskann {

namespace {
[[noreturn]] void unused() { throw std::logic_error("fastGANN builds DiskANN without product quantization"); }
}  // namespace

FixedChunkPQTable::FixedChunkPQTable() {}
FixedChunkPQTable::~FixedChunkPQTable() {}

void aggregate_coords(const std::vector<unsigned>&, const uint8_t*, const uint64_t, uint8_t*) { unused(); }
void aggregate_coords(const unsigned*, const uint64_t, const uint8_t*, const uint64_t, uint8_t*) { unused(); }
void pq_dist_lookup(const uint8_t*, const size_t, const size_t, const float*, std::vector<float>&) { unused(); }
void pq_dist_lookup(const uint8_t*, const size_t, const size_t, const float*, float*) { unused(); }

template <typename T>
void generate_quantized_data(const std::string&, const std::string&, const std::string&, const diskann::Metric,
                             const double, const size_t, const bool, const std::string&) {
    unused();
}
template void generate_quantized_data<float>(const std::string&, const std::string&, const std::string&,
                                             const diskann::Metric, const double, const size_t, const bool,
                                             const std::string&);
template void generate_quantized_data<int8_t>(const std::string&, const std::string&, const std::string&,
                                              const diskann::Metric, const double, const size_t, const bool,
                                              const std::string&);
template void generate_quantized_data<uint8_t>(const std::string&, const std::string&, const std::string&,
                                               const diskann::Metric, const double, const size_t, const bool,
                                               const std::string&);

}  // namespace diskann
