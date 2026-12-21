#pragma once
// QGEdgePQ: SymphonyQG with per-EDGE 4-bit PQ codes instead of per-edge 1-bit RaBitQ codes.
//
// Same graph and same search as QuantizedGraph (the beam is ranked by estimates; every expanded
// node's exact distance goes to the result pool). Only the neighbour codes change:
//   edge u->v stores a 4-bit PQ code of r = P(v - u) (P: the FHT rotation, padded_dim/4 subspaces of
//   4 dims, 16 centroids each, trained on a sample of edges) and one float e = 2 <P u, rhat>.
//   Then |q - v|^2 ~= |q - u|^2 + sum_m |(Pq)_m - c_m[k_m]|^2 - |Pq|^2 + e,
// with |q - u|^2 the exact distance of the node being expanded and the LUT built once per query.
// Codes use SymphonyQG's FastScan layout (4-bit code per 4 dims), so the same accumulate kernel is used.
// Code bytes per edge are the same as 1-bit RaBitQ (padded_dim/8); per-edge factors shrink from 3
// floats to 1.
//
// From cxh's cpu_search branch (65dbb8e, SymphonyQG-experiment patch 0002), kept to the build and save; the
// pq_edge scorer of cpu_search reads the saved file. Needs friend access to QuantizedGraph
// (third_party/symphonyqg-neighbors.patch).

#include <omp.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <random>
#include <vector>

#include "symqglib/common.hpp"
#include "symqglib/quantization/fastscan_impl.hpp"
#include "symqglib/utils/memory.hpp"
#include "symqglib/utils/rotator.hpp"
#include "symqglib/qg/qg.hpp"

namespace symqg {

class QGEdgePQ {
   public:
    static constexpr uint32_t kMagic = 0x51504745;  // "EGPQ"

    QGEdgePQ(size_t num, size_t degree, size_t dim)
        : num_points_(num)
        , degree_bound_(degree)
        , dimension_(dim)
        , padded_dim_(1 << ceil_log2(dim))
        , nsub_(padded_dim_ / 4)
        , rotator_(dim) {
        if (degree_bound_ % 32 != 0) {
            std::cerr << "QGEdgePQ: degree must be a multiple of 32\n";
            abort();
        }
        code_bytes_ = degree_bound_ * padded_dim_ / 8;  // 4 bits per 4 dims per edge
        row_bytes_ = round64(dimension_ * 4 + degree_bound_ * 4 + code_bytes_ + degree_bound_ * 4);
        rows_.assign(num_points_ * row_bytes_, 0);
        codebook_.assign(nsub_ * 16 * 4, 0.F);
    }

    [[nodiscard]] size_t index_bytes() const { return rows_.size() + codebook_.size() * 4; }

    void build_from(const QuantizedGraph& qg, int num_threads, size_t train_edges = 300000) {
        if (qg.num_vertices() != num_points_ || qg.degree_bound() != degree_bound_ ||
            qg.dimension() != dimension_) {
            std::cerr << "QGEdgePQ::build_from: shape mismatch\n";
            abort();
        }
        entry_point_ = qg.entry_point();
        // rotated vectors of all nodes (P is linear: P(v-u) = Pv - Pu)
        std::vector<float, memory::AlignedAllocator<float, 64>> R(num_points_ * padded_dim_);  // rotate() stores aligned
#pragma omp parallel for schedule(static) num_threads(num_threads)
        for (size_t i = 0; i < num_points_; ++i) {
            std::memcpy(vec_mut(i), qg.get_vector(i), dimension_ * 4);
            std::memcpy(nbr_mut(i), qg.get_neighbors(i), degree_bound_ * 4);
            rotator_.rotate(qg.get_vector(i), &R[i * padded_dim_]);
        }
        // k-means per 4-dim subspace on a sample of edge residuals
        std::mt19937_64 rng(7);
        std::vector<float> S(train_edges * padded_dim_);
        for (size_t t = 0; t < train_edges; ++t) {
            size_t u = rng() % num_points_;
            PID v = nbr(u)[rng() % degree_bound_];
            for (size_t d = 0; d < padded_dim_; ++d) {
                S[t * padded_dim_ + d] = R[v * padded_dim_ + d] - R[u * padded_dim_ + d];
            }
        }
#pragma omp parallel for schedule(dynamic, 1) num_threads(num_threads)
        for (size_t m = 0; m < nsub_; ++m) {
            float* C = &codebook_[m * 64];
            for (int k = 0; k < 16; ++k) {
                for (int t = 0; t < 4; ++t) C[k * 4 + t] = S[((k * 7919) % train_edges) * padded_dim_ + 4 * m + t];
            }
            std::vector<double> sum(64);
            std::vector<size_t> cnt(16);
            for (int it = 0; it < 25; ++it) {
                std::fill(sum.begin(), sum.end(), 0.0);
                std::fill(cnt.begin(), cnt.end(), 0);
                for (size_t s = 0; s < train_edges; ++s) {
                    const float* x = &S[s * padded_dim_ + 4 * m];
                    int bk = nearest(C, x);
                    ++cnt[bk];
                    for (int t = 0; t < 4; ++t) sum[bk * 4 + t] += x[t];
                }
                for (int k = 0; k < 16; ++k) {
                    if (cnt[k]) {
                        for (int t = 0; t < 4; ++t) C[k * 4 + t] = static_cast<float>(sum[k * 4 + t] / cnt[k]);
                    }
                }
            }
        }
        // encode every edge; pack per 32-edge batch in SymphonyQG's FastScan layout
#pragma omp parallel num_threads(num_threads)
        {
            std::vector<uint8_t> raw(32 * nsub_ / 2);
#pragma omp for schedule(dynamic, 256)
            for (size_t u = 0; u < num_points_; ++u) {
                const PID* nb = nbr(u);
                float* e = edge_const_mut(u);
                for (size_t b = 0; b < degree_bound_; b += 32) {
                    std::fill(raw.begin(), raw.end(), 0);
                    for (size_t j = 0; j < 32; ++j) {
                        const float* pu = &R[u * padded_dim_];
                        const float* pv = &R[nb[b + j] * padded_dim_];
                        double ec = 0;
                        for (size_t m = 0; m < nsub_; ++m) {
                            float x[4];
                            for (int t = 0; t < 4; ++t) x[t] = pv[4 * m + t] - pu[4 * m + t];
                            int k = nearest(&codebook_[m * 64], x);
                            for (int t = 0; t < 4; ++t) ec += double(pu[4 * m + t]) * codebook_[m * 64 + k * 4 + t];
                            uint8_t& byte = raw[j * (nsub_ / 2) + m / 2];
                            byte |= static_cast<uint8_t>((m & 1) ? (k << 4) : k);
                        }
                        e[b + j] = static_cast<float>(2.0 * ec);
                    }
                    pack_codes_helper(padded_dim_, raw.data(), 32, codes_mut(u) + (b / 32) * (32 * nsub_ / 2));
                }
            }
        }
    }

    void save_index(const char* filename) const {
        std::ofstream out(filename, std::ios::binary);
        uint64_t hdr[5] = {kMagic, num_points_, degree_bound_, dimension_, entry_point_};
        out.write(reinterpret_cast<const char*>(hdr), sizeof(hdr));
        out.write(reinterpret_cast<const char*>(codebook_.data()), static_cast<std::streamsize>(codebook_.size() * 4));
        out.write(reinterpret_cast<const char*>(rows_.data()), static_cast<std::streamsize>(rows_.size()));
        rotator_.save(out);
    }

   private:
    size_t num_points_, degree_bound_, dimension_, padded_dim_, nsub_;
    size_t code_bytes_ = 0, row_bytes_ = 0;
    PID entry_point_ = 0;
    // row: [vector dim floats][neighbour ids][packed PQ codes, degree/32 FastScan blocks][edge consts]
    std::vector<uint8_t, memory::AlignedAllocator<uint8_t, 64>> rows_;
    std::vector<float> codebook_;  // nsub x 16 x 4
    FHTRotator rotator_;

    static size_t round64(size_t x) { return (x + 63) & ~size_t(63); }
    static int nearest(const float* C, const float* x) {
        int bk = 0;
        float bd = FLT_MAX;
        for (int k = 0; k < 16; ++k) {
            float d = 0;
            for (int t = 0; t < 4; ++t) {
                float e = x[t] - C[k * 4 + t];
                d += e * e;
            }
            if (d < bd) {
                bd = d;
                bk = k;
            }
        }
        return bk;
    }
    uint8_t* row_mut(size_t i) { return &rows_[i * row_bytes_]; }
    [[nodiscard]] const uint8_t* row(size_t i) const { return &rows_[i * row_bytes_]; }
    float* vec_mut(size_t i) { return reinterpret_cast<float*>(row_mut(i)); }
    PID* nbr_mut(size_t i) { return reinterpret_cast<PID*>(row_mut(i) + dimension_ * 4); }
    uint8_t* codes_mut(size_t i) { return row_mut(i) + dimension_ * 4 + degree_bound_ * 4; }
    float* edge_const_mut(size_t i) { return reinterpret_cast<float*>(codes_mut(i) + code_bytes_); }
    [[nodiscard]] const PID* nbr(size_t i) const { return reinterpret_cast<const PID*>(row(i) + dimension_ * 4); }
};

}  // namespace symqg
