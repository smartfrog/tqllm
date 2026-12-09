#pragma once

#include "fitq.hpp"
#include "fitq_codes.cuh"

namespace tqllm::fitq {

__device__ __forceinline__ const uint8_t * in_signs(const FitqSlot & h) {
    return reinterpret_cast<const uint8_t *>(&h + 1);
}

__device__ __forceinline__ const uint8_t * out_signs(const FitqSlot & h) {
    return in_signs(h) + h.sign_bytes + h.row_scale_bytes;
}

__device__ __forceinline__ float signed_value(float x, const uint8_t * bits, int i) {
    return (bits[i / 8] >> (i % 8)) & 1 ? -x : x;
}

// Plain8 slices advance the weight and scale pointers; the sign table is
// still indexed in the original matrix's rows.
__device__ __forceinline__ int output_sign_row(const Mat & m, const FitqSlot & h, int row) {
    const auto * scales = in_signs(h) + h.sign_bytes;
    return row + int((static_cast<const uint8_t *>(m.aux) - scales) / sizeof(__half));
}

// Each CTA owns complete rotation blocks. A butterfly writer owns both ends.
__device__ inline void fwht(float * data, int count, int block) {
    for (int step = 1; step < block; step *= 2) {
        for (int pair = threadIdx.x; pair < count / 2; pair += blockDim.x) {
            const int a = (pair / step) * 2 * step + pair % step;
            const float x = data[a], y = data[a + step];
            data[a] = __fadd_rn(x, y);
            data[a + step] = __fsub_rn(x, y);
        }
        __syncthreads();
    }
}

template<int Code>
__device__ __forceinline__ uint32_t weight4(const Mat & m, int row, int col) {
    const auto * w = static_cast<const uint32_t *>(m.p);
    if constexpr (Code == 7) {
        return w[(size_t(row) * m.cols + col) / 4];
    } else {
        const auto tile = size_t(col / 16) * (m.rows / 16) + row / 16;
        return decode4<Code, 256>(w + tile * tile_words<Code>, 4 * (row % 16) + (col % 16) / 4);
    }
}

template<int Code>
__device__ __forceinline__ uint32_t signed_weight4(const Mat & m, int row, int col) {
    if constexpr (Code == 7) {
        if (row >= m.rows) return 0;
    }
    return col < m.cols ? weight4<Code>(m, row, col) ^ 0x80808080u : 0;
}

__device__ inline float scaled_dot(const FitqSlot & h, int acc, int total, float step, float row_scale) {
    if (h.code == 7) return __fmul_rn(__fmul_rn(float(acc), step), row_scale);
    const int centre = __float2int_rn(__fmul_rn(__fsub_rn(h.centre, 128.f), 256.f));
    const int64_t numerator = int64_t(acc) * 256 - int64_t(centre) * total;
    return __fmul_rn(__fmul_rn(__fmul_rn(__fmul_rn(float(numerator), step), h.unit), row_scale), 1.f / 256.f);
}

} // namespace tqllm::fitq
