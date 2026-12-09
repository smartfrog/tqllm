#pragma once

#include "common.cuh"
#include "fitq_kernels.cuh"

namespace tqllm::fitq {

template<int Code>
__device__ __forceinline__ uint32_t signed_weight4(const Mat & m, int row, int col) {
    if constexpr (Code == 7) {
        if (row >= m.rows) return 0;
    }
    return col < m.cols ? weight4<Code>(m, row, col) ^ 0x80808080u : 0;
}

// A is a 16-row output tile; columns of B and C are tokens. Reuse A's decoded
// registers across all four token groups in the 32-token prefill tile.
template<int Code, int Tokens>
__global__ void fitq_mma_k(Mat m, A8Act act, int tokens, int * accum) {
    const int lane = threadIdx.x % 32, g = lane / 4, t = lane % 4;
    const int row0 = blockIdx.x * 64 + (threadIdx.x / 32) * 16;
    if (row0 >= m.rows) return;
    const int row = row0 + g;
    const int token0 = blockIdx.y * Tokens, stride = act_stride(m.cols);
    const int words = stride / 4, steps = stride / 32;
    const int splits = gridDim.z, split = blockIdx.z;
    const auto * x = reinterpret_cast<const uint32_t *>(act.q);
    int sums[Tokens / 8][4] = {};
    for (int k = steps * split / splits; k < steps * (split + 1) / splits; ++k) {
        const int col = k * 32 + 4 * t;
        const uint32_t a0 = signed_weight4<Code>(m, row, col);
        const uint32_t a1 = signed_weight4<Code>(m, row + 8, col);
        const uint32_t a2 = signed_weight4<Code>(m, row, col + 16);
        const uint32_t a3 = signed_weight4<Code>(m, row + 8, col + 16);
        #pragma unroll
        for (int j = 0; j < Tokens / 8; ++j) {
            const int token = token0 + 8 * j + g;
            const size_t addr = size_t(token) * words + col / 4;
            const uint32_t b0 = token < tokens ? x[addr] : 0;
            const uint32_t b1 = token < tokens ? x[addr + 4] : 0;
            tqllm_dev::mma_s8(sums[j], a0, a1, a2, a3, b0, b1);
        }
    }
    auto * dst = accum + size_t(split) * tokens * m.rows;
    #pragma unroll
    for (int j = 0; j < Tokens / 8; ++j) {
        const int token = token0 + 8 * j + 2 * t;
        if (token < tokens) {
            if (Code != 7 || row < m.rows) dst[size_t(token) * m.rows + row] = sums[j][0];
            if (Code != 7 || row + 8 < m.rows) dst[size_t(token) * m.rows + row + 8] = sums[j][2];
        }
        if (token + 1 < tokens) {
            if (Code != 7 || row < m.rows) dst[size_t(token + 1) * m.rows + row] = sums[j][1];
            if (Code != 7 || row + 8 < m.rows) dst[size_t(token + 1) * m.rows + row + 8] = sums[j][3];
        }
    }
}

template<int Code>
void launch_mma(const Mat & m, A8Act act, int tokens, int tile, int splits, int * accum, cudaStream_t s) {
    const dim3 grid((m.rows + 63) / 64, (tokens + tile - 1) / tile, splits);
    if (tile == 8) fitq_mma_k<Code, 8><<<grid, 128, 0, s>>>(m, act, tokens, accum);
    else fitq_mma_k<Code, 32><<<grid, 128, 0, s>>>(m, act, tokens, accum);
    check_cuda(cudaGetLastError());
}

} // namespace tqllm::fitq
