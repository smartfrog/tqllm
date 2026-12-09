#include "fitq_kernels.cuh"

#include <algorithm>

namespace tqllm::fitq {
namespace {

__global__ void fitq_epilogue_k(Mat m, A8Act act, const int * sums, void * out, bool bf16,
                               int tokens, int splits, int tile, int block, float gain) {
    extern __shared__ float rotated[];
    __shared__ int total;
    const int token = blockIdx.y, row0 = blockIdx.x * tile;
    const auto & h = *static_cast<const FitqSlot *>(m.meta);
    if (threadIdx.x == 0 && h.code != 7) {
        int sum = 0;
        for (int i = 0; i < sum_stride(m.cols); ++i) sum += act.sum[size_t(token) * sum_stride(m.cols) + i];
        total = sum;
    }
    __syncthreads();
    const float step = __fdiv_rn(act.amax[token], 127.f);
    const auto * scale = static_cast<const __half *>(m.aux);
    const size_t base = size_t(token) * m.rows + row0;
    for (int i = threadIdx.x; i < tile; i += blockDim.x) {
        float value = 0;
        if (row0 + i < m.rows) {
            int acc = 0;
            for (int z = 0; z < splits; ++z) acc += sums[size_t(z) * tokens * m.rows + base + i];
            const float row_scale = __half2float(scale[row0 + i]);
            if (h.code == 7) {
                value = __fmul_rn(__fmul_rn(float(acc), step), row_scale);
            } else {
                const int centre = __float2int_rn(__fmul_rn(__fsub_rn(h.centre, 128.f), 256.f));
                const int64_t numerator = int64_t(acc) * 256 - int64_t(centre) * total;
                value = __fmul_rn(__fmul_rn(__fmul_rn(__fmul_rn(float(numerator), step), h.unit), row_scale), 1.f / 256.f);
            }
        }
        rotated[i] = __fmul_rn(value, gain);
    }
    __syncthreads();
    fwht(rotated, tile, block);
    for (int i = threadIdx.x; i < tile && row0 + i < m.rows; i += blockDim.x) {
        const float value = block == 1 ? rotated[i] : signed_value(rotated[i], out_signs(h), output_sign_row(m, h, row0 + i));
        if (bf16) static_cast<__nv_bfloat16 *>(out)[base + i] = __float2bfloat16_rn(value);
        else static_cast<float *>(out)[base + i] = value;
    }
}

} // namespace

void epilogue(const Mat & m, A8Act act, const int * acc, void * out, bool bf16,
              int tokens, int splits, cudaStream_t s) {
    const int block = block_out(m.layout), tile = std::max(128, block);
    fitq_epilogue_k<<<dim3((m.rows + tile - 1) / tile, tokens), 128, size_t(tile) * sizeof(float), s>>>(
        m, act, acc, out, bf16, tokens, splits, tile, block, hadamard_scale(block));
    check_cuda(cudaGetLastError());
}

} // namespace tqllm::fitq
