#include "fitq_kernels.cuh"

namespace tqllm::fitq {
namespace {

__global__ void fitq_act_k(Mat m, const float * in, int block, float gain, A8Act act) {
    extern __shared__ float x[];
    __shared__ float maxima[8];
    const int token = blockIdx.x, lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const auto & h = *static_cast<const FitqSlot *>(m.meta);
    for (int c = threadIdx.x; c < m.cols; c += blockDim.x) {
        const float v = __bfloat162float(__float2bfloat16_rn(in[size_t(token) * m.cols + c]));
        x[c] = block == 1 ? v : signed_value(__fmul_rn(v, gain), in_signs(h), c);
    }
    __syncthreads();
    fwht(x, m.cols, block);
    float peak = 1e-8f;
    for (int c = threadIdx.x; c < m.cols; c += blockDim.x) peak = fmaxf(peak, fabsf(x[c]));
    for (int step = 16; step > 0; step /= 2) peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, step));
    if (lane == 0) maxima[warp] = peak;
    __syncthreads();
    #pragma unroll
    for (int i = 0; i < 8; ++i) peak = fmaxf(peak, maxima[i]);
    if (threadIdx.x == 0) act.amax[token] = peak;
    const float inv = __fdiv_rn(127.f, peak);

    int8_t * q = act.q + size_t(token) * act_stride(m.cols);
    int * sums = act.sum + size_t(token) * sum_stride(m.cols);
    for (int group = warp; group < sum_stride(m.cols); group += 8) {
        int sum = 0;
        for (int i = 0; i < 4; ++i) {
            const int c = 128 * group + 32 * i + lane;
            const int value = c < m.cols ? __float2int_rn(fminf(127.f, fmaxf(-127.f, __fmul_rn(x[c], inv)))) : 0;
            if (c < act_stride(m.cols)) q[c] = int8_t(value);
            sum += value;
        }
        for (int step = 16; step > 0; step /= 2) sum += __shfl_xor_sync(0xffffffffu, sum, step);
        if (lane == 0) sums[group] = sum;
    }
}

} // namespace

void activate(const Mat & m, const float * in, int tokens, A8Act act, cudaStream_t s) {
    const int block = block_in(m.layout);
    fitq_act_k<<<tokens, 256, size_t(m.cols) * sizeof(float), s>>>(m, in, block, hadamard_scale(block), act);
    check_cuda(cudaGetLastError());
}

} // namespace tqllm::fitq
