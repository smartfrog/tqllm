#pragma once

#include "fitq_kernels.cuh"

namespace tqllm::fitq {

__device__ inline float activation_float(float value) { return value; }
__device__ inline float activation_float(__half value) { return __half2float(value); }

// One 256-thread block owns a complete vector, so the amax covers all rotation blocks.
template<class T>
__device__ void activate_row(const T * in, int cols, const uint8_t * signs, int block, float gain,
                             A8Act act, int token, float * x, float * maxima) {
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        const float v = __bfloat162float(__float2bfloat16_rn(activation_float(in[c])));
        x[c] = block == 1 ? v : signed_value(__fmul_rn(v, gain), signs, c);
    }
    __syncthreads();
    fwht(x, cols, block);
    float peak = 1e-8f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) peak = fmaxf(peak, fabsf(x[c]));
    for (int step = 16; step > 0; step /= 2) peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, step));
    if (lane == 0) maxima[warp] = peak;
    __syncthreads();
    #pragma unroll
    for (int i = 0; i < 8; ++i) peak = fmaxf(peak, maxima[i]);
    if (threadIdx.x == 0) act.amax[token] = peak;
    const float inv = __fdiv_rn(127.f, peak);

    int8_t * q = act.q + size_t(token) * act_stride(cols);
    int * sums = act.sum + size_t(token) * sum_stride(cols);
    for (int group = warp; group < sum_stride(cols); group += 8) {
        int sum = 0;
        for (int i = 0; i < 4; ++i) {
            const int c = 128 * group + 32 * i + lane;
            const int value = c < cols ? __float2int_rn(fminf(127.f, fmaxf(-127.f, __fmul_rn(x[c], inv)))) : 0;
            if (c < act_stride(cols)) q[c] = int8_t(value);
            sum += value;
        }
        for (int step = 16; step > 0; step /= 2) sum += __shfl_xor_sync(0xffffffffu, sum, step);
        if (lane == 0) sums[group] = sum;
    }
}

} // namespace tqllm::fitq
