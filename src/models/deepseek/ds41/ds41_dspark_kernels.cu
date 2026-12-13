// CUDA kernels for DeepSeek-V4.1 DSpark speculative drafting (`mtp.0..2`):
//   - ds41_dspark_swa_attn: bidirectional block + SWA ring context MQA attention (FP32)
//   - ds41_hc_collapse_into: collapse hc streams (pre-weighted or uniform mean) into a strided row buffer
//   - ds41_dspark_gather_row / add_argmax / conf_dot: device-side Markov + confidence head step
#include "ds41_kernels.cuh"
#include "common.cuh"
#include "common_kernels.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace tqllm_cuda {
namespace {

constexpr int kDsparkWarps = 4;
constexpr int kDsparkBlock = kDsparkWarps * 32;
constexpr int kDsparkTileK = 16;

// Bidirectional draft attention for B queries at positions anchor_pos + t (t in 0..B-1).
// Each query attends to:
//   - context keys [max(0, anchor_pos + t - win + 1), anchor_pos) in ctx_ring[k % ring_cap]
//   - all B block keys blk_kv[0..B-1] (bidirectional inside the draft block)
//   - learned per-head attention sink sinks[h]
template <int ELEMS_PER_LANE>
__global__ void k_dspark_swa_attn(const float * __restrict__ q, const float * __restrict__ sinks,
                                  const float * __restrict__ ctx_ring, const float * __restrict__ blk_kv,
                                  float * __restrict__ out, int nh, int D, int win, int ring_cap,
                                  int anchor_pos, int B, float scale) {
    extern __shared__ float4 kv_s4[];
    float * kv_s = reinterpret_cast<float *>(kv_s4);
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int h = blockIdx.x * kDsparkWarps + warp;
    const int t = blockIdx.y;
    const int pos = anchor_pos + t;
    const int ctx_lo = max(0, pos - win + 1);
    const int n_ctx = max(0, anchor_pos - ctx_lo);
    const int n_total = n_ctx + B;
    const int n_elems = D >> 5;
    const int d4 = D >> 2;

    float q_reg[ELEMS_PER_LANE];
    float acc[ELEMS_PER_LANE];
    float m = -1e30f;
    float den = 0.0f;

    if (h < nh) {
        const float * qh = q + (size_t(t) * size_t(nh) + size_t(h)) * size_t(D);
#pragma unroll
        for (int e = 0; e < ELEMS_PER_LANE; ++e) {
            if (ELEMS_PER_LANE == 16 || e < n_elems) {
                q_reg[e] = qh[e * 32 + lane];
                acc[e] = 0.0f;
            }
        }
        const float sink = sinks[h];
        m = fmaxf(sink, -1e30f);
        den = expf(sink - m);
    }

    for (int base = 0; base < n_total; base += kDsparkTileK) {
        const int count = min(kDsparkTileK, n_total - base);
        const int total_f4 = count * d4;
        for (int idx = threadIdx.x; idx < total_f4; idx += kDsparkBlock) {
            const int r = idx / d4;
            const int c4 = idx - r * d4;
            const int k = base + r;
            const float * src = (k < n_ctx)
                                    ? (ctx_ring + size_t((ctx_lo + k) % ring_cap) * size_t(D))
                                    : (blk_kv + size_t(k - n_ctx) * size_t(D));
            kv_s4[r * d4 + c4] = reinterpret_cast<const float4 *>(src)[c4];
        }
        __syncthreads();
        if (h < nh) {
            for (int r = 0; r < count; ++r) {
                const float * kv = kv_s + r * D;
                float dot = 0.0f;
#pragma unroll
                for (int e = 0; e < ELEMS_PER_LANE; ++e) {
                    if (ELEMS_PER_LANE == 16 || e < n_elems) dot += q_reg[e] * kv[e * 32 + lane];
                }
                dot = common::warp_sum(dot);
                const float s = dot * scale;
                if (s > m) {
                    const float alpha = expf(m - s);
                    den = den * alpha + 1.0f;
#pragma unroll
                    for (int e = 0; e < ELEMS_PER_LANE; ++e) {
                        if (ELEMS_PER_LANE == 16 || e < n_elems) acc[e] = acc[e] * alpha + kv[e * 32 + lane];
                    }
                    m = s;
                } else {
                    const float p = expf(s - m);
                    den += p;
#pragma unroll
                    for (int e = 0; e < ELEMS_PER_LANE; ++e) {
                        if (ELEMS_PER_LANE == 16 || e < n_elems) acc[e] += p * kv[e * 32 + lane];
                    }
                }
            }
        }
        __syncthreads();
    }

    if (h < nh) {
        const float inv = den > 0.0f ? (1.0f / den) : 0.0f;
        float * oh = out + (size_t(t) * size_t(nh) + size_t(h)) * size_t(D);
#pragma unroll
        for (int e = 0; e < ELEMS_PER_LANE; ++e) {
            if (ELEMS_PER_LANE == 16 || e < n_elems) oh[e * 32 + lane] = acc[e] * inv;
        }
    }
}

__global__ void k_hc_collapse_into(const float * __restrict__ h, const float * __restrict__ pre,
                                   float * __restrict__ dst, int col_off, int stride,
                                   int hc, int H, int n) {
    const int t = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n || i >= H) return;
    const float * ht = h + size_t(t) * size_t(hc) * size_t(H);
    float sum = 0.0f;
    if (pre) {
        const float * pt = pre + size_t(t) * size_t(hc);
        for (int c = 0; c < hc; ++c) sum = __fmaf_rn(pt[c], ht[size_t(c) * size_t(H) + i], sum);
    } else {
        const float inv = 1.0f / float(hc);
        for (int c = 0; c < hc; ++c) sum += ht[size_t(c) * size_t(H) + i];
        sum *= inv;
    }
    dst[size_t(t) * size_t(stride) + size_t(col_off) + size_t(i)] = sum;
}

__global__ void k_dspark_gather_row(const void * __restrict__ table, bool is_bf16,
                                    const int * __restrict__ tok_id, float * __restrict__ out_f32,
                                    __half * __restrict__ out_h, int rows, int width) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= width) return;
    const int id = tok_id[0];
    float v = 0.0f;
    if (id >= 0 && id < rows) {
        if (is_bf16) {
            const auto * row = static_cast<const __nv_bfloat16 *>(table) + size_t(id) * size_t(width);
            v = __bfloat162float(row[i]);
        } else {
            const auto * row = static_cast<const __half *>(table) + size_t(id) * size_t(width);
            v = __half2float(row[i]);
        }
    }
    if (out_f32) out_f32[i] = v;
    if (out_h) out_h[i] = __float2half_rn(v);
}

__global__ void k_dspark_add_inplace(float * __restrict__ dst, const float * __restrict__ add, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += add[i];
}

__global__ void k_dspark_conf_dot(const float * __restrict__ conf_w, const float * __restrict__ h_norm,
                                  const float * __restrict__ m_vec, int H, int R, float * __restrict__ out_prob) {
    __shared__ float red[32];
    float sum = 0.0f;
    for (int i = threadIdx.x; i < H; i += blockDim.x) sum = __fmaf_rn(conf_w[i], h_norm[i], sum);
    for (int i = threadIdx.x; i < R; i += blockDim.x) sum = __fmaf_rn(conf_w[H + i], m_vec[i], sum);
    sum = common::warp_sum(sum);
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) red[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        const int nw = blockDim.x >> 5;
        float tot = lane < nw ? red[lane] : 0.0f;
        tot = common::warp_sum(tot);
        if (lane == 0) out_prob[0] = common::sigm(tot);
    }
}

__global__ void k_dspark_f32_to_half_rowscale(const float * __restrict__ x, __half * __restrict__ out_h,
                                              float * __restrict__ row_scales, int cols) {
    __shared__ float smax[32];
    const int row = blockIdx.x;
    const float * xr = x + size_t(row) * size_t(cols);
    __half * yr = out_h + size_t(row) * size_t(cols);
    float amax = 0.0f;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
        const float v = fabsf(xr[i]);
        if (v > amax) amax = v;
    }
    for (int o = 16; o; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) smax[warp] = amax;
    __syncthreads();
    if (warp == 0) {
        const int nw = blockDim.x >> 5;
        float m = lane < nw ? smax[lane] : 0.0f;
        for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
        if (lane == 0) smax[0] = m;
    }
    __syncthreads();
    const float m = smax[0];
    // Keep values inside [-64, 64] so FP16 matvec inputs never overflow (e.g. BOS attention-sink outliers > 65504).
    const float scale = (m > 64.0f) ? (m * (1.0f / 64.0f)) : 1.0f;
    const float inv_scale = (m > 64.0f) ? (64.0f / m) : 1.0f;
    if (threadIdx.x == 0) row_scales[row] = scale;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) yr[i] = __float2half_rn(xr[i] * inv_scale);
}

__global__ void k_dspark_scale_rows(float * __restrict__ y, const float * __restrict__ row_scales, int cols) {
    const int row = blockIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= cols) return;
    const float s = row_scales[row];
    if (s != 1.0f) y[size_t(row) * size_t(cols) + size_t(col)] *= s;
}

}  // namespace

void ds41_dspark_swa_attn(const float * q, const float * sinks, const float * ctx_ring, const float * blk_kv,
                          float * out, int nh, int D, int win, int ring_cap, int anchor_pos, int B,
                          float scale, cudaStream_t s) {
    if (B <= 0 || nh <= 0) return;
    if (ring_cap <= 0 || win <= 0)
        throw std::invalid_argument("ds41_dspark_swa_attn: invalid ring_cap or win");
    if ((D & 31) != 0 || (D != 512 && D > 256))
        throw std::invalid_argument("ds41_dspark_swa_attn: unsupported head_dim");
    const size_t smem = size_t(kDsparkTileK) * size_t(D) * sizeof(float);
    const dim3 grid(unsigned((nh + kDsparkWarps - 1) / kDsparkWarps), unsigned(B));
    if (D == 512) {
        k_dspark_swa_attn<16><<<grid, kDsparkBlock, smem, s>>>(
            q, sinks, ctx_ring, blk_kv, out, nh, D, win, ring_cap, anchor_pos, B, scale);
    } else {
        k_dspark_swa_attn<8><<<grid, kDsparkBlock, smem, s>>>(
            q, sinks, ctx_ring, blk_kv, out, nh, D, win, ring_cap, anchor_pos, B, scale);
    }
}

void ds41_hc_collapse_into(const float * h, const float * pre, float * dst,
                           int col_off, int stride, int hc, int H, int n, cudaStream_t s) {
    if (n <= 0 || H <= 0 || hc <= 0) return;
    const dim3 grid(unsigned((H + 255) / 256), unsigned(n));
    k_hc_collapse_into<<<grid, 256, 0, s>>>(h, pre, dst, col_off, stride, hc, H, n);
}

void ds41_dspark_gather_row(const void * table, bool is_bf16, const int * tok_id,
                            float * out_f32, __half * out_h, int rows, int width, cudaStream_t s) {
    if (width <= 0 || rows <= 0) return;
    k_dspark_gather_row<<<unsigned((width + 255) / 256), 256, 0, s>>>(table, is_bf16, tok_id, out_f32, out_h, rows, width);
}

void ds41_dspark_add_inplace(float * dst, const float * add, int n, cudaStream_t s) {
    if (n <= 0) return;
    k_dspark_add_inplace<<<unsigned((n + 255) / 256), 256, 0, s>>>(dst, add, n);
}

void ds41_dspark_conf_dot(const float * conf_w, const float * h_norm, const float * m_vec,
                          int H, int R, float * out_prob, cudaStream_t s) {
    k_dspark_conf_dot<<<1, 256, 0, s>>>(conf_w, h_norm, m_vec, H, R, out_prob);
}

void ds41_dspark_f32_to_half_rowscale(const float * x, __half * out_h, float * row_scales,
                                      int rows, int cols, cudaStream_t s) {
    if (rows <= 0 || cols <= 0) return;
    k_dspark_f32_to_half_rowscale<<<unsigned(rows), 256, 0, s>>>(x, out_h, row_scales, cols);
}

void ds41_dspark_scale_rows(float * y, const float * row_scales, int rows, int cols, cudaStream_t s) {
    if (rows <= 0 || cols <= 0) return;
    const dim3 grid(unsigned((cols + 255) / 256), unsigned(rows));
    k_dspark_scale_rows<<<grid, 256, 0, s>>>(y, row_scales, cols);
}

}  // namespace tqllm_cuda
