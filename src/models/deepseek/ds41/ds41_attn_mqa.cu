#include "ds41_kernels.cuh"
#include "common_kernels.cuh"

#include <cstdint>

namespace tqllm_cuda {
namespace {

constexpr int kMqaBlock = 256;
constexpr int kMqaWarps = kMqaBlock / 32;  // 8 heads per block
constexpr int kMqaTileK = 4;

// Multi-head MQA sparse attention: 8 warps (8 heads) per block share TILE_K KV rows loaded cooperatively via float4
// into 16-byte-aligned shared memory, using warp_sum (zero per-row block barriers). FP32 online softmax (differs only
// by FP32 associative reduction order from k_sparse_attn's block_sum).
template <int ELEMS_PER_LANE, int TILE_K>
__global__ void k_sparse_attn_mqa(const float * __restrict__ q, const float * __restrict__ sinks,
                                  const float * __restrict__ swa_ring, const float * __restrict__ ckv_cache,
                                  const int * __restrict__ topk_ids, const int * __restrict__ topk_counts,
                                  float * __restrict__ out, int nh, int D, int win, int ring_cap,
                                  int pos0, int max_topk, float scale, bool has_ckv) {
    extern __shared__ float4 kv_s4[];  // 16-byte aligned [TILE_K, D / 4]
    float * kv_s = reinterpret_cast<float *>(kv_s4);
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int h = blockIdx.x * kMqaWarps + warp;
    const int t = blockIdx.y;
    const int pos = pos0 + t;
    const int n_swa = min(pos + 1, win);
    const int p_start = pos + 1 - n_swa;
    const int n_comp = (has_ckv && ckv_cache) ? min(max(topk_counts[t], 0), max_topk) : 0;
    const int n_elems = D >> 5;
    const int d4 = D >> 2;

    float q_reg[ELEMS_PER_LANE];
    float acc[ELEMS_PER_LANE];
    float m = -1e30f;
    float den = 0.0f;

    if (h < nh) {
        const float * qh = q + (size_t(t) * nh + h) * D;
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

    auto process_tile = [&](int count) {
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
    };

    for (int base = 0; base < n_swa; base += TILE_K) {
        const int count = min(TILE_K, n_swa - base);
        const int total_f4 = count * d4;
        for (int idx = threadIdx.x; idx < total_f4; idx += kMqaBlock) {
            const int r = idx / d4;
            const int c4 = idx - r * d4;
            const int slot = (p_start + base + r) % ring_cap;
            kv_s4[r * d4 + c4] = reinterpret_cast<const float4 *>(swa_ring + size_t(slot) * D)[c4];
        }
        process_tile(count);
    }

    if (n_comp > 0) {
        const int * ids = topk_ids + size_t(t) * max_topk;
        for (int base = 0; base < n_comp; base += TILE_K) {
            const int count = min(TILE_K, n_comp - base);
            const int total_f4 = count * d4;
            for (int idx = threadIdx.x; idx < total_f4; idx += kMqaBlock) {
                const int r = idx / d4;
                const int c4 = idx - r * d4;
                const int row = ids[base + r];
                kv_s4[r * d4 + c4] = reinterpret_cast<const float4 *>(ckv_cache + size_t(row) * D)[c4];
            }
            process_tile(count);
        }
    }

    if (h < nh) {
        const float inv_den = 1.0f / den;
        float * oh = out + (size_t(t) * nh + h) * D;
        #pragma unroll
        for (int e = 0; e < ELEMS_PER_LANE; ++e) {
            if (ELEMS_PER_LANE == 16 || e < n_elems) oh[e * 32 + lane] = acc[e] * inv_den;
        }
    }
}

}  // namespace

bool ds41_sparse_attn_mqa(const float * q, const float * sinks, const float * swa_ring, const float * ckv_cache,
                          const int * topk_ids, const int * topk_counts, float * out,
                          int nh, int D, int win, int ring_cap, int pos0, int max_topk,
                          float scale, bool has_ckv, int T, cudaStream_t s) {
    const bool aligned16 = (reinterpret_cast<uintptr_t>(swa_ring) & 15) == 0 &&
                           (!ckv_cache || (reinterpret_cast<uintptr_t>(ckv_cache) & 15) == 0);
    if (nh < 4 || (D & 31) != 0 || !aligned16) return false;
    const dim3 grid(unsigned((nh + kMqaWarps - 1) / kMqaWarps), unsigned(T));
    const size_t smem = size_t(kMqaTileK) * size_t(D) * sizeof(float);
    if (D == 512) {
        k_sparse_attn_mqa<16, kMqaTileK><<<grid, kMqaBlock, smem, s>>>(
            q, sinks, swa_ring, ckv_cache, topk_ids, topk_counts, out,
            nh, D, win, ring_cap, pos0, max_topk, scale, has_ckv);
        return true;
    }
    if (D <= 256) {
        k_sparse_attn_mqa<8, kMqaTileK><<<grid, kMqaBlock, smem, s>>>(
            q, sinks, swa_ring, ckv_cache, topk_ids, topk_counts, out,
            nh, D, win, ring_cap, pos0, max_topk, scale, has_ckv);
        return true;
    }
    return false;
}

}  // namespace tqllm_cuda
