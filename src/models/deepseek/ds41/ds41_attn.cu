#include "ds41_kernels.cuh"
#include "common_kernels.cuh"

#include <cmath>
#include <stdexcept>

namespace tqllm_cuda {
namespace {

constexpr int kAttnBlock = 256;
constexpr int kMaxElemsPerThread = 8;  // supports head_dim up to 2048

__device__ __forceinline__ uint32_t float_to_sortable_u32(float v) {
    if (isnan(v)) v = -INFINITY;
    if (v == 0.0f) v = 0.0f;  // canonicalize -0.0f to +0.0f
    const uint32_t u = __float_as_uint(v);
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

// Block-wide exclusive prefix sum for 0/1 flags across 256 threads; returns block total to all threads.
__device__ __forceinline__ int block_excl_scan_256(int flag, int * warp_totals, int & out_off) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const unsigned mask = __ballot_sync(0xffffffffu, flag != 0);
    const unsigned below = (1u << lane) - 1u;
    const int lane_off = __popc(mask & below);
    const int wsum = __popc(mask);
    if (lane == 0) warp_totals[warp] = wsum;
    __syncthreads();
    int woff = 0, total = 0;
    for (int w = 0; w < 8; ++w) {
        if (w < warp) woff += warp_totals[w];
        total += warp_totals[w];
    }
    __syncthreads();
    out_off = woff + lane_off;
    return total;
}

// Exact 4x8-bit MSB radix threshold selection for top-K largest floats in arr[0..N-1] (blockDim.x == 256).
// Outputs thresh (sortable u32 of K-th largest) and eq_take (how many ties at thresh to take, lower index first).
__device__ void radix_topk_threshold(const float * arr, int N, int K, uint32_t * hist,
                                     uint32_t & thresh_out, int & eq_take_out) {
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_mask;
    __shared__ int s_rem;
    __shared__ int s_gt;
    if (threadIdx.x == 0) {
        s_prefix = 0u;
        s_mask = 0u;
        s_rem = K;
        s_gt = 0;
    }
    __syncthreads();

    for (int shift = 24; shift >= 0; shift -= 8) {
        hist[threadIdx.x] = 0u;
        __syncthreads();
        const uint32_t pref = s_prefix;
        const uint32_t msk = s_mask;
        for (int k = threadIdx.x; k < N; k += 256) {
            const uint32_t u = float_to_sortable_u32(arr[k]);
            if ((u & msk) == pref) atomicAdd(&hist[(u >> shift) & 0xFFu], 1u);
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            int rem = s_rem;
            int gt = s_gt;
            uint32_t chosen = 0u;
            for (int b = 255; b >= 0; --b) {
                const int cnt = int(hist[b]);
                if (rem > cnt) {
                    rem -= cnt;
                    gt += cnt;
                } else {
                    chosen = uint32_t(b);
                    break;
                }
            }
            s_prefix |= (chosen << shift);
            s_mask |= (0xFFu << shift);
            s_rem = rem;
            s_gt = gt;
        }
        __syncthreads();
    }
    thresh_out = s_prefix;
    eq_take_out = K - s_gt;
}

__global__ void k_swa_write_ring(const float * kv, float * ring, int D, int ring_cap, int pos0, int T) {
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= size_t(T) * D) return;
    const int t = int(idx / size_t(D));
    const int d = int(idx % size_t(D));
    const int slot = (pos0 + t) % ring_cap;
    ring[size_t(slot) * D + d] = kv[idx];
}

__global__ void k_ckv_write(const float * ckv, const float * ik, float * ckv_dst, float * ik_dst,
                            int D, int idx_d, int dst_row0, int n_rows) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total_c = size_t(n_rows) * D;
    const size_t total_i = size_t(n_rows) * idx_d;
    if (i < total_c) {
        const int r = int(i / size_t(D));
        const int d = int(i % size_t(D));
        ckv_dst[size_t(dst_row0 + r) * D + d] = ckv[i];
    }
    if (i < total_i) {
        const int r = int(i / size_t(idx_d));
        const int d = int(i % size_t(idx_d));
        ik_dst[size_t(dst_row0 + r) * idx_d + d] = ik[i];
    }
}

// One warp per (t, k): caches ik[k] in registers across all idx_h indexer heads.
__global__ void k_idx_score(const float * iq, const float * iw, const float * ik_cache,
                            const uint8_t * cand_blk_in, float * scores,
                            int idx_h, int idx_d, int cand_blk_size, bool use_cand_mask,
                            int ratio, int pos0, int max_valid_stride, int max_blocks_stride) {
    const int t = blockIdx.y;
    const int k = blockIdx.x * blockDim.y + threadIdx.y;
    const int lane = threadIdx.x;
    const int valid_len = (pos0 + t + 1) / ratio;
    if (k >= valid_len) return;

    float * out_row = scores + size_t(t) * max_valid_stride;
    if (use_cand_mask) {
        const int b = k / cand_blk_size;
        const uint8_t keep = (b < max_blocks_stride) ? cand_blk_in[size_t(t) * max_blocks_stride + b] : 0;
        if (!keep) {
            if (lane == 0) out_row[k] = -INFINITY;
            return;
        }
    }

    const float * ikk = ik_cache + size_t(k) * idx_d;
    float kv_reg[kMaxElemsPerThread];
    int ne = 0;
    for (int d = lane; d < idx_d && ne < kMaxElemsPerThread; d += 32, ++ne) kv_reg[ne] = ikk[d];

    const float * iq_t = iq + size_t(t) * idx_h * idx_d;
    const float * iw_t = iw + size_t(t) * idx_h;
    float acc = 0.0f;
    for (int h = 0; h < idx_h; ++h) {
        const float * iqh = iq_t + size_t(h) * idx_d;
        float dot = 0.0f;
        int e = 0;
        for (int d = lane; d < idx_d && e < kMaxElemsPerThread; d += 32, ++e) dot += iqh[d] * kv_reg[e];
        for (int d = lane + kMaxElemsPerThread * 32; d < idx_d; d += 32) dot += iqh[d] * ikk[d];
        dot = common::warp_sum(dot);
        if (lane == 0 && dot > 0.0f) acc += dot * iw_t[h];
    }
    if (lane == 0) out_row[k] = acc;
}

__global__ void k_idx_cand_blocks(const float * scores, float * bmax_buf, uint8_t * cand_blk_out,
                                  int cand_blk_size, int cand_top_k_blocks, int ratio, int pos0,
                                  int max_valid_stride, int max_blocks_stride) {
    __shared__ uint32_t hist[256];
    __shared__ int warp_tot[8];

    const int t = blockIdx.x;
    uint8_t * out_blk = cand_blk_out + size_t(t) * max_blocks_stride;
    for (int b = threadIdx.x; b < max_blocks_stride; b += 256) out_blk[b] = 0;
    __syncthreads();

    const int valid_len = (pos0 + t + 1) / ratio;
    if (valid_len <= 0) return;

    const int nb = (valid_len + cand_blk_size - 1) / cand_blk_size;
    const float * sc = scores + size_t(t) * max_valid_stride;
    float * bmax = bmax_buf + size_t(t) * max_blocks_stride;

    for (int b = threadIdx.x; b < nb; b += 256) {
        if (b == nb - 1) {
            bmax[b] = INFINITY;  // force newest visible block
        } else {
            float m = -INFINITY;
            const int end = min(valid_len, (b + 1) * cand_blk_size);
            for (int k = b * cand_blk_size; k < end; ++k) m = fmaxf(m, sc[k]);
            bmax[b] = m;
        }
    }
    __syncthreads();

    const int k_blk = min(cand_top_k_blocks, nb);
    if (k_blk <= 0) return;

    if (nb <= k_blk) {
        for (int b = threadIdx.x; b < nb; b += 256) {
            if (bmax[b] > -INFINITY) out_blk[b] = 1;
        }
        return;
    }

    uint32_t thresh = 0u;
    int eq_take = 0;
    radix_topk_threshold(bmax, nb, k_blk, hist, thresh, eq_take);

    int eq_seen = 0;
    for (int base = 0; base < nb; base += 256) {
        const int b = base + threadIdx.x;
        const bool in_range = b < nb;
        const float val = in_range ? bmax[b] : -INFINITY;
        const uint32_t u = in_range ? float_to_sortable_u32(val) : 0u;
        const int is_gt = in_range && (u > thresh);
        const int is_eq = in_range && (u == thresh);
        int eq_off = 0;
        const int blk_eq = block_excl_scan_256(is_eq, warp_tot, eq_off);
        const bool take = is_gt || (is_eq && (eq_seen + eq_off < eq_take));
        if (take && val > -INFINITY) out_blk[b] = 1;
        eq_seen += blk_eq;
    }
}

__global__ void k_idx_topk(const float * scores, int * topk_out, int * topk_count_out,
                           int top_k, int ratio, int pos0, int max_valid_stride) {
    __shared__ uint32_t hist[256];
    __shared__ int warp_tot[8];

    const int t = blockIdx.x;
    const int valid_len = (pos0 + t + 1) / ratio;
    const int k_take = min(top_k, valid_len);
    if (threadIdx.x == 0) topk_count_out[t] = k_take;
    if (k_take <= 0) return;

    int * out = topk_out + size_t(t) * top_k;
    if (valid_len <= top_k) {
        for (int i = threadIdx.x; i < valid_len; i += 256) out[i] = i;
        return;
    }

    const float * sc = scores + size_t(t) * max_valid_stride;
    uint32_t thresh = 0u;
    int eq_take = 0;
    radix_topk_threshold(sc, valid_len, k_take, hist, thresh, eq_take);

    int eq_seen = 0;
    int out_written = 0;
    for (int base = 0; base < valid_len; base += 256) {
        const int k = base + threadIdx.x;
        const bool in_range = k < valid_len;
        const uint32_t u = in_range ? float_to_sortable_u32(sc[k]) : 0u;
        const int is_gt = in_range && (u > thresh);
        const int is_eq = in_range && (u == thresh);
        int eq_off = 0;
        const int blk_eq = block_excl_scan_256(is_eq, warp_tot, eq_off);
        const int take = is_gt || (is_eq && (eq_seen + eq_off < eq_take));
        int out_off = 0;
        const int blk_take = block_excl_scan_256(take, warp_tot, out_off);
        if (take) out[out_written + out_off] = k;
        eq_seen += blk_eq;
        out_written += blk_take;
    }
}

__global__ void k_sparse_attn(const float * q, const float * sinks, const float * swa_ring, const float * ckv_cache,
                              const int * topk_ids, const int * topk_counts, float * out,
                              int nh, int D, int win, int ring_cap, int pos0, int max_topk,
                              float scale, bool has_ckv) {
    __shared__ float red[32];
    const int h = blockIdx.x;
    const int t = blockIdx.y;
    const int pos = pos0 + t;
    const int n_swa = min(pos + 1, win);
    const int p_start = pos + 1 - n_swa;
    const int n_comp = has_ckv ? topk_counts[t] : 0;

    const float * qh = q + (size_t(t) * nh + h) * D;
    float q_reg[kMaxElemsPerThread];
    float acc[kMaxElemsPerThread];
    int ne = 0;
    for (int d = threadIdx.x; d < D; d += kAttnBlock, ++ne) {
        q_reg[ne] = qh[d];
        acc[ne] = 0.0f;
    }

    const float sink = sinks[h];
    float m = fmaxf(sink, -1e30f);
    float den = expf(sink - m);

    auto attend_row = [&](const float * kv) {
        float dot = 0.0f;
        int e = 0;
        for (int d = threadIdx.x; d < D; d += kAttnBlock, ++e) dot += q_reg[e] * kv[d];
        dot = common::block_sum(dot, red);
        const float s = dot * scale;
        if (s > m) {
            const float r = expf(m - s);
            den = den * r + 1.0f;
            e = 0;
            for (int d = threadIdx.x; d < D; d += kAttnBlock, ++e) acc[e] = acc[e] * r + kv[d];
            m = s;
        } else {
            const float p = expf(s - m);
            den += p;
            e = 0;
            for (int d = threadIdx.x; d < D; d += kAttnBlock, ++e) acc[e] += p * kv[d];
        }
    };

    for (int i = 0; i < n_swa; ++i) {
        const int slot = (p_start + i) % ring_cap;
        attend_row(swa_ring + size_t(slot) * D);
    }

    if (n_comp > 0 && ckv_cache) {
        const int * ids = topk_ids + size_t(t) * max_topk;
        for (int i = 0; i < n_comp; ++i) {
            attend_row(ckv_cache + size_t(ids[i]) * D);
        }
    }

    const float inv_den = 1.0f / den;
    float * oh = out + (size_t(t) * nh + h) * D;
    int e = 0;
    for (int d = threadIdx.x; d < D; d += kAttnBlock, ++e) oh[d] = acc[e] * inv_den;
}

// Multi-head MQA sparse attention: 8 warps (8 heads) per block share TILE_K KV rows loaded cooperatively via float4
// into shared memory, using warp_sum (zero per-row block barriers). Exact FP32 online softmax matching k_sparse_attn.
template <int ELEMS_PER_LANE, int TILE_K>
__global__ void k_sparse_attn_mqa(const float * __restrict__ q, const float * __restrict__ sinks,
                                  const float * __restrict__ swa_ring, const float * __restrict__ ckv_cache,
                                  const int * __restrict__ topk_ids, const int * __restrict__ topk_counts,
                                  float * __restrict__ out, int nh, int D, int win, int ring_cap,
                                  int pos0, int max_topk, float scale, bool has_ckv) {
    extern __shared__ float kv_s[];  // [TILE_K, D]
    constexpr int kWarps = kAttnBlock / 32;  // 8 heads per block
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int h = blockIdx.x * kWarps + warp;
    const int t = blockIdx.y;
    const int pos = pos0 + t;
    const int n_swa = min(pos + 1, win);
    const int p_start = pos + 1 - n_swa;
    const int n_comp = has_ckv ? topk_counts[t] : 0;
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
        for (int idx = threadIdx.x; idx < total_f4; idx += kAttnBlock) {
            const int r = idx / d4;
            const int c4 = idx - r * d4;
            const int slot = (p_start + base + r) % ring_cap;
            reinterpret_cast<float4 *>(kv_s + r * D)[c4] =
                reinterpret_cast<const float4 *>(swa_ring + size_t(slot) * D)[c4];
        }
        process_tile(count);
    }

    if (n_comp > 0 && ckv_cache) {
        const int * ids = topk_ids + size_t(t) * max_topk;
        for (int base = 0; base < n_comp; base += TILE_K) {
            const int count = min(TILE_K, n_comp - base);
            const int total_f4 = count * d4;
            for (int idx = threadIdx.x; idx < total_f4; idx += kAttnBlock) {
                const int r = idx / d4;
                const int c4 = idx - r * d4;
                const int row = ids[base + r];
                reinterpret_cast<float4 *>(kv_s + r * D)[c4] =
                    reinterpret_cast<const float4 *>(ckv_cache + size_t(row) * D)[c4];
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

void ds41_swa_write_ring(const float * kv, float * ring, int D, int ring_cap, int pos0, int T, cudaStream_t s) {
    const size_t n = size_t(T) * D;
    if (!n) return;
    k_swa_write_ring<<<unsigned((n + 255) / 256), 256, 0, s>>>(kv, ring, D, ring_cap, pos0, T);
}

void ds41_ckv_write(const float * ckv, const float * ik, float * ckv_dst, float * ik_dst,
                    int D, int idx_d, int dst_row0, int n_rows, cudaStream_t s) {
    if (n_rows <= 0) return;
    const size_t n = size_t(n_rows) * size_t(D > idx_d ? D : idx_d);
    k_ckv_write<<<unsigned((n + 255) / 256), 256, 0, s>>>(ckv, ik, ckv_dst, ik_dst, D, idx_d, dst_row0, n_rows);
}

void ds41_indexer_select(const float * iq, const float * iw, const float * ik_cache,
                         const uint8_t * cand_blk_in, uint8_t * cand_blk_out,
                         int * topk_out, int * topk_count_out,
                         float * scores_scratch, float * bmax_scratch,
                         int idx_h, int idx_d, int top_k, int cand_blk_size, int cand_top_k_blocks,
                         bool is_cand_src, bool use_cand_mask, int ratio, int pos0,
                         int max_valid_stride, int max_blocks_stride, int T, cudaStream_t s) {
    if (T <= 0) return;
    const int max_valid = (pos0 + T) / ratio;
    if (max_valid > max_valid_stride)
        throw std::runtime_error("ds41_indexer_select: max_valid exceeds scratch stride");
    if (max_valid > 0 && (is_cand_src || max_valid > top_k)) {
        const int warps_per_blk = 4;
        const dim3 grid(unsigned((max_valid + warps_per_blk - 1) / warps_per_blk), unsigned(T));
        const dim3 block(32, warps_per_blk);
        k_idx_score<<<grid, block, 0, s>>>(iq, iw, ik_cache, cand_blk_in, scores_scratch,
                                           idx_h, idx_d, cand_blk_size, use_cand_mask,
                                           ratio, pos0, max_valid_stride, max_blocks_stride);
    }
    if (is_cand_src) {
        k_idx_cand_blocks<<<unsigned(T), 256, 0, s>>>(scores_scratch, bmax_scratch, cand_blk_out,
                                                      cand_blk_size, cand_top_k_blocks, ratio, pos0,
                                                      max_valid_stride, max_blocks_stride);
    }
    k_idx_topk<<<unsigned(T), 256, 0, s>>>(scores_scratch, topk_out, topk_count_out,
                                           top_k, ratio, pos0, max_valid_stride);
}

void ds41_sparse_attn(const float * q, const float * sinks, const float * swa_ring, const float * ckv_cache,
                      const int * topk_ids, const int * topk_counts, float * out,
                      int nh, int D, int win, int ring_cap, int pos0, int max_topk,
                      float scale, bool has_ckv, int T, cudaStream_t s) {
    if (T <= 0 || nh <= 0) return;
    if (D > kAttnBlock * kMaxElemsPerThread)
        throw std::runtime_error("ds41_sparse_attn: head_dim exceeds kernel limit (2048)");
    const bool aligned16 = (reinterpret_cast<uintptr_t>(swa_ring) & 15) == 0 &&
                           (!ckv_cache || (reinterpret_cast<uintptr_t>(ckv_cache) & 15) == 0);
    if (nh >= 4 && (D & 31) == 0 && aligned16) {
        constexpr int kWarps = kAttnBlock / 32;
        constexpr int kTile = 4;
        const dim3 grid(unsigned((nh + kWarps - 1) / kWarps), unsigned(T));
        const size_t smem = size_t(kTile) * size_t(D) * sizeof(float);
        if (D == 512) {
            k_sparse_attn_mqa<16, kTile><<<grid, kAttnBlock, smem, s>>>(
                q, sinks, swa_ring, ckv_cache, topk_ids, topk_counts, out,
                nh, D, win, ring_cap, pos0, max_topk, scale, has_ckv);
            return;
        }
        if (D <= 256) {
            k_sparse_attn_mqa<8, kTile><<<grid, kAttnBlock, smem, s>>>(
                q, sinks, swa_ring, ckv_cache, topk_ids, topk_counts, out,
                nh, D, win, ring_cap, pos0, max_topk, scale, has_ckv);
            return;
        }
    }
    k_sparse_attn<<<dim3(unsigned(nh), unsigned(T)), kAttnBlock, 0, s>>>(
        q, sinks, swa_ring, ckv_cache, topk_ids, topk_counts, out,
        nh, D, win, ring_cap, pos0, max_topk, scale, has_ckv);
}

}  // namespace tqllm_cuda
