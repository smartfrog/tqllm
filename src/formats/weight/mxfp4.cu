// GGML_MXFP4 (type 39) CUDA kernels: 32-weight blocks with 16 bytes of E2M1 nibbles (low = 0..15, high = 16..31)
// in `w` (16-byte aligned per block) and 1 byte of E8M0 scale (d = 2^(e - 128)) in `aux`.
// No MMA requirement; not run on Volta.
#include "quant_kernels.cuh"

#include <cstdint>
#include <stdexcept>

namespace {

__device__ __forceinline__ float e8m0_mxfp4(uint8_t e) {
    if (e >= 2) return __int_as_float((int(e) - 1) << 23);  // 2^(e - 128), exact FP32 normal
    return e ? __int_as_float(0x00400000) : __int_as_float(0x00200000);  // 2^-127 or 2^-128
}

__device__ __forceinline__ float e2m1_mxfp4(uint32_t nib) {
    // Matches dequant.cpp kvals[16]: 0, 1, 2, 3, 4, 6, 8, 12 (with sign bit 3).
    const uint32_t m = nib & 7u;
    const float mag = (m <= 4u) ? float(m) : (m == 5u ? 6.f : (m == 6u ? 8.f : 12.f));
    return (nib & 8u) ? -mag : mag;
}

// Decode 4 packed 4-bit E2M1 nibbles (bits 0..15) into 4 bytes of (128 + signed_value) in 3 instructions.
__device__ __forceinline__ uint32_t mxfp4_codes4(uint32_t nibs4) {
    constexpr uint32_t L0 = 0x83828180u, L1 = 0x8C888684u;
    constexpr uint32_t L2 = 0x7D7E7F80u, L3 = 0x74787A7Cu;
    const uint32_t sel = nibs4 & 0x7777u;
    return __byte_perm(__byte_perm(L0, L1, sel), __byte_perm(L2, L3, sel), 0x3210u | ((nibs4 >> 1) & 0x4444u));
}

// Convert 2 bytes of (128 + v) selected by `sel` into exact __half2 (v0, v1) via FP16 1024-bias trick (0x6400 - 1152).
__device__ __forceinline__ __half2 mxfp4_u8_to_h2(uint32_t codes, uint32_t sel) {
    const uint32_t u = __byte_perm(codes, 0x64646464u, sel);
    const uint32_t neg1152 = 0xE480E480u;
    return __hadd2(*reinterpret_cast<const __half2 *>(&u), *reinterpret_cast<const __half2 *>(&neg1152));
}

// Unpack one 32-weight MXFP4 block (uint4 `q`) into 16 __half2 weights (w[0..7] = low nibbles 0..15, w[8..15] = high 16..31).
__device__ __forceinline__ void mxfp4_unpack32(uint4 q, __half2 w[16]) {
    const uint32_t qw[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t v = qw[i];
        const uint32_t lo4 = (v & 0xFu) | ((v >> 4) & 0xF0u) | ((v >> 8) & 0xF00u) | ((v >> 12) & 0xF000u);
        const uint32_t hi4 = ((v >> 4) & 0xFu) | ((v >> 8) & 0xF0u) | ((v >> 12) & 0xF00u) | ((v >> 16) & 0xF000u);
        const uint32_t cl = mxfp4_codes4(lo4);
        const uint32_t ch = mxfp4_codes4(hi4);
        w[2 * i + 0] = mxfp4_u8_to_h2(cl, 0x5140u);
        w[2 * i + 1] = mxfp4_u8_to_h2(cl, 0x5342u);
        w[8 + 2 * i + 0] = mxfp4_u8_to_h2(ch, 0x5140u);
        w[8 + 2 * i + 1] = mxfp4_u8_to_h2(ch, 0x5342u);
    }
}

// Dot 16 unpacked __half2 weights (scale `d`) with 32 FP16 activations `x` using exact FP32 accumulation.
__device__ __forceinline__ float dot32_unpacked(const __half2 w[16], float d, const __half * __restrict__ x) {
    const uint4 x0 = __ldg(reinterpret_cast<const uint4 *>(x));
    const uint4 x1 = __ldg(reinterpret_cast<const uint4 *>(x + 8));
    const uint4 x2 = __ldg(reinterpret_cast<const uint4 *>(x + 16));
    const uint4 x3 = __ldg(reinterpret_cast<const uint4 *>(x + 24));
    const __half2 * xp0 = reinterpret_cast<const __half2 *>(&x0);
    const __half2 * xp1 = reinterpret_cast<const __half2 *>(&x1);
    const __half2 * xp2 = reinterpret_cast<const __half2 *>(&x2);
    const __half2 * xp3 = reinterpret_cast<const __half2 *>(&x3);
    float s = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 a0 = __half22float2(w[i]);
        const float2 b0 = __half22float2(xp0[i]);
        s = __fmaf_rn(a0.x, b0.x, __fmaf_rn(a0.y, b0.y, s));
        const float2 a1 = __half22float2(w[4 + i]);
        const float2 b1 = __half22float2(xp1[i]);
        s = __fmaf_rn(a1.x, b1.x, __fmaf_rn(a1.y, b1.y, s));
        const float2 a2 = __half22float2(w[8 + i]);
        const float2 b2 = __half22float2(xp2[i]);
        s = __fmaf_rn(a2.x, b2.x, __fmaf_rn(a2.y, b2.y, s));
        const float2 a3 = __half22float2(w[12 + i]);
        const float2 b3 = __half22float2(xp3[i]);
        s = __fmaf_rn(a3.x, b3.x, __fmaf_rn(a3.y, b3.y, s));
    }
    return s * d;
}

__device__ __forceinline__ float dot32_mxfp4(uint4 q, float d, const __half * __restrict__ x) {
    __half2 w[16];
    mxfp4_unpack32(q, w);
    return dot32_unpacked(w, d, x);
}

__global__ void mxfp4_dequant_h_k(const uint8_t * __restrict__ w, const uint8_t * __restrict__ aux,
                                  __half * __restrict__ out, size_t n_blocks) {
    for (size_t b = size_t(blockIdx.x) * blockDim.x + threadIdx.x; b < n_blocks; b += size_t(gridDim.x) * blockDim.x) {
        const uint4 q = __ldg(reinterpret_cast<const uint4 *>(w + b * 16));
        const uint8_t * qb = reinterpret_cast<const uint8_t *>(&q);
        const float d = e8m0_mxfp4(__ldg(aux + b));
        __half * dst = out + b * 32;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const uint8_t v = qb[j];
            dst[j] = __float2half(e2m1_mxfp4(v & 15u) * d);
            dst[16 + j] = __float2half(e2m1_mxfp4(v >> 4) * d);
        }
    }
}

template <int N, bool F32>
__global__ void mxfp4_matvec_k(const uint8_t * __restrict__ w, const uint8_t * __restrict__ aux,
                               const __half * __restrict__ x, void * y, int rows, int k, int ldy) {
    const int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    const int lane = threadIdx.x & 31;
    if (row >= rows) return;
    const int nb = k >> 5;
    const uint4 * wr = reinterpret_cast<const uint4 *>(w + size_t(row) * (size_t(k) >> 1));
    const uint8_t * sr = aux + size_t(row) * size_t(nb);
    float acc[N] = {};
    for (int b = lane; b < nb; b += 32) {
        const uint4 q = __ldg(wr + b);
        const float d = e8m0_mxfp4(__ldg(sr + b));
        __half2 wu[16];
        mxfp4_unpack32(q, wu);
        const int col = b << 5;
#pragma unroll
        for (int c = 0; c < N; ++c) acc[c] += dot32_unpacked(wu, d, x + size_t(c) * size_t(k) + col);
    }
#pragma unroll
    for (int c = 0; c < N; ++c) {
        float v = acc[c];
        for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        if (lane == 0) {
            if constexpr (F32) static_cast<float *>(y)[size_t(c) * size_t(ldy) + row] = v;
            else static_cast<__nv_bfloat16 *>(y)[size_t(c) * size_t(ldy) + row] = __float2bfloat16(v);
        }
    }
}

__global__ void mxfp4_expert_matvec_k(const uint8_t * __restrict__ wa, const uint8_t * __restrict__ auxa,
                                      const uint8_t * __restrict__ wb, const uint8_t * __restrict__ auxb,
                                      const __half * __restrict__ x,
                                      __nv_bfloat16 * __restrict__ ya, __nv_bfloat16 * __restrict__ yb,
                                      int rows, int k, const int * __restrict__ ids, int topk, bool per_expert) {
    const int a = blockIdx.y;
    const int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    const int lane = threadIdx.x & 31;
    const int e = ids[a];
    if (row >= rows || e < 0) return;
    const bool second = blockIdx.z != 0;
    const uint8_t * w = second ? wb : wa;
    const uint8_t * aux = second ? auxb : auxa;
    __nv_bfloat16 * y = second ? yb : ya;
    const int nb = k >> 5;
    const size_t row_idx = size_t(e) * size_t(rows) + size_t(row);
    const uint4 * wr = reinterpret_cast<const uint4 *>(w + row_idx * (size_t(k) >> 1));
    const uint8_t * sr = aux + row_idx * size_t(nb);
    const __half * xr = x + size_t(per_expert ? a : a / topk) * size_t(k);
    float acc = 0.f;
    for (int b = lane; b < nb; b += 32) {
        const uint4 q = __ldg(wr + b);
        const float d = e8m0_mxfp4(__ldg(sr + b));
        acc += dot32_mxfp4(q, d, xr + (b << 5));
    }
    for (int o = 16; o; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if (lane == 0) y[size_t(a) * size_t(rows) + size_t(row)] = __float2bfloat16(acc);
}

// Deduplicated expert matvec across up to kDedupCols (8) tokens sharing the same expert.
// Bit-identical to mxfp4_expert_matvec_k: same per-lane block walk and warp reduction per column.
__global__ void mxfp4_expert_matvec_dedup_k(const uint8_t * __restrict__ wa, const uint8_t * __restrict__ auxa,
                                            const uint8_t * __restrict__ wb, const uint8_t * __restrict__ auxb,
                                            const __half * __restrict__ x,
                                            __nv_bfloat16 * __restrict__ ya, __nv_bfloat16 * __restrict__ yb,
                                            int rows, int k, const int * __restrict__ dmap, int groups) {
    const int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    const int lane = threadIdx.x & 31;
    if (row >= rows) return;
    const bool second = blockIdx.z != 0;
    const uint8_t * w = second ? wb : wa;
    const uint8_t * aux = second ? auxb : auxa;
    __nv_bfloat16 * y = second ? yb : ya;
    const int nb = k >> 5;
    for (int gi = int(blockIdx.y); gi < groups; gi += int(gridDim.y)) {
        const int * rec = dmap + int64_t(gi) * tqllm_cuda::kDedupStride;
        const int e = rec[0];
        if (e < 0) return;
        const int nc = min(rec[1], tqllm_cuda::kDedupCols);
        if (nc <= 0) continue;
        const size_t row_idx = size_t(e) * size_t(rows) + size_t(row);
        const uint4 * wr = reinterpret_cast<const uint4 *>(w + row_idx * (size_t(k) >> 1));
        const uint8_t * sr = aux + row_idx * size_t(nb);
        if (nc == 1) {
            const __half * xr = x + size_t(rec[2]) * size_t(k);
            float acc0 = 0.f;
            for (int b = lane; b < nb; b += 32) {
                const uint4 q = __ldg(wr + b);
                const float d = e8m0_mxfp4(__ldg(sr + b));
                acc0 += dot32_mxfp4(q, d, xr + (b << 5));
            }
            for (int o = 16; o; o >>= 1) acc0 += __shfl_xor_sync(0xffffffffu, acc0, o);
            if (lane == 0) {
                const int out_row = rec[2 + tqllm_cuda::kDedupCols];
                y[size_t(out_row) * size_t(rows) + size_t(row)] = __float2bfloat16(acc0);
            }
            continue;
        }
        int in_cols[tqllm_cuda::kDedupCols];
#pragma unroll
        for (int c = 0; c < tqllm_cuda::kDedupCols; ++c) in_cols[c] = (c < nc) ? rec[2 + c] : 0;
        float acc[tqllm_cuda::kDedupCols] = {};
        for (int b = lane; b < nb; b += 32) {
            const uint4 q = __ldg(wr + b);
            const float d = e8m0_mxfp4(__ldg(sr + b));
            __half2 wu[16];
            mxfp4_unpack32(q, wu);
            const int col = b << 5;
#pragma unroll
            for (int c = 0; c < tqllm_cuda::kDedupCols; ++c) {
                if (c < nc) acc[c] += dot32_unpacked(wu, d, x + size_t(in_cols[c]) * size_t(k) + col);
            }
        }
#pragma unroll
        for (int c = 0; c < tqllm_cuda::kDedupCols; ++c) {
            if (c < nc) {
                float v = acc[c];
                for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
                if (lane == 0) {
                    const int out_row = rec[2 + tqllm_cuda::kDedupCols + c];
                    y[size_t(out_row) * size_t(rows) + size_t(row)] = __float2bfloat16(v);
                }
            }
        }
    }
}

template <bool F32>
void launch_matvec(const uint8_t * w, const uint8_t * aux, const __half * x, void * y, int rows, int k, int n, cudaStream_t s, int ldy) {
    const dim3 grid(unsigned((rows + 3) / 4)), block(128);
    switch (n) {
        case 1: mxfp4_matvec_k<1, F32><<<grid, block, 0, s>>>(w, aux, x, y, rows, k, ldy); break;
        case 2: mxfp4_matvec_k<2, F32><<<grid, block, 0, s>>>(w, aux, x, y, rows, k, ldy); break;
        case 3: mxfp4_matvec_k<3, F32><<<grid, block, 0, s>>>(w, aux, x, y, rows, k, ldy); break;
        case 4: mxfp4_matvec_k<4, F32><<<grid, block, 0, s>>>(w, aux, x, y, rows, k, ldy); break;
        case 5: mxfp4_matvec_k<5, F32><<<grid, block, 0, s>>>(w, aux, x, y, rows, k, ldy); break;
        case 6: mxfp4_matvec_k<6, F32><<<grid, block, 0, s>>>(w, aux, x, y, rows, k, ldy); break;
        case 7: mxfp4_matvec_k<7, F32><<<grid, block, 0, s>>>(w, aux, x, y, rows, k, ldy); break;
        case 8: mxfp4_matvec_k<8, F32><<<grid, block, 0, s>>>(w, aux, x, y, rows, k, ldy); break;
        default: throw std::invalid_argument("mxfp4_matvec: batch width out of range");
    }
}

}  // namespace

namespace tqllm_cuda {

void mxfp4_matvec(const void * w, const void * aux, const __half * x, void * y, bool f32_out,
                  int rows, int k, int n, cudaStream_t s, int ldy) {
    if (!w || !aux || !x || !y || rows <= 0 || k <= 0 || (k & 31) || n <= 0)
        throw std::invalid_argument("mxfp4_matvec: invalid shape");
    if (!ldy) ldy = rows;
    const auto * wp = static_cast<const uint8_t *>(w);
    const auto * ap = static_cast<const uint8_t *>(aux);
    for (int c = 0; c < n; c += 8) {
        const int b = (n - c < 8) ? (n - c) : 8;
        void * yc = f32_out ? static_cast<void *>(static_cast<float *>(y) + size_t(c) * size_t(ldy))
                            : static_cast<void *>(static_cast<__nv_bfloat16 *>(y) + size_t(c) * size_t(ldy));
        if (f32_out) launch_matvec<true>(wp, ap, x + size_t(c) * size_t(k), yc, rows, k, b, s, ldy);
        else launch_matvec<false>(wp, ap, x + size_t(c) * size_t(k), yc, rows, k, b, s, ldy);
    }
}

void mxfp4_dequant_h(const void * w, const void * aux, __half * out, int rows, int k, cudaStream_t s) {
    if (!w || !aux || !out || rows <= 0 || k <= 0 || (k & 31))
        throw std::invalid_argument("mxfp4_dequant_h: invalid shape");
    const size_t nb = size_t(rows) * size_t(k >> 5);
    const unsigned grid = unsigned(nb < 65535u * 256u ? (nb + 255u) / 256u : 65535u);
    mxfp4_dequant_h_k<<<grid, 256, 0, s>>>(static_cast<const uint8_t *>(w), static_cast<const uint8_t *>(aux), out, nb);
}

void mxfp4_expert_matvec(const void * w, const void * aux, const __half * x, __nv_bfloat16 * y,
                         int rows, int k, const int * ids, int n, int topk, bool per_expert_input, cudaStream_t s) {
    if (!w || !aux || !x || !y || !ids || rows <= 0 || k <= 0 || (k & 31) || n <= 0 || topk <= 0)
        throw std::invalid_argument("mxfp4_expert_matvec: invalid shape");
    if (int64_t(n) * topk > 65535)
        throw std::invalid_argument("mxfp4_expert_matvec: n * topk exceeds the grid limit");
    const dim3 grid(unsigned((rows + 3) / 4), unsigned(n * topk), 1u);
    mxfp4_expert_matvec_k<<<grid, 128, 0, s>>>(
        static_cast<const uint8_t *>(w), static_cast<const uint8_t *>(aux), nullptr, nullptr,
        x, y, nullptr, rows, k, ids, topk, per_expert_input);
}

void mxfp4_expert_matvec2(const void * wa, const void * auxa, const void * wb, const void * auxb,
                          const __half * x, __nv_bfloat16 * ya, __nv_bfloat16 * yb,
                          int rows, int k, const int * ids, int n, int topk, cudaStream_t s) {
    if (!wa || !auxa || !wb || !auxb || !x || !ya || !yb || !ids || rows <= 0 || k <= 0 || (k & 31) || n <= 0 || topk <= 0)
        throw std::invalid_argument("mxfp4_expert_matvec2: invalid shape");
    if (int64_t(n) * topk > 65535)
        throw std::invalid_argument("mxfp4_expert_matvec2: n * topk exceeds the grid limit");
    const dim3 grid(unsigned((rows + 3) / 4), unsigned(n * topk), 2u);
    mxfp4_expert_matvec_k<<<grid, 128, 0, s>>>(
        static_cast<const uint8_t *>(wa), static_cast<const uint8_t *>(auxa),
        static_cast<const uint8_t *>(wb), static_cast<const uint8_t *>(auxb),
        x, ya, yb, rows, k, ids, topk, false);
}

void mxfp4_expert_matvec_dedup(const void * w, const void * aux, const __half * x, __nv_bfloat16 * y,
                               int rows, int k, const int * dmap, int groups, cudaStream_t s) {
    if (!w || !aux || !x || !y || !dmap || rows <= 0 || k <= 0 || (k & 31) || groups <= 0)
        throw std::invalid_argument("mxfp4_expert_matvec_dedup: invalid shape");
    const int gy = groups < kDedupGridGroups ? groups : kDedupGridGroups;
    const dim3 grid(unsigned((rows + 3) / 4), unsigned(gy), 1u);
    mxfp4_expert_matvec_dedup_k<<<grid, 128, 0, s>>>(
        static_cast<const uint8_t *>(w), static_cast<const uint8_t *>(aux), nullptr, nullptr,
        x, y, nullptr, rows, k, dmap, groups);
}

void mxfp4_expert_matvec_dedup2(const void * wa, const void * auxa, const void * wb, const void * auxb,
                                const __half * x, __nv_bfloat16 * ya, __nv_bfloat16 * yb,
                                int rows, int k, const int * dmap, int groups, cudaStream_t s) {
    if (!wa || !auxa || !wb || !auxb || !x || !ya || !yb || !dmap || rows <= 0 || k <= 0 || (k & 31) || groups <= 0)
        throw std::invalid_argument("mxfp4_expert_matvec_dedup2: invalid shape");
    const int gy = groups < kDedupGridGroups ? groups : kDedupGridGroups;
    const dim3 grid(unsigned((rows + 3) / 4), unsigned(gy), 2u);
    mxfp4_expert_matvec_dedup_k<<<grid, 128, 0, s>>>(
        static_cast<const uint8_t *>(wa), static_cast<const uint8_t *>(auxa),
        static_cast<const uint8_t *>(wb), static_cast<const uint8_t *>(auxb),
        x, ya, yb, rows, k, dmap, groups);
}

}  // namespace tqllm_cuda
