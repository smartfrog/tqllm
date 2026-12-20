// Tensor-Core DSA & quantized slab/MMQ kernel unit tests for NemoChonk (split from tests/nemochonk_cuda.cpp):
//   - BF16 Tensor-Core Lightning Indexer (idx_h in {4, 8}, prefill n > 8)
//   - Exact FP32-query verify == single-token decode parity at 32K+ context (n in {2, 4, 8} vs n == 1)
//   - BF16 Tensor-Core Sparse & Dense NoPE MQA (n_head in {16, 32}, head_dim=256, masked -1 slots, NaN safety)
//   - WeightFormat::dequant_rows_h() bit-exactness/validation + IQ2_XXS MMQ GEMM + attach_mmq_scratch()
#include "nemochonk_cuda_test_util.hpp"
#include "nemochonk_kernels.cuh"
#include "nemochonk_super_work.hpp"

#include "cpu_kquant.hpp"
#include "gguf.hpp"
#include "host_expert_tier.hpp"
#include "mxfp4_live_map.hpp"
#include "quant_kernels.cuh"
#include "tq3_expert_cache.hpp"
#include "weight_format.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <utility>
#include <vector>

using namespace tqllm;
using namespace tqllm::nemochonk_cuda;
using nemochonk_cuda_test::DevBuf;
using nemochonk_cuda_test::max_diff;
using nemochonk_cuda_test::Rng;
using nemochonk_cuda_test::round_bf16;

namespace {

void test_dsa_indexer_tensor_core() {
    Rng rng{0x9e3779b97f4a7c15ull};
    constexpr int idx_d = 128;

    for (int idx_h : {4, 8}) {
        const float w_scale = 1.0f / std::sqrt(float(idx_h * idx_d));
        for (int n_tok : {9, 17, 32}) {
            const int seq = 197;  // odd, crosses 3x64 key tiles and straddles causal diagonal
            const int pos = seq - n_tok;
            const int top_k = 32;
            auto ik_all = rng.vec(size_t(seq * idx_d), 0.35f);
            for (int j = 60; j < 72; ++j) std::fill_n(ik_all.data() + size_t(j * idx_d), idx_d, 0.0f);
            const auto iq = rng.vec(size_t(n_tok * idx_h * idx_d), 0.35f);
            const auto iw = rng.vec(size_t(n_tok * idx_h), 0.6f);

            std::vector<float> ik_bf(ik_all.size()), iq_bf(iq.size());
            for (size_t i = 0; i < ik_all.size(); ++i) ik_bf[i] = round_bf16(ik_all[i]);
            for (size_t i = 0; i < iq.size(); ++i) iq_bf[i] = round_bf16(iq[i]);

            std::vector<float> ref_sc(size_t(n_tok * seq));
            std::vector<int> ref_topk(size_t(n_tok * top_k));
            for (int t = 0; t < n_tok; ++t) {
                const int vlen = pos + t + 1;
                std::vector<std::pair<float, int>> scored(static_cast<size_t>(vlen));
                for (int j = 0; j < seq; ++j) {
                    if (j >= vlen) {
                        ref_sc[size_t(t * seq + j)] = -3.402823466e+38f;
                        continue;
                    }
                    float tot = 0.0f;
                    for (int h = 0; h < idx_h; ++h) {
                        float dot = 0.0f;
                        for (int d = 0; d < idx_d; ++d)
                            dot += iq_bf[size_t((t * idx_h + h) * idx_d + d)] * ik_bf[size_t(j * idx_d + d)];
                        if (dot > 0.0f) tot += dot * (iw[size_t(t * idx_h + h)] * w_scale);
                    }
                    ref_sc[size_t(t * seq + j)] = tot;
                    scored[size_t(j)] = {tot, j};
                }
                std::stable_sort(scored.begin(), scored.end(), [](const auto & a, const auto & b) {
                    if (a.first != b.first) return a.first > b.first;
                    return a.second < b.second;
                });
                int * rk = ref_topk.data() + size_t(t * top_k);
                for (int i = 0; i < top_k; ++i) rk[i] = scored[size_t(i)].second;
                std::sort(rk, rk + top_k);
            }

            DevBuf<float> d_ik(ik_all.size()), d_iq(iq.size()), d_iw(iw.size()), d_sc(ref_sc.size());
            DevBuf<__nv_bfloat16> d_ikc(ik_all.size());
            DevBuf<int> d_topk(ref_topk.size());
            d_ik.upload(ik_all); d_iq.upload(iq); d_iw.upload(iw);
            dsa_kv_write(d_ik.p, d_ik.p, d_ik.p, d_ikc.p, d_ikc.p, d_ikc.p, idx_d, idx_d, 0, seq, nullptr);
            dsa_indexer_topk(d_iq.p, d_iw.p, d_ikc.p, d_sc.p, d_topk.p, idx_h, idx_d, pos, n_tok, top_k, nullptr);
            CHECK(cudaDeviceSynchronize() == cudaSuccess);

            const auto got_sc = d_sc.download(ref_sc.size());
            double max_valid_diff = 0.0;
            for (int t = 0; t < n_tok; ++t) {
                const int vlen = pos + t + 1;
                for (int j = 0; j < seq; ++j) {
                    const float a = got_sc[size_t(t * seq + j)];
                    const float b = ref_sc[size_t(t * seq + j)];
                    if (j >= vlen) {
                        CHECK(a == b);
                    } else {
                        max_valid_diff = std::max(max_valid_diff, std::fabs(double(a) - double(b)));
                    }
                }
            }
            CHECK(max_valid_diff < 1e-5);
            CHECK(d_topk.download(ref_topk.size()) == ref_topk);
        }
        std::fprintf(stderr, "nemochonk-cuda: DSA TC128x%d (n=9,17,32, odd seq=197) EXACT\n", idx_h);
    }

    // Long-context 20003-token multi-block top-K with n=32 on Flash TC128x8
    const int long_seq = 20003, ln = 32, lk = 2048;
    std::vector<float> l_ik(size_t(long_seq * idx_d));
    for (int j = 0; j < long_seq; ++j) {
        const bool z = (j >= 2000 && j < 4500);
        for (int d = 0; d < idx_d; ++d) l_ik[size_t(j * idx_d + d)] = z ? 0.0f : (0.3f * std::sin(float(j * 5 + d * 11) * 0.01f));
    }
    const auto l_iq = rng.vec(size_t(ln * 8 * idx_d), 0.3f);
    const auto l_iw = rng.vec(size_t(ln * 8), 0.5f);
    DevBuf<float> dl_ik(l_ik.size()), dl_iq(l_iq.size()), dl_iw(l_iw.size()), dl_sc(size_t(ln * long_seq));
    DevBuf<__nv_bfloat16> dl_ikc(l_ik.size());
    DevBuf<int> dl_1b(size_t(ln * lk)), dl_mb(size_t(ln * lk));
    DevBuf<uint32_t> dl_scr(size_t(ln * kDsaTopkScratchStride));
    dl_ik.upload(l_ik); dl_iq.upload(l_iq); dl_iw.upload(l_iw);
    dsa_kv_write(dl_ik.p, dl_ik.p, dl_ik.p, dl_ikc.p, dl_ikc.p, dl_ikc.p, idx_d, idx_d, 0, long_seq, nullptr);
    dsa_indexer_topk(dl_iq.p, dl_iw.p, dl_ikc.p, dl_sc.p, dl_1b.p, 8, idx_d, long_seq - ln, ln, lk, nullptr, nullptr);
    dsa_indexer_topk(dl_iq.p, dl_iw.p, dl_ikc.p, dl_sc.p, dl_mb.p, 8, idx_d, long_seq - ln, ln, lk, nullptr, dl_scr.p);
    CHECK(cudaDeviceSynchronize() == cudaSuccess);
    CHECK(dl_1b.download(size_t(ln * lk)) == dl_mb.download(size_t(ln * lk)));
    std::fprintf(stderr, "nemochonk-cuda: DSA TC128x8 20K (n=32) multi-block topk=EXACT\n");

    // Long-context verify path (seq_len >= 32768, n in {2, 4, 8}): batched verify MUST match independent n=1
    // single-token decode BIT-IDENTICALLY (including a BF16-sensitive near-tie pair right at the top-K cutoff).
    const int v_seq = 32773, v_k = 2048;
    std::vector<float> v_ik(size_t(v_seq * idx_d), 0.0f);
    for (int j = 0; j < v_seq; ++j) {
        if (j < v_k - 1) {
            v_ik[size_t(j * idx_d)] = 2.0f;  // guaranteed top-(k-1) keys
        } else if (j == v_k - 1) {
            v_ik[size_t(j * idx_d + 0)] = 1.0f;  // k1 = (1, 0): FP32 > k2, BF16-q < k2
        } else if (j == v_k) {
            v_ik[size_t(j * idx_d + 0)] = 1.0f / 512.0f;  // k2 = (1/512, 1)
            v_ik[size_t(j * idx_d + 1)] = 1.0f;
        } else if (j >= 10000 && j < 13000) {
            // zero block
        } else {
            for (int d = 0; d < idx_d; ++d) v_ik[size_t(j * idx_d + d)] = 0.01f * std::sin(float(j * 3 + d * 7) * 0.01f);
        }
    }
    DevBuf<float> dv_ik(v_ik.size());
    DevBuf<__nv_bfloat16> dv_ikc(v_ik.size());
    dv_ik.upload(v_ik);
    dsa_kv_write(dv_ik.p, dv_ik.p, dv_ik.p, dv_ikc.p, dv_ikc.p, dv_ikc.p, idx_d, idx_d, 0, v_seq, nullptr);
    for (int vn : {2, 4, 8}) {
        const int v_pos = v_seq - vn;
        std::vector<float> v_iq(size_t(vn * 8 * idx_d), 0.0f);
        std::vector<float> v_iw(size_t(vn * 8), 0.0f);
        for (int t = 0; t < vn; ++t) {
            // Token 0 uses exact BF16-reversal probe q=(1 + 3/1024, 1); others use randomized FP32 queries.
            if (t == 0) {
                v_iq[size_t((t * 8 + 0) * idx_d + 0)] = 1.0f + 3.0f / 1024.0f;
                v_iq[size_t((t * 8 + 0) * idx_d + 1)] = 1.0f;
                v_iw[size_t(t * 8 + 0)] = 1.0f;
            } else {
                const auto qt = rng.vec(8 * idx_d, 0.3f);
                const auto wt = rng.vec(8, 0.5f);
                std::copy(qt.begin(), qt.end(), v_iq.begin() + ptrdiff_t(t * 8 * idx_d));
                std::copy(wt.begin(), wt.end(), v_iw.begin() + ptrdiff_t(t * 8));
            }
        }
        DevBuf<float> dv_iq(v_iq.size()), dv_iw(v_iw.size()), dv_sc(size_t(vn * v_seq));
        DevBuf<int> dv_1b(size_t(vn * v_k)), dv_mb(size_t(vn * v_k));
        DevBuf<uint32_t> dv_scr(size_t(vn * kDsaTopkScratchStride));
        dv_iq.upload(v_iq); dv_iw.upload(v_iw);
        dsa_indexer_topk(dv_iq.p, dv_iw.p, dv_ikc.p, dv_sc.p, dv_1b.p, 8, idx_d, v_pos, vn, v_k, nullptr, nullptr);
        dsa_indexer_topk(dv_iq.p, dv_iw.p, dv_ikc.p, dv_sc.p, dv_mb.p, 8, idx_d, v_pos, vn, v_k, nullptr, dv_scr.p);
        CHECK(cudaDeviceSynchronize() == cudaSuccess);
        const auto got_mb = dv_mb.download(size_t(vn * v_k));
        CHECK(dv_1b.download(size_t(vn * v_k)) == got_mb);
        const auto got_sc = dv_sc.download(size_t(vn * v_seq));
        // Compare every token t of the batched verify call bit-identically against independent n=1 decode!
        DevBuf<float> ds_sc{size_t(v_seq)};
        DevBuf<int> ds_tk{size_t(v_k)};
        DevBuf<uint32_t> ds_scr{size_t(kDsaTopkScratchStride)};
        for (int t = 0; t < vn; ++t) {
            const int single_len = v_pos + t + 1;
            dsa_indexer_topk(dv_iq.p + size_t(t * 8 * idx_d), dv_iw.p + size_t(t * 8),
                             dv_ikc.p, ds_sc.p, ds_tk.p, 8, idx_d, v_pos + t, 1, v_k, nullptr, ds_scr.p);
            CHECK(cudaDeviceSynchronize() == cudaSuccess);
            const auto solo_tk = ds_tk.download(size_t(v_k));
            const auto solo_sc = ds_sc.download(size_t(single_len));
            for (int i = 0; i < v_k; ++i) CHECK(got_mb[size_t(t * v_k + i)] == solo_tk[size_t(i)]);
            for (int j = 0; j < single_len; ++j) CHECK(got_sc[size_t(t * v_seq + j)] == solo_sc[size_t(j)]);
            if (t == 0) {
                // Cutoff-sensitive check: FP32 query must select k1 (v_k - 1), NOT k2 (v_k)!
                CHECK(std::binary_search(solo_tk.begin(), solo_tk.end(), v_k - 1));
                CHECK(!std::binary_search(solo_tk.begin(), solo_tk.end(), v_k));
            }
        }
    }
    std::fprintf(stderr, "nemochonk-cuda: DSA 32K+ verify (n=2,4,8) == n=1 decode BIT-EXACT\n");
}

void test_dsa_mqa_tensor_core() {
    Rng rng{0x9e3779b97f4a7c15ull};
    constexpr int head_dim = 256;
    const float scale = 1.0f / std::sqrt(float(head_dim));
    const int seq = 97, n_tok = 11, top_k = 73;
    const int pos_cross = 68;

    for (int n_head : {16, 32}) {
        for (int pos : {pos_cross, seq - n_tok}) {
            const int cur_seq = pos + n_tok;
            const auto k_all = rng.vec(size_t(cur_seq * head_dim), 0.35f);
            const auto v_all = rng.vec(size_t(cur_seq * head_dim), 0.35f);
            const auto q = rng.vec(size_t(n_tok * n_head * head_dim), 0.35f);

            std::vector<float> k_bf(k_all.size()), v_bf(v_all.size()), q_bf(q.size());
            for (size_t i = 0; i < k_all.size(); ++i) { k_bf[i] = round_bf16(k_all[i]); v_bf[i] = round_bf16(v_all[i]); }
            for (size_t i = 0; i < q.size(); ++i) q_bf[i] = round_bf16(q[i] * scale);

            std::vector<int> topk_ids(size_t(n_tok * top_k), -1);
            for (int t = 0; t < n_tok; ++t) {
                const int vlen = pos + t + 1;
                if (vlen > top_k) {
                    for (int i = 0; i < top_k; ++i) {
                        const bool mask_out = ((t & 1) && (i == 5 || i == top_k - 1));
                        topk_ids[size_t(t * top_k + i)] = mask_out ? -1 : ((i * 3 + t) % vlen);
                    }
                }
            }

            std::vector<float> ref_sparse(size_t(n_tok * n_head * head_dim), 0.0f);
            std::vector<float> ref_dense(size_t(n_tok * n_head * head_dim), 0.0f);
            for (int t = 0; t < n_tok; ++t) {
                const int vlen = pos + t + 1;
                const bool use_sp = (vlen > top_k);
                const int n_sel = use_sp ? top_k : vlen;
                for (int h = 0; h < n_head; ++h) {
                    const float * qh = q_bf.data() + size_t((t * n_head + h) * head_dim);
                    auto eval_ref = [&](bool sparse_mode, float * dst) {
                        const int cnt = sparse_mode ? n_sel : vlen;
                        std::vector<float> sc(static_cast<size_t>(cnt), -INFINITY);
                        float mx = -INFINITY;
                        for (int i = 0; i < cnt; ++i) {
                            const int j = (sparse_mode && use_sp) ? topk_ids[size_t(t * top_k + i)] : i;
                            if (j < 0) continue;
                            float dot = 0.0f;
                            for (int d = 0; d < head_dim; ++d) dot += qh[d] * k_bf[size_t(j * head_dim + d)];
                            sc[size_t(i)] = dot;
                            mx = std::max(mx, dot);
                        }
                        float sum = 0.0f;
                        std::vector<float> pw(static_cast<size_t>(cnt), 0.0f);
                        for (int i = 0; i < cnt; ++i) {
                            if (sc[size_t(i)] > -INFINITY) {
                                pw[size_t(i)] = std::exp(sc[size_t(i)] - mx);
                                sum += pw[size_t(i)];
                            }
                        }
                        for (int i = 0; i < cnt; ++i) {
                            const int j = (sparse_mode && use_sp) ? topk_ids[size_t(t * top_k + i)] : i;
                            if (j < 0 || pw[size_t(i)] == 0.0f) continue;
                            const float p_bf = round_bf16(pw[size_t(i)]);
                            for (int d = 0; d < head_dim; ++d) dst[d] += p_bf * v_bf[size_t(j * head_dim + d)];
                        }
                        const float inv = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
                        for (int d = 0; d < head_dim; ++d) dst[d] *= inv;
                    };
                    eval_ref(true, ref_sparse.data() + size_t((t * n_head + h) * head_dim));
                    eval_ref(false, ref_dense.data() + size_t((t * n_head + h) * head_dim));
                }
            }

            DevBuf<float> d_k(k_all.size()), d_v(v_all.size()), d_q(q.size());
            DevBuf<__nv_bfloat16> d_kc(k_all.size()), d_vc(v_all.size()), d_ikc(size_t(cur_seq * 128));
            DevBuf<int> d_topk(topk_ids.size());
            DevBuf<float> d_out_s(ref_sparse.size()), d_out_d(ref_dense.size());
            d_k.upload(k_all); d_v.upload(v_all); d_q.upload(q); d_topk.upload(topk_ids);

            dsa_kv_write(d_k.p, d_v.p, d_k.p, d_kc.p, d_vc.p, d_ikc.p, head_dim, 128, 0, cur_seq, nullptr);
            dsa_sparse_mqa(d_q.p, d_kc.p, d_vc.p, d_topk.p, d_out_s.p, n_head, head_dim, pos, n_tok, top_k, scale, nullptr);
            dsa_dense_mqa(d_q.p, d_kc.p, d_vc.p, d_out_d.p, n_head, head_dim, pos, n_tok, scale, nullptr);
            CHECK(cudaDeviceSynchronize() == cudaSuccess);

            const double ds = max_diff(ref_sparse, d_out_s.download(ref_sparse.size()));
            const double dd = max_diff(ref_dense, d_out_d.download(ref_dense.size()));
            CHECK(ds < 1e-3 && dd < 1e-3);
        }

        // NaN propagation check on one head of token 0 (other heads stay finite).
        auto q_nan = rng.vec(size_t(n_tok * n_head * head_dim), 0.25f);
        q_nan[size_t(3 * head_dim + 7)] = std::numeric_limits<float>::quiet_NaN();
        const auto k_s = rng.vec(size_t(40 * head_dim), 0.25f);
        const auto v_s = rng.vec(size_t(40 * head_dim), 0.25f);
        DevBuf<float> d_k(k_s.size()), d_v(v_s.size()), d_q(q_nan.size()), d_out(q_nan.size());
        DevBuf<__nv_bfloat16> d_kc(k_s.size()), d_vc(v_s.size()), d_ikc(size_t(40 * 128));
        d_k.upload(k_s); d_v.upload(v_s); d_q.upload(q_nan);
        dsa_kv_write(d_k.p, d_v.p, d_k.p, d_kc.p, d_vc.p, d_ikc.p, head_dim, 128, 0, 40, nullptr);
        dsa_dense_mqa(d_q.p, d_kc.p, d_vc.p, d_out.p, n_head, head_dim, 40 - n_tok, n_tok, scale, nullptr);
        CHECK(cudaDeviceSynchronize() == cudaSuccess);
        const auto got_nan = d_out.download(q_nan.size());
        for (int d = 0; d < head_dim; ++d) {
            CHECK(std::isnan(got_nan[size_t(3 * head_dim + d)]));
            CHECK(std::isfinite(got_nan[size_t(4 * head_dim + d)]));
        }
        std::fprintf(stderr, "nemochonk-cuda: DSA MQA TC (%dx256, n=%d, sparse+dense+masked+NaN) OK\n", n_head, n_tok);
    }
}

void test_dequant_rows_h_and_iq2xxs_mmq() {
    Rng rng{0xDEADBEEF42421234ull};
    cudaStream_t st = nullptr;
    CHECK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking) == cudaSuccess);
    std::vector<void *> dev_ptrs;
    struct FreeAll {
        std::vector<void *> & ptrs;
        cudaStream_t s;
        ~FreeAll() {
            for (void * p : ptrs) cudaFree(p);
            if (s) cudaStreamDestroy(s);
        }
    } guard{dev_ptrs, st};
    auto upload = [&](const void * src, size_t bytes) -> const void * {
        void * p = nullptr;
        CHECK(cudaMalloc(&p, bytes) == cudaSuccess);
        dev_ptrs.push_back(p);
        CHECK(cudaMemcpy(p, src, bytes, cudaMemcpyHostToDevice) == cudaSuccess);
        CHECK(cudaDeviceSynchronize() == cudaSuccess);
        return p;
    };

    // 1. dequant_rows_h bit-exactness vs dequant_h on IQ4L, K6/K6T, K5/K5T, Q8E/Q8ET, NVF4/NVF4T.
    constexpr int R = 64, C = 256;
    auto check_dq_rows = [&](Mat m, int expect_align) {
        CHECK(m.fmt && m.fmt->dequant_rows_h_align() == expect_align);
        DevBuf<__half> full(size_t(R) * size_t(C));
        m.fmt->dequant_h(m, full.p, st);
        CHECK(cudaStreamSynchronize(st) == cudaSuccess);
        std::vector<uint16_t> h_full(size_t(R) * size_t(C));
        CHECK(cudaMemcpy(h_full.data(), full.p, h_full.size() * 2u, cudaMemcpyDeviceToHost) == cudaSuccess);

        const int slab = std::max(16, expect_align);
        DevBuf<__half> part(size_t(slab) * size_t(C));
        std::vector<uint16_t> h_part(size_t(slab) * size_t(C));
        for (int r0 = 0; r0 < R; r0 += slab) {
            CHECK(m.fmt->dequant_rows_h(m, part.p, r0, slab, st));
            CHECK(cudaStreamSynchronize(st) == cudaSuccess);
            CHECK(cudaMemcpy(h_part.data(), part.p, h_part.size() * 2u, cudaMemcpyDeviceToHost) == cudaSuccess);
            CHECK(std::memcmp(h_part.data(), h_full.data() + size_t(r0) * size_t(C), h_part.size() * 2u) == 0);
        }
        if (expect_align == 1) {
            constexpr int u_r0 = 3, u_nr = 7;
            CHECK(m.fmt->dequant_rows_h(m, part.p, u_r0, u_nr, st));
            CHECK(cudaStreamSynchronize(st) == cudaSuccess);
            CHECK(cudaMemcpy(h_part.data(), part.p, size_t(u_nr) * size_t(C) * 2u, cudaMemcpyDeviceToHost) == cudaSuccess);
            CHECK(std::memcmp(h_part.data(), h_full.data() + size_t(u_r0) * size_t(C), size_t(u_nr) * size_t(C) * 2u) == 0);
        }
        // Reject invalid ranges, signed overflow, null pointers, missing aux, and unaligned tiled ranges.
        CHECK(!m.fmt->dequant_rows_h(m, part.p, -1, slab, st));
        CHECK(!m.fmt->dequant_rows_h(m, part.p, R, slab, st));
        CHECK(!m.fmt->dequant_rows_h(m, part.p, R - slab + 1, slab, st));
        CHECK(!m.fmt->dequant_rows_h(m, part.p, std::numeric_limits<int>::max() - 15, 16, st));
        CHECK(!m.fmt->dequant_rows_h(m, nullptr, 0, slab, st));
        Mat no_aux = m;
        no_aux.aux = nullptr;
        if (m.aux) CHECK(!m.fmt->dequant_rows_h(no_aux, part.p, 0, slab, st));
        if (expect_align == 16) {
            CHECK(!m.fmt->dequant_rows_h(m, part.p, 8, 16, st));
            CHECK(!m.fmt->dequant_rows_h(m, part.p, 0, 8, st));
        }
    };

    const uint16_t dh = __half_as_ushort(__float2half(0.015f));
    {  // IQ4_NL -> IQ4L
        const size_t nb = size_t(R) * size_t(C / 32);
        std::vector<char> raw(nb * 18u);
        for (size_t b = 0; b < nb; ++b) {
            std::memcpy(raw.data() + b * 18u, &dh, 2);
            for (size_t j = 2; j < 18u; ++j) raw[b * 18u + j] = char(rng.next() & 0xffu);
        }
        Mat m = weight_format(GGML_IQ4_NL)->load(raw, R, C, upload, st);
        check_dq_rows(m, 1);
    }
    {  // Q6_K -> K6 & K6T (DenseTiled)
        const size_t nb = size_t(R) * size_t(C / 256);
        std::vector<char> raw(nb * 210u);
        for (size_t b = 0; b < nb; ++b) {
            for (size_t j = 0; j < 208u; ++j) raw[b * 210u + j] = char(rng.next() & 0xffu);
            std::memcpy(raw.data() + b * 210u + 208u, &dh, 2);
        }
        Mat m = weight_format(GGML_Q6_K)->load(raw, R, C, upload, st);
        check_dq_rows(m, 1);
        // Malformed narrow width (cols=128 on 256-col K6) with null aux must be rejected cleanly.
        {
            Mat bad_w = m;
            bad_w.cols = 128;
            bad_w.aux = nullptr;
            DevBuf<__half> tmp(size_t(16) * 128u);
            CHECK(!m.fmt->dequant_rows_h(bad_w, tmp.p, 0, 16, st));
        }
        CHECK(tile_dense(m, st));
        check_dq_rows(m, 16);
    }
    {  // Q5_K -> K5 & K5T (DenseTiled)
        const size_t nb = size_t(R) * size_t(C / 256);
        std::vector<char> raw(nb * 176u);
        for (size_t b = 0; b < nb; ++b) {
            std::memcpy(raw.data() + b * 176u, &dh, 2);
            std::memcpy(raw.data() + b * 176u + 2u, &dh, 2);
            for (size_t j = 4; j < 176u; ++j) raw[b * 176u + j] = char(rng.next() & 0xffu);
        }
        Mat m = weight_format(GGML_Q5_K)->load(raw, R, C, upload, st);
        check_dq_rows(m, 1);
        CHECK(tile_dense(m, st));
        check_dq_rows(m, 16);
    }
    {  // Q8_0 -> Q8E & Q8ET (DenseTiled)
        const size_t nb = size_t(R) * size_t(C / 32);
        std::vector<char> raw(nb * 34u);
        for (size_t b = 0; b < nb; ++b) {
            std::memcpy(raw.data() + b * 34u, &dh, 2);
            for (size_t j = 2; j < 34u; ++j) raw[b * 34u + j] = char(int(rng.next() % 127u) - 63);
        }
        Mat m = weight_format(GGML_Q8_0)->expert_format()->load(raw, R, C, upload, st);
        check_dq_rows(m, 1);
        CHECK(tile_dense(m, st));
        check_dq_rows(m, 16);
    }
    {  // NVFP4G -> NVF4 & NVF4T (DenseTiled id=16)
        const size_t nb = size_t(R) * size_t(C / 128);
        std::vector<char> raw(nb * 76u);
        const float gs = 0.25f;
        for (size_t b = 0; b < nb; ++b) {
            std::memcpy(raw.data() + b * 76u, &gs, 4);
            for (size_t j = 4; j < 12u; ++j) raw[b * 76u + j] = char(0x38);  // E4M3 1.0
            for (size_t j = 12; j < 76u; ++j) raw[b * 76u + j] = char(rng.next() & 0xffu);
        }
        Mat m = weight_format(GGML_NVFP4G)->load(raw, R, C, upload, st);
        check_dq_rows(m, 1);
        CHECK(tile_dense(m, st));
        check_dq_rows(m, 16);
    }

    // 2. MMQ INT8 expert GEMM on IQ2_XXS (up + ClampedReluSqr + down) vs FP16 k_expert_gemm + attach_mmq_scratch.
    constexpr int E = 6, L = 256, F = 512, A_TOT = 48;
    const WeightFormat * wf_iq2 = expert_weight_format(GGML_IQ2_XXS);
    CHECK(wf_iq2 && wf_iq2->has_load_into());
    const WeightFormat * rf_iq2 = wf_iq2->runtime_expert_format();
    CHECK(rf_iq2 && tqllm_cuda::mmq_supports(rf_iq2->expert_kernel_id(), L) &&
          tqllm_cuda::mmq_supports(rf_iq2->expert_kernel_id(), F));
    tqllm_cuda::mmq_warm();

    auto pack_iq2_bank = [&](int rows, int cols) {
        const size_t raw_exp = size_t(rows) * size_t(cols / 256) * 66u;
        const size_t st_b = wf_iq2->row_bytes(cols) * size_t(rows);
        const size_t ax_b = wf_iq2->aux_row_bytes(cols) * size_t(rows);
        std::vector<char> raw(raw_exp), w_all(size_t(E) * st_b), a_all(size_t(E) * ax_b);
        for (int e = 0; e < E; ++e) {
            for (size_t b = 0; b < size_t(rows) * size_t(cols / 256); ++b) {
                std::memcpy(raw.data() + b * 66u, &dh, 2);
                for (size_t j = 2; j < 66u; ++j) raw[b * 66u + j] = char(rng.next() & 0xffu);
            }
            Mat tmp{};
            CHECK(wf_iq2->load_into(raw.data(), raw.size(), rows, cols,
                                    w_all.data() + size_t(e) * st_b, st_b,
                                    a_all.data() + size_t(e) * ax_b, ax_b, tmp));
        }
        return Mat{upload(w_all.data(), w_all.size()), GGML_IQ2_XXS, E * rows, cols,
                   upload(a_all.data(), a_all.size()), rf_iq2};
    };
    const Mat mu = pack_iq2_bank(F, L), md = pack_iq2_bank(L, F);

    std::vector<int> h_counts(E, 0);
    constexpr int kCap = 16;
    std::vector<int> h_groups(size_t(E) * size_t(kCap), 0);
    for (int a = 0; a < A_TOT; ++a) {
        const int e = (a * 5) % E;
        h_groups[size_t(e) * size_t(kCap) + size_t(h_counts[size_t(e)]++)] = a;
    }
    const auto h_xf = rng.vec(size_t(A_TOT) * size_t(L), 0.8f);
    std::vector<__half> h_x(h_xf.size());
    for (size_t i = 0; i < h_xf.size(); ++i) h_x[i] = __float2half(h_xf[i]);

    DevBuf<int> d_counts(E), d_groups(h_groups.size());
    DevBuf<__half> d_x(h_x.size()), d_act_ref(size_t(A_TOT) * size_t(F)), d_act_mmq(size_t(A_TOT) * size_t(F));
    DevBuf<__nv_bfloat16> d_up_ref(size_t(A_TOT) * size_t(F)), d_up_mmq(size_t(A_TOT) * size_t(F));
    DevBuf<__nv_bfloat16> d_dn_ref(size_t(A_TOT) * size_t(L)), d_dn_mmq(size_t(A_TOT) * size_t(L));
    d_counts.upload(h_counts); d_groups.upload(h_groups); d_x.upload(h_x);
    CHECK(cudaDeviceSynchronize() == cudaSuccess);  // order default-stream pageable uploads before non-blocking `st`

    CHECK(mu.fmt->expert_gemm_with_host_counts(mu, d_x.p, d_up_ref.p, F, d_counts.p, h_counts.data(),
                                               d_groups.p, kCap, E, 1, true, st));
    clamped_relu_sqr_bf16_to_half(d_up_ref.p, d_act_ref.p, A_TOT * F, 16.0f, st);
    CHECK(md.fmt->expert_gemm_with_host_counts(md, d_act_ref.p, d_dn_ref.p, L, d_counts.p, h_counts.data(),
                                               d_groups.p, kCap, E, 1, true, st));

    const size_t need_mq = std::max(tqllm_cuda::mmq_act_bytes(A_TOT, L), tqllm_cuda::mmq_act_bytes(A_TOT, F));
    const int need_tiles = std::max(E, tqllm_cuda::mmq_device_tiles_bound(A_TOT, E, 8));
    nemochonk_detail::NemoChonkSuperWork sp;
    sp.attach_mmq_scratch(need_mq, need_tiles, nullptr, 0, need_mq + (size_t(16) << 20), size_t(1) << 20);
    CHECK(sp.mq_act != nullptr && sp.d_tiles != nullptr && sp.mq_act_bytes == need_mq && sp.tiles_cap == need_tiles);

    const int fid = rf_iq2->expert_kernel_id();
    const int mode = tqllm_cuda::mmq_act_layout(fid);
    tqllm_cuda::mmq_quantize_act(d_x.p, A_TOT, L, sp.mq_act, st, mode);
    CHECK(tqllm_cuda::mmq_expert_gemm(fid, static_cast<const uint8_t *>(mu.p), mu.aux, false, F, L,
                                      d_counts.p, h_counts.data(), d_groups.p, kCap, E, 1,
                                      sp.mq_act, A_TOT, d_up_mmq.p, sp.d_tiles, sp.tiles_cap, st));
    clamped_relu_sqr_bf16_to_half(d_up_mmq.p, d_act_mmq.p, A_TOT * F, 16.0f, st);
    tqllm_cuda::mmq_quantize_act(d_act_mmq.p, A_TOT, F, sp.mq_act, st, mode);
    CHECK(tqllm_cuda::mmq_expert_gemm(fid, static_cast<const uint8_t *>(md.p), md.aux, false, L, F,
                                      d_counts.p, h_counts.data(), d_groups.p, kCap, E, 1,
                                      sp.mq_act, A_TOT, d_dn_mmq.p, sp.d_tiles, sp.tiles_cap, st));
    CHECK(cudaStreamSynchronize(st) == cudaSuccess);

    auto dn_ref = d_dn_ref.download(size_t(A_TOT) * size_t(L));
    auto dn_mmq = d_dn_mmq.download(size_t(A_TOT) * size_t(L));
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < dn_ref.size(); ++i) {
        const double a = __bfloat162float(dn_ref[i]), b = __bfloat162float(dn_mmq[i]);
        CHECK(std::isfinite(a) && std::isfinite(b));
        dot += a * b; na += a * a; nb += b * b;
    }
    const double cos = dot / (std::sqrt(na) * std::sqrt(nb));
    CHECK(na > 0.0 && nb > 0.0 && cos > 0.998);
    // Aliasing & headroom checks:
    //  a) Full sub-alias (alias fits aligned_mq + tiles_b): 0 allocations even when free_v == 0.
    {
        const size_t big_alias = ((need_mq + 255u) & ~size_t(255u)) + size_t(need_tiles) * sizeof(int2);
        DevBuf<char> alias_buf(big_alias);
        nemochonk_detail::NemoChonkSuperWork sp_sub;
        sp_sub.attach_mmq_scratch(need_mq, need_tiles, alias_buf.p, big_alias, 0, size_t(64) << 20);
        CHECK(sp_sub.mq_act == alias_buf.p && !sp_sub.mq_act_mem && !sp_sub.d_tiles_mem && sp_sub.d_tiles != nullptr);
    }
    //  b) mq-only alias with insufficient headroom for d_tiles: rejected cleanly.
    {
        nemochonk_detail::NemoChonkSuperWork sp_tight;
        sp_tight.attach_mmq_scratch(need_mq, need_tiles, sp.mq_act, need_mq, 0, size_t(64) << 20);
        CHECK(sp_tight.mq_act == nullptr && sp_tight.d_tiles == nullptr);
    }
    //  c) mq-only alias with headroom for d_tiles: aliases mq_act and allocates d_tiles.
    {
        nemochonk_detail::NemoChonkSuperWork sp_alias;
        const size_t pad = size_t(64) << 20;
        sp_alias.attach_mmq_scratch(need_mq, need_tiles, sp.mq_act, need_mq,
                                    pad + size_t(need_tiles) * sizeof(int2), pad);
        CHECK(sp_alias.mq_act == sp.mq_act && !sp_alias.mq_act_mem && sp_alias.d_tiles_mem && sp_alias.d_tiles != nullptr);
    }
    //  d) Non-alias with tight headroom: rejected cleanly.
    {
        nemochonk_detail::NemoChonkSuperWork sp_no_room;
        sp_no_room.attach_mmq_scratch(need_mq, need_tiles, nullptr, 0, need_mq, size_t(1) << 20);
        CHECK(sp_no_room.mq_act == nullptr && sp_no_room.d_tiles == nullptr);
    }
    std::fprintf(stderr, "nemochonk-cuda: dequant_rows_h (IQ4L/K6/K6T/K5/K5T/Q8E/Q8ET/NVF4/NVF4T) & IQ2_XXS MMQ GEMM cos=%.6f OK\n", cos);
}

void test_mxfp4_ragged_gpu_kernels_and_cache() {
    Rng rng{0x51A7F00DCAFE1234ull};
    cudaStream_t st = nullptr, ms = nullptr;
    CHECK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking) == cudaSuccess);
    CHECK(cudaStreamCreateWithFlags(&ms, cudaStreamNonBlocking) == cudaSuccess);
    struct StreamGuard {
        cudaStream_t a, b;
        ~StreamGuard() {
            if (b) cudaStreamDestroy(b);
            if (a) cudaStreamDestroy(a);
        }
    } sg{st, ms};

    constexpr int H = 256, F = 512, G = F / 32, G_IN = H / 32;
    const size_t uw = size_t(F) * size_t(H / 2), ua = size_t(F) * size_t(G_IN);
    const size_t dw = size_t(H) * size_t(F / 2), da = size_t(H) * size_t(G);
    const size_t full_b = uw + ua + dw + da;

    auto make_raw_up = [&](const std::vector<uint8_t> & live) {
        std::vector<uint8_t> raw(size_t(F) * size_t(G_IN) * 17u, 0u);
        for (int r = 0; r < F; ++r) {
            for (int g = 0; g < G_IN; ++g) {
                uint8_t * blk = raw.data() + (size_t(r) * size_t(G_IN) + size_t(g)) * 17u;
                blk[0] = uint8_t(121u + ((r + g) & 3));
                for (int j = 0; j < 16; ++j)
                    blk[1 + j] = live[size_t(r)] ? uint8_t(rng.next() & 0xFFu) : uint8_t(0x80u);
            }
        }
        return raw;
    };
    auto make_raw_dn = [&](const std::vector<uint8_t> & live) {
        std::vector<uint8_t> raw(size_t(H) * size_t(G) * 17u, 0u);
        for (int r = 0; r < H; ++r) {
            for (int g = 0; g < G; ++g) {
                uint8_t * blk = raw.data() + (size_t(r) * size_t(G) + size_t(g)) * 17u;
                blk[0] = uint8_t(121u + ((r + g) & 3));
                for (int j = 0; j < 16; ++j) {
                    auto nib = [&](int c) -> uint8_t {
                        if (!live[size_t(c)]) return ((r + c) & 1) ? 0x8u : 0x0u;
                        return uint8_t(((rng.next() & 1u) << 3) | (1u + (rng.next() % 7u)));
                    };
                    blk[1 + j] = uint8_t(nib(g * 32 + j) | (nib(g * 32 + j + 16) << 4));
                }
            }
        }
        return raw;
    };
    auto split_row_major = [](const std::vector<uint8_t> & raw, int rows, int cols,
                              std::vector<uint8_t> & w, std::vector<uint8_t> & a) {
        const int ng = cols / 32;
        w.assign(size_t(rows) * size_t(cols / 2), 0u);
        a.assign(size_t(rows) * size_t(ng), 0u);
        for (int r = 0; r < rows; ++r) {
            for (int g = 0; g < ng; ++g) {
                const uint8_t * s = raw.data() + (size_t(r) * size_t(ng) + size_t(g)) * 17u;
                a[size_t(r) * size_t(ng) + size_t(g)] = s[0];
                std::memcpy(w.data() + (size_t(r) * size_t(ng) + size_t(g)) * 16u, s + 1, 16u);
            }
        }
    };

    // 1) Direct GPU expand + compact round-trip across f_live in {0, 37, 192, 512}.
    for (int target_live : {0, 37, 192, F}) {
        std::vector<uint8_t> live(F, 0u);
        for (int c = 0; c < target_live; ++c) live[size_t((c * 13 + 5) % F)] = 1u;
        const auto raw_up = make_raw_up(live);
        const auto raw_dn = make_raw_dn(live);
        std::vector<uint32_t> mask(G, 0u);
        std::vector<uint16_t> grp_beg(G + 1, 0u);
        const uint16_t fl = mxfp4_scan_down_live_mask(raw_dn.data(), H, F, mask.data(), grp_beg.data());
        CHECK(int(fl) == target_live);

        const size_t cuw = size_t(fl) * size_t(H / 2), cua = size_t(fl) * size_t(G_IN);
        const size_t cdw = size_t(fl) * size_t(H / 2);
        std::vector<uint8_t> cpu_cuw(std::max<size_t>(1, cuw), 0u), cpu_cua(std::max<size_t>(1, cua), 0u);
        std::vector<uint8_t> cpu_cdw(std::max<size_t>(1, cdw), 0u), cpu_cda(da, 0u);
        cpu::mxfp4_raw_up_compact_rows(raw_up.data(), H, 0, F, mask.data(), grp_beg.data(), cpu_cuw.data(), cpu_cua.data());
        cpu::mxfp4_raw_to_col_rows_ragged(raw_dn.data(), H, F, 0, H, mask.data(), grp_beg.data(), cpu_cdw.data(), cpu_cda.data());

        DevBuf<uint32_t> d_mask(G); d_mask.upload(mask);
        DevBuf<uint16_t> d_grp(G + 1); d_grp.upload(grp_beg);
        DevBuf<uint8_t> d_cuw(std::max<size_t>(1, cuw)), d_cua(std::max<size_t>(1, cua));
        DevBuf<uint8_t> d_cdw(std::max<size_t>(1, cdw)), d_cda(da);
        d_cuw.upload(cpu_cuw); d_cua.upload(cpu_cua); d_cdw.upload(cpu_cdw); d_cda.upload(cpu_cda);

        DevBuf<uint8_t> d_fuw(uw), d_fua(ua), d_fdw(dw), d_fda(da);
        CHECK(cudaMemsetAsync(d_fuw.p, 0xCC, uw, st) == cudaSuccess);
        CHECK(cudaMemsetAsync(d_fua.p, 0xCC, ua, st) == cudaSuccess);
        CHECK(cudaMemsetAsync(d_fdw.p, 0xCC, dw, st) == cudaSuccess);
        CHECK(cudaMemsetAsync(d_fda.p, 0xCC, da, st) == cudaSuccess);

        tqllm_cuda::mxfp4_up_expand(d_cuw.p, d_cua.p, d_mask.p, d_grp.p, d_fuw.p, d_fua.p, F, H, st);
        tqllm_cuda::mxfp4_col_to_row_expand(d_cdw.p, d_cda.p, d_mask.p, d_grp.p, d_fdw.p, d_fda.p, H, F, st);

        DevBuf<uint8_t> d_rt_uw(std::max<size_t>(1, cuw)), d_rt_ua(std::max<size_t>(1, cua));
        DevBuf<uint8_t> d_rt_dw(std::max<size_t>(1, cdw)), d_rt_da(da);
        tqllm_cuda::mxfp4_up_compact(d_fuw.p, d_fua.p, d_mask.p, d_grp.p, d_rt_uw.p, d_rt_ua.p, F, H, st);
        tqllm_cuda::mxfp4_row_to_col_compact(d_fdw.p, d_fda.p, d_mask.p, d_grp.p, d_rt_dw.p, d_rt_da.p, H, F, st);
        CHECK(cudaStreamSynchronize(st) == cudaSuccess);

        // Verify expanded full matrices: live values exact, dead values exact 0.
        std::vector<uint8_t> ref_uw, ref_ua, ref_dw, ref_da;
        split_row_major(raw_up, F, H, ref_uw, ref_ua);
        split_row_major(raw_dn, H, F, ref_dw, ref_da);
        const auto got_fuw = d_fuw.download(uw), got_fua = d_fua.download(ua);
        const auto got_fdw = d_fdw.download(dw), got_fda = d_fda.download(da);
        for (int r = 0; r < F; ++r) {
            if (live[size_t(r)]) {
                CHECK(std::memcmp(got_fuw.data() + size_t(r) * size_t(H / 2),
                                  ref_uw.data() + size_t(r) * size_t(H / 2), size_t(H / 2)) == 0);
                CHECK(std::memcmp(got_fua.data() + size_t(r) * size_t(G_IN),
                                  ref_ua.data() + size_t(r) * size_t(G_IN), size_t(G_IN)) == 0);
            } else {
                for (int j = 0; j < H / 2; ++j) CHECK(got_fuw[size_t(r) * size_t(H / 2) + size_t(j)] == 0u);
                for (int g = 0; g < G_IN; ++g) CHECK(got_fua[size_t(r) * size_t(G_IN) + size_t(g)] == 0u);
            }
        }
        CHECK(got_fda == ref_da);
        for (int r = 0; r < H; ++r) {
            for (int g = 0; g < G; ++g) {
                for (int j = 0; j < 16; ++j) {
                    const uint8_t gb = got_fdw[(size_t(r) * size_t(G) + size_t(g)) * 16u + size_t(j)];
                    const uint8_t rb = ref_dw[(size_t(r) * size_t(G) + size_t(g)) * 16u + size_t(j)];
                    const uint8_t exp_lo = live[size_t(g * 32 + j)] ? (rb & 0x0Fu) : 0u;
                    const uint8_t exp_hi = live[size_t(g * 32 + j + 16)] ? ((rb >> 4) & 0x0Fu) : 0u;
                    CHECK((gb & 0x0Fu) == exp_lo && ((gb >> 4) & 0x0Fu) == exp_hi);
                }
            }
        }
        // Verify GPU compact round-trip == CPU compact bit-for-bit.
        if (fl > 0) {
            CHECK(d_rt_uw.download(cuw) == cpu_cuw);
            CHECK(d_rt_ua.download(cua) == cpu_cua);
            CHECK(d_rt_dw.download(cdw) == cpu_cdw);
        }
        CHECK(d_rt_da.download(da) == cpu_cda);
    }

    // 2) MixedExpertCache + per-expert HostExpertTier + ragged H2D/D2H/drip/transient_scratch parity.
    constexpr int E = 12;
    std::vector<std::vector<uint8_t>> raw_ups(E), raw_dns(E);
    for (int e = 0; e < E; ++e) {
        std::vector<uint8_t> live(F, 0u);
        if (e == 0 || e == 1) {
            std::fill(live.begin(), live.end(), 1u);  // uncompacted outliers
        } else if (e == 2) {
            // 100% dead (f_live == 0)
        } else {
            const int nl = (e & 1) ? 160 : 256;
            for (int c = 0; c < nl; ++c) live[size_t((c * 7 + e) % F)] = 1u;
        }
        raw_ups[size_t(e)] = make_raw_up(live);
        raw_dns[size_t(e)] = make_raw_dn(live);
    }

    Mxfp4ScanLayerSource ssrc{};
    ssrc.layer_idx = 0;
    ssrc.eligible = true;
    ssrc.tensor_name = "blk.0.ffn_down_exps.weight";
    ssrc.full_slot_bytes = full_b;
    ssrc.custom_reader = [&](int e, uint8_t * dst, size_t bytes) {
        std::memcpy(dst, raw_dns[size_t(e)].data(), bytes);
        return true;
    };
    auto lmap = Mxfp4LiveMap::build({ssrc}, H, F, E, 2, 0.10, /*use_disk_cache=*/false);
    CHECK(lmap && lmap->any_compacted() && !lmap->is_compacted(0, 0) && lmap->is_compacted(0, 2) &&
          lmap->expert(0, 2)->f_live == 0 && lmap->is_compacted(0, 3));

    const auto ebytes = lmap->expert_block_bytes({full_b});
    const size_t chunk_b = size_t(4) << 20;  // 4 MiB pinned host chunk holds all 12 experts easily
    char * host_chunk = nullptr;
    CHECK(cudaMallocHost(&host_chunk, chunk_b) == cudaSuccess);
    struct HostFree {
        char * p;
        ~HostFree() { if (p) cudaFreeHost(p); }
    } hf{host_chunk};

    auto load_part = [&](int, int e, int part, char * dst, bool allow_col) {
        const auto * rm = allow_col ? lmap->expert(0, e) : nullptr;
        const bool is_rag = rm && rm->compacted();
        if (part == 0) {
            if (is_rag) {
                mxfp4_write_ragged_header(*rm, dst);
                cpu::mxfp4_raw_up_compact_rows(raw_ups[size_t(e)].data(), H, 0, F,
                                               rm->mask.data(), rm->grp_beg.data(),
                                               reinterpret_cast<uint8_t *>(dst + rm->up_w_off),
                                               reinterpret_cast<uint8_t *>(dst + rm->up_a_off));
            } else {
                std::vector<uint8_t> w, a;
                split_row_major(raw_ups[size_t(e)], F, H, w, a);
                std::memcpy(dst, w.data(), uw);
                std::memcpy(dst + uw, a.data(), ua);
            }
        } else {
            if (is_rag) {
                cpu::mxfp4_raw_to_col_rows_ragged(raw_dns[size_t(e)].data(), H, F, 0, H,
                                                  rm->mask.data(), rm->grp_beg.data(),
                                                  reinterpret_cast<uint8_t *>(dst + rm->dn_w_off),
                                                  reinterpret_cast<uint8_t *>(dst + rm->dn_a_off));
            } else if (allow_col) {
                cpu::mxfp4_raw_to_col_rows(raw_dns[size_t(e)].data(), H, F, 0, H,
                                           reinterpret_cast<uint8_t *>(dst + uw + ua),
                                           reinterpret_cast<uint8_t *>(dst + uw + ua + dw));
            } else {
                std::vector<uint8_t> w, a;
                split_row_major(raw_dns[size_t(e)], H, F, w, a);
                std::memcpy(dst + uw + ua, w.data(), dw);
                std::memcpy(dst + uw + ua + dw, a.data(), da);
            }
        }
    };

    HostExpertTier tier(1, E, {full_b}, ebytes, nullptr, 0,
                        [&](int l, int e, char * dst) { load_part(l, e, 0, dst, true); load_part(l, e, 1, dst, true); },
                        2, chunk_b, 1);
    tier.set_part_loader(2, [&](int l, int e, int p, char * dst) { load_part(l, e, p, dst, true); });
    tier.set_raw_part_loader([&](int l, int e, int p, char * dst) { load_part(l, e, p, dst, false); });
    tier.attach(0, host_chunk);

    MixedExpertCache::Source src = [&](int, int e) {
        std::array<ExpertPayload, 3> out{};
        out[1] = {GGML_MXFP4, {reinterpret_cast<const char *>(raw_ups[size_t(e)].data()), raw_ups[size_t(e)].size()}, {}};
        out[2] = {GGML_MXFP4, {reinterpret_cast<const char *>(raw_dns[size_t(e)].data()), raw_dns[size_t(e)].size()}, {}};
        return out;
    };

    MixedExpertCache ref_cache(1, E, H, F, E, size_t(32) << 20, src, st);
    MixedExpertCache rag_cache(1, E, H, F, 4, size_t(16) << 20, src, st);
    rag_cache.set_miss_stream(ms);
    rag_cache.set_host_tier(&tier, /*prefetch=*/false, /*copy_back=*/true, /*scan_bypass=*/false, /*decode_exclusive=*/false);
    rag_cache.set_host_tier_down_col_major(true);
    rag_cache.set_host_tier_mxfp4_ragged(lmap.get());
    CHECK(rag_cache.init_transient_scratch(8, full_b) > 0);

    const auto x_f = rng.vec(size_t(H), 0.5f);
    std::vector<__half> x_h(H);
    for (int i = 0; i < H; ++i) x_h[size_t(i)] = __float2half(x_f[size_t(i)]);
    DevBuf<__half> d_x(H), d_act(4u * size_t(F));
    DevBuf<__nv_bfloat16> d_up(4u * size_t(F)), d_dn_ref(4u * size_t(H)), d_dn_rag(4u * size_t(H));
    DevBuf<int> d_ids(4);
    d_x.upload(x_h);

    auto run_eval = [&](const Mat & u, const Mat & d, const std::vector<int> & slots, DevBuf<__nv_bfloat16> & out) {
        d_ids.upload(slots);
        u.fmt->expert_matvec(u, d_x.p, d_up.p, F, d_ids.p, 1, int(slots.size()), false, st);
        clamped_relu_sqr_bf16_to_half(d_up.p, d_act.p, int(slots.size()) * F, 16.0f, st);
        d.fmt->expert_matvec(d, d_act.p, out.p, H, d_ids.p, 1, int(slots.size()), true, st);
        CHECK(cudaStreamSynchronize(st) == cudaSuccess);
    };

    const std::vector<int> wave1{0, 2, 3, 4};
    const std::vector<int> wave2{5, 6, 7, 8};
    const auto ref_s1 = ref_cache.prepare_for_compute(0, wave1);
    run_eval(ref_cache.up(), ref_cache.down(), ref_s1, d_dn_ref);
    const auto h_ref1 = d_dn_ref.download(4u * size_t(H));

    // Wave 1 (H2D expand) -> Wave 2 (D2H compact evictions + H2D expand) -> Wave 1 again (re-promote from D2H-compacted RAM!).
    (void)rag_cache.prepare_for_compute(0, wave1);
    (void)rag_cache.prepare_for_compute(0, wave2);
    const auto rag_s1 = rag_cache.prepare_for_compute(0, wave1);
    run_eval(rag_cache.up(), rag_cache.down(), rag_s1, d_dn_rag);
    const auto h_rag1 = d_dn_rag.download(4u * size_t(H));
    CHECK(std::memcmp(h_rag1.data(), h_ref1.data(), h_ref1.size() * sizeof(__nv_bfloat16)) == 0);
    for (int i = 0; i < H; ++i) CHECK(__bfloat162float(h_rag1[size_t(H + i)]) == 0.0f);  // e=2 (f_live==0) exact 0

    // Drip async promote (tests promote_async_batch ragged D2H + H2D) + demote_bank via release_bank(0).
    CHECK(rag_cache.promote_async(0, {5, 6}) > 0);
    rag_cache.release_bank(0);
    const auto rag_s1_after_demote = rag_cache.prepare_for_compute(0, wave1);
    run_eval(rag_cache.up(), rag_cache.down(), rag_s1_after_demote, d_dn_rag);
    const auto h_rag1_dem = d_dn_rag.download(4u * size_t(H));
    CHECK(std::memcmp(h_rag1_dem.data(), h_ref1.data(), h_ref1.size() * sizeof(__nv_bfloat16)) == 0);

    // Transient scratch with mixed ptr_row_major = {0 (outlier col), 0 (f_live=0 rag), 0 (compacted rag), 1 (raw bypass)}.
    const std::vector<int> scr_e{0, 2, 3, 9};
    const auto ref_s_scr = ref_cache.prepare_for_compute(0, scr_e);
    run_eval(ref_cache.up(), ref_cache.down(), ref_s_scr, d_dn_ref);
    const auto h_ref_scr = d_dn_ref.download(4u * size_t(H));

    char * raw_bypass = nullptr;
    CHECK(cudaMallocHost(&raw_bypass, full_b) == cudaSuccess);
    HostFree hf_raw{raw_bypass};
    load_part(0, 9, 0, raw_bypass, false);
    load_part(0, 9, 1, raw_bypass, false);
    std::vector<const char *> ext_ptrs;
    std::vector<int> ext_blks;
    rag_cache.pin_host_tier_ram_hits_ext(0, {0, 2, 3}, ext_ptrs, ext_blks);
    CHECK(ext_ptrs.size() == 3 && ext_ptrs[0] && ext_ptrs[1] && ext_ptrs[2]);
    const std::vector<const char *> stg_ptrs{ext_ptrs[0], ext_ptrs[1], ext_ptrs[2], raw_bypass};
    const uint8_t stg_rm[4] = {0u, 0u, 0u, 1u};
    const auto sb = rag_cache.stage_transient_scratch(0, scr_e, stg_ptrs, /*group=*/0, stg_rm);
    rag_cache.wait_transient_scratch(0);
    run_eval(sb.up, sb.down, {sb.slot_base, sb.slot_base + 1, sb.slot_base + 2, sb.slot_base + 3}, d_dn_rag);
    rag_cache.release_transient_scratch(0);
    rag_cache.unpin_host_tier_ext(0, ext_blks);
    const auto h_rag_scr = d_dn_rag.download(4u * size_t(H));
    CHECK(std::memcmp(h_rag_scr.data(), h_ref_scr.data(), h_ref_scr.size() * sizeof(__nv_bfloat16)) == 0);

    rag_cache.clear();
    tier.complete(tier.mark() + 1);
    CHECK(tier.detach(0) == host_chunk);
    std::fprintf(stderr, "nemochonk-cuda: MXFP4 ragged GPU expand/compact & MixedExpertCache H2D/D2H/drip/scratch BIT-EXACT OK\n");
}

}  // namespace

void run_nemochonk_dsa_tc_tests() {
    test_dsa_indexer_tensor_core();
    test_dsa_mqa_tensor_core();
    test_dequant_rows_h_and_iq2xxs_mmq();
    test_mxfp4_ragged_gpu_kernels_and_cache();
}
