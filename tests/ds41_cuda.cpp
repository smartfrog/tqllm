#include "common_kernels.cuh"
#include "device_caps.hpp"
#include "ds41_fp4_kv.cuh"
#include "ds41_kernels.cuh"
#include "gguf.hpp"
#include "graph_capture.hpp"
#include "moe_common.cuh"
#include "quant_kernels.cuh"
#include "u4h_grouped_f32.hpp"
#include "weight_format.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

template<int hc, int T>
void test_hc_mixes(int iters) {
    constexpr int H = 131, dim = hc * H, n = (2 + hc) * hc;
    // Make both epsilons visible, especially the first row pass's additive epsilon.
    constexpr float rms_eps = 0.0625f, eps = 0.01f;
    struct Mixes {
        float h[T * dim], raw[T * n], scale[3], base[n];
        float pre[T * hc], post[T * hc], comb[T * hc * hc];
    };
    Mixes *x = nullptr;
    check(cudaMallocManaged(&x, sizeof(Mixes)));
    try {
        x->scale[0] = -0.75f;
        x->scale[1] = 1.25f;
        x->scale[2] = 0.875f;
        for (int i = 0; i < n; ++i) x->base[i] = 0.25f * std::cos(float(i));
        for (int i = 0; i < T * n; ++i) x->raw[i] = std::sin(float(i * 3 + 1));
        for (int i = 0; i < T * dim; ++i) x->h[i] = (1 + i / dim) * float(i % 31 - 15) / 32;
        std::fill_n(x->pre, T * hc, NAN);
        std::fill_n(x->post, T * hc, NAN);
        std::fill_n(x->comb, T * hc * hc, NAN);
        tqllm_cuda::ds41_hc_mixes(x->h, x->raw, x->scale, x->base, x->pre, x->post, x->comb,
                                 hc, H, iters, rms_eps, eps, T, nullptr);
        check(cudaDeviceSynchronize());

        for (int t = 0; t < T; ++t) {
            double ss = 0;
            for (int i = 0; i < dim; ++i) {
                const double v = x->h[t * dim + i];
                ss += v * v;
            }
            const double rms = std::sqrt(ss / dim + rms_eps);
            auto logit = [&](int i, int s) { return x->raw[t * n + i] / rms * x->scale[s] + x->base[i]; };
            auto expect = [&](const char *name, int i, float got, double want) {
                if (!(std::abs(got - want) < 1e-6))
                    throw std::runtime_error("hc=" + std::to_string(hc) + " iters=" + std::to_string(iters) +
                                             " token=" + std::to_string(t) + " wrong " + name + "[" + std::to_string(i) + "]");
            };
            for (int i = 0; i < hc; ++i) {
                expect("pre", i, x->pre[t * hc + i], 1 / (1 + std::exp(-logit(i, 0))) + eps);
                expect("post", i, x->post[t * hc + i], 2 / (1 + std::exp(-logit(hc + i, 1))));
            }

            // Bounded logits: exponentiate directly in double, then alternate rows and columns.
            double comb[hc][hc];
            for (int r = 0; r < hc; ++r)
                for (int c = 0; c < hc; ++c) comb[r][c] = std::exp(logit(2 * hc + r * hc + c, 2));
            for (int pass = 0; pass < 2 * iters; ++pass) {
                for (int i = 0; i < hc; ++i) {
                    auto at = [&](int j) -> double & { return pass % 2 ? comb[j][i] : comb[i][j]; };
                    double sum = pass == 0 ? 0 : eps;
                    for (int j = 0; j < hc; ++j) sum += at(j);
                    for (int j = 0; j < hc; ++j) at(j) = at(j) / sum + (pass == 0 ? eps : 0);
                }
            }
            for (int i = 0; i < hc * hc; ++i)
                expect("comb", i, x->comb[t * hc * hc + i], comb[i / hc][i % hc]);
        }
    } catch (...) {
        cudaFree(x);
        throw;
    }
    check(cudaFree(x));
}

void test_attention_across_ring_wrap() {
    constexpr int width = 64, window = 3, count = 4, capacity = window + count - 1;
    float *storage = nullptr;
    check(cudaMallocManaged(&storage, sizeof(float) * (capacity + 3 * count + 1) * width));
    try {
        float *ring = storage;
        float *rows = ring + capacity * width;
        float *queries = rows + count * width;
        float *output = queries + count * width;
        float *sink = output + count * width;
        constexpr int start = 7;
        for (int p = start - window + 1; p < start; ++p)
            for (int d = 0; d < width; ++d) ring[p % capacity * width + d] = float(p + d) / 32;
        for (int t = 0; t < count; ++t)
            for (int d = 0; d < width; ++d) {
                rows[t * width + d] = float(start + t + d) / 32;
                queries[t * width + d] = float(t - d) / 32;
            }
        *sink = -0.5f;
        tqllm_cuda::ds41_swa_write_ring(rows, ring, width, capacity, start, count, nullptr);
        tqllm_cuda::ds41_sparse_attn(queries, sink, ring, nullptr, nullptr, nullptr, output,
                                    1, width, window, capacity, start, 0, 0.125f, false, count, nullptr);
        check(cudaDeviceSynchronize());
        for (int t = 0; t < count; ++t) {
            std::vector<double> weights(window);
            double denom = std::exp(*sink);
            for (int j = 0; j < window; ++j) {
                const int p = start + t - window + 1 + j;
                double dot = 0;
                for (int d = 0; d < width; ++d) dot += queries[t * width + d] * (double(p + d) / 32);
                denom += weights[j] = std::exp(dot * 0.125);
            }
            for (int d = 0; d < width; ++d) {
                double expected = 0;
                for (int j = 0; j < window; ++j)
                    expected += weights[j] * double(start + t - window + 1 + j + d) / 32;
                if (!(std::abs(output[t * width + d] - expected / denom) < 1e-6))
                    throw std::runtime_error("sliding attention differs across a wrapped prefill chunk");
            }
        }
    } catch (...) {
        cudaFree(storage);
        throw;
    }
    check(cudaFree(storage));
}

void test_partial_warp_fp4() {
    constexpr int width = 16;
    float *data = nullptr;
    check(cudaMallocManaged(&data, width * sizeof(float)));
    data[0] = 1.40625f;
    for (int i = 1; i < width; ++i) data[i] = 0.29296875f;
    tqllm_cuda::ds41_fp4_round(data, 1, width, width, true, nullptr);
    check(cudaDeviceSynchronize());
    bool exact = data[0] == 1.40625f && data[15] == 0.234375f;
    check(cudaFree(data));
    if (!exact) throw std::runtime_error("partial warp FP4 does not round midpoint to even");
}

void test_sqrt_softplus_epsilon() {
    struct Route {
        float logits[2], weights[2];
        int ids[2];
    };
    Route *route = nullptr;
    check(cudaMallocManaged(&route, sizeof(Route)));
    route->logits[0] = route->logits[1] = -86.f;
    tqllm_cuda::moe_common::route_sqrt_softplus(route->logits, nullptr, route->ids, route->weights,
                                               2, 2, true, 1.f, nullptr, 1);
    check(cudaDeviceSynchronize());
    const double p = std::sqrt(std::log1p(std::exp(-86.0)));
    const double expected = p / (2 * p + 1e-20);
    const bool correct = route->ids[0] == 0 && route->ids[1] == 1 &&
                         std::abs(route->weights[0] - expected) < 1e-6 && route->weights[0] == route->weights[1];
    check(cudaFree(route));
    if (!correct) throw std::runtime_error("sqrt-softplus router lost its sum-plus-epsilon normalization");
}

enum class IndexCase { Plain, All, Sparse, Source, Ties };

template<int T, int pos0, int ratio, int stride, int blocks>
void test_indexer(IndexCase mode) {
    constexpr int H = 32, D = 128, B = 8, K = 512, guard = 16, rows = (pos0 + T) / ratio;
    constexpr int max_blocks = (stride + B - 1) / B;
    constexpr float canary = -0x1p100f;
    const bool masked = mode == IndexCase::All || mode == IndexCase::Sparse;
    const bool ties = mode == IndexCase::Ties;
    struct Result {
        float scores[size_t(T) * stride + 2 * guard], maxima[size_t(T) * max_blocks];
        uint8_t mask[size_t(T) * blocks];
        int ids[size_t(T) * K], counts[T];
    };
    struct Fixture {
        float q[size_t(T) * H * D], w[size_t(T) * H], keys[size_t(rows) * D];
        float padded_q[size_t(T) * (H + 1) * D], padded_w[size_t(T) * (H + 1)];
        Result got, ref;
    };
    Fixture *x = nullptr;
    check(cudaMallocManaged(&x, sizeof(Fixture)));
    try {
        for (size_t i = 0; i < size_t(T) * H * D; ++i) x->q[i] = ties ? 0.f : std::cos(float(i));
        for (size_t i = 0; i < size_t(T) * H; ++i) x->w[i] = ties ? 0.f : std::sin(float(i + 1)) / 64;
        for (size_t i = 0; i < size_t(rows) * D; ++i) x->keys[i] = ties ? 0.f : std::sin(float(i + 7));
        if (ties) {
            // A +0, a +inf, a tie spanning rank 512, then one ULP above it in lane 31's last term.
            x->q[H * D - 1] = x->w[H - 1] = 1.f;
            for (int k = 1; k < rows; ++k) x->keys[size_t(k) * D + D - 1] = 1.f;
            x->keys[2 * D - 1] = INFINITY;
            x->keys[size_t(rows) * D - 1] = 1.f + 0x1p-23f;
        } else if (mode == IndexCase::All) {
            // First score: (1 + 2^-24) - 1 rounds to +0; reversing the heads gives 2^-24.
            std::fill_n(x->keys, D, 0.f);
            x->keys[0] = 1.f;
            for (int h = 0; h < H; ++h) x->q[size_t(h) * D] = float(h < 3);
            x->w[0] = 1.f; x->w[1] = 0x1p-24f; x->w[2] = -1.f;
        }
        // An extra zero query head forces the general path without changing any contributing FMA.
        for (int t = 0; t < T; ++t) {
            const size_t i = size_t(t) * H, p = size_t(t) * (H + 1);
            std::copy_n(x->q + i * D, H * D, x->padded_q + p * D);
            std::copy_n(x->w + i, H, x->padded_w + p);
            std::fill_n(x->padded_q + (p + H) * D, D, 0.f);
            x->padded_w[p + H] = 0.f;
        }
        auto keep = [&](int t, int b) {
            if (b >= blocks || b * B >= (pos0 + t + 1) / ratio) return false;
            return mode == IndexCase::All || (mode == IndexCase::Sparse && t && (b + t) % 3);
        };
        auto run = [&](Result &r, float *q, float *w, int heads) {
            std::fill_n(r.scores, size_t(T) * stride + 2 * guard, canary);
            std::fill_n(r.maxima, size_t(T) * max_blocks, canary);
            std::fill_n(r.ids, size_t(T) * K, -1);
            std::fill_n(r.counts, T, -1);
            for (int t = 0; t < T; ++t)
                for (int b = 0; b < blocks; ++b) r.mask[size_t(t) * blocks + b] = keep(t, b);
            tqllm_cuda::ds41_indexer_select(q, w, x->keys, r.mask, r.mask, r.ids, r.counts, r.scores + guard,
                                            r.maxima, heads, D, K, B, 2048, mode == IndexCase::Source, masked,
                                            ratio, pos0, stride, blocks, T, nullptr);
            check(cudaDeviceSynchronize());
        };
        Result &a = x->got, &b = x->ref;
        run(b, x->padded_q, x->padded_w, H + 1);
        run(a, x->q, x->w, H);
        if (std::memcmp(a.scores, b.scores, sizeof(a.scores)))
            throw std::runtime_error("index score bits differ at pos0=" + std::to_string(pos0));
        if (std::memcmp(a.ids, b.ids, sizeof(a.ids)) || std::memcmp(a.counts, b.counts, sizeof(a.counts)) ||
            std::memcmp(a.mask, b.mask, sizeof(a.mask)) || std::memcmp(a.maxima, b.maxima, sizeof(a.maxima)))
            throw std::runtime_error("index selection differs at pos0=" + std::to_string(pos0));
        for (int t = 0; t < T; ++t) {
            const int n = (pos0 + t + 1) / ratio;
            if (a.counts[t] != std::min(n, K)) throw std::runtime_error("wrong index count");
            if (mode == IndexCase::Source && n && a.mask[size_t(t) * blocks + (n - 1) / B] != 1)
                throw std::runtime_error("missing newest candidate block");
            const float *row = a.scores + guard + size_t(t) * stride;
            for (int k = 0; k < stride; ++k) {
                if (k >= n) {
                    if (row[k] != canary) throw std::runtime_error("index row padding overwritten");
                } else if (masked && !keep(t, k / B)) {
                    if (row[k] != -INFINITY) throw std::runtime_error("wrong masked index score");
                } else if (ties) {
                    const float want = k == 0 ? 0.f : k == 1 ? INFINITY : k == n - 1 ? 1.f + 0x1p-23f : 1.f;
                    if (std::memcmp(row + k, &want, sizeof(float))) throw std::runtime_error("wrong tied index score");
                } else if (row[k] == canary || !std::isfinite(row[k])) {
                    throw std::runtime_error("missing or non-finite index score");
                }
            }
            if (ties) for (int i = 0; i < K; ++i)
                if (a.ids[size_t(t) * K + i] != (i == K - 1 ? n - 1 : i + 1))
                    throw std::runtime_error("wrong index tie order");
        }
        for (int i = 0; i < guard; ++i)
            if (a.scores[i] != canary || a.scores[guard + size_t(T) * stride + i] != canary)
                throw std::runtime_error("index score guard overwritten");
    } catch (...) {
        cudaFree(x);
        throw;
    }
    check(cudaFree(x));
}

void test_mqa_sparse_attn_512() {
    auto run_case = [](int nh, int D, int win, int pos0, int ckv_rows, int max_topk, bool has_ckv, bool neg_inf_sink,
                       const std::vector<int> &counts) {
        const int T = int(counts.size());
        const int ring_cap = win + T - 1;
        const size_t n = size_t(T) * nh * D;
        float *q = nullptr, *sinks = nullptr, *ring = nullptr, *ckv = nullptr, *out = nullptr;
        int *tk_ids = nullptr, *tk_cnt = nullptr;
        check(cudaMallocManaged(&q, size_t(T) * nh * D * sizeof(float)));
        check(cudaMallocManaged(&sinks, nh * sizeof(float)));
        check(cudaMallocManaged(&ring, size_t(ring_cap) * D * sizeof(float)));
        check(cudaMallocManaged(&ckv, size_t(ckv_rows) * D * sizeof(float)));
        check(cudaMallocManaged(&out, 2 * n * sizeof(float)));
        check(cudaMallocManaged(&tk_ids, size_t(T) * max_topk * sizeof(int)));
        check(cudaMallocManaged(&tk_cnt, size_t(T) * sizeof(int)));
        try {
            std::fill_n(out, 2 * n, std::nanf(""));
            for (int h = 0; h < nh; ++h) sinks[h] = neg_inf_sink && (h == 0) ? -INFINITY : (-0.3f + 0.07f * float(h));
            for (int r = 0; r < ring_cap; ++r)
                for (int d = 0; d < D; ++d) ring[size_t(r) * D + d] = std::sin(float(r * 17 + d * 3)) * 0.25f;
            for (int r = 0; r < ckv_rows; ++r)
                for (int d = 0; d < D; ++d) ckv[size_t(r) * D + d] = std::cos(float(r * 13 + d * 5)) * 0.25f;
            for (int t = 0; t < T; ++t) {
                tk_cnt[t] = counts[t];
                for (int i = 0; i < max_topk; ++i) tk_ids[size_t(t) * max_topk + i] = (i * 5 + t * 3) % ckv_rows;
                for (int h = 0; h < nh; ++h)
                    for (int d = 0; d < D; ++d)
                        q[(size_t(t) * nh + h) * D + d] = std::sin(float(t * 29 + h * 11 + d)) * 0.2f;
            }
            const float scale = 1.f / std::sqrt(float(D));
            tqllm_cuda::ds41_sparse_attn(q, sinks, ring, has_ckv ? ckv : nullptr, tk_ids, tk_cnt, out,
                                         nh, D, win, ring_cap, pos0, max_topk, scale, has_ckv, T, nullptr);
            // Unsplit single-token calls preserve the original FP32 row order, including across ring wrap.
            float *single = out + n;
            for (int t = 0; t < T; ++t) {
                const size_t off = size_t(t) * nh * D;
                tqllm_cuda::ds41_sparse_attn(q + off, sinks, ring, has_ckv ? ckv : nullptr,
                                             tk_ids + size_t(t) * max_topk, tk_cnt + t, single + off,
                                             nh, D, win, ring_cap, pos0 + t, max_topk, scale, has_ckv, 1, nullptr);
            }
            check(cudaDeviceSynchronize());

            double max_err = 0.0;
            for (int t = 0; t < T; ++t) {
                const int pos = pos0 + t;
                const int n_swa = std::min(pos + 1, win);
                const int p_start = pos + 1 - n_swa;
                const int n_comp = has_ckv ? std::clamp(tk_cnt[t], 0, max_topk) : 0;
                for (int h = 0; h < nh; ++h) {
                    const float *qh = q + (size_t(t) * nh + h) * D;
                    double m = std::max(double(sinks[h]), -1e30);
                    std::vector<double> scores;
                    scores.reserve(size_t(n_swa + n_comp));
                    for (int i = 0; i < n_swa; ++i) {
                        const float *kv = ring + size_t((p_start + i) % ring_cap) * D;
                        double dot = 0.0;
                        for (int d = 0; d < D; ++d) dot += double(qh[d]) * kv[d];
                        const double s = dot * scale;
                        scores.push_back(s);
                        if (s > m) m = s;
                    }
                    for (int i = 0; i < n_comp; ++i) {
                        const float *kv = ckv + size_t(tk_ids[size_t(t) * max_topk + i]) * D;
                        double dot = 0.0;
                        for (int d = 0; d < D; ++d) dot += double(qh[d]) * kv[d];
                        const double s = dot * scale;
                        scores.push_back(s);
                        if (s > m) m = s;
                    }
                    double den = std::exp(double(sinks[h]) - m);
                    std::vector<double> w(scores.size());
                    for (size_t i = 0; i < scores.size(); ++i) den += (w[i] = std::exp(scores[i] - m));
                    for (int d = 0; d < D; ++d) {
                        double acc = 0.0;
                        for (int i = 0; i < n_swa; ++i) acc += w[size_t(i)] * ring[size_t((p_start + i) % ring_cap) * D + d];
                        for (int i = 0; i < n_comp; ++i)
                            acc += w[size_t(n_swa + i)] * ckv[size_t(tk_ids[size_t(t) * max_topk + i]) * D + d];
                        const double got = out[(size_t(t) * nh + h) * D + d];
                        if (!std::isfinite(got))
                            throw std::runtime_error("MQA sparse attention produced non-finite output");
                        max_err = std::max(max_err, std::abs(got - acc / den));
                    }
                }
            }
            if (!(max_err < 1e-5)) throw std::runtime_error("MQA sparse attention error: " + std::to_string(max_err));
            if (std::memcmp(out, single, n * sizeof(float)) != 0)
                throw std::runtime_error("MQA prefill differs bitwise from unsplit decode at pos0=" + std::to_string(pos0));
        } catch (...) {
            cudaFree(q); cudaFree(sinks); cudaFree(ring); cudaFree(ckv); cudaFree(out); cudaFree(tk_ids); cudaFree(tk_cnt);
            throw;
        }
        check(cudaFree(q)); check(cudaFree(sinks)); check(cudaFree(ring)); check(cudaFree(ckv));
        check(cudaFree(out)); check(cudaFree(tk_ids)); check(cudaFree(tk_cnt));
    };
    run_case(13, 512, 11, 23, 19, 13, true, true, {0, 9, 11, 13, 8});  // wrapped ring, compressed KV, -inf sink
    run_case(9, 512, 5, 1076, 521, 512, true, true, {-1, 0, 1, 2, 3, 4, 511, 512, 513});  // all tails, count clamps
    run_case(4, 512, 5, 0, 8, 8, false, true, {0, 0, 0, 0, 0, 0});  // SWA only, growing window
    run_case(11, 96, 11, 2, 8, 8, false, false, {0, 0, 0, 0});     // smaller head dimension

    // Split-K FlashDecoding (T=1, D=512 and D=96, S=16, n_total >= 128, including -inf sink and wrapped ring).
    auto run_split = [&](int nh, int D, int win, int ring_cap, int pos0, int max_topk, int n_comp, bool has_ckv, int splits,
                         float special_sink) {
        const float scale = 1.0f / std::sqrt(float(D));
        const int ckv_rows = std::max(1, max_topk + 17);
        float *q = nullptr, *sinks = nullptr, *ring = nullptr, *ckv = nullptr, *out_ref = nullptr, *out_sp = nullptr, *scratch = nullptr;
        int *tk_ids = nullptr, *tk_cnt = nullptr;
        try {
            check(cudaMallocManaged(&q, size_t(nh) * D * sizeof(float)));
            check(cudaMallocManaged(&sinks, size_t(nh) * sizeof(float)));
            check(cudaMallocManaged(&ring, size_t(ring_cap) * D * sizeof(float)));
            check(cudaMallocManaged(&ckv, size_t(ckv_rows) * D * sizeof(float)));
            check(cudaMallocManaged(&out_ref, size_t(nh) * D * sizeof(float)));
            check(cudaMallocManaged(&out_sp, size_t(nh) * D * sizeof(float)));
            check(cudaMallocManaged(&scratch, size_t(splits) * size_t(nh) * (size_t(D) + 2) * sizeof(float)));
            check(cudaMallocManaged(&tk_ids, size_t(max_topk) * sizeof(int)));
            check(cudaMallocManaged(&tk_cnt, sizeof(int)));
            for (int i = 0; i < nh * D; ++i) q[i] = 0.08f * std::sin(0.11f * i + 0.5f);
            for (int h = 0; h < nh; ++h) sinks[h] = (h == nh - 1) ? special_sink : (-0.3f + 0.05f * h);
            scratch[0] = NAN;
            for (int i = 0; i < ring_cap * D; ++i) ring[i] = 0.08f * std::cos(0.07f * i - 0.3f);
            for (int i = 0; i < ckv_rows * D; ++i) ckv[i] = 0.08f * std::sin(0.13f * i + 1.1f);
            tk_cnt[0] = n_comp;
            for (int i = 0; i < max_topk; ++i) tk_ids[i] = (i * 5 + 3) % ckv_rows;

            tqllm_cuda::ds41_sparse_attn(q, sinks, ring, has_ckv ? ckv : nullptr, tk_ids, tk_cnt, out_ref,
                                         nh, D, win, ring_cap, pos0, max_topk, scale, has_ckv, 1, nullptr);
            tqllm_cuda::ds41_sparse_attn(q, sinks, ring, has_ckv ? ckv : nullptr, tk_ids, tk_cnt, out_sp,
                                         nh, D, win, ring_cap, pos0, max_topk, scale, has_ckv, 1, nullptr, scratch, splits);
            check(cudaDeviceSynchronize());
            if (!std::isfinite(scratch[0])) throw std::runtime_error("Split-K MQA did not write partial output");
            double max_err = 0.0;
            for (int i = 0; i < nh * D; ++i) {
                if (i / D == nh - 1 && std::isnan(special_sink)) {
                    if (!std::isnan(out_ref[i]) || !std::isnan(out_sp[i]))
                        throw std::runtime_error("Split-K and single-block MQA must both propagate a NaN sink");
                    continue;
                }
                if (!std::isfinite(out_ref[i]) || !std::isfinite(out_sp[i]))
                    throw std::runtime_error("Split-K or single-block MQA produced non-finite output for a valid sink");
                max_err = std::max(max_err, std::abs(double(out_sp[i]) - double(out_ref[i])));
            }
            if (!(max_err < 1e-5)) throw std::runtime_error("Split-K MQA error: " + std::to_string(max_err));
        } catch (...) {
            cudaFree(q); cudaFree(sinks); cudaFree(ring); cudaFree(ckv);
            cudaFree(out_ref); cudaFree(out_sp); cudaFree(scratch); cudaFree(tk_ids); cudaFree(tk_cnt);
            throw;
        }
        check(cudaFree(q)); check(cudaFree(sinks)); check(cudaFree(ring)); check(cudaFree(ckv));
        check(cudaFree(out_ref)); check(cudaFree(out_sp)); check(cudaFree(scratch));
        check(cudaFree(tk_ids)); check(cudaFree(tk_cnt));
    };
    run_split(64, 512, 256, 300, 417, 192, 160, true, 16, -INFINITY);
    run_split(13, 96, 160, 200, 220, 64, 0, false, 16, -INFINITY);
    run_split(13, 96, 160, 200, 220, 64, 0, false, 16, NAN);
}

void test_oa_grouped_f32() {
    if (!tqllm::has_mma_m16n8()) return;

    struct DevBuf {
        void *p = nullptr;
        explicit DevBuf(size_t bytes) { check(cudaMalloc(&p, bytes)); }
        DevBuf(const DevBuf &) = delete;
        DevBuf &operator=(const DevBuf &) = delete;
        ~DevBuf() { if (p) cudaFree(p); }
    };
    struct TiledGuard {
        bool prev;
        TiledGuard() : prev(tqllm_cuda::is_tiled_experts()) {}
        ~TiledGuard() { tqllm_cuda::set_tiled_experts(prev); }
    };

    auto make_raw = [](uint32_t ggml_type, int rows, int cols, uint32_t seed) {
        const size_t blk_bytes = ggml_type == tqllm::GGML_Q6_K ? 210u :
                                 ggml_type == tqllm::GGML_Q5_K ? 176u : 144u;
        const size_t nb = size_t(rows) * size_t(cols / 256);
        std::vector<char> raw(nb * blk_bytes);
        std::mt19937 rng(seed);
        for (size_t b = 0; b < nb; ++b) {
            auto *p = reinterpret_cast<uint8_t *>(raw.data() + b * blk_bytes);
            for (size_t i = 0; i < blk_bytes; ++i) p[i] = uint8_t(rng());
            if (ggml_type == tqllm::GGML_Q6_K) {
                p[209] = uint8_t((p[209] & 0x83u) | 0x04u);  // bounded finite signed FP16 d
            } else {
                p[1] = 0x06u;  // bounded finite FP16 d
                p[3] = 0x16u;  // bounded finite FP16 dmin
            }
        }
        return raw;
    };

    auto verify_case = [&](uint32_t ggml_type, int groups, int rank, int width, bool toggle_tiled, uint32_t seed) {
        const int total_rows = groups * rank;
        const int total_in = groups * width;
        const auto *loader = tqllm::weight_format(ggml_type);
        if (!loader) throw std::runtime_error("missing production weight format loader");
        const auto raw = make_raw(ggml_type, total_rows, width, seed);
        std::vector<std::unique_ptr<DevBuf>> owned;
        auto up = [&](const void *src, size_t bytes) -> const void * {
            owned.push_back(std::make_unique<DevBuf>(bytes));
            check(cudaMemcpy(owned.back()->p, src, bytes, cudaMemcpyHostToDevice));
            return owned.back()->p;
        };
        const tqllm::Mat mat = loader->load(raw, total_rows, width, up, nullptr);
        const size_t rb = mat.fmt->row_bytes(width), ab = mat.fmt->aux_row_bytes(width);
        if (!rb || !ab) throw std::runtime_error("loaded OA test matrix is not row-sliceable");

        std::vector<float> hx(static_cast<size_t>(total_in));
        std::mt19937 rng(seed + 99u);
        for (int i = 0; i < total_in; ++i)
            hx[size_t(i)] = float(int(rng() >> 8) - 8388608) / 4194304.f;
        for (int g = 0; g < groups; ++g) {
            float *p = hx.data() + size_t(g) * width;
            p[0] = float(g + 1);
            p[1] = 1.f + 1.f / 2048.f;
            p[width - 2] = 1.f / 16777216.f;
            p[width - 1] = float(g + 1) * -0.75f;
        }
        std::vector<int> hids(static_cast<size_t>(groups));
        std::iota(hids.begin(), hids.end(), 0);

        DevBuf d_att(size_t(total_in) * sizeof(float));
        DevBuf d_gin(size_t(width) * sizeof(float));
        DevBuf d_gout(size_t(rank) * sizeof(float));
        DevBuf d_xh(size_t(total_in) * sizeof(__half));
        DevBuf d_ids(size_t(groups) * sizeof(int));
        DevBuf d_ref(3 * size_t(total_rows) * sizeof(float));
        DevBuf d_got(3 * size_t(total_rows) * sizeof(float));
        check(cudaMemcpy(d_att.p, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice));
        check(cudaMemcpy(d_ids.p, hids.data(), hids.size() * sizeof(int), cudaMemcpyHostToDevice));
        check(cudaMemset(d_ref.p, 0xff, 3 * size_t(total_rows) * sizeof(float)));
        check(cudaMemset(d_got.p, 0xff, 3 * size_t(total_rows) * sizeof(float)));

        auto *att = static_cast<const float *>(d_att.p);
        auto *gin = static_cast<float *>(d_gin.p);
        auto *gout = static_cast<float *>(d_gout.p);
        auto *xh = static_cast<__half *>(d_xh.p);
        auto *ids = static_cast<const int *>(d_ids.p);
        auto *ref_mid = static_cast<float *>(d_ref.p) + total_rows;
        auto *got_mid = static_cast<float *>(d_got.p) + total_rows;

        // Reference: production per-group gather -> f32_to_half -> sliced matvec_f32 -> scatter.
        for (int g = 0; g < groups; ++g) {
            tqllm::Mat slice = mat;
            slice.rows = rank;
            slice.p = static_cast<const char *>(mat.p) + size_t(g) * size_t(rank) * rb;
            slice.aux = static_cast<const char *>(mat.aux) + size_t(g) * size_t(rank) * ab;
            tqllm_cuda::common::gather_cols(att, total_in, g * width, width, 1, gin, nullptr);
            tqllm_cuda::common::f32_to_half(gin, xh, width, nullptr);
            slice.fmt->matvec_f32(slice, xh, gout, 1, nullptr);
            tqllm_cuda::ds41_scatter_cols(gout, rank, total_rows, g * rank, 1, ref_mid, nullptr);
        }

        // Candidate: one f32_to_half + one grouped FP32 launch (also with set_tiled_experts toggled on).
        TiledGuard tiled_guard;
        if (toggle_tiled) tqllm_cuda::set_tiled_experts(true);
        check(cudaMemset(d_xh.p, 0xff, size_t(total_in) * sizeof(__half)));
        tqllm_cuda::common::f32_to_half(att, xh, total_in, nullptr);
        if (!mat.fmt->grouped_matvec_f32_supported(mat, groups, rank, xh, got_mid, ids))
            throw std::runtime_error("WeightFormat::grouped_matvec_f32_supported unexpectedly rejected valid Q5_K/Q6_K OA");
        if (!mat.fmt->grouped_matvec_f32(mat, xh, got_mid, groups, rank, ids, nullptr))
            throw std::runtime_error("WeightFormat::grouped_matvec_f32 unexpectedly failed on valid Q5_K/Q6_K OA");
        check(cudaDeviceSynchronize());

        std::vector<uint32_t> ref_bits(3 * size_t(total_rows)), got_bits(3 * size_t(total_rows));
        check(cudaMemcpy(ref_bits.data(), d_ref.p, ref_bits.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        check(cudaMemcpy(got_bits.data(), d_got.p, got_bits.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < ref_bits.size(); ++i) {
            const bool is_guard = i < size_t(total_rows) || i >= 2 * size_t(total_rows);
            const uint32_t want = is_guard ? 0xffffffffu : ref_bits[i];
            if (got_bits[i] != want || (!is_guard && (got_bits[i] & 0x7f800000u) == 0x7f800000u)) {
                throw std::runtime_error("OA grouped FP32 mismatch type=" + std::to_string(ggml_type) +
                                         " tiled=" + std::to_string(int(toggle_tiled)) +
                                         " idx=" + std::to_string(i));
            }
        }
    };

    // Cover NW=2 (256), NW=4 (512), NW=8 (768 and production 4096), tail ranks, and set_tiled_experts(true).
    for (uint32_t type : {uint32_t(tqllm::GGML_Q6_K), uint32_t(tqllm::GGML_Q5_K)}) {
        verify_case(type, 8, 1024, 4096, false, 4101u + type);
        verify_case(type, 8, 1024, 4096, true,  4101u + type);
        verify_case(type, 8, 19,   256,  true,  4201u + type);
        verify_case(type, 3, 33,   512,  true,  4301u + type);
        verify_case(type, 2, 16,   768,  false, 4401u + type);
    }

    // Guards and fallback checks: unsupported formats, tiled dense, max_matvec_cols, geometry, alignments, capabilities.
    {
        constexpr int G = 4, R = 16, K = 256;
        std::vector<std::unique_ptr<DevBuf>> owned;
        auto up = [&](const void *src, size_t bytes) -> const void * {
            owned.push_back(std::make_unique<DevBuf>(bytes));
            check(cudaMemcpy(owned.back()->p, src, bytes, cudaMemcpyHostToDevice));
            return owned.back()->p;
        };
        const tqllm::Mat k6 = tqllm::weight_format(tqllm::GGML_Q6_K)->load(make_raw(tqllm::GGML_Q6_K, G * R, K, 5001u), G * R, K, up, nullptr);
        const tqllm::Mat k5 = tqllm::weight_format(tqllm::GGML_Q5_K)->load(make_raw(tqllm::GGML_Q5_K, G * R, K, 5002u), G * R, K, up, nullptr);
        const tqllm::Mat k4 = tqllm::weight_format(tqllm::GGML_Q4_K)->load(make_raw(tqllm::GGML_Q4_K, G * R, K, 5003u), G * R, K, up, nullptr);
        tqllm::Mat k6_tiled = tqllm::weight_format(tqllm::GGML_Q6_K)->load(make_raw(tqllm::GGML_Q6_K, G * R, K, 5004u), G * R, K, up, nullptr);
        if (!tqllm::tile_dense(k6_tiled)) throw std::runtime_error("tile_dense unexpectedly failed on K6");
        const std::vector<char> bf16_raw(size_t(G * R) * K * sizeof(uint16_t), 0);
        const tqllm::Mat bf16 = tqllm::weight_format(tqllm::GGML_BF16)->load(bf16_raw, G * R, K, up, nullptr);

        DevBuf d_xh(size_t(G * K + 8) * sizeof(__half));
        DevBuf d_y(size_t(G * R + 4) * sizeof(float));
        DevBuf d_ids(size_t(G + 4) * sizeof(int));
        auto *xh = static_cast<const __half *>(d_xh.p);
        auto *y = static_cast<float *>(d_y.p);
        auto *ids = static_cast<const int *>(d_ids.p);

        auto expect_reject = [&](const tqllm::Mat &m, int g, int r, const __half *xp, float *yp, const int *ip,
                                 const char *why) {
            check(cudaMemset(d_y.p, 0xff, size_t(G * R) * sizeof(float)));
            const bool ran = m.fmt ? m.fmt->grouped_matvec_f32(m, xp, yp, g, r, ip, nullptr)
                                   : tqllm::u4h_grouped_matvec_f32(m, xp, yp, g, r, ip, nullptr);
            if (ran)
                throw std::runtime_error(std::string("grouped_matvec_f32 should reject: ") + why);
            check(cudaDeviceSynchronize());
            std::vector<uint32_t> bits(size_t(G * R));
            check(cudaMemcpy(bits.data(), d_y.p, bits.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
            for (uint32_t v : bits)
                if (v != 0xffffffffu)
                    throw std::runtime_error(std::string("rejected call modified output: ") + why);
        };

        // Unsupported formats & untiled-only contract.
        expect_reject(k4, G, R, xh, y, ids, "Q4_K (u4h_id=1)");
        expect_reject(bf16, G, R, xh, y, ids, "BF16 (u4h_id=-1)");
        expect_reject(k6_tiled, G, R, xh, y, ids, "DenseTiled K6T");
        tqllm::Mat f32 = k6;
        f32.fmt = nullptr;
        expect_reject(f32, G, R, xh, y, ids, "null WeightFormat (F32)");

        // Wrapper honoring max_matvec_cols() and basis().
        struct WrapFormat final : tqllm::WeightFormat {
            const tqllm::WeightFormat *base;
            int max_cols;
            tqllm::Basis b;
            WrapFormat(const tqllm::WeightFormat *f, int mc, tqllm::Basis bs) : base(f), max_cols(mc), b(bs) {}
            const char *name() const override { return base->name(); }
            tqllm::Basis basis() const override { return b; }
            int u4h_id() const override { return base->u4h_id(); }
            int max_matvec_cols() const override { return max_cols; }
            size_t row_bytes(int cols) const override { return base->row_bytes(cols); }
            size_t aux_row_bytes(int cols) const override { return base->aux_row_bytes(cols); }
            tqllm::Mat load(const std::vector<char> &, int, int, const tqllm::Upload &, cudaStream_t) const override { return {}; }
            void matvec(const tqllm::Mat &, const __half *, __nv_bfloat16 *, int, cudaStream_t) const override {}
            void dequant_h(const tqllm::Mat &, __half *, cudaStream_t) const override {}
        };
        WrapFormat zero_cols(k6.fmt, 0, tqllm::Basis::Plain);
        WrapFormat rot_basis(k6.fmt, 8, tqllm::Basis::Tq4Rot128);
        tqllm::Mat k6_zero_cols = k6; k6_zero_cols.fmt = &zero_cols;
        tqllm::Mat k6_rot = k6; k6_rot.fmt = &rot_basis;
        expect_reject(k6_zero_cols, G, R, xh, y, ids, "max_matvec_cols() == 0");
        expect_reject(k6_rot, G, R, xh, y, ids, "non-Plain basis");

        // Geometry guards.
        expect_reject(k6, 0, R, xh, y, ids, "groups == 0");
        expect_reject(k6, 65536, 1, xh, y, ids, "groups > 65535");
        expect_reject(k6, G, 0, xh, y, ids, "rows_per_group == 0");
        expect_reject(k6, G, R - 1, xh, y, ids, "groups * rows_per_group != w.rows");
        tqllm::Mat bad_cols = k6; bad_cols.cols = 128;
        expect_reject(bad_cols, G, R, xh, y, ids, "cols % 256 != 0");

        // Alignment & null pointer guards.
        expect_reject(k6, G, R, xh + 1, y, ids, "misaligned xh (2B)");
        expect_reject(k6, G, R, nullptr, y, ids, "null xh");
        expect_reject(k6, G, R, xh, nullptr, ids, "null y");
        expect_reject(k6, G, R, xh, y, nullptr, "null group_ids");
        tqllm::Mat k6_bad_p = k6; k6_bad_p.p = static_cast<const char *>(k6.p) + 4;
        expect_reject(k6_bad_p, G, R, xh, y, ids, "misaligned K6 w.p (4B)");
        tqllm::Mat k6_bad_a = k6; k6_bad_a.aux = static_cast<const char *>(k6.aux) + 2;
        expect_reject(k6_bad_a, G, R, xh, y, ids, "misaligned K6 w.aux (2B)");
        tqllm::Mat k5_bad_p = k5; k5_bad_p.p = static_cast<const char *>(k5.p) + 2;
        expect_reject(k5_bad_p, G, R, xh, y, ids, "misaligned K5 w.p (2B)");
        tqllm::Mat k5_bad_a = k5; k5_bad_a.aux = static_cast<const char *>(k5.aux) + 8;
        expect_reject(k5_bad_a, G, R, xh, y, ids, "misaligned K5 w.aux (8B)");

        // Native device capability guard (sm_70 / sm_75 rejected; sm_80 / sm_86 accepted).
        if (tqllm::u4h_grouped_matvec_f32_can_run(k6, G, R, tqllm::device_caps_of(70), xh, y, ids) ||
            tqllm::u4h_grouped_matvec_f32_can_run(k6, G, R, tqllm::device_caps_of(75), xh, y, ids) ||
            tqllm::u4h_grouped_matvec_f32_can_run(k5, G, R, tqllm::device_caps_of(70), xh, y, ids))
            throw std::runtime_error("capability guard failed to reject sm_70/sm_75");
        if (!tqllm::u4h_grouped_matvec_f32_can_run(k6, G, R, tqllm::device_caps_of(80), xh, y, ids) ||
            !tqllm::u4h_grouped_matvec_f32_can_run(k5, G, R, tqllm::device_caps_of(86), xh, y, ids))
            throw std::runtime_error("capability guard failed to accept sm_80/sm_86");
    }
}

void test_fp4_compact_kv() {
    auto bits_of = [](float x) -> uint32_t {
        uint32_t u = 0;
        std::memcpy(&u, &x, sizeof(u));
        return u;
    };
    auto decode_e2m1_host = [](uint32_t c) -> float {
        const uint32_t m = c & 7u;
        const uint32_t mag = m <= 1u ? (m ? 0x3f000000u : 0u) : (0x3f000000u + (m << 22));
        const uint32_t u = ((c & 8u) << 28) | mag;
        float f = 0.0f;
        std::memcpy(&f, &u, sizeof(f));
        return f;
    };
    auto decode_e4m3_host = [](uint32_t u) -> float {
        if (u == 127u) return INFINITY;
        const uint32_t e = u >> 3;
        const uint32_t m = u & 7u;
        if (e == 0u) return float(m) * (1.0f / 512.0f);
        const uint32_t bits = ((e + 120u) << 23) | (m << 20);
        float f = 0.0f;
        std::memcpy(&f, &bits, sizeof(f));
        return f;
    };
    auto decode_e8m0_host = [](uint32_t u) -> float {
        const uint32_t bits = (u & 0xffu) << 23;
        float f = 0.0f;
        std::memcpy(&f, &bits, sizeof(f));
        return f;
    };

    // 1. Exhaustive E4M3FN scales (1..126 + Inf sentinel), E2M1 grid + ties + -0.0f + NaN + Inf,
    //    and E8M0 scales across 2^-126..2^126 + Inf.
    {
        const int D = 512, idx_d = 128, n_rows = 8, dst_row0 = 3, total_rows = dst_row0 + n_rows;
        std::vector<float> h_ckv(size_t(n_rows) * D, 0.0f);
        std::vector<float> h_ik(size_t(n_rows) * idx_d, 0.0f);
        const float grid[16] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f,
                                -0.f, -0.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f};
        // Cover all 126 positive E4M3 scales in blocks 0..125, plus special cases in remaining blocks.
        for (int blk = 0; blk < 126; ++blk) {
            const float sc = decode_e4m3_host(uint32_t(blk + 1));
            for (int j = 0; j < 16; ++j) h_ckv[size_t(blk) * 16 + j] = grid[j] * sc;
        }
        // Tie-to-even midpoints (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0) and -0.0f in block 126.
        const float ties[16] = {0.25f, 0.75f, 1.25f, 1.75f, 2.5f, 3.5f, 5.0f, 6.0f,
                                -0.25f, -0.75f, -1.25f, -1.75f, -2.5f, -3.5f, -5.0f, -0.0f};
        for (int j = 0; j < 16; ++j) h_ckv[126 * 16 + j] = ties[j];
        // Nonfinite block 127: +Inf scale with finite + -0.0 + Inf elements; block 128: NaN mixed with finite.
        h_ckv[127 * 16 + 0] = INFINITY;
        h_ckv[127 * 16 + 1] = -INFINITY;
        h_ckv[127 * 16 + 2] = 1.0f;
        h_ckv[127 * 16 + 3] = -0.0f;
        h_ckv[128 * 16 + 0] = NAN;
        h_ckv[128 * 16 + 1] = 2.0f;
        // Fill remaining CKV blocks and IK blocks with wide dynamic range + E8M0 extremes.
        std::mt19937 rng(0x4f4b56u);
        std::uniform_real_distribution<float> dist(-10.0f, 10.0f);
        for (size_t i = 129 * 16; i < h_ckv.size(); ++i) h_ckv[i] = dist(rng);
        for (int b = 0; b < n_rows * (idx_d / 32); ++b) {
            const float sc = (b == 0) ? std::ldexp(1.0f, -126) :
                             (b == 1) ? std::ldexp(1.0f, 126) :
                             (b == 2) ? INFINITY :
                             std::ldexp(1.0f, (b * 9) % 40 - 20);
            for (int j = 0; j < 32; ++j) {
                h_ik[size_t(b) * 32 + j] = (b == 2 && j == 0) ? INFINITY :
                                           (b == 2 && j == 1) ? 1.0f :
                                           (b == 3 && j == 0) ? NAN :
                                           (b == 2 ? -0.0f : grid[j & 15] * sc);
            }
        }

        const size_t ckv_rb = tqllm_cuda::ds41_fp4_row_bytes(D, 16);
        const size_t ik_rb = tqllm_cuda::ds41_fp4_row_bytes(idx_d, 32);
        if (ckv_rb != 288u || ik_rb != 80u) throw std::runtime_error("unexpected packed FP4 row bytes");

        float *d_ckv_in = nullptr, *d_ik_in = nullptr, *d_ckv_ref = nullptr, *d_ik_ref = nullptr;
        uint8_t *d_ckv_fp4 = nullptr, *d_ik_fp4 = nullptr;
        check(cudaMalloc(&d_ckv_in, h_ckv.size() * sizeof(float)));
        check(cudaMalloc(&d_ik_in, h_ik.size() * sizeof(float)));
        check(cudaMalloc(&d_ckv_ref, size_t(total_rows) * D * sizeof(float)));
        check(cudaMalloc(&d_ik_ref, size_t(total_rows) * idx_d * sizeof(float)));
        check(cudaMalloc(&d_ckv_fp4, size_t(total_rows) * ckv_rb));
        check(cudaMalloc(&d_ik_fp4, size_t(total_rows) * ik_rb));
        check(cudaMemset(d_ckv_fp4, 0xa5, size_t(total_rows) * ckv_rb));
        check(cudaMemset(d_ik_fp4, 0xa5, size_t(total_rows) * ik_rb));
        check(cudaMemcpy(d_ckv_in, h_ckv.data(), h_ckv.size() * sizeof(float), cudaMemcpyHostToDevice));
        check(cudaMemcpy(d_ik_in, h_ik.data(), h_ik.size() * sizeof(float), cudaMemcpyHostToDevice));

        tqllm_cuda::ds41_ckv_write_fp4(d_ckv_in, d_ik_in, d_ckv_fp4, d_ik_fp4, D, idx_d, dst_row0, n_rows, nullptr);
        tqllm_cuda::ds41_fp4_round(d_ckv_in, n_rows, D, 16, true, nullptr);
        tqllm_cuda::ds41_fp4_round(d_ik_in, n_rows, idx_d, 32, false, nullptr);
        tqllm_cuda::ds41_ckv_write(d_ckv_in, d_ik_in, d_ckv_ref, d_ik_ref, D, idx_d, dst_row0, n_rows, nullptr);
        check(cudaDeviceSynchronize());

        std::vector<float> ref_ckv(size_t(total_rows) * D), ref_ik(size_t(total_rows) * idx_d);
        std::vector<uint8_t> got_ckv(size_t(total_rows) * ckv_rb), got_ik(size_t(total_rows) * ik_rb);
        check(cudaMemcpy(ref_ckv.data(), d_ckv_ref, ref_ckv.size() * sizeof(float), cudaMemcpyDeviceToHost));
        check(cudaMemcpy(ref_ik.data(), d_ik_ref, ref_ik.size() * sizeof(float), cudaMemcpyDeviceToHost));
        check(cudaMemcpy(got_ckv.data(), d_ckv_fp4, got_ckv.size(), cudaMemcpyDeviceToHost));
        check(cudaMemcpy(got_ik.data(), d_ik_fp4, got_ik.size(), cudaMemcpyDeviceToHost));

        // Guard untouched prefix rows [0, dst_row0).
        for (size_t i = 0; i < size_t(dst_row0) * ckv_rb; ++i)
            if (got_ckv[i] != 0xa5) throw std::runtime_error("ckv_fp4 overwrote rows before dst_row0");
        for (size_t i = 0; i < size_t(dst_row0) * ik_rb; ++i)
            if (got_ik[i] != 0xa5) throw std::runtime_error("ik_fp4 overwrote rows before dst_row0");

        for (int r = dst_row0; r < total_rows; ++r) {
            const uint8_t *rc = got_ckv.data() + size_t(r) * ckv_rb;
            for (int d = 0; d < D; ++d) {
                const uint32_t nib = (uint32_t(rc[d >> 1]) >> ((d & 1) << 2)) & 0xfu;
                const float dec = decode_e2m1_host(nib) * decode_e4m3_host(rc[(D >> 1) + (d >> 4)]);
                const float exp = ref_ckv[size_t(r) * D + d];
                if (std::isnan(exp) ? !std::isnan(dec) : bits_of(dec) != bits_of(exp))
                    throw std::runtime_error("ckv_fp4 bit mismatch at row=" + std::to_string(r) + " d=" + std::to_string(d));
            }
            const uint8_t *ri = got_ik.data() + size_t(r) * ik_rb;
            for (int d = 0; d < idx_d; ++d) {
                const uint32_t nib = (uint32_t(ri[d >> 1]) >> ((d & 1) << 2)) & 0xfu;
                const float dec = decode_e2m1_host(nib) * decode_e8m0_host(ri[(idx_d >> 1) + (d >> 5)]);
                const float exp = ref_ik[size_t(r) * idx_d + d];
                if (std::isnan(exp) ? !std::isnan(dec) : bits_of(dec) != bits_of(exp))
                    throw std::runtime_error("ik_fp4 bit mismatch at row=" + std::to_string(r) + " d=" + std::to_string(d));
            }
            for (size_t p = size_t(idx_d / 32); p < tqllm_cuda::ds41_fp4_scales_padded(idx_d, 32); ++p)
                if (ri[(idx_d >> 1) + p] != 0) throw std::runtime_error("ik_fp4 trailing scale padding not zeroed");
        }
        check(cudaFree(d_ckv_in)); check(cudaFree(d_ik_in));
        check(cudaFree(d_ckv_ref)); check(cudaFree(d_ik_ref));
        check(cudaFree(d_ckv_fp4)); check(cudaFree(d_ik_fp4));
    }

    // 2. Indexer bit-identity: W4 k_idx_score_4 (idx_h=32, idx_d=128, blk=8) and generic k_idx_score (idx_h=4, idx_d=64).
    auto run_idx_case = [&](int idx_h, int idx_d, int cand_blk, int T, int pos0, int ratio, bool src, bool mask) {
        const int max_valid = (pos0 + T) / ratio;
        const int top_k = std::min(16, max_valid);
        const int stride_blk = (max_valid + cand_blk - 1) / cand_blk;
        const size_t ik_rb = tqllm_cuda::ds41_fp4_row_bytes(idx_d, 32);
        std::mt19937 rng(uint32_t(idx_h * 1009 + idx_d * 17 + pos0 + int(src) * 3 + int(mask) * 7));
        std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
        std::vector<float> h_iq(size_t(T) * idx_h * idx_d), h_iw(size_t(T) * idx_h), h_ik(size_t(max_valid) * idx_d);
        for (float &v : h_iq) v = dist(rng);
        for (float &v : h_iw) v = 0.25f + std::fabs(dist(rng));
        for (float &v : h_ik) v = dist(rng);
        std::vector<uint8_t> h_mask(size_t(T) * stride_blk, 0);
        for (size_t i = 0; i < h_mask.size(); ++i) h_mask[i] = uint8_t((i * 5 + 1) % 3 != 0);

        float *d_iq = nullptr, *d_iw = nullptr, *d_ik = nullptr, *d_sc0 = nullptr, *d_sc1 = nullptr;
        float *d_bm0 = nullptr, *d_bm1 = nullptr;
        uint8_t *d_ik4 = nullptr, *d_m0 = nullptr, *d_m1 = nullptr;
        int *d_id0 = nullptr, *d_id1 = nullptr, *d_c0 = nullptr, *d_c1 = nullptr;
        check(cudaMalloc(&d_iq, h_iq.size() * sizeof(float)));
        check(cudaMalloc(&d_iw, h_iw.size() * sizeof(float)));
        check(cudaMalloc(&d_ik, h_ik.size() * sizeof(float)));
        check(cudaMalloc(&d_ik4, size_t(max_valid) * ik_rb));
        check(cudaMalloc(&d_sc0, size_t(T) * max_valid * sizeof(float)));
        check(cudaMalloc(&d_sc1, size_t(T) * max_valid * sizeof(float)));
        check(cudaMalloc(&d_bm0, size_t(T) * stride_blk * sizeof(float)));
        check(cudaMalloc(&d_bm1, size_t(T) * stride_blk * sizeof(float)));
        check(cudaMalloc(&d_m0, h_mask.size())); check(cudaMalloc(&d_m1, h_mask.size()));
        check(cudaMalloc(&d_id0, size_t(T) * top_k * sizeof(int)));
        check(cudaMalloc(&d_id1, size_t(T) * top_k * sizeof(int)));
        check(cudaMalloc(&d_c0, size_t(T) * sizeof(int)));
        check(cudaMalloc(&d_c1, size_t(T) * sizeof(int)));
        check(cudaMemcpy(d_iq, h_iq.data(), h_iq.size() * sizeof(float), cudaMemcpyHostToDevice));
        check(cudaMemcpy(d_iw, h_iw.data(), h_iw.size() * sizeof(float), cudaMemcpyHostToDevice));
        check(cudaMemcpy(d_ik, h_ik.data(), h_ik.size() * sizeof(float), cudaMemcpyHostToDevice));
        check(cudaMemcpy(d_m0, h_mask.data(), h_mask.size(), cudaMemcpyHostToDevice));
        check(cudaMemcpy(d_m1, h_mask.data(), h_mask.size(), cudaMemcpyHostToDevice));

        tqllm_cuda::ds41_ckv_write_fp4(nullptr, d_ik, nullptr, d_ik4, 0, idx_d, 0, max_valid, nullptr);
        tqllm_cuda::ds41_fp4_round(d_ik, max_valid, idx_d, 32, false, nullptr);
        tqllm_cuda::ds41_indexer_select(d_iq, d_iw, d_ik, d_m0, d_m0, d_id0, d_c0, d_sc0, d_bm0,
                                        idx_h, idx_d, top_k, cand_blk, std::max(1, stride_blk / 2),
                                        src, mask, ratio, pos0, max_valid, stride_blk, T, nullptr, stride_blk, false);
        tqllm_cuda::ds41_indexer_select(d_iq, d_iw, d_ik4, d_m1, d_m1, d_id1, d_c1, d_sc1, d_bm1,
                                        idx_h, idx_d, top_k, cand_blk, std::max(1, stride_blk / 2),
                                        src, mask, ratio, pos0, max_valid, stride_blk, T, nullptr, stride_blk, true);
        check(cudaDeviceSynchronize());

        std::vector<uint32_t> sc0(size_t(T) * max_valid), sc1(size_t(T) * max_valid);
        std::vector<int> id0(size_t(T) * top_k), id1(size_t(T) * top_k), c0(T), c1(T);
        std::vector<uint8_t> m0(h_mask.size()), m1(h_mask.size());
        check(cudaMemcpy(sc0.data(), d_sc0, sc0.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        check(cudaMemcpy(sc1.data(), d_sc1, sc1.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        check(cudaMemcpy(id0.data(), d_id0, id0.size() * sizeof(int), cudaMemcpyDeviceToHost));
        check(cudaMemcpy(id1.data(), d_id1, id1.size() * sizeof(int), cudaMemcpyDeviceToHost));
        check(cudaMemcpy(c0.data(), d_c0, c0.size() * sizeof(int), cudaMemcpyDeviceToHost));
        check(cudaMemcpy(c1.data(), d_c1, c1.size() * sizeof(int), cudaMemcpyDeviceToHost));
        check(cudaMemcpy(m0.data(), d_m0, m0.size(), cudaMemcpyDeviceToHost));
        check(cudaMemcpy(m1.data(), d_m1, m1.size(), cudaMemcpyDeviceToHost));
        if (sc0 != sc1 || id0 != id1 || c0 != c1 || m0 != m1)
            throw std::runtime_error("indexer ik_fp4 differs from rounded FP32");

        check(cudaFree(d_iq)); check(cudaFree(d_iw)); check(cudaFree(d_ik)); check(cudaFree(d_ik4));
        check(cudaFree(d_sc0)); check(cudaFree(d_sc1)); check(cudaFree(d_bm0)); check(cudaFree(d_bm1));
        check(cudaFree(d_m0)); check(cudaFree(d_m1)); check(cudaFree(d_id0)); check(cudaFree(d_id1));
        check(cudaFree(d_c0)); check(cudaFree(d_c1));
    };
    run_idx_case(32, 128, 8, 5, 53, 1, true, false);   // W4 pack4 source with non-multiple-of-4 tail
    run_idx_case(32, 128, 8, 5, 111, 2, false, true);  // W4 pack4 masked consumer
    run_idx_case(4, 64, 4, 4, 37, 1, true, false);     // generic k_idx_score<true>

    // 3. Sparse attention bit-identity across all paths:
    //    pack4 D=512, non-pack4 D=512, Split-K D=512, Split-K D=64, MQA D=64, scalar nh=2 D=512.
    auto run_attn_case = [&](int nh, int D, int T, int win, int ring_cap, int pos0, int max_topk, int n_comp,
                             int split_k, bool misalign_fp4) {
        const int n_ckv_rows = std::max(max_topk + 13, 64);
        const size_t ckv_rb = tqllm_cuda::ds41_fp4_row_bytes(D, 16);
        std::mt19937 rng(uint32_t(nh * 313 + D * 19 + T * 7 + split_k * 5 + int(misalign_fp4)));
        std::uniform_real_distribution<float> dist(-1.5f, 1.5f);
        std::vector<float> h_q(size_t(T) * nh * D), h_sinks(nh), h_ring(size_t(ring_cap) * D);
        std::vector<float> h_ckv(size_t(n_ckv_rows) * D);
        for (float &v : h_q) v = dist(rng);
        for (float &v : h_sinks) v = dist(rng);
        h_sinks[0] = -INFINITY;
        for (float &v : h_ring) v = dist(rng);
        for (float &v : h_ckv) v = dist(rng);
        std::vector<int> h_ids(size_t(T) * max_topk), h_cnt(T, n_comp);
        for (int t = 0; t < T; ++t)
            for (int i = 0; i < max_topk; ++i) h_ids[size_t(t) * max_topk + i] = (t * 7 + i * 3) % n_ckv_rows;

        float *d_q = nullptr, *d_s = nullptr, *d_r = nullptr, *d_c = nullptr;
        float *d_o0 = nullptr, *d_o1 = nullptr, *d_sp = nullptr;
        uint8_t *d_c4_base = nullptr;
        int *d_ids = nullptr, *d_cnt = nullptr;
        check(cudaMalloc(&d_q, h_q.size() * sizeof(float)));
        check(cudaMalloc(&d_s, h_sinks.size() * sizeof(float)));
        check(cudaMalloc(&d_r, h_ring.size() * sizeof(float)));
        check(cudaMalloc(&d_c, h_ckv.size() * sizeof(float)));
        check(cudaMalloc(&d_c4_base, size_t(n_ckv_rows) * ckv_rb + 16));
        check(cudaMalloc(&d_o0, h_q.size() * sizeof(float)));
        check(cudaMalloc(&d_o1, h_q.size() * sizeof(float)));
        check(cudaMalloc(&d_ids, h_ids.size() * sizeof(int)));
        check(cudaMalloc(&d_cnt, h_cnt.size() * sizeof(int)));
        if (split_k > 0) check(cudaMalloc(&d_sp, size_t(split_k) * nh * (D + 2) * sizeof(float)));
        check(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice));
        check(cudaMemcpy(d_s, h_sinks.data(), h_sinks.size() * sizeof(float), cudaMemcpyHostToDevice));
        check(cudaMemcpy(d_r, h_ring.data(), h_ring.size() * sizeof(float), cudaMemcpyHostToDevice));
        check(cudaMemcpy(d_c, h_ckv.data(), h_ckv.size() * sizeof(float), cudaMemcpyHostToDevice));
        check(cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * sizeof(int), cudaMemcpyHostToDevice));
        check(cudaMemcpy(d_cnt, h_cnt.data(), h_cnt.size() * sizeof(int), cudaMemcpyHostToDevice));

        const bool tc_path = !misalign_fp4 && D == 512 && nh >= 16 && (T > 1 || split_k >= 2) && tqllm::has_mma_m16n8();
        uint8_t *d_c4 = d_c4_base + (misalign_fp4 ? 4 : 0);
        if (tc_path) tqllm_cuda::ds41_fp8_round(d_r, ring_cap, D, nullptr);
        tqllm_cuda::ds41_ckv_write_fp4(d_c, nullptr, d_c4, nullptr, D, 0, 0, n_ckv_rows, nullptr);
        tqllm_cuda::ds41_fp4_round(d_c, n_ckv_rows, D, 16, true, nullptr);
        const float scale = 1.0f / std::sqrt(float(D));
        tqllm_cuda::ds41_sparse_attn(d_q, d_s, d_r, d_c, d_ids, d_cnt, d_o0,
                                     nh, D, win, ring_cap, pos0, max_topk, scale, true, T, nullptr, d_sp, split_k, false);
        tqllm_cuda::ds41_sparse_attn(d_q, d_s, d_r, d_c4, d_ids, d_cnt, d_o1,
                                     nh, D, win, ring_cap, pos0, max_topk, scale, true, T, nullptr, d_sp, split_k, true);
        check(cudaDeviceSynchronize());

        std::vector<uint32_t> o0(h_q.size()), o1(h_q.size());
        check(cudaMemcpy(o0.data(), d_o0, o0.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        check(cudaMemcpy(o1.data(), d_o1, o1.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        if (misalign_fp4 || tc_path) {
            // Misaligned FP4 falls back to scalar block_sum; TC prefill uses dual-FP16 MMA on FP8/FP4-rounded KV.
            std::vector<float> f0(h_q.size()), f1(h_q.size());
            std::memcpy(f0.data(), o0.data(), o0.size() * sizeof(uint32_t));
            std::memcpy(f1.data(), o1.data(), o1.size() * sizeof(uint32_t));
            const float tol = tc_path ? 5e-6f : 1e-5f;
            for (size_t i = 0; i < f0.size(); ++i)
                if (!std::isfinite(f1[i]) || std::fabs(f0[i] - f1[i]) > tol)
                    throw std::runtime_error("ckv_fp4 dispatch mismatch");
        } else if (o0 != o1) {
            throw std::runtime_error("sparse_attn ckv_fp4 bit mismatch (nh=" + std::to_string(nh) +
                                     " D=" + std::to_string(D) + " T=" + std::to_string(T) +
                                     " split=" + std::to_string(split_k) + ")");
        }
        check(cudaFree(d_q)); check(cudaFree(d_s)); check(cudaFree(d_r)); check(cudaFree(d_c));
        check(cudaFree(d_c4_base)); check(cudaFree(d_o0)); check(cudaFree(d_o1));
        check(cudaFree(d_ids)); check(cudaFree(d_cnt));
        if (d_sp) check(cudaFree(d_sp));
    };
    run_attn_case(64, 512, 7, 11, 23, 19, 13, 11, 0, false);       // TC D=512 wrapped SWA + CKV seam
    run_attn_case(13, 512, 7, 11, 23, 19, 13, 11, 0, false);       // pack4 D=512 (4 <= nh < 16) bitwise FP4
    run_attn_case(13, 512, 1, 11, 23, 19, 13, 11, 0, false);       // non-pack4 MQA D=512 (T=1 unsplit)
    run_attn_case(13, 512, 2, 11, 23, 19, 520, 17, 0, false);      // non-pack4 MQA D=512 (max_topk > 512)
    run_attn_case(64, 512, 1, 128, 256, 300, 192, 160, 16, false); // Split-K D=512
    run_attn_case(13, 64, 1, 128, 256, 300, 192, 160, 8, false);   // Split-K D=64
    run_attn_case(13, 64, 5, 11, 23, 19, 13, 11, 0, false);        // generic MQA D=64
    run_attn_case(2, 512, 3, 11, 23, 19, 13, 11, 0, false);        // scalar k_sparse_attn<true> (nh=2)
    run_attn_case(8, 512, 3, 11, 23, 19, 13, 11, 0, true);         // misaligned ckv_fp4 -> scalar fallback
}

void test_mqa_tc_512() {
    if (!tqllm::has_mma_m16n8()) return;

    auto run_tc = [](int nh, int win, int ring_cap, int pos0, int max_topk, bool has_ckv,
                     const std::vector<int> &counts) {
        constexpr int D = 512;
        const int T = int(counts.size());
        const int ckv_rows = std::max(max_topk + 19, 64);
        const size_t ckv_rb = tqllm_cuda::ds41_fp4_row_bytes(D, 16);
        const float scale = 1.0f / std::sqrt(float(D));
        std::mt19937 rng(uint32_t(nh * 409 + win * 17 + pos0 * 13 + int(has_ckv)));
        std::uniform_real_distribution<float> dist(-0.8f, 0.8f);

        std::vector<float> h_q(size_t(T) * nh * D), h_sinks(nh), h_ring(size_t(ring_cap) * D);
        std::vector<float> h_ckv(size_t(ckv_rows) * D);
        for (float &v : h_q) v = dist(rng);
        for (float &v : h_sinks) v = dist(rng);
        h_sinks[0] = -INFINITY;
        for (float &v : h_ring) v = dist(rng);
        for (float &v : h_ckv) v = dist(rng);
        std::vector<int> h_ids(size_t(T) * std::max(1, max_topk), 0);
        for (int t = 0; t < T; ++t)
            for (int i = 0; i < max_topk; ++i) h_ids[size_t(t) * max_topk + i] = (t * 11 + i * 7) % ckv_rows;

        float *d_q = nullptr, *d_s = nullptr, *d_r = nullptr, *d_c = nullptr, *d_o32 = nullptr, *d_o4 = nullptr;
        uint8_t *d_c4 = nullptr;
        int *d_ids = nullptr, *d_cnt = nullptr;
        check(cudaMalloc(&d_q, h_q.size() * sizeof(float)));
        check(cudaMalloc(&d_s, h_sinks.size() * sizeof(float)));
        check(cudaMalloc(&d_r, h_ring.size() * sizeof(float)));
        check(cudaMalloc(&d_c, h_ckv.size() * sizeof(float)));
        check(cudaMalloc(&d_c4, size_t(ckv_rows) * ckv_rb));
        check(cudaMalloc(&d_o32, h_q.size() * sizeof(float)));
        check(cudaMalloc(&d_o4, h_q.size() * sizeof(float)));
        check(cudaMalloc(&d_ids, h_ids.size() * sizeof(int)));
        check(cudaMalloc(&d_cnt, counts.size() * sizeof(int)));
        check(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice));
        check(cudaMemcpy(d_s, h_sinks.data(), h_sinks.size() * sizeof(float), cudaMemcpyHostToDevice));
        check(cudaMemcpy(d_r, h_ring.data(), h_ring.size() * sizeof(float), cudaMemcpyHostToDevice));
        check(cudaMemcpy(d_c, h_ckv.data(), h_ckv.size() * sizeof(float), cudaMemcpyHostToDevice));
        check(cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * sizeof(int), cudaMemcpyHostToDevice));
        check(cudaMemcpy(d_cnt, counts.data(), counts.size() * sizeof(int), cudaMemcpyHostToDevice));

        tqllm_cuda::ds41_fp8_round(d_r, ring_cap, D, nullptr);
        tqllm_cuda::ds41_ckv_write_fp4(d_c, nullptr, d_c4, nullptr, D, 0, 0, ckv_rows, nullptr);
        tqllm_cuda::ds41_fp4_round(d_c, ckv_rows, D, 16, true, nullptr);
        check(cudaMemcpy(h_ring.data(), d_r, h_ring.size() * sizeof(float), cudaMemcpyDeviceToHost));
        check(cudaMemcpy(h_ckv.data(), d_c, h_ckv.size() * sizeof(float), cudaMemcpyDeviceToHost));

        const bool ok32 = tqllm_cuda::ds41_sparse_attn_mqa_tc(
            d_q, d_s, d_r, has_ckv ? d_c : nullptr, d_ids, d_cnt, d_o32,
            nh, D, win, ring_cap, pos0, max_topk, scale, has_ckv, T, nullptr, false);
        const bool ok4 = tqllm_cuda::ds41_sparse_attn_mqa_tc(
            d_q, d_s, d_r, has_ckv ? d_c4 : nullptr, d_ids, d_cnt, d_o4,
            nh, D, win, ring_cap, pos0, max_topk, scale, has_ckv, T, nullptr, true);
        if (!ok32 || !ok4)
            throw std::runtime_error("ds41_sparse_attn_mqa_tc did not dispatch on sm_80+");

        // Dispatch guards: reject small nh, T=1, wrong D, misaligned ring/ckv.
        if (tqllm_cuda::ds41_sparse_attn_mqa_tc(d_q, d_s, d_r, d_c4, d_ids, d_cnt, d_o4,
                                                13, D, win, ring_cap, pos0, max_topk, scale, has_ckv, T, nullptr, true) ||
            tqllm_cuda::ds41_sparse_attn_mqa_tc(d_q, d_s, d_r, d_c4, d_ids, d_cnt, d_o4,
                                                nh, D, win, ring_cap, pos0, max_topk, scale, has_ckv, 1, nullptr, true) ||
            tqllm_cuda::ds41_sparse_attn_mqa_tc(d_q, d_s, d_r, d_c4, d_ids, d_cnt, d_o4,
                                                nh, 256, win, ring_cap, pos0, max_topk, scale, has_ckv, T, nullptr, true) ||
            tqllm_cuda::ds41_sparse_attn_mqa_tc(d_q, d_s, d_r + 1, d_c4, d_ids, d_cnt, d_o4,
                                                nh, D, win, ring_cap, pos0, max_topk, scale, has_ckv, T, nullptr, true) ||
            tqllm_cuda::ds41_sparse_attn_mqa_tc(d_q, d_s, d_r, d_c4 + 4, d_ids, d_cnt, d_o4,
                                                nh, D, win, ring_cap, pos0, max_topk, scale, true, T, nullptr, true))
            throw std::runtime_error("ds41_sparse_attn_mqa_tc failed to reject unsupported geometry/alignment");

        check(cudaDeviceSynchronize());
        std::vector<float> o32(h_q.size()), o4(h_q.size());
        check(cudaMemcpy(o32.data(), d_o32, o32.size() * sizeof(float), cudaMemcpyDeviceToHost));
        check(cudaMemcpy(o4.data(), d_o4, o4.size() * sizeof(float), cudaMemcpyDeviceToHost));

        if (std::memcmp(o32.data(), o4.data(), o32.size() * sizeof(float)) != 0)
            throw std::runtime_error("mqa_tc ckv_fp4 differs bitwise from rounded FP32");

        double max_abs = 0.0, sq_err = 0.0, sq_ref = 0.0;
        for (int t = 0; t < T; ++t) {
            const int pos = pos0 + t;
            const int n_swa = std::min(pos + 1, win);
            const int p_start = pos + 1 - n_swa;
            const int n_comp = has_ckv ? std::clamp(counts[t], 0, max_topk) : 0;
            for (int h = 0; h < nh; ++h) {
                const float *qh = h_q.data() + (size_t(t) * nh + h) * D;
                double m = std::max(double(h_sinks[h]), -1e30);
                std::vector<double> scores;
                scores.reserve(size_t(n_swa + n_comp));
                for (int i = 0; i < n_swa; ++i) {
                    const float *kv = h_ring.data() + size_t((p_start + i) % ring_cap) * D;
                    double dot = 0.0;
                    for (int d = 0; d < D; ++d) dot += double(qh[d]) * kv[d];
                    const double s = dot * scale;
                    scores.push_back(s);
                    if (s > m) m = s;
                }
                for (int i = 0; i < n_comp; ++i) {
                    const float *kv = h_ckv.data() + size_t(h_ids[size_t(t) * max_topk + i]) * D;
                    double dot = 0.0;
                    for (int d = 0; d < D; ++d) dot += double(qh[d]) * kv[d];
                    const double s = dot * scale;
                    scores.push_back(s);
                    if (s > m) m = s;
                }
                double den = std::exp(double(h_sinks[h]) - m);
                std::vector<double> w(scores.size());
                for (size_t i = 0; i < scores.size(); ++i) den += (w[i] = std::exp(scores[i] - m));
                for (int d = 0; d < D; ++d) {
                    double acc = 0.0;
                    for (int i = 0; i < n_swa; ++i)
                        acc += w[size_t(i)] * h_ring[size_t((p_start + i) % ring_cap) * D + d];
                    for (int i = 0; i < n_comp; ++i)
                        acc += w[size_t(n_swa + i)] * h_ckv[size_t(h_ids[size_t(t) * max_topk + i]) * D + d];
                    const double ref = acc / den;
                    const double got = o4[(size_t(t) * nh + h) * D + d];
                    if (!std::isfinite(got))
                        throw std::runtime_error("mqa_tc produced non-finite output");
                    const double err = std::abs(got - ref);
                    max_abs = std::max(max_abs, err);
                    sq_err += err * err;
                    sq_ref += ref * ref;
                }
            }
        }
        const double rel_l2 = std::sqrt(sq_err / std::max(1e-30, sq_ref));
        if (!(max_abs < 5e-6 && rel_l2 < 5e-6))
            throw std::runtime_error("mqa_tc accuracy mismatch: max_abs=" + std::to_string(max_abs) +
                                     " rel_l2=" + std::to_string(rel_l2));

        check(cudaFree(d_q)); check(cudaFree(d_s)); check(cudaFree(d_r)); check(cudaFree(d_c));
        check(cudaFree(d_c4)); check(cudaFree(d_o32)); check(cudaFree(d_o4));
        check(cudaFree(d_ids)); check(cudaFree(d_cnt));
    };

    run_tc(64, 11, 23, 19, 13, true, {0, 1, 5, 11, 13, 8, 12});         // wrapped ring, odd SWA/CKV seam, -inf sink
    run_tc(20, 9, 19, 14, 24, true, {0, 7, 15, 16, 17});                // non-multiple-of-16 head tail
    run_tc(64, 17, 37, 29, 512, true, {-1, 0, 1, 15, 16, 17, 512, 513}); // clamps + 16-row tile boundaries
    run_tc(64, 13, 29, 4, 16, false, {0, 0, 0});                        // SWA-only growing window

    // Outlier clamping (> 65504 in Q and SWA with zero entries): must produce finite non-NaN output.
    {
        constexpr int D = 512, nh = 16, T = 2, win = 4, ring_cap = 8;
        std::vector<float> h_q(size_t(T) * nh * D, 0.0f), h_s(nh, 0.0f), h_r(size_t(ring_cap) * D, 0.0f);
        h_q[0] = 80000.0f; h_q[1] = -90000.0f; h_r[0] = 75000.0f; h_r[D] = 0.0f;
        std::vector<int> h_cnt(T, 0), h_ids(T, 0);
        float *dq = nullptr, *ds = nullptr, *dr = nullptr, *dout = nullptr;
        int *dids = nullptr, *dcnt = nullptr;
        check(cudaMalloc(&dq, h_q.size() * sizeof(float))); check(cudaMalloc(&ds, h_s.size() * sizeof(float)));
        check(cudaMalloc(&dr, h_r.size() * sizeof(float))); check(cudaMalloc(&dout, h_q.size() * sizeof(float)));
        check(cudaMalloc(&dids, h_ids.size() * sizeof(int))); check(cudaMalloc(&dcnt, h_cnt.size() * sizeof(int)));
        check(cudaMemcpy(dq, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice));
        check(cudaMemcpy(ds, h_s.data(), h_s.size() * sizeof(float), cudaMemcpyHostToDevice));
        check(cudaMemcpy(dr, h_r.data(), h_r.size() * sizeof(float), cudaMemcpyHostToDevice));
        check(cudaMemcpy(dids, h_ids.data(), h_ids.size() * sizeof(int), cudaMemcpyHostToDevice));
        check(cudaMemcpy(dcnt, h_cnt.data(), h_cnt.size() * sizeof(int), cudaMemcpyHostToDevice));
        const bool ok = tqllm_cuda::ds41_sparse_attn_mqa_tc(
            dq, ds, dr, nullptr, dids, dcnt, dout, nh, D, win, ring_cap, 2, 0,
            1.0f / std::sqrt(float(D)), false, T, nullptr, true);
        check(cudaDeviceSynchronize());
        std::vector<float> got(h_q.size());
        check(cudaMemcpy(got.data(), dout, got.size() * sizeof(float), cudaMemcpyDeviceToHost));
        check(cudaFree(dq)); check(cudaFree(ds)); check(cudaFree(dr)); check(cudaFree(dout));
        check(cudaFree(dids)); check(cudaFree(dcnt));
        if (!ok) throw std::runtime_error("mqa_tc outlier check did not dispatch");
        for (float v : got) if (!std::isfinite(v)) throw std::runtime_error("mqa_tc outlier clamp produced NaN/Inf");
    }
}

void test_hc_post_inplace_and_swiglu_half() {
    auto run_hc = [](int hc, int H, int T) {
        std::mt19937 rng(2026 + hc * 17 + T);
        std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
        std::vector<float> hy(size_t(T) * H), hres(size_t(T) * hc * H);
        std::vector<float> hpost(size_t(T) * hc), hcomb(size_t(T) * hc * hc);
        for (float &v : hy) v = dist(rng);
        for (float &v : hres) v = dist(rng);
        for (float &v : hpost) v = dist(rng);
        for (float &v : hcomb) v = dist(rng);
        float *dy = nullptr, *dres = nullptr, *dpost = nullptr, *dcomb = nullptr, *dout = nullptr;
        check(cudaMalloc(&dy, hy.size() * sizeof(float)));
        check(cudaMalloc(&dres, hres.size() * sizeof(float)));
        check(cudaMalloc(&dpost, hpost.size() * sizeof(float)));
        check(cudaMalloc(&dcomb, hcomb.size() * sizeof(float)));
        check(cudaMalloc(&dout, hres.size() * sizeof(float)));
        check(cudaMemcpy(dy, hy.data(), hy.size() * sizeof(float), cudaMemcpyHostToDevice));
        check(cudaMemcpy(dres, hres.data(), hres.size() * sizeof(float), cudaMemcpyHostToDevice));
        check(cudaMemcpy(dpost, hpost.data(), hpost.size() * sizeof(float), cudaMemcpyHostToDevice));
        check(cudaMemcpy(dcomb, hcomb.data(), hcomb.size() * sizeof(float), cudaMemcpyHostToDevice));
        tqllm_cuda::ds41_hc_post(dy, dres, dpost, dcomb, dout, hc, H, T, nullptr);
        tqllm_cuda::ds41_hc_post(dy, dres, dpost, dcomb, dres, hc, H, T, nullptr);
        check(cudaDeviceSynchronize());
        std::vector<uint32_t> ref_bits(hres.size()), in_bits(hres.size());
        check(cudaMemcpy(ref_bits.data(), dout, ref_bits.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        check(cudaMemcpy(in_bits.data(), dres, in_bits.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        check(cudaFree(dy)); check(cudaFree(dres)); check(cudaFree(dpost)); check(cudaFree(dcomb)); check(cudaFree(dout));
        if (ref_bits != in_bits) throw std::runtime_error("ds41_hc_post in-place != out-of-place");
        std::vector<float> got(hres.size());
        std::memcpy(got.data(), in_bits.data(), got.size() * sizeof(float));
        for (int t = 0; t < T; ++t) {
            for (int c = 0; c < hc; ++c) {
                for (int d = 0; d < H; ++d) {
                    float exp = hpost[size_t(t) * hc + c] * hy[size_t(t) * H + d];
                    for (int r = 0; r < hc; ++r)
                        exp += hcomb[(size_t(t) * hc + r) * hc + c] * hres[(size_t(t) * hc + r) * H + d];
                    if (std::fabs(got[(size_t(t) * hc + c) * H + d] - exp) > 1e-5f)
                        throw std::runtime_error("ds41_hc_post CPU reference mismatch");
                }
            }
        }
    };
    run_hc(4, 5120, 1);
    run_hc(4, 257, 17);
    run_hc(3, 128, 5);
    // Bitwise parity: ds41_swiglu_clamp_f32_to_half vs ds41_swiglu_clamp_f32_to_f32 + common::f32_to_half.
    constexpr int N = 4099;
    std::mt19937 rng(99);
    std::uniform_real_distribution<float> dist(-12.0f, 12.0f);
    std::vector<float> hg(N), hu(N);
    for (int i = 0; i < N; ++i) { hg[i] = dist(rng); hu[i] = dist(rng); }
    float *dg = nullptr, *du = nullptr, *df = nullptr;
    __half *dh0 = nullptr, *dh1 = nullptr;
    check(cudaMalloc(&dg, N * sizeof(float))); check(cudaMalloc(&du, N * sizeof(float)));
    check(cudaMalloc(&df, N * sizeof(float))); check(cudaMalloc(&dh0, N * sizeof(__half)));
    check(cudaMalloc(&dh1, N * sizeof(__half)));
    check(cudaMemcpy(dg, hg.data(), N * sizeof(float), cudaMemcpyHostToDevice));
    check(cudaMemcpy(du, hu.data(), N * sizeof(float), cudaMemcpyHostToDevice));
    tqllm_cuda::ds41_swiglu_clamp_f32_to_f32(dg, du, df, N, 7.0f, nullptr);
    tqllm_cuda::common::f32_to_half(df, dh0, N, nullptr);
    tqllm_cuda::ds41_swiglu_clamp_f32_to_half(dg, du, dh1, N, 7.0f, nullptr);
    check(cudaDeviceSynchronize());
    std::vector<uint16_t> b0(N), b1(N);
    check(cudaMemcpy(b0.data(), dh0, N * sizeof(uint16_t), cudaMemcpyDeviceToHost));
    check(cudaMemcpy(b1.data(), dh1, N * sizeof(uint16_t), cudaMemcpyDeviceToHost));
    check(cudaFree(dg)); check(cudaFree(du)); check(cudaFree(df)); check(cudaFree(dh0)); check(cudaFree(dh1));
    if (b0 != b1) throw std::runtime_error("ds41_swiglu_clamp_f32_to_half bit mismatch");
}

void test_fp8_round_to_half() {
    constexpr int rows = 17, cols = 256, N = rows * cols;
    std::mt19937 rng(7331);
    std::uniform_real_distribution<float> dist(-25.0f, 25.0f);
    std::vector<float> hx(N);
    for (int i = 0; i < N; ++i) hx[i] = dist(rng);
    hx[0] = 0.0f;
    hx[1] = -0.0f;
    hx[2] = 1e6f;
    hx[3] = -1e6f;
    hx[4] = 1e-9f;
    float *dx = nullptr, *dr = nullptr;
    __half *dh0 = nullptr, *dh1 = nullptr;
    check(cudaMalloc(&dx, N * sizeof(float)));
    check(cudaMalloc(&dr, N * sizeof(float)));
    check(cudaMalloc(&dh0, N * sizeof(__half)));
    check(cudaMalloc(&dh1, N * sizeof(__half)));
    check(cudaMemcpy(dx, hx.data(), N * sizeof(float), cudaMemcpyHostToDevice));
    check(cudaMemcpy(dr, hx.data(), N * sizeof(float), cudaMemcpyHostToDevice));
    tqllm_cuda::ds41_fp8_round(dr, rows, cols, nullptr);
    tqllm_cuda::common::f32_to_half(dr, dh0, N, nullptr);
    tqllm_cuda::ds41_fp8_round_to_half(dx, dh1, rows, cols, nullptr);
    check(cudaDeviceSynchronize());
    std::vector<uint16_t> b0(N), b1(N);
    check(cudaMemcpy(b0.data(), dh0, N * sizeof(uint16_t), cudaMemcpyDeviceToHost));
    check(cudaMemcpy(b1.data(), dh1, N * sizeof(uint16_t), cudaMemcpyDeviceToHost));
    check(cudaFree(dx)); check(cudaFree(dr)); check(cudaFree(dh0)); check(cudaFree(dh1));
    if (b0 != b1) throw std::runtime_error("ds41_fp8_round_to_half bit mismatch");
}

void test_swa_fp16_parity() {
    auto run_case = [](int nh, int D, int T, int win, int ring_cap, int pos0, int max_topk, int n_comp, int split_k) {
        const int n_ckv_rows = std::max(max_topk + 13, 64);
        const size_t ckv_rb = tqllm_cuda::ds41_fp4_row_bytes(D, 16);
        std::mt19937 rng(uint32_t(9001 + nh * 31 + D + T * 13 + split_k * 7));
        std::uniform_real_distribution<float> dist(-1.5f, 1.5f);
        std::vector<float> h_q(size_t(T) * nh * D), h_sinks(nh), h_kv(size_t(ring_cap) * D), h_ckv(size_t(n_ckv_rows) * D);
        for (float &v : h_q) v = dist(rng);
        for (float &v : h_sinks) v = dist(rng);
        h_sinks[0] = -INFINITY;
        for (float &v : h_kv) v = dist(rng);
        for (float &v : h_ckv) v = dist(rng);
        std::vector<int> h_ids(size_t(T) * max_topk), h_cnt(T, n_comp);
        for (int t = 0; t < T; ++t)
            for (int i = 0; i < max_topk; ++i) h_ids[size_t(t) * max_topk + i] = (t * 5 + i * 3) % n_ckv_rows;

        float *d_q = nullptr, *d_s = nullptr, *d_kv = nullptr, *d_r32 = nullptr, *d_c = nullptr;
        float *d_o0 = nullptr, *d_o1 = nullptr, *d_sp = nullptr;
        __half *d_r16 = nullptr;
        uint8_t *d_c4 = nullptr;
        int *d_ids = nullptr, *d_cnt = nullptr;
        check(cudaMalloc(&d_q, h_q.size() * sizeof(float)));
        check(cudaMalloc(&d_s, h_sinks.size() * sizeof(float)));
        check(cudaMalloc(&d_kv, h_kv.size() * sizeof(float)));
        check(cudaMalloc(&d_r32, h_kv.size() * sizeof(float)));
        check(cudaMalloc(&d_r16, h_kv.size() * sizeof(__half)));
        check(cudaMalloc(&d_c, h_ckv.size() * sizeof(float)));
        check(cudaMalloc(&d_c4, size_t(n_ckv_rows) * ckv_rb));
        check(cudaMalloc(&d_o0, h_q.size() * sizeof(float)));
        check(cudaMalloc(&d_o1, h_q.size() * sizeof(float)));
        check(cudaMalloc(&d_ids, h_ids.size() * sizeof(int)));
        check(cudaMalloc(&d_cnt, h_cnt.size() * sizeof(int)));
        if (split_k > 0) check(cudaMalloc(&d_sp, size_t(split_k) * nh * (D + 2) * sizeof(float)));
        check(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice));
        check(cudaMemcpy(d_s, h_sinks.data(), h_sinks.size() * sizeof(float), cudaMemcpyHostToDevice));
        check(cudaMemcpy(d_kv, h_kv.data(), h_kv.size() * sizeof(float), cudaMemcpyHostToDevice));
        check(cudaMemcpy(d_c, h_ckv.data(), h_ckv.size() * sizeof(float), cudaMemcpyHostToDevice));
        check(cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * sizeof(int), cudaMemcpyHostToDevice));
        check(cudaMemcpy(d_cnt, h_cnt.data(), h_cnt.size() * sizeof(int), cudaMemcpyHostToDevice));

        tqllm_cuda::ds41_fp8_round(d_kv, ring_cap, D, nullptr);
        tqllm_cuda::ds41_ckv_write_fp4(d_c, nullptr, d_c4, nullptr, D, 0, 0, n_ckv_rows, nullptr);
        // Populate both FP32 and FP16 rings across ring wrap.
        const int write_pos = std::max(0, pos0 + T - ring_cap);
        tqllm_cuda::ds41_swa_write_ring(d_kv, d_r32, D, ring_cap, write_pos, ring_cap, nullptr, false);
        tqllm_cuda::ds41_swa_write_ring(d_kv, d_r16, D, ring_cap, write_pos, ring_cap, nullptr, true);

        const float scale = 1.0f / std::sqrt(float(D));
        tqllm_cuda::ds41_sparse_attn(d_q, d_s, d_r32, d_c4, d_ids, d_cnt, d_o0,
                                     nh, D, win, ring_cap, pos0, max_topk, scale, true, T, nullptr, d_sp, split_k, true, false);
        tqllm_cuda::ds41_sparse_attn(d_q, d_s, d_r16, d_c4, d_ids, d_cnt, d_o1,
                                     nh, D, win, ring_cap, pos0, max_topk, scale, true, T, nullptr, d_sp, split_k, true, true);
        check(cudaDeviceSynchronize());

        std::vector<float> o0(h_q.size()), o1(h_q.size());
        check(cudaMemcpy(o0.data(), d_o0, o0.size() * sizeof(float), cudaMemcpyDeviceToHost));
        check(cudaMemcpy(o1.data(), d_o1, o1.size() * sizeof(float), cudaMemcpyDeviceToHost));
        check(cudaFree(d_q)); check(cudaFree(d_s)); check(cudaFree(d_kv)); check(cudaFree(d_r32));
        check(cudaFree(d_r16)); check(cudaFree(d_c)); check(cudaFree(d_c4)); check(cudaFree(d_o0));
        check(cudaFree(d_o1)); check(cudaFree(d_ids)); check(cudaFree(d_cnt));
        if (d_sp) check(cudaFree(d_sp));

        float max_diff = 0.0f;
        for (size_t i = 0; i < o0.size(); ++i) {
            if (!std::isfinite(o1[i])) throw std::runtime_error("swa_fp16 produced non-finite output");
            max_diff = std::max(max_diff, std::fabs(o0[i] - o1[i]));
        }
        if (max_diff > 1e-6f)
            throw std::runtime_error("swa_fp16 parity mismatch: max_diff=" + std::to_string(max_diff));
    };
    run_case(64, 512, 7, 11, 23, 19, 13, 11, 0);        // TC prefill D=512 wrapped SWA + CKV
    run_case(64, 512, 1, 128, 256, 300, 192, 160, 16);  // TC Split-K decode D=512
    run_case(13, 512, 5, 11, 23, 19, 13, 11, 0);        // MQA non-TC D=512
    run_case(13, 64, 1, 128, 256, 300, 192, 160, 8);    // Split-K D=64
    run_case(2, 512, 3, 11, 23, 19, 13, 11, 0);         // scalar k_sparse_attn fallback
}

void test_idx_score_tc_fp4() {
    if (!tqllm::has_mma_m16n8()) return;
    auto run_case = [](int T, int pos0, int ratio, bool src, bool mask) {
        constexpr int idx_h = 32, idx_d = 128, cand_blk = 8, top_k = 16;
        const int max_valid = (pos0 + T) / ratio;
        const int stride_blk = (max_valid + cand_blk - 1) / cand_blk;
        const size_t ik_rb = tqllm_cuda::ds41_fp4_row_bytes(idx_d, 32);
        std::mt19937 rng(uint32_t(4242 + T * 19 + pos0 + int(src) * 3 + int(mask) * 7));
        std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
        std::vector<float> h_iq(size_t(T) * idx_h * idx_d), h_iw(size_t(T) * idx_h), h_ik(size_t(max_valid) * idx_d);
        for (float &v : h_iq) v = dist(rng);
        for (float &v : h_iw) v = std::fabs(dist(rng)) + 0.05f;
        for (float &v : h_ik) v = dist(rng);
        std::vector<uint8_t> h_mask(size_t(T) * stride_blk, 1);
        for (size_t i = 0; i < h_mask.size(); ++i) h_mask[i] = uint8_t((i % 3) != 1);

        float *d_iq = nullptr, *d_iw = nullptr, *d_ik = nullptr;
        uint8_t *d_ik4 = nullptr, *d_m0 = nullptr, *d_m1 = nullptr;
        float *d_sc0 = nullptr, *d_sc1 = nullptr, *d_bm0 = nullptr, *d_bm1 = nullptr;
        int *d_id0 = nullptr, *d_id1 = nullptr, *d_c0 = nullptr, *d_c1 = nullptr;
        check(cudaMalloc(&d_iq, h_iq.size() * sizeof(float)));
        check(cudaMalloc(&d_iw, h_iw.size() * sizeof(float)));
        check(cudaMalloc(&d_ik, h_ik.size() * sizeof(float)));
        check(cudaMalloc(&d_ik4, size_t(max_valid) * ik_rb));
        check(cudaMalloc(&d_sc0, size_t(T) * max_valid * sizeof(float)));
        check(cudaMalloc(&d_sc1, size_t(T) * max_valid * sizeof(float)));
        check(cudaMalloc(&d_bm0, size_t(T) * stride_blk * sizeof(float)));
        check(cudaMalloc(&d_bm1, size_t(T) * stride_blk * sizeof(float)));
        check(cudaMalloc(&d_m0, h_mask.size()));
        check(cudaMalloc(&d_m1, h_mask.size()));
        check(cudaMalloc(&d_id0, size_t(T) * top_k * sizeof(int)));
        check(cudaMalloc(&d_id1, size_t(T) * top_k * sizeof(int)));
        check(cudaMalloc(&d_c0, size_t(T) * sizeof(int)));
        check(cudaMalloc(&d_c1, size_t(T) * sizeof(int)));
        check(cudaMemcpy(d_iq, h_iq.data(), h_iq.size() * sizeof(float), cudaMemcpyHostToDevice));
        check(cudaMemcpy(d_iw, h_iw.data(), h_iw.size() * sizeof(float), cudaMemcpyHostToDevice));
        check(cudaMemcpy(d_ik, h_ik.data(), h_ik.size() * sizeof(float), cudaMemcpyHostToDevice));
        check(cudaMemcpy(d_m0, h_mask.data(), h_mask.size(), cudaMemcpyHostToDevice));
        check(cudaMemcpy(d_m1, h_mask.data(), h_mask.size(), cudaMemcpyHostToDevice));

        tqllm_cuda::ds41_fp4_round(d_iq, T * idx_h, idx_d, 32, false, nullptr);
        tqllm_cuda::ds41_ckv_write_fp4(nullptr, d_ik, nullptr, d_ik4, 0, idx_d, 0, max_valid, nullptr);
        tqllm_cuda::ds41_fp4_round(d_ik, max_valid, idx_d, 32, false, nullptr);

        const int cand_top_k = std::max(1, stride_blk / 2);
        tqllm_cuda::ds41_indexer_select(d_iq, d_iw, d_ik, d_m0, d_m0, d_id0, d_c0, d_sc0, d_bm0,
                                        idx_h, idx_d, top_k, cand_blk, cand_top_k, src, mask, ratio, pos0,
                                        max_valid, stride_blk, T, nullptr, stride_blk, false, false);
        tqllm_cuda::ds41_indexer_select(d_iq, d_iw, d_ik4, d_m1, d_m1, d_id1, d_c1, d_sc1, d_bm1,
                                        idx_h, idx_d, top_k, cand_blk, cand_top_k, src, mask, ratio, pos0,
                                        max_valid, stride_blk, T, nullptr, stride_blk, true, true);
        check(cudaDeviceSynchronize());

        std::vector<float> sc0(size_t(T) * max_valid), sc1(size_t(T) * max_valid);
        std::vector<int> id0(size_t(T) * top_k), id1(size_t(T) * top_k), c0(T), c1(T);
        std::vector<uint8_t> m0(h_mask.size()), m1(h_mask.size());
        check(cudaMemcpy(sc0.data(), d_sc0, sc0.size() * sizeof(float), cudaMemcpyDeviceToHost));
        check(cudaMemcpy(sc1.data(), d_sc1, sc1.size() * sizeof(float), cudaMemcpyDeviceToHost));
        check(cudaMemcpy(id0.data(), d_id0, id0.size() * sizeof(int), cudaMemcpyDeviceToHost));
        check(cudaMemcpy(id1.data(), d_id1, id1.size() * sizeof(int), cudaMemcpyDeviceToHost));
        check(cudaMemcpy(c0.data(), d_c0, c0.size() * sizeof(int), cudaMemcpyDeviceToHost));
        check(cudaMemcpy(c1.data(), d_c1, c1.size() * sizeof(int), cudaMemcpyDeviceToHost));
        check(cudaMemcpy(m0.data(), d_m0, m0.size(), cudaMemcpyDeviceToHost));
        check(cudaMemcpy(m1.data(), d_m1, m1.size(), cudaMemcpyDeviceToHost));
        check(cudaFree(d_iq)); check(cudaFree(d_iw)); check(cudaFree(d_ik)); check(cudaFree(d_ik4));
        check(cudaFree(d_sc0)); check(cudaFree(d_sc1)); check(cudaFree(d_bm0)); check(cudaFree(d_bm1));
        check(cudaFree(d_m0)); check(cudaFree(d_m1)); check(cudaFree(d_id0)); check(cudaFree(d_id1));
        check(cudaFree(d_c0)); check(cudaFree(d_c1));

        for (int t = 0; t < T; ++t) {
            const int vlen = (pos0 + t + 1) / ratio;
            for (int k = 0; k < vlen; ++k) {
                const float a = sc0[size_t(t) * max_valid + k];
                const float b = sc1[size_t(t) * max_valid + k];
                if (std::isinf(a) && std::isinf(b) && (a < 0) == (b < 0)) continue;
                if (!std::isfinite(b) || std::fabs(a - b) > 1e-4f)
                    throw std::runtime_error("idx_score_tc_fp4 score mismatch: ref=" + std::to_string(a) +
                                             " got=" + std::to_string(b));
            }
        }
        if (id0 != id1 || c0 != c1 || m0 != m1)
            throw std::runtime_error("idx_score_tc_fp4 topk/mask mismatch");
    };
    run_case(1, 1036, 1, true, false);    // decode T=1, non-multiple-of-8 valid_len=1037
    run_case(9, 1029, 1, true, false);    // prefill T=9, source + multi-block per warp
    run_case(9, 1029, 2, false, true);    // prefill T=9, ratio=2, masked consumer
    run_case(3, 53, 1, false, true);      // short tail with masked blocks
}

void test_dpos_graph_replay() {
    if (!tqllm::has_mma_m16n8()) return;
    constexpr int nh = 64, D = 512, rd = 64, win = 128, ring_cap = 140;
    constexpr int idx_h = 32, idx_d = 128, cand_blk = 8, top_k = 32, ratio = 2, split_k = 8;
    constexpr int base_pos = 276;  // crosses ring_cap=140 wrap (276%140=136 -> 137,138,139,0,1)
    constexpr int steps = 6;
    constexpr int max_valid = (base_pos + steps + 16) / ratio;
    constexpr int stride_blk = (max_valid + cand_blk - 1) / cand_blk;
    const size_t ckv_rb = tqllm_cuda::ds41_fp4_row_bytes(D, 16);
    const size_t ik_rb = tqllm_cuda::ds41_fp4_row_bytes(idx_d, 32);

    std::mt19937 rng(314159);
    std::uniform_real_distribution<float> dist(-1.5f, 1.5f);
    std::vector<float> h_freqs(rd / 2), h_sinks(nh), h_q(nh * D), h_kv(D), h_lat(D), h_ik(idx_d);
    std::vector<float> h_iq(idx_h * idx_d), h_iw(idx_h), h_ring_init(ring_cap * D);
    std::vector<float> h_ckv_init(max_valid * D), h_ik_init(max_valid * idx_d);
    for (int i = 0; i < rd / 2; ++i) h_freqs[i] = std::pow(10000.0f, -2.0f * i / float(rd));
    for (float &v : h_sinks) v = dist(rng);
    for (float &v : h_q) v = dist(rng);
    for (float &v : h_kv) v = dist(rng);
    for (float &v : h_lat) v = dist(rng);
    for (float &v : h_ik) v = dist(rng);
    for (float &v : h_iq) v = dist(rng);
    for (float &v : h_iw) v = std::fabs(dist(rng)) + 0.05f;
    for (float &v : h_ring_init) v = dist(rng);
    for (float &v : h_ckv_init) v = dist(rng);
    for (float &v : h_ik_init) v = dist(rng);

    cudaStream_t st = nullptr;
    check(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    float *d_freqs = nullptr, *d_sinks = nullptr, *d_q0 = nullptr, *d_q1 = nullptr;
    float *d_kv0 = nullptr, *d_kv1 = nullptr, *d_lat0 = nullptr, *d_lat1 = nullptr;
    float *d_ik0 = nullptr, *d_ik1 = nullptr, *d_iq0 = nullptr, *d_iq1 = nullptr, *d_iw = nullptr;
    float *d_sc0 = nullptr, *d_sc1 = nullptr, *d_bm0 = nullptr, *d_bm1 = nullptr;
    float *d_sp0 = nullptr, *d_sp1 = nullptr, *d_o0 = nullptr, *d_o1 = nullptr;
    float *d_ring_tmp = nullptr, *d_ckv_tmp = nullptr, *d_ik_tmp = nullptr;
    __half *d_r0 = nullptr, *d_r1 = nullptr;
    uint8_t *d_c0 = nullptr, *d_c1 = nullptr, *d_k0 = nullptr, *d_k1 = nullptr, *d_m0 = nullptr, *d_m1 = nullptr;
    int *d_id0 = nullptr, *d_id1 = nullptr, *d_cnt0 = nullptr, *d_cnt1 = nullptr, *d_pos = nullptr, *h_pos = nullptr;
    check(cudaMalloc(&d_freqs, h_freqs.size() * sizeof(float)));
    check(cudaMalloc(&d_sinks, h_sinks.size() * sizeof(float)));
    check(cudaMalloc(&d_q0, h_q.size() * sizeof(float))); check(cudaMalloc(&d_q1, h_q.size() * sizeof(float)));
    check(cudaMalloc(&d_kv0, h_kv.size() * sizeof(float))); check(cudaMalloc(&d_kv1, h_kv.size() * sizeof(float)));
    check(cudaMalloc(&d_lat0, h_lat.size() * sizeof(float))); check(cudaMalloc(&d_lat1, h_lat.size() * sizeof(float)));
    check(cudaMalloc(&d_ik0, h_ik.size() * sizeof(float))); check(cudaMalloc(&d_ik1, h_ik.size() * sizeof(float)));
    check(cudaMalloc(&d_iq0, h_iq.size() * sizeof(float))); check(cudaMalloc(&d_iq1, h_iq.size() * sizeof(float)));
    check(cudaMalloc(&d_iw, h_iw.size() * sizeof(float)));
    check(cudaMalloc(&d_sc0, max_valid * sizeof(float))); check(cudaMalloc(&d_sc1, max_valid * sizeof(float)));
    check(cudaMalloc(&d_bm0, stride_blk * sizeof(float))); check(cudaMalloc(&d_bm1, stride_blk * sizeof(float)));
    check(cudaMalloc(&d_sp0, size_t(split_k) * nh * (D + 2) * sizeof(float)));
    check(cudaMalloc(&d_sp1, size_t(split_k) * nh * (D + 2) * sizeof(float)));
    check(cudaMalloc(&d_o0, h_q.size() * sizeof(float))); check(cudaMalloc(&d_o1, h_q.size() * sizeof(float)));
    check(cudaMalloc(&d_ring_tmp, h_ring_init.size() * sizeof(float)));
    check(cudaMalloc(&d_ckv_tmp, h_ckv_init.size() * sizeof(float)));
    check(cudaMalloc(&d_ik_tmp, h_ik_init.size() * sizeof(float)));
    check(cudaMalloc(&d_r0, size_t(ring_cap) * D * sizeof(__half)));
    check(cudaMalloc(&d_r1, size_t(ring_cap) * D * sizeof(__half)));
    check(cudaMalloc(&d_c0, size_t(max_valid) * ckv_rb)); check(cudaMalloc(&d_c1, size_t(max_valid) * ckv_rb));
    check(cudaMalloc(&d_k0, size_t(max_valid) * ik_rb)); check(cudaMalloc(&d_k1, size_t(max_valid) * ik_rb));
    check(cudaMalloc(&d_m0, stride_blk)); check(cudaMalloc(&d_m1, stride_blk));
    check(cudaMalloc(&d_id0, top_k * sizeof(int))); check(cudaMalloc(&d_id1, top_k * sizeof(int)));
    check(cudaMalloc(&d_cnt0, sizeof(int))); check(cudaMalloc(&d_cnt1, sizeof(int)));
    check(cudaMalloc(&d_pos, sizeof(int))); check(cudaMallocHost(&h_pos, sizeof(int)));

    check(cudaMemcpy(d_freqs, h_freqs.data(), h_freqs.size() * sizeof(float), cudaMemcpyHostToDevice));
    check(cudaMemcpy(d_sinks, h_sinks.data(), h_sinks.size() * sizeof(float), cudaMemcpyHostToDevice));
    check(cudaMemcpy(d_iw, h_iw.data(), h_iw.size() * sizeof(float), cudaMemcpyHostToDevice));
    check(cudaMemcpy(d_ring_tmp, h_ring_init.data(), h_ring_init.size() * sizeof(float), cudaMemcpyHostToDevice));
    check(cudaMemcpy(d_ckv_tmp, h_ckv_init.data(), h_ckv_init.size() * sizeof(float), cudaMemcpyHostToDevice));
    check(cudaMemcpy(d_ik_tmp, h_ik_init.data(), h_ik_init.size() * sizeof(float), cudaMemcpyHostToDevice));
    tqllm_cuda::ds41_fp8_round(d_ring_tmp, ring_cap, D, st);
    tqllm_cuda::ds41_swa_write_ring(d_ring_tmp, d_r0, D, ring_cap, 0, ring_cap, st, true);
    tqllm_cuda::ds41_swa_write_ring(d_ring_tmp, d_r1, D, ring_cap, 0, ring_cap, st, true);
    tqllm_cuda::ds41_ckv_write_fp4(d_ckv_tmp, d_ik_tmp, d_c0, d_k0, D, idx_d, 0, max_valid, st);
    tqllm_cuda::ds41_ckv_write_fp4(d_ckv_tmp, d_ik_tmp, d_c1, d_k1, D, idx_d, 0, max_valid, st);
    check(cudaStreamSynchronize(st));

    const float scale = 1.0f / std::sqrt(float(D));
    const int cand_top_k = std::max(1, stride_blk / 2);
    cudaGraph_t raw = tqllm::capture_graph(st, [&] {
        tqllm_cuda::ds41_rope_tail(d_q1, nh, D, rd, d_freqs, base_pos, 1, false, 1, st, d_pos, 0);
        tqllm_cuda::ds41_rope_tail(d_kv1, 1, D, rd, d_freqs, base_pos, 1, false, 1, st, d_pos, 0);
        tqllm_cuda::ds41_fp8_round(d_kv1, 1, D, st);
        tqllm_cuda::ds41_swa_write_ring(d_kv1, d_r1, D, ring_cap, base_pos, 1, st, true, d_pos);
        tqllm_cuda::ds41_rope_tail(d_ik1, 1, idx_d, rd, d_freqs, base_pos, ratio, false, 1, st, d_pos, ratio);
        tqllm_cuda::ds41_rope_tail(d_lat1, 1, D, rd, d_freqs, base_pos, ratio, false, 1, st, d_pos, ratio);
        tqllm_cuda::ds41_ckv_write_fp4(d_lat1, d_ik1, d_c1, d_k1, D, idx_d, 0, 1, st, d_pos, ratio);
        tqllm_cuda::ds41_rope_tail(d_iq1, idx_h, idx_d, rd, d_freqs, base_pos, 1, false, 1, st, d_pos, 0);
        tqllm_cuda::ds41_fp4_round(d_iq1, idx_h, idx_d, 32, false, st);
        tqllm_cuda::ds41_indexer_select(d_iq1, d_iw, d_k1, d_m1, d_m1, d_id1, d_cnt1, d_sc1, d_bm1,
                                        idx_h, idx_d, top_k, cand_blk, cand_top_k, true, false, ratio, base_pos,
                                        max_valid, stride_blk, 1, st, stride_blk, true, true, d_pos, max_valid);
        tqllm_cuda::ds41_sparse_attn(d_q1, d_sinks, d_r1, d_c1, d_id1, d_cnt1, d_o1,
                                     nh, D, win, ring_cap, base_pos, top_k, scale, true, 1, st,
                                     d_sp1, split_k, true, true, d_pos);
        tqllm_cuda::ds41_rope_tail(d_o1, nh, D, rd, d_freqs, base_pos, 1, true, 1, st, d_pos, 0);
    });
    cudaGraphExec_t exec = tqllm::instantiate_graph(raw);

    std::vector<uint32_t> o0(h_q.size()), o1(h_q.size());
    for (int step = 0; step < steps; ++step) {
        const int pos = base_pos + step;
        const int row = pos / ratio;
        check(cudaMemcpyAsync(d_q0, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice, st));
        check(cudaMemcpyAsync(d_q1, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice, st));
        check(cudaMemcpyAsync(d_kv0, h_kv.data(), h_kv.size() * sizeof(float), cudaMemcpyHostToDevice, st));
        check(cudaMemcpyAsync(d_kv1, h_kv.data(), h_kv.size() * sizeof(float), cudaMemcpyHostToDevice, st));
        check(cudaMemcpyAsync(d_lat0, h_lat.data(), h_lat.size() * sizeof(float), cudaMemcpyHostToDevice, st));
        check(cudaMemcpyAsync(d_lat1, h_lat.data(), h_lat.size() * sizeof(float), cudaMemcpyHostToDevice, st));
        check(cudaMemcpyAsync(d_ik0, h_ik.data(), h_ik.size() * sizeof(float), cudaMemcpyHostToDevice, st));
        check(cudaMemcpyAsync(d_ik1, h_ik.data(), h_ik.size() * sizeof(float), cudaMemcpyHostToDevice, st));
        check(cudaMemcpyAsync(d_iq0, h_iq.data(), h_iq.size() * sizeof(float), cudaMemcpyHostToDevice, st));
        check(cudaMemcpyAsync(d_iq1, h_iq.data(), h_iq.size() * sizeof(float), cudaMemcpyHostToDevice, st));

        // Eager reference at `pos`
        tqllm_cuda::ds41_rope_tail(d_q0, nh, D, rd, d_freqs, pos, 1, false, 1, st);
        tqllm_cuda::ds41_rope_tail(d_kv0, 1, D, rd, d_freqs, pos, 1, false, 1, st);
        tqllm_cuda::ds41_fp8_round(d_kv0, 1, D, st);
        tqllm_cuda::ds41_swa_write_ring(d_kv0, d_r0, D, ring_cap, pos, 1, st, true);
        tqllm_cuda::ds41_rope_tail(d_ik0, 1, idx_d, rd, d_freqs, row * ratio, ratio, false, 1, st);
        tqllm_cuda::ds41_rope_tail(d_lat0, 1, D, rd, d_freqs, row * ratio, ratio, false, 1, st);
        tqllm_cuda::ds41_ckv_write_fp4(d_lat0, d_ik0, d_c0, d_k0, D, idx_d, row, 1, st);
        tqllm_cuda::ds41_rope_tail(d_iq0, idx_h, idx_d, rd, d_freqs, pos, 1, false, 1, st);
        tqllm_cuda::ds41_fp4_round(d_iq0, idx_h, idx_d, 32, false, st);
        tqllm_cuda::ds41_indexer_select(d_iq0, d_iw, d_k0, d_m0, d_m0, d_id0, d_cnt0, d_sc0, d_bm0,
                                        idx_h, idx_d, top_k, cand_blk, cand_top_k, true, false, ratio, pos,
                                        max_valid, stride_blk, 1, st, stride_blk, true, true);
        tqllm_cuda::ds41_sparse_attn(d_q0, d_sinks, d_r0, d_c0, d_id0, d_cnt0, d_o0,
                                     nh, D, win, ring_cap, pos, top_k, scale, true, 1, st,
                                     d_sp0, split_k, true, true);
        tqllm_cuda::ds41_rope_tail(d_o0, nh, D, rd, d_freqs, pos, 1, true, 1, st);

        // Single captured graph replayed at updated `*d_pos = pos`
        *h_pos = pos;
        check(cudaMemcpyAsync(d_pos, h_pos, sizeof(int), cudaMemcpyHostToDevice, st));
        check(cudaGraphLaunch(exec, st));
        check(cudaStreamSynchronize(st));

        check(cudaMemcpy(o0.data(), d_o0, o0.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        check(cudaMemcpy(o1.data(), d_o1, o1.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        if (o0 != o1)
            throw std::runtime_error("d_pos CUDA graph replay differs from eager at step " + std::to_string(step));
    }

    check(cudaGraphExecDestroy(exec));
    check(cudaStreamDestroy(st));
    check(cudaFree(d_freqs)); check(cudaFree(d_sinks)); check(cudaFree(d_q0)); check(cudaFree(d_q1));
    check(cudaFree(d_kv0)); check(cudaFree(d_kv1)); check(cudaFree(d_lat0)); check(cudaFree(d_lat1));
    check(cudaFree(d_ik0)); check(cudaFree(d_ik1)); check(cudaFree(d_iq0)); check(cudaFree(d_iq1));
    check(cudaFree(d_iw)); check(cudaFree(d_sc0)); check(cudaFree(d_sc1)); check(cudaFree(d_bm0));
    check(cudaFree(d_bm1)); check(cudaFree(d_sp0)); check(cudaFree(d_sp1)); check(cudaFree(d_o0));
    check(cudaFree(d_o1)); check(cudaFree(d_ring_tmp)); check(cudaFree(d_ckv_tmp)); check(cudaFree(d_ik_tmp));
    check(cudaFree(d_r0)); check(cudaFree(d_r1)); check(cudaFree(d_c0)); check(cudaFree(d_c1));
    check(cudaFree(d_k0)); check(cudaFree(d_k1)); check(cudaFree(d_m0)); check(cudaFree(d_m1));
    check(cudaFree(d_id0)); check(cudaFree(d_id1)); check(cudaFree(d_cnt0)); check(cudaFree(d_cnt1));
    check(cudaFree(d_pos)); check(cudaFreeHost(h_pos));
}

void test_iq_vec_matvec() {
    if (!tqllm::has_mma_m16n8()) return;
    struct TiledGuard {
        bool prev;
        explicit TiledGuard(bool on) : prev(tqllm_cuda::is_tiled_experts()) { tqllm_cuda::set_tiled_experts(on); }
        ~TiledGuard() { tqllm_cuda::set_tiled_experts(prev); }
    };
    struct ExpertMtGuard {
        int fmt, prev;
        ExpertMtGuard(int f, int mt) : fmt(f), prev(tqllm_cuda::get_expert_mt(f)) { tqllm_cuda::set_expert_mt(f, mt); }
        ~ExpertMtGuard() { tqllm_cuda::set_expert_mt(fmt, prev); }
    };

    auto run_fmt = [](uint32_t ggml_type, int u4h_fmt, int bpb, int rows, int cols, int topk, bool test_tiled) {
        const auto *wf = tqllm::expert_weight_format(ggml_type);
        if (!wf) throw std::runtime_error("test_iq_vec_matvec: missing weight format");
        const int n_exp = 3;
        const size_t blk_bytes = (ggml_type == tqllm::GGML_IQ1_S) ? 50u : 66u;
        const size_t raw_bytes = size_t(rows) * size_t(cols / 256) * blk_bytes;
        const size_t w_stride = wf->row_bytes(cols) * size_t(rows);
        const size_t aux_stride = wf->aux_row_bytes(cols) * size_t(rows);
        std::mt19937 rng(uint32_t(12345 + ggml_type * 97 + rows * 7 + cols));

        std::vector<char> ha_w(size_t(n_exp) * w_stride), ha_aux(size_t(n_exp) * aux_stride);
        std::vector<char> hb_w(size_t(n_exp) * w_stride), hb_aux(size_t(n_exp) * aux_stride);
        std::vector<char> raw(raw_bytes);
        const tqllm::WeightFormat *rt_fmt = nullptr;
        uint32_t rt_type = ggml_type;
        auto fill_bank = [&](std::vector<char> &bw, std::vector<char> &ba) {
            for (int e = 0; e < n_exp; ++e) {
                for (size_t i = 0; i < raw_bytes; ++i) raw[i] = char(rng() & 0xFFu);
                // Keep fp16 superblock scale d moderate (exponent 10..15 -> 2^-5..1) to avoid overflow in random bytes.
                for (size_t b = 0; b < raw_bytes; b += blk_bytes) {
                    const uint16_t d = uint16_t(((10u + (rng() % 5u)) << 10) | (rng() & 0x3FFu));
                    std::memcpy(raw.data() + b, &d, 2);
                }
                tqllm::Mat m{};
                if (!wf->load_into(raw.data(), raw.size(), rows, cols,
                                   bw.data() + size_t(e) * w_stride, w_stride,
                                   ba.data() + size_t(e) * aux_stride, aux_stride, m))
                    throw std::runtime_error("test_iq_vec_matvec: load_into failed");
                rt_fmt = m.fmt;
                rt_type = m.type;
            }
        };
        fill_bank(ha_w, ha_aux);
        fill_bank(hb_w, hb_aux);

        uint8_t *d_wa = nullptr, *d_wb = nullptr, *d_auxa = nullptr, *d_auxb = nullptr;
        __half *d_x = nullptr, *d_xbig = nullptr;
        __nv_bfloat16 *d_ya1 = nullptr, *d_yb1 = nullptr, *d_ya2 = nullptr, *d_yb2 = nullptr, *d_ref = nullptr;
        int *d_ids = nullptr;
        check(cudaMalloc(&d_wa, ha_w.size())); check(cudaMalloc(&d_wb, hb_w.size()));
        check(cudaMalloc(&d_auxa, ha_aux.size())); check(cudaMalloc(&d_auxb, hb_aux.size()));
        check(cudaMalloc(&d_x, size_t(topk) * cols * sizeof(__half)));
        check(cudaMalloc(&d_xbig, size_t(cols) * sizeof(__half)));
        check(cudaMalloc(&d_ya1, size_t(topk) * rows * sizeof(__nv_bfloat16)));
        check(cudaMalloc(&d_yb1, size_t(topk) * rows * sizeof(__nv_bfloat16)));
        check(cudaMalloc(&d_ya2, size_t(topk) * rows * sizeof(__nv_bfloat16)));
        check(cudaMalloc(&d_yb2, size_t(topk) * rows * sizeof(__nv_bfloat16)));
        check(cudaMalloc(&d_ref, size_t(rows) * sizeof(__nv_bfloat16)));
        check(cudaMalloc(&d_ids, size_t(topk) * sizeof(int)));
        check(cudaMemcpy(d_wa, ha_w.data(), ha_w.size(), cudaMemcpyHostToDevice));
        check(cudaMemcpy(d_wb, hb_w.data(), hb_w.size(), cudaMemcpyHostToDevice));
        check(cudaMemcpy(d_auxa, ha_aux.data(), ha_aux.size(), cudaMemcpyHostToDevice));
        check(cudaMemcpy(d_auxb, hb_aux.data(), hb_aux.size(), cudaMemcpyHostToDevice));

        std::uniform_real_distribution<float> dist(-1.5f, 1.5f);
        std::vector<__half> hx(size_t(topk) * cols);
        std::vector<__half> hxbig(static_cast<size_t>(cols));
        for (__half &v : hx) v = __float2half_rn(dist(rng));
        for (__half &v : hxbig) v = __float2half_rn(dist(rng) * 8000.0f);
        check(cudaMemcpy(d_x, hx.data(), hx.size() * sizeof(__half), cudaMemcpyHostToDevice));
        check(cudaMemcpy(d_xbig, hxbig.data(), hxbig.size() * sizeof(__half), cudaMemcpyHostToDevice));

        std::vector<int> h_ids(static_cast<size_t>(topk));
        for (int g = 0; g < topk; ++g) h_ids[size_t(g)] = (g == 1 && topk > 2) ? -1 : (g % n_exp);
        check(cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * sizeof(int), cudaMemcpyHostToDevice));

        // Pre-fill sentinel to verify ids[g] == -1 leaves output untouched.
        std::vector<uint16_t> sentinel(size_t(topk) * rows, 0x1234u);
        check(cudaMemcpy(d_ya1, sentinel.data(), sentinel.size() * 2, cudaMemcpyHostToDevice));
        check(cudaMemcpy(d_yb1, sentinel.data(), sentinel.size() * 2, cudaMemcpyHostToDevice));
        check(cudaMemcpy(d_ya2, sentinel.data(), sentinel.size() * 2, cudaMemcpyHostToDevice));
        check(cudaMemcpy(d_yb2, sentinel.data(), sentinel.size() * 2, cudaMemcpyHostToDevice));

        // First verify default non-DS41 path (expert_mt == 1) stays 100% bitwise identical to dense rt_fmt->matvec.
        {
            TiledGuard untiled(false);
            ExpertMtGuard default_mt(u4h_fmt, 1);
            tqllm_cuda::k_expert_matvec(u4h_fmt, d_wa, d_auxa, d_x, d_ya1, rows, cols, d_ids, 1, 1, true, nullptr);
            tqllm::Mat dense_a{d_wa + size_t(h_ids[0]) * w_stride, rt_type, rows, cols,
                               d_auxa + size_t(h_ids[0]) * aux_stride, rt_fmt};
            rt_fmt->matvec(dense_a, d_x, d_ref, 1, nullptr);
            check(cudaDeviceSynchronize());
            std::vector<uint16_t> def_got(static_cast<size_t>(rows)), def_ref(static_cast<size_t>(rows));
            check(cudaMemcpy(def_got.data(), d_ya1, def_got.size() * 2, cudaMemcpyDeviceToHost));
            check(cudaMemcpy(def_ref.data(), d_ref, def_ref.size() * 2, cudaMemcpyDeviceToHost));
            if (def_got != def_ref)
                throw std::runtime_error("test_iq_vec_matvec: default expert_mt==1 broke bitwise dense parity");
        }

        // Now opt into DS41 T=1 vector-dot path (expert_mt == 2) and test all invariants.
        ExpertMtGuard ds41_mt(u4h_fmt, 2);
        check(cudaMemcpy(d_ya1, sentinel.data(), sentinel.size() * 2, cudaMemcpyHostToDevice));
        {
            TiledGuard untiled(false);
            tqllm_cuda::k_expert_matvec(u4h_fmt, d_wa, d_auxa, d_x, d_ya1, rows, cols, d_ids, 1, topk, false, nullptr);
            tqllm_cuda::k_expert_matvec(u4h_fmt, d_wb, d_auxb, d_x, d_yb1, rows, cols, d_ids, 1, topk, false, nullptr);
            tqllm_cuda::k_expert_matvec2(u4h_fmt, d_wa, d_auxa, d_wb, d_auxb, d_x, d_ya2, d_yb2, rows, cols, d_ids, 1, topk, nullptr);
            check(cudaDeviceSynchronize());
        }
        std::vector<uint16_t> ya1(sentinel.size()), yb1(sentinel.size()), ya2(sentinel.size()), yb2(sentinel.size());
        check(cudaMemcpy(ya1.data(), d_ya1, ya1.size() * 2, cudaMemcpyDeviceToHost));
        check(cudaMemcpy(yb1.data(), d_yb1, yb1.size() * 2, cudaMemcpyDeviceToHost));
        check(cudaMemcpy(ya2.data(), d_ya2, ya2.size() * 2, cudaMemcpyDeviceToHost));
        check(cudaMemcpy(yb2.data(), d_yb2, yb2.size() * 2, cudaMemcpyDeviceToHost));
        if (ya1 != ya2 || yb1 != yb2)
            throw std::runtime_error("test_iq_vec_matvec: k_expert_matvec2 != 2x k_expert_matvec bitwise");
        if (topk > 2) {
            for (int r = 0; r < rows; ++r)
                if (ya1[size_t(rows) + r] != 0x1234u || yb2[size_t(rows) + r] != 0x1234u)
                    throw std::runtime_error("test_iq_vec_matvec: ids[g]==-1 overwrote sentinel");
        }

        // Check per_expert_input=true accuracy vs dense wf->matvec on expert h_ids[0].
        {
            TiledGuard untiled(false);
            tqllm_cuda::k_expert_matvec(u4h_fmt, d_wa, d_auxa, d_x, d_ya1, rows, cols, d_ids, 1, topk, true, nullptr);
            tqllm::Mat dense_a{d_wa + size_t(h_ids[0]) * w_stride, rt_type, rows, cols,
                               d_auxa + size_t(h_ids[0]) * aux_stride, rt_fmt};
            rt_fmt->matvec(dense_a, d_x, d_ref, 1, nullptr);
            check(cudaDeviceSynchronize());
        }
        std::vector<__nv_bfloat16> h_got(static_cast<size_t>(rows));
        std::vector<__nv_bfloat16> h_ref(static_cast<size_t>(rows));
        check(cudaMemcpy(h_got.data(), d_ya1, size_t(rows) * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        check(cudaMemcpy(h_ref.data(), d_ref, size_t(rows) * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        double sq_err = 0.0, sq_ref = 0.0;
        for (int r = 0; r < rows; ++r) {
            const float g = __bfloat162float(h_got[size_t(r)]);
            const float rf = __bfloat162float(h_ref[size_t(r)]);
            if (!std::isfinite(g)) throw std::runtime_error("test_iq_vec_matvec: non-finite output");
            const double d = double(g) - double(rf);
            sq_err += d * d;
            sq_ref += double(rf) * double(rf);
        }
        const double rrmse = std::sqrt(sq_err / std::max(1e-20, sq_ref));
        if (!(rrmse < 3.5e-3))
            throw std::runtime_error("test_iq_vec_matvec: rel_rmse=" + std::to_string(rrmse) + " exceeded 3.5e-3");

        // Extreme magnitude FP32 overflow fallback check: |x| ~ 8000 must remain finite and accurate.
        {
            TiledGuard untiled(false);
            tqllm_cuda::k_expert_matvec(u4h_fmt, d_wa, d_auxa, d_xbig, d_ya1, rows, cols, d_ids, 1, 1, true, nullptr);
            tqllm::Mat dense_a{d_wa + size_t(h_ids[0]) * w_stride, rt_type, rows, cols,
                               d_auxa + size_t(h_ids[0]) * aux_stride, rt_fmt};
            rt_fmt->matvec(dense_a, d_xbig, d_ref, 1, nullptr);
            check(cudaDeviceSynchronize());
        }
        check(cudaMemcpy(h_got.data(), d_ya1, size_t(rows) * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        check(cudaMemcpy(h_ref.data(), d_ref, size_t(rows) * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        double big_err = 0.0, big_ref = 0.0;
        for (int r = 0; r < rows; ++r) {
            const float g = __bfloat162float(h_got[size_t(r)]);
            const float rf = __bfloat162float(h_ref[size_t(r)]);
            if (!std::isfinite(g)) throw std::runtime_error("test_iq_vec_matvec: FP32 overflow fallback produced NaN/Inf");
            const double d = double(g) - double(rf);
            big_err += d * d;
            big_ref += double(rf) * double(rf);
        }
        if (!(std::sqrt(big_err / std::max(1e-20, big_ref)) < 5e-3))
            throw std::runtime_error("test_iq_vec_matvec: extreme magnitude fallback accuracy mismatch");

        // Tiny activation check (2^-20): range-aware IQ2 prescale must not underflow small finite inputs to 0.
        if (ggml_type == tqllm::GGML_IQ2_XXS) {
            std::vector<__half> h_tiny(size_t(cols), __float2half_rn(9.53674316e-7f));  // 2^-20
            check(cudaMemcpy(d_xbig, h_tiny.data(), size_t(cols) * sizeof(__half), cudaMemcpyHostToDevice));
            {
                TiledGuard untiled(false);
                tqllm_cuda::k_expert_matvec(u4h_fmt, d_wa, d_auxa, d_xbig, d_ya1, rows, cols, d_ids, 1, 1, true, nullptr);
                tqllm::Mat dense_a{d_wa + size_t(h_ids[0]) * w_stride, rt_type, rows, cols,
                                   d_auxa + size_t(h_ids[0]) * aux_stride, rt_fmt};
                rt_fmt->matvec(dense_a, d_xbig, d_ref, 1, nullptr);
                check(cudaDeviceSynchronize());
            }
            check(cudaMemcpy(h_got.data(), d_ya1, size_t(rows) * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
            check(cudaMemcpy(h_ref.data(), d_ref, size_t(rows) * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
            double t_err = 0.0, t_ref = 0.0;
            for (int r = 0; r < rows; ++r) {
                const float g = __bfloat162float(h_got[size_t(r)]), rf = __bfloat162float(h_ref[size_t(r)]);
                t_err += double(g - rf) * double(g - rf);
                t_ref += double(rf) * double(rf);
            }
            if (!(t_ref > 0.0 && std::sqrt(t_err / t_ref) < 5e-3))
                throw std::runtime_error("test_iq_vec_matvec: tiny activation underflow regression");
        }

        // Tiled vs untiled bitwise parity (16x4 tiled bank layout).
        if (test_tiled) {
            tqllm_cuda::tile_expert_rows_device(reinterpret_cast<char *>(d_wa), n_exp, rows, cols, bpb, nullptr);
            tqllm_cuda::tile_expert_rows_device(reinterpret_cast<char *>(d_wb), n_exp, rows, cols, bpb, nullptr);
            std::vector<uint16_t> ta2(sentinel.size()), tb2(sentinel.size());
            check(cudaMemcpy(d_ya2, sentinel.data(), sentinel.size() * 2, cudaMemcpyHostToDevice));
            check(cudaMemcpy(d_yb2, sentinel.data(), sentinel.size() * 2, cudaMemcpyHostToDevice));
            {
                TiledGuard tiled_on(true);
                tqllm_cuda::k_expert_matvec2(u4h_fmt, d_wa, d_auxa, d_wb, d_auxb, d_x, d_ya2, d_yb2, rows, cols, d_ids, 1, topk, nullptr);
                check(cudaDeviceSynchronize());
            }
            check(cudaMemcpy(ta2.data(), d_ya2, ta2.size() * 2, cudaMemcpyDeviceToHost));
            check(cudaMemcpy(tb2.data(), d_yb2, tb2.size() * 2, cudaMemcpyDeviceToHost));
            if (ta2 != ya2 || tb2 != yb2)
                throw std::runtime_error("test_iq_vec_matvec: tiled != untiled bitwise");
        }

        check(cudaFree(d_wa)); check(cudaFree(d_wb)); check(cudaFree(d_auxa)); check(cudaFree(d_auxb));
        check(cudaFree(d_x)); check(cudaFree(d_xbig)); check(cudaFree(d_ya1)); check(cudaFree(d_yb1));
        check(cudaFree(d_ya2)); check(cudaFree(d_yb2)); check(cudaFree(d_ref)); check(cudaFree(d_ids));
    };

    run_fmt(tqllm::GGML_IQ1_S, 11, 4, 256, 1024, 4, true);
    run_fmt(tqllm::GGML_IQ1_S, 11, 4, 77, 1024, 2, false);
    run_fmt(tqllm::GGML_IQ2_XXS, 8, 8, 256, 1024, 4, true);
    run_fmt(tqllm::GGML_IQ2_XXS, 8, 8, 77, 1024, 2, false);
}

void test_phase_d2_bit_exact() {
    // 1) ds41_hc_pre & ds41_hc_post float4 vs scalar (+1 unaligned offset forces scalar fallback): bitwise exact.
    auto check_hc_f4 = [](int hc, int H, int T) {
        std::mt19937 rng(uint32_t(777 + hc * 31 + H + T * 13));
        std::uniform_real_distribution<float> dist(-2.5f, 2.5f);
        std::vector<float> hh(size_t(T) * hc * H), hy(size_t(T) * H);
        std::vector<float> hpre(size_t(T) * hc), hpost(size_t(T) * hc), hcomb(size_t(T) * hc * hc);
        for (float &v : hh) v = dist(rng);
        for (float &v : hy) v = dist(rng);
        for (float &v : hpre) v = dist(rng);
        for (float &v : hpost) v = dist(rng);
        for (float &v : hcomb) v = dist(rng);

        float *dh = nullptr, *dh_u = nullptr, *dy = nullptr, *dy_u = nullptr;
        float *dpre = nullptr, *dpost = nullptr, *dcomb = nullptr;
        float *do_pre0 = nullptr, *do_pre1 = nullptr, *do_post0 = nullptr, *do_post1 = nullptr;
        check(cudaMalloc(&dh, hh.size() * sizeof(float)));
        check(cudaMalloc(&dh_u, (hh.size() + 1) * sizeof(float)));
        check(cudaMalloc(&dy, hy.size() * sizeof(float)));
        check(cudaMalloc(&dy_u, (hy.size() + 1) * sizeof(float)));
        check(cudaMalloc(&dpre, hpre.size() * sizeof(float)));
        check(cudaMalloc(&dpost, hpost.size() * sizeof(float)));
        check(cudaMalloc(&dcomb, hcomb.size() * sizeof(float)));
        check(cudaMalloc(&do_pre0, hy.size() * sizeof(float)));
        check(cudaMalloc(&do_pre1, (hy.size() + 1) * sizeof(float)));
        check(cudaMalloc(&do_post0, hh.size() * sizeof(float)));
        check(cudaMalloc(&do_post1, (hh.size() + 1) * sizeof(float)));
        check(cudaMemcpy(dh, hh.data(), hh.size() * sizeof(float), cudaMemcpyHostToDevice));
        check(cudaMemcpy(dh_u + 1, hh.data(), hh.size() * sizeof(float), cudaMemcpyHostToDevice));
        check(cudaMemcpy(dy, hy.data(), hy.size() * sizeof(float), cudaMemcpyHostToDevice));
        check(cudaMemcpy(dy_u + 1, hy.data(), hy.size() * sizeof(float), cudaMemcpyHostToDevice));
        check(cudaMemcpy(dpre, hpre.data(), hpre.size() * sizeof(float), cudaMemcpyHostToDevice));
        check(cudaMemcpy(dpost, hpost.data(), hpost.size() * sizeof(float), cudaMemcpyHostToDevice));
        check(cudaMemcpy(dcomb, hcomb.data(), hcomb.size() * sizeof(float), cudaMemcpyHostToDevice));

        tqllm_cuda::ds41_hc_pre(dh, dpre, do_pre0, hc, H, T, nullptr);
        tqllm_cuda::ds41_hc_pre(dh_u + 1, dpre, do_pre1 + 1, hc, H, T, nullptr);
        tqllm_cuda::ds41_hc_post(dy, dh, dpost, dcomb, do_post0, hc, H, T, nullptr);
        tqllm_cuda::ds41_hc_post(dy_u + 1, dh_u + 1, dpost, dcomb, do_post1 + 1, hc, H, T, nullptr);
        check(cudaDeviceSynchronize());

        std::vector<uint32_t> p0(hy.size()), p1(hy.size()), q0(hh.size()), q1(hh.size());
        check(cudaMemcpy(p0.data(), do_pre0, p0.size() * 4, cudaMemcpyDeviceToHost));
        check(cudaMemcpy(p1.data(), do_pre1 + 1, p1.size() * 4, cudaMemcpyDeviceToHost));
        check(cudaMemcpy(q0.data(), do_post0, q0.size() * 4, cudaMemcpyDeviceToHost));
        check(cudaMemcpy(q1.data(), do_post1 + 1, q1.size() * 4, cudaMemcpyDeviceToHost));
        check(cudaFree(dh)); check(cudaFree(dh_u)); check(cudaFree(dy)); check(cudaFree(dy_u));
        check(cudaFree(dpre)); check(cudaFree(dpost)); check(cudaFree(dcomb));
        check(cudaFree(do_pre0)); check(cudaFree(do_pre1)); check(cudaFree(do_post0)); check(cudaFree(do_post1));
        if (p0 != p1) throw std::runtime_error("ds41_hc_pre float4 != scalar bitwise");
        if (q0 != q1) throw std::runtime_error("ds41_hc_post float4 != scalar bitwise");
    };
    check_hc_f4(4, 5120, 1);
    check_hc_f4(4, 5120, 19);
    check_hc_f4(3, 512, 7);

    // 2) ds41_fp8_round bit-exactness vs CPU scalar reference across normal, subnormal, boundary, tie & huge values.
    {
        auto cpu_round_e4m3fn = [](float x) -> float {
            if (!std::isfinite(x)) return x;
            const float ax = std::min(std::fabs(x), 448.0f);
            float best = 0.0f;
            if (ax >= std::ldexp(1.0f, -6)) {
                int exp = 0;
                (void)std::frexp(ax, &exp);
                const int e = exp - 1;
                const float q = std::rint(std::ldexp(ax, 3 - e));
                best = std::min(std::ldexp(q, e - 3), 448.0f);
            } else {
                const float q = std::rint(std::ldexp(ax, 9));
                best = std::ldexp(q, -9);
            }
            return std::copysign(best, x);
        };
        constexpr int rows = 8, cols = 64, N = rows * cols;
        std::mt19937 rng(8888);
        std::uniform_real_distribution<float> dist(-30.0f, 30.0f);
        std::vector<float> hx(N);
        for (int i = 0; i < N; ++i) hx[i] = dist(rng);
        // Special block 0: subnormals, +-0, exact E4M3 half-way ties, exact powers of 2.
        const float specials[16] = {
            0.0f, -0.0f, 1e-6f, -1e-6f, 0.0009765625f, 0.001953125f, 0.015625f, -0.015625f,
            0.0166015625f, 0.017578125f, 1.0625f, 1.1875f, 447.9f, -448.0f, 448.0f, -0.5f,
        };
        for (int i = 0; i < 16; ++i) hx[i] = specials[i];
        // Special block 1: all tiny (< 1e-4 floor).
        for (int i = 32; i < 64; ++i) hx[i] = float(i - 48) * 1e-7f;
        // Special block 2: huge values (near 1e20).
        for (int i = 64; i < 96; ++i) hx[i] = dist(rng) * 1e18f;

        std::vector<float> ref = hx;
        for (int b = 0; b < N / 32; ++b) {
            float *p = ref.data() + b * 32;
            float amax = 1e-4f;
            for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(p[i]));
            const float q = amax / 448.0f;
            uint32_t qu = 0;
            std::memcpy(&qu, &q, 4);
            const uint32_t su = (qu + 0x007FFFFFu) & 0x7F800000u;
            float s = 0.0f;
            std::memcpy(&s, &su, 4);
            for (int i = 0; i < 32; ++i)
                p[i] = cpu_round_e4m3fn(std::clamp(p[i] / s, -448.0f, 448.0f)) * s;
        }
        float *dx = nullptr;
        check(cudaMalloc(&dx, N * sizeof(float)));
        check(cudaMemcpy(dx, hx.data(), N * sizeof(float), cudaMemcpyHostToDevice));
        tqllm_cuda::ds41_fp8_round(dx, rows, cols, nullptr);
        check(cudaDeviceSynchronize());
        std::vector<uint32_t> got_b(N), ref_b(N);
        check(cudaMemcpy(got_b.data(), dx, N * 4, cudaMemcpyDeviceToHost));
        std::memcpy(ref_b.data(), ref.data(), N * 4);
        check(cudaFree(dx));
        if (got_b != ref_b) throw std::runtime_error("ds41_fp8_round IEEE-754 bit math mismatch vs CPU reference");
    }

    // 3) ds41_indexer_select (radix_topk_threshold early-exit + warp-aggregated hist + tie-breaking) vs CPU sort.
    {
        constexpr int idx_h = 32, idx_d = 128, top_k = 32, cand_blk = 8, ratio = 1, T = 5, pos0 = 1020;
        const int max_valid = (pos0 + T) / ratio;
        const int stride_blk = (max_valid + cand_blk - 1) / cand_blk;
        std::mt19937 rng(54321);
        std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
        std::vector<float> h_iq(size_t(T) * idx_h * idx_d), h_iw(size_t(T) * idx_h), h_ik(size_t(max_valid) * idx_d);
        for (float &v : h_iq) v = dist(rng);
        for (float &v : h_iw) v = std::fabs(dist(rng)) + 0.1f;
        for (float &v : h_ik) v = dist(rng);
        // Make several key blocks identical to stress ties & masked -INFINITY heavy contention.
        for (int k = 100; k < 260; ++k)
            std::copy_n(h_ik.data() + 100 * idx_d, idx_d, h_ik.data() + size_t(k) * idx_d);
        std::vector<uint8_t> h_mask(size_t(T) * stride_blk, 0);
        for (int t = 0; t < T; ++t)
            for (int b = 0; b < stride_blk; ++b)
                h_mask[size_t(t) * stride_blk + b] = uint8_t((b % 4) == 0);  // 75% -INFINITY

        float *d_iq = nullptr, *d_iw = nullptr, *d_ik = nullptr, *d_sc = nullptr, *d_bm = nullptr;
        uint8_t *d_m = nullptr;
        int *d_ids = nullptr, *d_cnt = nullptr;
        check(cudaMalloc(&d_iq, h_iq.size() * sizeof(float)));
        check(cudaMalloc(&d_iw, h_iw.size() * sizeof(float)));
        check(cudaMalloc(&d_ik, h_ik.size() * sizeof(float)));
        check(cudaMalloc(&d_sc, size_t(T) * max_valid * sizeof(float)));
        check(cudaMalloc(&d_bm, size_t(T) * stride_blk * sizeof(float)));
        check(cudaMalloc(&d_m, h_mask.size()));
        check(cudaMalloc(&d_ids, size_t(T) * top_k * sizeof(int)));
        check(cudaMalloc(&d_cnt, size_t(T) * sizeof(int)));
        check(cudaMemcpy(d_iq, h_iq.data(), h_iq.size() * sizeof(float), cudaMemcpyHostToDevice));
        check(cudaMemcpy(d_iw, h_iw.data(), h_iw.size() * sizeof(float), cudaMemcpyHostToDevice));
        check(cudaMemcpy(d_ik, h_ik.data(), h_ik.size() * sizeof(float), cudaMemcpyHostToDevice));
        check(cudaMemcpy(d_m, h_mask.data(), h_mask.size(), cudaMemcpyHostToDevice));

        tqllm_cuda::ds41_indexer_select(d_iq, d_iw, d_ik, d_m, d_m, d_ids, d_cnt, d_sc, d_bm,
                                        idx_h, idx_d, top_k, cand_blk, 16, false, true, ratio, pos0,
                                        max_valid, stride_blk, T, nullptr, stride_blk, false, false);
        check(cudaDeviceSynchronize());
        std::vector<float> sc(size_t(T) * max_valid);
        std::vector<int> got_ids(size_t(T) * top_k), got_cnt(T);
        check(cudaMemcpy(sc.data(), d_sc, sc.size() * sizeof(float), cudaMemcpyDeviceToHost));
        check(cudaMemcpy(got_ids.data(), d_ids, got_ids.size() * sizeof(int), cudaMemcpyDeviceToHost));
        check(cudaMemcpy(got_cnt.data(), d_cnt, got_cnt.size() * sizeof(int), cudaMemcpyDeviceToHost));
        check(cudaFree(d_iq)); check(cudaFree(d_iw)); check(cudaFree(d_ik)); check(cudaFree(d_sc));
        check(cudaFree(d_bm)); check(cudaFree(d_m)); check(cudaFree(d_ids)); check(cudaFree(d_cnt));

        for (int t = 0; t < T; ++t) {
            const int vlen = (pos0 + t + 1) / ratio;
            if (got_cnt[t] != top_k) throw std::runtime_error("radix_topk_threshold count mismatch");
            std::vector<int> idx(static_cast<size_t>(vlen));
            std::iota(idx.begin(), idx.end(), 0);
            const float *row = sc.data() + size_t(t) * max_valid;
            std::stable_sort(idx.begin(), idx.end(), [&](int a, int b) { return row[a] > row[b]; });
            idx.resize(size_t(top_k));
            std::sort(idx.begin(), idx.end());
            for (int i = 0; i < top_k; ++i)
                if (got_ids[size_t(t) * top_k + i] != idx[size_t(i)])
                    throw std::runtime_error("radix_topk_threshold selected IDs differ from CPU sort");
        }
    }
}

}  // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices) return 77;
    try {
        test_hc_mixes<4, 1>(20);
        test_hc_mixes<4, 5>(1);
        test_hc_mixes<4, 5>(3);
        test_hc_mixes<3, 2>(5);
        test_hc_mixes<16, 2>(2);
        test_attention_across_ring_wrap();
        test_indexer<16, 7885, 1, 409600, 51200>(IndexCase::All);
        test_indexer<16, 7902, 1, 409600, 990>(IndexCase::Source);
        test_indexer<16, 7902, 1, 409600, 990>(IndexCase::Sparse);
        test_indexer<1, 7900, 1, 409600, 51200>(IndexCase::All);
        test_indexer<1, 7900, 2, 3950, 494>(IndexCase::Plain);
        test_indexer<16, 1529, 3, 519, 64>(IndexCase::Sparse);  // all dropped, short mask, crosses K
        test_indexer<33, 0, 2, 19, 3>(IndexCase::Source);  // empty first row, scores even below K
        test_indexer<1, 518, 1, 519, 65>(IndexCase::Ties);
        test_mqa_sparse_attn_512();
        test_partial_warp_fp4();
        test_sqrt_softplus_epsilon();
        test_oa_grouped_f32();
        test_fp4_compact_kv();
        test_mqa_tc_512();
        test_hc_post_inplace_and_swiglu_half();
        test_fp8_round_to_half();
        test_swa_fp16_parity();
        test_idx_score_tc_fp4();
        test_dpos_graph_replay();
        test_iq_vec_matvec();
        test_phase_d2_bit_exact();
    } catch (const std::exception &e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
