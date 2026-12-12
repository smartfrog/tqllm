#include "common_kernels.cuh"
#include "device_caps.hpp"
#include "ds41_kernels.cuh"
#include "gguf.hpp"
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
        if (!tqllm::u4h_grouped_matvec_f32_supported(mat, groups, rank, xh, got_mid, ids))
            throw std::runtime_error("u4h_grouped_matvec_f32_supported unexpectedly rejected valid Q5_K/Q6_K OA");
        if (!tqllm::u4h_grouped_matvec_f32(mat, xh, got_mid, groups, rank, ids, nullptr))
            throw std::runtime_error("u4h_grouped_matvec_f32 unexpectedly failed on valid Q5_K/Q6_K OA");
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
            if (tqllm::u4h_grouped_matvec_f32(m, xp, yp, g, r, ip, nullptr))
                throw std::runtime_error(std::string("u4h_grouped_matvec_f32 should reject: ") + why);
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
    } catch (const std::exception &e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
