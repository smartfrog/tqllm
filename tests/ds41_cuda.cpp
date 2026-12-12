#include "ds41_kernels.cuh"
#include "moe_common.cuh"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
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
        test_mqa_sparse_attn_512();
        test_partial_warp_fp4();
        test_sqrt_softplus_epsilon();
    } catch (const std::exception &e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
