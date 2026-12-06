#include "ds41_cuda_impl.hpp"

#include "common_kernels.cuh"
#include "ds41_kernels.cuh"
#include "moe_common.cuh"
#include "quant_kernels.cuh"
#include "stacked_experts.hpp"
#include "tp_comm.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>

namespace tqllm {
using namespace tqllm_cuda;

void Ds41Cuda::project_with_dequant(const Mat &w, const float *input, float *output, int n, bool already_dequantized) {
    if (n <= 0) return;
    const float one = 1.f, zero = 0.f;
    cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
    if (!w.fmt) {
        const auto *weights = static_cast<const float *>(w.p);
        if (n <= 8) {
            common::mv_f32(weights, input, output, w.rows, w.cols, n, s());
            return;
        }
        status = cublasSgemm(blas.get(), CUBLAS_OP_T, CUBLAS_OP_N, w.rows, n, w.cols,
                             &one, weights, w.cols, input, w.cols, &zero, output, w.rows);
    } else {
        if (!already_dequantized && n <= w.fmt->max_matvec_cols()) {
            common::f32_to_half(input, input_half, n * w.cols, s());
            w.fmt->matvec_f32(w, input_half, output, n, s());
            return;
        }
        if (!already_dequantized) w.fmt->dequant_h(w, dequant_half, s());
        const int step = std::max(1, int(input_half_elems / size_t(w.cols)));
        for (int d = 0; d < n; d += step) {
            const int nd = std::min(step, n - d);
            common::f32_to_half(input + size_t(d) * w.cols, input_half, nd * w.cols, s());
            status = cublasGemmEx(blas.get(), CUBLAS_OP_T, CUBLAS_OP_N, w.rows, nd, w.cols, &one,
                                 dequant_half, CUDA_R_16F, w.cols, input_half, CUDA_R_16F, w.cols,
                                 &zero, output + size_t(d) * w.rows, CUDA_R_32F, w.rows,
                                 CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
            if (status != CUBLAS_STATUS_SUCCESS) break;
        }
    }
    if (status != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error("deepseek41: projection GEMM failed with status " + std::to_string(status));
}

void Ds41Cuda::project(const Mat &w, const float *input, float *output, int n) {
    project_with_dequant(w, input, output, n, false);
}

void Ds41Cuda::prepare_at(const Ds41Mhc &w, const float *h_in, float *pre_io, float *post_out, float *comb_out, int n) {
    ds41_hc_pre(h_in, pre_io, x, cfg.hc_mult, cfg.hidden, n, s());
    common::rmsnorm(x, w.norm, x, nullptr, cfg.hidden, cfg.rms_eps, s(), n);
    project(w.fn.mat, h_in, mix, n);
    ds41_hc_mixes(h_in, mix, w.scale, w.base, pre_io, post_out, comb_out, cfg.hc_mult, cfg.hidden,
                  cfg.hc_sinkhorn_iters, cfg.rms_eps, cfg.hc_eps, n, s());
}

void Ds41Cuda::prepare(const Ds41Mhc &w, int n) {
    prepare_at(w, h, pre, post, comb, n);
}

void Ds41Cuda::compress(const Ds41Layer &w, int layer, const float *freq, int pos, int n) {
    const int ratio = cfg.compress_ratios[layer], D = cfg.head_dim, ik_dim = cfg.indexer_head_dim;
    const int row = pos / ratio, count = (pos + n) / ratio - row;
    if (ratio == 2) {
        project(w.compressor.mat, x, comp_values, n);
        project(w.compressor_gate.mat, x, comp_gates, n);
        ds41_compress_pairs(comp_values, comp_gates, pending_values[layer], pending_gates[layer], pos % 2, latent, D, n, s());
        if ((pos + n) % 2) {
            const size_t last = size_t(n - 1) * D, bytes = size_t(D) * sizeof(float);
            ds41_check(cudaMemcpyAsync(pending_values[layer], comp_values + last, bytes, cudaMemcpyDeviceToDevice, s()),
                       "saving pending compressor values");
            ds41_check(cudaMemcpyAsync(pending_gates[layer], comp_gates + last, bytes, cudaMemcpyDeviceToDevice, s()),
                       "saving pending compressor gates");
        }
    } else {
        project(w.compressor.mat, x, latent, n);
    }
    if (!count) return;
    common::rmsnorm(latent, w.compressor_norm, latent, nullptr, D, cfg.rms_eps, s(), count);
    project(w.ik.mat, latent, ik, count);
    common::rmsnorm(ik, w.ik_norm, ik, nullptr, ik_dim, cfg.rms_eps, s(), count);
    ds41_rope_tail(ik, 1, ik_dim, cfg.rope_dim, freq, row * ratio, ratio, false, count, s());
    ds41_rope_tail(latent, 1, D, cfg.rope_dim, freq, row * ratio, ratio, false, count, s());
    if (reference_quant) {
        ds41_fp4_round(ik, count, ik_dim, 32, false, s());
        ds41_fp4_round(latent, count, D, 16, true, s());
    }
    const auto &cache = compressed[layer];
    ds41_ckv_write(latent, ik, cache.row(0, true, 0), cache.row(0, false, 0), D, ik_dim, row, count, s());
}

void Ds41Cuda::attention_at(const Ds41Layer &w, int layer, int pos, int n,
                            int *tk_ids, int *tk_counts, uint8_t *cand) {
    const int D = cfg.head_dim, heads = cfg.n_heads, rd = cfg.rope_dim;
    const int ratio = cfg.compress_ratios[layer], source = cfg.kv_src_of[layer];
    const float *freq = ratio ? compressed_freq : window_freq;
    project(w.qa.mat, x, qr, n);
    common::rmsnorm(qr, w.qa_norm, qr, nullptr, cfg.q_lora_rank, cfg.rms_eps, s(), n);
    project(w.qb.mat, qr, q, n);
    ds41_rope_tail(q, heads, D, rd, freq, pos, 1, false, n, s());
    project(w.kv.mat, x, kv, n);
    common::rmsnorm(kv, w.kv_norm, kv, nullptr, D, cfg.rms_eps, s(), n);
    ds41_rope_tail(kv, 1, D, rd, freq, pos, 1, false, n, s());
    if (reference_quant) ds41_fp8_round(kv, n, D, s());
    float *ring = swa.row(layer - lo, true, 0);
    ds41_swa_write_ring(kv, ring, D, ring_rows, pos, n, s());

    if (cfg.is_kv_source(layer)) compress(w, layer, freq, pos, n);
    if (cfg.is_topk_source(layer)) {
        const bool candidate_source = layer == cfg.candidate_source_layer;
        const bool masked = cfg.candidate_source_layer >= 0 && layer > cfg.candidate_source_layer;
        const int ih = cfg.indexer_heads, id = cfg.indexer_head_dim;
        const int max_visible = (pos + n) / ratio;
        lap(Ds41Prof::attn);
        if (max_visible && (candidate_source || max_visible > cfg.indexer_top_k)) {
            project(w.iq.mat, qr, iq, n);
            ds41_rope_tail(iq, ih, id, rd, freq, pos, 1, false, n, s());
            if (reference_quant) ds41_fp4_round(iq, n * ih, id, 32, false, s());
            project(w.iw.mat, x, iw, n);
            ds41_scale_f32(iw, 1.f / (std::sqrt(float(id)) * std::sqrt(float(ih))), n * ih, s());
        }
        ds41_check(cudaMemsetAsync(tk_ids, 0, size_t(n) * cfg.indexer_top_k * sizeof(int), s()), "clearing indexer IDs");
        for (int g = 0; g < n; g += index_group) {
            const int ng = std::min(index_group, n - g);
            uint8_t *cand_g = cand ? cand + size_t(g) * block_stride : nullptr;
            ds41_indexer_select(iq + size_t(g) * ih * id, iw + size_t(g) * ih, compressed[source].row(0, false, 0),
                                cand_g, cand_g, tk_ids + size_t(g) * cfg.indexer_top_k, tk_counts + g,
                                index_scores, block_max, ih, id, cfg.indexer_top_k,
                                cfg.candidate_block_size, cfg.candidate_top_k_blocks, candidate_source, masked,
                                ratio, pos + g, max_compressed, block_stride, ng, s());
        }
        lap(Ds41Prof::index);
    }
    const float *comp = source < 0 ? nullptr : compressed[source].row(0, true, 0);
    ds41_sparse_attn(q, w.sinks, ring, comp, tk_ids, tk_counts, attended, heads, D, cfg.sliding_window,
                     ring_rows, pos, cfg.indexer_top_k, 1.f / std::sqrt(float(D)), source >= 0, n, s());
    ds41_rope_tail(attended, heads, D, rd, freq, pos, 1, true, n, s());
    const int groups = cfg.o_groups, width = heads * D / groups, rank = cfg.o_lora_rank;
    if (reference_quant) ds41_fp8_round(attended, n * groups, width, s());
    if (groups == 1) {
        project(w.oa.mat, attended, o_mid, n);
    } else {
        for (int group = 0; group < groups; ++group) {
            common::gather_cols(attended, heads * D, group * width, width, n, group_input, s());
            project(w.oa.groups[group], group_input, group_output, n);
            ds41_scatter_cols(group_output, rank, groups * rank, group * rank, n, o_mid, s());
        }
    }
    project(w.ob.mat, o_mid, y, n);
}

void Ds41Cuda::attention(const Ds41Layer &w, int layer, int pos, int n) {
    attention_at(w, layer, pos, n, topk_ids, topk_counts, candidates);
}

void Ds41Cuda::moe(const Ds41Layer &w, int layer, int n) {
    const int H = cfg.hidden, F = cfg.ff_exp, K = cfg.n_experts_used;
    const float *shared_output = nullptr;
    project(w.router.mat, x, route_scores, n);
    moe_common::route_sqrt_softplus(route_scores, w.router_bias, expert_ids, route_weights, cfg.n_experts,
                                    K, cfg.expert_weights_norm, cfg.expert_weights_scale, s(), n);
    if (cfg.n_expert_shared) {
        project(w.shared_gate.mat, x, gate_f, n);
        project(w.shared_up.mat, x, up_f, n);
        ds41_swiglu_clamp_f32_to_f32(gate_f, up_f, act_f, n * F * cfg.n_expert_shared, cfg.swiglu_clamp_shexp[layer], s());
        project(w.shared_down.mat, act_f, shared, n);
        shared_output = shared;
    }
    const float limit = cfg.swiglu_clamp_exp[layer];
    if (w.float_experts[0].p) {
        const auto &m = w.float_experts;
        moe_common::expert_matvec_f32(static_cast<const float *>(m[0].p), x, gate_f, F, H, expert_ids, n, K, false, s());
        moe_common::expert_matvec_f32(static_cast<const float *>(m[1].p), x, up_f, F, H, expert_ids, n, K, false, s());
        ds41_swiglu_clamp_f32_to_f32(gate_f, up_f, act_f, n * K * F, limit, s());
        moe_common::expert_matvec_f32(static_cast<const float *>(m[2].p), act_f, down_f, H, F, expert_ids, n, K, true, s());
        moe_common::moe_sum(down_f, route_weights, shared_output, y, K, H, s(), n);
        return;
    }
    common::f32_to_half(x, expert_input, n * H, s());
    host_experts.resize(n * K);
    ds41_check(cudaMemcpyAsync(host_experts.data(), expert_ids, host_experts.size() * sizeof(int),
                              cudaMemcpyDeviceToHost, s()), "reading routed experts");
    synchronize();
    lap(Ds41Prof::route);
    const int local_layer = layer - lo;
    const auto waves = stacked_expert_waves(host_experts, K, bank->slots(local_layer));
    if (prof.on) {
        auto unique = host_experts;
        std::sort(unique.begin(), unique.end());
        prof.chunk.unique += uint64_t(std::unique(unique.begin(), unique.end()) - unique.begin());
        prof.chunk.waves += waves.size();
        for (const auto &wave : waves) prof.chunk.requested += wave.ids.size();
    }
    host_slots.resize(host_experts.size());
    for (const auto &wave : waves) {
        const int first = wave.first, count = wave.tokens;
        const auto begin = host_experts.begin() + first * K;
        const auto slots = bank->prepare(local_layer, {begin, begin + count * K});
        std::copy(slots.begin(), slots.end(), host_slots.begin() + first * K);
        int *wave_ids = expert_ids + first * K;
        ds41_check(cudaMemcpyAsync(wave_ids, host_slots.data() + first * K, slots.size() * sizeof(int),
                                  cudaMemcpyHostToDevice, s()), "uploading expert slot IDs");
        lap(Ds41Prof::load);
        const auto g = bank->gate(), u = bank->up(), d = bank->down();
        g.fmt->expert_matvec(g, expert_input + size_t(first) * H, gate_b, F, wave_ids, count, K, false, s());
        u.fmt->expert_matvec(u, expert_input + size_t(first) * H, up_b, F, wave_ids, count, K, false, s());
        const int elements = count * K * F;
        if (elements > 0) moe_common::swiglu_clamp_bf16(gate_b, up_b, expert_act, elements, limit, s());
        d.fmt->expert_matvec(d, expert_act, down_b, H, wave_ids, count, K, true, s());
        moe_common::moe_sum(down_b, route_weights + first * K, shared_output ? shared_output + size_t(first) * H : nullptr,
                            y + size_t(first) * H, K, H, s(), count);
        lap(Ds41Prof::expert);
    }
}

void Ds41Cuda::relay_buffers(const Ds41Cut &cut, bool send, int pos, int n,
                             float *h_buf, float *pre_buf, int *tk_counts, int *tk_ids, uint8_t *cand) {
    const int peer = tp->rank() + (send ? 1 : -1);
    auto transfer = [&](void *data, size_t bytes) {
        if (!bytes) return;
        if (send) tp->send(data, bytes, peer, s());
        else tp->recv(data, bytes, peer, s());
    };
    // Earlier chunks already live on the receiving rank. Only completed rows from this chunk travel.
    auto rows = [&](const std::vector<int> &sources, bool key, int width) {
        for (int l : sources) {
            const int ratio = cfg.compress_ratios[l];
            const int row = pos / ratio, count = (pos + n) / ratio - row;
            if (count) transfer(compressed[l].row(0, key, row), size_t(count) * width * sizeof(float));
        }
    };
    tp->group_begin();
    transfer(h_buf, size_t(n) * cfg.hc_mult * cfg.hidden * sizeof(float));
    transfer(pre_buf, size_t(n) * cfg.hc_mult * sizeof(float));
    rows(cut.kv, true, cfg.head_dim);
    rows(cut.index_keys, false, cfg.indexer_head_dim);
    if (cut.topk) {
        transfer(tk_counts, size_t(n) * sizeof(int));
        transfer(tk_ids, size_t(n) * cfg.indexer_top_k * sizeof(int));
    }
    if (cut.candidates) transfer(cand, size_t(n) * block_stride);
    tp->group_end();
}

void Ds41Cuda::relay(const Ds41Cut &cut, bool send, int pos, int n) {
    relay_buffers(cut, send, pos, n, h, pre, topk_counts, topk_ids, candidates);
}

uint32_t Ds41Cuda::forward(const uint32_t *ids, int pos, int n, bool sample, float *capture) {
    const int H = cfg.hidden, hc = cfg.hc_mult;
    valid = false;
    try {
        if (pos == 0) history.clear();
        if (lo == 0) {
            const std::vector<int64_t> rows(ids, ids + n);
            embedding.gather_f32(rows.data(), n, host_rows.data(), reference_quant);
            for (int t = n - 1; t >= 0; --t)
                for (int c = hc - 1; c >= 0; --c) {
                    const size_t dst = size_t(t) * hc + c;
                    if (dst != size_t(t)) std::copy_n(host_rows.data() + size_t(t) * H, H, host_rows.data() + dst * H);
                }
            ds41_check(cudaMemcpyAsync(h, host_rows.data(), size_t(n) * hc * H * sizeof(float),
                                      cudaMemcpyHostToDevice, s()), "uploading embeddings");
            synchronize();
            ds41_init_pre(pre, hc, n, s());
            lap(Ds41Prof::embed);
        } else {
            relay(incoming, false, pos, n);
            lap(Ds41Prof::relay_wait);
        }
        std::vector<int64_t> hashes;
        if (engram.is_open()) {
            const int cols = cfg.engram_cols, keep = cfg.engram_ngram_size - 1;
            hashes.resize(cfg.engram_layers.size() * n * cols);
            std::vector<int64_t> token_hash;
            for (int t = 0; t < n; ++t) {
                ds41_engram_hash_step(cfg, int32_t(ids[t]), history, token_hash);
                for (size_t e = 0; e < cfg.engram_layers.size(); ++e)
                    std::copy_n(token_hash.data() + e * cols, cols, hashes.data() + (e * n + t) * cols);
                if (int(history.size()) == keep) history.erase(history.begin());
                history.push_back(int32_t(ids[t]));
            }
        }
        for (int l = lo; l < hi; ++l) {
            const auto &w = local[l - lo];
            if (w.engram_gate) {
                const int cols = cfg.engram_cols, count = n * cols;
                engram.gather_f32(hashes.data() + size_t(cfg.engram_index(l)) * count, count, host_rows.data(), reference_quant);
                ds41_check(cudaMemcpyAsync(engram_input, host_rows.data(), size_t(count) * cfg.engram_head_dim * sizeof(float),
                                          cudaMemcpyHostToDevice, s()), "uploading Engram rows");
                synchronize();
                project(w.engram.mat, engram_input, engram_output, n);
                ds41_engram_apply(h, engram_output, w.engram_gate, hc, H, cfg.rms_eps, n, s());
                lap(Ds41Prof::embed);
            }
            prepare(w.attn, n);
            attention(w, l, pos, n);
            ds41_hc_post(y, h, post, comb, h_next, hc, H, n, s());
            std::swap(h, h_next);
            lap(Ds41Prof::attn);
            prepare(w.ffn, n);
            moe(w, l, n);
            ds41_hc_post(y, h, post, comb, h_next, hc, H, n, s());
            std::swap(h, h_next);
            lap(Ds41Prof::expert);
            if (capture && l + 1 < cfg.n_layer) {
                ds41_hc_pre(h, pre, x, hc, H, 1, s());
                ds41_check(cudaMemcpyAsync(capture + size_t(l) * H, x, H * sizeof(float), cudaMemcpyDeviceToHost, s()),
                           "capturing hidden state");
            }
        }
        if (hi < cfg.n_layer) {
            relay(outgoing, true, pos, n);
            lap(Ds41Prof::relay_send);
        }
        int next = 0;
        if (hi == cfg.n_layer && (sample || capture)) {
            ds41_hc_pre(h + size_t(n - 1) * hc * H, pre + size_t(n - 1) * hc, x, hc, H, 1, s());
            common::rmsnorm(x, final_norm, x, nullptr, H, cfg.rms_eps, s());
            if (capture)
                ds41_check(cudaMemcpyAsync(capture + size_t(cfg.n_layer - 1) * H, x, H * sizeof(float), cudaMemcpyDeviceToHost, s()),
                           "capturing normalized head input");
            if (sample) {
                project(head.mat, x, scores, 1);
                common::argmax(scores, cfg.vocab, next_token, s());
            }
        }
        if (sample) {
            if (tp) {
                const int last = tp->world() - 1;
                const size_t bytes = size_t(cfg.vocab) * sizeof(float);
                if (tp->rank() == last) tp->send(scores, bytes, 0, s());
                if (tp->rank() == 0) tp->recv(scores, bytes, last, s());
                tp->broadcast(next_token, sizeof(int), last, s());
            }
            ds41_check(cudaMemcpyAsync(&next, next_token, sizeof(int), cudaMemcpyDeviceToHost, s()), "reading greedy token");
        }
        synchronize();
        lap(Ds41Prof::head);
        if (tp && !tp->alive()) throw std::runtime_error("deepseek41: layer split lost a rank");
        position = uint32_t(pos + n);
        valid = true;
        return uint32_t(next);
    } catch (...) {
        if (tp) tp->shutdown();
        throw;
    }
}

namespace {
struct PrefillWork {
    cudaStream_t stream = nullptr;
    std::vector<Ds41Allocation> owned;
    Ds41Allocation groups_alloc;
    int *d_groups = nullptr;
    size_t groups_cap = 0;

    int *h_meta[2]{};
    size_t h_meta_cap[2]{};
    cudaEvent_t meta_ev[2]{};

    float *h = nullptr, *pre = nullptr, *post = nullptr, *comb = nullptr, *y = nullptr, *weights = nullptr;
    float *qr = nullptr, *kv = nullptr, *mix = nullptr, *route_scores = nullptr, *iw = nullptr;
    float *q = nullptr, *attended = nullptr, *o_mid = nullptr, *group_in = nullptr, *group_out = nullptr;
    size_t q_floats = 0, attended_floats = 0;
    __half *xh = nullptr, *batch_xh = nullptr, *batch_act = nullptr;
    __nv_bfloat16 *down_b = nullptr, *batch_gate_b = nullptr, *batch_up_b = nullptr, *batch_down_b = nullptr;
    int *ids = nullptr, *topk_ids = nullptr, *topk_counts = nullptr;
    int *d_counts = nullptr, *d_tok_of = nullptr, *d_asg_of = nullptr;
    int2 *d_tiles = nullptr;
    uint8_t *cand = nullptr;
    void *mq_x = nullptr, *mq_a = nullptr;
    int batch_cap = 0, tiles_cap = 0, attn_chunk = 0;

    template <class T = float>
    T *alloc(size_t count) {
        if (!count) return nullptr;
        void *p = nullptr;
        ds41_check(cudaMalloc(&p, count * sizeof(T)), "allocating layer-major prefill buffer");
        owned.emplace_back(p);
        return static_cast<T *>(p);
    }
    void ensure_groups(size_t need) {
        if (need <= groups_cap) return;
        ds41_check(cudaStreamSynchronize(stream), "growing layer-major expert groups");
        groups_alloc.reset();
        void *p = nullptr;
        ds41_check(cudaMalloc(&p, need * sizeof(int)), "allocating layer-major expert groups");
        groups_alloc.reset(p);
        d_groups = static_cast<int *>(p);
        groups_cap = need;
    }
    int *ensure_meta(int buf, size_t need) {
        if (meta_ev[buf]) ds41_check(cudaEventSynchronize(meta_ev[buf]), "waiting for prefill metadata upload");
        if (need > h_meta_cap[buf]) {
            if (h_meta[buf]) cudaFreeHost(h_meta[buf]);
            h_meta[buf] = nullptr;
            h_meta_cap[buf] = 0;
            ds41_check(cudaMallocHost(reinterpret_cast<void **>(&h_meta[buf]), need * sizeof(int)),
                       "allocating pinned prefill metadata");
            h_meta_cap[buf] = need;
        }
        return h_meta[buf];
    }
    ~PrefillWork() {
        if (stream) cudaStreamSynchronize(stream);
        for (int b = 0; b < 2; ++b) {
            if (meta_ev[b]) cudaEventDestroy(meta_ev[b]);
            if (h_meta[b]) cudaFreeHost(h_meta[b]);
        }
    }
};
}  // namespace

uint32_t Ds41Cuda::prefill_layer_major(const uint32_t *ids, int pos, int total, bool sample) {
    const int H = cfg.hidden, hc = cfg.hc_mult, F = cfg.ff_exp, K = cfg.n_experts_used, E = cfg.n_experts;
    const int D = cfg.head_dim, heads = cfg.n_heads;
    const int win_cap = std::min(total, pf_window);
    const int max_slots = bank->slots();
    PrefillWork pf;
    pf.stream = s();
    uint32_t final_next = 0;
    try {
    pf.batch_cap = std::min(kDs41BatchAssign, win_cap * K);
    pf.tiles_cap = max_slots + pf.batch_cap;
    pf.attn_chunk = std::min(win_cap, kDs41AttnChunk);
    pf.h = pf.alloc(size_t(win_cap) * hc * H);
    pf.pre = pf.alloc(size_t(win_cap) * hc);
    pf.post = pf.alloc(size_t(win_cap) * hc);
    pf.comb = pf.alloc(size_t(win_cap) * hc * hc);
    pf.mix = pf.alloc(size_t(win_cap) * hc * (2 + hc));
    pf.y = pf.alloc(size_t(win_cap) * H);
    pf.qr = pf.alloc(size_t(win_cap) * cfg.q_lora_rank);
    pf.kv = pf.alloc(size_t(win_cap) * D);
    pf.route_scores = pf.alloc(size_t(win_cap) * E);
    pf.iw = pf.alloc(size_t(win_cap) * cfg.indexer_heads);
    pf.q_floats = size_t(pf.attn_chunk) * heads * D;
    pf.attended_floats = size_t(pf.attn_chunk) * heads * D;
    pf.q = pf.alloc(pf.q_floats);
    pf.attended = pf.alloc(pf.attended_floats);
    pf.o_mid = pf.alloc(size_t(pf.attn_chunk) * cfg.o_groups * cfg.o_lora_rank);
    pf.group_in = pf.alloc(size_t(pf.attn_chunk) * heads * D / cfg.o_groups);
    pf.group_out = pf.alloc(size_t(pf.attn_chunk) * cfg.o_lora_rank);
    pf.xh = pf.alloc<__half>(size_t(win_cap) * H);
    pf.down_b = pf.alloc<__nv_bfloat16>(size_t(win_cap) * K * H);
    pf.ids = pf.alloc<int>(size_t(win_cap) * K);
    pf.weights = pf.alloc(size_t(win_cap) * K);
    pf.topk_ids = pf.alloc<int>(size_t(win_cap) * cfg.indexer_top_k);
    pf.topk_counts = pf.alloc<int>(size_t(win_cap));
    pf.cand = block_stride ? pf.alloc<uint8_t>(size_t(win_cap) * block_stride) : nullptr;
    pf.batch_xh = pf.alloc<__half>(size_t(pf.batch_cap) * H);
    pf.batch_gate_b = pf.alloc<__nv_bfloat16>(size_t(pf.batch_cap) * F);
    pf.batch_up_b = pf.alloc<__nv_bfloat16>(size_t(pf.batch_cap) * F);
    pf.batch_act = pf.alloc<__half>(size_t(pf.batch_cap) * F);
    pf.batch_down_b = pf.alloc<__nv_bfloat16>(size_t(pf.batch_cap) * H);
    pf.d_counts = pf.alloc<int>(size_t(max_slots));
    pf.d_tok_of = pf.alloc<int>(size_t(pf.batch_cap));
    pf.d_asg_of = pf.alloc<int>(size_t(pf.batch_cap));
    pf.d_tiles = pf.alloc<int2>(size_t(pf.tiles_cap));
    if (H % 128 == 0) pf.mq_x = pf.alloc<uint8_t>(mmq_act_bytes(pf.batch_cap, H));
    if (F % 128 == 0) pf.mq_a = pf.alloc<uint8_t>(mmq_act_bytes(pf.batch_cap, F));
    for (int b = 0; b < 2; ++b)
        ds41_check(cudaEventCreateWithFlags(&pf.meta_ev[b], cudaEventDisableTiming), "creating prefill metadata event");

    std::vector<int> h_all_ids(size_t(win_cap) * K);
    std::vector<std::vector<int>> buckets(static_cast<size_t>(E));

    for (int off = 0, widx = 0; off < total; off += win_cap, ++widx) {
        const int n = std::min(win_cap, total - off);
        const int wpos = pos + off;
        const bool is_last = off + n == total;
        if (prof.on) prof.begin_chunk(cache_stats());
        valid = false;
            if (wpos == 0) history.clear();
            if (lo == 0) {
                for (int d = 0; d < n; d += chunk) {
                    const int nd = std::min(chunk, n - d);
                    const std::vector<int64_t> rows(ids + off + d, ids + off + d + nd);
                    embedding.gather_f32(rows.data(), nd, host_rows.data(), reference_quant);
                    for (int t = nd - 1; t >= 0; --t)
                        for (int c = hc - 1; c >= 0; --c) {
                            const size_t dst = size_t(t) * hc + c;
                            if (dst != size_t(t))
                                std::copy_n(host_rows.data() + size_t(t) * H, H, host_rows.data() + dst * H);
                        }
                    ds41_check(cudaMemcpyAsync(pf.h + size_t(d) * hc * H, host_rows.data(),
                                              size_t(nd) * hc * H * sizeof(float), cudaMemcpyHostToDevice, s()),
                               "uploading layer-major embeddings");
                    synchronize();
                    ds41_init_pre(pf.pre + size_t(d) * hc, hc, nd, s());
                }
                lap(Ds41Prof::embed);
            } else {
                relay_buffers(incoming, false, wpos, n, pf.h, pf.pre, pf.topk_counts, pf.topk_ids, pf.cand);
                lap(Ds41Prof::relay_wait);
            }

            std::vector<int64_t> hashes;
            if (engram.is_open()) {
                const int cols = cfg.engram_cols, keep = cfg.engram_ngram_size - 1;
                hashes.resize(cfg.engram_layers.size() * size_t(n) * cols);
                std::vector<int64_t> token_hash;
                for (int t = 0; t < n; ++t) {
                    ds41_engram_hash_step(cfg, int32_t(ids[off + t]), history, token_hash);
                    for (size_t e = 0; e < cfg.engram_layers.size(); ++e)
                        std::copy_n(token_hash.data() + e * cols, cols, hashes.data() + (e * size_t(n) + t) * cols);
                    if (int(history.size()) == keep) history.erase(history.begin());
                    history.push_back(int32_t(ids[off + t]));
                }
            }

            for (int l = lo; l < hi; ++l) {
                const auto &w = local[l - lo];
                const int local_layer = l - lo;
                if (w.engram_gate) {
                    const int cols = cfg.engram_cols;
                    const int64_t *layer_hashes = hashes.data() + size_t(cfg.engram_index(l)) * size_t(n) * cols;
                    const bool pre_dq = w.engram.mat.fmt != nullptr;
                    if (pre_dq) w.engram.mat.fmt->dequant_h(w.engram.mat, dequant_half, s());
                    for (int d = 0; d < n; d += chunk) {
                        const int nd = std::min(chunk, n - d), count = nd * cols;
                        engram.gather_f32(layer_hashes + size_t(d) * cols, count, host_rows.data(), reference_quant);
                        ds41_check(cudaMemcpyAsync(engram_input, host_rows.data(),
                                                  size_t(count) * cfg.engram_head_dim * sizeof(float),
                                                  cudaMemcpyHostToDevice, s()), "uploading layer-major Engram rows");
                        synchronize();
                        project_with_dequant(w.engram.mat, engram_input, engram_output, nd, pre_dq);
                        ds41_engram_apply(pf.h + size_t(d) * hc * H, engram_output, w.engram_gate, hc, H, cfg.rms_eps, nd, s());
                    }
                    lap(Ds41Prof::embed);
                }

                // Attention sublayer Pass 1: full-window mHC prepare, qa, kv, compress, and indexer (1x dequant_h/weight).
                const int ratio = cfg.compress_ratios[l], source = cfg.kv_src_of[l], rd = cfg.rope_dim;
                const float *freq = ratio ? compressed_freq : window_freq;
                ds41_hc_pre(pf.h, pf.pre, pf.y, hc, H, n, s());
                common::rmsnorm(pf.y, w.attn.norm, pf.y, nullptr, H, cfg.rms_eps, s(), n);
                project(w.attn.fn.mat, pf.h, pf.mix, n);
                ds41_hc_mixes(pf.h, pf.mix, w.attn.scale, w.attn.base, pf.pre, pf.post, pf.comb,
                              hc, H, cfg.hc_sinkhorn_iters, cfg.rms_eps, cfg.hc_eps, n, s());
                project(w.qa.mat, pf.y, pf.qr, n);
                common::rmsnorm(pf.qr, w.qa_norm, pf.qr, nullptr, cfg.q_lora_rank, cfg.rms_eps, s(), n);
                project(w.kv.mat, pf.y, pf.kv, n);
                common::rmsnorm(pf.kv, w.kv_norm, pf.kv, nullptr, D, cfg.rms_eps, s(), n);
                ds41_rope_tail(pf.kv, 1, D, rd, freq, wpos, 1, false, n, s());
                if (reference_quant) ds41_fp8_round(pf.kv, n, D, s());

                if (cfg.is_kv_source(l)) {
                    const int ik_dim = cfg.indexer_head_dim;
                    const bool fit_comp = size_t(n) * size_t(2 * D) <= pf.q_floats &&
                                          size_t(n) * size_t(std::max(D, ik_dim)) <= pf.attended_floats;
                    if (fit_comp) {
                        const int row = wpos / ratio, count = (wpos + n) / ratio - row;
                        float *lat = pf.q + size_t(n) * D;
                        if (ratio == 2) {
                            project(w.compressor.mat, pf.y, pf.q, n);
                            project(w.compressor_gate.mat, pf.y, pf.attended, n);
                            ds41_compress_pairs(pf.q, pf.attended, pending_values[l], pending_gates[l],
                                                wpos % 2, lat, D, n, s());
                            if ((wpos + n) % 2) {
                                const size_t last = size_t(n - 1) * D, bytes = size_t(D) * sizeof(float);
                                ds41_check(cudaMemcpyAsync(pending_values[l], pf.q + last, bytes, cudaMemcpyDeviceToDevice, s()),
                                           "saving layer-major pending compressor values");
                                ds41_check(cudaMemcpyAsync(pending_gates[l], pf.attended + last, bytes, cudaMemcpyDeviceToDevice, s()),
                                           "saving layer-major pending compressor gates");
                            }
                        } else {
                            project(w.compressor.mat, pf.y, lat, n);
                        }
                        if (count) {
                            common::rmsnorm(lat, w.compressor_norm, lat, nullptr, D, cfg.rms_eps, s(), count);
                            project(w.ik.mat, lat, pf.attended, count);
                            common::rmsnorm(pf.attended, w.ik_norm, pf.attended, nullptr, ik_dim, cfg.rms_eps, s(), count);
                            ds41_rope_tail(pf.attended, 1, ik_dim, rd, freq, row * ratio, ratio, false, count, s());
                            ds41_rope_tail(lat, 1, D, rd, freq, row * ratio, ratio, false, count, s());
                            if (reference_quant) {
                                ds41_fp4_round(pf.attended, count, ik_dim, 32, false, s());
                                ds41_fp4_round(lat, count, D, 16, true, s());
                            }
                            const auto &cache = compressed[l];
                            ds41_ckv_write(lat, pf.attended, cache.row(0, true, 0), cache.row(0, false, 0), D, ik_dim, row, count, s());
                        }
                    } else {
                        for (int d = 0; d < n; d += chunk) {
                            const int nd = std::min(chunk, n - d);
                            ds41_check(cudaMemcpyAsync(x, pf.y + size_t(d) * H, size_t(nd) * H * sizeof(float),
                                                      cudaMemcpyDeviceToDevice, s()), "copying compressor input");
                            compress(w, l, freq, wpos + d, nd);
                        }
                    }
                }

                if (cfg.is_topk_source(l)) {
                    const bool candidate_source = l == cfg.candidate_source_layer;
                    const bool masked = cfg.candidate_source_layer >= 0 && l > cfg.candidate_source_layer;
                    const int ih = cfg.indexer_heads, id = cfg.indexer_head_dim;
                    const int max_visible = (wpos + n) / ratio;
                    const bool need_iq = max_visible && (candidate_source || max_visible > cfg.indexer_top_k);
                    lap(Ds41Prof::attn);
                    if (need_iq) {
                        project(w.iw.mat, pf.y, pf.iw, n);
                        ds41_scale_f32(pf.iw, 1.f / (std::sqrt(float(id)) * std::sqrt(float(ih))), n * ih, s());
                        if (w.iq.mat.fmt) w.iq.mat.fmt->dequant_h(w.iq.mat, dequant_half, s());
                    }
                    ds41_check(cudaMemsetAsync(pf.topk_ids, 0, size_t(n) * cfg.indexer_top_k * sizeof(int), s()),
                               "clearing layer-major indexer IDs");
                    for (int d = 0; d < n; d += chunk) {
                        const int nd = std::min(chunk, n - d);
                        const int mv = (wpos + d + nd) / ratio;
                        if (need_iq && mv && (candidate_source || mv > cfg.indexer_top_k)) {
                            project_with_dequant(w.iq.mat, pf.qr + size_t(d) * cfg.q_lora_rank, iq, nd, w.iq.mat.fmt != nullptr);
                            ds41_rope_tail(iq, ih, id, rd, freq, wpos + d, 1, false, nd, s());
                            if (reference_quant) ds41_fp4_round(iq, nd * ih, id, 32, false, s());
                        }
                        for (int g = 0; g < nd; g += index_group) {
                            const int ng = std::min(index_group, nd - g);
                            uint8_t *cand_g = pf.cand ? pf.cand + size_t(d + g) * block_stride : nullptr;
                            ds41_indexer_select(iq + size_t(g) * ih * id, pf.iw + size_t(d + g) * ih,
                                                compressed[source].row(0, false, 0), cand_g, cand_g,
                                                pf.topk_ids + size_t(d + g) * cfg.indexer_top_k, pf.topk_counts + d + g,
                                                index_scores, block_max, ih, id, cfg.indexer_top_k,
                                                cfg.candidate_block_size, cfg.candidate_top_k_blocks,
                                                candidate_source, masked, ratio, wpos + d + g,
                                                max_compressed, block_stride, ng, s());
                        }
                    }
                    lap(Ds41Prof::index);
                }

                // Attention sublayer Pass 2: qb, SWA+sparse attention, oa, ob in super-chunks of pf.attn_chunk.
                float *ring = swa.row(local_layer, true, 0);
                const float *comp = source < 0 ? nullptr : compressed[source].row(0, true, 0);
                const int groups = cfg.o_groups, gwidth = heads * D / groups, grank = cfg.o_lora_rank;
                for (int d = 0; d < n; d += pf.attn_chunk) {
                    const int ns = std::min(pf.attn_chunk, n - d);
                    project(w.qb.mat, pf.qr + size_t(d) * cfg.q_lora_rank, pf.q, ns);
                    ds41_rope_tail(pf.q, heads, D, rd, freq, wpos + d, 1, false, ns, s());
                    for (int sub = 0; sub < ns; sub += chunk) {
                        const int nsub = std::min(chunk, ns - sub);
                        ds41_swa_write_ring(pf.kv + size_t(d + sub) * D, ring, D, ring_rows, wpos + d + sub, nsub, s());
                        ds41_sparse_attn(pf.q + size_t(sub) * heads * D, w.sinks, ring, comp,
                                         pf.topk_ids + size_t(d + sub) * cfg.indexer_top_k, pf.topk_counts + d + sub,
                                         pf.attended + size_t(sub) * heads * D, heads, D, cfg.sliding_window,
                                         ring_rows, wpos + d + sub, cfg.indexer_top_k,
                                         1.f / std::sqrt(float(D)), source >= 0, nsub, s());
                    }
                    ds41_rope_tail(pf.attended, heads, D, rd, freq, wpos + d, 1, true, ns, s());
                    if (reference_quant) ds41_fp8_round(pf.attended, ns * groups, gwidth, s());
                    if (groups == 1) {
                        project(w.oa.mat, pf.attended, pf.o_mid, ns);
                    } else {
                        for (int g = 0; g < groups; ++g) {
                            common::gather_cols(pf.attended, heads * D, g * gwidth, gwidth, ns, pf.group_in, s());
                            project(w.oa.groups[g], pf.group_in, pf.group_out, ns);
                            ds41_scatter_cols(pf.group_out, grank, groups * grank, g * grank, ns, pf.o_mid, s());
                        }
                    }
                    project(w.ob.mat, pf.o_mid, pf.y + size_t(d) * H, ns);
                }
                for (int d = 0; d < n; d += chunk) {
                    const int nd = std::min(chunk, n - d);
                    float *hd = pf.h + size_t(d) * hc * H;
                    ds41_hc_post(pf.y + size_t(d) * H, hd, pf.post + size_t(d) * hc,
                                 pf.comb + size_t(d) * hc * hc, h_next, hc, H, nd, s());
                    ds41_check(cudaMemcpyAsync(hd, h_next, size_t(nd) * hc * H * sizeof(float),
                                              cudaMemcpyDeviceToDevice, s()), "updating layer-major attention state");
                }
                lap(Ds41Prof::attn);

                // FFN sublayer: mHC prepare, router, shared expert, and routed experts.
                const float limit = cfg.swiglu_clamp_exp[l];
                if (w.float_experts[0].p) {
                    const auto &m = w.float_experts;
                    for (int d = 0; d < n; d += chunk) {
                        const int nd = std::min(chunk, n - d);
                        prepare_at(w.ffn, pf.h + size_t(d) * hc * H, pf.pre + size_t(d) * hc,
                                   pf.post + size_t(d) * hc, pf.comb + size_t(d) * hc * hc, nd);
                        project(w.router.mat, x, route_scores, nd);
                        moe_common::route_sqrt_softplus(route_scores, w.router_bias, expert_ids, route_weights, E, K,
                                                        cfg.expert_weights_norm, cfg.expert_weights_scale, s(), nd);
                        const float *shared_output = nullptr;
                        if (cfg.n_expert_shared) {
                            project(w.shared_gate.mat, x, gate_f, nd);
                            project(w.shared_up.mat, x, up_f, nd);
                            ds41_swiglu_clamp_f32_to_f32(gate_f, up_f, act_f, nd * F * cfg.n_expert_shared,
                                                         cfg.swiglu_clamp_shexp[l], s());
                            project(w.shared_down.mat, act_f, shared, nd);
                            shared_output = shared;
                        }
                        moe_common::expert_matvec_f32(static_cast<const float *>(m[0].p), x, gate_f, F, H, expert_ids, nd, K, false, s());
                        moe_common::expert_matvec_f32(static_cast<const float *>(m[1].p), x, up_f, F, H, expert_ids, nd, K, false, s());
                        ds41_swiglu_clamp_f32_to_f32(gate_f, up_f, act_f, nd * K * F, limit, s());
                        moe_common::expert_matvec_f32(static_cast<const float *>(m[2].p), act_f, down_f, H, F, expert_ids, nd, K, true, s());
                        moe_common::moe_sum(down_f, route_weights, shared_output, pf.y + size_t(d) * H, K, H, s(), nd);
                    }
                    lap(Ds41Prof::expert);
                } else {
                // Full-window FFN prepare, router, FP16 routed input, and batched shared expert (1x dequant_h/weight).
                ds41_hc_pre(pf.h, pf.pre, pf.y, hc, H, n, s());
                common::rmsnorm(pf.y, w.ffn.norm, pf.y, nullptr, H, cfg.rms_eps, s(), n);
                project(w.ffn.fn.mat, pf.h, pf.mix, n);
                ds41_hc_mixes(pf.h, pf.mix, w.ffn.scale, w.ffn.base, pf.pre, pf.post, pf.comb,
                              hc, H, cfg.hc_sinkhorn_iters, cfg.rms_eps, cfg.hc_eps, n, s());
                project(w.router.mat, pf.y, pf.route_scores, n);
                moe_common::route_sqrt_softplus(pf.route_scores, w.router_bias, pf.ids, pf.weights, E, K,
                                                cfg.expert_weights_norm, cfg.expert_weights_scale, s(), n);
                common::f32_to_half(pf.y, pf.xh, n * H, s());
                if (cfg.n_expert_shared) {
                    const int sh_w = F * cfg.n_expert_shared;
                    const int sh_step = int(std::min(pf.q_floats, pf.attended_floats) / size_t(sh_w));
                    if (sh_step >= 1) {
                        for (int d = 0; d < n; d += sh_step) {
                            const int nd = std::min(sh_step, n - d);
                            project(w.shared_gate.mat, pf.y + size_t(d) * H, pf.q, nd);
                            project(w.shared_up.mat, pf.y + size_t(d) * H, pf.attended, nd);
                            ds41_swiglu_clamp_f32_to_f32(pf.q, pf.attended, pf.q, nd * sh_w, cfg.swiglu_clamp_shexp[l], s());
                            project(w.shared_down.mat, pf.q, pf.y + size_t(d) * H, nd);
                        }
                    } else {
                        for (int d = 0; d < n; d += chunk) {
                            const int nd = std::min(chunk, n - d);
                            project(w.shared_gate.mat, pf.y + size_t(d) * H, gate_f, nd);
                            project(w.shared_up.mat, pf.y + size_t(d) * H, up_f, nd);
                            ds41_swiglu_clamp_f32_to_f32(gate_f, up_f, act_f, nd * sh_w, cfg.swiglu_clamp_shexp[l], s());
                            project(w.shared_down.mat, act_f, pf.y + size_t(d) * H, nd);
                        }
                    }
                }

                // Read routed IDs for all n tokens and group by expert so every cold expert loads at most once.
                const size_t total_asg = size_t(n) * K;
                ds41_check(cudaMemcpyAsync(h_all_ids.data(), pf.ids, total_asg * sizeof(int),
                                          cudaMemcpyDeviceToHost, s()), "reading layer-major routed experts");
                synchronize();
                lap(Ds41Prof::route);

                for (auto &b : buckets) b.clear();
                for (size_t a = 0; a < total_asg; ++a) {
                    const int id = h_all_ids[a];
                    if (id < 0 || id >= E)
                        throw std::runtime_error("deepseek41: routed expert ID out of range: " + std::to_string(id));
                    buckets[size_t(id)].push_back(int(a));
                }

                std::vector<int> res_ids, miss_ids;
                const bool ready = bank->bank_ready(local_layer);
                for (int e = 0; e < E; ++e) {
                    if (buckets[size_t(e)].empty()) continue;
                    if (ready && bank->resident(local_layer, e)) res_ids.push_back(e);
                    else miss_ids.push_back(e);
                }
                // Load highest-frequency missed experts last so they stay resident for subsequent decode.
                std::sort(miss_ids.begin(), miss_ids.end(), [&](int a, int b) {
                    const size_t sa = buckets[size_t(a)].size(), sb = buckets[size_t(b)].size();
                    return sa != sb ? sa < sb : a < b;
                });

                const int slots_bank = bank->slots(local_layer);
                std::vector<std::vector<int>> lots;
                auto pack_lots = [&](const std::vector<int> &src) {
                    std::vector<int> cur;
                    int cur_asg = 0;
                    for (int e : src) {
                        const int cnt = int(buckets[size_t(e)].size());
                        if (cnt > pf.batch_cap)
                            throw std::runtime_error("deepseek41: expert batch exceeds prefill capacity");
                        if (!cur.empty() && (int(cur.size()) >= slots_bank || cur_asg + cnt > pf.batch_cap)) {
                            lots.push_back(std::move(cur));
                            cur.clear();
                            cur_asg = 0;
                        }
                        cur.push_back(e);
                        cur_asg += cnt;
                    }
                    if (!cur.empty()) lots.push_back(std::move(cur));
                };
                pack_lots(res_ids);
                pack_lots(miss_ids);

                if (prof.on) {
                    prof.chunk.unique += uint64_t(res_ids.size() + miss_ids.size());
                    prof.chunk.waves += lots.size();
                    for (const auto &lot : lots) prof.chunk.requested += lot.size();
                }

                for (size_t li = 0; li < lots.size(); ++li) {
                    const auto &lot = lots[li];
                    const auto phys = bank->prepare(local_layer, lot);
                    lap(Ds41Prof::load);

                    int cap = 1, a_batch = 0;
                    for (int e : lot) {
                        const int c = int(buckets[size_t(e)].size());
                        if (c > cap) cap = c;
                        a_batch += c;
                    }
                    const size_t group_ints = size_t(slots_bank) * size_t(cap);
                    pf.ensure_groups(group_ints);
                    const int buf = int(li & 1u);
                    const size_t need_ints = size_t(slots_bank) + group_ints + size_t(a_batch) * 2;
                    int *meta = pf.ensure_meta(buf, need_ints);
                    int *h_counts = meta;
                    int *h_groups = h_counts + slots_bank;
                    int *h_tok_of = h_groups + group_ints;
                    int *h_asg_of = h_tok_of + a_batch;

                    std::memset(h_counts, 0, size_t(slots_bank) * sizeof(int));
                    int a_local = 0;
                    for (size_t i = 0; i < lot.size(); ++i) {
                        const int e = lot[i], z = phys[i];
                        const auto &asgs = buckets[size_t(e)];
                        h_counts[z] = int(asgs.size());
                        int *g_row = h_groups + size_t(z) * size_t(cap);
                        for (size_t j = 0; j < asgs.size(); ++j) {
                            const int a_glob = asgs[j];
                            g_row[j] = a_local;
                            h_tok_of[a_local] = a_glob / K;
                            h_asg_of[a_local] = a_glob;
                            ++a_local;
                        }
                    }

                    ds41_check(cudaMemcpyAsync(pf.d_counts, h_counts, size_t(slots_bank) * sizeof(int),
                                              cudaMemcpyHostToDevice, s()), "uploading expert counts");
                    ds41_check(cudaMemcpyAsync(pf.d_groups, h_groups, group_ints * sizeof(int),
                                              cudaMemcpyHostToDevice, s()), "uploading expert groups");
                    ds41_check(cudaMemcpyAsync(pf.d_tok_of, h_tok_of, size_t(a_batch) * sizeof(int),
                                              cudaMemcpyHostToDevice, s()), "uploading expert token map");
                    ds41_check(cudaMemcpyAsync(pf.d_asg_of, h_asg_of, size_t(a_batch) * sizeof(int),
                                              cudaMemcpyHostToDevice, s()), "uploading expert assignment map");
                    ds41_check(cudaEventRecord(pf.meta_ev[buf], s()), "recording prefill metadata event");

                    ds41_gather_rows_h(pf.xh, pf.d_tok_of, pf.batch_xh, a_batch, H, s());

                    const auto g = bank->gate(), u = bank->up(), dm = bank->down();
                    auto run_proj = [&](const Mat &m, int rows, int cols, const __half *xin,
                                        __nv_bfloat16 *yout, void *yq, int &q_mode) {
                        const int fid = m.fmt->gemm_f32_id();
                        if (yq && mmq_supports(fid, cols)) {
                            const int mode = fid == 11 ? 1 : 0;
                            if (q_mode != mode) {
                                mmq_quantize_act(xin, a_batch, cols, yq, s(), mode != 0);
                                q_mode = mode;
                            }
                            if (!mmq_expert_gemm(fid, static_cast<const uint8_t *>(m.p), m.aux, false, rows, cols,
                                                 pf.d_counts, h_counts, pf.d_groups, cap, slots_bank, 1, yq, a_batch,
                                                 yout, pf.d_tiles, pf.tiles_cap, s(), nullptr, nullptr)) {
                                throw std::runtime_error(std::string("deepseek41: MMQ expert GEMM refused ") + m.fmt->name());
                            }
                            return;
                        }
                        if (!m.fmt->expert_gemm(m, xin, yout, rows, pf.d_counts, pf.d_groups, cap, slots_bank, 1, true, s()))
                            throw std::runtime_error(std::string("deepseek41: no grouped expert GEMM for ") + m.fmt->name());
                    };
                    int qx_mode = -1, qa_mode = -1;
                    run_proj(g, F, H, pf.batch_xh, pf.batch_gate_b, pf.mq_x, qx_mode);
                    run_proj(u, F, H, pf.batch_xh, pf.batch_up_b, pf.mq_x, qx_mode);
                    moe_common::swiglu_clamp_bf16(pf.batch_gate_b, pf.batch_up_b, pf.batch_act, a_batch * F, limit, s());
                    run_proj(dm, H, F, pf.batch_act, pf.batch_down_b, pf.mq_a, qa_mode);
                    ds41_scatter_rows_bf16(pf.batch_down_b, pf.d_asg_of, pf.down_b, a_batch, H, s());
                    lap(Ds41Prof::expert);
                }
                // Deterministic reduction in fixed k = 0..K-1 order (bit-identical across bank sizes/residency).
                moe_common::moe_sum(pf.down_b, pf.weights, cfg.n_expert_shared ? pf.y : nullptr, pf.y, K, H, s(), n);
                }

                // Apply FFN mHC residual post across sub-chunks.
                for (int d = 0; d < n; d += chunk) {
                    const int nd = std::min(chunk, n - d);
                    float *hd = pf.h + size_t(d) * hc * H;
                    ds41_hc_post(pf.y + size_t(d) * H, hd, pf.post + size_t(d) * hc,
                                 pf.comb + size_t(d) * hc * hc, h_next, hc, H, nd, s());
                    ds41_check(cudaMemcpyAsync(hd, h_next, size_t(nd) * hc * H * sizeof(float),
                                              cudaMemcpyDeviceToDevice, s()), "updating layer-major FFN state");
                }
                lap(Ds41Prof::expert);
            }

            if (hi < cfg.n_layer) {
                relay_buffers(outgoing, true, wpos, n, pf.h, pf.pre, pf.topk_counts, pf.topk_ids, pf.cand);
                lap(Ds41Prof::relay_send);
            }

            int next = 0;
            const bool do_sample = is_last && sample;
            if (hi == cfg.n_layer && do_sample) {
                ds41_hc_pre(pf.h + size_t(n - 1) * hc * H, pf.pre + size_t(n - 1) * hc, x, hc, H, 1, s());
                common::rmsnorm(x, final_norm, x, nullptr, H, cfg.rms_eps, s());
                project(head.mat, x, scores, 1);
                common::argmax(scores, cfg.vocab, next_token, s());
            }
            if (do_sample) {
                if (tp) {
                    const int last = tp->world() - 1;
                    const size_t bytes = size_t(cfg.vocab) * sizeof(float);
                    if (tp->rank() == last) tp->send(scores, bytes, 0, s());
                    if (tp->rank() == 0) tp->recv(scores, bytes, last, s());
                    tp->broadcast(next_token, sizeof(int), last, s());
                }
                ds41_check(cudaMemcpyAsync(&next, next_token, sizeof(int), cudaMemcpyDeviceToHost, s()), "reading greedy token");
            }
            synchronize();
            lap(Ds41Prof::head);
            if (tp && !tp->alive()) throw std::runtime_error("deepseek41: layer split lost a rank");
            position = uint32_t(wpos + n);
            valid = true;
            if (prof.on) prof.end_chunk(tp ? tp->rank() : 0, widx, wpos, n, cache_stats());
            if (do_sample) final_next = uint32_t(next);
    }
    } catch (...) {
        if (tp) tp->shutdown();
        throw;
    }
    return final_next;
}

}  // namespace tqllm
