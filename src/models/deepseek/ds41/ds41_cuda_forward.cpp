#include "ds41_cuda_impl.hpp"

#include "common_kernels.cuh"
#include "ds41_kernels.cuh"
#include "moe_common.cuh"
#include "stacked_experts.hpp"
#include "tp_comm.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>

namespace tqllm {
using namespace tqllm_cuda;

void Ds41Cuda::project(const Mat &w, const float *input, float *output, int n) {
    const float one = 1.f, zero = 0.f;
    cublasStatus_t status;
    if (!w.fmt) {
        const auto *weights = static_cast<const float *>(w.p);
        if (n <= 8) {
            common::mv_f32(weights, input, output, w.rows, w.cols, n, s());
            return;
        }
        status = cublasSgemm(blas.get(), CUBLAS_OP_T, CUBLAS_OP_N, w.rows, n, w.cols,
                             &one, weights, w.cols, input, w.cols, &zero, output, w.rows);
    } else {
        common::f32_to_half(input, input_half, n * w.cols, s());
        if (n <= w.fmt->max_matvec_cols()) {
            w.fmt->matvec_f32(w, input_half, output, n, s());
            return;
        }
        w.fmt->dequant_h(w, dequant_half, s());
        status = cublasGemmEx(blas.get(), CUBLAS_OP_T, CUBLAS_OP_N, w.rows, n, w.cols, &one,
                             dequant_half, CUDA_R_16F, w.cols, input_half, CUDA_R_16F, w.cols,
                             &zero, output, CUDA_R_32F, w.rows, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    }
    if (status != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error("deepseek41: projection GEMM failed with status " + std::to_string(status));
}

void Ds41Cuda::prepare(const Ds41Mhc &w, int n) {
    ds41_hc_pre(h, pre, x, cfg.hc_mult, cfg.hidden, n, s());
    common::rmsnorm(x, w.norm, x, nullptr, cfg.hidden, cfg.rms_eps, s(), n);
    project(w.fn.mat, h, mix, n);
    ds41_hc_mixes(h, mix, w.scale, w.base, pre, post, comb, cfg.hc_mult, cfg.hidden,
                  cfg.hc_sinkhorn_iters, cfg.rms_eps, cfg.hc_eps, n, s());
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

void Ds41Cuda::attention(const Ds41Layer &w, int layer, int pos, int n) {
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
        ds41_check(cudaMemsetAsync(topk_ids, 0, size_t(n) * cfg.indexer_top_k * sizeof(int), s()), "clearing indexer IDs");
        ds41_indexer_select(iq, iw, compressed[source].row(0, false, 0), candidates, candidates,
                            topk_ids, topk_counts, index_scores, block_max, ih, id, cfg.indexer_top_k,
                            cfg.candidate_block_size, cfg.candidate_top_k_blocks, candidate_source, masked,
                            ratio, pos, max_compressed, block_stride, n, s());
        lap(Ds41Prof::index);
    }
    const float *comp = source < 0 ? nullptr : compressed[source].row(0, true, 0);
    ds41_sparse_attn(q, w.sinks, ring, comp, topk_ids, topk_counts, attended, heads, D, cfg.sliding_window,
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

void Ds41Cuda::relay(const Ds41Cut &cut, bool send, int pos, int n) {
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
    transfer(h, size_t(n) * cfg.hc_mult * cfg.hidden * sizeof(float));
    transfer(pre, size_t(n) * cfg.hc_mult * sizeof(float));
    rows(cut.kv, true, cfg.head_dim);
    rows(cut.index_keys, false, cfg.indexer_head_dim);
    if (cut.topk) {
        transfer(topk_counts, size_t(n) * sizeof(int));
        transfer(topk_ids, size_t(n) * cfg.indexer_top_k * sizeof(int));
    }
    if (cut.candidates) transfer(candidates, size_t(n) * block_stride);
    tp->group_end();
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

}  // namespace tqllm
