#include "ds41_cuda_impl.hpp"

#include "common_kernels.cuh"
#include "ds41_kernels.cuh"
#include "moe_common.cuh"
#include "prefill_observer_cuda.hpp"
#include "quant_kernels.cuh"
#include "stacked_experts.hpp"
#include "tp_comm.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>

namespace tqllm {
using namespace tqllm_cuda;

namespace {
void f32_to_half_rows(const float *src, __half *dst, int rows, int width, cudaStream_t s) {
    if (rows <= 0 || width <= 0) return;
    const int step = std::max(1, std::numeric_limits<int>::max() / width);
    for (int d = 0; d < rows; d += step) {
        const int nd = std::min(step, rows - d);
        common::f32_to_half(src + size_t(d) * width, dst + size_t(d) * width, nd * width, s);
    }
}
void swiglu_clamp_rows(const float *g, const float *u, float *out, int rows, int width, float limit, cudaStream_t s) {
    if (rows <= 0 || width <= 0) return;
    const int step = std::max(1, std::numeric_limits<int>::max() / width);
    for (int d = 0; d < rows; d += step) {
        const int nd = std::min(step, rows - d);
        ds41_swiglu_clamp_f32_to_f32(g + size_t(d) * width, u + size_t(d) * width, out + size_t(d) * width,
                                     nd * width, limit, s);
    }
}

// Symmetric 1-byte cancel gate shared by forward() and prefill_layer_major().
// Rank 0 broadcasts exactly one byte per chunk/window (1 = cancel before NCCL, 0 = commit to relay);
// followers read it before posting NCCL recv. A predicate throw before ctl_send(1) leaves broadcast=false
// so the catch block shuts down TpComm instead of desynchronizing ranks.
struct Ds41CancelGate {
    TpComm *tp = nullptr;
    bool enabled = false;
    bool sent = false;
    bool broadcast = false;

    void check() {
        if (!enabled || (tp && tp->rank() != 0)) return;
        if (!prefill_cancelled()) return;
        if (tp && !sent) {
            const uint8_t f = 1;
            tp->ctl_send(&f, 1);
            sent = true;
        }
        broadcast = true;
        throw PrefillCancelled();
    }
    void commit() {
        check();
        if (enabled && tp && tp->rank() == 0 && !sent) {
            const uint8_t f = 0;
            tp->ctl_send(&f, 1);
            sent = true;
        }
    }
    void follow() {
        if (!enabled || !tp || tp->rank() == 0) return;
        uint8_t cancelled = 0;
        tp->ctl_recv(&cancelled, 1);
        if (cancelled) {
            broadcast = true;
            throw PrefillCancelled();
        }
    }
};
}  // namespace

void Ds41Cuda::finish_prefill_cancel(bool broadcast) {
    if (!broadcast) {
        if (tp) tp->shutdown();
        return;
    }
    const cudaError_t err = s() ? cudaStreamSynchronize(s()) : cudaSuccess;
    if (err != cudaSuccess) {
        if (tp) tp->shutdown();
        ds41_check(err, "synchronizing CUDA stream after prefill cancel");
    }
    valid = false;
    generated.clear();
    cached_tokens.clear();
    first_logits_ready = false;
}

bool Ds41Cuda::dequant_once(const Mat &w) {
    if (!w.fmt) return false;
    w.fmt->dequant_h(w, dequant_half, s());
    dequant_owner = w.p;
    return true;
}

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
        if (size_t(w.cols) > input_half_elems)
            throw std::runtime_error("deepseek41: projection width exceeds input_half buffer");
        if (!already_dequantized && n <= w.fmt->max_matvec_cols()) {
            common::f32_to_half(input, input_half, n * w.cols, s());
            w.fmt->matvec_f32(w, input_half, output, n, s());
            return;
        }
        if (already_dequantized) {
            if (dequant_owner != w.p)
                throw std::logic_error("deepseek41: dequant_half does not hold the requested matrix");
        } else {
            dequant_once(w);
        }
        const int step = int(std::min<size_t>(input_half_elems / size_t(w.cols),
                                              size_t(std::numeric_limits<int>::max() / std::max(1, w.cols))));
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

void Ds41Cuda::prepare_into(const Ds41Mhc &w, const float *h_in, float *pre_io, float *x_out, float *mix_out,
                            float *post_out, float *comb_out, int n) {
    ds41_hc_pre(h_in, pre_io, x_out, cfg.hc_mult, cfg.hidden, n, s());
    common::rmsnorm(x_out, w.norm, x_out, nullptr, cfg.hidden, cfg.rms_eps, s(), n);
    project(w.fn.mat, h_in, mix_out, n);
    ds41_hc_mixes(h_in, mix_out, w.scale, w.base, pre_io, post_out, comb_out, cfg.hc_mult, cfg.hidden,
                  cfg.hc_sinkhorn_iters, cfg.rms_eps, cfg.hc_eps, n, s());
}

void Ds41Cuda::prepare_at(const Ds41Mhc &w, const float *h_in, float *pre_io, float *post_out, float *comb_out, int n) {
    prepare_into(w, h_in, pre_io, x, mix, post_out, comb_out, n);
}

void Ds41Cuda::prepare(const Ds41Mhc &w, int n) {
    prepare_at(w, h, pre, post, comb, n);
}

void Ds41Cuda::compress_into(const Ds41Layer &w, int layer, const float *freq, int pos, int n,
                             const float *x_in, float *vals, float *gates, float *lat, float *ik_out) {
    const int ratio = cfg.compress_ratios[layer], D = cfg.head_dim, ik_dim = cfg.indexer_head_dim;
    const int row = pos / ratio, count = (pos + n) / ratio - row;
    if (ratio == 2) {
        project(w.compressor.mat, x_in, vals, n);
        project(w.compressor_gate.mat, x_in, gates, n);
        ds41_compress_pairs(vals, gates, pending_values[layer], pending_gates[layer], pos % 2, lat, D, n, s());
        if ((pos + n) % 2) {
            const size_t last = size_t(n - 1) * D, bytes = size_t(D) * sizeof(float);
            ds41_check(cudaMemcpyAsync(pending_values[layer], vals + last, bytes, cudaMemcpyDeviceToDevice, s()),
                       "saving pending compressor values");
            ds41_check(cudaMemcpyAsync(pending_gates[layer], gates + last, bytes, cudaMemcpyDeviceToDevice, s()),
                       "saving pending compressor gates");
        }
    } else {
        project(w.compressor.mat, x_in, lat, n);
    }
    if (!count) return;
    common::rmsnorm(lat, w.compressor_norm, lat, nullptr, D, cfg.rms_eps, s(), count);
    project(w.ik.mat, lat, ik_out, count);
    common::rmsnorm(ik_out, w.ik_norm, ik_out, nullptr, ik_dim, cfg.rms_eps, s(), count);
    ds41_rope_tail(ik_out, 1, ik_dim, cfg.rope_dim, freq, row * ratio, ratio, false, count, s());
    ds41_rope_tail(lat, 1, D, cfg.rope_dim, freq, row * ratio, ratio, false, count, s());
    if (reference_quant) {
        ds41_fp4_round(ik_out, count, ik_dim, 32, false, s());
        ds41_fp4_round(lat, count, D, 16, true, s());
    }
    const auto &cache = compressed[layer];
    ds41_ckv_write(lat, ik_out, cache.row(0, true, 0), cache.row(0, false, 0), D, ik_dim, row, count, s());
}

void Ds41Cuda::compress(const Ds41Layer &w, int layer, const float *freq, int pos, int n) {
    compress_into(w, layer, freq, pos, n, x, comp_values, comp_gates, latent, ik);
}

void Ds41Cuda::index_select_window(const Ds41Layer &w, int layer, const float *freq, int wpos, int n,
                                   const float *x_in, const float *qr_in, float *iw_out,
                                   int *tk_ids, int *tk_counts, uint8_t *cand) {
    const int ratio = cfg.compress_ratios[layer], source = cfg.kv_src_of[layer], rd = cfg.rope_dim;
    const bool candidate_source = layer == cfg.candidate_source_layer;
    const bool masked = cfg.candidate_source_layer >= 0 && layer > cfg.candidate_source_layer;
    const int ih = cfg.indexer_heads, id = cfg.indexer_head_dim;
    const int max_visible = (wpos + n) / ratio;
    const bool need_iq = max_visible && (candidate_source || max_visible > cfg.indexer_top_k);
    bool pre_dq = false;
    lap(Ds41Prof::attn);
    if (need_iq) {
        project(w.iw.mat, x_in, iw_out, n);
        ds41_scale_f32(iw_out, 1.f / (std::sqrt(float(id)) * std::sqrt(float(ih))), n * ih, s());
        pre_dq = dequant_once(w.iq.mat);
    }
    ds41_check(cudaMemsetAsync(tk_ids, 0, size_t(n) * cfg.indexer_top_k * sizeof(int), s()), "clearing indexer IDs");
    for (int d = 0; d < n; d += chunk) {
        const int nd = std::min(chunk, n - d);
        const int mv = (wpos + d + nd) / ratio;
        if (need_iq && mv && (candidate_source || mv > cfg.indexer_top_k)) {
            project_with_dequant(w.iq.mat, qr_in + size_t(d) * cfg.q_lora_rank, iq, nd, pre_dq);
            ds41_rope_tail(iq, ih, id, rd, freq, wpos + d, 1, false, nd, s());
            if (reference_quant) ds41_fp4_round(iq, nd * ih, id, 32, false, s());
        }
        for (int g = 0; g < nd; g += index_group) {
            const int ng = std::min(index_group, nd - g);
            uint8_t *cand_g = cand ? cand + size_t(d + g) * block_stride : nullptr;
            ds41_indexer_select(iq + size_t(g) * ih * id, iw_out + size_t(d + g) * ih,
                                compressed[source].row(0, false, 0), cand_g, cand_g,
                                tk_ids + size_t(d + g) * cfg.indexer_top_k, tk_counts + d + g,
                                index_scores, block_max, ih, id, cfg.indexer_top_k,
                                cfg.candidate_block_size, cfg.candidate_top_k_blocks,
                                candidate_source, masked, ratio, wpos + d + g,
                                max_compressed, block_stride, ng, s());
        }
    }
    lap(Ds41Prof::index);
}

void Ds41Cuda::attention_output_at(const Ds41Layer &w, const float *freq, int pos, int n,
                                   float *att, float *mid, float *gin, float *gout, float *y_out) {
    const int D = cfg.head_dim, heads = cfg.n_heads, rd = cfg.rope_dim;
    ds41_rope_tail(att, heads, D, rd, freq, pos, 1, true, n, s());
    const int groups = cfg.o_groups, width = heads * D / groups, rank = cfg.o_lora_rank;
    if (reference_quant) ds41_fp8_round(att, n * groups, width, s());
    if (groups == 1) {
        project(w.oa.mat, att, mid, n);
    } else {
        for (int group = 0; group < groups; ++group) {
            common::gather_cols(att, heads * D, group * width, width, n, gin, s());
            project(w.oa.groups[group], gin, gout, n);
            ds41_scatter_cols(gout, rank, groups * rank, group * rank, n, mid, s());
        }
    }
    project(w.ob.mat, mid, y_out, n);
}

void Ds41Cuda::hc_post_window(const float *y_in, float *h_io, const float *post_in, const float *comb_in, int n) {
    const int H = cfg.hidden, hc = cfg.hc_mult;
    for (int d = 0; d < n; d += chunk) {
        const int nd = std::min(chunk, n - d);
        float *hd = h_io + size_t(d) * hc * H;
        ds41_hc_post(y_in + size_t(d) * H, hd, post_in + size_t(d) * hc,
                     comb_in + size_t(d) * hc * hc, h_next, hc, H, nd, s());
        ds41_check(cudaMemcpyAsync(hd, h_next, size_t(nd) * hc * H * sizeof(float),
                                   cudaMemcpyDeviceToDevice, s()), "updating layer-major state");
    }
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
    if (cfg.is_topk_source(layer)) index_select_window(w, layer, freq, pos, n, x, qr, iw, tk_ids, tk_counts, cand);
    const float *comp = source < 0 ? nullptr : compressed[source].row(0, true, 0);
    ds41_sparse_attn(q, w.sinks, ring, comp, tk_ids, tk_counts, attended, heads, D, cfg.sliding_window,
                     ring_rows, pos, cfg.indexer_top_k, 1.f / std::sqrt(float(D)), source >= 0, n, s(),
                     n == 1 ? attn_split_buf : nullptr, n == 1 ? kDs41AttnSplits : 0);
    attention_output_at(w, freq, pos, n, attended, o_mid, group_input, group_output, y);
}

void Ds41Cuda::attention(const Ds41Layer &w, int layer, int pos, int n) {
    attention_at(w, layer, pos, n, topk_ids, topk_counts, candidates);
}

void Ds41Cuda::seed_route_trace(uint32_t pos) noexcept {
    route_trace.seed_pending = false;
    try {
        for (int l = lo; bank && l < hi && route_trace.on; ++l) {
            if (local[l - lo].float_experts[0].p) continue;
            const auto st = bank->route_state(l - lo);
            route_trace.seed(l, pos, int(st.slots.size()), st.expert_bytes, st.by_heat, st.clock,
                             st.slots.data(), st.ages.data(), st.history.data(), cfg.n_experts);
        }
    } catch (const std::exception &e) {
        route_trace.disable(e.what());
    }
}

std::vector<int> Ds41Cuda::prepare_traced_experts(int layer, int pos, const std::vector<int> &ids, bool is_prefill) {
    if (!is_prefill && route_trace.seed_pending) seed_route_trace(pos);
    const int l = layer - lo;
    auto slots = bank->prepare(l, ids);
    // prepare() has submitted the expert uploads. Record to memory while those copies can run.
    if (!route_trace.on) return slots;
    try {
        const auto &missed = bank->last_missed();
        uint32_t requests = 0, misses = 0;
        for (size_t i = 0; i < ids.size(); ++i) {
            const auto end = ids.begin() + i;
            if (std::find(ids.begin(), end, ids[i]) != end) continue;
            ++requests;
            misses += missed[i];
        }
        const size_t bytes = bank->bank_layout(l).block * misses;
        route_trace.routes(is_prefill, layer, pos, 1, bank->slots(l), requests, misses, bytes,
                           ids.data(), ids.size(), missed.data());
    } catch (const std::exception &e) {
        route_trace.disable(e.what());
    }
    return slots;
}

void Ds41Cuda::trace_unbanked_layer(int layer, int pos, int n, const int *device_ids, bool is_prefill) noexcept {
    try {
        host_experts.resize(size_t(n) * cfg.n_experts_used);
        if (cudaMemcpyAsync(host_experts.data(), device_ids, host_experts.size() * sizeof(int),
                            cudaMemcpyDeviceToHost, s()) != cudaSuccess ||
            cudaStreamSynchronize(s()) != cudaSuccess)
            return route_trace.disable("reading unbanked router IDs failed");
        const auto count = uint32_t(host_experts.size());
        route_trace.routes(is_prefill, layer, pos, n, 0, count, 0, 0, host_experts.data(), count);
    } catch (const std::exception &e) {
        route_trace.disable(e.what());
    }
}

void Ds41Cuda::trace_prefill_layer(int layer, int pos, int n, const std::vector<int> &ids,
                                  const ExpertCacheStats &before) noexcept {
    const auto after = cache_stats();
    const uint64_t misses = after.misses - before.misses;
    route_trace.routes(true, layer, pos, n, bank->slots(layer - lo),
                       uint32_t(after.hits - before.hits + misses), uint32_t(misses),
                       after.transfer_bytes - before.transfer_bytes, ids.data(), size_t(n) * cfg.n_experts_used);
}

void Ds41Cuda::moe(const Ds41Layer &w, int layer, int pos, int n, bool is_prefill) {
    const int H = cfg.hidden, F = cfg.ff_exp, K = cfg.n_experts_used;
    const float limit = cfg.swiglu_clamp_exp[layer];
    const float *shared_output = nullptr;
    project(w.router.mat, x, route_scores, n);
    moe_common::route_sqrt_softplus(route_scores, w.router_bias, expert_ids, route_weights, cfg.n_experts,
                                    K, cfg.expert_weights_norm, cfg.expert_weights_scale, s(), n);

    // Fast decode path (n == 1, quantized expert bank): overlap shared expert + resident VRAM hits
    // on compute stream s() with CPU repack + PCIe H2D DMA on miss_stream.
    if (n == 1 && !w.float_experts[0].p) {
        ds41_check(cudaMemcpyAsync(pinned_experts, expert_ids, size_t(K) * sizeof(int),
                                  cudaMemcpyDeviceToHost, s()), "reading routed experts");
        ds41_check(cudaEventRecord(route_ev.get(), s()), "recording router event");
        if (cfg.n_expert_shared) {
            project(w.shared_gate.mat, x, gate_f, 1);
            project(w.shared_up.mat, x, up_f, 1);
            ds41_swiglu_clamp_f32_to_f32(gate_f, up_f, act_f, F * cfg.n_expert_shared, cfg.swiglu_clamp_shexp[layer], s());
            project(w.shared_down.mat, act_f, shared, 1);
            shared_output = shared;
        }
        common::f32_to_half(x, expert_input, H, s());
        ds41_check(cudaEventSynchronize(route_ev.get()), "waiting for routed experts");
        lap(Ds41Prof::route);

        const int local_layer = layer - lo;
        const std::vector<int> req_ids(pinned_experts, pinned_experts + K);
        if (prof.on) {
            auto unique = req_ids;
            std::sort(unique.begin(), unique.end());
            prof.chunk.unique += uint64_t(std::unique(unique.begin(), unique.end()) - unique.begin());
            prof.chunk.waves += 1;
            prof.chunk.requested += unique.size();
        }
        const auto slots = route_trace.on && (!is_prefill || route_trace.prefill)
            ? prepare_traced_experts(layer, pos, req_ids, is_prefill)
            : bank->prepare(local_layer, req_ids);
        const auto &missed = bank->last_missed();
        int *slot_buf = pinned_slots + size_t(local_layer) * K;
        int *asg_buf = pinned_asg + size_t(local_layer) * K;
        int n_hit = 0, n_miss = 0;
        for (int k = 0; k < K; ++k) {
            if (missed[size_t(k)]) ++n_miss;
            else ++n_hit;
        }
        const auto g = bank->gate(), u = bank->up(), d = bank->down();
        if (n_hit > 0 && n_miss > 0) {
            int hi_i = 0, mi_i = n_hit;
            for (int k = 0; k < K; ++k) {
                if (missed[size_t(k)]) {
                    slot_buf[mi_i] = slots[size_t(k)];
                    asg_buf[mi_i] = k;
                    ++mi_i;
                } else {
                    slot_buf[hi_i] = slots[size_t(k)];
                    asg_buf[hi_i] = k;
                    ++hi_i;
                }
            }
            ds41_check(cudaMemcpyAsync(expert_ids, slot_buf, size_t(K) * sizeof(int),
                                      cudaMemcpyHostToDevice, s()), "uploading split expert slot IDs");
            ds41_check(cudaMemcpyAsync(decode_asg_ids, asg_buf, size_t(K) * sizeof(int),
                                      cudaMemcpyHostToDevice, s()), "uploading split expert assignment IDs");
            auto project_assignments = [&](int offset, int count) {
                const int *slot_ids = expert_ids + offset;
                g.fmt->expert_matvec(g, expert_input, gate_b, F, slot_ids, 1, count, false, s());
                u.fmt->expert_matvec(u, expert_input, up_b, F, slot_ids, 1, count, false, s());
                moe_common::swiglu_clamp_bf16(gate_b, up_b, expert_act, count * F, limit, s());
                d.fmt->expert_matvec(d, expert_act, decode_tmp_b, H, slot_ids, 1, count, true, s());
                ds41_scatter_rows_bf16(decode_tmp_b, decode_asg_ids + offset, down_b, count, H, s());
            };
            project_assignments(0, n_hit);
            bank->wait_misses();
            lap(Ds41Prof::load);
            project_assignments(n_hit, n_miss);
            moe_common::moe_sum(down_b, route_weights, shared_output, y, K, H, s(), 1);
            lap(Ds41Prof::expert);
        } else {
            std::copy_n(slots.data(), K, slot_buf);
            ds41_check(cudaMemcpyAsync(expert_ids, slot_buf, size_t(K) * sizeof(int),
                                      cudaMemcpyHostToDevice, s()), "uploading expert slot IDs");
            if (n_miss > 0) bank->wait_misses();
            lap(Ds41Prof::load);
            g.fmt->expert_matvec(g, expert_input, gate_b, F, expert_ids, 1, K, false, s());
            u.fmt->expert_matvec(u, expert_input, up_b, F, expert_ids, 1, K, false, s());
            moe_common::swiglu_clamp_bf16(gate_b, up_b, expert_act, K * F, limit, s());
            d.fmt->expert_matvec(d, expert_act, down_b, H, expert_ids, 1, K, true, s());
            moe_common::moe_sum(down_b, route_weights, shared_output, y, K, H, s(), 1);
            lap(Ds41Prof::expert);
        }
        return;
    }

    if (cfg.n_expert_shared) {
        project(w.shared_gate.mat, x, gate_f, n);
        project(w.shared_up.mat, x, up_f, n);
        ds41_swiglu_clamp_f32_to_f32(gate_f, up_f, act_f, n * F * cfg.n_expert_shared, cfg.swiglu_clamp_shexp[layer], s());
        project(w.shared_down.mat, act_f, shared, n);
        shared_output = shared;
    }
    if (w.float_experts[0].p) {
        const auto &m = w.float_experts;
        moe_common::expert_matvec_f32(static_cast<const float *>(m[0].p), x, gate_f, F, H, expert_ids, n, K, false, s());
        moe_common::expert_matvec_f32(static_cast<const float *>(m[1].p), x, up_f, F, H, expert_ids, n, K, false, s());
        ds41_swiglu_clamp_f32_to_f32(gate_f, up_f, act_f, n * K * F, limit, s());
        moe_common::expert_matvec_f32(static_cast<const float *>(m[2].p), act_f, down_f, H, F, expert_ids, n, K, true, s());
        moe_common::moe_sum(down_f, route_weights, shared_output, y, K, H, s(), n);
        if (route_trace.on && (!is_prefill || route_trace.prefill))
            trace_unbanked_layer(layer, pos, n, expert_ids, is_prefill);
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
    const auto before = route_trace.prefill ? cache_stats() : ExpertCacheStats{};
    for (const auto &wave : waves) {
        const int first = wave.first, count = wave.tokens;
        const auto begin = host_experts.begin() + first * K;
        const auto slots = bank->prepare(local_layer, {begin, begin + count * K});
        std::copy(slots.begin(), slots.end(), host_slots.begin() + first * K);
        int *wave_ids = expert_ids + first * K;
        ds41_check(cudaMemcpyAsync(wave_ids, host_slots.data() + first * K, slots.size() * sizeof(int),
                                  cudaMemcpyHostToDevice, s()), "uploading expert slot IDs");
        bank->wait_misses();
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
    if (route_trace.prefill) trace_prefill_layer(layer, pos, n, host_experts, before);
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

uint32_t Ds41Cuda::forward(const uint32_t *ids, int pos, int n, bool sample, float *capture, bool is_prefill) {
    const int H = cfg.hidden, hc = cfg.hc_mult;
    valid = false;
    Ds41CancelGate gate{tp.get(), is_prefill};
    try {
        if (pos == 0) history.clear();
        if (lo == 0) {
            gate.check();
            if (n == 1 && pinned_embed) {
                const int64_t row = int64_t(ids[0]);
                embedding.gather_f32(&row, 1, pinned_embed, reference_quant);
                for (int c = 1; c < hc; ++c) std::copy_n(pinned_embed, H, pinned_embed + size_t(c) * H);
                ds41_check(cudaMemcpyAsync(h, pinned_embed, size_t(hc) * H * sizeof(float),
                                          cudaMemcpyHostToDevice, s()), "uploading decode embedding");
            } else {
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
            }
            ds41_init_pre(pre, hc, n, s());
            lap(Ds41Prof::embed);
        } else {
            gate.follow();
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
            gate.check();
            const auto &w = local[l - lo];
            if (w.engram_gate) {
                const int cols = cfg.engram_cols, count = n * cols;
                const int eidx = cfg.engram_index(l);
                if (n == 1 && pinned_engram) {
                    float *ebuf = pinned_engram + size_t(eidx) * size_t(cols) * size_t(cfg.engram_head_dim);
                    engram.gather_f32(hashes.data() + size_t(eidx) * count, count, ebuf, reference_quant);
                    ds41_check(cudaMemcpyAsync(engram_input, ebuf, size_t(count) * cfg.engram_head_dim * sizeof(float),
                                              cudaMemcpyHostToDevice, s()), "uploading decode Engram rows");
                } else {
                    engram.gather_f32(hashes.data() + size_t(eidx) * count, count, host_rows.data(), reference_quant);
                    ds41_check(cudaMemcpyAsync(engram_input, host_rows.data(), size_t(count) * cfg.engram_head_dim * sizeof(float),
                                              cudaMemcpyHostToDevice, s()), "uploading Engram rows");
                    synchronize();
                }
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
            moe(w, l, pos, n, is_prefill);
            ds41_hc_post(y, h, post, comb, h_next, hc, H, n, s());
            std::swap(h, h_next);
            lap(Ds41Prof::expert);
            if (capture && l + 1 < cfg.n_layer) {
                ds41_hc_pre(h, pre, x, hc, H, 1, s());
                ds41_check(cudaMemcpyAsync(capture + size_t(l) * H, x, H * sizeof(float), cudaMemcpyDeviceToHost, s()),
                           "capturing hidden state");
            }
        }
        gate.commit();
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
        record_cached(ids, uint32_t(pos), n);
        valid = true;
        return uint32_t(next);
    } catch (const PrefillCancelled &) {
        finish_prefill_cancel(gate.broadcast);
        throw;
    } catch (...) {
        valid = false;
        cached_tokens.clear();
        if (tp) tp->shutdown();
        throw;
    }
}

Ds41PrefillWork &Ds41Cuda::ensure_prefill_work() {
    if (pf_work && pf_work->win_cap == pf_window) return *pf_work;
    const int H = cfg.hidden, hc = cfg.hc_mult, F = cfg.ff_exp, K = cfg.n_experts_used, E = cfg.n_experts;
    const int D = cfg.head_dim, heads = cfg.n_heads;
    const int win_cap = pf_window;
    const int max_slots = bank->slots();
    auto w = std::make_unique<Ds41PrefillWork>();
    w->stream = s();
    w->win_cap = win_cap;
    w->batch_cap = std::min(kDs41BatchAssign, win_cap * K);
    w->tiles_cap = max_slots + w->batch_cap;
    w->attn_chunk = std::min(win_cap, kDs41AttnChunk);
    w->h = w->alloc(size_t(win_cap) * hc * H);
    w->pre = w->alloc(size_t(win_cap) * hc);
    w->post = w->alloc(size_t(win_cap) * hc);
    w->comb = w->alloc(size_t(win_cap) * hc * hc);
    w->mix = w->alloc(size_t(win_cap) * hc * (2 + hc));
    w->y = w->alloc(size_t(win_cap) * H);
    w->qr = w->alloc(size_t(win_cap) * cfg.q_lora_rank);
    w->kv = w->alloc(size_t(win_cap) * D);
    w->route_scores = w->alloc(size_t(win_cap) * E);
    w->iw = w->alloc(size_t(win_cap) * cfg.indexer_heads);
    w->q_floats = size_t(w->attn_chunk) * heads * D;
    w->attended_floats = size_t(w->attn_chunk) * heads * D;
    w->q = w->alloc(w->q_floats);
    w->attended = w->alloc(w->attended_floats);
    w->o_mid = w->alloc(size_t(w->attn_chunk) * cfg.o_groups * cfg.o_lora_rank);
    w->group_in = w->alloc(size_t(w->attn_chunk) * heads * D / cfg.o_groups);
    w->group_out = w->alloc(size_t(w->attn_chunk) * cfg.o_lora_rank);
    w->xh = w->alloc<__half>(size_t(win_cap) * H);
    w->down_b = w->alloc<__nv_bfloat16>(size_t(win_cap) * K * H);
    w->ids = w->alloc<int>(size_t(win_cap) * K);
    w->weights = w->alloc(size_t(win_cap) * K);
    w->topk_ids = w->alloc<int>(size_t(win_cap) * cfg.indexer_top_k);
    w->topk_counts = w->alloc<int>(size_t(win_cap));
    w->cand = block_stride ? w->alloc<uint8_t>(size_t(win_cap) * block_stride) : nullptr;
    w->batch_xh = w->alloc<__half>(size_t(w->batch_cap) * H);
    w->batch_gate_b = w->alloc<__nv_bfloat16>(size_t(w->batch_cap) * F);
    w->batch_up_b = w->alloc<__nv_bfloat16>(size_t(w->batch_cap) * F);
    w->batch_act = w->alloc<__half>(size_t(w->batch_cap) * F);
    w->batch_down_b = w->alloc<__nv_bfloat16>(size_t(w->batch_cap) * H);
    w->d_counts = w->alloc<int>(size_t(max_slots));
    w->d_tok_of = w->alloc<int>(size_t(w->batch_cap));
    w->d_asg_of = w->alloc<int>(size_t(w->batch_cap));
    w->d_tiles = w->alloc<int2>(size_t(w->tiles_cap));
    if (H % 128 == 0) w->mq_x = w->alloc<uint8_t>(mmq_act_bytes(w->batch_cap, H));
    if (F % 128 == 0) w->mq_a = w->alloc<uint8_t>(mmq_act_bytes(w->batch_cap, F));
    for (int b = 0; b < 2; ++b)
        ds41_check(cudaEventCreateWithFlags(&w->meta_ev[b], cudaEventDisableTiming), "creating prefill metadata event");
    w->h_all_ids.resize(size_t(win_cap) * K);
    w->buckets.resize(static_cast<size_t>(E));
    pf_work = std::move(w);
    return *pf_work;
}

uint32_t Ds41Cuda::prefill_layer_major(const uint32_t *ids, int pos, int total, bool sample, uint32_t cached) {
    const int H = cfg.hidden, hc = cfg.hc_mult, F = cfg.ff_exp, K = cfg.n_experts_used, E = cfg.n_experts;
    const int D = cfg.head_dim, heads = cfg.n_heads;
    const int win_cap = std::min(total, pf_window);
    const uint32_t full_total = cached + uint32_t(total);
    uint32_t final_next = 0;
    Ds41CancelGate gate{tp.get(), true};
    try {
    Ds41PrefillWork &pf = ensure_prefill_work();
    auto &h_all_ids = pf.h_all_ids;
    auto &buckets = pf.buckets;

    for (int off = 0, widx = 0; off < total; off += win_cap, ++widx) {
        const int n = std::min(win_cap, total - off);
        const int wpos = pos + off;
        const bool is_last = off + n == total;
        if (prof.on) prof.begin_chunk(cache_stats());
        valid = false;
        gate = Ds41CancelGate{tp.get(), true};
            if (wpos == 0) history.clear();
            if (lo == 0) {
                gate.check();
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
                gate.follow();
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
                gate.check();
                const auto &w = local[l - lo];
                const int local_layer = l - lo;
                if (w.engram_gate) {
                    const int cols = cfg.engram_cols;
                    const int64_t *layer_hashes = hashes.data() + size_t(cfg.engram_index(l)) * size_t(n) * cols;
                    const bool pre_dq = dequant_once(w.engram.mat);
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

                // Attention sublayer Pass 1: full-window mHC prepare, qa, kv, compress, and indexer.
                const int ratio = cfg.compress_ratios[l], source = cfg.kv_src_of[l], rd = cfg.rope_dim;
                const float *freq = ratio ? compressed_freq : window_freq;
                prepare_into(w.attn, pf.h, pf.pre, pf.y, pf.mix, pf.post, pf.comb, n);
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
                        compress_into(w, l, freq, wpos, n, pf.y, pf.q, pf.attended, pf.q + size_t(n) * D, pf.attended);
                    } else {
                        for (int d = 0; d < n; d += chunk) {
                            const int nd = std::min(chunk, n - d);
                            compress_into(w, l, freq, wpos + d, nd, pf.y + size_t(d) * H,
                                          comp_values, comp_gates, latent, ik);
                        }
                    }
                }

                if (cfg.is_topk_source(l))
                    index_select_window(w, l, freq, wpos, n, pf.y, pf.qr, pf.iw, pf.topk_ids, pf.topk_counts, pf.cand);

                // Attention sublayer Pass 2: qb, SWA+sparse attention, oa, ob in super-chunks of pf.attn_chunk.
                float *ring = swa.row(local_layer, true, 0);
                const float *comp = source < 0 ? nullptr : compressed[source].row(0, true, 0);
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
                    attention_output_at(w, freq, wpos + d, ns, pf.attended, pf.o_mid, pf.group_in, pf.group_out,
                                        pf.y + size_t(d) * H);
                }
                hc_post_window(pf.y, pf.h, pf.post, pf.comb, n);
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
                        if (route_trace.prefill) trace_unbanked_layer(l, wpos + d, nd, expert_ids, true);
                    }
                    lap(Ds41Prof::expert);
                } else {
                // Full-window FFN prepare, router, FP16 routed input, and batched shared expert.
                prepare_into(w.ffn, pf.h, pf.pre, pf.y, pf.mix, pf.post, pf.comb, n);
                project(w.router.mat, pf.y, pf.route_scores, n);
                moe_common::route_sqrt_softplus(pf.route_scores, w.router_bias, pf.ids, pf.weights, E, K,
                                                cfg.expert_weights_norm, cfg.expert_weights_scale, s(), n);
                f32_to_half_rows(pf.y, pf.xh, n, H, s());
                if (cfg.n_expert_shared) {
                    const int sh_w = F * cfg.n_expert_shared;
                    const int sh_step = int(std::min(pf.q_floats, pf.attended_floats) / size_t(sh_w));
                    if (sh_step >= 1) {
                        for (int d = 0; d < n; d += sh_step) {
                            const int nd = std::min(sh_step, n - d);
                            project(w.shared_gate.mat, pf.y + size_t(d) * H, pf.q, nd);
                            project(w.shared_up.mat, pf.y + size_t(d) * H, pf.attended, nd);
                            swiglu_clamp_rows(pf.q, pf.attended, pf.q, nd, sh_w, cfg.swiglu_clamp_shexp[l], s());
                            project(w.shared_down.mat, pf.q, pf.y + size_t(d) * H, nd);
                        }
                    } else {
                        for (int d = 0; d < n; d += chunk) {
                            const int nd = std::min(chunk, n - d);
                            project(w.shared_gate.mat, pf.y + size_t(d) * H, gate_f, nd);
                            project(w.shared_up.mat, pf.y + size_t(d) * H, up_f, nd);
                            swiglu_clamp_rows(gate_f, up_f, act_f, nd, sh_w, cfg.swiglu_clamp_shexp[l], s());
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

                const auto before = route_trace.prefill ? cache_stats() : ExpertCacheStats{};
                for (size_t li = 0; li < lots.size(); ++li) {
                    gate.check();
                    const auto &lot = lots[li];
                    const auto phys = bank->prepare(local_layer, lot);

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
                    bank->wait_misses();
                    lap(Ds41Prof::load);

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
                if (route_trace.prefill) trace_prefill_layer(l, wpos, n, h_all_ids, before);
                // Deterministic reduction in fixed k = 0..K-1 order (bit-identical across bank sizes/residency).
                moe_common::moe_sum(pf.down_b, pf.weights, cfg.n_expert_shared ? pf.y : nullptr, pf.y, K, H, s(), n);
                }

                // Apply FFN mHC residual post across sub-chunks.
                hc_post_window(pf.y, pf.h, pf.post, pf.comb, n);
                lap(Ds41Prof::expert);
                if ((!tp || tp->rank() == 0) && prefill_observer) {
                    const uint32_t layer_done = cached + uint32_t(off) + uint32_t(uint64_t(n) * uint64_t(l - lo + 1) / uint64_t(cfg.n_layer));
                    prefill_completed(s(), layer_done, full_total, cached);
                }
            }

            gate.commit();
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
            // On single-GPU or after rank 0 received the final sampled logits from the last rank,
            // every rank has completed up to cached + off + n; on intermediate split windows keep layer-level progress.
            if (!tp || (tp->rank() == 0 && do_sample))
                prefill_completed(s(), cached + uint32_t(off + n), full_total, cached);
            synchronize();
            lap(Ds41Prof::head);
            if (tp && !tp->alive()) throw std::runtime_error("deepseek41: layer split lost a rank");
            position = uint32_t(wpos + n);
            record_cached(ids + off, uint32_t(wpos), n);
            valid = true;
            if (prof.on) prof.end_chunk(tp ? tp->rank() : 0, widx, wpos, n, cache_stats());
            if (do_sample) final_next = uint32_t(next);
    }
    } catch (const PrefillCancelled &) {
        finish_prefill_cancel(gate.broadcast);
        throw;
    } catch (...) {
        valid = false;
        cached_tokens.clear();
        if (tp) tp->shutdown();
        throw;
    }
    return final_next;
}

}  // namespace tqllm
