#include "ds41_cuda_impl.hpp"
#include "ds41_cuda_prefill_internal.hpp"
#include "ds41_dspark.hpp"

#include "common_kernels.cuh"
#include "device_free_cuda.hpp"
#include "ds41_kernels.cuh"
#include "expert_heat_policy.hpp"
#include "moe_common.cuh"
#include "prefill_observer_cuda.hpp"
#include "quant_kernels.cuh"
#include "tp_comm.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>
#include <thread>
#include <type_traits>

namespace tqllm {
using namespace tqllm_cuda;

namespace {
void swiglu_clamp_rows(const float *g, const float *u, float *out, int rows, int width, float limit, cudaStream_t s) {
    if (rows <= 0 || width <= 0) return;
    const int step = std::max(1, std::numeric_limits<int>::max() / width);
    for (int d = 0; d < rows; d += step) {
        const int nd = std::min(step, rows - d);
        ds41_swiglu_clamp_f32_to_f32(g + size_t(d) * width, u + size_t(d) * width, out + size_t(d) * width,
                                     nd * width, limit, s);
    }
}
void swiglu_clamp_rows_half(const float *g, const float *u, __half *out, int rows, int width, float limit, cudaStream_t s) {
    if (rows <= 0 || width <= 0) return;
    const int step = std::max(1, std::numeric_limits<int>::max() / width);
    for (int d = 0; d < rows; d += step) {
        const int nd = std::min(step, rows - d);
        ds41_swiglu_clamp_f32_to_half(g + size_t(d) * width, u + size_t(d) * width, out + size_t(d) * width,
                                      nd * width, limit, s);
    }
}


}  // namespace

void run_prefill_attn_sublayer(Ds41Cuda &e, const Ds41Layer &w, int l, int local_layer, int wpos, int n,
                               int attn_chunk, Ds41PrefillWork &pf, Ds41SuperSubProf *sub_prof,
                               Ds41CkvF16Cache *ckv_f16, const Ds41AttnLayerCache *layer_cache) {
    using Clock = std::chrono::steady_clock;
    auto sub_lap = [&](Clock::time_point &tp, double &acc) {
        if (!sub_prof) return;
        e.synchronize();
        const auto now = Clock::now();
        acc += std::chrono::duration<double, std::milli>(now - tp).count();
        tp = now;
    };
    Clock::time_point t_sub = sub_prof ? Clock::now() : Clock::time_point{};
    const int H = e.cfg.hidden, D = e.cfg.head_dim, heads = e.cfg.n_heads;
    const int ratio = e.cfg.compress_ratios[l], source = e.cfg.kv_src_of[l], rd = e.cfg.rope_dim;
    const float *freq = ratio ? e.compressed_freq : e.window_freq;
    e.prepare_into(w.attn, pf.h, pf.pre, pf.y, pf.mix, pf.post, pf.comb, n, false, pf.xh, pf.h_ss);
    auto gemm_half_in_dq = [&](const Mat &mat, const __half *w_dq, float *out) {
        const float one = 1.f, zero = 0.f;
        const cublasStatus_t st = cublasGemmEx(e.blas.get(), CUBLAS_OP_T, CUBLAS_OP_N, mat.rows, n, mat.cols, &one,
                                               w_dq, CUDA_R_16F, mat.cols, pf.xh, CUDA_R_16F, mat.cols, &zero,
                                               out, CUDA_R_32F, mat.rows, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
        if (st != CUBLAS_STATUS_SUCCESS)
            throw std::runtime_error("deepseek41: pre-dequantized attn GEMM failed with status " + std::to_string(st));
    };
    if (layer_cache && layer_cache->qa_dq && w.qa.mat.fmt && n > w.qa.mat.fmt->max_matvec_cols())
        gemm_half_in_dq(w.qa.mat, layer_cache->qa_dq, pf.qr);
    else
        e.project_with_half_in(w.qa.mat, pf.y, pf.xh, pf.qr, n);
    common::rmsnorm(pf.qr, w.qa_norm, pf.qr, nullptr, e.cfg.q_lora_rank, e.cfg.rms_eps, e.s(), n);
    if (layer_cache && layer_cache->kv_dq && w.kv.mat.fmt && n > w.kv.mat.fmt->max_matvec_cols())
        gemm_half_in_dq(w.kv.mat, layer_cache->kv_dq, pf.kv);
    else
        e.project_with_half_in(w.kv.mat, pf.y, pf.xh, pf.kv, n);
    common::rmsnorm(pf.kv, w.kv_norm, pf.kv, nullptr, D, e.cfg.rms_eps, e.s(), n);
    ds41_rope_tail(pf.kv, 1, D, rd, freq, wpos, 1, false, n, e.s());
    if (e.reference_quant) ds41_fp8_round(pf.kv, n, D, e.s());

    if (e.cfg.is_kv_source(l)) {
        const int ik_dim = e.cfg.indexer_head_dim;
        const size_t eff_q = size_t(std::min(n, attn_chunk)) * heads * D;
        const bool fit_comp = size_t(n) * size_t(2 * D) <= eff_q &&
                              size_t(n) * size_t(std::max(D, ik_dim)) <= eff_q;
        if (fit_comp) {
            e.compress_into(w, l, freq, wpos, n, pf.y, pf.q, pf.attended, pf.q + size_t(n) * D, pf.attended, pf.xh);
        } else {
            for (int d = 0; d < n; d += e.chunk) {
                const int nd = std::min(e.chunk, n - d);
                e.compress_into(w, l, freq, wpos + d, nd, pf.y + size_t(d) * H,
                                e.comp_values, e.comp_gates, e.latent, e.ik, pf.xh + size_t(d) * H);
            }
        }
    }

    int *tk_ids = (layer_cache && layer_cache->topk_ids) ? layer_cache->topk_ids : pf.topk_ids;
    int *tk_counts = (layer_cache && layer_cache->topk_counts) ? layer_cache->topk_counts : pf.topk_counts;
    if (e.cfg.is_topk_source(l)) {
        const Ds41IndexScratch idx_sc{
            pf.q, pf.q ? size_t(pf.attn_chunk) * size_t(heads) * size_t(D) : 0,
            pf.attended, pf.attended ? size_t(pf.attn_chunk) * size_t(heads) * size_t(D) : 0,
            reinterpret_cast<__half *>(pf.batch_slab), pf.batch_slab_halfs,
        };
        e.index_select_window(w, l, freq, wpos, n, pf.y, pf.qr, pf.iw, tk_ids, tk_counts, pf.cand,
                              pf.cand_stride, pf.xh, nullptr, 0, (pf.q && pf.attended) ? &idx_sc : nullptr);
    }
    const __half *comp_f16 = nullptr;
    if (source >= 0 && ckv_f16 && ckv_f16->buf && e.compact_ckv && e.reference_quant && D == 512) {
        const int need_rows = ratio > 0 ? (wpos + n) / ratio : 0;
        if (need_rows > 0 && need_rows <= ckv_f16->cap_rows) {
            if (ckv_f16->src != source) {
                ckv_f16->src = source;
                ckv_f16->valid_rows = 0;
            }
            if (need_rows > ckv_f16->valid_rows) {
                if (ds41_dequant_ckv_fp4_to_f16(e.compressed[source].row_raw(0, true, 0), ckv_f16->buf,
                                                ckv_f16->valid_rows, need_rows - ckv_f16->valid_rows, D, e.s())) {
                    ckv_f16->valid_rows = need_rows;
                }
            }
            if (ckv_f16->valid_rows >= need_rows) comp_f16 = ckv_f16->buf;
        }
    }
    if (sub_prof) sub_lap(t_sub, sub_prof->attn_pre_ms);

    const bool multi_attn = n > attn_chunk;
    const bool multi_oa = multi_attn || (e.cfg.o_groups > 1 && n > 1 &&
                                         size_t(n) * size_t(heads) * size_t(D) > e.input_half_elems);
    __half *dq_base = pf.dq_slab ? reinterpret_cast<__half *>(pf.dq_slab) : reinterpret_cast<__half *>(pf.batch_slab);
    size_t dq_cap = pf.dq_slab ? pf.dq_slab_halfs : pf.batch_slab_halfs;
    size_t dq_off = 0;
    auto alloc_dq = [&](size_t elems) -> __half * {
        const size_t aligned = (elems + 127u) & ~size_t(127u);
        if (dq_base && dq_off + aligned <= dq_cap) {
            __half *out = dq_base + dq_off;
            dq_off += aligned;
            return out;
        }
        return nullptr;
    };
    // Allocate contiguous oa_dq first (enables fused FP16/FP8 MQA + strided batched OA even on 2.5K-4K windows),
    // then ob_dq (enables fused mid_f16 OA->OB and keeps dense_i8's single-matrix weight cache resident on qb
    // across all attn_chunk iterations instead of thrashing qb/ob dequant_i8 every chunk).
    const __half *const *oa_dq_ptr = nullptr;
    std::vector<const __half *> oa_dq;
    bool oa_dq_contiguous = false;
    if (layer_cache && layer_cache->oa_dq) {
        oa_dq_ptr = layer_cache->oa_dq;
        oa_dq_contiguous = layer_cache->oa_dq_contiguous;
    } else if (multi_oa) {
        if (e.cfg.o_groups == 1) {
            if (w.oa.mat.fmt) {
                if (__half *p = alloc_dq(size_t(w.oa.mat.rows) * size_t(w.oa.mat.cols))) {
                    w.oa.mat.fmt->dequant_h(w.oa.mat, p, e.s());
                    oa_dq.push_back(p);
                }
            }
        } else {
            oa_dq.assign(size_t(e.cfg.o_groups), nullptr);
            const int g_width = heads * D / e.cfg.o_groups, g_rank = e.cfg.o_lora_rank;
            bool all_uniform_quant = true;
            for (int g = 0; g < e.cfg.o_groups; ++g) {
                const Mat &gm = w.oa.groups[g];
                if (!gm.fmt || gm.rows != g_rank || gm.cols != g_width) { all_uniform_quant = false; break; }
            }
            const size_t group_elems = size_t(g_rank) * size_t(g_width);
            __half *contig = all_uniform_quant ? alloc_dq(size_t(e.cfg.o_groups) * group_elems) : nullptr;
            if (contig) {
                for (int g = 0; g < e.cfg.o_groups; ++g) {
                    __half *p = contig + size_t(g) * group_elems;
                    w.oa.groups[g].fmt->dequant_h(w.oa.groups[g], p, e.s());
                    oa_dq[size_t(g)] = p;
                }
                oa_dq_contiguous = true;
            } else {
                for (int g = 0; g < e.cfg.o_groups; ++g) {
                    const Mat &gm = w.oa.groups[g];
                    if (!gm.fmt) continue;
                    if (__half *p = alloc_dq(size_t(gm.rows) * size_t(gm.cols))) {
                        gm.fmt->dequant_h(gm, p, e.s());
                        oa_dq[size_t(g)] = p;
                    }
                }
            }
        }
        if (!oa_dq.empty()) oa_dq_ptr = oa_dq.data();
    }
    const __half *ob_dq = (layer_cache && layer_cache->ob_dq) ? layer_cache->ob_dq : nullptr;
    if (!ob_dq && multi_attn && w.ob.mat.fmt) {
        __half *ob_dq_mut = alloc_dq(size_t(w.ob.mat.rows) * size_t(w.ob.mat.cols));
        if (ob_dq_mut) {
            w.ob.mat.fmt->dequant_h(w.ob.mat, ob_dq_mut, e.s());
            ob_dq = ob_dq_mut;
        }
    }
    const __half *qb_dq = (layer_cache && layer_cache->qb_dq) ? layer_cache->qb_dq : nullptr;
    const bool pre_qb = !qb_dq && multi_attn && w.qb.mat.fmt && !e.dense_i8_eligible(w.qb.mat, attn_chunk) &&
                        e.dequant_once(w.qb.mat);
    if (sub_prof) sub_lap(t_sub, sub_prof->attn_dq_ms);
    void *ring = e.swa.row_raw(local_layer, true, 0);
    const void *comp = source < 0 ? nullptr : e.compressed[source].row_raw(0, true, 0);
    for (int d = 0; d < n; d += attn_chunk) {
        const int ns = std::min(attn_chunk, n - d);
        if (qb_dq && w.qb.mat.fmt && ns > w.qb.mat.fmt->max_matvec_cols())
            e.project_with_half_weights(w.qb.mat, qb_dq, pf.qr + size_t(d) * e.cfg.q_lora_rank, pf.q, ns);
        else if (pre_qb && e.dequant_owner == w.qb.mat.p)
            e.project_with_dequant(w.qb.mat, pf.qr + size_t(d) * e.cfg.q_lora_rank, pf.q, ns, true);
        else
            e.project(w.qb.mat, pf.qr + size_t(d) * e.cfg.q_lora_rank, pf.q, ns);
        ds41_rope_tail(pf.q, heads, D, rd, freq, wpos + d, 1, false, ns, e.s());
        if (sub_prof) sub_lap(t_sub, sub_prof->attn_qb_ms);
        const int swa_step = (e.ring_rows >= int(e.capacity))
                                 ? ns
                                 : std::max(1, std::min(ns, e.ring_rows - e.cfg.sliding_window + 1));
        const bool can_fused_f16 = swa_step == ns && ns >= 256 && e.reference_quant && e.compact_ckv &&
                                   e.cfg.hidden >= 1024 && D == 512 && rd == 64 && heads >= 32 &&
                                   (heads % 32) == 0 && e.cfg.o_groups > 1 && oa_dq_contiguous &&
                                   oa_dq_ptr != nullptr && oa_dq_ptr[0] != nullptr;
        bool did_fused = false;
        if (can_fused_f16) {
            ds41_swa_write_ring(pf.kv + size_t(d) * D, ring, D, e.ring_rows, wpos + d, ns, e.s(), e.compact_ckv);
            did_fused = ds41_sparse_attn_mqa_tc_f16_fp8(
                pf.q, w.sinks, ring, comp, comp_f16, tk_ids + size_t(d) * e.cfg.indexer_top_k,
                tk_counts + d, reinterpret_cast<__half *>(pf.attended), freq, heads, D, rd,
                e.cfg.sliding_window, e.ring_rows, wpos + d, e.cfg.indexer_top_k,
                1.f / std::sqrt(float(D)), source >= 0, ns, e.s(), e.compact_ckv, e.compact_ckv);
        }
        if (!did_fused) {
            for (int sub = 0; sub < ns; sub += swa_step) {
                const int nsub = std::min(swa_step, ns - sub);
                const bool fast_fp16 = nsub >= 256 && e.reference_quant && e.compact_ckv && e.cfg.hidden >= 1024;
                ds41_swa_write_ring(pf.kv + size_t(d + sub) * D, ring, D, e.ring_rows, wpos + d + sub, nsub, e.s(),
                                    e.compact_ckv);
                if (comp_f16 && D == 512 && e.compact_ckv &&
                    ds41_sparse_attn_mqa_tc(pf.q + size_t(sub) * heads * D, w.sinks, ring, comp,
                                            tk_ids + size_t(d + sub) * e.cfg.indexer_top_k,
                                            tk_counts + d + sub, pf.attended + size_t(sub) * heads * D, heads, D,
                                            e.cfg.sliding_window, e.ring_rows, wpos + d + sub, e.cfg.indexer_top_k,
                                            1.f / std::sqrt(float(D)), source >= 0, nsub, e.s(), e.compact_ckv,
                                            e.compact_ckv, fast_fp16, comp_f16)) {
                    continue;
                }
                ds41_sparse_attn(pf.q + size_t(sub) * heads * D, w.sinks, ring, comp,
                                 tk_ids + size_t(d + sub) * e.cfg.indexer_top_k, tk_counts + d + sub,
                                 pf.attended + size_t(sub) * heads * D, heads, D, e.cfg.sliding_window,
                                 e.ring_rows, wpos + d + sub, e.cfg.indexer_top_k,
                                 1.f / std::sqrt(float(D)), source >= 0, nsub, e.s(), nullptr, 0,
                                 e.compact_ckv, e.compact_ckv, nullptr, fast_fp16);
            }
        }
        if (sub_prof) sub_lap(t_sub, sub_prof->attn_mqa_ms);
        e.attention_output_at(w, freq, wpos + d, ns, pf.attended, pf.o_mid, pf.group_in, pf.group_out,
                              pf.y + size_t(d) * H, oa_dq_ptr, ob_dq,
                              oa_dq_contiguous, nullptr, did_fused);
        if (sub_prof) sub_lap(t_sub, sub_prof->attn_out_ms);
    }
    e.hc_post_window(pf.y, pf.h, pf.post, pf.comb, n);
    if (sub_prof) sub_lap(t_sub, sub_prof->attn_out_ms);
    e.lap(Ds41Prof::attn);
}

void run_prefill_float_moe_sublayer(Ds41Cuda &e, const Ds41Layer &w, int l, int wpos, int n, Ds41PrefillWork &pf) {
    const int H = e.cfg.hidden, hc = e.cfg.hc_mult, F = e.cfg.ff_exp, K = e.cfg.n_experts_used, E = e.cfg.n_experts;
    const float limit = e.cfg.swiglu_clamp_exp[l];
    const auto &m = w.float_experts;
    for (int d = 0; d < n; d += e.chunk) {
        const int nd = std::min(e.chunk, n - d);
        e.prepare_at(w.ffn, pf.h + size_t(d) * hc * H, pf.pre + size_t(d) * hc,
                     pf.post + size_t(d) * hc, pf.comb + size_t(d) * hc * hc, nd);
        e.project(w.router.mat, e.x, e.route_scores, nd);
        moe_common::route_sqrt_softplus(e.route_scores, w.router_bias, e.expert_ids, e.route_weights, E, K,
                                        e.cfg.expert_weights_norm, e.cfg.expert_weights_scale, e.s(), nd);
        const float *shared_output = nullptr;
        if (e.cfg.n_expert_shared) {
            e.project(w.shared_gate.mat, e.x, e.gate_f, nd);
            e.project(w.shared_up.mat, e.x, e.up_f, nd);
            ds41_swiglu_clamp_f32_to_f32(e.gate_f, e.up_f, e.act_f, nd * F * e.cfg.n_expert_shared,
                                         e.cfg.swiglu_clamp_shexp[l], e.s());
            e.project(w.shared_down.mat, e.act_f, e.shared, nd);
            shared_output = e.shared;
        }
        moe_common::expert_matvec_f32(static_cast<const float *>(m[0].p), e.x, e.gate_f, F, H, e.expert_ids, nd, K,
                                      false, e.s());
        moe_common::expert_matvec_f32(static_cast<const float *>(m[1].p), e.x, e.up_f, F, H, e.expert_ids, nd, K,
                                      false, e.s());
        ds41_swiglu_clamp_f32_to_f32(e.gate_f, e.up_f, e.act_f, nd * K * F, limit, e.s());
        moe_common::expert_matvec_f32(static_cast<const float *>(m[2].p), e.act_f, e.down_f, H, F, e.expert_ids, nd,
                                      K, true, e.s());
        moe_common::moe_sum(e.down_f, e.route_weights, shared_output, pf.y + size_t(d) * H, K, H, e.s(), nd);
        if (e.route_trace.prefill) e.trace_unbanked_layer(l, wpos + d, nd, e.expert_ids, true);
    }
    e.hc_post_window(pf.y, pf.h, pf.post, pf.comb, n);
    e.lap(Ds41Prof::expert);
}

void run_prefill_shared_expert_sublayer(Ds41Cuda &e, const Ds41Layer &w, int l, int n, int attn_chunk,
                                        Ds41PrefillWork &pf) {
    if (!e.cfg.n_expert_shared) return;
    const int H = e.cfg.hidden, F = e.cfg.ff_exp, D = e.cfg.head_dim, heads = e.cfg.n_heads;
    const int sh_w = F * e.cfg.n_expert_shared;
    const size_t eff_q = size_t(std::min(n, attn_chunk)) * heads * D;
    const int sh_step = int(eff_q / size_t(sh_w));
    const bool use_q = sh_step >= 1;
    const int step = use_q ? sh_step : e.chunk;
    float *g_buf = use_q ? pf.q : e.gate_f;
    float *u_buf = use_q ? pf.attended : e.up_f;
    float *a_buf = use_q ? pf.q : e.act_f;
    for (int d = 0; d < n; d += step) {
        const int nd = std::min(step, n - d);
        const bool fast_sh_f16 =
            use_q && w.shared_gate.mat.fmt && w.shared_up.mat.fmt && w.shared_down.mat.fmt &&
            tqllm::has_mma_m16n8() && e.reference_quant && H >= 1024 &&
            e.dequant_half != nullptr && size_t(sh_w) * size_t(H) <= e.dequant_half_elems &&
            size_t(nd) * size_t(sh_w) <= e.input_half_elems &&
            nd > w.shared_gate.mat.fmt->fused_gemm_cols() &&
            nd > w.shared_up.mat.fmt->fused_gemm_cols() &&
            w.shared_gate.mat.rows == sh_w && w.shared_up.mat.rows == sh_w &&
            w.shared_gate.mat.cols == H && w.shared_up.mat.cols == H;
        if (fast_sh_f16) {
            __half *g_h = reinterpret_cast<__half *>(pf.q);
            __half *u_h = reinterpret_cast<__half *>(pf.attended);
            const __half *x_h = pf.xh + size_t(d) * H;
            const float one = 1.f, zero = 0.f;
            e.dequant_once(w.shared_gate.mat);
            cublasStatus_t st = cublasGemmEx(e.blas.get(), CUBLAS_OP_T, CUBLAS_OP_N, sh_w, nd, H, &one,
                                             e.dequant_half, CUDA_R_16F, H, x_h, CUDA_R_16F, H, &zero,
                                             g_h, CUDA_R_16F, sh_w, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
            if (st != CUBLAS_STATUS_SUCCESS)
                throw std::runtime_error("deepseek41: shared gate GEMM failed with status " + std::to_string(st));
            e.dequant_once(w.shared_up.mat);
            st = cublasGemmEx(e.blas.get(), CUBLAS_OP_T, CUBLAS_OP_N, sh_w, nd, H, &one,
                              e.dequant_half, CUDA_R_16F, H, x_h, CUDA_R_16F, H, &zero,
                              u_h, CUDA_R_16F, sh_w, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
            if (st != CUBLAS_STATUS_SUCCESS)
                throw std::runtime_error("deepseek41: shared up GEMM failed with status " + std::to_string(st));
            moe_common::swiglu_clamp_f16(g_h, u_h, e.input_half, nd * sh_w, e.cfg.swiglu_clamp_shexp[l], e.s());
            e.project_with_half_in(w.shared_down.mat, nullptr, e.input_half, pf.y + size_t(d) * H, nd);
        } else {
            e.project_with_half_in(w.shared_gate.mat, pf.y + size_t(d) * H, pf.xh + size_t(d) * H, g_buf, nd);
            e.project_with_half_in(w.shared_up.mat, pf.y + size_t(d) * H, pf.xh + size_t(d) * H, u_buf, nd);
            if (w.shared_down.mat.fmt && size_t(nd) * size_t(sh_w) <= e.input_half_elems) {
                swiglu_clamp_rows_half(g_buf, u_buf, e.input_half, nd, sh_w, e.cfg.swiglu_clamp_shexp[l], e.s());
                e.project_with_half_in(w.shared_down.mat, nullptr, e.input_half, pf.y + size_t(d) * H, nd);
            } else {
                swiglu_clamp_rows(g_buf, u_buf, a_buf, nd, sh_w, e.cfg.swiglu_clamp_shexp[l], e.s());
                e.project(w.shared_down.mat, a_buf, pf.y + size_t(d) * H, nd);
            }
        }
    }
}

void run_prefill_shared_expert_whole(Ds41Cuda &e, const Ds41Layer &w, int l, int total,
                                     const __half *whole_xh, float *whole_y, Ds41PrefillWork &pf) {
    if (!e.cfg.n_expert_shared || total <= 0) return;
    const int H = e.cfg.hidden, F = e.cfg.ff_exp, D = e.cfg.head_dim, heads = e.cfg.n_heads;
    const int sh_w = F * e.cfg.n_expert_shared;
    auto align128 = [](size_t v) { return (v + 127u) & ~size_t(127u); };
    const size_t g_elems = align128(size_t(w.shared_gate.mat.rows) * size_t(w.shared_gate.mat.cols));
    const size_t u_elems = align128(size_t(w.shared_up.mat.rows) * size_t(w.shared_up.mat.cols));
    const size_t d_elems = align128(size_t(w.shared_down.mat.rows) * size_t(w.shared_down.mat.cols));
    const size_t q_halfs = size_t(pf.attn_chunk) * size_t(heads) * size_t(D) * 2u;
    const size_t act_halfs = size_t(pf.batch_cap) * size_t(H);
    const size_t sh_step_sz = sh_w > 0 ? std::min<size_t>({size_t(total), q_halfs / size_t(sh_w), act_halfs / size_t(sh_w)}) : 0u;
    const bool fast_whole =
        w.shared_gate.mat.fmt && w.shared_up.mat.fmt && w.shared_down.mat.fmt &&
        tqllm::has_mma_m16n8() && e.reference_quant && H >= 1024 && pf.dq_slab &&
        (g_elems + u_elems + d_elems <= pf.dq_slab_halfs) && pf.q && pf.attended && pf.batch_xh &&
        sh_step_sz > 0 &&
        w.shared_gate.mat.rows == sh_w && w.shared_up.mat.rows == sh_w &&
        w.shared_gate.mat.cols == H && w.shared_up.mat.cols == H &&
        w.shared_down.mat.rows == H && w.shared_down.mat.cols == sh_w;
    if (fast_whole) {
        __half *dq_base = reinterpret_cast<__half *>(pf.dq_slab);
        __half *g_dq = dq_base;
        __half *u_dq = dq_base + g_elems;
        __half *d_dq = u_dq + u_elems;
        w.shared_gate.mat.fmt->dequant_h(w.shared_gate.mat, g_dq, e.s());
        w.shared_up.mat.fmt->dequant_h(w.shared_up.mat, u_dq, e.s());
        w.shared_down.mat.fmt->dequant_h(w.shared_down.mat, d_dq, e.s());
        __half *g_h = reinterpret_cast<__half *>(pf.q);
        __half *u_h = reinterpret_cast<__half *>(pf.attended);
        const int step = int(sh_step_sz);
        const float one = 1.f, zero = 0.f;
        for (int d = 0; d < total; d += step) {
            const int nd = std::min(step, total - d);
            const __half *x_h = whole_xh + size_t(d) * H;
            cublasStatus_t st = cublasGemmEx(e.blas.get(), CUBLAS_OP_T, CUBLAS_OP_N, sh_w, nd, H, &one,
                                             g_dq, CUDA_R_16F, H, x_h, CUDA_R_16F, H, &zero,
                                             g_h, CUDA_R_16F, sh_w, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
            if (st != CUBLAS_STATUS_SUCCESS)
                throw std::runtime_error("deepseek41: whole shared gate GEMM failed with status " + std::to_string(st));
            st = cublasGemmEx(e.blas.get(), CUBLAS_OP_T, CUBLAS_OP_N, sh_w, nd, H, &one,
                              u_dq, CUDA_R_16F, H, x_h, CUDA_R_16F, H, &zero,
                              u_h, CUDA_R_16F, sh_w, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
            if (st != CUBLAS_STATUS_SUCCESS)
                throw std::runtime_error("deepseek41: whole shared up GEMM failed with status " + std::to_string(st));
            moe_common::swiglu_clamp_f16(g_h, u_h, pf.batch_xh, nd * sh_w, e.cfg.swiglu_clamp_shexp[l], e.s());
            st = cublasGemmEx(e.blas.get(), CUBLAS_OP_T, CUBLAS_OP_N, H, nd, sh_w, &one,
                              d_dq, CUDA_R_16F, sh_w, pf.batch_xh, CUDA_R_16F, sh_w, &zero,
                              whole_y + size_t(d) * H, CUDA_R_32F, H, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
            if (st != CUBLAS_STATUS_SUCCESS)
                throw std::runtime_error("deepseek41: whole shared down GEMM failed with status " + std::to_string(st));
        }
        return;
    }
    const int fb_step = std::min(e.chunk, pf.win_cap);
    for (int d = 0; d < total; d += fb_step) {
        const int nd = std::min(fb_step, total - d);
        ds41_check(cudaMemcpyAsync(pf.xh, whole_xh + size_t(d) * H, size_t(nd) * H * sizeof(__half),
                                   cudaMemcpyDeviceToDevice, e.s()),
                   "staging shared expert activations");
        if (!w.shared_gate.mat.fmt || !w.shared_up.mat.fmt) {
            common::half_to_f32(pf.xh, pf.y, nd * H, e.s());
        }
        run_prefill_shared_expert_sublayer(e, w, l, nd, pf.attn_chunk, pf);
        ds41_check(cudaMemcpyAsync(whole_y + size_t(d) * H, pf.y, size_t(nd) * H * sizeof(float),
                                   cudaMemcpyDeviceToDevice, e.s()),
                   "storing shared expert output");
    }
}

Ds41PrefillWork &Ds41Cuda::ensure_prefill_work(int win_cap, int cand_stride) {
    if (prefill_work_fits(win_cap, cand_stride)) {
        pf_work->cand_stride = cand_stride;
        return *pf_work;
    }
    pf_work.reset();
    const int H = cfg.hidden, hc = cfg.hc_mult, F = cfg.ff_exp, K = cfg.n_experts_used, E = cfg.n_experts;
    const int D = cfg.head_dim;
    const int max_slots = bank->slots();
    const int bcap = pf_batch_cap_for(win_cap);
    const Ds41PrefillLayout layout = ds41_prefill_layout(work_shape(), win_cap, bcap);
    auto w = std::make_unique<Ds41PrefillWork>();
    w->stream = s();
    w->miss_stream = bank_miss_stream;
    w->win_cap = win_cap;
    w->cand_stride = cand_stride;
    w->batch_cap = layout.batch_cap;
    w->tiles_cap = layout.tiles_cap;
    w->attn_chunk = layout.attn_chunk;
    w->h = w->alloc(size_t(win_cap) * hc * H);
    w->pre = w->alloc(size_t(win_cap) * hc);
    w->post = w->alloc(size_t(win_cap) * hc);
    w->comb = w->alloc(size_t(win_cap) * hc * hc);
    w->mix = w->alloc(size_t(win_cap) * hc * (2 + hc));
    w->y = w->alloc(size_t(win_cap) * H);
    w->h_ss = w->alloc<double>(size_t(win_cap));
    w->qr = w->alloc(size_t(win_cap) * cfg.q_lora_rank);
    w->kv = w->alloc(size_t(win_cap) * D);
    w->route_scores = w->alloc(size_t(win_cap) * E);
    w->iw = w->alloc(size_t(win_cap) * cfg.indexer_heads);
    // q+attended (attention + shared expert) and down_b (routed expert scatter/sum) have disjoint same-stream lifetimes.
    uint8_t *shared_buf = w->alloc<uint8_t>(layout.shared_bytes);
    w->q = layout.q_bytes ? reinterpret_cast<float *>(shared_buf) : nullptr;
    w->attended = layout.q_bytes ? reinterpret_cast<float *>(shared_buf + layout.q_pitch) : nullptr;
    if (layout.alias_q) {
        // o_mid, group_in and group_out are only live inside attention_output_at after sparse_attn finishes reading q.
        w->o_mid = layout.o_mid_elems ? reinterpret_cast<float *>(shared_buf) : nullptr;
        w->group_in = layout.gin_elems ? reinterpret_cast<float *>(shared_buf + layout.o_mid_pitch) : nullptr;
        w->group_out = layout.gout_elems ? reinterpret_cast<float *>(shared_buf + layout.o_mid_pitch + layout.gin_pitch) : nullptr;
    } else {
        w->o_mid = w->alloc(layout.o_mid_elems);
        w->group_in = layout.gin_elems ? w->alloc(layout.gin_elems) : nullptr;
        w->group_out = layout.gout_elems ? w->alloc(layout.gout_elems) : nullptr;
    }
    auto align256 = [](size_t b) { return (b + 255u) & ~size_t(255u); };
    w->xh_halfs = size_t(win_cap) * H;
    w->down_b = layout.down_bytes ? reinterpret_cast<__nv_bfloat16 *>(shared_buf) : nullptr;
    w->ids = w->alloc<int>(size_t(win_cap) * K);
    w->weights = w->alloc(size_t(win_cap) * K);
    w->topk_ids = w->alloc<int>(size_t(win_cap) * cfg.indexer_top_k);
    w->topk_counts = w->alloc<int>(size_t(win_cap));
    const int alloc_cand = ds41_alloc_candidate_stride(block_stride, cand_stride);
    w->cand_bytes = alloc_cand ? size_t(win_cap) * size_t(alloc_cand) : 0;
    w->cand = w->cand_bytes ? w->alloc<uint8_t>(w->cand_bytes) : nullptr;
    w->batch_xh = w->alloc<__half>(size_t(w->batch_cap) * H);
    const size_t slab_bytes = layout.bg_b + layout.bu_b + layout.ba_b + layout.bd_b;
    const size_t xh_bytes = align256(w->xh_halfs * sizeof(__half));
    const size_t mq_x_bytes = (pf_needs_mmq && H % 128 == 0) ? align256(mmq_act_bytes(w->batch_cap, H)) : 0u;
    const size_t mq_a_bytes = (pf_needs_mmq && F % 128 == 0) ? align256(mmq_act_bytes(w->batch_cap, F)) : 0u;
    const size_t dq_total_bytes = align256(slab_bytes) + xh_bytes + mq_x_bytes + mq_a_bytes;
    w->dq_slab = w->alloc<uint8_t>(dq_total_bytes);
    w->dq_slab_halfs = dq_total_bytes / sizeof(__half);
    size_t dq_cur = 0;
    w->batch_slab = w->dq_slab + dq_cur;
    w->batch_slab_halfs = slab_bytes / sizeof(__half);
    dq_cur += align256(slab_bytes);
    w->xh = reinterpret_cast<__half *>(w->dq_slab + dq_cur);
    dq_cur += xh_bytes;
    w->batch_gate_b = reinterpret_cast<__nv_bfloat16 *>(w->batch_slab);
    w->batch_up_b = reinterpret_cast<__nv_bfloat16 *>(w->batch_slab + layout.bg_b);
    w->batch_act = reinterpret_cast<__half *>(w->batch_slab + layout.bg_b + layout.bu_b);
    w->batch_down_b = reinterpret_cast<__nv_bfloat16 *>(w->batch_slab + layout.bg_b + layout.bu_b + layout.ba_b);
    const int counts_slots = std::max(max_slots, bank->transient_scratch_slots());
    for (int b = 0; b < 2; ++b) {
        w->d_counts[b] = w->alloc<int>(size_t(counts_slots));
        w->d_tok_of[b] = w->alloc<int>(size_t(w->batch_cap));
        w->d_asg_of[b] = w->alloc<int>(size_t(w->batch_cap));
    }
    w->d_tiles = w->alloc<int2>(size_t(w->tiles_cap));
    if (mq_x_bytes) {
        w->mq_x = w->dq_slab + dq_cur;
        w->mq_x_halfs = mq_x_bytes / sizeof(__half);
        dq_cur += mq_x_bytes;
    }
    if (mq_a_bytes) {
        w->mq_a = w->dq_slab + dq_cur;
        w->mq_a_halfs = mq_a_bytes / sizeof(__half);
        dq_cur += mq_a_bytes;
    }
    for (int b = 0; b < 2; ++b) {
        ds41_check(cudaEventCreateWithFlags(&w->meta_ev[b], cudaEventDisableTiming), "creating prefill metadata event");
        ds41_check(cudaEventCreateWithFlags(&w->meta_done[b], cudaEventDisableTiming), "creating prefill metadata done event");
    }
    ds41_check(cudaMallocHost(reinterpret_cast<void **>(&w->pinned_all_ids), size_t(win_cap) * K * sizeof(int)),
               "allocating pinned layer-major routed IDs");
    w->buckets.resize(static_cast<size_t>(E));
    pf_work = std::move(w);
    return *pf_work;
}

Ds41PrefillBorrow Ds41Cuda::acquire_prefill_work(int win_cap, int cand_stride, size_t extra_dev_bytes) {
    Ds41PrefillBorrow out;
    out.is_borrowed.assign(local.size(), 0);
    super_pf_work.reset();
    if (!bank) return out;
    for (int l = 0; l < int(local.size()); ++l) bank->queue_refill(l, {});  // a new prompt supersedes the last refill

    if (pf_work && !prefill_work_fits(win_cap, cand_stride)) pf_work.reset();
    const int alloc_cand = ds41_alloc_candidate_stride(block_stride, cand_stride);
    const size_t base_work = prefill_work_fits(win_cap, cand_stride) ? 0 : work_bytes_for(win_cap, alloc_cand);
    const size_t need_work = base_work + extra_dev_bytes;
    std::vector<size_t> planned_bytes(local.size(), 0);
    std::vector<uint8_t> built(local.size(), 0);
    size_t unbuilt_bytes = 0, max_temp_bank = 0;
    for (size_t l = 0; l < local.size(); ++l) {
        if (!layer_slot_bytes[l] || !layer_planned_slots[l]) continue;
        planned_bytes[l] = layer_slot_bytes[l] * size_t(layer_planned_slots[l]) + kExpertBankMaxPadding;
        built[l] = bank->bank_ready(int(l)) ? 1 : 0;
        if (!built[l]) unbuilt_bytes += planned_bytes[l];
        const bool can_scratch = !route_trace.on && !prof.on && host_tier_enabled_in_bank && host_tier &&
                                 bank->transient_scratch_slots() >= 2 && bank->has_layout(int(l));
        if (!can_scratch) {
            const int temp_slots = std::min(layer_planned_slots[l], temp_bank_slots());
            max_temp_bank = std::max(max_temp_bank, layer_slot_bytes[l] * size_t(temp_slots) + kExpertBankMaxPadding);
        }
    }
    const size_t borrow_spare = ds41_borrow_spare_bytes(max_temp_bank);
    const size_t free_now = device_free_bytes();
    const size_t effective_free = free_now > unbuilt_bytes ? free_now - unbuilt_bytes : 0;
    if (!force_borrow && effective_free >= need_work + borrow_spare) return out;

    // Need temporary room for pf_work + one temporary bank while keeping VRAM safe.
    const size_t need_with_temp = need_work + max_temp_bank + borrow_spare;
    const size_t deficit = force_borrow ? SIZE_MAX
                                        : (need_with_temp > effective_free ? need_with_temp - effective_free : 0);

    // On cold start, keep enough unbuilt layers on temporary banks instead of building full banks under pf_work.
    out.unbuilt_borrowed = ds41_select_unbuilt_borrow(planned_bytes, built, deficit);
    size_t covered = 0;
    for (int l : out.unbuilt_borrowed) {
        out.is_borrowed[size_t(l)] = 1;
        covered += planned_bytes[size_t(l)];
    }

    const size_t rem_release = deficit > covered ? deficit - covered : 0;
    if (force_borrow || rem_release > 0 || free_now < need_work + max_temp_bank + borrow_spare) {
        const size_t raw_deficit = (need_work + max_temp_bank + borrow_spare > free_now)
                                       ? (need_work + max_temp_bank + borrow_spare - free_now) : 0;
        const size_t ask_release = std::max(rem_release, raw_deficit);
        Ds41BankHooks hooks;
        hooks.lru_layers = [this] { return bank->banks_lru(); };
        hooks.bank_bytes = [this](int l) { return bank->bank_bytes(l); };
        hooks.free_bytes = [] { return device_free_bytes(); };
        hooks.hot_residents = [this](int l) { return bank->hot_resident_experts(l); };
        hooks.release_bank = [this](int l) { bank->release_bank(l); };
        hooks.refill_cap = [this](int l) {
            return (size_t(l) < layer_planned_slots.size() && layer_planned_slots[size_t(l)] > 0)
                       ? layer_planned_slots[size_t(l)] : bank->slots(l);
        };
        hooks.reload = [this](int l, const std::vector<int> &merged) {
            seed_refill(l, merged);
            return bank->bank_ready(l);
        };
        out.ledger = std::make_unique<BankLedger>(ds41_ledger_ops(out.hot, std::move(hooks)));
        const auto lru = bank->banks_lru();
        size_t lru_bytes = 0;
        for (int l : lru) lru_bytes += bank->bank_bytes(l);
        if (lru_bytes > 0) {
            const size_t clamped_release = std::min(ask_release, lru_bytes);
            const auto lent = out.ledger->borrow(clamped_release, force_borrow ? BorrowMode::All : BorrowMode::Auto, 0,
                                                 need_work + max_temp_bank, {}, borrow_spare);
            for (int l : lent) out.is_borrowed[size_t(l)] = 1;
        }
    }
    out.release_work_after = !out.unbuilt_borrowed.empty() ||
                             (out.ledger && !out.ledger->borrowed_layers().empty());
    return out;
}

void Ds41Cuda::release_prefill_borrow(Ds41PrefillBorrow &borrow, bool allow_refill) {
    super_pf_work.reset();
    // the prefill may dip below the fit target for its buffers; the decode after it keeps the target free
    const bool tight = pf_work && device_free_bytes() < decode_keep_free;
    if (borrow.release_work_after || tight) {
        pf_work.reset();
        if (borrow.ledger && borrow.ledger->state() == BankLedger::State::Borrowed)
            borrow.ledger->buffers_released();
    }
    if (!allow_refill || !bank) {
        borrow = Ds41PrefillBorrow{};
        return;
    }
    if (borrow.ledger && borrow.ledger->state() == BankLedger::State::BuffersReleased) {
        borrow.ledger->refill();
    }
    // Rebuild unbuilt borrowed layers with immediate hot seed + background queue for remaining slots.
    for (int l : borrow.unbuilt_borrowed) {
        if (bank->bank_ready(l)) continue;
        const auto tit = borrow.hot->tail.find(l);
        if (tit == borrow.hot->tail.end() || tit->second.empty()) continue;
        try {
            seed_refill(l, tit->second, /*full_ram_seed=*/true);
        } catch (const std::exception &) {
            break;  // falls back to lazy rebuild on first decode step
        }
    }
    borrow = Ds41PrefillBorrow{};
}

// A prefill that cannot get its memory fails on this rank only: the peers are already past the lockstep call and would
// wait on the relay, so the split link goes down instead (as a failure inside a window does).
void Ds41Cuda::fail_prefill_setup(Ds41PrefillBorrow &borrow) {
    if (tp) {
        unusable = true;
        tp->shutdown();  // first: the cleanup below may fail too
    }
    valid = false;
    first_logits_ready = false;
    clear_session_state();
    release_prefill_borrow(borrow, /*allow_refill=*/false);
}

// Refill of lent banks while this rank waits: a failure (out of memory, an unreadable shard) drops the rest of the queue
// and leaves those experts to their misses; it never fails the token or the split.
int Ds41Cuda::drip_refill_quietly(size_t budget) {
    if (!bank) return 0;
    if (drip_timing_pending && drip_t0 && drip_t1) {
        const cudaError_t q = cudaEventQuery(drip_t1.get());
        if (q == cudaSuccess) {
            float ms = 0.f;
            if (cudaEventElapsedTime(&ms, drip_t0.get(), drip_t1.get()) == cudaSuccess && ms > 0.01f && drip_pending_bytes > 0) {
                const double rate = double(drip_pending_bytes) / (double(ms) * 1000.0);
                drip_bw_bpus = drip_bw_bpus > 0.0 ? (0.75 * drip_bw_bpus + 0.25 * rate) : rate;
            }
            drip_timing_pending = false;
            drip_pending_bytes = 0;
        } else if (q != cudaErrorNotReady) {
            (void)cudaGetLastError();
            drip_timing_pending = false;
            drip_pending_bytes = 0;
        }
    }
    if (!bank->refill_queued() || !budget) return 0;
    try {
        const uint64_t bytes_before = bank->stats().pf_copy_bytes;
        bool started_gpu_timer = false;
        if (host_tier_enabled_in_bank && bank_miss_stream && !drip_timing_pending) {
            if (!drip_t0) {
                cudaEvent_t ev = nullptr;
                if (cudaEventCreate(&ev) == cudaSuccess) drip_t0.reset(ev);
                else (void)cudaGetLastError();
            }
            if (!drip_t1) {
                cudaEvent_t ev = nullptr;
                if (cudaEventCreate(&ev) == cudaSuccess) drip_t1.reset(ev);
                else (void)cudaGetLastError();
            }
            if (drip_t0 && drip_t1) {
                if (cudaEventRecord(drip_t0.get(), bank_miss_stream) == cudaSuccess) started_gpu_timer = true;
                else (void)cudaGetLastError();
            }
        }
        const auto t0 = std::chrono::steady_clock::now();
        const int n = bank->drip_refill(budget);
        const uint64_t moved = bank->stats().pf_copy_bytes - bytes_before;
        if (n > 0 && moved > 0) {
            if (started_gpu_timer) {
                if (cudaEventRecord(drip_t1.get(), bank_miss_stream) == cudaSuccess) {
                    drip_pending_bytes = moved;
                    drip_timing_pending = true;
                } else {
                    (void)cudaGetLastError();
                }
            } else if (!host_tier_enabled_in_bank) {
                const double dt_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
                if (dt_us > 10.0) {
                    const double rate = double(moved) / dt_us;
                    drip_bw_bpus = drip_bw_bpus > 0.0 ? (0.75 * drip_bw_bpus + 0.25 * rate) : rate;
                }
            }
        }
        return n;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "deepseek41: bank refill stopped: %s\n", e.what());
        for (int l = 0; l < int(local.size()); ++l) bank->queue_refill(l, {});
        return 0;
    }
}

void Ds41Cuda::seed_refill(int l, const std::vector<int> &experts, bool full_ram_seed) {
    const int bank_cap = std::max(0, bank->slots(l));
    if (!bank_cap) return;
    if (host_tier_enabled_in_bank && host_tier) {
        const int cap = (size_t(l) < layer_planned_slots.size() && layer_planned_slots[size_t(l)] > 0)
                            ? std::min(layer_planned_slots[size_t(l)], bank_cap)
                            : bank_cap;
        // Cold unbuilt layers fill all RAM-resident hot experts upfront so turn-1 decode starts with full banks;
        // warm 1-layer borrows seed only the hottest 24 RAM experts synchronously (~22 ms) and drip the rest
        // during peer-wait to avoid a post-TTFT pause between token 1 and token 2.
        const int seed_lim = full_ram_seed ? cap : std::min(cap, 24);
        std::vector<int> ram_seed, rest;
        ram_seed.reserve(size_t(seed_lim));
        rest.reserve(experts.size());
        for (int id : experts) {
            if (int(ram_seed.size()) < seed_lim && host_tier->peek(l, id) >= 0 &&
                std::find(ram_seed.begin(), ram_seed.end(), id) == ram_seed.end())
                ram_seed.push_back(id);
            else rest.push_back(id);
        }
        if (!ram_seed.empty()) {
            for (size_t off = 0; off < ram_seed.size(); off += 16u) {
                const size_t cnt = std::min<size_t>(16u, ram_seed.size() - off);
                bank->prepare_for_compute(l, std::vector<int>(ram_seed.begin() + ptrdiff_t(off),
                                                              ram_seed.begin() + ptrdiff_t(off + cnt)));
            }
            if (!rest.empty() && int(ram_seed.size()) < cap) {
                const size_t rem_cap = size_t(cap) - ram_seed.size();
                if (rest.size() > rem_cap) rest.resize(rem_cap);
                bank->queue_refill(l, rest);
            }
            return;
        }
    }
    const size_t limit = std::min(experts.size(), size_t(bank_cap));
    const size_t seed_n = std::min<size_t>(limit, size_t(kDs41RefillSeedSlots));
    if (!seed_n) return;
    bank->prepare_for_compute(l, std::vector<int>(experts.begin(), experts.begin() + ptrdiff_t(seed_n)));
    if (seed_n < limit) bank->queue_refill(l, std::vector<int>(experts.begin() + ptrdiff_t(seed_n),
                                                               experts.begin() + ptrdiff_t(limit)));
}

uint32_t Ds41Cuda::prefill_layer_major_window(const uint32_t *ids, int wpos, int n, int widx, bool do_sample,
                                              uint32_t cached, uint32_t full_total, Ds41PrefillWork &pf,
                                              Ds41PrefillBorrow &borrow) {
    const int H = cfg.hidden, hc = cfg.hc_mult, F = cfg.ff_exp, K = cfg.n_experts_used, E = cfg.n_experts;
    const int D = cfg.head_dim, heads = cfg.n_heads;
    const int attn_chunk = std::min(n, pf.attn_chunk);
    const int dspark_total_end = std::max(int(full_total), wpos + n);
    const int dspark_keep_from = dspark ? std::max(0, dspark_total_end - dspark->ring_cap()) : dspark_total_end;
    const int dspark_keep_start = std::max(wpos, dspark_keep_from);
    const int dspark_keep_n = dspark ? std::max(0, (wpos + n) - dspark_keep_start) : 0;
    const int dspark_keep_off = dspark_keep_start - wpos;
    uint32_t next_out = 0;
    Ds41CancelGate gate{tp.get(), true};
    try {
        std::vector<uint8_t> img_mask;
        const bool has_img = pf_session.active && build_window_image_mask(pf_session.images, wpos, n, img_mask);
        if (prof.on) prof.begin_chunk(cache_stats(), bank ? bank->host_tier() : nullptr);
        pending_async_promotes.clear();
        valid = false;
        if (wpos == 0) history.clear();
        if (lo == 0) {
            gate.check();
            std::vector<int64_t> rows(static_cast<size_t>(n));
            for (int t = 0; t < n; ++t) rows[size_t(t)] = (has_img && img_mask[size_t(t)]) ? -1 : int64_t(ids[t]);
            const size_t emb_elems = size_t(n) * H;
            float *emb_buf = ensure_pinned_rows(emb_elems);
            embedding.gather_f32(rows.data(), size_t(n), emb_buf, reference_quant);
            ds41_check(cudaMemcpyAsync(pf.y, emb_buf, emb_elems * sizeof(float),
                                      cudaMemcpyHostToDevice, s()), "uploading layer-major embeddings");
            ds41_check(cudaEventRecord(rows_done.get(), s()), "recording layer-major embedding upload");
            if (has_img) inject_window_image_embeddings(pf_session.images, wpos, n, pf.y);
            ds41_broadcast_embed(pf.y, pf.h, hc, H, n, s());
            ds41_init_pre(pf.pre, hc, n, s());
            lap(Ds41Prof::embed);
        } else {
            gate.follow();
            const auto t_rw0 = tier_log.on ? Ds41Prof::Clock::now() : Ds41Prof::Clock::time_point{};
            relay_buffers(incoming, false, wpos, n, pf.h, pf.pre, pf.topk_counts, pf.topk_ids, pf.cand, pf.cand_stride);
            synchronize_blocking("waiting for incoming prefill peer relay");
            if (tier_log.on) tier_log.pf.relay_ms += Ds41Prof::ms_between(t_rw0, Ds41Prof::Clock::now());
            lap(Ds41Prof::relay_wait);
        }

        const std::vector<int64_t> hashes = advance_engram_hashes(ids, n, has_img ? img_mask.data() : nullptr);
        // Destroyed BEFORE `hashes` so any background prefill Engram gather drains before `hashes` goes out of scope.
        struct PrefillEngramDrainGuard {
            Ds41EngramPrefetcher *pf = nullptr;
            ~PrefillEngramDrainGuard() {
                if (pf) pf->drain();
            }
        } pf_engram_drain{engram_prefetch.get()};

        const int eng_cols = cfg.engram_cols;
        const size_t eng_w = size_t(eng_cols) * size_t(cfg.engram_head_dim);
        const size_t eng_eff_q = size_t(std::min(n, attn_chunk)) * heads * D;
        const bool can_async_pf_engram = engram_prefetch && engram.is_open() && !hashes.empty() &&
                                         eng_w > 0 && size_t(n) * eng_w <= eng_eff_q && size_t(hc + 1) * H <= eng_eff_q;
        std::vector<int> pf_engram_layers;
        if (can_async_pf_engram) {
            for (int l = lo; l < hi; ++l)
                if (local[size_t(l - lo)].engram_gate && cfg.engram_index(l) >= 0) pf_engram_layers.push_back(l);
        }
        size_t next_pf_eng = 0;
        int prefetched_eidx = -1;
        float *prefetched_eng_buf = nullptr;
        auto maybe_prefetch_engram = [&](int cur_layer) {
            if (!can_async_pf_engram || prefetched_eidx >= 0) return;
            while (next_pf_eng < pf_engram_layers.size() && pf_engram_layers[next_pf_eng] <= cur_layer) ++next_pf_eng;
            if (next_pf_eng >= pf_engram_layers.size()) return;
            const int target_l = pf_engram_layers[next_pf_eng];
            // Launch 1..2 layers ahead so Engram NVMe reads overlap preceding layer GPU+CPU work while
            // ensuring the prior rows_done upload has long since completed.
            if (target_l > cur_layer + 2) return;
            const int eidx = cfg.engram_index(target_l);
            const size_t eng_elems = size_t(n) * eng_w;
            float *buf = ensure_pinned_rows(eng_elems);
            const int64_t *layer_hashes = hashes.data() + size_t(eidx) * size_t(n) * size_t(eng_cols);
            engram_prefetch->start({{eidx, layer_hashes, size_t(n) * size_t(eng_cols), buf}}, reference_quant);
            prefetched_eidx = eidx;
            prefetched_eng_buf = buf;
            ++next_pf_eng;
        };

        uint8_t *d_engram_skip = nullptr;
        if (has_img && engram.is_open()) {
            d_engram_skip = ensure_engram_skip(size_t(n));
            ds41_check(cudaMemcpyAsync(d_engram_skip, img_mask.data(), size_t(n),
                                      cudaMemcpyHostToDevice, s()), "uploading layer-major Engram image skip mask");
        }

        Ds41CkvF16Cache ckv_f16_cache{};
        if (compact_ckv && reference_quant && D == 512) {
            int need_ckv_rows = 0;
            for (int l = lo; l < hi; ++l) {
                if (cfg.kv_src_of[size_t(l)] >= 0 && cfg.compress_ratios[size_t(l)] > 0) {
                    const int rows = std::min<int>(max_compressed, (wpos + n) / cfg.compress_ratios[size_t(l)]);
                    need_ckv_rows = std::max(need_ckv_rows, rows);
                }
            }
            if (need_ckv_rows > 0) {
                const int alloc_rows = std::min<int>(max_compressed, ((need_ckv_rows + 1023) / 1024) * 1024);
                if (pf.try_ensure_ckv_f16(alloc_rows, D) && pf.ckv_f16_cap_rows >= need_ckv_rows) {
                    ckv_f16_cache.buf = pf.ckv_f16;
                    ckv_f16_cache.cap_rows = pf.ckv_f16_cap_rows;
                }
            }
        }

        // Kick off Engram prefetch for the earliest Engram layer (e.g. L1) before L0 runs.
        maybe_prefetch_engram(lo - 1);
        for (int l = lo; l < hi; ++l) {
            gate.check();
            const auto &w = local[l - lo];
            const int local_layer = l - lo;
            // DSpark taps the uniform stream mean ENTERING each target layer (before layer l runs).
            if (dspark_keep_n > 0) dspark->capture_tap(l, pf.h, nullptr, dspark_keep_off, dspark_keep_n);
            // Activate only when n * K >= kDs41BatchAssign so GEMM batching depends solely on n, never on retained pf_work size.
            const size_t big_in_elems = (size_t(n) * size_t(K) >= size_t(kDs41BatchAssign))
                                            ? size_t(std::min(pf.batch_cap, pf_batch_cap_for(n))) * H
                                            : 0;
            {
            // Reuse pf.batch_xh (dead outside the routed expert lot loop) so dense prefill GEMMs run in one full batch.
            ScopedInputHalf big_in(input_half, input_half_elems, pf.batch_xh, big_in_elems);
            if (w.engram_gate) {
                const int cols = cfg.engram_cols;
                const size_t engram_w = size_t(cols) * size_t(cfg.engram_head_dim);
                const int eidx = cfg.engram_index(l);
                const int64_t *layer_hashes = hashes.data() + size_t(eidx) * size_t(n) * cols;
                const bool pre_dq = dequant_once(w.engram.mat);
                const size_t eff_q = size_t(std::min(n, attn_chunk)) * heads * D;
                if (size_t(n) * engram_w <= eff_q && size_t(hc + 1) * H <= eff_q) {
                    const size_t eng_elems = size_t(n) * engram_w;
                    float *eng_buf = nullptr;
                    if (prefetched_eidx == eidx && prefetched_eng_buf) {
                        engram_prefetch->wait(eidx);
                        eng_buf = prefetched_eng_buf;
                        prefetched_eidx = -1;
                        prefetched_eng_buf = nullptr;
                    } else {
                        eng_buf = ensure_pinned_rows(eng_elems);
                        engram.gather_f32(layer_hashes, size_t(n) * cols, eng_buf, reference_quant);
                    }
                    ds41_check(cudaMemcpyAsync(pf.q, eng_buf, eng_elems * sizeof(float),
                                              cudaMemcpyHostToDevice, s()), "uploading layer-major Engram rows");
                    ds41_check(cudaEventRecord(rows_done.get(), s()), "recording layer-major Engram upload");
                    const int eng_step = int(std::min<size_t>(size_t(n), eff_q / (size_t(hc + 1) * H)));
                    for (int d = 0; d < n; d += eng_step) {
                        const int nd = std::min(eng_step, n - d);
                        project_with_dequant(w.engram.mat, pf.q + size_t(d) * engram_w, pf.attended, nd, pre_dq);
                        ds41_engram_apply(pf.h + size_t(d) * hc * H, pf.attended, w.engram_gate, hc, H, cfg.rms_eps, nd, s(),
                                          d_engram_skip ? d_engram_skip + d : nullptr);
                    }
                } else {
                    for (int d = 0; d < n; d += chunk) {
                        const int nd = std::min(chunk, n - d), count = nd * cols;
                        const size_t elems = size_t(count) * size_t(cfg.engram_head_dim);
                        float *eng_buf = ensure_pinned_rows(elems);
                        engram.gather_f32(layer_hashes + size_t(d) * cols, count, eng_buf, reference_quant);
                        ds41_check(cudaMemcpyAsync(engram_input, eng_buf, elems * sizeof(float),
                                                  cudaMemcpyHostToDevice, s()), "uploading layer-major Engram rows");
                        ds41_check(cudaEventRecord(rows_done.get(), s()), "recording layer-major Engram upload");
                        project_with_dequant(w.engram.mat, engram_input, engram_output, nd, pre_dq);
                        ds41_engram_apply(pf.h + size_t(d) * hc * H, engram_output, w.engram_gate, hc, H, cfg.rms_eps, nd, s(),
                                          d_engram_skip ? d_engram_skip + d : nullptr);
                    }
                }
                lap(Ds41Prof::embed);
            }
            // Prefetch upcoming Engram layer while this layer's GPU/CPU attention + MoE run.
            maybe_prefetch_engram(l);
            const auto t_attn0 = tier_log.on ? Ds41Prof::Clock::now() : Ds41Prof::Clock::time_point{};
            run_prefill_attn_sublayer(*this, w, l, local_layer, wpos, n, attn_chunk, pf, nullptr,
                                      ckv_f16_cache.buf ? &ckv_f16_cache : nullptr);
            if (tier_log.on) tier_log.pf.attn_ms += Ds41Prof::ms_between(t_attn0, Ds41Prof::Clock::now());
            }

            // FFN sublayer: mHC prepare, router, shared expert, and routed experts.
            const float limit = cfg.swiglu_clamp_exp[l];
            if (w.float_experts[0].p) {
                run_prefill_float_moe_sublayer(*this, w, l, wpos, n, pf);
            } else {
                // Full-window FFN prepare, router, pinned routed-ID D2H overlapped with shared expert GEMMs.
                const size_t total_asg = size_t(n) * K;
                const bool layer_borrowed = size_t(local_layer) < borrow.is_borrowed.size() && borrow.is_borrowed[size_t(local_layer)];
                const bool allow_window_cpu_lane = (n <= kDs41PlanPrefillMax);
                const bool layer_ready_for_cpu =
                    bank && (layer_borrowed ? bank->has_layout(local_layer) : bank->bank_ready(local_layer));
                const bool want_cpu_pf_xh = allow_window_cpu_lane && n <= kDs41PlanPrefillMax &&
                                            cpu_lane_active(local_layer) && !route_trace.on &&
                                            layer_ready_for_cpu && bank->host_tier() != nullptr &&
                                            bank->host_tier()->has_layer(local_layer) &&
                                            bank->host_tier()->layer_resident(local_layer) > 0 &&
                                            cpu_out_dev_b && cpu_asg_dev_ids;
                bool xh_d2h_pending = false;
                {
                ScopedInputHalf big_in(input_half, input_half_elems, pf.batch_xh, big_in_elems);
                prepare_into(w.ffn, pf.h, pf.pre, pf.y, pf.mix, pf.post, pf.comb, n, false, pf.xh, pf.h_ss);
                project_with_half_in(w.router.mat, pf.y, pf.xh, pf.route_scores, n);
                moe_common::route_sqrt_softplus(pf.route_scores, w.router_bias, pf.ids, pf.weights, E, K,
                                                cfg.expert_weights_norm, cfg.expert_weights_scale, s(), n);
                ds41_check(cudaMemcpyAsync(pf.pinned_all_ids, pf.ids, total_asg * sizeof(int),
                                          cudaMemcpyDeviceToHost, s()), "reading layer-major routed experts");
                ds41_check(cudaEventRecord(route_ev.get(), s()), "recording prefill router event");
                if (want_cpu_pf_xh) {
                    cudaStream_t d2h_s = bank_miss_stream ? bank_miss_stream : s();
                    if (d2h_s != s()) {
                        ds41_check(cudaStreamWaitEvent(d2h_s, route_ev.get(), 0),
                                   "ordering layer-major CPU activation D2H");
                    }
                    ds41_check(cudaMemcpyAsync(pf.ensure_cpu_xh(size_t(n) * size_t(H)), pf.xh,
                                               size_t(n) * size_t(H) * sizeof(__half),
                                               cudaMemcpyDeviceToHost, d2h_s),
                               "reading layer-major activations for CPU lane");
                    if (!pf.xh_done_ev)
                        ds41_check(cudaEventCreateWithFlags(&pf.xh_done_ev, cudaEventDisableTiming),
                                   "creating layer-major CPU activation D2H event");
                    ds41_check(cudaEventRecord(pf.xh_done_ev, d2h_s), "recording layer-major CPU activation D2H event");
                    xh_d2h_pending = true;
                }
                const auto t_sh0 = tier_log.on ? Ds41Prof::Clock::now() : Ds41Prof::Clock::time_point{};
                run_prefill_shared_expert_sublayer(*this, w, l, n, attn_chunk, pf);
                if (tier_log.on) tier_log.pf.shared_ms += Ds41Prof::ms_between(t_sh0, Ds41Prof::Clock::now());
                }

                // v3 full-bank fast path: 100% GPU resident routing + MMQ device tiles (zero D2H sync, zero CPU bucketing).
                bool used_gpu_resident = false;
                std::vector<int> full_slot_of;
                if (!layer_borrowed && !route_trace.prefill && !prof.on && has_mma_m16n8() &&
                    int(total_asg) <= pf.batch_cap && bank->full_bank(local_layer, full_slot_of)) {
                    const Mat gm = bank->bank_mat(local_layer, 0);
                    const Mat um = bank->bank_mat(local_layer, 1);
                    const Mat dm = bank->bank_mat(local_layer, 2);
                    const int gfid = gm.fmt ? gm.fmt->gemm_f32_id() : -1;
                    const int ufid = um.fmt ? um.fmt->gemm_f32_id() : -1;
                    const int dfid = dm.fmt ? dm.fmt->gemm_f32_id() : -1;
                    const bool all_mmq = pf.mq_x && pf.mq_a &&
                                         mmq_supports(gfid, H) && mmq_supports(ufid, H) && mmq_supports(dfid, F) &&
                                         mmq_act_layout(gfid) == mmq_act_layout(ufid);
                    const int tb_min = mmq_device_tiles_bound(int(total_asg), E, 8);
                    if (all_mmq && tb_min <= pf.tiles_cap) {
                        const uint64_t sig = bank->bank_gen(local_layer);
                        auto &ent = res_slot_cache[size_t(local_layer)];
                        if (!ent.dev || ent.count != E) {
                            void *p = nullptr;
                            ds41_check(cudaMalloc(&p, size_t(E) * sizeof(int)), "allocating full-bank slot map");
                            ent.dev.reset(p);
                            ent.count = E;
                            ent.sig = 0;
                            ent.host_slots.clear();
                        }
                        if (ent.sig != sig) {
                            ent.sig = sig;
                            if (ent.host_slots != full_slot_of) {
                                ent.host_slots = full_slot_of;
                                ds41_check(cudaMemcpyAsync(ent.dev.get(), ent.host_slots.data(), size_t(E) * sizeof(int),
                                                          cudaMemcpyHostToDevice, s()), "uploading full-bank slot map");
                            }
                        }
                        const size_t group_ints = size_t(E) * size_t(n);
                        pf.ensure_groups(0, group_ints);
                        mmq_build_resident_pass(pf.ids, int(total_asg), static_cast<const int *>(ent.dev.get()), E, n,
                                                pf.d_counts[0], pf.d_groups[0], s());
                        mmq_quantize_act(pf.xh, n, H, pf.mq_x, s(), mmq_act_layout(gfid));
                        const bool ok_g = mmq_expert_gemm(gfid, static_cast<const uint8_t *>(gm.p), gm.aux, tiled_experts && tiled_block_bytes(gfid) > 0, F, H,
                                                          pf.d_counts[0], nullptr, pf.d_groups[0], n, E, K, pf.mq_x, n,
                                                          pf.batch_gate_b, pf.d_tiles, pf.tiles_cap, s(), nullptr, nullptr, int(total_asg));
                        const bool ok_u = ok_g && mmq_expert_gemm(ufid, static_cast<const uint8_t *>(um.p), um.aux, tiled_experts && tiled_block_bytes(ufid) > 0, F, H,
                                                                  pf.d_counts[0], nullptr, pf.d_groups[0], n, E, K, pf.mq_x, n,
                                                                  pf.batch_up_b, pf.d_tiles, pf.tiles_cap, s(), pf.batch_gate_b, pf.batch_act, int(total_asg), limit);
                        if (!ok_u)
                            throw std::runtime_error("deepseek41: full-bank MMQ gate/up GEMM failed");
                        mmq_quantize_act(pf.batch_act, int(total_asg), F, pf.mq_a, s(), mmq_act_layout(dfid));
                        if (!mmq_expert_gemm(dfid, static_cast<const uint8_t *>(dm.p), dm.aux, tiled_experts && tiled_block_bytes(dfid) > 0, H, F,
                                             pf.d_counts[0], nullptr, pf.d_groups[0], n, E, 1, pf.mq_a, int(total_asg),
                                             pf.down_b, pf.d_tiles, pf.tiles_cap, s(), nullptr, nullptr, int(total_asg)))
                            throw std::runtime_error("deepseek41: full-bank MMQ down GEMM failed");
                        if (auto *ht = bank->host_tier()) ht->mark_layer_seen(local_layer);
                        used_gpu_resident = true;
                    }
                }

                if (used_gpu_resident) {
                    if (xh_d2h_pending) {
                        ds41_check(cudaStreamWaitEvent(s(), pf.xh_done_ev, 0),
                                   "ordering unused layer-major CPU activation D2H");
                        xh_d2h_pending = false;
                    }
                    moe_common::moe_sum(pf.down_b, pf.weights, cfg.n_expert_shared ? pf.y : nullptr, pf.y, K, H, s(), n);
                } else {
                    run_prefill_routed_moe_lots(*this, l, local_layer, wpos, n, cached,
                                                /*allow_cpu_lane=*/allow_window_cpu_lane, pf.pinned_all_ids,
                                                pf.xh, pf.down_b, pf.y, pf.weights, pf, borrow, gate, xh_d2h_pending);
                }
                hc_post_window(pf.y, pf.h, pf.post, pf.comb, n);
            }
            lap(Ds41Prof::expert);
            if ((!tp || tp->rank() == 0) && prefill_observer) {
                const uint32_t layer_done = uint32_t(wpos) + uint32_t(uint64_t(n) * uint64_t(l - lo + 1) / uint64_t(cfg.n_layer));
                prefill_completed(s(), layer_done, full_total, cached);
            }
        }

        gate.commit();
        if (pf.cpu_out_pending) {
            ds41_check(cudaEventSynchronize(pf.cpu_out_ev), "draining CPU prefill output upload");
            pf.cpu_out_pending = false;
        }
        if (cpu_exec) cpu_exec->park();
        if (hi < cfg.n_layer) {
            relay_buffers(outgoing, true, wpos, n, pf.h, pf.pre, pf.topk_counts, pf.topk_ids, pf.cand, pf.cand_stride);
            lap(Ds41Prof::relay_send);
            if (do_sample && bank && (borrow.release_work_after || bank->refill_queued())) {
                // Final window sent to the next rank: once send completes, release pf_work and seed
                // this rank's borrowed banks while downstream ranks compute the remaining layers.
                // Cap the extra refill to current_peer_drip_budget() so rank 0 never stalls pick_next_token.
                synchronize_blocking("waiting for prefill peer relay send");
                release_prefill_borrow(borrow, /*allow_refill=*/true);
                if (const size_t drip_b = current_peer_drip_budget(); drip_b > 0) drip_refill_quietly(drip_b);
            }
        }

        if (hi == cfg.n_layer && do_sample) {
            ds41_hc_pre(pf.h + size_t(n - 1) * hc * H, pf.pre + size_t(n - 1) * hc, x, hc, H, 1, s());
            const bool head_half = head.mat.fmt && 1 <= head.mat.fmt->max_matvec_cols() &&
                                   size_t(H) <= input_half_elems;
            common::rmsnorm(x, final_norm, x, head_half ? input_half : nullptr, H, cfg.rms_eps, s());
            if (head_half) project_half(head.mat, x, input_half, scores);
            else project(head.mat, x, scores, 1);
        }
        // only spec_prefill_step samples here (prefill_state never asks for a token): the client's sampling
        if (do_sample) next_out = pick_next_token(uint32_t(wpos + n), /*need_logits_on_rank0=*/true, /*client=*/true);
        // Ingest retained prefill taps after pick_next_token so TTFT / Rank-0 broadcast is never delayed.
        if (dspark_keep_n > 0) {
            Ds41DsparkIngestScratch isc{};
            isc.blas = blas.get();
            isc.w_buf = reinterpret_cast<__half *>(pf.down_b);
            isc.w_halfs = pf.down_b ? size_t(pf.win_cap) * size_t(K) * size_t(H) : 0;
            isc.x_buf = reinterpret_cast<__half *>(pf.batch_slab);
            isc.x_halfs = pf.batch_slab_halfs;
            isc.y_buf = pf.y;
            isc.y_floats = size_t(pf.win_cap) * size_t(H);
            isc.scales_buf = pf.weights;
            isc.scales_floats = size_t(pf.win_cap) * size_t(K);
            dspark->ingest_context(dspark_keep_start, dspark_keep_n, &isc);
        }
        // On single-GPU or after rank 0 received the final sampled logits from the last rank,
        // every rank has completed up to wpos + n; on intermediate split windows keep layer-level progress.
        if (!tp || (tp->rank() == 0 && do_sample))
            prefill_completed(s(), uint32_t(wpos + n), full_total, cached);
        if (tp && (hi < cfg.n_layer || dspark_keep_n > 0)) synchronize_blocking("waiting for prefill peer completion");
        else synchronize();
        lap(Ds41Prof::head);
        if (tp && !tp->alive()) throw std::runtime_error("deepseek41: layer split lost a rank");
        position = uint32_t(wpos + n);
        record_cached(ids, uint32_t(wpos), n);
        valid = true;
        if (prof.on) prof.end_chunk(tp ? tp->rank() : 0, widx, wpos, n, cache_stats(), bank ? bank->host_tier() : nullptr);
    } catch (const PrefillCancelled &) {
        finish_prefill_cancel(gate.broadcast);
        throw;
    } catch (...) {
        valid = false;
        first_logits_ready = false;
        clear_session_state();
        if (tp) tp->shutdown();
        const bool drained = drain_streams();
        if (pf_work) pf_work->cpu_out_pending = false;
        if (!drained || tp) unusable = true;
        throw;
    }
    return next_out;
}

void Ds41Cuda::prefill_layer_major(const uint32_t *ids, int pos, int total) {
    const int win_cap = ds41_balanced_prefill_window(total, pf_window, chunk, kDs41PlanPrefillMax);
    const int cand_stride = request_cand_stride(size_t(pos) + size_t(total));
    const uint32_t full_total = uint32_t(pos) + uint32_t(total);
    Ds41PrefillBorrow borrow;
    Ds41PrefillWork *work = nullptr;
    int super_cap = win_cap;
    try {
        super_cap = prepare_super_prefill(total, win_cap, cand_stride, borrow, /*keep_dspark_last_win=*/false,
                                          int(full_total));
        work = &ensure_prefill_work(win_cap, cand_stride);
    } catch (...) {
        fail_prefill_setup(borrow);
        throw;
    }
    try {
        Ds41PrefillWork &pf = *work;
        for (int off = 0, widx = 0; off < total;) {
            const int n = ds41_super_prefill_step_tokens(pos + off, size_t(total - off), win_cap, super_cap, chunk,
                                                         int(full_total), cluster_dspark_ring_cap, true);
            if (super_pf_work && n > win_cap && n <= super_pf_work->super_cap) {
                (void)prefill_layer_major_super(ids + off, pos + off, n, false, 0, full_total, pf, *super_pf_work, borrow);
                ++widx;
            } else {
                for (int soff = 0; soff < n; soff += win_cap, ++widx) {
                    const int nw = std::min(win_cap, n - soff);
                    (void)prefill_layer_major_window(ids + off + soff, pos + off + soff, nw, widx, false, 0,
                                                     full_total, pf, borrow);
                }
            }
            off += n;
        }
        release_prefill_borrow(borrow, /*allow_refill=*/true);
        shrink_host_rows();
    } catch (...) {
        release_prefill_borrow(borrow, /*allow_refill=*/false);
        shrink_host_rows();
        throw;
    }
}

}  // namespace tqllm
