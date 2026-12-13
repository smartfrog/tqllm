#include "ds41_dspark.hpp"
#include "ds41_kernels.cuh"

#include "common_kernels.cuh"
#include "dequant.hpp"
#include "moe_common.cuh"
#include "moe_kernels.cuh"
#include "quant_kernels.cuh"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <stdexcept>

namespace tqllm {
namespace {

using namespace tqllm_cuda;

size_t tensor_elems(const GgufTensor & t) {
    return std::accumulate(t.ne.begin(), t.ne.end(), size_t(1), std::multiplies<>());
}

void swiglu_clamp_f32_rows(const float * gate, const float * up, float * out,
                           int rows, int cols, float limit, cudaStream_t s) {
    const int64_t total = int64_t(rows) * int64_t(cols);
    if (total <= 0) return;
    ds41_swiglu_clamp_f32_to_f32(gate, up, out, int(total), limit, s);
}

}  // namespace

void * Ds41Dspark::alloc(size_t bytes) {
    if (!bytes) return nullptr;
    void * ptr = nullptr;
    ds41_check(cudaMalloc(&ptr, bytes), "allocating DSpark CUDA memory");
    memory_.emplace_back(ptr);
    total_device_bytes_ += bytes;
    return ptr;
}

const void * Ds41Dspark::upload(const void * src, size_t bytes) {
    void * ptr = alloc(bytes);
    ds41_check(cudaMemcpyAsync(ptr, src, bytes, cudaMemcpyHostToDevice, stream_), "uploading DSpark weights");
    ds41_check(cudaStreamSynchronize(stream_), "syncing DSpark weight upload");
    return ptr;
}

Ds41Dspark::Ds41Dspark(const GgufFile & g, Ds41DsparkConfig dcfg, const Ds41Config & target_cfg,
                       Ds41RowReader & embed_reader, KvMemory & kv_memory, bool reference_quant, cudaStream_t stream,
                       float conf_thresh)
    : cfg_(std::move(dcfg)), embed_reader_(embed_reader), reference_quant_(reference_quant),
      stream_(stream), conf_thresh_(conf_thresh) {
    ds41_validate_dspark_schema(g, cfg_);

    const auto put = [this](const void * data, size_t bytes) { return upload(data, bytes); };
    auto load_vec = [&](const std::string & name) {
        const auto & t = g.tensors.at(name);
        const auto raw = g.read(t);
        std::vector<float> dec(tensor_elems(t));
        dequantize_host(t.type, raw.data(), dec.data(), dec.size());
        return static_cast<const float *>(upload(dec.data(), dec.size() * sizeof(float)));
    };
    auto load_mat = [&](const std::string & name, int groups = 1) {
        const auto & t = g.tensors.at(name);
        auto raw = g.read(t);
        const int cols = int(t.ne[0]);
        const int rows = int(tensor_elems(t) / size_t(cols));
        Ds41Matrix res;
        if (t.type == GGML_F32) {
            res.mat = {upload(raw.data(), raw.size()), GGML_F32, rows, cols};
        } else {
            const auto * fmt = weight_format(t.type);
            if (!fmt) throw std::runtime_error("deepseek41 dspark: no CUDA WeightFormat for " + name);
            res.mat = fmt->load(raw, rows, cols, put, stream_);
            if (!res.mat.fmt || res.mat.fmt->basis() != Basis::Plain)
                throw std::runtime_error("deepseek41 dspark: unsupported layout for " + name);
        }
        if (groups > 1) {
            const int per = rows / groups;
            const Mat & m = res.mat;
            const size_t rb = m.fmt ? m.fmt->row_bytes(cols) : size_t(cols) * sizeof(float);
            const size_t ab = m.fmt ? m.fmt->aux_row_bytes(cols) : 0;
            if (!rb || (m.aux && !ab)) throw std::runtime_error("deepseek41 dspark: cannot slice " + name);
            for (int gr = 0; gr < groups; ++gr) {
                Mat part = m;
                const size_t off = size_t(gr) * size_t(per);
                part.rows = per;
                part.p = static_cast<const char *>(m.p) + off * rb;
                if (m.aux) part.aux = static_cast<const char *>(m.aux) + off * ab;
                res.groups.push_back(part);
            }
        }
        return res;
    };
    auto load_exp_stack = [&](const std::string & name) {
        const auto & t = g.tensors.at(name);
        auto raw = g.read(t);
        const int cols = int(t.ne[0]);
        const int rows_total = int(t.ne[1] * t.ne[2]);
        const auto * fmt = weight_format(t.type);
        if (!fmt) throw std::runtime_error("deepseek41 dspark: no CUDA WeightFormat for experts " + name);
        Mat m = fmt->load(raw, rows_total, cols, put, stream_);
        if (!m.fmt || !m.fmt->has_expert_matvec())
            throw std::runtime_error("deepseek41 dspark: format lacks expert_matvec for " + name);
        return m;
    };

    fc_ = load_mat("fc.weight");
    enc_norm_ = load_vec("enc.output_norm.weight");
    output_norm_ = load_vec("output_norm.weight");
    {
        const auto & mw1 = g.tensors.at("markov_w1.weight");
        if (mw1.type != GGML_BF16 && mw1.type != GGML_F16)
            throw std::runtime_error("deepseek41 dspark: markov_w1.weight must be BF16 or F16");
        markov_w1_bf16_ = (mw1.type == GGML_BF16);
        const auto raw = g.read(mw1);
        markov_w1_ = upload(raw.data(), raw.size());
    }
    markov_w2_ = load_mat("markov_w2.weight");
    if (cfg_.has_confidence_head) conf_proj_ = load_vec("conf_proj.weight");

    // Precompute window RoPE frequencies matching target window RoPE.
    Ds41Config rope_cfg = target_cfg;
    rope_cfg.rope_dim = cfg_.rope_dim;
    rope_cfg.rope_theta = cfg_.rope_theta;
    const auto freqs = ds41_rope_freqs(rope_cfg, false);
    rope_freqs_ = static_cast<const float *>(upload(freqs.data(), freqs.size() * sizeof(float)));

    // Pre-decode noise/mask token embedding once.
    host_emb_.resize(size_t(cfg_.hidden));
    const int64_t noise_row = int64_t(cfg_.noise_token_id);
    embed_reader_.gather_f32(&noise_row, 1, host_emb_.data(), reference_quant_);
    noise_embed_ = static_cast<const float *>(upload(host_emb_.data(), size_t(cfg_.hidden) * sizeof(float)));

    layers_.resize(size_t(cfg_.n_layer));
    for (int l = 0; l < cfg_.n_layer; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        auto & w = layers_[size_t(l)];
        w.attn = {load_mat(p + "hc_attn_fn.weight"), load_vec(p + "attn_norm.weight"),
                  load_vec(p + "hc_attn_scale.weight"), load_vec(p + "hc_attn_base.weight")};
        w.ffn = {load_mat(p + "hc_ffn_fn.weight"), load_vec(p + "ffn_norm.weight"),
                 load_vec(p + "hc_ffn_scale.weight"), load_vec(p + "hc_ffn_base.weight")};
        w.qa = load_mat(p + "attn_q_a.weight");
        w.qa_norm = load_vec(p + "attn_q_a_norm.weight");
        w.qb = load_mat(p + "attn_q_b.weight");
        w.kv = load_mat(p + "attn_kv.weight");
        w.kv_norm = load_vec(p + "attn_kv_a_norm.weight");
        w.sinks = load_vec(p + "attn_sinks.weight");
        if (g.tensors.count(p + "attn_output_a.slice.0.weight")) {
            for (int gr = 0; gr < cfg_.o_groups; ++gr) {
                auto sl = load_mat(p + "attn_output_a.slice." + std::to_string(gr) + ".weight");
                w.oa.groups.push_back(sl.mat);
            }
            w.oa.mat = w.oa.groups.front();
        } else {
            w.oa = load_mat(p + "attn_output_a.weight", cfg_.o_groups);
        }
        w.ob = load_mat(p + "attn_output_b.weight");
        w.router = load_mat(p + "ffn_gate_inp.weight");
        w.router_bias = load_vec(p + "exp_probs_b.bias");
        if (cfg_.n_expert_shared) {
            w.shared_gate = load_mat(p + "ffn_gate_shexp.weight");
            w.shared_up = load_mat(p + "ffn_up_shexp.weight");
            w.shared_down = load_mat(p + "ffn_down_shexp.weight");
        }
        w.exp_gate = load_exp_stack(p + "ffn_gate_exps.weight");
        w.exp_up = load_exp_stack(p + "ffn_up_exps.weight");
        w.exp_down = load_exp_stack(p + "ffn_down_exps.weight");
        // Dispatch dedup through WeightFormat capability (MXFP4 supports dedup; X3 deduplicates internally).
        w.exp_use_dedup = w.exp_gate.fmt->has_expert_dedup() &&
                          w.exp_gate.fmt == w.exp_up.fmt && w.exp_up.fmt == w.exp_down.fmt;
    }

    // Context KV ring matches the target SWA ring retention so prefix reuse stays valid (allocated through KvMemory).
    ring_cap_ = std::max(cfg_.sliding_window + kDs41VerifyMax + 16, cfg_.sliding_window + kDs41PrefixSlack);
    max_ctx_batch_ = ring_cap_;
    ctx_kv_.init(kv_memory, cfg_.n_layer, ring_cap_, size_t(cfg_.head_dim) * sizeof(float), 0);
    total_device_bytes_ += ctx_kv_.pool->bytes(KvTier::device);

    const int B = cfg_.block_size;
    const int H = cfg_.hidden, F = cfg_.ff_exp, D = cfg_.head_dim, nh = cfg_.n_heads;
    const int K = cfg_.n_experts_used, E = cfg_.n_experts, hc = cfg_.hc_mult;
    const int n_taps = int(cfg_.target_layers.size());
    const int max_ctx_batch = max_ctx_batch_;

    auto fbuf = [&](size_t n) { return static_cast<float *>(alloc(n * sizeof(float))); };
    auto ibuf = [&](size_t n) { return static_cast<int *>(alloc(n * sizeof(int))); };

    taps_ = fbuf(size_t(max_ctx_batch) * size_t(n_taps) * size_t(H));
    tap_scales_ = fbuf(size_t(max_ctx_batch));
    fused_ = fbuf(size_t(max_ctx_batch) * size_t(H));
    kv_tmp_ = fbuf(size_t(max_ctx_batch) * size_t(D));
    const size_t proj_half_elems = std::max<size_t>({
        size_t(max_ctx_batch) * size_t(n_taps) * size_t(H),
        size_t(B) * size_t(nh) * size_t(D),
        size_t(B) * size_t(hc) * size_t(H),
        size_t(B) * size_t(cfg_.q_lora_rank),
        size_t(B) * size_t(cfg_.o_groups) * size_t(cfg_.o_lora_rank),
        size_t(B) * size_t(F) * size_t(std::max(1, cfg_.n_expert_shared)),
    });
    x_in_half_ = static_cast<__half *>(alloc(size_t(B) * size_t(H) * sizeof(__half)));
    proj_half_ = static_cast<__half *>(alloc(proj_half_elems * sizeof(__half)));

    blk_emb_ = fbuf(size_t(B) * size_t(H));
    h_ = fbuf(size_t(B) * size_t(hc) * size_t(H));
    pre_ = fbuf(size_t(B) * size_t(hc));
    post_ = fbuf(size_t(B) * size_t(hc));
    comb_ = fbuf(size_t(B) * size_t(hc) * size_t(hc));
    mix_ = fbuf(size_t(B) * size_t((2 + hc) * hc));
    x_ = fbuf(size_t(B) * size_t(H));
    y_ = fbuf(size_t(B) * size_t(H));
    qr_ = fbuf(size_t(B) * size_t(cfg_.q_lora_rank));
    q_ = fbuf(size_t(B) * size_t(nh) * size_t(D));
    kv_blk_ = fbuf(size_t(B) * size_t(D));
    att_ = fbuf(size_t(B) * size_t(nh) * size_t(D));
    o_mid_ = fbuf(size_t(B) * size_t(cfg_.o_groups) * size_t(cfg_.o_lora_rank));
    gin_ = fbuf(size_t(B) * size_t((nh * D) / cfg_.o_groups));
    gout_ = fbuf(size_t(B) * size_t(cfg_.o_lora_rank));

    route_scores_ = fbuf(size_t(B) * size_t(E));
    exp_ids_ = ibuf(size_t(B) * size_t(K));
    route_w_ = fbuf(size_t(B) * size_t(K));
    id_slot_of_ = ibuf(size_t(E));
    {
        std::vector<int> ident(static_cast<size_t>(E));
        std::iota(ident.begin(), ident.end(), 0);
        ds41_check(cudaMemcpyAsync(id_slot_of_, ident.data(), size_t(E) * sizeof(int),
                                   cudaMemcpyHostToDevice, stream_), "uploading DSpark identity slots");
    }
    exp_slots_ = ibuf(size_t(B) * size_t(K));
    dmap_gu_ = ibuf(size_t(B) * size_t(K) * size_t(kDedupStride));
    dmap_dn_ = ibuf(size_t(B) * size_t(K) * size_t(kDedupStride));

    if (cfg_.n_expert_shared) {
        const size_t sh_w = size_t(F) * size_t(cfg_.n_expert_shared);
        sh_gate_ = fbuf(size_t(B) * sh_w);
        sh_up_ = fbuf(size_t(B) * sh_w);
        sh_act_ = fbuf(size_t(B) * sh_w);
        sh_out_ = fbuf(size_t(B) * size_t(H));
    }
    // Single contiguous gate+up allocation so yb > ya for X3Format::expert_matvec2.
    exp_gate_b_ = static_cast<__nv_bfloat16 *>(alloc(size_t(2) * size_t(B) * size_t(K) * size_t(F) * sizeof(__nv_bfloat16)));
    exp_up_b_ = exp_gate_b_ + size_t(B) * size_t(K) * size_t(F);
    exp_act_h_ = static_cast<__half *>(alloc(size_t(B) * size_t(K) * size_t(F) * sizeof(__half)));
    exp_down_b_ = static_cast<__nv_bfloat16 *>(alloc(size_t(B) * size_t(K) * size_t(H) * sizeof(__nv_bfloat16)));

    h_final_ = fbuf(size_t(B) * size_t(H));
    logits_ = fbuf(size_t(B) * size_t(cfg_.vocab));
    markov_lat_ = fbuf(size_t(cfg_.markov_rank));
    markov_lat_h_ = static_cast<__half *>(alloc(size_t(cfg_.markov_rank) * sizeof(__half)));
    markov_bias_ = fbuf(size_t(cfg_.vocab));
    dev_toks_ = ibuf(size_t(B + 1));
    dev_confs_ = fbuf(size_t(B));

    ds41_check(cudaStreamSynchronize(stream_), "finishing DSpark initialization");
    std::fprintf(stderr, "deepseek41: DSpark drafter loaded (%d layers, B=%d, %d experts K=%d, %.2f GiB VRAM, exp=%s)\n",
                 cfg_.n_layer, cfg_.block_size, cfg_.n_experts, cfg_.n_experts_used,
                 double(total_device_bytes_) / double(size_t(1) << 30),
                 layers_.front().exp_gate.fmt->name());
}

void Ds41Dspark::reset() {
    ctx_pos_ = 0;
    ctx_valid_from_ = 0;
}

void Ds41Dspark::rewind(int pos) {
    if (pos < 0) pos = 0;
    ctx_pos_ = std::min(ctx_pos_, pos);
    if (ctx_pos_ < ctx_valid_from_) ctx_valid_from_ = ctx_pos_;
}

int Ds41Dspark::tap_index(int layer) const {
    for (size_t i = 0; i < cfg_.target_layers.size(); ++i)
        if (cfg_.target_layers[i] == layer) return int(i);
    return -1;
}

void Ds41Dspark::project(const Mat & w, const float * x_f32, const __half * x_h, float * y_f32, int n) {
    if (n <= 0) return;
    if (!w.fmt) {
        if (w.type != GGML_F32) throw std::runtime_error("deepseek41 dspark: unformatted non-F32 matrix");
        common::mv_f32(static_cast<const float *>(w.p), x_f32, y_f32, w.rows, w.cols, n, stream_);
        return;
    }
    const int step = std::max(1, w.fmt->max_matvec_cols());
    for (int d = 0; d < n; d += step) {
        const int nd = std::min(step, n - d);
        const __half * xin_h = x_h ? (x_h + size_t(d) * size_t(w.cols)) : proj_half_;
        if (!x_h) common::f32_to_half(x_f32 + size_t(d) * size_t(w.cols), proj_half_, nd * w.cols, stream_);
        w.fmt->matvec_f32(w, xin_h, y_f32 + size_t(d) * size_t(w.rows), nd, stream_);
    }
}

void Ds41Dspark::mhc_prepare(const Ds41Mhc & w, const float * h_in, float * pre_io, float * x_out,
                             __half * x_h_out, float * mix_out, float * post_out, float * comb_out, int n) {
    if (cfg_.hc_single_pass) {
        project(w.fn.mat, h_in, nullptr, mix_out, n);
        ds41_hc_mixes(h_in, mix_out, w.scale, w.base, pre_io, post_out, comb_out,
                      cfg_.hc_mult, cfg_.hidden, cfg_.hc_sinkhorn_iters, cfg_.rms_eps, cfg_.hc_eps, n, stream_);
        ds41_hc_pre(h_in, pre_io, x_out, cfg_.hc_mult, cfg_.hidden, n, stream_);
        common::rmsnorm(x_out, w.norm, x_out, x_h_out, cfg_.hidden, cfg_.rms_eps, stream_, n);
    } else {
        ds41_hc_pre(h_in, pre_io, x_out, cfg_.hc_mult, cfg_.hidden, n, stream_);
        common::rmsnorm(x_out, w.norm, x_out, x_h_out, cfg_.hidden, cfg_.rms_eps, stream_, n);
        project(w.fn.mat, h_in, nullptr, mix_out, n);
        ds41_hc_mixes(h_in, mix_out, w.scale, w.base, pre_io, post_out, comb_out,
                      cfg_.hc_mult, cfg_.hidden, cfg_.hc_sinkhorn_iters, cfg_.rms_eps, cfg_.hc_eps, n, stream_);
    }
}

void Ds41Dspark::capture_tap(int layer, const float * h_hc, const float * pre, int keep_offset, int keep_n) {
    const int k = tap_index(layer);
    if (k < 0 || keep_n <= 0) return;
    const int H = cfg_.hidden, hc = cfg_.hc_mult;
    const int stride = int(cfg_.target_layers.size()) * H;
    const float * h_src = h_hc + size_t(keep_offset) * size_t(hc) * size_t(H);
    const float * pre_src = pre ? (pre + size_t(keep_offset) * size_t(hc)) : nullptr;
    ds41_hc_collapse_into(h_src, pre_src, taps_, k * H, stride, hc, H, keep_n, stream_);
}

void Ds41Dspark::ingest_context(int pos, int n) {
    if (n <= 0) return;
    const int H = cfg_.hidden, D = cfg_.head_dim, rd = cfg_.rope_dim;
    if (n > max_ctx_batch_)
        throw std::invalid_argument("deepseek41 dspark: ingest_context batch exceeds buffer");

    if (fc_.mat.fmt) {
        const int tap_w = int(cfg_.target_layers.size()) * H;
        ds41_dspark_f32_to_half_rowscale(taps_, proj_half_, tap_scales_, n, tap_w, stream_);
        project(fc_.mat, taps_, proj_half_, fused_, n);
        ds41_dspark_scale_rows(fused_, tap_scales_, n, H, stream_);
    } else {
        project(fc_.mat, taps_, nullptr, fused_, n);
    }
    common::rmsnorm(fused_, enc_norm_, fused_, nullptr, H, cfg_.rms_eps, stream_, n);

    for (int l = 0; l < cfg_.n_layer; ++l) {
        const auto & w = layers_[size_t(l)];
        project(w.kv.mat, fused_, nullptr, kv_tmp_, n);
        common::rmsnorm(kv_tmp_, w.kv_norm, kv_tmp_, nullptr, D, cfg_.rms_eps, stream_, n);
        ds41_rope_tail(kv_tmp_, 1, D, rd, rope_freqs_, pos, 1, false, n, stream_);
        ds41_swa_write_ring(kv_tmp_, ctx_kv_.row(l, true, 0), D, ring_cap_, pos, n, stream_);
    }
    if (pos == 0 || pos > ctx_pos_) ctx_valid_from_ = pos;
    ctx_pos_ = pos + n;
    if (ctx_pos_ > ring_cap_) ctx_valid_from_ = std::max(ctx_valid_from_, ctx_pos_ - ring_cap_);
}

std::vector<uint32_t> Ds41Dspark::draft(uint32_t anchor, int anchor_pos, int max_draft, const Mat & lm_head,
                                        std::vector<float> * confs_out) {
    const int B = cfg_.block_size;
    const int max_slots = max_draft_slots();
    const int mk = std::min(max_draft, max_slots);
    const int need_from = std::max(0, anchor_pos - cfg_.sliding_window + 1);
    if (mk <= 0 || ctx_pos_ < anchor_pos || need_from < ctx_valid_from_) return {};

    const int H = cfg_.hidden, F = cfg_.ff_exp, D = cfg_.head_dim, nh = cfg_.n_heads;
    const int rd = cfg_.rope_dim, K = cfg_.n_experts_used, E = cfg_.n_experts, hc = cfg_.hc_mult;
    const int og = cfg_.o_groups, orank = cfg_.o_lora_rank, gwidth = (nh * D) / og;

    // 1. Build block embeddings [embed(anchor), embed(noise) x (B-1)] and broadcast to hc streams.
    const int64_t anchor_row = int64_t(anchor);
    embed_reader_.gather_f32(&anchor_row, 1, host_emb_.data(), reference_quant_);
    ds41_check(cudaMemcpyAsync(blk_emb_, host_emb_.data(), size_t(H) * sizeof(float),
                               cudaMemcpyHostToDevice, stream_), "uploading DSpark anchor embed");
    for (int t = 1; t < B; ++t) {
        ds41_check(cudaMemcpyAsync(blk_emb_ + size_t(t) * size_t(H), noise_embed_, size_t(H) * sizeof(float),
                                   cudaMemcpyDeviceToDevice, stream_), "copying DSpark noise embed");
    }
    ds41_broadcast_embed(blk_emb_, h_, hc, H, B, stream_);
    if (!cfg_.hc_single_pass) ds41_init_pre(pre_, hc, B, stream_);

    // 2. Run 3 DSpark layers over the B-token block.
    const float attn_scale = 1.0f / std::sqrt(float(D));
    for (int l = 0; l < cfg_.n_layer; ++l) {
        const auto & w = layers_[size_t(l)];

        // Attention sublayer (mHC -> qa/qb/kv -> bidirectional SWA+block MQA -> inv RoPE -> oa/ob -> mHC post)
        mhc_prepare(w.attn, h_, pre_, x_, x_in_half_, mix_, post_, comb_, B);
        project(w.qa.mat, x_, x_in_half_, qr_, B);
        common::rmsnorm(qr_, w.qa_norm, qr_, nullptr, cfg_.q_lora_rank, cfg_.rms_eps, stream_, B);
        project(w.qb.mat, qr_, nullptr, q_, B);
        ds41_rope_tail(q_, nh, D, rd, rope_freqs_, anchor_pos, 1, false, B, stream_);

        project(w.kv.mat, x_, x_in_half_, kv_blk_, B);
        common::rmsnorm(kv_blk_, w.kv_norm, kv_blk_, nullptr, D, cfg_.rms_eps, stream_, B);
        ds41_rope_tail(kv_blk_, 1, D, rd, rope_freqs_, anchor_pos, 1, false, B, stream_);

        ds41_dspark_swa_attn(q_, w.sinks, ctx_kv_.row(l, true, 0), kv_blk_, att_,
                             nh, D, cfg_.sliding_window, ring_cap_, anchor_pos, B, attn_scale, stream_);
        ds41_rope_tail(att_, nh, D, rd, rope_freqs_, anchor_pos, 1, true, B, stream_);

        for (int gr = 0; gr < og; ++gr) {
            common::gather_cols(att_, nh * D, gr * gwidth, gwidth, B, gin_, stream_);
            project(w.oa.groups[size_t(gr)], gin_, nullptr, gout_, B);
            ds41_scatter_cols(gout_, orank, og * orank, gr * orank, B, o_mid_, stream_);
        }
        project(w.ob.mat, o_mid_, nullptr, y_, B);
        ds41_hc_post(y_, h_, post_, comb_, h_, hc, H, B, stream_);

        // FFN sublayer (mHC -> shared expert + router + 128 resident experts K=3 -> moe_sum -> mHC post)
        mhc_prepare(w.ffn, h_, pre_, x_, x_in_half_, mix_, post_, comb_, B);
        const float * shared_ptr = nullptr;
        if (cfg_.n_expert_shared) {
            const int sh_w = F * cfg_.n_expert_shared;
            project(w.shared_gate.mat, x_, x_in_half_, sh_gate_, B);
            project(w.shared_up.mat, x_, x_in_half_, sh_up_, B);
            swiglu_clamp_f32_rows(sh_gate_, sh_up_, sh_act_, B, sh_w, cfg_.swiglu_clamp_shexp[size_t(l)], stream_);
            project(w.shared_down.mat, sh_act_, nullptr, sh_out_, B);
            shared_ptr = sh_out_;
        }
        project(w.router.mat, x_, x_in_half_, route_scores_, B);
        moe_common::route_sqrt_softplus(route_scores_, w.router_bias, exp_ids_, route_w_, E, K,
                                        cfg_.expert_weights_norm, cfg_.expert_weights_scale, stream_, B);
        const int total_asg = B * K;
        if (w.exp_use_dedup) {
            moe_dedup_maps(exp_ids_, id_slot_of_, total_asg, K, exp_slots_, dmap_gu_, dmap_dn_, total_asg, stream_);
            w.exp_gate.fmt->expert_matvec_dedup2(w.exp_gate, w.exp_up, x_in_half_, exp_gate_b_, exp_up_b_,
                                                 F, dmap_gu_, total_asg, stream_);
            moe_common::swiglu_clamp_bf16(exp_gate_b_, exp_up_b_, exp_act_h_, total_asg * F,
                                          cfg_.swiglu_clamp_exp[size_t(l)], stream_);
            w.exp_down.fmt->expert_matvec_dedup(w.exp_down, exp_act_h_, exp_down_b_, H, dmap_dn_, total_asg, stream_);
        } else {
            if (w.exp_gate.fmt == w.exp_up.fmt && (w.exp_gate.fmt->has_expert_matvec2() || w.exp_gate.type == GGML_X3)) {
                w.exp_gate.fmt->expert_matvec2(w.exp_gate, w.exp_up, x_in_half_, exp_gate_b_, exp_up_b_,
                                               F, exp_ids_, B, K, stream_);
            } else {
                w.exp_gate.fmt->expert_matvec(w.exp_gate, x_in_half_, exp_gate_b_, F, exp_ids_, B, K, false, stream_);
                w.exp_up.fmt->expert_matvec(w.exp_up, x_in_half_, exp_up_b_, F, exp_ids_, B, K, false, stream_);
            }
            moe_common::swiglu_clamp_bf16(exp_gate_b_, exp_up_b_, exp_act_h_, total_asg * F,
                                          cfg_.swiglu_clamp_exp[size_t(l)], stream_);
            w.exp_down.fmt->expert_matvec(w.exp_down, exp_act_h_, exp_down_b_, H, exp_ids_, B, K, true, stream_);
        }
        moe_common::moe_sum(exp_down_b_, route_w_, shared_ptr, y_, K, H, stream_, B);
        ds41_hc_post(y_, h_, post_, comb_, h_, hc, H, B, stream_);
    }

    // 3. Final collapse + output_norm + target LM head on the active slots.
    const int slot0 = cfg_.sample_from_anchor ? 0 : 1;
    ds41_hc_collapse_into(h_, nullptr, h_final_, 0, H, hc, H, B, stream_);
    common::rmsnorm(h_final_, output_norm_, h_final_, x_in_half_, H, cfg_.rms_eps, stream_, B);
    project(lm_head, h_final_ + size_t(slot0) * size_t(H), x_in_half_ + size_t(slot0) * size_t(H),
            logits_, mk);

    // 4. Sequential Markov chain (+ optional confidence head).
    const int a_int = int(anchor);
    const int V = cfg_.vocab, R = cfg_.markov_rank;
    ds41_check(cudaMemcpyAsync(dev_toks_, &a_int, sizeof(int), cudaMemcpyHostToDevice, stream_),
               "uploading DSpark anchor token");
    for (int k = 0; k < mk; ++k) {
        ds41_dspark_gather_row(markov_w1_, markov_w1_bf16_, dev_toks_ + k, markov_lat_, markov_lat_h_, V, R, stream_);
        project(markov_w2_.mat, markov_lat_, markov_lat_h_, markov_bias_, 1);
        ds41_dspark_add_inplace(logits_ + size_t(k) * size_t(V), markov_bias_, V, stream_);
        common::argmax(logits_ + size_t(k) * size_t(V), V, dev_toks_ + k + 1, stream_);
        if (conf_proj_) {
            ds41_dspark_conf_dot(conf_proj_, h_final_ + size_t(slot0 + k) * size_t(H), markov_lat_,
                                 H, R, dev_confs_ + k, stream_);
        }
    }

    std::vector<int> h_toks(size_t(mk + 1), 0);
    std::vector<float> h_confs(size_t(mk), 1.0f);
    ds41_check(cudaMemcpyAsync(h_toks.data(), dev_toks_, h_toks.size() * sizeof(int),
                               cudaMemcpyDeviceToHost, stream_), "reading DSpark draft tokens");
    if (conf_proj_) {
        ds41_check(cudaMemcpyAsync(h_confs.data(), dev_confs_, h_confs.size() * sizeof(float),
                                   cudaMemcpyDeviceToHost, stream_), "reading DSpark confidences");
    }
    ds41_check(cudaStreamSynchronize(stream_), "syncing DSpark draft output");

    std::vector<uint32_t> out;
    out.reserve(size_t(mk));
    for (int k = 0; k < mk; ++k) {
        if (conf_proj_ && conf_thresh_ > 0.0f && h_confs[size_t(k)] < conf_thresh_) break;
        out.push_back(uint32_t(h_toks[size_t(k + 1)]));
    }
    if (confs_out) *confs_out = std::move(h_confs);
    return out;
}

}  // namespace tqllm
