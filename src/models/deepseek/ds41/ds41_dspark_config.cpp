#include "ds41_dspark_config.hpp"
#include "ds41_plan.hpp"

#include "hf_folder.hpp"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <stdexcept>

namespace tqllm {
namespace {

void require_tensor_shape(const GgufFile & g, const std::string & name, std::initializer_list<uint64_t> dims) {
    const auto it = g.tensors.find(name);
    if (it == g.tensors.end()) throw std::runtime_error("deepseek41 dspark: missing tensor " + name);
    const auto & ne = it->second.ne;
    if (ne.size() != dims.size()) throw std::runtime_error("deepseek41 dspark: bad rank for " + name);
    size_t i = 0;
    for (uint64_t d : dims) {
        if (ne[i] != d) throw std::runtime_error("deepseek41 dspark: bad shape for " + name);
        ++i;
    }
}

}  // namespace

GgufFile ds41_open_dspark(const std::string & path) {
    std::error_code ec;
    if (std::filesystem::is_directory(path, ec)) return hf_open_ds41_dspark(path);
    return gguf_open(path);
}

Ds41DsparkSplitInfo ds41_dspark_split_info(const std::string & path) {
    const GgufFile g = ds41_open_dspark(path);
    Ds41DsparkSplitInfo info;
    size_t total = 0;
    for (const auto & [name, t] : g.tensors) {
        (void)name;
        total += size_t(t.bytes);
    }
    // Headroom for context KV rings, block scratch, and alignment padding.
    info.vram_bytes = total + (size_t(192) << 20);
    const auto tl_it = g.kv.find("dflash.target_layers");
    if (tl_it != g.kv.end() && !tl_it->second.arr.empty()) {
        int mn = int(tl_it->second.arr.front());
        for (double v : tl_it->second.arr) mn = std::min(mn, int(v));
        info.min_target_layer = mn;
    }
    return info;
}

size_t ds41_dspark_estimate_bytes(const std::string & path) {
    return ds41_dspark_split_info(path).vram_bytes;
}

Ds41DsparkConfig ds41_parse_dspark_config(const GgufFile & g, const Ds41Config & target) {
    const std::string arch = g.str("general.architecture");
    if (arch != "dflash")
        throw std::runtime_error("deepseek41 dspark: expected general.architecture == 'dflash', got '" + arch + "'");
    auto req_i = [&](const char * k) {
        if (!g.has(k)) throw std::runtime_error(std::string("deepseek41 dspark: missing metadata key ") + k);
        return int(g.num(k));
    };
    auto req_f = [&](const char * k) {
        if (!g.has(k)) throw std::runtime_error(std::string("deepseek41 dspark: missing metadata key ") + k);
        return float(g.num(k));
    };

    Ds41DsparkConfig c;
    c.n_layer = req_i("dflash.block_count");
    c.hidden = req_i("dflash.embedding_length");
    c.ff_exp = g.has("dflash.expert_feed_forward_length") ? int(g.num("dflash.expert_feed_forward_length"))
                                                          : req_i("dflash.feed_forward_length");
    c.n_heads = req_i("dflash.attention.head_count");
    c.head_dim = req_i("dflash.attention.key_length");
    c.rope_dim = req_i("dflash.rope.dimension_count");
    c.q_lora_rank = req_i("dflash.attention.q_lora_rank");
    c.o_groups = req_i("dflash.attention.output_group_count");
    c.o_lora_rank = req_i("dflash.attention.output_lora_rank");
    c.sliding_window = req_i("dflash.attention.sliding_window");
    c.rope_theta = req_f("dflash.rope.freq_base");
    c.rms_eps = req_f("dflash.attention.layer_norm_rms_epsilon");

    c.hc_mult = int(g.num("dflash.hyper_connection.count", 4));
    c.hc_sinkhorn_iters = int(g.num("dflash.hyper_connection.sinkhorn_iterations", 20));
    c.hc_eps = float(g.num("dflash.hyper_connection.epsilon", 1e-6));
    c.hc_single_pass = g.num("dflash.hyper_connection.single_pass", 1.0) != 0.0;

    c.n_experts = req_i("dflash.expert_count");
    c.n_experts_used = req_i("dflash.expert_used_count");
    c.n_expert_shared = int(g.num("dflash.expert_shared_count", 1));
    c.expert_weights_scale = float(g.num("dflash.expert_weights_scale", 1.5));
    c.expert_weights_norm = g.num("dflash.expert_weights_norm", 1.0) != 0.0;

    c.block_size = req_i("dflash.block_size");
    const double mask_d = g.num("tokenizer.ggml.mask_token_id", 128799);
    if (!std::isfinite(mask_d) || mask_d < 0.0 || mask_d > double(UINT32_MAX) || std::floor(mask_d) != mask_d)
        throw std::runtime_error("deepseek41 dspark: invalid mask_token_id");
    c.noise_token_id = uint32_t(mask_d);
    c.sample_from_anchor = g.num("dflash.sample_from_anchor", 1.0) != 0.0;
    c.has_confidence_head = g.num("dflash.has_confidence_head", 0.0) != 0.0 && g.tensors.count("conf_proj.weight") != 0;

    const auto tl_it = g.kv.find("dflash.target_layers");
    if (tl_it == g.kv.end() || tl_it->second.arr.empty())
        throw std::runtime_error("deepseek41 dspark: missing dflash.target_layers");
    c.target_layers.reserve(tl_it->second.arr.size());
    for (double v : tl_it->second.arr) {
        if (!std::isfinite(v) || v < 0.0 || v > double(target.n_layer) || std::floor(v) != v)
            throw std::runtime_error("deepseek41 dspark: invalid target_layer value");
        c.target_layers.push_back(int(v));
    }

    auto clamp_vec = [&](const char * k) {
        const auto it = g.kv.find(k);
        if (it != g.kv.end() && int(it->second.arr.size()) == c.n_layer) {
            std::vector<float> out;
            out.reserve(it->second.arr.size());
            for (double v : it->second.arr) out.push_back(float(v));
            return out;
        }
        return std::vector<float>(size_t(c.n_layer), 10.0f);
    };
    c.swiglu_clamp_exp = clamp_vec("dflash.swiglu_clamp_exp");
    c.swiglu_clamp_shexp = clamp_vec("dflash.swiglu_clamp_shexp");

    const auto mw1 = g.tensors.find("markov_w1.weight");
    if (mw1 == g.tensors.end() || mw1->second.ne.size() != 2)
        throw std::runtime_error("deepseek41 dspark: missing or invalid markov_w1.weight");
    c.markov_rank = int(mw1->second.ne[0]);
    c.vocab = int(mw1->second.ne[1]);

    if (c.n_layer <= 0 || c.block_size < 2 || c.block_size > kDs41VerifyMax - 1)
        throw std::runtime_error("deepseek41 dspark: unsupported block_count or block_size");
    if (c.hidden != target.hidden || c.vocab != target.vocab || c.n_heads != target.n_heads ||
        c.head_dim != target.head_dim || c.rope_dim != target.rope_dim || c.o_groups != target.o_groups ||
        c.o_lora_rank != target.o_lora_rank || c.hc_mult != target.hc_mult)
        throw std::runtime_error("deepseek41 dspark: geometry does not match target DeepSeek-V4.1 model");
    if (c.noise_token_id >= uint32_t(c.vocab))
        throw std::runtime_error("deepseek41 dspark: mask_token_id out of vocab range");
    if (c.n_experts <= 0 || c.n_experts_used <= 0 || c.n_experts_used > c.n_experts || c.sliding_window <= 0)
        throw std::runtime_error("deepseek41 dspark: invalid expert or sliding_window configuration");
    for (int tl_id : c.target_layers) {
        if (tl_id < 0 || tl_id >= target.n_layer)
            throw std::runtime_error("deepseek41 dspark: target_layer out of range");
    }
    {
        auto sorted_tl = c.target_layers;
        std::sort(sorted_tl.begin(), sorted_tl.end());
        if (std::adjacent_find(sorted_tl.begin(), sorted_tl.end()) != sorted_tl.end())
            throw std::runtime_error("deepseek41 dspark: duplicate target_layers");
    }
    return c;
}

void ds41_validate_dspark_schema(const GgufFile & g, const Ds41DsparkConfig & c) {
    const uint64_t H = uint64_t(c.hidden), F = uint64_t(c.ff_exp), D = uint64_t(c.head_dim);
    const uint64_t nh = uint64_t(c.n_heads), qr = uint64_t(c.q_lora_rank);
    const uint64_t og = uint64_t(c.o_groups), orank = uint64_t(c.o_lora_rank);
    const uint64_t E = uint64_t(c.n_experts), hc = uint64_t(c.hc_mult);
    const uint64_t hc_dim = hc * H, hc_mix = (2 + hc) * hc;
    const uint64_t n_taps = uint64_t(c.target_layers.size());

    require_tensor_shape(g, "fc.weight", {n_taps * H, H});
    require_tensor_shape(g, "enc.output_norm.weight", {H});
    require_tensor_shape(g, "output_norm.weight", {H});
    require_tensor_shape(g, "markov_w1.weight", {uint64_t(c.markov_rank), uint64_t(c.vocab)});
    require_tensor_shape(g, "markov_w2.weight", {uint64_t(c.markov_rank), uint64_t(c.vocab)});
    if (c.has_confidence_head)
        require_tensor_shape(g, "conf_proj.weight", {H + uint64_t(c.markov_rank), 1u});

    for (int l = 0; l < c.n_layer; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        require_tensor_shape(g, p + "attn_norm.weight", {H});
        require_tensor_shape(g, p + "ffn_norm.weight", {H});
        require_tensor_shape(g, p + "attn_q_a.weight", {H, qr});
        require_tensor_shape(g, p + "attn_q_a_norm.weight", {qr});
        require_tensor_shape(g, p + "attn_q_b.weight", {qr, nh * D});
        require_tensor_shape(g, p + "attn_kv.weight", {H, D});
        require_tensor_shape(g, p + "attn_kv_a_norm.weight", {D});
        require_tensor_shape(g, p + "attn_sinks.weight", {nh});
        if (g.tensors.count(p + "attn_output_a.slice.0.weight")) {
            for (int gr = 0; gr < c.o_groups; ++gr)
                require_tensor_shape(g, p + "attn_output_a.slice." + std::to_string(gr) + ".weight",
                                     {(nh * D) / og, orank});
        } else {
            require_tensor_shape(g, p + "attn_output_a.weight", {(nh * D) / og, og * orank});
        }
        require_tensor_shape(g, p + "attn_output_b.weight", {og * orank, H});
        require_tensor_shape(g, p + "hc_attn_fn.weight", {hc_dim, hc_mix});
        require_tensor_shape(g, p + "hc_attn_base.weight", {hc_mix});
        require_tensor_shape(g, p + "hc_attn_scale.weight", {3u});
        require_tensor_shape(g, p + "hc_ffn_fn.weight", {hc_dim, hc_mix});
        require_tensor_shape(g, p + "hc_ffn_base.weight", {hc_mix});
        require_tensor_shape(g, p + "hc_ffn_scale.weight", {3u});
        require_tensor_shape(g, p + "ffn_gate_inp.weight", {H, E});
        require_tensor_shape(g, p + "exp_probs_b.bias", {E});
        if (c.n_expert_shared) {
            require_tensor_shape(g, p + "ffn_gate_shexp.weight", {H, F * uint64_t(c.n_expert_shared)});
            require_tensor_shape(g, p + "ffn_up_shexp.weight", {H, F * uint64_t(c.n_expert_shared)});
            require_tensor_shape(g, p + "ffn_down_shexp.weight", {F * uint64_t(c.n_expert_shared), H});
        }
        require_tensor_shape(g, p + "ffn_gate_exps.weight", {H, F, E});
        require_tensor_shape(g, p + "ffn_up_exps.weight", {H, F, E});
        require_tensor_shape(g, p + "ffn_down_exps.weight", {F, H, E});
    }
}

}  // namespace tqllm
