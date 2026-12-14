// A Hugging Face checkpoint folder opened in place (src/core/hf): a tiny MiniMax-M3 EXL3 folder written here (one dense
// layer, trellis matrices, BF16 norms and embedding, tokenizer.json) must come back from gguf_open() in the engine's
// names: X3 tensors whose bytes are the X3Record + the shard's trellis / suh / svh bytes, norms as F32 1 + w, the
// embedding as a BF16 range of the shard, the tokenizer keys; a folder of an unmapped architecture is not a checkpoint.
#include "ds41_engram_norm.hpp"
#include "gguf.hpp"
#include "hf_folder.hpp"
#include "x3_record.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <string>
#include <vector>
#include <unistd.h>

using namespace tqllm;
namespace fs = std::filesystem;

namespace {
bool ok = true;
void check(bool c, const std::string & what) { if (!c) { std::fprintf(stderr, "FAIL: %s\n", what.c_str()); ok = false; } }

struct T { std::string dtype; std::vector<uint64_t> shape; std::vector<char> data; };

void write_safetensors(const fs::path & p, const std::map<std::string, T> & ts) {
    std::string h = "{";
    uint64_t off = 0;
    for (const auto & [n, t] : ts) {
        if (h.size() > 1) h += ",";
        h += "\"" + n + "\":{\"dtype\":\"" + t.dtype + "\",\"shape\":[";
        for (size_t i = 0; i < t.shape.size(); ++i) h += (i ? "," : "") + std::to_string(t.shape[i]);
        h += "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(off + t.data.size()) + "]}";
        off += t.data.size();
    }
    h += "}";
    while (h.size() % 8) h += " ";
    std::ofstream o(p, std::ios::binary);
    const uint64_t n = h.size();
    o.write(reinterpret_cast<const char *>(&n), 8);
    o.write(h.data(), std::streamsize(h.size()));
    for (const auto & [name, t] : ts) o.write(t.data.data(), std::streamsize(t.data.size()));
}

std::vector<char> bytes(size_t n, uint8_t seed) {
    std::vector<char> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = char(uint8_t(seed + i * 37));
    return v;
}
std::vector<char> bf16s(const std::vector<float> & f) {
    std::vector<char> v(f.size() * 2);
    for (size_t i = 0; i < f.size(); ++i) { uint32_t u; std::memcpy(&u, &f[i], 4); const uint16_t b = uint16_t(u >> 16); std::memcpy(v.data() + 2 * i, &b, 2); }
    return v;
}
// one trellis matrix (K = 2): in x out
void trellis(std::map<std::string, T> & ts, const std::string & m, uint64_t in, uint64_t out, uint8_t seed) {
    ts[m + ".trellis"] = {"I16", {in / 16, out / 16, 32}, bytes(in / 16 * out / 16 * 32 * 2, seed)};
    ts[m + ".suh"] = {"F16", {in}, bytes(in * 2, seed + 1)};
    ts[m + ".svh"] = {"F16", {out}, bytes(out * 2, seed + 2)};
    ts[m + ".mul1"] = {"I32", {}, {'\x2d', '\xd1', '\xdc', '\x83'}};
}

std::vector<char> f32s(const std::vector<float> & f) {
    std::vector<char> v(f.size() * 4);
    std::memcpy(v.data(), f.data(), v.size());
    return v;
}

std::vector<char> f16s(size_t n, uint16_t bits) {
    std::vector<char> v(n * 2);
    for (size_t i = 0; i < n; ++i) std::memcpy(v.data() + 2 * i, &bits, 2);
    return v;
}

void test_ds41_engram_norm_and_hf(const fs::path & base_dir) {
    // 1. Engram NFKD + diacritic strip + lower + whitespace collapse, added-token handling, primes, and multipliers.
    {
        // GPT-2 byte-level: U+0120 (\xc4\xa0) = 0x20, U+010A (\xc4\x8a) = '\n', UTF-8 bytes 0xC3 0xA9 (e-acute) = U+00C3 (\xc3\x83) + U+00A9 (\xc2\xa9).
        const std::vector<std::string> vocab = {
            "\xc4\xa0" "Caf\xc3\x83\xc2\xa9",         // " Cafe(acute)" (normal BPE)
            "cafe",                                    // "cafe" (normal BPE)
            "\xc4\xa0\xc4\x8a" "CAFE" "\xc4\xa0",     // " \nCAFE " (normal BPE)
            "<|eos|>",                                 // added special token
            "\xc4\xa0" "Caf\xc3\x83\xc2\xa9",         // added token (raw UTF-8, NOT GPT-2 byte-decoded)
        };
        const std::vector<uint8_t> is_added = {0, 0, 0, 1, 1};
        int32_t uniq = 0;
        const auto tmap = ds41_build_engram_token_map(vocab, is_added, uniq);
        check(tmap.size() == vocab.size() && uniq == 3, "engram token map collapses NFKD/case/ws equivalents and keeps raw added distinct");
        check(tmap[0] == tmap[1] && tmap[1] == tmap[2] && tmap[3] != tmap[0] && tmap[4] != tmap[0] && tmap[3] != tmap[4],
              "engram token map IDs match expected equivalence classes");
    }
    const auto primes = ds41_engram_head_primes(16, 4);
    check(primes == std::vector<uint64_t>({17, 19, 23, 29}), "engram head primes strictly ascending after base_vocab");
    const auto mult0 = ds41_engram_layer_multipliers(1, 3, 1000, 0);
    const auto mult1 = ds41_engram_layer_multipliers(1, 3, 1000, 0);
    const auto mult2 = ds41_engram_layer_multipliers(11, 3, 1000, 0);
    check(mult0 == mult1 && mult0 != mult2 && mult0.size() == 3, "engram multipliers deterministic per layer");
    for (int64_t m : mult0) check((m & 1) == 1 && m > 0, "engram multipliers are positive odd integers");

    // 2. Synthetic 2-layer DeepseekV41ForCausalLM EXL3 folder (sliced wo_a, stacked experts, Engram MXFP8).
    const fs::path d = base_dir / "ds41-exl3";
    fs::create_directories(d);
    const uint64_t H = 128, F = 128, V = 128, nh = 8, D = 32, qr = 128, og = 2, orank = 128, hc = 4, E = 4, edim = 32;
    const uint64_t ih = 4, idim = 32;
    {
        std::ofstream(d / "config.json") << R"({"architectures":["DeepseekV41ForCausalLM"],
"vocab_size":128,"hidden_size":128,"num_hidden_layers":2,"num_attention_heads":8,"head_dim":32,"qk_rope_head_dim":8,
"q_lora_rank":128,"o_groups":2,"o_lora_rank":128,"sliding_window":32,"max_position_embeddings":4096,
"rope_theta":10000,"compress_rope_theta":100000,"rms_norm_eps":1e-6,"hc_mult":4,"hc_sinkhorn_iters":10,"hc_eps":1e-6,
"n_routed_experts":4,"num_experts_per_tok":2,"n_shared_experts":1,"moe_intermediate_size":128,
"routed_scaling_factor":1.0,"norm_topk_prob":true,"swiglu_limit":10.0,
"index_n_heads":4,"index_head_dim":32,"index_topk":8,"candidate_block_size":4,"candidate_topk_blocks":8,"candidate_source_layer_id":0,
"compress_ratios":[1,0],"kv_source_layer_ids":[0],"index_source_layer_ids":[0],
"engram_layer_ids":[1],"engram_max_ngram_size":3,"engram_n_heads":2,"engram_head_dim":32,
"engram_pad_token_id":2,"engram_vocab_size":16,"bos_token_id":0,"eos_token_id":1,"pad_token_id":2})";
        std::ofstream(d / "tokenizer.json") << R"({"model":{"vocab":{"a":3,"b":4,"ab":5,"Caf\u00e9":6,"cafe":7},"merges":["a b"]},
"added_tokens":[{"id":0,"content":"<bos>","special":true},{"id":1,"content":"<eos>","special":true},{"id":2,"content":"<pad>","special":true}]})";
        std::ofstream(d / "tokenizer_config.json") << R"({"bos_token":"<bos>","eos_token":"<eos>","pad_token":"<pad>"})";
        std::ofstream(d / "chat_template.jinja") << "{{ messages }}";

        std::map<std::string, T> ts;
        ts["embed.weight"] = {"BF16", {V, H}, bytes(V * H * 2, 13)};
        ts["norm.weight"] = {"BF16", {H}, bf16s(std::vector<float>(H, 1.0f))};
        trellis(ts, "head", H, V, 19);
        for (int l = 0; l < 2; ++l) {
            const std::string p = "layers." + std::to_string(l) + ".";
            ts[p + "attn_norm.weight"] = {"BF16", {H}, bf16s(std::vector<float>(H, 1.0f))};
            ts[p + "ffn_norm.weight"] = {"BF16", {H}, bf16s(std::vector<float>(H, 1.0f))};
            trellis(ts, p + "attn.wq_a", H, qr, uint8_t(21 + l));
            ts[p + "attn.q_norm.weight"] = {"BF16", {qr}, bf16s(std::vector<float>(qr, 1.0f))};
            trellis(ts, p + "attn.wq_b", qr, nh * D, uint8_t(25 + l));
            ts[p + "attn.wkv.weight"] = {"F16", {D, H}, f16s(D * H, 0x3800u)};
            ts[p + "attn.kv_norm.weight"] = {"BF16", {D}, bf16s(std::vector<float>(D, 1.0f))};
            ts[p + "attn.attn_sink"] = {"F32", {nh}, f32s(std::vector<float>(nh, 0.0f))};
            for (uint64_t gr = 0; gr < og; ++gr)
                trellis(ts, p + "attn.wo_a.slice." + std::to_string(gr), (nh * D) / og, orank, uint8_t(30 + l * 4 + gr));
            trellis(ts, p + "attn.wo_b", og * orank, H, uint8_t(40 + l));
            for (const char * k : {"attn", "ffn"}) {
                const uint64_t mix = (2 + hc) * hc;
                ts[p + "hc_" + k + "_fn"] = {"F32", {mix, hc * H}, f32s(std::vector<float>(mix * hc * H, 0.01f))};
                ts[p + "hc_" + k + "_base"] = {"F32", {mix}, f32s(std::vector<float>(mix, 0.0f))};
                ts[p + "hc_" + k + "_scale"] = {"F32", {3}, f32s({0.1f, 0.1f, 0.1f})};
            }
            if (l == 0) {
                ts[p + "attn.compressor.wkv.weight"] = {"F16", {D, H}, f16s(D * H, 0x3800u)};
                ts[p + "attn.compressor.norm.weight"] = {"BF16", {D}, bf16s(std::vector<float>(D, 1.0f))};
                ts[p + "attn.indexer.wk.weight"] = {"F16", {idim, D}, f16s(idim * D, 0x3800u)};
                ts[p + "attn.indexer.k_norm.weight"] = {"BF16", {idim}, bf16s(std::vector<float>(idim, 1.0f))};
                trellis(ts, p + "attn.indexer.wq_b", qr, ih * idim, 51);
                ts[p + "attn.indexer.weights_proj.weight"] = {"F16", {ih, H}, f16s(ih * H, 0x3800u)};
            }
            if (l == 1) {
                ts[p + "engram.wkv.weight"] = {"F16", {H * (hc + 1), 4 * edim}, f16s(H * (hc + 1) * 4 * edim, 0x3800u)};
                std::vector<float> kv(hc * H, 2.0f), qv(hc * H, 1.5f);
                qv[3] = -3.0f;
                ts[p + "engram.k_weight"] = {"F32", {hc, H}, f32s(kv)};
                ts[p + "engram.q_weight"] = {"F32", {hc, H}, f32s(qv)};
            }
            ts[p + "ffn.gate.weight"] = {"F16", {E, H}, f16s(E * H, 0x3800u)};
            ts[p + "ffn.gate.bias"] = {"F32", {E}, f32s(std::vector<float>(E, 0.0f))};
            trellis(ts, p + "ffn.shared_experts.w1", H, F, uint8_t(60 + l));
            trellis(ts, p + "ffn.shared_experts.w3", H, F, uint8_t(64 + l));
            trellis(ts, p + "ffn.shared_experts.w2", F, H, uint8_t(68 + l));
            for (uint64_t e = 0; e < E; ++e) {
                const std::string ep = p + "ffn.experts." + std::to_string(e) + ".";
                trellis(ts, ep + "w1", H, F, uint8_t(80 + l * 16 + e * 3));
                trellis(ts, ep + "w3", H, F, uint8_t(81 + l * 16 + e * 3));
                trellis(ts, ep + "w2", F, H, uint8_t(82 + l * 16 + e * 3));
            }
        }
        write_safetensors(d / "model.safetensors", ts);

        // Engram MXFP8 table: 4 heads (primes 17 + 19 + 23 + 29 = 88 rows) x edim=32.
        const uint64_t erows = 17 + 19 + 23 + 29;
        std::vector<char> eq(erows * edim, 0x38);  // E4M3 0x38 = +1.0
        std::vector<char> es(erows * (edim / 32), char(127));  // E8M0 127 = 2^0 = 1.0
        // Row 5: E4M3 0x40 (+2.0), scale 129 (2^2 = 4.0) -> +8.0; element 7 = 0xB8 (-1.0) -> -4.0
        std::fill(eq.begin() + 5 * edim, eq.begin() + 6 * edim, char(0x40));
        eq[5 * edim + 7] = char(0xB8);
        es[5] = char(129);
        // Row 70: E4M3 0x3C (+1.5), scale 126 (2^-1 = 0.5) -> +0.75
        std::fill(eq.begin() + 70 * edim, eq.begin() + 71 * edim, char(0x3C));
        es[70] = char(126);
        std::map<std::string, T> ets;
        ets["layers.1.engram.embed.weight"] = {"F8_E4M3", {erows, edim}, std::move(eq)};
        ets["layers.1.engram.embed.scale"] = {"U8", {erows, edim / 32}, std::move(es)};
        write_safetensors(d / "ngram_embedding.safetensors", ets);
    }

    check(hf_folder_arch(d.string()) == "deepseek41", "DeepseekV41ForCausalLM detected as deepseek41");
    const GgufFile f = gguf_open(d.string());
    check(f.str("general.architecture") == "deepseek41", "ds41 HF architecture key");
    check(f.str("tokenizer.ggml.pre") == "joyai-llm", "ds41 HF pre-tokenizer");
    check(f.str("tokenizer.chat_template") == "{{ messages }}", "ds41 HF chat template loaded");
    check(f.tensors.count("blk.0.attn_output_a.slice.0.weight") && f.tensors.count("blk.0.attn_output_a.slice.1.weight"),
          "ds41 HF sliced attn_output_a mapped");

    // Check engram_gate == k * q.
    {
        const auto gb = f.read(f.tensors.at("blk.1.engram_gate.weight"));
        check(gb.size() == hc * H * 4, "ds41 HF engram_gate size");
        float g0 = 0.f, g3 = 0.f;
        std::memcpy(&g0, gb.data(), 4);
        std::memcpy(&g3, gb.data() + 3 * 4, 4);
        check(std::fabs(g0 - 3.0f) < 1e-6f && std::fabs(g3 - (-6.0f)) < 1e-6f, "ds41 HF engram_gate == k * q");
    }

    // Check stacked EXL3 make_slice(e) byte-identical to full f.read() slice.
    {
        const auto & exp_t = f.tensors.at("blk.0.ffn_gate_exps.weight");
        check(exp_t.type == GGML_X3 && exp_t.ne == std::vector<uint64_t>({H, F, E}) && bool(exp_t.make_slice),
              "ds41 HF stacked EXL3 experts provide make_slice");
        const auto whole = f.read(exp_t);
        const size_t per = whole.size() / size_t(E);
        check(per * size_t(E) == whole.size() && per == exp_t.bytes / size_t(E), "ds41 HF stacked EXL3 uniform slice size");
        for (uint64_t e = 0; e < E; ++e) {
            const auto sl = exp_t.make_slice(e);
            check(sl.size() == per && std::memcmp(sl.data(), whole.data() + size_t(e) * per, per) == 0,
                  "ds41 HF make_slice(e) matches full read byte-for-byte");
        }
    }

    // Check Engram lazy MXFP8 gather (unsorted + duplicate rows).
    {
        const auto & et = f.tensors.at("per_layer_token_embd.weight");
        check(bool(et.gather) && et.ne == std::vector<uint64_t>({edim, 88}), "ds41 HF Engram gather table shape");
        const std::vector<uint64_t> rows = {70, 5, 70, 0};
        std::vector<float> out(rows.size() * size_t(edim), -99.f);
        et.gather(rows, out.data());
        check(std::fabs(out[0 * edim + 0] - 0.75f) < 1e-6f &&
              std::fabs(out[1 * edim + 0] - 8.0f) < 1e-6f &&
              std::fabs(out[1 * edim + 7] - (-4.0f)) < 1e-6f &&
              std::fabs(out[2 * edim + 0] - 0.75f) < 1e-6f &&
              std::fabs(out[3 * edim + 0] - 1.0f) < 1e-6f,
              "ds41 HF Engram MXFP8 gather decodes unsorted + duplicate rows accurately");
    }
}

int run_real_check(const std::string & exl3_dir, const std::string & gguf_path) {
    check(hf_folder_arch(exl3_dir) == "deepseek41", "--real EXL3 folder detected as deepseek41");
    const GgufFile hf = gguf_open(exl3_dir);
    check(hf.str("general.architecture") == "deepseek41" && int(hf.num("deepseek41.block_count")) == 40,
          "--real EXL3 40-layer metadata");
    const auto & g0 = hf.tensors.at("blk.0.ffn_gate_exps.weight");
    check(g0.type == GGML_X3 && g0.ne == std::vector<uint64_t>({5120, 2304, 384}) && bool(g0.make_slice),
          "--real EXL3 blk.0.ffn_gate_exps shape + make_slice");
    for (uint64_t e : {uint64_t(0), uint64_t(383)}) {
        const auto sl = g0.make_slice(e);
        X3Record rec{};
        std::memcpy(&rec, sl.data(), sizeof rec);
        check(x3_record_valid(rec) && rec.rows == 2304 && rec.cols == 5120 && rec.codec == X3_CODEC_MUL1,
              "--real EXL3 make_slice valid X3Record");
    }
    const auto & eng = hf.tensors.at("per_layer_token_embd.weight");
    const uint64_t edim = uint64_t(hf.num("deepseek41.embedding_length_per_layer_input"));
    check(bool(eng.gather) && eng.ne.size() == 2 && eng.ne[0] == edim && edim > 0, "--real EXL3 Engram gather table");
    std::vector<float> sample(4 * size_t(eng.ne[0]), 0.f);
    eng.gather({0, 17, 1024, eng.ne[1] - 1}, sample.data());
    bool any_nz = false;
    for (float v : sample) {
        check(std::isfinite(v), "--real EXL3 Engram gathered value finite");
        if (v != 0.f) any_nz = true;
    }
    check(any_nz, "--real EXL3 Engram gathered values non-zero");

    if (!gguf_path.empty()) {
        const GgufFile g = gguf_open(gguf_path);
        check(hf.kv.at("deepseek41.engram.token_map").arr == g.kv.at("deepseek41.engram.token_map").arr,
              "--real EXL3 vs GGUF engram.token_map exact match (129280 entries)");
        check(hf.kv.at("deepseek41.ple.head_vocab_sizes").uarr == g.kv.at("deepseek41.ple.head_vocab_sizes").uarr,
              "--real EXL3 vs GGUF ple.head_vocab_sizes exact match");
        check(hf.kv.at("deepseek41.ple.head_offsets").uarr == g.kv.at("deepseek41.ple.head_offsets").uarr,
              "--real EXL3 vs GGUF ple.head_offsets exact match");
        check(hf.kv.at("deepseek41.ple.layer_multipliers").uarr == g.kv.at("deepseek41.ple.layer_multipliers").uarr,
              "--real EXL3 vs GGUF ple.layer_multipliers exact match");
        check(hf.kv.at("tokenizer.ggml.tokens").strs == g.kv.at("tokenizer.ggml.tokens").strs,
              "--real EXL3 vs GGUF tokenizer.ggml.tokens exact match");
        check(hf.kv.at("tokenizer.ggml.merges").strs == g.kv.at("tokenizer.ggml.merges").strs,
              "--real EXL3 vs GGUF tokenizer.ggml.merges exact match");
        check(uint32_t(hf.num("tokenizer.ggml.eos_token_id")) == uint32_t(g.num("tokenizer.ggml.eos_token_id")) &&
              uint32_t(hf.num("tokenizer.ggml.bos_token_id")) == uint32_t(g.num("tokenizer.ggml.bos_token_id")),
              "--real EXL3 vs GGUF BOS/EOS IDs exact match");
    }
    std::printf(ok ? "hf_folder --real: OK\n" : "hf_folder --real: FAILED\n");
    return ok ? 0 : 1;
}
}  // namespace

int main(int argc, char ** argv) try {
    if (argc >= 3 && std::string(argv[1]) == "--real") {
        return run_real_check(argv[2], argc >= 4 ? argv[3] : "");
    }
    const fs::path dir = fs::temp_directory_path() / ("tqllm-hf-folder-" + std::to_string(::getpid()));
    fs::create_directories(dir);
    const uint64_t H = 128, V = 128, hd = 128, ff = 128;
    {
        std::ofstream(dir / "config.json") << R"({"architectures":["MiniMaxM3SparseForConditionalGeneration"],
"quantization_config":{"quant_method":"exl3","version":"0.0.2"},
"text_config":{"num_hidden_layers":1,"num_local_experts":4,"vocab_size":128,"max_position_embeddings":4096,"hidden_size":128,
"dense_intermediate_size":128,"intermediate_size":128,"shared_intermediate_size":128,"num_attention_heads":1,"num_key_value_heads":1,
"head_dim":128,"rms_norm_eps":1e-6,"rotary_dim":64,"rope_theta":10000,"num_experts_per_tok":2,"n_shared_experts":1,
"routed_scaling_factor":1.0,"swiglu_alpha":1.702,"swiglu_limit":7.0}})";
        std::ofstream(dir / "tokenizer.json") << R"({"model":{"vocab":{"a":0,"b":1,"ab":2},"merges":["a b"]},
"added_tokens":[{"id":3,"content":"<eos>","special":true}]})";
        std::ofstream(dir / "tokenizer_config.json") << R"({"eos_token":"<eos>"})";
        std::map<std::string, T> ts;
        const std::string P = "language_model.model.", s = P + "layers.0.";
        ts[P + "embed_tokens.weight"] = {"BF16", {V, H}, bytes(V * H * 2, 9)};
        ts[P + "norm.weight"] = {"BF16", {H}, bf16s(std::vector<float>(H, 0.25f))};
        for (const char * n : {"input_layernorm", "post_attention_layernorm"}) ts[s + n + ".weight"] = {"BF16", {H}, bf16s(std::vector<float>(H, -0.5f))};
        for (const char * n : {"self_attn.q_norm", "self_attn.k_norm"}) ts[s + n + ".weight"] = {"BF16", {hd}, bf16s(std::vector<float>(hd, 0.f))};
        trellis(ts, "language_model.lm_head", H, V, 11);
        trellis(ts, s + "self_attn.q_proj", H, hd, 21);
        trellis(ts, s + "self_attn.k_proj", H, hd, 31);
        trellis(ts, s + "self_attn.v_proj", H, hd, 41);
        trellis(ts, s + "self_attn.o_proj", hd, H, 51);
        trellis(ts, s + "mlp.gate_proj", H, ff, 61);
        trellis(ts, s + "mlp.up_proj", H, ff, 71);
        trellis(ts, s + "mlp.down_proj", ff, H, 81);
        write_safetensors(dir / "model.safetensors", ts);
    }
    check(hf_folder(dir.string()), "a MiniMax EXL3 folder is a checkpoint folder");
    const GgufFile f = gguf_open(dir.string());
    check(f.str("general.architecture") == "minimax-m3", "engine architecture");
    check(uint32_t(f.num("minimax-m3.block_count")) == 1 && uint32_t(f.num("minimax-m3.expert_count")) == 4, "architecture keys");

    const auto & q = f.tensors.at("blk.0.attn_q.weight");
    check(q.type == GGML_X3 && q.ne == std::vector<uint64_t>{H, hd}, "q_proj is an X3 [in, out] tensor");
    const auto qb = f.read(q);
    X3Record rec;
    std::memcpy(&rec, qb.data(), sizeof rec);
    check(x3_record_valid(rec) && rec.rows == hd && rec.cols == H && rec.words == 32 && rec.codec == X3_CODEC_MUL1, "X3 record");
    const auto tr = bytes(H / 16 * hd / 16 * 32 * 2, 21), suh = bytes(H * 2, 22), svh = bytes(hd * 2, 23);
    check(qb.size() == sizeof rec + tr.size() + suh.size() + svh.size() &&
          std::memcmp(qb.data() + sizeof rec, tr.data(), tr.size()) == 0 &&
          std::memcmp(qb.data() + sizeof rec + tr.size(), suh.data(), suh.size()) == 0 &&
          std::memcmp(qb.data() + sizeof rec + tr.size() + suh.size(), svh.data(), svh.size()) == 0, "X3 bytes are the shard's bytes");

    const auto nb = f.read(f.tensors.at("blk.0.attn_norm.weight"));
    float n0; std::memcpy(&n0, nb.data(), 4);
    check(f.tensors.at("blk.0.attn_norm.weight").type == GGML_F32 && std::fabs(n0 - 0.5f) < 1e-6f, "norm stored as 1 + w in F32");
    const auto & e = f.tensors.at("token_embd.weight");
    check(e.type == GGML_BF16 && e.ne == std::vector<uint64_t>{H, V} && !e.built(), "embedding is a BF16 range of the shard");
    check(f.read(e) == bytes(V * H * 2, 9), "embedding bytes");
    check(f.tensors.count("blk.0.ffn_down.weight") && !f.tensors.count("blk.0.ffn_gate_inp.weight"), "a dense layer maps to the dense FFN");
    check(f.kv.at("tokenizer.ggml.tokens").strs.at(2) == "ab" && f.kv.at("tokenizer.ggml.merges").strs.at(0) == "a b" &&
          uint32_t(f.num("tokenizer.ggml.eos_token_id")) == 3, "tokenizer keys");

    {   // an exl3 matrix with 128-blocks of rows and columns reordered (the Qwen3.8-27B GDN value heads): trellis tiles, suh and
        // svh move with their blocks; a block that is not a whole Hadamard block (128) is refused
        const fs::path rd = dir / "reorder";
        fs::create_directories(rd);
        std::ofstream(rd / "config.json") << R"({"architectures":["SomethingElse"]})";
        std::map<std::string, T> ts; trellis(ts, "m", 256, 384, 77);
        write_safetensors(rd / "model.safetensors", ts);
        const HfFolder h(rd.string());
        HfBlockOrder rows; rows.block = 128; rows.offset = 128; rows.order = {1, 0};  // output rows 128..383: halves swapped
        HfBlockOrder cols; cols.block = 128; cols.offset = 0; cols.order = {1, 0};    // input cols: halves swapped
        GgufFile g; g.path = (rd / "model.safetensors").string();
        const auto out = g.read(h.matrix("m", rows, cols));
        const auto & tr = ts.at("m.trellis").data; const auto & su = ts.at("m.suh").data; const auto & sv = ts.at("m.svh").data;
        const size_t hdr = sizeof(X3Record), tile = 64, kt = 16, nt = 24;
        auto src_n = [](size_t n) { return n < 8 ? n : n < 16 ? n + 8 : n - 8; };
        auto src_k = [](size_t k) { return k < 8 ? k + 8 : k - 8; };
        bool same = out.size() == hdr + tr.size() + su.size() + sv.size();
        for (size_t k = 0; same && k < kt; ++k)
            for (size_t n = 0; n < nt; ++n)
                same = same && std::memcmp(out.data() + hdr + (k * nt + n) * tile, tr.data() + (src_k(k) * nt + src_n(n)) * tile, tile) == 0;
        for (size_t c = 0; same && c < 256; ++c) same = std::memcmp(out.data() + hdr + tr.size() + 2 * c, su.data() + 2 * (c < 128 ? c + 128 : c - 128), 2) == 0;
        for (size_t r = 0; same && r < 384; ++r) {
            const size_t sr = r < 128 ? r : r < 256 ? r + 128 : r - 128;
            same = std::memcmp(out.data() + hdr + tr.size() + su.size() + 2 * r, sv.data() + 2 * sr, 2) == 0;
        }
        check(same, "exl3 block reorder moves trellis tiles, suh and svh with their 128-blocks");
        HfBlockOrder bad; bad.block = 64; bad.order = {1, 0};
        bool refused = false;
        try { (void) h.matrix("m", bad, {}); } catch (const std::exception &) { refused = true; }
        check(refused, "exl3 blocks smaller than a Hadamard block are refused");
    }
    {   // an architecture with no map is not a checkpoint folder
        const fs::path other = dir / "other";
        fs::create_directories(other);
        std::ofstream(other / "config.json") << R"({"architectures":["SomethingElse"]})";
        check(!hf_folder(other.string()), "an unmapped architecture is not opened");
    }
    test_ds41_engram_norm_and_hf(dir);
    fs::remove_all(dir);
    std::printf(ok ? "hf_folder: OK\n" : "hf_folder: FAILED\n");
    return ok ? 0 : 1;
} catch (const std::exception & ex) { std::fprintf(stderr, "hf_folder: %s\n", ex.what()); return 1; }
