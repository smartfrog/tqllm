// DeepSeek-V4.1 target model in a Hugging Face / EXL3 checkpoint folder (config.json + safetensors shards
// + ngram_embedding.safetensors). Maps the folder directly to the engine's "deepseek41" GGUF schema with zero
// conversion copy on disk: EXL3 matrices -> GGML_X3, routed experts -> lazy per-expert make_slice(), Engram
// hashes derived identically from tokenizer.json, and Engram MXFP8 embeddings gathered on demand via pread.
#include "hf_arch.hpp"
#include "ds41_engram_norm.hpp"
#include "../platform/os_file.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <exception>
#include <filesystem>
#include <memory>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace tqllm {
namespace {

namespace fs = std::filesystem;

int checked_int(double v, const char * name, int lo, int hi) {
    if (!std::isfinite(v) || std::floor(v) != v || v < double(lo) || v > double(hi))
        throw std::runtime_error(std::string("hf: DeepSeek-V4.1 invalid ") + name);
    return int(v);
}

double checked_num(double v, const char * name, bool positive) {
    if (!std::isfinite(v) || (positive && v <= 0.0))
        throw std::runtime_error(std::string("hf: DeepSeek-V4.1 invalid ") + name);
    return v;
}

std::vector<int> int_array(const Json & obj, const char * key, bool required, int lo, int hi) {
    const Json * v = obj.get(key);
    if (!v) {
        if (required) throw std::runtime_error(std::string("hf: DeepSeek-V4.1 missing ") + key);
        return {};
    }
    if (v->kind != Json::Array) throw std::runtime_error(std::string("hf: DeepSeek-V4.1 ") + key + " must be an array");
    std::vector<int> out;
    out.reserve(v->arr.size());
    for (const Json & x : v->arr) {
        if (x.kind != Json::Number)
            throw std::runtime_error(std::string("hf: DeepSeek-V4.1 ") + key + " element is not a number");
        out.push_back(checked_int(x.num, key, lo, hi));
    }
    return out;
}

float bf16_to_f32(uint16_t v) {
    const uint32_t u = uint32_t(v) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

float f16_to_f32(uint16_t h) {
    const uint32_t s = uint32_t(h >> 15) << 31, e = (h >> 10) & 31, m = h & 1023;
    uint32_t u;
    if (e == 0) {
        if (!m) u = s;
        else { float f = std::ldexp(float(m), -24); std::memcpy(&u, &f, 4); u |= s; }
    } else if (e == 31) {
        u = s | 0x7f800000u | (m << 13);
    } else {
        u = s | ((e + 112) << 23) | (m << 13);
    }
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

std::vector<float> read_f32_tensor(const SafeTensor & s, const std::string & name) {
    const auto raw = safetensors_read(s);
    const size_t n = std::accumulate(s.shape.begin(), s.shape.end(), size_t(1), std::multiplies<>());
    std::vector<float> out(n);
    if (s.dtype == "F32") {
        if (raw.size() != n * 4) throw std::runtime_error("hf: bad F32 size for " + name);
        std::memcpy(out.data(), raw.data(), n * 4);
    } else if (s.dtype == "BF16") {
        if (raw.size() != n * 2) throw std::runtime_error("hf: bad BF16 size for " + name);
        for (size_t i = 0; i < n; ++i) {
            uint16_t h;
            std::memcpy(&h, raw.data() + 2 * i, 2);
            out[i] = bf16_to_f32(h);
        }
    } else if (s.dtype == "F16") {
        if (raw.size() != n * 2) throw std::runtime_error("hf: bad F16 size for " + name);
        for (size_t i = 0; i < n; ++i) {
            uint16_t h;
            std::memcpy(&h, raw.data() + 2 * i, 2);
            out[i] = f16_to_f32(h);
        }
    } else {
        throw std::runtime_error("hf: unsupported dtype " + s.dtype + " for " + name);
    }
    return out;
}

// Elementwise product k_weight * q_weight -> blk.<l>.engram_gate.weight (F32 [H, hc]).
GgufTensor build_engram_gate(const HfFolder & h, const std::string & k_name, const std::string & q_name,
                             uint64_t hc, uint64_t H) {
    const SafeTensor ks = h.at(k_name), qs = h.at(q_name);
    if (ks.shape != std::vector<uint64_t>{hc, H} || qs.shape != std::vector<uint64_t>{hc, H})
        throw std::runtime_error("hf: DeepSeek-V4.1 bad shape for " + k_name + " / " + q_name);
    GgufTensor t;
    t.type = GGML_F32;
    t.ne = {H, hc};
    t.bytes = hc * H * 4;
    t.make = [ks, qs, k_name, q_name] {
        const auto kf = read_f32_tensor(ks, k_name);
        const auto qf = read_f32_tensor(qs, q_name);
        std::vector<char> out(kf.size() * 4);
        for (size_t i = 0; i < kf.size(); ++i) {
            const float v = kf[i] * qf[i];
            std::memcpy(out.data() + 4 * i, &v, 4);
        }
        return out;
    };
    return t;
}

const std::array<float, 256> & e4m3_lut() {
    static const std::array<float, 256> lut = [] {
        std::array<float, 256> a{};
        for (int b = 0; b < 256; ++b) {
            const int s = b >> 7, e = (b >> 3) & 15, m = b & 7;
            const float v = (e == 15 && m == 7) ? NAN
                          : (e == 0 ? (float(m) / 8.0f) * std::ldexp(1.0f, -6)
                                    : (1.0f + float(m) / 8.0f) * std::ldexp(1.0f, e - 7));
            a[size_t(b)] = s ? -v : v;
        }
        return a;
    }();
    return lut;
}

const std::array<float, 256> & e8m0_lut() {
    static const std::array<float, 256> lut = [] {
        std::array<float, 256> a{};
        for (int e = 0; e < 256; ++e) a[size_t(e)] = std::ldexp(1.0f, e - 127);
        return a;
    }();
    return lut;
}

void read_exact(const os::ReadFile & f, void * dst, size_t n, uint64_t off) {
    auto * p = static_cast<uint8_t *>(dst);
    size_t done = 0;
    while (done < n) {
        const int64_t r = f.read_at(p + done, n - done, off + done);
        if (r <= 0) throw std::runtime_error("hf: DeepSeek-V4.1 ngram_embedding pread failed or hit EOF");
        done += size_t(r);
    }
}

struct NgramModule {
    uint64_t start_row = 0;
    uint64_t num_rows = 0;
    uint64_t w_begin = 0;
    uint64_t s_begin = 0;
};

struct NgramTable {
    os::ReadFile file;
    std::vector<NgramModule> mods;
    uint64_t head_dim = 0;
    uint64_t scale_cols = 0;
    uint64_t total_rows = 0;

    explicit NgramTable(const std::string & path) : file(path) {
        if (!file.ok()) throw std::runtime_error("hf: cannot open " + path);
    }

    void decode_row(uint64_t row, uint8_t * qbuf, uint8_t * sbuf, float * dst) const {
        if (row >= total_rows) throw std::runtime_error("hf: DeepSeek-V4.1 ngram row out of range");
        size_t m = 0;
        while (m + 1 < mods.size() && row >= mods[m + 1].start_row) ++m;
        const NgramModule & mod = mods[m];
        const uint64_t local = row - mod.start_row;
        read_exact(file, qbuf, size_t(head_dim), mod.w_begin + local * head_dim);
        read_exact(file, sbuf, size_t(scale_cols), mod.s_begin + local * scale_cols);
        const auto & qtab = e4m3_lut();
        const auto & stab = e8m0_lut();
        for (uint64_t g = 0; g < scale_cols; ++g) {
            const float sc = stab[sbuf[g]];
            const uint8_t * qp = qbuf + g * 32;
            float * dp = dst + g * 32;
            for (int j = 0; j < 32; ++j) dp[j] = qtab[qp[j]] * sc;
        }
    }
};

GgufTensor build_engram_table(const HfFolder & h, const std::vector<int> & engram_layers,
                              const std::vector<uint64_t> & layer_row_counts, uint64_t head_dim) {
    if (head_dim == 0 || (head_dim % 32) != 0)
        throw std::runtime_error("hf: DeepSeek-V4.1 engram_head_dim must be a positive multiple of 32");
    const fs::path local_path = h.dir() / "ngram_embedding.safetensors";
    const fs::path shared_path = h.dir().parent_path() / "shared" / "ngram_embedding.safetensors";
    std::error_code ec;
    fs::path ngram_path;
    if (fs::is_regular_file(local_path, ec)) ngram_path = local_path;
    else if (fs::is_regular_file(shared_path, ec)) ngram_path = shared_path;
    else {
        throw std::runtime_error("hf: DeepSeek-V4.1 missing ngram_embedding.safetensors (checked " +
                                 local_path.string() + " and " + shared_path.string() + ")");
    }
    const auto idx = safetensors_index_file(ngram_path);
    auto tab = std::make_shared<NgramTable>(ngram_path.string());
    tab->head_dim = head_dim;
    tab->scale_cols = head_dim / 32;
    uint64_t row_cursor = 0;
    for (size_t i = 0; i < engram_layers.size(); ++i) {
        const std::string p = "layers." + std::to_string(engram_layers[i]) + ".engram.embed.";
        const auto wit = idx.find(p + "weight");
        const auto sit = idx.find(p + "scale");
        if (wit == idx.end() || sit == idx.end())
            throw std::runtime_error("hf: DeepSeek-V4.1 ngram_embedding.safetensors missing " + p + "{weight,scale}");
        const SafeTensor & w = wit->second, & sc = sit->second;
        if (w.dtype != "F8_E4M3" || (sc.dtype != "F8_E8M0" && sc.dtype != "U8"))
            throw std::runtime_error("hf: DeepSeek-V4.1 unexpected ngram_embedding dtype for " + p);
        if (w.shape.size() != 2 || w.shape[1] != head_dim || w.shape[0] < layer_row_counts[i] ||
            sc.shape.size() != 2 || sc.shape[0] != w.shape[0] || sc.shape[1] != tab->scale_cols) {
            throw std::runtime_error("hf: DeepSeek-V4.1 ngram_embedding shape mismatch for " + p);
        }
        tab->mods.push_back({row_cursor, w.shape[0], w.begin, sc.begin});
        row_cursor += w.shape[0];
    }
    tab->total_rows = row_cursor;

    GgufTensor t;
    t.type = GGML_F32;
    t.ne = {head_dim, row_cursor};
    t.bytes = row_cursor * head_dim * 4;
    t.make = []() -> std::vector<char> {
        throw std::runtime_error("hf: DeepSeek-V4.1 per_layer_token_embd.weight is gathered by row, not read whole");
    };
    t.gather = [tab](const std::vector<uint64_t> & want, float * out) {
        const size_t n = want.size();
        const size_t hd = size_t(tab->head_dim);
        const size_t sc = size_t(tab->scale_cols);
        if (n == 0) return;
        if (n <= 64) {
            std::vector<uint8_t> qbuf(hd), sbuf(sc);
            for (size_t i = 0; i < n; ++i) tab->decode_row(want[i], qbuf.data(), sbuf.data(), out + i * hd);
            return;
        }
        // Sort & deduplicate requests by row index so prefill disk I/O is sequential and never reads a row twice.
        std::vector<std::pair<uint64_t, size_t>> order(n);
        for (size_t i = 0; i < n; ++i) order[i] = {want[i], i};
        std::sort(order.begin(), order.end(), [](const auto & a, const auto & b) { return a.first < b.first; });
        std::vector<std::pair<size_t, size_t>> groups;
        groups.reserve(n);
        for (size_t i = 0; i < n;) {
            size_t j = i + 1;
            while (j < n && order[j].first == order[i].first) ++j;
            groups.emplace_back(i, j);
            i = j;
        }
        const size_t ng = groups.size();
        const size_t threads = ng >= 256 ? std::min<size_t>(8, std::max<size_t>(1, std::thread::hardware_concurrency())) : 1;
        auto work = [&](size_t g0, size_t g1) {
            std::vector<uint8_t> qbuf(hd), sbuf(sc);
            std::vector<float> tmp(hd);
            for (size_t g = g0; g < g1; ++g) {
                const auto [i0, i1] = groups[g];
                const uint64_t row = order[i0].first;
                if (i1 - i0 == 1) {
                    tab->decode_row(row, qbuf.data(), sbuf.data(), out + order[i0].second * hd);
                } else {
                    tab->decode_row(row, qbuf.data(), sbuf.data(), tmp.data());
                    for (size_t k = i0; k < i1; ++k)
                        std::memcpy(out + order[k].second * hd, tmp.data(), hd * sizeof(float));
                }
            }
        };
        if (threads <= 1) {
            work(0, ng);
            return;
        }
        std::mutex err_mtx;
        std::exception_ptr err;
        std::vector<std::thread> pool;
        pool.reserve(threads);
        for (size_t tid = 0; tid < threads; ++tid) {
            const size_t g0 = (ng * tid) / threads;
            const size_t g1 = (ng * (tid + 1)) / threads;
            if (g0 >= g1) continue;
            pool.emplace_back([&, g0, g1] {
                try {
                    work(g0, g1);
                } catch (...) {
                    std::lock_guard<std::mutex> lk(err_mtx);
                    if (!err) err = std::current_exception();
                }
            });
        }
        for (auto & th : pool) th.join();
        if (err) std::rethrow_exception(err);
    };
    return t;
}

}  // namespace

void hf_map_ds41(const HfFolder & h, GgufFile & f) {
    const std::string A = "deepseek41.";
    auto key = [&](const std::string & k, double v) { f.kv[A + k].num = v; };
    auto opt = [&](const char * k, double fallback) {
        const Json * v = h.config().get(k);
        return (v && (v->kind == Json::Number || v->kind == Json::Bool)) ? v->num : fallback;
    };

    const int L = checked_int(h.num("num_hidden_layers"), "num_hidden_layers", 1, 256);
    const int H = checked_int(h.num("hidden_size"), "hidden_size", 1, 131072);
    const int V = checked_int(h.num("vocab_size"), "vocab_size", 1, 4194304);
    const int nh = checked_int(h.num("num_attention_heads"), "num_attention_heads", 1, 1024);
    const int nkv = checked_int(opt("num_key_value_heads", 1), "num_key_value_heads", 1, 1);
    const int D = checked_int(h.num("head_dim"), "head_dim", 1, 4096);
    const int rd = checked_int(h.num("qk_rope_head_dim"), "qk_rope_head_dim", 2, D);
    const int qr = checked_int(h.num("q_lora_rank"), "q_lora_rank", 1, 65536);
    const int og = checked_int(h.num("o_groups"), "o_groups", 1, 256);
    const int orank = checked_int(h.num("o_lora_rank"), "o_lora_rank", 1, 65536);
    const int swa = checked_int(h.num("sliding_window"), "sliding_window", 1, 1048576);
    const int hc = checked_int(opt("hc_mult", 4), "hc_mult", 1, 16);
    const int hc_iters = checked_int(opt("hc_sinkhorn_iters", 20), "hc_sinkhorn_iters", 1, 1000);
    const int idx_h = checked_int(h.num("index_n_heads"), "index_n_heads", 1, 1024);
    const int idx_d = checked_int(h.num("index_head_dim"), "index_head_dim", 2, 4096);
    const int idx_topk = checked_int(h.num("index_topk"), "index_topk", 1, 65536);
    const int cand_src = checked_int(opt("candidate_source_layer_id", -1), "candidate_source_layer_id", -1, L - 1);
    const int cand_blocks = checked_int(opt("candidate_topk_blocks", 0), "candidate_topk_blocks", 0, 1048576);
    const int cand_bsize = checked_int(opt("candidate_block_size", 0), "candidate_block_size", 0, 1024);
    const int E = checked_int(h.num("n_routed_experts"), "n_routed_experts", 1, 1024);
    const int K = checked_int(h.num("num_experts_per_tok"), "num_experts_per_tok", 1, E);
    const int n_sh = checked_int(opt("n_shared_experts", 1), "n_shared_experts", 0, 64);
    const int F = checked_int(h.num("moe_intermediate_size"), "moe_intermediate_size", 1, 131072);
    const double swiglu_lim = checked_num(opt("swiglu_limit", 10.0), "swiglu_limit", true);

    f.kv["general.name"].str = "DeepSeek-V4.1";
    key("block_count", L);
    key("context_length", checked_num(opt("max_position_embeddings", 1048576), "max_position_embeddings", true));
    key("embedding_length", H);
    key("attention.head_count", nh);
    key("attention.head_count_kv", nkv);
    key("attention.key_length", D);
    key("attention.value_length", D);
    key("rope.dimension_count", rd);
    key("rope.freq_base", checked_num(h.num("rope_theta"), "rope_theta", true));
    key("attention.compress_rope_freq_base", checked_num(opt("compress_rope_theta", 160000.0), "compress_rope_theta", true));
    key("attention.layer_norm_rms_epsilon", checked_num(h.num("rms_norm_eps"), "rms_norm_eps", true));
    key("attention.q_lora_rank", qr);
    key("attention.sliding_window", swa);
    key("attention.output_group_count", og);
    key("attention.output_lora_rank", orank);
    key("hyper_connection.count", hc);
    key("hyper_connection.sinkhorn_iterations", hc_iters);
    key("hyper_connection.epsilon", checked_num(opt("hc_eps", 1e-6), "hc_eps", true));
    key("attention.indexer.head_count", idx_h);
    key("attention.indexer.key_length", idx_d);
    key("attention.indexer.top_k", idx_topk);
    if (cand_src >= 0) {
        key("attention.indexer.candidate_source_layer", cand_src);
        key("attention.indexer.candidate_top_k_blocks", cand_blocks);
        key("attention.indexer.candidate_block_size", cand_bsize);
    }
    key("expert_count", E);
    key("expert_used_count", K);
    key("expert_shared_count", n_sh);
    key("expert_feed_forward_length", F);
    key("expert_gating_func", 4);
    key("expert_weights_scale", checked_num(opt("routed_scaling_factor", 1.5), "routed_scaling_factor", false));
    key("expert_weights_norm", opt("norm_topk_prob", 1) != 0 ? 1.0 : 0.0);

    if (const Json * rs = h.section("rope_scaling")) {
        if (const Json * rt = rs->get("rope_type"); rt && rt->kind == Json::String)
            f.kv[A + "rope.scaling.type"].str = rt->str;
        if (const Json * v = rs->get("factor"); v && v->kind == Json::Number)
            key("rope.scaling.factor", checked_num(v->num, "rope_scaling.factor", true));
        if (const Json * v = rs->get("original_max_position_embeddings"); v && v->kind == Json::Number)
            key("rope.scaling.original_context_length", checked_int(v->num, "rope_scaling.original_max_position_embeddings", 1, 1048576));
        if (const Json * v = rs->get("beta_fast"); v && v->kind == Json::Number)
            key("rope.scaling.yarn_beta_fast", checked_num(v->num, "rope_scaling.beta_fast", true));
        if (const Json * v = rs->get("beta_slow"); v && v->kind == Json::Number)
            key("rope.scaling.yarn_beta_slow", checked_num(v->num, "rope_scaling.beta_slow", true));
    }

    f.kv[A + "swiglu_clamp_exp"].arr.assign(size_t(L), swiglu_lim);
    f.kv[A + "swiglu_clamp_shexp"].arr.assign(size_t(L), swiglu_lim);

    const auto raw_ratios = int_array(h.config(), "compress_ratios", true, 0, 2);
    if (int(raw_ratios.size()) < L)
        throw std::runtime_error("hf: DeepSeek-V4.1 compress_ratios shorter than num_hidden_layers");
    std::vector<int> ratios(raw_ratios.begin(), raw_ratios.begin() + L);
    auto set_iarr = [&](const std::string & k, const std::vector<int> & vals) {
        auto & a = f.kv[A + k].arr;
        a.clear();
        a.reserve(vals.size());
        for (int x : vals) a.push_back(double(x));
    };
    set_iarr("attention.compress_ratios", ratios);
    const auto kv_sources = int_array(h.config(), "kv_source_layer_ids", true, 0, L - 1);
    const auto idx_sources = int_array(h.config(), "index_source_layer_ids", true, 0, L - 1);
    set_iarr("attention.kv_source_layers", kv_sources);
    set_iarr("attention.indexer.source_layers", idx_sources);

    // Tokenizer first so Engram compressed token_map derives from the exact same tokens/added_tokens table.
    h.tokenizer(f, "joyai-llm", uint64_t(V));
    auto fallback_id = [&](const char * hf_key, const char * gguf_key) {
        if (f.kv.count(gguf_key)) return;
        const Json * v = h.root().get(hf_key);
        if (v && v->kind == Json::Number) f.kv[gguf_key].num = v->num;
    };
    fallback_id("bos_token_id", "tokenizer.ggml.bos_token_id");
    fallback_id("eos_token_id", "tokenizer.ggml.eos_token_id");
    fallback_id("pad_token_id", "tokenizer.ggml.padding_token_id");

    // Optional Engram (PLE combined-table dialect).
    const auto engram_layers = int_array(h.config(), "engram_layer_ids", false, 0, L - 1);
    auto & T = f.tensors;
    if (!engram_layers.empty()) {
        const int ngram = checked_int(h.num("engram_max_ngram_size"), "engram_max_ngram_size", 2, 16);
        const int nheads = checked_int(h.num("engram_n_heads"), "engram_n_heads", 1, 64);
        const int edim = checked_int(h.num("engram_head_dim"), "engram_head_dim", 32, 4096);
        const int pad_id = checked_int(h.num("engram_pad_token_id"), "engram_pad_token_id", 0, V - 1);
        const uint64_t base_vocab = uint64_t(checked_int(h.num("engram_vocab_size"), "engram_vocab_size", 1, 1000000000));
        const int cols = (ngram - 1) * nheads;

        const auto & toks = f.kv.at("tokenizer.ggml.tokens").strs;
        const auto & types = f.kv.at("tokenizer.ggml.token_type").arr;
        std::vector<uint8_t> is_added(toks.size(), 0);
        for (size_t i = 0; i < toks.size(); ++i)
            is_added[i] = (types[i] == 3.0 || types[i] == 4.0) ? 1u : 0u;
        int32_t unique_vocab = 0;
        const auto token_map = ds41_build_engram_token_map(toks, is_added, unique_vocab);
        if (const Json * ev = h.config().get("engram_compressed_vocab_size"); ev && ev->kind == Json::Number) {
            const int expected = checked_int(ev->num, "engram_compressed_vocab_size", 1, V);
            if (unique_vocab != expected) {
                throw std::runtime_error("hf: DeepSeek-V4.1 Engram compressed vocab mismatch (derived " +
                                         std::to_string(unique_vocab) + ", config expects " + std::to_string(expected) + ")");
            }
        }

        const size_t total_heads = engram_layers.size() * size_t(cols);
        const auto primes = ds41_engram_head_primes(base_vocab, total_heads);
        std::vector<uint64_t> offsets(total_heads, 0);
        std::vector<uint64_t> layer_rows(engram_layers.size(), 0);
        uint64_t off = 0;
        for (size_t m = 0; m < engram_layers.size(); ++m) {
            uint64_t sum = 0;
            for (int c = 0; c < cols; ++c) {
                const size_t idx = m * size_t(cols) + size_t(c);
                offsets[idx] = off;
                off += primes[idx];
                sum += primes[idx];
            }
            layer_rows[m] = sum;
        }
        std::vector<uint64_t> multipliers;
        multipliers.reserve(engram_layers.size() * size_t(ngram));
        for (int lid : engram_layers) {
            const auto ms = ds41_engram_layer_multipliers(lid, ngram, int64_t(unique_vocab), 0);
            for (int64_t v : ms) multipliers.push_back(uint64_t(v));
        }

        set_iarr("ple.layers", engram_layers);
        key("ple.ngram_size", ngram);
        key("ple.heads_per_ngram", nheads);
        key("embedding_length_per_layer_input", edim);
        key("engram.pad_token_id", pad_id);
        key("engram.vocab_size", double(base_vocab));
        key("engram.compressed_vocab_size", double(unique_vocab));
        auto & tm_arr = f.kv[A + "engram.token_map"].arr;
        tm_arr.reserve(token_map.size());
        for (int32_t id : token_map) tm_arr.push_back(double(id));
        f.kv[A + "ple.layer_multipliers"].uarr = std::move(multipliers);
        f.kv[A + "ple.head_offsets"].uarr = std::move(offsets);
        f.kv[A + "ple.head_vocab_sizes"].uarr = std::move(primes);

        T["per_layer_token_embd.weight"] = build_engram_table(h, engram_layers, layer_rows, uint64_t(edim));
    }

    auto has_id = [](const std::vector<int> & v, int x) {
        return std::find(v.begin(), v.end(), x) != v.end();
    };

    // Global tensors (DeepSeek-V4.1 HF checkpoints use top-level embed.weight / norm.weight / head.*).
    T["token_embd.weight"] = h.plain("embed.weight");
    T["output_norm.weight"] = h.norm("norm.weight", false);
    T["output.weight"] = h.matrix("head");

    for (int l = 0; l < L; ++l) {
        const std::string s = "layers." + std::to_string(l) + ".";
        const std::string d = "blk." + std::to_string(l) + ".";
        T[d + "attn_norm.weight"] = h.norm(s + "attn_norm.weight", false);
        T[d + "ffn_norm.weight"] = h.norm(s + "ffn_norm.weight", false);
        T[d + "attn_q_a.weight"] = h.matrix(s + "attn.wq_a");
        T[d + "attn_q_a_norm.weight"] = h.norm(s + "attn.q_norm.weight", false);
        T[d + "attn_q_b.weight"] = h.matrix(s + "attn.wq_b");
        T[d + "attn_kv.weight"] = h.matrix(s + "attn.wkv");
        T[d + "attn_kv_a_norm.weight"] = h.norm(s + "attn.kv_norm.weight", false);
        T[d + "attn_sinks.weight"] = h.norm(s + "attn.attn_sink", false);
        if (h.has(s + "attn.wo_a.slice.0.trellis") || h.has(s + "attn.wo_a.slice.0.weight")) {
            for (int g = 0; g < og; ++g)
                T[d + "attn_output_a.slice." + std::to_string(g) + ".weight"] =
                    h.matrix(s + "attn.wo_a.slice." + std::to_string(g));
        } else {
            T[d + "attn_output_a.weight"] = h.matrix(s + "attn.wo_a");
        }
        T[d + "attn_output_b.weight"] = h.matrix(s + "attn.wo_b");

        T[d + "hc_attn_fn.weight"] = h.plain(s + "hc_attn_fn");
        T[d + "hc_attn_base.weight"] = h.norm(s + "hc_attn_base", false);
        T[d + "hc_attn_scale.weight"] = h.norm(s + "hc_attn_scale", false);
        T[d + "hc_ffn_fn.weight"] = h.plain(s + "hc_ffn_fn");
        T[d + "hc_ffn_base.weight"] = h.norm(s + "hc_ffn_base", false);
        T[d + "hc_ffn_scale.weight"] = h.norm(s + "hc_ffn_scale", false);

        if (has_id(kv_sources, l)) {
            T[d + "attn_compressor_kv.weight"] = h.matrix(s + "attn.compressor.wkv");
            T[d + "attn_compressor_norm.weight"] = h.norm(s + "attn.compressor.norm.weight", false);
            if (ratios[size_t(l)] > 1)
                T[d + "attn_compressor_gate.weight"] = h.matrix(s + "attn.compressor.wgate");
            T[d + "indexer.attn_k.weight"] = h.matrix(s + "attn.indexer.wk");
            T[d + "indexer.k_norm.weight"] = h.norm(s + "attn.indexer.k_norm.weight", false);
        }
        if (has_id(idx_sources, l)) {
            T[d + "indexer.attn_q_b.weight"] = h.matrix(s + "attn.indexer.wq_b");
            T[d + "indexer.proj.weight"] = h.matrix(s + "attn.indexer.weights_proj");
        }
        if (has_id(engram_layers, l)) {
            T[d + "engram_kv.weight"] = h.matrix(s + "engram.wkv");
            T[d + "engram_gate.weight"] = build_engram_gate(h, s + "engram.k_weight", s + "engram.q_weight",
                                                            uint64_t(hc), uint64_t(H));
        }

        T[d + "ffn_gate_inp.weight"] = h.matrix(s + "ffn.gate");
        T[d + "exp_probs_b.bias"] = h.norm(s + "ffn.gate.bias", false);
        if (n_sh > 0) {
            T[d + "ffn_gate_shexp.weight"] = h.matrix(s + "ffn.shared_experts.w1");
            T[d + "ffn_up_shexp.weight"] = h.matrix(s + "ffn.shared_experts.w3");
            T[d + "ffn_down_shexp.weight"] = h.matrix(s + "ffn.shared_experts.w2");
        }
        std::vector<std::string> g_mods, u_mods, d_mods;
        g_mods.reserve(size_t(E));
        u_mods.reserve(size_t(E));
        d_mods.reserve(size_t(E));
        for (int e = 0; e < E; ++e) {
            const std::string ep = s + "ffn.experts." + std::to_string(e) + ".";
            g_mods.push_back(ep + "w1");
            u_mods.push_back(ep + "w3");
            d_mods.push_back(ep + "w2");
        }
        T[d + "ffn_gate_exps.weight"] = h.stack(g_mods);
        T[d + "ffn_up_exps.weight"] = h.stack(u_mods);
        T[d + "ffn_down_exps.weight"] = h.stack(d_mods);
    }
}

}  // namespace tqllm
