#include "ds41_cuda_impl.hpp"

#include "dequant.hpp"
#include "device_caps.hpp"
#include "device_free.hpp"
#include "ds41_expert_tier.hpp"
#include "expert_bank_plan.hpp"
#include "host_expert_tier.hpp"
#include "quant_kernels.cuh"
#include "stacked_experts.hpp"
#include "tp_comm.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <numeric>

namespace tqllm {
namespace {

bool has_layer(const std::vector<int> &layers, int layer) {
    return std::find(layers.begin(), layers.end(), layer) != layers.end();
}

bool float_expert(uint32_t type) {
    return type == GGML_F32 || type == GGML_MXFP4;
}

size_t elements(const GgufTensor &t) {
    return std::accumulate(t.ne.begin(), t.ne.end(), size_t(1), std::multiplies<>());
}

size_t bank_slot_bytes(const GgufTensor &t) {
    if (t.type != GGML_IQ1_S && t.type != GGML_IQ2_XXS) return 0;
    const auto *format = expert_weight_format(t.type);
    if (!format) return 0;
    const int cols = int(t.ne[0]);
    return (format->row_bytes(cols) + format->aux_row_bytes(cols)) * t.ne[1];
}

}  // namespace

size_t ds41_host_tier_allowance(int local_ranks) {
    const size_t cap = ds41_host_tier_cap(std::getenv("TQLLM_DS41_HOST_TIER_MIB"));
    if (!cap) {
        std::fprintf(stderr, "deepseek41: host expert tier disabled (TQLLM_DS41_HOST_TIER_MIB unset or 0; the tier is opt-in)\n");
        return 0;
    }
    std::ifstream meminfo("/proc/meminfo");
    const std::string text(std::istreambuf_iterator<char>(meminfo), {});
    const size_t allowance = ds41_host_tier_allowance(host_ram_bytes(), host_available_bytes(text), local_ranks, cap);
    if (!allowance)
        std::fprintf(stderr, "deepseek41: host expert tier disabled (not enough host RAM for the requested cap)\n");
    return allowance;
}

void ds41_check(cudaError_t status, const char *what) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string("deepseek41: ") + what + ": " + cudaGetErrorString(status));
}

void Ds41Kv::init(KvMemory &mem, int layers, int rows, size_t key, size_t value) {
    pool = std::make_unique<KvPool>(mem, KvGeometry{layers, key, value, rows}, 1, 0);
    store = kv_store_policy("flat")->make(*pool, rows);
    if (!store->reserve(rows)) throw std::runtime_error("deepseek41: could not reserve flat KV");
}

void *Ds41Cuda::allocate(size_t bytes) {
    if (!bytes) return nullptr;
    void *ptr = nullptr;
    ds41_check(cudaMalloc(&ptr, bytes), "allocating CUDA memory");
    Ds41Allocation owned(ptr);
    memory.push_back(std::move(owned));
    return ptr;
}

void *Ds41Cuda::allocate_host(size_t bytes) {
    if (!bytes) return nullptr;
    void *ptr = nullptr;
    ds41_check(cudaMallocHost(&ptr, bytes), "allocating pinned host memory");
    Ds41HostAllocation owned(ptr);
    host_memory.push_back(std::move(owned));
    return ptr;
}

const void *Ds41Cuda::upload(const void *src, size_t bytes) {
    void *ptr = allocate(bytes);
    ds41_check(cudaMemcpyAsync(ptr, src, bytes, cudaMemcpyHostToDevice, s()), "uploading weights");
    // Loaders can release the host buffer as soon as upload returns.
    ds41_check(cudaStreamSynchronize(s()), "waiting for weight upload");
    return ptr;
}

Ds41Cuda::Ds41Cuda(const GgufFile &g, Ds41Config config, uint32_t ctx, LayerRange range,
                   std::shared_ptr<TpComm> comm, size_t expert_budget, bool quant, size_t keep_free, bool reuse,
                   size_t tier_allowance)
    : cfg(std::move(config)), capacity(ctx), lo(int(range.lo)), hi(int(range.hi)),
      tp(std::move(comm)), reference_quant(quant), prompt_reuse(reuse), chunk(int(std::min<uint32_t>(ctx, kDs41Chunk))),
      // The window for the first query must survive bulk writes for the rest of the chunk, plus slack for prefix reuse.
      ring_rows(std::min<int64_t>(ctx, int64_t(cfg.sliding_window) + std::max(chunk - 1, kDs41PrefixSlack))),
      max_compressed(std::any_of(cfg.compress_ratios.begin(), cfg.compress_ratios.end(),
                                [](int ratio) { return ratio == 1; }) ? int(ctx) : int(ctx / 2)),
      block_stride(cfg.candidate_block_size > 0 ? (max_compressed + cfg.candidate_block_size - 1) / cfg.candidate_block_size : 0),
      incoming(ds41_cut(cfg, lo)), outgoing(ds41_cut(cfg, hi)),
      index_group(std::min(chunk, kDs41IndexGroup)) {
    eos_id = uint32_t(g.num("tokenizer.ggml.eos_token_id", 1));
    if (eos_id >= vocab()) throw std::invalid_argument("deepseek41: invalid EOS token");
    cudaStream_t new_stream = nullptr;
    ds41_check(cudaStreamCreateWithFlags(&new_stream, cudaStreamNonBlocking), "creating CUDA stream");
    stream.reset(new_stream);
    cudaStream_t new_miss_stream = nullptr;
    ds41_check(cudaStreamCreateWithFlags(&new_miss_stream, cudaStreamNonBlocking), "creating expert miss CUDA stream");
    miss_stream.reset(new_miss_stream);
    cudaEvent_t new_route_ev = nullptr;
    ds41_check(cudaEventCreateWithFlags(&new_route_ev, cudaEventDisableTiming), "creating router CUDA event");
    route_ev.reset(new_route_ev);
    cublasHandle_t new_blas = nullptr;
    if (cublasCreate(&new_blas) != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error("deepseek41: creating cuBLAS handle failed");
    blas.reset(new_blas);
    if (cublasSetStream(blas.get(), s()) != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error("deepseek41: binding cuBLAS stream failed");
    load_weights(g);
    allocate_state();
    setup_experts(g, expert_budget, keep_free, tier_allowance);
    plan_layer_major(keep_free);
    synchronize();
    route_trace.open(std::getenv("TQLLM_DS41_ROUTE_TRACE"),
                     {cfg.n_layer, cfg.n_experts, cfg.n_experts_used, lo, hi, cfg.hidden, cfg.ff_exp},
                     tp ? tp->rank() : -1);
}

Ds41Cuda::~Ds41Cuda() {
    if (stream) cudaStreamSynchronize(stream.get());
    if (bank && miss_stream) bank->release_miss_stream(miss_stream.get());
}

void Ds41Cuda::load_weights(const GgufFile &g) {
    const auto put = [this](const void *data, size_t bytes) { return upload(data, bytes); };
    auto vector = [&](const std::string &name) {
        const auto &t = g.tensors.at(name);
        const auto data = g.read(t);
        std::vector<float> decoded(elements(t));
        dequantize_host(t.type, data.data(), decoded.data(), decoded.size());
        return static_cast<const float *>(upload(decoded.data(), decoded.size() * sizeof(float)));
    };
    auto matrix = [&](const std::string &name, int groups = 1) {
        const auto &t = g.tensors.at(name);
        auto raw = g.read(t);
        const int cols = int(t.ne[0]);
        const int rows = int(elements(t) / cols);
        Ds41Matrix result;
        if (t.type == GGML_F32) {
            result.mat = {upload(raw.data(), raw.size()), GGML_F32, rows, cols};
        } else {
            const auto *format = weight_format(t.type);
            if (!format) throw std::runtime_error("deepseek41: no CUDA weight format for " + name);
            result.mat = format->load(raw, rows, cols, put, s());
            if (!result.mat.fmt || result.mat.fmt->basis() != Basis::Plain)
                throw std::runtime_error("deepseek41: unsupported CUDA weight layout for " + name);
        }
        if (groups > 1) {
            const int per_group = rows / groups;
            const Mat &m = result.mat;
            const size_t row = m.fmt ? m.fmt->row_bytes(cols) : size_t(cols) * sizeof(float);
            const size_t aux = m.fmt ? m.fmt->aux_row_bytes(cols) : 0;
            if (!row || (m.aux && !aux)) throw std::runtime_error("deepseek41: cannot slice output LoRA groups");
            for (int group = 0; group < groups; ++group) {
                Mat part = m;
                const size_t offset = size_t(group) * per_group;
                part.rows = per_group;
                part.p = static_cast<const char *>(m.p) + offset * row;
                if (m.aux) part.aux = static_cast<const char *>(m.aux) + offset * aux;
                result.groups.push_back(part);
            }
        }
        return result;
    };
    if (lo == 0) embedding.open(g, "token_embd.weight");
    if (hi == cfg.n_layer) {
        head = matrix("output.weight");
        final_norm = vector("output_norm.weight");
    }
    if (std::any_of(cfg.engram_layers.begin(), cfg.engram_layers.end(), [&](int l) { return l >= lo && l < hi; }))
        engram.open(g, "per_layer_token_embd.weight");

    for (int l = lo; l < hi; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        auto mhc = [&](const std::string &kind) {
            return Ds41Mhc{matrix(p + "hc_" + kind + "_fn.weight"), vector(p + kind + "_norm.weight"),
                           vector(p + "hc_" + kind + "_scale.weight"), vector(p + "hc_" + kind + "_base.weight")};
        };
        auto &w = local.emplace_back();
        w.attn = mhc("attn");
        w.ffn = mhc("ffn");
        w.qa = matrix(p + "attn_q_a.weight");
        w.qb = matrix(p + "attn_q_b.weight");
        w.kv = matrix(p + "attn_kv.weight");
        w.oa = matrix(p + "attn_output_a.weight", cfg.o_groups);
        w.ob = matrix(p + "attn_output_b.weight");
        w.qa_norm = vector(p + "attn_q_a_norm.weight");
        w.kv_norm = vector(p + "attn_kv_a_norm.weight");
        w.sinks = vector(p + "attn_sinks.weight");
        if (cfg.is_kv_source(l)) {
            w.compressor = matrix(p + "attn_compressor_kv.weight");
            if (cfg.compress_ratios[l] == 2) w.compressor_gate = matrix(p + "attn_compressor_gate.weight");
            w.compressor_norm = vector(p + "attn_compressor_norm.weight");
            w.ik = matrix(p + "indexer.attn_k.weight");
            w.ik_norm = vector(p + "indexer.k_norm.weight");
        }
        if (cfg.is_topk_source(l)) {
            w.iq = matrix(p + "indexer.attn_q_b.weight");
            w.iw = matrix(p + "indexer.proj.weight");
        }
        if (cfg.engram_index(l) >= 0) {
            w.engram = matrix(p + "engram_kv.weight");
            w.engram_gate = vector(p + "engram_gate.weight");
        }
        w.router = matrix(p + "ffn_gate_inp.weight");
        w.router_bias = vector(p + "exp_probs_b.bias");
        if (cfg.n_expert_shared) {
            w.shared_gate = matrix(p + "ffn_gate_shexp.weight");
            w.shared_up = matrix(p + "ffn_up_shexp.weight");
            w.shared_down = matrix(p + "ffn_down_shexp.weight");
        }
    }
}

void Ds41Cuda::setup_experts(const GgufFile &g, size_t budget, size_t keep_free, size_t tier_allowance) {
    std::vector<size_t> slot_bytes(local.size());
    std::map<std::string, const MappedGguf *> shard;
    std::vector<std::array<const MappedGguf *, 3>> layer_shards(local.size());
    for (int l = lo; l < hi; ++l) {
        const std::string prefix = "blk." + std::to_string(l) + ".";
        const bool fp32 = float_expert(g.tensors.at(prefix + kGlmExpertProjection[0]).type);
        for (int p = 0; p < 3; ++p) {
            const auto &t = g.tensors.at(prefix + kGlmExpertProjection[p]);
            if (fp32 && float_expert(t.type)) {
                auto raw = g.read(t);
                std::vector<float> values(elements(t));
                dequantize_host_rows(t.type, raw.data(), values.data(), values.size() / t.ne[0], t.ne[0]);
                local[l - lo].float_experts[p] = {upload(values.data(), values.size() * sizeof(float)),
                                                 GGML_F32, int(values.size() / t.ne[0]), int(t.ne[0])};
                continue;
            }
            const size_t bytes = bank_slot_bytes(t);
            if (fp32 || !bytes)
                throw std::runtime_error("deepseek41: unsupported routed weight layout for " + prefix + kGlmExpertProjection[p]);
            const auto &path = t.file.empty() ? g.path : t.file;
            auto &mapping = shard[path];
            if (!mapping) {
                maps.push_back(std::make_unique<MappedGguf>(path));
                mapping = maps.back().get();
            }
            layer_shards[l - lo][p] = mapping;
            slot_bytes[l - lo] += bytes;
        }
    }
    const size_t slot_total = std::accumulate(slot_bytes.begin(), slot_bytes.end(), size_t(0));
    if (!slot_total) return;
    // Warm MMQ runtime state before measuring free VRAM so its module allocations do not eat into keep_free.
    tqllm_cuda::mmq_warm();
    size_t free = 0, total = 0;
    ds41_check(cudaMemGetInfo(&free, &total), "sizing expert banks");
    // Both first builds and rebuilds charge packed bytes only; leave their physical tails outside the slot plan.
    constexpr size_t kMinExpertReserve = size_t(1536) << 20;
    constexpr size_t kPrefExpertReserve = size_t(1664) << 20;
    const size_t padding = std::count_if(slot_bytes.begin(), slot_bytes.end(), [](size_t b) { return b != 0; }) * kExpertBankMaxPadding;
    const size_t min_reserve = std::max(keep_free, kMinExpertReserve) + padding;
    const size_t pref_reserve = std::max(keep_free, kPrefExpertReserve) + padding;
    const size_t min_bank = slot_total * size_t(cfg.n_experts_used);
    const size_t reserve = (!budget && free > pref_reserve + min_bank) ? pref_reserve : min_reserve;
    const size_t available = free > reserve ? free - reserve : 0;
    if (!budget) budget = available;
    if (budget > available || budget < min_bank)
        throw std::runtime_error("deepseek41: out of memory for expert banks (reduce --context or change --split-at)");
    const auto plan = expert_layer_slots(budget, slot_bytes, std::vector<double>(local.size()),
                                         cfg.n_experts_used, cfg.n_experts);
    expert_bytes = plan.bytes + padding;
    const int max_slots = *std::max_element(plan.slots.begin(), plan.slots.end());
    const MixedExpertCache::Source source = [this, layer_shards = std::move(layer_shards)](int l, int expert) {
        const std::string prefix = "blk." + std::to_string(l + lo) + ".";
        return stacked_expert_payload(prefix, [&](const std::string &name) -> const MappedGguf & {
            for (int p = 0; p < 3; ++p)
                if (name == prefix + kGlmExpertProjection[p]) return *layer_shards[l][p];
            throw std::logic_error("deepseek41: unknown expert projection " + name);
        }, expert);
    };
    bank = std::make_unique<MixedExpertCache>(int(local.size()), cfg.n_experts, cfg.hidden, cfg.ff_exp, max_slots, budget, source, s());
    auto caps = plan.slots;
    for (int &cap : caps) cap = std::max(cap, 1);
    bank->set_layer_slots(caps);
    bank->set_miss_stream(miss_stream.get());
    if (const char *pipeline = std::getenv("TQLLM_DS41_LOADER_MISS_PIPELINE"); pipeline && std::strcmp(pipeline, "1") == 0)
        bank->set_loader_miss_pipeline(true);
    if (plan.bytes < slot_total * size_t(cfg.n_experts))
        setup_expert_tier(slot_bytes, plan.slots, source, tier_allowance);
    else
        std::fprintf(stderr, "deepseek41: layers %d..%d, host expert tier disabled (all experts fit in VRAM)\n", lo, hi - 1);
    std::fprintf(stderr, "deepseek41: layers %d..%d, expert banks up to %d/%d slots (%.2f GiB planned)\n",
                 lo, hi - 1, max_slots, cfg.n_experts, double(plan.bytes) / (size_t(1) << 30));
}

void Ds41Cuda::setup_expert_tier(const std::vector<size_t> &slot_bytes, const std::vector<int> &slots,
                                const MixedExpertCache::Source &source, size_t allowance) {
    const auto disabled = [&](const char *reason) {
        std::fprintf(stderr, "deepseek41: layers %d..%d, host expert tier disabled (%s; %.2f GiB rank allowance)\n",
                     lo, hi - 1, reason, double(allowance) / (size_t(1) << 30));
    };
    const size_t bytes = ds41_host_tier_bytes(allowance, slot_bytes, slots, cfg.n_experts);
    if (!bytes) {
        if (!allowance) return;  // ds41_host_tier_allowance() already reported why the tier is off
        return disabled("a size class cannot hold one bank wave");
    }
    int device = 0, integrated = 0;
    ds41_check(cudaGetDevice(&device), "finding CUDA device for the host expert tier");
    ds41_check(cudaDeviceGetAttribute(&integrated, cudaDevAttrIntegrated, device), "checking for shared device memory");
    if (integrated) return disabled("shared device memory");
    void *pinned = nullptr;
    if (cudaMallocHost(&pinned, bytes) != cudaSuccess) {
        (void)cudaGetLastError();
        return disabled("pinned allocation failed");
    }
    Ds41HostAllocation owned(pinned);
    try {
        auto tier = std::make_unique<HostExpertTier>(int(local.size()), cfg.n_experts, slot_bytes,
            static_cast<char *>(pinned), bytes, [this, source](int layer, int expert, char *dst) {
                const auto payload = source(layer, expert);
                for (int p = 0; p < 3; ++p) {
                    const int rows = p == 2 ? cfg.hidden : cfg.ff_exp, cols = p == 2 ? cfg.ff_exp : cfg.hidden;
                    const auto *format = expert_weight_format(payload[p].type);
                    const size_t data = format->row_bytes(cols) * rows;
                    const size_t aux = format->aux_row_bytes(cols) * rows;
                    Mat mat;
                    if (!format->load_into(payload[p].bytes.data, payload[p].bytes.size, rows, cols,
                                           dst, data, dst + data, aux, mat))
                        throw std::logic_error("deepseek41: expert loader refused the host tier layout");
                    dst += data + aux;
                }
            }, 4);
        bank->set_host_tier(tier.get(), /*prefetch=*/false);
        expert_tier = std::move(tier);
        expert_tier_memory = std::move(owned);
    } catch (const std::bad_alloc &) {
        return disabled("tier metadata allocation failed");
    }
    std::fprintf(stderr, "deepseek41: layers %d..%d, host expert tier %.2f GiB (%d blocks, %d size classes)\n",
                 lo, hi - 1, double(bytes) / (size_t(1) << 30), expert_tier->blocks(), expert_tier->classes());
}

void Ds41Cuda::plan_layer_major(size_t keep_free) {
    if (!bank) return;
    constexpr size_t kMinPlanMargin = size_t(384) << 20;
    constexpr size_t kAllocSlack = size_t(32) << 20;  // cudaMalloc granularity across ~35 persistent buffers
    size_t free = 0, total = 0;
    ds41_check(cudaMemGetInfo(&free, &total), "sizing layer-major prefill");
    // Expert banks are allocated lazily on first use, so subtract their full planned footprint.
    const size_t post_bank = free > expert_bytes ? free - expert_bytes : 0;
    const size_t margin = std::max(keep_free, kMinPlanMargin);
    if (post_bank <= margin) {
        if (!tp) std::fprintf(stderr, "deepseek41: layers %d..%d, layer-major prefill disabled (%.2f GiB post-bank <= %.2f GiB margin)\n",
                              lo, hi - 1, double(post_bank) / (size_t(1) << 30), double(margin) / (size_t(1) << 30));
        return;
    }
    const size_t avail = post_bank - margin;
    const size_t H = size_t(cfg.hidden), hc = size_t(cfg.hc_mult), F = size_t(cfg.ff_exp), K = size_t(cfg.n_experts_used);
    const size_t D = size_t(cfg.head_dim), heads = size_t(cfg.n_heads), E = size_t(cfg.n_experts);
    const size_t max_slots = size_t(bank->slots());
    const size_t per_tok =
        (hc * H + H) * sizeof(float) + H * sizeof(__half) +
        K * H * sizeof(__nv_bfloat16) +
        (hc + hc + hc * hc + hc * (2 + hc)) * sizeof(float) +
        (size_t(cfg.q_lora_rank) + D + E + size_t(cfg.indexer_heads)) * sizeof(float) +
        K * (sizeof(int) + sizeof(float)) +
        size_t(cfg.indexer_top_k + 1) * sizeof(int) + size_t(block_stride);
    const int max_win = int((std::min<size_t>(capacity, size_t(kDs41PrefillMax)) / size_t(chunk)) * size_t(chunk));
    auto work_bytes = [&](int w) -> size_t {
        const size_t batch_cap = std::min<size_t>(size_t(kDs41BatchAssign), size_t(w) * K);
        const size_t attn_s = std::min<size_t>(size_t(w), size_t(kDs41AttnChunk));
        const size_t mq_x_b = (H % 128 == 0) ? tqllm_cuda::mmq_act_bytes(int(batch_cap), int(H)) : 0;
        const size_t mq_a_b = (F % 128 == 0) ? tqllm_cuda::mmq_act_bytes(int(batch_cap), int(F)) : 0;
        const size_t attn_bytes =
            attn_s * (size_t(2) * heads * D + size_t(cfg.o_groups) * size_t(cfg.o_lora_rank) +
                      (heads * D / size_t(cfg.o_groups)) + size_t(cfg.o_lora_rank)) * sizeof(float);
        const size_t batch_bytes =
            batch_cap * (H * 4 + F * 6 + 2 * sizeof(int)) + mq_x_b + mq_a_b +
            (max_slots + batch_cap) * sizeof(int2) + max_slots * sizeof(int) +
            max_slots * std::min<size_t>(size_t(w), batch_cap) * sizeof(int);
        return size_t(w) * per_tok + batch_bytes + attn_bytes + kAllocSlack;
    };
    int mine = 0;
    for (int w = max_win; w >= 2 * chunk; w -= chunk) {
        if (work_bytes(w) <= avail) { mine = w; break; }
    }
    pf_window = mine;
    if (!tp) {
        if (pf_window >= 2 * chunk)
            std::fprintf(stderr, "deepseek41: layers %d..%d, layer-major prefill window %d tokens (MMQ grouped experts)\n",
                         lo, hi - 1, pf_window);
        else
            std::fprintf(stderr, "deepseek41: layers %d..%d, layer-major prefill disabled (%.2f GiB headroom)\n",
                         lo, hi - 1, double(avail) / (size_t(1) << 30));
    }
}

void Ds41Cuda::allocate_state() {
    const int H = cfg.hidden, hc = cfg.hc_mult, D = cfg.head_dim, heads = cfg.n_heads;
    const int index_d = cfg.indexer_head_dim, index_h = cfg.indexer_heads;
    const int F = cfg.ff_exp, Fsh = F * cfg.n_expert_shared, assign = chunk * cfg.n_experts_used;
    kv_memory = make_cuda_kv_memory(s());
    swa.init(*kv_memory, hi - lo, ring_rows, size_t(D) * sizeof(float));
    compressed.resize(cfg.n_layer);
    pending_values.resize(cfg.n_layer);
    pending_gates.resize(cfg.n_layer);
    for (int l = 0; l < hi; ++l) {
        const bool owner = l >= lo && cfg.is_kv_source(l);
        const bool keys = owner || has_layer(incoming.index_keys, l);
        if (!owner && !has_layer(incoming.kv, l)) continue;
        const int ratio = cfg.compress_ratios[l];
        compressed[l].init(*kv_memory, 1, std::max(1, int(capacity) / ratio),
                           size_t(D) * sizeof(float), keys ? size_t(index_d) * sizeof(float) : 0);
        if (owner && ratio == 2) {
            pending_values[l] = alloc(D);
            pending_gates[l] = alloc(D);
        }
    }
    const auto win = ds41_rope_freqs(cfg, false), comp = ds41_rope_freqs(cfg, true);
    window_freq = static_cast<const float *>(upload(win.data(), win.size() * sizeof(float)));
    compressed_freq = static_cast<const float *>(upload(comp.data(), comp.size() * sizeof(float)));
    h = alloc(size_t(chunk) * hc * H); h_next = alloc(size_t(chunk) * hc * H);
    pre = alloc(chunk * hc); post = alloc(chunk * hc); comb = alloc(chunk * hc * hc); mix = alloc(chunk * hc * (2 + hc));
    x = alloc(size_t(chunk) * H); y = alloc(size_t(chunk) * H);
    qr = alloc(chunk * cfg.q_lora_rank); q = alloc(size_t(chunk) * heads * D); kv = alloc(chunk * D);
    attended = alloc(size_t(chunk) * heads * D); o_mid = alloc(chunk * cfg.o_groups * cfg.o_lora_rank);
    attn_split_buf = alloc(size_t(kDs41AttnSplits) * size_t(heads) * (size_t(D) + 2));
    group_input = alloc(size_t(chunk) * heads * D / cfg.o_groups);
    group_output = alloc(chunk * cfg.o_lora_rank);
    const int engram_width = engram.is_open() ? cfg.engram_cols * cfg.engram_head_dim : 0;
    if (engram_width) {
        engram_input = alloc(size_t(chunk) * engram_width);
        engram_output = alloc(size_t(chunk) * (hc + 1) * H);
        pinned_engram = alloc_host<float>(std::max<size_t>(1, cfg.engram_layers.size()) * size_t(engram_width));
        history.reserve(cfg.engram_ngram_size - 1);
    }
    if (lo == 0) pinned_embed = alloc_host<float>(size_t(hc) * H);
    host_rows.resize(size_t(chunk) * std::max(hc * H, engram_width));
    latent = alloc(chunk * D); comp_values = alloc(chunk * D); comp_gates = alloc(chunk * D);
    ik = alloc(chunk * index_d); iq = alloc(size_t(chunk) * index_h * index_d); iw = alloc(chunk * index_h);
    index_scores = alloc(size_t(index_group) * max_compressed);
    block_max = alloc(size_t(index_group) * block_stride);
    candidates = alloc<uint8_t>(size_t(chunk) * block_stride);
    topk_ids = alloc<int>(chunk * cfg.indexer_top_k); topk_counts = alloc<int>(chunk);
    route_scores = alloc(chunk * cfg.n_experts); route_weights = alloc(assign);
    expert_ids = alloc<int>(assign); host_experts.resize(assign);
    decode_asg_ids = alloc<int>(cfg.n_experts_used);
    pinned_experts = alloc_host<int>(cfg.n_experts_used);
    pinned_slots = alloc_host<int>(std::max<size_t>(1, local.size()) * size_t(cfg.n_experts_used));
    pinned_asg = alloc_host<int>(std::max<size_t>(1, local.size()) * size_t(cfg.n_experts_used));
    shared = alloc(size_t(chunk) * H);
    const size_t f_scratch = std::max(size_t(chunk) * Fsh, size_t(assign) * F);
    gate_f = alloc(f_scratch); up_f = alloc(f_scratch); act_f = alloc(f_scratch); down_f = alloc(size_t(assign) * H);
    gate_b = alloc<__nv_bfloat16>(size_t(assign) * F);
    up_b = alloc<__nv_bfloat16>(size_t(assign) * F);
    down_b = alloc<__nv_bfloat16>(size_t(assign) * H);
    decode_tmp_b = alloc<__nv_bfloat16>(size_t(cfg.n_experts_used) * H);
    expert_input = alloc<__half>(size_t(chunk) * H); expert_act = alloc<__half>(size_t(assign) * F);
    input_half_elems = size_t(chunk) * std::max({hc * H, engram_width, Fsh, cfg.o_groups * cfg.o_lora_rank,
                                                 cfg.q_lora_rank, heads * D / cfg.o_groups});
    input_half = alloc<__half>(input_half_elems);
    size_t dequant = 0;
    for (const auto &w : local) {
        const Mat &a = w.oa.groups.empty() ? w.oa.mat : w.oa.groups.front();
        for (const Mat *m : {&w.attn.fn.mat, &w.ffn.fn.mat, &w.router.mat,
                            &w.qa.mat, &w.qb.mat, &w.kv.mat, &a, &w.ob.mat, &w.engram.mat,
                            &w.compressor.mat, &w.compressor_gate.mat, &w.ik.mat, &w.iq.mat, &w.iw.mat,
                            &w.shared_gate.mat, &w.shared_up.mat, &w.shared_down.mat})
            if (m->fmt) dequant = std::max(dequant, size_t(m->rows) * m->cols);
    }
    dequant_half = alloc<__half>(dequant);
    if (lo == 0 || hi == cfg.n_layer) scores = alloc(cfg.vocab);
    next_token = alloc<int>(1);
}

size_t Ds41Cuda::kv_device_bytes() const {
    size_t bytes = swa.pool->bytes(KvTier::device);
    for (const auto &cache : compressed)
        if (cache.pool) bytes += cache.pool->bytes(KvTier::device);
    return bytes;
}

std::vector<uint64_t> ds41_split_costs(const GgufFile &g, const Ds41Config &cfg, uint32_t context) {
    const uint64_t row = sizeof(float) * uint64_t(cfg.head_dim);
    const uint64_t swa_rows = std::min<uint64_t>(context, uint64_t(cfg.sliding_window) + std::max(kDs41Chunk - 1, kDs41PrefixSlack));
    std::vector<uint64_t> costs(cfg.n_layer, row * swa_rows);
    for (const auto &[name, tensor] : g.tensors) {
        if (name.compare(0, 4, "blk.") != 0 || name.find("_vl.") != std::string::npos) continue;
        const int layer = std::stoi(name.substr(4));
        if (layer >= 0 && layer < cfg.n_layer) {
            const auto slot = name.find("_exps.weight") != std::string::npos ? bank_slot_bytes(tensor) : 0;
            costs[layer] += slot ? slot * cfg.n_experts_used : tensor.bytes;
        }
    }
    for (int l = 0; l < cfg.n_layer; ++l)
        if (cfg.is_kv_source(l))
            costs[l] += context / cfg.compress_ratios[l] * (row + sizeof(float) * uint64_t(cfg.indexer_head_dim));
    return costs;
}

std::unique_ptr<Engine> make_ds41_engine(const GgufFile &g, Ds41Config cfg, uint32_t context, LayerRange range,
                                        std::shared_ptr<TpComm> comm, size_t budget, bool quant,
                                        size_t keep_free, size_t *planned_experts, bool prompt_reuse,
                                        std::optional<size_t> tier_allowance) {
    require_mma("DeepSeek-V4.1 (CUDA engine)");
    ds41_validate_schema(g, cfg);
    const double limit = g.num("deepseek41.context_length", 1048576);
    if (!context || context > limit || context > 1048576 || range.lo >= range.hi || range.hi > uint32_t(cfg.n_layer))
        throw std::invalid_argument("deepseek41: invalid context or layer range");
    if ((!comm && (range.lo != 0 || range.hi != uint32_t(cfg.n_layer))) || cfg.head_dim > 2048 ||
        cfg.hc_mult > 16 || cfg.n_experts > 1024 || cfg.n_experts_used > 64)
        throw std::invalid_argument("deepseek41: geometry is outside the CUDA kernel limits");
    if (quant && (cfg.head_dim % 32 || cfg.indexer_head_dim % 32 || (cfg.n_heads / cfg.o_groups * cfg.head_dim) % 32))
        throw std::invalid_argument("deepseek41: CUDA activation quantization requires 32-element alignment");
    const size_t allowance = tier_allowance ? *tier_allowance : ds41_host_tier_allowance(comm ? comm->local_ranks() : 1);
    auto engine = std::make_unique<Ds41Cuda>(g, std::move(cfg), context, range, std::move(comm), budget, quant,
                                             keep_free, prompt_reuse, allowance);
    if (planned_experts) *planned_experts = engine->expert_bytes;
    return engine;
}

int ds41_prefill_window(const Engine &engine) {
    const auto *ds = dynamic_cast<const Ds41Cuda *>(&engine);
    if (!ds) throw std::logic_error("deepseek41: ds41_prefill_window called on non-ds41 engine");
    return ds->pf_window;
}

void ds41_set_prefill_window(Engine &engine, int window) {
    auto *ds = dynamic_cast<Ds41Cuda *>(&engine);
    if (!ds) throw std::logic_error("deepseek41: ds41_set_prefill_window called on non-ds41 engine");
    const int clamped = std::min(ds->pf_window, std::max(0, window));
    const int next_win = clamped >= 2 * ds->chunk ? (clamped / ds->chunk) * ds->chunk : 0;
    if (next_win != ds->pf_window) ds->pf_work.reset();
    ds->pf_window = next_win;
    if (ds->pf_window >= 2 * ds->chunk)
        std::fprintf(stderr, "deepseek41: layers %d..%d, layer-major prefill window %d tokens (MMQ grouped experts)\n",
                     ds->lo, ds->hi - 1, ds->pf_window);
}

}  // namespace tqllm
