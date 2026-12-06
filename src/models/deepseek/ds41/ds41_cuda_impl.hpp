#pragma once

#include "ds41_cuda.hpp"
#include "ds41_engram.hpp"
#include "ds41_prof.hpp"
#include "ds41_split.hpp"
#include "engine.hpp"
#include "kv_store.hpp"
#include "tq3_expert_cache.hpp"

#include <cublas_v2.h>
#include <chrono>
#include <type_traits>

namespace tqllm {

inline constexpr int kDs41Chunk = 64;
inline constexpr int kDs41IndexGroup = 16;
inline constexpr int kDs41AttnChunk = 256;
inline constexpr int kDs41PrefillMax = 4096;
inline constexpr int kDs41BatchAssign = 4096;

void ds41_check(cudaError_t status, const char *what);

struct Ds41DeviceFree {
    void operator()(void *p) const { cudaFree(p); }
};
using Ds41Allocation = std::unique_ptr<void, Ds41DeviceFree>;

struct Ds41Matrix {
    Mat mat;
    std::vector<Mat> groups;
};

struct Ds41Mhc {
    Ds41Matrix fn;
    const float *norm, *scale, *base;
};

struct Ds41Layer {
    Ds41Mhc attn, ffn;
    Ds41Matrix qa, qb, kv, oa, ob;
    const float *qa_norm, *kv_norm, *sinks;
    Ds41Matrix compressor, compressor_gate, ik, iq, iw;
    const float *compressor_norm = nullptr, *ik_norm = nullptr;
    Ds41Matrix engram;
    const float *engram_gate = nullptr;
    Ds41Matrix router, shared_gate, shared_up, shared_down;
    const float *router_bias;
    std::array<Mat, 3> float_experts{};
};

struct Ds41Kv {
    std::unique_ptr<KvPool> pool;
    std::unique_ptr<KvStore> store;
    void init(KvMemory &memory, int layers, int rows, size_t key, size_t value = 0);
    float *row(int layer, bool key, int pos) const {
        return static_cast<float *>(store->row(layer, key, pos));
    }
};

struct Ds41Cuda final : Engine {
    Ds41Cuda(const GgufFile &g, Ds41Config cfg, uint32_t ctx, LayerRange range, std::shared_ptr<TpComm> comm,
             size_t expert_budget, bool reference_quant, size_t keep_free);

    uint32_t step(uint32_t id, uint32_t pos, bool sample, float *capture) override;
    bool prefill_state(const std::vector<uint32_t> &ids, uint32_t pos) override;
    bool incremental() const override { return true; }
    void spec_begin(const std::vector<uint32_t> &ids, uint32_t limit, int) override;
    bool spec_advance() override;
    void spec_abort(int) override { generated.clear(); }
    std::vector<uint32_t> spec_finish(uint64_t *stats) override;
    std::vector<uint32_t> generate_spec(const std::vector<uint32_t> &ids, uint32_t limit, int drafts, uint64_t *stats) override;
    const std::vector<uint32_t> &spec_tokens(int) const override { return generated; }
    bool first_logits(std::vector<float> &out) const override;
    void set_ignore_eos(bool flag) override { ignore_eos = flag; }
    const float *logits() const override { return scores; }
    void synchronize() override;
    uint32_t layers() const override { return cfg.n_layer; }
    uint32_t hidden() const override { return cfg.hidden; }
    uint32_t vocab() const override { return cfg.vocab; }
    uint32_t eos() const override { return eos_id; }
    uint32_t context() const override { return capacity; }
    size_t kv_device_bytes() const override;

    const Ds41Config cfg;
    const uint32_t capacity;
    const int lo, hi;
    const std::shared_ptr<TpComm> tp;
    const bool reference_quant;
    const int chunk, ring_rows, max_compressed, block_stride;
    const Ds41Cut incoming, outgoing;
    const int index_group;
    int pf_window = 0;
    uint32_t eos_id = 0, position = 0, pending_token = 0, generation_limit = 0;
    bool valid = true, ignore_eos = false, first_logits_ready = false;
    std::vector<uint32_t> generated;
    std::chrono::steady_clock::time_point prefill_done;
    uint64_t prefill_us = 0;
    size_t expert_bytes = 0;

    struct StreamFree { void operator()(cudaStream_t s) const { cudaStreamDestroy(s); } };
    struct BlasFree { void operator()(cublasHandle_t h) const { cublasDestroy(h); } };
    std::unique_ptr<std::remove_pointer_t<cudaStream_t>, StreamFree> stream;
    std::unique_ptr<std::remove_pointer_t<cublasHandle_t>, BlasFree> blas;
    cudaStream_t s() const { return stream.get(); }
    std::vector<Ds41Allocation> memory;
    std::unique_ptr<KvMemory> kv_memory;
    Ds41Kv swa;
    std::vector<Ds41Kv> compressed;
    std::vector<float *> pending_values, pending_gates;
    std::vector<Ds41Layer> local;
    std::unique_ptr<MixedExpertCache> bank;
    std::vector<std::unique_ptr<MappedGguf>> maps;
    Ds41RowReader embedding, engram;
    std::vector<int32_t> history;
    std::vector<float> host_rows;
    std::vector<int> host_experts;
    std::vector<int> host_slots;
    Ds41Prof prof;

    Ds41Matrix head;
    const float *final_norm = nullptr, *window_freq = nullptr, *compressed_freq = nullptr;
    float *h, *h_next, *pre, *post, *comb, *mix, *x, *y;
    float *qr, *q, *kv, *attended, *o_mid, *group_input, *group_output;
    float *engram_input = nullptr, *engram_output = nullptr;
    float *latent, *comp_values, *comp_gates, *ik, *iq, *iw, *index_scores, *block_max;
    float *route_scores, *route_weights, *shared, *gate_f, *up_f, *act_f, *down_f, *scores = nullptr;
    int *expert_ids, *topk_ids, *topk_counts, *next_token;
    uint8_t *candidates;
    __half *input_half, *dequant_half, *expert_input, *expert_act;
    size_t input_half_elems = 0;
    __nv_bfloat16 *gate_b, *up_b, *down_b;

    void *allocate(size_t bytes);
    template <class T = float> T *alloc(size_t count) { return static_cast<T *>(allocate(count * sizeof(T))); }
    const void *upload(const void *src, size_t bytes);
    void load_weights(const GgufFile &g);
    void setup_experts(const GgufFile &g, size_t budget, size_t keep_free);
    void plan_layer_major(size_t keep_free);
    bool use_layer_major(size_t n) const { return n > size_t(chunk) && pf_window >= 2 * chunk; }
    void allocate_state();
    void project_with_dequant(const Mat &w, const float *input, float *output, int n, bool already_dequantized);
    void project(const Mat &w, const float *input, float *output, int n);
    void prepare_at(const Ds41Mhc &w, const float *h_in, float *pre_io, float *post_out, float *comb_out, int n);
    void prepare(const Ds41Mhc &w, int n);
    void attention_at(const Ds41Layer &w, int layer, int pos, int n,
                      int *tk_ids, int *tk_counts, uint8_t *cand);
    void attention(const Ds41Layer &w, int layer, int pos, int n);
    void compress(const Ds41Layer &w, int layer, const float *freq, int pos, int n);
    void moe(const Ds41Layer &w, int layer, int n);
    void relay_buffers(const Ds41Cut &cut, bool send, int pos, int n,
                       float *h_buf, float *pre_buf, int *tk_counts, int *tk_ids, uint8_t *cand);
    void relay(const Ds41Cut &cut, bool send, int pos, int n);
    uint32_t forward(const uint32_t *ids, int pos, int n, bool sample, float *capture = nullptr);
    uint32_t prefill_layer_major(const uint32_t *ids, int pos, int total, bool sample);
    uint32_t prefill_chunk(const uint32_t *ids, int index, int pos, int n, bool sample);
    void lap(Ds41Prof::Phase phase);
    ExpertCacheStats cache_stats() const { return bank ? bank->stats() : ExpertCacheStats{}; }
    void validate(const uint32_t *ids, uint32_t pos, size_t n) const;
};

}  // namespace tqllm
