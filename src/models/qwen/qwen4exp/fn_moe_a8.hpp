#pragma once

#include "fn_checkpoint.hpp"
#include "qwen4exp_kernels.cuh"

// A later graph bucket may use a projection that startup's short warm-up did
// not need. Upload its Mat and signs before any capture.
inline void Checkpoint::preload_fitq_mats() const {
    for (const auto & [name, i] : owners_) {
        const auto & t = files_[i]->file().tensors.at(name);
        if (t.type < GGML_FITQ_T2 || t.type > GGML_FITQ_PLAIN8) continue;
        require(t.ne.size() == 2, "FITQ projection must be a matrix: " + name);
        if (name == "output.weight") {
            (void)head_resident();  // validate against the trunk's hidden size before caching
            continue;
        }
        auto & r = resident_[name]; if (!r) r = std::make_unique<Resident>();
        load_native(*r, name, int(t.ne[1]), int(t.ne[0]));
    }
}

inline void Checkpoint::preload_fitq_gate_inputs() const {
    if (!gdn_grouped_heads || !fitq_gate_inputs_.empty()) return;
    PersistentAlloc keep;
    const size_t nlayers = static_cast<size_t>(config.layers + (has_mtp ? 1 : 0));
    std::vector<FitqGateInput> inputs(nlayers);
    for (size_t l = 0; l < nlayers; ++l) {
        const auto prefix = "blk." + std::to_string(l) + ".";
        const auto & kv = file(prefix + expert_suffixes[0]).file().kv;
        const auto found = kv.find("tqllm.fitq." + prefix + "gate_input");
        if (found == kv.end()) continue;
        const auto & sign = found->second;
        tqllm::FitqSlot h;
        h.cols = config.hidden;
        h.rot_in_log2 = uint8_t(sign.num);
        h.sign_bytes = sign.str.size();
        std::vector<char> host(sizeof h + h.sign_bytes);
        std::memcpy(host.data(), &h, sizeof h);
        std::memcpy(host.data() + sizeof h, sign.str.data(), h.sign_bytes);
        auto & input = inputs[l];
        input.storage = device_copy(host);
        input.mat.cols = config.hidden;
        input.mat.meta = input.storage->p;
        input.mat.layout = h.rot_in_log2;
    }
    fitq_gate_inputs_ = std::move(inputs);
}

struct FnSharedA8 {
    const Checkpoint & cp;
    std::unique_ptr<Device<char>> buf;
    bool set = false;
    FnSharedA8(const Checkpoint & c, const std::string & prefix, const char * sa, const char * sb,
               const float * x, int tokens, bool side = false) : cp(c) {
        if (!c.resident || !c.gdn_grouped_heads || !x || tokens <= 0) return;
        const std::string na = prefix + sa, nb = prefix + sb;
        if (!c.has_tensor(na) || !c.has_tensor(nb)) return;
        const auto & ta = c.file(na).file().tensors.at(na);
        const auto & tb = c.file(nb).file().tensors.at(nb);
        if (ta.ne.size() != 2 || tb.ne.size() != 2 || ta.ne[0] != tb.ne[0]) return;
        const auto * fa = tqllm::weight_format(ta.type);
        const auto * fb = tqllm::weight_format(tb.type);
        if (!fa || !fb || !fa->has_a8() || !fb->has_a8()) return;
        const int cols = int(ta.ne[0]), rows_a = int(ta.ne[1]), rows_b = int(tb.ne[1]);
        const size_t bytes = tqllm::fitq::expert_a8_bytes(cols, tokens, false);
        const size_t aligned = (std::max<size_t>(bytes, 1) + 255) & ~size_t(255);
        if ((c.stream_ || side) && (!g_arena || g_persistent || g_arena->used + aligned > g_arena->size)) return;
        auto & ra = c.resident_[na]; if (!ra) ra = std::make_unique<Checkpoint::Resident>();
        auto & rb = c.resident_[nb]; if (!rb) rb = std::make_unique<Checkpoint::Resident>();
        c.load_native(*ra, na, rows_a, cols);
        c.load_native(*rb, nb, rows_b, cols);
        if (ra->a8_rot_in == 0 || ra->a8_rot_in != rb->a8_rot_in || ra->a8_in_signs != rb->a8_in_signs) return;
        buf = std::make_unique<Device<char>>(bytes);
        const tqllm::A8Act act = tqllm::fitq::expert_a8_view(buf->p, cols, tokens);
        ra->m.fmt->act_a8(ra->m, x, tokens, cols, act, c.stream_);
        c.a8_src_ = x; c.a8_tokens_ = tokens; c.a8_cols_ = cols;
        c.a8_rot_in_ = ra->a8_rot_in; c.a8_in_signs_ = &ra->a8_in_signs; c.a8_act_ = act;
        set = true;
    }
    ~FnSharedA8() { if (set) { cp.a8_src_ = nullptr; cp.a8_in_signs_ = nullptr; cp.a8_act_ = {}; } }
};

struct FnGateA8 {
    std::unique_ptr<Device<char>> storage;
    tqllm::A8Act act{};

    FnGateA8(const tqllm::Mat & signs, const float * input, int tokens) {
        if (!signs.meta) return;
        storage = std::make_unique<Device<char>>(tqllm::fitq::expert_a8_bytes(signs.cols, tokens, false));
        act = tqllm::fitq::expert_a8_view(storage->p, signs.cols, tokens);
        tqllm::fitq::activate(signs, input, tokens, act, nullptr);
    }
};

// Keep the float FFN input through A8's BF16 rounding. The down product
// takes the existing FP16 SwiGLU image and resolves its signs in the same slot.
inline bool fn_moe_a8(const tqllm::Mat & g, const tqllm::Mat & u, const tqllm::Mat & d,
                      const float * input, const tqllm::fitq::ExpertRoutes & routes, int ff,
                      tqllm::A8Act shared, __nv_bfloat16 * ed, __nv_bfloat16 * eg = nullptr, __nv_bfloat16 * eu = nullptr,
                      __half * ax = nullptr) {
    if (g.type != tqllm::GGML_FITQ_EXPS) return false;
    if (u.type != g.type || d.type != g.type) throw std::logic_error("FITQ: mixed expert bank formats");
    static_assert(tqllm_cuda::kDedupCols == 8 && tqllm_cuda::kDedupStride == 18, "FITQ dedup layout must match moe_dedup_maps");
    ArenaMark mark;
    const size_t gate_bytes = shared.q ? 0 : tqllm::fitq::expert_a8_bytes(g.cols, routes.size(), true);
    const size_t down_bytes = tqllm::fitq::expert_a8_bytes(d.cols, routes.size(), false);
    const bool fused_decode = !eg && !routes.counts && ff > 0 && (ff % 128) == 0 && ff <= 1024;
    Device<char> a8(fused_decode ? (gate_bytes + down_bytes) : std::max(gate_bytes, down_bytes));
    const size_t ex_gu = tqllm::fitq::expert_extra_bytes(ff, g.cols, routes, true);
    const size_t ex_dn = tqllm::fitq::expert_extra_bytes(g.cols, d.cols, routes, false);
    Device<char> extra(std::max(ex_gu, ex_dn));
    if (fused_decode) {
        tqllm::fitq::expert_moe_a8_fused(g, u, d, ff, g.cols, input, routes, ed, nullptr,
                                         gate_bytes ? a8.p : nullptr, a8.p + gate_bytes, shared, extra.p);
        return true;
    }
    const size_t count = size_t(routes.size()) * ff;
    std::unique_ptr<Device<__nv_bfloat16>> own_g, own_u;
    std::unique_ptr<Device<__half>> own_ax;
    if (!eg) {
        own_g = std::make_unique<Device<__nv_bfloat16>>(count);
        own_u = std::make_unique<Device<__nv_bfloat16>>(count);
        own_ax = std::make_unique<Device<__half>>(count);
        eg = own_g->p;
        eu = own_u->p;
        ax = own_ax->p;
    }
    tqllm::fitq::expert_gateup_a8(g, u, ff, input, routes, {eg}, {eu}, true, nullptr, a8.p, shared, extra.p);
    if (routes.counts)
        tqllm_cuda::fn_swiglu_bf16_h_groups(eg, eu, ax, routes.counts, routes.assignments, routes.slot_count,
                                          routes.list_stride, ff, nullptr);
    else
        tqllm_cuda::fn_swiglu_bf16_h_slots(eg, eu, ax, routes.slots, routes.size(), ff, nullptr);
    tqllm::fitq::expert_down_a8(d, g.cols, ax, routes, {ed}, true, nullptr, a8.p, extra.p);
    return true;
}
