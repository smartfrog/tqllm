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
    std::vector<FitqGateInput> inputs(config.layers);
    for (int l = 0; l < config.layers; ++l) {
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
    ArenaMark mark;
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
    const size_t gate_bytes = shared.q ? 0 : tqllm::fitq::expert_a8_bytes(g.cols, routes.size(), true);
    Device<char> a8(std::max(gate_bytes, tqllm::fitq::expert_a8_bytes(d.cols, routes.size(), false)));
    tqllm::fitq::expert_gateup_a8(g, u, ff, input, routes, {eg}, {eu}, true, nullptr, a8.p, shared);
    if (routes.counts)
        tqllm_cuda::fn_swiglu_bf16_h_groups(eg, eu, ax, routes.counts, routes.assignments, routes.slot_count,
                                          routes.list_stride, ff, nullptr);
    else
        tqllm_cuda::fn_swiglu_bf16_h_slots(eg, eu, ax, routes.slots, routes.size(), ff, nullptr);
    tqllm::fitq::expert_down_a8(d, g.cols, ax, routes, {ed}, true, nullptr, a8.p);
    return true;
}
