#include "ds41_cuda_impl.hpp"
#include "host_expert_tier.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace tqllm;

void require(bool ok, const char *why) {
    if (!ok) throw std::runtime_error(why);
}

class DisableHostTier {
    static constexpr const char *flag = "TQLLM_DS41_HOST_TIER_MIB";
    std::string previous;
    bool was_set = false;

    static int set(const char *value) {
#ifdef _WIN32
        return _putenv_s(flag, value ? value : "");
#else
        return value ? setenv(flag, value, 1) : unsetenv(flag);
#endif
    }

public:
    DisableHostTier() {
        if (const char *old = std::getenv(flag)) {
            previous = old;
            was_set = true;
        }
        require(set("0") == 0, "could not disable the DS41 tier for the loader reference");
    }
    ~DisableHostTier() { (void)set(was_set ? previous.c_str() : nullptr); }
    DisableHostTier(const DisableHostTier &) = delete;
    DisableHostTier &operator=(const DisableHostTier &) = delete;
};

std::vector<float> logits(Engine &engine) {
    std::vector<float> out(engine.vocab());
    ds41_check(cudaMemcpy(out.data(), engine.logits(), out.size() * sizeof(float), cudaMemcpyDeviceToHost), "reading fixture logits");
    return out;
}
}  // namespace

void test_cuda_expert_tier(const std::string &fixture_path) {
    using namespace tqllm;
    int device = 0, integrated = 0;
    ds41_check(cudaGetDevice(&device), "finding fixture CUDA device");
    ds41_check(cudaDeviceGetAttribute(&integrated, cudaDevAttrIntegrated, device), "checking fixture device memory");
    if (integrated) {
        std::puts("SKIP DS41 host-tier parity subcase: shared GPU memory");
        return;
    }

    const auto g = gguf_open(fixture_path);
    const auto cfg = ds41_parse_config(g);
    require(cfg.hidden != cfg.ff_exp && cfg.n_experts == 4 && cfg.n_experts_used == 2, "DS41 tier fixture geometry");
    const std::array<int, 6> packed_per_block{0, 3 * 52, 2 * 52 + 68, 2 * 52 + 68, 3 * 68, 3 * 68};
    const size_t blocks_per_plane = size_t(cfg.hidden) * cfg.ff_exp / 256;
    const size_t layer_bytes_sum = blocks_per_plane * std::accumulate(packed_per_block.begin(), packed_per_block.end(), 0);
    const size_t expert_budget = layer_bytes_sum * cfg.n_experts_used;
    const LayerRange range{0, uint32_t(cfg.n_layer)};
    auto loader = [&] {
        DisableHostTier disable;
        return make_ds41_engine(g, cfg, 192, range, {}, expert_budget, false);
    }();
    // Exactly three host slots in the singleton IQ1_S class: enough for a two-expert wave,
    // but too few to keep both of two disjoint waves.
    auto tiered = make_ds41_engine(g, cfg, 192, range, {}, expert_budget, false, 0, nullptr, true, 3 * layer_bytes_sum);
    auto &ref = static_cast<Ds41Cuda &>(*loader);
    auto &gpu = static_cast<Ds41Cuda &>(*tiered);
    auto &bank = *gpu.bank;
    auto *tier = bank.host_tier();
    constexpr int layer = 1;
    require(tier && !ref.bank->host_tier() && tier->classes() == 3 && tier->room(layer) == 3, "DS41 fixture tier class capacities");
    for (int l = 1; l < cfg.n_layer; ++l)
        require(tier->block_bytes(l) == blocks_per_plane * packed_per_block[l], "DS41 tier uses packed gate/up/down bytes");

    std::vector<uint32_t> prompt(136);
    for (size_t i = 0; i < prompt.size(); ++i) prompt[i] = uint32_t((i * 7 + i / 5 + 3) % cfg.vocab);
    require(ds41_prefill_window(*tiered) >= 128 && ds41_prefill_window(*loader) >= 128, "DS41 tier fixture needs layer-major prefill");
    loader->prefill_state(prompt, 0);
    tiered->prefill_state(prompt, 0);
    const uint32_t id = 6, pos = uint32_t(prompt.size());
    const auto want_id = loader->step(id, pos, true, nullptr);
    const auto want_logits = logits(*loader);
    const auto routed = ref.bank->resident_experts(layer);  // the bank has exactly top-k slots
    require(routed.size() == size_t(cfg.n_experts_used), "DS41 reference exposes the actual decode route");

    // Make every other layer a GPU hit for this token so the decode's only misses are the wave under test.
    for (int l = 1; l < cfg.n_layer; ++l)
        if (l != layer) bank.prepare_for_compute(l, ref.bank->resident_experts(l));
    const auto before_rebuild = bank.stats();
    bank.release_bank(layer);
    for (int e = 0; e < cfg.n_experts; ++e) tier->discard(layer, e);
    bank.prepare_for_compute(layer, routed);
    require(bank.stats().bank_drops == before_rebuild.bank_drops + 1 &&
                bank.stats().drops_budget == before_rebuild.drops_budget,
            "DS41 rebuild fits without evicting any other bank");

    std::vector<int> replacement;
    for (int e = 0; e < cfg.n_experts; ++e)
        if (!std::binary_search(routed.begin(), routed.end(), e)) replacement.push_back(e);
    const auto before_pressure = tier->index_stats();
    const auto before_demotes = tier->stats().demotes;
    bank.prepare_for_compute(layer, replacement);
    gpu.synchronize();  // waits for both the D2H victim and the H2D replacement copies on the miss stream
    const auto after_pressure = tier->index_stats();
    require(after_pressure.fences > before_pressure.fences && after_pressure.evictions > before_pressure.evictions,
            "DS41 reuses a full host class only after fencing earlier copies");
    require(tier->stats().demotes == before_demotes + 1, "DS41 demotes a routed expert through async slot eviction");

    int demoted = -1;
    for (int e : routed) if (tier->peek(layer, e) >= 0) demoted = e;
    require(demoted >= 0 && !bank.resident(layer, demoted), "a demoted expert has to be uploaded for the real decode route");
    // Repack only the other routed expert if needed. The demoted block is pinned by ensure, so its bytes
    // remain the device's D2H copy. There is no intervening user of this size class during the decode.
    const auto fence = [] { ds41_check(cudaDeviceSynchronize(), "draining fixture copies"); };
    tier->complete(tier->mark() + 1);
    tier->ensure(layer, routed, fence);
    tier->unpin_all();
    const auto before_decode = bank.stats();
    const auto tier_loads = tier->stats().loads;
    const auto got_id = tiered->step(id, pos, true, nullptr);
    const auto got_logits = logits(*tiered);
    require(bank.resident(layer, demoted) && bank.stats().misses - before_decode.misses == routed.size() &&
                bank.stats().miss_copies - before_decode.miss_copies == 6 * routed.size() && tier->stats().loads == tier_loads,
            "actual decode reloads the routed demoted expert by DMA with no GGUF reads");
    require(got_id == want_id && std::all_of(got_logits.begin(), got_logits.end(), [](float v) { return std::isfinite(v); }) &&
                std::memcmp(want_logits.data(), got_logits.data(), got_logits.size() * sizeof(float)) == 0,
            "DS41 tier and loader agree bitwise across the prefill-to-decode transition");
}
