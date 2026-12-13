#pragma once

#include "ds41_config.hpp"
#include "layer_split.hpp"

#include <memory>

namespace tqllm {

struct Engine;
class TpComm;

std::vector<uint64_t> ds41_split_costs(const GgufFile &g, const Ds41Config &cfg, uint32_t context,
                                       uint64_t total_free_budget = 0, bool reference_quant = true);
// Total device bytes needed by the target DS41 model to hold 100% of routed experts + KV + output.weight in VRAM.
uint64_t ds41_target_full_vram_bytes(const GgufFile &g, const Ds41Config &cfg, uint32_t context,
                                     bool reference_quant = true);
std::unique_ptr<Engine> make_ds41_engine(const GgufFile &g, Ds41Config cfg, uint32_t context,
                                        LayerRange range, std::shared_ptr<TpComm> comm = {},
                                        size_t expert_budget = 0, bool reference_quant = true,
                                        size_t keep_free = 0, size_t *planned_experts = nullptr, bool prompt_reuse = true,
                                        size_t host_avail = 0, const std::string &draft_model = "",
                                        bool dspark_cpu_experts = false);
// Planned layer-major prefill window (0 = disabled). Multi-GPU layer splits negotiate min across ranks after fit keeps a load.
int ds41_prefill_window(const Engine &engine);
void ds41_set_prefill_window(Engine &engine, int window);
// True when any local banked MoE layer has fewer VRAM slots than n_experts; used to resolve DSpark auto conf across ranks.
bool ds41_has_partial_experts(const Engine &engine);
void ds41_sync_dspark_conf(Engine &engine, bool cluster_any_partial);
// Attach/fit elastic pinned host expert tier chunks after --fit settles (avoids pinning host RAM during OOM retries).
void ds41_fit_host_tier(Engine &engine);
// Tests: every layer-major prefill lends all banks (built ones through the ledger) as if memory were short, computing
// borrowed layers on temporary banks of `temp_slots` (0: the default size); and the capacity of a layer's bank (0: none).
void ds41_force_prefill_borrow(Engine &engine, bool on, int temp_slots = 0);
int ds41_bank_capacity(const Engine &engine, int layer);

}  // namespace tqllm
