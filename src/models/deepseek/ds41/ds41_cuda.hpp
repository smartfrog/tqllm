#pragma once

#include "ds41_config.hpp"
#include "layer_split.hpp"

#include <memory>

namespace tqllm {

struct Engine;
class TpComm;

std::vector<uint64_t> ds41_split_costs(const GgufFile &g, const Ds41Config &cfg, uint32_t context);
std::unique_ptr<Engine> make_ds41_engine(const GgufFile &g, Ds41Config cfg, uint32_t context,
                                        LayerRange range, std::shared_ptr<TpComm> comm = {},
                                        size_t expert_budget = 0, bool reference_quant = true,
                                        size_t keep_free = 0, size_t *planned_experts = nullptr, bool prompt_reuse = true);
// Planned layer-major prefill window (0 = disabled). Multi-GPU layer splits negotiate min across ranks after fit keeps a load.
int ds41_prefill_window(const Engine &engine);
void ds41_set_prefill_window(Engine &engine, int window);

}  // namespace tqllm
