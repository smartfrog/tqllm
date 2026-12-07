#pragma once

#include <algorithm>
#include <cstddef>

namespace tqllm {

inline constexpr size_t kDs41HostTierCap = size_t(48) << 30;

inline size_t ds41_host_tier_allowance(size_t ram, size_t available, int local_ranks, size_t cap) {
    // Keep room for GGUF pages, long prompts and other work. Divide the shared allowance before capping by
    // this rank's layers; different layer splits must not each claim the whole machine's allowance.
    const size_t reserve = ram / 2;
    available = std::min(ram, available);
    if (available <= reserve) return 0;
    return std::min(cap, available - reserve) / size_t(std::max(1, local_ranks));
}

inline size_t ds41_host_tier_bytes(size_t per_rank, size_t layer_bytes_sum, int bank_slots, int experts) {
    if (!layer_bytes_sum) return 0;
    // The tier distributes blocks within each size class in proportion to its layer count. Budget for at
    // least one full wave of bank misses in every class, including when a prefill fills the widest bank.
    if (per_rank / layer_bytes_sum < size_t(bank_slots)) return 0;
    return std::min(per_rank, layer_bytes_sum * size_t(experts));
}

}  // namespace tqllm
