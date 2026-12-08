#pragma once

#include "host_expert_tier.hpp"

#include <algorithm>
#include <charconv>
#include <cstddef>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace tqllm {

// The measured two-rank configuration (24 GiB per rank). The tier is opt-in: an unset or empty
// TQLLM_DS41_HOST_TIER_MIB keeps it off, and setting this cap was a net loss on two RTX 3090s.
inline constexpr size_t kDs41HostTierCap = size_t(48) << 30;

inline size_t ds41_host_tier_cap(const char *value) {
    if (!value || !*value) return 0;
    const std::string_view text(value);
    size_t mib = 0;
    const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), mib);
    if (error != std::errc{} || end != text.data() + text.size() || mib > (std::numeric_limits<size_t>::max() >> 20))
        throw std::invalid_argument("TQLLM_DS41_HOST_TIER_MIB must be a nonnegative MiB count");
    return mib << 20;
}

inline size_t ds41_host_tier_allowance(size_t ram, size_t available, int local_ranks, size_t cap) {
    // Keep room for GGUF pages, long prompts and other work. Divide the shared allowance before capping by
    // this rank's layers; different layer splits must not each claim the whole machine's allowance.
    const size_t reserve = ram / 2;
    available = std::min(ram, available);
    if (available <= reserve) return 0;
    return std::min(cap, available - reserve) / size_t(std::max(1, local_ranks));
}

inline size_t ds41_host_tier_bytes(size_t per_rank, const std::vector<size_t> &layer_bytes,
                                  const std::vector<int> &bank_slots, int experts) {
    const size_t layer_bytes_sum = std::accumulate(layer_bytes.begin(), layer_bytes.end(), size_t(0));
    if (!layer_bytes_sum) return 0;
    const size_t bytes = std::min(per_rank, layer_bytes_sum * size_t(experts));
    for (size_t l = 0; l < layer_bytes.size(); ++l) {
        if (!layer_bytes[l]) continue;
        const auto count = std::count(layer_bytes.begin(), layer_bytes.end(), layer_bytes[l]);
        if (host_tier_class_blocks(bytes, size_t(count), layer_bytes_sum) < bank_slots[l]) return 0;
    }
    return bytes;
}

}  // namespace tqllm
