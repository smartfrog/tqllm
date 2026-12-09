#pragma once

#include "fitq.hpp"
#include "packed_experts.hpp"

#include <span>

namespace tqllm {

// Validate the owned copy that will feed the cache, before installing its
// prepacked source. Internally repacked slots already went through load().
inline void validate_fitq_pack(const PackedExperts & pack, std::span<const char> snapshot, uint64_t start,
                               int hidden, int ff, const MixedExpertCache::Source & source) {
    constexpr const char * names[] = {"gate", "up", "down"};
    for (int l = pack.lo; l < std::min(pack.hi, pack.layers); ++l) {
        const auto expected = source(l, 0);
        size_t projection_offset = 0;
        for (int p = 0; p < 3; ++p) {
            const auto & sizes = pack.sizes[l];
            const auto stride = sizes[2 * p];
            if (expected[p].type == GGML_FITQ_EXPS) {
                const auto where = "FITQ pack layer " + std::to_string(l);
                const int rows = p == 2 ? hidden : ff, cols = p == 2 ? ff : hidden;
                const auto * format = expert_weight_format(expected[p].type);
                size_t slot = 0;
                packed_detail::need(format && format->expert_slot_layout(expected[p].type, rows, cols, expected[p].bytes.size, slot),
                                    where + " " + names[p] + ": invalid checkpoint type/slot_bytes");
                packed_detail::need(stride == slot && !sizes[2 * p + 1] && projection_offset % 64 == 0 && pack.block[l] % 64 == 0,
                                    where + " " + names[p] + ": invalid projection stride/alignment");
                const uint64_t base = pack.base[l] - start;
                packed_detail::need(base <= snapshot.size() && pack.block[l] <= (snapshot.size() - base) / pack.experts,
                                    where + ": layer outside copied pack");
                for (int e = 0; e < pack.experts; ++e) {
                    const size_t offset = base + size_t(e) * pack.block[l] + projection_offset;
                    try {
                        fitq::validate_expert_slot(snapshot.data() + offset, slot, rows, cols);
                    } catch (const std::runtime_error & err) {
                        throw std::runtime_error(where + " expert " + std::to_string(e) + " " + names[p] + ": " + err.what());
                    }
                }
            }
            projection_offset += stride + sizes[2 * p + 1];
        }
    }
}

} // namespace tqllm
