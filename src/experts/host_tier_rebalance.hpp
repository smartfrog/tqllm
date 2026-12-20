#pragma once
// Shared closed-loop cross-rank HostExpertTier RAM rebalancing protocol for single-node multi-GPU
// `--split layer` MoE engines (NemoChonk, DeepSeek-V4.1).
// Orchestrates lockstep miss gathering, donor detach -> barrier -> receiver attach -> barrier ->
// donor reclaim of any unpinned remainder (zero net host RAM growth).

#include "host_expert_tier.hpp"
#include "host_expert_tier_plan.hpp"
#include "host_tier_chunk_alloc.hpp"
#include "tp_comm.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace tqllm {

struct HostTierRebalanceState {
    int steps = 0;
    int cooldown = 0;
    uint64_t decode_disk_misses = 0;
};

template <class DetachBankFn, class AttachChunksFn, class ApplyPolicyFn, class AvailRamFn, class FreeVramFn>
inline void run_host_tier_rebalance(TpComm * tp, HostExpertTier * host_tier, HostTierChunkPool & chunk_pool,
                                    bool has_tier, int min_viable_chunks, int & target_chunks,
                                    HostTierRebalanceState & state, size_t reserve_bytes,
                                    size_t rebal_vram_keep, size_t vram_pt_spare, const char * engine_tag,
                                    const char * range_label,
                                    DetachBankFn && detach_from_bank,
                                    AttachChunksFn && attach_chunks,
                                    ApplyPolicyFn && apply_policy,
                                    AvailRamFn && avail_ram_bytes,
                                    FreeVramFn && free_vram_bytes) {
    if (!tp || tp->world() <= 1 || tp->local_ranks() != tp->world()) return;
    const int max_steps = std::max(4, tp->world() * 2);
    if (state.steps >= max_steps) return;
    // Skip post-rebalance requests to let donor & receiver caches warm up before measuring misses again,
    // preventing donor cold-start eviction spikes from triggering false reverse shifts.
    if (state.cooldown > 0) {
        --state.cooldown;
        state.decode_disk_misses = 0;
        return;
    }

    const size_t rebal_vram_floor = rebal_vram_keep + vram_pt_spare;
    // Sample available host RAM before the barrier so donor munmap cannot inflate the receiver's floor.
    const size_t pre_avail = avail_ram_bytes();
    HostTierRebalanceRank mine{};
    mine.attached = has_tier ? int32_t(host_tier->attached_chunks()) : 0;
    mine.max_chunks = has_tier ? int32_t(host_tier->chunks()) : 0;
    mine.min_viable = has_tier ? int32_t(min_viable_chunks) : 0;
    mine.decode_misses = state.decode_disk_misses;
    mine.chunk_bytes = has_tier ? uint64_t(host_tier->chunk_bytes()) : 0u;
    mine.vram_free = uint64_t(free_vram_bytes());
    mine.vram_keep = uint64_t(rebal_vram_keep);

    std::vector<HostTierRebalanceRank> all(size_t(tp->world()));
    tp->ctl_all_gather(&mine, all.data(), sizeof(mine));
    if (!tp->alive()) throw std::runtime_error(std::string(engine_tag) + ": layer split lost a peer rank");

    const std::vector<int> deltas =
        plan_host_tier_rebalance(all, host_tier_rebalance_max_shift(state.steps), 400u, uint64_t(vram_pt_spare));
    const bool any_shift = std::any_of(deltas.begin(), deltas.end(), [](int d) { return d != 0; });
    if (!any_shift) {
        // Decay steady-state miss counters once a large balanced window accumulates so later workload shifts
        // are not drowned out by unbounded historical counts.
        uint64_t tot_m = 0;
        for (const auto & r : all) {
            tot_m = (r.decode_misses > std::numeric_limits<uint64_t>::max() - tot_m)
                        ? std::numeric_limits<uint64_t>::max()
                        : (tot_m + r.decode_misses);
        }
        if (tot_m >= 2000u) state.decode_disk_misses >>= 1;
        return;
    }

    const int my_delta = deltas[size_t(tp->rank())];
    const size_t rebal_ram_floor = std::min(reserve_bytes, pre_avail);

    // Phase 1: donor rank detaches chunks and frees pinned RAM BEFORE receiver allocates.
    uint64_t freed_bytes = 0;
    int donor_before = 0;
    if (my_delta < 0) {
        donor_before = host_tier->attached_chunks();
        const size_t chunk_b = host_tier->chunk_bytes();
        detach_from_bank("during host-tier rebalance (donor)");
        int detached = 0;
        for (int k = host_tier->chunks() - 1; k >= 0 && detached < -my_delta; --k) {
            if (!host_tier->attached(k)) continue;
            chunk_pool.free(k, host_tier->detach(k));
            freed_bytes += uint64_t(chunk_b);
            ++detached;
        }
        const int attached = host_tier->attached_chunks();
        (void) apply_policy(attached, donor_before);
        target_chunks = host_tier->attached_chunks();
    }

    // Barrier 1: confirm exact bytes freed by donor before receiver pins them.
    std::vector<uint64_t> all_freed(size_t(tp->world()), 0);
    tp->ctl_all_gather(&freed_bytes, all_freed.data(), sizeof(freed_bytes));
    if (!tp->alive()) throw std::runtime_error(std::string(engine_tag) + ": layer split lost a peer rank");
    uint64_t total_freed = 0;
    for (uint64_t b : all_freed) total_freed += b;

    // Phase 2: receiver rank pins up to the freed byte budget (skip THP mid-serving to avoid compaction stalls).
    uint64_t pinned_bytes = 0;
    if (my_delta > 0 && total_freed >= host_tier->chunk_bytes()) {
        const int before = host_tier->attached_chunks();
        const size_t chunk_b = host_tier->chunk_bytes();
        const int can_add = std::min(my_delta, int(total_freed / chunk_b));
        if (can_add > 0 &&
            avail_ram_bytes() >= rebal_ram_floor + chunk_b &&
            free_vram_bytes() > rebal_vram_floor) {
            detach_from_bank("during host-tier rebalance (receiver)");
            const int added = attach_chunks(can_add, rebal_ram_floor, rebal_vram_floor);
            const int attached = host_tier->attached_chunks();
            const bool policy_ok = apply_policy(attached, before);
            pinned_bytes = policy_ok ? (uint64_t(added) * uint64_t(chunk_b)) : 0u;
            if (policy_ok && added > 0) {
                constexpr double kBytesPerGiB = 1024.0 * 1024.0 * 1024.0;
                std::fprintf(stderr,
                             "%s: %s, host-tier rebalance receiver %d -> %d chunks (+%.2f GiB; misses=%llu)\n",
                             engine_tag, range_label, before, attached,
                             double(pinned_bytes) / kBytesPerGiB,
                             static_cast<unsigned long long>(mine.decode_misses));
            }
            target_chunks = std::max(target_chunks, host_tier->attached_chunks());
        }
    }

    // Barrier 2: report exact bytes pinned by receiver so donor reclaims any unpinned remainder (zero net loss).
    std::vector<uint64_t> all_pinned(size_t(tp->world()), 0);
    tp->ctl_all_gather(&pinned_bytes, all_pinned.data(), sizeof(pinned_bytes));
    if (!tp->alive()) throw std::runtime_error(std::string(engine_tag) + ": layer split lost a peer rank");
    uint64_t total_pinned = 0;
    for (uint64_t b : all_pinned) total_pinned += b;

    if (my_delta < 0 && freed_bytes > 0) {
        const size_t chunk_b = host_tier->chunk_bytes();
        const uint64_t unpinned = freed_bytes > total_pinned ? (freed_bytes - total_pinned) : 0u;
        const int reclaim = int(unpinned / chunk_b);
        if (reclaim > 0 && avail_ram_bytes() >= rebal_ram_floor + chunk_b) {
            const int cur_before = host_tier->attached_chunks();
            detach_from_bank("during host-tier rebalance (donor reclaim)");
            (void) attach_chunks(reclaim, rebal_ram_floor, /*vram_floor=*/0);
            const int attached = host_tier->attached_chunks();
            (void) apply_policy(attached, cur_before);
            target_chunks = host_tier->attached_chunks();
        }
        const int final_attached = host_tier->attached_chunks();
        if (final_attached < donor_before) {
            constexpr double kBytesPerGiB = 1024.0 * 1024.0 * 1024.0;
            std::fprintf(stderr,
                         "%s: %s, host-tier rebalance donor %d -> %d chunks (-%.2f GiB; misses=%llu)\n",
                         engine_tag, range_label, donor_before, final_attached,
                         double(size_t(donor_before - final_attached) * chunk_b) / kBytesPerGiB,
                         static_cast<unsigned long long>(mine.decode_misses));
        }
    }

    // Lockstep across all ranks so the step counter, cooldown, and miss window stay identical cluster-wide.
    state.decode_disk_misses = 0;
    if (total_pinned > 0) ++state.steps;
    state.cooldown = 2;
}

}  // namespace tqllm
