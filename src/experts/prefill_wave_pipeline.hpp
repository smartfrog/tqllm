#pragma once
// Shared 3-stage async NVMe -> RAM/Pinned Staging -> PCIe Transient Scratch (ping-pong grp 0/1) -> GPU MoE
// prefill wave pipeline used by both NemoChonk and DeepSeek-V4.1.
#include "host_tier_chunk_alloc.hpp"
#include "tq3_expert_cache.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace tqllm {

struct ExtPinGuard {
    MixedExpertCache * cache = nullptr;
    int layer = -1;
    std::vector<int> ext_blocks;

    ~ExtPinGuard() {
        if (cache && !ext_blocks.empty()) {
            try { cache->unpin_host_tier_ext(layer, ext_blocks); } catch (...) {}
        }
    }
    void unpin_now() {
        if (cache && !ext_blocks.empty()) {
            cache->unpin_host_tier_ext(layer, ext_blocks);
            ext_blocks.clear();
        }
    }
};

struct ReadIntoGuard {
    MixedExpertCache * cache = nullptr;
    HostExpertTier::ReadIntoJob job;

    ~ReadIntoGuard() noexcept {
        if (cache && job.active) cache->abort_host_tier_read_into(job);
    }
};

// Minimum host RAM required to pin double-buffered NVMe staging of `buf_bytes` per buffer
// without encroaching on `reserve_bytes`. Scales the safety cushion with the smaller of one
// staging buffer (`buf_bytes`) and `reserve_bytes / 16` so tight-RAM hosts with a multi-GiB
// reserve do not needlessly reject smaller fallback rings (e.g. `scr_half`).
inline size_t nvme_stage_ring_min_avail_ram(size_t buf_bytes, size_t reserve_bytes) noexcept {
    const size_t slack = reserve_bytes > 0 ? std::min(buf_bytes, reserve_bytes / 16u) : (buf_bytes / 2u);
    return reserve_bytes + 2u * buf_bytes + slack;
}

// Double-buffered pinned host NVMe staging ring. May either borrow caller-owned buffers/events
// (e.g. NemoChonk's sw_cache) or allocate/own its own mmap+cudaHostRegister buffers (e.g. DS41).
struct NvmeStageRing {
    std::array<char *, 2> stage{nullptr, nullptr};
    std::array<cudaEvent_t, 2> h2d_ev{nullptr, nullptr};
    std::array<bool, 2> h2d_pending{false, false};
    size_t slot_stride = 0;
    int wave_cap = 0;
    bool ready = false;

    void bind_borrowed(std::array<char *, 2> bufs, std::array<cudaEvent_t, 2> evs,
                       size_t stride, int cap) noexcept {
        release_owned();
        stage = bufs;
        h2d_ev = evs;
        h2d_pending = {false, false};
        slot_stride = stride;
        wave_cap = cap;
        ready = (stage[0] != nullptr && stage[1] != nullptr && h2d_ev[0] != nullptr && h2d_ev[1] != nullptr &&
                 stride > 0 && cap > 0);
        owns_buffers_ = false;
    }

    // Allocate or reuse owned double-buffered pinned host staging for `cap` experts of size `stride` bytes.
    // Returns true when ready (returns false cleanly without throwing if host RAM / pinning cannot satisfy).
    bool ensure_owned(int cap, size_t stride, size_t reserve_bytes) noexcept {
        if (cap <= 0 || stride == 0) {
            release_owned();
            return false;
        }
        const size_t aligned_stride = (stride + 4095u) & ~size_t(4095u);
        if (owns_buffers_ && ready && wave_cap == cap && slot_stride == aligned_stride) return true;
        release_owned();
        const size_t buf_bytes = size_t(cap) * aligned_stride;
        try {
            if (host_available_ram_bytes() < nvme_stage_ring_min_avail_ram(buf_bytes, reserve_bytes)) return false;
        } catch (...) {
            return false;
        }
        for (int b = 0; b < 2; ++b) {
            if (cudaEventCreateWithFlags(&h2d_ev[size_t(b)], cudaEventDisableTiming) != cudaSuccess) {
                (void) cudaGetLastError();
                release_owned();
                return false;
            }
            size_t mapped_b = 0;
            void * p = host_tier_mmap_chunk(buf_bytes, /*align_2m=*/false, mapped_b);
            if (p && mapped_b > 0) {
                if (cudaHostRegister(p, mapped_b, cudaHostRegisterPortable) == cudaSuccess) {
                    stage[size_t(b)] = static_cast<char *>(p);
                    owned_mmap_bytes_[size_t(b)] = mapped_b;
                    continue;
                }
                (void) cudaGetLastError();
                host_tier_munmap_chunk(p, mapped_b);
            }
            char * m = nullptr;
            if (cudaMallocHost(reinterpret_cast<void **>(&m), buf_bytes) != cudaSuccess) {
                (void) cudaGetLastError();
                release_owned();
                return false;
            }
            stage[size_t(b)] = m;
            owned_mmap_bytes_[size_t(b)] = 0;
        }
        slot_stride = aligned_stride;
        wave_cap = cap;
        h2d_pending = {false, false};
        owns_buffers_ = true;
        ready = true;
        return true;
    }

    void sync_all_noexcept() noexcept {
        for (int b = 0; b < 2; ++b) {
            if (h2d_pending[size_t(b)] && h2d_ev[size_t(b)]) {
                (void) cudaEventSynchronize(h2d_ev[size_t(b)]);
                (void) cudaGetLastError();
                h2d_pending[size_t(b)] = false;
            }
        }
    }

    void sync_slot(int slot, const char * err_prefix) {
        if (h2d_pending[size_t(slot)] && h2d_ev[size_t(slot)]) {
            const cudaError_t err = cudaEventSynchronize(h2d_ev[size_t(slot)]);
            if (err != cudaSuccess) {
                throw std::runtime_error(std::string(err_prefix) + ": waiting for prior NVMe staging H2D: " +
                                         cudaGetErrorString(err));
            }
            h2d_pending[size_t(slot)] = false;
        }
    }

    void record_h2d(int slot, cudaStream_t stream, const char * err_prefix) {
        const cudaError_t err = cudaEventRecord(h2d_ev[size_t(slot)], stream);
        if (err != cudaSuccess) {
            throw std::runtime_error(std::string(err_prefix) + ": recording NVMe staging H2D event: " +
                                     cudaGetErrorString(err));
        }
        h2d_pending[size_t(slot)] = true;
    }

    void release_owned() noexcept {
        sync_all_noexcept();
        if (owns_buffers_) {
            for (int b = 0; b < 2; ++b) {
                if (stage[size_t(b)]) {
                    if (owned_mmap_bytes_[size_t(b)] > 0) {
                        (void) cudaHostUnregister(stage[size_t(b)]);
                        (void) cudaGetLastError();
                        host_tier_munmap_chunk(stage[size_t(b)], owned_mmap_bytes_[size_t(b)]);
                        owned_mmap_bytes_[size_t(b)] = 0;
                    } else {
                        (void) cudaFreeHost(stage[size_t(b)]);
                        (void) cudaGetLastError();
                    }
                    stage[size_t(b)] = nullptr;
                }
                if (h2d_ev[size_t(b)]) {
                    (void) cudaEventDestroy(h2d_ev[size_t(b)]);
                    (void) cudaGetLastError();
                    h2d_ev[size_t(b)] = nullptr;
                }
            }
        }
        stage = {nullptr, nullptr};
        h2d_ev = {nullptr, nullptr};
        h2d_pending = {false, false};
        slot_stride = 0;
        wave_cap = 0;
        ready = false;
        owns_buffers_ = false;
    }

    ~NvmeStageRing() noexcept {
        if (owns_buffers_) release_owned();
        else sync_all_noexcept();
    }

    NvmeStageRing() = default;
    NvmeStageRing(const NvmeStageRing &) = delete;
    NvmeStageRing & operator=(const NvmeStageRing &) = delete;

private:
    std::array<size_t, 2> owned_mmap_bytes_{0, 0};
    bool owns_buffers_ = false;
};

// Optional pre-fetched NVMe waves already in-flight or completed in ring.stage[0..1] (NemoChonk Pass-A overlap).
struct PrefillPreWaves {
    std::array<bool, 2> valid{false, false};
    std::array<bool, 2> done{false, false};
    std::array<std::vector<int>, 2> keep_ids;
    std::array<std::vector<size_t>, 2> keep_pos;
    std::array<const std::vector<const char *> *, 2> done_ptrs{nullptr, nullptr};
    std::array<const std::vector<uint8_t> *, 2> done_rm{nullptr, nullptr};
};

struct PrefillWaveStats {
    double nvme_wait_ms = 0.0;
    double nvme_gpu_ms = 0.0;
    double ram_gpu_ms = 0.0;
};

// Execute 3-stage async NVMe (ReadPool -> ring.stage[0..1]) || PCIe H2D (stage_transient_scratch grp 0/1) ||
// GPU compute (run_lot) across RAM-resident (`scr_cold_ids`) and NVMe-missing (`nvme_cold_ids`) cold experts.
// - `on_after_first_nvme_launch()` runs immediately after NVMe Wave 0 is submitted (e.g. VRAM resident lot).
// - `run_lot(batch, ids, slots, is_nvme, wait_fn)` executes one staged GPU transient-scratch batch.
// - `on_between_waves(nvme_busy)` runs after each GPU wave (e.g. cancellation checks, warm-RAM interleave).
// - `on_nvme_waves_drained()` runs once the last NVMe wave has been consumed and ReadPool is idle.
template <class OnResFn, class RunLotFn, class BetweenFn, class OnNvmeDoneFn>
void run_prefill_wave_pipeline(MixedExpertCache & bank, int layer, int scr_slots, cudaStream_t h2d_stream,
                               NvmeStageRing & ring, ReadIntoGuard & read_guard,
                               const std::vector<int> & scr_cold_ids,
                               const std::vector<const char *> & scr_cold_ptrs,
                               const std::vector<int> & nvme_cold_ids,
                               int * cold_evict_budget,
                               const std::vector<uint8_t> * admit_mask,
                               PrefillPreWaves * pre_waves,
                               OnResFn && on_after_first_nvme_launch,
                               RunLotFn && run_lot,
                               BetweenFn && on_between_waves,
                               OnNvmeDoneFn && on_nvme_waves_drained,
                               PrefillWaveStats * stats = nullptr,
                               const char * err_prefix = "tqllm") {
    using Clock = std::chrono::steady_clock;
    auto ms_since = [](Clock::time_point a) {
        return std::chrono::duration<double, std::milli>(Clock::now() - a).count();
    };

    const int scr_half = scr_slots / 2;
    if (scr_half <= 0) {
        on_after_first_nvme_launch();
        return;
    }

    const size_t n_scr_waves = (scr_cold_ids.size() + size_t(scr_half) - 1u) / size_t(scr_half);
    const size_t nvme_batch = size_t(std::max(scr_half, ring.wave_cap));

    struct NvmeWaveSpec {
        size_t beg = 0, cnt = 0;
        int slot = 0;
        bool is_pre = false;
        bool pre_done = false;
    };
    std::vector<NvmeWaveSpec> nvme_waves;
    nvme_waves.reserve((nvme_cold_ids.size() + nvme_batch - 1u) / nvme_batch + 2u);
    if (pre_waves) {
        for (int sl = 0; sl < 2; ++sl) {
            if (pre_waves->valid[size_t(sl)] && pre_waves->done[size_t(sl)]) {
                nvme_waves.push_back({0u, pre_waves->keep_ids[size_t(sl)].size(), sl, true, true});
            }
        }
        for (int sl = 0; sl < 2; ++sl) {
            if (pre_waves->valid[size_t(sl)] && !pre_waves->done[size_t(sl)]) {
                nvme_waves.push_back({0u, pre_waves->keep_ids[size_t(sl)].size(), sl, true, false});
            }
        }
    }
    int next_slot = nvme_waves.empty() ? 0 : (nvme_waves.back().slot ^ 1);
    size_t off = 0;
    // Prime Wave 0 with `scr_half` ONLY when there are no RAM-resident `scr_cold_ids` to keep the GPU busy
    // while a full Wave 0 reads from NVMe. Otherwise balance all NVMe waves evenly so NVMe saturates at full
    // queue depth immediately and never ends with a 1..2 expert straggler wave.
    if (nvme_waves.empty() && scr_cold_ids.empty() && nvme_cold_ids.size() > size_t(scr_half) &&
        size_t(scr_half) < nvme_batch) {
        const size_t w0 = size_t(scr_half);
        nvme_waves.push_back({0u, w0, next_slot, false, false});
        next_slot ^= 1;
        off = w0;
    }
    const size_t rem_nvme = nvme_cold_ids.size() - off;
    if (rem_nvme > 0) {
        const size_t n_w = (rem_nvme + nvme_batch - 1u) / nvme_batch;
        const size_t q = rem_nvme / n_w;
        const size_t r = rem_nvme % n_w;
        for (size_t wi = 0; wi < n_w; ++wi) {
            const size_t cnt = q + (wi < r ? 1u : 0u);
            nvme_waves.push_back({off, cnt, next_slot, false, false});
            next_slot ^= 1;
            off += cnt;
        }
    }
    const size_t n_nvme_waves = nvme_waves.size();

    auto launch_nvme_wave = [&](size_t nwi) {
        const auto & ws = nvme_waves[nwi];
        const int slot = ws.slot;
        ring.sync_slot(slot, err_prefix);
        std::vector<int> we(nvme_cold_ids.begin() + ptrdiff_t(ws.beg),
                            nvme_cold_ids.begin() + ptrdiff_t(ws.beg + ws.cnt));
        bank.begin_host_tier_read_into(layer, we, ring.stage[size_t(slot)], ring.slot_stride,
                                       /*admit_free=*/true, read_guard.job,
                                       cold_evict_budget, admit_mask);
    };

    size_t launched_upto = 0;
    while (launched_upto < n_nvme_waves && nvme_waves[launched_upto].is_pre) ++launched_upto;
    if (!read_guard.job.active && launched_upto < n_nvme_waves) {
        const int sl = nvme_waves[launched_upto].slot;
        const bool sl_occupied = pre_waves && pre_waves->valid[size_t(sl)];
        if (!sl_occupied) {
            launch_nvme_wave(launched_upto);
            ++launched_upto;
        }
    }

    on_after_first_nvme_launch();

    struct ReadyNvmeBuf {
        int slot = -1;
        std::vector<int> ids;
        std::vector<const char *> ptrs;
        std::vector<uint8_t> row_major;
        ExtPinGuard pin_guard;
        size_t next_off = 0;
        bool active() const noexcept { return next_off < ids.size(); }
    } ready_nvme;

    struct StagedWave {
        MixedExpertCache::TransientScratchBatch batch{};
        std::vector<int> ids;
        std::vector<int> slots;
        bool is_nvme = false;
    };
    size_t scr_wi = 0, nvme_wi = 0;
    bool drained_notified = false;

    auto maybe_launch_next_nvme = [&]() {
        if (read_guard.job.active || launched_upto >= n_nvme_waves) return;
        const int sl = nvme_waves[launched_upto].slot;
        if (ready_nvme.active() && ready_nvme.slot == sl) return;
        for (size_t k = nvme_wi; k < launched_upto; ++k) {
            if (nvme_waves[k].slot == sl) return;
        }
        launch_nvme_wave(launched_upto);
        ++launched_upto;
    };

    auto adopt_pre_wave = [&](int slot, const std::vector<const char *> & src_ptrs,
                              const std::vector<uint8_t> & src_rm) {
        ready_nvme.ids = std::move(pre_waves->keep_ids[size_t(slot)]);
        const auto & keep_pos = pre_waves->keep_pos[size_t(slot)];
        ready_nvme.ptrs.resize(keep_pos.size());
        ready_nvme.row_major.assign(keep_pos.size(), 0u);
        for (size_t i = 0; i < keep_pos.size(); ++i) {
            const size_t pos_i = keep_pos[i];
            ready_nvme.ptrs[i] = src_ptrs[pos_i];
            if (pos_i < src_rm.size()) ready_nvme.row_major[i] = src_rm[pos_i];
        }
        pre_waves->keep_pos[size_t(slot)].clear();
    };

    auto drain_ready_nvme_slice = [&](int grp, StagedWave & out) {
        const size_t cnt = std::min(size_t(scr_half), ready_nvme.ids.size() - ready_nvme.next_off);
        out.ids.assign(ready_nvme.ids.begin() + ptrdiff_t(ready_nvme.next_off),
                       ready_nvme.ids.begin() + ptrdiff_t(ready_nvme.next_off + cnt));
        std::vector<const char *> wp(ready_nvme.ptrs.begin() + ptrdiff_t(ready_nvme.next_off),
                                     ready_nvme.ptrs.begin() + ptrdiff_t(ready_nvme.next_off + cnt));
        const uint8_t * rm_p = (ready_nvme.row_major.size() >= ready_nvme.next_off + cnt)
                                   ? (ready_nvme.row_major.data() + ready_nvme.next_off)
                                   : nullptr;
        out.batch = bank.stage_transient_scratch(layer, out.ids, wp, grp, rm_p);
        ready_nvme.next_off += cnt;
        if (ready_nvme.next_off >= ready_nvme.ids.size()) {
            ready_nvme.pin_guard.unpin_now();
            const int done_slot = ready_nvme.slot;
            ring.record_h2d(done_slot, h2d_stream, err_prefix);
            ready_nvme.slot = -1;
            ready_nvme.ids.clear();
            ready_nvme.ptrs.clear();
            ready_nvme.row_major.clear();
            ready_nvme.next_off = 0;
        }
        out.is_nvme = true;
        out.slots.resize(cnt);
        for (size_t i = 0; i < cnt; ++i) out.slots[i] = out.batch.slot_base + int(i);
    };

    auto stage_next_wave = [&](int grp, StagedWave & out) -> bool {
        if (ready_nvme.active()) {
            drain_ready_nvme_slice(grp, out);
            return true;
        }
        maybe_launch_next_nvme();
        if (scr_wi >= n_scr_waves && nvme_wi >= n_nvme_waves) return false;
        const bool cur_nvme_ready =
            (nvme_wi < n_nvme_waves) &&
            ((nvme_waves[nvme_wi].is_pre && nvme_waves[nvme_wi].pre_done) ||
             (read_guard.job.active && bank.host_tier_read_into_done(read_guard.job)));
        const bool take_nvme = (nvme_wi < n_nvme_waves) && (scr_wi >= n_scr_waves || cur_nvme_ready);
        if (take_nvme) {
            const size_t cur_nwi = nvme_wi++;
            const auto & ws = nvme_waves[cur_nwi];
            const int slot = ws.slot;

            ready_nvme.slot = slot;
            ready_nvme.next_off = 0;
            if (ws.is_pre && ws.pre_done) {
                adopt_pre_wave(slot, *pre_waves->done_ptrs[size_t(slot)], *pre_waves->done_rm[size_t(slot)]);
            } else {
                if (!ws.is_pre && cur_nwi >= launched_upto) {
                    launch_nvme_wave(cur_nwi);
                    launched_upto = cur_nwi + 1;
                }
                const auto t0 = stats ? Clock::now() : Clock::time_point{};
                bank.finish_host_tier_read_into(read_guard.job);
                if (stats) stats->nvme_wait_ms += ms_since(t0);

                ready_nvme.pin_guard.cache = &bank;
                ready_nvme.pin_guard.layer = layer;
                ready_nvme.pin_guard.ext_blocks = std::move(read_guard.job.ext_blocks);
                if (ws.is_pre) {
                    adopt_pre_wave(slot, read_guard.job.ptrs, read_guard.job.ptr_row_major);
                } else {
                    ready_nvme.ids.assign(nvme_cold_ids.begin() + ptrdiff_t(ws.beg),
                                          nvme_cold_ids.begin() + ptrdiff_t(ws.beg + ws.cnt));
                    ready_nvme.ptrs = std::move(read_guard.job.ptrs);
                    ready_nvme.row_major = std::move(read_guard.job.ptr_row_major);
                }
            }
            maybe_launch_next_nvme();
            if (nvme_wi >= n_nvme_waves && !read_guard.job.active && !drained_notified) {
                drained_notified = true;
                on_nvme_waves_drained();
            }
            drain_ready_nvme_slice(grp, out);
            return true;
        }
        const size_t cur_swi = scr_wi++;
        const size_t beg = cur_swi * size_t(scr_half);
        const size_t cnt = std::min(size_t(scr_half), scr_cold_ids.size() - beg);
        out.ids.assign(scr_cold_ids.begin() + ptrdiff_t(beg),
                       scr_cold_ids.begin() + ptrdiff_t(beg + cnt));
        std::vector<const char *> wp(scr_cold_ptrs.begin() + ptrdiff_t(beg),
                                     scr_cold_ptrs.begin() + ptrdiff_t(beg + cnt));
        out.batch = bank.stage_transient_scratch(layer, out.ids, wp, grp);
        out.is_nvme = false;
        out.slots.resize(cnt);
        for (size_t i = 0; i < cnt; ++i) out.slots[i] = out.batch.slot_base + int(i);
        return true;
    };

    StagedWave cur{};
    bool have_cur = stage_next_wave(0, cur);
    while (have_cur) {
        StagedWave next{};
        const bool have_next = stage_next_wave(cur.batch.group ^ 1, next);
        const auto t0 = stats ? Clock::now() : Clock::time_point{};
        run_lot(cur.batch, cur.ids, cur.slots, cur.is_nvme,
                [&]() { bank.wait_transient_scratch(cur.batch.group); });
        bank.release_transient_scratch(cur.batch.group);
        if (stats) {
            const double dt = ms_since(t0);
            if (cur.is_nvme) stats->nvme_gpu_ms += dt;
            else stats->ram_gpu_ms += dt;
        }
        const bool nvme_busy = read_guard.job.active && !bank.host_tier_read_into_done(read_guard.job);
        on_between_waves(nvme_busy);
        cur = std::move(next);
        have_cur = have_next;
    }
}

}  // namespace tqllm
