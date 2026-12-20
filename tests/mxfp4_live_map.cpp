#include "host_expert_tier.hpp"
#include "mxfp4_live_map.hpp"
#include "os_file.hpp"

#include <atomic>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using namespace tqllm;

namespace {

void require(bool ok, const char * what) {
    if (!ok) throw std::runtime_error(std::string("mxfp4_live_map FAIL: ") + what);
}

uint32_t rng_state = 0x9E3779B9u;
uint32_t next_u32() noexcept {
    rng_state = rng_state * 1664525u + 1013904223u;
    return rng_state;
}

// Build a raw MXFP4 down matrix [rows=hidden, cols=ff] where columns with `live[c] == 0` have
// exact +/-0.0 (50/50 0x0 and 0x8) across every row (with arbitrary non-zero E8M0 scales).
std::vector<uint8_t> make_raw_mxfp4_down(int rows, int cols, const std::vector<uint8_t> & live,
                                         int single_live_row = -1) {
    const int groups = cols / 32;
    std::vector<uint8_t> raw(size_t(rows) * size_t(groups) * 17u, 0u);
    for (int r = 0; r < rows; ++r) {
        for (int g = 0; g < groups; ++g) {
            uint8_t * blk = raw.data() + (size_t(r) * size_t(groups) + size_t(g)) * 17u;
            blk[0] = uint8_t(120u + ((r + g) & 15));  // arbitrary non-zero E8M0 scale
            for (int j = 0; j < 16; ++j) {
                const int c_lo = g * 32 + j;
                const int c_hi = g * 32 + j + 16;
                auto make_nib = [&](int c) -> uint8_t {
                    if (!live[size_t(c)]) {
                        // Mix +0.0 (0x0) and -0.0 (0x8) across rows and columns.
                        return ((r + c) & 1) ? 0x8u : 0x0u;
                    }
                    if (single_live_row >= 0 && r != single_live_row) {
                        return ((r + c) & 1) ? 0x8u : 0x0u;
                    }
                    const uint8_t mag = uint8_t(1u + (next_u32() % 7u));
                    const uint8_t sgn = uint8_t((next_u32() & 1u) << 3);
                    return uint8_t(sgn | mag);
                };
                blk[1 + j] = uint8_t(make_nib(c_lo) | (make_nib(c_hi) << 4));
            }
        }
    }
    return raw;
}

void test_scan_down_live_mask() {
    constexpr int R = 128, C = 256, G = C / 32;

    // 1) All dead (+0.0 / -0.0 mix) -> f_live == 0.
    {
        std::vector<uint8_t> live(C, 0u);
        const auto raw = make_raw_mxfp4_down(R, C, live);
        uint32_t mask[G] = {};
        uint16_t grp_beg[G + 1] = {};
        const uint16_t fl = mxfp4_scan_down_live_mask(raw.data(), R, C, mask, grp_beg);
        require(fl == 0 && grp_beg[G] == 0, "all +/-0.0 columns yield f_live == 0");
        for (int g = 0; g < G; ++g) require(mask[g] == 0u && grp_beg[g] == 0u, "all-dead mask & grp_beg zero");
    }

    // 2) All live -> f_live == C.
    {
        std::vector<uint8_t> live(C, 1u);
        const auto raw = make_raw_mxfp4_down(R, C, live);
        uint32_t mask[G] = {};
        uint16_t grp_beg[G + 1] = {};
        const uint16_t fl = mxfp4_scan_down_live_mask(raw.data(), R, C, mask, grp_beg);
        require(fl == C && grp_beg[G] == C, "all-live matrix yields f_live == C");
        for (int g = 0; g < G; ++g) require(mask[g] == 0xFFFFFFFFu && grp_beg[g] == uint16_t(g * 32), "all-live mask exact");
    }

    // 3) Sparse pattern including boundary rows (row 0 only, row R-1 only, low-nibble-only, high-nibble-only).
    {
        std::vector<uint8_t> live(C, 0u);
        for (int c : {0, 1, 15, 16, 17, 31, 32, 47, 63, 100, 128, 223, 240, 255}) live[size_t(c)] = 1u;
        auto raw = make_raw_mxfp4_down(R, C, live, /*single_live_row=*/0);
        // Move column 255's sole non-zero nibble from row 0 to last row R-1.
        raw[size_t(G - 1) * 17u + 16u] = 0x80u;  // row 0: c=239 (+0), c=255 (-0)
        raw[(size_t(R - 1) * size_t(G) + size_t(G - 1)) * 17u + 16u] = 0x90u;  // row R-1: c=255 = -0.5 (0x9)
        uint32_t mask[G] = {};
        uint16_t grp_beg[G + 1] = {};
        const uint16_t fl = mxfp4_scan_down_live_mask(raw.data(), R, C, mask, grp_beg);
        require(fl == 14u && grp_beg[G] == 14u, "sparse boundary scan detects exact 14 live columns");
        uint16_t running = 0;
        for (int g = 0; g < G; ++g) {
            require(grp_beg[g] == running, "grp_beg prefix sum matches");
            for (int c = 0; c < 32; ++c) {
                const bool got = ((mask[g] >> c) & 1u) != 0u;
                const bool exp = live[size_t(g * 32 + c)] != 0u;
                require(got == exp, "per-column mask bit matches exact ground truth");
                if (exp) ++running;
            }
        }
        require(running == fl, "total popcount matches f_live");
        // grp_beg == nullptr optional mode produces identical live count and mask.
        uint32_t mask2[G] = {};
        const uint16_t fl2 = mxfp4_scan_down_live_mask(raw.data(), R, C, mask2, nullptr);
        require(fl2 == fl && std::memcmp(mask, mask2, sizeof(mask)) == 0,
                "grp_beg == nullptr scan matches full scan");
        // Reject cols > 65535 (uint16_t f_live/grp_beg overflow guard).
        bool threw_big = false;
        try {
            (void)mxfp4_scan_down_live_mask(raw.data(), R, 65568, mask2, nullptr);
        } catch (const std::invalid_argument &) {
            threw_big = true;
        }
        require(threw_big, "mxfp4_scan_down_live_mask rejects cols > 65535");
    }
}

void test_buckets_build_and_disk_cache() {
    constexpr int H = 256, F = 1024, E = 36;
    const size_t full_b = mxfp4_full_2mat_bytes(H, F);

    // 1) mxfp4_choose_buckets: all full -> no compact buckets.
    {
        std::vector<uint16_t> full_v(E, uint16_t(F));
        const auto bk = mxfp4_choose_buckets(full_v, H, F, 4, 8);
        require(bk.empty(), "all-full distribution chooses 0 compact buckets");
    }

    // 2) Mixed distribution with bimodal dead widths + outliers -> compact buckets chosen, outliers stay full.
    {
        std::vector<uint16_t> widths;
        for (int i = 0; i < 16; ++i) widths.push_back(uint16_t(200 + (i % 5) * 16));
        for (int i = 0; i < 16; ++i) widths.push_back(uint16_t(520 + (i % 4) * 20));
        for (int i = 0; i < 4; ++i) widths.push_back(uint16_t(F));  // outliers
        const auto bk = mxfp4_choose_buckets(widths, H, F, 4, 8);
        require(!bk.empty() && bk.back() < uint16_t(F), "bimodal distribution produces compact buckets < ff");
        for (size_t i = 1; i < bk.size(); ++i) require(bk[i] > bk[i - 1], "buckets strictly sorted");
    }

    // Build reusable synthetic per-layer raw down banks:
    //   layer 0: ~70% dead (e=0 is 100% dead, e=1 is 0% dead outlier, others 15..35% live)
    //   layer 1: ~3% dead (below 10% probe threshold -> must stay uncompacted)
    //   layer 2: ~50% dead (all ~45..55% live)
    auto make_layer_data = [&](int l) {
        std::vector<std::vector<uint8_t>> exps(E);
        for (int e = 0; e < E; ++e) {
            std::vector<uint8_t> live(F, 0u);
            if (l == 0) {
                if (e == 0) {
                    // 100% dead
                } else if (e == 1) {
                    std::fill(live.begin(), live.end(), 1u);  // full outlier
                } else {
                    const int nlive = 192 + (e % 6) * 24;
                    for (int c = 0; c < nlive; ++c) live[size_t((c * 7 + e) % F)] = 1u;
                }
            } else if (l == 1) {
                std::fill(live.begin(), live.end(), 1u);
                for (int c = 0; c < 24; ++c) live[size_t(c)] = 0u;  // 2.3% dead -> below 10%
            } else {
                const int nlive = 448 + (e % 5) * 16;
                for (int c = 0; c < nlive; ++c) live[size_t((c * 3 + e) % F)] = 1u;
            }
            exps[size_t(e)] = make_raw_mxfp4_down(H, F, live);
        }
        return exps;
    };
    const auto d0 = make_layer_data(0);
    const auto d1 = make_layer_data(1);
    const auto d2 = make_layer_data(2);

    // 3) 0%-dead model passthrough (only layer 1).
    {
        Mxfp4ScanLayerSource s{};
        s.layer_idx = 0;
        s.eligible = true;
        s.tensor_name = "blk.1.ffn_down_exps.weight";
        s.full_slot_bytes = full_b;
        s.custom_reader = [&](int e, uint8_t * dst, size_t bytes) {
            std::memcpy(dst, d1[size_t(e)].data(), bytes);
            return true;
        };
        auto lm = Mxfp4LiveMap::build({s}, H, F, E, 2, 0.10, /*use_disk_cache=*/false);
        require(lm && !lm->any_compacted() && lm->stats().layers_compacted == 0 && lm->stats().saved_bytes == 0,
                "near-dense layer stays completely uncompacted");
    }

    // 4) Mixed 3-layer build via real os::ReadFile + disk cache hit + invalidation on file mutation.
    const auto tmp_path = std::filesystem::temp_directory_path() /
                          ("tqllm_test_mxfp4_live_map_" + std::to_string(os::process_id()) + ".gguf");
    struct Cleanup {
        std::filesystem::path p;
        ~Cleanup() { std::error_code ec; std::filesystem::remove(p, ec); }
    } guard{tmp_path};
    const size_t exp_down_b = d0[0].size();
    const size_t layer_stride = ((size_t(E) * exp_down_b + 4095u) & ~size_t(4095u));
    const std::vector<std::vector<uint8_t>> * bank[3] = {&d0, &d1, &d2};
    {
        std::vector<char> blob(3u * layer_stride, 0);
        for (int l = 0; l < 3; ++l) {
            for (int e = 0; e < E; ++e) {
                std::memcpy(blob.data() + size_t(l) * layer_stride + size_t(e) * exp_down_b,
                            (*bank[l])[size_t(e)].data(), exp_down_b);
            }
        }
        std::ofstream os(tmp_path, std::ios::binary | std::ios::trunc);
        os.write(blob.data(), std::streamsize(blob.size()));
    }
    auto make_sources = [&]() {
        auto rf = std::make_shared<os::ReadFile>(tmp_path.string());
        require(rf->ok(), "opened temp GGUF shard via os::ReadFile");
        std::vector<Mxfp4ScanLayerSource> srcs(3);
        for (int l = 0; l < 3; ++l) {
            auto & s = srcs[size_t(l)];
            s.layer_idx = l;
            s.eligible = true;
            s.tensor_name = "blk." + std::to_string(l) + ".ffn_down_exps.weight";
            s.file_path = tmp_path.string();
            s.tensor_offset = uint64_t(size_t(l) * layer_stride);
            s.full_slot_bytes = full_b;
            s.raw_file = rf;
        }
        return srcs;
    };

    auto srcs = make_sources();
    auto lm1 = Mxfp4LiveMap::build(srcs, H, F, E, 4, 0.10, /*use_disk_cache=*/true);
    require(lm1 && lm1->any_compacted() && !lm1->stats().cache_hit, "first build scans and compacts");
    require(lm1->stats().layers_probed == 3 && lm1->stats().layers_compacted == 2,
            "layers 0 and 2 compacted while dense layer 1 skipped");
    require(lm1->layer(0)->has_compacted && !lm1->layer(1)->has_compacted && lm1->layer(2)->has_compacted,
            "per-layer has_compacted flags exact");
    require(lm1->is_compacted(0, 0) && lm1->expert(0, 0)->f_live == 0, "100%-dead expert compacted with f_live == 0");
    require(!lm1->is_compacted(0, 1), "0%-dead outlier expert stays uncompacted in compacted layer");
    require(lm1->stats().saved_bytes > 0 && lm1->max_compact_bytes() < full_b, "positive RAM savings");
    const auto eb1 = lm1->expert_block_bytes({full_b, full_b, full_b});
    require(eb1.size() == size_t(3 * E) && eb1[0] < full_b && eb1[1] == full_b && eb1[size_t(E)] == full_b,
            "expert_block_bytes assigns bucket sizes to compacted experts and full_b to outliers/dense layers");

    // Second build hits disk cache and produces identical layout.
    auto lm2 = Mxfp4LiveMap::build(srcs, H, F, E, 4, 0.10, /*use_disk_cache=*/true);
    require(lm2 && lm2->stats().cache_hit && lm2->stats().saved_bytes == lm1->stats().saved_bytes,
            "second build hits disk cache with identical stats");
    require(lm2->expert_block_bytes({full_b, full_b, full_b}) == eb1, "cached expert_block_bytes identical");
    require(lm2->expert(0, 5)->mask == lm1->expert(0, 5)->mask &&
            lm2->expert(0, 5)->grp_beg == lm1->expert(0, 5)->grp_beg,
            "cached mask and grp_beg bit-identical");

    // Mutate file -> fingerprint changes -> cache misses cleanly and rescans.
    {
        std::ofstream os(tmp_path, std::ios::binary | std::ios::app);
        const char extra[32] = {1, 2, 3, 4};
        os.write(extra, sizeof(extra));
    }
    auto srcs_after = make_sources();
    auto lm3 = Mxfp4LiveMap::build(srcs_after, H, F, E, 2, 0.10, /*use_disk_cache=*/true);
    require(lm3 && !lm3->stats().cache_hit && lm3->stats().saved_bytes == lm1->stats().saved_bytes,
            "mutated file invalidates disk cache and rescans cleanly");
}

void test_per_expert_host_tier() {
    constexpr int L = 3, E = 32;
    constexpr size_t kS = 1024, kM = 2048, kB = 4096;
    const std::vector<size_t> layer_bytes{kB, kB, kB};
    std::vector<size_t> ebytes(size_t(L * E), kB);
    // Layer 0: e=0..23 small (1024), e=24..27 med (2048), e=28..31 full (4096)
    for (int e = 0; e < 24; ++e) ebytes[size_t(e)] = kS;
    for (int e = 24; e < 28; ++e) ebytes[size_t(e)] = kM;
    // Layer 1: all full (4096)
    // Layer 2: e=0..15 small (1024), e=16..31 med (2048)
    for (int e = 0; e < 16; ++e) ebytes[size_t(2 * E + e)] = kS;
    for (int e = 16; e < 32; ++e) ebytes[size_t(2 * E + e)] = kM;

    constexpr size_t kChunk = 65536;
    const int bpc = HostExpertTier::expert_blocks_for(L, E, ebytes, kChunk);
    const int min_ch = HostExpertTier::expert_min_chunks(L, E, ebytes, kChunk, 16, 4);
    require(bpc > 0 && min_ch == 1, "expert_blocks_for and expert_min_chunks compute valid packing");

    std::atomic<int> part_loads{0}, raw_loads{0};
    std::vector<char> chunk0(kChunk, 0), chunk1(kChunk, 0);
    HostExpertTier tier(L, E, layer_bytes, ebytes, nullptr, 0,
                        [](int, int, char *) { throw std::logic_error("part loader expected"); },
                        4, kChunk, 2);
    tier.set_frequency_admission(true);
    tier.set_part_loader(2, [&](int l, int e, int p, char * dst) {
        part_loads.fetch_add(1, std::memory_order_relaxed);
        const size_t sz = ebytes[size_t(l * E + e)];
        const size_t half = sz / 2u;
        std::memset(dst + size_t(p) * half, char((l * 37 + e + p * 3 + 1) & 0x7F), half);
    });
    tier.set_raw_part_loader([&](int l, int e, int p, char * dst) {
        raw_loads.fetch_add(1, std::memory_order_relaxed);
        const size_t half = kB / 2u;
        std::memset(dst + size_t(p) * half, char((0x40 + l * 13 + e + p) & 0x7F), half);
    });
    tier.attach(0, chunk0.data());
    tier.attach(1, chunk1.data());

    require(tier.block_bytes(0, 0) == kS && tier.block_bytes(0, 25) == kM && tier.block_bytes(0, 30) == kB,
            "per-expert block_bytes matches bucket sizes");
    require(tier.layer_classes_viable(0, 4) && tier.layer_classes_viable(1, 4) && tier.layer_classes_viable(2, 4),
            "layer_classes_viable reports all classes populated across layers");

    // 1) Mixed-class ensure + find + ext-pin across all 3 size classes in layer 0.
    tier.ensure(0, {0, 25, 30}, [] {});
    tier.unpin_all();
    tier.complete(tier.mark() + 1);
    require(tier.peek(0, 0) >= 0 && tier.peek(0, 25) >= 0 && tier.peek(0, 30) >= 0,
            "mixed-class ensure populates all 3 buckets");

    std::vector<const char *> ext_ptrs;
    std::vector<int> ext_handles;
    tier.pin_ram_hits_ext(0, {0, 25, 30, 5}, ext_ptrs, ext_handles);
    require(ext_ptrs.size() == 4 && ext_ptrs[0] && ext_ptrs[1] && ext_ptrs[2] && !ext_ptrs[3] && ext_handles.size() == 3,
            "pin_ram_hits_ext pins hits across 3 distinct classes");
    require(ext_ptrs[0][0] == char(1) && ext_ptrs[0][kS - 1] == char(4), "small bucket bytes exact");
    require(ext_ptrs[1][0] == char(26) && ext_ptrs[1][kM - 1] == char(29), "med bucket bytes exact");
    require(ext_ptrs[2][0] == char(31) && ext_ptrs[2][kB - 1] == char(34), "full bucket bytes exact");
    tier.unpin_ext_blocks(0, ext_handles);
    tier.complete(tier.mark() + 1);

    // 2) Mixed-class async CpuLaneFetch: RAM hit (0,0), admitted warm miss (0,26), bypassed cold miss (0,31)
    //    (fill full bucket on layer 1 so cold (0,31) bypasses into scratch via raw_part_load_).
    std::vector<int> fill_l1;
    for (int e = 0; e < E; ++e) fill_l1.push_back(e);
    tier.ensure(1, fill_l1, [] {});
    tier.unpin_all();
    tier.complete(tier.mark() + 1);
    for (int e = 0; e < E; ++e) tier.credit(1, e, 8);
    tier.credit(0, 30, 8);
    tier.credit(0, 26, 6);

    HostExpertTier::CpuLaneFetch f{};
    tier.begin_cpu_lane_fetch(0, {0, 26, 31, 31}, [] {}, f);
    std::vector<size_t> ready_u;
    while (tier.take_ready_cpu_lane_misses(f, ready_u)) {}
    tier.finish_cpu_lane_fetch(f);
    require(f.ptrs[0] && f.ptr_row_major[0] == 0, "small RAM hit col-major");
    require(f.ptrs[1] && f.ptr_row_major[1] == 0 && f.ptrs[1][0] == char(27), "med admitted miss col-major");
    require(f.ptrs[2] && f.ptr_row_major[2] == 1 && f.ptrs[2] == f.ptrs[3], "bypassed full miss row-major & deduplicated");
    require(f.ptrs[2][0] == char((0x40 + 31) & 0x7F) && f.ptrs[2][kB - 1] == char((0x40 + 32) & 0x7F),
            "bypassed raw_part_load_ bytes exact");
    tier.unpin_all();
    tier.complete(tier.mark() + 1);

    // 3) Mixed-class begin_read_into + finish_read_into + abort_read_into + demote + detach (0 leaked pins).
    std::vector<char> stage(16 * kB, 0);
    HostExpertTier::ReadIntoJob job{};
    tier.begin_read_into(2, {1, 2, 17, 18}, stage.data(), kB, /*admit_free=*/true, job);
    tier.finish_read_into(job);
    require(job.ptrs.size() == 4 && job.ptrs[0] && job.ptrs[2], "mixed-class read_into populates pointers");
    tier.unpin_ext_blocks(2, job.ext_blocks);
    tier.complete(tier.mark() + 1);

    HostExpertTier::ReadIntoJob ab_job{};
    tier.begin_read_into(2, {3, 19}, stage.data(), kB, /*admit_free=*/true, ab_job);
    tier.abort_read_into(ab_job);
    require(!tier.read_into_active(), "mixed-class abort_read_into cleans up");

    // 3b) Pure free-block cold fill (stage_buf == nullptr, admit_free == true) across mixed per-expert buckets
    //     when one bucket is full and another still has free blocks: admits free-bucket experts and skips full-bucket
    //     experts without throwing; when all requested buckets are full, miss_pos is empty and finish_read_into resets.
    //     In this test, layer 1 already filled the full bucket (experts 28..31 on layer 0 share that class).
    require(!tier.can_admit_free(0, 31) || tier.safe_free_blocks(0) >= 0, "can_admit_free runs cleanly");
    {
        // Fill remaining free blocks in the full bucket so expert 31 (full bucket) cannot be admitted free,
        // while small bucket still has free blocks (e.g. expert 4 on layer 0).
        std::vector<int> full_ids;
        for (int e = 28; e < E; ++e) full_ids.push_back(e);
        tier.ensure(2, full_ids, [] {});
        tier.unpin_all();
        tier.complete(tier.mark() + 1);
        require(!tier.can_admit_free(0, 31), "full bucket has no free blocks left for (0,31)");
        require(tier.can_admit_free(0, 4), "small bucket still has free blocks for (0,4)");

        // Request both full-bucket (31) and small-bucket (4) with stage_buf == nullptr: must admit 4 and skip 31.
        HostExpertTier::ReadIntoJob cf_job{};
        tier.begin_read_into(0, {31, 4}, nullptr, 0, /*admit_free=*/true, cf_job);
        require(cf_job.miss_pos.size() == 1 && cf_job.ids[cf_job.miss_pos[0]] == 4,
                "null stage_buf free cold-fill admits small-bucket expert and skips full-bucket expert");
        tier.finish_read_into(cf_job);
        tier.unpin_ext_blocks(0, cf_job.ext_blocks);
        tier.complete(tier.mark() + 1);
        require(tier.peek(0, 4) >= 0 && tier.peek(0, 31) < 0,
                "only free-bucket expert admitted into HostTier");

        // Request ONLY full-bucket expert (31) with stage_buf == nullptr: miss_pos empty, finish_read_into resets cleanly.
        HostExpertTier::ReadIntoJob empty_job{};
        tier.begin_read_into(0, {31}, nullptr, 0, /*admit_free=*/true, empty_job);
        require(empty_job.active && empty_job.miss_pos.empty(), "all-full null stage_buf cold-fill yields empty miss_pos");
        tier.finish_read_into(empty_job);
        require(!empty_job.active && !tier.read_into_active(), "finish_read_into resets empty cold-fill job cleanly");
    }

    // Demote into small and med buckets, release, restore_if_held, touch_for_dma, then detach both chunks cleanly.
    char * dm = tier.demote(0, 7, [] {}, /*hint_freq=*/8);
    require(dm != nullptr && tier.peek(0, 7) >= 0, "demote into per-expert small bucket succeeds");
    tier.unpin_all();
    tier.touch_for_dma(0, 7);
    tier.release(0, 7);
    tier.restore_if_held(0, 7);
    tier.complete(tier.mark() + 1);
    require(tier.detach(1) == chunk1.data() && tier.detach(0) == chunk0.data(),
            "detach succeeds with zero leaked pins across all per-expert classes");

    // 4) All-compacted layer (every expert in layer 2 has ebytes <= kM < layer_bytes[2] == kB):
    //    bypassed raw_part_load_ writes full kB bytes into scratch without heap overflow;
    //    and can_admit_free() on out-of-range or unheld (ebytes==0) entries returns false without throwing.
    {
        std::vector<size_t> eb_all_comp(size_t(L * E), kS);
        for (int e = 16; e < E; ++e) eb_all_comp[size_t(2 * E + e)] = kM;
        eb_all_comp[size_t(1 * E + 0)] = 0;  // unheld expert slot
        std::vector<char> c_small(kChunk, 0);
        HostExpertTier t2(L, E, layer_bytes, eb_all_comp, nullptr, 0,
                          [](int, int, char *) { throw std::logic_error("part loader expected"); },
                          2, kChunk, 1);
        t2.set_frequency_admission(true);
        t2.set_part_loader(2, [&](int l, int e, int p, char * dst) {
            const size_t sz = eb_all_comp[size_t(l * E + e)];
            const size_t half = sz / 2u;
            std::memset(dst + size_t(p) * half, char((e + p + 1) & 0x7F), half);
        });
        t2.set_raw_part_loader([&](int, int e, int p, char * dst) {
            const size_t half = kB / 2u;
            std::memset(dst + size_t(p) * half, char((0x50 + e + p) & 0x7F), half);
        });
        t2.attach(0, c_small.data());
        require(!t2.can_admit_free(-1, 0) && !t2.can_admit_free(L, 0) &&
                !t2.can_admit_free(0, -1) && !t2.can_admit_free(0, E) &&
                !t2.can_admit_free(1, 0),
                "can_admit_free returns false (noexcept) for OOB and unheld experts");
        // Fill the med bucket (layer 2 e=16..31) and boost freq so cold expert 31 bypasses into raw scratch (full kB).
        std::vector<int> warm_m;
        for (int e = 16; e < 31; ++e) warm_m.push_back(e);
        t2.ensure(2, warm_m, [] {});
        t2.unpin_all();
        t2.complete(t2.mark() + 1);
        for (int e = 16; e < 31; ++e) t2.credit(2, e, 8);
        HostExpertTier::CpuLaneFetch fc{};
        t2.begin_cpu_lane_fetch(2, {31}, [] {}, fc);
        t2.finish_cpu_lane_fetch(fc);
        require(fc.ptrs[0] && fc.ptr_row_major[0] == 1 &&
                fc.ptrs[0][0] == char((0x50 + 31) & 0x7F) && fc.ptrs[0][kB - 1] == char((0x50 + 32) & 0x7F),
                "all-compacted layer bypass scratch allocates full layer_bytes (kB) for raw_part_load_");
        t2.unpin_all();
        t2.complete(t2.mark() + 1);
        require(t2.detach(0) == c_small.data(), "all-compacted tier detaches cleanly");
    }

    // 5) >128 distinct per-expert size classes rejected cleanly (encode_ext_handle 7-bit class bound).
    {
        std::vector<size_t> eb129(129);
        for (size_t i = 0; i < 129; ++i) eb129[i] = 64u + i * 64u;
        bool threw_cls = false;
        try {
            HostExpertTier bad(1, 129, {16384}, eb129, nullptr, 0, [](int, int, char *) {}, 1, 1u << 20, 1);
        } catch (const std::invalid_argument &) {
            threw_cls = true;
        }
        require(threw_cls, "HostExpertTier rejects > 128 distinct per-expert size classes");
    }
}

}  // namespace

int main() try {
    test_scan_down_live_mask();
    test_buckets_build_and_disk_cache();
    test_per_expert_host_tier();
    std::puts("mxfp4_live_map: ok");
    return 0;
} catch (const std::exception & e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
