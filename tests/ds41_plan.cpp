// Pure CPU tests for DeepSeek-V4.1 VRAM budget, bank borrowing, and hot-preserving prefill lot planning.
#include "ds41_plan.hpp"
#include "expert_heat_policy.hpp"

#include <algorithm>
#include <cstdio>
#include <map>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
int failures = 0;

void check(bool ok, const char *what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++failures;
    }
}

void test_budget_and_window() {
    using namespace tqllm;
    constexpr size_t MiB = size_t(1) << 20;
    constexpr size_t GiB = size_t(1) << 30;

    // 24 GB GPU after dense weights + KV: ~19 GiB free, 768 MiB keep_free, 9 MiB padding, 1 GiB min_bank.
    const auto d = ds41_choose_expert_budget(19 * GiB, 768 * MiB, 9 * MiB, 1 * GiB, 0);
    check(d.fits, "24 GB rank fits expert budget");
    check(d.reserve == 768 * MiB + 9 * MiB, "decode reserve uses keep_free + padding (no permanent prefill holdback)");
    check(d.budget == 19 * GiB - (768 * MiB + 9 * MiB), "extra VRAM goes into decode expert slots");

    // Small keep_free floors at kDs41MinDecodeReserve (384 MiB).
    const auto d_low = ds41_choose_expert_budget(4 * GiB, 64 * MiB, 4 * MiB, 512 * MiB, 0);
    check(d_low.fits && d_low.reserve == kDs41MinDecodeReserve + 4 * MiB, "decode reserve floors at 384 MiB + padding");

    // Insufficient VRAM fails cleanly.
    const auto d_oom = ds41_choose_expert_budget(1 * GiB, 768 * MiB, 4 * MiB, 512 * MiB, 0);
    check(!d_oom.fits, "budget below min_bank reports !fits");

    // Borrowable bytes across 20 layers of 850 MiB each (temp bank ~240 MiB): lends up to 10 layers.
    const std::vector<size_t> bank_b(20, 850 * MiB);
    const size_t borrowable = ds41_borrowable_bank_bytes(bank_b, 240 * MiB);
    check(borrowable == 10 * 850 * MiB - 240 * MiB, "borrowable bytes allow up to half of banks minus temp bank");

    // Prefill window reaches full 4096 when borrowable headroom covers it.
    Ds41WorkShape shape;
    shape.hidden = 5120;
    shape.hc_mult = 4;
    shape.ff_exp = 2304;
    shape.top_k = 6;
    shape.n_experts = 384;
    shape.head_dim = 512;
    shape.n_heads = 32;
    shape.q_lora_rank = 1536;
    shape.o_groups = 4;
    shape.o_lora_rank = 512;
    shape.indexer_heads = 64;
    shape.indexer_top_k = 2048;
    shape.block_stride = 256;
    shape.max_slots = 128;
    const int win = ds41_choose_prefill_window(borrowable, 4096, 64, [&](int w) {
        return ds41_prefill_work_bytes(shape, w, 64 * MiB, 32 * MiB);
    });
    check(win == 4096, "prefill window reaches 4096 with bank borrowing");

    // Tight headroom picks a smaller multiple of chunk, or 0 below 2*chunk.
    const int tiny = ds41_choose_prefill_window(1 * MiB, 4096, 64, [&](int w) {
        return ds41_prefill_work_bytes(shape, w, 64 * MiB, 32 * MiB);
    });
    check(tiny == 0, "tiny headroom disables layer-major prefill");
}

void test_candidate_stride() {
    using namespace tqllm;
    const auto stride = ds41_prefill_candidate_stride;  // maximum, block size, absolute exclusive end
    check(!stride(0, 8, 129) && !stride(96, 0, 129) && !stride(96, -1, 129) && !stride(96, 2, 0),
          "disabled or empty requests have no candidate mask");
    check(stride(96, 2, 1) == 1 && stride(96, 2, 128) == 64 && stride(96, 2, 129) == 65 &&
          stride(96, 2, 5 + 130) == 68 && stride(96, 2, 191) == 96, "absolute end, including partial blocks");
    // No ratio-1 layers: 191 positions -> 95 compressed rows -> at most 48 blocks.
    check(stride(48, 2, 95) == 48 && stride(48, 2, 129) == 48 && stride(48, 2, 191) == 48,
          "all ratio-2 sources clamp to the engine maximum");
    check(stride(96, 2, SIZE_MAX) == 96 && stride(96, INT32_MAX, 191) == 1,
          "ceiling and clamp do not overflow or narrow early");
    Ds41WorkShape shape;
    shape.block_stride = 51200;
    const auto full = ds41_prefill_work_bytes(shape, 4096, 0, 0);
    shape.block_stride = stride(51200, 8, 7918);
    check(shape.block_stride == 990 && full - ds41_prefill_work_bytes(shape, 4096, 0, 0) == 205660160,
          "only one byte per unused candidate block per window row is saved");
    check(stride(51200, 8, 409600) == 51200, "full context retains the planning stride");
    Ds41WorkShape shared_a, shared_b;
    shared_a.hidden = shared_b.hidden = 5120;
    shared_a.top_k = shared_b.top_k = 6;
    shared_a.head_dim = shared_b.head_dim = 512;
    shared_a.n_heads = 64;
    shared_a.o_groups = shared_b.o_groups = 8;
    shared_a.o_lora_rank = 512;
    shared_b.o_lora_rank = 0;
    shared_b.n_heads = 0;
    check(kDs41PlanAttnChunk == 960, "prefill attn chunk fits 2x q/attended inside down_b");
    // At w=4096, 2*960*64*512*4 == 240 MiB == down_b, and o_mid+group_in+group_out (31.9 MiB) alias inside q (120 MiB).
    check(ds41_prefill_work_bytes(shared_a, 4096, 0, 0) == ds41_prefill_work_bytes(shared_b, 4096, 0, 0),
          "q, attended, o_mid, group_in and group_out add zero bytes beyond down_b at w=4096");
}

void test_unbuilt_borrow_selection() {
    using namespace tqllm;
    const std::vector<size_t> planned{100, 100, 100, 100, 100};
    const std::vector<uint8_t> built{1, 1, 0, 0, 0};
    const auto picked = ds41_select_unbuilt_borrow(planned, built, 180);
    check(picked.size() == 2 && picked[0] == 4 && picked[1] == 3,
          "cold-start borrow selects unbuilt layers from highest layer downward");
}

void test_hot_preserving_prefill_lots() {
    using namespace tqllm;
    // 20 experts, bank has 8 slots. Experts 0..7 are currently resident.
    // Prompt tail (asg >= 100) hits experts 0..3 (resident) and 16..19 (missed) heavily.
    // Cold misses are 8..15 (only hit early in prompt).
    const int E = 20, slots_bank = 8, batch_cap = 1024;
    std::vector<std::vector<int>> buckets(static_cast<size_t>(E));
    for (int e = 0; e < 4; ++e) buckets[size_t(e)] = {10, 110, 120, 130};   // hot resident
    for (int e = 4; e < 8; ++e) buckets[size_t(e)] = {12};                  // cold resident
    for (int e = 8; e < 16; ++e) buckets[size_t(e)] = {20, 21};             // cold misses
    for (int e = 16; e < 20; ++e) buckets[size_t(e)] = {105, 115, 125};     // hot misses (prompt tail)

    std::vector<uint8_t> res(size_t(E), 0);
    for (int e = 0; e < 8; ++e) res[size_t(e)] = 1;

    const auto plan = ds41_plan_prefill_lots(buckets, 100, res, slots_bank, batch_cap, /*borrowed=*/false);
    check(!plan.lots.empty(), "non-borrowed plan emits lots");
    check(plan.tail_hot.size() == 8, "tail_hot tracks top slots_bank experts");
    // Every active expert appears exactly once across all lots.
    std::set<int> seen;
    for (const auto &lot : plan.lots) {
        check(int(lot.size()) <= slots_bank, "lot never exceeds bank slots");
        for (int e : lot) check(seen.insert(e).second, "each active expert scheduled exactly once");
    }
    check(int(seen.size()) == E, "all active experts scheduled");
    // First lot is resident experts (zero misses); last lot contains the hot prompt-tail misses (16..19).
    for (int e : plan.lots.front()) check(res[size_t(e)] == 1, "first lot runs resident experts");
    const auto &last = plan.lots.back();
    for (int e = 16; e < 20; ++e)
        check(std::find(last.begin(), last.end(), e) != last.end(), "hot prompt-tail misses land in final lot");
    // Cold-miss lots are capped below slots_bank so hot resident experts (0..3) are never evicted.
    for (size_t i = 1; i + 1 < plan.lots.size(); ++i)
        check(int(plan.lots[i].size()) <= slots_bank - 4, "cold-miss lots leave room for hot resident set");

    // Borrowed layer respects temp_slots cap and records tail_hot.
    const auto bplan = ds41_plan_prefill_lots(buckets, 100, res, slots_bank, batch_cap, /*borrowed=*/true, /*temp_slots=*/4);
    check(!bplan.lots.empty(), "borrowed plan emits lots");
    for (const auto &lot : bplan.lots) check(int(lot.size()) <= 4, "borrowed lot respects temp_slots");
    check(bplan.tail_hot.size() == 8, "borrowed plan records tail_hot for refill");
}

void test_merge_refill() {
    using namespace tqllm;
    const auto merged = ds41_merge_refill_experts({10, 11, 12}, {11, 5, 6, 10, 7}, 5);
    const std::vector<int> want{10, 11, 12, 5, 6};
    check(merged == want, "refill merge prioritizes tail_hot then prev_hot without duplicates");
}

// The borrow that owns the hot lists is moved after the ledger is built (spec_prefill_begin assigns it into the
// session): the ledger callbacks must still see the lists the prefill writes later (ASan: no use after scope).
void test_ledger_survives_moved_borrow() {
    using namespace tqllm;
    struct Borrow {
        std::unique_ptr<BankLedger> ledger;
        std::shared_ptr<Ds41BorrowHot> hot = std::make_shared<Ds41BorrowHot>();
    };
    std::vector<int> banks{0, 1, 2};
    std::map<int, std::vector<int>> reloaded;
    auto make = [&] {
        Borrow b;
        Ds41BankHooks h;
        h.lru_layers = [&] { return banks; };
        h.bank_bytes = [](int) { return size_t(100); };
        h.free_bytes = [&] { return size_t(1000) - banks.size() * 100; };
        h.hot_residents = [](int l) { return std::vector<int>{l * 10, l * 10 + 1}; };
        h.release_bank = [&](int l) { banks.erase(std::find(banks.begin(), banks.end(), l)); };
        h.refill_cap = [](int) { return 3; };
        h.reload = [&](int l, const std::vector<int> &experts) {
            reloaded[l] = experts;
            return true;
        };
        b.ledger = std::make_unique<BankLedger>(ds41_ledger_ops(b.hot, std::move(h)));
        return b;
    };
    Borrow session;
    session = make();  // move assignment: the temporary dies here
    const auto lent = session.ledger->borrow(150, BorrowMode::Auto, 0, 0);
    check(lent.size() == 2 && lent[0] == 0 && lent[1] == 1, "ledger lends the two least recently used banks");
    session.hot->tail[1] = {7, 11};  // written by the prefill after the move
    session.ledger->buffers_released();
    session.ledger->refill();
    check(reloaded[0] == std::vector<int>({0, 1}), "refill reloads the saved residents of a lent bank");
    check(reloaded[1] == std::vector<int>({7, 11, 10}), "refill puts the prompt-tail experts first, then saved ones");
}

void test_slot_weights() {
    using namespace tqllm;
    check(ds41_slot_weights("1,3,2", 3) == std::vector<double>({1, 3, 2}), "slot weights keep their ratios (no scaling)");
    check(ds41_slot_weights("1,3", 3).empty(), "a weight line for another layer count is ignored");
    check(ds41_slot_weights("", 3).empty(), "no file: no weights");
    check(ds41_slot_weights("1,0,2", 3) == std::vector<double>({1, 1, 2}), "a zero weight counts as one");
    for (const char *bad : {"1,3,", "1,x,2", "1,inf,2", "1,nan,2", "1,-2,2"}) {
        bool named = false;
        try {
            (void)ds41_slot_weights(bad, 3);
        } catch (const std::invalid_argument &e) {
            named = std::string(e.what()).find("slot weight") != std::string::npos;
        }
        check(named, "a malformed or non-finite slot weight is refused with a clear error");
    }
}

void test_tail_hot_across_windows() {
    using namespace tqllm;
    const std::vector<int> first{1, 2, 3, 4};
    check(ds41_update_tail_hot(first, {9, 8}, kDs41PlanTailTokens, 4) == std::vector<int>({9, 8}),
          "a full-tail window replaces the earlier ranking");
    check(ds41_update_tail_hot(first, {9, 2}, 1, 4) == std::vector<int>({9, 2, 1, 3}),
          "a short last window keeps the earlier prompt tail behind its own experts");
    check(ds41_update_tail_hot({}, {5}, 1, 4) == std::vector<int>({5}), "first window starts the ranking");
}
void test_adaptive_heat_policy() {
    using namespace tqllm;
    check(kDs41PeerDripExperts == 12 && kDs41PeerDripExpertsTier == 18,
          "peer drip budget distinguishes GGUF repack (12) vs pinned host tier (18)");
    check(ExpertHeatPolicy::scan_slots_for(136) == 16 && ExpertHeatPolicy::probation_slots_for(136) == 6,
          "24 GB+ banks keep full 16 scan slots and 6 probation slots");
    check(ExpertHeatPolicy::scan_slots_for(64) == 8 && ExpertHeatPolicy::probation_slots_for(64) == 4,
          "16 GB banks scale scan and probation windows proportionally");
    check(ExpertHeatPolicy::scan_slots_for(32) == 4 && ExpertHeatPolicy::probation_slots_for(32) == 2,
          "12 GB banks scale scan and probation windows proportionally");
    check(ExpertHeatPolicy::scan_slots_for(8) == 0 && ExpertHeatPolicy::probation_slots_for(8) == 0,
          "tiny banks disable scan/probation windows cleanly");

    // 1. Online ARC-Heat: repeated prefill overlap boosts w_long; topic shift collapses w_long.
    const int E = 40, cap = 20;
    ExpertHeatPolicy pol;
    pol.init(2, E);
    std::vector<int> tail_a(size_t(E), 0), tot_a(size_t(E), 0);
    for (int e = 0; e < 20; ++e) { tail_a[size_t(e)] = 10 + (20 - e); tot_a[size_t(e)] = 20; }
    for (int e = 20; e < E; ++e) { tail_a[size_t(e)] = 0; tot_a[size_t(e)] = 5; }
    const auto p0 = pol.begin_prefill_window(0, tail_a, tot_a, cap, /*apply_credit_now=*/true);
    check(pol.w_long[0] == 0.f && p0[0] > p0[19] && p0[19] > p0[20],
          "cold start stays at pure recency and ranks tail experts highest");
    // Simulate decode hits/misses on experts 0..19 so long_h grows > 0.5.
    std::vector<int> slots(static_cast<size_t>(cap));
    std::iota(slots.begin(), slots.end(), 0);
    std::vector<uint64_t> ages(size_t(cap), 10);
    std::vector<uint8_t> prot;
    bool prob_lru = false;
    for (int step = 0; step < 5; ++step) {
        pol.prepare_decode(0, cap, slots, ages, {}, prot, prob_lru);
        pol.credit_decode(0, {0, 1, 2, 3, 4, 5});
    }
    // Same-domain prefill window -> overlap >= 0.65 boosts w_long.
    (void)pol.begin_prefill_window(0, tail_a, tot_a, cap, /*apply_credit_now=*/true);
    check(pol.w_long[0] >= 0.34f, "same-domain prefill overlap raises w_long");

    // Topic shift (disjoint tail 20..39) -> overlap < 0.65 drops w_long and decays long_h by 0.50.
    const float w_before_shift = pol.w_long[0];
    const float l0_before_shift = pol.long_h[0];
    std::vector<int> tail_b(size_t(E), 0), tot_b(size_t(E), 0);
    for (int e = 20; e < E; ++e) { tail_b[size_t(e)] = 12; tot_b[size_t(e)] = 25; }
    (void)pol.begin_prefill_window(0, tail_b, tot_b, cap, /*apply_credit_now=*/true);
    check(pol.w_long[0] <= w_before_shift * 0.26f && pol.long_h[0] <= l0_before_shift * 0.51f,
          "topic shift rapidly collapses w_long and decays stale long_h");

    // 2. Scan protection & decode probation LRU: top (cap - prob_k) residents protected on scaled banks.
    ExpertHeatPolicy p2;
    p2.init(1, 128);
    p2.w_long[0] = 0.5f;
    for (int e = 0; e < 96; ++e) { p2.short_h[size_t(e)] = float(96 - e); p2.long_h[size_t(e)] = float(192 - e); }
    std::vector<int> s2(96);
    std::iota(s2.begin(), s2.end(), 0);
    std::vector<uint64_t> a2(96);
    for (int j = 0; j < 96; ++j) a2[size_t(j)] = uint64_t(200 - j);
    a2[90] = 1;  // make slot 90 the oldest among the bottom 6 probation slots (90..95)
    std::vector<uint8_t> drip(96, 0), prot2;
    bool use_lru = false;
    p2.prepare_decode(0, 96, s2, a2, {105}, prot2, use_lru);
    check(use_lru, "decode probation activates LRU when w_long >= 0.25 and cap >= 96");
    bool skipped = false;
    const int vic = p2.pick_victim(0, s2, a2, drip, [](int) { return false; }, prot2, use_lru, skipped);
    check(vic == 90, "probation LRU evicts oldest probation slot (90) while protecting top 90 blended residents");

    // 2b. Smaller 32-slot bank scales probation to 2 slots (30..31).
    ExpertHeatPolicy p_small;
    p_small.init(1, 48);
    p_small.w_long[0] = 0.5f;
    for (int e = 0; e < 32; ++e) { p_small.short_h[size_t(e)] = float(32 - e); p_small.long_h[size_t(e)] = float(64 - e); }
    std::vector<int> s_sm(32);
    std::iota(s_sm.begin(), s_sm.end(), 0);
    std::vector<uint64_t> a_sm(32, 50);
    a_sm[26] = 1;  // older, but protected (top 30)
    a_sm[30] = 2;  // oldest among bottom 2 probation slots (30..31)
    std::vector<uint8_t> drip_sm(32, 0), prot_sm;
    bool use_lru_sm = false;
    p_small.prepare_decode(0, 32, s_sm, a_sm, {40}, prot_sm, use_lru_sm);
    const int vic_sm = p_small.pick_victim(0, s_sm, a_sm, drip_sm, [](int) { return false; }, prot_sm, use_lru_sm, skipped);
    check(use_lru_sm && vic_sm == 30, "32-slot bank protects top 30 residents and runs probation LRU over bottom 2");

    // 3. Snapshot save/restore preserves exact state (used by drip_from_loader).
    const auto snap = p2.save_layer(0);
    p2.prepare_decode(0, 96, s2, a2, {105, 106, 107}, prot2, use_lru);
    p2.credit_decode(0, {105, 106, 107});
    check(p2.w_long[0] != snap.w_long, "decode burst mutates policy state");
    p2.restore_layer(0, snap);
    check(p2.w_long[0] == snap.w_long && p2.short_h == snap.short_h && p2.long_h == snap.long_h,
          "save_layer/restore_layer restores policy bit-identically");

    // 4. ds41_plan_prefill_lots with projected ARC-Heat scores preserves decode-hot residents & scan caps.
    std::vector<std::vector<int>> pbuck(40);
    for (int e = 0; e < 12; ++e) pbuck[size_t(e)] = {100, 101};       // resident + active
    for (int e = 12; e < 36; ++e) pbuck[size_t(e)] = {1, 2};          // cold misses
    for (int e = 36; e < 38; ++e) pbuck[size_t(e)] = {105, 106, 107}; // hot misses
    std::vector<uint8_t> pres(40, 0);
    for (int e = 0; e < 20; ++e) pres[size_t(e)] = 1;                 // 12..19 are resident, inactive, high long score
    std::vector<float> pscores(40, 0.f);
    for (int e = 0; e < 12; ++e) pscores[size_t(e)] = 50.f - float(e);
    for (int e = 12; e < 20; ++e) pscores[size_t(e)] = 40.f;          // inactive but decode-hot
    for (int e = 36; e < 38; ++e) pscores[size_t(e)] = 60.f;          // hottest misses
    const auto aplan = ds41_plan_prefill_lots(pbuck, 50, pres, 24, 1024, false, 48, &pscores, 4, 4);
    check(aplan.cold_lot_begin < aplan.cold_lot_end && aplan.cold_lot_end < aplan.lots.size(),
          "projected plan separates resident, cold-scan, and hot-miss lot ranges");
    // slots_bank=24, prob=4 -> target_n=20 (36,37 hot misses + 18 hot residents) -> cold_lot_cap = max(4, 24-18) = 6.
    for (size_t i = aplan.cold_lot_begin; i < aplan.cold_lot_end; ++i)
        check(int(aplan.lots[i].size()) <= 6, "projected cold lots respect free non-target slots cap when bank is warm");
    check(std::find(aplan.tail_hot.begin(), aplan.tail_hot.end(), 15) != aplan.tail_hot.end(),
          "projected tail_hot retains high-score inactive decode residents for refill");
    check(aplan.lots.back().size() == 2 && aplan.lots.back()[0] == 36 && aplan.lots.back()[1] == 37,
          "hot projected misses land in the final lot");

    // 4b. Saturated warm bank (all 20 target experts resident) caps cold lots tightly at scan_slots (4).
    std::vector<uint8_t> pres_sat = pres;
    pres_sat[36] = 1; pres_sat[37] = 1;
    const auto splan = ds41_plan_prefill_lots(pbuck, 50, pres_sat, 24, 1024, false, 48, &pscores, 4, 4);
    for (size_t i = splan.cold_lot_begin; i < splan.cold_lot_end; ++i)
        check(int(splan.lots[i].size()) <= 4, "saturated warm bank caps cold lots at scan_slots");

    // 5. Cold bank (no residents) uses wide ping-pong lots (half of slots_bank) instead of tiny scan_slots waves.
    std::vector<uint8_t> pres_cold(40, 0);
    const auto cplan = ds41_plan_prefill_lots(pbuck, 50, pres_cold, 24, 1024, false, 48, &pscores, 4, 4);
    check(cplan.cold_lot_end - cplan.cold_lot_begin == 2 && cplan.lots[cplan.cold_lot_begin].size() == 12,
          "cold bank streams cold misses in ping-pong half-bank lots for DMA/MMQ overlap");

    // 6. Borrowed temp bank >= 16 slots ping-pongs at temp_slots / 2; avoid_slots skips in-use slots first.
    std::vector<std::vector<int>> bbuck(60);
    for (int e = 0; e < 60; ++e) bbuck[size_t(e)] = {1, 2};
    const auto bplan = ds41_plan_prefill_lots(bbuck, 10, std::vector<uint8_t>(60, 0), 128, 4096, true, 48);
    check(bplan.lots.size() == 3 && bplan.lots[0].size() == 24 && bplan.lots[1].size() == 24,
          "borrowed 48-slot temp bank ping-pongs in 24-expert lots");
    std::vector<uint8_t> avoid(96, 0);
    for (int j = 90; j < 95; ++j) avoid[size_t(j)] = 1;  // mark 90..94 in-use; only 95 is free in probation
    const int vic_disjoint = p2.pick_victim(0, s2, a2, drip, [](int) { return false; }, prot2, use_lru, skipped, &avoid);
    check(vic_disjoint == 95, "pick_victim avoids in-use slots before falling back");

    // 7. Condition C2: ds41_prefill_attn_chunk caps intermediate windows so 2*q/attended fits inside down_b.
    Ds41WorkShape full{};
    full.hidden = 5120; full.hc_mult = 4; full.ff_exp = 2304; full.top_k = 6; full.n_experts = 384;
    full.head_dim = 512; full.n_heads = 64; full.q_lora_rank = 1280; full.o_groups = 8; full.o_lora_rank = 1024;
    full.indexer_heads = 32; full.indexer_top_k = 512; full.block_stride = 256; full.max_slots = 135; full.chunk = 64;
    check(ds41_prefill_attn_chunk(full, 4096) == 960, "w=4096 keeps full attn_chunk=960");
    check(ds41_prefill_attn_chunk(full, 2048) == 448, "w=2048 caps attn_chunk=448 inside down_b");
    check(ds41_prefill_attn_chunk(full, 1024) == 192, "w=1024 caps attn_chunk=192 inside down_b");
    check(ds41_prefill_attn_chunk(full, 512) == 64, "w=512 caps attn_chunk=64 inside down_b");

    // 8. Large warm bank interleaves small resident sub-lots with cold scan lots (colder residents first).
    std::vector<std::vector<int>> ibuck(160);
    for (int e = 0; e < 160; ++e) ibuck[size_t(e)] = {10 + e, 20 + e};
    std::vector<uint8_t> ires(160, 0);
    for (int e = 0; e < 80; ++e) ires[size_t(e)] = 1;
    std::vector<float> iscores(160, 1.f);
    for (int e = 0; e < 80; ++e) iscores[size_t(e)] = 100.f + float(e);  // e=0..19 coldest residents, e=60..79 hottest
    iscores[158] = 500.f; iscores[159] = 501.f;                          // hot misses
    const auto iplan = ds41_plan_prefill_lots(ibuck, 50, ires, 100, 4096, false, 48, &iscores, 16, 6);
    check(iplan.lots.size() == iplan.is_cold_lot.size() && iplan.lots.size() >= 6, "interleaved plan emits flags");
    check(iplan.is_cold_lot[0] == 0 && iplan.is_cold_lot[1] == 1 && iplan.is_cold_lot[2] == 0 && iplan.is_cold_lot[3] == 1,
          "interleaved plan alternates resident and cold scan lots");
    check(std::find(iplan.lots[0].begin(), iplan.lots[0].end(), 0) != iplan.lots[0].end(),
          "interleaved Res_0 runs coldest residents before Cold_0");
    check(iplan.is_cold_lot.back() == 0 &&
          std::find(iplan.lots.back().begin(), iplan.lots.back().end(), 159) != iplan.lots.back().end(),
          "interleaved hot misses still land in final lot");

    // 9. Cross-hardware generalization: host tier sizing, copy_back switch, split slots, prefill window cap.
    constexpr size_t GiB = size_t(1) << 30;
    // 9a. Proportional 2-GPU host tier on asymmetric expert bytes (no hardcoded 44/56):
    const auto tp0 = ds41_plan_host_tier(96 * GiB, 128 * GiB, 60 * GiB, 100 * GiB, 2, 2, 2 * GiB);
    const auto tp1 = ds41_plan_host_tier(96 * GiB, 128 * GiB, 40 * GiB, 100 * GiB, 2, 2, 2 * GiB);
    check(tp0.reserve_bytes == 16 * GiB && tp0.want_bytes == 48 * GiB && tp1.want_bytes == 32 * GiB,
          "2-GPU host tier splits usable RAM proportionally to each rank's actual expert bytes");
    check(tp0.copy_back && tp1.copy_back, "partial (<85%) host tier enables exclusive copy_back");
    // 9b. Near-full (>=85%) host tier disables copy_back to avoid D2H traffic during prefill scans:
    const auto tp_full = ds41_plan_host_tier(96 * GiB, 128 * GiB, 37 * GiB, 84 * GiB, 2, 2, 2 * GiB);
    check(tp_full.want_bytes >= 35 * GiB && !tp_full.copy_back,
          "high-coverage (>=85%) host tier disables copy_back");
    // 9c. 32 GiB host reserves 8 GiB (host_total / 4) and enables copy_back; 16 GiB disables cleanly if below min:
    const auto tp_32 = ds41_plan_host_tier(24 * GiB, 32 * GiB, 40 * GiB, 80 * GiB, 2, 2, 2 * GiB);
    check(tp_32.reserve_bytes == 8 * GiB && tp_32.want_bytes == 8 * GiB && tp_32.copy_back,
          "32 GiB machine reserves 8 GiB and builds exclusive copy-back tier");
    const auto tp_16 = ds41_plan_host_tier(9 * GiB, 16 * GiB, 40 * GiB, 80 * GiB, 2, 2, 2 * GiB);
    check(tp_16.want_bytes == 0, "16 GiB machine below min_bytes cleanly disables host tier");
    // 9d. 4-GPU single-node and 2-node multi-node share correctly:
    const auto tp_4g = ds41_plan_host_tier(96 * GiB, 128 * GiB, 30 * GiB, 100 * GiB, 4, 4, 2 * GiB);
    check(tp_4g.want_bytes == 24 * GiB, "4-GPU single-node splits proportionally by rank_experts / model_experts");
    const auto tp_mn = ds41_plan_host_tier(96 * GiB, 128 * GiB, 30 * GiB, 100 * GiB, 2, 4, 2 * GiB);
    check(tp_mn.want_bytes == 30 * GiB, "multi-node divides local RAM by local_ranks and caps at rank_experts");
    // 9e. Dynamic split slot estimation across 16/24/48/80 GB GPU clusters:
    const uint64_t non_exp = 11 * GiB;
    const uint64_t slot_sum = 250 * (uint64_t(1) << 20);  // 250 MiB across all layers for 1 slot/layer
    check(ds41_estimate_split_slots(27 * GiB, non_exp, slot_sum, 6, 384) == 65, "16 GB cluster estimates ~65 slots");
    check(ds41_estimate_split_slots(42 * GiB, non_exp, slot_sum, 6, 384) == 126, "24 GB cluster estimates ~126 slots");
    check(ds41_estimate_split_slots(150 * GiB, non_exp, slot_sum, 6, 384) == 384, "80 GB cluster clamps at n_experts");
    check(ds41_estimate_split_slots(0, non_exp, slot_sum, 6, 384) == 128, "zero budget falls back to 128 slots");
    // 9f. Prefill window limit: 8192 with wide banks+host tier or ample free headroom; 4096 when small/no-tier borrows:
    auto lin_work = [](int w) -> size_t { return size_t(w) * (256u << 10); };  // 256 KiB/tok -> 4096=1G, 8192=2G
    check(ds41_prefill_window_limit(409600, 0, 64, lin_work, true, 120) == 8192,
          "wide banks + host tier allow 8192-token 1-pass prefill");
    check(ds41_prefill_window_limit(409600, 0, 64, lin_work, false, 120) == 4096,
          "without host tier, borrowed prefill caps at 4096 tokens");
    check(ds41_prefill_window_limit(409600, 0, 64, lin_work, true, 64) == 4096,
          "small (<96 slot) banks cap borrowed prefill at 4096 tokens");
    check(ds41_prefill_window_limit(409600, 2 * GiB, 64, lin_work, false, 384) == 8192,
          "large free headroom allows 8192-token prefill without borrowing");
}
}  // namespace

int main() {
    test_budget_and_window();
    test_candidate_stride();
    test_unbuilt_borrow_selection();
    test_hot_preserving_prefill_lots();
    test_merge_refill();
    test_ledger_survives_moved_borrow();
    test_tail_hot_across_windows();
    test_slot_weights();
    test_adaptive_heat_policy();
    if (failures) return 1;
    std::puts("ds41_plan: ok");
    return 0;
}
