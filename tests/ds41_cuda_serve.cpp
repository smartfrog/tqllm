// DeepSeek-V4.1 CUDA engine as the server drives it: chunked prefill, client sampling, idle drain, and layer-major
// prefill on lent expert banks with a cancel at every prefill check. Part of test-ds41-cuda-parity (fixture from
// ds41_ref.cpp).
#include "ds41_config.hpp"
#include "ds41_cuda.hpp"
#include "engine.hpp"
#include "gguf.hpp"
#include "prefill_observer.hpp"

#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace tqllm;

namespace {

int g_failures = 0;
void check(bool ok, const std::string & what) {
    if (!ok) {
        std::cerr << "FAIL: " << what << "\n";
        ++g_failures;
    }
}

void test_chunked_prefill_and_sampling(const std::string &iq_path) {
    // Chunked prefill + client sampling + drain_idle tests on the IQ fixture.
    const auto giq = gguf_open(iq_path);
    const auto ciq = ds41_parse_config(giq);
    auto eng = make_ds41_engine(giq, ciq, 512, {0, uint32_t(ciq.n_layer)}, {}, 0, true, 0, nullptr, false);
    auto ref = make_ds41_engine(giq, ciq, 512, {0, uint32_t(ciq.n_layer)}, {}, 0, true, 0, nullptr, false);
    check(eng->has_chunked_prefill(), "single-GPU DS41 exposes v3 chunked prefill");
    ds41_set_prefill_window(*eng, 128);
    ds41_set_prefill_window(*ref, 128);
    std::vector<uint32_t> prompt(270);
    for (size_t i = 0; i < prompt.size(); ++i) prompt[i] = uint32_t((i * 5 + 3) % ciq.vocab);
    eng->set_ignore_eos(true);
    ref->set_ignore_eos(true);
    eng->spec_prefill_begin(prompt, 6, 0);
    int steps = 0;
    while (eng->spec_prefill_step()) ++steps;
    check(steps == 2, "chunked prefill splits 270 tokens into 3 windows of 128 (2 intermediate steps)");
    while (eng->spec_advance()) {}
    const auto got_chunked = eng->spec_finish(nullptr);
    const auto want_mono = ref->generate_spec(prompt, 6, 0, nullptr);
    check(got_chunked == want_mono, "spec_prefill_begin/step matches spec_begin bit-for-bit");
    eng->drain_idle();

    // Mid-prefill abort cleanly resets session so next request succeeds.
    eng->spec_prefill_begin(prompt, 4, 0);
    check(eng->spec_prefill_step(), "first window leaves more chunks pending");
    eng->spec_abort(0);
    const auto after_abort = eng->generate_spec(prompt, 6, 0, nullptr);
    check(after_abort == want_mono, "request after mid-prefill spec_abort matches reference");

    // Sampling respects temperature/seed (reproducible) and penalties (repeat/presence/frequency).
    eng->set_sampling(1.2f, 0.95f, 8, 12345ull, 0.0f);
    eng->set_penalties(1.0f, 0.0f);
    const auto s1 = eng->generate_spec(prompt, 10, 0, nullptr);
    eng->set_sampling(1.2f, 0.95f, 8, 12345ull, 0.0f);
    const auto s2 = eng->generate_spec(prompt, 10, 0, nullptr);
    check(s1 == s2 && s1.size() == 10, "sampling is deterministic for identical seed");
    eng->set_sampling(1.2f, 0.95f, 8, 99999ull, 0.0f);
    const auto s3 = eng->generate_spec(prompt, 10, 0, nullptr);
    check(s3 != s1, "different sampling seeds change sampled tokens");
    // step() is the greedy API (Engine::step, Model::generate) even while a client's sampling is set.
    {
        const std::vector<uint32_t> head(prompt.begin(), prompt.begin() + 39);
        eng->prefill_state(head, 0);
        ref->prefill_state(head, 0);
        uint32_t a = prompt[39], b = prompt[39];
        bool same = true;
        for (uint32_t p = 39; p < 45; ++p) {
            a = eng->step(a, p, true, nullptr);
            b = ref->step(b, p, true, nullptr);
            same = same && a == b;
        }
        check(same, "step() stays greedy after set_sampling");
    }
    // Penalties are sampling options: at temperature 0 the output stays the plain greedy one.
    eng->set_sampling(0.0f, 1.0f, 0, 0ull, 100.0f);
    eng->set_penalties(1.5f, 1.0f);
    const auto sp = eng->generate_spec(prompt, 4, 0, nullptr);
    check(sp == std::vector<uint32_t>(want_mono.begin(), want_mono.begin() + 4),
          "temperature 0 ignores penalties (greedy output)");
}

// Layer-major prefill with every bank lent, as on a 24 GB card with a long prompt: a cold request computes the unbuilt
// layers on temporary banks, a warm one lends its built banks through the ledger and refills them afterwards. A cancel
// at any prefill check (between two lots of a temporary bank too) leaves an engine whose next request is unchanged.
void test_cuda_borrow_and_cancel(const std::string &iq_path) {
    const auto g = gguf_open(iq_path);
    const auto cfg = ds41_parse_config(g);
    const LayerRange range{0, uint32_t(cfg.n_layer)};
    const size_t one_slot = size_t(cfg.ff_exp) * (2 * 52 + 68);
    const size_t full = size_t(cfg.n_layer) * size_t(cfg.n_experts) * one_slot;
    auto ref = make_ds41_engine(g, cfg, 512, range, {}, full, true, 0, nullptr, false);
    auto eng = make_ds41_engine(g, cfg, 512, range, {}, full, true, 0, nullptr, false);
    for (Engine *e : {ref.get(), eng.get()}) {
        ds41_set_prefill_window(*e, 128);
        e->set_ignore_eos(true);
    }
    std::vector<uint32_t> prompt(200);
    for (size_t i = 0; i < prompt.size(); ++i) prompt[i] = uint32_t((i * 11 + i / 3 + 7) % cfg.vocab);
    const auto want = ref->generate_spec(prompt, 4, 0, nullptr);
    std::vector<int> planned(cfg.n_layer);
    for (int l = 0; l < int(cfg.n_layer); ++l) planned[size_t(l)] = ds41_bank_capacity(*ref, l);
    check(planned[0] > int(cfg.n_experts_used), "full banks hold more experts than one temporary bank");
    auto banks_at_plan = [&] {
        for (int l = 0; l < int(cfg.n_layer); ++l) {
            const int cap = ds41_bank_capacity(*eng, l);
            if (cap && cap != planned[size_t(l)]) return false;
        }
        return true;
    };

    const int temp = int(cfg.n_experts_used);  // temporary banks smaller than the planned ones: several lots per layer
    ds41_force_prefill_borrow(*eng, true, temp);
    check(eng->generate_spec(prompt, 4, 0, nullptr) == want, "cold prefill on temporary banks keeps greedy tokens");
    check(eng->generate_spec(prompt, 4, 0, nullptr) == want, "warm banks lent through the ledger keep greedy tokens");

    // The first token is streamed before the lent banks are rebuilt (time to first token = the prefill's).
    {
        int calls = 0, banks_at_hook = -1;
        std::vector<uint32_t> first;
        eng->set_first_token_hook([&] {
            ++calls;
            first = eng->spec_tokens(0);
            banks_at_hook = 0;
            for (int l = 0; l < int(cfg.n_layer); ++l) banks_at_hook += ds41_bank_capacity(*eng, l) > 0;
        });
        eng->spec_begin(prompt, 4, 0);
        eng->set_first_token_hook(nullptr);
        int banks_after = 0;
        for (int l = 0; l < int(cfg.n_layer); ++l) banks_after += ds41_bank_capacity(*eng, l) > 0;
        while (eng->spec_advance()) {}
        check(calls == 1 && first.size() == 1 && first[0] == want[0], "first-token hook sees the first token once");
        check(banks_at_hook == 0 && banks_after > 0, "first-token hook runs before the lent banks are rebuilt");
        check(eng->spec_finish(nullptr) == want, "request with a first-token hook keeps greedy tokens");
    }

    // generate_spec is one lockstep call on every rank: a hook error surfaces only after the whole generation ran, and
    // the engine serves the next request unchanged.
    {
        int hook_calls = 0;
        eng->set_first_token_hook([&] { ++hook_calls; throw std::runtime_error("client gone"); });
        bool threw = false;
        try {
            (void)eng->generate_spec(prompt, 4, 0, nullptr);
        } catch (const std::runtime_error &e) {
            threw = std::string(e.what()) == "client gone";
        }
        eng->set_first_token_hook(nullptr);
        // the three decode steps ran: the state continues right after them
        bool continues = true;
        try {
            (void)eng->step(want[3], uint32_t(prompt.size()) + 3, true, nullptr);
        } catch (const std::exception &) {
            continues = false;
        }
        check(threw && hook_calls == 1 && continues, "generate_spec raises a first-token hook error after the generation");
        check(eng->generate_spec(prompt, 4, 0, nullptr) == want, "request after a hook error keeps greedy tokens");
    }

    int checks = 0;
    {
        PrefillCancellation count([&] { ++checks; return false; });
        (void)eng->generate_spec(prompt, 1, 0, nullptr);
    }
    check(checks > 2 * int(cfg.n_layer), "borrowed prefill polls the cancel between lots");
    for (int k = 1; k <= checks; ++k) {
        int seen = 0;
        bool cancelled = false;
        try {
            PrefillCancellation cancel([&] { return ++seen == k; });
            (void)eng->generate_spec(prompt, 1, 0, nullptr);
        } catch (const PrefillCancelled &) {
            cancelled = true;
        }
        check(cancelled, "a cancel at any prefill check stops the borrowed prefill");
        check(banks_at_plan(), "a cancel never leaves a layer on its temporary bank");
        ds41_force_prefill_borrow(*eng, k % 2 == 0, temp);  // the next request with and without lending
        check(eng->generate_spec(prompt, 4, 0, nullptr) == want, "request after a cancel at a prefill check is unchanged");
        ds41_force_prefill_borrow(*eng, true, temp);
    }
    check(banks_at_plan(), "banks are back at their planned size after the requests");
}

}  // namespace

int ds41_cuda_serve_tests(const std::string &iq_path) {
    test_chunked_prefill_and_sampling(iq_path);
    test_cuda_borrow_and_cancel(iq_path);
    return g_failures;
}
