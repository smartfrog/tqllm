#include "fitq_reference.hpp"
#include "fitq_fixture.hpp"
#include "fn_moe_a8.hpp"
#include "tq3_expert_cache.hpp"

#include <array>
#include <cstdio>
#include <cstdlib>
#include <fstream>

void check_fitq_load_guard() {
    const fitq_test::TempFolder root;
    const auto model = root.path / "fitq";
    const fitq_test::Qwen4Fixture fixture(model, root.path / "hf");
    auto path = model.string();
    char * argv[] = {nullptr, nullptr, path.data()};
    { const Checkpoint valid(3, argv); }
    tqllm::patch_weight_format(GGML_FITQ_EXPS, [](std::unique_ptr<WeightFormat>) { return nullptr; });
    fitq_test::refuses("GGML_FITQ_EXPS", [&] { const Checkpoint rejected(3, argv); });
}

void check_fitq_head_width() {
    const fitq_test::TempFolder root;
    constexpr int hidden = 256;
    for (const size_t width : {hidden, hidden - 1, hidden + 1, 128, 512}) {
        const auto model = root.path / ("fitq-" + std::to_string(width));
        const fitq_test::Qwen4Fixture fixture(model, root.path / ("hf-" + std::to_string(width)), width);
        auto path = model.string();
        char * argv[] = {nullptr, nullptr, path.data()};
        const auto preload = [&] {
            Checkpoint cp(3, argv);
            cp.resident = true;
            cp.preload_fitq_mats();
            if (width == hidden) {
                const auto & head = cp.head_resident().m;
                fitq_test::check(head.cols == hidden && head.rows == 512, "correct FITQ head did not preload");
            }
        };
        if (width == hidden) {
            preload();
        } else {
            std::string error = "FITQ: invalid cols";
            if (width % 16)
                error = "tensors.lm_head.weight.shape: " + error + " (head width " +
                        std::to_string(width) + " must be a multiple of 16)";
            fitq_test::refuses(error, preload);
            std::printf("Head width %zu: %s\n", width, error.c_str());
        }
    }

    // Verify load_folder_mtp, MTP gate-input preload, FITQ draft_head slicing/argmax, and park/unpark Meta repointing.
    const auto mtp_model = root.path / ("fitq-" + std::to_string(hidden));
    const auto vocab_path = root.path / "draft_vocab.txt";
    const std::vector<int> draft_ids{511, 0, 17, 5, 255, 3, 128, 42, 9};
    {
        std::ofstream out(vocab_path);
        out << "llama-mtp-vocab-v1 512 " << draft_ids.size() << "\n";
        for (int id : draft_ids) out << id << "\n";
    }
    setenv("TQFN_DRAFT_VOCAB", vocab_path.c_str(), 1);
    auto path = mtp_model.string();
    char * argv[] = {nullptr, nullptr, path.data()};
    Checkpoint cp(3, argv, /*load_folder_mtp=*/true);
    cp.resident = true;
    fitq_test::check(cp.has_mtp, "FITQ load_folder_mtp did not expose MTP block");
    cp.preload_fitq_mats();
    cp.preload_fitq_gate_inputs();
    fitq_test::check(!cp.fitq_gate_input(cp.config.layers).meta, "synthetic fixture experts use distinct signs");

    std::vector<float> h_in(hidden);
    for (int i = 0; i < hidden; ++i) h_in[i] = float((i % 19) - 9) * 0.125f;
    ::Device<float> d_in(hidden);
    d_in.put(h_in);
    const auto full_logits = cp.head_logits_device(d_in.p, 1);
    fitq_test::check(full_logits.size() == 512, "FITQ head_logits_device row count");
    int expected_draft = draft_ids[0];
    float best_logit = full_logits[draft_ids[0]];
    for (int id : draft_ids) {
        if (full_logits[id] > best_logit) {
            best_logit = full_logits[id];
            expected_draft = id;
        }
    }
    float conf_before = 0.f;
    const int got_draft = cp.draft_head_argmax_device(d_in.p, 1, &conf_before);
    fitq_test::check(got_draft == expected_draft && conf_before > 0.f && conf_before <= 1.f,
                     "FITQ draft_head_argmax_device disagrees with full head");
    ::Device<__half> d_hin(hidden);
    ::Device<float> d_logits(draft_ids.size());
    ::Device<uint32_t> d_pack(2 + tqllm_cuda::kFnSoftmaxPeakScratch);
    cp.draft_head_argmax_into(d_in.p, 1, d_hin.p, d_logits.p, d_pack.p);
    const auto pack_host = d_pack.get();
    fitq_test::check(int(pack_host[0]) == expected_draft, "FITQ draft_head_argmax_into dmap mismatch");

    // Parking and unparking FITQ heads must repoint Mat::meta alongside p and aux.
    const size_t parked = cp.park_heads();
    fitq_test::check(parked > 0, "FITQ park_heads freed zero bytes");
    cp.unpark_heads();
    const auto logits_after = cp.head_logits_device(d_in.p, 1);
    fitq_test::check(logits_after == full_logits, "FITQ head_logits_device changed after park/unpark");
    float conf_after = 0.f;
    const int draft_after = cp.draft_head_argmax_device(d_in.p, 1, &conf_after);
    fitq_test::check(draft_after == expected_draft && conf_after == conf_before,
                     "FITQ draft_head_argmax_device changed after park/unpark");
    std::puts("FITQ MTP preload, draft_head argmax and park/unpark meta repoint passed");
}

void check_fitq_shared_gate(const char * dir, tqllm::MixedExpertCache & cache,
                            const std::filesystem::path & golden, int h, int inner) {
    using namespace fitq_reference;
    std::string source(dir);
    char * argv[] = {nullptr, nullptr, source.data()};
    Checkpoint cp(3, argv, /*load_folder_mtp=*/true);
    cp.preload_fitq_gate_inputs();
    const Mat signs = cp.fitq_gate_input(0);
    check(signs.meta && signs.cols == h, "L0 shared gate signs were not preloaded");
    const Mat mtp_signs = cp.fitq_gate_input(cp.config.layers);
    check(cp.has_mtp && mtp_signs.meta && mtp_signs.cols == h, "MTP layer shared gate signs were not preloaded");
    const std::string a8 = "a8__moe_l0_experts_0_160__";
    const auto bits = read<uint16_t>(golden / (a8 + "shared.x.bf16.bin"));
    std::vector<float> input(bits.size());
    std::transform(bits.begin(), bits.end(), input.begin(), bf16);
    ::Device<float> x(h), eg(2 * inner), eu(2 * inner);
    ::Device<int> slots(2), dg(2 * inner), du(2 * inner);
    x.put(input);
    slots.put(cache.prepare(0, {0, 160}));
    const tqllm::fitq::ExpertRoutes routes{slots.p, nullptr, nullptr, 1, 2};
    const auto sums = read<int>(golden / (a8 + "shared.sum_a_seg128.i32.bin"));
    const int bias = 128 * std::accumulate(sums.begin(), sums.end(), 0);

    size_t changed_integer = 0, changed_output = 0;
    for (const bool zero_signs : {false, true}) {
        if (zero_signs) {
            FitqSlot hdr;
            ck(cudaMemcpy(&hdr, signs.meta, sizeof hdr, cudaMemcpyDeviceToHost));
            check(hdr.sign_bytes > 0, "L0 shared gate sign table is empty");
            ck(cudaMemset(static_cast<char *>(const_cast<void *>(signs.meta)) + sizeof hdr, 0, hdr.sign_bytes));
        }
        const FnGateA8 shared(signs, x.p, 1);
        for (auto * y : {eg.p, eu.p}) ck(cudaMemset(y, 0xff, 2 * inner * sizeof(float)));
        for (auto * d : {dg.p, du.p}) ck(cudaMemset(d, 0, 2 * inner * sizeof(int)));
        tqllm::fitq::expert_gateup_a8(cache.gate(), cache.up(), inner, x.p, routes,
                                     {eg.p, dg.p}, {eu.p, du.p}, false, nullptr, nullptr, shared.act);
        const std::array values{eg.get(), eu.get()};
        const std::array dots{dg.get(), du.get()};
        for (int a = 0; a < 2; ++a) {
            const int expert = a * 160;
            const auto stem = a8 + "e" + std::to_string(expert) + "__gate_up";
            const auto oracle = read<float>(golden / (stem + ".y.f32.bin"));
            const auto acc = read<int>(golden / (stem + ".acc.i32.bin"));
            check(oracle.size() == size_t(2 * inner) && acc.size() == oracle.size(), stem + ": oracle dimensions");
            const double peak = std::abs(*std::max_element(oracle.begin(), oracle.end(),
                [](float u, float v) { return std::abs(u) < std::abs(v); }));
            double error = 0;
            for (int p = 0; p < 2; ++p) {
                for (int r = 0; r < inner; ++r) {
                    const bool exact = dots[p][a * inner + r] + bias == acc[p * inner + r];
                    const auto value = values[p][a * inner + r];
                    check(std::isfinite(value), stem + ": non-finite result");
                    const double diff = std::abs(double(value) - oracle[p * inner + r]);
                    if (zero_signs) {
                        changed_integer += !exact;
                        changed_output += diff > 7e-7 * peak;
                    } else {
                        check(exact, stem + ": shared integer product");
                        error = std::max(error, diff);
                    }
                }
            }
            if (!zero_signs) {
                check(error <= 7e-7 * peak, stem + ": shared FP32 epilogue");
                std::printf("L0 e%d shared gate_up: integer bit-exact, FP32 %.3g max/peak\n", expert, error / peak);
            }
        }
    }
    check(changed_integer > 0 && changed_output > 0, "zeroed L0 shared signs must fail the golden comparison");
    std::printf("L0 zeroed shared signs rejected by oracle: %zu integer dots, %zu FP32 rows differ\n",
                changed_integer, changed_output);

    // Reload clean L0 signs and verify fused ff=512 (rot_in=512) MoE + dedup matches the 3-step BF16 path bit-for-bit.
    Checkpoint cp2(3, argv);
    cp2.preload_fitq_gate_inputs();
    const FnGateA8 clean_shared(cp2.fitq_gate_input(0), x.p, 1);
    const auto s0 = cache.prepare(0, {0, 160});
    constexpr int DS = tqllm_cuda::kDedupStride, DC = tqllm_cuda::kDedupCols;
    std::vector<int> h_dedup(2 * DS, -1);
    for (int i = 0; i < 2; ++i) {
        h_dedup[i * DS] = s0[i]; h_dedup[i * DS + 1] = 1;
        h_dedup[i * DS + 2] = 0; h_dedup[i * DS + 2 + DC] = i;
    }
    ::Device<int> d_dedup(h_dedup.size());
    d_dedup.put(h_dedup);
    ::Device<__nv_bfloat16> ref_g(2 * inner), ref_u(2 * inner), ref_ed(2 * h), fused_ed(2 * h);
    ::Device<__half> ref_ax(2 * inner);
    const tqllm::fitq::ExpertRoutes flat_r{slots.p, nullptr, nullptr, 1, 2};
    const tqllm::fitq::ExpertRoutes dedup_r{slots.p, nullptr, nullptr, 1, 2, 0, 0, d_dedup.p, 2};
    tqllm::fitq::expert_gateup_a8(cache.gate(), cache.up(), inner, x.p, flat_r, {ref_g.p}, {ref_u.p}, true, nullptr, nullptr, clean_shared.act);
    tqllm_cuda::fn_swiglu_bf16_h_slots(ref_g.p, ref_u.p, ref_ax.p, slots.p, 2, inner, nullptr);
    tqllm::fitq::expert_down_a8(cache.down(), h, ref_ax.p, flat_r, {ref_ed.p}, true, nullptr);
    const auto exp_ed = ref_ed.get();
    for (const auto & r : {flat_r, dedup_r}) {
        ck(cudaMemset(fused_ed.p, 0xff, fused_ed.count * sizeof(__nv_bfloat16)));
        check(fn_moe_a8(cache.gate(), cache.up(), cache.down(), x.p, r, inner, clean_shared.act, fused_ed.p),
              "fn_moe_a8 returned false");
        const auto got_ed = fused_ed.get();
        check(std::memcmp(got_ed.data(), exp_ed.data(), exp_ed.size() * sizeof(__nv_bfloat16)) == 0,
              "L0 fused ff=512 MoE output differs from 3-step reference");
    }
    std::puts("L0 fused ff=512 MoE (flat + dedup) matches 3-step BF16 reference bit-for-bit");
}
