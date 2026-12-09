#include "fitq.hpp"
#include "fitq_fixture.hpp"
#include "fitq_packed_experts.hpp"
#include "fitq_reference.hpp"
#include "qwen4exp_kernels.cuh"

#include <array>
#include <cstdio>
#include <cstdlib>

void check_fitq_shared_gate(const char *, tqllm::MixedExpertCache &, const std::filesystem::path &, int, int);

namespace {
using namespace fitq_reference;
using namespace tqllm::fitq;

constexpr int hidden = 256, ff = 128, experts = 5;

template<class T>
struct Device {
    T * p = nullptr;
    explicit Device(size_t n) { check_cuda(cudaMalloc(&p, n * sizeof(T))); }
    ~Device() { cudaFree(p); }
    Device(const Device &) = delete;
    Device & operator=(const Device &) = delete;
    void put(std::span<const T> x) { check_cuda(cudaMemcpy(p, x.data(), x.size_bytes(), cudaMemcpyHostToDevice)); }
    std::vector<T> get(size_t n) {
        std::vector<T> x(n);
        check_cuda(cudaMemcpy(x.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
        return x;
    }
};

std::vector<float> inputs(size_t n) {
    std::vector<float> out(n);
    uint32_t state = 0x12345678;
    for (auto & x : out) {
        state = 1664525u * state + 1013904223u;
        x = float(int(state >> 16) - 32768) / 32641.f;
    }
    return out;
}

std::vector<char> expert_payload(int code, int max_code, int rows, int cols, int seed) {
    FitqMat hdr;
    hdr.code = code;
    hdr.rows = rows;
    hdr.cols = cols;
    hdr.rot_in_log2 = std::countr_zero(unsigned(cols));
    hdr.rot_out_log2 = 7;
    hdr.flags = 3;
    hdr.sign_bytes = cols / 8;
    hdr.row_scale_bytes = 2 * rows;
    hdr.out_sign_bytes = rows / 8;
    hdr.unit = 0.125f + seed / 128.f;
    hdr.centre = 127.75f + seed / 16.f;
    if (code == 7) { hdr.unit = 1.f; hdr.centre = 128.f; }
    uint64_t block, bytes, max_bytes;
    check(gguf_block_layout(GGML_FITQ_T2 + code, block, bytes) &&
          gguf_block_layout(GGML_FITQ_T2 + max_code, block, max_bytes), "test expert block layout");
    const size_t tiles = size_t(rows) * cols / block;
    hdr.stream_bytes = tiles * bytes;
    const size_t prefix = sizeof hdr + hdr.sign_bytes + hdr.row_scale_bytes + hdr.out_sign_bytes;
    hdr.slot_bytes = (prefix + tiles * max_bytes + 63) & ~size_t(63);
    std::vector<char> out(hdr.slot_bytes);
    std::memcpy(out.data(), &hdr, sizeof hdr);
    uint32_t state = seed + 1u;
    auto fill = [&](size_t offset, size_t count) {
        for (size_t i = 0; i < count; ++i) {
            state = 1664525u * state + 1013904223u;
            out[offset + i] = char(state >> 24);
        }
    };
    fill(sizeof hdr, hdr.sign_bytes);
    const uint16_t scale = 0x3000 + 16 * seed;
    for (int r = 0; r < rows; ++r)
        std::memcpy(out.data() + sizeof hdr + hdr.sign_bytes + 2 * r, &scale, sizeof scale);
    fill(prefix - hdr.out_sign_bytes, hdr.out_sign_bytes + hdr.stream_bytes);
    return out;
}

void check_external_pack(const MixedExpertCache::Source & source) {
    const fitq_test::TempFolder temp;
    const auto path = (temp.path / "experts.pack").string();
    using Field = uint32_t FitqSlot::*;
    const auto write = [&](Field field, bool bad_code = false) {
        write_packed_experts(path, 1, experts, false, [&](int l, int e) {
            auto parts = repack_expert(source(l, e), hidden, ff, false);
            if (e == experts - 1 && (field || bad_code)) {
                FitqSlot hdr;
                std::memcpy(&hdr, parts[4].data(), sizeof hdr);
                if (field) hdr.*field = UINT32_MAX;
                if (bad_code) hdr.code = 8;
                std::memcpy(parts[4].data(), &hdr, sizeof hdr);
            }
            return parts;
        });
    };
    const auto validate = [&] {
        const auto pack = open_packed(path);
        const std::span<const char> bytes(pack.map, pack.bytes);
        try {
            validate_fitq_pack(pack, bytes, 0, hidden, ff, source);
        } catch (...) {
            munmap(const_cast<char *>(pack.map), pack.bytes);
            throw;
        }
        munmap(const_cast<char *>(pack.map), pack.bytes);
    };
    write(nullptr);
    validate();
    for (const auto & [field, name] : {std::pair<Field, const char *>{&FitqSlot::rows, "rows"},
                                       {&FitqSlot::sign_bytes, "sign_bytes"}, {&FitqSlot::slot_bytes, "slot_bytes"},
                                       {nullptr, "code"}}) {
        write(field, !field);
        std::string error;
        try { validate(); } catch (const std::runtime_error & e) { error = e.what(); }
        check(error.find("expert 4 down") != std::string::npos && error.find(name) != std::string::npos,
              "external pack did not refuse " + std::string(name) + ": " + error);
    }
    std::puts("fitq-expert-bank: valid external pack accepted; bad rows, stream offset, slot_bytes and code refused");
}

void check_bank() {
    std::array<std::array<std::vector<char>, 3>, experts> data;
    for (int e = 0; e < experts; ++e) {
        data[e][0] = expert_payload(2 + e, 6, ff, hidden, e);
        data[e][1] = expert_payload(e == experts - 1 ? 7 : 2 + e, 7, ff, hidden, e + experts);
        data[e][2] = expert_payload(6 - e, 6, hidden, ff, e + 2 * experts);
    }
    auto source = [&](int, int id) {
        std::array<ExpertPayload, 3> out{};
        for (int p = 0; p < 3; ++p) out[p] = {GGML_FITQ_EXPS, {data[id][p].data(), data[id][p].size()}};
        return out;
    };
    check_external_pack(source);
    MixedExpertCache cache(1, experts, hidden, ff, experts, 16u << 20, source, nullptr);
    constexpr int n = 35, A = n * experts;
    std::vector<int> ids(A);
    for (int a = 0; a < A; ++a) ids[a] = (a + a / experts) % experts;
    const auto slots = cache.prepare(0, ids);
    const auto layout = cache.bank_layout(0);
    const size_t bytes = data[0][0].size() + data[0][1].size() + data[0][2].size();
    check(layout.block == bytes && cache.stats().device_bytes == experts * bytes, "padded FITQ bank size");
    const auto * f = expert_weight_format(GGML_FITQ_EXPS);
    check(f && f->has_expert_matvec() && f->u4h_id() == -1, "FITQ bank format");
    const auto x = inputs(n * hidden);
    const auto down_x = inputs(A * ff);
    std::vector<__half> half(A * ff);
    std::transform(down_x.begin(), down_x.end(), half.begin(), [](float v) { return __float2half_rn(v); });
    Device<float> dx(x.size()), eg(A * ff), eu(A * ff), ed(A * hidden);
    Device<__half> ax(half.size());
    dx.put(x); ax.put(half);
    Device<int> dev_slots(A), counts(experts), groups(A);
    dev_slots.put(slots);
    std::vector<int> count(experts), grouped(A);
    for (int a = 0; a < A; ++a) grouped[slots[a] * n + count[slots[a]]++] = a;
    counts.put(count); groups.put(grouped);
    const ExpertRoutes flat{dev_slots.p, nullptr, nullptr, n, experts};
    const ExpertRoutes wide{nullptr, counts.p, groups.p, n, experts, experts, n};
    auto products = [&](MixedExpertCache & bank, const ExpertRoutes & routes) {
        expert_gateup_a8(bank.gate(), bank.up(), ff, dx.p, routes, {eg.p}, {eu.p}, false, nullptr);
        expert_down_a8(bank.down(), hidden, ax.p, routes, {ed.p}, false, nullptr);
    };
    products(cache, flat);
    const std::array expected{eg.get(A * ff), eu.get(A * ff), ed.get(A * hidden)};
    const auto same = [](std::span<const float> a, std::span<const float> b) {
        return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size_bytes()) == 0;
    };
    auto poison = [&] {
        // All-one float bits are NaN; never compare a previous launch's results.
        check_cuda(cudaMemset(eg.p, 0xff, A * ff * sizeof(float)));
        check_cuda(cudaMemset(eu.p, 0xff, A * ff * sizeof(float)));
        check_cuda(cudaMemset(ed.p, 0xff, A * hidden * sizeof(float)));
        check_cuda(cudaDeviceSynchronize());
    };
    poison();
    products(cache, wide);
    check(same(eg.get(A * ff), expected[0]) && same(eu.get(A * ff), expected[1]) &&
          same(ed.get(A * hidden), expected[2]), "FITQ 32-column tiles differ from decode");
    {
        constexpr int DC = 8, DS = 18;
        std::vector<int> dedup_host(size_t(A) * DS, -1);
        std::vector<int> open_at(experts, -1);
        int ng = 0;
        for (int a = 0; a < A; ++a) {
            const int sl = slots[a];
            int & at = open_at[sl];
            if (at < 0 || dedup_host[size_t(at) * DS + 1] == DC) {
                at = ng++;
                dedup_host[size_t(at) * DS] = sl;
                dedup_host[size_t(at) * DS + 1] = 0;
            }
            int * e = dedup_host.data() + size_t(at) * DS;
            const int col = e[1]++;
            e[2 + col] = a / experts;
            e[2 + DC + col] = a;
        }
        Device<int> dev_dedup(dedup_host.size());
        dev_dedup.put(dedup_host);
        const ExpertRoutes dedup_routes{dev_slots.p, nullptr, nullptr, n, experts, 0, 0, dev_dedup.p, A};
        poison();
        products(cache, dedup_routes);
        check(same(eg.get(A * ff), expected[0]) && same(eu.get(A * ff), expected[1]) &&
              same(ed.get(A * hidden), expected[2]), "FITQ dedup decode differs from flat decode");

        // Verify fused gate/up epilogue + SwiGLU + down A8 matches the 3-kernel path bit-for-bit.
        Device<__nv_bfloat16> ref_g(A * ff), ref_u(A * ff), ref_ed(A * hidden), fused_ed(A * hidden);
        Device<__half> ref_ax(A * ff);
        expert_gateup_a8(cache.gate(), cache.up(), ff, dx.p, flat, {ref_g.p}, {ref_u.p}, true, nullptr);
        tqllm_cuda::fn_swiglu_bf16_h_slots(ref_g.p, ref_u.p, ref_ax.p, dev_slots.p, A, ff, nullptr);
        expert_down_a8(cache.down(), hidden, ref_ax.p, flat, {ref_ed.p}, true, nullptr);
        const auto expected_bf16 = ref_ed.get(A * hidden);
        for (const auto & r : {flat, dedup_routes}) {
            check_cuda(cudaMemset(fused_ed.p, 0xff, A * hidden * sizeof(__nv_bfloat16)));
            expert_moe_a8_fused(cache.gate(), cache.up(), cache.down(), ff, hidden, dx.p, r, fused_ed.p,
                                nullptr, nullptr, nullptr, {}, nullptr);
            const auto got = fused_ed.get(A * hidden);
            check(std::memcmp(got.data(), expected_bf16.data(), got.size() * sizeof(__nv_bfloat16)) == 0,
                  "FITQ fused MoE decode differs from 3-step reference");
        }
    }
    {
        Device<char> scratch(expert_a8_bytes(hidden, A, true));
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        check_cuda(cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeThreadLocal));
        expert_gateup_a8(cache.gate(), cache.up(), ff, dx.p, flat, {eg.p}, {eu.p}, false, cudaStreamPerThread, scratch.p);
        expert_down_a8(cache.down(), hidden, ax.p, flat, {ed.p}, false, cudaStreamPerThread, scratch.p);
        check_cuda(cudaStreamEndCapture(cudaStreamPerThread, &graph));
        check_cuda(cudaGraphInstantiate(&exec, graph, 0));
        for (int i = 0; i < 2; ++i) {
            poison();
            check_cuda(cudaGraphLaunch(exec, cudaStreamPerThread));
            check_cuda(cudaStreamSynchronize(cudaStreamPerThread));
            check(same(eg.get(A * ff), expected[0]) && same(eu.get(A * ff), expected[1]) &&
                  same(ed.get(A * hidden), expected[2]), "FITQ graph replay differs from decode");
        }
        check_cuda(cudaGraphExecDestroy(exec));
        check_cuda(cudaGraphDestroy(graph));
    }
    for (int p = 0; p < 3; ++p) {
        const int rows = p == 2 ? hidden : ff, cols = p == 2 ? ff : hidden;
        Device<float> in(n * cols), out(n * rows);
        for (int e = 0; e < experts; ++e) {
            auto raw = data[e][p];
            Payload payload({raw.data(), raw.size()});
            auto hdr = payload.hdr;
            const auto used = sizeof hdr + hdr.sign_bytes + hdr.row_scale_bytes + hdr.out_sign_bytes + hdr.stream_bytes;
            raw.resize(used);
            hdr.slot_bytes = 0;
            std::memcpy(raw.data(), &hdr, sizeof hdr);
            Device<char> storage(used + 15);
            const auto * dense = weight_format(GGML_FITQ_T2 + hdr.code);
            const auto m = dense->load(raw, rows, cols, [&](const void * from, size_t bytes) {
                storage.put({static_cast<const char *>(from), bytes});
                return storage.p;
            }, nullptr);
            std::vector<float> token(size_t(n) * cols);
            std::vector<int> matching;
            for (int a = 0; a < A; ++a) if (ids[a] == e) {
                const int t = a / experts;
                matching.push_back(a);
                for (int c = 0; c < cols; ++c)
                    token[t * cols + c] = p == 2 ? __half2float(half[a * cols + c]) : x[t * cols + c];
            }
            in.put(token);
            dense->matvec_a8_f32(m, in.p, out.p, n, nullptr);
            const auto result = out.get(n * rows);
            for (int a : matching)
                check(same(std::span(expected[p]).subspan(a * rows, rows),
                           std::span(result).subspan((a / experts) * rows, rows)), "FITQ routed/dense output differs");
        }
    }
    std::puts("fitq-expert-bank: five mixed pairs, 35 tokens; decode, graph replay and 32-column tiles match dense bit for bit");

    char * packed = nullptr;
    check_cuda(cudaMallocHost(&packed, experts * bytes));
    std::unique_ptr<char, decltype(&cudaFreeHost)> packed_owner(packed, cudaFreeHost);
    for (int e = 0; e < experts; ++e) {
        size_t off = e * bytes;
        for (const auto & part : repack_expert(source(0, e), hidden, ff, false)) {
            if (!part.empty()) std::memcpy(packed + off, part.data(), part.size());
            off += part.size();
        }
        check(off == (e + 1) * bytes, "packed expert differs from slot stride");
    }
    cudaStream_t miss;
    check_cuda(cudaStreamCreateWithFlags(&miss, cudaStreamNonBlocking));
    std::unique_ptr<std::remove_pointer_t<cudaStream_t>, decltype(&cudaStreamDestroy)> miss_owner(miss, cudaStreamDestroy);
    MixedExpertCache split(1, experts, hidden, ff, 2, 16u << 20, source, nullptr);
    split.set_prepacked([&](int, int e) { return packed + size_t(e) * bytes; }, true);
    split.set_miss_stream(miss);
    check(split.split(), "FITQ split cache not enabled");
    auto step = [&](int a, int b, bool first) {
        const auto mapped = split.prepare(0, {a, b});
        const auto & missed = split.last_missed();
        check(missed[0] == first && missed[1], "unexpected FITQ hit/miss split");
        const ExpertRoutes route{dev_slots.p, nullptr, nullptr, 1, 2};
        if (!first) {
            dev_slots.put(std::array{mapped[0], -1});
            products(split, route);
        }
        split.wait_misses();
        dev_slots.put(first ? std::array{mapped[0], mapped[1]} : std::array{-1, mapped[1]});
        // Test the gate here: both assignments share the original synthetic token.
        expert_gateup_a8(split.gate(), split.up(), ff, dx.p, route, {eg.p}, {eu.p}, false, nullptr);
        const auto result = eg.get(2 * ff);
        check(same(std::span(result).first(ff), std::span(expected[0]).subspan(a * ff, ff)) &&
              same(std::span(result).subspan(ff), std::span(expected[0]).subspan(b * ff, ff)), "FITQ split/rebuild produced stale slots");
    };
    step(0, 1, true);
    step(0, 2, false);
    check(split.stats().evictions == 1, "FITQ cache did not evict");
    step(0, 1, false);
    split.release_bank(0);
    step(3, 4, true);
    std::puts("fitq-expert-bank: split hits/misses, eviction, refill and release/prepare passed");
}

std::string expert_name(int layer, int proj) {
    constexpr const char * names[] = {"gate", "up", "down"};
    return "blk." + std::to_string(layer) + ".ffn_" + names[proj] + "_exps.weight";
}

void check_goldens(MixedExpertCache & cache, const MixedExpertCache::Source & source, const fs::path & golden,
                   int h, int inner) {
    auto file = [&](const std::string & stem, const char * suffix) { return golden / (stem + suffix); };
    Device<float> x(h), eg(2 * inner), eu(2 * inner), ed(2 * h);
    Device<int> slots(2), dg(2 * inner), du(2 * inner), dd(2 * h);
    Device<__half> ax(2 * inner);
    const std::string a8 = "a8__moe_l0_experts_0_160__";
    auto from_bits = [&](const std::string & stem, const char * suffix) {
        const auto bits = read<uint16_t>(file(stem, suffix));
        std::vector<float> out(bits.size());
        std::transform(bits.begin(), bits.end(), out.begin(), bf16);
        return out;
    };
    slots.put(cache.prepare(0, {0, 160}));
    std::vector<__half> down_x(2 * inner);
    const ExpertRoutes pair{slots.p, nullptr, nullptr, 1, 2};
    for (int a = 0; a < 2; ++a) {
        const int e = a * 160;
        const auto input = from_bits(a8 + "e" + std::to_string(e) + "__down", ".in.bf16.bin");
        check(input.size() == size_t(inner), "golden down input shape");
        std::transform(input.begin(), input.end(), down_x.begin() + a * inner, [](float v) { return __float2half_rn(v); });
    }
    ax.put(down_x);
    expert_down_a8(cache.down(), h, ax.p, pair, {ed.p, dd.p}, false, nullptr);
    const auto values = ed.get(2 * h);
    const auto dots = dd.get(2 * h);
    for (int a = 0; a < 2; ++a) {
        const int e = a * 160;
        const auto stem = a8 + "e" + std::to_string(e) + "__down";
        const auto expected = read<float>(file(stem, ".y.f32.bin"));
        const auto acc = read<int>(file(stem, ".acc.i32.bin"));
        const auto sums = read<int>(file(stem, ".sum_a_seg128.i32.bin"));
        const int bias = 128 * std::accumulate(sums.begin(), sums.end(), 0);
        for (int r = 0; r < h; ++r)
            check(dots[a * h + r] + bias == acc.at(r), stem + ": integer product");
        double relative;
        require_relative(std::span(values).subspan(a * h, h), expected, 7e-7, stem, &relative);
        std::printf("L0 e%d down: integer bit-exact, FP32 %.3g max/peak\n", e, relative);
    }

    // The oracle contains decoded weights/signs for these two projections,
    // without the fixed A8 product vectors that cover both L0 paths.
    for (const auto [layer, expert, down] : {std::tuple{14, 153, false}, std::tuple{1, 102, true}}) {
        const auto stem = "model__language_model__layers__" + std::to_string(layer) + "__mlp__experts__" +
                          std::to_string(expert) + (down ? "__down" : "__gate_up");
        const auto sign_stem = "L" + std::to_string(layer) + "__in__mlp__experts__" +
                               (down ? std::to_string(expert) + "__down" : "gate_up");
        const auto q = read<uint8_t>(file(stem, ".q.u8.bin"));
        const auto scales = read<uint8_t>(file(stem, ".s_row.f16.bin"));
        const auto signs = read<uint8_t>(file(sign_stem, ".bits.raw.bin"));
        const auto out_signs = read<uint8_t>(file(stem, ".out_signs.raw.bin"));
        const auto raw = source(layer, expert);
        const int rows = down ? h : inner, cols = down ? inner : h;
        auto input = inputs(cols);
        slots.put(cache.prepare(layer, {expert}));
        const ExpertRoutes one{slots.p, nullptr, nullptr, 1, 1};
        if (down) {
            down_x.resize(cols);
            for (int c = 0; c < cols; ++c) {
                down_x[c] = __float2half_rn(input[c]);
                input[c] = __half2float(down_x[c]);
            }
            ax.put(down_x);
            expert_down_a8(cache.down(), rows, ax.p, one, {ed.p, dd.p}, false, nullptr);
        } else {
            x.put(input);
            expert_gateup_a8(cache.gate(), cache.up(), rows, x.p, one, {eg.p, dg.p}, {eu.p, du.p}, false, nullptr);
        }
        const auto act = activate_cpu(input, cols, signs);
        double error = 0;
        constexpr int block = 128;
        check(scales.size() == 4 * block && q.size() == size_t(2 * block) * cols, stem + ": sampled row shapes");
        for (int sample = 0; sample < 2; ++sample) {
            const int p = down ? 2 : sample;
            const int offset = sample ? rows - block : 0;
            const int sign_offset = !down && sample ? inner + offset : offset;
            Payload payload(raw[p].bytes);
            payload.scales = std::span(scales).subspan(2 * sample * block, 2 * block);
            const auto weights = std::span(q).subspan(size_t(sample * block) * cols, size_t(block) * cols);
            std::vector<uint8_t> sign_rows(block);
            tqllm::fitq::unpack_signs(std::span(out_signs).subspan(sign_offset / 8, block / 8), sign_rows);
            const auto expected = reference(payload, weights, act, block, cols, sign_rows);
            const auto actual = (down ? ed : sample == 0 ? eg : eu).get(rows);
            double relative;
            require_relative(std::span(actual).subspan(offset, block), expected, 7e-7, stem, &relative);
            error = std::max(error, relative);
            const auto integer = (down ? dd : sample == 0 ? dg : du).get(rows);
            for (int r = 0; r < block; ++r) {
                int dot = 0;
                for (int c = 0; c < cols; ++c) dot += (int(weights[r * cols + c]) - 128) * act.q[c];
                check(integer[offset + r] == dot, stem + ": integer product");
            }
        }
        std::printf("L%d e%d %s (256 sampled rows): integer bit-exact, FP32 %.3g max/peak\n",
                    layer, expert, down ? "down" : "gate_up", error);
    }
}

void check_real_bank(const char * dir, const char * oracle) {
    const MappedGguf view(dir);
    const auto & file = view.file();
    const auto shape = file.tensors.at(expert_name(0, 0)).ne;
    constexpr int layers = 40, count = 256;
    constexpr double oracle_gib = 16.5665;
    const int h = shape[0], inner = shape[1];
    check(shape[2] == count, "real FITQ expert count");
    const MixedExpertCache::Source source = [&](int layer, int expert) {
        std::array<ExpertPayload, 3> out{};
        for (int p = 0; p < 3; ++p) {
            const auto name = expert_name(layer, p);
            auto [bytes, owner] = view.expert_owned(name, expert);
            out[p] = {file.tensors.at(name).type, bytes, std::move(owner)};
        }
        return out;
    };
    constexpr size_t gib = size_t(1) << 30;
    MixedExpertCache cache(layers, count, h, inner, count, 18 * gib, source, nullptr);
    std::vector<int> all(count);
    std::iota(all.begin(), all.end(), 0);
    size_t bytes = 0;
    for (int l = 0; l < layers; ++l) {
        cache.prepare(l, all);
        bytes += count * cache.bank_layout(l).block;
    }
    check_cuda(cudaDeviceSynchronize());
    for (int l = 0; l < layers; ++l) {
        std::vector<int> slots;
        check(cache.full_bank(l, slots) && slots.size() == count, "FITQ layer is not fully resident");
    }
    const double measured = double(bytes) / gib;
    check(cache.stats().device_bytes == bytes && cache.stats().evictions == 0 &&
          std::abs(measured - oracle_gib) < 0.01 * oracle_gib, "FITQ resident bank byte count");
    std::printf("FITQ resident: %d x %d experts, %.4f GiB (%zu bytes), oracle %.4f GiB\n", layers, count, measured, bytes, oracle_gib);
    if (oracle && *oracle) {
        const auto golden = fs::path(oracle) / "golden";
        check_fitq_shared_gate(dir, cache, golden, h, inner);
        check_goldens(cache, source, golden, h, inner);
    } else std::puts("FITQ_GOLDEN_DIR unset or empty: golden expert products skipped");
}
} // namespace

void check_fitq_load_guard();
void check_fitq_head_width();

int main(int argc, char ** argv) try {
    if (argc == 2 && std::string_view(argv[1]) == "--load-guard") {
        check_fitq_load_guard();
        return 0;
    }
    skip_test_without_mma("FITQ mixed expert banks");
    if (argc == 2 && std::string_view(argv[1]) == "--head-width") {
        check_fitq_head_width();
        return 0;
    }
    check_bank();
    if (const char * model = std::getenv("FITQ_MODEL_DIR"); model && *model)
        check_real_bank(model, std::getenv("FITQ_GOLDEN_DIR"));
    else std::puts("FITQ_MODEL_DIR unset: resident checkpoint banks skipped");
    return 0;
} catch (const std::exception & e) {
    std::fprintf(stderr, "fitq-expert-bank: %s\n", e.what());
    return 1;
}
