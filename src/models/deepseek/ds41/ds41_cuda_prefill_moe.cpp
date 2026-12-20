#include "ds41_cuda_impl.hpp"
#include "ds41_cuda_prefill_internal.hpp"

#include "common_kernels.cuh"
#include "ds41_kernels.cuh"
#include "expert_heat_policy.hpp"
#include "moe_common.cuh"
#include "quant_kernels.cuh"

#include <algorithm>
#include <climits>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace tqllm {
using namespace tqllm_cuda;

void run_prefill_routed_moe_lots(Ds41Cuda &e, int l, int local_layer, int wpos, int n_tokens, uint32_t cached,
                                 bool allow_cpu_lane, const int *routed_ids, const __half *src_xh,
                                 __nv_bfloat16 *down_b_dst, float *y_dst, const float *weights_dst,
                                 Ds41PrefillWork &pf, Ds41PrefillBorrow &borrow, Ds41CancelGate &gate,
                                 bool &xh_d2h_pending) {
    const int H = e.cfg.hidden, F = e.cfg.ff_exp, K = e.cfg.n_experts_used, E = e.cfg.n_experts;
    const float limit = e.cfg.swiglu_clamp_exp[l];
    const size_t total_asg = size_t(n_tokens) * K;
    const bool layer_borrowed = size_t(local_layer) < borrow.is_borrowed.size() && borrow.is_borrowed[size_t(local_layer)];
    const bool layer_ready_for_cpu =
        e.bank && (layer_borrowed ? e.bank->has_layout(local_layer) : e.bank->bank_ready(local_layer));
    const bool want_cpu_pf_xh = allow_cpu_lane && n_tokens <= kDs41PlanPrefillMax &&
                                e.cpu_lane_active(local_layer) && !e.route_trace.on &&
                                layer_ready_for_cpu && e.bank->host_tier() != nullptr &&
                                e.bank->host_tier()->has_layer(local_layer) &&
                                e.bank->host_tier()->layer_resident(local_layer) > 0 &&
                                e.cpu_out_dev_b && e.cpu_asg_dev_ids;

    const auto t_route0 = e.tier_log.on ? Ds41Prof::Clock::now() : Ds41Prof::Clock::time_point{};
    ds41_check(cudaEventSynchronize(e.route_ev.get()), "waiting for layer-major routed experts");
    if (e.tier_log.on) {
        e.tier_log.pf.route_ms += Ds41Prof::ms_between(t_route0, Ds41Prof::Clock::now());
        if (layer_borrowed) ++e.tier_log.pf.borrowed_layers;
    }
    e.lap(Ds41Prof::route);

    auto &buckets = pf.buckets;
    for (auto &b : buckets) b.clear();
    for (size_t a = 0; a < total_asg; ++a) {
        const int id = routed_ids[a];
        if (id < 0 || id >= E)
            throw std::runtime_error("deepseek41: routed expert ID out of range: " + std::to_string(id));
        buckets[size_t(id)].push_back(int(a));
    }

    const int planned_slots =
        (!e.bank->bank_ready(local_layer) && size_t(local_layer) < e.layer_planned_slots.size() &&
         e.layer_planned_slots[size_t(local_layer)] > 0)
            ? e.layer_planned_slots[size_t(local_layer)]
            : e.bank->slots(local_layer);
    const int temp_slots = layer_borrowed
                               ? e.bank->temporary_bank_slots(local_layer, e.temp_bank_slots())
                               : 0;
    const int slots_bank = layer_borrowed ? temp_slots : e.bank->slots(local_layer);
    const bool ready = !layer_borrowed && e.bank->bank_ready(local_layer);
    std::vector<uint8_t> res_mask(size_t(E), 0);
    if (ready) {
        for (int exp_id = 0; exp_id < E; ++exp_id)
            if (e.bank->resident(local_layer, exp_id)) res_mask[size_t(exp_id)] = 1;
    }
    const int tail_start = std::max(0, n_tokens - kDs41PlanTailTokens) * K;
    std::vector<int> tail_cnt, total_cnt;
    ds41_bucket_counts(buckets, tail_start, tail_cnt, total_cnt);
    // Only preserve prior-turn VRAM residents when the new prefill is a short incremental turn (`<= 1024` tokens)
    // or shorter than the cached conversation prefix; a long unrelated document sharing only a small chat-template
    // header (`cached == 28 << n_tokens == 8300`) must adapt VRAM to the new document's hot tail.
    const bool incremental_warm =
        (cached > 0) && (n_tokens <= 1024 || (n_tokens > 0 && uint32_t(n_tokens) < cached)) && ready && !layer_borrowed;
    const auto proj = e.bank->begin_prefill_window(local_layer, tail_cnt, total_cnt, planned_slots,
                                                   layer_borrowed, incremental_warm);
    const int max_miss_lot = e.host_tier_layer_max_miss(local_layer);
    std::vector<uint8_t> in_tier_mask;
    const auto *ht = e.bank->host_tier();
    const int stream_lot_cap = (ht && ht->frequency_admission()) ? 8 : 0;
    if (ht && (stream_lot_cap > 0 || want_cpu_pf_xh)) {
        in_tier_mask.assign(size_t(E), 0);
        for (int exp_id = 0; exp_id < E; ++exp_id)
            if (!buckets[size_t(exp_id)].empty() && !res_mask[size_t(exp_id)] &&
                ht->peek(local_layer, exp_id) >= 0)
                in_tier_mask[size_t(exp_id)] = 1;
    }

    std::vector<int> cpu_cold_ids;
    std::vector<std::vector<int>> gpu_buckets;
    if (want_cpu_pf_xh && !in_tier_mask.empty()) {
        const size_t slot_b = size_t(local_layer) < e.layer_slot_bytes.size()
                                  ? e.layer_slot_bytes[size_t(local_layer)]
                                  : 0;
        const double pcie_gbps = e.pcie_h2d_gbps > 0.0 ? e.pcie_h2d_gbps : 13.0;
        double nvme_gbps = 4.0;
        if (ht) {
            const auto st = ht->stats();
            const uint64_t disk_b = st.load_bytes + st.stream_read_bytes;
            if (disk_b >= (uint64_t(256) << 20) && st.load_ms > 1.0)
                nvme_gbps = std::clamp(double(disk_b) / (st.load_ms * 1.0e6), 1.0, 16.0);
        }
        size_t est_disk_exp = 0;
        for (int exp_id = 0; exp_id < E; ++exp_id)
            if (!buckets[size_t(exp_id)].empty() && !res_mask[size_t(exp_id)] && !in_tier_mask[size_t(exp_id)])
                ++est_disk_exp;
        const int base_th = e.cpu_exec->threads();
        const int pf_th = (est_disk_exp >= 12u && base_th >= 4) ? std::max(2, base_th - 2) : base_th;
        HostTierCpuTiming adj_cost{};
        const HostTierCpuTiming *cpu_cost = nullptr;
        if (size_t(local_layer) < e.layer_cpu_cost.size() && e.layer_cpu_cost[size_t(local_layer)].valid()) {
            adj_cost = e.layer_cpu_cost[size_t(local_layer)];
            // Account for concurrent PCIe H2D + ReadPool NVMe DDR4 contention, 64 GiB vs 300 MiB calibration
            // TLB/DRAM delta, and reserved ReadPool cores so async CPU finishes ahead of GPU/NVMe (~0 ms cpu_w).
            const double cont_scale =
                (est_disk_exp >= 12u) ? ((double(base_th) / double(pf_th)) * 1.42) : 1.25;
            adj_cost.pass_ms *= cont_scale;
            adj_cost.tok_ms *= cont_scale;
            cpu_cost = &adj_cost;
        }
        std::vector<uint8_t> vram_target_mask;
        if (!incremental_warm && planned_slots > 0) {
            std::vector<int> act;
            act.reserve(size_t(E));
            for (int exp_id = 0; exp_id < E; ++exp_id)
                if (!buckets[size_t(exp_id)].empty()) act.push_back(exp_id);
            const bool use_proj = proj.size() == size_t(E);
            std::sort(act.begin(), act.end(), [&](int a, int b) {
                if (use_proj && proj[size_t(a)] != proj[size_t(b)])
                    return proj[size_t(a)] > proj[size_t(b)];
                const int ta = size_t(a) < tail_cnt.size() ? tail_cnt[size_t(a)] : 0;
                const int tb = size_t(b) < tail_cnt.size() ? tail_cnt[size_t(b)] : 0;
                if (ta != tb) return ta > tb;
                if (buckets[size_t(a)].size() != buckets[size_t(b)].size())
                    return buckets[size_t(a)].size() > buckets[size_t(b)].size();
                return a < b;
            });
            vram_target_mask.assign(size_t(E), 0);
            const size_t keep = std::min(act.size(), size_t(planned_slots));
            for (size_t i = 0; i < keep; ++i) vram_target_mask[size_t(act[i])] = 1;
        }
        // Always keep experts routed by the final 8 prompt tokens on GPU MMQ (`Q8_1`) rather than CPU FP32
        // so first-token logits stay consistent across cold and warm HostTier states.
        const int final_asg_start = std::max(0, n_tokens - 8) * K;
        if (vram_target_mask.empty()) vram_target_mask.assign(size_t(E), 0);
        for (size_t a = size_t(final_asg_start); a < total_asg; ++a)
            vram_target_mask[size_t(routed_ids[a])] = 1;
        const int max_cpu_tok = cpu_cost ? HostTierCpuExec::kMaxTokens : 44;
        const int max_cpu_asgs = (n_tokens >= 2048) ? 16384 : 8192;
        cpu_cold_ids = ds41_select_prefill_cpu_experts(
            buckets, res_mask, in_tier_mask, slot_b, pf_th, pcie_gbps,
            nvme_gbps, max_cpu_tok, max_cpu_asgs, cpu_cost,
            vram_target_mask.empty() ? nullptr : &vram_target_mask);
        if (!cpu_cold_ids.empty() && e.host_tier_enabled_in_bank && e.host_tier) {
            const int cls_active = e.host_tier->class_active_blocks(local_layer);
            const int min_gpu_blocks = std::max(K * (e.host_tier_copy_back ? 2 : 1), cls_active / 4);
            const int max_ext_pins = std::max(0, cls_active - min_gpu_blocks);
            if (int(cpu_cold_ids.size()) > max_ext_pins) cpu_cold_ids.resize(size_t(max_ext_pins));
        }
        if (!cpu_cold_ids.empty()) {
            gpu_buckets = buckets;
            for (int exp_id : cpu_cold_ids) gpu_buckets[size_t(exp_id)].clear();
        }
    }
    auto miss_lot_for_pins = [&](int pinned_cnt) -> int {
        if (pinned_cnt <= 0 || !e.host_tier_enabled_in_bank || !e.host_tier) return max_miss_lot;
        const int avail_blks = std::max(0, e.host_tier->class_active_blocks(local_layer) - pinned_cnt);
        const int eff_cap = std::max(1, avail_blks / (e.host_tier_copy_back ? 2 : 1));
        return max_miss_lot > 0 ? std::min(max_miss_lot, eff_cap) : eff_cap;
    };
    int active_miss_lot = miss_lot_for_pins(int(cpu_cold_ids.size()));
    const auto &plan_buckets = cpu_cold_ids.empty() ? buckets : gpu_buckets;
    // Under disjoint copy-back HostTier (`disjoint_tier`), target all `planned_slots` for exclusive VRAM
    // residency (`eff_prob_slots = 0`) so cold-start and warm passes never leave 25% of VRAM holding
    // HostTier duplicates, and run all VRAM-resident `res_ids` upfront in Lot 0 (`interleave_res = false`)
    // before cold scan lots recycle scan slots (overlapping Lot 0 GPU MMQ with async CPU-lane execution).
    const bool disjoint_tier = ht != nullptr && e.host_tier_copy_back;
    const int eff_prob_slots = disjoint_tier ? 0 : ExpertHeatPolicy::probation_slots_for(planned_slots);
    const auto planned = ds41_plan_prefill_lots(
        plan_buckets, tail_start, res_mask, planned_slots, pf.batch_cap, layer_borrowed, temp_slots,
        proj.empty() ? nullptr : &proj, ExpertHeatPolicy::scan_slots_for(planned_slots),
        eff_prob_slots, &tail_cnt, active_miss_lot,
        incremental_warm, /*interleave_res=*/!disjoint_tier, stream_lot_cap,
        in_tier_mask.empty() ? nullptr : &in_tier_mask);
    if (ht && ht->frequency_admission() && !layer_borrowed) {
        // Align HostTier primary admission slots with the actual non-VRAM cold lots so experts routed to VRAM
        // (`res_mask` or non-cold lots) never hold phantom `primary_rem` reservations.
        std::vector<uint8_t> vram_skip = res_mask;
        for (size_t li = 0; li < planned.lots.size(); ++li) {
            if (li < planned.is_cold_lot.size() && planned.is_cold_lot[li]) continue;
            for (int exp_id : planned.lots[li])
                if (exp_id >= 0 && size_t(exp_id) < vram_skip.size()) vram_skip[size_t(exp_id)] = 1;
        }
        e.bank->refine_prefill_admit_mask(local_layer, tail_cnt, total_cnt, proj, vram_skip,
                                          /*borrowed=*/false, incremental_warm);
    }
    if (layer_borrowed) {
        auto &tail = borrow.hot->tail[local_layer];
        tail = ds41_update_tail_hot(tail, planned.tail_hot, n_tokens, planned_slots);
    }
    struct TempBank {
        MixedExpertCache *bank;
        int layer;
        ~TempBank() {
            if (!bank) return;
            try { bank->release_bank(layer); } catch (const std::exception &ex) {
                std::fprintf(stderr, "deepseek41: releasing temporary bank of layer %d: %s\n", layer, ex.what());
            }
        }
    } temp_bank{layer_borrowed ? e.bank.get() : nullptr, local_layer};

    if (e.prof.on) {
        uint64_t uniq = 0;
        for (int exp_id = 0; exp_id < E; ++exp_id) uniq += !buckets[size_t(exp_id)].empty();
        e.prof.chunk.unique += uniq;
        e.prof.chunk.waves += planned.lots.size() + (cpu_cold_ids.empty() ? 0u : 1u);
        for (const auto &lot : planned.lots) e.prof.chunk.requested += lot.size();
        e.prof.chunk.requested += cpu_cold_ids.size();
    }

    const auto before = e.route_trace.prefill ? e.cache_stats() : ExpertCacheStats{};
    size_t slice_seq = 0;
    auto exec_loaded_lot = [&](const Mat &g, const Mat &u, const Mat &dm,
                               const std::vector<int> &lot, const std::vector<int> &phys,
                               int cur_slots_bank, auto &&wait_before_first,
                               bool meta_on_compute = false) {
        if (lot.empty()) return;
        const bool allow_cublas = e.dequant_half != nullptr && tqllm::has_mma_m16n8();
        const auto lay = allow_cublas ? e.bank->bank_layout(local_layer)
                                      : decltype(e.bank->bank_layout(local_layer)){};
        auto cublas_min_toks = [&](const Mat &m, int piece_idx, int rows, int cols) -> int {
            if (!allow_cublas || H < 1024 || F < 1024 || !m.fmt || m.fmt->basis() != Basis::Plain ||
                lay.piece[2 * piece_idx] == 0)
                return INT_MAX;
            // Transient scratch may store MXFP4 down column-major for sparse CPU/GPU execution; keep it on expert_gemm.
            if (meta_on_compute && piece_idx == 2 && m.type == GGML_MXFP4) return INT_MAX;
            const int fid = m.fmt->gemm_f32_id();
            if (e.tiled_experts && tiled_block_bytes(fid) > 0) return INT_MAX;
            if (size_t(rows) * size_t(cols) > e.dequant_half_elems) return INT_MAX;
            return mmq_supports(fid, cols) ? 512 : 256;
        };
        const int gu_min = std::max(cublas_min_toks(g, 0, F, H), cublas_min_toks(u, 1, F, H));
        const int dn_min = cublas_min_toks(dm, 2, H, F);

        bool first_slice = true;
        auto run_sub_slice = [&](size_t lot_beg, size_t lot_end, size_t single_off, size_t single_lim) {
            int cap = 1, a_batch = 0;
            struct SlotSpan { int z; int a_off; int cnt; };
            std::vector<SlotSpan> slot_spans;
            slot_spans.reserve(lot_end - lot_beg);
            for (size_t i = lot_beg; i < lot_end; ++i) {
                const size_t sz = buckets[size_t(lot[i])].size();
                const int c = int(single_lim == SIZE_MAX ? sz : std::min(single_lim, sz - single_off));
                if (c > cap) cap = c;
                slot_spans.push_back({phys[i], a_batch, c});
                a_batch += c;
            }
            if (a_batch <= 0) return;

            std::vector<uint8_t> is_gu_fast(slot_spans.size(), 0), is_dn_fast(slot_spans.size(), 0);
            bool has_gu_fast = false, has_gu_rem = false, has_dn_fast = false, has_dn_rem = false;
            for (size_t i = 0; i < slot_spans.size(); ++i) {
                const int c = slot_spans[i].cnt;
                if (c <= 0) continue;
                if (c >= gu_min) { is_gu_fast[i] = 1; has_gu_fast = true; }
                else has_gu_rem = true;
                if (c >= dn_min) { is_dn_fast[i] = 1; has_dn_fast = true; }
                else has_dn_rem = true;
            }

            const size_t group_ints = size_t(cur_slots_bank) * size_t(cap);
            const int buf = int(slice_seq++ & 1u);
            const size_t need_ints = 2u * size_t(cur_slots_bank) + group_ints + size_t(a_batch) * 2;
            int *meta = pf.ensure_meta(buf, need_ints);
            pf.ensure_groups(buf, group_ints);
            int *h_counts_gu = meta;
            int *h_counts_dn = h_counts_gu + cur_slots_bank;
            int *h_groups = h_counts_dn + cur_slots_bank;
            int *h_tok_of = h_groups + group_ints;
            int *h_asg_of = h_tok_of + a_batch;

            std::memset(h_counts_gu, 0, 2u * size_t(cur_slots_bank) * sizeof(int));
            int a_local = 0;
            for (size_t i = lot_beg; i < lot_end; ++i) {
                const size_t si = i - lot_beg;
                const int exp_id = lot[i], z = phys[i];
                const auto &asgs = buckets[size_t(exp_id)];
                const size_t begin_j = single_lim == SIZE_MAX ? 0 : single_off;
                const size_t end_j = single_lim == SIZE_MAX ? asgs.size() : std::min(asgs.size(), single_off + single_lim);
                const int cnt = slot_spans[si].cnt;
                h_counts_gu[z] = is_gu_fast[si] ? 0 : cnt;
                h_counts_dn[z] = is_dn_fast[si] ? 0 : cnt;
                int *g_row = h_groups + size_t(z) * size_t(cap);
                for (size_t j = begin_j; j < end_j; ++j) {
                    const int a_glob = asgs[j];
                    g_row[j - begin_j] = a_local;
                    h_tok_of[a_local] = a_glob / K;
                    h_asg_of[a_local] = a_glob;
                    ++a_local;
                }
            }

            // When streaming ping-pong transient scratch waves, `bank_miss_stream` already carries Wave N+1's
            // 50-100 MB H2D copy; uploading Wave N's tiny metadata on `e.s()` prevents serializing Wave N's
            // GPU compute behind Wave N+1's H2D copy.
            cudaStream_t m_s = (!meta_on_compute && e.bank_miss_stream) ? e.bank_miss_stream : e.s();
            if (has_gu_rem || has_dn_rem) {
                const int *init_counts = has_gu_rem ? h_counts_gu : h_counts_dn;
                ds41_check(cudaMemcpyAsync(pf.d_counts[buf], init_counts, size_t(cur_slots_bank) * sizeof(int),
                                           cudaMemcpyHostToDevice, m_s), "uploading expert counts");
                ds41_check(cudaMemcpyAsync(pf.d_groups[buf], h_groups, group_ints * sizeof(int),
                                           cudaMemcpyHostToDevice, m_s), "uploading expert groups");
            }
            ds41_check(cudaMemcpyAsync(pf.d_tok_of[buf], h_tok_of, size_t(a_batch) * sizeof(int),
                                      cudaMemcpyHostToDevice, m_s), "uploading expert token map");
            ds41_check(cudaMemcpyAsync(pf.d_asg_of[buf], h_asg_of, size_t(a_batch) * sizeof(int),
                                      cudaMemcpyHostToDevice, m_s), "uploading expert assignment map");
            if (m_s != e.s()) {
                ds41_check(cudaEventRecord(pf.meta_done[buf], m_s), "recording prefill metadata done event");
                ds41_check(cudaStreamWaitEvent(e.s(), pf.meta_done[buf], 0), "waiting for prefill metadata upload");
            }
            if (first_slice) {
                wait_before_first();
                first_slice = false;
            }
            ds41_gather_rows_h(src_xh, pf.d_tok_of[buf], pf.batch_xh, a_batch, H, e.s());
            e.lap(Ds41Prof::load);

            auto run_cublas_slot = [&](const Mat &m, int piece_idx, int rows, int cols, int z,
                                       const __half *x_in, __half *y_out, int cnt) {
                Mat slot_m = m;
                slot_m.rows = rows;
                slot_m.cols = cols;
                slot_m.p = static_cast<const uint8_t *>(m.p) + size_t(z) * lay.piece[2 * piece_idx];
                slot_m.aux = lay.piece[2 * piece_idx + 1]
                                 ? static_cast<const uint8_t *>(m.aux) + size_t(z) * lay.piece[2 * piece_idx + 1]
                                 : nullptr;
                e.dequant_owner = nullptr;
                e.dense_i8.invalidate_weight_cache();
                m.fmt->dequant_h(slot_m, e.dequant_half, e.s());
                const float one = 1.f, zero = 0.f;
                const cublasStatus_t st = cublasGemmEx(
                    e.blas.get(), CUBLAS_OP_T, CUBLAS_OP_N, rows, cnt, cols, &one,
                    e.dequant_half, CUDA_R_16F, cols, x_in, CUDA_R_16F, cols, &zero,
                    y_out, CUDA_R_16F, rows, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
                if (st != CUBLAS_STATUS_SUCCESS)
                    throw std::runtime_error("deepseek41: expert cuBLAS GEMM failed with status " + std::to_string(st));
            };
            auto run_proj = [&](const Mat &m, int rows, int cols, const __half *xin,
                                __nv_bfloat16 *yout, void *yq, int &q_mode, const int *host_counts,
                                const __nv_bfloat16 *fuse_gate = nullptr, __half *fuse_act = nullptr,
                                float fuse_clamp = 0.f) -> bool {
                const int fid = m.fmt->gemm_f32_id();
                if (yq && mmq_supports(fid, cols)) {
                    const int mode = mmq_act_layout(fid);
                    if (q_mode != mode) {
                        mmq_quantize_act(xin, a_batch, cols, yq, e.s(), mode);
                        q_mode = mode;
                    }
                    if (!mmq_expert_gemm(fid, static_cast<const uint8_t *>(m.p), m.aux,
                                         e.tiled_experts && tiled_block_bytes(fid) > 0, rows, cols,
                                         pf.d_counts[buf], host_counts, pf.d_groups[buf], cap, cur_slots_bank, 1, yq,
                                         a_batch, yout, pf.d_tiles, pf.tiles_cap, e.s(), fuse_gate, fuse_act, 0,
                                         fuse_clamp)) {
                        throw std::runtime_error(std::string("deepseek41: MMQ expert GEMM refused ") + m.fmt->name());
                    }
                    return fuse_act != nullptr;
                }
                if (!m.fmt->expert_gemm_with_host_counts(m, xin, yout, rows, pf.d_counts[buf], host_counts,
                                                         pf.d_groups[buf], cap, cur_slots_bank, 1, true, e.s()))
                    throw std::runtime_error(std::string("deepseek41: no grouped expert GEMM for ") + m.fmt->name());
                return false;
            };

            if (has_gu_fast) {
                __half *batch_gate_h = reinterpret_cast<__half *>(pf.batch_gate_b);
                __half *batch_up_h = reinterpret_cast<__half *>(pf.batch_up_b);
                for (size_t i = 0; i < slot_spans.size(); ++i) {
                    if (!is_gu_fast[i]) continue;
                    const auto &sp = slot_spans[i];
                    const __half *x_sl = pf.batch_xh + size_t(sp.a_off) * H;
                    __half *g_sl = batch_gate_h + size_t(sp.a_off) * F;
                    __half *u_sl = batch_up_h + size_t(sp.a_off) * F;
                    run_cublas_slot(g, 0, F, H, sp.z, x_sl, g_sl, sp.cnt);
                    run_cublas_slot(u, 1, F, H, sp.z, x_sl, u_sl, sp.cnt);
                }
                for (size_t i = 0; i < slot_spans.size(); ) {
                    if (!is_gu_fast[i] || slot_spans[i].cnt <= 0) { ++i; continue; }
                    const int off = slot_spans[i].a_off;
                    int rows_run = 0;
                    while (i < slot_spans.size() && is_gu_fast[i]) rows_run += slot_spans[i++].cnt;
                    moe_common::swiglu_clamp_f16(batch_gate_h + size_t(off) * F, batch_up_h + size_t(off) * F,
                                                 pf.batch_act + size_t(off) * F, rows_run * F, limit, e.s());
                }
            }
            if (has_gu_rem) {
                int qx_mode = -1;
                run_proj(g, F, H, pf.batch_xh, pf.batch_gate_b, pf.mq_x, qx_mode, h_counts_gu);
                if (!run_proj(u, F, H, pf.batch_xh, pf.batch_up_b, pf.mq_x, qx_mode, h_counts_gu,
                              pf.batch_gate_b, pf.batch_act, limit)) {
                    if (!has_gu_fast) {
                        moe_common::swiglu_clamp_bf16(pf.batch_gate_b, pf.batch_up_b, pf.batch_act, a_batch * F, limit, e.s());
                    } else {
                        for (size_t i = 0; i < slot_spans.size(); ) {
                            if (is_gu_fast[i] || slot_spans[i].cnt <= 0) { ++i; continue; }
                            const int off = slot_spans[i].a_off;
                            int rows_run = 0;
                            while (i < slot_spans.size() && !is_gu_fast[i]) rows_run += slot_spans[i++].cnt;
                            moe_common::swiglu_clamp_bf16(pf.batch_gate_b + size_t(off) * F,
                                                          pf.batch_up_b + size_t(off) * F,
                                                          pf.batch_act + size_t(off) * F,
                                                          rows_run * F, limit, e.s());
                        }
                    }
                }
            }

            if (has_dn_fast) {
                __half *batch_down_h = reinterpret_cast<__half *>(pf.batch_down_b);
                for (size_t i = 0; i < slot_spans.size(); ++i) {
                    if (!is_dn_fast[i]) continue;
                    const auto &sp = slot_spans[i];
                    __half *d_sl = batch_down_h + size_t(sp.a_off) * H;
                    run_cublas_slot(dm, 2, H, F, sp.z, pf.batch_act + size_t(sp.a_off) * F, d_sl, sp.cnt);
                    if (down_b_dst)
                        ds41_scatter_rows_f16_to_bf16(d_sl, pf.d_asg_of[buf] + sp.a_off, down_b_dst, sp.cnt, H, e.s());
                    else
                        ds41_weighted_scatter_add_f16_f32_unique(d_sl, pf.d_asg_of[buf] + sp.a_off, weights_dst,
                                                                 y_dst, sp.cnt, H, K, e.s());
                }
            }
            if (has_dn_rem) {
                if (has_gu_rem && is_gu_fast != is_dn_fast) {
                    ds41_check(cudaMemcpyAsync(pf.d_counts[buf], h_counts_dn, size_t(cur_slots_bank) * sizeof(int),
                                               cudaMemcpyHostToDevice, e.s()), "updating down remainder counts");
                }
                int qa_mode = -1;
                run_proj(dm, H, F, pf.batch_act, pf.batch_down_b, pf.mq_a, qa_mode, h_counts_dn);
                if (!has_dn_fast) {
                    if (down_b_dst)
                        ds41_scatter_rows_bf16(pf.batch_down_b, pf.d_asg_of[buf], down_b_dst, a_batch, H, e.s());
                    else
                        ds41_weighted_scatter_add_bf16_f32(pf.batch_down_b, pf.d_asg_of[buf], weights_dst, y_dst,
                                                           a_batch, H, K, e.s());
                } else {
                    for (size_t i = 0; i < slot_spans.size(); ) {
                        if (is_dn_fast[i] || slot_spans[i].cnt <= 0) { ++i; continue; }
                        const int off = slot_spans[i].a_off;
                        int rows_run = 0;
                        while (i < slot_spans.size() && !is_dn_fast[i]) rows_run += slot_spans[i++].cnt;
                        if (down_b_dst)
                            ds41_scatter_rows_bf16(pf.batch_down_b + size_t(off) * H, pf.d_asg_of[buf] + off, down_b_dst,
                                                   rows_run, H, e.s());
                        else
                            ds41_weighted_scatter_add_bf16_f32(pf.batch_down_b + size_t(off) * H, pf.d_asg_of[buf] + off,
                                                               weights_dst, y_dst, rows_run, H, K, e.s());
                    }
                }
            }
            ds41_check(cudaEventRecord(pf.meta_ev[buf], e.s()), "recording prefill metadata event");
            e.lap(Ds41Prof::expert);
        };

        const size_t fh_aligned = (size_t(F) * size_t(H) + 127u) & ~size_t(127u);
        auto run_heavy_single_pre_dq = [&](size_t idx) {
            const int exp_id = lot[idx], z = phys[idx];
            const auto &asgs = buckets[size_t(exp_id)];
            const size_t sz = asgs.size();
            if (first_slice) {
                wait_before_first();
                first_slice = false;
            }
            auto dequant_slot = [&](const Mat &m, int piece_idx, int rows, int cols, __half *dst) {
                Mat slot_m = m;
                slot_m.rows = rows;
                slot_m.cols = cols;
                slot_m.p = static_cast<const uint8_t *>(m.p) + size_t(z) * lay.piece[2 * piece_idx];
                slot_m.aux = lay.piece[2 * piece_idx + 1]
                                 ? static_cast<const uint8_t *>(m.aux) + size_t(z) * lay.piece[2 * piece_idx + 1]
                                 : nullptr;
                m.fmt->dequant_h(slot_m, dst, e.s());
            };
            e.dequant_owner = nullptr;
            e.dense_i8.invalidate_weight_cache();
            __half *g_dq = e.dequant_half;
            __half *u_dq = g_dq + fh_aligned;
            __half *d_dq = u_dq + fh_aligned;
            dequant_slot(g, 0, F, H, g_dq);
            dequant_slot(u, 1, F, H, u_dq);
            dequant_slot(dm, 2, H, F, d_dq);

            __half *batch_gate_h = reinterpret_cast<__half *>(pf.batch_gate_b);
            __half *batch_up_h = reinterpret_cast<__half *>(pf.batch_up_b);
            __half *batch_down_h = reinterpret_cast<__half *>(pf.batch_down_b);
            const float one = 1.f, zero = 0.f;
            cudaStream_t m_s = (!meta_on_compute && e.bank_miss_stream) ? e.bank_miss_stream : e.s();
            for (size_t off = 0; off < sz; off += size_t(pf.batch_cap)) {
                const int cnt = int(std::min<size_t>(size_t(pf.batch_cap), sz - off));
                const int buf = int(slice_seq++ & 1u);
                int *meta = pf.ensure_meta(buf, size_t(cnt) * 2u);
                int *h_tok_of = meta;
                int *h_asg_of = h_tok_of + cnt;
                for (int j = 0; j < cnt; ++j) {
                    const int a_glob = asgs[off + size_t(j)];
                    h_tok_of[j] = a_glob / K;
                    h_asg_of[j] = a_glob;
                }
                ds41_check(cudaMemcpyAsync(pf.d_tok_of[buf], h_tok_of, size_t(cnt) * sizeof(int),
                                           cudaMemcpyHostToDevice, m_s), "uploading expert token map");
                ds41_check(cudaMemcpyAsync(pf.d_asg_of[buf], h_asg_of, size_t(cnt) * sizeof(int),
                                           cudaMemcpyHostToDevice, m_s), "uploading expert assignment map");
                if (m_s != e.s()) {
                    ds41_check(cudaEventRecord(pf.meta_done[buf], m_s), "recording prefill metadata done event");
                    ds41_check(cudaStreamWaitEvent(e.s(), pf.meta_done[buf], 0), "waiting for prefill metadata upload");
                }
                ds41_gather_rows_h(src_xh, pf.d_tok_of[buf], pf.batch_xh, cnt, H, e.s());
                e.lap(Ds41Prof::load);
                cublasStatus_t st = cublasGemmEx(
                    e.blas.get(), CUBLAS_OP_T, CUBLAS_OP_N, F, cnt, H, &one,
                    g_dq, CUDA_R_16F, H, pf.batch_xh, CUDA_R_16F, H, &zero,
                    batch_gate_h, CUDA_R_16F, F, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
                if (st != CUBLAS_STATUS_SUCCESS)
                    throw std::runtime_error("deepseek41: expert cuBLAS gate GEMM failed with status " + std::to_string(st));
                st = cublasGemmEx(
                    e.blas.get(), CUBLAS_OP_T, CUBLAS_OP_N, F, cnt, H, &one,
                    u_dq, CUDA_R_16F, H, pf.batch_xh, CUDA_R_16F, H, &zero,
                    batch_up_h, CUDA_R_16F, F, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
                if (st != CUBLAS_STATUS_SUCCESS)
                    throw std::runtime_error("deepseek41: expert cuBLAS up GEMM failed with status " + std::to_string(st));
                moe_common::swiglu_clamp_f16(batch_gate_h, batch_up_h, pf.batch_act, cnt * F, limit, e.s());
                st = cublasGemmEx(
                    e.blas.get(), CUBLAS_OP_T, CUBLAS_OP_N, H, cnt, F, &one,
                    d_dq, CUDA_R_16F, F, pf.batch_act, CUDA_R_16F, F, &zero,
                    batch_down_h, CUDA_R_16F, H, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
                if (st != CUBLAS_STATUS_SUCCESS)
                    throw std::runtime_error("deepseek41: expert cuBLAS down GEMM failed with status " + std::to_string(st));
                if (down_b_dst)
                    ds41_scatter_rows_f16_to_bf16(batch_down_h, pf.d_asg_of[buf], down_b_dst, cnt, H, e.s());
                else
                    ds41_weighted_scatter_add_f16_f32_unique(batch_down_h, pf.d_asg_of[buf], weights_dst,
                                                             y_dst, cnt, H, K, e.s());
                ds41_check(cudaEventRecord(pf.meta_ev[buf], e.s()), "recording prefill metadata event");
                e.lap(Ds41Prof::expert);
            }
        };

        size_t i = 0;
        while (i < lot.size()) {
            const size_t sz0 = buckets[size_t(lot[i])].size();
            if (int(sz0) > pf.batch_cap) {
                if (int(sz0) >= gu_min && int(sz0) >= dn_min &&
                    e.dequant_half != nullptr && (3u * fh_aligned <= e.dequant_half_elems)) {
                    run_heavy_single_pre_dq(i);
                } else {
                    for (size_t off = 0; off < sz0; off += size_t(pf.batch_cap))
                        run_sub_slice(i, i + 1, off, size_t(pf.batch_cap));
                }
                ++i;
                continue;
            }
            size_t j = i + 1;
            size_t acc = sz0;
            while (j < lot.size() && acc + buckets[size_t(lot[j])].size() <= size_t(pf.batch_cap)) {
                acc += buckets[size_t(lot[j])].size();
                ++j;
            }
            run_sub_slice(i, j, 0, SIZE_MAX);
            i = j;
        }
    };

    // Shared 3-stage async NVMe || RAM/PCIe transient scratch || GPU || CPU-lane prefill pipeline.
    // Runs on both built banks AND borrowed/released banks (via saved layer layout, zero temp bank VRAM!),
    // overlapping ReadPool NVMe reads with GPU SwiGLU GEMMs and keeping warm VRAM decode residents intact.
    const bool borrowed_can_scratch = !layer_borrowed || (e.bank && e.bank->has_layout(local_layer));
    const int scr_slots = (borrowed_can_scratch && !e.route_trace.on && !e.prof.on &&
                           e.host_tier_enabled_in_bank && e.host_tier && e.bank)
                              ? e.bank->transient_scratch_slots()
                              : 0;
    const int scr_half = scr_slots / 2;
    const size_t layer_slot_b = size_t(local_layer) < e.layer_slot_bytes.size()
                                    ? e.layer_slot_bytes[size_t(local_layer)]
                                    : 0u;
    const bool need_nvme_ring =
        !e.pf_nvme_ring.ready || e.pf_nvme_ring.wave_cap < scr_half ||
        layer_slot_b > e.pf_nvme_ring.slot_stride;
    if (scr_half > 0 && layer_slot_b > 0 && (layer_borrowed || planned_slots < E) &&
        need_nvme_ring && e.max_layer_slot_bytes > 0) {
        const int target_wave = std::max(scr_half, 20);
        const int mid_wave = std::max(scr_half, target_wave / 2);
        if (!e.pf_nvme_ring.ensure_owned(target_wave, e.max_layer_slot_bytes, e.host_tier_plan.reserve_bytes) &&
            (mid_wave == target_wave ||
             !e.pf_nvme_ring.ensure_owned(mid_wave, e.max_layer_slot_bytes, e.host_tier_plan.reserve_bytes))) {
            (void) e.pf_nvme_ring.ensure_owned(scr_half, e.max_layer_slot_bytes, e.host_tier_plan.reserve_bytes);
        }
    }
    const bool use_nvme_pipe = scr_half > 0 && layer_slot_b > 0 && (layer_borrowed || planned_slots < E) &&
                               e.pf_nvme_ring.ready && e.pf_nvme_ring.wave_cap >= scr_half &&
                               layer_slot_b <= e.pf_nvme_ring.slot_stride;

    struct AsyncCpuPrefillGuard {
        HostTierCpuExec *exec = nullptr;
        MixedExpertCache *cache = nullptr;
        int layer = -1;
        std::vector<int> ext_blocks;
        ~AsyncCpuPrefillGuard() {
            if (exec && exec->async_active()) {
                try { exec->wait_async(); } catch (...) {}
            }
            if (cache && !ext_blocks.empty()) {
                try { cache->unpin_host_tier_ext(layer, ext_blocks); } catch (...) {}
            }
        }
    } async_cpu_guard;

    auto finish_and_scatter_cpu = [&](int total_cpu_out, uint64_t cpu_done_exp) {
        if (total_cpu_out <= 0) return;
        const auto t_cw0 = e.tier_log.on ? Ds41Prof::Clock::now() : Ds41Prof::Clock::time_point{};
        const double cpu_ms = e.cpu_exec->wait_async();
        if (e.tier_log.on) e.tier_log.pf.cpu_wait_ms += Ds41Prof::ms_between(t_cw0, Ds41Prof::Clock::now());
        e.bank->unpin_host_tier_ext(local_layer, async_cpu_guard.ext_blocks);
        async_cpu_guard.ext_blocks.clear();
        async_cpu_guard.exec = nullptr;
        async_cpu_guard.cache = nullptr;
        const size_t dev_cap = size_t(std::min(e.chunk, HostTierCpuExec::kMaxTokens)) * size_t(K);
        for (int off = 0; off < total_cpu_out; off += int(dev_cap)) {
            const int cnt = std::min<int>(int(dev_cap), total_cpu_out - off);
            ds41_check(cudaMemcpyAsync(e.cpu_out_dev_b, pf.h_cpu_out + size_t(off) * size_t(H),
                                       size_t(cnt) * size_t(H) * sizeof(uint16_t),
                                       cudaMemcpyHostToDevice, e.s()),
                       "uploading concurrent CPU prefill expert outputs");
            ds41_check(cudaMemcpyAsync(e.cpu_asg_dev_ids, pf.h_cpu_asg + off,
                                       size_t(cnt) * sizeof(int),
                                       cudaMemcpyHostToDevice, e.s()),
                       "uploading concurrent CPU prefill assignment IDs");
            if (down_b_dst)
                ds41_scatter_rows_bf16(e.cpu_out_dev_b, e.cpu_asg_dev_ids, down_b_dst, cnt, H, e.s());
            else
                ds41_weighted_scatter_add_bf16_f32(e.cpu_out_dev_b, e.cpu_asg_dev_ids, weights_dst, y_dst, cnt, H,
                                                   K, e.s());
        }
        if (!pf.cpu_out_ev)
            ds41_check(cudaEventCreateWithFlags(&pf.cpu_out_ev, cudaEventDisableTiming),
                       "creating CPU prefill output event");
        ds41_check(cudaEventRecord(pf.cpu_out_ev, e.s()), "recording CPU prefill output event");
        pf.cpu_out_pending = true;
        if (e.prof.on) {
            e.prof.chunk.cpu_experts += cpu_done_exp;
            e.prof.chunk.cpu_asgs += uint64_t(total_cpu_out);
            e.prof.chunk.cpu_ms += cpu_ms;
        }
    };

    if (use_nvme_pipe) {
        auto pick_hot_cands = [&](const std::vector<int> &pool, size_t max_n, bool require_hot) {
            std::vector<int> cands;
            cands.reserve(pool.size());
            for (int exp_id : pool) {
                const int tc = size_t(exp_id) < tail_cnt.size() ? tail_cnt[size_t(exp_id)] : 0;
                const size_t tot = buckets[size_t(exp_id)].size();
                if (require_hot && tc <= 0 && tot < 4u) continue;
                cands.push_back(exp_id);
            }
            const bool use_proj = proj.size() == size_t(E);
            const size_t n_pick = std::min(cands.size(), max_n);
            if (n_pick > 0) {
                std::partial_sort(cands.begin(), cands.begin() + ptrdiff_t(n_pick), cands.end(),
                                  [&](int a, int b) {
                                      if (use_proj && proj[size_t(a)] != proj[size_t(b)])
                                          return proj[size_t(a)] > proj[size_t(b)];
                                      const int ta = size_t(a) < tail_cnt.size() ? tail_cnt[size_t(a)] : 0;
                                      const int tb = size_t(b) < tail_cnt.size() ? tail_cnt[size_t(b)] : 0;
                                      if (ta != tb) return ta > tb;
                                      if (buckets[size_t(a)].size() != buckets[size_t(b)].size())
                                          return buckets[size_t(a)].size() > buckets[size_t(b)].size();
                                      return a < b;
                                  });
                cands.resize(n_pick);
            }
            return cands;
        };

        // 1) Pin CPU-lane RAM experts upfront; any unpinned experts fall back into GPU cold_uniq.
        std::vector<uint8_t> on_cpu_mask(size_t(E), 0u);
        std::vector<HostTierCpuAssignment> cpu_asgs;
        int total_cpu_out = 0;
        uint64_t cpu_done_exp = 0;
        if (!cpu_cold_ids.empty()) {
            std::vector<const char *> cpu_ptrs;
            e.bank->pin_host_tier_ram_hits_ext(local_layer, cpu_cold_ids, cpu_ptrs, async_cpu_guard.ext_blocks);
            async_cpu_guard.cache = e.bank.get();
            async_cpu_guard.layer = local_layer;
            size_t est_asgs = 0;
            for (size_t i = 0; i < cpu_cold_ids.size(); ++i)
                if (cpu_ptrs[i]) est_asgs += buckets[size_t(cpu_cold_ids[i])].size();
            if (est_asgs > 0) {
                if (pf.cpu_out_pending && pf.cpu_out_ev) {
                    ds41_check(cudaEventSynchronize(pf.cpu_out_ev),
                               "waiting for prior layer CPU prefill output upload");
                    pf.cpu_out_pending = false;
                }
                pf.ensure_cpu_out(est_asgs, H);
                cpu_asgs.reserve(est_asgs);
                for (size_t i = 0; i < cpu_cold_ids.size(); ++i) {
                    const int exp_id = cpu_cold_ids[i];
                    const char *blk = cpu_ptrs[i];
                    if (!blk) continue;
                    on_cpu_mask[size_t(exp_id)] = 1u;
                    ++cpu_done_exp;
                    for (int a_glob : buckets[size_t(exp_id)]) {
                        pf.h_cpu_asg[total_cpu_out] = a_glob;
                        cpu_asgs.push_back({a_glob / K, total_cpu_out, exp_id, blk});
                        ++total_cpu_out;
                    }
                }
            }
        }

        std::vector<int> res_uniq, cold_uniq;
        res_uniq.reserve(size_t(E));
        cold_uniq.reserve(size_t(E));
        for (int exp_id = 0; exp_id < E; ++exp_id) {
            if (buckets[size_t(exp_id)].empty() || on_cpu_mask[size_t(exp_id)]) continue;
            if (ready && res_mask[size_t(exp_id)]) res_uniq.push_back(exp_id);
            else cold_uniq.push_back(exp_id);
        }
        std::sort(res_uniq.begin(), res_uniq.end(),
                  [&](int a, int b) { return buckets[size_t(a)].size() > buckets[size_t(b)].size(); });
        std::sort(cold_uniq.begin(), cold_uniq.end(),
                  [&](int a, int b) { return buckets[size_t(a)].size() > buckets[size_t(b)].size(); });

        // 2) Cold first-turn bootstrap: build lazy VRAM bank with up to min(planned_slots, 8) hottest experts
        //    so bank_ready flips true and the remaining cold experts stream through the 3-stage pipeline.
        //    Borrowed layers skip VRAM bank construction completely (transient scratch uses their saved layout).
        bool layer_ready = ready || layer_borrowed;
        bool bootstrapped_cold = false;
        int seed_lot_n = 0;
        if (!layer_borrowed && !layer_ready && !cold_uniq.empty()) {
            gate.check();
            const auto seed_lot = pick_hot_cands(cold_uniq, size_t(std::min(planned_slots, 8)), false);
            seed_lot_n = int(seed_lot.size());
            std::vector<uint8_t> in_seed(size_t(E), 0u);
            for (int exp_id : seed_lot) in_seed[size_t(exp_id)] = 1u;
            cold_uniq.erase(std::remove_if(cold_uniq.begin(), cold_uniq.end(),
                                           [&](int exp_id) { return in_seed[size_t(exp_id)] != 0u; }),
                            cold_uniq.end());
            const auto seed_slots = e.bank->prepare_prefill_lot(local_layer, seed_lot, 0, /*protect_scan=*/false);
            exec_loaded_lot(e.bank->gate(), e.bank->up(), e.bank->down(), seed_lot, seed_slots,
                            e.bank->slots(local_layer), [&]() { e.bank->wait_misses(); });
            layer_ready = e.bank->bank_ready(local_layer);
            bootstrapped_cold = layer_ready;
        }
        const int cur_bank_slots = (!layer_borrowed && layer_ready) ? e.bank->slots(local_layer) : planned_slots;

        // 3) RAM-only VRAM warmup lot (interleaved behind NVMe reads in `on_between_waves`, 0 extra NVMe reads):
        //    Only run on freshly-bootstrapped cold banks to fill empty VRAM slots from already-RAM-resident hot
        //    experts; already-built warm banks rely on decode's free peer-wait async promotions and keep warm
        //    decode residents intact instead of paying synchronous D2H+H2D prefill swaps.
        const int scan_slots = ExpertHeatPolicy::scan_slots_for(cur_bank_slots);
        (void) scan_slots;
        ExtPinGuard warm_pin_guard;
        std::vector<int> warm_ram_lot;
        const size_t warm_cap =
            (!layer_borrowed && bootstrapped_cold && cur_bank_slots > seed_lot_n)
                ? size_t(cur_bank_slots - seed_lot_n)
                : 0u;
        if (warm_cap > 0u && !cold_uniq.empty() && ht) {
            std::vector<int> ram_pool;
            ram_pool.reserve(cold_uniq.size());
            for (int exp_id : cold_uniq)
                if (ht->peek(local_layer, exp_id) >= 0) ram_pool.push_back(exp_id);
            const auto cand_warm = pick_hot_cands(ram_pool, warm_cap, /*require_hot=*/!bootstrapped_cold);
            if (!cand_warm.empty()) {
                std::vector<const char *> warm_ptrs;
                warm_pin_guard.cache = e.bank.get();
                warm_pin_guard.layer = local_layer;
                e.bank->pin_host_tier_ram_hits_ext(local_layer, cand_warm, warm_ptrs, warm_pin_guard.ext_blocks);
                std::vector<uint8_t> in_warm(size_t(E), 0u);
                warm_ram_lot.reserve(cand_warm.size());
                for (size_t i = 0; i < cand_warm.size(); ++i) {
                    if (i < warm_ptrs.size() && warm_ptrs[i]) {
                        warm_ram_lot.push_back(cand_warm[i]);
                        in_warm[size_t(cand_warm[i])] = 1u;
                    }
                }
                if (!warm_ram_lot.empty()) {
                    cold_uniq.erase(std::remove_if(cold_uniq.begin(), cold_uniq.end(),
                                                   [&](int exp_id) { return in_warm[size_t(exp_id)] != 0u; }),
                                    cold_uniq.end());
                }
            }
        }
        std::vector<int> hot_lot;

        // 5) Partition remaining cold experts into ext-pinned RAM hits (scr_cold) and NVMe misses (nvme_cold).
        ExtPinGuard ram_pin_guard;
        std::vector<int> scr_cold_ids, nvme_cold_ids;
        std::vector<const char *> scr_cold_ptrs;
        if (layer_ready && !cold_uniq.empty()) {
            const int active_blocks = e.host_tier->class_active_blocks(local_layer);
            const int rem_pin = std::max(0, active_blocks - std::max(K, 8) -
                                                int(async_cpu_guard.ext_blocks.size()) -
                                                int(warm_pin_guard.ext_blocks.size()));
            const size_t n_try = std::min(cold_uniq.size(), size_t(rem_pin));
            if (n_try > 0) {
                std::vector<int> try_ids(cold_uniq.begin(), cold_uniq.begin() + ptrdiff_t(n_try));
                std::vector<const char *> try_ptrs;
                ram_pin_guard.cache = e.bank.get();
                ram_pin_guard.layer = local_layer;
                e.bank->pin_host_tier_ram_hits_ext(local_layer, try_ids, try_ptrs, ram_pin_guard.ext_blocks);
                scr_cold_ids.reserve(n_try);
                scr_cold_ptrs.reserve(n_try);
                nvme_cold_ids.reserve(cold_uniq.size());
                for (size_t i = 0; i < n_try; ++i) {
                    if (i < try_ptrs.size() && try_ptrs[i]) {
                        scr_cold_ids.push_back(try_ids[i]);
                        scr_cold_ptrs.push_back(try_ptrs[i]);
                    } else {
                        nvme_cold_ids.push_back(try_ids[i]);
                    }
                }
                for (size_t i = n_try; i < cold_uniq.size(); ++i) nvme_cold_ids.push_back(cold_uniq[i]);
            } else {
                nvme_cold_ids = std::move(cold_uniq);
            }
        }

        // Sort NVMe cold experts by ascending expert ID for sequential shard file offsets (matching NemoChonk).
        // When HostTier is mostly empty for this layer (cold first turn), read the hottest `free_share` experts
        // first (still sorted ascending by ID) so they claim the layer's free HostTier RAM blocks instead of
        // letting arbitrary low-ID cold experts [0..free_share-1] fill RAM and spill hot high-ID experts.
        if (ht) {
            const int layer_share = std::max(0, ht->layer_blocks_share(local_layer));
            const int free_share = std::max(0, layer_share - ht->layer_resident(local_layer));
            if (free_share >= 16 && nvme_cold_ids.size() > size_t(free_share)) {
                auto hot_part = pick_hot_cands(nvme_cold_ids, size_t(free_share), /*require_hot=*/false);
                std::vector<uint8_t> in_hot_part(size_t(E), 0u);
                for (int id : hot_part) in_hot_part[size_t(id)] = 1u;
                std::vector<int> cold_part;
                cold_part.reserve(nvme_cold_ids.size() - hot_part.size());
                for (int id : nvme_cold_ids)
                    if (!in_hot_part[size_t(id)]) cold_part.push_back(id);
                std::sort(hot_part.begin(), hot_part.end());
                std::sort(cold_part.begin(), cold_part.end());
                nvme_cold_ids.clear();
                nvme_cold_ids.reserve(hot_part.size() + cold_part.size());
                nvme_cold_ids.insert(nvme_cold_ids.end(), hot_part.begin(), hot_part.end());
                nvme_cold_ids.insert(nvme_cold_ids.end(), cold_part.begin(), cold_part.end());
            } else {
                std::sort(nvme_cold_ids.begin(), nvme_cold_ids.end());
            }
        } else {
            std::sort(nvme_cold_ids.begin(), nvme_cold_ids.end());
        }

        // On a freshly-bootstrapped cold bank (only seed_lot_n + warm_ram_lot filled so far), pre-select the
        // hottest remaining experts to populate every empty VRAM slot from HostTier RAM as NVMe waves land
        // (hidden behind in-flight NVMe reads, 0 extra NVMe reads or compute, full VRAM banks before decode #1).
        std::vector<int> cold_fill_targets;
        int cold_filled_slots = seed_lot_n + int(warm_ram_lot.size());
        if (!layer_borrowed && bootstrapped_cold && cur_bank_slots > cold_filled_slots && ht &&
            !nvme_cold_ids.empty()) {
            cold_fill_targets = pick_hot_cands(nvme_cold_ids, size_t(cur_bank_slots - cold_filled_slots),
                                               /*require_hot=*/false);
        }

        // 6) HostTier admission mask: protect active layer experts and grant bounded eviction budget to hot misses.
        //    On warm incremental turns, keep RAM eviction budget tight (2..4/layer instead of up to 16/layer) so
        //    prefill tool/code dumps do not evict hundreds of warm decode/reasoning experts right before decode.
        std::vector<uint8_t> admit_mask(size_t(E), HostExpertTier::kAdmitInactive);
        int cold_evict_budget = 0;
        if (ht && ht->frequency_admission() && !nvme_cold_ids.empty()) {
            for (int exp_id = 0; exp_id < E; ++exp_id)
                if (!buckets[size_t(exp_id)].empty()) admit_mask[size_t(exp_id)] = HostExpertTier::kAdmitProtected;
            const int layer_share = std::max(1, ht->layer_blocks_share(local_layer));
            const size_t max_ev = incremental_warm
                                      ? (n_tokens >= 1024 ? 4u : 2u)
                                      : std::clamp<size_t>(size_t(layer_share / 8), 4u, 16u);
            const auto ev_ids = pick_hot_cands(nvme_cold_ids, max_ev, /*require_hot=*/true);
            for (int exp_id : ev_ids) admit_mask[size_t(exp_id)] = HostExpertTier::kAdmitHotEvict;
            cold_evict_budget = int(ev_ids.size());
        }

        size_t warm_ram_off = 0;
        auto run_warm_ram_step = [&](size_t max_n) {
            if (warm_ram_off >= warm_ram_lot.size() || max_n == 0) return;
            const size_t cnt = std::min(max_n, warm_ram_lot.size() - warm_ram_off);
            std::vector<int> sub(warm_ram_lot.begin() + ptrdiff_t(warm_ram_off),
                                 warm_ram_lot.begin() + ptrdiff_t(warm_ram_off + cnt));
            const auto lot_slots = e.bank->prepare_prefill_lot(local_layer, sub, 0, /*protect_scan=*/false);
            warm_ram_off += cnt;
            const size_t unpin_n = std::min(cnt, warm_pin_guard.ext_blocks.size());
            if (unpin_n > 0) {
                std::vector<int> sub_blocks(warm_pin_guard.ext_blocks.begin(),
                                            warm_pin_guard.ext_blocks.begin() + ptrdiff_t(unpin_n));
                warm_pin_guard.ext_blocks.erase(warm_pin_guard.ext_blocks.begin(),
                                                warm_pin_guard.ext_blocks.begin() + ptrdiff_t(unpin_n));
                e.bank->unpin_host_tier_ext(local_layer, sub_blocks);
            }
            exec_loaded_lot(e.bank->gate(), e.bank->up(), e.bank->down(), sub, lot_slots, cur_bank_slots,
                            [&]() { e.bank->wait_misses(); });
        };

        auto run_cold_fill_step = [&](size_t max_n) {
            if (!bootstrapped_cold || cold_fill_targets.empty() || cold_filled_slots >= cur_bank_slots || !ht ||
                max_n == 0)
                return;
            const size_t cap_n = std::min(max_n, size_t(cur_bank_slots - cold_filled_slots));
            std::vector<int> ready_sub;
            ready_sub.reserve(cap_n);
            std::vector<int> still_pending;
            still_pending.reserve(cold_fill_targets.size());
            for (int exp_id : cold_fill_targets) {
                if (ready_sub.size() < cap_n && !e.bank->resident(local_layer, exp_id) &&
                    ht->peek(local_layer, exp_id) >= 0) {
                    ready_sub.push_back(exp_id);
                } else if (!e.bank->resident(local_layer, exp_id)) {
                    still_pending.push_back(exp_id);
                }
            }
            cold_fill_targets.swap(still_pending);
            if (!ready_sub.empty()) {
                (void) e.bank->prepare_prefill_lot(local_layer, ready_sub, 0, /*protect_scan=*/false);
                cold_filled_slots += int(ready_sub.size());
            }
        };

        // 7) Run the shared 3-stage NVMe || PCIe transient scratch || GPU || CPU-lane wave pipeline.
        // Leave 2 physical cores free for ReadPool when NVMe is active so CPU lane never starves NVMe I/O.
        const int base_cpu_th = e.cpu_exec ? e.cpu_exec->threads() : 0;
        const int cpu_pf_threads =
            (nvme_cold_ids.size() >= 12u && base_cpu_th >= 4) ? std::max(2, base_cpu_th - 2) : base_cpu_th;
        if (e.tier_log.on) {
            e.tier_log.pf.exps_res += uint64_t(res_uniq.size());
            e.tier_log.pf.exps_ram += uint64_t(scr_cold_ids.size());
            e.tier_log.pf.exps_cpu += cpu_done_exp;
            e.tier_log.pf.exps_nvme += uint64_t(nvme_cold_ids.size());
            e.tier_log.pf.exps_hot += uint64_t(warm_ram_lot.size() + hot_lot.size());
        }
        PrefillWaveStats pf_ws{};
        ReadIntoGuard read_guard{e.bank.get(), {}};
        cudaStream_t h2d_stream = e.bank_miss_stream ? e.bank_miss_stream : e.s();
        run_prefill_wave_pipeline(
            *e.bank, local_layer, scr_slots, h2d_stream, e.pf_nvme_ring, read_guard,
            scr_cold_ids, scr_cold_ptrs, nvme_cold_ids,
            &cold_evict_budget, &admit_mask, /*pre_waves=*/nullptr,
            [&]() {
                const auto t_res0 = e.tier_log.on ? Ds41Prof::Clock::now() : Ds41Prof::Clock::time_point{};
                if (!res_uniq.empty()) {
                    gate.check();
                    const auto res_slots = e.bank->prepare_prefill_lot(local_layer, res_uniq, 0, /*protect_scan=*/false);
                    exec_loaded_lot(e.bank->gate(), e.bank->up(), e.bank->down(), res_uniq, res_slots,
                                    cur_bank_slots, [&]() { e.bank->wait_misses(); });
                    (void) cudaStreamQuery(e.s());
                }
                if (e.tier_log.on) e.tier_log.pf.res_ms += Ds41Prof::ms_between(t_res0, Ds41Prof::Clock::now());
                if (!cpu_asgs.empty()) {
                    if (xh_d2h_pending) {
                        ds41_check(cudaEventSynchronize(pf.xh_done_ev),
                                   "waiting for layer-major CPU activation D2H");
                        xh_d2h_pending = false;
                    }
                    async_cpu_guard.exec = e.cpu_exec.get();
                    e.cpu_exec->start_async_f16(e.layer_cpu_desc[size_t(local_layer)],
                                                reinterpret_cast<const uint16_t *>(pf.h_cpu_xh), n_tokens,
                                                std::move(cpu_asgs), pf.h_cpu_out, cpu_pf_threads);
                } else if (xh_d2h_pending) {
                    ds41_check(cudaStreamWaitEvent(e.s(), pf.xh_done_ev, 0),
                               "ordering unused layer-major CPU activation D2H");
                    xh_d2h_pending = false;
                }
            },
            [&](const MixedExpertCache::TransientScratchBatch &batch,
                const std::vector<int> &ids_w, const std::vector<int> &slots_w,
                bool /*is_nvme*/, auto &&wait_fn) {
                exec_loaded_lot(batch.gate, batch.up, batch.down, ids_w, slots_w, scr_slots, wait_fn,
                                /*meta_on_compute=*/true);
            },
            [&](bool nvme_busy) {
                gate.check();
                if (nvme_busy) {
                    const auto t_h0 = e.tier_log.on ? Ds41Prof::Clock::now() : Ds41Prof::Clock::time_point{};
                    if (warm_ram_off < warm_ram_lot.size()) run_warm_ram_step(16u);
                    else if (!cold_fill_targets.empty()) run_cold_fill_step(8u);
                    if (e.tier_log.on) e.tier_log.pf.hot_ms += Ds41Prof::ms_between(t_h0, Ds41Prof::Clock::now());
                }
            },
            []() {},
            e.tier_log.on ? &pf_ws : nullptr, "deepseek41");
        if (e.tier_log.on) {
            e.tier_log.pf.nvme_wait_ms += pf_ws.nvme_wait_ms;
            e.tier_log.pf.nvme_gpu_ms += pf_ws.nvme_gpu_ms;
            e.tier_log.pf.ram_gpu_ms += pf_ws.ram_gpu_ms;
        }

        finish_and_scatter_cpu(total_cpu_out, cpu_done_exp);
        ram_pin_guard.unpin_now();
        {
            const auto t_h0 = e.tier_log.on ? Ds41Prof::Clock::now() : Ds41Prof::Clock::time_point{};
            while (warm_ram_off < warm_ram_lot.size()) {
                gate.check();
                run_warm_ram_step(16u);
            }
            if (e.tier_log.on && !warm_ram_lot.empty())
                e.tier_log.pf.hot_ms += Ds41Prof::ms_between(t_h0, Ds41Prof::Clock::now());
        }
        warm_pin_guard.unpin_now();
        if (!hot_lot.empty()) {
            gate.check();
            const auto hot_slots = e.bank->prepare_prefill_lot(local_layer, hot_lot, 0, /*protect_scan=*/false);
            exec_loaded_lot(e.bank->gate(), e.bank->up(), e.bank->down(), hot_lot, hot_slots,
                            cur_bank_slots, [&]() { e.bank->wait_misses(); });
        }
        if (bootstrapped_cold && ht) {
            // Drain any remaining cold_fill_targets that landed in the final NVMe waves (async H2D from pinned RAM,
            // 0 disk reads) and top up any still-empty slots from RAM-resident hottest prompt experts so decode #1
            // starts with full VRAM banks instead of ~8/67 slots.
            while (!cold_fill_targets.empty() && cold_filled_slots < cur_bank_slots) {
                const int prev = cold_filled_slots;
                run_cold_fill_step(16u);
                if (cold_filled_slots == prev) break;
            }
            const int rem_empty = cur_bank_slots - cold_filled_slots;
            if (rem_empty > 0) {
                std::vector<int> refill_pool;
                refill_pool.reserve(size_t(E));
                for (int exp_id = 0; exp_id < E; ++exp_id) {
                    if (buckets[size_t(exp_id)].empty() || e.bank->resident(local_layer, exp_id)) continue;
                    if (ht->peek(local_layer, exp_id) >= 0) refill_pool.push_back(exp_id);
                }
                auto fill_ids = pick_hot_cands(refill_pool, size_t(rem_empty), /*require_hot=*/false);
                for (size_t off = 0; off < fill_ids.size(); off += 16u) {
                    const size_t cnt = std::min<size_t>(16u, fill_ids.size() - off);
                    std::vector<int> sub(fill_ids.begin() + ptrdiff_t(off),
                                         fill_ids.begin() + ptrdiff_t(off + cnt));
                    (void) e.bank->prepare_prefill_lot(local_layer, sub, 0, /*protect_scan=*/false);
                }
            }
        }
        temp_bank.bank = nullptr;
        if (down_b_dst)
            moe_common::moe_sum(down_b_dst, weights_dst, e.cfg.n_expert_shared ? y_dst : nullptr, y_dst, K, H, e.s(),
                                n_tokens);
        return;
    }

    auto run_gpu_lot = [&](const std::vector<int> &planned_lot, bool protect_scan) {
        size_t lot_cursor = 0;
        while (lot_cursor < planned_lot.size()) {
            gate.check();
            std::vector<int> live_sub;
            const bool whole_lot = lot_cursor == 0 &&
                (active_miss_lot <= 0 || int(planned_lot.size()) <= active_miss_lot);
            const std::vector<int> &lot = whole_lot
                ? ((lot_cursor = planned_lot.size()), planned_lot)
                : (live_sub = ds41_take_live_sublot(planned_lot, lot_cursor, active_miss_lot,
                                                    [&](int exp_id) { return e.bank->resident(local_layer, exp_id); }));
            const auto phys = e.bank->prepare_prefill_lot(local_layer, lot, layer_borrowed ? temp_slots : 0, protect_scan);
            exec_loaded_lot(e.bank->gate(), e.bank->up(), e.bank->down(), lot, phys, slots_bank,
                            [&]() { e.bank->wait_misses(); });
        }
    };

    size_t start_li = 0;
    if (!cpu_cold_ids.empty() && !planned.lots.empty() &&
        (planned.is_cold_lot.empty() || planned.is_cold_lot[0] == 0)) {
        run_gpu_lot(planned.lots[0], false);
        (void)cudaStreamQuery(e.s());
        start_li = 1;
    }

    std::vector<int> cpu_fallback_ids;
    int total_cpu_out = 0;
    uint64_t cpu_done_exp = 0;
    if (!cpu_cold_ids.empty()) {
        std::vector<const char *> cpu_ptrs;
        e.bank->pin_host_tier_ram_hits_ext(local_layer, cpu_cold_ids, cpu_ptrs, async_cpu_guard.ext_blocks);
        async_cpu_guard.cache = e.bank.get();
        async_cpu_guard.layer = local_layer;
        active_miss_lot = miss_lot_for_pins(int(async_cpu_guard.ext_blocks.size()));

        size_t est_asgs = 0;
        for (size_t i = 0; i < cpu_cold_ids.size(); ++i)
            if (cpu_ptrs[i]) est_asgs += buckets[size_t(cpu_cold_ids[i])].size();
        if (est_asgs > 0) {
            if (pf.cpu_out_pending && pf.cpu_out_ev) {
                ds41_check(cudaEventSynchronize(pf.cpu_out_ev),
                           "waiting for prior layer CPU prefill output upload");
                pf.cpu_out_pending = false;
            }
            pf.ensure_cpu_out(est_asgs, H);
            std::vector<HostTierCpuAssignment> cpu_asgs;
            cpu_asgs.reserve(est_asgs);
            for (size_t i = 0; i < cpu_cold_ids.size(); ++i) {
                const int exp_id = cpu_cold_ids[i];
                const char *blk = cpu_ptrs[i];
                if (!blk) {
                    cpu_fallback_ids.push_back(exp_id);
                    continue;
                }
                ++cpu_done_exp;
                for (int a_glob : buckets[size_t(exp_id)]) {
                    pf.h_cpu_asg[total_cpu_out] = a_glob;
                    cpu_asgs.push_back({a_glob / K, total_cpu_out, exp_id, blk});
                    ++total_cpu_out;
                }
            }
            if (xh_d2h_pending) {
                ds41_check(cudaEventSynchronize(pf.xh_done_ev),
                           "waiting for layer-major CPU activation D2H");
                xh_d2h_pending = false;
            }
            async_cpu_guard.exec = e.cpu_exec.get();
            e.cpu_exec->start_async_f16(e.layer_cpu_desc[size_t(local_layer)],
                                        reinterpret_cast<const uint16_t *>(pf.h_cpu_xh), n_tokens,
                                        std::move(cpu_asgs), pf.h_cpu_out);
        } else {
            for (int exp_id : cpu_cold_ids) cpu_fallback_ids.push_back(exp_id);
        }
    }
    if (xh_d2h_pending) {
        ds41_check(cudaStreamWaitEvent(e.s(), pf.xh_done_ev, 0),
                   "ordering unused layer-major CPU activation D2H");
        xh_d2h_pending = false;
    }

    for (size_t li = start_li; li < planned.lots.size(); ++li) {
        const bool protect_scan = li < planned.is_cold_lot.size() && planned.is_cold_lot[li] != 0;
        run_gpu_lot(planned.lots[li], protect_scan);
    }
    if (!cpu_fallback_ids.empty()) {
        const size_t fb_cap = size_t(std::max(1, ExpertHeatPolicy::scan_slots_for(planned_slots)));
        for (size_t off = 0; off < cpu_fallback_ids.size(); off += fb_cap) {
            const size_t end = std::min(cpu_fallback_ids.size(), off + fb_cap);
            std::vector<int> fb_lot(cpu_fallback_ids.begin() + ptrdiff_t(off),
                                    cpu_fallback_ids.begin() + ptrdiff_t(end));
            run_gpu_lot(fb_lot, /*protect_scan=*/true);
        }
    }

    finish_and_scatter_cpu(total_cpu_out, cpu_done_exp);
    if (layer_borrowed) {
        temp_bank.bank = nullptr;
        e.bank->release_bank(local_layer);
    }
    if (e.route_trace.prefill) {
        std::vector<int> trace_ids(routed_ids, routed_ids + total_asg);
        e.trace_prefill_layer(l, wpos, n_tokens, trace_ids, before);
    }
    if (down_b_dst)
        moe_common::moe_sum(down_b_dst, weights_dst, e.cfg.n_expert_shared ? y_dst : nullptr, y_dst, K, H, e.s(),
                            n_tokens);
}

}  // namespace tqllm
