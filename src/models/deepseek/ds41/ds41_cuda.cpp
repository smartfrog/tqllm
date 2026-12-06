#include "ds41_cuda_impl.hpp"

#include "prefill_observer.hpp"
#include "tp_comm.hpp"

#include <algorithm>

namespace tqllm {
namespace {

using Clock = std::chrono::steady_clock;
uint64_t elapsed_us(Clock::time_point start, Clock::time_point end) {
    return uint64_t(std::chrono::duration_cast<std::chrono::microseconds>(end - start).count());
}

}  // namespace

void Ds41Cuda::synchronize() {
    ds41_check(cudaGetLastError(), "launching CUDA kernels");
    ds41_check(cudaStreamSynchronize(s()), "synchronizing CUDA stream");
}

void Ds41Cuda::lap(Ds41Prof::Phase phase) {
    if (!prof.on) return;
    synchronize();
    prof.lap(phase);
}

uint32_t Ds41Cuda::prefill_chunk(const uint32_t *ids, int index, int pos, int n, bool sample) {
    if (!prof.on) return forward(ids, pos, n, sample, nullptr, true);
    prof.begin_chunk(cache_stats());
    const uint32_t next = forward(ids, pos, n, sample, nullptr, true);
    prof.end_chunk(tp ? tp->rank() : 0, index, pos, n, cache_stats());
    return next;
}

void Ds41Cuda::validate(const uint32_t *ids, uint32_t pos, size_t n) const {
    if (pos > capacity || n > capacity - pos)
        throw std::invalid_argument("deepseek41: tokens exceed context capacity");
    if (pos && (!valid || pos != position))
        throw std::invalid_argument("deepseek41: forward requires consecutive positions or a restart at position zero");
    if (n && std::any_of(ids, ids + n, [&](uint32_t id) { return id >= vocab(); }))
        throw std::invalid_argument("deepseek41: token ID outside vocabulary");
}

uint32_t Ds41Cuda::step(uint32_t id, uint32_t pos, bool sample, float *capture) {
    validate(&id, pos, 1);
    first_logits_ready = false;
    return forward(&id, int(pos), 1, sample, capture);
}

bool Ds41Cuda::prefill_state(const std::vector<uint32_t> &ids, uint32_t pos) {
    validate(ids.data(), pos, ids.size());
    first_logits_ready = false;
    prof.begin_request();
    if (use_layer_major(ids.size())) {
        prefill_layer_major(ids.data(), int(pos), int(ids.size()), false);
    } else {
        for (size_t i = 0; i < ids.size(); i += chunk) {
            const int n = int(std::min<size_t>(chunk, ids.size() - i));
            prefill_chunk(ids.data() + i, int(i / chunk), int(pos + i), n, false);
            if ((!tp || tp->rank() == 0) && prefill_observer) {
                try { prefill_observer(uint32_t(i + n), uint32_t(ids.size()), 0); } catch (...) {}
            }
        }
    }
    if (prof.on) prof.end_request(tp ? tp->rank() : 0);
    return true;
}

void Ds41Cuda::spec_begin(const std::vector<uint32_t> &ids, uint32_t limit, int) {
    if (ids.empty()) throw std::invalid_argument("deepseek41: empty prompt");
    validate(ids.data(), 0, ids.size());
    const auto start = Clock::now();
    generated.clear();
    first_logits_ready = false;
    generation_limit = uint32_t(std::min<size_t>(limit, capacity - ids.size() + 1));
    prof.begin_request();
    if (use_layer_major(ids.size())) {
        pending_token = prefill_layer_major(ids.data(), 0, int(ids.size()), true);
    } else {
        for (size_t i = 0; i < ids.size(); i += chunk) {
            const int n = int(std::min<size_t>(chunk, ids.size() - i));
            pending_token = prefill_chunk(ids.data() + i, int(i / chunk), int(i), n, i + n == ids.size());
            if ((!tp || tp->rank() == 0) && prefill_observer) {
                try { prefill_observer(uint32_t(i + n), uint32_t(ids.size()), 0); } catch (...) {}
            }
        }
    }
    prefill_done = Clock::now();
    prefill_us = elapsed_us(start, prefill_done);
    if (prof.on) prof.end_request(tp ? tp->rank() : 0);
    first_logits_ready = scores != nullptr;
    if (generation_limit && (ignore_eos || pending_token != eos())) generated.push_back(pending_token);
}

bool Ds41Cuda::spec_advance() {
    if (generated.empty() || generated.size() >= generation_limit || position >= capacity) return false;
    if (!ignore_eos && pending_token == eos()) return false;
    pending_token = step(pending_token, position, true, nullptr);
    if (!ignore_eos && pending_token == eos()) return false;
    generated.push_back(pending_token);
    return true;
}

std::vector<uint32_t> Ds41Cuda::spec_finish(uint64_t *stats) {
    if (stats) {
        stats[0] = generated.empty() ? 0 : generated.size() - 1;
        stats[1] = stats[2] = 0;
        stats[3] = elapsed_us(prefill_done, Clock::now());
        stats[4] = prefill_us;
    }
    return std::move(generated);
}

std::vector<uint32_t> Ds41Cuda::generate_spec(const std::vector<uint32_t> &ids, uint32_t limit, int drafts, uint64_t *stats) {
    spec_begin(ids, limit, drafts);
    while (spec_advance()) {}
    return spec_finish(stats);
}

bool Ds41Cuda::first_logits(std::vector<float> &out) const {
    if (!first_logits_ready) return false;
    out.resize(cfg.vocab);
    ds41_check(cudaMemcpy(out.data(), scores, size_t(cfg.vocab) * sizeof(float), cudaMemcpyDeviceToHost), "reading logits");
    return true;
}

}  // namespace tqllm
