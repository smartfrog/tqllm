#pragma once

#include "fitq_mat.hpp"
#include "fitq_rules.hpp"
#include "weight_format.hpp"

#include <cmath>
#include <stdexcept>
#include <string>

namespace tqllm::fitq {

constexpr int block_in(uint32_t layout) { return 1 << (layout & 255); }
constexpr int block_out(uint32_t layout) { return 1 << (layout >> 8); }
inline float hadamard_scale(int block) { return float(1.0 / std::sqrt(double(block))); }

inline void check_cuda(cudaError_t result) {
    if (result != cudaSuccess) throw std::runtime_error(std::string("FITQ: ") + cudaGetErrorString(result));
}

// Stream-ordered scratch, including when a caller is recording a graph.
class Scratch {
    void * ptr_ = nullptr;
    cudaStream_t stream_;
public:
    Scratch(size_t bytes, cudaStream_t stream) : stream_(stream) { check_cuda(cudaMallocAsync(&ptr_, bytes, stream)); }
    ~Scratch() { if (ptr_) cudaFreeAsync(ptr_, stream_); }
    Scratch(const Scratch &) = delete;
    Scratch & operator=(const Scratch &) = delete;
    template<class T> T * as() const { return static_cast<T *>(ptr_); }
    void release() {
        check_cuda(cudaFreeAsync(ptr_, stream_));
        ptr_ = nullptr;
    }
};

using Mma = void (*)(const Mat &, A8Act, int, int, int, int *, cudaStream_t);
#define TQLLM_FITQ_MMA(code) void mma_##code(const Mat &, A8Act, int tokens, int tile, int splits, int *, cudaStream_t)
TQLLM_FITQ_MMA(t2);
TQLLM_FITQ_MMA(t2p5);
TQLLM_FITQ_MMA(t3);
TQLLM_FITQ_MMA(t3p5);
TQLLM_FITQ_MMA(t4);
TQLLM_FITQ_MMA(t5);
TQLLM_FITQ_MMA(t6);
TQLLM_FITQ_MMA(p8);
#undef TQLLM_FITQ_MMA

void activate(const Mat &, const float *, int tokens, A8Act, cudaStream_t);
void epilogue(const Mat &, A8Act, const int *, void *, bool bf16, int tokens, int splits, cudaStream_t);
void dequantize(const Mat &, __half *, cudaStream_t);
void matmul_original(const Mat &, const void * input, void * output, bool half_input, bool bf16_output,
                     int tokens, cudaStream_t);

// Validates one already repacked slot, with the checkpoint's projection shape.
void validate_expert_slot(const char * slot, size_t bytes, int rows, int cols);

// Decode and verify supply slot[a] (-1 skips an assignment). Prefill supplies
// a list of assignment indices per slot; a tile handles up to 32 entries.
struct ExpertRoutes {
    const int * slots = nullptr;
    const int * counts = nullptr;
    const int * assignments = nullptr;
    int tokens = 0, topk = 0;
    int slot_count = 0, list_stride = 0;
    int size() const { return tokens * topk; }
};

struct ExpertOutput {
    void * values;
    int * dots = nullptr;  // optional raw signed integer products, for parity checks
};

size_t expert_a8_bytes(int cols, int assignments, bool paired);
A8Act expert_a8_view(void * workspace, int cols, int rows);
void expert_gateup_a8(const Mat & g, const Mat & u, int rows, const float * x, const ExpertRoutes & routes,
                      ExpertOutput eg, ExpertOutput eu, bool bf16, cudaStream_t s, void * workspace = nullptr,
                      A8Act shared = {});
void expert_down_a8(const Mat & d, int rows, const __half * x, const ExpertRoutes & routes,
                    ExpertOutput ed, bool bf16, cudaStream_t s, void * workspace = nullptr);
void expert_project_h(const Mat & m, int rows, const __half * x, const ExpertRoutes & routes,
                      __nv_bfloat16 * y, bool per_assignment, cudaStream_t s);

} // namespace tqllm::fitq
