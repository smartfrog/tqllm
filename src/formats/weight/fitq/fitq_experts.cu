#include "common.cuh"
#include "fitq_act.cuh"

#include <optional>

namespace tqllm::fitq {
namespace {

constexpr int expert_tile = 32, row_tile = 128;

__device__ const FitqSlot & slot_header(const Mat & bank, int slot) {
    return *reinterpret_cast<const FitqSlot *>(static_cast<const char *>(bank.p) + size_t(slot) * bank.layout);
}

__device__ Mat slot_matrix(const FitqSlot & h) {
    const auto * scales = in_signs(h) + h.sign_bytes;
    const size_t stream = fitq_stream_offset(h, true);
    Mat m;
    m.p = reinterpret_cast<const char *>(&h) + stream;
    m.rows = h.rows;
    m.cols = h.cols;
    m.aux = scales;
    return m;
}

__device__ float rotation_gain(int log2) {
    // Multiplying by a power of two preserves the rounded sqrt(1/2) exactly.
    return ldexpf(log2 % 2 ? 0.7071067811865475f : 1.f, -(log2 / 2));
}

template<class T>
__global__ void fitq_expert_act_k(Mat gate, Mat up, const T * input, ExpertRoutes routes, bool per_assignment,
                                  A8Act gate_act, A8Act up_act) {
    extern __shared__ float x[];
    __shared__ float maxima[8];
    int assignment = blockIdx.x, slot;
    if (routes.counts) {
        slot = blockIdx.y;
        if (assignment >= routes.counts[slot]) return;
        assignment = routes.assignments[size_t(slot) * routes.list_stride + assignment];
    } else {
        slot = routes.slots[assignment];
        if (slot < 0) return;
    }
    const auto & h = slot_header(blockIdx.z ? up : gate, slot);
    const int row = per_assignment ? assignment : assignment / routes.topk;
    activate_row(input + size_t(row) * gate.cols, gate.cols, in_signs(h), 1 << h.rot_in_log2,
                 rotation_gain(h.rot_in_log2), blockIdx.z ? up_act : gate_act, assignment, x, maxima);
}

// Each warp produces a 16-row stripe. The packed weight registers are reused
// for all the MMA columns in the tile before advancing in K.
template<int Code, int Columns>
__device__ __noinline__ void expert_dot(const Mat & m, A8Act act, const int * assignments, int count,
                                        int row0, int * dots) {
    const int lane = threadIdx.x % 32, g = lane / 4, t = lane % 4;
    const int words = act_stride(m.cols) / 4;
    const auto * x = reinterpret_cast<const uint32_t *>(act.q);
    for (int rb = row0 + 16 * (threadIdx.x / 32); rb < min(row0 + row_tile, m.rows); rb += 64) {
        const int row = rb + g;
        int sums[Columns / 8][4] = {};
        for (int col = 4 * t; col < words * 4; col += 32) {
            const uint32_t a0 = signed_weight4<Code>(m, row, col);
            const uint32_t a1 = signed_weight4<Code>(m, row + 8, col);
            const uint32_t a2 = signed_weight4<Code>(m, row, col + 16);
            const uint32_t a3 = signed_weight4<Code>(m, row + 8, col + 16);
            #pragma unroll
            for (int j = 0; j < Columns / 8; ++j) {
                const int c = j * 8 + g;
                const size_t at = size_t(assignments[c]) * words + col / 4;
                const uint32_t b0 = c < count ? x[at] : 0;
                const uint32_t b1 = c < count ? x[at + 4] : 0;
                tqllm_dev::mma_s8(sums[j], a0, a1, a2, a3, b0, b1);
            }
        }
        #pragma unroll
        for (int j = 0; j < Columns / 8; ++j) {
            const int c = j * 8 + 2 * t;
            int * dest = dots + c * row_tile + row - row0;
            if (c < count) { dest[0] = sums[j][0]; dest[8] = sums[j][2]; }
            if (c + 1 < count) { dest[row_tile] = sums[j][1]; dest[row_tile + 8] = sums[j][3]; }
        }
    }
}

template<int Columns>
__global__ void fitq_expert_project_k(Mat gate, Mat up, ExpertRoutes routes, A8Act gate_act, A8Act up_act,
                                      ExpertOutput gate_out, ExpertOutput up_out, bool bf16, bool shared) {
    constexpr bool grouped = Columns == expert_tile;
    int slot, count, first;
    if constexpr (grouped) {
        const int tiles = (routes.list_stride + expert_tile - 1) / expert_tile;
        slot = blockIdx.x / tiles;
        first = (blockIdx.x % tiles) * expert_tile;
        count = min(expert_tile, routes.counts[slot] - first);
        if (count <= 0) return;
    } else {
        first = blockIdx.x;
        slot = routes.slots[first];
        if (slot < 0) return;
        count = 1;
    }
    const auto & h = slot_header(blockIdx.z ? up : gate, slot);
    const auto m = slot_matrix(h);
    const auto act = blockIdx.z ? up_act : gate_act;
    const auto out = blockIdx.z ? up_out : gate_out;
    const int row0 = blockIdx.y * row_tile, row = row0 + threadIdx.x;
    __shared__ int assignments[Columns], inputs[Columns], totals[Columns], dots[Columns * row_tile];
    __shared__ float steps[Columns], rotated[Columns * row_tile];
    if (threadIdx.x < Columns) {
        const int c = threadIdx.x;
        int a = 0, x = 0;
        if (c < count) {
            a = grouped ? routes.assignments[size_t(slot) * routes.list_stride + first + c] : first;
            x = shared ? a / routes.topk : a;
            int total = 0;
            for (int i = 0; i < sum_stride(m.cols); ++i) total += act.sum[size_t(x) * sum_stride(m.cols) + i];
            totals[c] = total;
            steps[c] = __fdiv_rn(act.amax[x], 127.f);
        }
        assignments[c] = a;
        inputs[c] = x;
    }
    __syncthreads();
    switch (h.code) {
        case 0: expert_dot<0, Columns>(m, act, inputs, count, row0, dots); break;
        case 1: expert_dot<1, Columns>(m, act, inputs, count, row0, dots); break;
        case 2: expert_dot<2, Columns>(m, act, inputs, count, row0, dots); break;
        case 3: expert_dot<3, Columns>(m, act, inputs, count, row0, dots); break;
        case 4: expert_dot<4, Columns>(m, act, inputs, count, row0, dots); break;
        case 5: expert_dot<5, Columns>(m, act, inputs, count, row0, dots); break;
        case 6: expert_dot<6, Columns>(m, act, inputs, count, row0, dots); break;
        case 7: expert_dot<7, Columns>(m, act, inputs, count, row0, dots); break;
        default: asm("trap;"); return;
    }
    __syncthreads();

    const int block = 1 << h.rot_out_log2;
    const float gain = rotation_gain(h.rot_out_log2);
    const float scale = row < m.rows ? __half2float(static_cast<const __half *>(m.aux)[row]) : 0;
    for (int c = 0; c < count; ++c) {
        const int i = c * row_tile + threadIdx.x;
        float y = 0;
        if (row < m.rows) {
            const int dot = dots[i];
            if (out.dots) out.dots[size_t(assignments[c]) * m.rows + row] = dot;
            y = __fmul_rn(scaled_dot(h, dot, totals[c], steps[c], scale), gain);
        }
        rotated[i] = y;
    }
    __syncthreads();
    fwht(rotated, count * row_tile, block);
    if (row >= m.rows) return;
    for (int c = 0; c < count; ++c) {
        const float y = rotated[c * row_tile + threadIdx.x];
        const float value = block == 1 ? y : signed_value(y, out_signs(h), row);
        const size_t i = size_t(assignments[c]) * m.rows + row;
        if (bf16) static_cast<__nv_bfloat16 *>(out.values)[i] = __float2bfloat16_rn(value);
        else static_cast<float *>(out.values)[i] = value;
    }
}

template<class T>
void project(const Mat & gate, const Mat & up, int rows, const T * input, const ExpertRoutes & routes,
             ExpertOutput eg, ExpertOutput eu, bool bf16, bool per_assignment, cudaStream_t s, void * workspace, A8Act shared) {
    if (routes.size() <= 0 || (routes.counts && routes.list_stride <= 0)) return;
    const int projections = up.p ? 2 : 1;
    const int a = routes.size(), cols = gate.cols;
    std::optional<Scratch> storage;
    auto g = shared, u = shared;
    if (!shared.q) {
        const size_t act_bytes = expert_a8_bytes(cols, a, false);
        if (!workspace) workspace = storage.emplace(projections * act_bytes, s).as<int8_t>();
        g = expert_a8_view(workspace, cols, a);
        if (up.p) u = expert_a8_view(static_cast<char *>(workspace) + act_bytes, cols, a);
        const dim3 act_grid(routes.counts ? routes.list_stride : a, routes.counts ? routes.slot_count : 1, projections);
        fitq_expert_act_k<<<act_grid, 256, size_t(cols) * sizeof(float), s>>>(gate, up, input, routes, per_assignment, g, u);
        check_cuda(cudaGetLastError());
    }
    const int tiles = routes.counts ? routes.slot_count * ((routes.list_stride + expert_tile - 1) / expert_tile) : a;
    const dim3 grid(tiles, (rows + row_tile - 1) / row_tile, projections);
    if (routes.counts)
        fitq_expert_project_k<expert_tile><<<grid, row_tile, 0, s>>>(gate, up, routes, g, u, eg, eu, bf16, shared.q != nullptr);
    else
        fitq_expert_project_k<8><<<grid, row_tile, 0, s>>>(gate, up, routes, g, u, eg, eu, bf16, shared.q != nullptr);
    check_cuda(cudaGetLastError());
    if (storage) storage->release();
}

} // namespace

size_t expert_a8_bytes(int cols, int assignments, bool paired) {
    return size_t(assignments) * (act_stride(cols) + sizeof(float) + sum_stride(cols) * sizeof(int)) * (paired ? 2 : 1);
}

A8Act expert_a8_view(void * workspace, int cols, int rows) {
    auto * q = static_cast<int8_t *>(workspace);
    auto * peak = q + size_t(rows) * act_stride(cols);
    return {q, reinterpret_cast<float *>(peak), reinterpret_cast<int *>(peak + rows * sizeof(float))};
}

void expert_gateup_a8(const Mat & g, const Mat & u, int rows, const float * x, const ExpertRoutes & routes,
                      ExpertOutput eg, ExpertOutput eu, bool bf16, cudaStream_t s, void * workspace, A8Act shared) {
    project(g, u, rows, x, routes, eg, eu, bf16, false, s, workspace, shared);
}

void expert_down_a8(const Mat & d, int rows, const __half * x, const ExpertRoutes & routes,
                    ExpertOutput ed, bool bf16, cudaStream_t s, void * workspace) {
    project(d, {}, rows, x, routes, ed, {}, bf16, true, s, workspace, {});
}

void expert_project_h(const Mat & m, int rows, const __half * x, const ExpertRoutes & routes,
                      __nv_bfloat16 * y, bool per_assignment, cudaStream_t s) {
    project(m, {}, rows, x, routes, {y}, {}, true, per_assignment, s, nullptr, {});
}

} // namespace tqllm::fitq
