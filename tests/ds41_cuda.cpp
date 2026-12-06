#include "ds41_kernels.cuh"
#include "moe_common.cuh"

#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <vector>

namespace {

void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

void test_attention_across_ring_wrap() {
    constexpr int width = 64, window = 3, count = 4, capacity = window + count - 1;
    float *storage = nullptr;
    check(cudaMallocManaged(&storage, sizeof(float) * (capacity + 3 * count + 1) * width));
    try {
        float *ring = storage;
        float *rows = ring + capacity * width;
        float *queries = rows + count * width;
        float *output = queries + count * width;
        float *sink = output + count * width;
        constexpr int start = 7;
        for (int p = start - window + 1; p < start; ++p)
            for (int d = 0; d < width; ++d) ring[p % capacity * width + d] = float(p + d) / 32;
        for (int t = 0; t < count; ++t)
            for (int d = 0; d < width; ++d) {
                rows[t * width + d] = float(start + t + d) / 32;
                queries[t * width + d] = float(t - d) / 32;
            }
        *sink = -0.5f;
        tqllm_cuda::ds41_swa_write_ring(rows, ring, width, capacity, start, count, nullptr);
        tqllm_cuda::ds41_sparse_attn(queries, sink, ring, nullptr, nullptr, nullptr, output,
                                    1, width, window, capacity, start, 0, 0.125f, false, count, nullptr);
        check(cudaDeviceSynchronize());
        for (int t = 0; t < count; ++t) {
            std::vector<double> weights(window);
            double denom = std::exp(*sink);
            for (int j = 0; j < window; ++j) {
                const int p = start + t - window + 1 + j;
                double dot = 0;
                for (int d = 0; d < width; ++d) dot += queries[t * width + d] * (double(p + d) / 32);
                denom += weights[j] = std::exp(dot * 0.125);
            }
            for (int d = 0; d < width; ++d) {
                double expected = 0;
                for (int j = 0; j < window; ++j)
                    expected += weights[j] * double(start + t - window + 1 + j + d) / 32;
                if (!(std::abs(output[t * width + d] - expected / denom) < 1e-6))
                    throw std::runtime_error("sliding attention differs across a wrapped prefill chunk");
            }
        }
    } catch (...) {
        cudaFree(storage);
        throw;
    }
    check(cudaFree(storage));
}

void test_partial_warp_fp4() {
    constexpr int width = 16;
    float *data = nullptr;
    check(cudaMallocManaged(&data, width * sizeof(float)));
    data[0] = 1.40625f;
    for (int i = 1; i < width; ++i) data[i] = 0.29296875f;
    tqllm_cuda::ds41_fp4_round(data, 1, width, width, true, nullptr);
    check(cudaDeviceSynchronize());
    bool exact = data[0] == 1.40625f && data[15] == 0.234375f;
    check(cudaFree(data));
    if (!exact) throw std::runtime_error("partial warp FP4 does not round midpoint to even");
}

void test_sqrt_softplus_epsilon() {
    struct Route {
        float logits[2], weights[2];
        int ids[2];
    };
    Route *route = nullptr;
    check(cudaMallocManaged(&route, sizeof(Route)));
    route->logits[0] = route->logits[1] = -86.f;
    tqllm_cuda::moe_common::route_sqrt_softplus(route->logits, nullptr, route->ids, route->weights,
                                               2, 2, true, 1.f, nullptr, 1);
    check(cudaDeviceSynchronize());
    const double p = std::sqrt(std::log1p(std::exp(-86.0)));
    const double expected = p / (2 * p + 1e-20);
    const bool correct = route->ids[0] == 0 && route->ids[1] == 1 &&
                         std::abs(route->weights[0] - expected) < 1e-6 && route->weights[0] == route->weights[1];
    check(cudaFree(route));
    if (!correct) throw std::runtime_error("sqrt-softplus router lost its sum-plus-epsilon normalization");
}

}  // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices) return 77;
    try {
        test_attention_across_ring_wrap();
        test_partial_warp_fp4();
        test_sqrt_softplus_epsilon();
    } catch (const std::exception &e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
