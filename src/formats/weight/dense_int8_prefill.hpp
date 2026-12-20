#pragma once
// Shared CUDA dense INT8 Tensor-Core prefill runner (Direct dequant_i8 + Slabbed dequant_rows_h -> int8_quant_rows)
// used by NemoChonk and DeepSeek-V4.1.
#include "common_kernels.cuh"
#include "dense_int8_plan.hpp"
#include "int8_gemm.cuh"
#include "weight_format.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>

namespace tqllm {

struct DenseInt8Runner {
    std::unique_ptr<tqllm_cuda::Int8Gemm> gemm;
    float * sw = nullptr;
    __half * dq_slab = nullptr;
    size_t dq_slab_elems = 0;
    size_t max_w = 0;
    int max_rows = 0;
    int chunk = 0;

    // Optional single-matrix weight cache: avoids redundant dequant_i8 / slab quant when the same matrix
    // is projected across multiple attention sub-chunks on the same stream. Callers MUST invoke
    // invalidate_weight_cache() whenever `w8()` is aliased or overwritten externally.
    const void * cached_w = nullptr;
    int cached_rows = 0;
    int cached_cols = 0;

    bool active() const noexcept { return gemm != nullptr && sw != nullptr && max_w > 0 && max_rows > 0 && chunk > 0; }
    int8_t * w8() const noexcept { return gemm ? gemm->w8() : nullptr; }

    void invalidate_weight_cache() noexcept {
        cached_w = nullptr;
        cached_rows = 0;
        cached_cols = 0;
    }

    void reset() noexcept {
        invalidate_weight_cache();
        gemm.reset();
        sw = nullptr;
        dq_slab = nullptr;
        dq_slab_elems = 0;
        max_w = 0;
        max_rows = 0;
        chunk = 0;
    }

    // Attempt INT8 Tensor-Core projection `output[n, w.rows] = input[n, w.cols] * w^T`.
    // - Accepts either pre-converted FP16 `input_h` (size >= n * w.cols) or FP32 `input_f32`
    //   (converted per chunk into `input_half_scratch` of capacity `input_half_elems`).
    // - If `alias_owner != nullptr`, sets `*alias_owner = nullptr` right before any write into `w8()`
    //   (for callers that alias `w8()` with a shared FP16 dequant buffer).
    // - Returns true when handled; false when ineligible or format declined (caller falls back to FP16/GEMM).
    bool try_project(const Mat & w, const float * input_f32, const __half * input_h,
                     __half * input_half_scratch, size_t input_half_elems,
                     float * output, int n, cudaStream_t s,
                     bool allow_i8 = true, const void ** alias_owner = nullptr,
                     const char * err_prefix = "tqllm") {
        if (!active() || !allow_i8 || !w.fmt || n <= 0) return false;
        const int min_n = dense_i8_min_tokens(w.fmt->has_gemm());
        if (n < min_n) return false;
        const size_t w_elems = size_t(w.rows) * size_t(w.cols);
        if (w_elems > max_w || w.rows > max_rows) return false;
        const int dq_align = w.fmt->dequant_rows_h_align();
        const DenseI8Path path = dense_i8_path(w.rows, w.cols, dq_align, w.fmt->has_dequant_i8());
        if (path == DenseI8Path::None) return false;

        bool w8_ready = (cached_w != nullptr && cached_w == w.p && cached_rows == w.rows && cached_cols == w.cols);
        if (!w8_ready) {
            if (path == DenseI8Path::Direct) {
                invalidate_weight_cache();
                if (alias_owner) *alias_owner = nullptr;
                w8_ready = w.fmt->dequant_i8(w, gemm->w8(), sw, s);
            } else if (const int slab_rows = dq_slab ? dense_i8_slab_rows(w.rows, w.cols, dq_align, dq_slab_elems) : 0;
                       slab_rows > 0) {
                invalidate_weight_cache();
                if (alias_owner) *alias_owner = nullptr;
                w8_ready = true;
                for (int r0 = 0; r0 < w.rows; r0 += slab_rows) {
                    const int nr = std::min(slab_rows, w.rows - r0);
                    bool ok = false;
                    if (r0 == 0 && nr == w.rows) {
                        w.fmt->dequant_h(w, dq_slab, s);
                        ok = true;
                    } else {
                        ok = w.fmt->dequant_rows_h(w, dq_slab, r0, nr, s);
                    }
                    if (!ok) {
                        w8_ready = false;
                        break;
                    }
                    tqllm_cuda::int8_quant_rows(dq_slab, nr, w.cols, w.cols,
                                                gemm->w8() + size_t(r0) * size_t(w.cols),
                                                sw + r0, s);
                }
            }
            if (w8_ready) {
                cached_w = w.p;
                cached_rows = w.rows;
                cached_cols = w.cols;
            }
        }
        if (!w8_ready) return false;

        int step = chunk;
        if (!input_h) {
            const size_t max_in = input_half_elems / size_t(std::max(1, w.cols));
            const size_t safe_i32 = size_t(std::numeric_limits<int>::max() / std::max(1, w.cols));
            step = int(std::min<size_t>({size_t(chunk), max_in, safe_i32}));
            if (step <= 0) {
                throw std::runtime_error(std::string(err_prefix) + ": projection width exceeds input_half buffer");
            }
        }
        for (int d = 0; d < n; d += step) {
            const int nd = std::min(step, n - d);
            const __half * xh = input_h ? (input_h + size_t(d) * size_t(w.cols)) : input_half_scratch;
            if (!input_h) {
                tqllm_cuda::common::f32_to_half(input_f32 + size_t(d) * size_t(w.cols),
                                                input_half_scratch, nd * w.cols, s);
            }
            float * out_d = output + size_t(d) * size_t(w.rows);
            gemm->quant_x(xh, w.cols, nd, w.cols, s);
            gemm->gemm_prequant(w.rows, w.cols, nd, reinterpret_cast<int32_t *>(out_d), w.rows, s);
            tqllm_cuda::int8_i32_to_f32_scaled(reinterpret_cast<const int32_t *>(out_d), out_d,
                                               nd, w.rows, sw, gemm->sx(), s);
        }
        return true;
    }
};

}  // namespace tqllm
