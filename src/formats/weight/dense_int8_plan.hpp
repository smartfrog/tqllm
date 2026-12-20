#pragma once
// Pure host planning helpers for dense INT8 Tensor-Core prefill (shared across MoE engines:
// NemoChonk, DeepSeek-V4.1). No CUDA headers so CPU-only plan unit tests can include directly.
#include <cstddef>
#include <cstdint>
#include <limits>

namespace tqllm {

// Dense INT8 prefill policy (--prefill-int8 on|off):
//   0  -> force OFF (100% FP16 dequant_h prefill)
//   1  -> force ON when hardware supports Int8Gemm (sm_80+)
//  -1  -> default ON on GPUs where Int8Gemm::default_on() is true (RTX 30/40/50)
inline bool dense_i8_enabled(int prefill_int8, bool i8_supported, bool i8_default_on) noexcept {
    if (!i8_supported) return false;
    if (prefill_int8 == 0) return false;
    if (prefill_int8 == 1) return true;
    return i8_default_on;
}

enum class DenseI8Path { None, Direct, Slab };

// Format/shape eligibility shared between load_weights() scratch planning and project() dispatch:
//   Direct -> format implements straight-to-INT8 dequant_i8() (e.g. EXL3, IQ4N)
//   Slab   -> format implements aligned dequant_rows_h() for L2-warm slab -> int8_quant_rows (e.g. IQ4L, K6T, Q8ET)
inline constexpr DenseI8Path dense_i8_path(int rows, int cols, int dq_align, bool has_direct_i8) noexcept {
    constexpr int kMaxI8Cols = std::numeric_limits<int32_t>::max() / (127 * 127);
    if (rows <= 0 || cols <= 0 || cols > kMaxI8Cols || (rows % 4) != 0 || (cols % 4) != 0)
        return DenseI8Path::None;
    if (has_direct_i8) {
        const bool ok = dq_align > 0 ? ((rows % dq_align) == 0) : ((rows % 128) == 0 && (cols % 128) == 0);
        return ok ? DenseI8Path::Direct : DenseI8Path::None;
    }
    return (dq_align > 0 && (rows % dq_align) == 0) ? DenseI8Path::Slab : DenseI8Path::None;
}

// Minimum token count where dense INT8 prefill beats fused FP16/quantized GEMM kernels.
inline constexpr int dense_i8_min_tokens(bool has_gemm) noexcept {
    return has_gemm ? 128 : 64;
}

// Maximum dq_align-aligned row slab fitting in `slab_elems` FP16 elements for a matrix of shape [rows, cols].
inline constexpr int dense_i8_slab_rows(int rows, int cols, int dq_align, size_t slab_elems) noexcept {
    if (rows <= 0 || cols <= 0 || dq_align <= 0 || (rows % dq_align) != 0) return 0;
    const size_t max_r = (slab_elems / size_t(cols)) / size_t(dq_align) * size_t(dq_align);
    return max_r > size_t(std::numeric_limits<int>::max()) ? std::numeric_limits<int>::max() : int(max_r);
}

}  // namespace tqllm
