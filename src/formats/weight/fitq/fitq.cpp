#include "fitq.hpp"
#include "gguf.hpp"

#include <algorithm>
#include <cstring>
#include <utility>

namespace tqllm::formats {
namespace {

using namespace fitq;

constexpr const char * names[] = {"FITQ T2", "FITQ T2P5", "FITQ T3", "FITQ T3P5",
                                  "FITQ T4", "FITQ T5", "FITQ T6", "FITQ PLAIN8"};
constexpr Mma mmas[] = {mma_t2, mma_t2p5, mma_t3, mma_t3p5, mma_t4, mma_t5, mma_t6, mma_p8};

size_t input_sign_bytes(int cols, uint32_t layout) {
    return block_in(layout) > 1 ? (size_t(cols) + 31) / 32 * 4 : 0;
}

Mat load_matrix(const WeightFormat & format, uint32_t type, const std::vector<char> & raw,
                int rows, int cols, const Upload & up) {
    const bool expert = type == GGML_FITQ_EXPS;
    if (!has_mma_m16n8())
        throw std::runtime_error(std::string(format.name()) + " requires sm_80 or newer; use the TQ_XS GGUF");
    const auto invalid = [&] { throw std::runtime_error(std::string(format.name()) + ": invalid payload"); };
    FitqMat hdr;
    if (raw.size() < sizeof hdr) invalid();
    std::memcpy(&hdr, raw.data(), sizeof hdr);
    const bool plain8 = hdr.code == GGML_FITQ_PLAIN8 - GGML_FITQ_T2;
    if (hdr.magic != FitqMat{}.magic || hdr.rows != uint32_t(rows) || hdr.cols != uint32_t(cols) ||
        rows <= 0 || cols <= 0 || cols > 8192 || (!plain8 && rows % 16) || cols % 16 ||
        hdr.rot_in_log2 > 12 || hdr.rot_out_log2 > (expert ? 7 : 12) ||
        (expert ? plain8 || !hdr.slot_bytes || hdr.slot_bytes != raw.size() || hdr.slot_bytes % 64 :
                  hdr.slot_bytes || GGML_FITQ_T2 + hdr.code != type))
        invalid();
    const bool sign_in = hdr.rot_in_log2 != 0, sign_out = hdr.rot_out_log2 != 0;
    const uint32_t layout = hdr.rot_in_log2 | (uint32_t(hdr.rot_out_log2) << 8);
    uint64_t elems = 0, tile_bytes = 0;
    if (hdr.code > GGML_FITQ_PLAIN8 - GGML_FITQ_T2 ||
        !gguf_block_layout(GGML_FITQ_T2 + hdr.code, elems, tile_bytes)) invalid();
    const uint64_t weights = uint64_t(rows) * cols;
    const uint64_t streams = plain8 ? weights : weights / elems * tile_bytes;
    if (cols % block_in(layout) || rows % block_out(layout) || hdr.flags != unsigned(2 * sign_in + sign_out) ||
        hdr.sign_bytes != input_sign_bytes(cols, layout) ||
        hdr.out_sign_bytes != (sign_out ? (uint64_t(rows) + 31) / 32 * 4 : 0) ||
        hdr.row_scale_bytes != uint64_t(rows) * 2 || hdr.stream_bytes != streams ||
        !std::isfinite(hdr.unit) || hdr.unit <= 0 || !std::isfinite(hdr.centre) ||
        hdr.centre < 0 || hdr.centre > 255 || (plain8 && (hdr.unit != 1 || hdr.centre != 128)))
        invalid();
    const size_t scales = sizeof hdr + hdr.sign_bytes;
    const size_t end = scales + hdr.row_scale_bytes + hdr.out_sign_bytes;
    const size_t stream = (end + 15) & ~size_t(15);
    if (expert ? stream + hdr.stream_bytes > raw.size() : end + hdr.stream_bytes != raw.size()) invalid();
    const char * src = raw.data() + end;
    std::vector<char> repacked(expert ? raw.size() : stream + hdr.stream_bytes);
    std::memcpy(repacked.data(), raw.data(), end);
    char * dst = repacked.data() + stream;
    if (plain8) {
        std::memcpy(dst, src, hdr.stream_bytes);
    } else {
        // File [output tile][K tile] -> [K tile][output tile].
        const int nt = rows / 16, kt = cols / 16;
        for (int k = 0; k < kt; ++k)
            for (int r = 0; r < nt; ++r)
                std::memcpy(dst + (size_t(k) * nt + r) * tile_bytes, src + (size_t(r) * kt + k) * tile_bytes, tile_bytes);
    }
    const auto * device = static_cast<const char *>(up(repacked.data(), repacked.size()));
    if (!device) throw std::runtime_error(std::string(format.name()) + ": upload returned no device storage");
    if (expert) return {device, type, rows, cols, nullptr, &format, nullptr, hdr.slot_bytes};
    return {device + stream, type, rows, cols, device + scales, &format, device, layout};
}

class FitqExperts final : public WeightFormat {
public:
    const char * name() const override { return "FITQ experts"; }
    Basis basis() const override { return Basis::Plain; }
    bool has_expert_matvec() const override { return has_mma_m16n8(); }
    int max_exact_cols() const override { return 32; }
    int max_batch_cols() const override { return 32; }

    bool expert_slot_layout(uint32_t type, int rows, int cols, size_t bytes, size_t & slot) const override {
        if (type != GGML_FITQ_EXPS || rows <= 0 || rows % 16 || cols <= 0 || cols % 16 || cols > 8192 ||
            bytes <= sizeof(FitqMat) || bytes % 64 || bytes > UINT32_MAX) return false;
        slot = bytes;
        return true;
    }
    Mat load(const std::vector<char> & raw, int rows, int cols, const Upload & up, cudaStream_t) const override {
        return load_matrix(*this, GGML_FITQ_EXPS, raw, rows, cols, up);
    }
    void expert_matvec(const Mat & m, const __half * x, __nv_bfloat16 * y, int rows,
                       const int * slots, int n, int topk, bool per_assignment, cudaStream_t s) const override {
        expert_project_h(m, rows, x, {slots, nullptr, nullptr, n, topk}, y, per_assignment, s);
    }
    void matvec(const Mat &, const __half *, __nv_bfloat16 *, int, cudaStream_t) const override {
        throw std::logic_error("FITQ expert banks require routed products");
    }
    void dequant_h(const Mat &, __half *, cudaStream_t) const override {
        throw std::logic_error("FITQ expert banks have no dense rows");
    }
};

class FitqFormat final : public WeightFormat {
    uint32_t type_;
    bool plain8() const { return type_ == GGML_FITQ_PLAIN8; }
    size_t code() const { return type_ - GGML_FITQ_T2; }

    // A row view advances p and aux but keeps the parent header. Recover the
    // enclosing rotation blocks from its scale offset. The parent's row
    // count is a multiple of the block size, so a valid slice stays in bounds.
    std::pair<Mat, int> output_blocks(Mat m) const {
        const int block = block_out(m.layout);
        if (!plain8() || block == 1) return {m, 0};
        const auto scales = reinterpret_cast<uintptr_t>(m.meta) + sizeof(FitqMat) + input_sign_bytes(m.cols, m.layout);
        const int first = int((reinterpret_cast<uintptr_t>(m.aux) - scales) / sizeof(__half) % block);
        m.p = static_cast<const char *>(m.p) - size_t(first) * m.cols;
        m.aux = static_cast<const __half *>(m.aux) - first;
        m.rows = (first + m.rows + block - 1) / block * block;
        return {m, first};
    }

    template<class T>
    void multiply(const Mat & m, const float * x, T * y, int n, int tile, cudaStream_t s) const {
        const int cap = std::min(tile, n);
        constexpr bool bf16 = sizeof(T) == sizeof(__nv_bfloat16);
        if (block_in(m.layout) == 1) {
            for (int b = 0; b < n; b += cap)
                matmul_original(m, x + size_t(b) * m.cols, y + size_t(b) * m.rows, false, bf16, std::min(cap, n - b), s);
            return;
        }
        const int splits = split_k(m.cols, m.rows, n);
        const size_t q_bytes = size_t(cap) * act_stride(m.cols);
        const size_t sum_count = size_t(cap) * sum_stride(m.cols);
        Scratch scratch(q_bytes + cap * sizeof(float) + (sum_count + size_t(cap) * m.rows * splits) * sizeof(int), s);
        const A8Act act{scratch.as<int8_t>(), reinterpret_cast<float *>(scratch.as<int8_t>() + q_bytes),
                        reinterpret_cast<int *>(scratch.as<int8_t>() + q_bytes + cap * sizeof(float))};
        auto * accum = act.sum + sum_count;
        for (int b = 0; b < n; b += cap) {
            const int count = std::min(cap, n - b);
            activate(m, x + size_t(b) * m.cols, count, act, s);
            mmas[code()](m, act, count, tile, splits, accum, s);
            epilogue(m, act, accum, y + size_t(b) * m.rows, bf16, count, splits, s);
        }
        scratch.release();
    }

    template<class T>
    void multiply(const Mat & m, const __half * x, T * y, int n, int, cudaStream_t s) const {
        matmul_original(m, x, y, true, sizeof(T) == sizeof(__nv_bfloat16), n, s);
    }

    template<class X, class Y>
    void project(const Mat & m, const X * x, Y * y, int n, int tile, cudaStream_t s) const {
        if (n <= 0) return;
        const auto [blocks, first] = output_blocks(m);
        if (!first && blocks.rows == m.rows) {
            multiply(m, x, y, n, tile, s);
            return;
        }
        const int chunk = std::min(tile, n);
        const size_t dst_bytes = size_t(m.rows) * sizeof(Y), src_bytes = size_t(blocks.rows) * sizeof(Y);
        Scratch scratch(size_t(chunk) * src_bytes, s);
        auto * tmp = scratch.as<Y>();
        for (int b = 0; b < n; b += chunk) {
            const int count = std::min(chunk, n - b);
            multiply(blocks, x + size_t(b) * m.cols, tmp, count, tile, s);
            check_cuda(cudaMemcpy2DAsync(y + size_t(b) * m.rows, dst_bytes, tmp + first, src_bytes,
                                         dst_bytes, count, cudaMemcpyDeviceToDevice, s));
        }
        scratch.release();
    }

public:
    explicit FitqFormat(uint32_t type) : type_(type) {}
    const char * name() const override { return names[code()]; }
    Basis basis() const override { return Basis::Plain; }
    bool has_a8() const override { return has_mma_m16n8(); }
    const WeightFormat * expert_format() const override { return nullptr; }
    int max_exact_cols() const override { return 32; }
    size_t row_bytes(int cols) const override { return plain8() && cols > 0 ? size_t(cols) : 0; }
    size_t aux_row_bytes(int cols) const override { return row_bytes(cols) ? sizeof(__half) : 0; }

    Mat load(const std::vector<char> & raw, int rows, int cols, const Upload & up, cudaStream_t) const override {
        return load_matrix(*this, type_, raw, rows, cols, up);
    }

    void act_a8(const Mat & m, const float * x, int n, int cols, A8Act out, cudaStream_t s) const override {
        if (cols != m.cols || n < 0) throw std::runtime_error("FITQ: activation shape differs");
        if (n) activate(m, x, n, out, s);
    }
    void matvec_a8(const Mat & m, const float * x, __nv_bfloat16 * y, int n, cudaStream_t s) const override {
        project(m, x, y, n, 8, s);
    }
    void matvec_a8_f32(const Mat & m, const float * x, float * y, int n, cudaStream_t s) const override {
        project(m, x, y, n, 8, s);
    }
    bool gemm_a8_f32(const Mat & m, const float * x, float * y, int n, cudaStream_t s) const override {
        project(m, x, y, n, 32, s);
        return true;
    }
    void dequant_h(const Mat & m, __half * out, cudaStream_t s) const override {
        const auto [blocks, first] = output_blocks(m);
        if (!first && blocks.rows == m.rows) {
            dequantize(m, out, s);
            return;
        }
        Scratch scratch(size_t(blocks.rows) * m.cols * sizeof(__half), s);
        dequantize(blocks, scratch.as<__half>(), s);
        check_cuda(cudaMemcpyAsync(out, scratch.as<__half>() + size_t(first) * m.cols,
                                   size_t(m.rows) * m.cols * sizeof(__half), cudaMemcpyDeviceToDevice, s));
        scratch.release();
    }
    void matvec(const Mat & m, const __half * x, __nv_bfloat16 * y, int n, cudaStream_t s) const override {
        project(m, x, y, n, 8, s);
    }
    void matvec_f32(const Mat & m, const __half * x, float * y, int n, cudaStream_t s) const override {
        project(m, x, y, n, 8, s);
    }
};

} // namespace

void register_fitq() {
    register_weight_format(GGML_FITQ_EXPS, std::make_unique<FitqExperts>());
    for (uint32_t type = GGML_FITQ_T2; type <= GGML_FITQ_PLAIN8; ++type)
        register_weight_format(type, std::make_unique<FitqFormat>(type));
}

} // namespace tqllm::formats
