#pragma once
// Data-driven MXFP4 dead-neuron detector and ragged HostTier compaction metadata (no CUDA headers).
//
// In ReLU^2 / ClampedReluSqr MoE models quantized to MXFP4, dying neurons can leave entire columns
// of the down projection (`w2`) at exact +/-0.0 (E2M1 nibbles 0x0 / 0x8) across every output row.
// Dropping those exact-zero (w1 row, w2 column) pairs in HostExpertTier RAM is mathematically
// lossless (cos = 1.000000, bit-exact on CPU-lane and after GPU expand).
//
// Everything is discovered dynamically from the loaded checkpoint (no hardcoded layer indices or
// model assumptions): a fast 8-expert/layer O_DIRECT probe skips layers with < 10% dead neurons
// in ~150-250 ms, and optimal 1D DP picks well-populated per-expert size buckets from the real
// live-width distribution.
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace tqllm {

namespace os { class ReadFile; }
class MappedGguf;

constexpr size_t mxfp4_align64(size_t n) noexcept { return (n + 63u) & ~size_t(63u); }

// Size in bytes of the in-block ragged metadata header stored at offset 0 of a compacted HostTier block:
//   [0 .. groups*4):                  uint32_t mask[groups]      (bit c == 1 iff neuron fb*32+c is live)
//   [groups*4 .. groups*4+(groups+1)*2): uint16_t grp_beg[groups+1] (prefix popcount; grp_beg[groups] == f_live)
inline size_t mxfp4_ragged_hdr_bytes(int ff) noexcept {
    if (ff <= 0 || (ff & 31) != 0) return 0u;
    const size_t groups = size_t(ff >> 5);
    return mxfp4_align64(groups * sizeof(uint32_t) + (groups + 1u) * sizeof(uint16_t));
}

struct Mxfp4RaggedLayout {
    uint32_t hdr_bytes = 0;
    uint32_t up_w_off = 0;
    uint32_t up_a_off = 0;
    uint32_t dn_w_off = 0;
    uint32_t dn_a_off = 0;
    size_t compact_bytes = 0;  // total active bytes [0 .. compact_bytes) for an expert with `f_live` live neurons
};

// Computes 64-byte aligned plane offsets inside a compacted 2-matrix MXFP4 HostTier block (up + down_col_major).
inline Mxfp4RaggedLayout mxfp4_ragged_layout(int hidden, int ff, int f_live) noexcept {
    Mxfp4RaggedLayout l{};
    if (hidden <= 0 || (hidden & 31) != 0 || ff <= 0 || (ff & 31) != 0 || f_live < 0 || f_live > ff) return l;
    const size_t groups = size_t(ff >> 5);
    const size_t hdr = mxfp4_ragged_hdr_bytes(ff);
    const size_t uw = size_t(f_live) * size_t(hidden >> 1);
    const size_t ua = size_t(f_live) * size_t(hidden >> 5);
    const size_t dw = size_t(f_live) * size_t(hidden >> 1);
    const size_t da = groups * size_t(hidden);
    const size_t up_w_off = hdr;
    const size_t up_a_off = mxfp4_align64(up_w_off + uw);
    const size_t dn_w_off = mxfp4_align64(up_a_off + ua);
    const size_t dn_a_off = mxfp4_align64(dn_w_off + dw);
    const size_t total = mxfp4_align64(dn_a_off + da);
    l.hdr_bytes = uint32_t(hdr);
    l.up_w_off = uint32_t(up_w_off);
    l.up_a_off = uint32_t(up_a_off);
    l.dn_w_off = uint32_t(dn_w_off);
    l.dn_a_off = uint32_t(dn_a_off);
    l.compact_bytes = total;
    return l;
}

inline size_t mxfp4_full_2mat_bytes(int hidden, int ff) noexcept {
    if (hidden <= 0 || (hidden & 31) != 0 || ff <= 0 || (ff & 31) != 0) return 0u;
    return size_t(ff) * (size_t(hidden >> 1) + size_t(hidden >> 5)) +
           size_t(hidden) * (size_t(ff >> 1) + size_t(ff >> 5));
}

struct Mxfp4RaggedExpertMeta {
    uint16_t f_live = 0;           // exact live neuron count (0 <= f_live <= ff)
    uint32_t hdr_bytes = 0;
    uint32_t up_w_off = 0;
    uint32_t up_a_off = 0;
    uint32_t dn_w_off = 0;
    uint32_t dn_a_off = 0;
    size_t compact_bytes = 0;      // active bytes transferred over PCIe H2D/D2H
    size_t block_bytes = 0;        // allocated HostExpertTier bucket block size
    std::vector<uint32_t> mask;    // [ff / 32]
    std::vector<uint16_t> grp_beg; // [ff / 32 + 1], grp_beg[ff/32] == f_live

    bool compacted() const noexcept { return compact_bytes > 0 && !mask.empty(); }
};

// Writes the self-describing [mask][grp_beg] header into `dst[0 .. meta.hdr_bytes)`.
inline void mxfp4_write_ragged_header(const Mxfp4RaggedExpertMeta & meta, char * dst) noexcept {
    if (!dst || !meta.compacted() || meta.hdr_bytes == 0) return;
    const size_t mask_b = meta.mask.size() * sizeof(uint32_t);
    const size_t grp_b = meta.grp_beg.size() * sizeof(uint16_t);
    std::memcpy(dst, meta.mask.data(), mask_b);
    std::memcpy(dst + mask_b, meta.grp_beg.data(), grp_b);
    if (meta.hdr_bytes > mask_b + grp_b) {
        std::memset(dst + mask_b + grp_b, 0, size_t(meta.hdr_bytes) - (mask_b + grp_b));
    }
}

struct Mxfp4LayerLiveMap {
    int ff = 0;
    int hidden = 0;
    bool has_compacted = false;
    double avg_live_ratio = 1.0;  // mean (f_live / ff) across all experts in this layer
    std::vector<Mxfp4RaggedExpertMeta> experts;  // empty when !has_compacted

    const Mxfp4RaggedExpertMeta * expert(int e) const noexcept {
        if (!has_compacted || e < 0 || size_t(e) >= experts.size()) return nullptr;
        return &experts[size_t(e)];
    }
};

// Scans a single raw MXFP4 down-projection matrix `[rows=hidden, cols=ff]` (row-major 17B/32-elem blocks)
// for exact +/-0.0 columns (every row has `(nibble & 0x7) == 0`). Populates `mask[ff/32]` and optional
// `grp_beg[ff/32 + 1]`, returning the exact live neuron count `f_live` (`cols <= 65535`).
uint16_t mxfp4_scan_down_live_mask(const uint8_t * raw_down, int rows, int cols,
                                   uint32_t * mask, uint16_t * grp_beg = nullptr);

// Exact 1D DP bucket selector over a multiset of expert `f_live` counts:
// returns sorted compact bucket upper bounds (< ff) that minimize total HostExpertTier RAM bytes while
// guaranteeing every compact bucket saves >= 10% vs full and holds at least `min_bucket_experts` experts.
std::vector<uint16_t> mxfp4_choose_buckets(const std::vector<uint16_t> & all_f_live,
                                           int hidden, int ff,
                                           int max_compact_buckets = 4,
                                           int min_bucket_experts = 64);

struct Mxfp4ScanLayerSource {
    int layer_idx = -1;
    bool eligible = false;          // true iff 2-mat ClampedReluSqr MXFP4 with down_col_major
    std::string tensor_name;        // ffn_down_exps tensor name
    std::string file_path;          // GGUF shard path (used for cache fingerprinting)
    uint64_t tensor_offset = 0;     // byte offset of tensor data in shard
    size_t full_slot_bytes = 0;     // uncompacted HostTier slot size (up + down)
    const MappedGguf * map = nullptr;
    std::shared_ptr<os::ReadFile> raw_file;
    // Optional custom expert reader (used by unit tests / virtual tensors when raw_file and map are null).
    std::function<bool(int expert, uint8_t * dst, size_t bytes)> custom_reader;
};

class Mxfp4LiveMap {
public:
    struct BuildStats {
        int layers_probed = 0;
        int layers_compacted = 0;
        int experts_compacted = 0;
        int compact_buckets = 0;
        size_t full_bytes = 0;
        size_t bucketed_bytes = 0;
        size_t saved_bytes = 0;
        bool cache_hit = false;
        double scan_ms = 0.0;
    };

    // Data-driven builder:
    // - Probes 8 experts/layer using O_DIRECT (falls back to mapped/custom reader).
    // - Layers with mean dead ratio < `min_layer_dead_ratio` (default 0.10) stay completely uncompacted.
    // - Eligible layers are scanned in parallel across `threads` workers, bucketed via 1D DP, and
    //   optionally cached on disk (`use_disk_cache = true`, validated by size/mtime/offset/header hash).
    static std::unique_ptr<Mxfp4LiveMap> build(const std::vector<Mxfp4ScanLayerSource> & sources,
                                               int hidden, int ff, int n_experts, int threads,
                                               double min_layer_dead_ratio = 0.10,
                                               bool use_disk_cache = true,
                                               int max_compact_buckets = 4);

    bool any_compacted() const noexcept { return stats_.experts_compacted > 0; }
    const BuildStats & stats() const noexcept { return stats_; }

    const Mxfp4LayerLiveMap * layer(int mi) const noexcept {
        if (mi < 0 || size_t(mi) >= layers_.size()) return nullptr;
        return &layers_[size_t(mi)];
    }
    const Mxfp4RaggedExpertMeta * expert(int mi, int e) const noexcept {
        const auto * l = layer(mi);
        return l ? l->expert(e) : nullptr;
    }
    bool is_compacted(int mi, int e) const noexcept {
        const auto * m = expert(mi, e);
        return m && m->compacted();
    }

    // Per-expert HostTier block sizes `[layers * n_experts]` (using `fallback_layer_bytes[mi]` for uncompacted experts).
    std::vector<size_t> expert_block_bytes(const std::vector<size_t> & fallback_layer_bytes) const;

    // Maximum compacted block size across all compacted experts (guaranteed <= full_slot_bytes).
    size_t max_compact_bytes() const noexcept { return max_compact_bytes_; }

private:
    int n_experts_ = 0;
    size_t max_compact_bytes_ = 0;
    BuildStats stats_{};
    std::vector<Mxfp4LayerLiveMap> layers_;
};

}  // namespace tqllm
