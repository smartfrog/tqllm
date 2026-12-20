#include "mxfp4_live_map.hpp"

#include "gguf_mapped.hpp"
#include "os_file.hpp"

#include <algorithm>
#include <atomic>
#include <bit>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <thread>

#if defined(__x86_64__) && !defined(_MSC_VER)
#include <immintrin.h>
#define TQ_MXFP4_SCAN_X86 1
#endif

namespace tqllm {
namespace {

constexpr uint64_t kCacheMagic = 0x4D584C4956453031ull;  // "MXLIVE01"
constexpr uint32_t kCacheVersion = 1u;

uint64_t fnv1a_update(uint64_t h, const void * data, size_t n) noexcept {
    const auto * p = static_cast<const uint8_t *>(data);
    for (size_t i = 0; i < n; ++i) {
        h ^= uint64_t(p[i]);
        h *= 1099511628211ull;
    }
    return h;
}

template <class T>
uint64_t fnv1a_pod(uint64_t h, const T & v) noexcept {
    return fnv1a_update(h, &v, sizeof(T));
}

bool read_expert_raw(const Mxfp4ScanLayerSource & src, int expert, size_t exp_bytes,
                     std::vector<uint8_t> & buf) {
    if (src.custom_reader) {
        if (buf.size() < exp_bytes) buf.resize(exp_bytes);
        return src.custom_reader(expert, buf.data(), exp_bytes);
    }
    if (src.raw_file && src.raw_file->ok()) {
        const uint64_t req_off = src.tensor_offset + uint64_t(expert) * uint64_t(exp_bytes);
        if (buf.size() < exp_bytes) buf.resize(exp_bytes);
        const int64_t got = src.raw_file->read_direct_at(buf.data(), exp_bytes, req_off);
        if (got >= 0 && size_t(got) >= exp_bytes) return true;
    }
    if (src.map) {
        const GgufBytes gb = src.map->expert(src.tensor_name, uint64_t(expert));
        if (gb.data && gb.size >= exp_bytes) {
            if (buf.size() < exp_bytes) buf.resize(exp_bytes);
            std::memcpy(buf.data(), gb.data, exp_bytes);
            (void) src.map->discard_pages(gb);
            return true;
        }
    }
    return false;
}

std::filesystem::path cache_dir_path() {
    std::error_code ec;
    const auto tmp = std::filesystem::temp_directory_path(ec);
    if (ec || tmp.empty()) return {};
    return tmp / "tqllm" / "mxfp4_live";
}

uint64_t compute_fingerprint(const std::vector<Mxfp4ScanLayerSource> & sources,
                             int hidden, int ff, int n_experts,
                             double min_layer_dead_ratio, int max_compact_buckets,
                             bool & cacheable) {
    cacheable = true;
    uint64_t h = 14695981039346656037ull;
    h = fnv1a_pod(h, kCacheVersion);
    h = fnv1a_pod(h, hidden);
    h = fnv1a_pod(h, ff);
    h = fnv1a_pod(h, n_experts);
    const uint32_t ratio_bp = uint32_t(min_layer_dead_ratio * 10000.0 + 0.5);
    h = fnv1a_pod(h, ratio_bp);
    h = fnv1a_pod(h, max_compact_buckets);
    const size_t n_src = sources.size();
    h = fnv1a_pod(h, n_src);

    int any_eligible = 0;
    std::vector<uint8_t> head_buf(4096u);
    for (const auto & s : sources) {
        const uint8_t el = s.eligible ? 1u : 0u;
        h = fnv1a_pod(h, s.layer_idx);
        h = fnv1a_pod(h, el);
        h = fnv1a_pod(h, s.full_slot_bytes);
        if (!s.eligible) continue;
        ++any_eligible;
        if (s.file_path.empty() || s.custom_reader) {
            cacheable = false;
            return 0u;
        }
        std::error_code ec;
        const auto fsz = std::filesystem::file_size(s.file_path, ec);
        if (ec) { cacheable = false; return 0u; }
        const auto mtime = std::filesystem::last_write_time(s.file_path, ec);
        if (ec) { cacheable = false; return 0u; }
        const int64_t mtime_ticks = int64_t(mtime.time_since_epoch().count());
        h = fnv1a_update(h, s.tensor_name.data(), s.tensor_name.size());
        h = fnv1a_pod(h, uint64_t(fsz));
        h = fnv1a_pod(h, mtime_ticks);
        h = fnv1a_pod(h, s.tensor_offset);
        // Hash first 4 KiB of the tensor payload to guard against in-place weight rewrites.
        if (s.raw_file && s.raw_file->ok()) {
            const int64_t got = s.raw_file->read_at(head_buf.data(), head_buf.size(), s.tensor_offset);
            if (got <= 0) { cacheable = false; return 0u; }
            h = fnv1a_update(h, head_buf.data(), size_t(got));
            (void) s.raw_file->drop_cache(s.tensor_offset, size_t(got));
        } else if (s.map) {
            const GgufBytes gb = s.map->expert(s.tensor_name, 0u);
            if (!gb.data || !gb.size) { cacheable = false; return 0u; }
            h = fnv1a_update(h, gb.data, std::min<size_t>(gb.size, 4096u));
        } else {
            cacheable = false;
            return 0u;
        }
    }
    if (any_eligible == 0) cacheable = false;
    return h;
}

std::string hex_u64(uint64_t v) {
    static constexpr char kHex[] = "0123456789abcdef";
    std::string s(16, '0');
    for (int i = 15; i >= 0; --i) {
        s[size_t(i)] = kHex[v & 15u];
        v >>= 4;
    }
    return s;
}

bool load_cache_file(const std::filesystem::path & path, uint64_t expect_fp,
                     int n_layers, int n_experts, int ff,
                     const std::vector<uint8_t> & elig_flags,
                     std::vector<uint8_t> & layer_active,
                     std::vector<std::vector<std::vector<uint32_t>>> & masks) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return false;
    uint64_t magic = 0, fp = 0;
    uint32_t ver = 0, nl = 0, ne = 0, nff = 0, n_comp_layers = 0;
    in.read(reinterpret_cast<char *>(&magic), 8);
    in.read(reinterpret_cast<char *>(&ver), 4);
    in.read(reinterpret_cast<char *>(&fp), 8);
    in.read(reinterpret_cast<char *>(&nl), 4);
    in.read(reinterpret_cast<char *>(&ne), 4);
    in.read(reinterpret_cast<char *>(&nff), 4);
    in.read(reinterpret_cast<char *>(&n_comp_layers), 4);
    if (!in || magic != kCacheMagic || ver != kCacheVersion || fp != expect_fp ||
        nl != uint32_t(n_layers) || ne != uint32_t(n_experts) || nff != uint32_t(ff) ||
        n_comp_layers > uint32_t(n_layers)) {
        return false;
    }
    const size_t groups = size_t(ff >> 5);
    std::vector<uint8_t> tmp_active(size_t(n_layers), 0u);
    std::vector<std::vector<std::vector<uint32_t>>> tmp_masks(static_cast<size_t>(n_layers));
    for (uint32_t i = 0; i < n_comp_layers; ++i) {
        uint32_t lidx = 0;
        in.read(reinterpret_cast<char *>(&lidx), 4);
        if (!in || lidx >= uint32_t(n_layers) || tmp_active[lidx] || !elig_flags[lidx]) return false;
        tmp_active[lidx] = 1u;
        tmp_masks[lidx].assign(size_t(n_experts), std::vector<uint32_t>(groups, 0u));
        for (int e = 0; e < n_experts; ++e) {
            in.read(reinterpret_cast<char *>(tmp_masks[lidx][size_t(e)].data()),
                    std::streamsize(groups * sizeof(uint32_t)));
            if (!in) return false;
        }
    }
    // Ensure no trailing corruption (exact EOF).
    char extra = 0;
    if (in.read(&extra, 1)) return false;
    layer_active = std::move(tmp_active);
    masks = std::move(tmp_masks);
    return true;
}

void save_cache_file(const std::filesystem::path & path, uint64_t fp,
                     int n_layers, int n_experts, int ff,
                     const std::vector<uint8_t> & layer_active,
                     const std::vector<std::vector<std::vector<uint32_t>>> & masks) {
    try {
        std::error_code ec;
        std::filesystem::create_directories(path.parent_path(), ec);
        if (ec) return;
        static std::atomic<uint64_t> tmp_seq{0u};
        const uint64_t seq = tmp_seq.fetch_add(1u, std::memory_order_relaxed);
        const auto tmp = path.parent_path() /
                         (path.filename().string() + ".tmp." + std::to_string(os::process_id()) + "." + std::to_string(seq));
        {
            std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
            if (!out) return;
            uint32_t n_comp_layers = 0;
            for (uint8_t a : layer_active) if (a) ++n_comp_layers;
            const uint32_t nl = uint32_t(n_layers), ne = uint32_t(n_experts), nff = uint32_t(ff);
            out.write(reinterpret_cast<const char *>(&kCacheMagic), 8);
            out.write(reinterpret_cast<const char *>(&kCacheVersion), 4);
            out.write(reinterpret_cast<const char *>(&fp), 8);
            out.write(reinterpret_cast<const char *>(&nl), 4);
            out.write(reinterpret_cast<const char *>(&ne), 4);
            out.write(reinterpret_cast<const char *>(&nff), 4);
            out.write(reinterpret_cast<const char *>(&n_comp_layers), 4);
            const size_t groups = size_t(ff >> 5);
            for (int l = 0; l < n_layers; ++l) {
                if (!layer_active[size_t(l)]) continue;
                const uint32_t lidx = uint32_t(l);
                out.write(reinterpret_cast<const char *>(&lidx), 4);
                for (int e = 0; e < n_experts; ++e) {
                    out.write(reinterpret_cast<const char *>(masks[size_t(l)][size_t(e)].data()),
                              std::streamsize(groups * sizeof(uint32_t)));
                }
            }
            out.close();
            if (!out) {
                std::filesystem::remove(tmp, ec);
                return;
            }
        }
        std::filesystem::rename(tmp, path, ec);
        if (ec) std::filesystem::remove(tmp, ec);
    } catch (...) {
        // Disk cache is strictly optional; ignore all filesystem errors.
    }
}

void build_grp_beg_from_mask(const uint32_t * mask, int groups, uint16_t * grp_beg, uint16_t & f_live) noexcept {
    uint16_t run = 0;
    for (int fb = 0; fb < groups; ++fb) {
        grp_beg[fb] = run;
        run = uint16_t(run + uint16_t(std::popcount(mask[fb])));
    }
    grp_beg[groups] = run;
    f_live = run;
}

}  // namespace

uint16_t mxfp4_scan_down_live_mask(const uint8_t * raw_down, int rows, int cols,
                                   uint32_t * mask, uint16_t * grp_beg) {
    if (!raw_down || !mask || rows <= 0 || cols <= 0 || cols > 65535 || (cols & 31) != 0)
        throw std::invalid_argument("mxfp4_live_map: invalid scan arguments");
    const int groups = cols >> 5;
    const size_t row_raw = size_t(groups) * 17u;
    std::vector<uint8_t> acc(size_t(groups) * 16u, 0u);
    uint8_t * acc_p = acc.data();

#ifdef TQ_MXFP4_SCAN_X86
    const __m128i m77 = _mm_set1_epi8(0x77);
    for (int r = 0; r < rows; ++r) {
        const uint8_t * rp = raw_down + size_t(r) * row_raw;
        for (int fb = 0; fb < groups; ++fb) {
            const __m128i v = _mm_and_si128(_mm_loadu_si128(reinterpret_cast<const __m128i *>(rp + size_t(fb) * 17u + 1u)), m77);
            const __m128i prev = _mm_loadu_si128(reinterpret_cast<const __m128i *>(acc_p + size_t(fb) * 16u));
            _mm_storeu_si128(reinterpret_cast<__m128i *>(acc_p + size_t(fb) * 16u), _mm_or_si128(prev, v));
        }
    }
#else
    for (int r = 0; r < rows; ++r) {
        const uint8_t * rp = raw_down + size_t(r) * row_raw;
        for (int fb = 0; fb < groups; ++fb) {
            const uint8_t * src = rp + size_t(fb) * 17u + 1u;
            uint8_t * dst = acc_p + size_t(fb) * 16u;
            for (int j = 0; j < 16; ++j) dst[j] |= uint8_t(src[j] & 0x77u);
        }
    }
#endif

    uint16_t run = 0;
    for (int fb = 0; fb < groups; ++fb) {
        const uint8_t * p = acc_p + size_t(fb) * 16u;
        uint32_t m = 0u;
        for (int j = 0; j < 16; ++j) {
            const uint8_t v = p[j];
            if (v & 0x07u) m |= (1u << j);
            if (v & 0x70u) m |= (1u << (j + 16));
        }
        mask[fb] = m;
        if (grp_beg) grp_beg[fb] = run;
        run = uint16_t(run + uint16_t(std::popcount(m)));
    }
    if (grp_beg) grp_beg[groups] = run;
    return run;
}

std::vector<uint16_t> mxfp4_choose_buckets(const std::vector<uint16_t> & all_f_live,
                                           int hidden, int ff,
                                           int max_compact_buckets,
                                           int min_bucket_experts) {
    if (all_f_live.empty() || hidden <= 0 || (hidden & 31) != 0 ||
        ff <= 0 || ff > 65535 || (ff & 31) != 0 || max_compact_buckets <= 0)
        return {};
    const size_t full_b = mxfp4_full_2mat_bytes(hidden, ff);
    if (full_b == 0) return {};

    // Quantize live widths to 64-neuron bins (or 32 for small synthetic ff < 256).
    const int bin_w = (ff >= 256) ? 64 : 32;
    const int n_bins = (ff + bin_w - 1) / bin_w;
    // Maximum bin width that still saves >= 10% vs full_slot_bytes.
    const size_t max_compact_b = (full_b / 10u) * 9u;
    int max_cbin = 0;
    for (int b = 1; b <= n_bins; ++b) {
        const int w = std::min(ff, b * bin_w);
        if (w < ff && mxfp4_ragged_layout(hidden, ff, w).compact_bytes <= max_compact_b) {
            max_cbin = b;
        }
    }
    if (max_cbin <= 0) return {};

    // Build bin counts [1..max_cbin] for compact-eligible experts; larger experts stay in the full bucket.
    std::vector<uint64_t> cnt(size_t(max_cbin + 1), 0u);
    uint64_t compact_total = 0;
    for (uint16_t f : all_f_live) {
        const int b = (f == 0) ? 1 : int((int(f) + bin_w - 1) / bin_w);
        if (b >= 1 && b <= max_cbin) {
            ++cnt[size_t(b)];
            ++compact_total;
        }
    }
    if (compact_total == 0) return {};

    std::vector<uint64_t> pref(size_t(max_cbin + 1), 0u);
    std::vector<size_t> bin_bytes(size_t(max_cbin + 1), full_b);
    for (int b = 1; b <= max_cbin; ++b) {
        pref[size_t(b)] = pref[size_t(b - 1)] + cnt[size_t(b)];
        const int w = std::min(ff, b * bin_w);
        bin_bytes[size_t(b)] = mxfp4_ragged_layout(hidden, ff, w).compact_bytes;
    }

    // 1D DP: dp[k][j] = min total bytes covering bins [1..j] using k compact buckets (ending at j),
    // with any remaining bins [j+1..max_cbin] falling into the full bucket (`full_b`).
    const int K = std::min(max_compact_buckets, max_cbin);
    constexpr uint64_t kInf = std::numeric_limits<uint64_t>::max() / 4u;
    std::vector<std::vector<uint64_t>> dp(size_t(K + 1), std::vector<uint64_t>(size_t(max_cbin + 1), kInf));
    std::vector<std::vector<int>> par(size_t(K + 1), std::vector<int>(size_t(max_cbin + 1), 0));
    dp[0][0] = 0u;
    for (int k = 1; k <= K; ++k) {
        for (int j = 1; j <= max_cbin; ++j) {
            for (int p = 0; p < j; ++p) {
                if (dp[size_t(k - 1)][size_t(p)] >= kInf) continue;
                const uint64_t seg_n = pref[size_t(j)] - pref[size_t(p)];
                const uint64_t cost = dp[size_t(k - 1)][size_t(p)] + seg_n * uint64_t(bin_bytes[size_t(j)]);
                if (cost < dp[size_t(k)][size_t(j)]) {
                    dp[size_t(k)][size_t(j)] = cost;
                    par[size_t(k)][size_t(j)] = p;
                }
            }
        }
    }

    // Choose best (best_k, best_j) minimizing dp[k][j] + (compact_total - pref[j]) * full_b.
    uint64_t best_cost = compact_total * uint64_t(full_b);
    int best_k = 0, best_j = 0;
    for (int k = 1; k <= K; ++k) {
        for (int j = 1; j <= max_cbin; ++j) {
            if (dp[size_t(k)][size_t(j)] >= kInf) continue;
            const uint64_t tail_cost = (compact_total - pref[size_t(j)]) * uint64_t(full_b);
            const uint64_t total = dp[size_t(k)][size_t(j)] + tail_cost;
            if (total < best_cost) {
                best_cost = total;
                best_k = k;
                best_j = j;
            }
        }
    }
    if (best_k == 0 || best_j == 0) return {};

    std::vector<int> edges;
    edges.reserve(size_t(best_k));
    for (int k = best_k, j = best_j; k > 0 && j > 0; --k) {
        edges.push_back(j);
        j = par[size_t(k)][size_t(j)];
    }
    std::reverse(edges.begin(), edges.end());

    // Enforce minimum bucket population so no HostExpertTier size class can starve.
    // Clamp `min_bucket_experts` for small synthetic models so tests can exercise multi-bucket behavior.
    const uint64_t eff_min = uint64_t(std::min<size_t>(
        size_t(std::max(1, min_bucket_experts)),
        std::max<size_t>(1u, all_f_live.size() / 16u)));
    while (!edges.empty()) {
        bool merged = false;
        int prev = 0;
        for (size_t i = 0; i < edges.size(); ++i) {
            const uint64_t n_in = pref[size_t(edges[i])] - pref[size_t(prev)];
            if (n_in < eff_min) {
                edges.erase(edges.begin() + ptrdiff_t(i));
                merged = true;
                break;
            }
            prev = edges[i];
        }
        if (!merged) break;
    }

    std::vector<uint16_t> out;
    out.reserve(edges.size());
    for (int b : edges) {
        const uint16_t w = uint16_t(std::min(ff, b * bin_w));
        if (w > 0 && w < uint16_t(ff) && (out.empty() || w > out.back())) out.push_back(w);
    }
    return out;
}

std::unique_ptr<Mxfp4LiveMap> Mxfp4LiveMap::build(const std::vector<Mxfp4ScanLayerSource> & sources,
                                                  int hidden, int ff, int n_experts, int threads,
                                                  double min_layer_dead_ratio,
                                                  bool use_disk_cache,
                                                  int max_compact_buckets) {
    auto res = std::make_unique<Mxfp4LiveMap>();
    res->n_experts_ = n_experts;
    res->layers_.resize(sources.size());
    if (sources.empty() || hidden <= 0 || (hidden & 31) != 0 ||
        ff <= 0 || ff > 65535 || (ff & 31) != 0 || n_experts <= 0)
        return res;

    const auto t0 = std::chrono::steady_clock::now();
    const int n_layers = int(sources.size());
    const int groups = ff >> 5;
    const size_t down_exp_bytes = size_t(hidden) * size_t(groups) * 17u;
    const size_t full_slot_b = mxfp4_full_2mat_bytes(hidden, ff);
    const int n_workers = std::max(1, std::min(threads > 0 ? threads : 1, 8));

    bool cacheable = false;
    uint64_t fp = 0u;
    std::filesystem::path cpath;
    if (use_disk_cache) {
        const auto cdir = cache_dir_path();
        if (!cdir.empty()) {
            fp = compute_fingerprint(sources, hidden, ff, n_experts, min_layer_dead_ratio, max_compact_buckets, cacheable);
            if (cacheable) cpath = cdir / (hex_u64(fp) + ".idx");
        }
    }

    std::vector<int> elig_layers;
    std::vector<uint8_t> elig_flags(size_t(n_layers), 0u);
    for (int l = 0; l < n_layers; ++l) {
        if (sources[size_t(l)].eligible && sources[size_t(l)].full_slot_bytes == full_slot_b) {
            elig_layers.push_back(l);
            elig_flags[size_t(l)] = 1u;
        }
    }
    res->stats_.layers_probed = int(elig_layers.size());

    std::vector<uint8_t> layer_active(size_t(n_layers), 0u);
    std::vector<std::vector<std::vector<uint32_t>>> masks(static_cast<size_t>(n_layers));

    bool loaded_cache = false;
    if (cacheable && !cpath.empty()) {
        loaded_cache = load_cache_file(cpath, fp, n_layers, n_experts, ff, elig_flags, layer_active, masks);
    }
    res->stats_.cache_hit = loaded_cache;

    if (!loaded_cache) {
        // Phase 1: fast 8-expert/layer probe across all eligible layers (parallelized).
        if (!elig_layers.empty()) {
            const int probe_n = std::min(8, n_experts);
            std::vector<int> probe_es(static_cast<size_t>(probe_n));
            for (int i = 0; i < probe_n; ++i) {
                probe_es[size_t(i)] = int((int64_t(i) * int64_t(n_experts)) / probe_n);
            }
            std::atomic<size_t> next_l{0};
            auto probe_worker = [&]() {
                std::vector<uint8_t> buf;
                std::vector<uint32_t> tmp_mask(static_cast<size_t>(groups));
                for (size_t idx; (idx = next_l.fetch_add(1, std::memory_order_relaxed)) < elig_layers.size();) {
                    const int l = elig_layers[idx];
                    const auto & src = sources[size_t(l)];
                    uint64_t dead_sum = 0;
                    int ok_cnt = 0;
                    for (int e : probe_es) {
                        if (!read_expert_raw(src, e, down_exp_bytes, buf)) continue;
                        const uint16_t fl = mxfp4_scan_down_live_mask(buf.data(), hidden, ff, tmp_mask.data());
                        dead_sum += uint64_t(ff - int(fl));
                        ++ok_cnt;
                    }
                    if (ok_cnt > 0) {
                        const double dead_ratio = double(dead_sum) / (double(ok_cnt) * double(ff));
                        if (dead_ratio >= min_layer_dead_ratio) {
                            layer_active[size_t(l)] = 1u;
                        }
                    }
                }
            };
            const int nw = std::min<int>(n_workers, int(elig_layers.size()));
            std::vector<std::thread> pool;
            for (int w = 1; w < nw; ++w) pool.emplace_back(probe_worker);
            probe_worker();
            for (auto & t : pool) t.join();

            // Phase 2: exhaustive parallel scan on active layers only.
            std::vector<std::pair<int, int>> scan_jobs;
            for (int l : elig_layers) {
                if (!layer_active[size_t(l)]) continue;
                masks[size_t(l)].assign(size_t(n_experts), std::vector<uint32_t>(size_t(groups), 0u));
                for (int e = 0; e < n_experts; ++e) scan_jobs.emplace_back(l, e);
            }
            if (!scan_jobs.empty()) {
                std::atomic<size_t> next_j{0};
                std::atomic<bool> scan_ok{true};
                auto scan_worker = [&]() {
                    std::vector<uint8_t> buf;
                    for (size_t idx; (idx = next_j.fetch_add(1, std::memory_order_relaxed)) < scan_jobs.size();) {
                        if (!scan_ok.load(std::memory_order_relaxed)) break;
                        const int l = scan_jobs[idx].first;
                        const int e = scan_jobs[idx].second;
                        if (!read_expert_raw(sources[size_t(l)], e, down_exp_bytes, buf)) {
                            scan_ok.store(false, std::memory_order_relaxed);
                            break;
                        }
                        (void) mxfp4_scan_down_live_mask(buf.data(), hidden, ff,
                                                         masks[size_t(l)][size_t(e)].data());
                    }
                };
                const int nw2 = std::min<int>(n_workers, int(scan_jobs.size()));
                std::vector<std::thread> pool2;
                for (int w = 1; w < nw2; ++w) pool2.emplace_back(scan_worker);
                scan_worker();
                for (auto & t : pool2) t.join();
                if (!scan_ok.load(std::memory_order_relaxed)) {
                    // Abort compaction cleanly on any read error so model still runs on full path.
                    std::fill(layer_active.begin(), layer_active.end(), 0u);
                    for (auto & m : masks) m.clear();
                } else if (cacheable && !cpath.empty()) {
                    save_cache_file(cpath, fp, n_layers, n_experts, ff, layer_active, masks);
                }
            } else if (cacheable && !cpath.empty()) {
                // Cache the negative result too so post-preview full models skip probing on warm restarts.
                save_cache_file(cpath, fp, n_layers, n_experts, ff, layer_active, masks);
            }
        }
    }

    // Phase 3: collect all f_live across active layers and solve globally optimal 1D DP buckets.
    std::vector<uint16_t> all_f_live;
    for (int l = 0; l < n_layers; ++l) {
        if (!layer_active[size_t(l)]) continue;
        for (int e = 0; e < n_experts; ++e) {
            uint16_t fl = 0;
            for (uint32_t w : masks[size_t(l)][size_t(e)]) fl = uint16_t(fl + uint16_t(std::popcount(w)));
            all_f_live.push_back(fl);
        }
    }
    const int min_bk = std::max(1, int(all_f_live.size() / 16u));
    const auto buckets = mxfp4_choose_buckets(all_f_live, hidden, ff, max_compact_buckets, min_bk);
    res->stats_.compact_buckets = int(buckets.size());

    std::vector<size_t> bucket_bytes(buckets.size(), 0u);
    for (size_t k = 0; k < buckets.size(); ++k) {
        bucket_bytes[k] = mxfp4_ragged_layout(hidden, ff, int(buckets[k])).compact_bytes;
    }

    for (int l = 0; l < n_layers; ++l) {
        auto & L = res->layers_[size_t(l)];
        L.ff = ff;
        L.hidden = hidden;
        if (!layer_active[size_t(l)] || buckets.empty()) continue;

        L.experts.resize(size_t(n_experts));
        int comp_in_layer = 0;
        double live_sum = 0.0;
        for (int e = 0; e < n_experts; ++e) {
            auto & em = L.experts[size_t(e)];
            std::vector<uint16_t> grp_beg(size_t(groups + 1), 0u);
            uint16_t fl = 0;
            build_grp_beg_from_mask(masks[size_t(l)][size_t(e)].data(), groups, grp_beg.data(), fl);
            em.f_live = fl;
            // Find smallest compact bucket >= fl.
            size_t bk = buckets.size();
            for (size_t k = 0; k < buckets.size(); ++k) {
                if (fl <= buckets[k]) { bk = k; break; }
            }
            if (bk < buckets.size() && bucket_bytes[bk] < full_slot_b) {
                const auto lay = mxfp4_ragged_layout(hidden, ff, int(fl));
                if (lay.compact_bytes <= bucket_bytes[bk] && lay.compact_bytes < full_slot_b) {
                    em.hdr_bytes = lay.hdr_bytes;
                    em.up_w_off = lay.up_w_off;
                    em.up_a_off = lay.up_a_off;
                    em.dn_w_off = lay.dn_w_off;
                    em.dn_a_off = lay.dn_a_off;
                    em.compact_bytes = lay.compact_bytes;
                    em.block_bytes = bucket_bytes[bk];
                    em.mask = std::move(masks[size_t(l)][size_t(e)]);
                    em.grp_beg = std::move(grp_beg);
                    res->max_compact_bytes_ = std::max(res->max_compact_bytes_, em.compact_bytes);
                    ++comp_in_layer;
                    live_sum += double(fl) / double(ff);
                    res->stats_.full_bytes += full_slot_b;
                    res->stats_.bucketed_bytes += em.block_bytes;
                    continue;
                }
            }
            em.block_bytes = full_slot_b;
            live_sum += 1.0;
            res->stats_.full_bytes += full_slot_b;
            res->stats_.bucketed_bytes += full_slot_b;
        }
        if (comp_in_layer > 0) {
            L.has_compacted = true;
            L.avg_live_ratio = live_sum / double(n_experts);
            ++res->stats_.layers_compacted;
            res->stats_.experts_compacted += comp_in_layer;
        } else {
            L.experts.clear();
        }
    }

    if (res->stats_.full_bytes > res->stats_.bucketed_bytes) {
        res->stats_.saved_bytes = res->stats_.full_bytes - res->stats_.bucketed_bytes;
    }
    const auto t1 = std::chrono::steady_clock::now();
    res->stats_.scan_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return res;
}

std::vector<size_t> Mxfp4LiveMap::expert_block_bytes(const std::vector<size_t> & fallback_layer_bytes) const {
    std::vector<size_t> out(size_t(layers_.size()) * size_t(n_experts_), 0u);
    for (size_t l = 0; l < layers_.size(); ++l) {
        const size_t fb = (l < fallback_layer_bytes.size()) ? fallback_layer_bytes[l] : 0u;
        for (int e = 0; e < n_experts_; ++e) {
            const auto * m = expert(int(l), e);
            out[l * size_t(n_experts_) + size_t(e)] = (m && m->compacted()) ? m->block_bytes : fb;
        }
    }
    return out;
}

}  // namespace tqllm
