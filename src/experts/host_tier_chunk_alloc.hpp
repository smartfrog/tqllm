#pragma once
// Shared HostExpertTier chunk allocator: anonymous mmap + 2 MiB THP + cudaHostRegister on Linux
// (so detached chunks return physical RAM synchronously via munmap instead of lingering in glibc's heap),
// with automatic cudaMallocHost fallback on non-Linux or registration failure.
#include "device_free.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <limits>
#include <string>
#include <vector>
#if defined(__linux__)
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace tqllm {

inline size_t host_tier_thp_page_size(size_t page_sz) noexcept {
#if defined(__linux__)
    static const size_t pmd_sz = [page_sz]() noexcept -> size_t {
        try {
            std::ifstream f("/sys/kernel/mm/transparent_hugepage/hpage_pmd_size");
            size_t v = 0;
            if (f && (f >> v) && v >= page_sz && (v & (v - 1u)) == 0) return v;
        } catch (...) {}
        return page_sz * 512u;  // 2 MiB on 4 KiB-page Linux
    }();
    return pmd_sz;
#else
    return page_sz * 512u;
#endif
}

inline void * host_tier_mmap_chunk(size_t bytes, bool align_2m, size_t & mapped_bytes) noexcept {
    mapped_bytes = 0;
#if defined(__linux__)
    const long raw_ps = sysconf(_SC_PAGESIZE);
    const size_t page_sz = (raw_ps > 0) ? size_t(raw_ps) : size_t(4096);
    const size_t thp_align = host_tier_thp_page_size(page_sz);
    const size_t align = align_2m ? std::max(thp_align, page_sz) : page_sz;
    if (bytes == 0 || bytes > std::numeric_limits<size_t>::max() - (2u * align)) return nullptr;
    const size_t aligned_b = (bytes + align - 1u) & ~(align - 1u);
    void * raw = mmap(nullptr, aligned_b, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (raw == MAP_FAILED) return nullptr;
    if (!align_2m || (reinterpret_cast<uintptr_t>(raw) & (align - 1u)) == 0) {
        mapped_bytes = aligned_b;
        return raw;
    }
    (void) munmap(raw, aligned_b);
    const size_t total = aligned_b + align;
    raw = mmap(nullptr, total, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (raw == MAP_FAILED) return nullptr;
    const uintptr_t base = reinterpret_cast<uintptr_t>(raw);
    const uintptr_t aligned = (base + align - 1u) & ~(align - 1u);
    const size_t head = size_t(aligned - base);
    const size_t tail = align - head;
    if (head > 0) (void) munmap(raw, head);
    if (tail > 0) (void) munmap(reinterpret_cast<void *>(aligned + aligned_b), tail);
    mapped_bytes = aligned_b;
    return reinterpret_cast<void *>(aligned);
#else
    (void) bytes;
    (void) align_2m;
    return nullptr;
#endif
}

inline void host_tier_munmap_chunk(void * ptr, size_t mapped_bytes) noexcept {
#if defined(__linux__)
    if (ptr && mapped_bytes > 0) (void) munmap(ptr, mapped_bytes);
#else
    (void) ptr;
    (void) mapped_bytes;
#endif
}

inline bool host_tier_linux_thp_available() noexcept {
#if defined(__linux__)
    static const bool enabled = []() noexcept -> bool {
        try {
            std::ifstream f("/sys/kernel/mm/transparent_hugepage/enabled");
            std::string s;
            if (!f || !std::getline(f, s)) return false;
            return s.find("[never]") == std::string::npos;
        } catch (...) {
            return false;
        }
    }();
    return enabled;
#else
    return false;
#endif
}

inline bool host_tier_linux_thp_sync_defrag() noexcept {
#if defined(__linux__)
    static const bool sync_defrag = []() noexcept -> bool {
        try {
            std::ifstream f("/sys/kernel/mm/transparent_hugepage/defrag");
            std::string s;
            if (!f || !std::getline(f, s)) return false;
            return s.find("[madvise]") != std::string::npos || s.find("[always]") != std::string::npos;
        } catch (...) {
            return false;
        }
    }();
    return sync_defrag;
#else
    return false;
#endif
}

// Tracks per-chunk allocation mode (mmap + cudaHostRegister vs cudaMallocHost fallback) for one HostExpertTier.
class HostTierChunkPool {
public:
    char * alloc(int chunk_idx, size_t bytes, size_t reserve_bytes, bool allow_thp = true,
                 bool cap_thp_half_ram = false) noexcept {
        if (chunk_idx < 0 || bytes == 0) return nullptr;
        if (size_t(chunk_idx) >= mmap_bytes_.size()) {
            try { mmap_bytes_.resize(size_t(chunk_idx) + 1u, 0u); } catch (...) { return nullptr; }
        }
        mmap_bytes_[size_t(chunk_idx)] = 0u;
#if defined(__linux__)
        const long raw_ps = sysconf(_SC_PAGESIZE);
        const size_t page_sz = (raw_ps > 0) ? size_t(raw_ps) : size_t(4096);
        const size_t thp_align = host_tier_thp_page_size(page_sz);
        // Request hugepage THP while unfragmented RAM remains (>= reserve + 9 chunks) on hosts > 64 chunks
        // so all ranks get ~100% THP without triggering synchronous compaction or OS swap.
        bool want_thp = false;
        if (allow_thp && host_tier_linux_thp_available() && bytes >= thp_align &&
            host_ram_bytes() / bytes > 64u) {
            try {
                size_t min_avail = reserve_bytes + bytes * 9u;
                if (cap_thp_half_ram && host_tier_linux_thp_sync_defrag()) {
                    min_avail = std::max(min_avail, host_ram_bytes() / 2u);
                }
                want_thp = host_available_ram_bytes() >= min_avail;
            } catch (...) {
                want_thp = false;
            }
        }
        size_t mapped_b = 0;
        if (void * p = host_tier_mmap_chunk(bytes, want_thp, mapped_b); p && mapped_b > 0) {
            if (want_thp) {
                (void) madvise(p, mapped_b, MADV_HUGEPAGE);
                // Fault 1 byte per THP stride so Linux backs the VMA with hugepages before CUDA pins it.
                auto * cp = static_cast<volatile char *>(p);
                for (size_t off = 0; off < mapped_b; off += thp_align) cp[off] = 0;
            }
            if (cudaHostRegister(p, mapped_b, cudaHostRegisterPortable) == cudaSuccess) {
                mmap_bytes_[size_t(chunk_idx)] = mapped_b;
                return static_cast<char *>(p);
            }
            (void) cudaGetLastError();
            host_tier_munmap_chunk(p, mapped_b);
        }
#else
        (void) reserve_bytes;
        (void) allow_thp;
#endif
        char * m = nullptr;
        if (cudaMallocHost(reinterpret_cast<void **>(&m), bytes) != cudaSuccess) {
            (void) cudaGetLastError();
            return nullptr;
        }
        return m;
    }

    void free(int chunk_idx, char * ptr) noexcept {
        if (!ptr) return;
        const size_t mapped_b =
            (chunk_idx >= 0 && size_t(chunk_idx) < mmap_bytes_.size())
                ? mmap_bytes_[size_t(chunk_idx)]
                : 0u;
        if (mapped_b > 0) {
            mmap_bytes_[size_t(chunk_idx)] = 0u;
            (void) cudaHostUnregister(ptr);
            (void) cudaGetLastError();
            host_tier_munmap_chunk(ptr, mapped_b);
        } else {
            (void) cudaFreeHost(ptr);
            (void) cudaGetLastError();
        }
    }

    void clear() noexcept { mmap_bytes_.clear(); }

private:
    std::vector<size_t> mmap_bytes_;
};

}  // namespace tqllm
