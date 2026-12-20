#pragma once
// CPU core topology discovery and thread-pinning helpers for HostTierCpuExec.
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <string>
#include <utility>
#include <vector>

#if defined(__linux__)
#include <pthread.h>
#include <sched.h>
#endif

namespace tqllm {
namespace host_tier_pin_detail {

inline int detect_smt_factor() {
#if defined(__linux__)
    std::ifstream f("/sys/devices/system/cpu/cpu0/topology/thread_siblings_list");
    std::string line;
    if (std::getline(f, line) && !line.empty()) {
        int count = 0;
        size_t pos = 0;
        while (pos < line.size()) {
            size_t end = line.find(',', pos);
            if (end == std::string::npos) end = line.size();
            const std::string tok = line.substr(pos, end - pos);
            const size_t dash = tok.find('-');
            if (dash != std::string::npos) {
                const int lo = std::atoi(tok.substr(0, dash).c_str());
                const int hi = std::atoi(tok.substr(dash + 1).c_str());
                if (hi >= lo) count += (hi - lo + 1);
            } else if (!tok.empty()) {
                ++count;
            }
            pos = end + 1;
        }
        if (count >= 1 && count <= 4) return count;
    }
#endif
    return 1;
}

// Discover allowed logical CPUs ordered 1-per-physical-core first (P-cores before E-cores by max freq),
// followed by SMT siblings. Also returns the (pkg, core) key per logical CPU so callers can detect
// physical-core collisions with pinned workers in O(1) via sched_getcpu().
inline std::vector<int> discover_cpu_pin_order(int & out_phys_count,
                                               std::vector<std::pair<int, int>> * out_core_of_cpu = nullptr) {
    out_phys_count = 0;
    if (out_core_of_cpu) out_core_of_cpu->clear();
#if defined(__linux__)
    cpu_set_t allowed;
    CPU_ZERO(&allowed);
    if (pthread_getaffinity_np(pthread_self(), sizeof(allowed), &allowed) != 0 &&
        sched_getaffinity(0, sizeof(allowed), &allowed) != 0) {
        return {};
    }
    struct Entry { int cpu = 0, pkg = 0, core = 0; uint64_t khz = 0; };
    auto read_u64 = [](const std::string & path, uint64_t & v) -> bool {
        std::ifstream f(path);
        return bool(f >> v);
    };
    std::map<std::pair<int, int>, std::vector<Entry>> by_core;
    int max_cpu = -1;
    for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
        if (!CPU_ISSET(cpu, &allowed)) continue;
        Entry e{cpu, 0, cpu, 0};
        const std::string base = "/sys/devices/system/cpu/cpu" + std::to_string(cpu);
        uint64_t v = 0;
        if (read_u64(base + "/topology/physical_package_id", v)) e.pkg = int(v);
        if (read_u64(base + "/topology/core_id", v)) e.core = int(v);
        if (read_u64(base + "/cpufreq/cpuinfo_max_freq", v) && v > 0) e.khz = v;
        else if (read_u64(base + "/cpufreq/base_frequency", v) && v > 0) e.khz = v;
        by_core[{e.pkg, e.core}].push_back(e);
        if (cpu > max_cpu) max_cpu = cpu;
    }
    if (out_core_of_cpu && max_cpu >= 0) {
        out_core_of_cpu->assign(size_t(max_cpu + 1), {-1, -1});
        for (const auto & [k, grp] : by_core)
            for (const auto & e : grp) (*out_core_of_cpu)[size_t(e.cpu)] = k;
    }
    std::vector<Entry> primary, smt;
    primary.reserve(by_core.size());
    for (auto & [k, grp] : by_core) {
        (void) k;
        std::sort(grp.begin(), grp.end(), [](const Entry & a, const Entry & b) { return a.cpu < b.cpu; });
        primary.push_back(grp.front());
        for (size_t i = 1; i < grp.size(); ++i) smt.push_back(grp[i]);
    }
    auto rank_cmp = [](const Entry & a, const Entry & b) {
        if (a.khz != b.khz) return a.khz > b.khz;
        if (a.pkg != b.pkg) return a.pkg < b.pkg;
        return a.cpu < b.cpu;
    };
    std::sort(primary.begin(), primary.end(), rank_cmp);
    std::sort(smt.begin(), smt.end(), rank_cmp);
    out_phys_count = int(primary.size());
    std::vector<int> order;
    order.reserve(primary.size() + smt.size());
    for (const auto & e : primary) order.push_back(e.cpu);
    for (const auto & e : smt) order.push_back(e.cpu);
    return order;
#else
    return {};
#endif
}

inline void pin_this_thread(int cpu) noexcept {
#if defined(__linux__)
    if (cpu < 0 || cpu >= CPU_SETSIZE) return;
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu, &set);
    (void) pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
#else
    (void) cpu;
#endif
}

inline bool pin_thread_save(int cpu, unsigned char * prev_mask, size_t prev_cap) noexcept {
#if defined(__linux__)
    if (cpu < 0 || cpu >= CPU_SETSIZE || !prev_mask || prev_cap < sizeof(cpu_set_t)) return false;
    cpu_set_t prev;
    CPU_ZERO(&prev);
    if (pthread_getaffinity_np(pthread_self(), sizeof(prev), &prev) != 0) return false;
    if (CPU_COUNT(&prev) == 1 && CPU_ISSET(cpu, &prev)) return false;
    cpu_set_t one;
    CPU_ZERO(&one);
    CPU_SET(cpu, &one);
    if (pthread_setaffinity_np(pthread_self(), sizeof(one), &one) != 0) return false;
    std::memcpy(prev_mask, &prev, sizeof(prev));
    return true;
#else
    (void) cpu;
    (void) prev_mask;
    (void) prev_cap;
    return false;
#endif
}

inline void restore_thread_affinity(const unsigned char * prev_mask, size_t prev_cap) noexcept {
#if defined(__linux__)
    if (!prev_mask || prev_cap < sizeof(cpu_set_t)) return;
    cpu_set_t prev;
    std::memcpy(&prev, prev_mask, sizeof(prev));
    (void) pthread_setaffinity_np(pthread_self(), sizeof(prev), &prev);
#else
    (void) prev_mask;
    (void) prev_cap;
#endif
}

class ScopedCorePin {
public:
    explicit ScopedCorePin(int cpu) noexcept {
        active_ = pin_thread_save(cpu, prev_mask_, sizeof(prev_mask_));
    }
    ~ScopedCorePin() noexcept {
        if (active_) restore_thread_affinity(prev_mask_, sizeof(prev_mask_));
    }
    ScopedCorePin(const ScopedCorePin &) = delete;
    ScopedCorePin & operator=(const ScopedCorePin &) = delete;
private:
    bool active_ = false;
    alignas(8) unsigned char prev_mask_[128] = {};
};

}  // namespace host_tier_pin_detail
}  // namespace tqllm
