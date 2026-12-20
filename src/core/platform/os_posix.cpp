#include "os_file.hpp"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fcntl.h>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#if defined(__linux__) && defined(O_DIRECT) && defined(__has_include)
#if __has_include(<linux/io_uring.h>)
#include <linux/io_uring.h>
#include <sys/syscall.h>
#if defined(__NR_io_uring_setup) && defined(__NR_io_uring_enter)
#define TQ_HAVE_IO_URING 1
#endif
#endif
#endif
#if defined(__APPLE__)
#include <crt_externs.h>
#endif

namespace tqllm::os {

size_t page_size() {
    const long p = sysconf(_SC_PAGESIZE);
    return p > 0 ? size_t(p) : 4096;
}
size_t physical_ram_bytes() { return size_t(sysconf(_SC_PHYS_PAGES)) * page_size(); }
size_t available_ram_bytes() { return 0; }  // Linux reads MemAvailable + cgroup limits in device_free.hpp

struct MappedFile::Impl { int fd = -1; };

MappedFile::MappedFile(const std::string & path) : path_(path), impl_(std::make_unique<Impl>()) {
    impl_->fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (impl_->fd < 0) throw std::runtime_error("map open " + path + ": " + std::string(std::strerror(errno)));
    struct stat info{};
    if (fstat(impl_->fd, &info) || info.st_size <= 0 || uint64_t(info.st_size) > std::numeric_limits<size_t>::max()) {
        close(impl_->fd);
        throw std::runtime_error("map " + path + ": invalid file size");
    }
    size_ = size_t(info.st_size);
    void * base = mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, impl_->fd, 0);
    const int error = errno;
    if (base == MAP_FAILED) {
        close(impl_->fd);
        throw std::runtime_error("mmap " + path + ": " + std::string(std::strerror(error)));
    }
    data_ = static_cast<const char *>(base);
}
MappedFile::~MappedFile() {
    if (data_) munmap(const_cast<char *>(data_), size_);
    if (impl_ && impl_->fd >= 0) close(impl_->fd);
}
bool MappedFile::drop(size_t offset, size_t bytes) const noexcept {
    if (offset > size_ || bytes > size_ - offset) return false;
    if (!bytes) return true;
    const size_t page = page_size();
    const size_t start = (offset + page - 1) / page * page, stop = (offset + bytes) / page * page;
    if (stop <= start) return true;
    if (madvise(const_cast<char *>(data_) + start, stop - start, MADV_DONTNEED)) return false;
#if defined(__linux__)
    return posix_fadvise(impl_->fd, off_t(start), off_t(stop - start), POSIX_FADV_DONTNEED) == 0;
#else
    return true;  // macOS: no posix_fadvise; madvise above already drops the mapped pages
#endif
}
void MappedFile::advise_random() const noexcept { madvise(const_cast<char *>(data_), size_, MADV_RANDOM); }
static void advise_range(const char * data, size_t size, size_t offset, size_t bytes, int advice) noexcept {
    if (offset >= size || !bytes) return;
    bytes = std::min(bytes, size - offset);
    const size_t page = page_size(), start = offset / page * page, stop = (offset + bytes + page - 1) / page * page;
    madvise(const_cast<char *>(data) + start, std::min(stop, (size + page - 1) / page * page) - start, advice);
}
void MappedFile::advise_random(size_t offset, size_t bytes) const noexcept { advise_range(data_, size_, offset, bytes, MADV_RANDOM); }
void MappedFile::prefetch(size_t offset, size_t bytes) const noexcept { advise_range(data_, size_, offset, bytes, MADV_WILLNEED); }
void MappedFile::advise_willneed(size_t offset, size_t bytes) const noexcept { prefetch(offset, bytes); }

struct ReadFile::Impl {
    int fd = -1;
#if defined(__linux__) && defined(O_DIRECT)
    std::string path;
    mutable std::once_flag direct_once;
    mutable std::atomic<int> direct_fd{-1};
#endif
};
ReadFile::ReadFile(const std::string & path) : impl_(std::make_unique<Impl>()) {
    impl_->fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
#if defined(__linux__) && defined(O_DIRECT)
    impl_->path = path;
#endif
}
ReadFile::~ReadFile() {
#if defined(__linux__) && defined(O_DIRECT)
    const int dfd = impl_->direct_fd.load(std::memory_order_relaxed);
    if (dfd >= 0) close(dfd);
#endif
    if (impl_->fd >= 0) close(impl_->fd);
}
bool ReadFile::ok() const { return impl_->fd >= 0; }
int64_t ReadFile::read_at(void * dst, size_t bytes, uint64_t offset) const {
    auto * out = static_cast<char *>(dst);
    size_t done = 0;
    while (done < bytes) {
        const ssize_t r = pread(impl_->fd, out + done, bytes - done, off_t(offset + done));
        if (r < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (r == 0) break;
        done += size_t(r);
    }
    return int64_t(done);
}
#ifdef TQ_HAVE_IO_URING
namespace {

// Per-thread Linux io_uring instance for high-QD chunked O_DIRECT reads (> 256 KiB).
// Splits multi-megabyte aligned O_DIRECT transfers into parallel 256 KiB NVMe I/Os
// without external liburing dependencies, falling back transparently to pread() when
// io_uring is unavailable (seccomp/older kernel) or on short read / EINVAL.
class ThreadDirectUring {
public:
    static constexpr size_t kChunk = size_t(512) << 10;  // 512 KiB per SQE (beats pread on both 3t decode and 12t prefill)
    static constexpr unsigned kMaxBatch = 16u;           // up to 8 MiB per batch (fits 16-entry ring)

    ~ThreadDirectUring() noexcept { close_ring(); }

    void disable() noexcept {
        close_ring();
        state_ = State::Failed;
    }

    // Attempt to read `bytes` (4 KiB-aligned) from O_DIRECT `dfd` at 4 KiB-aligned `offset`
    // into 4 KiB-aligned `out`. Advances `done` for any verified contiguous prefix.
    // Returns +1 on complete read (`done == bytes`), 0 to let pread() finish from `done`,
    // or -1 on hard I/O error. Sets `saw_einval` if a CQE returned -EINVAL before any success.
    int read_aligned(int dfd, char * out, size_t bytes, uint64_t offset, size_t & done,
                     bool & saw_einval) noexcept {
        saw_einval = false;
        if (bytes - done <= kChunk || state_ == State::Failed) return 0;
        if (state_ == State::Uninit && !init()) return 0;

        const unsigned lim = std::min<unsigned>(entries_, kMaxBatch);
        const size_t max_batch_bytes = size_t(lim) * kChunk;
        while (done < bytes) {
            const size_t batch = std::min(bytes - done, max_batch_bytes);
            if (batch <= kChunk) return 0;  // single pread finishes a <= 1-chunk tail
            unsigned lens[kMaxBatch];
            int32_t res[kMaxBatch];
            unsigned n_chunks = 0;
            for (size_t off = 0; off < batch; ++n_chunks) {
                const size_t len = std::min(kChunk, batch - off);
                lens[n_chunks] = unsigned(len);
                res[n_chunks] = -EIO;
                off += len;
            }
            const unsigned init_head = sq_head_->load(std::memory_order_acquire);
            unsigned tail = sq_tail_->load(std::memory_order_relaxed);
            size_t sub_off = 0;
            for (unsigned ci = 0; ci < n_chunks; ++ci) {
                const unsigned idx = tail & *sq_mask_;
                auto & sqe = sqes_[idx];
                std::memset(&sqe, 0, sizeof(sqe));
                sqe.opcode = IORING_OP_READ;
                sqe.fd = dfd;
                sqe.off = offset + done + sub_off;
                sqe.addr = uint64_t(reinterpret_cast<uintptr_t>(out + done + sub_off));
                sqe.len = lens[ci];
                sqe.user_data = uint64_t(ci);
                sq_array_[idx] = idx;
                ++tail;
                sub_off += lens[ci];
            }
            sq_tail_->store(tail, std::memory_order_release);

            unsigned completed = 0;
            bool enter_failed = false;
            while (completed < n_chunks) {
                const unsigned cur_head = sq_head_->load(std::memory_order_acquire);
                const unsigned to_sub = tail - cur_head;
                const unsigned need_c = n_chunks - completed;
                const int r = int(syscall(__NR_io_uring_enter, ring_fd_, to_sub, need_c,
                                          IORING_ENTER_GETEVENTS, nullptr, 0));
                if (r < 0) {
                    if (errno == EINTR) continue;
                    if (errno != EAGAIN && errno != EBUSY) {
                        enter_failed = true;
                        break;
                    }
                }
                unsigned chead = cq_head_->load(std::memory_order_relaxed);
                const unsigned ctail = cq_tail_->load(std::memory_order_acquire);
                while (chead != ctail) {
                    const auto & cqe = cqes_[chead & *cq_mask_];
                    const unsigned ci = unsigned(cqe.user_data);
                    if (ci < n_chunks) res[ci] = cqe.res;
                    ++completed;
                    ++chead;
                }
                cq_head_->store(chead, std::memory_order_release);
            }
            if (enter_failed) {
                const unsigned submitted = sq_head_->load(std::memory_order_acquire) - init_head;
                while (completed < submitted) {
                    const int r = int(syscall(__NR_io_uring_enter, ring_fd_, 0u, submitted - completed,
                                              IORING_ENTER_GETEVENTS, nullptr, 0));
                    if (r < 0 && errno != EINTR) break;
                    unsigned chead = cq_head_->load(std::memory_order_relaxed);
                    const unsigned ctail = cq_tail_->load(std::memory_order_acquire);
                    while (chead != ctail) { ++completed; ++chead; }
                    cq_head_->store(chead, std::memory_order_release);
                }
                disable();
                return 0;
            }

            for (unsigned ci = 0; ci < n_chunks; ++ci) {
                if (res[ci] == int32_t(lens[ci])) {
                    done += size_t(lens[ci]);
                    continue;
                }
                if (res[ci] < 0) {
                    const int err = -res[ci];
                    if (err == EOPNOTSUPP) {
                        disable();
                        return 0;
                    }
                    if (err == EINVAL) {
                        saw_einval = !ever_succeeded_;
                        return 0;
                    }
                    if (err == EAGAIN || err == EINTR) return 0;
                    return -1;
                }
                return 0;  // short read (EOF): let pread() handle exact tail
            }
            ever_succeeded_ = true;
        }
        return 1;
    }

private:
    enum class State : uint8_t { Uninit, Ready, Failed };
    State state_ = State::Uninit;
    bool ever_succeeded_ = false;
    int ring_fd_ = -1;
    char * sq_ptr_ = nullptr;
    char * cq_ptr_ = nullptr;
    size_t sq_sz_ = 0;
    size_t cq_sz_ = 0;
    struct io_uring_sqe * sqes_ = nullptr;
    size_t sqes_sz_ = 0;
    std::atomic<unsigned> * sq_head_ = nullptr;
    std::atomic<unsigned> * sq_tail_ = nullptr;
    unsigned * sq_mask_ = nullptr;
    unsigned * sq_array_ = nullptr;
    std::atomic<unsigned> * cq_head_ = nullptr;
    std::atomic<unsigned> * cq_tail_ = nullptr;
    unsigned * cq_mask_ = nullptr;
    struct io_uring_cqe * cqes_ = nullptr;
    unsigned entries_ = 0;

    bool init() noexcept {
        struct io_uring_params p{};
        const int fd = int(syscall(__NR_io_uring_setup, kMaxBatch, &p));
        if (fd < 0) {
            state_ = State::Failed;
            return false;
        }
        (void) fcntl(fd, F_SETFD, FD_CLOEXEC);
        if (p.sq_entries == 0 || p.cq_entries < p.sq_entries) {
            close(fd);
            state_ = State::Failed;
            return false;
        }
        const size_t sq_sz = size_t(p.sq_off.array) + size_t(p.sq_entries) * sizeof(unsigned);
        const size_t cq_sz = size_t(p.cq_off.cqes) + size_t(p.cq_entries) * sizeof(struct io_uring_cqe);
        const size_t ring_sz = (p.features & IORING_FEAT_SINGLE_MMAP) ? std::max(sq_sz, cq_sz) : sq_sz;
        void * sq_m = mmap(nullptr, ring_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, fd, IORING_OFF_SQ_RING);
        if (sq_m == MAP_FAILED) {
            close(fd);
            state_ = State::Failed;
            return false;
        }
        void * cq_m = (p.features & IORING_FEAT_SINGLE_MMAP)
                          ? sq_m
                          : mmap(nullptr, cq_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, fd, IORING_OFF_CQ_RING);
        if (cq_m == MAP_FAILED) {
            munmap(sq_m, ring_sz);
            close(fd);
            state_ = State::Failed;
            return false;
        }
        const size_t sqes_sz = size_t(p.sq_entries) * sizeof(struct io_uring_sqe);
        void * sqes_m = mmap(nullptr, sqes_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, fd, IORING_OFF_SQES);
        if (sqes_m == MAP_FAILED) {
            if (cq_m != sq_m) munmap(cq_m, cq_sz);
            munmap(sq_m, ring_sz);
            close(fd);
            state_ = State::Failed;
            return false;
        }
        ring_fd_ = fd;
        sq_ptr_ = static_cast<char *>(sq_m);
        cq_ptr_ = static_cast<char *>(cq_m);
        sq_sz_ = ring_sz;
        cq_sz_ = cq_sz;
        sqes_ = static_cast<struct io_uring_sqe *>(sqes_m);
        sqes_sz_ = sqes_sz;
        entries_ = p.sq_entries;
        sq_head_ = reinterpret_cast<std::atomic<unsigned> *>(sq_ptr_ + p.sq_off.head);
        sq_tail_ = reinterpret_cast<std::atomic<unsigned> *>(sq_ptr_ + p.sq_off.tail);
        sq_mask_ = reinterpret_cast<unsigned *>(sq_ptr_ + p.sq_off.ring_mask);
        sq_array_ = reinterpret_cast<unsigned *>(sq_ptr_ + p.sq_off.array);
        cq_head_ = reinterpret_cast<std::atomic<unsigned> *>(cq_ptr_ + p.cq_off.head);
        cq_tail_ = reinterpret_cast<std::atomic<unsigned> *>(cq_ptr_ + p.cq_off.tail);
        cq_mask_ = reinterpret_cast<unsigned *>(cq_ptr_ + p.cq_off.ring_mask);
        cqes_ = reinterpret_cast<struct io_uring_cqe *>(cq_ptr_ + p.cq_off.cqes);
        state_ = State::Ready;
        return true;
    }

    void close_ring() noexcept {
        if (sqes_) { munmap(sqes_, sqes_sz_); sqes_ = nullptr; }
        if (cq_ptr_ && cq_ptr_ != sq_ptr_) munmap(cq_ptr_, cq_sz_);
        cq_ptr_ = nullptr;
        if (sq_ptr_) { munmap(sq_ptr_, sq_sz_); sq_ptr_ = nullptr; }
        if (ring_fd_ >= 0) { close(ring_fd_); ring_fd_ = -1; }
    }
};

}  // namespace
#endif

int64_t ReadFile::read_direct_at(void * dst, size_t bytes, uint64_t offset) const {
    if (!ok()) return -1;
    if (!bytes) return 0;
    auto fallback = [&](char * out, size_t rem, uint64_t off) -> int64_t {
        const int64_t got = read_at(out, rem, off);
        if (got > 0) {
            const uint64_t page = uint64_t(page_size());
            const uint64_t start = (off + page - 1) / page * page;
            const uint64_t stop = (off + uint64_t(got)) / page * page;
            if (stop > start) (void) drop_cache(start, stop - start);
        }
        return got;
    };
#if defined(__linux__) && defined(O_DIRECT)
    std::call_once(impl_->direct_once, [&] {
        const int dfd = open(impl_->path.c_str(), O_RDONLY | O_CLOEXEC | O_DIRECT);
        if (dfd < 0) return;
        struct stat st0{}, st1{};
        if (fstat(impl_->fd, &st0) == 0 && fstat(dfd, &st1) == 0 &&
            st0.st_dev == st1.st_dev && st0.st_ino == st1.st_ino) {
            impl_->direct_fd.store(dfd, std::memory_order_release);
        } else {
            close(dfd);
        }
    });
    const int dfd = impl_->direct_fd.load(std::memory_order_acquire);
    if (dfd >= 0) {
        constexpr size_t kAlign = 4096;
        constexpr size_t kChunk = size_t(8) << 20;
        auto read_aligned_direct = [&](char * buf, size_t len, uint64_t off, size_t & got, bool & need_fallback) -> bool {
            got = 0;
            need_fallback = false;
            bool disable_uring_on_pread_ok = false;
#ifdef TQ_HAVE_IO_URING
            thread_local ThreadDirectUring uring;
            if (len > ThreadDirectUring::kChunk) {
                const int ur = uring.read_aligned(dfd, buf, len, off, got, disable_uring_on_pread_ok);
                if (ur < 0) return false;
                if (ur > 0) return true;
            }
#endif
            while (got < len) {
                const ssize_t r = pread(dfd, buf + got, len - got, off_t(off + got));
                if (r < 0) {
                    if (errno == EINTR) continue;
                    if (errno == EINVAL) { need_fallback = true; return true; }
                    return false;
                }
                if (r == 0) break;
#ifdef TQ_HAVE_IO_URING
                if (disable_uring_on_pread_ok) {
                    uring.disable();
                    disable_uring_on_pread_ok = false;
                }
#endif
                got += size_t(r);
                if ((got & (kAlign - 1)) != 0) break;  // short read at EOF
            }
            return true;
        };
        auto * out = static_cast<char *>(dst);
        // Zero-copy fast path when file offset, length, and destination pointer are 4 KiB-aligned.
        if ((offset & (kAlign - 1)) == 0 && (bytes & (kAlign - 1)) == 0 &&
            (reinterpret_cast<uintptr_t>(out) & (kAlign - 1)) == 0) {
            size_t done = 0;
            bool need_fallback = false;
            if (!read_aligned_direct(out, bytes, offset, done, need_fallback)) return -1;
            if (!need_fallback) return int64_t(done);
            const int64_t tail = fallback(out + done, bytes - done, offset + done);
            return tail < 0 ? -1 : int64_t(done) + tail;
        }
        struct DirectBounce {
            char * buf = nullptr;
            size_t cap = 0;
            ~DirectBounce() noexcept { std::free(buf); }
            char * ensure(size_t need) {
                if (need <= cap) return buf;
                void * p = nullptr;
                if (posix_memalign(&p, kAlign, need) != 0) return nullptr;
                std::free(buf);
                buf = static_cast<char *>(p);
                cap = need;
                return buf;
            }
        };
        thread_local DirectBounce bounce;
        size_t done = 0;
        while (done < bytes) {
            const uint64_t cur = offset + done;
            const uint64_t a_off = cur & ~uint64_t(kAlign - 1);
            const size_t head = size_t(cur - a_off);
            const size_t step = std::min(bytes - done, kChunk - head);
            const size_t a_len = (head + step + kAlign - 1) & ~(kAlign - 1);
            char * b = bounce.ensure(a_len);
            if (!b) {
                const int64_t tail = fallback(out + done, bytes - done, cur);
                return tail < 0 ? -1 : int64_t(done) + tail;
            }
            size_t got = 0;
            bool need_fallback = false;
            if (!read_aligned_direct(b, a_len, a_off, got, need_fallback)) return -1;
            if (need_fallback) {
                const int64_t tail = fallback(out + done, bytes - done, cur);
                return tail < 0 ? -1 : int64_t(done) + tail;
            }
            if (got <= head) break;
            const size_t avail = std::min(step, got - head);
            std::memcpy(out + done, b + head, avail);
            done += avail;
            if (got < a_len) break;
        }
        return int64_t(done);
    }
#endif
    return fallback(static_cast<char *>(dst), bytes, offset);
}
void ReadFile::advise_random() const noexcept {
#if defined(__linux__)
    if (ok()) posix_fadvise(impl_->fd, 0, 0, POSIX_FADV_RANDOM);
#endif
}
bool ReadFile::drop_cache(uint64_t offset, uint64_t bytes) const noexcept {
#ifdef POSIX_FADV_DONTNEED
    return impl_->fd >= 0 && posix_fadvise(impl_->fd, off_t(offset), off_t(bytes), POSIX_FADV_DONTNEED) == 0;
#else
    (void) offset; (void) bytes; return false;
#endif
}

void * load_library(const std::string & path) { return dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL); }
void * library_symbol(void * library, const char * name) { return dlsym(library, name); }
void close_library(void * library) { if (library) dlclose(library); }
std::string library_error() { const char * e = dlerror(); return e ? e : "unknown error"; }

int process_id() { return int(getpid()); }
char ** environment() {
#if defined(__APPLE__)
    return *_NSGetEnviron();
#else
    return environ;
#endif
}

static void mkdirs_0700(const std::string & dir) {
    if (dir.empty()) throw std::runtime_error("write_user_only_atomic: empty directory");
    size_t pos = (dir[0] == '/') ? 1 : 0;
    while (pos <= dir.size()) {
        const size_t slash = dir.find('/', pos);
        const std::string sub = (slash == std::string::npos) ? dir : dir.substr(0, slash);
        if (!sub.empty()) {
            struct stat pst{};
            if (stat(sub.c_str(), &pst) != 0 || !S_ISDIR(pst.st_mode)) {
                if (mkdir(sub.c_str(), 0700) != 0 && errno != EEXIST) {
                    throw std::runtime_error("mkdir " + sub + ": " + std::string(std::strerror(errno)));
                }
            }
        }
        if (slash == std::string::npos) break;
        pos = slash + 1;
    }
    struct stat st{};
    if (lstat(dir.c_str(), &st) != 0 || !S_ISDIR(st.st_mode)) {
        throw std::runtime_error("not a directory (or symlink): " + dir);
    }
    if (chmod(dir.c_str(), 0700) != 0) {
        throw std::runtime_error("chmod 0700 " + dir + ": " + std::string(std::strerror(errno)));
    }
}

void write_user_only_atomic(const std::string & dir, const std::string & filename, const std::string & content) {
    if (filename.empty() || filename.find('/') != std::string::npos) {
        throw std::runtime_error("write_user_only_atomic: invalid filename " + filename);
    }
    mkdirs_0700(dir);
    static std::atomic<uint64_t> seq{0};
    const std::string target = dir + "/" + filename;
    const std::string tmp = dir + "/." + filename + ".tmp." + std::to_string(getpid()) + "." +
                            std::to_string(seq.fetch_add(1, std::memory_order_relaxed));
    int flags = O_CREAT | O_EXCL | O_WRONLY | O_CLOEXEC;
#ifdef O_NOFOLLOW
    flags |= O_NOFOLLOW;
#endif
    const int fd = open(tmp.c_str(), flags, 0600);
    if (fd < 0) {
        throw std::runtime_error("open temp " + tmp + ": " + std::string(std::strerror(errno)));
    }
    if (fchmod(fd, 0600) != 0) {
        const int err = errno;
        close(fd);
        unlink(tmp.c_str());
        throw std::runtime_error("fchmod 0600 " + tmp + ": " + std::string(std::strerror(err)));
    }
    size_t done = 0;
    while (done < content.size()) {
        const ssize_t w = write(fd, content.data() + done, content.size() - done);
        if (w < 0) {
            if (errno == EINTR) continue;
            const int err = errno;
            close(fd);
            unlink(tmp.c_str());
            throw std::runtime_error("write " + tmp + ": " + std::string(std::strerror(err)));
        }
        done += size_t(w);
    }
    if (fsync(fd) != 0) {
        const int err = errno;
        close(fd);
        unlink(tmp.c_str());
        throw std::runtime_error("fsync " + tmp + ": " + std::string(std::strerror(err)));
    }
    if (close(fd) != 0) {
        const int err = errno;
        unlink(tmp.c_str());
        throw std::runtime_error("close " + tmp + ": " + std::string(std::strerror(err)));
    }
    if (std::rename(tmp.c_str(), target.c_str()) != 0) {
        const int err = errno;
        unlink(tmp.c_str());
        throw std::runtime_error("rename " + tmp + " -> " + target + ": " + std::string(std::strerror(err)));
    }
    const int dfd = open(dir.c_str(), O_RDONLY | O_CLOEXEC);
    if (dfd >= 0) {
        (void) fsync(dfd);
        close(dfd);
    }
}

bool unlink_file(const std::string & path) noexcept {
    return !path.empty() && unlink(path.c_str()) == 0;
}

}  // namespace tqllm::os
