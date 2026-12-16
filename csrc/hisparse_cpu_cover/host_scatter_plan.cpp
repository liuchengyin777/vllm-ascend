// Host-side cache planning and KV transfer for 18-layer GLM-5.2 benchmark.
// Supports two H2D paths sharing the exact same CPU cache manager:
//   1) load_layer_direct  (baseline): coalesced runs -> multi-segment halMemcpyBatch directly to HBM hot cache
//   2) load_layer_scatter (hal_scatter / fused_scatter_sfa): pack header+payload -> single-segment halMemcpyBatch to HBM staging
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <numa.h>
#include <pthread.h>
#include <sched.h>
#include <thread>
#include <vector>
#include <unistd.h>

#include <mstx/ms_tools_ext.h>
#include "acl/acl.h"
#include "graph_packet_control.h"

extern "C" int drvMemcpy(uint64_t, size_t, uint64_t, size_t);
extern "C" int halMemcpyBatch(uint64_t*, uint64_t*, size_t*, size_t);

constexpr int kRowBytes = 656;
constexpr int kNopeBytes = 1024;
constexpr int kRopeBytes = 128;
constexpr int kBf16RowBytes = kNopeBytes + kRopeBytes;
constexpr int kMaxScatterSpanRows = 32;  // Keep all 64 AIV blocks balanced while keeping descriptor overhead tiny.
constexpr int kMaxGatherThreads = 8;
constexpr int kMaxH2DThreads = 4;

static void pin_and_boost_thread(pthread_t thread, int core_id, bool boost = true) {
    if (core_id >= 0) {
        const auto size = CPU_ALLOC_SIZE(core_id + 1);
        cpu_set_t* mask = CPU_ALLOC(core_id + 1);
        if (mask) {
            CPU_ZERO_S(size, mask);
            CPU_SET_S(core_id, size, mask);
            const int rc = pthread_setaffinity_np(thread, size, mask);
            CPU_FREE(mask);
            if (rc) std::fprintf(stderr, "pin CPU %d failed: %s\n", core_id, std::strerror(rc));
        }
    }
    if (!boost) return;
    struct sched_param sp {};
    sp.sched_priority = 50;
    (void)pthread_setschedparam(thread, SCHED_FIFO, &sp);
}

static void pin_and_boost_current_thread(int core_id, bool boost = true) {
    pin_and_boost_thread(pthread_self(), core_id, boost);
}

static std::vector<int> legacy_worker_cpus(int lead) {
    constexpr int slots = kMaxGatherThreads + kMaxH2DThreads;
    if (lead < 0) return std::vector<int>(slots, -1);
    using Mask = std::unique_ptr<bitmask, decltype(&numa_bitmask_free)>;
    Mask allowed(numa_allocate_cpumask(), numa_bitmask_free);
    Mask local(numa_allocate_cpumask(), numa_bitmask_free);
    const int node = numa_node_of_cpu(lead);
    if (node < 0 || !allowed || !local || numa_sched_getaffinity(0, allowed.get()) < 0 ||
        numa_node_to_cpus(node, local.get()) < 0 || !numa_bitmask_isbitset(allowed.get(), lead)) return {};
    std::vector<int> cpus;
    for (unsigned long offset = 0; offset < allowed->size; ++offset) {
        const int cpu = (lead + offset) % allowed->size;
        if (numa_bitmask_isbitset(allowed.get(), cpu) && numa_bitmask_isbitset(local.get(), cpu)) cpus.push_back(cpu);
    }
    if (cpus.empty()) return {};
    const size_t available = cpus.size();
    while (cpus.size() < slots) cpus.push_back(cpus[cpus.size() % available]);
    return cpus;
}

// v2 Hybrid adaptive thread pool (up to 8 threads = 7 workers + caller):
// - Adaptive thread count: 1 (BS=1 small miss) / 4 (BS=8,16) / 8 (BS=32 large miss)
// - Short-spin (~50 us, covering back-to-back L+1/L+2/L+3 within a group) + futex/cv sleep during idle windows
//   to prevent Linux CFS vruntime starvation & 5-10 ms preemptions!
// - Best-effort SCHED_FIFO priority + NUMA-local core pinning.
class GatherPool8 {
public:
    explicit GatherPool8(const int* cpus = nullptr) {
        try {
            for (int tid = 1; tid < kMaxGatherThreads; ++tid) {
                const int cpu = cpus ? cpus[tid] : -1;
                workers_[tid - 1] = std::thread([this, tid, cpu]() {
                    pthread_setname_np(pthread_self(), "kv-gather");
                    if (cpu >= 0) pin_and_boost_current_thread(cpu, false);
                    {
                        std::lock_guard<std::mutex> lk(mu_);
                        ++ready_workers_;
                    }
                    cv_.notify_all();
                    worker_loop(tid);
                });
            }
            std::unique_lock<std::mutex> lk(mu_);
            cv_.wait(lk, [&] { return ready_workers_ == kMaxGatherThreads - 1; });
        } catch (...) {
            stop_workers();
            throw;
        }
    }
    ~GatherPool8() { stop_workers(); }

private:
    void stop_workers() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_.store(true, std::memory_order_release);
            epoch_.fetch_add(1, std::memory_order_release);
        }
        cv_.notify_all();
        for (auto& t : workers_) {
            if (t.joinable()) t.join();
        }
    }
public:
    void configure_affinity(const int* cpus) {
        if (cpus[0] < 0) return;
        for (int w = 0; w < kMaxGatherThreads - 1; ++w) {
            pin_and_boost_thread(workers_[w].native_handle(), cpus[w + 1]);
        }
    }
    void run(int n_threads, const std::function<void(int)>& fn) {
        if (n_threads <= 1) {
            fn(0);
            return;
        }
        if (n_threads > kMaxGatherThreads) n_threads = kMaxGatherThreads;
        {
            // Publish under the wait mutex so a worker cannot miss a wakeup at the spin/sleep boundary.
            std::lock_guard<std::mutex> lk(mu_);
            fn_ = &fn;
            active_threads_.store(n_threads, std::memory_order_relaxed);
            done_.store(0, std::memory_order_relaxed);
            epoch_.fetch_add(1, std::memory_order_release);
        }
        cv_.notify_all();
        fn(0);  // Caller thread executes slice 0
        const int need = n_threads - 1;
        while (done_.load(std::memory_order_acquire) < need) {
            asm volatile("yield" ::: "memory");
        }
        fn_ = nullptr;
    }

private:
    void worker_loop(int tid) {
        uint64_t seen = 0;
        for (;;) {
            uint64_t cur = epoch_.load(std::memory_order_acquire);
            if (cur == seen) {
                // Short spin (~50 us) to catch back-to-back L+1 -> L+2 -> L+3 with sub-us wakeup
                auto t0 = std::chrono::steady_clock::now();
                while (cur == seen) {
                    for (int i = 0; i < 64; ++i) {
                        cur = epoch_.load(std::memory_order_acquire);
                        if (cur != seen) break;
                        asm volatile("yield" ::: "memory");
                    }
                    if (cur != seen) break;
                    if (stop_.load(std::memory_order_acquire)) return;
                    if (std::chrono::duration_cast<std::chrono::microseconds>(
                            std::chrono::steady_clock::now() - t0).count() >= 50) {
                        break;
                    }
                }
                if (cur == seen) {
                    std::unique_lock<std::mutex> lk(mu_);
                    cv_.wait(lk, [&]() {
                        return stop_.load(std::memory_order_acquire) ||
                               epoch_.load(std::memory_order_acquire) != seen;
                    });
                    cur = epoch_.load(std::memory_order_acquire);
                }
            }
            if (stop_.load(std::memory_order_acquire)) return;
            seen = cur;
            if (tid < active_threads_.load(std::memory_order_acquire)) {
                (*fn_)(tid);
                done_.fetch_add(1, std::memory_order_release);
            }
        }
    }

    std::thread workers_[kMaxGatherThreads - 1];
    int ready_workers_ = 0;
    std::atomic<uint64_t> epoch_{0};
    std::atomic<int> active_threads_{1};
    std::atomic<int> done_{0};
    std::atomic<bool> stop_{false};
    std::mutex mu_;
    std::condition_variable cv_;
    const std::function<void(int)>* fn_ = nullptr;
};

static GatherPool8& gather_pool() {
    static GatherPool8 pool;
    return pool;
}

// Dedicated multi-threaded H2D transfer pool (up to 4 threads = 3 workers + h2d_th lead)
// H2D helper CPUs follow the Gather slots within the selected NUMA node.
class H2DPool {
public:
    H2DPool() {
        for (int w = 0; w < kMaxH2DThreads - 1; ++w) {
            workers_[w] = std::thread([this, w]() { worker_loop(w + 1); });
        }
    }
    ~H2DPool() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_.store(true, std::memory_order_release);
            epoch_.fetch_add(1, std::memory_order_release);
        }
        cv_.notify_all();
        for (auto& t : workers_) {
            if (t.joinable()) t.join();
        }
    }
    void configure_affinity(const int* cpus) {
        if (cpus[0] < 0) return;
        for (int w = 0; w < kMaxH2DThreads - 1; ++w) {
            pin_and_boost_thread(workers_[w].native_handle(), cpus[w + 1]);
        }
    }
    void run(int n_threads, const std::function<void(int)>& fn) {
        if (n_threads <= 1) {
            fn(0);
            return;
        }
        if (n_threads > kMaxH2DThreads) n_threads = kMaxH2DThreads;
        fn_ = &fn;
        active_threads_.store(n_threads, std::memory_order_relaxed);
        done_.store(0, std::memory_order_relaxed);
        epoch_.fetch_add(1, std::memory_order_release);
        if (sleeping_workers_.load(std::memory_order_acquire) > 0) {
            std::lock_guard<std::mutex> lk(mu_);
            cv_.notify_all();
        }
        fn(0);
        const int need = n_threads - 1;
        while (done_.load(std::memory_order_acquire) < need) {
            asm volatile("yield" ::: "memory");
        }
        fn_ = nullptr;
    }

private:
    void worker_loop(int tid) {
        uint64_t seen = 0;
        for (;;) {
            uint64_t cur = epoch_.load(std::memory_order_acquire);
            if (cur == seen) {
                auto t0 = std::chrono::steady_clock::now();
                while (cur == seen) {
                    for (int i = 0; i < 64; ++i) {
                        cur = epoch_.load(std::memory_order_acquire);
                        if (cur != seen) break;
                        asm volatile("yield" ::: "memory");
                    }
                    if (cur != seen) break;
                    if (stop_.load(std::memory_order_acquire)) return;
                    if (std::chrono::duration_cast<std::chrono::microseconds>(
                            std::chrono::steady_clock::now() - t0).count() >= 500) {
                        break;
                    }
                }
                if (cur == seen) {
                    std::unique_lock<std::mutex> lk(mu_);
                    sleeping_workers_.fetch_add(1, std::memory_order_release);
                    cv_.wait(lk, [&]() {
                        return stop_.load(std::memory_order_acquire) ||
                               epoch_.load(std::memory_order_acquire) != seen;
                    });
                    sleeping_workers_.fetch_sub(1, std::memory_order_release);
                    cur = epoch_.load(std::memory_order_acquire);
                }
            }
            if (stop_.load(std::memory_order_acquire)) return;
            seen = cur;
            if (tid < active_threads_.load(std::memory_order_acquire)) {
                (*fn_)(tid);
                done_.fetch_add(1, std::memory_order_release);
            }
        }
    }

    std::thread workers_[kMaxH2DThreads - 1];
    std::atomic<uint64_t> epoch_{0};
    std::atomic<int> active_threads_{1};
    std::atomic<int> done_{0};
    std::atomic<int> sleeping_workers_{0};
    std::atomic<bool> stop_{false};
    std::mutex mu_;
    std::condition_variable cv_;
    const std::function<void(int)>* fn_ = nullptr;
};

static H2DPool& h2d_pool() {
    static H2DPool pool;
    return pool;
}

static int get_h2d_max_threads() {
    static int val = []() {
        const char* s = std::getenv("H2D_THREADS");
        int n = s ? std::atoi(s) : 4;
        if (n < 1) n = 1;
        if (n > kMaxH2DThreads) n = kMaxH2DThreads;
        return n;
    }();
    return val;
}

static int get_h2d_adaptive() {
    static int val = []() {
        const char* s = std::getenv("H2D_ADAPTIVE");
        return s ? std::atoi(s) : 1;  // Default ON: 2-tier adaptive (<512KB->1T, 512KB..1.5MB->2T, >=1.5MB->4T)
    }();
    return val;
}

static size_t get_h2d_min_2t_bytes() {
    static size_t val = []() {
        const char* s = std::getenv("H2D_MIN_2T_KB");
        int kb = s ? std::atoi(s) : 512;
        return size_t(kb > 0 ? kb : 512) * 1024ULL;
    }();
    return val;
}

static size_t get_h2d_min_4t_bytes() {
    static size_t val = []() {
        const char* s = std::getenv("H2D_MIN_4T_KB");
        int kb = s ? std::atoi(s) : 1536;
        return size_t(kb > 0 ? kb : 1536) * 1024ULL;
    }();
    return val;
}

static inline int select_h2d_threads(size_t packet_bytes) {
    const int max_t = get_h2d_max_threads();
    if (max_t <= 1) return 1;
    if (!get_h2d_adaptive()) {
        constexpr size_t kLegacyMinSplit = 64 * 1024;
        return packet_bytes >= kLegacyMinSplit ? max_t : 1;
    }
    if (packet_bytes < get_h2d_min_2t_bytes()) return 1;
    if (packet_bytes < get_h2d_min_4t_bytes()) return std::min(2, max_t);
    return max_t;
}

struct Row {
    int request, token, slot;
};

using Clock = std::chrono::steady_clock;

static inline void mark(uint64_t* times, int idx) {
    if (times) {
        times[idx] = std::chrono::duration_cast<std::chrono::nanoseconds>(
                         Clock::now().time_since_epoch())
                         .count();
    }
}

struct HostRange {
    mstxRangeId id;
    explicit HostRange(const char* name) : id(mstxRangeStartA(name, nullptr)) {}
    ~HostRange() {
        if (id) mstxRangeEnd(id);
    }
};

struct Plan {
    uint64_t* times = nullptr;
    int batch = 0, topk = 0, cutoff = 0, capacity = 0, page = 0;
    int q_seq = 1;
    int shared_history = 0;
    int is_bf16_dual = 0;
    int is_hisparse_1152b = 0;
    int hisparse_num_tails = 3;
    std::vector<int32_t> hisparse_host_rows;
    std::vector<int32_t> hisparse_hot_rows[4];
    int error = 0;
    uint64_t writes = 0, payload = 0, top_reads = 0, meta_writes = 0;
    uint64_t packet_bytes_total = 0;
    uint64_t scatter_spans_total = 0;
    std::vector<uint64_t> destinations, sources;
    std::vector<size_t> sizes;
    int rows = 0;
    int *top = nullptr, *slots = nullptr;
    uint8_t* packed = nullptr;
    uint8_t* packed_layers[4]{};
    uint64_t history[4]{};
    uint64_t history_rope[4]{};
    uint64_t dest[4]{};
    uint64_t staging[4]{};
    uint64_t dev_flags[4]{};
    uint64_t* host_one = nullptr;
    uint64_t* host_plan_buf = nullptr;
    GraphPacketControl* graph_packet = nullptr;
    size_t packet_capacity = 0;
    size_t fixed_dma_bytes = 0;
    aclrtEvent host_ready[3] = {};
    uint64_t dev_miss_counts = 0, dev_miss_tokens = 0, dev_miss_slots = 0;
    int* host_miss_counts = nullptr;
    std::vector<int> forward, reverse, head, protect, counts;
    std::vector<Row> misses;
    int epoch = 0;
};

struct Job {
    Plan* plan;
    uint64_t input;
    uint64_t output;
    int layer;
    int mode;  // 0 = direct (baseline), 1 = scatter packet (hal_scatter / fused_scatter_sfa)
};

extern "C" Plan* create_plan(int b, int k, int s, int c, int page,
                             int* top, int* slots, uint8_t* packed,
                             const uint64_t* history, const uint64_t* dest,
                             const uint64_t* staging) {
    auto p = std::make_unique<Plan>();
    p->batch = b;
    p->topk = k;
    p->cutoff = s;
    p->capacity = c;
    p->page = page;
    p->top = top;
    p->slots = slots;
    p->packed = packed;
    for (int l = 0; l < 4; ++l) p->packed_layers[l] = packed;
    std::copy_n(history, 4, p->history);
    std::copy_n(dest, 4, p->dest);
    if (staging) {
        std::copy_n(staging, 4, p->staging);
    }
    p->forward.assign(size_t(b) * s, -1);
    p->reverse.assign(size_t(b) * c, -1);
    p->head.assign(b, 0);
    p->protect.assign(size_t(b) * c, 0);
    p->counts.assign(b, 0);
    p->misses.resize(size_t(b) * k);
    p->destinations.resize(size_t(b) * k);
    p->sources.resize(size_t(b) * k);
    p->sizes.resize(size_t(b) * k);
    return p.release();
}

extern "C" void bind_host_timing(Plan* p, uint64_t* times) { p->times = times; }

extern "C" void bind_npu_plan_buffers(Plan* p, uint64_t dev_miss_counts, uint64_t dev_miss_tokens,
                                      uint64_t dev_miss_slots, int* host_miss_counts) {
    p->dev_miss_counts = dev_miss_counts;
    p->dev_miss_tokens = dev_miss_tokens;
    p->dev_miss_slots = dev_miss_slots;
    p->host_miss_counts = host_miss_counts;
}

extern "C" void bind_flag_and_tail(Plan* p, const uint64_t* dev_flags, const uint64_t* /*tail_hbm_base*/,
                                   const int* const* /*tail_pages*/, uint64_t* host_one) {
    if (dev_flags) std::copy_n(dev_flags, 4, p->dev_flags);
    p->host_one = host_one;
}

extern "C" void bind_mtp_shared(Plan* p, int q_seq, int shared_history) {
    p->q_seq = q_seq > 0 ? q_seq : 1;
    p->shared_history = shared_history;
}

extern "C" void bind_bf16_rope(Plan* p, const uint64_t* history_rope, const uint64_t* /*tail_hbm_rope_base*/) {
    p->is_bf16_dual = 1;
    if (history_rope) std::copy_n(history_rope, 4, p->history_rope);
}

extern "C" void bind_host_plan_buf(Plan* p, uint64_t* host_plan_buf) {
    p->host_plan_buf = host_plan_buf;
}

extern "C" int bind_graph_packet(Plan* p, GraphPacketControl* control, size_t capacity) {
    if (!p || !control || reinterpret_cast<uintptr_t>(control) % alignof(GraphPacketControl) ||
        capacity < 280 + size_t(p->batch) * p->topk * (32 + kBf16RowBytes)) return -1;
    p->graph_packet = control;
    p->packet_capacity = capacity;
    return 0;
}

extern "C" int bind_fixed_packet_dma(Plan* p, size_t bytes, size_t capacity, const aclrtEvent* events) {
    if (!p || ((bytes || events) && bytes <= 64) || bytes > capacity || p->graph_packet) return -1;
    if (events) {
        for (int i = 0; i < 3; ++i) {
            if (!events[i]) return -1;
        }
        std::copy_n(events, 3, p->host_ready);
    } else {
        std::fill_n(p->host_ready, 3, nullptr);
    }
    p->fixed_dma_bytes = bytes;
    return 0;
}

static void fetch_npu_plan_mapped(Plan& p) {
    if (p.error) return;
    HostRange range("CPU fetch NPU plan (Method B mapped)");

    p.rows = 0;
    p.writes = 0;
    p.payload = 0;
    p.top_reads = 0;
    p.meta_writes = 0;
    p.packet_bytes_total = 0;
    p.scatter_spans_total = 0;
    ++p.epoch;

    mark(p.times, 0);
    const uint64_t* buf = p.host_plan_buf;
    const uint64_t total_misses = __atomic_load_n(buf + 1, __ATOMIC_ACQUIRE);
    const auto* counts_ptr = reinterpret_cast<const uint32_t*>(buf + 2);
    const size_t entries_byte_off = 16ULL + ((size_t(p.batch) * 4ULL + 63ULL) / 64ULL) * 64ULL;
    const auto* entries = reinterpret_cast<const uint32_t*>(
        reinterpret_cast<const uint8_t*>(buf) + entries_byte_off);
    mark(p.times, 1);

    if (total_misses > size_t(p.batch) * size_t(p.topk)) {
        p.error = -106;
        return;
    }
    for (int r = 0; r < p.batch; ++r) {
        p.counts[r] = static_cast<int>(counts_ptr[r]);
    }
    p.top_reads = entries_byte_off + total_misses * 12ULL;
    mark(p.times, 2);

    for (uint64_t i = 0; i < total_misses; ++i) {
        p.misses[i] = {
            static_cast<int>(entries[i * 3 + 0]),
            static_cast<int>(entries[i * 3 + 1]),
            static_cast<int>(entries[i * 3 + 2]),
        };
    }
    p.rows = static_cast<int>(total_misses);
    mark(p.times, 3);
}

struct alignas(64) GatherRowCounter {
    std::atomic<uint64_t> rows{0};
};

// Plans can alias one pinned packet across groups and even across tails.
// Track the last SDMA reader by actual source address, on its submitting thread.
struct PacketReadEvents {
    std::map<uint8_t*, aclrtEvent> events;
    aclError acquire(uint8_t* packet, aclrtEvent& event) {
        auto found = events.find(packet);
        if (found != events.end()) {
            event = found->second;
            return aclrtSynchronizeEvent(event);
        }
        aclError rc = aclrtCreateEventWithFlag(&event, ACL_EVENT_SYNC);
        if (rc == ACL_SUCCESS) events.emplace(packet, event);
        return rc;
    }
    ~PacketReadEvents() {
        for (auto& entry : events) aclrtDestroyEvent(entry.second);
    }
};

static void load_layer_scatter_async_bf16(Plan& p, int layer, aclrtStream h2d_stream, bool publish_header_last = false,
                                          GatherPool8* fixed_pool = nullptr, GatherRowCounter* counters = nullptr,
                                          PacketReadEvents* readers = nullptr) {
    if (p.error) return;
    const auto* src_nope = reinterpret_cast<const uint8_t*>(p.history[layer]);
    const auto* src_rope = reinterpret_cast<const uint8_t*>(p.history_rope[layer]);
    uint8_t* pkt = p.packed_layers[layer] ? p.packed_layers[layer] : p.packed;
    aclrtEvent packet_read = nullptr;
    if (readers && !p.host_ready[layer - 1]) {
        p.error = readers->acquire(pkt, packet_read);
        if (p.error) return;
    }
    const char* names[] = {"CPU BF16 async L0", "CPU BF16 async L1", "CPU BF16 async L2", "CPU BF16 async L3"};
    const char* sync_names[] = {"CPU BF16 sync L0", "CPU BF16 sync L1", "CPU BF16 sync L2", "CPU BF16 sync L3"};
    const char* graph_names[] = {"CPU graph Gather L0", "CPU graph Gather L1", "CPU graph Gather L2", "CPU graph Gather L3"};
    const char** labels = publish_header_last && !h2d_stream ? sync_names : names;
    HostRange range(p.graph_packet ? graph_names[layer] : labels[layer]);

    const int stage = 4 + 3 * layer;
    const int h2d_slot = 16 + 2 * (layer - 1);
    mark(p.times, stage);

    // 1) Coalesce consecutive slots per request (capped at kMaxScatterSpanRows)
    size_t spans = 0;
    {
        int k = 0;
        while (k < p.rows) {
            int first = k;
            auto start = p.misses[k];
            const int req0 = start.request / p.q_seq;
            do {
                ++k;
            } while (k < p.rows && (k - first) < kMaxScatterSpanRows &&
                     (p.misses[k].request / p.q_seq) == req0 &&
                     p.misses[k].slot == start.slot + (k - first));
            p.destinations[spans] = size_t(req0) * p.capacity + start.slot;  // logical slot index
            p.sources[spans] = size_t(first);
            p.sizes[spans] = size_t(k - first);
            ++spans;
        }
    }

    // BF16 dual-plane async header layout:
    //   hdr[0] = spans
    //   hdr[1] = tail_qword_idx (64B-aligned tail sentinel index)
    //   hdr[2] = sig (64-bit unique header/tail sentinel)
    //   hdr[3 + s*4 + 0..3] = {src_nope_off, src_rope_off, dst_slot_idx, num_rows}
    auto* hdr = reinterpret_cast<uint64_t*>(pkt);
    const uint64_t payload_base = 24ULL + spans * 32ULL;
    uint64_t payload_off = payload_base;
    for (size_t s = 0; s < spans; ++s) {
        const size_t count = p.sizes[s];
        const size_t nope_bytes = count * kNopeBytes;
        const size_t rope_bytes = count * kRopeBytes;
        hdr[3 + s * 4 + 0] = payload_off;
        hdr[3 + s * 4 + 1] = payload_off + nope_bytes;
        hdr[3 + s * 4 + 2] = p.destinations[s];
        hdr[3 + s * 4 + 3] = count;
        payload_off += nope_bytes + rope_bytes;
    }

    // A row range may start or end inside a coalesced span. Its two KV planes
    // occupy disjoint byte ranges from the slices assigned to the other threads.
    auto gather_rows = [&](size_t begin, size_t end) {
        if (begin == end) return;
        size_t s = begin ? std::upper_bound(p.sources.begin(), p.sources.begin() + spans, begin) - p.sources.begin() - 1 : 0;
        while (begin < end) {
            const size_t offset = begin - p.sources[s];
            const size_t limit = std::min<size_t>(end, p.sources[s] + p.sizes[s]);
            uint8_t* dst_nope = pkt + hdr[3 + s * 4 + 0] + offset * kNopeBytes;
            uint8_t* dst_rope = pkt + hdr[3 + s * 4 + 1] + offset * kRopeBytes;
            for (; begin < limit; ++begin) {
                const auto& row = p.misses[begin];
                if (row.token < p.cutoff) {
                    const int req_id = row.request / p.q_seq;
                    const size_t src_row = p.shared_history ? size_t(row.token) : (size_t(req_id) * p.cutoff + row.token);
                    std::memcpy(dst_nope, src_nope + src_row * kNopeBytes, kNopeBytes);
                    std::memcpy(dst_rope, src_rope + src_row * kRopeBytes, kRopeBytes);
                }
                dst_nope += kNopeBytes;
                dst_rope += kRopeBytes;
            }
            ++s;
        }
    };

    int n_threads = 1;
    if (fixed_pool) {
        n_threads = kMaxGatherThreads;
    } else if (!publish_header_last && spans >= 32 && p.rows >= 3200) {
        n_threads = 8;
    } else if (!publish_header_last && spans >= 16 && p.rows >= 512) {
        n_threads = 4;
    }
    const size_t rows = p.rows;
    auto gather_slice = [&](int tid) {
        const size_t begin = rows * tid / n_threads;
        const size_t end = rows * (tid + 1) / n_threads;
        gather_rows(begin, end);
        if (counters) counters[tid].rows.fetch_add(end - begin, std::memory_order_relaxed);
    };
    if (n_threads > 1 && rows > 0) {
        auto& pool = fixed_pool ? *fixed_pool : gather_pool();
        pool.run(n_threads, gather_slice);
    } else if (rows > 0) {
        gather_slice(0);
    }

    // 3) Write 64B-aligned unique 64-bit signature sentinel to both hdr[2] and tail[tail_qword_idx]
    static std::atomic<uint64_t> g_pkt_seq{0};
    const uint64_t sig = 0x5A5A5A5A00000000ULL | (g_pkt_seq.fetch_add(1, std::memory_order_relaxed) + 1);
    uint64_t tail_byte_off = ((payload_off + 63ULL) / 64ULL) * 64ULL;
    if (tail_byte_off < 64ULL) tail_byte_off = 64ULL;
    const uint64_t tail_qword_idx = tail_byte_off / 8ULL;
    hdr[0] = spans;
    hdr[1] = tail_qword_idx;
    hdr[2] = sig;
    hdr[tail_qword_idx] = sig;

    const size_t packet_bytes = static_cast<size_t>((tail_qword_idx + 1ULL) * 8ULL);
    ++p.writes;
    p.payload += size_t(p.rows) * kBf16RowBytes;
    p.packet_bytes_total += packet_bytes;
    p.scatter_spans_total += spans;

    // Publish the header last. A tail sentinel in the same DMA as the payload
    // can become visible to a polling AIV while intermediate cache lines are
    // still in flight. FIFO order between the two DMAs provides the fence.
    mark(p.times, stage + 1);
    mark(p.times, h2d_slot);
    if (p.fixed_dma_bytes && packet_bytes > p.fixed_dma_bytes) {
        p.error = -107;
        return;
    }
    if (p.host_ready[layer - 1]) {
        // The next group cannot publish a plan until all three scatters consume this group.
        // Publish CPU stores before notifying the graph on the independent notification stream.
        std::atomic_thread_fence(std::memory_order_release);
        p.error = aclrtRecordEvent(p.host_ready[layer - 1], h2d_stream);
        mark(p.times, stage + 2);
        mark(p.times, h2d_slot + 1);
        return;
    }
    if (p.graph_packet) {
        if (packet_bytes > p.packet_capacity) {
            p.error = -107;
            return;
        }
        const uint64_t seq = __atomic_load_n(p.host_plan_buf, __ATOMIC_ACQUIRE);
        p.graph_packet->bytes[layer - 1] = packet_bytes;
        __atomic_store_n(&p.graph_packet->ready[layer - 1], seq, __ATOMIC_RELEASE);
        mark(p.times, stage + 2);
        mark(p.times, h2d_slot + 1);
        return;
    }
    auto* staging = reinterpret_cast<uint8_t*>(p.staging[layer]);
    constexpr size_t header_line = 64;
    const size_t offset = publish_header_last ? header_line : 0;
    auto copy_part = [&](size_t begin, size_t length) -> int {
        if (publish_header_last && !h2d_stream) {
            uint64_t dst = reinterpret_cast<uint64_t>(staging + begin);
            uint64_t src = reinterpret_cast<uint64_t>(pkt + begin);
            return halMemcpyBatch(&dst, &src, &length, 1);
        }
        return aclrtMemcpyAsync(staging + begin, length, pkt + begin, length,
                                ACL_MEMCPY_HOST_TO_DEVICE, h2d_stream);
    };
    const size_t transfer_bytes = p.fixed_dma_bytes ? p.fixed_dma_bytes : packet_bytes;
    int rc = copy_part(offset, transfer_bytes - offset);
    if (publish_header_last && rc == 0) rc = copy_part(0, header_line);
    if (packet_read && rc == ACL_SUCCESS) rc = aclrtRecordEvent(packet_read, h2d_stream);
    if (rc != 0) {
        p.error = rc;
        return;
    }
    mark(p.times, stage + 2);
    mark(p.times, h2d_slot + 1);
}

extern "C" void bind_packed_layers(Plan* p, const uint64_t* packed_ptrs) {
    if (!packed_ptrs) return;
    for (int l = 0; l < 4; ++l) {
        if (packed_ptrs[l]) {
            p->packed_layers[l] = reinterpret_cast<uint8_t*>(packed_ptrs[l]);
        }
    }
}

extern "C" void bind_hisparse_1152b(Plan* p, int num_tails, const uint64_t* host_cache_ptrs) {
    if (!p || num_tails < 1 || num_tails > 3 || !host_cache_ptrs) return;
    p->is_hisparse_1152b = 1;
    p->is_bf16_dual = 1;
    p->hisparse_num_tails = num_tails;
    std::copy_n(host_cache_ptrs, 4, p->history);
    const size_t cap = size_t(p->batch) * size_t(p->topk);
    p->hisparse_host_rows.resize(cap);
    for (int l = 1; l <= num_tails; ++l) p->hisparse_hot_rows[l].resize(cap);
}

static void fetch_hisparse_plan_mapped(Plan& p) {
    HostRange range("CPU fetch HiSparse 0.34 plan (mapped)");
    mark(p.times, 0);
    const uint64_t total_raw = __atomic_load_n(p.host_plan_buf + 1, __ATOMIC_ACQUIRE);
    const uint64_t nt_raw = __atomic_load_n(p.host_plan_buf + 2, __ATOMIC_ACQUIRE);
    const int num_tails = (nt_raw >= 1 && nt_raw <= 3) ? int(nt_raw) : p.hisparse_num_tails;
    const size_t max_rows = p.hisparse_host_rows.size();
    const size_t total = std::min<size_t>(static_cast<size_t>(total_raw), max_rows);
    const auto* entries = reinterpret_cast<const uint32_t*>(
        reinterpret_cast<const uint8_t*>(p.host_plan_buf) + 64);
    const size_t rec_words = 1ULL + size_t(num_tails);
    mark(p.times, 1);
    mark(p.times, 2);
    size_t valid = 0;
    for (size_t i = 0; i < total; ++i) {
        const int32_t hr = static_cast<int32_t>(entries[i * rec_words + 0]);
        if (hr < 0) continue;
        p.hisparse_host_rows[valid] = hr;
        for (int l = 1; l <= num_tails; ++l) {
            p.hisparse_hot_rows[l][valid] = static_cast<int32_t>(entries[i * rec_words + size_t(l)]);
        }
        ++valid;
    }
    p.rows = static_cast<int>(valid);
    mark(p.times, 3);
}

static void load_layer_scatter_hisparse_1152b(
    Plan& p,
    int layer,
    aclrtStream h2d_stream,
    GatherPool8* fixed_pool,
    GatherRowCounter* counters,
    PacketReadEvents* readers)
{
    if (layer < 1 || layer > p.hisparse_num_tails || p.error || !h2d_stream) return;
    const auto* src_base = reinterpret_cast<const uint8_t*>(p.history[layer]);
    uint8_t* pkt = p.packed_layers[layer] ? p.packed_layers[layer] : p.packed;
    aclrtEvent packet_read = nullptr;
    if (readers) {
        p.error = readers->acquire(pkt, packet_read);
        if (p.error) return;
    }
    const char* names[] = {"CPU HiSparse L0", "CPU HiSparse async L1", "CPU HiSparse async L2", "CPU HiSparse async L3"};
    HostRange range(names[layer]);

    const int stage = 4 + 3 * layer;
    const int h2d_slot = 16 + 2 * (layer - 1);
    mark(p.times, stage);

    const size_t rows = size_t(p.rows);
    auto* hdr = reinterpret_cast<uint64_t*>(pkt);
    auto* dst_rows_out = reinterpret_cast<int32_t*>(pkt + 64);
    const uint64_t rows_byte_off = 64ULL + ((rows * sizeof(int32_t) + 63ULL) / 64ULL) * 64ULL;
    uint8_t* payload_out = pkt + rows_byte_off;
    const int32_t* host_rows = p.hisparse_host_rows.data();
    const int32_t* hot_rows = p.hisparse_hot_rows[layer].data();

    int n_threads = fixed_pool ? kMaxGatherThreads : (rows >= 512 ? 8 : 1);
    auto gather_slice = [&](int tid) {
        const size_t begin = rows * size_t(tid) / size_t(n_threads);
        const size_t end = rows * size_t(tid + 1) / size_t(n_threads);
        for (size_t i = begin; i < end; ++i) {
            dst_rows_out[i] = hot_rows[i];
            std::memcpy(payload_out + i * kBf16RowBytes, src_base + size_t(host_rows[i]) * kBf16RowBytes, kBf16RowBytes);
        }
        if (counters) counters[tid].rows.fetch_add(end - begin, std::memory_order_relaxed);
    };
    if (n_threads > 1 && rows > 0) {
        auto& pool = fixed_pool ? *fixed_pool : gather_pool();
        pool.run(n_threads, gather_slice);
    } else if (rows > 0) {
        gather_slice(0);
    }

    static std::atomic<uint64_t> g_hs_seq{0};
    const uint64_t sig = 0x5A5A5B5B00000000ULL | (g_hs_seq.fetch_add(1, std::memory_order_relaxed) + 1);
    const uint64_t payload_end = rows_byte_off + rows * kBf16RowBytes;
    uint64_t tail_byte_off = ((payload_end + 63ULL) / 64ULL) * 64ULL;
    if (tail_byte_off < 64ULL) tail_byte_off = 64ULL;
    const uint64_t tail_qword_idx = tail_byte_off / 8ULL;

    hdr[0] = rows;
    hdr[1] = tail_qword_idx;
    hdr[2] = sig;
    hdr[3] = rows_byte_off;
    hdr[tail_qword_idx] = sig;

    const size_t packet_bytes = static_cast<size_t>((tail_qword_idx + 1ULL) * 8ULL);
    ++p.writes;
    p.payload += rows * kBf16RowBytes;
    p.packet_bytes_total += packet_bytes;
    p.scatter_spans_total += rows;

    mark(p.times, stage + 1);
    mark(p.times, h2d_slot);
    auto* staging = reinterpret_cast<uint8_t*>(p.staging[layer]);
    constexpr size_t header_line = 64;
    // Two-stage host dynamic UBDMA: body first, then 64B header with sig (FIFO fence).
    int rc = aclrtMemcpyAsync(staging + header_line, packet_bytes - header_line,
                              pkt + header_line, packet_bytes - header_line,
                              ACL_MEMCPY_HOST_TO_DEVICE, h2d_stream);
    if (rc == ACL_SUCCESS) {
        rc = aclrtMemcpyAsync(staging, header_line, pkt, header_line,
                              ACL_MEMCPY_HOST_TO_DEVICE, h2d_stream);
    }
    if (packet_read && rc == ACL_SUCCESS) rc = aclrtRecordEvent(packet_read, h2d_stream);
    if (rc != ACL_SUCCESS) {
        p.error = rc;
        return;
    }
    mark(p.times, stage + 2);
    mark(p.times, h2d_slot + 1);
}

extern "C" void fetch_npu_plan(void* arg) {
    auto& j = *static_cast<Job*>(arg);
    if (!j.plan) return;
    Plan& p = *j.plan;
    if (p.error) return;
    HostRange range("CPU fetch NPU plan");

    p.rows = 0;
    p.writes = 0;
    p.payload = 0;
    p.top_reads = 0;
    p.meta_writes = 0;
    p.packet_bytes_total = 0;
    p.scatter_spans_total = 0;
    ++p.epoch;

    mark(p.times, 0);
    const size_t cnt_bytes = size_t(p.batch) * sizeof(int);
    const size_t buf_bytes = size_t(p.batch) * p.topk * sizeof(int);
    // Method A: merge 3 sequential D2H drvMemcpy calls (cnt + miss_tokens + miss_slots) into 1 halMemcpyBatch(count=3)
    uint64_t dsts[3] = {
        reinterpret_cast<uint64_t>(p.host_miss_counts),
        reinterpret_cast<uint64_t>(p.top),
        reinterpret_cast<uint64_t>(p.slots),
    };
    uint64_t srcs[3] = {
        p.dev_miss_counts,
        p.dev_miss_tokens,
        p.dev_miss_slots,
    };
    size_t sizes[3] = {cnt_bytes, buf_bytes, buf_bytes};
    int rc = halMemcpyBatch(dsts, srcs, sizes, 3);
    if (rc) {
        p.error = rc;
        return;
    }
    mark(p.times, 1);

    int total_misses = 0;
    for (int r = 0; r < p.batch; ++r) {
        int m = p.host_miss_counts[r];
        p.counts[r] = m;
        if (m < 0 || m > p.topk) {
            p.error = -105;
            return;
        }
        total_misses += m;
    }
    p.top_reads = cnt_bytes + 2 * buf_bytes;
    mark(p.times, 2);

    for (int r = 0; r < p.batch; ++r) {
        int m = p.counts[r];
        const int* m_tok = p.top + size_t(r) * p.topk;
        const int* m_slot = p.slots + size_t(r) * p.topk;
        for (int i = 0; i < m; ++i) {
            p.misses[p.rows++] = {r, m_tok[i], m_slot[i]};
        }
    }
    mark(p.times, 3);
}

extern "C" void build_plan(void* arg) {
    auto& j = *static_cast<Job*>(arg);
    if (!j.plan) return;
    Plan& p = *j.plan;
    if (p.error) return;
    HostRange range("CPU cache plan");

    const size_t bytes = size_t(p.batch) * p.topk * sizeof(int);
    p.rows = 0;
    p.writes = 0;
    p.payload = 0;
    p.top_reads = 0;
    p.meta_writes = 0;
    p.packet_bytes_total = 0;
    p.scatter_spans_total = 0;
    ++p.epoch;

    mark(p.times, 0);
    int rc = drvMemcpy(reinterpret_cast<uint64_t>(p.top), bytes, j.input, bytes);
    if (rc) {
        p.error = rc;
        return;
    }
    mark(p.times, 1);
    p.top_reads = bytes;

    for (int r = 0; r < p.batch; ++r) {
        auto* forward = p.forward.data() + size_t(r) * p.cutoff;
        auto* reverse = p.reverse.data() + size_t(r) * p.capacity;
        auto* protect = p.protect.data() + size_t(r) * p.capacity;
        const auto* ids = p.top + size_t(r) * p.topk;
        for (int k = 0; k < p.topk; ++k) {
            int t = ids[k];
            if (t >= 0 && t < p.cutoff && forward[t] >= 0) {
                protect[forward[t]] = p.epoch;
            }
        }
        int start = p.rows;
        for (int k = 0; k < p.topk; ++k) {
            int t = ids[k];
            int slot = -1;
            if (t >= p.cutoff) {
                if (t / p.page != p.cutoff / p.page) {
                    p.error = -101;
                    return;
                }
                slot = p.capacity + t % p.page;
            } else if (t >= 0) {
                slot = forward[t];
                if (slot < 0) {
                    int& head = p.head[r];
                    while (protect[head] == p.epoch) head = (head + 1) % p.capacity;
                    slot = head;
                    head = (head + 1) % p.capacity;
                    if (reverse[slot] >= 0) forward[reverse[slot]] = -1;
                    forward[t] = slot;
                    reverse[slot] = t;
                    protect[slot] = p.epoch;
                    p.misses[p.rows++] = {r, t, slot};
                }
            } else if (t != -1) {
                p.error = -102;
                return;
            }
            p.slots[size_t(r) * p.topk + k] = slot;
        }
        p.counts[r] = p.rows - start;
    }

    mark(p.times, 2);
    rc = drvMemcpy(j.output, bytes, reinterpret_cast<uint64_t>(p.slots), bytes);
    if (rc) {
        p.error = rc;
        return;
    }
    p.meta_writes = bytes;
    mark(p.times, 3);
}

extern "C" void load_layer_direct(void* arg) {
    auto& j = *static_cast<Job*>(arg);
    if (!j.plan) return;
    Plan& p = *j.plan;
    if (p.error) return;
    const auto* src = reinterpret_cast<const uint8_t*>(p.history[j.layer]);
    const char* names[] = {"CPU KV direct L0", "CPU KV direct L1", "CPU KV direct L2", "CPU KV direct L3"};
    HostRange range(names[j.layer]);

    int stage = 4 + 3 * j.layer;
    mark(p.times, stage);

    if (p.is_bf16_dual) {
        // BF16 dual-plane path: 1152 B/token = 1024 B nope + 128 B rope
        const auto* src_rope = reinterpret_cast<const uint8_t*>(p.history_rope[j.layer]);
        size_t spans = 0;
        {
            int k = 0;
            while (k < p.rows) {
                int first = k;
                auto start = p.misses[k];
                const int req0 = start.request / p.q_seq;
                do {
                    ++k;
                } while (k < p.rows && (k - first) < kMaxScatterSpanRows &&
                         (p.misses[k].request / p.q_seq) == req0 &&
                         p.misses[k].slot == start.slot + (k - first));
                p.destinations[spans] = size_t(req0) * p.capacity + start.slot;  // logical slot index
                p.sources[spans] = size_t(first);
                p.sizes[spans] = size_t(k - first);
                ++spans;
            }
        }

        auto* hdr = reinterpret_cast<uint64_t*>(p.packed);
        hdr[0] = spans;
        // 4 x uint64_t per span: [src_nope_off, src_rope_off, dst_slot_idx, num_rows]
        const uint64_t payload_base = 8ULL + spans * 32ULL;
        uint64_t payload_off = payload_base;
        for (size_t s = 0; s < spans; ++s) {
            const size_t count = p.sizes[s];
            const size_t nope_bytes = count * kNopeBytes;
            const size_t rope_bytes = count * kRopeBytes;
            hdr[1 + s * 4 + 0] = payload_off;
            hdr[1 + s * 4 + 1] = payload_off + nope_bytes;
            hdr[1 + s * 4 + 2] = p.destinations[s];
            hdr[1 + s * 4 + 3] = count;
            payload_off += nope_bytes + rope_bytes;
        }

        auto gather_bf16_range = [&](size_t s_begin, size_t s_end) {
            for (size_t s = s_begin; s < s_end; ++s) {
                const size_t first = p.sources[s];
                const size_t count = p.sizes[s];
                uint8_t* dst_nope = p.packed + hdr[1 + s * 4 + 0];
                uint8_t* dst_rope = p.packed + hdr[1 + s * 4 + 1];
                for (size_t i = 0; i < count; ++i) {
                    const auto& row = p.misses[first + i];
                    const int tok = (row.token < p.cutoff) ? row.token : (p.cutoff - 1);
                    const int req_id = row.request / p.q_seq;
                    const size_t src_row = p.shared_history ? size_t(tok) : (size_t(req_id) * p.cutoff + tok);
                    std::memcpy(dst_nope, src + src_row * kNopeBytes, kNopeBytes);
                    std::memcpy(dst_rope, src_rope + src_row * kRopeBytes, kRopeBytes);
                    dst_nope += kNopeBytes;
                    dst_rope += kRopeBytes;
                }
            }
        };

        int n_threads = 1;
        if (spans >= 32 && p.rows >= 3200) {
            n_threads = 8;
        } else if (spans >= 16 && p.rows >= 512) {
            n_threads = 4;
        }
        if (n_threads > 1) {
            gather_pool().run(n_threads, [&](int tid) {
                const size_t s_begin = (spans * size_t(tid)) / size_t(n_threads);
                const size_t s_end = (spans * size_t(tid + 1)) / size_t(n_threads);
                gather_bf16_range(s_begin, s_end);
            });
        } else {
            gather_bf16_range(0, spans);
        }

        // Tail D2H removed by design (all tokens served from Host DDR history)

        const size_t packet_bytes = static_cast<size_t>(payload_off);
        ++p.writes;
        p.payload += size_t(p.rows) * kBf16RowBytes;
        p.packet_bytes_total += packet_bytes;
        p.scatter_spans_total += spans;

        mark(p.times, stage + 1);
        uint64_t dst_addr = p.staging[j.layer];
        uint64_t src_addr = reinterpret_cast<uint64_t>(p.packed);
        size_t sz = packet_bytes;
        int rc = halMemcpyBatch(&dst_addr, &src_addr, &sz, 1);
        if (rc) {
            p.error = rc;
            return;
        }
        if (p.dev_flags[j.layer] && p.host_one) {
            rc = drvMemcpy(p.dev_flags[j.layer], sizeof(uint64_t),
                           reinterpret_cast<uint64_t>(p.host_one), sizeof(uint64_t));
            if (rc) {
                p.error = rc;
                return;
            }
        }
        mark(p.times, stage + 2);
        return;
    }

    size_t runs = 0;
    int k = 0;
    while (k < p.rows) {
        int first = k;
        auto start = p.misses[k];
        do {
            auto row = p.misses[k];
            std::memcpy(p.packed + size_t(k) * kRowBytes,
                        src + (size_t(row.request) * p.cutoff + row.token) * kRowBytes,
                        kRowBytes);
            ++k;
        } while (k < p.rows && p.misses[k].request == start.request &&
                 p.misses[k].slot == start.slot + (k - first));
        size_t n = size_t(k - first) * kRowBytes;
        uint64_t dst = p.dest[j.layer] + (size_t(start.request) * p.capacity + start.slot) * kRowBytes;
        p.destinations[runs] = dst;
        p.sources[runs] = reinterpret_cast<uint64_t>(p.packed) + size_t(first) * kRowBytes;
        p.sizes[runs++] = n;
        ++p.writes;
        p.payload += n;
    }

    mark(p.times, stage + 1);
    for (size_t offset = 0; offset < runs; offset += 4096) {
        size_t count = std::min<size_t>(runs - offset, 4096);
        int rc = halMemcpyBatch(p.destinations.data() + offset,
                                p.sources.data() + offset,
                                p.sizes.data() + offset, count);
        if (rc) {
            p.error = rc;
            return;
        }
    }
    mark(p.times, stage + 2);
}

extern "C" void load_layer_scatter(void* arg) {
    auto& j = *static_cast<Job*>(arg);
    if (!j.plan) return;
    Plan& p = *j.plan;
    if (p.error) return;
    const auto* src = reinterpret_cast<const uint8_t*>(p.history[j.layer]);
    const char* names[] = {"CPU KV packet L0", "CPU KV packet L1", "CPU KV packet L2", "CPU KV packet L3"};
    HostRange range(names[j.layer]);

    int stage = 4 + 3 * j.layer;
    mark(p.times, stage);

    if (p.is_bf16_dual) {
        // BF16 dual-plane path: 1152 B/token = 1024 B nope + 128 B rope
        const auto* src_rope = reinterpret_cast<const uint8_t*>(p.history_rope[j.layer]);
        size_t spans = 0;
        {
            int k = 0;
            while (k < p.rows) {
                int first = k;
                auto start = p.misses[k];
                const int req0 = start.request / p.q_seq;
                do {
                    ++k;
                } while (k < p.rows && (k - first) < kMaxScatterSpanRows &&
                         (p.misses[k].request / p.q_seq) == req0 &&
                         p.misses[k].slot == start.slot + (k - first));
                p.destinations[spans] = size_t(req0) * p.capacity + start.slot;  // logical slot index
                p.sources[spans] = size_t(first);
                p.sizes[spans] = size_t(k - first);
                ++spans;
            }
        }

        auto* hdr = reinterpret_cast<uint64_t*>(p.packed);
        hdr[0] = spans;
        // 4 x uint64_t per span: [src_nope_off, src_rope_off, dst_slot_idx, num_rows]
        const uint64_t payload_base = 8ULL + spans * 32ULL;
        uint64_t payload_off = payload_base;
        for (size_t s = 0; s < spans; ++s) {
            const size_t count = p.sizes[s];
            const size_t nope_bytes = count * kNopeBytes;
            const size_t rope_bytes = count * kRopeBytes;
            hdr[1 + s * 4 + 0] = payload_off;
            hdr[1 + s * 4 + 1] = payload_off + nope_bytes;
            hdr[1 + s * 4 + 2] = p.destinations[s];
            hdr[1 + s * 4 + 3] = count;
            payload_off += nope_bytes + rope_bytes;
        }

        auto gather_bf16_range = [&](size_t s_begin, size_t s_end) {
            for (size_t s = s_begin; s < s_end; ++s) {
                const size_t first = p.sources[s];
                const size_t count = p.sizes[s];
                uint8_t* dst_nope = p.packed + hdr[1 + s * 4 + 0];
                uint8_t* dst_rope = p.packed + hdr[1 + s * 4 + 1];
                for (size_t i = 0; i < count; ++i) {
                    const auto& row = p.misses[first + i];
                    const int tok = (row.token < p.cutoff) ? row.token : (p.cutoff - 1);
                    const int req_id = row.request / p.q_seq;
                    const size_t src_row = p.shared_history ? size_t(tok) : (size_t(req_id) * p.cutoff + tok);
                    std::memcpy(dst_nope, src + src_row * kNopeBytes, kNopeBytes);
                    std::memcpy(dst_rope, src_rope + src_row * kRopeBytes, kRopeBytes);
                    dst_nope += kNopeBytes;
                    dst_rope += kRopeBytes;
                }
            }
        };

        int n_threads = 1;
        if (spans >= 32 && p.rows >= 3200) {
            n_threads = 8;
        } else if (spans >= 16 && p.rows >= 512) {
            n_threads = 4;
        }
        if (n_threads > 1) {
            gather_pool().run(n_threads, [&](int tid) {
                const size_t s_begin = (spans * size_t(tid)) / size_t(n_threads);
                const size_t s_end = (spans * size_t(tid + 1)) / size_t(n_threads);
                gather_bf16_range(s_begin, s_end);
            });
        } else {
            gather_bf16_range(0, spans);
        }

        // Tail D2H removed by design (all tokens served from Host DDR history)

        const size_t packet_bytes = static_cast<size_t>(payload_off);
        ++p.writes;
        p.payload += size_t(p.rows) * kBf16RowBytes;
        p.packet_bytes_total += packet_bytes;
        p.scatter_spans_total += spans;

        mark(p.times, stage + 1);
        uint64_t dst_addr = p.staging[j.layer];
        uint64_t src_addr = reinterpret_cast<uint64_t>(p.packed);
        size_t sz = packet_bytes;
        int rc = halMemcpyBatch(&dst_addr, &src_addr, &sz, 1);
        if (rc) {
            p.error = rc;
            return;
        }
        if (p.dev_flags[j.layer] && p.host_one) {
            rc = drvMemcpy(p.dev_flags[j.layer], sizeof(uint64_t),
                           reinterpret_cast<uint64_t>(p.host_one), sizeof(uint64_t));
            if (rc) {
                p.error = rc;
                return;
            }
        }
        mark(p.times, stage + 2);
        return;
    }

    // First pass over misses: coalesce consecutive slots per request (capped at kMaxScatterSpanRows)
    size_t spans = 0;
    {
        int k = 0;
        while (k < p.rows) {
            int first = k;
            auto start = p.misses[k];
            const int req0 = start.request / p.q_seq;
            do {
                ++k;
            } while (k < p.rows && (k - first) < kMaxScatterSpanRows &&
                     (p.misses[k].request / p.q_seq) == req0 &&
                     p.misses[k].slot == start.slot + (k - first));
            p.destinations[spans] = (size_t(req0) * p.capacity + start.slot) * kRowBytes;
            p.sources[spans] = size_t(first);
            p.sizes[spans] = size_t(k - first);
            ++spans;
        }
    }

    auto* hdr = reinterpret_cast<uint64_t*>(p.packed);
    hdr[0] = spans;
    const uint64_t payload_base = 8 + spans * 24;
    uint64_t payload_off = payload_base;

    // 1) Pre-fill all span headers (pure integer arithmetic, < 3 us)
    for (size_t s = 0; s < spans; ++s) {
        const size_t count = p.sizes[s];
        const size_t span_bytes = count * kRowBytes;
        hdr[1 + s * 3 + 0] = payload_off;
        hdr[1 + s * 3 + 1] = p.destinations[s];
        hdr[1 + s * 3 + 2] = span_bytes;
        payload_off += span_bytes;
    }

    // 2) Parallel 4-thread CPU Gather for all Host DDR history tokens (row.token < p.cutoff)
    auto gather_range = [&](size_t s_begin, size_t s_end) {
        for (size_t s = s_begin; s < s_end; ++s) {
            const size_t first = p.sources[s];
            const size_t count = p.sizes[s];
            uint8_t* dst_ptr = p.packed + hdr[1 + s * 3 + 0];
            for (size_t i = 0; i < count; ++i) {
                const auto& row = p.misses[first + i];
                if (row.token < p.cutoff) {
                    const int req_id = row.request / p.q_seq;
                    const size_t src_row = p.shared_history ? size_t(row.token) : (size_t(req_id) * p.cutoff + row.token);
                    std::memcpy(dst_ptr, src + src_row * kRowBytes, kRowBytes);
                }
                dst_ptr += kRowBytes;
            }
        }
    };

    // Adaptive thread count: BS=1 (<512 rows) -> 1T (zero thread sync), BS=8/16 -> 4T, BS=32 (>=3200 rows) -> 8T
    int n_threads = 1;
    if (spans >= 32 && p.rows >= 3200) {
        n_threads = 8;
    } else if (spans >= 16 && p.rows >= 512) {
        n_threads = 4;
    }
    if (n_threads > 1) {
        gather_pool().run(n_threads, [&](int tid) {
            const size_t s_begin = (spans * size_t(tid)) / size_t(n_threads);
            const size_t s_end = (spans * size_t(tid + 1)) / size_t(n_threads);
            gather_range(s_begin, s_end);
        });
    } else {
        gather_range(0, spans);
    }

    // Tail D2H removed by design

    const size_t packet_bytes = static_cast<size_t>(payload_off);
    ++p.writes;
    p.payload += size_t(p.rows) * kRowBytes;
    p.packet_bytes_total += packet_bytes;
    p.scatter_spans_total += spans;

    mark(p.times, stage + 1);
    uint64_t dst_addr = p.staging[j.layer];
    uint64_t src_addr = reinterpret_cast<uint64_t>(p.packed);
    size_t sz = packet_bytes;
    int rc = halMemcpyBatch(&dst_addr, &src_addr, &sz, 1);
    if (rc) {
        p.error = rc;
        return;
    }
    // If HBM completion flag is bound, write 1 after HAL transfer completes to release NPU scatter/fused kernel.
    if (p.dev_flags[j.layer] && p.host_one) {
        rc = drvMemcpy(p.dev_flags[j.layer], sizeof(uint64_t),
                       reinterpret_cast<uint64_t>(p.host_one), sizeof(uint64_t));
        if (rc) {
            p.error = rc;
            return;
        }
    }
    mark(p.times, stage + 2);
}

extern "C" int snapshot(Plan* p, int* counts, uint64_t* stats) {
    std::copy(p->counts.begin(), p->counts.end(), counts);
    stats[0] = p->writes;
    stats[1] = p->payload;
    stats[2] = p->top_reads;
    stats[3] = p->meta_writes;
    stats[4] = p->packet_bytes_total;
    stats[5] = p->scatter_spans_total;
    return p->error;
}

extern "C" void destroy_plan(Plan* p) { delete p; }

namespace {

static size_t build_bf16_spans(Plan& p) {
    size_t spans = 0;
    int k = 0;
    while (k < p.rows) {
        int first = k;
        auto start = p.misses[k];
        const int req0 = start.request / p.q_seq;
        do {
            ++k;
        } while (k < p.rows && (k - first) < kMaxScatterSpanRows &&
                 (p.misses[k].request / p.q_seq) == req0 &&
                 p.misses[k].slot == start.slot + (k - first));
        p.destinations[spans] = size_t(req0) * p.capacity + start.slot;  // logical slot index
        p.sources[spans] = size_t(first);
        p.sizes[spans] = size_t(k - first);
        ++spans;
    }
    return spans;
}

static size_t gather_layer_bf16(Plan& p, int layer, size_t spans) {
    const char* names[] = {"CPU Gather L0", "CPU Gather L1", "CPU Gather L2", "CPU Gather L3"};
    HostRange range(names[layer]);
    const int stage = 4 + 3 * layer;
    mark(p.times, stage);

    uint8_t* dst_buf = p.packed_layers[layer] ? p.packed_layers[layer] : p.packed;
    const auto* src = reinterpret_cast<const uint8_t*>(p.history[layer]);
    const auto* src_rope = reinterpret_cast<const uint8_t*>(p.history_rope[layer]);

    auto* hdr = reinterpret_cast<uint64_t*>(dst_buf);
    hdr[0] = spans;
    const uint64_t payload_base = 8ULL + spans * 32ULL;
    uint64_t payload_off = payload_base;
    for (size_t s = 0; s < spans; ++s) {
        const size_t count = p.sizes[s];
        const size_t nope_bytes = count * kNopeBytes;
        const size_t rope_bytes = count * kRopeBytes;
        hdr[1 + s * 4 + 0] = payload_off;
        hdr[1 + s * 4 + 1] = payload_off + nope_bytes;
        hdr[1 + s * 4 + 2] = p.destinations[s];
        hdr[1 + s * 4 + 3] = count;
        payload_off += nope_bytes + rope_bytes;
    }

    auto gather_bf16_range = [&](size_t s_begin, size_t s_end) {
        for (size_t s = s_begin; s < s_end; ++s) {
            const size_t first = p.sources[s];
            const size_t count = p.sizes[s];
            uint8_t* dst_nope = dst_buf + hdr[1 + s * 4 + 0];
            uint8_t* dst_rope = dst_buf + hdr[1 + s * 4 + 1];
            for (size_t i = 0; i < count; ++i) {
                const auto& row = p.misses[first + i];
                const int tok = std::clamp(row.token, 0, p.cutoff - 1);
                const int req_id = row.request / p.q_seq;
                const size_t src_row = p.shared_history ? size_t(tok) : (size_t(req_id) * p.cutoff + tok);
                std::memcpy(dst_nope, src + src_row * kNopeBytes, kNopeBytes);
                std::memcpy(dst_rope, src_rope + src_row * kRopeBytes, kRopeBytes);
                dst_nope += kNopeBytes;
                dst_rope += kRopeBytes;
            }
        }
    };

    int n_threads = 1;
    if (spans >= 32 && p.rows >= 3200) {
        n_threads = 8;
    } else if (spans >= 16 && p.rows >= 512) {
        n_threads = 4;
    }
    if (n_threads > 1) {
        gather_pool().run(n_threads, [&](int tid) {
            const size_t s_begin = (spans * size_t(tid)) / size_t(n_threads);
            const size_t s_end = (spans * size_t(tid + 1)) / size_t(n_threads);
            gather_bf16_range(s_begin, s_end);
        });
    } else {
        gather_bf16_range(0, spans);
    }

    mark(p.times, stage + 1);
    return static_cast<size_t>(payload_off);
}

static void h2d_layer_bf16(Plan& p, int layer, size_t packet_bytes, size_t spans) {
    const char* names[] = {"CPU H2D L0", "CPU H2D L1", "CPU H2D L2", "CPU H2D L3"};
    HostRange range(names[layer]);
    const int h2d_slot = 16 + 2 * (layer - 1);
    mark(p.times, h2d_slot);

    if (!p.error) {
        uint8_t* src_buf = p.packed_layers[layer] ? p.packed_layers[layer] : p.packed;
        const uint64_t dst_base = p.staging[layer];
        const uint64_t src_base = reinterpret_cast<uint64_t>(src_buf);
        const int n_h2d = select_h2d_threads(packet_bytes);

        int rc = 0;
        if (n_h2d == 1) {
            uint64_t dst_addr = dst_base;
            uint64_t src_addr = src_base;
            size_t sz = packet_bytes;
            rc = halMemcpyBatch(&dst_addr, &src_addr, &sz, 1);
        } else {
            // Split [0, packet_bytes) into n_h2d contiguous 4KB-aligned chunks and issue concurrent halMemcpyBatch
            constexpr size_t kAlign = 4096;
            size_t offsets[kMaxH2DThreads + 1];
            offsets[0] = 0;
            offsets[n_h2d] = packet_bytes;
            for (int t = 1; t < n_h2d; ++t) {
                size_t raw_off = (packet_bytes * size_t(t)) / size_t(n_h2d);
                size_t aligned = (raw_off / kAlign) * kAlign;
                if (aligned <= offsets[t - 1]) aligned = offsets[t - 1];
                if (aligned > packet_bytes) aligned = packet_bytes;
                offsets[t] = aligned;
            }
            std::atomic<int> first_err{0};
            h2d_pool().run(n_h2d, [&](int tid) {
                const size_t off = offsets[tid];
                const size_t end = offsets[tid + 1];
                if (end <= off) return;
                uint64_t c_dst = dst_base + off;
                uint64_t c_src = src_base + off;
                size_t c_sz = end - off;
                int lrc = halMemcpyBatch(&c_dst, &c_src, &c_sz, 1);
                if (lrc) {
                    int expected = 0;
                    first_err.compare_exchange_strong(expected, lrc, std::memory_order_relaxed);
                }
            });
            rc = first_err.load(std::memory_order_relaxed);
        }

        if (rc) {
            p.error = rc;
        } else if (p.dev_flags[layer] && p.host_one) {
            rc = drvMemcpy(p.dev_flags[layer], sizeof(uint64_t),
                           reinterpret_cast<uint64_t>(p.host_one), sizeof(uint64_t));
            if (rc) {
                p.error = rc;
            }
        }
    }
    ++p.writes;
    p.payload += size_t(p.rows) * kBf16RowBytes;
    p.packet_bytes_total += packet_bytes;
    p.scatter_spans_total += spans;

    mark(p.times, h2d_slot + 1);
    if (p.times) {
        p.times[4 + 3 * layer + 2] = p.times[h2d_slot + 1];
    }
}

struct H2DTask {
    Plan* plan = nullptr;
    int layer = 0;
    size_t packet_bytes = 0;
    size_t spans = 0;
};

enum class LayerState { Starting, Idle, Bound, Draining, Failed };

struct GroupPoller {
    static constexpr size_t kRingSize = 16;
    int num_groups = 0;
    int base_core = -1;
    int device_id = 0;
    std::vector<Plan*> plans;
    std::vector<uint64_t*> flags;
    std::vector<uint64_t> seen;
    std::atomic<bool> stop{false};

    // SPSC ring from Gather thread -> dedicated H2D thread
    H2DTask ring[kRingSize]{};
    std::atomic<uint64_t> q_head{0};
    std::atomic<uint64_t> q_tail{0};
    std::atomic<uint64_t> h2d_done{0};
    std::mutex h2d_mu;
    std::condition_variable h2d_cv;
    std::atomic<bool> h2d_sleeping{false};

    std::mutex layer_mu;
    std::condition_variable layer_cv;
    std::atomic<LayerState> layer_state{LayerState::Starting};
    std::unique_ptr<GatherPool8> gather_workers;
    GatherRowCounter gather_rows[kMaxGatherThreads];
    std::thread th;
    std::thread h2d_th;
};
// A binding is immutable from arm until park acknowledges that the worker and DMA are idle.
static void run_bound_layers(GroupPoller& poller, const std::vector<aclrtStream>& streams, PacketReadEvents& readers) {
    size_t group = 0, next_stream = 0;
    while (poller.layer_state.load(std::memory_order_acquire) == LayerState::Bound &&
           !poller.stop.load(std::memory_order_acquire)) {
        const auto sequence = __atomic_load_n(poller.flags[group], __ATOMIC_ACQUIRE);
        if (sequence == poller.seen[group]) {
            asm volatile("yield" ::: "memory");
            continue;
        }
        poller.seen[group] = sequence;
        Plan& plan = *poller.plans[group];
        if (plan.is_hisparse_1152b) {
            fetch_hisparse_plan_mapped(plan);
            for (int layer = 1; layer <= plan.hisparse_num_tails; ++layer) {
                load_layer_scatter_hisparse_1152b(plan, layer, streams.empty() ? nullptr : streams[next_stream],
                                                  poller.gather_workers.get(), poller.gather_rows,
                                                  streams.empty() ? nullptr : &readers);
                if (plan.error) {
                    std::fprintf(stderr, "hisparse offload group=%zu tail=%d error=%d\n", group, layer, plan.error);
                    std::abort();
                }
                if (!streams.empty()) next_stream = (next_stream + 1) % streams.size();
            }
        } else {
            fetch_npu_plan_mapped(plan);
            for (int layer = 1; layer <= 3; ++layer) {
                load_layer_scatter_async_bf16(plan, layer, streams.empty() ? nullptr : streams[next_stream],
                                              true, poller.gather_workers.get(), poller.gather_rows,
                                              streams.empty() ? nullptr : &readers);
                if (plan.error) {
                    std::fprintf(stderr, "offload group=%zu tail=%d error=%d\n", group, layer, plan.error);
                    std::abort();  // The graph is waiting for the missing packet.
                }
                if (!streams.empty()) next_stream = (next_stream + 1) % streams.size();
            }
        }
        group = (group + 1) % poller.plans.size();
    }
}

static void layer_worker(GroupPoller* poller, int cpu, aclrtContext context, std::vector<aclrtStream> streams) {
    pthread_setname_np(pthread_self(), "kv-offload");
    pin_and_boost_current_thread(cpu, !poller->gather_workers);
    aclError rc = aclrtSetCurrentContext(context);
    PacketReadEvents readers;
    for (auto& stream : streams) {
        if (rc != ACL_SUCCESS) break;
        rc = aclrtCreateStream(&stream);
    }
    std::unique_lock<std::mutex> lk(poller->layer_mu);
    if (rc == ACL_SUCCESS) {
        std::fprintf(stderr, "KV_POLLER_START pid=%d tid=%d requested_cpu=%d actual_cpu=%d policy=%d streams=%zu\n",
                     getpid(), gettid(), cpu, sched_getcpu(), sched_getscheduler(0), streams.size());
    }
    while (rc == ACL_SUCCESS && !poller->stop.load()) {
        poller->layer_state.store(LayerState::Idle);
        poller->layer_cv.notify_all();
        poller->layer_cv.wait(lk, [&] { return poller->stop.load() || poller->layer_state != LayerState::Idle; });
        if (poller->stop.load()) break;
        lk.unlock();
        run_bound_layers(*poller, streams, readers);
        for (auto stream : streams) {
            rc = aclrtSynchronizeStream(stream);
            if (rc != ACL_SUCCESS) break;
        }
        lk.lock();
        for (auto* p : poller->plans) {
            if (p->graph_packet) __atomic_store_n(&p->graph_packet->active, 0ULL, __ATOMIC_RELEASE);
        }
        poller->plans.clear();
        poller->flags.clear();
        poller->seen.clear();
    }
    if (rc != ACL_SUCCESS) {
        std::fprintf(stderr, "KV poller ACL error %d\n", int(rc));
        poller->layer_state.store(LayerState::Failed);
        poller->layer_cv.notify_all();
    }
    lk.unlock();
    for (auto stream : streams) {
        if (stream) aclrtDestroyStream(stream);
    }
    std::fprintf(stderr, "KV_POLLER_STOP pid=%d tid=%d\n", getpid(), gettid());
}
}  // namespace

extern "C" void* create_layer_poller(int num_streams, int gather_threads, const int* cpus) {
    if (num_streams < 0 || num_streams > 3 || !cpus ||
        (gather_threads != 1 && gather_threads != kMaxGatherThreads)) return nullptr;
    aclrtContext context = nullptr;
    if (aclrtGetCurrentContext(&context) != ACL_SUCCESS || !context) return nullptr;
    try {
        auto poller = std::make_unique<GroupPoller>();
        if (gather_threads == kMaxGatherThreads) poller->gather_workers = std::make_unique<GatherPool8>(cpus);
        std::unique_lock<std::mutex> lk(poller->layer_mu);
        poller->th = std::thread(layer_worker, poller.get(), cpus[0], context, std::vector<aclrtStream>(num_streams));
        poller->layer_cv.wait(lk, [&] { return poller->layer_state != LayerState::Starting; });
        if (poller->layer_state == LayerState::Failed) {
            lk.unlock();
            poller->th.join();
            return nullptr;
        }
        return poller.release();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "Cannot create KV offload threads: %s\n", e.what());
        return nullptr;
    }
}

// Called before graph replay. Snapshot existing sequence numbers here, before the device
// can publish its first miss list, even if the sleeping poller wakes after the first signal.
extern "C" int bind_layer_poller(void* handle, int groups, Plan** plans, uint64_t** flags) {
    auto* poller = static_cast<GroupPoller*>(handle);
    if (!poller || groups <= 0 || !plans || !flags) return -1;
    std::lock_guard<std::mutex> lk(poller->layer_mu);
    if (poller->layer_state != LayerState::Idle || poller->stop.load()) return -1;
    for (int g = 0; g < groups; ++g) {
        if (!plans[g] || !plans[g]->is_bf16_dual || !plans[g]->host_plan_buf || !flags[g]) return -1;
    }
    try {
        poller->plans.assign(plans, plans + groups);
        poller->flags.assign(flags, flags + groups);
        poller->seen.resize(groups);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "Cannot bind KV plans: %s\n", e.what());
        return -1;
    }
    for (int g = 0; g < groups; ++g) {
        poller->seen[g] = __atomic_load_n(flags[g], __ATOMIC_ACQUIRE);
        if (plans[g]->graph_packet) __atomic_store_n(&plans[g]->graph_packet->active, 1ULL, __ATOMIC_RELEASE);
    }
    for (auto& counter : poller->gather_rows) counter.rows.store(0, std::memory_order_relaxed);
    poller->layer_state.store(LayerState::Bound);
    poller->layer_cv.notify_all();
    return 0;
}

// The caller must finish graph consumers before parking or reusing their staging buffers.
extern "C" int park_layer_poller(void* handle) {
    auto* poller = static_cast<GroupPoller*>(handle);
    if (!poller) return -1;
    std::unique_lock<std::mutex> lk(poller->layer_mu);
    if (poller->layer_state == LayerState::Bound) {
        poller->layer_state.store(LayerState::Draining);
        poller->layer_cv.notify_all();
    }
    poller->layer_cv.wait(lk, [&] {
        return poller->layer_state == LayerState::Idle || poller->layer_state == LayerState::Failed;
    });
    return poller->layer_state == LayerState::Idle ? 0 : -1;
}

extern "C" void stop_group_poller(void* handle);

extern "C" void* start_layer_poller_with_gather(int num_groups, Plan** plans, uint64_t** flags,
                                                int num_streams, int gather_threads, const int* cpus) {
    void* handle = create_layer_poller(num_streams, gather_threads, cpus);
    if (handle && bind_layer_poller(handle, num_groups, plans, flags) != 0) {
        stop_group_poller(handle);
        return nullptr;
    }
    return handle;
}

// Keep the original five-argument, single-thread ABI for existing callers.
extern "C" void* start_layer_poller(int num_groups, Plan** plans, uint64_t** flags,
                                    int base_core, int num_streams) {
    return start_layer_poller_with_gather(num_groups, plans, flags, num_streams, 1, &base_core);
}

extern "C" int layer_poller_gather_rows(void* handle, uint64_t* rows, int capacity) {
    auto* poller = static_cast<GroupPoller*>(handle);
    if (!poller || !rows) return -1;
    const int count = poller->gather_workers ? kMaxGatherThreads : 1;
    if (capacity < count) return -1;
    for (int i = 0; i < count; ++i) rows[i] = poller->gather_rows[i].rows.load(std::memory_order_relaxed);
    return count;
}

extern "C" void* start_group_poller(int num_groups, Plan** plans, uint64_t** host_plan_flags, int base_core) {
    auto poller = std::make_unique<GroupPoller>();
    poller->num_groups = num_groups;
    poller->base_core = base_core;
    int dev_id = 0;
    if (aclrtGetDevice(&dev_id) == ACL_SUCCESS) {
        poller->device_id = dev_id;
    }
    poller->plans.assign(plans, plans + num_groups);
    poller->flags.assign(host_plan_flags, host_plan_flags + num_groups);
    poller->seen.resize(num_groups, 0);
    for (int g = 0; g < num_groups; ++g) {
        poller->seen[g] = __atomic_load_n(poller->flags[g], __ATOMIC_ACQUIRE);
    }
    const auto cpus = legacy_worker_cpus(base_core);
    if (cpus.empty()) {
        std::fprintf(stderr, "No accessible local CPUs for group poller lead %d\n", base_core);
        return nullptr;
    }
    gather_pool().configure_affinity(cpus.data());
    h2d_pool().configure_affinity(cpus.data() + kMaxGatherThreads);
    GroupPoller* raw = poller.get();

    raw->h2d_th = std::thread([raw, cpu = cpus[kMaxGatherThreads]]() {
        pin_and_boost_current_thread(cpu);
        for (;;) {
            uint64_t tail = raw->q_tail.load(std::memory_order_relaxed);
            uint64_t head = raw->q_head.load(std::memory_order_acquire);
            if (tail == head) {
                auto t0 = Clock::now();
                while (tail == head) {
                    for (int i = 0; i < 64; ++i) {
                        head = raw->q_head.load(std::memory_order_acquire);
                        if (tail != head) break;
                        asm volatile("yield" ::: "memory");
                    }
                    if (tail != head) break;
                    if (raw->stop.load(std::memory_order_acquire)) return;
                    if (std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - t0).count() >= 500) {
                        break;
                    }
                }
                if (tail == head) {
                    std::unique_lock<std::mutex> lk(raw->h2d_mu);
                    raw->h2d_sleeping.store(true, std::memory_order_release);
                    raw->h2d_cv.wait(lk, [&]() {
                        return raw->stop.load(std::memory_order_acquire) ||
                               raw->q_head.load(std::memory_order_acquire) != tail;
                    });
                    raw->h2d_sleeping.store(false, std::memory_order_release);
                    head = raw->q_head.load(std::memory_order_acquire);
                }
            }
            if (tail == head && raw->stop.load(std::memory_order_acquire)) return;
            H2DTask task = raw->ring[tail % GroupPoller::kRingSize];
            raw->q_tail.store(tail + 1, std::memory_order_release);
            h2d_layer_bf16(*task.plan, task.layer, task.packet_bytes, task.spans);
            raw->h2d_done.fetch_add(1, std::memory_order_release);
        }
    });

    // Gather lead / GroupPoller thread pinned to base_core
    raw->th = std::thread([raw]() {
        pin_and_boost_current_thread(raw->base_core);
        (void)aclrtSetDevice(raw->device_id);
        constexpr int kMaxAsyncStreams = 3;
        aclrtStream h2d_streams[kMaxAsyncStreams] = {nullptr, nullptr, nullptr};
        int num_async_streams = 1;
        if (const char* env_s = std::getenv("H2D_ASYNC_STREAMS")) {
            int parsed = std::atoi(env_s);
            if (parsed >= 1 && parsed <= kMaxAsyncStreams) {
                num_async_streams = parsed;
            }
        }
        bool use_async_stream = (!raw->plans.empty() && raw->plans[0] && raw->plans[0]->host_plan_buf != nullptr);
        if (use_async_stream) {
            for (int s = 0; s < num_async_streams; ++s) {
                aclError serr = aclrtCreateStream(&h2d_streams[s]);
                if (serr != ACL_SUCCESS) {
                    for (Plan* p : raw->plans) {
                        if (p) p->error = static_cast<int>(serr);
                    }
                    for (int k = 0; k < s; ++k) {
                        if (h2d_streams[k]) (void)aclrtDestroyStream(h2d_streams[k]);
                    }
                    return;
                }
            }
        }
        int cur_g = 0;
        PacketReadEvents readers;
        while (!raw->stop.load(std::memory_order_acquire)) {
            uint64_t val = __atomic_load_n(raw->flags[cur_g], __ATOMIC_ACQUIRE);
            if (val != raw->seen[cur_g]) {
                raw->seen[cur_g] = val;
                Plan* p = raw->plans[cur_g];
                if (p->host_plan_buf && h2d_streams[0] && p->is_bf16_dual) {
                    fetch_npu_plan_mapped(*p);
                    for (int layer = 1; layer <= 3; ++layer) {
                        aclrtStream st = h2d_streams[(layer - 1) % num_async_streams];
                        load_layer_scatter_async_bf16(*p, layer, st, false, nullptr, nullptr, &readers);
                        if (p->error) {
                            std::fprintf(stderr, "group poller group=%d tail=%d ACL error=%d\n", cur_g, layer, p->error);
                            std::abort();
                        }
                    }
                } else {
                    Job j0{p, 0, 0, 0, 1};
                    fetch_npu_plan(&j0);
                    if (!p->error && p->is_bf16_dual) {
                        const size_t spans = build_bf16_spans(*p);
                        const uint64_t target_done = raw->h2d_done.load(std::memory_order_relaxed) + 3;
                        for (int layer = 1; layer <= 3; ++layer) {
                            const size_t pkt_bytes = gather_layer_bf16(*p, layer, spans);
                            const uint64_t head = raw->q_head.load(std::memory_order_relaxed);
                            raw->ring[head % GroupPoller::kRingSize] = H2DTask{p, layer, pkt_bytes, spans};
                            raw->q_head.store(head + 1, std::memory_order_release);
                            if (raw->h2d_sleeping.load(std::memory_order_acquire)) {
                                std::lock_guard<std::mutex> lk(raw->h2d_mu);
                                raw->h2d_cv.notify_one();
                            }
                        }
                        while (raw->h2d_done.load(std::memory_order_acquire) < target_done) {
                            if (raw->stop.load(std::memory_order_acquire)) break;
                            asm volatile("yield" ::: "memory");
                        }
                    } else {
                        for (int layer = 1; layer <= 3; ++layer) {
                            Job jl{p, 0, 0, layer, 1};
                            load_layer_scatter(&jl);
                        }
                    }
                }
                cur_g = (cur_g + 1) % raw->num_groups;
            } else {
                asm volatile("yield" ::: "memory");
            }
        }
        for (int s = 0; s < kMaxAsyncStreams; ++s) {
            if (h2d_streams[s]) {
                (void)aclrtSynchronizeStream(h2d_streams[s]);
                (void)aclrtDestroyStream(h2d_streams[s]);
            }
        }
    });
    return poller.release();
}

extern "C" void stop_group_poller(void* handle) {
    if (!handle) return;
    auto* poller = static_cast<GroupPoller*>(handle);
    {
        std::scoped_lock lk(poller->layer_mu, poller->h2d_mu);
        poller->stop.store(true, std::memory_order_release);
    }
    poller->h2d_cv.notify_all();
    poller->layer_cv.notify_all();
    if (poller->th.joinable()) poller->th.join();
    if (poller->h2d_th.joinable()) poller->h2d_th.join();
    delete poller;
}
