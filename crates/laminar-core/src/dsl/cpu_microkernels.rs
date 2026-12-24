//! Shared CPU hybrid-core runtime (`HybridPool`, `SpinBarrier`, sysfs P/E topology) and
//! register-blocked SIMD/inline-asm `Mr x Nr` microkernel atoms (`CpuMma`) for Laminar's CPU
//! backends (`lower_cpu.rs` and `vision_cpu.rs`).
//!
//! Mirrors the GPU MMA architecture (`MmaInst` in `schedule.rs`): ISA-specific intrinsics and
//! zero-spill inline-asm live solely in compact `Mr x Nr x K` inner accumulators, while outer
//! loop nests, panel packing, tiling, and fused epilogues are generated from the IR.

use std::fmt::Write as _;

use anyhow::ensure;

use crate::dsl::{MmaInst, QuantEncoding, TargetArch};

/// Resolved microkernel tile geometry `(mr, nr, k_step)` for a CPU [`MmaInst`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CpuMmaShape {
    /// Micro-tile rows accumulated simultaneously in SIMD registers.
    pub mr: usize,
    /// Micro-tile output columns accumulated simultaneously in SIMD registers.
    pub nr: usize,
    /// Inner-K alignment step (`1` for FP32 FMA, `4` for `u8 x i8 -> i32` VNNI).
    pub k_step: usize,
    /// Whether this microkernel operates on `u8 x i8 -> i32` dot products.
    pub is_vnni: bool,
}

/// Resolves `requested` (or `MmaInst::None` auto-selection) into a concrete CPU [`MmaInst`] for
/// `(arch, act_enc, weight_enc)`.
#[must_use]
pub const fn resolve_cpu_mma(
    arch: TargetArch,
    requested: MmaInst,
    act_enc: QuantEncoding,
    weight_enc: QuantEncoding,
) -> MmaInst {
    if requested.is_cpu() {
        return requested;
    }
    let is_u8_i8 = matches!(
        (act_enc, weight_enc),
        (QuantEncoding::U8 | QuantEncoding::Int8, QuantEncoding::Int8)
    );
    match arch {
        TargetArch::CpuAvx512 => {
            if is_u8_i8 {
                MmaInst::CpuAvx2Vnni16x6
            } else {
                MmaInst::CpuAvx512Fma32x6
            }
        }
        TargetArch::CpuAvx2 => {
            if is_u8_i8 {
                MmaInst::CpuAvx2Vnni16x6
            } else {
                MmaInst::CpuAvx2Fma16x4
            }
        }
        TargetArch::CpuNeon => MmaInst::CpuNeonFma8x4,
        _ => MmaInst::None,
    }
}

/// Returns the register-tile geometry `(mr, nr, k_step)` for a CPU [`MmaInst`].
#[must_use]
pub const fn cpu_mma_shape(mma: MmaInst) -> CpuMmaShape {
    match mma {
        MmaInst::CpuAvx512Fma32x6 => CpuMmaShape {
            mr: 6,
            nr: 32,
            k_step: 1,
            is_vnni: false,
        },
        MmaInst::CpuAvx2Vnni16x6 => CpuMmaShape {
            mr: 6,
            nr: 16,
            k_step: 4,
            is_vnni: true,
        },
        MmaInst::CpuAvx2Vnni8x12 => CpuMmaShape {
            mr: 12,
            nr: 8,
            k_step: 4,
            is_vnni: true,
        },
        MmaInst::CpuNeonFma8x4 => CpuMmaShape {
            mr: 4,
            nr: 8,
            k_step: 1,
            is_vnni: false,
        },
        _ => CpuMmaShape {
            mr: 4,
            nr: 16,
            k_step: 1,
            is_vnni: false,
        },
    }
}

/// Shared C++20 hybrid physical-core topology discovery, `cpu_relax()`, sense-reversing
/// `SpinBarrier`, `AtomicTileCounter`, and `parallel_for_hybrid(...)` work-stealing helper.
///
/// Embedded by both [`crate::dsl::lower_cpu`] and [`crate::dsl::vision_cpu`] so there is a single
/// source of truth for hybrid P-core / E-core discovery and tail-cutoff work stealing.
pub const CPU_HYBRID_CORE_PRIMITIVES_CPP: &str = r#"[[maybe_unused]] static inline void cpu_relax() {
#if defined(__x86_64__) || defined(_M_X64)
    _mm_pause();
#elif defined(__aarch64__) || defined(__ARM_NEON)
    asm volatile("yield" ::: "memory");
#else
    std::this_thread::yield();
#endif
}

struct SpinBarrier {
    alignas(64) std::atomic<int32_t> arrived{0};
    alignas(64) std::atomic<int32_t> gen{0};

    inline void wait(int32_t n) {
        if (n <= 1) return;
        int32_t g = gen.load(std::memory_order_acquire);
        if (arrived.fetch_add(1, std::memory_order_acq_rel) == n - 1) {
            arrived.store(0, std::memory_order_relaxed);
            gen.store(g + 1, std::memory_order_release);
        } else {
            while (gen.load(std::memory_order_acquire) == g) {
                cpu_relax();
            }
        }
    }
};

struct alignas(64) AtomicTileCounter {
    std::atomic<int32_t> next{0};
};

#if defined(__linux__)
static std::vector<int> parse_cpu_list_file(const std::string& path) {
    std::vector<int> out;
    std::ifstream f(path);
    if (!f) return out;
    std::string line;
    if (!std::getline(f, line)) return out;
    std::stringstream ss(line);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        auto dash = tok.find('-');
        if (dash == std::string::npos) {
            if (!tok.empty()) out.push_back(std::stoi(tok));
        } else {
            int lo = std::stoi(tok.substr(0, dash));
            int hi = std::stoi(tok.substr(dash + 1));
            for (int c = lo; c <= hi; ++c) out.push_back(c);
        }
    }
    return out;
}

static std::vector<int> dedup_physical_cpus(const std::vector<int>& cpus) {
    std::vector<int> phys;
    std::vector<bool> seen(1024, false);
    for (int c : cpus) {
        if (c < 0 || c >= 1024 || seen[c]) continue;
        phys.push_back(c);
        std::string sib_path = "/sys/devices/system/cpu/cpu" + std::to_string(c) + "/topology/thread_siblings_list";
        auto sibs = parse_cpu_list_file(sib_path);
        if (sibs.empty()) {
            seen[c] = true;
        } else {
            for (int s : sibs) {
                if (s >= 0 && s < 1024) seen[s] = true;
            }
        }
    }
    return phys;
}

static void pin_current_thread(int cpu) {
    if (cpu < 0) return;
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu, &set);
    pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
}
#endif

struct HybridTaskCtx {
    int32_t tid;
    int32_t n_active;
    int32_t n_pcores;
    bool is_pcore;
    AtomicTileCounter* tile_ctr;
    int32_t batch_idx; // >= 0 for zero-barrier single-item batch-parallel execution
};

static thread_local const HybridTaskCtx* tl_active_graph_ctx = nullptr;
static thread_local bool tl_active_graph_use_ecores = false;
static thread_local bool tl_in_pool_dispatch = false;

struct KernelRowSliceCtx {
    int32_t row_lo;
    int32_t row_hi;
    int32_t in_row_base;
    int32_t out_row_base;
};

#define LAMINAR_HAS_ROW_SLICE 1
static thread_local KernelRowSliceCtx tl_row_slice{-1, -1, 0, 0};

struct RowSliceGuard {
    KernelRowSliceCtx prev;
    explicit RowSliceGuard(int32_t lo, int32_t hi, int32_t in_rb = 0, int32_t out_rb = 0)
        : prev(tl_row_slice) {
        tl_row_slice = KernelRowSliceCtx{lo, hi, in_rb, out_rb};
    }
    ~RowSliceGuard() { tl_row_slice = prev; }
};

template <typename Fn>
[[maybe_unused]] static inline void parallel_for_hybrid(
    const HybridTaskCtx& ctx,
    int32_t total_tiles,
    int32_t p_chunk,
    int32_t e_tail_reserve,
    bool use_ecores,
    Fn&& fn
) {
    if (total_tiles <= 0) return;
    if (ctx.n_active <= 1 || !ctx.tile_ctr) {
        fn(0, total_tiles);
        return;
    }
    if (!use_ecores && !ctx.is_pcore) return;
    auto& ctr = ctx.tile_ctr->next;
    if (ctx.is_pcore) {
        while (true) {
            int32_t s = ctr.fetch_add(p_chunk, std::memory_order_relaxed);
            if (s >= total_tiles) break;
            int32_t e = s + p_chunk;
            if (e > total_tiles) e = total_tiles;
            fn(s, e);
        }
    } else {
        const int32_t cutoff = std::max(0, total_tiles - e_tail_reserve);
        while (true) {
            int32_t cur = ctr.load(std::memory_order_relaxed);
            if (cur >= cutoff) break;
            int32_t s = ctr.fetch_add(1, std::memory_order_relaxed);
            if (s >= cutoff) {
                if (s < total_tiles) fn(s, s + 1);
                break;
            }
            fn(s, s + 1);
        }
    }
}
struct HybridTopology {
    std::vector<int> cpu_ids;
    int32_t total_pcores = 1;
    int32_t total_ecores = 0;

    static HybridTopology detect() {
        HybridTopology t;
#if defined(__linux__)
        auto p_all = parse_cpu_list_file("/sys/devices/cpu_core/cpus");
        auto e_all = parse_cpu_list_file("/sys/devices/cpu_atom/cpus");
        if (!p_all.empty()) {
            auto p_phys = dedup_physical_cpus(p_all);
            auto e_phys = dedup_physical_cpus(e_all);
            t.total_pcores = static_cast<int32_t>(p_phys.size());
            t.total_ecores = static_cast<int32_t>(e_phys.size());
            t.cpu_ids = p_phys;
            t.cpu_ids.insert(t.cpu_ids.end(), e_phys.begin(), e_phys.end());
        } else {
            auto online = parse_cpu_list_file("/sys/devices/system/cpu/online");
            auto phys = dedup_physical_cpus(online);
            if (phys.empty()) {
                int hc = std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
                for (int i = 0; i < hc; ++i) phys.push_back(i);
            }
            t.total_pcores = static_cast<int32_t>(phys.size());
            t.total_ecores = 0;
            t.cpu_ids = phys;
        }
#else
        int hc = std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
        t.total_pcores = hc;
        t.total_ecores = 0;
        for (int i = 0; i < hc; ++i) t.cpu_ids.push_back(i);
#endif
        return t;
    }
};
"#;

/// Reusable standalone `KernelHybridPool` for `lower_cpu.rs` kernels and multi-op `.lam` bundles.
///
/// Lazily initialized on the first parallel dispatch (so small single-threaded calls spawn zero
/// threads), pinned strictly to physical cores (P-cores first, then E-cores), with brief spinning,
/// C++20 `atomic::wait` futex idle sleep, zero-wakeup multi-op `run_graph` via sense-reversing
/// `SpinBarrier`, and clean thread join in `~KernelHybridPool()`.
pub const CPU_KERNEL_HYBRID_POOL_CPP: &str = r"struct LaminarCpuBundleOp {
    void (*fn)(const void*);
    const void* args;
    int32_t use_ecores;
    int32_t pad;
};

struct KernelHybridPool {
    static constexpr int32_t MAX_GRAPH_OPS = 128;

    std::vector<int> cpu_ids;
    int32_t total_pcores = 1;
    int32_t total_ecores = 0;
    int32_t max_workers = 1;
    bool pcore_cpu_map[256] = {};

    std::mutex exec_mu;
    std::vector<std::thread> workers;

    // Packed `(gen << 16) | (wake_n & 0xFFFF)` so workers atomically observe both the new job
    // generation and its exact active-thread count in a single acquire load.
    alignas(64) std::atomic<uint64_t> epoch_wake{0};
    uint64_t job_gen = 0; // guarded by exec_mu (and ~KernelHybridPool)
    alignas(64) std::atomic<bool> shutdown{false};
    alignas(64) std::atomic<int32_t> finished_workers{0};
    alignas(64) std::atomic<int32_t> sleeping_workers{0};
    SpinBarrier p_barrier;
    SpinBarrier all_barrier;
    AtomicTileCounter tile_ctr;
    AtomicTileCounter graph_ctrs[MAX_GRAPH_OPS];
    AtomicTileCounter batch_ctr;

    int32_t cur_job_kind = 0; // 0 = parallel_for, 1 = graph, 2 = batch_graph, 3 = memcpy
    void (*cur_trampoline)(void*, int32_t, int32_t) = nullptr;
    void* cur_fn_ctx = nullptr;
    int32_t cur_total_tiles = 0;
    int32_t cur_p_chunk = 1;
    int32_t cur_e_tail = 0;
    int32_t cur_n_active = 1;
    int32_t cur_n_pcores = 1;
    bool cur_use_ecores = false;

    const LaminarCpuBundleOp* cur_graph_ops = nullptr;
    int32_t cur_graph_num_ops = 0;
    int32_t cur_batch_count = 1;

    uint8_t* mc_dst = nullptr;
    const uint8_t* mc_src = nullptr;
    size_t mc_bytes = 0;

    KernelHybridPool() {
        HybridTopology topo = HybridTopology::detect();
        cpu_ids = std::move(topo.cpu_ids);
        total_pcores = topo.total_pcores;
        total_ecores = topo.total_ecores;
        max_workers = std::max(1, static_cast<int32_t>(cpu_ids.size()));
        for (int32_t i = 0; i < std::min(total_pcores, max_workers); ++i) {
            int c = cpu_ids[static_cast<size_t>(i)];
            if (c >= 0 && c < 256) pcore_cpu_map[c] = true;
        }
        workers.reserve(static_cast<size_t>(max_workers - 1));
        for (int32_t tid = 1; tid < max_workers; ++tid) {
            workers.emplace_back([this, tid]() { worker_loop(tid); });
        }
    }

    ~KernelHybridPool() {
        {
            std::lock_guard<std::mutex> lk(exec_mu);
            shutdown.store(true, std::memory_order_seq_cst);
            epoch_wake.store((++job_gen) << 16, std::memory_order_seq_cst);
        }
        epoch_wake.notify_all();
        for (auto& w : workers) {
            if (w.joinable()) w.join();
        }
    }

    inline void dispatch_and_wait(int32_t wake_n) {
        finished_workers.store(0, std::memory_order_relaxed);
        const uint64_t next_word =
            ((++job_gen) << 16) | static_cast<uint64_t>(wake_n & 0xFFFF);
        epoch_wake.store(next_word, std::memory_order_seq_cst);
        if (sleeping_workers.load(std::memory_order_seq_cst) > 0) {
            epoch_wake.notify_all();
        }
        worker_body(0);
        const int32_t wait_for = wake_n - 1;
        while (finished_workers.load(std::memory_order_acquire) < wait_for) {
            cpu_relax();
        }
    }

    void worker_body(int32_t tid) {
        struct DispatchGuard {
            bool prev;
            DispatchGuard() : prev(tl_in_pool_dispatch) { tl_in_pool_dispatch = true; }
            ~DispatchGuard() { tl_in_pool_dispatch = prev; }
        } dispatch_guard;
        const bool is_p = (tid < cur_n_pcores);
        if (cur_job_kind == 3) {
            const int32_t n = cur_n_active;
            size_t chunk = (mc_bytes + static_cast<size_t>(n) - 1) / static_cast<size_t>(n);
            chunk = (chunk + 63) & ~size_t(63);
            size_t s = static_cast<size_t>(tid) * chunk;
            if (s < mc_bytes) {
                size_t e = std::min(mc_bytes, s + chunk);
                std::memcpy(mc_dst + s, mc_src + s, e - s);
            }
            return;
        }
        if (cur_job_kind == 2) {
            const int32_t B = cur_batch_count;
            const int32_t want_e = std::max(0, cur_n_active - cur_n_pcores);
            const int32_t p_limit = B - want_e;
            const int32_t nops = cur_graph_num_ops;
            if (!is_p) {
                const int32_t k = p_limit + (tid - cur_n_pcores);
                if (k < B) {
                    HybridTaskCtx ctx{tid, 1, 1, false, nullptr, k};
                    tl_active_graph_ctx = &ctx;
                    tl_active_graph_use_ecores = false;
                    for (int32_t i = 0; i < nops; ++i) {
                        cur_graph_ops[i].fn(cur_graph_ops[i].args);
                    }
                    tl_active_graph_ctx = nullptr;
                }
                return;
            }
            while (true) {
                int32_t k = batch_ctr.next.fetch_add(1, std::memory_order_relaxed);
                if (k >= p_limit) break;
                HybridTaskCtx ctx{tid, 1, 1, true, nullptr, k};
                tl_active_graph_ctx = &ctx;
                tl_active_graph_use_ecores = false;
                for (int32_t i = 0; i < nops; ++i) {
                    cur_graph_ops[i].fn(cur_graph_ops[i].args);
                }
                tl_active_graph_ctx = nullptr;
            }
            return;
        }
        if (cur_job_kind == 1) {
            bool prev_e = false;
            const int32_t nops = cur_graph_num_ops;
            for (int32_t i = 0; i < nops; ++i) {
                const LaminarCpuBundleOp& step = cur_graph_ops[i];
                const bool use_e = (step.use_ecores != 0) && (cur_n_active > cur_n_pcores);
                if (use_e) {
                    if (!prev_e && i > 0) {
                        all_barrier.wait(cur_n_active);
                    }
                    HybridTaskCtx ctx{tid, cur_n_active, cur_n_pcores, is_p, &graph_ctrs[i], -1};
                    tl_active_graph_ctx = &ctx;
                    tl_active_graph_use_ecores = true;
                    step.fn(step.args);
                    tl_active_graph_ctx = nullptr;
                    if (i + 1 < nops) {
                        all_barrier.wait(cur_n_active);
                    }
                    prev_e = true;
                } else {
                    if (is_p) {
                        HybridTaskCtx ctx{tid, cur_n_pcores, cur_n_pcores, true, &graph_ctrs[i], -1};
                        tl_active_graph_ctx = &ctx;
                        tl_active_graph_use_ecores = false;
                        step.fn(step.args);
                        tl_active_graph_ctx = nullptr;
                        if (i + 1 < nops && !((cur_graph_ops[i + 1].use_ecores != 0) && (cur_n_active > cur_n_pcores))) {
                            p_barrier.wait(cur_n_pcores);
                        }
                    }
                    prev_e = false;
                }
            }
            return;
        }
        HybridTaskCtx ctx{tid, cur_n_active, cur_n_pcores, is_p, &tile_ctr, -1};
        auto tramp = cur_trampoline;
        void* fctx = cur_fn_ctx;
        parallel_for_hybrid(
            ctx,
            cur_total_tiles,
            cur_p_chunk,
            cur_e_tail,
            cur_use_ecores,
            [tramp, fctx](int32_t s, int32_t e) { tramp(fctx, s, e); }
        );
    }

    void worker_loop(int32_t tid) {
#if defined(__linux__)
        pin_current_thread(cpu_ids[static_cast<size_t>(tid)]);
#endif
        uint64_t seen = 0;
        while (true) {
            uint64_t cur = epoch_wake.load(std::memory_order_acquire);
            if (cur == seen) {
                for (int s = 0; s < 12000; ++s) {
                    cpu_relax();
                    cur = epoch_wake.load(std::memory_order_acquire);
                    if (cur != seen) break;
                }
                while (cur == seen) {
                    if (shutdown.load(std::memory_order_acquire)) return;
                    sleeping_workers.fetch_add(1, std::memory_order_seq_cst);
                    cur = epoch_wake.load(std::memory_order_seq_cst);
                    if (cur == seen && !shutdown.load(std::memory_order_acquire)) {
                        epoch_wake.wait(seen, std::memory_order_acquire);
                    }
                    sleeping_workers.fetch_sub(1, std::memory_order_relaxed);
                    cur = epoch_wake.load(std::memory_order_acquire);
                }
            }
            if (shutdown.load(std::memory_order_acquire)) return;
            seen = cur;
            const int32_t wake_n = static_cast<int32_t>(cur & 0xFFFFu);
            if (tid < wake_n) {
                worker_body(tid);
                finished_workers.fetch_add(1, std::memory_order_release);
            }
        }
    }

    void run_graph(const LaminarCpuBundleOp* ops, int32_t num_ops, int32_t req_threads) {
        if (!ops || num_ops <= 0) return;
        int32_t n_active = (req_threads <= 0) ? max_workers : std::min(req_threads, max_workers);
        if (n_active <= 1 || num_ops > MAX_GRAPH_OPS) {
            HybridTaskCtx ctx{0, 1, 1, true, nullptr, -1};
            tl_active_graph_ctx = &ctx;
            tl_active_graph_use_ecores = false;
            for (int32_t i = 0; i < num_ops; ++i) {
                ops[i].fn(ops[i].args);
            }
            tl_active_graph_ctx = nullptr;
            return;
        }
        std::lock_guard<std::mutex> lk(exec_mu);
#if defined(__linux__)
        const int cur_cpu = sched_getcpu();
        cpu_set_t saved_mask;
        bool restore_mask = false;
        if (cur_cpu < 0 || cur_cpu >= 256 || !pcore_cpu_map[cur_cpu]) {
            restore_mask = (pthread_getaffinity_np(pthread_self(), sizeof(saved_mask), &saved_mask) == 0);
            if (restore_mask && !CPU_ISSET(cpu_ids[0], &saved_mask)) {
                restore_mask = false;
            } else if (restore_mask) {
                pin_current_thread(cpu_ids[0]);
            }
        }
#endif
        int32_t n_pcores = std::min(n_active, total_pcores);
        bool any_e = false;
        for (int32_t i = 0; i < num_ops; ++i) {
            graph_ctrs[i].next.store(0, std::memory_order_relaxed);
            if (ops[i].use_ecores != 0) any_e = true;
        }
        int32_t wake_n = (any_e && n_active > n_pcores) ? n_active : n_pcores;
        if (wake_n <= 1) {
            HybridTaskCtx ctx{0, 1, 1, true, nullptr, -1};
            tl_active_graph_ctx = &ctx;
            tl_active_graph_use_ecores = false;
            for (int32_t i = 0; i < num_ops; ++i) ops[i].fn(ops[i].args);
            tl_active_graph_ctx = nullptr;
#if defined(__linux__)
            if (restore_mask) pthread_setaffinity_np(pthread_self(), sizeof(saved_mask), &saved_mask);
#endif
            return;
        }
        cur_job_kind = 1;
        cur_graph_ops = ops;
        cur_graph_num_ops = num_ops;
        cur_n_active = wake_n;
        cur_n_pcores = n_pcores;
        dispatch_and_wait(wake_n);
#if defined(__linux__)
        if (restore_mask) {
            pthread_setaffinity_np(pthread_self(), sizeof(saved_mask), &saved_mask);
        }
#endif
    }

    void run_batch_graph(
        const LaminarCpuBundleOp* ops,
        int32_t num_ops,
        int32_t batch_count,
        int32_t req_threads
    ) {
        if (!ops || num_ops <= 0 || batch_count <= 0) return;
        int32_t n_active = (req_threads <= 0) ? max_workers : std::min(req_threads, max_workers);
        if (n_active <= 1 || num_ops > MAX_GRAPH_OPS) {
            HybridTaskCtx ctx{0, 1, 1, true, nullptr, -1};
            tl_active_graph_ctx = &ctx;
            tl_active_graph_use_ecores = false;
            for (int32_t i = 0; i < num_ops; ++i) ops[i].fn(ops[i].args);
            tl_active_graph_ctx = nullptr;
            return;
        }
        std::lock_guard<std::mutex> lk(exec_mu);
#if defined(__linux__)
        const int cur_cpu = sched_getcpu();
        cpu_set_t saved_mask;
        bool restore_mask = false;
        if (cur_cpu < 0 || cur_cpu >= 256 || !pcore_cpu_map[cur_cpu]) {
            restore_mask = (pthread_getaffinity_np(pthread_self(), sizeof(saved_mask), &saved_mask) == 0);
            if (restore_mask && !CPU_ISSET(cpu_ids[0], &saved_mask)) {
                restore_mask = false;
            } else if (restore_mask) {
                pin_current_thread(cpu_ids[0]);
            }
        }
#endif
        int32_t n_pcores = std::min(n_active, total_pcores);
        int32_t wake_n = n_pcores;
        if (batch_count <= n_pcores * 2) {
            wake_n = std::min(n_pcores, batch_count);
        } else {
            int32_t want_e = std::min(n_active - n_pcores, batch_count - 2 * n_pcores);
            wake_n = n_pcores + std::max(0, want_e);
        }
        if (wake_n <= 1) {
            HybridTaskCtx ctx{0, 1, 1, true, nullptr, -1};
            tl_active_graph_ctx = &ctx;
            tl_active_graph_use_ecores = false;
            for (int32_t i = 0; i < num_ops; ++i) ops[i].fn(ops[i].args);
            tl_active_graph_ctx = nullptr;
#if defined(__linux__)
            if (restore_mask) pthread_setaffinity_np(pthread_self(), sizeof(saved_mask), &saved_mask);
#endif
            return;
        }
        batch_ctr.next.store(0, std::memory_order_relaxed);
        cur_job_kind = 2;
        cur_graph_ops = ops;
        cur_graph_num_ops = num_ops;
        cur_batch_count = batch_count;
        cur_n_active = wake_n;
        cur_n_pcores = n_pcores;
        dispatch_and_wait(wake_n);
#if defined(__linux__)
        if (restore_mask) {
            pthread_setaffinity_np(pthread_self(), sizeof(saved_mask), &saved_mask);
        }
#endif
    }

    void run_memcpy(uint8_t* dst, const uint8_t* src, size_t nbytes, int32_t req_threads) {
        if (nbytes < 262144 || req_threads == 1 || total_pcores <= 1) {
            std::memcpy(dst, src, nbytes);
            return;
        }
        std::lock_guard<std::mutex> lk(exec_mu);
        int32_t n_active = (req_threads <= 0) ? total_pcores : std::min(req_threads, total_pcores);
        if (n_active <= 1) {
            std::memcpy(dst, src, nbytes);
            return;
        }
        mc_dst = dst;
        mc_src = src;
        mc_bytes = nbytes;
        cur_job_kind = 3;
        cur_n_active = n_active;
        cur_n_pcores = n_active;
        dispatch_and_wait(n_active);
    }

    template <typename Fn>
    void parallel_for(
        int32_t total_tiles,
        int32_t p_chunk,
        int32_t e_tail_reserve,
        bool use_ecores,
        Fn&& fn
    ) {
        if (total_tiles <= 0) return;
        if (tl_active_graph_ctx != nullptr) {
            parallel_for_hybrid(
                *tl_active_graph_ctx,
                total_tiles,
                std::max(1, p_chunk),
                std::max(0, e_tail_reserve),
                tl_active_graph_use_ecores,
                std::forward<Fn>(fn)
            );
            return;
        }
        if (tl_in_pool_dispatch || total_tiles <= p_chunk || max_workers <= 1) {
            fn(0, total_tiles);
            return;
        }
        std::lock_guard<std::mutex> lk(exec_mu);
#if defined(__linux__)
        const int cur_cpu = sched_getcpu();
        cpu_set_t saved_mask;
        bool restore_mask = false;
        if (cur_cpu < 0 || cur_cpu >= 256 || !pcore_cpu_map[cur_cpu]) {
            restore_mask = (pthread_getaffinity_np(pthread_self(), sizeof(saved_mask), &saved_mask) == 0);
            if (restore_mask && !CPU_ISSET(cpu_ids[0], &saved_mask)) {
                restore_mask = false;
            } else if (restore_mask) {
                pin_current_thread(cpu_ids[0]);
            }
        }
#endif
        int32_t n_pcores = std::min(max_workers, total_pcores);
        int32_t wake_n = (use_ecores && total_ecores > 0) ? max_workers : n_pcores;
        wake_n = std::min(wake_n, std::max(1, total_tiles));
        if (wake_n <= 1) {
            fn(0, total_tiles);
#if defined(__linux__)
            if (restore_mask) pthread_setaffinity_np(pthread_self(), sizeof(saved_mask), &saved_mask);
#endif
            return;
        }
        using FnT = std::remove_reference_t<Fn>;
        cur_job_kind = 0;
        cur_trampoline = [](void* ptr, int32_t s, int32_t e) {
            (*static_cast<FnT*>(ptr))(s, e);
        };
        cur_fn_ctx = static_cast<void*>(&fn);
        cur_total_tiles = total_tiles;
        cur_p_chunk = std::max(1, p_chunk);
        cur_e_tail = std::max(0, e_tail_reserve);
        cur_n_active = wake_n;
        cur_n_pcores = n_pcores;
        cur_use_ecores = use_ecores && (wake_n > n_pcores);
        tile_ctr.next.store(0, std::memory_order_relaxed);
        dispatch_and_wait(wake_n);
#if defined(__linux__)
        if (restore_mask) {
            pthread_setaffinity_np(pthread_self(), sizeof(saved_mask), &saved_mask);
        }
#endif
    }
};

static KernelHybridPool& get_kernel_hybrid_pool() {
    static KernelHybridPool pool;
    return pool;
}
";

/// Portable horizontal sum + FMA dot product (`hsum256_ps` + `simd_dot_f32`) shared across
/// [`crate::dsl::lower_cpu`] and [`crate::dsl::vision_cpu`].
pub const CPU_SIMD_DOT_CPP: &str = r"#define LAMINAR_HAS_SIMD_DOT 1
#if defined(__AVX2__)
[[maybe_unused]] static inline float hsum256_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}
#endif

[[maybe_unused]] static inline float simd_dot_u8_f32(const uint8_t* a, const float* b, int n) {
#if defined(__AVX512F__)
    __m512 acc = _mm512_setzero_ps();
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        __m512 va = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(a + i))));
        acc = _mm512_fmadd_ps(va, _mm512_loadu_ps(b + i), acc);
    }
    float sum = _mm512_reduce_add_ps(acc);
    for (; i < n; ++i) sum += static_cast<float>(a[i]) * b[i];
    return sum;
#elif defined(__AVX2__) && defined(__FMA__)
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        __m128i bytes = _mm_loadu_si128(reinterpret_cast<const __m128i*>(a + i));
        __m256 va0 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(bytes));
        __m256 va1 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(bytes, 8)));
        acc0 = _mm256_fmadd_ps(va0, _mm256_loadu_ps(b + i), acc0);
        acc1 = _mm256_fmadd_ps(va1, _mm256_loadu_ps(b + i + 8), acc1);
    }
    acc0 = _mm256_add_ps(acc0, acc1);
    for (; i + 8 <= n; i += 8) {
        __m256 va = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(a + i))));
        acc0 = _mm256_fmadd_ps(va, _mm256_loadu_ps(b + i), acc0);
    }
    float sum = hsum256_ps(acc0);
    for (; i < n; ++i) sum += static_cast<float>(a[i]) * b[i];
    return sum;
#elif defined(__ARM_NEON) || defined(__aarch64__)
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        uint16x8_t u16 = vmovl_u8(vld1_u8(a + i));
        acc0 = vfmaq_f32(acc0, vcvtq_f32_u32(vmovl_u16(vget_low_u16(u16))), vld1q_f32(b + i));
        acc1 = vfmaq_f32(acc1, vcvtq_f32_u32(vmovl_u16(vget_high_u16(u16))), vld1q_f32(b + i + 4));
    }
    float sum = vaddvq_f32(vaddq_f32(acc0, acc1));
    for (; i < n; ++i) sum += static_cast<float>(a[i]) * b[i];
    return sum;
#else
    float sum = 0.0f;
    for (int i = 0; i < n; ++i) sum += static_cast<float>(a[i]) * b[i];
    return sum;
#endif
}

[[maybe_unused]] static inline void simd_dot4_u8_f32(
    const uint8_t* x0,
    const uint8_t* x1,
    const uint8_t* x2,
    const uint8_t* x3,
    const float* w,
    int n,
    float out[4]
) {
#if defined(__AVX2__) && defined(__FMA__)
    __m256 a0 = _mm256_setzero_ps();
    __m256 a1 = _mm256_setzero_ps();
    __m256 a2 = _mm256_setzero_ps();
    __m256 a3 = _mm256_setzero_ps();
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 vw = _mm256_loadu_ps(w + i);
        __m256 vx0 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(x0 + i))));
        __m256 vx1 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(x1 + i))));
        __m256 vx2 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(x2 + i))));
        __m256 vx3 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(x3 + i))));
        a0 = _mm256_fmadd_ps(vx0, vw, a0);
        a1 = _mm256_fmadd_ps(vx1, vw, a1);
        a2 = _mm256_fmadd_ps(vx2, vw, a2);
        a3 = _mm256_fmadd_ps(vx3, vw, a3);
    }
    __m128 s0 = _mm_add_ps(_mm256_castps256_ps128(a0), _mm256_extractf128_ps(a0, 1));
    __m128 s1 = _mm_add_ps(_mm256_castps256_ps128(a1), _mm256_extractf128_ps(a1, 1));
    __m128 s2 = _mm_add_ps(_mm256_castps256_ps128(a2), _mm256_extractf128_ps(a2, 1));
    __m128 s3 = _mm_add_ps(_mm256_castps256_ps128(a3), _mm256_extractf128_ps(a3, 1));
    __m128 h01 = _mm_hadd_ps(s0, s1);
    __m128 h23 = _mm_hadd_ps(s2, s3);
    __m128 sum = _mm_hadd_ps(h01, h23);
    _mm_storeu_ps(out, sum);
    for (; i < n; ++i) {
        float wf = w[i];
        out[0] += static_cast<float>(x0[i]) * wf;
        out[1] += static_cast<float>(x1[i]) * wf;
        out[2] += static_cast<float>(x2[i]) * wf;
        out[3] += static_cast<float>(x3[i]) * wf;
    }
#else
    out[0] = simd_dot_u8_f32(x0, w, n);
    out[1] = simd_dot_u8_f32(x1, w, n);
    out[2] = simd_dot_u8_f32(x2, w, n);
    out[3] = simd_dot_u8_f32(x3, w, n);
#endif
}

[[maybe_unused]] static inline float simd_dot_f32(const float* a, const float* b, int n) {
#if defined(__AVX512F__)
    __m512 acc = _mm512_setzero_ps();
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        acc = _mm512_fmadd_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i), acc);
    }
    float sum = _mm512_reduce_add_ps(acc);
    for (; i < n; ++i) sum += a[i] * b[i];
    return sum;
#elif defined(__AVX2__) && defined(__FMA__)
    __m256 acc = _mm256_setzero_ps();
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        acc = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc);
    }
    float sum = hsum256_ps(acc);
    for (; i < n; ++i) sum += a[i] * b[i];
    return sum;
#elif defined(__ARM_NEON) || defined(__aarch64__)
    float32x4_t acc = vdupq_n_f32(0.0f);
    int i = 0;
    for (; i + 4 <= n; i += 4) {
        acc = vfmaq_f32(acc, vld1q_f32(a + i), vld1q_f32(b + i));
    }
    float sum = vaddvq_f32(acc);
    for (; i < n; ++i) sum += a[i] * b[i];
    return sum;
#else
    float sum = 0.0f;
    for (int i = 0; i < n; ++i) sum += a[i] * b[i];
    return sum;
#endif
}

[[maybe_unused]] static inline void simd_dot4_f32(
    const float* x0,
    const float* x1,
    const float* x2,
    const float* x3,
    const float* w,
    int n,
    float out[4]
) {
#if defined(__AVX2__) && defined(__FMA__)
    __m256 a0 = _mm256_setzero_ps();
    __m256 a1 = _mm256_setzero_ps();
    __m256 a2 = _mm256_setzero_ps();
    __m256 a3 = _mm256_setzero_ps();
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 vw = _mm256_loadu_ps(w + i);
        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(x0 + i), vw, a0);
        a1 = _mm256_fmadd_ps(_mm256_loadu_ps(x1 + i), vw, a1);
        a2 = _mm256_fmadd_ps(_mm256_loadu_ps(x2 + i), vw, a2);
        a3 = _mm256_fmadd_ps(_mm256_loadu_ps(x3 + i), vw, a3);
    }
    __m128 s0 = _mm_add_ps(_mm256_castps256_ps128(a0), _mm256_extractf128_ps(a0, 1));
    __m128 s1 = _mm_add_ps(_mm256_castps256_ps128(a1), _mm256_extractf128_ps(a1, 1));
    __m128 s2 = _mm_add_ps(_mm256_castps256_ps128(a2), _mm256_extractf128_ps(a2, 1));
    __m128 s3 = _mm_add_ps(_mm256_castps256_ps128(a3), _mm256_extractf128_ps(a3, 1));
    __m128 h01 = _mm_hadd_ps(s0, s1);
    __m128 h23 = _mm_hadd_ps(s2, s3);
    __m128 sum = _mm_hadd_ps(h01, h23);
    _mm_storeu_ps(out, sum);
    for (; i < n; ++i) {
        float wf = w[i];
        out[0] += x0[i] * wf;
        out[1] += x1[i] * wf;
        out[2] += x2[i] * wf;
        out[3] += x3[i] * wf;
    }
#else
    out[0] = simd_dot_f32(x0, w, n);
    out[1] = simd_dot_f32(x1, w, n);
    out[2] = simd_dot_f32(x2, w, n);
    out[3] = simd_dot_f32(x3, w, n);
#endif
}
";

/// Register-blocked CPU `Mr x Nr x K` microkernel atoms (FP32 FMA, 4-row GEMV, and zero-spill
/// inline-asm AVX-VNNI `u8 x i8 -> i32`).
pub const CPU_MMA_MICROKERNELS_CPP: &str = r#"// ============================================================================
// Laminar CPU Microkernel Atoms (CpuMma):
//   - gemv_dot4_f32            : 4-row FMA GEMV reusing x in registers (4x fewer x loads)
//   - gemm_micro_f32_4x16      : AVX2+FMA   Mr=4 x Nr=16 (8 YMM acc, 2x K-unrolled)
//   - gemm_micro_f32_6x32      : AVX-512F   Mr=6 x Nr=32 (12 ZMM acc, 2x K-unrolled)
//   - gemm_micro_f32_4x8       : ARM64 NEON Mr=4 x Nr=8  (8 Q acc, 2x K-unrolled)
//   - gemm_micro_vnni_6x16     : AVX-VNNI   Mr=6 x Nr=16 (12 YMM acc, 0-spill inline asm)
//   - gemm_micro_vnni_12x8     : AVX-VNNI   Mr=12 x Nr=8 (12 YMM acc, 0-spill inline asm)
// ============================================================================

[[maybe_unused]] static inline void gemv_dot4_f32(
    const float* w0,
    const float* w1,
    const float* w2,
    const float* w3,
    const float* x,
    int k,
    float out[4]
) {
#if defined(__AVX512F__)
    __m512 a0 = _mm512_setzero_ps();
    __m512 a1 = _mm512_setzero_ps();
    __m512 a2 = _mm512_setzero_ps();
    __m512 a3 = _mm512_setzero_ps();
    int i = 0;
    for (; i + 16 <= k; i += 16) {
        __m512 xv = _mm512_loadu_ps(x + i);
        a0 = _mm512_fmadd_ps(_mm512_loadu_ps(w0 + i), xv, a0);
        a1 = _mm512_fmadd_ps(_mm512_loadu_ps(w1 + i), xv, a1);
        a2 = _mm512_fmadd_ps(_mm512_loadu_ps(w2 + i), xv, a2);
        a3 = _mm512_fmadd_ps(_mm512_loadu_ps(w3 + i), xv, a3);
    }
    float s0 = _mm512_reduce_add_ps(a0);
    float s1 = _mm512_reduce_add_ps(a1);
    float s2 = _mm512_reduce_add_ps(a2);
    float s3 = _mm512_reduce_add_ps(a3);
    for (; i < k; ++i) {
        float xv = x[i];
        s0 += w0[i] * xv;
        s1 += w1[i] * xv;
        s2 += w2[i] * xv;
        s3 += w3[i] * xv;
    }
    out[0] = s0; out[1] = s1; out[2] = s2; out[3] = s3;
#elif defined(__AVX2__)
    __m256 a0 = _mm256_setzero_ps();
    __m256 a1 = _mm256_setzero_ps();
    __m256 a2 = _mm256_setzero_ps();
    __m256 a3 = _mm256_setzero_ps();
    int i = 0;
    for (; i + 8 <= k; i += 8) {
        __m256 xv = _mm256_loadu_ps(x + i);
        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(w0 + i), xv, a0);
        a1 = _mm256_fmadd_ps(_mm256_loadu_ps(w1 + i), xv, a1);
        a2 = _mm256_fmadd_ps(_mm256_loadu_ps(w2 + i), xv, a2);
        a3 = _mm256_fmadd_ps(_mm256_loadu_ps(w3 + i), xv, a3);
    }
    float s0 = hsum256_ps(a0), s1 = hsum256_ps(a1), s2 = hsum256_ps(a2), s3 = hsum256_ps(a3);
    for (; i < k; ++i) {
        float xv = x[i];
        s0 += w0[i] * xv;
        s1 += w1[i] * xv;
        s2 += w2[i] * xv;
        s3 += w3[i] * xv;
    }
    out[0] = s0; out[1] = s1; out[2] = s2; out[3] = s3;
#elif defined(__ARM_NEON) || defined(__aarch64__)
    float32x4_t a0 = vdupq_n_f32(0.0f);
    float32x4_t a1 = vdupq_n_f32(0.0f);
    float32x4_t a2 = vdupq_n_f32(0.0f);
    float32x4_t a3 = vdupq_n_f32(0.0f);
    int i = 0;
    for (; i + 4 <= k; i += 4) {
        float32x4_t xv = vld1q_f32(x + i);
        a0 = vfmaq_f32(a0, vld1q_f32(w0 + i), xv);
        a1 = vfmaq_f32(a1, vld1q_f32(w1 + i), xv);
        a2 = vfmaq_f32(a2, vld1q_f32(w2 + i), xv);
        a3 = vfmaq_f32(a3, vld1q_f32(w3 + i), xv);
    }
    float s0 = vaddvq_f32(a0), s1 = vaddvq_f32(a1), s2 = vaddvq_f32(a2), s3 = vaddvq_f32(a3);
    for (; i < k; ++i) {
        float xv = x[i];
        s0 += w0[i] * xv;
        s1 += w1[i] * xv;
        s2 += w2[i] * xv;
        s3 += w3[i] * xv;
    }
    out[0] = s0; out[1] = s1; out[2] = s2; out[3] = s3;
#else
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (int i = 0; i < k; ++i) {
        float xv = x[i];
        s0 += w0[i] * xv;
        s1 += w1[i] * xv;
        s2 += w2[i] * xv;
        s3 += w3[i] * xv;
    }
    out[0] = s0; out[1] = s1; out[2] = s2; out[3] = s3;
#endif
}

// CpuAvx2Fma16x4: Mr=4 x Nr=16 FP32 microkernel (8 YMM acc, 2x K-unrolled, zero spills).
// `a` has row stride `lda`; `b_packed` is contiguous [K, 16]; `c_tile` is [4, 16].
[[maybe_unused]] static inline void gemm_micro_f32_4x16(
    const float* a,
    int lda,
    const float* b_packed,
    int k,
    int rm,
    float* c_tile
) {
#if defined(__AVX2__)
    __m256 c00 = _mm256_setzero_ps(), c01 = _mm256_setzero_ps();
    __m256 c10 = _mm256_setzero_ps(), c11 = _mm256_setzero_ps();
    __m256 c20 = _mm256_setzero_ps(), c21 = _mm256_setzero_ps();
    __m256 c30 = _mm256_setzero_ps(), c31 = _mm256_setzero_ps();
    const float* a0 = a;
    const float* a1 = (rm > 1) ? (a + lda) : a;
    const float* a2 = (rm > 2) ? (a + 2 * lda) : a;
    const float* a3 = (rm > 3) ? (a + 3 * lda) : a;
    int kk = 0;
    for (; kk + 1 < k; kk += 2) {
        const float* bp0 = b_packed + static_cast<size_t>(kk) * 16;
        __m256 b0 = _mm256_loadu_ps(bp0);
        __m256 b1 = _mm256_loadu_ps(bp0 + 8);
        __m256 av = _mm256_broadcast_ss(a0 + kk);
        c00 = _mm256_fmadd_ps(av, b0, c00); c01 = _mm256_fmadd_ps(av, b1, c01);
        av = _mm256_broadcast_ss(a1 + kk);
        c10 = _mm256_fmadd_ps(av, b0, c10); c11 = _mm256_fmadd_ps(av, b1, c11);
        av = _mm256_broadcast_ss(a2 + kk);
        c20 = _mm256_fmadd_ps(av, b0, c20); c21 = _mm256_fmadd_ps(av, b1, c21);
        av = _mm256_broadcast_ss(a3 + kk);
        c30 = _mm256_fmadd_ps(av, b0, c30); c31 = _mm256_fmadd_ps(av, b1, c31);

        const float* bp1 = bp0 + 16;
        b0 = _mm256_loadu_ps(bp1);
        b1 = _mm256_loadu_ps(bp1 + 8);
        av = _mm256_broadcast_ss(a0 + kk + 1);
        c00 = _mm256_fmadd_ps(av, b0, c00); c01 = _mm256_fmadd_ps(av, b1, c01);
        av = _mm256_broadcast_ss(a1 + kk + 1);
        c10 = _mm256_fmadd_ps(av, b0, c10); c11 = _mm256_fmadd_ps(av, b1, c11);
        av = _mm256_broadcast_ss(a2 + kk + 1);
        c20 = _mm256_fmadd_ps(av, b0, c20); c21 = _mm256_fmadd_ps(av, b1, c21);
        av = _mm256_broadcast_ss(a3 + kk + 1);
        c30 = _mm256_fmadd_ps(av, b0, c30); c31 = _mm256_fmadd_ps(av, b1, c31);
    }
    if (kk < k) {
        const float* bp = b_packed + static_cast<size_t>(kk) * 16;
        __m256 b0 = _mm256_loadu_ps(bp);
        __m256 b1 = _mm256_loadu_ps(bp + 8);
        __m256 av = _mm256_broadcast_ss(a0 + kk);
        c00 = _mm256_fmadd_ps(av, b0, c00); c01 = _mm256_fmadd_ps(av, b1, c01);
        av = _mm256_broadcast_ss(a1 + kk);
        c10 = _mm256_fmadd_ps(av, b0, c10); c11 = _mm256_fmadd_ps(av, b1, c11);
        av = _mm256_broadcast_ss(a2 + kk);
        c20 = _mm256_fmadd_ps(av, b0, c20); c21 = _mm256_fmadd_ps(av, b1, c21);
        av = _mm256_broadcast_ss(a3 + kk);
        c30 = _mm256_fmadd_ps(av, b0, c30); c31 = _mm256_fmadd_ps(av, b1, c31);
    }
    _mm256_storeu_ps(c_tile +  0, c00); _mm256_storeu_ps(c_tile +  8, c01);
    _mm256_storeu_ps(c_tile + 16, c10); _mm256_storeu_ps(c_tile + 24, c11);
    _mm256_storeu_ps(c_tile + 32, c20); _mm256_storeu_ps(c_tile + 40, c21);
    _mm256_storeu_ps(c_tile + 48, c30); _mm256_storeu_ps(c_tile + 56, c31);
#else
    for (int r = 0; r < rm; ++r) {
        for (int c = 0; c < 16; ++c) c_tile[r * 16 + c] = 0.0f;
        const float* ar = a + static_cast<size_t>(r) * lda;
        for (int kk = 0; kk < k; ++kk) {
            float av = ar[kk];
            const float* bp = b_packed + static_cast<size_t>(kk) * 16;
            for (int c = 0; c < 16; ++c) c_tile[r * 16 + c] += av * bp[c];
        }
    }
#endif
}

// CpuAvx512Fma32x6: Mr=6 x Nr=32 FP32 microkernel (12 ZMM acc, 2x K-unrolled, zero spills).
[[maybe_unused]] static inline void gemm_micro_f32_6x32(
    const float* a,
    int lda,
    const float* b_packed,
    int k,
    int rm,
    float* c_tile
) {
#if defined(__AVX512F__)
    __m512 c00 = _mm512_setzero_ps(), c01 = _mm512_setzero_ps();
    __m512 c10 = _mm512_setzero_ps(), c11 = _mm512_setzero_ps();
    __m512 c20 = _mm512_setzero_ps(), c21 = _mm512_setzero_ps();
    __m512 c30 = _mm512_setzero_ps(), c31 = _mm512_setzero_ps();
    __m512 c40 = _mm512_setzero_ps(), c41 = _mm512_setzero_ps();
    __m512 c50 = _mm512_setzero_ps(), c51 = _mm512_setzero_ps();
    const float* a0 = a;
    const float* a1 = (rm > 1) ? (a + lda) : a;
    const float* a2 = (rm > 2) ? (a + 2 * lda) : a;
    const float* a3 = (rm > 3) ? (a + 3 * lda) : a;
    const float* a4 = (rm > 4) ? (a + 4 * lda) : a;
    const float* a5 = (rm > 5) ? (a + 5 * lda) : a;
    for (int kk = 0; kk < k; ++kk) {
        const float* bp = b_packed + static_cast<size_t>(kk) * 32;
        __m512 b0 = _mm512_loadu_ps(bp);
        __m512 b1 = _mm512_loadu_ps(bp + 16);
        __m512 av = _mm512_set1_ps(a0[kk]);
        c00 = _mm512_fmadd_ps(av, b0, c00); c01 = _mm512_fmadd_ps(av, b1, c01);
        av = _mm512_set1_ps(a1[kk]);
        c10 = _mm512_fmadd_ps(av, b0, c10); c11 = _mm512_fmadd_ps(av, b1, c11);
        av = _mm512_set1_ps(a2[kk]);
        c20 = _mm512_fmadd_ps(av, b0, c20); c21 = _mm512_fmadd_ps(av, b1, c21);
        av = _mm512_set1_ps(a3[kk]);
        c30 = _mm512_fmadd_ps(av, b0, c30); c31 = _mm512_fmadd_ps(av, b1, c31);
        av = _mm512_set1_ps(a4[kk]);
        c40 = _mm512_fmadd_ps(av, b0, c40); c41 = _mm512_fmadd_ps(av, b1, c41);
        av = _mm512_set1_ps(a5[kk]);
        c50 = _mm512_fmadd_ps(av, b0, c50); c51 = _mm512_fmadd_ps(av, b1, c51);
    }
    _mm512_storeu_ps(c_tile +   0, c00); _mm512_storeu_ps(c_tile +  16, c01);
    _mm512_storeu_ps(c_tile +  32, c10); _mm512_storeu_ps(c_tile +  48, c11);
    _mm512_storeu_ps(c_tile +  64, c20); _mm512_storeu_ps(c_tile +  80, c21);
    _mm512_storeu_ps(c_tile +  96, c30); _mm512_storeu_ps(c_tile + 112, c31);
    _mm512_storeu_ps(c_tile + 128, c40); _mm512_storeu_ps(c_tile + 144, c41);
    _mm512_storeu_ps(c_tile + 160, c50); _mm512_storeu_ps(c_tile + 176, c51);
#else
    for (int r = 0; r < rm; ++r) {
        for (int c = 0; c < 32; ++c) c_tile[r * 32 + c] = 0.0f;
        const float* ar = a + static_cast<size_t>(r) * lda;
        for (int kk = 0; kk < k; ++kk) {
            float av = ar[kk];
            const float* bp = b_packed + static_cast<size_t>(kk) * 32;
            for (int c = 0; c < 32; ++c) c_tile[r * 32 + c] += av * bp[c];
        }
    }
#endif
}

// CpuNeonFma8x4: Mr=4 x Nr=8 FP32 microkernel (8 NEON Q acc, 2x K-unrolled, zero spills).
[[maybe_unused]] static inline void gemm_micro_f32_4x8(
    const float* a,
    int lda,
    const float* b_packed,
    int k,
    int rm,
    float* c_tile
) {
#if defined(__ARM_NEON) || defined(__aarch64__)
    float32x4_t c00 = vdupq_n_f32(0.0f), c01 = vdupq_n_f32(0.0f);
    float32x4_t c10 = vdupq_n_f32(0.0f), c11 = vdupq_n_f32(0.0f);
    float32x4_t c20 = vdupq_n_f32(0.0f), c21 = vdupq_n_f32(0.0f);
    float32x4_t c30 = vdupq_n_f32(0.0f), c31 = vdupq_n_f32(0.0f);
    const float* a0 = a;
    const float* a1 = (rm > 1) ? (a + lda) : a;
    const float* a2 = (rm > 2) ? (a + 2 * lda) : a;
    const float* a3 = (rm > 3) ? (a + 3 * lda) : a;
    int kk = 0;
    for (; kk + 1 < k; kk += 2) {
        const float* bp0 = b_packed + static_cast<size_t>(kk) * 8;
        float32x4_t b0 = vld1q_f32(bp0);
        float32x4_t b1 = vld1q_f32(bp0 + 4);
        c00 = vfmaq_n_f32(c00, b0, a0[kk]); c01 = vfmaq_n_f32(c01, b1, a0[kk]);
        c10 = vfmaq_n_f32(c10, b0, a1[kk]); c11 = vfmaq_n_f32(c11, b1, a1[kk]);
        c20 = vfmaq_n_f32(c20, b0, a2[kk]); c21 = vfmaq_n_f32(c21, b1, a2[kk]);
        c30 = vfmaq_n_f32(c30, b0, a3[kk]); c31 = vfmaq_n_f32(c31, b1, a3[kk]);

        const float* bp1 = bp0 + 8;
        b0 = vld1q_f32(bp1);
        b1 = vld1q_f32(bp1 + 4);
        c00 = vfmaq_n_f32(c00, b0, a0[kk + 1]); c01 = vfmaq_n_f32(c01, b1, a0[kk + 1]);
        c10 = vfmaq_n_f32(c10, b0, a1[kk + 1]); c11 = vfmaq_n_f32(c11, b1, a1[kk + 1]);
        c20 = vfmaq_n_f32(c20, b0, a2[kk + 1]); c21 = vfmaq_n_f32(c21, b1, a2[kk + 1]);
        c30 = vfmaq_n_f32(c30, b0, a3[kk + 1]); c31 = vfmaq_n_f32(c31, b1, a3[kk + 1]);
    }
    if (kk < k) {
        const float* bp = b_packed + static_cast<size_t>(kk) * 8;
        float32x4_t b0 = vld1q_f32(bp);
        float32x4_t b1 = vld1q_f32(bp + 4);
        c00 = vfmaq_n_f32(c00, b0, a0[kk]); c01 = vfmaq_n_f32(c01, b1, a0[kk]);
        c10 = vfmaq_n_f32(c10, b0, a1[kk]); c11 = vfmaq_n_f32(c11, b1, a1[kk]);
        c20 = vfmaq_n_f32(c20, b0, a2[kk]); c21 = vfmaq_n_f32(c21, b1, a2[kk]);
        c30 = vfmaq_n_f32(c30, b0, a3[kk]); c31 = vfmaq_n_f32(c31, b1, a3[kk]);
    }
    vst1q_f32(c_tile +  0, c00); vst1q_f32(c_tile +  4, c01);
    vst1q_f32(c_tile +  8, c10); vst1q_f32(c_tile + 12, c11);
    vst1q_f32(c_tile + 16, c20); vst1q_f32(c_tile + 20, c21);
    vst1q_f32(c_tile + 24, c30); vst1q_f32(c_tile + 28, c31);
#else
    for (int r = 0; r < rm; ++r) {
        for (int c = 0; c < 8; ++c) c_tile[r * 8 + c] = 0.0f;
        const float* ar = a + static_cast<size_t>(r) * lda;
        for (int kk = 0; kk < k; ++kk) {
            float av = ar[kk];
            const float* bp = b_packed + static_cast<size_t>(kk) * 8;
            for (int c = 0; c < 8; ++c) c_tile[r * 8 + c] += av * bp[c];
        }
    }
#endif
}

struct GemmVnniAsmArgs {
    const uint8_t* a_ptr;
    int64_t lda;
    const int8_t* b_ptr;
    int64_t k_bytes;
    int32_t* out;
    int64_t b_stride;
};

#if defined(__x86_64__) && (defined(__AVXVNNI__) || defined(__AVX512VNNI__))
// CpuAvx2Vnni16x6: zero-spill register-pinned x86_64 AVX-VNNI Mr=6 x Nr=16 (2x kg-unrolled).
// `a` is [6, lda] u8, `b_packed` is [k_bytes/4, 2, 8, 4] i8 (64 bytes per kg step), `out` is [6, 16] i32.
[[gnu::always_inline]]
[[maybe_unused]] static inline void gemm_vnni_6x16_asm_impl(const GemmVnniAsmArgs* args) {
    asm volatile(
        "vpxor %%ymm4,  %%ymm4,  %%ymm4\n\t"
        "vpxor %%ymm5,  %%ymm5,  %%ymm5\n\t"
        "vpxor %%ymm6,  %%ymm6,  %%ymm6\n\t"
        "vpxor %%ymm7,  %%ymm7,  %%ymm7\n\t"
        "vpxor %%ymm8,  %%ymm8,  %%ymm8\n\t"
        "vpxor %%ymm9,  %%ymm9,  %%ymm9\n\t"
        "vpxor %%ymm10, %%ymm10, %%ymm10\n\t"
        "vpxor %%ymm11, %%ymm11, %%ymm11\n\t"
        "vpxor %%ymm12, %%ymm12, %%ymm12\n\t"
        "vpxor %%ymm13, %%ymm13, %%ymm13\n\t"
        "vpxor %%ymm14, %%ymm14, %%ymm14\n\t"
        "vpxor %%ymm15, %%ymm15, %%ymm15\n\t"
        "mov 0(%[a]),  %%r9\n\t"                 // r9  = a_ptr (row 0)
        "mov 8(%[a]),  %%rdx\n\t"                // rdx = lda
        "mov 16(%[a]), %%r8\n\t"                 // r8  = b_ptr
        "mov 24(%[a]), %%r11\n\t"                // r11 = k_bytes (multiple of 4)
        "lea (%%r9, %%rdx, 2), %%r10\n\t"
        "add %%rdx, %%r10\n\t"                   // r10 = row 3
        "cmp $8, %%r11\n\t"
        "jl 2f\n\t"
        "1:\n\t"                                 // HOT 2x-unrolled kg loop (24 vpdpbusd/iter, 0 spills!)
        "vmovdqu 0(%%r8),  %%ymm0\n\t"
        "vmovdqu 32(%%r8), %%ymm1\n\t"
        "vpbroadcastd 0(%%r9), %%ymm2\n\t"
        "vpbroadcastd 0(%%r9, %%rdx, 1), %%ymm3\n\t"
        "%{vex%} vpdpbusd %%ymm0, %%ymm2, %%ymm4\n\t"
        "%{vex%} vpdpbusd %%ymm1, %%ymm2, %%ymm5\n\t"
        "vpbroadcastd 0(%%r9, %%rdx, 2), %%ymm2\n\t"
        "%{vex%} vpdpbusd %%ymm0, %%ymm3, %%ymm6\n\t"
        "%{vex%} vpdpbusd %%ymm1, %%ymm3, %%ymm7\n\t"
        "vpbroadcastd 0(%%r10), %%ymm3\n\t"
        "%{vex%} vpdpbusd %%ymm0, %%ymm2, %%ymm8\n\t"
        "%{vex%} vpdpbusd %%ymm1, %%ymm2, %%ymm9\n\t"
        "vpbroadcastd 0(%%r10, %%rdx, 1), %%ymm2\n\t"
        "%{vex%} vpdpbusd %%ymm0, %%ymm3, %%ymm10\n\t"
        "%{vex%} vpdpbusd %%ymm1, %%ymm3, %%ymm11\n\t"
        "vpbroadcastd 0(%%r10, %%rdx, 2), %%ymm3\n\t"
        "%{vex%} vpdpbusd %%ymm0, %%ymm2, %%ymm12\n\t"
        "%{vex%} vpdpbusd %%ymm1, %%ymm2, %%ymm13\n\t"
        "%{vex%} vpdpbusd %%ymm0, %%ymm3, %%ymm14\n\t"
        "%{vex%} vpdpbusd %%ymm1, %%ymm3, %%ymm15\n\t"
        "vmovdqu 64(%%r8), %%ymm0\n\t"
        "vmovdqu 96(%%r8), %%ymm1\n\t"
        "add $128, %%r8\n\t"
        "vpbroadcastd 4(%%r9), %%ymm2\n\t"
        "vpbroadcastd 4(%%r9, %%rdx, 1), %%ymm3\n\t"
        "%{vex%} vpdpbusd %%ymm0, %%ymm2, %%ymm4\n\t"
        "%{vex%} vpdpbusd %%ymm1, %%ymm2, %%ymm5\n\t"
        "vpbroadcastd 4(%%r9, %%rdx, 2), %%ymm2\n\t"
        "%{vex%} vpdpbusd %%ymm0, %%ymm3, %%ymm6\n\t"
        "%{vex%} vpdpbusd %%ymm1, %%ymm3, %%ymm7\n\t"
        "vpbroadcastd 4(%%r10), %%ymm3\n\t"
        "%{vex%} vpdpbusd %%ymm0, %%ymm2, %%ymm8\n\t"
        "%{vex%} vpdpbusd %%ymm1, %%ymm2, %%ymm9\n\t"
        "vpbroadcastd 4(%%r10, %%rdx, 1), %%ymm2\n\t"
        "%{vex%} vpdpbusd %%ymm0, %%ymm3, %%ymm10\n\t"
        "%{vex%} vpdpbusd %%ymm1, %%ymm3, %%ymm11\n\t"
        "vpbroadcastd 4(%%r10, %%rdx, 2), %%ymm3\n\t"
        "%{vex%} vpdpbusd %%ymm0, %%ymm2, %%ymm12\n\t"
        "%{vex%} vpdpbusd %%ymm1, %%ymm2, %%ymm13\n\t"
        "%{vex%} vpdpbusd %%ymm0, %%ymm3, %%ymm14\n\t"
        "%{vex%} vpdpbusd %%ymm1, %%ymm3, %%ymm15\n\t"
        "add $8, %%r9\n\t"
        "add $8, %%r10\n\t"
        "sub $8, %%r11\n\t"
        "cmp $8, %%r11\n\t"
        "jge 1b\n\t"
        "2:\n\t"
        "test %%r11, %%r11\n\t"
        "jz 3f\n\t"
        "vmovdqu 0(%%r8),  %%ymm0\n\t"
        "vmovdqu 32(%%r8), %%ymm1\n\t"
        "vpbroadcastd 0(%%r9), %%ymm2\n\t"
        "vpbroadcastd 0(%%r9, %%rdx, 1), %%ymm3\n\t"
        "%{vex%} vpdpbusd %%ymm0, %%ymm2, %%ymm4\n\t"
        "%{vex%} vpdpbusd %%ymm1, %%ymm2, %%ymm5\n\t"
        "vpbroadcastd 0(%%r9, %%rdx, 2), %%ymm2\n\t"
        "%{vex%} vpdpbusd %%ymm0, %%ymm3, %%ymm6\n\t"
        "%{vex%} vpdpbusd %%ymm1, %%ymm3, %%ymm7\n\t"
        "vpbroadcastd 0(%%r10), %%ymm3\n\t"
        "%{vex%} vpdpbusd %%ymm0, %%ymm2, %%ymm8\n\t"
        "%{vex%} vpdpbusd %%ymm1, %%ymm2, %%ymm9\n\t"
        "vpbroadcastd 0(%%r10, %%rdx, 1), %%ymm2\n\t"
        "%{vex%} vpdpbusd %%ymm0, %%ymm3, %%ymm10\n\t"
        "%{vex%} vpdpbusd %%ymm1, %%ymm3, %%ymm11\n\t"
        "vpbroadcastd 0(%%r10, %%rdx, 2), %%ymm3\n\t"
        "%{vex%} vpdpbusd %%ymm0, %%ymm2, %%ymm12\n\t"
        "%{vex%} vpdpbusd %%ymm1, %%ymm2, %%ymm13\n\t"
        "%{vex%} vpdpbusd %%ymm0, %%ymm3, %%ymm14\n\t"
        "%{vex%} vpdpbusd %%ymm1, %%ymm3, %%ymm15\n\t"
        "3:\n\t"
        "mov 32(%[a]), %%rax\n\t"
        "vmovdqu %%ymm4,    0(%%rax)\n\t"
        "vmovdqu %%ymm5,   32(%%rax)\n\t"
        "vmovdqu %%ymm6,   64(%%rax)\n\t"
        "vmovdqu %%ymm7,   96(%%rax)\n\t"
        "vmovdqu %%ymm8,  128(%%rax)\n\t"
        "vmovdqu %%ymm9,  160(%%rax)\n\t"
        "vmovdqu %%ymm10, 192(%%rax)\n\t"
        "vmovdqu %%ymm11, 224(%%rax)\n\t"
        "vmovdqu %%ymm12, 256(%%rax)\n\t"
        "vmovdqu %%ymm13, 288(%%rax)\n\t"
        "vmovdqu %%ymm14, 320(%%rax)\n\t"
        "vmovdqu %%ymm15, 352(%%rax)\n\t"
        :
        : [a] "r"(args)
        : "rax", "rdx", "r8", "r9", "r10", "r11",
          "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7",
          "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15",
          "cc", "memory"
    );
}

// CpuAvx2Vnni8x12: zero-spill register-pinned x86_64 AVX-VNNI Mr=12 x Nr=8 exact tail.
[[gnu::always_inline]]
[[maybe_unused]] static inline void gemm_vnni_12x8_asm_impl(const GemmVnniAsmArgs* args) {
    asm volatile(
        "vpxor %%ymm4,  %%ymm4,  %%ymm4\n\t"
        "vpxor %%ymm5,  %%ymm5,  %%ymm5\n\t"
        "vpxor %%ymm6,  %%ymm6,  %%ymm6\n\t"
        "vpxor %%ymm7,  %%ymm7,  %%ymm7\n\t"
        "vpxor %%ymm8,  %%ymm8,  %%ymm8\n\t"
        "vpxor %%ymm9,  %%ymm9,  %%ymm9\n\t"
        "vpxor %%ymm10, %%ymm10, %%ymm10\n\t"
        "vpxor %%ymm11, %%ymm11, %%ymm11\n\t"
        "vpxor %%ymm12, %%ymm12, %%ymm12\n\t"
        "vpxor %%ymm13, %%ymm13, %%ymm13\n\t"
        "vpxor %%ymm14, %%ymm14, %%ymm14\n\t"
        "vpxor %%ymm15, %%ymm15, %%ymm15\n\t"
        "mov 0(%[a]),  %%r9\n\t"                 // r9  = row 0
        "mov 8(%[a]),  %%rdx\n\t"                // rdx = lda
        "mov 16(%[a]), %%r8\n\t"                 // r8  = b_ptr
        "mov 24(%[a]), %%r11\n\t"                // r11 = k_bytes
        "mov 40(%[a]), %%rsi\n\t"                // rsi = b_stride (32 or 64)
        "lea (%%r9, %%rdx, 2), %%r10\n\t"
        "add %%rdx, %%r10\n\t"                   // r10 = row 3
        "lea (%%r10, %%rdx, 2), %%rax\n\t"
        "add %%rdx, %%rax\n\t"                   // rax = row 6
        "lea (%%rax, %%rdx, 2), %%rcx\n\t"
        "add %%rdx, %%rcx\n\t"                   // rcx = row 9
        "test %%r11, %%r11\n\t"
        "jz 2f\n\t"
        "1:\n\t"
        "vmovdqu 0(%%r8), %%ymm0\n\t"
        "add %%rsi, %%r8\n\t"
        "vpbroadcastd 0(%%r9), %%ymm2\n\t"
        "%{vex%} vpdpbusd %%ymm0, %%ymm2, %%ymm4\n\t"
        "vpbroadcastd 0(%%r9, %%rdx, 1), %%ymm2\n\t"
        "%{vex%} vpdpbusd %%ymm0, %%ymm2, %%ymm5\n\t"
        "vpbroadcastd 0(%%r9, %%rdx, 2), %%ymm2\n\t"
        "%{vex%} vpdpbusd %%ymm0, %%ymm2, %%ymm6\n\t"
        "vpbroadcastd 0(%%r10), %%ymm2\n\t"
        "%{vex%} vpdpbusd %%ymm0, %%ymm2, %%ymm7\n\t"
        "vpbroadcastd 0(%%r10, %%rdx, 1), %%ymm2\n\t"
        "%{vex%} vpdpbusd %%ymm0, %%ymm2, %%ymm8\n\t"
        "vpbroadcastd 0(%%r10, %%rdx, 2), %%ymm2\n\t"
        "%{vex%} vpdpbusd %%ymm0, %%ymm2, %%ymm9\n\t"
        "vpbroadcastd 0(%%rax), %%ymm2\n\t"
        "%{vex%} vpdpbusd %%ymm0, %%ymm2, %%ymm10\n\t"
        "vpbroadcastd 0(%%rax, %%rdx, 1), %%ymm2\n\t"
        "%{vex%} vpdpbusd %%ymm0, %%ymm2, %%ymm11\n\t"
        "vpbroadcastd 0(%%rax, %%rdx, 2), %%ymm2\n\t"
        "%{vex%} vpdpbusd %%ymm0, %%ymm2, %%ymm12\n\t"
        "vpbroadcastd 0(%%rcx), %%ymm2\n\t"
        "%{vex%} vpdpbusd %%ymm0, %%ymm2, %%ymm13\n\t"
        "vpbroadcastd 0(%%rcx, %%rdx, 1), %%ymm2\n\t"
        "%{vex%} vpdpbusd %%ymm0, %%ymm2, %%ymm14\n\t"
        "vpbroadcastd 0(%%rcx, %%rdx, 2), %%ymm2\n\t"
        "%{vex%} vpdpbusd %%ymm0, %%ymm2, %%ymm15\n\t"
        "add $4, %%r9\n\t"
        "add $4, %%r10\n\t"
        "add $4, %%rax\n\t"
        "add $4, %%rcx\n\t"
        "sub $4, %%r11\n\t"
        "jnz 1b\n\t"
        "2:\n\t"
        "mov 32(%[a]), %%rax\n\t"
        "vmovdqu %%ymm4,    0(%%rax)\n\t"
        "vmovdqu %%ymm5,   32(%%rax)\n\t"
        "vmovdqu %%ymm6,   64(%%rax)\n\t"
        "vmovdqu %%ymm7,   96(%%rax)\n\t"
        "vmovdqu %%ymm8,  128(%%rax)\n\t"
        "vmovdqu %%ymm9,  160(%%rax)\n\t"
        "vmovdqu %%ymm10, 192(%%rax)\n\t"
        "vmovdqu %%ymm11, 224(%%rax)\n\t"
        "vmovdqu %%ymm12, 256(%%rax)\n\t"
        "vmovdqu %%ymm13, 288(%%rax)\n\t"
        "vmovdqu %%ymm14, 320(%%rax)\n\t"
        "vmovdqu %%ymm15, 352(%%rax)\n\t"
        :
        : [a] "r"(args)
        : "rax", "rcx", "rdx", "rsi", "r8", "r9", "r10", "r11",
          "ymm0", "ymm2", "ymm4", "ymm5", "ymm6", "ymm7",
          "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15",
          "cc", "memory"
    );
}
#endif

#if defined(__x86_64__) && defined(__AVXVNNI__)
#define LAMINAR_VNNI_TARGET __attribute__((target("avx2,fma,avxvnni")))
#elif defined(__x86_64__) && defined(__AVX512VNNI__)
#define LAMINAR_VNNI_TARGET __attribute__((target("avx512f,avx512vl,avx512vnni,fma")))
#else
#define LAMINAR_VNNI_TARGET
#endif

// Portable wrapper for CpuAvx2Vnni16x6 (uses hardware vpdpbusd asm when available, AVX2
// vpmaddubsw/vpmaddwd or scalar fallback otherwise). `a` is [rm, lda] u8 (padded to k_pad % 4 == 0).
[[gnu::noinline]]
LAMINAR_VNNI_TARGET [[maybe_unused]] static void gemm_micro_vnni_6x16(
    const uint8_t* a,
    int lda,
    const int8_t* b_packed,
    int k_pad,
    int rm,
    int32_t* c_tile
) {
#if defined(__x86_64__) && (defined(__AVXVNNI__) || defined(__AVX512VNNI__))
    if (rm == 6) {
        GemmVnniAsmArgs args{a, lda, b_packed, k_pad, c_tile, 64};
        gemm_vnni_6x16_asm_impl(&args);
        return;
    }
    const int kg_n = k_pad >> 2;
    for (int r = 0; r < rm; ++r) {
        __m256i a0 = _mm256_setzero_si256();
        __m256i a1 = _mm256_setzero_si256();
        const uint8_t* ar = a + static_cast<size_t>(r) * lda;
        const int8_t* bp = b_packed;
        for (int kg = 0; kg < kg_n; ++kg, bp += 64) {
            int32_t av4;
            std::memcpy(&av4, ar + kg * 4, 4);
            __m256i av = _mm256_set1_epi32(av4);
            a0 = _mm256_dpbusd_epi32(a0, av, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp)));
            a1 = _mm256_dpbusd_epi32(a1, av, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp + 32)));
        }
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(c_tile + r * 16), a0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(c_tile + r * 16 + 8), a1);
    }
#elif defined(__AVX2__)
    const __m256i ones16 = _mm256_set1_epi16(1);
    const int kg_n = k_pad >> 2;
    for (int r = 0; r < rm; ++r) {
        __m256i a0 = _mm256_setzero_si256();
        __m256i a1 = _mm256_setzero_si256();
        const uint8_t* ar = a + static_cast<size_t>(r) * lda;
        const int8_t* bp = b_packed;
        for (int kg = 0; kg < kg_n; ++kg, bp += 64) {
            int32_t av4;
            std::memcpy(&av4, ar + kg * 4, 4);
            __m256i av = _mm256_set1_epi32(av4);
            __m256i p0 = _mm256_maddubs_epi16(av, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp)));
            __m256i p1 = _mm256_maddubs_epi16(av, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp + 32)));
            a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(p0, ones16));
            a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(p1, ones16));
        }
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(c_tile + r * 16), a0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(c_tile + r * 16 + 8), a1);
    }
#else
    const int kg_n = k_pad >> 2;
    for (int r = 0; r < rm; ++r) {
        for (int c = 0; c < 16; ++c) c_tile[r * 16 + c] = 0;
        const uint8_t* ar = a + static_cast<size_t>(r) * lda;
        for (int kg = 0; kg < kg_n; ++kg) {
            const int8_t* bp = b_packed + static_cast<size_t>(kg) * 64;
            for (int half = 0; half < 2; ++half) {
                for (int ol = 0; ol < 8; ++ol) {
                    int32_t acc = c_tile[r * 16 + half * 8 + ol];
                    for (int sub = 0; sub < 4; ++sub) {
                        acc += static_cast<int32_t>(ar[kg * 4 + sub]) *
                               static_cast<int32_t>(bp[half * 32 + ol * 4 + sub]);
                    }
                    c_tile[r * 16 + half * 8 + ol] = acc;
                }
            }
        }
    }
#endif
}

// Portable wrapper for CpuAvx2Vnni8x12 (`b_packed` stride `b_stride` = 32 bytes for 8-col panels).
[[gnu::noinline]]
LAMINAR_VNNI_TARGET [[maybe_unused]] static void gemm_micro_vnni_12x8(
    const uint8_t* a,
    int lda,
    const int8_t* b_packed,
    int k_pad,
    int rm,
    int32_t* c_tile,
    int b_stride = 32
) {
#if defined(__x86_64__) && (defined(__AVXVNNI__) || defined(__AVX512VNNI__))
    if (rm == 12) {
        GemmVnniAsmArgs args{a, lda, b_packed, k_pad, c_tile, b_stride};
        gemm_vnni_12x8_asm_impl(&args);
        return;
    }
    const int kg_n = k_pad >> 2;
    for (int r = 0; r < rm; ++r) {
        __m256i a0 = _mm256_setzero_si256();
        const uint8_t* ar = a + static_cast<size_t>(r) * lda;
        const int8_t* bp = b_packed;
        for (int kg = 0; kg < kg_n; ++kg, bp += b_stride) {
            int32_t av4;
            std::memcpy(&av4, ar + kg * 4, 4);
            __m256i av = _mm256_set1_epi32(av4);
            a0 = _mm256_dpbusd_epi32(a0, av, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp)));
        }
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(c_tile + r * 8), a0);
    }
#elif defined(__AVX2__)
    const __m256i ones16 = _mm256_set1_epi16(1);
    const int kg_n = k_pad >> 2;
    for (int r = 0; r < rm; ++r) {
        __m256i a0 = _mm256_setzero_si256();
        const uint8_t* ar = a + static_cast<size_t>(r) * lda;
        const int8_t* bp = b_packed;
        for (int kg = 0; kg < kg_n; ++kg, bp += b_stride) {
            int32_t av4;
            std::memcpy(&av4, ar + kg * 4, 4);
            __m256i av = _mm256_set1_epi32(av4);
            __m256i p0 = _mm256_maddubs_epi16(av, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp)));
            a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(p0, ones16));
        }
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(c_tile + r * 8), a0);
    }
#else
    const int kg_n = k_pad >> 2;
    for (int r = 0; r < rm; ++r) {
        for (int c = 0; c < 8; ++c) c_tile[r * 8 + c] = 0;
        const uint8_t* ar = a + static_cast<size_t>(r) * lda;
        for (int kg = 0; kg < kg_n; ++kg) {
            const int8_t* bp = b_packed + static_cast<size_t>(kg) * b_stride;
            for (int ol = 0; ol < 8; ++ol) {
                int32_t acc = c_tile[r * 8 + ol];
                for (int sub = 0; sub < 4; ++sub) {
                    acc += static_cast<int32_t>(ar[kg * 4 + sub]) *
                           static_cast<int32_t>(bp[ol * 4 + sub]);
                }
                c_tile[r * 8 + ol] = acc;
            }
        }
    }
#endif
}

// Fast 256-bit AVX2 saturating f32 -> u8 pack stores (16-ch and 8-ch) used by `lower_cpu.rs`
// `ContractSpec` epilogues so GCC vectorizes arbitrary `.lam` float epilogue DAGs at full 256-bit
// YMM width without mixed-width `uint8_t*` aliasing stalls.
[[gnu::always_inline]]
[[maybe_unused]] static inline void store_f32x16_to_u8(const float* __restrict__ f, uint8_t* __restrict__ dst) {
#if defined(__AVX2__)
    const __m256 v255 = _mm256_set1_ps(255.0f);
    __m256 f0 = _mm256_min_ps(_mm256_loadu_ps(f), v255);
    __m256 f1 = _mm256_min_ps(_mm256_loadu_ps(f + 8), v255);
    __m256i p16 = _mm256_permute4x64_epi64(
        _mm256_packus_epi32(_mm256_cvtps_epi32(f0), _mm256_cvtps_epi32(f1)), 0xD8);
    __m128i p8 = _mm_packus_epi16(_mm256_castsi256_si128(p16), _mm256_extracti128_si256(p16, 1));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst), p8);
#else
    for (int i = 0; i < 16; ++i) {
        float q = (f[i] > 0.0f) ? f[i] : 0.0f;
        q = (q < 255.0f) ? q : 255.0f;
        dst[i] = static_cast<uint8_t>(q + 0.5f);
    }
#endif
}

[[gnu::always_inline]]
[[maybe_unused]] static inline void store_f32x8_to_u8(const float* __restrict__ f, uint8_t* __restrict__ dst) {
#if defined(__AVX2__)
    const __m256 v255 = _mm256_set1_ps(255.0f);
    __m256 f0 = _mm256_min_ps(_mm256_loadu_ps(f), v255);
    __m256i q0 = _mm256_cvtps_epi32(f0);
    __m256i p16 = _mm256_permute4x64_epi64(_mm256_packus_epi32(q0, q0), 0xD8);
    __m128i p8 = _mm_packus_epi16(_mm256_castsi256_si128(p16), _mm256_castsi256_si128(p16));
    _mm_storel_epi64(reinterpret_cast<__m128i*>(dst), p8);
#else
    for (int i = 0; i < 8; ++i) {
        float q = (f[i] > 0.0f) ? f[i] : 0.0f;
        q = (q < 255.0f) ? q : 255.0f;
        dst[i] = static_cast<uint8_t>(q + 0.5f);
    }
#endif
}
"#;

/// Shared zero-spill register-pinned x86_64 AVX-VNNI direct-spatial 2D convolution microkernels
/// (`vnni_accum_16x6_asm`, `stem_vnni_accum_16x6_asm`, `vnni_accum_8x12_asm`), embedded by both
/// [`crate::dsl::lower_cpu`] and [`crate::dsl::vision_cpu`].
pub const CPU_VNNI_SPATIAL_ASM_CPP: &str = r#"#if defined(__AVXVNNI__) && defined(__x86_64__)
struct VnniAsmArgs {
    const uint8_t* const* rows;
    int64_t ks;
    int64_t ix0b;
    int64_t icp;
    int64_t xs;
    int64_t ic4b;
    int64_t wtb;
    const int8_t* wp;
    __m256i* out;
};

// Zero-spill register-pinned x86_64 AVX-VNNI OC_BLK=16 x OW_BLK=6 direct-spatial accumulator
// (2x ig-unrolled with alternating ymm2/ymm3 broadcasts, 0 inner-loop YMM spills).
[[gnu::always_inline]]
[[maybe_unused]] static inline void vnni_accum_16x6_asm(const VnniAsmArgs* args) {
    asm volatile(
        "vpxor %%ymm4,  %%ymm4,  %%ymm4\n\t"
        "vpxor %%ymm5,  %%ymm5,  %%ymm5\n\t"
        "vpxor %%ymm6,  %%ymm6,  %%ymm6\n\t"
        "vpxor %%ymm7,  %%ymm7,  %%ymm7\n\t"
        "vpxor %%ymm8,  %%ymm8,  %%ymm8\n\t"
        "vpxor %%ymm9,  %%ymm9,  %%ymm9\n\t"
        "vpxor %%ymm10, %%ymm10, %%ymm10\n\t"
        "vpxor %%ymm11, %%ymm11, %%ymm11\n\t"
        "vpxor %%ymm12, %%ymm12, %%ymm12\n\t"
        "vpxor %%ymm13, %%ymm13, %%ymm13\n\t"
        "vpxor %%ymm14, %%ymm14, %%ymm14\n\t"
        "vpxor %%ymm15, %%ymm15, %%ymm15\n\t"
        "mov 56(%[a]), %%r8\n\t"
        "mov 32(%[a]), %%rdx\n\t"
        "xor %%rcx, %%rcx\n\t"
        "1:\n\t"
        "mov 0(%[a]), %%rax\n\t"
        "mov (%%rax, %%rcx, 8), %%rsi\n\t"
        "test %%rsi, %%rsi\n\t"
        "jz 4f\n\t"
        "add 16(%[a]), %%rsi\n\t"
        "mov 8(%[a]), %%rdi\n\t"
        "2:\n\t"
        "mov %%rsi, %%r9\n\t"
        "lea (%%rsi, %%rdx, 2), %%r10\n\t"
        "add %%rdx, %%r10\n\t"
        "mov 40(%[a]), %%r11\n\t"
        "cmp $8, %%r11\n\t"
        "jl 6f\n\t"
        "3:\n\t"
        "vmovdqu 0(%%r8), %%ymm0\n\t"
        "vmovdqu 32(%%r8), %%ymm1\n\t"
        "vpbroadcastd 0(%%r9), %%ymm2\n\t"
        "vpbroadcastd 0(%%r9, %%rdx, 1), %%ymm3\n\t"
        "%{vex%} vpdpbusd %%ymm0, %%ymm2, %%ymm4\n\t"
        "%{vex%} vpdpbusd %%ymm1, %%ymm2, %%ymm5\n\t"
        "vpbroadcastd 0(%%r9, %%rdx, 2), %%ymm2\n\t"
        "%{vex%} vpdpbusd %%ymm0, %%ymm3, %%ymm6\n\t"
        "%{vex%} vpdpbusd %%ymm1, %%ymm3, %%ymm7\n\t"
        "vpbroadcastd 0(%%r10), %%ymm3\n\t"
        "%{vex%} vpdpbusd %%ymm0, %%ymm2, %%ymm8\n\t"
        "%{vex%} vpdpbusd %%ymm1, %%ymm2, %%ymm9\n\t"
        "vpbroadcastd 0(%%r10, %%rdx, 1), %%ymm2\n\t"
        "%{vex%} vpdpbusd %%ymm0, %%ymm3, %%ymm10\n\t"
        "%{vex%} vpdpbusd %%ymm1, %%ymm3, %%ymm11\n\t"
        "vpbroadcastd 0(%%r10, %%rdx, 2), %%ymm3\n\t"
        "%{vex%} vpdpbusd %%ymm0, %%ymm2, %%ymm12\n\t"
        "%{vex%} vpdpbusd %%ymm1, %%ymm2, %%ymm13\n\t"
        "%{vex%} vpdpbusd %%ymm0, %%ymm3, %%ymm14\n\t"
        "%{vex%} vpdpbusd %%ymm1, %%ymm3, %%ymm15\n\t"
        "vmovdqu 64(%%r8), %%ymm0\n\t"
        "vmovdqu 96(%%r8), %%ymm1\n\t"
        "add $128, %%r8\n\t"
        "vpbroadcastd 4(%%r9), %%ymm2\n\t"
        "vpbroadcastd 4(%%r9, %%rdx, 1), %%ymm3\n\t"
        "%{vex%} vpdpbusd %%ymm0, %%ymm2, %%ymm4\n\t"
        "%{vex%} vpdpbusd %%ymm1, %%ymm2, %%ymm5\n\t"
        "vpbroadcastd 4(%%r9, %%rdx, 2), %%ymm2\n\t"
        "%{vex%} vpdpbusd %%ymm0, %%ymm3, %%ymm6\n\t"
        "%{vex%} vpdpbusd %%ymm1, %%ymm3, %%ymm7\n\t"
        "vpbroadcastd 4(%%r10), %%ymm3\n\t"
        "%{vex%} vpdpbusd %%ymm0, %%ymm2, %%ymm8\n\t"
        "%{vex%} vpdpbusd %%ymm1, %%ymm2, %%ymm9\n\t"
        "vpbroadcastd 4(%%r10, %%rdx, 1), %%ymm2\n\t"
        "%{vex%} vpdpbusd %%ymm0, %%ymm3, %%ymm10\n\t"
        "%{vex%} vpdpbusd %%ymm1, %%ymm3, %%ymm11\n\t"
        "vpbroadcastd 4(%%r10, %%rdx, 2), %%ymm3\n\t"
        "%{vex%} vpdpbusd %%ymm0, %%ymm2, %%ymm12\n\t"
        "%{vex%} vpdpbusd %%ymm1, %%ymm2, %%ymm13\n\t"
        "%{vex%} vpdpbusd %%ymm0, %%ymm3, %%ymm14\n\t"
        "%{vex%} vpdpbusd %%ymm1, %%ymm3, %%ymm15\n\t"
        "add $8, %%r9\n\t"
        "add $8, %%r10\n\t"
        "sub $8, %%r11\n\t"
        "cmp $8, %%r11\n\t"
        "jge 3b\n\t"
        "6:\n\t"
        "test %%r11, %%r11\n\t"
        "jz 7f\n\t"
        "vmovdqu (%%r8), %%ymm0\n\t"
        "vmovdqu 32(%%r8), %%ymm1\n\t"
        "add $64, %%r8\n\t"
        "vpbroadcastd (%%r9), %%ymm2\n\t"
        "vpbroadcastd (%%r9, %%rdx, 1), %%ymm3\n\t"
        "%{vex%} vpdpbusd %%ymm0, %%ymm2, %%ymm4\n\t"
        "%{vex%} vpdpbusd %%ymm1, %%ymm2, %%ymm5\n\t"
        "vpbroadcastd (%%r9, %%rdx, 2), %%ymm2\n\t"
        "%{vex%} vpdpbusd %%ymm0, %%ymm3, %%ymm6\n\t"
        "%{vex%} vpdpbusd %%ymm1, %%ymm3, %%ymm7\n\t"
        "vpbroadcastd (%%r10), %%ymm3\n\t"
        "%{vex%} vpdpbusd %%ymm0, %%ymm2, %%ymm8\n\t"
        "%{vex%} vpdpbusd %%ymm1, %%ymm2, %%ymm9\n\t"
        "vpbroadcastd (%%r10, %%rdx, 1), %%ymm2\n\t"
        "%{vex%} vpdpbusd %%ymm0, %%ymm3, %%ymm10\n\t"
        "%{vex%} vpdpbusd %%ymm1, %%ymm3, %%ymm11\n\t"
        "vpbroadcastd (%%r10, %%rdx, 2), %%ymm3\n\t"
        "%{vex%} vpdpbusd %%ymm0, %%ymm2, %%ymm12\n\t"
        "%{vex%} vpdpbusd %%ymm1, %%ymm2, %%ymm13\n\t"
        "%{vex%} vpdpbusd %%ymm0, %%ymm3, %%ymm14\n\t"
        "%{vex%} vpdpbusd %%ymm1, %%ymm3, %%ymm15\n\t"
        "7:\n\t"
        "add 24(%[a]), %%rsi\n\t"
        "dec %%rdi\n\t"
        "jnz 2b\n\t"
        "jmp 5f\n\t"
        "4:\n\t"
        "mov 8(%[a]), %%rax\n\t"
        "imul 48(%[a]), %%rax\n\t"
        "add %%rax, %%r8\n\t"
        "5:\n\t"
        "inc %%rcx\n\t"
        "cmp 8(%[a]), %%rcx\n\t"
        "jne 1b\n\t"
        "mov 64(%[a]), %%rax\n\t"
        "vmovdqa %%ymm4,    0(%%rax)\n\t"
        "vmovdqa %%ymm5,   32(%%rax)\n\t"
        "vmovdqa %%ymm6,   64(%%rax)\n\t"
        "vmovdqa %%ymm7,   96(%%rax)\n\t"
        "vmovdqa %%ymm8,  128(%%rax)\n\t"
        "vmovdqa %%ymm9,  160(%%rax)\n\t"
        "vmovdqa %%ymm10, 192(%%rax)\n\t"
        "vmovdqa %%ymm11, 224(%%rax)\n\t"
        "vmovdqa %%ymm12, 256(%%rax)\n\t"
        "vmovdqa %%ymm13, 288(%%rax)\n\t"
        "vmovdqa %%ymm14, 320(%%rax)\n\t"
        "vmovdqa %%ymm15, 352(%%rax)\n\t"
        :
        : [a] "r"(args)
        : "rax", "rcx", "rdx", "rsi", "rdi", "r8", "r9", "r10", "r11",
          "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7",
          "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15",
          "cc", "memory"
    );
}

// Dedicated zero-spill stem VNNI accumulator (ic4 == 1, kx is the inner loop).
[[gnu::always_inline]]
[[maybe_unused]] static inline void stem_vnni_accum_16x6_asm(const VnniAsmArgs* args) {
    asm volatile(
        "vpxor %%ymm4,  %%ymm4,  %%ymm4\n\t"
        "vpxor %%ymm5,  %%ymm5,  %%ymm5\n\t"
        "vpxor %%ymm6,  %%ymm6,  %%ymm6\n\t"
        "vpxor %%ymm7,  %%ymm7,  %%ymm7\n\t"
        "vpxor %%ymm8,  %%ymm8,  %%ymm8\n\t"
        "vpxor %%ymm9,  %%ymm9,  %%ymm9\n\t"
        "vpxor %%ymm10, %%ymm10, %%ymm10\n\t"
        "vpxor %%ymm11, %%ymm11, %%ymm11\n\t"
        "vpxor %%ymm12, %%ymm12, %%ymm12\n\t"
        "vpxor %%ymm13, %%ymm13, %%ymm13\n\t"
        "vpxor %%ymm14, %%ymm14, %%ymm14\n\t"
        "vpxor %%ymm15, %%ymm15, %%ymm15\n\t"
        "mov 56(%[a]), %%r8\n\t"
        "mov 32(%[a]), %%rdx\n\t"
        "mov 0(%[a]), %%rsi\n\t"
        "mov 8(%[a]), %%r11\n\t"
        "xor %%rcx, %%rcx\n\t"
        "1:\n\t"
        "mov (%%rsi, %%rcx, 8), %%r9\n\t"
        "add 16(%[a]), %%r9\n\t"
        "lea (%%r9, %%rdx, 2), %%r10\n\t"
        "add %%rdx, %%r10\n\t"
        "mov %%r11, %%rdi\n\t"
        "2:\n\t"
        "vmovdqu 0(%%r8), %%ymm0\n\t"
        "vmovdqu 32(%%r8), %%ymm1\n\t"
        "add $64, %%r8\n\t"
        "vpbroadcastd 0(%%r9), %%ymm2\n\t"
        "vpbroadcastd 0(%%r9, %%rdx, 1), %%ymm3\n\t"
        "%{vex%} vpdpbusd %%ymm0, %%ymm2, %%ymm4\n\t"
        "%{vex%} vpdpbusd %%ymm1, %%ymm2, %%ymm5\n\t"
        "vpbroadcastd 0(%%r9, %%rdx, 2), %%ymm2\n\t"
        "%{vex%} vpdpbusd %%ymm0, %%ymm3, %%ymm6\n\t"
        "%{vex%} vpdpbusd %%ymm1, %%ymm3, %%ymm7\n\t"
        "vpbroadcastd 0(%%r10), %%ymm3\n\t"
        "%{vex%} vpdpbusd %%ymm0, %%ymm2, %%ymm8\n\t"
        "%{vex%} vpdpbusd %%ymm1, %%ymm2, %%ymm9\n\t"
        "vpbroadcastd 0(%%r10, %%rdx, 1), %%ymm2\n\t"
        "%{vex%} vpdpbusd %%ymm0, %%ymm3, %%ymm10\n\t"
        "%{vex%} vpdpbusd %%ymm1, %%ymm3, %%ymm11\n\t"
        "vpbroadcastd 0(%%r10, %%rdx, 2), %%ymm3\n\t"
        "%{vex%} vpdpbusd %%ymm0, %%ymm2, %%ymm12\n\t"
        "%{vex%} vpdpbusd %%ymm1, %%ymm2, %%ymm13\n\t"
        "%{vex%} vpdpbusd %%ymm0, %%ymm3, %%ymm14\n\t"
        "%{vex%} vpdpbusd %%ymm1, %%ymm3, %%ymm15\n\t"
        "add $4, %%r9\n\t"
        "add $4, %%r10\n\t"
        "dec %%rdi\n\t"
        "jnz 2b\n\t"
        "inc %%rcx\n\t"
        "cmp %%r11, %%rcx\n\t"
        "jne 1b\n\t"
        "mov 64(%[a]), %%rax\n\t"
        "vmovdqa %%ymm4,    0(%%rax)\n\t"
        "vmovdqa %%ymm5,   32(%%rax)\n\t"
        "vmovdqa %%ymm6,   64(%%rax)\n\t"
        "vmovdqa %%ymm7,   96(%%rax)\n\t"
        "vmovdqa %%ymm8,  128(%%rax)\n\t"
        "vmovdqa %%ymm9,  160(%%rax)\n\t"
        "vmovdqa %%ymm10, 192(%%rax)\n\t"
        "vmovdqa %%ymm11, 224(%%rax)\n\t"
        "vmovdqa %%ymm12, 256(%%rax)\n\t"
        "vmovdqa %%ymm13, 288(%%rax)\n\t"
        "vmovdqa %%ymm14, 320(%%rax)\n\t"
        "vmovdqa %%ymm15, 352(%%rax)\n\t"
        :
        : [a] "r"(args)
        : "rax", "rcx", "rdx", "rsi", "rdi", "r8", "r9", "r10", "r11",
          "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7",
          "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15",
          "cc", "memory"
    );
}

// Zero-spill register-pinned x86_64 AVX-VNNI OC_BLK=8 x OW_BLK=12 exact-tail accumulator.
[[gnu::always_inline]]
[[maybe_unused]] static inline void vnni_accum_8x12_asm(const VnniAsmArgs* args) {
    asm volatile(
        "vpxor %%ymm4,  %%ymm4,  %%ymm4\n\t"
        "vpxor %%ymm5,  %%ymm5,  %%ymm5\n\t"
        "vpxor %%ymm6,  %%ymm6,  %%ymm6\n\t"
        "vpxor %%ymm7,  %%ymm7,  %%ymm7\n\t"
        "vpxor %%ymm8,  %%ymm8,  %%ymm8\n\t"
        "vpxor %%ymm9,  %%ymm9,  %%ymm9\n\t"
        "vpxor %%ymm10, %%ymm10, %%ymm10\n\t"
        "vpxor %%ymm11, %%ymm11, %%ymm11\n\t"
        "vpxor %%ymm12, %%ymm12, %%ymm12\n\t"
        "vpxor %%ymm13, %%ymm13, %%ymm13\n\t"
        "vpxor %%ymm14, %%ymm14, %%ymm14\n\t"
        "vpxor %%ymm15, %%ymm15, %%ymm15\n\t"
        "mov 56(%[a]), %%r8\n\t"
        "mov 32(%[a]), %%rdx\n\t"
        "xor %%rcx, %%rcx\n\t"
        "1:\n\t"
        "mov 0(%[a]), %%rax\n\t"
        "mov (%%rax, %%rcx, 8), %%rsi\n\t"
        "test %%rsi, %%rsi\n\t"
        "jz 4f\n\t"
        "add 16(%[a]), %%rsi\n\t"
        "mov 8(%[a]), %%rdi\n\t"
        "2:\n\t"
        "mov %%rsi, %%r9\n\t"
        "lea (%%rsi, %%rdx, 2), %%r10\n\t"
        "add %%rdx, %%r10\n\t"
        "lea (%%r10, %%rdx, 2), %%rax\n\t"
        "add %%rdx, %%rax\n\t"
        "mov 40(%[a]), %%r11\n\t"
        "3:\n\t"
        "vmovdqu (%%r8), %%ymm0\n\t"
        "add $64, %%r8\n\t"
        "vpbroadcastd (%%r9), %%ymm2\n\t"
        "%{vex%} vpdpbusd %%ymm0, %%ymm2, %%ymm4\n\t"
        "vpbroadcastd (%%r9, %%rdx, 1), %%ymm2\n\t"
        "%{vex%} vpdpbusd %%ymm0, %%ymm2, %%ymm5\n\t"
        "vpbroadcastd (%%r9, %%rdx, 2), %%ymm2\n\t"
        "%{vex%} vpdpbusd %%ymm0, %%ymm2, %%ymm6\n\t"
        "vpbroadcastd (%%r10), %%ymm2\n\t"
        "%{vex%} vpdpbusd %%ymm0, %%ymm2, %%ymm7\n\t"
        "vpbroadcastd (%%r10, %%rdx, 1), %%ymm2\n\t"
        "%{vex%} vpdpbusd %%ymm0, %%ymm2, %%ymm8\n\t"
        "vpbroadcastd (%%r10, %%rdx, 2), %%ymm2\n\t"
        "%{vex%} vpdpbusd %%ymm0, %%ymm2, %%ymm9\n\t"
        "vpbroadcastd (%%rax), %%ymm2\n\t"
        "%{vex%} vpdpbusd %%ymm0, %%ymm2, %%ymm10\n\t"
        "vpbroadcastd (%%rax, %%rdx, 1), %%ymm2\n\t"
        "%{vex%} vpdpbusd %%ymm0, %%ymm2, %%ymm11\n\t"
        "vpbroadcastd (%%rax, %%rdx, 2), %%ymm2\n\t"
        "%{vex%} vpdpbusd %%ymm0, %%ymm2, %%ymm12\n\t"
        "lea (%%rax, %%rdx, 2), %%rax\n\t"
        "add %%rdx, %%rax\n\t"
        "vpbroadcastd (%%rax), %%ymm2\n\t"
        "%{vex%} vpdpbusd %%ymm0, %%ymm2, %%ymm13\n\t"
        "vpbroadcastd (%%rax, %%rdx, 1), %%ymm2\n\t"
        "%{vex%} vpdpbusd %%ymm0, %%ymm2, %%ymm14\n\t"
        "vpbroadcastd (%%rax, %%rdx, 2), %%ymm2\n\t"
        "%{vex%} vpdpbusd %%ymm0, %%ymm2, %%ymm15\n\t"
        "lea (%%r10, %%rdx, 2), %%rax\n\t"
        "add %%rdx, %%rax\n\t"
        "add $4, %%r9\n\t"
        "add $4, %%r10\n\t"
        "add $4, %%rax\n\t"
        "sub $4, %%r11\n\t"
        "jnz 3b\n\t"
        "add 24(%[a]), %%rsi\n\t"
        "dec %%rdi\n\t"
        "jnz 2b\n\t"
        "jmp 5f\n\t"
        "4:\n\t"
        "mov 8(%[a]), %%rax\n\t"
        "imul 48(%[a]), %%rax\n\t"
        "add %%rax, %%r8\n\t"
        "5:\n\t"
        "inc %%rcx\n\t"
        "cmp 8(%[a]), %%rcx\n\t"
        "jne 1b\n\t"
        "mov 64(%[a]), %%rax\n\t"
        "vmovdqa %%ymm4,    0(%%rax)\n\t"
        "vmovdqa %%ymm5,   32(%%rax)\n\t"
        "vmovdqa %%ymm6,   64(%%rax)\n\t"
        "vmovdqa %%ymm7,   96(%%rax)\n\t"
        "vmovdqa %%ymm8,  128(%%rax)\n\t"
        "vmovdqa %%ymm9,  160(%%rax)\n\t"
        "vmovdqa %%ymm10, 192(%%rax)\n\t"
        "vmovdqa %%ymm11, 224(%%rax)\n\t"
        "vmovdqa %%ymm12, 256(%%rax)\n\t"
        "vmovdqa %%ymm13, 288(%%rax)\n\t"
        "vmovdqa %%ymm14, 320(%%rax)\n\t"
        "vmovdqa %%ymm15, 352(%%rax)\n\t"
        :
        : [a] "r"(args)
        : "rax", "rcx", "rdx", "rsi", "rdi", "r8", "r9", "r10", "r11",
          "ymm0", "ymm2", "ymm4", "ymm5", "ymm6", "ymm7",
          "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15",
          "cc", "memory"
    );
}
#endif
"#;

/// Emits the C++20 headers, shared `HybridPool` runtime, and `CpuMma` microkernel atoms into
/// `out` inside the anonymous namespace of a `lower_cpu.rs` translation unit.
pub fn emit_cpu_hybrid_and_microkernels(out: &mut String) {
    let _ = writeln!(out, "{CPU_HYBRID_CORE_PRIMITIVES_CPP}");
    let _ = writeln!(out, "{CPU_KERNEL_HYBRID_POOL_CPP}");
    let _ = writeln!(out, "{CPU_VNNI_SPATIAL_ASM_CPP}");
    let _ = writeln!(out, "{CPU_MMA_MICROKERNELS_CPP}");
}

/// Packs OIHW `[out_ch, in_ch, kh, kw]` `i8` weights into AVX-VNNI `dpbusd` layout
/// `[ceil(out_ch/16), kh, kw, ceil(in_ch/4), 2 (oc_half8), 8 (oc_lane), 4 (ic_sub)]` (`i8`).
pub fn pack_weights_oihw_to_cpu_vnni_oc16_ic4(
    weights_i8: &[i8],
    out_ch: usize,
    in_ch: usize,
    kernel_size: usize,
) -> anyhow::Result<Vec<i8>> {
    let kk = kernel_size * kernel_size;
    ensure!(
        weights_i8.len() == out_ch * in_ch * kk,
        "cpu_vnni_oc16_ic4 weight len mismatch: got {}, expected {}",
        weights_i8.len(),
        out_ch * in_ch * kk
    );
    let oc16 = out_ch.div_ceil(16);
    let ic4 = in_ch.div_ceil(4);
    let mut out = vec![0i8; oc16 * kk * ic4 * 64];
    for ob in 0..oc16 {
        for k in 0..kk {
            for ig in 0..ic4 {
                let dst = ((ob * kk + k) * ic4 + ig) * 64;
                for half in 0..2 {
                    for ol in 0..8 {
                        let oc = ob * 16 + half * 8 + ol;
                        if oc >= out_ch {
                            continue;
                        }
                        for sub in 0..4 {
                            let ic = ig * 4 + sub;
                            if ic < in_ch {
                                out[dst + half * 32 + ol * 4 + sub] =
                                    weights_i8[(oc * in_ch + ic) * kk + k];
                            }
                        }
                    }
                }
            }
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolve_cpu_mma_picks_expected_atoms() {
        assert_eq!(
            resolve_cpu_mma(
                TargetArch::CpuAvx2,
                MmaInst::None,
                QuantEncoding::F32,
                QuantEncoding::F32
            ),
            MmaInst::CpuAvx2Fma16x4
        );
        assert_eq!(
            resolve_cpu_mma(
                TargetArch::CpuAvx2,
                MmaInst::None,
                QuantEncoding::U8,
                QuantEncoding::Int8
            ),
            MmaInst::CpuAvx2Vnni16x6
        );
        assert_eq!(
            resolve_cpu_mma(
                TargetArch::CpuAvx2,
                MmaInst::CpuAvx2Vnni8x12,
                QuantEncoding::U8,
                QuantEncoding::Int8
            ),
            MmaInst::CpuAvx2Vnni8x12
        );
        assert_eq!(
            resolve_cpu_mma(
                TargetArch::CpuAvx512,
                MmaInst::None,
                QuantEncoding::F32,
                QuantEncoding::F32
            ),
            MmaInst::CpuAvx512Fma32x6
        );
        assert_eq!(
            resolve_cpu_mma(
                TargetArch::CpuNeon,
                MmaInst::None,
                QuantEncoding::F32,
                QuantEncoding::F32
            ),
            MmaInst::CpuNeonFma8x4
        );
    }

    #[test]
    fn cpu_mma_lam_roundtrip_and_schedule_validation() {
        use crate::dsl::KernelBody;
        use crate::lang::{format_lam_module, parse_lam_module};

        let src = r"
kernel cpu_gemm_vnni {
    op tiled_gemm(m = 128, n = 128, k = 128, weight = i8, act = u8, out = f32);
    schedule {
        threads: 32,
        tile: (6, 16, 4),
        vec_bytes: 32,
        mma: cpu_avx2_vnni_16x6,
    }
}

kernel cpu_gemm_vnni_tail {
    op tiled_gemm(m = 128, n = 24, k = 64, weight = i8, act = u8, out = f32);
    schedule {
        threads: 32,
        tile: (12, 8, 4),
        vec_bytes: 32,
        mma: cpu_avx2_vnni_8x12,
    }
}

kernel cpu_gemm_avx2 {
    op tiled_gemm(m = 128, n = 128, k = 128, weight = f32, act = f32, out = f32);
    schedule {
        threads: 32,
        tile: (4, 16, 1),
        vec_bytes: 32,
        mma: cpu_avx2_fma_16x4,
    }
}

kernel cpu_gemm_avx512 {
    op tiled_gemm(m = 128, n = 128, k = 128, weight = f32, act = f32, out = f32);
    schedule {
        threads: 32,
        tile: (6, 32, 1),
        vec_bytes: 64,
        mma: cpu_avx512_fma_32x6,
    }
}

kernel cpu_gemm_neon {
    op tiled_gemm(m = 128, n = 128, k = 128, weight = f32, act = f32, out = f32);
    schedule {
        threads: 32,
        tile: (4, 8, 1),
        vec_bytes: 16,
        mma: cpu_neon_fma_8x4,
    }
}
";
        let parsed = parse_lam_module(src).expect("parse cpu mma .lam");
        assert_eq!(parsed.kernels.len(), 5);
        let printed = format_lam_module(&parsed);
        let reparsed = parse_lam_module(&printed).expect("reparse printed cpu mma .lam");
        assert_eq!(reparsed.kernels.len(), 5);
        assert_eq!(reparsed.kernels[0].schedule.mma, MmaInst::CpuAvx2Vnni16x6);
        assert_eq!(reparsed.kernels[1].schedule.mma, MmaInst::CpuAvx2Vnni8x12);
        assert_eq!(reparsed.kernels[2].schedule.mma, MmaInst::CpuAvx2Fma16x4);
        assert_eq!(reparsed.kernels[3].schedule.mma, MmaInst::CpuAvx512Fma32x6);
        assert_eq!(reparsed.kernels[4].schedule.mma, MmaInst::CpuNeonFma8x4);

        // Cross-arch validation rejects foreign CPU MMA and adapt_for_arch lowers cleanly.
        let body = KernelBody::TiledGemm {
            m: 128,
            n: 128,
            k: 128,
            weight_enc: QuantEncoding::F32,
            act_enc: QuantEncoding::F32,
            out_enc: QuantEncoding::F32,
            trans_a: false,
            trans_b: true,
            accumulate: false,
        };
        let mut sched = reparsed.kernels[0].schedule.clone();
        sched.mma = MmaInst::CpuAvx2Vnni16x6;
        assert!(sched.validate(&body, TargetArch::CpuNeon).is_err());
        let adapted = sched.adapt_for_arch(&body, TargetArch::CpuNeon);
        assert_eq!(adapted.mma, MmaInst::CpuNeonFma8x4);
        adapted
            .validate(&body, TargetArch::CpuNeon)
            .expect("valid on neon");
    }
}
