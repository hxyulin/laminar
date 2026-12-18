//! C++20 multi-threaded CPU SIMD vision kernel emitter targeting Intel x86_64
//! (`AVX2 + FMA + AVX-VNNI` + hybrid P+E work-stealing spin pool) and Apple Silicon / ARM64
//! (`NEON`).
//!
//! Emits a single self-contained, content-addressed cached C++20 shared library providing:
//! - [`CpuVisionOpKind::BgrLetterboxStemFp32`] / [`CpuVisionOpKind::BgrLetterboxStemU8`] /
//!   [`CpuVisionOpKind::BgrLetterboxStemVnniU8`]: L2-band-buffered fused `u8` BGR bilinear
//!   letterbox resize + RGB swap + stem Conv (`3×3 s=2` or `6×6 s=4`) writing directly to
//!   NHWC-padded `f32` (`C_pad % 8 == 0`) or `u8` (`C_pad % 8 == 0`). In INT8 mode, resizes via
//!   AVX2 fixed-point `u8` RGB0 bilinear interpolation directly into a private L2 band and
//!   executes the stem convolution via hardware `_mm256_dpbusd_epi32` (`u8 × i8 -> i32`).
//! - [`CpuVisionOpKind::Conv2dFp32`]: zero-spill, zero-false-sharing blocked `oc16 × ow4` AVX2+FMA
//!   and ARM64 NEON (`oc8 × ow4`) convolution (`1×1`, `3×3`, `6×6`) with fused bias, optional
//!   PreAct residual add, and ReLU.
//! - [`CpuVisionOpKind::Conv2dVnniU8`]: zero-spill, zero-false-sharing hardware Intel `AVX-VNNI`
//!   (`_mm256_dpbusd_epi32`, `u8` ReLU activations × `i8` per-channel weights, `OC_BLK=16 × OW_BLK=6`
//!   plus exact `OC_BLK=8 × OW_BLK=12` tail for `C % 16 == 8` layers) with L1-tiled `ox` sweeps,
//!   fused single-FMA requantization epilogue, and portable ARM64/scalar fallback.
//! - [`CpuVisionOpKind::BilinearUpsampleAddFp32`] / [`CpuVisionOpKind::BilinearUpsampleAddU8`]:
//!   vectorized AVX2 `half_pixel` 2× bilinear upsample + lateral add.
//! - [`CpuVisionOpKind::HeadConv1x1Fp32`] / [`CpuVisionOpKind::HeadConv1x1U8`]: vectorized AVX2
//!   full-FP32-weight 1×1 detection head writing contiguous NCHW FP32 `[out_ch, H, W]`.
//! - [`CpuVisionOpKind::WarpAffineCropFp32`]: batched 2-frame `[I_t, I_{t-1}]` `u8` BGR bilinear
//!   projective crop directly into NHWC-padded `[K, P, P, 8]` FP32.
//! - [`CpuVisionOpKind::Dsnt2dSoftArgmax`], [`CpuVisionOpKind::GapGmpMlp`], and
//!   [`CpuVisionOpKind::MaskedPoolMlp`]: single-pass batched 2D DSNT soft-argmax and v2/v3
//!   semantic heads.
//!
//! All operators execute on a persistent, physical-core-pinned C++20 `HybridPool` (no OpenMP
//! runtime / passive futex barriers) that discovers hybrid P-core / E-core topology on Linux,
//! avoids Hyper-Threading contention on AVX-VNNI/FMA ports, routes tiny layers to P-cores only,
//! applies E-core tail-cutoff work-stealing on large layers, and runs batch-independent multi-crop
//! graphs with zero inter-layer barriers.

use anyhow::ensure;

use crate::dsl::{EmittedKernelSource, TargetArch};

/// C ABI operator tag matching `LaminarCpuOp::kind` inside the emitted C++20 kernel library.
#[repr(i32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CpuVisionOpKind {
    BgrLetterboxStemFp32 = 1,
    BgrLetterboxStemU8 = 2,
    NchwStemFp32 = 3,
    NchwStemU8 = 4,
    Conv2dFp32 = 5,
    Conv2dVnniU8 = 6,
    BilinearUpsampleAddFp32 = 7,
    BilinearUpsampleAddU8 = 8,
    HeadConv1x1Fp32 = 9,
    HeadConv1x1U8 = 10,
    WarpAffineCropFp32 = 11,
    Dsnt2dSoftArgmax = 12,
    GapGmpMlp = 13,
    MaskedPoolMlp = 14,
    BgrLetterboxStemVnniU8 = 15,
}

/// C ABI descriptor passed to `laminar_cpu_vision_run_graph` in the compiled C++20 shared library.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct LaminarCpuOp {
    pub kind: i32,
    pub batch: i32,
    pub in_ch: i32,
    pub out_ch: i32,
    pub in_h: i32,
    pub in_w: i32,
    pub out_h: i32,
    pub out_w: i32,
    pub kernel_size: i32,
    pub stride: i32,
    pub pad: i32,
    pub relu: i32,
    pub has_residual: i32,
    pub extra0: i32, // src_h / pad_value / hidden / s16_ch
    pub extra1: i32, // src_w / out_dim / f8_ch
    pub extra2: i32, // pad_value / f8_h
    pub extra3: i32, // f8_w
    pub scale0: f32, // inv_out_scale / res_scale / s_low / act_scale
    pub scale1: f32, // res_scale / s_lat
    pub scale2: f32, // inv_out_scale (upsample)
    pub in_ptr: *const u8,
    pub res_ptr: *const u8,
    pub w_ptr: *const u8,
    pub b_ptr: *const f32,
    pub scale_ptr: *const f32,
    pub aux0_ptr: *const u8,
    pub aux1_ptr: *const u8,
    pub out_ptr: *mut u8,
    pub out1_ptr: *mut u8,
}

impl Default for LaminarCpuOp {
    fn default() -> Self {
        Self {
            kind: 0,
            batch: 1,
            in_ch: 0,
            out_ch: 0,
            in_h: 0,
            in_w: 0,
            out_h: 0,
            out_w: 0,
            kernel_size: 1,
            stride: 1,
            pad: 0,
            relu: 0,
            has_residual: 0,
            extra0: 0,
            extra1: 0,
            extra2: 0,
            extra3: 0,
            scale0: 1.0,
            scale1: 1.0,
            scale2: 1.0,
            in_ptr: std::ptr::null(),
            res_ptr: std::ptr::null(),
            w_ptr: std::ptr::null(),
            b_ptr: std::ptr::null(),
            scale_ptr: std::ptr::null(),
            aux0_ptr: std::ptr::null(),
            aux1_ptr: std::ptr::null(),
            out_ptr: std::ptr::null_mut(),
            out1_ptr: std::ptr::null_mut(),
        }
    }
}

/// Packs OIHW `[out_ch, in_ch, kh, kw]` FP32 weights into CPU SIMD layout
/// `[ceil(out_ch/8), kh, kw, in_ch, 8]` for contiguous AVX2+FMA / NEON streaming.
pub fn pack_weights_oihw_to_cpu_f32_oc8(
    weights: &[f32],
    out_ch: usize,
    in_ch: usize,
    kernel_size: usize,
) -> anyhow::Result<Vec<f32>> {
    let kk = kernel_size * kernel_size;
    ensure!(
        weights.len() == out_ch * in_ch * kk,
        "cpu_f32_oc8 weight len mismatch: got {}, expected {}",
        weights.len(),
        out_ch * in_ch * kk
    );
    let oc_blocks = out_ch.div_ceil(8);
    let mut out = vec![0.0_f32; oc_blocks * kk * in_ch * 8];
    for ob in 0..oc_blocks {
        for ky in 0..kernel_size {
            for kx in 0..kernel_size {
                let k = ky * kernel_size + kx;
                for ic in 0..in_ch {
                    let dst = ((ob * kk + k) * in_ch + ic) * 8;
                    for ol in 0..8 {
                        let oc = ob * 8 + ol;
                        if oc < out_ch {
                            out[dst + ol] = weights[(oc * in_ch + ic) * kk + k];
                        }
                    }
                }
            }
        }
    }
    Ok(out)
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

/// Emits the reusable multi-threaded C++20 CPU SIMD vision kernel library (`AVX2 + FMA + AVX-VNNI`
/// on x86_64 Linux, `NEON` on ARM64 macOS/Linux) ready for [`CpuSimdRuntime::compile_emitted`].
#[must_use]
pub fn emit_cpu_vision_library(arch: TargetArch) -> EmittedKernelSource {
    let compile_flags = if cfg!(target_os = "macos") {
        vec![
            "-std=c++20".to_owned(),
            "-O3".to_owned(),
            "-mcpu=native".to_owned(),
            "-pthread".to_owned(),
            "-ffast-math".to_owned(),
            "-fno-finite-math-only".to_owned(),
        ]
    } else {
        vec![
            "-std=c++20".to_owned(),
            "-O3".to_owned(),
            "-march=native".to_owned(),
            "-pthread".to_owned(),
            "-fno-trapping-math".to_owned(),
            "-fno-math-errno".to_owned(),
        ]
    };

    EmittedKernelSource {
        program_name: "laminar_cpu_vision_lib".to_owned(),
        arch,
        file_ext: "cpp".to_owned(),
        entry_symbol: "laminar_cpu_vision_run_graph".to_owned(),
        source: CPU_VISION_CPP_SOURCE.to_owned(),
        compile_flags,
        launch_grid: [1, 1, 1],
        launch_block: [1, 1, 1],
        dynamic_smem_bytes: 0,
        pdl_safe: true,
    }
}

const CPU_VISION_CPP_SOURCE: &str = r#"// Auto-generated by Laminar CPU SIMD Vision Lowerer
// (AVX2 + FMA + AVX-VNNI / ARM64 NEON + Hybrid P+E Persistent Spin Pool)
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#if defined(__linux__)
#include <pthread.h>
#include <sched.h>
#endif

#if defined(__AVX2__)
#include <immintrin.h>
#elif defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#endif

struct LaminarCpuOp {
    int32_t kind;
    int32_t batch;
    int32_t in_ch;
    int32_t out_ch;
    int32_t in_h;
    int32_t in_w;
    int32_t out_h;
    int32_t out_w;
    int32_t kernel_size;
    int32_t stride;
    int32_t pad;
    int32_t relu;
    int32_t has_residual;
    int32_t extra0;
    int32_t extra1;
    int32_t extra2;
    int32_t extra3;
    float scale0;
    float scale1;
    float scale2;
    const uint8_t* in_ptr;
    const uint8_t* res_ptr;
    const uint8_t* w_ptr;
    const float* b_ptr;
    const float* scale_ptr;
    const uint8_t* aux0_ptr;
    const uint8_t* aux1_ptr;
    uint8_t* out_ptr;
    uint8_t* out1_ptr;
};

enum CpuVisionOpKind : int32_t {
    OP_BGR_LETTERBOX_STEM_FP32 = 1,
    OP_BGR_LETTERBOX_STEM_U8 = 2,
    OP_NCHW_STEM_FP32 = 3,
    OP_NCHW_STEM_U8 = 4,
    OP_CONV2D_FP32 = 5,
    OP_CONV2D_VNNI_U8 = 6,
    OP_UPSAMPLE_ADD_FP32 = 7,
    OP_UPSAMPLE_ADD_U8 = 8,
    OP_HEAD_1X1_FP32 = 9,
    OP_HEAD_1X1_U8 = 10,
    OP_WARP_AFFINE_CROP_FP32 = 11,
    OP_DSNT_2D_SOFTMAX = 12,
    OP_GAP_GMP_MLP = 13,
    OP_MASKED_POOL_MLP = 14,
    OP_BGR_LETTERBOX_STEM_VNNI_U8 = 15,
};

static inline int32_t pad_up(int32_t v, int32_t a) {
    return ((v + a - 1) / a) * a;
}

static inline void cpu_relax() {
#if defined(__x86_64__) || defined(_M_X64)
    _mm_pause();
#elif defined(__aarch64__) || defined(__ARM_NEON)
    asm volatile("yield" ::: "memory");
#else
    std::this_thread::yield();
#endif
}

static inline uint8_t quant_u8(float v, float inv_s) {
    float q = std::nearbyintf(v * inv_s);
    if (q <= 0.0f) return 0u;
    if (q >= 255.0f) return 255u;
    return static_cast<uint8_t>(q);
}

// ============================================================================
// 0. Hybrid P-Core / E-Core Persistent Physical-Core Spin Pool
// ============================================================================

struct SpinBarrier {
    alignas(64) std::atomic<int32_t> arrived{0};
    alignas(64) std::atomic<int32_t> gen{0};

    inline void wait(int32_t n) {
        if (n <= 1) return;
        int32_t g = gen.load(std::memory_order_relaxed);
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

static constexpr int32_t MAX_GRAPH_OPS = 128;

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
    int32_t batch_idx; // >= 0 for zero-barrier single-crop batch-parallel execution
};

template <typename Fn>
static inline void parallel_for_hybrid(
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
                // Only process if still in bounds (safe even if 1 past cutoff)
                if (s < total_tiles) fn(s, s + 1);
                break;
            }
            fn(s, s + 1);
        }
    }
}

// Forward declarations of op executors
static void exec_op_dispatch(const LaminarCpuOp& op, const HybridTaskCtx& ctx, bool use_ecores);

static bool is_batch_independent_op(int32_t kind) {
    switch (kind) {
        case OP_WARP_AFFINE_CROP_FP32:
        case OP_CONV2D_FP32:
        case OP_UPSAMPLE_ADD_FP32:
        case OP_DSNT_2D_SOFTMAX:
        case OP_GAP_GMP_MLP:
        case OP_MASKED_POOL_MLP:
            return true;
        default:
            return false;
    }
}

static bool op_should_use_ecores(const LaminarCpuOp& op, int32_t n_pcores, int32_t n_active) {
    if (n_active <= n_pcores) return false;
    switch (op.kind) {
        case OP_BGR_LETTERBOX_STEM_VNNI_U8:
        case OP_BGR_LETTERBOX_STEM_FP32:
        case OP_BGR_LETTERBOX_STEM_U8:
            return op.out_h >= 64;
        case OP_CONV2D_VNNI_U8: {
            // E-core vpdpbusd is ~4.4x slower than P-core; keep tiny <25 us 1x1 layers strictly
            // on P-cores (0.20 us barrier) and engage all 12 physical cores on >=18M MAC ops.
            int64_t macs = int64_t(op.out_h) * op.out_w * op.in_ch * op.out_ch * op.kernel_size * op.kernel_size;
            return macs >= 18000000LL && op.out_h >= n_pcores * 6;
        }
        case OP_CONV2D_FP32: {
            int64_t macs = int64_t(op.batch) * op.out_h * op.out_w * op.in_ch * op.out_ch * op.kernel_size * op.kernel_size;
            return macs >= 1500000LL && (op.batch * op.out_h) >= n_pcores * 4;
        }
        case OP_HEAD_1X1_U8:
        case OP_HEAD_1X1_FP32:
        case OP_UPSAMPLE_ADD_U8:
        case OP_UPSAMPLE_ADD_FP32:
            return false;
        default:
            return false;
    }
}

struct HybridPool {
    std::vector<int> cpu_ids;
    int32_t total_pcores = 1;
    int32_t total_ecores = 0;
    int32_t max_workers = 1;

    std::mutex exec_mu;
    std::vector<std::thread> workers;

    enum JobKind : int32_t { JOB_NONE = 0, JOB_GRAPH = 1, JOB_MEMCPY = 2 };
    alignas(64) std::atomic<uint64_t> epoch{0};
    alignas(64) std::atomic<int32_t> active_wake{0};
    alignas(64) std::atomic<int32_t> job_kind{JOB_NONE};

    // Graph job state
    const LaminarCpuOp* cur_ops = nullptr;
    int32_t cur_num_ops = 0;
    int32_t cur_n_active = 1;
    int32_t cur_n_pcores = 1;
    bool cur_batch_parallel = false;
    int32_t cur_batch_count = 1;
    bool op_use_ecores[MAX_GRAPH_OPS] = {};
    AtomicTileCounter tile_ctrs[MAX_GRAPH_OPS];
    AtomicTileCounter batch_ctr;

    // Memcpy job state
    uint8_t* mc_dst = nullptr;
    const uint8_t* mc_src = nullptr;
    size_t mc_bytes = 0;

    SpinBarrier p_barrier;
    SpinBarrier all_barrier;
    alignas(64) std::atomic<int32_t> finished_workers{0};

    HybridPool() {
#if defined(__linux__)
        auto p_all = parse_cpu_list_file("/sys/devices/cpu_core/cpus");
        auto e_all = parse_cpu_list_file("/sys/devices/cpu_atom/cpus");
        if (!p_all.empty()) {
            auto p_phys = dedup_physical_cpus(p_all);
            auto e_phys = dedup_physical_cpus(e_all);
            total_pcores = static_cast<int32_t>(p_phys.size());
            total_ecores = static_cast<int32_t>(e_phys.size());
            cpu_ids = p_phys;
            cpu_ids.insert(cpu_ids.end(), e_phys.begin(), e_phys.end());
        } else {
            auto online = parse_cpu_list_file("/sys/devices/system/cpu/online");
            auto phys = dedup_physical_cpus(online);
            if (phys.empty()) {
                int hc = std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
                for (int i = 0; i < hc; ++i) phys.push_back(i);
            }
            total_pcores = static_cast<int32_t>(phys.size());
            total_ecores = 0;
            cpu_ids = phys;
        }
#else
        int hc = std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
        total_pcores = hc;
        total_ecores = 0;
        for (int i = 0; i < hc; ++i) cpu_ids.push_back(i);
#endif
        max_workers = std::max(1, static_cast<int32_t>(cpu_ids.size()));
        workers.reserve(static_cast<size_t>(max_workers - 1));
        for (int32_t tid = 1; tid < max_workers; ++tid) {
            workers.emplace_back([this, tid]() { worker_loop(tid); });
        }
    }

    void worker_body(int32_t tid) {
        int32_t jk = job_kind.load(std::memory_order_relaxed);
        if (jk == JOB_MEMCPY) {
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
        if (jk != JOB_GRAPH) return;

        const bool is_p = (tid < cur_n_pcores);
        if (cur_batch_parallel) {
            const int32_t B = cur_batch_count;
            // Zero-barrier per-crop execution: E-cores take exactly 1 dedicated crop from the
            // top end [B - want_e .. B - 1] (zero race against fast P-cores!), while P-cores
            // dynamically steal all remaining crops [0 .. B - want_e - 1] (2+ crops each).
            const int32_t want_e = std::max(0, cur_n_active - cur_n_pcores);
            const int32_t p_limit = B - want_e;
            if (!is_p) {
                const int32_t k = p_limit + (tid - cur_n_pcores);
                if (k < B) {
                    HybridTaskCtx ctx{tid, 1, 1, false, nullptr, k};
                    for (int32_t i = 0; i < cur_num_ops; ++i) {
                        exec_op_dispatch(cur_ops[i], ctx, false);
                    }
                }
                return;
            }
            while (true) {
                int32_t k = batch_ctr.next.fetch_add(1, std::memory_order_relaxed);
                if (k >= p_limit) break;
                HybridTaskCtx ctx{tid, 1, 1, true, nullptr, k};
                for (int32_t i = 0; i < cur_num_ops; ++i) {
                    exec_op_dispatch(cur_ops[i], ctx, false);
                }
            }
            return;
        }

        // Layer-by-layer hybrid graph execution with P-only fast barrier & P+E all barrier.
        bool prev_e = false;
        for (int32_t i = 0; i < cur_num_ops; ++i) {
            const bool use_e = op_use_ecores[i];
            if (use_e) {
                if (!prev_e && i > 0) {
                    all_barrier.wait(cur_n_active);
                }
                HybridTaskCtx ctx{tid, cur_n_active, cur_n_pcores, is_p, &tile_ctrs[i], -1};
                exec_op_dispatch(cur_ops[i], ctx, true);
                if (i + 1 < cur_num_ops) {
                    all_barrier.wait(cur_n_active);
                }
                prev_e = true;
            } else {
                if (is_p) {
                    HybridTaskCtx ctx{tid, cur_n_pcores, cur_n_pcores, true, &tile_ctrs[i], -1};
                    exec_op_dispatch(cur_ops[i], ctx, false);
                    if (i + 1 < cur_num_ops && !op_use_ecores[i + 1]) {
                        p_barrier.wait(cur_n_pcores);
                    }
                }
                prev_e = false;
            }
        }
    }

    void worker_loop(int32_t tid) {
#if defined(__linux__)
        pin_current_thread(cpu_ids[static_cast<size_t>(tid)]);
#endif
        uint64_t seen = 0;
        while (true) {
            // Brief spin (~120 us) for back-to-back calls, then futex sleep (0% idle CPU).
            uint64_t cur = epoch.load(std::memory_order_acquire);
            if (cur == seen) {
                for (int s = 0; s < 12000; ++s) {
                    cpu_relax();
                    cur = epoch.load(std::memory_order_acquire);
                    if (cur != seen) break;
                }
                while (cur == seen) {
                    epoch.wait(seen, std::memory_order_acquire);
                    cur = epoch.load(std::memory_order_acquire);
                }
            }
            seen = cur;
            if (tid < active_wake.load(std::memory_order_relaxed)) {
                worker_body(tid);
                finished_workers.fetch_add(1, std::memory_order_release);
            }
        }
    }

    void run_graph(const LaminarCpuOp* ops, int32_t num_ops, int32_t req_threads) {
        if (num_ops <= 0) return;
        int32_t n_active = (req_threads <= 0) ? max_workers : std::min(req_threads, max_workers);
        if (n_active <= 1 || num_ops > MAX_GRAPH_OPS) {
            HybridTaskCtx ctx{0, 1, 1, true, nullptr, -1};
            for (int32_t i = 0; i < num_ops; ++i) {
                exec_op_dispatch(ops[i], ctx, false);
            }
            return;
        }

        std::lock_guard<std::mutex> lk(exec_mu);
#if defined(__linux__)
        cpu_set_t saved_mask;
        bool restore_mask = (pthread_getaffinity_np(pthread_self(), sizeof(saved_mask), &saved_mask) == 0);
        if (restore_mask && !CPU_ISSET(cpu_ids[0], &saved_mask)) {
            // Respect explicit taskset pinning if caller excluded cpu_ids[0].
            restore_mask = false;
        } else if (restore_mask) {
            pin_current_thread(cpu_ids[0]);
        }
#endif
        int32_t n_pcores = std::min(n_active, total_pcores);

        // Check if entire graph is batch-independent with batch >= 2.
        bool all_batch_indep = (ops[0].batch >= 2);
        int32_t common_batch = ops[0].batch;
        if (all_batch_indep) {
            for (int32_t i = 0; i < num_ops; ++i) {
                if (!is_batch_independent_op(ops[i].kind) || ops[i].batch != common_batch) {
                    all_batch_indep = false;
                    break;
                }
            }
        }

        cur_ops = ops;
        cur_num_ops = num_ops;
        cur_n_pcores = n_pcores;
        cur_batch_parallel = all_batch_indep && (common_batch >= n_pcores);
        cur_batch_count = common_batch;

        int32_t wake_n = n_pcores;
        if (cur_batch_parallel) {
            batch_ctr.next.store(0, std::memory_order_relaxed);
            if (common_batch <= n_pcores * 2) {
                wake_n = std::min(n_pcores, common_batch);
            } else {
                // Wake only as many E-cores as can finish 1 crop while P-cores finish 2 crops.
                int32_t want_e = std::min(n_active - n_pcores, common_batch - 2 * n_pcores);
                wake_n = n_pcores + std::max(0, want_e);
            }
        } else {
            bool any_e = false;
            for (int32_t i = 0; i < num_ops; ++i) {
                tile_ctrs[i].next.store(0, std::memory_order_relaxed);
                bool ue = op_should_use_ecores(ops[i], n_pcores, n_active);
                op_use_ecores[i] = ue;
                if (ue) any_e = true;
            }
            wake_n = any_e ? n_active : n_pcores;
        }

        cur_n_active = wake_n;
        job_kind.store(JOB_GRAPH, std::memory_order_relaxed);
        active_wake.store(wake_n, std::memory_order_relaxed);
        finished_workers.store(0, std::memory_order_relaxed);

        uint64_t next_ep = epoch.load(std::memory_order_relaxed) + 1;
        epoch.store(next_ep, std::memory_order_release);
        epoch.notify_all();

        worker_body(0);

        const int32_t wait_for = wake_n - 1;
        while (finished_workers.load(std::memory_order_acquire) < wait_for) {
            cpu_relax();
        }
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
        cur_n_active = n_active;
        job_kind.store(JOB_MEMCPY, std::memory_order_relaxed);
        active_wake.store(n_active, std::memory_order_relaxed);
        finished_workers.store(0, std::memory_order_relaxed);
        uint64_t next_ep = epoch.load(std::memory_order_relaxed) + 1;
        epoch.store(next_ep, std::memory_order_release);
        epoch.notify_all();
        worker_body(0);
        const int32_t wait_for = n_active - 1;
        while (finished_workers.load(std::memory_order_acquire) < wait_for) {
            cpu_relax();
        }
    }
};

static HybridPool& get_hybrid_pool() {
    static HybridPool* pool = new HybridPool();
    return *pool;
}

// ============================================================================
// 1. AVX2 Fixed-Point u8 Bilinear Letterbox + Hardware VNNI Stem & FP32 Stem
// ============================================================================

struct BilinearXEntryF32 {
    int32_t x0_3;
    int32_t x1_3;
    float wx;
    float iwx;
};

static inline const std::vector<BilinearXEntryF32>& get_x_lut_f32(
    int32_t src_w, int32_t lb_w, float inv_sx
) {
    thread_local static int32_t cached_sw = -1;
    thread_local static int32_t cached_lw = -1;
    thread_local static std::vector<BilinearXEntryF32> lut;
    if (cached_sw != src_w || cached_lw != lb_w) {
        lut.resize(static_cast<size_t>(lb_w));
        const float max_x = static_cast<float>(src_w - 1);
        for (int32_t ix = 0; ix < lb_w; ++ix) {
            float fx = (static_cast<float>(ix) + 0.5f) * inv_sx - 0.5f;
            if (fx < 0.0f) fx = 0.0f;
            if (fx > max_x) fx = max_x;
            int32_t x0 = static_cast<int32_t>(fx);
            int32_t x1 = (x0 + 1 < src_w) ? (x0 + 1) : (src_w - 1);
            float wx = fx - static_cast<float>(x0);
            lut[ix] = {x0 * 3, x1 * 3, wx, 1.0f - wx};
        }
        cached_sw = src_w;
        cached_lw = lb_w;
    }
    return lut;
}

struct BilinearXLutU8 {
    int32_t src_w = -1;
    int32_t lb_w = -1;
    int32_t simd_end = 0; // multiple of 4 where x0 + 2 < src_w (8B load safe!)
    std::vector<int32_t> x0_3;
    std::vector<int32_t> x1_3;
    std::vector<int8_t> iwx_q6; // 0..64
    std::vector<int8_t> wx_q6;  // 0..64
    // Packed 32 bytes per 4 pixels for _mm256_maddubs_epi16: [iwx, wx, iwx, wx, iwx, wx, 0, 0] x 4
    std::vector<int8_t> wx_pack32;
};

static inline const BilinearXLutU8& get_x_lut_u8(int32_t src_w, int32_t lb_w, float inv_sx) {
    thread_local static BilinearXLutU8 lut;
    if (lut.src_w != src_w || lut.lb_w != lb_w) {
        lut.src_w = src_w;
        lut.lb_w = lb_w;
        lut.x0_3.resize(static_cast<size_t>(lb_w));
        lut.x1_3.resize(static_cast<size_t>(lb_w));
        lut.iwx_q6.resize(static_cast<size_t>(lb_w));
        lut.wx_q6.resize(static_cast<size_t>(lb_w));
        int32_t safe = lb_w;
        const float max_x = static_cast<float>(src_w - 1);
        for (int32_t ix = 0; ix < lb_w; ++ix) {
            float fx = (static_cast<float>(ix) + 0.5f) * inv_sx - 0.5f;
            if (fx < 0.0f) fx = 0.0f;
            if (fx > max_x) fx = max_x;
            int32_t x0 = static_cast<int32_t>(fx);
            int32_t x1 = (x0 + 1 < src_w) ? (x0 + 1) : (src_w - 1);
            int32_t wq = std::clamp(static_cast<int32_t>(std::lrintf((fx - static_cast<float>(x0)) * 64.0f)), 0, 64);
            lut.x0_3[ix] = x0 * 3;
            lut.x1_3[ix] = x1 * 3;
            lut.wx_q6[ix] = static_cast<int8_t>(wq);
            lut.iwx_q6[ix] = static_cast<int8_t>(64 - wq);
            if (safe == lb_w && (x0 + 2 >= src_w)) {
                safe = ix;
            }
        }
        lut.simd_end = (safe / 4) * 4;
        lut.wx_pack32.assign(static_cast<size_t>(lut.simd_end) * 8, 0);
        for (int32_t ix = 0; ix < lut.simd_end; ++ix) {
            int8_t* p = lut.wx_pack32.data() + static_cast<size_t>(ix) * 8;
            int8_t iw = lut.iwx_q6[ix];
            int8_t w = lut.wx_q6[ix];
            p[0] = iw; p[1] = w;
            p[2] = iw; p[3] = w;
            p[4] = iw; p[5] = w;
            p[6] = 0;  p[7] = 0;
        }
    }
    return lut;
}

// Writes [R, G, B, 0] u8 pixels into `dst_rgb0` (which has `pad_l` zero pixels before index 0
// and `pad_r` zero pixels after `dst_w - 1`).
static inline void sample_letterbox_row_rgb0_u8(
    const uint8_t* __restrict__ src_bgr,
    int32_t src_h,
    int32_t src_w,
    int32_t dst_h,
    int32_t dst_w,
    int32_t lb_h,
    int32_t lb_w,
    int32_t iy,
    float inv_sy,
    uint8_t pad_val,
    int32_t pad_l,
    int32_t pad_r,
    const BilinearXLutU8& xlut,
    uint8_t* __restrict__ dst_raw
) {
    const int32_t total_px = pad_l + dst_w + pad_r;
    if (iy < 0 || iy >= dst_h) {
        std::memset(dst_raw, 0, static_cast<size_t>(total_px) * 4);
        return;
    }
    // Zero left and right spatial border halos
    std::memset(dst_raw, 0, static_cast<size_t>(pad_l) * 4);
    std::memset(dst_raw + static_cast<size_t>(pad_l + dst_w) * 4, 0, static_cast<size_t>(pad_r) * 4);
    uint8_t* __restrict__ dst = dst_raw + static_cast<size_t>(pad_l) * 4;
    const uint32_t pad_px = static_cast<uint32_t>(pad_val) |
                            (static_cast<uint32_t>(pad_val) << 8) |
                            (static_cast<uint32_t>(pad_val) << 16);
    if (iy >= lb_h) {
        uint32_t* d32 = reinterpret_cast<uint32_t*>(dst);
        for (int32_t ix = 0; ix < dst_w; ++ix) d32[ix] = pad_px;
        return;
    }

    float fy = (static_cast<float>(iy) + 0.5f) * inv_sy - 0.5f;
    if (fy < 0.0f) fy = 0.0f;
    const float max_y = static_cast<float>(src_h - 1);
    if (fy > max_y) fy = max_y;
    const int32_t y0 = static_cast<int32_t>(fy);
    const int32_t y1 = (y0 + 1 < src_h) ? (y0 + 1) : (src_h - 1);
    const int32_t wy_q7 = std::clamp(static_cast<int32_t>(std::lrintf((fy - static_cast<float>(y0)) * 128.0f)), 0, 128);
    const int32_t iwy_q7 = 128 - wy_q7;
    const uint8_t* __restrict__ r0 = src_bgr + static_cast<size_t>(y0) * src_w * 3;
    const uint8_t* __restrict__ r1 = src_bgr + static_cast<size_t>(y1) * src_w * 3;
    const int32_t* __restrict__ x0_3 = xlut.x0_3.data();
    const int32_t* __restrict__ x1_3 = xlut.x1_3.data();

    int32_t ix = 0;
#if defined(__AVX2__)
    const __m256i shuf_bgr_to_rrggbb = _mm256_setr_epi8(
        2, 5, 1, 4, 0, 3, -1, -1, 10, 13, 9, 12, 8, 11, -1, -1,
        2, 5, 1, 4, 0, 3, -1, -1, 10, 13, 9, 12, 8, 11, -1, -1
    );
    const __m256i v_wy = _mm256_set1_epi32((wy_q7 << 16) | iwy_q7);
    const __m256i v4096 = _mm256_set1_epi32(4096);
    const int32_t simd_end = xlut.simd_end;
    const int8_t* __restrict__ wpack = xlut.wx_pack32.data();

    for (; ix + 4 <= simd_end; ix += 4) {
        const int32_t o0 = x0_3[ix + 0];
        const int32_t o1 = x0_3[ix + 1];
        const int32_t o2 = x0_3[ix + 2];
        const int32_t o3 = x0_3[ix + 3];
        // Pack 4 x 8B loads (each holds [B0,G0,R0,B1,G1,R1,x,x]) into one YMM per row
        __m128i a_lo = _mm_unpacklo_epi64(
            _mm_loadl_epi64(reinterpret_cast<const __m128i*>(r0 + o0)),
            _mm_loadl_epi64(reinterpret_cast<const __m128i*>(r0 + o1))
        );
        __m128i a_hi = _mm_unpacklo_epi64(
            _mm_loadl_epi64(reinterpret_cast<const __m128i*>(r0 + o2)),
            _mm_loadl_epi64(reinterpret_cast<const __m128i*>(r0 + o3))
        );
        __m256i row0 = _mm256_shuffle_epi8(_mm256_set_m128i(a_hi, a_lo), shuf_bgr_to_rrggbb);

        __m128i b_lo = _mm_unpacklo_epi64(
            _mm_loadl_epi64(reinterpret_cast<const __m128i*>(r1 + o0)),
            _mm_loadl_epi64(reinterpret_cast<const __m128i*>(r1 + o1))
        );
        __m128i b_hi = _mm_unpacklo_epi64(
            _mm_loadl_epi64(reinterpret_cast<const __m128i*>(r1 + o2)),
            _mm_loadl_epi64(reinterpret_cast<const __m128i*>(r1 + o3))
        );
        __m256i row1 = _mm256_shuffle_epi8(_mm256_set_m128i(b_hi, b_lo), shuf_bgr_to_rrggbb);

        __m256i wxh = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wpack + static_cast<size_t>(ix) * 8));
        __m256i h0 = _mm256_maddubs_epi16(row0, wxh); // [px0(4xi16), px1(4xi16) | px2(4xi16), px3(4xi16)]
        __m256i h1 = _mm256_maddubs_epi16(row1, wxh);

        __m256i lo = _mm256_unpacklo_epi16(h0, h1); // [px0 | px2]
        __m256i hi = _mm256_unpackhi_epi16(h0, h1); // [px1 | px3]
        __m256i d_lo = _mm256_srai_epi32(_mm256_add_epi32(_mm256_madd_epi16(lo, v_wy), v4096), 13);
        __m256i d_hi = _mm256_srai_epi32(_mm256_add_epi32(_mm256_madd_epi16(hi, v_wy), v4096), 13);
        __m256i p16 = _mm256_packus_epi32(d_lo, d_hi); // [px0, px1 | px2, px3]
        __m128i p8 = _mm_packus_epi16(_mm256_castsi256_si128(p16), _mm256_extracti128_si256(p16, 1));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + static_cast<size_t>(ix) * 4), p8);
    }
#endif
    for (; ix < lb_w; ++ix) {
        const uint8_t* p00 = r0 + x0_3[ix];
        const uint8_t* p01 = r0 + x1_3[ix];
        const uint8_t* p10 = r1 + x0_3[ix];
        const uint8_t* p11 = r1 + x1_3[ix];
        const int32_t iw = xlut.iwx_q6[ix];
        const int32_t w = xlut.wx_q6[ix];
        int32_t hr0 = p00[2] * iw + p01[2] * w;
        int32_t hr1 = p10[2] * iw + p11[2] * w;
        int32_t hg0 = p00[1] * iw + p01[1] * w;
        int32_t hg1 = p10[1] * iw + p11[1] * w;
        int32_t hb0 = p00[0] * iw + p01[0] * w;
        int32_t hb1 = p10[0] * iw + p11[0] * w;
        dst[ix * 4 + 0] = static_cast<uint8_t>((hr0 * iwy_q7 + hr1 * wy_q7 + 4096) >> 13);
        dst[ix * 4 + 1] = static_cast<uint8_t>((hg0 * iwy_q7 + hg1 * wy_q7 + 4096) >> 13);
        dst[ix * 4 + 2] = static_cast<uint8_t>((hb0 * iwy_q7 + hb1 * wy_q7 + 4096) >> 13);
        dst[ix * 4 + 3] = 0u;
    }
    uint32_t* d32 = reinterpret_cast<uint32_t*>(dst);
    for (int32_t x = lb_w; x < dst_w; ++x) d32[x] = pad_px;
}

#if defined(__AVX2__)
static inline __m256i vnni_dpbusd(__m256i acc, __m256i a_u8, __m256i b_i8) {
#if defined(__AVXVNNI__)
    return _mm256_dpbusd_epi32(acc, a_u8, b_i8);
#else
    const __m256i ones = _mm256_set1_epi16(1);
    __m256i prod16 = _mm256_maddubs_epi16(a_u8, b_i8);
    return _mm256_add_epi32(acc, _mm256_madd_epi16(prod16, ones));
#endif
}

static inline __m256i broadcast_u8x4(const uint8_t* p) {
    int32_t v;
    std::memcpy(&v, p, 4);
    return _mm256_set1_epi32(v);
}

// Fast zero-branch AVX2 requantize + ReLU + clamp[0,255] + store 16 u8 channels.
// Pre-multiplied `esc[16]` and `eb[16]` are loaded from L1d directly in epilogue so 0 YMM
// registers are occupied during the inner VNNI accumulation loop!
template <bool HAS_RES, bool MASK_TAIL>
[[gnu::always_inline]]
static inline void epilogue_store_16u8_fast(
    __m256i a0,
    __m256i a1,
    const float* __restrict__ esc,
    const float* __restrict__ eb,
    float eff_res_s,
    const uint8_t* __restrict__ res_ptr,
    __m128i ch_mask,
    uint8_t* __restrict__ dst_ptr
) {
    const __m256 v255 = _mm256_set1_ps(255.0f);
    __m256 f0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(a0), _mm256_load_ps(esc), _mm256_load_ps(eb));
    __m256 f1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(a1), _mm256_load_ps(esc + 8), _mm256_load_ps(eb + 8));
    if constexpr (HAS_RES) {
        const __m256 vr = _mm256_set1_ps(eff_res_s);
        __m128i rb = _mm_loadu_si128(reinterpret_cast<const __m128i*>(res_ptr));
        __m256 r0 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(rb));
        __m256 r1 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(rb, 8)));
        f0 = _mm256_fmadd_ps(r0, vr, f0);
        f1 = _mm256_fmadd_ps(r1, vr, f1);
    }
    // Clamp upper bound to 255.0f; vpackusdw saturates negative i32 -> 0 (ReLU + clamp>=0 free!)
    f0 = _mm256_min_ps(f0, v255);
    f1 = _mm256_min_ps(f1, v255);
    __m256i p16 = _mm256_permute4x64_epi64(
        _mm256_packus_epi32(_mm256_cvtps_epi32(f0), _mm256_cvtps_epi32(f1)), 0xD8);
    __m128i p8 = _mm_packus_epi16(_mm256_castsi256_si128(p16), _mm256_extracti128_si256(p16, 1));
    if constexpr (MASK_TAIL) {
        p8 = _mm_and_si128(p8, ch_mask);
    }
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst_ptr), p8);
}

// Fast zero-branch AVX2 requantize + store 8 u8 channels (for C % 16 == 8 tail, e.g. 24-ch layers!)
template <bool HAS_RES>
[[gnu::always_inline]]
static inline void epilogue_store_8u8_fast(
    __m256i a0,
    const float* __restrict__ esc,
    const float* __restrict__ eb,
    float eff_res_s,
    const uint8_t* __restrict__ res_ptr,
    uint8_t* __restrict__ dst_ptr
) {
    const __m256 v255 = _mm256_set1_ps(255.0f);
    __m256 f0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(a0), _mm256_load_ps(esc), _mm256_load_ps(eb));
    if constexpr (HAS_RES) {
        __m128i rb = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(res_ptr));
        __m256 r0 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(rb));
        f0 = _mm256_fmadd_ps(r0, _mm256_set1_ps(eff_res_s), f0);
    }
    f0 = _mm256_min_ps(f0, v255);
    __m256i q0 = _mm256_cvtps_epi32(f0);
    __m256i p16 = _mm256_permute4x64_epi64(_mm256_packus_epi32(q0, q0), 0xD8);
    __m128i p8 = _mm_packus_epi16(_mm256_castsi256_si128(p16), _mm256_castsi256_si128(p16));
    _mm_storel_epi64(reinterpret_cast<__m128i*>(dst_ptr), p8);
}
#endif

#if defined(__AVX2__) && defined(__FMA__)
#if defined(__AVXVNNI__) && defined(__x86_64__)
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

// Zero-spill register-pinned x86_64 AVX-VNNI OC_BLK=16 x OW_BLK=6 accumulator (2x ig-unrolled
// with alternating ymm2/ymm3 broadcasts to saturate dual-port vpdpbusd & hide broadcast latency!).
[[gnu::always_inline]]
static inline void vnni_accum_16x6_asm(const VnniAsmArgs* args) {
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
        "mov 56(%[a]), %%r8\n\t"                 // r8  = wp
        "mov 32(%[a]), %%rdx\n\t"                // rdx = x_step
        "xor %%rcx, %%rcx\n\t"                   // rcx = ky = 0
        "1:\n\t"
        "mov 0(%[a]), %%rax\n\t"                 // rax = rows
        "mov (%%rax, %%rcx, 8), %%rsi\n\t"       // rsi = rows[ky]
        "test %%rsi, %%rsi\n\t"
        "jz 4f\n\t"
        "add 16(%[a]), %%rsi\n\t"                // rsi = rows[ky] + ix0b
        "mov 8(%[a]), %%rdi\n\t"                 // rdi = kx counter = ks
        "2:\n\t"
        "mov %%rsi, %%r9\n\t"                    // r9  = p0
        "lea (%%rsi, %%rdx, 2), %%r10\n\t"
        "add %%rdx, %%r10\n\t"                   // r10 = p3 = p0 + 3*xs
        "mov 40(%[a]), %%r11\n\t"                // r11 = ic4b
        "cmp $8, %%r11\n\t"
        "jl 6f\n\t"
        "3:\n\t"                                 // HOT 2x-unrolled ig loop (24 vpdpbusd/iter, 0 spills!)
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
        // Second ig step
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
        "add 24(%[a]), %%rsi\n\t"                // next kx (+in_c_pad)
        "dec %%rdi\n\t"
        "jnz 2b\n\t"
        "jmp 5f\n\t"
        "4:\n\t"
        "mov 8(%[a]), %%rax\n\t"
        "imul 48(%[a]), %%rax\n\t"               // ks * wtb
        "add %%rax, %%r8\n\t"
        "5:\n\t"
        "inc %%rcx\n\t"
        "cmp 8(%[a]), %%rcx\n\t"
        "jne 1b\n\t"
        "mov 64(%[a]), %%rax\n\t"                // rax = out_acc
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

// Dedicated zero-spill stem VNNI accumulator (ic4 == 1, kx IS the inner loop — eliminates 36x
// redundant inner-loop setup in 6x6 s=4 stem!)
[[gnu::always_inline]]
static inline void stem_vnni_accum_16x6_asm(const VnniAsmArgs* args) {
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
        "mov 56(%[a]), %%r8\n\t"                 // r8  = wp
        "mov 32(%[a]), %%rdx\n\t"                // rdx = x_step (stride * 4)
        "mov 0(%[a]), %%rsi\n\t"                 // rsi = rows
        "mov 8(%[a]), %%r11\n\t"                 // r11 = ks
        "xor %%rcx, %%rcx\n\t"                   // rcx = ky = 0
        "1:\n\t"
        "mov (%%rsi, %%rcx, 8), %%r9\n\t"        // r9 = rows[ky]
        "add 16(%[a]), %%r9\n\t"                 // r9 = p0
        "lea (%%r9, %%rdx, 2), %%r10\n\t"
        "add %%rdx, %%r10\n\t"                   // r10 = p3 = p0 + 3*xs
        "mov %%r11, %%rdi\n\t"                   // rdi = kx counter = ks
        "2:\n\t"                                 // HOT kx loop (NO ig loop!)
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

// Zero-spill register-pinned x86_64 AVX-VNNI OC_BLK=8 x OW_BLK=12 exact tail accumulator (24-ch layers!)
[[gnu::always_inline]]
static inline void vnni_accum_8x12_asm(const VnniAsmArgs* args) {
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
        "mov 56(%[a]), %%r8\n\t"                 // r8  = wp
        "mov 32(%[a]), %%rdx\n\t"                // rdx = xs
        "xor %%rcx, %%rcx\n\t"                   // ky = 0
        "1:\n\t"
        "mov 0(%[a]), %%rax\n\t"
        "mov (%%rax, %%rcx, 8), %%rsi\n\t"
        "test %%rsi, %%rsi\n\t"
        "jz 4f\n\t"
        "add 16(%[a]), %%rsi\n\t"
        "mov 8(%[a]), %%rdi\n\t"                 // kx counter
        "2:\n\t"
        "mov %%rsi, %%r9\n\t"                    // r9  = p0
        "lea (%%rsi, %%rdx, 2), %%r10\n\t"
        "add %%rdx, %%r10\n\t"                   // r10 = p3
        "lea (%%r10, %%rdx, 2), %%rax\n\t"
        "add %%rdx, %%rax\n\t"                   // rax = p6
        "mov 40(%[a]), %%r11\n\t"                // r11 = ic4b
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
        "add %%rdx, %%rax\n\t"                   // rax = p9
        "vpbroadcastd (%%rax), %%ymm2\n\t"
        "%{vex%} vpdpbusd %%ymm0, %%ymm2, %%ymm13\n\t"
        "vpbroadcastd (%%rax, %%rdx, 1), %%ymm2\n\t"
        "%{vex%} vpdpbusd %%ymm0, %%ymm2, %%ymm14\n\t"
        "vpbroadcastd (%%rax, %%rdx, 2), %%ymm2\n\t"
        "%{vex%} vpdpbusd %%ymm0, %%ymm2, %%ymm15\n\t"
        "lea (%%r10, %%rdx, 2), %%rax\n\t"
        "add %%rdx, %%rax\n\t"                   // restore rax = p6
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

// Isolated zero-spill AVX-VNNI stem microkernel (12 acc + 2 w + 1 x = 15 YMM, 0 stack spills!)
template <int KS, int STRIDE>
[[gnu::noinline]]
static void stem_vnni_micro_row_16x6(
    const uint8_t* __restrict__ rbase,
    int32_t row_stride_b,
    int32_t out_w,
    int32_t out_c_pad,
    const int8_t* __restrict__ wb,
    const float* __restrict__ esc,
    const float* __restrict__ eb,
    uint8_t* __restrict__ out_row
) {
    constexpr size_t X_STEP = static_cast<size_t>(STRIDE) * 4;
    const __m128i dummy_mask = _mm_set1_epi8(-1);
    const uint8_t* srows[KS];
    for (int32_t ky = 0; ky < KS; ++ky) srows[ky] = rbase + static_cast<size_t>(ky) * row_stride_b;
    int32_t ox = 0;
    for (; ox + 6 <= out_w; ox += 6) {
#if defined(__AVXVNNI__) && defined(__x86_64__)
        alignas(32) __m256i acc[12];
        VnniAsmArgs args{srows, KS, static_cast<int64_t>(ox * STRIDE) * 4, 4, static_cast<int64_t>(X_STEP), 4, 64, wb, acc};
        stem_vnni_accum_16x6_asm(&args);
        epilogue_store_16u8_fast<false, false>(acc[0],  acc[1],  esc, eb, 0.0f, nullptr, dummy_mask, out_row + static_cast<size_t>(ox + 0) * out_c_pad);
        epilogue_store_16u8_fast<false, false>(acc[2],  acc[3],  esc, eb, 0.0f, nullptr, dummy_mask, out_row + static_cast<size_t>(ox + 1) * out_c_pad);
        epilogue_store_16u8_fast<false, false>(acc[4],  acc[5],  esc, eb, 0.0f, nullptr, dummy_mask, out_row + static_cast<size_t>(ox + 2) * out_c_pad);
        epilogue_store_16u8_fast<false, false>(acc[6],  acc[7],  esc, eb, 0.0f, nullptr, dummy_mask, out_row + static_cast<size_t>(ox + 3) * out_c_pad);
        epilogue_store_16u8_fast<false, false>(acc[8],  acc[9],  esc, eb, 0.0f, nullptr, dummy_mask, out_row + static_cast<size_t>(ox + 4) * out_c_pad);
        epilogue_store_16u8_fast<false, false>(acc[10], acc[11], esc, eb, 0.0f, nullptr, dummy_mask, out_row + static_cast<size_t>(ox + 5) * out_c_pad);
#else
        __m256i a00 = _mm256_setzero_si256(), a10 = _mm256_setzero_si256();
        __m256i a01 = _mm256_setzero_si256(), a11 = _mm256_setzero_si256();
        __m256i a02 = _mm256_setzero_si256(), a12 = _mm256_setzero_si256();
        __m256i a03 = _mm256_setzero_si256(), a13 = _mm256_setzero_si256();
        __m256i a04 = _mm256_setzero_si256(), a14 = _mm256_setzero_si256();
        __m256i a05 = _mm256_setzero_si256(), a15 = _mm256_setzero_si256();
        const size_t x0_b = static_cast<size_t>(ox * STRIDE) * 4;
        const int8_t* __restrict__ wp = wb;
        for (int32_t ky = 0; ky < KS; ++ky) {
            const uint8_t* __restrict__ p0 = srows[ky] + x0_b;
            for (int32_t kx = 0; kx < KS; ++kx) {
                __m256i w0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wp));
                __m256i w1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wp + 32));
                wp += 64;
                __m256i x;
                x = broadcast_u8x4(p0);              a00 = vnni_dpbusd(a00, x, w0); a10 = vnni_dpbusd(a10, x, w1);
                x = broadcast_u8x4(p0 + X_STEP);     a01 = vnni_dpbusd(a01, x, w0); a11 = vnni_dpbusd(a11, x, w1);
                x = broadcast_u8x4(p0 + 2 * X_STEP); a02 = vnni_dpbusd(a02, x, w0); a12 = vnni_dpbusd(a12, x, w1);
                x = broadcast_u8x4(p0 + 3 * X_STEP); a03 = vnni_dpbusd(a03, x, w0); a13 = vnni_dpbusd(a13, x, w1);
                x = broadcast_u8x4(p0 + 4 * X_STEP); a04 = vnni_dpbusd(a04, x, w0); a14 = vnni_dpbusd(a14, x, w1);
                x = broadcast_u8x4(p0 + 5 * X_STEP); a05 = vnni_dpbusd(a05, x, w0); a15 = vnni_dpbusd(a15, x, w1);
                p0 += 4;
            }
        }
        epilogue_store_16u8_fast<false, false>(a00, a10, esc, eb, 0.0f, nullptr, dummy_mask, out_row + static_cast<size_t>(ox + 0) * out_c_pad);
        epilogue_store_16u8_fast<false, false>(a01, a11, esc, eb, 0.0f, nullptr, dummy_mask, out_row + static_cast<size_t>(ox + 1) * out_c_pad);
        epilogue_store_16u8_fast<false, false>(a02, a12, esc, eb, 0.0f, nullptr, dummy_mask, out_row + static_cast<size_t>(ox + 2) * out_c_pad);
        epilogue_store_16u8_fast<false, false>(a03, a13, esc, eb, 0.0f, nullptr, dummy_mask, out_row + static_cast<size_t>(ox + 3) * out_c_pad);
        epilogue_store_16u8_fast<false, false>(a04, a14, esc, eb, 0.0f, nullptr, dummy_mask, out_row + static_cast<size_t>(ox + 4) * out_c_pad);
        epilogue_store_16u8_fast<false, false>(a05, a15, esc, eb, 0.0f, nullptr, dummy_mask, out_row + static_cast<size_t>(ox + 5) * out_c_pad);
#endif
    }
    for (; ox < out_w; ++ox) {
        __m256i a0 = _mm256_setzero_si256(), a1 = _mm256_setzero_si256();
        const size_t x0_b = static_cast<size_t>(ox * STRIDE) * 4;
        const int8_t* __restrict__ wp = wb;
        for (int32_t ky = 0; ky < KS; ++ky) {
            const uint8_t* __restrict__ rp = srows[ky] + x0_b;
            for (int32_t kx = 0; kx < KS; ++kx) {
                __m256i x = broadcast_u8x4(rp + kx * 4);
                a0 = vnni_dpbusd(a0, x, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wp)));
                a1 = vnni_dpbusd(a1, x, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wp + 32)));
                wp += 64;
            }
        }
        epilogue_store_16u8_fast<false, false>(a0, a1, esc, eb, 0.0f, nullptr, dummy_mask, out_row + static_cast<size_t>(ox) * out_c_pad);
    }
}

template <int KS, int STRIDE>
static void run_bgr_stem_vnni_spec(const LaminarCpuOp& op, const HybridTaskCtx& ctx, bool use_ecores) {
    const int32_t src_h = op.extra0;
    const int32_t src_w = op.extra1;
    const int32_t dst_h = op.in_h;
    const int32_t dst_w = op.in_w;
    const int32_t out_ch = op.out_ch;
    const int32_t out_h = op.out_h;
    const int32_t out_w = op.out_w;
    const int32_t pad = op.pad;
    const int32_t oc16 = (out_ch + 15) / 16;
    const int32_t out_c_pad = pad_up(out_ch, 8);
    constexpr int32_t KK = KS * KS;
    constexpr int32_t BAND_OY = (KS == 6) ? 8 : 16;
    constexpr int32_t PAD_R = KS + 8;
    const int32_t row_stride_px = pad + dst_w + PAD_R;
    const int32_t row_stride_b = row_stride_px * 4;

    const double scale = std::min(static_cast<double>(dst_w) / src_w, static_cast<double>(dst_h) / src_h);
    const int32_t lb_w = std::clamp(static_cast<int32_t>(std::llround(src_w * scale)), 1, dst_w);
    const int32_t lb_h = std::clamp(static_cast<int32_t>(std::llround(src_h * scale)), 1, dst_h);
    const float inv_sx = static_cast<float>(static_cast<double>(src_w) / lb_w);
    const float inv_sy = static_cast<float>(static_cast<double>(src_h) / lb_h);
    const uint8_t pad_val = static_cast<uint8_t>(op.extra2);
    const float inv_out_s = op.scale0;

    const int8_t* __restrict__ w_all = reinterpret_cast<const int8_t*>(op.w_ptr);
    const float* __restrict__ b_all = op.b_ptr;
    const float* __restrict__ sc_all = op.scale_ptr;
    uint8_t* __restrict__ out_all = op.out_ptr;

    const int32_t num_bands = (out_h + BAND_OY - 1) / BAND_OY;
    const int32_t tail_res = std::min(num_bands / 3, ctx.n_pcores * 2);

    const auto& xlut = get_x_lut_u8(src_w, lb_w, inv_sx);
    const int32_t max_in_rows = (BAND_OY - 1) * STRIDE + KS;
    const size_t need_bytes = static_cast<size_t>(max_in_rows) * row_stride_b;

    parallel_for_hybrid(ctx, num_bands, 1, tail_res, use_ecores, [&](int32_t b_lo, int32_t b_hi) {
        thread_local std::vector<uint8_t> band_rgb0;
        if (band_rgb0.size() < need_bytes) band_rgb0.resize(need_bytes);
        for (int32_t bi = b_lo; bi < b_hi; ++bi) {
            const int32_t oy0 = bi * BAND_OY;
            const int32_t oy1 = std::min(out_h, oy0 + BAND_OY);
            const int32_t iy_start = oy0 * STRIDE - pad;
            const int32_t n_in_rows = (oy1 - 1 - oy0) * STRIDE + KS;

            // Step A: Resize each unique input row in this band ONCE into private L2 RGB0 buffer!
            for (int32_t r = 0; r < n_in_rows; ++r) {
                sample_letterbox_row_rgb0_u8(
                    op.in_ptr, src_h, src_w, dst_h, dst_w, lb_h, lb_w,
                    iy_start + r, inv_sy, pad_val, pad, PAD_R, xlut,
                    band_rgb0.data() + static_cast<size_t>(r) * row_stride_b
                );
            }

            // Step B: Hardware AVX-VNNI vpdpbusd Stem Conv (zero border branches, 0 YMM spills!)
            for (int32_t ob = 0; ob < oc16; ++ob) {
                const int8_t* __restrict__ wb = w_all + static_cast<size_t>(ob) * KK * 64;
                alignas(32) float esc[16];
                alignas(32) float eb[16];
                for (int32_t l = 0; l < 16; ++l) {
                    const int32_t c = ob * 16 + l;
                    esc[l] = (c < out_ch) ? (sc_all[c] * inv_out_s) : 0.0f;
                    eb[l] = (c < out_ch) ? (b_all[c] * inv_out_s) : 0.0f;
                }
                const bool full16 = (ob * 16 + 16 <= out_ch);
                const bool exact8 = (!full16 && ob * 16 + 8 == out_ch);
                alignas(16) uint8_t mask_arr[16];
                if (!full16 && !exact8) {
                    for (int32_t l = 0; l < 16; ++l) mask_arr[l] = (ob * 16 + l < out_ch) ? 0xFFu : 0x00u;
                }
                const __m128i ch_mask = (!full16 && !exact8)
                    ? _mm_load_si128(reinterpret_cast<const __m128i*>(mask_arr))
                    : _mm_set1_epi8(-1);

                for (int32_t oy = oy0; oy < oy1; ++oy) {
                    uint8_t* __restrict__ out_row = out_all + static_cast<size_t>(oy) * out_w * out_c_pad + ob * 16;
                    const uint8_t* __restrict__ rbase = band_rgb0.data() + static_cast<size_t>((oy - oy0) * STRIDE) * row_stride_b;
                    if (full16) {
                        stem_vnni_micro_row_16x6<KS, STRIDE>(rbase, row_stride_b, out_w, out_c_pad, wb, esc, eb, out_row);
                    } else if (exact8) {
                        for (int32_t ox = 0; ox < out_w; ++ox) {
                            __m256i a0 = _mm256_setzero_si256();
                            const size_t x0_b = static_cast<size_t>(ox * STRIDE) * 4;
                            const int8_t* __restrict__ wp = wb;
                            for (int32_t ky = 0; ky < KS; ++ky) {
                                const uint8_t* __restrict__ rp = rbase + static_cast<size_t>(ky) * row_stride_b + x0_b;
                                for (int32_t kx = 0; kx < KS; ++kx) {
                                    __m256i x = broadcast_u8x4(rp + kx * 4);
                                    a0 = vnni_dpbusd(a0, x, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wp)));
                                    wp += 64;
                                }
                            }
                            epilogue_store_8u8_fast<false>(a0, esc, eb, 0.0f, nullptr, out_row + static_cast<size_t>(ox) * out_c_pad);
                        }
                    } else {
                        for (int32_t ox = 0; ox < out_w; ++ox) {
                            __m256i a0 = _mm256_setzero_si256(), a1 = _mm256_setzero_si256();
                            const size_t x0_b = static_cast<size_t>(ox * STRIDE) * 4;
                            const int8_t* __restrict__ wp = wb;
                            for (int32_t ky = 0; ky < KS; ++ky) {
                                const uint8_t* __restrict__ rp = rbase + static_cast<size_t>(ky) * row_stride_b + x0_b;
                                for (int32_t kx = 0; kx < KS; ++kx) {
                                    __m256i x = broadcast_u8x4(rp + kx * 4);
                                    a0 = vnni_dpbusd(a0, x, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wp)));
                                    a1 = vnni_dpbusd(a1, x, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wp + 32)));
                                    wp += 64;
                                }
                            }
                            epilogue_store_16u8_fast<false, true>(a0, a1, esc, eb, 0.0f, nullptr, ch_mask, out_row + static_cast<size_t>(ox) * out_c_pad);
                        }
                    }
                }
            }
        }
    });
}
#endif

static void run_bgr_letterbox_stem_vnni(const LaminarCpuOp& op, const HybridTaskCtx& ctx, bool use_ecores) {
#if defined(__AVX2__) && defined(__FMA__)
    if (op.kernel_size == 3 && op.stride == 2) { run_bgr_stem_vnni_spec<3, 2>(op, ctx, use_ecores); return; }
    if (op.kernel_size == 6 && op.stride == 4) { run_bgr_stem_vnni_spec<6, 4>(op, ctx, use_ecores); return; }
#endif
    // Portable exact integer fallback (ARM64 / general ks, stride)
    const int32_t src_h = op.extra0;
    const int32_t src_w = op.extra1;
    const int32_t dst_h = op.in_h;
    const int32_t dst_w = op.in_w;
    const int32_t out_ch = op.out_ch;
    const int32_t out_h = op.out_h;
    const int32_t out_w = op.out_w;
    const int32_t ks = op.kernel_size;
    const int32_t stride = op.stride;
    const int32_t pad = op.pad;
    const int32_t oc16 = (out_ch + 15) / 16;
    const int32_t out_c_pad = pad_up(out_ch, 8);
    const int32_t kk = ks * ks;
    const int32_t pad_r = ks + 4;
    const int32_t row_stride_b = (pad + dst_w + pad_r) * 4;

    const double scale = std::min(static_cast<double>(dst_w) / src_w, static_cast<double>(dst_h) / src_h);
    const int32_t lb_w = std::clamp(static_cast<int32_t>(std::llround(src_w * scale)), 1, dst_w);
    const int32_t lb_h = std::clamp(static_cast<int32_t>(std::llround(src_h * scale)), 1, dst_h);
    const float inv_sx = static_cast<float>(static_cast<double>(src_w) / lb_w);
    const float inv_sy = static_cast<float>(static_cast<double>(src_h) / lb_h);
    const uint8_t pad_val = static_cast<uint8_t>(op.extra2);
    const float inv_out_s = op.scale0;

    const int8_t* __restrict__ w_all = reinterpret_cast<const int8_t*>(op.w_ptr);
    const float* __restrict__ b_all = op.b_ptr;
    const float* __restrict__ sc_all = op.scale_ptr;
    uint8_t* __restrict__ out_all = op.out_ptr;

    const auto& xlut = get_x_lut_u8(src_w, lb_w, inv_sx);
    const size_t need = static_cast<size_t>(ks) * row_stride_b;

    parallel_for_hybrid(ctx, out_h, 2, ctx.n_pcores * 2, use_ecores, [&](int32_t y_lo, int32_t y_hi) {
        thread_local std::vector<uint8_t> row_buf;
        if (row_buf.size() < need) row_buf.resize(need);
        for (int32_t oy = y_lo; oy < y_hi; ++oy) {
            for (int32_t ky = 0; ky < ks; ++ky) {
                sample_letterbox_row_rgb0_u8(
                    op.in_ptr, src_h, src_w, dst_h, dst_w, lb_h, lb_w,
                    oy * stride + ky - pad, inv_sy, pad_val, pad, pad_r, xlut,
                    row_buf.data() + static_cast<size_t>(ky) * row_stride_b
                );
            }
            uint8_t* out_row = out_all + static_cast<size_t>(oy) * out_w * out_c_pad;
            for (int32_t ob = 0; ob < oc16; ++ob) {
                const int8_t* wb = w_all + static_cast<size_t>(ob) * kk * 64;
                for (int32_t ox = 0; ox < out_w; ++ox) {
                    int32_t acc[16] = {};
                    const size_t x0_b = static_cast<size_t>(ox * stride) * 4;
                    for (int32_t ky = 0; ky < ks; ++ky) {
                        const uint8_t* rp = row_buf.data() + static_cast<size_t>(ky) * row_stride_b + x0_b;
                        for (int32_t kx = 0; kx < ks; ++kx) {
                            const uint8_t* px = rp + kx * 4;
                            const int8_t* wp = wb + static_cast<size_t>(ky * ks + kx) * 64;
                            for (int32_t half = 0; half < 2; ++half) {
                                const int8_t* wh = wp + half * 32;
                                for (int32_t ol = 0; ol < 8; ++ol) {
                                    acc[half * 8 + ol] +=
                                        int32_t(px[0]) * int32_t(wh[ol * 4 + 0]) +
                                        int32_t(px[1]) * int32_t(wh[ol * 4 + 1]) +
                                        int32_t(px[2]) * int32_t(wh[ol * 4 + 2]);
                                }
                            }
                        }
                    }
                    uint8_t* dst = out_row + static_cast<size_t>(ox) * out_c_pad + ob * 16;
                    const int32_t lim = std::min(16, out_c_pad - ob * 16);
                    for (int32_t l = 0; l < lim; ++l) {
                        int32_t c = ob * 16 + l;
                        if (c >= out_ch) { dst[l] = 0u; continue; }
                        float f = static_cast<float>(acc[l]) * sc_all[c] + b_all[c];
                        if (op.relu && f < 0.0f) f = 0.0f;
                        dst[l] = quant_u8(f, inv_out_s);
                    }
                }
            }
        }
    });
}

static inline void sample_letterbox_row_f32(
    const uint8_t* __restrict__ src_bgr,
    int32_t src_h,
    int32_t src_w,
    int32_t dst_w,
    int32_t lb_h,
    int32_t lb_w,
    int32_t iy,
    int32_t dst_h,
    float inv_sy,
    float pad_f,
    const BilinearXEntryF32* __restrict__ xlut,
    float* __restrict__ dst_rgb
) {
    constexpr float INV255 = 1.0f / 255.0f;
    if (iy < 0 || iy >= dst_h) {
        std::memset(dst_rgb, 0, static_cast<size_t>(dst_w) * 3 * sizeof(float));
        return;
    }
    if (iy >= lb_h) {
        for (int32_t i = 0; i < dst_w * 3; ++i) dst_rgb[i] = pad_f;
        return;
    }
    float fy = (static_cast<float>(iy) + 0.5f) * inv_sy - 0.5f;
    if (fy < 0.0f) fy = 0.0f;
    const float max_y = static_cast<float>(src_h - 1);
    if (fy > max_y) fy = max_y;
    int32_t y0 = static_cast<int32_t>(fy);
    int32_t y1 = (y0 + 1 < src_h) ? (y0 + 1) : (src_h - 1);
    const float wy = fy - static_cast<float>(y0);
    const float iwy = 1.0f - wy;
    const float iwy_s = iwy * INV255;
    const float wy_s = wy * INV255;
    const uint8_t* __restrict__ r0 = src_bgr + static_cast<size_t>(y0) * src_w * 3;
    const uint8_t* __restrict__ r1 = src_bgr + static_cast<size_t>(y1) * src_w * 3;
    for (int32_t ix = 0; ix < lb_w; ++ix) {
        const auto e = xlut[ix];
        const float w00 = iwy_s * e.iwx;
        const float w01 = iwy_s * e.wx;
        const float w10 = wy_s * e.iwx;
        const float w11 = wy_s * e.wx;
        const uint8_t* p00 = r0 + e.x0_3;
        const uint8_t* p01 = r0 + e.x1_3;
        const uint8_t* p10 = r1 + e.x0_3;
        const uint8_t* p11 = r1 + e.x1_3;
        dst_rgb[ix * 3 + 0] = w00 * p00[2] + w01 * p01[2] + w10 * p10[2] + w11 * p11[2];
        dst_rgb[ix * 3 + 1] = w00 * p00[1] + w01 * p01[1] + w10 * p10[1] + w11 * p11[1];
        dst_rgb[ix * 3 + 2] = w00 * p00[0] + w01 * p01[0] + w10 * p10[0] + w11 * p11[0];
    }
    for (int32_t ix = lb_w; ix < dst_w; ++ix) {
        dst_rgb[ix * 3 + 0] = pad_f;
        dst_rgb[ix * 3 + 1] = pad_f;
        dst_rgb[ix * 3 + 2] = pad_f;
    }
}

static void run_bgr_letterbox_stem(const LaminarCpuOp& op, bool out_u8, const HybridTaskCtx& ctx, bool use_ecores) {
    const int32_t src_h = op.extra0;
    const int32_t src_w = op.extra1;
    const int32_t dst_h = op.in_h;
    const int32_t dst_w = op.in_w;
    const int32_t out_ch = op.out_ch;
    const int32_t out_h = op.out_h;
    const int32_t out_w = op.out_w;
    const int32_t ks = op.kernel_size;
    const int32_t stride = op.stride;
    const int32_t pad = op.pad;
    const int32_t oc_blocks = (out_ch + 7) / 8;
    const int32_t out_c_pad = pad_up(out_ch, 8);
    const int32_t band_oy = (ks >= 6) ? 8 : 16;

    const double scale = std::min(static_cast<double>(dst_w) / src_w, static_cast<double>(dst_h) / src_h);
    const int32_t lb_w = std::clamp(static_cast<int32_t>(std::llround(src_w * scale)), 1, dst_w);
    const int32_t lb_h = std::clamp(static_cast<int32_t>(std::llround(src_h * scale)), 1, dst_h);
    const float inv_sx = static_cast<float>(static_cast<double>(src_w) / lb_w);
    const float inv_sy = static_cast<float>(static_cast<double>(src_h) / lb_h);
    const float pad_f = static_cast<float>(op.extra2) / 255.0f;
    const float inv_out_s = op.scale0;

    const float* __restrict__ w_p = reinterpret_cast<const float*>(op.w_ptr);
    const float* __restrict__ b_p = op.b_ptr;
    const int32_t kk = ks * ks;
    const int32_t num_bands = (out_h + band_oy - 1) / band_oy;

    const auto& xlut = get_x_lut_f32(src_w, lb_w, inv_sx);
    const int32_t max_in_rows = (band_oy - 1) * stride + ks;
    const size_t row_floats = static_cast<size_t>(dst_w) * 3;
    const size_t need = static_cast<size_t>(max_in_rows) * row_floats;

    parallel_for_hybrid(ctx, num_bands, 1, ctx.n_pcores * 2, use_ecores, [&](int32_t b_lo, int32_t b_hi) {
        thread_local std::vector<float> band_buf;
        if (band_buf.size() < need) band_buf.resize(need);
        for (int32_t bi = b_lo; bi < b_hi; ++bi) {
            const int32_t oy0 = bi * band_oy;
            const int32_t oy1 = std::min(out_h, oy0 + band_oy);
            const int32_t iy_start = oy0 * stride - pad;
            const int32_t n_in_rows = (oy1 - 1 - oy0) * stride + ks;
            for (int32_t r = 0; r < n_in_rows; ++r) {
                sample_letterbox_row_f32(
                    op.in_ptr, src_h, src_w, dst_w, lb_h, lb_w, iy_start + r, dst_h,
                    inv_sy, pad_f, xlut.data(), band_buf.data() + static_cast<size_t>(r) * row_floats
                );
            }
            for (int32_t oy = oy0; oy < oy1; ++oy) {
                const float* row_base = band_buf.data() + static_cast<size_t>((oy - oy0) * stride) * row_floats;
                float* __restrict__ out_f = reinterpret_cast<float*>(op.out_ptr) + static_cast<size_t>(oy) * out_w * out_c_pad;
                uint8_t* __restrict__ out_b = op.out_ptr + static_cast<size_t>(oy) * out_w * out_c_pad;

#if defined(__AVX2__) && defined(__FMA__)
                const __m256 vzero = _mm256_setzero_ps();
                const __m256 v255 = _mm256_set1_ps(255.0f);
                const __m256 v_inv_s = _mm256_set1_ps(inv_out_s);
                const int32_t ox_lo = (pad + stride - 1) / stride;
                const int32_t ox_hi = std::min(out_w, (dst_w + pad - ks) / stride + 1);
                const size_t x_step = static_cast<size_t>(stride) * 3;

                auto store_16 = [&](int32_t x, int32_t ob, __m256 a0, __m256 a1, __m128i ch_mask) {
                    if (op.relu) {
                        a0 = _mm256_max_ps(a0, vzero);
                        a1 = _mm256_max_ps(a1, vzero);
                    }
                    if (out_u8) {
                        a0 = _mm256_min_ps(_mm256_mul_ps(a0, v_inv_s), v255);
                        a1 = _mm256_min_ps(_mm256_mul_ps(a1, v_inv_s), v255);
                        __m256i p16 = _mm256_permute4x64_epi64(
                            _mm256_packus_epi32(_mm256_cvtps_epi32(a0), _mm256_cvtps_epi32(a1)), 0xD8);
                        __m128i p8 = _mm_and_si128(
                            _mm_packus_epi16(_mm256_castsi256_si128(p16), _mm256_extracti128_si256(p16, 1)),
                            ch_mask);
                        _mm_storeu_si128(reinterpret_cast<__m128i*>(out_b + x * out_c_pad + ob * 8), p8);
                    } else {
                        _mm256_storeu_ps(out_f + x * out_c_pad + ob * 8, a0);
                        _mm256_storeu_ps(out_f + x * out_c_pad + (ob + 1) * 8, a1);
                    }
                };

                int32_t ob = 0;
                for (; ob + 1 < oc_blocks; ob += 2) {
                    const float* wb0 = w_p + static_cast<size_t>(ob) * kk * 24;
                    const float* wb1 = wb0 + static_cast<size_t>(kk) * 24;
                    const __m256 bv0 = _mm256_loadu_ps(b_p + ob * 8);
                    const __m256 bv1 = _mm256_loadu_ps(b_p + (ob + 1) * 8);
                    alignas(16) uint8_t mask_arr[16];
                    for (int32_t l = 0; l < 16; ++l) mask_arr[l] = (ob * 8 + l < out_ch) ? 0xFFu : 0x00u;
                    const __m128i ch_mask = _mm_load_si128(reinterpret_cast<const __m128i*>(mask_arr));

                    auto do_px = [&](int32_t x) {
                        __m256 a0 = bv0, a1 = bv1;
                        const int32_t ix0 = x * stride - pad;
                        for (int32_t ky = 0; ky < ks; ++ky) {
                            const float* rptr = row_base + static_cast<size_t>(ky) * row_floats;
                            for (int32_t kx = 0; kx < ks; ++kx) {
                                int32_t ix = ix0 + kx;
                                if (static_cast<uint32_t>(ix) >= static_cast<uint32_t>(dst_w)) continue;
                                const float* px = rptr + ix * 3;
                                const float* wp0 = wb0 + (ky * ks + kx) * 24;
                                const float* wp1 = wb1 + (ky * ks + kx) * 24;
                                __m256 r = _mm256_broadcast_ss(px + 0);
                                __m256 g = _mm256_broadcast_ss(px + 1);
                                __m256 b = _mm256_broadcast_ss(px + 2);
                                a0 = _mm256_fmadd_ps(r, _mm256_loadu_ps(wp0 + 0), a0);
                                a1 = _mm256_fmadd_ps(r, _mm256_loadu_ps(wp1 + 0), a1);
                                a0 = _mm256_fmadd_ps(g, _mm256_loadu_ps(wp0 + 8), a0);
                                a1 = _mm256_fmadd_ps(g, _mm256_loadu_ps(wp1 + 8), a1);
                                a0 = _mm256_fmadd_ps(b, _mm256_loadu_ps(wp0 + 16), a0);
                                a1 = _mm256_fmadd_ps(b, _mm256_loadu_ps(wp1 + 16), a1);
                            }
                        }
                        store_16(x, ob, a0, a1, ch_mask);
                    };

                    int32_t ox = 0;
                    for (; ox < ox_lo && ox < out_w; ++ox) do_px(ox);
                    for (; ox + 4 <= ox_hi; ox += 4) {
                        __m256 a00 = bv0, a01 = bv0, a02 = bv0, a03 = bv0;
                        __m256 a10 = bv1, a11 = bv1, a12 = bv1, a13 = bv1;
                        const int32_t ix0 = ox * stride - pad;
                        for (int32_t ky = 0; ky < ks; ++ky) {
                            const float* rptr = row_base + static_cast<size_t>(ky) * row_floats;
                            for (int32_t kx = 0; kx < ks; ++kx) {
                                const float* p0 = rptr + static_cast<size_t>(ix0 + kx) * 3;
                                const float* p1 = p0 + x_step;
                                const float* p2 = p1 + x_step;
                                const float* p3 = p2 + x_step;
                                const float* wp0 = wb0 + (ky * ks + kx) * 24;
                                const float* wp1 = wb1 + (ky * ks + kx) * 24;
                                for (int32_t c = 0; c < 3; ++c) {
                                    __m256 w0 = _mm256_loadu_ps(wp0 + c * 8);
                                    __m256 w1 = _mm256_loadu_ps(wp1 + c * 8);
                                    __m256 x0 = _mm256_broadcast_ss(p0 + c);
                                    a00 = _mm256_fmadd_ps(x0, w0, a00); a10 = _mm256_fmadd_ps(x0, w1, a10);
                                    __m256 x1 = _mm256_broadcast_ss(p1 + c);
                                    a01 = _mm256_fmadd_ps(x1, w0, a01); a11 = _mm256_fmadd_ps(x1, w1, a11);
                                    __m256 x2 = _mm256_broadcast_ss(p2 + c);
                                    a02 = _mm256_fmadd_ps(x2, w0, a02); a12 = _mm256_fmadd_ps(x2, w1, a12);
                                    __m256 x3 = _mm256_broadcast_ss(p3 + c);
                                    a03 = _mm256_fmadd_ps(x3, w0, a03); a13 = _mm256_fmadd_ps(x3, w1, a13);
                                }
                            }
                        }
                        store_16(ox + 0, ob, a00, a10, ch_mask);
                        store_16(ox + 1, ob, a01, a11, ch_mask);
                        store_16(ox + 2, ob, a02, a12, ch_mask);
                        store_16(ox + 3, ob, a03, a13, ch_mask);
                    }
                    for (; ox < out_w; ++ox) do_px(ox);
                }
                for (; ob < oc_blocks; ++ob) {
                    const float* wb_base = w_p + static_cast<size_t>(ob) * kk * 24;
                    const __m256 bv = _mm256_loadu_ps(b_p + ob * 8);
                    for (int32_t ox = 0; ox < out_w; ++ox) {
                        const int32_t ix0 = ox * stride - pad;
                        __m256 acc = bv;
                        for (int32_t ky = 0; ky < ks; ++ky) {
                            const float* rptr = row_base + static_cast<size_t>(ky) * row_floats;
                            for (int32_t kx = 0; kx < ks; ++kx) {
                                int32_t ix = ix0 + kx;
                                if (static_cast<uint32_t>(ix) >= static_cast<uint32_t>(dst_w)) continue;
                                const float* wp = wb_base + (ky * ks + kx) * 24;
                                const float* px = rptr + ix * 3;
                                acc = _mm256_fmadd_ps(_mm256_broadcast_ss(px + 0), _mm256_loadu_ps(wp + 0), acc);
                                acc = _mm256_fmadd_ps(_mm256_broadcast_ss(px + 1), _mm256_loadu_ps(wp + 8), acc);
                                acc = _mm256_fmadd_ps(_mm256_broadcast_ss(px + 2), _mm256_loadu_ps(wp + 16), acc);
                            }
                        }
                        if (op.relu) acc = _mm256_max_ps(acc, vzero);
                        if (out_u8) {
                            alignas(32) float tmp[8];
                            _mm256_store_ps(tmp, acc);
                            uint8_t* dst = out_b + ox * out_c_pad + ob * 8;
                            for (int32_t l = 0; l < 8; ++l) {
                                dst[l] = (ob * 8 + l < out_ch) ? quant_u8(tmp[l], inv_out_s) : 0u;
                            }
                        } else {
                            _mm256_storeu_ps(out_f + ox * out_c_pad + ob * 8, acc);
                        }
                    }
                }
#else
                for (int32_t ox = 0; ox < out_w; ++ox) {
                    const int32_t ix0 = ox * stride - pad;
                    for (int32_t ob = 0; ob < oc_blocks; ++ob) {
                        const float* wb_base = w_p + static_cast<size_t>(ob) * kk * 24;
#if defined(__ARM_NEON) || defined(__aarch64__)
                        float32x4_t acc0 = vld1q_f32(b_p + ob * 8);
                        float32x4_t acc1 = vld1q_f32(b_p + ob * 8 + 4);
                        for (int32_t ky = 0; ky < ks; ++ky) {
                            const float* rptr = row_base + static_cast<size_t>(ky) * row_floats;
                            for (int32_t kx = 0; kx < ks; ++kx) {
                                int32_t ix = ix0 + kx;
                                if (static_cast<uint32_t>(ix) >= static_cast<uint32_t>(dst_w)) continue;
                                const float* wp = wb_base + (ky * ks + kx) * 24;
                                const float* px = rptr + ix * 3;
                                acc0 = vfmaq_n_f32(acc0, vld1q_f32(wp + 0), px[0]);
                                acc1 = vfmaq_n_f32(acc1, vld1q_f32(wp + 4), px[0]);
                                acc0 = vfmaq_n_f32(acc0, vld1q_f32(wp + 8), px[1]);
                                acc1 = vfmaq_n_f32(acc1, vld1q_f32(wp + 12), px[1]);
                                acc0 = vfmaq_n_f32(acc0, vld1q_f32(wp + 16), px[2]);
                                acc1 = vfmaq_n_f32(acc1, vld1q_f32(wp + 20), px[2]);
                            }
                        }
                        if (op.relu) {
                            float32x4_t z = vdupq_n_f32(0.0f);
                            acc0 = vmaxq_f32(acc0, z);
                            acc1 = vmaxq_f32(acc1, z);
                        }
                        if (out_u8) {
                            float tmp[8];
                            vst1q_f32(tmp, acc0);
                            vst1q_f32(tmp + 4, acc1);
                            uint8_t* dst = out_b + ox * out_c_pad + ob * 8;
                            for (int32_t l = 0; l < 8; ++l) {
                                dst[l] = (ob * 8 + l < out_ch) ? quant_u8(tmp[l], inv_out_s) : 0u;
                            }
                        } else {
                            vst1q_f32(out_f + ox * out_c_pad + ob * 8, acc0);
                            vst1q_f32(out_f + ox * out_c_pad + ob * 8 + 4, acc1);
                        }
#else
                        float acc[8];
                        for (int32_t l = 0; l < 8; ++l) acc[l] = b_p[ob * 8 + l];
                        for (int32_t ky = 0; ky < ks; ++ky) {
                            const float* rptr = row_base + static_cast<size_t>(ky) * row_floats;
                            for (int32_t kx = 0; kx < ks; ++kx) {
                                int32_t ix = ix0 + kx;
                                if (static_cast<uint32_t>(ix) >= static_cast<uint32_t>(dst_w)) continue;
                                const float* wp = wb_base + (ky * ks + kx) * 24;
                                const float* px = rptr + ix * 3;
                                for (int32_t l = 0; l < 8; ++l) {
                                    acc[l] += px[0] * wp[l] + px[1] * wp[8 + l] + px[2] * wp[16 + l];
                                }
                            }
                        }
                        for (int32_t l = 0; l < 8; ++l) {
                            if (op.relu && acc[l] < 0.0f) acc[l] = 0.0f;
                            if (out_u8) {
                                out_b[ox * out_c_pad + ob * 8 + l] =
                                    (ob * 8 + l < out_ch) ? quant_u8(acc[l], inv_out_s) : 0u;
                            } else {
                                out_f[ox * out_c_pad + ob * 8 + l] = acc[l];
                            }
                        }
#endif
                    }
                }
#endif
            }
        }
    });
}

static void run_nchw_stem(const LaminarCpuOp& op, bool out_u8, const HybridTaskCtx& ctx, bool use_ecores) {
    const int32_t in_h = op.in_h;
    const int32_t in_w = op.in_w;
    const int32_t out_ch = op.out_ch;
    const int32_t out_h = op.out_h;
    const int32_t out_w = op.out_w;
    const int32_t ks = op.kernel_size;
    const int32_t stride = op.stride;
    const int32_t pad = op.pad;
    const int32_t oc_blocks = (out_ch + 7) / 8;
    const int32_t out_c_pad = pad_up(out_ch, 8);
    const int32_t plane = in_h * in_w;
    const int32_t kk = ks * ks;
    const float inv_out_s = op.scale0;

    const float* __restrict__ in_f = reinterpret_cast<const float*>(op.in_ptr);
    const float* __restrict__ w_p = reinterpret_cast<const float*>(op.w_ptr);
    const float* __restrict__ b_p = op.b_ptr;

    parallel_for_hybrid(ctx, out_h, 2, ctx.n_pcores * 2, use_ecores, [&](int32_t y_lo, int32_t y_hi) {
        for (int32_t oy = y_lo; oy < y_hi; ++oy) {
            float* __restrict__ out_f = reinterpret_cast<float*>(op.out_ptr) + static_cast<size_t>(oy) * out_w * out_c_pad;
            uint8_t* __restrict__ out_b = op.out_ptr + static_cast<size_t>(oy) * out_w * out_c_pad;
            for (int32_t ox = 0; ox < out_w; ++ox) {
                const int32_t ix0 = ox * stride - pad;
                for (int32_t ob = 0; ob < oc_blocks; ++ob) {
                    const float* wb_base = w_p + static_cast<size_t>(ob) * kk * 24;
                    float acc[8];
                    for (int32_t l = 0; l < 8; ++l) acc[l] = b_p[ob * 8 + l];
                    for (int32_t ky = 0; ky < ks; ++ky) {
                        int32_t iy = oy * stride + ky - pad;
                        if (static_cast<uint32_t>(iy) >= static_cast<uint32_t>(in_h)) continue;
                        int32_t row = iy * in_w;
                        for (int32_t kx = 0; kx < ks; ++kx) {
                            int32_t ix = ix0 + kx;
                            if (static_cast<uint32_t>(ix) >= static_cast<uint32_t>(in_w)) continue;
                            const float* wp = wb_base + (ky * ks + kx) * 24;
                            float r = in_f[row + ix];
                            float g = in_f[plane + row + ix];
                            float b = in_f[2 * plane + row + ix];
                            for (int32_t l = 0; l < 8; ++l) {
                                acc[l] += r * wp[l] + g * wp[8 + l] + b * wp[16 + l];
                            }
                        }
                    }
                    for (int32_t l = 0; l < 8; ++l) {
                        if (op.relu && acc[l] < 0.0f) acc[l] = 0.0f;
                        if (out_u8) {
                            out_b[ox * out_c_pad + ob * 8 + l] =
                                (ob * 8 + l < out_ch) ? quant_u8(acc[l], inv_out_s) : 0u;
                        } else {
                            out_f[ox * out_c_pad + ob * 8 + l] = acc[l];
                        }
                    }
                }
            }
        }
    });
}

// ============================================================================
// 2. Zero-Spill, Zero-False-Sharing Blocked FP32 Conv2D (AVX2+FMA / NEON)
// ============================================================================

#if defined(__AVX2__) && defined(__FMA__)
template <int KS, int STRIDE, bool HAS_RES, bool DO_RELU>
static void run_conv2d_fp32_avx2_row(
    const LaminarCpuOp& op,
    int32_t bi,
    int32_t oy,
    int32_t in_c_pad,
    int32_t out_c_pad,
    int32_t oc_blocks,
    size_t w_ob_stride,
    size_t x_step,
    int32_t ox_lo,
    int32_t ox_hi
) {
    const int32_t in_ch = op.in_ch;
    const int32_t in_h = op.in_h;
    const int32_t in_w = op.in_w;
    const int32_t out_h = op.out_h;
    const int32_t out_w = op.out_w;
    const int32_t pad = op.pad;
    constexpr int32_t KK = KS * KS;

    const float* __restrict__ in_b = reinterpret_cast<const float*>(op.in_ptr) + static_cast<size_t>(bi) * in_h * in_w * in_c_pad;
    float* __restrict__ out_row = reinterpret_cast<float*>(op.out_ptr) + (static_cast<size_t>(bi) * out_h + oy) * out_w * out_c_pad;
    const float* __restrict__ res_row = HAS_RES
        ? (reinterpret_cast<const float*>(op.res_ptr) + (static_cast<size_t>(bi) * out_h + oy) * out_w * out_c_pad)
        : nullptr;
    const float* __restrict__ w_p = reinterpret_cast<const float*>(op.w_ptr);
    const float* __restrict__ b_p = op.b_ptr;

    const float* in_rows[KS];
    for (int32_t ky = 0; ky < KS; ++ky) {
        int32_t iy = oy * STRIDE + ky - pad;
        in_rows[ky] = (static_cast<uint32_t>(iy) < static_cast<uint32_t>(in_h))
            ? (in_b + static_cast<size_t>(iy) * in_w * in_c_pad)
            : nullptr;
    }

    const __m256 vzero = _mm256_setzero_ps();

    auto store_pair = [&](int32_t x, int32_t ob, __m256 a0, __m256 a1) {
        const size_t off0 = static_cast<size_t>(x) * out_c_pad + ob * 8;
        if constexpr (HAS_RES) {
            a0 = _mm256_add_ps(a0, _mm256_loadu_ps(res_row + off0));
            a1 = _mm256_add_ps(a1, _mm256_loadu_ps(res_row + off0 + 8));
        }
        if constexpr (DO_RELU) {
            a0 = _mm256_max_ps(a0, vzero);
            a1 = _mm256_max_ps(a1, vzero);
        }
        _mm256_storeu_ps(out_row + off0, a0);
        _mm256_storeu_ps(out_row + off0 + 8, a1);
    };

    int32_t ob = 0;
    for (; ob + 1 < oc_blocks; ob += 2) {
        const float* __restrict__ wb0 = w_p + static_cast<size_t>(ob) * w_ob_stride;
        const float* __restrict__ wb1 = wb0 + w_ob_stride;
        const __m256 bv0 = _mm256_loadu_ps(b_p + ob * 8);
        const __m256 bv1 = _mm256_loadu_ps(b_p + (ob + 1) * 8);

        auto do_px1 = [&](int32_t x) {
            __m256 a0 = bv0, a1 = bv1;
            const int32_t ix0 = x * STRIDE - pad;
            for (int32_t ky = 0; ky < KS; ++ky) {
                const float* in_row = in_rows[ky];
                if (!in_row) continue;
                for (int32_t kx = 0; kx < KS; ++kx) {
                    int32_t ix = ix0 + kx;
                    if constexpr (KS > 1) {
                        if (static_cast<uint32_t>(ix) >= static_cast<uint32_t>(in_w)) continue;
                    }
                    const float* px = in_row + static_cast<size_t>(ix) * in_c_pad;
                    const float* wp0 = wb0 + static_cast<size_t>(ky * KS + kx) * in_ch * 8;
                    const float* wp1 = wb1 + static_cast<size_t>(ky * KS + kx) * in_ch * 8;
                    for (int32_t ic = 0; ic < in_ch; ++ic) {
                        __m256 xv = _mm256_broadcast_ss(px + ic);
                        a0 = _mm256_fmadd_ps(xv, _mm256_loadu_ps(wp0 + ic * 8), a0);
                        a1 = _mm256_fmadd_ps(xv, _mm256_loadu_ps(wp1 + ic * 8), a1);
                    }
                }
            }
            store_pair(x, ob, a0, a1);
        };

        // Border-aware 4-pixel-together 3x3 s=1 pad=1 fast path for small spatial maps (4x4, 8x8, 16x16):
        // Eliminates ALL slow 1-pixel do_px1 calls on left/right edges!
        if constexpr (KS == 3 && STRIDE == 1) {
            if (pad == 1 && (out_w % 4 == 0) && out_w <= 32) {
                for (int32_t ox = 0; ox < out_w; ox += 4) {
                    __m256 a00 = bv0, a01 = bv0, a02 = bv0, a03 = bv0;
                    __m256 a10 = bv1, a11 = bv1, a12 = bv1, a13 = bv1;
                    const bool has_left = (ox > 0);
                    const bool has_right = (ox + 4 < in_w);
                    for (int32_t ky = 0; ky < 3; ++ky) {
                        const float* in_row = in_rows[ky];
                        if (!in_row) continue;
                        // kx = 0: ix = ox-1, ox, ox+1, ox+2
                        {
                            const float* wp0 = wb0 + static_cast<size_t>(ky * 3 + 0) * in_ch * 8;
                            const float* wp1 = wb1 + static_cast<size_t>(ky * 3 + 0) * in_ch * 8;
                            const float* p1 = in_row + static_cast<size_t>(ox) * in_c_pad;
                            const float* p2 = p1 + in_c_pad;
                            const float* p3 = p2 + in_c_pad;
                            if (has_left) {
                                const float* p0 = p1 - in_c_pad;
                                for (int32_t ic = 0; ic < in_ch; ++ic) {
                                    __m256 w0 = _mm256_loadu_ps(wp0 + ic * 8);
                                    __m256 w1 = _mm256_loadu_ps(wp1 + ic * 8);
                                    __m256 x;
                                    x = _mm256_broadcast_ss(p0 + ic); a00 = _mm256_fmadd_ps(x, w0, a00); a10 = _mm256_fmadd_ps(x, w1, a10);
                                    x = _mm256_broadcast_ss(p1 + ic); a01 = _mm256_fmadd_ps(x, w0, a01); a11 = _mm256_fmadd_ps(x, w1, a11);
                                    x = _mm256_broadcast_ss(p2 + ic); a02 = _mm256_fmadd_ps(x, w0, a02); a12 = _mm256_fmadd_ps(x, w1, a12);
                                    x = _mm256_broadcast_ss(p3 + ic); a03 = _mm256_fmadd_ps(x, w0, a03); a13 = _mm256_fmadd_ps(x, w1, a13);
                                }
                            } else {
                                for (int32_t ic = 0; ic < in_ch; ++ic) {
                                    __m256 w0 = _mm256_loadu_ps(wp0 + ic * 8);
                                    __m256 w1 = _mm256_loadu_ps(wp1 + ic * 8);
                                    __m256 x;
                                    x = _mm256_broadcast_ss(p1 + ic); a01 = _mm256_fmadd_ps(x, w0, a01); a11 = _mm256_fmadd_ps(x, w1, a11);
                                    x = _mm256_broadcast_ss(p2 + ic); a02 = _mm256_fmadd_ps(x, w0, a02); a12 = _mm256_fmadd_ps(x, w1, a12);
                                    x = _mm256_broadcast_ss(p3 + ic); a03 = _mm256_fmadd_ps(x, w0, a03); a13 = _mm256_fmadd_ps(x, w1, a13);
                                }
                            }
                        }
                        // kx = 1: ix = ox, ox+1, ox+2, ox+3 (always all 4 valid!)
                        {
                            const float* wp0 = wb0 + static_cast<size_t>(ky * 3 + 1) * in_ch * 8;
                            const float* wp1 = wb1 + static_cast<size_t>(ky * 3 + 1) * in_ch * 8;
                            const float* p0 = in_row + static_cast<size_t>(ox) * in_c_pad;
                            const float* p1 = p0 + in_c_pad;
                            const float* p2 = p1 + in_c_pad;
                            const float* p3 = p2 + in_c_pad;
                            for (int32_t ic = 0; ic < in_ch; ++ic) {
                                __m256 w0 = _mm256_loadu_ps(wp0 + ic * 8);
                                __m256 w1 = _mm256_loadu_ps(wp1 + ic * 8);
                                __m256 x;
                                x = _mm256_broadcast_ss(p0 + ic); a00 = _mm256_fmadd_ps(x, w0, a00); a10 = _mm256_fmadd_ps(x, w1, a10);
                                x = _mm256_broadcast_ss(p1 + ic); a01 = _mm256_fmadd_ps(x, w0, a01); a11 = _mm256_fmadd_ps(x, w1, a11);
                                x = _mm256_broadcast_ss(p2 + ic); a02 = _mm256_fmadd_ps(x, w0, a02); a12 = _mm256_fmadd_ps(x, w1, a12);
                                x = _mm256_broadcast_ss(p3 + ic); a03 = _mm256_fmadd_ps(x, w0, a03); a13 = _mm256_fmadd_ps(x, w1, a13);
                            }
                        }
                        // kx = 2: ix = ox+1, ox+2, ox+3, ox+4
                        {
                            const float* wp0 = wb0 + static_cast<size_t>(ky * 3 + 2) * in_ch * 8;
                            const float* wp1 = wb1 + static_cast<size_t>(ky * 3 + 2) * in_ch * 8;
                            const float* p0 = in_row + static_cast<size_t>(ox + 1) * in_c_pad;
                            const float* p1 = p0 + in_c_pad;
                            const float* p2 = p1 + in_c_pad;
                            if (has_right) {
                                const float* p3 = p2 + in_c_pad;
                                for (int32_t ic = 0; ic < in_ch; ++ic) {
                                    __m256 w0 = _mm256_loadu_ps(wp0 + ic * 8);
                                    __m256 w1 = _mm256_loadu_ps(wp1 + ic * 8);
                                    __m256 x;
                                    x = _mm256_broadcast_ss(p0 + ic); a00 = _mm256_fmadd_ps(x, w0, a00); a10 = _mm256_fmadd_ps(x, w1, a10);
                                    x = _mm256_broadcast_ss(p1 + ic); a01 = _mm256_fmadd_ps(x, w0, a01); a11 = _mm256_fmadd_ps(x, w1, a11);
                                    x = _mm256_broadcast_ss(p2 + ic); a02 = _mm256_fmadd_ps(x, w0, a02); a12 = _mm256_fmadd_ps(x, w1, a12);
                                    x = _mm256_broadcast_ss(p3 + ic); a03 = _mm256_fmadd_ps(x, w0, a03); a13 = _mm256_fmadd_ps(x, w1, a13);
                                }
                            } else {
                                for (int32_t ic = 0; ic < in_ch; ++ic) {
                                    __m256 w0 = _mm256_loadu_ps(wp0 + ic * 8);
                                    __m256 w1 = _mm256_loadu_ps(wp1 + ic * 8);
                                    __m256 x;
                                    x = _mm256_broadcast_ss(p0 + ic); a00 = _mm256_fmadd_ps(x, w0, a00); a10 = _mm256_fmadd_ps(x, w1, a10);
                                    x = _mm256_broadcast_ss(p1 + ic); a01 = _mm256_fmadd_ps(x, w0, a01); a11 = _mm256_fmadd_ps(x, w1, a11);
                                    x = _mm256_broadcast_ss(p2 + ic); a02 = _mm256_fmadd_ps(x, w0, a02); a12 = _mm256_fmadd_ps(x, w1, a12);
                                }
                            }
                        }
                    }
                    store_pair(ox + 0, ob, a00, a10);
                    store_pair(ox + 1, ob, a01, a11);
                    store_pair(ox + 2, ob, a02, a12);
                    store_pair(ox + 3, ob, a03, a13);
                }
                continue;
            }
        }

        int32_t ox = 0;
        for (; ox < ox_lo && ox < out_w; ++ox) do_px1(ox);
        // OW_BLK=5 x OC_BLK=16 interior (10 acc + 2 w + 1 x = 13 YMM, 0 spills!)
        for (; ox + 5 <= ox_hi; ox += 5) {
            __m256 a00 = bv0, a01 = bv0, a02 = bv0, a03 = bv0, a04 = bv0;
            __m256 a10 = bv1, a11 = bv1, a12 = bv1, a13 = bv1, a14 = bv1;
            const int32_t ix0 = ox * STRIDE - pad;
            for (int32_t ky = 0; ky < KS; ++ky) {
                const float* in_row = in_rows[ky];
                if (!in_row) continue;
                for (int32_t kx = 0; kx < KS; ++kx) {
                    const float* p0 = in_row + static_cast<size_t>(ix0 + kx) * in_c_pad;
                    const float* p1 = p0 + x_step;
                    const float* p2 = p1 + x_step;
                    const float* p3 = p2 + x_step;
                    const float* p4 = p3 + x_step;
                    const float* wp0 = wb0 + static_cast<size_t>(ky * KS + kx) * in_ch * 8;
                    const float* wp1 = wb1 + static_cast<size_t>(ky * KS + kx) * in_ch * 8;
                    for (int32_t ic = 0; ic < in_ch; ++ic) {
                        __m256 w0 = _mm256_loadu_ps(wp0 + ic * 8);
                        __m256 w1 = _mm256_loadu_ps(wp1 + ic * 8);
                        __m256 x;
                        x = _mm256_broadcast_ss(p0 + ic); a00 = _mm256_fmadd_ps(x, w0, a00); a10 = _mm256_fmadd_ps(x, w1, a10);
                        x = _mm256_broadcast_ss(p1 + ic); a01 = _mm256_fmadd_ps(x, w0, a01); a11 = _mm256_fmadd_ps(x, w1, a11);
                        x = _mm256_broadcast_ss(p2 + ic); a02 = _mm256_fmadd_ps(x, w0, a02); a12 = _mm256_fmadd_ps(x, w1, a12);
                        x = _mm256_broadcast_ss(p3 + ic); a03 = _mm256_fmadd_ps(x, w0, a03); a13 = _mm256_fmadd_ps(x, w1, a13);
                        x = _mm256_broadcast_ss(p4 + ic); a04 = _mm256_fmadd_ps(x, w0, a04); a14 = _mm256_fmadd_ps(x, w1, a14);
                    }
                }
            }
            store_pair(ox + 0, ob, a00, a10);
            store_pair(ox + 1, ob, a01, a11);
            store_pair(ox + 2, ob, a02, a12);
            store_pair(ox + 3, ob, a03, a13);
            store_pair(ox + 4, ob, a04, a14);
        }
        // OW_BLK=4 x OC_BLK=16 (handles 4x4 & 8x8 layers cleanly!)
        for (; ox + 4 <= ox_hi; ox += 4) {
            __m256 a00 = bv0, a01 = bv0, a02 = bv0, a03 = bv0;
            __m256 a10 = bv1, a11 = bv1, a12 = bv1, a13 = bv1;
            const int32_t ix0 = ox * STRIDE - pad;
            for (int32_t ky = 0; ky < KS; ++ky) {
                const float* in_row = in_rows[ky];
                if (!in_row) continue;
                for (int32_t kx = 0; kx < KS; ++kx) {
                    const float* p0 = in_row + static_cast<size_t>(ix0 + kx) * in_c_pad;
                    const float* p1 = p0 + x_step;
                    const float* p2 = p1 + x_step;
                    const float* p3 = p2 + x_step;
                    const float* wp0 = wb0 + static_cast<size_t>(ky * KS + kx) * in_ch * 8;
                    const float* wp1 = wb1 + static_cast<size_t>(ky * KS + kx) * in_ch * 8;
                    for (int32_t ic = 0; ic < in_ch; ++ic) {
                        __m256 w0 = _mm256_loadu_ps(wp0 + ic * 8);
                        __m256 w1 = _mm256_loadu_ps(wp1 + ic * 8);
                        __m256 x;
                        x = _mm256_broadcast_ss(p0 + ic); a00 = _mm256_fmadd_ps(x, w0, a00); a10 = _mm256_fmadd_ps(x, w1, a10);
                        x = _mm256_broadcast_ss(p1 + ic); a01 = _mm256_fmadd_ps(x, w0, a01); a11 = _mm256_fmadd_ps(x, w1, a11);
                        x = _mm256_broadcast_ss(p2 + ic); a02 = _mm256_fmadd_ps(x, w0, a02); a12 = _mm256_fmadd_ps(x, w1, a12);
                        x = _mm256_broadcast_ss(p3 + ic); a03 = _mm256_fmadd_ps(x, w0, a03); a13 = _mm256_fmadd_ps(x, w1, a13);
                    }
                }
            }
            store_pair(ox + 0, ob, a00, a10);
            store_pair(ox + 1, ob, a01, a11);
            store_pair(ox + 2, ob, a02, a12);
            store_pair(ox + 3, ob, a03, a13);
        }
        // OW_BLK=2 x OC_BLK=16
        for (; ox + 2 <= ox_hi; ox += 2) {
            __m256 a00 = bv0, a01 = bv0, a10 = bv1, a11 = bv1;
            const int32_t ix0 = ox * STRIDE - pad;
            for (int32_t ky = 0; ky < KS; ++ky) {
                const float* in_row = in_rows[ky];
                if (!in_row) continue;
                for (int32_t kx = 0; kx < KS; ++kx) {
                    const float* p0 = in_row + static_cast<size_t>(ix0 + kx) * in_c_pad;
                    const float* p1 = p0 + x_step;
                    const float* wp0 = wb0 + static_cast<size_t>(ky * KS + kx) * in_ch * 8;
                    const float* wp1 = wb1 + static_cast<size_t>(ky * KS + kx) * in_ch * 8;
                    for (int32_t ic = 0; ic < in_ch; ++ic) {
                        __m256 w0 = _mm256_loadu_ps(wp0 + ic * 8);
                        __m256 w1 = _mm256_loadu_ps(wp1 + ic * 8);
                        __m256 x0 = _mm256_broadcast_ss(p0 + ic);
                        a00 = _mm256_fmadd_ps(x0, w0, a00); a10 = _mm256_fmadd_ps(x0, w1, a10);
                        __m256 x1 = _mm256_broadcast_ss(p1 + ic);
                        a01 = _mm256_fmadd_ps(x1, w0, a01); a11 = _mm256_fmadd_ps(x1, w1, a11);
                    }
                }
            }
            store_pair(ox + 0, ob, a00, a10);
            store_pair(ox + 1, ob, a01, a11);
        }
        for (; ox < out_w; ++ox) do_px1(ox);
    }
    if (ob < oc_blocks) {
        const float* __restrict__ wb0 = w_p + static_cast<size_t>(ob) * w_ob_stride;
        const __m256 bv0 = _mm256_loadu_ps(b_p + ob * 8);
        for (int32_t ox = 0; ox < out_w; ++ox) {
            __m256 a0 = bv0;
            const int32_t ix0 = ox * STRIDE - pad;
            for (int32_t ky = 0; ky < KS; ++ky) {
                const float* in_row = in_rows[ky];
                if (!in_row) continue;
                for (int32_t kx = 0; kx < KS; ++kx) {
                    int32_t ix = ix0 + kx;
                    if constexpr (KS > 1) {
                        if (static_cast<uint32_t>(ix) >= static_cast<uint32_t>(in_w)) continue;
                    }
                    const float* px = in_row + static_cast<size_t>(ix) * in_c_pad;
                    const float* wp0 = wb0 + static_cast<size_t>(ky * KS + kx) * in_ch * 8;
                    for (int32_t ic = 0; ic < in_ch; ++ic) {
                        a0 = _mm256_fmadd_ps(_mm256_broadcast_ss(px + ic), _mm256_loadu_ps(wp0 + ic * 8), a0);
                    }
                }
            }
            const size_t off0 = static_cast<size_t>(ox) * out_c_pad + ob * 8;
            if constexpr (HAS_RES) a0 = _mm256_add_ps(a0, _mm256_loadu_ps(res_row + off0));
            if constexpr (DO_RELU) a0 = _mm256_max_ps(a0, vzero);
            _mm256_storeu_ps(out_row + off0, a0);
        }
    }
}

template <int KS, int STRIDE>
static void run_conv2d_fp32_avx2_spec(const LaminarCpuOp& op, const HybridTaskCtx& ctx, bool use_ecores) {
    const int32_t batch = op.batch;
    const int32_t in_ch = op.in_ch;
    const int32_t out_ch = op.out_ch;
    const int32_t in_w = op.in_w;
    const int32_t out_h = op.out_h;
    const int32_t out_w = op.out_w;
    const int32_t pad = op.pad;
    const int32_t in_c_pad = pad_up(in_ch, 8);
    const int32_t out_c_pad = pad_up(out_ch, 8);
    const int32_t oc_blocks = (out_ch + 7) / 8;
    constexpr int32_t KK = KS * KS;
    const size_t w_ob_stride = static_cast<size_t>(KK) * in_ch * 8;
    const size_t x_step = static_cast<size_t>(STRIDE) * in_c_pad;
    const int32_t ox_lo = (pad + STRIDE - 1) / STRIDE;
    const int32_t ox_hi = std::min(out_w, (in_w + pad - KS) / STRIDE + 1);

    auto run_row = [&](int32_t bi, int32_t oy) {
        if (op.has_residual) {
            if (op.relu) run_conv2d_fp32_avx2_row<KS, STRIDE, true, true>(op, bi, oy, in_c_pad, out_c_pad, oc_blocks, w_ob_stride, x_step, ox_lo, ox_hi);
            else         run_conv2d_fp32_avx2_row<KS, STRIDE, true, false>(op, bi, oy, in_c_pad, out_c_pad, oc_blocks, w_ob_stride, x_step, ox_lo, ox_hi);
        } else {
            if (op.relu) run_conv2d_fp32_avx2_row<KS, STRIDE, false, true>(op, bi, oy, in_c_pad, out_c_pad, oc_blocks, w_ob_stride, x_step, ox_lo, ox_hi);
            else         run_conv2d_fp32_avx2_row<KS, STRIDE, false, false>(op, bi, oy, in_c_pad, out_c_pad, oc_blocks, w_ob_stride, x_step, ox_lo, ox_hi);
        }
    };

    if (ctx.batch_idx >= 0) {
        for (int32_t oy = 0; oy < out_h; ++oy) run_row(ctx.batch_idx, oy);
        return;
    }

    // Parallelize strictly over (bi, oy) — NEVER split ob across threads (0 false sharing!)
    const int32_t total_rows = batch * out_h;
    const int32_t tail_res = std::min(total_rows / 3, ctx.n_pcores * 2);
    parallel_for_hybrid(ctx, total_rows, 2, tail_res, use_ecores, [&](int32_t r_lo, int32_t r_hi) {
        for (int32_t br = r_lo; br < r_hi; ++br) {
            const int32_t bi = br / out_h;
            const int32_t oy = br - bi * out_h;
            run_row(bi, oy);
        }
    });
}
#endif

static void run_conv2d_fp32(const LaminarCpuOp& op, const HybridTaskCtx& ctx, bool use_ecores) {
#if defined(__AVX2__) && defined(__FMA__)
    if (op.kernel_size == 3 && op.stride == 1) { run_conv2d_fp32_avx2_spec<3, 1>(op, ctx, use_ecores); return; }
    if (op.kernel_size == 3 && op.stride == 2) { run_conv2d_fp32_avx2_spec<3, 2>(op, ctx, use_ecores); return; }
    if (op.kernel_size == 1 && op.stride == 1) { run_conv2d_fp32_avx2_spec<1, 1>(op, ctx, use_ecores); return; }
#endif
    const int32_t batch = op.batch;
    const int32_t in_ch = op.in_ch;
    const int32_t out_ch = op.out_ch;
    const int32_t in_h = op.in_h;
    const int32_t in_w = op.in_w;
    const int32_t out_h = op.out_h;
    const int32_t out_w = op.out_w;
    const int32_t ks = op.kernel_size;
    const int32_t stride = op.stride;
    const int32_t pad = op.pad;
    const int32_t in_c_pad = pad_up(in_ch, 8);
    const int32_t out_c_pad = pad_up(out_ch, 8);
    const int32_t oc_blocks = (out_ch + 7) / 8;
    const int32_t kk = ks * ks;
    const size_t w_ob_stride = static_cast<size_t>(kk) * in_ch * 8;

    const float* __restrict__ in_all = reinterpret_cast<const float*>(op.in_ptr);
    const float* __restrict__ res_all = op.has_residual ? reinterpret_cast<const float*>(op.res_ptr) : nullptr;
    const float* __restrict__ w_p = reinterpret_cast<const float*>(op.w_ptr);
    const float* __restrict__ b_p = op.b_ptr;
    float* __restrict__ out_all = reinterpret_cast<float*>(op.out_ptr);

    auto run_row = [&](int32_t bi, int32_t oy) {
        const float* __restrict__ in_b = in_all + static_cast<size_t>(bi) * in_h * in_w * in_c_pad;
        float* __restrict__ out_row = out_all + (static_cast<size_t>(bi) * out_h + oy) * out_w * out_c_pad;
        const float* __restrict__ res_row = res_all ? (res_all + (static_cast<size_t>(bi) * out_h + oy) * out_w * out_c_pad) : nullptr;

        int32_t ob = 0;
#if defined(__AVX2__) && defined(__FMA__)
        const __m256 vzero = _mm256_setzero_ps();
        for (; ob < oc_blocks; ++ob) {
            const float* wb0 = w_p + static_cast<size_t>(ob) * w_ob_stride;
            const __m256 bv0 = _mm256_loadu_ps(b_p + ob * 8);
            for (int32_t ox = 0; ox < out_w; ++ox) {
                __m256 a0 = bv0;
                const int32_t ix0 = ox * stride - pad;
                for (int32_t ky = 0; ky < ks; ++ky) {
                    int32_t iy = oy * stride + ky - pad;
                    if (static_cast<uint32_t>(iy) >= static_cast<uint32_t>(in_h)) continue;
                    const float* in_row = in_b + static_cast<size_t>(iy) * in_w * in_c_pad;
                    for (int32_t kx = 0; kx < ks; ++kx) {
                        int32_t ix = ix0 + kx;
                        if (static_cast<uint32_t>(ix) >= static_cast<uint32_t>(in_w)) continue;
                        const float* px = in_row + static_cast<size_t>(ix) * in_c_pad;
                        const float* wp0 = wb0 + static_cast<size_t>(ky * ks + kx) * in_ch * 8;
                        for (int32_t ic = 0; ic < in_ch; ++ic) {
                            a0 = _mm256_fmadd_ps(_mm256_broadcast_ss(px + ic), _mm256_loadu_ps(wp0 + ic * 8), a0);
                        }
                    }
                }
                const size_t off0 = static_cast<size_t>(ox) * out_c_pad + ob * 8;
                if (res_row) a0 = _mm256_add_ps(a0, _mm256_loadu_ps(res_row + off0));
                if (op.relu) a0 = _mm256_max_ps(a0, vzero);
                _mm256_storeu_ps(out_row + off0, a0);
            }
        }
#elif defined(__ARM_NEON) || defined(__aarch64__)
        const float32x4_t vzero = vdupq_n_f32(0.0f);
        for (; ob < oc_blocks; ++ob) {
            const float* wb0 = w_p + static_cast<size_t>(ob) * w_ob_stride;
            const float32x4_t bv0 = vld1q_f32(b_p + ob * 8);
            const float32x4_t bv1 = vld1q_f32(b_p + ob * 8 + 4);
            const int32_t ox_lo = (pad + stride - 1) / stride;
            const int32_t ox_hi = std::min(out_w, (in_w + pad - ks) / stride + 1);

            auto do_px = [&](int32_t x) {
                float32x4_t a0 = bv0, a1 = bv1;
                const int32_t ix0 = x * stride - pad;
                for (int32_t ky = 0; ky < ks; ++ky) {
                    int32_t iy = oy * stride + ky - pad;
                    if (static_cast<uint32_t>(iy) >= static_cast<uint32_t>(in_h)) continue;
                    const float* in_row = in_b + static_cast<size_t>(iy) * in_w * in_c_pad;
                    for (int32_t kx = 0; kx < ks; ++kx) {
                        int32_t ix = ix0 + kx;
                        if (static_cast<uint32_t>(ix) >= static_cast<uint32_t>(in_w)) continue;
                        const float* px = in_row + static_cast<size_t>(ix) * in_c_pad;
                        const float* wp = wb0 + static_cast<size_t>(ky * ks + kx) * in_ch * 8;
                        for (int32_t ic = 0; ic < in_ch; ++ic) {
                            float xv = px[ic];
                            a0 = vfmaq_n_f32(a0, vld1q_f32(wp + ic * 8), xv);
                            a1 = vfmaq_n_f32(a1, vld1q_f32(wp + ic * 8 + 4), xv);
                        }
                    }
                }
                const size_t off0 = static_cast<size_t>(x) * out_c_pad + ob * 8;
                if (res_row) {
                    a0 = vaddq_f32(a0, vld1q_f32(res_row + off0));
                    a1 = vaddq_f32(a1, vld1q_f32(res_row + off0 + 4));
                }
                if (op.relu) {
                    a0 = vmaxq_f32(a0, vzero);
                    a1 = vmaxq_f32(a1, vzero);
                }
                vst1q_f32(out_row + off0, a0);
                vst1q_f32(out_row + off0 + 4, a1);
            };

            int32_t ox = 0;
            for (; ox < ox_lo && ox < out_w; ++ox) do_px(ox);
            for (; ox + 4 <= ox_hi; ox += 4) {
                float32x4_t a00 = bv0, a10 = bv1, a01 = bv0, a11 = bv1;
                float32x4_t a02 = bv0, a12 = bv1, a03 = bv0, a13 = bv1;
                const int32_t ix0 = ox * stride - pad;
                const size_t x_step = static_cast<size_t>(stride) * in_c_pad;
                for (int32_t ky = 0; ky < ks; ++ky) {
                    int32_t iy = oy * stride + ky - pad;
                    if (static_cast<uint32_t>(iy) >= static_cast<uint32_t>(in_h)) continue;
                    const float* in_row = in_b + static_cast<size_t>(iy) * in_w * in_c_pad;
                    for (int32_t kx = 0; kx < ks; ++kx) {
                        const float* p0 = in_row + static_cast<size_t>(ix0 + kx) * in_c_pad;
                        const float* p1 = p0 + x_step;
                        const float* p2 = p1 + x_step;
                        const float* p3 = p2 + x_step;
                        const float* wp = wb0 + static_cast<size_t>(ky * ks + kx) * in_ch * 8;
                        for (int32_t ic = 0; ic < in_ch; ++ic) {
                            float32x4_t w0 = vld1q_f32(wp + ic * 8);
                            float32x4_t w1 = vld1q_f32(wp + ic * 8 + 4);
                            a00 = vfmaq_n_f32(a00, w0, p0[ic]);
                            a10 = vfmaq_n_f32(a10, w1, p0[ic]);
                            a01 = vfmaq_n_f32(a01, w0, p1[ic]);
                            a11 = vfmaq_n_f32(a11, w1, p1[ic]);
                            a02 = vfmaq_n_f32(a02, w0, p2[ic]);
                            a12 = vfmaq_n_f32(a12, w1, p2[ic]);
                            a03 = vfmaq_n_f32(a03, w0, p3[ic]);
                            a13 = vfmaq_n_f32(a13, w1, p3[ic]);
                        }
                    }
                }
                float32x4_t v0[4] = {a00, a01, a02, a03};
                float32x4_t v1[4] = {a10, a11, a12, a13};
                for (int32_t p = 0; p < 4; ++p) {
                    const size_t off0 = static_cast<size_t>(ox + p) * out_c_pad + ob * 8;
                    if (res_row) {
                        v0[p] = vaddq_f32(v0[p], vld1q_f32(res_row + off0));
                        v1[p] = vaddq_f32(v1[p], vld1q_f32(res_row + off0 + 4));
                    }
                    if (op.relu) {
                        v0[p] = vmaxq_f32(v0[p], vzero);
                        v1[p] = vmaxq_f32(v1[p], vzero);
                    }
                    vst1q_f32(out_row + off0, v0[p]);
                    vst1q_f32(out_row + off0 + 4, v1[p]);
                }
            }
            for (; ox < out_w; ++ox) do_px(ox);
        }
#else
        for (; ob < oc_blocks; ++ob) {
            const float* wb0 = w_p + static_cast<size_t>(ob) * w_ob_stride;
            for (int32_t ox = 0; ox < out_w; ++ox) {
                float acc[8];
                for (int32_t l = 0; l < 8; ++l) acc[l] = b_p[ob * 8 + l];
                const int32_t ix0 = ox * stride - pad;
                for (int32_t ky = 0; ky < ks; ++ky) {
                    int32_t iy = oy * stride + ky - pad;
                    if (static_cast<uint32_t>(iy) >= static_cast<uint32_t>(in_h)) continue;
                    const float* in_row = in_b + static_cast<size_t>(iy) * in_w * in_c_pad;
                    for (int32_t kx = 0; kx < ks; ++kx) {
                        int32_t ix = ix0 + kx;
                        if (static_cast<uint32_t>(ix) >= static_cast<uint32_t>(in_w)) continue;
                        const float* px = in_row + static_cast<size_t>(ix) * in_c_pad;
                        const float* wp = wb0 + static_cast<size_t>(ky * ks + kx) * in_ch * 8;
                        for (int32_t ic = 0; ic < in_ch; ++ic) {
                            float xv = px[ic];
                            for (int32_t l = 0; l < 8; ++l) acc[l] += xv * wp[ic * 8 + l];
                        }
                    }
                }
                const size_t off0 = static_cast<size_t>(ox) * out_c_pad + ob * 8;
                for (int32_t l = 0; l < 8; ++l) {
                    if (res_row) acc[l] += res_row[off0 + l];
                    if (op.relu && acc[l] < 0.0f) acc[l] = 0.0f;
                    out_row[off0 + l] = acc[l];
                }
            }
        }
#endif
    };

    if (ctx.batch_idx >= 0) {
        for (int32_t oy = 0; oy < out_h; ++oy) run_row(ctx.batch_idx, oy);
        return;
    }
    const int32_t total_rows = batch * out_h;
    parallel_for_hybrid(ctx, total_rows, 2, ctx.n_pcores * 2, use_ecores, [&](int32_t r_lo, int32_t r_hi) {
        for (int32_t br = r_lo; br < r_hi; ++br) {
            const int32_t bi = br / out_h;
            const int32_t oy = br - bi * out_h;
            run_row(bi, oy);
        }
    });
}

// ============================================================================
// 3. Zero-Spill, Zero-False-Sharing AVX-VNNI INT8 Conv2D
//    - OC_BLK=16 x OW_BLK=6 (12 acc + 2 w + 1 x = 15 YMM, 0 spills!)
//    - OC_BLK=8  x OW_BLK=12 exact tail for out_ch % 16 == 8 (24-ch layers!)
//    - Parallelized strictly over `oy` rows (0 false sharing!) with L1d ox tiling
// ============================================================================

#if defined(__AVX2__) && defined(__FMA__)
// Isolated zero-spill AVX-VNNI OC_BLK=16 x OW_BLK=6 interior row microkernel:
// 12 YMM accumulators + 2 YMM weights + 1 YMM broadcast = 15 YMM (< 16), 0 vmovdqa spills!
template <int KS, int STRIDE, bool HAS_RES>
[[gnu::noinline]]
static int32_t vnni_micro_row_16x6(
    const uint8_t* const* __restrict__ in_rows,
    int32_t ox_lo,
    int32_t ox_hi,
    int32_t pad,
    int32_t in_c_pad,
    int32_t out_c_pad,
    size_t x_step,
    const int8_t* __restrict__ wb,
    int32_t ic4,
    const float* __restrict__ esc_p,
    const float* __restrict__ eb_p,
    float eff_res_s,
    const uint8_t* __restrict__ res_row_ob,
    uint8_t* __restrict__ out_row_ob
) {
    const __m128i dummy_mask = _mm_set1_epi8(-1);
    int32_t ox = ox_lo;
    for (; ox + 6 <= ox_hi; ox += 6) {
        const size_t base = static_cast<size_t>(ox) * out_c_pad;
#if defined(__AVXVNNI__) && defined(__x86_64__)
        alignas(32) __m256i acc[12];
        const int64_t ix0b = static_cast<int64_t>(ox * STRIDE - pad) * in_c_pad;
        VnniAsmArgs args{
            in_rows, KS, ix0b, in_c_pad, static_cast<int64_t>(x_step),
            static_cast<int64_t>(ic4) * 4, static_cast<int64_t>(ic4) * 64, wb, acc
        };
        vnni_accum_16x6_asm(&args);
        epilogue_store_16u8_fast<HAS_RES, false>(acc[0],  acc[1],  esc_p, eb_p, eff_res_s, HAS_RES ? (res_row_ob + base + 0 * out_c_pad) : nullptr, dummy_mask, out_row_ob + base + 0 * out_c_pad);
        epilogue_store_16u8_fast<HAS_RES, false>(acc[2],  acc[3],  esc_p, eb_p, eff_res_s, HAS_RES ? (res_row_ob + base + 1 * out_c_pad) : nullptr, dummy_mask, out_row_ob + base + 1 * out_c_pad);
        epilogue_store_16u8_fast<HAS_RES, false>(acc[4],  acc[5],  esc_p, eb_p, eff_res_s, HAS_RES ? (res_row_ob + base + 2 * out_c_pad) : nullptr, dummy_mask, out_row_ob + base + 2 * out_c_pad);
        epilogue_store_16u8_fast<HAS_RES, false>(acc[6],  acc[7],  esc_p, eb_p, eff_res_s, HAS_RES ? (res_row_ob + base + 3 * out_c_pad) : nullptr, dummy_mask, out_row_ob + base + 3 * out_c_pad);
        epilogue_store_16u8_fast<HAS_RES, false>(acc[8],  acc[9],  esc_p, eb_p, eff_res_s, HAS_RES ? (res_row_ob + base + 4 * out_c_pad) : nullptr, dummy_mask, out_row_ob + base + 4 * out_c_pad);
        epilogue_store_16u8_fast<HAS_RES, false>(acc[10], acc[11], esc_p, eb_p, eff_res_s, HAS_RES ? (res_row_ob + base + 5 * out_c_pad) : nullptr, dummy_mask, out_row_ob + base + 5 * out_c_pad);
#else
        __m256i a00 = _mm256_setzero_si256(), a10 = _mm256_setzero_si256();
        __m256i a01 = _mm256_setzero_si256(), a11 = _mm256_setzero_si256();
        __m256i a02 = _mm256_setzero_si256(), a12 = _mm256_setzero_si256();
        __m256i a03 = _mm256_setzero_si256(), a13 = _mm256_setzero_si256();
        __m256i a04 = _mm256_setzero_si256(), a14 = _mm256_setzero_si256();
        __m256i a05 = _mm256_setzero_si256(), a15 = _mm256_setzero_si256();
        const int32_t ix0 = ox * STRIDE - pad;
        for (int32_t ky = 0; ky < KS; ++ky) {
            const uint8_t* __restrict__ in_row = in_rows[ky];
            if constexpr (KS > 1) { if (!in_row) continue; }
            for (int32_t kx = 0; kx < KS; ++kx) {
                const uint8_t* __restrict__ p0 = in_row + static_cast<size_t>(ix0 + kx) * in_c_pad;
                const uint8_t* __restrict__ p1 = p0 + x_step;
                const uint8_t* __restrict__ p2 = p1 + x_step;
                const uint8_t* __restrict__ p3 = p2 + x_step;
                const uint8_t* __restrict__ p4 = p3 + x_step;
                const uint8_t* __restrict__ p5 = p4 + x_step;
                const int8_t* __restrict__ wp = wb + static_cast<size_t>(ky * KS + kx) * ic4 * 64;
                for (int32_t ig = 0; ig < ic4; ++ig) {
                    __m256i w0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wp));
                    __m256i w1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wp + 32));
                    wp += 64;
                    __m256i x;
                    x = broadcast_u8x4(p0 + ig * 4); a00 = vnni_dpbusd(a00, x, w0); a10 = vnni_dpbusd(a10, x, w1);
                    x = broadcast_u8x4(p1 + ig * 4); a01 = vnni_dpbusd(a01, x, w0); a11 = vnni_dpbusd(a11, x, w1);
                    x = broadcast_u8x4(p2 + ig * 4); a02 = vnni_dpbusd(a02, x, w0); a12 = vnni_dpbusd(a12, x, w1);
                    x = broadcast_u8x4(p3 + ig * 4); a03 = vnni_dpbusd(a03, x, w0); a13 = vnni_dpbusd(a13, x, w1);
                    x = broadcast_u8x4(p4 + ig * 4); a04 = vnni_dpbusd(a04, x, w0); a14 = vnni_dpbusd(a14, x, w1);
                    x = broadcast_u8x4(p5 + ig * 4); a05 = vnni_dpbusd(a05, x, w0); a15 = vnni_dpbusd(a15, x, w1);
                }
            }
        }
        epilogue_store_16u8_fast<HAS_RES, false>(a00, a10, esc_p, eb_p, eff_res_s, HAS_RES ? (res_row_ob + base + 0 * out_c_pad) : nullptr, dummy_mask, out_row_ob + base + 0 * out_c_pad);
        epilogue_store_16u8_fast<HAS_RES, false>(a01, a11, esc_p, eb_p, eff_res_s, HAS_RES ? (res_row_ob + base + 1 * out_c_pad) : nullptr, dummy_mask, out_row_ob + base + 1 * out_c_pad);
        epilogue_store_16u8_fast<HAS_RES, false>(a02, a12, esc_p, eb_p, eff_res_s, HAS_RES ? (res_row_ob + base + 2 * out_c_pad) : nullptr, dummy_mask, out_row_ob + base + 2 * out_c_pad);
        epilogue_store_16u8_fast<HAS_RES, false>(a03, a13, esc_p, eb_p, eff_res_s, HAS_RES ? (res_row_ob + base + 3 * out_c_pad) : nullptr, dummy_mask, out_row_ob + base + 3 * out_c_pad);
        epilogue_store_16u8_fast<HAS_RES, false>(a04, a14, esc_p, eb_p, eff_res_s, HAS_RES ? (res_row_ob + base + 4 * out_c_pad) : nullptr, dummy_mask, out_row_ob + base + 4 * out_c_pad);
        epilogue_store_16u8_fast<HAS_RES, false>(a05, a15, esc_p, eb_p, eff_res_s, HAS_RES ? (res_row_ob + base + 5 * out_c_pad) : nullptr, dummy_mask, out_row_ob + base + 5 * out_c_pad);
#endif
    }
    return ox;
}

// Isolated zero-spill AVX-VNNI OC_BLK=8 x OW_BLK=12 exact tail microkernel (for out_ch % 16 == 8)
template <int KS, int STRIDE, bool HAS_RES>
[[gnu::noinline]]
static int32_t vnni_micro_row_8x12(
    const uint8_t* const* __restrict__ in_rows,
    int32_t ox_lo,
    int32_t ox_hi,
    int32_t pad,
    int32_t in_c_pad,
    int32_t out_c_pad,
    size_t x_step,
    const int8_t* __restrict__ wb,
    int32_t ic4,
    const float* __restrict__ esc_p,
    const float* __restrict__ eb_p,
    float eff_res_s,
    const uint8_t* __restrict__ res_row_ob,
    uint8_t* __restrict__ out_row_ob
) {
    int32_t ox = ox_lo;
    for (; ox + 12 <= ox_hi; ox += 12) {
        auto st8 = [&](int32_t p, __m256i v) {
            const size_t off = static_cast<size_t>(ox + p) * out_c_pad;
            epilogue_store_8u8_fast<HAS_RES>(v, esc_p, eb_p, eff_res_s, HAS_RES ? (res_row_ob + off) : nullptr, out_row_ob + off);
        };
#if defined(__AVXVNNI__) && defined(__x86_64__)
        alignas(32) __m256i acc[12];
        const int64_t ix0b = static_cast<int64_t>(ox * STRIDE - pad) * in_c_pad;
        VnniAsmArgs args{
            in_rows, KS, ix0b, in_c_pad, static_cast<int64_t>(x_step),
            static_cast<int64_t>(ic4) * 4, static_cast<int64_t>(ic4) * 64, wb, acc
        };
        vnni_accum_8x12_asm(&args);
        for (int32_t p = 0; p < 12; ++p) st8(p, acc[p]);
#else
        __m256i a0 = _mm256_setzero_si256(), a1 = _mm256_setzero_si256();
        __m256i a2 = _mm256_setzero_si256(), a3 = _mm256_setzero_si256();
        __m256i a4 = _mm256_setzero_si256(), a5 = _mm256_setzero_si256();
        __m256i a6 = _mm256_setzero_si256(), a7 = _mm256_setzero_si256();
        __m256i a8 = _mm256_setzero_si256(), a9 = _mm256_setzero_si256();
        __m256i a10 = _mm256_setzero_si256(), a11 = _mm256_setzero_si256();
        const int32_t ix0 = ox * STRIDE - pad;
        for (int32_t ky = 0; ky < KS; ++ky) {
            const uint8_t* __restrict__ in_row = in_rows[ky];
            if constexpr (KS > 1) { if (!in_row) continue; }
            for (int32_t kx = 0; kx < KS; ++kx) {
                const uint8_t* __restrict__ p0 = in_row + static_cast<size_t>(ix0 + kx) * in_c_pad;
                const int8_t* __restrict__ wp = wb + static_cast<size_t>(ky * KS + kx) * ic4 * 64;
                for (int32_t ig = 0; ig < ic4; ++ig) {
                    __m256i w0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wp));
                    wp += 64;
                    const uint8_t* q = p0 + ig * 4;
                    a0  = vnni_dpbusd(a0,  broadcast_u8x4(q),               w0);
                    a1  = vnni_dpbusd(a1,  broadcast_u8x4(q + 1 * x_step),  w0);
                    a2  = vnni_dpbusd(a2,  broadcast_u8x4(q + 2 * x_step),  w0);
                    a3  = vnni_dpbusd(a3,  broadcast_u8x4(q + 3 * x_step),  w0);
                    a4  = vnni_dpbusd(a4,  broadcast_u8x4(q + 4 * x_step),  w0);
                    a5  = vnni_dpbusd(a5,  broadcast_u8x4(q + 5 * x_step),  w0);
                    a6  = vnni_dpbusd(a6,  broadcast_u8x4(q + 6 * x_step),  w0);
                    a7  = vnni_dpbusd(a7,  broadcast_u8x4(q + 7 * x_step),  w0);
                    a8  = vnni_dpbusd(a8,  broadcast_u8x4(q + 8 * x_step),  w0);
                    a9  = vnni_dpbusd(a9,  broadcast_u8x4(q + 9 * x_step),  w0);
                    a10 = vnni_dpbusd(a10, broadcast_u8x4(q + 10 * x_step), w0);
                    a11 = vnni_dpbusd(a11, broadcast_u8x4(q + 11 * x_step), w0);
                }
            }
        }
        st8(0, a0); st8(1, a1); st8(2, a2); st8(3, a3);
        st8(4, a4); st8(5, a5); st8(6, a6); st8(7, a7);
        st8(8, a8); st8(9, a9); st8(10, a10); st8(11, a11);
#endif
    }
    return ox;
}

template <int KS, int STRIDE, bool HAS_RES>
static void run_conv2d_vnni_u8_spec(const LaminarCpuOp& op, const HybridTaskCtx& ctx, bool use_ecores) {
    const int32_t in_ch = op.in_ch;
    const int32_t out_ch = op.out_ch;
    const int32_t in_h = op.in_h;
    const int32_t in_w = op.in_w;
    const int32_t out_h = op.out_h;
    const int32_t out_w = op.out_w;
    const int32_t pad = op.pad;
    const int32_t in_c_pad = pad_up(in_ch, 8);
    const int32_t out_c_pad = pad_up(out_ch, 8);
    const int32_t oc16 = (out_ch + 15) / 16;
    const int32_t ic4 = (in_ch + 3) / 4;
    constexpr int32_t KK = KS * KS;
    const size_t w_ob_stride = static_cast<size_t>(KK) * ic4 * 64;
    const size_t x_step = static_cast<size_t>(STRIDE) * in_c_pad;

    const uint8_t* __restrict__ in_all = op.in_ptr;
    const uint8_t* __restrict__ res_all = HAS_RES ? op.res_ptr : nullptr;
    const int8_t* __restrict__ w_all = reinterpret_cast<const int8_t*>(op.w_ptr);
    const float* __restrict__ b_all = op.b_ptr;
    const float* __restrict__ sc_all = op.scale_ptr;
    uint8_t* __restrict__ out_all = op.out_ptr;
    const float inv_out = op.scale0;
    const float eff_res_s = op.scale1 * inv_out;
    const int32_t ox_lo = (pad + STRIDE - 1) / STRIDE;
    const int32_t ox_hi = std::min(out_w, (in_w + pad - KS) / STRIDE + 1);

    alignas(32) float eff_sc_all[256];
    alignas(32) float eff_b_all[256];
    const int32_t eff_n = std::min(256, oc16 * 16);
    for (int32_t c = 0; c < eff_n; ++c) {
        eff_sc_all[c] = (c < out_ch) ? (sc_all[c] * inv_out) : 0.0f;
        eff_b_all[c]  = (c < out_ch) ? (b_all[c] * inv_out) : 0.0f;
    }

    const int32_t p_chunk = (out_h >= 160) ? 4 : ((out_h >= 64) ? 2 : 1);
    const int32_t tail_res = std::min(out_h / 3, ctx.n_pcores * 4);

    parallel_for_hybrid(ctx, out_h, p_chunk, tail_res, use_ecores, [&](int32_t y_lo, int32_t y_hi) {
        const __m128i full_mask = _mm_set1_epi8(-1);
        for (int32_t oy = y_lo; oy < y_hi; ++oy) {
            uint8_t* __restrict__ out_row = out_all + static_cast<size_t>(oy) * out_w * out_c_pad;
            const uint8_t* __restrict__ res_row = HAS_RES ? (res_all + static_cast<size_t>(oy) * out_w * out_c_pad) : nullptr;

            const uint8_t* in_rows[KS];
            for (int32_t ky = 0; ky < KS; ++ky) {
                int32_t iy = oy * STRIDE + ky - pad;
                in_rows[ky] = (KS == 1 || static_cast<uint32_t>(iy) < static_cast<uint32_t>(in_h))
                    ? (in_all + static_cast<size_t>(iy) * in_w * in_c_pad)
                    : nullptr;
            }

            for (int32_t ob = 0; ob < oc16; ++ob) {
                const int8_t* __restrict__ wb = w_all + static_cast<size_t>(ob) * w_ob_stride;
                alignas(32) float esc_local[16];
                alignas(32) float eb_local[16];
                const float* esc_p;
                const float* eb_p;
                if (ob * 16 + 16 <= eff_n) {
                    esc_p = eff_sc_all + ob * 16;
                    eb_p  = eff_b_all + ob * 16;
                } else {
                    for (int32_t l = 0; l < 16; ++l) {
                        int32_t c = ob * 16 + l;
                        esc_local[l] = (c < out_ch) ? (sc_all[c] * inv_out) : 0.0f;
                        eb_local[l]  = (c < out_ch) ? (b_all[c] * inv_out) : 0.0f;
                    }
                    esc_p = esc_local;
                    eb_p  = eb_local;
                }

                const bool full16 = (ob * 16 + 16 <= out_ch);
                const bool exact8 = (!full16 && ob * 16 + 8 == out_ch);
                uint8_t* __restrict__ out_ob = out_row + ob * 16;
                const uint8_t* __restrict__ res_ob = HAS_RES ? (res_row + ob * 16) : nullptr;

                if (exact8) {
                    auto do_px8 = [&](int32_t x) {
                        __m256i a0 = _mm256_setzero_si256();
                        const int32_t ix0 = x * STRIDE - pad;
                        for (int32_t ky = 0; ky < KS; ++ky) {
                            const uint8_t* in_row = in_rows[ky];
                            if constexpr (KS > 1) { if (!in_row) continue; }
                            for (int32_t kx = 0; kx < KS; ++kx) {
                                int32_t ix = ix0 + kx;
                                if constexpr (KS > 1) {
                                    if (static_cast<uint32_t>(ix) >= static_cast<uint32_t>(in_w)) continue;
                                }
                                const uint8_t* px = in_row + static_cast<size_t>(ix) * in_c_pad;
                                const int8_t* wp = wb + static_cast<size_t>(ky * KS + kx) * ic4 * 64;
                                for (int32_t ig = 0; ig < ic4; ++ig) {
                                    a0 = vnni_dpbusd(a0, broadcast_u8x4(px + ig * 4),
                                        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wp + ig * 64)));
                                }
                            }
                        }
                        const size_t off = static_cast<size_t>(x) * out_c_pad;
                        epilogue_store_8u8_fast<HAS_RES>(a0, esc_p, eb_p, eff_res_s, HAS_RES ? (res_ob + off) : nullptr, out_ob + off);
                    };

                    int32_t ox = 0;
                    for (; ox < ox_lo && ox < out_w; ++ox) do_px8(ox);
                    if (ox < ox_hi) {
                        ox = vnni_micro_row_8x12<KS, STRIDE, HAS_RES>(
                            in_rows, ox, ox_hi, pad, in_c_pad, out_c_pad, x_step,
                            wb, ic4, esc_p, eb_p, eff_res_s, res_ob, out_ob
                        );
                    }
                    for (; ox < out_w; ++ox) do_px8(ox);
                    continue;
                }

                alignas(16) uint8_t mask_arr[16];
                if (!full16) {
                    for (int32_t l = 0; l < 16; ++l) mask_arr[l] = (ob * 16 + l < out_ch) ? 0xFFu : 0x00u;
                }
                const __m128i ch_mask = full16 ? full_mask : _mm_load_si128(reinterpret_cast<const __m128i*>(mask_arr));

                auto do_px16 = [&](int32_t x) {
                    __m256i a0 = _mm256_setzero_si256();
                    __m256i a1 = _mm256_setzero_si256();
                    const int32_t ix0 = x * STRIDE - pad;
                    for (int32_t ky = 0; ky < KS; ++ky) {
                        const uint8_t* in_row = in_rows[ky];
                        if constexpr (KS > 1) { if (!in_row) continue; }
                        for (int32_t kx = 0; kx < KS; ++kx) {
                            int32_t ix = ix0 + kx;
                            if constexpr (KS > 1) {
                                if (static_cast<uint32_t>(ix) >= static_cast<uint32_t>(in_w)) continue;
                            }
                            const uint8_t* px = in_row + static_cast<size_t>(ix) * in_c_pad;
                            const int8_t* wp = wb + static_cast<size_t>(ky * KS + kx) * ic4 * 64;
                            for (int32_t ig = 0; ig < ic4; ++ig) {
                                __m256i xv = broadcast_u8x4(px + ig * 4);
                                a0 = vnni_dpbusd(a0, xv, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wp + ig * 64)));
                                a1 = vnni_dpbusd(a1, xv, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wp + ig * 64 + 32)));
                            }
                        }
                    }
                    const size_t off = static_cast<size_t>(x) * out_c_pad;
                    if (full16) {
                        epilogue_store_16u8_fast<HAS_RES, false>(a0, a1, esc_p, eb_p, eff_res_s, HAS_RES ? (res_ob + off) : nullptr, ch_mask, out_ob + off);
                    } else {
                        epilogue_store_16u8_fast<HAS_RES, true>(a0, a1, esc_p, eb_p, eff_res_s, HAS_RES ? (res_ob + off) : nullptr, ch_mask, out_ob + off);
                    }
                };

                int32_t ox = 0;
                for (; ox < ox_lo && ox < out_w; ++ox) do_px16(ox);
                if (full16 && ox + 6 <= ox_hi) {
                    ox = vnni_micro_row_16x6<KS, STRIDE, HAS_RES>(
                        in_rows, ox, ox_hi, pad, in_c_pad, out_c_pad, x_step,
                        wb, ic4, esc_p, eb_p, eff_res_s, res_ob, out_ob
                    );
                }
                for (; ox < out_w; ++ox) do_px16(ox);
            }
        }
    });
}

template <int KS, int STRIDE>
static inline void dispatch_vnni_res(const LaminarCpuOp& op, const HybridTaskCtx& ctx, bool use_ecores) {
    if (op.has_residual) run_conv2d_vnni_u8_spec<KS, STRIDE, true>(op, ctx, use_ecores);
    else                 run_conv2d_vnni_u8_spec<KS, STRIDE, false>(op, ctx, use_ecores);
}
#endif

static void run_conv2d_vnni_u8(const LaminarCpuOp& op, const HybridTaskCtx& ctx, bool use_ecores) {
#if defined(__AVX2__) && defined(__FMA__)
    if (op.kernel_size == 3 && op.stride == 1) { dispatch_vnni_res<3, 1>(op, ctx, use_ecores); return; }
    if (op.kernel_size == 3 && op.stride == 2) { dispatch_vnni_res<3, 2>(op, ctx, use_ecores); return; }
    if (op.kernel_size == 1 && op.stride == 1) { dispatch_vnni_res<1, 1>(op, ctx, use_ecores); return; }
#endif
    const int32_t in_ch = op.in_ch;
    const int32_t out_ch = op.out_ch;
    const int32_t in_h = op.in_h;
    const int32_t in_w = op.in_w;
    const int32_t out_h = op.out_h;
    const int32_t out_w = op.out_w;
    const int32_t ks = op.kernel_size;
    const int32_t stride = op.stride;
    const int32_t pad = op.pad;
    const int32_t in_c_pad = pad_up(in_ch, 8);
    const int32_t out_c_pad = pad_up(out_ch, 8);
    const int32_t oc16 = (out_ch + 15) / 16;
    const int32_t ic4_rt = (in_ch + 3) / 4;
    const int32_t kk = ks * ks;
    const size_t w_ob_stride = static_cast<size_t>(kk) * ic4_rt * 64;

    const uint8_t* __restrict__ in_all = op.in_ptr;
    const uint8_t* __restrict__ res_all = op.has_residual ? op.res_ptr : nullptr;
    const int8_t* __restrict__ w_all = reinterpret_cast<const int8_t*>(op.w_ptr);
    const float* __restrict__ b_all = op.b_ptr;
    const float* __restrict__ sc_all = op.scale_ptr;
    uint8_t* __restrict__ out_all = op.out_ptr;
    const float inv_out_s = op.scale0;
    const float res_s = op.scale1;

    parallel_for_hybrid(ctx, out_h, 2, ctx.n_pcores * 2, use_ecores, [&](int32_t y_lo, int32_t y_hi) {
        for (int32_t oy = y_lo; oy < y_hi; ++oy) {
            uint8_t* __restrict__ out_row = out_all + static_cast<size_t>(oy) * out_w * out_c_pad;
            const uint8_t* __restrict__ res_row = res_all ? (res_all + static_cast<size_t>(oy) * out_w * out_c_pad) : nullptr;
            for (int32_t ob = 0; ob < oc16; ++ob) {
                const int8_t* wb = w_all + static_cast<size_t>(ob) * w_ob_stride;
                const int32_t lim = std::min(16, out_c_pad - ob * 16);
                for (int32_t ox = 0; ox < out_w; ++ox) {
                    int32_t acc[16] = {};
                    const int32_t ix0 = ox * stride - pad;
                    for (int32_t ky = 0; ky < ks; ++ky) {
                        int32_t iy = oy * stride + ky - pad;
                        if (static_cast<uint32_t>(iy) >= static_cast<uint32_t>(in_h)) continue;
                        const uint8_t* in_row = in_all + static_cast<size_t>(iy) * in_w * in_c_pad;
                        for (int32_t kx = 0; kx < ks; ++kx) {
                            int32_t ix = ix0 + kx;
                            if (static_cast<uint32_t>(ix) >= static_cast<uint32_t>(in_w)) continue;
                            const uint8_t* px = in_row + static_cast<size_t>(ix) * in_c_pad;
                            const int8_t* wp = wb + static_cast<size_t>(ky * ks + kx) * ic4_rt * 64;
                            for (int32_t ig = 0; ig < ic4_rt; ++ig) {
                                const uint8_t x0 = px[ig * 4 + 0];
                                const uint8_t x1 = px[ig * 4 + 1];
                                const uint8_t x2 = px[ig * 4 + 2];
                                const uint8_t x3 = px[ig * 4 + 3];
                                const int8_t* wbase = wp + ig * 64;
                                for (int32_t half = 0; half < 2; ++half) {
                                    const int8_t* wh = wbase + half * 32;
                                    for (int32_t ol = 0; ol < 8; ++ol) {
                                        acc[half * 8 + ol] +=
                                            static_cast<int32_t>(x0) * static_cast<int32_t>(wh[ol * 4 + 0]) +
                                            static_cast<int32_t>(x1) * static_cast<int32_t>(wh[ol * 4 + 1]) +
                                            static_cast<int32_t>(x2) * static_cast<int32_t>(wh[ol * 4 + 2]) +
                                            static_cast<int32_t>(x3) * static_cast<int32_t>(wh[ol * 4 + 3]);
                                    }
                                }
                            }
                        }
                    }
                    const size_t off = static_cast<size_t>(ox) * out_c_pad + ob * 16;
                    for (int32_t l = 0; l < lim; ++l) {
                        if (ob * 16 + l >= out_ch) {
                            out_row[off + l] = 0u;
                            continue;
                        }
                        float f = static_cast<float>(acc[l]) * sc_all[ob * 16 + l] + b_all[ob * 16 + l];
                        if (res_row) f += static_cast<float>(res_row[off + l]) * res_s;
                        if (op.relu && f < 0.0f) f = 0.0f;
                        out_row[off + l] = quant_u8(f, inv_out_s);
                    }
                }
            }
        }
    });
}

// ============================================================================
// 4. Vectorized AVX2 Bilinear 2x Upsample + Lateral Add (FP32 and INT8 u8)
// ============================================================================

static void run_upsample_add_fp32(const LaminarCpuOp& op, const HybridTaskCtx& ctx, bool use_ecores) {
    const int32_t batch = op.batch;
    const int32_t ch = op.in_ch;
    const int32_t c_pad = pad_up(ch, 8);
    const int32_t in_h = op.in_h;
    const int32_t in_w = op.in_w;
    const int32_t out_h = op.out_h;
    const int32_t out_w = op.out_w;
    const float* __restrict__ low_all = reinterpret_cast<const float*>(op.in_ptr);
    const float* __restrict__ lat_all = reinterpret_cast<const float*>(op.res_ptr);
    float* __restrict__ out_all = reinterpret_cast<float*>(op.out_ptr);

    auto run_row = [&](int32_t bi, int32_t oy) {
        const float* low_b = low_all + static_cast<size_t>(bi) * in_h * in_w * c_pad;
        const float* lat_row = lat_all + (static_cast<size_t>(bi) * out_h + oy) * out_w * c_pad;
        float* out_row = out_all + (static_cast<size_t>(bi) * out_h + oy) * out_w * c_pad;

        float sy = std::clamp((static_cast<float>(oy) + 0.5f) * 0.5f - 0.5f, 0.0f, static_cast<float>(in_h - 1));
        int32_t y0 = static_cast<int32_t>(sy);
        int32_t y1 = std::min(y0 + 1, in_h - 1);
        float wy = sy - static_cast<float>(y0);
        float iwy = 1.0f - wy;
        const float* r0 = low_b + static_cast<size_t>(y0) * in_w * c_pad;
        const float* r1 = low_b + static_cast<size_t>(y1) * in_w * c_pad;

        for (int32_t ox = 0; ox < out_w; ++ox) {
            float sx = std::clamp((static_cast<float>(ox) + 0.5f) * 0.5f - 0.5f, 0.0f, static_cast<float>(in_w - 1));
            int32_t x0 = static_cast<int32_t>(sx);
            int32_t x1 = std::min(x0 + 1, in_w - 1);
            float wx = sx - static_cast<float>(x0);
            float iwx = 1.0f - wx;
            float w00 = iwy * iwx, w01 = iwy * wx, w10 = wy * iwx, w11 = wy * wx;
            const float* p00 = r0 + x0 * c_pad;
            const float* p01 = r0 + x1 * c_pad;
            const float* p10 = r1 + x0 * c_pad;
            const float* p11 = r1 + x1 * c_pad;
            const float* lp = lat_row + ox * c_pad;
            float* op_px = out_row + ox * c_pad;
#if defined(__AVX2__) && defined(__FMA__)
            __m256 vw00 = _mm256_set1_ps(w00), vw01 = _mm256_set1_ps(w01);
            __m256 vw10 = _mm256_set1_ps(w10), vw11 = _mm256_set1_ps(w11);
            for (int32_t c = 0; c < c_pad; c += 8) {
                __m256 v = _mm256_loadu_ps(lp + c);
                v = _mm256_fmadd_ps(vw00, _mm256_loadu_ps(p00 + c), v);
                v = _mm256_fmadd_ps(vw01, _mm256_loadu_ps(p01 + c), v);
                v = _mm256_fmadd_ps(vw10, _mm256_loadu_ps(p10 + c), v);
                v = _mm256_fmadd_ps(vw11, _mm256_loadu_ps(p11 + c), v);
                _mm256_storeu_ps(op_px + c, v);
            }
#else
            for (int32_t c = 0; c < c_pad; ++c) {
                op_px[c] = w00 * p00[c] + w01 * p01[c] + w10 * p10[c] + w11 * p11[c] + lp[c];
            }
#endif
        }
    };

    if (ctx.batch_idx >= 0) {
        for (int32_t oy = 0; oy < out_h; ++oy) run_row(ctx.batch_idx, oy);
        return;
    }
    const int32_t total_rows = batch * out_h;
    parallel_for_hybrid(ctx, total_rows, 2, ctx.n_pcores, use_ecores, [&](int32_t r_lo, int32_t r_hi) {
        for (int32_t br = r_lo; br < r_hi; ++br) {
            const int32_t bi = br / out_h;
            const int32_t oy = br - bi * out_h;
            run_row(bi, oy);
        }
    });
}

static void run_upsample_add_u8(const LaminarCpuOp& op, const HybridTaskCtx& ctx, bool use_ecores) {
    const int32_t ch = op.in_ch;
    const int32_t c_pad = pad_up(ch, 8);
    const int32_t in_h = op.in_h;
    const int32_t in_w = op.in_w;
    const int32_t out_h = op.out_h;
    const int32_t out_w = op.out_w;
    const float s_low_eff = op.scale0 * op.scale2;
    const float s_lat_eff = op.scale1 * op.scale2;
    const uint8_t* __restrict__ low_all = op.in_ptr;
    const uint8_t* __restrict__ lat_all = op.res_ptr;
    uint8_t* __restrict__ out_all = op.out_ptr;

    parallel_for_hybrid(ctx, out_h, 4, ctx.n_pcores, use_ecores, [&](int32_t y_lo, int32_t y_hi) {
        for (int32_t oy = y_lo; oy < y_hi; ++oy) {
            const uint8_t* lat_row = lat_all + static_cast<size_t>(oy) * out_w * c_pad;
            uint8_t* out_row = out_all + static_cast<size_t>(oy) * out_w * c_pad;
            float sy = std::clamp((static_cast<float>(oy) + 0.5f) * 0.5f - 0.5f, 0.0f, static_cast<float>(in_h - 1));
            int32_t y0 = static_cast<int32_t>(sy);
            int32_t y1 = std::min(y0 + 1, in_h - 1);
            int32_t wy4 = static_cast<int32_t>(std::lrintf((sy - static_cast<float>(y0)) * 4.0f));
            int32_t iwy4 = 4 - wy4;
            const uint8_t* r0 = low_all + static_cast<size_t>(y0) * in_w * c_pad;
            const uint8_t* r1 = low_all + static_cast<size_t>(y1) * in_w * c_pad;

#if defined(__AVX2__) && defined(__FMA__)
            const __m256 vsl16 = _mm256_set1_ps(s_low_eff * 0.0625f);
            const __m256 vslat = _mm256_set1_ps(s_lat_eff);
            const __m256 v255  = _mm256_set1_ps(255.0f);
            for (int32_t ox = 0; ox < out_w; ++ox) {
                int32_t x0, x1, wx4;
                if (ox == 0) {
                    x0 = 0; x1 = 0; wx4 = 0;
                } else if (ox >= out_w - 1) {
                    x0 = in_w - 1; x1 = in_w - 1; wx4 = 0;
                } else {
                    x0 = (ox - 1) >> 1;
                    x1 = std::min(x0 + 1, in_w - 1);
                    wx4 = (ox & 1) ? 1 : 3;
                }
                const int32_t iwx4 = 4 - wx4;
                const __m256i vw00 = _mm256_set1_epi16(static_cast<int16_t>(iwy4 * iwx4));
                const __m256i vw01 = _mm256_set1_epi16(static_cast<int16_t>(iwy4 * wx4));
                const __m256i vw10 = _mm256_set1_epi16(static_cast<int16_t>(wy4 * iwx4));
                const __m256i vw11 = _mm256_set1_epi16(static_cast<int16_t>(wy4 * wx4));
                const uint8_t* p00 = r0 + x0 * c_pad;
                const uint8_t* p01 = r0 + x1 * c_pad;
                const uint8_t* p10 = r1 + x0 * c_pad;
                const uint8_t* p11 = r1 + x1 * c_pad;
                const uint8_t* lp  = lat_row + ox * c_pad;
                uint8_t* op_px = out_row + ox * c_pad;

                int32_t c = 0;
                for (; c + 16 <= ch; c += 16) {
                    __m256i u00 = _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p00 + c)));
                    __m256i u01 = _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p01 + c)));
                    __m256i u10 = _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p10 + c)));
                    __m256i u11 = _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p11 + c)));
                    __m256i sum16 = _mm256_add_epi16(
                        _mm256_add_epi16(_mm256_mullo_epi16(u00, vw00), _mm256_mullo_epi16(u01, vw01)),
                        _mm256_add_epi16(_mm256_mullo_epi16(u10, vw10), _mm256_mullo_epi16(u11, vw11))
                    );
                    __m128i bl = _mm_loadu_si128(reinterpret_cast<const __m128i*>(lp + c));
                    __m256 f0 = _mm256_fmadd_ps(
                        _mm256_cvtepi32_ps(_mm256_cvtepu16_epi32(_mm256_castsi256_si128(sum16))),
                        vsl16,
                        _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(bl)), vslat)
                    );
                    __m256 f1 = _mm256_fmadd_ps(
                        _mm256_cvtepi32_ps(_mm256_cvtepu16_epi32(_mm256_extracti128_si256(sum16, 1))),
                        vsl16,
                        _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(bl, 8))), vslat)
                    );
                    f0 = _mm256_min_ps(f0, v255);
                    f1 = _mm256_min_ps(f1, v255);
                    __m256i p16 = _mm256_permute4x64_epi64(
                        _mm256_packus_epi32(_mm256_cvtps_epi32(f0), _mm256_cvtps_epi32(f1)), 0xD8);
                    __m128i p8 = _mm_packus_epi16(_mm256_castsi256_si128(p16), _mm256_extracti128_si256(p16, 1));
                    _mm_storeu_si128(reinterpret_cast<__m128i*>(op_px + c), p8);
                }
                for (; c < ch; ++c) {
                    int32_t s16 = iwy4 * iwx4 * p00[c] + iwy4 * wx4 * p01[c] + wy4 * iwx4 * p10[c] + wy4 * wx4 * p11[c];
                    op_px[c] = quant_u8(static_cast<float>(s16) * (s_low_eff * 0.0625f) + s_lat_eff * lp[c], 1.0f);
                }
                for (int32_t k = ch; k < c_pad; ++k) op_px[k] = 0u;
            }
#else
            float wy = static_cast<float>(wy4) * 0.25f;
            float iwy = 1.0f - wy;
            for (int32_t ox = 0; ox < out_w; ++ox) {
                float sx = std::clamp((static_cast<float>(ox) + 0.5f) * 0.5f - 0.5f, 0.0f, static_cast<float>(in_w - 1));
                int32_t x0 = static_cast<int32_t>(sx);
                int32_t x1 = std::min(x0 + 1, in_w - 1);
                float wx = sx - static_cast<float>(x0);
                float iwx = 1.0f - wx;
                const float w00 = iwy * iwx * s_low_eff;
                const float w01 = iwy * wx * s_low_eff;
                const float w10 = wy * iwx * s_low_eff;
                const float w11 = wy * wx * s_low_eff;
                const uint8_t* p00 = r0 + x0 * c_pad;
                const uint8_t* p01 = r0 + x1 * c_pad;
                const uint8_t* p10 = r1 + x0 * c_pad;
                const uint8_t* p11 = r1 + x1 * c_pad;
                const uint8_t* lp = lat_row + ox * c_pad;
                uint8_t* op_px = out_row + ox * c_pad;
                for (int32_t c = 0; c < ch; ++c) {
                    float v = w00 * p00[c] + w01 * p01[c] + w10 * p10[c] + w11 * p11[c] + s_lat_eff * lp[c];
                    op_px[c] = quant_u8(v, 1.0f);
                }
                for (int32_t c = ch; c < c_pad; ++c) op_px[c] = 0u;
            }
#endif
        }
    });
}

// ============================================================================
// 5. Vectorized AVX2 Final 1x1 FP32-Weight Detection Head -> NCHW FP32 [out_ch, H, W]
// ============================================================================

#if defined(__AVX2__) && defined(__FMA__)
static inline float hsum256_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}
#endif

static void run_head_1x1(const LaminarCpuOp& op, bool in_u8, const HybridTaskCtx& ctx, bool use_ecores) {
    const int32_t in_ch = op.in_ch;
    const int32_t out_ch = op.out_ch;
    const int32_t h = op.in_h;
    const int32_t w = op.in_w;
    const int32_t hw = h * w;
    const int32_t in_c_pad = pad_up(in_ch, 8);
    const float act_s = op.scale0;
    const float* __restrict__ w_oihw = reinterpret_cast<const float*>(op.w_ptr);
    const float* __restrict__ b_p = op.b_ptr;
    float* __restrict__ out_nchw = reinterpret_cast<float*>(op.out_ptr);

#if defined(__AVX2__) && defined(__FMA__)
    if (in_u8 && in_ch == 32 && out_ch == 5) {
        // Ultra-fast specialized AVX2 path for 32->5 detection head (router960 & router1280):
        // Pre-scale 5x32 FP32 weights (640B, fits in 10 cache lines in L1d) and reuse each
        // pixel's 32-byte -> 4x__m256 conversion across all 5 output channels!
        alignas(32) float ws[5 * 32];
        for (int32_t i = 0; i < 5 * 32; ++i) ws[i] = w_oihw[i] * act_s;
        const float b0 = b_p[0], b1 = b_p[1], b2 = b_p[2], b3 = b_p[3], b4 = b_p[4];
        float* __restrict__ o0 = out_nchw + 0 * hw;
        float* __restrict__ o1 = out_nchw + 1 * hw;
        float* __restrict__ o2 = out_nchw + 2 * hw;
        float* __restrict__ o3 = out_nchw + 3 * hw;
        float* __restrict__ o4 = out_nchw + 4 * hw;

        parallel_for_hybrid(ctx, h, 4, ctx.n_pcores, use_ecores, [&](int32_t y_lo, int32_t y_hi) {
            for (int32_t oy = y_lo; oy < y_hi; ++oy) {
                const uint8_t* __restrict__ in_row = op.in_ptr + static_cast<size_t>(oy) * w * in_c_pad;
                const int32_t row_off = oy * w;
                for (int32_t ox = 0; ox < w; ++ox) {
                    const uint8_t* px = in_row + static_cast<size_t>(ox) * in_c_pad;
                    __m128i lo16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(px));
                    __m128i hi16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(px + 16));
                    __m256 x0 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo16));
                    __m256 x1 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(lo16, 8)));
                    __m256 x2 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi16));
                    __m256 x3 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(hi16, 8)));

                    auto dot32 = [&](const float* wp) -> __m256 {
                        __m256 s0 = _mm256_mul_ps(x0, _mm256_load_ps(wp + 0));
                        __m256 s1 = _mm256_mul_ps(x1, _mm256_load_ps(wp + 8));
                        s0 = _mm256_fmadd_ps(x2, _mm256_load_ps(wp + 16), s0);
                        s1 = _mm256_fmadd_ps(x3, _mm256_load_ps(wp + 24), s1);
                        return _mm256_add_ps(s0, s1);
                    };
                    const int32_t pix = row_off + ox;
                    o0[pix] = b0 + hsum256_ps(dot32(ws + 0));
                    o1[pix] = b1 + hsum256_ps(dot32(ws + 32));
                    o2[pix] = b2 + hsum256_ps(dot32(ws + 64));
                    o3[pix] = b3 + hsum256_ps(dot32(ws + 96));
                    o4[pix] = b4 + hsum256_ps(dot32(ws + 128));
                }
            }
        });
        return;
    }
#endif

    parallel_for_hybrid(ctx, h, 4, ctx.n_pcores, use_ecores, [&](int32_t y_lo, int32_t y_hi) {
        for (int32_t oy = y_lo; oy < y_hi; ++oy) {
            if (in_u8) {
                const uint8_t* in_row = op.in_ptr + static_cast<size_t>(oy) * w * in_c_pad;
                for (int32_t ox = 0; ox < w; ++ox) {
                    const uint8_t* px = in_row + static_cast<size_t>(ox) * in_c_pad;
                    const int32_t pix = oy * w + ox;
                    for (int32_t oc = 0; oc < out_ch; ++oc) {
                        const float* wr = w_oihw + oc * in_ch;
                        float dot = 0.0f;
                        int32_t ic = 0;
#if defined(__AVX2__) && defined(__FMA__)
                        __m256 vacc = _mm256_setzero_ps();
                        for (; ic + 8 <= in_ch; ic += 8) {
                            __m128i b8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(px + ic));
                            __m256 xv = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(b8));
                            vacc = _mm256_fmadd_ps(xv, _mm256_loadu_ps(wr + ic), vacc);
                        }
                        dot = hsum256_ps(vacc);
#endif
                        for (; ic < in_ch; ++ic) dot += static_cast<float>(px[ic]) * wr[ic];
                        out_nchw[oc * hw + pix] = b_p[oc] + dot * act_s;
                    }
                }
            } else {
                const float* in_row = reinterpret_cast<const float*>(op.in_ptr) + static_cast<size_t>(oy) * w * in_c_pad;
                for (int32_t ox = 0; ox < w; ++ox) {
                    const float* px = in_row + static_cast<size_t>(ox) * in_c_pad;
                    const int32_t pix = oy * w + ox;
                    for (int32_t oc = 0; oc < out_ch; ++oc) {
                        const float* wr = w_oihw + oc * in_ch;
                        float acc = b_p[oc];
                        int32_t ic = 0;
#if defined(__AVX2__) && defined(__FMA__)
                        __m256 vacc = _mm256_setzero_ps();
                        for (; ic + 8 <= in_ch; ic += 8) {
                            vacc = _mm256_fmadd_ps(_mm256_loadu_ps(px + ic), _mm256_loadu_ps(wr + ic), vacc);
                        }
                        acc += hsum256_ps(vacc);
#endif
                        for (; ic < in_ch; ++ic) acc += px[ic] * wr[ic];
                        out_nchw[oc * hw + pix] = acc;
                    }
                }
            }
        }
    });
}

// ============================================================================
// 6. Batched 2-Frame WarpAffineCrop, Single-Pass 2D DSNT, and v2/v3 Semantic Heads
// ============================================================================

static inline void sample_bgr_rgb(
    const uint8_t* frame, int32_t x, int32_t y, int32_t w, int32_t h, float out[3]
) {
    if (static_cast<uint32_t>(x) >= static_cast<uint32_t>(w) ||
        static_cast<uint32_t>(y) >= static_cast<uint32_t>(h)) {
        out[0] = 0.0f; out[1] = 0.0f; out[2] = 0.0f;
        return;
    }
    constexpr float INV255 = 1.0f / 255.0f;
    const uint8_t* p = frame + (static_cast<size_t>(y) * w + x) * 3;
    out[0] = p[2] * INV255;
    out[1] = p[1] * INV255;
    out[2] = p[0] * INV255;
}

static inline void sample_bilinear_bgr(
    const uint8_t* __restrict__ frame, float sx, float sy, int32_t w, int32_t h, float out[3]
) {
    int32_t ix = static_cast<int32_t>(std::floor(sx));
    int32_t iy = static_cast<int32_t>(std::floor(sy));
    float fx = sx - static_cast<float>(ix);
    float fy = sy - static_cast<float>(iy);
    float ifx = 1.0f - fx, ify = 1.0f - fy;
    if (static_cast<uint32_t>(ix) < static_cast<uint32_t>(w - 1) &&
        static_cast<uint32_t>(iy) < static_cast<uint32_t>(h - 1)) {
        constexpr float INV255 = 1.0f / 255.0f;
        const float w00 = ify * ifx * INV255;
        const float w01 = ify * fx * INV255;
        const float w10 = fy * ifx * INV255;
        const float w11 = fy * fx * INV255;
        const uint8_t* p00 = frame + (static_cast<size_t>(iy) * w + ix) * 3;
        const uint8_t* p10 = p00 + static_cast<size_t>(w) * 3;
        out[0] = w00 * p00[2] + w01 * p00[5] + w10 * p10[2] + w11 * p10[5];
        out[1] = w00 * p00[1] + w01 * p00[4] + w10 * p10[1] + w11 * p10[4];
        out[2] = w00 * p00[0] + w01 * p00[3] + w10 * p10[0] + w11 * p10[3];
        return;
    }
    float c00[3], c01[3], c10[3], c11[3];
    sample_bgr_rgb(frame, ix, iy, w, h, c00);
    sample_bgr_rgb(frame, ix + 1, iy, w, h, c01);
    sample_bgr_rgb(frame, ix, iy + 1, w, h, c10);
    sample_bgr_rgb(frame, ix + 1, iy + 1, w, h, c11);
    float w00 = ify * ifx, w01 = ify * fx, w10 = fy * ifx, w11 = fy * fx;
    for (int c = 0; c < 3; ++c) {
        out[c] = w00 * c00[c] + w01 * c01[c] + w10 * c10[c] + w11 * c11[c];
    }
}

static void run_warp_affine_crop_fp32(const LaminarCpuOp& op, const HybridTaskCtx& ctx, bool use_ecores) {
    const int32_t batch = op.batch;
    const int32_t out_h = op.out_h;
    const int32_t out_w = op.out_w;
    const int32_t src_h = op.extra0;
    const int32_t src_w = op.extra1;
    const uint8_t* frame_t = op.in_ptr;
    const uint8_t* frame_p = op.res_ptr;
    const float* h_inv = reinterpret_cast<const float*>(op.w_ptr);
    float* out_all = reinterpret_cast<float*>(op.out_ptr);

    auto run_row = [&](int32_t k, int32_t oy) {
        const float* h0 = h_inv + k * 18;
        const float* h1 = h0 + 9;
        float* out_row = out_all + (static_cast<size_t>(k) * out_h + oy) * out_w * 8;
        const float v = static_cast<float>(oy);
        const float bx0 = h0[1] * v + h0[2], by0 = h0[4] * v + h0[5], bw0 = h0[7] * v + h0[8];
        const float bx1 = h1[1] * v + h1[2], by1 = h1[4] * v + h1[5], bw1 = h1[7] * v + h1[8];
        for (int32_t ox = 0; ox < out_w; ++ox) {
            const float u = static_cast<float>(ox);
            const float inv_w0 = 1.0f / (h0[6] * u + bw0);
            const float sx0 = (h0[0] * u + bx0) * inv_w0;
            const float sy0 = (h0[3] * u + by0) * inv_w0;
            float rgb_t[3];
            sample_bilinear_bgr(frame_t, sx0, sy0, src_w, src_h, rgb_t);

            const float inv_w1 = 1.0f / (h1[6] * u + bw1);
            const float sx1 = (h1[0] * u + bx1) * inv_w1;
            const float sy1 = (h1[3] * u + by1) * inv_w1;
            float rgb_p[3];
            sample_bilinear_bgr(frame_p, sx1, sy1, src_w, src_h, rgb_p);

            float* dst = out_row + ox * 8;
            dst[0] = rgb_t[0]; dst[1] = rgb_t[1]; dst[2] = rgb_t[2];
            dst[3] = rgb_p[0]; dst[4] = rgb_p[1]; dst[5] = rgb_p[2];
            dst[6] = 0.0f;     dst[7] = 0.0f;
        }
    };

    if (ctx.batch_idx >= 0) {
        for (int32_t oy = 0; oy < out_h; ++oy) run_row(ctx.batch_idx, oy);
        return;
    }
    const int32_t total_rows = batch * out_h;
    parallel_for_hybrid(ctx, total_rows, 4, ctx.n_pcores, use_ecores, [&](int32_t r_lo, int32_t r_hi) {
        for (int32_t br = r_lo; br < r_hi; ++br) {
            const int32_t k = br / out_h;
            const int32_t oy = br - k * out_h;
            run_row(k, oy);
        }
    });
}

static void run_dsnt2d_soft_argmax(const LaminarCpuOp& op, const HybridTaskCtx& ctx, bool use_ecores) {
    const int32_t batch = op.batch;
    const int32_t num_kp = op.in_ch;
    const int32_t h = op.in_h;
    const int32_t w = op.in_w;
    const int32_t c_pad = pad_up(num_kp, 8);
    const int32_t hw = h * w;
    const float inv_w = 1.0f / static_cast<float>(w);
    const float inv_h = 1.0f / static_cast<float>(h);
    const float* logits = reinterpret_cast<const float*>(op.in_ptr);
    float* corners = reinterpret_cast<float*>(op.out_ptr);
    float* vars = reinterpret_cast<float*>(op.out1_ptr);

    auto run_kp = [&](int32_t b, int32_t kp) {
        const int32_t idx = b * num_kp + kp;
        const float* base = logits + static_cast<size_t>(b) * hw * c_pad;
        float gmax = -3.402823466e+38f;
        for (int32_t i = 0; i < hw; ++i) {
            float v = base[i * c_pad + kp];
            if (v > gmax) gmax = v;
        }
        // Single-pass exp: cache ew[] in stack buffer (saves 50% of std::exp calls!)
        float ew_stack[512];
        thread_local static std::vector<float> ew_heap;
        float* ew = (hw <= 512) ? ew_stack : (ew_heap.resize(static_cast<size_t>(hw)), ew_heap.data());
        float sum_w = 0.0f, sum_x = 0.0f, sum_y = 0.0f;
        for (int32_t y = 0; y < h; ++y) {
            float cy = (static_cast<float>(y) + 0.5f) * inv_h;
            for (int32_t x = 0; x < w; ++x) {
                int32_t p = y * w + x;
                float e = std::exp(base[p * c_pad + kp] - gmax);
                ew[p] = e;
                sum_w += e;
                sum_x += e * ((static_cast<float>(x) + 0.5f) * inv_w);
                sum_y += e * cy;
            }
        }
        float inv_t = 1.0f / std::max(sum_w, 1e-30f);
        float ex = sum_x * inv_t;
        float ey = sum_y * inv_t;
        float vx = 0.0f, vy = 0.0f;
        for (int32_t y = 0; y < h; ++y) {
            float dy = (static_cast<float>(y) + 0.5f) * inv_h - ey;
            float dy2 = dy * dy;
            for (int32_t x = 0; x < w; ++x) {
                float prob = ew[y * w + x] * inv_t;
                float dx = (static_cast<float>(x) + 0.5f) * inv_w - ex;
                vx += prob * dx * dx;
                vy += prob * dy2;
            }
        }
        corners[idx * 2 + 0] = ex;
        corners[idx * 2 + 1] = ey;
        vars[idx * 2 + 0] = vx;
        vars[idx * 2 + 1] = vy;
    };

    if (ctx.batch_idx >= 0) {
        for (int32_t kp = 0; kp < num_kp; ++kp) run_kp(ctx.batch_idx, kp);
        return;
    }
    const int32_t total = batch * num_kp;
    parallel_for_hybrid(ctx, total, 1, ctx.n_pcores, use_ecores, [&](int32_t lo, int32_t hi) {
        for (int32_t idx = lo; idx < hi; ++idx) {
            const int32_t b = idx / num_kp;
            const int32_t kp = idx - b * num_kp;
            run_kp(b, kp);
        }
    });
}

static void run_gap_gmp_mlp(const LaminarCpuOp& op, const HybridTaskCtx& ctx, bool use_ecores) {
    const int32_t batch = op.batch;
    const int32_t ch = op.in_ch;
    const int32_t c_pad = pad_up(ch, 8);
    const int32_t hw = op.in_h * op.in_w;
    const int32_t hidden = op.extra0;
    const int32_t out_dim = op.extra1;
    const int32_t feat_dim = ch * 2;
    const float* feat_in = reinterpret_cast<const float*>(op.in_ptr);
    const float* w1 = reinterpret_cast<const float*>(op.w_ptr);
    const float* b1 = op.b_ptr;
    const float* w2 = reinterpret_cast<const float*>(op.aux0_ptr);
    const float* b2 = reinterpret_cast<const float*>(op.aux1_ptr);
    float* out_sem = reinterpret_cast<float*>(op.out_ptr);

    auto run_b = [&](int32_t b) {
        thread_local std::vector<float> feat;
        thread_local std::vector<float> hid;
        if (feat.size() < static_cast<size_t>(feat_dim)) feat.resize(static_cast<size_t>(feat_dim));
        if (hid.size() < static_cast<size_t>(hidden)) hid.resize(static_cast<size_t>(hidden));
        const float* base = feat_in + static_cast<size_t>(b) * hw * c_pad;
        for (int32_t c = 0; c < ch; ++c) {
            float sum = 0.0f;
            float mx = -3.402823466e+38f;
            for (int32_t i = 0; i < hw; ++i) {
                float v = base[i * c_pad + c];
                sum += v;
                if (v > mx) mx = v;
            }
            feat[c] = sum / static_cast<float>(hw);
            feat[ch + c] = mx;
        }
        for (int32_t h = 0; h < hidden; ++h) {
            float acc = b1[h];
            const float* wr = w1 + h * feat_dim;
            int32_t i = 0;
#if defined(__AVX2__) && defined(__FMA__)
            __m256 vacc = _mm256_setzero_ps();
            for (; i + 8 <= feat_dim; i += 8) {
                vacc = _mm256_fmadd_ps(_mm256_loadu_ps(wr + i), _mm256_loadu_ps(feat.data() + i), vacc);
            }
            acc += hsum256_ps(vacc);
#endif
            for (; i < feat_dim; ++i) acc += wr[i] * feat[i];
            hid[h] = (acc > 0.0f) ? acc : 0.0f;
        }
        float* dst = out_sem + b * out_dim;
        for (int32_t o = 0; o < out_dim; ++o) {
            float acc = b2[o];
            const float* wr = w2 + o * hidden;
            int32_t i = 0;
#if defined(__AVX2__) && defined(__FMA__)
            __m256 vacc = _mm256_setzero_ps();
            for (; i + 8 <= hidden; i += 8) {
                vacc = _mm256_fmadd_ps(_mm256_loadu_ps(wr + i), _mm256_loadu_ps(hid.data() + i), vacc);
            }
            acc += hsum256_ps(vacc);
#endif
            for (; i < hidden; ++i) acc += wr[i] * hid[i];
            dst[o] = acc;
        }
    };

    if (ctx.batch_idx >= 0) { run_b(ctx.batch_idx); return; }
    parallel_for_hybrid(ctx, batch, 1, ctx.n_pcores, use_ecores, [&](int32_t lo, int32_t hi) {
        for (int32_t b = lo; b < hi; ++b) run_b(b);
    });
}

static void run_masked_pool_mlp(const LaminarCpuOp& op, const HybridTaskCtx& ctx, bool use_ecores) {
    const int32_t batch = op.batch;
    const int32_t s16_ch = op.in_ch;
    const int32_t s16_c_pad = pad_up(s16_ch, 8);
    const int32_t s16_hw = op.in_h * op.in_w;
    const int32_t f8_ch = op.out_ch;
    const int32_t f8_c_pad = pad_up(f8_ch, 8);
    const int32_t f8_h = op.extra2;
    const int32_t f8_w = op.extra3;
    const int32_t f8_hw = f8_h * f8_w;
    const int32_t hidden = op.extra0;
    const int32_t out_dim = op.extra1;
    const int32_t feat_dim = s16_ch * 2 + f8_ch * 2;

    const float* s16_in = reinterpret_cast<const float*>(op.in_ptr);
    const float* f8_in = reinterpret_cast<const float*>(op.res_ptr);
    const float* corners = op.scale_ptr;
    const float* w1 = reinterpret_cast<const float*>(op.w_ptr);
    const float* b1 = op.b_ptr;
    const float* w2 = reinterpret_cast<const float*>(op.aux0_ptr);
    const float* b2 = reinterpret_cast<const float*>(op.aux1_ptr);
    float* out_sem = reinterpret_cast<float*>(op.out_ptr);

    auto run_b = [&](int32_t b) {
        thread_local std::vector<float> mask;
        thread_local std::vector<float> feat;
        thread_local std::vector<float> hid;
        if (mask.size() < static_cast<size_t>(f8_hw)) mask.resize(static_cast<size_t>(f8_hw));
        if (feat.size() < static_cast<size_t>(feat_dim)) feat.resize(static_cast<size_t>(feat_dim));
        if (hid.size() < static_cast<size_t>(hidden)) hid.resize(static_cast<size_t>(hidden));
        const float* cb = corners + b * 8;
        float x0 = cb[0], y0 = cb[1], x1 = cb[2], y1 = cb[3];
        float x2 = cb[4], y2 = cb[5], x3 = cb[6], y3 = cb[7];
        float cx = 0.25f * (x0 + x1 + x2 + x3);
        float cy = 0.25f * (y0 + y1 + y2 + y3);
        float min_x = std::min({x0, x1, x2, x3});
        float max_x = std::max({x0, x1, x2, x3});
        float min_y = std::min({y0, y1, y2, y3});
        float max_y = std::max({y0, y1, y2, y3});
        float sx = std::clamp((max_x - min_x) * 0.5f, 0.14f, 0.5f);
        float sy = std::clamp((max_y - min_y) * 0.5f, 0.14f, 0.5f);
        float msum = 0.0f;
        for (int32_t gy = 0; gy < f8_h; ++gy) {
            float fy = (static_cast<float>(gy) + 0.5f) / static_cast<float>(f8_h);
            float dy = (fy - cy) / sy;
            for (int32_t gx = 0; gx < f8_w; ++gx) {
                float fx = (static_cast<float>(gx) + 0.5f) / static_cast<float>(f8_w);
                float dx = (fx - cx) / sx;
                float m = std::exp(-0.5f * (dx * dx + dy * dy));
                mask[gy * f8_w + gx] = m;
                msum += m;
            }
        }
        msum = std::max(msum, 1e-4f);

        const float* s16_b = s16_in + static_cast<size_t>(b) * s16_hw * s16_c_pad;
        for (int32_t c = 0; c < s16_ch; ++c) {
            float sum = 0.0f, mx = -3.402823466e+38f;
            for (int32_t i = 0; i < s16_hw; ++i) {
                float v = s16_b[i * s16_c_pad + c];
                sum += v;
                if (v > mx) mx = v;
            }
            feat[c] = sum / static_cast<float>(s16_hw);
            feat[s16_ch + c] = mx;
        }
        const float* f8_b = f8_in + static_cast<size_t>(b) * f8_hw * f8_c_pad;
        const int32_t f8_off = s16_ch * 2;
        for (int32_t c = 0; c < f8_ch; ++c) {
            float sum = 0.0f, mx = -3.402823466e+38f;
            for (int32_t i = 0; i < f8_hw; ++i) {
                float v = f8_b[i * f8_c_pad + c] * mask[i];
                sum += v;
                if (v > mx) mx = v;
            }
            feat[f8_off + c] = sum / msum;
            feat[f8_off + f8_ch + c] = mx;
        }
        for (int32_t h = 0; h < hidden; ++h) {
            float acc = b1[h];
            const float* wr = w1 + h * feat_dim;
            int32_t i = 0;
#if defined(__AVX2__) && defined(__FMA__)
            __m256 vacc = _mm256_setzero_ps();
            for (; i + 8 <= feat_dim; i += 8) {
                vacc = _mm256_fmadd_ps(_mm256_loadu_ps(wr + i), _mm256_loadu_ps(feat.data() + i), vacc);
            }
            acc += hsum256_ps(vacc);
#endif
            for (; i < feat_dim; ++i) acc += wr[i] * feat[i];
            hid[h] = (acc > 0.0f) ? acc : 0.0f;
        }
        float* dst = out_sem + b * out_dim;
        for (int32_t o = 0; o < out_dim; ++o) {
            float acc = b2[o];
            const float* wr = w2 + o * hidden;
            int32_t i = 0;
#if defined(__AVX2__) && defined(__FMA__)
            __m256 vacc = _mm256_setzero_ps();
            for (; i + 8 <= hidden; i += 8) {
                vacc = _mm256_fmadd_ps(_mm256_loadu_ps(wr + i), _mm256_loadu_ps(hid.data() + i), vacc);
            }
            acc += hsum256_ps(vacc);
#endif
            for (; i < hidden; ++i) acc += wr[i] * hid[i];
            dst[o] = acc;
        }
    };

    if (ctx.batch_idx >= 0) { run_b(ctx.batch_idx); return; }
    parallel_for_hybrid(ctx, batch, 1, ctx.n_pcores, use_ecores, [&](int32_t lo, int32_t hi) {
        for (int32_t b = lo; b < hi; ++b) run_b(b);
    });
}

// ============================================================================
// Graph Dispatch & C ABI Exports
// ============================================================================

static void exec_op_dispatch(const LaminarCpuOp& op, const HybridTaskCtx& ctx, bool use_ecores) {
    switch (op.kind) {
        case OP_BGR_LETTERBOX_STEM_FP32:
            run_bgr_letterbox_stem(op, false, ctx, use_ecores);
            break;
        case OP_BGR_LETTERBOX_STEM_U8:
            run_bgr_letterbox_stem(op, true, ctx, use_ecores);
            break;
        case OP_BGR_LETTERBOX_STEM_VNNI_U8:
            run_bgr_letterbox_stem_vnni(op, ctx, use_ecores);
            break;
        case OP_NCHW_STEM_FP32:
            run_nchw_stem(op, false, ctx, use_ecores);
            break;
        case OP_NCHW_STEM_U8:
            run_nchw_stem(op, true, ctx, use_ecores);
            break;
        case OP_CONV2D_FP32:
            run_conv2d_fp32(op, ctx, use_ecores);
            break;
        case OP_CONV2D_VNNI_U8:
            run_conv2d_vnni_u8(op, ctx, use_ecores);
            break;
        case OP_UPSAMPLE_ADD_FP32:
            run_upsample_add_fp32(op, ctx, use_ecores);
            break;
        case OP_UPSAMPLE_ADD_U8:
            run_upsample_add_u8(op, ctx, use_ecores);
            break;
        case OP_HEAD_1X1_FP32:
            run_head_1x1(op, false, ctx, use_ecores);
            break;
        case OP_HEAD_1X1_U8:
            run_head_1x1(op, true, ctx, use_ecores);
            break;
        case OP_WARP_AFFINE_CROP_FP32:
            run_warp_affine_crop_fp32(op, ctx, use_ecores);
            break;
        case OP_DSNT_2D_SOFTMAX:
            run_dsnt2d_soft_argmax(op, ctx, use_ecores);
            break;
        case OP_GAP_GMP_MLP:
            run_gap_gmp_mlp(op, ctx, use_ecores);
            break;
        case OP_MASKED_POOL_MLP:
            run_masked_pool_mlp(op, ctx, use_ecores);
            break;
        default:
            break;
    }
}

extern "C" void laminar_cpu_vision_run_graph(
    const LaminarCpuOp* ops,
    int32_t num_ops,
    int32_t num_threads
) {
    get_hybrid_pool().run_graph(ops, num_ops, num_threads);
}

extern "C" void laminar_cpu_vision_memcpy(
    uint8_t* dst,
    const uint8_t* src,
    size_t nbytes,
    int32_t num_threads
) {
    get_hybrid_pool().run_memcpy(dst, src, nbytes, num_threads);
}

extern "C" int32_t laminar_cpu_vision_topology(int32_t* out_pcores, int32_t* out_ecores) {
    auto& pool = get_hybrid_pool();
    if (out_pcores) *out_pcores = pool.total_pcores;
    if (out_ecores) *out_ecores = pool.total_ecores;
    return pool.max_workers;
}

extern "C" int32_t laminar_cpu_vision_isa_flags() {
    int32_t f = 0;
#if defined(__AVX2__)
    f |= 1;
#endif
#if defined(__FMA__)
    f |= 2;
#endif
#if defined(__AVXVNNI__)
    f |= 4;
#endif
#if defined(__ARM_NEON) || defined(__aarch64__)
    f |= 8;
#endif
    // Bit 16 indicates persistent multi-threaded execution pool is active.
    f |= 16;
    return f;
}
"#;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cpu_vision_emitter_and_packers_are_well_formed() {
        let em = emit_cpu_vision_library(TargetArch::CpuAvx2);
        assert_eq!(em.entry_symbol, "laminar_cpu_vision_run_graph");
        assert!(em.source.contains("_mm256_dpbusd_epi32"));
        assert!(em.source.contains("vfmaq_n_f32"));
        assert!(em.source.contains("laminar_cpu_vision_isa_flags"));
        assert!(em.source.contains("laminar_cpu_vision_topology"));
        assert!(em.source.contains("laminar_cpu_vision_memcpy"));

        let w_f32: Vec<f32> = (0..12 * 6 * 9).map(|i| i as f32 * 0.01).collect();
        let pf = pack_weights_oihw_to_cpu_f32_oc8(&w_f32, 12, 6, 3).expect("pack f32");
        assert_eq!(pf.len(), 2 * 9 * 6 * 8);

        let w_i8: Vec<i8> = (0..24 * 16 * 9).map(|i| ((i % 13) as i8) - 6).collect();
        let pi = pack_weights_oihw_to_cpu_vnni_oc16_ic4(&w_i8, 24, 16, 3).expect("pack vnni");
        assert_eq!(pi.len(), 2 * 9 * 4 * 64);
    }
}
