//! Analytical GPU/CPU roofline, wave-quantization, occupancy, and launch-latency cost model
//! plus automatic schedule search ([`auto_schedule`]) over [`crate::dsl::TuneSpace`].
//!
//! Models physical execution across NVIDIA Blackwell (`sm_120a`), NVIDIA Ada (`sm_89`),
//! Apple Silicon Metal (`metal-m5-max`), Vulkan cooperative-matrix GPUs, and host CPU SIMD
//! using [`TargetSpec`] hardware parameters and [`KernelProgram`] schedules.

use std::{
    collections::BTreeMap,
    fmt::{self, Write as _},
};

use serde::{Deserialize, Serialize};

use crate::{
    dsl::{
        KernelBody, KernelProgram, LoadPolicy, MmaInst, PdlTrigger, QuantEncoding, ReduceScope,
        TargetArch, TileSchedule, TuneValue, schedule_context_for,
    },
    target::{CpuSimdKind, TargetSpec},
};

/// Default KV-cache context length assumed when analytically scoring attention decode kernels
/// without an explicit runtime context length.
pub const DEFAULT_ANALYTICAL_KV_LEN: usize = 4096;

/// Default prompt length assumed when analytically scoring attention prefill kernels.
pub const DEFAULT_ANALYTICAL_PREFILL_SEQ: usize = 512;

/// Maximum number of `TuneSpace` points enumerated by [`auto_schedule`].
pub const MAX_AUTO_SCHEDULE_POINTS: usize = 4096;

/// Dominant performance bottleneck identified by the analytical cost model.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum KernelBottleneck {
    /// Dominated by device/unified memory bandwidth (DRAM / HBM / GDDR / LPDDR).
    MemoryBound,
    /// Dominated by arithmetic / Tensor Core / SIMD throughput.
    ComputeBound,
    /// Dominated by kernel dispatch, synchronization, or barrier latency.
    LatencyLaunchBound,
    /// Underutilized SMs/GPU cores or severe tail-wave quantization.
    WaveStarved,
}

impl KernelBottleneck {
    /// Short lowercase identifier for tables and JSON output.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::MemoryBound => "memory-bound",
            Self::ComputeBound => "compute-bound",
            Self::LatencyLaunchBound => "latency-launch-bound",
            Self::WaveStarved => "wave-starved",
        }
    }
}

impl fmt::Display for KernelBottleneck {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.label())
    }
}

/// Optional runtime shape context passed to [`estimate_kernel_cost_with_context`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct CostContext {
    /// Active decode batch size (`1` for single-stream decode).
    pub batch: usize,
    /// Active KV-cache context length for attention decode kernels.
    pub kv_len: usize,
    /// Active sequence length for prefill kernels.
    pub prefill_seq_len: usize,
    /// Whether Metal concurrent command encoder (`MTLDispatchTypeConcurrent`) is active.
    pub metal_concurrent_encoder: bool,
}

impl Default for CostContext {
    fn default() -> Self {
        Self {
            batch: 1,
            kv_len: DEFAULT_ANALYTICAL_KV_LEN,
            prefill_seq_len: DEFAULT_ANALYTICAL_PREFILL_SEQ,
            metal_concurrent_encoder: false,
        }
    }
}

/// Wave-quantization and occupancy summary computed for a launch grid on a [`TargetSpec`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct WaveMetrics {
    /// Total CTAs / threadgroups / workgroups launched (`grid_x * grid_y * grid_z`).
    pub grid_ctas: u32,
    /// Estimated resident blocks per SM / GPU core / CU.
    pub blocks_per_sm: u32,
    /// Total simultaneous resident CTA capacity (`sm_count * blocks_per_sm`).
    pub capacity_ctas: u32,
    /// Number of completely full resident waves (`grid_ctas / capacity_ctas`).
    pub full_waves: u32,
    /// Trailing CTAs executing in the final partial wave (`grid_ctas % capacity_ctas`).
    pub tail_ctas: u32,
    /// Total waves required (`ceil(grid_ctas / capacity_ctas)`).
    pub total_waves: u32,
    /// Fraction of resident wave slots utilized: `grid_ctas / (ceil(grid_ctas / capacity_ctas) * capacity_ctas)`.
    pub wave_efficiency: f64,
    /// Percentage of physical SMs / GPU cores active during execution (`min(grid_ctas, sm_count) / sm_count * 100`).
    pub active_sm_pct: f64,
    /// SM-level wave efficiency (`grid_ctas / (ceil(grid_ctas / sm_count) * sm_count)`).
    pub sm_wave_efficiency: f64,
}

/// Complete analytical performance estimate for a [`KernelProgram`] on a [`TargetSpec`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CostEstimate {
    /// Launch grid dimensions `[x, y, z]`.
    pub grid_dims: [u32; 3],
    /// Total launched CTAs / threadgroups (`grid_dims[0] * grid_dims[1] * grid_dims[2]`).
    pub grid_ctas: u32,
    /// Threads per CTA / threadgroup.
    pub block_threads: u32,
    /// Estimated shared / threadgroup memory per block in bytes.
    pub smem_bytes: usize,
    /// Estimated 32-bit registers consumed per thread.
    pub est_regs_per_thread: u32,
    /// Estimated resident blocks per SM / GPU core.
    pub blocks_per_sm: u32,
    /// Total concurrent CTA capacity across the device (`sm_count * blocks_per_sm`).
    pub capacity_ctas: u32,
    /// Complete resident waves (`grid_ctas / capacity_ctas`).
    pub full_waves: u32,
    /// Residual CTAs in the tail wave (`grid_ctas % capacity_ctas`).
    pub tail_ctas: u32,
    /// Wave utilization `grid_ctas / (ceil(grid_ctas / capacity_ctas) * capacity_ctas)`.
    pub wave_efficiency: f64,
    /// Percentage of physical SMs/cores active (`min(grid_ctas, sm_count) / sm_count * 100`).
    pub active_sm_pct: f64,
    /// Estimated global memory bytes read.
    pub bytes_read: u64,
    /// Estimated global memory bytes written.
    pub bytes_written: u64,
    /// Estimated floating-point / matrix operations performed.
    pub flops: u64,
    /// Effective achieved memory bandwidth model input in GB/s.
    pub eff_bw_gbs: f64,
    /// Effective compute throughput model input in TFLOP/s.
    pub eff_tflops: f64,
    /// Roofline memory time component in microseconds.
    pub t_mem_us: f64,
    /// Roofline compute time component in microseconds.
    pub t_compute_us: f64,
    /// Kernel launch + barrier synchronization overhead in microseconds.
    pub t_overhead_us: f64,
    /// Total predicted kernel latency (`t_overhead_us + max(t_mem_us, t_compute_us)`) in microseconds.
    pub predicted_us: f64,
    /// Predicted end-to-end effective memory bandwidth (`(bytes_read + bytes_written) / (predicted_us * 1e3)`) in GB/s.
    pub predicted_bw_gbs: f64,
    /// Predicted bandwidth utilization as a percentage of `target.hbm_bw_gbs`.
    pub predicted_bw_util_pct: f64,
    /// Dominant hardware bottleneck.
    pub bottleneck: KernelBottleneck,
    /// Actionable human-readable diagnostics (wave cliffs, SMEM limits, PDL savings, vectorization).
    pub diagnostics: Vec<String>,
}

/// One ranked candidate schedule produced by [`auto_schedule`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RankedSchedule {
    /// 1-based rank (`1` = fastest predicted latency).
    pub rank: usize,
    /// Parameter assignments applied on top of the kernel's adapted schedule.
    pub params: BTreeMap<String, TuneValue>,
    /// Speedup relative to the kernel's adapted default schedule (`default_us / predicted_us`).
    pub speedup_vs_default: f64,
    /// Full analytical cost breakdown for this candidate.
    pub estimate: CostEstimate,
}

/// Full output of [`auto_schedule`] for one [`KernelProgram`] on a [`TargetSpec`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AutoScheduleReport {
    /// Logical kernel name.
    pub kernel_name: String,
    /// Emitted entry-point symbol name.
    pub entry_symbol: String,
    /// Operator kind (`quant_gemv`, `attention_decode`, etc.).
    pub op_kind: String,
    /// Target hardware preset ID (`rtx5090`, `rtx4090`, `metal-m5-max`, etc.).
    pub target_id: String,
    /// Target lowering architecture.
    pub target_arch: TargetArch,
    /// `true` if candidates came from the kernel's declared `tune { ... }` space; `false` if generated.
    pub used_declared_tune_space: bool,
    /// Total valid candidate schedules analytically evaluated.
    pub evaluated_points: usize,
    /// Analytical cost estimate for the kernel's adapted default schedule.
    pub default_estimate: CostEstimate,
    /// Speedup of the #1 ranked schedule over `default_estimate`.
    pub best_speedup_vs_default: f64,
    /// Ranked top-K schedule candidates (ascending `predicted_us`).
    pub candidates: Vec<RankedSchedule>,
    /// High-level actionable optimization diagnostics for the kernel on this target.
    pub diagnostics: Vec<String>,
}

impl AutoScheduleReport {
    /// Formats a concise, human-readable analytical report suitable for CLI stdout.
    #[must_use]
    pub fn format_summary(&self) -> String {
        let mut out = String::new();
        let space_src = if self.used_declared_tune_space {
            "declared tune { ... }"
        } else {
            "auto-generated variations"
        };
        let _ = writeln!(
            out,
            "kernel {} (op={}, entry={}) @ {} [{}]",
            self.kernel_name, self.op_kind, self.entry_symbol, self.target_id, self.target_arch
        );
        let def = &self.default_estimate;
        let _ = writeln!(
            out,
            "  default : {:.2} us | {:.1} GB/s ({:.1}% BW) | grid={} ({}x{}x{}) | blk/SM={} | wave_eff={:.1}% (active_sm={:.1}%) | {}",
            def.predicted_us,
            def.predicted_bw_gbs,
            def.predicted_bw_util_pct,
            def.grid_ctas,
            def.grid_dims[0],
            def.grid_dims[1],
            def.grid_dims[2],
            def.blocks_per_sm,
            def.wave_efficiency * 100.0,
            def.active_sm_pct,
            def.bottleneck,
        );
        let _ = writeln!(
            out,
            "  search  : {} valid point(s) ({space_src}), best speedup {:.2}x",
            self.evaluated_points, self.best_speedup_vs_default
        );
        if !self.candidates.is_empty() {
            let _ = writeln!(
                out,
                "  {:>4}  {:>8}  {:>7}  {:>8}  {:>6}  {:>6}  {:>6}  {:>5}  {:<20}  params",
                "rank",
                "pred_us",
                "speedup",
                "bw_GB/s",
                "bw%",
                "wave%",
                "sm%",
                "ctas",
                "bottleneck"
            );
            for cand in &self.candidates {
                let e = &cand.estimate;
                let params_str = format_param_map(&cand.params);
                let _ = writeln!(
                    out,
                    "  {:>4}  {:>8.2}  {:>6.2}x  {:>8.1}  {:>5.1}%  {:>5.1}%  {:>5.1}%  {:>5}  {:<20}  {}",
                    cand.rank,
                    e.predicted_us,
                    cand.speedup_vs_default,
                    e.predicted_bw_gbs,
                    e.predicted_bw_util_pct,
                    e.wave_efficiency * 100.0,
                    e.active_sm_pct,
                    e.grid_ctas,
                    e.bottleneck.label(),
                    params_str
                );
            }
        }
        if !self.diagnostics.is_empty() {
            let _ = writeln!(out, "  diagnostics:");
            for diag in &self.diagnostics {
                let _ = writeln!(out, "    - {diag}");
            }
        }
        out
    }
}

/// Computes launch + barrier overhead in microseconds for a target and dispatch mode.
///
/// Reflects measured dispatch/barrier latencies:
/// - CUDA `sm_120a` with PDL enabled: `~0.40 us` (overlap hides grid drain & launch)
/// - CUDA without PDL (`sm_89` or PDL disabled): `~1.80 us`
/// - Apple Metal serial compute command encoder: `~2.20 us`
/// - Apple Metal concurrent compute command encoder: `~0.60 us`
/// - Vulkan compute dispatch + memory barrier: `~2.50 us`
/// - Host CPU SIMD dispatch: `~0.75 us`
#[must_use]
pub fn launch_overhead_us(
    target: &TargetSpec,
    pdl_enabled: bool,
    metal_concurrent_encoder: bool,
) -> (f64, f64) {
    match target.arch {
        TargetArch::CudaSm120a | TargetArch::CudaSm121a | TargetArch::CudaSm90a => {
            if pdl_enabled && target.pdl_overlap {
                (0.25, 0.15)
            } else {
                (1.10, 0.70)
            }
        }
        TargetArch::CudaSm89 | TargetArch::CudaSm86 | TargetArch::CudaSm80 => (1.15, 0.65),
        TargetArch::CudaSm75 => (1.35, 0.80),
        TargetArch::Metal => {
            if metal_concurrent_encoder {
                (0.35, 0.25)
            } else {
                (1.10, 1.10)
            }
        }
        TargetArch::RocmGfx1201 => (0.85, 0.55),
        TargetArch::VulkanCoopMat
        | TargetArch::LevelZero
        | TargetArch::WebGpu
        | TargetArch::WebGl2 => (1.50, 1.00),
        TargetArch::CpuAvx512 | TargetArch::CpuAvx2 | TargetArch::CpuNeon => (0.45, 0.30),
    }
}

/// Estimates architectural peak compute throughput in TFLOP/s for `target` under `mma`.
#[must_use]
pub fn peak_tflops_for(target: &TargetSpec, mma: MmaInst) -> f64 {
    let sm = f64::from(target.sm_count.max(1));
    match target.arch {
        TargetArch::CudaSm120a | TargetArch::CudaSm121a => match mma {
            MmaInst::CudaMxf4Nvf4Sm120 if target.native_fp4_mma => sm * 9.8,
            MmaInst::CudaMxf8Sm120 if target.native_fp8_mma => sm * 4.9,
            MmaInst::CudaM16n8k32Int8 | MmaInst::CudaM16n8k32Fp8F16Accum => sm * 4.93,
            MmaInst::CudaM16n8k16F16Accum => sm * 4.90,
            MmaInst::CudaM16n8k16Bf16 | MmaInst::CudaM16n8k16F16 => sm * 2.45,
            _ => sm * 0.62,
        },
        TargetArch::CudaSm90a => match mma {
            MmaInst::CudaWgmmaSm90
            | MmaInst::CudaM16n8k32Fp8F16Accum
            | MmaInst::CudaM16n8k32Int8 => sm * 15.0,
            MmaInst::CudaM16n8k16Bf16
            | MmaInst::CudaM16n8k16F16
            | MmaInst::CudaM16n8k16F16Accum => sm * 7.5,
            _ => sm * 0.51,
        },
        TargetArch::CudaSm89 => match mma {
            MmaInst::CudaM16n8k32Int8 | MmaInst::CudaM16n8k32Fp8F16Accum => sm * 5.16,
            MmaInst::CudaM16n8k16F16Accum => sm * 2.58,
            MmaInst::CudaM16n8k16Bf16 | MmaInst::CudaM16n8k16F16 => sm * 1.29,
            _ => sm * 0.64,
        },
        TargetArch::CudaSm80 => match mma {
            MmaInst::CudaM16n8k32Int8 => sm * 5.78,
            MmaInst::CudaM16n8k16Bf16
            | MmaInst::CudaM16n8k16F16
            | MmaInst::CudaM16n8k16F16Accum => sm * 2.89,
            _ => sm * 0.18,
        },
        TargetArch::CudaSm86 => match mma {
            MmaInst::CudaM16n8k32Int8 => sm * 3.46,
            MmaInst::CudaM16n8k16F16Accum => sm * 1.73,
            MmaInst::CudaM16n8k16Bf16 | MmaInst::CudaM16n8k16F16 => sm * 0.87,
            _ => sm * 0.43,
        },
        TargetArch::CudaSm75 => match mma {
            MmaInst::CudaM8n8k16Int8 => sm * 3.16,
            MmaInst::CudaM16n8k8F16Accum => sm * 1.58,
            MmaInst::CudaM16n8k8F16 => sm * 0.79,
            _ => sm * 0.20,
        },
        TargetArch::Metal => match mma {
            MmaInst::MetalSimdgroup8x8 => sm * 0.95,
            _ => sm * 0.48,
        },
        TargetArch::RocmGfx1201 => match mma {
            MmaInst::CudaM16n8k32Fp8F16Accum | MmaInst::CudaM16n8k32Int8 => sm * 3.28,
            _ => sm * 1.72,
        },
        TargetArch::VulkanCoopMat
        | TargetArch::LevelZero
        | TargetArch::WebGpu
        | TargetArch::WebGl2 => match mma {
            MmaInst::VulkanCoopMat16x16 => {
                if target.subgroup_size == 16 {
                    sm * 2.0
                } else {
                    sm * 1.3
                }
            }
            _ => sm * 0.62,
        },
        TargetArch::CpuAvx512 | TargetArch::CpuAvx2 | TargetArch::CpuNeon => {
            let per_core = match target.cpu_simd {
                CpuSimdKind::Avx512Bf16 => 0.18,
                CpuSimdKind::Avx512 => 0.12,
                CpuSimdKind::Neon => 0.09,
                CpuSimdKind::Avx2 => 0.08,
                CpuSimdKind::Scalar => 0.02,
            };
            let vnni_scale = if mma.is_cpu_vnni() { 3.5 } else { 1.0 };
            sm * per_core * vnni_scale
        }
    }
}

/// Computes wave-quantization metrics for `grid_ctas` given `target` and `blocks_per_sm`.
#[must_use]
pub fn compute_wave_metrics(
    grid_ctas: u32,
    target: &TargetSpec,
    blocks_per_sm: u32,
) -> WaveMetrics {
    let sm_count = target.sm_count.max(1);
    let bps = blocks_per_sm.max(1);
    let ctas = grid_ctas.max(1);
    let capacity_ctas = sm_count.saturating_mul(bps).max(1);
    let full_waves = ctas / capacity_ctas;
    let tail_ctas = ctas % capacity_ctas;
    let total_waves = ctas.div_ceil(capacity_ctas).max(1);
    let wave_efficiency =
        (f64::from(ctas) / (f64::from(total_waves) * f64::from(capacity_ctas))).clamp(0.0, 1.0);
    let active_sm_pct = (f64::from(ctas.min(sm_count)) / f64::from(sm_count)) * 100.0;
    let sm_waves = ctas.div_ceil(sm_count).max(1);
    let sm_wave_efficiency =
        (f64::from(ctas) / (f64::from(sm_waves) * f64::from(sm_count))).clamp(0.0, 1.0);

    WaveMetrics {
        grid_ctas: ctas,
        blocks_per_sm: bps,
        capacity_ctas,
        full_waves,
        tail_ctas,
        total_waves,
        wave_efficiency,
        active_sm_pct,
        sm_wave_efficiency,
    }
}

/// Estimates resident blocks per SM/core from thread count, SMEM footprint, register estimate,
/// and `min_blocks_per_sm` occupancy hint.
#[must_use]
pub fn estimate_blocks_per_sm(
    target: &TargetSpec,
    block_threads: u32,
    smem_bytes: usize,
    est_regs_per_thread: u32,
    min_blocks_hint: u32,
) -> u32 {
    if target.arch.is_cpu() {
        return 1;
    }
    let threads = block_threads.max(target.subgroup_size.max(1));
    let max_threads_per_sm: u32 = match target.arch {
        TargetArch::CudaSm90a | TargetArch::CudaSm80 => 2048,
        TargetArch::CudaSm120a
        | TargetArch::CudaSm121a
        | TargetArch::CudaSm89
        | TargetArch::CudaSm86 => 1536,
        TargetArch::CudaSm75
        | TargetArch::RocmGfx1201
        | TargetArch::Metal
        | TargetArch::VulkanCoopMat
        | TargetArch::LevelZero
        | TargetArch::WebGpu
        | TargetArch::WebGl2 => 1024,
        TargetArch::CpuAvx512 | TargetArch::CpuAvx2 | TargetArch::CpuNeon => 1,
    };
    let max_hw_blocks_per_sm: u32 = match target.arch {
        TargetArch::CudaSm90a | TargetArch::CudaSm80 => 32,
        TargetArch::CudaSm120a | TargetArch::CudaSm121a | TargetArch::CudaSm89 => 24,
        TargetArch::CudaSm86
        | TargetArch::CudaSm75
        | TargetArch::RocmGfx1201
        | TargetArch::Metal
        | TargetArch::VulkanCoopMat
        | TargetArch::LevelZero
        | TargetArch::WebGpu
        | TargetArch::WebGl2 => 16,
        TargetArch::CpuAvx512 | TargetArch::CpuAvx2 | TargetArch::CpuNeon => 1,
    };

    let by_threads = (max_threads_per_sm / threads).max(1);
    let by_smem = if smem_bytes == 0 || target.max_smem_per_block == 0 {
        max_hw_blocks_per_sm
    } else if smem_bytes > target.max_smem_per_block {
        0
    } else {
        // SM shared-memory pool is typically ~1x-1.28x max_smem_per_block on consumer GPUs.
        let pool = match target.arch {
            TargetArch::CudaSm90a => 228 * 1024,
            TargetArch::CudaSm80 => 164 * 1024,
            TargetArch::CudaSm120a
            | TargetArch::CudaSm121a
            | TargetArch::CudaSm89
            | TargetArch::CudaSm86 => 128 * 1024,
            TargetArch::CudaSm75 | TargetArch::Metal => 64 * 1024,
            _ => target.max_smem_per_block,
        };
        u32::try_from(pool / smem_bytes).unwrap_or(max_hw_blocks_per_sm)
    };

    // Quantize register allocation to warp/block granularity (256-register chunks on NVIDIA).
    let regs = est_regs_per_thread.max(16);
    let warp_regs = regs.saturating_mul(target.subgroup_size.max(1));
    let warps_per_block = threads.div_ceil(target.subgroup_size.max(1)).max(1);
    let block_regs = warp_regs.saturating_mul(warps_per_block).max(1);
    let by_regs = (target.reg_file_per_sm / block_regs).max(1);

    let hw_limit = by_threads
        .min(by_smem)
        .min(by_regs)
        .min(max_hw_blocks_per_sm);

    if hw_limit == 0 {
        return 0;
    }
    if min_blocks_hint > 0 {
        // `__launch_bounds__(threads, min_blocks)` forces compiler register allocation to hit
        // `min_blocks` when thread & SMEM ceilings permit.
        let feasible_cap = by_threads.min(by_smem).min(max_hw_blocks_per_sm);
        min_blocks_hint.min(feasible_cap).max(1)
    } else {
        hw_limit.max(1)
    }
}

/// Computes effective bandwidth utilization scaling from wave metrics, occupancy, L2 residency,
/// vectorization, and load policy.
#[must_use]
pub fn effective_bandwidth_gbs(
    target: &TargetSpec,
    waves: WaveMetrics,
    block_threads: u32,
    vec_bytes: u32,
    working_set_bytes: u64,
    load_policy: LoadPolicy,
    stages: u32,
) -> f64 {
    let base_bw = target.hbm_bw_gbs.max(1.0);
    if target.arch.is_cpu() {
        let simd_eff = target.cpu_simd.gemv_bw_efficiency();
        let active_frac = (waves.active_sm_pct / 100.0).clamp(0.05, 1.0);
        let l3_bonus = if working_set_bytes > 0
            && working_set_bytes < (target.cpu_l3_bytes as u64)
            && target.cpu_l3_bytes > 0
        {
            1.30
        } else {
            1.0
        };
        return base_bw * simd_eff * active_frac.powf(0.80) * l3_bonus;
    }

    let sm_count = f64::from(target.sm_count.max(1));
    let ctas = f64::from(waves.grid_ctas.max(1));
    let active_sm_frac = (waves.active_sm_pct / 100.0).clamp(0.01, 1.0);

    // Concurrent warps per active SM determine DRAM latency hiding (Little's Law).
    let warps_per_cta = f64::from(block_threads.div_ceil(target.subgroup_size.max(1)).max(1));
    let concurrent_ctas_per_sm = (ctas / sm_count).min(f64::from(waves.blocks_per_sm.max(1)));
    let active_warps_per_sm = (concurrent_ctas_per_sm * warps_per_cta).max(1.0);
    let latency_knee = match target.arch {
        TargetArch::Metal => 8.0,
        _ => 14.0,
    };
    let occ_latency_factor = 0.56 + 0.44 * (1.0 - (-active_warps_per_sm / latency_knee).exp());

    // Wave efficiency penalty:
    // - When grid_ctas < sm_count: directly bottlenecked by inactive SMs.
    // - When grid_ctas > capacity_ctas: tail wave leaves idle slots across the chip.
    // - When sm_count <= grid_ctas <= capacity_ctas: single-wave execution, check SM imbalance.
    let wave_factor = if waves.grid_ctas < target.sm_count {
        active_sm_frac.powf(0.88)
    } else if waves.grid_ctas > waves.capacity_ctas {
        // Blend capacity-level and SM-level wave efficiency to reflect asynchronous CTA retire.
        let blended = 0.65 * waves.wave_efficiency + 0.35 * waves.sm_wave_efficiency;
        0.22 + 0.78 * blended
    } else {
        0.30 + 0.70 * waves.sm_wave_efficiency
    };

    // Coalescing / vectorization efficiency from `vec_bytes`.
    let vec_factor = match vec_bytes {
        16..=64 => 1.00,
        8 => 0.91,
        4 => 0.80,
        _ => 0.65,
    };

    // Load policy & software pipeline bonus.
    let policy_factor = match load_policy {
        LoadPolicy::TmaBulk if target.tma => {
            if stages >= 2 {
                1.04
            } else {
                1.00
            }
        }
        LoadPolicy::CpAsync if target.cp_async => {
            if stages >= 2 {
                1.02
            } else {
                0.99
            }
        }
        LoadPolicy::EvictFirstL2 => 1.03,
        LoadPolicy::StreamingCs => 1.01,
        LoadPolicy::CachedCa | LoadPolicy::TmaBulk | LoadPolicy::CpAsync => 1.00,
    };

    // Smooth L2 cache residency bonus when working set fits in device L2.
    let l2_bonus = if target.l2_bytes > 0 && working_set_bytes > 0 {
        let ratio = (working_set_bytes as f64) / (target.l2_bytes as f64);
        if ratio < 0.50 {
            1.35
        } else if ratio < 1.0 {
            1.35 - 0.35 * ((ratio - 0.50) / 0.50)
        } else {
            1.0
        }
    } else {
        1.0
    };

    // Realistic peak achievable HBM/unified bandwidth fraction (~93% on NVIDIA, ~90% on Metal/Vulkan).
    let arch_bw_ceiling = match target.arch {
        TargetArch::CudaSm120a
        | TargetArch::CudaSm121a
        | TargetArch::CudaSm90a
        | TargetArch::CudaSm89
        | TargetArch::CudaSm86
        | TargetArch::CudaSm80 => 0.93,
        TargetArch::CudaSm75 | TargetArch::RocmGfx1201 | TargetArch::Metal => 0.90,
        TargetArch::VulkanCoopMat
        | TargetArch::LevelZero
        | TargetArch::WebGpu
        | TargetArch::WebGl2 => 0.86,
        TargetArch::CpuAvx512 | TargetArch::CpuAvx2 | TargetArch::CpuNeon => 0.88,
    };

    (base_bw
        * arch_bw_ceiling
        * wave_factor
        * occ_latency_factor
        * vec_factor
        * policy_factor
        * l2_bonus)
        .max(1.0)
}

/// Estimates bytes occupied by `elems` elements of a [`QuantEncoding`], including block scales.
#[must_use]
pub fn quant_encoding_bytes(enc: QuantEncoding, elems: usize) -> u64 {
    let payload = enc.payload_row_bytes(elems) as u64;
    let scales = match enc {
        QuantEncoding::Nvfp4 => (elems.div_ceil(16)) as u64,
        QuantEncoding::Mxfp8 => (elems.div_ceil(32)) as u64,
        QuantEncoding::Int4G32 => (elems.div_ceil(32) * 2) as u64,
        QuantEncoding::Int4G64 => (elems.div_ceil(64) * 4) as u64, // scale + bias FP16
        QuantEncoding::F64
        | QuantEncoding::F32
        | QuantEncoding::Bf16
        | QuantEncoding::F16
        | QuantEncoding::Fp8E4m3
        | QuantEncoding::Int8
        | QuantEncoding::U8
        | QuantEncoding::U16
        | QuantEncoding::I32
        | QuantEncoding::U32
        | QuantEncoding::I64
        | QuantEncoding::U64 => 0,
    };
    payload.saturating_add(scales)
}

struct BodyWorkload {
    grid_dims: [u32; 3],
    bytes_read: u64,
    bytes_written: u64,
    flops: u64,
    est_regs: u32,
    extra_reduce_us: f64,
}

#[expect(
    clippy::too_many_lines,
    reason = "Models grid geometry, byte traffic, FLOPs, and register pressure across all KernelBody variants."
)]
fn workload_for_body(
    body: &KernelBody,
    schedule: &TileSchedule,
    target: &TargetSpec,
    ctx: CostContext,
) -> BodyWorkload {
    let sub = target.subgroup_size.max(1) as usize;
    let warps = (schedule.block_threads as usize).div_ceil(sub).max(1);
    let rows_per_cta = (warps * (schedule.rows_per_warp as usize).max(1)).max(1);
    let split_k = (schedule.split_k as usize).max(1);
    let batch = ctx.batch.max(1);

    match body {
        KernelBody::QuantGemv {
            m,
            k,
            weight_enc,
            act_enc,
            out_enc,
            grouped_experts,
        } => {
            let experts = grouped_experts.unwrap_or(1).max(1);
            let gx = u32::try_from(m.div_ceil(rows_per_cta).max(1)).unwrap_or(u32::MAX);
            let gy = u32::try_from(experts * batch).unwrap_or(u32::MAX);
            let gz = u32::try_from(split_k).unwrap_or(u32::MAX);
            let w_bytes = quant_encoding_bytes(*weight_enc, m.saturating_mul(*k))
                .saturating_mul(experts as u64);
            let x_bytes =
                quant_encoding_bytes(*act_enc, *k).saturating_mul((experts * batch) as u64);
            let y_bytes = quant_encoding_bytes(*out_enc, *m)
                .saturating_mul((experts * batch * split_k) as u64);
            let flops = 2u64
                .saturating_mul(*m as u64)
                .saturating_mul(*k as u64)
                .saturating_mul((experts * batch) as u64);
            let est_regs = 36
                + schedule.rows_per_warp.min(8) * 6
                + schedule.unroll.min(8) * 2
                + if weight_enc.is_sub_byte() { 8 } else { 0 };
            let extra_reduce_us = if split_k > 1 {
                0.25 * f64::from(schedule.split_k.saturating_sub(1))
            } else {
                0.0
            };
            BodyWorkload {
                grid_dims: [gx, gy, gz],
                bytes_read: w_bytes.saturating_add(x_bytes),
                bytes_written: y_bytes,
                flops,
                est_regs,
                extra_reduce_us,
            }
        }
        KernelBody::TiledGemm {
            m,
            n,
            k,
            weight_enc,
            act_enc,
            out_enc,
            ..
        } => {
            let eff_m = m.saturating_mul(batch);
            let tm = (schedule.tile_m as usize).max(1);
            let tn = (schedule.tile_n as usize).max(1);
            let gx = u32::try_from(n.div_ceil(tn).max(1)).unwrap_or(u32::MAX);
            let gy = u32::try_from(eff_m.div_ceil(tm).max(1)).unwrap_or(u32::MAX);
            let gz = u32::try_from(split_k).unwrap_or(u32::MAX);
            let a_bytes = quant_encoding_bytes(*act_enc, eff_m.saturating_mul(*k));
            let b_bytes = quant_encoding_bytes(*weight_enc, n.saturating_mul(*k));
            let c_bytes = quant_encoding_bytes(*out_enc, eff_m.saturating_mul(*n))
                .saturating_mul(split_k as u64);
            let flops = 2u64
                .saturating_mul(eff_m as u64)
                .saturating_mul(*n as u64)
                .saturating_mul(*k as u64);
            let est_regs = if schedule.mma == MmaInst::None {
                56 + schedule.stages.min(4) * 8
            } else {
                72 + schedule.stages.min(4) * 10
            };
            let extra_reduce_us = if split_k > 1 {
                0.35 * f64::from(schedule.split_k.saturating_sub(1))
            } else {
                0.0
            };
            BodyWorkload {
                grid_dims: [gx, gy, gz],
                bytes_read: a_bytes.saturating_add(b_bytes),
                bytes_written: c_bytes,
                flops,
                est_regs,
                extra_reduce_us,
            }
        }
        KernelBody::RmsNorm {
            hidden,
            residual_add,
            ..
        } => {
            let gx = u32::try_from(batch).unwrap_or(u32::MAX);
            let read_mult = if *residual_add { 6u64 } else { 4u64 };
            let bytes_read = (*hidden as u64)
                .saturating_mul(read_mult)
                .saturating_mul(batch as u64);
            let bytes_written = (*hidden as u64)
                .saturating_mul(2)
                .saturating_mul(batch as u64);
            let flops = (*hidden as u64)
                .saturating_mul(6)
                .saturating_mul(batch as u64);
            BodyWorkload {
                grid_dims: [gx, 1, 1],
                bytes_read,
                bytes_written,
                flops,
                est_regs: 32,
                extra_reduce_us: 0.0,
            }
        }
        KernelBody::SwiGluFused {
            hidden,
            intermediate,
            weight_enc,
            act_enc,
            out_enc,
            grouped_experts,
        } => {
            let experts = grouped_experts.unwrap_or(1).max(1);
            let gx = u32::try_from(intermediate.div_ceil(rows_per_cta).max(1)).unwrap_or(u32::MAX);
            let gy = u32::try_from(experts * batch).unwrap_or(u32::MAX);
            let gz = u32::try_from(split_k).unwrap_or(u32::MAX);
            let w_bytes = quant_encoding_bytes(*weight_enc, intermediate.saturating_mul(*hidden))
                .saturating_mul(2)
                .saturating_mul(experts as u64);
            let x_bytes =
                quant_encoding_bytes(*act_enc, *hidden).saturating_mul((experts * batch) as u64);
            let y_bytes = quant_encoding_bytes(*out_enc, *intermediate)
                .saturating_mul((experts * batch * split_k) as u64);
            let flops = 4u64
                .saturating_mul(*intermediate as u64)
                .saturating_mul(*hidden as u64)
                .saturating_mul((experts * batch) as u64);
            let est_regs = 44 + schedule.rows_per_warp.min(8) * 6;
            let extra_reduce_us = if split_k > 1 {
                0.25 * f64::from(schedule.split_k.saturating_sub(1))
            } else {
                0.0
            };
            BodyWorkload {
                grid_dims: [gx, gy, gz],
                bytes_read: w_bytes.saturating_add(x_bytes),
                bytes_written: y_bytes,
                flops,
                est_regs,
                extra_reduce_us,
            }
        }
        KernelBody::MoeCombine {
            hidden,
            top_k,
            weight_enc,
            ..
        } => {
            let inter = (schedule.tile_k as usize * 8).max(512);
            let gx = u32::try_from(hidden.div_ceil(rows_per_cta).max(1)).unwrap_or(u32::MAX);
            let gy = u32::try_from(batch).unwrap_or(u32::MAX);
            let gz = u32::try_from(split_k).unwrap_or(u32::MAX);
            let w_bytes = quant_encoding_bytes(*weight_enc, hidden.saturating_mul(inter))
                .saturating_mul(*top_k as u64);
            let act_bytes = (*top_k as u64)
                .saturating_mul(inter as u64)
                .saturating_mul(2)
                .saturating_mul(batch as u64);
            let out_bytes = (*hidden as u64)
                .saturating_mul(2)
                .saturating_mul(batch as u64);
            let flops = 2u64
                .saturating_mul(*top_k as u64)
                .saturating_mul(*hidden as u64)
                .saturating_mul(inter as u64)
                .saturating_mul(batch as u64);
            BodyWorkload {
                grid_dims: [gx, gy, gz],
                bytes_read: w_bytes.saturating_add(act_bytes),
                bytes_written: out_bytes,
                flops,
                est_regs: 56,
                extra_reduce_us: if split_k > 1 { 0.3 } else { 0.0 },
            }
        }
        KernelBody::AttentionDecode {
            head_dim,
            num_q_heads,
            num_kv_heads,
            kv_enc,
            split_kv,
            sliding_window,
            sink_tokens,
            gqa_group_shared,
            output_gate,
            ..
        } => {
            let eff_kv_len =
                sliding_window.map_or(ctx.kv_len, |w| ctx.kv_len.min(w + *sink_tokens));
            let eff_splits = (*split_kv).max(split_k);
            let head_blocks = if *gqa_group_shared {
                (*num_kv_heads).max(1)
            } else {
                (*num_q_heads).max(1)
            };
            let gx = u32::try_from(head_blocks).unwrap_or(u32::MAX);
            let gy = u32::try_from(eff_splits).unwrap_or(u32::MAX);
            let gz = u32::try_from(batch).unwrap_or(u32::MAX);

            // When gqa_group_shared=true, each KV head's K/V cache is read once for all G query heads.
            // Otherwise, G query heads issue separate reads (partially absorbed by L2 cache).
            let gqa_ratio = (*num_q_heads / (*num_kv_heads).max(1)).max(1);
            let kv_reload_mult = if *gqa_group_shared {
                1.0
            } else {
                1.0 + 0.35 * ((gqa_ratio.saturating_sub(1)) as f64)
            };
            let base_kv_bytes = 2u64
                .saturating_mul(*num_kv_heads as u64)
                .saturating_mul(eff_kv_len as u64)
                .saturating_mul(quant_encoding_bytes(*kv_enc, *head_dim))
                .saturating_mul(batch as u64);
            #[expect(
                clippy::cast_sign_loss,
                reason = "base_kv_bytes and kv_reload_mult are non-negative"
            )]
            let kv_bytes_read = ((base_kv_bytes as f64) * kv_reload_mult).round() as u64;
            let q_mult = if *output_gate { 4u64 } else { 2u64 };
            let q_bytes = (*num_q_heads as u64)
                .saturating_mul(*head_dim as u64)
                .saturating_mul(q_mult)
                .saturating_mul(batch as u64);
            let out_bytes = (*num_q_heads as u64)
                .saturating_mul(*head_dim as u64)
                .saturating_mul(if eff_splits > 1 { 4 } else { 2 })
                .saturating_mul((eff_splits * batch) as u64);
            let flops = 4u64
                .saturating_mul(*num_q_heads as u64)
                .saturating_mul(eff_kv_len as u64)
                .saturating_mul(*head_dim as u64)
                .saturating_mul(batch as u64);
            let est_regs = 48 + if *gqa_group_shared { 16 } else { 0 };
            // Stage-2 split-KV reduction kernel dispatch overhead when split_kv > 1.
            let extra_reduce_us = if eff_splits > 1 {
                let (l, b) =
                    launch_overhead_us(target, schedule.pdl.enabled, ctx.metal_concurrent_encoder);
                0.6 * (l + b) + 0.04 * (eff_splits as f64)
            } else {
                0.0
            };
            BodyWorkload {
                grid_dims: [gx, gy, gz],
                bytes_read: kv_bytes_read.saturating_add(q_bytes),
                bytes_written: out_bytes,
                flops,
                est_regs,
                extra_reduce_us,
            }
        }
        KernelBody::AttentionSplitReduce {
            head_dim,
            num_q_heads,
            split_kv,
            out_enc,
            ..
        } => {
            let gx = u32::try_from((*num_q_heads).max(1)).unwrap_or(u32::MAX);
            let gy = u32::try_from(batch).unwrap_or(u32::MAX);
            let bytes_read = (*num_q_heads as u64)
                .saturating_mul(*split_kv as u64)
                .saturating_mul((*head_dim as u64) * 4 + 4)
                .saturating_mul(batch as u64);
            let bytes_written = (*num_q_heads as u64)
                .saturating_mul(quant_encoding_bytes(*out_enc, *head_dim))
                .saturating_mul(batch as u64);
            let flops = (*num_q_heads as u64)
                .saturating_mul(*split_kv as u64)
                .saturating_mul(*head_dim as u64)
                .saturating_mul(4)
                .saturating_mul(batch as u64);
            BodyWorkload {
                grid_dims: [gx, gy, 1],
                bytes_read,
                bytes_written,
                flops,
                est_regs: 32,
                extra_reduce_us: 0.0,
            }
        }
        KernelBody::AttentionPrefill {
            head_dim,
            num_q_heads,
            num_kv_heads,
            sliding_window,
            causal,
            ..
        } => {
            let seq = ctx.prefill_seq_len.max(1);
            let tm = (schedule.tile_m as usize).max(1);
            let gx = u32::try_from(seq.div_ceil(tm).max(1)).unwrap_or(u32::MAX);
            let gy = u32::try_from((*num_q_heads).max(1)).unwrap_or(u32::MAX);
            let gz = u32::try_from(batch).unwrap_or(u32::MAX);
            let eff_kv = sliding_window.map_or(seq, |w| seq.min(w));
            let raw_flops = 4u64
                .saturating_mul(*num_q_heads as u64)
                .saturating_mul(seq as u64)
                .saturating_mul(eff_kv as u64)
                .saturating_mul(*head_dim as u64)
                .saturating_mul(batch as u64);
            let flops = if *causal { raw_flops / 2 } else { raw_flops };
            let bytes_read = ((*num_q_heads + 2 * *num_kv_heads) as u64)
                .saturating_mul(seq as u64)
                .saturating_mul(*head_dim as u64)
                .saturating_mul(2)
                .saturating_mul(batch as u64);
            let bytes_written = (*num_q_heads as u64)
                .saturating_mul(seq as u64)
                .saturating_mul(*head_dim as u64)
                .saturating_mul(2)
                .saturating_mul(batch as u64);
            BodyWorkload {
                grid_dims: [gx, gy, gz],
                bytes_read,
                bytes_written,
                flops,
                est_regs: 64,
                extra_reduce_us: 0.0,
            }
        }
        KernelBody::MlaDecode {
            kv_lora_rank,
            qk_rope_head_dim,
            v_head_dim,
            num_q_heads,
            kv_enc,
            split_kv,
        } => {
            let eff_splits = (*split_kv).max(split_k);
            let gx = u32::try_from((*num_q_heads).max(1)).unwrap_or(u32::MAX);
            let gy = u32::try_from(eff_splits).unwrap_or(u32::MAX);
            let gz = u32::try_from(batch).unwrap_or(u32::MAX);
            let latent_dim = kv_lora_rank.saturating_add(*qk_rope_head_dim);
            let kv_bytes = (ctx.kv_len as u64)
                .saturating_mul(quant_encoding_bytes(*kv_enc, latent_dim))
                .saturating_mul(batch as u64);
            let q_bytes = (*num_q_heads as u64)
                .saturating_mul(latent_dim as u64)
                .saturating_mul(2)
                .saturating_mul(batch as u64);
            let out_bytes = (*num_q_heads as u64)
                .saturating_mul(*v_head_dim as u64)
                .saturating_mul(if eff_splits > 1 { 4 } else { 2 })
                .saturating_mul((eff_splits * batch) as u64);
            let flops = 2u64
                .saturating_mul(*num_q_heads as u64)
                .saturating_mul(ctx.kv_len as u64)
                .saturating_mul((latent_dim + *v_head_dim) as u64)
                .saturating_mul(batch as u64);
            BodyWorkload {
                grid_dims: [gx, gy, gz],
                bytes_read: kv_bytes.saturating_add(q_bytes),
                bytes_written: out_bytes,
                flops,
                est_regs: 64,
                extra_reduce_us: if eff_splits > 1 { 0.8 } else { 0.0 },
            }
        }
        KernelBody::RecurrentGdnStep {
            head_dim,
            num_heads,
            state_enc,
            ..
        } => {
            let gx = u32::try_from((*num_heads).max(1)).unwrap_or(u32::MAX);
            let gy = u32::try_from(split_k).unwrap_or(u32::MAX);
            let gz = u32::try_from(batch).unwrap_or(u32::MAX);
            let state_bytes = (*num_heads as u64)
                .saturating_mul(quant_encoding_bytes(
                    *state_enc,
                    head_dim.saturating_mul(*head_dim),
                ))
                .saturating_mul(batch as u64);
            let vec_io = (*num_heads as u64)
                .saturating_mul(*head_dim as u64)
                .saturating_mul(8)
                .saturating_mul(batch as u64);
            let flops = 4u64
                .saturating_mul(*num_heads as u64)
                .saturating_mul(*head_dim as u64)
                .saturating_mul(*head_dim as u64)
                .saturating_mul(batch as u64);
            BodyWorkload {
                grid_dims: [gx, gy, gz],
                bytes_read: state_bytes.saturating_add(vec_io),
                bytes_written: state_bytes.saturating_add(vec_io / 4),
                flops,
                est_regs: 52,
                extra_reduce_us: 0.0,
            }
        }
        KernelBody::CausalConv1dStep {
            channels,
            kernel_size,
            act_enc,
            ..
        } => {
            let gx = u32::try_from(
                channels
                    .div_ceil((schedule.block_threads as usize).max(1))
                    .max(1),
            )
            .unwrap_or(u32::MAX);
            let gy = u32::try_from(batch).unwrap_or(u32::MAX);
            let state_bytes = quant_encoding_bytes(*act_enc, channels.saturating_mul(*kernel_size))
                .saturating_mul(batch as u64);
            let w_bytes = (*channels as u64)
                .saturating_mul(*kernel_size as u64)
                .saturating_mul(2);
            let flops = 2u64
                .saturating_mul(*channels as u64)
                .saturating_mul(*kernel_size as u64)
                .saturating_mul(batch as u64);
            BodyWorkload {
                grid_dims: [gx, gy, 1],
                bytes_read: state_bytes.saturating_add(w_bytes),
                bytes_written: state_bytes,
                flops,
                est_regs: 28,
                extra_reduce_us: 0.0,
            }
        }
        KernelBody::RecurrentSsmStep {
            num_heads,
            head_dim,
            d_state,
            state_enc,
        } => {
            let gx = u32::try_from((*num_heads).max(1)).unwrap_or(u32::MAX);
            let gy = u32::try_from(split_k).unwrap_or(u32::MAX);
            let gz = u32::try_from(batch).unwrap_or(u32::MAX);
            let state_bytes = (*num_heads as u64)
                .saturating_mul(quant_encoding_bytes(
                    *state_enc,
                    head_dim.saturating_mul(*d_state),
                ))
                .saturating_mul(batch as u64);
            let vec_bytes = (*num_heads as u64)
                .saturating_mul((*head_dim + 2 * *d_state) as u64)
                .saturating_mul(2)
                .saturating_mul(batch as u64);
            let flops = 4u64
                .saturating_mul(*num_heads as u64)
                .saturating_mul(*head_dim as u64)
                .saturating_mul(*d_state as u64)
                .saturating_mul(batch as u64);
            BodyWorkload {
                grid_dims: [gx, gy, gz],
                bytes_read: state_bytes.saturating_add(vec_bytes),
                bytes_written: state_bytes.saturating_add(
                    (*num_heads as u64)
                        .saturating_mul(*head_dim as u64)
                        .saturating_mul(2)
                        .saturating_mul(batch as u64),
                ),
                flops,
                est_regs: 48,
                extra_reduce_us: 0.0,
            }
        }
        KernelBody::RopeQkNormKvWrite {
            head_dim,
            num_q_heads,
            num_kv_heads,
            kv_enc,
            ..
        } => {
            let total_heads = num_q_heads.saturating_add(*num_kv_heads).max(1);
            let gx = u32::try_from(total_heads).unwrap_or(u32::MAX);
            let gy = u32::try_from(batch).unwrap_or(u32::MAX);
            let bytes_read = ((*num_q_heads + 2 * *num_kv_heads) as u64)
                .saturating_mul(*head_dim as u64)
                .saturating_mul(2)
                .saturating_mul(batch as u64);
            let bytes_written = (*num_q_heads as u64)
                .saturating_mul(*head_dim as u64)
                .saturating_mul(2)
                .saturating_add(
                    2u64.saturating_mul(*num_kv_heads as u64)
                        .saturating_mul(quant_encoding_bytes(*kv_enc, *head_dim)),
                )
                .saturating_mul(batch as u64);
            let flops = (total_heads as u64)
                .saturating_mul(*head_dim as u64)
                .saturating_mul(8)
                .saturating_mul(batch as u64);
            BodyWorkload {
                grid_dims: [gx, gy, 1],
                bytes_read,
                bytes_written,
                flops,
                est_regs: 36,
                extra_reduce_us: 0.0,
            }
        }
        KernelBody::CrossEntropyLoss {
            vocab_size,
            act_enc,
            backward,
        } => {
            let rows = batch.max(1);
            let gx = u32::try_from(rows).unwrap_or(u32::MAX);
            let row_bytes = quant_encoding_bytes(*act_enc, *vocab_size);
            let bytes_read = row_bytes.saturating_mul(rows as u64);
            let bytes_written = if *backward {
                row_bytes.saturating_mul(rows as u64)
            } else {
                (rows as u64).saturating_mul(4)
            };
            let flops = (*vocab_size as u64)
                .saturating_mul(rows as u64)
                .saturating_mul(if *backward { 8 } else { 5 });
            BodyWorkload {
                grid_dims: [gx, 1, 1],
                bytes_read,
                bytes_written,
                flops,
                est_regs: 32,
                extra_reduce_us: 0.0,
            }
        }
        KernelBody::RmsNormBwd {
            hidden, act_enc, ..
        } => {
            let rows = batch.max(1);
            let gx = u32::try_from(rows).unwrap_or(u32::MAX);
            let row_bytes = quant_encoding_bytes(*act_enc, *hidden);
            let bytes_read = row_bytes.saturating_mul(rows as u64).saturating_mul(2) + row_bytes;
            let bytes_written = row_bytes.saturating_mul(rows as u64) + (*hidden as u64) * 4;
            let flops = (*hidden as u64)
                .saturating_mul(rows as u64)
                .saturating_mul(8);
            BodyWorkload {
                grid_dims: [gx, 1, 1],
                bytes_read,
                bytes_written,
                flops,
                est_regs: 32,
                extra_reduce_us: 0.0,
            }
        }
        KernelBody::SiluMulBwd { hidden, act_enc } => {
            let elems = hidden.saturating_mul(batch.max(1));
            let blocks = elems.div_ceil((schedule.block_threads.max(1)) as usize);
            let gx = u32::try_from(blocks.max(1)).unwrap_or(u32::MAX);
            let buf_bytes = quant_encoding_bytes(*act_enc, elems);
            BodyWorkload {
                grid_dims: [gx, 1, 1],
                bytes_read: buf_bytes.saturating_mul(3),
                bytes_written: buf_bytes.saturating_mul(2),
                flops: (elems as u64).saturating_mul(10),
                est_regs: 24,
                extra_reduce_us: 0.0,
            }
        }
        KernelBody::RopeBwd {
            head_dim,
            num_q_heads,
            num_kv_heads,
            act_enc,
            ..
        } => {
            let total_heads = num_q_heads.saturating_add(*num_kv_heads).max(1);
            let gx = u32::try_from(total_heads).unwrap_or(u32::MAX);
            let gy = u32::try_from(batch.max(1)).unwrap_or(u32::MAX);
            let total_bytes = quant_encoding_bytes(*act_enc, total_heads * *head_dim)
                .saturating_mul(batch.max(1) as u64);
            BodyWorkload {
                grid_dims: [gx, gy, 1],
                bytes_read: total_bytes,
                bytes_written: total_bytes,
                flops: (total_heads as u64)
                    .saturating_mul(*head_dim as u64)
                    .saturating_mul(6)
                    .saturating_mul(batch.max(1) as u64),
                est_regs: 28,
                extra_reduce_us: 0.0,
            }
        }
        KernelBody::AttentionBwd {
            head_dim,
            num_q_heads,
            num_kv_heads,
            act_enc,
            ..
        } => {
            let seq = ctx.prefill_seq_len.max(1);
            let gx = u32::try_from(seq.div_ceil(16).max(1)).unwrap_or(u32::MAX);
            let gy = u32::try_from((*num_q_heads).max(1)).unwrap_or(u32::MAX);
            let q_bytes = quant_encoding_bytes(*act_enc, seq * *num_q_heads * *head_dim);
            let kv_bytes = quant_encoding_bytes(*act_enc, seq * *num_kv_heads * *head_dim);
            BodyWorkload {
                grid_dims: [gx, gy, 1],
                bytes_read: q_bytes.saturating_mul(3) + kv_bytes.saturating_mul(2),
                bytes_written: q_bytes + kv_bytes.saturating_mul(2),
                flops: 5u64
                    .saturating_mul(*num_q_heads as u64)
                    .saturating_mul(seq as u64)
                    .saturating_mul(seq as u64)
                    .saturating_mul(*head_dim as u64),
                est_regs: 64,
                extra_reduce_us: 0.0,
            }
        }
        KernelBody::AdamWStep {
            num_elems,
            param_enc,
            state_enc,
            ..
        } => {
            let blocks = num_elems.div_ceil((schedule.block_threads.max(1)) as usize);
            let gx = u32::try_from(blocks.max(1)).unwrap_or(u32::MAX);
            let p_bytes = quant_encoding_bytes(*param_enc, *num_elems);
            let s_bytes = quant_encoding_bytes(*state_enc, *num_elems);
            BodyWorkload {
                grid_dims: [gx, 1, 1],
                bytes_read: p_bytes.saturating_mul(2) + s_bytes.saturating_mul(2),
                bytes_written: p_bytes + s_bytes.saturating_mul(2),
                flops: (*num_elems as u64).saturating_mul(16),
                est_regs: 28,
                extra_reduce_us: 0.0,
            }
        }
        KernelBody::FusedElementwise {
            num_inputs,
            steps,
            output_steps,
            act_enc,
        } => {
            let elems = ctx
                .batch
                .max(1)
                .saturating_mul(ctx.prefill_seq_len.max(1))
                .saturating_mul(1024);
            let blocks = elems.div_ceil((schedule.block_threads.max(1)) as usize);
            let gx = u32::try_from(blocks.max(1)).unwrap_or(u32::MAX);
            let b = quant_encoding_bytes(*act_enc, elems);
            BodyWorkload {
                grid_dims: [gx, 1, 1],
                bytes_read: b.saturating_mul((*num_inputs).max(1) as u64),
                bytes_written: b.saturating_mul(output_steps.len().max(1) as u64),
                flops: (elems as u64).saturating_mul(steps.len().max(1) as u64 * 2),
                est_regs: 24,
                extra_reduce_us: 0.0,
            }
        }
        KernelBody::EmbedLookup {
            hidden,
            weight_enc,
            out_enc,
            ..
        } => {
            let rows = ctx.batch.max(1).saturating_mul(ctx.prefill_seq_len.max(1));
            let elems = rows.saturating_mul(*hidden);
            BodyWorkload {
                grid_dims: [u32::try_from(rows.max(1)).unwrap_or(u32::MAX), 1, 1],
                bytes_read: quant_encoding_bytes(*weight_enc, elems) + (rows as u64 * 4),
                bytes_written: quant_encoding_bytes(*out_enc, elems),
                flops: elems as u64,
                est_regs: 16,
                extra_reduce_us: 0.0,
            }
        }
        KernelBody::EmbedBwd {
            hidden, act_enc, ..
        } => {
            let rows = ctx.batch.max(1).saturating_mul(ctx.prefill_seq_len.max(1));
            let elems = rows.saturating_mul(*hidden);
            BodyWorkload {
                grid_dims: [u32::try_from(rows.max(1)).unwrap_or(u32::MAX), 1, 1],
                bytes_read: quant_encoding_bytes(*act_enc, elems) + (rows as u64 * 4),
                bytes_written: (elems as u64) * 4,
                flops: elems as u64,
                est_regs: 20,
                extra_reduce_us: 0.0,
            }
        }
        KernelBody::GradClipNorm {
            num_elems, act_enc, ..
        } => {
            let blocks = num_elems.div_ceil((schedule.block_threads.max(1)) as usize);
            let gx = u32::try_from(blocks.max(1)).unwrap_or(u32::MAX);
            let b = quant_encoding_bytes(*act_enc, *num_elems);
            BodyWorkload {
                grid_dims: [gx, 1, 1],
                bytes_read: b.saturating_mul(2),
                bytes_written: b,
                flops: (*num_elems as u64).saturating_mul(3),
                est_regs: 20,
                extra_reduce_us: 0.0,
            }
        }
        KernelBody::LayerNorm {
            hidden, act_enc, ..
        }
        | KernelBody::LayerNormBwd {
            hidden, act_enc, ..
        } => {
            let rows = ctx.batch.max(1).saturating_mul(ctx.prefill_seq_len.max(1));
            let elems = rows.saturating_mul(*hidden);
            let b = quant_encoding_bytes(*act_enc, elems);
            BodyWorkload {
                grid_dims: [u32::try_from(rows.max(1)).unwrap_or(u32::MAX), 1, 1],
                bytes_read: b.saturating_mul(2),
                bytes_written: b,
                flops: (elems as u64).saturating_mul(8),
                est_regs: 32,
                extra_reduce_us: 0.0,
            }
        }
        KernelBody::Softmax { cols, act_enc, .. } => {
            let rows = ctx.batch.max(1).saturating_mul(ctx.prefill_seq_len.max(1));
            let elems = rows.saturating_mul(*cols);
            let b = quant_encoding_bytes(*act_enc, elems);
            BodyWorkload {
                grid_dims: [u32::try_from(rows.max(1)).unwrap_or(u32::MAX), 1, 1],
                bytes_read: b,
                bytes_written: b,
                flops: (elems as u64).saturating_mul(5),
                est_regs: 28,
                extra_reduce_us: 0.0,
            }
        }
        KernelBody::QuantizeMxfp8 { cols, act_enc } => {
            let rows = ctx.batch.max(1).saturating_mul(ctx.prefill_seq_len.max(1));
            let elems = rows.saturating_mul(*cols);
            let blocks32 = elems.div_ceil(32);
            let warps = (schedule.block_threads as usize / 32).max(1);
            let grid_x = blocks32.div_ceil(warps).max(1);
            BodyWorkload {
                grid_dims: [u32::try_from(grid_x).unwrap_or(u32::MAX), 1, 1],
                bytes_read: quant_encoding_bytes(*act_enc, elems),
                bytes_written: (elems + blocks32) as u64,
                flops: (elems as u64).saturating_mul(4),
                est_regs: 20,
                extra_reduce_us: 0.0,
            }
        }
        KernelBody::HyperConnectionsMix {
            hidden,
            streams,
            is_down,
            act_enc,
            ..
        } => {
            let rows = ctx.batch.max(1);
            let stream_bytes = quant_encoding_bytes(*act_enc, rows * (*streams) * (*hidden));
            let branch_bytes = quant_encoding_bytes(*act_enc, rows * (*hidden));
            let grid_x = if *is_down {
                (*hidden / 4)
                    .div_ceil(schedule.block_threads as usize)
                    .max(1)
            } else {
                rows
            };
            BodyWorkload {
                grid_dims: [
                    u32::try_from(grid_x).unwrap_or(u32::MAX),
                    if *is_down { rows as u32 } else { 1 },
                    1,
                ],
                bytes_read: stream_bytes + branch_bytes,
                bytes_written: if *is_down { stream_bytes } else { branch_bytes },
                flops: (rows * (*streams) * (*hidden) * 2) as u64,
                est_regs: 28,
                extra_reduce_us: 0.0,
            }
        }
        KernelBody::PleGatherAdd { hidden, act_enc } => {
            let rows = ctx.batch.max(1);
            let row_bytes = quant_encoding_bytes(*act_enc, rows * (*hidden));
            let grid_x = (*hidden).div_ceil(schedule.block_threads as usize).max(1);
            BodyWorkload {
                grid_dims: [grid_x as u32, rows as u32, 1],
                bytes_read: row_bytes * 2,
                bytes_written: row_bytes,
                flops: (rows * (*hidden) * 2) as u64,
                est_regs: 16,
                extra_reduce_us: 0.0,
            }
        }
        KernelBody::MoeRouter {
            num_experts, top_k, ..
        } => {
            let rows = ctx.batch.max(1);
            BodyWorkload {
                grid_dims: [rows as u32, 1, 1],
                bytes_read: ((rows * (*num_experts) + (*num_experts)) * 4) as u64,
                bytes_written: (rows * (*top_k) * 8) as u64,
                flops: (rows * (*num_experts) * 8) as u64,
                est_regs: 32,
                extra_reduce_us: 0.0,
            }
        }
        KernelBody::ArgmaxPartials { .. } => {
            let rows = ctx.batch.max(1);
            BodyWorkload {
                grid_dims: [rows as u32, 1, 1],
                bytes_read: (rows * 256 * 8) as u64,
                bytes_written: (rows * 4) as u64,
                flops: (rows * 256) as u64,
                est_regs: 24,
                extra_reduce_us: 0.0,
            }
        }
        KernelBody::H256QuantB256f { cols, act_enc } => {
            let rows = ctx.batch.max(1);
            let hblks = (rows * (*cols)).div_ceil(256);
            let warps = (schedule.block_threads as usize / 32).max(1);
            let grid_x = hblks.div_ceil(warps).max(1);
            BodyWorkload {
                grid_dims: [grid_x as u32, 1, 1],
                bytes_read: quant_encoding_bytes(*act_enc, rows * (*cols)),
                bytes_written: (rows * (*cols) + hblks * 4) as u64,
                flops: (rows * (*cols) * 10) as u64,
                est_regs: 32,
                extra_reduce_us: 0.0,
            }
        }
        KernelBody::Hint4XlGemm {
            m, n, k, out_enc, ..
        } => {
            let tile_m = usize::try_from(schedule.tile_m).unwrap_or(128).max(1);
            let tile_n = usize::try_from(schedule.tile_n).unwrap_or(64).max(1);
            let grid_x = (*n).div_ceil(tile_n).max(1);
            let grid_y = (*m).div_ceil(tile_m).max(1);
            let w_bytes = ((*n) * ((*k) / 2 + (*k) / 16) + (*n) * 4) as u64;
            let a_bytes = ((*m) * (*k) + (*m) * ((*k) / 256) * 4) as u64;
            BodyWorkload {
                grid_dims: [grid_x as u32, grid_y as u32, 1],
                bytes_read: a_bytes + w_bytes,
                bytes_written: quant_encoding_bytes(*out_enc, (*m) * (*n)),
                flops: (2u64)
                    .saturating_mul(*m as u64)
                    .saturating_mul(*n as u64)
                    .saturating_mul(*k as u64),
                est_regs: 64,
                extra_reduce_us: 0.0,
            }
        }
        KernelBody::Hint4XlMoe {
            hidden,
            intermediate,
            top_k,
            is_down,
            out_enc,
        } => {
            let warps = (schedule.block_threads as usize / 32).max(1);
            let rps = (schedule.rows_per_warp as usize).max(1);
            if *is_down {
                let grid_x = (*hidden).div_ceil(warps * rps).max(1);
                let w_bytes =
                    ((*top_k) * (*hidden) * ((*intermediate) / 2 + (*intermediate) / 16)) as u64;
                BodyWorkload {
                    grid_dims: [grid_x as u32, 1, 1],
                    bytes_read: w_bytes + ((*top_k) * (*intermediate)) as u64,
                    bytes_written: quant_encoding_bytes(*out_enc, *hidden),
                    flops: (2u64)
                        .saturating_mul(*top_k as u64)
                        .saturating_mul(*hidden as u64)
                        .saturating_mul(*intermediate as u64),
                    est_regs: 48,
                    extra_reduce_us: 0.0,
                }
            } else {
                let grid_x = (*intermediate).div_ceil(warps * rps).max(1);
                let w_bytes =
                    ((*top_k) * 2 * (*intermediate) * ((*hidden) / 2 + (*hidden) / 16)) as u64;
                BodyWorkload {
                    grid_dims: [grid_x as u32, *top_k as u32, 1],
                    bytes_read: w_bytes + (*hidden) as u64,
                    bytes_written: quant_encoding_bytes(*out_enc, (*top_k) * (*intermediate)),
                    flops: (4u64)
                        .saturating_mul(*top_k as u64)
                        .saturating_mul(*hidden as u64)
                        .saturating_mul(*intermediate as u64),
                    est_regs: 56,
                    extra_reduce_us: 0.0,
                }
            }
        }
        KernelBody::ScalarKernel(s) => {
            let grid = s.default_grid(schedule.block_threads.max(32));
            let ctas = u64::from(grid[0].max(1))
                .saturating_mul(u64::from(grid[1].max(1)))
                .saturating_mul(u64::from(grid[2].max(1)));
            let width = s
                .static_width()
                .unwrap_or(schedule.tile_k.max(256) as usize) as u64;
            let mut bytes_read = 0u64;
            let mut bytes_written = 0u64;
            for p in &s.params {
                if let crate::dsl::TileParam::Buffer {
                    encoding,
                    read_only,
                    ..
                } = p
                {
                    let elem_bytes = (encoding.payload_bits() as u64).div_ceil(8);
                    let row_bytes = width.saturating_mul(elem_bytes);
                    if *read_only {
                        bytes_read = bytes_read.saturating_add(row_bytes);
                    } else {
                        bytes_written = bytes_written.saturating_add(row_bytes);
                    }
                }
            }
            let total_r =
                ctas.saturating_mul(bytes_read.max(u64::from(schedule.block_threads) * 8));
            let total_w =
                ctas.saturating_mul(bytes_written.max(u64::from(schedule.block_threads) * 4));
            BodyWorkload {
                grid_dims: grid,
                bytes_read: total_r,
                bytes_written: total_w,
                flops: ctas.saturating_mul(width).saturating_mul(6),
                est_regs: schedule.occupancy.max_registers.unwrap_or(32),
                extra_reduce_us: if s.has_reduction() { 0.4 } else { 0.0 },
            }
        }
        KernelBody::BlockKernel(bk) => {
            let grid = bk.launch.default_grid;
            let ctas = u64::from(grid[0].max(1))
                .saturating_mul(u64::from(grid[1].max(1)))
                .saturating_mul(u64::from(grid[2].max(1)));
            let threads = u64::from(bk.launch.block_dim[0].max(32));
            let mut bytes_read = 0u64;
            let mut bytes_written = 0u64;
            for arg in bk.abi.buffers() {
                let elem_bytes = (arg.encoding.payload_bits() as u64).div_ceil(8);
                let slice = threads.saturating_mul(elem_bytes);
                if arg.read_only {
                    bytes_read = bytes_read.saturating_add(slice);
                } else {
                    bytes_written = bytes_written.saturating_add(slice);
                }
            }
            BodyWorkload {
                grid_dims: grid,
                bytes_read: ctas.saturating_mul(bytes_read.max(threads * 8)),
                bytes_written: ctas.saturating_mul(bytes_written.max(threads * 4)),
                flops: ctas.saturating_mul(threads).saturating_mul(8),
                est_regs: schedule.occupancy.max_registers.unwrap_or(40),
                extra_reduce_us: if bk.shared_allocs.is_empty() {
                    0.0
                } else {
                    0.4
                },
            }
        }
        KernelBody::Contract(c) => {
            #[expect(
                clippy::cast_sign_loss,
                reason = "estimate_bytes() and estimate_flops() are clamped to >= 64.0."
            )]
            let total_bytes = c.estimate_bytes().max(64.0) as u64;
            #[expect(
                clippy::cast_sign_loss,
                reason = "estimate_flops() is clamped to >= 64.0."
            )]
            let flops = c.estimate_flops().max(64.0) as u64;
            let grid = c.default_grid(schedule);
            BodyWorkload {
                grid_dims: grid,
                bytes_read: total_bytes,
                bytes_written: (total_bytes / 16).max(64),
                flops,
                est_regs: schedule.occupancy.max_registers.unwrap_or(48),
                extra_reduce_us: 0.2,
            }
        }
        KernelBody::TiledGemmDesc(g) => {
            let bm = schedule.tile_m.max(16);
            let bn = schedule.tile_n.max(16);
            let gx = (g.n as u32).div_ceil(bn).max(1);
            let gy = (g.m as u32).div_ceil(bm).max(1);
            let a_bytes = (g.m as u64).saturating_mul(g.act_enc.payload_row_bytes(g.k) as u64);
            let b_bytes = (g.n as u64).saturating_mul(g.weight_enc.payload_row_bytes(g.k) as u64);
            let c_bytes = (g.m as u64).saturating_mul(g.out_enc.payload_row_bytes(g.n) as u64);
            let flops = (g.m as u64)
                .saturating_mul(g.n as u64)
                .saturating_mul(g.k as u64)
                .saturating_mul(2);
            BodyWorkload {
                grid_dims: [gx, gy, 1],
                bytes_read: a_bytes.saturating_add(b_bytes).max(64),
                bytes_written: c_bytes.max(64),
                flops: flops.max(64),
                est_regs: schedule.occupancy.max_registers.unwrap_or(96),
                extra_reduce_us: 0.0,
            }
        }
        KernelBody::Scan(s) => {
            let ch = s.nominal_channels.max(1) as u64;
            let rows = s.nominal_rows.max(1) as u64;
            let elem_bytes = (s.primary_encoding().payload_bits() / 8).max(1) as u64;
            let gx = (s.nominal_channels as u32)
                .div_ceil(schedule.block_threads.max(32))
                .max(1);
            let bytes_read = rows
                .saturating_mul(ch)
                .saturating_mul(elem_bytes)
                .saturating_add(
                    ch.saturating_mul((s.kernel_size + s.state_len()) as u64)
                        .saturating_mul(elem_bytes),
                );
            let bytes_written = rows
                .saturating_mul(ch)
                .saturating_mul(elem_bytes)
                .saturating_add(
                    ch.saturating_mul(s.state_len() as u64)
                        .saturating_mul(elem_bytes),
                );
            let flops = rows
                .saturating_mul(ch)
                .saturating_mul((s.kernel_size.max(1) * 2 + 4) as u64);
            BodyWorkload {
                grid_dims: [gx, 1, 1],
                bytes_read: bytes_read.max(64),
                bytes_written: bytes_written.max(64),
                flops: flops.max(64),
                est_regs: schedule.occupancy.max_registers.unwrap_or(32),
                extra_reduce_us: 0.0,
            }
        }
        KernelBody::AttentionDesc(a) => {
            let kv_len = ctx.kv_len.max(1) as u64;
            let d = a.head_dim as u64;
            let qh = a.num_q_heads as u64;
            let kvh = a.num_kv_heads as u64;
            let splits = a.num_splits.max(1) as u64;
            let kv_bytes = kvh
                .saturating_mul(kv_len)
                .saturating_mul(a.kv_enc.payload_row_bytes(a.head_dim) as u64)
                .saturating_mul(2);
            let q_bytes = qh.saturating_mul(d).saturating_mul(2);
            let flops = qh
                .saturating_mul(kv_len)
                .saturating_mul(d)
                .saturating_mul(4);
            BodyWorkload {
                grid_dims: [kvh as u32, 1, splits as u32],
                bytes_read: kv_bytes.saturating_add(q_bytes).max(64),
                bytes_written: q_bytes.max(64),
                flops: flops.max(64),
                est_regs: schedule.occupancy.max_registers.unwrap_or(96),
                extra_reduce_us: 0.0,
            }
        }
        KernelBody::DflashDesc(_d) => {
            let b = ctx.batch.max(1) as u64;
            let bytes = b.saturating_mul(65_536).max(64);
            BodyWorkload {
                grid_dims: [b as u32, 1, 1],
                bytes_read: bytes,
                bytes_written: (bytes / 4).max(64),
                flops: bytes.saturating_mul(2),
                est_regs: schedule.occupancy.max_registers.unwrap_or(48),
                extra_reduce_us: 0.0,
            }
        }
        KernelBody::UtilityDesc(_u) => {
            let b = ctx.batch.max(1) as u64;
            let bytes = b.saturating_mul(16_384).max(64);
            BodyWorkload {
                grid_dims: [b as u32, 1, 1],
                bytes_read: bytes,
                bytes_written: (bytes / 2).max(64),
                flops: bytes,
                est_regs: schedule.occupancy.max_registers.unwrap_or(32),
                extra_reduce_us: 0.0,
            }
        }
        KernelBody::MoeDesc(m) => {
            let b = ctx.batch.max(1) as u64;
            let k = m.top_k.max(1) as u64;
            let h = m.hidden_dim as u64;
            let inter = m.intermediate_dim as u64;
            let enc_bits = m.weight_enc.to_quant_encoding().payload_bits() as u64;
            let bytes_read = b
                .saturating_mul(k)
                .saturating_mul(h)
                .saturating_mul(inter)
                .saturating_mul(enc_bits)
                / 8;
            let bytes_written = b.saturating_mul(k).saturating_mul(inter).saturating_mul(2);
            let flops = b
                .saturating_mul(k)
                .saturating_mul(h)
                .saturating_mul(inter)
                .saturating_mul(2);
            BodyWorkload {
                grid_dims: [
                    u32::try_from(m.intermediate_dim.div_ceil(4))
                        .unwrap_or(1)
                        .max(1),
                    k as u32,
                    b as u32,
                ],
                bytes_read: bytes_read.max(64),
                bytes_written: bytes_written.max(64),
                flops: flops.max(64),
                est_regs: schedule.occupancy.max_registers.unwrap_or(48),
                extra_reduce_us: 0.0,
            }
        }
        KernelBody::Custom(custom) => {
            let gx = custom.grid_expr[0].max(1);
            let gy = custom.grid_expr[1].max(1);
            let gz = custom.grid_expr[2].max(1);
            let ctas = u64::from(gx)
                .saturating_mul(u64::from(gy))
                .saturating_mul(u64::from(gz));
            let est_bytes_per_cta =
                (custom.smem_bytes as u64).max(u64::from(schedule.block_threads) * 64);
            let bytes_read = ctas.saturating_mul(est_bytes_per_cta);
            let bytes_written = ctas.saturating_mul(u64::from(schedule.block_threads) * 8);
            BodyWorkload {
                grid_dims: [gx, gy, gz],
                bytes_read,
                bytes_written,
                flops: bytes_read.saturating_mul(2),
                est_regs: schedule.occupancy.max_registers.unwrap_or(56),
                extra_reduce_us: 0.0,
            }
        }
    }
}

/// Estimates kernel execution physics and latency for `program` on `target` using default context.
#[must_use]
pub fn estimate_kernel_cost(program: &KernelProgram, target: &TargetSpec) -> CostEstimate {
    estimate_kernel_cost_with_context(program, target, CostContext::default())
}

/// Estimates kernel execution physics and latency for `program` on `target` with explicit [`CostContext`].
#[must_use]
#[expect(
    clippy::too_many_lines,
    reason = "Combines grid occupancy, wave quantization, roofline, register-pressure penalty, and diagnostics."
)]
pub fn estimate_kernel_cost_with_context(
    program: &KernelProgram,
    target: &TargetSpec,
    ctx: CostContext,
) -> CostEstimate {
    let sched = &program.schedule;
    let smem_bytes = sched.estimate_smem_bytes(&program.body);
    let wl = workload_for_body(&program.body, sched, target, ctx);
    let grid_ctas = wl.grid_dims[0]
        .saturating_mul(wl.grid_dims[1])
        .saturating_mul(wl.grid_dims[2])
        .max(1);

    let est_regs = sched
        .occupancy
        .max_registers
        .map_or(wl.est_regs, |cap| wl.est_regs.min(cap));
    let raw_bps = estimate_blocks_per_sm(
        target,
        sched.block_threads,
        smem_bytes,
        est_regs,
        sched.occupancy.min_blocks_per_sm,
    );
    let blocks_per_sm = raw_bps.max(1);
    let waves = compute_wave_metrics(grid_ctas, target, blocks_per_sm);

    // Register pressure penalty when `min_blocks_per_sm` forces fewer registers/thread than the
    // kernel naturally needs (models reduced ILP / near-spill pressure on real ptxas/Metal).
    let reg_pressure_factor = if !target.arch.is_cpu() && sched.occupancy.min_blocks_per_sm > 0 {
        let total_threads = sched.block_threads.saturating_mul(blocks_per_sm).max(1);
        let regs_available = target.reg_file_per_sm / total_threads;
        if regs_available < wl.est_regs {
            let deficit = (f64::from(wl.est_regs - regs_available)) / f64::from(wl.est_regs.max(1));
            (1.0 - 0.35 * deficit).clamp(0.55, 1.0)
        } else {
            1.0
        }
    } else {
        1.0
    };

    let total_bytes = wl.bytes_read.saturating_add(wl.bytes_written);
    let eff_bw_gbs = effective_bandwidth_gbs(
        target,
        waves,
        sched.block_threads,
        sched.vec_bytes,
        total_bytes,
        sched.load_policy,
        sched.stages,
    ) * reg_pressure_factor;

    let peak_tflops = peak_tflops_for(target, sched.mma);
    let compute_wave_scale = if waves.grid_ctas < target.sm_count {
        (waves.active_sm_pct / 100.0).clamp(0.01, 1.0)
    } else if waves.grid_ctas > waves.capacity_ctas {
        0.25 + 0.75 * waves.wave_efficiency
    } else {
        0.35 + 0.65 * waves.sm_wave_efficiency
    };
    let eff_tflops = (peak_tflops * 0.80 * compute_wave_scale * reg_pressure_factor).max(0.01);

    let t_mem_us = (total_bytes as f64) / (eff_bw_gbs * 1e3);
    let t_compute_us = (wl.flops as f64) / (eff_tflops * 1e6);

    let (launch_us, barrier_us) = launch_overhead_us(
        target,
        sched.pdl.enabled && target.pdl_overlap,
        ctx.metal_concurrent_encoder,
    );
    let pdl_preload_bonus = if sched.pdl.enabled
        && target.pdl_overlap
        && sched.pdl.wait_after_preload
        && sched.preload_stages > 0
    {
        0.08
    } else {
        0.0
    };
    let t_overhead_us = (launch_us + barrier_us - pdl_preload_bonus + wl.extra_reduce_us).max(0.10);
    let work_us = t_mem_us.max(t_compute_us);
    let predicted_us = t_overhead_us + work_us;
    let predicted_bw_gbs = if predicted_us > 0.0 {
        (total_bytes as f64) / (predicted_us * 1e3)
    } else {
        0.0
    };
    let predicted_bw_util_pct = (predicted_bw_gbs / target.hbm_bw_gbs.max(1.0)) * 100.0;

    let is_wave_starved = !target.arch.is_cpu()
        && ((waves.active_sm_pct < 50.0)
            || (waves.grid_ctas > waves.capacity_ctas && waves.wave_efficiency < 0.65));

    let bottleneck = if is_wave_starved && work_us >= t_overhead_us {
        KernelBottleneck::WaveStarved
    } else if t_overhead_us > work_us {
        KernelBottleneck::LatencyLaunchBound
    } else if t_compute_us > t_mem_us {
        KernelBottleneck::ComputeBound
    } else {
        KernelBottleneck::MemoryBound
    };

    let mut diagnostics = Vec::new();
    let unit_label = if target.arch == TargetArch::Metal {
        ("TGs", "cores")
    } else {
        ("CTAs", "SMs")
    };

    if raw_bps == 0 && !target.arch.is_cpu() {
        diagnostics.push(format!(
            "SMEM overflow: requires {smem_bytes} B > {} B limit on {}",
            target.max_smem_per_block, target.id
        ));
    }

    if !target.arch.is_cpu() && waves.active_sm_pct < 75.0 {
        let advice = wave_advice_for_body(&program.body, target);
        diagnostics.push(format!(
            "wave underutilization: {} {} on {} {} ({:.1}%) — {advice}",
            waves.grid_ctas, unit_label.0, target.sm_count, unit_label.1, waves.active_sm_pct
        ));
    } else if !target.arch.is_cpu()
        && waves.grid_ctas > waves.capacity_ctas
        && waves.wave_efficiency < 0.75
    {
        let advice = wave_advice_for_body(&program.body, target);
        diagnostics.push(format!(
            "tail-wave quantization: {} {} across {} {} ({} full waves + {} tail, wave_eff {:.1}%) — {advice}",
            waves.grid_ctas,
            unit_label.0,
            target.sm_count,
            unit_label.1,
            waves.full_waves,
            waves.tail_ctas,
            waves.wave_efficiency * 100.0
        ));
    }

    if t_overhead_us > work_us {
        diagnostics.push(format!(
            "launch-latency bound: overhead {t_overhead_us:.2} us exceeds work {work_us:.2} us — fuse with adjacent op or overlap dispatch"
        ));
    }
    if target.pdl_overlap && !sched.pdl.enabled {
        diagnostics.push(format!(
            "PDL disabled on PDL-capable target {} — enabling PDL saves ~1.40 us/dispatch",
            target.id
        ));
    }
    if !target.arch.is_cpu() && sched.vec_bytes < 16 {
        diagnostics.push(format!(
            "narrow vector loads ({}B < 16B) — use vec_bytes=16 for full memory coalescing",
            sched.vec_bytes
        ));
    }
    if reg_pressure_factor < 0.98 {
        diagnostics.push(format!(
            "high occupancy target (min_blocks={}) squeezes register budget below est {} regs/thread — risk of reduced ILP or spills",
            sched.occupancy.min_blocks_per_sm, wl.est_regs
        ));
    }
    if target.l2_bytes > 0 && total_bytes > 0 && total_bytes < target.l2_bytes as u64 {
        diagnostics.push(format!(
            "working set ({:.2} MiB) fits inside {} L2 cache ({} MiB)",
            (total_bytes as f64) / (1024.0 * 1024.0),
            target.id,
            target.l2_bytes / (1024 * 1024)
        ));
    }

    CostEstimate {
        grid_dims: wl.grid_dims,
        grid_ctas: waves.grid_ctas,
        block_threads: sched.block_threads,
        smem_bytes,
        est_regs_per_thread: est_regs,
        blocks_per_sm: waves.blocks_per_sm,
        capacity_ctas: waves.capacity_ctas,
        full_waves: waves.full_waves,
        tail_ctas: waves.tail_ctas,
        wave_efficiency: round4(waves.wave_efficiency),
        active_sm_pct: round1(waves.active_sm_pct),
        bytes_read: wl.bytes_read,
        bytes_written: wl.bytes_written,
        flops: wl.flops,
        eff_bw_gbs: round1(eff_bw_gbs),
        eff_tflops: round2(eff_tflops),
        t_mem_us: round3(t_mem_us),
        t_compute_us: round3(t_compute_us),
        t_overhead_us: round3(t_overhead_us),
        predicted_us: round3(predicted_us),
        predicted_bw_gbs: round1(predicted_bw_gbs),
        predicted_bw_util_pct: round1(predicted_bw_util_pct),
        bottleneck,
        diagnostics,
    }
}

fn wave_advice_for_body(body: &KernelBody, target: &TargetSpec) -> String {
    let sm = target.sm_count.max(1) as usize;
    match body {
        KernelBody::AttentionDecode {
            num_q_heads,
            num_kv_heads,
            gqa_group_shared,
            split_kv,
            ..
        } => {
            let heads = if *gqa_group_shared {
                (*num_kv_heads).max(1)
            } else {
                (*num_q_heads).max(1)
            };
            let target_splits = sm.div_ceil(heads).max(2).next_power_of_two().min(64);
            format!(
                "increase split_kv from {split_kv} to {target_splits} (or disable gqa_group_shared for small KV) to saturate {} {}",
                target.sm_count,
                if target.arch == TargetArch::Metal {
                    "cores"
                } else {
                    "SMs"
                }
            )
        }
        KernelBody::MlaDecode {
            num_q_heads,
            split_kv,
            ..
        } => {
            let target_splits = sm.div_ceil((*num_q_heads).max(1)).clamp(2, 32);
            format!("increase split_kv from {split_kv} to {target_splits}")
        }
        KernelBody::QuantGemv { .. } | KernelBody::SwiGluFused { .. } => {
            "increase split_k or reduce rows_per_warp / rows_per_tg".to_owned()
        }
        KernelBody::RecurrentGdnStep { num_heads, .. }
        | KernelBody::RecurrentSsmStep { num_heads, .. } => {
            let split = sm.div_ceil((*num_heads).max(1)).clamp(2, 8);
            format!("split head_dim across {split} tiles (split_k={split}) per head")
        }
        KernelBody::TiledGemm { .. } => {
            "reduce tile_m/tile_n or enable split_k to increase active CTAs".to_owned()
        }
        _ => "increase split_kv/split_k or reduce work per block".to_owned(),
    }
}

/// Applies a [`crate::dsl::TuneSpace`] parameter assignment onto a cloned [`KernelProgram`].
#[must_use]
#[expect(
    clippy::too_many_lines,
    reason = "Applies all supported TuneSpace parameter keys onto TileSchedule and KernelBody in one match."
)]
pub fn apply_tune_point(
    program: &KernelProgram,
    point: &BTreeMap<String, TuneValue>,
    target: &TargetSpec,
) -> KernelProgram {
    let mut cand = program.adapted_for(target.arch);
    for (key, val) in point {
        match key.as_str() {
            "threads" | "block_threads" => {
                if let Some(v) = val.as_int().and_then(|n| u32::try_from(n).ok())
                    && v >= 32
                {
                    cand.schedule.block_threads = v;
                }
            }
            "rows_per_warp" | "rows_per_tg" => {
                if let Some(v) = val.as_int().and_then(|n| u32::try_from(n).ok())
                    && v >= 1
                {
                    cand.schedule.rows_per_warp = v;
                }
            }
            "tile_m" => {
                if let Some(v) = val.as_int().and_then(|n| u32::try_from(n).ok())
                    && v >= 1
                {
                    cand.schedule.tile_m = v;
                }
            }
            "tile_n" => {
                if let Some(v) = val.as_int().and_then(|n| u32::try_from(n).ok())
                    && v >= 1
                {
                    cand.schedule.tile_n = v;
                }
            }
            "tile_k" => {
                if let Some(v) = val.as_int().and_then(|n| u32::try_from(n).ok())
                    && v >= 1
                {
                    cand.schedule.tile_k = v;
                }
            }
            "split_k" => {
                if let Some(v) = val.as_int().and_then(|n| u32::try_from(n).ok())
                    && v >= 1
                {
                    cand.schedule.split_k = v;
                }
            }
            "split_kv" => {
                if let Some(v) = val.as_int().and_then(|n| usize::try_from(n).ok())
                    && v >= 1
                {
                    match &mut cand.body {
                        KernelBody::AttentionDecode { split_kv, .. }
                        | KernelBody::AttentionSplitReduce { split_kv, .. }
                        | KernelBody::MlaDecode { split_kv, .. } => {
                            *split_kv = v;
                        }
                        _ => {
                            cand.schedule.split_k = u32::try_from(v).unwrap_or(u32::MAX);
                        }
                    }
                }
            }
            "vec_bytes" => {
                if let Some(v) = val.as_int().and_then(|n| u32::try_from(n).ok())
                    && v.is_power_of_two()
                {
                    cand.schedule.vec_bytes = v;
                }
            }
            "unroll" => {
                if let Some(v) = val.as_int().and_then(|n| u32::try_from(n).ok())
                    && v >= 1
                {
                    cand.schedule.unroll = v;
                }
            }
            "stages" => {
                if let Some(v) = val.as_int().and_then(|n| u32::try_from(n).ok())
                    && v >= 1
                {
                    cand.schedule.stages = v;
                    cand.schedule.preload_stages = cand.schedule.preload_stages.min(v);
                }
            }
            "preload" | "preload_stages" => {
                if let Some(v) = val.as_int().and_then(|n| u32::try_from(n).ok()) {
                    cand.schedule.preload_stages = v.min(cand.schedule.stages);
                }
            }
            "min_blocks" => {
                if let Some(v) = val.as_int().and_then(|n| u32::try_from(n).ok()) {
                    cand.schedule.occupancy.min_blocks_per_sm = v;
                }
            }
            "max_regs" => {
                if let Some(v) = val.as_int().and_then(|n| u32::try_from(n).ok()) {
                    cand.schedule.occupancy.max_registers = if v == 0 { None } else { Some(v) };
                } else if matches!(val.as_ident(), Some("none" | "auto")) {
                    cand.schedule.occupancy.max_registers = None;
                }
            }
            "use_pdl" | "pdl" | "pdl_enabled" => {
                if let Some(enabled) = val.as_bool() {
                    cand.schedule.pdl.enabled = enabled;
                    if enabled && cand.schedule.pdl.trigger == PdlTrigger::None {
                        cand.schedule.pdl.trigger = PdlTrigger::AfterStore;
                    } else if !enabled {
                        cand.schedule.pdl.wait_after_preload = false;
                        cand.schedule.pdl.trigger = PdlTrigger::None;
                    }
                }
            }
            "pdl_wait_after_preload" | "wait_after_preload" => {
                if let Some(wait_after) = val.as_bool() {
                    cand.schedule.pdl.wait_after_preload = wait_after;
                    if wait_after {
                        cand.schedule.pdl.enabled = true;
                        if cand.schedule.pdl.trigger == PdlTrigger::None {
                            cand.schedule.pdl.trigger = PdlTrigger::BeforeEpilogue;
                        }
                    }
                }
            }
            "pdl_trigger" => {
                if let Some(ident) = val.as_ident() {
                    match ident {
                        "none" => {
                            cand.schedule.pdl.trigger = PdlTrigger::None;
                        }
                        "early_stage_0" | "early0" => {
                            cand.schedule.pdl.enabled = true;
                            cand.schedule.pdl.trigger = PdlTrigger::EarlyStage(0);
                        }
                        "early_stage_1" | "early1" => {
                            cand.schedule.pdl.enabled = true;
                            cand.schedule.pdl.trigger = PdlTrigger::EarlyStage(1);
                        }
                        "before_epilogue" => {
                            cand.schedule.pdl.enabled = true;
                            cand.schedule.pdl.trigger = PdlTrigger::BeforeEpilogue;
                        }
                        "after_store" => {
                            cand.schedule.pdl.enabled = true;
                            cand.schedule.pdl.trigger = PdlTrigger::AfterStore;
                        }
                        _ => {}
                    }
                }
            }
            "load" | "load_policy" => {
                if let Some(ident) = val.as_ident() {
                    cand.schedule.load_policy = match ident {
                        "cached_ca" => LoadPolicy::CachedCa,
                        "streaming_cs" => LoadPolicy::StreamingCs,
                        "evict_first_l2" => LoadPolicy::EvictFirstL2,
                        "cp_async" => LoadPolicy::CpAsync,
                        "tma_bulk" => LoadPolicy::TmaBulk,
                        _ => cand.schedule.load_policy,
                    };
                }
            }
            "reduce" | "reduce_scope" => {
                if let Some(ident) = val.as_ident() {
                    cand.schedule.reduce_scope = match ident {
                        "warp" => ReduceScope::Warp,
                        "block" => ReduceScope::Block,
                        _ => cand.schedule.reduce_scope,
                    };
                }
            }
            _ => {}
        }
    }
    cand
}

#[expect(
    clippy::too_many_lines,
    reason = "Generates target-legal default schedule variation grids across all major KernelBody families."
)]
fn generate_default_points(
    program: &KernelProgram,
    target: &TargetSpec,
) -> Vec<BTreeMap<String, TuneValue>> {
    let sub = i64::from(target.subgroup_size.max(1));
    let thread_opts: Vec<i64> = [64_i64, 128, 256]
        .into_iter()
        .filter(|&t| t >= sub && t % sub == 0)
        .collect();
    let thread_opts = if thread_opts.is_empty() {
        vec![i64::from(program.schedule.block_threads)]
    } else {
        thread_opts
    };
    let min_blocks_opts: &[i64] = if target.arch.is_cpu() {
        &[1]
    } else {
        &[1, 2, 4, 6]
    };
    let pdl_opts: &[bool] = if target.pdl_overlap {
        &[false, true]
    } else {
        &[false]
    };

    let mut points = Vec::new();
    match &program.body {
        KernelBody::AttentionDecode { .. } | KernelBody::MlaDecode { .. } => {
            for &threads in &thread_opts {
                for &mb in &[1_i64, 2, 4] {
                    for &split_kv in &[1_i64, 2, 4, 8, 16, 32] {
                        for &pdl in pdl_opts {
                            let mut pt = BTreeMap::new();
                            pt.insert("threads".to_owned(), TuneValue::Int(threads));
                            pt.insert("min_blocks".to_owned(), TuneValue::Int(mb));
                            pt.insert("split_kv".to_owned(), TuneValue::Int(split_kv));
                            pt.insert("use_pdl".to_owned(), TuneValue::Bool(pdl));
                            points.push(pt);
                        }
                    }
                }
            }
        }
        KernelBody::QuantGemv { .. } | KernelBody::SwiGluFused { .. } => {
            for &threads in &thread_opts {
                for &rpw in &[1_i64, 2, 4] {
                    for &split_k in &[1_i64, 2, 4] {
                        for &mb in min_blocks_opts {
                            for &pdl in pdl_opts {
                                let mut pt = BTreeMap::new();
                                pt.insert("threads".to_owned(), TuneValue::Int(threads));
                                pt.insert("rows_per_warp".to_owned(), TuneValue::Int(rpw));
                                pt.insert("split_k".to_owned(), TuneValue::Int(split_k));
                                pt.insert("min_blocks".to_owned(), TuneValue::Int(mb));
                                pt.insert("use_pdl".to_owned(), TuneValue::Bool(pdl));
                                points.push(pt);
                            }
                        }
                    }
                }
            }
        }
        KernelBody::TiledGemm { .. } => {
            let mut loads = vec!["cached_ca"];
            if target.cp_async {
                loads.push("cp_async");
            }
            if target.tma {
                loads.push("tma_bulk");
            }
            for &stages in &[1_i64, 2, 3, 4] {
                for &mb in &[1_i64, 2, 4] {
                    for &load in &loads {
                        for &pdl in pdl_opts {
                            let mut pt = BTreeMap::new();
                            pt.insert("stages".to_owned(), TuneValue::Int(stages));
                            pt.insert("min_blocks".to_owned(), TuneValue::Int(mb));
                            pt.insert("load".to_owned(), TuneValue::Ident(load.to_owned()));
                            pt.insert("use_pdl".to_owned(), TuneValue::Bool(pdl));
                            points.push(pt);
                        }
                    }
                }
            }
        }
        KernelBody::RecurrentGdnStep { .. } | KernelBody::RecurrentSsmStep { .. } => {
            for &threads in &thread_opts {
                for &split_k in &[1_i64, 2, 4] {
                    for &mb in &[1_i64, 2, 4] {
                        for &pdl in pdl_opts {
                            let mut pt = BTreeMap::new();
                            pt.insert("threads".to_owned(), TuneValue::Int(threads));
                            pt.insert("split_k".to_owned(), TuneValue::Int(split_k));
                            pt.insert("min_blocks".to_owned(), TuneValue::Int(mb));
                            pt.insert("use_pdl".to_owned(), TuneValue::Bool(pdl));
                            points.push(pt);
                        }
                    }
                }
            }
        }
        KernelBody::ScalarKernel(_) | KernelBody::BlockKernel(_) => {
            let tile_threads: Vec<i64> = if target.arch == TargetArch::Metal {
                vec![64, 128, 256]
            } else {
                vec![128, 256, 512]
            };
            let tile_mb: &[i64] = if target.arch.is_cuda() {
                &[1, 2, 4]
            } else {
                &[1]
            };
            let tile_triggers: &[&str] = if target.pdl_overlap {
                &["before_epilogue", "after_store", "early_stage_0", "none"]
            } else {
                &["none"]
            };
            for &threads in &tile_threads {
                if threads < sub || threads % sub != 0 {
                    continue;
                }
                for &mb in tile_mb {
                    for &vb in &[8_i64, 16] {
                        for &trig in tile_triggers {
                            let use_pdl = trig != "none";
                            let mut pt = BTreeMap::new();
                            pt.insert("threads".to_owned(), TuneValue::Int(threads));
                            pt.insert("min_blocks".to_owned(), TuneValue::Int(mb));
                            pt.insert("vec_bytes".to_owned(), TuneValue::Int(vb));
                            pt.insert("use_pdl".to_owned(), TuneValue::Bool(use_pdl));
                            if use_pdl {
                                pt.insert(
                                    "pdl_trigger".to_owned(),
                                    TuneValue::Ident(trig.to_owned()),
                                );
                                pt.insert(
                                    "pdl_wait_after_preload".to_owned(),
                                    TuneValue::Bool(true),
                                );
                            }
                            points.push(pt);
                        }
                    }
                }
            }
        }
        KernelBody::TiledGemmDesc(_) => {
            if target.arch == TargetArch::Metal {
                for &threads in &[128_i64, 256] {
                    for &(tm, tn, tk) in &[(32_i64, 32_i64, 16_i64), (64, 64, 32)] {
                        let mut pt = BTreeMap::new();
                        pt.insert("threads".to_owned(), TuneValue::Int(threads));
                        pt.insert("tile_m".to_owned(), TuneValue::Int(tm));
                        pt.insert("tile_n".to_owned(), TuneValue::Int(tn));
                        pt.insert("tile_k".to_owned(), TuneValue::Int(tk));
                        points.push(pt);
                    }
                }
            } else {
                for &(threads, tm, tn, tk, stages) in &[
                    (128_i64, 64_i64, 64_i64, 32_i64, 2_i64),
                    (256, 64, 128, 32, 2),
                    (256, 128, 128, 32, 2),
                ] {
                    let mut pt = BTreeMap::new();
                    pt.insert("threads".to_owned(), TuneValue::Int(threads));
                    pt.insert("tile_m".to_owned(), TuneValue::Int(tm));
                    pt.insert("tile_n".to_owned(), TuneValue::Int(tn));
                    pt.insert("tile_k".to_owned(), TuneValue::Int(tk));
                    pt.insert("stages".to_owned(), TuneValue::Int(stages));
                    points.push(pt);
                }
            }
        }
        KernelBody::Scan(_) => {
            for &threads in &[128_i64, 256, 512] {
                let mut pt = BTreeMap::new();
                pt.insert("threads".to_owned(), TuneValue::Int(threads));
                points.push(pt);
            }
        }
        KernelBody::AttentionDesc(_)
        | KernelBody::DflashDesc(_)
        | KernelBody::UtilityDesc(_)
        | KernelBody::MoeDesc(_) => {
            for &threads in &[64_i64, 128, 256] {
                let mut pt = BTreeMap::new();
                pt.insert("threads".to_owned(), TuneValue::Int(threads));
                points.push(pt);
            }
        }
        KernelBody::Contract(spec) => {
            let rpw_opts: &[i64] = match spec.geometry {
                crate::dsl::ContractGeometry::DenseGemv { .. }
                | crate::dsl::ContractGeometry::GroupedMoeDownCombine { .. } => &[1, 2, 4],
                crate::dsl::ContractGeometry::GroupedMoeGateUp { .. }
                | crate::dsl::ContractGeometry::GroupedMoeAbsVqW1 { .. }
                | crate::dsl::ContractGeometry::GroupedMoeAbsVqW2Combine { .. }
                | crate::dsl::ContractGeometry::TiledGemm { .. }
                | crate::dsl::ContractGeometry::Conv2d { .. } => &[1],
            };
            if target.arch == TargetArch::Metal {
                for &threads in &[64_i64, 128, 256] {
                    for &rpw in rpw_opts {
                        let mut pt = BTreeMap::new();
                        pt.insert("threads".to_owned(), TuneValue::Int(threads));
                        pt.insert("rows_per_warp".to_owned(), TuneValue::Int(rpw));
                        points.push(pt);
                    }
                }
            } else {
                let loads: &[&str] = if target.arch.is_cuda() {
                    &["evict_first_l2", "streaming_cs", "cached_ca"]
                } else {
                    &["cached_ca"]
                };
                let preloads: &[i64] = &[0, 1, 2];
                let mb_opts: &[i64] = &[2, 4, 6];
                let pdl_modes: &[(&str, bool)] = if target.pdl_overlap {
                    &[
                        ("none", false),
                        ("early_stage_0", true),
                        ("before_epilogue", true),
                        ("after_store", true),
                    ]
                } else {
                    &[("none", false)]
                };
                for &threads in &thread_opts {
                    for &rpw in rpw_opts {
                        for &mb in mb_opts {
                            for &preload in preloads {
                                for &load in loads {
                                    for &(trig, wait_after) in pdl_modes {
                                        let use_pdl = trig != "none";
                                        let mut pt = BTreeMap::new();
                                        pt.insert("threads".to_owned(), TuneValue::Int(threads));
                                        pt.insert("rows_per_warp".to_owned(), TuneValue::Int(rpw));
                                        pt.insert("min_blocks".to_owned(), TuneValue::Int(mb));
                                        pt.insert("preload".to_owned(), TuneValue::Int(preload));
                                        pt.insert(
                                            "load".to_owned(),
                                            TuneValue::Ident(load.to_owned()),
                                        );
                                        pt.insert("use_pdl".to_owned(), TuneValue::Bool(use_pdl));
                                        if use_pdl {
                                            pt.insert(
                                                "pdl_trigger".to_owned(),
                                                TuneValue::Ident(trig.to_owned()),
                                            );
                                            pt.insert(
                                                "pdl_wait_after_preload".to_owned(),
                                                TuneValue::Bool(wait_after && preload > 0),
                                            );
                                        }
                                        points.push(pt);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        _ => {
            for &threads in &thread_opts {
                for &mb in min_blocks_opts {
                    for &pdl in pdl_opts {
                        let mut pt = BTreeMap::new();
                        pt.insert("threads".to_owned(), TuneValue::Int(threads));
                        pt.insert("min_blocks".to_owned(), TuneValue::Int(mb));
                        pt.insert("use_pdl".to_owned(), TuneValue::Bool(pdl));
                        points.push(pt);
                    }
                }
            }
        }
    }
    points
}

/// Enumerates legal schedule candidates in `program.tune_space` (or generates smart hardware-legal
/// schedule variations when `tune_space` is absent), scores every point analytically on `target`,
/// and returns the ranked top-K schedules plus actionable wave/occupancy/PDL diagnostics.
#[must_use]
pub fn auto_schedule(
    program: &KernelProgram,
    target: &TargetSpec,
    top_k: usize,
) -> AutoScheduleReport {
    auto_schedule_with_context(program, target, top_k, CostContext::default())
}

/// Like [`auto_schedule`], with explicit [`CostContext`] (`batch`, `kv_len`, `prefill_seq_len`, etc.).
#[must_use]
#[expect(
    clippy::too_many_lines,
    reason = "Enumerates, validates, scores, ranks, and diagnoses all candidate schedules in one pass."
)]
pub fn auto_schedule_with_context(
    program: &KernelProgram,
    target: &TargetSpec,
    top_k: usize,
    ctx: CostContext,
) -> AutoScheduleReport {
    let adapted_default = program.adapted_for(target.arch);
    let default_estimate = estimate_kernel_cost_with_context(&adapted_default, target, ctx);

    let (used_declared_tune_space, raw_points) = match &program.tune_space {
        Some(space) if !space.is_empty() => {
            let base_ctx = schedule_context_for(&adapted_default.schedule, &adapted_default.body);
            let pts = space.enumerate_valid_with_context(
                Some(&base_ctx),
                Some(target),
                MAX_AUTO_SCHEDULE_POINTS,
            );
            if pts.is_empty() {
                (false, generate_default_points(program, target))
            } else {
                (true, pts)
            }
        }
        _ => (false, generate_default_points(program, target)),
    };

    let mut scored: Vec<(BTreeMap<String, TuneValue>, CostEstimate)> =
        Vec::with_capacity(raw_points.len());
    for pt in raw_points {
        let cand_prog = apply_tune_point(program, &pt, target);
        if cand_prog.validate(target.arch).is_err() {
            continue;
        }
        let smem = cand_prog.schedule.estimate_smem_bytes(&cand_prog.body);
        if !target.arch.is_cpu()
            && target.max_smem_per_block > 0
            && smem > target.max_smem_per_block
        {
            continue;
        }
        let est = estimate_kernel_cost_with_context(&cand_prog, target, ctx);
        scored.push((pt, est));
    }

    if scored.is_empty() {
        scored.push((BTreeMap::new(), default_estimate.clone()));
    }

    scored.sort_by(|(pa, ea), (pb, eb)| {
        ea.predicted_us
            .total_cmp(&eb.predicted_us)
            .then_with(|| eb.wave_efficiency.total_cmp(&ea.wave_efficiency))
            .then_with(|| eb.predicted_bw_gbs.total_cmp(&ea.predicted_bw_gbs))
            .then_with(|| pa.cmp(pb))
    });

    let evaluated_points = scored.len();
    let keep = top_k.max(1).min(evaluated_points);
    let candidates: Vec<RankedSchedule> = scored
        .into_iter()
        .take(keep)
        .enumerate()
        .map(|(idx, (params, estimate))| {
            let speedup = if estimate.predicted_us > 0.0 {
                default_estimate.predicted_us / estimate.predicted_us
            } else {
                1.0
            };
            RankedSchedule {
                rank: idx + 1,
                params,
                speedup_vs_default: round3(speedup),
                estimate,
            }
        })
        .collect();

    let best_speedup = candidates.first().map_or(1.0, |c| c.speedup_vs_default);

    let mut diagnostics = Vec::new();
    if let Some(best) = candidates.first() {
        for d in &best.estimate.diagnostics {
            if !diagnostics.contains(d) {
                diagnostics.push(d.clone());
            }
        }
        if used_declared_tune_space
            && matches!(best.estimate.bottleneck, KernelBottleneck::WaveStarved)
            && !program.tune_space.as_ref().is_some_and(|s| {
                s.params
                    .iter()
                    .any(|p| p.name == "split_kv" || p.name == "split_k")
            })
        {
            diagnostics.push(format!(
                "declared tune space does not vary split_kv/split_k; adding {} would unlock wave saturation on {}",
                wave_advice_for_body(&program.body, target),
                target.id
            ));
        }
    }

    let entry_symbol = match &program.body {
        KernelBody::Custom(custom) => custom.op_name.clone(),
        _ => program.name.clone(),
    };

    AutoScheduleReport {
        kernel_name: program.name.clone(),
        entry_symbol,
        op_kind: program.body.kind_name().to_owned(),
        target_id: target.id.clone(),
        target_arch: target.arch,
        used_declared_tune_space,
        evaluated_points,
        default_estimate,
        best_speedup_vs_default: best_speedup,
        candidates,
        diagnostics,
    }
}

fn format_param_map(params: &BTreeMap<String, TuneValue>) -> String {
    if params.is_empty() {
        return "<default>".to_owned();
    }
    params
        .iter()
        .map(|(k, v)| format!("{k}={v}"))
        .collect::<Vec<_>>()
        .join(", ")
}

fn round1(v: f64) -> f64 {
    (v * 10.0).round() / 10.0
}

fn round2(v: f64) -> f64 {
    (v * 100.0).round() / 100.0
}

fn round3(v: f64) -> f64 {
    (v * 1000.0).round() / 1000.0
}

fn round4(v: f64) -> f64 {
    (v * 10_000.0).round() / 10_000.0
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        dsl::{OccupancyContract, PdlPolicy},
        lang::parse_lam,
    };

    #[test]
    fn wave_quantization_flags_underutilization_cliffs_accurately() {
        let m5 = TargetSpec::from_preset("metal-m5-max").expect("metal-m5-max");
        let w_m5 = compute_wave_metrics(17, &m5, 2);
        assert_eq!(w_m5.grid_ctas, 17);
        assert_eq!(w_m5.capacity_ctas, 80);
        assert_eq!(w_m5.full_waves, 0);
        assert_eq!(w_m5.tail_ctas, 17);
        assert!((w_m5.active_sm_pct - 42.5).abs() < 1e-6);
        assert!((w_m5.wave_efficiency - (17.0 / 80.0)).abs() < 1e-6);

        let rtx5090 = TargetSpec::from_preset("rtx5090").expect("rtx5090");
        let w_5090 = compute_wave_metrics(16, &rtx5090, 2);
        assert!((w_5090.active_sm_pct - (16.0 / 170.0 * 100.0)).abs() < 1e-4);
        assert!((w_5090.active_sm_pct - 9.4117).abs() < 1e-3);
        assert!((w_5090.wave_efficiency - (16.0 / 340.0)).abs() < 1e-6);

        // Multi-wave tail cliff: 48 TGs on 40-core M5 Max with 1 TG/core -> 1 full wave + 8 tail = 60% eff.
        let w_tail = compute_wave_metrics(48, &m5, 1);
        assert_eq!(w_tail.full_waves, 1);
        assert_eq!(w_tail.tail_ctas, 8);
        assert!((w_tail.wave_efficiency - 0.60).abs() < 1e-6);
    }

    #[test]
    fn attention_decode_flags_16_ctas_on_rtx5090_as_wave_starved() {
        let lam = include_str!("../../../stdlib/generic_attention.lam");
        let progs = parse_lam(lam).expect("parse generic_attention.lam");
        let gqa = progs
            .iter()
            .find(|p| p.name == "generic_gqa_decode_shared_kv")
            .expect("generic_gqa_decode_shared_kv");

        let rtx5090 = TargetSpec::from_preset("rtx5090").expect("rtx5090");
        // Default stdlib now uses split_kv=32 (128 CTAs on 170 SMs).
        let est_default = estimate_kernel_cost(gqa, &rtx5090);
        assert_eq!(est_default.grid_ctas, 128);

        // With split_kv=4 (16 CTAs on 170 SMs), cost model must flag WaveStarved.
        let mut gqa_starved = gqa.clone();
        if let KernelBody::AttentionDecode { split_kv, .. } = &mut gqa_starved.body {
            *split_kv = 4;
        }
        let est = estimate_kernel_cost(&gqa_starved, &rtx5090);
        assert_eq!(est.grid_ctas, 16);
        assert!((est.active_sm_pct - 9.4).abs() < 0.15);
        assert_eq!(est.bottleneck, KernelBottleneck::WaveStarved);
        assert!(
            est.diagnostics
                .iter()
                .any(|d| d.contains("16 CTAs on 170 SMs") && d.contains("split_kv")),
            "expected wave underutilization diagnostic, got: {:?}",
            est.diagnostics
        );
    }

    #[test]
    fn auto_schedule_ranks_differently_across_rtx5090_rtx4090_and_metal() {
        let lam = include_str!("../../../stdlib/tunable_demo.lam");
        let progs = parse_lam(lam).expect("parse tunable_demo.lam");
        let gemv = progs
            .iter()
            .find(|p| p.name == "tunable_nvfp4_gemv_k2048")
            .expect("tunable_nvfp4_gemv_k2048");

        let rtx5090 = TargetSpec::from_preset("rtx5090").expect("rtx5090");
        let rtx4090 = TargetSpec::from_preset("rtx4090").expect("rtx4090");
        let metal = TargetSpec::from_preset("metal-m5-max").expect("metal-m5-max");

        let rep_5090 = auto_schedule(gemv, &rtx5090, 5);
        let rep_4090 = auto_schedule(gemv, &rtx4090, 5);
        let rep_metal = auto_schedule(gemv, &metal, 5);

        assert!(rep_5090.used_declared_tune_space);
        assert_eq!(rep_5090.evaluated_points, 30);
        assert_eq!(rep_4090.evaluated_points, 15);
        assert_eq!(rep_metal.evaluated_points, 10);

        // RTX 5090 winner must enable PDL (saving ~1.4 us/dispatch over non-PDL).
        let best_5090 = &rep_5090.candidates[0];
        assert_eq!(
            best_5090.params.get("use_pdl"),
            Some(&TuneValue::Bool(true))
        );
        // RTX 4090 and Metal M5 Max must never select PDL=true.
        assert!(
            rep_4090
                .candidates
                .iter()
                .all(|c| c.params.get("use_pdl") == Some(&TuneValue::Bool(false)))
        );
        assert!(
            rep_metal
                .candidates
                .iter()
                .all(|c| c.params.get("use_pdl") == Some(&TuneValue::Bool(false)))
        );
        // Metal M5 Max respects 32 KiB SMEM constraint (split_k <= 2).
        assert!(rep_metal.candidates.iter().all(|c| {
            c.params
                .get("split_k")
                .and_then(TuneValue::as_int)
                .unwrap_or(99)
                <= 2
        }));
        // Predicted latencies must be monotonically sorted.
        for win in rep_5090.candidates.windows(2) {
            assert!(win[0].estimate.predicted_us <= win[1].estimate.predicted_us);
        }
        // RTX 5090 (1697.5 GB/s + PDL) must predict faster execution than Metal M5 Max (532 GB/s).
        assert!(best_5090.estimate.predicted_us < rep_metal.candidates[0].estimate.predicted_us);
    }

    #[test]
    fn auto_schedule_without_tune_space_fixes_attention_wave_starvation() {
        let prog = KernelProgram {
            name: "unscheduled_gqa_decode".to_owned(),
            entry_symbol: None,
            body: KernelBody::AttentionDecode {
                head_dim: 256,
                num_q_heads: 24,
                num_kv_heads: 4,
                kv_enc: QuantEncoding::Fp8E4m3,
                split_kv: 1,
                sliding_window: None,
                sink_tokens: 0,
                logit_softcap: None,
                gqa_group_shared: true,
                output_gate: true,
                paged_block_size: None,
            },
            schedule: TileSchedule {
                block_threads: 128,
                rows_per_warp: 1,
                tile_m: 6,
                tile_n: 256,
                tile_k: 64,
                split_k: 1,
                vec_bytes: 16,
                unroll: 2,
                load_policy: LoadPolicy::CachedCa,
                stages: 1,
                preload_stages: 0,
                pdl: PdlPolicy::disabled(),
                reduce_scope: ReduceScope::Warp,
                mma: MmaInst::None,
                staging: crate::dsl::StagingMode::Smem,
                k_reduce: crate::dsl::KReductionOrder::Default,
                l2_swizzle: crate::dsl::L2Swizzle::None,
                warp_spec: crate::dsl::WarpSpecialize::None,
                occupancy: OccupancyContract::default(),
                transforms: Vec::new(),
            },
            epilogue: Vec::new(),
            tune_space: None,
            description: "Attention decode with split_kv=1 (4 CTAs on 170 SMs)".to_owned(),
        };

        let rtx5090 = TargetSpec::from_preset("rtx5090").expect("rtx5090");
        let report = auto_schedule(&prog, &rtx5090, 5);
        assert!(!report.used_declared_tune_space);
        assert_eq!(report.default_estimate.grid_ctas, 4);
        assert_eq!(
            report.default_estimate.bottleneck,
            KernelBottleneck::WaveStarved
        );
        let best = &report.candidates[0];
        let best_splits = best
            .params
            .get("split_kv")
            .and_then(TuneValue::as_int)
            .unwrap_or(1);
        assert!(
            best_splits >= 8,
            "auto_schedule should increase split_kv to saturate 170 SMs, got {best_splits}"
        );
        assert!(
            report.best_speedup_vs_default > 2.0,
            "expected >2x speedup from fixing 4-CTA wave starvation, got {:.2}x",
            report.best_speedup_vs_default
        );
    }
}
