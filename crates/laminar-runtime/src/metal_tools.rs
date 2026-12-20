//! Apple Silicon Metal / Metal 4.1 static + live pipeline auditor and empirical autotuner.
//!
//! Mirrors Laminar's CUDA `audit` and `autotune` pipelines for Apple Silicon GPUs:
//! 1. **Metal Audit ([`audit_metal_program`], [`MetalAuditReport`])**:
//!    - Static MSL checks (32 KiB threadgroup memory ceiling, Metal 4.1 MPP usage, 128-bit vector
//!      loads, SIMD-group ops, barrier count, and divergent constant LUT warnings).
//!    - Live `MTLComputePipelineState` compilation & occupancy verification on macOS
//!      (`thread_execution_width`, `max_total_threads_per_threadgroup`,
//!      `static_threadgroup_memory_length`, and hard launchability enforcement).
//! 2. **Metal Autotune ([`autotune_metal_kernel`], [`audit_metal_candidates`])**:
//!    - Expands the kernel's `tune { ... }` space (or a target-aware default Metal schedule grid),
//!      audits every candidate with [`audit_metal_program`], verifies baseline-as-oracle GPU parity
//!      across declarative ABIs, times median hardware `GPUEndTime - GPUStartTime` latency, and
//!      returns a standard [`AutotuneReport`] compatible with `--emit-recipe` JSON export.

use std::{collections::BTreeMap, fmt::Write as _, fs};

use anyhow::{Context as _, ensure};
use laminar_core::{
    RecipeOpKind, TargetSpec,
    cost_model::{
        CostContext, apply_tune_point, auto_schedule_with_context,
        estimate_kernel_cost_with_context,
    },
    dsl::{
        ContractGeometry, KernelBody, KernelContract, KernelProgram, QuantEncoding, TargetArch,
        TileDomain, TileParam, TuneValue,
    },
};
use serde::{Deserialize, Serialize};

use crate::{
    autotune::{
        AutotuneCandidateResult, AutotuneConfig, AutotuneReport, TacticCandidateResult,
        TacticTuneReport, format_params, schedule_override_from_program,
        select_and_order_candidates,
    },
    cache::KernelCache,
    cuda::PtxasStats,
    metal::{MetalBuffer, MetalPipelineStats, MetalRuntime},
};

/// Apple Silicon per-threadgroup shared memory hard limit (32 KiB).
pub const APPLE_GPU_MAX_TG_MEM_BYTES: usize = 32 * 1024;

/// Static + live Apple Silicon pipeline audit report for a Metal kernel.
#[expect(
    clippy::struct_excessive_bools,
    reason = "Independent serializable feature and status flags for JSON Metal audit reports."
)]
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MetalAuditReport {
    /// Logical kernel name.
    pub kernel_name: String,
    /// Emitted MSL `kernel void` entry symbol.
    pub entry_symbol: String,
    /// Overall pass/fail verdict.
    pub passed: bool,
    /// Configured launch threadgroup size `[x, y, z]`.
    pub launch_block: [u32; 3],
    /// Configured default launch grid `[x, y, z]`.
    pub launch_grid: [u32; 3],
    /// Analytically estimated threadgroup memory bytes from schedule metadata.
    pub estimated_smem_bytes: usize,
    /// Whether live macOS Metal compilation succeeded (when a Metal runtime was attached).
    pub live_compiled: bool,
    /// Whether the connected GPU supports Metal 4.1 MPP (`__HAVE_TENSOR__`).
    pub metal4_mpp_device: bool,
    /// Hardware `MTLComputePipelineState` occupancy and memory stats (when `live_compiled`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pipeline_stats: Option<MetalPipelineStats>,
    /// Static MSL feature flags.
    pub uses_metal4_mpp: bool,
    pub uses_simdgroup_ops: bool,
    pub uses_vec128_loads: bool,
    pub threadgroup_barriers: usize,
    /// Hard policy violations that fail the audit.
    pub violations: Vec<String>,
    /// Non-fatal performance/occupancy advisories.
    pub warnings: Vec<String>,
}

impl MetalAuditReport {
    /// Formats a concise human-readable Metal audit summary.
    #[must_use]
    pub fn format_report(&self, verbose: bool) -> String {
        let mut out = String::new();
        let status = if self.passed { "PASS" } else { "FAIL" };
        let _ = writeln!(
            out,
            "Metal Audit: {} (entry={}) -> {status}",
            self.kernel_name, self.entry_symbol
        );
        if let Some(st) = &self.pipeline_stats {
            let _ = writeln!(
                out,
                "  pipeline: live=ok (metal4_mpp={}, simd_width={}, max_tg_threads={}, static_tg_mem={}B, launch_block={})",
                self.metal4_mpp_device,
                st.thread_execution_width,
                st.max_total_threads_per_threadgroup,
                st.static_threadgroup_memory_length,
                self.launch_block[0]
            );
        } else {
            let _ = writeln!(
                out,
                "  pipeline: static-only (est_tg_mem={}B, launch_block={})",
                self.estimated_smem_bytes, self.launch_block[0]
            );
        }
        let _ = writeln!(
            out,
            "  features: mpp={}, simd={}, vec128={}, barriers={}",
            self.uses_metal4_mpp,
            self.uses_simdgroup_ops,
            self.uses_vec128_loads,
            self.threadgroup_barriers
        );
        for v in &self.violations {
            let _ = writeln!(out, "  [VIOLATION] {v}");
        }
        if verbose || !self.passed {
            for w in &self.warnings {
                let _ = writeln!(out, "  [WARNING]   {w}");
            }
        } else if !self.warnings.is_empty() {
            let _ = writeln!(
                out,
                "  warnings: {} (re-run with --verbose to inspect)",
                self.warnings.len()
            );
        }
        out
    }
}

/// Audits a Laminar [`KernelProgram`] lowered for Apple Silicon Metal.
///
/// Always performs static MSL analysis; when `rt` is `Some`, also live-compiles the emitted
/// MSL using `MTLLanguageVersion4_1` (or `4_0` fallback) and verifies hardware
/// `MTLComputePipelineState` occupancy, threadgroup memory, and launchability constraints.
///
/// # Errors
///
/// Returns an error if the program fails Laminar validation or Metal code generation.
pub fn audit_metal_program(
    program: &KernelProgram,
    rt: Option<&MetalRuntime>,
) -> anyhow::Result<MetalAuditReport> {
    let adapted = program.adapted_for(TargetArch::Metal);
    adapted.validate(TargetArch::Metal)?;
    let emitted = adapted.emit(TargetArch::Metal)?;
    let src = &emitted.source;
    let body_marker = format!("kernel void {}", emitted.entry_symbol);
    let kernel_src = src
        .find(&body_marker)
        .map_or(src.as_str(), |pos| &src[pos..]);

    let uses_metal4_mpp = kernel_src.contains("mpp::tensor_ops::matmul2d");
    let uses_simdgroup_ops = kernel_src.contains("simd_sum(")
        || kernel_src.contains("simd_max(")
        || kernel_src.contains("simd_shuffle");
    let uses_vec128_loads = kernel_src.contains("uint4") || kernel_src.contains("float4");
    let threadgroup_barriers = kernel_src.matches("threadgroup_barrier(").count();

    let mut violations = Vec::new();
    let mut warnings = Vec::new();

    if emitted.dynamic_smem_bytes > APPLE_GPU_MAX_TG_MEM_BYTES {
        violations.push(format!(
            "estimated threadgroup memory {} B exceeds Apple GPU 32 KiB limit ({APPLE_GPU_MAX_TG_MEM_BYTES} B)",
            emitted.dynamic_smem_bytes
        ));
    }

    // Warn about divergent indexed lookups into small `constant` tables (measured 2.3x slower on M5 Max).
    if kernel_src.contains("kE2m1Lut[") {
        warnings.push(
            "divergent indexed lookup into `constant kE2m1Lut[]` detected; prefer pure ALU `e2m1_u16_to_h4`"
                .to_owned(),
        );
    }

    if kernel_src.contains("threadgroup ") && threadgroup_barriers == 0 {
        warnings.push(
            "kernel declares `threadgroup` memory without any `threadgroup_barrier`".to_owned(),
        );
    }

    let mut live_compiled = false;
    let mut pipeline_stats = None;
    let metal4_mpp_device = rt.is_some_and(MetalRuntime::supports_metal4_mpp);

    if let Some(metal_rt) = rt {
        match metal_rt.compile_library(src) {
            Ok(lib) => match metal_rt.library_pipeline(&lib, &emitted.entry_symbol) {
                Ok(pipe) => {
                    live_compiled = true;
                    let stats = pipe.stats();
                    let launch_threads = emitted.launch_block[0];
                    if launch_threads > stats.max_total_threads_per_threadgroup {
                        violations.push(format!(
                            "launch_block={} exceeds hardware maxTotalThreadsPerThreadgroup={}",
                            launch_threads, stats.max_total_threads_per_threadgroup
                        ));
                    }
                    if stats.static_threadgroup_memory_length > APPLE_GPU_MAX_TG_MEM_BYTES as u64 {
                        violations.push(format!(
                            "staticThreadgroupMemoryLength={} B exceeds Apple GPU 32 KiB limit",
                            stats.static_threadgroup_memory_length
                        ));
                    }
                    if stats.thread_execution_width > 0
                        && launch_threads > 0
                        && !launch_threads.is_multiple_of(stats.thread_execution_width)
                    {
                        warnings.push(format!(
                            "launch_block={} is not a multiple of SIMD width {}",
                            launch_threads, stats.thread_execution_width
                        ));
                    }
                    if stats.max_total_threads_per_threadgroup < 512 {
                        warnings.push(format!(
                            "high register pressure: maxTotalThreadsPerThreadgroup={} (< 512)",
                            stats.max_total_threads_per_threadgroup
                        ));
                    }
                    pipeline_stats = Some(stats);
                }
                Err(e) => {
                    violations.push(format!("Metal pipeline creation failed: {e}"));
                }
            },
            Err(e) => {
                violations.push(format!("MSL compilation failed: {e}"));
            }
        }
    }

    Ok(MetalAuditReport {
        kernel_name: adapted.name,
        entry_symbol: emitted.entry_symbol,
        passed: violations.is_empty(),
        launch_block: emitted.launch_block,
        launch_grid: emitted.launch_grid,
        estimated_smem_bytes: emitted.dynamic_smem_bytes,
        live_compiled,
        metal4_mpp_device,
        pipeline_stats,
        uses_metal4_mpp,
        uses_simdgroup_ops,
        uses_vec128_loads,
        threadgroup_barriers,
        violations,
        warnings,
    })
}

/// Synthesized Metal device buffers, parameter bytes, and output buffer index for live autotuning.
struct MetalSyntheticLaunch {
    buffers: Vec<MetalBuffer>,
    params: Vec<u8>,
    grid: [u32; 3],
    block: [u32; 3],
    out_buf_idx: usize,
    check_bytes: usize,
}

fn fill_deterministic_bytes(buf: &mut [u8], seed: u64, pattern: u8) {
    let mut state = seed ^ 0x9E37_79B9_7F4A_7C15;
    for (i, b) in buf.iter_mut().enumerate() {
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        let r = state.wrapping_mul(0x2545_F491_4F6C_DD1D);
        *b = match pattern {
            // Safe bounded E4M3 scales (0x38..0x3f -> ~1.0..1.875)
            1 => 0x38u8 + ((r as u8) & 0x07),
            // Safe small positive f32 values written per-4 bytes handled separately
            _ => ((r ^ (i as u64)) & 0xff) as u8,
        };
    }
}

fn fill_f32_buf(buf: &mut [u8], val_fn: impl Fn(usize) -> f32) {
    for (i, chunk) in buf.as_chunks_mut::<4>().0.iter_mut().enumerate() {
        *chunk = val_fn(i).to_le_bytes();
    }
}

fn fill_bf16_buf(buf: &mut [u8], val_fn: impl Fn(usize) -> f32) {
    for (i, chunk) in buf.as_chunks_mut::<2>().0.iter_mut().enumerate() {
        let bits = val_fn(i).to_bits();
        let lsb = (bits >> 16) & 1;
        let bf = ((bits.wrapping_add(0x7fff + lsb)) >> 16) as u16;
        *chunk = bf.to_le_bytes();
    }
}

fn fill_f16_buf(buf: &mut [u8], val_fn: impl Fn(usize) -> f32) {
    for (i, chunk) in buf.as_chunks_mut::<2>().0.iter_mut().enumerate() {
        let v = val_fn(i);
        let bits = v.to_bits();
        let sign = ((bits >> 16) & 0x8000) as u16;
        let exp = ((bits >> 23) & 0xff).cast_signed() - 127 + 15;
        let mant = bits & 0x007f_ffff;
        let h = if exp <= 0 {
            sign
        } else if exp >= 31 {
            sign | 0x7c00
        } else {
            let exp_u16 = u16::try_from(exp).unwrap_or(0);
            sign | (exp_u16 << 10) | ((mant >> 13) as u16)
        };
        *chunk = h.to_le_bytes();
    }
}

fn fill_u32_buf(buf: &mut [u8], val_fn: impl Fn(usize) -> u32) {
    for (i, chunk) in buf.as_chunks_mut::<4>().0.iter_mut().enumerate() {
        *chunk = val_fn(i).to_le_bytes();
    }
}

#[expect(
    clippy::too_many_lines,
    reason = "Constructs exact ABI-matched MetalBuffer inputs for each declarative KernelBody op."
)]
fn build_synthetic_metal_launch(
    rt: &MetalRuntime,
    program: &KernelProgram,
    grid: [u32; 3],
    block: [u32; 3],
    ctx: &CostContext,
) -> anyhow::Result<Option<MetalSyntheticLaunch>> {
    match &program.body {
        KernelBody::QuantGemv {
            m,
            k,
            weight_enc,
            act_enc,
            out_enc,
            grouped_experts,
        } => {
            let experts = grouped_experts.unwrap_or(1).max(1);
            let total_rows = experts * (*m);
            let w_bytes = (total_rows * (*k) * weight_enc.payload_bits())
                .div_ceil(8)
                .max(64);
            let s_bytes = (total_rows * (*k).div_ceil(16) * 4).max(64);
            let o_sc_bytes = (total_rows * 4).max(64);
            let x_bytes = ((*k) * act_enc.payload_bits()).div_ceil(8).max(64);
            let out_bytes = (total_rows * out_enc.payload_bits().max(32))
                .div_ceil(8)
                .max(64);
            let res_bytes = (total_rows * act_enc.payload_bits()).div_ceil(8).max(64);
            let bias_bytes = (total_rows * 4).max(64);

            let mut bw = rt.alloc_buffer(w_bytes)?;
            let mut bs = rt.alloc_buffer(s_bytes)?;
            let mut bo = rt.alloc_buffer(o_sc_bytes)?;
            let mut bx = rt.alloc_buffer(x_bytes)?;
            let bout = rt.alloc_buffer(out_bytes)?;
            let bres = rt.alloc_buffer(res_bytes)?;
            let bbias = rt.alloc_buffer(bias_bytes)?;

            fill_deterministic_bytes(bw.as_bytes_mut(), 0x11, 0);
            fill_deterministic_bytes(bs.as_bytes_mut(), 0x22, 1);
            fill_f32_buf(bo.as_bytes_mut(), |i| 0.02 + (i % 7) as f32 * 0.002);
            match act_enc.payload_bits() {
                16 => fill_bf16_buf(bx.as_bytes_mut(), |i| {
                    (((i * 13) % 23) as f32 - 11.0) * 0.04
                }),
                32 => fill_f32_buf(bx.as_bytes_mut(), |i| {
                    (((i * 13) % 23) as f32 - 11.0) * 0.04
                }),
                _ => fill_deterministic_bytes(bx.as_bytes_mut(), 0x33, 0),
            }

            let params = [(*m as u32).to_le_bytes(), (*k as u32).to_le_bytes()].concat();
            Ok(Some(MetalSyntheticLaunch {
                buffers: vec![bw, bs, bo, bx, bout, bres, bbias],
                params,
                grid,
                block,
                out_buf_idx: 4,
                check_bytes: out_bytes.min(64 * 1024),
            }))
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
            let total_rows = experts * (*intermediate);
            let w_bytes = (total_rows * (*hidden) * weight_enc.payload_bits())
                .div_ceil(8)
                .max(64);
            let s_bytes = (total_rows * (*hidden).div_ceil(16) * 4).max(64);
            let o_bytes = (total_rows * 4).max(64);
            let x_bytes = ((*hidden) * act_enc.payload_bits()).div_ceil(8).max(64);
            let out_bytes = (total_rows * out_enc.payload_bits().max(16))
                .div_ceil(8)
                .max(64);

            let mut bwg = rt.alloc_buffer(w_bytes)?;
            let mut bsg = rt.alloc_buffer(s_bytes)?;
            let mut bog = rt.alloc_buffer(o_bytes)?;
            let mut bwu = rt.alloc_buffer(w_bytes)?;
            let mut bsu = rt.alloc_buffer(s_bytes)?;
            let mut bou = rt.alloc_buffer(o_bytes)?;
            let mut bx = rt.alloc_buffer(x_bytes)?;
            let bout = rt.alloc_buffer(out_bytes)?;

            fill_deterministic_bytes(bwg.as_bytes_mut(), 0x101, 0);
            fill_deterministic_bytes(bsg.as_bytes_mut(), 0x102, 1);
            fill_f32_buf(bog.as_bytes_mut(), |i| 0.02 + (i % 9) as f32 * 0.002);
            fill_deterministic_bytes(bwu.as_bytes_mut(), 0x103, 0);
            fill_deterministic_bytes(bsu.as_bytes_mut(), 0x104, 1);
            fill_f32_buf(bou.as_bytes_mut(), |i| 0.02 + (i % 7) as f32 * 0.002);
            fill_bf16_buf(bx.as_bytes_mut(), |i| {
                (((i * 19) % 23) as f32 - 11.0) * 0.04
            });

            let mut buffers = vec![bwg, bsg, bog, bwu, bsu, bou, bx, bout];
            if let Some(top_k) = grouped_experts {
                let mut bids = rt.alloc_buffer(((*top_k).max(1) * 4).max(64))?;
                fill_u32_buf(bids.as_bytes_mut(), |i| (i % experts) as u32);
                buffers.push(bids);
            }
            let params = [
                (*intermediate as u32).to_le_bytes(),
                (*hidden as u32).to_le_bytes(),
            ]
            .concat();
            Ok(Some(MetalSyntheticLaunch {
                buffers,
                params,
                grid,
                block,
                out_buf_idx: 7,
                check_bytes: out_bytes.min(64 * 1024),
            }))
        }
        KernelBody::MoeCombine {
            hidden,
            top_k,
            weight_enc,
            ..
        } => {
            let inter = 512usize;
            let experts = (*top_k).max(8);
            let w_bytes = (experts * (*hidden) * inter * weight_enc.payload_bits())
                .div_ceil(8)
                .max(64);
            let s_bytes = (experts * (*hidden) * inter.div_ceil(16)).max(64);
            let o_bytes = (experts * (*hidden) * 4).max(64);
            let x_bytes = ((*top_k) * inter * 2).max(64);
            let ids_bytes = ((*top_k) * 4).max(64);
            let wts_bytes = ((*top_k) * 4).max(64);
            let out_bytes = ((*hidden) * 4).max(64);

            let mut bw = rt.alloc_buffer(w_bytes)?;
            let mut bs = rt.alloc_buffer(s_bytes)?;
            let mut bo = rt.alloc_buffer(o_bytes)?;
            let mut bx = rt.alloc_buffer(x_bytes)?;
            let mut bids = rt.alloc_buffer(ids_bytes)?;
            let mut bwts = rt.alloc_buffer(wts_bytes)?;
            let bout = rt.alloc_buffer(out_bytes)?;

            fill_deterministic_bytes(bw.as_bytes_mut(), 0x201, 0);
            fill_deterministic_bytes(bs.as_bytes_mut(), 0x202, 1);
            fill_f32_buf(bo.as_bytes_mut(), |i| 0.02 + (i % 7) as f32 * 0.002);
            fill_bf16_buf(bx.as_bytes_mut(), |i| {
                (((i * 23) % 21) as f32 - 10.0) * 0.05
            });
            fill_u32_buf(bids.as_bytes_mut(), |i| (i % experts) as u32);
            fill_f32_buf(bwts.as_bytes_mut(), |i| 0.1 + (i % 4) as f32 * 0.05);

            let params = [(*hidden as u32).to_le_bytes(), (inter as u32).to_le_bytes()].concat();
            Ok(Some(MetalSyntheticLaunch {
                buffers: vec![bw, bs, bo, bx, bids, bwts, bout],
                params,
                grid,
                block,
                out_buf_idx: 6,
                check_bytes: out_bytes.min(64 * 1024),
            }))
        }
        KernelBody::AttentionDecode {
            head_dim,
            num_q_heads,
            num_kv_heads,
            kv_enc,
            split_kv,
            output_gate,
            paged_block_size,
            ..
        } => {
            let seq_len = ctx.kv_len.clamp(256, 8192);
            let kv_elem_bytes = kv_enc.payload_bits().div_ceil(8).max(1);
            let q_bytes = ((*num_q_heads) * (*head_dim) * 2).max(64);
            let kv_bytes = (seq_len * (*num_kv_heads) * (*head_dim) * kv_elem_bytes).max(64);
            let sc_bytes = (seq_len * (*num_kv_heads) * 4).max(64);
            let po_bytes = ((*split_kv) * (*num_q_heads) * (*head_dim) * 4).max(64);
            let lse_bytes = ((*split_kv) * (*num_q_heads) * 4).max(64);

            let mut bq = rt.alloc_buffer(q_bytes)?;
            let mut bk = rt.alloc_buffer(kv_bytes)?;
            let mut bv = rt.alloc_buffer(kv_bytes)?;
            let mut bsc = rt.alloc_buffer(sc_bytes)?;
            let bpo = rt.alloc_buffer(po_bytes)?;
            let blse = rt.alloc_buffer(lse_bytes)?;

            fill_bf16_buf(bq.as_bytes_mut(), |i| {
                (((i * 17) % 23) as f32 - 11.0) * 0.04
            });
            if kv_elem_bytes == 2 {
                fill_f16_buf(bk.as_bytes_mut(), |i| (((i * 13) % 19) as f32 - 9.0) * 0.03);
                fill_f16_buf(bv.as_bytes_mut(), |i| {
                    (((i * 11) % 21) as f32 - 10.0) * 0.03
                });
            } else {
                fill_deterministic_bytes(bk.as_bytes_mut(), 0x301, 1);
                fill_deterministic_bytes(bv.as_bytes_mut(), 0x302, 1);
            }
            fill_f32_buf(bsc.as_bytes_mut(), |_| 1.0);

            let mut bufs = vec![bq, bk, bv, bsc, bpo, blse];
            if *output_gate {
                let mut bg = rt.alloc_buffer(q_bytes)?;
                fill_bf16_buf(bg.as_bytes_mut(), |i| (((i * 7) % 15) as f32 - 7.0) * 0.1);
                bufs.push(bg);
            }
            if let Some(bs) = paged_block_size {
                let nblocks = seq_len.div_ceil((*bs).max(1)).max(1);
                let mut bt = rt.alloc_buffer(nblocks * 4)?;
                fill_u32_buf(bt.as_bytes_mut(), |i| i as u32);
                bufs.push(bt);
            }

            let inv_sq = (*head_dim as f32).sqrt().recip();
            let params = [(seq_len as u32).to_le_bytes(), inv_sq.to_le_bytes()].concat();
            Ok(Some(MetalSyntheticLaunch {
                buffers: bufs,
                params,
                grid,
                block,
                out_buf_idx: 4,
                check_bytes: po_bytes.min(64 * 1024),
            }))
        }
        KernelBody::RecurrentGdnStep {
            head_dim,
            num_heads,
            state_enc,
            num_k_heads,
            gated_rmsnorm,
            ..
        } => {
            let eff_k = if *num_k_heads == 0 {
                *num_heads
            } else {
                *num_k_heads
            };
            let st_elem_bytes = state_enc.payload_bits().div_ceil(8).max(1);
            let qk_bytes = (eff_k * (*head_dim) * 2).max(64);
            let v_bytes = ((*num_heads) * (*head_dim) * 2).max(64);
            let g_bytes = ((*num_heads) * 4).max(64);
            let st_bytes = ((*num_heads) * (*head_dim) * (*head_dim) * st_elem_bytes).max(64);
            let out_bytes = ((*num_heads) * (*head_dim) * 4).max(64);

            let mut bq = rt.alloc_buffer(qk_bytes)?;
            let mut bk = rt.alloc_buffer(qk_bytes)?;
            let mut bv = rt.alloc_buffer(v_bytes)?;
            let mut ba = rt.alloc_buffer(g_bytes)?;
            let mut bb = rt.alloc_buffer(g_bytes)?;
            let mut bst = rt.alloc_buffer(st_bytes)?;
            let bout = rt.alloc_buffer(out_bytes)?;

            fill_bf16_buf(bq.as_bytes_mut(), |i| {
                (((i * 19) % 23) as f32 - 11.0) * 0.05
            });
            fill_bf16_buf(bk.as_bytes_mut(), |i| {
                (((i * 17) % 23) as f32 - 11.0) * 0.05
            });
            fill_bf16_buf(bv.as_bytes_mut(), |i| {
                (((i * 13) % 21) as f32 - 10.0) * 0.05
            });
            fill_f32_buf(ba.as_bytes_mut(), |i| 0.92 + (i % 5) as f32 * 0.01);
            fill_f32_buf(bb.as_bytes_mut(), |i| 0.35 + (i % 4) as f32 * 0.05);
            if st_elem_bytes == 2 {
                fill_f16_buf(bst.as_bytes_mut(), |i| {
                    (((i * 23) % 29) as f32 - 14.0) * 0.01
                });
            } else {
                fill_f32_buf(bst.as_bytes_mut(), |i| {
                    (((i * 23) % 29) as f32 - 14.0) * 0.01
                });
            }

            let mut bufs = vec![bq, bk, bv, ba, bb, bst, bout];
            if *gated_rmsnorm {
                let mut bz = rt.alloc_buffer(v_bytes)?;
                let mut bnw = rt.alloc_buffer((*head_dim) * 2)?;
                fill_bf16_buf(bz.as_bytes_mut(), |i| (((i * 7) % 19) as f32 - 9.0) * 0.08);
                fill_bf16_buf(bnw.as_bytes_mut(), |i| 0.9 + (i % 5) as f32 * 0.02);
                bufs.push(bz);
                bufs.push(bnw);
            }
            Ok(Some(MetalSyntheticLaunch {
                buffers: bufs,
                params: Vec::new(),
                grid,
                block,
                out_buf_idx: 6,
                check_bytes: out_bytes.min(64 * 1024),
            }))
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
            let bm = (*m).min(1024);
            let bn = (*n).min(1024);
            let bk = (*k).min(1024);
            let a_bytes = (bm * bk * act_enc.payload_bits()).div_ceil(8).max(64);
            let b_bytes = (bn * bk * weight_enc.payload_bits()).div_ceil(8).max(64);
            let b_scale_bytes = (bn * bk.div_ceil(16) * 4).max(64);
            let b_outer_bytes = (bn * 4).max(64);
            let c_bytes = (bm * bn * out_enc.payload_bits().max(16))
                .div_ceil(8)
                .max(64);
            let mut ba = rt.alloc_buffer(a_bytes)?;
            let mut bb = rt.alloc_buffer(b_bytes)?;
            let bc = rt.alloc_buffer(c_bytes)?;
            let bres = rt.alloc_buffer(c_bytes)?;
            let mut bparams = rt.alloc_buffer(12)?;
            let mut bbs = rt.alloc_buffer(b_scale_bytes)?;
            let mut bbo = rt.alloc_buffer(b_outer_bytes)?;

            fill_bf16_buf(ba.as_bytes_mut(), |i| (((i * 13) % 19) as f32 - 9.0) * 0.04);
            fill_deterministic_bytes(bb.as_bytes_mut(), 0x401, 0);
            fill_deterministic_bytes(bbs.as_bytes_mut(), 0x402, 1);
            fill_f32_buf(bbo.as_bytes_mut(), |i| 0.02 + (i % 7) as f32 * 0.002);

            let tile_m = program.schedule.tile_m.max(1);
            let tile_n = program.schedule.tile_n.max(1);
            let dyn_grid = [
                (bn as u32).div_ceil(tile_n),
                (bm as u32).div_ceil(tile_m),
                1,
            ];
            let params = [
                (bm as u32).to_le_bytes(),
                (bn as u32).to_le_bytes(),
                (bk as u32).to_le_bytes(),
            ]
            .concat();
            bparams.as_bytes_mut().copy_from_slice(&params);
            let is_quant = matches!(
                weight_enc,
                laminar_core::dsl::QuantEncoding::Nvfp4
                    | laminar_core::dsl::QuantEncoding::Int4G64
                    | laminar_core::dsl::QuantEncoding::Int4G32
                    | laminar_core::dsl::QuantEncoding::Fp8E4m3
                    | laminar_core::dsl::QuantEncoding::Mxfp8
            );
            let buffers = if is_quant {
                vec![ba, bb, bc, bres, bparams, bbs, bbo]
            } else {
                vec![ba, bb, bc, bres, bparams]
            };
            Ok(Some(MetalSyntheticLaunch {
                buffers,
                params: Vec::new(),
                grid: dyn_grid,
                block,
                out_buf_idx: 2,
                check_bytes: c_bytes.min(64 * 1024),
            }))
        }
        KernelBody::HyperConnectionsMix {
            hidden,
            streams,
            is_down,
            eps,
            act_enc,
            ..
        } => {
            let rows = 1usize;
            let elem_bytes = act_enc.payload_bits().div_ceil(8).max(2);
            let h_bytes = (rows * (*streams) * (*hidden) * elem_bytes).max(64);
            let row_bytes = (rows * (*hidden) * elem_bytes).max(64);
            if *is_down {
                let mut bh = rt.alloc_buffer(h_bytes)?;
                let mut bbr = rt.alloc_buffer(row_bytes)?;
                let mut bhr = rt.alloc_buffer((rows * (*streams) * (*streams) * 4).max(64))?;
                let mut bhp = rt.alloc_buffer((rows * (*streams) * 4).max(64))?;
                fill_bf16_buf(bh.as_bytes_mut(), |i| {
                    (((i * 17) % 23) as f32 - 11.0) * 0.05
                });
                fill_bf16_buf(bbr.as_bytes_mut(), |i| {
                    (((i * 11) % 19) as f32 - 9.0) * 0.05
                });
                fill_f32_buf(bhr.as_bytes_mut(), |i| 0.2 + (i % 5) as f32 * 0.05);
                fill_f32_buf(bhp.as_bytes_mut(), |i| 0.3 + (i % 4) as f32 * 0.05);
                let params = [(rows as u32).to_le_bytes(), (*hidden as u32).to_le_bytes()].concat();
                Ok(Some(MetalSyntheticLaunch {
                    buffers: vec![bh, bbr, bhr, bhp],
                    params,
                    grid: [grid[0], rows as u32, 1],
                    block,
                    out_buf_idx: 0,
                    check_bytes: h_bytes.min(64 * 1024),
                }))
            } else {
                let mut bh = rt.alloc_buffer(h_bytes)?;
                let mut bp = rt.alloc_buffer((rows * (*streams) * 4).max(64))?;
                let mut bnw = rt.alloc_buffer(row_bytes)?;
                let out_buf = rt.alloc_buffer(row_bytes)?;
                fill_bf16_buf(bh.as_bytes_mut(), |i| {
                    (((i * 13) % 23) as f32 - 11.0) * 0.05
                });
                fill_f32_buf(bp.as_bytes_mut(), |i| 0.25 + (i % 4) as f32 * 0.05);
                fill_bf16_buf(bnw.as_bytes_mut(), |i| ((i % 7) as f32 - 3.0) * 0.02);
                let params = [
                    (rows as u32).to_le_bytes(),
                    (*hidden as u32).to_le_bytes(),
                    eps.to_le_bytes(),
                ]
                .concat();
                Ok(Some(MetalSyntheticLaunch {
                    buffers: vec![bh, bp, bnw, out_buf],
                    params,
                    grid: [rows as u32, 1, 1],
                    block,
                    out_buf_idx: 3,
                    check_bytes: row_bytes.min(64 * 1024),
                }))
            }
        }
        KernelBody::Hint4XlMoe {
            hidden,
            intermediate,
            top_k,
            is_down,
            out_enc,
        } => {
            let experts = (*top_k).max(8);
            let out_eb = out_enc.payload_bits().div_ceil(8).max(2);
            let mut lut_buf = rt.alloc_buffer(4096)?;
            fill_deterministic_bytes(lut_buf.as_bytes_mut(), 0x511, 0);
            if *is_down {
                let mut bm = rt.alloc_buffer(((*top_k) * (*intermediate)).max(64))?;
                let mut bms =
                    rt.alloc_buffer(((*top_k) * (*intermediate).div_ceil(256) * 4).max(64))?;
                let mut bids = rt.alloc_buffer(((*top_k) * 4).max(64))?;
                let mut bwts = rt.alloc_buffer(((*top_k) * 4).max(64))?;
                let total_rows = experts * (*hidden);
                let mut bw = rt.alloc_buffer((total_rows * (*intermediate / 2)).max(64))?;
                let mut bsel = rt.alloc_buffer((total_rows * (*intermediate / 16)).max(64))?;
                let mut bsc = rt.alloc_buffer((total_rows * 4).max(64))?;
                let out_buf = rt.alloc_buffer(((*hidden) * out_eb).max(64))?;
                fill_deterministic_bytes(bm.as_bytes_mut(), 0x521, 0);
                fill_f32_buf(bms.as_bytes_mut(), |i| 0.01 + (i % 5) as f32 * 0.002);
                fill_u32_buf(bids.as_bytes_mut(), |i| (i % experts) as u32);
                fill_f32_buf(bwts.as_bytes_mut(), |i| 0.1 + (i % 4) as f32 * 0.05);
                fill_deterministic_bytes(bw.as_bytes_mut(), 0x522, 0);
                fill_deterministic_bytes(bsel.as_bytes_mut(), 0x523, 0);
                fill_f32_buf(bsc.as_bytes_mut(), |i| 0.02 + (i % 7) as f32 * 0.002);
                let params = [
                    (*hidden as u32).to_le_bytes(),
                    (*intermediate as u32).to_le_bytes(),
                    (*top_k as u32).to_le_bytes(),
                ]
                .concat();
                Ok(Some(MetalSyntheticLaunch {
                    buffers: vec![bm, bms, bids, bwts, bw, bsel, bsc, lut_buf, out_buf],
                    params,
                    grid,
                    block,
                    out_buf_idx: 8,
                    check_bytes: ((*hidden) * out_eb).min(64 * 1024),
                }))
            } else {
                let mut bx = rt.alloc_buffer((*hidden).max(64))?;
                let mut bxs = rt.alloc_buffer(((*hidden).div_ceil(256) * 4).max(64))?;
                let mut bids = rt.alloc_buffer(((*top_k) * 4).max(64))?;
                let total_rows = experts * 2 * (*intermediate);
                let mut bw = rt.alloc_buffer((total_rows * (*hidden / 2)).max(64))?;
                let mut bsel = rt.alloc_buffer((total_rows * (*hidden / 16)).max(64))?;
                let mut bsc = rt.alloc_buffer((total_rows * 4).max(64))?;
                let out_buf = rt.alloc_buffer(((*top_k) * (*intermediate) * out_eb).max(64))?;
                fill_deterministic_bytes(bx.as_bytes_mut(), 0x501, 0);
                fill_f32_buf(bxs.as_bytes_mut(), |i| 0.01 + (i % 5) as f32 * 0.002);
                fill_u32_buf(bids.as_bytes_mut(), |i| (i % experts) as u32);
                fill_deterministic_bytes(bw.as_bytes_mut(), 0x502, 0);
                fill_deterministic_bytes(bsel.as_bytes_mut(), 0x503, 0);
                fill_f32_buf(bsc.as_bytes_mut(), |i| 0.02 + (i % 7) as f32 * 0.002);
                let params = [
                    (*hidden as u32).to_le_bytes(),
                    (*intermediate as u32).to_le_bytes(),
                ]
                .concat();
                Ok(Some(MetalSyntheticLaunch {
                    buffers: vec![bx, bxs, bids, bw, bsel, bsc, lut_buf, out_buf],
                    params,
                    grid,
                    block,
                    out_buf_idx: 7,
                    check_bytes: ((*top_k) * (*intermediate) * out_eb).min(64 * 1024),
                }))
            }
        }
        KernelBody::TileProgram(tp) => {
            let width = tp.static_width().unwrap_or(2048);
            let rows = ctx.batch.max(4);
            let groups = 4usize;
            let total_elems = (rows * width).max(4096);
            let mut buffers = Vec::new();
            let mut out_buf_idx = 0usize;
            let mut out_bytes = 64usize;
            let mut params = Vec::new();
            let mut seed_idx = 0u32;

            let push_aligned = |dst: &mut Vec<u8>, align: usize, bytes: &[u8]| {
                while !dst.len().is_multiple_of(align) {
                    dst.push(0);
                }
                dst.extend_from_slice(bytes);
            };

            for p in &tp.params {
                match p {
                    TileParam::Buffer {
                        name,
                        encoding,
                        read_only,
                        ..
                    } => {
                        let elem_bytes = encoding.payload_bits().div_ceil(8).max(1);
                        let n_elems = match &tp.domain {
                            TileDomain::ElementParallel { .. } => total_elems,
                            TileDomain::GroupRowParallel { .. }
                            | TileDomain::RowParallel { .. }
                            | TileDomain::WarpRowParallel { .. } => rows * groups * width,
                        };
                        let buf_bytes = (n_elems * elem_bytes).max(256);
                        let mut buf = rt.alloc_buffer(buf_bytes)?;
                        let lower = name.to_ascii_lowercase();
                        if !*read_only {
                            out_buf_idx = buffers.len();
                            out_bytes = buf_bytes;
                        }
                        if lower.contains("id")
                            || matches!(encoding, QuantEncoding::I32 | QuantEncoding::U32)
                        {
                            fill_u32_buf(buf.as_bytes_mut(), |i| (i % groups.max(1)) as u32);
                        } else if matches!(encoding, QuantEncoding::F32) {
                            fill_f32_buf(buf.as_bytes_mut(), |i| {
                                (((i + seed_idx as usize * 7) % 19) as f32 - 9.0) * 0.05
                            });
                        } else if matches!(encoding, QuantEncoding::F16) {
                            fill_f16_buf(buf.as_bytes_mut(), |i| {
                                (((i + seed_idx as usize * 5) % 17) as f32 - 8.0) * 0.05
                            });
                        } else if matches!(encoding, QuantEncoding::Bf16) {
                            fill_bf16_buf(buf.as_bytes_mut(), |i| {
                                (((i + seed_idx as usize * 11) % 23) as f32 - 11.0) * 0.04
                            });
                        } else {
                            fill_deterministic_bytes(
                                buf.as_bytes_mut(),
                                0x600 + u64::from(seed_idx),
                                0,
                            );
                        }
                        seed_idx += 1;
                        buffers.push(buf);
                    }
                    TileParam::Scalar { name, encoding } => {
                        let lower = name.to_ascii_lowercase();
                        let val_usize = match lower.as_str() {
                            "hidden" | "k" | "cols" | "width" | "dim" | "d" | "n" => width,
                            "rows" | "m" | "num_rows" | "num_tokens" => rows,
                            "streams" | "groups" | "num_groups" | "heads" | "num_heads" => groups,
                            "num_elems" | "count" | "total" | "total_elems" => total_elems,
                            "pdl_active" => 0,
                            _ => 4,
                        };
                        match encoding {
                            QuantEncoding::F32 | QuantEncoding::F64 => {
                                let fv: f32 = if lower.contains("eps") {
                                    1e-6
                                } else if lower.contains("scale") {
                                    0.125
                                } else {
                                    1.0
                                };
                                push_aligned(&mut params, 4, &fv.to_le_bytes());
                            }
                            QuantEncoding::I64 => {
                                let v = i64::try_from(val_usize).unwrap_or(i64::MAX);
                                push_aligned(&mut params, 8, &v.to_le_bytes());
                            }
                            QuantEncoding::U64 => {
                                push_aligned(&mut params, 8, &(val_usize as u64).to_le_bytes());
                            }
                            QuantEncoding::U32 => {
                                push_aligned(&mut params, 4, &(val_usize as u32).to_le_bytes());
                            }
                            QuantEncoding::U16 => {
                                push_aligned(&mut params, 2, &(val_usize as u16).to_le_bytes());
                            }
                            QuantEncoding::U8 | QuantEncoding::Int8 => {
                                push_aligned(&mut params, 1, &[val_usize as u8]);
                            }
                            _ => {
                                let v = i32::try_from(val_usize).unwrap_or(i32::MAX);
                                push_aligned(&mut params, 4, &v.to_le_bytes());
                            }
                        }
                    }
                }
            }
            let dyn_grid = match &tp.domain {
                TileDomain::RowParallel { .. } => [rows as u32, 1, 1],
                TileDomain::WarpRowParallel { .. } => {
                    [(rows as u32).div_ceil((block[0] / 32).max(1)).max(1), 1, 1]
                }
                TileDomain::GroupRowParallel { .. } => [rows as u32, groups as u32, 1],
                TileDomain::ElementParallel { .. } => [
                    (total_elems as u32).div_ceil(block[0].max(32) * 4).max(1),
                    1,
                    1,
                ],
            };
            Ok(Some(MetalSyntheticLaunch {
                buffers,
                params,
                grid: dyn_grid,
                block,
                out_buf_idx,
                check_bytes: out_bytes.min(64 * 1024),
            }))
        }
        KernelBody::ScalarKernel(sk) => {
            let width = sk.static_width().unwrap_or(2048);
            let rows = ctx.batch.max(4);
            let total_elems = (rows * width).max(4096);
            let mut buffers = Vec::new();
            let mut out_buf_idx = 0usize;
            let mut out_bytes = 64usize;
            let mut params = Vec::new();
            let mut seed_idx = 0u32;

            let push_aligned = |dst: &mut Vec<u8>, align: usize, bytes: &[u8]| {
                while !dst.len().is_multiple_of(align) {
                    dst.push(0);
                }
                dst.extend_from_slice(bytes);
            };

            for p in &sk.params {
                match p {
                    TileParam::Buffer {
                        name,
                        encoding,
                        read_only,
                        ..
                    } => {
                        let elem_bytes = encoding.payload_bits().div_ceil(8).max(1);
                        let n_elems = match &sk.domain {
                            laminar_core::dsl::ScalarDomain::Map { .. } => total_elems,
                            laminar_core::dsl::ScalarDomain::ReduceRows { .. } => rows * width,
                        };
                        let buf_bytes = (n_elems * elem_bytes).max(256);
                        let mut buf = rt.alloc_buffer(buf_bytes)?;
                        let lower = name.to_ascii_lowercase();
                        if !*read_only {
                            out_buf_idx = buffers.len();
                            out_bytes = buf_bytes;
                        }
                        if lower.contains("id")
                            || matches!(encoding, QuantEncoding::I32 | QuantEncoding::U32)
                        {
                            fill_u32_buf(buf.as_bytes_mut(), |i| (i % width.max(1)) as u32);
                        } else if matches!(encoding, QuantEncoding::F32) {
                            fill_f32_buf(buf.as_bytes_mut(), |i| {
                                (((i + seed_idx as usize * 7) % 19) as f32 - 9.0) * 0.05
                            });
                        } else if matches!(encoding, QuantEncoding::F16) {
                            fill_f16_buf(buf.as_bytes_mut(), |i| {
                                (((i + seed_idx as usize * 5) % 17) as f32 - 8.0) * 0.05
                            });
                        } else if matches!(encoding, QuantEncoding::Bf16) {
                            fill_bf16_buf(buf.as_bytes_mut(), |i| {
                                (((i + seed_idx as usize * 11) % 23) as f32 - 11.0) * 0.04
                            });
                        } else {
                            fill_deterministic_bytes(
                                buf.as_bytes_mut(),
                                0x600 + u64::from(seed_idx),
                                0,
                            );
                        }
                        seed_idx += 1;
                        buffers.push(buf);
                    }
                    TileParam::Scalar { name, encoding } => {
                        let lower = name.to_ascii_lowercase();
                        let val_usize = match lower.as_str() {
                            "hidden" | "k" | "cols" | "width" | "dim" | "d" | "n" => width,
                            "rows" | "m" | "num_rows" | "num_tokens" => rows,
                            "n_elems" | "num_elems" | "count" | "total" | "total_elems" => {
                                total_elems
                            }
                            "pdl_active" => 0,
                            _ => 1,
                        };
                        match encoding {
                            QuantEncoding::F32 | QuantEncoding::F64 => {
                                let fv: f32 = if lower.contains("eps") {
                                    1e-6
                                } else if lower.contains("scale") {
                                    0.125
                                } else {
                                    1.0
                                };
                                push_aligned(&mut params, 4, &fv.to_le_bytes());
                            }
                            QuantEncoding::I64 => {
                                let v = i64::try_from(val_usize).unwrap_or(i64::MAX);
                                push_aligned(&mut params, 8, &v.to_le_bytes());
                            }
                            QuantEncoding::U64 => {
                                push_aligned(&mut params, 8, &(val_usize as u64).to_le_bytes());
                            }
                            QuantEncoding::U32 => {
                                push_aligned(&mut params, 4, &(val_usize as u32).to_le_bytes());
                            }
                            QuantEncoding::U16 => {
                                push_aligned(&mut params, 2, &(val_usize as u16).to_le_bytes());
                            }
                            QuantEncoding::U8 | QuantEncoding::Int8 => {
                                push_aligned(&mut params, 1, &[val_usize as u8]);
                            }
                            _ => {
                                let v = i32::try_from(val_usize).unwrap_or(i32::MAX);
                                push_aligned(&mut params, 4, &v.to_le_bytes());
                            }
                        }
                    }
                }
            }
            let dyn_grid = match &sk.domain {
                laminar_core::dsl::ScalarDomain::ReduceRows { .. } => [rows as u32, 1, 1],
                laminar_core::dsl::ScalarDomain::Map { .. } => {
                    [(total_elems as u32).div_ceil(block[0].max(32)).max(1), 1, 1]
                }
            };
            Ok(Some(MetalSyntheticLaunch {
                buffers,
                params,
                grid: dyn_grid,
                block,
                out_buf_idx,
                check_bytes: out_bytes.min(64 * 1024),
            }))
        }
        KernelBody::Contract(spec) => {
            let full_params = spec.full_cuda_params();
            let (m_dim, n_dim, k_dim, top_k_dim) = match spec.geometry {
                ContractGeometry::DenseGemv { m, k } => (m, m, k, 1usize),
                ContractGeometry::GroupedMoeGateUp {
                    hidden,
                    intermediate,
                    top_k,
                }
                | ContractGeometry::GroupedMoeAbsVqW1 {
                    hidden,
                    intermediate,
                    top_k,
                    ..
                } => (intermediate, intermediate, hidden, top_k),
                ContractGeometry::GroupedMoeDownCombine {
                    hidden,
                    intermediate,
                    top_k,
                }
                | ContractGeometry::GroupedMoeAbsVqW2Combine {
                    hidden,
                    intermediate,
                    top_k,
                    ..
                } => (hidden, hidden, intermediate, top_k),
                ContractGeometry::TiledGemm { m, n, k } => (m.min(64), n, k, 1usize),
                ContractGeometry::Conv2d {
                    in_ch,
                    out_ch,
                    in_h,
                    in_w,
                    kernel_h,
                    kernel_w,
                    stride,
                    pad,
                    ..
                } => {
                    let oh = (in_h + 2 * pad).saturating_sub(kernel_h) / stride.max(1) + 1;
                    let ow = (in_w + 2 * pad).saturating_sub(kernel_w) / stride.max(1) + 1;
                    (
                        (oh * ow).min(64),
                        out_ch,
                        kernel_h * kernel_w * in_ch,
                        1usize,
                    )
                }
            };
            let experts = top_k_dim.max(8);
            let mut buffers = Vec::new();
            let mut out_buf_idx = 0usize;
            let mut out_bytes = 64usize;
            let mut params = Vec::new();
            let mut seed_idx = 0u32;

            for p in &full_params {
                match p {
                    TileParam::Buffer {
                        name,
                        encoding,
                        read_only,
                        ..
                    } => {
                        let lower = name.to_ascii_lowercase();
                        let eb = encoding.payload_bits().div_ceil(8).max(1);
                        let buf_bytes = if lower.contains("topk_ids")
                            || lower.contains("expert_ids")
                            || lower.contains("topk_w")
                            || lower.contains("expert_w")
                        {
                            (top_k_dim * 4).max(64)
                        } else if !*read_only {
                            let elems = match spec.geometry {
                                ContractGeometry::GroupedMoeGateUp {
                                    intermediate,
                                    top_k,
                                    ..
                                }
                                | ContractGeometry::GroupedMoeAbsVqW1 {
                                    intermediate,
                                    top_k,
                                    ..
                                } => top_k * intermediate,
                                ContractGeometry::TiledGemm { .. }
                                | ContractGeometry::Conv2d { .. } => m_dim * n_dim,
                                _ => m_dim,
                            };
                            (elems * eb).max(256)
                        } else if lower == "x"
                            || lower == "mid"
                            || lower == "a"
                            || lower == "latent_rot"
                            || lower == "hidden_rot"
                        {
                            let elems = match spec.geometry {
                                ContractGeometry::GroupedMoeDownCombine {
                                    intermediate,
                                    top_k,
                                    ..
                                }
                                | ContractGeometry::GroupedMoeAbsVqW2Combine {
                                    intermediate,
                                    top_k,
                                    ..
                                } => top_k * intermediate,
                                ContractGeometry::TiledGemm { .. } => m_dim * k_dim,
                                ContractGeometry::Conv2d {
                                    in_h, in_w, in_ch, ..
                                } => in_h * in_w * in_ch,
                                _ => k_dim,
                            };
                            (elems * eb).max(256)
                        } else if lower.contains("s2")
                            || lower.contains("outer")
                            || lower.contains("shared_gate")
                        {
                            let rows = match spec.geometry {
                                ContractGeometry::GroupedMoeGateUp { .. }
                                | ContractGeometry::GroupedMoeDownCombine { .. }
                                | ContractGeometry::GroupedMoeAbsVqW1 { .. }
                                | ContractGeometry::GroupedMoeAbsVqW2Combine { .. } => {
                                    experts * m_dim
                                }
                                _ => m_dim,
                            };
                            (rows * 4).max(256)
                        } else if lower.ends_with("_s") || lower.contains("scale") {
                            let rows = match spec.geometry {
                                ContractGeometry::GroupedMoeGateUp { .. }
                                | ContractGeometry::GroupedMoeDownCombine { .. }
                                | ContractGeometry::GroupedMoeAbsVqW1 { .. }
                                | ContractGeometry::GroupedMoeAbsVqW2Combine { .. } => {
                                    experts * m_dim
                                }
                                _ => m_dim,
                            };
                            (rows * k_dim.div_ceil(16) * eb.max(2)).max(256)
                        } else if lower == "residual" || lower == "bias" || lower == "shared_out" {
                            (m_dim * eb).max(256)
                        } else {
                            // Weight matrix buffer
                            let rows = match spec.geometry {
                                ContractGeometry::GroupedMoeGateUp { .. }
                                | ContractGeometry::GroupedMoeDownCombine { .. }
                                | ContractGeometry::GroupedMoeAbsVqW1 { .. }
                                | ContractGeometry::GroupedMoeAbsVqW2Combine { .. } => {
                                    experts * m_dim
                                }
                                ContractGeometry::TiledGemm { .. }
                                | ContractGeometry::Conv2d { .. } => n_dim,
                                ContractGeometry::DenseGemv { .. } => m_dim,
                            };
                            (rows * k_dim * encoding.payload_bits())
                                .div_ceil(8)
                                .max(256)
                        };

                        let mut buf = rt.alloc_buffer(buf_bytes)?;
                        if !*read_only {
                            out_buf_idx = buffers.len();
                            out_bytes = buf_bytes;
                        }
                        if lower.contains("topk_ids") || lower.contains("expert_ids") {
                            fill_u32_buf(buf.as_bytes_mut(), |i| (i % experts) as u32);
                        } else if lower.contains("s2")
                            || lower.contains("outer")
                            || lower.contains("topk_w")
                            || lower.contains("shared_gate")
                        {
                            fill_f32_buf(buf.as_bytes_mut(), |i| 0.05 + (i % 7) as f32 * 0.01);
                        } else if matches!(encoding, QuantEncoding::Bf16) {
                            fill_bf16_buf(buf.as_bytes_mut(), |i| {
                                (((i + seed_idx as usize * 13) % 23) as f32 - 11.0) * 0.04
                            });
                        } else if matches!(encoding, QuantEncoding::F16) {
                            fill_f16_buf(buf.as_bytes_mut(), |i| {
                                (((i + seed_idx as usize * 9) % 19) as f32 - 9.0) * 0.04
                            });
                        } else if matches!(encoding, QuantEncoding::F32) {
                            fill_f32_buf(buf.as_bytes_mut(), |i| {
                                (((i + seed_idx as usize * 7) % 19) as f32 - 9.0) * 0.04
                            });
                        } else {
                            fill_deterministic_bytes(
                                buf.as_bytes_mut(),
                                0x700 + u64::from(seed_idx),
                                u8::from(lower.ends_with("_s") || lower.contains("scale")),
                            );
                        }
                        seed_idx += 1;
                        buffers.push(buf);
                    }
                    TileParam::Scalar { name, encoding } => {
                        if name == "pdl_active" {
                            continue;
                        }
                        let lower = name.to_ascii_lowercase();
                        if matches!(encoding, QuantEncoding::F32) {
                            params.extend_from_slice(&1.0f32.to_le_bytes());
                        } else {
                            let val = match lower.as_str() {
                                "m" => m_dim,
                                "n" => n_dim,
                                "k" | "hidden" => k_dim,
                                "inter" | "intermediate" => match spec.geometry {
                                    ContractGeometry::GroupedMoeGateUp { intermediate, .. }
                                    | ContractGeometry::GroupedMoeDownCombine {
                                        intermediate,
                                        ..
                                    } => intermediate,
                                    _ => m_dim,
                                },
                                "topk" | "top_k" => top_k_dim,
                                "latent_dim" => match spec.geometry {
                                    ContractGeometry::GroupedMoeAbsVqW1 { hidden, .. }
                                    | ContractGeometry::GroupedMoeAbsVqW2Combine {
                                        hidden, ..
                                    } => hidden,
                                    _ => k_dim,
                                },
                                "hidden_dim" => match spec.geometry {
                                    ContractGeometry::GroupedMoeAbsVqW1 {
                                        intermediate, ..
                                    }
                                    | ContractGeometry::GroupedMoeAbsVqW2Combine {
                                        intermediate,
                                        ..
                                    } => intermediate,
                                    _ => m_dim,
                                },
                                "group_shift" => 6,
                                _ => 1,
                            };
                            params.extend_from_slice(&(val as u32).to_le_bytes());
                        }
                    }
                }
            }
            Ok(Some(MetalSyntheticLaunch {
                buffers,
                params,
                grid,
                block,
                out_buf_idx,
                check_bytes: out_bytes.min(64 * 1024),
            }))
        }
        KernelBody::TiledGemmDesc(spec) => {
            let full_params = spec.full_cuda_params();
            let m_dim = spec.m.clamp(16, 128);
            let n_dim = spec.n.clamp(16, 512);
            let k_dim = spec.k.clamp(32, 512);
            let mut buffers = Vec::new();
            let mut out_buf_idx = 0usize;
            let mut out_bytes = 64usize;
            let mut params = Vec::new();
            let mut seed_idx = 0u32;

            for p in &full_params {
                match p {
                    TileParam::Buffer {
                        name,
                        encoding,
                        read_only,
                        ..
                    } => {
                        let lower = name.to_ascii_lowercase();
                        let eb = encoding.payload_bits().div_ceil(8).max(1);
                        let buf_bytes = if !*read_only {
                            (m_dim * n_dim * eb).max(256)
                        } else if lower == "a" || lower == "x_q" {
                            (m_dim * k_dim * encoding.payload_bits())
                                .div_ceil(8)
                                .max(256)
                        } else if lower == "b" || lower == "w_q" {
                            (n_dim * k_dim * encoding.payload_bits())
                                .div_ceil(8)
                                .max(256)
                        } else if lower == "x_scale" {
                            (m_dim * 4).max(256)
                        } else if lower == "w_scale" || lower == "bias" || lower == "out_scale" {
                            (n_dim * eb.max(4)).max(256)
                        } else if lower.contains("scale") || lower.ends_with("_s") {
                            (n_dim * k_dim.div_ceil(16) * eb.max(2)).max(256)
                        } else {
                            (n_dim * m_dim * eb).max(256)
                        };
                        let mut buf = rt.alloc_buffer(buf_bytes)?;
                        if !*read_only {
                            out_buf_idx = buffers.len();
                            out_bytes = buf_bytes;
                        }
                        if lower.contains("scale") {
                            fill_f32_buf(buf.as_bytes_mut(), |i| 0.02 + (i % 7) as f32 * 0.005);
                        } else if matches!(encoding, QuantEncoding::Bf16) {
                            fill_bf16_buf(buf.as_bytes_mut(), |i| {
                                (((i + seed_idx as usize * 13) % 23) as f32 - 11.0) * 0.04
                            });
                        } else if matches!(encoding, QuantEncoding::F16) {
                            fill_f16_buf(buf.as_bytes_mut(), |i| {
                                (((i + seed_idx as usize * 9) % 19) as f32 - 9.0) * 0.04
                            });
                        } else if matches!(encoding, QuantEncoding::F32) {
                            fill_f32_buf(buf.as_bytes_mut(), |i| {
                                (((i + seed_idx as usize * 7) % 19) as f32 - 9.0) * 0.04
                            });
                        } else {
                            fill_deterministic_bytes(
                                buf.as_bytes_mut(),
                                0x800 + u64::from(seed_idx),
                                u8::from(lower.ends_with("_s")),
                            );
                        }
                        seed_idx += 1;
                        buffers.push(buf);
                    }
                    TileParam::Scalar { name, encoding } => {
                        let lower = name.to_ascii_lowercase();
                        if matches!(encoding, QuantEncoding::F32) {
                            params.extend_from_slice(&1.0f32.to_le_bytes());
                        } else {
                            let val = match lower.as_str() {
                                "m" => m_dim,
                                "n" => n_dim,
                                "k" => k_dim,
                                _ => 1,
                            };
                            params.extend_from_slice(&(val as u32).to_le_bytes());
                        }
                    }
                }
            }
            let bm = program.schedule.tile_m.max(16);
            let bn = program.schedule.tile_n.max(16);
            let dyn_grid = [
                (n_dim as u32).div_ceil(bn).max(1),
                (m_dim as u32).div_ceil(bm).max(1),
                1,
            ];
            Ok(Some(MetalSyntheticLaunch {
                buffers,
                params,
                grid: dyn_grid,
                block,
                out_buf_idx,
                check_bytes: out_bytes.min(64 * 1024),
            }))
        }
        KernelBody::Scan(spec) => {
            let rows_dim = spec.nominal_rows.clamp(4, 16);
            let ch_dim = spec.nominal_channels.clamp(256, 6144);
            let st_len = spec.state_len().max(1);
            let k_sz = spec.kernel_size.max(1);
            let mut buffers = Vec::new();
            let mut out_buf_idx = 0usize;
            let mut out_bytes = 64usize;
            let mut params = Vec::new();
            let mut seed_idx = 0u32;

            for p in &spec.params {
                match p {
                    TileParam::Buffer {
                        name,
                        encoding,
                        read_only,
                        ..
                    } => {
                        let eb = encoding.payload_bits().div_ceil(8).max(1);
                        let elems = if spec.weight_buf.as_deref() == Some(name.as_str()) {
                            ch_dim * k_sz
                        } else if spec.state_buf.as_deref() == Some(name.as_str()) {
                            st_len * ch_dim
                        } else if spec.hist_buf.as_deref() == Some(name.as_str()) {
                            rows_dim * st_len * ch_dim
                        } else {
                            rows_dim * ch_dim
                        };
                        let buf_bytes = (elems * eb).max(256);
                        let mut buf = rt.alloc_buffer(buf_bytes)?;
                        if spec.output_buf.as_deref() == Some(name.as_str())
                            || (!*read_only && out_bytes == 64)
                        {
                            out_buf_idx = buffers.len();
                            out_bytes = buf_bytes;
                        }
                        if matches!(encoding, QuantEncoding::Bf16) {
                            fill_bf16_buf(buf.as_bytes_mut(), |i| {
                                (((i + seed_idx as usize * 11) % 23) as f32 - 11.0) * 0.04
                            });
                        } else if matches!(encoding, QuantEncoding::F16) {
                            fill_f16_buf(buf.as_bytes_mut(), |i| {
                                (((i + seed_idx as usize * 7) % 19) as f32 - 9.0) * 0.04
                            });
                        } else if matches!(encoding, QuantEncoding::F32) {
                            fill_f32_buf(buf.as_bytes_mut(), |i| {
                                0.5 + (((i + seed_idx as usize * 5) % 17) as f32 - 8.0) * 0.03
                            });
                        } else {
                            fill_deterministic_bytes(
                                buf.as_bytes_mut(),
                                0x900 + u64::from(seed_idx),
                                0,
                            );
                        }
                        seed_idx += 1;
                        buffers.push(buf);
                    }
                    TileParam::Scalar { name, encoding } => {
                        let lower = name.to_ascii_lowercase();
                        let val = if name == &spec.channels_param {
                            ch_dim
                        } else if spec.rows_param.as_deref() == Some(name.as_str())
                            || lower == "batch"
                        {
                            rows_dim
                        } else {
                            4
                        };
                        if matches!(encoding, QuantEncoding::F32) {
                            params.extend_from_slice(&1.0f32.to_le_bytes());
                        } else {
                            let val_i32 = i32::try_from(val).unwrap_or(i32::MAX);
                            params.extend_from_slice(&val_i32.to_le_bytes());
                        }
                    }
                }
            }
            let dyn_grid = [(ch_dim as u32).div_ceil(block[0].max(32)).max(1), 1, 1];
            Ok(Some(MetalSyntheticLaunch {
                buffers,
                params,
                grid: dyn_grid,
                block,
                out_buf_idx,
                check_bytes: out_bytes.min(64 * 1024),
            }))
        }
        _ => Ok(None),
    }
}

/// Generates candidate `(program, params, is_default)` schedules for Metal autotuning.
#[expect(
    clippy::too_many_lines,
    reason = "Generates Apple Silicon schedule sweeps across all structured, TileProgram, and Contract bodies."
)]
fn metal_autotune_candidates(
    program: &KernelProgram,
    target: &TargetSpec,
    cfg: &AutotuneConfig,
) -> Vec<(KernelProgram, BTreeMap<String, TuneValue>, bool)> {
    let mut out = Vec::new();
    let baseline = program.adapted_for(TargetArch::Metal);
    out.push((baseline.clone(), BTreeMap::new(), true));

    if program.tune_space.is_some() {
        let report = auto_schedule_with_context(program, target, cfg.top_k, cfg.cost_context);
        for cand in report
            .candidates
            .into_iter()
            .take(cfg.top_k.saturating_sub(1))
        {
            let adapted = apply_tune_point(program, &cand.params, target);
            if adapted.schedule != baseline.schedule && adapted.validate(TargetArch::Metal).is_ok()
            {
                out.push((adapted, cand.params, false));
            }
        }
        return out;
    }

    // Default Apple Silicon schedule sweep when the `.lam` kernel has no explicit `tune { ... }` block.
    match &baseline.body {
        KernelBody::QuantGemv { .. }
        | KernelBody::SwiGluFused { .. }
        | KernelBody::MoeCombine { .. }
        | KernelBody::Hint4XlMoe { .. } => {
            for &threads in &[64u32, 128, 256] {
                for &rps in &[1u32, 2, 4] {
                    if out.len() >= cfg.top_k {
                        break;
                    }
                    let mut p = baseline.clone();
                    p.schedule.block_threads = threads;
                    p.schedule.rows_per_warp = rps;
                    if p.schedule != baseline.schedule && p.validate(TargetArch::Metal).is_ok() {
                        let mut kv = BTreeMap::new();
                        kv.insert("threads".to_owned(), TuneValue::Int(i64::from(threads)));
                        kv.insert("rows_per_warp".to_owned(), TuneValue::Int(i64::from(rps)));
                        out.push((p, kv, false));
                    }
                }
            }
        }
        KernelBody::AttentionDecode {
            num_q_heads,
            num_kv_heads,
            ..
        } => {
            let gqa = (*num_q_heads / (*num_kv_heads).max(1)).max(1) as u32;
            let mut thread_opts = vec![64u32, 128, 256];
            let ideal_t = gqa * 32;
            if (32..=512).contains(&ideal_t) && !thread_opts.contains(&ideal_t) {
                thread_opts.push(ideal_t);
            }
            for threads in thread_opts {
                if out.len() >= cfg.top_k {
                    break;
                }
                let mut p = baseline.clone();
                p.schedule.block_threads = threads;
                if p.schedule != baseline.schedule && p.validate(TargetArch::Metal).is_ok() {
                    let mut kv = BTreeMap::new();
                    kv.insert("threads".to_owned(), TuneValue::Int(i64::from(threads)));
                    out.push((p, kv, false));
                }
            }
        }
        KernelBody::RecurrentGdnStep { .. } => {
            for &threads in &[64u32, 128, 256] {
                if out.len() >= cfg.top_k {
                    break;
                }
                let mut p = baseline.clone();
                p.schedule.block_threads = threads;
                if p.schedule != baseline.schedule && p.validate(TargetArch::Metal).is_ok() {
                    let mut kv = BTreeMap::new();
                    kv.insert("threads".to_owned(), TuneValue::Int(i64::from(threads)));
                    out.push((p, kv, false));
                }
            }
        }
        KernelBody::TileProgram(_) | KernelBody::ScalarKernel(_) => {
            for &threads in &[64u32, 128, 256] {
                for &vb in &[8u32, 16] {
                    if out.len() >= cfg.top_k {
                        break;
                    }
                    let mut p = baseline.clone();
                    p.schedule.block_threads = threads;
                    p.schedule.vec_bytes = vb;
                    if p.schedule != baseline.schedule && p.validate(TargetArch::Metal).is_ok() {
                        let mut kv = BTreeMap::new();
                        kv.insert("threads".to_owned(), TuneValue::Int(i64::from(threads)));
                        kv.insert("vec_bytes".to_owned(), TuneValue::Int(i64::from(vb)));
                        out.push((p, kv, false));
                    }
                }
            }
        }
        KernelBody::Contract(spec) => {
            let rps_opts: &[u32] = match spec.geometry {
                ContractGeometry::DenseGemv { .. }
                | ContractGeometry::GroupedMoeDownCombine { .. } => &[1, 2, 4],
                ContractGeometry::GroupedMoeGateUp { .. }
                | ContractGeometry::GroupedMoeAbsVqW1 { .. }
                | ContractGeometry::GroupedMoeAbsVqW2Combine { .. }
                | ContractGeometry::TiledGemm { .. }
                | ContractGeometry::Conv2d { .. } => &[1],
            };
            for &threads in &[64u32, 128, 256] {
                for &rps in rps_opts {
                    if out.len() >= cfg.top_k {
                        break;
                    }
                    let mut p = baseline.clone();
                    p.schedule.block_threads = threads;
                    p.schedule.rows_per_warp = rps;
                    if p.schedule != baseline.schedule && p.validate(TargetArch::Metal).is_ok() {
                        let mut kv = BTreeMap::new();
                        kv.insert("threads".to_owned(), TuneValue::Int(i64::from(threads)));
                        kv.insert("rows_per_warp".to_owned(), TuneValue::Int(i64::from(rps)));
                        out.push((p, kv, false));
                    }
                }
            }
        }
        KernelBody::TiledGemmDesc(_) => {
            for &(tm, tn, tk, threads) in &[
                (32u32, 32u32, 32u32, 128u32),
                (32, 64, 32, 128),
                (64, 64, 32, 256),
                (64, 32, 32, 128),
            ] {
                if out.len() >= cfg.top_k {
                    break;
                }
                let mut p = baseline.clone();
                p.schedule.tile_m = tm;
                p.schedule.tile_n = tn;
                p.schedule.tile_k = tk;
                p.schedule.block_threads = threads;
                if p.schedule != baseline.schedule && p.validate(TargetArch::Metal).is_ok() {
                    let mut kv = BTreeMap::new();
                    kv.insert("tile_m".to_owned(), TuneValue::Int(i64::from(tm)));
                    kv.insert("tile_n".to_owned(), TuneValue::Int(i64::from(tn)));
                    kv.insert("tile_k".to_owned(), TuneValue::Int(i64::from(tk)));
                    kv.insert("threads".to_owned(), TuneValue::Int(i64::from(threads)));
                    out.push((p, kv, false));
                }
            }
        }
        KernelBody::Scan(_) => {
            for &threads in &[64u32, 128, 256, 512] {
                if out.len() >= cfg.top_k {
                    break;
                }
                let mut p = baseline.clone();
                p.schedule.block_threads = threads;
                if p.schedule != baseline.schedule && p.validate(TargetArch::Metal).is_ok() {
                    let mut kv = BTreeMap::new();
                    kv.insert("threads".to_owned(), TuneValue::Int(i64::from(threads)));
                    out.push((p, kv, false));
                }
            }
        }
        _ => {}
    }
    out
}

/// Compile-only Metal audit across top-K schedule candidates (no GPU timing).
///
/// # Errors
///
/// Returns an error if target is not `TargetArch::Metal` or candidate validation fails.
pub fn audit_metal_candidates(
    cache: &KernelCache,
    program: &KernelProgram,
    target: &TargetSpec,
    cfg: &AutotuneConfig,
) -> anyhow::Result<AutotuneReport> {
    let rt = if MetalRuntime::is_available(cache) {
        MetalRuntime::new(cache).ok()
    } else {
        None
    };
    autotune_metal_inner(rt.as_ref(), program, target, cfg, false)
}

/// Empirically compiles, audits, verifies parity, and GPU-benchmarks top-K Metal schedule
/// candidates on Apple Silicon using hardware `GPUEndTime - GPUStartTime` timestamps.
///
/// # Errors
///
/// Returns an error if target is not `TargetArch::Metal` or GPU execution fails.
pub fn autotune_metal_kernel(
    rt: &MetalRuntime,
    program: &KernelProgram,
    target: &TargetSpec,
    cfg: &AutotuneConfig,
) -> anyhow::Result<AutotuneReport> {
    autotune_metal_inner(Some(rt), program, target, cfg, true)
}

#[expect(
    clippy::too_many_lines,
    reason = "Coordinates Metal candidate expansion, live pipeline audit, baseline parity, median GPU timing, and ranking."
)]
fn autotune_metal_inner(
    rt: Option<&MetalRuntime>,
    program: &KernelProgram,
    target: &TargetSpec,
    cfg: &AutotuneConfig,
    empirical: bool,
) -> anyhow::Result<AutotuneReport> {
    ensure!(
        target.arch == TargetArch::Metal,
        "autotune_metal_kernel requires a Metal target, got {}",
        target.arch
    );

    let cands = metal_autotune_candidates(program, target, cfg);
    let mut results = Vec::with_capacity(cands.len());
    let mut oracle_bytes: Option<Vec<u8>> = None;
    let base_adapted = program.adapted_for(TargetArch::Metal);
    let base_emitted = base_adapted.emit(TargetArch::Metal)?;
    let op_kind = RecipeOpKind::from_body(&program.body);
    let weight_enc = program.body.primary_encoding().to_string();

    for (cand_prog, params, is_default) in cands {
        let cost = estimate_kernel_cost_with_context(&cand_prog, target, cfg.cost_context);
        let audit = audit_metal_program(&cand_prog, rt)?;
        let smem_bytes = audit
            .pipeline_stats
            .as_ref()
            .map_or(audit.estimated_smem_bytes, |s| {
                usize::try_from(s.static_threadgroup_memory_length).unwrap_or(0)
            });
        // Surface Apple AGX occupancy limit (`maxTotalThreadsPerThreadgroup`) as a register-pressure
        // indicator (`0` spills/stack).
        let ptxas = PtxasStats {
            registers: audit
                .pipeline_stats
                .as_ref()
                .map_or(0, |s| s.max_total_threads_per_threadgroup),
            smem_bytes,
            stack_frame_bytes: 0,
            spill_stores_bytes: 0,
            spill_loads_bytes: 0,
        };

        if !audit.passed {
            results.push(AutotuneCandidateResult {
                rank: 0,
                params,
                is_default,
                launch_grid: audit.launch_grid,
                launch_block: audit.launch_block,
                dynamic_smem_bytes: smem_bytes,
                ptx_compiler: None,
                predicted_us: cost.predicted_us,
                measured_us: None,
                prediction_error_pct: None,
                achieved_bw_gbs: None,
                achieved_tflops: None,
                speedup_vs_default: None,
                ptxas,
                audit: None,
                parity: None,
                rejected_reason: Some(audit.violations.join("; ")),
            });
            continue;
        }

        let mut measured_us = None;
        let mut pred_err = None;
        let mut bw_gbs = None;
        let mut tflops = None;
        let mut rejected_reason = None;

        if empirical && let Some(metal_rt) = rt {
            let emitted = cand_prog.emit(TargetArch::Metal)?;
            if let Some(launch) = build_synthetic_metal_launch(
                metal_rt,
                &cand_prog,
                emitted.launch_grid,
                emitted.launch_block,
                &cfg.cost_context,
            )? {
                let lib = metal_rt
                    .compile_library(&emitted.source)
                    .context("Metal library compile failed during autotune")?;
                let pipe = metal_rt.library_pipeline(&lib, &emitted.entry_symbol)?;
                let buf_refs: Vec<&MetalBuffer> = launch.buffers.iter().collect();

                // Baseline-as-oracle parity verification across competing schedules.
                if cfg.verify_parity {
                    metal_rt.dispatch_device_buffers(
                        &pipe,
                        &buf_refs,
                        &launch.params,
                        launch.grid,
                        launch.block,
                        1,
                    )?;
                    let got = launch.buffers[launch.out_buf_idx].as_bytes()[..launch.check_bytes]
                        .to_vec();
                    if let Some(ref expected) = oracle_bytes {
                        // Compare float/bf16 outputs with generous FP-reassociation tolerance.
                        let mut max_diff = 0.0f32;
                        let is_f32_out = metal_output_is_f32(&cand_prog);
                        if is_f32_out && got.len() == expected.len() {
                            for (a, b) in got
                                .as_chunks::<4>()
                                .0
                                .iter()
                                .zip(expected.as_chunks::<4>().0.iter())
                            {
                                let fa = f32::from_le_bytes(*a);
                                let fb = f32::from_le_bytes(*b);
                                if fa.is_nan() != fb.is_nan() {
                                    max_diff = f32::INFINITY;
                                    break;
                                }
                                max_diff = max_diff.max((fa - fb).abs());
                            }
                        } else if got.len() == expected.len() {
                            for (a, b) in got
                                .as_chunks::<2>()
                                .0
                                .iter()
                                .zip(expected.as_chunks::<2>().0.iter())
                            {
                                let fa = f32::from_bits(u32::from(u16::from_le_bytes(*a)) << 16);
                                let fb = f32::from_bits(u32::from(u16::from_le_bytes(*b)) << 16);
                                if fa.is_nan() != fb.is_nan() {
                                    max_diff = f32::INFINITY;
                                    break;
                                }
                                max_diff = max_diff.max((fa - fb).abs());
                            }
                        }
                        if max_diff > 0.1 || max_diff.is_nan() {
                            rejected_reason = Some(format!(
                                "parity mismatch vs baseline oracle (max_diff={max_diff:.4})"
                            ));
                        }
                    } else {
                        oracle_bytes = Some(got);
                    }
                }

                if rejected_reason.is_none() {
                    // Warm up Apple Silicon GPU DVFS clocks (~20 ms of compute) so small kernels
                    // measure steady-state turbo throughput rather than idle P-state clocks.
                    let warmup_iters = u32::try_from(cfg.warmup.max(40)).unwrap_or(40);
                    let mut warm_secs = 0.0f64;
                    for _ in 0..8 {
                        warm_secs += metal_rt.dispatch_device_buffers(
                            &pipe,
                            &buf_refs,
                            &launch.params,
                            launch.grid,
                            launch.block,
                            warmup_iters,
                        )?;
                        if warm_secs >= 0.020 {
                            break;
                        }
                    }
                    let rounds = cfg.timing_rounds.max(1);
                    let iters_per_round = u32::try_from((cfg.iters / rounds).max(20)).unwrap_or(20);
                    let mut samples_us = Vec::with_capacity(rounds);
                    for _ in 0..rounds {
                        let secs = metal_rt.dispatch_device_buffers(
                            &pipe,
                            &buf_refs,
                            &launch.params,
                            launch.grid,
                            launch.block,
                            iters_per_round,
                        )?;
                        samples_us.push((secs / f64::from(iters_per_round)) * 1e6);
                    }
                    samples_us.sort_by(f64::total_cmp);
                    let med_us = samples_us[samples_us.len() / 2];
                    measured_us = Some(med_us);
                    if cost.predicted_us > 0.0 {
                        pred_err = Some((cost.predicted_us - med_us) / med_us.max(1e-6) * 100.0);
                    }
                    if med_us > 0.0 {
                        let secs = med_us * 1e-6;
                        bw_gbs = Some((cost.bytes_read + cost.bytes_written) as f64 / secs / 1e9);
                        tflops = Some(cost.flops as f64 / secs / 1e12);
                    }
                }
            }
        }

        results.push(AutotuneCandidateResult {
            rank: 0,
            params,
            is_default,
            launch_grid: audit.launch_grid,
            launch_block: audit.launch_block,
            dynamic_smem_bytes: smem_bytes,
            ptx_compiler: None,
            predicted_us: cost.predicted_us,
            measured_us,
            prediction_error_pct: pred_err,
            achieved_bw_gbs: bw_gbs,
            achieved_tflops: tflops,
            speedup_vs_default: None,
            ptxas,
            audit: None,
            parity: None,
            rejected_reason,
        });
    }

    let default_us = results
        .iter()
        .find(|r| r.is_default)
        .and_then(|r| r.measured_us);
    if let Some(def_us) = default_us {
        for r in &mut results {
            if let Some(m) = r.measured_us
                && m > 0.0
            {
                r.speedup_vs_default = Some(def_us / m);
            }
        }
    }

    // Sort valid candidates by ascending measured_us (or predicted_us in compile-only mode).
    results.sort_by(|a, b| {
        let a_ok = a.rejected_reason.is_none();
        let b_ok = b.rejected_reason.is_none();
        b_ok.cmp(&a_ok).then_with(|| {
            let ka = a.measured_us.unwrap_or(a.predicted_us);
            let kb = b.measured_us.unwrap_or(b.predicted_us);
            ka.total_cmp(&kb)
        })
    });

    let mut next_rank = 1usize;
    let mut best_override = None;
    for r in &mut results {
        if r.rejected_reason.is_none() {
            r.rank = next_rank;
            if next_rank == 1 {
                let best_prog = if r.params.is_empty() {
                    base_adapted.clone()
                } else {
                    apply_tune_point(&base_adapted, &r.params, target)
                };
                best_override = Some(schedule_override_from_program(&best_prog));
            }
            next_rank += 1;
        }
    }

    Ok(AutotuneReport {
        kernel_name: base_adapted.name,
        entry_symbol: base_emitted.entry_symbol,
        target_id: target.id.clone(),
        target_arch: target.arch.to_string(),
        op_kind,
        weight_enc,
        cache_hit: false,
        empirical: empirical && rt.is_some(),
        candidates: results,
        best_override,
    })
}

fn metal_output_is_f32(prog: &KernelProgram) -> bool {
    match &prog.body {
        KernelBody::AttentionDecode { .. } | KernelBody::RecurrentGdnStep { .. } => true,
        KernelBody::MoeCombine { .. } => !prog.epilogue.iter().any(|e| {
            matches!(
                e,
                laminar_core::dsl::EpilogueOp::QuantizeOut(QuantEncoding::Bf16)
            )
        }),
        KernelBody::Contract(c) => c.out_enc == QuantEncoding::F32,
        KernelBody::TiledGemmDesc(tg) => tg.out_enc == QuantEncoding::F32,
        KernelBody::Scan(sc) => sc.output_encoding() == QuantEncoding::F32,
        KernelBody::AttentionDesc(a) => a.output_encoding() == QuantEncoding::F32,
        KernelBody::DflashDesc(d) => d.output_encoding() == QuantEncoding::F32,
        KernelBody::UtilityDesc(u) => u.output_encoding() == QuantEncoding::F32,
        KernelBody::MoeDesc(m) => m.output_encoding() == QuantEncoding::F32,
        KernelBody::TileProgram(tp) => tp
            .params
            .iter()
            .rev()
            .find_map(|p| match p {
                TileParam::Buffer {
                    encoding,
                    read_only,
                    ..
                } if !*read_only => Some(*encoding == QuantEncoding::F32),
                _ => None,
            })
            .unwrap_or(false),
        KernelBody::ScalarKernel(sk) => sk
            .params
            .iter()
            .rev()
            .find_map(|p| match p {
                TileParam::Buffer {
                    encoding,
                    read_only,
                    ..
                } if !*read_only => Some(*encoding == QuantEncoding::F32),
                _ => None,
            })
            .unwrap_or(false),
        _ => false,
    }
}

fn metal_compare_outputs(got: &[u8], expected: &[u8], is_f32_out: bool) -> f32 {
    if got.len() != expected.len() {
        return f32::INFINITY;
    }
    let mut max_diff = 0.0f32;
    if is_f32_out {
        for (a, b) in got
            .as_chunks::<4>()
            .0
            .iter()
            .zip(expected.as_chunks::<4>().0.iter())
        {
            let fa = f32::from_le_bytes(*a);
            let fb = f32::from_le_bytes(*b);
            if fa.is_nan() != fb.is_nan() {
                return f32::INFINITY;
            }
            max_diff = max_diff.max((fa - fb).abs());
        }
    } else {
        for (a, b) in got
            .as_chunks::<2>()
            .0
            .iter()
            .zip(expected.as_chunks::<2>().0.iter())
        {
            let fa = f32::from_bits(u32::from(u16::from_le_bytes(*a)) << 16);
            let fb = f32::from_bits(u32::from(u16::from_le_bytes(*b)) << 16);
            if fa.is_nan() != fb.is_nan() {
                return f32::INFINITY;
            }
            max_diff = max_diff.max((fa - fb).abs());
        }
    }
    max_diff
}

/// Races all applicable optimization tactics in `contract` natively on Apple Silicon Metal:
/// 1. Persistent tactic timing cache lookup (`<cache>/tactics/<key>.json`).
/// 2. Hardware-aware tactic expansion & analytical cost-model pruning (baseline-first).
/// 3. Live `MTLComputePipelineState` compilation & [`audit_metal_program`] gating (32 KiB TGEM
///    ceiling, occupancy, zero spills).
/// 4. Baseline-as-oracle GPU numerical parity verification + multi-round hardware
///    `GPUEndTime - GPUStartTime` median timing + persistent cache & [`laminar_core::RecipeSet`] export.
///
/// # Errors
///
/// Returns an error if `target.arch != TargetArch::Metal`, contract expansion fails, or
/// Metal device execution fails.
#[expect(
    clippy::too_many_lines,
    reason = "End-to-end Apple Silicon Metal contract tactic racing, auditing, parity verification, timing, and cache persistence."
)]
pub fn autotune_metal_contract(
    rt: Option<&MetalRuntime>,
    cache: &KernelCache,
    contract: &KernelContract,
    target: &TargetSpec,
    cfg: &AutotuneConfig,
) -> anyhow::Result<TacticTuneReport> {
    ensure!(
        target.arch == TargetArch::Metal,
        "autotune_metal_contract requires TargetArch::Metal, got {}",
        target.arch
    );

    let fp = contract.fingerprint();
    let cache_dir = cache.root().join("tactics");
    let cache_key = format!(
        "{}_{}_b{}_kv{}_p{}_k{}_par{}_{}",
        target.id,
        target.arch.as_str(),
        cfg.cost_context.batch,
        cfg.cost_context.kv_len,
        cfg.cost_context.prefill_seq_len,
        cfg.top_k,
        u8::from(cfg.verify_parity),
        &fp[..24.min(fp.len())]
    );
    let cache_path = cache_dir.join(format!("{cache_key}.json"));

    if rt.is_some()
        && cache_path.is_file()
        && let Ok(raw) = fs::read_to_string(&cache_path)
        && let Ok(mut cached) = serde_json::from_str::<TacticTuneReport>(&raw)
        && cached.empirical
    {
        cached.cache_hit = true;
        return Ok(cached);
    }

    let mut expanded = contract.expand_for_target(target, cfg.cost_context, 64)?;
    select_and_order_candidates(&mut expanded, cfg.top_k);
    ensure!(
        !expanded.is_empty(),
        "contract `{}` produced zero applicable tactics for target `{}`",
        contract.name,
        target.id
    );

    let empirical = rt.is_some();
    let mut oracle_bytes: Option<Vec<u8>> = None;
    let has_named_default = expanded
        .iter()
        .any(|c| c.tactic_id == "default" || c.tactic_id == "baseline");
    let mut entries: Vec<(TacticCandidateResult, KernelProgram)> =
        Vec::with_capacity(expanded.len());

    for cand in expanded {
        let is_default = if has_named_default {
            cand.tactic_id == "default" || cand.tactic_id == "baseline"
        } else {
            cand.is_tactic_default
        };
        let cost = estimate_kernel_cost_with_context(&cand.program, target, cfg.cost_context);
        let audit = audit_metal_program(&cand.program, rt)?;
        let smem_bytes = audit
            .pipeline_stats
            .as_ref()
            .map_or(audit.estimated_smem_bytes, |s| {
                usize::try_from(s.static_threadgroup_memory_length).unwrap_or(0)
            });
        let ptxas = PtxasStats {
            registers: audit
                .pipeline_stats
                .as_ref()
                .map_or(0, |s| s.max_total_threads_per_threadgroup),
            smem_bytes,
            stack_frame_bytes: 0,
            spill_stores_bytes: 0,
            spill_loads_bytes: 0,
        };

        if !audit.passed {
            entries.push((
                TacticCandidateResult {
                    rank: 0,
                    is_default,
                    tactic_id: cand.tactic_id,
                    rationale: cand.rationale,
                    entry_symbol: audit.entry_symbol,
                    tune_params: cand.tune_params,
                    launch_grid: audit.launch_grid,
                    launch_block: audit.launch_block,
                    dynamic_smem_bytes: smem_bytes,
                    ptx_compiler: None,
                    ptxas,
                    audit: None,
                    predicted_us: cand.predicted_us,
                    measured_us: None,
                    prediction_error_pct: None,
                    achieved_bw_gbs: None,
                    achieved_tflops: None,
                    speedup_vs_default: None,
                    parity: None,
                    rejected_reason: Some(audit.violations.join("; ")),
                },
                cand.program,
            ));
            continue;
        }

        let mut measured_us = None;
        let mut pred_err = None;
        let mut bw_gbs = None;
        let mut tflops = None;
        let mut rejected_reason = None;

        if let Some(metal_rt) = rt {
            let emitted = cand.program.emit(TargetArch::Metal)?;
            if let Some(launch) = build_synthetic_metal_launch(
                metal_rt,
                &cand.program,
                emitted.launch_grid,
                emitted.launch_block,
                &cfg.cost_context,
            )? {
                let lib = metal_rt
                    .compile_library(&emitted.source)
                    .context("Metal library compile failed during tactic racing")?;
                let pipe = metal_rt.library_pipeline(&lib, &emitted.entry_symbol)?;
                let buf_refs: Vec<&MetalBuffer> = launch.buffers.iter().collect();

                if cfg.verify_parity {
                    metal_rt.dispatch_device_buffers(
                        &pipe,
                        &buf_refs,
                        &launch.params,
                        launch.grid,
                        launch.block,
                        1,
                    )?;
                    let got = launch.buffers[launch.out_buf_idx].as_bytes()[..launch.check_bytes]
                        .to_vec();
                    if let Some(ref expected) = oracle_bytes {
                        let max_diff = metal_compare_outputs(
                            &got,
                            expected,
                            metal_output_is_f32(&cand.program),
                        );
                        if max_diff > 0.1 || max_diff.is_nan() {
                            rejected_reason = Some(format!(
                                "parity mismatch vs baseline oracle (max_diff={max_diff:.4})"
                            ));
                        }
                    } else {
                        oracle_bytes = Some(got);
                    }
                }

                if rejected_reason.is_none() {
                    let warmup_iters = u32::try_from(cfg.warmup.max(40)).unwrap_or(40);
                    let mut warm_secs = 0.0f64;
                    for _ in 0..8 {
                        warm_secs += metal_rt.dispatch_device_buffers(
                            &pipe,
                            &buf_refs,
                            &launch.params,
                            launch.grid,
                            launch.block,
                            warmup_iters,
                        )?;
                        if warm_secs >= 0.020 {
                            break;
                        }
                    }
                    let rounds = cfg.timing_rounds.max(1);
                    let iters_per_round = u32::try_from((cfg.iters / rounds).max(20)).unwrap_or(20);
                    let mut samples_us = Vec::with_capacity(rounds);
                    for _ in 0..rounds {
                        let secs = metal_rt.dispatch_device_buffers(
                            &pipe,
                            &buf_refs,
                            &launch.params,
                            launch.grid,
                            launch.block,
                            iters_per_round,
                        )?;
                        samples_us.push((secs / f64::from(iters_per_round)) * 1e6);
                    }
                    samples_us.sort_by(f64::total_cmp);
                    let med_us = samples_us[samples_us.len() / 2];
                    measured_us = Some(med_us);
                    if cost.predicted_us > 0.0 {
                        pred_err = Some((cost.predicted_us - med_us) / med_us.max(1e-6) * 100.0);
                    }
                    if med_us > 0.0 {
                        let secs = med_us * 1e-6;
                        bw_gbs = Some((cost.bytes_read + cost.bytes_written) as f64 / secs / 1e9);
                        tflops = Some(cost.flops as f64 / secs / 1e12);
                    }
                }
            }
        }

        let _ = format_params(&cand.tune_params);
        entries.push((
            TacticCandidateResult {
                rank: 0,
                is_default,
                tactic_id: cand.tactic_id,
                rationale: cand.rationale,
                entry_symbol: audit.entry_symbol,
                tune_params: cand.tune_params,
                launch_grid: audit.launch_grid,
                launch_block: audit.launch_block,
                dynamic_smem_bytes: smem_bytes,
                ptx_compiler: None,
                ptxas,
                audit: None,
                predicted_us: cand.predicted_us,
                measured_us,
                prediction_error_pct: pred_err,
                achieved_bw_gbs: bw_gbs,
                achieved_tflops: tflops,
                speedup_vs_default: None,
                parity: None,
                rejected_reason,
            },
            cand.program,
        ));
    }

    entries.sort_by(|(a, _), (b, _)| {
        let a_ok = a.rejected_reason.is_none();
        let b_ok = b.rejected_reason.is_none();
        b_ok.cmp(&a_ok).then_with(|| {
            let ka = a.measured_us.unwrap_or(a.predicted_us);
            let kb = b.measured_us.unwrap_or(b.predicted_us);
            ka.total_cmp(&kb)
        })
    });

    let default_us = entries
        .iter()
        .find_map(|(r, _)| r.is_default.then_some(r.measured_us).flatten());

    let mut best_tactic_id = None;
    let mut best_override = None;
    let mut rank = 1usize;
    let mut candidates = Vec::with_capacity(entries.len());
    for (mut res, prog) in entries {
        if res.rejected_reason.is_none() {
            res.rank = rank;
            if rank == 1 {
                best_tactic_id = Some(res.tactic_id.clone());
                best_override = Some(schedule_override_from_program(&prog));
            }
            if let (Some(def_us), Some(us)) = (default_us, res.measured_us)
                && us > 0.0
            {
                res.speedup_vs_default = Some(def_us / us);
            }
            rank += 1;
        }
        candidates.push(res);
    }

    let report = TacticTuneReport {
        contract_name: contract.name.clone(),
        contract_fingerprint: fp,
        target_id: target.id.clone(),
        target_arch: target.arch.as_str().to_owned(),
        cache_hit: false,
        empirical,
        candidates,
        best_tactic_id,
        best_override,
    };

    if empirical
        && report.best_tactic_id.is_some()
        && let Ok(json) = serde_json::to_string_pretty(&report)
    {
        let _ = cache.put_bytes(&cache_path, json.as_bytes());
    }

    Ok(report)
}
