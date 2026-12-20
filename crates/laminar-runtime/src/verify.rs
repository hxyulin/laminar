//! Verifiable `.lam` Contract Runner, Guard-Canary Harness, and Multi-Backend GPU Verifier.
//!
//! Automatically catches real hardware/compiler failure modes across Apple Silicon Metal 4.0,
//! Apple Silicon MSL 3.1, and NVIDIA CUDA (`sm_120a` / `sm_89`):
//! 1. **FP16 fast-math overflow (`ScaleRescaleStress`)**: E4M3 scales `>= 4.0` (`v_max = 24..448`)
//!    and subnormal `1/512` scales paired with rescuing `gs2` outer scales.
//! 2. **OOB partial-tile / ring-wrap reads & writes (`GuardCanary`)**: Every input and output GPU
//!    buffer is allocated with `guard_canary_bytes` (default 4 KiB) immediately appended past its
//!    logical end and filled with quiet-NaN bytes (`0x7FC0` BF16 qNaN / `0x7FC00000` F32 qNaN).
//!    Any OOB read injects `0.0 * NaN = NaN` into outputs; any OOB write corrupts the canary tail.
//! 3. **Partial-tile and SWA ring-wrap geometry (`PartialTileAndRingWrap`)**: Exercises
//!    non-multiple tile widths (`step = 1, 15, 63, 64, 127`) and ring-buffer wraparound
//!    (`kv_cap = 2080, window = 2048, pos0 = 2143`).
//! 4. **Bit-exact determinism**: Runs every verified kernel twice back-to-back with identical
//!    initial inputs and asserts `out_run1 == out_run2` byte-for-byte.
//! 5. **Independent pure-Rust `f64` oracle**: Compares GPU outputs element-by-element against
//!    [`laminar_core::dsl::reference_eval`].

#[cfg(feature = "vulkan")]
use std::collections::BTreeMap;
use std::{
    ffi::c_void,
    fmt::Write as _,
    path::{Path, PathBuf},
};

use anyhow::{Context as _, bail, ensure};
use laminar_core::{
    dsl::{
        KernelProgram, NormWeightMode, TargetArch, canonical_core_programs, emit_cuda_bundle,
        emit_metal_bundle,
        reference_eval::{
            MoeExpertNvfp4Input, MoeRouterInput, Nvfp4GemmInput, Nvfp4GemmOutput, bf16_to_f64,
            dequant_nvfp4_block16, f64_to_bf16, f64_to_f16, f64_to_fp8_e4m3, fp8_e4m3_to_f64,
            ref_add_bias_bf16, ref_add_inplace_bf16, ref_argmax_f32, ref_attn_res_mix_bf16,
            ref_clipped_swiglu_bf16, ref_conv1d_short_bf16, ref_delta_rule_step_bf16,
            ref_dequant_absvq4d256_f64, ref_dequant_absvq8d16_f64, ref_dequant_absvq8d256_f64,
            ref_dequant_absvq4096_f64, ref_dflash_attn_bf16, ref_dflash_conv_apply,
            ref_dflash_pack_taps, ref_dflash_qk_norm_rope_kv_append, ref_dflash_selector_score,
            ref_dflash_topk_vocab, ref_embed_nvfp4_bf16, ref_fwht256_bf16, ref_fwht256_bf16_to_f32,
            ref_gated_stream_inject_bf16, ref_gemm_bf16, ref_gemm_fp8_b32_ue8m0_bf16,
            ref_gemm_nvfp4_w4a16, ref_gemv_int8_rowwise_f32, ref_gqa_attn_bf16,
            ref_gqa_attn_bf16_batched, ref_gqa_attn_nvfp4, ref_gqa_attn_nvfp4_batched,
            ref_gqa_attn_sink_bf16, ref_indexer_score_bf16, ref_layernorm_bf16,
            ref_mamba_rmsnorm_gated_bf16, ref_mamba2_conv1d_silu, ref_mamba2_ssd_scan,
            ref_mhc_mix_bf16, ref_mhc_post_bf16, ref_mhc_pre_bf16, ref_mhc_sinkhorn_f32,
            ref_moe_absvq4d256_gate_up_swiglu, ref_moe_absvq4d256_gate_up_swiglu_csr,
            ref_moe_absvq4d256_w2_combine, ref_moe_absvq4d256_w2_combine_csr,
            ref_moe_absvq8d16_gate_up_swiglu, ref_moe_absvq8d16_gate_up_swiglu_csr,
            ref_moe_absvq8d16_w2_combine, ref_moe_absvq8d16_w2_combine_csr,
            ref_moe_absvq8d256_gate_up_swiglu, ref_moe_absvq8d256_gate_up_swiglu_csr,
            ref_moe_absvq8d256_w2_combine, ref_moe_absvq8d256_w2_combine_csr,
            ref_moe_absvq4096_gate_up_swiglu, ref_moe_absvq4096_gate_up_swiglu_csr,
            ref_moe_absvq4096_w2_combine, ref_moe_absvq4096_w2_combine_csr,
            ref_moe_bf16_down_combine, ref_moe_bf16_gate_up_swiglu, ref_moe_bf16_w1_relu2,
            ref_moe_csr_group_u32, ref_moe_expert_nvfp4, ref_moe_mxfp4_gate_up_swiglu,
            ref_moe_mxfp4_gate_up_swiglu_csr, ref_moe_mxfp4_w1_act, ref_moe_mxfp4_w2_combine,
            ref_moe_mxfp4_w2_combine_csr, ref_moe_nvfp4_pe_gate_up_swiglu,
            ref_moe_nvfp4_pe_gate_up_swiglu_csr, ref_moe_nvfp4_pe_w2_combine,
            ref_moe_nvfp4_pe_w2_combine_csr, ref_moe_nvfp4_w2_combine, ref_moe_router_group_topk,
            ref_moe_router_topk, ref_post_norm_add_rmsnorm_bf16, ref_qk_norm_kv_append_nvfp4,
            ref_qk_norm_kv_append_nvfp4_batched, ref_qk_norm_rope_kv_append_bf16,
            ref_qk_norm_rope_kv_append_bf16_batched, ref_quant_act_fp8_e4m3, ref_quant_act_nvfp4,
            ref_quant_nvfp4_to_absvq4d256, ref_quant_nvfp4_to_absvq8d16,
            ref_quant_nvfp4_to_absvq8d256, ref_quant_nvfp4_to_absvq4096,
            ref_quant_pack_nvfp4_b16_bf16, ref_relu2_bf16, ref_rmsnorm_bf16,
            ref_rope_interleaved_partial_bf16, ref_sample_topkp_dflash_f32, ref_situ_bf16,
            ref_sparse_kv_attn_sink_bf16, ref_sparse_kv_attn_sink_nvfp4, ref_swiglu_bf16,
            ref_topk_f32_i32,
        },
        verify_program_memory_model,
    },
    lang::parse_lam_module_with_imports,
};
use serde::{Deserialize, Serialize};

#[cfg(feature = "vulkan")]
use crate::vulkan::{
    VulkanBuffer, VulkanPipeline, VulkanRuntime, compile_glsl_cached, validate_spirv,
};
use crate::{
    cache::KernelCache,
    cpu_rust::{RustCpuRuntime, RustCpuScalar, with_disjoint_logical_slices},
    cuda::{CuDevicePtr, CudaRuntime, compile_cubin_cached},
    metal::{MetalBuffer, MetalLanguageVersion, MetalLibrary, MetalRuntime},
    parity::{NumberFormat, QuantRole, TestInputSuite, synthesize_buffer_for_role},
};

/// Default guard canary tail appended after every logical GPU input and output buffer (4 KiB).
pub const DEFAULT_GUARD_CANARY_BYTES: usize = 4096;

/// BF16 quiet-NaN bit pattern (`0x7FC0`) used to poison guard canaries past logical buffer ends.
pub const BF16_QNAN_BITS: u16 = 0x7FC0;

/// Universal synthetic `|N(0, 1)|^4` AbsVQ-4D-256 Gaussian codebook (`1 KiB`, scale `1/64`).
const ABSVQ_4D256_CB: &[u8; 256 * 4] = include_bytes!("../assets/absvq4d_u8_k256.bin");

/// Universal synthetic `|N(0, 1)|^8` AbsVQ-8D-4096 Gaussian codebook (`32 KiB`, scale `1/64`).
const ABSVQ_8D4096_CB: &[u8; 4096 * 8] = include_bytes!("../assets/absvq8d_u8_k4096.bin");

/// Universal synthetic `|N(0, 1)|^8` AbsVQ-8D-256 Gaussian codebook (`2 KiB`, scale `1/64`).
const ABSVQ_8D256_CB: &[u8; 256 * 8] = include_bytes!("../assets/absvq8d_u8_k256.bin");

/// Universal synthetic `|N(0, 1)|^8` AbsVQ-8D-16 Gaussian codebook (`128 B`, scale `1/64`).
const ABSVQ_8D16_CB: &[u8; 16 * 8] = include_bytes!("../assets/absvq8d_u8_k16.bin");

/// F32 quiet-NaN bit pattern (`0x7FC0_0000`) used to poison FP32 guard canaries.
pub const F32_QNAN_BITS: u32 = 0x7FC0_0000;

/// Quiet-NaN bit pattern filled into guard canary regions immediately after logical buffers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GuardCanaryPattern {
    /// Repeated `0x7FC0` (`[0xC0, 0x7F]` LE) — quiet NaN when read as BF16 or F32 (`0x7FC07FC0`).
    Bf16QNaN,
    /// Repeated `0x7FC0_0000` (`[0x00, 0x00, 0xC0, 0x7F]` LE) — canonical IEEE F32 quiet NaN.
    F32QNaN,
}

/// Fills `dst` with the specified quiet-NaN guard canary bit pattern.
pub fn fill_qnan_canary(dst: &mut [u8], pattern: GuardCanaryPattern) {
    match pattern {
        GuardCanaryPattern::Bf16QNaN => {
            let pat = BF16_QNAN_BITS.to_le_bytes();
            for (i, b) in dst.iter_mut().enumerate() {
                *b = pat[i & 1];
            }
        }
        GuardCanaryPattern::F32QNaN => {
            let pat = F32_QNAN_BITS.to_le_bytes();
            for (i, b) in dst.iter_mut().enumerate() {
                *b = pat[i & 3];
            }
        }
    }
}

/// Returns `true` if every byte in `tail` matches the expected quiet-NaN guard canary pattern.
#[must_use]
pub fn verify_qnan_canary_intact(tail: &[u8], pattern: GuardCanaryPattern) -> bool {
    match pattern {
        GuardCanaryPattern::Bf16QNaN => {
            let pat = BF16_QNAN_BITS.to_le_bytes();
            tail.iter().enumerate().all(|(i, &b)| b == pat[i & 1])
        }
        GuardCanaryPattern::F32QNaN => {
            let pat = F32_QNAN_BITS.to_le_bytes();
            tail.iter().enumerate().all(|(i, &b)| b == pat[i & 3])
        }
    }
}

/// Input stress category exercised by [`VerifyContract`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VerifyInputSuite {
    /// Well-conditioned deterministic pseudorandom inputs from [`crate::parity`].
    NormalRandom,
    /// Large E4M3 scales (`4.0..448.0`, `v_max >= 24.0`) + subnormal `1/512` scales paired with
    /// rescuing `gs2` outer scales (catches FP16 fast-math overflow).
    ScaleRescaleStress,
    /// Non-aligned partial tile steps (`1, 15, 63, 64, 127`) and SWA ring-buffer wraparound
    /// (`kv_cap = 2080, pos = 2143`) with `0x7FC0` qNaN guard canaries.
    PartialTileAndRingWrap,
}

/// Declarative verification contract attached to a kernel check.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct VerifyContract {
    /// Maximum allowed absolute elementwise error `max |gpu - ref_f64|`.
    pub max_abs_err: f64,
    /// Maximum allowed relative L2 error `||gpu - ref||_2 / max(||ref||_2, 1e-12)`.
    pub max_rel_l2_err: f64,
    /// Require zero `NaN` or `±Inf` values in output buffers.
    pub require_zero_nonfinite: bool,
    /// Run kernel twice back-to-back and require bit-exact output equality (`run1 == run2`).
    pub require_deterministic: bool,
    /// Guard canary byte count appended immediately after every logical input/output buffer.
    pub guard_canary_bytes: usize,
    /// Input suites covered by this contract.
    pub test_suites: Vec<VerifyInputSuite>,
}

/// Alias emphasizing per-kernel contract verification specification.
pub type KernelContractCheck = VerifyContract;

impl Default for VerifyContract {
    fn default() -> Self {
        Self {
            max_abs_err: 0.05,
            max_rel_l2_err: 1.5e-2,
            require_zero_nonfinite: true,
            require_deterministic: true,
            guard_canary_bytes: DEFAULT_GUARD_CANARY_BYTES,
            test_suites: vec![
                VerifyInputSuite::NormalRandom,
                VerifyInputSuite::ScaleRescaleStress,
                VerifyInputSuite::PartialTileAndRingWrap,
            ],
        }
    }
}

/// Target execution backend selected for live contract verification.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VerifyTarget {
    /// Automatically pick the live backend on this host (`Metal` -> `Cuda` -> `Vulkan` -> `Cpu`).
    #[default]
    Auto,
    /// Apple Silicon Metal (Metal 4.0 Neural Accelerator on macOS 26+, else highest supported).
    Metal,
    /// Apple Silicon Metal forced to MSL 3.1 (`MTLLanguageVersion3_1` fallback paths).
    Metal3,
    /// NVIDIA CUDA (`sm_120a` on Blackwell / `sm_89` on Ada via `libcuda.so.1` + `nvcc`).
    Cuda,
    /// Vulkan 1.3 (`ash` dynamic loader + `glslc` + `spirv-val`, NVIDIA / AMD RADV / Intel ANV).
    Vulkan,
    /// Host CPU backend (routes onto zero-C++ AOT [`RustCpuRuntime`] + `RustHybridPool`).
    Cpu,
    /// Zero-C++ Ahead-of-Time Rust CPU backend (`RustCpuRuntime` + `RustHybridPool`, 0 ms startup).
    CpuRust,
}

impl VerifyTarget {
    /// Parses a CLI `--target` string.
    pub fn parse(s: &str) -> anyhow::Result<Self> {
        match s.to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "metal" | "metal4" => Ok(Self::Metal),
            "metal3" | "msl31" | "msl3" => Ok(Self::Metal3),
            "cuda" | "sm120" | "sm120a" | "sm89" => Ok(Self::Cuda),
            "vulkan" | "vk" | "spirv" => Ok(Self::Vulkan),
            "cpu" | "cpu-simd" | "avx512" | "avx2" | "neon" => Ok(Self::Cpu),
            "cpu-rust" | "rust-cpu" | "rust" => Ok(Self::CpuRust),
            other => bail!(
                "unknown verify target `{other}` (expected: auto, metal, metal3, cuda, vulkan, cpu, cpu-rust)"
            ),
        }
    }
}

/// Suite filter for narrowing `laminar verify` execution.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VerifySuiteFilter {
    /// Verify all canonical kernel families (`norm`, `gemm`, `attn`, `moe`, `dflash`).
    #[default]
    All,
    /// Norms, elementwise ops, NVFP4 embedding lookup, argmax, and activation quantizers.
    Norm,
    /// NVFP4 GEMV/GEMM/Prefill (Single/QKVG/SwiGLU/LM-head) and dense BF16 GEMMs.
    Gemm,
    /// QK-norm + RoPE + KV append (BF16/NVFP4, single & batched) and GQA attention (monolithic + Split-K).
    Attn,
    /// MoE routers (SigmoidBias, Softmax) and routed experts (MXFP4, NVFP4, BF16).
    Moe,
    /// DFlash-2 draft-block kernels (weighted QK-norm, conv, block attn, topk, selector, pack_taps, sampling).
    Dflash,
    /// Generic Mamba-2 SSM kernels (conv1d_silu, ssd_scan, rmsnorm_gated).
    Mamba,
    /// Generic frontier canonical ops (layernorm, add_bias, clipped_swiglu, situ, group_topk, attn_res, mhc, conv1d_short, delta_rule, gqa_sink).
    Frontier,
}

impl VerifySuiteFilter {
    /// Parses a CLI `--suite` string.
    pub fn parse(s: &str) -> anyhow::Result<Self> {
        match s.to_ascii_lowercase().as_str() {
            "all" => Ok(Self::All),
            "norm" | "norms" | "elem" | "util" => Ok(Self::Norm),
            "gemm" | "gemv" | "linear" => Ok(Self::Gemm),
            "attn" | "attention" => Ok(Self::Attn),
            "moe" | "router" => Ok(Self::Moe),
            "dflash" | "spec" | "draft" => Ok(Self::Dflash),
            "mamba" | "mamba2" | "ssm" => Ok(Self::Mamba),
            "frontier" => Ok(Self::Frontier),
            other => bail!(
                "unknown verify suite `{other}` (expected: all, norm, gemm, attn, moe, dflash, mamba, frontier)"
            ),
        }
    }

    const fn includes_norm(self) -> bool {
        matches!(self, Self::All | Self::Norm)
    }

    const fn includes_gemm(self) -> bool {
        matches!(self, Self::All | Self::Gemm)
    }

    const fn includes_attn(self) -> bool {
        matches!(self, Self::All | Self::Attn)
    }

    const fn includes_moe(self) -> bool {
        matches!(self, Self::All | Self::Moe)
    }

    const fn includes_dflash(self) -> bool {
        matches!(self, Self::All | Self::Dflash)
    }

    const fn includes_mamba(self) -> bool {
        matches!(self, Self::All | Self::Mamba)
    }

    const fn includes_frontier(self) -> bool {
        matches!(self, Self::All | Self::Frontier)
    }
}

/// Configuration for running [`verify_canonical_contracts`].
#[derive(Clone, Debug)]
pub struct VerifyConfig {
    /// Target GPU backend (`Auto`, `Metal`, `Metal3`, `Cuda`).
    pub target: VerifyTarget,
    /// Kernel family filter (`All`, `Norm`, `Gemm`, `Attn`, `Moe`).
    pub suite: VerifySuiteFilter,
    /// Include extended `ScaleRescaleStress` + `PartialTileAndRingWrap` stress contracts.
    pub stress: bool,
    /// Enable backend hardware/memory sanitizers:
    /// - CPU: `-fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all`
    /// - Metal: `MTL_SHADER_VALIDATION=1`
    /// - CUDA: `compute-sanitizer --tool memcheck --error-exitcode 1`
    /// - Vulkan: `VK_LAYER_KHRONOS_validation`
    pub sanitize: bool,
    /// Guard canary tail bytes appended after every GPU buffer (default 4 KiB).
    pub guard_canary_bytes: usize,
    /// CUDA device ordinal when running on CUDA (default `0`).
    pub device_ordinal: i32,
    /// CUDA target architecture when compiling CUDA bundles (default `CudaSm120a`).
    pub cuda_arch: TargetArch,
    /// Optional extra `.lam` files to parse, memory-model verify, and check against contracts.
    pub lam_files: Vec<PathBuf>,
}

impl Default for VerifyConfig {
    fn default() -> Self {
        Self {
            target: VerifyTarget::Auto,
            suite: VerifySuiteFilter::All,
            stress: true,
            sanitize: false,
            guard_canary_bytes: DEFAULT_GUARD_CANARY_BYTES,
            device_ordinal: 0,
            cuda_arch: TargetArch::CudaSm120a,
            lam_files: Vec::new(),
        }
    }
}

/// Verification result for one `(kernel, case_name)` contract execution.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct VerifyCaseResult {
    /// Canonical kernel symbol name.
    pub kernel: String,
    /// Descriptive test case name (e.g. `"swa_ring_wrap_2080_pos2143"`).
    pub case_name: String,
    /// Stress suite category.
    pub suite_tag: VerifyInputSuite,
    /// Backend label that executed the kernel.
    pub backend: String,
    /// Total output elements compared against the `f64` oracle.
    pub num_elements: usize,
    /// Maximum absolute error `max |gpu - ref_f64|`.
    pub max_abs_err: f64,
    /// Relative L2 error `||gpu - ref_f64||_2 / max(||ref_f64||_2, 1e-12)`.
    pub rel_l2_err: f64,
    /// Count of non-finite (`NaN` / `±Inf`) output elements observed on GPU.
    pub nonfinite_count: usize,
    /// `true` if any input/output buffer's trailing qNaN guard canary bytes were modified.
    pub guard_corrupted: bool,
    /// `true` if back-to-back run 1 and run 2 produced bit-identical output bytes.
    pub deterministic: bool,
    /// `true` iff all contract checks passed.
    pub passed: bool,
    /// Diagnostic reason if `passed == false`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub failure_reason: Option<String>,
}

/// Complete verification report across all executed contracts and optional static `.lam` checks.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct VerifyReport {
    /// Resolved target identifier (e.g. `"metal-4.0"`, `"metal-3.1"`, `"cuda-sm120a"`).
    pub target: String,
    /// Live hardware device name.
    pub device_name: String,
    /// Whether backend sanitizer instrumentation / validation layers were enabled.
    #[serde(default)]
    pub sanitized: bool,
    /// Total contracts executed.
    pub total: usize,
    /// Number of passing contracts.
    pub passed_count: usize,
    /// Number of failing contracts.
    pub failed_count: usize,
    /// `true` iff every contract passed.
    pub passed: bool,
    /// Individual contract outcomes.
    pub results: Vec<VerifyCaseResult>,
}

impl VerifyReport {
    /// Formats a clean human-readable ASCII summary table suitable for CLI & CI logs.
    #[must_use]
    pub fn format_table(&self) -> String {
        let mut out = String::new();
        let sanitize_tag = if self.sanitized { " | sanitize=on" } else { "" };
        let _ = writeln!(
            out,
            "Laminar Contract Verification | target={} | device={}{sanitize_tag}",
            self.target, self.device_name
        );
        let _ = writeln!(
            out,
            "{:<36} {:<28} {:<10} {:>10} {:>10} {:>5} {:>5} {:>4} {:>6}",
            "KERNEL", "CASE", "SUITE", "MAX_ABS", "REL_L2", "NaN", "GUARD", "DET", "STATUS"
        );
        let _ = writeln!(out, "{}", "-".repeat(122));
        for r in &self.results {
            let suite_s = match r.suite_tag {
                VerifyInputSuite::NormalRandom => "normal",
                VerifyInputSuite::ScaleRescaleStress => "stress",
                VerifyInputSuite::PartialTileAndRingWrap => "ring/oob",
            };
            let guard_s = if r.guard_corrupted { "FAIL" } else { "ok" };
            let det_s = if r.deterministic { "ok" } else { "FAIL" };
            let status_s = if r.passed { "PASS" } else { "FAIL" };
            let _ = writeln!(
                out,
                "{:<36} {:<28} {:<10} {:>10.3e} {:>10.3e} {:>5} {:>5} {:>4} {:>6}",
                r.kernel,
                r.case_name,
                suite_s,
                r.max_abs_err,
                r.rel_l2_err,
                r.nonfinite_count,
                guard_s,
                det_s,
                status_s
            );
            if let Some(ref reason) = r.failure_reason {
                let _ = writeln!(out, "  -> FAIL: {reason}");
            }
        }
        let _ = writeln!(out, "{}", "-".repeat(122));
        let _ = writeln!(
            out,
            "Summary: {}/{} contracts PASSED ({} failed)",
            self.passed_count, self.total, self.failed_count
        );
        out
    }
}

/// Output comparison kind used by [`evaluate_output_contract`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OutputElemFormat {
    /// IEEE/Google BF16 (`u16` LE elements).
    Bf16,
    /// IEEE binary32 (`f32` LE elements).
    F32,
    /// Exact unsigned 32-bit integers (`u32` LE elements).
    U32,
}

/// Evaluates a single logical output buffer pair `(gpu_run1, gpu_run2)` and guard-canary status
/// against an expected `f64` reference slice under `contract`.
///
/// Exposed publicly so unit tests and external harnesses can validate both positive and negative
/// failure detection (injected OOB guard corruption, injected NaN, accuracy drift, nondeterminism).
#[must_use]
#[expect(
    clippy::too_many_arguments,
    reason = "Pure evaluator combining reference values, run1/run2 bytes, canary integrity, and contract thresholds."
)]
pub fn evaluate_output_contract(
    kernel: &str,
    case_name: &str,
    suite_tag: VerifyInputSuite,
    backend: &str,
    fmt: OutputElemFormat,
    expected_f64: &[f64],
    gpu_run1: &[u8],
    gpu_run2: &[u8],
    guard_corrupted: bool,
    contract: &VerifyContract,
) -> VerifyCaseResult {
    let elem_bytes = match fmt {
        OutputElemFormat::Bf16 => 2,
        OutputElemFormat::F32 | OutputElemFormat::U32 => 4,
    };
    let num_elements = expected_f64
        .len()
        .min(gpu_run1.len() / elem_bytes)
        .min(gpu_run2.len() / elem_bytes);
    let deterministic = gpu_run1 == gpu_run2;

    let mut max_abs_err = 0.0_f64;
    let mut diff_sq_sum = 0.0_f64;
    let mut ref_sq_sum = 0.0_f64;
    let mut nonfinite_count = 0usize;

    for (i, &r) in expected_f64.iter().take(num_elements).enumerate() {
        let g = match fmt {
            OutputElemFormat::Bf16 => {
                let raw = u16::from_le_bytes([gpu_run1[2 * i], gpu_run1[2 * i + 1]]);
                bf16_to_f64(raw)
            }
            OutputElemFormat::F32 => {
                let raw = u32::from_le_bytes([
                    gpu_run1[4 * i],
                    gpu_run1[4 * i + 1],
                    gpu_run1[4 * i + 2],
                    gpu_run1[4 * i + 3],
                ]);
                f64::from(f32::from_bits(raw))
            }
            OutputElemFormat::U32 => {
                let raw = u32::from_le_bytes([
                    gpu_run1[4 * i],
                    gpu_run1[4 * i + 1],
                    gpu_run1[4 * i + 2],
                    gpu_run1[4 * i + 3],
                ]);
                f64::from(raw)
            }
        };
        if !g.is_finite() {
            nonfinite_count += 1;
            continue;
        }
        let err = (g - r).abs();
        if err > max_abs_err {
            max_abs_err = err;
        }
        diff_sq_sum += err * err;
        ref_sq_sum += r * r;
    }

    let rel_l2_err = if diff_sq_sum == 0.0 {
        0.0
    } else {
        diff_sq_sum.sqrt() / ref_sq_sum.sqrt().max(1e-12)
    };

    let mut failures = Vec::new();
    if guard_corrupted {
        failures.push("guard canary corrupted (OOB write detected)".to_owned());
    }
    if contract.require_zero_nonfinite && nonfinite_count > 0 {
        failures.push(format!("{nonfinite_count} non-finite (NaN/Inf) elements"));
    }
    if contract.require_deterministic && !deterministic {
        failures.push("non-deterministic output (run1 != run2)".to_owned());
    }
    if max_abs_err > contract.max_abs_err {
        failures.push(format!(
            "max_abs_err={max_abs_err:.3e} > {:.3e}",
            contract.max_abs_err
        ));
    }
    if rel_l2_err > contract.max_rel_l2_err {
        failures.push(format!(
            "rel_l2_err={rel_l2_err:.3e} > {:.3e}",
            contract.max_rel_l2_err
        ));
    }
    let passed = failures.is_empty();
    let failure_reason = if passed {
        None
    } else {
        Some(failures.join("; "))
    };

    VerifyCaseResult {
        kernel: kernel.to_owned(),
        case_name: case_name.to_owned(),
        suite_tag,
        backend: backend.to_owned(),
        num_elements,
        max_abs_err,
        rel_l2_err,
        nonfinite_count,
        guard_corrupted,
        deterministic,
        passed,
        failure_reason,
    }
}

// ---------------------------------------------------------------------------
// Internal Multi-Backend Guarded-Canary Execution Engine (Metal 4 / MSL 3.1 / CUDA)
// ---------------------------------------------------------------------------

/// Typed 4-byte scalar parameter matching both CUDA kernel arguments and Metal `params` structs.
#[derive(Clone, Copy, Debug)]
enum ScalarArg {
    U32(u32),
    F32(f32),
}

/// Host description of one guarded GPU buffer slot.
struct GuardedBufArg {
    initial_bytes: Vec<u8>,
    canary: GuardCanaryPattern,
    is_output: bool,
}

impl GuardedBufArg {
    fn input_bf16(vals: &[u16]) -> Self {
        Self {
            initial_bytes: bf16_slice_to_bytes(vals),
            canary: GuardCanaryPattern::Bf16QNaN,
            is_output: false,
        }
    }

    fn inout_bf16(vals: &[u16]) -> Self {
        Self {
            initial_bytes: bf16_slice_to_bytes(vals),
            canary: GuardCanaryPattern::Bf16QNaN,
            is_output: true,
        }
    }

    fn output_bf16(elems: usize) -> Self {
        Self {
            initial_bytes: vec![0u8; elems * 2],
            canary: GuardCanaryPattern::Bf16QNaN,
            is_output: true,
        }
    }

    fn input_f32(vals: &[f32]) -> Self {
        Self {
            initial_bytes: f32_slice_to_bytes(vals),
            canary: GuardCanaryPattern::F32QNaN,
            is_output: false,
        }
    }

    fn inout_f32(vals: &[f32]) -> Self {
        Self {
            initial_bytes: f32_slice_to_bytes(vals),
            canary: GuardCanaryPattern::F32QNaN,
            is_output: true,
        }
    }

    fn output_f32(elems: usize) -> Self {
        Self {
            initial_bytes: vec![0u8; elems * 4],
            canary: GuardCanaryPattern::F32QNaN,
            is_output: true,
        }
    }

    fn input_u32(vals: &[u32]) -> Self {
        Self {
            initial_bytes: u32_slice_to_bytes(vals),
            canary: GuardCanaryPattern::Bf16QNaN,
            is_output: false,
        }
    }

    fn output_u32(elems: usize) -> Self {
        Self {
            initial_bytes: vec![0u8; elems * 4],
            canary: GuardCanaryPattern::Bf16QNaN,
            is_output: true,
        }
    }

    fn input_u8(bytes: Vec<u8>) -> Self {
        Self {
            initial_bytes: bytes,
            canary: GuardCanaryPattern::Bf16QNaN,
            is_output: false,
        }
    }

    fn output_u8(len: usize) -> Self {
        Self {
            initial_bytes: vec![0u8; len],
            canary: GuardCanaryPattern::Bf16QNaN,
            is_output: true,
        }
    }
}

/// One kernel launch step referencing buffer indices in a shared [`GuardedBufArg`] table.
struct DispatchStep<'a> {
    symbol: &'a str,
    buf_indices: Vec<usize>,
    scalars: Vec<ScalarArg>,
    grid: [u32; 3],
    block: [u32; 3],
}

/// Output captured from two back-to-back guarded executions.
struct GuardedRunResult {
    /// Logical output bytes from run 1, indexed parallel to `bufs` (empty for pure inputs).
    run1: Vec<Vec<u8>>,
    /// Logical output bytes from run 2, indexed parallel to `bufs` (empty for pure inputs).
    run2: Vec<Vec<u8>>,
    /// `true` if ANY buffer's guard canary tail was modified in either run 1 or run 2.
    guard_corrupted: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ActiveBackendKind {
    Metal4,
    Metal31,
    Cuda,
    #[cfg_attr(
        not(feature = "vulkan"),
        expect(
            dead_code,
            reason = "Constructed only when the `vulkan` feature is enabled."
        )
    )]
    Vulkan,
    Cpu,
}

enum GpuExecutor {
    Metal {
        rt: MetalRuntime,
        lib: MetalLibrary,
        kind: ActiveBackendKind,
        label: String,
        device_name: String,
    },
    Cuda {
        rt: CudaRuntime,
        cubin_path: PathBuf,
        label: String,
        device_name: String,
    },
    #[cfg(feature = "vulkan")]
    Vulkan {
        rt: VulkanRuntime,
        pipelines: BTreeMap<String, VulkanPipeline>,
        label: String,
        device_name: String,
    },
    CpuRust {
        rt: RustCpuRuntime,
        label: String,
        device_name: String,
    },
}

/// All 105 Metal + CPU + Vulkan + CUDA canonical kernels from `stdlib/core/mod.lam`
/// (100% of non-W4A4/W4A8 kernels; the remaining 10/115 are CUDA-only W4A4/W4A8 TC GEMMs).
pub const VERIFIED_CANONICAL_KERNELS: &[&str] = &[
    // Norm / Elementwise / Residual / Utility (27)
    "laminar_rmsnorm_bf16",
    "laminar_post_norm_add_rmsnorm_bf16",
    "laminar_layernorm_bf16",
    "laminar_swiglu_bf16",
    "laminar_relu2_bf16",
    "laminar_clipped_swiglu_bf16",
    "laminar_situ_bf16",
    "laminar_add_inplace_bf16",
    "laminar_add_bias_bf16",
    "laminar_attn_res_mix_bf16",
    "laminar_mhc_mix_bf16",
    "laminar_mhc_sinkhorn_f32",
    "laminar_mhc_pre_bf16",
    "laminar_mhc_post_bf16",
    "laminar_gated_stream_inject_bf16",
    "laminar_embed_nvfp4_bf16",
    "laminar_argmax_f32",
    "laminar_topk_f32_i32",
    "laminar_quant_act_nvfp4",
    "laminar_quant_act_fp8_e4m3",
    "laminar_quant_pack_nvfp4_b16_bf16",
    "laminar_quant_nvfp4_to_absvq4d256",
    "laminar_quant_nvfp4_to_absvq4096",
    "laminar_quant_nvfp4_to_absvq8d256",
    "laminar_quant_nvfp4_to_absvq8d16",
    "laminar_fwht256_bf16_to_f32",
    "laminar_fwht256_bf16",
    // NVFP4 W4A16 GEMV / Small-M / Prefill / LM-Head + Dense BF16, FP8 B32 & INT8 GEMV (14)
    "laminar_gemv_nvfp4_bf16",
    "laminar_gemv_nvfp4_qkvg_bf16",
    "laminar_gemv_nvfp4_gate_up_swiglu_bf16",
    "laminar_gemm_nvfp4_bf16",
    "laminar_gemm_nvfp4_qkvg_bf16",
    "laminar_gemm_nvfp4_gate_up_swiglu_bf16",
    "laminar_gemm_nvfp4_prefill_bf16",
    "laminar_gemm_nvfp4_prefill_qkvg_bf16",
    "laminar_gemm_nvfp4_prefill_gate_up_swiglu_bf16",
    "laminar_lm_head_nvfp4_f32",
    "laminar_gemv_int8_rowwise_f32",
    "laminar_gemm_bf16",
    "laminar_gemm_bf16_small_n",
    "laminar_gemm_fp8_b32_ue8m0_bf16",
    // Attention: QK-Norm / RoPE / KV-Append + GQA / Sparse / Indexer (16)
    "laminar_qk_norm_rope_kv_append_bf16",
    "laminar_qk_norm_rope_kv_append_bf16_batched",
    "laminar_qk_norm_kv_append_nvfp4",
    "laminar_qk_norm_kv_append_nvfp4_batched",
    "laminar_rope_interleaved_partial_bf16",
    "laminar_gqa_attn_bf16",
    "laminar_gqa_attn_bf16_batched",
    "laminar_gqa_attn_bf16_splitk",
    "laminar_gqa_attn_bf16_batched_splitk",
    "laminar_gqa_attn_nvfp4_splitk",
    "laminar_gqa_attn_nvfp4_splitk_batched",
    "laminar_gqa_attn_splitk_reduce",
    "laminar_gqa_attn_sink_bf16",
    "laminar_sparse_kv_attn_sink_bf16",
    "laminar_sparse_kv_attn_sink_nvfp4",
    "laminar_indexer_score_bf16",
    // MoE Routers & Routed Experts (28)
    "laminar_moe_router_sigmoid_bias_topk",
    "laminar_moe_router_softmax_topk",
    "laminar_moe_router_group_topk",
    "laminar_moe_csr_group_u32",
    "laminar_moe_mxfp4_w1_act",
    "laminar_moe_mxfp4_gate_up_swiglu",
    "laminar_moe_mxfp4_w2_combine",
    "laminar_moe_mxfp4_gate_up_swiglu_csr",
    "laminar_moe_mxfp4_w2_combine_csr",
    "laminar_moe_nvfp4_w1_act",
    "laminar_moe_nvfp4_w2_combine",
    "laminar_moe_nvfp4_gate_up_swiglu",
    "laminar_moe_nvfp4_pe_gate_up_swiglu",
    "laminar_moe_nvfp4_pe_w2_combine",
    "laminar_moe_nvfp4_pe_gate_up_swiglu_csr",
    "laminar_moe_nvfp4_pe_w2_combine_csr",
    "laminar_moe_bf16_gate_up_swiglu",
    "laminar_moe_bf16_down_combine",
    "laminar_moe_bf16_w1_relu2",
    "laminar_moe_nvfp4_w1_relu2",
    "laminar_moe_absvq4d256_gate_up_swiglu",
    "laminar_moe_absvq4d256_w2_combine",
    "laminar_moe_absvq4d256_gate_up_swiglu_csr",
    "laminar_moe_absvq4d256_w2_combine_csr",
    "laminar_moe_absvq4096_gate_up_swiglu",
    "laminar_moe_absvq4096_w2_combine",
    "laminar_moe_absvq4096_gate_up_swiglu_csr",
    "laminar_moe_absvq4096_w2_combine_csr",
    "laminar_moe_absvq8d256_gate_up_swiglu",
    "laminar_moe_absvq8d256_w2_combine",
    "laminar_moe_absvq8d256_gate_up_swiglu_csr",
    "laminar_moe_absvq8d256_w2_combine_csr",
    "laminar_moe_absvq8d16_gate_up_swiglu",
    "laminar_moe_absvq8d16_w2_combine",
    "laminar_moe_absvq8d16_gate_up_swiglu_csr",
    "laminar_moe_absvq8d16_w2_combine_csr",
    // SSM / Linear Attention (5)
    "laminar_mamba2_conv1d_silu",
    "laminar_mamba2_ssd_scan",
    "laminar_mamba_rmsnorm_gated_bf16",
    "laminar_conv1d_short_bf16",
    "laminar_delta_rule_step_bf16",
    // DFlash-2 Draft & Coupled Verification Kernels (7)
    "laminar_dflash_qk_norm_rope_kv_append",
    "laminar_dflash_conv_apply",
    "laminar_dflash_attn_bf16",
    "laminar_dflash_topk_vocab",
    "laminar_dflash_selector_score",
    "laminar_dflash_pack_taps",
    "laminar_sample_topkp_dflash_f32",
];

fn select_verified_programs() -> Vec<KernelProgram> {
    let all = canonical_core_programs();
    VERIFIED_CANONICAL_KERNELS
        .iter()
        .map(|&name| {
            all.iter()
                .find(|p| p.name == name)
                .unwrap_or_else(|| panic!("missing canonical kernel `{name}`"))
                .clone()
        })
        .collect()
}

impl GpuExecutor {
    #[expect(
        clippy::too_many_lines,
        reason = "Initializes Metal 4/3.1, CUDA, Vulkan 1.3 (ash + glslc + spirv-val), or RustCpuRuntime executors."
    )]
    fn open(cfg: &VerifyConfig) -> anyhow::Result<Self> {
        // Fast path: AOT Rust CPU backend (both `VerifyTarget::Cpu` and `VerifyTarget::CpuRust`)
        // needs 0 ms compile latency and zero cache/C++ compiler I/O.
        if matches!(cfg.target, VerifyTarget::Cpu | VerifyTarget::CpuRust) {
            let rt = RustCpuRuntime::new();
            let mut label = format!("cpu-rust-{}", rt.isa_name());
            if cfg.sanitize {
                label.push_str("+bounds-checked");
            }
            let device_name = rt.device_name();
            return Ok(Self::CpuRust {
                rt,
                label,
                device_name,
            });
        }

        let cache = KernelCache::default_dir()?;
        let programs = select_verified_programs();

        let resolved = match cfg.target {
            VerifyTarget::Auto => {
                if MetalRuntime::is_available(&cache) {
                    VerifyTarget::Metal
                } else if CudaRuntime::is_available() {
                    VerifyTarget::Cuda
                } else {
                    #[cfg(feature = "vulkan")]
                    if VulkanRuntime::is_available() {
                        VerifyTarget::Vulkan
                    } else {
                        VerifyTarget::Cpu
                    }
                    #[cfg(not(feature = "vulkan"))]
                    {
                        VerifyTarget::Cpu
                    }
                }
            }
            other => other,
        };

        match resolved {
            VerifyTarget::Metal | VerifyTarget::Metal3 => {
                if cfg.sanitize {
                    ensure!(
                        std::env::var("MTL_SHADER_VALIDATION").as_deref() == Ok("1"),
                        "Metal --sanitize requires MTL_SHADER_VALIDATION=1 to be set before MTLCreateSystemDefaultDevice(); invoke via `laminar verify --target metal --sanitize` or set MTL_SHADER_VALIDATION=1 in the environment"
                    );
                }
                let rt = MetalRuntime::new(&cache)?;
                let device_name = rt.device_name();
                let msl = emit_metal_bundle(&programs)?;
                let (ver, kind, mut label) = if resolved == VerifyTarget::Metal3 {
                    (
                        MetalLanguageVersion::Msl31,
                        ActiveBackendKind::Metal31,
                        "metal-3.1".to_owned(),
                    )
                } else if rt.supports_metal4_mpp() {
                    (
                        MetalLanguageVersion::Auto,
                        ActiveBackendKind::Metal4,
                        "metal-4.0".to_owned(),
                    )
                } else {
                    (
                        MetalLanguageVersion::Msl31,
                        ActiveBackendKind::Metal31,
                        "metal-3.1".to_owned(),
                    )
                };
                if cfg.sanitize {
                    label.push_str("+shader-validation");
                }
                let lib = rt.compile_library_with_version(&msl, ver)?;
                Ok(Self::Metal {
                    rt,
                    lib,
                    kind,
                    label,
                    device_name,
                })
            }
            VerifyTarget::Cuda => {
                let rt = CudaRuntime::new(cfg.device_ordinal, cache.clone())?;
                let cuda_src = emit_cuda_bundle(&programs, cfg.cuda_arch)?;
                let cubin_path = compile_cubin_cached(&cache, &cuda_src, cfg.cuda_arch)?;
                let mut label = format!("{}", cfg.cuda_arch);
                if cfg.sanitize {
                    label.push_str("+memcheck");
                }
                let device_name = format!("CUDA GPU #{} ({})", cfg.device_ordinal, cfg.cuda_arch);
                Ok(Self::Cuda {
                    rt,
                    cubin_path,
                    label,
                    device_name,
                })
            }
            VerifyTarget::Vulkan => {
                #[cfg(feature = "vulkan")]
                {
                    let rt = VulkanRuntime::new()?;
                    let info = rt.device_info().clone();
                    let mut pipelines = BTreeMap::new();
                    for prog in &programs {
                        let emitted = prog
                            .adapted_for(TargetArch::VulkanCoopMat)
                            .emit(TargetArch::VulkanCoopMat)
                            .with_context(|| format!("emit Vulkan GLSL for `{}`", prog.name))?;
                        let spirv = compile_glsl_cached(&emitted.source, Some(&cache))
                            .with_context(|| {
                                format!("compile GLSL -> SPIR-V for `{}`", prog.name)
                            })?;
                        let _validated = validate_spirv(&spirv)
                            .with_context(|| format!("spirv-val failed for `{}`", prog.name))?;
                        let (num_bindings, push_bytes) = prog
                            .kernel_abi()
                            .map_or((0, 0), |abi| abi.vulkan_binding_and_push_counts());
                        let pipe = rt
                            .create_pipeline_from_spirv(&spirv, num_bindings, push_bytes)
                            .with_context(|| {
                                format!("create Vulkan pipeline for `{}`", prog.name)
                            })?;
                        pipelines.insert(prog.name.clone(), pipe);
                    }
                    let mut label = format!("vulkan-{}.{}", info.api_version.0, info.api_version.1);
                    if cfg.sanitize {
                        label.push_str("+validation");
                    }
                    let device_name = info.device_name;
                    Ok(Self::Vulkan {
                        rt,
                        pipelines,
                        label,
                        device_name,
                    })
                }
                #[cfg(not(feature = "vulkan"))]
                {
                    bail!(
                        "Vulkan verify target requested, but `laminar-runtime` was built without the `vulkan` feature"
                    );
                }
            }
            VerifyTarget::Cpu | VerifyTarget::CpuRust => {
                let rt = RustCpuRuntime::new();
                let mut label = format!("cpu-rust-{}", rt.isa_name());
                if cfg.sanitize {
                    label.push_str("+bounds-checked");
                }
                let device_name = rt.device_name();
                Ok(Self::CpuRust {
                    rt,
                    label,
                    device_name,
                })
            }
            VerifyTarget::Auto => unreachable!("resolved above"),
        }
    }

    const fn kind(&self) -> ActiveBackendKind {
        match self {
            Self::Metal { kind, .. } => *kind,
            Self::Cuda { .. } => ActiveBackendKind::Cuda,
            #[cfg(feature = "vulkan")]
            Self::Vulkan { .. } => ActiveBackendKind::Vulkan,
            Self::CpuRust { .. } => ActiveBackendKind::Cpu,
        }
    }

    fn label(&self) -> &str {
        match self {
            Self::Metal { label, .. } | Self::Cuda { label, .. } | Self::CpuRust { label, .. } => {
                label
            }
            #[cfg(feature = "vulkan")]
            Self::Vulkan { label, .. } => label,
        }
    }

    fn device_name(&self) -> &str {
        match self {
            Self::Metal { device_name, .. }
            | Self::Cuda { device_name, .. }
            | Self::CpuRust { device_name, .. } => device_name,
            #[cfg(feature = "vulkan")]
            Self::Vulkan { device_name, .. } => device_name,
        }
    }

    /// Executes `steps` **twice back-to-back** over guarded device buffers (`logical + canary`).
    fn run_guarded_twice(
        &mut self,
        bufs: &[GuardedBufArg],
        steps: &[DispatchStep<'_>],
        guard_bytes: usize,
    ) -> anyhow::Result<GuardedRunResult> {
        match self {
            Self::Metal { rt, lib, .. } => {
                run_metal_guarded_twice(rt, lib, bufs, steps, guard_bytes)
            }
            Self::Cuda { rt, cubin_path, .. } => {
                run_cuda_guarded_twice(rt, cubin_path, bufs, steps, guard_bytes)
            }
            #[cfg(feature = "vulkan")]
            Self::Vulkan { rt, pipelines, .. } => {
                run_vulkan_guarded_twice(rt, pipelines, bufs, steps, guard_bytes)
            }
            Self::CpuRust { rt, .. } => run_cpu_rust_guarded_twice(rt, bufs, steps, guard_bytes),
        }
    }
}

fn pack_metal_params(scalars: &[ScalarArg]) -> Vec<u8> {
    let mut out = Vec::with_capacity(scalars.len() * 4);
    for &s in scalars {
        match s {
            ScalarArg::U32(v) => out.extend_from_slice(&v.to_le_bytes()),
            ScalarArg::F32(v) => out.extend_from_slice(&v.to_le_bytes()),
        }
    }
    out
}

fn run_metal_guarded_twice(
    rt: &MetalRuntime,
    lib: &MetalLibrary,
    bufs: &[GuardedBufArg],
    steps: &[DispatchStep<'_>],
    guard_bytes: usize,
) -> anyhow::Result<GuardedRunResult> {
    let mut dev_bufs: Vec<MetalBuffer> = Vec::with_capacity(bufs.len());
    for b in bufs {
        let total = b.initial_bytes.len() + guard_bytes;
        dev_bufs.push(rt.alloc_buffer(total)?);
    }

    let mut pipelines = Vec::with_capacity(steps.len());
    for st in steps {
        pipelines.push(rt.library_pipeline(lib, st.symbol)?);
    }

    let mut run_once = || -> anyhow::Result<(Vec<Vec<u8>>, bool)> {
        // Initialize every buffer with exact initial bytes + qNaN guard canary tail.
        for (spec, mb) in bufs.iter().zip(dev_bufs.iter_mut()) {
            let n = spec.initial_bytes.len();
            let dst = mb.as_bytes_mut();
            dst[..n].copy_from_slice(&spec.initial_bytes);
            fill_qnan_canary(&mut dst[n..], spec.canary);
        }

        for (st, pipe) in steps.iter().zip(&pipelines) {
            let bound: Vec<&MetalBuffer> = st.buf_indices.iter().map(|&i| &dev_bufs[i]).collect();
            let params = pack_metal_params(&st.scalars);
            let _ = rt.dispatch_device_buffers(pipe, &bound, &params, st.grid, st.block, 1)?;
        }

        let mut corrupted = false;
        let mut outputs = Vec::with_capacity(bufs.len());
        for (spec, mb) in bufs.iter().zip(&dev_bufs) {
            let n = spec.initial_bytes.len();
            let raw = mb.as_bytes();
            if !verify_qnan_canary_intact(&raw[n..], spec.canary) {
                corrupted = true;
            }
            if spec.is_output {
                outputs.push(raw[..n].to_vec());
            } else {
                outputs.push(Vec::new());
            }
        }
        Ok((outputs, corrupted))
    };

    let (run1, c1) = run_once()?;
    let (run2, c2) = run_once()?;
    Ok(GuardedRunResult {
        run1,
        run2,
        guard_corrupted: c1 || c2,
    })
}

fn run_cuda_guarded_twice(
    rt: &mut CudaRuntime,
    cubin_path: &Path,
    bufs: &[GuardedBufArg],
    steps: &[DispatchStep<'_>],
    guard_bytes: usize,
) -> anyhow::Result<GuardedRunResult> {
    let mut funcs = Vec::with_capacity(steps.len());
    for st in steps {
        funcs.push(rt.load_cubin_symbol(cubin_path, st.symbol)?);
    }

    let mut dev_ptrs: Vec<CuDevicePtr> = Vec::with_capacity(bufs.len());
    let mut host_staging: Vec<Vec<u8>> = Vec::with_capacity(bufs.len());
    for b in bufs {
        let total = b.initial_bytes.len() + guard_bytes;
        match rt.alloc(total) {
            Ok(ptr) => {
                dev_ptrs.push(ptr);
                let mut staged = vec![0u8; total];
                let n = b.initial_bytes.len();
                staged[..n].copy_from_slice(&b.initial_bytes);
                fill_qnan_canary(&mut staged[n..], b.canary);
                host_staging.push(staged);
            }
            Err(e) => {
                for p in dev_ptrs {
                    // SAFETY: Newly allocated idle pointers cleaned up on error.
                    let _ = unsafe { rt.free(p) };
                }
                return Err(e);
            }
        }
    }

    let exec_result = (|| -> anyhow::Result<GuardedRunResult> {
        let run_once = |rt: &CudaRuntime| -> anyhow::Result<(Vec<Vec<u8>>, bool)> {
            for (&ptr, staged) in dev_ptrs.iter().zip(&host_staging) {
                rt.copy_htod(ptr, staged)?;
            }
            for (st, &func) in steps.iter().zip(&funcs) {
                let mut ptr_vals: Vec<CuDevicePtr> =
                    st.buf_indices.iter().map(|&i| dev_ptrs[i]).collect();
                let mut scalar_u32s: Vec<u32> = st
                    .scalars
                    .iter()
                    .map(|&s| match s {
                        ScalarArg::U32(v) => v,
                        ScalarArg::F32(v) => v.to_bits(),
                    })
                    .collect();
                let mut kparams: Vec<*mut c_void> =
                    Vec::with_capacity(ptr_vals.len() + scalar_u32s.len());
                for p in &mut ptr_vals {
                    kparams.push((&raw mut *p).cast::<c_void>());
                }
                for s in &mut scalar_u32s {
                    kparams.push((&raw mut *s).cast::<c_void>());
                }
                // SAFETY: `func` was loaded from the canonical bundle with matching ABI and live device pointers.
                unsafe {
                    rt.launch_raw(func, st.grid, st.block, 0, rt.stream(), &mut kparams)?;
                }
            }
            rt.sync()?;

            let mut corrupted = false;
            let mut outputs = Vec::with_capacity(bufs.len());
            for (spec, &ptr) in bufs.iter().zip(&dev_ptrs) {
                let n = spec.initial_bytes.len();
                let mut back = vec![0u8; n + guard_bytes];
                rt.copy_dtoh(&mut back, ptr)?;
                if !verify_qnan_canary_intact(&back[n..], spec.canary) {
                    corrupted = true;
                }
                if spec.is_output {
                    outputs.push(back[..n].to_vec());
                } else {
                    outputs.push(Vec::new());
                }
            }
            Ok((outputs, corrupted))
        };

        let (run1, c1) = run_once(rt)?;
        let (run2, c2) = run_once(rt)?;
        Ok(GuardedRunResult {
            run1,
            run2,
            guard_corrupted: c1 || c2,
        })
    })();

    for p in dev_ptrs {
        // SAFETY: Stream has synchronized; freeing temporary verification buffers.
        let _ = unsafe { rt.free(p) };
    }
    exec_result
}

#[cfg(feature = "vulkan")]
fn run_vulkan_guarded_twice(
    rt: &VulkanRuntime,
    pipelines: &BTreeMap<String, VulkanPipeline>,
    bufs: &[GuardedBufArg],
    steps: &[DispatchStep<'_>],
    guard_bytes: usize,
) -> anyhow::Result<GuardedRunResult> {
    let mut vk_bufs: Vec<VulkanBuffer> = Vec::with_capacity(bufs.len());
    for b in bufs {
        let total = (b.initial_bytes.len() + guard_bytes).next_multiple_of(4);
        vk_bufs.push(rt.alloc_buffer(total)?);
    }

    let mut graph_builder = rt.begin_graph(false)?;
    for st in steps {
        let pipe = pipelines
            .get(st.symbol)
            .ok_or_else(|| anyhow::anyhow!("missing Vulkan pipeline for `{}`", st.symbol))?;
        let bound: Vec<&VulkanBuffer> = st.buf_indices.iter().map(|&i| &vk_bufs[i]).collect();
        let pc = pack_metal_params(&st.scalars);
        graph_builder.add_dispatch(pipe, &bound, &pc, st.grid, true)?;
    }
    let graph = graph_builder.build()?;

    let mut run_once = || -> anyhow::Result<(Vec<Vec<u8>>, bool)> {
        for (spec, vb) in bufs.iter().zip(vk_bufs.iter_mut()) {
            let n = spec.initial_bytes.len();
            let dst = vb.as_mut_slice();
            dst[..n].copy_from_slice(&spec.initial_bytes);
            fill_qnan_canary(&mut dst[n..n + guard_bytes], spec.canary);
        }

        graph.replay()?;

        let mut corrupted = false;
        let mut outputs = Vec::with_capacity(bufs.len());
        for (spec, vb) in bufs.iter().zip(&vk_bufs) {
            let n = spec.initial_bytes.len();
            let raw = vb.as_slice();
            if !verify_qnan_canary_intact(&raw[n..n + guard_bytes], spec.canary) {
                corrupted = true;
            }
            if spec.is_output {
                outputs.push(raw[..n].to_vec());
            } else {
                outputs.push(Vec::new());
            }
        }
        Ok((outputs, corrupted))
    };

    let (run1, c1) = run_once()?;
    let (run2, c2) = run_once()?;
    Ok(GuardedRunResult {
        run1,
        run2,
        guard_corrupted: c1 || c2,
    })
}

fn run_cpu_rust_guarded_twice(
    rt: &RustCpuRuntime,
    bufs: &[GuardedBufArg],
    steps: &[DispatchStep<'_>],
    guard_bytes: usize,
) -> anyhow::Result<GuardedRunResult> {
    let logical_lens: Vec<usize> = bufs.iter().map(|b| b.initial_bytes.len()).collect();

    let run_once = || -> anyhow::Result<(Vec<Vec<u8>>, bool)> {
        let mut host_bufs: Vec<Vec<u8>> = bufs
            .iter()
            .map(|spec| {
                let n = spec.initial_bytes.len();
                let mut v = vec![0u8; n + guard_bytes];
                v[..n].copy_from_slice(&spec.initial_bytes);
                fill_qnan_canary(&mut v[n..], spec.canary);
                v
            })
            .collect();

        for st in steps {
            let scalars: Vec<RustCpuScalar> = st
                .scalars
                .iter()
                .map(|&s| match s {
                    ScalarArg::U32(v) => RustCpuScalar::U32(v),
                    ScalarArg::F32(v) => RustCpuScalar::F32(v),
                })
                .collect();
            with_disjoint_logical_slices(
                &mut host_bufs,
                &st.buf_indices,
                &logical_lens,
                |slices| rt.dispatch(st.symbol, slices, &scalars),
            )?;
        }

        let mut corrupted = false;
        let mut outputs = Vec::with_capacity(bufs.len());
        for (spec, hb) in bufs.iter().zip(&host_bufs) {
            let n = spec.initial_bytes.len();
            if !verify_qnan_canary_intact(&hb[n..], spec.canary) {
                corrupted = true;
            }
            if spec.is_output {
                outputs.push(hb[..n].to_vec());
            } else {
                outputs.push(Vec::new());
            }
        }
        Ok((outputs, corrupted))
    };

    let (run1, c1) = run_once()?;
    let (run2, c2) = run_once()?;
    Ok(GuardedRunResult {
        run1,
        run2,
        guard_corrupted: c1 || c2,
    })
}

// ---------------------------------------------------------------------------
// Deterministic Input Synthesizers (using `crate::parity` + Stress Regimes)
// ---------------------------------------------------------------------------

fn bf16_slice_to_bytes(vals: &[u16]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn bytes_to_bf16_vec(bytes: &[u8]) -> Vec<u16> {
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&c| u16::from_le_bytes(c))
        .collect()
}

fn f32_slice_to_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn u32_slice_to_bytes(vals: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn synth_bf16(elems: usize, suite: TestInputSuite, seed: u64) -> Vec<u16> {
    let bytes = synthesize_buffer_for_role(
        &NumberFormat::BF16,
        QuantRole::Activation,
        None,
        elems * 2,
        suite,
        seed,
    );
    bytes_to_bf16_vec(&bytes)
}

fn synth_nvfp4_weights(rows: usize, k: usize, stress: bool, seed: u64) -> (Vec<u8>, Vec<u8>, f32) {
    let half_k = k / 2;
    let n_blk = k / 16;
    if !stress {
        let w_u8 = synthesize_buffer_for_role(
            &NumberFormat::FP4_E2M1,
            QuantRole::Payload,
            None,
            rows * half_k,
            TestInputSuite::NormalRandom,
            seed,
        );
        let sc_u8 = synthesize_buffer_for_role(
            &NumberFormat::FP8_E4M3,
            QuantRole::BlockScale { group_size: 16 },
            None,
            rows * n_blk,
            TestInputSuite::NormalRandom,
            seed.wrapping_add(1),
        );
        return (w_u8, sc_u8, 0.5_f32);
    }

    // ScaleRescaleStress: deliberately exercise E4M3 scales >= 4.0 (4.0, 16.0, 64.0, 448.0 ->
    // v_max = 24..2688, directly catching any FP16 * 16384.0h fast-math overflow!) AND
    // subnormal 1/512 scales, paired with rescuing gs2 = 1/512 so final BF16 outputs stay finite.
    let stress_scales_f64 = [4.0, 16.0, 64.0, 448.0, 1.0 / 512.0, 8.0, 32.0, 128.0];
    let stress_sc_bytes: Vec<u8> = stress_scales_f64
        .iter()
        .map(|&s| f64_to_fp8_e4m3(s))
        .collect();
    let mut w_u8 = vec![0u8; rows * half_k];
    let mut sc_u8 = vec![0u8; rows * n_blk];
    let mut x = seed ^ 0xA5A5_5A5A_1234_5678;
    let mut next_u64 = || {
        x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = x;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };
    for (i, b) in w_u8.iter_mut().enumerate() {
        // Include max E2M1 nibbles (±6.0 -> 0x7 / 0xF) alternating signs so sums stay well-conditioned.
        let lo = if i.is_multiple_of(4) {
            if (i / 4).is_multiple_of(2) { 0x7 } else { 0xF }
        } else {
            (next_u64() & 0xF) as u8
        };
        let hi = if i.is_multiple_of(4) {
            if (i / 4).is_multiple_of(2) { 0xF } else { 0x7 }
        } else {
            ((next_u64() >> 4) & 0xF) as u8
        };
        *b = lo | (hi << 4);
    }
    for (i, s) in sc_u8.iter_mut().enumerate() {
        *s = stress_sc_bytes[i % stress_sc_bytes.len()];
    }
    (w_u8, sc_u8, 1.0_f32 / 512.0_f32)
}

fn bf16_vec_to_f64(vals: &[u16]) -> Vec<f64> {
    vals.iter().map(|&b| bf16_to_f64(b)).collect()
}

fn synth_mxfp4_weights(rows: usize, k: usize, seed: u64) -> (Vec<u8>, Vec<u8>) {
    assert!(k.is_multiple_of(32), "MXFP4 k must be multiple of 32");
    let half_k = k / 2;
    let n_blk = k / 32;
    let w_u8 = synthesize_buffer_for_role(
        &NumberFormat::FP4_E2M1,
        QuantRole::Payload,
        None,
        rows * half_k,
        TestInputSuite::NormalRandom,
        seed,
    );
    // UE8M0 exponents in 123..=131 (2^-4 .. 2^4) — non-zero, finite, well-conditioned.
    let mut sc_u8 = vec![127u8; rows * n_blk];
    for (i, s) in sc_u8.iter_mut().enumerate() {
        *s = 123u8 + ((i.wrapping_mul(7).wrapping_add(seed as usize)) % 9) as u8;
    }
    (w_u8, sc_u8)
}

fn concat_slices(slices: &[&[u8]]) -> Vec<u8> {
    let total: usize = slices.iter().map(|s| s.len()).sum();
    let mut out = Vec::with_capacity(total);
    for s in slices {
        out.extend_from_slice(s);
    }
    out
}

fn bytes_to_f32_vec(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect()
}

// ---------------------------------------------------------------------------
// Per-Family Canonical Contract Runners
// ---------------------------------------------------------------------------

#[expect(
    clippy::too_many_lines,
    reason = "Verifies all 6 canonical norm/elementwise/utility kernels against pure-Rust f64 oracles."
)]
fn verify_norm_suite(
    exec: &mut GpuExecutor,
    cfg: &VerifyConfig,
    results: &mut Vec<VerifyCaseResult>,
) -> anyhow::Result<()> {
    let guard = cfg.guard_canary_bytes;
    let backend = exec.label().to_owned();

    // 1. laminar_rmsnorm_bf16 (Standard + OnePlusW + non-power-of-two dim)
    for (case_name, dim, plus_one, suite_tag) in [
        (
            "standard_d256",
            256usize,
            0u32,
            VerifyInputSuite::NormalRandom,
        ),
        (
            "one_plus_w_d512",
            512usize,
            1u32,
            VerifyInputSuite::NormalRandom,
        ),
        (
            "partial_d192_1p",
            192usize,
            1u32,
            VerifyInputSuite::PartialTileAndRingWrap,
        ),
    ] {
        if !cfg.stress && suite_tag != VerifyInputSuite::NormalRandom {
            continue;
        }
        let rows = 5usize;
        let eps = 1e-6_f32;
        let x = synth_bf16(rows * dim, TestInputSuite::NormalRandom, 101 + dim as u64);
        let w = synth_bf16(dim, TestInputSuite::NormalRandom, 202 + dim as u64);
        let mode = if plus_one != 0 {
            NormWeightMode::OnePlusW
        } else {
            NormWeightMode::Standard
        };
        let expected = bf16_vec_to_f64(&ref_rmsnorm_bf16(
            &x,
            Some(&w),
            rows,
            dim,
            f64::from(eps),
            mode,
        ));
        let bufs = vec![
            GuardedBufArg::input_bf16(&x),
            GuardedBufArg::input_bf16(&w),
            GuardedBufArg::output_bf16(rows * dim),
        ];
        let steps = vec![DispatchStep {
            symbol: "laminar_rmsnorm_bf16",
            buf_indices: vec![0, 1, 2],
            scalars: vec![
                ScalarArg::F32(eps),
                ScalarArg::U32(dim as u32),
                ScalarArg::U32(rows as u32),
                ScalarArg::U32(plus_one),
            ],
            grid: [rows as u32, 1, 1],
            block: [256, 1, 1],
        }];
        let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
        let contract = VerifyContract {
            max_abs_err: 0.04,
            max_rel_l2_err: 1.5e-2,
            guard_canary_bytes: guard,
            ..VerifyContract::default()
        };
        results.push(evaluate_output_contract(
            "laminar_rmsnorm_bf16",
            case_name,
            suite_tag,
            &backend,
            OutputElemFormat::Bf16,
            &expected,
            &out.run1[2],
            &out.run2[2],
            out.guard_corrupted,
            &contract,
        ));
    }

    // 2. laminar_post_norm_add_rmsnorm_bf16 (verifies both mutated residual & out_normed)
    {
        let rows = 4usize;
        let dim = 256usize;
        let post_eps = 1e-6_f32;
        let next_eps = 1e-5_f32;
        let residual = synth_bf16(rows * dim, TestInputSuite::NormalRandom, 301);
        let sub_out = synth_bf16(rows * dim, TestInputSuite::NormalRandom, 302);
        let w_post = synth_bf16(dim, TestInputSuite::NormalRandom, 303);
        let w_next = synth_bf16(dim, TestInputSuite::NormalRandom, 304);
        let mut ref_res = residual.clone();
        let ref_norm = ref_post_norm_add_rmsnorm_bf16(
            &mut ref_res,
            &sub_out,
            &w_post,
            &w_next,
            rows,
            dim,
            f64::from(post_eps),
            f64::from(next_eps),
            true,
        );
        let bufs = vec![
            GuardedBufArg::inout_bf16(&residual),
            GuardedBufArg::input_bf16(&sub_out),
            GuardedBufArg::input_bf16(&w_post),
            GuardedBufArg::input_bf16(&w_next),
            GuardedBufArg::output_bf16(rows * dim),
        ];
        let steps = vec![DispatchStep {
            symbol: "laminar_post_norm_add_rmsnorm_bf16",
            buf_indices: vec![0, 1, 2, 3, 4],
            scalars: vec![
                ScalarArg::F32(post_eps),
                ScalarArg::F32(next_eps),
                ScalarArg::U32(dim as u32),
                ScalarArg::U32(rows as u32),
                ScalarArg::U32(1),
            ],
            grid: [rows as u32, 1, 1],
            block: [256, 1, 1],
        }];
        let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
        let contract = VerifyContract {
            max_abs_err: 0.05,
            max_rel_l2_err: 1.5e-2,
            guard_canary_bytes: guard,
            ..VerifyContract::default()
        };
        results.push(evaluate_output_contract(
            "laminar_post_norm_add_rmsnorm_bf16",
            "fused_residual_and_next",
            VerifyInputSuite::NormalRandom,
            &backend,
            OutputElemFormat::Bf16,
            &bf16_vec_to_f64(&ref_norm),
            &out.run1[4],
            &out.run2[4],
            out.guard_corrupted,
            &contract,
        ));
    }

    // 3. laminar_swiglu_bf16 (partial non-aligned element count = 1031)
    {
        let n_elems = 1031usize;
        let gate = synth_bf16(n_elems, TestInputSuite::NormalRandom, 401);
        let up = synth_bf16(n_elems, TestInputSuite::NormalRandom, 402);
        let expected = bf16_vec_to_f64(&ref_swiglu_bf16(&gate, &up));
        let bufs = vec![
            GuardedBufArg::input_bf16(&gate),
            GuardedBufArg::input_bf16(&up),
            GuardedBufArg::output_bf16(n_elems),
        ];
        let steps = vec![DispatchStep {
            symbol: "laminar_swiglu_bf16",
            buf_indices: vec![0, 1, 2],
            scalars: vec![ScalarArg::U32(n_elems as u32)],
            grid: [(n_elems as u32).div_ceil(256), 1, 1],
            block: [256, 1, 1],
        }];
        let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
        let contract = VerifyContract {
            max_abs_err: 0.02,
            max_rel_l2_err: 1.5e-2,
            guard_canary_bytes: guard,
            ..VerifyContract::default()
        };
        results.push(evaluate_output_contract(
            "laminar_swiglu_bf16",
            "partial_n1031",
            VerifyInputSuite::PartialTileAndRingWrap,
            &backend,
            OutputElemFormat::Bf16,
            &expected,
            &out.run1[2],
            &out.run2[2],
            out.guard_corrupted,
            &contract,
        ));
    }

    // 3b. laminar_relu2_bf16 (partial non-aligned element count = 1031, signed inputs)
    {
        let n_elems = 1031usize;
        let x = synth_bf16(n_elems, TestInputSuite::NormalRandom, 451);
        let expected = bf16_vec_to_f64(&ref_relu2_bf16(&x));
        let bufs = vec![
            GuardedBufArg::input_bf16(&x),
            GuardedBufArg::output_bf16(n_elems),
        ];
        let steps = vec![DispatchStep {
            symbol: "laminar_relu2_bf16",
            buf_indices: vec![0, 1],
            scalars: vec![ScalarArg::U32(n_elems as u32)],
            grid: [(n_elems as u32).div_ceil(256), 1, 1],
            block: [256, 1, 1],
        }];
        let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
        let contract = VerifyContract {
            max_abs_err: 0.02,
            max_rel_l2_err: 1.5e-2,
            guard_canary_bytes: guard,
            ..VerifyContract::default()
        };
        results.push(evaluate_output_contract(
            "laminar_relu2_bf16",
            "partial_n1031",
            VerifyInputSuite::PartialTileAndRingWrap,
            &backend,
            OutputElemFormat::Bf16,
            &expected,
            &out.run1[1],
            &out.run2[1],
            out.guard_corrupted,
            &contract,
        ));
    }

    // 4. laminar_add_inplace_bf16 (partial non-aligned element count = 1029)
    {
        let n_elems = 1029usize;
        let a = synth_bf16(n_elems, TestInputSuite::NormalRandom, 501);
        let b = synth_bf16(n_elems, TestInputSuite::NormalRandom, 502);
        let mut expected_bf16 = a.clone();
        ref_add_inplace_bf16(&mut expected_bf16, &b);
        let bufs = vec![GuardedBufArg::inout_bf16(&a), GuardedBufArg::input_bf16(&b)];
        let steps = vec![DispatchStep {
            symbol: "laminar_add_inplace_bf16",
            buf_indices: vec![0, 1],
            scalars: vec![ScalarArg::U32(n_elems as u32)],
            grid: [(n_elems as u32).div_ceil(256), 1, 1],
            block: [256, 1, 1],
        }];
        let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
        let contract = VerifyContract {
            max_abs_err: 0.02,
            max_rel_l2_err: 1.5e-2,
            guard_canary_bytes: guard,
            ..VerifyContract::default()
        };
        results.push(evaluate_output_contract(
            "laminar_add_inplace_bf16",
            "partial_n1029",
            VerifyInputSuite::PartialTileAndRingWrap,
            &backend,
            OutputElemFormat::Bf16,
            &bf16_vec_to_f64(&expected_bf16),
            &out.run1[0],
            &out.run2[0],
            out.guard_corrupted,
            &contract,
        ));
    }

    // 5. laminar_embed_nvfp4_bf16 (NormalRandom + ScaleRescaleStress with apply_norm)
    for (case_name, stress, apply_norm) in [
        ("normal_norm1", false, 1u32),
        ("scale_rescale_stress_norm0", true, 0u32),
    ] {
        if stress && !cfg.stress {
            continue;
        }
        let vocab = 16usize;
        let hidden = 256usize;
        let token_ids = vec![3u32, 0, 15, 7];
        let (w_u8, sc_u8, gs2) = synth_nvfp4_weights(vocab, hidden, stress, 601);
        let eps = 1e-6_f32;
        let expected = bf16_vec_to_f64(&ref_embed_nvfp4_bf16(
            &token_ids,
            &w_u8,
            &sc_u8,
            hidden,
            f64::from(gs2),
            f64::from(eps),
            apply_norm != 0,
        ));
        let bufs = vec![
            GuardedBufArg::input_u32(&token_ids),
            GuardedBufArg::input_u8(w_u8),
            GuardedBufArg::input_u8(sc_u8),
            GuardedBufArg::output_bf16(token_ids.len() * hidden),
        ];
        let steps = vec![DispatchStep {
            symbol: "laminar_embed_nvfp4_bf16",
            buf_indices: vec![0, 1, 2, 3],
            scalars: vec![
                ScalarArg::F32(gs2),
                ScalarArg::F32(eps),
                ScalarArg::U32(hidden as u32),
                ScalarArg::U32(token_ids.len() as u32),
                ScalarArg::U32(apply_norm),
            ],
            grid: [token_ids.len() as u32, 1, 1],
            block: [256, 1, 1],
        }];
        let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
        let contract = VerifyContract {
            max_abs_err: if stress { 0.08 } else { 0.04 },
            max_rel_l2_err: 1.5e-2,
            guard_canary_bytes: guard,
            ..VerifyContract::default()
        };
        results.push(evaluate_output_contract(
            "laminar_embed_nvfp4_bf16",
            case_name,
            if stress {
                VerifyInputSuite::ScaleRescaleStress
            } else {
                VerifyInputSuite::NormalRandom
            },
            &backend,
            OutputElemFormat::Bf16,
            &expected,
            &out.run1[3],
            &out.run2[3],
            out.guard_corrupted,
            &contract,
        ));
    }

    // 6. laminar_argmax_f32 (non-mult-of-4 vocab=1027 + tie breaking + all-negative row)
    {
        let n_rows = 4usize;
        let vocab = 1027usize;
        let mut logits = vec![0.0_f32; n_rows * vocab];
        for r in 0..n_rows {
            for v in 0..vocab {
                let x = ((r * 31 + v) as f32 * 0.13).sin() * 5.0;
                logits[r * vocab + v] = if r == 2 { -10.0 - x.abs() } else { x };
            }
        }
        // Plant exact tie in row 1 at indices 42 and 900 -> lowest index 42 must win!
        logits[vocab + 42] = 99.5;
        logits[vocab + 900] = 99.5;
        // Plant max in the non-float4 tail of row 3 (index 1026).
        logits[3 * vocab + 1026] = 123.25;

        let expected: Vec<f64> = ref_argmax_f32(&logits, n_rows, vocab)
            .into_iter()
            .map(f64::from)
            .collect();
        let bufs = vec![
            GuardedBufArg::input_f32(&logits),
            GuardedBufArg::output_u32(n_rows),
        ];
        let steps = vec![DispatchStep {
            symbol: "laminar_argmax_f32",
            buf_indices: vec![0, 1],
            scalars: vec![ScalarArg::U32(n_rows as u32), ScalarArg::U32(vocab as u32)],
            grid: [n_rows as u32, 1, 1],
            block: [256, 1, 1],
        }];
        let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
        let contract = VerifyContract {
            max_abs_err: 0.0,
            max_rel_l2_err: 0.0,
            guard_canary_bytes: guard,
            ..VerifyContract::default()
        };
        results.push(evaluate_output_contract(
            "laminar_argmax_f32",
            "tail_vocab1027_tiebreak",
            VerifyInputSuite::PartialTileAndRingWrap,
            &backend,
            OutputElemFormat::U32,
            &expected,
            &out.run1[1],
            &out.run2[1],
            out.guard_corrupted,
            &contract,
        ));
    }

    // 7. laminar_quant_act_nvfp4 (Four-Over-Six NVFP4 activation quantizer: Normal + wide-range odd n_blk)
    for (case_name, m, k, stress, suite_tag) in [
        (
            "normal_m4_k256",
            4usize,
            256usize,
            false,
            VerifyInputSuite::NormalRandom,
        ),
        (
            "stress_m3_k144_wide_range",
            3usize,
            144usize,
            true,
            VerifyInputSuite::ScaleRescaleStress,
        ),
    ] {
        if !cfg.stress && stress {
            continue;
        }
        let mut x = synth_bf16(m * k, TestInputSuite::NormalRandom, 651 + k as u64);
        if stress {
            for r in 0..m {
                let mult = match r {
                    0 => 48.0,
                    1 => 0.015,
                    _ => 180.0,
                };
                for c in 0..k {
                    x[r * k + c] = f64_to_bf16(bf16_to_f64(x[r * k + c]) * mult);
                }
            }
        }
        let ref_q = ref_quant_act_nvfp4(&x, m, k);
        let bufs = vec![
            GuardedBufArg::input_bf16(&x),
            GuardedBufArg::output_u8(m * (k / 2)),
            GuardedBufArg::output_u8(m * (k / 16)),
            GuardedBufArg::output_f32(m),
        ];
        let steps = vec![DispatchStep {
            symbol: "laminar_quant_act_nvfp4",
            buf_indices: vec![0, 1, 2, 3],
            scalars: vec![ScalarArg::U32(m as u32), ScalarArg::U32(k as u32)],
            grid: [m as u32, 1, 1],
            block: [256, 1, 1],
        }];
        let out = exec.run_guarded_twice(&bufs, &steps, guard)?;

        let decode_mat = |u8_b: &[u8], sc_b: &[u8], outer_b: &[f32]| -> Vec<f64> {
            let n_blk = k / 16;
            let half_k = k / 2;
            let mut vals = Vec::with_capacity(m * k);
            for (r, &outer_r) in outer_b.iter().enumerate().take(m) {
                for b in 0..n_blk {
                    vals.extend_from_slice(&dequant_nvfp4_block16(
                        &u8_b[r * half_k + b * 8..r * half_k + (b + 1) * 8],
                        sc_b[r * n_blk + b],
                        f64::from(outer_r),
                    ));
                }
            }
            vals
        };
        let ref_deq = decode_mat(&ref_q.x_u8, &ref_q.x_sc, &ref_q.x_outer);
        let g1_outer = bytes_to_f32_vec(&out.run1[3]);
        let g2_outer = bytes_to_f32_vec(&out.run2[3]);
        let g1_deq: Vec<f32> = decode_mat(&out.run1[1], &out.run1[2], &g1_outer)
            .into_iter()
            .map(|v| v as f32)
            .collect();
        let g2_deq: Vec<f32> = decode_mat(&out.run2[1], &out.run2[2], &g2_outer)
            .into_iter()
            .map(|v| v as f32)
            .collect();
        let det_all =
            out.run1[1] == out.run2[1] && out.run1[2] == out.run2[2] && out.run1[3] == out.run2[3];
        let contract = VerifyContract {
            max_abs_err: if stress { 12.0 } else { 0.15 },
            max_rel_l2_err: 3.0e-2,
            guard_canary_bytes: guard,
            ..VerifyContract::default()
        };
        let mut res = evaluate_output_contract(
            "laminar_quant_act_nvfp4",
            case_name,
            suite_tag,
            &backend,
            OutputElemFormat::F32,
            &ref_deq,
            &f32_slice_to_bytes(&g1_deq),
            &f32_slice_to_bytes(&g2_deq),
            out.guard_corrupted,
            &contract,
        );
        if !det_all {
            res.deterministic = false;
            res.passed = false;
            res.failure_reason = Some("non-deterministic NVFP4 quantizer output bytes".to_owned());
        }
        results.push(res);
    }

    // 8. laminar_quant_act_fp8_e4m3 (Per-row dynamic FP8 E4M3 activation quantizer: Normal + odd k=263)
    for (case_name, m, k, stress, suite_tag) in [
        (
            "normal_m4_k256",
            4usize,
            256usize,
            false,
            VerifyInputSuite::NormalRandom,
        ),
        (
            "partial_m3_k263_wide_range",
            3usize,
            263usize,
            true,
            VerifyInputSuite::PartialTileAndRingWrap,
        ),
    ] {
        if !cfg.stress && stress {
            continue;
        }
        let mut x = synth_bf16(m * k, TestInputSuite::NormalRandom, 671 + k as u64);
        if stress {
            for r in 0..m {
                let mult = match r {
                    0 => 90.0,
                    1 => 0.005,
                    _ => 320.0,
                };
                for c in 0..k {
                    x[r * k + c] = f64_to_bf16(bf16_to_f64(x[r * k + c]) * mult);
                }
            }
        }
        let ref_q = ref_quant_act_fp8_e4m3(&x, m, k);
        let bufs = vec![
            GuardedBufArg::input_bf16(&x),
            GuardedBufArg::output_u8(m * k),
            GuardedBufArg::output_f32(m),
        ];
        let steps = vec![DispatchStep {
            symbol: "laminar_quant_act_fp8_e4m3",
            buf_indices: vec![0, 1, 2],
            scalars: vec![ScalarArg::U32(m as u32), ScalarArg::U32(k as u32)],
            grid: [m as u32, 1, 1],
            block: [256, 1, 1],
        }];
        let out = exec.run_guarded_twice(&bufs, &steps, guard)?;

        let decode_fp8 = |fp8_b: &[u8], sc_b: &[f32]| -> Vec<f64> {
            let mut vals = Vec::with_capacity(m * k);
            for (r, &sc_r) in sc_b.iter().enumerate().take(m) {
                for c in 0..k {
                    vals.push(fp8_e4m3_to_f64(fp8_b[r * k + c]) * f64::from(sc_r));
                }
            }
            vals
        };
        let ref_deq = decode_fp8(&ref_q.x_fp8, &ref_q.x_scale);
        let g1_sc = bytes_to_f32_vec(&out.run1[2]);
        let g2_sc = bytes_to_f32_vec(&out.run2[2]);
        let g1_deq: Vec<f32> = decode_fp8(&out.run1[1], &g1_sc)
            .into_iter()
            .map(|v| v as f32)
            .collect();
        let g2_deq: Vec<f32> = decode_fp8(&out.run2[1], &g2_sc)
            .into_iter()
            .map(|v| v as f32)
            .collect();
        let det_all = out.run1[1] == out.run2[1] && out.run1[2] == out.run2[2];
        let contract = VerifyContract {
            max_abs_err: if stress { 4.0 } else { 0.05 },
            max_rel_l2_err: 1.5e-2,
            guard_canary_bytes: guard,
            ..VerifyContract::default()
        };
        let mut res = evaluate_output_contract(
            "laminar_quant_act_fp8_e4m3",
            case_name,
            suite_tag,
            &backend,
            OutputElemFormat::F32,
            &ref_deq,
            &f32_slice_to_bytes(&g1_deq),
            &f32_slice_to_bytes(&g2_deq),
            out.guard_corrupted,
            &contract,
        );
        if !det_all {
            res.deterministic = false;
            res.passed = false;
            res.failure_reason = Some("non-deterministic FP8 quantizer output bytes".to_owned());
        }
        results.push(res);
    }

    Ok(())
}

#[expect(
    clippy::too_many_lines,
    reason = "Verifies NVFP4 GEMV, small-batch GEMM, and large-tile prefill GEMM under NormalRandom, ScaleRescaleStress, and PartialTile shapes."
)]
fn verify_gemm_suite(
    exec: &mut GpuExecutor,
    cfg: &VerifyConfig,
    results: &mut Vec<VerifyCaseResult>,
) -> anyhow::Result<()> {
    let guard = cfg.guard_canary_bytes;
    let backend = exec.label().to_owned();
    let kind = exec.kind();

    // 7. laminar_gemv_nvfp4_bf16 (M=1 GEMV: NormalRandom + ScaleRescaleStress + odd N & odd n_blk)
    for (case_name, n, k, stress, suite_tag) in [
        (
            "normal_n32_k256",
            32usize,
            256usize,
            false,
            VerifyInputSuite::NormalRandom,
        ),
        (
            "scale_rescale_stress_n29_k256",
            29usize,
            256usize,
            true,
            VerifyInputSuite::ScaleRescaleStress,
        ),
        (
            "odd_nblk_n19_k144",
            19usize,
            144usize,
            false,
            VerifyInputSuite::PartialTileAndRingWrap,
        ),
    ] {
        if !cfg.stress && suite_tag != VerifyInputSuite::NormalRandom {
            continue;
        }
        let x = synth_bf16(k, TestInputSuite::NormalRandom, 701 + n as u64);
        let (w_u8, sc_u8, gs2) = synth_nvfp4_weights(n, k, stress, 711 + k as u64);
        let Nvfp4GemmOutput::Bf16(ref_y) = ref_gemm_nvfp4_w4a16(
            &x,
            1,
            k,
            &Nvfp4GemmInput::Single {
                w_u8: &w_u8,
                sc_u8: &sc_u8,
                n,
                gs2: f64::from(gs2),
            },
        ) else {
            unreachable!()
        };
        let bufs = vec![
            GuardedBufArg::input_bf16(&x),
            GuardedBufArg::input_u8(w_u8),
            GuardedBufArg::input_u8(sc_u8),
            GuardedBufArg::output_bf16(n),
        ];
        let steps = vec![DispatchStep {
            symbol: "laminar_gemv_nvfp4_bf16",
            buf_indices: vec![0, 1, 2, 3],
            scalars: vec![
                ScalarArg::F32(gs2),
                ScalarArg::U32(n as u32),
                ScalarArg::U32(k as u32),
            ],
            grid: [(n as u32).div_ceil(8), 1, 1],
            block: [128, 1, 1],
        }];
        let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
        let contract = VerifyContract {
            max_abs_err: if stress { 0.4 } else { 0.15 },
            max_rel_l2_err: 2.0e-2,
            guard_canary_bytes: guard,
            ..VerifyContract::default()
        };
        results.push(evaluate_output_contract(
            "laminar_gemv_nvfp4_bf16",
            case_name,
            suite_tag,
            &backend,
            OutputElemFormat::Bf16,
            &bf16_vec_to_f64(&ref_y),
            &out.run1[3],
            &out.run2[3],
            out.guard_corrupted,
            &contract,
        ));
    }

    // 8. laminar_gemm_nvfp4_bf16 (Small-M tiled GEMM: NormalRandom + ScaleRescaleStress + partial M/N)
    let small_m_block = match kind {
        ActiveBackendKind::Metal4 => [256, 1, 1],
        ActiveBackendKind::Metal31 => [64, 1, 1],
        ActiveBackendKind::Cuda => [128, 1, 1],
        ActiveBackendKind::Vulkan | ActiveBackendKind::Cpu => [16, 16, 1],
    };
    for (case_name, m, n, k, stress, suite_tag) in [
        (
            "normal_m16_n32_k256",
            16usize,
            32usize,
            256usize,
            false,
            VerifyInputSuite::NormalRandom,
        ),
        (
            "scale_rescale_stress_m12_n24",
            12usize,
            24usize,
            256usize,
            true,
            VerifyInputSuite::ScaleRescaleStress,
        ),
        (
            "partial_m5_n19_k128",
            5usize,
            19usize,
            128usize,
            false,
            VerifyInputSuite::PartialTileAndRingWrap,
        ),
    ] {
        if !cfg.stress && suite_tag != VerifyInputSuite::NormalRandom {
            continue;
        }
        let x = synth_bf16(m * k, TestInputSuite::NormalRandom, 801 + m as u64);
        let (w_u8, sc_u8, gs2) = synth_nvfp4_weights(n, k, stress, 811 + n as u64);
        let Nvfp4GemmOutput::Bf16(ref_y) = ref_gemm_nvfp4_w4a16(
            &x,
            m,
            k,
            &Nvfp4GemmInput::Single {
                w_u8: &w_u8,
                sc_u8: &sc_u8,
                n,
                gs2: f64::from(gs2),
            },
        ) else {
            unreachable!()
        };
        let bufs = vec![
            GuardedBufArg::input_bf16(&x),
            GuardedBufArg::input_u8(w_u8),
            GuardedBufArg::input_u8(sc_u8),
            GuardedBufArg::output_bf16(m * n),
        ];
        let steps = vec![DispatchStep {
            symbol: "laminar_gemm_nvfp4_bf16",
            buf_indices: vec![0, 1, 2, 3],
            scalars: vec![
                ScalarArg::F32(gs2),
                ScalarArg::U32(m as u32),
                ScalarArg::U32(n as u32),
                ScalarArg::U32(k as u32),
            ],
            grid: [(n as u32).div_ceil(16), (m as u32).div_ceil(16), 1],
            block: small_m_block,
        }];
        let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
        let contract = VerifyContract {
            max_abs_err: if stress { 0.5 } else { 0.15 },
            max_rel_l2_err: 2.0e-2,
            guard_canary_bytes: guard,
            ..VerifyContract::default()
        };
        results.push(evaluate_output_contract(
            "laminar_gemm_nvfp4_bf16",
            case_name,
            suite_tag,
            &backend,
            OutputElemFormat::Bf16,
            &bf16_vec_to_f64(&ref_y),
            &out.run1[3],
            &out.run2[3],
            out.guard_corrupted,
            &contract,
        ));
    }

    // 9. laminar_gemm_nvfp4_prefill_bf16 (Large-tile prefill GEMM: Normal + Stress + Partial M/N)
    for (case_name, m, n, k, stress, suite_tag) in [
        (
            "normal_m128_n64_k128",
            128usize,
            64usize,
            128usize,
            false,
            VerifyInputSuite::NormalRandom,
        ),
        (
            "scale_rescale_stress_m73_n70",
            73usize,
            70usize,
            128usize,
            true,
            VerifyInputSuite::ScaleRescaleStress,
        ),
    ] {
        if !cfg.stress && suite_tag != VerifyInputSuite::NormalRandom {
            continue;
        }
        let x = synth_bf16(m * k, TestInputSuite::NormalRandom, 901 + m as u64);
        let (w_u8, sc_u8, gs2) = synth_nvfp4_weights(n, k, stress, 911 + n as u64);
        let Nvfp4GemmOutput::Bf16(ref_y) = ref_gemm_nvfp4_w4a16(
            &x,
            m,
            k,
            &Nvfp4GemmInput::Single {
                w_u8: &w_u8,
                sc_u8: &sc_u8,
                n,
                gs2: f64::from(gs2),
            },
        ) else {
            unreachable!()
        };
        let bufs = vec![
            GuardedBufArg::input_bf16(&x),
            GuardedBufArg::input_u8(w_u8),
            GuardedBufArg::input_u8(sc_u8),
            GuardedBufArg::output_bf16(m * n),
        ];
        let tile_m = match kind {
            ActiveBackendKind::Cuda | ActiveBackendKind::Vulkan | ActiveBackendKind::Cpu => 64u32,
            ActiveBackendKind::Metal4 | ActiveBackendKind::Metal31 => 128u32,
        };
        let steps = vec![DispatchStep {
            symbol: "laminar_gemm_nvfp4_prefill_bf16",
            buf_indices: vec![0, 1, 2, 3],
            scalars: vec![
                ScalarArg::F32(gs2),
                ScalarArg::U32(m as u32),
                ScalarArg::U32(n as u32),
                ScalarArg::U32(k as u32),
            ],
            grid: [(n as u32).div_ceil(64), (m as u32).div_ceil(tile_m), 1],
            block: [128, 1, 1],
        }];
        let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
        let contract = VerifyContract {
            max_abs_err: if stress { 0.5 } else { 0.2 },
            max_rel_l2_err: 2.0e-2,
            guard_canary_bytes: guard,
            ..VerifyContract::default()
        };
        results.push(evaluate_output_contract(
            "laminar_gemm_nvfp4_prefill_bf16",
            case_name,
            suite_tag,
            &backend,
            OutputElemFormat::Bf16,
            &bf16_vec_to_f64(&ref_y),
            &out.run1[3],
            &out.run2[3],
            out.guard_corrupted,
            &contract,
        ));
    }

    // 10. laminar_gemv_nvfp4_qkvg_bf16 (Fused 4-way Q/K/V/Gate M=1 GEMV)
    for (case_name, n_q, n_kv, k, stress, suite_tag) in [
        (
            "normal_nq32_nkv16_k256",
            32usize,
            16usize,
            256usize,
            false,
            VerifyInputSuite::NormalRandom,
        ),
        (
            "scale_stress_nq29_nkv13_k144",
            29usize,
            13usize,
            144usize,
            true,
            VerifyInputSuite::ScaleRescaleStress,
        ),
    ] {
        if !cfg.stress && stress {
            continue;
        }
        let x = synth_bf16(k, TestInputSuite::NormalRandom, 931 + n_q as u64);
        let (w_q, sc_q, gs2_q) = synth_nvfp4_weights(n_q, k, stress, 932);
        let (w_k, sc_k, gs2_k) = synth_nvfp4_weights(n_kv, k, stress, 933);
        let (w_v, sc_v, gs2_v) = synth_nvfp4_weights(n_kv, k, stress, 934);
        let (w_g, sc_g, gs2_g) = synth_nvfp4_weights(n_q, k, stress, 935);
        let Nvfp4GemmOutput::MultiConcat { y_q, y_k, y_v, y_g } = ref_gemm_nvfp4_w4a16(
            &x,
            1,
            k,
            &Nvfp4GemmInput::MultiConcat {
                w_q: &w_q,
                sc_q: &sc_q,
                gs2_q: f64::from(gs2_q),
                w_k: &w_k,
                sc_k: &sc_k,
                gs2_k: f64::from(gs2_k),
                w_v: &w_v,
                sc_v: &sc_v,
                gs2_v: f64::from(gs2_v),
                w_g: &w_g,
                sc_g: &sc_g,
                gs2_g: f64::from(gs2_g),
                n_q,
                n_kv,
            },
        ) else {
            unreachable!()
        };
        let mut ref_all = Vec::with_capacity(2 * n_q + 2 * n_kv);
        ref_all.extend_from_slice(&y_q);
        ref_all.extend_from_slice(&y_k);
        ref_all.extend_from_slice(&y_v);
        ref_all.extend_from_slice(&y_g);

        let bufs = vec![
            GuardedBufArg::input_bf16(&x),
            GuardedBufArg::input_u8(w_q),
            GuardedBufArg::input_u8(sc_q),
            GuardedBufArg::input_u8(w_k),
            GuardedBufArg::input_u8(sc_k),
            GuardedBufArg::input_u8(w_v),
            GuardedBufArg::input_u8(sc_v),
            GuardedBufArg::input_u8(w_g),
            GuardedBufArg::input_u8(sc_g),
            GuardedBufArg::output_bf16(n_q),
            GuardedBufArg::output_bf16(n_kv),
            GuardedBufArg::output_bf16(n_kv),
            GuardedBufArg::output_bf16(n_q),
        ];
        let bx_total = (n_q as u32).div_ceil(8) * 2 + (n_kv as u32).div_ceil(8) * 2;
        let steps = vec![DispatchStep {
            symbol: "laminar_gemv_nvfp4_qkvg_bf16",
            buf_indices: (0..13).collect(),
            scalars: vec![
                ScalarArg::F32(gs2_q),
                ScalarArg::F32(gs2_k),
                ScalarArg::F32(gs2_v),
                ScalarArg::F32(gs2_g),
                ScalarArg::U32(n_q as u32),
                ScalarArg::U32(n_kv as u32),
                ScalarArg::U32(k as u32),
            ],
            grid: [bx_total, 1, 1],
            block: [128, 1, 1],
        }];
        let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
        let g1 = concat_slices(&[&out.run1[9], &out.run1[10], &out.run1[11], &out.run1[12]]);
        let g2 = concat_slices(&[&out.run2[9], &out.run2[10], &out.run2[11], &out.run2[12]]);
        let contract = VerifyContract {
            max_abs_err: if stress { 0.4 } else { 0.15 },
            max_rel_l2_err: 2.0e-2,
            guard_canary_bytes: guard,
            ..VerifyContract::default()
        };
        results.push(evaluate_output_contract(
            "laminar_gemv_nvfp4_qkvg_bf16",
            case_name,
            suite_tag,
            &backend,
            OutputElemFormat::Bf16,
            &bf16_vec_to_f64(&ref_all),
            &g1,
            &g2,
            out.guard_corrupted,
            &contract,
        ));
    }

    // 11. laminar_gemv_nvfp4_gate_up_swiglu_bf16 (Fused M=1 Gate + Up + SwiGLU GEMV)
    for (case_name, n, k, stress, suite_tag) in [
        (
            "normal_n32_k256",
            32usize,
            256usize,
            false,
            VerifyInputSuite::NormalRandom,
        ),
        (
            "scale_stress_n29_k144",
            29usize,
            144usize,
            true,
            VerifyInputSuite::ScaleRescaleStress,
        ),
    ] {
        if !cfg.stress && stress {
            continue;
        }
        let x = synth_bf16(k, TestInputSuite::NormalRandom, 941 + n as u64);
        let (w_gate, sc_gate, gs2_gate) = synth_nvfp4_weights(n, k, stress, 942);
        let (w_up, sc_up, gs2_up) = synth_nvfp4_weights(n, k, stress, 943);
        let Nvfp4GemmOutput::Bf16(ref_y) = ref_gemm_nvfp4_w4a16(
            &x,
            1,
            k,
            &Nvfp4GemmInput::DualSwiGlu {
                w_gate: &w_gate,
                sc_gate: &sc_gate,
                w_up: &w_up,
                sc_up: &sc_up,
                n,
                gs2_gate: f64::from(gs2_gate),
                gs2_up: f64::from(gs2_up),
            },
        ) else {
            unreachable!()
        };
        let bufs = vec![
            GuardedBufArg::input_bf16(&x),
            GuardedBufArg::input_u8(w_gate),
            GuardedBufArg::input_u8(sc_gate),
            GuardedBufArg::input_u8(w_up),
            GuardedBufArg::input_u8(sc_up),
            GuardedBufArg::output_bf16(n),
        ];
        let steps = vec![DispatchStep {
            symbol: "laminar_gemv_nvfp4_gate_up_swiglu_bf16",
            buf_indices: vec![0, 1, 2, 3, 4, 5],
            scalars: vec![
                ScalarArg::F32(gs2_gate),
                ScalarArg::F32(gs2_up),
                ScalarArg::U32(n as u32),
                ScalarArg::U32(k as u32),
            ],
            grid: [(n as u32).div_ceil(4), 1, 1],
            block: [128, 1, 1],
        }];
        let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
        let contract = VerifyContract {
            max_abs_err: if stress { 2.0 } else { 0.4 },
            max_rel_l2_err: 2.5e-2,
            guard_canary_bytes: guard,
            ..VerifyContract::default()
        };
        results.push(evaluate_output_contract(
            "laminar_gemv_nvfp4_gate_up_swiglu_bf16",
            case_name,
            suite_tag,
            &backend,
            OutputElemFormat::Bf16,
            &bf16_vec_to_f64(&ref_y),
            &out.run1[5],
            &out.run2[5],
            out.guard_corrupted,
            &contract,
        ));
    }

    // 12. laminar_gemm_nvfp4_qkvg_bf16 (Fused 4-way Q/K/V/Gate small-batch GEMM)
    for (case_name, m, n_q, n_kv, k, stress, suite_tag) in [
        (
            "normal_m12_nq32_nkv32_k256",
            12usize,
            32usize,
            32usize,
            256usize,
            false,
            VerifyInputSuite::NormalRandom,
        ),
        (
            "scale_stress_m7_nq24_nkv20",
            7usize,
            24usize,
            20usize,
            128usize,
            true,
            VerifyInputSuite::ScaleRescaleStress,
        ),
    ] {
        if !cfg.stress && stress {
            continue;
        }
        let x = synth_bf16(m * k, TestInputSuite::NormalRandom, 951 + m as u64);
        let (w_q, sc_q, gs2_q) = synth_nvfp4_weights(n_q, k, stress, 952);
        let (w_k, sc_k, gs2_k) = synth_nvfp4_weights(n_kv, k, stress, 953);
        let (w_v, sc_v, gs2_v) = synth_nvfp4_weights(n_kv, k, stress, 954);
        let (w_g, sc_g, gs2_g) = synth_nvfp4_weights(n_q, k, stress, 955);
        let Nvfp4GemmOutput::MultiConcat { y_q, y_k, y_v, y_g } = ref_gemm_nvfp4_w4a16(
            &x,
            m,
            k,
            &Nvfp4GemmInput::MultiConcat {
                w_q: &w_q,
                sc_q: &sc_q,
                gs2_q: f64::from(gs2_q),
                w_k: &w_k,
                sc_k: &sc_k,
                gs2_k: f64::from(gs2_k),
                w_v: &w_v,
                sc_v: &sc_v,
                gs2_v: f64::from(gs2_v),
                w_g: &w_g,
                sc_g: &sc_g,
                gs2_g: f64::from(gs2_g),
                n_q,
                n_kv,
            },
        ) else {
            unreachable!()
        };
        let mut ref_all = Vec::with_capacity(m * (2 * n_q + 2 * n_kv));
        ref_all.extend_from_slice(&y_q);
        ref_all.extend_from_slice(&y_k);
        ref_all.extend_from_slice(&y_v);
        ref_all.extend_from_slice(&y_g);

        let bufs = vec![
            GuardedBufArg::input_bf16(&x),
            GuardedBufArg::input_u8(w_q),
            GuardedBufArg::input_u8(sc_q),
            GuardedBufArg::input_u8(w_k),
            GuardedBufArg::input_u8(sc_k),
            GuardedBufArg::input_u8(w_v),
            GuardedBufArg::input_u8(sc_v),
            GuardedBufArg::input_u8(w_g),
            GuardedBufArg::input_u8(sc_g),
            GuardedBufArg::output_bf16(m * n_q),
            GuardedBufArg::output_bf16(m * n_kv),
            GuardedBufArg::output_bf16(m * n_kv),
            GuardedBufArg::output_bf16(m * n_q),
        ];
        let (bn_qkvg, blk_qkvg) = match kind {
            ActiveBackendKind::Metal4 => (16u32, [256, 1, 1]),
            ActiveBackendKind::Metal31 => (32u32, [128, 1, 1]),
            ActiveBackendKind::Cuda => (16u32, [128, 1, 1]),
            ActiveBackendKind::Vulkan | ActiveBackendKind::Cpu => (16u32, [16, 16, 1]),
        };
        let bx_total = (n_q as u32).div_ceil(bn_qkvg) * 2 + (n_kv as u32).div_ceil(bn_qkvg) * 2;
        let steps = vec![DispatchStep {
            symbol: "laminar_gemm_nvfp4_qkvg_bf16",
            buf_indices: (0..13).collect(),
            scalars: vec![
                ScalarArg::F32(gs2_q),
                ScalarArg::F32(gs2_k),
                ScalarArg::F32(gs2_v),
                ScalarArg::F32(gs2_g),
                ScalarArg::U32(m as u32),
                ScalarArg::U32(n_q as u32),
                ScalarArg::U32(n_kv as u32),
                ScalarArg::U32(k as u32),
            ],
            grid: [bx_total, (m as u32).div_ceil(16), 1],
            block: blk_qkvg,
        }];
        let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
        let g1 = concat_slices(&[&out.run1[9], &out.run1[10], &out.run1[11], &out.run1[12]]);
        let g2 = concat_slices(&[&out.run2[9], &out.run2[10], &out.run2[11], &out.run2[12]]);
        let contract = VerifyContract {
            max_abs_err: if stress { 0.5 } else { 0.15 },
            max_rel_l2_err: 2.0e-2,
            guard_canary_bytes: guard,
            ..VerifyContract::default()
        };
        results.push(evaluate_output_contract(
            "laminar_gemm_nvfp4_qkvg_bf16",
            case_name,
            suite_tag,
            &backend,
            OutputElemFormat::Bf16,
            &bf16_vec_to_f64(&ref_all),
            &g1,
            &g2,
            out.guard_corrupted,
            &contract,
        ));
    }

    // 13. laminar_gemm_nvfp4_gate_up_swiglu_bf16 (Fused small-batch Gate + Up + SwiGLU GEMM)
    for (case_name, m, n, k, stress, suite_tag) in [
        (
            "normal_m16_n32_k256",
            16usize,
            32usize,
            256usize,
            false,
            VerifyInputSuite::NormalRandom,
        ),
        (
            "scale_stress_m9_n27_k128",
            9usize,
            27usize,
            128usize,
            true,
            VerifyInputSuite::ScaleRescaleStress,
        ),
    ] {
        if !cfg.stress && stress {
            continue;
        }
        let x = synth_bf16(m * k, TestInputSuite::NormalRandom, 961 + m as u64);
        let (w_gate, sc_gate, gs2_gate) = synth_nvfp4_weights(n, k, stress, 962);
        let (w_up, sc_up, gs2_up) = synth_nvfp4_weights(n, k, stress, 963);
        let Nvfp4GemmOutput::Bf16(ref_y) = ref_gemm_nvfp4_w4a16(
            &x,
            m,
            k,
            &Nvfp4GemmInput::DualSwiGlu {
                w_gate: &w_gate,
                sc_gate: &sc_gate,
                w_up: &w_up,
                sc_up: &sc_up,
                n,
                gs2_gate: f64::from(gs2_gate),
                gs2_up: f64::from(gs2_up),
            },
        ) else {
            unreachable!()
        };
        let bufs = vec![
            GuardedBufArg::input_bf16(&x),
            GuardedBufArg::input_u8(w_gate),
            GuardedBufArg::input_u8(sc_gate),
            GuardedBufArg::input_u8(w_up),
            GuardedBufArg::input_u8(sc_up),
            GuardedBufArg::output_bf16(m * n),
        ];
        let (bn_gu, blk_gu) = match kind {
            ActiveBackendKind::Metal4 => (16u32, [256, 1, 1]),
            ActiveBackendKind::Metal31 => (32u32, [128, 1, 1]),
            ActiveBackendKind::Cuda => (16u32, [128, 1, 1]),
            ActiveBackendKind::Vulkan | ActiveBackendKind::Cpu => (16u32, [16, 16, 1]),
        };
        let steps = vec![DispatchStep {
            symbol: "laminar_gemm_nvfp4_gate_up_swiglu_bf16",
            buf_indices: vec![0, 1, 2, 3, 4, 5],
            scalars: vec![
                ScalarArg::F32(gs2_gate),
                ScalarArg::F32(gs2_up),
                ScalarArg::U32(m as u32),
                ScalarArg::U32(n as u32),
                ScalarArg::U32(k as u32),
            ],
            grid: [(n as u32).div_ceil(bn_gu), (m as u32).div_ceil(16), 1],
            block: blk_gu,
        }];
        let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
        let contract = VerifyContract {
            max_abs_err: if stress { 2.5 } else { 0.4 },
            max_rel_l2_err: 2.5e-2,
            guard_canary_bytes: guard,
            ..VerifyContract::default()
        };
        results.push(evaluate_output_contract(
            "laminar_gemm_nvfp4_gate_up_swiglu_bf16",
            case_name,
            suite_tag,
            &backend,
            OutputElemFormat::Bf16,
            &bf16_vec_to_f64(&ref_y),
            &out.run1[5],
            &out.run2[5],
            out.guard_corrupted,
            &contract,
        ));
    }

    // 14. laminar_gemm_nvfp4_prefill_qkvg_bf16 (Large-tile fused 4-way Q/K/V/Gate prefill GEMM)
    for (case_name, m, n_q, n_kv, k, stress, suite_tag) in [
        (
            "normal_m128_nq64_nkv64_k128",
            128usize,
            64usize,
            64usize,
            128usize,
            false,
            VerifyInputSuite::NormalRandom,
        ),
        (
            "scale_stress_m73_nq70_nkv36",
            73usize,
            70usize,
            36usize,
            128usize,
            true,
            VerifyInputSuite::ScaleRescaleStress,
        ),
    ] {
        if !cfg.stress && stress {
            continue;
        }
        let x = synth_bf16(m * k, TestInputSuite::NormalRandom, 971 + m as u64);
        let (w_q, sc_q, gs2_q) = synth_nvfp4_weights(n_q, k, stress, 972);
        let (w_k, sc_k, gs2_k) = synth_nvfp4_weights(n_kv, k, stress, 973);
        let (w_v, sc_v, gs2_v) = synth_nvfp4_weights(n_kv, k, stress, 974);
        let (w_g, sc_g, gs2_g) = synth_nvfp4_weights(n_q, k, stress, 975);
        let Nvfp4GemmOutput::MultiConcat { y_q, y_k, y_v, y_g } = ref_gemm_nvfp4_w4a16(
            &x,
            m,
            k,
            &Nvfp4GemmInput::MultiConcat {
                w_q: &w_q,
                sc_q: &sc_q,
                gs2_q: f64::from(gs2_q),
                w_k: &w_k,
                sc_k: &sc_k,
                gs2_k: f64::from(gs2_k),
                w_v: &w_v,
                sc_v: &sc_v,
                gs2_v: f64::from(gs2_v),
                w_g: &w_g,
                sc_g: &sc_g,
                gs2_g: f64::from(gs2_g),
                n_q,
                n_kv,
            },
        ) else {
            unreachable!()
        };
        let mut ref_all = Vec::with_capacity(m * (2 * n_q + 2 * n_kv));
        ref_all.extend_from_slice(&y_q);
        ref_all.extend_from_slice(&y_k);
        ref_all.extend_from_slice(&y_v);
        ref_all.extend_from_slice(&y_g);

        let bufs = vec![
            GuardedBufArg::input_bf16(&x),
            GuardedBufArg::input_u8(w_q),
            GuardedBufArg::input_u8(sc_q),
            GuardedBufArg::input_u8(w_k),
            GuardedBufArg::input_u8(sc_k),
            GuardedBufArg::input_u8(w_v),
            GuardedBufArg::input_u8(sc_v),
            GuardedBufArg::input_u8(w_g),
            GuardedBufArg::input_u8(sc_g),
            GuardedBufArg::output_bf16(m * n_q),
            GuardedBufArg::output_bf16(m * n_kv),
            GuardedBufArg::output_bf16(m * n_kv),
            GuardedBufArg::output_bf16(m * n_q),
        ];
        let tile_m = match kind {
            ActiveBackendKind::Cuda | ActiveBackendKind::Vulkan | ActiveBackendKind::Cpu => 64u32,
            ActiveBackendKind::Metal4 | ActiveBackendKind::Metal31 => 128u32,
        };
        let bx_total = (n_q as u32).div_ceil(64) * 2 + (n_kv as u32).div_ceil(64) * 2;
        let steps = vec![DispatchStep {
            symbol: "laminar_gemm_nvfp4_prefill_qkvg_bf16",
            buf_indices: (0..13).collect(),
            scalars: vec![
                ScalarArg::F32(gs2_q),
                ScalarArg::F32(gs2_k),
                ScalarArg::F32(gs2_v),
                ScalarArg::F32(gs2_g),
                ScalarArg::U32(m as u32),
                ScalarArg::U32(n_q as u32),
                ScalarArg::U32(n_kv as u32),
                ScalarArg::U32(k as u32),
            ],
            grid: [bx_total, (m as u32).div_ceil(tile_m), 1],
            block: [128, 1, 1],
        }];
        let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
        let g1 = concat_slices(&[&out.run1[9], &out.run1[10], &out.run1[11], &out.run1[12]]);
        let g2 = concat_slices(&[&out.run2[9], &out.run2[10], &out.run2[11], &out.run2[12]]);
        let contract = VerifyContract {
            max_abs_err: if stress { 0.5 } else { 0.2 },
            max_rel_l2_err: 2.0e-2,
            guard_canary_bytes: guard,
            ..VerifyContract::default()
        };
        results.push(evaluate_output_contract(
            "laminar_gemm_nvfp4_prefill_qkvg_bf16",
            case_name,
            suite_tag,
            &backend,
            OutputElemFormat::Bf16,
            &bf16_vec_to_f64(&ref_all),
            &g1,
            &g2,
            out.guard_corrupted,
            &contract,
        ));
    }

    // 15. laminar_gemm_nvfp4_prefill_gate_up_swiglu_bf16 (Large-tile fused Gate + Up + SwiGLU prefill GEMM)
    for (case_name, m, n, k, stress, suite_tag) in [
        (
            "normal_m128_n64_k128",
            128usize,
            64usize,
            128usize,
            false,
            VerifyInputSuite::NormalRandom,
        ),
        (
            "scale_stress_m73_n70_k128",
            73usize,
            70usize,
            128usize,
            true,
            VerifyInputSuite::ScaleRescaleStress,
        ),
    ] {
        if !cfg.stress && stress {
            continue;
        }
        let x = synth_bf16(m * k, TestInputSuite::NormalRandom, 981 + m as u64);
        let (w_gate, sc_gate, gs2_gate) = synth_nvfp4_weights(n, k, stress, 982);
        let (w_up, sc_up, gs2_up) = synth_nvfp4_weights(n, k, stress, 983);
        let Nvfp4GemmOutput::Bf16(ref_y) = ref_gemm_nvfp4_w4a16(
            &x,
            m,
            k,
            &Nvfp4GemmInput::DualSwiGlu {
                w_gate: &w_gate,
                sc_gate: &sc_gate,
                w_up: &w_up,
                sc_up: &sc_up,
                n,
                gs2_gate: f64::from(gs2_gate),
                gs2_up: f64::from(gs2_up),
            },
        ) else {
            unreachable!()
        };
        let bufs = vec![
            GuardedBufArg::input_bf16(&x),
            GuardedBufArg::input_u8(w_gate),
            GuardedBufArg::input_u8(sc_gate),
            GuardedBufArg::input_u8(w_up),
            GuardedBufArg::input_u8(sc_up),
            GuardedBufArg::output_bf16(m * n),
        ];
        let tile_m = match kind {
            ActiveBackendKind::Cuda | ActiveBackendKind::Vulkan | ActiveBackendKind::Cpu => 64u32,
            ActiveBackendKind::Metal4 | ActiveBackendKind::Metal31 => 128u32,
        };
        let steps = vec![DispatchStep {
            symbol: "laminar_gemm_nvfp4_prefill_gate_up_swiglu_bf16",
            buf_indices: vec![0, 1, 2, 3, 4, 5],
            scalars: vec![
                ScalarArg::F32(gs2_gate),
                ScalarArg::F32(gs2_up),
                ScalarArg::U32(m as u32),
                ScalarArg::U32(n as u32),
                ScalarArg::U32(k as u32),
            ],
            grid: [(n as u32).div_ceil(64), (m as u32).div_ceil(tile_m), 1],
            block: [256, 1, 1],
        }];
        let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
        let contract = VerifyContract {
            max_abs_err: if stress { 2.5 } else { 0.4 },
            max_rel_l2_err: 2.5e-2,
            guard_canary_bytes: guard,
            ..VerifyContract::default()
        };
        results.push(evaluate_output_contract(
            "laminar_gemm_nvfp4_prefill_gate_up_swiglu_bf16",
            case_name,
            suite_tag,
            &backend,
            OutputElemFormat::Bf16,
            &bf16_vec_to_f64(&ref_y),
            &out.run1[5],
            &out.run2[5],
            out.guard_corrupted,
            &contract,
        ));
    }

    // 16. laminar_lm_head_nvfp4_f32 (M=1 GEMV + M>1 tiled LM head with out_mul + tanh softcap)
    for (case_name, m, vocab, k, out_mul, softcap, stress, suite_tag) in [
        (
            "decode_m1_v70_softcap30",
            1usize,
            70usize,
            256usize,
            0.75_f32,
            30.0_f32,
            false,
            VerifyInputSuite::NormalRandom,
        ),
        (
            "scale_stress_m9_v70_softcap30",
            9usize,
            70usize,
            256usize,
            0.75_f32,
            30.0_f32,
            true,
            VerifyInputSuite::ScaleRescaleStress,
        ),
    ] {
        if !cfg.stress && stress {
            continue;
        }
        let x = synth_bf16(m * k, TestInputSuite::NormalRandom, 991 + m as u64);
        let (w_u8, sc_u8, gs2) = synth_nvfp4_weights(vocab, k, stress, 992);
        let Nvfp4GemmOutput::LogitsF32(ref_logits) = ref_gemm_nvfp4_w4a16(
            &x,
            m,
            k,
            &Nvfp4GemmInput::LmHead {
                w_u8: &w_u8,
                sc_u8: &sc_u8,
                vocab,
                gs2: f64::from(gs2),
                out_mul: f64::from(out_mul),
                softcap: f64::from(softcap),
            },
        ) else {
            unreachable!()
        };
        let ref_f64: Vec<f64> = ref_logits.iter().copied().map(f64::from).collect();
        let bufs = vec![
            GuardedBufArg::input_bf16(&x),
            GuardedBufArg::input_u8(w_u8),
            GuardedBufArg::input_u8(sc_u8),
            GuardedBufArg::output_f32(m * vocab),
        ];
        let (grid, block) = if m == 1 {
            match kind {
                ActiveBackendKind::Metal4
                | ActiveBackendKind::Metal31
                | ActiveBackendKind::Cuda => ([(vocab as u32).div_ceil(8), 1, 1], [128, 1, 1]),
                ActiveBackendKind::Vulkan | ActiveBackendKind::Cpu => {
                    ([(vocab as u32).div_ceil(16), 1, 1], [16, 16, 1])
                }
            }
        } else {
            match kind {
                ActiveBackendKind::Metal4 => (
                    [(vocab as u32).div_ceil(16), (m as u32).div_ceil(16), 1],
                    [256, 1, 1],
                ),
                ActiveBackendKind::Metal31 => (
                    [(vocab as u32).div_ceil(64), (m as u32).div_ceil(16), 1],
                    [128, 1, 1],
                ),
                ActiveBackendKind::Cuda => (
                    [(vocab as u32).div_ceil(16), (m as u32).div_ceil(16), 1],
                    [128, 1, 1],
                ),
                ActiveBackendKind::Vulkan | ActiveBackendKind::Cpu => (
                    [(vocab as u32).div_ceil(16), (m as u32).div_ceil(16), 1],
                    [16, 16, 1],
                ),
            }
        };
        let steps = vec![DispatchStep {
            symbol: "laminar_lm_head_nvfp4_f32",
            buf_indices: vec![0, 1, 2, 3],
            scalars: vec![
                ScalarArg::F32(gs2),
                ScalarArg::F32(out_mul),
                ScalarArg::F32(softcap),
                ScalarArg::U32(m as u32),
                ScalarArg::U32(vocab as u32),
                ScalarArg::U32(k as u32),
            ],
            grid,
            block,
        }];
        let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
        let contract = VerifyContract {
            max_abs_err: if stress { 0.35 } else { 0.08 },
            max_rel_l2_err: 1.5e-2,
            guard_canary_bytes: guard,
            ..VerifyContract::default()
        };
        results.push(evaluate_output_contract(
            "laminar_lm_head_nvfp4_f32",
            case_name,
            suite_tag,
            &backend,
            OutputElemFormat::F32,
            &ref_f64,
            &out.run1[3],
            &out.run2[3],
            out.guard_corrupted,
            &contract,
        ));
    }

    // 17. laminar_gemm_bf16 (M=1 GEMV + tiled M>1 + split-K m<=16 n<=512 k>=1024 path)
    for (case_name, m, n, k, suite_tag) in [
        (
            "m1_gemv_n35_k256",
            1usize,
            35usize,
            256usize,
            VerifyInputSuite::NormalRandom,
        ),
        (
            "tiled_m19_n37_k132",
            19usize,
            37usize,
            132usize,
            VerifyInputSuite::PartialTileAndRingWrap,
        ),
        (
            "splitk_m4_n16_k1024",
            4usize,
            16usize,
            1024usize,
            VerifyInputSuite::PartialTileAndRingWrap,
        ),
    ] {
        if !cfg.stress && suite_tag != VerifyInputSuite::NormalRandom {
            continue;
        }
        let x = synth_bf16(m * k, TestInputSuite::NormalRandom, 1011 + k as u64);
        let w = synth_bf16(n * k, TestInputSuite::NormalRandom, 1012 + n as u64);
        let ref_y = ref_gemm_bf16(&x, &w, m, n, k);
        let bufs = vec![
            GuardedBufArg::input_bf16(&x),
            GuardedBufArg::input_bf16(&w),
            GuardedBufArg::output_bf16(m * n),
        ];
        let grid = match kind {
            ActiveBackendKind::Metal4 | ActiveBackendKind::Metal31 => {
                if m == 1 {
                    [(n as u32).div_ceil(4), 1, 1]
                } else if m <= 16 && n <= 512 && k >= 1024 {
                    [n as u32, m as u32, 1]
                } else {
                    [(n as u32).div_ceil(32), (m as u32).div_ceil(16), 1]
                }
            }
            ActiveBackendKind::Cuda => {
                if m == 1 {
                    [(n as u32).div_ceil(4), 1, 1]
                } else {
                    [(n as u32).div_ceil(16), (m as u32).div_ceil(16), 1]
                }
            }
            ActiveBackendKind::Vulkan | ActiveBackendKind::Cpu => {
                [(n as u32).div_ceil(16), (m as u32).div_ceil(16), 1]
            }
        };
        let steps = vec![DispatchStep {
            symbol: "laminar_gemm_bf16",
            buf_indices: vec![0, 1, 2],
            scalars: vec![
                ScalarArg::U32(m as u32),
                ScalarArg::U32(n as u32),
                ScalarArg::U32(k as u32),
            ],
            grid,
            block: [128, 1, 1],
        }];
        let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
        let contract = VerifyContract {
            max_abs_err: 0.25,
            max_rel_l2_err: 1.5e-2,
            guard_canary_bytes: guard,
            ..VerifyContract::default()
        };
        results.push(evaluate_output_contract(
            "laminar_gemm_bf16",
            case_name,
            suite_tag,
            &backend,
            OutputElemFormat::Bf16,
            &bf16_vec_to_f64(&ref_y),
            &out.run1[2],
            &out.run2[2],
            out.guard_corrupted,
            &contract,
        ));
    }

    // 18. laminar_gemm_bf16_small_n (BM=2, BN=4, 8-SG K-reduction, including non-mult-of-4 k=131)
    for (case_name, m, n, k, suite_tag) in [
        (
            "normal_m6_n12_k256",
            6usize,
            12usize,
            256usize,
            VerifyInputSuite::NormalRandom,
        ),
        (
            "partial_m5_n7_k131",
            5usize,
            7usize,
            131usize,
            VerifyInputSuite::PartialTileAndRingWrap,
        ),
    ] {
        if !cfg.stress && suite_tag != VerifyInputSuite::NormalRandom {
            continue;
        }
        let x = synth_bf16(m * k, TestInputSuite::NormalRandom, 1021 + k as u64);
        let w = synth_bf16(n * k, TestInputSuite::NormalRandom, 1022 + n as u64);
        let ref_y = ref_gemm_bf16(&x, &w, m, n, k);
        let bufs = vec![
            GuardedBufArg::input_bf16(&x),
            GuardedBufArg::input_bf16(&w),
            GuardedBufArg::output_bf16(m * n),
        ];
        let steps = vec![DispatchStep {
            symbol: "laminar_gemm_bf16_small_n",
            buf_indices: vec![0, 1, 2],
            scalars: vec![
                ScalarArg::U32(m as u32),
                ScalarArg::U32(n as u32),
                ScalarArg::U32(k as u32),
            ],
            grid: [(n as u32).div_ceil(4), (m as u32).div_ceil(2), 1],
            block: [256, 1, 1],
        }];
        let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
        let contract = VerifyContract {
            max_abs_err: 0.2,
            max_rel_l2_err: 1.5e-2,
            guard_canary_bytes: guard,
            ..VerifyContract::default()
        };
        results.push(evaluate_output_contract(
            "laminar_gemm_bf16_small_n",
            case_name,
            suite_tag,
            &backend,
            OutputElemFormat::Bf16,
            &bf16_vec_to_f64(&ref_y),
            &out.run1[2],
            &out.run2[2],
            out.guard_corrupted,
            &contract,
        ));
    }

    Ok(())
}

type GqaAttnCase<'a> = (
    &'a str,
    usize,
    usize,
    usize,
    usize,
    usize,
    bool,
    VerifyInputSuite,
);

#[expect(
    clippy::too_many_lines,
    clippy::similar_names,
    reason = "Verifies QK-norm/RoPE/KV-append (BF16 & NVFP4), monolithic GQA BF16, Split-K GQA BF16, and Split-K GQA NVFP4 across ring wraps, partial tiles, and ScaleRescaleStress."
)]
fn verify_attn_suite(
    exec: &mut GpuExecutor,
    cfg: &VerifyConfig,
    results: &mut Vec<VerifyCaseResult>,
) -> anyhow::Result<()> {
    let guard = cfg.guard_canary_bytes;
    let backend = exec.label().to_owned();
    let kind = exec.kind();

    // 10. laminar_qk_norm_rope_kv_append_bf16 (with SWA ring wrap: kv_cap = 2080, pos0 = 2140!)
    {
        let n_q = 8usize;
        let n_kv = 2usize;
        let head_dim = 128usize;
        let kv_cap = 2080usize;
        let pos0 = 2140usize;
        let n_toks = 4usize;
        let eps = 1e-6_f32;
        let rope_theta = 10_000.0_f32;

        let q = synth_bf16(n_toks * n_q * head_dim, TestInputSuite::NormalRandom, 1001);
        let k = synth_bf16(n_toks * n_kv * head_dim, TestInputSuite::NormalRandom, 1002);
        let v = synth_bf16(n_toks * n_kv * head_dim, TestInputSuite::NormalRandom, 1003);
        let kv_k = vec![0u16; kv_cap * n_kv * head_dim];
        let kv_v = vec![0u16; kv_cap * n_kv * head_dim];

        let mut ref_q = q.clone();
        let mut ref_k = k.clone();
        let mut ref_kv_k = kv_k.clone();
        let mut ref_kv_v = kv_v.clone();
        ref_qk_norm_rope_kv_append_bf16(
            &mut ref_q,
            &mut ref_k,
            &v,
            &mut ref_kv_k,
            &mut ref_kv_v,
            pos0,
            n_toks,
            n_q,
            n_kv,
            head_dim,
            f64::from(eps),
            f64::from(rope_theta),
            true,
            kv_cap,
            true,
        );

        let bufs = vec![
            GuardedBufArg::inout_bf16(&q),
            GuardedBufArg::inout_bf16(&k),
            GuardedBufArg::input_bf16(&v),
            GuardedBufArg::inout_bf16(&kv_k),
            GuardedBufArg::inout_bf16(&kv_v),
        ];
        let steps = vec![DispatchStep {
            symbol: "laminar_qk_norm_rope_kv_append_bf16",
            buf_indices: vec![0, 1, 2, 3, 4],
            scalars: vec![
                ScalarArg::U32(pos0 as u32),
                ScalarArg::U32(n_toks as u32),
                ScalarArg::U32(n_q as u32),
                ScalarArg::U32(n_kv as u32),
                ScalarArg::U32(head_dim as u32),
                ScalarArg::F32(eps),
                ScalarArg::F32(rope_theta),
                ScalarArg::U32(1),
                ScalarArg::U32(kv_cap as u32),
                ScalarArg::U32(1),
            ],
            grid: [(n_q + n_kv) as u32, n_toks as u32, 1],
            block: [(head_dim / 2) as u32, 1, 1],
        }];
        let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
        let contract = VerifyContract {
            max_abs_err: 0.05,
            max_rel_l2_err: 1.5e-2,
            guard_canary_bytes: guard,
            ..VerifyContract::default()
        };
        // Check both rotated Q and ring-wrapped kv_k!
        let q_check = evaluate_output_contract(
            "laminar_qk_norm_rope_kv_append_bf16",
            "ring_wrap_pos2140_q",
            VerifyInputSuite::PartialTileAndRingWrap,
            &backend,
            OutputElemFormat::Bf16,
            &bf16_vec_to_f64(&ref_q),
            &out.run1[0],
            &out.run2[0],
            out.guard_corrupted,
            &contract,
        );
        let kv_check = evaluate_output_contract(
            "laminar_qk_norm_rope_kv_append_bf16",
            "ring_wrap_pos2140_kv_k",
            VerifyInputSuite::PartialTileAndRingWrap,
            &backend,
            OutputElemFormat::Bf16,
            &bf16_vec_to_f64(&ref_kv_k),
            &out.run1[3],
            &out.run2[3],
            out.guard_corrupted,
            &contract,
        );
        results.push(if q_check.passed { kv_check } else { q_check });
    }

    // 11. laminar_qk_norm_kv_append_nvfp4 (including ScaleRescaleStress V magnitudes 24..448!)
    {
        let n_q = 8usize;
        let n_kv = 2usize;
        let head_dim = 128usize;
        let pos0 = 12usize;
        let n_toks = 4usize;
        let max_pos = pos0 + n_toks;
        let eps = 1e-6_f32;

        let q = synth_bf16(n_toks * n_q * head_dim, TestInputSuite::NormalRandom, 1101);
        let k = synth_bf16(n_toks * n_kv * head_dim, TestInputSuite::NormalRandom, 1102);
        // Stress V with magnitudes in 24..384 (forces E4M3 scales >= 4.0 up to 64.0) + subnormal values.
        let mut v = synth_bf16(n_toks * n_kv * head_dim, TestInputSuite::NormalRandom, 1103);
        if cfg.stress {
            for (i, item) in v.iter_mut().enumerate() {
                let blk = (i / 16) % 4;
                let scale = match blk {
                    0 => 48.0,  // sc = 8.0
                    1 => 300.0, // sc = 52.0
                    2 => 0.002, // subnormal 1/512
                    _ => 28.0,  // sc = 4.5 (>= 4.0)
                };
                *item = f64_to_bf16(bf16_to_f64(*item) * scale);
            }
        }
        let mut ref_q = q.clone();
        let mut ref_k = k.clone();
        let mut ref_kv_k_u8 = vec![0u8; max_pos * n_kv * (head_dim / 2)];
        let mut ref_kv_k_sc = vec![0u8; max_pos * n_kv * (head_dim / 16)];
        let mut ref_kv_v_u8 = vec![0u8; max_pos * n_kv * (head_dim / 2)];
        let mut ref_kv_v_sc = vec![0u8; max_pos * n_kv * (head_dim / 16)];
        ref_qk_norm_kv_append_nvfp4(
            &mut ref_q,
            &mut ref_k,
            &v,
            &mut ref_kv_k_u8,
            &mut ref_kv_k_sc,
            &mut ref_kv_v_u8,
            &mut ref_kv_v_sc,
            pos0,
            n_toks,
            n_q,
            n_kv,
            head_dim,
            f64::from(eps),
        );

        let bufs = vec![
            GuardedBufArg::inout_bf16(&q),
            GuardedBufArg::inout_bf16(&k),
            GuardedBufArg::input_bf16(&v),
            GuardedBufArg::output_u8(ref_kv_k_u8.len()),
            GuardedBufArg::output_u8(ref_kv_k_sc.len()),
            GuardedBufArg::output_u8(ref_kv_v_u8.len()),
            GuardedBufArg::output_u8(ref_kv_v_sc.len()),
        ];
        let steps = vec![DispatchStep {
            symbol: "laminar_qk_norm_kv_append_nvfp4",
            buf_indices: vec![0, 1, 2, 3, 4, 5, 6],
            scalars: vec![
                ScalarArg::U32(pos0 as u32),
                ScalarArg::U32(n_toks as u32),
                ScalarArg::U32(n_q as u32),
                ScalarArg::U32(n_kv as u32),
                ScalarArg::U32(head_dim as u32),
                ScalarArg::F32(eps),
            ],
            grid: [(n_q + n_kv) as u32, n_toks as u32, 1],
            block: [head_dim as u32, 1, 1],
        }];
        let out = exec.run_guarded_twice(&bufs, &steps, guard)?;

        // Dequantize GPU-written NVFP4 V cache and compare against ref-dequantized V cache.
        let decode_all = |u8_b: &[u8], sc_b: &[u8]| -> Vec<f64> {
            let n_blks = sc_b.len();
            let mut vals = Vec::with_capacity(n_blks * 16);
            for b in 0..n_blks {
                vals.extend_from_slice(&dequant_nvfp4_block16(
                    &u8_b[b * 8..(b + 1) * 8],
                    sc_b[b],
                    1.0,
                ));
            }
            vals
        };
        let ref_v_deq = decode_all(&ref_kv_v_u8, &ref_kv_v_sc);
        let gpu_v_deq_r1: Vec<f32> = decode_all(&out.run1[5], &out.run1[6])
            .into_iter()
            .map(|x| x as f32)
            .collect();
        let gpu_v_deq_r2: Vec<f32> = decode_all(&out.run2[5], &out.run2[6])
            .into_iter()
            .map(|x| x as f32)
            .collect();
        let det_all = out.run1[0] == out.run2[0]
            && out.run1[3] == out.run2[3]
            && out.run1[4] == out.run2[4]
            && out.run1[5] == out.run2[5]
            && out.run1[6] == out.run2[6];
        let contract = VerifyContract {
            max_abs_err: if cfg.stress { 16.0 } else { 0.1 },
            max_rel_l2_err: 5.0e-2,
            guard_canary_bytes: guard,
            ..VerifyContract::default()
        };
        let mut res = evaluate_output_contract(
            "laminar_qk_norm_kv_append_nvfp4",
            if cfg.stress {
                "scale_stress_vmax300"
            } else {
                "normal_kv_quant"
            },
            if cfg.stress {
                VerifyInputSuite::ScaleRescaleStress
            } else {
                VerifyInputSuite::NormalRandom
            },
            &backend,
            OutputElemFormat::F32,
            &ref_v_deq,
            &f32_slice_to_bytes(&gpu_v_deq_r1),
            &f32_slice_to_bytes(&gpu_v_deq_r2),
            out.guard_corrupted,
            &contract,
        );
        if !det_all {
            res.deterministic = false;
            res.passed = false;
            res.failure_reason = Some("non-deterministic Q/KV output bytes".to_owned());
        }
        results.push(res);
    }

    // 12. laminar_gqa_attn_bf16:
    //     - Partial tile steps (step = 1, 15, 63, 64, 127) with 0x7FC0 qNaN guard canary!
    //     - EXACT SWA ring-buffer wraparound (kv_cap = 2080, window = 2048, pos0 = 2143) with
    //       0x7FC0 qNaN immediately after logical KV buffer!
    let attn_cases: &[GqaAttnCase<'_>] = &[
        (
            "partial_step1",
            0,
            1,
            16,
            0,
            0,
            false,
            VerifyInputSuite::PartialTileAndRingWrap,
        ),
        (
            "partial_step15",
            14,
            2,
            16,
            0,
            0,
            false,
            VerifyInputSuite::PartialTileAndRingWrap,
        ),
        (
            "partial_step63_64",
            62,
            2,
            64,
            0,
            0,
            false,
            VerifyInputSuite::PartialTileAndRingWrap,
        ),
        (
            "partial_step127_gated",
            126,
            2,
            128,
            0,
            0,
            false,
            VerifyInputSuite::PartialTileAndRingWrap,
        ),
        (
            "swa_ring_wrap_2080_pos2143",
            2143,
            2,
            2080,
            2048,
            2080,
            true,
            VerifyInputSuite::PartialTileAndRingWrap,
        ),
    ];
    for &(case_name, pos0, n_toks, kv_slots, window, kv_cap, is_ring, suite_tag) in attn_cases {
        if !cfg.stress && case_name != "partial_step15" && case_name != "swa_ring_wrap_2080_pos2143"
        {
            continue;
        }
        let n_q = 16usize;
        let n_kv = 2usize;
        let head_dim = 128usize;
        let scale = 1.0_f32 / (head_dim as f32).sqrt();
        let use_gate = 1u32;

        let q = synth_bf16(
            n_toks * n_q * head_dim,
            TestInputSuite::NormalRandom,
            1201 + pos0 as u64,
        );
        let kv_k = synth_bf16(
            kv_slots * n_kv * head_dim,
            TestInputSuite::NormalRandom,
            1202 + pos0 as u64,
        );
        let kv_v = synth_bf16(
            kv_slots * n_kv * head_dim,
            TestInputSuite::NormalRandom,
            1203 + pos0 as u64,
        );
        let gate = synth_bf16(
            n_toks * n_q * head_dim,
            TestInputSuite::NormalRandom,
            1204 + pos0 as u64,
        );

        let ref_y = ref_gqa_attn_bf16(
            &q,
            &kv_k,
            &kv_v,
            Some(&gate),
            pos0,
            n_toks,
            n_q,
            n_kv,
            head_dim,
            f64::from(scale),
            window,
            kv_cap,
            is_ring,
        );

        let bufs = vec![
            GuardedBufArg::input_bf16(&q),
            GuardedBufArg::input_bf16(&kv_k),
            GuardedBufArg::input_bf16(&kv_v),
            GuardedBufArg::input_bf16(&gate),
            GuardedBufArg::output_bf16(n_toks * n_q * head_dim),
        ];
        let (grid, block) = match kind {
            ActiveBackendKind::Metal4 => {
                ([n_kv as u32, (n_toks as u32).div_ceil(2), 1], [64, 1, 1])
            }
            ActiveBackendKind::Metal31 => {
                ([n_kv as u32, (n_toks as u32).div_ceil(2), 1], [128, 1, 1])
            }
            ActiveBackendKind::Cuda => ([n_kv as u32, n_toks as u32, 1], [128, 1, 1]),
            ActiveBackendKind::Vulkan | ActiveBackendKind::Cpu => {
                ([n_q as u32, n_toks as u32, 1], [128, 1, 1])
            }
        };
        let steps = vec![DispatchStep {
            symbol: "laminar_gqa_attn_bf16",
            buf_indices: vec![0, 1, 2, 3, 4],
            scalars: vec![
                ScalarArg::U32(pos0 as u32),
                ScalarArg::U32(n_toks as u32),
                ScalarArg::U32(n_q as u32),
                ScalarArg::U32(n_kv as u32),
                ScalarArg::U32(head_dim as u32),
                ScalarArg::F32(scale),
                ScalarArg::U32(window as u32),
                ScalarArg::U32(kv_cap as u32),
                ScalarArg::U32(u32::from(is_ring)),
                ScalarArg::U32(use_gate),
            ],
            grid,
            block,
        }];
        let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
        let contract = VerifyContract {
            max_abs_err: 0.05,
            max_rel_l2_err: 2.0e-2,
            guard_canary_bytes: guard,
            ..VerifyContract::default()
        };
        results.push(evaluate_output_contract(
            "laminar_gqa_attn_bf16",
            case_name,
            suite_tag,
            &backend,
            OutputElemFormat::Bf16,
            &bf16_vec_to_f64(&ref_y),
            &out.run1[4],
            &out.run2[4],
            out.guard_corrupted,
            &contract,
        ));
    }

    // 13. laminar_gqa_attn_bf16_splitk + laminar_gqa_attn_splitk_reduce
    //     Covers BOTH n_toks=1 (decode) AND n_toks=4 (Metal 4 BKV=64 + sTail) + SWA ring wrap!
    for (case_name, pos0, n_toks, kv_slots, window, kv_cap, is_ring, n_splits) in [
        (
            "decode_ring_wrap_2080_sp4",
            2143usize,
            1usize,
            2080usize,
            2048usize,
            2080usize,
            true,
            4usize,
        ),
        (
            "verify4_ring_wrap_2080_sp4",
            2140usize,
            4usize,
            2080usize,
            2048usize,
            2080usize,
            true,
            4usize,
        ),
    ] {
        if !cfg.stress && n_toks == 4 {
            continue;
        }
        let n_q = 16usize;
        let n_kv = 2usize;
        let head_dim = 128usize;
        let scale = 1.0_f32 / (head_dim as f32).sqrt();
        let use_gate = 1u32;

        let q = synth_bf16(
            n_toks * n_q * head_dim,
            TestInputSuite::NormalRandom,
            1301 + n_toks as u64,
        );
        let kv_k = synth_bf16(
            kv_slots * n_kv * head_dim,
            TestInputSuite::NormalRandom,
            1302,
        );
        let kv_v = synth_bf16(
            kv_slots * n_kv * head_dim,
            TestInputSuite::NormalRandom,
            1303,
        );
        let gate = synth_bf16(
            n_toks * n_q * head_dim,
            TestInputSuite::NormalRandom,
            1304 + n_toks as u64,
        );

        let ref_y = ref_gqa_attn_bf16(
            &q,
            &kv_k,
            &kv_v,
            Some(&gate),
            pos0,
            n_toks,
            n_q,
            n_kv,
            head_dim,
            f64::from(scale),
            window,
            kv_cap,
            is_ring,
        );

        let part_o_elems = n_toks * n_q * n_splits * head_dim;
        let part_ml_elems = n_toks * n_q * n_splits * 2;
        let bufs = vec![
            GuardedBufArg::input_bf16(&q),
            GuardedBufArg::input_bf16(&kv_k),
            GuardedBufArg::input_bf16(&kv_v),
            GuardedBufArg::output_f32(part_o_elems),
            GuardedBufArg::output_f32(part_ml_elems),
            GuardedBufArg::input_bf16(&gate),
            GuardedBufArg::output_bf16(n_toks * n_q * head_dim),
        ];

        let (sk_grid, sk_block, red_block) = match kind {
            ActiveBackendKind::Metal4 => {
                let gy = if n_toks >= 4 {
                    (n_toks as u32).div_ceil(4)
                } else {
                    n_toks as u32
                };
                ([n_kv as u32, gy, n_splits as u32], [128, 1, 1], [32, 1, 1])
            }
            ActiveBackendKind::Metal31 => (
                [n_kv as u32, n_toks as u32, n_splits as u32],
                [128, 1, 1],
                [32, 1, 1],
            ),
            ActiveBackendKind::Cuda => (
                [n_q as u32, n_toks as u32, n_splits as u32],
                [32, 1, 1],
                [head_dim as u32, 1, 1],
            ),
            ActiveBackendKind::Vulkan | ActiveBackendKind::Cpu => (
                [n_q as u32, n_toks as u32, n_splits as u32],
                [128, 1, 1],
                [128, 1, 1],
            ),
        };
        let steps = vec![
            DispatchStep {
                symbol: "laminar_gqa_attn_bf16_splitk",
                buf_indices: vec![0, 1, 2, 3, 4],
                scalars: vec![
                    ScalarArg::U32(pos0 as u32),
                    ScalarArg::U32(n_toks as u32),
                    ScalarArg::U32(n_q as u32),
                    ScalarArg::U32(n_kv as u32),
                    ScalarArg::U32(head_dim as u32),
                    ScalarArg::F32(scale),
                    ScalarArg::U32(window as u32),
                    ScalarArg::U32(kv_cap as u32),
                    ScalarArg::U32(u32::from(is_ring)),
                    ScalarArg::U32(n_splits as u32),
                ],
                grid: sk_grid,
                block: sk_block,
            },
            DispatchStep {
                symbol: "laminar_gqa_attn_splitk_reduce",
                buf_indices: vec![3, 4, 5, 6],
                scalars: vec![
                    ScalarArg::U32(n_toks as u32),
                    ScalarArg::U32(n_q as u32),
                    ScalarArg::U32(head_dim as u32),
                    ScalarArg::U32(n_splits as u32),
                    ScalarArg::U32(use_gate),
                ],
                grid: [n_q as u32, n_toks as u32, 1],
                block: red_block,
            },
        ];
        let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
        let contract = VerifyContract {
            max_abs_err: 0.05,
            max_rel_l2_err: 2.0e-2,
            guard_canary_bytes: guard,
            ..VerifyContract::default()
        };
        results.push(evaluate_output_contract(
            "laminar_gqa_attn_bf16_splitk",
            case_name,
            VerifyInputSuite::PartialTileAndRingWrap,
            &backend,
            OutputElemFormat::Bf16,
            &bf16_vec_to_f64(&ref_y),
            &out.run1[6],
            &out.run2[6],
            out.guard_corrupted,
            &contract,
        ));
    }

    // 14. laminar_gqa_attn_nvfp4_splitk + laminar_gqa_attn_splitk_reduce
    //     DIRECTLY stresses the FP16 fast-math overflow bug: E4M3 scales >= 4.0 up to 448.0
    //     (v_max = 24..2688) AND subnormal 1/512 scales, across BOTH decode (n_toks=1) and
    //     Metal 4 Mode A (n_toks=4) with partial KV tail steps (pos0=127)!
    for (case_name, pos0, n_toks, n_splits, stress, suite_tag) in [
        (
            "decode_normal_pos63_sp4",
            63usize,
            1usize,
            4usize,
            false,
            VerifyInputSuite::NormalRandom,
        ),
        (
            "scale_stress_vmax448_t1",
            63usize,
            1usize,
            4usize,
            true,
            VerifyInputSuite::ScaleRescaleStress,
        ),
        (
            "scale_stress_vmax448_t4_oob",
            127usize,
            4usize,
            4usize,
            true,
            VerifyInputSuite::ScaleRescaleStress,
        ),
    ] {
        if !cfg.stress && stress {
            continue;
        }
        let n_q = 16usize;
        let n_kv = 2usize;
        let head_dim = 128usize;
        let kv_len = pos0 + n_toks;
        let scale = 1.0_f32 / (head_dim as f32).sqrt();
        let use_gate = 1u32;

        // Keep Q modest in ScaleRescaleStress so Q*K stays well-conditioned while K/V scales
        // directly stress E4M3 >= 4.0 (4.0, 16.0, 64.0, 448.0) and subnormal 1/512!
        let mut q = synth_bf16(
            n_toks * n_q * head_dim,
            TestInputSuite::NormalRandom,
            1401 + pos0 as u64,
        );
        if stress {
            for item in &mut q {
                *item = f64_to_bf16(bf16_to_f64(*item) * 0.05);
            }
        }
        let gate = synth_bf16(
            n_toks * n_q * head_dim,
            TestInputSuite::NormalRandom,
            1402 + n_toks as u64,
        );

        let kv_rows = kv_len * n_kv;
        let (kv_k_u8, mut kv_k_sc, _) = synth_nvfp4_weights(kv_rows, head_dim, false, 1403);
        let (kv_v_u8, kv_v_sc, _) = synth_nvfp4_weights(kv_rows, head_dim, stress, 1404);
        if stress {
            // Stress K scales with >= 4.0 (4.0, 8.0, 16.0) + subnormal 1/512 so BOTH K and V
            // unpackers hit the s0 >= 4.0h FP16 fast-math stress regime!
            let k_stress = [
                f64_to_fp8_e4m3(4.0),
                f64_to_fp8_e4m3(8.0),
                f64_to_fp8_e4m3(16.0),
                f64_to_fp8_e4m3(1.0 / 512.0),
            ];
            for (i, s) in kv_k_sc.iter_mut().enumerate() {
                *s = k_stress[i % k_stress.len()];
            }
        }

        let ref_y = ref_gqa_attn_nvfp4(
            &q,
            &kv_k_u8,
            &kv_k_sc,
            &kv_v_u8,
            &kv_v_sc,
            Some(&gate),
            pos0,
            n_toks,
            n_q,
            n_kv,
            head_dim,
            f64::from(scale),
        );

        let part_o_elems = n_toks * n_q * n_splits * head_dim;
        let part_ml_elems = n_toks * n_q * n_splits * 2;
        let bufs = vec![
            GuardedBufArg::input_bf16(&q),
            GuardedBufArg::input_u8(kv_k_u8),
            GuardedBufArg::input_u8(kv_k_sc),
            GuardedBufArg::input_u8(kv_v_u8),
            GuardedBufArg::input_u8(kv_v_sc),
            GuardedBufArg::output_f32(part_o_elems),
            GuardedBufArg::output_f32(part_ml_elems),
            GuardedBufArg::input_bf16(&gate),
            GuardedBufArg::output_bf16(n_toks * n_q * head_dim),
        ];

        let (sk_grid, red_block) = match kind {
            ActiveBackendKind::Metal4 => {
                let gy = if n_toks >= 4 {
                    (n_toks as u32).div_ceil(4)
                } else {
                    n_toks as u32
                };
                ([n_kv as u32, gy, n_splits as u32], [32, 1, 1])
            }
            ActiveBackendKind::Metal31 => {
                ([n_kv as u32, n_toks as u32, n_splits as u32], [32, 1, 1])
            }
            ActiveBackendKind::Cuda => (
                [n_kv as u32, n_toks as u32, n_splits as u32],
                [head_dim as u32, 1, 1],
            ),
            ActiveBackendKind::Vulkan | ActiveBackendKind::Cpu => {
                ([n_q as u32, n_toks as u32, n_splits as u32], [128, 1, 1])
            }
        };
        let steps = vec![
            DispatchStep {
                symbol: "laminar_gqa_attn_nvfp4_splitk",
                buf_indices: vec![0, 1, 2, 3, 4, 5, 6],
                scalars: vec![
                    ScalarArg::U32(pos0 as u32),
                    ScalarArg::U32(n_toks as u32),
                    ScalarArg::U32(n_q as u32),
                    ScalarArg::U32(n_kv as u32),
                    ScalarArg::U32(head_dim as u32),
                    ScalarArg::F32(scale),
                    ScalarArg::U32(n_splits as u32),
                ],
                grid: sk_grid,
                block: [128, 1, 1],
            },
            DispatchStep {
                symbol: "laminar_gqa_attn_splitk_reduce",
                buf_indices: vec![5, 6, 7, 8],
                scalars: vec![
                    ScalarArg::U32(n_toks as u32),
                    ScalarArg::U32(n_q as u32),
                    ScalarArg::U32(head_dim as u32),
                    ScalarArg::U32(n_splits as u32),
                    ScalarArg::U32(use_gate),
                ],
                grid: [n_q as u32, n_toks as u32, 1],
                block: red_block,
            },
        ];
        let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
        // Under ScaleRescaleStress V reaches ~2688 (BF16 ULP ~ 16.0); relative L2 stays tight (~2.5%).
        let contract = VerifyContract {
            max_abs_err: if stress { 32.0 } else { 0.1 },
            max_rel_l2_err: 2.5e-2,
            guard_canary_bytes: guard,
            ..VerifyContract::default()
        };
        results.push(evaluate_output_contract(
            "laminar_gqa_attn_nvfp4_splitk",
            case_name,
            suite_tag,
            &backend,
            OutputElemFormat::Bf16,
            &bf16_vec_to_f64(&ref_y),
            &out.run1[8],
            &out.run2[8],
            out.guard_corrupted,
            &contract,
        ));
    }

    // 15. laminar_qk_norm_rope_kv_append_bf16_batched (multi-stream SWA ring wrap)
    {
        let batch = 3usize;
        let n_q = 8usize;
        let n_kv = 2usize;
        let head_dim = 128usize;
        let kv_cap = 64usize;
        let slot_kv_stride = kv_cap * n_kv * head_dim;
        let pos_ids = vec![5u32, 67u32, 2143u32];
        let eps = 1e-6_f32;
        let rope_theta = 10_000.0_f32;

        let q = synth_bf16(batch * n_q * head_dim, TestInputSuite::NormalRandom, 1501);
        let k = synth_bf16(batch * n_kv * head_dim, TestInputSuite::NormalRandom, 1502);
        let v = synth_bf16(batch * n_kv * head_dim, TestInputSuite::NormalRandom, 1503);
        let kv_k = vec![0u16; batch * slot_kv_stride];
        let kv_v = vec![0u16; batch * slot_kv_stride];

        let mut ref_q = q.clone();
        let mut ref_k = k.clone();
        let mut ref_kv_k = kv_k.clone();
        let mut ref_kv_v = kv_v.clone();
        ref_qk_norm_rope_kv_append_bf16_batched(
            &mut ref_q,
            &mut ref_k,
            &v,
            &mut ref_kv_k,
            &mut ref_kv_v,
            &pos_ids,
            batch,
            n_q,
            n_kv,
            head_dim,
            f64::from(eps),
            f64::from(rope_theta),
            true,
            kv_cap,
            true,
            slot_kv_stride,
        );

        let bufs = vec![
            GuardedBufArg::inout_bf16(&q),
            GuardedBufArg::inout_bf16(&k),
            GuardedBufArg::input_bf16(&v),
            GuardedBufArg::inout_bf16(&kv_k),
            GuardedBufArg::inout_bf16(&kv_v),
            GuardedBufArg::input_u32(&pos_ids),
        ];
        let steps = vec![DispatchStep {
            symbol: "laminar_qk_norm_rope_kv_append_bf16_batched",
            buf_indices: vec![0, 1, 2, 3, 4, 5],
            scalars: vec![
                ScalarArg::U32(batch as u32),
                ScalarArg::U32(n_q as u32),
                ScalarArg::U32(n_kv as u32),
                ScalarArg::U32(head_dim as u32),
                ScalarArg::F32(eps),
                ScalarArg::F32(rope_theta),
                ScalarArg::U32(1),
                ScalarArg::U32(kv_cap as u32),
                ScalarArg::U32(1),
                ScalarArg::U32(slot_kv_stride as u32),
            ],
            grid: [(n_q + n_kv) as u32, batch as u32, 1],
            block: [(head_dim / 2) as u32, 1, 1],
        }];
        let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
        let contract = VerifyContract {
            max_abs_err: 0.05,
            max_rel_l2_err: 1.5e-2,
            guard_canary_bytes: guard,
            ..VerifyContract::default()
        };
        let q_check = evaluate_output_contract(
            "laminar_qk_norm_rope_kv_append_bf16_batched",
            "batched_b3_ring_wrap_q",
            VerifyInputSuite::PartialTileAndRingWrap,
            &backend,
            OutputElemFormat::Bf16,
            &bf16_vec_to_f64(&ref_q),
            &out.run1[0],
            &out.run2[0],
            out.guard_corrupted,
            &contract,
        );
        let kv_check = evaluate_output_contract(
            "laminar_qk_norm_rope_kv_append_bf16_batched",
            "batched_b3_ring_wrap_kv",
            VerifyInputSuite::PartialTileAndRingWrap,
            &backend,
            OutputElemFormat::Bf16,
            &bf16_vec_to_f64(&ref_kv_k),
            &out.run1[3],
            &out.run2[3],
            out.guard_corrupted,
            &contract,
        );
        results.push(if q_check.passed { kv_check } else { q_check });
    }

    // 16. laminar_qk_norm_kv_append_nvfp4_batched (multi-stream indirect offsets + V scale stress)
    {
        let batch = 3usize;
        let n_q = 8usize;
        let n_kv = 2usize;
        let head_dim = 128usize;
        let pos_ids = vec![3u32, 7u32, 11u32];
        let slot_tok_offsets = vec![0u32, 16u32, 32u32];
        let total_tok_slots = 48usize;
        let eps = 1e-6_f32;

        let q = synth_bf16(batch * n_q * head_dim, TestInputSuite::NormalRandom, 1601);
        let k = synth_bf16(batch * n_kv * head_dim, TestInputSuite::NormalRandom, 1602);
        let mut v = synth_bf16(batch * n_kv * head_dim, TestInputSuite::NormalRandom, 1603);
        if cfg.stress {
            for (i, item) in v.iter_mut().enumerate() {
                let scale = match (i / 16) % 4 {
                    0 => 48.0,
                    1 => 256.0,
                    2 => 0.002,
                    _ => 24.0,
                };
                *item = f64_to_bf16(bf16_to_f64(*item) * scale);
            }
        }
        let mut ref_q = q.clone();
        let mut ref_k = k.clone();
        let mut ref_kv_k_u8 = vec![0u8; total_tok_slots * n_kv * (head_dim / 2)];
        let mut ref_kv_k_sc = vec![0u8; total_tok_slots * n_kv * (head_dim / 16)];
        let mut ref_kv_v_u8 = vec![0u8; total_tok_slots * n_kv * (head_dim / 2)];
        let mut ref_kv_v_sc = vec![0u8; total_tok_slots * n_kv * (head_dim / 16)];
        ref_qk_norm_kv_append_nvfp4_batched(
            &mut ref_q,
            &mut ref_k,
            &v,
            &mut ref_kv_k_u8,
            &mut ref_kv_k_sc,
            &mut ref_kv_v_u8,
            &mut ref_kv_v_sc,
            &pos_ids,
            &slot_tok_offsets,
            batch,
            n_q,
            n_kv,
            head_dim,
            f64::from(eps),
        );

        let bufs = vec![
            GuardedBufArg::inout_bf16(&q),
            GuardedBufArg::inout_bf16(&k),
            GuardedBufArg::input_bf16(&v),
            GuardedBufArg::output_u8(ref_kv_k_u8.len()),
            GuardedBufArg::output_u8(ref_kv_k_sc.len()),
            GuardedBufArg::output_u8(ref_kv_v_u8.len()),
            GuardedBufArg::output_u8(ref_kv_v_sc.len()),
            GuardedBufArg::input_u32(&pos_ids),
            GuardedBufArg::input_u32(&slot_tok_offsets),
        ];
        let steps = vec![DispatchStep {
            symbol: "laminar_qk_norm_kv_append_nvfp4_batched",
            buf_indices: (0..9).collect(),
            scalars: vec![
                ScalarArg::U32(batch as u32),
                ScalarArg::U32(n_q as u32),
                ScalarArg::U32(n_kv as u32),
                ScalarArg::U32(head_dim as u32),
                ScalarArg::F32(eps),
            ],
            grid: [(n_q + n_kv) as u32, batch as u32, 1],
            block: [head_dim as u32, 1, 1],
        }];
        let out = exec.run_guarded_twice(&bufs, &steps, guard)?;

        let decode_all = |u8_b: &[u8], sc_b: &[u8]| -> Vec<f64> {
            let n_blks = sc_b.len();
            let mut vals = Vec::with_capacity(n_blks * 16);
            for b in 0..n_blks {
                vals.extend_from_slice(&dequant_nvfp4_block16(
                    &u8_b[b * 8..(b + 1) * 8],
                    sc_b[b],
                    1.0,
                ));
            }
            vals
        };
        let ref_v_deq = decode_all(&ref_kv_v_u8, &ref_kv_v_sc);
        let g1_v: Vec<f32> = decode_all(&out.run1[5], &out.run1[6])
            .into_iter()
            .map(|x| x as f32)
            .collect();
        let g2_v: Vec<f32> = decode_all(&out.run2[5], &out.run2[6])
            .into_iter()
            .map(|x| x as f32)
            .collect();
        let det_all = out.run1[0] == out.run2[0]
            && out.run1[3] == out.run2[3]
            && out.run1[4] == out.run2[4]
            && out.run1[5] == out.run2[5]
            && out.run1[6] == out.run2[6];
        let contract = VerifyContract {
            max_abs_err: if cfg.stress { 16.0 } else { 0.1 },
            max_rel_l2_err: 5.0e-2,
            guard_canary_bytes: guard,
            ..VerifyContract::default()
        };
        let mut res = evaluate_output_contract(
            "laminar_qk_norm_kv_append_nvfp4_batched",
            if cfg.stress {
                "batched_b3_scale_stress"
            } else {
                "batched_b3_normal"
            },
            if cfg.stress {
                VerifyInputSuite::ScaleRescaleStress
            } else {
                VerifyInputSuite::NormalRandom
            },
            &backend,
            OutputElemFormat::F32,
            &ref_v_deq,
            &f32_slice_to_bytes(&g1_v),
            &f32_slice_to_bytes(&g2_v),
            out.guard_corrupted,
            &contract,
        );
        if !det_all {
            res.deterministic = false;
            res.passed = false;
            res.failure_reason = Some("non-deterministic batched NVFP4 KV outputs".to_owned());
        }
        results.push(res);
    }

    // 17. laminar_gqa_attn_bf16_batched (multi-stream SWA ring wrap + sigmoid gate)
    {
        let batch = 3usize;
        let n_q = 16usize;
        let n_kv = 2usize;
        let head_dim = 128usize;
        let kv_cap = 64usize;
        let window = 48usize;
        let slot_kv_stride = kv_cap * n_kv * head_dim;
        let pos_ids = vec![7u32, 35u32, 95u32]; // stream 2 wraps ring buffer
        let scale = 1.0_f32 / (head_dim as f32).sqrt();

        let q = synth_bf16(batch * n_q * head_dim, TestInputSuite::NormalRandom, 1701);
        let kv_k = synth_bf16(batch * slot_kv_stride, TestInputSuite::NormalRandom, 1702);
        let kv_v = synth_bf16(batch * slot_kv_stride, TestInputSuite::NormalRandom, 1703);
        let gate = synth_bf16(batch * n_q * head_dim, TestInputSuite::NormalRandom, 1704);

        let ref_y = ref_gqa_attn_bf16_batched(
            &q,
            &kv_k,
            &kv_v,
            Some(&gate),
            &pos_ids,
            batch,
            n_q,
            n_kv,
            head_dim,
            f64::from(scale),
            window,
            kv_cap,
            true,
            slot_kv_stride,
        );

        let bufs = vec![
            GuardedBufArg::input_bf16(&q),
            GuardedBufArg::input_bf16(&kv_k),
            GuardedBufArg::input_bf16(&kv_v),
            GuardedBufArg::input_bf16(&gate),
            GuardedBufArg::output_bf16(batch * n_q * head_dim),
            GuardedBufArg::input_u32(&pos_ids),
        ];
        let (grid, block) = match kind {
            ActiveBackendKind::Metal4 | ActiveBackendKind::Metal31 => {
                ([n_kv as u32, batch as u32, 1], [256, 1, 1])
            }
            ActiveBackendKind::Cuda => ([n_kv as u32, batch as u32, 1], [128, 1, 1]),
            ActiveBackendKind::Vulkan | ActiveBackendKind::Cpu => {
                ([n_q as u32, batch as u32, 1], [128, 1, 1])
            }
        };
        let steps = vec![DispatchStep {
            symbol: "laminar_gqa_attn_bf16_batched",
            buf_indices: vec![0, 1, 2, 3, 4, 5],
            scalars: vec![
                ScalarArg::U32(batch as u32),
                ScalarArg::U32(n_q as u32),
                ScalarArg::U32(n_kv as u32),
                ScalarArg::U32(head_dim as u32),
                ScalarArg::F32(scale),
                ScalarArg::U32(window as u32),
                ScalarArg::U32(kv_cap as u32),
                ScalarArg::U32(1),
                ScalarArg::U32(1),
                ScalarArg::U32(slot_kv_stride as u32),
            ],
            grid,
            block,
        }];
        let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
        let contract = VerifyContract {
            max_abs_err: 0.05,
            max_rel_l2_err: 2.0e-2,
            guard_canary_bytes: guard,
            ..VerifyContract::default()
        };
        results.push(evaluate_output_contract(
            "laminar_gqa_attn_bf16_batched",
            "batched_b3_swa_ring_wrap",
            VerifyInputSuite::PartialTileAndRingWrap,
            &backend,
            OutputElemFormat::Bf16,
            &bf16_vec_to_f64(&ref_y),
            &out.run1[4],
            &out.run2[4],
            out.guard_corrupted,
            &contract,
        ));
    }

    // 18. laminar_gqa_attn_bf16_batched_splitk (+ laminar_gqa_attn_splitk_reduce)
    {
        let batch = 3usize;
        let n_q = 16usize;
        let n_kv = 2usize;
        let head_dim = 128usize;
        let kv_cap = 64usize;
        let window = 48usize;
        let n_splits = 4usize;
        let slot_kv_stride = kv_cap * n_kv * head_dim;
        let pos_ids = vec![7u32, 35u32, 95u32];
        let scale = 1.0_f32 / (head_dim as f32).sqrt();

        let q = synth_bf16(batch * n_q * head_dim, TestInputSuite::NormalRandom, 1801);
        let kv_k = synth_bf16(batch * slot_kv_stride, TestInputSuite::NormalRandom, 1802);
        let kv_v = synth_bf16(batch * slot_kv_stride, TestInputSuite::NormalRandom, 1803);
        let gate = synth_bf16(batch * n_q * head_dim, TestInputSuite::NormalRandom, 1804);

        let ref_y = ref_gqa_attn_bf16_batched(
            &q,
            &kv_k,
            &kv_v,
            Some(&gate),
            &pos_ids,
            batch,
            n_q,
            n_kv,
            head_dim,
            f64::from(scale),
            window,
            kv_cap,
            true,
            slot_kv_stride,
        );

        let part_o_elems = batch * n_q * n_splits * head_dim;
        let part_ml_elems = batch * n_q * n_splits * 2;
        let bufs = vec![
            GuardedBufArg::input_bf16(&q),
            GuardedBufArg::input_bf16(&kv_k),
            GuardedBufArg::input_bf16(&kv_v),
            GuardedBufArg::output_f32(part_o_elems),
            GuardedBufArg::output_f32(part_ml_elems),
            GuardedBufArg::input_u32(&pos_ids),
            GuardedBufArg::input_bf16(&gate),
            GuardedBufArg::output_bf16(batch * n_q * head_dim),
        ];
        let (sk_grid, sk_block, red_block) = match kind {
            ActiveBackendKind::Metal4 | ActiveBackendKind::Metal31 => (
                [n_kv as u32, batch as u32, n_splits as u32],
                [128, 1, 1],
                [32, 1, 1],
            ),
            ActiveBackendKind::Cuda => (
                [n_q as u32, batch as u32, n_splits as u32],
                [32, 1, 1],
                [head_dim as u32, 1, 1],
            ),
            ActiveBackendKind::Vulkan | ActiveBackendKind::Cpu => (
                [n_q as u32, batch as u32, n_splits as u32],
                [128, 1, 1],
                [128, 1, 1],
            ),
        };
        let steps = vec![
            DispatchStep {
                symbol: "laminar_gqa_attn_bf16_batched_splitk",
                buf_indices: vec![0, 1, 2, 3, 4, 5],
                scalars: vec![
                    ScalarArg::U32(batch as u32),
                    ScalarArg::U32(n_q as u32),
                    ScalarArg::U32(n_kv as u32),
                    ScalarArg::U32(head_dim as u32),
                    ScalarArg::F32(scale),
                    ScalarArg::U32(window as u32),
                    ScalarArg::U32(kv_cap as u32),
                    ScalarArg::U32(1),
                    ScalarArg::U32(n_splits as u32),
                    ScalarArg::U32(slot_kv_stride as u32),
                ],
                grid: sk_grid,
                block: sk_block,
            },
            DispatchStep {
                symbol: "laminar_gqa_attn_splitk_reduce",
                buf_indices: vec![3, 4, 6, 7],
                scalars: vec![
                    ScalarArg::U32(batch as u32),
                    ScalarArg::U32(n_q as u32),
                    ScalarArg::U32(head_dim as u32),
                    ScalarArg::U32(n_splits as u32),
                    ScalarArg::U32(1),
                ],
                grid: [n_q as u32, batch as u32, 1],
                block: red_block,
            },
        ];
        let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
        let contract = VerifyContract {
            max_abs_err: 0.05,
            max_rel_l2_err: 2.0e-2,
            guard_canary_bytes: guard,
            ..VerifyContract::default()
        };
        results.push(evaluate_output_contract(
            "laminar_gqa_attn_bf16_batched_splitk",
            "batched_b3_ring_sp4",
            VerifyInputSuite::PartialTileAndRingWrap,
            &backend,
            OutputElemFormat::Bf16,
            &bf16_vec_to_f64(&ref_y),
            &out.run1[7],
            &out.run2[7],
            out.guard_corrupted,
            &contract,
        ));
    }

    // 19. laminar_gqa_attn_nvfp4_splitk_batched (+ ScaleRescaleStress on K/V)
    {
        let batch = 3usize;
        let n_q = 16usize;
        let n_kv = 2usize;
        let head_dim = 128usize;
        let n_splits = 4usize;
        let pos_ids = vec![15u32, 31u32, 23u32];
        let slot_tok_offsets = vec![0u32, 32u32, 64u32];
        let total_tok_slots = 96usize;
        let scale = 1.0_f32 / (head_dim as f32).sqrt();
        let stress = cfg.stress;

        let mut q = synth_bf16(batch * n_q * head_dim, TestInputSuite::NormalRandom, 1901);
        if stress {
            for item in &mut q {
                *item = f64_to_bf16(bf16_to_f64(*item) * 0.05);
            }
        }
        let gate = synth_bf16(batch * n_q * head_dim, TestInputSuite::NormalRandom, 1902);
        let kv_rows = total_tok_slots * n_kv;
        let (kv_k_u8, mut kv_k_sc, _) = synth_nvfp4_weights(kv_rows, head_dim, false, 1903);
        let (kv_v_u8, kv_v_sc, _) = synth_nvfp4_weights(kv_rows, head_dim, stress, 1904);
        if stress {
            let k_stress = [
                f64_to_fp8_e4m3(4.0),
                f64_to_fp8_e4m3(8.0),
                f64_to_fp8_e4m3(16.0),
                f64_to_fp8_e4m3(1.0 / 512.0),
            ];
            for (i, s) in kv_k_sc.iter_mut().enumerate() {
                *s = k_stress[i % k_stress.len()];
            }
        }

        let ref_y = ref_gqa_attn_nvfp4_batched(
            &q,
            &kv_k_u8,
            &kv_k_sc,
            &kv_v_u8,
            &kv_v_sc,
            Some(&gate),
            &pos_ids,
            &slot_tok_offsets,
            batch,
            n_q,
            n_kv,
            head_dim,
            f64::from(scale),
        );

        let part_o_elems = batch * n_q * n_splits * head_dim;
        let part_ml_elems = batch * n_q * n_splits * 2;
        let bufs = vec![
            GuardedBufArg::input_bf16(&q),
            GuardedBufArg::input_u8(kv_k_u8),
            GuardedBufArg::input_u8(kv_k_sc),
            GuardedBufArg::input_u8(kv_v_u8),
            GuardedBufArg::input_u8(kv_v_sc),
            GuardedBufArg::output_f32(part_o_elems),
            GuardedBufArg::output_f32(part_ml_elems),
            GuardedBufArg::input_u32(&pos_ids),
            GuardedBufArg::input_u32(&slot_tok_offsets),
            GuardedBufArg::input_bf16(&gate),
            GuardedBufArg::output_bf16(batch * n_q * head_dim),
        ];
        let (sk_grid, red_block) = match kind {
            ActiveBackendKind::Metal4 | ActiveBackendKind::Metal31 => {
                ([n_kv as u32, batch as u32, n_splits as u32], [32, 1, 1])
            }
            ActiveBackendKind::Cuda => (
                [n_kv as u32, batch as u32, n_splits as u32],
                [head_dim as u32, 1, 1],
            ),
            ActiveBackendKind::Vulkan | ActiveBackendKind::Cpu => {
                ([n_q as u32, batch as u32, n_splits as u32], [128, 1, 1])
            }
        };
        let steps = vec![
            DispatchStep {
                symbol: "laminar_gqa_attn_nvfp4_splitk_batched",
                buf_indices: vec![0, 1, 2, 3, 4, 5, 6, 7, 8],
                scalars: vec![
                    ScalarArg::U32(batch as u32),
                    ScalarArg::U32(n_q as u32),
                    ScalarArg::U32(n_kv as u32),
                    ScalarArg::U32(head_dim as u32),
                    ScalarArg::F32(scale),
                    ScalarArg::U32(n_splits as u32),
                ],
                grid: sk_grid,
                block: [128, 1, 1],
            },
            DispatchStep {
                symbol: "laminar_gqa_attn_splitk_reduce",
                buf_indices: vec![5, 6, 9, 10],
                scalars: vec![
                    ScalarArg::U32(batch as u32),
                    ScalarArg::U32(n_q as u32),
                    ScalarArg::U32(head_dim as u32),
                    ScalarArg::U32(n_splits as u32),
                    ScalarArg::U32(1),
                ],
                grid: [n_q as u32, batch as u32, 1],
                block: red_block,
            },
        ];
        let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
        let contract = VerifyContract {
            max_abs_err: if stress { 32.0 } else { 0.1 },
            max_rel_l2_err: 2.5e-2,
            guard_canary_bytes: guard,
            ..VerifyContract::default()
        };
        results.push(evaluate_output_contract(
            "laminar_gqa_attn_nvfp4_splitk_batched",
            if stress {
                "batched_b3_scale_stress_sp4"
            } else {
                "batched_b3_normal_sp4"
            },
            if stress {
                VerifyInputSuite::ScaleRescaleStress
            } else {
                VerifyInputSuite::NormalRandom
            },
            &backend,
            OutputElemFormat::Bf16,
            &bf16_vec_to_f64(&ref_y),
            &out.run1[10],
            &out.run2[10],
            out.guard_corrupted,
            &contract,
        ));
    }

    // 20. laminar_gqa_attn_splitk_reduce (standalone direct LSE reduction with empty split + gate)
    {
        let n_toks = 2usize;
        let n_q = 8usize;
        let head_dim = 128usize;
        let n_splits = 4usize;
        let mut part_o = vec![0.0_f32; n_toks * n_q * n_splits * head_dim];
        let mut part_ml = vec![0.0_f32; n_toks * n_q * n_splits * 2];
        for t in 0..n_toks {
            for qh in 0..n_q {
                for sp in 0..n_splits {
                    let slot = (t * n_q + qh) * n_splits + sp;
                    if sp == 3 {
                        // Empty split (l == 0) must be safely ignored.
                        part_ml[slot * 2] = -1e30;
                        part_ml[slot * 2 + 1] = 0.0;
                    } else {
                        part_ml[slot * 2] = (sp as f32) * 0.7 - 0.5 + (qh as f32) * 0.03;
                        part_ml[slot * 2 + 1] = 1.5 + (sp as f32) * 0.4;
                        for d in 0..head_dim {
                            part_o[slot * head_dim + d] =
                                (((slot * 19 + d) as f32) * 0.17).sin() * 2.0;
                        }
                    }
                }
            }
        }
        let gate = synth_bf16(n_toks * n_q * head_dim, TestInputSuite::NormalRandom, 2001);
        let mut ref_y = vec![0u16; n_toks * n_q * head_dim];
        for t in 0..n_toks {
            for qh in 0..n_q {
                let base = (t * n_q + qh) * n_splits;
                let mut m_max = f64::NEG_INFINITY;
                for sp in 0..n_splits {
                    if part_ml[(base + sp) * 2 + 1] > 0.0 {
                        m_max = m_max.max(f64::from(part_ml[(base + sp) * 2]));
                    }
                }
                let mut acc = vec![0.0_f64; head_dim];
                let mut l_tot = 0.0_f64;
                for sp in 0..n_splits {
                    let l_sp = f64::from(part_ml[(base + sp) * 2 + 1]);
                    if l_sp > 0.0 {
                        let w = (f64::from(part_ml[(base + sp) * 2]) - m_max).exp();
                        l_tot += l_sp * w;
                        for d in 0..head_dim {
                            acc[d] += f64::from(part_o[(base + sp) * head_dim + d]) * w;
                        }
                    }
                }
                let q_off = (t * n_q + qh) * head_dim;
                for d in 0..head_dim {
                    let g = 1.0 / (1.0 + (-bf16_to_f64(gate[q_off + d])).exp());
                    ref_y[q_off + d] = f64_to_bf16((acc[d] / l_tot) * g);
                }
            }
        }
        let red_block = match kind {
            ActiveBackendKind::Metal4 | ActiveBackendKind::Metal31 => [32, 1, 1],
            ActiveBackendKind::Cuda | ActiveBackendKind::Vulkan | ActiveBackendKind::Cpu => {
                [head_dim as u32, 1, 1]
            }
        };
        let bufs = vec![
            GuardedBufArg::input_f32(&part_o),
            GuardedBufArg::input_f32(&part_ml),
            GuardedBufArg::input_bf16(&gate),
            GuardedBufArg::output_bf16(n_toks * n_q * head_dim),
        ];
        let steps = vec![DispatchStep {
            symbol: "laminar_gqa_attn_splitk_reduce",
            buf_indices: vec![0, 1, 2, 3],
            scalars: vec![
                ScalarArg::U32(n_toks as u32),
                ScalarArg::U32(n_q as u32),
                ScalarArg::U32(head_dim as u32),
                ScalarArg::U32(n_splits as u32),
                ScalarArg::U32(1),
            ],
            grid: [n_q as u32, n_toks as u32, 1],
            block: red_block,
        }];
        let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
        let contract = VerifyContract {
            max_abs_err: 0.03,
            max_rel_l2_err: 1.5e-2,
            guard_canary_bytes: guard,
            ..VerifyContract::default()
        };
        results.push(evaluate_output_contract(
            "laminar_gqa_attn_splitk_reduce",
            "standalone_lse_reduce_gated",
            VerifyInputSuite::NormalRandom,
            &backend,
            OutputElemFormat::Bf16,
            &bf16_vec_to_f64(&ref_y),
            &out.run1[3],
            &out.run2[3],
            out.guard_corrupted,
            &contract,
        ));
    }

    Ok(())
}

#[expect(
    clippy::similar_names,
    clippy::too_many_lines,
    reason = "Verifies all 9 canonical MoE routers and routed expert kernels (MXFP4/NVFP4/BF16)."
)]
fn verify_moe_suite(
    exec: &mut GpuExecutor,
    cfg: &VerifyConfig,
    results: &mut Vec<VerifyCaseResult>,
) -> anyhow::Result<()> {
    let guard = cfg.guard_canary_bytes;
    let backend = exec.label().to_owned();

    // 15. laminar_moe_router_sigmoid_bias_topk (both bias_on_logits=0 and bias_on_logits=1)
    for (case_name, bias_on_logits) in [
        ("bias_on_scores_e128_k8", 0u32),
        ("bias_on_logits_e128_k8", 1u32),
    ] {
        if !cfg.stress && bias_on_logits == 1 {
            continue;
        }
        let num_tokens = 4usize;
        let num_experts = 128usize;
        let topk = 8usize;
        let routed_scale = 2.5_f32;

        let mut logits = vec![0.0_f32; num_tokens * num_experts];
        for t in 0..num_tokens {
            for e in 0..num_experts {
                // Distinct well-separated values so top-K IDs are unique and unambiguous.
                logits[t * num_experts + e] =
                    (((t * 131 + e * 17) % 128) as f32 - 64.0) * 0.07 + (e as f32) * 0.001;
            }
        }
        let biases: Vec<f32> = (0..num_experts)
            .map(|e| ((e as f32) * 0.29).sin() * 0.15)
            .collect();

        let ref_out = ref_moe_router_topk(&MoeRouterInput::SigmoidBias {
            logits: &logits,
            biases: &biases,
            num_tokens,
            num_experts,
            topk,
            bias_on_logits: bias_on_logits != 0,
            routed_scale: f64::from(routed_scale),
        });

        let bufs = vec![
            GuardedBufArg::input_f32(&logits),
            GuardedBufArg::input_f32(&biases),
            GuardedBufArg::output_u32(num_tokens * topk),
            GuardedBufArg::output_f32(num_tokens * topk),
        ];
        let steps = vec![DispatchStep {
            symbol: "laminar_moe_router_sigmoid_bias_topk",
            buf_indices: vec![0, 1, 2, 3],
            scalars: vec![
                ScalarArg::U32(num_tokens as u32),
                ScalarArg::U32(num_experts as u32),
                ScalarArg::U32(topk as u32),
                ScalarArg::U32(bias_on_logits),
                ScalarArg::F32(routed_scale),
            ],
            grid: [num_tokens as u32, 1, 1],
            block: [128, 1, 1],
        }];
        let out = exec.run_guarded_twice(&bufs, &steps, guard)?;

        let id_ref: Vec<f64> = ref_out.topk_ids.iter().copied().map(f64::from).collect();
        let w_ref: Vec<f64> = ref_out
            .topk_weights
            .iter()
            .copied()
            .map(f64::from)
            .collect();
        let id_contract = VerifyContract {
            max_abs_err: 0.0,
            max_rel_l2_err: 0.0,
            guard_canary_bytes: guard,
            ..VerifyContract::default()
        };
        let w_contract = VerifyContract {
            max_abs_err: 1e-4,
            max_rel_l2_err: 1e-4,
            guard_canary_bytes: guard,
            ..VerifyContract::default()
        };
        let id_res = evaluate_output_contract(
            "laminar_moe_router_sigmoid_bias_topk",
            case_name,
            VerifyInputSuite::NormalRandom,
            &backend,
            OutputElemFormat::U32,
            &id_ref,
            &out.run1[2],
            &out.run2[2],
            out.guard_corrupted,
            &id_contract,
        );
        let w_res = evaluate_output_contract(
            "laminar_moe_router_sigmoid_bias_topk",
            case_name,
            VerifyInputSuite::NormalRandom,
            &backend,
            OutputElemFormat::F32,
            &w_ref,
            &out.run1[3],
            &out.run2[3],
            out.guard_corrupted,
            &w_contract,
        );
        results.push(if id_res.passed { w_res } else { id_res });
    }

    // 22. laminar_moe_router_softmax_topk (norm_topk=1 and norm_topk=0)
    for (case_name, num_experts, top_k, norm_topk) in [
        ("norm1_e64_k4", 64usize, 4usize, 1u32),
        ("norm0_e128_k8", 128usize, 8usize, 0u32),
    ] {
        if !cfg.stress && norm_topk == 0 {
            continue;
        }
        let rows = 4usize;
        let mut logits = vec![0u16; rows * num_experts];
        for r in 0..rows {
            for e in 0..num_experts {
                let v = (((r * 97 + e * 23) % num_experts) as f64 - (num_experts as f64) * 0.5)
                    * 0.09
                    + (e as f64) * 0.002;
                logits[r * num_experts + e] = f64_to_bf16(v);
            }
        }
        let ref_out = ref_moe_router_topk(&MoeRouterInput::Softmax {
            logits_bf16: &logits,
            rows,
            num_experts,
            top_k,
            norm_topk: norm_topk != 0,
        });
        let bufs = vec![
            GuardedBufArg::input_bf16(&logits),
            GuardedBufArg::output_u32(rows * top_k),
            GuardedBufArg::output_f32(rows * top_k),
        ];
        let steps = vec![DispatchStep {
            symbol: "laminar_moe_router_softmax_topk",
            buf_indices: vec![0, 1, 2],
            scalars: vec![
                ScalarArg::U32(rows as u32),
                ScalarArg::U32(num_experts as u32),
                ScalarArg::U32(top_k as u32),
                ScalarArg::U32(norm_topk),
            ],
            grid: [rows as u32, 1, 1],
            block: [256, 1, 1],
        }];
        let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
        let id_ref: Vec<f64> = ref_out.topk_ids.iter().copied().map(f64::from).collect();
        let w_ref: Vec<f64> = ref_out
            .topk_weights
            .iter()
            .copied()
            .map(f64::from)
            .collect();
        let id_res = evaluate_output_contract(
            "laminar_moe_router_softmax_topk",
            case_name,
            VerifyInputSuite::NormalRandom,
            &backend,
            OutputElemFormat::U32,
            &id_ref,
            &out.run1[1],
            &out.run2[1],
            out.guard_corrupted,
            &VerifyContract {
                max_abs_err: 0.0,
                max_rel_l2_err: 0.0,
                guard_canary_bytes: guard,
                ..VerifyContract::default()
            },
        );
        let w_res = evaluate_output_contract(
            "laminar_moe_router_softmax_topk",
            case_name,
            VerifyInputSuite::NormalRandom,
            &backend,
            OutputElemFormat::F32,
            &w_ref,
            &out.run1[2],
            &out.run2[2],
            out.guard_corrupted,
            &VerifyContract {
                max_abs_err: 2e-2,
                max_rel_l2_err: 2e-2,
                guard_canary_bytes: guard,
                ..VerifyContract::default()
            },
        );
        results.push(if id_res.passed { w_res } else { id_res });
    }

    // 23. laminar_moe_mxfp4_w1_act (including non-multiple-of-128 latent_dim=96 / odd hidden=29!)
    for (case_name, latent_dim, hidden_dim, suite_tag) in [
        (
            "normal_t2_k2_d128_h32",
            128usize,
            32usize,
            VerifyInputSuite::NormalRandom,
        ),
        (
            "partial_nblk3_d96_h29",
            96usize,
            29usize,
            VerifyInputSuite::PartialTileAndRingWrap,
        ),
    ] {
        if !cfg.stress && suite_tag != VerifyInputSuite::NormalRandom {
            continue;
        }
        let num_tokens = 2usize;
        let topk = 2usize;
        let num_experts = 4usize;
        let clamp_scale = 7.0_f32;
        let inv_clamp_scale = 1.0_f32 / clamp_scale;
        let topk_ids = vec![0u32, 2, 3, 1];
        let latent_in = synth_bf16(
            num_tokens * latent_dim,
            TestInputSuite::NormalRandom,
            2301 + latent_dim as u64,
        );
        let (w1_q, w1_s) = synth_mxfp4_weights(num_experts * hidden_dim, latent_dim, 2302);
        let ref_y = ref_moe_mxfp4_w1_act(
            &latent_in,
            &topk_ids,
            &w1_q,
            &w1_s,
            num_tokens,
            topk,
            latent_dim,
            hidden_dim,
            f64::from(clamp_scale),
            f64::from(inv_clamp_scale),
        );
        let bufs = vec![
            GuardedBufArg::input_bf16(&latent_in),
            GuardedBufArg::input_u32(&topk_ids),
            GuardedBufArg::input_u8(w1_q),
            GuardedBufArg::input_u8(w1_s),
            GuardedBufArg::output_bf16(num_tokens * topk * hidden_dim),
        ];
        let steps = vec![DispatchStep {
            symbol: "laminar_moe_mxfp4_w1_act",
            buf_indices: vec![0, 1, 2, 3, 4],
            scalars: vec![
                ScalarArg::U32(num_tokens as u32),
                ScalarArg::U32(topk as u32),
                ScalarArg::U32(latent_dim as u32),
                ScalarArg::U32(hidden_dim as u32),
                ScalarArg::F32(clamp_scale),
                ScalarArg::F32(inv_clamp_scale),
            ],
            grid: [
                (hidden_dim as u32).div_ceil(4),
                topk as u32,
                num_tokens as u32,
            ],
            block: [128, 1, 1],
        }];
        let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
        results.push(evaluate_output_contract(
            "laminar_moe_mxfp4_w1_act",
            case_name,
            suite_tag,
            &backend,
            OutputElemFormat::Bf16,
            &bf16_vec_to_f64(&ref_y),
            &out.run1[4],
            &out.run2[4],
            out.guard_corrupted,
            &VerifyContract {
                max_abs_err: 0.6,
                max_rel_l2_err: 2.5e-2,
                guard_canary_bytes: guard,
                ..VerifyContract::default()
            },
        ));
    }

    // 24. laminar_moe_mxfp4_w2_combine (including non-multiple-of-128 hidden_dim=96 / odd latent=29!)
    for (case_name, latent_dim, hidden_dim, suite_tag) in [
        (
            "normal_t2_k2_d32_h128",
            32usize,
            128usize,
            VerifyInputSuite::NormalRandom,
        ),
        (
            "partial_nblk3_d29_h96",
            29usize,
            96usize,
            VerifyInputSuite::PartialTileAndRingWrap,
        ),
    ] {
        if !cfg.stress && suite_tag != VerifyInputSuite::NormalRandom {
            continue;
        }
        let num_tokens = 2usize;
        let topk = 2usize;
        let num_experts = 4usize;
        let topk_ids = vec![1u32, 3, 2, 0];
        let topk_weights = vec![0.65_f32, 0.35, 0.4, 0.6];
        let expert_hidden = synth_bf16(
            num_tokens * topk * hidden_dim,
            TestInputSuite::NormalRandom,
            2401 + hidden_dim as u64,
        );
        let (w2_q, w2_s) = synth_mxfp4_weights(num_experts * latent_dim, hidden_dim, 2402);
        let ref_y = ref_moe_mxfp4_w2_combine(
            &expert_hidden,
            &topk_ids,
            &topk_weights,
            &w2_q,
            &w2_s,
            num_tokens,
            topk,
            latent_dim,
            hidden_dim,
        );
        let bufs = vec![
            GuardedBufArg::input_bf16(&expert_hidden),
            GuardedBufArg::input_u32(&topk_ids),
            GuardedBufArg::input_f32(&topk_weights),
            GuardedBufArg::input_u8(w2_q),
            GuardedBufArg::input_u8(w2_s),
            GuardedBufArg::output_bf16(num_tokens * latent_dim),
        ];
        let steps = vec![DispatchStep {
            symbol: "laminar_moe_mxfp4_w2_combine",
            buf_indices: vec![0, 1, 2, 3, 4, 5],
            scalars: vec![
                ScalarArg::U32(num_tokens as u32),
                ScalarArg::U32(topk as u32),
                ScalarArg::U32(latent_dim as u32),
                ScalarArg::U32(hidden_dim as u32),
            ],
            grid: [(latent_dim as u32).div_ceil(4), num_tokens as u32, 1],
            block: [128, 1, 1],
        }];
        let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
        results.push(evaluate_output_contract(
            "laminar_moe_mxfp4_w2_combine",
            case_name,
            suite_tag,
            &backend,
            OutputElemFormat::Bf16,
            &bf16_vec_to_f64(&ref_y),
            &out.run1[5],
            &out.run2[5],
            out.guard_corrupted,
            &VerifyContract {
                max_abs_err: 0.4,
                max_rel_l2_err: 2.0e-2,
                guard_canary_bytes: guard,
                ..VerifyContract::default()
            },
        ));
    }

    // 25. laminar_moe_nvfp4_w1_act (Normal + ScaleRescaleStress with odd n_blk=9)
    for (case_name, latent_dim, hidden_dim, stress, suite_tag) in [
        (
            "normal_t2_k2_d128_h32",
            128usize,
            32usize,
            false,
            VerifyInputSuite::NormalRandom,
        ),
        (
            "scale_stress_d144_h29",
            144usize,
            29usize,
            true,
            VerifyInputSuite::ScaleRescaleStress,
        ),
    ] {
        if !cfg.stress && stress {
            continue;
        }
        let num_tokens = 2usize;
        let topk = 2usize;
        let num_experts = 4usize;
        let clamp_scale = 7.0_f32;
        let inv_clamp_scale = 1.0_f32 / clamp_scale;
        let topk_ids = vec![0u32, 2, 3, 1];
        let latent_in = synth_bf16(
            num_tokens * latent_dim,
            TestInputSuite::NormalRandom,
            2501 + latent_dim as u64,
        );
        let (w1_q, w1_s, gs) =
            synth_nvfp4_weights(num_experts * hidden_dim, latent_dim, stress, 2502);
        let ref_y = ref_moe_expert_nvfp4(&MoeExpertNvfp4Input::ClampedRelu2 {
            latent_in: &latent_in,
            topk_ids: &topk_ids,
            w1_q: &w1_q,
            w1_s: &w1_s,
            num_tokens,
            topk,
            latent_dim,
            hidden_dim,
            global_scale: f64::from(gs),
            clamp_scale: f64::from(clamp_scale),
            inv_clamp_scale: f64::from(inv_clamp_scale),
        });
        let bufs = vec![
            GuardedBufArg::input_bf16(&latent_in),
            GuardedBufArg::input_u32(&topk_ids),
            GuardedBufArg::input_u8(w1_q),
            GuardedBufArg::input_u8(w1_s),
            GuardedBufArg::output_bf16(num_tokens * topk * hidden_dim),
        ];
        let steps = vec![DispatchStep {
            symbol: "laminar_moe_nvfp4_w1_act",
            buf_indices: vec![0, 1, 2, 3, 4],
            scalars: vec![
                ScalarArg::U32(num_tokens as u32),
                ScalarArg::U32(topk as u32),
                ScalarArg::U32(latent_dim as u32),
                ScalarArg::U32(hidden_dim as u32),
                ScalarArg::F32(gs),
                ScalarArg::F32(clamp_scale),
                ScalarArg::F32(inv_clamp_scale),
            ],
            grid: [
                (hidden_dim as u32).div_ceil(4),
                topk as u32,
                num_tokens as u32,
            ],
            block: [128, 1, 1],
        }];
        let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
        results.push(evaluate_output_contract(
            "laminar_moe_nvfp4_w1_act",
            case_name,
            suite_tag,
            &backend,
            OutputElemFormat::Bf16,
            &bf16_vec_to_f64(&ref_y),
            &out.run1[4],
            &out.run2[4],
            out.guard_corrupted,
            &VerifyContract {
                max_abs_err: if stress { 0.8 } else { 0.5 },
                max_rel_l2_err: 2.5e-2,
                guard_canary_bytes: guard,
                ..VerifyContract::default()
            },
        ));
    }

    // 26. laminar_moe_nvfp4_w2_combine (Normal + ScaleRescaleStress with odd n_blk=9)
    for (case_name, latent_dim, hidden_dim, stress, suite_tag) in [
        (
            "normal_t2_k2_d32_h128",
            32usize,
            128usize,
            false,
            VerifyInputSuite::NormalRandom,
        ),
        (
            "scale_stress_d29_h144",
            29usize,
            144usize,
            true,
            VerifyInputSuite::ScaleRescaleStress,
        ),
    ] {
        if !cfg.stress && stress {
            continue;
        }
        let num_tokens = 2usize;
        let topk = 2usize;
        let num_experts = 4usize;
        let topk_ids = vec![2u32, 0, 1, 3];
        let topk_weights = vec![0.7_f32, 0.3, 0.45, 0.55];
        let expert_hidden = synth_bf16(
            num_tokens * topk * hidden_dim,
            TestInputSuite::NormalRandom,
            2601 + hidden_dim as u64,
        );
        let (w2_q, w2_s, gs) =
            synth_nvfp4_weights(num_experts * latent_dim, hidden_dim, stress, 2602);
        let ref_y = ref_moe_nvfp4_w2_combine(
            &expert_hidden,
            &topk_ids,
            &topk_weights,
            &w2_q,
            &w2_s,
            num_tokens,
            topk,
            latent_dim,
            hidden_dim,
            f64::from(gs),
        );
        let bufs = vec![
            GuardedBufArg::input_bf16(&expert_hidden),
            GuardedBufArg::input_u32(&topk_ids),
            GuardedBufArg::input_f32(&topk_weights),
            GuardedBufArg::input_u8(w2_q),
            GuardedBufArg::input_u8(w2_s),
            GuardedBufArg::output_bf16(num_tokens * latent_dim),
        ];
        let steps = vec![DispatchStep {
            symbol: "laminar_moe_nvfp4_w2_combine",
            buf_indices: vec![0, 1, 2, 3, 4, 5],
            scalars: vec![
                ScalarArg::U32(num_tokens as u32),
                ScalarArg::U32(topk as u32),
                ScalarArg::U32(latent_dim as u32),
                ScalarArg::U32(hidden_dim as u32),
                ScalarArg::F32(gs),
            ],
            grid: [(latent_dim as u32).div_ceil(4), num_tokens as u32, 1],
            block: [128, 1, 1],
        }];
        let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
        results.push(evaluate_output_contract(
            "laminar_moe_nvfp4_w2_combine",
            case_name,
            suite_tag,
            &backend,
            OutputElemFormat::Bf16,
            &bf16_vec_to_f64(&ref_y),
            &out.run1[5],
            &out.run2[5],
            out.guard_corrupted,
            &VerifyContract {
                max_abs_err: if stress { 0.4 } else { 0.2 },
                max_rel_l2_err: 2.0e-2,
                guard_canary_bytes: guard,
                ..VerifyContract::default()
            },
        ));
    }

    // 27. laminar_moe_nvfp4_gate_up_swiglu (Normal + ScaleRescaleStress with odd n_blk=9)
    for (case_name, hidden_dim, inter_dim, stress, suite_tag) in [
        (
            "normal_t2_k2_d128_i32",
            128usize,
            32usize,
            false,
            VerifyInputSuite::NormalRandom,
        ),
        (
            "scale_stress_d144_i29",
            144usize,
            29usize,
            true,
            VerifyInputSuite::ScaleRescaleStress,
        ),
    ] {
        if !cfg.stress && stress {
            continue;
        }
        let num_tokens = 2usize;
        let topk = 2usize;
        let num_experts = 4usize;
        let topk_ids = vec![3u32, 1, 0, 2];
        let x = synth_bf16(
            num_tokens * hidden_dim,
            TestInputSuite::NormalRandom,
            2701 + hidden_dim as u64,
        );
        let (w_gate_q, w_gate_s, gs2_gate) =
            synth_nvfp4_weights(num_experts * inter_dim, hidden_dim, stress, 2702);
        let (w_up_q, w_up_s, gs2_up) =
            synth_nvfp4_weights(num_experts * inter_dim, hidden_dim, stress, 2703);
        let ref_y = ref_moe_expert_nvfp4(&MoeExpertNvfp4Input::SwiGlu {
            x: &x,
            topk_ids: &topk_ids,
            w_gate_q: &w_gate_q,
            w_gate_s: &w_gate_s,
            w_up_q: &w_up_q,
            w_up_s: &w_up_s,
            num_tokens,
            topk,
            hidden_dim,
            inter_dim,
            gs2_gate: f64::from(gs2_gate),
            gs2_up: f64::from(gs2_up),
        });
        let bufs = vec![
            GuardedBufArg::input_bf16(&x),
            GuardedBufArg::input_u32(&topk_ids),
            GuardedBufArg::input_u8(w_gate_q),
            GuardedBufArg::input_u8(w_gate_s),
            GuardedBufArg::input_u8(w_up_q),
            GuardedBufArg::input_u8(w_up_s),
            GuardedBufArg::output_bf16(num_tokens * topk * inter_dim),
        ];
        let steps = vec![DispatchStep {
            symbol: "laminar_moe_nvfp4_gate_up_swiglu",
            buf_indices: vec![0, 1, 2, 3, 4, 5, 6],
            scalars: vec![
                ScalarArg::U32(num_tokens as u32),
                ScalarArg::U32(topk as u32),
                ScalarArg::U32(hidden_dim as u32),
                ScalarArg::U32(inter_dim as u32),
                ScalarArg::F32(gs2_gate),
                ScalarArg::F32(gs2_up),
            ],
            grid: [
                (inter_dim as u32).div_ceil(4),
                topk as u32,
                num_tokens as u32,
            ],
            block: [128, 1, 1],
        }];
        let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
        results.push(evaluate_output_contract(
            "laminar_moe_nvfp4_gate_up_swiglu",
            case_name,
            suite_tag,
            &backend,
            OutputElemFormat::Bf16,
            &bf16_vec_to_f64(&ref_y),
            &out.run1[6],
            &out.run2[6],
            out.guard_corrupted,
            &VerifyContract {
                max_abs_err: if stress { 2.0 } else { 0.4 },
                max_rel_l2_err: 2.5e-2,
                guard_canary_bytes: guard,
                ..VerifyContract::default()
            },
        ));
    }

    // 28. laminar_moe_bf16_gate_up_swiglu (odd hidden_dim=130 & odd inter_dim=29)
    {
        let num_tokens = 2usize;
        let topk = 3usize;
        let num_experts = 4usize;
        let hidden_dim = 130usize;
        let inter_dim = 29usize;
        let topk_ids = vec![0u32, 2, 3, 1, 3, 0];
        let x = synth_bf16(num_tokens * hidden_dim, TestInputSuite::NormalRandom, 2801);
        let w_gate = synth_bf16(
            num_experts * inter_dim * hidden_dim,
            TestInputSuite::NormalRandom,
            2802,
        );
        let w_up = synth_bf16(
            num_experts * inter_dim * hidden_dim,
            TestInputSuite::NormalRandom,
            2803,
        );
        let ref_y = ref_moe_bf16_gate_up_swiglu(
            &x, &topk_ids, &w_gate, &w_up, num_tokens, topk, hidden_dim, inter_dim,
        );
        let bufs = vec![
            GuardedBufArg::input_bf16(&x),
            GuardedBufArg::input_u32(&topk_ids),
            GuardedBufArg::input_bf16(&w_gate),
            GuardedBufArg::input_bf16(&w_up),
            GuardedBufArg::output_bf16(num_tokens * topk * inter_dim),
        ];
        let steps = vec![DispatchStep {
            symbol: "laminar_moe_bf16_gate_up_swiglu",
            buf_indices: vec![0, 1, 2, 3, 4],
            scalars: vec![
                ScalarArg::U32(num_tokens as u32),
                ScalarArg::U32(topk as u32),
                ScalarArg::U32(hidden_dim as u32),
                ScalarArg::U32(inter_dim as u32),
            ],
            grid: [
                (inter_dim as u32).div_ceil(4),
                topk as u32,
                num_tokens as u32,
            ],
            block: [128, 1, 1],
        }];
        let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
        results.push(evaluate_output_contract(
            "laminar_moe_bf16_gate_up_swiglu",
            "partial_t2_k3_d130_i29",
            VerifyInputSuite::PartialTileAndRingWrap,
            &backend,
            OutputElemFormat::Bf16,
            &bf16_vec_to_f64(&ref_y),
            &out.run1[4],
            &out.run2[4],
            out.guard_corrupted,
            &VerifyContract {
                max_abs_err: 0.4,
                max_rel_l2_err: 2.0e-2,
                guard_canary_bytes: guard,
                ..VerifyContract::default()
            },
        ));
    }

    // 29. laminar_moe_bf16_down_combine (odd latent_dim=29 & odd hidden_dim=130)
    {
        let num_tokens = 2usize;
        let topk = 3usize;
        let num_experts = 4usize;
        let latent_dim = 29usize;
        let hidden_dim = 130usize;
        let topk_ids = vec![1u32, 3, 0, 2, 0, 1];
        let topk_weights = vec![0.5_f32, 0.3, 0.2, 0.4, 0.35, 0.25];
        let expert_hidden = synth_bf16(
            num_tokens * topk * hidden_dim,
            TestInputSuite::NormalRandom,
            2901,
        );
        let w2 = synth_bf16(
            num_experts * latent_dim * hidden_dim,
            TestInputSuite::NormalRandom,
            2902,
        );
        let ref_y = ref_moe_bf16_down_combine(
            &expert_hidden,
            &topk_ids,
            &topk_weights,
            &w2,
            num_tokens,
            topk,
            latent_dim,
            hidden_dim,
        );
        let bufs = vec![
            GuardedBufArg::input_bf16(&expert_hidden),
            GuardedBufArg::input_u32(&topk_ids),
            GuardedBufArg::input_f32(&topk_weights),
            GuardedBufArg::input_bf16(&w2),
            GuardedBufArg::output_bf16(num_tokens * latent_dim),
        ];
        let steps = vec![DispatchStep {
            symbol: "laminar_moe_bf16_down_combine",
            buf_indices: vec![0, 1, 2, 3, 4],
            scalars: vec![
                ScalarArg::U32(num_tokens as u32),
                ScalarArg::U32(topk as u32),
                ScalarArg::U32(latent_dim as u32),
                ScalarArg::U32(hidden_dim as u32),
            ],
            grid: [(latent_dim as u32).div_ceil(4), num_tokens as u32, 1],
            block: [128, 1, 1],
        }];
        let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
        results.push(evaluate_output_contract(
            "laminar_moe_bf16_down_combine",
            "partial_t2_k3_d29_h130",
            VerifyInputSuite::PartialTileAndRingWrap,
            &backend,
            OutputElemFormat::Bf16,
            &bf16_vec_to_f64(&ref_y),
            &out.run1[4],
            &out.run2[4],
            out.guard_corrupted,
            &VerifyContract {
                max_abs_err: 0.25,
                max_rel_l2_err: 2.0e-2,
                guard_canary_bytes: guard,
                ..VerifyContract::default()
            },
        ));
    }

    // 30. laminar_moe_bf16_w1_relu2 (unclamped ReLU^2, partial latent_dim=130 & hidden_dim=37)
    {
        let num_tokens = 2usize;
        let topk = 3usize;
        let num_experts = 4usize;
        let latent_dim = 130usize;
        let hidden_dim = 37usize;
        let topk_ids = vec![2u32, 0, 3, 1, 3, 0];
        let latent_in = synth_bf16(num_tokens * latent_dim, TestInputSuite::NormalRandom, 3001);
        let w1 = synth_bf16(
            num_experts * hidden_dim * latent_dim,
            TestInputSuite::NormalRandom,
            3002,
        );
        let ref_y = ref_moe_bf16_w1_relu2(
            &latent_in, &topk_ids, &w1, num_tokens, topk, latent_dim, hidden_dim,
        );
        let bufs = vec![
            GuardedBufArg::input_bf16(&latent_in),
            GuardedBufArg::input_u32(&topk_ids),
            GuardedBufArg::input_bf16(&w1),
            GuardedBufArg::output_bf16(num_tokens * topk * hidden_dim),
        ];
        let steps = vec![DispatchStep {
            symbol: "laminar_moe_bf16_w1_relu2",
            buf_indices: vec![0, 1, 2, 3],
            scalars: vec![
                ScalarArg::U32(num_tokens as u32),
                ScalarArg::U32(topk as u32),
                ScalarArg::U32(latent_dim as u32),
                ScalarArg::U32(hidden_dim as u32),
            ],
            grid: [
                (hidden_dim as u32).div_ceil(4),
                topk as u32,
                num_tokens as u32,
            ],
            block: [128, 1, 1],
        }];
        let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
        results.push(evaluate_output_contract(
            "laminar_moe_bf16_w1_relu2",
            "partial_t2_k3_d130_h37",
            VerifyInputSuite::PartialTileAndRingWrap,
            &backend,
            OutputElemFormat::Bf16,
            &bf16_vec_to_f64(&ref_y),
            &out.run1[3],
            &out.run2[3],
            out.guard_corrupted,
            &VerifyContract {
                max_abs_err: 0.5,
                max_rel_l2_err: 2.0e-2,
                guard_canary_bytes: guard,
                ..VerifyContract::default()
            },
        ));
    }

    // 31. laminar_moe_nvfp4_w1_relu2 (Normal + ScaleRescaleStress with odd n_blk=9)
    for (case_name, latent_dim, hidden_dim, stress, suite_tag) in [
        (
            "normal_t2_k2_d128_h32",
            128usize,
            32usize,
            false,
            VerifyInputSuite::NormalRandom,
        ),
        (
            "scale_stress_d144_h29",
            144usize,
            29usize,
            true,
            VerifyInputSuite::ScaleRescaleStress,
        ),
    ] {
        if !cfg.stress && stress {
            continue;
        }
        let num_tokens = 2usize;
        let topk = 2usize;
        let num_experts = 4usize;
        let topk_ids = vec![0u32, 3, 2, 1];
        let latent_in = synth_bf16(
            num_tokens * latent_dim,
            TestInputSuite::NormalRandom,
            3101 + latent_dim as u64,
        );
        let (w1_q, w1_s, gs) =
            synth_nvfp4_weights(num_experts * hidden_dim, latent_dim, stress, 3102);
        let ref_y = ref_moe_expert_nvfp4(&MoeExpertNvfp4Input::Relu2 {
            latent_in: &latent_in,
            topk_ids: &topk_ids,
            w1_q: &w1_q,
            w1_s: &w1_s,
            num_tokens,
            topk,
            latent_dim,
            hidden_dim,
            global_scale: f64::from(gs),
        });
        let bufs = vec![
            GuardedBufArg::input_bf16(&latent_in),
            GuardedBufArg::input_u32(&topk_ids),
            GuardedBufArg::input_u8(w1_q),
            GuardedBufArg::input_u8(w1_s),
            GuardedBufArg::output_bf16(num_tokens * topk * hidden_dim),
        ];
        let steps = vec![DispatchStep {
            symbol: "laminar_moe_nvfp4_w1_relu2",
            buf_indices: vec![0, 1, 2, 3, 4],
            scalars: vec![
                ScalarArg::U32(num_tokens as u32),
                ScalarArg::U32(topk as u32),
                ScalarArg::U32(latent_dim as u32),
                ScalarArg::U32(hidden_dim as u32),
                ScalarArg::F32(gs),
            ],
            grid: [
                (hidden_dim as u32).div_ceil(4),
                topk as u32,
                num_tokens as u32,
            ],
            block: [128, 1, 1],
        }];
        let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
        results.push(evaluate_output_contract(
            "laminar_moe_nvfp4_w1_relu2",
            case_name,
            suite_tag,
            &backend,
            OutputElemFormat::Bf16,
            &bf16_vec_to_f64(&ref_y),
            &out.run1[4],
            &out.run2[4],
            out.guard_corrupted,
            &VerifyContract {
                max_abs_err: if stress { 2.0 } else { 0.8 },
                max_rel_l2_err: 2.0e-2,
                guard_canary_bytes: guard,
                ..VerifyContract::default()
            },
        ));
    }

    Ok(())
}

#[expect(
    clippy::too_many_lines,
    reason = "Verifies all 3 generic Mamba-2 SSM canonical kernels against pure-Rust f64 oracles."
)]
fn verify_mamba_suite(
    exec: &mut GpuExecutor,
    cfg: &VerifyConfig,
    results: &mut Vec<VerifyCaseResult>,
) -> anyhow::Result<()> {
    let guard = cfg.guard_canary_bytes;
    let backend = exec.label().to_owned();

    // 1. laminar_mamba2_conv1d_silu (k=4 fast path with strided offset + bias, and generic k=3 no-bias)
    for (case_name, n_toks, channels, kernel_size, in_stride, in_offset, has_bias, suite_tag) in [
        (
            "k4_strided_bias_t5_c320",
            5usize,
            320usize,
            4usize,
            448usize,
            64usize,
            true,
            VerifyInputSuite::NormalRandom,
        ),
        (
            "k3_nobias_partial_t3_c273",
            3usize,
            273usize,
            3usize,
            300usize,
            17usize,
            false,
            VerifyInputSuite::PartialTileAndRingWrap,
        ),
    ] {
        if !cfg.stress && suite_tag != VerifyInputSuite::NormalRandom {
            continue;
        }
        let state_len = kernel_size - 1;
        let x_in = synth_bf16(
            n_toks * in_stride,
            TestInputSuite::NormalRandom,
            4101 + channels as u64,
        );
        let conv_w: Vec<f32> = (0..channels * kernel_size)
            .map(|i| ((i as f32) * 0.13 + 0.2).sin() * 0.5)
            .collect();
        let conv_b: Vec<f32> = (0..channels)
            .map(|i| ((i as f32) * 0.07 - 0.1).cos() * 0.25)
            .collect();
        let conv_state_init: Vec<f32> = (0..channels * state_len)
            .map(|i| ((i as f32) * 0.19).sin() * 0.4)
            .collect();
        let expected = ref_mamba2_conv1d_silu(
            &x_in,
            &conv_w,
            &conv_b,
            &conv_state_init,
            n_toks,
            channels,
            kernel_size,
            in_stride,
            in_offset,
            has_bias,
        );
        let bufs = vec![
            GuardedBufArg::input_bf16(&x_in),
            GuardedBufArg::input_f32(&conv_w),
            GuardedBufArg::input_f32(&conv_b),
            GuardedBufArg::inout_f32(&conv_state_init),
            GuardedBufArg::output_bf16(n_toks * channels),
        ];
        let steps = vec![DispatchStep {
            symbol: "laminar_mamba2_conv1d_silu",
            buf_indices: vec![0, 1, 2, 3, 4],
            scalars: vec![
                ScalarArg::U32(n_toks as u32),
                ScalarArg::U32(channels as u32),
                ScalarArg::U32(kernel_size as u32),
                ScalarArg::U32(in_stride as u32),
                ScalarArg::U32(in_offset as u32),
                ScalarArg::U32(u32::from(has_bias)),
            ],
            grid: [(channels as u32).div_ceil(256), 1, 1],
            block: [256, 1, 1],
        }];
        let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
        let out_contract = VerifyContract {
            max_abs_err: 0.04,
            max_rel_l2_err: 1.5e-2,
            guard_canary_bytes: guard,
            ..VerifyContract::default()
        };
        results.push(evaluate_output_contract(
            "laminar_mamba2_conv1d_silu",
            &format!("{case_name}_out"),
            suite_tag,
            &backend,
            OutputElemFormat::Bf16,
            &bf16_vec_to_f64(&expected.out_y),
            &out.run1[4],
            &out.run2[4],
            out.guard_corrupted,
            &out_contract,
        ));
        let st_expected: Vec<f64> = expected.conv_state.iter().map(|&v| f64::from(v)).collect();
        results.push(evaluate_output_contract(
            "laminar_mamba2_conv1d_silu",
            &format!("{case_name}_state"),
            suite_tag,
            &backend,
            OutputElemFormat::F32,
            &st_expected,
            &out.run1[3],
            &out.run2[3],
            out.guard_corrupted,
            &VerifyContract {
                max_abs_err: 1e-5,
                max_rel_l2_err: 1e-5,
                guard_canary_bytes: guard,
                ..VerifyContract::default()
            },
        ));
    }

    // 2. laminar_mamba2_ssd_scan (exact Nemotron-H n_groups=8, n_heads=64, head_dim=64, d_state=128 + generic partial shape)
    for (
        case_name,
        n_toks,
        n_heads,
        head_dim,
        d_state,
        n_groups,
        dt_stride,
        dt_offset,
        suite_tag,
    ) in [
        (
            "g8_h64_d64_s128_t4",
            4usize,
            64usize,
            64usize,
            128usize,
            8usize,
            1024usize,
            960usize,
            VerifyInputSuite::NormalRandom,
        ),
        (
            "generic_g4_h12_d17_s48_t3",
            3usize,
            12usize,
            17usize,
            48usize,
            4usize,
            64usize,
            20usize,
            VerifyInputSuite::PartialTileAndRingWrap,
        ),
    ] {
        if !cfg.stress && suite_tag != VerifyInputSuite::NormalRandom {
            continue;
        }
        let d_inner = n_heads * head_dim;
        let x_bc_stride = d_inner + 2 * n_groups * d_state;
        let x_bc = synth_bf16(
            n_toks * x_bc_stride,
            TestInputSuite::NormalRandom,
            4201 + n_heads as u64,
        );
        let dt_in = synth_bf16(
            n_toks * dt_stride,
            TestInputSuite::NormalRandom,
            4202 + n_heads as u64,
        );
        let dt_bias: Vec<f32> = (0..n_heads).map(|h| -1.5 + (h as f32) * 0.03).collect();
        let a_neg: Vec<f32> = (0..n_heads)
            .map(|h| -0.5 - ((h % 7) as f32) * 0.2)
            .collect();
        let d_skip: Vec<f32> = (0..n_heads)
            .map(|h| 0.5 + ((h % 5) as f32) * 0.15)
            .collect();
        let ssm_state_init: Vec<f32> = (0..n_heads * head_dim * d_state)
            .map(|i| ((i as f32) * 0.071).sin() * 0.1)
            .collect();
        let dt_lo = 0.001_f32;
        let dt_hi = 0.1_f32;

        let expected = ref_mamba2_ssd_scan(
            &x_bc,
            &dt_in,
            &dt_bias,
            &a_neg,
            &d_skip,
            &ssm_state_init,
            n_toks,
            n_heads,
            head_dim,
            d_state,
            n_groups,
            dt_stride,
            dt_offset,
            f64::from(dt_lo),
            f64::from(dt_hi),
        );
        let bufs = vec![
            GuardedBufArg::input_bf16(&x_bc),
            GuardedBufArg::input_bf16(&dt_in),
            GuardedBufArg::input_f32(&dt_bias),
            GuardedBufArg::input_f32(&a_neg),
            GuardedBufArg::input_f32(&d_skip),
            GuardedBufArg::inout_f32(&ssm_state_init),
            GuardedBufArg::output_bf16(n_toks * d_inner),
        ];
        let steps = vec![DispatchStep {
            symbol: "laminar_mamba2_ssd_scan",
            buf_indices: vec![0, 1, 2, 3, 4, 5, 6],
            scalars: vec![
                ScalarArg::U32(n_toks as u32),
                ScalarArg::U32(n_heads as u32),
                ScalarArg::U32(head_dim as u32),
                ScalarArg::U32(d_state as u32),
                ScalarArg::U32(n_groups as u32),
                ScalarArg::U32(dt_stride as u32),
                ScalarArg::U32(dt_offset as u32),
                ScalarArg::F32(dt_lo),
                ScalarArg::F32(dt_hi),
            ],
            grid: [(head_dim as u32).div_ceil(4), n_heads as u32, 1],
            block: [128, 1, 1],
        }];
        let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
        results.push(evaluate_output_contract(
            "laminar_mamba2_ssd_scan",
            &format!("{case_name}_out"),
            suite_tag,
            &backend,
            OutputElemFormat::Bf16,
            &bf16_vec_to_f64(&expected.y_out),
            &out.run1[6],
            &out.run2[6],
            out.guard_corrupted,
            &VerifyContract {
                max_abs_err: 0.08,
                max_rel_l2_err: 1.5e-2,
                guard_canary_bytes: guard,
                ..VerifyContract::default()
            },
        ));
        let st_expected: Vec<f64> = expected.ssm_state.iter().map(|&v| f64::from(v)).collect();
        results.push(evaluate_output_contract(
            "laminar_mamba2_ssd_scan",
            &format!("{case_name}_state"),
            suite_tag,
            &backend,
            OutputElemFormat::F32,
            &st_expected,
            &out.run1[5],
            &out.run2[5],
            out.guard_corrupted,
            &VerifyContract {
                max_abs_err: 1e-4,
                max_rel_l2_err: 1e-4,
                guard_canary_bytes: guard,
                ..VerifyContract::default()
            },
        ));
    }

    // 3. laminar_mamba_rmsnorm_gated_bf16 (g=8, group_size=512 + odd partial group_size=137)
    for (case_name, n_toks, n_groups, group_size, gate_stride, gate_offset, eps, suite_tag) in [
        (
            "g8_gs512_t3",
            3usize,
            8usize,
            512usize,
            6144usize,
            0usize,
            1e-5_f32,
            VerifyInputSuite::NormalRandom,
        ),
        (
            "partial_g3_gs137_t2",
            2usize,
            3usize,
            137usize,
            512usize,
            33usize,
            1e-6_f32,
            VerifyInputSuite::PartialTileAndRingWrap,
        ),
    ] {
        if !cfg.stress && suite_tag != VerifyInputSuite::NormalRandom {
            continue;
        }
        let d_inner = n_groups * group_size;
        let y = synth_bf16(
            n_toks * d_inner,
            TestInputSuite::NormalRandom,
            4301 + group_size as u64,
        );
        let z_in = synth_bf16(
            n_toks * gate_stride,
            TestInputSuite::NormalRandom,
            4302 + group_size as u64,
        );
        let w: Vec<f32> = (0..d_inner)
            .map(|i| 0.8 + ((i as f32) * 0.11).sin() * 0.3)
            .collect();
        let expected = ref_mamba_rmsnorm_gated_bf16(
            &y,
            &z_in,
            &w,
            n_toks,
            n_groups,
            group_size,
            gate_stride,
            gate_offset,
            f64::from(eps),
        );
        let bufs = vec![
            GuardedBufArg::input_bf16(&y),
            GuardedBufArg::input_bf16(&z_in),
            GuardedBufArg::input_f32(&w),
            GuardedBufArg::output_bf16(n_toks * d_inner),
        ];
        let steps = vec![DispatchStep {
            symbol: "laminar_mamba_rmsnorm_gated_bf16",
            buf_indices: vec![0, 1, 2, 3],
            scalars: vec![
                ScalarArg::U32(n_toks as u32),
                ScalarArg::U32(n_groups as u32),
                ScalarArg::U32(group_size as u32),
                ScalarArg::U32(gate_stride as u32),
                ScalarArg::U32(gate_offset as u32),
                ScalarArg::F32(eps),
            ],
            grid: [n_groups as u32, n_toks as u32, 1],
            block: [256, 1, 1],
        }];
        let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
        results.push(evaluate_output_contract(
            "laminar_mamba_rmsnorm_gated_bf16",
            case_name,
            suite_tag,
            &backend,
            OutputElemFormat::Bf16,
            &bf16_vec_to_f64(&expected),
            &out.run1[3],
            &out.run2[3],
            out.guard_corrupted,
            &VerifyContract {
                max_abs_err: 0.04,
                max_rel_l2_err: 1.5e-2,
                guard_canary_bytes: guard,
                ..VerifyContract::default()
            },
        ));
    }

    Ok(())
}

#[expect(
    clippy::too_many_lines,
    clippy::similar_names,
    reason = "Verifies all 7 canonical DFlash-2 draft, attention, topk, selector, tap-packing, and coupled sampling kernels."
)]
fn verify_dflash_suite(
    exec: &mut GpuExecutor,
    cfg: &VerifyConfig,
    results: &mut Vec<VerifyCaseResult>,
) -> anyhow::Result<()> {
    let guard = cfg.guard_canary_bytes;
    let backend = exec.label().to_owned();
    let kind = exec.kind();

    // 30. laminar_dflash_qk_norm_rope_kv_append (weighted QK-norm + RoPE + SWA ring wrap)
    for (case_name, do_q, write_kv) in [
        ("weighted_ring_wrap_doq1", 1u32, 1u32),
        ("k_only_doq0_writekv1", 0u32, 1u32),
    ] {
        if !cfg.stress && do_q == 0 {
            continue;
        }
        let n_q = 8usize;
        let n_kv = 2usize;
        let head_dim = 128usize;
        let kv_cap = 64usize;
        let pos0 = 62usize; // wraps past 64!
        let n_toks = 4usize;
        let eps = 1e-6_f32;
        let rope_theta = 10_000.0_f32;

        let q = synth_bf16(n_toks * n_q * head_dim, TestInputSuite::NormalRandom, 3001);
        let k = synth_bf16(n_toks * n_kv * head_dim, TestInputSuite::NormalRandom, 3002);
        let v = synth_bf16(n_toks * n_kv * head_dim, TestInputSuite::NormalRandom, 3003);
        let q_norm_w = synth_bf16(head_dim, TestInputSuite::NormalRandom, 3004);
        let k_norm_w = synth_bf16(head_dim, TestInputSuite::NormalRandom, 3005);
        let kv_k = vec![0u16; kv_cap * n_kv * head_dim];
        let kv_v = vec![0u16; kv_cap * n_kv * head_dim];

        let mut ref_q = q.clone();
        let mut ref_k = k.clone();
        let mut ref_kv_k = kv_k.clone();
        let mut ref_kv_v = kv_v.clone();
        ref_dflash_qk_norm_rope_kv_append(
            &mut ref_q,
            &mut ref_k,
            &v,
            &q_norm_w,
            &k_norm_w,
            &mut ref_kv_k,
            &mut ref_kv_v,
            pos0,
            n_toks,
            n_q,
            n_kv,
            head_dim,
            f64::from(eps),
            f64::from(rope_theta),
            kv_cap,
            do_q != 0,
            write_kv != 0,
        );

        let bufs = vec![
            GuardedBufArg::inout_bf16(&q),
            GuardedBufArg::inout_bf16(&k),
            GuardedBufArg::input_bf16(&v),
            GuardedBufArg::input_bf16(&q_norm_w),
            GuardedBufArg::input_bf16(&k_norm_w),
            GuardedBufArg::inout_bf16(&kv_k),
            GuardedBufArg::inout_bf16(&kv_v),
        ];
        let gx = if do_q != 0 {
            (n_q + n_kv) as u32
        } else {
            n_kv as u32
        };
        let steps = vec![DispatchStep {
            symbol: "laminar_dflash_qk_norm_rope_kv_append",
            buf_indices: vec![0, 1, 2, 3, 4, 5, 6],
            scalars: vec![
                ScalarArg::U32(pos0 as u32),
                ScalarArg::U32(n_toks as u32),
                ScalarArg::U32(n_q as u32),
                ScalarArg::U32(n_kv as u32),
                ScalarArg::U32(head_dim as u32),
                ScalarArg::F32(eps),
                ScalarArg::F32(rope_theta),
                ScalarArg::U32(kv_cap as u32),
                ScalarArg::U32(do_q),
                ScalarArg::U32(write_kv),
            ],
            grid: [gx, n_toks as u32, 1],
            block: [(head_dim / 2) as u32, 1, 1],
        }];
        let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
        let contract = VerifyContract {
            max_abs_err: 0.05,
            max_rel_l2_err: 1.5e-2,
            guard_canary_bytes: guard,
            ..VerifyContract::default()
        };
        let q_check = evaluate_output_contract(
            "laminar_dflash_qk_norm_rope_kv_append",
            case_name,
            VerifyInputSuite::PartialTileAndRingWrap,
            &backend,
            OutputElemFormat::Bf16,
            &bf16_vec_to_f64(&ref_q),
            &out.run1[0],
            &out.run2[0],
            out.guard_corrupted,
            &contract,
        );
        let kv_check = evaluate_output_contract(
            "laminar_dflash_qk_norm_rope_kv_append",
            case_name,
            VerifyInputSuite::PartialTileAndRingWrap,
            &backend,
            OutputElemFormat::Bf16,
            &bf16_vec_to_f64(&ref_kv_k),
            &out.run1[5],
            &out.run2[5],
            out.guard_corrupted,
            &contract,
        );
        results.push(if q_check.passed { kv_check } else { q_check });
    }

    // 31. laminar_dflash_conv_apply (side=0 & side=1 grouped 2-tap dynamic convolution)
    for (case_name, block_len, hidden, group_size, side) in [
        ("side0_blk6_h320_g32", 6usize, 320usize, 32usize, 0usize),
        ("side1_blk5_h288_g16", 5usize, 288usize, 16usize, 1usize),
    ] {
        if !cfg.stress && side == 1 {
            continue;
        }
        let num_groups = hidden / group_size;
        let x = synth_bf16(block_len * hidden, TestInputSuite::NormalRandom, 3101);
        let base_k = synth_bf16(4 * hidden, TestInputSuite::NormalRandom, 3102);
        let delta = synth_bf16(
            block_len * 4 * num_groups,
            TestInputSuite::NormalRandom,
            3103,
        );
        let ref_y = ref_dflash_conv_apply(&x, &base_k, &delta, block_len, hidden, group_size, side);
        let bufs = vec![
            GuardedBufArg::input_bf16(&x),
            GuardedBufArg::input_bf16(&base_k),
            GuardedBufArg::input_bf16(&delta),
            GuardedBufArg::output_bf16(block_len * hidden),
        ];
        let steps = vec![DispatchStep {
            symbol: "laminar_dflash_conv_apply",
            buf_indices: vec![0, 1, 2, 3],
            scalars: vec![
                ScalarArg::U32(block_len as u32),
                ScalarArg::U32(hidden as u32),
                ScalarArg::U32(group_size as u32),
                ScalarArg::U32(side as u32),
            ],
            grid: [(hidden as u32).div_ceil(256), block_len as u32, 1],
            block: [256, 1, 1],
        }];
        let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
        results.push(evaluate_output_contract(
            "laminar_dflash_conv_apply",
            case_name,
            VerifyInputSuite::PartialTileAndRingWrap,
            &backend,
            OutputElemFormat::Bf16,
            &bf16_vec_to_f64(&ref_y),
            &out.run1[3],
            &out.run2[3],
            out.guard_corrupted,
            &VerifyContract {
                max_abs_err: 0.04,
                max_rel_l2_err: 1.5e-2,
                guard_canary_bytes: guard,
                ..VerifyContract::default()
            },
        ));
    }

    // 32. laminar_dflash_attn_bf16 (hybrid SWA ring context + bidirectional block GQA)
    {
        let ctx_len = 70usize; // wraps past kv_cap=64!
        let blk_len = 4usize;
        let n_q = 8usize;
        let n_kv = 2usize;
        let head_dim = 128usize;
        let window = 48usize;
        let kv_cap = 64usize;
        let scale = 1.0_f32 / (head_dim as f32).sqrt();

        let q = synth_bf16(blk_len * n_q * head_dim, TestInputSuite::NormalRandom, 3201);
        let k_blk = synth_bf16(
            blk_len * n_kv * head_dim,
            TestInputSuite::NormalRandom,
            3202,
        );
        let v_blk = synth_bf16(
            blk_len * n_kv * head_dim,
            TestInputSuite::NormalRandom,
            3203,
        );
        let kv_k = synth_bf16(kv_cap * n_kv * head_dim, TestInputSuite::NormalRandom, 3204);
        let kv_v = synth_bf16(kv_cap * n_kv * head_dim, TestInputSuite::NormalRandom, 3205);

        let ref_y = ref_dflash_attn_bf16(
            &q,
            &k_blk,
            &v_blk,
            &kv_k,
            &kv_v,
            ctx_len,
            blk_len,
            n_q,
            n_kv,
            head_dim,
            f64::from(scale),
            window,
            kv_cap,
        );

        let bufs = vec![
            GuardedBufArg::input_bf16(&q),
            GuardedBufArg::input_bf16(&k_blk),
            GuardedBufArg::input_bf16(&v_blk),
            GuardedBufArg::input_bf16(&kv_k),
            GuardedBufArg::input_bf16(&kv_v),
            GuardedBufArg::output_bf16(blk_len * n_q * head_dim),
        ];
        let (grid, block) = match kind {
            ActiveBackendKind::Metal4 | ActiveBackendKind::Metal31 => {
                ([n_q as u32, blk_len as u32, 1], [32, 1, 1])
            }
            ActiveBackendKind::Cuda => ([n_kv as u32, blk_len as u32, 1], [128, 1, 1]),
            ActiveBackendKind::Vulkan | ActiveBackendKind::Cpu => {
                ([n_q as u32, blk_len as u32, 1], [128, 1, 1])
            }
        };
        let steps = vec![DispatchStep {
            symbol: "laminar_dflash_attn_bf16",
            buf_indices: vec![0, 1, 2, 3, 4, 5],
            scalars: vec![
                ScalarArg::U32(ctx_len as u32),
                ScalarArg::U32(blk_len as u32),
                ScalarArg::U32(n_q as u32),
                ScalarArg::U32(n_kv as u32),
                ScalarArg::U32(head_dim as u32),
                ScalarArg::F32(scale),
                ScalarArg::U32(window as u32),
                ScalarArg::U32(kv_cap as u32),
            ],
            grid,
            block,
        }];
        let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
        results.push(evaluate_output_contract(
            "laminar_dflash_attn_bf16",
            "ctx_swa_ring_plus_bidir_blk4",
            VerifyInputSuite::PartialTileAndRingWrap,
            &backend,
            OutputElemFormat::Bf16,
            &bf16_vec_to_f64(&ref_y),
            &out.run1[5],
            &out.run2[5],
            out.guard_corrupted,
            &VerifyContract {
                max_abs_err: 0.05,
                max_rel_l2_err: 1.5e-2,
                guard_canary_bytes: guard,
                ..VerifyContract::default()
            },
        ));
    }

    // 33. laminar_dflash_topk_vocab (non-power-of-two vocab=1031 + exact tie breaking)
    {
        let n_rows = 3usize;
        let vocab = 1031usize;
        let k_top = 8usize;
        let mut logits = vec![0.0_f32; n_rows * vocab];
        for r in 0..n_rows {
            for v in 0..vocab {
                logits[r * vocab + v] =
                    (((r * 137 + v * 19) % 997) as f32 - 500.0) * 0.01 + (v as f32) * 1e-5;
            }
        }
        // Plant exact tie in row 1 at indices 77 and 805 -> lower index 77 comes first!
        logits[vocab + 77] = 42.5;
        logits[vocab + 805] = 42.5;
        // Plant top value in row 2 at the very last tail index (1030).
        logits[2 * vocab + 1030] = 55.25;

        let ref_tk = ref_dflash_topk_vocab(&logits, n_rows, vocab, k_top);
        let bufs = vec![
            GuardedBufArg::input_f32(&logits),
            GuardedBufArg::output_u32(n_rows * k_top),
            GuardedBufArg::output_f32(n_rows * k_top),
        ];
        let steps = vec![DispatchStep {
            symbol: "laminar_dflash_topk_vocab",
            buf_indices: vec![0, 1, 2],
            scalars: vec![
                ScalarArg::U32(n_rows as u32),
                ScalarArg::U32(vocab as u32),
                ScalarArg::U32(k_top as u32),
            ],
            grid: [n_rows as u32, 1, 1],
            block: [256, 1, 1],
        }];
        let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
        let id_ref: Vec<f64> = ref_tk.top_ids.iter().copied().map(f64::from).collect();
        let val_ref: Vec<f64> = ref_tk.top_vals.iter().copied().map(f64::from).collect();
        let id_res = evaluate_output_contract(
            "laminar_dflash_topk_vocab",
            "rows3_vocab1031_k8_tiebreak",
            VerifyInputSuite::PartialTileAndRingWrap,
            &backend,
            OutputElemFormat::U32,
            &id_ref,
            &out.run1[1],
            &out.run2[1],
            out.guard_corrupted,
            &VerifyContract {
                max_abs_err: 0.0,
                max_rel_l2_err: 0.0,
                guard_canary_bytes: guard,
                ..VerifyContract::default()
            },
        );
        let val_res = evaluate_output_contract(
            "laminar_dflash_topk_vocab",
            "rows3_vocab1031_k8_tiebreak",
            VerifyInputSuite::PartialTileAndRingWrap,
            &backend,
            OutputElemFormat::F32,
            &val_ref,
            &out.run1[2],
            &out.run2[2],
            out.guard_corrupted,
            &VerifyContract {
                max_abs_err: 1e-6,
                max_rel_l2_err: 1e-6,
                guard_canary_bytes: guard,
                ..VerifyContract::default()
            },
        );
        results.push(if id_res.passed { val_res } else { id_res });
    }

    // 34. laminar_dflash_selector_score (bilinear candidate transition lattice scoring)
    {
        let n_slots = 4usize;
        let top_k = 8usize;
        let rank = 128usize;
        let vocab_cb = 64usize;
        let anchor_tok = 5u32;
        let cand_ids: Vec<u32> = (0..n_slots * top_k)
            .map(|i| ((i * 7 + 3) % vocab_cb) as u32)
            .collect();
        let unary_logits: Vec<f32> = (0..n_slots * top_k)
            .map(|i| ((i as f32) * 0.37).sin() * 2.5)
            .collect();
        let h_proj = synth_bf16(n_slots * rank, TestInputSuite::NormalRandom, 3401);
        let pred_cb = synth_bf16(vocab_cb * rank, TestInputSuite::NormalRandom, 3402);
        let succ_cb = synth_bf16(vocab_cb * rank, TestInputSuite::NormalRandom, 3403);

        let ref_scores = ref_dflash_selector_score(
            &cand_ids,
            &unary_logits,
            &h_proj,
            &pred_cb,
            &succ_cb,
            anchor_tok,
            n_slots,
            top_k,
            rank,
        );
        let ref_f64: Vec<f64> = ref_scores.iter().copied().map(f64::from).collect();
        let bufs = vec![
            GuardedBufArg::input_u32(&cand_ids),
            GuardedBufArg::input_f32(&unary_logits),
            GuardedBufArg::input_bf16(&h_proj),
            GuardedBufArg::input_bf16(&pred_cb),
            GuardedBufArg::input_bf16(&succ_cb),
            GuardedBufArg::output_f32(n_slots * top_k * top_k),
        ];
        let steps = vec![DispatchStep {
            symbol: "laminar_dflash_selector_score",
            buf_indices: vec![0, 1, 2, 3, 4, 5],
            scalars: vec![
                ScalarArg::U32(anchor_tok),
                ScalarArg::U32(n_slots as u32),
                ScalarArg::U32(top_k as u32),
                ScalarArg::U32(rank as u32),
            ],
            grid: [top_k as u32, n_slots as u32, 1],
            block: [256, 1, 1],
        }];
        let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
        results.push(evaluate_output_contract(
            "laminar_dflash_selector_score",
            "slots4_k8_rank128",
            VerifyInputSuite::NormalRandom,
            &backend,
            OutputElemFormat::F32,
            &ref_f64,
            &out.run1[5],
            &out.run2[5],
            out.guard_corrupted,
            &VerifyContract {
                max_abs_err: 1e-3,
                max_rel_l2_err: 1e-3,
                guard_canary_bytes: guard,
                ..VerifyContract::default()
            },
        ));
    }

    // 35. laminar_dflash_pack_taps (5-tap hidden packer, non-mult-of-256 hidden=300)
    {
        let n_toks = 4usize;
        let hidden = 300usize;
        let t0 = synth_bf16(n_toks * hidden, TestInputSuite::NormalRandom, 3501);
        let t1 = synth_bf16(n_toks * hidden, TestInputSuite::NormalRandom, 3502);
        let t2 = synth_bf16(n_toks * hidden, TestInputSuite::NormalRandom, 3503);
        let t3 = synth_bf16(n_toks * hidden, TestInputSuite::NormalRandom, 3504);
        let t4 = synth_bf16(n_toks * hidden, TestInputSuite::NormalRandom, 3505);
        let ref_packed = ref_dflash_pack_taps(&[&t0, &t1, &t2, &t3, &t4], n_toks, hidden);

        let bufs = vec![
            GuardedBufArg::input_bf16(&t0),
            GuardedBufArg::input_bf16(&t1),
            GuardedBufArg::input_bf16(&t2),
            GuardedBufArg::input_bf16(&t3),
            GuardedBufArg::input_bf16(&t4),
            GuardedBufArg::output_bf16(n_toks * 5 * hidden),
        ];
        let steps = vec![DispatchStep {
            symbol: "laminar_dflash_pack_taps",
            buf_indices: vec![0, 1, 2, 3, 4, 5],
            scalars: vec![ScalarArg::U32(n_toks as u32), ScalarArg::U32(hidden as u32)],
            grid: [(hidden as u32).div_ceil(256), n_toks as u32, 1],
            block: [256, 1, 1],
        }];
        let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
        results.push(evaluate_output_contract(
            "laminar_dflash_pack_taps",
            "taps5_toks4_h300",
            VerifyInputSuite::PartialTileAndRingWrap,
            &backend,
            OutputElemFormat::Bf16,
            &bf16_vec_to_f64(&ref_packed),
            &out.run1[5],
            &out.run2[5],
            out.guard_corrupted,
            &VerifyContract {
                max_abs_err: 0.0,
                max_rel_l2_err: 0.0,
                guard_canary_bytes: guard,
                ..VerifyContract::default()
            },
        ));
    }

    // 36. laminar_sample_topkp_dflash_f32 (greedy + top-k/top-p/min-p + temp-only full-vocab coupled verify & bonus)
    for (case_name, vocab, temp, top_k, top_p, min_p, suite_tag) in [
        (
            "greedy_temp0_blk5",
            320usize,
            0.0_f32,
            0u32,
            1.0_f32,
            0.0_f32,
            VerifyInputSuite::NormalRandom,
        ),
        (
            "topk16_topp09_minp005",
            320usize,
            0.8_f32,
            16u32,
            0.9_f32,
            0.05_f32,
            VerifyInputSuite::ScaleRescaleStress,
        ),
        (
            "temp_only_full_vocab_minp",
            320usize,
            0.85_f32,
            0u32,
            1.0_f32,
            0.08_f32,
            VerifyInputSuite::PartialTileAndRingWrap,
        ),
    ] {
        if !cfg.stress && suite_tag != VerifyInputSuite::NormalRandom {
            continue;
        }
        let n_slots = 4usize;
        let blk_size = n_slots + 1;
        let k_cand = 4usize;
        // Construct well-separated peaked logits so GPU f32 exp and CPU f64 exp agree identically.
        let mut logits = vec![-8.0_f32; blk_size * vocab];
        for e in 0..blk_size {
            let base = e * vocab;
            let p0 = (13 + e * 37) % vocab;
            let p1 = (57 + e * 41) % vocab;
            let p2 = (113 + e * 29) % vocab;
            let p3 = (211 + e * 17) % vocab;
            logits[base + p0] = 6.0;
            logits[base + p1] = 4.6;
            logits[base + p2] = 3.2;
            logits[base + p3] = 1.5;
        }
        let mut cand_ids = vec![0u32; n_slots * k_cand];
        let mut draft_toks = vec![0u32; n_slots];
        let mut q_rows = vec![0.0_f32; n_slots * k_cand];
        for e in 0..n_slots {
            let p0 = ((13 + e * 37) % vocab) as u32;
            let p1 = ((57 + e * 41) % vocab) as u32;
            let p2 = ((113 + e * 29) % vocab) as u32;
            let p3 = ((211 + e * 17) % vocab) as u32;
            cand_ids[e * k_cand] = p0;
            cand_ids[e * k_cand + 1] = p1;
            cand_ids[e * k_cand + 2] = p2;
            cand_ids[e * k_cand + 3] = p3;
            // Alternate draft choices between top-0 (high accept) and top-2 (reject + residual sample).
            draft_toks[e] = if e.is_multiple_of(2) { p0 } else { p2 };
            q_rows[e * k_cand] = 0.45;
            q_rows[e * k_cand + 1] = 0.25;
            q_rows[e * k_cand + 2] = 0.20;
            q_rows[e * k_cand + 3] = 0.10;
        }
        // Choose rng_u cleanly away from CDF boundaries.
        let rng_u = vec![
            0.25_f32, 0.35, 0.90, 0.42, 0.30, 0.61, 0.85, 0.22, 0.50, 0.17,
        ];

        let ref_s = ref_sample_topkp_dflash_f32(
            &logits,
            &cand_ids,
            &draft_toks,
            &q_rows,
            &rng_u,
            blk_size,
            n_slots,
            vocab,
            k_cand,
            f64::from(temp),
            top_k as usize,
            f64::from(top_p),
            f64::from(min_p),
        );
        let mut expected_all: Vec<f64> = Vec::with_capacity(2 * n_slots + 1);
        expected_all.extend(ref_s.out_accept.iter().copied().map(f64::from));
        expected_all.extend(ref_s.out_corr.iter().copied().map(f64::from));
        expected_all.push(f64::from(ref_s.out_bonus));

        let bufs = vec![
            GuardedBufArg::input_f32(&logits),
            GuardedBufArg::input_u32(&cand_ids),
            GuardedBufArg::input_u32(&draft_toks),
            GuardedBufArg::input_f32(&q_rows),
            GuardedBufArg::input_f32(&rng_u),
            GuardedBufArg::output_u32(n_slots),
            GuardedBufArg::output_u32(n_slots),
            GuardedBufArg::output_u32(1),
        ];
        let steps = vec![DispatchStep {
            symbol: "laminar_sample_topkp_dflash_f32",
            buf_indices: vec![0, 1, 2, 3, 4, 5, 6, 7],
            scalars: vec![
                ScalarArg::U32(blk_size as u32),
                ScalarArg::U32(n_slots as u32),
                ScalarArg::U32(vocab as u32),
                ScalarArg::U32(k_cand as u32),
                ScalarArg::F32(temp),
                ScalarArg::U32(top_k),
                ScalarArg::F32(top_p),
                ScalarArg::F32(min_p),
            ],
            grid: [blk_size as u32, 1, 1],
            block: [256, 1, 1],
        }];
        let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
        let g1 = concat_slices(&[&out.run1[5], &out.run1[6], &out.run1[7]]);
        let g2 = concat_slices(&[&out.run2[5], &out.run2[6], &out.run2[7]]);
        results.push(evaluate_output_contract(
            "laminar_sample_topkp_dflash_f32",
            case_name,
            suite_tag,
            &backend,
            OutputElemFormat::U32,
            &expected_all,
            &g1,
            &g2,
            out.guard_corrupted,
            &VerifyContract {
                max_abs_err: 0.0,
                max_rel_l2_err: 0.0,
                guard_canary_bytes: guard,
                ..VerifyContract::default()
            },
        ));
    }

    Ok(())
}

/// Verifies all 10 generic frontier canonical operators (`layernorm`, `add_bias`,
/// `clipped_swiglu`, `situ`, `moe_router_group_topk`, `attn_res_mix`, `mhc_mix`,
/// `conv1d_short`, `delta_rule_step`, `gqa_attn_sink`) against independent `f64` oracles,
/// `0x7FC0` qNaN guard canaries, and bit-exact determinism.
#[expect(
    clippy::too_many_lines,
    reason = "Verifies all 10 frontier operators across normal and stress/edge configurations."
)]
fn verify_frontier_suite(
    exec: &mut GpuExecutor,
    cfg: &VerifyConfig,
    results: &mut Vec<VerifyCaseResult>,
) -> anyhow::Result<()> {
    let guard = cfg.guard_canary_bytes;
    let backend = exec.label().to_owned();

    // 1. laminar_layernorm_bf16 (with bias + without bias, non-multiple dim)
    for (case_name, rows, dim, has_bias, suite_tag) in [
        (
            "r4_d130_bias",
            4usize,
            130usize,
            true,
            VerifyInputSuite::NormalRandom,
        ),
        (
            "r3_d257_nobias",
            3usize,
            257usize,
            false,
            VerifyInputSuite::PartialTileAndRingWrap,
        ),
    ] {
        if !cfg.stress && suite_tag != VerifyInputSuite::NormalRandom {
            continue;
        }
        let eps = 1e-5_f32;
        let x = synth_bf16(rows * dim, TestInputSuite::NormalRandom, 5101 + dim as u64);
        let gamma = synth_bf16(dim, TestInputSuite::NormalRandom, 5102 + dim as u64);
        let beta = if has_bias {
            synth_bf16(dim, TestInputSuite::NormalRandom, 5103 + dim as u64)
        } else {
            vec![0u16; 1]
        };
        let expected_u16 = ref_layernorm_bf16(
            &x,
            &gamma,
            if has_bias { Some(&beta) } else { None },
            rows,
            dim,
            f64::from(eps),
        );
        let expected: Vec<f64> = expected_u16.iter().copied().map(bf16_to_f64).collect();
        let bufs = vec![
            GuardedBufArg::input_bf16(&x),
            GuardedBufArg::input_bf16(&gamma),
            GuardedBufArg::input_bf16(&beta),
            GuardedBufArg::output_bf16(rows * dim),
        ];
        let steps = vec![DispatchStep {
            symbol: "laminar_layernorm_bf16",
            buf_indices: vec![0, 1, 2, 3],
            scalars: vec![
                ScalarArg::F32(eps),
                ScalarArg::U32(dim as u32),
                ScalarArg::U32(rows as u32),
                ScalarArg::U32(u32::from(has_bias)),
            ],
            grid: [rows as u32, 1, 1],
            block: [256, 1, 1],
        }];
        let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
        results.push(evaluate_output_contract(
            "laminar_layernorm_bf16",
            case_name,
            suite_tag,
            &backend,
            OutputElemFormat::Bf16,
            &expected,
            &out.run1[3],
            &out.run2[3],
            out.guard_corrupted,
            &VerifyContract {
                max_abs_err: 0.04,
                max_rel_l2_err: 1.5e-2,
                guard_canary_bytes: guard,
                ..VerifyContract::default()
            },
        ));
    }

    // 2. laminar_add_bias_bf16
    {
        let (rows, dim) = (5usize, 131usize);
        let x = synth_bf16(rows * dim, TestInputSuite::NormalRandom, 5201);
        let bias = synth_bf16(dim, TestInputSuite::NormalRandom, 5202);
        let expected_u16 = ref_add_bias_bf16(&x, &bias, rows, dim);
        let expected: Vec<f64> = expected_u16.iter().copied().map(bf16_to_f64).collect();
        let bufs = vec![
            GuardedBufArg::input_bf16(&x),
            GuardedBufArg::input_bf16(&bias),
            GuardedBufArg::output_bf16(rows * dim),
        ];
        let steps = vec![DispatchStep {
            symbol: "laminar_add_bias_bf16",
            buf_indices: vec![0, 1, 2],
            scalars: vec![ScalarArg::U32(dim as u32), ScalarArg::U32(rows as u32)],
            grid: [rows as u32, 1, 1],
            block: [256, 1, 1],
        }];
        let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
        results.push(evaluate_output_contract(
            "laminar_add_bias_bf16",
            "r5_d131",
            VerifyInputSuite::NormalRandom,
            &backend,
            OutputElemFormat::Bf16,
            &expected,
            &out.run1[2],
            &out.run2[2],
            out.guard_corrupted,
            &VerifyContract {
                max_abs_err: 0.02,
                max_rel_l2_err: 1e-2,
                guard_canary_bytes: guard,
                ..VerifyContract::default()
            },
        ));
    }

    // 3. laminar_clipped_swiglu_bf16 (GPT-OSS alpha=1.702, limit=7.0, up_offset=1.0 + unclamped)
    for (case_name, n_elems, alpha, limit, up_offset, suite_tag) in [
        (
            "gpt_oss_clamp7_alpha1702_off1",
            517usize,
            1.702_f32,
            7.0_f32,
            1.0_f32,
            VerifyInputSuite::NormalRandom,
        ),
        (
            "standard_unclamped_n259",
            259usize,
            1.0_f32,
            1e6_f32,
            0.0_f32,
            VerifyInputSuite::PartialTileAndRingWrap,
        ),
    ] {
        if !cfg.stress && suite_tag != VerifyInputSuite::NormalRandom {
            continue;
        }
        // Span [-12, +12] to thoroughly exercise both clamp saturation and interior values.
        let gate: Vec<u16> = (0..n_elems)
            .map(|i| f64_to_bf16(((i as f64) * 0.37).sin() * 12.0))
            .collect();
        let up: Vec<u16> = (0..n_elems)
            .map(|i| f64_to_bf16(((i as f64) * 0.29 + 0.5).cos() * 11.0))
            .collect();
        let expected_u16 = ref_clipped_swiglu_bf16(
            &gate,
            &up,
            f64::from(alpha),
            f64::from(limit),
            f64::from(up_offset),
        );
        let expected: Vec<f64> = expected_u16.iter().copied().map(bf16_to_f64).collect();
        let bufs = vec![
            GuardedBufArg::input_bf16(&gate),
            GuardedBufArg::input_bf16(&up),
            GuardedBufArg::output_bf16(n_elems),
        ];
        let steps = vec![DispatchStep {
            symbol: "laminar_clipped_swiglu_bf16",
            buf_indices: vec![0, 1, 2],
            scalars: vec![
                ScalarArg::U32(n_elems as u32),
                ScalarArg::F32(alpha),
                ScalarArg::F32(limit),
                ScalarArg::F32(up_offset),
            ],
            grid: [(n_elems as u32).div_ceil(256), 1, 1],
            block: [256, 1, 1],
        }];
        let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
        results.push(evaluate_output_contract(
            "laminar_clipped_swiglu_bf16",
            case_name,
            suite_tag,
            &backend,
            OutputElemFormat::Bf16,
            &expected,
            &out.run1[2],
            &out.run2[2],
            out.guard_corrupted,
            &VerifyContract {
                max_abs_err: 0.25,
                max_rel_l2_err: 1.5e-2,
                guard_canary_bytes: guard,
                ..VerifyContract::default()
            },
        ));
    }

    // 4. laminar_situ_bf16
    for (case_name, n_elems, beta, linear_beta, suite_tag) in [
        (
            "beta15_lin025_n515",
            515usize,
            1.5_f32,
            0.25_f32,
            VerifyInputSuite::NormalRandom,
        ),
        (
            "silu_equiv_n257",
            257usize,
            1.0_f32,
            0.0_f32,
            VerifyInputSuite::PartialTileAndRingWrap,
        ),
    ] {
        if !cfg.stress && suite_tag != VerifyInputSuite::NormalRandom {
            continue;
        }
        let x: Vec<u16> = (0..n_elems)
            .map(|i| f64_to_bf16(((i as f64) * 0.23 - 0.4).sin() * 4.0))
            .collect();
        let expected_u16 = ref_situ_bf16(&x, f64::from(beta), f64::from(linear_beta));
        let expected: Vec<f64> = expected_u16.iter().copied().map(bf16_to_f64).collect();
        let bufs = vec![
            GuardedBufArg::input_bf16(&x),
            GuardedBufArg::output_bf16(n_elems),
        ];
        let steps = vec![DispatchStep {
            symbol: "laminar_situ_bf16",
            buf_indices: vec![0, 1],
            scalars: vec![
                ScalarArg::U32(n_elems as u32),
                ScalarArg::F32(beta),
                ScalarArg::F32(linear_beta),
            ],
            grid: [(n_elems as u32).div_ceil(256), 1, 1],
            block: [256, 1, 1],
        }];
        let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
        results.push(evaluate_output_contract(
            "laminar_situ_bf16",
            case_name,
            suite_tag,
            &backend,
            OutputElemFormat::Bf16,
            &expected,
            &out.run1[1],
            &out.run2[1],
            out.guard_corrupted,
            &VerifyContract {
                max_abs_err: 0.05,
                max_rel_l2_err: 1.5e-2,
                guard_canary_bytes: guard,
                ..VerifyContract::default()
            },
        ));
    }

    // 5. laminar_moe_router_group_topk (softmax flat, sigmoid+bias grouped, sqrtsoftplus+bias grouped)
    for (
        case_name,
        n_tokens,
        num_experts,
        top_k,
        n_group,
        topk_group,
        scoring_mode,
        has_bias,
        renorm,
        scale,
        suite_tag,
    ) in [
        (
            "sigmoid_bias_g8_tkg4_e64_k8",
            3usize,
            64usize,
            8usize,
            8usize,
            4usize,
            1u32,
            true,
            true,
            2.5_f32,
            VerifyInputSuite::NormalRandom,
        ),
        (
            "softmax_flat_g1_e32_k4",
            2usize,
            32usize,
            4usize,
            1usize,
            1usize,
            0u32,
            false,
            true,
            1.0_f32,
            VerifyInputSuite::PartialTileAndRingWrap,
        ),
        (
            "sqrtsoftplus_bias_g4_tkg2_e32_k4",
            2usize,
            32usize,
            4usize,
            4usize,
            2usize,
            2u32,
            true,
            true,
            1.5_f32,
            VerifyInputSuite::ScaleRescaleStress,
        ),
    ] {
        if !cfg.stress && suite_tag != VerifyInputSuite::NormalRandom {
            continue;
        }
        // Choose distinct deterministic logits (avoid exact ties across FP32/FP64) including
        // >20.0 values for sqrtsoftplus overflow-stability stress.
        let logits: Vec<f32> = (0..n_tokens * num_experts)
            .map(|i| {
                let base =
                    ((i as f32) * 1.17 + 0.31).sin() * 4.5 + ((i % num_experts) as f32) * 0.031;
                if scoring_mode == 2 && i % 11 == 0 {
                    24.0 + (i as f32) * 0.07
                } else {
                    base
                }
            })
            .collect();
        let bias: Vec<f32> = if has_bias {
            (0..num_experts)
                .map(|e| ((e as f32) * 0.43 + 0.1).cos() * 0.15)
                .collect()
        } else {
            vec![0.0_f32; 1]
        };
        let (ref_ids, ref_w) = ref_moe_router_group_topk(
            &logits,
            if has_bias { Some(&bias) } else { None },
            n_tokens,
            num_experts,
            top_k,
            n_group,
            topk_group,
            scoring_mode,
            renorm,
            f64::from(scale),
        );
        let bufs = vec![
            GuardedBufArg::input_f32(&logits),
            GuardedBufArg::input_f32(&bias),
            GuardedBufArg::output_u32(n_tokens * top_k),
            GuardedBufArg::output_f32(n_tokens * top_k),
        ];
        let steps = vec![DispatchStep {
            symbol: "laminar_moe_router_group_topk",
            buf_indices: vec![0, 1, 2, 3],
            scalars: vec![
                ScalarArg::U32(n_tokens as u32),
                ScalarArg::U32(num_experts as u32),
                ScalarArg::U32(top_k as u32),
                ScalarArg::U32(n_group as u32),
                ScalarArg::U32(topk_group as u32),
                ScalarArg::U32(scoring_mode),
                ScalarArg::U32(u32::from(has_bias)),
                ScalarArg::U32(u32::from(renorm)),
                ScalarArg::F32(scale),
            ],
            grid: [n_tokens as u32, 1, 1],
            block: [256, 1, 1],
        }];
        let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
        let expected_ids: Vec<f64> = ref_ids.iter().copied().map(f64::from).collect();
        let expected_w: Vec<f64> = ref_w.iter().copied().map(f64::from).collect();
        results.push(evaluate_output_contract(
            "laminar_moe_router_group_topk",
            &format!("{case_name}_ids"),
            suite_tag,
            &backend,
            OutputElemFormat::U32,
            &expected_ids,
            &out.run1[2],
            &out.run2[2],
            out.guard_corrupted,
            &VerifyContract {
                max_abs_err: 0.0,
                max_rel_l2_err: 0.0,
                guard_canary_bytes: guard,
                ..VerifyContract::default()
            },
        ));
        results.push(evaluate_output_contract(
            "laminar_moe_router_group_topk",
            &format!("{case_name}_weights"),
            suite_tag,
            &backend,
            OutputElemFormat::F32,
            &expected_w,
            &out.run1[3],
            &out.run2[3],
            out.guard_corrupted,
            &VerifyContract {
                max_abs_err: 1e-4,
                max_rel_l2_err: 1e-4,
                guard_canary_bytes: guard,
                ..VerifyContract::default()
            },
        ));
    }

    // 6. laminar_attn_res_mix_bf16 (with norm_w + weightless)
    for (case_name, n_tokens, num_states, dim, has_norm_w, suite_tag) in [
        (
            "t3_k6_d130_weighted",
            3usize,
            6usize,
            130usize,
            true,
            VerifyInputSuite::NormalRandom,
        ),
        (
            "t2_k4_d257_weightless",
            2usize,
            4usize,
            257usize,
            false,
            VerifyInputSuite::PartialTileAndRingWrap,
        ),
    ] {
        if !cfg.stress && suite_tag != VerifyInputSuite::NormalRandom {
            continue;
        }
        let eps = 1e-6_f32;
        let states = synth_bf16(
            n_tokens * num_states * dim,
            TestInputSuite::NormalRandom,
            5601 + dim as u64,
        );
        let q = synth_bf16(dim, TestInputSuite::NormalRandom, 5602 + dim as u64);
        let norm_w = if has_norm_w {
            synth_bf16(dim, TestInputSuite::NormalRandom, 5603 + dim as u64)
        } else {
            vec![0u16; 1]
        };
        let expected_u16 = ref_attn_res_mix_bf16(
            &states,
            &q,
            if has_norm_w { Some(&norm_w) } else { None },
            n_tokens,
            num_states,
            dim,
            f64::from(eps),
        );
        let expected: Vec<f64> = expected_u16.iter().copied().map(bf16_to_f64).collect();
        let bufs = vec![
            GuardedBufArg::input_bf16(&states),
            GuardedBufArg::input_bf16(&q),
            GuardedBufArg::input_bf16(&norm_w),
            GuardedBufArg::output_bf16(n_tokens * dim),
        ];
        let steps = vec![DispatchStep {
            symbol: "laminar_attn_res_mix_bf16",
            buf_indices: vec![0, 1, 2, 3],
            scalars: vec![
                ScalarArg::U32(n_tokens as u32),
                ScalarArg::U32(num_states as u32),
                ScalarArg::U32(dim as u32),
                ScalarArg::F32(eps),
                ScalarArg::U32(u32::from(has_norm_w)),
            ],
            grid: [n_tokens as u32, 1, 1],
            block: [256, 1, 1],
        }];
        let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
        results.push(evaluate_output_contract(
            "laminar_attn_res_mix_bf16",
            case_name,
            suite_tag,
            &backend,
            OutputElemFormat::Bf16,
            &expected,
            &out.run1[3],
            &out.run2[3],
            out.guard_corrupted,
            &VerifyContract {
                max_abs_err: 0.04,
                max_rel_l2_err: 1.5e-2,
                guard_canary_bytes: guard,
                ..VerifyContract::default()
            },
        ));
    }

    // 7. laminar_mhc_mix_bf16 (S=4 doubly-stochastic mixing + branch injection)
    {
        let (n_tokens, num_streams, dim) = (3usize, 4usize, 130usize);
        let streams_in = synth_bf16(
            n_tokens * num_streams * dim,
            TestInputSuite::NormalRandom,
            5701,
        );
        let branch = synth_bf16(n_tokens * dim, TestInputSuite::NormalRandom, 5702);
        // Doubly-stochastic 4x4 mixing matrix (rows and columns each sum to 1.0).
        let h_res: Vec<f32> = vec![
            0.55, 0.20, 0.15, 0.10, 0.15, 0.55, 0.10, 0.20, 0.20, 0.10, 0.55, 0.15, 0.10, 0.15,
            0.20, 0.55,
        ];
        let h_post: Vec<f32> = vec![0.40, 0.25, 0.20, 0.15];
        let expected_u16 = ref_mhc_mix_bf16(
            &streams_in,
            &branch,
            &h_res,
            &h_post,
            n_tokens,
            num_streams,
            dim,
        );
        let expected: Vec<f64> = expected_u16.iter().copied().map(bf16_to_f64).collect();
        let bufs = vec![
            GuardedBufArg::input_bf16(&streams_in),
            GuardedBufArg::input_bf16(&branch),
            GuardedBufArg::input_f32(&h_res),
            GuardedBufArg::input_f32(&h_post),
            GuardedBufArg::output_bf16(n_tokens * num_streams * dim),
        ];
        let steps = vec![DispatchStep {
            symbol: "laminar_mhc_mix_bf16",
            buf_indices: vec![0, 1, 2, 3, 4],
            scalars: vec![
                ScalarArg::U32(n_tokens as u32),
                ScalarArg::U32(num_streams as u32),
                ScalarArg::U32(dim as u32),
            ],
            grid: [n_tokens as u32, num_streams as u32, 1],
            block: [256, 1, 1],
        }];
        let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
        results.push(evaluate_output_contract(
            "laminar_mhc_mix_bf16",
            "t3_s4_d130",
            VerifyInputSuite::NormalRandom,
            &backend,
            OutputElemFormat::Bf16,
            &expected,
            &out.run1[4],
            &out.run2[4],
            out.guard_corrupted,
            &VerifyContract {
                max_abs_err: 0.03,
                max_rel_l2_err: 1.5e-2,
                guard_canary_bytes: guard,
                ..VerifyContract::default()
            },
        ));
    }

    // 8. laminar_conv1d_short_bf16 (k=4 with bias+silu, and k=3 without bias/silu)
    for (case_name, n_tokens, channels, k_size, has_bias, apply_silu, suite_tag) in [
        (
            "k4_bias_silu_t4_c260",
            4usize,
            260usize,
            4usize,
            true,
            true,
            VerifyInputSuite::NormalRandom,
        ),
        (
            "k3_nobias_linear_t3_c131",
            3usize,
            131usize,
            3usize,
            false,
            false,
            VerifyInputSuite::PartialTileAndRingWrap,
        ),
    ] {
        if !cfg.stress && suite_tag != VerifyInputSuite::NormalRandom {
            continue;
        }
        let state_len = k_size - 1;
        let x = synth_bf16(
            n_tokens * channels,
            TestInputSuite::NormalRandom,
            5801 + channels as u64,
        );
        let conv_w: Vec<f32> = (0..channels * k_size)
            .map(|i| ((i as f32) * 0.17 + 0.1).sin() * 0.45)
            .collect();
        let conv_b: Vec<f32> = if has_bias {
            (0..channels)
                .map(|i| ((i as f32) * 0.09).cos() * 0.2)
                .collect()
        } else {
            vec![0.0_f32; 1]
        };
        let conv_state_init: Vec<f32> = (0..channels * state_len)
            .map(|i| ((i as f32) * 0.21).sin() * 0.35)
            .collect();
        let mut ref_state = conv_state_init.clone();
        let expected_y_u16 = ref_conv1d_short_bf16(
            &x,
            &conv_w,
            if has_bias { Some(&conv_b) } else { None },
            &mut ref_state,
            n_tokens,
            channels,
            k_size,
            apply_silu,
        );
        let expected_y: Vec<f64> = expected_y_u16.iter().copied().map(bf16_to_f64).collect();
        let expected_st: Vec<f64> = ref_state.iter().copied().map(f64::from).collect();

        let bufs = vec![
            GuardedBufArg::input_bf16(&x),
            GuardedBufArg::input_f32(&conv_w),
            GuardedBufArg::input_f32(&conv_b),
            GuardedBufArg::inout_f32(&conv_state_init),
            GuardedBufArg::output_bf16(n_tokens * channels),
        ];
        let steps = vec![DispatchStep {
            symbol: "laminar_conv1d_short_bf16",
            buf_indices: vec![0, 1, 2, 3, 4],
            scalars: vec![
                ScalarArg::U32(n_tokens as u32),
                ScalarArg::U32(channels as u32),
                ScalarArg::U32(k_size as u32),
                ScalarArg::U32(u32::from(has_bias)),
                ScalarArg::U32(u32::from(apply_silu)),
            ],
            grid: [(channels as u32).div_ceil(256), 1, 1],
            block: [256, 1, 1],
        }];
        let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
        results.push(evaluate_output_contract(
            "laminar_conv1d_short_bf16",
            &format!("{case_name}_y"),
            suite_tag,
            &backend,
            OutputElemFormat::Bf16,
            &expected_y,
            &out.run1[4],
            &out.run2[4],
            out.guard_corrupted,
            &VerifyContract {
                max_abs_err: 0.03,
                max_rel_l2_err: 1.5e-2,
                guard_canary_bytes: guard,
                ..VerifyContract::default()
            },
        ));
        results.push(evaluate_output_contract(
            "laminar_conv1d_short_bf16",
            &format!("{case_name}_state"),
            suite_tag,
            &backend,
            OutputElemFormat::F32,
            &expected_st,
            &out.run1[3],
            &out.run2[3],
            out.guard_corrupted,
            &VerifyContract {
                max_abs_err: 1e-5,
                max_rel_l2_err: 1e-5,
                guard_canary_bytes: guard,
                ..VerifyContract::default()
            },
        ));
    }

    // 9. laminar_delta_rule_step_bf16 (scalar per-head decay GDN + per-key vector decay KDA)
    for (case_name, n_tokens, n_heads, k_dim, v_dim, vector_decay, suite_tag) in [
        (
            "gdn_scalar_decay_t3_h4_k32_v64",
            3usize,
            4usize,
            32usize,
            64usize,
            false,
            VerifyInputSuite::NormalRandom,
        ),
        (
            "kda_vector_decay_t2_h3_k48_v65",
            2usize,
            3usize,
            48usize,
            65usize,
            true,
            VerifyInputSuite::PartialTileAndRingWrap,
        ),
    ] {
        if !cfg.stress && suite_tag != VerifyInputSuite::NormalRandom {
            continue;
        }
        let q: Vec<u16> = (0..n_tokens * n_heads * k_dim)
            .map(|i| f64_to_bf16(((i as f64) * 0.13).sin() * 0.25))
            .collect();
        let k: Vec<u16> = (0..n_tokens * n_heads * k_dim)
            .map(|i| f64_to_bf16(((i as f64) * 0.19 + 0.3).cos() * 0.2))
            .collect();
        let v: Vec<u16> = (0..n_tokens * n_heads * v_dim)
            .map(|i| f64_to_bf16(((i as f64) * 0.11 - 0.2).sin() * 0.5))
            .collect();
        let decay_len = if vector_decay {
            n_tokens * n_heads * k_dim
        } else {
            n_tokens * n_heads
        };
        let decay: Vec<f32> = (0..decay_len)
            .map(|i| 0.75 + 0.20 * ((i as f32) * 0.27).sin().abs())
            .collect();
        let beta: Vec<f32> = (0..n_tokens * n_heads)
            .map(|i| 0.25 + 0.5 * ((i as f32) * 0.31).cos().abs())
            .collect();
        let state_init: Vec<f32> = (0..n_heads * k_dim * v_dim)
            .map(|i| ((i as f32) * 0.07).sin() * 0.15)
            .collect();
        let mut ref_state = state_init.clone();
        let expected_y_u16 = ref_delta_rule_step_bf16(
            &q,
            &k,
            &v,
            &decay,
            &beta,
            &mut ref_state,
            n_tokens,
            n_heads,
            k_dim,
            v_dim,
            vector_decay,
        );
        let expected_y: Vec<f64> = expected_y_u16.iter().copied().map(bf16_to_f64).collect();
        let expected_st: Vec<f64> = ref_state.iter().copied().map(f64::from).collect();

        let bufs = vec![
            GuardedBufArg::input_bf16(&q),
            GuardedBufArg::input_bf16(&k),
            GuardedBufArg::input_bf16(&v),
            GuardedBufArg::input_f32(&decay),
            GuardedBufArg::input_f32(&beta),
            GuardedBufArg::inout_f32(&state_init),
            GuardedBufArg::output_bf16(n_tokens * n_heads * v_dim),
        ];
        let steps = vec![DispatchStep {
            symbol: "laminar_delta_rule_step_bf16",
            buf_indices: vec![0, 1, 2, 3, 4, 5, 6],
            scalars: vec![
                ScalarArg::U32(n_tokens as u32),
                ScalarArg::U32(n_heads as u32),
                ScalarArg::U32(k_dim as u32),
                ScalarArg::U32(v_dim as u32),
                ScalarArg::U32(u32::from(vector_decay)),
            ],
            grid: [n_heads as u32, 1, 1],
            block: [256, 1, 1],
        }];
        let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
        results.push(evaluate_output_contract(
            "laminar_delta_rule_step_bf16",
            &format!("{case_name}_y"),
            suite_tag,
            &backend,
            OutputElemFormat::Bf16,
            &expected_y,
            &out.run1[6],
            &out.run2[6],
            out.guard_corrupted,
            &VerifyContract {
                max_abs_err: 0.03,
                max_rel_l2_err: 1.5e-2,
                guard_canary_bytes: guard,
                ..VerifyContract::default()
            },
        ));
        results.push(evaluate_output_contract(
            "laminar_delta_rule_step_bf16",
            &format!("{case_name}_state"),
            suite_tag,
            &backend,
            OutputElemFormat::F32,
            &expected_st,
            &out.run1[5],
            &out.run2[5],
            out.guard_corrupted,
            &VerifyContract {
                max_abs_err: 1e-4,
                max_rel_l2_err: 1e-4,
                guard_canary_bytes: guard,
                ..VerifyContract::default()
            },
        ));
    }

    // 10. laminar_gqa_attn_sink_bf16 (full causal + sink, and SWA ring-wrap + softcap + sink)
    for (
        case_name,
        pos0,
        n_toks,
        n_q_heads,
        n_kv_heads,
        head_dim,
        kv_cap,
        window,
        is_ring,
        softcap,
        suite_tag,
    ) in [
        (
            "causal_sink_q8_kv2_d64_p15",
            15usize,
            2usize,
            8usize,
            2usize,
            64usize,
            32usize,
            0usize,
            false,
            0.0_f32,
            VerifyInputSuite::NormalRandom,
        ),
        (
            "swa_ring_softcap_sink_q8_kv2_d128_p40",
            40usize,
            3usize,
            8usize,
            2usize,
            128usize,
            32usize,
            16usize,
            true,
            30.0_f32,
            VerifyInputSuite::PartialTileAndRingWrap,
        ),
    ] {
        if !cfg.stress && suite_tag != VerifyInputSuite::NormalRandom {
            continue;
        }
        let scale = 1.0_f32 / (head_dim as f32).sqrt();
        let q = synth_bf16(
            n_toks * n_q_heads * head_dim,
            TestInputSuite::NormalRandom,
            6001 + head_dim as u64,
        );
        let k_cache = synth_bf16(
            kv_cap * n_kv_heads * head_dim,
            TestInputSuite::NormalRandom,
            6002 + head_dim as u64,
        );
        let v_cache = synth_bf16(
            kv_cap * n_kv_heads * head_dim,
            TestInputSuite::NormalRandom,
            6003 + head_dim as u64,
        );
        let sinks: Vec<f32> = (0..n_q_heads).map(|h| -1.5 + (h as f32) * 0.75).collect();
        let expected_u16 = ref_gqa_attn_sink_bf16(
            &q,
            &k_cache,
            &v_cache,
            &sinks,
            pos0,
            n_toks,
            n_q_heads,
            n_kv_heads,
            head_dim,
            kv_cap,
            window,
            is_ring,
            f64::from(scale),
            f64::from(softcap),
        );
        let expected: Vec<f64> = expected_u16.iter().copied().map(bf16_to_f64).collect();
        let bufs = vec![
            GuardedBufArg::input_bf16(&q),
            GuardedBufArg::input_bf16(&k_cache),
            GuardedBufArg::input_bf16(&v_cache),
            GuardedBufArg::input_f32(&sinks),
            GuardedBufArg::output_bf16(n_toks * n_q_heads * head_dim),
        ];
        let steps = vec![DispatchStep {
            symbol: "laminar_gqa_attn_sink_bf16",
            buf_indices: vec![0, 1, 2, 3, 4],
            scalars: vec![
                ScalarArg::U32(pos0 as u32),
                ScalarArg::U32(n_toks as u32),
                ScalarArg::U32(n_q_heads as u32),
                ScalarArg::U32(n_kv_heads as u32),
                ScalarArg::U32(head_dim as u32),
                ScalarArg::U32(kv_cap as u32),
                ScalarArg::U32(window as u32),
                ScalarArg::U32(u32::from(is_ring)),
                ScalarArg::F32(scale),
                ScalarArg::F32(softcap),
            ],
            grid: [n_q_heads as u32, n_toks as u32, 1],
            block: [128, 1, 1],
        }];
        let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
        results.push(evaluate_output_contract(
            "laminar_gqa_attn_sink_bf16",
            case_name,
            suite_tag,
            &backend,
            OutputElemFormat::Bf16,
            &expected,
            &out.run1[4],
            &out.run2[4],
            out.guard_corrupted,
            &VerifyContract {
                max_abs_err: 0.04,
                max_rel_l2_err: 1.5e-2,
                guard_canary_bytes: guard,
                ..VerifyContract::default()
            },
        ));
    }

    // 11. laminar_mhc_sinkhorn_f32 (S=4, 20 iters, verify pre / post / doubly-stochastic comb)
    {
        let (n_tokens, s, iters, eps) = (3usize, 4usize, 20usize, 1e-6_f32);
        let stride = (2 + s) * s;
        let mixes: Vec<f32> = (0..n_tokens * stride)
            .map(|i| (((i as f32) * 0.37).sin()) * 1.4)
            .collect();
        let scale = vec![0.6_f32, 0.8, 0.5];
        let base: Vec<f32> = (0..stride)
            .map(|i| (((i as f32) * 0.23).cos()) * 0.4)
            .collect();
        let (exp_pre, exp_post, exp_comb) =
            ref_mhc_sinkhorn_f32(&mixes, &scale, &base, n_tokens, s, iters, f64::from(eps));
        let bufs = vec![
            GuardedBufArg::input_f32(&mixes),
            GuardedBufArg::input_f32(&scale),
            GuardedBufArg::input_f32(&base),
            GuardedBufArg::output_f32(n_tokens * s),
            GuardedBufArg::output_f32(n_tokens * s),
            GuardedBufArg::output_f32(n_tokens * s * s),
        ];
        let steps = vec![DispatchStep {
            symbol: "laminar_mhc_sinkhorn_f32",
            buf_indices: vec![0, 1, 2, 3, 4, 5],
            scalars: vec![
                ScalarArg::U32(n_tokens as u32),
                ScalarArg::U32(s as u32),
                ScalarArg::U32(iters as u32),
                ScalarArg::F32(eps),
            ],
            grid: [n_tokens as u32, 1, 1],
            block: [64, 1, 1],
        }];
        let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
        for (tag, buf_idx, exp_slice) in [
            ("sinkhorn_s4_pre", 3usize, &exp_pre),
            ("sinkhorn_s4_post", 4usize, &exp_post),
            ("sinkhorn_s4_comb", 5usize, &exp_comb),
        ] {
            let expected: Vec<f64> = exp_slice.iter().map(|&v| f64::from(v)).collect();
            results.push(evaluate_output_contract(
                "laminar_mhc_sinkhorn_f32",
                tag,
                VerifyInputSuite::NormalRandom,
                &backend,
                OutputElemFormat::F32,
                &expected,
                &out.run1[buf_idx],
                &out.run2[buf_idx],
                out.guard_corrupted,
                &VerifyContract {
                    max_abs_err: 2e-5,
                    max_rel_l2_err: 2e-5,
                    guard_canary_bytes: guard,
                    ..VerifyContract::default()
                },
            ));
        }
    }

    // 12. laminar_mhc_pre_bf16 (non-multiple-of-256 dim=270, S=4)
    {
        let (n_tokens, s, dim) = (3usize, 4usize, 270usize);
        let x = synth_bf16(n_tokens * s * dim, TestInputSuite::NormalRandom, 6101);
        let pre: Vec<f32> = (0..n_tokens * s)
            .map(|i| 0.1 + 0.2 * (((i as f32) * 0.41).sin() + 1.0))
            .collect();
        let expected: Vec<f64> = ref_mhc_pre_bf16(&x, &pre, n_tokens, s, dim)
            .into_iter()
            .map(bf16_to_f64)
            .collect();
        let bufs = vec![
            GuardedBufArg::input_bf16(&x),
            GuardedBufArg::input_f32(&pre),
            GuardedBufArg::output_bf16(n_tokens * dim),
        ];
        let steps = vec![DispatchStep {
            symbol: "laminar_mhc_pre_bf16",
            buf_indices: vec![0, 1, 2],
            scalars: vec![
                ScalarArg::U32(n_tokens as u32),
                ScalarArg::U32(s as u32),
                ScalarArg::U32(dim as u32),
            ],
            grid: [(dim as u32).div_ceil(256), n_tokens as u32, 1],
            block: [256, 1, 1],
        }];
        let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
        results.push(evaluate_output_contract(
            "laminar_mhc_pre_bf16",
            "s4_dim270",
            VerifyInputSuite::PartialTileAndRingWrap,
            &backend,
            OutputElemFormat::Bf16,
            &expected,
            &out.run1[2],
            &out.run2[2],
            out.guard_corrupted,
            &VerifyContract {
                max_abs_err: 0.03,
                max_rel_l2_err: 1e-2,
                guard_canary_bytes: guard,
                ..VerifyContract::default()
            },
        ));
    }

    // 13. laminar_mhc_post_bf16 (asymmetric comb to verify exact column contraction comb[t, j, k])
    {
        let (n_tokens, s, dim) = (3usize, 4usize, 270usize);
        let residual = synth_bf16(n_tokens * s * dim, TestInputSuite::NormalRandom, 6102);
        let branch = synth_bf16(n_tokens * dim, TestInputSuite::NormalRandom, 6103);
        let post: Vec<f32> = (0..n_tokens * s)
            .map(|i| 0.3 + 0.5 * ((i as f32) * 0.29).cos().abs())
            .collect();
        let comb: Vec<f32> = (0..n_tokens * s * s)
            .map(|i| 0.05 + 0.35 * (((i as f32) * 0.73).sin() + 1.0))
            .collect();
        let expected: Vec<f64> =
            ref_mhc_post_bf16(&residual, &branch, &post, &comb, n_tokens, s, dim)
                .into_iter()
                .map(bf16_to_f64)
                .collect();
        let bufs = vec![
            GuardedBufArg::input_bf16(&residual),
            GuardedBufArg::input_bf16(&branch),
            GuardedBufArg::input_f32(&post),
            GuardedBufArg::input_f32(&comb),
            GuardedBufArg::output_bf16(n_tokens * s * dim),
        ];
        let steps = vec![DispatchStep {
            symbol: "laminar_mhc_post_bf16",
            buf_indices: vec![0, 1, 2, 3, 4],
            scalars: vec![
                ScalarArg::U32(n_tokens as u32),
                ScalarArg::U32(s as u32),
                ScalarArg::U32(dim as u32),
            ],
            grid: [(dim as u32).div_ceil(256), s as u32, n_tokens as u32],
            block: [256, 1, 1],
        }];
        let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
        results.push(evaluate_output_contract(
            "laminar_mhc_post_bf16",
            "s4_dim270_col_contract",
            VerifyInputSuite::PartialTileAndRingWrap,
            &backend,
            OutputElemFormat::Bf16,
            &expected,
            &out.run1[4],
            &out.run2[4],
            out.guard_corrupted,
            &VerifyContract {
                max_abs_err: 0.03,
                max_rel_l2_err: 1e-2,
                guard_canary_bytes: guard,
                ..VerifyContract::default()
            },
        ));
    }

    // 14. laminar_gated_stream_inject_bf16 (Engram / multi-stream gated residual injection)
    {
        let (n_tokens, s, dim, eps, clamp_min) = (2usize, 4usize, 270usize, 1e-6_f32, 1e-6_f32);
        let h = synth_bf16(n_tokens * s * dim, TestInputSuite::NormalRandom, 6104);
        let key = synth_bf16(n_tokens * s * dim, TestInputSuite::NormalRandom, 6105);
        let value = synth_bf16(n_tokens * dim, TestInputSuite::NormalRandom, 6106);
        let qk_weight = synth_bf16(s * dim, TestInputSuite::NormalRandom, 6107);
        let expected: Vec<f64> = ref_gated_stream_inject_bf16(
            &h,
            &key,
            &value,
            &qk_weight,
            n_tokens,
            s,
            dim,
            f64::from(eps),
            f64::from(clamp_min),
        )
        .into_iter()
        .map(bf16_to_f64)
        .collect();
        let bufs = vec![
            GuardedBufArg::input_bf16(&h),
            GuardedBufArg::input_bf16(&key),
            GuardedBufArg::input_bf16(&value),
            GuardedBufArg::input_bf16(&qk_weight),
            GuardedBufArg::output_bf16(n_tokens * s * dim),
        ];
        let steps = vec![DispatchStep {
            symbol: "laminar_gated_stream_inject_bf16",
            buf_indices: vec![0, 1, 2, 3, 4],
            scalars: vec![
                ScalarArg::U32(n_tokens as u32),
                ScalarArg::U32(s as u32),
                ScalarArg::U32(dim as u32),
                ScalarArg::F32(eps),
                ScalarArg::F32(clamp_min),
            ],
            grid: [n_tokens as u32, s as u32, 1],
            block: [256, 1, 1],
        }];
        let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
        results.push(evaluate_output_contract(
            "laminar_gated_stream_inject_bf16",
            "s4_dim270",
            VerifyInputSuite::NormalRandom,
            &backend,
            OutputElemFormat::Bf16,
            &expected,
            &out.run1[4],
            &out.run2[4],
            out.guard_corrupted,
            &VerifyContract {
                max_abs_err: 0.03,
                max_rel_l2_err: 1e-2,
                guard_canary_bytes: guard,
                ..VerifyContract::default()
            },
        ));
    }

    // 15. laminar_rope_interleaved_partial_bf16 (forward + conjugate inverse on head_dim=512 tail 64)
    for &(case_name, inverse) in &[
        ("fwd_d512_off448_r64", false),
        ("inv_d512_off448_r64", true),
    ] {
        let (n_tokens, n_heads, head_dim, rope_offset, rope_dim) =
            (2usize, 4usize, 512usize, 448usize, 64usize);
        let max_pos = 16usize;
        let half_rope = rope_dim / 2;
        let x = synth_bf16(
            n_tokens * n_heads * head_dim,
            TestInputSuite::NormalRandom,
            6108 + u64::from(inverse),
        );
        let mut cos_table = vec![0.0_f32; max_pos * half_rope];
        let mut sin_table = vec![0.0_f32; max_pos * half_rope];
        for p in 0..max_pos {
            for i in 0..half_rope {
                let theta = (p as f32) * 10000.0_f32.powf(-(2.0 * (i as f32)) / (rope_dim as f32));
                cos_table[p * half_rope + i] = theta.cos();
                sin_table[p * half_rope + i] = theta.sin();
            }
        }
        let pos_ids = vec![3u32, 11u32];
        let expected: Vec<f64> = ref_rope_interleaved_partial_bf16(
            &x,
            &cos_table,
            &sin_table,
            &pos_ids,
            n_tokens,
            n_heads,
            head_dim,
            rope_offset,
            rope_dim,
            inverse,
        )
        .into_iter()
        .map(bf16_to_f64)
        .collect();
        let bufs = vec![
            GuardedBufArg::inout_bf16(&x),
            GuardedBufArg::input_f32(&cos_table),
            GuardedBufArg::input_f32(&sin_table),
            GuardedBufArg::input_u32(&pos_ids),
        ];
        let steps = vec![DispatchStep {
            symbol: "laminar_rope_interleaved_partial_bf16",
            buf_indices: vec![0, 1, 2, 3],
            scalars: vec![
                ScalarArg::U32(n_tokens as u32),
                ScalarArg::U32(n_heads as u32),
                ScalarArg::U32(head_dim as u32),
                ScalarArg::U32(rope_offset as u32),
                ScalarArg::U32(rope_dim as u32),
                ScalarArg::U32(u32::from(inverse)),
            ],
            grid: [n_heads as u32, n_tokens as u32, 1],
            block: [64, 1, 1],
        }];
        let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
        results.push(evaluate_output_contract(
            "laminar_rope_interleaved_partial_bf16",
            case_name,
            VerifyInputSuite::NormalRandom,
            &backend,
            OutputElemFormat::Bf16,
            &expected,
            &out.run1[0],
            &out.run2[0],
            out.guard_corrupted,
            &VerifyContract {
                max_abs_err: 0.02,
                max_rel_l2_err: 1e-2,
                guard_canary_bytes: guard,
                ..VerifyContract::default()
            },
        ));
    }

    // 16. laminar_sparse_kv_attn_sink_bf16 (head_dim=512 sparse + sink, plus zero-valid-index case)
    for &(case_name, all_invalid) in &[("d512_sparse_sink", false), ("d512_zero_valid_out0", true)]
    {
        let (n_tokens, n_heads, head_dim, kv_len, max_k) =
            (2usize, 4usize, 512usize, 16usize, 8usize);
        let softmax_scale = 1.0_f32 / (head_dim as f32).sqrt();
        let q = synth_bf16(
            n_tokens * n_heads * head_dim,
            TestInputSuite::NormalRandom,
            6110 + u64::from(all_invalid),
        );
        let kv = synth_bf16(
            kv_len * head_dim,
            TestInputSuite::NormalRandom,
            6112 + u64::from(all_invalid),
        );
        let topk_idxs: Vec<i32> = if all_invalid {
            vec![-1i32; n_tokens * max_k]
        } else {
            vec![
                0, 3, -1, 7, 11, -1, 15, 2, // token 0: 6 valid, 2 sentinels
                5, -1, -1, 1, 14, 9, -1, 6, // token 1: 5 valid, 3 sentinels
            ]
        };
        let topk_idxs_u32: Vec<u32> = topk_idxs.iter().map(|&v| v.cast_unsigned()).collect();
        let attn_sink: Vec<f32> = (0..n_heads).map(|h| -1.0 + (h as f32) * 0.8).collect();
        let expected: Vec<f64> = ref_sparse_kv_attn_sink_bf16(
            &q,
            &kv,
            &topk_idxs,
            &attn_sink,
            n_tokens,
            n_heads,
            head_dim,
            kv_len,
            max_k,
            f64::from(softmax_scale),
        )
        .into_iter()
        .map(bf16_to_f64)
        .collect();
        let bufs = vec![
            GuardedBufArg::input_bf16(&q),
            GuardedBufArg::input_bf16(&kv),
            GuardedBufArg::input_u32(&topk_idxs_u32),
            GuardedBufArg::input_f32(&attn_sink),
            GuardedBufArg::output_bf16(n_tokens * n_heads * head_dim),
        ];
        let steps = vec![DispatchStep {
            symbol: "laminar_sparse_kv_attn_sink_bf16",
            buf_indices: vec![0, 1, 2, 3, 4],
            scalars: vec![
                ScalarArg::U32(n_tokens as u32),
                ScalarArg::U32(n_heads as u32),
                ScalarArg::U32(head_dim as u32),
                ScalarArg::U32(kv_len as u32),
                ScalarArg::U32(max_k as u32),
                ScalarArg::F32(softmax_scale),
            ],
            grid: [n_heads as u32, n_tokens as u32, 1],
            block: [128, 1, 1],
        }];
        let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
        results.push(evaluate_output_contract(
            "laminar_sparse_kv_attn_sink_bf16",
            case_name,
            VerifyInputSuite::NormalRandom,
            &backend,
            OutputElemFormat::Bf16,
            &expected,
            &out.run1[4],
            &out.run2[4],
            out.guard_corrupted,
            &VerifyContract {
                max_abs_err: 0.04,
                max_rel_l2_err: 1.5e-2,
                guard_canary_bytes: guard,
                ..VerifyContract::default()
            },
        ));
    }

    // 17. laminar_indexer_score_bf16
    {
        let (n_tokens, n_heads, head_dim, kv_len) = (2usize, 8usize, 128usize, 12usize);
        let q = synth_bf16(
            n_tokens * n_heads * head_dim,
            TestInputSuite::NormalRandom,
            6120,
        );
        let k = synth_bf16(kv_len * head_dim, TestInputSuite::NormalRandom, 6121);
        let weights: Vec<f32> = (0..n_tokens * n_heads)
            .map(|i| 0.25 + 0.5 * ((i as f32) * 0.33).sin().abs())
            .collect();
        let expected: Vec<f64> =
            ref_indexer_score_bf16(&q, &k, &weights, n_tokens, n_heads, head_dim, kv_len)
                .into_iter()
                .map(f64::from)
                .collect();
        let bufs = vec![
            GuardedBufArg::input_bf16(&q),
            GuardedBufArg::input_bf16(&k),
            GuardedBufArg::input_f32(&weights),
            GuardedBufArg::output_f32(n_tokens * kv_len),
        ];
        let steps = vec![DispatchStep {
            symbol: "laminar_indexer_score_bf16",
            buf_indices: vec![0, 1, 2, 3],
            scalars: vec![
                ScalarArg::U32(n_tokens as u32),
                ScalarArg::U32(n_heads as u32),
                ScalarArg::U32(head_dim as u32),
                ScalarArg::U32(kv_len as u32),
            ],
            grid: [kv_len as u32, n_tokens as u32, 1],
            block: [128, 1, 1],
        }];
        let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
        results.push(evaluate_output_contract(
            "laminar_indexer_score_bf16",
            "h8_d128_kv12",
            VerifyInputSuite::NormalRandom,
            &backend,
            OutputElemFormat::F32,
            &expected,
            &out.run1[3],
            &out.run2[3],
            out.guard_corrupted,
            &VerifyContract {
                max_abs_err: 2e-3,
                max_rel_l2_err: 1e-4,
                guard_canary_bytes: guard,
                ..VerifyContract::default()
            },
        ));
    }

    // 18. laminar_gemm_fp8_b32_ue8m0_bf16 (decode M=1, verify M=6, prefill M=3 & M=17, aligned & unaligned K)
    for &(case_name, m, n, k, s_stride) in &[
        ("decode_m1_n37_k96", 1usize, 37usize, 96usize, 3usize),
        ("decode_m1_n37_k256", 1usize, 37usize, 256usize, 8usize),
        ("decode_m1_n37_k1056", 1usize, 37usize, 1056usize, 33usize),
        ("prefill_m3_n65_k70_pad4", 3usize, 65usize, 70usize, 4usize),
        ("verify_m6_n65_k256_pad8", 6usize, 65usize, 256usize, 8usize),
        (
            "verify_m6_n65_k1056_pad34",
            6usize,
            65usize,
            1056usize,
            34usize,
        ),
        (
            "prefill_m17_n65_k160_pad6",
            17usize,
            65usize,
            160usize,
            6usize,
        ),
    ] {
        let x = synth_bf16(m * k, TestInputSuite::NormalRandom, 6130 + m as u64);
        let w: Vec<u8> = (0..n * k)
            .map(|i| {
                let v = (((i as f64) * 0.27).sin()) * 3.0;
                f64_to_fp8_e4m3(v)
            })
            .collect();
        let n_blk_n = n.div_ceil(32);
        let scale: Vec<u8> = (0..n_blk_n * s_stride)
            .map(|i| 124u8 + ((i % 6) as u8)) // 2^-3 .. 2^+2
            .collect();
        let expected: Vec<f64> = ref_gemm_fp8_b32_ue8m0_bf16(&x, &w, &scale, m, n, k, s_stride)
            .into_iter()
            .map(bf16_to_f64)
            .collect();
        let bufs = vec![
            GuardedBufArg::input_bf16(&x),
            GuardedBufArg::input_u8(w),
            GuardedBufArg::input_u8(scale),
            GuardedBufArg::output_bf16(m * n),
        ];
        let steps = vec![DispatchStep {
            symbol: "laminar_gemm_fp8_b32_ue8m0_bf16",
            buf_indices: vec![0, 1, 2, 3],
            scalars: vec![
                ScalarArg::U32(m as u32),
                ScalarArg::U32(n as u32),
                ScalarArg::U32(k as u32),
                ScalarArg::U32(s_stride as u32),
            ],
            grid: [(n as u32).div_ceil(4), (m as u32).div_ceil(8), 1],
            block: [128, 1, 1],
        }];
        let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
        results.push(evaluate_output_contract(
            "laminar_gemm_fp8_b32_ue8m0_bf16",
            case_name,
            VerifyInputSuite::PartialTileAndRingWrap,
            &backend,
            OutputElemFormat::Bf16,
            &expected,
            &out.run1[3],
            &out.run2[3],
            out.guard_corrupted,
            &VerifyContract {
                max_abs_err: 0.08,
                max_rel_l2_err: 1.5e-2,
                guard_canary_bytes: guard,
                ..VerifyContract::default()
            },
        ));
    }

    // 19. laminar_fwht256_bf16_to_f32
    {
        let (rows, k) = (3usize, 512usize);
        let src = synth_bf16(rows * k, TestInputSuite::NormalRandom, 6140);
        let expected: Vec<f64> = ref_fwht256_bf16_to_f32(&src, rows, k)
            .into_iter()
            .map(f64::from)
            .collect();
        let bufs = vec![
            GuardedBufArg::input_bf16(&src),
            GuardedBufArg::output_f32(rows * k),
        ];
        let steps = vec![DispatchStep {
            symbol: "laminar_fwht256_bf16_to_f32",
            buf_indices: vec![0, 1],
            scalars: vec![ScalarArg::U32(rows as u32), ScalarArg::U32(k as u32)],
            grid: [(k / 256) as u32, rows as u32, 1],
            block: [32, 1, 1],
        }];
        let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
        results.push(evaluate_output_contract(
            "laminar_fwht256_bf16_to_f32",
            "rows3_k512",
            VerifyInputSuite::NormalRandom,
            &backend,
            OutputElemFormat::F32,
            &expected,
            &out.run1[1],
            &out.run2[1],
            out.guard_corrupted,
            &VerifyContract {
                max_abs_err: 5e-4,
                max_rel_l2_err: 5e-4,
                guard_canary_bytes: guard,
                ..VerifyContract::default()
            },
        ));
    }

    // 20. laminar_moe_absvq4d256_gate_up_swiglu (1-chunk + 5-chunk partial-CTA unclamped & clamped SwiGLU)
    for &(case_name, hidden_dim, inter_dim, swiglu_limit) in &[
        ("unclamped", 256usize, 12usize, 0.0_f32),
        ("clamped_7", 256usize, 12usize, 7.0_f32),
        ("h1280_n13_clamped", 1280usize, 13usize, 7.0_f32),
    ] {
        let (num_tokens, num_experts, topk, group_shift) = (2usize, 4usize, 2usize, 7usize);
        let row_bytes = (hidden_dim / 256) * 96;
        let row_scales = hidden_dim >> group_shift;
        let x = synth_bf16(num_tokens * hidden_dim, TestInputSuite::NormalRandom, 6150);
        let topk_ids = vec![1u32, 3, 2, 0];
        let cb_u8: Vec<u8> = (0usize..256 * 4)
            .map(|i| ((i.wrapping_mul(37).wrapping_add(13)) % 120) as u8)
            .collect();
        let w_gate_q: Vec<u8> = (0..num_experts * inter_dim * row_bytes)
            .map(|i| (i.wrapping_mul(73).wrapping_add(19) & 0xFF) as u8)
            .collect();
        let w_up_q: Vec<u8> = (0..num_experts * inter_dim * row_bytes)
            .map(|i| (i.wrapping_mul(59).wrapping_add(31) & 0xFF) as u8)
            .collect();
        let w_gate_s_u16: Vec<u16> = (0..num_experts * inter_dim * row_scales)
            .map(|i| f64_to_f16(0.05 + 0.03 * ((i % 7) as f64)))
            .collect();
        let w_up_s_u16: Vec<u16> = (0..num_experts * inter_dim * row_scales)
            .map(|i| f64_to_f16(0.04 + 0.025 * ((i % 9) as f64)))
            .collect();
        let u16_to_bytes =
            |s: &[u16]| -> Vec<u8> { s.iter().flat_map(|v| v.to_le_bytes()).collect() };
        let expected: Vec<f64> = ref_moe_absvq4d256_gate_up_swiglu(
            &x,
            &topk_ids,
            &w_gate_q,
            &w_gate_s_u16,
            &w_up_q,
            &w_up_s_u16,
            &cb_u8,
            num_tokens,
            topk,
            hidden_dim,
            inter_dim,
            group_shift,
            f64::from(swiglu_limit),
        )
        .into_iter()
        .map(bf16_to_f64)
        .collect();
        let bufs = vec![
            GuardedBufArg::input_bf16(&x),
            GuardedBufArg::input_u32(&topk_ids),
            GuardedBufArg::input_u8(w_gate_q),
            GuardedBufArg::input_u8(u16_to_bytes(&w_gate_s_u16)),
            GuardedBufArg::input_u8(w_up_q),
            GuardedBufArg::input_u8(u16_to_bytes(&w_up_s_u16)),
            GuardedBufArg::input_u8(cb_u8),
            GuardedBufArg::output_bf16(num_tokens * topk * inter_dim),
        ];
        let steps = vec![DispatchStep {
            symbol: "laminar_moe_absvq4d256_gate_up_swiglu",
            buf_indices: vec![0, 1, 2, 3, 4, 5, 6, 7],
            scalars: vec![
                ScalarArg::U32(num_tokens as u32),
                ScalarArg::U32(topk as u32),
                ScalarArg::U32(hidden_dim as u32),
                ScalarArg::U32(inter_dim as u32),
                ScalarArg::U32(group_shift as u32),
                ScalarArg::F32(swiglu_limit),
            ],
            grid: [
                (inter_dim as u32).div_ceil(4),
                topk as u32,
                num_tokens as u32,
            ],
            block: [128, 1, 1],
        }];
        let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
        results.push(evaluate_output_contract(
            "laminar_moe_absvq4d256_gate_up_swiglu",
            case_name,
            VerifyInputSuite::NormalRandom,
            &backend,
            OutputElemFormat::Bf16,
            &expected,
            &out.run1[7],
            &out.run2[7],
            out.guard_corrupted,
            &VerifyContract {
                max_abs_err: 0.12,
                max_rel_l2_err: 1.5e-2,
                guard_canary_bytes: guard,
                ..VerifyContract::default()
            },
        ));
    }

    // 21. laminar_moe_absvq4d256_w2_combine (1-chunk + 5-chunk partial-CTA)
    for &(case_name, latent_dim, hidden_dim) in &[
        ("h256_g128", 12usize, 256usize),
        ("h1280_d13", 13usize, 1280usize),
    ] {
        let (num_tokens, num_experts, topk, group_shift) = (2usize, 4usize, 2usize, 7usize);
        let row_bytes = (hidden_dim / 256) * 96;
        let row_scales = hidden_dim >> group_shift;
        let eh = synth_bf16(
            num_tokens * topk * hidden_dim,
            TestInputSuite::NormalRandom,
            6155,
        );
        let topk_ids = vec![2u32, 0, 3, 1];
        let topk_weights = vec![0.6_f32, 0.4, 0.35, 0.65];
        let cb_u8: Vec<u8> = (0usize..256 * 4)
            .map(|i| ((i.wrapping_mul(41).wrapping_add(7)) % 120) as u8)
            .collect();
        let w2_q: Vec<u8> = (0..num_experts * latent_dim * row_bytes)
            .map(|i| (i.wrapping_mul(83).wrapping_add(11) & 0xFF) as u8)
            .collect();
        let w2_s_u16: Vec<u16> = (0..num_experts * latent_dim * row_scales)
            .map(|i| f64_to_f16(0.05 + 0.02 * ((i % 7) as f64)))
            .collect();
        let expected: Vec<f64> = ref_moe_absvq4d256_w2_combine(
            &eh,
            &topk_ids,
            &topk_weights,
            &w2_q,
            &w2_s_u16,
            &cb_u8,
            num_tokens,
            topk,
            latent_dim,
            hidden_dim,
            group_shift,
        )
        .into_iter()
        .map(bf16_to_f64)
        .collect();
        let w2_s_bytes: Vec<u8> = w2_s_u16.iter().flat_map(|v| v.to_le_bytes()).collect();
        let bufs = vec![
            GuardedBufArg::input_bf16(&eh),
            GuardedBufArg::input_u32(&topk_ids),
            GuardedBufArg::input_f32(&topk_weights),
            GuardedBufArg::input_u8(w2_q),
            GuardedBufArg::input_u8(w2_s_bytes),
            GuardedBufArg::input_u8(cb_u8),
            GuardedBufArg::output_bf16(num_tokens * latent_dim),
        ];
        let steps = vec![DispatchStep {
            symbol: "laminar_moe_absvq4d256_w2_combine",
            buf_indices: vec![0, 1, 2, 3, 4, 5, 6],
            scalars: vec![
                ScalarArg::U32(num_tokens as u32),
                ScalarArg::U32(topk as u32),
                ScalarArg::U32(latent_dim as u32),
                ScalarArg::U32(hidden_dim as u32),
                ScalarArg::U32(group_shift as u32),
            ],
            grid: [(latent_dim as u32).div_ceil(4), num_tokens as u32, 1],
            block: [128, 1, 1],
        }];
        let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
        results.push(evaluate_output_contract(
            "laminar_moe_absvq4d256_w2_combine",
            case_name,
            VerifyInputSuite::NormalRandom,
            &backend,
            OutputElemFormat::Bf16,
            &expected,
            &out.run1[6],
            &out.run2[6],
            out.guard_corrupted,
            &VerifyContract {
                max_abs_err: 0.12,
                max_rel_l2_err: 1.5e-2,
                guard_canary_bytes: guard,
                ..VerifyContract::default()
            },
        ));
    }

    // 22. laminar_moe_absvq4096_w2_combine
    {
        let (num_tokens, num_experts, topk, latent_dim, hidden_dim, group_shift) =
            (2usize, 4usize, 2usize, 12usize, 256usize, 7usize);
        let row_bytes = (hidden_dim / 256) * 80;
        let row_scales = hidden_dim >> group_shift;
        let eh = synth_bf16(
            num_tokens * topk * hidden_dim,
            TestInputSuite::NormalRandom,
            6158,
        );
        let topk_ids = vec![3u32, 1, 0, 2];
        let topk_weights = vec![0.55_f32, 0.45, 0.7, 0.3];
        let cb_u8: Vec<u8> = (0usize..4096 * 8)
            .map(|i| ((i.wrapping_mul(29).wrapping_add(17)) % 120) as u8)
            .collect();
        let w2_q: Vec<u8> = (0..num_experts * latent_dim * row_bytes)
            .map(|i| (i.wrapping_mul(97).wrapping_add(23) & 0xFF) as u8)
            .collect();
        let w2_s_u16: Vec<u16> = (0..num_experts * latent_dim * row_scales)
            .map(|i| f64_to_f16(0.05 + 0.02 * ((i % 7) as f64)))
            .collect();
        let expected: Vec<f64> = ref_moe_absvq4096_w2_combine(
            &eh,
            &topk_ids,
            &topk_weights,
            &w2_q,
            &w2_s_u16,
            &cb_u8,
            num_tokens,
            topk,
            latent_dim,
            hidden_dim,
            group_shift,
        )
        .into_iter()
        .map(bf16_to_f64)
        .collect();
        let w2_s_bytes: Vec<u8> = w2_s_u16.iter().flat_map(|v| v.to_le_bytes()).collect();
        let bufs = vec![
            GuardedBufArg::input_bf16(&eh),
            GuardedBufArg::input_u32(&topk_ids),
            GuardedBufArg::input_f32(&topk_weights),
            GuardedBufArg::input_u8(w2_q),
            GuardedBufArg::input_u8(w2_s_bytes),
            GuardedBufArg::input_u8(cb_u8),
            GuardedBufArg::output_bf16(num_tokens * latent_dim),
        ];
        let steps = vec![DispatchStep {
            symbol: "laminar_moe_absvq4096_w2_combine",
            buf_indices: vec![0, 1, 2, 3, 4, 5, 6],
            scalars: vec![
                ScalarArg::U32(num_tokens as u32),
                ScalarArg::U32(topk as u32),
                ScalarArg::U32(latent_dim as u32),
                ScalarArg::U32(hidden_dim as u32),
                ScalarArg::U32(group_shift as u32),
            ],
            grid: [(latent_dim as u32).div_ceil(4), num_tokens as u32, 1],
            block: [128, 1, 1],
        }];
        let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
        results.push(evaluate_output_contract(
            "laminar_moe_absvq4096_w2_combine",
            "h256_g128",
            VerifyInputSuite::NormalRandom,
            &backend,
            OutputElemFormat::Bf16,
            &expected,
            &out.run1[6],
            &out.run2[6],
            out.guard_corrupted,
            &VerifyContract {
                max_abs_err: 0.06,
                max_rel_l2_err: 1.5e-2,
                guard_canary_bytes: guard,
                ..VerifyContract::default()
            },
        ));
    }

    // 23. laminar_moe_mxfp4_gate_up_swiglu (unclamped + clamped SwiGLU)
    {
        let (num_tokens, num_experts, topk, hidden_dim, inter_dim) =
            (2usize, 4usize, 2usize, 96usize, 12usize);
        let n_blk = hidden_dim / 32;
        let row_q = hidden_dim / 2;
        let x = synth_bf16(num_tokens * hidden_dim, TestInputSuite::NormalRandom, 6160);
        let topk_ids = vec![0u32, 2, 1, 3];
        let w_gate_q: Vec<u8> = (0..num_experts * inter_dim * row_q)
            .map(|i| (i.wrapping_mul(43).wrapping_add(5) & 0xFF) as u8)
            .collect();
        let w_gate_s: Vec<u8> = (0..num_experts * inter_dim * n_blk)
            .map(|i| 124u8 + ((i % 4) as u8))
            .collect();
        let w_up_q: Vec<u8> = (0..num_experts * inter_dim * row_q)
            .map(|i| (i.wrapping_mul(67).wrapping_add(11) & 0xFF) as u8)
            .collect();
        let w_up_s: Vec<u8> = (0..num_experts * inter_dim * n_blk)
            .map(|i| 124u8 + (((i + 1) % 4) as u8))
            .collect();
        for &(case_name, swiglu_limit) in &[("unclamped", 0.0_f32), ("clamped_7", 7.0_f32)] {
            let expected: Vec<f64> = ref_moe_mxfp4_gate_up_swiglu(
                &x,
                &topk_ids,
                &w_gate_q,
                &w_gate_s,
                &w_up_q,
                &w_up_s,
                num_tokens,
                topk,
                hidden_dim,
                inter_dim,
                f64::from(swiglu_limit),
            )
            .into_iter()
            .map(bf16_to_f64)
            .collect();
            let bufs = vec![
                GuardedBufArg::input_bf16(&x),
                GuardedBufArg::input_u32(&topk_ids),
                GuardedBufArg::input_u8(w_gate_q.clone()),
                GuardedBufArg::input_u8(w_gate_s.clone()),
                GuardedBufArg::input_u8(w_up_q.clone()),
                GuardedBufArg::input_u8(w_up_s.clone()),
                GuardedBufArg::output_bf16(num_tokens * topk * inter_dim),
            ];
            let steps = vec![DispatchStep {
                symbol: "laminar_moe_mxfp4_gate_up_swiglu",
                buf_indices: vec![0, 1, 2, 3, 4, 5, 6],
                scalars: vec![
                    ScalarArg::U32(num_tokens as u32),
                    ScalarArg::U32(topk as u32),
                    ScalarArg::U32(hidden_dim as u32),
                    ScalarArg::U32(inter_dim as u32),
                    ScalarArg::F32(swiglu_limit),
                ],
                grid: [
                    (inter_dim as u32).div_ceil(4),
                    topk as u32,
                    num_tokens as u32,
                ],
                block: [128, 1, 1],
            }];
            let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
            results.push(evaluate_output_contract(
                "laminar_moe_mxfp4_gate_up_swiglu",
                case_name,
                VerifyInputSuite::NormalRandom,
                &backend,
                OutputElemFormat::Bf16,
                &expected,
                &out.run1[6],
                &out.run2[6],
                out.guard_corrupted,
                &VerifyContract {
                    max_abs_err: 0.08,
                    max_rel_l2_err: 1.5e-2,
                    guard_canary_bytes: guard,
                    ..VerifyContract::default()
                },
            ));
        }
    }

    // 24. laminar_moe_nvfp4_pe_gate_up_swiglu (per-expert w_gs2 + unclamped & clamped SwiGLU)
    {
        let (num_tokens, num_experts, topk, hidden_dim, inter_dim) =
            (2usize, 4usize, 2usize, 144usize, 12usize);
        let n_blk = hidden_dim / 16;
        let row_q = hidden_dim / 2;
        let x = synth_bf16(num_tokens * hidden_dim, TestInputSuite::NormalRandom, 6170);
        let topk_ids = vec![3u32, 1, 0, 2];
        let w_gate_q: Vec<u8> = (0..num_experts * inter_dim * row_q)
            .map(|i| (i.wrapping_mul(31).wrapping_add(9) & 0xFF) as u8)
            .collect();
        let w_gate_s: Vec<u8> = (0..num_experts * inter_dim * n_blk)
            .map(|i| f64_to_fp8_e4m3(0.25 + 0.15 * ((i % 5) as f64)))
            .collect();
        let w_gate_gs2 = vec![0.15_f32, 0.35, 0.22, 0.48];
        let w_up_q: Vec<u8> = (0..num_experts * inter_dim * row_q)
            .map(|i| (i.wrapping_mul(53).wrapping_add(17) & 0xFF) as u8)
            .collect();
        let w_up_s: Vec<u8> = (0..num_experts * inter_dim * n_blk)
            .map(|i| f64_to_fp8_e4m3(0.2 + 0.12 * ((i % 6) as f64)))
            .collect();
        let w_up_gs2 = vec![0.25_f32, 0.18, 0.42, 0.30];
        for &(case_name, swiglu_limit) in &[("pe_unclamped", 0.0_f32), ("pe_clamped_7", 7.0_f32)] {
            let expected: Vec<f64> = ref_moe_nvfp4_pe_gate_up_swiglu(
                &x,
                &topk_ids,
                &w_gate_q,
                &w_gate_s,
                &w_gate_gs2,
                &w_up_q,
                &w_up_s,
                &w_up_gs2,
                num_tokens,
                topk,
                hidden_dim,
                inter_dim,
                f64::from(swiglu_limit),
            )
            .into_iter()
            .map(bf16_to_f64)
            .collect();
            let bufs = vec![
                GuardedBufArg::input_bf16(&x),
                GuardedBufArg::input_u32(&topk_ids),
                GuardedBufArg::input_u8(w_gate_q.clone()),
                GuardedBufArg::input_u8(w_gate_s.clone()),
                GuardedBufArg::input_f32(&w_gate_gs2),
                GuardedBufArg::input_u8(w_up_q.clone()),
                GuardedBufArg::input_u8(w_up_s.clone()),
                GuardedBufArg::input_f32(&w_up_gs2),
                GuardedBufArg::output_bf16(num_tokens * topk * inter_dim),
            ];
            let steps = vec![DispatchStep {
                symbol: "laminar_moe_nvfp4_pe_gate_up_swiglu",
                buf_indices: vec![0, 1, 2, 3, 4, 5, 6, 7, 8],
                scalars: vec![
                    ScalarArg::U32(num_tokens as u32),
                    ScalarArg::U32(topk as u32),
                    ScalarArg::U32(hidden_dim as u32),
                    ScalarArg::U32(inter_dim as u32),
                    ScalarArg::F32(swiglu_limit),
                ],
                grid: [
                    (inter_dim as u32).div_ceil(4),
                    topk as u32,
                    num_tokens as u32,
                ],
                block: [128, 1, 1],
            }];
            let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
            results.push(evaluate_output_contract(
                "laminar_moe_nvfp4_pe_gate_up_swiglu",
                case_name,
                VerifyInputSuite::NormalRandom,
                &backend,
                OutputElemFormat::Bf16,
                &expected,
                &out.run1[8],
                &out.run2[8],
                out.guard_corrupted,
                &VerifyContract {
                    max_abs_err: 0.08,
                    max_rel_l2_err: 1.5e-2,
                    guard_canary_bytes: guard,
                    ..VerifyContract::default()
                },
            ));
        }
    }

    // 25. laminar_moe_nvfp4_pe_w2_combine (per-expert w_gs2)
    {
        let (num_tokens, num_experts, topk, latent_dim, hidden_dim) =
            (2usize, 4usize, 2usize, 12usize, 144usize);
        let n_blk = hidden_dim / 16;
        let row_q = hidden_dim / 2;
        let eh = synth_bf16(
            num_tokens * topk * hidden_dim,
            TestInputSuite::NormalRandom,
            6175,
        );
        let topk_ids = vec![1u32, 3, 2, 0];
        let topk_weights = vec![0.6_f32, 0.4, 0.3, 0.7];
        let w2_q: Vec<u8> = (0..num_experts * latent_dim * row_q)
            .map(|i| (i.wrapping_mul(47).wrapping_add(13) & 0xFF) as u8)
            .collect();
        let w2_s: Vec<u8> = (0..num_experts * latent_dim * n_blk)
            .map(|i| f64_to_fp8_e4m3(0.2 + 0.15 * ((i % 5) as f64)))
            .collect();
        let w_gs2 = vec![0.12_f32, 0.28, 0.36, 0.20];
        let expected: Vec<f64> = ref_moe_nvfp4_pe_w2_combine(
            &eh,
            &topk_ids,
            &topk_weights,
            &w2_q,
            &w2_s,
            &w_gs2,
            num_tokens,
            topk,
            latent_dim,
            hidden_dim,
        )
        .into_iter()
        .map(bf16_to_f64)
        .collect();
        let bufs = vec![
            GuardedBufArg::input_bf16(&eh),
            GuardedBufArg::input_u32(&topk_ids),
            GuardedBufArg::input_f32(&topk_weights),
            GuardedBufArg::input_u8(w2_q),
            GuardedBufArg::input_u8(w2_s),
            GuardedBufArg::input_f32(&w_gs2),
            GuardedBufArg::output_bf16(num_tokens * latent_dim),
        ];
        let steps = vec![DispatchStep {
            symbol: "laminar_moe_nvfp4_pe_w2_combine",
            buf_indices: vec![0, 1, 2, 3, 4, 5, 6],
            scalars: vec![
                ScalarArg::U32(num_tokens as u32),
                ScalarArg::U32(topk as u32),
                ScalarArg::U32(latent_dim as u32),
                ScalarArg::U32(hidden_dim as u32),
            ],
            grid: [(latent_dim as u32).div_ceil(4), num_tokens as u32, 1],
            block: [128, 1, 1],
        }];
        let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
        results.push(evaluate_output_contract(
            "laminar_moe_nvfp4_pe_w2_combine",
            "pe_gs2_nblk9",
            VerifyInputSuite::NormalRandom,
            &backend,
            OutputElemFormat::Bf16,
            &expected,
            &out.run1[6],
            &out.run2[6],
            out.guard_corrupted,
            &VerifyContract {
                max_abs_err: 0.08,
                max_rel_l2_err: 1.5e-2,
                guard_canary_bytes: guard,
                ..VerifyContract::default()
            },
        ));
    }

    // 26. laminar_fwht256_bf16
    {
        let (rows, k) = (3usize, 512usize);
        let src = synth_bf16(rows * k, TestInputSuite::NormalRandom, 6180);
        let expected: Vec<f64> = ref_fwht256_bf16(&src, rows, k)
            .into_iter()
            .map(bf16_to_f64)
            .collect();
        let bufs = vec![
            GuardedBufArg::input_bf16(&src),
            GuardedBufArg::output_bf16(rows * k),
        ];
        let steps = vec![DispatchStep {
            symbol: "laminar_fwht256_bf16",
            buf_indices: vec![0, 1],
            scalars: vec![ScalarArg::U32(rows as u32), ScalarArg::U32(k as u32)],
            grid: [(k / 256) as u32, rows as u32, 1],
            block: [32, 1, 1],
        }];
        let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
        results.push(evaluate_output_contract(
            "laminar_fwht256_bf16",
            "rows3_k512",
            VerifyInputSuite::NormalRandom,
            &backend,
            OutputElemFormat::Bf16,
            &expected,
            &out.run1[1],
            &out.run2[1],
            out.guard_corrupted,
            &VerifyContract {
                max_abs_err: 0.02,
                max_rel_l2_err: 1e-2,
                guard_canary_bytes: guard,
                ..VerifyContract::default()
            },
        ));
    }

    // 27. laminar_moe_absvq4096_gate_up_swiglu (unclamped + clamped SwiGLU)
    {
        let (num_tokens, num_experts, topk, hidden_dim, inter_dim, group_shift) =
            (2usize, 4usize, 2usize, 256usize, 12usize, 7usize);
        let row_bytes = (hidden_dim / 256) * 80;
        let row_scales = hidden_dim >> group_shift;
        let x = synth_bf16(num_tokens * hidden_dim, TestInputSuite::NormalRandom, 6185);
        let topk_ids = vec![1u32, 3, 2, 0];
        let cb_u8: Vec<u8> = (0usize..4096 * 8)
            .map(|i| ((i.wrapping_mul(31).wrapping_add(17)) % 120) as u8)
            .collect();
        let w_gate_q: Vec<u8> = (0..num_experts * inter_dim * row_bytes)
            .map(|i| (i.wrapping_mul(73).wrapping_add(19) & 0xFF) as u8)
            .collect();
        let w_up_q: Vec<u8> = (0..num_experts * inter_dim * row_bytes)
            .map(|i| (i.wrapping_mul(59).wrapping_add(31) & 0xFF) as u8)
            .collect();
        let w_gate_s_u16: Vec<u16> = (0..num_experts * inter_dim * row_scales)
            .map(|i| f64_to_f16(0.05 + 0.03 * ((i % 7) as f64)))
            .collect();
        let w_up_s_u16: Vec<u16> = (0..num_experts * inter_dim * row_scales)
            .map(|i| f64_to_f16(0.04 + 0.025 * ((i % 9) as f64)))
            .collect();
        let u16_to_bytes =
            |s: &[u16]| -> Vec<u8> { s.iter().flat_map(|v| v.to_le_bytes()).collect() };
        for &(case_name, swiglu_limit) in &[("unclamped", 0.0_f32), ("clamped_7", 7.0_f32)] {
            let expected: Vec<f64> = ref_moe_absvq4096_gate_up_swiglu(
                &x,
                &topk_ids,
                &w_gate_q,
                &w_gate_s_u16,
                &w_up_q,
                &w_up_s_u16,
                &cb_u8,
                num_tokens,
                topk,
                hidden_dim,
                inter_dim,
                group_shift as u32,
                swiglu_limit,
            )
            .into_iter()
            .map(bf16_to_f64)
            .collect();
            let bufs = vec![
                GuardedBufArg::input_bf16(&x),
                GuardedBufArg::input_u32(&topk_ids),
                GuardedBufArg::input_u8(w_gate_q.clone()),
                GuardedBufArg::input_u8(u16_to_bytes(&w_gate_s_u16)),
                GuardedBufArg::input_u8(w_up_q.clone()),
                GuardedBufArg::input_u8(u16_to_bytes(&w_up_s_u16)),
                GuardedBufArg::input_u8(cb_u8.clone()),
                GuardedBufArg::output_bf16(num_tokens * topk * inter_dim),
            ];
            let steps = vec![DispatchStep {
                symbol: "laminar_moe_absvq4096_gate_up_swiglu",
                buf_indices: vec![0, 1, 2, 3, 4, 5, 6, 7],
                scalars: vec![
                    ScalarArg::U32(num_tokens as u32),
                    ScalarArg::U32(topk as u32),
                    ScalarArg::U32(hidden_dim as u32),
                    ScalarArg::U32(inter_dim as u32),
                    ScalarArg::U32(group_shift as u32),
                    ScalarArg::F32(swiglu_limit),
                ],
                grid: [
                    (inter_dim as u32).div_ceil(4),
                    topk as u32,
                    num_tokens as u32,
                ],
                block: [128, 1, 1],
            }];
            let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
            results.push(evaluate_output_contract(
                "laminar_moe_absvq4096_gate_up_swiglu",
                case_name,
                VerifyInputSuite::NormalRandom,
                &backend,
                OutputElemFormat::Bf16,
                &expected,
                &out.run1[7],
                &out.run2[7],
                out.guard_corrupted,
                &VerifyContract {
                    max_abs_err: 0.08,
                    max_rel_l2_err: 1.5e-2,
                    guard_canary_bytes: guard,
                    ..VerifyContract::default()
                },
            ));
        }
    }

    // 28. laminar_moe_csr_group_u32 (repeated experts + u32::MAX masked verify slots)
    {
        let num_experts = 8usize;
        let topk_ids = vec![
            3u32,
            1,
            u32::MAX,
            5,
            1,
            3,
            7,
            u32::MAX,
            3,
            0,
            5,
            3,
            1,
            7,
            u32::MAX,
            3,
        ];
        let total_slots = topk_ids.len();
        let (ref_ue, ref_off, ref_sts, ref_nu) = ref_moe_csr_group_u32(&topk_ids, num_experts);
        let nu = ref_nu as usize;
        let valid_total = ref_sts.len();
        let bufs = vec![
            GuardedBufArg::input_u32(&topk_ids),
            GuardedBufArg::output_u32(total_slots),
            GuardedBufArg::output_u32(total_slots + 1),
            GuardedBufArg::output_u32(total_slots),
            GuardedBufArg::output_u32(1),
        ];
        let steps = vec![DispatchStep {
            symbol: "laminar_moe_csr_group_u32",
            buf_indices: vec![0, 1, 2, 3, 4],
            scalars: vec![
                ScalarArg::U32(total_slots as u32),
                ScalarArg::U32(num_experts as u32),
            ],
            grid: [1, 1, 1],
            block: [256, 1, 1],
        }];
        let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
        let mut expected_all: Vec<f64> = Vec::new();
        expected_all.push(f64::from(ref_nu));
        expected_all.extend(ref_ue.iter().map(|&v| f64::from(v)));
        expected_all.extend(ref_off.iter().map(|&v| f64::from(v)));
        expected_all.extend(ref_sts.iter().map(|&v| f64::from(v)));
        let pack_csr = |run: &[Vec<u8>]| -> Vec<u8> {
            let mut v = Vec::new();
            v.extend_from_slice(&run[4][..4]);
            v.extend_from_slice(&run[1][..nu * 4]);
            v.extend_from_slice(&run[2][..(nu + 1) * 4]);
            v.extend_from_slice(&run[3][..valid_total * 4]);
            v
        };
        let r1 = pack_csr(&out.run1);
        let r2 = pack_csr(&out.run2);
        results.push(evaluate_output_contract(
            "laminar_moe_csr_group_u32",
            "dup_and_masked_slots",
            VerifyInputSuite::PartialTileAndRingWrap,
            &backend,
            OutputElemFormat::U32,
            &expected_all,
            &r1,
            &r2,
            out.guard_corrupted,
            &VerifyContract {
                max_abs_err: 0.0,
                max_rel_l2_err: 0.0,
                guard_canary_bytes: guard,
                ..VerifyContract::default()
            },
        ));
    }

    // Shared multi-token CSR routing setup (M=6 verify tokens, topk=2, expert 1 reused 5x, slot masked)
    let csr_num_tokens = 6usize;
    let csr_topk = 2usize;
    let csr_num_experts = 4usize;
    let csr_topk_ids = vec![1u32, 2, 1, 0, 1, 3, 1, u32::MAX, 2, 1, u32::MAX, u32::MAX];
    let csr_weights = vec![
        0.6_f32, 0.4, 0.7, 0.3, 0.55, 0.45, 0.8, 0.0, 0.35, 0.65, 0.0, 0.0,
    ];
    let (csr_ue, csr_off, csr_sts, csr_nu) = ref_moe_csr_group_u32(&csr_topk_ids, csr_num_experts);
    let csr_max_unique = (csr_num_tokens * csr_topk) as u32;
    let csr_nu_vec = vec![csr_nu];

    // 29. laminar_moe_nvfp4_pe_gate_up_swiglu_csr
    {
        let (hidden_dim, inter_dim) = (144usize, 12usize);
        let n_blk = hidden_dim / 16;
        let row_q = hidden_dim / 2;
        let x = synth_bf16(
            csr_num_tokens * hidden_dim,
            TestInputSuite::NormalRandom,
            6190,
        );
        let w_gate_q: Vec<u8> = (0..csr_num_experts * inter_dim * row_q)
            .map(|i| (i.wrapping_mul(37).wrapping_add(9) & 0xFF) as u8)
            .collect();
        let w_gate_s: Vec<u8> = (0..csr_num_experts * inter_dim * n_blk)
            .map(|i| f64_to_fp8_e4m3(0.25 + 0.125 * ((i % 6) as f64)))
            .collect();
        let w_gate_gs2 = vec![0.15_f32, 0.25, 0.35, 0.18];
        let w_up_q: Vec<u8> = (0..csr_num_experts * inter_dim * row_q)
            .map(|i| (i.wrapping_mul(61).wrapping_add(17) & 0xFF) as u8)
            .collect();
        let w_up_s: Vec<u8> = (0..csr_num_experts * inter_dim * n_blk)
            .map(|i| f64_to_fp8_e4m3(0.2 + 0.15 * ((i % 5) as f64)))
            .collect();
        let w_up_gs2 = vec![0.22_f32, 0.19, 0.31, 0.27];
        let swiglu_limit = 7.0_f32;
        let expected: Vec<f64> = ref_moe_nvfp4_pe_gate_up_swiglu_csr(
            &x,
            &csr_ue,
            &csr_off,
            &csr_sts,
            csr_nu as usize,
            &w_gate_q,
            &w_gate_s,
            &w_gate_gs2,
            &w_up_q,
            &w_up_s,
            &w_up_gs2,
            csr_num_tokens,
            csr_topk,
            hidden_dim,
            inter_dim,
            swiglu_limit,
        )
        .into_iter()
        .map(bf16_to_f64)
        .collect();
        let bufs = vec![
            GuardedBufArg::input_bf16(&x),
            GuardedBufArg::input_u32(&csr_ue),
            GuardedBufArg::input_u32(&csr_off),
            GuardedBufArg::input_u32(&csr_sts),
            GuardedBufArg::input_u32(&csr_nu_vec),
            GuardedBufArg::input_u8(w_gate_q),
            GuardedBufArg::input_u8(w_gate_s),
            GuardedBufArg::input_f32(&w_gate_gs2),
            GuardedBufArg::input_u8(w_up_q),
            GuardedBufArg::input_u8(w_up_s),
            GuardedBufArg::input_f32(&w_up_gs2),
            GuardedBufArg::output_bf16(csr_num_tokens * csr_topk * inter_dim),
        ];
        let steps = vec![DispatchStep {
            symbol: "laminar_moe_nvfp4_pe_gate_up_swiglu_csr",
            buf_indices: vec![0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
            scalars: vec![
                ScalarArg::U32(csr_num_tokens as u32),
                ScalarArg::U32(csr_topk as u32),
                ScalarArg::U32(hidden_dim as u32),
                ScalarArg::U32(inter_dim as u32),
                ScalarArg::F32(swiglu_limit),
            ],
            grid: [(inter_dim as u32).div_ceil(4), csr_max_unique, 1],
            block: [128, 1, 1],
        }];
        let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
        results.push(evaluate_output_contract(
            "laminar_moe_nvfp4_pe_gate_up_swiglu_csr",
            "csr_reuse_m6_clamped7",
            VerifyInputSuite::PartialTileAndRingWrap,
            &backend,
            OutputElemFormat::Bf16,
            &expected,
            &out.run1[11],
            &out.run2[11],
            out.guard_corrupted,
            &VerifyContract {
                max_abs_err: 0.08,
                max_rel_l2_err: 1.5e-2,
                guard_canary_bytes: guard,
                ..VerifyContract::default()
            },
        ));
    }

    // 30. laminar_moe_nvfp4_pe_w2_combine_csr
    {
        let (latent_dim, hidden_dim) = (12usize, 144usize);
        let n_blk = hidden_dim / 16;
        let row_q = hidden_dim / 2;
        let eh = synth_bf16(
            csr_num_tokens * csr_topk * hidden_dim,
            TestInputSuite::NormalRandom,
            6192,
        );
        let w2_q: Vec<u8> = (0..csr_num_experts * latent_dim * row_q)
            .map(|i| (i.wrapping_mul(47).wrapping_add(13) & 0xFF) as u8)
            .collect();
        let w2_s: Vec<u8> = (0..csr_num_experts * latent_dim * n_blk)
            .map(|i| f64_to_fp8_e4m3(0.2 + 0.15 * ((i % 5) as f64)))
            .collect();
        let w_gs2 = vec![0.12_f32, 0.28, 0.36, 0.20];
        let expected: Vec<f64> = ref_moe_nvfp4_pe_w2_combine_csr(
            &eh,
            &csr_weights,
            &csr_ue,
            &csr_off,
            &csr_sts,
            csr_nu as usize,
            &w2_q,
            &w2_s,
            &w_gs2,
            csr_num_tokens,
            csr_topk,
            latent_dim,
            hidden_dim,
        )
        .into_iter()
        .map(bf16_to_f64)
        .collect();
        let bufs = vec![
            GuardedBufArg::input_bf16(&eh),
            GuardedBufArg::input_f32(&csr_weights),
            GuardedBufArg::input_u32(&csr_ue),
            GuardedBufArg::input_u32(&csr_off),
            GuardedBufArg::input_u32(&csr_sts),
            GuardedBufArg::input_u32(&csr_nu_vec),
            GuardedBufArg::input_u8(w2_q),
            GuardedBufArg::input_u8(w2_s),
            GuardedBufArg::input_f32(&w_gs2),
            GuardedBufArg::output_bf16(csr_num_tokens * latent_dim),
        ];
        let steps = vec![DispatchStep {
            symbol: "laminar_moe_nvfp4_pe_w2_combine_csr",
            buf_indices: vec![0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
            scalars: vec![
                ScalarArg::U32(csr_num_tokens as u32),
                ScalarArg::U32(csr_topk as u32),
                ScalarArg::U32(latent_dim as u32),
                ScalarArg::U32(hidden_dim as u32),
            ],
            grid: [
                (latent_dim as u32).div_ceil(4),
                (csr_num_tokens as u32).div_ceil(8),
                1,
            ],
            block: [128, 1, 1],
        }];
        let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
        results.push(evaluate_output_contract(
            "laminar_moe_nvfp4_pe_w2_combine_csr",
            "csr_reuse_m6_masked",
            VerifyInputSuite::PartialTileAndRingWrap,
            &backend,
            OutputElemFormat::Bf16,
            &expected,
            &out.run1[9],
            &out.run2[9],
            out.guard_corrupted,
            &VerifyContract {
                max_abs_err: 0.08,
                max_rel_l2_err: 1.5e-2,
                guard_canary_bytes: guard,
                ..VerifyContract::default()
            },
        ));
    }

    // 31. laminar_moe_mxfp4_gate_up_swiglu_csr
    {
        let (hidden_dim, inter_dim) = (96usize, 12usize);
        let n_blk = hidden_dim / 32;
        let row_q = hidden_dim / 2;
        let x = synth_bf16(
            csr_num_tokens * hidden_dim,
            TestInputSuite::NormalRandom,
            6194,
        );
        let w_gate_q: Vec<u8> = (0..csr_num_experts * inter_dim * row_q)
            .map(|i| (i.wrapping_mul(43).wrapping_add(5) & 0xFF) as u8)
            .collect();
        let w_gate_s: Vec<u8> = (0..csr_num_experts * inter_dim * n_blk)
            .map(|i| 124u8 + ((i % 4) as u8))
            .collect();
        let w_up_q: Vec<u8> = (0..csr_num_experts * inter_dim * row_q)
            .map(|i| (i.wrapping_mul(67).wrapping_add(11) & 0xFF) as u8)
            .collect();
        let w_up_s: Vec<u8> = (0..csr_num_experts * inter_dim * n_blk)
            .map(|i| 124u8 + (((i + 1) % 4) as u8))
            .collect();
        let swiglu_limit = 7.0_f32;
        let expected: Vec<f64> = ref_moe_mxfp4_gate_up_swiglu_csr(
            &x,
            &csr_ue,
            &csr_off,
            &csr_sts,
            csr_nu as usize,
            &w_gate_q,
            &w_gate_s,
            &w_up_q,
            &w_up_s,
            csr_num_tokens,
            csr_topk,
            hidden_dim,
            inter_dim,
            swiglu_limit,
        )
        .into_iter()
        .map(bf16_to_f64)
        .collect();
        let bufs = vec![
            GuardedBufArg::input_bf16(&x),
            GuardedBufArg::input_u32(&csr_ue),
            GuardedBufArg::input_u32(&csr_off),
            GuardedBufArg::input_u32(&csr_sts),
            GuardedBufArg::input_u32(&csr_nu_vec),
            GuardedBufArg::input_u8(w_gate_q),
            GuardedBufArg::input_u8(w_gate_s),
            GuardedBufArg::input_u8(w_up_q),
            GuardedBufArg::input_u8(w_up_s),
            GuardedBufArg::output_bf16(csr_num_tokens * csr_topk * inter_dim),
        ];
        let steps = vec![DispatchStep {
            symbol: "laminar_moe_mxfp4_gate_up_swiglu_csr",
            buf_indices: vec![0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
            scalars: vec![
                ScalarArg::U32(csr_num_tokens as u32),
                ScalarArg::U32(csr_topk as u32),
                ScalarArg::U32(hidden_dim as u32),
                ScalarArg::U32(inter_dim as u32),
                ScalarArg::F32(swiglu_limit),
            ],
            grid: [(inter_dim as u32).div_ceil(4), csr_max_unique, 1],
            block: [128, 1, 1],
        }];
        let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
        results.push(evaluate_output_contract(
            "laminar_moe_mxfp4_gate_up_swiglu_csr",
            "csr_reuse_m6_clamped7",
            VerifyInputSuite::PartialTileAndRingWrap,
            &backend,
            OutputElemFormat::Bf16,
            &expected,
            &out.run1[9],
            &out.run2[9],
            out.guard_corrupted,
            &VerifyContract {
                max_abs_err: 0.08,
                max_rel_l2_err: 1.5e-2,
                guard_canary_bytes: guard,
                ..VerifyContract::default()
            },
        ));
    }

    // 32. laminar_moe_mxfp4_w2_combine_csr
    {
        let (latent_dim, hidden_dim) = (12usize, 96usize);
        let n_blk = hidden_dim / 32;
        let row_q = hidden_dim / 2;
        let eh = synth_bf16(
            csr_num_tokens * csr_topk * hidden_dim,
            TestInputSuite::NormalRandom,
            6196,
        );
        let w2_q: Vec<u8> = (0..csr_num_experts * latent_dim * row_q)
            .map(|i| (i.wrapping_mul(53).wrapping_add(7) & 0xFF) as u8)
            .collect();
        let w2_s: Vec<u8> = (0..csr_num_experts * latent_dim * n_blk)
            .map(|i| 124u8 + ((i % 4) as u8))
            .collect();
        let expected: Vec<f64> = ref_moe_mxfp4_w2_combine_csr(
            &eh,
            &csr_weights,
            &csr_ue,
            &csr_off,
            &csr_sts,
            csr_nu as usize,
            &w2_q,
            &w2_s,
            csr_num_tokens,
            csr_topk,
            latent_dim,
            hidden_dim,
        )
        .into_iter()
        .map(bf16_to_f64)
        .collect();
        let bufs = vec![
            GuardedBufArg::input_bf16(&eh),
            GuardedBufArg::input_f32(&csr_weights),
            GuardedBufArg::input_u32(&csr_ue),
            GuardedBufArg::input_u32(&csr_off),
            GuardedBufArg::input_u32(&csr_sts),
            GuardedBufArg::input_u32(&csr_nu_vec),
            GuardedBufArg::input_u8(w2_q),
            GuardedBufArg::input_u8(w2_s),
            GuardedBufArg::output_bf16(csr_num_tokens * latent_dim),
        ];
        let steps = vec![DispatchStep {
            symbol: "laminar_moe_mxfp4_w2_combine_csr",
            buf_indices: vec![0, 1, 2, 3, 4, 5, 6, 7, 8],
            scalars: vec![
                ScalarArg::U32(csr_num_tokens as u32),
                ScalarArg::U32(csr_topk as u32),
                ScalarArg::U32(latent_dim as u32),
                ScalarArg::U32(hidden_dim as u32),
            ],
            grid: [
                (latent_dim as u32).div_ceil(4),
                (csr_num_tokens as u32).div_ceil(8),
                1,
            ],
            block: [128, 1, 1],
        }];
        let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
        results.push(evaluate_output_contract(
            "laminar_moe_mxfp4_w2_combine_csr",
            "csr_reuse_m6_masked",
            VerifyInputSuite::PartialTileAndRingWrap,
            &backend,
            OutputElemFormat::Bf16,
            &expected,
            &out.run1[8],
            &out.run2[8],
            out.guard_corrupted,
            &VerifyContract {
                max_abs_err: 0.08,
                max_rel_l2_err: 1.5e-2,
                guard_canary_bytes: guard,
                ..VerifyContract::default()
            },
        ));
    }

    // 33-34. laminar_moe_absvq4d256_{gate_up_swiglu,w2_combine}_csr (pre_rotated = 0 & 1, 1-chunk & 5-chunk)
    for &(dim_tag, hidden_dim, inter_dim, latent_dim) in &[
        ("h256", 256usize, 12usize, 12usize),
        ("h1280_n13", 1280usize, 13usize, 13usize),
    ] {
        let group_shift = 7usize;
        let row_bytes = (hidden_dim / 256) * 96;
        let row_scales = hidden_dim >> group_shift;
        let x = synth_bf16(
            csr_num_tokens * hidden_dim,
            TestInputSuite::NormalRandom,
            6200,
        );
        let eh = synth_bf16(
            csr_num_tokens * csr_topk * hidden_dim,
            TestInputSuite::NormalRandom,
            6201,
        );
        let cb_u8: Vec<u8> = (0usize..256 * 4)
            .map(|i| ((i.wrapping_mul(37).wrapping_add(13)) % 120) as u8)
            .collect();
        let w_gate_q: Vec<u8> = (0..csr_num_experts * inter_dim * row_bytes)
            .map(|i| (i.wrapping_mul(73).wrapping_add(19) & 0xFF) as u8)
            .collect();
        let w_up_q: Vec<u8> = (0..csr_num_experts * inter_dim * row_bytes)
            .map(|i| (i.wrapping_mul(59).wrapping_add(31) & 0xFF) as u8)
            .collect();
        let w2_q: Vec<u8> = (0..csr_num_experts * latent_dim * row_bytes)
            .map(|i| (i.wrapping_mul(83).wrapping_add(11) & 0xFF) as u8)
            .collect();
        let w_gate_s: Vec<u16> = (0..csr_num_experts * inter_dim * row_scales)
            .map(|i| f64_to_f16(0.05 + 0.03 * ((i % 7) as f64)))
            .collect();
        let w_up_s: Vec<u16> = (0..csr_num_experts * inter_dim * row_scales)
            .map(|i| f64_to_f16(0.04 + 0.025 * ((i % 9) as f64)))
            .collect();
        let w2_s: Vec<u16> = (0..csr_num_experts * latent_dim * row_scales)
            .map(|i| f64_to_f16(0.05 + 0.02 * ((i % 7) as f64)))
            .collect();
        let u16_bytes = |s: &[u16]| -> Vec<u8> { s.iter().flat_map(|v| v.to_le_bytes()).collect() };
        for &(rot_tag, pre_rot) in &[("csr_rot0", 0u32), ("csr_prerot1", 1u32)] {
            let case_name = format!("{dim_tag}_{rot_tag}");
            let expected_gu: Vec<f64> = ref_moe_absvq4d256_gate_up_swiglu_csr(
                &x,
                &csr_ue,
                &csr_off,
                &csr_sts,
                csr_nu as usize,
                &w_gate_q,
                &w_gate_s,
                &w_up_q,
                &w_up_s,
                &cb_u8,
                csr_num_tokens,
                csr_topk,
                hidden_dim,
                inter_dim,
                group_shift as u32,
                7.0_f32,
                pre_rot != 0,
            )
            .into_iter()
            .map(bf16_to_f64)
            .collect();
            let bufs_gu = vec![
                GuardedBufArg::input_bf16(&x),
                GuardedBufArg::input_u32(&csr_ue),
                GuardedBufArg::input_u32(&csr_off),
                GuardedBufArg::input_u32(&csr_sts),
                GuardedBufArg::input_u32(&csr_nu_vec),
                GuardedBufArg::input_u8(w_gate_q.clone()),
                GuardedBufArg::input_u8(u16_bytes(&w_gate_s)),
                GuardedBufArg::input_u8(w_up_q.clone()),
                GuardedBufArg::input_u8(u16_bytes(&w_up_s)),
                GuardedBufArg::input_u8(cb_u8.clone()),
                GuardedBufArg::output_bf16(csr_num_tokens * csr_topk * inter_dim),
            ];
            let steps_gu = vec![DispatchStep {
                symbol: "laminar_moe_absvq4d256_gate_up_swiglu_csr",
                buf_indices: vec![0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
                scalars: vec![
                    ScalarArg::U32(csr_num_tokens as u32),
                    ScalarArg::U32(csr_topk as u32),
                    ScalarArg::U32(hidden_dim as u32),
                    ScalarArg::U32(inter_dim as u32),
                    ScalarArg::U32(group_shift as u32),
                    ScalarArg::F32(7.0),
                    ScalarArg::U32(pre_rot),
                ],
                grid: [(inter_dim as u32).div_ceil(4), csr_max_unique, 1],
                block: [128, 1, 1],
            }];
            let out_gu = exec.run_guarded_twice(&bufs_gu, &steps_gu, guard)?;
            results.push(evaluate_output_contract(
                "laminar_moe_absvq4d256_gate_up_swiglu_csr",
                &case_name,
                VerifyInputSuite::PartialTileAndRingWrap,
                &backend,
                OutputElemFormat::Bf16,
                &expected_gu,
                &out_gu.run1[10],
                &out_gu.run2[10],
                out_gu.guard_corrupted,
                &VerifyContract {
                    max_abs_err: 0.12,
                    max_rel_l2_err: 1.5e-2,
                    guard_canary_bytes: guard,
                    ..VerifyContract::default()
                },
            ));

            let expected_w2: Vec<f64> = ref_moe_absvq4d256_w2_combine_csr(
                &eh,
                &csr_weights,
                &csr_ue,
                &csr_off,
                &csr_sts,
                csr_nu as usize,
                &w2_q,
                &w2_s,
                &cb_u8,
                csr_num_tokens,
                csr_topk,
                latent_dim,
                hidden_dim,
                group_shift as u32,
                pre_rot != 0,
            )
            .into_iter()
            .map(bf16_to_f64)
            .collect();
            let bufs_w2 = vec![
                GuardedBufArg::input_bf16(&eh),
                GuardedBufArg::input_f32(&csr_weights),
                GuardedBufArg::input_u32(&csr_ue),
                GuardedBufArg::input_u32(&csr_off),
                GuardedBufArg::input_u32(&csr_sts),
                GuardedBufArg::input_u32(&csr_nu_vec),
                GuardedBufArg::input_u8(w2_q.clone()),
                GuardedBufArg::input_u8(u16_bytes(&w2_s)),
                GuardedBufArg::input_u8(cb_u8.clone()),
                GuardedBufArg::output_bf16(csr_num_tokens * latent_dim),
            ];
            let steps_w2 = vec![DispatchStep {
                symbol: "laminar_moe_absvq4d256_w2_combine_csr",
                buf_indices: vec![0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
                scalars: vec![
                    ScalarArg::U32(csr_num_tokens as u32),
                    ScalarArg::U32(csr_topk as u32),
                    ScalarArg::U32(latent_dim as u32),
                    ScalarArg::U32(hidden_dim as u32),
                    ScalarArg::U32(group_shift as u32),
                    ScalarArg::U32(pre_rot),
                ],
                grid: [
                    (latent_dim as u32).div_ceil(4),
                    (csr_num_tokens as u32).div_ceil(8),
                    1,
                ],
                block: [128, 1, 1],
            }];
            let out_w2 = exec.run_guarded_twice(&bufs_w2, &steps_w2, guard)?;
            results.push(evaluate_output_contract(
                "laminar_moe_absvq4d256_w2_combine_csr",
                &case_name,
                VerifyInputSuite::PartialTileAndRingWrap,
                &backend,
                OutputElemFormat::Bf16,
                &expected_w2,
                &out_w2.run1[9],
                &out_w2.run2[9],
                out_w2.guard_corrupted,
                &VerifyContract {
                    max_abs_err: 0.12,
                    max_rel_l2_err: 1.5e-2,
                    guard_canary_bytes: guard,
                    ..VerifyContract::default()
                },
            ));
        }
    }

    // 35-36. laminar_moe_absvq4096_{gate_up_swiglu,w2_combine}_csr (pre_rotated = 0 & 1)
    {
        let (hidden_dim, inter_dim, latent_dim, group_shift) = (256usize, 12usize, 12usize, 7usize);
        let row_bytes = (hidden_dim / 256) * 80;
        let row_scales = hidden_dim >> group_shift;
        let x = synth_bf16(
            csr_num_tokens * hidden_dim,
            TestInputSuite::NormalRandom,
            6204,
        );
        let eh = synth_bf16(
            csr_num_tokens * csr_topk * hidden_dim,
            TestInputSuite::NormalRandom,
            6205,
        );
        let cb_u8: Vec<u8> = (0usize..4096 * 8)
            .map(|i| ((i.wrapping_mul(29).wrapping_add(17)) % 120) as u8)
            .collect();
        let w_gate_q: Vec<u8> = (0..csr_num_experts * inter_dim * row_bytes)
            .map(|i| (i.wrapping_mul(71).wrapping_add(13) & 0xFF) as u8)
            .collect();
        let w_up_q: Vec<u8> = (0..csr_num_experts * inter_dim * row_bytes)
            .map(|i| (i.wrapping_mul(67).wrapping_add(29) & 0xFF) as u8)
            .collect();
        let w2_q: Vec<u8> = (0..csr_num_experts * latent_dim * row_bytes)
            .map(|i| (i.wrapping_mul(97).wrapping_add(23) & 0xFF) as u8)
            .collect();
        let w_gate_s: Vec<u16> = (0..csr_num_experts * inter_dim * row_scales)
            .map(|i| f64_to_f16(0.05 + 0.03 * ((i % 7) as f64)))
            .collect();
        let w_up_s: Vec<u16> = (0..csr_num_experts * inter_dim * row_scales)
            .map(|i| f64_to_f16(0.04 + 0.025 * ((i % 9) as f64)))
            .collect();
        let w2_s: Vec<u16> = (0..csr_num_experts * latent_dim * row_scales)
            .map(|i| f64_to_f16(0.05 + 0.02 * ((i % 7) as f64)))
            .collect();
        let u16_bytes = |s: &[u16]| -> Vec<u8> { s.iter().flat_map(|v| v.to_le_bytes()).collect() };
        for &(case_name, pre_rot) in &[("csr_rot0", 0u32), ("csr_prerot1", 1u32)] {
            let expected_gu: Vec<f64> = ref_moe_absvq4096_gate_up_swiglu_csr(
                &x,
                &csr_ue,
                &csr_off,
                &csr_sts,
                csr_nu as usize,
                &w_gate_q,
                &w_gate_s,
                &w_up_q,
                &w_up_s,
                &cb_u8,
                csr_num_tokens,
                csr_topk,
                hidden_dim,
                inter_dim,
                group_shift as u32,
                7.0_f32,
                pre_rot != 0,
            )
            .into_iter()
            .map(bf16_to_f64)
            .collect();
            let bufs_gu = vec![
                GuardedBufArg::input_bf16(&x),
                GuardedBufArg::input_u32(&csr_ue),
                GuardedBufArg::input_u32(&csr_off),
                GuardedBufArg::input_u32(&csr_sts),
                GuardedBufArg::input_u32(&csr_nu_vec),
                GuardedBufArg::input_u8(w_gate_q.clone()),
                GuardedBufArg::input_u8(u16_bytes(&w_gate_s)),
                GuardedBufArg::input_u8(w_up_q.clone()),
                GuardedBufArg::input_u8(u16_bytes(&w_up_s)),
                GuardedBufArg::input_u8(cb_u8.clone()),
                GuardedBufArg::output_bf16(csr_num_tokens * csr_topk * inter_dim),
            ];
            let steps_gu = vec![DispatchStep {
                symbol: "laminar_moe_absvq4096_gate_up_swiglu_csr",
                buf_indices: vec![0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
                scalars: vec![
                    ScalarArg::U32(csr_num_tokens as u32),
                    ScalarArg::U32(csr_topk as u32),
                    ScalarArg::U32(hidden_dim as u32),
                    ScalarArg::U32(inter_dim as u32),
                    ScalarArg::U32(group_shift as u32),
                    ScalarArg::F32(7.0),
                    ScalarArg::U32(pre_rot),
                ],
                grid: [(inter_dim as u32).div_ceil(4), csr_max_unique, 1],
                block: [128, 1, 1],
            }];
            let out_gu = exec.run_guarded_twice(&bufs_gu, &steps_gu, guard)?;
            results.push(evaluate_output_contract(
                "laminar_moe_absvq4096_gate_up_swiglu_csr",
                case_name,
                VerifyInputSuite::PartialTileAndRingWrap,
                &backend,
                OutputElemFormat::Bf16,
                &expected_gu,
                &out_gu.run1[10],
                &out_gu.run2[10],
                out_gu.guard_corrupted,
                &VerifyContract {
                    max_abs_err: 0.08,
                    max_rel_l2_err: 1.5e-2,
                    guard_canary_bytes: guard,
                    ..VerifyContract::default()
                },
            ));

            let expected_w2: Vec<f64> = ref_moe_absvq4096_w2_combine_csr(
                &eh,
                &csr_weights,
                &csr_ue,
                &csr_off,
                &csr_sts,
                csr_nu as usize,
                &w2_q,
                &w2_s,
                &cb_u8,
                csr_num_tokens,
                csr_topk,
                latent_dim,
                hidden_dim,
                group_shift as u32,
                pre_rot != 0,
            )
            .into_iter()
            .map(bf16_to_f64)
            .collect();
            let bufs_w2 = vec![
                GuardedBufArg::input_bf16(&eh),
                GuardedBufArg::input_f32(&csr_weights),
                GuardedBufArg::input_u32(&csr_ue),
                GuardedBufArg::input_u32(&csr_off),
                GuardedBufArg::input_u32(&csr_sts),
                GuardedBufArg::input_u32(&csr_nu_vec),
                GuardedBufArg::input_u8(w2_q.clone()),
                GuardedBufArg::input_u8(u16_bytes(&w2_s)),
                GuardedBufArg::input_u8(cb_u8.clone()),
                GuardedBufArg::output_bf16(csr_num_tokens * latent_dim),
            ];
            let steps_w2 = vec![DispatchStep {
                symbol: "laminar_moe_absvq4096_w2_combine_csr",
                buf_indices: vec![0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
                scalars: vec![
                    ScalarArg::U32(csr_num_tokens as u32),
                    ScalarArg::U32(csr_topk as u32),
                    ScalarArg::U32(latent_dim as u32),
                    ScalarArg::U32(hidden_dim as u32),
                    ScalarArg::U32(group_shift as u32),
                    ScalarArg::U32(pre_rot),
                ],
                grid: [
                    (latent_dim as u32).div_ceil(4),
                    (csr_num_tokens as u32).div_ceil(8),
                    1,
                ],
                block: [128, 1, 1],
            }];
            let out_w2 = exec.run_guarded_twice(&bufs_w2, &steps_w2, guard)?;
            results.push(evaluate_output_contract(
                "laminar_moe_absvq4096_w2_combine_csr",
                case_name,
                VerifyInputSuite::PartialTileAndRingWrap,
                &backend,
                OutputElemFormat::Bf16,
                &expected_w2,
                &out_w2.run1[9],
                &out_w2.run2[9],
                out_w2.guard_corrupted,
                &VerifyContract {
                    max_abs_err: 0.08,
                    max_rel_l2_err: 1.5e-2,
                    guard_canary_bytes: guard,
                    ..VerifyContract::default()
                },
            ));
        }
    }

    // 37. laminar_topk_f32_i32 (exact radix top-K + lowest-index ties + -inf/NaN + sparse pad)
    for &(case_name, n_rows, len, score_stride, top_k, index_offset, sparse) in &[
        (
            "rows2_len1536_k64_ties_nan",
            2usize,
            1536usize,
            1600usize,
            64usize,
            128i32,
            false,
        ),
        (
            "rows2_sparse_pad_neg1",
            2usize,
            48usize,
            64usize,
            32usize,
            0i32,
            true,
        ),
    ] {
        let mut scores = vec![f32::NEG_INFINITY; n_rows * score_stride];
        for r in 0..n_rows {
            for i in 0..len {
                if sparse {
                    if i % 4 == 0 {
                        scores[r * score_stride + i] = ((i as f32) * 0.13 - (r as f32)).sin();
                    }
                } else {
                    let v = if i % 29 == 0 {
                        f32::NEG_INFINITY
                    } else if i % 43 == 0 {
                        f32::NAN
                    } else if i % 17 == 0 {
                        // Deliberate boundary ties
                        2.5_f32
                    } else if i % 31 == 0 {
                        -0.0_f32
                    } else {
                        let h = ((r * 131 + i * 73 + 17) % 997) as f32;
                        (h - 500.0_f32) * 0.01_f32
                    };
                    scores[r * score_stride + i] = v;
                }
            }
        }
        let expected_i32 =
            ref_topk_f32_i32(&scores, n_rows, len, score_stride, top_k, index_offset);
        let expected_u32_f64: Vec<f64> = expected_i32
            .iter()
            .map(|&v| f64::from(v.cast_unsigned()))
            .collect();
        let bufs = vec![
            GuardedBufArg::input_f32(&scores),
            GuardedBufArg::output_u32(n_rows * top_k),
        ];
        let steps = vec![DispatchStep {
            symbol: "laminar_topk_f32_i32",
            buf_indices: vec![0, 1],
            scalars: vec![
                ScalarArg::U32(n_rows as u32),
                ScalarArg::U32(len as u32),
                ScalarArg::U32(score_stride as u32),
                ScalarArg::U32(top_k as u32),
                ScalarArg::U32(index_offset.cast_unsigned()),
            ],
            grid: [n_rows as u32, 1, 1],
            block: [256, 1, 1],
        }];
        let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
        results.push(evaluate_output_contract(
            "laminar_topk_f32_i32",
            case_name,
            VerifyInputSuite::PartialTileAndRingWrap,
            &backend,
            OutputElemFormat::U32,
            &expected_u32_f64,
            &out.run1[1],
            &out.run2[1],
            out.guard_corrupted,
            &VerifyContract {
                max_abs_err: 0.0,
                max_rel_l2_err: 0.0,
                guard_canary_bytes: guard,
                ..VerifyContract::default()
            },
        ));
    }

    // 38. laminar_sparse_kv_attn_sink_nvfp4 (shared packed NVFP4 KV + attention sink + -1 sentinel)
    {
        let (n_tokens, n_heads, head_dim, kv_len, max_k) =
            (2usize, 4usize, 512usize, 12usize, 6usize);
        let q = synth_bf16(
            n_tokens * n_heads * head_dim,
            TestInputSuite::NormalRandom,
            6210,
        );
        let kv_bf16 = synth_bf16(kv_len * head_dim, TestInputSuite::NormalRandom, 6211);
        let (kv_q, kv_s) = ref_quant_pack_nvfp4_b16_bf16(&kv_bf16, kv_len, head_dim);
        let topk_idxs: Vec<i32> = vec![0, 3, 5, 7, 11, -1, 1, 2, 4, -1, 9, 10];
        let topk_u32: Vec<u32> = topk_idxs.iter().map(|&v| v.cast_unsigned()).collect();
        let attn_sink = vec![-0.25_f32, 0.5, -1.0, 0.125];
        let softmax_scale = 1.0_f32 / (head_dim as f32).sqrt();
        let expected: Vec<f64> = ref_sparse_kv_attn_sink_nvfp4(
            &q,
            &kv_q,
            &kv_s,
            &topk_idxs,
            &attn_sink,
            n_tokens,
            n_heads,
            head_dim,
            kv_len,
            max_k,
            f64::from(softmax_scale),
        )
        .into_iter()
        .map(bf16_to_f64)
        .collect();
        let bufs = vec![
            GuardedBufArg::input_bf16(&q),
            GuardedBufArg::input_u8(kv_q),
            GuardedBufArg::input_u8(kv_s),
            GuardedBufArg::input_u32(&topk_u32),
            GuardedBufArg::input_f32(&attn_sink),
            GuardedBufArg::output_bf16(n_tokens * n_heads * head_dim),
        ];
        let steps = vec![DispatchStep {
            symbol: "laminar_sparse_kv_attn_sink_nvfp4",
            buf_indices: vec![0, 1, 2, 3, 4, 5],
            scalars: vec![
                ScalarArg::U32(n_tokens as u32),
                ScalarArg::U32(n_heads as u32),
                ScalarArg::U32(head_dim as u32),
                ScalarArg::U32(kv_len as u32),
                ScalarArg::U32(max_k as u32),
                ScalarArg::F32(softmax_scale),
            ],
            grid: [n_heads as u32, n_tokens as u32, 1],
            block: [128, 1, 1],
        }];
        let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
        results.push(evaluate_output_contract(
            "laminar_sparse_kv_attn_sink_nvfp4",
            "d512_k6_sink_masked",
            VerifyInputSuite::NormalRandom,
            &backend,
            OutputElemFormat::Bf16,
            &expected,
            &out.run1[5],
            &out.run2[5],
            out.guard_corrupted,
            &VerifyContract {
                max_abs_err: 0.05,
                max_rel_l2_err: 1.5e-2,
                guard_canary_bytes: guard,
                ..VerifyContract::default()
            },
        ));
    }

    // 39. laminar_quant_pack_nvfp4_b16_bf16 (block-16 E2M1 + E4M3 with 6*2^-9 floor)
    {
        let (n_rows, dim) = (4usize, 512usize);
        let mut src = synth_bf16(n_rows * dim, TestInputSuite::NormalRandom, 6215);
        // Zero out one block to verify the 6*2^-9 amax floor cleanly.
        for slot in src.iter_mut().take(16) {
            *slot = f64_to_bf16(0.0);
        }
        let (ref_q, ref_s) = ref_quant_pack_nvfp4_b16_bf16(&src, n_rows, dim);
        let bufs = vec![
            GuardedBufArg::input_bf16(&src),
            GuardedBufArg::output_u8(n_rows * (dim / 2)),
            GuardedBufArg::output_u8(n_rows * (dim / 16)),
        ];
        let steps = vec![DispatchStep {
            symbol: "laminar_quant_pack_nvfp4_b16_bf16",
            buf_indices: vec![0, 1, 2],
            scalars: vec![ScalarArg::U32(n_rows as u32), ScalarArg::U32(dim as u32)],
            grid: [n_rows as u32, 1, 1],
            block: [64, 1, 1],
        }];
        let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
        let decode_packed = |q_b: &[u8], s_b: &[u8]| -> Vec<f64> {
            let n_blk = dim / 16;
            let mut vals = Vec::with_capacity(n_rows * dim);
            for r in 0..n_rows {
                for b in 0..n_blk {
                    vals.extend_from_slice(&dequant_nvfp4_block16(
                        &q_b[r * (dim / 2) + b * 8..r * (dim / 2) + (b + 1) * 8],
                        s_b[r * n_blk + b],
                        1.0,
                    ));
                }
            }
            vals
        };
        let ref_deq = decode_packed(&ref_q, &ref_s);
        let g1_deq: Vec<f32> = decode_packed(&out.run1[1], &out.run1[2])
            .into_iter()
            .map(|v| v as f32)
            .collect();
        let g2_deq: Vec<f32> = decode_packed(&out.run2[1], &out.run2[2])
            .into_iter()
            .map(|v| v as f32)
            .collect();
        let exact_det = out.run1[1] == out.run2[1] && out.run1[2] == out.run2[2];
        let mut r = evaluate_output_contract(
            "laminar_quant_pack_nvfp4_b16_bf16",
            "rows4_d512_floor",
            VerifyInputSuite::NormalRandom,
            &backend,
            OutputElemFormat::F32,
            &ref_deq,
            &f32_slice_to_bytes(&g1_deq),
            &f32_slice_to_bytes(&g2_deq),
            out.guard_corrupted,
            &VerifyContract {
                max_abs_err: 0.05,
                max_rel_l2_err: 1e-2,
                guard_canary_bytes: guard,
                ..VerifyContract::default()
            },
        );
        if !exact_det {
            r.deterministic = false;
            r.passed = false;
            r.failure_reason = Some("nondeterministic packed nvfp4 bytes".to_owned());
        }
        results.push(r);
    }

    // 40. laminar_gemv_int8_rowwise_f32 (16-aligned T_TILE=4 + softcap AND unaligned tail)
    for &(case_name, m, n, k, out_mul, softcap) in &[
        ("m1_n37_k1040", 1usize, 37usize, 1040usize, 1.0_f32, 0.0_f32),
        (
            "m6_n32_k256_softcap",
            6usize,
            32usize,
            256usize,
            0.5_f32,
            30.0_f32,
        ),
        (
            "m2_n17_k130_tail",
            2usize,
            17usize,
            130usize,
            1.0_f32,
            0.0_f32,
        ),
    ] {
        let x = synth_bf16(m * k, TestInputSuite::NormalRandom, 6220 + k as u64);
        let weights_i8: Vec<i8> = (0..n * k)
            .map(|i| {
                let raw = ((i.wrapping_mul(37).wrapping_add(11)) % 255) as u8;
                i8::try_from(i16::from(raw) - 127).unwrap_or(0)
            })
            .collect();
        let weights_bytes: Vec<u8> = weights_i8.iter().map(|&v| v.cast_unsigned()).collect();
        let w_scale: Vec<f32> = (0..n)
            .map(|i| 0.008_f32 + 0.003_f32 * ((i % 7) as f32))
            .collect();
        let expected: Vec<f64> = ref_gemv_int8_rowwise_f32(
            &x,
            &weights_i8,
            &w_scale,
            m,
            n,
            k,
            f64::from(out_mul),
            f64::from(softcap),
        )
        .into_iter()
        .map(f64::from)
        .collect();
        let bufs = vec![
            GuardedBufArg::input_bf16(&x),
            GuardedBufArg::input_u8(weights_bytes),
            GuardedBufArg::input_f32(&w_scale),
            GuardedBufArg::output_f32(m * n),
        ];
        let steps = vec![DispatchStep {
            symbol: "laminar_gemv_int8_rowwise_f32",
            buf_indices: vec![0, 1, 2, 3],
            scalars: vec![
                ScalarArg::U32(m as u32),
                ScalarArg::U32(n as u32),
                ScalarArg::U32(k as u32),
                ScalarArg::F32(out_mul),
                ScalarArg::F32(softcap),
            ],
            grid: [(n as u32).div_ceil(4), (m as u32).div_ceil(4), 1],
            block: [128, 1, 1],
        }];
        let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
        results.push(evaluate_output_contract(
            "laminar_gemv_int8_rowwise_f32",
            case_name,
            VerifyInputSuite::PartialTileAndRingWrap,
            &backend,
            OutputElemFormat::F32,
            &expected,
            &out.run1[3],
            &out.run2[3],
            out.guard_corrupted,
            &VerifyContract {
                max_abs_err: 2e-3,
                max_rel_l2_err: 1e-3,
                guard_canary_bytes: guard,
                ..VerifyContract::default()
            },
        ));
    }

    let build_synth_absvq4d256_cb = || -> Vec<u8> { ABSVQ_4D256_CB.to_vec() };
    let build_synth_absvq4096_cb = || -> Vec<u8> { ABSVQ_8D4096_CB.to_vec() };
    let bytes_to_u16_vec = |b: &[u8]| -> Vec<u16> {
        b.as_chunks::<2>()
            .0
            .iter()
            .map(|&c| u16::from_le_bytes(c))
            .collect()
    };
    let compute_sqnr_db = |orig: &[f64], recon: &[f64]| -> f64 {
        let mut sig = 0.0_f64;
        let mut err = 0.0_f64;
        for (&a, &b) in orig.iter().zip(recon) {
            sig += a * a;
            let d = a - b;
            err += d * d;
        }
        10.0 * (sig / err.max(1e-30)).log10()
    };

    // 41. laminar_quant_nvfp4_to_absvq4d256 (H_256 FWHT + GRID=9, CD=2 + SQNR > 16 dB)
    {
        let (rows, k, rows_per_expert, group_shift) = (8usize, 512usize, 4usize, 7usize);
        let n_chunks = k / 256;
        let row_scales = k >> group_shift;
        // Build realistic Gaussian-distributed NVFP4 weights (matching absvq.rs SQNR benchmark)
        let mut st = 0x243f_6a88_85a3_08d3_u64;
        let mut next_gauss = || -> f64 {
            let mut sum = 0.0_f64;
            for _ in 0..12 {
                st ^= st << 13;
                st ^= st >> 7;
                st ^= st << 17;
                sum += ((st >> 40) as f64) * (1.0 / 16_777_216.0);
            }
            sum - 6.0
        };
        let mut src_bf16 = Vec::with_capacity(rows * k);
        for _ in 0..(rows * k) {
            src_bf16.push(f64_to_bf16(next_gauss()));
        }
        let (w_q, w_s) = ref_quant_pack_nvfp4_b16_bf16(&src_bf16, rows, k);
        let gs2 = vec![1.0_f32, 0.75_f32];
        let cb_u8 = build_synth_absvq4d256_cb();
        let (ref_codes, ref_scales) = ref_quant_nvfp4_to_absvq4d256(
            &w_q,
            &w_s,
            &gs2,
            &cb_u8,
            rows,
            k,
            rows_per_expert,
            group_shift as u32,
        );
        let ref_recon = ref_dequant_absvq4d256_f64(
            &ref_codes,
            &ref_scales,
            &cb_u8,
            rows,
            k,
            group_shift as u32,
        );
        // Compute original dequantized NVFP4 matrix for SQNR check
        let mut orig_nvfp4 = Vec::with_capacity(rows * k);
        for r in 0..rows {
            let gs = f64::from(gs2[r / rows_per_expert]);
            for b in 0..(k / 16) {
                orig_nvfp4.extend_from_slice(&dequant_nvfp4_block16(
                    &w_q[r * (k / 2) + b * 8..r * (k / 2) + (b + 1) * 8],
                    w_s[r * (k / 16) + b],
                    gs,
                ));
            }
        }
        let bufs = vec![
            GuardedBufArg::input_u8(w_q),
            GuardedBufArg::input_u8(w_s),
            GuardedBufArg::input_f32(&gs2),
            GuardedBufArg::input_u8(cb_u8.clone()),
            GuardedBufArg::output_u8(rows * n_chunks * 96),
            GuardedBufArg::output_u8(rows * row_scales * 2),
        ];
        let steps = vec![DispatchStep {
            symbol: "laminar_quant_nvfp4_to_absvq4d256",
            buf_indices: vec![0, 1, 2, 3, 4, 5],
            scalars: vec![
                ScalarArg::U32(rows as u32),
                ScalarArg::U32(k as u32),
                ScalarArg::U32(rows_per_expert as u32),
                ScalarArg::U32(group_shift as u32),
            ],
            grid: [((rows * n_chunks) as u32).div_ceil(4), 1, 1],
            block: [128, 1, 1],
        }];
        let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
        let g1_scales = bytes_to_u16_vec(&out.run1[5]);
        let g2_scales = bytes_to_u16_vec(&out.run2[5]);
        let g1_recon_f64 = ref_dequant_absvq4d256_f64(
            &out.run1[4],
            &g1_scales,
            &cb_u8,
            rows,
            k,
            group_shift as u32,
        );
        let g2_recon_f64 = ref_dequant_absvq4d256_f64(
            &out.run2[4],
            &g2_scales,
            &cb_u8,
            rows,
            k,
            group_shift as u32,
        );
        let sqnr_gpu = compute_sqnr_db(&orig_nvfp4, &g1_recon_f64);
        let sqnr_ref = compute_sqnr_db(&orig_nvfp4, &ref_recon);
        let g1_f32: Vec<f32> = g1_recon_f64.iter().map(|&v| v as f32).collect();
        let g2_f32: Vec<f32> = g2_recon_f64.iter().map(|&v| v as f32).collect();
        let exact_det = out.run1[4] == out.run2[4] && out.run1[5] == out.run2[5];
        let mut r = evaluate_output_contract(
            "laminar_quant_nvfp4_to_absvq4d256",
            "rows4_k512_g128_sqnr",
            VerifyInputSuite::NormalRandom,
            &backend,
            OutputElemFormat::F32,
            &ref_recon,
            &f32_slice_to_bytes(&g1_f32),
            &f32_slice_to_bytes(&g2_f32),
            out.guard_corrupted,
            &VerifyContract {
                max_abs_err: 0.35,
                max_rel_l2_err: 3e-2,
                guard_canary_bytes: guard,
                ..VerifyContract::default()
            },
        );
        if !exact_det {
            r.deterministic = false;
            r.passed = false;
            r.failure_reason = Some("nondeterministic absvq4d256 quant output".to_owned());
        } else if sqnr_gpu < 16.0 || (sqnr_gpu - sqnr_ref).abs() > 0.25 {
            r.passed = false;
            r.failure_reason = Some(format!(
                "AbsVQ-4D-256 SQNR check failed: gpu={sqnr_gpu:.2} dB, ref={sqnr_ref:.2} dB (need >16.0 dB)"
            ));
        }
        results.push(r);
    }

    // 42. laminar_quant_nvfp4_to_absvq4096 (H_256 FWHT + GRID=9, CD=2 + SQNR > 13 dB)
    {
        let (rows, k, rows_per_expert, group_shift) = (2usize, 512usize, 1usize, 7usize);
        let n_chunks = k / 256;
        let row_scales = k >> group_shift;
        let src_bf16 = synth_bf16(rows * k, TestInputSuite::NormalRandom, 6235);
        let (w_q, w_s) = ref_quant_pack_nvfp4_b16_bf16(&src_bf16, rows, k);
        let gs2 = vec![1.0_f32, 0.8_f32];
        let cb_u8 = build_synth_absvq4096_cb();
        let (ref_codes, ref_scales) = ref_quant_nvfp4_to_absvq4096(
            &w_q,
            &w_s,
            &gs2,
            &cb_u8,
            rows,
            k,
            rows_per_expert,
            group_shift as u32,
        );
        let ref_recon =
            ref_dequant_absvq4096_f64(&ref_codes, &ref_scales, &cb_u8, rows, k, group_shift as u32);
        let mut orig_nvfp4 = Vec::with_capacity(rows * k);
        for r in 0..rows {
            let gs = f64::from(gs2[r / rows_per_expert]);
            for b in 0..(k / 16) {
                orig_nvfp4.extend_from_slice(&dequant_nvfp4_block16(
                    &w_q[r * (k / 2) + b * 8..r * (k / 2) + (b + 1) * 8],
                    w_s[r * (k / 16) + b],
                    gs,
                ));
            }
        }
        let bufs = vec![
            GuardedBufArg::input_u8(w_q),
            GuardedBufArg::input_u8(w_s),
            GuardedBufArg::input_f32(&gs2),
            GuardedBufArg::input_u8(cb_u8.clone()),
            GuardedBufArg::output_u8(rows * n_chunks * 80),
            GuardedBufArg::output_u8(rows * row_scales * 2),
        ];
        let steps = vec![DispatchStep {
            symbol: "laminar_quant_nvfp4_to_absvq4096",
            buf_indices: vec![0, 1, 2, 3, 4, 5],
            scalars: vec![
                ScalarArg::U32(rows as u32),
                ScalarArg::U32(k as u32),
                ScalarArg::U32(rows_per_expert as u32),
                ScalarArg::U32(group_shift as u32),
            ],
            grid: [((rows * n_chunks) as u32).div_ceil(4), 1, 1],
            block: [128, 1, 1],
        }];
        let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
        let g1_scales = bytes_to_u16_vec(&out.run1[5]);
        let g2_scales = bytes_to_u16_vec(&out.run2[5]);
        let g1_recon_f64 = ref_dequant_absvq4096_f64(
            &out.run1[4],
            &g1_scales,
            &cb_u8,
            rows,
            k,
            group_shift as u32,
        );
        let g2_recon_f64 = ref_dequant_absvq4096_f64(
            &out.run2[4],
            &g2_scales,
            &cb_u8,
            rows,
            k,
            group_shift as u32,
        );
        let sqnr_gpu = compute_sqnr_db(&orig_nvfp4, &g1_recon_f64);
        let sqnr_ref = compute_sqnr_db(&orig_nvfp4, &ref_recon);
        let g1_f32: Vec<f32> = g1_recon_f64.iter().map(|&v| v as f32).collect();
        let g2_f32: Vec<f32> = g2_recon_f64.iter().map(|&v| v as f32).collect();
        let exact_det = out.run1[4] == out.run2[4] && out.run1[5] == out.run2[5];
        let mut r = evaluate_output_contract(
            "laminar_quant_nvfp4_to_absvq4096",
            "rows2_k512_g128_sqnr",
            VerifyInputSuite::NormalRandom,
            &backend,
            OutputElemFormat::F32,
            &ref_recon,
            &f32_slice_to_bytes(&g1_f32),
            &f32_slice_to_bytes(&g2_f32),
            out.guard_corrupted,
            &VerifyContract {
                max_abs_err: 0.45,
                max_rel_l2_err: 4e-2,
                guard_canary_bytes: guard,
                ..VerifyContract::default()
            },
        );
        if !exact_det {
            r.deterministic = false;
            r.passed = false;
            r.failure_reason = Some("nondeterministic absvq4096 quant output".to_owned());
        } else if sqnr_gpu < 13.0 || (sqnr_gpu - sqnr_ref).abs() > 0.25 {
            r.passed = false;
            r.failure_reason = Some(format!(
                "AbsVQ-8D-4096 SQNR check failed: gpu={sqnr_gpu:.2} dB, ref={sqnr_ref:.2} dB (need >13.0 dB)"
            ));
        }
        results.push(r);
    }

    // 43. laminar_quant_nvfp4_to_absvq8d256 (H_256 FWHT + GRID=9, CD=2 + SQNR > 9.5 dB, g256)
    {
        let (rows, k, rows_per_expert, group_shift) = (4usize, 512usize, 2usize, 8usize);
        let n_chunks = k / 256;
        let row_scales = k >> group_shift;
        let src_bf16 = synth_bf16(rows * k, TestInputSuite::NormalRandom, 6236);
        let (w_q, w_s) = ref_quant_pack_nvfp4_b16_bf16(&src_bf16, rows, k);
        let gs2 = vec![1.0_f32, 0.85_f32];
        let cb_u8 = ABSVQ_8D256_CB.to_vec();
        let (ref_codes, ref_scales) = ref_quant_nvfp4_to_absvq8d256(
            &w_q,
            &w_s,
            &gs2,
            &cb_u8,
            rows,
            k,
            rows_per_expert,
            group_shift as u32,
        );
        let ref_recon = ref_dequant_absvq8d256_f64(
            &ref_codes,
            &ref_scales,
            &cb_u8,
            rows,
            k,
            group_shift as u32,
        );
        let mut orig_nvfp4 = Vec::with_capacity(rows * k);
        for r in 0..rows {
            let gs = f64::from(gs2[r / rows_per_expert]);
            for b in 0..(k / 16) {
                orig_nvfp4.extend_from_slice(&dequant_nvfp4_block16(
                    &w_q[r * (k / 2) + b * 8..r * (k / 2) + (b + 1) * 8],
                    w_s[r * (k / 16) + b],
                    gs,
                ));
            }
        }
        let bufs = vec![
            GuardedBufArg::input_u8(w_q),
            GuardedBufArg::input_u8(w_s),
            GuardedBufArg::input_f32(&gs2),
            GuardedBufArg::input_u8(cb_u8.clone()),
            GuardedBufArg::output_u8(rows * n_chunks * 64),
            GuardedBufArg::output_u8(rows * row_scales * 2),
        ];
        let steps = vec![DispatchStep {
            symbol: "laminar_quant_nvfp4_to_absvq8d256",
            buf_indices: vec![0, 1, 2, 3, 4, 5],
            scalars: vec![
                ScalarArg::U32(rows as u32),
                ScalarArg::U32(k as u32),
                ScalarArg::U32(rows_per_expert as u32),
                ScalarArg::U32(group_shift as u32),
            ],
            grid: [((rows * n_chunks) as u32).div_ceil(4), 1, 1],
            block: [128, 1, 1],
        }];
        let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
        let g1_scales = bytes_to_u16_vec(&out.run1[5]);
        let g2_scales = bytes_to_u16_vec(&out.run2[5]);
        let g1_recon_f64 = ref_dequant_absvq8d256_f64(
            &out.run1[4],
            &g1_scales,
            &cb_u8,
            rows,
            k,
            group_shift as u32,
        );
        let g2_recon_f64 = ref_dequant_absvq8d256_f64(
            &out.run2[4],
            &g2_scales,
            &cb_u8,
            rows,
            k,
            group_shift as u32,
        );
        let sqnr_gpu = compute_sqnr_db(&orig_nvfp4, &g1_recon_f64);
        let sqnr_ref = compute_sqnr_db(&orig_nvfp4, &ref_recon);
        let g1_f32: Vec<f32> = g1_recon_f64.iter().map(|&v| v as f32).collect();
        let g2_f32: Vec<f32> = g2_recon_f64.iter().map(|&v| v as f32).collect();
        let exact_det = out.run1[4] == out.run2[4] && out.run1[5] == out.run2[5];
        let mut r = evaluate_output_contract(
            "laminar_quant_nvfp4_to_absvq8d256",
            "rows4_k512_g256_sqnr",
            VerifyInputSuite::NormalRandom,
            &backend,
            OutputElemFormat::F32,
            &ref_recon,
            &f32_slice_to_bytes(&g1_f32),
            &f32_slice_to_bytes(&g2_f32),
            out.guard_corrupted,
            &VerifyContract {
                max_abs_err: 0.45,
                max_rel_l2_err: 5e-2,
                guard_canary_bytes: guard,
                ..VerifyContract::default()
            },
        );
        if !exact_det {
            r.deterministic = false;
            r.passed = false;
            r.failure_reason = Some("nondeterministic absvq8d256 quant output".to_owned());
        } else if sqnr_gpu < 9.5 || (sqnr_gpu - sqnr_ref).abs() > 0.25 {
            r.passed = false;
            r.failure_reason = Some(format!(
                "AbsVQ-8D-256 SQNR check failed: gpu={sqnr_gpu:.2} dB, ref={sqnr_ref:.2} dB (need >9.5 dB)"
            ));
        }
        results.push(r);
    }

    // 44. laminar_quant_nvfp4_to_absvq8d16 (H_256 FWHT + GRID=9, CD=2 + SQNR > 6.5 dB, g256)
    {
        let (rows, k, rows_per_expert, group_shift) = (4usize, 512usize, 2usize, 8usize);
        let n_chunks = k / 256;
        let row_scales = k >> group_shift;
        let src_bf16 = synth_bf16(rows * k, TestInputSuite::NormalRandom, 6237);
        let (w_q, w_s) = ref_quant_pack_nvfp4_b16_bf16(&src_bf16, rows, k);
        let gs2 = vec![1.0_f32, 0.9_f32];
        let cb_u8 = ABSVQ_8D16_CB.to_vec();
        let (ref_codes, ref_scales) = ref_quant_nvfp4_to_absvq8d16(
            &w_q,
            &w_s,
            &gs2,
            &cb_u8,
            rows,
            k,
            rows_per_expert,
            group_shift as u32,
        );
        let ref_recon =
            ref_dequant_absvq8d16_f64(&ref_codes, &ref_scales, &cb_u8, rows, k, group_shift as u32);
        let mut orig_nvfp4 = Vec::with_capacity(rows * k);
        for r in 0..rows {
            let gs = f64::from(gs2[r / rows_per_expert]);
            for b in 0..(k / 16) {
                orig_nvfp4.extend_from_slice(&dequant_nvfp4_block16(
                    &w_q[r * (k / 2) + b * 8..r * (k / 2) + (b + 1) * 8],
                    w_s[r * (k / 16) + b],
                    gs,
                ));
            }
        }
        let bufs = vec![
            GuardedBufArg::input_u8(w_q),
            GuardedBufArg::input_u8(w_s),
            GuardedBufArg::input_f32(&gs2),
            GuardedBufArg::input_u8(cb_u8.clone()),
            GuardedBufArg::output_u8(rows * n_chunks * 48),
            GuardedBufArg::output_u8(rows * row_scales * 2),
        ];
        let steps = vec![DispatchStep {
            symbol: "laminar_quant_nvfp4_to_absvq8d16",
            buf_indices: vec![0, 1, 2, 3, 4, 5],
            scalars: vec![
                ScalarArg::U32(rows as u32),
                ScalarArg::U32(k as u32),
                ScalarArg::U32(rows_per_expert as u32),
                ScalarArg::U32(group_shift as u32),
            ],
            grid: [((rows * n_chunks) as u32).div_ceil(4), 1, 1],
            block: [128, 1, 1],
        }];
        let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
        let g1_scales = bytes_to_u16_vec(&out.run1[5]);
        let g2_scales = bytes_to_u16_vec(&out.run2[5]);
        let g1_recon_f64 = ref_dequant_absvq8d16_f64(
            &out.run1[4],
            &g1_scales,
            &cb_u8,
            rows,
            k,
            group_shift as u32,
        );
        let g2_recon_f64 = ref_dequant_absvq8d16_f64(
            &out.run2[4],
            &g2_scales,
            &cb_u8,
            rows,
            k,
            group_shift as u32,
        );
        let sqnr_gpu = compute_sqnr_db(&orig_nvfp4, &g1_recon_f64);
        let sqnr_ref = compute_sqnr_db(&orig_nvfp4, &ref_recon);
        let g1_f32: Vec<f32> = g1_recon_f64.iter().map(|&v| v as f32).collect();
        let g2_f32: Vec<f32> = g2_recon_f64.iter().map(|&v| v as f32).collect();
        let exact_det = out.run1[4] == out.run2[4] && out.run1[5] == out.run2[5];
        let mut r = evaluate_output_contract(
            "laminar_quant_nvfp4_to_absvq8d16",
            "rows4_k512_g256_sqnr",
            VerifyInputSuite::NormalRandom,
            &backend,
            OutputElemFormat::F32,
            &ref_recon,
            &f32_slice_to_bytes(&g1_f32),
            &f32_slice_to_bytes(&g2_f32),
            out.guard_corrupted,
            &VerifyContract {
                max_abs_err: 0.50,
                max_rel_l2_err: 5e-2,
                guard_canary_bytes: guard,
                ..VerifyContract::default()
            },
        );
        if !exact_det {
            r.deterministic = false;
            r.passed = false;
            r.failure_reason = Some("nondeterministic absvq8d16 quant output".to_owned());
        } else if sqnr_gpu < 6.5 || (sqnr_gpu - sqnr_ref).abs() > 0.25 {
            r.passed = false;
            r.failure_reason = Some(format!(
                "AbsVQ-8D-16 SQNR check failed: gpu={sqnr_gpu:.2} dB, ref={sqnr_ref:.2} dB (need >6.5 dB)"
            ));
        }
        results.push(r);
    }

    // 45-52. Canonical AbsVQ-8D-256 (64 B/chunk) & AbsVQ-8D-16 (48 B/chunk) MoE kernels
    // (non-CSR & CSR Gate+Up+SwiGLU and W2+Combine, round-trip encoded via ref_quant_nvfp4_to_absvq8d{256,16}
    //  using the real ABSVQ_8D256_CB / ABSVQ_8D16_CB codebooks across g128/g256, multi-burst chunks,
    //  partial-CTA N=13/D=13, >12 chunk streaming fallback, and CSR pre_rotated=0/1).
    for &(is_8d16, gu_sym, w2_sym, gu_csr_sym, w2_csr_sym) in &[
        (
            false,
            "laminar_moe_absvq8d256_gate_up_swiglu",
            "laminar_moe_absvq8d256_w2_combine",
            "laminar_moe_absvq8d256_gate_up_swiglu_csr",
            "laminar_moe_absvq8d256_w2_combine_csr",
        ),
        (
            true,
            "laminar_moe_absvq8d16_gate_up_swiglu",
            "laminar_moe_absvq8d16_w2_combine",
            "laminar_moe_absvq8d16_gate_up_swiglu_csr",
            "laminar_moe_absvq8d16_w2_combine_csr",
        ),
    ] {
        let cb_u8: Vec<u8> = if is_8d16 {
            ABSVQ_8D16_CB.to_vec()
        } else {
            ABSVQ_8D256_CB.to_vec()
        };
        let u16_to_bytes =
            |s: &[u16]| -> Vec<u8> { s.iter().flat_map(|v| v.to_le_bytes()).collect() };
        let synth_nvfp4_and_encode = |rows: usize,
                                      k: usize,
                                      rpe: usize,
                                      group_shift: u32,
                                      seed: u64|
         -> (Vec<u8>, Vec<u16>) {
            let mut st = seed;
            let mut next_u8 = || -> u8 {
                st ^= st << 13;
                st ^= st >> 7;
                st ^= st << 17;
                (st & 0xFF) as u8
            };
            let w_q: Vec<u8> = (0..rows * (k / 2)).map(|_| next_u8()).collect();
            let w_s: Vec<u8> = (0..rows * (k / 16))
                .map(|i| 0x20u8 + ((i * 7 + (next_u8() as usize)) % 24) as u8)
                .collect();
            let n_exp = rows.div_ceil(rpe).max(1);
            let gs2: Vec<f32> = (0..n_exp).map(|e| 0.08 + 0.015 * (e as f32)).collect();
            if is_8d16 {
                ref_quant_nvfp4_to_absvq8d16(&w_q, &w_s, &gs2, &cb_u8, rows, k, rpe, group_shift)
            } else {
                ref_quant_nvfp4_to_absvq8d256(&w_q, &w_s, &gs2, &cb_u8, rows, k, rpe, group_shift)
            }
        };

        // Non-CSR Gate+Up+SwiGLU: unclamped, clamped, multi-burst 9 chunks (2304), 11 chunks (2816) + partial CTA
        for &(case_name, hidden_dim, inter_dim, group_shift, swiglu_limit) in &[
            ("h256_g128_unclamped", 256usize, 12usize, 7usize, 0.0_f32),
            ("h256_g256_clamped7", 256usize, 12usize, 8usize, 7.0_f32),
            (
                "h2304_n13_g256_clamped7",
                2304usize,
                13usize,
                8usize,
                7.0_f32,
            ),
            (
                "h2816_n13_g128_clamped7",
                2816usize,
                13usize,
                7usize,
                7.0_f32,
            ),
        ] {
            let (num_tokens, num_experts, topk) = (2usize, 4usize, 2usize);
            let x = synth_bf16(num_tokens * hidden_dim, TestInputSuite::NormalRandom, 7101);
            let topk_ids = vec![1u32, 3, 2, 0];
            let (w_gate_q, w_gate_s) = synth_nvfp4_and_encode(
                num_experts * inter_dim,
                hidden_dim,
                inter_dim,
                group_shift as u32,
                0xA511_u64.wrapping_add(hidden_dim as u64),
            );
            let (w_up_q, w_up_s) = synth_nvfp4_and_encode(
                num_experts * inter_dim,
                hidden_dim,
                inter_dim,
                group_shift as u32,
                0xB723_u64.wrapping_add(hidden_dim as u64),
            );
            let expected: Vec<f64> = if is_8d16 {
                ref_moe_absvq8d16_gate_up_swiglu(
                    &x,
                    &topk_ids,
                    &w_gate_q,
                    &w_gate_s,
                    &w_up_q,
                    &w_up_s,
                    &cb_u8,
                    num_tokens,
                    topk,
                    hidden_dim,
                    inter_dim,
                    group_shift,
                    f64::from(swiglu_limit),
                )
            } else {
                ref_moe_absvq8d256_gate_up_swiglu(
                    &x,
                    &topk_ids,
                    &w_gate_q,
                    &w_gate_s,
                    &w_up_q,
                    &w_up_s,
                    &cb_u8,
                    num_tokens,
                    topk,
                    hidden_dim,
                    inter_dim,
                    group_shift,
                    f64::from(swiglu_limit),
                )
            }
            .into_iter()
            .map(bf16_to_f64)
            .collect();
            let bufs = vec![
                GuardedBufArg::input_bf16(&x),
                GuardedBufArg::input_u32(&topk_ids),
                GuardedBufArg::input_u8(w_gate_q),
                GuardedBufArg::input_u8(u16_to_bytes(&w_gate_s)),
                GuardedBufArg::input_u8(w_up_q),
                GuardedBufArg::input_u8(u16_to_bytes(&w_up_s)),
                GuardedBufArg::input_u8(cb_u8.clone()),
                GuardedBufArg::output_bf16(num_tokens * topk * inter_dim),
            ];
            let steps = vec![DispatchStep {
                symbol: gu_sym,
                buf_indices: vec![0, 1, 2, 3, 4, 5, 6, 7],
                scalars: vec![
                    ScalarArg::U32(num_tokens as u32),
                    ScalarArg::U32(topk as u32),
                    ScalarArg::U32(hidden_dim as u32),
                    ScalarArg::U32(inter_dim as u32),
                    ScalarArg::U32(group_shift as u32),
                    ScalarArg::F32(swiglu_limit),
                ],
                grid: [
                    (inter_dim as u32).div_ceil(4),
                    topk as u32,
                    num_tokens as u32,
                ],
                block: [128, 1, 1],
            }];
            let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
            results.push(evaluate_output_contract(
                gu_sym,
                case_name,
                VerifyInputSuite::NormalRandom,
                &backend,
                OutputElemFormat::Bf16,
                &expected,
                &out.run1[7],
                &out.run2[7],
                out.guard_corrupted,
                &VerifyContract {
                    max_abs_err: 0.25,
                    max_rel_l2_err: 1.5e-2,
                    guard_canary_bytes: guard,
                    ..VerifyContract::default()
                },
            ));
        }

        // Non-CSR W2+Combine: 1-chunk, 9-chunk (<=12 SMEM cache), 13-chunk (>12 streaming fallback)
        for &(case_name, latent_dim, hidden_dim, group_shift) in &[
            ("h256_d12_g128", 12usize, 256usize, 7usize),
            ("h2304_d13_g256", 13usize, 2304usize, 8usize),
            ("h3328_d13_g256", 13usize, 3328usize, 8usize),
        ] {
            let (num_tokens, num_experts, topk) = (2usize, 4usize, 2usize);
            let eh = synth_bf16(
                num_tokens * topk * hidden_dim,
                TestInputSuite::NormalRandom,
                7105,
            );
            let topk_ids = vec![2u32, 0, 3, 1];
            let topk_weights = vec![0.6_f32, 0.4, 0.35, 0.65];
            let (w2_q, w2_s) = synth_nvfp4_and_encode(
                num_experts * latent_dim,
                hidden_dim,
                latent_dim,
                group_shift as u32,
                0xC937_u64.wrapping_add(hidden_dim as u64),
            );
            let expected: Vec<f64> = if is_8d16 {
                ref_moe_absvq8d16_w2_combine(
                    &eh,
                    &topk_ids,
                    &topk_weights,
                    &w2_q,
                    &w2_s,
                    &cb_u8,
                    num_tokens,
                    topk,
                    latent_dim,
                    hidden_dim,
                    group_shift,
                )
            } else {
                ref_moe_absvq8d256_w2_combine(
                    &eh,
                    &topk_ids,
                    &topk_weights,
                    &w2_q,
                    &w2_s,
                    &cb_u8,
                    num_tokens,
                    topk,
                    latent_dim,
                    hidden_dim,
                    group_shift,
                )
            }
            .into_iter()
            .map(bf16_to_f64)
            .collect();
            let bufs = vec![
                GuardedBufArg::input_bf16(&eh),
                GuardedBufArg::input_u32(&topk_ids),
                GuardedBufArg::input_f32(&topk_weights),
                GuardedBufArg::input_u8(w2_q),
                GuardedBufArg::input_u8(u16_to_bytes(&w2_s)),
                GuardedBufArg::input_u8(cb_u8.clone()),
                GuardedBufArg::output_bf16(num_tokens * latent_dim),
            ];
            let steps = vec![DispatchStep {
                symbol: w2_sym,
                buf_indices: vec![0, 1, 2, 3, 4, 5, 6],
                scalars: vec![
                    ScalarArg::U32(num_tokens as u32),
                    ScalarArg::U32(topk as u32),
                    ScalarArg::U32(latent_dim as u32),
                    ScalarArg::U32(hidden_dim as u32),
                    ScalarArg::U32(group_shift as u32),
                ],
                grid: [(latent_dim as u32).div_ceil(4), num_tokens as u32, 1],
                block: [128, 1, 1],
            }];
            let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
            results.push(evaluate_output_contract(
                w2_sym,
                case_name,
                VerifyInputSuite::NormalRandom,
                &backend,
                OutputElemFormat::Bf16,
                &expected,
                &out.run1[6],
                &out.run2[6],
                out.guard_corrupted,
                &VerifyContract {
                    max_abs_err: 0.12,
                    max_rel_l2_err: 1.5e-2,
                    guard_canary_bytes: guard,
                    ..VerifyContract::default()
                },
            ));
        }

        // CSR Gate+Up+SwiGLU and W2+Combine (pre_rotated = 0 & 1, 1-chunk & 9-chunk & 13-chunk, partial CTA)
        for &(dim_tag, hidden_dim, inter_dim, latent_dim, group_shift) in &[
            ("h256_g128", 256usize, 12usize, 12usize, 7usize),
            ("h2304_n13_g256", 2304usize, 13usize, 13usize, 8usize),
            ("h3328_n13_g256", 3328usize, 13usize, 13usize, 8usize),
        ] {
            let x = synth_bf16(
                csr_num_tokens * hidden_dim,
                TestInputSuite::NormalRandom,
                7200,
            );
            let eh = synth_bf16(
                csr_num_tokens * csr_topk * hidden_dim,
                TestInputSuite::NormalRandom,
                7201,
            );
            let (w_gate_q, w_gate_s) = synth_nvfp4_and_encode(
                csr_num_experts * inter_dim,
                hidden_dim,
                inter_dim,
                group_shift as u32,
                0xD111_u64.wrapping_add(hidden_dim as u64),
            );
            let (w_up_q, w_up_s) = synth_nvfp4_and_encode(
                csr_num_experts * inter_dim,
                hidden_dim,
                inter_dim,
                group_shift as u32,
                0xE222_u64.wrapping_add(hidden_dim as u64),
            );
            let (w2_q, w2_s) = synth_nvfp4_and_encode(
                csr_num_experts * latent_dim,
                hidden_dim,
                latent_dim,
                group_shift as u32,
                0xF333_u64.wrapping_add(hidden_dim as u64),
            );
            for &(rot_tag, pre_rot) in &[("csr_rot0", 0u32), ("csr_prerot1", 1u32)] {
                let case_name = format!("{dim_tag}_{rot_tag}");
                let expected_gu: Vec<f64> = if is_8d16 {
                    ref_moe_absvq8d16_gate_up_swiglu_csr(
                        &x,
                        &csr_ue,
                        &csr_off,
                        &csr_sts,
                        csr_nu as usize,
                        &w_gate_q,
                        &w_gate_s,
                        &w_up_q,
                        &w_up_s,
                        &cb_u8,
                        csr_num_tokens,
                        csr_topk,
                        hidden_dim,
                        inter_dim,
                        group_shift as u32,
                        7.0_f32,
                        pre_rot != 0,
                    )
                } else {
                    ref_moe_absvq8d256_gate_up_swiglu_csr(
                        &x,
                        &csr_ue,
                        &csr_off,
                        &csr_sts,
                        csr_nu as usize,
                        &w_gate_q,
                        &w_gate_s,
                        &w_up_q,
                        &w_up_s,
                        &cb_u8,
                        csr_num_tokens,
                        csr_topk,
                        hidden_dim,
                        inter_dim,
                        group_shift as u32,
                        7.0_f32,
                        pre_rot != 0,
                    )
                }
                .into_iter()
                .map(bf16_to_f64)
                .collect();
                let bufs_gu = vec![
                    GuardedBufArg::input_bf16(&x),
                    GuardedBufArg::input_u32(&csr_ue),
                    GuardedBufArg::input_u32(&csr_off),
                    GuardedBufArg::input_u32(&csr_sts),
                    GuardedBufArg::input_u32(&csr_nu_vec),
                    GuardedBufArg::input_u8(w_gate_q.clone()),
                    GuardedBufArg::input_u8(u16_to_bytes(&w_gate_s)),
                    GuardedBufArg::input_u8(w_up_q.clone()),
                    GuardedBufArg::input_u8(u16_to_bytes(&w_up_s)),
                    GuardedBufArg::input_u8(cb_u8.clone()),
                    GuardedBufArg::output_bf16(csr_num_tokens * csr_topk * inter_dim),
                ];
                let steps_gu = vec![DispatchStep {
                    symbol: gu_csr_sym,
                    buf_indices: vec![0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
                    scalars: vec![
                        ScalarArg::U32(csr_num_tokens as u32),
                        ScalarArg::U32(csr_topk as u32),
                        ScalarArg::U32(hidden_dim as u32),
                        ScalarArg::U32(inter_dim as u32),
                        ScalarArg::U32(group_shift as u32),
                        ScalarArg::F32(7.0),
                        ScalarArg::U32(pre_rot),
                    ],
                    grid: [(inter_dim as u32).div_ceil(4), csr_max_unique, 1],
                    block: [128, 1, 1],
                }];
                let out_gu = exec.run_guarded_twice(&bufs_gu, &steps_gu, guard)?;
                results.push(evaluate_output_contract(
                    gu_csr_sym,
                    &case_name,
                    VerifyInputSuite::PartialTileAndRingWrap,
                    &backend,
                    OutputElemFormat::Bf16,
                    &expected_gu,
                    &out_gu.run1[10],
                    &out_gu.run2[10],
                    out_gu.guard_corrupted,
                    &VerifyContract {
                        max_abs_err: 0.25,
                        max_rel_l2_err: 1.5e-2,
                        guard_canary_bytes: guard,
                        ..VerifyContract::default()
                    },
                ));

                let expected_w2: Vec<f64> = if is_8d16 {
                    ref_moe_absvq8d16_w2_combine_csr(
                        &eh,
                        &csr_weights,
                        &csr_ue,
                        &csr_off,
                        &csr_sts,
                        csr_nu as usize,
                        &w2_q,
                        &w2_s,
                        &cb_u8,
                        csr_num_tokens,
                        csr_topk,
                        latent_dim,
                        hidden_dim,
                        group_shift as u32,
                        pre_rot != 0,
                    )
                } else {
                    ref_moe_absvq8d256_w2_combine_csr(
                        &eh,
                        &csr_weights,
                        &csr_ue,
                        &csr_off,
                        &csr_sts,
                        csr_nu as usize,
                        &w2_q,
                        &w2_s,
                        &cb_u8,
                        csr_num_tokens,
                        csr_topk,
                        latent_dim,
                        hidden_dim,
                        group_shift as u32,
                        pre_rot != 0,
                    )
                }
                .into_iter()
                .map(bf16_to_f64)
                .collect();
                let bufs_w2 = vec![
                    GuardedBufArg::input_bf16(&eh),
                    GuardedBufArg::input_f32(&csr_weights),
                    GuardedBufArg::input_u32(&csr_ue),
                    GuardedBufArg::input_u32(&csr_off),
                    GuardedBufArg::input_u32(&csr_sts),
                    GuardedBufArg::input_u32(&csr_nu_vec),
                    GuardedBufArg::input_u8(w2_q.clone()),
                    GuardedBufArg::input_u8(u16_to_bytes(&w2_s)),
                    GuardedBufArg::input_u8(cb_u8.clone()),
                    GuardedBufArg::output_bf16(csr_num_tokens * latent_dim),
                ];
                let steps_w2 = vec![DispatchStep {
                    symbol: w2_csr_sym,
                    buf_indices: vec![0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
                    scalars: vec![
                        ScalarArg::U32(csr_num_tokens as u32),
                        ScalarArg::U32(csr_topk as u32),
                        ScalarArg::U32(latent_dim as u32),
                        ScalarArg::U32(hidden_dim as u32),
                        ScalarArg::U32(group_shift as u32),
                        ScalarArg::U32(pre_rot),
                    ],
                    grid: [
                        (latent_dim as u32).div_ceil(4),
                        (csr_num_tokens as u32).div_ceil(8),
                        1,
                    ],
                    block: [128, 1, 1],
                }];
                let out_w2 = exec.run_guarded_twice(&bufs_w2, &steps_w2, guard)?;
                results.push(evaluate_output_contract(
                    w2_csr_sym,
                    &case_name,
                    VerifyInputSuite::PartialTileAndRingWrap,
                    &backend,
                    OutputElemFormat::Bf16,
                    &expected_w2,
                    &out_w2.run1[9],
                    &out_w2.run2[9],
                    out_w2.guard_corrupted,
                    &VerifyContract {
                        max_abs_err: 0.12,
                        max_rel_l2_err: 1.5e-2,
                        guard_canary_bytes: guard,
                        ..VerifyContract::default()
                    },
                ));
            }
        }
    }

    Ok(())
}

/// Validates any user-provided `.lam` files via the parser and static CTA SMEM barrier-epoch
/// race verifier ([`verify_program_memory_model`]), recording one contract result per file.
fn verify_extra_lam_files(
    lam_files: &[PathBuf],
    backend: &str,
    results: &mut Vec<VerifyCaseResult>,
) -> anyhow::Result<()> {
    for path in lam_files {
        let programs = parse_lam_module_with_imports(path)
            .with_context(|| format!("failed to parse .lam file {}", path.display()))?
            .kernels;
        let mut races = Vec::new();
        for p in &programs {
            if let Err(found) = verify_program_memory_model(p) {
                for r in found {
                    races.push(format!("{}: {r:?}", p.name));
                }
            }
        }
        let passed = races.is_empty();
        let file_label = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("custom.lam")
            .to_owned();
        results.push(VerifyCaseResult {
            kernel: file_label,
            case_name: format!("static_smem_model_{}k", programs.len()),
            suite_tag: VerifyInputSuite::NormalRandom,
            backend: format!("{backend}+static"),
            num_elements: programs.len(),
            max_abs_err: 0.0,
            rel_l2_err: 0.0,
            nonfinite_count: 0,
            guard_corrupted: false,
            deterministic: true,
            passed,
            failure_reason: if passed { None } else { Some(races.join("; ")) },
        });
    }
    Ok(())
}

/// Runs live GPU contract verification across all selected canonical kernel suites (plus optional
/// static `.lam` memory-model checks) and returns a structured [`VerifyReport`].
pub fn verify_canonical_contracts(cfg: &VerifyConfig) -> anyhow::Result<VerifyReport> {
    ensure!(
        cfg.guard_canary_bytes >= 64 && cfg.guard_canary_bytes.is_multiple_of(4),
        "guard_canary_bytes must be a multiple of 4 and >= 64"
    );
    let mut exec = GpuExecutor::open(cfg)?;
    let target = exec.label().to_owned();
    let device_name = exec.device_name().to_owned();
    let mut results = Vec::new();

    if cfg.suite.includes_norm() {
        verify_norm_suite(&mut exec, cfg, &mut results)?;
    }
    if cfg.suite.includes_gemm() {
        verify_gemm_suite(&mut exec, cfg, &mut results)?;
    }
    if cfg.suite.includes_attn() {
        verify_attn_suite(&mut exec, cfg, &mut results)?;
    }
    if cfg.suite.includes_moe() {
        verify_moe_suite(&mut exec, cfg, &mut results)?;
    }
    if cfg.suite.includes_dflash() {
        verify_dflash_suite(&mut exec, cfg, &mut results)?;
    }
    if cfg.suite.includes_mamba() {
        verify_mamba_suite(&mut exec, cfg, &mut results)?;
    }
    if cfg.suite.includes_frontier() {
        verify_frontier_suite(&mut exec, cfg, &mut results)?;
    }
    if !cfg.lam_files.is_empty() {
        verify_extra_lam_files(&cfg.lam_files, &target, &mut results)?;
    }

    let total = results.len();
    let passed_count = results.iter().filter(|r| r.passed).count();
    let failed_count = total - passed_count;
    Ok(VerifyReport {
        target,
        device_name,
        sanitized: cfg.sanitize,
        total,
        passed_count,
        failed_count,
        passed: failed_count == 0,
        results,
    })
}

/// Convenience helper for testing the live harness's `qNaN` guard-canary packing on a host byte
/// slice without requiring a GPU device.
#[must_use]
pub fn pack_with_qnan_canary(
    logical: &[u8],
    guard_bytes: usize,
    pattern: GuardCanaryPattern,
) -> Vec<u8> {
    let mut out = vec![0u8; logical.len() + guard_bytes];
    out[..logical.len()].copy_from_slice(logical);
    fill_qnan_canary(&mut out[logical.len()..], pattern);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn negative_self_test_catches_injected_oob_canary_write() {
        let logical_vals: Vec<u16> = [1.0, -2.0, 3.5, 0.25]
            .into_iter()
            .map(f64_to_bf16)
            .collect();
        let logical_bytes = bf16_slice_to_bytes(&logical_vals);
        let mut guarded = pack_with_qnan_canary(&logical_bytes, 256, GuardCanaryPattern::Bf16QNaN);
        assert!(verify_qnan_canary_intact(
            &guarded[logical_bytes.len()..],
            GuardCanaryPattern::Bf16QNaN
        ));

        // Inject a 1-byte OOB write into the guard canary tail!
        guarded[logical_bytes.len() + 7] ^= 0x01;
        let corrupted = !verify_qnan_canary_intact(
            &guarded[logical_bytes.len()..],
            GuardCanaryPattern::Bf16QNaN,
        );
        assert!(corrupted, "canary check must detect injected OOB write");

        let expected = bf16_vec_to_f64(&logical_vals);
        let contract = VerifyContract::default();
        let res = evaluate_output_contract(
            "injected_oob_kernel",
            "oob_write_negative_test",
            VerifyInputSuite::PartialTileAndRingWrap,
            "self-test",
            OutputElemFormat::Bf16,
            &expected,
            &logical_bytes,
            &logical_bytes,
            corrupted,
            &contract,
        );
        assert!(!res.passed, "verifier must FAIL on OOB canary corruption");
        assert!(res.guard_corrupted);
        assert!(
            res.failure_reason
                .as_deref()
                .unwrap_or("")
                .contains("guard canary corrupted")
        );
    }

    #[test]
    fn negative_self_test_catches_injected_qnan_in_output() {
        let expected = vec![1.0_f64, -0.5, 2.0, 0.25];
        let mut gpu_vals: Vec<u16> = expected.iter().copied().map(f64_to_bf16).collect();
        // Inject 0x7FC0 BF16 qNaN (as produced by 0.0 * NaN from an OOB read!).
        gpu_vals[2] = BF16_QNAN_BITS;
        let bytes = bf16_slice_to_bytes(&gpu_vals);
        let contract = VerifyContract::default();
        let res = evaluate_output_contract(
            "injected_nan_kernel",
            "qnan_negative_test",
            VerifyInputSuite::ScaleRescaleStress,
            "self-test",
            OutputElemFormat::Bf16,
            &expected,
            &bytes,
            &bytes,
            false,
            &contract,
        );
        assert!(!res.passed, "verifier must FAIL on injected NaN");
        assert_eq!(res.nonfinite_count, 1);
        assert!(
            res.failure_reason
                .as_deref()
                .unwrap_or("")
                .contains("non-finite")
        );
    }

    #[test]
    fn negative_self_test_catches_injected_accuracy_bug_and_nondeterminism() {
        let expected = vec![1.0_f64, 2.0, 3.0, 4.0];
        let mut gpu_run1: Vec<u16> = expected.iter().copied().map(f64_to_bf16).collect();
        // Inject an accuracy drift exceeding max_abs_err (0.05) and max_rel_l2_err (1.5e-2).
        gpu_run1[1] = f64_to_bf16(2.5);
        let bytes1 = bf16_slice_to_bytes(&gpu_run1);
        let contract = VerifyContract::default();
        let acc_res = evaluate_output_contract(
            "injected_drift_kernel",
            "accuracy_negative_test",
            VerifyInputSuite::NormalRandom,
            "self-test",
            OutputElemFormat::Bf16,
            &expected,
            &bytes1,
            &bytes1,
            false,
            &contract,
        );
        assert!(
            !acc_res.passed,
            "verifier must FAIL on injected accuracy bug"
        );
        assert!(acc_res.max_abs_err > 0.4);
        assert!(acc_res.rel_l2_err > 0.05);

        // Also prove nondeterminism detection catches run1 != run2 even when run1 is exact.
        let exact_vals: Vec<u16> = expected.iter().copied().map(f64_to_bf16).collect();
        let mut alt_vals = exact_vals.clone();
        alt_vals[3] = alt_vals[3].wrapping_add(1);
        let det_res = evaluate_output_contract(
            "injected_nondet_kernel",
            "determinism_negative_test",
            VerifyInputSuite::NormalRandom,
            "self-test",
            OutputElemFormat::Bf16,
            &expected,
            &bf16_slice_to_bytes(&exact_vals),
            &bf16_slice_to_bytes(&alt_vals),
            false,
            &contract,
        );
        assert!(!det_res.passed, "verifier must FAIL on run1 != run2");
        assert!(!det_res.deterministic);
    }

    #[test]
    fn f32_qnan_canary_bytes_decode_as_quiet_nan() {
        let mut buf = [0u8; 16];
        fill_qnan_canary(&mut buf, GuardCanaryPattern::F32QNaN);
        assert!(verify_qnan_canary_intact(&buf, GuardCanaryPattern::F32QNaN));
        for &chunk in buf.as_chunks::<4>().0 {
            let v = f32::from_le_bytes(chunk);
            assert!(v.is_nan(), "F32 canary word must decode as NaN");
        }
        // BF16 canary must ALSO decode as NaN whether read as BF16 or F32!
        fill_qnan_canary(&mut buf, GuardCanaryPattern::Bf16QNaN);
        assert!(verify_qnan_canary_intact(
            &buf,
            GuardCanaryPattern::Bf16QNaN
        ));
        for &chunk in buf.as_chunks::<2>().0 {
            let b = u16::from_le_bytes(chunk);
            assert!(bf16_to_f64(b).is_nan());
        }
        for &chunk in buf.as_chunks::<4>().0 {
            let v = f32::from_le_bytes(chunk);
            assert!(v.is_nan(), "BF16 qNaN pair must also decode as F32 NaN");
        }
    }

    #[test]
    fn verified_canonical_kernels_covers_all_95_non_w4a4_w4a8_kernels() {
        use std::collections::BTreeSet;
        let all_core = canonical_core_programs();
        let expected_95: BTreeSet<&str> = all_core
            .iter()
            .map(|p| p.name.as_str())
            .filter(|name| !name.contains("_w4a4_") && !name.contains("_w4a8_"))
            .collect();
        let verified_set: BTreeSet<&str> = VERIFIED_CANONICAL_KERNELS.iter().copied().collect();
        assert_eq!(expected_95.len(), 95);
        assert_eq!(verified_set.len(), 95);
        assert_eq!(
            verified_set, expected_95,
            "VERIFIED_CANONICAL_KERNELS must cover 100% of non-W4A4/W4A8 canonical kernels"
        );
    }

    #[test]
    fn cpu_rust_backend_verifies_all_181_canonical_contracts() {
        let cfg = VerifyConfig {
            target: VerifyTarget::CpuRust,
            suite: VerifySuiteFilter::All,
            stress: true,
            sanitize: false,
            guard_canary_bytes: 256,
            ..VerifyConfig::default()
        };
        let report =
            verify_canonical_contracts(&cfg).expect("cpu-rust verification should succeed");
        assert!(
            report.passed,
            "cpu-rust contract failures:\n{}",
            report.format_table()
        );
        assert_eq!(report.total, 181);
        assert_eq!(report.passed_count, 181);
        assert_eq!(report.failed_count, 0);
    }
}
