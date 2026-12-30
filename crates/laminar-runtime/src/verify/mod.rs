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

use std::{
    collections::BTreeMap,
    ffi::c_void,
    fmt::Write as _,
    path::{Path, PathBuf},
    time::Instant,
};

use anyhow::{Context as _, bail, ensure};
use laminar_core::{
    dsl::{
        KernelProgram, TargetArch, canonical_core_programs, emit_cuda_bundle, emit_metal_bundle,
        emit_rocm_bundle, kernel_pattern_matches,
        reference_eval::{bf16_to_f64, f64_to_fp8_e4m3},
        verify_program_memory_model,
    },
    lang::parse_lam_module_with_imports,
};
use serde::{Deserialize, Serialize};

#[cfg(feature = "autotune")]
use crate::metal_tools::{APPLE_GPU_MAX_TG_MEM_BYTES, audit_metal_program};
#[cfg(feature = "vulkan")]
use crate::vulkan::{
    VulkanBuffer, VulkanPipeline, VulkanRuntime, compile_glsl_cached, validate_spirv,
};
use crate::{
    audit::{AuditPolicy, audit_cubin_file},
    audit_rocm::audit_hsaco_bytes,
    cache::KernelCache,
    cpu_rust::{RustCpuRuntime, RustCpuScalar, with_disjoint_logical_slices},
    cuda::{CuDevicePtr, CudaRuntime, compile_cubin_cached},
    metal::{MetalBuffer, MetalLanguageVersion, MetalLibrary, MetalRuntime},
    parity::{NumberFormat, QuantRole, TestInputSuite, synthesize_buffer_for_role},
    rocm::{RocmRuntime, compile_hsaco_cached, rocm_is_available},
};

#[cfg(not(feature = "autotune"))]
const APPLE_GPU_MAX_TG_MEM_BYTES: usize = 32 * 1024;

mod adversarial_pdl;
mod attn;
mod frontier_core;
mod frontier_moe;
mod frontier_quant;
mod gemm;
mod hy41_dfly;
mod mamba_dflash;
mod moe;
mod norm_elem;
mod rocm;
mod spatial;
#[cfg(test)]
mod tests;

pub use adversarial_pdl::{
    ADVERSARIAL_PRODUCER_SYMBOL, AdversarialPdlCaseKind, AdversarialPdlCaseResult,
    AdversarialPdlReport, DEFAULT_ADVERSARIAL_DELAY_CYCLES, QNaNLeakReport,
    arch_supports_adversarial_pdl, detect_qnan_poison_leak, emit_adversarial_pdl_producer_cuda,
    poison_output_buffer_qnan,
};
pub use rocm::RocmGuardBuffer;

use attn::verify_attn_suite;
use gemm::verify_gemm_suite;
use mamba_dflash::{verify_dflash_suite, verify_mamba_suite};
use moe::verify_moe_suite;
use norm_elem::verify_norm_suite;
use spatial::verify_spatial_suite;

/// Default guard canary tail appended after every logical GPU input and output buffer (4 KiB).
pub const DEFAULT_GUARD_CANARY_BYTES: usize = 4096;

/// BF16 quiet-NaN bit pattern (`0x7FC0`) used to poison guard canaries past logical buffer ends.
pub const BF16_QNAN_BITS: u16 = 0x7FC0;

/// Universal synthetic `|N(0, 1)|^4` AbsVQ-4D-256 Gaussian codebook (`1 KiB`, scale `1/64`).
pub(super) const ABSVQ_4D256_CB: &[u8; 256 * 4] =
    include_bytes!("../../assets/absvq4d_u8_k256.bin");

/// Universal synthetic `|N(0, 1)|^8` AbsVQ-8D-4096 Gaussian codebook (`32 KiB`, scale `1/64`).
pub(super) const ABSVQ_8D4096_CB: &[u8; 4096 * 8] =
    include_bytes!("../../assets/absvq8d_u8_k4096.bin");

/// Universal synthetic `|N(0, 1)|^8` AbsVQ-8D-256 Gaussian codebook (`2 KiB`, scale `1/64`).
pub(super) const ABSVQ_8D256_CB: &[u8; 256 * 8] =
    include_bytes!("../../assets/absvq8d_u8_k256.bin");

/// Universal synthetic `|N(0, 1)|^8` AbsVQ-8D-16 Gaussian codebook (`128 B`, scale `1/64`).
pub(super) const ABSVQ_8D16_CB: &[u8; 16 * 8] = include_bytes!("../../assets/absvq8d_u8_k16.bin");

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
    /// Automatically pick the live backend on this host (`Metal` -> `Cuda` -> `Rocm` -> `Vulkan` -> `Cpu`).
    #[default]
    Auto,
    /// Apple Silicon Metal (Metal 4.0 Neural Accelerator on macOS 26+, else highest supported).
    Metal,
    /// Apple Silicon Metal forced to MSL 3.1 (`MTLLanguageVersion3_1` fallback paths).
    Metal3,
    /// NVIDIA CUDA (`sm_120a` on Blackwell / `sm_89` on Ada via `libcuda.so.1` + `nvcc`).
    Cuda,
    /// AMD ROCm / HIP (`gfx1201` RDNA 4 via `libamdhip64.so` + `hiprtc`/`hipcc`).
    Rocm,
    /// Vulkan 1.3 (`ash` dynamic loader + `glslc` + `spirv-val`, NVIDIA / AMD RADV / Intel ANV).
    Vulkan,
    /// Host CPU backend (routes onto zero-C++ AOT [`RustCpuRuntime`] + `RustHybridPool`).
    Cpu,
    /// Zero-C++ Ahead-of-Time Rust CPU backend (`RustCpuRuntime` + `RustHybridPool`, 0 ms startup).
    CpuRust,
}

/// Alias emphasizing backend selection for `laminar verify --backend ...` and `laminar prove --backend ...`.
pub type VerifyBackend = VerifyTarget;

impl VerifyTarget {
    /// Parses a CLI `--target` / `--backend` string.
    pub fn parse(s: &str) -> anyhow::Result<Self> {
        match s.to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "metal" | "metal4" => Ok(Self::Metal),
            "metal3" | "msl31" | "msl3" => Ok(Self::Metal3),
            "cuda" | "sm120" | "sm120a" | "sm89" => Ok(Self::Cuda),
            "rocm" | "hip" | "gfx1201" | "rocm-gfx1201" => Ok(Self::Rocm),
            "vulkan" | "vk" | "spirv" => Ok(Self::Vulkan),
            "cpu" | "cpu-simd" | "avx512" | "avx2" | "neon" => Ok(Self::Cpu),
            "cpu-rust" | "rust-cpu" | "rust" => Ok(Self::CpuRust),
            other => bail!(
                "unknown verify target `{other}` (expected: auto, metal, metal3, cuda, rocm, vulkan, cpu, cpu-rust)"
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
    /// Generic 2D/4D spatial ML ops (`conv2d`, `dwconv2d`, `maxpool2d`, `bilinear_resize_add`, `softmax2d_spatial`).
    Spatial,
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
            "spatial" | "vision" | "conv2d" => Ok(Self::Spatial),
            other => bail!(
                "unknown verify suite `{other}` (expected: all, norm, gemm, attn, moe, dflash, mamba, frontier, spatial)"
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

    const fn includes_spatial(self) -> bool {
        matches!(self, Self::All | Self::Spatial)
    }
}

/// Configuration for running [`verify_canonical_contracts`].
#[derive(Clone, Debug)]
pub struct VerifyConfig {
    /// Target GPU backend (`Auto`, `Metal`, `Metal3`, `Cuda`).
    pub target: VerifyTarget,
    /// Kernel family filter (`All`, `Norm`, `Gemm`, `Attn`, `Moe`).
    pub suite: VerifySuiteFilter,
    /// Optional comma-separated substring / `*`-wildcard kernel name filter (e.g. `"rmsnorm"`,
    /// `"*absvq8d256*"`, `"rmsnorm,swiglu"`). When set, compiles and verifies ONLY matching kernels.
    pub kernel_filter: Option<String>,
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
    /// ROCm target architecture when compiling ROCm bundles (default `RocmGfx1201`).
    pub rocm_arch: TargetArch,
    /// Optional extra `.lam` files to parse, memory-model verify, and check against contracts.
    pub lam_files: Vec<PathBuf>,
    /// Enable adversarial PDL delayed-producer + `qNaN` output-poisoning & empty-context edge
    /// stress on CUDA `sm_90a` / `sm_100a` / `sm_120a`.
    pub adversarial_pdl: bool,
}

impl VerifyConfig {
    /// Returns `true` if `kernel_name` passes `self.kernel_filter` (or if no filter is set).
    #[must_use]
    pub fn matches_kernel(&self, kernel_name: &str) -> bool {
        let Some(pat) = self.kernel_filter.as_deref() else {
            return true;
        };
        let exact_mode = !pat.contains(',') && !pat.contains('*');
        if exact_mode && VERIFIED_CANONICAL_KERNELS.contains(&pat) {
            kernel_name == pat
        } else {
            kernel_pattern_matches(kernel_name, pat)
        }
    }
}

impl Default for VerifyConfig {
    fn default() -> Self {
        Self {
            target: VerifyTarget::Auto,
            suite: VerifySuiteFilter::All,
            kernel_filter: None,
            stress: true,
            sanitize: false,
            guard_canary_bytes: DEFAULT_GUARD_CANARY_BYTES,
            device_ordinal: 0,
            cuda_arch: TargetArch::CudaSm120a,
            rocm_arch: TargetArch::RocmGfx1201,
            lam_files: Vec::new(),
            adversarial_pdl: false,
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
    /// Diagnostic reason if this kernel was gracefully skipped on the selected backend.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub skipped_reason: Option<String>,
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
            let status_s = if r.skipped_reason.is_some() {
                "SKIP"
            } else if r.passed {
                "PASS"
            } else {
                "FAIL"
            };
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
            if let Some(ref reason) = r.skipped_reason {
                let _ = writeln!(out, "  -> SKIP: {reason}");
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
        skipped_reason: None,
    }
}

/// Typed 4-byte scalar parameter matching both CUDA kernel arguments and Metal `params` structs.
#[derive(Clone, Copy, Debug)]
pub(super) enum ScalarArg {
    U32(u32),
    F32(f32),
}

/// Host description of one guarded GPU buffer slot.
pub(super) struct GuardedBufArg {
    initial_bytes: Vec<u8>,
    canary: GuardCanaryPattern,
    is_output: bool,
    is_inout: bool,
}

impl GuardedBufArg {
    pub(super) fn input_bf16(vals: &[u16]) -> Self {
        Self {
            initial_bytes: bf16_slice_to_bytes(vals),
            canary: GuardCanaryPattern::Bf16QNaN,
            is_output: false,
            is_inout: false,
        }
    }

    fn inout_bf16(vals: &[u16]) -> Self {
        Self {
            initial_bytes: bf16_slice_to_bytes(vals),
            canary: GuardCanaryPattern::Bf16QNaN,
            is_output: true,
            is_inout: true,
        }
    }

    fn output_bf16(elems: usize) -> Self {
        Self {
            initial_bytes: vec![0u8; elems * 2],
            canary: GuardCanaryPattern::Bf16QNaN,
            is_output: true,
            is_inout: false,
        }
    }

    pub(super) fn input_f32(vals: &[f32]) -> Self {
        Self {
            initial_bytes: f32_slice_to_bytes(vals),
            canary: GuardCanaryPattern::F32QNaN,
            is_output: false,
            is_inout: false,
        }
    }

    fn inout_f32(vals: &[f32]) -> Self {
        Self {
            initial_bytes: f32_slice_to_bytes(vals),
            canary: GuardCanaryPattern::F32QNaN,
            is_output: true,
            is_inout: true,
        }
    }

    pub(super) fn output_f32(elems: usize) -> Self {
        Self {
            initial_bytes: vec![0u8; elems * 4],
            canary: GuardCanaryPattern::F32QNaN,
            is_output: true,
            is_inout: false,
        }
    }

    fn input_u32(vals: &[u32]) -> Self {
        Self {
            initial_bytes: u32_slice_to_bytes(vals),
            canary: GuardCanaryPattern::Bf16QNaN,
            is_output: false,
            is_inout: false,
        }
    }

    fn output_u32(elems: usize) -> Self {
        Self {
            initial_bytes: vec![0u8; elems * 4],
            canary: GuardCanaryPattern::Bf16QNaN,
            is_output: true,
            is_inout: false,
        }
    }

    fn input_u8(bytes: Vec<u8>) -> Self {
        Self {
            initial_bytes: bytes,
            canary: GuardCanaryPattern::Bf16QNaN,
            is_output: false,
            is_inout: false,
        }
    }

    fn output_u8(len: usize) -> Self {
        Self {
            initial_bytes: vec![0u8; len],
            canary: GuardCanaryPattern::Bf16QNaN,
            is_output: true,
            is_inout: false,
        }
    }
}

/// One kernel launch step referencing buffer indices in a shared [`GuardedBufArg`] table.
pub(super) struct DispatchStep<'a> {
    symbol: &'a str,
    buf_indices: Vec<usize>,
    scalars: Vec<ScalarArg>,
    grid: [u32; 3],
    block: [u32; 3],
}

/// Per-kernel timing configuration used by `laminar prove` when collecting latency & bandwidth.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct KernelTimingConfig {
    /// Warmup launches executed before timing begins.
    pub warmup: usize,
    /// Timed launches collected to compute `median_us` and `min_us`.
    pub iters: usize,
}

/// Measured per-dispatch timing summary returned alongside a guarded verification run.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct KernelTimingSample {
    /// Primary kernel symbol timed.
    pub symbol: String,
    /// Median latency across `iters` launches in microseconds.
    pub median_us: f64,
    /// Minimum latency across `iters` launches in microseconds.
    pub min_us: f64,
    /// Logical bytes across all bound buffers (`effective_gb_s = bytes_moved / (median_us * 1e3)`).
    pub bytes_moved: usize,
}

impl KernelTimingSample {
    /// Effective memory bandwidth in GB/s derived from `bytes_moved` and `median_us`.
    #[must_use]
    pub fn effective_gb_s(&self) -> f64 {
        if self.median_us <= 0.0 || !self.median_us.is_finite() {
            0.0
        } else {
            (self.bytes_moved as f64) / (self.median_us * 1e3)
        }
    }
}

/// Per-kernel binary/static resource & policy audit summary attached by `laminar prove`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct KernelAuditSummary {
    /// Hardware register count (CUDA registers / ROCm VGPRs; `None` on Metal/Vulkan/CPU).
    pub regs_or_vgprs: Option<u32>,
    /// Per-thread stack/spill bytes (CUDA local/frame/spill, ROCm private scratch/spill).
    pub stack_bytes: Option<u32>,
    /// Static shared / LDS / threadgroup memory bytes.
    pub lds_or_smem_bytes: Option<u32>,
    /// Count of static/binary audit policy violations.
    pub audit_violations: usize,
}

/// Combined output returned by [`run_verify_with_telemetry`] for `perf_ledger` / `laminar prove`.
pub(crate) struct VerifyWithTelemetry {
    pub report: VerifyReport,
    pub timings: Vec<KernelTimingSample>,
    pub audit_by_kernel: BTreeMap<String, KernelAuditSummary>,
    pub backend_key: String,
    pub adversarial_pdl: Option<AdversarialPdlReport>,
}

pub(super) fn summarize_timing_samples(
    samples: &mut [f64],
    symbol: &str,
    bytes_moved: usize,
) -> KernelTimingSample {
    samples.sort_by(f64::total_cmp);
    let min_us = samples.first().copied().unwrap_or(0.0).max(0.0);
    let median_us = if samples.is_empty() {
        0.0
    } else if samples.len().is_multiple_of(2) {
        let mid = samples.len() / 2;
        f64::midpoint(samples[mid - 1], samples[mid])
    } else {
        samples[samples.len() / 2]
    }
    .max(0.0);
    KernelTimingSample {
        symbol: symbol.to_owned(),
        median_us,
        min_us,
        bytes_moved,
    }
}

/// Output captured from two back-to-back guarded executions.
struct GuardedRunResult {
    /// Logical output bytes from run 1, indexed parallel to `bufs` (empty for pure inputs).
    run1: Vec<Vec<u8>>,
    /// Logical output bytes from run 2, indexed parallel to `bufs` (empty for pure inputs).
    run2: Vec<Vec<u8>>,
    /// `true` if ANY buffer's guard canary tail was modified in either run 1 or run 2.
    guard_corrupted: bool,
    /// Optional timing telemetry collected when `timing` is enabled.
    timing: Option<KernelTimingSample>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ActiveBackendKind {
    Metal4,
    Metal31,
    Cuda,
    Rocm,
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

enum ExecutorBackend {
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
        cuda_src: String,
        cuda_arch: TargetArch,
        pdl_kernels: std::collections::BTreeSet<String>,
        producer_cubin_path: Option<PathBuf>,
        adversarial_cases: Vec<AdversarialPdlCaseResult>,
        label: String,
        device_name: String,
    },
    Rocm {
        rt: RocmRuntime,
        hsaco_path: PathBuf,
        hsaco_bytes: Vec<u8>,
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

pub(super) struct GpuExecutor {
    backend: ExecutorBackend,
    timing: Option<KernelTimingConfig>,
    timing_log: Vec<KernelTimingSample>,
    skipped_kernels: BTreeMap<String, String>,
}

/// All 105 Metal + CPU + Vulkan + CUDA canonical kernels from `stdlib/core/mod.lam`
/// (100% of non-W4A4/W4A8 kernels; the remaining 10/115 are CUDA-only W4A4/W4A8 TC GEMMs).
pub const VERIFIED_CANONICAL_KERNELS: &[&str] = &[
    // Norm / Elementwise / Residual / Utility (27)
    "laminar_rmsnorm_bf16",
    "laminar_add_rmsnorm_bf16",
    "laminar_post_norm_add_rmsnorm_bf16",
    "laminar_layernorm_bf16",
    "laminar_row_mean_center_bf16",
    "laminar_swiglu_bf16",
    "laminar_relu2_bf16",
    "laminar_clipped_swiglu_bf16",
    "laminar_situ_bf16",
    "laminar_gelu_bf16",
    "laminar_geglu_bf16",
    "laminar_add_inplace_bf16",
    "laminar_v_residual_lerp_bf16",
    "laminar_scale_add_bf16",
    "laminar_gated_ple_mix_bf16",
    "laminar_ssmax_q_scale_bf16",
    "laminar_qk_norm_rope_kv_append_bf16_batched_indexed",
    "laminar_gqa_attn_bf16_batched_indexed",
    "laminar_gqa_attn_bf16_group64_batched",
    "laminar_attn_res_pack_bf16",
    "laminar_moe_gather_bf16",
    "laminar_moe_scatter_combine_bf16",
    "laminar_bf16_logits_scale_f32",
    "laminar_argmax_bf16",
    "laminar_conv1d_silu_batched_bf16",
    "laminar_add_bias_bf16",
    "laminar_attn_res_mix_bf16",
    "laminar_mhc_mix_bf16",
    "laminar_mhc_sinkhorn_f32",
    "laminar_mhc_pre_bf16",
    "laminar_mhc_pre_rmsnorm_bf16",
    "laminar_mhc_post_bf16",
    "laminar_gated_stream_inject_bf16",
    "laminar_ihc_pre_mix_bf16",
    "laminar_ihc_post_inject_bf16",
    "laminar_ihc_post_inject_pre_mix_bf16",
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
    "laminar_gemv_bf16",
    "laminar_lm_head_bf16_f32",
    "laminar_gemv_bf16_dual_act",
    "laminar_gemv_bf16_qkv",
    "laminar_gemm_bf16_small_n",
    "laminar_gemm_fp8_b32_ue8m0_bf16",
    "laminar_gemm_fp8_b128_bf16",
    "laminar_gemm_int4_g128_bf16",
    "laminar_bmm_strided_bf16",
    // Attention: QK-Norm / RoPE / KV-Append + GQA / Sparse / Indexer (18)
    "laminar_rope_kv_append_bf16",
    "laminar_rope_kv_append_bf16_batched",
    "laminar_rope_partial_kv_append_bf16",
    "laminar_rope_partial_kv_append_bf16_batched",
    "laminar_weighted_qk_norm_rope_kv_append_bf16_batched",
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
    "laminar_compressed_indexer_key_pool_f32",
    "laminar_compressed_indexer_group_score_f32",
    "laminar_attn_sigmoid_gate_bf16",
    // MoE Routers & Routed Experts (29)
    "laminar_moe_router_gemm_bf16_f32",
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
    "laminar_moe_qtip_v2_k3_gate_up_swiglu_csr",
    "laminar_moe_qtip_v2_k3_w2_combine_csr",
    "laminar_moe_qtip_v2_k4_gate_up_swiglu_csr",
    "laminar_moe_qtip_v2_k4_w2_combine_csr",
    "laminar_moe_qtip_v2_k5_gate_up_swiglu_csr",
    "laminar_moe_qtip_v2_k5_w2_combine_csr",
    "laminar_moe_qtip_v2_k6_gate_up_swiglu_csr",
    "laminar_moe_qtip_v2_k6_w2_combine_csr",
    "laminar_moe_qtip_v2_k7_gate_up_swiglu_csr",
    "laminar_moe_qtip_v2_k7_w2_combine_csr",
    "laminar_moe_t16_k2_gate_up_swiglu_csr",
    "laminar_moe_t16_k2_w2_combine_csr",
    "laminar_moe_t16_k3_gate_up_swiglu_csr",
    "laminar_moe_t16_k3_w2_combine_csr",
    "laminar_moe_t16_k4_gate_up_swiglu_csr",
    "laminar_moe_t16_k4_w2_combine_csr",
    "laminar_moe_t16_k5_gate_up_swiglu_csr",
    "laminar_moe_t16_k5_w2_combine_csr",
    "laminar_moe_t16_k6_gate_up_swiglu_csr",
    "laminar_moe_t16_k6_w2_combine_csr",
    "laminar_moe_t16_k7_gate_up_swiglu_csr",
    "laminar_moe_t16_k7_w2_combine_csr",
    "laminar_moe_t16_k8_gate_up_swiglu_csr",
    "laminar_moe_t16_k8_w2_combine_csr",
    "laminar_moe_int4_g128_gate_up_swiglu_bf16",
    "laminar_moe_int4_g128_down_combine_bf16",
    "laminar_moe_int4_g128_gate_up_swiglu_csr_bf16",
    "laminar_moe_int4_g128_down_csr_bf16",
    "laminar_moe_weighted_combine_bf16",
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
    // Generic 2D/4D Spatial ML Operators (5 — stdlib/core/spatial.lam)
    "laminar_conv2d_nchw_f32",
    "laminar_dwconv2d_nchw_f32",
    "laminar_maxpool2d_nchw_f32",
    "laminar_bilinear_resize_add_nchw_f32",
    "laminar_softmax2d_spatial_f32",
    // DFly-2.1 Speculative Drafter & Sparse Shared-KV MLA Primitives (11 — stdlib/core/dfly.lam)
    "laminar_dfly_mtp_fusion_bf16",
    "laminar_dfly_slot_scale_residual_bf16",
    "laminar_mla_sparse_kv_share_attn_sink_bf16",
    "laminar_mla_kv_rope_prep_bf16",
    "laminar_mla_swa_topk_i32",
    "laminar_indexer_tok_k_append_f32",
    "laminar_compressed_indexer_key_pool_rope_f32",
    "laminar_compressed_indexer_q_rope_f32",
    "laminar_compressed_indexer_select_topk_i32",
    "laminar_compressed_indexer_expand_groups_i32",
    "laminar_engram_gated_residual_bf16",
    "laminar_dfly_mtp_slot_add_bf16",
    "laminar_dfly_build_draft_idx_i32",
    "laminar_dfly_lc_add_argmax_conf_bf16",
    "laminar_dfly_lc_embed_norm_concat_bf16",
];

fn suite_for_verified_kernel(name: &str) -> VerifySuiteFilter {
    match name {
        "laminar_rmsnorm_bf16"
        | "laminar_add_rmsnorm_bf16"
        | "laminar_post_norm_add_rmsnorm_bf16"
        | "laminar_swiglu_bf16"
        | "laminar_relu2_bf16"
        | "laminar_gelu_bf16"
        | "laminar_geglu_bf16"
        | "laminar_add_inplace_bf16"
        | "laminar_embed_nvfp4_bf16"
        | "laminar_argmax_f32"
        | "laminar_quant_act_nvfp4"
        | "laminar_quant_act_fp8_e4m3" => VerifySuiteFilter::Norm,

        "laminar_gemv_nvfp4_bf16"
        | "laminar_gemv_nvfp4_qkvg_bf16"
        | "laminar_gemv_nvfp4_gate_up_swiglu_bf16"
        | "laminar_gemm_nvfp4_bf16"
        | "laminar_gemm_nvfp4_qkvg_bf16"
        | "laminar_gemm_nvfp4_gate_up_swiglu_bf16"
        | "laminar_gemm_nvfp4_prefill_bf16"
        | "laminar_gemm_nvfp4_prefill_qkvg_bf16"
        | "laminar_gemm_nvfp4_prefill_gate_up_swiglu_bf16"
        | "laminar_lm_head_nvfp4_f32"
        | "laminar_gemm_bf16"
        | "laminar_gemv_bf16"
        | "laminar_lm_head_bf16_f32"
        | "laminar_gemv_bf16_dual_act"
        | "laminar_gemv_bf16_qkv"
        | "laminar_gemm_bf16_small_n" => VerifySuiteFilter::Gemm,

        "laminar_rope_kv_append_bf16"
        | "laminar_rope_kv_append_bf16_batched"
        | "laminar_rope_partial_kv_append_bf16"
        | "laminar_rope_partial_kv_append_bf16_batched"
        | "laminar_weighted_qk_norm_rope_kv_append_bf16_batched"
        | "laminar_qk_norm_rope_kv_append_bf16"
        | "laminar_qk_norm_rope_kv_append_bf16_batched"
        | "laminar_qk_norm_kv_append_nvfp4"
        | "laminar_qk_norm_kv_append_nvfp4_batched"
        | "laminar_gqa_attn_bf16"
        | "laminar_gqa_attn_bf16_batched"
        | "laminar_gqa_attn_bf16_splitk"
        | "laminar_gqa_attn_bf16_batched_splitk"
        | "laminar_gqa_attn_nvfp4_splitk"
        | "laminar_gqa_attn_nvfp4_splitk_batched"
        | "laminar_gqa_attn_splitk_reduce" => VerifySuiteFilter::Attn,

        "laminar_moe_router_gemm_bf16_f32"
        | "laminar_moe_router_sigmoid_bias_topk"
        | "laminar_moe_router_softmax_topk"
        | "laminar_moe_mxfp4_w1_act"
        | "laminar_moe_mxfp4_w2_combine"
        | "laminar_moe_nvfp4_w1_act"
        | "laminar_moe_nvfp4_w2_combine"
        | "laminar_moe_nvfp4_gate_up_swiglu"
        | "laminar_moe_bf16_gate_up_swiglu"
        | "laminar_moe_bf16_down_combine"
        | "laminar_moe_bf16_w1_relu2"
        | "laminar_moe_nvfp4_w1_relu2" => VerifySuiteFilter::Moe,

        "laminar_mamba2_conv1d_silu"
        | "laminar_mamba2_ssd_scan"
        | "laminar_mamba_rmsnorm_gated_bf16" => VerifySuiteFilter::Mamba,

        "laminar_dflash_qk_norm_rope_kv_append"
        | "laminar_dflash_conv_apply"
        | "laminar_dflash_attn_bf16"
        | "laminar_dflash_topk_vocab"
        | "laminar_dflash_selector_score"
        | "laminar_dflash_pack_taps"
        | "laminar_sample_topkp_dflash_f32" => VerifySuiteFilter::Dflash,

        "laminar_conv2d_nchw_f32"
        | "laminar_dwconv2d_nchw_f32"
        | "laminar_maxpool2d_nchw_f32"
        | "laminar_bilinear_resize_add_nchw_f32"
        | "laminar_softmax2d_spatial_f32" => VerifySuiteFilter::Spatial,

        _ => VerifySuiteFilter::Frontier,
    }
}

fn suite_matches_filter(suite_filter: VerifySuiteFilter, kernel_suite: VerifySuiteFilter) -> bool {
    suite_filter == VerifySuiteFilter::All || suite_filter == kernel_suite
}

fn suite_has_any_matching_kernel(cfg: &VerifyConfig, target_suite: VerifySuiteFilter) -> bool {
    VERIFIED_CANONICAL_KERNELS
        .iter()
        .any(|&name| suite_for_verified_kernel(name) == target_suite && cfg.matches_kernel(name))
}

fn select_verified_programs(cfg: &VerifyConfig) -> anyhow::Result<Vec<KernelProgram>> {
    let all = canonical_core_programs();
    let mut selected_names: Vec<&'static str> = VERIFIED_CANONICAL_KERNELS
        .iter()
        .copied()
        .filter(|&name| {
            suite_matches_filter(cfg.suite, suite_for_verified_kernel(name))
                && cfg.matches_kernel(name)
        })
        .collect();

    // Multi-step Split-K attention contracts dispatch `laminar_gqa_attn_splitk_reduce` as step 2.
    if selected_names.iter().any(|n| n.contains("_splitk"))
        && !selected_names.contains(&"laminar_gqa_attn_splitk_reduce")
    {
        selected_names.push("laminar_gqa_attn_splitk_reduce");
    }

    if selected_names.is_empty()
        && cfg.lam_files.is_empty()
        && let Some(ref pat) = cfg.kernel_filter
    {
        bail!(
            "no canonical verification kernels matched `--kernel {pat}` (suite={:?})",
            cfg.suite
        );
    }

    Ok(selected_names
        .iter()
        .map(|&name| {
            all.iter()
                .find(|p| p.name == name)
                .unwrap_or_else(|| panic!("missing canonical kernel `{name}`"))
                .clone()
        })
        .collect())
}

impl GpuExecutor {
    #[expect(
        clippy::too_many_lines,
        reason = "Initializes Metal 4/3.1, CUDA, ROCm, Vulkan 1.3 (ash + glslc + spirv-val), or RustCpuRuntime executors."
    )]
    pub(super) fn open(
        cfg: &VerifyConfig,
        timing: Option<KernelTimingConfig>,
    ) -> anyhow::Result<(Self, Vec<KernelProgram>)> {
        let programs = select_verified_programs(cfg)?;

        // Fast path: AOT Rust CPU backend (both `VerifyTarget::Cpu` and `VerifyTarget::CpuRust`)
        // needs 0 ms compile latency and zero cache/C++ compiler I/O.
        if matches!(cfg.target, VerifyTarget::Cpu | VerifyTarget::CpuRust) {
            let rt = RustCpuRuntime::new();
            let mut label = format!("cpu-rust-{}", rt.isa_name());
            if cfg.sanitize {
                label.push_str("+bounds-checked");
            }
            let device_name = rt.device_name();
            return Ok((
                Self {
                    backend: ExecutorBackend::CpuRust {
                        rt,
                        label,
                        device_name,
                    },
                    timing,
                    timing_log: Vec::new(),
                    skipped_kernels: BTreeMap::new(),
                },
                programs,
            ));
        }

        let cache = KernelCache::default_dir()?;

        let resolved = match cfg.target {
            VerifyTarget::Auto => {
                if MetalRuntime::is_available(&cache) {
                    VerifyTarget::Metal
                } else if CudaRuntime::is_available() {
                    VerifyTarget::Cuda
                } else if rocm_is_available() {
                    VerifyTarget::Rocm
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

        let (backend, skipped_kernels) = match resolved {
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
                (
                    ExecutorBackend::Metal {
                        rt,
                        lib,
                        kind,
                        label,
                        device_name,
                    },
                    BTreeMap::new(),
                )
            }
            VerifyTarget::Cuda => {
                let rt = CudaRuntime::new(cfg.device_ordinal, cache.clone())?;
                let cuda_src = emit_cuda_bundle(&programs, cfg.cuda_arch)?;
                let cubin_path = compile_cubin_cached(&cache, &cuda_src, cfg.cuda_arch)?;
                let pdl_kernels: std::collections::BTreeSet<String> = programs
                    .iter()
                    .filter(|p| p.adapted_for(cfg.cuda_arch).schedule.pdl.enabled)
                    .map(|p| p.name.clone())
                    .collect();
                let producer_cubin_path =
                    if cfg.adversarial_pdl && arch_supports_adversarial_pdl(cfg.cuda_arch) {
                        let prod_src =
                            emit_adversarial_pdl_producer_cuda(DEFAULT_ADVERSARIAL_DELAY_CYCLES);
                        Some(compile_cubin_cached(&cache, &prod_src, cfg.cuda_arch)?)
                    } else {
                        None
                    };
                let mut label = format!("{}", cfg.cuda_arch);
                if cfg.sanitize {
                    label.push_str("+memcheck");
                }
                if producer_cubin_path.is_some() {
                    label.push_str("+adv-pdl");
                }
                let device_name = format!("CUDA GPU #{} ({})", cfg.device_ordinal, cfg.cuda_arch);
                (
                    ExecutorBackend::Cuda {
                        rt,
                        cubin_path,
                        cuda_src,
                        cuda_arch: cfg.cuda_arch,
                        pdl_kernels,
                        producer_cubin_path,
                        adversarial_cases: Vec::new(),
                        label,
                        device_name,
                    },
                    BTreeMap::new(),
                )
            }
            VerifyTarget::Rocm => {
                let device_opt = (cfg.device_ordinal >= 0).then_some(cfg.device_ordinal);
                let rt = RocmRuntime::new(device_opt)?;
                let device_name = rt.device_name().to_owned();
                let (supported, skipped) = rocm::partition_rocm_programs(&programs, cfg.rocm_arch);
                let (hsaco_path, hsaco_bytes) = if supported.is_empty() {
                    (PathBuf::new(), Vec::new())
                } else {
                    let hip_src = emit_rocm_bundle(&supported, cfg.rocm_arch)?;
                    let (path, bytes, _kind) =
                        compile_hsaco_cached(&cache, &hip_src, cfg.rocm_arch, &[])?;
                    (path, bytes)
                };
                let mut label = format!("{}", cfg.rocm_arch);
                if cfg.sanitize {
                    label.push_str("+guarded");
                }
                (
                    ExecutorBackend::Rocm {
                        rt,
                        hsaco_path,
                        hsaco_bytes,
                        label,
                        device_name,
                    },
                    skipped,
                )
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
                    (
                        ExecutorBackend::Vulkan {
                            rt,
                            pipelines,
                            label,
                            device_name,
                        },
                        BTreeMap::new(),
                    )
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
                (
                    ExecutorBackend::CpuRust {
                        rt,
                        label,
                        device_name,
                    },
                    BTreeMap::new(),
                )
            }
            VerifyTarget::Auto => unreachable!("resolved above"),
        };

        Ok((
            Self {
                backend,
                timing,
                timing_log: Vec::new(),
                skipped_kernels,
            },
            programs,
        ))
    }

    const fn kind(&self) -> ActiveBackendKind {
        match &self.backend {
            ExecutorBackend::Metal { kind, .. } => *kind,
            ExecutorBackend::Cuda { .. } => ActiveBackendKind::Cuda,
            ExecutorBackend::Rocm { .. } => ActiveBackendKind::Rocm,
            #[cfg(feature = "vulkan")]
            ExecutorBackend::Vulkan { .. } => ActiveBackendKind::Vulkan,
            ExecutorBackend::CpuRust { .. } => ActiveBackendKind::Cpu,
        }
    }

    const fn backend_key(&self) -> &'static str {
        match &self.backend {
            ExecutorBackend::Metal { .. } => "metal",
            ExecutorBackend::Cuda { .. } => "cuda",
            ExecutorBackend::Rocm { .. } => "rocm",
            #[cfg(feature = "vulkan")]
            ExecutorBackend::Vulkan { .. } => "vulkan",
            ExecutorBackend::CpuRust { .. } => "cpu",
        }
    }

    fn label(&self) -> &str {
        match &self.backend {
            ExecutorBackend::Metal { label, .. }
            | ExecutorBackend::Cuda { label, .. }
            | ExecutorBackend::Rocm { label, .. }
            | ExecutorBackend::CpuRust { label, .. } => label,
            #[cfg(feature = "vulkan")]
            ExecutorBackend::Vulkan { label, .. } => label,
        }
    }

    fn device_name(&self) -> &str {
        match &self.backend {
            ExecutorBackend::Metal { device_name, .. }
            | ExecutorBackend::Cuda { device_name, .. }
            | ExecutorBackend::Rocm { device_name, .. }
            | ExecutorBackend::CpuRust { device_name, .. } => device_name,
            #[cfg(feature = "vulkan")]
            ExecutorBackend::Vulkan { device_name, .. } => device_name,
        }
    }

    /// Executes `steps` **twice back-to-back** over guarded device buffers (`logical + canary`).
    fn run_guarded_twice(
        &mut self,
        bufs: &[GuardedBufArg],
        steps: &[DispatchStep<'_>],
        guard_bytes: usize,
    ) -> anyhow::Result<GuardedRunResult> {
        if steps
            .iter()
            .any(|st| self.skipped_kernels.contains_key(st.symbol))
        {
            let zeroed: Vec<Vec<u8>> = bufs
                .iter()
                .map(|b| {
                    if b.is_output {
                        vec![0u8; b.initial_bytes.len()]
                    } else {
                        Vec::new()
                    }
                })
                .collect();
            return Ok(GuardedRunResult {
                run1: zeroed.clone(),
                run2: zeroed,
                guard_corrupted: false,
                timing: None,
            });
        }

        let res = match &mut self.backend {
            ExecutorBackend::Metal { rt, lib, .. } => {
                run_metal_guarded_twice(rt, lib, bufs, steps, guard_bytes, self.timing)?
            }
            ExecutorBackend::Cuda {
                rt,
                cubin_path,
                pdl_kernels,
                producer_cubin_path,
                adversarial_cases,
                ..
            } => run_cuda_guarded_twice(
                rt,
                cubin_path,
                bufs,
                steps,
                guard_bytes,
                self.timing,
                producer_cubin_path.as_deref(),
                pdl_kernels,
                adversarial_cases,
            )?,
            ExecutorBackend::Rocm { rt, hsaco_path, .. } => {
                rocm::run_rocm_guarded_twice(rt, hsaco_path, bufs, steps, guard_bytes, self.timing)?
            }
            #[cfg(feature = "vulkan")]
            ExecutorBackend::Vulkan { rt, pipelines, .. } => {
                run_vulkan_guarded_twice(rt, pipelines, bufs, steps, guard_bytes, self.timing)?
            }
            ExecutorBackend::CpuRust { rt, .. } => {
                run_cpu_rust_guarded_twice(rt, bufs, steps, guard_bytes, self.timing)?
            }
        };
        if let Some(sample) = res.timing.clone() {
            self.timing_log.push(sample);
        }
        Ok(res)
    }

    /// Finalizes adversarial PDL stress (running safe empty-context edge shapes on CUDA `sm_90a+`).
    fn finalize_adversarial_pdl(
        &mut self,
        cfg: &VerifyConfig,
        target: &str,
    ) -> anyhow::Result<Option<AdversarialPdlReport>> {
        if !cfg.adversarial_pdl {
            return Ok(None);
        }
        let report = match &mut self.backend {
            ExecutorBackend::Cuda {
                rt,
                cubin_path,
                cuda_arch,
                pdl_kernels,
                producer_cubin_path,
                adversarial_cases,
                ..
            } => {
                if let Some(prod_path) = producer_cubin_path.as_deref() {
                    adversarial_pdl::run_adversarial_pdl_edge_suite(
                        rt,
                        cubin_path,
                        prod_path,
                        pdl_kernels,
                        cfg.guard_canary_bytes,
                        DEFAULT_ADVERSARIAL_DELAY_CYCLES,
                        adversarial_cases,
                    )?;
                    AdversarialPdlReport::from_cases(
                        DEFAULT_ADVERSARIAL_DELAY_CYCLES,
                        std::mem::take(adversarial_cases),
                    )
                } else {
                    AdversarialPdlReport::inactive(
                        DEFAULT_ADVERSARIAL_DELAY_CYCLES,
                        format!(
                            "CUDA target {cuda_arch} does not support hardware PDL (requires sm_90a / sm_100a / sm_120a)"
                        ),
                    )
                }
            }
            _ => AdversarialPdlReport::inactive(
                DEFAULT_ADVERSARIAL_DELAY_CYCLES,
                format!(
                    "adversarial PDL requires CUDA sm_90a/sm_100a/sm_120a (active backend: {target})"
                ),
            ),
        };
        Ok(Some(report))
    }

    /// Collects per-kernel binary/static resource & policy audit statistics across all compiled
    /// programs on the active backend (`audit_rocm`, `audit_cuda`, `metal_tools` / `MetalPipelineStats`,
    /// plus `verify_program_memory_model`).
    fn collect_kernel_audits(
        &self,
        programs: &[KernelProgram],
    ) -> BTreeMap<String, KernelAuditSummary> {
        let mut out = BTreeMap::new();
        for prog in programs {
            let mem_races = verify_program_memory_model(prog)
                .err()
                .map_or(0, |races| races.len());
            out.insert(
                prog.name.clone(),
                KernelAuditSummary {
                    regs_or_vgprs: None,
                    stack_bytes: None,
                    lds_or_smem_bytes: None,
                    audit_violations: mem_races,
                },
            );
        }

        match &self.backend {
            ExecutorBackend::Metal { rt, lib, .. } => {
                for prog in programs {
                    let entry = out.entry(prog.name.clone()).or_default();
                    if let Ok(pipe) = rt.library_pipeline(lib, &prog.name) {
                        let st = pipe.stats();
                        entry.lds_or_smem_bytes = Some(
                            u32::try_from(st.static_threadgroup_memory_length).unwrap_or(u32::MAX),
                        );
                        if st.static_threadgroup_memory_length > APPLE_GPU_MAX_TG_MEM_BYTES as u64 {
                            entry.audit_violations += 1;
                        }
                    }
                    #[cfg(feature = "autotune")]
                    if let Ok(rep) = audit_metal_program(prog, None) {
                        entry.audit_violations += rep.violations.len();
                    }
                }
            }
            ExecutorBackend::Cuda {
                cubin_path,
                cuda_src,
                ..
            } => {
                let policy = AuditPolicy::default();
                if let Ok(sass) = audit_cubin_file(cubin_path, Some(cuda_src), None, &policy) {
                    for k in sass.kernels {
                        let entry = out.entry(k.name.clone()).or_default();
                        entry.regs_or_vgprs = Some(k.registers);
                        let effective_frame = if k.has_abi_call_frame {
                            0
                        } else {
                            k.frame_size_bytes
                        };
                        let stack = k
                            .local_bytes
                            .max(k.spill_stores_bytes)
                            .max(k.spill_loads_bytes)
                            .max(effective_frame);
                        entry.stack_bytes = Some(stack);
                        entry.lds_or_smem_bytes =
                            Some(u32::try_from(k.smem_bytes).unwrap_or(u32::MAX));
                        entry.audit_violations += k.violations.len();
                    }
                }
            }
            ExecutorBackend::Rocm { hsaco_bytes, .. } => {
                if !hsaco_bytes.is_empty() {
                    let policy = AuditPolicy::default();
                    if let Ok(audit) = audit_hsaco_bytes(hsaco_bytes, &policy, false) {
                        for meta in audit.kernels {
                            let entry = out.entry(meta.name.clone()).or_default();
                            entry.regs_or_vgprs = Some(meta.vgpr_count);
                            let spill_bytes = meta
                                .vgpr_spill_count
                                .saturating_add(meta.sgpr_spill_count)
                                .saturating_mul(4);
                            entry.stack_bytes =
                                Some(meta.private_segment_fixed_size.max(spill_bytes));
                            entry.lds_or_smem_bytes = Some(
                                u32::try_from(meta.group_segment_fixed_size).unwrap_or(u32::MAX),
                            );
                            let viols = audit
                                .report
                                .violations
                                .iter()
                                .filter(|v| v.kernel == meta.name)
                                .count();
                            entry.audit_violations += viols;
                        }
                    }
                }
            }
            #[cfg(feature = "vulkan")]
            ExecutorBackend::Vulkan { .. } => {}
            ExecutorBackend::CpuRust { .. } => {}
        }
        out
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
    timing: Option<KernelTimingConfig>,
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

    let timing_sample = if let Some(tcfg) = timing {
        for (spec, mb) in bufs.iter().zip(dev_bufs.iter_mut()) {
            let n = spec.initial_bytes.len();
            let dst = mb.as_bytes_mut();
            dst[..n].copy_from_slice(&spec.initial_bytes);
            fill_qnan_canary(&mut dst[n..], spec.canary);
        }
        let packed_params: Vec<Vec<u8>> = steps
            .iter()
            .map(|st| pack_metal_params(&st.scalars))
            .collect();
        for _ in 0..tcfg.warmup {
            for ((st, pipe), params) in steps.iter().zip(&pipelines).zip(&packed_params) {
                let bound: Vec<&MetalBuffer> =
                    st.buf_indices.iter().map(|&i| &dev_bufs[i]).collect();
                let _ = rt.dispatch_device_buffers(pipe, &bound, params, st.grid, st.block, 1)?;
            }
        }
        let iters = tcfg.iters.max(1);
        let mut samples = Vec::with_capacity(iters);
        for _ in 0..iters {
            let mut iter_us = 0.0_f64;
            for ((st, pipe), params) in steps.iter().zip(&pipelines).zip(&packed_params) {
                let bound: Vec<&MetalBuffer> =
                    st.buf_indices.iter().map(|&i| &dev_bufs[i]).collect();
                let wall = Instant::now();
                let gpu_secs =
                    rt.dispatch_device_buffers(pipe, &bound, params, st.grid, st.block, 1)?;
                let step_us = if gpu_secs > 0.0 && gpu_secs.is_finite() {
                    gpu_secs * 1e6
                } else {
                    wall.elapsed().as_secs_f64() * 1e6
                };
                iter_us += step_us;
            }
            samples.push(iter_us);
        }
        let bytes_moved: usize = bufs.iter().map(|b| b.initial_bytes.len()).sum();
        let primary_sym = steps.first().map_or("", |s| s.symbol);
        Some(summarize_timing_samples(
            &mut samples,
            primary_sym,
            bytes_moved,
        ))
    } else {
        None
    };

    Ok(GuardedRunResult {
        run1,
        run2,
        guard_corrupted: c1 || c2,
        timing: timing_sample,
    })
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "Executes guarded back-to-back CUDA launches with canary verification, optional adversarial PDL producer/qNaN poisoning, and CuEvent timing."
)]
fn run_cuda_guarded_twice(
    rt: &mut CudaRuntime,
    cubin_path: &Path,
    bufs: &[GuardedBufArg],
    steps: &[DispatchStep<'_>],
    guard_bytes: usize,
    timing: Option<KernelTimingConfig>,
    producer_cubin_path: Option<&Path>,
    pdl_kernels: &std::collections::BTreeSet<String>,
    adversarial_cases: &mut Vec<AdversarialPdlCaseResult>,
) -> anyhow::Result<GuardedRunResult> {
    let mut funcs = Vec::with_capacity(steps.len());
    for st in steps {
        funcs.push(rt.load_cubin_symbol(cubin_path, st.symbol)?);
    }

    let adv_pdl_active =
        producer_cubin_path.is_some() && steps.iter().any(|st| pdl_kernels.contains(st.symbol));
    let producer_fn = if adv_pdl_active && let Some(prod_path) = producer_cubin_path {
        Some(rt.load_cubin_symbol(prod_path, ADVERSARIAL_PRODUCER_SYMBOL)?)
    } else {
        None
    };

    let mut dev_ptrs: Vec<CuDevicePtr> = Vec::with_capacity(bufs.len());
    let mut host_staging: Vec<Vec<u8>> = Vec::with_capacity(bufs.len());
    for b in bufs {
        let total = b.initial_bytes.len() + guard_bytes;
        match rt.alloc(total) {
            Ok(ptr) => {
                dev_ptrs.push(ptr);
                let mut staged = vec![0u8; total];
                let n = b.initial_bytes.len();
                if adv_pdl_active && b.is_output && !b.is_inout {
                    // Mode 2: pre-fill pure outputs with qNaN (NOT finite 0xAB) to catch early-exit leaks.
                    poison_output_buffer_qnan(&mut staged[..n], b.canary);
                } else {
                    staged[..n].copy_from_slice(&b.initial_bytes);
                }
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

    // Optional shadow buffer holding valid input bytes for the first mutable input when running
    // adversarial delayed PDL producer stress.
    let adv_input_idx = if producer_fn.is_some() {
        bufs.iter()
            .position(|b| !b.is_output && !b.initial_bytes.is_empty())
    } else {
        None
    };
    let mut adv_shadow_ptr: Option<CuDevicePtr> = None;
    let mut adv_poisoned_input: Option<Vec<u8>> = None;
    if let Some(in_idx) = adv_input_idx {
        let n = bufs[in_idx].initial_bytes.len();
        match rt.alloc(n) {
            Ok(sp) => {
                rt.copy_htod(sp, &bufs[in_idx].initial_bytes)?;
                let mut pbuf = vec![0u8; n + guard_bytes];
                poison_output_buffer_qnan(&mut pbuf[..n], bufs[in_idx].canary);
                fill_qnan_canary(&mut pbuf[n..], bufs[in_idx].canary);
                adv_shadow_ptr = Some(sp);
                adv_poisoned_input = Some(pbuf);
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
            for (idx, (&ptr, staged)) in dev_ptrs.iter().zip(&host_staging).enumerate() {
                if Some(idx) == adv_input_idx
                    && let Some(ref poisoned) = adv_poisoned_input
                {
                    rt.copy_htod(ptr, poisoned)?;
                } else {
                    rt.copy_htod(ptr, staged)?;
                }
            }
            if let (Some(pfn), Some(in_idx), Some(shadow)) =
                (producer_fn, adv_input_idx, adv_shadow_ptr)
            {
                let n = bufs[in_idx].initial_bytes.len();
                // SAFETY: `dev_ptrs[in_idx]` and `shadow` are valid live allocations of at least `n` bytes.
                unsafe {
                    adversarial_pdl::launch_adversarial_producer(
                        rt,
                        pfn,
                        dev_ptrs[in_idx],
                        shadow,
                        n,
                        DEFAULT_ADVERSARIAL_DELAY_CYCLES,
                    )?;
                }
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
                    if adv_pdl_active && pdl_kernels.contains(st.symbol) {
                        rt.launch_raw_pdl(func, st.grid, st.block, 0, rt.stream(), &mut kparams)?;
                    } else {
                        rt.launch_raw(func, st.grid, st.block, 0, rt.stream(), &mut kparams)?;
                    }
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

        if adv_pdl_active {
            let mut total_leaks = 0usize;
            for (spec, out_bytes) in bufs.iter().zip(&run1) {
                if spec.is_output && !spec.is_inout {
                    let fmt = match spec.canary {
                        GuardCanaryPattern::Bf16QNaN => OutputElemFormat::Bf16,
                        GuardCanaryPattern::F32QNaN => OutputElemFormat::F32,
                    };
                    let leak = detect_qnan_poison_leak(out_bytes, fmt);
                    total_leaks = total_leaks.saturating_add(leak.exact_qnan_poison_count);
                }
            }
            let primary_sym = steps.first().map_or("unknown", |s| s.symbol);
            let guard_bad = c1 || c2;
            let passed = total_leaks == 0 && !guard_bad && run1 == run2;
            let detail = if passed {
                None
            } else {
                let mut reasons = Vec::new();
                if total_leaks > 0 {
                    reasons.push(format!("{total_leaks} qNaN poison element(s) leaked"));
                }
                if guard_bad {
                    reasons.push("guard canary corrupted".to_owned());
                }
                if run1 != run2 {
                    reasons.push("non-deterministic under delayed PDL producer".to_owned());
                }
                Some(reasons.join("; "))
            };
            adversarial_cases.push(AdversarialPdlCaseResult {
                kernel: primary_sym.to_owned(),
                case_name: "delayed_producer_qnan".to_owned(),
                kind: AdversarialPdlCaseKind::DelayedProducerQNaN,
                qnan_leaks: total_leaks,
                guard_corrupted: guard_bad,
                passed,
                detail,
            });
        }

        let timing_sample = if let Some(tcfg) = timing {
            for (&ptr, staged) in dev_ptrs.iter().zip(&host_staging) {
                rt.copy_htod(ptr, staged)?;
            }
            let iters = tcfg.iters.max(1);
            let mut samples = vec![0.0_f64; iters];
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
                for _ in 0..tcfg.warmup {
                    // SAFETY: Same live device pointers & canonical ABI verified above.
                    unsafe {
                        rt.launch_raw(func, st.grid, st.block, 0, rt.stream(), &mut kparams)?;
                    }
                }
                rt.sync()?;
                for slot in &mut samples {
                    // SAFETY: Hardware `CuEvent` timing over a single verified launch.
                    let step_us = unsafe {
                        rt.time_kernel_us(func, st.grid, st.block, 0, &mut kparams, 0, 1)?
                    };
                    *slot += step_us;
                }
            }
            let bytes_moved: usize = bufs.iter().map(|b| b.initial_bytes.len()).sum();
            let primary_sym = steps.first().map_or("", |s| s.symbol);
            Some(summarize_timing_samples(
                &mut samples,
                primary_sym,
                bytes_moved,
            ))
        } else {
            None
        };

        Ok(GuardedRunResult {
            run1,
            run2,
            guard_corrupted: c1 || c2,
            timing: timing_sample,
        })
    })();

    if let Some(sp) = adv_shadow_ptr {
        // SAFETY: Stream has synchronized; freeing temporary adversarial shadow buffer.
        let _ = unsafe { rt.free(sp) };
    }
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
    timing: Option<KernelTimingConfig>,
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

    let timing_sample = if let Some(tcfg) = timing {
        for _ in 0..tcfg.warmup {
            graph.replay()?;
        }
        let iters = tcfg.iters.max(1);
        let mut samples = Vec::with_capacity(iters);
        for _ in 0..iters {
            let t0 = Instant::now();
            graph.replay()?;
            samples.push(t0.elapsed().as_secs_f64() * 1e6);
        }
        let bytes_moved: usize = bufs.iter().map(|b| b.initial_bytes.len()).sum();
        let primary_sym = steps.first().map_or("", |s| s.symbol);
        Some(summarize_timing_samples(
            &mut samples,
            primary_sym,
            bytes_moved,
        ))
    } else {
        None
    };

    Ok(GuardedRunResult {
        run1,
        run2,
        guard_corrupted: c1 || c2,
        timing: timing_sample,
    })
}

#[expect(
    clippy::too_many_lines,
    reason = "Executes guarded back-to-back RustCpuRuntime launches with canary verification plus optional wall-clock timing."
)]
fn run_cpu_rust_guarded_twice(
    rt: &RustCpuRuntime,
    bufs: &[GuardedBufArg],
    steps: &[DispatchStep<'_>],
    guard_bytes: usize,
    timing: Option<KernelTimingConfig>,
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

    let timing_sample = if let Some(tcfg) = timing {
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
        let step_scalars: Vec<Vec<RustCpuScalar>> = steps
            .iter()
            .map(|st| {
                st.scalars
                    .iter()
                    .map(|&s| match s {
                        ScalarArg::U32(v) => RustCpuScalar::U32(v),
                        ScalarArg::F32(v) => RustCpuScalar::F32(v),
                    })
                    .collect()
            })
            .collect();
        for _ in 0..tcfg.warmup {
            for (st, scalars) in steps.iter().zip(&step_scalars) {
                with_disjoint_logical_slices(
                    &mut host_bufs,
                    &st.buf_indices,
                    &logical_lens,
                    |slices| rt.dispatch(st.symbol, slices, scalars),
                )?;
            }
        }
        let iters = tcfg.iters.max(1);
        let mut samples = Vec::with_capacity(iters);
        for _ in 0..iters {
            let t0 = Instant::now();
            for (st, scalars) in steps.iter().zip(&step_scalars) {
                with_disjoint_logical_slices(
                    &mut host_bufs,
                    &st.buf_indices,
                    &logical_lens,
                    |slices| rt.dispatch(st.symbol, slices, scalars),
                )?;
            }
            samples.push(t0.elapsed().as_secs_f64() * 1e6);
        }
        let bytes_moved: usize = bufs.iter().map(|b| b.initial_bytes.len()).sum();
        let primary_sym = steps.first().map_or("", |s| s.symbol);
        Some(summarize_timing_samples(
            &mut samples,
            primary_sym,
            bytes_moved,
        ))
    } else {
        None
    };

    Ok(GuardedRunResult {
        run1,
        run2,
        guard_corrupted: c1 || c2,
        timing: timing_sample,
    })
}

pub(super) fn bf16_slice_to_bytes(vals: &[u16]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

pub(super) fn bytes_to_bf16_vec(bytes: &[u8]) -> Vec<u16> {
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&c| u16::from_le_bytes(c))
        .collect()
}

pub(super) fn f32_slice_to_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

pub(super) fn u32_slice_to_bytes(vals: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

pub(super) fn synth_bf16(elems: usize, suite: TestInputSuite, seed: u64) -> Vec<u16> {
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

pub(super) fn synth_nvfp4_weights(
    rows: usize,
    k: usize,
    stress: bool,
    seed: u64,
) -> (Vec<u8>, Vec<u8>, f32) {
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

pub(super) fn bf16_vec_to_f64(vals: &[u16]) -> Vec<f64> {
    vals.iter().map(|&b| bf16_to_f64(b)).collect()
}

pub(super) fn synth_mxfp4_weights(rows: usize, k: usize, seed: u64) -> (Vec<u8>, Vec<u8>) {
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

pub(super) fn concat_slices(slices: &[&[u8]]) -> Vec<u8> {
    let total: usize = slices.iter().map(|s| s.len()).sum();
    let mut out = Vec::with_capacity(total);
    for s in slices {
        out.extend_from_slice(s);
    }
    out
}

pub(super) fn bytes_to_f32_vec(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect()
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
            skipped_reason: None,
        });
    }
    Ok(())
}

/// Runs live GPU contract verification across all selected canonical kernel suites, optionally
/// capturing live per-kernel timing telemetry and binary/static audit stats for [`crate::perf_ledger`].
pub(crate) fn run_verify_with_telemetry(
    cfg: &VerifyConfig,
    timing: Option<KernelTimingConfig>,
) -> anyhow::Result<VerifyWithTelemetry> {
    ensure!(
        cfg.guard_canary_bytes >= 64 && cfg.guard_canary_bytes.is_multiple_of(4),
        "guard_canary_bytes must be a multiple of 4 and >= 64"
    );
    let (mut exec, programs) = GpuExecutor::open(cfg, timing)?;
    let target = exec.label().to_owned();
    let device_name = exec.device_name().to_owned();
    let backend_key = exec.backend_key().to_owned();
    let mut results = Vec::new();

    if cfg.suite.includes_norm() && suite_has_any_matching_kernel(cfg, VerifySuiteFilter::Norm) {
        verify_norm_suite(&mut exec, cfg, &mut results)?;
    }
    if cfg.suite.includes_gemm() && suite_has_any_matching_kernel(cfg, VerifySuiteFilter::Gemm) {
        verify_gemm_suite(&mut exec, cfg, &mut results)?;
    }
    if cfg.suite.includes_attn() && suite_has_any_matching_kernel(cfg, VerifySuiteFilter::Attn) {
        verify_attn_suite(&mut exec, cfg, &mut results)?;
    }
    if cfg.suite.includes_moe() && suite_has_any_matching_kernel(cfg, VerifySuiteFilter::Moe) {
        verify_moe_suite(&mut exec, cfg, &mut results)?;
    }
    if cfg.suite.includes_dflash() && suite_has_any_matching_kernel(cfg, VerifySuiteFilter::Dflash)
    {
        verify_dflash_suite(&mut exec, cfg, &mut results)?;
    }
    if cfg.suite.includes_mamba() && suite_has_any_matching_kernel(cfg, VerifySuiteFilter::Mamba) {
        verify_mamba_suite(&mut exec, cfg, &mut results)?;
    }
    if cfg.suite.includes_frontier()
        && suite_has_any_matching_kernel(cfg, VerifySuiteFilter::Frontier)
    {
        verify_frontier_suite(&mut exec, cfg, &mut results)?;
    }
    if cfg.suite.includes_spatial()
        && suite_has_any_matching_kernel(cfg, VerifySuiteFilter::Spatial)
    {
        verify_spatial_suite(&mut exec, cfg, &mut results)?;
    }
    if !cfg.lam_files.is_empty() {
        verify_extra_lam_files(&cfg.lam_files, &target, &mut results)?;
    }

    // Mark gracefully skipped kernels (e.g. CUDA-only Custom ops on ROCm) cleanly.
    if !exec.skipped_kernels.is_empty() {
        for r in &mut results {
            if let Some(reason) = exec.skipped_kernels.get(&r.kernel) {
                r.passed = true;
                r.failure_reason = None;
                r.skipped_reason = Some(reason.clone());
                r.max_abs_err = 0.0;
                r.rel_l2_err = 0.0;
                r.nonfinite_count = 0;
                r.guard_corrupted = false;
                r.deterministic = true;
            }
        }
    }

    if results.is_empty()
        && let Some(ref pat) = cfg.kernel_filter
    {
        bail!(
            "no canonical verification kernels matched `--kernel {pat}` (suite={:?})",
            cfg.suite
        );
    }

    let adversarial_pdl = exec.finalize_adversarial_pdl(cfg, &target)?;

    let audit_by_kernel = if timing.is_some() {
        exec.collect_kernel_audits(&programs)
    } else {
        BTreeMap::new()
    };

    let total = results.len();
    let passed_count = results.iter().filter(|r| r.passed).count();
    let failed_count = total - passed_count;
    let report = VerifyReport {
        target,
        device_name,
        sanitized: cfg.sanitize,
        total,
        passed_count,
        failed_count,
        passed: failed_count == 0,
        results,
    };

    Ok(VerifyWithTelemetry {
        report,
        timings: exec.timing_log,
        audit_by_kernel,
        backend_key,
        adversarial_pdl,
    })
}

/// Runs live GPU contract verification across all selected canonical kernel suites (plus optional
/// static `.lam` memory-model checks) and returns a structured [`VerifyReport`].
pub fn verify_canonical_contracts(cfg: &VerifyConfig) -> anyhow::Result<VerifyReport> {
    run_verify_with_telemetry(cfg, None).map(|v| v.report)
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

fn verify_frontier_suite(
    exec: &mut GpuExecutor,
    cfg: &VerifyConfig,
    results: &mut Vec<VerifyCaseResult>,
) -> anyhow::Result<()> {
    frontier_core::verify_frontier_core_suite(exec, cfg, results)?;
    frontier_moe::verify_frontier_moe_suite(exec, cfg, results)?;
    frontier_quant::verify_frontier_quant_suite(exec, cfg, results)?;
    hy41_dfly::verify_hy41_dfly_suite(exec, cfg, results)?;
    Ok(())
}
