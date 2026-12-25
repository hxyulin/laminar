//! Standalone Apple Silicon Metal microbenchmark & FP64 parity harness (`laminar bench-metal`).
//!
//! Compiles built-in Laminar Metal 4 `dense_moe_fast` / canonical stdlib kernels, custom `.metal`
//! files, or custom `.lam` files via [`crate::MetalRuntime`] and benchmarks BF16, FP8-B128, or
//! INT4-G128 GEMM/GEMV dispatches with optional `>= 200 MiB` SLC-cold weight cycling and
//! independent multi-threaded FP64 CPU reference verification.

use std::{fmt::Write as _, path::PathBuf};

use anyhow::bail;
use serde::{Deserialize, Serialize};

/// Target SLC-cold working set size in bytes (200 MiB, well above Apple M5 Max ~48–64 MiB SLC).
pub const SLC_COLD_TARGET_BYTES: usize = 200 * 1024 * 1024;

/// Weight / activation buffer layout supported by `laminar bench-metal`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MetalBenchDtype {
    /// Dense BF16 GEMM (`GemmDimsParams { m, n, k }`, 3 buffers: `x, w, y`).
    Bf16,
    /// Block-128x128 FP8 E4M3 GEMM (`GemmDimsParams { m, n, k }`, 4 buffers: `x, w, scales, y`).
    Fp8,
    /// Symmetric group-128 INT4 GEMM (`GemmDimsParams { m, n, k }`, 4 buffers: `x, w_packed, scales, y`).
    Int4,
    /// ModelOpt NVFP4 (FP4 E2M1 + group-16 E4M3FN + F32 `gs2`, 4 buffers: `x, w_u8, sc_u8, y`).
    Nvfp4,
}

impl MetalBenchDtype {
    /// Parses a CLI dtype string (`bf16`, `fp8`, `int4`, or `nvfp4`).
    pub fn parse(raw: &str) -> anyhow::Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "bf16" | "bfloat16" => Ok(Self::Bf16),
            "fp8" | "fp8-b128" | "fp8_b128" | "e4m3" => Ok(Self::Fp8),
            "int4" | "int4-g128" | "int4_g128" | "i4" => Ok(Self::Int4),
            "nvfp4" | "fp4" | "e2m1" => Ok(Self::Nvfp4),
            other => {
                bail!("unsupported --dtype `{other}` (expected one of: bf16, fp8, int4, nvfp4)")
            }
        }
    }

    /// Canonical short label.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Bf16 => "bf16",
            Self::Fp8 => "fp8",
            Self::Int4 => "int4",
            Self::Nvfp4 => "nvfp4",
        }
    }
}

/// Configuration for a single `laminar bench-metal` benchmark run.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MetalBenchConfig {
    /// Metal kernel entry point name (e.g. `laminar_gemm_fp8_b128_fast_u4_8l2r_t6`).
    pub kernel: String,
    /// Batch / token rows `M`.
    pub m: u32,
    /// Output columns `N`.
    pub n: u32,
    /// Inner reduction dimension `K`.
    pub k: u32,
    /// Buffer layout & weight encoding (`bf16`, `fp8`, `int4`).
    pub dtype: MetalBenchDtype,
    /// Optional explicit Metal threadgroup grid `[gx, gy, gz]`.
    pub grid: Option<[u32; 3]>,
    /// Optional explicit threads-per-threadgroup `[tx, ty, tz]`.
    pub threadgroup: Option<[u32; 3]>,
    /// Optional path to a custom `.metal` or `.lam` source file. When `None`, uses Laminar's
    /// built-in Metal 4 `dense_moe_fast` / canonical stdlib kernels.
    pub file: Option<PathBuf>,
    /// Allocate `>= 200 MiB` of independent weight instances and cycle per iteration to defeat SLC.
    pub slc_cold: bool,
    /// Warmup dispatches before timing.
    pub warmup: u32,
    /// Timed dispatches.
    pub iters: u32,
    /// Compute an independent FP64 CPU reference on instance 0 and report error metrics.
    pub verify_fp64: bool,
    /// Deterministic PRNG seed for synthetic inputs.
    pub seed: u64,
}

impl Default for MetalBenchConfig {
    fn default() -> Self {
        Self {
            kernel: String::new(),
            m: 1,
            n: 4096,
            k: 3072,
            dtype: MetalBenchDtype::Bf16,
            grid: None,
            threadgroup: None,
            file: None,
            slc_cold: false,
            warmup: 5,
            iters: 20,
            verify_fp64: false,
            seed: 0xD4_5E_A0_E4,
        }
    }
}

/// FP64 CPU reference parity summary for `laminar bench-metal --verify-fp64`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MetalBenchParity {
    /// Total output elements checked (`M * N`).
    pub num_elements: usize,
    /// Count of non-finite (`NaN` / `±Inf`) GPU output elements.
    pub non_finite_count: usize,
    /// Maximum absolute error `max |gpu - ref_f64|`.
    pub max_abs: f64,
    /// Maximum scale-normalized relative error `max |gpu - ref_f64| / max(|ref_f64|, rms_ref)`.
    pub max_rel: f64,
    /// Global L2 relative error `||gpu - ref_f64||_2 / ||ref_f64||_2`.
    pub rel_l2: f64,
    /// `true` iff all outputs are finite and `max_rel < 2e-2`.
    pub passed: bool,
}

/// Complete report emitted by [`run_metal_bench`].
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MetalBenchReport {
    /// Apple Silicon GPU device name.
    pub device_name: String,
    /// Whether the device supports Apple10 Metal 4 (`mpp::tensor_ops::matmul2d`).
    pub supports_metal4: bool,
    /// Benchmarked kernel entry point name.
    pub kernel: String,
    /// Source provenance (`builtin-metal4`, `builtin-stdlib`, `custom-metal`, `custom-lam`).
    pub source_kind: String,
    /// Dtype / buffer layout used.
    pub dtype: MetalBenchDtype,
    /// GEMM dimensions `[M, N, K]`.
    pub shape: [u32; 3],
    /// Dispatched threadgroup grid `[gx, gy, gz]`.
    pub grid: [u32; 3],
    /// Dispatched threads-per-threadgroup `[tx, ty, tz]`.
    pub threadgroup: [u32; 3],
    /// Whether `--slc-cold` multi-instance weight cycling was active.
    pub slc_cold: bool,
    /// Number of independent weight buffer instances allocated.
    pub weight_instances: usize,
    /// Total allocated weight working set in MiB.
    pub working_set_mib: f64,
    /// Effective DRAM bytes transferred per iteration (`x + w + scales + y`).
    pub bytes_per_iter: u64,
    /// Number of warmup iterations executed.
    pub warmup_iters: u32,
    /// Number of timed iterations executed.
    pub timed_iters: u32,
    /// Mean GPU time per iteration in microseconds.
    pub mean_us: f64,
    /// Median GPU time per iteration in microseconds.
    pub median_us: f64,
    /// Minimum GPU time per iteration in microseconds.
    pub min_us: f64,
    /// Sustained effective bandwidth in GB/s (decimal `1e9 B/s`, based on `median_us`).
    pub gbps: f64,
    /// Mean effective bandwidth in GB/s (decimal `1e9 B/s`, based on `mean_us`).
    pub mean_gbps: f64,
    /// Effective compute throughput in TFLOP/s (`2*M*N*K / median_s`).
    pub tflops: f64,
    /// Shader compilation / library load time in milliseconds.
    pub compile_ms: f64,
    /// Optional FP64 reference parity result.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parity: Option<MetalBenchParity>,
}

impl MetalBenchReport {
    /// Formats a compact, human-readable benchmark report.
    #[must_use]
    pub fn format_summary(&self) -> String {
        let mut out = String::new();
        let _ = writeln!(
            out,
            "laminar bench-metal: {} on {} (metal4={})",
            self.kernel, self.device_name, self.supports_metal4
        );
        let _ = writeln!(
            out,
            "  shape=({},{},{})  dtype={}  source={}  grid=({},{},{})  tg=({},{},{})",
            self.shape[0],
            self.shape[1],
            self.shape[2],
            self.dtype.as_str(),
            self.source_kind,
            self.grid[0],
            self.grid[1],
            self.grid[2],
            self.threadgroup[0],
            self.threadgroup[1],
            self.threadgroup[2],
        );
        let _ = writeln!(
            out,
            "  slc_cold={} ({} inst, {:.1} MiB)  bytes/iter={:.2} MiB  iters={} (warmup={})  compile={:.1} ms",
            self.slc_cold,
            self.weight_instances,
            self.working_set_mib,
            (self.bytes_per_iter as f64) / (1024.0 * 1024.0),
            self.timed_iters,
            self.warmup_iters,
            self.compile_ms,
        );
        let _ = writeln!(
            out,
            "  time: median={:.2} us/iter  mean={:.2} us/iter  min={:.2} us/iter",
            self.median_us, self.mean_us, self.min_us,
        );
        let _ = writeln!(
            out,
            "  perf: {:.1} GB/s (mean {:.1} GB/s)  {:.2} TFLOP/s",
            self.gbps, self.mean_gbps, self.tflops,
        );
        if let Some(ref p) = self.parity {
            let status = if p.passed { "PASS" } else { "FAIL" };
            let _ = writeln!(
                out,
                "  fp64: {status}  elems={}  max_abs={:.3e}  max_rel={:.3e}  rel_l2={:.3e}  non_finite={}",
                p.num_elements, p.max_abs, p.max_rel, p.rel_l2, p.non_finite_count,
            );
        }
        out
    }
}

/// Parses a comma-separated 3-tuple (`M,N,K` or `X,Y,Z`) into `[u32; 3]`.
pub fn parse_u32_triple(raw: &str, flag_name: &str) -> anyhow::Result<[u32; 3]> {
    let parts: Vec<&str> = raw.split(',').map(str::trim).collect();
    if parts.len() != 3 {
        bail!("{flag_name} expects 3 comma-separated integers (got `{raw}`)");
    }
    let a = parts[0]
        .parse::<u32>()
        .map_err(|e| anyhow::anyhow!("invalid first integer in {flag_name} `{raw}`: {e}"))?;
    let b = parts[1]
        .parse::<u32>()
        .map_err(|e| anyhow::anyhow!("invalid second integer in {flag_name} `{raw}`: {e}"))?;
    let c = parts[2]
        .parse::<u32>()
        .map_err(|e| anyhow::anyhow!("invalid third integer in {flag_name} `{raw}`: {e}"))?;
    Ok([a, b, c])
}

/// Infers the default `(grid, threadgroup)` launch geometry for Laminar's built-in Metal dense
/// GEMM/GEMV kernels when `--grid` / `--tg` are not explicitly overridden.
#[must_use]
pub fn infer_gemm_launch(kernel: &str, m: u32, n: u32) -> ([u32; 3], [u32; 3]) {
    if kernel.ends_with("_m4_sk4_8x16x64") {
        ([n.div_ceil(16), m.div_ceil(8), 1], [128, 1, 1])
    } else if kernel.ends_with("_m4_sk7_8x16x64") {
        ([n.div_ceil(16), m.div_ceil(8), 1], [224, 1, 1])
    } else if kernel.ends_with("_m4_sk14_8x16x64") {
        ([n.div_ceil(16), m.div_ceil(8), 1], [448, 1, 1])
    } else if kernel.ends_with("_m4_16x32x64") {
        ([n.div_ceil(32), m.div_ceil(16), 1], [128, 1, 1])
    } else if kernel.ends_with("_m4_64x32x64") {
        ([n.div_ceil(32), m.div_ceil(64), 1], [128, 1, 1])
    } else if kernel.ends_with("_m4_128x64x64") {
        ([n.div_ceil(64), m.div_ceil(128), 1], [128, 1, 1])
    } else if kernel == "laminar_gemm_bf16_fast_1r_128b" {
        ([n.div_ceil(4), 1, 1], [128, 1, 1])
    } else if kernel == "laminar_gemm_bf16_fast_4r_128b"
        || kernel == "laminar_gemm_fp8_b128_fast_4r_u4"
    {
        ([n.div_ceil(16), 1, 1], [128, 1, 1])
    } else if kernel == "laminar_gemm_bf16_fast_coop_1r" {
        ([n, 1, 1], [128, 1, 1])
    } else if kernel == "laminar_gemm_fp8_b128_fast_2r_u4_256"
        || kernel == "laminar_gemm_fp8_b128_fast_2r_u2_256"
    {
        ([n.div_ceil(16), 1, 1], [256, 1, 1])
    } else if kernel.starts_with("laminar_gemm_fp8_b128_fast_u4_16l1r_t") {
        ([n.div_ceil(8), 1, 1], [128, 1, 1])
    } else if kernel.starts_with("laminar_gemm_fp8_b128_fast_u4_8l1r_t")
        || kernel.starts_with("laminar_gemm_bf16_fast_16l2r_t")
    {
        ([n.div_ceil(16), 1, 1], [128, 1, 1])
    } else if kernel == "laminar_gemv_nvfp4_bf16" || kernel == "laminar_gemv_nvfp4_bf16_add" {
        ([n.div_ceil(8), 1, 1], [128, 1, 1])
    } else if kernel == "laminar_gemm_nvfp4_bf16" || kernel == "laminar_gemm_nvfp4_bf16_add" {
        ([n.div_ceil(16), m.div_ceil(16), 1], [256, 1, 1])
    } else if kernel == "laminar_gemm_nvfp4_prefill_bf16" {
        ([n.div_ceil(64), m.div_ceil(128), 1], [128, 1, 1])
    } else if kernel == "laminar_nvfp4_gemm_4r_h4_bf16_t8"
        || kernel == "laminar_nvfp4_gemm_4r_h4_f32_t8"
        || kernel.starts_with("laminar_nvfp4_gemm_fast_32l2r_")
        || kernel == "laminar_nvfp4_gemm_fast_u4_16l1r_t1"
        || kernel == "laminar_nvfp4_gemm_fast_u2_16l1r_t1"
        || kernel.starts_with("laminar_nvfp4_gemm_u4_16l1r_")
    {
        ([n.div_ceil(8), 1, 1], [128, 1, 1])
    } else if kernel.starts_with("laminar_nvfp4_gemm_4r_h4_")
        || kernel.starts_with("laminar_nvfp4_gemm_fast_32l4r_")
        || kernel.starts_with("laminar_nvfp4_gemm_u4_8l1r_")
        || kernel.starts_with("laminar_nvfp4_gemm_u4_16l2r_")
    {
        ([n.div_ceil(16), 1, 1], [128, 1, 1])
    } else if kernel.starts_with("laminar_nvfp4_gemm_u4_8l2r_") {
        ([n.div_ceil(32), 1, 1], [128, 1, 1])
    } else if kernel.starts_with("laminar_nvfp4_gemm_u4_32l1r_") {
        ([n.div_ceil(4), 1, 1], [128, 1, 1])
    } else if kernel.starts_with("laminar_nvfp4_gemm_u4_sn_") {
        ([n.div_ceil(4), 1, 1], [64, 1, 1])
    } else if kernel.starts_with("laminar_gemm_fp8_b128_fast_u4_8l2r_t") {
        ([n.div_ceil(32), 1, 1], [128, 1, 1])
    } else if kernel.starts_with("laminar_gemm_fp8_b128_fast_u4_sn_t") {
        ([n.div_ceil(4), 1, 1], [64, 1, 1])
    } else if kernel.starts_with("laminar_gemm_fp8_b128_fast_u4_t") {
        ([n.div_ceil(4), 1, 1], [128, 1, 1])
    } else if kernel == "laminar_gemm_fp8_b128_bf16" {
        if m == 1 {
            ([n.div_ceil(16), 1, 1], [128, 1, 1])
        } else {
            ([n.div_ceil(16), m.div_ceil(4), 1], [128, 1, 1])
        }
    } else if kernel == "laminar_gemm_int4_g128_bf16" {
        ([n.div_ceil(4), m.div_ceil(4), 1], [128, 1, 1])
    } else if kernel == "laminar_gemm_bf16" {
        ([n.div_ceil(32), m.div_ceil(32), 1], [128, 1, 1])
    } else {
        // Covers fast_2r_128b, bf16_fast_t*, fp8_fast_2r_u4/u2, fp8_fast_t*, int4_fast_u4_*.
        ([n.div_ceil(8), 1, 1], [128, 1, 1])
    }
}

/// Computes effective DRAM bytes transferred per iteration for `(m, n, k, dtype)`.
#[must_use]
pub fn gemm_bytes_per_iter(m: u32, n: u32, k: u32, dtype: MetalBenchDtype) -> u64 {
    let m64 = u64::from(m);
    let n64 = u64::from(n);
    let k64 = u64::from(k);
    let x_bytes = m64 * k64 * 2;
    let y_bytes = m64 * n64 * 2;
    let w_bytes = match dtype {
        MetalBenchDtype::Bf16 => n64 * k64 * 2,
        MetalBenchDtype::Fp8 => {
            let nb = n64.div_ceil(128);
            let kb = k64.div_ceil(128);
            n64 * k64 + nb * kb * 4
        }
        MetalBenchDtype::Int4 => {
            let kw = k64 / 8;
            let kg = k64.div_ceil(128);
            n64 * kw * 4 + n64 * kg * 2
        }
        MetalBenchDtype::Nvfp4 => n64 * (k64 / 2) + n64 * (k64 / 16),
    };
    x_bytes + w_bytes + y_bytes
}

/// Runs the standalone Apple Silicon Metal microbenchmark (and optional FP64 parity check).
#[cfg(target_os = "macos")]
pub fn run_metal_bench(cfg: &MetalBenchConfig) -> anyhow::Result<MetalBenchReport> {
    macos_impl::run_metal_bench_impl(cfg)
}

/// Unsupported platform stub on non-macOS hosts.
#[cfg(not(target_os = "macos"))]
pub fn run_metal_bench(_cfg: &MetalBenchConfig) -> anyhow::Result<MetalBenchReport> {
    bail!("`laminar bench-metal` requires macOS with an Apple Silicon Metal GPU")
}

#[cfg(target_os = "macos")]
mod macos_impl {
    use std::{fs, path::Path, time::Instant};

    use anyhow::{Context as _, bail, ensure};
    use laminar_core::{
        dsl::{
            CanonicalBundleSpec, CanonicalWeightPrecision, LaminarNvfp4Gemm4rParams,
            LaminarNvfp4GemmM4Params, e4m3_to_f32_alu, embedded_program,
            emit_canonical_metal4_fast_paths_source, emit_metal_bundle,
        },
        lang::parse_lam_module_with_imports,
    };

    use super::{
        MetalBenchConfig, MetalBenchDtype, MetalBenchParity, MetalBenchReport,
        SLC_COLD_TARGET_BYTES, gemm_bytes_per_iter, infer_gemm_launch,
    };
    use crate::{
        KernelCache, MetalBuffer, MetalLanguageVersion, MetalPipelineOptions, MetalRuntime,
        cpu_rust::{FP8_E4M3_LUT, bf16_to_f32, f32_to_bf16},
    };

    struct Rng(u64);

    impl Rng {
        const fn new(seed: u64) -> Self {
            Self(seed)
        }

        fn next_u64(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        }

        fn next_u32(&mut self) -> u32 {
            (self.next_u64() >> 32) as u32
        }

        fn next_f32(&mut self, lo: f32, hi: f32) -> f32 {
            let u = ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32);
            lo + u * (hi - lo)
        }
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct GemmDimsParams {
        m: u32,
        n: u32,
        k: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct GemvNvfp4Params {
        gs2: f32,
        n: u32,
        k: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct GemmNvfp4Params {
        gs2: f32,
        m: u32,
        n: u32,
        k: u32,
    }

    #[inline]
    fn e2m1_nib_to_f64(nib: u8) -> f64 {
        const LUT: [f64; 16] = [
            0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
        ];
        LUT[(nib & 0x0F) as usize]
    }

    fn pod_bytes<T: Copy>(val: &T) -> &[u8] {
        // SAFETY: `T` is a plain `#[repr(C)]` `Copy` POD struct.
        unsafe {
            std::slice::from_raw_parts(std::ptr::from_ref::<T>(val).cast::<u8>(), size_of::<T>())
        }
    }

    fn upload_slice<T: Copy>(rt: &MetalRuntime, data: &[T]) -> anyhow::Result<MetalBuffer> {
        let byte_len = std::mem::size_of_val(data);
        let mut buf = rt.alloc_buffer(byte_len.max(4))?;
        if byte_len > 0 {
            // SAFETY: `T` is plain `Copy` numeric data.
            let src = unsafe { std::slice::from_raw_parts(data.as_ptr().cast::<u8>(), byte_len) };
            buf.as_bytes_mut()[..byte_len].copy_from_slice(src);
        }
        Ok(buf)
    }

    fn clone_metal_buffer(rt: &MetalRuntime, src: &MetalBuffer) -> anyhow::Result<MetalBuffer> {
        let len = src.as_bytes().len();
        let mut dst = rt.alloc_buffer(len.max(4))?;
        if len > 0 {
            dst.as_bytes_mut()[..len].copy_from_slice(src.as_bytes());
        }
        Ok(dst)
    }

    fn source_defines_kernel(src: &str, entry: &str) -> bool {
        let needle_paren = format!("kernel void {entry}(");
        let needle_space = format!("kernel void {entry} ");
        src.contains(&needle_paren) || src.contains(&needle_space)
    }

    fn resolve_msl_source(kernel: &str, file: Option<&Path>) -> anyhow::Result<(String, String)> {
        if let Some(path) = file {
            let is_lam = path
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("lam"));
            if is_lam {
                let module = parse_lam_module_with_imports(path)
                    .map_err(|e| anyhow::anyhow!("failed to parse `{}`: {e}", path.display()))?;
                ensure!(
                    !module.kernels.is_empty(),
                    "`{}` defines no kernels",
                    path.display()
                );
                let selected = if let Some(prog) = module
                    .kernels
                    .iter()
                    .find(|k| k.name == kernel || k.entry_symbol.as_deref() == Some(kernel))
                {
                    vec![prog.clone()]
                } else if module.kernels.len() == 1 {
                    vec![module.kernels[0].clone()]
                } else {
                    bail!(
                        "kernel `{kernel}` not found in `{}` (available: {})",
                        path.display(),
                        module
                            .kernels
                            .iter()
                            .map(|k| k.name.as_str())
                            .collect::<Vec<_>>()
                            .join(", ")
                    );
                };
                let src = emit_metal_bundle(&selected)?;
                return Ok((src, "custom-lam".to_owned()));
            }
            let src = fs::read_to_string(path)
                .with_context(|| format!("failed to read Metal source `{}`", path.display()))?;
            return Ok((src, "custom-metal".to_owned()));
        }

        // Default: fast-compile Laminar's built-in `dense_moe_fast` Metal 4 bundle first.
        let mut dm_spec = CanonicalBundleSpec::default();
        dm_spec.weight_precisions.clear();
        dm_spec
            .weight_precisions
            .push(CanonicalWeightPrecision::Bf16);
        dm_spec.include_frontier_ops = false;
        let dm_src = emit_canonical_metal4_fast_paths_source(&dm_spec)?;
        if source_defines_kernel(&dm_src, kernel) {
            return Ok((dm_src, "builtin-metal4".to_owned()));
        }

        // Fast-compile NVFP4 fast-path bundle without unrelated frontier ops when matching NVFP4.
        let mut nv_spec = CanonicalBundleSpec::default();
        nv_spec.weight_precisions.clear();
        nv_spec
            .weight_precisions
            .push(CanonicalWeightPrecision::Nvfp4W4A16);
        nv_spec.include_frontier_ops = false;
        let nv_src = emit_canonical_metal4_fast_paths_source(&nv_spec)?;
        if source_defines_kernel(&nv_src, kernel) {
            return Ok((nv_src, "builtin-metal4-nvfp4".to_owned()));
        }

        // Next, check embedded canonical `.lam` stdlib kernels.
        if let Some(prog) = embedded_program(kernel) {
            let src = emit_metal_bundle(&[prog])?;
            return Ok((src, "builtin-stdlib".to_owned()));
        }

        // Finally, check the full set of Metal 4 fast paths (fp8_b32, nvfp4_fast, mhc, t16, etc.).
        let all_spec = CanonicalBundleSpec {
            include_frontier_ops: true,
            ..CanonicalBundleSpec::default()
        };
        let all_src = emit_canonical_metal4_fast_paths_source(&all_spec)?;
        if source_defines_kernel(&all_src, kernel) {
            return Ok((all_src, "builtin-metal4-all".to_owned()));
        }

        bail!(
            "kernel `{kernel}` was not found in Laminar's built-in Metal 4 fast paths or stdlib; \
             pass `--file <path.metal|.lam>` for external shaders"
        )
    }

    enum WeightInstance {
        Bf16 {
            w: MetalBuffer,
        },
        Fp8 {
            w: MetalBuffer,
            scales: MetalBuffer,
        },
        Int4 {
            w_packed: MetalBuffer,
            scales: MetalBuffer,
        },
        Nvfp4 {
            w_u8: MetalBuffer,
            sc_u8: MetalBuffer,
        },
    }

    enum HostWeights0 {
        Bf16 {
            w: Vec<u16>,
        },
        Fp8 {
            w: Vec<u8>,
            scales: Vec<f32>,
            kb: usize,
        },
        Int4 {
            w_packed: Vec<u32>,
            scales: Vec<u16>,
            kw: usize,
            kg: usize,
        },
        Nvfp4 {
            w_u8: Vec<u8>,
            sc_u8: Vec<u8>,
            gs2: f64,
        },
    }

    #[expect(
        clippy::too_many_lines,
        reason = "Computes independent FP64 oracle references across BF16, FP8, INT4, and NVFP4 formats."
    )]
    fn compute_fp64_reference(
        m: usize,
        n: usize,
        k: usize,
        x_bf16: &[u16],
        w0: &HostWeights0,
    ) -> Vec<f64> {
        let x_f64: Vec<f64> = x_bf16
            .iter()
            .map(|&bits| f64::from(bf16_to_f32(bits)))
            .collect();
        let mut expected = vec![0.0f64; m * n];
        let n_threads = if m * n * k >= 2_000_000 {
            std::thread::available_parallelism()
                .map_or(4, usize::from)
                .clamp(1, 8)
                .min(n.max(1))
        } else {
            1
        };

        let compute_row_range = |ni_start: usize, ni_end: usize| -> Vec<(usize, Vec<f64>)> {
            let mut w_row = vec![0.0f64; k];
            let mut out_rows = Vec::with_capacity(ni_end - ni_start);
            for ni in ni_start..ni_end {
                match w0 {
                    HostWeights0::Bf16 { w } => {
                        let base = ni * k;
                        for ki in 0..k {
                            w_row[ki] = f64::from(bf16_to_f32(w[base + ki]));
                        }
                    }
                    HostWeights0::Fp8 { w, scales, kb } => {
                        let base = ni * k;
                        let sb_row = (ni / 128) * kb;
                        for (blk, chunk) in w[base..base + k].chunks(128).enumerate() {
                            let sc = f64::from(scales[sb_row + blk]);
                            let k0 = blk * 128;
                            for (j, &byte) in chunk.iter().enumerate() {
                                w_row[k0 + j] = f64::from(FP8_E4M3_LUT[usize::from(byte)]) * sc;
                            }
                        }
                    }
                    HostWeights0::Int4 {
                        w_packed,
                        scales,
                        kw,
                        kg,
                    } => {
                        let w_base = ni * kw;
                        let s_base = ni * kg;
                        for word_idx in 0..*kw {
                            let word = w_packed[w_base + word_idx];
                            let k0 = word_idx * 8;
                            let sc = f64::from(bf16_to_f32(scales[s_base + (k0 / 128)]));
                            for nib in 0..8 {
                                let q = ((word >> (nib * 4)) & 0xFu32).cast_signed() - 8;
                                w_row[k0 + nib] = f64::from(q) * sc;
                            }
                        }
                    }
                    HostWeights0::Nvfp4 { w_u8, sc_u8, gs2 } => {
                        let half_k = k / 2;
                        let n_blk = k / 16;
                        let w_base = ni * half_k;
                        let s_base = ni * n_blk;
                        for blk in 0..n_blk {
                            let sf = f64::from(e4m3_to_f32_alu(sc_u8[s_base + blk] & 0x7F)) * gs2;
                            let k0 = blk * 16;
                            let wb = w_base + blk * 8;
                            for j in 0..8 {
                                let byte = w_u8[wb + j];
                                w_row[k0 + j * 2] = e2m1_nib_to_f64(byte & 0x0F) * sf;
                                w_row[k0 + j * 2 + 1] = e2m1_nib_to_f64(byte >> 4) * sf;
                            }
                        }
                    }
                }
                let mut col_vals = Vec::with_capacity(m);
                for mi in 0..m {
                    let x_row = &x_f64[mi * k..(mi + 1) * k];
                    let mut sum = 0.0f64;
                    for ki in 0..k {
                        sum += x_row[ki] * w_row[ki];
                    }
                    col_vals.push(sum);
                }
                out_rows.push((ni, col_vals));
            }
            out_rows
        };

        if n_threads == 1 {
            for (ni, vals) in compute_row_range(0, n) {
                for (mi, &v) in vals.iter().enumerate() {
                    expected[mi * n + ni] = v;
                }
            }
        } else {
            let chunk = n.div_ceil(n_threads);
            let partial: Vec<Vec<(usize, Vec<f64>)>> = std::thread::scope(|s| {
                let mut handles = Vec::with_capacity(n_threads);
                for tid in 0..n_threads {
                    let start = (tid * chunk).min(n);
                    let end = ((tid + 1) * chunk).min(n);
                    if start >= end {
                        continue;
                    }
                    handles.push(s.spawn(move || compute_row_range(start, end)));
                }
                handles
                    .into_iter()
                    .map(|h| h.join().expect("FP64 reference worker thread panicked"))
                    .collect()
            });
            for rows in partial {
                for (ni, vals) in rows {
                    for (mi, &v) in vals.iter().enumerate() {
                        expected[mi * n + ni] = v;
                    }
                }
            }
        }
        expected
    }

    fn evaluate_parity(y_buf: &MetalBuffer, expected: &[f64]) -> MetalBenchParity {
        let raw = y_buf.as_bytes();
        let num_elements = expected.len();
        let mut sum_ref_sq = 0.0f64;
        for &e in expected {
            sum_ref_sq += e * e;
        }
        let rms_ref = (sum_ref_sq / (num_elements.max(1) as f64)).sqrt();
        let denom_floor = rms_ref.max(1e-6);

        let mut non_finite_count = 0usize;
        let mut max_abs = 0.0f64;
        let mut max_rel = 0.0f64;
        let mut sum_err_sq = 0.0f64;

        for (i, &e) in expected.iter().enumerate() {
            let bits = u16::from_le_bytes([raw[2 * i], raw[2 * i + 1]]);
            let g = f64::from(bf16_to_f32(bits));
            if !g.is_finite() {
                non_finite_count += 1;
                continue;
            }
            let err = (g - e).abs();
            let rel = err / e.abs().max(denom_floor);
            max_abs = max_abs.max(err);
            max_rel = max_rel.max(rel);
            sum_err_sq += err * err;
        }
        let rel_l2 = if sum_ref_sq > 0.0 {
            (sum_err_sq / sum_ref_sq).sqrt()
        } else {
            sum_err_sq.sqrt()
        };
        let passed = non_finite_count == 0 && max_rel < 2e-2;
        MetalBenchParity {
            num_elements,
            non_finite_count,
            max_abs,
            max_rel,
            rel_l2,
            passed,
        }
    }

    #[expect(
        clippy::too_many_lines,
        reason = "Orchestrates Metal compilation, SLC-cold allocation, GPU timing, and optional FP64 parity."
    )]
    pub(super) fn run_metal_bench_impl(cfg: &MetalBenchConfig) -> anyhow::Result<MetalBenchReport> {
        ensure!(
            !cfg.kernel.trim().is_empty(),
            "--kernel must be a non-empty Metal entry point name"
        );
        ensure!(
            cfg.m > 0 && cfg.n > 0 && cfg.k > 0,
            "--shape M,N,K must have all positive dimensions (got {},{},{})",
            cfg.m,
            cfg.n,
            cfg.k
        );
        if cfg.dtype == MetalBenchDtype::Int4 {
            ensure!(
                cfg.k.is_multiple_of(8),
                "--dtype int4 requires K to be a multiple of 8 (got K={})",
                cfg.k
            );
        } else if cfg.dtype == MetalBenchDtype::Nvfp4 {
            ensure!(
                cfg.k.is_multiple_of(16),
                "--dtype nvfp4 requires K to be a multiple of 16 (got K={})",
                cfg.k
            );
        }

        let cache = KernelCache::default_dir()?;
        let rt = MetalRuntime::new(&cache)?;
        let device_name = rt.device_name();
        let supports_metal4 = rt.supports_metal4_mpp();

        let (default_grid, default_tg) = infer_gemm_launch(&cfg.kernel, cfg.m, cfg.n);
        let grid = cfg.grid.unwrap_or(default_grid);
        let threadgroup = cfg.threadgroup.unwrap_or(default_tg);

        let immutable_buffer_mask = match cfg.dtype {
            MetalBenchDtype::Bf16 => 0b011,
            MetalBenchDtype::Fp8 | MetalBenchDtype::Int4 | MetalBenchDtype::Nvfp4 => 0b0111,
        };
        let tg_total = threadgroup[0]
            .saturating_mul(threadgroup[1])
            .saturating_mul(threadgroup[2]);
        let pipe_opts = MetalPipelineOptions {
            tg_size_multiple_of_simd: tg_total.is_multiple_of(32),
            max_total_threads_per_tg: tg_total,
            immutable_buffer_mask,
            function_constants: &[],
        };

        let t_compile = Instant::now();
        let (msl_src, source_kind) = resolve_msl_source(&cfg.kernel, cfg.file.as_deref())?;
        let lib = rt.compile_library_with_version(&msl_src, MetalLanguageVersion::Auto)?;
        let pipe = rt
            .library_pipeline_with_options(&lib, &cfg.kernel, &pipe_opts)
            .with_context(|| format!("failed to load Metal pipeline `{}`", cfg.kernel))?;
        let compile_ms = t_compile.elapsed().as_secs_f64() * 1e3;

        let rows = cfg.m as usize;
        let cols = cfg.n as usize;
        let inner = cfg.k as usize;
        let mut rng = Rng::new(cfg.seed);

        let x_bf16: Vec<u16> = (0..rows * inner)
            .map(|_| f32_to_bf16(rng.next_f32(-0.5, 0.5)))
            .collect();
        let x_buf = upload_slice(&rt, &x_bf16)?;
        let mut y_buf = rt.alloc_buffer((rows * cols * 2).max(4))?;
        y_buf.as_bytes_mut().fill(0);

        let (inst0, host_w0, weight_inst_bytes) = match cfg.dtype {
            MetalBenchDtype::Bf16 => {
                let weights: Vec<u16> = (0..cols * inner)
                    .map(|_| f32_to_bf16(rng.next_f32(-0.5, 0.5)))
                    .collect();
                let w_buf = upload_slice(&rt, &weights)?;
                let bytes = cols * inner * 2;
                (
                    WeightInstance::Bf16 { w: w_buf },
                    HostWeights0::Bf16 { w: weights },
                    bytes,
                )
            }
            MetalBenchDtype::Fp8 => {
                let nb = cols.div_ceil(128);
                let kb = inner.div_ceil(128);
                let mut weights = vec![0u8; cols * inner];
                for byte in &mut weights {
                    let raw = (rng.next_u32() & 0xff) as u8;
                    // Avoid NaN (0x7f / 0xff) and extreme exponents for clean FP64/BF16 parity.
                    *byte = (raw & 0x80) | ((raw & 0x7f) % 0x58);
                }
                let scales: Vec<f32> = (0..nb * kb).map(|_| rng.next_f32(0.05, 0.25)).collect();
                let w_buf = upload_slice(&rt, &weights)?;
                let s_buf = upload_slice(&rt, &scales)?;
                let bytes = cols * inner + nb * kb * 4;
                (
                    WeightInstance::Fp8 {
                        w: w_buf,
                        scales: s_buf,
                    },
                    HostWeights0::Fp8 {
                        w: weights,
                        scales,
                        kb,
                    },
                    bytes,
                )
            }
            MetalBenchDtype::Int4 => {
                let kw = inner / 8;
                let kg = inner.div_ceil(128);
                let mut w_packed = vec![0u32; cols * kw];
                for word in &mut w_packed {
                    let mut pack = 0u32;
                    for nib in 0..8 {
                        let q = (rng.next_u32() % 15) + 1; // 1..=15 -> -7..=+7
                        pack |= (q & 0xFu32) << (nib * 4);
                    }
                    *word = pack;
                }
                let scales: Vec<u16> = (0..cols * kg)
                    .map(|_| f32_to_bf16(rng.next_f32(0.02, 0.20)))
                    .collect();
                let wp_buf = upload_slice(&rt, &w_packed)?;
                let s_buf = upload_slice(&rt, &scales)?;
                let bytes = cols * kw * 4 + cols * kg * 2;
                (
                    WeightInstance::Int4 {
                        w_packed: wp_buf,
                        scales: s_buf,
                    },
                    HostWeights0::Int4 {
                        w_packed,
                        scales,
                        kw,
                        kg,
                    },
                    bytes,
                )
            }
            MetalBenchDtype::Nvfp4 => {
                let half_k = inner / 2;
                let n_blk = inner / 16;
                let mut w_u8 = vec![0u8; cols * half_k];
                for byte in &mut w_u8 {
                    *byte = (rng.next_u32() & 0xFF) as u8;
                }
                let mut sc_u8 = vec![0u8; cols * n_blk];
                for s in &mut sc_u8 {
                    // Positive finite E4M3FN scales matching ModelOpt checkpoints.
                    *s = (0x20 + (rng.next_u32() % 40)) as u8;
                }
                let gs2 = 0.03125f32;
                let w_buf = upload_slice(&rt, &w_u8)?;
                let s_buf = upload_slice(&rt, &sc_u8)?;
                let bytes = cols * half_k + cols * n_blk;
                (
                    WeightInstance::Nvfp4 {
                        w_u8: w_buf,
                        sc_u8: s_buf,
                    },
                    HostWeights0::Nvfp4 {
                        w_u8,
                        sc_u8,
                        gs2: f64::from(gs2),
                    },
                    bytes,
                )
            }
        };

        let num_insts = if cfg.slc_cold {
            SLC_COLD_TARGET_BYTES
                .div_ceil(weight_inst_bytes.max(1))
                .clamp(2, 2048)
        } else {
            1
        };

        let mut instances = Vec::with_capacity(num_insts);
        instances.push(inst0);
        for _ in 1..num_insts {
            let cloned = match &instances[0] {
                WeightInstance::Bf16 { w } => WeightInstance::Bf16 {
                    w: clone_metal_buffer(&rt, w)?,
                },
                WeightInstance::Fp8 { w, scales } => WeightInstance::Fp8 {
                    w: clone_metal_buffer(&rt, w)?,
                    scales: clone_metal_buffer(&rt, scales)?,
                },
                WeightInstance::Int4 { w_packed, scales } => WeightInstance::Int4 {
                    w_packed: clone_metal_buffer(&rt, w_packed)?,
                    scales: clone_metal_buffer(&rt, scales)?,
                },
                WeightInstance::Nvfp4 { w_u8, sc_u8 } => WeightInstance::Nvfp4 {
                    w_u8: clone_metal_buffer(&rt, w_u8)?,
                    sc_u8: clone_metal_buffer(&rt, sc_u8)?,
                },
            };
            instances.push(cloned);
        }

        let params_buf: Vec<u8> = match cfg.dtype {
            MetalBenchDtype::Bf16 | MetalBenchDtype::Fp8 | MetalBenchDtype::Int4 => {
                let p = GemmDimsParams {
                    m: cfg.m,
                    n: cfg.n,
                    k: cfg.k,
                };
                pod_bytes(&p).to_vec()
            }
            MetalBenchDtype::Nvfp4 => {
                let gs2 = 0.03125f32;
                if cfg.kernel == "laminar_gemv_nvfp4_bf16"
                    || cfg.kernel == "laminar_gemv_nvfp4_bf16_add"
                {
                    let p = GemvNvfp4Params {
                        gs2,
                        n: cfg.n,
                        k: cfg.k,
                    };
                    pod_bytes(&p).to_vec()
                } else if cfg.kernel == "laminar_gemm_nvfp4_bf16"
                    || cfg.kernel == "laminar_gemm_nvfp4_bf16_add"
                    || cfg.kernel == "laminar_gemm_nvfp4_prefill_bf16"
                {
                    let p = GemmNvfp4Params {
                        gs2,
                        m: cfg.m,
                        n: cfg.n,
                        k: cfg.k,
                    };
                    pod_bytes(&p).to_vec()
                } else if cfg.kernel.starts_with("laminar_nvfp4_gemm_m4_") {
                    let p = LaminarNvfp4GemmM4Params {
                        m: cfg.m,
                        n: cfg.n,
                        k: cfg.k,
                        gs2,
                        add_inplace: 0,
                    };
                    pod_bytes(&p).to_vec()
                } else {
                    let p = LaminarNvfp4Gemm4rParams {
                        n: cfg.n,
                        k: cfg.k,
                        gs2,
                        add_inplace: 0,
                    };
                    pod_bytes(&p).to_vec()
                }
            }
        };
        let params_bytes = params_buf.as_slice();
        let dispatch_inst = |inst: &WeightInstance, y: &MetalBuffer, iters: u32| match inst {
            WeightInstance::Bf16 { w } => rt.dispatch_device_buffers(
                &pipe,
                &[&x_buf, w, y],
                params_bytes,
                grid,
                threadgroup,
                iters,
            ),
            WeightInstance::Fp8 { w, scales } => rt.dispatch_device_buffers(
                &pipe,
                &[&x_buf, w, scales, y],
                params_bytes,
                grid,
                threadgroup,
                iters,
            ),
            WeightInstance::Int4 { w_packed, scales } => rt.dispatch_device_buffers(
                &pipe,
                &[&x_buf, w_packed, scales, y],
                params_bytes,
                grid,
                threadgroup,
                iters,
            ),
            WeightInstance::Nvfp4 { w_u8, sc_u8 } => rt.dispatch_device_buffers(
                &pipe,
                &[&x_buf, w_u8, sc_u8, y],
                params_bytes,
                grid,
                threadgroup,
                iters,
            ),
        };

        let warmup_iters = cfg.warmup.max(1);
        let timed_iters = cfg.iters.max(1);

        let set_vecs: Vec<Vec<&MetalBuffer>> = instances
            .iter()
            .map(|inst| match inst {
                WeightInstance::Bf16 { w } => vec![&x_buf, w, &y_buf],
                WeightInstance::Fp8 { w, scales } => vec![&x_buf, w, scales, &y_buf],
                WeightInstance::Int4 { w_packed, scales } => vec![&x_buf, w_packed, scales, &y_buf],
                WeightInstance::Nvfp4 { w_u8, sc_u8 } => vec![&x_buf, w_u8, sc_u8, &y_buf],
            })
            .collect();
        let set_slices: Vec<&[&MetalBuffer]> = set_vecs.iter().map(Vec::as_slice).collect();

        // Adaptively ramp Apple Silicon GPU clocks out of idle DVFS P-state (~55 ms of GPU work,
        // capped at 150 ms wall time) so even short default runs measure sustained peak clocks.
        let mut ramp_gpu_secs = 0.0f64;
        let ramp_wall_start = Instant::now();
        let mut ramp_batch = warmup_iters.max(if cfg.slc_cold {
            u32::try_from(num_insts).unwrap_or(16).clamp(16, 64)
        } else {
            16
        });
        loop {
            let secs = rt.dispatch_device_buffer_sets(
                &pipe,
                &set_slices,
                params_bytes,
                grid,
                threadgroup,
                ramp_batch,
            )?;
            ramp_gpu_secs += secs;
            if ramp_gpu_secs >= 0.055 || ramp_wall_start.elapsed().as_secs_f64() >= 0.150 {
                break;
            }
            let remaining = (0.060 - ramp_gpu_secs).max(0.005);
            let per_it = (secs / f64::from(ramp_batch)).max(1e-6);
            #[expect(
                clippy::cast_sign_loss,
                reason = "`remaining` and `per_it` are strictly positive finite values."
            )]
            let next_batch = ((remaining / per_it).ceil() as u32).clamp(16, 1024);
            ramp_batch = next_batch;
        }

        // Measure 5 consecutive batched command buffers (all `timed_iters` encoded in one CB,
        // cycling across `set_slices` so `--slc-cold` streams >200 MiB from DRAM with zero
        // per-dispatch CB submit/wait overhead).
        let batch_samples = 5usize;
        let mut samples_us = Vec::with_capacity(batch_samples);
        for _ in 0..batch_samples {
            let secs = rt.dispatch_device_buffer_sets(
                &pipe,
                &set_slices,
                params_bytes,
                grid,
                threadgroup,
                timed_iters,
            )?;
            samples_us.push((secs * 1e6) / f64::from(timed_iters));
        }
        let mean_us = samples_us.iter().sum::<f64>() / (samples_us.len() as f64);
        samples_us.sort_by(f64::total_cmp);
        let min_us = samples_us[0];
        let median_us = samples_us[samples_us.len() / 2];

        let parity = if cfg.verify_fp64 {
            y_buf.as_bytes_mut().fill(0);
            let _ = dispatch_inst(&instances[0], &y_buf, 1)?;
            let expected = compute_fp64_reference(rows, cols, inner, &x_bf16, &host_w0);
            Some(evaluate_parity(&y_buf, &expected))
        } else {
            None
        };

        let bytes_per_iter = gemm_bytes_per_iter(cfg.m, cfg.n, cfg.k, cfg.dtype);
        let median_secs = (median_us * 1e-6).max(1e-12);
        let mean_secs = (mean_us * 1e-6).max(1e-12);
        let gbps = (bytes_per_iter as f64) / (median_secs * 1e9);
        let mean_gbps = (bytes_per_iter as f64) / (mean_secs * 1e9);
        let flops = 2.0 * f64::from(cfg.m) * f64::from(cfg.n) * f64::from(cfg.k);
        let tflops = flops / (median_secs * 1e12);
        let working_set_mib = ((weight_inst_bytes * num_insts) as f64) / (1024.0 * 1024.0);

        Ok(MetalBenchReport {
            device_name,
            supports_metal4,
            kernel: cfg.kernel.clone(),
            source_kind,
            dtype: cfg.dtype,
            shape: [cfg.m, cfg.n, cfg.k],
            grid,
            threadgroup,
            slc_cold: cfg.slc_cold,
            weight_instances: num_insts,
            working_set_mib,
            bytes_per_iter,
            warmup_iters,
            timed_iters,
            mean_us,
            median_us,
            min_us,
            gbps,
            mean_gbps,
            tflops,
            compile_ms,
            parity,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn infer_gemm_launch_covers_builtin_metal4_and_fp8_int4_variants() {
        assert_eq!(
            infer_gemm_launch("laminar_gemm_fp8_b128_fast_u4_8l2r_t6", 6, 4096),
            ([128, 1, 1], [128, 1, 1])
        );
        assert_eq!(
            infer_gemm_launch("laminar_gemm_fp8_b128_fast_u4_sn_t4", 4, 256),
            ([64, 1, 1], [64, 1, 1])
        );
        assert_eq!(
            infer_gemm_launch("laminar_gemm_fp8_b128_fast_2r_u4_256", 1, 4096),
            ([256, 1, 1], [256, 1, 1])
        );
        assert_eq!(
            infer_gemm_launch("laminar_gemm_bf16_m4_128x64x64", 130, 4096),
            ([64, 2, 1], [128, 1, 1])
        );
        assert_eq!(
            infer_gemm_launch("laminar_gemm_int4_g128_fast_u4_t6", 6, 4096),
            ([512, 1, 1], [128, 1, 1])
        );
        assert_eq!(
            infer_gemm_launch("laminar_nvfp4_gemm_fast_u4_16l1r_t1", 1, 3072),
            ([384, 1, 1], [128, 1, 1])
        );
        assert_eq!(
            infer_gemm_launch("laminar_nvfp4_gemm_fast_32l4r_t6", 6, 3072),
            ([192, 1, 1], [128, 1, 1])
        );
        assert_eq!(
            infer_gemm_launch("laminar_nvfp4_gemm_fast_32l2r_t8", 8, 1536),
            ([192, 1, 1], [128, 1, 1])
        );
        assert_eq!(
            infer_gemm_launch("laminar_nvfp4_gemm_m4_sk4_8x16x64", 6, 16384),
            ([1024, 1, 1], [128, 1, 1])
        );
        assert_eq!(
            infer_gemm_launch("laminar_nvfp4_gemm_m4_sk7_8x16x64", 6, 16384),
            ([1024, 1, 1], [224, 1, 1])
        );
        assert_eq!(
            infer_gemm_launch("laminar_nvfp4_gemm_m4_sk14_8x16x64", 8, 3072),
            ([192, 1, 1], [448, 1, 1])
        );
    }

    #[test]
    fn parse_triple_and_dtype_validate_inputs() {
        assert_eq!(
            parse_u32_triple("6,4096,3072", "--shape").unwrap(),
            [6, 4096, 3072]
        );
        assert!(parse_u32_triple("6,4096", "--shape").is_err());
        assert_eq!(
            MetalBenchDtype::parse("bf16").unwrap(),
            MetalBenchDtype::Bf16
        );
        assert_eq!(MetalBenchDtype::parse("fp8").unwrap(), MetalBenchDtype::Fp8);
        assert_eq!(
            MetalBenchDtype::parse("int4").unwrap(),
            MetalBenchDtype::Int4
        );
        assert_eq!(
            MetalBenchDtype::parse("nvfp4").unwrap(),
            MetalBenchDtype::Nvfp4
        );
        assert_eq!(
            MetalBenchDtype::parse("fp4").unwrap(),
            MetalBenchDtype::Nvfp4
        );
        assert!(MetalBenchDtype::parse("fp6").is_err());
    }

    #[test]
    fn gemm_bytes_per_iter_matches_layout_sizes() {
        // M=6, N=4096, K=3072 FP8: X=6*3072*2, W=4096*3072, S=32*24*4, Y=6*4096*2
        let expected = 6 * 3072 * 2 + 4096 * 3072 + 32 * 24 * 4 + 6 * 4096 * 2;
        assert_eq!(
            gemm_bytes_per_iter(6, 4096, 3072, MetalBenchDtype::Fp8),
            expected
        );
        // M=6, N=3072, K=16384 NVFP4: X=6*16384*2, W=3072*8192, S=3072*1024, Y=6*3072*2
        let expected_nvfp4 = 6 * 16384 * 2 + 3072 * 8192 + 3072 * 1024 + 6 * 3072 * 2;
        assert_eq!(
            gemm_bytes_per_iter(6, 3072, 16384, MetalBenchDtype::Nvfp4),
            expected_nvfp4
        );
    }
}
