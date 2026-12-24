//! Adversarial PDL + `qNaN`-Poisoned `exit_early` Stress Mode (`laminar prove --adversarial-pdl`).
//!
//! Amplifies missing `griddepcontrol.wait` races and `#5088`-class `exit_early` NaN leakage on
//! Hopper/Blackwell CUDA (`sm_90a` / `sm_100a` / `sm_120a`):
//! 1. Launches a deliberately delayed adversarial producer kernel
//!    ([`ADVERSARIAL_PRODUCER_SYMBOL`]) on the same stream right before each PDL-enabled target
//!    kernel: it fires `griddepcontrol.launch_dependents` immediately, spins on `clock64()` for
//!    `delay_cycles`, and only writes the real input values at the very end (while the target's
//!    input buffer starts pre-poisoned with quiet NaNs).
//! 2. Pre-fills pure output buffers with quiet NaNs (`0x7FC0` BF16 qNaN / `0x7FC0_0000` F32 qNaN,
//!    never finite `0xAB`) and runs both normal shapes and safe empty-context edge shapes
//!    (`M=0`, `n_tokens=0`, `batch=0`) to expose early-exit NaN leakage and OOB hazards.
//! 3. Reports adversarial PDL outcomes cleanly in [`crate::perf_ledger::ProveReport`].

use std::{collections::BTreeSet, ffi::c_void, fmt::Write as _, path::Path};

use laminar_core::dsl::{TargetArch, reference_eval::bf16_to_f64};
use serde::{Deserialize, Serialize};

use crate::cuda::{CuDevicePtr, CuFunction, CudaRuntime};

use super::{
    BF16_QNAN_BITS, DispatchStep, F32_QNAN_BITS, GuardCanaryPattern, GuardedBufArg,
    OutputElemFormat, ScalarArg, fill_qnan_canary, verify_qnan_canary_intact,
};

/// Symbol name of the adversarial delayed PDL producer CUDA kernel.
pub const ADVERSARIAL_PRODUCER_SYMBOL: &str = "laminar_adversarial_pdl_producer";

/// Default GPU clock-cycle busy-wait delay used by the adversarial PDL producer (~100 us on sm_120a).
pub const DEFAULT_ADVERSARIAL_DELAY_CYCLES: u64 = 200_000;

/// Returns `true` iff `arch` supports hardware Programmatic Dependent Launch (`sm_90a`, `sm_100a`, `sm_120a`, `sm_121a`).
#[must_use]
pub const fn arch_supports_adversarial_pdl(arch: TargetArch) -> bool {
    arch.supports_pdl()
}

/// Emits standalone CUDA C++ source for [`ADVERSARIAL_PRODUCER_SYMBOL`].
///
/// The producer triggers `griddepcontrol.launch_dependents` immediately upon entry so the
/// dependent target kernel begins overlapping on the same stream, then busy-waits on `clock64()`
/// for `delay_cycles` before writing known values from `src` into `dst`. Any target kernel that
/// reads `dst` without a dominating `griddepcontrol.wait` observes the pre-filled `qNaN` poison.
#[must_use]
pub fn emit_adversarial_pdl_producer_cuda(delay_cycles: u64) -> String {
    let default_delay = delay_cycles.max(1);
    format!(
        r#"#include <stdint.h>

extern "C" __global__ void {ADVERSARIAL_PRODUCER_SYMBOL}(
    uint8_t* __restrict__ dst,
    const uint8_t* __restrict__ src,
    uint32_t n_bytes,
    uint64_t delay_cycles
) {{
    // Fire dependent launch immediately so any missing griddepcontrol.wait races
    // directly against the delayed writes below.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
    const uint64_t wait_cycles = (delay_cycles > 0ull) ? delay_cycles : {default_delay}ull;
    const uint64_t t0 = clock64();
    while ((clock64() - t0) < wait_cycles) {{
        // Deliberate busy-wait to widen the PDL overlap race window.
    }}
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t stride = gridDim.x * blockDim.x;
    const uint32_t n_u32 = n_bytes >> 2;
    uint32_t* __restrict__ dst32 = reinterpret_cast<uint32_t*>(dst);
    const uint32_t* __restrict__ src32 = reinterpret_cast<const uint32_t*>(src);
    for (uint32_t i = tid; i < n_u32; i += stride) {{
        dst32[i] = src32[i];
    }}
    for (uint32_t b = (n_u32 << 2) + tid; b < n_bytes; b += stride) {{
        dst[b] = src[b];
    }}
}}
"#
    )
}

/// Pre-fills an entire logical output buffer with quiet NaNs (`0x7FC0` for BF16 / `0x7FC0_0000`
/// for F32 — never finite `0xAB`) so unwritten elements or `#5088` early-exit leaks fail loudly.
pub fn poison_output_buffer_qnan(buf: &mut [u8], pattern: GuardCanaryPattern) {
    fill_qnan_canary(buf, pattern);
}

/// Result of scanning an output buffer for leaked `qNaN` poison or non-finite values.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct QNaNLeakReport {
    /// Total typed elements inspected.
    pub total_elems: usize,
    /// Number of non-finite (`NaN` or `±Inf`) elements observed.
    pub nonfinite_count: usize,
    /// Number of elements still containing the exact injected `qNaN` poison bit pattern.
    pub exact_qnan_poison_count: usize,
    /// First element index where a non-finite value was detected, if any.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub first_leak_index: Option<usize>,
}

impl QNaNLeakReport {
    /// Returns `true` iff zero non-finite / `qNaN` values leaked into the output buffer.
    #[must_use]
    pub const fn is_clean(&self) -> bool {
        self.nonfinite_count == 0
    }
}

/// Inspects `bytes` decoded as `fmt` for any non-finite or exact injected `qNaN` poison elements.
#[must_use]
pub fn detect_qnan_poison_leak(bytes: &[u8], fmt: OutputElemFormat) -> QNaNLeakReport {
    match fmt {
        OutputElemFormat::Bf16 => {
            let chunks = bytes.as_chunks::<2>().0;
            let mut nonfinite_count = 0usize;
            let mut exact_qnan_poison_count = 0usize;
            let mut first_leak_index = None;
            for (i, &c) in chunks.iter().enumerate() {
                let bits = u16::from_le_bytes(c);
                let val = bf16_to_f64(bits);
                if !val.is_finite() {
                    nonfinite_count += 1;
                    if bits == BF16_QNAN_BITS {
                        exact_qnan_poison_count += 1;
                    }
                    if first_leak_index.is_none() {
                        first_leak_index = Some(i);
                    }
                }
            }
            QNaNLeakReport {
                total_elems: chunks.len(),
                nonfinite_count,
                exact_qnan_poison_count,
                first_leak_index,
            }
        }
        OutputElemFormat::F32 => {
            let chunks = bytes.as_chunks::<4>().0;
            let mut nonfinite_count = 0usize;
            let mut exact_qnan_poison_count = 0usize;
            let mut first_leak_index = None;
            for (i, &c) in chunks.iter().enumerate() {
                let bits = u32::from_le_bytes(c);
                let val = f32::from_bits(bits);
                if !val.is_finite() {
                    nonfinite_count += 1;
                    if bits == F32_QNAN_BITS {
                        exact_qnan_poison_count += 1;
                    }
                    if first_leak_index.is_none() {
                        first_leak_index = Some(i);
                    }
                }
            }
            QNaNLeakReport {
                total_elems: chunks.len(),
                nonfinite_count,
                exact_qnan_poison_count,
                first_leak_index,
            }
        }
        OutputElemFormat::U32 => QNaNLeakReport {
            total_elems: bytes.len() / 4,
            nonfinite_count: 0,
            exact_qnan_poison_count: 0,
            first_leak_index: None,
        },
    }
}

/// Classification of one adversarial PDL stress case.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AdversarialPdlCaseKind {
    /// Normal-shape execution preceded by delayed `griddepcontrol.launch_dependents` producer and
    /// `qNaN`-poisoned pure output buffers.
    DelayedProducerQNaN,
    /// Edge / empty-context shape (`M=0`, `n_tokens=0`, `batch=0`) testing `#5088` early-exit safety.
    EmptyContextEdge,
}

/// Result of one adversarial PDL stress check.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AdversarialPdlCaseResult {
    /// Target kernel symbol.
    pub kernel: String,
    /// Descriptive case label (e.g. `"delayed_producer_qnan"` or `"edge_m0_qnan"`).
    pub case_name: String,
    /// Stress mode category.
    pub kind: AdversarialPdlCaseKind,
    /// Number of leaked `qNaN` / non-finite elements observed in output buffers.
    pub qnan_leaks: usize,
    /// `true` if any guard canary tail was corrupted.
    pub guard_corrupted: bool,
    /// `true` iff this adversarial stress case passed all checks.
    pub passed: bool,
    /// Optional failure or diagnostic detail.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub detail: Option<String>,
}

/// Aggregated report for `laminar prove --adversarial-pdl`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AdversarialPdlReport {
    /// `true` because `--adversarial-pdl` was requested.
    pub enabled: bool,
    /// `true` iff the active backend/arch supports live CUDA PDL execution (`sm_90a+`).
    pub active_on_target: bool,
    /// Busy-wait clock cycles configured on the adversarial producer.
    pub delay_cycles: u64,
    /// Distinct PDL-enabled kernels stressed.
    pub pdl_kernels_tested: usize,
    /// Overall verdict (`true` iff every executed adversarial case passed).
    pub passed: bool,
    /// Informational note (e.g. when skipped on non-CUDA or pre-`sm_90a` targets).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
    /// Per-case adversarial stress outcomes.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub cases: Vec<AdversarialPdlCaseResult>,
}

impl AdversarialPdlReport {
    /// Constructs a clean skipped report when `--adversarial-pdl` is requested on a target
    /// without hardware CUDA PDL (`Metal`, `ROCm`, `Vulkan`, `CPU`, or `sm_89`).
    #[must_use]
    pub fn inactive(delay_cycles: u64, reason: impl Into<String>) -> Self {
        Self {
            enabled: true,
            active_on_target: false,
            delay_cycles,
            pdl_kernels_tested: 0,
            passed: true,
            note: Some(reason.into()),
            cases: Vec::new(),
        }
    }

    /// Builds an active report from collected per-case results.
    #[must_use]
    pub fn from_cases(delay_cycles: u64, cases: Vec<AdversarialPdlCaseResult>) -> Self {
        let distinct: BTreeSet<&str> = cases.iter().map(|c| c.kernel.as_str()).collect();
        let passed = cases.iter().all(|c| c.passed);
        let note = if cases.is_empty() {
            Some("no PDL-enabled kernels selected in active filter".to_owned())
        } else {
            None
        };
        Self {
            enabled: true,
            active_on_target: true,
            delay_cycles,
            pdl_kernels_tested: distinct.len(),
            passed,
            note,
            cases,
        }
    }

    /// Formats a clean ASCII section appended to [`crate::perf_ledger::ProveReport::format_table`].
    #[must_use]
    pub fn format_table_section(&self) -> String {
        let mut out = String::new();
        let status_tag = if !self.active_on_target {
            "INACTIVE"
        } else if self.passed {
            "PASS"
        } else {
            "FAIL"
        };
        let _ = writeln!(
            out,
            "\n=== Adversarial PDL + qNaN Stress ({status_tag} | delay_cycles={} | pdl_kernels={}) ===",
            self.delay_cycles, self.pdl_kernels_tested
        );
        if let Some(ref note) = self.note {
            let _ = writeln!(out, "  note: {note}");
        }
        if !self.cases.is_empty() {
            let _ = writeln!(
                out,
                "{:<38} {:<24} {:<16} {:>10} {:>6} {:>6}",
                "KERNEL", "CASE", "MODE", "QNAN_LEAKS", "GUARD", "STATUS"
            );
            let _ = writeln!(out, "{}", "-".repeat(105));
            for c in &self.cases {
                let mode_s = match c.kind {
                    AdversarialPdlCaseKind::DelayedProducerQNaN => "delayed+qnan",
                    AdversarialPdlCaseKind::EmptyContextEdge => "empty-ctx",
                };
                let guard_s = if c.guard_corrupted { "FAIL" } else { "ok" };
                let st_s = if c.passed { "PASS" } else { "FAIL" };
                let _ = writeln!(
                    out,
                    "{:<38} {:<24} {:<16} {:>10} {:>6} {:>6}",
                    c.kernel, c.case_name, mode_s, c.qnan_leaks, guard_s, st_s
                );
                if let Some(ref d) = c.detail {
                    let _ = writeln!(out, "  -> {d}");
                }
            }
        }
        out
    }
}

/// Launches [`ADVERSARIAL_PRODUCER_SYMBOL`] on `rt.stream()` to copy `n_bytes` from `shadow_src`
/// into `target_dst` after spinning for `delay_cycles` clocks (having fired
/// `griddepcontrol.launch_dependents` up front).
///
/// # Safety
/// `target_dst` and `shadow_src` must be valid live CUDA device allocations of at least `n_bytes`.
pub(super) unsafe fn launch_adversarial_producer(
    rt: &CudaRuntime,
    producer_fn: CuFunction,
    target_dst: CuDevicePtr,
    shadow_src: CuDevicePtr,
    n_bytes: usize,
    delay_cycles: u64,
) -> anyhow::Result<()> {
    let mut dst_p = target_dst;
    let mut src_p = shadow_src;
    let mut n_b = u32::try_from(n_bytes).unwrap_or(u32::MAX);
    let mut delay = delay_cycles;
    let mut params: [*mut c_void; 4] = [
        (&raw mut dst_p).cast::<c_void>(),
        (&raw mut src_p).cast::<c_void>(),
        (&raw mut n_b).cast::<c_void>(),
        (&raw mut delay).cast::<c_void>(),
    ];
    let n_u32 = n_b.div_ceil(4).max(1);
    let grid_x = n_u32.div_ceil(256).clamp(1, 32);
    // SAFETY: Caller guarantees device allocations and `producer_fn` matches our emitted ABI.
    unsafe {
        rt.launch_raw(
            producer_fn,
            [grid_x, 1, 1],
            [256, 1, 1],
            0,
            rt.stream(),
            &mut params,
        )
    }
}

/// Runs safe empty-context edge shapes (`M=0` / `n_tokens=0` / `batch=0`) against selected
/// PDL-enabled CUDA kernels with `qNaN`-poisoned outputs and the delayed producer to catch
/// `#5088`-class early-exit hangs, OOB writes, and canary corruption.
#[expect(
    clippy::too_many_lines,
    reason = "Exercises safe empty-context edge shapes (M=0, n_tokens=0, batch=0) across canonical PDL kernels."
)]
pub(super) fn run_adversarial_pdl_edge_suite(
    rt: &mut CudaRuntime,
    cubin_path: &Path,
    producer_cubin_path: &Path,
    pdl_kernels: &BTreeSet<String>,
    guard_bytes: usize,
    delay_cycles: u64,
    out_cases: &mut Vec<AdversarialPdlCaseResult>,
) -> anyhow::Result<()> {
    let producer_fn = rt.load_cubin_symbol(producer_cubin_path, ADVERSARIAL_PRODUCER_SYMBOL)?;

    // Helper to execute a single empty-context edge dispatch with qNaN-poisoned outputs and
    // delayed producer on input buffer 0.
    let mut run_edge = |rt: &mut CudaRuntime,
                        symbol: &str,
                        case_name: &str,
                        bufs: &[GuardedBufArg],
                        step: &DispatchStep<'_>|
     -> anyhow::Result<()> {
        let target_fn = rt.load_cubin_symbol(cubin_path, symbol)?;
        let mut dev_ptrs: Vec<CuDevicePtr> = Vec::with_capacity(bufs.len());
        let mut host_staging: Vec<Vec<u8>> = Vec::with_capacity(bufs.len());
        for b in bufs {
            let n = b.initial_bytes.len();
            let total = n + guard_bytes;
            let ptr = rt.alloc(total)?;
            let mut staged = vec![0u8; total];
            if b.is_output && !b.is_inout {
                poison_output_buffer_qnan(&mut staged[..n], b.canary);
            } else {
                staged[..n].copy_from_slice(&b.initial_bytes);
            }
            fill_qnan_canary(&mut staged[n..], b.canary);
            rt.copy_htod(ptr, &staged)?;
            dev_ptrs.push(ptr);
            host_staging.push(staged);
        }

        // Feed input buffer 0 through the delayed adversarial producer if it is a non-empty input.
        let mut shadow_ptr: Option<CuDevicePtr> = None;
        if let Some(first_in) = bufs.first()
            && !first_in.is_output
            && !first_in.initial_bytes.is_empty()
        {
            let n = first_in.initial_bytes.len();
            let shadow = rt.alloc(n)?;
            rt.copy_htod(shadow, &first_in.initial_bytes)?;
            let mut poisoned_in = vec![0u8; n];
            poison_output_buffer_qnan(&mut poisoned_in, first_in.canary);
            rt.copy_htod(dev_ptrs[0], &poisoned_in)?;
            shadow_ptr = Some(shadow);
            // SAFETY: Both `dev_ptrs[0]` and `shadow` are valid live allocations of at least `n` bytes.
            unsafe {
                launch_adversarial_producer(rt, producer_fn, dev_ptrs[0], shadow, n, delay_cycles)?;
            }
        }

        let mut ptr_vals: Vec<CuDevicePtr> =
            step.buf_indices.iter().map(|&i| dev_ptrs[i]).collect();
        let mut scalar_u32s: Vec<u32> = step
            .scalars
            .iter()
            .map(|&s| match s {
                ScalarArg::U32(v) => v,
                ScalarArg::F32(v) => v.to_bits(),
            })
            .collect();
        let mut kparams: Vec<*mut c_void> = Vec::with_capacity(ptr_vals.len() + scalar_u32s.len());
        for p in &mut ptr_vals {
            kparams.push((&raw mut *p).cast::<c_void>());
        }
        for s in &mut scalar_u32s {
            kparams.push((&raw mut *s).cast::<c_void>());
        }

        // SAFETY: `target_fn` loaded from canonical bundle with matching ABI and live device buffers.
        let launch_res = unsafe {
            rt.launch_raw_pdl(
                target_fn,
                step.grid,
                step.block,
                0,
                rt.stream(),
                &mut kparams,
            )
            .and_then(|()| rt.sync())
        };

        let mut guard_corrupted = false;
        let mut detail = None;
        if let Err(e) = launch_res {
            detail = Some(format!("edge launch/sync failed: {e:#}"));
        } else {
            for (spec, &ptr) in bufs.iter().zip(&dev_ptrs) {
                let n = spec.initial_bytes.len();
                let mut back = vec![0u8; n + guard_bytes];
                rt.copy_dtoh(&mut back, ptr)?;
                if !verify_qnan_canary_intact(&back[n..], spec.canary) {
                    guard_corrupted = true;
                }
            }
            if guard_corrupted {
                detail = Some(
                    "empty-context edge launch corrupted trailing qNaN guard canary".to_owned(),
                );
            }
        }

        let _ = host_staging;
        if let Some(sp) = shadow_ptr {
            // SAFETY: Stream synchronized or failed; freeing temporary shadow allocation.
            let _ = unsafe { rt.free(sp) };
        }
        for p in dev_ptrs {
            // SAFETY: Stream synchronized or failed; freeing temporary edge buffers.
            let _ = unsafe { rt.free(p) };
        }

        let passed = detail.is_none() && !guard_corrupted;
        out_cases.push(AdversarialPdlCaseResult {
            kernel: symbol.to_owned(),
            case_name: case_name.to_owned(),
            kind: AdversarialPdlCaseKind::EmptyContextEdge,
            qnan_leaks: 0,
            guard_corrupted,
            passed,
            detail,
        });
        Ok(())
    };

    // 1. laminar_rmsnorm_bf16 with rows = 0 (M=0)
    if pdl_kernels.contains("laminar_rmsnorm_bf16") {
        let dim = 256usize;
        let bufs = vec![
            GuardedBufArg::input_bf16(&[0u16; 256]),
            GuardedBufArg::input_bf16(&[0x3F80u16; 256]),
            GuardedBufArg::output_bf16(256),
        ];
        let step = DispatchStep {
            symbol: "laminar_rmsnorm_bf16",
            buf_indices: vec![0, 1, 2],
            scalars: vec![
                ScalarArg::F32(1e-6),
                ScalarArg::U32(dim as u32),
                ScalarArg::U32(0),
                ScalarArg::U32(0),
            ],
            grid: [1, 1, 1],
            block: [256, 1, 1],
        };
        run_edge(rt, "laminar_rmsnorm_bf16", "edge_rows0_qnan", &bufs, &step)?;
    }

    // 2. laminar_swiglu_bf16 with n_elems = 0 (n_tokens=0)
    if pdl_kernels.contains("laminar_swiglu_bf16") {
        let bufs = vec![
            GuardedBufArg::input_bf16(&[0u16; 256]),
            GuardedBufArg::input_bf16(&[0u16; 256]),
            GuardedBufArg::output_bf16(256),
        ];
        let step = DispatchStep {
            symbol: "laminar_swiglu_bf16",
            buf_indices: vec![0, 1, 2],
            scalars: vec![ScalarArg::U32(0)],
            grid: [1, 1, 1],
            block: [256, 1, 1],
        };
        run_edge(
            rt,
            "laminar_swiglu_bf16",
            "edge_ntokens0_qnan",
            &bufs,
            &step,
        )?;
    }

    // 3. laminar_gemm_bf16 with M = 0
    if pdl_kernels.contains("laminar_gemm_bf16") {
        let bufs = vec![
            GuardedBufArg::input_bf16(&[0u16; 64]),
            GuardedBufArg::input_bf16(&vec![0u16; 64 * 64]),
            GuardedBufArg::output_bf16(64),
        ];
        let step = DispatchStep {
            symbol: "laminar_gemm_bf16",
            buf_indices: vec![0, 1, 2],
            scalars: vec![ScalarArg::U32(0), ScalarArg::U32(64), ScalarArg::U32(64)],
            grid: [1, 1, 1],
            block: [128, 1, 1],
        };
        run_edge(rt, "laminar_gemm_bf16", "edge_m0_qnan", &bufs, &step)?;
    }

    // 4. laminar_gqa_attn_bf16 with n_tokens = 0 (empty context)
    if pdl_kernels.contains("laminar_gqa_attn_bf16") {
        let bufs = vec![
            GuardedBufArg::input_bf16(&[0u16; 4 * 64]),
            GuardedBufArg::input_bf16(&[0u16; 2 * 64]),
            GuardedBufArg::input_bf16(&[0u16; 2 * 64]),
            GuardedBufArg::input_bf16(&[0u16; 4 * 64]),
            GuardedBufArg::output_bf16(4 * 64),
        ];
        let step = DispatchStep {
            symbol: "laminar_gqa_attn_bf16",
            buf_indices: vec![0, 1, 2, 3, 4],
            scalars: vec![
                ScalarArg::U32(0),
                ScalarArg::U32(0),
                ScalarArg::U32(4),
                ScalarArg::U32(2),
                ScalarArg::U32(64),
                ScalarArg::F32(0.125),
                ScalarArg::U32(0),
                ScalarArg::U32(64),
                ScalarArg::U32(0),
                ScalarArg::U32(0),
            ],
            grid: [1, 1, 1],
            block: [128, 1, 1],
        };
        run_edge(
            rt,
            "laminar_gqa_attn_bf16",
            "edge_empty_ctx_qnan",
            &bufs,
            &step,
        )?;
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use laminar_core::dsl::reference_eval::f64_to_bf16;

    use super::*;

    #[test]
    fn adversarial_producer_cuda_emission_contains_pdl_and_busy_wait() {
        let src = emit_adversarial_pdl_producer_cuda(DEFAULT_ADVERSARIAL_DELAY_CYCLES);
        assert!(src.contains(ADVERSARIAL_PRODUCER_SYMBOL));
        assert!(src.contains("griddepcontrol.launch_dependents;"));
        assert!(src.contains("__CUDA_ARCH__ >= 900"));
        assert!(src.contains("clock64()"));
        assert!(src.contains("200000ull"));
        assert!(src.contains("dst32[i] = src32[i]"));
    }

    #[test]
    fn arch_supports_adversarial_pdl_matches_sm90a_and_blackwell_only() {
        assert!(arch_supports_adversarial_pdl(TargetArch::CudaSm90a));
        assert!(arch_supports_adversarial_pdl(TargetArch::CudaSm100a));
        assert!(arch_supports_adversarial_pdl(TargetArch::CudaSm120a));
        assert!(arch_supports_adversarial_pdl(TargetArch::CudaSm121a));
        assert!(!arch_supports_adversarial_pdl(TargetArch::CudaSm89));
        assert!(!arch_supports_adversarial_pdl(TargetArch::Metal));
        assert!(!arch_supports_adversarial_pdl(TargetArch::VulkanCoopMat));
        assert!(!arch_supports_adversarial_pdl(TargetArch::CpuNeon));
    }

    #[test]
    fn qnan_poison_and_leak_detection_catches_bf16_and_f32_leaks() {
        // 1. BF16: poisoned output buffer must NOT be finite (not 0xAB!) and every element must be caught.
        let mut bf16_buf = vec![0u8; 8 * 2];
        poison_output_buffer_qnan(&mut bf16_buf, GuardCanaryPattern::Bf16QNaN);
        assert_ne!(bf16_buf[0], 0xAB, "must use qNaN, not finite 0xAB fill");
        let full_leak = detect_qnan_poison_leak(&bf16_buf, OutputElemFormat::Bf16);
        assert!(!full_leak.is_clean());
        assert_eq!(full_leak.total_elems, 8);
        assert_eq!(full_leak.nonfinite_count, 8);
        assert_eq!(full_leak.exact_qnan_poison_count, 8);
        assert_eq!(full_leak.first_leak_index, Some(0));

        // Partial overwrite (simulating an exit_early bug leaving index 5 unwritten).
        for i in 0..8 {
            if i != 5 {
                let b = f64_to_bf16(i as f64 * 0.5).to_le_bytes();
                bf16_buf[2 * i] = b[0];
                bf16_buf[2 * i + 1] = b[1];
            }
        }
        let partial_leak = detect_qnan_poison_leak(&bf16_buf, OutputElemFormat::Bf16);
        assert!(!partial_leak.is_clean());
        assert_eq!(partial_leak.nonfinite_count, 1);
        assert_eq!(partial_leak.exact_qnan_poison_count, 1);
        assert_eq!(partial_leak.first_leak_index, Some(5));

        // Overwrite last element too -> clean!
        let b5 = f64_to_bf16(2.5).to_le_bytes();
        bf16_buf[10] = b5[0];
        bf16_buf[11] = b5[1];
        assert!(detect_qnan_poison_leak(&bf16_buf, OutputElemFormat::Bf16).is_clean());

        // 2. F32: exact 0x7FC0_0000 qNaN detection.
        let mut f32_buf = vec![0u8; 4 * 4];
        poison_output_buffer_qnan(&mut f32_buf, GuardCanaryPattern::F32QNaN);
        let f32_leak = detect_qnan_poison_leak(&f32_buf, OutputElemFormat::F32);
        assert!(!f32_leak.is_clean());
        assert_eq!(f32_leak.nonfinite_count, 4);
        assert_eq!(f32_leak.exact_qnan_poison_count, 4);
        assert_eq!(f32_leak.first_leak_index, Some(0));

        for i in 0..4 {
            f32_buf[4 * i..4 * i + 4].copy_from_slice(&(i as f32).to_le_bytes());
        }
        assert!(detect_qnan_poison_leak(&f32_buf, OutputElemFormat::F32).is_clean());
    }

    #[test]
    fn adversarial_pdl_report_table_formats_active_and_inactive_cleanly() {
        let inactive = AdversarialPdlReport::inactive(
            DEFAULT_ADVERSARIAL_DELAY_CYCLES,
            "requires CUDA sm_90a/sm_100a/sm_120a (active backend: metal-4.0)",
        );
        assert!(inactive.passed);
        let t1 = inactive.format_table_section();
        assert!(t1.contains("INACTIVE"));
        assert!(t1.contains("metal-4.0"));

        let active = AdversarialPdlReport::from_cases(
            DEFAULT_ADVERSARIAL_DELAY_CYCLES,
            vec![
                AdversarialPdlCaseResult {
                    kernel: "laminar_rmsnorm_bf16".to_owned(),
                    case_name: "delayed_producer_qnan".to_owned(),
                    kind: AdversarialPdlCaseKind::DelayedProducerQNaN,
                    qnan_leaks: 0,
                    guard_corrupted: false,
                    passed: true,
                    detail: None,
                },
                AdversarialPdlCaseResult {
                    kernel: "laminar_gqa_attn_bf16".to_owned(),
                    case_name: "edge_empty_ctx_qnan".to_owned(),
                    kind: AdversarialPdlCaseKind::EmptyContextEdge,
                    qnan_leaks: 2,
                    guard_corrupted: false,
                    passed: false,
                    detail: Some("2 qNaN poison elements leaked".to_owned()),
                },
            ],
        );
        assert!(!active.passed);
        assert_eq!(active.pdl_kernels_tested, 2);
        let t2 = active.format_table_section();
        assert!(t2.contains("FAIL"));
        assert!(t2.contains("laminar_gqa_attn_bf16"));
        assert!(t2.contains("2 qNaN poison elements leaked"));
    }
}
