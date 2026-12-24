//! Versioned Proof & Per-Kernel Performance Ledger (`laminar prove`).
//!
//! Combines live GPU/CPU contract verification (`f64` oracle accuracy, `0x7FC0` quiet-NaN guard
//! canaries, back-to-back byte-exact determinism), hardware binary/static audit (`audit_rocm`,
//! `audit_cubin_file`, `metal_tools` / `MetalPipelineStats`, `verify_program_memory_model`), and
//! live kernel timing (`Metal` `GPUStartTime`/`GPUEndTime`, `CUDA` `CuEvent`, `ROCm` `HipEvent`,
//! `Vulkan`/`CPU` `Instant`) into a versioned JSON performance ledger with automated regression,
//! spill, canary, and determinism gating.

use std::{
    collections::BTreeMap,
    fmt::Write as _,
    fs,
    path::Path,
    time::{SystemTime, UNIX_EPOCH},
};

use anyhow::{Context as _, ensure};
use laminar_core::dsl::TargetArch;
use serde::{Deserialize, Serialize};

use crate::verify::{
    AdversarialPdlReport, DEFAULT_GUARD_CANARY_BYTES, KernelTimingConfig, KernelTimingSample,
    VerifyCaseResult, VerifyConfig, VerifyReport, VerifySuiteFilter, VerifyTarget,
    run_verify_with_telemetry,
};

/// Current JSON schema version written and validated by [`PerfLedger`].
pub const PERF_LEDGER_SCHEMA_VERSION: u32 = 1;

/// Default maximum permitted latency regression percentage (`+5.0%`).
pub const DEFAULT_MAX_REGRESSION_PCT: f64 = 5.0;

/// Per-kernel proof & performance snapshot recorded inside a [`PerfLedger`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct KernelLedgerEntry {
    /// Canonical kernel symbol name.
    pub kernel: String,
    /// Representative verified case / shape descriptor.
    pub shape_desc: String,
    /// Median kernel latency in microseconds across timed iterations.
    pub median_us: f64,
    /// Minimum kernel latency in microseconds across timed iterations.
    pub min_us: f64,
    /// Effective memory bandwidth (`logical_bytes / (median_us * 1e3)` GB/s).
    pub effective_gb_s: f64,
    /// Hardware register count (CUDA registers or ROCm VGPRs when available).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub regs_or_vgprs: Option<u32>,
    /// Per-thread stack / register spill bytes (must be `0` or `None` to pass).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stack_bytes: Option<u32>,
    /// Static shared / LDS / threadgroup memory bytes when reported by backend.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lds_or_smem_bytes: Option<u32>,
    /// Count of static/binary audit policy violations.
    pub audit_violations: usize,
    /// Worst-case maximum absolute error `max |gpu - ref_f64|` across verified cases.
    pub max_abs_err: f64,
    /// Worst-case relative L2 error across verified cases.
    pub rel_l2_err: f64,
    /// `true` iff every buffer's trailing quiet-NaN guard canary remained 100% intact.
    pub canary_clean: bool,
    /// `true` iff back-to-back run 1 and run 2 produced byte-identical outputs.
    pub deterministic: bool,
}

impl KernelLedgerEntry {
    /// Evaluates standalone proof invariants (canary integrity, zero audit violations, zero
    /// stack/spill bytes, and bit-exact determinism), returning any failure diagnostics.
    #[must_use]
    pub fn check_invariants(&self) -> Vec<String> {
        let mut failures = Vec::new();
        if !self.canary_clean {
            failures.push("guard canary corrupted (OOB write detected)".to_owned());
        }
        if self.audit_violations > 0 {
            failures.push(format!("audit_violations={} > 0", self.audit_violations));
        }
        if let Some(sb) = self.stack_bytes
            && sb > 0
        {
            failures.push(format!(
                "stack_bytes={sb} > 0 (register spill / stack usage)"
            ));
        }
        if !self.deterministic {
            failures.push("non-deterministic output (run1 != run2)".to_owned());
        }
        failures
    }
}

/// Versioned JSON performance & proof ledger persisted across commits/CI runs.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PerfLedger {
    /// Ledger JSON schema version ([`PERF_LEDGER_SCHEMA_VERSION`]).
    pub schema_version: u32,
    /// Resolved target label (e.g. `"metal-4.0"`, `"cuda-sm120a"`, `"rocm-gfx1201"`).
    pub target: String,
    /// Coarse backend family (`"metal"`, `"cuda"`, `"rocm"`, `"vulkan"`, `"cpu"`).
    pub backend: String,
    /// UNIX epoch timestamp (seconds) when this ledger was recorded.
    pub recorded_at_unix: u64,
    /// Per-kernel proof & timing entries keyed by canonical kernel name.
    pub entries: BTreeMap<String, KernelLedgerEntry>,
}

impl PerfLedger {
    /// Creates a new versioned ledger stamped with the current UNIX timestamp.
    #[must_use]
    pub fn new(
        target: impl Into<String>,
        backend: impl Into<String>,
        entries: BTreeMap<String, KernelLedgerEntry>,
    ) -> Self {
        let recorded_at_unix = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_secs());
        Self {
            schema_version: PERF_LEDGER_SCHEMA_VERSION,
            target: target.into(),
            backend: backend.into(),
            recorded_at_unix,
            entries,
        }
    }

    /// Loads and validates a [`PerfLedger`] JSON file from disk.
    pub fn load(path: &Path) -> anyhow::Result<Self> {
        let text = fs::read_to_string(path)
            .with_context(|| format!("failed to read perf ledger at {}", path.display()))?;
        let ledger: Self = serde_json::from_str(&text)
            .with_context(|| format!("failed to parse perf ledger JSON at {}", path.display()))?;
        ensure!(
            ledger.schema_version == PERF_LEDGER_SCHEMA_VERSION,
            "unsupported perf ledger schema_version={} at {} (expected {PERF_LEDGER_SCHEMA_VERSION})",
            ledger.schema_version,
            path.display()
        );
        Ok(ledger)
    }

    /// Writes this [`PerfLedger`] as pretty-printed JSON, creating parent directories if needed.
    pub fn save(&self, path: &Path) -> anyhow::Result<()> {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent).with_context(|| {
                format!("failed to create ledger directory {}", parent.display())
            })?;
        }
        let json = serde_json::to_string_pretty(self).context("serializing PerfLedger to JSON")?;
        fs::write(path, format!("{json}\n"))
            .with_context(|| format!("failed to write perf ledger to {}", path.display()))?;
        Ok(())
    }
}

/// Classification for a single kernel inside a [`LedgerComparisonReport`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LedgerEntryStatus {
    /// All invariants passed and latency stayed within `max_regression_pct`.
    Pass,
    /// All invariants passed and latency improved by more than 1.0%.
    Speedup,
    /// Latency regressed beyond `max_regression_pct` (with all other invariants clean).
    Regression,
    /// Kernel was not present in the baseline ledger and passed all standalone invariants.
    NewKernel,
    /// Failed a hard proof invariant (canary corruption, audit violation, spill/stack, or nondeterminism).
    Failed,
}

/// Per-kernel comparison row between baseline and current [`PerfLedger`]s.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct KernelComparisonRow {
    /// Kernel symbol name.
    pub kernel: String,
    /// Outcome classification.
    pub status: LedgerEntryStatus,
    /// Baseline median latency in microseconds (when present in baseline).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub baseline_median_us: Option<f64>,
    /// Current median latency in microseconds.
    pub current_median_us: f64,
    /// Signed percentage change `(current - baseline) / baseline * 100.0` (negative = speedup).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub delta_pct: Option<f64>,
    /// Failure reasons (empty when passing).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub failures: Vec<String>,
}

/// Structured comparison report produced by [`compare_ledgers`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LedgerComparisonReport {
    /// Maximum allowed latency regression percentage.
    pub max_regression_pct: f64,
    /// `true` iff every kernel in `current` passed all invariant and regression gates.
    pub passed: bool,
    /// Total kernels evaluated from `current`.
    pub total_checked: usize,
    /// Number of kernels passing all gates.
    pub passed_count: usize,
    /// Number of kernels with a meaningful speedup (`delta_pct <= -1.0%` and no failures).
    pub speedup_count: usize,
    /// Number of kernels exceeding `max_regression_pct`.
    pub regression_count: usize,
    /// Total kernels with at least one invariant or regression failure.
    pub failed_count: usize,
    /// Per-kernel comparison rows.
    pub rows: Vec<KernelComparisonRow>,
    /// Baseline kernels not present in `current` (informational, e.g. under `--kernel` filter).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub missing_from_current: Vec<String>,
}

/// Compares `current` against `baseline` under `max_regression_pct`.
///
/// Flags any kernel with:
/// - (a) `canary_clean == false`
/// - (b) `audit_violations > 0` or `stack_bytes > Some(0)`
/// - (c) `deterministic == false`
/// - (d) `median_us` regressed by `> max_regression_pct` relative to `baseline`
///
/// Reports speedups cleanly without failing.
#[must_use]
pub fn compare_ledgers(
    baseline: &PerfLedger,
    current: &PerfLedger,
    max_regression_pct: f64,
) -> LedgerComparisonReport {
    let mut rows = Vec::with_capacity(current.entries.len());
    let mut passed_count = 0usize;
    let mut speedup_count = 0usize;
    let mut regression_count = 0usize;
    let mut failed_count = 0usize;

    for (name, cur) in &current.entries {
        let invariant_failures = cur.check_invariants();
        let has_hard_failure = !invariant_failures.is_empty();
        let mut failures = invariant_failures;

        let base_entry = baseline.entries.get(name);
        let baseline_median_us = base_entry.map(|b| b.median_us);
        let delta_pct = baseline_median_us.and_then(|b| {
            if b > 0.0 && b.is_finite() && cur.median_us.is_finite() {
                Some(((cur.median_us - b) / b) * 100.0)
            } else {
                None
            }
        });

        let mut is_regression = false;
        if let (Some(b), Some(d)) = (baseline_median_us, delta_pct)
            && d > max_regression_pct
        {
            is_regression = true;
            regression_count += 1;
            failures.push(format!(
                "median_us regressed +{d:.2}% > +{max_regression_pct:.2}% ({b:.2}us -> {:.2}us)",
                cur.median_us
            ));
        }

        let status = if has_hard_failure {
            failed_count += 1;
            LedgerEntryStatus::Failed
        } else if is_regression {
            failed_count += 1;
            LedgerEntryStatus::Regression
        } else if base_entry.is_none() {
            passed_count += 1;
            LedgerEntryStatus::NewKernel
        } else if delta_pct.is_some_and(|d| d <= -1.0) {
            passed_count += 1;
            speedup_count += 1;
            LedgerEntryStatus::Speedup
        } else {
            passed_count += 1;
            LedgerEntryStatus::Pass
        };

        rows.push(KernelComparisonRow {
            kernel: name.clone(),
            status,
            baseline_median_us,
            current_median_us: cur.median_us,
            delta_pct,
            failures,
        });
    }

    let missing_from_current: Vec<String> = baseline
        .entries
        .keys()
        .filter(|k| !current.entries.contains_key(*k))
        .cloned()
        .collect();

    LedgerComparisonReport {
        max_regression_pct,
        passed: failed_count == 0,
        total_checked: current.entries.len(),
        passed_count,
        speedup_count,
        regression_count,
        failed_count,
        rows,
        missing_from_current,
    }
}

/// Configuration for running [`prove_canonical_kernels`].
#[derive(Clone, Debug)]
pub struct ProveConfig {
    /// Target execution backend (`Auto`, `Metal`, `Metal3`, `Cuda`, `Rocm`, `Vulkan`, `Cpu`).
    pub backend: VerifyTarget,
    /// Optional comma-separated / `*`-wildcard kernel filter.
    pub kernel_filter: Option<String>,
    /// Canonical kernel suite filter (default `All`).
    pub suite: VerifySuiteFilter,
    /// Warmup launches per verified kernel before timing (default `3`).
    pub warmup: usize,
    /// Timed launches per verified kernel to compute `median_us` / `min_us` (default `10`).
    pub iters: usize,
    /// Include extended `ScaleRescaleStress` + `PartialTileAndRingWrap` stress contracts.
    pub stress: bool,
    /// Quiet-NaN guard canary tail size in bytes (default `4096`).
    pub guard_canary_bytes: usize,
    /// Device ordinal for CUDA/ROCm backends (default `0`).
    pub device_ordinal: i32,
    /// CUDA target architecture (default `CudaSm120a`).
    pub cuda_arch: TargetArch,
    /// ROCm target architecture (default `RocmGfx1201`).
    pub rocm_arch: TargetArch,
    /// Maximum allowed latency regression percentage vs baseline ledger (default `5.0`).
    pub max_regression_pct: f64,
    /// Enable adversarial PDL delayed-producer + `qNaN` output-poisoning & empty-context edge
    /// stress on CUDA `sm_90a` / `sm_100a` / `sm_120a`.
    pub adversarial_pdl: bool,
}

impl Default for ProveConfig {
    fn default() -> Self {
        Self {
            backend: VerifyTarget::Auto,
            kernel_filter: None,
            suite: VerifySuiteFilter::All,
            warmup: 3,
            iters: 10,
            stress: true,
            guard_canary_bytes: DEFAULT_GUARD_CANARY_BYTES,
            device_ordinal: 0,
            cuda_arch: TargetArch::CudaSm120a,
            rocm_arch: TargetArch::RocmGfx1201,
            max_regression_pct: DEFAULT_MAX_REGRESSION_PCT,
            adversarial_pdl: false,
        }
    }
}

/// Complete output of [`prove_canonical_kernels`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ProveReport {
    /// Recorded versioned performance & proof ledger for this run.
    pub ledger: PerfLedger,
    /// Underlying live verification report across all executed cases.
    pub verify_report: VerifyReport,
    /// Optional comparison report when a baseline ledger was supplied.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub comparison: Option<LedgerComparisonReport>,
    /// Optional adversarial PDL + `qNaN` stress report when `--adversarial-pdl` was enabled.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub adversarial_pdl: Option<AdversarialPdlReport>,
    /// Overall gate verdict (`true` iff verification, audit, canary, determinism, adversarial PDL, and regression gates all passed).
    pub passed: bool,
    /// Human-readable gate failure summaries (empty when `passed == true`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub gate_failures: Vec<String>,
}

impl ProveReport {
    /// Formats a crisp ASCII proof & perf-ledger summary table for CLI and CI logs.
    #[must_use]
    #[expect(
        clippy::too_many_lines,
        reason = "Formats multi-column proof & perf-ledger summary table with per-kernel failure diagnostics."
    )]
    pub fn format_table(&self) -> String {
        let mut out = String::new();
        let _ = writeln!(
            out,
            "Laminar Proof & Perf Ledger | target={} | backend={} | device={}",
            self.ledger.target, self.ledger.backend, self.verify_report.device_name
        );
        let _ = writeln!(
            out,
            "{:<38} {:<10} {:>10} {:>9} {:>14} {:>10} {:>12}",
            "KERNEL", "STATUS", "MEDIAN_US", "GB/S", "REGS/STACK", "MAX_ABS", "DELTA_BASE"
        );
        let _ = writeln!(out, "{}", "-".repeat(109));

        let cmp_map: BTreeMap<&str, &KernelComparisonRow> = self
            .comparison
            .as_ref()
            .map(|c| {
                c.rows
                    .iter()
                    .map(|r| (r.kernel.as_str(), r))
                    .collect::<BTreeMap<_, _>>()
            })
            .unwrap_or_default();

        let verify_failed_kernels: BTreeMap<&str, Vec<&str>> = {
            let mut m: BTreeMap<&str, Vec<&str>> = BTreeMap::new();
            for r in &self.verify_report.results {
                if !r.passed {
                    m.entry(r.kernel.as_str())
                        .or_default()
                        .push(r.failure_reason.as_deref().unwrap_or("verification failed"));
                }
            }
            m
        };

        for (name, entry) in &self.ledger.entries {
            let mut reasons = entry.check_invariants();
            if let Some(vf) = verify_failed_kernels.get(name.as_str()) {
                for r in vf {
                    reasons.push((*r).to_owned());
                }
            }
            let cmp_row = cmp_map.get(name.as_str()).copied();
            if let Some(row) = cmp_row {
                for f in &row.failures {
                    if !reasons.contains(f) {
                        reasons.push(f.clone());
                    }
                }
            }

            let status = if !reasons.is_empty() {
                if cmp_row.is_some_and(|r| r.status == LedgerEntryStatus::Regression)
                    && entry.check_invariants().is_empty()
                    && !verify_failed_kernels.contains_key(name.as_str())
                {
                    "REGRESS"
                } else {
                    "FAIL"
                }
            } else if let Some(row) = cmp_row {
                match row.status {
                    LedgerEntryStatus::Speedup => "SPEEDUP",
                    LedgerEntryStatus::NewKernel => "NEW",
                    LedgerEntryStatus::Pass => "PASS",
                    LedgerEntryStatus::Regression => "REGRESS",
                    LedgerEntryStatus::Failed => "FAIL",
                }
            } else {
                "PASS"
            };

            let regs_stack = format_regs_stack(
                entry.regs_or_vgprs,
                entry.stack_bytes,
                entry.lds_or_smem_bytes,
            );
            let delta_s = cmp_row
                .and_then(|r| r.delta_pct)
                .map_or_else(|| "-".to_owned(), |d| format!("{d:+.1}%"));

            let _ = writeln!(
                out,
                "{:<38} {:<10} {:>10.2} {:>9.2} {:>14} {:>10.3e} {:>12}",
                entry.kernel,
                status,
                entry.median_us,
                entry.effective_gb_s,
                regs_stack,
                entry.max_abs_err,
                delta_s
            );
            for reason in &reasons {
                let _ = writeln!(out, "  -> {reason}");
            }
        }

        let _ = writeln!(out, "{}", "-".repeat(109));
        let total_k = self.ledger.entries.len();
        let verdict = if self.passed { "PASSED" } else { "FAILED" };
        if let Some(cmp) = &self.comparison {
            let _ = writeln!(
                out,
                "Summary: {verdict} | kernels={total_k} | passed={} | speedups={} | regressions={} | failed={} (max_regression_pct={:.1}%)",
                cmp.passed_count,
                cmp.speedup_count,
                cmp.regression_count,
                cmp.failed_count,
                cmp.max_regression_pct
            );
        } else {
            let _ = writeln!(
                out,
                "Summary: {verdict} | kernels={total_k} | verify_cases={}/{} passed",
                self.verify_report.passed_count, self.verify_report.total
            );
        }
        if let Some(ref adv) = self.adversarial_pdl {
            out.push_str(&adv.format_table_section());
        }
        out
    }
}

fn format_regs_stack(regs: Option<u32>, stack: Option<u32>, lds_or_smem: Option<u32>) -> String {
    match (regs, stack) {
        (Some(r), Some(s)) => format!("{r}r/{s}B"),
        (Some(r), None) => format!("{r}r/-"),
        (None, Some(s)) => format!("-/{s}B"),
        (None, None) => lds_or_smem.map_or_else(|| "-/-".to_owned(), |l| format!("-/{l}B lds")),
    }
}

/// Runs live contract verification, hardware/static auditing, and per-kernel timing across all
/// selected canonical kernels, builds a versioned [`PerfLedger`], and optionally compares against
/// a `baseline` ledger.
#[expect(
    clippy::too_many_lines,
    reason = "Orchestrates live contract verification, timing aggregation, binary audit attachment, and ledger comparison."
)]
pub fn prove_canonical_kernels(
    cfg: &ProveConfig,
    baseline: Option<&PerfLedger>,
) -> anyhow::Result<ProveReport> {
    let verify_cfg = VerifyConfig {
        target: cfg.backend,
        suite: cfg.suite,
        kernel_filter: cfg.kernel_filter.clone(),
        stress: cfg.stress,
        sanitize: false,
        guard_canary_bytes: cfg.guard_canary_bytes,
        device_ordinal: cfg.device_ordinal,
        cuda_arch: cfg.cuda_arch,
        rocm_arch: cfg.rocm_arch,
        lam_files: Vec::new(),
        adversarial_pdl: cfg.adversarial_pdl,
    };

    let timing_cfg = KernelTimingConfig {
        warmup: cfg.warmup,
        iters: cfg.iters.max(1),
    };
    let telemetry = run_verify_with_telemetry(&verify_cfg, Some(timing_cfg))?;

    // Group non-skipped VerifyCaseResults per kernel.
    let mut cases_by_kernel: BTreeMap<String, Vec<&VerifyCaseResult>> = BTreeMap::new();
    for res in &telemetry.report.results {
        if res.skipped_reason.is_some() {
            continue;
        }
        cases_by_kernel
            .entry(res.kernel.clone())
            .or_default()
            .push(res);
    }

    // Group timing samples per primary kernel symbol; pick the largest-footprint case as the
    // representative timing measurement (stable and deterministic across runs).
    let mut best_timing: BTreeMap<String, &KernelTimingSample> = BTreeMap::new();
    for sample in &telemetry.timings {
        best_timing
            .entry(sample.symbol.clone())
            .and_modify(|prev| {
                if sample.bytes_moved > prev.bytes_moved {
                    *prev = sample;
                }
            })
            .or_insert(sample);
    }

    let mut entries = BTreeMap::new();
    for (kernel, cases) in &cases_by_kernel {
        let shape_desc = if cases.len() == 1 {
            cases[0].case_name.clone()
        } else {
            format!("{} (+{} cases)", cases[0].case_name, cases.len() - 1)
        };
        let max_abs_err = cases.iter().map(|c| c.max_abs_err).fold(0.0_f64, f64::max);
        let rel_l2_err = cases.iter().map(|c| c.rel_l2_err).fold(0.0_f64, f64::max);
        let canary_clean = cases.iter().all(|c| !c.guard_corrupted);
        let deterministic = cases.iter().all(|c| c.deterministic);

        let (median_us, min_us, effective_gb_s) =
            best_timing.get(kernel).map_or((0.0, 0.0, 0.0), |t| {
                (t.median_us, t.min_us, t.effective_gb_s())
            });
        let audit = telemetry.audit_by_kernel.get(kernel);

        entries.insert(
            kernel.clone(),
            KernelLedgerEntry {
                kernel: kernel.clone(),
                shape_desc,
                median_us,
                min_us,
                effective_gb_s,
                regs_or_vgprs: audit.and_then(|a| a.regs_or_vgprs),
                stack_bytes: audit.and_then(|a| a.stack_bytes),
                lds_or_smem_bytes: audit.and_then(|a| a.lds_or_smem_bytes),
                audit_violations: audit.map_or(0, |a| a.audit_violations),
                max_abs_err,
                rel_l2_err,
                canary_clean,
                deterministic,
            },
        );
    }

    let ledger = PerfLedger::new(
        telemetry.report.target.clone(),
        telemetry.backend_key,
        entries,
    );

    let comparison = baseline.map(|base| compare_ledgers(base, &ledger, cfg.max_regression_pct));

    let mut gate_failures = Vec::new();
    if !telemetry.report.passed {
        gate_failures.push(format!(
            "{}/{} verification contracts failed",
            telemetry.report.failed_count, telemetry.report.total
        ));
    }
    for (name, entry) in &ledger.entries {
        for f in entry.check_invariants() {
            gate_failures.push(format!("{name}: {f}"));
        }
    }
    if let Some(ref cmp) = comparison
        && !cmp.passed
    {
        for row in &cmp.rows {
            for f in &row.failures {
                let msg = format!("{}: {f}", row.kernel);
                if !gate_failures.contains(&msg) {
                    gate_failures.push(msg);
                }
            }
        }
    }

    if let Some(ref adv) = telemetry.adversarial_pdl
        && !adv.passed
    {
        for c in &adv.cases {
            if !c.passed {
                let detail = c
                    .detail
                    .as_deref()
                    .unwrap_or("adversarial PDL stress failed");
                gate_failures.push(format!(
                    "{}: adversarial-pdl ({}) {detail}",
                    c.kernel, c.case_name
                ));
            }
        }
    }

    let passed = gate_failures.is_empty();
    Ok(ProveReport {
        ledger,
        verify_report: telemetry.report,
        comparison,
        adversarial_pdl: telemetry.adversarial_pdl,
        passed,
        gate_failures,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_entry(kernel: &str, median_us: f64) -> KernelLedgerEntry {
        KernelLedgerEntry {
            kernel: kernel.to_owned(),
            shape_desc: "standard_d256".to_owned(),
            median_us,
            min_us: (median_us - 0.5).max(0.5),
            effective_gb_s: 420.0,
            regs_or_vgprs: Some(48),
            stack_bytes: Some(0),
            lds_or_smem_bytes: Some(4096),
            audit_violations: 0,
            max_abs_err: 1.5e-3,
            rel_l2_err: 4.0e-4,
            canary_clean: true,
            deterministic: true,
        }
    }

    #[test]
    fn perf_ledger_schema_json_round_trip() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("ledgers/rocm_baseline.json");

        let mut entries = BTreeMap::new();
        entries.insert(
            "laminar_rmsnorm_bf16".to_owned(),
            sample_entry("laminar_rmsnorm_bf16", 12.5),
        );
        entries.insert(
            "laminar_swiglu_bf16".to_owned(),
            sample_entry("laminar_swiglu_bf16", 8.25),
        );
        let ledger = PerfLedger {
            schema_version: PERF_LEDGER_SCHEMA_VERSION,
            target: "rocm-gfx1201".to_owned(),
            backend: "rocm".to_owned(),
            recorded_at_unix: 1_760_000_000,
            entries,
        };

        ledger.save(&path).expect("save ledger");
        let loaded = PerfLedger::load(&path).expect("load ledger");
        assert_eq!(loaded, ledger);

        // Reject unsupported schema versions cleanly.
        let bad_path = dir.path().join("bad_schema.json");
        let mut bad = ledger;
        bad.schema_version = 999;
        bad.save(&bad_path).expect("save bad ledger");
        let err = PerfLedger::load(&bad_path).expect_err("must reject unknown schema version");
        assert!(
            err.to_string()
                .contains("unsupported perf ledger schema_version"),
            "unexpected error: {err:#}"
        );
    }

    #[test]
    fn compare_ledgers_detects_regression_above_threshold_and_passes_within_threshold() {
        let mut base_entries = BTreeMap::new();
        base_entries.insert(
            "laminar_rmsnorm_bf16".to_owned(),
            sample_entry("laminar_rmsnorm_bf16", 100.0),
        );
        base_entries.insert(
            "laminar_swiglu_bf16".to_owned(),
            sample_entry("laminar_swiglu_bf16", 50.0),
        );
        let baseline = PerfLedger::new("metal-4.0", "metal", base_entries);

        // Within 5.0% threshold (+4.0% and +0.0%) -> PASS.
        let mut ok_entries = BTreeMap::new();
        ok_entries.insert(
            "laminar_rmsnorm_bf16".to_owned(),
            sample_entry("laminar_rmsnorm_bf16", 104.0),
        );
        ok_entries.insert(
            "laminar_swiglu_bf16".to_owned(),
            sample_entry("laminar_swiglu_bf16", 50.0),
        );
        let ok_cur = PerfLedger::new("metal-4.0", "metal", ok_entries);
        let ok_rep = compare_ledgers(&baseline, &ok_cur, 5.0);
        assert!(ok_rep.passed);
        assert_eq!(ok_rep.regression_count, 0);
        assert_eq!(ok_rep.passed_count, 2);

        // Exceeds 5.0% threshold (+8.0%) -> REGRESSION failure!
        let mut reg_entries = BTreeMap::new();
        reg_entries.insert(
            "laminar_rmsnorm_bf16".to_owned(),
            sample_entry("laminar_rmsnorm_bf16", 108.0),
        );
        reg_entries.insert(
            "laminar_swiglu_bf16".to_owned(),
            sample_entry("laminar_swiglu_bf16", 50.0),
        );
        let reg_cur = PerfLedger::new("metal-4.0", "metal", reg_entries);
        let reg_rep = compare_ledgers(&baseline, &reg_cur, 5.0);
        assert!(!reg_rep.passed);
        assert_eq!(reg_rep.regression_count, 1);
        assert_eq!(reg_rep.failed_count, 1);
        let row = reg_rep
            .rows
            .iter()
            .find(|r| r.kernel == "laminar_rmsnorm_bf16")
            .expect("row");
        assert_eq!(row.status, LedgerEntryStatus::Regression);
        assert!((row.delta_pct.expect("delta") - 8.0).abs() < 1e-6);
        assert!(row.failures.iter().any(|f| f.contains("regressed")));
    }

    #[test]
    fn compare_ledgers_detects_spill_audit_canary_and_nondeterminism_failures() {
        let mut base_entries = BTreeMap::new();
        for name in ["k_spill", "k_audit", "k_canary", "k_nondet"] {
            base_entries.insert(name.to_owned(), sample_entry(name, 20.0));
        }
        let baseline = PerfLedger::new("rocm-gfx1201", "rocm", base_entries);

        let mut cur_entries = BTreeMap::new();
        // Even though every kernel is FASTER (15us vs 20us), hard invariants must fail!
        let mut spill = sample_entry("k_spill", 15.0);
        spill.stack_bytes = Some(16);
        cur_entries.insert("k_spill".to_owned(), spill);

        let mut audit = sample_entry("k_audit", 15.0);
        audit.audit_violations = 2;
        cur_entries.insert("k_audit".to_owned(), audit);

        let mut canary = sample_entry("k_canary", 15.0);
        canary.canary_clean = false;
        cur_entries.insert("k_canary".to_owned(), canary);

        let mut nondet = sample_entry("k_nondet", 15.0);
        nondet.deterministic = false;
        cur_entries.insert("k_nondet".to_owned(), nondet);

        let current = PerfLedger::new("rocm-gfx1201", "rocm", cur_entries);
        let rep = compare_ledgers(&baseline, &current, 5.0);
        assert!(!rep.passed);
        assert_eq!(rep.failed_count, 4);
        assert_eq!(rep.passed_count, 0);
        for row in &rep.rows {
            assert_eq!(row.status, LedgerEntryStatus::Failed);
            assert_ne!(row.failures.len(), 0);
        }
        assert!(
            rep.rows
                .iter()
                .find(|r| r.kernel == "k_spill")
                .expect("k_spill")
                .failures
                .iter()
                .any(|f| f.contains("stack_bytes=16"))
        );
        assert!(
            rep.rows
                .iter()
                .find(|r| r.kernel == "k_audit")
                .expect("k_audit")
                .failures
                .iter()
                .any(|f| f.contains("audit_violations=2"))
        );
        assert!(
            rep.rows
                .iter()
                .find(|r| r.kernel == "k_canary")
                .expect("k_canary")
                .failures
                .iter()
                .any(|f| f.contains("canary"))
        );
        assert!(
            rep.rows
                .iter()
                .find(|r| r.kernel == "k_nondet")
                .expect("k_nondet")
                .failures
                .iter()
                .any(|f| f.contains("non-deterministic"))
        );
    }

    #[test]
    fn compare_ledgers_reports_speedups_cleanly() {
        let mut base_entries = BTreeMap::new();
        base_entries.insert(
            "laminar_gemv_nvfp4_bf16".to_owned(),
            sample_entry("laminar_gemv_nvfp4_bf16", 100.0),
        );
        let baseline = PerfLedger::new("cuda-sm120a", "cuda", base_entries);

        let mut cur_entries = BTreeMap::new();
        cur_entries.insert(
            "laminar_gemv_nvfp4_bf16".to_owned(),
            sample_entry("laminar_gemv_nvfp4_bf16", 82.0),
        );
        let current = PerfLedger::new("cuda-sm120a", "cuda", cur_entries);

        let rep = compare_ledgers(&baseline, &current, 5.0);
        assert!(rep.passed);
        assert_eq!(rep.speedup_count, 1);
        assert_eq!(rep.regression_count, 0);
        assert_eq!(rep.failed_count, 0);
        assert_eq!(rep.rows[0].status, LedgerEntryStatus::Speedup);
        assert!((rep.rows[0].delta_pct.expect("delta") - (-18.0)).abs() < 1e-6);
    }

    #[test]
    fn prove_with_adversarial_pdl_reports_cleanly_on_non_cuda_backends() {
        let cfg = ProveConfig {
            backend: VerifyTarget::CpuRust,
            kernel_filter: Some("laminar_rmsnorm_bf16".to_owned()),
            warmup: 1,
            iters: 1,
            stress: false,
            guard_canary_bytes: 256,
            adversarial_pdl: true,
            ..ProveConfig::default()
        };
        let rep = prove_canonical_kernels(&cfg, None).expect("prove with adversarial_pdl on cpu");
        assert!(rep.passed);
        let adv = rep
            .adversarial_pdl
            .as_ref()
            .expect("adversarial_pdl report must be populated");
        assert!(adv.enabled);
        assert!(!adv.active_on_target);
        assert!(adv.passed);
        let table = rep.format_table();
        assert!(table.contains("Adversarial PDL + qNaN Stress"));
        assert!(table.contains("INACTIVE"));
    }
}
