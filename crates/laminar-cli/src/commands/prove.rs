//! `laminar prove` CLI subcommand: live proof + binary audit + per-kernel perf-ledger runner
//! with versioned JSON ledger recording and automated regression / spill / canary gating.

use std::path::{Path, PathBuf};

use anyhow::bail;
use clap::{Arg, ArgAction, Command, ValueHint, value_parser};
use laminar_runtime::{
    DEFAULT_MAX_REGRESSION_PCT, PerfLedger, ProveConfig, VerifyBackend, VerifySuiteFilter,
    prove_canonical_kernels,
};

pub(crate) fn prove_command() -> Command {
    Command::new("prove")
        .about(
            "Verify canonical kernels (f64 oracle + qNaN guard canaries + determinism), audit binaries, time kernels, and record/compare versioned perf ledgers",
        )
        .arg(
            Arg::new("backend")
                .long("backend")
                .visible_alias("target")
                .value_name("BACKEND")
                .default_value("auto")
                .help("Execution backend (auto, metal, metal3, cuda, rocm, vulkan, cpu, cpu-rust)"),
        )
        .arg(
            Arg::new("suite")
                .long("suite")
                .value_name("SUITE")
                .default_value("all")
                .help("Canonical kernel family filter (all, norm, gemm, attn, moe, dflash, mamba, frontier, spatial)"),
        )
        .arg(
            Arg::new("kernel")
                .long("kernel")
                .value_name("PATTERN")
                .action(ArgAction::Append)
                .help("Filter kernels by exact name, substring, or '*' wildcard (comma-separated or repeatable)"),
        )
        .arg(
            Arg::new("record_ledger")
                .long("record-ledger")
                .value_name("PATH")
                .value_hint(ValueHint::FilePath)
                .value_parser(value_parser!(PathBuf))
                .help("Write the recorded versioned JSON PerfLedger to PATH"),
        )
        .arg(
            Arg::new("compare_ledger")
                .long("compare-ledger")
                .value_name("PATH")
                .value_hint(ValueHint::FilePath)
                .value_parser(value_parser!(PathBuf))
                .help("Compare recorded results against baseline JSON PerfLedger at PATH"),
        )
        .arg(
            Arg::new("max_regression_pct")
                .long("max-regression-pct")
                .value_name("PCT")
                .value_parser(value_parser!(f64))
                .default_value("5.0")
                .help("Maximum permitted median latency regression percentage vs baseline ledger"),
        )
        .arg(
            Arg::new("warmup")
                .long("warmup")
                .value_name("N")
                .value_parser(value_parser!(usize))
                .default_value("3")
                .help("Warmup kernel launches before timing"),
        )
        .arg(
            Arg::new("iters")
                .long("iters")
                .value_name("N")
                .value_parser(value_parser!(usize))
                .default_value("10")
                .help("Timed kernel launches per verified kernel"),
        )
        .arg(
            Arg::new("adversarial_pdl")
                .long("adversarial-pdl")
                .action(ArgAction::SetTrue)
                .help("Enable adversarial delayed-producer PDL + qNaN output-poisoning & empty-context edge stress on CUDA sm_90a+"),
        )
        .arg(
            Arg::new("json")
                .long("json")
                .action(ArgAction::SetTrue)
                .help("Emit structured JSON ProveReport instead of a summary table"),
        )
}

#[expect(
    clippy::too_many_arguments,
    reason = "Direct CLI flag pass-through into ProveConfig and ledger I/O."
)]
pub(crate) fn run_prove(
    backend_str: &str,
    suite_str: &str,
    kernel_filter: Option<String>,
    record_ledger: Option<&Path>,
    compare_ledger: Option<&Path>,
    max_regression_pct: f64,
    warmup: usize,
    iters: usize,
    adversarial_pdl: bool,
    json: bool,
) -> anyhow::Result<()> {
    let backend = VerifyBackend::parse(backend_str)?;
    let suite = VerifySuiteFilter::parse(suite_str)?;
    let baseline = compare_ledger.map(PerfLedger::load).transpose()?;

    let cfg = ProveConfig {
        backend,
        kernel_filter,
        suite,
        warmup,
        iters: iters.max(1),
        max_regression_pct: if max_regression_pct.is_finite() {
            max_regression_pct
        } else {
            DEFAULT_MAX_REGRESSION_PCT
        },
        adversarial_pdl,
        ..ProveConfig::default()
    };

    let report = prove_canonical_kernels(&cfg, baseline.as_ref())?;

    if let Some(out_path) = record_ledger {
        report.ledger.save(out_path)?;
    }

    if json {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else {
        print!("{}", report.format_table());
    }

    if !report.passed {
        bail!(
            "laminar prove FAILED on {} ({}): {}",
            report.ledger.target,
            report.verify_report.device_name,
            report.gate_failures.join("; ")
        );
    }
    Ok(())
}
