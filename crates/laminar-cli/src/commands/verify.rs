//! `laminar verify` CLI subcommand: live GPU contract verification against pure-Rust `f64`
//! reference oracles, `0x7FC0` quiet-NaN guard canaries, `ScaleRescaleStress`, partial/ring-wrap
//! shapes, and bit-exact determinism.

use std::path::PathBuf;

use anyhow::bail;
use clap::{Arg, ArgAction, Command, ValueHint, value_parser};
use laminar_core::dsl::TargetArch;
use laminar_runtime::{
    DEFAULT_GUARD_CANARY_BYTES, VerifyConfig, VerifySuiteFilter, VerifyTarget,
    verify_canonical_contracts,
};

pub(crate) fn verify_command() -> Command {
    Command::new("verify")
        .about(
            "Verify canonical & .lam kernel contracts on live GPU against pure-Rust f64 oracles, qNaN guard canaries, ScaleRescaleStress, and bit-exact determinism",
        )
        .arg(
            Arg::new("target")
                .long("target")
                .value_name("TARGET")
                .default_value("auto")
                .help("Execution backend (auto, metal, metal3, cuda, vulkan, cpu)"),
        )
        .arg(
            Arg::new("suite")
                .long("suite")
                .value_name("SUITE")
                .default_value("all")
                .help("Canonical kernel family filter (all, norm, gemm, attn, moe)"),
        )
        .arg(
            Arg::new("stress")
                .long("stress")
                .action(ArgAction::SetTrue)
                .help("Enable extended ScaleRescaleStress (E4M3 4..448 + 1/512) and partial/ring-wrap stress contracts"),
        )
        .arg(
            Arg::new("guard_bytes")
                .long("guard-bytes")
                .value_name("BYTES")
                .value_parser(value_parser!(usize))
                .default_value("4096")
                .help("Quiet-NaN (0x7FC0) guard canary tail bytes appended after every GPU buffer"),
        )
        .arg(
            Arg::new("device")
                .long("device")
                .value_name("ORDINAL")
                .value_parser(value_parser!(i32))
                .default_value("0")
                .help("CUDA GPU ordinal when --target cuda is selected"),
        )
        .arg(
            Arg::new("cuda_arch")
                .long("cuda-arch")
                .value_name("ARCH")
                .value_parser(value_parser!(TargetArch))
                .default_value("cuda-sm120a")
                .help("CUDA target architecture (cuda-sm120a or cuda-sm89)"),
        )
        .arg(
            Arg::new("json")
                .long("json")
                .action(ArgAction::SetTrue)
                .help("Emit structured JSON VerifyReport instead of a summary table"),
        )
        .arg(
            Arg::new("files")
                .value_name("FILE.lam")
                .value_hint(ValueHint::FilePath)
                .value_parser(value_parser!(PathBuf))
                .num_args(0..)
                .help("Optional .lam file(s) to additionally parse & verify with the static SMEM barrier-epoch race checker"),
        )
}

#[expect(
    clippy::too_many_arguments,
    reason = "Direct CLI flag pass-through into VerifyConfig."
)]
pub(crate) fn run_verify(
    target_str: &str,
    suite_str: &str,
    stress: bool,
    guard_bytes: usize,
    device: i32,
    cuda_arch: TargetArch,
    json: bool,
    lam_files: Vec<PathBuf>,
) -> anyhow::Result<()> {
    let target = VerifyTarget::parse(target_str)?;
    let suite = VerifySuiteFilter::parse(suite_str)?;
    let cfg = VerifyConfig {
        target,
        suite,
        stress,
        guard_canary_bytes: guard_bytes.max(64).max(if guard_bytes == 0 {
            DEFAULT_GUARD_CANARY_BYTES
        } else {
            guard_bytes
        }),
        device_ordinal: device,
        cuda_arch,
        lam_files,
    };

    let report = verify_canonical_contracts(&cfg)?;
    if json {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else {
        print!("{}", report.format_table());
    }
    if !report.passed {
        bail!(
            "{}/{} verification contracts FAILED on {} ({})",
            report.failed_count,
            report.total,
            report.target,
            report.device_name
        );
    }
    Ok(())
}
