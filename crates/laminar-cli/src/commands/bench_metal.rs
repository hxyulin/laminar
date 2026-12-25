//! `laminar bench-metal` CLI subcommand: standalone Apple Silicon Metal microbenchmark
//! and FP64 reference parity runner.

use std::path::PathBuf;

use anyhow::bail;
use clap::{Arg, ArgAction, Command, ValueHint, value_parser};
use laminar_runtime::{MetalBenchConfig, MetalBenchDtype, parse_u32_triple, run_metal_bench};

pub(crate) fn bench_metal_command() -> Command {
    Command::new("bench-metal")
        .about(
            "Microbenchmark a built-in Laminar Metal kernel or custom .metal/.lam shader on Apple Silicon with optional SLC-cold weight cycling and FP64 parity verification",
        )
        .arg(
            Arg::new("kernel")
                .long("kernel")
                .value_name("ENTRY_NAME")
                .required(true)
                .help("Metal kernel entry point name (e.g. laminar_gemm_fp8_b128_fast_u4_8l2r_t6)"),
        )
        .arg(
            Arg::new("shape")
                .long("shape")
                .value_name("M,N,K")
                .required(true)
                .help("GEMM/GEMV dimensions as comma-separated M,N,K (e.g. 6,4096,3072)"),
        )
        .arg(
            Arg::new("dtype")
                .long("dtype")
                .value_name("DTYPE")
                .default_value("bf16")
                .help("Buffer layout and weight encoding: bf16, fp8 (block-128x128 E4M3), int4 (symmetric group-128), or nvfp4 (ModelOpt FP4 E2M1 + group-16 E4M3FN)"),
        )
        .arg(
            Arg::new("grid")
                .long("grid")
                .value_name("GX,GY,GZ")
                .help("Override Metal threadgroup grid dimensions (inferred automatically for built-in kernels when omitted)"),
        )
        .arg(
            Arg::new("tg")
                .long("tg")
                .value_name("TX,TY,TZ")
                .help("Override threads per threadgroup (inferred automatically for built-in kernels when omitted)"),
        )
        .arg(
            Arg::new("file")
                .long("file")
                .value_name("PATH")
                .value_hint(ValueHint::FilePath)
                .value_parser(value_parser!(PathBuf))
                .help("Optional standalone .metal or .lam source file (defaults to Laminar's built-in Metal 4 dense_moe_fast / stdlib kernels)"),
        )
        .arg(
            Arg::new("slc_cold")
                .long("slc-cold")
                .action(ArgAction::SetTrue)
                .help("Allocate >= 200 MiB of independent weight instances and cycle per iteration to defeat Apple Silicon SLC caching"),
        )
        .arg(
            Arg::new("warmup")
                .long("warmup")
                .value_name("N")
                .value_parser(value_parser!(u32))
                .default_value("5")
                .help("Warmup iterations before timing"),
        )
        .arg(
            Arg::new("iters")
                .long("iters")
                .value_name("N")
                .value_parser(value_parser!(u32))
                .default_value("20")
                .help("Timed iterations"),
        )
        .arg(
            Arg::new("verify_fp64")
                .long("verify-fp64")
                .action(ArgAction::SetTrue)
                .help("Compute an independent FP64 CPU reference on instance 0 and report max_abs / max_rel / rel_l2"),
        )
        .arg(
            Arg::new("json")
                .long("json")
                .action(ArgAction::SetTrue)
                .help("Emit structured JSON MetalBenchReport instead of human-readable summary"),
        )
}

#[expect(
    clippy::too_many_arguments,
    reason = "Direct CLI flag pass-through into MetalBenchConfig."
)]
pub(crate) fn run_bench_metal(
    kernel: String,
    shape_str: &str,
    dtype_str: &str,
    grid_str: Option<&str>,
    tg_str: Option<&str>,
    file: Option<PathBuf>,
    slc_cold: bool,
    warmup: u32,
    iters: u32,
    verify_fp64: bool,
    json: bool,
) -> anyhow::Result<()> {
    let [m, n, k] = parse_u32_triple(shape_str, "--shape")?;
    let dtype = MetalBenchDtype::parse(dtype_str)?;
    let grid = grid_str
        .map(|s| parse_u32_triple(s, "--grid"))
        .transpose()?;
    let threadgroup = tg_str.map(|s| parse_u32_triple(s, "--tg")).transpose()?;

    let cfg = MetalBenchConfig {
        kernel,
        m,
        n,
        k,
        dtype,
        grid,
        threadgroup,
        file,
        slc_cold,
        warmup,
        iters,
        verify_fp64,
        ..MetalBenchConfig::default()
    };

    let report = run_metal_bench(&cfg)?;

    if json {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else {
        print!("{}", report.format_summary());
    }

    if let Some(ref parity) = report.parity
        && !parity.passed
    {
        bail!(
            "FP64 parity check FAILED for `{}`: max_abs={:.3e} max_rel={:.3e} non_finite={}",
            report.kernel,
            parity.max_abs,
            parity.max_rel,
            parity.non_finite_count
        );
    }

    Ok(())
}
