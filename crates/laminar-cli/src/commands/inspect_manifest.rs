//! Hardware inspection (`doctor`, `targets`), kernel schedule/cost inspection (`inspect`),
//! and manifest generation (`manifest`).

use std::{
    fs,
    path::{Path, PathBuf},
};

use anyhow::{Context as _, ensure};
use clap::{Arg, ArgAction, Command, ValueHint, value_parser};
use laminar_core::{
    TargetSpec,
    dsl::{KernelStdlib, LaminarManifest, schedule_context_for},
    lang::typecheck_module,
};

use super::{kernel_entry_symbol, load_programs_for_inspect, parse_lam_modules, stdlib_arg};

pub(crate) fn doctor_command() -> Command {
    Command::new("doctor")
        .about("Probe local hardware (Metal/CUDA/Vulkan/CPU SIMD), memory capacity, and installed toolchains")
        .arg(
            Arg::new("json")
                .long("json")
                .action(ArgAction::SetTrue)
                .help("Emit DetectedHostReport as JSON"),
        )
}

pub(crate) fn inspect_command() -> Command {
    Command::new("inspect")
        .about("Inspect kernel schedules, declared tune { ... } spaces, and hardware-pruned legal points")
        .arg(
            Arg::new("spec")
                .value_name("FILE_OR_NAME")
                .help("Path to a .lam file or a KernelStdlib program name")
                .required(true),
        )
        .arg(
            Arg::new("kernel")
                .long("kernel")
                .value_name("NAME")
                .help("Filter inspection to a specific kernel name or #[entry] symbol"),
        )
        .arg(
            Arg::new("target")
                .long("target")
                .value_name("PRESET")
                .value_parser(value_parser!(TargetSpec))
                .help("TargetSpec hardware preset for pruning where constraints (e.g. rtx5090, rtx4090, metal-m5-max)"),
        )
        .arg(
            Arg::new("tune_json")
                .long("tune-json")
                .action(ArgAction::SetTrue)
                .help("Emit structured tune-space and pruned valid schedule points as JSON"),
        )
        .arg(
            Arg::new("max_points")
                .long("max-points")
                .value_name("N")
                .default_value("4096")
                .value_parser(value_parser!(usize))
                .help("Maximum number of valid schedule points to enumerate per kernel"),
        )
        .arg(stdlib_arg())
}

pub(crate) fn manifest_command() -> Command {
    Command::new("manifest")
        .about(
            "Build a multi-target AOT LaminarManifest JSON and optional typed Rust dispatch table",
        )
        .arg(
            Arg::new("files")
                .value_name("FILE")
                .value_hint(ValueHint::FilePath)
                .value_parser(value_parser!(PathBuf))
                .help("One or more .lam source files")
                .num_args(1..)
                .required(true),
        )
        .arg(
            Arg::new("targets")
                .long("targets")
                .value_name("T1,T2,...")
                .value_delimiter(',')
                .num_args(1..)
                .action(ArgAction::Append)
                .required(true)
                .help("Comma-separated TargetSpec presets (e.g. rtx5090,rtx4090,metal-m5-max)"),
        )
        .arg(
            Arg::new("vram_tier")
                .long("vram-tier")
                .value_name("TIER")
                .help(
                    "Explicit VRAM tier label (e.g. any, 32gb, 24gb, 16gb); defaults to auto/any",
                ),
        )
        .arg(
            Arg::new("out")
                .long("out")
                .value_name("MANIFEST_JSON")
                .value_hint(ValueHint::FilePath)
                .value_parser(value_parser!(PathBuf))
                .required(true)
                .help("Destination path for the generated LaminarManifest JSON"),
        )
        .arg(
            Arg::new("emit_rust")
                .long("emit-rust")
                .value_name("DISPATCH_RS")
                .value_hint(ValueHint::FilePath)
                .value_parser(value_parser!(PathBuf))
                .help(
                    "Optional destination path for the generated typed Rust dispatch table module",
                ),
        )
        .arg(
            Arg::new("struct_name")
                .long("struct")
                .value_name("IDENT")
                .default_value("Laminar")
                .help("Base struct identifier prefix for --emit-rust (emits <IDENT>Dispatch)"),
        )
        .arg(
            Arg::new("only_entry")
                .long("only")
                .value_name("NAME")
                .action(ArgAction::Append)
                .help("Restrict manifest generation to specific kernel name(s)"),
        )
        .arg(
            Arg::new("exclude_entry")
                .long("exclude")
                .value_name("NAME")
                .action(ArgAction::Append)
                .help("Exclude specific kernel name(s) from manifest generation"),
        )
}

pub(crate) fn targets_command() -> Command {
    Command::new("targets")
        .about("List built-in TargetSpec hardware presets and compute/memory/bandwidth parameters")
        .arg(
            Arg::new("json")
                .long("json")
                .action(ArgAction::SetTrue)
                .help("Emit all built-in TargetSpec presets as JSON"),
        )
}

pub(crate) fn run_doctor(json: bool) -> anyhow::Result<()> {
    let report = TargetSpec::detect_local_report();
    if json {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else {
        println!("Laminar Local Hardware Doctor");
        println!(
            "  device     : {} ({})",
            report.device_name, report.detection_source
        );
        println!("  host       : {} / {}", report.os, report.cpu_arch);
        if let Some(ram) = report.host_ram_gib {
            println!("  host RAM   : {ram:.1} GiB");
        }
        println!(
            "  target     : {} [{}] ({})",
            report.target.id,
            report.target.arch,
            report.target.feature_summary()
        );
        println!(
            "  memory     : {:.1} GiB usable VRAM ({:.1} GiB total), {:.1} GB/s BW",
            report.target.usable_vram_gib, report.target.vram_gib, report.target.hbm_bw_gbs
        );
        println!(
            "  toolchains : {}",
            if report.toolchains.is_empty() {
                "none detected".to_owned()
            } else {
                report.toolchains.join(", ")
            }
        );
    }
    Ok(())
}

#[expect(
    clippy::too_many_lines,
    reason = "Formats human-readable inspection summaries or structured --tune-json output."
)]
pub(crate) fn run_inspect(
    stdlib: &KernelStdlib,
    spec: &str,
    kernel_filter: Option<&str>,
    target: Option<&TargetSpec>,
    tune_json: bool,
    max_points: usize,
) -> anyhow::Result<()> {
    let programs = load_programs_for_inspect(stdlib, spec, kernel_filter)?;

    if tune_json {
        let target_json = target.map(|t| {
            serde_json::json!({
                "id": t.id,
                "name": t.name,
                "arch": t.arch.as_str(),
                "max_smem_per_block": t.max_smem_per_block,
                "sm_count": t.sm_count,
                "subgroup_size": t.subgroup_size,
                "l2_bytes": t.l2_bytes,
                "pdl_overlap": t.pdl_overlap,
                "native_fp4_mma": t.native_fp4_mma,
                "native_fp8_mma": t.native_fp8_mma,
                "tma": t.tma,
                "unified_memory": t.unified_memory,
            })
        });

        let mut kernels_json = Vec::with_capacity(programs.len());
        for prog in &programs {
            let entry_sym = kernel_entry_symbol(prog);
            let ctx = schedule_context_for(&prog.schedule, &prog.body);
            if let Some(tune) = &prog.tune_space {
                let cartesian = tune.total_cartesian_size();
                let probe_limit = max_points.saturating_add(1);
                let mut valid = tune.enumerate_valid_with_context(Some(&ctx), target, probe_limit);
                let truncated = valid.len() > max_points;
                if truncated {
                    valid.truncate(max_points);
                }
                let constraints: Vec<String> =
                    tune.constraints.iter().map(ToString::to_string).collect();
                kernels_json.push(serde_json::json!({
                    "kernel_name": prog.name,
                    "entry_symbol": entry_sym,
                    "op": prog.body.kind_name(),
                    "has_tune_space": true,
                    "params": tune.params,
                    "constraints": constraints,
                    "cartesian_size": cartesian,
                    "valid_count": valid.len(),
                    "truncated": truncated,
                    "valid_points": valid,
                }));
            } else {
                kernels_json.push(serde_json::json!({
                    "kernel_name": prog.name,
                    "entry_symbol": entry_sym,
                    "op": prog.body.kind_name(),
                    "has_tune_space": false,
                    "params": [],
                    "constraints": [],
                    "cartesian_size": 0,
                    "valid_count": 0,
                    "truncated": false,
                    "valid_points": [],
                }));
            }
        }

        let payload = serde_json::json!({
            "source": spec,
            "target": target_json,
            "kernels": kernels_json,
        });
        println!("{}", serde_json::to_string_pretty(&payload)?);
        return Ok(());
    }

    if let Some(t) = target {
        println!(
            "Target: {} ({}, smem={} KiB, SMs={}, subgroup={}, features={})",
            t.id,
            t.arch.as_str(),
            t.max_smem_per_block / 1024,
            t.sm_count,
            t.subgroup_size,
            t.feature_summary(),
        );
    } else {
        println!(
            "Target: <none> (pass --target <preset> to evaluate target.* hardware constraints)"
        );
    }

    for prog in &programs {
        let smem = prog.schedule.estimate_smem_bytes(&prog.body);
        println!(
            "\nkernel {} (op={}, entry={}, threads={}, tile=({}, {}, {}), min_blocks={}, pdl={}, est_smem={}B)",
            prog.name,
            prog.body.kind_name(),
            kernel_entry_symbol(prog),
            prog.schedule.block_threads,
            prog.schedule.tile_m,
            prog.schedule.tile_n,
            prog.schedule.tile_k,
            prog.schedule.occupancy.min_blocks_per_sm,
            prog.schedule.pdl.enabled,
            smem,
        );
        let Some(tune) = &prog.tune_space else {
            println!("  tune space: <none>");
            continue;
        };
        println!("  tune parameters ({}):", tune.params.len());
        for p in &tune.params {
            let vals: Vec<String> = p.values.iter().map(ToString::to_string).collect();
            if let Some(def) = &p.default {
                println!("    {} in [{}] (default {})", p.name, vals.join(", "), def);
            } else {
                println!("    {} in [{}]", p.name, vals.join(", "));
            }
        }
        if !tune.constraints.is_empty() {
            println!("  where constraints ({}):", tune.constraints.len());
            for c in &tune.constraints {
                println!("    where {c};");
            }
        }
        let ctx = schedule_context_for(&prog.schedule, &prog.body);
        let cartesian = tune.total_cartesian_size();
        let probe_limit = max_points.saturating_add(1);
        let valid = tune.enumerate_valid_with_context(Some(&ctx), target, probe_limit);
        let truncated = valid.len() > max_points;
        let shown = valid.len().min(max_points);
        let target_label = target.map_or("unconstrained", |t| t.id.as_str());
        println!(
            "  schedule space: cartesian={cartesian}, valid({target_label})={shown}{}",
            if truncated { "+" } else { "" }
        );
    }
    Ok(())
}

#[expect(
    clippy::too_many_arguments,
    reason = "CLI manifest entrypoint forwards parsed file, target, tier, and output options."
)]
pub(crate) fn run_manifest(
    files: &[PathBuf],
    target_strs: &[String],
    vram_tier: Option<&str>,
    out_path: &Path,
    emit_rust_path: Option<&Path>,
    struct_name: &str,
    only: &[String],
    exclude: &[String],
) -> anyhow::Result<()> {
    let module = parse_lam_modules(files, only, exclude)?;
    typecheck_module(&module)?;
    ensure!(
        !module.kernels.is_empty(),
        "no `kernel` definitions matched for manifest generation"
    );

    let mut targets = Vec::with_capacity(target_strs.len());
    for raw in target_strs {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            continue;
        }
        let spec: TargetSpec = trimmed.parse()?;
        targets.push(spec);
    }
    ensure!(
        !targets.is_empty(),
        "--targets must specify at least one valid preset"
    );

    let manifest = LaminarManifest::from_programs(&module.kernels, &targets, vram_tier)?;
    let json = manifest.to_json_pretty()?;

    if let Some(parent) = out_path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)
            .with_context(|| format!("creating parent directory {}", parent.display()))?;
    }
    fs::write(out_path, &json)
        .with_context(|| format!("writing manifest JSON to {}", out_path.display()))?;

    if let Some(rust_path) = emit_rust_path {
        let rust_src = manifest.emit_rust_dispatch_table(struct_name);
        if let Some(parent) = rust_path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)
                .with_context(|| format!("creating parent directory {}", parent.display()))?;
        }
        fs::write(rust_path, &rust_src)
            .with_context(|| format!("writing Rust dispatch table to {}", rust_path.display()))?;
        eprintln!(
            "wrote manifest {} ({} entries across {} targets) and Rust dispatch table {}",
            out_path.display(),
            manifest.entries.len(),
            manifest.targets.len(),
            rust_path.display(),
        );
    } else {
        eprintln!(
            "wrote manifest {} ({} entries across {} targets)",
            out_path.display(),
            manifest.entries.len(),
            manifest.targets.len(),
        );
    }
    Ok(())
}

pub(crate) fn run_targets(json: bool) -> anyhow::Result<()> {
    let presets = TargetSpec::presets();
    if json {
        println!("{}", serde_json::to_string_pretty(&presets)?);
        return Ok(());
    }
    println!("Laminar Built-in TargetSpec Presets ({}):", presets.len());
    println!(
        "  {:<13} {:<11} {:>4} {:>5} {:>6} {:>7} {:>8} {:>6} {:>6} {:>6} {:<10} features",
        "id",
        "arch",
        "SMs",
        "L2MB",
        "vramG",
        "usable",
        "hbmGB/s",
        "pcie",
        "ramG",
        "ddr",
        "cpu_simd",
    );
    println!("  {}", "-".repeat(108));
    for t in &presets {
        println!(
            "  {:<13} {:<11} {:>4} {:>5} {:>6.1} {:>7.1} {:>8.1} {:>6.1} {:>6.1} {:>6.1} {:<10} {}",
            t.id,
            t.arch.as_str(),
            t.sm_count,
            t.l2_bytes / (1024 * 1024),
            t.vram_gib,
            t.usable_vram_gib,
            t.hbm_bw_gbs,
            t.pcie_bw_gbs,
            t.host_ram_gib,
            t.cpu_ddr_bw_gbs,
            t.cpu_simd.label(),
            t.feature_summary(),
        );
    }
    Ok(())
}
