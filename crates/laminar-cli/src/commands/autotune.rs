//! Live empirical GPU kernel autotuning (`autotune`).

use std::{
    fs,
    path::{Path, PathBuf},
};

use anyhow::Context as _;
use clap::{Arg, ArgAction, Command, ValueHint, value_parser};
use laminar_core::{
    RecipeSet, TargetSpec,
    dsl::{KernelStdlib, TargetArch},
};

use super::{load_programs_for_inspect, stdlib_arg};

pub(crate) fn autotune_command() -> Command {
    Command::new("autotune")
        .about("Empirically compile, spill-audit, and GPU-benchmark top-K schedules for .lam kernel(s) on CUDA, ROCm, or Metal, optionally emitting a JSON RecipeSet")
        .arg(
            Arg::new("spec")
                .value_name("FILE_OR_NAME")
                .help("Path to a .lam file or a KernelStdlib program name")
                .required(true),
        )
        .arg(
            Arg::new("target")
                .long("target")
                .value_name("PRESET")
                .default_value("rtx4090")
                .value_parser(value_parser!(TargetSpec))
                .help("TargetSpec hardware preset (e.g. rtx4090, rtx3090, rtx5090, h100-sxm, rocm-rx9070xt, metal-m5-max)"),
        )
        .arg(
            Arg::new("kernel")
                .long("kernel")
                .value_name("NAME")
                .help("Filter to a specific kernel name or #[entry] symbol"),
        )
        .arg(
            Arg::new("top_k")
                .long("top-k")
                .value_name("N")
                .default_value("8")
                .value_parser(value_parser!(usize))
                .help("Number of analytically top-ranked candidates to compile and benchmark"),
        )
        .arg(
            Arg::new("warmup")
                .long("warmup")
                .value_name("N")
                .default_value("10")
                .value_parser(value_parser!(usize))
                .help("Warmup kernel launches before CUDA event timing"),
        )
        .arg(
            Arg::new("iters")
                .long("iters")
                .value_name("N")
                .default_value("50")
                .value_parser(value_parser!(usize))
                .help("Timed kernel launches averaged per candidate"),
        )
        .arg(
            Arg::new("device")
                .long("device")
                .value_name("ORDINAL")
                .default_value("0")
                .value_parser(value_parser!(i32))
                .help("CUDA or ROCm GPU device ordinal"),
        )
        .arg(
            Arg::new("compile_only")
                .long("compile-only")
                .action(ArgAction::SetTrue)
                .help("Audit compiler registers, SMEM/LDS, and spills without launching on a live GPU"),
        )
        .arg(
            Arg::new("allow_spills")
                .long("allow-spills")
                .action(ArgAction::SetTrue)
                .help("Keep candidates even if ptxas reports stack frame or spill bytes > 0"),
        )
        .arg(
            Arg::new("no_verify_parity")
                .long("no-verify-parity")
                .action(ArgAction::SetTrue)
                .help("Skip automatic GPU numerical parity & dtype edge-case verification against the baseline tactic"),
        )
        .arg(
            Arg::new("verify_non_finite")
                .long("verify-non-finite")
                .action(ArgAction::SetTrue)
                .help("Also run explicit ±Inf / qNaN propagation parity suite against the baseline tactic"),
        )
        .arg(
            Arg::new("emit_recipe")
                .long("emit-recipe")
                .value_name("FILE")
                .value_hint(ValueHint::FilePath)
                .value_parser(value_parser!(PathBuf))
                .help("Write winning schedule(s) as a JSON RecipeSet file for `laminar emit --recipe`"),
        )
        .arg(
            Arg::new("json")
                .long("json")
                .action(ArgAction::SetTrue)
                .help("Emit structured AutotuneReport(s) as JSON"),
        )
        .arg(stdlib_arg())
}

#[expect(
    clippy::too_many_arguments,
    reason = "CLI handler forwarding explicit autotune flags without an intermediate config wrapper."
)]
pub(crate) fn run_autotune(
    stdlib: &KernelStdlib,
    spec: &str,
    target: &TargetSpec,
    kernel_filter: Option<&str>,
    device: i32,
    compile_only: bool,
    cfg: &laminar_runtime::AutotuneConfig,
    emit_recipe: Option<&Path>,
    json: bool,
) -> anyhow::Result<()> {
    let programs = load_programs_for_inspect(stdlib, spec, kernel_filter)?;
    let cache = laminar_runtime::KernelCache::default_dir()?;
    let mut reports = Vec::with_capacity(programs.len());

    if target.arch == TargetArch::Metal {
        if compile_only {
            for prog in &programs {
                reports.push(laminar_runtime::audit_metal_candidates(
                    &cache, prog, target, cfg,
                )?);
            }
        } else {
            let rt = laminar_runtime::MetalRuntime::new(&cache)
                .context("failed to initialize Metal runtime for empirical autotuning (pass --compile-only for static/pipeline audit)")?;
            for prog in &programs {
                reports.push(laminar_runtime::autotune_metal_kernel(
                    &rt, prog, target, cfg,
                )?);
            }
        }
    } else if target.arch.is_rocm() {
        if compile_only {
            for prog in &programs {
                reports.push(laminar_runtime::audit_rocm_candidates(
                    &cache, prog, target, cfg,
                )?);
            }
        } else {
            let dev_opt = (device >= 0).then_some(device);
            let mut rt = laminar_runtime::RocmRuntime::new(dev_opt)
                .context("failed to initialize ROCm runtime for empirical autotuning (pass --compile-only for HSACO/spill audit)")?;
            for prog in &programs {
                reports.push(laminar_runtime::autotune_rocm_kernel(
                    &mut rt, prog, target, cfg,
                )?);
            }
        }
    } else if compile_only {
        for prog in &programs {
            reports.push(laminar_runtime::audit_cuda_candidates(
                &cache, prog, target, cfg,
            )?);
        }
    } else {
        let mut rt = laminar_runtime::CudaRuntime::new(device, cache.clone())
            .context("failed to initialize CUDA runtime for empirical autotuning (pass --compile-only for PTXAS-only audit)")?;
        for prog in &programs {
            reports.push(laminar_runtime::autotune_cuda_kernel(
                &mut rt, &cache, prog, target, cfg,
            )?);
        }
    }

    if let Some(recipe_path) = emit_recipe {
        let mut combined = RecipeSet {
            schema_version: 1,
            recipes: Vec::new(),
        };
        for rep in &reports {
            if let Some(entry) = rep.to_recipe_entry(1000) {
                combined.recipes.push(entry);
            }
        }
        if let Some(parent) = recipe_path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)?;
        }
        fs::write(recipe_path, serde_json::to_string_pretty(&combined)?)?;
        if !json {
            eprintln!(
                "wrote {} autotuned recipe(s) to {}",
                combined.recipes.len(),
                recipe_path.display()
            );
        }
    }

    if json {
        println!("{}", serde_json::to_string_pretty(&reports)?);
        return Ok(());
    }

    for (idx, rep) in reports.iter().enumerate() {
        if idx > 0 {
            println!();
        }
        print!("{}", rep.format_summary());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn autotune_command_accepts_rocm_rx9070xt_target() {
        let m = autotune_command()
            .try_get_matches_from([
                "autotune",
                "laminar_rmsnorm_bf16",
                "--target",
                "rocm-rx9070xt",
                "--compile-only",
                "--top-k",
                "4",
                "--json",
            ])
            .expect("autotune rocm-rx9070xt should parse");
        let target = m
            .get_one::<TargetSpec>("target")
            .expect("parsed TargetSpec");
        assert!(target.arch.is_rocm());
        assert_eq!(target.id, "rocm-rx9070xt");
        assert!(m.get_flag("compile_only"));
    }
}
