//! Per-command CLI submodules and shared `.lam` / stdlib / recipe loaders.

use std::{
    fs,
    path::{Path, PathBuf},
};

use anyhow::{Context as _, bail, ensure};
use clap::{Arg, ValueHint, value_parser};
use laminar_core::{
    RecipeSet, TargetSpec,
    dsl::{KernelBody, KernelProgram, KernelStdlib, TargetArch},
    lang::{LamModule, parse_lam_module_with_file, parse_lam_with_file, typecheck_module},
};

pub(crate) mod audit_jit;
pub(crate) mod autotune;
pub(crate) mod emit_build;
pub(crate) mod graph_solve;
pub(crate) mod inspect_manifest;

pub(crate) use audit_jit::{audit_command, jit_command, run_audit, run_jit};
pub(crate) use autotune::{autotune_command, run_autotune};
pub(crate) use emit_build::{
    recipes_command, run_bindgen, run_build, run_check, run_emit, run_export_stdlib, run_fmt,
    run_list, run_recipes,
};
pub(crate) use graph_solve::{
    GraphPlanOptions, SolveCliOptions, auto_schedule_command, compile_graph_command,
    compile_model_command, coopt_command, eval_graph_command, graph_command, run_auto_schedule,
    run_compile_graph, run_compile_model, run_coopt, run_eval_graph, run_graph, run_solve,
    solve_command,
};
pub(crate) use inspect_manifest::{
    doctor_command, inspect_command, manifest_command, run_doctor, run_inspect, run_manifest,
    run_targets, targets_command,
};

pub(crate) fn stdlib_arg() -> Arg {
    Arg::new("stdlib")
        .long("stdlib")
        .value_name("DIR")
        .value_hint(ValueHint::DirPath)
        .value_parser(value_parser!(PathBuf))
        .help("Load additional *.lam kernel files from DIR (also honors LAMINAR_STDLIB_PATH)")
}

pub(crate) fn load_stdlib(extra_dir: Option<&Path>) -> anyhow::Result<KernelStdlib> {
    let mut stdlib = KernelStdlib::with_env_defaults()?;
    if let Some(dir) = extra_dir {
        stdlib.load_dir(dir)?;
    }
    Ok(stdlib)
}

pub(crate) fn parse_lam_file(path: &Path) -> anyhow::Result<Vec<KernelProgram>> {
    let text = fs::read_to_string(path)
        .with_context(|| format!("reading .lam source from {}", path.display()))?;
    parse_lam_with_file(&text, &path.display().to_string())
        .map_err(|err| anyhow::anyhow!("{}:{err}", path.display()))
}

pub(crate) fn load_program(
    stdlib: &KernelStdlib,
    spec: &str,
    kernel_name: Option<&str>,
) -> anyhow::Result<KernelProgram> {
    if let Some(prog) = stdlib.get(spec) {
        return Ok(prog.clone());
    }
    if let Some(prog) = laminar_core::dsl::embedded_program(spec) {
        return Ok(prog);
    }
    let path = Path::new(spec);
    if path.is_file() {
        let programs = parse_lam_file(path)?;
        ensure!(
            !programs.is_empty(),
            "{}: file contains no `kernel` definitions",
            path.display()
        );
        if let Some(target_name) = kernel_name {
            return programs
                .into_iter()
                .find(|p| p.name == target_name || kernel_entry_symbol(p) == target_name)
                .ok_or_else(|| {
                    anyhow::anyhow!(
                        "{}: kernel `{target_name}` not found in file",
                        path.display()
                    )
                });
        }
        if programs.len() == 1 {
            return Ok(programs.into_iter().next().expect("single program"));
        }
        let names: Vec<&str> = programs.iter().map(|p| p.name.as_str()).collect();
        bail!(
            "{} defines {} kernels ({}); pass `--kernel <name>` to select one",
            path.display(),
            names.len(),
            names.join(", ")
        );
    }
    bail!(
        "unknown stdlib kernel or missing .lam file {spec:?}; run `laminar list` to see available programs"
    );
}

pub(crate) fn load_recipe_context(
    arch: TargetArch,
    target_preset: Option<&str>,
    recipe_files: &[PathBuf],
) -> anyhow::Result<Option<(TargetSpec, RecipeSet)>> {
    if target_preset.is_none() && recipe_files.is_empty() {
        return Ok(None);
    }
    let target = match target_preset {
        Some(preset) => TargetSpec::from_preset(preset)
            .ok_or_else(|| anyhow::anyhow!("unknown target preset `{preset}`"))?,
        None => TargetSpec::for_arch(arch),
    };
    let mut recipes = RecipeSet::builtin();
    for path in recipe_files {
        let user = RecipeSet::from_file(path)?;
        recipes = recipes.with_overrides(user);
    }
    Ok(Some((target, recipes)))
}

pub(crate) fn parse_lam_module_file(path: &Path) -> anyhow::Result<LamModule> {
    let text = fs::read_to_string(path)
        .with_context(|| format!("reading .lam source from {}", path.display()))?;
    parse_lam_module_with_file(&text, &path.display().to_string())
        .map_err(|err| anyhow::anyhow!("{}:{err}", path.display()))
}

pub(crate) fn parse_lam_modules(
    files: &[PathBuf],
    only: &[String],
    exclude: &[String],
) -> anyhow::Result<LamModule> {
    let mut merged = LamModule {
        preludes: Vec::new(),
        kernels: Vec::new(),
        graphs: Vec::new(),
    };
    for path in files {
        let mut parsed = parse_lam_module_file(path)?;
        merged.preludes.append(&mut parsed.preludes);
        merged.kernels.append(&mut parsed.kernels);
        merged.graphs.append(&mut parsed.graphs);
    }
    if !only.is_empty() {
        merged.kernels.retain(|k| {
            let entry = match &k.body {
                KernelBody::Custom(c) => c.op_name.as_str(),
                _ => k.name.as_str(),
            };
            only.iter()
                .any(|wanted| wanted == &k.name || wanted == entry)
        });
    }
    if !exclude.is_empty() {
        merged.kernels.retain(|k| {
            let entry = match &k.body {
                KernelBody::Custom(c) => c.op_name.as_str(),
                _ => k.name.as_str(),
            };
            !exclude
                .iter()
                .any(|blocked| blocked == &k.name || blocked == entry)
        });
    }
    Ok(merged)
}

pub(crate) fn kernel_entry_symbol(program: &KernelProgram) -> &str {
    match &program.body {
        KernelBody::Custom(custom) => custom.op_name.as_str(),
        _ => program.name.as_str(),
    }
}

pub(crate) fn load_programs_for_inspect(
    stdlib: &KernelStdlib,
    spec: &str,
    kernel_filter: Option<&str>,
) -> anyhow::Result<Vec<KernelProgram>> {
    let mut programs = if Path::new(spec).is_file() {
        let module = parse_lam_module_file(Path::new(spec))?;
        typecheck_module(&module)?;
        module.kernels
    } else if let Some(prog) = stdlib.get(spec) {
        vec![prog.clone()]
    } else if let Some(prog) = laminar_core::dsl::embedded_program(spec) {
        vec![prog]
    } else {
        bail!(
            "unknown stdlib kernel or missing .lam file {spec:?}; run `laminar list` to see available programs"
        );
    };

    if let Some(wanted) = kernel_filter {
        programs.retain(|p| p.name == wanted || kernel_entry_symbol(p) == wanted);
        ensure!(!programs.is_empty(), "{spec}: kernel `{wanted}` not found");
    }

    ensure!(
        !programs.is_empty(),
        "{spec}: no `kernel` definitions found to inspect"
    );
    Ok(programs)
}
