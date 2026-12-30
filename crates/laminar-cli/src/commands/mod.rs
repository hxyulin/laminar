//! Per-command CLI submodules and shared `.lam` / stdlib / recipe loaders.

use std::{
    collections::BTreeSet,
    fs,
    path::{Path, PathBuf},
};

use anyhow::{bail, ensure};
use clap::{Arg, ValueHint, value_parser};
use laminar_core::{
    RecipeSet, TargetSpec,
    dsl::{KernelBody, KernelProgram, KernelStdlib, TargetArch},
    lang::{
        LamModule, PreludeDef, parse_lam_module_unresolved,
        parse_lam_module_with_imports_unresolved,
        parser::{
            Frontend, parse_module_unresolved_with_frontend,
            parse_module_with_imports_unresolved_with_frontend,
        },
        resolve_lam_preludes, typecheck_module,
    },
};

pub(crate) mod audit_jit;
pub(crate) mod autotune;
pub(crate) mod bench_metal;
pub(crate) mod emit_build;
pub(crate) mod graph_solve;
pub(crate) mod host;
pub(crate) mod host_tools;
pub(crate) mod inspect_manifest;
pub(crate) mod lsp;
pub(crate) mod prove;
pub(crate) mod symbols_expand;
pub(crate) mod verify;

pub(crate) use audit_jit::{audit_command, jit_command, run_audit, run_audit_lowered, run_jit};
pub(crate) use autotune::{autotune_command, run_autotune};
pub(crate) use bench_metal::{bench_metal_command, run_bench_metal};
#[cfg(test)]
pub(crate) use emit_build::run_check;
pub(crate) use emit_build::{
    recipes_command, run_bindgen, run_build, run_check_with_options, run_emit, run_emit_keel,
    run_export_stdlib, run_fmt, run_list, run_recipes,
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
pub(crate) use lsp::{lsp_command, run_lsp};
pub(crate) use prove::{prove_command, run_prove};
pub(crate) use symbols_expand::{expand_command, run_expand, run_symbols, symbols_command};
pub(crate) use verify::{run_verify, verify_command};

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

fn collect_unresolved_prelude_names(
    modules: &[LamModule],
    known_preludes: &[PreludeDef],
) -> BTreeSet<String> {
    let mut known: BTreeSet<&str> = known_preludes.iter().map(|p| p.name.as_str()).collect();
    for m in modules {
        for p in &m.preludes {
            known.insert(p.name.as_str());
        }
    }
    let mut missing = BTreeSet::new();
    for m in modules {
        for k in &m.kernels {
            if let KernelBody::Custom(custom) = &k.body {
                for pname in &custom.uses_preludes {
                    if !known.contains(pname.as_str()) {
                        missing.insert(pname.clone());
                    }
                }
            }
        }
    }
    missing
}

fn file_declares_any_prelude(src: &str, wanted: &BTreeSet<String>) -> bool {
    for line in src.lines() {
        let trimmed = line.trim_start();
        if let Some(rest) = trimmed.strip_prefix("prelude ") {
            let mut parts = rest.split_whitespace();
            let _backend = parts.next();
            if let Some(raw_name) = parts.next() {
                let name: String = raw_name
                    .chars()
                    .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
                    .collect();
                if wanted.contains(&name) {
                    return true;
                }
            }
        }
    }
    false
}

fn parse_lam_source(
    path: &Path,
    text: &str,
    frontend: Option<&Frontend<'_>>,
) -> anyhow::Result<LamModule> {
    let label = path.display().to_string();
    match frontend {
        Some(frontend) => parse_module_unresolved_with_frontend(text, Some(&label), *frontend),
        None => parse_lam_module_unresolved(text, Some(&label)),
    }
    .map_err(|err| anyhow::anyhow!("{label}:{err}"))
}

/// Discovers preludes from sibling `*_common.lam` (and any other sibling `*.lam` defining a
/// requested prelude name) in the parent directories of `paths`.
fn discover_sibling_preludes(
    paths: &[PathBuf],
    missing: &BTreeSet<String>,
    frontend: Option<&Frontend<'_>>,
) -> anyhow::Result<Vec<PreludeDef>> {
    if missing.is_empty() {
        return Ok(Vec::new());
    }
    let mut seen_paths: BTreeSet<PathBuf> = paths.iter().cloned().collect();
    let mut dirs: BTreeSet<PathBuf> = BTreeSet::new();
    for p in paths {
        if let Some(parent) = p.parent() {
            let dir = if parent.as_os_str().is_empty() {
                PathBuf::from(".")
            } else {
                parent.to_path_buf()
            };
            dirs.insert(dir);
        }
    }

    let mut candidates: Vec<PathBuf> = Vec::new();
    for dir in dirs {
        let Ok(entries) = fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let candidate = entry.path();
            if candidate.is_file()
                && candidate
                    .extension()
                    .is_some_and(|ext| ext.eq_ignore_ascii_case("lam"))
                && !seen_paths.contains(&candidate)
            {
                candidates.push(candidate);
            }
        }
    }
    // Check `*_common.lam` files first, then lexical order.
    candidates.sort_by(|a, b| {
        let a_common = a
            .file_name()
            .and_then(|s| s.to_str())
            .is_some_and(|n| n.ends_with("_common.lam"));
        let b_common = b
            .file_name()
            .and_then(|s| s.to_str())
            .is_some_and(|n| n.ends_with("_common.lam"));
        b_common.cmp(&a_common).then_with(|| a.cmp(b))
    });

    let mut found = Vec::new();
    let mut remaining = missing.clone();
    for candidate in candidates {
        if remaining.is_empty() {
            break;
        }
        seen_paths.insert(candidate.clone());
        let Ok(text) = fs::read_to_string(&candidate) else {
            continue;
        };
        if !file_declares_any_prelude(&text, &remaining) {
            continue;
        }
        let parsed = parse_lam_source(&candidate, &text, frontend)?;
        for def in parsed.preludes {
            if missing.contains(&def.name) {
                remaining.remove(&def.name);
                found.push(def);
            }
        }
    }
    Ok(found)
}

pub(crate) fn parse_lam_file(path: &Path) -> anyhow::Result<Vec<KernelProgram>> {
    Ok(parse_lam_module_file(path)?.kernels)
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
        return load_file_program(path, kernel_name, None);
    }
    bail!(
        "unknown stdlib kernel or missing .lam file {spec:?}; run `laminar list` to see available programs"
    );
}

pub(crate) fn load_file_program(
    path: &Path,
    kernel_name: Option<&str>,
    frontend: Option<&Frontend<'_>>,
) -> anyhow::Result<KernelProgram> {
    let programs = parse_file(path, frontend)?.kernels;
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
    parse_file(path, None)
}

fn parse_file(path: &Path, frontend: Option<&Frontend<'_>>) -> anyhow::Result<LamModule> {
    let mut module = match frontend {
        Some(frontend) => parse_module_with_imports_unresolved_with_frontend(path, *frontend),
        None => parse_lam_module_with_imports_unresolved(path),
    }
    .map_err(|err| anyhow::anyhow!("{}:{err}", path.display()))?;
    let missing = collect_unresolved_prelude_names(std::slice::from_ref(&module), &[]);
    let extra = discover_sibling_preludes(&[path.to_path_buf()], &missing, frontend)?;
    resolve_lam_preludes(&mut module, &extra)
        .map_err(|err| anyhow::anyhow!("{}:{err}", path.display()))?;
    Ok(module)
}

/// Parses multiple `.lam` files (recursively resolving `mod`/`import` statements per file) while
/// sharing top-level `prelude` blocks across all files (and falling back to sibling `*_common.lam`
/// discovery for any remaining external preludes).
fn parse_lam_module_files(
    files: &[PathBuf],
    frontend: Option<&Frontend<'_>>,
) -> anyhow::Result<Vec<LamModule>> {
    let mut modules = Vec::with_capacity(files.len());
    let mut all_preludes = Vec::new();
    for path in files {
        let parsed = match frontend {
            Some(frontend) => parse_module_with_imports_unresolved_with_frontend(path, *frontend),
            None => parse_lam_module_with_imports_unresolved(path),
        }
        .map_err(|err| anyhow::anyhow!("{}:{err}", path.display()))?;
        all_preludes.extend(parsed.preludes.iter().cloned());
        modules.push(parsed);
    }
    let missing = collect_unresolved_prelude_names(&modules, &all_preludes);
    if !missing.is_empty() {
        all_preludes.extend(discover_sibling_preludes(files, &missing, frontend)?);
    }
    for (path, module) in files.iter().zip(&mut modules) {
        resolve_lam_preludes(module, &all_preludes)
            .map_err(|err| anyhow::anyhow!("{}:{err}", path.display()))?;
    }
    Ok(modules)
}

pub(crate) fn parse_lam_modules(
    files: &[PathBuf],
    only: &[String],
    exclude: &[String],
) -> anyhow::Result<LamModule> {
    let mut merged = LamModule::default();
    let mut seen_kernels: BTreeSet<String> = BTreeSet::new();
    let mut seen_preludes: BTreeSet<String> = BTreeSet::new();
    for mut parsed in parse_lam_module_files(files, None)? {
        for p in parsed.preludes {
            let key = format!("{}::{}", p.backend, p.name);
            if seen_preludes.insert(key) {
                merged.preludes.push(p);
            }
        }
        for k in parsed.kernels {
            if seen_kernels.insert(k.name.clone()) {
                merged.kernels.push(k);
            }
        }
        merged.type_aliases.append(&mut parsed.type_aliases);
        merged.graphs.append(&mut parsed.graphs);
        merged.rewrites.append(&mut parsed.rewrites);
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
        let exact_mode = !wanted.contains(',') && !wanted.contains('*');
        let has_exact = exact_mode
            && programs
                .iter()
                .any(|p| p.name == wanted || kernel_entry_symbol(p) == wanted);
        if has_exact {
            programs.retain(|p| p.name == wanted || kernel_entry_symbol(p) == wanted);
        } else {
            programs.retain(|p| {
                laminar_core::dsl::kernel_pattern_matches(&p.name, wanted)
                    || laminar_core::dsl::kernel_pattern_matches(kernel_entry_symbol(p), wanted)
            });
        }
        ensure!(
            !programs.is_empty(),
            "{spec}: no kernel matched filter `{wanted}`"
        );
    }

    ensure!(
        !programs.is_empty(),
        "{spec}: no `kernel` definitions found to inspect"
    );
    Ok(programs)
}
