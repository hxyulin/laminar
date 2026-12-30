//! Kernel listing, lowering (`emit`), validation (`check`), formatting (`fmt`),
//! Rust binding generation (`bindgen`), bundle builds (`build`), recipes, and stdlib export.

use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
};

use anyhow::{Context as _, bail, ensure};
use clap::{Arg, ArgAction, Command, ValueHint, value_parser};
use laminar_core::{
    RecipeSet, TargetSpec,
    codegen_rust::{HostCodegenTarget, emit_rust_bindings},
    dsl::{KernelProgram, KernelStdlib, TargetArch},
    graph,
    lang::{
        Checkers, LamModule, check_program, format_lam_module, lower_checked_graph_to_ir,
        parser::Frontend, typecheck_module, typecheck_module_with,
    },
};

use super::{load_recipe_context, parse_lam_module_files, parse_lam_modules};

pub(crate) fn recipes_command() -> Command {
    Command::new("recipes")
        .about("Inspect built-in machine-specific schedule recipes and layered user overrides")
        .arg(Arg::new("target").long("target").value_name("PRESET").help(
            "Filter recipes to those matching a specific target preset (e.g. rtx3090, h100-sxm)",
        ))
        .arg(
            Arg::new("recipe")
                .long("recipe")
                .value_name("FILE")
                .value_hint(ValueHint::FilePath)
                .value_parser(value_parser!(PathBuf))
                .action(ArgAction::Append)
                .help("Layer custom JSON override recipe file(s)"),
        )
        .arg(
            Arg::new("json")
                .long("json")
                .action(ArgAction::SetTrue)
                .help("Emit full RecipeSet JSON (suitable as a starter override template)"),
        )
}

pub(crate) fn run_list(stdlib: &KernelStdlib) {
    println!(
        "Laminar Tile-Schedule DSL KernelStdlib ({} programs):",
        stdlib.len()
    );
    println!(
        "  {:<46} {:<18} {:<10} {:<5} {:<8}  description",
        "name", "op", "encoding", "pdl", "origin"
    );
    for entry in stdlib.entries() {
        let p = &entry.program;
        println!(
            "  {:<46} {:<18} {:<10} {:<5} {:<8}  {}",
            p.name,
            p.body.kind_name(),
            p.body.primary_encoding().short_name(),
            if p.schedule.pdl.enabled { "yes" } else { "no" },
            entry.origin.as_str(),
            p.description,
        );
    }
    println!();
    println!("Supported target architectures (--arch):");
    for arch in TargetArch::ALL {
        let smem = arch
            .max_smem_bytes()
            .map_or_else(|| "host".to_owned(), |b| format!("{} KiB", b / 1024));
        println!(
            "  {:<14} ext=.{:<5} smem={}",
            arch.as_str(),
            arch.file_ext(),
            smem
        );
    }
}

pub(crate) fn run_recipes(
    target_preset: Option<&str>,
    recipe_files: &[PathBuf],
    json: bool,
) -> anyhow::Result<()> {
    let mut recipes = RecipeSet::builtin();
    for path in recipe_files {
        recipes = recipes.with_overrides(RecipeSet::from_file(path)?);
    }
    if let Some(preset) = target_preset {
        let target = TargetSpec::from_preset(preset)
            .ok_or_else(|| anyhow::anyhow!("unknown target preset `{preset}`"))?;
        recipes.recipes.retain(|e| {
            let tid_ok = e
                .match_rule
                .target_id
                .as_deref()
                .is_none_or(|t| t.eq_ignore_ascii_case(&target.id));
            let arch_ok = e.match_rule.arch.is_none_or(|a| a == target.arch);
            tid_ok && arch_ok
        });
    }
    if json {
        println!("{}", recipes.to_json_pretty()?);
    } else {
        println!(
            "{:<28} {:<12} {:<10} {:<24} NOTES",
            "RECIPE ID", "ARCH", "PRIORITY", "TARGET"
        );
        for r in &recipes.recipes {
            let arch = r
                .match_rule
                .arch
                .map_or_else(|| "*".to_owned(), |a| a.to_string());
            let target = r.match_rule.target_id.as_deref().unwrap_or("*");
            println!(
                "{:<28} {:<12} {:<10} {:<24} {}",
                r.id, arch, r.priority, target, r.notes
            );
        }
    }
    Ok(())
}

pub(crate) fn run_emit(
    mut program: KernelProgram,
    arch: TargetArch,
    target_preset: Option<&str>,
    recipe_files: &[PathBuf],
    out_path: Option<&Path>,
    adapt: bool,
    json: bool,
) -> anyhow::Result<()> {
    if let Some((target, recipes)) = load_recipe_context(arch, target_preset, recipe_files)?
        && let Some(applied_id) = recipes.apply_to_program(&target, &mut program)
    {
        eprintln!("applied recipe `{applied_id}` for target `{}`", target.id);
    } else if adapt {
        program = program.adapted_for(arch);
    }
    let emitted = program.emit(arch)?;
    let payload = if json {
        serde_json::to_string_pretty(&emitted).context("serializing EmittedKernelSource to JSON")?
    } else {
        emitted.source.clone()
    };

    if let Some(path) = out_path {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)
                .with_context(|| format!("creating parent directory {}", parent.display()))?;
        }
        fs::write(path, &payload)
            .with_context(|| format!("writing emitted kernel to {}", path.display()))?;
        eprintln!(
            "wrote {} ({}, entry={}, grid={:?}, block={:?}, smem={}B, pdl_safe={})",
            path.display(),
            emitted.arch,
            emitted.entry_symbol,
            emitted.launch_grid,
            emitted.launch_block,
            emitted.dynamic_smem_bytes,
            emitted.pdl_safe,
        );
    } else {
        print!("{payload}");
        if !payload.ends_with('\n') {
            println!();
        }
    }
    Ok(())
}

pub(crate) fn run_emit_keel(
    program: &KernelProgram,
    arch: TargetArch,
    out_path: Option<&Path>,
) -> anyhow::Result<()> {
    let keel_ir = laminar_core::dsl::emit_keel_ir(program, arch)?;
    if let Some(path) = out_path {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)
                .with_context(|| format!("creating parent directory {}", parent.display()))?;
        }
        fs::write(path, &keel_ir)
            .with_context(|| format!("writing emitted Keel IR to {}", path.display()))?;
        eprintln!(
            "wrote {} (keel-ir, kernel={})",
            path.display(),
            program.name
        );
    } else {
        print!("{keel_ir}");
        if !keel_ir.ends_with('\n') {
            println!();
        }
    }
    Ok(())
}

#[cfg(test)]
pub(crate) fn run_check(
    stdlib: &KernelStdlib,
    specs: &[String],
    arch: Option<TargetArch>,
) -> anyhow::Result<()> {
    run_check_with_options(Some(stdlib), specs, arch, false, None)
}

#[expect(
    clippy::too_many_lines,
    reason = "Handles parsing, typechecking, structural/arch validation, post-lowering verification, and graph planning."
)]
pub(crate) fn run_check_with_options(
    stdlib: Option<&KernelStdlib>,
    specs: &[String],
    arch: Option<TargetArch>,
    verify_lowered: bool,
    frontend: Option<&Frontend<'_>>,
) -> anyhow::Result<()> {
    let file_paths: Vec<PathBuf> = specs
        .iter()
        .map(PathBuf::from)
        .filter(|p| stdlib.is_none() || p.is_file())
        .collect();
    let mut parsed_files = parse_lam_module_files(&file_paths, frontend)?.into_iter();

    for spec in specs {
        let path = Path::new(spec);
        let module = if stdlib.is_none() || path.is_file() {
            let parsed = parsed_files
                .next()
                .expect("parsed_files matches file specs");
            ensure!(
                !parsed.kernels.is_empty()
                    || !parsed.graphs.is_empty()
                    || !parsed.rewrites.is_empty()
                    || !parsed.functions.is_empty()
                    || !parsed.codecs.is_empty(),
                "{}: file contains no `kernel`, `fn`, `codec`, `graph`, or `rewrite` definitions",
                path.display()
            );
            parsed
        } else if let Some(prog) = stdlib.and_then(|registry| registry.get(spec)) {
            LamModule {
                kernels: vec![prog.clone()],
                ..LamModule::default()
            }
        } else if let Some(prog) = laminar_core::dsl::embedded_program(spec) {
            LamModule {
                kernels: vec![prog],
                ..LamModule::default()
            }
        } else {
            bail!(
                "unknown stdlib kernel or missing .lam file {spec:?}; run `laminar list` to see available programs"
            );
        };

        let checkers = frontend.map_or_else(Checkers::default, |frontend| Checkers {
            types: frontend.type_checker,
            rules: frontend.rule_checker,
            specs: frontend.spec_checker,
            barriers: frontend.barrier_synthesizer,
        });
        let checked_graphs = typecheck_module_with(&module, checkers)?;

        for func in &module.functions {
            println!(
                "ok: {} {} ({} param(s)) syntax & staging valid",
                func.kind.as_str(),
                func.name,
                func.params.len()
            );
        }
        for codec in &module.codecs {
            println!(
                "ok: codec {} (storage={}, group_size={}, elems_per_word={}, companions={}, methods={}) valid",
                codec.name,
                codec.storage,
                codec.group_size,
                codec.elems_per_word,
                codec.companions.len(),
                codec.methods.len(),
            );
        }

        for program in &module.kernels {
            check_program(program, arch, checkers)?;
            if let Some(target_arch) = arch {
                program.validate(target_arch)?;
                let smem = program.schedule.estimate_smem_bytes(&program.body);
                println!(
                    "ok: kernel {} ({}) valid & typechecked for {target_arch} (block={}, stages={}, preload={}, pdl={}, est_smem={}B)",
                    program.name,
                    program.body.kind_name(),
                    program.schedule.block_threads,
                    program.schedule.stages,
                    program.schedule.preload_stages,
                    program.schedule.pdl.enabled,
                    smem,
                );
            } else {
                program.validate_structural()?;
                let smem = program.schedule.estimate_smem_bytes(&program.body);
                println!(
                    "ok: kernel {} ({}) syntax, types & schedule valid (block={}, stages={}, preload={}, pdl={}, est_smem={}B)",
                    program.name,
                    program.body.kind_name(),
                    program.schedule.block_threads,
                    program.schedule.stages,
                    program.schedule.preload_stages,
                    program.schedule.pdl.enabled,
                    smem,
                );
            }
            if verify_lowered {
                let target_arches: Vec<TargetArch> = match arch {
                    Some(a) => vec![a],
                    None => vec![
                        TargetArch::CudaSm120a,
                        TargetArch::Metal,
                        TargetArch::VulkanCoopMat,
                        TargetArch::CpuNeon,
                    ],
                };
                for target_arch in target_arches {
                    let emitted = match program.adapted_for(target_arch).emit(target_arch) {
                        Ok(e) => e,
                        Err(_) if arch.is_none() => continue,
                        Err(err) => return Err(err),
                    };
                    let rep = laminar_core::dsl::verify_emitted_kernel(&emitted);
                    if !rep.passed {
                        let details: Vec<String> = rep
                            .hazards
                            .iter()
                            .map(|h| {
                                format!(
                                    "  line {} [{:?}]: {} (`{}`)",
                                    h.line, h.kind, h.message, h.snippet
                                )
                            })
                            .collect();
                        bail!(
                            "post-lowering verification failed for kernel `{}` on {target_arch}:\n{}",
                            program.name,
                            details.join("\n")
                        );
                    }
                    println!(
                        "ok: lowered {} ({target_arch}, 0 static hazards)",
                        program.name
                    );
                }
            }
        }

        let profile = match arch {
            Some(TargetArch::CudaSm75) => graph::BackendProfile::CudaSm75,
            Some(TargetArch::CudaSm80 | TargetArch::CudaSm86) => graph::BackendProfile::CudaSm80,
            Some(TargetArch::CudaSm89) => graph::BackendProfile::CudaSm89,
            Some(TargetArch::CudaSm90a) => graph::BackendProfile::CudaSm90,
            Some(TargetArch::CudaSm100a) => graph::BackendProfile::CudaSm100,
            Some(TargetArch::Metal) => graph::BackendProfile::Metal,
            Some(
                TargetArch::RocmGfx1201
                | TargetArch::VulkanCoopMat
                | TargetArch::LevelZero
                | TargetArch::WebGpu
                | TargetArch::WebGl2,
            ) => graph::BackendProfile::Vulkan,
            Some(TargetArch::CpuAvx512 | TargetArch::CpuAvx2 | TargetArch::CpuNeon) => {
                graph::BackendProfile::CpuSimd
            }
            Some(TargetArch::CudaSm120a | TargetArch::CudaSm121a) | None => {
                graph::BackendProfile::CudaSm120
            }
        };
        for cg in &checked_graphs {
            let ir = lower_checked_graph_to_ir(cg)?;
            let report = graph::optimize_graph(&ir, &profile.caps());
            let batch = cg.defaults.get("B").copied().unwrap_or(1) as usize;
            let seq = cg.defaults.get("S").copied().unwrap_or(1) as usize;
            let plan = graph::plan_memory(&report.graph, batch, seq, graph::DEFAULT_BUFFER_ALIGN)?;
            println!(
                "ok: graph {} typechecked & planned ({} -> {} nodes after {} fusion(s), arena={} B, naive={} B, reuse={:.2}x)",
                cg.def.name,
                report.original_nodes,
                report.optimized_nodes,
                report.fused_count,
                plan.arena_bytes,
                plan.naive_bytes,
                plan.reuse_ratio,
            );
        }
    }
    Ok(())
}

pub(crate) fn run_fmt(files: &[PathBuf], write: bool, check: bool) -> anyhow::Result<()> {
    format_files(files, write, check, None, None)
}

pub(crate) fn format_files(
    files: &[PathBuf],
    write: bool,
    check: bool,
    host_entry: Option<&str>,
    frontend: Option<&Frontend<'_>>,
) -> anyhow::Result<()> {
    let mut unformatted = Vec::new();
    for path in files {
        let original = fs::read_to_string(path)
            .with_context(|| format!("reading .lam source from {}", path.display()))?;
        let formatted = if let Some(entry) = host_entry {
            super::host_tools::format(path, &original, entry, write)?
        } else {
            let module = super::parse_lam_source(path, &original, frontend)?;
            format_lam_module(&module)
        };
        if check {
            if original != formatted {
                eprintln!("{}: needs formatting", path.display());
                unformatted.push(path.display().to_string());
            }
        } else if write {
            if original != formatted {
                fs::write(path, &formatted)
                    .with_context(|| format!("writing formatted .lam to {}", path.display()))?;
                eprintln!("formatted {}", path.display());
            }
        } else {
            print!("{formatted}");
        }
    }
    if check && !unformatted.is_empty() {
        let host = host_entry
            .map(|entry| format!(" --host-entry {entry}"))
            .unwrap_or_default();
        bail!(
            "{} file(s) need formatting ({}); run `laminar fmt{host} --write`",
            unformatted.len(),
            unformatted.join(", ")
        );
    }
    Ok(())
}

pub(crate) fn run_bindgen(
    files: &[PathBuf],
    host: HostCodegenTarget,
    arch: TargetArch,
    struct_name: &str,
    only: &[String],
    exclude: &[String],
    out_path: Option<&Path>,
) -> anyhow::Result<()> {
    let module = parse_lam_modules(files, only, exclude)?;
    let rust_src = emit_rust_bindings(&module, host, arch, struct_name)?;
    if let Some(path) = out_path {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)
                .with_context(|| format!("creating parent directory {}", parent.display()))?;
        }
        fs::write(path, &rust_src)
            .with_context(|| format!("writing Rust bindings to {}", path.display()))?;
        eprintln!(
            "wrote {} ({} kernels, {} graphs, host={host:?}, arch={arch})",
            path.display(),
            module.kernels.len(),
            module.graphs.len()
        );
    } else {
        print!("{rust_src}");
    }
    Ok(())
}

#[expect(
    clippy::too_many_arguments,
    reason = "CLI build entrypoint forwards parsed bundle options."
)]
pub(crate) fn run_build(
    files: &[PathBuf],
    arch: TargetArch,
    target_preset: Option<&str>,
    recipe_files: &[PathBuf],
    out_dir: &Path,
    host: Option<HostCodegenTarget>,
    struct_name: &str,
    adapt: bool,
    only: &[String],
    exclude: &[String],
) -> anyhow::Result<()> {
    let module = parse_lam_modules(files, only, exclude)?;
    typecheck_module(&module)?;
    fs::create_dir_all(out_dir)
        .with_context(|| format!("creating bundle directory {}", out_dir.display()))?;
    let recipe_ctx = load_recipe_context(arch, target_preset, recipe_files)?;

    let ext = arch.file_ext();
    let mut functions = BTreeMap::new();
    for k in &module.kernels {
        let mut prog = k.clone();
        let applied_recipe = if let Some((ref target, ref recipes)) = recipe_ctx {
            recipes.apply_to_program(target, &mut prog)
        } else {
            None
        };
        if applied_recipe.is_none() && adapt {
            prog = prog.adapted_for(arch);
        }
        let emitted = prog.emit(arch)?;
        let artifact_stem = if emitted.entry_symbol == "main" {
            prog.name.as_str()
        } else {
            emitted.entry_symbol.as_str()
        };
        let fname = format!("{artifact_stem}.{ext}");
        let dst = out_dir.join(&fname);
        fs::write(&dst, &emitted.source)
            .with_context(|| format!("writing emitted kernel to {}", dst.display()))?;
        let mut entry = if arch == TargetArch::Metal {
            serde_json::json!({
                "artifact": fname,
                "source": fname,
                "format": ext,
            })
        } else {
            serde_json::json!({
                "artifact": fname,
                "format": ext,
            })
        };
        if emitted.dynamic_smem_bytes > 0 {
            entry["max_dynamic_smem"] = serde_json::json!(emitted.dynamic_smem_bytes);
        }
        functions.insert(artifact_stem.to_owned(), entry);
    }

    let manifest_arch = arch.cuda_arch_flag().unwrap_or_else(|| arch.as_str());
    let manifest = serde_json::json!({
        "schema_version": 1,
        "arch": manifest_arch,
        "functions": functions,
    });
    let manifest_path = out_dir.join("manifest.json");
    fs::write(
        &manifest_path,
        serde_json::to_string_pretty(&manifest).context("serializing manifest.json")?,
    )
    .with_context(|| format!("writing {}", manifest_path.display()))?;

    if let Some(host_target) = host {
        let rust_src = emit_rust_bindings(&module, host_target, arch, struct_name)?;
        let bindings_path = out_dir.join("bindings.rs");
        fs::write(&bindings_path, rust_src)
            .with_context(|| format!("writing {}", bindings_path.display()))?;
    }

    eprintln!(
        "built bundle in {} ({} kernels, {} graphs, arch={arch}, manifest=manifest.json{})",
        out_dir.display(),
        module.kernels.len(),
        module.graphs.len(),
        if host.is_some() {
            ", host=bindings.rs"
        } else {
            ""
        }
    );
    Ok(())
}

pub(crate) fn run_export_stdlib(stdlib: &KernelStdlib, out_dir: &Path) -> anyhow::Result<()> {
    let count = stdlib.export_lam_dir(out_dir)?;
    println!(
        "exported {count} KernelStdlib .lam files to {}",
        out_dir.display()
    );
    Ok(())
}
