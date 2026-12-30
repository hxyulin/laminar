//! `laminar` CLI binary for listing, checking, formatting, exporting, auditing,
//! autotuning, and lowering `.lam` Tile-Schedule DSL kernels and planning fused
//! `ModelGraph` activation arenas.

use std::{path::PathBuf, process::ExitCode};

use clap::{Arg, ArgAction, Command, ValueHint, parser::ValueSource, value_parser};
use laminar_core::{TargetSpec, codegen_rust::HostCodegenTarget, dsl::TargetArch, graph};

#[cfg(feature = "keel")]
mod cc;
mod commands;
use commands::host_tools;

use commands::{
    GraphPlanOptions, SolveCliOptions, audit_command, auto_schedule_command, autotune_command,
    bench_metal_command, compile_graph_command, compile_model_command, coopt_command,
    doctor_command, eval_graph_command, expand_command, graph_command, inspect_command,
    jit_command, load_stdlib, lsp_command, manifest_command, prove_command, recipes_command,
    run_audit, run_audit_lowered, run_auto_schedule, run_autotune, run_bench_metal, run_bindgen,
    run_build, run_check_with_options, run_compile_graph, run_compile_model, run_coopt, run_doctor,
    run_emit, run_emit_keel, run_eval_graph, run_expand, run_export_stdlib, run_fmt, run_graph,
    run_inspect, run_jit, run_list, run_lsp, run_manifest, run_prove, run_recipes, run_solve,
    run_symbols, run_targets, run_verify, solve_command, stdlib_arg, symbols_command,
    targets_command, verify_command,
};

#[expect(
    clippy::too_many_lines,
    reason = "Declarative clap CLI specification for all laminar subcommands."
)]
fn command() -> Command {
    Command::new("laminar")
        .bin_name("laminar")
        .version(env!("CARGO_PKG_VERSION"))
        .about("Laminar .lam kernel compiler, formatter, and ModelGraph fusion/arena planner")
        .subcommand_required(true)
        .arg_required_else_help(true)
        .subcommands(vec![
            #[cfg(feature = "keel")]
            cc::command(),
            commands::host::command(),
            Command::new("list")
                .about("List registered KernelStdlib programs and supported target architectures")
                .arg(stdlib_arg()),
            commands::host::frontend_options(Command::new("emit"))
                .about("Lower a stdlib kernel or .lam file to backend source code")
                .arg(
                    Arg::new("spec")
                        .value_name("NAME_OR_LAM")
                        .help("KernelStdlib program name or path to a .lam kernel file")
                        .required(true),
                )
                .arg(
                    Arg::new("arch")
                        .long("arch")
                        .value_name("ARCH")
                        .value_parser(value_parser!(TargetArch))
                        .help("Target architecture (cuda-sm75, cuda-sm80, cuda-sm86, cuda-sm89, cuda-sm90a, cuda-sm120a, metal, vulkan, cpu-avx512, cpu-avx2, cpu-neon); inferred automatically when --target is set")
                        .required_unless_present_any(["keel", "target"]),
                )
                .arg(
                    Arg::new("keel")
                        .long("keel")
                        .action(ArgAction::SetTrue)
                        .help("Emit Keel SSA IR (.keel) via Laminar's 4-pass verified BlockIr"),
                )
                .arg(
                    Arg::new("target")
                        .long("target")
                        .value_name("PRESET")
                        .help("Optional hardware target preset (e.g. rtx3090, titan-rtx, h100-sxm, metal-m5-max) to resolve built-in/custom machine recipes"),
                )
                .arg(
                    Arg::new("recipe")
                        .long("recipe")
                        .value_name("FILE")
                        .value_hint(ValueHint::FilePath)
                        .value_parser(value_parser!(PathBuf))
                        .action(ArgAction::Append)
                        .help("Layer machine-specific JSON schedule override recipe file(s) on top of built-in recipes"),
                )
                .arg(
                    Arg::new("kernel")
                        .long("kernel")
                        .value_name("NAME")
                        .help("Select a specific kernel name when emitting from a multi-kernel .lam file"),
                )
                .arg(
                    Arg::new("out")
                        .long("out")
                        .value_name("FILE")
                        .value_hint(ValueHint::FilePath)
                        .value_parser(value_parser!(PathBuf))
                        .help("Write emitted output to FILE instead of stdout"),
                )
                .arg(
                    Arg::new("adapt")
                        .long("adapt")
                        .action(ArgAction::SetTrue)
                        .help("Automatically adapt schedule knobs (PDL, TMA, MMA, SMEM) to the target architecture"),
                )
                .arg(
                    Arg::new("json")
                        .long("json")
                        .action(ArgAction::SetTrue)
                        .help("Emit full EmittedKernelSource metadata + source as JSON"),
                )
                .arg(stdlib_arg().conflicts_with("lexer-bytecode")),
            commands::host::frontend_options(Command::new("check"))
                .arg(host_tools::entry_arg().conflicts_with_all(["arch", "verify_lowered", "stdlib", "lexer-bytecode"]))
                .alias("validate")
                .about("Parse and validate .lam file(s) or stdlib kernels with line:col diagnostics")
                .arg(
                    Arg::new("specs")
                        .value_name("FILE_OR_NAME")
                        .help("One or more .lam files or KernelStdlib program names")
                        .num_args(1..)
                        .required(true),
                )
                .arg(
                    Arg::new("arch")
                        .long("arch")
                        .value_name("ARCH")
                        .value_parser(value_parser!(TargetArch))
                        .help("Optional target architecture to validate hardware invariants against"),
                )
                .arg(
                    Arg::new("verify_lowered")
                        .long("verify-lowered")
                        .action(ArgAction::SetTrue)
                        .help("Additionally lower each kernel and run the post-lowering static source verifier across supported backends"),
                )
                .arg(stdlib_arg().conflicts_with("lexer-bytecode")),
            commands::host::frontend_options(Command::new("fmt"))
                .arg(host_tools::entry_arg().conflicts_with("lexer-bytecode"))
                .about("Format .lam kernel source file(s) canonically")
                .arg(
                    Arg::new("files")
                        .value_name("FILE")
                        .value_hint(ValueHint::FilePath)
                        .value_parser(value_parser!(PathBuf))
                        .help("One or more .lam files to format")
                        .num_args(1..)
                        .required(true),
                )
                .arg(
                    Arg::new("write")
                        .short('w')
                        .long("write")
                        .action(ArgAction::SetTrue)
                        .conflicts_with_all(["check", "lexer-bytecode"])
                        .help("Write formatted output back to files in place"),
                )
                .arg(
                    Arg::new("check")
                        .long("check")
                        .action(ArgAction::SetTrue)
                        .conflicts_with("write")
                        .help("Exit non-zero if any file is not canonically formatted"),
                ),
            Command::new("export-stdlib")
                .about("Export all registered KernelStdlib programs as canonical .lam files")
                .arg(
                    Arg::new("out_dir")
                        .long("out-dir")
                        .value_name("DIR")
                        .value_hint(ValueHint::DirPath)
                        .value_parser(value_parser!(PathBuf))
                        .help("Destination directory where <name>.lam files will be written")
                        .required(true),
                )
                .arg(stdlib_arg()),
            Command::new("bindgen")
                .about("Emit strongly-typed Rust host bindings and static graph arena plans from one or more .lam modules")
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
                    Arg::new("host")
                        .long("host")
                        .value_name("HOST")
                        .default_value("cuda-rust")
                        .help("Host binding target (cuda-rust or metal-rust)"),
                )
                .arg(
                    Arg::new("arch")
                        .long("arch")
                        .value_name("ARCH")
                        .default_value("cuda-sm120a")
                        .value_parser(value_parser!(TargetArch))
                        .help("Target device architecture for launch configs and graph fusion"),
                )
                .arg(
                    Arg::new("struct_name")
                        .long("struct")
                        .value_name("IDENT")
                        .default_value("LaminarKernels")
                        .help("Generated Rust struct identifier"),
                )
                .arg(
                    Arg::new("only_entry")
                        .long("only")
                        .value_name("NAME")
                        .action(ArgAction::Append)
                        .help("Restrict binding emission to specific kernel name(s)"),
                )
                .arg(
                    Arg::new("exclude_entry")
                        .long("exclude")
                        .value_name("NAME")
                        .action(ArgAction::Append)
                        .help("Exclude specific kernel name(s) from binding emission"),
                )
                .arg(
                    Arg::new("out")
                        .long("out")
                        .value_name("FILE")
                        .value_hint(ValueHint::FilePath)
                        .value_parser(value_parser!(PathBuf))
                        .help("Write generated Rust bindings to FILE instead of stdout"),
                ),
            Command::new("build")
                .about("Compile one or more .lam modules into a drop-in kernel bundle (sources + manifest.json + optional Rust bindings)")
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
                    Arg::new("arch")
                        .long("arch")
                        .value_name("ARCH")
                        .value_parser(value_parser!(TargetArch))
                        .help("Target architecture (cuda-sm75, cuda-sm80, cuda-sm86, cuda-sm89, cuda-sm90a, cuda-sm120a, metal, vulkan, cpu-avx512, cpu-avx2, cpu-neon); inferred automatically when --target is set")
                        .required_unless_present_any(["keel", "target"]),
                )
                .arg(
                    Arg::new("keel")
                        .long("keel")
                        .action(ArgAction::SetTrue)
                        .help("Emit Keel SSA IR (.keel) via Laminar's 4-pass verified BlockIr"),
                )
                .arg(
                    Arg::new("target")
                        .long("target")
                        .value_name("PRESET")
                        .help("Optional hardware target preset (e.g. rtx3090, titan-rtx, h100-sxm, metal-m5-max) to resolve built-in/custom machine recipes"),
                )
                .arg(
                    Arg::new("recipe")
                        .long("recipe")
                        .value_name("FILE")
                        .value_hint(ValueHint::FilePath)
                        .value_parser(value_parser!(PathBuf))
                        .action(ArgAction::Append)
                        .help("Layer machine-specific JSON schedule override recipe file(s) on top of built-in recipes"),
                )
                .arg(
                    Arg::new("out_dir")
                        .long("out-dir")
                        .value_name("DIR")
                        .value_hint(ValueHint::DirPath)
                        .value_parser(value_parser!(PathBuf))
                        .help("Destination bundle directory")
                        .required(true),
                )
                .arg(
                    Arg::new("host")
                        .long("host")
                        .value_name("HOST")
                        .help("Optional Rust host binding target (cuda-rust or metal-rust) written to bindings.rs"),
                )
                .arg(
                    Arg::new("struct_name")
                        .long("struct")
                        .value_name("IDENT")
                        .default_value("LaminarKernels")
                        .help("Generated Rust struct identifier when --host is set"),
                )
                .arg(
                    Arg::new("adapt")
                        .long("adapt")
                        .action(ArgAction::SetTrue)
                        .help("Automatically adapt schedules (PDL, TMA, MMA, SMEM) for --arch"),
                )
                .arg(
                    Arg::new("only_entry")
                        .long("only")
                        .value_name("NAME")
                        .action(ArgAction::Append)
                        .help("Restrict bundle emission to specific kernel name(s)"),
                )
                .arg(
                    Arg::new("exclude_entry")
                        .long("exclude")
                        .value_name("NAME")
                        .action(ArgAction::Append)
                        .help("Exclude specific kernel name(s) from bundle emission"),
                ),
            graph_command(),
            targets_command(),
            recipes_command(),
            solve_command(),
            inspect_command(),
            manifest_command(),
            auto_schedule_command(),
            autotune_command(),
            audit_command(),
            jit_command(),
            coopt_command(),
            compile_model_command(),
            doctor_command(),
            compile_graph_command(),
            eval_graph_command(),
            verify_command(),
            prove_command(),
            bench_metal_command(),
            commands::host::frontend_options(symbols_command()).arg(host_tools::entry_arg().requires("paths").conflicts_with_all(["templates", "lexer-bytecode"])),
            commands::host::frontend_options(expand_command()).arg(host_tools::entry_arg().conflicts_with("lexer-bytecode")),
            lsp_command(),
        ])
}

#[expect(
    clippy::too_many_lines,
    reason = "Top-level CLI dispatch covers all subcommands (list, emit, check, fmt, export-stdlib, bindgen, build, graph)."
)]
fn main() -> ExitCode {
    let mut cmd = command();
    let (sub, mut sub_m) = cmd
        .get_matches_mut()
        .remove_subcommand()
        .expect("a subcommand is required");

    let result = match sub.as_str() {
        #[cfg(feature = "keel")]
        "cc" => cc::run(&sub_m),
        "host" => commands::host::run(&sub_m),
        "list" => {
            let stdlib_dir = sub_m.remove_one::<PathBuf>("stdlib");
            load_stdlib(stdlib_dir.as_deref()).map(|stdlib| run_list(&stdlib))
        }
        "emit" => {
            let stdlib_dir = sub_m.remove_one::<PathBuf>("stdlib");
            let spec = sub_m
                .remove_one::<String>("spec")
                .expect("spec argument is required");
            let emit_keel = sub_m.get_flag("keel");
            let arch = sub_m.remove_one::<TargetArch>("arch");
            let target_preset = sub_m.remove_one::<String>("target");
            let recipe_files: Vec<PathBuf> = sub_m
                .remove_many::<PathBuf>("recipe")
                .map(Iterator::collect)
                .unwrap_or_default();
            let kernel_name = sub_m.remove_one::<String>("kernel");
            let out_path = sub_m.remove_one::<PathBuf>("out");
            let adapt = sub_m.get_flag("adapt");
            let json = sub_m.get_flag("json");
            let program = if let Some(path) = sub_m.get_one::<PathBuf>("lexer-bytecode") {
                commands::host::with_frontend(
                    &sub_m,
                    path,
                    std::slice::from_ref(&spec),
                    |frontend| {
                        commands::load_file_program(
                            std::path::Path::new(&spec),
                            kernel_name.as_deref(),
                            Some(frontend),
                        )
                    },
                )
            } else {
                load_stdlib(stdlib_dir.as_deref()).and_then(|stdlib| {
                    commands::load_program(&stdlib, &spec, kernel_name.as_deref())
                })
            };
            program.and_then(|program| {
                if emit_keel {
                    run_emit_keel(
                        &program,
                        arch.unwrap_or(TargetArch::CpuNeon),
                        out_path.as_deref(),
                    )
                } else {
                    let resolved_arch = if let Some(a) = arch {
                        a
                    } else {
                        let preset = target_preset
                            .as_deref()
                            .expect("--arch or --target is required unless --keel is set");
                        TargetSpec::from_preset_or_auto(preset)
                            .ok_or_else(|| anyhow::anyhow!("unknown target preset `{preset}`"))?
                            .arch
                    };
                    run_emit(
                        program,
                        resolved_arch,
                        target_preset.as_deref(),
                        &recipe_files,
                        out_path.as_deref(),
                        adapt,
                        json,
                    )
                }
            })
        }
        "check" => {
            let stdlib_dir = sub_m.remove_one::<PathBuf>("stdlib");
            let specs: Vec<String> = sub_m
                .remove_many::<String>("specs")
                .expect("at least one spec is required")
                .collect();
            let arch = sub_m.remove_one::<TargetArch>("arch");
            let verify_lowered = sub_m.get_flag("verify_lowered");
            if let Some(entry) = sub_m.get_one::<String>("host-entry") {
                host_tools::check(&specs, entry)
            } else if let Some(path) = sub_m.get_one::<PathBuf>("lexer-bytecode") {
                commands::host::with_frontend(&sub_m, path, &specs, |frontend| {
                    run_check_with_options(None, &specs, arch, verify_lowered, Some(frontend))
                })
            } else if stdlib_dir.is_none()
                && specs
                    .iter()
                    .all(|spec| std::path::Path::new(spec).is_file())
            {
                run_check_with_options(None, &specs, arch, verify_lowered, None)
            } else {
                load_stdlib(stdlib_dir.as_deref()).and_then(|stdlib| {
                    run_check_with_options(Some(&stdlib), &specs, arch, verify_lowered, None)
                })
            }
        }
        "fmt" => {
            let files: Vec<PathBuf> = sub_m
                .remove_many::<PathBuf>("files")
                .expect("at least one file is required")
                .collect();
            let write = sub_m.get_flag("write");
            let check = sub_m.get_flag("check");
            if let Some(entry) = sub_m.get_one::<String>("host-entry") {
                commands::emit_build::format_files(&files, write, check, Some(entry), None)
            } else if let Some(path) = sub_m.get_one::<PathBuf>("lexer-bytecode") {
                commands::host::with_frontend(&sub_m, path, &files, |frontend| {
                    commands::emit_build::format_files(&files, false, check, None, Some(frontend))
                })
            } else {
                run_fmt(&files, write, check)
            }
        }
        "export-stdlib" => {
            let stdlib_dir = sub_m.remove_one::<PathBuf>("stdlib");
            let out_dir = sub_m
                .remove_one::<PathBuf>("out_dir")
                .expect("--out-dir is required");
            load_stdlib(stdlib_dir.as_deref())
                .and_then(|stdlib| run_export_stdlib(&stdlib, &out_dir))
        }
        "bindgen" => {
            let files: Vec<PathBuf> = sub_m
                .remove_many::<PathBuf>("files")
                .expect("at least one file argument is required")
                .collect();
            let host_str = sub_m
                .remove_one::<String>("host")
                .unwrap_or_else(|| "cuda-rust".to_owned());
            let arch = sub_m
                .remove_one::<TargetArch>("arch")
                .unwrap_or(TargetArch::CudaSm120a);
            let struct_name = sub_m
                .remove_one::<String>("struct_name")
                .unwrap_or_else(|| "LaminarKernels".to_owned());
            let only: Vec<String> = sub_m
                .remove_many::<String>("only_entry")
                .map(Iterator::collect)
                .unwrap_or_default();
            let exclude: Vec<String> = sub_m
                .remove_many::<String>("exclude_entry")
                .map(Iterator::collect)
                .unwrap_or_default();
            let out_path = sub_m.remove_one::<PathBuf>("out");
            HostCodegenTarget::parse(&host_str).and_then(|host| {
                run_bindgen(
                    &files,
                    host,
                    arch,
                    &struct_name,
                    &only,
                    &exclude,
                    out_path.as_deref(),
                )
            })
        }
        "build" => {
            let files: Vec<PathBuf> = sub_m
                .remove_many::<PathBuf>("files")
                .expect("at least one file argument is required")
                .collect();
            let arch = sub_m.remove_one::<TargetArch>("arch");
            let target_preset = sub_m.remove_one::<String>("target");
            let resolved_arch = if let Some(a) = arch {
                Ok(a)
            } else if let Some(preset) = target_preset.as_deref() {
                TargetSpec::from_preset_or_auto(preset)
                    .map(|t| t.arch)
                    .ok_or_else(|| anyhow::anyhow!("unknown target preset `{preset}`"))
            } else {
                Err(anyhow::anyhow!("--arch or --target is required"))
            };
            let recipe_files: Vec<PathBuf> = sub_m
                .remove_many::<PathBuf>("recipe")
                .map(Iterator::collect)
                .unwrap_or_default();
            let out_dir = sub_m
                .remove_one::<PathBuf>("out_dir")
                .expect("--out-dir is required");
            let host = sub_m
                .remove_one::<String>("host")
                .map(|s| HostCodegenTarget::parse(&s))
                .transpose();
            let struct_name = sub_m
                .remove_one::<String>("struct_name")
                .unwrap_or_else(|| "LaminarKernels".to_owned());
            let adapt = sub_m.get_flag("adapt");
            let only: Vec<String> = sub_m
                .remove_many::<String>("only_entry")
                .map(Iterator::collect)
                .unwrap_or_default();
            let exclude: Vec<String> = sub_m
                .remove_many::<String>("exclude_entry")
                .map(Iterator::collect)
                .unwrap_or_default();
            resolved_arch.and_then(|arch| {
                host.and_then(|host| {
                    run_build(
                        &files,
                        arch,
                        target_preset.as_deref(),
                        &recipe_files,
                        &out_dir,
                        host,
                        &struct_name,
                        adapt,
                        &only,
                        &exclude,
                    )
                })
            })
        }
        "graph" => {
            let model = sub_m
                .remove_one::<PathBuf>("model")
                .expect("model path is required");
            let opts = GraphPlanOptions {
                backend: sub_m
                    .remove_one::<graph::BackendProfile>("backend")
                    .unwrap_or(graph::BackendProfile::CudaSm120),
                batch: sub_m.remove_one::<usize>("batch").unwrap_or(1),
                seq_len: sub_m.remove_one::<usize>("seq_len").unwrap_or(1),
                kv_len: sub_m.remove_one::<usize>("kv_len").unwrap_or(4096),
                offload_experts: sub_m.remove_one::<usize>("offload_experts").unwrap_or(0),
                json: sub_m.get_flag("json"),
            };
            run_graph(&model, opts)
        }
        "targets" => {
            let json = sub_m.get_flag("json");
            run_targets(json)
        }
        "recipes" => {
            let target_preset = sub_m.remove_one::<String>("target");
            let recipe_files: Vec<PathBuf> = sub_m
                .remove_many::<PathBuf>("recipe")
                .map(Iterator::collect)
                .unwrap_or_default();
            let json = sub_m.get_flag("json");
            run_recipes(target_preset.as_deref(), &recipe_files, json)
        }
        "solve" => {
            let model = sub_m
                .remove_one::<String>("model")
                .expect("model preset or config path is required");
            let mut target = sub_m
                .remove_one::<TargetSpec>("target")
                .unwrap_or_else(|| TargetSpec::from_preset("rtx5090").expect("rtx5090 preset"));
            if let Some(host_ram) = sub_m.remove_one::<f64>("host_ram_gib") {
                target = target.with_host_ram_gib(host_ram);
            }
            if let Some(pcie_bw) = sub_m.remove_one::<f64>("pcie_bw") {
                target = target.with_pcie_bw_gbs(pcie_bw);
            }
            if let Some(cpu_bw) = sub_m.remove_one::<f64>("cpu_bw") {
                target = target.with_cpu_ddr_bw_gbs(cpu_bw);
            }
            if let Some(hbm_bw) = sub_m.remove_one::<f64>("hbm_bw") {
                target = target.with_hbm_bw_gbs(hbm_bw);
            }
            let opts = SolveCliOptions {
                target,
                vram_budget_gib: sub_m.remove_one::<f64>("vram_gib"),
                batch: sub_m.remove_one::<usize>("batch").unwrap_or(1),
                context_len: sub_m.remove_one::<usize>("context").unwrap_or(4096),
                top: sub_m.remove_one::<usize>("top").unwrap_or(8),
                allow_dual_bus: sub_m.get_flag("dual_bus"),
                allow_mtp: sub_m.get_flag("mtp"),
                safety_margin_gib: sub_m
                    .remove_one::<f64>("safety_margin")
                    .unwrap_or(graph::DEFAULT_SAFETY_MARGIN_GIB),
                weights_format: sub_m.remove_one::<String>("weights"),
                experts_format: sub_m.remove_one::<String>("experts"),
                lm_head_format: sub_m.remove_one::<String>("lm_head"),
                json: sub_m.get_flag("json"),
            };
            run_solve(&model, opts)
        }
        "inspect" => {
            let stdlib_dir = sub_m.remove_one::<PathBuf>("stdlib");
            let spec = sub_m
                .remove_one::<String>("spec")
                .expect("spec argument is required");
            let kernel = sub_m.remove_one::<String>("kernel");
            let target = sub_m.remove_one::<TargetSpec>("target");
            let tune_json = sub_m.get_flag("tune_json");
            let max_points = sub_m.remove_one::<usize>("max_points").unwrap_or(4096);
            load_stdlib(stdlib_dir.as_deref()).and_then(|stdlib| {
                run_inspect(
                    &stdlib,
                    &spec,
                    kernel.as_deref(),
                    target.as_ref(),
                    tune_json,
                    max_points,
                )
            })
        }
        "manifest" => {
            let files: Vec<PathBuf> = sub_m
                .remove_many::<PathBuf>("files")
                .expect("at least one file argument is required")
                .collect();
            let target_strs: Vec<String> = sub_m
                .remove_many::<String>("targets")
                .expect("--targets is required")
                .collect();
            let vram_tier = sub_m.remove_one::<String>("vram_tier");
            let out_path = sub_m
                .remove_one::<PathBuf>("out")
                .expect("--out is required");
            let emit_rust = sub_m.remove_one::<PathBuf>("emit_rust");
            let struct_name = sub_m
                .remove_one::<String>("struct_name")
                .unwrap_or_else(|| "Laminar".to_owned());
            let only: Vec<String> = sub_m
                .remove_many::<String>("only_entry")
                .map(Iterator::collect)
                .unwrap_or_default();
            let exclude: Vec<String> = sub_m
                .remove_many::<String>("exclude_entry")
                .map(Iterator::collect)
                .unwrap_or_default();
            run_manifest(
                &files,
                &target_strs,
                vram_tier.as_deref(),
                &out_path,
                emit_rust.as_deref(),
                &struct_name,
                &only,
                &exclude,
            )
        }
        "auto-schedule" => {
            let stdlib_dir = sub_m.remove_one::<PathBuf>("stdlib");
            let spec = sub_m
                .remove_one::<String>("spec")
                .expect("spec argument is required");
            let target = sub_m
                .remove_one::<TargetSpec>("target")
                .unwrap_or_else(|| TargetSpec::from_preset("rtx5090").expect("rtx5090 preset"));
            let kernel = sub_m.remove_one::<String>("kernel");
            let top = sub_m.remove_one::<usize>("top").unwrap_or(5);
            let json = sub_m.get_flag("json");
            load_stdlib(stdlib_dir.as_deref()).and_then(|stdlib| {
                run_auto_schedule(&stdlib, &spec, &target, kernel.as_deref(), top, json)
            })
        }
        "autotune" => {
            let stdlib_dir = sub_m.remove_one::<PathBuf>("stdlib");
            let spec = sub_m
                .remove_one::<String>("spec")
                .expect("spec argument is required");
            let target = sub_m
                .remove_one::<TargetSpec>("target")
                .unwrap_or_else(|| TargetSpec::from_preset("rtx4090").expect("rtx4090 preset"));
            let kernel = sub_m.remove_one::<String>("kernel");
            let top_k = sub_m.remove_one::<usize>("top_k").unwrap_or(8);
            let warmup = sub_m.remove_one::<usize>("warmup").unwrap_or(10);
            let iters = sub_m.remove_one::<usize>("iters").unwrap_or(50);
            let device = sub_m.remove_one::<i32>("device").unwrap_or(0);
            let compile_only = sub_m.get_flag("compile_only");
            let reject_spills = !sub_m.get_flag("allow_spills");
            let verify_parity = !sub_m.get_flag("no_verify_parity");
            let verify_non_finite = sub_m.get_flag("verify_non_finite");
            let emit_recipe = sub_m.remove_one::<PathBuf>("emit_recipe");
            let json = sub_m.get_flag("json");
            let cfg = laminar_runtime::AutotuneConfig {
                top_k,
                warmup,
                iters,
                reject_spills,
                verify_parity,
                verify_non_finite,
                ..laminar_runtime::AutotuneConfig::default()
            };
            load_stdlib(stdlib_dir.as_deref()).and_then(|stdlib| {
                run_autotune(
                    &stdlib,
                    &spec,
                    &target,
                    kernel.as_deref(),
                    device,
                    compile_only,
                    &cfg,
                    emit_recipe.as_deref(),
                    json,
                )
            })
        }
        "audit" => {
            let stdlib_dir = sub_m.remove_one::<PathBuf>("stdlib");
            let spec = sub_m.remove_one::<String>("spec");
            let config_path = sub_m.remove_one::<PathBuf>("config");
            let target = sub_m
                .remove_one::<TargetSpec>("target")
                .unwrap_or_else(|| TargetSpec::from_preset("rtx5090").expect("rtx5090 preset"));
            let kernel_list: Vec<String> = sub_m
                .remove_many::<String>("kernel")
                .map_or_else(Vec::new, Iterator::collect);
            let kernel = (!kernel_list.is_empty()).then(|| kernel_list.join(","));
            let no_cache = sub_m.get_flag("no_cache");
            let jobs = sub_m.remove_one::<usize>("jobs");
            let mut includes: Vec<PathBuf> = sub_m
                .remove_many::<PathBuf>("include")
                .map_or_else(Vec::new, Iterator::collect);
            let extra_ro: Vec<String> = sub_m
                .remove_many::<String>("read_only")
                .map_or_else(Vec::new, Iterator::collect);
            let cli_max_spills = sub_m.value_source("max_spills") == Some(ValueSource::CommandLine);
            let cli_max_stack = sub_m.value_source("max_stack") == Some(ValueSource::CommandLine);
            let cli_max_regs = sub_m.value_source("max_regs") == Some(ValueSource::CommandLine);
            let max_spills = sub_m.remove_one::<u32>("max_spills").unwrap_or(0);
            let max_stack = sub_m.remove_one::<u32>("max_stack").unwrap_or(0);
            let max_regs = sub_m.remove_one::<u32>("max_regs");
            let allow_local_ops = sub_m.get_flag("allow_local_ops");
            let strict_abi_frame = sub_m.get_flag("strict_abi_frame");
            let lam_files: Vec<PathBuf> = sub_m
                .remove_many::<PathBuf>("lam_files")
                .map_or_else(Vec::new, Iterator::collect);
            let no_pdl = sub_m.get_flag("no_pdl");
            let require_pdl_wait = sub_m.get_flag("require_pdl_wait");
            let verbose = sub_m.get_flag("verbose");
            let json = sub_m.get_flag("json");

            let audit_config = match config_path.as_deref() {
                Some(p) => match laminar_runtime::AuditConfig::load(p) {
                    Ok(cfg) => {
                        for dir in &cfg.include_dirs {
                            if dir.is_absolute() || dir.is_dir() {
                                includes.push(dir.clone());
                            } else if let Some(parent) = p.parent() {
                                includes.push(parent.join(dir));
                            } else {
                                includes.push(dir.clone());
                            }
                        }
                        Some(cfg)
                    }
                    Err(err) => {
                        eprintln!("error: {err:#}");
                        return ExitCode::FAILURE;
                    }
                },
                None => None,
            };

            let mut policy = laminar_runtime::AuditPolicy::default();
            if let Some(ref cfg) = audit_config {
                cfg.apply_defaults_to_policy(&mut policy);
            }
            if cli_max_spills {
                policy.max_spill_bytes = max_spills;
            }
            if cli_max_stack {
                policy.max_stack_frame_bytes = max_stack;
            }
            if cli_max_regs {
                policy.max_registers = max_regs;
            }
            if allow_local_ops {
                policy.forbid_local_mem_ops = false;
            }
            if strict_abi_frame {
                policy.allow_abi_frame = false;
            }
            for lam_path in &lam_files {
                let progs = match commands::parse_lam_file(lam_path) {
                    Ok(p) => p,
                    Err(err) => {
                        eprintln!(
                            "error: failed to parse --lam {}: {err:#}",
                            lam_path.display()
                        );
                        return ExitCode::FAILURE;
                    }
                };
                for p in &progs {
                    policy.register_program(p);
                }
            }
            if no_pdl {
                policy.check_pdl = false;
            }
            if require_pdl_wait {
                policy.require_pdl_wait = true;
            }
            policy.read_only_params.extend(extra_ro);

            let verify_lowered = sub_m.get_flag("verify_lowered");
            if verify_lowered {
                load_stdlib(stdlib_dir.as_deref()).and_then(|stdlib| {
                    run_audit_lowered(&stdlib, spec.as_deref(), kernel.as_deref(), json)
                })
            } else {
                let spec = spec.expect("spec argument is required unless --verify-lowered");
                load_stdlib(stdlib_dir.as_deref()).and_then(|stdlib| {
                    run_audit(
                        &stdlib,
                        &spec,
                        &target,
                        kernel.as_deref(),
                        &includes,
                        &policy,
                        audit_config.as_ref(),
                        no_cache,
                        jobs,
                        verbose,
                        json,
                    )
                })
            }
        }
        "jit" => {
            let stdlib_dir = sub_m.remove_one::<PathBuf>("stdlib");
            let spec = sub_m
                .remove_one::<String>("spec")
                .expect("spec is required");
            let arch = sub_m
                .remove_one::<TargetArch>("arch")
                .unwrap_or(TargetArch::CudaSm120a);
            let out_dir = sub_m
                .remove_one::<PathBuf>("out_dir")
                .expect("--out-dir is required");
            let kernel = sub_m.remove_one::<String>("kernel");
            let target_preset = sub_m.remove_one::<String>("target");
            let recipe_files: Vec<PathBuf> = sub_m
                .remove_many::<PathBuf>("recipe")
                .map_or_else(Vec::new, Iterator::collect);
            let adapt = sub_m.get_flag("adapt");
            let do_audit = sub_m.get_flag("audit");
            let config_path = sub_m.remove_one::<PathBuf>("config");
            let max_regs = sub_m.remove_one::<u32>("max_regs");
            let includes: Vec<PathBuf> = sub_m
                .remove_many::<PathBuf>("include")
                .map_or_else(Vec::new, Iterator::collect);
            let cache_dir = sub_m.remove_one::<PathBuf>("cache_dir");
            let emit_ptx = sub_m.get_flag("emit_ptx");
            let emit_cu = sub_m.get_flag("emit_cu");
            let verbose = sub_m.get_flag("verbose");
            let json = sub_m.get_flag("json");
            let audit_config = match config_path.as_deref() {
                Some(p) => match laminar_runtime::AuditConfig::load(p) {
                    Ok(cfg) => Some(cfg),
                    Err(err) => {
                        eprintln!("error: {err:#}");
                        return ExitCode::FAILURE;
                    }
                },
                None => None,
            };

            load_stdlib(stdlib_dir.as_deref()).and_then(|stdlib| {
                run_jit(
                    &stdlib,
                    &spec,
                    arch,
                    &out_dir,
                    kernel.as_deref(),
                    target_preset.as_deref(),
                    &recipe_files,
                    adapt,
                    do_audit,
                    audit_config.as_ref(),
                    max_regs,
                    &includes,
                    cache_dir.as_deref(),
                    emit_ptx,
                    emit_cu,
                    verbose,
                    json,
                )
            })
        }
        "co-opt" => {
            let model = sub_m
                .remove_one::<String>("model")
                .expect("model preset or config.json path is required");
            let target = sub_m
                .remove_one::<TargetSpec>("target")
                .unwrap_or_else(|| TargetSpec::from_preset("rtx5090").expect("rtx5090 preset"));
            let batch = sub_m.remove_one::<usize>("batch").unwrap_or(1);
            let context = sub_m
                .remove_one::<usize>("context")
                .unwrap_or(graph::DEFAULT_COOPT_CONTEXT_LEN);
            let seq_len = sub_m.remove_one::<usize>("seq_len").unwrap_or(1);
            let json = sub_m.get_flag("json");
            run_coopt(&model, &target, batch, seq_len, context, json)
        }
        "compile-model" => {
            let model = sub_m
                .remove_one::<String>("model")
                .expect("model preset or config.json path is required");
            let target = sub_m
                .remove_one::<TargetSpec>("target")
                .unwrap_or_else(|| TargetSpec::from_preset("rtx5090").expect("rtx5090 preset"));
            let opts = graph::CompileModelOptions {
                batch: sub_m.remove_one::<usize>("batch").unwrap_or(1),
                seq_len: sub_m.remove_one::<usize>("seq_len").unwrap_or(1),
                context_len: sub_m
                    .remove_one::<usize>("context")
                    .unwrap_or(graph::DEFAULT_COOPT_CONTEXT_LEN),
                arena_align: graph::DEFAULT_BUFFER_ALIGN,
                auto_tune_schedules: !sub_m.get_flag("no_auto_tune"),
            };
            let out_dir = sub_m.remove_one::<PathBuf>("out_dir");
            let emit_rust = sub_m.remove_one::<PathBuf>("emit_rust");
            let struct_name = sub_m
                .remove_one::<String>("struct_name")
                .unwrap_or_else(|| "LaminarModel".to_owned());
            let json = sub_m.get_flag("json");
            run_compile_model(
                &model,
                &target,
                opts,
                out_dir.as_deref(),
                emit_rust.as_deref(),
                &struct_name,
                json,
            )
        }
        "doctor" => {
            let json = sub_m.get_flag("json");
            run_doctor(json)
        }
        "compile-graph" => {
            let graph_path = sub_m
                .remove_one::<PathBuf>("graph_json")
                .expect("graph_json is required");
            let target = sub_m
                .remove_one::<TargetSpec>("target")
                .unwrap_or_else(TargetSpec::detect_local);
            let batch = sub_m.remove_one::<usize>("batch").unwrap_or(1);
            let seq_len = sub_m.remove_one::<usize>("seq_len").unwrap_or(1);
            let out_dir = sub_m.remove_one::<PathBuf>("out_dir");
            let struct_name = sub_m
                .remove_one::<String>("struct_name")
                .unwrap_or_else(|| "LaminarModel".to_owned());
            let train_loss = sub_m.remove_one::<u32>("train_loss");
            let optimizer = sub_m
                .remove_one::<String>("optimizer")
                .unwrap_or_else(|| "adamw".to_owned());
            let lr = sub_m.remove_one::<f32>("lr").unwrap_or(1e-4);
            let weight_decay = sub_m.remove_one::<f32>("weight_decay").unwrap_or(0.01);
            let grad_clip = sub_m.remove_one::<f32>("grad_clip");
            let checkpointing = sub_m
                .remove_one::<String>("checkpointing")
                .unwrap_or_else(|| "none".to_owned());
            let offload = sub_m
                .remove_one::<String>("offload")
                .unwrap_or_else(|| "device-only".to_owned());
            let spans_path = sub_m.remove_one::<PathBuf>("checkpoint_spans");
            let json = sub_m.get_flag("json");
            run_compile_graph(
                &graph_path,
                &target,
                batch,
                seq_len,
                out_dir.as_deref(),
                &struct_name,
                train_loss,
                &optimizer,
                lr,
                weight_decay,
                grad_clip,
                &checkpointing,
                &offload,
                spans_path.as_deref(),
                json,
            )
        }
        "eval-graph" => {
            let graph_path = sub_m
                .remove_one::<PathBuf>("graph_json")
                .expect("graph_json is required");
            let inputs_path = sub_m
                .remove_one::<PathBuf>("inputs_json")
                .expect("--inputs is required");
            let check_grad_loss = sub_m.remove_one::<u32>("check_grad_loss");
            let eps = sub_m.remove_one::<f32>("eps").unwrap_or(1e-3);
            run_eval_graph(&graph_path, &inputs_path, check_grad_loss, eps)
        }
        "verify" => {
            let target = sub_m
                .remove_one::<String>("target")
                .unwrap_or_else(|| "auto".to_owned());
            let suite = sub_m
                .remove_one::<String>("suite")
                .unwrap_or_else(|| "all".to_owned());
            let kernel_list: Vec<String> = sub_m
                .remove_many::<String>("kernel")
                .map_or_else(Vec::new, Iterator::collect);
            let kernel_filter = (!kernel_list.is_empty()).then(|| kernel_list.join(","));
            let stress = sub_m.get_flag("stress");
            let sanitize = sub_m.get_flag("sanitize");
            let guard_bytes = sub_m.remove_one::<usize>("guard_bytes").unwrap_or(4096);
            let device = sub_m.remove_one::<i32>("device").unwrap_or(0);
            let cuda_arch = sub_m
                .remove_one::<TargetArch>("cuda_arch")
                .unwrap_or(TargetArch::CudaSm120a);
            let json = sub_m.get_flag("json");
            let files: Vec<PathBuf> = sub_m
                .remove_many::<PathBuf>("files")
                .map(Iterator::collect)
                .unwrap_or_default();
            run_verify(
                &target,
                &suite,
                kernel_filter,
                stress,
                sanitize,
                guard_bytes,
                device,
                cuda_arch,
                json,
                files,
            )
        }
        "prove" => {
            let backend = sub_m
                .remove_one::<String>("backend")
                .unwrap_or_else(|| "auto".to_owned());
            let suite = sub_m
                .remove_one::<String>("suite")
                .unwrap_or_else(|| "all".to_owned());
            let kernel_list: Vec<String> = sub_m
                .remove_many::<String>("kernel")
                .map_or_else(Vec::new, Iterator::collect);
            let kernel_filter = (!kernel_list.is_empty()).then(|| kernel_list.join(","));
            let record_ledger = sub_m.remove_one::<PathBuf>("record_ledger");
            let compare_ledger = sub_m.remove_one::<PathBuf>("compare_ledger");
            let max_regression_pct = sub_m.remove_one::<f64>("max_regression_pct").unwrap_or(5.0);
            let warmup = sub_m.remove_one::<usize>("warmup").unwrap_or(3);
            let iters = sub_m.remove_one::<usize>("iters").unwrap_or(10);
            let adversarial_pdl = sub_m.get_flag("adversarial_pdl");
            let json = sub_m.get_flag("json");
            run_prove(
                &backend,
                &suite,
                kernel_filter,
                record_ledger.as_deref(),
                compare_ledger.as_deref(),
                max_regression_pct,
                warmup,
                iters,
                adversarial_pdl,
                json,
            )
        }
        "bench-metal" => {
            let kernel = sub_m
                .remove_one::<String>("kernel")
                .expect("--kernel is required");
            let shape = sub_m
                .remove_one::<String>("shape")
                .expect("--shape is required");
            let dtype = sub_m
                .remove_one::<String>("dtype")
                .unwrap_or_else(|| "bf16".to_owned());
            let grid = sub_m.remove_one::<String>("grid");
            let tg = sub_m.remove_one::<String>("tg");
            let file = sub_m.remove_one::<PathBuf>("file");
            let slc_cold = sub_m.get_flag("slc_cold");
            let warmup = sub_m.remove_one::<u32>("warmup").unwrap_or(5);
            let iters = sub_m.remove_one::<u32>("iters").unwrap_or(20);
            let verify_fp64 = sub_m.get_flag("verify_fp64");
            let json = sub_m.get_flag("json");
            run_bench_metal(
                kernel,
                &shape,
                &dtype,
                grid.as_deref(),
                tg.as_deref(),
                file,
                slc_cold,
                warmup,
                iters,
                verify_fp64,
                json,
            )
        }
        "symbols" => {
            let pattern = sub_m.remove_one::<String>("pattern");
            let paths: Vec<PathBuf> = sub_m
                .remove_many::<PathBuf>("paths")
                .map(Iterator::collect)
                .unwrap_or_default();
            let templates = sub_m.get_flag("templates");
            let json = sub_m.get_flag("json");
            if let Some(entry) = sub_m.get_one::<String>("host-entry") {
                host_tools::symbols(pattern.as_deref(), &paths, entry, json)
            } else if let Some(path) = sub_m.get_one::<PathBuf>("lexer-bytecode") {
                // The indexer accepts directories and an embedded stdlib as well as files.
                commands::host::with_frontend(&sub_m, path, &[] as &[PathBuf], |frontend| {
                    run_symbols(pattern.as_deref(), &paths, templates, json, Some(frontend))
                })
            } else {
                run_symbols(pattern.as_deref(), &paths, templates, json, None)
            }
        }
        "expand" => {
            let file = sub_m
                .remove_one::<PathBuf>("file")
                .expect("FILE is required");
            let kernel = sub_m.remove_one::<String>("kernel");
            let out = sub_m.remove_one::<PathBuf>("out");
            if let Some(entry) = sub_m.get_one::<String>("host-entry") {
                host_tools::expand(&file, kernel.as_deref(), out.as_deref(), entry)
            } else if let Some(path) = sub_m.get_one::<PathBuf>("lexer-bytecode") {
                commands::host::with_frontend(&sub_m, path, &[&file], |frontend| {
                    run_expand(&file, kernel.as_deref(), out.as_deref(), Some(frontend))
                })
            } else {
                run_expand(&file, kernel.as_deref(), out.as_deref(), None)
            }
        }
        "lsp" => run_lsp(),
        other => unreachable!("clap accepted unknown subcommand {other}"),
    };

    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("error: {error:#}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use std::fs;

    use super::*;
    use crate::commands::{load_program, run_check};
    use laminar_core::dsl::{KernelStdlib, LaminarManifest};

    #[test]
    fn parses_all_laminar_subcommands() {
        let m = command()
            .try_get_matches_from([
                "laminar",
                "emit",
                "stdlib_q4_g64_affine_gemv",
                "--arch",
                "cuda-sm89",
                "--adapt",
                "--json",
            ])
            .expect("emit should parse");
        let (sub, sub_m) = m.subcommand().expect("emit");
        assert_eq!(sub, "emit");
        assert_eq!(
            sub_m.get_one::<TargetArch>("arch"),
            Some(&TargetArch::CudaSm89)
        );
        assert!(sub_m.get_flag("adapt"));
        assert!(sub_m.get_flag("json"));

        let cm = command()
            .try_get_matches_from(["laminar", "check", "/tmp/kernel.lam", "--arch", "metal"])
            .expect("check should parse");
        let (csub, csub_m) = cm.subcommand().expect("check");
        assert_eq!(csub, "check");
        assert_eq!(
            csub_m.get_one::<TargetArch>("arch"),
            Some(&TargetArch::Metal)
        );

        let fm = command()
            .try_get_matches_from(["laminar", "fmt", "--check", "stdlib/core/norm.lam"])
            .expect("fmt should parse");
        let (fsub, fsub_m) = fm.subcommand().expect("fmt");
        assert_eq!(fsub, "fmt");
        assert!(fsub_m.get_flag("check"));
        assert!(!fsub_m.get_flag("write"));

        let em = command()
            .try_get_matches_from(["laminar", "export-stdlib", "--out-dir", "/tmp/dsl_stdlib"])
            .expect("export-stdlib should parse");
        let (esub, esub_m) = em.subcommand().expect("export-stdlib");
        assert_eq!(esub, "export-stdlib");
        assert_eq!(
            esub_m.get_one::<PathBuf>("out_dir"),
            Some(&PathBuf::from("/tmp/dsl_stdlib"))
        );

        let gm = command()
            .try_get_matches_from([
                "laminar",
                "graph",
                "/tmp/config.json",
                "--backend",
                "metal",
                "--batch",
                "4",
                "--seq-len",
                "2",
                "--kv-len",
                "8192",
                "--offload-experts",
                "8",
            ])
            .expect("graph should parse");
        let (gsub, gsub_m) = gm.subcommand().expect("graph");
        assert_eq!(gsub, "graph");
        assert_eq!(
            gsub_m.get_one::<graph::BackendProfile>("backend"),
            Some(&graph::BackendProfile::Metal)
        );
        assert_eq!(gsub_m.get_one::<usize>("batch"), Some(&4));
        assert_eq!(gsub_m.get_one::<usize>("seq_len"), Some(&2));
        assert_eq!(gsub_m.get_one::<usize>("kv_len"), Some(&8192));
        assert_eq!(gsub_m.get_one::<usize>("offload_experts"), Some(&8));

        let vm = command()
            .try_get_matches_from([
                "laminar",
                "verify",
                "--target",
                "metal3",
                "--suite",
                "attn",
                "--stress",
                "--json",
                "stdlib/core/mod.lam",
            ])
            .expect("verify should parse");
        let (vsub, vsub_m) = vm.subcommand().expect("verify");
        assert_eq!(vsub, "verify");
        assert_eq!(
            vsub_m.get_one::<String>("target").map(String::as_str),
            Some("metal3")
        );
        assert_eq!(
            vsub_m.get_one::<String>("suite").map(String::as_str),
            Some("attn")
        );
        assert!(vsub_m.get_flag("stress"));
        assert!(vsub_m.get_flag("json"));
    }

    #[test]
    fn parses_verify_rocm_and_prove_subcommands() {
        let rocm_verify = command()
            .try_get_matches_from([
                "laminar",
                "verify",
                "--backend",
                "rocm",
                "--kernel",
                "laminar_rmsnorm_bf16",
            ])
            .expect("verify --backend rocm should parse");
        let (sub_name, sub_matches) = rocm_verify.subcommand().expect("verify");
        assert_eq!(sub_name, "verify");
        assert_eq!(
            sub_matches.get_one::<String>("target").map(String::as_str),
            Some("rocm")
        );

        let prove_cmd = command()
            .try_get_matches_from([
                "laminar",
                "prove",
                "--backend",
                "rocm",
                "--kernel",
                "laminar_rmsnorm_bf16",
                "--record-ledger",
                "/tmp/out_ledger.json",
                "--compare-ledger",
                "/tmp/base_ledger.json",
                "--max-regression-pct",
                "3.5",
                "--warmup",
                "4",
                "--iters",
                "12",
                "--adversarial-pdl",
                "--json",
            ])
            .expect("prove should parse");
        let (prove_name, prove_matches) = prove_cmd.subcommand().expect("prove");
        assert_eq!(prove_name, "prove");
        assert_eq!(
            prove_matches
                .get_one::<String>("backend")
                .map(String::as_str),
            Some("rocm")
        );
        assert_eq!(
            prove_matches.get_one::<PathBuf>("record_ledger"),
            Some(&PathBuf::from("/tmp/out_ledger.json"))
        );
        assert_eq!(
            prove_matches.get_one::<PathBuf>("compare_ledger"),
            Some(&PathBuf::from("/tmp/base_ledger.json"))
        );
        assert_eq!(
            prove_matches.get_one::<f64>("max_regression_pct"),
            Some(&3.5)
        );
        assert_eq!(prove_matches.get_one::<usize>("warmup"), Some(&4));
        assert_eq!(prove_matches.get_one::<usize>("iters"), Some(&12));
        assert!(prove_matches.get_flag("adversarial_pdl"));
        assert!(prove_matches.get_flag("json"));
    }

    #[test]
    fn parses_and_runs_targets_and_solve_subcommands() {
        let tm = command()
            .try_get_matches_from(["laminar", "targets", "--json"])
            .expect("targets should parse");
        let (target_cmd, target_args) = tm.subcommand().expect("targets");
        assert_eq!(target_cmd, "targets");
        assert!(target_args.get_flag("json"));

        let sm = command()
            .try_get_matches_from([
                "laminar",
                "solve",
                "qwen4-35b-a3b",
                "--target",
                "rtx4090",
                "--vram-gib",
                "16",
                "--host-ram-gib",
                "31",
                "--batch",
                "2",
                "--context",
                "8192",
                "--top",
                "5",
                "--dual-bus",
                "--json",
            ])
            .expect("solve should parse");
        let (solve_cmd, solve_args) = sm.subcommand().expect("solve");
        assert_eq!(solve_cmd, "solve");
        assert_eq!(
            solve_args.get_one::<String>("model").map(String::as_str),
            Some("qwen4-35b-a3b")
        );
        assert_eq!(
            solve_args
                .get_one::<TargetSpec>("target")
                .map(|t| t.id.as_str()),
            Some("rtx4090")
        );
        assert_eq!(solve_args.get_one::<f64>("vram_gib"), Some(&16.0));
        assert_eq!(solve_args.get_one::<usize>("batch"), Some(&2));
        assert_eq!(solve_args.get_one::<usize>("context"), Some(&8192));
        assert_eq!(solve_args.get_one::<usize>("top"), Some(&5));
        assert!(solve_args.get_flag("dual_bus"));
        assert!(solve_args.get_flag("json"));

        run_targets(false).expect("run_targets table");
        run_solve(
            "qwen4-35b-a3b",
            SolveCliOptions {
                target: TargetSpec::from_preset("rtx5090").expect("rtx5090"),
                vram_budget_gib: Some(16.0),
                batch: 1,
                context_len: 4096,
                top: 4,
                allow_dual_bus: true,
                allow_mtp: false,
                safety_margin_gib: graph::DEFAULT_SAFETY_MARGIN_GIB,
                weights_format: None,
                experts_format: None,
                lm_head_format: None,
                json: false,
            },
        )
        .expect("run_solve succeeds");
    }

    #[test]
    fn check_fmt_emit_export_stdlib_and_graph_roundtrip_on_disk() {
        let dir = tempfile::tempdir().expect("tempdir");
        let stdlib = KernelStdlib::with_builtins();
        assert_eq!(stdlib.len(), 5);

        let export_dir = dir.path().join("exported");
        run_export_stdlib(&stdlib, &export_dir).expect("export stdlib");
        let mut reloaded = KernelStdlib::new();
        let loaded_count = reloaded.load_dir(&export_dir).expect("reload exported dir");
        assert_eq!(loaded_count, 5);

        let spec_path = export_dir.join("qwen4_nvfp4_gemv_cluster16_sm120.lam");
        let spec_str = spec_path.to_str().expect("utf8 path").to_owned();
        run_check(&reloaded, std::slice::from_ref(&spec_str), None)
            .expect("structural check succeeds");
        assert!(
            run_check(
                &reloaded,
                std::slice::from_ref(&spec_str),
                Some(TargetArch::CudaSm89)
            )
            .is_err()
        );
        run_check(
            &reloaded,
            std::slice::from_ref(&spec_str),
            Some(TargetArch::CudaSm120a),
        )
        .expect("valid on sm_120a");

        // Verify `fmt --check` passes on exported canonical file, detects messy formatting, and `--write` fixes it.
        run_fmt(std::slice::from_ref(&spec_path), false, true).expect("exported .lam is formatted");
        let messy_path = dir.path().join("messy.lam");
        fs::write(
            &messy_path,
            "kernel messy { contract dense_gemv(m=64, k=64, weight=nvfp4, act=bf16, out=bf16); schedule { threads: 128, tile: (16, 1, 64) } }\n",
        )
        .expect("write messy.lam");
        assert!(run_fmt(std::slice::from_ref(&messy_path), false, true).is_err());
        run_fmt(std::slice::from_ref(&messy_path), true, false).expect("fmt --write");
        run_fmt(std::slice::from_ref(&messy_path), false, true)
            .expect("fmt --check passes after --write");

        // Verify emitting directly from a .lam file works.
        let out_path = dir.path().join("gemv_sm89.cu");
        let program = load_program(&reloaded, spec_path.to_str().expect("utf8 path"), None)
            .expect("load program from file");
        run_emit(
            program,
            TargetArch::CudaSm89,
            None,
            &[],
            Some(&out_path),
            true,
            false,
        )
        .expect("adapted emit from .lam succeeds");
        let emitted = fs::read_to_string(&out_path).expect("read emitted cu");
        assert!(emitted.contains("void qwen4_nvfp4_gemv_cluster16_sm120("));
        assert!(emitted.contains("e2m1x2_to_f16x2_sm89"));

        // Verify `laminar graph` accepts a direct config.json file path.
        let cfg_path = dir.path().join("config.json");
        fs::write(
            &cfg_path,
            r#"{
                "model_type": "llama",
                "hidden_size": 512,
                "num_hidden_layers": 2,
                "vocab_size": 4096,
                "num_attention_heads": 8,
                "num_key_value_heads": 4,
                "intermediate_size": 1024
            }"#,
        )
        .expect("write config.json");
        run_graph(
            &cfg_path,
            GraphPlanOptions {
                backend: graph::BackendProfile::Metal,
                batch: 1,
                seq_len: 1,
                kv_len: 2048,
                offload_experts: 0,
                json: false,
            },
        )
        .expect("run_graph succeeds on config.json");
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "End-to-end CLI parse and on-disk execution test for inspect and manifest subcommands."
    )]
    fn parses_and_runs_inspect_and_manifest_subcommands() {
        let im = command()
            .try_get_matches_from([
                "laminar",
                "inspect",
                "stdlib/core/norm.lam",
                "--kernel",
                "laminar_rmsnorm_bf16",
                "--target",
                "rtx4090",
                "--tune-json",
            ])
            .expect("inspect should parse");
        let (isub, im_args) = im.subcommand().expect("inspect");
        assert_eq!(isub, "inspect");
        assert!(im_args.get_flag("tune_json"));
        assert_eq!(
            im_args
                .get_one::<TargetSpec>("target")
                .map(|t| t.id.as_str()),
            Some("rtx4090")
        );

        let mm = command()
            .try_get_matches_from([
                "laminar",
                "manifest",
                "stdlib/core/norm.lam",
                "--targets",
                "rtx5090,rtx4090,metal-m5-max",
                "--vram-tier",
                "32gb",
                "--out",
                "/tmp/m.json",
                "--emit-rust",
                "/tmp/dispatch.rs",
                "--struct",
                "Siphon",
            ])
            .expect("manifest should parse");
        let (msub, mm_args) = mm.subcommand().expect("manifest");
        assert_eq!(msub, "manifest");
        let targets: Vec<&String> = mm_args
            .get_many::<String>("targets")
            .expect("targets")
            .collect();
        assert_eq!(targets, vec!["rtx5090", "rtx4090", "metal-m5-max"]);

        let dir = tempfile::tempdir().expect("tempdir");
        let lam_path = dir.path().join("tunable.lam");
        fs::write(
            &lam_path,
            r"
kernel demo_tunable {
    contract dense_gemv(
        m = 2048,
        k = 2048,
        weight = nvfp4,
        act = bf16,
        out = bf16,
    );
    schedule {
        threads: 128,
        rows_per_warp: 4,
        tile: (16, 1, 256),
        split_k: 1,
        vec_bytes: 16,
        unroll: 4,
        load: evict_first_l2,
        stages: 2,
        preload: 2,
        reduce: warp,
        mma: none,
    }
    tune {
        min_blocks in [2, 4, 6];
        split_k in [1, 2, 4];
        use_pdl in [false, true];
        where (!use_pdl || target.pdl_overlap) && split_k * 16384 <= target.max_smem;
    }
}
",
        )
        .expect("write tunable.lam");

        let stdlib = KernelStdlib::with_builtins();
        let t5090 = TargetSpec::from_preset("rtx5090").expect("rtx5090");
        run_inspect(
            &stdlib,
            lam_path.to_str().expect("utf8"),
            None,
            Some(&t5090),
            true,
            100,
        )
        .expect("run_inspect succeeds");

        let manifest_path = dir.path().join("manifest.json");
        let rust_path = dir.path().join("dispatch.rs");
        run_manifest(
            std::slice::from_ref(&lam_path),
            &[
                "rtx5090".to_owned(),
                "rtx4090".to_owned(),
                "metal-m5-max".to_owned(),
            ],
            None,
            &manifest_path,
            Some(&rust_path),
            "Demo",
            &[],
            &[],
        )
        .expect("run_manifest succeeds");

        let parsed_manifest = LaminarManifest::from_json_str(
            &fs::read_to_string(&manifest_path).expect("read manifest"),
        )
        .expect("parse manifest");
        assert_eq!(parsed_manifest.entries.len(), 3);
        let emitted_rs = fs::read_to_string(&rust_path).expect("read dispatch.rs");
        assert!(emitted_rs.contains("pub struct DemoDispatch;"));
        assert!(emitted_rs.contains("pub fn resolve_artifact("));
    }

    #[test]
    fn parses_and_runs_auto_schedule_and_coopt_subcommands() {
        let am = command()
            .try_get_matches_from([
                "laminar",
                "auto-schedule",
                "stdlib/core/attention.lam",
                "--target",
                "rtx5090",
                "--kernel",
                "laminar_gqa_attn_bf16",
                "--top",
                "3",
                "--json",
            ])
            .expect("auto-schedule should parse");
        let (asub, am_args) = am.subcommand().expect("auto-schedule");
        assert_eq!(asub, "auto-schedule");
        assert_eq!(
            am_args
                .get_one::<TargetSpec>("target")
                .map(|t| t.id.as_str()),
            Some("rtx5090")
        );
        assert_eq!(am_args.get_one::<usize>("top"), Some(&3));
        assert!(am_args.get_flag("json"));

        let cm = command()
            .try_get_matches_from([
                "laminar",
                "co-opt",
                "qwen4-35b-a3b",
                "--target",
                "metal-m5-max",
                "--batch",
                "2",
                "--context",
                "8192",
                "--json",
            ])
            .expect("co-opt should parse");
        let (csub, cm_args) = cm.subcommand().expect("co-opt");
        assert_eq!(csub, "co-opt");
        assert_eq!(
            cm_args
                .get_one::<TargetSpec>("target")
                .map(|t| t.id.as_str()),
            Some("metal-m5-max")
        );
        assert_eq!(cm_args.get_one::<usize>("batch"), Some(&2));
        assert_eq!(cm_args.get_one::<usize>("context"), Some(&8192));
        assert!(cm_args.get_flag("json"));

        let m5 = TargetSpec::from_preset("metal-m5-max").expect("metal-m5-max");
        run_coopt("qwen4-35b-a3b", &m5, 1, 1, 4096, false).expect("run_coopt qwen4");
        run_coopt("qwen3-4b", &m5, 1, 1, 4096, true).expect("run_coopt qwen3-4b json");

        let stdlib = KernelStdlib::with_builtins();
        let rtx5090 = TargetSpec::from_preset("rtx5090").expect("rtx5090");
        run_auto_schedule(
            &stdlib,
            "qwen4_nvfp4_gemv_cluster16_sm120",
            &rtx5090,
            None,
            3,
            false,
        )
        .expect("run_auto_schedule stdlib kernel");
    }

    #[test]
    fn parses_and_runs_compile_model_subcommand() {
        let dir = tempfile::tempdir().expect("tempdir");
        let out_dir = dir.path().join("bundle");
        let parsed = command()
            .try_get_matches_from([
                "laminar",
                "compile-model",
                "qwen3-4b",
                "--target",
                "metal-m5-max",
                "--out-dir",
                out_dir.to_str().expect("utf8 path"),
                "--struct",
                "Qwen3",
            ])
            .expect("compile-model should parse");
        let (sub, args) = parsed.subcommand().expect("compile-model");
        assert_eq!(sub, "compile-model");
        assert_eq!(
            args.get_one::<TargetSpec>("target").map(|t| t.id.as_str()),
            Some("metal-m5-max")
        );

        let m5 = TargetSpec::from_preset("metal-m5-max").expect("metal-m5-max");
        run_compile_model(
            "qwen3-4b",
            &m5,
            graph::CompileModelOptions::default(),
            Some(&out_dir),
            None,
            "Qwen3",
            false,
        )
        .expect("run_compile_model qwen3-4b");

        assert!(out_dir.join("manifest.json").is_file());
        assert!(out_dir.join("model_plan.json").is_file());
        assert!(out_dir.join("weight_layout.json").is_file());
        assert!(out_dir.join("model_dispatch.rs").is_file());
        let dispatch_rs = fs::read_to_string(out_dir.join("model_dispatch.rs")).expect("read rs");
        assert!(dispatch_rs.contains("pub struct Qwen3Dispatch;"));
        assert!(dispatch_rs.contains("pub struct Qwen3Plan;"));
    }

    #[test]
    fn parses_autotune_and_runs_audit_with_json_config() {
        let m = command()
            .try_get_matches_from([
                "laminar",
                "autotune",
                "laminar_rmsnorm_bf16",
                "--target",
                "rtx4090",
                "--top-k",
                "4",
                "--no-verify-parity",
                "--verify-non-finite",
                "--compile-only",
            ])
            .expect("autotune should parse");
        let (sub, args) = m.subcommand().expect("autotune");
        assert_eq!(sub, "autotune");
        assert_eq!(args.get_one::<usize>("top_k"), Some(&4));
        assert!(args.get_flag("no_verify_parity"));
        assert!(args.get_flag("verify_non_finite"));
        assert!(args.get_flag("compile_only"));

        let dir = tempfile::tempdir().expect("tempdir");
        let ptx_path = dir.path().join("custom_ro.ptx");
        let cfg_path = dir.path().join("audit.json");
        let ptx_src = r"
.visible .entry my_pdl_kernel(
    .param .u64 custom_weights,
    .param .u64 x
)
{
    ld.param.u64 %rd1, [custom_weights];
    ld.global.u32 %r1, [%rd1];
    griddepcontrol.wait;
    ld.param.u64 %rd2, [x];
    ld.global.u32 %r2, [%rd2];
    ret;
}
";
        let cfg_json = r#"{
            "per_file_read_only": {
                "custom_ro.ptx": ["custom_weights"]
            }
        }"#;
        fs::write(&ptx_path, ptx_src).expect("write ptx");
        fs::write(&cfg_path, cfg_json).expect("write config");

        let am = command()
            .try_get_matches_from([
                "laminar",
                "audit",
                ptx_path.to_str().expect("utf8 ptx"),
                "--config",
                cfg_path.to_str().expect("utf8 cfg"),
                "--kernel",
                "my_pdl_kernel",
                "--json",
            ])
            .expect("audit --config should parse");
        let (asub, aargs) = am.subcommand().expect("audit");
        assert_eq!(asub, "audit");
        assert_eq!(aargs.get_one::<PathBuf>("config"), Some(&cfg_path));

        let stdlib = KernelStdlib::with_builtins();
        let target = TargetSpec::from_preset("rtx5090").expect("rtx5090");
        let base_policy = laminar_runtime::AuditPolicy::default();
        let cfg = laminar_runtime::AuditConfig::load(&cfg_path).expect("load config");

        // Without config, `custom_weights` is not recognized as read-only -> pre-wait load fails.
        assert!(
            run_audit(
                &stdlib,
                ptx_path.to_str().expect("utf8"),
                &target,
                Some("my_pdl_kernel"),
                &[],
                &base_policy,
                None,
                true,
                None,
                false,
                true,
            )
            .is_err()
        );

        // With config supplying per-file `custom_weights`, audit passes cleanly.
        run_audit(
            &stdlib,
            ptx_path.to_str().expect("utf8"),
            &target,
            Some("my_pdl_kernel"),
            &[],
            &base_policy,
            Some(&cfg),
            true,
            None,
            false,
            true,
        )
        .expect("audit with --config must pass");
    }

    #[test]
    fn parses_jit_command_and_resolves_embedded_suite_kernels() {
        let dir = tempfile::tempdir().expect("tempdir");
        let m = command()
            .try_get_matches_from([
                "laminar",
                "jit",
                "laminar_rmsnorm_bf16",
                "--arch",
                "cuda-sm120a",
                "--out-dir",
                dir.path().to_str().expect("utf8"),
                "--audit",
                "--emit-ptx",
                "--json",
            ])
            .expect("laminar jit should parse");
        let (sub, args) = m.subcommand().expect("jit");
        assert_eq!(sub, "jit");
        assert_eq!(
            args.get_one::<String>("spec").map(String::as_str),
            Some("laminar_rmsnorm_bf16")
        );
        assert_eq!(
            args.get_one::<TargetArch>("arch"),
            Some(&TargetArch::CudaSm120a)
        );
        assert!(args.get_flag("audit"));
        assert!(args.get_flag("emit_ptx"));
        assert!(args.get_flag("json"));

        let stdlib = KernelStdlib::with_builtins();
        let prog = load_program(&stdlib, "laminar_rmsnorm_bf16", None)
            .expect("embedded core suite kernel must resolve without --stdlib");
        assert_eq!(prog.name, "laminar_rmsnorm_bf16");

        // Unsupported arch (e.g. CPU) must be rejected cleanly before compilation.
        let err = run_jit(
            &stdlib,
            "laminar_rmsnorm_bf16",
            TargetArch::CpuNeon,
            dir.path(),
            None,
            None,
            &[],
            false,
            false,
            None,
            None,
            &[],
            None,
            false,
            false,
            false,
            false,
        )
        .expect_err("non-CUDA/non-Metal arch must fail in laminar jit");
        assert!(err.to_string().contains("requires a CUDA or Metal target"));

        // Metal arch must emit (and live-compile on macOS) a drop-in `.metal` override.
        run_jit(
            &stdlib,
            "laminar_rmsnorm_bf16",
            TargetArch::Metal,
            dir.path(),
            None,
            None,
            &[],
            false,
            false,
            None,
            None,
            &[],
            None,
            false,
            false,
            false,
            false,
        )
        .expect("Metal jit should succeed for canonical stdlib/core kernel");
        assert!(dir.path().join("laminar_rmsnorm_bf16.metal").is_file());
    }

    #[test]
    fn check_and_fmt_resolve_cross_file_and_sibling_preludes() {
        let dir = tempfile::tempdir().expect("tempdir");
        let common_path = dir.path().join("demo_common.lam");
        let ops_path = dir.path().join("demo_ops.lam");

        fs::write(
            &common_path,
            r##"prelude cuda demo_common {
    r#"namespace demo_cu { __device__ __forceinline__ float id(float v) { return v; } }"#;
}

prelude metal demo_common {
    r#"namespace demo_mtl { inline float id(float v) { return v; } }"#;
}

kernel demo_base(
    act x: f32,
    out y: f32,
) {
    uses demo_common;

    schedule {
        threads: 64,
        tile: (1, 1, 64),
    }

    intrinsic cuda(min_sm = 80, pdl = off) {
        body r#"    y[threadIdx.x] = demo_cu::id(x[threadIdx.x]);"#;
    }

    intrinsic metal {
        body r#"    y[tid] = demo_mtl::id(x[tid]);"#;
    }
}
"##,
        )
        .expect("write common");

        fs::write(
            &ops_path,
            r##"kernel demo_user(
    act x: f32,
    out y: f32,
) {
    uses demo_common;

    schedule {
        threads: 64,
        tile: (1, 1, 64),
    }

    intrinsic cuda(min_sm = 80, pdl = off) {
        body r#"    y[threadIdx.x] = demo_cu::id(x[threadIdx.x]);"#;
    }

    intrinsic metal {
        body r#"    y[tid] = demo_mtl::id(x[tid]);"#;
    }
}
"##,
        )
        .expect("write ops");

        let stdlib = KernelStdlib::with_builtins();
        // Multi-file check
        run_check(
            &stdlib,
            &[
                common_path.display().to_string(),
                ops_path.display().to_string(),
            ],
            None,
        )
        .expect("multi-file check must pass");

        // Single-file check with sibling *_common.lam auto-discovery
        run_check(&stdlib, &[ops_path.display().to_string()], None)
            .expect("single-file check must resolve sibling prelude");

        // Single-file fmt --write and --check without passing common file
        run_fmt(std::slice::from_ref(&ops_path), true, false)
            .expect("fmt --write on split file must pass");
        let formatted_ops = fs::read_to_string(&ops_path).expect("read formatted ops");
        assert!(formatted_ops.contains("uses demo_common;"));
        assert!(!formatted_ops.contains("prelude "));
        run_fmt(std::slice::from_ref(&ops_path), false, true)
            .expect("fmt --check on split file must pass");
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "End-to-end CLI integration test covering check, fmt, 8-backend emit, and FP64 eval on .lam block { ... }."
    )]
    fn block_kernel_lam_file_passes_check_fmt_multi_backend_emit_and_fp64_eval() {
        use laminar_core::dsl::{EvalPrecision, EvalScalar, KernelBody, TargetArch};

        let dir = tempfile::tempdir().expect("tempdir");
        let lam_path = dir.path().join("block_dot4_gemv.lam");
        let src = r#"#[doc("Direct .lam block kernel: packed int8 dot4_i8 GEMV with warp reduction")]
kernel cli_block_dot4_gemv(
    weight w_q: u32,
    act x_q: u32,
    weight w_scale: f32,
    out y: f32,
    param rows: u32,
    param k_words: u32,
) {
    block {
        let row: u32 = bid_x();
        let lane: u32 = lane_id();

        if_uniform (row >= rows) { return; }

        let mut acc: i32 = 0i;
        lane_for k in lane..k_words step 32u {
            let a_u32: u32 = w_q[row * k_words + k];
            let b_u32: u32 = x_q[k];
            acc = dot4_i8(a_u32, b_u32, acc);
        }
        let ws: f32 = warp_reduce_sum(f32(acc));
        lane_if (lane == 0u) {
            y[row] = ws * w_scale[row];
        }
    }
    schedule {
        threads: 32,
        min_blocks: 4,
    }
}
"#;
        fs::write(&lam_path, src).expect("write block_dot4_gemv.lam");

        // 1. `laminar check` (full structural + 4-pass BlockIr verification)
        let stdlib = KernelStdlib::with_builtins();
        run_check(&stdlib, &[lam_path.display().to_string()], None)
            .expect("laminar check must pass on block kernel");

        // 2. `laminar fmt --write` & `laminar fmt --check` (lossless round-trip)
        run_fmt(std::slice::from_ref(&lam_path), true, false)
            .expect("laminar fmt --write must pass");
        run_fmt(std::slice::from_ref(&lam_path), false, true)
            .expect("laminar fmt --check must pass after write");

        let formatted = fs::read_to_string(&lam_path).expect("read formatted .lam");
        let programs = laminar_core::lang::parse_lam(&formatted).expect("parse formatted .lam");
        assert_eq!(programs.len(), 1);
        let prog = &programs[0];
        assert!(matches!(prog.body, KernelBody::BlockKernel(_)));
        assert_eq!(
            laminar_core::lang::format_lam(prog),
            formatted,
            "format_lam must match formatted file"
        );

        // 3. Emit across all 8 backend families
        for arch in [
            TargetArch::CudaSm120a,
            TargetArch::CudaSm89,
            TargetArch::RocmGfx1201,
            TargetArch::Metal,
            TargetArch::VulkanCoopMat,
            TargetArch::LevelZero,
            TargetArch::WebGpu,
            TargetArch::CpuAvx2,
        ] {
            let emitted = prog
                .adapted_for(arch)
                .emit(arch)
                .unwrap_or_else(|e| panic!("emit({arch:?}) failed for block kernel: {e}"));
            assert!(
                !emitted.source.trim().is_empty(),
                "empty emitted source for {arch:?}"
            );
        }

        // 4. Execute numerically in FP64 via RustCpuRuntime::eval_program
        let rows = 4usize;
        let k_words = 36usize;
        let mut w_i8 = vec![0i8; rows * k_words * 4];
        let mut x_i8 = vec![0i8; k_words * 4];
        for (i, v) in w_i8.iter_mut().enumerate() {
            *v = ((i * 7 + 3) % 15) as i8 - 7;
        }
        for (i, v) in x_i8.iter_mut().enumerate() {
            *v = ((i * 11 + 1) % 13) as i8 - 6;
        }
        let scales: Vec<f32> = (0..rows).map(|r| 0.05 * (r as f32 + 1.0)).collect();

        let pack_u32 = |vals: &[i8]| -> Vec<u8> {
            vals.as_chunks::<4>()
                .0
                .iter()
                .flat_map(|c| {
                    u32::from_le_bytes([
                        c[0].cast_unsigned(),
                        c[1].cast_unsigned(),
                        c[2].cast_unsigned(),
                        c[3].cast_unsigned(),
                    ])
                    .to_le_bytes()
                })
                .collect()
        };

        let mut w_bytes = pack_u32(&w_i8);
        let mut x_bytes = pack_u32(&x_i8);
        let mut scale_bytes: Vec<u8> = scales.iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut y_bytes = vec![0u8; rows * 4];

        laminar_runtime::cpu_rust::RustCpuRuntime::eval_program(
            prog,
            &mut [&mut w_bytes, &mut x_bytes, &mut scale_bytes, &mut y_bytes],
            &[
                EvalScalar::U32(rows as u32),
                EvalScalar::U32(k_words as u32),
            ],
            Some([rows as u32, 1, 1]),
            Some([32, 1, 1]),
            EvalPrecision::F64,
        )
        .expect("RustCpuRuntime FP64 eval_program must pass");

        let got: Vec<f32> = y_bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect();
        for r in 0..rows {
            let mut dot = 0i64;
            for j in 0..(k_words * 4) {
                dot += i64::from(w_i8[r * k_words * 4 + j]) * i64::from(x_i8[j]);
            }
            let expected = (dot as f64) * f64::from(scales[r]);
            assert!(
                (f64::from(got[r]) - expected).abs() < 1e-4,
                "row {r} mismatch: got={} expected={expected}",
                got[r]
            );
        }
    }
}
