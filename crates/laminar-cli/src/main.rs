//! `laminar` CLI binary for listing, checking, formatting, exporting, and lowering `.lam`
//! Tile-Schedule DSL kernels (`list`, `emit`, `check`, `fmt`, `export-stdlib`) and planning
//! fused `ModelGraph` activation arenas (`graph`).

use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
    process::ExitCode,
};

use anyhow::{Context as _, bail, ensure};
use clap::{Arg, ArgAction, Command, ValueHint, value_parser};
use laminar_core::{
    ModelConfig,
    codegen_rust::{HostCodegenTarget, emit_rust_bindings},
    dsl::{KernelBody, KernelProgram, KernelStdlib, TargetArch},
    graph,
    lang::{
        LamModule, format_lam_module, lower_checked_graph_to_ir, parse_lam, parse_lam_module,
        typecheck_module,
    },
};

fn stdlib_arg() -> Arg {
    Arg::new("stdlib")
        .long("stdlib")
        .value_name("DIR")
        .value_hint(ValueHint::DirPath)
        .value_parser(value_parser!(PathBuf))
        .help("Load additional *.lam kernel files from DIR (also honors LAMINAR_STDLIB_PATH)")
}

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
        .subcommands([
            Command::new("list")
                .about("List registered KernelStdlib programs and supported target architectures")
                .arg(stdlib_arg()),
            Command::new("emit")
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
                        .help("Target architecture (cuda-sm89, cuda-sm120a, metal, vulkan, cpu-avx512, cpu-avx2, cpu-neon)")
                        .required(true),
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
                .arg(stdlib_arg()),
            Command::new("check")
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
                .arg(stdlib_arg()),
            Command::new("fmt")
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
                        .conflicts_with("check")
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
                        .help("Target architecture (cuda-sm89, cuda-sm120a, metal, vulkan, cpu-avx512, cpu-avx2, cpu-neon)")
                        .required(true),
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
        ])
}

fn graph_command() -> Command {
    Command::new("graph")
        .about("Lower a Hugging Face model directory or config.json into ModelGraph IR, fuse ops, and plan the activation arena")
        .arg(
            Arg::new("model")
                .value_name("MODEL_DIR_OR_CONFIG")
                .value_hint(ValueHint::AnyPath)
                .value_parser(value_parser!(PathBuf))
                .help("Model checkpoint directory or path to config.json")
                .required(true),
        )
        .arg(
            Arg::new("backend")
                .long("backend")
                .value_name("PROFILE")
                .default_value("cuda-sm120")
                .value_parser(value_parser!(graph::BackendProfile))
                .help("Target backend profile (cuda-sm120, cuda-sm89, metal, cpu, vulkan)"),
        )
        .arg(
            Arg::new("batch")
                .long("batch")
                .value_name("N")
                .default_value("1")
                .value_parser(value_parser!(usize))
                .help("Batch size for activation arena planning"),
        )
        .arg(
            Arg::new("seq_len")
                .long("seq-len")
                .value_name("N")
                .default_value("1")
                .value_parser(value_parser!(usize))
                .help("Sequence length per stream (1 for decode)"),
        )
        .arg(
            Arg::new("kv_len")
                .long("kv-len")
                .value_name("N")
                .default_value("4096")
                .value_parser(value_parser!(usize))
                .help("Per-stream KV cache length in tokens for sizing"),
        )
        .arg(
            Arg::new("offload_experts")
                .long("offload-experts")
                .value_name("N")
                .default_value("0")
                .value_parser(value_parser!(usize))
                .help("Number of MoE layers to offload to CPU SIMD"),
        )
        .arg(
            Arg::new("json")
                .long("json")
                .action(ArgAction::SetTrue)
                .help("Emit the optimized ModelGraph IR as JSON"),
        )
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
        "list" => {
            let stdlib_dir = sub_m.remove_one::<PathBuf>("stdlib");
            load_stdlib(stdlib_dir.as_deref()).map(|stdlib| run_list(&stdlib))
        }
        "emit" => {
            let stdlib_dir = sub_m.remove_one::<PathBuf>("stdlib");
            let spec = sub_m
                .remove_one::<String>("spec")
                .expect("spec argument is required");
            let arch = sub_m
                .remove_one::<TargetArch>("arch")
                .expect("--arch is required");
            let kernel_name = sub_m.remove_one::<String>("kernel");
            let out_path = sub_m.remove_one::<PathBuf>("out");
            let adapt = sub_m.get_flag("adapt");
            let json = sub_m.get_flag("json");
            load_stdlib(stdlib_dir.as_deref()).and_then(|stdlib| {
                run_emit(
                    &stdlib,
                    &spec,
                    arch,
                    kernel_name.as_deref(),
                    out_path.as_deref(),
                    adapt,
                    json,
                )
            })
        }
        "check" => {
            let stdlib_dir = sub_m.remove_one::<PathBuf>("stdlib");
            let specs: Vec<String> = sub_m
                .remove_many::<String>("specs")
                .expect("at least one spec is required")
                .collect();
            let arch = sub_m.remove_one::<TargetArch>("arch");
            load_stdlib(stdlib_dir.as_deref()).and_then(|stdlib| run_check(&stdlib, &specs, arch))
        }
        "fmt" => {
            let files: Vec<PathBuf> = sub_m
                .remove_many::<PathBuf>("files")
                .expect("at least one file is required")
                .collect();
            let write = sub_m.get_flag("write");
            let check = sub_m.get_flag("check");
            run_fmt(&files, write, check)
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
            let arch = sub_m
                .remove_one::<TargetArch>("arch")
                .expect("--arch is required");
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
            host.and_then(|host| {
                run_build(
                    &files,
                    arch,
                    &out_dir,
                    host,
                    &struct_name,
                    adapt,
                    &only,
                    &exclude,
                )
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

fn load_stdlib(extra_dir: Option<&Path>) -> anyhow::Result<KernelStdlib> {
    let mut stdlib = KernelStdlib::with_env_defaults()?;
    if let Some(dir) = extra_dir {
        stdlib.load_dir(dir)?;
    }
    Ok(stdlib)
}

fn run_list(stdlib: &KernelStdlib) {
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

fn parse_lam_file(path: &Path) -> anyhow::Result<Vec<KernelProgram>> {
    let text = fs::read_to_string(path)
        .with_context(|| format!("reading .lam source from {}", path.display()))?;
    parse_lam(&text).map_err(|err| anyhow::anyhow!("{}:{err}", path.display()))
}

fn load_program(
    stdlib: &KernelStdlib,
    spec: &str,
    kernel_name: Option<&str>,
) -> anyhow::Result<KernelProgram> {
    if let Some(prog) = stdlib.get(spec) {
        return Ok(prog.clone());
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
                .find(|p| p.name == target_name)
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

fn run_emit(
    stdlib: &KernelStdlib,
    spec: &str,
    arch: TargetArch,
    kernel_name: Option<&str>,
    out_path: Option<&Path>,
    adapt: bool,
    json: bool,
) -> anyhow::Result<()> {
    let mut program = load_program(stdlib, spec, kernel_name)?;
    if adapt {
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

fn parse_lam_module_file(path: &Path) -> anyhow::Result<LamModule> {
    let text = fs::read_to_string(path)
        .with_context(|| format!("reading .lam source from {}", path.display()))?;
    parse_lam_module(&text).map_err(|err| anyhow::anyhow!("{}:{err}", path.display()))
}

fn run_check(
    stdlib: &KernelStdlib,
    specs: &[String],
    arch: Option<TargetArch>,
) -> anyhow::Result<()> {
    for spec in specs {
        let path = Path::new(spec);
        let module = if path.is_file() {
            let parsed = parse_lam_module_file(path)?;
            ensure!(
                !parsed.kernels.is_empty() || !parsed.graphs.is_empty(),
                "{}: file contains no `kernel` or `graph` definitions",
                path.display()
            );
            parsed
        } else if let Some(prog) = stdlib.get(spec) {
            LamModule {
                kernels: vec![prog.clone()],
                graphs: Vec::new(),
            }
        } else {
            bail!(
                "unknown stdlib kernel or missing .lam file {spec:?}; run `laminar list` to see available programs"
            );
        };

        let checked_graphs = typecheck_module(&module)?;

        for program in &module.kernels {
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
        }

        let profile = match arch {
            Some(TargetArch::CudaSm89) => graph::BackendProfile::CudaSm89,
            Some(TargetArch::Metal) => graph::BackendProfile::Metal,
            Some(TargetArch::VulkanCoopMat) => graph::BackendProfile::Vulkan,
            Some(TargetArch::CpuAvx512 | TargetArch::CpuAvx2 | TargetArch::CpuNeon) => {
                graph::BackendProfile::CpuSimd
            }
            Some(TargetArch::CudaSm120a) | None => graph::BackendProfile::CudaSm120,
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

fn run_fmt(files: &[PathBuf], write: bool, check: bool) -> anyhow::Result<()> {
    let mut unformatted = Vec::new();
    for path in files {
        let original = fs::read_to_string(path)
            .with_context(|| format!("reading .lam source from {}", path.display()))?;
        let module = parse_lam_module(&original)
            .map_err(|err| anyhow::anyhow!("{}:{err}", path.display()))?;
        let formatted = format_lam_module(&module);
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
        bail!(
            "{} file(s) need formatting ({}); run `laminar fmt --write`",
            unformatted.len(),
            unformatted.join(", ")
        );
    }
    Ok(())
}

fn parse_lam_modules(
    files: &[PathBuf],
    only: &[String],
    exclude: &[String],
) -> anyhow::Result<LamModule> {
    let mut merged = LamModule {
        kernels: Vec::new(),
        graphs: Vec::new(),
    };
    for path in files {
        let mut parsed = parse_lam_module_file(path)?;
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

fn run_bindgen(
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
fn run_build(
    files: &[PathBuf],
    arch: TargetArch,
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

    let ext = arch.file_ext();
    let mut functions = BTreeMap::new();
    for k in &module.kernels {
        let prog = if adapt {
            k.adapted_for(arch)
        } else {
            k.clone()
        };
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

    let manifest_arch = match arch {
        TargetArch::CudaSm120a => "sm_120a",
        TargetArch::CudaSm89 => "sm_89",
        _ => arch.as_str(),
    };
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

fn run_export_stdlib(stdlib: &KernelStdlib, out_dir: &Path) -> anyhow::Result<()> {
    let count = stdlib.export_lam_dir(out_dir)?;
    println!(
        "exported {count} KernelStdlib .lam files to {}",
        out_dir.display()
    );
    Ok(())
}

#[derive(Clone, Copy)]
struct GraphPlanOptions {
    backend: graph::BackendProfile,
    batch: usize,
    seq_len: usize,
    kv_len: usize,
    offload_experts: usize,
    json: bool,
}

fn run_graph(path: &Path, opts: GraphPlanOptions) -> anyhow::Result<()> {
    let config = ModelConfig::load(path)?;
    let mut build_opts = graph::GraphBuildOptions::for_model(&config);
    build_opts.kv_cache_len = opts.kv_len;

    let raw_graph = graph::build_model_graph(&config, &build_opts)?;
    let mut caps = opts.backend.caps();
    if opts.offload_experts > 0 {
        caps = caps.with_offload_experts(opts.offload_experts);
    }
    let report = graph::optimize_graph(&raw_graph, &caps);
    let plan = graph::plan_memory(
        &report.graph,
        opts.batch,
        opts.seq_len,
        graph::DEFAULT_BUFFER_ALIGN,
    )?;

    if opts.json {
        println!("{}", report.graph.to_json_pretty()?);
        return Ok(());
    }

    println!("{}", config.summary_line());
    println!(
        "backend {} | nodes {} -> {} (-{} fused rewrites, {} offloaded MoE layers, pdl={})",
        caps.profile,
        report.original_nodes,
        report.optimized_nodes,
        report.fused_count,
        report.offloaded_moe_layers,
        caps.pdl_overlap
    );
    print!("{}", report.graph.format_summary());
    print!("{}", plan.format_summary());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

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
            .try_get_matches_from(["laminar", "fmt", "--check", "stdlib/qwen4_decode.lam"])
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
    }

    #[test]
    fn check_fmt_emit_export_stdlib_and_graph_roundtrip_on_disk() {
        let dir = tempfile::tempdir().expect("tempdir");
        let stdlib = KernelStdlib::with_builtins();
        assert_eq!(stdlib.len(), 12);

        let export_dir = dir.path().join("exported");
        run_export_stdlib(&stdlib, &export_dir).expect("export stdlib");
        let mut reloaded = KernelStdlib::new();
        let loaded_count = reloaded.load_dir(&export_dir).expect("reload exported dir");
        assert_eq!(loaded_count, 12);

        let spec_path = export_dir.join("qwen4_nvfp4_gemv_k2048.lam");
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
            "kernel messy { op moe_combine(hidden=64, top_k=4, weight=nvfp4); schedule { threads: 128, tile: (16, 1, 64) } }\n",
        )
        .expect("write messy.lam");
        assert!(run_fmt(std::slice::from_ref(&messy_path), false, true).is_err());
        run_fmt(std::slice::from_ref(&messy_path), true, false).expect("fmt --write");
        run_fmt(std::slice::from_ref(&messy_path), false, true)
            .expect("fmt --check passes after --write");

        // Verify emitting directly from a .lam file works.
        let out_path = dir.path().join("down_combine_sm89.cu");
        let dc_lam = export_dir.join("stdlib_qwen4_experts_down_combine_nvfp4_decode.lam");
        run_emit(
            &reloaded,
            dc_lam.to_str().expect("utf8 path"),
            TargetArch::CudaSm89,
            None,
            Some(&out_path),
            true,
            false,
        )
        .expect("adapted emit from .lam succeeds");
        let emitted = fs::read_to_string(&out_path).expect("read emitted cu");
        assert!(emitted.contains("void qwen4_experts_down_combine_nvfp4_decode("));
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
}
