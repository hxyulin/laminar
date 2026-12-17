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
use clap::{Arg, ArgAction, Command, ValueHint, parser::ValueSource, value_parser};
use laminar_core::{
    ModelConfig, RecipeSet, TargetSpec,
    codegen_rust::{HostCodegenTarget, emit_rust_bindings},
    cost_model,
    dsl::{
        KernelBody, KernelProgram, KernelStdlib, LaminarManifest, TargetArch, schedule_context_for,
    },
    graph,
    lang::{
        LamModule, format_lam_module, lower_checked_graph_to_ir, parse_lam_module,
        parse_lam_module_with_file, parse_lam_with_file, typecheck_module,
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
                        .help("Target architecture (cuda-sm75, cuda-sm80, cuda-sm86, cuda-sm89, cuda-sm90a, cuda-sm120a, metal, vulkan, cpu-avx512, cpu-avx2, cpu-neon)")
                        .required(true),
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
                        .help("Target architecture (cuda-sm75, cuda-sm80, cuda-sm86, cuda-sm89, cuda-sm90a, cuda-sm120a, metal, vulkan, cpu-avx512, cpu-avx2, cpu-neon)")
                        .required(true),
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
        ])
}

fn doctor_command() -> Command {
    Command::new("doctor")
        .about("Probe local hardware (Metal/CUDA/Vulkan/CPU SIMD), memory capacity, and installed toolchains")
        .arg(
            Arg::new("json")
                .long("json")
                .action(ArgAction::SetTrue)
                .help("Emit DetectedHostReport as JSON"),
        )
}

#[expect(
    clippy::too_many_lines,
    reason = "Declarative clap CLI specification for compile-graph and training flags."
)]
fn compile_graph_command() -> Command {
    Command::new("compile-graph")
        .about("Compile a serialized ModelGraph JSON for inference or reverse-mode training (--train-loss)")
        .arg(
            Arg::new("graph_json")
                .value_name("GRAPH_JSON")
                .value_hint(ValueHint::FilePath)
                .value_parser(value_parser!(PathBuf))
                .required(true)
                .help("Path to a serialized ModelGraph JSON file"),
        )
        .arg(
            Arg::new("target")
                .long("target")
                .value_name("PRESET_OR_AUTO")
                .default_value("auto")
                .value_parser(value_parser!(TargetSpec))
                .help("Target hardware preset or `auto` to probe the local host"),
        )
        .arg(
            Arg::new("batch")
                .long("batch")
                .value_name("N")
                .default_value("1")
                .value_parser(value_parser!(usize)),
        )
        .arg(
            Arg::new("seq_len")
                .long("seq-len")
                .value_name("N")
                .default_value("1")
                .value_parser(value_parser!(usize)),
        )
        .arg(
            Arg::new("out_dir")
                .long("out-dir")
                .value_name("DIR")
                .value_hint(ValueHint::DirPath)
                .value_parser(value_parser!(PathBuf)),
        )
        .arg(
            Arg::new("struct_name")
                .long("struct")
                .value_name("IDENT")
                .default_value("LaminarModel"),
        )
        .arg(
            Arg::new("train_loss")
                .long("train-loss")
                .value_name("TENSOR_ID")
                .value_parser(value_parser!(u32))
                .help("Enable training compilation (autodiff + optimizer) wrt scalar loss TensorId"),
        )
        .arg(
            Arg::new("optimizer")
                .long("optimizer")
                .value_name("OPT")
                .default_value("adamw")
                .help("Optimizer kind when --train-loss is set: adamw, sgd, or none"),
        )
        .arg(
            Arg::new("lr")
                .long("lr")
                .value_name("F32")
                .default_value("0.0001")
                .value_parser(value_parser!(f32)),
        )
        .arg(
            Arg::new("weight_decay")
                .long("weight-decay")
                .value_name("F32")
                .default_value("0.01")
                .value_parser(value_parser!(f32)),
        )
        .arg(
            Arg::new("grad_clip")
                .long("grad-clip")
                .value_name("F32")
                .value_parser(value_parser!(f32)),
        )
        .arg(
            Arg::new("checkpointing")
                .long("checkpointing")
                .value_name("POLICY")
                .default_value("none")
                .help("Activation checkpointing policy: none, explicit, every-layer, or auto-vram"),
        )
        .arg(
            Arg::new("offload")
                .long("offload")
                .value_name("POLICY")
                .default_value("device-only")
                .help("Optimizer state offload policy: device-only, host-pinned, or auto"),
        )
        .arg(
            Arg::new("checkpoint_spans")
                .long("checkpoint-spans")
                .value_name("SPANS_JSON")
                .value_hint(ValueHint::FilePath)
                .value_parser(value_parser!(PathBuf))
                .help("Optional JSON array of CheckpointSpan objects for explicit rematerialization"),
        )
        .arg(
            Arg::new("json")
                .long("json")
                .action(ArgAction::SetTrue)
                .help("Emit CompiledModelPlan or CompiledTrainingPlan JSON to stdout"),
        )
}

fn eval_graph_command() -> Command {
    Command::new("eval-graph")
        .about("Evaluate a serialized ModelGraph JSON on the pure-Rust f32 CPU reference interpreter (with optional finite-difference gradcheck)")
        .arg(
            Arg::new("graph_json")
                .value_name("GRAPH_JSON")
                .value_hint(ValueHint::FilePath)
                .value_parser(value_parser!(PathBuf))
                .required(true),
        )
        .arg(
            Arg::new("inputs_json")
                .long("inputs")
                .value_name("INPUTS_JSON")
                .value_hint(ValueHint::FilePath)
                .value_parser(value_parser!(PathBuf))
                .required(true),
        )
        .arg(
            Arg::new("check_grad_loss")
                .long("check-grad-loss")
                .value_name("TENSOR_ID")
                .value_parser(value_parser!(u32))
                .help("Run autodiff vs central finite-difference gradcheck against scalar loss TensorId"),
        )
        .arg(
            Arg::new("eps")
                .long("eps")
                .value_name("F32")
                .default_value("0.001")
                .value_parser(value_parser!(f32)),
        )
}

fn auto_schedule_command() -> Command {
    Command::new("auto-schedule")
        .about("Analytically score and rank legal schedules for .lam kernel(s) on a target hardware preset")
        .arg(
            Arg::new("spec")
                .value_name("FILE")
                .help("Path to a .lam file or a KernelStdlib program name")
                .required(true),
        )
        .arg(
            Arg::new("target")
                .long("target")
                .value_name("PRESET")
                .default_value("rtx5090")
                .value_parser(value_parser!(TargetSpec))
                .help("TargetSpec hardware preset (e.g. rtx5090, rtx4090, metal-m5-max, vulkan-radv, cpu-avx512)"),
        )
        .arg(
            Arg::new("kernel")
                .long("kernel")
                .value_name("NAME")
                .help("Filter to a specific kernel name or #[entry] symbol"),
        )
        .arg(
            Arg::new("top")
                .long("top")
                .value_name("N")
                .default_value("5")
                .value_parser(value_parser!(usize))
                .help("Number of top ranked schedules to return per kernel"),
        )
        .arg(
            Arg::new("json")
                .long("json")
                .action(ArgAction::SetTrue)
                .help("Emit structured AutoScheduleReport(s) as JSON"),
        )
        .arg(stdlib_arg())
}

fn autotune_command() -> Command {
    Command::new("autotune")
        .about("Empirically compile, PTXAS-audit, and GPU-benchmark top-K schedules for .lam kernel(s), optionally emitting a JSON RecipeSet")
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
                .help("TargetSpec hardware preset (e.g. rtx4090, rtx3090, rtx5090, h100-sxm)"),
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
                .help("CUDA GPU device ordinal"),
        )
        .arg(
            Arg::new("compile_only")
                .long("compile-only")
                .action(ArgAction::SetTrue)
                .help("Audit nvcc/PTXAS registers, SMEM, and spills without launching on a live GPU"),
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
    clippy::too_many_lines,
    reason = "Declarative clap CLI specification for `laminar audit` flags and config overrides."
)]
fn audit_command() -> Command {
    Command::new("audit")
        .about("Static PTX + SASS/ELF auditor for register spills, local-memory LDL/STL ops, register caps, and PDL dataflow safety (replaces pdl_audit.py)")
        .arg(
            Arg::new("spec")
                .value_name("PATH_OR_NAME")
                .help("Path to a .lam, .cu, .ptx, .cubin file, a directory of .cu files (scanned recursively), or a KernelStdlib program name")
                .required(true),
        )
        .arg(
            Arg::new("config")
                .long("config")
                .value_name("JSON")
                .value_hint(ValueHint::FilePath)
                .value_parser(value_parser!(PathBuf))
                .help("Optional JSON audit config specifying struct_fields, address_tables, and global/per-kernel/per-file read_only_params overrides"),
        )
        .arg(
            Arg::new("target")
                .long("target")
                .value_name("PRESET")
                .default_value("rtx5090")
                .value_parser(value_parser!(TargetSpec))
                .help("CUDA TargetSpec preset for compiling .lam / .cu sources (e.g. rtx5090, rtx4090, rtx3090)"),
        )
        .arg(
            Arg::new("kernel")
                .long("kernel")
                .value_name("NAME")
                .help("Filter to a specific kernel name or .cu file stem when auditing a multi-kernel .lam, .cu file, or directory"),
        )
        .arg(
            Arg::new("include")
                .short('I')
                .long("include")
                .value_name("DIR")
                .value_hint(ValueHint::DirPath)
                .value_parser(value_parser!(PathBuf))
                .action(ArgAction::Append)
                .help("Additional CUDA include search directory for .cu compilation"),
        )
        .arg(
            Arg::new("read_only")
                .long("read-only")
                .value_name("PARAM")
                .action(ArgAction::Append)
                .help("Additional parameter name(s) guaranteed read-only for PDL pre-wait and .CONSTANT checks"),
        )
        .arg(
            Arg::new("max_spills")
                .long("max-spills")
                .value_name("BYTES")
                .default_value("0")
                .value_parser(value_parser!(u32))
                .help("Maximum allowed ptxas spill bytes (spill_stores + spill_loads)"),
        )
        .arg(
            Arg::new("max_stack")
                .long("max-stack")
                .value_name("BYTES")
                .default_value("0")
                .value_parser(value_parser!(u32))
                .help("Maximum allowed local stack frame bytes"),
        )
        .arg(
            Arg::new("max_regs")
                .long("max-regs")
                .value_name("N")
                .value_parser(value_parser!(u32))
                .help("Optional upper bound on allocated 32-bit registers per thread"),
        )
        .arg(
            Arg::new("allow_local_ops")
                .long("allow-local-ops")
                .action(ArgAction::SetTrue)
                .help("Do not reject SASS LDL/STL or PTX .local ops when spill/stack budgets are > 0"),
        )
        .arg(
            Arg::new("strict_abi_frame")
                .long("strict-abi-frame")
                .action(ArgAction::SetTrue)
                .help("Reject even zero-spill (LOCAL:0) CALL-guarded libdevice ABI stack frames"),
        )
        .arg(
            Arg::new("lam_files")
                .long("lam")
                .value_name("LAM_FILE")
                .value_parser(value_parser!(PathBuf))
                .action(ArgAction::Append)
                .help("Optional .lam file(s) providing parameter names and ArgRole::ReadOnlyWeight metadata when auditing raw .cubin/.ptx"),
        )
        .arg(
            Arg::new("no_pdl")
                .long("no-pdl")
                .action(ArgAction::SetTrue)
                .help("Skip PDL pre-ACQBULK and non-coherent .CONSTANT dataflow checks"),
        )
        .arg(
            Arg::new("require_pdl_wait")
                .long("require-pdl-wait")
                .action(ArgAction::SetTrue)
                .help("Fail if any audited kernel lacks a griddepcontrol.wait / ACQBULK barrier"),
        )
        .arg(
            Arg::new("verbose")
                .short('v')
                .long("verbose")
                .action(ArgAction::SetTrue)
                .help("Print every pre-wait load and every LDL/STL spill PC address"),
        )
        .arg(
            Arg::new("json")
                .long("json")
                .action(ArgAction::SetTrue)
                .help("Emit structured CombinedAuditReport(s) as JSON"),
        )
        .arg(stdlib_arg())
}

#[expect(
    clippy::too_many_lines,
    reason = "Declarative clap CLI specification for `laminar jit` single-kernel JIT compiler."
)]
fn jit_command() -> Command {
    Command::new("jit")
        .about("Lower and compile a single .lam or stdlib kernel to .cubin (CUDA) or .metal (Apple Silicon Metal) and drop it into --out-dir for SIPHON_JIT_DIR / SIPHON_METAL_JIT_DIR hot-swapping")
        .arg(
            Arg::new("spec")
                .value_name("KERNEL_OR_LAM")
                .help("KernelStdlib/embedded suite program name or path to a .lam kernel file")
                .required(true),
        )
        .arg(
            Arg::new("arch")
                .long("arch")
                .value_name("ARCH")
                .default_value("cuda-sm120a")
                .value_parser(value_parser!(TargetArch))
                .help("Target architecture (cuda-sm75, cuda-sm80, cuda-sm86, cuda-sm89, cuda-sm90a, cuda-sm120a, metal)"),
        )
        .arg(
            Arg::new("out_dir")
                .long("out-dir")
                .value_name("DIR")
                .value_hint(ValueHint::DirPath)
                .value_parser(value_parser!(PathBuf))
                .required(true)
                .help("Destination directory (e.g. $SIPHON_JIT_DIR or $SIPHON_METAL_JIT_DIR) where <entry_symbol>.cubin or <entry_symbol>.metal is written"),
        )
        .arg(
            Arg::new("kernel")
                .long("kernel")
                .value_name("NAME")
                .help("Select a specific kernel name or #[entry] symbol from a multi-kernel .lam file"),
        )
        .arg(
            Arg::new("target")
                .long("target")
                .value_name("PRESET")
                .help("Optional hardware preset (e.g. rtx5090, rtx4090) for recipe resolution"),
        )
        .arg(
            Arg::new("recipe")
                .long("recipe")
                .value_name("FILE")
                .value_hint(ValueHint::FilePath)
                .value_parser(value_parser!(PathBuf))
                .action(ArgAction::Append)
                .help("Layer machine-specific JSON schedule override recipe file(s)"),
        )
        .arg(
            Arg::new("adapt")
                .long("adapt")
                .action(ArgAction::SetTrue)
                .help("Automatically adapt schedule knobs (PDL, TMA, MMA, SMEM) to --arch (default when schedule targets another arch)"),
        )
        .arg(
            Arg::new("audit")
                .long("audit")
                .action(ArgAction::SetTrue)
                .help("Run PTX + SASS static audit (0 spills, 0 B stack, PDL safety) before writing .cubin to --out-dir"),
        )
        .arg(
            Arg::new("config")
                .long("config")
                .value_name("JSON")
                .value_hint(ValueHint::FilePath)
                .value_parser(value_parser!(PathBuf))
                .help("Optional AuditConfig JSON layered onto --audit"),
        )
        .arg(
            Arg::new("max_regs")
                .long("max-regs")
                .value_name("N")
                .value_parser(value_parser!(u32))
                .help("Optional per-thread register cap passed to ptxas (--maxrregcount) and --audit"),
        )
        .arg(
            Arg::new("include")
                .short('I')
                .long("include")
                .value_name("DIR")
                .value_hint(ValueHint::DirPath)
                .value_parser(value_parser!(PathBuf))
                .action(ArgAction::Append)
                .help("Additional CUDA include directory"),
        )
        .arg(
            Arg::new("cache_dir")
                .long("cache-dir")
                .value_name("DIR")
                .value_hint(ValueHint::DirPath)
                .value_parser(value_parser!(PathBuf))
                .help("Override KernelCache directory (defaults to $LAMINAR_CACHE_DIR or ~/.cache/laminar)"),
        )
        .arg(
            Arg::new("emit_ptx")
                .long("emit-ptx")
                .action(ArgAction::SetTrue)
                .help("Also write <entry_symbol>.ptx alongside <entry_symbol>.cubin in --out-dir"),
        )
        .arg(
            Arg::new("emit_cu")
                .long("emit-cu")
                .action(ArgAction::SetTrue)
                .help("Also write <entry_symbol>.cu alongside <entry_symbol>.cubin in --out-dir"),
        )
        .arg(
            Arg::new("verbose")
                .short('v')
                .long("verbose")
                .action(ArgAction::SetTrue)
                .help("Print verbose audit diagnostics when --audit is enabled"),
        )
        .arg(
            Arg::new("json")
                .long("json")
                .action(ArgAction::SetTrue)
                .help("Emit structured JSON summary"),
        )
        .arg(stdlib_arg())
}

fn coopt_command() -> Command {
    Command::new("co-opt")
        .about("Run whole-model graph co-optimization (vertical fusion, horizontal packing, concurrent overlap, wave-split)")
        .arg(
            Arg::new("model")
                .value_name("MODEL_OR_CONFIG_JSON")
                .help("Built-in model preset (qwen4-35b-a3b, qwen27b, qwen3-4b, llama3-8b, gemma3-27b, deepseek-v3) or config.json path")
                .required(true),
        )
        .arg(
            Arg::new("target")
                .long("target")
                .value_name("PRESET")
                .default_value("rtx5090")
                .value_parser(value_parser!(TargetSpec))
                .help("TargetSpec hardware preset (e.g. rtx5090, rtx4090, metal-m5-max)"),
        )
        .arg(
            Arg::new("batch")
                .long("batch")
                .value_name("N")
                .default_value("1")
                .value_parser(value_parser!(usize))
                .help("Decode batch size"),
        )
        .arg(
            Arg::new("context")
                .long("context")
                .value_name("N")
                .default_value("4096")
                .value_parser(value_parser!(usize))
                .help("Active KV-cache context length in tokens"),
        )
        .arg(
            Arg::new("seq_len")
                .long("seq-len")
                .value_name("N")
                .default_value("1")
                .value_parser(value_parser!(usize))
                .help("Sequence length per step (1 for decode, >1 for prefill/verify)"),
        )
        .arg(
            Arg::new("json")
                .long("json")
                .action(ArgAction::SetTrue)
                .help("Emit full CoOptReport as JSON"),
        )
}

fn compile_model_command() -> Command {
    Command::new("compile-model")
        .about("Compile a model preset or config.json end-to-end into a co-optimized CompiledModelPlan, WeightLayoutPlan, LaminarManifest, and typed Rust dispatch module")
        .arg(
            Arg::new("model")
                .value_name("MODEL_OR_CONFIG_JSON")
                .help("Built-in model preset (qwen4-35b-a3b, qwen27b, qwen3-4b, llama3-8b, gemma3-27b, deepseek-v3) or config.json / checkpoint dir")
                .required(true),
        )
        .arg(
            Arg::new("target")
                .long("target")
                .value_name("PRESET")
                .default_value("rtx5090")
                .value_parser(value_parser!(TargetSpec))
                .help("TargetSpec hardware preset (e.g. rtx5090, rtx4090, metal-m5-max, vulkan-radv, cpu-neon)"),
        )
        .arg(
            Arg::new("batch")
                .long("batch")
                .value_name("N")
                .default_value("1")
                .value_parser(value_parser!(usize))
                .help("Active batch size"),
        )
        .arg(
            Arg::new("seq_len")
                .long("seq-len")
                .value_name("N")
                .default_value("1")
                .value_parser(value_parser!(usize))
                .help("Sequence length per step (1 for decode, >1 for prefill/verify)"),
        )
        .arg(
            Arg::new("context")
                .long("context")
                .value_name("N")
                .default_value("4096")
                .value_parser(value_parser!(usize))
                .help("Active KV-cache context length in tokens"),
        )
        .arg(
            Arg::new("out_dir")
                .long("out-dir")
                .value_name("DIR")
                .value_hint(ValueHint::DirPath)
                .value_parser(value_parser!(PathBuf))
                .help("Write emitted kernels, manifest.json, model_plan.json, weight_layout.json, and optional model_dispatch.rs into DIR"),
        )
        .arg(
            Arg::new("emit_rust")
                .long("emit-rust")
                .value_name("DISPATCH_RS")
                .value_hint(ValueHint::FilePath)
                .value_parser(value_parser!(PathBuf))
                .help("Write typed Rust dispatch + execution-plan module to DISPATCH_RS"),
        )
        .arg(
            Arg::new("struct_name")
                .long("struct")
                .value_name("IDENT")
                .default_value("LaminarModel")
                .help("Base struct identifier prefix for emitted Rust dispatch/plan types"),
        )
        .arg(
            Arg::new("no_auto_tune")
                .long("no-auto-tune")
                .action(ArgAction::SetTrue)
                .help("Disable per-kernel analytical auto_schedule tuning"),
        )
        .arg(
            Arg::new("json")
                .long("json")
                .action(ArgAction::SetTrue)
                .help("Emit full CompiledModelPlan as JSON to stdout"),
        )
}

fn inspect_command() -> Command {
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

fn manifest_command() -> Command {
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

fn targets_command() -> Command {
    Command::new("targets")
        .about("List built-in TargetSpec hardware presets and compute/memory/bandwidth parameters")
        .arg(
            Arg::new("json")
                .long("json")
                .action(ArgAction::SetTrue)
                .help("Emit all built-in TargetSpec presets as JSON"),
        )
}

#[expect(
    clippy::too_many_lines,
    reason = "Declarative clap CLI options for laminar solve."
)]
fn solve_command() -> Command {
    Command::new("solve")
        .about("Solve VRAM-budget, quantization, and hybrid CPU-SIMD/PCIe-UVA offload plans for any model & hardware target")
        .arg(
            Arg::new("model")
                .value_name("CONFIG_JSON_OR_PRESET")
                .help("Path to config.json / model directory, or built-in preset (qwen4-35b-a3b, qwen27b, deepseek-v3, gemma3-27b, llama3-8b, qwen3-30b-a3b, qwen3-4b, inkling2-mini)")
                .required(true),
        )
        .arg(
            Arg::new("target")
                .long("target")
                .value_name("PRESET")
                .default_value("rtx5090")
                .value_parser(value_parser!(TargetSpec))
                .help("Target hardware preset (run `laminar targets` to list all presets)"),
        )
        .arg(
            Arg::new("vram_gib")
                .long("vram-gib")
                .value_name("F64")
                .value_parser(value_parser!(f64))
                .help("Override total device VRAM capacity in GiB (e.g. 16, 24, 12, 8)"),
        )
        .arg(
            Arg::new("host_ram_gib")
                .long("host-ram-gib")
                .value_name("F64")
                .value_parser(value_parser!(f64))
                .help("Override host system RAM capacity in GiB"),
        )
        .arg(
            Arg::new("pcie_bw")
                .long("pcie-bw")
                .value_name("F64")
                .value_parser(value_parser!(f64))
                .help("Override effective PCIe / UVA bandwidth in GB/s"),
        )
        .arg(
            Arg::new("cpu_bw")
                .long("cpu-bw")
                .value_name("F64")
                .value_parser(value_parser!(f64))
                .help("Override effective host CPU DDR bandwidth in GB/s"),
        )
        .arg(
            Arg::new("hbm_bw")
                .long("hbm-bw")
                .value_name("F64")
                .value_parser(value_parser!(f64))
                .help("Override effective device HBM/GDDR bandwidth in GB/s"),
        )
        .arg(
            Arg::new("batch")
                .long("batch")
                .value_name("N")
                .default_value("1")
                .value_parser(value_parser!(usize))
                .help("Concurrent decode batch / stream count"),
        )
        .arg(
            Arg::new("context")
                .long("context")
                .value_name("N")
                .default_value("4096")
                .value_parser(value_parser!(usize))
                .help("Target KV-cache context length in tokens"),
        )
        .arg(
            Arg::new("top")
                .long("top")
                .value_name("N")
                .default_value("8")
                .value_parser(value_parser!(usize))
                .help("Number of top ranked plans to display in table output"),
        )
        .arg(
            Arg::new("dual_bus")
                .long("dual-bus")
                .action(ArgAction::SetTrue)
                .help("Enable simultaneous CPU-SIMD (DDR) + GPU-UVA (PCIe) hybrid dual-bus offload splits"),
        )
        .arg(
            Arg::new("mtp")
                .long("mtp")
                .action(ArgAction::SetTrue)
                .help("Include Multi-Token Prediction (MTP) speculative head candidates when supported"),
        )
        .arg(
            Arg::new("weights")
                .long("weights")
                .value_name("FMT")
                .help("Pin dense trunk weight precision (nvfp4, nvfp4-all, int8, fp8, bf16, q4-g64)"),
        )
        .arg(
            Arg::new("experts")
                .long("experts")
                .value_name("FMT")
                .help("Pin routed MoE expert precision (nvfp4, hint4xl, int8, fp8, bf16, q4-g64)"),
        )
        .arg(
            Arg::new("lm_head")
                .long("lm-head")
                .value_name("FMT")
                .help("Pin output LM-head precision (nvfp4, int8, fp8, bf16)"),
        )
        .arg(
            Arg::new("safety_margin")
                .long("safety-margin")
                .value_name("F64")
                .default_value("0.75")
                .value_parser(value_parser!(f64))
                .help("VRAM safety margin reserved below usable VRAM in GiB"),
        )
        .arg(
            Arg::new("json")
                .long("json")
                .action(ArgAction::SetTrue)
                .help("Emit full SolveResult (candidates + Pareto frontier) as JSON"),
        )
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
            let target_preset = sub_m.remove_one::<String>("target");
            let recipe_files: Vec<PathBuf> = sub_m
                .remove_many::<PathBuf>("recipe")
                .map(Iterator::collect)
                .unwrap_or_default();
            let kernel_name = sub_m.remove_one::<String>("kernel");
            let out_path = sub_m.remove_one::<PathBuf>("out");
            let adapt = sub_m.get_flag("adapt");
            let json = sub_m.get_flag("json");
            load_stdlib(stdlib_dir.as_deref()).and_then(|stdlib| {
                run_emit(
                    &stdlib,
                    &spec,
                    arch,
                    target_preset.as_deref(),
                    &recipe_files,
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
            let target_preset = sub_m.remove_one::<String>("target");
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
            let spec = sub_m
                .remove_one::<String>("spec")
                .expect("spec argument is required");
            let config_path = sub_m.remove_one::<PathBuf>("config");
            let target = sub_m
                .remove_one::<TargetSpec>("target")
                .unwrap_or_else(|| TargetSpec::from_preset("rtx5090").expect("rtx5090 preset"));
            let kernel = sub_m.remove_one::<String>("kernel");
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
                let raw = match fs::read_to_string(lam_path) {
                    Ok(s) => s,
                    Err(err) => {
                        eprintln!("error: failed to read --lam {}: {err}", lam_path.display());
                        return ExitCode::FAILURE;
                    }
                };
                let progs = match laminar_core::lang::parse_lam(&raw) {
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

            load_stdlib(stdlib_dir.as_deref()).and_then(|stdlib| {
                run_audit(
                    &stdlib,
                    &spec,
                    &target,
                    kernel.as_deref(),
                    &includes,
                    &policy,
                    audit_config.as_ref(),
                    verbose,
                    json,
                )
            })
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
    parse_lam_with_file(&text, &path.display().to_string())
        .map_err(|err| anyhow::anyhow!("{}:{err}", path.display()))
}

fn load_program(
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

fn load_recipe_context(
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

fn recipes_command() -> Command {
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

fn run_recipes(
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

#[expect(
    clippy::too_many_arguments,
    reason = "CLI emit handler accepts target/recipe override parameters alongside output flags."
)]
fn run_emit(
    stdlib: &KernelStdlib,
    spec: &str,
    arch: TargetArch,
    target_preset: Option<&str>,
    recipe_files: &[PathBuf],
    kernel_name: Option<&str>,
    out_path: Option<&Path>,
    adapt: bool,
    json: bool,
) -> anyhow::Result<()> {
    let mut program = load_program(stdlib, spec, kernel_name)?;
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

fn parse_lam_module_file(path: &Path) -> anyhow::Result<LamModule> {
    let text = fs::read_to_string(path)
        .with_context(|| format!("reading .lam source from {}", path.display()))?;
    parse_lam_module_with_file(&text, &path.display().to_string())
        .map_err(|err| anyhow::anyhow!("{}:{err}", path.display()))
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
                preludes: Vec::new(),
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
            Some(TargetArch::CudaSm75) => graph::BackendProfile::CudaSm75,
            Some(TargetArch::CudaSm80 | TargetArch::CudaSm86) => graph::BackendProfile::CudaSm80,
            Some(TargetArch::CudaSm89) => graph::BackendProfile::CudaSm89,
            Some(TargetArch::CudaSm90a) => graph::BackendProfile::CudaSm90,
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

fn run_targets(json: bool) -> anyhow::Result<()> {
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

struct SolveCliOptions {
    target: TargetSpec,
    vram_budget_gib: Option<f64>,
    batch: usize,
    context_len: usize,
    top: usize,
    allow_dual_bus: bool,
    allow_mtp: bool,
    safety_margin_gib: f64,
    weights_format: Option<String>,
    experts_format: Option<String>,
    lm_head_format: Option<String>,
    json: bool,
}

fn resolve_model_profile(spec: &str) -> anyhow::Result<graph::ModelMemoryProfile> {
    if let Some(cfg) = graph::model_config_preset(spec) {
        return Ok(graph::ModelMemoryProfile::from_config(&cfg));
    }
    let path = Path::new(spec);
    if path.exists() {
        let cfg = ModelConfig::load(path)?;
        return Ok(graph::ModelMemoryProfile::from_config(&cfg));
    }
    bail!(
        "unknown model preset or missing config path {spec:?}; built-in presets: {}",
        graph::MODEL_PRESET_NAMES.join(", ")
    )
}

fn run_solve(model_spec: &str, opts: SolveCliOptions) -> anyhow::Result<()> {
    let model_stats = resolve_model_profile(model_spec)?;
    let req = graph::SolveRequest {
        target: opts.target,
        vram_budget_gib: opts.vram_budget_gib,
        model_stats,
        batch: opts.batch,
        context_len: opts.context_len,
        allow_mtp: opts.allow_mtp,
        allow_dual_bus: opts.allow_dual_bus,
        safety_margin_gib: opts.safety_margin_gib,
        weights_format: opts.weights_format,
        experts_format: opts.experts_format,
        lm_head_format: opts.lm_head_format,
    };
    let mut result = graph::solve_offload(&req)?;
    if opts.json {
        if opts.top > 0 && result.candidates.len() > opts.top {
            result.candidates.truncate(opts.top);
        }
        println!("{}", serde_json::to_string_pretty(&result)?);
        return Ok(());
    }
    print!("{}", graph::format_solve_table(&result, opts.top));
    Ok(())
}

fn kernel_entry_symbol(program: &KernelProgram) -> &str {
    match &program.body {
        KernelBody::Custom(custom) => custom.op_name.as_str(),
        _ => program.name.as_str(),
    }
}

fn load_programs_for_inspect(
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

#[expect(
    clippy::too_many_lines,
    reason = "Formats human-readable inspection summaries or structured --tune-json output."
)]
fn run_inspect(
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
fn run_manifest(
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

#[expect(
    clippy::too_many_arguments,
    reason = "CLI handler forwarding explicit autotune flags without an intermediate config wrapper."
)]
fn run_autotune(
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

fn audit_single_cu_file(
    cache: &laminar_runtime::KernelCache,
    cu_path: &Path,
    target: &TargetSpec,
    base_includes: &[PathBuf],
    extra_nvcc_flags: &[String],
    file_policy: &laminar_runtime::AuditPolicy,
) -> anyhow::Result<laminar_runtime::CombinedAuditReport> {
    let cu_src = fs::read_to_string(cu_path)
        .with_context(|| format!("failed to read CUDA file {}", cu_path.display()))?;
    let mut inc_dirs = base_includes.to_vec();
    if let Some(parent) = cu_path.parent() {
        inc_dirs.push(parent.to_path_buf());
        let sibling_inc = parent.join("include");
        if sibling_inc.is_dir() {
            inc_dirs.push(sibling_inc);
        }
    }
    let mut flags = extra_nvcc_flags.to_vec();
    let is_sm89 = !target.arch.has_hopper_isa();
    if !flags.iter().any(|f| f.starts_with("-DSIPHON_SM89")) {
        flags.push(format!("-DSIPHON_SM89={}", u8::from(is_sm89)));
    }
    if !flags.iter().any(|f| f.starts_with("-DSIPHON_CLUSTER16")) {
        flags.push(format!("-DSIPHON_CLUSTER16={}", u8::from(!is_sm89)));
    }
    let preprocessed =
        laminar_runtime::preprocess_cuda_source(cu_path, target.arch, &inc_dirs, &flags).ok();
    let sig_source = preprocessed.as_deref().unwrap_or(&cu_src);
    let artifacts = laminar_runtime::compile_cuda_jit_pipeline_with_flags(
        cache,
        sig_source,
        target.arch,
        file_policy.max_registers,
        &inc_dirs,
        &flags,
    )
    .or_else(|_| {
        laminar_runtime::compile_cuda_jit_pipeline_with_flags(
            cache,
            &cu_src,
            target.arch,
            file_policy.max_registers,
            &inc_dirs,
            &flags,
        )
    })
    .with_context(|| format!("failed to compile {}", cu_path.display()))?;
    Ok(laminar_runtime::audit_compiled_kernel(
        Some(&artifacts.ptx_source),
        Some(&artifacts.cubin_path),
        Some(sig_source),
        Some(artifacts.ptxas),
        file_policy,
    ))
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::fn_params_excessive_bools,
    reason = "Direct CLI handler lowering, compiling, optionally auditing, and atomically writing one .cubin into --out-dir."
)]
fn run_jit(
    stdlib: &KernelStdlib,
    spec: &str,
    arch: TargetArch,
    out_dir: &Path,
    kernel_name: Option<&str>,
    target_preset: Option<&str>,
    recipe_files: &[PathBuf],
    adapt: bool,
    do_audit: bool,
    audit_config: Option<&laminar_runtime::AuditConfig>,
    max_regs: Option<u32>,
    includes: &[PathBuf],
    cache_dir: Option<&Path>,
    emit_ptx: bool,
    emit_cu: bool,
    verbose: bool,
    json: bool,
) -> anyhow::Result<()> {
    ensure!(
        arch.is_cuda() || arch == TargetArch::Metal,
        "`laminar jit` requires a CUDA or Metal target architecture, got `{arch}`"
    );
    let started = std::time::Instant::now();
    let mut program = load_program(stdlib, spec, kernel_name)?;
    if let Some((target, recipes)) = load_recipe_context(arch, target_preset, recipe_files)?
        && let Some(applied_id) = recipes.apply_to_program(&target, &mut program)
    {
        if !json {
            eprintln!("applied recipe `{applied_id}` for target `{}`", target.id);
        }
    } else if adapt || (arch.is_cuda() && !arch.has_hopper_isa()) || arch == TargetArch::Metal {
        program = program.adapted_for(arch);
    }
    program.validate(arch)?;
    let emitted = program.emit(arch)?;

    let cache = match cache_dir {
        Some(dir) => laminar_runtime::KernelCache::new(dir)?,
        None => laminar_runtime::KernelCache::default_dir()?,
    };

    if arch == TargetArch::Metal {
        let mut live_device: Option<String> = None;
        let mut live_stats: Option<laminar_runtime::MetalPipelineStats> = None;
        let mut metal4_mpp = false;
        let mut metal_audit: Option<laminar_runtime::MetalAuditReport> = None;
        let rt_opt = if laminar_runtime::MetalRuntime::is_available(&cache) {
            Some(laminar_runtime::MetalRuntime::new(&cache)?)
        } else {
            None
        };
        if let Some(ref rt) = rt_opt {
            live_device = Some(rt.device_name());
            metal4_mpp = rt.supports_metal4_mpp();
        }
        if do_audit {
            let rep = laminar_runtime::audit_metal_program(&program, rt_opt.as_ref())?;
            live_stats.clone_from(&rep.pipeline_stats);
            if !rep.passed {
                if json {
                    let payload = serde_json::json!({
                        "entry_symbol": emitted.entry_symbol,
                        "program_name": emitted.program_name,
                        "arch": arch.as_str(),
                        "audit": rep,
                        "written": false,
                    });
                    println!("{}", serde_json::to_string_pretty(&payload)?);
                } else {
                    eprintln!(
                        "Metal JIT audit FAILED for `{}`; refusing to write to {}:",
                        emitted.entry_symbol,
                        out_dir.display()
                    );
                    eprint!("{}", rep.format_report(verbose));
                }
                bail!(
                    "laminar jit Metal audit failed for `{}` ({} violation(s))",
                    emitted.entry_symbol,
                    rep.violations.len()
                );
            }
            metal_audit = Some(rep);
        } else if let Some(ref rt) = rt_opt {
            let pipe = rt
                .compile_msl(&emitted.source, &emitted.entry_symbol)
                .with_context(|| {
                    format!(
                        "failed to JIT-compile `{}` on Apple Silicon Metal",
                        emitted.entry_symbol
                    )
                })?;
            live_stats = Some(pipe.stats());
        }
        fs::create_dir_all(out_dir)
            .with_context(|| format!("creating JIT output directory {}", out_dir.display()))?;
        let dst_metal = out_dir.join(format!("{}.metal", emitted.entry_symbol));
        let pid = std::process::id();
        let tmp_metal = out_dir.join(format!(".{}.metal.tmp.{pid}", emitted.entry_symbol));
        fs::write(&tmp_metal, &emitted.source)
            .with_context(|| format!("writing temporary MSL {}", tmp_metal.display()))?;
        fs::rename(&tmp_metal, &dst_metal)
            .with_context(|| format!("installing MSL at {}", dst_metal.display()))?;
        let elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;
        if json {
            let payload = serde_json::json!({
                "entry_symbol": emitted.entry_symbol,
                "program_name": emitted.program_name,
                "arch": arch.as_str(),
                "metal_path": dst_metal,
                "device": live_device,
                "metal4_mpp": metal4_mpp,
                "pipeline_stats": live_stats,
                "audit": metal_audit,
                "dynamic_smem_bytes": emitted.dynamic_smem_bytes,
                "launch_block": emitted.launch_block,
                "elapsed_ms": elapsed_ms,
                "written": true,
            });
            println!("{}", serde_json::to_string_pretty(&payload)?);
        } else if let Some(stats) = live_stats {
            println!(
                "jit ok: {} (metal on {}, metal4_mpp={metal4_mpp}) -> {} [{} bytes, max_tg={}, simd={}, static_tg={}B, {:.1} ms]",
                emitted.entry_symbol,
                live_device.as_deref().unwrap_or("Metal"),
                dst_metal.display(),
                emitted.source.len(),
                stats.max_total_threads_per_threadgroup,
                stats.thread_execution_width,
                stats.static_threadgroup_memory_length,
                elapsed_ms,
            );
            if let Some(rep) = metal_audit
                && verbose
            {
                print!("{}", rep.format_report(true));
            }
        } else {
            println!(
                "jit ok: {} (metal emit-only, no local Metal GPU) -> {} [{} bytes, {:.1} ms]",
                emitted.entry_symbol,
                dst_metal.display(),
                emitted.source.len(),
                elapsed_ms,
            );
        }
        return Ok(());
    }
    let effective_max_regs = max_regs.or(program.schedule.occupancy.max_registers);
    let mut extra_flags = audit_config
        .map(|cfg| cfg.extra_nvcc_flags.clone())
        .unwrap_or_default();
    let is_sm89 = !arch.has_hopper_isa();
    if !extra_flags.iter().any(|f| f.starts_with("-DSIPHON_SM89")) {
        extra_flags.push(format!("-DSIPHON_SM89={}", u8::from(is_sm89)));
    }
    if !extra_flags
        .iter()
        .any(|f| f.starts_with("-DSIPHON_CLUSTER16"))
    {
        extra_flags.push(format!("-DSIPHON_CLUSTER16={}", u8::from(!is_sm89)));
    }

    let artifacts = laminar_runtime::compile_cuda_jit_pipeline_with_flags(
        &cache,
        &emitted.source,
        arch,
        effective_max_regs,
        includes,
        &extra_flags,
    )
    .with_context(|| {
        format!(
            "failed to JIT-compile `{}` for {arch}",
            emitted.entry_symbol
        )
    })?;

    let audit_report = if do_audit {
        let mut policy = laminar_runtime::AuditPolicy::default();
        if let Some(cfg) = audit_config {
            cfg.apply_defaults_to_policy(&mut policy);
            policy = cfg.policy_for_file(&policy, None);
        }
        if let Some(r) = effective_max_regs {
            policy.max_registers = Some(r);
        }
        policy
            .read_only_params
            .extend(program.read_only_param_names());
        let rep = laminar_runtime::audit_compiled_kernel(
            Some(&artifacts.ptx_source),
            Some(&artifacts.cubin_path),
            Some(&emitted.source),
            Some(artifacts.ptxas),
            &policy,
        );
        if !rep.passed {
            if json {
                let payload = serde_json::json!({
                    "entry_symbol": emitted.entry_symbol,
                    "program_name": emitted.program_name,
                    "arch": arch.as_str(),
                    "ptx_compiler": artifacts.ptx_compiler,
                    "ptxas": artifacts.ptxas,
                    "audit": rep,
                    "written": false,
                });
                println!("{}", serde_json::to_string_pretty(&payload)?);
            } else {
                eprintln!(
                    "JIT audit FAILED for `{}` ({arch}); refusing to write to {}:",
                    emitted.entry_symbol,
                    out_dir.display()
                );
                eprint!("{}", rep.format_report(verbose));
            }
            bail!(
                "laminar jit audit failed for `{}` ({} violation(s))",
                emitted.entry_symbol,
                rep.violations.len()
            );
        }
        Some(rep)
    } else {
        None
    };

    fs::create_dir_all(out_dir)
        .with_context(|| format!("creating JIT output directory {}", out_dir.display()))?;
    let cubin_bytes = fs::read(&artifacts.cubin_path).with_context(|| {
        format!(
            "reading cached cubin from {}",
            artifacts.cubin_path.display()
        )
    })?;
    let dst_cubin = out_dir.join(format!("{}.cubin", emitted.entry_symbol));
    let pid = std::process::id();
    let tmp_cubin = out_dir.join(format!(".{}.cubin.tmp.{pid}", emitted.entry_symbol));
    fs::write(&tmp_cubin, &cubin_bytes)
        .with_context(|| format!("writing temporary cubin {}", tmp_cubin.display()))?;
    fs::rename(&tmp_cubin, &dst_cubin)
        .with_context(|| format!("installing cubin at {}", dst_cubin.display()))?;

    let mut ptx_out: Option<PathBuf> = None;
    if emit_ptx {
        let p = out_dir.join(format!("{}.ptx", emitted.entry_symbol));
        fs::write(&p, &artifacts.ptx_source).with_context(|| format!("writing {}", p.display()))?;
        ptx_out = Some(p);
    }
    let mut cu_out: Option<PathBuf> = None;
    if emit_cu {
        let p = out_dir.join(format!("{}.cu", emitted.entry_symbol));
        fs::write(&p, &emitted.source).with_context(|| format!("writing {}", p.display()))?;
        cu_out = Some(p);
    }

    let elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;
    if json {
        let payload = serde_json::json!({
            "entry_symbol": emitted.entry_symbol,
            "program_name": emitted.program_name,
            "arch": arch.as_str(),
            "cubin_path": dst_cubin,
            "ptx_path": ptx_out,
            "cu_path": cu_out,
            "cache_cubin_path": artifacts.cubin_path,
            "ptx_compiler": artifacts.ptx_compiler,
            "ptxas": artifacts.ptxas,
            "dynamic_smem_bytes": emitted.dynamic_smem_bytes,
            "launch_block": emitted.launch_block,
            "elapsed_ms": elapsed_ms,
            "audit": audit_report,
            "written": true,
        });
        println!("{}", serde_json::to_string_pretty(&payload)?);
    } else {
        println!(
            "jit ok: {} ({arch}) -> {} [{} bytes, {:?}, regs={}, smem={}B, stack={}B, spills={}B, {:.1} ms]",
            emitted.entry_symbol,
            dst_cubin.display(),
            cubin_bytes.len(),
            artifacts.ptx_compiler,
            artifacts.ptxas.registers,
            artifacts.ptxas.smem_bytes,
            artifacts.ptxas.stack_frame_bytes,
            artifacts.ptxas.spill_stores_bytes + artifacts.ptxas.spill_loads_bytes,
            elapsed_ms,
        );
        if let Some(rep) = audit_report {
            print!("{}", rep.format_report(verbose));
        }
    }
    Ok(())
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "Direct CLI handler mapping `laminar audit` options onto single-file, directory-scan, and .lam PTX/SASS/ELF auditing."
)]
fn run_audit(
    stdlib: &KernelStdlib,
    spec: &str,
    target: &TargetSpec,
    kernel_filter: Option<&str>,
    includes: &[PathBuf],
    base_policy: &laminar_runtime::AuditPolicy,
    audit_config: Option<&laminar_runtime::AuditConfig>,
    verbose: bool,
    json: bool,
) -> anyhow::Result<()> {
    if target.arch == TargetArch::Metal {
        let programs = load_programs_for_inspect(stdlib, spec, kernel_filter)?;
        let cache = laminar_runtime::KernelCache::default_dir()?;
        let rt = if laminar_runtime::MetalRuntime::is_available(&cache) {
            Some(laminar_runtime::MetalRuntime::new(&cache)?)
        } else {
            None
        };
        let mut metal_reports = Vec::with_capacity(programs.len());
        for prog in &programs {
            metal_reports.push(laminar_runtime::audit_metal_program(prog, rt.as_ref())?);
        }
        let any_failed = metal_reports.iter().any(|r| !r.passed);
        if json {
            println!("{}", serde_json::to_string_pretty(&metal_reports)?);
        } else {
            for (idx, rep) in metal_reports.iter().enumerate() {
                if idx > 0 {
                    println!();
                }
                print!("{}", rep.format_report(verbose));
            }
        }
        if any_failed {
            bail!(
                "Metal audit failed: one or more kernels violated compile, launch, or 32 KiB threadgroup memory policy"
            );
        }
        return Ok(());
    }

    let path = Path::new(spec);
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(str::to_ascii_lowercase);

    let mut reports: Vec<(String, laminar_runtime::CombinedAuditReport)> = Vec::new();
    let policy_for = |fp: Option<&Path>| {
        audit_config.map_or_else(
            || base_policy.clone(),
            |cfg| cfg.policy_for_file(base_policy, fp),
        )
    };

    if path.is_dir() {
        let mut cu_files = laminar_runtime::discover_cuda_sources(path, audit_config)?;
        ensure!(
            !cu_files.is_empty(),
            "no .cu files found under directory {}",
            path.display()
        );
        // If `--kernel` matches one or more `.cu` filenames/stems, compile only those files;
        // otherwise compile all discovered `.cu` files and filter kernels by exact function name.
        let mut filter_by_kernel_name = kernel_filter;
        if let Some(kf) = kernel_filter {
            let file_matches: Vec<PathBuf> = cu_files
                .iter()
                .filter(|p| laminar_runtime::AuditConfig::matches_file(p, kf))
                .cloned()
                .collect();
            if !file_matches.is_empty() {
                cu_files = file_matches;
                filter_by_kernel_name = None;
            }
        }
        let cache = laminar_runtime::KernelCache::default_dir()?;
        let mut dir_includes = includes.to_vec();
        dir_includes.push(path.to_path_buf());
        let root_inc = path.join("include");
        if root_inc.is_dir() {
            dir_includes.push(root_inc);
        }
        let extra_nvcc_flags = audit_config.map_or(&[][..], |cfg| cfg.extra_nvcc_flags.as_slice());
        for cu_path in &cu_files {
            let file_policy = policy_for(Some(cu_path));
            let mut rep = audit_single_cu_file(
                &cache,
                cu_path,
                target,
                &dir_includes,
                extra_nvcc_flags,
                &file_policy,
            )?;
            if let Some(kf) = filter_by_kernel_name {
                rep = rep.filter_kernel(kf);
                if rep.kernel_count() == 0 {
                    continue;
                }
            }
            let label = cu_path
                .strip_prefix(path)
                .unwrap_or(cu_path)
                .to_string_lossy()
                .into_owned();
            reports.push((label, rep));
        }
        if let Some(kf) = filter_by_kernel_name {
            ensure!(
                !reports.is_empty(),
                "no audited kernel matched `--kernel {kf}` in {}",
                path.display()
            );
        }
    } else {
        match ext.as_deref() {
            Some("ptx") if path.is_file() => {
                let ptx_src = fs::read_to_string(path)
                    .with_context(|| format!("failed to read PTX file {}", path.display()))?;
                let file_policy = policy_for(Some(path));
                let mut rep = laminar_runtime::audit_compiled_kernel(
                    Some(&ptx_src),
                    None,
                    None,
                    None,
                    &file_policy,
                );
                if let Some(kf) = kernel_filter {
                    rep = rep.filter_kernel(kf);
                    ensure!(
                        rep.kernel_count() > 0,
                        "no kernel named `{kf}` found in {}",
                        path.display()
                    );
                }
                reports.push((spec.to_owned(), rep));
            }
            Some("cubin") if path.is_file() => {
                let file_policy = policy_for(Some(path));
                let mut rep = laminar_runtime::audit_compiled_kernel(
                    None,
                    Some(path),
                    None,
                    None,
                    &file_policy,
                );
                if let Some(kf) = kernel_filter {
                    rep = rep.filter_kernel(kf);
                    ensure!(
                        rep.kernel_count() > 0,
                        "no kernel named `{kf}` found in {}",
                        path.display()
                    );
                }
                reports.push((spec.to_owned(), rep));
            }
            Some("cu") if path.is_file() => {
                let cache = laminar_runtime::KernelCache::default_dir()?;
                let file_policy = policy_for(Some(path));
                let extra_nvcc_flags =
                    audit_config.map_or(&[][..], |cfg| cfg.extra_nvcc_flags.as_slice());
                let mut rep = audit_single_cu_file(
                    &cache,
                    path,
                    target,
                    includes,
                    extra_nvcc_flags,
                    &file_policy,
                )?;
                if let Some(kf) = kernel_filter {
                    rep = rep.filter_kernel(kf);
                    ensure!(
                        rep.kernel_count() > 0,
                        "no kernel named `{kf}` found in {}",
                        path.display()
                    );
                }
                reports.push((spec.to_owned(), rep));
            }
            _ => {
                let programs = load_programs_for_inspect(stdlib, spec, kernel_filter)?;
                let cache = laminar_runtime::KernelCache::default_dir()?;
                for prog in &programs {
                    let adapted = prog.adapted_for(target.arch);
                    let emitted = adapted.emit(target.arch)?;
                    let mut policy = policy_for(path.is_file().then_some(path));
                    policy
                        .read_only_params
                        .extend(adapted.read_only_param_names());
                    let artifacts = laminar_runtime::compile_cuda_jit_pipeline(
                        &cache,
                        &emitted.source,
                        target.arch,
                        policy
                            .max_registers
                            .or(adapted.schedule.occupancy.max_registers),
                        includes,
                    )?;
                    let rep = laminar_runtime::audit_compiled_kernel(
                        Some(&artifacts.ptx_source),
                        Some(&artifacts.cubin_path),
                        Some(&emitted.source),
                        Some(artifacts.ptxas),
                        &policy,
                    );
                    reports.push((adapted.name, rep));
                }
            }
        }
    }

    let any_failed = reports.iter().any(|(_, r)| !r.passed);
    if json {
        let json_list: Vec<&laminar_runtime::CombinedAuditReport> =
            reports.iter().map(|(_, r)| r).collect();
        println!("{}", serde_json::to_string_pretty(&json_list)?);
    } else {
        for (idx, (label, rep)) in reports.iter().enumerate() {
            if idx > 0 {
                println!();
            }
            println!("Target: {label} ({})", target.arch);
            print!("{}", rep.format_report(verbose));
        }
    }

    if any_failed {
        bail!("audit failed: one or more kernels violated spill, register, or PDL safety policy");
    }
    Ok(())
}

fn run_auto_schedule(
    stdlib: &KernelStdlib,
    spec: &str,
    target: &TargetSpec,
    kernel_filter: Option<&str>,
    top: usize,
    json: bool,
) -> anyhow::Result<()> {
    let programs = load_programs_for_inspect(stdlib, spec, kernel_filter)?;
    let reports: Vec<cost_model::AutoScheduleReport> = programs
        .iter()
        .map(|prog| cost_model::auto_schedule(prog, target, top.max(1)))
        .collect();

    if json {
        let payload = serde_json::json!({
            "source": spec,
            "target": {
                "id": target.id,
                "name": target.name,
                "arch": target.arch.as_str(),
                "sm_count": target.sm_count,
                "hbm_bw_gbs": target.hbm_bw_gbs,
                "max_smem_per_block": target.max_smem_per_block,
                "pdl_overlap": target.pdl_overlap,
            },
            "kernels": reports,
        });
        println!("{}", serde_json::to_string_pretty(&payload)?);
        return Ok(());
    }

    println!(
        "Laminar Analytical Auto-Scheduler | target={} ({}, {} SMs, {:.1} GB/s, smem={} KiB, features={})",
        target.id,
        target.arch.as_str(),
        target.sm_count,
        target.hbm_bw_gbs,
        target.max_smem_per_block / 1024,
        target.feature_summary(),
    );
    for report in &reports {
        println!();
        print!("{}", report.format_summary());
    }
    Ok(())
}

fn run_coopt(
    model_spec: &str,
    target: &TargetSpec,
    batch: usize,
    seq_len: usize,
    context_len: usize,
    json: bool,
) -> anyhow::Result<()> {
    let report = if graph::model_config_preset(model_spec).is_some() {
        graph::coopt_model_preset(model_spec, target, batch, seq_len, context_len)?
    } else {
        let path = Path::new(model_spec);
        ensure!(
            path.exists(),
            "unknown model preset or missing config path {model_spec:?}; built-in presets: {}",
            graph::MODEL_PRESET_NAMES.join(", ")
        );
        let cfg = ModelConfig::load(path)?;
        graph::coopt_model_config(&cfg, target, batch, seq_len, context_len)?
    };

    if json {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else {
        print!("{}", report.formatted_summary());
    }
    Ok(())
}

fn run_compile_model(
    model_spec: &str,
    target: &TargetSpec,
    opts: graph::CompileModelOptions,
    out_dir: Option<&Path>,
    emit_rust: Option<&Path>,
    struct_name: &str,
    json: bool,
) -> anyhow::Result<()> {
    let plan = if graph::model_config_preset(model_spec).is_some() {
        graph::compile_model_preset(model_spec, target, opts)?
    } else {
        let path = Path::new(model_spec);
        ensure!(
            path.exists(),
            "unknown model preset or missing config path {model_spec:?}; built-in presets: {}",
            graph::MODEL_PRESET_NAMES.join(", ")
        );
        let cfg = ModelConfig::load(path)?;
        graph::compile_model_config(&cfg, target, opts)?
    };

    if let Some(dir) = out_dir {
        let bundle_struct = if emit_rust.is_none() {
            Some(struct_name)
        } else {
            None
        };
        plan.write_bundle(dir, bundle_struct)?;
        eprintln!(
            "wrote compiled model bundle to {} ({} unique kernels, {} steps, {} weight rules)",
            dir.display(),
            plan.unique_kernels,
            plan.steps.len(),
            plan.weight_layout.entries.len(),
        );
    }

    if let Some(rust_path) = emit_rust {
        let rust_src = plan.emit_rust_module(struct_name);
        if let Some(parent) = rust_path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)
                .with_context(|| format!("creating parent directory {}", parent.display()))?;
        }
        fs::write(rust_path, rust_src)
            .with_context(|| format!("writing Rust model dispatch to {}", rust_path.display()))?;
        eprintln!(
            "wrote Rust model dispatch module to {}",
            rust_path.display()
        );
    }

    if json {
        println!("{}", plan.to_json_pretty()?);
    } else {
        print!("{}", plan.formatted_summary());
    }
    Ok(())
}

fn run_doctor(json: bool) -> anyhow::Result<()> {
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
    clippy::too_many_arguments,
    reason = "CLI handler wiring all compile-graph and training flags directly."
)]
fn run_compile_graph(
    graph_path: &Path,
    target: &TargetSpec,
    batch: usize,
    seq_len: usize,
    out_dir: Option<&Path>,
    struct_name: &str,
    train_loss: Option<u32>,
    optimizer: &str,
    lr: f32,
    weight_decay: f32,
    grad_clip: Option<f32>,
    checkpointing: &str,
    offload: &str,
    spans_path: Option<&Path>,
    json: bool,
) -> anyhow::Result<()> {
    let raw = fs::read_to_string(graph_path)
        .with_context(|| format!("reading graph JSON {}", graph_path.display()))?;
    let model_graph: graph::ModelGraph = serde_json::from_str(&raw)
        .with_context(|| format!("parsing ModelGraph JSON {}", graph_path.display()))?;
    model_graph.validate()?;

    if let Some(loss_id_raw) = train_loss {
        let mut cfg = match optimizer.to_ascii_lowercase().as_str() {
            "adamw" => graph::TrainConfig::adamw(lr).weight_decay(weight_decay),
            "sgd" => graph::TrainConfig::sgd(lr).weight_decay(weight_decay),
            "none" | "grads" | "grads-only" => graph::TrainConfig::grads_only(),
            other => bail!("unknown optimizer {other:?}; expected adamw, sgd, or none"),
        }
        .shape(batch, seq_len);
        if let Some(clip) = grad_clip {
            cfg = cfg.grad_clip(clip);
        }
        cfg = cfg.checkpointing(match checkpointing.to_ascii_lowercase().as_str() {
            "none" => graph::CheckpointPolicy::None,
            "explicit" => graph::CheckpointPolicy::Explicit,
            "every-layer" => graph::CheckpointPolicy::EveryLayer,
            "auto-vram" => graph::CheckpointPolicy::AutoVram,
            other => bail!(
                "unknown checkpointing policy {other:?}; expected none, explicit, every-layer, or auto-vram"
            ),
        });
        cfg = cfg.optimizer_offload(match offload.to_ascii_lowercase().as_str() {
            "device-only" => graph::OffloadPolicy::DeviceOnly,
            "host-pinned" => graph::OffloadPolicy::HostPinned,
            "auto" => graph::OffloadPolicy::Auto,
            other => {
                bail!(
                    "unknown offload policy {other:?}; expected device-only, host-pinned, or auto"
                )
            }
        });
        if let Some(sp) = spans_path {
            let sraw = fs::read_to_string(sp)
                .with_context(|| format!("reading checkpoint spans {}", sp.display()))?;
            cfg.checkpoint_spans = serde_json::from_str(&sraw)?;
        }

        let training = graph::build_training_graph(
            &model_graph,
            graph::TensorId(loss_id_raw),
            &cfg,
            Some(target),
        )?;
        let opts = graph::CompileModelOptions {
            batch,
            seq_len,
            ..graph::CompileModelOptions::default()
        };
        let compiled = graph::compile_model_graph(&training.graph, target, opts)?;
        if let Some(dir) = out_dir {
            compiled.write_bundle(dir, Some(struct_name))?;
            fs::write(
                dir.join("training_plan.json"),
                serde_json::to_string_pretty(&training)?,
            )?;
        }
        let bundle = laminar_core::CompiledTrainingPlan { training, compiled };
        if json {
            println!("{}", serde_json::to_string_pretty(&bundle)?);
        } else {
            print!("{}", bundle.compiled.formatted_summary());
            println!(
                "  training  : trainable={} ({} elems), frozen={} ({} elems), opt_tier={}, recomputed_spans={}",
                bundle.training.trainable_param_count,
                bundle.training.trainable_param_elems,
                bundle.training.frozen_param_count,
                bundle.training.frozen_param_elems,
                bundle.training.optimizer_state_tier,
                bundle.training.recomputed_spans.len(),
            );
        }
    } else {
        let opts = graph::CompileModelOptions {
            batch,
            seq_len,
            ..graph::CompileModelOptions::default()
        };
        let plan = graph::compile_model_graph(&model_graph, target, opts)?;
        if let Some(dir) = out_dir {
            plan.write_bundle(dir, Some(struct_name))?;
        }
        if json {
            println!("{}", plan.to_json_pretty()?);
        } else {
            print!("{}", plan.formatted_summary());
        }
    }
    Ok(())
}

#[derive(serde::Deserialize)]
struct CliEvalInputs {
    batch: usize,
    seq_len: usize,
    #[serde(default)]
    f32_inputs: BTreeMap<u32, Vec<f32>>,
    #[serde(default)]
    u32_inputs: BTreeMap<u32, Vec<u32>>,
    #[serde(default)]
    weights: BTreeMap<String, Vec<f32>>,
    #[serde(default)]
    optimizer_states: BTreeMap<String, Vec<f32>>,
}

#[derive(serde::Serialize)]
struct CliEvalOutputs {
    f32_outputs: BTreeMap<u32, Vec<f32>>,
    u32_outputs: BTreeMap<u32, Vec<u32>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    grad_check: Option<laminar_core::GradCheckReport>,
}

#[expect(
    clippy::too_many_lines,
    reason = "CLI eval-graph driver supporting CPU execution and central finite-difference gradcheck."
)]
fn run_eval_graph(
    graph_path: &Path,
    inputs_path: &Path,
    check_grad_loss: Option<u32>,
    eps: f32,
) -> anyhow::Result<()> {
    let raw = fs::read_to_string(graph_path)
        .with_context(|| format!("reading graph JSON {}", graph_path.display()))?;
    let mut model_graph: graph::ModelGraph = serde_json::from_str(&raw)?;
    model_graph.validate()?;

    let in_raw = fs::read_to_string(inputs_path)
        .with_context(|| format!("reading inputs JSON {}", inputs_path.display()))?;
    let cli_in: CliEvalInputs = serde_json::from_str(&in_raw)?;

    let mut inputs = graph::GraphInputs {
        batch: cli_in.batch,
        seq_len: cli_in.seq_len,
        tensors: std::collections::HashMap::new(),
        weights: cli_in.weights.into_iter().collect(),
        optimizer_states: cli_in.optimizer_states.into_iter().collect(),
    };
    for (id, data) in cli_in.f32_inputs {
        inputs
            .tensors
            .insert(graph::TensorId(id), graph::TensorData::F32(data));
    }
    for (id, data) in cli_in.u32_inputs {
        inputs
            .tensors
            .insert(graph::TensorId(id), graph::TensorData::U32(data));
    }

    let grad_check = if let Some(loss_raw) = check_grad_loss {
        let loss_id = graph::TensorId(loss_raw);
        let cfg = graph::TrainConfig::grads_only().shape(inputs.batch, inputs.seq_len);
        let mut train_res = graph::build_training_graph(&model_graph, loss_id, &cfg, None)?;
        for desc in &mut train_res.graph.tensors {
            if !matches!(
                desc.dtype,
                graph::DType::U8
                    | graph::DType::U16
                    | graph::DType::U32
                    | graph::DType::I32
                    | graph::DType::I64
                    | graph::DType::U64
            ) {
                desc.dtype = graph::DType::F32;
            }
        }
        let train_plan = graph::plan_memory(&train_res.graph, inputs.batch, inputs.seq_len, 0)?;
        let mut backend = graph::ReferenceCpuBackend::new();
        let analytic_out =
            graph::GraphBackend::execute(&mut backend, &train_res.graph, &train_plan, &inputs)?;

        let mut fwd_eval = model_graph.clone();
        fwd_eval.mark_output(loss_id);
        for desc in &mut fwd_eval.tensors {
            if !matches!(
                desc.dtype,
                graph::DType::U8
                    | graph::DType::U16
                    | graph::DType::U32
                    | graph::DType::I32
                    | graph::DType::I64
                    | graph::DType::U64
            ) {
                desc.dtype = graph::DType::F32;
            }
        }
        let fwd_plan = graph::plan_memory(&fwd_eval, inputs.batch, inputs.seq_len, 0)?;
        let mut max_abs_err = 0.0_f64;
        let mut max_rel_err = 0.0_f64;
        let mut checked_elems = 0usize;
        let mut per_param = BTreeMap::new();
        let mut passed = true;

        for (key, &grad_id) in &train_res.param_grads {
            let analytic = analytic_out
                .tensors
                .get(&grad_id)
                .with_context(|| format!("missing grad output for {key:?}"))?
                .as_f32()?;
            let base_w = inputs
                .weights
                .get(key)
                .with_context(|| format!("missing weight {key:?}"))?;
            let mut p_abs = 0.0_f64;
            let mut p_rel = 0.0_f64;
            let mut perturbed = inputs.clone();
            for i in 0..base_w.len() {
                perturbed.weights.get_mut(key).expect("present")[i] = base_w[i] + eps;
                let lp =
                    graph::GraphBackend::execute(&mut backend, &fwd_eval, &fwd_plan, &perturbed)?
                        .tensors
                        .get(&loss_id)
                        .context("missing loss")?
                        .as_f32()?[0];
                perturbed.weights.get_mut(key).expect("present")[i] = base_w[i] - eps;
                let lm =
                    graph::GraphBackend::execute(&mut backend, &fwd_eval, &fwd_plan, &perturbed)?
                        .tensors
                        .get(&loss_id)
                        .context("missing loss")?
                        .as_f32()?[0];
                perturbed.weights.get_mut(key).expect("present")[i] = base_w[i];
                let num = f64::from(lp - lm) / (2.0 * f64::from(eps));
                let a = f64::from(analytic[i]);
                let ae = (a - num).abs();
                let re = ae / num.abs().max(a.abs()).max(1e-8);
                p_abs = p_abs.max(ae);
                p_rel = p_rel.max(re);
                if ae > 1e-2 + 2e-2 * num.abs().max(a.abs()) {
                    passed = false;
                }
                checked_elems += 1;
            }
            max_abs_err = max_abs_err.max(p_abs);
            max_rel_err = max_rel_err.max(p_rel);
            per_param.insert(key.clone(), (p_abs, p_rel));
        }

        Some(laminar_core::GradCheckReport {
            max_abs_err,
            max_rel_err,
            per_param,
            checked_elems,
            passed,
        })
    } else {
        None
    };

    for desc in &mut model_graph.tensors {
        if !matches!(
            desc.dtype,
            graph::DType::U32 | graph::DType::I32 | graph::DType::U64
        ) {
            desc.dtype = graph::DType::F32;
        }
    }
    let plan = graph::plan_memory(&model_graph, inputs.batch, inputs.seq_len, 0)?;
    let mut backend = graph::ReferenceCpuBackend::new();
    let out = graph::GraphBackend::execute(&mut backend, &model_graph, &plan, &inputs)?;
    let mut f32_outputs = BTreeMap::new();
    let mut u32_outputs = BTreeMap::new();
    for (tid, val) in out.tensors {
        match val {
            graph::TensorData::F32(v) => {
                f32_outputs.insert(tid.0, v);
            }
            graph::TensorData::U32(v) => {
                u32_outputs.insert(tid.0, v);
            }
            graph::TensorData::I32(_) => {}
        }
    }
    println!(
        "{}",
        serde_json::to_string_pretty(&CliEvalOutputs {
            f32_outputs,
            u32_outputs,
            grad_check,
        })?
    );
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
            &[],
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
                "stdlib/tunable_demo.lam",
                "--kernel",
                "demo_k",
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
                "stdlib/qwen4_decode.lam",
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
    op quant_gemv(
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
                "stdlib/generic_attention.lam",
                "--target",
                "rtx5090",
                "--kernel",
                "generic_gqa_decode_shared_kv",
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
        run_auto_schedule(&stdlib, "qwen4_nvfp4_gemv_k2048", &rtx5090, None, 3, false)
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
                "qwen4_nvfp4_gemv_k2048",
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
                "qwen4_hc_down_splitk_fp8_rows",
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
            Some("qwen4_hc_down_splitk_fp8_rows")
        );
        assert_eq!(
            args.get_one::<TargetArch>("arch"),
            Some(&TargetArch::CudaSm120a)
        );
        assert!(args.get_flag("audit"));
        assert!(args.get_flag("emit_ptx"));
        assert!(args.get_flag("json"));

        let stdlib = KernelStdlib::with_builtins();
        let prog = load_program(&stdlib, "qwen4_hc_down_splitk_fp8_rows", None)
            .expect("embedded qwen4 suite kernel must resolve without --stdlib");
        assert_eq!(prog.name, "qwen4_hc_down_splitk_fp8_rows");

        // Unsupported arch (e.g. CPU) must be rejected cleanly before compilation.
        let err = run_jit(
            &stdlib,
            "qwen4_hc_down_splitk_fp8_rows",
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
            "siphon_rmsnorm_f32",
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
        .expect("Metal jit should succeed for metal_decode stdlib kernel");
        assert!(dir.path().join("siphon_rmsnorm_f32.metal").is_file());
    }
}
