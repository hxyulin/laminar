//! Graph planning (`graph`), quantization/offload solving (`solve`, `coopt`),
//! full-model compilation (`compile-model`, `compile-graph`), CPU graph evaluation (`eval-graph`),
//! and analytical schedule search (`auto-schedule`).

use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
};

use anyhow::{Context as _, bail, ensure};
use clap::{Arg, ArgAction, Command, ValueHint, value_parser};
use laminar_core::{ModelConfig, TargetSpec, cost_model, dsl::KernelStdlib, graph};

use super::{load_programs_for_inspect, stdlib_arg};

#[expect(
    clippy::too_many_lines,
    reason = "Declarative clap CLI specification for compile-graph and training flags."
)]
pub(crate) fn compile_graph_command() -> Command {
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

pub(crate) fn eval_graph_command() -> Command {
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

pub(crate) fn auto_schedule_command() -> Command {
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

pub(crate) fn coopt_command() -> Command {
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

pub(crate) fn compile_model_command() -> Command {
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

#[expect(
    clippy::too_many_lines,
    reason = "Declarative clap CLI options for laminar solve."
)]
pub(crate) fn solve_command() -> Command {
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

pub(crate) fn graph_command() -> Command {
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

#[derive(Clone, Copy)]
pub(crate) struct GraphPlanOptions {
    pub(crate) backend: graph::BackendProfile,
    pub(crate) batch: usize,
    pub(crate) seq_len: usize,
    pub(crate) kv_len: usize,
    pub(crate) offload_experts: usize,
    pub(crate) json: bool,
}

pub(crate) fn run_graph(path: &Path, opts: GraphPlanOptions) -> anyhow::Result<()> {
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

pub(crate) struct SolveCliOptions {
    pub(crate) target: TargetSpec,
    pub(crate) vram_budget_gib: Option<f64>,
    pub(crate) batch: usize,
    pub(crate) context_len: usize,
    pub(crate) top: usize,
    pub(crate) allow_dual_bus: bool,
    pub(crate) allow_mtp: bool,
    pub(crate) safety_margin_gib: f64,
    pub(crate) weights_format: Option<String>,
    pub(crate) experts_format: Option<String>,
    pub(crate) lm_head_format: Option<String>,
    pub(crate) json: bool,
}

pub(crate) fn resolve_model_profile(spec: &str) -> anyhow::Result<graph::ModelMemoryProfile> {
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

pub(crate) fn run_solve(model_spec: &str, opts: SolveCliOptions) -> anyhow::Result<()> {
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

pub(crate) fn run_auto_schedule(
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

pub(crate) fn run_coopt(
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

pub(crate) fn run_compile_model(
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

#[expect(
    clippy::too_many_arguments,
    reason = "CLI handler wiring all compile-graph and training flags directly."
)]
pub(crate) fn run_compile_graph(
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
pub(crate) struct CliEvalInputs {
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
pub(crate) struct CliEvalOutputs {
    f32_outputs: BTreeMap<u32, Vec<f32>>,
    u32_outputs: BTreeMap<u32, Vec<u32>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    grad_check: Option<laminar_core::GradCheckReport>,
}

#[expect(
    clippy::too_many_lines,
    reason = "CLI eval-graph driver supporting CPU execution and central finite-difference gradcheck."
)]
pub(crate) fn run_eval_graph(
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
