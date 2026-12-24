//! End-to-end generic model compiler (`ModelGraph` -> `CompiledModelPlan`).
//!
//! Combines:
//! 1. Executable graph co-optimization rewrites ([`super::coopt::apply_coopt_rewrites`]:
//!    horizontal `Q+K+V` / `in_proj_qkvz+in_proj_ab` packing, vertical `Gate+Up+SiLU` /
//!    `Add+RmsNorm` / `RmsNorm+Quant` / `Conv1d+Gdn` / `Router+TopK` / `Linear+ResidualAdd`,
//!    and concurrent `StreamId` overlap groups).
//! 2. Static activation arena planning ([`super::planner::plan_memory`]).
//! 3. Declarative [`WeightLayoutPlan`] mapping Hugging Face safetensors keys to target
//!    [`BlockQuantSpec`] formats, SOA scale metadata, and concat/pairing repack rules.
//! 4. Deduplicated node-to-[`KernelProgram`] lowering tuned via [`crate::cost_model::auto_schedule_with_context`],
//!    yielding a complete [`LaminarManifest`], emitted backend sources, and a typed Rust
//!    dispatch + execution-plan module.

use std::{
    collections::{BTreeMap, BTreeSet, HashMap},
    fmt::Write as _,
    fs,
    path::Path,
};

use anyhow::{Context as _, bail, ensure};
use serde::{Deserialize, Serialize};

use crate::{
    ModelConfig,
    cost_model::{
        CostContext, apply_tune_point, auto_schedule_with_context,
        estimate_kernel_cost_with_context,
    },
    dsl::{
        BlockQuantSpec, DispatchKey, EpilogueOp, KernelBody, KernelProgram, LaminarManifest,
        LoadPolicy, ManifestEntry, MmaInst, OccupancyContract, PdlPolicy, PdlTrigger,
        QuantEncoding, ReduceScope, ScaleDType, TargetArch, TileSchedule, TuneValue, sha256_hex,
    },
    target::TargetSpec,
};

use super::{
    coopt::{
        CoOptReport, CoOptRewriteSummary, DEFAULT_COOPT_CONTEXT_LEN, apply_coopt_rewrites,
        build_graph_for_coopt, coopt_graph,
    },
    ir::{
        BufferKind, DEFAULT_BUFFER_ALIGN, DType, ExecTarget, MemoryTier, ModelGraph, Node, NodeId,
        OpKind, PointwiseOp, PointwiseStep, StreamId, TensorId,
    },
    planner::{MemoryPlan, plan_memory},
    solver::{MODEL_PRESET_NAMES, model_config_preset},
    state::{ModelStateContract, analyze_state_contract, verify_state_agreement},
};

/// Repack / concatenation rule telling Siphon's generic safetensors loader how to construct
/// one runtime weight buffer from one or more Hugging Face checkpoint tensors.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum WeightTransform {
    /// Load a single checkpoint tensor directly (with optional block quantization to `target_quant`).
    Direct,
    /// Concatenate multiple sibling projection matrices row-wise (`dim = 0`), e.g. `Q+K+V` or
    /// `in_proj_qkvz+in_proj_ab` for [`OpKind::FusedHorizontalLinear`].
    ConcatRows {
        /// Output row count contributed by each source tensor in `hf_sources` order.
        row_splits: Vec<usize>,
    },
    /// Pair `gate_proj` and `up_proj` matrices for [`OpKind::FusedGateUpSilu`].
    PairGateUp {
        /// Intermediate FFN dimension per projection matrix.
        intermediate_size: usize,
    },
    /// Stack routed MoE expert tensors into a contiguous `[num_experts, ...]` pool.
    StackExperts {
        /// Number of physical routed experts.
        num_experts: usize,
    },
}

/// Companion block-scale buffer metadata for quantized weights (`NVFP4`, `Q4G64`, `Q4G32`, `MXFP8`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CompanionScaleLayout {
    /// Scale element representation (`fp8_e4m3`, `ue8m0`, `f16`, `f16_scale_bias`, etc.).
    pub scale_dtype: ScaleDType,
    /// Number of payload elements per block scale group.
    pub group_size: u32,
    /// Total byte size of the companion scale buffer.
    pub scale_bytes: usize,
    /// Whether scales are stored in a separate SOA buffer rather than interleaved inline.
    pub soa_scales: bool,
    /// Whether a per-tensor/per-row F32 global outer scale accompanies the block scales (`NVFP4`).
    pub has_global_scale: bool,
}

/// Declarative loader rule for one logical runtime weight tensor in [`WeightLayoutPlan`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WeightLayoutEntry {
    /// Logical runtime weight buffer identifier referenced by [`TensorBinding::weight_entry`].
    pub logical_name: String,
    /// Optional physical decoder layer index (`None` for embeddings / final norm / lm_head).
    pub layer: Option<usize>,
    /// Graph [`TensorId`]s consolidated into this runtime weight entry.
    pub tensor_ids: Vec<TensorId>,
    /// Ordered Hugging Face safetensors tensor key(s) feeding this buffer.
    pub hf_sources: Vec<String>,
    /// Concatenation / pairing / stacking transformation applied at load time.
    pub transform: WeightTransform,
    /// Target block-quantized or dense storage specification.
    pub target_quant: BlockQuantSpec,
    /// Logical element shape of the consolidated weight tensor.
    pub shape: Vec<usize>,
    /// Total runtime storage bytes (payload + companion block scales).
    pub storage_bytes: usize,
    /// Physical memory tier placement (`vram`, `unified`, `host-pinned`, etc.).
    pub placement: MemoryTier,
    /// Companion scale buffer metadata for block-quantized formats (`None` for dense formats).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub companion_scales: Option<CompanionScaleLayout>,
}

/// Complete declarative weight loading, concatenation, and quantization plan for a compiled model.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WeightLayoutPlan {
    /// Target preset ID (`metal-m5-max`, `rtx5090`, etc.).
    pub target_id: String,
    /// Target lowering architecture.
    pub target_arch: TargetArch,
    /// Default target quantization spec for dense linear weights on this target.
    pub default_weight_quant: BlockQuantSpec,
    /// Total storage bytes across all weight entries (payload + block scales).
    pub total_weight_bytes: usize,
    /// Ordered per-weight loading and repack rules.
    pub entries: Vec<WeightLayoutEntry>,
}

/// Concrete tensor binding attached to a [`CompiledStep`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TensorBinding {
    /// Compacted [`TensorId`] in the rewritten graph.
    pub tensor_id: TensorId,
    /// Human-readable tensor name.
    pub name: String,
    /// Buffer lifetime class.
    pub kind: BufferKind,
    /// Tensor storage dtype.
    pub dtype: DType,
    /// Resolved static byte size at `(batch, seq_len)`.
    pub byte_size: usize,
    /// Static byte offset inside [`MemoryPlan::arena`] when `kind == BufferKind::Activation`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub arena_offset: Option<usize>,
    /// Matching [`WeightLayoutEntry::logical_name`] when `kind == BufferKind::Weight`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub weight_entry: Option<String>,
}

/// One executable dispatch step in a [`CompiledModelPlan`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CompiledStep {
    /// 0-based topological execution step index.
    pub step_index: usize,
    /// Rewritten graph [`NodeId`].
    pub node_id: NodeId,
    /// Human-readable operator instance label.
    pub label: String,
    /// Canonical or fused [`OpKind`] name.
    pub op_kind: String,
    /// Optional physical decoder layer index.
    pub layer: Option<usize>,
    /// Assigned logical execution stream (`s0` main, `s3` concurrent, etc.).
    pub stream: StreamId,
    /// Streams that must be synchronized before this step executes (fork-join barrier).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub wait_streams: Vec<StreamId>,
    /// Device vs CPU-SIMD offload placement.
    pub exec_target: ExecTarget,
    /// Kernel identifier matching [`LaminarManifest::entries`] (or `"builtin::<op>"` for
    /// lightweight host/runtime primitives).
    pub kernel_name: String,
    /// `true` if `kernel_name` resolves to a compiled artifact in [`CompiledModelPlan::manifest`].
    pub is_compiled_kernel: bool,
    /// Launch grid `[x, y, z]` returned by the backend lowerer.
    pub launch_grid: [u32; 3],
    /// Launch block/threadgroup dimensions `[x, y, z]`.
    pub launch_block: [u32; 3],
    /// Dynamic shared/threadgroup memory requirement in bytes.
    pub smem_bytes: usize,
    /// Ordered input tensor bindings.
    pub inputs: Vec<TensorBinding>,
    /// Ordered output tensor bindings.
    pub outputs: Vec<TensorBinding>,
    /// Analytical latency estimate in microseconds.
    pub predicted_us: f64,
    /// Analytical effective bandwidth in GB/s.
    pub predicted_bw_gbs: f64,
}

/// Options controlling end-to-end model compilation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CompileModelOptions {
    /// Active batch size (`1` for single-stream decode).
    pub batch: usize,
    /// Sequence length per step (`1` for decode, `> 1` for prefill/verify).
    pub seq_len: usize,
    /// Active KV-cache context length in tokens.
    pub context_len: usize,
    /// Activation arena byte alignment (power of two; `0` uses [`DEFAULT_BUFFER_ALIGN`]).
    pub arena_align: usize,
    /// Whether to run `auto_schedule` on every unique lowered kernel (default `true`).
    pub auto_tune_schedules: bool,
}

impl Default for CompileModelOptions {
    fn default() -> Self {
        Self {
            batch: 1,
            seq_len: 1,
            context_len: DEFAULT_COOPT_CONTEXT_LEN,
            arena_align: DEFAULT_BUFFER_ALIGN,
            auto_tune_schedules: true,
        }
    }
}

/// Complete, executable end-to-end compiled model plan produced by `laminar compile-model`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompiledModelPlan {
    /// Compiled plan schema version (`1`).
    pub schema_version: u32,
    /// Laminar compiler version.
    pub laminar_version: String,
    /// Model identifier.
    pub model_name: String,
    /// Target hardware preset ID.
    pub target_id: String,
    /// Target lowering architecture.
    pub target_arch: TargetArch,
    /// Compiled batch size.
    pub batch: usize,
    /// Compiled sequence length per step.
    pub seq_len: usize,
    /// Compiled KV-cache context length.
    pub context_len: usize,
    /// Pre-rewrite whole-model analytical co-optimization report.
    pub coopt_report: CoOptReport,
    /// Concrete rewrites and concurrent stream groups applied to the graph.
    pub rewrite_summary: CoOptRewriteSummary,
    /// Static activation arena & weight/KV/state memory plan for the rewritten graph.
    pub memory_plan: MemoryPlan,
    /// Whole-model derived state contract (producer-keyed sharing, union retention, joint `R(S)`).
    #[serde(default)]
    pub state_contract: ModelStateContract,
    /// Declarative HF safetensors -> runtime weight concatenation & quantization layout plan.
    pub weight_layout: WeightLayoutPlan,
    /// Multi-kernel AOT manifest of all deduplicated, `auto_schedule`-tuned kernels.
    pub manifest: LaminarManifest,
    /// Number of deduplicated compiled kernels in `manifest`.
    pub unique_kernels: usize,
    /// Ordered executable forward-pass steps for the rewritten graph.
    pub steps: Vec<CompiledStep>,
    /// In-memory map of `artifact_path -> emitted source` written by [`Self::write_bundle`].
    #[serde(skip)]
    pub emitted_sources: BTreeMap<String, String>,
    /// Deduplicated, target-tuned [`KernelProgram`] definitions generated for this plan.
    #[serde(skip)]
    pub kernel_programs: Vec<KernelProgram>,
}

impl CompiledModelPlan {
    /// Canonical schema version for serialized `CompiledModelPlan` JSON.
    pub const SCHEMA_VERSION: u32 = 1;

    /// Renders all deduplicated, target-tuned kernels in this plan as canonical `.lam` source.
    #[must_use]
    pub fn to_lam(&self) -> String {
        crate::lang::format_lam_file(&self.kernel_programs)
    }

    /// Formats a concise human-readable summary suitable for `laminar compile-model` stdout.
    #[must_use]
    pub fn formatted_summary(&self) -> String {
        let mut out = String::new();
        let compiled_steps = self.steps.iter().filter(|s| s.is_compiled_kernel).count();
        let conc_steps = self
            .steps
            .iter()
            .filter(|s| s.stream == StreamId::CONCURRENT)
            .count();
        let _ = writeln!(
            out,
            "Laminar CompiledModelPlan: {} @ {} [{}]",
            self.model_name, self.target_id, self.target_arch
        );
        let _ = writeln!(
            out,
            "  workload  : batch={}, seq_len={}, context={}",
            self.batch, self.seq_len, self.context_len
        );
        let _ = writeln!(
            out,
            "  rewrites  : {} -> {} nodes (vertical={}, horizontal={}, concurrent_groups={}, concurrent_steps={conc_steps})",
            self.rewrite_summary.original_nodes,
            self.rewrite_summary.rewritten_nodes,
            self.rewrite_summary.vertical_fusions,
            self.rewrite_summary.horizontal_packings,
            self.rewrite_summary.concurrent_groups.len(),
        );
        let _ = writeln!(
            out,
            "  kernels   : {} unique compiled kernels covering {compiled_steps}/{} steps",
            self.unique_kernels,
            self.steps.len()
        );
        let _ = writeln!(
            out,
            "  weights   : {} layout entries ({:.2} GiB total, default={})",
            self.weight_layout.entries.len(),
            (self.weight_layout.total_weight_bytes as f64) / (1024.0 * 1024.0 * 1024.0),
            self.weight_layout.default_weight_quant
        );
        let _ = writeln!(
            out,
            "  arena     : {:.2} MiB packed / {:.2} MiB naive ({:.1}x reuse)",
            (self.memory_plan.arena_bytes as f64) / (1024.0 * 1024.0),
            (self.memory_plan.naive_bytes as f64) / (1024.0 * 1024.0),
            self.memory_plan.reuse_ratio
        );
        let _ = writeln!(
            out,
            "  co-opt    : {:.2} -> {:.2} ms/tok ({:.1} -> {:.1} tok/s, {:.2}x predicted speedup)",
            self.coopt_report.baseline_ms_per_tok,
            self.coopt_report.cooptimized_ms_per_tok,
            self.coopt_report.baseline_tok_s,
            self.coopt_report.cooptimized_tok_s,
            self.coopt_report.predicted_speedup,
        );
        out
    }

    /// Serializes this compiled plan (excluding raw source strings) to pretty-printed JSON.
    pub fn to_json_pretty(&self) -> anyhow::Result<String> {
        serde_json::to_string_pretty(self).context("serializing CompiledModelPlan to JSON")
    }

    /// Emits a self-contained, `clippy::pedantic`-clean Rust dispatch + weight-layout +
    /// execution-plan module ready for inclusion in Siphon.
    #[must_use]
    #[expect(
        clippy::too_many_lines,
        reason = "Emits complete typed Rust module containing dispatch table, weight layout rules, and execution steps."
    )]
    pub fn emit_rust_module(&self, struct_name: &str) -> String {
        let mut out = self.manifest.emit_rust_dispatch_table(struct_name);
        let base_ident = sanitize_pascal_ident(struct_name);
        let plan_ident = if base_ident.ends_with("Plan") {
            base_ident
        } else {
            format!("{base_ident}Plan")
        };

        out.push('\n');
        out.push_str(
            "/// Static declarative weight-loading rule generated from `WeightLayoutPlan`.\n",
        );
        out.push_str("#[derive(Debug, Clone, Copy, PartialEq, Eq)]\n");
        out.push_str("pub struct StaticWeightRule {\n");
        out.push_str("    /// Logical runtime weight buffer name.\n");
        out.push_str("    pub logical_name: &'static str,\n");
        out.push_str("    /// Hugging Face safetensors source tensor key(s).\n");
        out.push_str("    pub hf_sources: &'static [&'static str],\n");
        out.push_str("    /// Transform kind (`\"direct\"`, `\"concat_rows\"`, `\"pair_gate_up\"`, `\"stack_experts\"`).\n");
        out.push_str("    pub transform: &'static str,\n");
        out.push_str("    /// Target quantization format (`\"nvfp4\"`, `\"q4_g64\"`, `\"fp8_e4m3\"`, `\"bf16\"`, etc.).\n");
        out.push_str("    pub quant_format: &'static str,\n");
        out.push_str("    /// Quantization group size (`1` for ungrouped formats).\n");
        out.push_str("    pub group_size: u32,\n");
        out.push_str("    /// Runtime storage footprint in bytes (payload + scales).\n");
        out.push_str("    pub storage_bytes: usize,\n");
        out.push_str("    /// Target memory tier placement (`\"vram\"`, `\"unified\"`, etc.).\n");
        out.push_str("    pub placement: &'static str,\n");
        out.push_str("}\n\n");

        out.push_str(
            "/// Static forward-pass execution step generated from `CompiledModelPlan`.\n",
        );
        out.push_str("#[derive(Debug, Clone, Copy, PartialEq, Eq)]\n");
        out.push_str("pub struct StaticExecStep {\n");
        out.push_str("    /// Topological step index.\n");
        out.push_str("    pub step_index: usize,\n");
        out.push_str("    /// Human-readable graph node label.\n");
        out.push_str("    pub label: &'static str,\n");
        out.push_str("    /// Canonical or fused operator kind.\n");
        out.push_str("    pub op_kind: &'static str,\n");
        out.push_str("    /// Logical execution stream ID (`0` = main, `3` = concurrent).\n");
        out.push_str("    pub stream_id: u8,\n");
        out.push_str("    /// Bitmask of stream IDs to synchronize before dispatch.\n");
        out.push_str("    pub wait_stream_mask: u16,\n");
        out.push_str("    /// Compiled kernel name (in `ENTRIES`) or `\"builtin::<op>\"`.\n");
        out.push_str("    pub kernel_name: &'static str,\n");
        out.push_str("    /// Whether `kernel_name` resolves to a compiled manifest artifact.\n");
        out.push_str("    pub is_compiled_kernel: bool,\n");
        out.push_str("    /// Static launch grid `[x, y, z]`.\n");
        out.push_str("    pub launch_grid: [u32; 3],\n");
        out.push_str("    /// Static launch block/threadgroup `[x, y, z]`.\n");
        out.push_str("    pub launch_block: [u32; 3],\n");
        out.push_str("    /// Dynamic shared/threadgroup memory bytes.\n");
        out.push_str("    pub smem_bytes: usize,\n");
        out.push_str("}\n\n");

        let _ = writeln!(
            out,
            "/// Compiled model execution plan, arena budget, and weight layout for `{}` @ `{}`.",
            self.model_name, self.target_id
        );
        out.push_str("#[derive(Debug, Clone, Copy, Default)]\n");
        let _ = writeln!(out, "pub struct {plan_ident};\n");
        let _ = writeln!(out, "impl {plan_ident} {{");
        let _ = writeln!(
            out,
            "    /// Model identifier.\n    pub const MODEL_NAME: &'static str = {:?};",
            self.model_name
        );
        let _ = writeln!(
            out,
            "    /// Target hardware preset ID.\n    pub const TARGET_ID: &'static str = {:?};",
            self.target_id
        );
        let _ = writeln!(
            out,
            "    /// Target lowering architecture.\n    pub const TARGET_ARCH: &'static str = {:?};",
            self.target_arch.as_str()
        );
        let _ = writeln!(
            out,
            "    /// Packed activation arena size in bytes.\n    pub const ARENA_BYTES: usize = {};",
            self.memory_plan.arena_bytes
        );
        let _ = writeln!(
            out,
            "    /// Total weight footprint in bytes.\n    pub const TOTAL_WEIGHT_BYTES: usize = {};",
            self.weight_layout.total_weight_bytes
        );
        let _ = writeln!(
            out,
            "    /// Number of scheduled concurrent fork-join groups.\n    pub const CONCURRENT_GROUP_COUNT: usize = {};\n",
            self.rewrite_summary.concurrent_groups.len()
        );

        out.push_str("    /// Declarative Hugging Face safetensors weight loading rules.\n");
        out.push_str("    pub const WEIGHT_LAYOUT: &'static [StaticWeightRule] = &[\n");
        for entry in &self.weight_layout.entries {
            let transform_label = match entry.transform {
                WeightTransform::Direct => "direct",
                WeightTransform::ConcatRows { .. } => "concat_rows",
                WeightTransform::PairGateUp { .. } => "pair_gate_up",
                WeightTransform::StackExperts { .. } => "stack_experts",
            };
            let sources_lit: Vec<String> =
                entry.hf_sources.iter().map(|s| format!("{s:?}")).collect();
            out.push_str("        StaticWeightRule {\n");
            let _ = writeln!(out, "            logical_name: {:?},", entry.logical_name);
            let _ = writeln!(
                out,
                "            hf_sources: &[{}],",
                sources_lit.join(", ")
            );
            let _ = writeln!(out, "            transform: {transform_label:?},");
            let _ = writeln!(
                out,
                "            quant_format: {:?},",
                entry.target_quant.canonical_name()
            );
            let _ = writeln!(
                out,
                "            group_size: {},",
                entry.target_quant.group_size
            );
            let _ = writeln!(out, "            storage_bytes: {},", entry.storage_bytes);
            let _ = writeln!(out, "            placement: {:?},", entry.placement.label());
            out.push_str("        },\n");
        }
        out.push_str("    ];\n\n");

        out.push_str("    /// Topologically ordered executable forward-pass steps.\n");
        out.push_str("    pub const STEPS: &'static [StaticExecStep] = &[\n");
        for step in &self.steps {
            let mut wait_mask = 0u16;
            for ws in &step.wait_streams {
                if ws.0 < 16 {
                    wait_mask |= 1u16 << ws.0;
                }
            }
            out.push_str("        StaticExecStep {\n");
            let _ = writeln!(out, "            step_index: {},", step.step_index);
            let _ = writeln!(out, "            label: {:?},", step.label);
            let _ = writeln!(out, "            op_kind: {:?},", step.op_kind);
            let _ = writeln!(out, "            stream_id: {},", step.stream.0);
            let _ = writeln!(out, "            wait_stream_mask: {wait_mask},");
            let _ = writeln!(out, "            kernel_name: {:?},", step.kernel_name);
            let _ = writeln!(
                out,
                "            is_compiled_kernel: {},",
                step.is_compiled_kernel
            );
            let _ = writeln!(out, "            launch_grid: {:?},", step.launch_grid);
            let _ = writeln!(out, "            launch_block: {:?},", step.launch_block);
            let _ = writeln!(out, "            smem_bytes: {},", step.smem_bytes);
            out.push_str("        },\n");
        }
        out.push_str("    ];\n");
        out.push_str("}\n");
        out
    }

    /// Writes the full compiled bundle to `out_dir`:
    /// - Emitted kernel sources under `<out_dir>/<artifact_path>`
    /// - `<out_dir>/manifest.json` ([`LaminarManifest`])
    /// - `<out_dir>/model_plan.json` ([`CompiledModelPlan`])
    /// - `<out_dir>/weight_layout.json` ([`WeightLayoutPlan`])
    /// - Optional `<out_dir>/model_dispatch.rs` when `rust_struct_name` is `Some`.
    pub fn write_bundle(
        &self,
        out_dir: &Path,
        rust_struct_name: Option<&str>,
    ) -> anyhow::Result<()> {
        fs::create_dir_all(out_dir)
            .with_context(|| format!("creating bundle output directory {}", out_dir.display()))?;

        for (rel_path, src) in &self.emitted_sources {
            let full = out_dir.join(rel_path);
            if let Some(parent) = full.parent() {
                fs::create_dir_all(parent)
                    .with_context(|| format!("creating directory {}", parent.display()))?;
            }
            fs::write(&full, src)
                .with_context(|| format!("writing emitted kernel {}", full.display()))?;
        }

        let manifest_json = self.manifest.to_json_pretty()?;
        fs::write(out_dir.join("manifest.json"), manifest_json)
            .with_context(|| format!("writing {}/manifest.json", out_dir.display()))?;

        let plan_json = self.to_json_pretty()?;
        fs::write(out_dir.join("model_plan.json"), plan_json)
            .with_context(|| format!("writing {}/model_plan.json", out_dir.display()))?;

        let weights_json = serde_json::to_string_pretty(&self.weight_layout)
            .context("serializing WeightLayoutPlan to JSON")?;
        fs::write(out_dir.join("weight_layout.json"), weights_json)
            .with_context(|| format!("writing {}/weight_layout.json", out_dir.display()))?;

        if let Some(struct_name) = rust_struct_name {
            let rust_src = self.emit_rust_module(struct_name);
            fs::write(out_dir.join("model_dispatch.rs"), rust_src)
                .with_context(|| format!("writing {}/model_dispatch.rs", out_dir.display()))?;
        }

        Ok(())
    }
}

/// Resolves the canonical [`BlockQuantSpec`] for a graph [`DType`] on `arch`.
///
/// Maps `DType::Int4` to affine `Q4G64` on Apple Metal, Vulkan, and CPU SIMD targets,
/// and preserves `NVFP4` / `MXFP8` / `FP8` / `BF16` / `F16` / `F32` across all targets.
#[must_use]
pub const fn block_quant_for_target(dtype: DType, arch: TargetArch) -> BlockQuantSpec {
    match dtype {
        DType::Nvfp4 => BlockQuantSpec::nvfp4(),
        DType::Mxfp8 => BlockQuantSpec::mxfp8(),
        DType::Int4 => match arch {
            TargetArch::Metal
            | TargetArch::RocmGfx1201
            | TargetArch::VulkanCoopMat
            | TargetArch::LevelZero
            | TargetArch::WebGpu
            | TargetArch::WebGl2
            | TargetArch::CpuNeon
            | TargetArch::CpuAvx2
            | TargetArch::CpuAvx512 => BlockQuantSpec::q4_g64(),
            TargetArch::CudaSm75
            | TargetArch::CudaSm80
            | TargetArch::CudaSm86
            | TargetArch::CudaSm89
            | TargetArch::CudaSm90a
            | TargetArch::CudaSm100a
            | TargetArch::CudaSm120a
            | TargetArch::CudaSm121a => BlockQuantSpec::q4_g32(),
        },
        DType::Fp8E4m3 => BlockQuantSpec::fp8(),
        DType::Int8 => BlockQuantSpec::int8(),
        DType::Bf16 => BlockQuantSpec::bf16(),
        DType::F16 => BlockQuantSpec::f16(),
        DType::F64
        | DType::F32
        | DType::U8
        | DType::U16
        | DType::I32
        | DType::U32
        | DType::I64
        | DType::U64 => BlockQuantSpec::f32(),
    }
}

/// Compiles a built-in model preset (`qwen4-35b-a3b`, `qwen27b`, `llama3-8b`, etc.) end-to-end
/// into a [`CompiledModelPlan`].
pub fn compile_model_preset(
    preset_name: &str,
    target: &TargetSpec,
    opts: CompileModelOptions,
) -> anyhow::Result<CompiledModelPlan> {
    let Some(cfg) = model_config_preset(preset_name) else {
        bail!(
            "unknown model preset {preset_name:?}; built-in presets: {}",
            MODEL_PRESET_NAMES.join(", ")
        );
    };
    let mut plan = compile_model_config(&cfg, target, opts)?;
    preset_name.clone_into(&mut plan.model_name);
    preset_name.clone_into(&mut plan.coopt_report.model_name);
    Ok(plan)
}

/// Compiles any Hugging Face [`ModelConfig`] into an executable [`CompiledModelPlan`] for `target`.
pub fn compile_model_config(
    cfg: &ModelConfig,
    target: &TargetSpec,
    opts: CompileModelOptions,
) -> anyhow::Result<CompiledModelPlan> {
    let graph = build_graph_for_coopt(cfg, target, opts.context_len)?;
    compile_model_graph(&graph, target, opts)
}

/// Compiles an existing [`ModelGraph`] end-to-end into a [`CompiledModelPlan`].
#[expect(
    clippy::too_many_lines,
    reason = "Orchestrates co-opt rewrites, memory planning, weight layout, kernel lowering/tuning, and manifest assembly."
)]
pub fn compile_model_graph(
    graph: &ModelGraph,
    target: &TargetSpec,
    opts: CompileModelOptions,
) -> anyhow::Result<CompiledModelPlan> {
    ensure!(opts.batch > 0, "batch must be >= 1");
    ensure!(opts.seq_len > 0, "seq_len must be >= 1");
    ensure!(opts.context_len > 0, "context_len must be >= 1");
    target.validate()?;

    let pre_state_contract = analyze_state_contract(graph);
    let coopt_report = coopt_graph(graph, target, opts.batch, opts.seq_len, opts.context_len)?;
    let rewrite = apply_coopt_rewrites(graph, target)?;
    let opt_graph = &rewrite.graph;
    let state_contract = analyze_state_contract(opt_graph);
    verify_state_agreement(&pre_state_contract, &state_contract)?;

    let memory_plan = plan_memory(opt_graph, opts.batch, opts.seq_len, opts.arena_align)?;
    let (weight_layout, weight_lookup) = build_weight_layout_plan(opt_graph, target);

    // Track producer stream for each tensor so join nodes record explicit wait_streams.
    let mut tensor_stream: HashMap<TensorId, StreamId> = HashMap::new();
    for node in &opt_graph.nodes {
        for &out_id in &node.outputs {
            tensor_stream.insert(out_id, node.stream);
        }
    }

    let cost_ctx = CostContext {
        batch: opts.batch,
        kv_len: opts.context_len,
        prefill_seq_len: opts.seq_len.max(1),
        metal_concurrent_encoder: target.arch == TargetArch::Metal
            && !rewrite.summary.concurrent_groups.is_empty(),
    };

    let backend_family = match target.arch {
        TargetArch::CudaSm75
        | TargetArch::CudaSm80
        | TargetArch::CudaSm86
        | TargetArch::CudaSm89
        | TargetArch::CudaSm90a
        | TargetArch::CudaSm100a
        | TargetArch::CudaSm120a
        | TargetArch::CudaSm121a => "cuda",
        TargetArch::Metal => "metal",
        TargetArch::RocmGfx1201 => "rocm",
        TargetArch::VulkanCoopMat => "vulkan",
        TargetArch::LevelZero => "level_zero",
        TargetArch::WebGpu => "webgpu",
        TargetArch::WebGl2 => "webgl2",
        TargetArch::CpuAvx512 | TargetArch::CpuAvx2 | TargetArch::CpuNeon => "cpu",
    };

    let mut manifest = LaminarManifest::new(vec![target.id.clone()]);
    let mut emitted_sources: BTreeMap<String, String> = BTreeMap::new();
    let mut kernel_programs: Vec<KernelProgram> = Vec::new();

    // Deduplicate lowered kernels by canonical signature key so multi-layer models compile once per unique op shape.
    #[expect(
        clippy::items_after_statements,
        reason = "Helper struct scoped locally to deduplicate lowered kernels within compile_model_graph."
    )]
    struct CachedKernel {
        kernel_name: String,
        launch_grid: [u32; 3],
        launch_block: [u32; 3],
        smem_bytes: usize,
        predicted_us: f64,
        predicted_bw_gbs: f64,
    }
    let mut kernel_cache: HashMap<String, CachedKernel> = HashMap::new();
    let mut companion_emitted: BTreeSet<String> = BTreeSet::new();
    let mut steps = Vec::with_capacity(opt_graph.nodes.len());

    for (step_idx, node) in opt_graph.nodes.iter().enumerate() {
        let mut wait_set: BTreeSet<StreamId> = BTreeSet::new();
        for &inp in &node.inputs {
            if let Some(&prod_stream) = tensor_stream.get(&inp)
                && prod_stream != node.stream
            {
                wait_set.insert(prod_stream);
            }
        }
        let wait_streams: Vec<StreamId> = wait_set.into_iter().collect();

        let lowered = lower_node_to_kernel(opt_graph, node, target, opts);
        let (
            kernel_name,
            is_compiled_kernel,
            launch_grid,
            launch_block,
            smem_bytes,
            predicted_us,
            predicted_bw_gbs,
        ) = if let Some((sig_key, base_prog, companions)) = lowered {
            let entry = if let Some(cached) = kernel_cache.get(&sig_key) {
                cached
            } else {
                let tuned =
                    tune_kernel_program(&base_prog, target, cost_ctx, opts.auto_tune_schedules);
                let est = estimate_kernel_cost_with_context(&tuned, target, cost_ctx);
                let emitted = tuned.emit(target.arch).with_context(|| {
                    format!(
                        "emitting compiled kernel `{}` for node `{}` on {}",
                        tuned.name, node.label, target.id
                    )
                })?;

                let stem = if emitted.entry_symbol == "main" {
                    tuned.name.as_str()
                } else {
                    emitted.entry_symbol.as_str()
                };
                let artifact_path = format!("{}/{}.{}", target.id, stem, emitted.file_ext);
                let sha256 = sha256_hex(emitted.source.as_bytes());
                let schedule = schedule_params_map(&tuned);

                manifest.entries.push(ManifestEntry {
                    kernel_name: tuned.name.clone(),
                    dispatch: DispatchKey::any_shape(target.arch.as_str(), "any"),
                    artifact_path: artifact_path.clone(),
                    sha256,
                    backend: backend_family.to_owned(),
                    schedule,
                    smem_bytes: emitted.dynamic_smem_bytes,
                    block_threads: tuned.schedule.block_threads,
                    min_blocks: tuned.schedule.occupancy.min_blocks_per_sm,
                });
                emitted_sources.insert(artifact_path, emitted.source);
                kernel_programs.push(tuned.clone());

                // Emit any companion kernels (e.g. stage-2 AttentionSplitReduce or MoE gate_up).
                for comp in companions {
                    if companion_emitted.insert(comp.name.clone()) {
                        let comp_tuned =
                            tune_kernel_program(&comp, target, cost_ctx, opts.auto_tune_schedules);
                        let comp_emitted = comp_tuned.emit(target.arch).with_context(|| {
                            format!(
                                "emitting companion kernel `{}` on {}",
                                comp_tuned.name, target.id
                            )
                        })?;
                        let comp_stem = if comp_emitted.entry_symbol == "main" {
                            comp_tuned.name.as_str()
                        } else {
                            comp_emitted.entry_symbol.as_str()
                        };
                        let comp_path =
                            format!("{}/{}.{}", target.id, comp_stem, comp_emitted.file_ext);
                        let comp_sha = sha256_hex(comp_emitted.source.as_bytes());
                        manifest.entries.push(ManifestEntry {
                            kernel_name: comp_tuned.name.clone(),
                            dispatch: DispatchKey::any_shape(target.arch.as_str(), "any"),
                            artifact_path: comp_path.clone(),
                            sha256: comp_sha,
                            backend: backend_family.to_owned(),
                            schedule: schedule_params_map(&comp_tuned),
                            smem_bytes: comp_emitted.dynamic_smem_bytes,
                            block_threads: comp_tuned.schedule.block_threads,
                            min_blocks: comp_tuned.schedule.occupancy.min_blocks_per_sm,
                        });
                        emitted_sources.insert(comp_path, comp_emitted.source);
                        kernel_programs.push(comp_tuned);
                    }
                }

                kernel_cache.insert(
                    sig_key.clone(),
                    CachedKernel {
                        kernel_name: tuned.name,
                        launch_grid: emitted.launch_grid,
                        launch_block: emitted.launch_block,
                        smem_bytes: emitted.dynamic_smem_bytes,
                        predicted_us: est.predicted_us,
                        predicted_bw_gbs: est.predicted_bw_gbs,
                    },
                );
                &kernel_cache[&sig_key]
            };
            (
                entry.kernel_name.clone(),
                true,
                entry.launch_grid,
                entry.launch_block,
                entry.smem_bytes,
                entry.predicted_us,
                entry.predicted_bw_gbs,
            )
        } else {
            let builtin = format!("builtin::{}", node.op.canonical_name().to_ascii_lowercase());
            (builtin, false, [1, 1, 1], [1, 1, 1], 0, 0.0, 0.0)
        };

        let make_binding = |tid: TensorId| -> TensorBinding {
            let desc = opt_graph.tensor(tid);
            let arena_offset = memory_plan.arena.get(tid).map(|a| a.offset);
            let byte_size = desc.shape.byte_size(desc.dtype, opts.batch, opts.seq_len);
            let weight_entry = weight_lookup.get(&tid).cloned();
            TensorBinding {
                tensor_id: tid,
                name: desc.name.clone(),
                kind: desc.kind,
                dtype: desc.dtype,
                byte_size,
                arena_offset,
                weight_entry,
            }
        };

        steps.push(CompiledStep {
            step_index: step_idx,
            node_id: node.id,
            label: node.label.clone(),
            op_kind: node.op.canonical_name().to_owned(),
            layer: node.layer,
            stream: node.stream,
            wait_streams,
            exec_target: node.op.exec_target(),
            kernel_name,
            is_compiled_kernel,
            launch_grid,
            launch_block,
            smem_bytes,
            inputs: node.inputs.iter().copied().map(make_binding).collect(),
            outputs: node.outputs.iter().copied().map(make_binding).collect(),
            predicted_us,
            predicted_bw_gbs,
        });
    }

    let unique_kernels = manifest.entries.len();

    Ok(CompiledModelPlan {
        schema_version: CompiledModelPlan::SCHEMA_VERSION,
        laminar_version: env!("CARGO_PKG_VERSION").to_owned(),
        model_name: opt_graph.name.clone(),
        target_id: target.id.clone(),
        target_arch: target.arch,
        batch: opts.batch,
        seq_len: opts.seq_len,
        context_len: opts.context_len,
        coopt_report,
        rewrite_summary: rewrite.summary,
        memory_plan,
        state_contract,
        weight_layout,
        manifest,
        unique_kernels,
        steps,
        emitted_sources,
        kernel_programs,
    })
}

#[expect(
    clippy::too_many_lines,
    reason = "Builds WeightLayoutPlan entries for all canonical and fused weight-bearing ops."
)]
fn build_weight_layout_plan(
    graph: &ModelGraph,
    target: &TargetSpec,
) -> (WeightLayoutPlan, HashMap<TensorId, String>) {
    let fallback_dtype = match target.arch {
        TargetArch::Metal
        | TargetArch::WebGpu
        | TargetArch::WebGl2
        | TargetArch::CpuAvx512
        | TargetArch::CpuAvx2
        | TargetArch::CpuNeon => DType::Int4,
        TargetArch::CudaSm120a | TargetArch::CudaSm121a | TargetArch::CudaSm100a => DType::Nvfp4,
        TargetArch::CudaSm90a
        | TargetArch::CudaSm89
        | TargetArch::RocmGfx1201
        | TargetArch::VulkanCoopMat
        | TargetArch::LevelZero => DType::Fp8E4m3,
        TargetArch::CudaSm86 | TargetArch::CudaSm80 | TargetArch::CudaSm75 => DType::Int8,
    };
    let default_dtype = graph
        .nodes
        .iter()
        .find_map(|n| match &n.op {
            OpKind::Linear { weight_dtype, .. }
            | OpKind::FusedHorizontalLinear { weight_dtype, .. }
            | OpKind::FusedGateUpSilu { weight_dtype, .. } => Some(*weight_dtype),
            _ => None,
        })
        .unwrap_or(fallback_dtype);
    let default_weight_quant = block_quant_for_target(default_dtype, target.arch);

    let mut entries: Vec<WeightLayoutEntry> = Vec::new();
    let mut covered: HashMap<TensorId, String> = HashMap::new();

    // 1. Capture composite weight transforms from fused graph nodes first.
    for node in &graph.nodes {
        match &node.op {
            OpKind::FusedHorizontalLinear {
                in_features,
                out_splits,
                weight_dtype,
            } => {
                let w_ids: Vec<TensorId> = node.inputs.iter().skip(1).copied().collect();
                if w_ids.is_empty() || w_ids.iter().any(|id| covered.contains_key(id)) {
                    continue;
                }
                let quant = block_quant_for_target(*weight_dtype, target.arch);
                let total_out: usize = out_splits.iter().sum();
                let elems = total_out.saturating_mul(*in_features);
                let storage_bytes = quant.bytes_for_elems(elems);
                let hf_sources: Vec<String> = w_ids
                    .iter()
                    .map(|&id| {
                        let d = graph.tensor(id);
                        d.weight_key.clone().unwrap_or_else(|| d.name.clone())
                    })
                    .collect();
                let logical_name = format!("{}.weight", node.label);
                let placement = effective_placement(graph.tensor(w_ids[0]).placement, target);
                for &id in &w_ids {
                    covered.insert(id, logical_name.clone());
                }
                entries.push(WeightLayoutEntry {
                    logical_name,
                    layer: node.layer,
                    tensor_ids: w_ids,
                    hf_sources,
                    transform: WeightTransform::ConcatRows {
                        row_splits: out_splits.clone(),
                    },
                    target_quant: quant,
                    shape: vec![total_out, *in_features],
                    storage_bytes,
                    placement,
                    companion_scales: companion_scales_for(quant, elems),
                });
            }
            OpKind::FusedGateUpSilu {
                in_features,
                intermediate_size,
                weight_dtype,
            } if node.inputs.len() >= 3 => {
                let (gw, uw) = (node.inputs[1], node.inputs[2]);
                if covered.contains_key(&gw) || covered.contains_key(&uw) {
                    continue;
                }
                let quant = block_quant_for_target(*weight_dtype, target.arch);
                let elems = 2usize
                    .saturating_mul(*intermediate_size)
                    .saturating_mul(*in_features);
                let storage_bytes = quant.bytes_for_elems(elems);
                let g_desc = graph.tensor(gw);
                let u_desc = graph.tensor(uw);
                let hf_sources = vec![
                    g_desc
                        .weight_key
                        .clone()
                        .unwrap_or_else(|| g_desc.name.clone()),
                    u_desc
                        .weight_key
                        .clone()
                        .unwrap_or_else(|| u_desc.name.clone()),
                ];
                let logical_name = format!("{}.gate_up.weight", node.label);
                let placement = effective_placement(g_desc.placement, target);
                covered.insert(gw, logical_name.clone());
                covered.insert(uw, logical_name.clone());
                entries.push(WeightLayoutEntry {
                    logical_name,
                    layer: node.layer,
                    tensor_ids: vec![gw, uw],
                    hf_sources,
                    transform: WeightTransform::PairGateUp {
                        intermediate_size: *intermediate_size,
                    },
                    target_quant: quant,
                    shape: vec![2 * *intermediate_size, *in_features],
                    storage_bytes,
                    placement,
                    companion_scales: companion_scales_for(quant, elems),
                });
            }
            OpKind::MoeExpertFfn {
                num_experts,
                weight_dtype,
                ..
            } if node.inputs.len() >= 4 => {
                let ew = node.inputs[3];
                if covered.contains_key(&ew) {
                    continue;
                }
                let desc = graph.tensor(ew);
                let quant = block_quant_for_target(*weight_dtype, target.arch);
                let shape = desc.shape.resolve(1, 1);
                let elems = desc.shape.numel(1, 1);
                let storage_bytes = quant.bytes_for_elems(elems);
                let logical_name = desc.name.clone();
                let hf_key = desc.weight_key.clone().unwrap_or_else(|| desc.name.clone());
                let placement = effective_placement(desc.placement, target);
                covered.insert(ew, logical_name.clone());
                entries.push(WeightLayoutEntry {
                    logical_name,
                    layer: node.layer,
                    tensor_ids: vec![ew],
                    hf_sources: vec![hf_key],
                    transform: WeightTransform::StackExperts {
                        num_experts: *num_experts,
                    },
                    target_quant: quant,
                    shape,
                    storage_bytes,
                    placement,
                    companion_scales: companion_scales_for(quant, elems),
                });
            }
            _ => {}
        }
    }

    // 2. Map remaining standalone weight tensors directly.
    let mut tensor_layer: HashMap<TensorId, Option<usize>> = HashMap::new();
    for node in &graph.nodes {
        for &inp in &node.inputs {
            tensor_layer.entry(inp).or_insert(node.layer);
        }
    }

    for desc in &graph.tensors {
        if desc.kind != BufferKind::Weight || covered.contains_key(&desc.id) {
            continue;
        }
        let quant = block_quant_for_target(desc.dtype, target.arch);
        let shape = desc.shape.resolve(1, 1);
        let elems = desc.shape.numel(1, 1);
        let storage_bytes = quant.bytes_for_elems(elems);
        let logical_name = desc.name.clone();
        let hf_key = desc.weight_key.clone().unwrap_or_else(|| desc.name.clone());
        let placement = effective_placement(desc.placement, target);
        covered.insert(desc.id, logical_name.clone());
        entries.push(WeightLayoutEntry {
            logical_name,
            layer: tensor_layer.get(&desc.id).copied().flatten(),
            tensor_ids: vec![desc.id],
            hf_sources: vec![hf_key],
            transform: WeightTransform::Direct,
            target_quant: quant,
            shape,
            storage_bytes,
            placement,
            companion_scales: companion_scales_for(quant, elems),
        });
    }

    let total_weight_bytes: usize = entries.iter().map(|e| e.storage_bytes).sum();
    (
        WeightLayoutPlan {
            target_id: target.id.clone(),
            target_arch: target.arch,
            default_weight_quant,
            total_weight_bytes,
            entries,
        },
        covered,
    )
}

const fn effective_placement(tier: MemoryTier, target: &TargetSpec) -> MemoryTier {
    if target.unified_memory && matches!(tier, MemoryTier::Vram) {
        MemoryTier::Unified
    } else {
        tier
    }
}

const fn companion_scales_for(quant: BlockQuantSpec, elems: usize) -> Option<CompanionScaleLayout> {
    let scale_bytes = quant.scale_bytes(elems);
    if scale_bytes == 0 {
        None
    } else {
        Some(CompanionScaleLayout {
            scale_dtype: quant.scale_dtype,
            group_size: quant.group_size,
            scale_bytes,
            soa_scales: quant.soa_scales,
            has_global_scale: quant.has_global_scale,
        })
    }
}

#[expect(
    clippy::too_many_lines,
    reason = "Selects target-tuned default TileSchedule across every KernelBody variant."
)]
fn default_schedule_for_body(body: &KernelBody, target: &TargetSpec) -> TileSchedule {
    let base = match body {
        KernelBody::Contract(_) => {
            let (threads, rows_per_warp, load_policy, stages, preload_stages) = match target.arch {
                TargetArch::Metal => (256, 2, LoadPolicy::CachedCa, 2, 1),
                TargetArch::CudaSm120a
                | TargetArch::CudaSm121a
                | TargetArch::CudaSm100a
                | TargetArch::CudaSm90a => (128, 2, LoadPolicy::EvictFirstL2, 2, 2),
                TargetArch::CudaSm89 | TargetArch::CudaSm86 | TargetArch::CudaSm80 => {
                    (128, 2, LoadPolicy::EvictFirstL2, 1, 1)
                }
                TargetArch::CudaSm75 => (128, 2, LoadPolicy::StreamingCs, 1, 0),
                TargetArch::RocmGfx1201
                | TargetArch::VulkanCoopMat
                | TargetArch::LevelZero
                | TargetArch::WebGpu
                | TargetArch::WebGl2 => (128, 2, LoadPolicy::CachedCa, 1, 0),
                TargetArch::CpuAvx512 | TargetArch::CpuAvx2 | TargetArch::CpuNeon => {
                    (64, 4, LoadPolicy::CachedCa, 1, 0)
                }
            };
            TileSchedule {
                block_threads: threads,
                rows_per_warp,
                tile_m: (threads / 32).max(1) * rows_per_warp,
                tile_n: 1,
                tile_k: 64,
                split_k: 1,
                vec_bytes: 16,
                unroll: 4,
                load_policy,
                stages,
                preload_stages,
                reduce_scope: ReduceScope::Warp,
                mma: MmaInst::None,
                staging: crate::dsl::StagingMode::Smem,
                k_reduce: crate::dsl::KReductionOrder::Default,
                l2_swizzle: crate::dsl::L2Swizzle::None,
                warp_spec: crate::dsl::WarpSpecialize::None,
                pdl: if target.pdl_overlap {
                    PdlPolicy {
                        enabled: true,
                        wait_after_preload: true,
                        trigger: PdlTrigger::BeforeEpilogue,
                    }
                } else {
                    PdlPolicy::disabled()
                },
                occupancy: OccupancyContract {
                    min_blocks_per_sm: 4,
                    max_registers: None,
                    max_spills: 0,
                    max_dynamic_smem: 0,
                    smem_carveout: None,
                },
                transforms: Vec::new(),
            }
        }
        KernelBody::TiledGemmDesc(_) => {
            let (threads, tm, tn, tk, mma, load_policy, stages) = match target.arch {
                TargetArch::CudaSm90a => (
                    256,
                    128,
                    128,
                    64,
                    MmaInst::CudaWgmmaSm90,
                    LoadPolicy::CpAsync,
                    3,
                ),
                TargetArch::CudaSm100a
                | TargetArch::CudaSm120a
                | TargetArch::CudaSm121a
                | TargetArch::CudaSm89
                | TargetArch::CudaSm86
                | TargetArch::CudaSm80 => (
                    128,
                    32,
                    32,
                    32,
                    MmaInst::CudaM16n8k16Bf16,
                    LoadPolicy::CpAsync,
                    2,
                ),
                TargetArch::CudaSm75 => (
                    128,
                    64,
                    64,
                    32,
                    MmaInst::CudaM16n8k8F16,
                    LoadPolicy::CachedCa,
                    2,
                ),
                TargetArch::Metal => (
                    128,
                    32,
                    32,
                    32,
                    MmaInst::MetalSimdgroup8x8,
                    LoadPolicy::CachedCa,
                    1,
                ),
                TargetArch::RocmGfx1201
                | TargetArch::VulkanCoopMat
                | TargetArch::LevelZero
                | TargetArch::WebGpu
                | TargetArch::WebGl2 => (
                    128,
                    16,
                    16,
                    16,
                    MmaInst::VulkanCoopMat16x16,
                    LoadPolicy::CachedCa,
                    1,
                ),
                TargetArch::CpuAvx512 | TargetArch::CpuAvx2 | TargetArch::CpuNeon => {
                    (64, 32, 32, 32, MmaInst::None, LoadPolicy::CachedCa, 1)
                }
            };
            TileSchedule {
                block_threads: threads,
                rows_per_warp: 1,
                tile_m: tm,
                tile_n: tn,
                tile_k: tk,
                split_k: 1,
                vec_bytes: 16,
                unroll: 2,
                load_policy,
                stages,
                preload_stages: 0,
                reduce_scope: ReduceScope::Block,
                mma,
                staging: crate::dsl::StagingMode::Smem,
                k_reduce: crate::dsl::KReductionOrder::Default,
                l2_swizzle: crate::dsl::L2Swizzle::None,
                warp_spec: crate::dsl::WarpSpecialize::None,
                pdl: PdlPolicy::disabled(),
                occupancy: OccupancyContract {
                    min_blocks_per_sm: 2,
                    max_registers: None,
                    max_spills: 0,
                    max_dynamic_smem: 0,
                    smem_carveout: None,
                },
                transforms: Vec::new(),
            }
        }
        KernelBody::BlockKernel(bk) if bk.scalar_source().is_some() => {
            let width = bk
                .scalar_source()
                .and_then(crate::dsl::ScalarKernelSpec::static_width)
                .unwrap_or(2048);
            TileSchedule {
                block_threads: 256,
                rows_per_warp: 1,
                tile_m: 1,
                tile_n: u32::try_from(width).unwrap_or(2048),
                tile_k: u32::try_from(width).unwrap_or(2048),
                split_k: 1,
                vec_bytes: 16,
                unroll: 4,
                load_policy: LoadPolicy::CachedCa,
                stages: 1,
                preload_stages: 0,
                reduce_scope: ReduceScope::Block,
                mma: MmaInst::None,
                staging: crate::dsl::StagingMode::Smem,
                k_reduce: crate::dsl::KReductionOrder::Default,
                l2_swizzle: crate::dsl::L2Swizzle::None,
                warp_spec: crate::dsl::WarpSpecialize::None,
                pdl: if target.pdl_overlap {
                    PdlPolicy {
                        enabled: true,
                        wait_after_preload: false,
                        trigger: PdlTrigger::AfterStore,
                    }
                } else {
                    PdlPolicy::disabled()
                },
                occupancy: OccupancyContract {
                    min_blocks_per_sm: 4,
                    max_registers: None,
                    max_spills: 0,
                    max_dynamic_smem: 0,
                    smem_carveout: None,
                },
                transforms: Vec::new(),
            }
        }
        _ => TileSchedule {
            block_threads: 128,
            rows_per_warp: 1,
            tile_m: 16,
            tile_n: 16,
            tile_k: 64,
            split_k: 1,
            vec_bytes: 16,
            unroll: 2,
            load_policy: LoadPolicy::CachedCa,
            stages: 1,
            preload_stages: 0,
            reduce_scope: ReduceScope::Warp,
            mma: MmaInst::None,
            staging: crate::dsl::StagingMode::Smem,
            k_reduce: crate::dsl::KReductionOrder::Default,
            l2_swizzle: crate::dsl::L2Swizzle::None,
            warp_spec: crate::dsl::WarpSpecialize::None,
            pdl: if target.pdl_overlap {
                PdlPolicy {
                    enabled: true,
                    wait_after_preload: false,
                    trigger: PdlTrigger::AfterStore,
                }
            } else {
                PdlPolicy::disabled()
            },
            occupancy: OccupancyContract {
                min_blocks_per_sm: 2,
                max_registers: None,
                max_spills: 0,
                max_dynamic_smem: 0,
                smem_carveout: None,
            },
            transforms: Vec::new(),
        },
    };
    base.adapt_for_arch(body, target.arch)
}

fn tune_kernel_program(
    program: &KernelProgram,
    target: &TargetSpec,
    cost_ctx: CostContext,
    enable_auto_schedule: bool,
) -> KernelProgram {
    let adapted = program.adapted_for(target.arch);
    if !enable_auto_schedule {
        return adapted;
    }
    let report = auto_schedule_with_context(&adapted, target, 1, cost_ctx);
    let Some(best) = report.candidates.first() else {
        return adapted;
    };
    let tuned = apply_tune_point(&adapted, &best.params, target).adapted_for(target.arch);
    if tuned.validate(target.arch).is_ok() {
        tuned
    } else {
        adapted
    }
}

const fn normalize_contract_weight_enc(enc: QuantEncoding) -> QuantEncoding {
    match enc {
        QuantEncoding::Int4G32 => QuantEncoding::Int4G64,
        other => other,
    }
}

#[expect(
    clippy::too_many_lines,
    reason = "Maps every canonical and fused ModelGraph OpKind to its generic KernelProgram(s)."
)]
fn lower_node_to_kernel(
    graph: &ModelGraph,
    node: &Node,
    target: &TargetSpec,
    opts: CompileModelOptions,
) -> Option<(String, KernelProgram, Vec<KernelProgram>)> {
    let m_tok = opts.batch.saturating_mul(opts.seq_len).max(1);
    let act_enc = QuantEncoding::Bf16;
    let out_enc = QuantEncoding::Bf16;

    let make_prog = |name: String, body: KernelBody, epilogue: Vec<EpilogueOp>, desc: String| {
        let schedule = default_schedule_for_body(&body, target);
        KernelProgram {
            name,
            entry_symbol: None,
            body,
            schedule,
            epilogue,
            tune_space: None,
            description: desc,
        }
    };

    match &node.op {
        OpKind::Linear {
            in_features,
            out_features,
            weight_dtype,
            ..
        } => {
            let w_enc = normalize_contract_weight_enc(
                block_quant_for_target(*weight_dtype, target.arch).to_quant_encoding(),
            );
            let epilogue = if w_enc.has_outer_scale() {
                vec![EpilogueOp::ScaleOuter]
            } else {
                Vec::new()
            };
            if m_tok > 4 {
                let name = format!(
                    "gemm_{}_m{}_n{}_k{}",
                    w_enc.short_name(),
                    m_tok,
                    out_features,
                    in_features
                );
                let body = KernelBody::TiledGemmDesc(crate::dsl::TiledGemmSpec {
                    m: m_tok,
                    n: *out_features,
                    k: *in_features,
                    bm: 64,
                    bn: 64,
                    bk: 32,
                    weight_enc: w_enc,
                    act_enc,
                    out_enc,
                    stages: 2,
                    swizzle: crate::dsl::TiledGemmSwizzle::None,
                    output_fusion: crate::dsl::OutputFusion::Single,
                    trans_a: false,
                    trans_b: true,
                    accumulate: false,
                    interleaved_scales: false,
                    scalar_outer_scale: false,
                    u32_dims: false,
                    strided_io: false,
                    extra_params: Vec::new(),
                    epilogue: None,
                });
                Some((
                    name.clone(),
                    make_prog(
                        name,
                        body,
                        epilogue,
                        format!("Generic tiled GEMM [{m_tok}x{out_features}x{in_features}]"),
                    ),
                    Vec::new(),
                ))
            } else {
                let name = format!(
                    "gemv_{}_m{}_k{}",
                    w_enc.short_name(),
                    out_features,
                    in_features
                );
                let body = KernelBody::Contract(crate::dsl::ContractSpec {
                    geometry: crate::dsl::ContractGeometry::DenseGemv {
                        m: *out_features,
                        k: *in_features,
                    },
                    weight_enc: w_enc,
                    act_enc,
                    out_enc,
                    round_expert: None,
                    extra_params: Vec::new(),
                    epilogue: None,
                });
                Some((
                    name.clone(),
                    make_prog(
                        name,
                        body,
                        epilogue,
                        format!("Generic quantized GEMV [{out_features}x{in_features}]"),
                    ),
                    Vec::new(),
                ))
            }
        }
        OpKind::FusedLinearAdd {
            in_features,
            out_features,
            weight_dtype,
        } => {
            let w_enc = normalize_contract_weight_enc(
                block_quant_for_target(*weight_dtype, target.arch).to_quant_encoding(),
            );
            let mut epilogue = Vec::new();
            if w_enc.has_outer_scale() {
                epilogue.push(EpilogueOp::ScaleOuter);
            }
            epilogue.push(EpilogueOp::AddResidual);
            if m_tok > 4 {
                let name = format!(
                    "gemm_add_{}_m{}_n{}_k{}",
                    w_enc.short_name(),
                    m_tok,
                    out_features,
                    in_features
                );
                let body = KernelBody::TiledGemmDesc(crate::dsl::TiledGemmSpec {
                    m: m_tok,
                    n: *out_features,
                    k: *in_features,
                    bm: 64,
                    bn: 64,
                    bk: 32,
                    weight_enc: w_enc,
                    act_enc,
                    out_enc,
                    stages: 2,
                    swizzle: crate::dsl::TiledGemmSwizzle::None,
                    output_fusion: crate::dsl::OutputFusion::Single,
                    trans_a: false,
                    trans_b: true,
                    accumulate: false,
                    interleaved_scales: false,
                    scalar_outer_scale: false,
                    u32_dims: false,
                    strided_io: false,
                    extra_params: Vec::new(),
                    epilogue: None,
                });
                Some((
                    name.clone(),
                    make_prog(
                        name,
                        body,
                        epilogue,
                        format!("Fused GEMM+ResidualAdd [{m_tok}x{out_features}x{in_features}]"),
                    ),
                    Vec::new(),
                ))
            } else {
                let name = format!(
                    "gemv_add_{}_m{}_k{}",
                    w_enc.short_name(),
                    out_features,
                    in_features
                );
                let body = KernelBody::Contract(crate::dsl::ContractSpec {
                    geometry: crate::dsl::ContractGeometry::DenseGemv {
                        m: *out_features,
                        k: *in_features,
                    },
                    weight_enc: w_enc,
                    act_enc,
                    out_enc,
                    round_expert: None,
                    extra_params: Vec::new(),
                    epilogue: None,
                });
                Some((
                    name.clone(),
                    make_prog(
                        name,
                        body,
                        epilogue,
                        format!("Fused GEMV+ResidualAdd [{out_features}x{in_features}]"),
                    ),
                    Vec::new(),
                ))
            }
        }
        OpKind::FusedHorizontalLinear {
            in_features,
            out_splits,
            weight_dtype,
        } => {
            let total_out: usize = out_splits.iter().sum();
            let w_enc = normalize_contract_weight_enc(
                block_quant_for_target(*weight_dtype, target.arch).to_quant_encoding(),
            );
            let epilogue = if w_enc.has_outer_scale() {
                vec![EpilogueOp::ScaleOuter]
            } else {
                Vec::new()
            };
            if m_tok > 4 {
                let name = format!(
                    "packed_gemm_{}_m{}_n{}_k{}",
                    w_enc.short_name(),
                    m_tok,
                    total_out,
                    in_features
                );
                let body = KernelBody::TiledGemmDesc(crate::dsl::TiledGemmSpec {
                    m: m_tok,
                    n: total_out,
                    k: *in_features,
                    bm: 64,
                    bn: 64,
                    bk: 32,
                    weight_enc: w_enc,
                    act_enc,
                    out_enc,
                    stages: 2,
                    swizzle: crate::dsl::TiledGemmSwizzle::None,
                    output_fusion: crate::dsl::OutputFusion::Single,
                    trans_a: false,
                    trans_b: true,
                    accumulate: false,
                    interleaved_scales: false,
                    scalar_outer_scale: false,
                    u32_dims: false,
                    strided_io: false,
                    extra_params: Vec::new(),
                    epilogue: None,
                });
                Some((
                    name.clone(),
                    make_prog(
                        name,
                        body,
                        epilogue,
                        format!("Horizontally packed GEMM [{m_tok}x{total_out}x{in_features}]"),
                    ),
                    Vec::new(),
                ))
            } else {
                let name = format!(
                    "packed_gemv_{}_m{}_k{}",
                    w_enc.short_name(),
                    total_out,
                    in_features
                );
                let body = KernelBody::Contract(crate::dsl::ContractSpec {
                    geometry: crate::dsl::ContractGeometry::DenseGemv {
                        m: total_out,
                        k: *in_features,
                    },
                    weight_enc: w_enc,
                    act_enc,
                    out_enc,
                    round_expert: None,
                    extra_params: Vec::new(),
                    epilogue: None,
                });
                Some((
                    name.clone(),
                    make_prog(
                        name,
                        body,
                        epilogue,
                        format!("Horizontally packed GEMV [{total_out}x{in_features}]"),
                    ),
                    Vec::new(),
                ))
            }
        }
        OpKind::FusedGateUpSilu {
            in_features,
            intermediate_size,
            weight_dtype,
        } => {
            let w_enc = normalize_contract_weight_enc(
                block_quant_for_target(*weight_dtype, target.arch).to_quant_encoding(),
            );
            let name = format!(
                "swiglu_{}_h{}_i{}",
                w_enc.short_name(),
                in_features,
                intermediate_size
            );
            let body = KernelBody::Contract(crate::dsl::ContractSpec {
                geometry: crate::dsl::ContractGeometry::GroupedMoeGateUp {
                    hidden: *in_features,
                    intermediate: *intermediate_size,
                    top_k: 1,
                },
                weight_enc: w_enc,
                act_enc,
                out_enc,
                round_expert: None,
                extra_params: Vec::new(),
                epilogue: None,
            });
            Some((
                name.clone(),
                make_prog(
                    name,
                    body,
                    vec![EpilogueOp::SiluMulGate],
                    format!("Fused Gate+Up+SiLU [{in_features} -> {intermediate_size}]"),
                ),
                Vec::new(),
            ))
        }
        OpKind::RmsNorm {
            eps: _,
            one_plus_weight,
        } => {
            let hidden = node
                .outputs
                .first()
                .map_or(2048, |&id| graph.tensor(id).shape.numel(1, 1));
            let name = format!(
                "rmsnorm_{}_h{}",
                if *one_plus_weight { "1pw" } else { "std" },
                hidden
            );
            let body = KernelBody::from_scalar_spec_default(
                &name,
                crate::dsl::ScalarKernelSpec::rms_norm(*one_plus_weight, false, act_enc, act_enc),
            );
            Some((
                name.clone(),
                make_prog(name, body, Vec::new(), format!("RMSNorm H={hidden}")),
                Vec::new(),
            ))
        }
        OpKind::FusedAddRmsNorm {
            eps: _,
            one_plus_weight,
        } => {
            let hidden = node
                .outputs
                .first()
                .map_or(2048, |&id| graph.tensor(id).shape.numel(1, 1));
            let name = format!(
                "fused_add_rmsnorm_{}_h{}",
                if *one_plus_weight { "1pw" } else { "std" },
                hidden
            );
            let body = KernelBody::from_scalar_spec_default(
                &name,
                crate::dsl::ScalarKernelSpec::rms_norm(*one_plus_weight, true, act_enc, act_enc),
            );
            Some((
                name.clone(),
                make_prog(
                    name,
                    body,
                    Vec::new(),
                    format!("Fused Add+RMSNorm H={hidden}"),
                ),
                Vec::new(),
            ))
        }
        OpKind::FusedRmsNormQuant {
            eps: _,
            one_plus_weight,
            dst_dtype,
        } => {
            let hidden = node
                .outputs
                .first()
                .map_or(2048, |&id| graph.tensor(id).shape.numel(1, 1));
            let dst_enc = block_quant_for_target(*dst_dtype, target.arch).to_quant_encoding();
            let name = format!(
                "fused_rmsnorm_quant_{}_{}_h{}",
                if *one_plus_weight { "1pw" } else { "std" },
                dst_enc.short_name(),
                hidden
            );
            let body = KernelBody::from_scalar_spec_default(
                &name,
                crate::dsl::ScalarKernelSpec::rms_norm(*one_plus_weight, false, act_enc, dst_enc),
            );
            Some((
                name.clone(),
                make_prog(
                    name,
                    body,
                    Vec::new(),
                    format!("Fused RMSNorm+Quant({dst_enc}) H={hidden}"),
                ),
                Vec::new(),
            ))
        }
        OpKind::Conv1d {
            channels,
            kernel_size,
            ..
        } => {
            let name = format!("conv1d_c{channels}_k{kernel_size}");
            let body = KernelBody::Scan(crate::dsl::ScanSpec::causal_conv1d(
                *channels,
                *kernel_size,
                true,
                act_enc,
            ));
            Some((
                name.clone(),
                make_prog(
                    name,
                    body,
                    Vec::new(),
                    format!("Causal Conv1d C={channels}, K={kernel_size}"),
                ),
                Vec::new(),
            ))
        }
        OpKind::GdnRecurrent {
            num_key_heads,
            num_value_heads,
            head_dim,
            state_dtype,
        } => {
            let st_enc = block_quant_for_target(*state_dtype, target.arch).to_quant_encoding();
            let name = format!(
                "gdn_step_{num_key_heads}k_{num_value_heads}v_d{head_dim}_{}",
                st_enc.short_name()
            );
            let body = KernelBody::Scan(crate::dsl::ScanSpec::delta_rule(*num_value_heads, st_enc));
            Some((
                name.clone(),
                make_prog(
                    name,
                    body,
                    Vec::new(),
                    format!("GDN recurrent step {num_key_heads}K/{num_value_heads}V d={head_dim}"),
                ),
                Vec::new(),
            ))
        }
        OpKind::FusedConv1dGdn {
            channels,
            kernel_size,
            num_key_heads,
            num_value_heads,
            head_dim,
            state_dtype,
        } => {
            let st_enc = block_quant_for_target(*state_dtype, target.arch).to_quant_encoding();
            let name = format!(
                "fused_conv_gdn_{num_key_heads}k_{num_value_heads}v_d{head_dim}_{}",
                st_enc.short_name()
            );
            let body = KernelBody::Scan(crate::dsl::ScanSpec::delta_rule(*num_value_heads, st_enc));
            let conv_companion = make_prog(
                format!("conv1d_prologue_c{channels}_k{kernel_size}"),
                KernelBody::Scan(crate::dsl::ScanSpec::causal_conv1d(
                    *channels,
                    *kernel_size,
                    true,
                    act_enc,
                )),
                Vec::new(),
                format!("Companion Conv1d+SiLU C={channels}, K={kernel_size}"),
            );
            Some((
                name.clone(),
                make_prog(
                    name,
                    body,
                    Vec::new(),
                    format!("Fused Conv1d+GDN {num_key_heads}K/{num_value_heads}V d={head_dim}"),
                ),
                vec![conv_companion],
            ))
        }
        OpKind::Rope {
            head_dim,
            rope_theta,
            partial_rotary_dim,
            ..
        } => {
            let q_elems = node
                .outputs
                .first()
                .map_or(*head_dim, |&id| graph.tensor(id).shape.numel(1, 1));
            let k_elems = node
                .outputs
                .get(1)
                .map_or(*head_dim, |&id| graph.tensor(id).shape.numel(1, 1));
            let num_q_heads = (q_elems / (*head_dim).max(1)).max(1);
            let num_kv_heads = (k_elems / (*head_dim).max(1)).max(1).min(num_q_heads);
            let rot_dim = partial_rotary_dim.unwrap_or(*head_dim).min(*head_dim);
            let name = format!("rope_kv_{num_q_heads}q_{num_kv_heads}kv_d{head_dim}_r{rot_dim}");
            let body = KernelBody::from_scalar_spec_default(
                &name,
                crate::dsl::ScalarKernelSpec::rope_qknorm_kv_write(
                    *head_dim,
                    rot_dim,
                    *rope_theta as f32,
                    false,
                    false,
                    QuantEncoding::Fp8E4m3,
                ),
            );
            Some((
                name.clone(),
                make_prog(
                    name,
                    body,
                    Vec::new(),
                    format!("RoPE + KV write {num_q_heads}Q/{num_kv_heads}KV d={head_dim}"),
                ),
                Vec::new(),
            ))
        }
        OpKind::Sdpa {
            num_q_heads,
            num_kv_heads,
            head_dim,
            causal,
            sliding_window,
            kv_dtype,
            varlen,
        } => {
            let kv_enc = block_quant_for_target(*kv_dtype, target.arch).to_quant_encoding();
            if opts.seq_len > 1 {
                let name = format!("attn_prefill_{num_q_heads}q_{num_kv_heads}kv_d{head_dim}");
                let _ = (causal, varlen);
                let body = KernelBody::AttentionDesc(crate::dsl::AttentionSpec {
                    op: crate::dsl::AttentionOp::GqaAttn,
                    kv_enc: act_enc,
                    pos_enc: crate::dsl::PosEncKind::None,
                    mask: if sliding_window.is_some() {
                        crate::dsl::AttentionMaskKind::SlidingWindow
                    } else {
                        crate::dsl::AttentionMaskKind::Causal
                    },
                    qk_norm: crate::dsl::QkNormKind::None,
                    output_gate: crate::dsl::OutputGateKind::None,
                    batch_mode: crate::dsl::AttentionBatchMode::SingleSlot,
                    head_dim: *head_dim,
                    num_q_heads: *num_q_heads,
                    num_kv_heads: *num_kv_heads,
                    num_splits: 1,
                    params: Vec::new(),
                });
                Some((
                    name.clone(),
                    make_prog(
                        name,
                        body,
                        Vec::new(),
                        format!(
                            "Tiled FlashAttention prefill {num_q_heads}Q/{num_kv_heads}KV d={head_dim}"
                        ),
                    ),
                    Vec::new(),
                ))
            } else {
                let split_kv = (target.sm_count as usize)
                    .div_ceil((*num_kv_heads).max(1))
                    .clamp(4, 32)
                    .next_power_of_two()
                    .min(32);
                let name = format!(
                    "attn_decode_{num_q_heads}q_{num_kv_heads}kv_d{head_dim}_{}_sk{split_kv}",
                    kv_enc.short_name()
                );
                let body = KernelBody::AttentionDesc(crate::dsl::AttentionSpec {
                    op: crate::dsl::AttentionOp::GqaSplitk,
                    kv_enc,
                    pos_enc: crate::dsl::PosEncKind::None,
                    mask: if sliding_window.is_some() {
                        crate::dsl::AttentionMaskKind::SlidingWindow
                    } else {
                        crate::dsl::AttentionMaskKind::Causal
                    },
                    qk_norm: crate::dsl::QkNormKind::None,
                    output_gate: crate::dsl::OutputGateKind::None,
                    batch_mode: crate::dsl::AttentionBatchMode::SingleSlot,
                    head_dim: *head_dim,
                    num_q_heads: *num_q_heads,
                    num_kv_heads: *num_kv_heads,
                    num_splits: split_kv,
                    params: Vec::new(),
                });
                let reduce_comp = make_prog(
                    format!("attn_split_reduce_{num_q_heads}q_d{head_dim}_sk{split_kv}"),
                    KernelBody::AttentionDesc(crate::dsl::AttentionSpec {
                        op: crate::dsl::AttentionOp::SplitkReduce,
                        kv_enc: out_enc,
                        pos_enc: crate::dsl::PosEncKind::None,
                        mask: crate::dsl::AttentionMaskKind::Causal,
                        qk_norm: crate::dsl::QkNormKind::None,
                        output_gate: crate::dsl::OutputGateKind::None,
                        batch_mode: crate::dsl::AttentionBatchMode::SingleSlot,
                        head_dim: *head_dim,
                        num_q_heads: *num_q_heads,
                        num_kv_heads: *num_kv_heads,
                        num_splits: split_kv,
                        params: Vec::new(),
                    }),
                    Vec::new(),
                    format!("FlashDecoding stage-2 split-KV reduce {num_q_heads}Q d={head_dim}"),
                );
                Some((
                    name.clone(),
                    make_prog(
                        name,
                        body,
                        Vec::new(),
                        format!(
                            "FlashDecoding GQA decode {num_q_heads}Q/{num_kv_heads}KV d={head_dim}"
                        ),
                    ),
                    vec![reduce_comp],
                ))
            }
        }
        OpKind::Qsa {
            num_q_heads,
            num_kv_heads,
            head_dim,
            kv_dtype,
            ..
        } => {
            let kv_enc = block_quant_for_target(*kv_dtype, target.arch).to_quant_encoding();
            let split_kv = 16usize;
            let name = format!(
                "qsa_decode_{num_q_heads}q_{num_kv_heads}kv_d{head_dim}_{}",
                kv_enc.short_name()
            );
            let body = KernelBody::AttentionDesc(crate::dsl::AttentionSpec {
                op: crate::dsl::AttentionOp::GqaSplitk,
                kv_enc,
                pos_enc: crate::dsl::PosEncKind::None,
                mask: crate::dsl::AttentionMaskKind::Causal,
                qk_norm: crate::dsl::QkNormKind::None,
                output_gate: crate::dsl::OutputGateKind::SigmoidGate,
                batch_mode: crate::dsl::AttentionBatchMode::SingleSlot,
                head_dim: *head_dim,
                num_q_heads: *num_q_heads,
                num_kv_heads: *num_kv_heads,
                num_splits: split_kv,
                params: Vec::new(),
            });
            let reduce_comp = make_prog(
                format!("qsa_split_reduce_{num_q_heads}q_d{head_dim}_sk{split_kv}"),
                KernelBody::AttentionDesc(crate::dsl::AttentionSpec {
                    op: crate::dsl::AttentionOp::SplitkReduce,
                    kv_enc: out_enc,
                    pos_enc: crate::dsl::PosEncKind::None,
                    mask: crate::dsl::AttentionMaskKind::Causal,
                    qk_norm: crate::dsl::QkNormKind::None,
                    output_gate: crate::dsl::OutputGateKind::SigmoidGate,
                    batch_mode: crate::dsl::AttentionBatchMode::SingleSlot,
                    head_dim: *head_dim,
                    num_q_heads: *num_q_heads,
                    num_kv_heads: *num_kv_heads,
                    num_splits: split_kv,
                    params: Vec::new(),
                }),
                Vec::new(),
                format!("QSA stage-2 split-KV reduce {num_q_heads}Q d={head_dim}"),
            );
            Some((
                name.clone(),
                make_prog(
                    name,
                    body,
                    Vec::new(),
                    format!("QSA sparse attention decode {num_q_heads}Q/{num_kv_heads}KV"),
                ),
                vec![reduce_comp],
            ))
        }
        OpKind::MoeRoute { num_experts, .. } | OpKind::FusedRouterTopK { num_experts, .. } => {
            let hidden = node
                .inputs
                .first()
                .map_or(2048, |&id| graph.tensor(id).shape.numel(1, 1));
            let name = format!("router_topk_e{num_experts}_h{hidden}");
            let body = KernelBody::Contract(crate::dsl::ContractSpec {
                geometry: crate::dsl::ContractGeometry::DenseGemv {
                    m: *num_experts,
                    k: hidden,
                },
                weight_enc: QuantEncoding::Bf16,
                act_enc,
                out_enc: QuantEncoding::F32,
                round_expert: None,
                extra_params: Vec::new(),
                epilogue: None,
            });
            Some((
                name.clone(),
                make_prog(
                    name,
                    body,
                    Vec::new(),
                    format!("Fused MoE router+TopK [{num_experts}x{hidden}]"),
                ),
                Vec::new(),
            ))
        }
        OpKind::MoeExpertFfn {
            top_k,
            hidden_size,
            intermediate_size,
            weight_dtype,
            ..
        } => {
            let w_enc = normalize_contract_weight_enc(
                block_quant_for_target(*weight_dtype, target.arch).to_quant_encoding(),
            );
            let name = format!(
                "moe_combine_{}_h{}_i{}_k{}",
                w_enc.short_name(),
                hidden_size,
                intermediate_size,
                top_k
            );
            let body = KernelBody::Contract(crate::dsl::ContractSpec {
                geometry: crate::dsl::ContractGeometry::GroupedMoeDownCombine {
                    hidden: *hidden_size,
                    intermediate: *intermediate_size,
                    top_k: *top_k,
                },
                weight_enc: w_enc,
                act_enc,
                out_enc,
                round_expert: None,
                extra_params: Vec::new(),
                epilogue: None,
            });
            let gate_up_comp = make_prog(
                format!(
                    "moe_gate_up_{}_h{}_i{}_k{}",
                    w_enc.short_name(),
                    hidden_size,
                    intermediate_size,
                    top_k
                ),
                KernelBody::Contract(crate::dsl::ContractSpec {
                    geometry: crate::dsl::ContractGeometry::GroupedMoeGateUp {
                        hidden: *hidden_size,
                        intermediate: *intermediate_size,
                        top_k: *top_k,
                    },
                    weight_enc: w_enc,
                    act_enc,
                    out_enc,
                    round_expert: None,
                    extra_params: Vec::new(),
                    epilogue: None,
                }),
                vec![EpilogueOp::SiluMulGate],
                format!("MoE expert SwiGLU gate+up [{hidden_size}->{intermediate_size}]"),
            );
            Some((
                name.clone(),
                make_prog(
                    name,
                    body,
                    vec![EpilogueOp::WeightedScatterAdd],
                    format!("MoE expert down+combine H={hidden_size}, top_k={top_k}"),
                ),
                vec![gate_up_comp],
            ))
        }
        OpKind::LmHead {
            vocab_size,
            hidden_size,
            weight_dtype,
        } => {
            let w_enc = normalize_contract_weight_enc(
                block_quant_for_target(*weight_dtype, target.arch).to_quant_encoding(),
            );
            let epilogue = if w_enc.has_outer_scale() {
                vec![EpilogueOp::ScaleOuter]
            } else {
                Vec::new()
            };
            let name = format!(
                "lm_head_{}_v{}_h{}",
                w_enc.short_name(),
                vocab_size,
                hidden_size
            );
            let body = KernelBody::Contract(crate::dsl::ContractSpec {
                geometry: crate::dsl::ContractGeometry::DenseGemv {
                    m: *vocab_size,
                    k: *hidden_size,
                },
                weight_enc: w_enc,
                act_enc,
                out_enc: QuantEncoding::F32,
                round_expert: None,
                extra_params: Vec::new(),
                epilogue: None,
            });
            Some((
                name.clone(),
                make_prog(
                    name,
                    body,
                    epilogue,
                    format!("LM Head projection [{vocab_size}x{hidden_size}]"),
                ),
                Vec::new(),
            ))
        }
        OpKind::CrossEntropyLoss { vocab_size, .. } => {
            let name = format!("cross_entropy_fwd_v{vocab_size}");
            let body = KernelBody::from_scalar_spec_default(
                &name,
                crate::dsl::ScalarKernelSpec::cross_entropy_loss(QuantEncoding::F32, false),
            );
            Some((
                name.clone(),
                make_prog(
                    name,
                    body,
                    Vec::new(),
                    format!("Fused online log-sum-exp cross-entropy forward V={vocab_size}"),
                ),
                Vec::new(),
            ))
        }
        OpKind::CrossEntropyBwd { vocab_size, .. } => {
            let name = format!("cross_entropy_bwd_v{vocab_size}");
            let body = KernelBody::from_scalar_spec_default(
                &name,
                crate::dsl::ScalarKernelSpec::cross_entropy_loss(QuantEncoding::F32, true),
            );
            Some((
                name.clone(),
                make_prog(
                    name,
                    body,
                    Vec::new(),
                    format!("Fused online log-sum-exp cross-entropy backward V={vocab_size}"),
                ),
                Vec::new(),
            ))
        }
        OpKind::LinearBwdInput {
            in_features,
            out_features,
            weight_dtype,
        } => {
            let w_enc = normalize_contract_weight_enc(
                block_quant_for_target(*weight_dtype, target.arch).to_quant_encoding(),
            );
            let name = format!(
                "gemm_bwd_x_{}_m{}_n{}_k{}",
                w_enc.short_name(),
                m_tok,
                in_features,
                out_features
            );
            let body = KernelBody::TiledGemmDesc(crate::dsl::TiledGemmSpec {
                m: m_tok,
                n: *in_features,
                k: *out_features,
                bm: 64,
                bn: 64,
                bk: 32,
                weight_enc: w_enc,
                act_enc,
                out_enc,
                stages: 2,
                swizzle: crate::dsl::TiledGemmSwizzle::None,
                output_fusion: crate::dsl::OutputFusion::Single,
                trans_a: false,
                trans_b: false,
                accumulate: false,
                interleaved_scales: false,
                scalar_outer_scale: false,
                u32_dims: false,
                strided_io: false,
                extra_params: Vec::new(),
                epilogue: None,
            });
            Some((
                name.clone(),
                make_prog(
                    name,
                    body,
                    Vec::new(),
                    format!("Linear backward dX = dY @ W [{m_tok}x{in_features}x{out_features}]"),
                ),
                Vec::new(),
            ))
        }
        OpKind::LinearBwdWeight {
            in_features,
            out_features,
            accumulate,
        } => {
            let acc_tag = if *accumulate { "_acc" } else { "" };
            let name = format!("gemm_bwd_w{acc_tag}_m{out_features}_n{in_features}_k{m_tok}");
            let body = KernelBody::TiledGemmDesc(crate::dsl::TiledGemmSpec {
                m: *out_features,
                n: *in_features,
                k: m_tok,
                bm: 64,
                bn: 64,
                bk: 32,
                weight_enc: act_enc,
                act_enc,
                out_enc: QuantEncoding::F32,
                stages: 2,
                swizzle: crate::dsl::TiledGemmSwizzle::None,
                output_fusion: crate::dsl::OutputFusion::Single,
                trans_a: true,
                trans_b: false,
                accumulate: *accumulate,
                interleaved_scales: false,
                scalar_outer_scale: false,
                u32_dims: false,
                strided_io: false,
                extra_params: Vec::new(),
                epilogue: None,
            });
            Some((
                name.clone(),
                make_prog(
                    name,
                    body,
                    Vec::new(),
                    format!("Linear backward dW = dY^T @ X [{out_features}x{in_features}x{m_tok}]"),
                ),
                Vec::new(),
            ))
        }
        OpKind::RmsNormBwd {
            eps: _,
            one_plus_weight,
        } => {
            let hidden = node
                .inputs
                .get(2)
                .map_or(2048, |&id| graph.tensor(id).shape.numel(1, 1));
            let opw = if *one_plus_weight { "1pw" } else { "std" };
            let name = format!("rmsnorm_bwd_{opw}_h{hidden}");
            let body = KernelBody::from_scalar_spec_default(
                &name,
                crate::dsl::ScalarKernelSpec::rms_norm_bwd(*one_plus_weight, act_enc),
            );
            Some((
                name.clone(),
                make_prog(
                    name,
                    body,
                    Vec::new(),
                    format!("RMSNorm backward H={hidden}"),
                ),
                Vec::new(),
            ))
        }
        OpKind::SiluMulBwd => {
            let hidden = node
                .inputs
                .first()
                .map_or(2048, |&id| graph.tensor(id).shape.numel(1, 1));
            let name = format!("silu_mul_bwd_h{hidden}");
            let body = KernelBody::from_scalar_spec_default(
                &name,
                crate::dsl::ScalarKernelSpec::silu_mul_bwd(act_enc),
            );
            Some((
                name.clone(),
                make_prog(
                    name,
                    body,
                    Vec::new(),
                    format!("SwiGLU backward H={hidden}"),
                ),
                Vec::new(),
            ))
        }
        OpKind::RopeBwd {
            head_dim,
            rope_theta,
            partial_rotary_dim,
            ..
        } => {
            let q_elems = node
                .outputs
                .first()
                .map_or(*head_dim, |&id| graph.tensor(id).shape.numel(1, 1));
            let k_elems = node
                .outputs
                .get(1)
                .map_or(*head_dim, |&id| graph.tensor(id).shape.numel(1, 1));
            let num_q_heads = (q_elems / (*head_dim).max(1)).max(1);
            let num_kv_heads = (k_elems / (*head_dim).max(1)).max(1).min(num_q_heads);
            let rot_dim = partial_rotary_dim.unwrap_or(*head_dim).min(*head_dim);
            let name = format!("rope_bwd_{num_q_heads}q_{num_kv_heads}kv_d{head_dim}_r{rot_dim}");
            let body = KernelBody::from_scalar_spec_default(
                &name,
                crate::dsl::ScalarKernelSpec::rope_bwd(
                    *head_dim,
                    num_q_heads,
                    num_kv_heads,
                    rot_dim,
                    *rope_theta as f32,
                    act_enc,
                ),
            );
            Some((
                name.clone(),
                make_prog(
                    name,
                    body,
                    Vec::new(),
                    format!("RoPE backward {num_q_heads}Q/{num_kv_heads}KV d={head_dim}"),
                ),
                Vec::new(),
            ))
        }
        OpKind::SdpaBwd {
            num_q_heads,
            num_kv_heads,
            head_dim,
            causal: _,
            sliding_window,
            varlen: _,
        } => {
            let name = format!("attn_bwd_{num_q_heads}q_{num_kv_heads}kv_d{head_dim}");
            let body = KernelBody::AttentionDesc(crate::dsl::AttentionSpec {
                op: crate::dsl::AttentionOp::GqaAttn,
                kv_enc: act_enc,
                pos_enc: crate::dsl::PosEncKind::None,
                mask: if sliding_window.is_some() {
                    crate::dsl::AttentionMaskKind::SlidingWindow
                } else {
                    crate::dsl::AttentionMaskKind::Causal
                },
                qk_norm: crate::dsl::QkNormKind::None,
                output_gate: crate::dsl::OutputGateKind::None,
                batch_mode: crate::dsl::AttentionBatchMode::SingleSlot,
                head_dim: *head_dim,
                num_q_heads: *num_q_heads,
                num_kv_heads: *num_kv_heads,
                num_splits: 1,
                params: Vec::new(),
            });
            Some((
                name.clone(),
                make_prog(
                    name,
                    body,
                    Vec::new(),
                    format!("FlashAttention backward {num_q_heads}Q/{num_kv_heads}KV d={head_dim}"),
                ),
                Vec::new(),
            ))
        }
        OpKind::AdamWStep { .. } => {
            let param_enc = node.inputs.first().map_or(QuantEncoding::F32, |&id| {
                block_quant_for_target(graph.tensor(id).dtype, target.arch).to_quant_encoding()
            });
            let state_enc = node.inputs.get(2).map_or(QuantEncoding::F32, |&id| {
                block_quant_for_target(graph.tensor(id).dtype, target.arch).to_quant_encoding()
            });
            let name = format!(
                "adamw_{}_{}",
                param_enc.short_name(),
                state_enc.short_name()
            );
            let body = KernelBody::from_scalar_spec_default(
                &name,
                crate::dsl::ScalarKernelSpec::adamw_step(param_enc, state_enc),
            );
            Some((
                name.clone(),
                make_prog(
                    name,
                    body,
                    Vec::new(),
                    format!(
                        "Fused AdamW update ({}/{})",
                        param_enc.short_name(),
                        state_enc.short_name()
                    ),
                ),
                Vec::new(),
            ))
        }
        OpKind::Embed {
            vocab_size,
            hidden_size,
        } => {
            let weight_enc = node.inputs.get(1).map_or(QuantEncoding::Bf16, |&id| {
                block_quant_for_target(graph.tensor(id).dtype, target.arch).to_quant_encoding()
            });
            let out_enc = node.outputs.first().map_or(weight_enc, |&id| {
                block_quant_for_target(graph.tensor(id).dtype, target.arch).to_quant_encoding()
            });
            let name = format!(
                "embed_v{vocab_size}_h{hidden_size}_{}",
                weight_enc.short_name()
            );
            let body = KernelBody::from_scalar_spec_default(
                &name,
                crate::dsl::ScalarKernelSpec::embed_lookup(weight_enc, out_enc),
            );
            Some((
                name.clone(),
                make_prog(
                    name,
                    body,
                    Vec::new(),
                    format!("Embedding lookup V={vocab_size} H={hidden_size}"),
                ),
                Vec::new(),
            ))
        }
        OpKind::EmbedBwd {
            vocab_size,
            hidden_size,
        } => {
            let act_enc = node.inputs.first().map_or(QuantEncoding::F32, |&id| {
                block_quant_for_target(graph.tensor(id).dtype, target.arch).to_quant_encoding()
            });
            let name = format!(
                "embed_bwd_v{vocab_size}_h{hidden_size}_{}",
                act_enc.short_name()
            );
            let body = KernelBody::from_scalar_spec_default(
                &name,
                crate::dsl::ScalarKernelSpec::embed_bwd(act_enc),
            );
            Some((
                name.clone(),
                make_prog(
                    name,
                    body,
                    Vec::new(),
                    format!("Embedding backward scatter-add V={vocab_size} H={hidden_size}"),
                ),
                Vec::new(),
            ))
        }
        OpKind::GradClipNorm { max_norm } => {
            let act_enc = node.inputs.first().map_or(QuantEncoding::F32, |&id| {
                block_quant_for_target(graph.tensor(id).dtype, target.arch).to_quant_encoding()
            });
            let name = format!("grad_clip_norm_{}", act_enc.short_name());
            let body = KernelBody::from_scalar_spec_default(
                &name,
                crate::dsl::ScalarKernelSpec::grad_clip_norm(act_enc),
            );
            Some((
                name.clone(),
                make_prog(
                    name,
                    body,
                    Vec::new(),
                    format!("Global L2 gradient clipping (max_norm={max_norm})"),
                ),
                Vec::new(),
            ))
        }
        OpKind::LayerNorm { eps: _, has_bias } => {
            let hidden = node
                .inputs
                .get(1)
                .map_or(128, |&id| graph.tensor(id).shape.numel(1, 1).max(1));
            let act_enc = node.inputs.first().map_or(QuantEncoding::F32, |&id| {
                block_quant_for_target(graph.tensor(id).dtype, target.arch).to_quant_encoding()
            });
            let bias_tag = if *has_bias { "bias" } else { "nobias" };
            let name = format!("layer_norm_h{hidden}_{bias_tag}_{}", act_enc.short_name());
            let body = KernelBody::from_scalar_spec_default(
                &name,
                crate::dsl::ScalarKernelSpec::layer_norm(*has_bias, act_enc),
            );
            Some((
                name.clone(),
                make_prog(name, body, Vec::new(), format!("LayerNorm H={hidden}")),
                Vec::new(),
            ))
        }
        OpKind::LayerNormBwd { eps: _, has_bias } => {
            let hidden = node
                .inputs
                .get(2)
                .map_or(128, |&id| graph.tensor(id).shape.numel(1, 1).max(1));
            let act_enc = node.inputs.first().map_or(QuantEncoding::F32, |&id| {
                block_quant_for_target(graph.tensor(id).dtype, target.arch).to_quant_encoding()
            });
            let bias_tag = if *has_bias { "bias" } else { "nobias" };
            let name = format!(
                "layer_norm_bwd_h{hidden}_{bias_tag}_{}",
                act_enc.short_name()
            );
            let body = KernelBody::from_scalar_spec_default(
                &name,
                crate::dsl::ScalarKernelSpec::layer_norm_bwd(*has_bias, act_enc),
            );
            Some((
                name.clone(),
                make_prog(
                    name,
                    body,
                    Vec::new(),
                    format!("LayerNorm backward H={hidden}"),
                ),
                Vec::new(),
            ))
        }
        OpKind::Softmax { .. } | OpKind::SoftmaxBwd { .. } => {
            let backward = matches!(node.op, OpKind::SoftmaxBwd { .. });
            let cols = node.inputs.first().map_or(128, |&id| {
                graph
                    .tensor(id)
                    .shape
                    .0
                    .last()
                    .map_or(128, |d| d.resolve(1, 1).max(1))
            });
            let act_enc = node.inputs.first().map_or(QuantEncoding::F32, |&id| {
                block_quant_for_target(graph.tensor(id).dtype, target.arch).to_quant_encoding()
            });
            let tag = if backward { "bwd" } else { "fwd" };
            let name = format!("softmax_{tag}_c{cols}_{}", act_enc.short_name());
            let body = KernelBody::from_scalar_spec_default(
                &name,
                crate::dsl::ScalarKernelSpec::softmax(backward, act_enc),
            );
            Some((
                name.clone(),
                make_prog(name, body, Vec::new(), format!("Softmax {tag} C={cols}")),
                Vec::new(),
            ))
        }
        OpKind::FusedPointwise {
            num_inputs,
            steps,
            output_steps,
        } => {
            let act_enc = node.outputs.first().map_or(QuantEncoding::F32, |&id| {
                block_quant_for_target(graph.tensor(id).dtype, target.arch).to_quant_encoding()
            });
            let sig = steps
                .iter()
                .map(|s| s.op.label())
                .collect::<Vec<_>>()
                .join("_");
            let hash = &sha256_hex(format!("{sig}:{num_inputs}:{output_steps:?}").as_bytes())[..8];
            let name = format!("fused_pw_{}_{}", hash, act_enc.short_name());
            let body = KernelBody::from_scalar_spec_default(
                &name,
                crate::dsl::ScalarKernelSpec::from_pointwise(
                    *num_inputs,
                    steps,
                    output_steps,
                    act_enc,
                ),
            );
            Some((
                name.clone(),
                make_prog(
                    name,
                    body,
                    Vec::new(),
                    format!("Fused pointwise DAG ({} steps)", steps.len()),
                ),
                Vec::new(),
            ))
        }
        OpKind::Add
        | OpKind::Mul
        | OpKind::Scale { .. }
        | OpKind::Gelu
        | OpKind::SiluMul
        | OpKind::Unary { .. }
        | OpKind::Binary { .. }
        | OpKind::Where => {
            let act_enc = node.outputs.first().map_or(QuantEncoding::F32, |&id| {
                block_quant_for_target(graph.tensor(id).dtype, target.arch).to_quant_encoding()
            });
            let (num_inputs, steps, out_step) = match &node.op {
                OpKind::Add => (
                    2,
                    vec![PointwiseStep {
                        op: PointwiseOp::Add,
                        args: vec![0, 1],
                    }],
                    0,
                ),
                OpKind::Mul => (
                    2,
                    vec![PointwiseStep {
                        op: PointwiseOp::Mul,
                        args: vec![0, 1],
                    }],
                    0,
                ),
                OpKind::Scale { factor } => (
                    1,
                    vec![PointwiseStep {
                        op: PointwiseOp::Scale(*factor),
                        args: vec![0],
                    }],
                    0,
                ),
                OpKind::Gelu => (
                    1,
                    vec![PointwiseStep {
                        op: PointwiseOp::Gelu,
                        args: vec![0],
                    }],
                    0,
                ),
                OpKind::SiluMul => (
                    2,
                    vec![
                        PointwiseStep {
                            op: PointwiseOp::Silu,
                            args: vec![0],
                        },
                        PointwiseStep {
                            op: PointwiseOp::Mul,
                            args: vec![2, 1],
                        },
                    ],
                    1,
                ),
                OpKind::Unary { op } => (
                    1,
                    vec![PointwiseStep {
                        op: *op,
                        args: vec![0],
                    }],
                    0,
                ),
                OpKind::Binary { op } => (
                    2,
                    vec![PointwiseStep {
                        op: *op,
                        args: vec![0, 1],
                    }],
                    0,
                ),
                OpKind::Where => (
                    3,
                    vec![PointwiseStep {
                        op: PointwiseOp::Where,
                        args: vec![0, 1, 2],
                    }],
                    0,
                ),
                _ => unreachable!(),
            };
            let sig = format!("{:?}", node.op);
            let hash = &sha256_hex(sig.as_bytes())[..8];
            let name = format!(
                "pw_{}_{}_{}",
                node.op.canonical_name().to_ascii_lowercase(),
                hash,
                act_enc.short_name()
            );
            let body = KernelBody::from_scalar_spec_default(
                &name,
                crate::dsl::ScalarKernelSpec::from_pointwise(
                    num_inputs,
                    &steps,
                    &[out_step],
                    act_enc,
                ),
            );
            Some((
                name.clone(),
                make_prog(
                    name,
                    body,
                    Vec::new(),
                    format!("Pointwise {}", node.op.canonical_name()),
                ),
                Vec::new(),
            ))
        }
        OpKind::ResidualMix { width } => {
            let streams = (*width).max(1);
            let in_dim = node
                .inputs
                .first()
                .map_or(2048 * streams, |&id| graph.tensor(id).shape.numel(1, 1));
            let out_dim = node
                .outputs
                .first()
                .map_or(2048, |&id| graph.tensor(id).shape.numel(1, 1));
            let (is_down, hidden, dir_label) = if out_dim * streams == in_dim {
                (false, out_dim, "up")
            } else {
                (true, (out_dim / streams).max(1), "down")
            };
            let name = format!(
                "hc_{dir_label}_s{streams}_h{hidden}_{}",
                act_enc.short_name()
            );
            let body = KernelBody::from_scalar_spec_default(
                &name,
                if is_down {
                    crate::dsl::ScalarKernelSpec::hc_down_mix(streams, act_enc)
                } else {
                    crate::dsl::ScalarKernelSpec::hc_up_mix(streams, act_enc)
                },
            );
            Some((
                name.clone(),
                make_prog(
                    name,
                    body,
                    Vec::new(),
                    format!("Hyper-Connections {dir_label}-mix (streams={streams}, H={hidden})"),
                ),
                Vec::new(),
            ))
        }
        OpKind::PleGate { ple_dim } => {
            let hidden = (*ple_dim).max(1);
            let name = format!("ple_gather_add_h{hidden}_{}", act_enc.short_name());
            let body = KernelBody::from_scalar_spec_default(
                &name,
                crate::dsl::ScalarKernelSpec::ple_gather_add(act_enc),
            );
            Some((
                name.clone(),
                make_prog(
                    name,
                    body,
                    Vec::new(),
                    format!("PLE gather + gated residual add (H={hidden})"),
                ),
                Vec::new(),
            ))
        }
        // Lightweight host-control / collective / shape-view primitives stay builtin.
        _ => None,
    }
}

fn schedule_params_map(program: &KernelProgram) -> BTreeMap<String, TuneValue> {
    let s = &program.schedule;
    let mut map = BTreeMap::new();
    map.insert(
        "threads".to_owned(),
        TuneValue::Int(i64::from(s.block_threads)),
    );
    map.insert(
        "rows_per_warp".to_owned(),
        TuneValue::Int(i64::from(s.rows_per_warp)),
    );
    map.insert("tile_m".to_owned(), TuneValue::Int(i64::from(s.tile_m)));
    map.insert("tile_n".to_owned(), TuneValue::Int(i64::from(s.tile_n)));
    map.insert("tile_k".to_owned(), TuneValue::Int(i64::from(s.tile_k)));
    map.insert("split_k".to_owned(), TuneValue::Int(i64::from(s.split_k)));
    map.insert(
        "vec_bytes".to_owned(),
        TuneValue::Int(i64::from(s.vec_bytes)),
    );
    map.insert("unroll".to_owned(), TuneValue::Int(i64::from(s.unroll)));
    map.insert("stages".to_owned(), TuneValue::Int(i64::from(s.stages)));
    map.insert(
        "preload".to_owned(),
        TuneValue::Int(i64::from(s.preload_stages)),
    );
    map.insert("use_pdl".to_owned(), TuneValue::Bool(s.pdl.enabled));
    map.insert(
        "min_blocks".to_owned(),
        TuneValue::Int(i64::from(s.occupancy.min_blocks_per_sm)),
    );
    map
}

fn sanitize_pascal_ident(raw: &str) -> String {
    let mut out = String::new();
    for segment in raw.split(|c: char| !c.is_ascii_alphanumeric()) {
        if segment.is_empty() {
            continue;
        }
        let mut chars = segment.chars();
        if let Some(first) = chars.next() {
            out.push(first.to_ascii_uppercase());
            out.extend(chars);
        }
    }
    if out.is_empty() || out.chars().next().is_some_and(|c| c.is_ascii_digit()) {
        format!("Laminar{out}")
    } else {
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        ModelArch, Qwen4Config, Qwen4LayerType, Qwen4RopeParameters, TokenIdOrList,
        TransformerConfig,
        graph::{
            exec::{GraphBackend as _, GraphInputs, ReferenceCpuBackend, TensorData},
            models::{GraphBuildOptions, build_transformer_graph},
        },
    };

    fn deterministic_weights(graph: &ModelGraph) -> HashMap<String, Vec<f32>> {
        let mut weights = HashMap::new();
        let mut seed: u64 = 0x517C_C1B7_2722_0A95;
        let mut next_f32 = || -> f32 {
            seed = seed
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let bits = ((seed >> 40) as u32) as f32 / ((1u32 << 24) as f32);
            (bits - 0.5) * 0.25
        };
        for desc in &graph.tensors {
            if desc.kind != BufferKind::Weight {
                continue;
            }
            let key = desc.weight_key.clone().unwrap_or_else(|| desc.name.clone());
            let numel = desc.shape.numel(1, 1);
            let is_norm = desc.name.contains("norm");
            let data: Vec<f32> = (0..numel)
                .map(|_| {
                    if is_norm {
                        1.0 + next_f32() * 0.1
                    } else {
                        next_f32()
                    }
                })
                .collect();
            weights.insert(key, data);
        }
        weights
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "Verifies end-to-end unfused vs rewritten CPU parity on both dense and hybrid models."
    )]
    fn coopt_rewrites_preserve_reference_cpu_parity_for_dense_and_hybrid_models() {
        let m5 = TargetSpec::from_preset("metal-m5-max").expect("metal-m5-max");

        // 1. Tiny dense Llama transformer (exercises Q+K+V horizontal packing, Gate+Up+SiLU,
        //    dual-output Add+RmsNorm, and Linear+ResidualAdd).
        let tiny_dense = TransformerConfig {
            model_type: "llama".to_owned(),
            hidden_size: 16,
            num_hidden_layers: 2,
            vocab_size: 32,
            num_attention_heads: 4,
            num_key_value_heads: Some(2),
            head_dim: Some(4),
            intermediate_size: Some(24),
            moe_intermediate_size: None,
            num_experts: None,
            num_experts_per_tok: None,
            max_position_embeddings: 64,
            rms_norm_eps: 1e-5,
            rope_theta: 10_000.0,
            tie_word_embeddings: false,
        };
        let unfused = build_transformer_graph(&tiny_dense, &GraphBuildOptions::f32_reference())
            .expect("build dense");
        let rewritten = apply_coopt_rewrites(&unfused, &m5).expect("apply coopt");

        assert!(
            rewritten.summary.horizontal_packings >= 2,
            "expected Q+K+V horizontal packing"
        );
        assert!(
            rewritten.summary.vertical_fusions >= 4,
            "expected Gate+Up+SiLU + Add+RmsNorm"
        );
        assert!(
            rewritten
                .graph
                .op_counts()
                .contains_key("FusedHorizontalLinear")
        );
        assert!(rewritten.graph.op_counts().contains_key("FusedAddRmsNorm"));
        assert!(rewritten.graph.op_counts().contains_key("FusedGateUpSilu"));

        let weights = deterministic_weights(&unfused);
        let tokens = vec![1u32, 7, 15, 2, 11, 4];
        let plan_a = plan_memory(&unfused, 2, 3, DEFAULT_BUFFER_ALIGN).expect("plan_a");
        let plan_b = plan_memory(&rewritten.graph, 2, 3, DEFAULT_BUFFER_ALIGN).expect("plan_b");

        let mut in_a = GraphInputs {
            batch: 2,
            seq_len: 3,
            tensors: HashMap::new(),
            weights: weights.clone(),
            optimizer_states: HashMap::new(),
        };
        in_a.tensors
            .insert(unfused.inputs[0], TensorData::U32(tokens.clone()));
        let mut in_b = GraphInputs {
            batch: 2,
            seq_len: 3,
            tensors: HashMap::new(),
            weights,
            optimizer_states: HashMap::new(),
        };
        in_b.tensors
            .insert(rewritten.graph.inputs[0], TensorData::U32(tokens));

        let mut backend = ReferenceCpuBackend::new();
        let out_a = backend
            .execute(&unfused, &plan_a, &in_a)
            .expect("exec unfused");
        let out_b = backend
            .execute(&rewritten.graph, &plan_b, &in_b)
            .expect("exec rewritten");
        let la = out_a.tensors[&unfused.outputs[0]].as_f32().expect("f32 a");
        let lb = out_b.tensors[&rewritten.graph.outputs[0]]
            .as_f32()
            .expect("f32 b");
        let max_diff = la
            .iter()
            .zip(lb)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_diff < 1e-5,
            "co-opt rewritten dense graph diverged from unfused: max_diff={max_diff}"
        );

        // 2. Tiny hybrid GDN + FullAttention model (exercises Conv1d+Gdn + in_proj_qkvz+in_proj_ab + Q+K+V).
        let tiny_hybrid = ModelConfig::Qwen4Moe(Box::new(Qwen4Config {
            hidden_size: 16,
            num_hidden_layers: 2,
            vocab_size: 32,
            eos_token_id: TokenIdOrList::Single(0),
            bos_token_id: Some(1),
            layer_types: vec![
                Qwen4LayerType::LinearAttention,
                Qwen4LayerType::FullAttention,
            ],
            hc_count: 1,
            hc_lowrank: 0,
            rms_norm_eps: 1e-6,
            max_position_embeddings: 64,
            num_attention_heads: 4,
            num_key_value_heads: 2,
            head_dim: 4,
            indexer_n_heads: 0,
            indexer_kv_heads: 0,
            indexer_head_dim: 0,
            indexer_compress_ratio: 1,
            indexer_budget: 0,
            partial_rotary_factor: 0.5,
            rope_parameters: Qwen4RopeParameters::default(),
            linear_conv_kernel_dim: 4,
            linear_num_key_heads: 2,
            linear_key_head_dim: 4,
            linear_num_value_heads: 4,
            linear_value_head_dim: 4,
            output_gate_type: None,
            num_experts: 0,
            num_experts_per_tok: 0,
            moe_intermediate_size: 0,
            shared_expert_intermediate_size: 32,
            norm_topk_prob: false,
            ple_layer_ids: Vec::new(),
            ple_embed_dim: None,
            ple_conv_kernel_size: 0,
            ngram_size: 0,
            heads_per_ngram: 0,
            ngram_vocab_size_base: 0,
            split_ngram_parts: 0,
            make_ngram_vocab_size_divisible_by: 0,
            seed: 0,
            mtp_num_hidden_layers: 0,
        }));
        let mut g_hyb = build_graph_for_coopt(&tiny_hybrid, &m5, 32).expect("hybrid graph");
        // Switch dtypes to F32 and strip Sample for ReferenceCpuBackend execution.
        for t in &mut g_hyb.tensors {
            if t.dtype != DType::U32 {
                t.dtype = DType::F32;
            }
        }
        g_hyb.nodes.retain(|n| n.op != OpKind::Sample);
        let logits_ids: Vec<TensorId> = g_hyb
            .outputs
            .iter()
            .copied()
            .filter(|id| g_hyb.tensor(*id).name == "logits")
            .collect();
        g_hyb.outputs = logits_ids;
        for (i, n) in g_hyb.nodes.iter_mut().enumerate() {
            n.id = NodeId(i as u32);
        }
        let hyb_rew = apply_coopt_rewrites(&g_hyb, &m5).expect("rewrite hybrid");
        assert!(hyb_rew.graph.op_counts().contains_key("FusedConv1dGdn"));
        assert!(
            hyb_rew
                .graph
                .op_counts()
                .contains_key("FusedHorizontalLinear")
        );

        let w_hyb = deterministic_weights(&g_hyb);
        let p_hyb_a = plan_memory(&g_hyb, 1, 2, DEFAULT_BUFFER_ALIGN).expect("plan hyb a");
        let p_hyb_b = plan_memory(&hyb_rew.graph, 1, 2, DEFAULT_BUFFER_ALIGN).expect("plan hyb b");
        let mut h_in_a = GraphInputs {
            batch: 1,
            seq_len: 2,
            tensors: HashMap::new(),
            weights: w_hyb.clone(),
            optimizer_states: HashMap::new(),
        };
        h_in_a
            .tensors
            .insert(g_hyb.inputs[0], TensorData::U32(vec![3, 9]));
        let mut h_in_b = GraphInputs {
            batch: 1,
            seq_len: 2,
            tensors: HashMap::new(),
            weights: w_hyb,
            optimizer_states: HashMap::new(),
        };
        h_in_b
            .tensors
            .insert(hyb_rew.graph.inputs[0], TensorData::U32(vec![3, 9]));
        let ho_a = backend
            .execute(&g_hyb, &p_hyb_a, &h_in_a)
            .expect("exec hyb unfused");
        let ho_b = backend
            .execute(&hyb_rew.graph, &p_hyb_b, &h_in_b)
            .expect("exec hyb rewritten");
        let hla = ho_a.tensors[&g_hyb.outputs[0]].as_f32().expect("hyb f32 a");
        let hlb = ho_b.tensors[&hyb_rew.graph.outputs[0]]
            .as_f32()
            .expect("hyb f32 b");
        let h_diff = hla
            .iter()
            .zip(hlb)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            h_diff < 1e-5,
            "co-opt rewritten hybrid GDN+GQA graph diverged: max_diff={h_diff}"
        );
    }

    #[test]
    fn compile_model_end_to_end_across_architectures_and_targets() {
        let m5 = TargetSpec::from_preset("metal-m5-max").expect("metal-m5-max");
        let rtx5090 = TargetSpec::from_preset("rtx5090").expect("rtx5090");

        // Qwen 4 35B-A3B on M5 Max (verifies concurrent routed_moe || shared_expert, Conv1d+Gdn,
        // Q+K+V horizontal packing, Router+TopK, Q4G64 WeightLayoutPlan, and typed Rust emission).
        let q4 = compile_model_preset("qwen4-35b-a3b", &m5, CompileModelOptions::default())
            .expect("compile qwen4");
        assert!(q4.rewrite_summary.rewritten_nodes < q4.rewrite_summary.original_nodes);
        assert!(q4.rewrite_summary.horizontal_packings >= 10);
        assert!(q4.rewrite_summary.vertical_fusions >= 70);
        assert!(
            !q4.rewrite_summary.concurrent_groups.is_empty(),
            "expected concurrent stream groups on Qwen 4 MoE"
        );
        assert!(
            q4.steps.iter().any(|s| s.stream == StreamId::CONCURRENT),
            "expected steps scheduled on StreamId::CONCURRENT"
        );
        assert!(
            q4.steps.iter().any(|s| !s.wait_streams.is_empty()),
            "expected fork-join wait_streams synchronization"
        );
        assert!(
            q4.weight_layout
                .entries
                .iter()
                .any(|e| matches!(e.transform, WeightTransform::ConcatRows { .. }))
        );
        assert!(q4.unique_kernels >= 5);
        assert_eq!(q4.manifest.entries.len(), q4.unique_kernels);
        assert_eq!(q4.emitted_sources.len(), q4.unique_kernels);

        let rust_mod = q4.emit_rust_module("Qwen4");
        assert!(rust_mod.contains("pub struct Qwen4Dispatch;"));
        assert!(rust_mod.contains("pub struct Qwen4Plan;"));
        assert!(rust_mod.contains("WEIGHT_LAYOUT"));
        assert!(rust_mod.contains("STEPS"));

        // Qwen 27B hybrid dense on Metal M5 Max & Llama 3 8B on RTX 5090.
        let q27 = compile_model_preset("qwen27b", &m5, CompileModelOptions::default())
            .expect("compile qwen27b");
        assert!(q27.rewrite_summary.horizontal_packings >= 64);
        assert!(q27.weight_layout.entries.iter().any(|e| {
            e.hf_sources
                .iter()
                .any(|k| k.contains("in_proj_qkvz.weight"))
        }));

        let llama = compile_model_preset("llama3-8b", &rtx5090, CompileModelOptions::default())
            .expect("compile llama3-8b");
        assert!(llama.unique_kernels >= 4);
        assert!(llama.formatted_summary().contains("llama3-8b"));
        let _json = llama.to_json_pretty().expect("serialize plan");
        let _ = ModelArch::Llama;
    }
}
