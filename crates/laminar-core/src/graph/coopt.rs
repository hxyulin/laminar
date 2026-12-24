//! Graph-level co-optimizer discovering and quantifying 4 classes of whole-model optimizations:
//!
//! 1. **Vertical Operator Fusion** (`Add+RmsNorm`, `RmsNorm+CastQuant`, `Conv1d+Gdn`,
//!    `Router+TopK`, `Gate+Up+SiLU`, `Linear+ResidualAdd`, `Rope+Attention`).
//! 2. **Horizontal Projection Packing** (sibling `Linear` projections sharing an input tensor,
//!    e.g. `Q+K+V`, `in_proj_qkvz+in_proj_ab`, unpacked `gate+up`).
//! 3. **Concurrent Execution Overlap Groups** (independent DAG subgraphs runnable concurrently
//!    on Metal `MTLDispatchTypeConcurrent`, CUDA PDL / dual-stream, or Vulkan async compute,
//!    e.g. `routed_moe || shared_expert`, `in_proj_qkvz || in_proj_ab`, `k_proj || v_proj`).
//! 4. **Small-Matrix Wave-Split Recommendations** (flags every op whose default tiling yields
//!    `< 75%` wave efficiency on `target` and prescribes exact `rows_per_tg` / `split_k` /
//!    `split_kv` / `split_d` schedules).

use std::{
    collections::{BTreeMap, HashMap, HashSet},
    fmt::{self, Write as _},
};

use anyhow::{bail, ensure};
use serde::{Deserialize, Serialize};

use crate::{
    ModelConfig, Qwen4Config, Qwen4LayerType,
    cost_model::{
        compute_wave_metrics, effective_bandwidth_gbs, estimate_blocks_per_sm, launch_overhead_us,
        peak_tflops_for,
    },
    dsl::{LoadPolicy, MmaInst, TargetArch},
    target::TargetSpec,
};

use super::{
    ir::{BufferKind, DType, Dim, ModelGraph, Node, NodeId, OpKind, Shape, StreamId, TensorId},
    models::{GraphBuildOptions, build_model_graph},
    solver::{MODEL_PRESET_NAMES, model_config_preset},
};

/// Default KV-cache context length used for graph co-optimization analysis.
pub const DEFAULT_COOPT_CONTEXT_LEN: usize = 4096;

/// Category of graph-level co-optimization opportunity.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum CoOptKind {
    /// Producer-consumer vertical kernel fusion eliminating intermediate global traffic & barriers.
    VerticalFusion,
    /// Horizontal packing of sibling `Linear` projections sharing an input activation vector.
    HorizontalPacking,
    /// Concurrent multi-stream / concurrent-encoder overlap of independent DAG subgraphs.
    ConcurrentOverlap,
    /// Tile/wave splitting (`rows_per_tg`, `split_k`, `split_kv`) for wave-starved operators.
    WaveSplit,
}

impl CoOptKind {
    /// Short lowercase identifier for CLI tables and JSON output.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::VerticalFusion => "vertical-fusion",
            Self::HorizontalPacking => "horizontal-packing",
            Self::ConcurrentOverlap => "concurrent-overlap",
            Self::WaveSplit => "wave-split",
        }
    }
}

impl fmt::Display for CoOptKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.label())
    }
}

/// One aggregated, ranked co-optimization opportunity discovered across the model graph.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CoOptOpportunity {
    /// Optimization family (`vertical-fusion`, `horizontal-packing`, `concurrent-overlap`, `wave-split`).
    pub kind: CoOptKind,
    /// Canonical pattern identifier (e.g. `"Gate+Up+SiLU"`, `"Q+K+V"`, `"routed_moe || shared_expert"`).
    pub pattern: String,
    /// Number of layer/node instances across the graph matching this pattern.
    pub occurrences: usize,
    /// Representative node labels from the first matched instance.
    pub sample_nodes: Vec<String>,
    /// Total global memory bytes eliminated across all occurrences.
    pub bytes_saved: u64,
    /// Total kernel dispatches / synchronization barriers eliminated across all occurrences.
    pub barriers_saved: usize,
    /// Predicted latency saved per token across all occurrences in microseconds.
    pub saved_us: f64,
    /// Actionable engineering / schedule recommendation.
    pub recommendation: String,
}

/// Independent pair of DAG subgraphs eligible for concurrent GPU execution.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ConcurrentGroup {
    /// Human-readable group name (e.g. `"routed_moe || shared_expert"`).
    pub name: String,
    /// DAG dependency level where the concurrent branches fork.
    pub dag_level: usize,
    /// Number of layers/occurrences exhibiting this concurrent fork-join structure.
    pub occurrences: usize,
    /// Target hardware concurrency mechanism (`MTLDispatchTypeConcurrent`, `CUDA PDL + dual-stream`, etc.).
    pub mechanism: String,
    /// Representative node labels in branch A.
    pub branch_a_nodes: Vec<String>,
    /// Representative node labels in branch B.
    pub branch_b_nodes: Vec<String>,
    /// Per-occurrence latency of branch A in microseconds.
    pub branch_a_us: f64,
    /// Per-occurrence latency of branch B in microseconds.
    pub branch_b_us: f64,
    /// Per-occurrence barrier savings in microseconds.
    pub barrier_saved_us: f64,
    /// Total latency saved across all occurrences (`occurrences * (min(t_a, t_b) + t_barrier)`).
    pub total_saved_us: f64,
}

/// Specific wave-splitting recommendation for a wave-starved operator family in the graph.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WaveSplitRecommendation {
    /// Operator pattern label (e.g. `"MoeRoute [256x2048]"`, `"GdnRecurrent [32 heads]"`).
    pub op_pattern: String,
    /// Representative node label.
    pub sample_node: String,
    /// Number of matching nodes in the graph.
    pub occurrences: usize,
    /// Default launch CTAs / threadgroups per dispatch.
    pub default_ctas: u32,
    /// Recommended launch CTAs / threadgroups after wave splitting.
    pub recommended_ctas: u32,
    /// Default wave efficiency (in `0.0..=1.0`).
    pub before_wave_eff: f64,
    /// Predicted wave efficiency after applying the recommendation.
    pub after_wave_eff: f64,
    /// Default active SM/core percentage.
    pub before_active_sm_pct: f64,
    /// Active SM/core percentage after wave splitting.
    pub after_active_sm_pct: f64,
    /// Total latency saved across all occurrences in microseconds.
    pub total_saved_us: f64,
    /// Concrete schedule knob recommendation (`rows_per_tg`, `split_k`, `split_kv`, `split_d`).
    pub recommendation: String,
}

/// Whole-model analytical co-optimization report comparing baseline vs co-optimized execution.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CoOptReport {
    /// Model or graph name.
    pub model_name: String,
    /// Target hardware preset ID (`rtx5090`, `metal-m5-max`, etc.).
    pub target_id: String,
    /// Target lowering architecture.
    pub target_arch: TargetArch,
    /// Evaluated batch size.
    pub batch: usize,
    /// Evaluated sequence length per step (`1` for decode).
    pub seq_len: usize,
    /// Evaluated KV-cache context length in tokens.
    pub context_len: usize,
    /// Total canonical nodes in the analyzed graph.
    pub total_nodes: usize,
    /// Total weight bytes actively read per forward step.
    pub total_weight_bytes_read: u64,
    /// Total global memory bytes moved (reads + writes) in baseline execution.
    pub total_bytes_moved: u64,
    /// Baseline predicted step latency in microseconds.
    pub baseline_us: f64,
    /// Co-optimized predicted step latency in microseconds.
    pub cooptimized_us: f64,
    /// Baseline latency per token in milliseconds.
    pub baseline_ms_per_tok: f64,
    /// Co-optimized latency per token in milliseconds.
    pub cooptimized_ms_per_tok: f64,
    /// End-to-end predicted speedup (`baseline_us / cooptimized_us`).
    pub predicted_speedup: f64,
    /// Baseline predicted throughput in tokens/second.
    pub baseline_tok_s: f64,
    /// Co-optimized predicted throughput in tokens/second.
    pub cooptimized_tok_s: f64,
    /// Baseline achieved memory bandwidth percentage of `target.hbm_bw_gbs`.
    pub baseline_bw_pct: f64,
    /// Co-optimized achieved memory bandwidth percentage of `target.hbm_bw_gbs`.
    pub cooptimized_bw_pct: f64,
    /// Latency saved via vertical operator fusion (us).
    pub vertical_fusion_saved_us: f64,
    /// Latency saved via horizontal projection packing (us).
    pub horizontal_packing_saved_us: f64,
    /// Latency saved via concurrent execution overlap (us).
    pub concurrent_overlap_saved_us: f64,
    /// Latency saved via small-matrix wave splitting (us).
    pub wave_split_saved_us: f64,
    /// All discovered opportunities ranked by `saved_us` descending.
    pub opportunities: Vec<CoOptOpportunity>,
    /// Independent concurrent execution groups discovered on the DAG.
    pub concurrent_groups: Vec<ConcurrentGroup>,
    /// Wave-split recommendations for wave-starved operators.
    pub wave_split_recommendations: Vec<WaveSplitRecommendation>,
}

impl CoOptReport {
    /// Formats a rich, readable co-optimization summary suitable for CLI display.
    #[must_use]
    pub fn formatted_summary(&self) -> String {
        let mut out = String::new();
        let _ = writeln!(
            out,
            "Laminar Graph Co-Optimizer: {} @ {} [{}]",
            self.model_name, self.target_id, self.target_arch
        );
        let _ = writeln!(
            out,
            "  workload  : batch={}, seq_len={}, context={} | nodes={} | active_weights={:.2} GB | total_io={:.2} GB",
            self.batch,
            self.seq_len,
            self.context_len,
            self.total_nodes,
            (self.total_weight_bytes_read as f64) / 1e9,
            (self.total_bytes_moved as f64) / 1e9,
        );
        let _ = writeln!(
            out,
            "  baseline  : {:.2} ms/tok ({:.1} tok/s) | {:.1}% HBM/Unified BW | {:.1} us/step",
            self.baseline_ms_per_tok, self.baseline_tok_s, self.baseline_bw_pct, self.baseline_us,
        );
        let _ = writeln!(
            out,
            "  co-opt    : {:.2} ms/tok ({:.1} tok/s) | {:.1}% HBM/Unified BW | {:.1} us/step ({:.2}x speedup)",
            self.cooptimized_ms_per_tok,
            self.cooptimized_tok_s,
            self.cooptimized_bw_pct,
            self.cooptimized_us,
            self.predicted_speedup,
        );
        let _ = writeln!(
            out,
            "  savings   : vertical={:.1} us | horizontal={:.1} us | concurrent={:.1} us | wave-split={:.1} us",
            self.vertical_fusion_saved_us,
            self.horizontal_packing_saved_us,
            self.concurrent_overlap_saved_us,
            self.wave_split_saved_us,
        );

        if !self.opportunities.is_empty() {
            let _ = writeln!(out, "\nTop Co-Optimization Opportunities:");
            let _ = writeln!(
                out,
                "  {:<20} {:<30} {:>5} {:>9} {:>8} {:>9}  recommendation",
                "class", "pattern", "count", "saved_us", "barriers", "saved_MB"
            );
            let _ = writeln!(out, "  {}", "-".repeat(114));
            for opp in self.opportunities.iter().take(16) {
                let _ = writeln!(
                    out,
                    "  {:<20} {:<30} {:>5} {:>9.1} {:>8} {:>9.2}  {}",
                    opp.kind.label(),
                    truncate_str(&opp.pattern, 30),
                    opp.occurrences,
                    opp.saved_us,
                    opp.barriers_saved,
                    (opp.bytes_saved as f64) / (1024.0 * 1024.0),
                    opp.recommendation,
                );
            }
        }

        if !self.concurrent_groups.is_empty() {
            let _ = writeln!(out, "\nConcurrent Execution Overlap Groups:");
            for grp in &self.concurrent_groups {
                let _ = writeln!(
                    out,
                    "  - {} (x{}, lvl {}, {}): branch_a={:.1} us || branch_b={:.1} us -> saves {:.1} us total",
                    grp.name,
                    grp.occurrences,
                    grp.dag_level,
                    grp.mechanism,
                    grp.branch_a_us,
                    grp.branch_b_us,
                    grp.total_saved_us,
                );
            }
        }

        if !self.wave_split_recommendations.is_empty() {
            let _ = writeln!(
                out,
                "\nSmall-Matrix Wave-Split Recommendations (< 75% wave eff):"
            );
            for rec in self.wave_split_recommendations.iter().take(10) {
                let _ = writeln!(
                    out,
                    "  - {} (x{}): {} -> {} CTAs | wave_eff {:.1}% -> {:.1}% (active_sm {:.1}% -> {:.1}%) | saves {:.1} us | {}",
                    rec.op_pattern,
                    rec.occurrences,
                    rec.default_ctas,
                    rec.recommended_ctas,
                    rec.before_wave_eff * 100.0,
                    rec.after_wave_eff * 100.0,
                    rec.before_active_sm_pct,
                    rec.after_active_sm_pct,
                    rec.total_saved_us,
                    rec.recommendation,
                );
            }
        }
        out
    }
}

/// Builds a canonical [`ModelGraph`] suitable for co-optimization from any [`ModelConfig`]
/// (including hybrid dense models like `qwen27b` whose `Qwen4Config` has `hc_count == 0`).
pub fn build_graph_for_coopt(
    cfg: &ModelConfig,
    target: &TargetSpec,
    context_len: usize,
) -> anyhow::Result<ModelGraph> {
    let mut opts = default_coopt_build_options(cfg, target);
    opts.kv_cache_len = context_len.max(1);

    if let ModelConfig::Qwen4Moe(q) = cfg
        && (q.hc_count <= 1 || q.num_experts == 0)
    {
        return build_hybrid_dense_qwen_graph(q, &opts);
    }

    build_model_graph(cfg, &opts)
}

fn estimate_fp8_weight_gib(cfg: &ModelConfig) -> f64 {
    const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
    let params: f64 = match cfg {
        ModelConfig::Qwen4Moe(q) => {
            let h = q.hidden_size as f64;
            let l = q.num_hidden_layers as f64;
            let v = q.vocab_size as f64;
            let ffn = if q.num_experts > 0 {
                (q.num_experts as f64) * 3.0 * h * (q.moe_intermediate_size as f64)
                    + 3.0 * h * (q.shared_expert_intermediate_size as f64)
            } else {
                3.0 * h
                    * (q.shared_expert_intermediate_size
                        .max(q.moe_intermediate_size) as f64)
            };
            let attn = 4.0 * h * h;
            l * (attn + ffn) + 2.0 * v * h
        }
        ModelConfig::Transformer(_, t) => {
            let h = t.hidden_size as f64;
            let l = t.num_hidden_layers as f64;
            let v = t.vocab_size as f64;
            let n_exp = t.num_experts.unwrap_or(0);
            let ffn = if n_exp > 0 {
                let moe_inter = t.moe_intermediate_size.or(t.intermediate_size).unwrap_or(0) as f64;
                (n_exp as f64) * 3.0 * h * moe_inter
            } else {
                3.0 * h * (t.intermediate_size.unwrap_or(0) as f64)
            };
            let attn = 4.0 * h * h;
            l * (attn + ffn) + 2.0 * v * h
        }
        ModelConfig::Inkling2(t) => {
            let h = t.hidden_size as f64;
            let l = t.num_hidden_layers as f64;
            let v = t.vocab_size as f64;
            l * (4.0 * h * h + 3.0 * h * (t.intermediate_size as f64)) + 2.0 * v * h
        }
        ModelConfig::Other(_) => 0.0,
    };
    // ~1.03 bytes/param in FP8 (1 byte weight + negligible norms/scales)
    (params * 1.03) / GIB
}

fn default_coopt_build_options(cfg: &ModelConfig, target: &TargetSpec) -> GraphBuildOptions {
    let mut opts = GraphBuildOptions::for_model(cfg);
    match target.arch {
        TargetArch::Metal => {
            opts.weight_dtype = DType::Int4;
            opts.expert_dtype = DType::Int4;
            opts.lm_head_dtype = DType::Int4;
            opts.kv_dtype = DType::Fp8E4m3;
            opts.quantize_activations = false;
        }
        TargetArch::CudaSm120a | TargetArch::CudaSm121a => {
            let is_dense = match cfg {
                ModelConfig::Transformer(_, _) => true,
                ModelConfig::Qwen4Moe(q) => q.num_experts == 0 || q.hc_count <= 1,
                _ => false,
            };
            if is_dense {
                // Leave >=25% VRAM headroom for KV cache & activations on 32 GiB Blackwell cards
                // (e.g. Qwen 27B ~27 GiB FP8 and Gemma 3 27B ~25 GiB FP8 drop cleanly to NVFP4 ~14 GiB).
                let fits_fp8 = estimate_fp8_weight_gib(cfg) <= target.usable_vram_gib * 0.75;
                let w_dt = if fits_fp8 {
                    DType::Fp8E4m3
                } else {
                    DType::Nvfp4
                };
                opts.weight_dtype = w_dt;
                opts.lm_head_dtype = w_dt;
                opts.quantize_activations = fits_fp8;
            }
        }
        TargetArch::CudaSm100a => {
            let fits_fp8 = estimate_fp8_weight_gib(cfg) <= target.usable_vram_gib * 0.80;
            let w_dt = if fits_fp8 {
                DType::Fp8E4m3
            } else {
                DType::Nvfp4
            };
            opts.weight_dtype = w_dt;
            opts.expert_dtype = w_dt;
            opts.lm_head_dtype = w_dt;
            opts.quantize_activations = fits_fp8;
        }
        TargetArch::CudaSm90a => {
            let fits_fp8 = estimate_fp8_weight_gib(cfg) <= target.usable_vram_gib * 0.80;
            let w_dt = if fits_fp8 {
                DType::Fp8E4m3
            } else {
                DType::Int4
            };
            opts.weight_dtype = w_dt;
            opts.expert_dtype = if fits_fp8 {
                DType::Fp8E4m3
            } else {
                DType::Int4
            };
            opts.lm_head_dtype = w_dt;
            opts.quantize_activations = fits_fp8;
        }
        TargetArch::CudaSm89
        | TargetArch::CudaSm86
        | TargetArch::CudaSm80
        | TargetArch::CudaSm75
        | TargetArch::RocmGfx1201
        | TargetArch::VulkanCoopMat
        | TargetArch::LevelZero
        | TargetArch::WebGpu
        | TargetArch::WebGl2 => {
            // Drop from 8-bit to 4-bit whenever 8-bit weights exceed 85% of usable VRAM.
            let fits_8bit = estimate_fp8_weight_gib(cfg) <= target.usable_vram_gib * 0.85;
            let w_dt = if fits_8bit {
                if target.arch.has_fp8_mma() || target.arch == TargetArch::VulkanCoopMat {
                    DType::Fp8E4m3
                } else {
                    DType::Int8
                }
            } else {
                DType::Int4
            };
            opts.weight_dtype = w_dt;
            opts.expert_dtype = DType::Int4;
            opts.lm_head_dtype = w_dt;
            opts.quantize_activations = false;
        }
        TargetArch::CpuAvx512 | TargetArch::CpuAvx2 | TargetArch::CpuNeon => {
            opts.weight_dtype = DType::Int4;
            opts.expert_dtype = DType::Int4;
            opts.lm_head_dtype = DType::Int4;
            opts.quantize_activations = false;
        }
    }
    opts
}

/// Lowers hybrid dense Qwen models (`qwen27b`: 48 GDN linear-attention layers with
/// `in_proj_qkvz` + `in_proj_ab` + `conv1d` + `gdn` + `out_proj`, 16 gated GQA layers with
/// `q_proj` + `k_proj` + `v_proj` + `rope` + `sdpa` + `o_proj`, and dense SwiGLU MLP) into
/// a validated [`ModelGraph`].
#[expect(
    clippy::too_many_lines,
    reason = "Declarative layer builder for hybrid dense GDN + GQA models (e.g. Qwen 27B)."
)]
fn build_hybrid_dense_qwen_graph(
    cfg: &Qwen4Config,
    opts: &GraphBuildOptions,
) -> anyhow::Result<ModelGraph> {
    ensure!(cfg.hidden_size > 0, "hidden_size must be positive");
    ensure!(
        cfg.layer_types.len() == cfg.num_hidden_layers,
        "layer_types len {} != num_hidden_layers {}",
        cfg.layer_types.len(),
        cfg.num_hidden_layers
    );

    let hidden = cfg.hidden_size;
    let inter = cfg.shared_expert_intermediate_size.max(hidden * 2);
    let mut g = ModelGraph::new(format!(
        "qwen_hybrid_dense_{}L_h{}",
        cfg.num_hidden_layers, hidden
    ));

    let token_ids = g.add_input("token_ids", DType::U32, Shape::new(vec![Dim::BatchSeq]));
    let embed_w = g.add_weight(
        "embed_tokens.weight",
        opts.weight_dtype,
        Shape::matrix(cfg.vocab_size, hidden),
        Some("model.embed_tokens.weight".to_owned()),
    );
    let mut residual = g.add_activation("embed.out", opts.act_dtype, Shape::tokens(hidden));
    g.add_node(
        OpKind::Embed {
            vocab_size: cfg.vocab_size,
            hidden_size: hidden,
        },
        vec![token_ids, embed_w],
        vec![residual],
        None,
        "embed_tokens",
    );

    for layer in 0..cfg.num_hidden_layers {
        let in_ln_w = g.add_weight(
            format!("layers.{layer}.input_layernorm.weight"),
            opts.act_dtype,
            Shape::vector(hidden),
            Some(format!("model.layers.{layer}.input_layernorm.weight")),
        );
        let norm1 = g.add_activation(
            format!("layers.{layer}.input_layernorm.out"),
            opts.act_dtype,
            Shape::tokens(hidden),
        );
        g.add_node(
            OpKind::RmsNorm {
                eps: cfg.rms_norm_eps,
                one_plus_weight: true,
            },
            vec![residual, in_ln_w],
            vec![norm1],
            Some(layer),
            format!("layers.{layer}.input_layernorm"),
        );

        let attn_out = match cfg.layer_types[layer] {
            Qwen4LayerType::LinearAttention => {
                let conv_dim = cfg.linear_conv_dim();
                let val_dim = cfg.linear_value_dim();
                let qkvz_dim = conv_dim + val_dim;
                let ab_dim = 2 * cfg.linear_num_value_heads;

                let w_qkvz = g.add_weight(
                    format!("layers.{layer}.linear_attn.in_proj_qkvz.weight"),
                    opts.weight_dtype,
                    Shape::matrix(qkvz_dim, hidden),
                    Some(format!(
                        "model.layers.{layer}.linear_attn.in_proj_qkvz.weight"
                    )),
                );
                let qkvz = g.add_activation(
                    format!("layers.{layer}.linear_attn.qkvz"),
                    opts.act_dtype,
                    Shape::tokens(qkvz_dim),
                );
                g.add_node(
                    OpKind::Linear {
                        in_features: hidden,
                        out_features: qkvz_dim,
                        weight_dtype: opts.weight_dtype,
                        has_bias: false,
                    },
                    vec![norm1, w_qkvz],
                    vec![qkvz],
                    Some(layer),
                    format!("layers.{layer}.linear_attn.in_proj_qkvz"),
                );

                let w_ab = g.add_weight(
                    format!("layers.{layer}.linear_attn.in_proj_ab.weight"),
                    opts.weight_dtype,
                    Shape::matrix(ab_dim, hidden),
                    Some(format!(
                        "model.layers.{layer}.linear_attn.in_proj_ab.weight"
                    )),
                );
                let ab = g.add_activation(
                    format!("layers.{layer}.linear_attn.ab"),
                    opts.act_dtype,
                    Shape::tokens(ab_dim),
                );
                g.add_node(
                    OpKind::Linear {
                        in_features: hidden,
                        out_features: ab_dim,
                        weight_dtype: opts.weight_dtype,
                        has_bias: false,
                    },
                    vec![norm1, w_ab],
                    vec![ab],
                    Some(layer),
                    format!("layers.{layer}.linear_attn.in_proj_ab"),
                );

                let conv_w = g.add_weight(
                    format!("layers.{layer}.linear_attn.conv1d.weight"),
                    opts.act_dtype,
                    Shape::matrix(conv_dim, cfg.linear_conv_kernel_dim.max(1)),
                    Some(format!("model.layers.{layer}.linear_attn.conv1d.weight")),
                );
                let conv_state = g.add_state(
                    format!("layers.{layer}.linear_attn.conv_state"),
                    opts.act_dtype,
                    Shape::new(vec![
                        Dim::Batch,
                        Dim::Const(conv_dim),
                        Dim::Const(cfg.linear_conv_kernel_dim.saturating_sub(1).max(1)),
                    ]),
                );
                let conv_out = g.add_activation(
                    format!("layers.{layer}.linear_attn.conv_out"),
                    opts.act_dtype,
                    Shape::tokens(conv_dim),
                );
                g.add_node(
                    OpKind::Conv1d {
                        channels: conv_dim,
                        kernel_size: cfg.linear_conv_kernel_dim.max(1),
                        dilation: 1,
                    },
                    vec![qkvz, conv_w, conv_state],
                    vec![conv_out],
                    Some(layer),
                    format!("layers.{layer}.linear_attn.conv1d"),
                );

                let rec_state = g.add_state(
                    format!("layers.{layer}.linear_attn.recurrent_state"),
                    DType::F16,
                    Shape::new(vec![
                        Dim::Batch,
                        Dim::Const(cfg.linear_num_value_heads),
                        Dim::Const(cfg.linear_key_head_dim),
                        Dim::Const(cfg.linear_value_head_dim),
                    ]),
                );
                let gdn_out = g.add_activation(
                    format!("layers.{layer}.linear_attn.gdn_out"),
                    opts.act_dtype,
                    Shape::tokens(val_dim),
                );
                g.add_node(
                    OpKind::GdnRecurrent {
                        num_key_heads: cfg.linear_num_key_heads,
                        num_value_heads: cfg.linear_num_value_heads,
                        head_dim: cfg.linear_value_head_dim,
                        state_dtype: DType::F16,
                    },
                    vec![conv_out, rec_state, ab],
                    vec![gdn_out],
                    Some(layer),
                    format!("layers.{layer}.linear_attn.gdn"),
                );

                let w_out = g.add_weight(
                    format!("layers.{layer}.linear_attn.out_proj.weight"),
                    opts.weight_dtype,
                    Shape::matrix(hidden, val_dim),
                    Some(format!("model.layers.{layer}.linear_attn.out_proj.weight")),
                );
                let out = g.add_activation(
                    format!("layers.{layer}.linear_attn.out"),
                    opts.act_dtype,
                    Shape::tokens(hidden),
                );
                g.add_node(
                    OpKind::Linear {
                        in_features: val_dim,
                        out_features: hidden,
                        weight_dtype: opts.weight_dtype,
                        has_bias: false,
                    },
                    vec![gdn_out, w_out],
                    vec![out],
                    Some(layer),
                    format!("layers.{layer}.linear_attn.out_proj"),
                );
                out
            }
            Qwen4LayerType::FullAttention => {
                let q_mult = if cfg.output_gate_type.is_some() { 2 } else { 1 };
                let q_dim = cfg.num_attention_heads * cfg.head_dim;
                let kv_dim = cfg.num_key_value_heads * cfg.head_dim;

                let w_q = g.add_weight(
                    format!("layers.{layer}.self_attn.q_proj.weight"),
                    opts.weight_dtype,
                    Shape::matrix(q_dim * q_mult, hidden),
                    Some(format!("model.layers.{layer}.self_attn.q_proj.weight")),
                );
                let q = g.add_activation(
                    format!("layers.{layer}.self_attn.q"),
                    opts.act_dtype,
                    Shape::tokens(q_dim * q_mult),
                );
                g.add_node(
                    OpKind::Linear {
                        in_features: hidden,
                        out_features: q_dim * q_mult,
                        weight_dtype: opts.weight_dtype,
                        has_bias: false,
                    },
                    vec![norm1, w_q],
                    vec![q],
                    Some(layer),
                    format!("layers.{layer}.self_attn.q_proj"),
                );

                let w_k = g.add_weight(
                    format!("layers.{layer}.self_attn.k_proj.weight"),
                    opts.weight_dtype,
                    Shape::matrix(kv_dim, hidden),
                    Some(format!("model.layers.{layer}.self_attn.k_proj.weight")),
                );
                let k = g.add_activation(
                    format!("layers.{layer}.self_attn.k"),
                    opts.act_dtype,
                    Shape::tokens(kv_dim),
                );
                g.add_node(
                    OpKind::Linear {
                        in_features: hidden,
                        out_features: kv_dim,
                        weight_dtype: opts.weight_dtype,
                        has_bias: false,
                    },
                    vec![norm1, w_k],
                    vec![k],
                    Some(layer),
                    format!("layers.{layer}.self_attn.k_proj"),
                );

                let w_v = g.add_weight(
                    format!("layers.{layer}.self_attn.v_proj.weight"),
                    opts.weight_dtype,
                    Shape::matrix(kv_dim, hidden),
                    Some(format!("model.layers.{layer}.self_attn.v_proj.weight")),
                );
                let v = g.add_activation(
                    format!("layers.{layer}.self_attn.v"),
                    opts.act_dtype,
                    Shape::tokens(kv_dim),
                );
                g.add_node(
                    OpKind::Linear {
                        in_features: hidden,
                        out_features: kv_dim,
                        weight_dtype: opts.weight_dtype,
                        has_bias: false,
                    },
                    vec![norm1, w_v],
                    vec![v],
                    Some(layer),
                    format!("layers.{layer}.self_attn.v_proj"),
                );

                let q_rot = g.add_activation(
                    format!("layers.{layer}.self_attn.q_rot"),
                    opts.act_dtype,
                    Shape::tokens(q_dim),
                );
                let k_rot = g.add_activation(
                    format!("layers.{layer}.self_attn.k_rot"),
                    opts.act_dtype,
                    Shape::tokens(kv_dim),
                );
                g.add_node(
                    OpKind::Rope {
                        head_dim: cfg.head_dim,
                        rope_theta: cfg.rope_parameters.rope_theta,
                        partial_rotary_dim: Some(cfg.rotary_dim()),
                        mrope: false,
                    },
                    vec![q, k],
                    vec![q_rot, k_rot],
                    Some(layer),
                    format!("layers.{layer}.self_attn.rope"),
                );

                let kv_cache = g.add_kv_cache(
                    format!("layers.{layer}.self_attn.kv_cache"),
                    opts.kv_dtype,
                    Shape::new(vec![
                        Dim::Batch,
                        Dim::Const(2),
                        Dim::Const(cfg.num_key_value_heads),
                        Dim::Const(opts.kv_cache_len),
                        Dim::Const(cfg.head_dim),
                    ]),
                );
                let ctx = g.add_activation(
                    format!("layers.{layer}.self_attn.ctx"),
                    opts.act_dtype,
                    Shape::tokens(q_dim),
                );
                g.add_node(
                    OpKind::Sdpa {
                        num_q_heads: cfg.num_attention_heads,
                        num_kv_heads: cfg.num_key_value_heads,
                        head_dim: cfg.head_dim,
                        causal: true,
                        sliding_window: None,
                        kv_dtype: opts.kv_dtype,
                        varlen: false,
                    },
                    vec![q_rot, k_rot, v, kv_cache],
                    vec![ctx],
                    Some(layer),
                    format!("layers.{layer}.self_attn.sdpa"),
                );

                let w_o = g.add_weight(
                    format!("layers.{layer}.self_attn.o_proj.weight"),
                    opts.weight_dtype,
                    Shape::matrix(hidden, q_dim),
                    Some(format!("model.layers.{layer}.self_attn.o_proj.weight")),
                );
                let out = g.add_activation(
                    format!("layers.{layer}.self_attn.o_out"),
                    opts.act_dtype,
                    Shape::tokens(hidden),
                );
                g.add_node(
                    OpKind::Linear {
                        in_features: q_dim,
                        out_features: hidden,
                        weight_dtype: opts.weight_dtype,
                        has_bias: false,
                    },
                    vec![ctx, w_o],
                    vec![out],
                    Some(layer),
                    format!("layers.{layer}.self_attn.o_proj"),
                );
                out
            }
        };

        let post_attn = g.add_activation(
            format!("layers.{layer}.attn_residual.out"),
            opts.act_dtype,
            Shape::tokens(hidden),
        );
        g.add_node(
            OpKind::Add,
            vec![residual, attn_out],
            vec![post_attn],
            Some(layer),
            format!("layers.{layer}.attn_residual"),
        );
        residual = post_attn;

        let post_ln_w = g.add_weight(
            format!("layers.{layer}.post_attention_layernorm.weight"),
            opts.act_dtype,
            Shape::vector(hidden),
            Some(format!(
                "model.layers.{layer}.post_attention_layernorm.weight"
            )),
        );
        let norm2 = g.add_activation(
            format!("layers.{layer}.post_attention_layernorm.out"),
            opts.act_dtype,
            Shape::tokens(hidden),
        );
        g.add_node(
            OpKind::RmsNorm {
                eps: cfg.rms_norm_eps,
                one_plus_weight: true,
            },
            vec![residual, post_ln_w],
            vec![norm2],
            Some(layer),
            format!("layers.{layer}.post_attention_layernorm"),
        );

        let w_gate = g.add_weight(
            format!("layers.{layer}.mlp.gate_proj.weight"),
            opts.weight_dtype,
            Shape::matrix(inter, hidden),
            Some(format!("model.layers.{layer}.mlp.gate_proj.weight")),
        );
        let gate = g.add_activation(
            format!("layers.{layer}.mlp.gate"),
            opts.act_dtype,
            Shape::tokens(inter),
        );
        g.add_node(
            OpKind::Linear {
                in_features: hidden,
                out_features: inter,
                weight_dtype: opts.weight_dtype,
                has_bias: false,
            },
            vec![norm2, w_gate],
            vec![gate],
            Some(layer),
            format!("layers.{layer}.mlp.gate_proj"),
        );

        let w_up = g.add_weight(
            format!("layers.{layer}.mlp.up_proj.weight"),
            opts.weight_dtype,
            Shape::matrix(inter, hidden),
            Some(format!("model.layers.{layer}.mlp.up_proj.weight")),
        );
        let up = g.add_activation(
            format!("layers.{layer}.mlp.up"),
            opts.act_dtype,
            Shape::tokens(inter),
        );
        g.add_node(
            OpKind::Linear {
                in_features: hidden,
                out_features: inter,
                weight_dtype: opts.weight_dtype,
                has_bias: false,
            },
            vec![norm2, w_up],
            vec![up],
            Some(layer),
            format!("layers.{layer}.mlp.up_proj"),
        );

        let swiglu = g.add_activation(
            format!("layers.{layer}.mlp.swiglu"),
            opts.act_dtype,
            Shape::tokens(inter),
        );
        g.add_node(
            OpKind::SiluMul,
            vec![gate, up],
            vec![swiglu],
            Some(layer),
            format!("layers.{layer}.mlp.silu_mul"),
        );

        let w_down = g.add_weight(
            format!("layers.{layer}.mlp.down_proj.weight"),
            opts.weight_dtype,
            Shape::matrix(hidden, inter),
            Some(format!("model.layers.{layer}.mlp.down_proj.weight")),
        );
        let ffn_out = g.add_activation(
            format!("layers.{layer}.mlp.down"),
            opts.act_dtype,
            Shape::tokens(hidden),
        );
        g.add_node(
            OpKind::Linear {
                in_features: inter,
                out_features: hidden,
                weight_dtype: opts.weight_dtype,
                has_bias: false,
            },
            vec![swiglu, w_down],
            vec![ffn_out],
            Some(layer),
            format!("layers.{layer}.mlp.down_proj"),
        );

        let post_ffn = g.add_activation(
            format!("layers.{layer}.mlp_residual.out"),
            opts.act_dtype,
            Shape::tokens(hidden),
        );
        g.add_node(
            OpKind::Add,
            vec![residual, ffn_out],
            vec![post_ffn],
            Some(layer),
            format!("layers.{layer}.mlp_residual"),
        );
        residual = post_ffn;
    }

    let final_ln_w = g.add_weight(
        "norm.weight",
        opts.act_dtype,
        Shape::vector(hidden),
        Some("model.norm.weight".to_owned()),
    );
    let final_norm = g.add_activation("final_norm.out", opts.act_dtype, Shape::tokens(hidden));
    g.add_node(
        OpKind::RmsNorm {
            eps: cfg.rms_norm_eps,
            one_plus_weight: true,
        },
        vec![residual, final_ln_w],
        vec![final_norm],
        None,
        "final_norm",
    );

    let lm_w = g.add_weight(
        "lm_head.weight",
        opts.lm_head_dtype,
        Shape::matrix(cfg.vocab_size, hidden),
        Some("lm_head.weight".to_owned()),
    );
    let logits = g.add_activation("logits", DType::F32, Shape::tokens(cfg.vocab_size));
    g.add_node(
        OpKind::LmHead {
            vocab_size: cfg.vocab_size,
            hidden_size: hidden,
            weight_dtype: opts.lm_head_dtype,
        },
        vec![final_norm, lm_w],
        vec![logits],
        None,
        "lm_head",
    );
    g.mark_output(logits);

    if opts.include_sample {
        let tok = g.add_activation("next_token", DType::U32, Shape::new(vec![Dim::BatchSeq]));
        g.add_node(OpKind::Sample, vec![logits], vec![tok], None, "sample");
        g.mark_output(tok);
    }

    g.validate()?;
    Ok(g)
}

/// Runs graph-level co-optimization on a built-in model preset (`qwen4-35b-a3b`, `qwen27b`,
/// `qwen3-4b`, `llama3-8b`, `gemma3-27b`, `deepseek-v3`, `qwen3-30b-a3b`, `inkling2-mini`).
pub fn coopt_model_preset(
    preset_name: &str,
    target: &TargetSpec,
    batch: usize,
    seq_len: usize,
    context_len: usize,
) -> anyhow::Result<CoOptReport> {
    let Some(cfg) = model_config_preset(preset_name) else {
        bail!(
            "unknown model preset {preset_name:?}; built-in presets: {}",
            MODEL_PRESET_NAMES.join(", ")
        );
    };
    let mut report = coopt_model_config(&cfg, target, batch, seq_len, context_len)?;
    preset_name.clone_into(&mut report.model_name);
    Ok(report)
}

/// Runs graph-level co-optimization on a [`ModelConfig`] lowered for `target`.
pub fn coopt_model_config(
    cfg: &ModelConfig,
    target: &TargetSpec,
    batch: usize,
    seq_len: usize,
    context_len: usize,
) -> anyhow::Result<CoOptReport> {
    let graph = build_graph_for_coopt(cfg, target, context_len)?;
    coopt_graph(&graph, target, batch, seq_len, context_len)
}

#[derive(Debug, Clone)]
struct NodeCost {
    weight_bytes: u64,
    bytes_read: u64,
    bytes_written: u64,
    flops: u64,
    grid_ctas: u32,
    blocks_per_sm: u32,
    wave_eff: f64,
    active_sm_pct: f64,
    eff_bw_gbs: f64,
    t_work_us: f64,
    t_overhead_us: f64,
    total_us: f64,
}

/// Evaluates an existing [`ModelGraph`] on `target` at `(batch, seq_len, context_len)` and
/// discovers/quantifies vertical fusions, horizontal GEMV packings, concurrent overlap groups,
/// and small-matrix wave-split opportunities.
#[expect(
    clippy::too_many_lines,
    reason = "Orchestrates per-node physics estimation and all 4 graph co-optimization analyses cleanly."
)]
pub fn coopt_graph(
    graph: &ModelGraph,
    target: &TargetSpec,
    batch: usize,
    seq_len: usize,
    context_len: usize,
) -> anyhow::Result<CoOptReport> {
    ensure!(batch > 0, "batch must be >= 1");
    ensure!(seq_len > 0, "seq_len must be >= 1");
    ensure!(context_len > 0, "context_len must be >= 1");
    target.validate()?;

    let n_nodes = graph.nodes.len();
    let (consumers, producers, output_set) = build_use_def(graph);
    let levels = compute_dag_levels(graph, &producers);

    // Baseline assumes un-overlapped serial dispatch (no PDL / serial Metal encoder).
    let (base_launch_us, base_barrier_us) = launch_overhead_us(target, false, false);
    let base_dispatch_us = base_launch_us + base_barrier_us;
    let (_, opt_barrier_us) =
        launch_overhead_us(target, target.pdl_overlap, target.arch == TargetArch::Metal);

    let node_costs: Vec<NodeCost> = graph
        .nodes
        .iter()
        .map(|node| {
            estimate_node_cost(
                graph,
                node.id,
                target,
                batch,
                seq_len,
                context_len,
                base_dispatch_us,
            )
        })
        .collect();

    let total_weight_bytes_read: u64 = node_costs.iter().map(|c| c.weight_bytes).sum();
    let total_bytes_moved: u64 = node_costs
        .iter()
        .map(|c| c.bytes_read.saturating_add(c.bytes_written))
        .sum();
    let baseline_us: f64 = node_costs.iter().map(|c| c.total_us).sum();

    // -- 1. Vertical Operator Fusion --
    let (vertical_opps, vertical_claimed_nodes, vertical_bytes_saved) = discover_vertical_fusions(
        graph,
        &node_costs,
        &consumers,
        &producers,
        &output_set,
        target,
        batch,
        seq_len,
        base_dispatch_us,
    );

    // -- 2. Horizontal Projection Packing --
    let (horizontal_opps, horizontal_packed_nodes, horizontal_bytes_saved) =
        discover_horizontal_packings(
            graph,
            &node_costs,
            &vertical_claimed_nodes,
            target,
            batch,
            seq_len,
            base_dispatch_us,
        );

    // -- 3. Concurrent Execution Overlap Groups --
    let (concurrent_groups, concurrent_opps) = discover_concurrent_groups(
        graph,
        &node_costs,
        &levels,
        &producers,
        &vertical_claimed_nodes,
        &horizontal_packed_nodes,
        target,
        base_barrier_us.max(opt_barrier_us),
    );

    // -- 4. Small-Matrix Wave-Split Recommendations --
    let (wave_recs, wave_opps) = discover_wave_splits(
        graph,
        &node_costs,
        &vertical_claimed_nodes,
        &horizontal_packed_nodes,
        target,
        batch,
        seq_len,
        context_len,
    );

    let vertical_saved_raw: f64 = vertical_opps.iter().map(|o| o.saved_us).sum();
    let horizontal_saved_raw: f64 = horizontal_opps.iter().map(|o| o.saved_us).sum();
    let concurrent_saved_raw: f64 = concurrent_opps.iter().map(|o| o.saved_us).sum();
    let wave_saved_raw: f64 = wave_opps.iter().map(|o| o.saved_us).sum();

    // Also include PDL / concurrent-encoder dispatch overhead reduction across remaining dispatches.
    let eliminated_barriers: usize = vertical_opps
        .iter()
        .chain(&horizontal_opps)
        .map(|o| o.barriers_saved)
        .sum();
    let remaining_dispatches = n_nodes.saturating_sub(eliminated_barriers).max(1);
    let (opt_l, opt_b) =
        launch_overhead_us(target, target.pdl_overlap, target.arch == TargetArch::Metal);
    let opt_dispatch_us = opt_l + opt_b;

    // Respect hardware roofline lower bound: remaining DRAM bytes cannot move faster than
    // ~96% of target.hbm_bw_gbs (+ minimal dispatch floor).
    let bytes_eliminated = vertical_bytes_saved.saturating_add(horizontal_bytes_saved);
    let remaining_bytes = total_bytes_moved.saturating_sub(bytes_eliminated);
    let roofline_bw_floor_us = (remaining_bytes as f64) / (target.hbm_bw_gbs.max(1.0) * 0.96 * 1e3);
    let dispatch_floor_us = (remaining_dispatches as f64) * opt_dispatch_us * 0.5;
    let physical_floor_us = roofline_bw_floor_us + dispatch_floor_us;

    // Combine savings cleanly; when concurrent overlap + wave splits approach the DRAM bandwidth
    // ceiling, scale concurrent overlap conservatively to account for shared HBM contention.
    let non_overlap_saved = vertical_saved_raw + horizontal_saved_raw + wave_saved_raw;
    let after_non_overlap = (baseline_us - non_overlap_saved).max(physical_floor_us);
    let max_overlap_headroom = (after_non_overlap - physical_floor_us).max(0.0);
    let effective_concurrent_saved = concurrent_saved_raw.min(max_overlap_headroom);
    let cooptimized_us = (after_non_overlap - effective_concurrent_saved).max(physical_floor_us);

    let tokens_per_step = (batch * seq_len) as f64;
    let baseline_ms_per_tok = (baseline_us / 1000.0) / tokens_per_step;
    let cooptimized_ms_per_tok = (cooptimized_us / 1000.0) / tokens_per_step;
    let baseline_tok_s = if baseline_us > 0.0 {
        (tokens_per_step * 1e6) / baseline_us
    } else {
        0.0
    };
    let cooptimized_tok_s = if cooptimized_us > 0.0 {
        (tokens_per_step * 1e6) / cooptimized_us
    } else {
        0.0
    };
    let predicted_speedup = if cooptimized_us > 0.0 {
        baseline_us / cooptimized_us
    } else {
        1.0
    };
    let baseline_bw_pct = if baseline_us > 0.0 {
        ((total_bytes_moved as f64) / (baseline_us * 1e3) / target.hbm_bw_gbs.max(1.0)) * 100.0
    } else {
        0.0
    };
    let cooptimized_bw_pct = if cooptimized_us > 0.0 {
        ((remaining_bytes as f64) / (cooptimized_us * 1e3) / target.hbm_bw_gbs.max(1.0)) * 100.0
    } else {
        0.0
    };

    let mut opportunities = Vec::new();
    opportunities.extend(vertical_opps);
    opportunities.extend(horizontal_opps);
    opportunities.extend(concurrent_opps);
    opportunities.extend(wave_opps);
    opportunities.sort_by(|a, b| {
        b.saved_us
            .total_cmp(&a.saved_us)
            .then_with(|| a.pattern.cmp(&b.pattern))
    });

    Ok(CoOptReport {
        model_name: graph.name.clone(),
        target_id: target.id.clone(),
        target_arch: target.arch,
        batch,
        seq_len,
        context_len,
        total_nodes: n_nodes,
        total_weight_bytes_read,
        total_bytes_moved,
        baseline_us: round2(baseline_us),
        cooptimized_us: round2(cooptimized_us),
        baseline_ms_per_tok: round3(baseline_ms_per_tok),
        cooptimized_ms_per_tok: round3(cooptimized_ms_per_tok),
        predicted_speedup: round3(predicted_speedup),
        baseline_tok_s: round1(baseline_tok_s),
        cooptimized_tok_s: round1(cooptimized_tok_s),
        baseline_bw_pct: round1(baseline_bw_pct),
        cooptimized_bw_pct: round1(cooptimized_bw_pct),
        vertical_fusion_saved_us: round2(vertical_saved_raw),
        horizontal_packing_saved_us: round2(horizontal_saved_raw),
        concurrent_overlap_saved_us: round2(effective_concurrent_saved),
        wave_split_saved_us: round2(wave_saved_raw),
        opportunities,
        concurrent_groups,
        wave_split_recommendations: wave_recs,
    })
}

fn build_use_def(graph: &ModelGraph) -> (Vec<usize>, Vec<Option<usize>>, HashSet<TensorId>) {
    let mut consumers = vec![0usize; graph.tensors.len()];
    let mut producers = vec![None; graph.tensors.len()];
    for (idx, node) in graph.nodes.iter().enumerate() {
        for &inp in &node.inputs {
            consumers[inp.index()] += 1;
        }
        for &out in &node.outputs {
            if producers[out.index()].is_none() {
                producers[out.index()] = Some(idx);
            }
        }
    }
    let outputs: HashSet<TensorId> = graph.outputs.iter().copied().collect();
    (consumers, producers, outputs)
}

fn compute_dag_levels(graph: &ModelGraph, producers: &[Option<usize>]) -> Vec<usize> {
    let mut levels = vec![0usize; graph.nodes.len()];
    let mut last_state_writer: HashMap<TensorId, usize> = HashMap::new();

    for (idx, node) in graph.nodes.iter().enumerate() {
        let mut lvl = 0usize;
        for &inp in &node.inputs {
            if let Some(p) = producers[inp.index()] {
                lvl = lvl.max(levels[p] + 1);
            }
            let kind = graph.tensor(inp).kind;
            if matches!(kind, BufferKind::KvCache | BufferKind::RecurrentState) {
                if let Some(&prev) = last_state_writer.get(&inp) {
                    lvl = lvl.max(levels[prev] + 1);
                }
                last_state_writer.insert(inp, idx);
            }
        }
        levels[idx] = lvl;
    }
    levels
}

#[expect(
    clippy::too_many_lines,
    reason = "Models byte traffic, FLOPs, default grid tiling, and roofline latency for all OpKind variants."
)]
fn estimate_node_cost(
    graph: &ModelGraph,
    node_id: NodeId,
    target: &TargetSpec,
    batch: usize,
    seq_len: usize,
    context_len: usize,
    dispatch_overhead_us: f64,
) -> NodeCost {
    let node = &graph.nodes[node_id.index()];
    let m_tok = batch.saturating_mul(seq_len).max(1);
    let is_prefill = m_tok > 4;

    let act_in_bytes: u64 = node
        .inputs
        .iter()
        .filter(|&&id| graph.tensor(id).kind != BufferKind::Weight)
        .filter(|&&id| {
            !matches!(
                graph.tensor(id).kind,
                BufferKind::KvCache | BufferKind::RecurrentState
            )
        })
        .map(|&id| {
            graph
                .tensor(id)
                .shape
                .byte_size(graph.tensor(id).dtype, batch, seq_len) as u64
        })
        .sum();
    let act_out_bytes: u64 = node
        .outputs
        .iter()
        .map(|&id| {
            graph
                .tensor(id)
                .shape
                .byte_size(graph.tensor(id).dtype, batch, seq_len) as u64
        })
        .sum();

    let mut weight_bytes = 0u64;
    let mut extra_read = 0u64;
    let mut extra_write = 0u64;
    let flops: u64;
    let grid_ctas: u32;
    let mut block_threads = 128u32;
    let mut smem_bytes = 2048usize;
    let mut est_regs = 44u32;
    let mut load_policy = LoadPolicy::CachedCa;
    let mut mma = MmaInst::None;
    let mut extra_dispatch = 0.0f64;

    match &node.op {
        OpKind::Embed { hidden_size, .. } => {
            weight_bytes = (m_tok * *hidden_size * 2) as u64;
            grid_ctas = u32::try_from(m_tok).unwrap_or(u32::MAX);
            flops = (m_tok * *hidden_size) as u64;
        }
        OpKind::RmsNorm { .. }
        | OpKind::FusedAddRmsNorm { .. }
        | OpKind::FusedRmsNormQuant { .. } => {
            let hidden = node
                .outputs
                .first()
                .map_or(2048, |&id| graph.tensor(id).shape.numel(1, 1));
            weight_bytes = (hidden * 2) as u64;
            grid_ctas = u32::try_from(m_tok).unwrap_or(u32::MAX);
            flops = (m_tok * hidden * 6) as u64;
            block_threads = 256;
            est_regs = 32;
        }
        OpKind::Linear {
            in_features,
            out_features,
            weight_dtype,
            ..
        }
        | OpKind::FusedLinearAdd {
            in_features,
            out_features,
            weight_dtype,
        } => {
            weight_bytes = weight_dtype.bytes_for(in_features.saturating_mul(*out_features)) as u64;
            flops = 2u64
                .saturating_mul(m_tok as u64)
                .saturating_mul(*in_features as u64)
                .saturating_mul(*out_features as u64);
            if is_prefill {
                grid_ctas = u32::try_from(m_tok.div_ceil(64) * out_features.div_ceil(64))
                    .unwrap_or(u32::MAX);
                smem_bytes = 24 * 1024;
                mma = default_mma_for(target);
            } else {
                // Default decode GEMV tiling: 16 output rows per CTA/TG.
                grid_ctas = u32::try_from(out_features.div_ceil(16).saturating_mul(m_tok))
                    .unwrap_or(u32::MAX);
                load_policy = LoadPolicy::EvictFirstL2;
            }
        }
        OpKind::FusedHorizontalLinear {
            in_features,
            out_splits,
            weight_dtype,
        } => {
            let total_out: usize = out_splits.iter().sum();
            weight_bytes = weight_dtype.bytes_for(in_features.saturating_mul(total_out)) as u64;
            flops = 2u64
                .saturating_mul(m_tok as u64)
                .saturating_mul(*in_features as u64)
                .saturating_mul(total_out as u64);
            if is_prefill {
                grid_ctas =
                    u32::try_from(m_tok.div_ceil(64) * total_out.div_ceil(64)).unwrap_or(u32::MAX);
                smem_bytes = 24 * 1024;
                mma = default_mma_for(target);
            } else {
                grid_ctas =
                    u32::try_from(total_out.div_ceil(16).saturating_mul(m_tok)).unwrap_or(u32::MAX);
                load_policy = LoadPolicy::EvictFirstL2;
            }
        }
        OpKind::FusedGateUpSilu {
            in_features,
            intermediate_size,
            weight_dtype,
        } => {
            weight_bytes =
                (2 * weight_dtype.bytes_for(in_features.saturating_mul(*intermediate_size))) as u64;
            flops = 4u64
                .saturating_mul(m_tok as u64)
                .saturating_mul(*in_features as u64)
                .saturating_mul(*intermediate_size as u64);
            grid_ctas = if is_prefill {
                u32::try_from(m_tok.div_ceil(64) * intermediate_size.div_ceil(64))
                    .unwrap_or(u32::MAX)
            } else {
                u32::try_from(intermediate_size.div_ceil(16).saturating_mul(m_tok))
                    .unwrap_or(u32::MAX)
            };
            load_policy = LoadPolicy::EvictFirstL2;
        }
        OpKind::LmHead {
            vocab_size,
            hidden_size,
            weight_dtype,
        } => {
            weight_bytes = weight_dtype.bytes_for(vocab_size.saturating_mul(*hidden_size)) as u64;
            flops = 2u64
                .saturating_mul(m_tok as u64)
                .saturating_mul(*vocab_size as u64)
                .saturating_mul(*hidden_size as u64);
            grid_ctas =
                u32::try_from(vocab_size.div_ceil(16).saturating_mul(m_tok)).unwrap_or(u32::MAX);
            load_policy = LoadPolicy::EvictFirstL2;
        }
        OpKind::MoeRoute { num_experts, .. } => {
            let hidden = node
                .inputs
                .first()
                .map_or(2048, |&id| graph.tensor(id).shape.numel(1, 1));
            weight_bytes = (num_experts.saturating_mul(hidden) * 2) as u64;
            // Unfused baseline: router GEMV + separate TopK softmax kernel (adds logit round-trip + 1 barrier).
            let logit_bytes = (m_tok * *num_experts * 4) as u64;
            extra_read = logit_bytes;
            extra_write = logit_bytes;
            extra_dispatch = dispatch_overhead_us;
            flops = 2u64
                .saturating_mul(m_tok as u64)
                .saturating_mul(*num_experts as u64)
                .saturating_mul(hidden as u64);
            // Default 16 rows/TG -> 256/16 = 16 TGs!
            grid_ctas =
                u32::try_from(num_experts.div_ceil(16).saturating_mul(m_tok)).unwrap_or(u32::MAX);
        }
        OpKind::FusedRouterTopK { num_experts, .. } => {
            let hidden = node
                .inputs
                .first()
                .map_or(2048, |&id| graph.tensor(id).shape.numel(1, 1));
            weight_bytes = (num_experts.saturating_mul(hidden) * 2) as u64;
            flops = 2u64
                .saturating_mul(m_tok as u64)
                .saturating_mul(*num_experts as u64)
                .saturating_mul(hidden as u64);
            grid_ctas =
                u32::try_from(num_experts.div_ceil(4).saturating_mul(m_tok)).unwrap_or(u32::MAX);
        }
        OpKind::MoeExpertFfn {
            num_experts,
            top_k,
            hidden_size,
            intermediate_size,
            weight_dtype,
            ..
        } => {
            let active_experts = top_k.saturating_mul(m_tok).min(*num_experts).max(1);
            let single_mat = weight_dtype.bytes_for(hidden_size.saturating_mul(*intermediate_size));
            weight_bytes = (3 * active_experts * single_mat) as u64;
            flops = 6u64
                .saturating_mul(top_k.saturating_mul(m_tok) as u64)
                .saturating_mul(*hidden_size as u64)
                .saturating_mul(*intermediate_size as u64);
            // Two dispatches inside MoE FFN (gate_up + down_combine).
            grid_ctas = u32::try_from(
                (*top_k)
                    .saturating_mul(intermediate_size.div_ceil(16))
                    .saturating_mul(m_tok),
            )
            .unwrap_or(u32::MAX);
            extra_dispatch = dispatch_overhead_us;
            load_policy = LoadPolicy::EvictFirstL2;
            est_regs = 56;
        }
        OpKind::Sdpa {
            num_q_heads,
            num_kv_heads,
            head_dim,
            sliding_window,
            kv_dtype,
            ..
        } => {
            let eff_kv = sliding_window.map_or(context_len, |w| context_len.min(w));
            extra_read =
                (2 * batch * *num_kv_heads * eff_kv * kv_dtype.bytes_for(*head_dim)) as u64;
            flops = 4u64
                .saturating_mul(batch as u64)
                .saturating_mul(seq_len as u64)
                .saturating_mul(*num_q_heads as u64)
                .saturating_mul(eff_kv as u64)
                .saturating_mul(*head_dim as u64);
            // Default unsplit attention: 1 CTA/TG per query head (or KV head group).
            grid_ctas = u32::try_from(batch.saturating_mul(*num_q_heads)).unwrap_or(u32::MAX);
            smem_bytes = 8192;
            est_regs = 56;
        }
        OpKind::Qsa {
            num_q_heads,
            num_kv_heads,
            head_dim,
            topk,
            kv_dtype,
            ..
        } => {
            let eff_kv = context_len.min((*topk).max(1));
            extra_read =
                (2 * batch * *num_kv_heads * eff_kv * kv_dtype.bytes_for(*head_dim)) as u64;
            flops = 4u64
                .saturating_mul(batch as u64)
                .saturating_mul(seq_len as u64)
                .saturating_mul(*num_q_heads as u64)
                .saturating_mul(eff_kv as u64)
                .saturating_mul(*head_dim as u64);
            grid_ctas = u32::try_from(batch.saturating_mul(*num_q_heads)).unwrap_or(u32::MAX);
            smem_bytes = 8192;
            est_regs = 56;
        }
        OpKind::GdnRecurrent {
            num_value_heads,
            head_dim,
            state_dtype,
            ..
        }
        | OpKind::FusedConv1dGdn {
            num_value_heads,
            head_dim,
            state_dtype,
            ..
        } => {
            let state_bytes = (batch
                * *num_value_heads
                * state_dtype.bytes_for(head_dim.saturating_mul(*head_dim)))
                as u64;
            extra_read = state_bytes;
            extra_write = state_bytes;
            flops = 4u64
                .saturating_mul(m_tok as u64)
                .saturating_mul(*num_value_heads as u64)
                .saturating_mul(*head_dim as u64)
                .saturating_mul(*head_dim as u64);
            // Default 1 CTA/TG per recurrent value head (e.g. 32 on A3B, 48 on Qwen27B).
            grid_ctas = u32::try_from(batch.saturating_mul(*num_value_heads)).unwrap_or(u32::MAX);
            smem_bytes = 4096;
            est_regs = 52;
        }
        OpKind::Conv1d {
            channels,
            kernel_size,
            ..
        } => {
            weight_bytes = (channels.saturating_mul(*kernel_size) * 2) as u64;
            let state_bytes = (batch * channels.saturating_mul(*kernel_size) * 2) as u64;
            extra_read = state_bytes;
            extra_write = state_bytes;
            flops = 2u64
                .saturating_mul(m_tok as u64)
                .saturating_mul(*channels as u64)
                .saturating_mul(*kernel_size as u64);
            grid_ctas =
                u32::try_from(channels.div_ceil(256).saturating_mul(m_tok)).unwrap_or(u32::MAX);
            block_threads = 256;
            smem_bytes = 0;
            est_regs = 28;
        }
        OpKind::Rope { head_dim, .. } => {
            let total_elems = node
                .outputs
                .iter()
                .map(|&id| graph.tensor(id).shape.numel(batch, seq_len))
                .sum::<usize>();
            let heads = total_elems.div_ceil((*head_dim).max(1)).max(1);
            grid_ctas = u32::try_from(heads).unwrap_or(u32::MAX);
            flops = (total_elems * 6) as u64;
            est_regs = 32;
        }
        OpKind::SiluMul | OpKind::Gelu | OpKind::Add | OpKind::Mul | OpKind::CastQuant { .. } => {
            let elems = node
                .outputs
                .first()
                .map_or(2048, |&id| graph.tensor(id).shape.numel(batch, seq_len));
            grid_ctas = u32::try_from(elems.div_ceil(256).max(1)).unwrap_or(u32::MAX);
            flops = (elems * 4) as u64;
            block_threads = 256;
            smem_bytes = 0;
            est_regs = 24;
        }
        OpKind::ResidualMix { width } => {
            let elems = node.outputs.first().map_or(2048 * *width, |&id| {
                graph.tensor(id).shape.numel(batch, seq_len)
            });
            grid_ctas = u32::try_from(elems.div_ceil(256).max(1)).unwrap_or(u32::MAX);
            flops = (elems * (*width).max(1) * 2) as u64;
            block_threads = 256;
            smem_bytes = 0;
        }
        OpKind::PleGate { ple_dim } => {
            weight_bytes = (ple_dim.saturating_mul(*ple_dim) * 2) as u64;
            grid_ctas =
                u32::try_from(ple_dim.div_ceil(16).saturating_mul(m_tok)).unwrap_or(u32::MAX);
            flops = (2 * m_tok * ple_dim.saturating_mul(*ple_dim)) as u64;
        }
        OpKind::Sample => {
            grid_ctas = u32::try_from(m_tok).unwrap_or(u32::MAX);
            flops = act_in_bytes / 2;
        }
        _ => {
            grid_ctas = target.sm_count.max(1);
            flops = act_in_bytes;
        }
    }

    let bytes_read = weight_bytes
        .saturating_add(act_in_bytes)
        .saturating_add(extra_read);
    let bytes_written = act_out_bytes.saturating_add(extra_write);
    let total_bytes = bytes_read.saturating_add(bytes_written);

    let bps = estimate_blocks_per_sm(target, block_threads, smem_bytes, est_regs, 2).max(1);
    let waves = compute_wave_metrics(grid_ctas.max(1), target, bps);
    let eff_bw_gbs = effective_bandwidth_gbs(
        target,
        waves,
        block_threads,
        16,
        total_bytes,
        load_policy,
        1,
    );
    let eff_tflops =
        (peak_tflops_for(target, mma) * 0.78 * (waves.active_sm_pct / 100.0).max(0.05)).max(0.01);

    let t_mem_us = (total_bytes as f64) / (eff_bw_gbs * 1e3);
    let t_compute_us = (flops as f64) / (eff_tflops * 1e6);
    let t_work_us = t_mem_us.max(t_compute_us);
    let t_overhead_us = dispatch_overhead_us + extra_dispatch;

    NodeCost {
        weight_bytes,
        bytes_read,
        bytes_written,
        flops,
        grid_ctas: waves.grid_ctas,
        blocks_per_sm: waves.blocks_per_sm,
        wave_eff: waves.wave_efficiency,
        active_sm_pct: waves.active_sm_pct,
        eff_bw_gbs,
        t_work_us,
        t_overhead_us,
        total_us: t_work_us + t_overhead_us,
    }
}

const fn default_mma_for(target: &TargetSpec) -> MmaInst {
    match target.arch {
        TargetArch::CudaSm90a => MmaInst::CudaWgmmaSm90,
        TargetArch::CudaSm100a
        | TargetArch::CudaSm120a
        | TargetArch::CudaSm121a
        | TargetArch::CudaSm89
        | TargetArch::CudaSm86
        | TargetArch::CudaSm80 => MmaInst::CudaM16n8k16Bf16,
        TargetArch::CudaSm75 => MmaInst::CudaM16n8k8F16,
        TargetArch::Metal => MmaInst::MetalSimdgroup8x8,
        TargetArch::RocmGfx1201 | TargetArch::VulkanCoopMat => MmaInst::VulkanCoopMat16x16,
        TargetArch::LevelZero
        | TargetArch::WebGpu
        | TargetArch::WebGl2
        | TargetArch::CpuAvx512
        | TargetArch::CpuAvx2
        | TargetArch::CpuNeon => MmaInst::None,
    }
}

#[derive(Default)]
struct OppAccum {
    occurrences: usize,
    sample_nodes: Vec<String>,
    bytes_saved: u64,
    barriers_saved: usize,
    saved_us: f64,
    recommendation: String,
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "Detects all canonical vertical fusion patterns across the SSA DAG in one pass."
)]
fn discover_vertical_fusions(
    graph: &ModelGraph,
    costs: &[NodeCost],
    consumers: &[usize],
    producers: &[Option<usize>],
    outputs: &HashSet<TensorId>,
    target: &TargetSpec,
    batch: usize,
    seq_len: usize,
    dispatch_us: f64,
) -> (Vec<CoOptOpportunity>, HashSet<usize>, u64) {
    let mut accums: BTreeMap<String, OppAccum> = BTreeMap::new();
    let mut claimed: HashSet<usize> = HashSet::new();
    let mut total_bytes_saved = 0u64;

    let is_single_act = |tid: TensorId| -> bool {
        graph.tensor(tid).kind == BufferKind::Activation
            && consumers[tid.index()] == 1
            && !outputs.contains(&tid)
    };
    let tensor_bytes = |tid: TensorId| -> u64 {
        let t = graph.tensor(tid);
        t.shape.byte_size(t.dtype, batch, seq_len) as u64
    };

    let mut record = |pattern: &str,
                      nodes: Vec<String>,
                      bytes: u64,
                      barriers: usize,
                      saved_us: f64,
                      rec: String| {
        total_bytes_saved = total_bytes_saved.saturating_add(bytes);
        let entry = accums.entry(pattern.to_owned()).or_default();
        entry.occurrences += 1;
        if entry.sample_nodes.is_empty() {
            entry.sample_nodes = nodes;
            entry.recommendation = rec;
        }
        entry.bytes_saved = entry.bytes_saved.saturating_add(bytes);
        entry.barriers_saved += barriers;
        entry.saved_us += saved_us;
    };

    // Pass A: Gate+Up+SiLU (3 -> 1) and Gate+Up+GeGLU (4 -> 1)
    for (idx, node) in graph.nodes.iter().enumerate() {
        if node.op == OpKind::SiluMul && node.inputs.len() == 2 {
            let (g_t, u_t) = (node.inputs[0], node.inputs[1]);
            if g_t != u_t
                && is_single_act(g_t)
                && is_single_act(u_t)
                && let (Some(g_idx), Some(u_idx)) = (producers[g_t.index()], producers[u_t.index()])
                && !claimed.contains(&g_idx)
                && !claimed.contains(&u_idx)
                && matches!(graph.nodes[g_idx].op, OpKind::Linear { .. })
                && matches!(graph.nodes[u_idx].op, OpKind::Linear { .. })
                && graph.nodes[g_idx].inputs.first() == graph.nodes[u_idx].inputs.first()
            {
                let x_bytes = graph.nodes[g_idx]
                    .inputs
                    .first()
                    .map_or(0, |&x| tensor_bytes(x));
                let inter_bytes = 2 * (tensor_bytes(g_t) + tensor_bytes(u_t)) + x_bytes;
                let bw = costs[idx].eff_bw_gbs.max(target.hbm_bw_gbs * 0.5);
                let saved = (inter_bytes as f64) / (bw * 1e3) + 2.0 * dispatch_us;
                let cap = costs[idx].total_us
                    + costs[u_idx].t_overhead_us
                    + 0.25 * costs[g_idx].t_work_us;
                claimed.insert(g_idx);
                claimed.insert(u_idx);
                claimed.insert(idx);
                record(
                    "Gate+Up+SiLU",
                    vec![
                        graph.nodes[g_idx].label.clone(),
                        graph.nodes[u_idx].label.clone(),
                        node.label.clone(),
                    ],
                    inter_bytes,
                    2,
                    saved.min(cap),
                    "Fuse gate_proj + up_proj + SiluMul into single dual-accumulator SwiGLU kernel"
                        .to_owned(),
                );
            }
        }
    }

    // Pass B1: Add+RmsNorm (runs before Linear+ResidualAdd, matching lowering.rs pass order)
    for (idx, node) in graph.nodes.iter().enumerate() {
        if claimed.contains(&idx) {
            continue;
        }
        if matches!(node.op, OpKind::RmsNorm { .. })
            && let Some(&in_t) = node.inputs.first()
            && graph.tensor(in_t).kind == BufferKind::Activation
            && !outputs.contains(&in_t)
            && let Some(p_idx) = producers[in_t.index()]
            && !claimed.contains(&p_idx)
            && graph.nodes[p_idx].op == OpKind::Add
        {
            // Single-use Add->RmsNorm eliminates both write+read (2x); residual-carrying
            // Add->RmsNorm writes the updated residual once and eliminates the RmsNorm read (1x) + 1 barrier.
            let mult = if consumers[in_t.index()] == 1 { 2 } else { 1 };
            let bytes = mult * tensor_bytes(in_t);
            let bw = target.hbm_bw_gbs * 0.75;
            let saved = ((bytes as f64) / (bw * 1e3) + dispatch_us)
                .min(costs[p_idx].total_us + costs[idx].t_overhead_us);
            claimed.insert(p_idx);
            claimed.insert(idx);
            record(
                "Add+RmsNorm",
                vec![graph.nodes[p_idx].label.clone(), node.label.clone()],
                bytes,
                1,
                saved,
                "Fuse residual Add + RmsNorm into dual-output FusedAddRmsNorm (eliminates global read + 1 barrier)".to_owned(),
            );
        }
    }

    // Pass B2: Remaining pairwise producer -> consumer fusions
    for (idx, node) in graph.nodes.iter().enumerate() {
        if claimed.contains(&idx) {
            continue;
        }
        match &node.op {
            OpKind::CastQuant { dst_dtype } => {
                if let Some(&in_t) = node.inputs.first()
                    && is_single_act(in_t)
                    && let Some(p_idx) = producers[in_t.index()]
                    && !claimed.contains(&p_idx)
                    && matches!(graph.nodes[p_idx].op, OpKind::RmsNorm { .. })
                {
                    let bytes = 2 * tensor_bytes(in_t);
                    let bw = target.hbm_bw_gbs * 0.75;
                    let saved =
                        ((bytes as f64) / (bw * 1e3) + dispatch_us).min(costs[idx].total_us);
                    claimed.insert(p_idx);
                    claimed.insert(idx);
                    record(
                        "RmsNorm+Quant",
                        vec![graph.nodes[p_idx].label.clone(), node.label.clone()],
                        bytes,
                        1,
                        saved,
                        format!(
                            "Fuse RmsNorm + CastQuant({dst_dtype}) into single FusedRmsNormQuant kernel"
                        ),
                    );
                }
            }
            OpKind::GdnRecurrent { .. } => {
                if let Some(&in_t) = node.inputs.first()
                    && is_single_act(in_t)
                    && let Some(p_idx) = producers[in_t.index()]
                    && !claimed.contains(&p_idx)
                    && matches!(graph.nodes[p_idx].op, OpKind::Conv1d { .. })
                {
                    let bytes = 2 * tensor_bytes(in_t);
                    let bw = target.hbm_bw_gbs * 0.75;
                    let saved =
                        ((bytes as f64) / (bw * 1e3) + dispatch_us).min(costs[p_idx].total_us);
                    claimed.insert(p_idx);
                    claimed.insert(idx);
                    record(
                        "Conv1d+Gdn",
                        vec![graph.nodes[p_idx].label.clone(), node.label.clone()],
                        bytes,
                        1,
                        saved,
                        "Fuse causal Conv1d+SiLU directly into GdnRecurrent step prologue"
                            .to_owned(),
                    );
                }
            }
            OpKind::MoeRoute {
                num_experts, top_k, ..
            } => {
                let bytes = (2 * batch * seq_len * *num_experts * 4) as u64;
                let bw = target.hbm_bw_gbs * 0.70;
                let saved =
                    ((bytes as f64) / (bw * 1e3) + dispatch_us).min(costs[idx].t_overhead_us);
                record(
                    "Router+TopK",
                    vec![node.label.clone()],
                    bytes,
                    1,
                    saved,
                    format!(
                        "Fuse router GEMV ([{num_experts}]) + top-{top_k} softmax in registers/SMEM"
                    ),
                );
            }
            OpKind::Add => {
                if node.inputs.len() == 2 {
                    let cand = [node.inputs[1], node.inputs[0]]
                        .into_iter()
                        .find_map(|tid| {
                            if !is_single_act(tid) {
                                return None;
                            }
                            let p_idx = producers[tid.index()]?;
                            if claimed.contains(&p_idx) {
                                return None;
                            }
                            if matches!(graph.nodes[p_idx].op, OpKind::Linear { .. }) {
                                Some((p_idx, tid))
                            } else {
                                None
                            }
                        });
                    if let Some((p_idx, mid_t)) = cand {
                        let bytes = 2 * tensor_bytes(mid_t);
                        let bw = target.hbm_bw_gbs * 0.75;
                        let saved =
                            ((bytes as f64) / (bw * 1e3) + dispatch_us).min(costs[idx].total_us);
                        claimed.insert(p_idx);
                        claimed.insert(idx);
                        record(
                            "Linear+ResidualAdd",
                            vec![graph.nodes[p_idx].label.clone(), node.label.clone()],
                            bytes,
                            1,
                            saved,
                            "Fuse residual Add into preceding Linear epilogue (FusedLinearAdd)"
                                .to_owned(),
                        );
                    }
                }
            }
            OpKind::Sdpa { .. } | OpKind::Qsa { .. } => {
                if node.inputs.len() >= 2
                    && is_single_act(node.inputs[0])
                    && let Some(p_idx) = producers[node.inputs[0].index()]
                    && !claimed.contains(&p_idx)
                    && matches!(graph.nodes[p_idx].op, OpKind::Rope { .. })
                {
                    let bytes = 2 * (tensor_bytes(node.inputs[0]) + tensor_bytes(node.inputs[1]));
                    let bw = target.hbm_bw_gbs * 0.75;
                    let saved =
                        ((bytes as f64) / (bw * 1e3) + dispatch_us).min(costs[p_idx].total_us);
                    claimed.insert(p_idx);
                    record(
                        "Rope+Attention",
                        vec![graph.nodes[p_idx].label.clone(), node.label.clone()],
                        bytes,
                        1,
                        saved,
                        "Fuse partial RoPE + QK-norm + KV-write before/with attention decode"
                            .to_owned(),
                    );
                }
            }
            _ => {}
        }
    }

    let opps = accums
        .into_iter()
        .map(|(pattern, acc)| CoOptOpportunity {
            kind: CoOptKind::VerticalFusion,
            pattern,
            occurrences: acc.occurrences,
            sample_nodes: acc.sample_nodes,
            bytes_saved: acc.bytes_saved,
            barriers_saved: acc.barriers_saved,
            saved_us: round2(acc.saved_us),
            recommendation: acc.recommendation,
        })
        .collect();

    (opps, claimed, total_bytes_saved)
}

#[expect(
    clippy::too_many_lines,
    reason = "Groups sibling Linear projections sharing input activations and computes exact packing gains."
)]
fn discover_horizontal_packings(
    graph: &ModelGraph,
    costs: &[NodeCost],
    vertical_claimed: &HashSet<usize>,
    target: &TargetSpec,
    batch: usize,
    seq_len: usize,
    dispatch_us: f64,
) -> (Vec<CoOptOpportunity>, HashSet<usize>, u64) {
    // Group sibling Linear nodes by (input_tensor, weight_dtype, layer).
    let mut groups: BTreeMap<(TensorId, String, Option<usize>), Vec<usize>> = BTreeMap::new();
    for (idx, node) in graph.nodes.iter().enumerate() {
        if vertical_claimed.contains(&idx) {
            continue;
        }
        if let OpKind::Linear { weight_dtype, .. } = node.op
            && let Some(&in_tid) = node.inputs.first()
        {
            groups
                .entry((in_tid, weight_dtype.label().to_owned(), node.layer))
                .or_default()
                .push(idx);
        }
    }

    let mut accums: BTreeMap<String, OppAccum> = BTreeMap::new();
    let mut packed_nodes: HashSet<usize> = HashSet::new();
    let mut total_bytes_saved = 0u64;
    let m_tok = batch.saturating_mul(seq_len).max(1);

    for ((in_tid, _, _), indices) in groups {
        if indices.len() < 2 {
            continue;
        }
        for &i in &indices {
            packed_nodes.insert(i);
        }

        let in_desc = graph.tensor(in_tid);
        let x_bytes = in_desc.shape.byte_size(in_desc.dtype, batch, seq_len) as u64;
        let k_siblings = indices.len();
        let saved_x_bytes = ((k_siblings - 1) as u64).saturating_mul(x_bytes);
        let barriers = k_siblings - 1;

        let mut total_out_features = 0usize;
        let mut total_weight_bytes = 0u64;
        let mut total_flops = 0u64;
        let mut sum_work_us = 0.0f64;
        let mut short_names = Vec::with_capacity(k_siblings);

        for &idx in &indices {
            let node = &graph.nodes[idx];
            if let OpKind::Linear { out_features, .. } = node.op {
                total_out_features += out_features;
            }
            total_weight_bytes = total_weight_bytes.saturating_add(costs[idx].weight_bytes);
            total_flops = total_flops.saturating_add(costs[idx].flops);
            sum_work_us += costs[idx].t_work_us;
            short_names.push(short_op_suffix(&node.label));
        }

        let packed_ctas = if m_tok > 4 {
            u32::try_from(m_tok.div_ceil(64) * total_out_features.div_ceil(64)).unwrap_or(u32::MAX)
        } else {
            u32::try_from(total_out_features.div_ceil(16).saturating_mul(m_tok)).unwrap_or(u32::MAX)
        };
        let bps = estimate_blocks_per_sm(target, 128, 2048, 44, 2).max(1);
        let packed_waves = compute_wave_metrics(packed_ctas.max(1), target, bps);
        let total_out_bytes: u64 = indices.iter().map(|&i| costs[i].bytes_written).sum();
        let packed_bytes = total_weight_bytes
            .saturating_add(x_bytes)
            .saturating_add(total_out_bytes);
        let packed_bw = effective_bandwidth_gbs(
            target,
            packed_waves,
            128,
            16,
            packed_bytes,
            LoadPolicy::EvictFirstL2,
            1,
        );
        let packed_tflops = (peak_tflops_for(
            target,
            if m_tok > 4 {
                default_mma_for(target)
            } else {
                MmaInst::None
            },
        ) * 0.78)
            .max(0.01);
        let packed_work_us = ((packed_bytes as f64) / (packed_bw * 1e3))
            .max((total_flops as f64) / (packed_tflops * 1e6));

        let wave_gain_us = (sum_work_us - packed_work_us).max(0.0);
        let reuse_us = (saved_x_bytes as f64) / (target.hbm_bw_gbs.max(1.0) * 1e3);
        let saved_us = (barriers as f64) * dispatch_us + reuse_us + wave_gain_us;

        let pattern = canonical_packing_pattern(&short_names);
        total_bytes_saved = total_bytes_saved.saturating_add(saved_x_bytes);
        let entry = accums.entry(pattern.clone()).or_default();
        entry.occurrences += 1;
        if entry.sample_nodes.is_empty() {
            entry.sample_nodes = indices
                .iter()
                .map(|&i| graph.nodes[i].label.clone())
                .collect();
            entry.recommendation = format!(
                "Pack {} into 1 horizontal GEMV (N={total_out_features}, {} CTAs, wave_eff {:.1}%)",
                pattern,
                packed_waves.grid_ctas,
                packed_waves.wave_efficiency * 100.0
            );
        }
        entry.bytes_saved = entry.bytes_saved.saturating_add(saved_x_bytes);
        entry.barriers_saved += barriers;
        entry.saved_us += saved_us;
    }

    let opps = accums
        .into_iter()
        .map(|(pattern, acc)| CoOptOpportunity {
            kind: CoOptKind::HorizontalPacking,
            pattern,
            occurrences: acc.occurrences,
            sample_nodes: acc.sample_nodes,
            bytes_saved: acc.bytes_saved,
            barriers_saved: acc.barriers_saved,
            saved_us: round2(acc.saved_us),
            recommendation: acc.recommendation,
        })
        .collect();

    (opps, packed_nodes, total_bytes_saved)
}

#[derive(Default)]
struct GroupAccum {
    dag_level: usize,
    occurrences: usize,
    branch_a_nodes: Vec<String>,
    branch_b_nodes: Vec<String>,
    branch_a_us_sum: f64,
    branch_b_us_sum: f64,
    barrier_saved_us: f64,
    total_saved_us: f64,
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "Detects independent fork-join subgraphs (e.g. routed_moe || shared_expert) and concurrent sibling dispatches."
)]
fn discover_concurrent_groups(
    graph: &ModelGraph,
    costs: &[NodeCost],
    levels: &[usize],
    producers: &[Option<usize>],
    vertical_claimed: &HashSet<usize>,
    horizontal_packed: &HashSet<usize>,
    target: &TargetSpec,
    barrier_us: f64,
) -> (Vec<ConcurrentGroup>, Vec<CoOptOpportunity>) {
    let mechanism = match target.arch {
        TargetArch::Metal => "MTLDispatchTypeConcurrent",
        TargetArch::CudaSm120a
        | TargetArch::CudaSm121a
        | TargetArch::CudaSm100a
        | TargetArch::CudaSm90a => "CUDA PDL + dual-stream",
        TargetArch::CudaSm89
        | TargetArch::CudaSm86
        | TargetArch::CudaSm80
        | TargetArch::CudaSm75 => "CUDA dual-stream",
        TargetArch::RocmGfx1201 => "ROCm HIP dual-stream",
        TargetArch::VulkanCoopMat => "Vulkan async compute",
        TargetArch::LevelZero => "Level Zero command list",
        TargetArch::WebGpu => "WebGPU compute pass",
        TargetArch::WebGl2 => "WebGL2 render pass",
        TargetArch::CpuAvx512 | TargetArch::CpuAvx2 | TargetArch::CpuNeon => "CPU parallel task",
    };

    let mut groups: BTreeMap<String, GroupAccum> = BTreeMap::new();
    let mut covered_join_branches: HashSet<usize> = HashSet::new();

    // 1. Fork-join multi-node independent subgraphs joining at Add / Sdpa / Qsa / GdnRecurrent.
    for (join_idx, join_node) in graph.nodes.iter().enumerate() {
        let candidate_pair: Option<(usize, usize)> = match &join_node.op {
            OpKind::Add if join_node.inputs.len() == 2 => {
                match (
                    producers[join_node.inputs[0].index()],
                    producers[join_node.inputs[1].index()],
                ) {
                    (Some(a), Some(b)) if a != b => Some((a, b)),
                    _ => None,
                }
            }
            OpKind::GdnRecurrent { .. } if join_node.inputs.len() >= 3 => {
                // `conv_out` (branch A: in_proj_qkvz -> conv1d) || `ab` (branch B: in_proj_ab)
                match (
                    producers[join_node.inputs[0].index()],
                    producers[join_node.inputs[2].index()],
                ) {
                    (Some(a), Some(b)) if a != b => Some((a, b)),
                    _ => None,
                }
            }
            _ => None,
        };

        let Some((end_a, end_b)) = candidate_pair else {
            continue;
        };

        // Walk backward within the same layer to find the immediate branches up to their common ancestor.
        let layer = join_node.layer;
        let anc_a = collect_layer_ancestors(graph, producers, end_a, layer);
        let anc_b = collect_layer_ancestors(graph, producers, end_b, layer);
        let mut only_a: Vec<usize> = anc_a
            .iter()
            .copied()
            .filter(|n| !anc_b.contains(n))
            .collect();
        let mut only_b: Vec<usize> = anc_b
            .iter()
            .copied()
            .filter(|n| !anc_a.contains(n))
            .collect();
        only_a.sort_unstable();
        only_b.sort_unstable();

        // Both branches must contain non-trivial work (and not just a bare residual skip connection).
        if only_a.is_empty() || only_b.is_empty() {
            continue;
        }
        // Skip if every node in either branch was already horizontally packed with the other branch.
        if only_a.len() == 1
            && only_b.len() == 1
            && horizontal_packed.contains(&only_a[0])
            && horizontal_packed.contains(&only_b[0])
        {
            continue;
        }

        let t_a: f64 = only_a.iter().map(|&i| costs[i].total_us).sum();
        let t_b: f64 = only_b.iter().map(|&i| costs[i].total_us).sum();
        if t_a < 1.0 || t_b < 1.0 {
            continue;
        }

        let name = classify_concurrent_pair(graph, &only_a, &only_b);
        let saved = t_a.min(t_b) + barrier_us;
        let min_lvl = only_a
            .iter()
            .chain(&only_b)
            .map(|&i| levels[i])
            .min()
            .unwrap_or(levels[join_idx]);

        for &n in only_a.iter().chain(&only_b) {
            covered_join_branches.insert(n);
        }

        let entry = groups.entry(name).or_default();
        entry.occurrences += 1;
        if entry.branch_a_nodes.is_empty() {
            entry.dag_level = min_lvl;
            entry.branch_a_nodes = only_a
                .iter()
                .map(|&i| graph.nodes[i].label.clone())
                .collect();
            entry.branch_b_nodes = only_b
                .iter()
                .map(|&i| graph.nodes[i].label.clone())
                .collect();
            entry.barrier_saved_us = barrier_us;
        }
        entry.branch_a_us_sum += t_a;
        entry.branch_b_us_sum += t_b;
        entry.total_saved_us += saved;
    }

    // 2. Remaining independent same-level sibling pairs not already packed, vertically fused, or covered above.
    let mut by_level: BTreeMap<(Option<usize>, usize), Vec<usize>> = BTreeMap::new();
    for (idx, &lvl) in levels.iter().enumerate() {
        if covered_join_branches.contains(&idx)
            || horizontal_packed.contains(&idx)
            || vertical_claimed.contains(&idx)
        {
            continue;
        }
        by_level
            .entry((graph.nodes[idx].layer, lvl))
            .or_default()
            .push(idx);
    }
    for ((_, lvl), nodes) in by_level {
        if nodes.len() < 2 {
            continue;
        }
        let a = nodes[0];
        let b = nodes[1];
        if costs[a].total_us < 1.0 || costs[b].total_us < 1.0 {
            continue;
        }
        let name = format!(
            "{} || {}",
            short_op_suffix(&graph.nodes[a].label),
            short_op_suffix(&graph.nodes[b].label)
        );
        let saved = costs[a].total_us.min(costs[b].total_us) + barrier_us;
        let entry = groups.entry(name).or_default();
        entry.occurrences += 1;
        if entry.branch_a_nodes.is_empty() {
            entry.dag_level = lvl;
            entry.branch_a_nodes = vec![graph.nodes[a].label.clone()];
            entry.branch_b_nodes = vec![graph.nodes[b].label.clone()];
            entry.barrier_saved_us = barrier_us;
        }
        entry.branch_a_us_sum += costs[a].total_us;
        entry.branch_b_us_sum += costs[b].total_us;
        entry.total_saved_us += saved;
    }

    let mut out_groups = Vec::with_capacity(groups.len());
    let mut out_opps = Vec::with_capacity(groups.len());
    for (name, acc) in groups {
        let occ = acc.occurrences.max(1);
        let avg_a = acc.branch_a_us_sum / (occ as f64);
        let avg_b = acc.branch_b_us_sum / (occ as f64);
        let sample: Vec<String> = acc
            .branch_a_nodes
            .iter()
            .take(2)
            .chain(acc.branch_b_nodes.iter().take(2))
            .cloned()
            .collect();
        out_opps.push(CoOptOpportunity {
            kind: CoOptKind::ConcurrentOverlap,
            pattern: name.clone(),
            occurrences: occ,
            sample_nodes: sample,
            bytes_saved: 0,
            barriers_saved: occ,
            saved_us: round2(acc.total_saved_us),
            recommendation: format!(
                "Dispatch {name} concurrently via {mechanism} (overlap min({avg_a:.1}, {avg_b:.1}) + {:.2} us barrier)",
                acc.barrier_saved_us
            ),
        });
        out_groups.push(ConcurrentGroup {
            name,
            dag_level: acc.dag_level,
            occurrences: occ,
            mechanism: mechanism.to_owned(),
            branch_a_nodes: acc.branch_a_nodes,
            branch_b_nodes: acc.branch_b_nodes,
            branch_a_us: round2(avg_a),
            branch_b_us: round2(avg_b),
            barrier_saved_us: round2(acc.barrier_saved_us),
            total_saved_us: round2(acc.total_saved_us),
        });
    }

    out_groups.sort_by(|a, b| b.total_saved_us.total_cmp(&a.total_saved_us));
    (out_groups, out_opps)
}

fn collect_layer_ancestors(
    graph: &ModelGraph,
    producers: &[Option<usize>],
    start: usize,
    layer: Option<usize>,
) -> HashSet<usize> {
    let mut visited = HashSet::new();
    let mut stack = vec![start];
    while let Some(cur) = stack.pop() {
        if graph.nodes[cur].layer != layer || !visited.insert(cur) {
            continue;
        }
        for &inp in &graph.nodes[cur].inputs {
            if let Some(p) = producers[inp.index()]
                && graph.nodes[p].layer == layer
            {
                stack.push(p);
            }
        }
    }
    visited
}

fn classify_concurrent_pair(graph: &ModelGraph, a: &[usize], b: &[usize]) -> String {
    let has_moe = |xs: &[usize]| {
        xs.iter().any(|&i| {
            matches!(
                graph.nodes[i].op,
                OpKind::MoeExpertFfn { .. }
                    | OpKind::MoeRoute { .. }
                    | OpKind::FusedRouterTopK { .. }
            )
        })
    };
    let has_shared = |xs: &[usize]| {
        xs.iter()
            .any(|&i| graph.nodes[i].label.contains("shared_expert"))
    };
    if (has_moe(a) && has_shared(b)) || (has_moe(b) && has_shared(a)) {
        return "routed_moe || shared_expert".to_owned();
    }
    let label_a = a
        .iter()
        .map(|&i| short_op_suffix(&graph.nodes[i].label))
        .next()
        .unwrap_or_else(|| "branch_a".to_owned());
    let label_b = b
        .iter()
        .map(|&i| short_op_suffix(&graph.nodes[i].label))
        .next()
        .unwrap_or_else(|| "branch_b".to_owned());
    format!("{label_a} || {label_b}")
}

struct SplitAccum {
    sample_node: String,
    occurrences: usize,
    default_ctas: u32,
    recommended_ctas: u32,
    before_wave_eff: f64,
    after_wave_eff: f64,
    before_active_sm_pct: f64,
    after_active_sm_pct: f64,
    total_saved_us: f64,
    recommendation: String,
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "Evaluates wave-underutilized graph nodes and recommends exact rows_per_tg / split_k / split_kv / split_d schedules."
)]
fn discover_wave_splits(
    graph: &ModelGraph,
    costs: &[NodeCost],
    vertical_claimed: &HashSet<usize>,
    horizontal_packed: &HashSet<usize>,
    target: &TargetSpec,
    batch: usize,
    seq_len: usize,
    _context_len: usize,
) -> (Vec<WaveSplitRecommendation>, Vec<CoOptOpportunity>) {
    if target.arch.is_cpu() {
        return (Vec::new(), Vec::new());
    }

    let mut accums: BTreeMap<String, SplitAccum> = BTreeMap::new();
    let sm = target.sm_count.max(1);
    let m_tok = batch.saturating_mul(seq_len).max(1);

    for (idx, node) in graph.nodes.iter().enumerate() {
        let c = &costs[idx];
        // Skip nodes already horizontally packed or vertically fused into a dual-proj SwiGLU kernel,
        // and skip negligible single-element ops like Sample/Embed/RmsNorm.
        if horizontal_packed.contains(&idx)
            || (vertical_claimed.contains(&idx) && matches!(node.op, OpKind::Linear { .. }))
        {
            continue;
        }
        if matches!(
            node.op,
            OpKind::Embed { .. }
                | OpKind::Sample
                | OpKind::RmsNorm { .. }
                | OpKind::Add
                | OpKind::Mul
                | OpKind::SiluMul
                | OpKind::Gelu
                | OpKind::CastQuant { .. }
                | OpKind::ResidualMix { .. }
                | OpKind::FusedAddRmsNorm { .. }
                | OpKind::FusedRmsNormQuant { .. }
        ) {
            continue;
        }
        if c.wave_eff >= 0.75 && c.active_sm_pct >= 75.0 {
            continue;
        }

        let target_ctas = sm.saturating_mul(c.blocks_per_sm.min(2)).max(sm);
        let (op_pattern, best_ctas, rec_text) = match &node.op {
            OpKind::MoeRoute { num_experts, .. } => {
                let hidden = node
                    .inputs
                    .first()
                    .map_or(2048, |&id| graph.tensor(id).shape.numel(1, 1));
                let best_rows = [8usize, 4, 2, 1]
                    .into_iter()
                    .find(|&r| num_experts.div_ceil(r) * m_tok >= sm as usize)
                    .unwrap_or(1);
                let base_ctas =
                    u32::try_from(num_experts.div_ceil(best_rows) * m_tok).unwrap_or(sm);
                let split_k = if base_ctas < sm {
                    sm.div_ceil(base_ctas).next_power_of_two().min(8)
                } else {
                    1
                };
                let rec_ctas = base_ctas.saturating_mul(split_k);
                let pat = format!("MoeRoute [{num_experts}x{hidden}]");
                let rec = if split_k > 1 {
                    format!(
                        "reduce rows_per_tg 16->{best_rows} + split_k={split_k} ({rec_ctas} TGs)"
                    )
                } else {
                    format!("reduce rows_per_tg 16->{best_rows} ({rec_ctas} TGs)")
                };
                (pat, rec_ctas, rec)
            }
            OpKind::GdnRecurrent {
                num_value_heads,
                head_dim,
                ..
            } => {
                let base = u32::try_from(batch.saturating_mul(*num_value_heads)).unwrap_or(1);
                let split_d = [2u32, 4, 8]
                    .into_iter()
                    .max_by(|&a, &b| {
                        let wa =
                            compute_wave_metrics(base.saturating_mul(a), target, c.blocks_per_sm);
                        let wb =
                            compute_wave_metrics(base.saturating_mul(b), target, c.blocks_per_sm);
                        wa.wave_efficiency
                            .total_cmp(&wb.wave_efficiency)
                            .then_with(|| wa.active_sm_pct.total_cmp(&wb.active_sm_pct))
                    })
                    .unwrap_or(2);
                let rec_ctas = base.saturating_mul(split_d);
                let pat = format!("GdnRecurrent [{num_value_heads}h x {head_dim}]");
                let rec = format!(
                    "tile head_dim={head_dim} with split_d={split_d} ({} rows/TG -> {rec_ctas} CTAs)",
                    head_dim / (split_d as usize).max(1)
                );
                (pat, rec_ctas, rec)
            }
            OpKind::Sdpa {
                num_q_heads,
                head_dim,
                ..
            } => {
                let base = u32::try_from(batch.saturating_mul(*num_q_heads)).unwrap_or(1);
                let split_kv = target_ctas
                    .div_ceil(base.max(1))
                    .max(2)
                    .next_power_of_two()
                    .min(32);
                let rec_ctas = base.saturating_mul(split_kv);
                let pat = format!("Sdpa [{num_q_heads}Q x d={head_dim}]");
                let rec = format!("enable FlashDecoding split_kv={split_kv} ({rec_ctas} CTAs)");
                (pat, rec_ctas, rec)
            }
            OpKind::Qsa {
                num_q_heads,
                head_dim,
                ..
            } => {
                let base = u32::try_from(batch.saturating_mul(*num_q_heads)).unwrap_or(1);
                let split_kv = target_ctas
                    .div_ceil(base.max(1))
                    .max(2)
                    .next_power_of_two()
                    .min(32);
                let rec_ctas = base.saturating_mul(split_kv);
                let pat = format!("Qsa [{num_q_heads}Q x d={head_dim}]");
                let rec = format!("enable split_kv={split_kv} ({rec_ctas} CTAs)");
                (pat, rec_ctas, rec)
            }
            OpKind::Linear {
                in_features,
                out_features,
                ..
            }
            | OpKind::FusedLinearAdd {
                in_features,
                out_features,
                ..
            } => {
                let best_rows = [8usize, 4, 2, 1]
                    .into_iter()
                    .find(|&r| out_features.div_ceil(r) * m_tok >= sm as usize)
                    .unwrap_or(2);
                let base_ctas =
                    u32::try_from(out_features.div_ceil(best_rows) * m_tok).unwrap_or(sm);
                let split_k = if base_ctas < sm {
                    sm.div_ceil(base_ctas).next_power_of_two().min(4)
                } else {
                    1
                };
                let rec_ctas = base_ctas.saturating_mul(split_k);
                let pat = format!(
                    "Linear({}) [{out_features}x{in_features}]",
                    short_op_suffix(&node.label)
                );
                let rec = if split_k > 1 {
                    format!("reduce rows_per_tg 16->{best_rows} + split_k={split_k}")
                } else {
                    format!("reduce rows_per_tg 16->{best_rows} ({rec_ctas} CTAs)")
                };
                (pat, rec_ctas, rec)
            }
            OpKind::Conv1d { channels, .. } => {
                let rec_ctas = u32::try_from(channels.div_ceil(64).saturating_mul(m_tok))
                    .unwrap_or(sm)
                    .max(sm);
                (
                    format!("Conv1d [C={channels}]"),
                    rec_ctas,
                    "reduce threads/CTA 256->64 to increase wave occupancy".to_owned(),
                )
            }
            _ => continue,
        };

        let after_waves = compute_wave_metrics(best_ctas.max(1), target, c.blocks_per_sm);
        let total_bytes = c.bytes_read.saturating_add(c.bytes_written);
        let after_bw = effective_bandwidth_gbs(
            target,
            after_waves,
            128,
            16,
            total_bytes,
            LoadPolicy::EvictFirstL2,
            1,
        );
        let after_work_us = (total_bytes as f64) / (after_bw * 1e3);
        let saved_us = (c.t_work_us - after_work_us).max(0.0);
        if saved_us < 0.05 && after_waves.wave_efficiency <= c.wave_eff + 0.05 {
            continue;
        }

        let entry = accums.entry(op_pattern).or_insert_with(|| SplitAccum {
            sample_node: node.label.clone(),
            occurrences: 0,
            default_ctas: c.grid_ctas,
            recommended_ctas: best_ctas,
            before_wave_eff: c.wave_eff,
            after_wave_eff: after_waves.wave_efficiency,
            before_active_sm_pct: c.active_sm_pct,
            after_active_sm_pct: after_waves.active_sm_pct,
            total_saved_us: 0.0,
            recommendation: rec_text.clone(),
        });
        entry.occurrences += 1;
        entry.total_saved_us += saved_us;
    }

    let mut recs = Vec::with_capacity(accums.len());
    let mut opps = Vec::with_capacity(accums.len());
    for (pat, acc) in accums {
        opps.push(CoOptOpportunity {
            kind: CoOptKind::WaveSplit,
            pattern: pat.clone(),
            occurrences: acc.occurrences,
            sample_nodes: vec![acc.sample_node.clone()],
            bytes_saved: 0,
            barriers_saved: 0,
            saved_us: round2(acc.total_saved_us),
            recommendation: acc.recommendation.clone(),
        });
        recs.push(WaveSplitRecommendation {
            op_pattern: pat,
            sample_node: acc.sample_node,
            occurrences: acc.occurrences,
            default_ctas: acc.default_ctas,
            recommended_ctas: acc.recommended_ctas,
            before_wave_eff: round4(acc.before_wave_eff),
            after_wave_eff: round4(acc.after_wave_eff),
            before_active_sm_pct: round1(acc.before_active_sm_pct),
            after_active_sm_pct: round1(acc.after_active_sm_pct),
            total_saved_us: round2(acc.total_saved_us),
            recommendation: acc.recommendation,
        });
    }
    recs.sort_by(|a, b| b.total_saved_us.total_cmp(&a.total_saved_us));
    (recs, opps)
}

fn short_op_suffix(label: &str) -> String {
    label.rsplit('.').next().unwrap_or(label).to_owned()
}

fn canonical_packing_pattern(names: &[String]) -> String {
    let joined = names.join("+");
    if names.iter().any(|n| n == "q_proj")
        && names.iter().any(|n| n == "k_proj")
        && names.iter().any(|n| n == "v_proj")
    {
        return "Q+K+V".to_owned();
    }
    if names.iter().any(|n| n.contains("qkvz")) && names.iter().any(|n| n.contains("ab")) {
        return "in_proj_qkvz+in_proj_ab".to_owned();
    }
    if names.iter().any(|n| n == "gate_proj") && names.iter().any(|n| n == "up_proj") {
        return "gate_proj+up_proj".to_owned();
    }
    joined
}

fn truncate_str(s: &str, max_len: usize) -> String {
    if s.chars().count() <= max_len {
        s.to_owned()
    } else {
        let mut out: String = s.chars().take(max_len.saturating_sub(1)).collect();
        out.push('…');
        out
    }
}

fn round1(v: f64) -> f64 {
    (v * 10.0).round() / 10.0
}

fn round2(v: f64) -> f64 {
    (v * 100.0).round() / 100.0
}

fn round3(v: f64) -> f64 {
    (v * 1000.0).round() / 1000.0
}

fn round4(v: f64) -> f64 {
    (v * 10_000.0).round() / 10_000.0
}

// ============================================================================
// Executable Graph Co-Optimization Rewrites
// ============================================================================

/// Concrete concurrent stream group scheduled onto the rewritten [`ModelGraph`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScheduledConcurrentGroup {
    /// Human-readable group name (e.g. `"routed_moe || shared_expert"`).
    pub name: String,
    /// Optional physical layer index containing this fork-join pair.
    pub layer: Option<usize>,
    /// Target hardware concurrency mechanism (`MTLDispatchTypeConcurrent`, `CUDA PDL + dual-stream`, etc.).
    pub mechanism: String,
    /// Stream executing branch A (typically [`StreamId::MAIN`]).
    pub stream_a: StreamId,
    /// Concurrent stream executing branch B (typically [`StreamId::CONCURRENT`]).
    pub stream_b: StreamId,
    /// Compacted [`NodeId`]s belonging to branch A.
    pub branch_a_nodes: Vec<NodeId>,
    /// Compacted [`NodeId`]s belonging to branch B.
    pub branch_b_nodes: Vec<NodeId>,
    /// Join node that synchronizes `stream_b` back into `stream_a`.
    pub join_node: NodeId,
}

/// Summary of graph-level co-optimization rewrites actually applied to a [`ModelGraph`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CoOptRewriteSummary {
    /// Node count prior to rewriting.
    pub original_nodes: usize,
    /// Node count after applying vertical fusions, horizontal packing, and compaction.
    pub rewritten_nodes: usize,
    /// Total vertical operator fusions applied (`Gate+Up+SiLU`, `Add+RmsNorm`, `RmsNorm+Quant`,
    /// `Conv1d+Gdn`, `Router+TopK`, `Linear+ResidualAdd`).
    pub vertical_fusions: usize,
    /// Total horizontal projection packings applied (`Q+K+V`, `in_proj_qkvz+in_proj_ab`, etc.).
    pub horizontal_packings: usize,
    /// Concrete concurrent fork-join groups assigned to [`StreamId::CONCURRENT`].
    pub concurrent_groups: Vec<ScheduledConcurrentGroup>,
    /// Human-readable audit log of applied rewrites.
    pub rewrites: Vec<String>,
}

/// Output of [`apply_coopt_rewrites`]: a validated rewritten [`ModelGraph`] plus its audit summary.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CoOptRewriteResult {
    /// Compacted, validated SSA graph with co-opt fusions and concurrent `StreamId`s applied.
    pub graph: ModelGraph,
    /// Summary of all applied rewrites and scheduled concurrent groups.
    pub summary: CoOptRewriteSummary,
}

/// Applies executable graph co-optimization rewrites to `graph` for `target`:
///
/// 1. Vertical fusions: `Gate+Up+SiLU` -> `FusedGateUpSilu`, `Add+RmsNorm` -> single/dual-output
///    `FusedAddRmsNorm`, `RmsNorm+CastQuant` -> `FusedRmsNormQuant` (on `sm_120a`),
///    `Conv1d+GdnRecurrent` -> `FusedConv1dGdn`, `MoeRoute` -> `FusedRouterTopK`,
///    `Linear+Add` -> `FusedLinearAdd`.
/// 2. Horizontal projection packing: sibling `Linear` ops sharing an input activation ->
///    `FusedHorizontalLinear` (`Q+K+V`, `in_proj_qkvz+in_proj_ab`, unpacked `gate+up`).
/// 3. Concurrent stream scheduling: independent fork-join DAG branches (e.g.
///    `routed_moe || shared_expert`) assigned to [`StreamId::CONCURRENT`].
pub fn apply_coopt_rewrites(
    graph: &ModelGraph,
    target: &TargetSpec,
) -> anyhow::Result<CoOptRewriteResult> {
    graph.validate()?;
    let original_nodes = graph.nodes.len();
    let mut current = graph.clone();
    let mut rewrites = Vec::new();
    let mut vertical_fusions = 0usize;

    // 1. Vertical Gate+Up+SiLU (3 -> 1) before horizontal packing so SwiGLU pairs fuse completely.
    let (next, c_swiglu) = rewrite_gate_up_silu(&current, &mut rewrites);
    current = next;
    vertical_fusions += c_swiglu;

    // 2. Horizontal projection packing (Q+K+V, in_proj_qkvz+in_proj_ab, unpacked gate+up).
    let (next, horizontal_packings) = rewrite_horizontal_packings(&current, &mut rewrites);
    current = next;

    // 3. Vertical Add+RmsNorm (both single-use and safe dual-output residual-carrying).
    let (next, c_add_rms) = rewrite_add_rmsnorm(&current, &mut rewrites);
    current = next;
    vertical_fusions += c_add_rms;

    // 4. Vertical RmsNorm+CastQuant (Blackwell sm_120a / sm_121a native FP8/MXFP8 activation quantization).
    if target.arch.has_blackwell_fp4() {
        let (next, c_rms_q) = rewrite_rmsnorm_quant(&current, &mut rewrites);
        current = next;
        vertical_fusions += c_rms_q;
    }

    // 5. Vertical Conv1d+GdnRecurrent -> FusedConv1dGdn.
    let (next, c_conv_gdn) = rewrite_conv1d_gdn(&current, &mut rewrites);
    current = next;
    vertical_fusions += c_conv_gdn;

    // 6. Vertical MoeRoute -> FusedRouterTopK.
    let c_router = rewrite_router_topk(&mut current, &mut rewrites);
    vertical_fusions += c_router;

    // 7. Vertical Linear+ResidualAdd -> FusedLinearAdd (for remaining unfused residual adds).
    let (next, c_lin_add) = rewrite_linear_add(&current, &mut rewrites);
    current = next;
    vertical_fusions += c_lin_add;

    // 8. Compact dead intermediate tensors and densely reindex NodeId/TensorId.
    let mut compacted = compact_rewritten_graph(&current);

    // 9. Assign concurrent StreamId::CONCURRENT to independent fork-join subgraphs.
    let concurrent_groups = assign_concurrent_streams(&mut compacted, target, &mut rewrites);

    compacted.validate()?;
    let rewritten_nodes = compacted.nodes.len();

    Ok(CoOptRewriteResult {
        graph: compacted,
        summary: CoOptRewriteSummary {
            original_nodes,
            rewritten_nodes,
            vertical_fusions,
            horizontal_packings,
            concurrent_groups,
            rewrites,
        },
    })
}

fn rewrite_gate_up_silu(graph: &ModelGraph, rewrites: &mut Vec<String>) -> (ModelGraph, usize) {
    let (consumers, producers, outputs) = build_use_def(graph);
    let mut deleted = vec![false; graph.nodes.len()];
    let mut replacements: Vec<Option<Node>> = vec![None; graph.nodes.len()];
    let mut count = 0usize;

    let is_single_act = |tid: TensorId| {
        graph.tensor(tid).kind == BufferKind::Activation
            && consumers[tid.index()] == 1
            && !outputs.contains(&tid)
    };

    for (idx, node) in graph.nodes.iter().enumerate() {
        if node.op != OpKind::SiluMul || node.inputs.len() != 2 || node.outputs.len() != 1 {
            continue;
        }
        let (gate_tid, up_tid) = (node.inputs[0], node.inputs[1]);
        if gate_tid == up_tid || !is_single_act(gate_tid) || !is_single_act(up_tid) {
            continue;
        }
        let (Some(g_idx), Some(u_idx)) = (producers[gate_tid.index()], producers[up_tid.index()])
        else {
            continue;
        };
        if g_idx == u_idx || deleted[g_idx] || deleted[u_idx] {
            continue;
        }
        let g_node = &graph.nodes[g_idx];
        let u_node = &graph.nodes[u_idx];
        let (
            OpKind::Linear {
                in_features: g_in,
                out_features: g_out,
                weight_dtype: g_dt,
                has_bias: false,
            },
            OpKind::Linear {
                in_features: u_in,
                out_features: u_out,
                weight_dtype: u_dt,
                has_bias: false,
            },
        ) = (&g_node.op, &u_node.op)
        else {
            continue;
        };
        if g_node.inputs.len() != 2
            || u_node.inputs.len() != 2
            || g_node.inputs[0] != u_node.inputs[0]
            || g_in != u_in
            || g_out != u_out
            || g_dt != u_dt
        {
            continue;
        }

        deleted[g_idx] = true;
        deleted[u_idx] = true;
        let label = format!("fused_gate_up_silu({})", node.label);
        replacements[idx] = Some(Node {
            id: node.id,
            op: OpKind::FusedGateUpSilu {
                in_features: *g_in,
                intermediate_size: *g_out,
                weight_dtype: *g_dt,
            },
            inputs: vec![g_node.inputs[0], g_node.inputs[1], u_node.inputs[1]],
            outputs: node.outputs.clone(),
            layer: node.layer,
            label: label.clone(),
            stream: node.stream,
        });
        rewrites.push(format!("VerticalFusion(Gate+Up+SiLU): {label} (3 -> 1)"));
        count += 1;
    }

    (rebuild_graph_nodes(graph, &deleted, replacements), count)
}

fn rewrite_horizontal_packings(
    graph: &ModelGraph,
    rewrites: &mut Vec<String>,
) -> (ModelGraph, usize) {
    let mut groups: BTreeMap<(TensorId, String, Option<usize>), Vec<usize>> = BTreeMap::new();
    for (idx, node) in graph.nodes.iter().enumerate() {
        if let OpKind::Linear {
            weight_dtype,
            has_bias: false,
            ..
        } = node.op
            && node.inputs.len() == 2
            && node.outputs.len() == 1
        {
            groups
                .entry((node.inputs[0], weight_dtype.label().to_owned(), node.layer))
                .or_default()
                .push(idx);
        }
    }

    let mut deleted = vec![false; graph.nodes.len()];
    let mut replacements: Vec<Option<Node>> = vec![None; graph.nodes.len()];
    let mut count = 0usize;

    for ((in_tid, _, layer), indices) in groups {
        if indices.len() < 2 {
            continue;
        }
        let first_idx = indices[0];
        let OpKind::Linear {
            in_features,
            weight_dtype,
            ..
        } = graph.nodes[first_idx].op
        else {
            continue;
        };

        // Ensure all siblings have identical in_features and weight_dtype.
        if !indices.iter().all(|&i| {
            matches!(
                graph.nodes[i].op,
                OpKind::Linear {
                    in_features: inf,
                    weight_dtype: dt,
                    has_bias: false,
                    ..
                } if inf == in_features && dt == weight_dtype
            )
        }) {
            continue;
        }

        let mut inputs = Vec::with_capacity(1 + indices.len());
        inputs.push(in_tid);
        let mut outputs = Vec::with_capacity(indices.len());
        let mut out_splits = Vec::with_capacity(indices.len());
        let mut short_names = Vec::with_capacity(indices.len());

        for &i in &indices {
            let n = &graph.nodes[i];
            if let OpKind::Linear { out_features, .. } = n.op {
                out_splits.push(out_features);
            }
            inputs.push(n.inputs[1]);
            outputs.push(n.outputs[0]);
            short_names.push(short_op_suffix(&n.label));
            if i != first_idx {
                deleted[i] = true;
            }
        }

        let pattern = canonical_packing_pattern(&short_names);
        let prefix = layer.map_or_else(String::new, |l| format!("layers.{l}."));
        let label = format!("{prefix}packed_{pattern}");
        let total_out: usize = out_splits.iter().sum();

        replacements[first_idx] = Some(Node {
            id: graph.nodes[first_idx].id,
            op: OpKind::FusedHorizontalLinear {
                in_features,
                out_splits,
                weight_dtype,
            },
            inputs,
            outputs,
            layer,
            label: label.clone(),
            stream: graph.nodes[first_idx].stream,
        });
        rewrites.push(format!(
            "HorizontalPacking({pattern}): {label} ({} -> 1, N={total_out})",
            indices.len()
        ));
        count += 1;
    }

    (rebuild_graph_nodes(graph, &deleted, replacements), count)
}

fn rewrite_add_rmsnorm(graph: &ModelGraph, rewrites: &mut Vec<String>) -> (ModelGraph, usize) {
    let (consumers, producers, outputs) = build_use_def(graph);
    // Record consumer node indices for each tensor so dual-output Add+RmsNorm only fuses when
    // every other consumer of `sum` executes strictly after the RmsNorm node.
    let mut consumer_indices: Vec<Vec<usize>> = vec![Vec::new(); graph.tensors.len()];
    for (idx, node) in graph.nodes.iter().enumerate() {
        for &inp in &node.inputs {
            consumer_indices[inp.index()].push(idx);
        }
    }

    let mut deleted = vec![false; graph.nodes.len()];
    let mut replacements: Vec<Option<Node>> = vec![None; graph.nodes.len()];
    let mut count = 0usize;

    for (idx, node) in graph.nodes.iter().enumerate() {
        let OpKind::RmsNorm {
            eps,
            one_plus_weight,
        } = node.op
        else {
            continue;
        };
        if node.inputs.len() != 2 || node.outputs.len() != 1 {
            continue;
        }
        let sum_t = node.inputs[0];
        let norm_w = node.inputs[1];
        if graph.tensor(sum_t).kind != BufferKind::Activation {
            continue;
        }
        let Some(add_idx) = producers[sum_t.index()] else {
            continue;
        };
        if deleted[add_idx] {
            continue;
        }
        let add_node = &graph.nodes[add_idx];
        if add_node.op != OpKind::Add || add_node.inputs.len() != 2 || add_node.outputs.len() != 1 {
            continue;
        }

        let needs_residual_out = consumers[sum_t.index()] > 1 || outputs.contains(&sum_t);
        if needs_residual_out {
            // Safe iff no other consumer reads `sum_t` before `idx`.
            let all_other_after = consumer_indices[sum_t.index()]
                .iter()
                .all(|&c_idx| c_idx >= idx);
            if !all_other_after {
                continue;
            }
        }

        deleted[add_idx] = true;
        let mut out_tids = node.outputs.clone();
        if needs_residual_out {
            out_tids.push(sum_t);
        }
        let label = format!("fused_add_rmsnorm({})", node.label);
        replacements[idx] = Some(Node {
            id: node.id,
            op: OpKind::FusedAddRmsNorm {
                eps,
                one_plus_weight,
            },
            inputs: vec![add_node.inputs[0], add_node.inputs[1], norm_w],
            outputs: out_tids,
            layer: node.layer,
            label: label.clone(),
            stream: node.stream,
        });
        let mode = if needs_residual_out {
            "dual-output"
        } else {
            "single-output"
        };
        rewrites.push(format!(
            "VerticalFusion(Add+RmsNorm,{mode}): {label} (2 -> 1)"
        ));
        count += 1;
    }

    (rebuild_graph_nodes(graph, &deleted, replacements), count)
}

fn rewrite_rmsnorm_quant(graph: &ModelGraph, rewrites: &mut Vec<String>) -> (ModelGraph, usize) {
    let (consumers, producers, outputs) = build_use_def(graph);
    let mut deleted = vec![false; graph.nodes.len()];
    let mut replacements: Vec<Option<Node>> = vec![None; graph.nodes.len()];
    let mut count = 0usize;

    for (idx, node) in graph.nodes.iter().enumerate() {
        let OpKind::CastQuant { dst_dtype } = node.op else {
            continue;
        };
        if node.inputs.len() != 1 || node.outputs.len() != 1 {
            continue;
        }
        let norm_t = node.inputs[0];
        if graph.tensor(norm_t).kind != BufferKind::Activation
            || consumers[norm_t.index()] != 1
            || outputs.contains(&norm_t)
        {
            continue;
        }
        let Some(norm_idx) = producers[norm_t.index()] else {
            continue;
        };
        if deleted[norm_idx] {
            continue;
        }
        let norm_node = &graph.nodes[norm_idx];
        let OpKind::RmsNorm {
            eps,
            one_plus_weight,
        } = norm_node.op
        else {
            continue;
        };
        if norm_node.inputs.len() != 2 || norm_node.outputs.len() != 1 {
            continue;
        }

        deleted[norm_idx] = true;
        let label = format!("fused_rmsnorm_quant({})", norm_node.label);
        replacements[idx] = Some(Node {
            id: node.id,
            op: OpKind::FusedRmsNormQuant {
                eps,
                one_plus_weight,
                dst_dtype,
            },
            inputs: norm_node.inputs.clone(),
            outputs: node.outputs.clone(),
            layer: norm_node.layer,
            label: label.clone(),
            stream: node.stream,
        });
        rewrites.push(format!(
            "VerticalFusion(RmsNorm+Quant({dst_dtype})): {label} (2 -> 1)"
        ));
        count += 1;
    }

    (rebuild_graph_nodes(graph, &deleted, replacements), count)
}

fn rewrite_conv1d_gdn(graph: &ModelGraph, rewrites: &mut Vec<String>) -> (ModelGraph, usize) {
    let (consumers, producers, outputs) = build_use_def(graph);
    let mut deleted = vec![false; graph.nodes.len()];
    let mut replacements: Vec<Option<Node>> = vec![None; graph.nodes.len()];
    let mut count = 0usize;

    for (idx, node) in graph.nodes.iter().enumerate() {
        let OpKind::GdnRecurrent {
            num_key_heads,
            num_value_heads,
            head_dim,
            state_dtype,
        } = node.op
        else {
            continue;
        };
        if node.inputs.len() < 2 || node.outputs.len() != 1 {
            continue;
        }
        let conv_out_t = node.inputs[0];
        if graph.tensor(conv_out_t).kind != BufferKind::Activation
            || consumers[conv_out_t.index()] != 1
            || outputs.contains(&conv_out_t)
        {
            continue;
        }
        let Some(conv_idx) = producers[conv_out_t.index()] else {
            continue;
        };
        if deleted[conv_idx] {
            continue;
        }
        let conv_node = &graph.nodes[conv_idx];
        let OpKind::Conv1d {
            channels,
            kernel_size,
            ..
        } = conv_node.op
        else {
            continue;
        };
        if conv_node.inputs.len() != 3 {
            continue;
        }

        deleted[conv_idx] = true;
        let mut fused_inputs = Vec::with_capacity(3 + node.inputs.len() - 1);
        fused_inputs.extend_from_slice(&conv_node.inputs); // [qkvz, conv_w, conv_state]
        fused_inputs.extend_from_slice(&node.inputs[1..]); // [rec_state, (ab)]
        let label = format!("fused_conv1d_gdn({})", node.label);
        replacements[idx] = Some(Node {
            id: node.id,
            op: OpKind::FusedConv1dGdn {
                channels,
                kernel_size,
                num_key_heads,
                num_value_heads,
                head_dim,
                state_dtype,
            },
            inputs: fused_inputs,
            outputs: node.outputs.clone(),
            layer: node.layer,
            label: label.clone(),
            stream: node.stream,
        });
        rewrites.push(format!("VerticalFusion(Conv1d+Gdn): {label} (2 -> 1)"));
        count += 1;
    }

    (rebuild_graph_nodes(graph, &deleted, replacements), count)
}

fn rewrite_router_topk(graph: &mut ModelGraph, rewrites: &mut Vec<String>) -> usize {
    let mut count = 0usize;
    for node in &mut graph.nodes {
        if let OpKind::MoeRoute {
            num_experts,
            top_k,
            norm_topk_prob,
        } = node.op
        {
            node.op = OpKind::FusedRouterTopK {
                num_experts,
                top_k,
                norm_topk_prob,
            };
            rewrites.push(format!(
                "VerticalFusion(Router+TopK): {} ([{num_experts}] top-{top_k})",
                node.label
            ));
            count += 1;
        }
    }
    count
}

fn rewrite_linear_add(graph: &ModelGraph, rewrites: &mut Vec<String>) -> (ModelGraph, usize) {
    let (consumers, producers, outputs) = build_use_def(graph);
    let mut deleted = vec![false; graph.nodes.len()];
    let mut replacements: Vec<Option<Node>> = vec![None; graph.nodes.len()];
    let mut count = 0usize;

    for (idx, node) in graph.nodes.iter().enumerate() {
        if node.op != OpKind::Add || node.inputs.len() != 2 || node.outputs.len() != 1 {
            continue;
        }
        let (lhs, rhs) = (node.inputs[0], node.inputs[1]);
        let candidate = [(rhs, lhs), (lhs, rhs)]
            .into_iter()
            .find_map(|(proj, res)| {
                if graph.tensor(proj).kind != BufferKind::Activation
                    || consumers[proj.index()] != 1
                    || outputs.contains(&proj)
                {
                    return None;
                }
                let lin_idx = producers[proj.index()]?;
                if deleted[lin_idx] {
                    return None;
                }
                let lin_node = &graph.nodes[lin_idx];
                match lin_node.op {
                    OpKind::Linear {
                        in_features,
                        out_features,
                        weight_dtype,
                        has_bias: false,
                    } if lin_node.inputs.len() == 2 => {
                        Some((lin_idx, res, in_features, out_features, weight_dtype))
                    }
                    _ => None,
                }
            });
        let Some((lin_idx, residual, in_features, out_features, weight_dtype)) = candidate else {
            continue;
        };
        let lin_node = &graph.nodes[lin_idx];
        deleted[lin_idx] = true;
        let label = format!("fused_linear_add({})", lin_node.label);
        replacements[idx] = Some(Node {
            id: node.id,
            op: OpKind::FusedLinearAdd {
                in_features,
                out_features,
                weight_dtype,
            },
            inputs: vec![lin_node.inputs[0], lin_node.inputs[1], residual],
            outputs: node.outputs.clone(),
            layer: node.layer.or(lin_node.layer),
            label: label.clone(),
            stream: node.stream,
        });
        rewrites.push(format!(
            "VerticalFusion(Linear+ResidualAdd): {label} (2 -> 1)"
        ));
        count += 1;
    }

    (rebuild_graph_nodes(graph, &deleted, replacements), count)
}

#[expect(
    clippy::too_many_lines,
    reason = "Analyzes independent layer branches feeding a join node and assigns StreamId::CONCURRENT."
)]
fn assign_concurrent_streams(
    graph: &mut ModelGraph,
    target: &TargetSpec,
    rewrites: &mut Vec<String>,
) -> Vec<ScheduledConcurrentGroup> {
    let (_, producers, _) = build_use_def(graph);
    let mechanism = match target.arch {
        TargetArch::Metal => "MTLDispatchTypeConcurrent",
        TargetArch::CudaSm120a
        | TargetArch::CudaSm121a
        | TargetArch::CudaSm100a
        | TargetArch::CudaSm90a => "CUDA PDL + dual-stream",
        TargetArch::CudaSm89
        | TargetArch::CudaSm86
        | TargetArch::CudaSm80
        | TargetArch::CudaSm75 => "CUDA dual-stream",
        TargetArch::RocmGfx1201 => "ROCm HIP dual-stream",
        TargetArch::VulkanCoopMat => "Vulkan async compute",
        TargetArch::LevelZero => "Level Zero command list",
        TargetArch::WebGpu => "WebGPU compute pass",
        TargetArch::WebGl2 => "WebGL2 render pass",
        TargetArch::CpuAvx512 | TargetArch::CpuAvx2 | TargetArch::CpuNeon => "CPU parallel task",
    };

    let mut scheduled = Vec::new();
    let mut assigned: HashSet<usize> = HashSet::new();

    for join_idx in 0..graph.nodes.len() {
        let candidate_pair = match &graph.nodes[join_idx].op {
            OpKind::Add if graph.nodes[join_idx].inputs.len() == 2 => {
                match (
                    producers[graph.nodes[join_idx].inputs[0].index()],
                    producers[graph.nodes[join_idx].inputs[1].index()],
                ) {
                    (Some(a), Some(b)) if a != b => Some((a, b)),
                    _ => None,
                }
            }
            OpKind::FusedLinearAdd { .. } if graph.nodes[join_idx].inputs.len() == 3 => {
                // FusedLinearAdd(x, w, residual) can join two branches when `x` and `residual`
                // come from distinct layer-local branches (e.g. shared_expert down_proj + routed_moe).
                match (
                    producers[graph.nodes[join_idx].inputs[0].index()],
                    producers[graph.nodes[join_idx].inputs[2].index()],
                ) {
                    (Some(a), Some(b)) if a != b => Some((a, b)),
                    _ => None,
                }
            }
            _ => None,
        };
        let Some((end_a, end_b)) = candidate_pair else {
            continue;
        };

        let layer = graph.nodes[join_idx].layer;
        let anc_a = collect_layer_ancestors(graph, &producers, end_a, layer);
        let anc_b = collect_layer_ancestors(graph, &producers, end_b, layer);
        let mut only_a: Vec<usize> = anc_a
            .iter()
            .copied()
            .filter(|n| !anc_b.contains(n) && !assigned.contains(n))
            .collect();
        let mut only_b: Vec<usize> = anc_b
            .iter()
            .copied()
            .filter(|n| !anc_a.contains(n) && !assigned.contains(n))
            .collect();
        only_a.sort_unstable();
        only_b.sort_unstable();

        if only_a.is_empty() || only_b.is_empty() {
            continue;
        }
        // Require at least one compute-heavy op on both branches (skip trivial residual skips).
        let is_compute = |i: usize| {
            matches!(
                graph.nodes[i].op,
                OpKind::Linear { .. }
                    | OpKind::FusedHorizontalLinear { .. }
                    | OpKind::FusedGateUpSilu { .. }
                    | OpKind::FusedLinearAdd { .. }
                    | OpKind::MoeRoute { .. }
                    | OpKind::FusedRouterTopK { .. }
                    | OpKind::MoeExpertFfn { .. }
                    | OpKind::Sdpa { .. }
                    | OpKind::Qsa { .. }
                    | OpKind::GdnRecurrent { .. }
                    | OpKind::FusedConv1dGdn { .. }
                    | OpKind::Conv1d { .. }
            )
        };
        if !only_a.iter().copied().any(is_compute) || !only_b.iter().copied().any(is_compute) {
            continue;
        }

        // Put the smaller/secondary branch (or shared_expert) onto StreamId::CONCURRENT.
        let b_is_shared = only_b
            .iter()
            .any(|&i| graph.nodes[i].label.contains("shared_expert"));
        let a_is_shared = only_a
            .iter()
            .any(|&i| graph.nodes[i].label.contains("shared_expert"));
        let (main_branch, conc_branch) = if a_is_shared && !b_is_shared {
            (only_b, only_a)
        } else {
            (only_a, only_b)
        };

        let name = classify_concurrent_pair(graph, &main_branch, &conc_branch);
        for &i in &main_branch {
            assigned.insert(i);
        }
        for &i in &conc_branch {
            assigned.insert(i);
            if graph.nodes[i].stream == StreamId::MAIN {
                graph.nodes[i].stream = StreamId::CONCURRENT;
            }
        }

        let primary_nodes: Vec<NodeId> = main_branch.iter().map(|&i| graph.nodes[i].id).collect();
        let side_nodes: Vec<NodeId> = conc_branch.iter().map(|&i| graph.nodes[i].id).collect();
        let join_id = graph.nodes[join_idx].id;
        rewrites.push(format!(
            "ConcurrentStream({name}): {} nodes on {} || {} nodes on {} -> join {}",
            primary_nodes.len(),
            StreamId::MAIN,
            side_nodes.len(),
            StreamId::CONCURRENT,
            join_id
        ));
        scheduled.push(ScheduledConcurrentGroup {
            name,
            layer,
            mechanism: mechanism.to_owned(),
            stream_a: StreamId::MAIN,
            stream_b: StreamId::CONCURRENT,
            branch_a_nodes: primary_nodes,
            branch_b_nodes: side_nodes,
            join_node: join_id,
        });
    }

    scheduled
}

fn rebuild_graph_nodes(
    graph: &ModelGraph,
    deleted: &[bool],
    mut replacements: Vec<Option<Node>>,
) -> ModelGraph {
    let mut next_nodes = Vec::with_capacity(graph.nodes.len());
    for (idx, node) in graph.nodes.iter().enumerate() {
        if deleted[idx] {
            continue;
        }
        let mut kept = replacements[idx].take().unwrap_or_else(|| node.clone());
        kept.id = NodeId(u32::try_from(next_nodes.len()).expect("node count fits u32"));
        next_nodes.push(kept);
    }
    ModelGraph {
        name: graph.name.clone(),
        tensors: graph.tensors.clone(),
        nodes: next_nodes,
        inputs: graph.inputs.clone(),
        outputs: graph.outputs.clone(),
    }
}

fn compact_rewritten_graph(graph: &ModelGraph) -> ModelGraph {
    let mut live = vec![false; graph.tensors.len()];
    for &id in &graph.inputs {
        live[id.index()] = true;
    }
    for &id in &graph.outputs {
        live[id.index()] = true;
    }
    for node in &graph.nodes {
        for &id in &node.inputs {
            live[id.index()] = true;
        }
        for &id in &node.outputs {
            live[id.index()] = true;
        }
    }

    let mut remap: Vec<Option<TensorId>> = vec![None; graph.tensors.len()];
    let mut new_tensors = Vec::with_capacity(graph.tensors.len());
    for (old_idx, desc) in graph.tensors.iter().enumerate() {
        if !live[old_idx] {
            continue;
        }
        let new_id = TensorId(u32::try_from(new_tensors.len()).expect("tensor count fits u32"));
        remap[old_idx] = Some(new_id);
        let mut new_desc = desc.clone();
        new_desc.id = new_id;
        new_tensors.push(new_desc);
    }

    let map_id = |id: TensorId| remap[id.index()].expect("referenced tensor must be live");
    let new_nodes = graph
        .nodes
        .iter()
        .enumerate()
        .map(|(i, node)| Node {
            id: NodeId(u32::try_from(i).expect("node count fits u32")),
            op: node.op.clone(),
            inputs: node.inputs.iter().copied().map(map_id).collect(),
            outputs: node.outputs.iter().copied().map(map_id).collect(),
            layer: node.layer,
            label: node.label.clone(),
            stream: node.stream,
        })
        .collect();

    ModelGraph {
        name: graph.name.clone(),
        tensors: new_tensors,
        nodes: new_nodes,
        inputs: graph.inputs.iter().copied().map(map_id).collect(),
        outputs: graph.outputs.iter().copied().map(map_id).collect(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn coopt_qwen4_35b_a3b_on_metal_m5_max_discovers_all_four_classes() {
        let m5 = TargetSpec::from_preset("metal-m5-max").expect("metal-m5-max");
        let rep = coopt_model_preset("qwen4-35b-a3b", &m5, 1, 1, 4096).expect("coopt qwen4");

        assert!(rep.baseline_us > rep.cooptimized_us);
        assert!(rep.predicted_speedup > 1.05);
        assert!(rep.cooptimized_tok_s > rep.baseline_tok_s);
        assert!(rep.cooptimized_bw_pct <= 100.0);

        // Must discover all 4 co-optimization classes:
        assert!(
            rep.opportunities
                .iter()
                .any(|o| o.kind == CoOptKind::VerticalFusion && o.pattern == "Conv1d+Gdn"),
            "expected Conv1d+Gdn vertical fusion in {:?}",
            rep.opportunities
        );
        assert!(
            rep.opportunities
                .iter()
                .any(|o| o.kind == CoOptKind::HorizontalPacking && o.pattern == "Q+K+V"),
            "expected Q+K+V horizontal packing in {:?}",
            rep.opportunities
        );
        assert!(
            rep.concurrent_groups
                .iter()
                .any(|g| g.name == "routed_moe || shared_expert" && g.occurrences == 40),
            "expected routed_moe || shared_expert x40 in {:?}",
            rep.concurrent_groups
        );
        assert!(
            rep.wave_split_recommendations
                .iter()
                .any(|w| w.op_pattern.contains("MoeRoute") && w.before_active_sm_pct < 50.0),
            "expected MoeRoute wave-split recommendation in {:?}",
            rep.wave_split_recommendations
        );
        assert!(
            rep.wave_split_recommendations
                .iter()
                .any(|w| w.op_pattern.contains("GdnRecurrent")),
            "expected GdnRecurrent wave-split recommendation in {:?}",
            rep.wave_split_recommendations
        );
    }

    #[test]
    fn coopt_qwen3_4b_and_qwen27b_and_llama_gemma_deepseek_succeed_cleanly() {
        let m5 = TargetSpec::from_preset("metal-m5-max").expect("metal-m5-max");
        let rtx5090 = TargetSpec::from_preset("rtx5090").expect("rtx5090");

        let q3 = coopt_model_preset("qwen3-4b", &m5, 1, 1, 4096).expect("qwen3-4b");
        assert!(q3.predicted_speedup > 1.05);
        assert!(
            q3.opportunities
                .iter()
                .any(|o| o.pattern == "Gate+Up+SiLU" && o.occurrences == 36)
        );
        assert!(
            q3.opportunities
                .iter()
                .any(|o| o.pattern == "Q+K+V" && o.occurrences == 36)
        );
        assert!(q3.formatted_summary().contains("qwen3-4b"));

        let q27 = coopt_model_preset("qwen27b", &m5, 1, 1, 4096).expect("qwen27b");
        // Dense 27B (14.4 GB weights/token) is heavily weight-bandwidth bound, so co-opt saves ~1.5+ ms/tok (~1.04-1.05x).
        assert!(
            q27.predicted_speedup > 1.03,
            "expected >1.03x speedup on dense qwen27b, got {:.3}x",
            q27.predicted_speedup
        );
        assert!(
            q27.opportunities
                .iter()
                .any(|o| o.pattern == "in_proj_qkvz+in_proj_ab" && o.occurrences == 48),
            "expected in_proj_qkvz+in_proj_ab packing in qwen27b: {:?}",
            q27.opportunities
        );
        assert!(
            q27.opportunities
                .iter()
                .any(|o| o.pattern == "Conv1d+Gdn" && o.occurrences == 48)
        );
        assert!(
            q27.opportunities
                .iter()
                .any(|o| o.pattern == "Add+RmsNorm" && o.occurrences >= 64)
        );

        for preset in ["llama3-8b", "gemma3-27b", "deepseek-v3"] {
            let rep = coopt_model_preset(preset, &rtx5090, 1, 1, 4096)
                .unwrap_or_else(|e| panic!("coopt failed for {preset}: {e:#}"));
            assert!(rep.baseline_tok_s > 0.0);
            assert!(rep.cooptimized_tok_s >= rep.baseline_tok_s);
            assert!(rep.opportunities.len() >= 2);
        }

        // Verify dense 27B models on 32 GiB RTX 5090 pick NVFP4 (fitting VRAM with KV headroom)
        // instead of OOM BF16 or tight FP8.
        let q27_cfg = model_config_preset("qwen27b").expect("qwen27b");
        let q27_opts = default_coopt_build_options(&q27_cfg, &rtx5090);
        assert_eq!(q27_opts.weight_dtype, DType::Nvfp4);
        assert_eq!(q27_opts.lm_head_dtype, DType::Nvfp4);

        let g27_cfg = model_config_preset("gemma3-27b").expect("gemma3-27b");
        let g27_opts = default_coopt_build_options(&g27_cfg, &rtx5090);
        assert_eq!(g27_opts.weight_dtype, DType::Nvfp4);
        assert_eq!(g27_opts.lm_head_dtype, DType::Nvfp4);

        let l8_cfg = model_config_preset("llama3-8b").expect("llama3-8b");
        let l8_opts = default_coopt_build_options(&l8_cfg, &rtx5090);
        assert_eq!(l8_opts.weight_dtype, DType::Fp8E4m3);
    }
}
