//! Architecture-agnostic analytical VRAM-budget & hybrid offload solver.
//!
//! Given any [`ModelMemoryProfile`] (derived directly from a [`ModelGraph`] or [`ModelConfig`])
//! and a [`TargetSpec`], [`solve_offload`] explores weight/LM-head/KV/state quantizations,
//! PLE memory mapping vs. pinning, MoE layer offloading across host CPU-SIMD (DDR + L3) and
//! PCIe UVA (including simultaneous dual-bus splits), and Zipf hot-expert VRAM pinning.
//!
//! Every candidate is strictly pruned against both device VRAM headroom and a host-RAM OOM
//! guard (`pinned_host_ram <= 70%` of host RAM, automatically forcing `--ple mmap` on
//! `<= 40 GiB` systems), then ranked with a 3-objective Pareto frontier (`est_tok_s`,
//! `max_context_at_budget`, `est_vram_gib`).

use std::{
    collections::{BTreeSet, HashSet},
    fmt,
};

use anyhow::ensure;
use serde::{Deserialize, Serialize};

use crate::{
    ModelArch, ModelConfig, Qwen4Config, Qwen4LayerType, Qwen4RopeParameters, TextConfig,
    TokenIdOrList, TransformerConfig,
    dsl::TargetArch,
    format::{Hint4XlBlockQuant, NumberFormat, ScaleTransform, TensorFormat},
    target::{CpuSimdKind, TargetSpec},
};

use super::{
    ir::{BufferKind, DEFAULT_BUFFER_ALIGN, ModelGraph, OpKind},
    planner::plan_memory,
};

const KIB: f64 = 1024.0;
const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
const DECIMAL_GB: f64 = 1_000_000_000.0;

/// Default VRAM safety margin reserved below `usable_vram_gib` to absorb fragmentation and
/// transient runtime allocations.
pub const DEFAULT_SAFETY_MARGIN_GIB: f64 = 0.75;

/// Built-in model preset names supported by [`model_config_preset`] and `laminar solve`.
pub const MODEL_PRESET_NAMES: &[&str] = &[
    "qwen4-35b-a3b",
    "qwen27b",
    "deepseek-v3",
    "gemma3-27b",
    "llama3-8b",
    "qwen3-30b-a3b",
    "qwen3-4b",
    "inkling2-mini",
];

/// Primary performance bottleneck identified for a [`SolvedOffloadPlan`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum BottleneckKind {
    /// Dominated by device HBM/GDDR bandwidth.
    GpuHbm,
    /// Dominated by host CPU DDR bandwidth on CPU-SIMD offloaded experts.
    CpuDdr,
    /// Dominated by PCIe UVA transfer bandwidth on GPU-streamed offloaded experts.
    PcieUva,
    /// Balanced dual-bus execution saturating host DDR and PCIe concurrently.
    DualBusBalanced,
    /// Coherent unified memory system (e.g. Apple Silicon Metal or CPU-only).
    UnifiedMemory,
}

impl BottleneckKind {
    /// Short lowercase label for tables and JSON output.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::GpuHbm => "gpu-hbm",
            Self::CpuDdr => "cpu-ddr",
            Self::PcieUva => "pcie-uva",
            Self::DualBusBalanced => "dual-bus-balanced",
            Self::UnifiedMemory => "unified-memory",
        }
    }
}

impl fmt::Display for BottleneckKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.label())
    }
}

/// Architecture-agnostic memory and active-parameter profile extracted from any
/// [`ModelGraph`] or [`ModelConfig`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "explicit architectural feature presence flags derived from ModelConfig/ModelGraph"
)]
pub struct ModelMemoryProfile {
    /// Human-readable model identifier.
    pub model_name: String,
    /// Architecture family label (e.g. `"qwen4_moe"`, `"llama"`, `"qwen3_moe"`).
    pub arch_label: String,
    /// Residual stream width.
    pub hidden_size: usize,
    /// Vocabulary size.
    pub vocab_size: usize,
    /// Total physical decoder layers.
    pub num_layers: usize,
    /// Total layer visits per token (equals `num_layers` for non-looped models).
    pub layer_visits: usize,
    /// Number of physical layers containing routed MoE experts.
    pub num_moe_layers: usize,
    /// Total routed experts per MoE layer (`0` for dense models).
    pub num_experts: usize,
    /// Active routed experts selected per token (`0` for dense models).
    pub num_experts_per_tok: usize,
    /// Per-expert FFN intermediate width (`0` for dense models).
    pub expert_intermediate_size: usize,
    /// Whether each MoE layer has an always-active dense shared expert that can overlap with offload.
    pub has_shared_expert: bool,
    /// Dense shared-expert intermediate width (`0` if absent).
    pub shared_expert_intermediate_size: usize,
    /// Number of full/KV-cached attention layers.
    pub num_full_attn_layers: usize,
    /// Number of linear/recurrent attention layers (e.g. Gated DeltaNet).
    pub num_linear_attn_layers: usize,
    /// KV heads per full-attention layer.
    pub kv_heads: usize,
    /// Per-head dimension of full-attention KV caches.
    pub head_dim: usize,
    /// Effective sparse/sliding KV attention window per decode step (caps KV bandwidth when set).
    pub effective_attn_window: Option<usize>,
    /// Parameter count of routed expert weights in one MoE layer (typically `3 * E * H * I`).
    pub routed_expert_params_per_layer: u64,
    /// Total dense weight parameter count across all layers (excluding embed, LM head, routed experts).
    pub dense_params: u64,
    /// Dense weight parameters actively read per decode token (accounts for looped passes).
    pub active_dense_params_per_tok: u64,
    /// Active dense shared-expert parameters per MoE layer (for GPU/CPU overlap modeling).
    pub shared_expert_params_per_layer: u64,
    /// Output LM head parameter count (`vocab_size * hidden_size`).
    pub lm_head_params: u64,
    /// Input token embedding parameter count (`vocab_size * hidden_size`, `0` if tied with LM head).
    pub embed_params: u64,
    /// Whether the model uses a host-resident Per-Layer N-gram Embedding (PLE) table.
    pub has_ple: bool,
    /// Estimated host RAM size of the PLE n-gram table in GiB.
    pub ple_table_gib: f64,
    /// Whether the model includes a Multi-Token Prediction (MTP) speculative head.
    pub has_mtp: bool,
    /// Extra VRAM in GiB needed when MTP is enabled.
    pub mtp_extra_vram_gib: f64,
    /// Whether full-attention layers maintain a compressed sparse-attention indexer cache.
    pub has_indexer: bool,
    /// Indexer elements stored per token position across all full-attention layers.
    pub indexer_elems_per_pos: usize,
    /// Recurrent state elements per stream across all linear/conv-state layers.
    pub recurrent_state_elems_per_stream: usize,
    /// Maximum supported context length in tokens.
    pub max_position_embeddings: usize,
    /// Static activation arena footprint in bytes (from [`plan_memory`] or estimated).
    pub activation_arena_bytes: usize,
}

impl ModelMemoryProfile {
    /// Derives a [`ModelMemoryProfile`] directly from a [`ModelConfig`] with zero hardcoded
    /// model-specific lookup tables.
    #[must_use]
    pub fn from_config(cfg: &ModelConfig) -> Self {
        match cfg {
            ModelConfig::Qwen4Moe(q) => Self::from_qwen4_config(q),
            ModelConfig::Transformer(arch, t) => Self::from_transformer_config(*arch, t),
            ModelConfig::Inkling2(t) => Self::from_inkling2_config(t),
            ModelConfig::Other(g) => {
                let hidden = g.hidden_size.unwrap_or(4096);
                let layers = g.num_hidden_layers.unwrap_or(32);
                let vocab = g.vocab_size.unwrap_or(128_256);
                let q_heads = g.num_attention_heads.unwrap_or(32);
                let synth = TransformerConfig {
                    model_type: g.model_type.clone().unwrap_or_else(|| "generic".to_owned()),
                    hidden_size: hidden,
                    num_hidden_layers: layers,
                    vocab_size: vocab,
                    num_attention_heads: q_heads,
                    num_key_value_heads: g.num_key_value_heads,
                    head_dim: g.head_dim,
                    intermediate_size: g.intermediate_size,
                    moe_intermediate_size: g.num_experts.and(g.intermediate_size),
                    num_experts: g.num_experts,
                    num_experts_per_tok: g.num_experts_per_tok,
                    max_position_embeddings: g.max_position_embeddings.unwrap_or(131_072),
                    rms_norm_eps: 1e-6,
                    rope_theta: 1_000_000.0,
                    tie_word_embeddings: false,
                };
                Self::from_transformer_config(ModelArch::Other, &synth)
            }
        }
    }

    #[expect(
        clippy::too_many_lines,
        reason = "Derives full hybrid dense/MoE memory profile from Qwen4Config in one cohesive pass."
    )]
    fn from_qwen4_config(q: &Qwen4Config) -> Self {
        let h = q.hidden_size as u64;
        let full_layers = q.num_full_attention_layers();
        let linear_layers = q.num_linear_attention_layers();
        let total_layers = q.num_hidden_layers;

        let is_moe = q.num_experts > 0 && q.moe_intermediate_size > 0;
        let num_moe_layers = if is_moe { total_layers } else { 0 };

        // Routed experts: 3 matrices (gate, up, down) * E * H * I per layer.
        let routed_per_layer = if is_moe {
            3 * (q.num_experts as u64) * h * (q.moe_intermediate_size as u64)
        } else {
            0
        };
        let ffn_dense_per_layer = 3 * h * (q.shared_expert_intermediate_size as u64);
        let shared_per_layer = if is_moe { ffn_dense_per_layer } else { 0 };

        // Linear-attention (Gated DeltaNet) dense weights per layer:
        // qkv_proj (H -> 2*key_dim + val_dim), z_proj (H -> val_dim), out_proj (val_dim -> H),
        // decay/gate projections + conv weights.
        let lin_conv_dim = q.linear_conv_dim() as u64;
        let lin_val_dim = q.linear_value_dim() as u64;
        let lin_attn_per_layer = h * lin_conv_dim
            + h * lin_val_dim
            + lin_val_dim * h
            + 2 * h * (q.linear_num_value_heads as u64)
            + lin_conv_dim * (q.linear_conv_kernel_dim as u64);

        // Full-attention (Gated GQA / QSA) dense weights per layer:
        // q_proj (gated 2x if output_gate_type is set), k_proj, v_proj, o_proj, optional indexer proj.
        let q_dim = (q.num_attention_heads * q.head_dim) as u64;
        let kv_dim = (q.num_key_value_heads * q.head_dim) as u64;
        let q_mult = if q.output_gate_type.is_some() { 2 } else { 1 };
        let idx_dim = (q.indexer_n_heads * q.indexer_head_dim) as u64;
        let idx_proj = if q.indexer_n_heads > 0 {
            h * (idx_dim + q.indexer_head_dim as u64)
        } else {
            0
        };
        let full_attn_per_layer = h * (q_dim * q_mult) + 2 * h * kv_dim + q_dim * h + idx_proj;

        // Router + Hyper-Connections mixers + shared/dense FFN per layer.
        let gate_router_per_layer = if is_moe {
            h * (q.num_experts as u64)
        } else {
            0
        };
        let hc_per_layer = 2 * ((q.hc_count as u64) * h * (q.hc_lowrank as u64));

        let dense_params = (linear_layers as u64) * lin_attn_per_layer
            + (full_layers as u64) * full_attn_per_layer
            + (total_layers as u64) * (ffn_dense_per_layer + gate_router_per_layer + hc_per_layer);

        let vocab_h = (q.vocab_size as u64) * h;
        let has_ple = !q.ple_layer_ids.is_empty();
        // Host PLE n-gram table footprint (each PLE layer holds ngram_vocab_size_base * ple_dim bytes
        // across split BF16/FP8 n-gram tables).
        let ple_table_gib = if has_ple {
            let bytes = (q.ple_layer_ids.len() as f64)
                * (q.ngram_vocab_size_base as f64)
                * (q.ple_dim() as f64);
            bytes / GIB
        } else {
            0.0
        };

        let recurrent_state_elems = linear_layers
            * (q.linear_num_value_heads * q.linear_key_head_dim * q.linear_value_head_dim
                + q.linear_conv_dim() * q.linear_conv_kernel_dim.saturating_sub(1));

        let has_indexer = full_layers > 0 && q.indexer_n_heads > 0;
        let indexer_elems_per_pos = if has_indexer {
            full_layers
                * (q.indexer_kv_heads * q.indexer_head_dim)
                    .div_ceil(q.indexer_compress_ratio.max(1))
        } else {
            0
        };

        let has_mtp = q.mtp_num_hidden_layers > 0;
        let mtp_extra_vram_gib = if has_mtp {
            // MTP draft block + scratch activations (~0.5 GiB for 1 MTP layer).
            0.50 * (q.mtp_num_hidden_layers as f64)
        } else {
            0.0
        };

        let (model_name, arch_label) = if is_moe {
            (
                format!(
                    "qwen4-{}L-E{}x{}",
                    q.num_hidden_layers, q.num_experts, q.num_experts_per_tok
                ),
                ModelArch::Qwen4Moe.label().to_owned(),
            )
        } else {
            (
                format!(
                    "qwen-hybrid-dense-{}L-h{}",
                    q.num_hidden_layers, q.hidden_size
                ),
                "qwen_hybrid_dense".to_owned(),
            )
        };

        Self {
            model_name,
            arch_label,
            hidden_size: q.hidden_size,
            vocab_size: q.vocab_size,
            num_layers: total_layers,
            layer_visits: total_layers,
            num_moe_layers,
            num_experts: q.num_experts,
            num_experts_per_tok: q.num_experts_per_tok,
            expert_intermediate_size: q.moe_intermediate_size,
            has_shared_expert: is_moe && q.shared_expert_intermediate_size > 0,
            shared_expert_intermediate_size: if is_moe {
                q.shared_expert_intermediate_size
            } else {
                0
            },
            num_full_attn_layers: full_layers,
            num_linear_attn_layers: linear_layers,
            kv_heads: q.num_key_value_heads,
            head_dim: q.head_dim,
            effective_attn_window: if has_indexer {
                Some(q.indexer_budget)
            } else {
                None
            },
            routed_expert_params_per_layer: routed_per_layer,
            dense_params,
            active_dense_params_per_tok: dense_params,
            shared_expert_params_per_layer: shared_per_layer,
            lm_head_params: vocab_h,
            embed_params: vocab_h,
            has_ple,
            ple_table_gib,
            has_mtp,
            mtp_extra_vram_gib,
            has_indexer,
            indexer_elems_per_pos,
            recurrent_state_elems_per_stream: recurrent_state_elems,
            max_position_embeddings: q.max_position_embeddings,
            activation_arena_bytes: 16 * 1024 * 1024,
        }
    }

    fn from_transformer_config(arch: ModelArch, t: &TransformerConfig) -> Self {
        let h = t.hidden_size as u64;
        let layers = t.num_hidden_layers;
        let is_deepseek_mla = arch == ModelArch::DeepSeek;
        let is_gemma3 = arch == ModelArch::Gemma && t.model_type.contains("gemma3");

        let q_dim = (t.num_attention_heads * t.head_dim()) as u64;
        let kv_dim = (t.kv_heads() * t.head_dim()) as u64;
        let attn_per_layer = if is_deepseek_mla {
            // MLA projections: q_a (H->1536), q_b (1536->H_q*192), kv_a (H->576), kv_b (512->H_q*256), o_proj (H_q*128->H)
            let nh = t.num_attention_heads as u64;
            h * 1536 + 1536 * nh * 192 + h * 576 + 512 * nh * 256 + nh * 128 * h
        } else {
            h * q_dim + 2 * h * kv_dim + q_dim * h
        };

        let is_moe = t.num_experts.is_some_and(|e| e > 1);
        let num_experts = t.num_experts.unwrap_or(0);
        let top_k = t.num_experts_per_tok.unwrap_or(0);
        let expert_inter = t.moe_intermediate_size.or(t.intermediate_size).unwrap_or(0);

        let (
            num_moe_layers,
            routed_per_layer,
            has_shared_expert,
            shared_inter,
            shared_per_layer,
            dense_params,
        ) = if is_deepseek_mla && is_moe {
            // DeepSeek-V3 / R1: first 3 dense FFN layers + remaining MoE layers with 1 shared expert.
            let dense_layers = 3usize.min(layers);
            let moe_layers = layers.saturating_sub(dense_layers);
            let expert_params = 3 * (num_experts as u64) * h * (expert_inter as u64);
            let shared_params = 3 * h * (expert_inter as u64);
            let gate_params = h * (num_experts as u64);
            let dense_inter = t.intermediate_size.unwrap_or(t.hidden_size * 4) as u64;
            let total_dense = (layers as u64) * attn_per_layer
                + (dense_layers as u64) * (3 * h * dense_inter)
                + (moe_layers as u64) * (shared_params + gate_params);
            (
                moe_layers,
                expert_params,
                true,
                expert_inter,
                shared_params,
                total_dense,
            )
        } else if is_moe {
            let expert_params = 3 * (num_experts as u64) * h * (expert_inter as u64);
            let gate_params = h * (num_experts as u64);
            let total_dense = (layers as u64) * (attn_per_layer + gate_params);
            (layers, expert_params, false, 0, 0, total_dense)
        } else {
            let dense_inter = t.intermediate_size.unwrap_or(t.hidden_size * 4) as u64;
            let total_dense = (layers as u64) * (attn_per_layer + 3 * h * dense_inter);
            (0, 0, false, 0, 0, total_dense)
        };

        let vocab_h = (t.vocab_size as u64) * h;
        // DeepSeek MLA compresses per-layer KV cache to (kv_lora_rank=512 + qk_rope_head_dim=64) = 576 elems
        // (represented as 1 KV head * 288 head_dim so 2 * kv_heads * head_dim == 576).
        let (eff_kv_heads, eff_head_dim) = if is_deepseek_mla {
            (1, 288)
        } else {
            (t.kv_heads(), t.head_dim())
        };
        let effective_attn_window = if is_gemma3 { Some(1024) } else { None };

        Self {
            model_name: if t.model_type.is_empty() {
                format!("{}-{}L", arch.label(), layers)
            } else {
                format!("{}-{}L-h{}", t.model_type, layers, t.hidden_size)
            },
            arch_label: arch.label().to_owned(),
            hidden_size: t.hidden_size,
            vocab_size: t.vocab_size,
            num_layers: layers,
            layer_visits: layers,
            num_moe_layers,
            num_experts,
            num_experts_per_tok: top_k,
            expert_intermediate_size: if is_moe { expert_inter } else { 0 },
            has_shared_expert,
            shared_expert_intermediate_size: shared_inter,
            num_full_attn_layers: layers,
            num_linear_attn_layers: 0,
            kv_heads: eff_kv_heads,
            head_dim: eff_head_dim,
            effective_attn_window,
            routed_expert_params_per_layer: routed_per_layer,
            dense_params,
            active_dense_params_per_tok: dense_params,
            shared_expert_params_per_layer: shared_per_layer,
            lm_head_params: vocab_h,
            embed_params: if t.tie_word_embeddings { 0 } else { vocab_h },
            has_ple: false,
            ple_table_gib: 0.0,
            has_mtp: false,
            mtp_extra_vram_gib: 0.0,
            has_indexer: false,
            indexer_elems_per_pos: 0,
            recurrent_state_elems_per_stream: 0,
            max_position_embeddings: t.max_position_embeddings,
            activation_arena_bytes: 8 * 1024 * 1024,
        }
    }

    fn from_inkling2_config(t: &TextConfig) -> Self {
        let h = t.hidden_size as u64;
        let layers = t.num_hidden_layers;
        let visits = t.layer_visits();
        let q_dim = (t.num_attention_heads * t.head_dim) as u64;
        let kv_dim = (t.num_key_value_heads * t.head_dim) as u64;
        let attn_per_layer = h * q_dim + 2 * h * kv_dim + q_dim * h;
        let gate_router_per_layer = h * (t.n_routed_experts as u64);
        let routed_per_layer = 3 * (t.n_routed_experts as u64) * h * (t.intermediate_size as u64);

        let dense_per_layer = attn_per_layer + gate_router_per_layer;
        let dense_params = (layers as u64) * dense_per_layer;
        let active_dense_params_per_tok = (visits as u64) * dense_per_layer;
        let vocab_h = (t.vocab_size as u64) * h;

        let conv_state_elems = layers * t.hidden_size * t.sconv_kernel_size.saturating_sub(1);

        Self {
            model_name: format!("inkling2-{layers}L-{visits}visits"),
            arch_label: ModelArch::Inkling2.label().to_owned(),
            hidden_size: t.hidden_size,
            vocab_size: t.vocab_size,
            num_layers: layers,
            layer_visits: visits,
            num_moe_layers: layers,
            num_experts: t.n_routed_experts,
            num_experts_per_tok: t.num_experts_per_tok,
            expert_intermediate_size: t.intermediate_size,
            has_shared_expert: false,
            shared_expert_intermediate_size: 0,
            num_full_attn_layers: visits,
            num_linear_attn_layers: 0,
            kv_heads: t.num_key_value_heads,
            head_dim: t.head_dim,
            effective_attn_window: Some(t.sliding_window_size),
            routed_expert_params_per_layer: routed_per_layer,
            dense_params,
            active_dense_params_per_tok,
            shared_expert_params_per_layer: 0,
            lm_head_params: vocab_h,
            embed_params: vocab_h,
            has_ple: false,
            ple_table_gib: 0.0,
            has_mtp: false,
            mtp_extra_vram_gib: 0.0,
            has_indexer: false,
            indexer_elems_per_pos: 0,
            recurrent_state_elems_per_stream: conv_state_elems,
            max_position_embeddings: t.model_max_length,
            activation_arena_bytes: 12 * 1024 * 1024,
        }
    }

    /// Derives a [`ModelMemoryProfile`] directly from any lowered [`ModelGraph`].
    #[expect(
        clippy::too_many_lines,
        reason = "inspects graph operators, tensor shapes, and activation arena plan generically"
    )]
    pub fn from_graph(graph: &ModelGraph, batch: usize, seq_len: usize) -> anyhow::Result<Self> {
        let b = batch.max(1);
        let s = seq_len.max(1);
        let plan = plan_memory(graph, b, s, DEFAULT_BUFFER_ALIGN)?;

        let mut layers_seen = BTreeSet::new();
        let mut moe_layers_seen = BTreeSet::new();
        let mut full_attn_layers_seen = BTreeSet::new();
        let mut linear_attn_layers_seen = BTreeSet::new();
        let mut moe_node_count = 0usize;
        let mut full_attn_nodes = 0usize;
        let mut linear_attn_nodes = 0usize;

        let mut hidden_size = 0usize;
        let mut vocab_size = 0usize;
        let mut num_experts = 0usize;
        let mut top_k = 0usize;
        let mut expert_inter = 0usize;
        let mut kv_heads = 0usize;
        let mut head_dim = 0usize;
        let mut has_ple = false;
        let mut ple_dim = 0usize;
        let mut has_indexer = false;
        let mut indexer_elems_per_pos = 0usize;
        let mut effective_attn_window: Option<usize> = None;

        let mut routed_weight_ids = HashSet::new();
        let mut embed_weight_ids = HashSet::new();
        let mut lm_head_weight_ids = HashSet::new();
        let mut shared_expert_params_total = 0u64;
        let mut shared_expert_layers = BTreeSet::new();

        for node in &graph.nodes {
            if let Some(l) = node.layer {
                layers_seen.insert(l);
            }
            match &node.op {
                OpKind::Embed {
                    vocab_size: v,
                    hidden_size: h,
                } => {
                    vocab_size = vocab_size.max(*v);
                    hidden_size = hidden_size.max(*h);
                    if let Some(&w) = node.inputs.get(1) {
                        embed_weight_ids.insert(w);
                    }
                }
                OpKind::LmHead {
                    vocab_size: v,
                    hidden_size: h,
                    ..
                } => {
                    vocab_size = vocab_size.max(*v);
                    hidden_size = hidden_size.max(*h);
                    if let Some(&w) = node.inputs.get(1) {
                        lm_head_weight_ids.insert(w);
                    }
                }
                OpKind::MoeExpertFfn {
                    num_experts: ne,
                    top_k: tk,
                    hidden_size: h,
                    intermediate_size: inter,
                    ..
                } => {
                    moe_node_count += 1;
                    if let Some(l) = node.layer {
                        moe_layers_seen.insert(l);
                    }
                    num_experts = num_experts.max(*ne);
                    top_k = top_k.max(*tk);
                    hidden_size = hidden_size.max(*h);
                    expert_inter = expert_inter.max(*inter);
                    if let Some(&w) = node.inputs.get(3) {
                        routed_weight_ids.insert(w);
                    }
                }
                OpKind::Sdpa {
                    num_kv_heads: kvh,
                    head_dim: hd,
                    sliding_window,
                    ..
                } => {
                    full_attn_nodes += 1;
                    if let Some(l) = node.layer {
                        full_attn_layers_seen.insert(l);
                    }
                    kv_heads = kv_heads.max(*kvh);
                    head_dim = head_dim.max(*hd);
                    if let Some(w) = sliding_window {
                        effective_attn_window =
                            Some(effective_attn_window.map_or(*w, |cur| cur.max(*w)));
                    }
                }
                OpKind::Qsa {
                    num_kv_heads: kvh,
                    head_dim: hd,
                    topk,
                    compress_ratio,
                    ..
                } => {
                    full_attn_nodes += 1;
                    if let Some(l) = node.layer {
                        full_attn_layers_seen.insert(l);
                    }
                    kv_heads = kv_heads.max(*kvh);
                    head_dim = head_dim.max(*hd);
                    has_indexer = true;
                    indexer_elems_per_pos += 128usize.div_ceil((*compress_ratio).max(1));
                    effective_attn_window =
                        Some(effective_attn_window.map_or(*topk, |cur| cur.max(*topk)));
                }
                OpKind::GdnRecurrent { .. } | OpKind::RecurrentStateStep { .. } => {
                    linear_attn_nodes += 1;
                    if let Some(l) = node.layer {
                        linear_attn_layers_seen.insert(l);
                    }
                }
                OpKind::PleGate { ple_dim: pd } => {
                    has_ple = true;
                    ple_dim = ple_dim.max(*pd);
                }
                OpKind::Linear {
                    in_features,
                    out_features,
                    ..
                } if node.label.contains("shared") => {
                    shared_expert_params_total = shared_expert_params_total
                        .saturating_add((*in_features as u64) * (*out_features as u64));
                    if let Some(l) = node.layer {
                        shared_expert_layers.insert(l);
                    }
                }
                OpKind::FusedGateUpSilu {
                    in_features,
                    intermediate_size,
                    ..
                } if node.label.contains("shared") => {
                    shared_expert_params_total = shared_expert_params_total
                        .saturating_add(2 * (*in_features as u64) * (*intermediate_size as u64));
                    if let Some(l) = node.layer {
                        shared_expert_layers.insert(l);
                    }
                }
                _ => {}
            }
        }

        let mut routed_total_params = 0u64;
        let mut dense_params = 0u64;
        let mut embed_params = 0u64;
        let mut lm_head_params = 0u64;
        let mut recurrent_state_elems = 0usize;

        for desc in &graph.tensors {
            match desc.kind {
                BufferKind::Weight => {
                    let elems = desc.shape.numel(1, 1) as u64;
                    if routed_weight_ids.contains(&desc.id) {
                        routed_total_params = routed_total_params.saturating_add(elems);
                    } else if lm_head_weight_ids.contains(&desc.id) {
                        lm_head_params = lm_head_params.saturating_add(elems);
                    } else if embed_weight_ids.contains(&desc.id) {
                        embed_params = embed_params.saturating_add(elems);
                    } else {
                        dense_params = dense_params.saturating_add(elems);
                    }
                }
                BufferKind::RecurrentState => {
                    recurrent_state_elems =
                        recurrent_state_elems.saturating_add(desc.shape.numel(1, 1));
                }
                _ => {}
            }
        }

        let num_layers = layers_seen
            .len()
            .max(full_attn_layers_seen.len() + linear_attn_layers_seen.len())
            .max(1);
        let num_moe_layers = if moe_layers_seen.is_empty() {
            moe_node_count
        } else {
            moe_layers_seen.len()
        };
        let layer_visits = (full_attn_nodes + linear_attn_nodes).max(num_layers);

        let routed_per_layer = if num_moe_layers > 0 {
            if routed_total_params > 0 {
                routed_total_params / (num_moe_layers as u64)
            } else {
                3 * (num_experts as u64) * (hidden_size as u64) * (expert_inter as u64)
            }
        } else {
            0
        };

        let shared_layers_count = shared_expert_layers.len().max(1) as u64;
        let shared_per_layer = shared_expert_params_total / shared_layers_count;
        let shared_inter = if hidden_size > 0 && shared_per_layer > 0 {
            (shared_per_layer / (3 * hidden_size as u64)) as usize
        } else {
            0
        };

        let visit_scale = (layer_visits as f64) / (num_layers.max(1) as f64);
        #[expect(
            clippy::cast_sign_loss,
            reason = "dense_params and visit_scale are non-negative"
        )]
        let active_dense = ((dense_params as f64) * visit_scale) as u64;

        let ple_table_gib = if has_ple {
            (10_000_000.0 * (ple_dim.max(hidden_size) as f64)) / GIB
        } else {
            0.0
        };

        Ok(Self {
            model_name: graph.name.clone(),
            arch_label: "graph-ir".to_owned(),
            hidden_size: hidden_size.max(1),
            vocab_size,
            num_layers,
            layer_visits,
            num_moe_layers,
            num_experts,
            num_experts_per_tok: top_k,
            expert_intermediate_size: expert_inter,
            has_shared_expert: shared_per_layer > 0,
            shared_expert_intermediate_size: shared_inter,
            num_full_attn_layers: if full_attn_layers_seen.is_empty() {
                full_attn_nodes
            } else {
                full_attn_layers_seen.len()
            },
            num_linear_attn_layers: if linear_attn_layers_seen.is_empty() {
                linear_attn_nodes
            } else {
                linear_attn_layers_seen.len()
            },
            kv_heads: kv_heads.max(1),
            head_dim: head_dim.max(1),
            effective_attn_window,
            routed_expert_params_per_layer: routed_per_layer,
            dense_params,
            active_dense_params_per_tok: active_dense,
            shared_expert_params_per_layer: shared_per_layer,
            lm_head_params,
            embed_params,
            has_ple,
            ple_table_gib,
            has_mtp: false,
            mtp_extra_vram_gib: 0.0,
            has_indexer,
            indexer_elems_per_pos,
            recurrent_state_elems_per_stream: recurrent_state_elems,
            max_position_embeddings: 1_048_576,
            activation_arena_bytes: plan.arena_bytes,
        })
    }

    /// Total routed expert parameter count across all MoE layers.
    #[must_use]
    pub const fn total_routed_params(&self) -> u64 {
        self.routed_expert_params_per_layer
            .saturating_mul(self.num_moe_layers as u64)
    }

    /// Total parameter count across routed experts, dense layers, embeddings, and LM head.
    #[must_use]
    pub const fn total_params(&self) -> u64 {
        self.total_routed_params()
            .saturating_add(self.dense_params)
            .saturating_add(self.embed_params)
            .saturating_add(self.lm_head_params)
    }
}

/// Input specification for [`solve_offload`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SolveRequest {
    /// Target hardware specification.
    pub target: TargetSpec,
    /// Optional total VRAM capacity override in GiB (e.g. `Some(16.0)` to simulate a 16 GB tier).
    pub vram_budget_gib: Option<f64>,
    /// Model memory & active-parameter profile derived from a [`ModelGraph`] or [`ModelConfig`].
    pub model_stats: ModelMemoryProfile,
    /// Concurrent decode batch size / stream count (`>= 1`).
    pub batch: usize,
    /// Target KV-cache context length in tokens (`>= 1`).
    pub context_len: usize,
    /// Allow Multi-Token Prediction (MTP) speculative decoding candidates when supported by model.
    pub allow_mtp: bool,
    /// Allow simultaneous dual-bus offload splits (`cpu-simd` + `gpu-uva`).
    pub allow_dual_bus: bool,
    /// VRAM headroom safety margin reserved below `usable_vram_gib` (default `0.75` GiB).
    pub safety_margin_gib: f64,
    /// Optional filter pinning dense trunk weight precision (`"nvfp4"`, `"nvfp4-all"`, `"int8"`, `"fp8"`, `"bf16"`, `"q4-g64"`).
    #[serde(default)]
    pub weights_format: Option<String>,
    /// Optional filter pinning routed MoE expert precision (`"nvfp4"`, `"hint4xl"`, `"int8"`, `"fp8"`, `"bf16"`, `"q4-g64"`).
    #[serde(default)]
    pub experts_format: Option<String>,
    /// Optional filter pinning output LM-head precision (`"nvfp4"`, `"int8"`, `"fp8"`, `"bf16"`).
    #[serde(default)]
    pub lm_head_format: Option<String>,
}

impl SolveRequest {
    /// Creates a [`SolveRequest`] with sensible defaults (`batch=1`, `context_len=4096`,
    /// `safety_margin_gib=0.75`, `allow_mtp=false`, `allow_dual_bus=false`, and unconstrained
    /// mixed-precision axes).
    #[must_use]
    pub fn new(target: TargetSpec, model_stats: ModelMemoryProfile) -> Self {
        Self {
            target,
            vram_budget_gib: None,
            model_stats,
            batch: 1,
            context_len: 4096,
            allow_mtp: false,
            allow_dual_bus: false,
            safety_margin_gib: DEFAULT_SAFETY_MARGIN_GIB,
            weights_format: None,
            experts_format: None,
            lm_head_format: None,
        }
    }
}

/// A single feasible, ranked VRAM/offload configuration produced by [`solve_offload`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SolvedOffloadPlan {
    /// Dense trunk weight quantization format (`"nvfp4"`, `"nvfp4-all"`, `"fp8"`, `"int8"`, `"bf16"`, `"q4-g64"`).
    pub weights_format: String,
    /// Optional independent routed MoE expert quantization format (`"nvfp4"`, `"hint4xl"`, `"fp8"`, `"bf16"`, `"q4-g64"`).
    /// When `None`, routed experts share `weights_format` (or the model is dense).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub experts_format: Option<String>,
    /// Output LM head quantization format (`"nvfp4"`, `"fp8"`, `"int8"`, `"bf16"`).
    pub lm_head_format: String,
    /// KV-cache precision & placement (`"fp8"`, `"fp8-host"`, `"nvfp4-host"`, `"bf16"`).
    pub kv_mode: String,
    /// Linear-attention recurrent state precision (`"fp8"` or `"fp16"`).
    pub gdn_state: String,
    /// Sparse-attention indexer precision (`"fp8"` or `"bf16"`).
    pub indexer: String,
    /// PLE n-gram table host placement (`"pinned"`, `"mmap"`, or `"auto"`).
    pub ple_mode: String,
    /// Whether Multi-Token Prediction speculative head is enabled.
    pub mtp: bool,
    /// Total MoE layers offloaded to host RAM (`cpu_simd_layers + gpu_uva_layers`).
    pub offload_layers: usize,
    /// Offloaded MoE layers executed on host CPU SIMD (DDR + L3).
    pub cpu_simd_layers: usize,
    /// Offloaded MoE layers streamed to GPU over PCIe UVA.
    pub gpu_uva_layers: usize,
    /// Fraction of hot experts per offloaded layer kept pinned in VRAM (`0.0..=0.5`).
    pub hot_expert_vram_fraction: f64,
    /// Analytical Zipf hit rate achieved by `hot_expert_vram_fraction` (`0.0..=1.0`).
    pub zipf_hit_rate: f64,
    /// Estimated total device VRAM footprint in GiB at `(batch, context_len)`.
    pub est_vram_gib: f64,
    /// Estimated page-locked (pinned) host RAM footprint in GiB.
    pub est_pinned_ram_gib: f64,
    /// Estimated steady-state decode throughput in tokens/sec.
    pub est_tok_s: f64,
    /// Estimated 4K-prompt prefill throughput in tokens/sec.
    #[serde(default)]
    pub est_prefill_tok_s: f64,
    /// Estimated relative quantization fidelity score (`0.0..=100.0`, where `100.0` is full BF16).
    /// Monotonic across upgrades to dense trunk, routed experts, LM head, and KV-cache precision.
    #[serde(default)]
    pub est_quality_score: f64,
    /// Estimated utilization of the dominant memory/interconnect bandwidth (`%`).
    pub est_bw_util_pct: f64,
    /// Maximum KV-cache context length (rounded down to 1024-token blocks) that fits within budget.
    pub max_context_at_budget: usize,
    /// Primary performance bottleneck for this plan.
    pub bottleneck: BottleneckKind,
    /// `true` if this plan lies on the 4-objective Pareto frontier (`tok/s`, `max_ctx`, `quality`, `-vram`).
    pub pareto_optimal: bool,
    /// Ready-to-run `siphon bench` CLI flags.
    pub siphon_bench_flags: Vec<String>,
    /// Ready-to-run `siphon serve` CLI flags.
    pub siphon_serve_flags: Vec<String>,
    /// Advisory warnings (e.g. forced `--ple mmap` on low-RAM hosts).
    pub warnings: Vec<String>,
}

impl SolvedOffloadPlan {
    /// Human-readable offload mode label (`"gpu"`, `"cpu-simd"`, `"gpu-uva"`, `"dual-bus"`).
    #[must_use]
    pub const fn offload_mode_label(&self) -> &'static str {
        if self.offload_layers == 0 {
            "gpu"
        } else if self.cpu_simd_layers > 0 && self.gpu_uva_layers > 0 {
            "dual-bus"
        } else if self.cpu_simd_layers > 0 {
            "cpu-simd"
        } else {
            "gpu-uva"
        }
    }
}

/// Ranked output and Pareto frontier returned by [`solve_offload`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SolveResult {
    /// Effective hardware target specification (after any VRAM budget override).
    pub target: TargetSpec,
    /// Model memory & active-parameter profile solved against.
    pub model: ModelMemoryProfile,
    /// Batch size solved for.
    pub batch: usize,
    /// Context length solved for.
    pub context_len: usize,
    /// Strict VRAM ceiling enforced (`usable_vram_gib - safety_margin_gib`).
    pub effective_vram_limit_gib: f64,
    /// Strict pinned host RAM ceiling enforced (`0.70 * host_ram_gib`).
    pub max_pinned_ram_gib: f64,
    /// Total candidate configurations evaluated.
    pub evaluated_count: usize,
    /// Total candidates passing both VRAM and host-RAM OOM constraints.
    pub feasible_count: usize,
    /// Top feasible candidates ranked by descending `est_tok_s` (tie-broken by lower VRAM).
    pub candidates: Vec<SolvedOffloadPlan>,
    /// Non-dominated 3-objective Pareto frontier (`+est_tok_s`, `+max_context_at_budget`, `-est_vram_gib`).
    pub pareto_frontier: Vec<SolvedOffloadPlan>,
}

/// Analytical Zipf-law cumulative hit rate when pinning the top `hot_fraction` of `num_experts`
/// experts in VRAM (power-law exponent `s = 0.92`, matching empirical MoE routing telemetry:
/// `~0.60` hit rate at 12.5% and `~0.72` at 25% for 256 experts).
#[must_use]
pub fn zipf_hot_hit_rate(num_experts: usize, hot_fraction: f64) -> f64 {
    if hot_fraction <= 0.0 || num_experts == 0 {
        return 0.0;
    }
    if hot_fraction >= 1.0 {
        return 1.0;
    }
    #[expect(
        clippy::cast_sign_loss,
        reason = "hot_fraction is checked to be in (0, 1) and num_experts > 0"
    )]
    let hot_k = ((num_experts as f64) * hot_fraction).round().max(1.0) as usize;
    let hot_k = hot_k.min(num_experts);
    let exponent = 0.92_f64;
    let mut total_h = 0.0_f64;
    let mut hot_h = 0.0_f64;
    for rank in 1..=num_experts {
        let w = (rank as f64).powf(-exponent);
        total_h += w;
        if rank <= hot_k {
            hot_h += w;
        }
    }
    if total_h > 0.0 {
        (hot_h / total_h).clamp(0.0, 1.0)
    } else {
        hot_fraction
    }
}

/// Expected number of unique experts activated per layer across `batch` concurrent tokens.
#[must_use]
fn expected_unique_experts(num_experts: usize, top_k: usize, batch: usize) -> f64 {
    if num_experts == 0 || top_k == 0 {
        return 0.0;
    }
    let e = num_experts as f64;
    let k = (top_k.min(num_experts)) as f64;
    if batch <= 1 {
        return k;
    }
    let p_miss_one = ((e - k) / e).clamp(0.0, 1.0);
    let p_miss_all = p_miss_one.powf(batch as f64);
    (e * (1.0 - p_miss_all)).clamp(k, e)
}

/// Resolved precision descriptor bridging solver format labels (`"nvfp4"`, `"hint4xl"`,
/// `"fp8"`, `"int8"`, `"bf16"`, `"q4-g64"`, `"nvfp4-all"`) onto Laminar's unified
/// [`TensorFormat`] / [`crate::format::CustomBlockQuant`] algebra.
#[derive(Debug, Clone, PartialEq)]
pub struct SolverFormatDescriptor {
    /// Canonical CLI / recipe identifier.
    pub id: &'static str,
    /// Underlying dynamic tensor storage & block-quantization descriptor.
    pub tensor_format: TensorFormat,
    /// Companion embedding tensor format when embeddings are held at a different precision.
    pub embed_format: TensorFormat,
    /// Optional effective dense-trunk BPP override for mixed-precision presets that keep
    /// sensitive norms/routers/projections unquantized (e.g. `"nvfp4"`).
    pub dense_bpp_override: Option<f64>,
    /// Optional effective embedding BPP override for partial mixed-precision presets.
    pub embed_bpp_override: Option<f64>,
    /// Relative single-component quantization fidelity in `(0.0, 1.0]` (`1.0` = BF16).
    pub quality_factor: f64,
}

impl SolverFormatDescriptor {
    /// Resolves a CLI/solver format label onto its [`TensorFormat`]-backed descriptor.
    #[must_use]
    pub fn resolve(name: &str) -> Option<Self> {
        let int8_block = TensorFormat::block_scaled(NumberFormat::I8, 64, NumberFormat::F16, true);
        match name {
            "bf16" => Some(Self {
                id: "bf16",
                tensor_format: TensorFormat::bf16(),
                embed_format: TensorFormat::bf16(),
                dense_bpp_override: None,
                embed_bpp_override: None,
                quality_factor: 1.000,
            }),
            "f16" | "fp16" => Some(Self {
                id: "fp16",
                tensor_format: TensorFormat::f16(),
                embed_format: TensorFormat::f16(),
                dense_bpp_override: None,
                embed_bpp_override: None,
                quality_factor: 1.000,
            }),
            "fp8" | "mxfp8" => Some(Self {
                id: "fp8",
                tensor_format: TensorFormat::mxfp8(),
                embed_format: TensorFormat::mxfp8(),
                dense_bpp_override: None,
                embed_bpp_override: None,
                quality_factor: 0.992,
            }),
            "int8" => Some(Self {
                id: "int8",
                tensor_format: int8_block.clone(),
                embed_format: int8_block,
                dense_bpp_override: None,
                embed_bpp_override: None,
                quality_factor: 0.990,
            }),
            "hint4xl" => Some(Self {
                id: "hint4xl",
                tensor_format: TensorFormat::custom_block(Hint4XlBlockQuant),
                embed_format: TensorFormat::mxfp8(),
                dense_bpp_override: None,
                embed_bpp_override: None,
                quality_factor: 0.962,
            }),
            "nvfp4-all" => Some(Self {
                id: "nvfp4-all",
                tensor_format: TensorFormat::nvfp4(),
                embed_format: TensorFormat::nvfp4(),
                dense_bpp_override: None,
                embed_bpp_override: None,
                quality_factor: 0.935,
            }),
            "q4-g64" => Some(Self {
                id: "q4-g64",
                tensor_format: TensorFormat::q4_g64(),
                embed_format: TensorFormat::q4_g64(),
                dense_bpp_override: None,
                embed_bpp_override: None,
                quality_factor: 0.945,
            }),
            // Standard "nvfp4" quantizes main dense matmuls to 4.5-bit NVFP4 while retaining
            // embeddings and sensitive norms/routers in higher precision.
            "nvfp4" => Some(Self {
                id: "nvfp4",
                tensor_format: TensorFormat::nvfp4(),
                embed_format: TensorFormat::bf16(),
                dense_bpp_override: Some(0.62),
                embed_bpp_override: Some(1.65),
                quality_factor: 0.945,
            }),
            _ => None,
        }
    }

    /// Resolves `name`, defaulting to `"nvfp4"` for unknown legacy labels.
    #[must_use]
    pub fn resolve_or_default(name: &str) -> Self {
        Self::resolve(name).unwrap_or_else(|| Self::resolve("nvfp4").expect("nvfp4 descriptor"))
    }

    /// Effective bytes per parameter derived directly from [`TensorFormat::effective_bytes_per_elem`].
    #[must_use]
    pub fn effective_bpp(&self) -> f64 {
        self.tensor_format.effective_bytes_per_elem()
    }

    /// Effective `(dense_bpp, embed_bpp)` pair for the dense trunk and token embeddings.
    #[must_use]
    pub fn dense_and_embed_bpp(&self) -> (f64, f64) {
        let dense = self
            .dense_bpp_override
            .unwrap_or_else(|| self.effective_bpp());
        let embed = self
            .embed_bpp_override
            .unwrap_or_else(|| self.embed_format.effective_bytes_per_elem());
        (dense, embed)
    }

    /// Returns `true` if backed by a [`ScaleTransform::Custom`] block quantizer with `id`.
    #[must_use]
    pub fn is_custom_quant(&self, id: &str) -> bool {
        matches!(&self.tensor_format.scaling, ScaleTransform::Custom(c) if c.id() == id)
    }

    /// Returns `true` if the payload scalar element is sub-byte (`< 8` bits).
    #[must_use]
    pub fn is_sub_byte(&self) -> bool {
        self.tensor_format.element.total_bits() < 8
    }

    /// Returns `true` if the payload scalar element is `FP4 E2M1` (NVFP4).
    #[must_use]
    pub fn is_fp4(&self) -> bool {
        self.tensor_format.element == NumberFormat::FP4_E2M1
    }

    /// Returns `true` if the payload scalar element is `FP8 E4M3`.
    #[must_use]
    pub fn is_fp8(&self) -> bool {
        self.tensor_format.element == NumberFormat::FP8_E4M3
    }

    /// Returns `true` if the payload scalar element is an 8-bit integer (`I8`/`U8`).
    #[must_use]
    pub const fn is_int8(&self) -> bool {
        matches!(
            self.tensor_format.element,
            NumberFormat::Int { bits: 8, .. }
        )
    }
}

/// Resolves KV-cache mode onto `(device_format_opt, host_format_opt, quality_factor)`.
fn resolve_kv_mode_formats(kv_mode: &str) -> (Option<TensorFormat>, Option<TensorFormat>, f64) {
    let fp8_kv = TensorFormat::block_scaled(NumberFormat::FP8_E4M3, 32, NumberFormat::F16, true);
    match kv_mode {
        "fp8-host" => (None, Some(fp8_kv), 0.992),
        "nvfp4-host" => (None, Some(TensorFormat::nvfp4()), 0.960),
        "fp8" => (Some(fp8_kv), None, 0.992),
        "bf16" => (Some(TensorFormat::bf16()), None, 1.000),
        _ => (Some(TensorFormat::bf16()), None, 0.985),
    }
}

/// Resolves GDN recurrent state format onto its [`TensorFormat`].
fn resolve_gdn_state_format(gdn_state: &str) -> TensorFormat {
    if gdn_state == "fp8" {
        TensorFormat::block_scaled(NumberFormat::FP8_E4M3, 32, NumberFormat::F16, true)
    } else {
        TensorFormat::f16()
    }
}

/// Resolves sparse-attention indexer format onto its [`TensorFormat`].
fn resolve_indexer_format(indexer: &str) -> TensorFormat {
    if indexer == "fp8" {
        TensorFormat::mxfp8()
    } else {
        TensorFormat::bf16()
    }
}

/// Component-weighted quantization fidelity score (`0.0..=100.0`, `100.0` = all BF16).
fn estimate_quality_score(
    model: &ModelMemoryProfile,
    dense_desc: &SolverFormatDescriptor,
    experts_desc: &SolverFormatDescriptor,
    lm_head_desc: &SolverFormatDescriptor,
    kv_q: f64,
) -> f64 {
    let dense_q = dense_desc.quality_factor;
    let lm_q = lm_head_desc.quality_factor;
    let score = if model.num_moe_layers > 0 {
        let exp_q = experts_desc.quality_factor;
        0.40 * exp_q + 0.40 * dense_q + 0.15 * lm_q + 0.05 * kv_q
    } else {
        0.80 * dense_q + 0.15 * lm_q + 0.05 * kv_q
    };
    (score * 100.0).clamp(0.0, 100.0)
}

/// Relative decode memory-bandwidth realization factor for a [`SolverFormatDescriptor`] on `target`.
fn format_decode_bw_factor(target: &TargetSpec, desc: &SolverFormatDescriptor) -> f64 {
    if target.arch == TargetArch::Metal {
        return if desc.is_sub_byte() {
            0.72
        } else if desc.tensor_format.element.total_bits() <= 8 {
            0.74
        } else {
            0.78
        };
    }
    // On 1.79 TB/s Blackwell GDDR7, HINT4XL dp4a+WHT ALU trims ~16% off expert DRAM efficiency;
    // on Ada/Ampere GDDR6X it is fully DRAM-bound.
    if desc.is_custom_quant("hint4xl") && target.arch == TargetArch::CudaSm120a {
        0.84
    } else if desc.is_fp4() && target.arch == TargetArch::CudaSm120a {
        0.94
    } else if desc.is_fp4() {
        0.97
    } else {
        1.00
    }
}

fn gpu_bw_efficiency(
    target: &TargetSpec,
    dense_desc: &SolverFormatDescriptor,
    experts_desc: &SolverFormatDescriptor,
    routed_share: f64,
) -> f64 {
    if target.arch.is_cpu() {
        return target.cpu_simd.gemv_bw_efficiency();
    }
    let routed_w = routed_share.clamp(0.0, 1.0);
    let dense_f = format_decode_bw_factor(target, dense_desc);
    let routed_f = format_decode_bw_factor(target, experts_desc);
    let blended_fmt = dense_f * (1.0 - routed_w) + routed_f * routed_w;
    if target.arch == TargetArch::Metal {
        return blended_fmt;
    }
    // Calibrated against live Siphon CUDA measurements on RTX 5090 (sm_120a), RTX 4090 (sm_89),
    // and RTX 3090 (sm_86). Note that `rtx5090` (1697.5 GB/s) and `rtx4090` (953.8 GB/s) store
    // empirical sustained STREAM bandwidth in `TargetSpec`, whereas `rtx3090` (936.2 GB/s) stores
    // datasheet peak (~93.5% sustained GDDR6X), accounted for via the arch factor below.
    let arch_sustained = match target.arch {
        TargetArch::CudaSm120a | TargetArch::CudaSm90a => 0.94,
        TargetArch::CudaSm89 | TargetArch::CudaSm80 => 0.92,
        TargetArch::CudaSm86 => 0.88,
        TargetArch::CudaSm75 => 0.84,
        _ => 0.85,
    };
    arch_sustained * blended_fmt
}

/// Effective sustained prefill TFLOP/s for a [`SolverFormatDescriptor`] on `target`.
fn format_prefill_eff_tflops(
    target: &TargetSpec,
    desc: &SolverFormatDescriptor,
    is_routed: bool,
) -> f64 {
    use crate::{cost_model::peak_tflops_for, dsl::MmaInst};

    let is_hint4xl = desc.is_custom_quant("hint4xl");
    let is_fp4 = desc.is_fp4();
    let is_int8 = desc.is_int8();
    let is_fp8 = desc.is_fp8();

    let (peak, mfu) = match target.arch {
        TargetArch::CudaSm120a => {
            if is_fp4 && target.native_fp4_mma {
                (
                    peak_tflops_for(target, MmaInst::CudaMxf4Nvf4Sm120),
                    if is_routed { 0.155 } else { 0.165 },
                )
            } else if is_hint4xl {
                (peak_tflops_for(target, MmaInst::CudaM16n8k32Int8), 0.255)
            } else if is_int8 {
                (peak_tflops_for(target, MmaInst::CudaM16n8k32Int8), 0.275)
            } else if is_fp8 {
                (
                    peak_tflops_for(target, MmaInst::CudaM16n8k32Fp8F16Accum),
                    0.295,
                )
            } else {
                (peak_tflops_for(target, MmaInst::CudaM16n8k16Bf16), 0.36)
            }
        }
        TargetArch::CudaSm90a => {
            if is_hint4xl || is_int8 {
                (peak_tflops_for(target, MmaInst::CudaM16n8k32Int8), 0.24)
            } else {
                (peak_tflops_for(target, MmaInst::CudaWgmmaSm90), 0.26)
            }
        }
        TargetArch::CudaSm89 => {
            if is_hint4xl || is_int8 {
                (peak_tflops_for(target, MmaInst::CudaM16n8k32Int8), 0.186)
            } else if is_fp4 || is_fp8 {
                (
                    peak_tflops_for(target, MmaInst::CudaM16n8k32Fp8F16Accum),
                    0.185,
                )
            } else {
                (peak_tflops_for(target, MmaInst::CudaM16n8k16Bf16), 0.34)
            }
        }
        TargetArch::CudaSm86 => {
            // Ampere GA102: INT8 TC is 284 TOP/s (2x FP16-F16, 4x BF16-F32).
            if is_hint4xl {
                (peak_tflops_for(target, MmaInst::CudaM16n8k32Int8), 0.250)
            } else if is_int8 {
                (peak_tflops_for(target, MmaInst::CudaM16n8k32Int8), 0.220)
            } else if is_fp8 {
                (
                    peak_tflops_for(target, MmaInst::CudaM16n8k16F16Accum),
                    0.300,
                )
            } else if is_fp4 {
                (
                    peak_tflops_for(target, MmaInst::CudaM16n8k16F16Accum),
                    0.250,
                )
            } else {
                (peak_tflops_for(target, MmaInst::CudaM16n8k16Bf16), 0.35)
            }
        }
        TargetArch::CudaSm80 => {
            if is_hint4xl || is_int8 {
                (peak_tflops_for(target, MmaInst::CudaM16n8k32Int8), 0.22)
            } else {
                (peak_tflops_for(target, MmaInst::CudaM16n8k16F16Accum), 0.28)
            }
        }
        TargetArch::CudaSm75 => {
            if is_hint4xl || is_int8 {
                (peak_tflops_for(target, MmaInst::CudaM8n8k16Int8), 0.18)
            } else {
                (peak_tflops_for(target, MmaInst::CudaM16n8k8F16Accum), 0.24)
            }
        }
        TargetArch::Metal => (peak_tflops_for(target, MmaInst::MetalSimdgroup8x8), 0.28),
        TargetArch::VulkanCoopMat => (peak_tflops_for(target, MmaInst::VulkanCoopMat16x16), 0.22),
        TargetArch::CpuAvx512 | TargetArch::CpuAvx2 | TargetArch::CpuNeon => {
            (peak_tflops_for(target, MmaInst::None), 0.30)
        }
    };
    (peak * mfu).max(1e-3)
}

/// Estimates 4K-prompt prefill throughput in tokens/sec by summing independent component compute
/// times for routed MoE experts (`experts_desc`), dense trunk (`dense_desc`), and attention.
fn estimate_prefill_tok_s(
    target: &TargetSpec,
    model: &ModelMemoryProfile,
    dense_desc: &SolverFormatDescriptor,
    experts_desc: &SolverFormatDescriptor,
    offload_layers: usize,
    is_dense_offload: bool,
) -> f64 {
    let visit_ratio = (model.layer_visits as f64) / (model.num_layers.max(1) as f64);
    let active_routed_per_tok = if model.num_experts > 0 && model.num_moe_layers > 0 {
        let frac =
            (model.num_experts_per_tok.min(model.num_experts) as f64) / (model.num_experts as f64);
        (model.routed_expert_params_per_layer as f64)
            * frac
            * (model.num_moe_layers as f64)
            * visit_ratio
    } else {
        0.0
    };
    let routed_flops_per_tok = 2.0 * active_routed_per_tok;
    let dense_flops_per_tok = 2.0 * (model.active_dense_params_per_tok as f64);
    let prefill_seq = 4096.0_f64;
    let attn_window = model
        .effective_attn_window
        .map_or(prefill_seq, |w| prefill_seq.min(w as f64));
    let attn_flops_per_tok = 2.0
        * (model.num_full_attn_layers as f64)
        * (model.kv_heads.max(1) as f64)
        * 4.0
        * (model.head_dim as f64)
        * (attn_window * 0.5);

    let attn_desc = SolverFormatDescriptor::resolve("fp8").expect("fp8 descriptor");
    let routed_rate = format_prefill_eff_tflops(target, experts_desc, true) * 1e12;
    let dense_rate = format_prefill_eff_tflops(target, dense_desc, false) * 1e12;
    let attn_rate = format_prefill_eff_tflops(target, &attn_desc, false) * 1e12;
    let compute_time_s = prefill_seq
        * (routed_flops_per_tok / routed_rate
            + dense_flops_per_tok / dense_rate
            + attn_flops_per_tok / attn_rate);

    // Account for PCIe/DDR weight streaming overhead during prefill when layers are offloaded.
    let offload_time_s = if offload_layers > 0 && !target.unified_memory {
        let (dense_bpp, _) = dense_desc.dense_and_embed_bpp();
        let routed_bpp = experts_desc.effective_bpp();
        let bytes_per_layer = if is_dense_offload {
            (model.dense_params as f64 / model.num_layers.max(1) as f64) * dense_bpp
        } else {
            (model.routed_expert_params_per_layer as f64) * routed_bpp
        };
        let offloaded_gb = (offload_layers as f64 * visit_ratio * bytes_per_layer) / DECIMAL_GB;
        let stream_bw = (target.pcie_bw_gbs * 0.80).max(1.0);
        offloaded_gb / stream_bw
    } else {
        0.0
    };

    prefill_seq / (compute_time_s + offload_time_s).max(1e-6)
}

/// Evaluates one concrete offload & mixed-precision quantization configuration analytically.
#[derive(Debug, Clone, Copy)]
pub struct CandidateConfig<'a> {
    /// Dense trunk weight precision (`"nvfp4"`, `"nvfp4-all"`, `"fp8"`, `"int8"`, `"bf16"`, `"q4-g64"`).
    pub weights_format: &'a str,
    /// Optional independent routed MoE expert precision (`None` inherits `weights_format`).
    pub experts_format: Option<&'a str>,
    pub lm_head_format: &'a str,
    pub kv_mode: &'a str,
    pub gdn_state: &'a str,
    pub indexer: &'a str,
    pub ple_mode: &'a str,
    pub mtp: bool,
    pub cpu_simd_layers: usize,
    pub gpu_uva_layers: usize,
    pub hot_expert_vram_fraction: f64,
}

/// Analytically evaluates a single [`CandidateConfig`] for `(target, model, batch, context_len)`.
///
/// Returns `(plan, fits_vram, fits_host_ram)` so both the search engine and unit tests can
/// inspect exact timing/VRAM predictions for any specific point.
#[must_use]
#[expect(
    clippy::too_many_lines,
    reason = "complete physics-based VRAM, pinned-RAM, bandwidth, Zipf, L3, and dual-bus evaluator"
)]
pub fn evaluate_candidate(
    target: &TargetSpec,
    model: &ModelMemoryProfile,
    batch: usize,
    context_len: usize,
    vram_limit_gib: f64,
    max_pinned_ram_gib: f64,
    cfg: CandidateConfig<'_>,
) -> (SolvedOffloadPlan, bool, bool) {
    let batch = batch.max(1);
    let context_len = context_len.max(1);
    let is_dense_offload = model.num_moe_layers == 0;
    let max_offload_layers = if is_dense_offload {
        model.num_layers
    } else {
        model.num_moe_layers
    };
    let offload_layers = (cfg.cpu_simd_layers + cfg.gpu_uva_layers).min(max_offload_layers);
    let cpu_layers = cfg.cpu_simd_layers.min(offload_layers);
    let uva_layers = offload_layers.saturating_sub(cpu_layers);
    let hot_frac = if !is_dense_offload && offload_layers > 0 {
        cfg.hot_expert_vram_fraction.clamp(0.0, 0.5)
    } else {
        0.0
    };
    let zipf_hit = zipf_hot_hit_rate(model.num_experts, hot_frac);
    let cold_miss_frac = 1.0 - zipf_hit;

    let eff_experts_format = cfg.experts_format.unwrap_or(cfg.weights_format);
    let dense_desc = SolverFormatDescriptor::resolve_or_default(cfg.weights_format);
    let experts_desc = SolverFormatDescriptor::resolve_or_default(eff_experts_format);
    let lm_head_desc = SolverFormatDescriptor::resolve_or_default(cfg.lm_head_format);
    let (dense_bpp, embed_bpp) = dense_desc.dense_and_embed_bpp();
    let routed_bpp = experts_desc.effective_bpp();
    let lm_bpp = lm_head_desc.effective_bpp();

    // 1. Device VRAM breakdown (GiB)
    let routed_layer_gib = (model.routed_expert_params_per_layer as f64 * routed_bpp) / GIB;
    let dense_layer_params = (model.dense_params as f64) / (model.num_layers.max(1) as f64);
    let dense_layer_gib = (dense_layer_params * dense_bpp) / GIB;
    let gpu_full_moe_layers = if is_dense_offload {
        0.0
    } else {
        model.num_moe_layers.saturating_sub(offload_layers) as f64
    };
    let gpu_hot_moe_equiv = if is_dense_offload {
        0.0
    } else {
        (offload_layers as f64) * hot_frac
    };
    let routed_vram_gib = routed_layer_gib * (gpu_full_moe_layers + gpu_hot_moe_equiv);

    let offloaded_dense_gib = if is_dense_offload {
        dense_layer_gib * (offload_layers as f64)
    } else {
        0.0
    };
    let dense_vram_gib =
        ((model.dense_params as f64 * dense_bpp + model.embed_params as f64 * embed_bpp) / GIB
            - offloaded_dense_gib)
            .max(0.0);
    let lm_vram_gib = (model.lm_head_params as f64 * lm_bpp) / GIB;

    let gdn_bpe = resolve_gdn_state_format(cfg.gdn_state).effective_bytes_per_elem();
    let state_vram_gib =
        (batch as f64 * model.recurrent_state_elems_per_stream as f64 * gdn_bpe) / GIB;

    // Per-position KV + sparse indexer bytes across all full-attention layers.
    let kv_elems_per_pos =
        (model.num_full_attn_layers * 2 * model.kv_heads * model.head_dim) as f64;
    let idx_bpe = resolve_indexer_format(cfg.indexer).effective_bytes_per_elem();
    let idx_bytes_per_pos = (model.indexer_elems_per_pos as f64) * idx_bpe;

    let (kv_dev_fmt, kv_host_fmt, kv_q) = resolve_kv_mode_formats(cfg.kv_mode);
    let kv_device_bytes_per_pos = idx_bytes_per_pos
        + kv_dev_fmt.map_or(0.0, |f| kv_elems_per_pos * f.effective_bytes_per_elem());
    let kv_host_bytes_per_pos =
        kv_host_fmt.map_or(0.0, |f| kv_elems_per_pos * f.effective_bytes_per_elem());

    let kv_vram_gib = (batch as f64 * context_len as f64 * kv_device_bytes_per_pos) / GIB;
    let kv_host_pinned_gib = (batch as f64 * context_len as f64 * kv_host_bytes_per_pos) / GIB;

    // Runtime context, CUDA graph / Metal command buffers, and static activation arena.
    let arena_gib = (model.activation_arena_bytes as f64 * (batch as f64)) / GIB;
    let runtime_overhead_gib = if target.arch.is_cuda() {
        0.85 + 0.014 * (model.num_layers as f64) + arena_gib.max(0.05)
    } else if target.arch == TargetArch::Metal {
        0.35 + 0.005 * (model.num_layers as f64) + arena_gib.max(0.05)
    } else if target.arch == TargetArch::VulkanCoopMat {
        0.65 + 0.010 * (model.num_layers as f64) + arena_gib.max(0.05)
    } else {
        0.20 + arena_gib.max(0.05)
    };
    let mtp_vram_gib = if cfg.mtp && model.has_mtp {
        model.mtp_extra_vram_gib
    } else {
        0.0
    };

    let fixed_vram_gib = routed_vram_gib
        + dense_vram_gib
        + lm_vram_gib
        + state_vram_gib
        + runtime_overhead_gib
        + mtp_vram_gib;
    let est_vram_gib = fixed_vram_gib + kv_vram_gib;

    // Max context length supported within `vram_limit_gib` (also capped by model max position).
    let max_context_at_budget = if est_vram_gib > vram_limit_gib {
        0
    } else if kv_device_bytes_per_pos > 1e-9 {
        let avail_bytes = (vram_limit_gib - fixed_vram_gib).max(0.0) * GIB;
        #[expect(
            clippy::cast_sign_loss,
            reason = "avail_bytes and kv_device_bytes_per_pos are positive"
        )]
        let raw_ctx = (avail_bytes / (batch as f64 * kv_device_bytes_per_pos)) as usize;
        let capped = raw_ctx.min(model.max_position_embeddings);
        if capped >= 1024 {
            (capped / 1024) * 1024
        } else {
            capped
        }
    } else {
        model.max_position_embeddings
    };

    // 2. Host pinned RAM breakdown (GiB) — critical OOM guard for 31 GiB hosts.
    let offloaded_routed_gib = if is_dense_offload {
        offloaded_dense_gib
    } else {
        routed_layer_gib * (offload_layers as f64) * (1.0 - hot_frac)
    };
    let ple_pinned_gib = if model.has_ple && cfg.ple_mode == "pinned" {
        model.ple_table_gib
    } else {
        0.0
    };
    let base_host_pinned_gib = if target.unified_memory {
        0.0
    } else if offload_layers > 0 || kv_host_pinned_gib > 0.0 || ple_pinned_gib > 0.0 {
        1.25
    } else {
        0.50
    };
    let est_pinned_ram_gib = if target.unified_memory {
        est_vram_gib
    } else {
        base_host_pinned_gib + ple_pinned_gib + offloaded_routed_gib + kv_host_pinned_gib
    };

    let fits_vram = est_vram_gib <= vram_limit_gib;
    let fits_host_ram = target.unified_memory || est_pinned_ram_gib <= max_pinned_ram_gib;

    // 3. Analytical decode latency & throughput model (ms/step -> tok/s).
    let unique_experts =
        expected_unique_experts(model.num_experts, model.num_experts_per_tok, batch);
    let active_routed_per_layer_params = if model.num_experts > 0 {
        (model.routed_expert_params_per_layer as f64) * (unique_experts / model.num_experts as f64)
    } else {
        0.0
    };
    let routed_active_per_layer_gb = (active_routed_per_layer_params * routed_bpp) / DECIMAL_GB;

    let visit_ratio = (model.layer_visits as f64) / (model.num_layers.max(1) as f64);
    let gpu_routed_equiv_layers =
        (gpu_full_moe_layers + (offload_layers as f64) * zipf_hit) * visit_ratio;
    let gpu_routed_active_gb = routed_active_per_layer_gb * gpu_routed_equiv_layers;

    let dense_active_per_layer_gb = (dense_layer_params * dense_bpp) / DECIMAL_GB;
    let gpu_dense_active_gb = if is_dense_offload {
        ((model.active_dense_params_per_tok as f64 * dense_bpp) / DECIMAL_GB
            - (offload_layers as f64) * visit_ratio * dense_active_per_layer_gb)
            .max(0.0)
    } else {
        (model.active_dense_params_per_tok as f64 * dense_bpp) / DECIMAL_GB
    };
    let lm_active_gb = (model.lm_head_params as f64 * lm_bpp) / DECIMAL_GB;
    // Recurrent state is read + written once per step.
    let state_traffic_gb =
        (2.0 * batch as f64 * model.recurrent_state_elems_per_stream as f64 * gdn_bpe) / DECIMAL_GB;
    let attended_pos = model
        .effective_attn_window
        .map_or(context_len, |w| context_len.min(w)) as f64;
    let kv_read_gb =
        (batch as f64 * attended_pos * (kv_device_bytes_per_pos + kv_host_bytes_per_pos))
            / DECIMAL_GB;

    let gpu_active_gb =
        gpu_routed_active_gb + gpu_dense_active_gb + lm_active_gb + state_traffic_gb + kv_read_gb;

    let routed_share = if gpu_active_gb > 0.0 {
        gpu_routed_active_gb / gpu_active_gb
    } else {
        0.0
    };
    let eff_gpu_bw = (target.hbm_bw_gbs
        * gpu_bw_efficiency(target, &dense_desc, &experts_desc, routed_share))
    .max(1.0);
    let t_gpu_bw_ms = (gpu_active_gb / eff_gpu_bw) * 1000.0;

    // Per-layer kernel launch / sync / attention overhead (calibrated against RTX 5090 sm_120a
    // with PDL, RTX 4090 sm_89, and RTX 3090 sm_86 without PDL).
    let per_layer_fixed_ms = if target.pdl_overlap {
        0.0155
    } else {
        match target.arch {
            TargetArch::CudaSm89 | TargetArch::CudaSm80 => 0.0235,
            TargetArch::CudaSm86 => 0.0410,
            TargetArch::CudaSm75 => 0.0480,
            TargetArch::Metal => 0.0160,
            TargetArch::VulkanCoopMat => 0.0240,
            _ => 0.0280,
        }
    };
    // L2 cache thrash penalty when resident recurrent state + per-step scratch exceeds half of L2
    // (e.g. 33 MB GDN FP16 state on RTX 3090's 6 MB L2 vs fitting inside 72 MB on 4090 / 96 MB on 5090).
    let l2_spill_ms = if target.l2_bytes > 0 && !target.arch.is_cpu() {
        let resident_state_bytes =
            (batch as f64) * (model.recurrent_state_elems_per_stream as f64) * gdn_bpe;
        let l2_budget = 0.5 * (target.l2_bytes as f64);
        if resident_state_bytes > l2_budget && resident_state_bytes > 0.0 {
            let spill_frac = (resident_state_bytes - l2_budget) / resident_state_bytes;
            spill_frac * 0.45
        } else {
            0.0
        }
    } else {
        0.0
    };
    let ple_overhead_ms = if model.has_ple {
        if cfg.ple_mode == "mmap" { 0.09 } else { 0.05 }
    } else {
        0.0
    };
    let host_kv_overhead_ms = if kv_host_bytes_per_pos > 0.0 && !target.unified_memory {
        let host_kv_gb = (batch as f64 * attended_pos * kv_host_bytes_per_pos) / DECIMAL_GB;
        (host_kv_gb / (target.pcie_bw_gbs * 0.80).max(1.0)) * 1000.0
    } else {
        0.0
    };
    let t_gpu_ms = t_gpu_bw_ms
        + (model.layer_visits as f64) * per_layer_fixed_ms
        + l2_spill_ms
        + ple_overhead_ms
        + host_kv_overhead_ms;

    // Offloaded expert/layer latency across CPU-SIMD (DDR + L3 boost) and GPU-UVA (PCIe),
    // with shared-expert GPU stream overlap.
    let offload_unit_gb = if is_dense_offload {
        dense_active_per_layer_gb
    } else {
        routed_active_per_layer_gb * cold_miss_frac
    };
    let cpu_cold_gb = (cpu_layers as f64) * visit_ratio * offload_unit_gb;
    let uva_cold_gb = (uva_layers as f64) * visit_ratio * offload_unit_gb;

    let cpu_simd_eff = target.cpu_simd.gemv_bw_efficiency();
    let cpu_ws_bytes = cpu_cold_gb * DECIMAL_GB;
    let l3_hit = if cpu_ws_bytes > 0.0 && target.cpu_l3_bytes > 0 {
        ((target.cpu_l3_bytes as f64) / (cpu_ws_bytes * 2.5)).clamp(0.0, 0.40)
    } else {
        0.0
    };
    let l3_boost = 1.0 / (1.0 - l3_hit * 0.75);
    let host_ddr_bw = (target.cpu_ddr_bw_gbs * cpu_simd_eff * l3_boost).max(1.0);
    let eff_pcie_bw = (target.pcie_bw_gbs * 0.84).max(1.0);

    // Host-device activation handoff sync per CPU-offloaded layer (~20-25 us).
    let cpu_sync_ms = (cpu_layers as f64) * visit_ratio * 0.022;
    let host_cpu_ms = if cpu_layers > 0 {
        (cpu_cold_gb / host_ddr_bw) * 1000.0 + cpu_sync_ms
    } else {
        0.0
    };
    let t_uva_ms = if uva_layers > 0 {
        (uva_cold_gb / eff_pcie_bw) * 1000.0
    } else {
        0.0
    };

    // Dual-bus overlap: CPU-SIMD (DDR) and GPU-UVA (PCIe) execute on independent buses.
    let raw_offload_ms = if cpu_layers > 0 && uva_layers > 0 {
        host_cpu_ms.max(t_uva_ms)
    } else {
        host_cpu_ms + t_uva_ms
    };

    // Shared-expert overlap: while offloaded routed experts run on host/DMA, the GPU runs
    // the always-active dense shared expert concurrently on the main stream.
    let shared_overlap_ms = if model.has_shared_expert && offload_layers > 0 {
        let shared_gb_per_layer =
            (model.shared_expert_params_per_layer as f64 * dense_bpp) / DECIMAL_GB;
        let t_shared_per_layer = (shared_gb_per_layer / eff_gpu_bw) * 1000.0;
        let max_hide = (offload_layers as f64) * visit_ratio * t_shared_per_layer;
        max_hide.min(raw_offload_ms * 0.35)
    } else {
        0.0
    };
    let t_offload_ms = (raw_offload_ms - shared_overlap_ms).max(0.0);

    let step_ms = (t_gpu_ms + t_offload_ms).max(0.05);
    let mtp_speedup = if cfg.mtp && model.has_mtp {
        // Speculative draft+verify net throughput multiplier (~1.35x at B=1, tapering at higher B).
        1.0 + 0.35 / (batch as f64).sqrt()
    } else {
        1.0
    };
    let est_tok_s = ((batch as f64) * mtp_speedup) / (step_ms / 1000.0);

    // Dominant bottleneck & bandwidth utilization.
    let (bottleneck, est_bw_util_pct) = if target.unified_memory {
        let achieved = ((gpu_active_gb + cpu_cold_gb + uva_cold_gb) / (step_ms / 1000.0))
            / target.hbm_bw_gbs.max(1.0);
        (
            BottleneckKind::UnifiedMemory,
            (achieved * 100.0).clamp(0.0, 100.0),
        )
    } else if offload_layers == 0 {
        let achieved = (gpu_active_gb / (step_ms / 1000.0)) / target.hbm_bw_gbs.max(1.0);
        (BottleneckKind::GpuHbm, (achieved * 100.0).clamp(0.0, 100.0))
    } else if cpu_layers > 0
        && uva_layers > 0
        && t_offload_ms >= 0.40 * t_gpu_ms
        && (host_cpu_ms - t_uva_ms).abs() <= 0.25 * host_cpu_ms.max(t_uva_ms)
    {
        let combined_peak = (target.cpu_ddr_bw_gbs + target.pcie_bw_gbs).max(1.0);
        let achieved =
            ((cpu_cold_gb + uva_cold_gb) / (t_offload_ms.max(0.01) / 1000.0)) / combined_peak;
        (
            BottleneckKind::DualBusBalanced,
            (achieved * 100.0).clamp(0.0, 100.0),
        )
    } else if t_gpu_ms >= t_offload_ms * 1.35 {
        let achieved = (gpu_active_gb / (step_ms / 1000.0)) / target.hbm_bw_gbs.max(1.0);
        (BottleneckKind::GpuHbm, (achieved * 100.0).clamp(0.0, 100.0))
    } else if host_cpu_ms >= t_uva_ms {
        let achieved =
            (cpu_cold_gb / (host_cpu_ms.max(0.01) / 1000.0)) / target.cpu_ddr_bw_gbs.max(1.0);
        (BottleneckKind::CpuDdr, (achieved * 100.0).clamp(0.0, 100.0))
    } else {
        let achieved = (uva_cold_gb / (t_uva_ms.max(0.01) / 1000.0)) / target.pcie_bw_gbs.max(1.0);
        (
            BottleneckKind::PcieUva,
            (achieved * 100.0).clamp(0.0, 100.0),
        )
    };

    // Warnings.
    let mut warnings = Vec::new();
    if model.has_ple && cfg.ple_mode == "mmap" && target.host_ram_gib <= 40.0 {
        warnings.push(format!(
            "forced --ple mmap (host RAM {:.1} GiB <= 40 GiB OOM guard; pinned PLE would require {:.1} GiB)",
            target.host_ram_gib, model.ple_table_gib
        ));
    }
    if hot_frac > 0.0 {
        warnings.push(format!(
            "Zipf hot-expert pinning ({:.1}% VRAM experts -> {:.1}% est hit rate)",
            hot_frac * 100.0,
            zipf_hit * 100.0
        ));
    }
    if !fits_vram {
        warnings.push(format!(
            "exceeds VRAM limit ({est_vram_gib:.2} > {vram_limit_gib:.2} GiB)"
        ));
    }
    if !fits_host_ram {
        warnings.push(format!(
            "exceeds host pinned RAM guard ({est_pinned_ram_gib:.2} > {max_pinned_ram_gib:.2} GiB)"
        ));
    }

    // Build ready-to-run siphon bench & serve flags.
    let offload_mode_str = if cpu_layers > 0 && uva_layers > 0 {
        "dual-bus"
    } else if cpu_layers > 0 {
        "cpu-simd"
    } else {
        "gpu-uva"
    };

    let mut bench_flags = vec![
        "--weights".to_owned(),
        cfg.weights_format.to_owned(),
        "--lm-head".to_owned(),
        cfg.lm_head_format.to_owned(),
        "--kv".to_owned(),
        cfg.kv_mode.to_owned(),
    ];
    if model.num_linear_attn_layers > 0 {
        bench_flags.push("--gdn-state".to_owned());
        bench_flags.push(cfg.gdn_state.to_owned());
    }
    if model.has_indexer {
        bench_flags.push("--indexer".to_owned());
        bench_flags.push(cfg.indexer.to_owned());
    }
    if model.has_ple {
        bench_flags.push("--ple".to_owned());
        bench_flags.push(cfg.ple_mode.to_owned());
    }
    bench_flags.push("--capacity".to_owned());
    bench_flags.push(context_len.to_string());
    bench_flags.push("--batch".to_owned());
    bench_flags.push(batch.to_string());
    if offload_layers > 0 {
        bench_flags.push(if is_dense_offload {
            "--offload-layers".to_owned()
        } else {
            "--offload-experts".to_owned()
        });
        bench_flags.push(offload_layers.to_string());
        bench_flags.push(if is_dense_offload {
            "--offload-mode".to_owned()
        } else {
            "--offload-experts-mode".to_owned()
        });
        bench_flags.push(offload_mode_str.to_owned());
        if cpu_layers > 0 && uva_layers > 0 {
            bench_flags.push("--offload-cpu-layers".to_owned());
            bench_flags.push(cpu_layers.to_string());
            bench_flags.push("--offload-uva-layers".to_owned());
            bench_flags.push(uva_layers.to_string());
        }
        if hot_frac > 0.0 {
            bench_flags.push("--hot-expert-fraction".to_owned());
            bench_flags.push(format!("{hot_frac:.3}"));
        }
    }
    if model.has_mtp {
        bench_flags.push(if cfg.mtp {
            "--mtp".to_owned()
        } else {
            "--no-mtp".to_owned()
        });
    }

    let serve_ctx = max_context_at_budget.max(context_len);
    let mut serve_flags = vec![
        "--weights".to_owned(),
        cfg.weights_format.to_owned(),
        "--lm-head".to_owned(),
        cfg.lm_head_format.to_owned(),
        "--kv".to_owned(),
        cfg.kv_mode.to_owned(),
    ];
    if model.num_linear_attn_layers > 0 {
        serve_flags.push("--gdn-state".to_owned());
        serve_flags.push(cfg.gdn_state.to_owned());
    }
    if model.has_indexer {
        serve_flags.push("--indexer".to_owned());
        serve_flags.push(cfg.indexer.to_owned());
    }
    if model.has_ple {
        serve_flags.push("--ple".to_owned());
        serve_flags.push(cfg.ple_mode.to_owned());
    }
    serve_flags.push("--context".to_owned());
    serve_flags.push(serve_ctx.to_string());
    serve_flags.push("--streams".to_owned());
    serve_flags.push(batch.to_string());
    if offload_layers > 0 {
        serve_flags.push(if is_dense_offload {
            "--offload-layers".to_owned()
        } else {
            "--offload-experts".to_owned()
        });
        serve_flags.push(offload_layers.to_string());
        serve_flags.push(if is_dense_offload {
            "--offload-mode".to_owned()
        } else {
            "--offload-experts-mode".to_owned()
        });
        serve_flags.push(offload_mode_str.to_owned());
        if cpu_layers > 0 && uva_layers > 0 {
            serve_flags.push("--offload-cpu-layers".to_owned());
            serve_flags.push(cpu_layers.to_string());
            serve_flags.push("--offload-uva-layers".to_owned());
            serve_flags.push(uva_layers.to_string());
        }
        if hot_frac > 0.0 {
            serve_flags.push("--hot-expert-fraction".to_owned());
            serve_flags.push(format!("{hot_frac:.3}"));
        }
    }

    let est_prefill_tok_s = estimate_prefill_tok_s(
        target,
        model,
        &dense_desc,
        &experts_desc,
        offload_layers,
        is_dense_offload,
    );
    let est_quality_score =
        estimate_quality_score(model, &dense_desc, &experts_desc, &lm_head_desc, kv_q);

    let plan = SolvedOffloadPlan {
        weights_format: cfg.weights_format.to_owned(),
        experts_format: if model.num_moe_layers > 0 {
            Some(eff_experts_format.to_owned())
        } else {
            None
        },
        lm_head_format: cfg.lm_head_format.to_owned(),
        kv_mode: cfg.kv_mode.to_owned(),
        gdn_state: cfg.gdn_state.to_owned(),
        indexer: cfg.indexer.to_owned(),
        ple_mode: cfg.ple_mode.to_owned(),
        mtp: cfg.mtp && model.has_mtp,
        offload_layers,
        cpu_simd_layers: cpu_layers,
        gpu_uva_layers: uva_layers,
        hot_expert_vram_fraction: hot_frac,
        zipf_hit_rate: round3(zipf_hit),
        est_vram_gib: round2(est_vram_gib),
        est_pinned_ram_gib: round2(est_pinned_ram_gib),
        est_tok_s: round1(est_tok_s),
        est_prefill_tok_s: round1(est_prefill_tok_s),
        est_quality_score: round1(est_quality_score),
        est_bw_util_pct: round1(est_bw_util_pct),
        max_context_at_budget,
        bottleneck,
        pareto_optimal: false,
        siphon_bench_flags: bench_flags,
        siphon_serve_flags: serve_flags,
        warnings,
    };

    (plan, fits_vram, fits_host_ram)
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

/// Runs the analytical VRAM-budget & hybrid offload solver over the full quantization,
/// layer-offload, dual-bus, and Zipf hot-pinning search space.
#[expect(
    clippy::too_many_lines,
    reason = "structured Cartesian search with analytical pruning, dual-bus balancing, and Pareto ranking"
)]
pub fn solve_offload(req: &SolveRequest) -> anyhow::Result<SolveResult> {
    ensure!(req.batch > 0, "solve batch must be >= 1");
    ensure!(req.context_len > 0, "solve context_len must be >= 1");
    ensure!(
        req.safety_margin_gib.is_finite() && req.safety_margin_gib >= 0.0,
        "safety_margin_gib must be finite and >= 0"
    );

    let target = if let Some(vram) = req.vram_budget_gib {
        req.target.clone().with_vram_gib(vram)
    } else {
        req.target.clone()
    };
    target.validate()?;

    let model = &req.model_stats;
    let effective_vram_limit_gib = (target.usable_vram_gib - req.safety_margin_gib).max(0.0);
    let max_pinned_ram_gib = 0.70 * target.host_ram_gib;

    let default_weights_formats: &[&str] = if target.arch == TargetArch::Metal {
        &["q4-g64", "nvfp4", "fp8", "bf16"]
    } else {
        &["nvfp4", "nvfp4-all", "int8", "fp8", "bf16"]
    };
    let weights_formats: Vec<&str> = if let Some(ref pinned) = req.weights_format {
        let p = pinned.as_str();
        ensure!(
            matches!(
                p,
                "nvfp4" | "nvfp4-all" | "int8" | "fp8" | "bf16" | "q4-g64"
            ),
            "unsupported weights_format {pinned:?}; expected one of nvfp4, nvfp4-all, int8, fp8, bf16, q4-g64"
        );
        vec![p]
    } else {
        default_weights_formats.to_vec()
    };

    let expert_formats: Vec<Option<&str>> = if model.num_moe_layers == 0 {
        vec![None]
    } else if let Some(ref pinned) = req.experts_format {
        let p = pinned.as_str();
        ensure!(
            matches!(p, "nvfp4" | "hint4xl" | "int8" | "fp8" | "bf16" | "q4-g64"),
            "unsupported experts_format {pinned:?}; expected one of nvfp4, hint4xl, int8, fp8, bf16, q4-g64"
        );
        vec![Some(p)]
    } else if target.arch == TargetArch::Metal {
        vec![Some("q4-g64"), Some("nvfp4"), Some("fp8"), Some("bf16")]
    } else {
        vec![Some("nvfp4"), Some("hint4xl"), Some("fp8"), Some("bf16")]
    };

    let default_lm_head_formats: &[&str] = if target.arch == TargetArch::Metal {
        &["nvfp4", "fp8", "bf16"]
    } else {
        &["nvfp4", "int8", "fp8", "bf16"]
    };
    let lm_head_formats: Vec<&str> = if let Some(ref pinned) = req.lm_head_format {
        let p = pinned.as_str();
        ensure!(
            matches!(p, "nvfp4" | "int8" | "fp8" | "bf16"),
            "unsupported lm_head_format {pinned:?}; expected one of nvfp4, int8, fp8, bf16"
        );
        vec![p]
    } else {
        default_lm_head_formats.to_vec()
    };
    let kv_modes: &[&str] = if target.unified_memory {
        &["fp8", "bf16"]
    } else {
        &["fp8", "fp8-host", "nvfp4-host", "bf16"]
    };
    let gdn_states: &[&str] = if model.num_linear_attn_layers > 0 {
        &["fp8", "fp16"]
    } else {
        &["fp16"]
    };
    let indexer_modes: &[&str] = if model.has_indexer {
        &["fp8", "bf16"]
    } else {
        &["bf16"]
    };
    // Explicit host-RAM OOM guard: force `--ple mmap` whenever host_ram_gib <= 40.0.
    let ple_modes: &[&str] = if !model.has_ple {
        &["auto"]
    } else if target.host_ram_gib <= 40.0 {
        &["mmap"]
    } else {
        &["pinned", "mmap"]
    };
    let mtp_opts: &[bool] = if model.has_mtp && req.allow_mtp {
        &[false, true]
    } else {
        &[false]
    };

    let hot_fractions: &[f64] = if target.unified_memory || model.num_moe_layers == 0 {
        &[0.0]
    } else {
        &[0.0, 0.125, 0.25, 0.50]
    };

    let has_cpu_simd = target.cpu_simd != CpuSimdKind::Scalar && target.cpu_ddr_bw_gbs > 0.0;
    let cpu_eff_ratio = {
        let cpu = target.cpu_ddr_bw_gbs * target.cpu_simd.gemv_bw_efficiency() * 1.12;
        let pcie = target.pcie_bw_gbs * 0.84;
        if cpu + pcie > 0.0 {
            cpu / (cpu + pcie)
        } else {
            0.5
        }
    };

    let mut evaluated_count = 0usize;
    let mut feasible: Vec<SolvedOffloadPlan> = Vec::new();

    for &wf in &weights_formats {
        let (dense_bpp, _) = SolverFormatDescriptor::resolve_or_default(wf).dense_and_embed_bpp();
        let dense_layer_gib =
            ((model.dense_params as f64 / model.num_layers.max(1) as f64) * dense_bpp) / GIB;
        let is_dense_model = model.num_moe_layers == 0;

        for &ef in &expert_formats {
            let eff_ef = ef.unwrap_or(wf);
            let routed_bpp = SolverFormatDescriptor::resolve_or_default(eff_ef).effective_bpp();
            // Skip inverted mixed-precision pairs where routed experts are higher precision than dense trunk,
            // unless the user explicitly pinned both axes.
            let both_pinned = req.weights_format.is_some() && req.experts_format.is_some();
            if !is_dense_model && !both_pinned && routed_bpp > dense_bpp + 0.05 {
                continue;
            }
            let routed_layer_gib = (model.routed_expert_params_per_layer as f64 * routed_bpp) / GIB;
            let offload_layer_gib = if is_dense_model {
                dense_layer_gib
            } else {
                routed_layer_gib
            };
            let offload_max_layers = if is_dense_model {
                model.num_layers
            } else {
                model.num_moe_layers
            };

            for &lhf in &lm_head_formats {
                for &kvm in kv_modes {
                    for &gdns in gdn_states {
                        for &idxm in indexer_modes {
                            for &plem in ple_modes {
                                for &mtp in mtp_opts {
                                    // Probe offload=0 first to compute exact VRAM excess analytically.
                                    let base_cfg = CandidateConfig {
                                        weights_format: wf,
                                        experts_format: ef,
                                        lm_head_format: lhf,
                                        kv_mode: kvm,
                                        gdn_state: gdns,
                                        indexer: idxm,
                                        ple_mode: plem,
                                        mtp,
                                        cpu_simd_layers: 0,
                                        gpu_uva_layers: 0,
                                        hot_expert_vram_fraction: 0.0,
                                    };
                                    evaluated_count += 1;
                                    let (base_plan, base_fits_vram, base_fits_host) =
                                        evaluate_candidate(
                                            &target,
                                            model,
                                            req.batch,
                                            req.context_len,
                                            effective_vram_limit_gib,
                                            max_pinned_ram_gib,
                                            base_cfg,
                                        );
                                    if base_fits_vram && base_fits_host {
                                        feasible.push(base_plan.clone());
                                    }

                                    // Unified-memory targets do not offload layers across PCIe/DDR.
                                    // Dense models only probe partial dense-layer offload when VRAM overflows.
                                    if target.unified_memory || offload_layer_gib <= 1e-9 {
                                        continue;
                                    }

                                    let excess_gib = (base_plan.est_vram_gib
                                        - effective_vram_limit_gib)
                                        .max(0.0);
                                    if is_dense_model && excess_gib <= 0.0 {
                                        continue;
                                    }

                                    for &hot in hot_fractions {
                                        let saved_per_layer = offload_layer_gib * (1.0 - hot);
                                        if saved_per_layer <= 1e-9 {
                                            continue;
                                        }
                                        #[expect(
                                            clippy::cast_sign_loss,
                                            reason = "excess_gib and saved_per_layer are non-negative"
                                        )]
                                        let min_off = if excess_gib > 0.0 {
                                            (excess_gib / saved_per_layer).ceil() as usize
                                        } else {
                                            // Also probe small offload (e.g. +2/+4 layers) to unlock larger KV context on Pareto frontier.
                                            if hot > 0.0 {
                                                continue;
                                            }
                                            2
                                        };
                                        if min_off == 0 || min_off > offload_max_layers {
                                            continue;
                                        }

                                        let mut off_counts = Vec::with_capacity(3);
                                        off_counts.push(min_off);
                                        if min_off + 2 <= offload_max_layers {
                                            off_counts.push(min_off + 2);
                                        }
                                        if excess_gib > 0.0 && min_off + 4 <= offload_max_layers {
                                            off_counts.push(min_off + 4);
                                        }

                                        for off in off_counts {
                                            let mut splits: Vec<(usize, usize)> =
                                                Vec::with_capacity(5);
                                            if has_cpu_simd {
                                                splits.push((off, 0));
                                            }
                                            splits.push((0, off));

                                            if req.allow_dual_bus && has_cpu_simd && off >= 2 {
                                                #[expect(
                                                    clippy::cast_sign_loss,
                                                    reason = "cpu_eff_ratio is in [0, 1] and off >= 2"
                                                )]
                                                let ideal_cpu = ((off as f64) * cpu_eff_ratio)
                                                    .round()
                                                    .clamp(1.0, (off - 1) as f64)
                                                    as usize;
                                                for delta in [-1isize, 0, 1] {
                                                    let c = ideal_cpu.saturating_add_signed(delta);
                                                    if c >= 1 && c < off {
                                                        let pair = (c, off - c);
                                                        if !splits.contains(&pair) {
                                                            splits.push(pair);
                                                        }
                                                    }
                                                }
                                            }

                                            for (cpu_l, uva_l) in splits {
                                                let cand_cfg = CandidateConfig {
                                                    weights_format: wf,
                                                    experts_format: ef,
                                                    lm_head_format: lhf,
                                                    kv_mode: kvm,
                                                    gdn_state: gdns,
                                                    indexer: idxm,
                                                    ple_mode: plem,
                                                    mtp,
                                                    cpu_simd_layers: cpu_l,
                                                    gpu_uva_layers: uva_l,
                                                    hot_expert_vram_fraction: hot,
                                                };
                                                evaluated_count += 1;
                                                let (plan, v_ok, r_ok) = evaluate_candidate(
                                                    &target,
                                                    model,
                                                    req.batch,
                                                    req.context_len,
                                                    effective_vram_limit_gib,
                                                    max_pinned_ram_gib,
                                                    cand_cfg,
                                                );
                                                if v_ok && r_ok {
                                                    feasible.push(plan);
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // Sort best-first: highest est_tok_s, then lowest est_vram_gib, then highest max_context.
    feasible.sort_by(|a, b| {
        b.est_tok_s
            .total_cmp(&a.est_tok_s)
            .then_with(|| a.est_vram_gib.total_cmp(&b.est_vram_gib))
            .then_with(|| b.max_context_at_budget.cmp(&a.max_context_at_budget))
            .then_with(|| a.offload_layers.cmp(&b.offload_layers))
    });

    // Compute exact 3-objective Pareto frontier:
    // maximize (est_tok_s, max_context_at_budget), minimize (est_vram_gib).
    let pareto_flags = compute_pareto_flags(&feasible);
    for (plan, &is_pareto) in feasible.iter_mut().zip(&pareto_flags) {
        plan.pareto_optimal = is_pareto;
    }

    let feasible_count = feasible.len();
    let pareto_frontier: Vec<SolvedOffloadPlan> = feasible
        .iter()
        .filter(|p| p.pareto_optimal)
        .cloned()
        .collect();

    Ok(SolveResult {
        target,
        model: req.model_stats.clone(),
        batch: req.batch,
        context_len: req.context_len,
        effective_vram_limit_gib: round2(effective_vram_limit_gib),
        max_pinned_ram_gib: round2(max_pinned_ram_gib),
        evaluated_count,
        feasible_count,
        candidates: feasible,
        pareto_frontier,
    })
}

fn compute_pareto_flags(plans: &[SolvedOffloadPlan]) -> Vec<bool> {
    let n = plans.len();
    let mut is_pareto = vec![true; n];

    // Pre-deduplicate identical objective triples so ties don't drop each other, while any
    // strictly dominating point eliminates dominated ones.
    for i in 0..n {
        if !is_pareto[i] {
            continue;
        }
        let a = &plans[i];
        for j in (i + 1)..n {
            if !is_pareto[j] {
                continue;
            }
            let b = &plans[j];
            if dominates(a, b) {
                is_pareto[j] = false;
            } else if dominates(b, a) {
                is_pareto[i] = false;
                break;
            }
        }
    }
    is_pareto
}

fn dominates(a: &SolvedOffloadPlan, b: &SolvedOffloadPlan) -> bool {
    let ge_all = a.est_tok_s >= b.est_tok_s
        && a.max_context_at_budget >= b.max_context_at_budget
        && a.est_quality_score >= b.est_quality_score
        && a.est_vram_gib <= b.est_vram_gib;
    let gt_one = a.est_tok_s > b.est_tok_s
        || a.max_context_at_budget > b.max_context_at_budget
        || a.est_quality_score > b.est_quality_score
        || a.est_vram_gib < b.est_vram_gib;
    ge_all && gt_one
}

/// Returns a built-in [`ModelConfig`] for well-known model presets so users can invoke
/// `laminar solve qwen4-35b-a3b` without needing a local `config.json`.
#[must_use]
#[expect(
    clippy::too_many_lines,
    reason = "built-in ModelConfig presets for qwen4-35b-a3b, llama3-8b, qwen3-30b-a3b, qwen3-4b, inkling2-mini"
)]
pub fn model_config_preset(name: &str) -> Option<ModelConfig> {
    match name.trim().to_ascii_lowercase().as_str() {
        "qwen4-35b-a3b" | "qwen4" => {
            let mut layer_types = Vec::with_capacity(40);
            for i in 0..40 {
                if (i + 1) % 4 == 0 {
                    layer_types.push(Qwen4LayerType::FullAttention);
                } else {
                    layer_types.push(Qwen4LayerType::LinearAttention);
                }
            }
            Some(ModelConfig::Qwen4Moe(Box::new(Qwen4Config {
                hidden_size: 2048,
                num_hidden_layers: 40,
                vocab_size: 248_320,
                eos_token_id: TokenIdOrList::Single(248_044),
                bos_token_id: Some(248_044),
                layer_types,
                hc_count: 4,
                hc_lowrank: 256,
                rms_norm_eps: 1e-6,
                max_position_embeddings: 1_048_576,
                num_attention_heads: 16,
                num_key_value_heads: 2,
                head_dim: 256,
                indexer_n_heads: 4,
                indexer_kv_heads: 1,
                indexer_head_dim: 128,
                indexer_compress_ratio: 4,
                indexer_budget: 2048,
                partial_rotary_factor: 0.25,
                rope_parameters: Qwen4RopeParameters::default(),
                linear_conv_kernel_dim: 4,
                linear_num_key_heads: 16,
                linear_key_head_dim: 128,
                linear_num_value_heads: 32,
                linear_value_head_dim: 128,
                output_gate_type: Some("sigmoid".to_owned()),
                num_experts: 256,
                num_experts_per_tok: 8,
                moe_intermediate_size: 512,
                shared_expert_intermediate_size: 512,
                norm_topk_prob: true,
                ple_layer_ids: vec![2],
                ple_embed_dim: Some(2048),
                ple_conv_kernel_size: 4,
                ngram_size: 3,
                heads_per_ngram: 8,
                ngram_vocab_size_base: 10_000_000,
                split_ngram_parts: 128,
                make_ngram_vocab_size_divisible_by: 512,
                seed: 1234,
                mtp_num_hidden_layers: 1,
            })))
        }
        "qwen27b" | "qwen3.5-27b" | "qwen3.8-27b" | "qwen-27b" => {
            let mut layer_types = Vec::with_capacity(64);
            for i in 0..64 {
                if (i + 1) % 4 == 0 {
                    layer_types.push(Qwen4LayerType::FullAttention);
                } else {
                    layer_types.push(Qwen4LayerType::LinearAttention);
                }
            }
            Some(ModelConfig::Qwen4Moe(Box::new(Qwen4Config {
                hidden_size: 5120,
                num_hidden_layers: 64,
                vocab_size: 248_320,
                eos_token_id: TokenIdOrList::Single(248_044),
                bos_token_id: Some(248_044),
                layer_types,
                hc_count: 0,
                hc_lowrank: 0,
                rms_norm_eps: 1e-6,
                max_position_embeddings: 262_144,
                num_attention_heads: 24,
                num_key_value_heads: 4,
                head_dim: 256,
                indexer_n_heads: 0,
                indexer_kv_heads: 0,
                indexer_head_dim: 0,
                indexer_compress_ratio: 1,
                indexer_budget: 0,
                partial_rotary_factor: 0.25,
                rope_parameters: Qwen4RopeParameters::default(),
                linear_conv_kernel_dim: 4,
                linear_num_key_heads: 16,
                linear_key_head_dim: 128,
                linear_num_value_heads: 48,
                linear_value_head_dim: 128,
                output_gate_type: Some("sigmoid".to_owned()),
                num_experts: 0,
                num_experts_per_tok: 0,
                moe_intermediate_size: 0,
                shared_expert_intermediate_size: 17_408,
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
            })))
        }
        "deepseek-v3" | "deepseek-r1" | "deepseekv3" | "dsv3" => Some(ModelConfig::Transformer(
            ModelArch::DeepSeek,
            Box::new(TransformerConfig {
                model_type: "deepseek_v3".to_owned(),
                hidden_size: 7168,
                num_hidden_layers: 61,
                vocab_size: 129_280,
                num_attention_heads: 128,
                num_key_value_heads: Some(128),
                head_dim: Some(128),
                intermediate_size: Some(18_432),
                moe_intermediate_size: Some(2048),
                num_experts: Some(256),
                num_experts_per_tok: Some(8),
                max_position_embeddings: 163_840,
                rms_norm_eps: 1e-6,
                rope_theta: 10_000.0,
                tie_word_embeddings: false,
            }),
        )),
        "gemma3-27b" | "gemma-3-27b" | "gemma3" => Some(ModelConfig::Transformer(
            ModelArch::Gemma,
            Box::new(TransformerConfig {
                model_type: "gemma3_text".to_owned(),
                hidden_size: 5376,
                num_hidden_layers: 62,
                vocab_size: 262_144,
                num_attention_heads: 32,
                num_key_value_heads: Some(16),
                head_dim: Some(128),
                intermediate_size: Some(21_504),
                moe_intermediate_size: None,
                num_experts: None,
                num_experts_per_tok: None,
                max_position_embeddings: 131_072,
                rms_norm_eps: 1e-6,
                rope_theta: 1_000_000.0,
                tie_word_embeddings: true,
            }),
        )),
        "llama3-8b" | "llama-3-8b" => Some(ModelConfig::Transformer(
            ModelArch::Llama,
            Box::new(TransformerConfig {
                model_type: "llama".to_owned(),
                hidden_size: 4096,
                num_hidden_layers: 32,
                vocab_size: 128_256,
                num_attention_heads: 32,
                num_key_value_heads: Some(8),
                head_dim: Some(128),
                intermediate_size: Some(14_336),
                moe_intermediate_size: None,
                num_experts: None,
                num_experts_per_tok: None,
                max_position_embeddings: 131_072,
                rms_norm_eps: 1e-5,
                rope_theta: 500_000.0,
                tie_word_embeddings: false,
            }),
        )),
        "qwen3-30b-a3b" => Some(ModelConfig::Transformer(
            ModelArch::Qwen3Moe,
            Box::new(TransformerConfig {
                model_type: "qwen3_moe".to_owned(),
                hidden_size: 2048,
                num_hidden_layers: 48,
                vocab_size: 151_936,
                num_attention_heads: 32,
                num_key_value_heads: Some(4),
                head_dim: Some(128),
                intermediate_size: Some(6144),
                moe_intermediate_size: Some(768),
                num_experts: Some(128),
                num_experts_per_tok: Some(8),
                max_position_embeddings: 40_960,
                rms_norm_eps: 1e-6,
                rope_theta: 1_000_000.0,
                tie_word_embeddings: false,
            }),
        )),
        "qwen3-4b" => Some(ModelConfig::Transformer(
            ModelArch::Qwen3,
            Box::new(TransformerConfig {
                model_type: "qwen3".to_owned(),
                hidden_size: 2560,
                num_hidden_layers: 36,
                vocab_size: 151_936,
                num_attention_heads: 32,
                num_key_value_heads: Some(8),
                head_dim: Some(128),
                intermediate_size: Some(9728),
                moe_intermediate_size: None,
                num_experts: None,
                num_experts_per_tok: None,
                max_position_embeddings: 40_960,
                rms_norm_eps: 1e-6,
                rope_theta: 1_000_000.0,
                tie_word_embeddings: true,
            }),
        )),
        "inkling2-mini" | "inkling2" => Some(ModelConfig::Inkling2(Box::new(TextConfig {
            hidden_size: 2304,
            num_hidden_layers: 24,
            vocab_size: 201_024,
            unpadded_vocab_size: 200_058,
            num_attention_heads: 24,
            num_key_value_heads: 8,
            head_dim: 128,
            d_rel: 16,
            rel_extent: 1024,
            log_scaling_n_floor: 8192,
            log_scaling_alpha: 0.1,
            qk_l2_clip_threshold: 22.627_417,
            rel_l2_clip_threshold: 8.0,
            sconv_kernel_size: 4,
            n_layers_per_attn_res_block: 6,
            mlp_gate_softcap: 4.0,
            mlp_up_softcap: 25.0,
            route_scale: 8.0,
            rms_norm_eps: 1e-6,
            n_routed_experts: 128,
            num_experts_per_tok: 8,
            intermediate_size: 1152,
            sliding_window_size: 1024,
            local_layer_ids: (0..24).filter(|l| l % 6 != 5).collect(),
            final_logit_softcapping: 30.0,
            loop_config: crate::LoopConfig {
                core_start: 6,
                core_end: 18,
                num_passes: 3,
                gate_rank: 64,
            },
            model_max_length: 1_048_576,
        }))),
        _ => None,
    }
}

/// Formats a compact human-readable table summarizing a [`SolveResult`].
#[must_use]
#[expect(
    clippy::too_many_lines,
    reason = "renders hardware header, model summary, ranked candidate table, and CLI recommendations"
)]
pub fn format_solve_table(res: &SolveResult, top_n: usize) -> String {
    use std::fmt::Write as _;

    let mut out = String::new();
    let _ = writeln!(
        out,
        "Target: {} ({}) | VRAM {:.1} GiB (usable {:.1}, limit {:.2} GiB) | HBM {:.1} GB/s | PCIe {:.1} GB/s | RAM {:.1} GiB (DDR {:.1} GB/s, {})",
        res.target.id,
        res.target.arch,
        res.target.vram_gib,
        res.target.usable_vram_gib,
        res.effective_vram_limit_gib,
        res.target.hbm_bw_gbs,
        res.target.pcie_bw_gbs,
        res.target.host_ram_gib,
        res.target.cpu_ddr_bw_gbs,
        res.target.cpu_simd,
    );
    let _ = writeln!(
        out,
        "Model : {} ({}) | {}L ({} MoE E={}x{}, {} full-attn, {} linear-attn) | {:.2}B params | batch={} ctx={}",
        res.model.model_name,
        res.model.arch_label,
        res.model.num_layers,
        res.model.num_moe_layers,
        res.model.num_experts,
        res.model.num_experts_per_tok,
        res.model.num_full_attn_layers,
        res.model.num_linear_attn_layers,
        res.model.total_params() as f64 / DECIMAL_GB,
        res.batch,
        res.context_len,
    );
    let _ = writeln!(
        out,
        "Search: evaluated {} configs -> {} feasible, {} Pareto-optimal (pinned RAM limit {:.1} GiB)",
        res.evaluated_count,
        res.feasible_count,
        res.pareto_frontier.len(),
        res.max_pinned_ram_gib,
    );

    if res.candidates.is_empty() {
        let _ = writeln!(
            out,
            "\nNo feasible configuration fits within {:.2} GiB VRAM and {:.1} GiB pinned host RAM.",
            res.effective_vram_limit_gib, res.max_pinned_ram_gib
        );
        return out;
    }

    let _ = writeln!(out);
    let _ = writeln!(
        out,
        "{:>3} {:<8} {:<9} {:<6} {:<10} {:<6} {:<14} {:>5} {:>7} {:>7} {:>7} {:>8} {:>5} {:>5} {:>8} {:<17} P",
        "#",
        "experts",
        "dense",
        "lm_hd",
        "kv",
        "ple",
        "offload",
        "hot%",
        "vramG",
        "pinG",
        "tok/s",
        "pref4k",
        "qual",
        "bw%",
        "max_ctx",
        "bottleneck",
    );
    let _ = writeln!(out, "{}", "-".repeat(144));

    let shown = res.candidates.iter().take(top_n.max(1));
    for (i, p) in shown.enumerate() {
        let off_desc = if p.offload_layers == 0 {
            "0 (gpu)".to_owned()
        } else if p.cpu_simd_layers > 0 && p.gpu_uva_layers > 0 {
            format!(
                "{}({}c+{}u)",
                p.offload_layers, p.cpu_simd_layers, p.gpu_uva_layers
            )
        } else if p.cpu_simd_layers > 0 {
            format!("{} (cpu)", p.offload_layers)
        } else {
            format!("{} (uva)", p.offload_layers)
        };
        let ctx_k = if p.max_context_at_budget >= 1024 {
            format!("{}k", p.max_context_at_budget / 1024)
        } else {
            p.max_context_at_budget.to_string()
        };
        let pref_str = if p.est_prefill_tok_s >= 1000.0 {
            format!("{:.1}k", p.est_prefill_tok_s / 1000.0)
        } else {
            format!("{:.0}", p.est_prefill_tok_s)
        };
        let exp_str = p.experts_format.as_deref().unwrap_or("-");
        let _ = writeln!(
            out,
            "{:>3} {:<8} {:<9} {:<6} {:<10} {:<6} {:<14} {:>4.0}% {:>7.2} {:>7.2} {:>7.1} {:>8} {:>5.1} {:>4.0}% {:>8} {:<17} {}",
            i + 1,
            exp_str,
            p.weights_format,
            p.lm_head_format,
            p.kv_mode,
            p.ple_mode,
            off_desc,
            p.hot_expert_vram_fraction * 100.0,
            p.est_vram_gib,
            p.est_pinned_ram_gib,
            p.est_tok_s,
            pref_str,
            p.est_quality_score,
            p.est_bw_util_pct,
            ctx_k,
            p.bottleneck.label(),
            if p.pareto_optimal { "*" } else { "" },
        );
    }

    if let Some(best) = res.candidates.first() {
        let _ = writeln!(out);
        let _ = writeln!(
            out,
            "Best siphon bench flags: {}",
            best.siphon_bench_flags.join(" ")
        );
        let _ = writeln!(
            out,
            "Best siphon serve flags: {}",
            best.siphon_serve_flags.join(" ")
        );
        for w in &best.warnings {
            let _ = writeln!(out, "  note: {w}");
        }
    }
    let _ = KIB; // keep unit constant referenced for future extensions
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::{GraphBuildOptions, build_model_graph};

    #[test]
    fn rtx5090_32gb_qwen4_matches_live_ground_truth() {
        let cfg = model_config_preset("qwen4-35b-a3b").expect("qwen4 preset");
        let model = ModelMemoryProfile::from_config(&cfg);
        let target = TargetSpec::from_preset("rtx5090").expect("rtx5090");

        let (nvfp4_plan, v_ok, r_ok) = evaluate_candidate(
            &target,
            &model,
            1,
            4096,
            target.usable_vram_gib - DEFAULT_SAFETY_MARGIN_GIB,
            0.70 * target.host_ram_gib,
            CandidateConfig {
                weights_format: "nvfp4",
                experts_format: Some("nvfp4"),
                lm_head_format: "nvfp4",
                kv_mode: "fp8",
                gdn_state: "fp16",
                indexer: "bf16",
                ple_mode: "pinned",
                mtp: false,
                cpu_simd_layers: 0,
                gpu_uva_layers: 0,
                hot_expert_vram_fraction: 0.0,
            },
        );
        assert!(v_ok && r_ok, "32 GB RTX 5090 nvfp4 must fit");
        assert!(
            (19.5..=22.5).contains(&nvfp4_plan.est_vram_gib),
            "expected est_vram ~20-22 GiB, got {}",
            nvfp4_plan.est_vram_gib
        );
        assert!(
            (480.0..=570.0).contains(&nvfp4_plan.est_tok_s),
            "expected est_tok_s ~500-550 tok/s, got {}",
            nvfp4_plan.est_tok_s
        );
        assert_eq!(nvfp4_plan.bottleneck, BottleneckKind::GpuHbm);

        let req = SolveRequest::new(target, model);
        let res = solve_offload(&req).expect("solve rtx5090");
        assert!(res.feasible_count > 0, "expected feasible 5090 candidates");
        assert_ne!(
            res.pareto_frontier.len(),
            0,
            "expected non-empty Pareto frontier"
        );
        assert_eq!(res.candidates[0].offload_layers, 0);
        assert!(
            res.candidates[0].est_tok_s >= 500.0 && res.candidates[0].est_tok_s <= 600.0,
            "top 5090 plan tok/s={}",
            res.candidates[0].est_tok_s
        );
    }

    #[test]
    fn rtx4090_24gb_31gib_ram_enforces_ple_mmap_oom_guard() {
        let cfg = model_config_preset("qwen4-35b-a3b").expect("qwen4 preset");
        let model = ModelMemoryProfile::from_config(&cfg);
        let target = TargetSpec::from_preset("rtx4090").expect("rtx4090");
        assert!((target.host_ram_gib - 31.0).abs() < 1e-6);

        let mut req = SolveRequest::new(target.clone(), model.clone());
        req.allow_dual_bus = true;
        let res = solve_offload(&req).expect("solve rtx4090");
        assert!(res.feasible_count > 0, "expected feasible 4090 candidates");

        for cand in &res.candidates {
            assert_eq!(
                cand.ple_mode, "mmap",
                "31 GiB RTX 4090 MUST force ple=mmap, got {}",
                cand.ple_mode
            );
            assert!(
                cand.est_vram_gib <= 24.0,
                "candidate exceeded 24 GiB VRAM: {}",
                cand.est_vram_gib
            );
            assert!(
                cand.est_pinned_ram_gib <= 0.70 * target.host_ram_gib + 0.01,
                "candidate exceeded 70% host RAM guard: {}",
                cand.est_pinned_ram_gib
            );
        }

        // Verify pinned PLE + offload is explicitly rejected by the host RAM OOM guard.
        let (_, _, pinned_ram_ok) = evaluate_candidate(
            &target,
            &model,
            1,
            4096,
            target.usable_vram_gib - DEFAULT_SAFETY_MARGIN_GIB,
            0.70 * target.host_ram_gib,
            CandidateConfig {
                weights_format: "nvfp4",
                experts_format: Some("nvfp4"),
                lm_head_format: "nvfp4",
                kv_mode: "nvfp4-host",
                gdn_state: "fp8",
                indexer: "fp8",
                ple_mode: "pinned",
                mtp: false,
                cpu_simd_layers: 8,
                gpu_uva_layers: 0,
                hot_expert_vram_fraction: 0.0,
            },
        );
        assert!(
            !pinned_ram_ok,
            "pinned PLE + offload on 31 GiB host MUST fail OOM guard"
        );
    }

    #[test]
    fn simulated_16gb_tier_prefers_cpu_simd_over_gpu_uva_and_dual_bus_beats_both() {
        let cfg = model_config_preset("qwen4-35b-a3b").expect("qwen4 preset");
        let model = ModelMemoryProfile::from_config(&cfg);
        let target16 = TargetSpec::from_preset("rtx5090")
            .expect("rtx5090")
            .with_vram_gib(16.0);
        let limit = target16.usable_vram_gib - DEFAULT_SAFETY_MARGIN_GIB;
        let max_pin = 0.70 * target16.host_ram_gib;

        // Direct comparison at identical 14-layer offload (hot=0.0):
        let (uva_plan, uva_v, uva_r) = evaluate_candidate(
            &target16,
            &model,
            1,
            4096,
            limit,
            max_pin,
            CandidateConfig {
                weights_format: "nvfp4-all",
                experts_format: Some("nvfp4"),
                lm_head_format: "nvfp4",
                kv_mode: "nvfp4-host",
                gdn_state: "fp8",
                indexer: "fp8",
                ple_mode: "mmap",
                mtp: false,
                cpu_simd_layers: 0,
                gpu_uva_layers: 14,
                hot_expert_vram_fraction: 0.0,
            },
        );
        let (cpu_plan, cpu_v, cpu_r) = evaluate_candidate(
            &target16,
            &model,
            1,
            4096,
            limit,
            max_pin,
            CandidateConfig {
                weights_format: "nvfp4-all",
                experts_format: Some("nvfp4"),
                lm_head_format: "nvfp4",
                kv_mode: "nvfp4-host",
                gdn_state: "fp8",
                indexer: "fp8",
                ple_mode: "mmap",
                mtp: false,
                cpu_simd_layers: 14,
                gpu_uva_layers: 0,
                hot_expert_vram_fraction: 0.0,
            },
        );
        let (dual_plan, dual_v, dual_r) = evaluate_candidate(
            &target16,
            &model,
            1,
            4096,
            limit,
            max_pin,
            CandidateConfig {
                weights_format: "nvfp4-all",
                experts_format: Some("nvfp4"),
                lm_head_format: "nvfp4",
                kv_mode: "nvfp4-host",
                gdn_state: "fp8",
                indexer: "fp8",
                ple_mode: "mmap",
                mtp: false,
                cpu_simd_layers: 9,
                gpu_uva_layers: 5,
                hot_expert_vram_fraction: 0.0,
            },
        );

        assert!(uva_v && uva_r && cpu_v && cpu_r && dual_v && dual_r);
        assert!(cpu_plan.est_vram_gib <= 15.2);

        // On Talos-like DDR5 + 3D V-Cache + AVX-512 BF16, cpu-simd beats gpu-uva by ~25-35%.
        let cpu_gain = (cpu_plan.est_tok_s - uva_plan.est_tok_s) / uva_plan.est_tok_s;
        assert!(
            (0.20..=0.45).contains(&cpu_gain),
            "expected cpu-simd > gpu-uva by ~25-35%, got {:.1}% (cpu={}, uva={})",
            cpu_gain * 100.0,
            cpu_plan.est_tok_s,
            uva_plan.est_tok_s
        );
        // Simultaneous dual-bus split beats both pure cpu-simd and pure gpu-uva.
        assert!(
            dual_plan.est_tok_s > cpu_plan.est_tok_s,
            "dual-bus ({}) must beat pure cpu-simd ({})",
            dual_plan.est_tok_s,
            cpu_plan.est_tok_s
        );
        assert_eq!(dual_plan.bottleneck, BottleneckKind::DualBusBalanced);

        // Full solve with --vram-gib 16 and --dual-bus.
        let mut req =
            SolveRequest::new(TargetSpec::from_preset("rtx5090").expect("rtx5090"), model);
        req.vram_budget_gib = Some(16.0);
        req.allow_dual_bus = true;
        let res = solve_offload(&req).expect("solve 16gb");
        assert!(res.feasible_count > 0, "expected feasible 16gb candidates");
        assert!(res.candidates[0].est_vram_gib <= 15.2);
        assert!(res.candidates[0].offload_layers > 0);
        assert!(
            res.candidates[0].cpu_simd_layers > 0 && res.candidates[0].gpu_uva_layers > 0,
            "dual-bus should win on 16 GB tier"
        );
    }

    #[test]
    fn metal_m5_max_unified_zero_offload_and_huge_context() {
        let cfg = model_config_preset("qwen4-35b-a3b").expect("qwen4 preset");
        let model = ModelMemoryProfile::from_config(&cfg);
        let m5 = TargetSpec::from_preset("metal-m5-max").expect("metal-m5-max");

        let req = SolveRequest::new(m5, model);
        let res = solve_offload(&req).expect("solve m5-max");
        assert!(
            res.feasible_count > 0,
            "expected feasible m5-max candidates"
        );

        let top = &res.candidates[0];
        assert_eq!(top.offload_layers, 0);
        assert!(
            top.weights_format == "q4-g64" || top.weights_format == "nvfp4",
            "expected q4-g64 or nvfp4 on Metal, got {}",
            top.weights_format
        );
        assert_eq!(top.bottleneck, BottleneckKind::UnifiedMemory);
        assert!(
            top.max_context_at_budget >= 262_144,
            "expected huge context headroom on 128 GiB M5 Max, got {}",
            top.max_context_at_budget
        );
    }

    #[test]
    fn zipf_hit_rate_and_from_graph_extraction_work_across_architectures() {
        let hit_125 = zipf_hot_hit_rate(256, 0.125);
        let hit_250 = zipf_hot_hit_rate(256, 0.25);
        assert!(
            (0.55..=0.70).contains(&hit_125),
            "expected 12.5% Zipf hit rate ~0.55-0.70, got {hit_125}"
        );
        assert!(
            (0.65..=0.78).contains(&hit_250),
            "expected 25% Zipf hit rate ~0.65-0.78, got {hit_250}"
        );

        // Verify ModelMemoryProfile::from_graph works on both dense (Llama3-8B) and hybrid MoE (Qwen4).
        for preset in ["llama3-8b", "qwen4-35b-a3b", "qwen3-30b-a3b"] {
            let cfg = model_config_preset(preset).expect("preset");
            let graph =
                build_model_graph(&cfg, &GraphBuildOptions::for_model(&cfg)).expect("build graph");
            let from_g = ModelMemoryProfile::from_graph(&graph, 1, 1).expect("from_graph");
            let from_c = ModelMemoryProfile::from_config(&cfg);
            assert_eq!(from_g.num_layers, from_c.num_layers);
            assert_eq!(from_g.num_moe_layers, from_c.num_moe_layers);
            assert_eq!(from_g.num_experts, from_c.num_experts);

            let res = solve_offload(&SolveRequest::new(
                TargetSpec::from_preset("rtx5080").expect("rtx5080"),
                from_g,
            ))
            .expect("solve from_graph");
            assert!(
                res.feasible_count > 0,
                "expected feasible plan for {preset} on rtx5080"
            );
        }
    }

    #[test]
    fn qwen27b_deepseek_v3_and_gemma3_27b_presets_solve_cleanly() {
        // 1. Qwen 27B Dense Hybrid (and aliases qwen3.5-27b / qwen3.8-27b)
        let q27_cfg = model_config_preset("qwen27b").expect("qwen27b preset");
        assert_eq!(model_config_preset("qwen3.5-27b"), Some(q27_cfg.clone()));
        assert_eq!(model_config_preset("qwen3.8-27b"), Some(q27_cfg.clone()));
        let q27 = ModelMemoryProfile::from_config(&q27_cfg);
        assert_eq!(q27.num_layers, 64);
        assert_eq!(q27.num_full_attn_layers, 16);
        assert_eq!(q27.num_linear_attn_layers, 48);
        assert_eq!(q27.num_moe_layers, 0);
        assert_eq!(q27.hidden_size, 5120);
        let q27_b = q27.total_params() as f64 / 1e9;
        assert!(
            (26.0..=28.0).contains(&q27_b),
            "expected ~26.9B params for qwen27b, got {q27_b:.2}B"
        );

        // RTX 5090 (32 GB) & RTX 4090 (24 GB): fits with ZERO offloading!
        for target_name in ["rtx5090", "rtx4090", "metal-m5-max"] {
            let target = TargetSpec::from_preset(target_name).expect("target preset");
            let res =
                solve_offload(&SolveRequest::new(target, q27.clone())).expect("solve qwen27b");
            assert!(
                res.feasible_count > 0,
                "expected feasible qwen27b plan on {target_name}"
            );
            let top = &res.candidates[0];
            assert_eq!(
                top.offload_layers, 0,
                "qwen27b should fit on {target_name} with zero offloading, got offload={}",
                top.offload_layers
            );
        }

        // RTX 5080 (16 GB): fits tightly via NVFP4 + partial dense-layer offload.
        let rtx5080 = TargetSpec::from_preset("rtx5080").expect("rtx5080");
        let res_5080 =
            solve_offload(&SolveRequest::new(rtx5080, q27)).expect("solve qwen27b on rtx5080");
        assert!(
            res_5080.feasible_count > 0,
            "expected feasible qwen27b plan on 16GB rtx5080"
        );
        assert!(
            res_5080.candidates[0].est_vram_gib <= res_5080.effective_vram_limit_gib,
            "rtx5080 plan must respect VRAM limit"
        );

        // 2. DeepSeek-V3 (671B MLA + MoE)
        let dsv3_cfg = model_config_preset("deepseek-v3").expect("deepseek-v3 preset");
        let dsv3 = ModelMemoryProfile::from_config(&dsv3_cfg);
        assert_eq!(dsv3.num_layers, 61);
        assert_eq!(dsv3.num_moe_layers, 58);
        assert_eq!(dsv3.num_experts, 256);
        assert_eq!(dsv3.kv_heads * dsv3.head_dim * 2, 576); // MLA compressed latent + RoPE key
        let dsv3_b = dsv3.total_params() as f64 / 1e9;
        assert!(
            (660.0..=685.0).contains(&dsv3_b),
            "expected ~671B params for deepseek-v3, got {dsv3_b:.2}B"
        );
        let mut big_host = TargetSpec::from_preset("rtxpro6000").expect("rtxpro6000");
        big_host.host_ram_gib = 768.0;
        let dsv3_res =
            solve_offload(&SolveRequest::new(big_host, dsv3)).expect("solve deepseek-v3");
        assert!(
            dsv3_res.feasible_count > 0,
            "expected feasible deepseek-v3 offload plan on RTX PRO 6000 + 768 GiB RAM"
        );

        // 3. Gemma 3 27B (Dense SWA + Softcap)
        let g3_cfg = model_config_preset("gemma3-27b").expect("gemma3-27b preset");
        let g3 = ModelMemoryProfile::from_config(&g3_cfg);
        assert_eq!(g3.num_layers, 62);
        assert_eq!(g3.num_moe_layers, 0);
        assert_eq!(g3.effective_attn_window, Some(1024));
        let g3_b = g3.total_params() as f64 / 1e9;
        assert!(
            (26.5..=28.0).contains(&g3_b),
            "expected ~27B params for gemma3-27b, got {g3_b:.2}B"
        );
        for target_name in ["rtx5090", "rtx4090", "rtx5080", "metal-m5-max"] {
            let target = TargetSpec::from_preset(target_name).expect("target");
            let res =
                solve_offload(&SolveRequest::new(target, g3.clone())).expect("solve gemma3-27b");
            assert!(
                res.feasible_count > 0,
                "expected feasible gemma3-27b plan on {target_name}"
            );
        }
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "Table-driven empirical calibration test covering 11 measured anchors across 5090, 4090, and 3090."
    )]
    fn empirical_calibration_across_5090_4090_3090_qwen4_and_inkling2() {
        struct Anchor<'a> {
            label: &'a str,
            target: &'a str,
            model: &'a ModelMemoryProfile,
            ef: Option<&'a str>,
            wf: &'a str,
            lm: &'a str,
            actual_dec: f64,
            actual_pref: Option<f64>,
        }

        let q4 = ModelMemoryProfile::from_config(&model_config_preset("qwen4-35b-a3b").unwrap());
        let ink = ModelMemoryProfile::from_config(&model_config_preset("inkling2-mini").unwrap());
        assert_eq!(ink.hidden_size, 2304);
        assert_eq!(ink.layer_visits, 48);
        assert_eq!(ink.expert_intermediate_size, 1152);
        let ink_b = ink.total_params() as f64 / 1e9;
        assert!(
            (25.0..=27.0).contains(&ink_b),
            "real Inkling 2 Mini checkpoint is ~25.9B params, got {ink_b:.2}B"
        );

        let anchors: &[Anchor<'_>] = &[
            Anchor {
                label: "5090 Q4 exp=nvfp4 dense=nvfp4",
                target: "rtx5090",
                model: &q4,
                ef: Some("nvfp4"),
                wf: "nvfp4",
                lm: "nvfp4",
                actual_dec: 505.4,
                actual_pref: Some(46_335.0),
            },
            Anchor {
                label: "5090 Q4 exp=nvfp4 dense=fp8",
                target: "rtx5090",
                model: &q4,
                ef: Some("nvfp4"),
                wf: "fp8",
                lm: "fp8",
                actual_dec: 428.1,
                actual_pref: Some(44_832.0),
            },
            Anchor {
                label: "5090 Q4 exp=hint4xl dense=fp8",
                target: "rtx5090",
                model: &q4,
                ef: Some("hint4xl"),
                wf: "fp8",
                lm: "fp8",
                actual_dec: 395.9,
                actual_pref: Some(39_583.0),
            },
            Anchor {
                label: "4090 Q4 exp=nvfp4 dense=fp8",
                target: "rtx4090",
                model: &q4,
                ef: Some("nvfp4"),
                wf: "fp8",
                lm: "fp8",
                actual_dec: 227.6,
                actual_pref: Some(22_297.0),
            },
            Anchor {
                label: "4090 Q4 exp=hint4xl dense=fp8",
                target: "rtx4090",
                model: &q4,
                ef: Some("hint4xl"),
                wf: "fp8",
                lm: "fp8",
                actual_dec: 228.7,
                actual_pref: Some(22_373.0),
            },
            Anchor {
                label: "3090 Q4 exp=nvfp4 dense=nvfp4-all",
                target: "rtx3090",
                model: &q4,
                ef: Some("nvfp4"),
                wf: "nvfp4-all",
                lm: "nvfp4",
                actual_dec: 223.6,
                actual_pref: Some(6_857.0),
            },
            Anchor {
                label: "3090 Q4 exp=hint4xl dense=nvfp4-all",
                target: "rtx3090",
                model: &q4,
                ef: Some("hint4xl"),
                wf: "nvfp4-all",
                lm: "nvfp4",
                actual_dec: 220.7,
                actual_pref: Some(7_632.0),
            },
            Anchor {
                label: "3090 Q4 exp=hint4xl dense=fp8",
                target: "rtx3090",
                model: &q4,
                ef: Some("hint4xl"),
                wf: "fp8",
                lm: "fp8",
                actual_dec: 182.9,
                actual_pref: Some(9_370.0),
            },
            Anchor {
                label: "3090 Q4 exp=nvfp4 dense=fp8",
                target: "rtx3090",
                model: &q4,
                ef: Some("nvfp4"),
                wf: "fp8",
                lm: "fp8",
                actual_dec: 179.9,
                actual_pref: None,
            },
            Anchor {
                label: "5090 Ink2 exp=nvfp4 dense=fp8",
                target: "rtx5090",
                model: &ink,
                ef: Some("nvfp4"),
                wf: "fp8",
                lm: "nvfp4",
                actual_dec: 384.0,
                actual_pref: Some(34_316.0),
            },
            Anchor {
                label: "4090 Ink2 exp=nvfp4 dense=fp8",
                target: "rtx4090",
                model: &ink,
                ef: Some("nvfp4"),
                wf: "fp8",
                lm: "nvfp4",
                actual_dec: 231.0,
                actual_pref: Some(15_608.0),
            },
        ];

        for a in anchors {
            let target = TargetSpec::from_preset(a.target).unwrap();
            let (plan, v_ok, r_ok) = evaluate_candidate(
                &target,
                a.model,
                1,
                4096,
                target.usable_vram_gib - DEFAULT_SAFETY_MARGIN_GIB,
                0.70 * target.host_ram_gib,
                CandidateConfig {
                    weights_format: a.wf,
                    experts_format: a.ef,
                    lm_head_format: a.lm,
                    kv_mode: "fp8",
                    gdn_state: "fp16",
                    indexer: "bf16",
                    ple_mode: "mmap",
                    mtp: false,
                    cpu_simd_layers: 0,
                    gpu_uva_layers: 0,
                    hot_expert_vram_fraction: 0.0,
                },
            );
            assert!(
                v_ok && r_ok,
                "{} should fit resident (vram={} GiB)",
                a.label,
                plan.est_vram_gib
            );
            assert_eq!(plan.experts_format.as_deref(), a.ef);
            assert_eq!(plan.weights_format, a.wf);
            let dec_err = ((plan.est_tok_s - a.actual_dec) / a.actual_dec).abs();
            assert!(
                dec_err <= 0.08,
                "{} decode error {:.1}% (pred={}, actual={})",
                a.label,
                dec_err * 100.0,
                plan.est_tok_s,
                a.actual_dec
            );
            if let Some(act_p) = a.actual_pref {
                let pref_err = ((plan.est_prefill_tok_s - act_p) / act_p).abs();
                assert!(
                    pref_err <= 0.16,
                    "{} 4K prefill error {:.1}% (pred={}, actual={})",
                    a.label,
                    pref_err * 100.0,
                    plan.est_prefill_tok_s,
                    act_p
                );
            }
        }
    }

    #[test]
    fn orthogonal_mixed_precision_quality_and_filters() {
        let q4 = ModelMemoryProfile::from_config(&model_config_preset("qwen4-35b-a3b").unwrap());
        let rtx3090 = TargetSpec::from_preset("rtx3090").unwrap();

        // Pin routed experts to hint4xl while leaving dense trunk & lm_head open:
        // solver should explore nvfp4-all, nvfp4, int8, fp8, bf16 dense trunks independently.
        let mut req = SolveRequest::new(rtx3090.clone(), q4.clone());
        req.experts_format = Some("hint4xl".to_owned());
        let res = solve_offload(&req).expect("solve pinned experts");
        assert!(res.feasible_count > 0);
        assert!(
            res.candidates
                .iter()
                .all(|p| p.experts_format.as_deref() == Some("hint4xl"))
        );
        // Should discover both compact nvfp4-all and higher-quality fp8/int8 dense trunks.
        assert!(
            res.candidates
                .iter()
                .any(|p| p.weights_format == "nvfp4-all")
        );
        assert!(res.candidates.iter().any(|p| p.weights_format == "int8"));
        assert!(res.candidates.iter().any(|p| p.weights_format == "fp8"));

        // Quality score must strictly increase from nvfp4/nvfp4-all -> hint4xl/fp8 -> bf16/bf16.
        let eval_q = |ef: &str, wf: &str, lm: &str| {
            let (p, _, _) = evaluate_candidate(
                &rtx3090,
                &q4,
                1,
                4096,
                23.0,
                21.0,
                CandidateConfig {
                    weights_format: wf,
                    experts_format: Some(ef),
                    lm_head_format: lm,
                    kv_mode: "fp8",
                    gdn_state: "fp16",
                    indexer: "bf16",
                    ple_mode: "mmap",
                    mtp: false,
                    cpu_simd_layers: 0,
                    gpu_uva_layers: 0,
                    hot_expert_vram_fraction: 0.0,
                },
            );
            p.est_quality_score
        };
        let q_nv4_all = eval_q("nvfp4", "nvfp4-all", "nvfp4");
        let q_h4_fp8 = eval_q("hint4xl", "fp8", "fp8");
        let q_bf16 = eval_q("bf16", "bf16", "bf16");
        assert!(q_nv4_all < q_h4_fp8 && q_h4_fp8 < q_bf16);

        // Dense models must keep experts_format == None.
        let q27 = ModelMemoryProfile::from_config(&model_config_preset("qwen27b").unwrap());
        let dense_res = solve_offload(&SolveRequest::new(rtx3090, q27)).expect("solve dense");
        assert!(dense_res.feasible_count > 0);
        assert!(
            dense_res
                .candidates
                .iter()
                .all(|p| p.experts_format.is_none())
        );
    }

    #[test]
    fn solver_format_descriptors_back_bpp_with_tensor_format_and_custom_block_quant() {
        let bf16 = SolverFormatDescriptor::resolve("bf16").expect("bf16");
        assert_eq!(bf16.tensor_format, TensorFormat::bf16());
        assert!((bf16.effective_bpp() - 2.0).abs() < 1e-12);
        assert_eq!(bf16.dense_and_embed_bpp(), (2.0, 2.0));

        let fp8 = SolverFormatDescriptor::resolve("fp8").expect("fp8");
        assert_eq!(fp8.tensor_format, TensorFormat::mxfp8());
        assert!(fp8.is_fp8());
        assert!((fp8.effective_bpp() - 1.03125).abs() < 1e-12);

        let int8 = SolverFormatDescriptor::resolve("int8").expect("int8");
        assert!(int8.is_int8());
        assert!(!int8.is_sub_byte());
        assert!((int8.effective_bpp() - 1.03125).abs() < 1e-12);

        let nvfp4 = SolverFormatDescriptor::resolve("nvfp4").expect("nvfp4");
        assert_eq!(nvfp4.tensor_format, TensorFormat::nvfp4());
        assert!(nvfp4.is_fp4());
        assert!(nvfp4.is_sub_byte());
        assert!((nvfp4.effective_bpp() - 0.5625).abs() < 1e-12);
        assert_eq!(nvfp4.dense_and_embed_bpp(), (0.62, 1.65));

        let nvfp4_all = SolverFormatDescriptor::resolve("nvfp4-all").expect("nvfp4-all");
        assert_eq!(nvfp4_all.dense_and_embed_bpp(), (0.5625, 0.5625));

        let q4_g64 = SolverFormatDescriptor::resolve("q4-g64").expect("q4-g64");
        assert_eq!(q4_g64.tensor_format, TensorFormat::q4_g64());
        assert!(q4_g64.is_sub_byte());
        assert!(!q4_g64.is_fp4());
        assert!(!q4_g64.is_int8());
        assert!((q4_g64.effective_bpp() - 0.5625).abs() < 1e-12);

        let hint4xl = SolverFormatDescriptor::resolve("hint4xl").expect("hint4xl");
        assert!(hint4xl.is_custom_quant("hint4xl"));
        assert!(hint4xl.is_sub_byte());
        assert!((hint4xl.effective_bpp() - 0.578_125).abs() < 1e-12);
        assert_eq!(hint4xl.dense_and_embed_bpp(), (0.578_125, 1.03125));
        assert!(SolverFormatDescriptor::resolve("unknown-fmt").is_none());
    }
}
