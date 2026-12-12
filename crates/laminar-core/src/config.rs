//! Standalone model architecture configuration schemas and precision enums for Laminar.
//!
//! Provides lightweight deserializers for Hugging Face `config.json` checkpoints (Llama,
//! Qwen 2/3/3-MoE, Qwen 4 MoE, Inkling 2 Mini, Mistral, Gemma, DeepSeek, and generic
//! transformers) without depending on any inference runtime crate.

use std::{
    fmt::{self, Write as _},
    fs,
    path::Path,
    str::FromStr,
};

use anyhow::{Context as _, bail, ensure};
use serde::Deserialize;

/// Dense weight storage format.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum WeightFormat {
    /// Checkpoint BF16 weights.
    #[default]
    Bf16,
    /// Per-row E4M3 FP8 weights.
    Fp8,
}

impl FromStr for WeightFormat {
    type Err = anyhow::Error;

    fn from_str(s: &str) -> anyhow::Result<Self> {
        match s {
            "bf16" => Ok(Self::Bf16),
            "fp8" => Ok(Self::Fp8),
            _ => bail!("unknown weight format {s:?}; expected bf16 or fp8"),
        }
    }
}

impl fmt::Display for WeightFormat {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Bf16 => "bf16",
            Self::Fp8 => "fp8",
        })
    }
}

/// Optional override for the LM head weight format.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LmHeadFormat {
    /// Keep the BF16 LM head on device.
    Bf16,
    /// Per-row E4M3 FP8 copy.
    Fp8,
    /// Per-16 Four Over Six NVFP4 copy.
    Nvfp4,
}

impl FromStr for LmHeadFormat {
    type Err = anyhow::Error;

    fn from_str(s: &str) -> anyhow::Result<Self> {
        match s {
            "bf16" => Ok(Self::Bf16),
            "fp8" => Ok(Self::Fp8),
            "nvfp4" => Ok(Self::Nvfp4),
            _ => bail!("unknown LM head format {s:?}; expected bf16, fp8 or nvfp4"),
        }
    }
}

impl fmt::Display for LmHeadFormat {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Bf16 => "bf16",
            Self::Fp8 => "fp8",
            Self::Nvfp4 => "nvfp4",
        })
    }
}

/// Element format of the KV cache.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum KvFormat {
    /// BF16 KV cache.
    #[default]
    Bf16,
    /// E4M3 FP8 KV cache.
    Fp8,
    /// Group-16 NVFP4 global caches with FP8 sliding-window caches.
    Nvfp4,
    /// Group-16 NVFP4 for both global and sliding-window caches.
    Nvfp4All,
    /// Group-32 NVFP4 global caches with FP8 sliding-window caches.
    Nvfp4G32,
    /// Group-32 NVFP4 for both global and sliding-window caches.
    Nvfp4G32All,
    /// Mixed FP8 + NVFP4 global caches.
    Mixed,
}

impl FromStr for KvFormat {
    type Err = anyhow::Error;

    fn from_str(s: &str) -> anyhow::Result<Self> {
        match s {
            "bf16" => Ok(Self::Bf16),
            "fp8" => Ok(Self::Fp8),
            "nvfp4" => Ok(Self::Nvfp4),
            "nvfp4-all" => Ok(Self::Nvfp4All),
            "nvfp4-g32" => Ok(Self::Nvfp4G32),
            "nvfp4-g32-all" => Ok(Self::Nvfp4G32All),
            "mixed" => Ok(Self::Mixed),
            _ => bail!(
                "unknown KV cache format {s:?}; expected bf16, fp8, nvfp4, nvfp4-all, nvfp4-g32, nvfp4-g32-all or mixed"
            ),
        }
    }
}

impl fmt::Display for KvFormat {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Bf16 => "bf16",
            Self::Fp8 => "fp8",
            Self::Nvfp4 => "nvfp4",
            Self::Nvfp4All => "nvfp4-all",
            Self::Nvfp4G32 => "nvfp4-g32",
            Self::Nvfp4G32All => "nvfp4-g32-all",
            Self::Mixed => "mixed",
        })
    }
}

/// Model architecture family detected from a checkpoint's `config.json`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ModelArch {
    /// Thinking Machines Lab Inkling 2 Mini (looped MoE transformer).
    Inkling2,
    /// Alibaba Qwen 4 MoE (`qwen4_moe`: hybrid Gated DeltaNet + QSA + 4-stream HC + PLE).
    Qwen4Moe,
    /// Meta Llama family (`llama` / `mllama` standard GQA dense transformer).
    Llama,
    /// Alibaba Qwen 2.5 / Qwen 3 dense transformer (`qwen2` / `qwen3`).
    Qwen3,
    /// Alibaba Qwen 3 MoE (`qwen3_moe`).
    Qwen3Moe,
    /// Mistral / Mixtral GQA dense or MoE transformer (`mistral` / `mixtral`).
    Mistral,
    /// Google Gemma 2 / Gemma 3 transformer (`gemma` / `gemma2` / `gemma3`).
    Gemma,
    /// DeepSeek V2 / V3 / R1 MLA + MoE (`deepseek_v2` / `deepseek_v3`).
    DeepSeek,
    /// Any other Hugging Face checkpoint architecture.
    Other,
}

impl ModelArch {
    /// Human-readable architecture label.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Inkling2 => "inkling2",
            Self::Qwen4Moe => "qwen4_moe",
            Self::Llama => "llama",
            Self::Qwen3 => "qwen3",
            Self::Qwen3Moe => "qwen3_moe",
            Self::Mistral => "mistral",
            Self::Gemma => "gemma",
            Self::DeepSeek => "deepseek",
            Self::Other => "generic",
        }
    }
}

impl fmt::Display for ModelArch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.label())
    }
}

/// Hyperparameters for standard GQA dense or MoE decoder-only Hugging Face transformers.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct TransformerConfig {
    /// Hugging Face `model_type` string (e.g. `"llama"`, `"qwen3"`, `"qwen3_moe"`).
    #[serde(default)]
    pub model_type: String,
    /// Residual stream width.
    pub hidden_size: usize,
    /// Number of decoder layers.
    pub num_hidden_layers: usize,
    /// Vocabulary size.
    pub vocab_size: usize,
    /// Query attention heads per layer.
    pub num_attention_heads: usize,
    /// Key/value attention heads per layer (defaults to `num_attention_heads` for MHA).
    #[serde(default)]
    pub num_key_value_heads: Option<usize>,
    /// Explicit per-head width (defaults to `hidden_size / num_attention_heads`).
    #[serde(default)]
    pub head_dim: Option<usize>,
    /// Dense FFN intermediate size.
    #[serde(default)]
    pub intermediate_size: Option<usize>,
    /// Routed expert FFN intermediate size (for MoE models such as `qwen3_moe`).
    #[serde(default)]
    pub moe_intermediate_size: Option<usize>,
    /// Total routed experts (`num_experts` / `num_local_experts` / `n_routed_experts`).
    #[serde(default, alias = "num_local_experts", alias = "n_routed_experts")]
    pub num_experts: Option<usize>,
    /// Active experts routed per token.
    #[serde(default)]
    pub num_experts_per_tok: Option<usize>,
    /// Maximum context length.
    #[serde(default = "default_max_pos", alias = "model_max_length")]
    pub max_position_embeddings: usize,
    /// RMSNorm epsilon.
    #[serde(default = "default_rms_norm_eps")]
    pub rms_norm_eps: f32,
    /// RoPE base frequency.
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f64,
    /// Whether `lm_head` shares weights with `embed_tokens`.
    #[serde(default)]
    pub tie_word_embeddings: bool,
}

#[derive(Deserialize)]
struct MaybeNestedTransformer {
    #[serde(default)]
    text_config: Option<TransformerConfig>,
    #[serde(flatten)]
    flat: Option<TransformerConfig>,
}

impl TransformerConfig {
    /// Parses a [`TransformerConfig`] from top-level or nested `text_config` JSON.
    pub fn from_json_str(text: &str) -> anyhow::Result<Self> {
        let parsed: MaybeNestedTransformer = serde_json::from_str(text)?;
        let cfg = parsed
            .text_config
            .or(parsed.flat)
            .ok_or_else(|| anyhow::anyhow!("missing transformer config fields in config.json"))?;
        cfg.validate()?;
        Ok(cfg)
    }

    /// Validates basic structural invariants.
    pub fn validate(&self) -> anyhow::Result<()> {
        ensure!(self.hidden_size > 0, "hidden_size must be positive");
        ensure!(
            self.num_hidden_layers > 0,
            "num_hidden_layers must be positive"
        );
        ensure!(
            self.num_attention_heads > 0,
            "num_attention_heads must be positive"
        );
        let kv = self.kv_heads();
        ensure!(
            kv > 0 && self.num_attention_heads.is_multiple_of(kv),
            "num_attention_heads ({}) must divide num_key_value_heads ({kv})",
            self.num_attention_heads
        );
        ensure!(self.head_dim() > 0, "head_dim must be positive");
        Ok(())
    }

    /// Effective number of KV heads per layer.
    #[must_use]
    pub fn kv_heads(&self) -> usize {
        self.num_key_value_heads.unwrap_or(self.num_attention_heads)
    }

    /// Effective per-head dimension.
    #[must_use]
    pub fn head_dim(&self) -> usize {
        self.head_dim
            .unwrap_or_else(|| self.hidden_size / self.num_attention_heads)
    }

    /// Single-line summary formatted for CLI output.
    #[must_use]
    pub fn summary_line(&self, arch: ModelArch) -> String {
        let label = if self.model_type.is_empty() {
            arch.label()
        } else {
            self.model_type.as_str()
        };
        let mut s = format!(
            "arch {label} | hidden {} | layers {} ({}q/{}kv x {})",
            self.hidden_size,
            self.num_hidden_layers,
            self.num_attention_heads,
            self.kv_heads(),
            self.head_dim(),
        );
        if let (Some(e), Some(k)) = (self.num_experts, self.num_experts_per_tok) {
            let w = self.moe_intermediate_size.or(self.intermediate_size);
            if let Some(w) = w {
                let _ = write!(s, " | experts {e} top-{k} width {w}");
            } else {
                let _ = write!(s, " | experts {e} top-{k}");
            }
        } else if let Some(w) = self.intermediate_size {
            let _ = write!(s, " | ffn {w}");
        }
        let _ = write!(
            s,
            " | vocab {} | max_ctx {}",
            self.vocab_size, self.max_position_embeddings
        );
        s
    }
}

/// Inkling 2 Mini text-model hyperparameters read from `config.json`.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct TextConfig {
    /// Width of the text decoder's residual stream.
    pub hidden_size: usize,
    /// Number of distinct decoder layers before expanding the loop.
    pub num_hidden_layers: usize,
    /// Number of embedding rows, including padding.
    pub vocab_size: usize,
    /// Number of vocabulary entries before padding.
    pub unpadded_vocab_size: usize,
    /// Number of query heads in each decoder layer.
    pub num_attention_heads: usize,
    /// Number of key and value heads in each decoder layer.
    pub num_key_value_heads: usize,
    /// Width of one query, key, or value head.
    pub head_dim: usize,
    /// Width of the per-head relative-position features.
    pub d_rel: usize,
    /// Distances with a learned relative bias.
    pub rel_extent: usize,
    /// Global layers scale queries up past this position.
    pub log_scaling_n_floor: usize,
    /// Strength of logarithmic query scaling in global attention.
    pub log_scaling_alpha: f32,
    /// L2 clipping threshold for attention queries and keys.
    pub qk_l2_clip_threshold: f32,
    /// L2 clipping threshold for relative-position attention features.
    pub rel_l2_clip_threshold: f32,
    /// Width in tokens of the causal short convolution.
    pub sconv_kernel_size: usize,
    /// A new block state starts at every layer index divisible by this.
    pub n_layers_per_attn_res_block: usize,
    /// Soft cap applied to the MLP gate projection.
    pub mlp_gate_softcap: f32,
    /// Soft cap applied to the MLP up projection.
    pub mlp_up_softcap: f32,
    /// Sum of the normalized weights assigned by the expert router.
    pub route_scale: f32,
    /// Epsilon used by RMS normalization.
    pub rms_norm_eps: f32,
    /// Number of experts available to the router in each layer.
    pub n_routed_experts: usize,
    /// Number of experts selected per token by the router.
    pub num_experts_per_tok: usize,
    /// Per-expert FFN width.
    pub intermediate_size: usize,
    /// Number of positions kept by sliding-window attention.
    pub sliding_window_size: usize,
    /// Layers that use sliding-window attention; the rest attend globally.
    pub local_layer_ids: Vec<usize>,
    /// Soft cap applied to the final vocabulary logits.
    pub final_logit_softcapping: f32,
    /// Layer range and pass count of the repeated decoder core.
    pub loop_config: LoopConfig,
    /// Longest sequence supported by the model.
    pub model_max_length: usize,
}

/// The block of layers `core_start..core_end` runs `num_passes` times with shared weights.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
pub struct LoopConfig {
    /// First decoder-layer index in the repeated core.
    pub core_start: usize,
    /// Exclusive end of the repeated core's layer range.
    pub core_end: usize,
    /// Number of times the model visits the core with shared weights.
    pub num_passes: usize,
    /// Rank of the message gates' down projection.
    pub gate_rank: usize,
}

impl TextConfig {
    /// Decoder-layer visits per token, counting each pass through the looped core.
    #[must_use]
    pub fn layer_visits(&self) -> usize {
        self.layers(self.loop_config.num_passes).count()
    }

    /// The layer index of each visit when the looped core runs `passes` times.
    #[must_use]
    pub fn visit_layers(&self, passes: usize) -> Vec<usize> {
        self.layers(passes).collect()
    }

    fn layers(&self, passes: usize) -> impl Iterator<Item = usize> {
        let LoopConfig {
            core_start,
            core_end,
            ..
        } = self.loop_config;
        let core = (0..passes).flat_map(move |_| core_start..core_end);
        (0..core_start)
            .chain(core)
            .chain(core_end..self.num_hidden_layers)
    }

    /// Whether `layer` uses sliding-window attention.
    #[must_use]
    pub fn is_sliding(&self, layer: usize) -> bool {
        self.local_layer_ids.contains(&layer)
    }
}

/// RoPE parameters for Qwen 4 text attention layers.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct Qwen4RopeParameters {
    /// Base frequency (`10_000_000` for Qwen4-35B-A3B).
    #[serde(default = "default_qwen4_rope_theta")]
    pub rope_theta: f64,
    /// Fraction of `head_dim` rotated by RoPE (`0.25` -> 64 of 256 dims).
    #[serde(default = "default_partial_rotary_factor")]
    pub partial_rotary_factor: f64,
    /// M-RoPE section sizes `[T, H, W]` (`[11, 11, 10]`).
    #[serde(default = "default_mrope_section")]
    pub mrope_section: [usize; 3],
    /// Whether M-RoPE frequencies are interleaved.
    #[serde(default)]
    pub mrope_interleaved: bool,
}

impl Default for Qwen4RopeParameters {
    fn default() -> Self {
        Self {
            rope_theta: default_qwen4_rope_theta(),
            partial_rotary_factor: default_partial_rotary_factor(),
            mrope_section: default_mrope_section(),
            mrope_interleaved: true,
        }
    }
}

/// EOS token ID field in Hugging Face configs, which may be a single integer or a list.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(untagged)]
pub enum TokenIdOrList {
    /// Single token ID.
    Single(u32),
    /// Multiple token IDs; the first is primary.
    List(Vec<u32>),
}

impl TokenIdOrList {
    /// Primary token ID (`None` only if an empty list was given).
    #[must_use]
    pub fn primary(&self) -> Option<u32> {
        match self {
            Self::Single(id) => Some(*id),
            Self::List(ids) => ids.first().copied(),
        }
    }
}

/// Layer attention type in a Qwen 4 text decoder.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Qwen4LayerType {
    /// Gated DeltaNet linear attention layer.
    LinearAttention,
    /// Qwen Sparse Attention (QSA) full attention layer.
    FullAttention,
}

/// Text-model hyperparameters for Qwen 4 MoE (`qwen4_moe_text`), read from `config.json`.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct Qwen4Config {
    /// Decoder hidden width (`2048`).
    pub hidden_size: usize,
    /// Number of decoder layers (`40`).
    pub num_hidden_layers: usize,
    /// Token vocabulary size (`248320`).
    pub vocab_size: usize,
    /// Primary EOS token ID.
    pub eos_token_id: TokenIdOrList,
    /// BOS token ID, if present.
    #[serde(default)]
    pub bos_token_id: Option<u32>,
    /// Attention type of each decoder layer (`len == num_hidden_layers`).
    pub layer_types: Vec<Qwen4LayerType>,
    /// Number of parallel hyper-connection residual streams (`4`).
    pub hc_count: usize,
    /// Bottleneck rank of the hyper-connection input mixer (`256`).
    pub hc_lowrank: usize,
    /// RMSNorm epsilon (`1e-6`).
    #[serde(default = "default_rms_norm_eps")]
    pub rms_norm_eps: f32,
    /// Native context window (`1_048_576`).
    #[serde(default = "default_qwen4_max_pos")]
    pub max_position_embeddings: usize,
    /// Number of query heads (`16`).
    pub num_attention_heads: usize,
    /// Number of key/value heads (`2`).
    pub num_key_value_heads: usize,
    /// Width of each Q/K/V head (`256`).
    pub head_dim: usize,
    /// QSA indexer query heads (`4`).
    pub indexer_n_heads: usize,
    /// QSA indexer key heads (`1`).
    pub indexer_kv_heads: usize,
    /// QSA indexer head width (`128`).
    pub indexer_head_dim: usize,
    /// QSA indexer token pooling group size (`4`).
    pub indexer_compress_ratio: usize,
    /// QSA sparse token budget (`2048`).
    pub indexer_budget: usize,
    /// Top-level partial rotary factor (`0.25`).
    #[serde(default = "default_partial_rotary_factor")]
    pub partial_rotary_factor: f64,
    /// RoPE parameters.
    #[serde(default)]
    pub rope_parameters: Qwen4RopeParameters,
    /// Causal depthwise conv1d kernel size (`4`).
    pub linear_conv_kernel_dim: usize,
    /// Number of key/query heads in linear attention (`16`).
    pub linear_num_key_heads: usize,
    /// Width of each linear-attention key/query head (`128`).
    pub linear_key_head_dim: usize,
    /// Number of value heads in linear attention (`32`).
    pub linear_num_value_heads: usize,
    /// Width of each linear-attention value head (`128`).
    pub linear_value_head_dim: usize,
    /// Output gate activation (`"sigmoid"` or `"silu"`).
    #[serde(default)]
    pub output_gate_type: Option<String>,
    /// Number of routed experts per layer (`256`).
    pub num_experts: usize,
    /// Experts activated per token (`8`).
    pub num_experts_per_tok: usize,
    /// Per-routed-expert FFN width (`512`).
    pub moe_intermediate_size: usize,
    /// Shared expert FFN width (`512`).
    pub shared_expert_intermediate_size: usize,
    /// Whether top-k router probabilities are renormalized to sum to 1 (default `true`).
    #[serde(default = "default_true")]
    pub norm_topk_prob: bool,
    /// One-indexed decoder layer IDs that have a PLE module (`[2]` -> layer index `1`).
    #[serde(default)]
    pub ple_layer_ids: Vec<usize>,
    /// Output dimension of the PLE n-gram embedding (`2048`).
    #[serde(default)]
    pub ple_embed_dim: Option<usize>,
    /// Kernel size of PLE's dilated causal depthwise conv1d (`4`).
    #[serde(default = "default_ple_conv_kernel_size")]
    pub ple_conv_kernel_size: usize,
    /// Maximum n-gram length (`3` -> bigrams + trigrams).
    #[serde(default = "default_ngram_size")]
    pub ngram_size: usize,
    /// Number of hash heads per n-gram order (`8`).
    #[serde(default = "default_heads_per_ngram")]
    pub heads_per_ngram: usize,
    /// Base prime search start for n-gram vocab sizes (`10_000_000`).
    #[serde(default = "default_ngram_vocab_size_base")]
    pub ngram_vocab_size_base: usize,
    /// Number of sharded weight tensors storing the PLE n-gram table (`128`).
    #[serde(default = "default_split_ngram_parts")]
    pub split_ngram_parts: usize,
    /// Alignment divisor for total PLE n-gram rows (`512`).
    #[serde(default = "default_ngram_divisible_by")]
    pub make_ngram_vocab_size_divisible_by: usize,
    /// Seed for deterministic hash multipliers (`1234`).
    #[serde(default = "default_seed")]
    pub seed: u64,
    /// Number of bundled MTP layers (`1` for Qwen4-35B-A3B, `0` if absent).
    #[serde(default)]
    pub mtp_num_hidden_layers: usize,
}

impl Qwen4Config {
    /// Validates structural invariants.
    pub fn validate(&self) -> anyhow::Result<()> {
        ensure!(
            self.layer_types.len() == self.num_hidden_layers,
            "layer_types len {} != num_hidden_layers {}",
            self.layer_types.len(),
            self.num_hidden_layers
        );
        ensure!(self.hc_count > 1, "hc_count must be > 1");
        ensure!(
            self.num_attention_heads
                .is_multiple_of(self.num_key_value_heads),
            "num_attention_heads ({}) must divide num_key_value_heads ({})",
            self.num_attention_heads,
            self.num_key_value_heads
        );
        ensure!(
            self.linear_num_value_heads
                .is_multiple_of(self.linear_num_key_heads),
            "linear_num_value_heads ({}) must divide linear_num_key_heads ({})",
            self.linear_num_value_heads,
            self.linear_num_key_heads
        );
        ensure!(
            self.eos_token_id.primary().is_some(),
            "eos_token_id must contain at least one token ID"
        );
        Ok(())
    }

    /// Total width of the stacked hyper-connection streams (`hc_count * hidden_size`).
    #[must_use]
    pub const fn hc_hidden_size(&self) -> usize {
        self.hc_count * self.hidden_size
    }

    /// Number of rotary dimensions per attention head (`64` for Qwen4-35B-A3B).
    #[must_use]
    #[expect(
        clippy::cast_sign_loss,
        reason = "head_dim is positive and partial_rotary_factor is in (0, 1]"
    )]
    pub fn rotary_dim(&self) -> usize {
        let factor = if self.rope_parameters.partial_rotary_factor > 0.0 {
            self.rope_parameters.partial_rotary_factor
        } else {
            self.partial_rotary_factor
        };
        ((self.head_dim as f64) * factor) as usize
    }

    /// Total linear-attention key width (`linear_num_key_heads * linear_key_head_dim`).
    #[must_use]
    pub const fn linear_key_dim(&self) -> usize {
        self.linear_num_key_heads * self.linear_key_head_dim
    }

    /// Total linear-attention value width (`linear_num_value_heads * linear_value_head_dim`).
    #[must_use]
    pub const fn linear_value_dim(&self) -> usize {
        self.linear_num_value_heads * self.linear_value_head_dim
    }

    /// Total linear-attention QKV conv width (`2 * key_dim + value_dim`).
    #[must_use]
    pub const fn linear_conv_dim(&self) -> usize {
        2 * self.linear_key_dim() + self.linear_value_dim()
    }

    /// PLE embedding output dimension (`ple_embed_dim` or `hidden_size`).
    #[must_use]
    pub fn ple_dim(&self) -> usize {
        self.ple_embed_dim.unwrap_or(self.hidden_size)
    }

    /// Whether 0-indexed `layer_idx` has a PLE module (`ple_layer_ids` is 1-indexed).
    #[must_use]
    pub fn has_ple(&self, layer_idx: usize) -> bool {
        self.ple_layer_ids.contains(&(layer_idx + 1))
    }

    /// Number of full-attention (QSA) layers.
    #[must_use]
    pub fn num_full_attention_layers(&self) -> usize {
        self.layer_types
            .iter()
            .filter(|&&t| t == Qwen4LayerType::FullAttention)
            .count()
    }

    /// Number of linear-attention (Gated DeltaNet) layers.
    #[must_use]
    pub fn num_linear_attention_layers(&self) -> usize {
        self.layer_types
            .iter()
            .filter(|&&t| t == Qwen4LayerType::LinearAttention)
            .count()
    }
}

/// Generic Hugging Face transformer hyperparameters extracted from any `config.json`.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct GenericConfig {
    /// Top-level or nested `model_type` string, if present.
    pub model_type: Option<String>,
    /// Hugging Face `architectures` class names.
    pub architectures: Vec<String>,
    /// Hidden dimension (`hidden_size`).
    pub hidden_size: Option<usize>,
    /// Number of decoder layers (`num_hidden_layers`).
    pub num_hidden_layers: Option<usize>,
    /// Vocabulary size (`vocab_size`).
    pub vocab_size: Option<usize>,
    /// Query attention heads (`num_attention_heads`).
    pub num_attention_heads: Option<usize>,
    /// Key/value attention heads (`num_key_value_heads`).
    pub num_key_value_heads: Option<usize>,
    /// Per-head dimension (`head_dim`).
    pub head_dim: Option<usize>,
    /// Dense FFN or expert intermediate width.
    pub intermediate_size: Option<usize>,
    /// Total routed experts.
    pub num_experts: Option<usize>,
    /// Active experts per token.
    pub num_experts_per_tok: Option<usize>,
    /// Maximum context length.
    pub max_position_embeddings: Option<usize>,
}

#[derive(Deserialize, Default)]
struct RawGenericFields {
    #[serde(default)]
    model_type: Option<String>,
    #[serde(default)]
    architectures: Vec<String>,
    #[serde(default)]
    hidden_size: Option<usize>,
    #[serde(default)]
    num_hidden_layers: Option<usize>,
    #[serde(default)]
    vocab_size: Option<usize>,
    #[serde(default)]
    num_attention_heads: Option<usize>,
    #[serde(default)]
    num_key_value_heads: Option<usize>,
    #[serde(default)]
    head_dim: Option<usize>,
    #[serde(default)]
    intermediate_size: Option<usize>,
    #[serde(default)]
    moe_intermediate_size: Option<usize>,
    #[serde(default)]
    num_experts: Option<usize>,
    #[serde(default)]
    n_routed_experts: Option<usize>,
    #[serde(default)]
    num_local_experts: Option<usize>,
    #[serde(default)]
    num_experts_per_tok: Option<usize>,
    #[serde(default)]
    max_position_embeddings: Option<usize>,
    #[serde(default)]
    model_max_length: Option<usize>,
    #[serde(default)]
    text_config: Option<Box<Self>>,
}

impl GenericConfig {
    fn from_json_str(text: &str) -> anyhow::Result<Self> {
        let top: RawGenericFields = serde_json::from_str(text)?;
        let inner = top.text_config.as_deref();
        let pick = |a: Option<usize>, b: Option<usize>| a.or(b);
        Ok(Self {
            model_type: top
                .model_type
                .or_else(|| inner.and_then(|t| t.model_type.clone())),
            architectures: if top.architectures.is_empty() {
                inner.map_or_else(Vec::new, |t| t.architectures.clone())
            } else {
                top.architectures
            },
            hidden_size: pick(top.hidden_size, inner.and_then(|t| t.hidden_size)),
            num_hidden_layers: pick(
                top.num_hidden_layers,
                inner.and_then(|t| t.num_hidden_layers),
            ),
            vocab_size: pick(top.vocab_size, inner.and_then(|t| t.vocab_size)),
            num_attention_heads: pick(
                top.num_attention_heads,
                inner.and_then(|t| t.num_attention_heads),
            ),
            num_key_value_heads: pick(
                top.num_key_value_heads,
                inner.and_then(|t| t.num_key_value_heads),
            ),
            head_dim: pick(top.head_dim, inner.and_then(|t| t.head_dim)),
            intermediate_size: pick(
                top.moe_intermediate_size.or(top.intermediate_size),
                inner.and_then(|t| t.moe_intermediate_size.or(t.intermediate_size)),
            ),
            num_experts: top
                .num_experts
                .or(top.n_routed_experts)
                .or(top.num_local_experts)
                .or_else(|| {
                    inner.and_then(|t| t.num_experts.or(t.n_routed_experts).or(t.num_local_experts))
                }),
            num_experts_per_tok: pick(
                top.num_experts_per_tok,
                inner.and_then(|t| t.num_experts_per_tok),
            ),
            max_position_embeddings: top
                .max_position_embeddings
                .or(top.model_max_length)
                .or_else(|| inner.and_then(|t| t.max_position_embeddings.or(t.model_max_length))),
        })
    }
}

#[derive(Deserialize)]
struct ArchProbe {
    #[serde(default)]
    model_type: Option<String>,
    #[serde(default)]
    architectures: Vec<String>,
    #[serde(default)]
    text_config: Option<TextConfigProbe>,
}

#[derive(Deserialize)]
struct TextConfigProbe {
    #[serde(default)]
    model_type: Option<String>,
    #[serde(default)]
    loop_config: Option<serde_json::Value>,
}

/// Detects the model architecture from a checkpoint directory or `config.json` path.
pub fn detect_model_arch(path: impl AsRef<Path>) -> anyhow::Result<ModelArch> {
    let config_path = resolve_config_path(path.as_ref());
    let text = fs::read_to_string(&config_path)
        .with_context(|| format!("reading {}", config_path.display()))?;
    detect_model_arch_str(&text).with_context(|| format!("parsing {}", config_path.display()))
}

/// Detects the model architecture from raw `config.json` text.
pub fn detect_model_arch_str(text: &str) -> anyhow::Result<ModelArch> {
    let probe: ArchProbe = serde_json::from_str(text)?;
    let top_type = probe.model_type.as_deref();
    let nested_type = probe
        .text_config
        .as_ref()
        .and_then(|t| t.model_type.as_deref());

    if top_type == Some("qwen4_moe")
        || nested_type == Some("qwen4_moe_text")
        || probe
            .architectures
            .iter()
            .any(|a| a.starts_with("Qwen4Moe"))
    {
        return Ok(ModelArch::Qwen4Moe);
    }

    if top_type.is_some_and(|t| t.starts_with("inkling2"))
        || nested_type.is_some_and(|t| t.starts_with("inkling2"))
        || probe
            .architectures
            .iter()
            .any(|a| a.starts_with("Inkling2"))
        || probe
            .text_config
            .as_ref()
            .is_some_and(|t| t.loop_config.is_some())
    {
        return Ok(ModelArch::Inkling2);
    }

    if top_type == Some("qwen3_moe")
        || nested_type == Some("qwen3_moe")
        || probe
            .architectures
            .iter()
            .any(|a| a.starts_with("Qwen3Moe"))
    {
        return Ok(ModelArch::Qwen3Moe);
    }

    if matches!(top_type, Some("qwen3" | "qwen2"))
        || matches!(nested_type, Some("qwen3" | "qwen2"))
        || probe
            .architectures
            .iter()
            .any(|a| a.starts_with("Qwen3For") || a.starts_with("Qwen2For"))
    {
        return Ok(ModelArch::Qwen3);
    }

    if matches!(top_type, Some("llama" | "mllama"))
        || matches!(nested_type, Some("llama" | "mllama"))
        || probe
            .architectures
            .iter()
            .any(|a| a.starts_with("LlamaFor") || a.starts_with("MllamaFor"))
    {
        return Ok(ModelArch::Llama);
    }

    if matches!(top_type, Some("mistral" | "mixtral"))
        || matches!(nested_type, Some("mistral" | "mixtral"))
        || probe
            .architectures
            .iter()
            .any(|a| a.starts_with("MistralFor") || a.starts_with("MixtralFor"))
    {
        return Ok(ModelArch::Mistral);
    }

    if top_type.is_some_and(|t| t.starts_with("gemma"))
        || nested_type.is_some_and(|t| t.starts_with("gemma"))
        || probe.architectures.iter().any(|a| a.starts_with("Gemma"))
    {
        return Ok(ModelArch::Gemma);
    }

    if top_type.is_some_and(|t| t.starts_with("deepseek"))
        || nested_type.is_some_and(|t| t.starts_with("deepseek"))
        || probe
            .architectures
            .iter()
            .any(|a| a.starts_with("Deepseek"))
    {
        return Ok(ModelArch::DeepSeek);
    }

    Ok(ModelArch::Other)
}

/// Parsed checkpoint configuration across all model architectures recognized by Laminar.
#[derive(Debug, Clone, PartialEq)]
pub enum ModelConfig {
    /// Thinking Machines Lab Inkling 2 Mini.
    Inkling2(Box<TextConfig>),
    /// Alibaba Qwen 4 MoE (`qwen4_moe`).
    Qwen4Moe(Box<Qwen4Config>),
    /// Standard decoder-only GQA dense or MoE transformer.
    Transformer(ModelArch, Box<TransformerConfig>),
    /// Generic Hugging Face checkpoint metadata.
    Other(Box<GenericConfig>),
}

#[derive(Deserialize)]
struct TextConfigWrapper {
    text_config: TextConfig,
}

#[derive(Deserialize)]
struct Qwen4ConfigWrapper {
    text_config: Qwen4Config,
}

fn resolve_config_path(path: &Path) -> std::path::PathBuf {
    if path.is_file() {
        path.to_path_buf()
    } else {
        path.join("config.json")
    }
}

impl ModelConfig {
    /// Loads and parses either a `<model_dir>/config.json` or a direct `config.json` file path.
    pub fn load(path: impl AsRef<Path>) -> anyhow::Result<Self> {
        let config_path = resolve_config_path(path.as_ref());
        let text = fs::read_to_string(&config_path)
            .with_context(|| format!("reading {}", config_path.display()))?;
        Self::from_json_str(&text).with_context(|| format!("parsing {}", config_path.display()))
    }

    /// Parses raw `config.json` text into the matching [`ModelConfig`] variant.
    pub fn from_json_str(text: &str) -> anyhow::Result<Self> {
        match detect_model_arch_str(text)? {
            ModelArch::Inkling2 => {
                let file: TextConfigWrapper = serde_json::from_str(text)?;
                Ok(Self::Inkling2(Box::new(file.text_config)))
            }
            ModelArch::Qwen4Moe => {
                let file: Qwen4ConfigWrapper = serde_json::from_str(text)?;
                file.text_config.validate()?;
                Ok(Self::Qwen4Moe(Box::new(file.text_config)))
            }
            arch @ (ModelArch::Llama
            | ModelArch::Qwen3
            | ModelArch::Qwen3Moe
            | ModelArch::Mistral
            | ModelArch::Gemma) => {
                let cfg = TransformerConfig::from_json_str(text)?;
                Ok(Self::Transformer(arch, Box::new(cfg)))
            }
            ModelArch::DeepSeek | ModelArch::Other => {
                Ok(Self::Other(Box::new(GenericConfig::from_json_str(text)?)))
            }
        }
    }

    /// Architecture family of this configuration.
    #[must_use]
    pub fn arch(&self) -> ModelArch {
        match self {
            Self::Inkling2(_) => ModelArch::Inkling2,
            Self::Qwen4Moe(_) => ModelArch::Qwen4Moe,
            Self::Transformer(arch, _) => *arch,
            Self::Other(g) => {
                if g.model_type
                    .as_deref()
                    .is_some_and(|t| t.starts_with("deepseek"))
                    || g.architectures.iter().any(|a| a.starts_with("Deepseek"))
                {
                    ModelArch::DeepSeek
                } else {
                    ModelArch::Other
                }
            }
        }
    }

    /// Single-line human-readable configuration summary.
    #[must_use]
    pub fn summary_line(&self) -> String {
        match self {
            Self::Inkling2(c) => format!(
                "arch inkling2 | hidden {} | layers {} ({} visits per token) | experts {} top-{} width {} | vocab {}",
                c.hidden_size,
                c.num_hidden_layers,
                c.layer_visits(),
                c.n_routed_experts,
                c.num_experts_per_tok,
                c.intermediate_size,
                c.vocab_size,
            ),
            Self::Qwen4Moe(c) => format!(
                "arch qwen4_moe | hidden {} | layers {} ({} GDN + {} QSA, {}x HC) | experts {} top-{} width {} | vocab {}",
                c.hidden_size,
                c.num_hidden_layers,
                c.num_linear_attention_layers(),
                c.num_full_attention_layers(),
                c.hc_count,
                c.num_experts,
                c.num_experts_per_tok,
                c.moe_intermediate_size,
                c.vocab_size,
            ),
            Self::Transformer(arch, c) => c.summary_line(*arch),
            Self::Other(c) => {
                let mut parts = Vec::new();
                let label = c
                    .model_type
                    .as_deref()
                    .or_else(|| c.architectures.first().map(String::as_str))
                    .unwrap_or("unknown");
                parts.push(format!("arch {label}"));
                if let Some(h) = c.hidden_size {
                    parts.push(format!("hidden {h}"));
                }
                if let Some(l) = c.num_hidden_layers {
                    parts.push(format!("layers {l}"));
                }
                if let (Some(e), Some(k)) = (c.num_experts, c.num_experts_per_tok) {
                    if let Some(w) = c.intermediate_size {
                        parts.push(format!("experts {e} top-{k} width {w}"));
                    } else {
                        parts.push(format!("experts {e} top-{k}"));
                    }
                } else if let Some(w) = c.intermediate_size {
                    parts.push(format!("ffn {w}"));
                }
                if let Some(v) = c.vocab_size {
                    parts.push(format!("vocab {v}"));
                }
                if let Some(ctx) = c.max_position_embeddings {
                    parts.push(format!("max_ctx {ctx}"));
                }
                parts.join(" | ")
            }
        }
    }
}

const fn default_max_pos() -> usize {
    131_072
}

const fn default_qwen4_max_pos() -> usize {
    1_048_576
}

const fn default_rms_norm_eps() -> f32 {
    1e-6
}

const fn default_rope_theta() -> f64 {
    1_000_000.0
}

const fn default_qwen4_rope_theta() -> f64 {
    10_000_000.0
}

const fn default_partial_rotary_factor() -> f64 {
    0.25
}

const fn default_mrope_section() -> [usize; 3] {
    [11, 11, 10]
}

const fn default_true() -> bool {
    true
}

const fn default_ple_conv_kernel_size() -> usize {
    4
}

const fn default_ngram_size() -> usize {
    3
}

const fn default_heads_per_ngram() -> usize {
    8
}

const fn default_ngram_vocab_size_base() -> usize {
    10_000_000
}

const fn default_split_ngram_parts() -> usize {
    128
}

const fn default_ngram_divisible_by() -> usize {
    512
}

const fn default_seed() -> u64 {
    1234
}
