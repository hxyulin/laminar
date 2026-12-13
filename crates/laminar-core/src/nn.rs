//! Composable high-level neural network modules built purely over [`crate::tensor::Graph`]
//! and [`crate::tensor::Tensor`].
//!
//! Every module traces directly into canonical [`crate::graph::ModelGraph`] operators so
//! inference fusion (`Add+RmsNorm`, `Q+K+V` horizontal packing, `Gate+Up+SiLU`), QLoRA
//! frozen-base autodiff, activation checkpointing, and multi-backend lowering work
//! automatically without hand-written IR plumbing.

use serde::{Deserialize, Serialize};

use crate::{
    graph::{DType, Dim},
    tensor::{Graph, Tensor},
};

/// Configuration for injecting Low-Rank Adaptation (`LoRA` / `QLoRA`) adapters into linear layers.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LoraConfig {
    /// Low-rank bottleneck dimension `r` (e.g. `8`, `16`, `32`).
    pub rank: usize,
    /// Scaling numerator `alpha` (effective multiplier is `alpha / rank`).
    pub alpha: f32,
    /// Storage dtype of trainable `lora_a` and `lora_b` matrices (typically `Bf16` or `F32`).
    pub adapter_dtype: DType,
    /// Optional target projection name suffixes (e.g. `["q_proj", "v_proj"]`). Empty applies to all.
    pub target_modules: Vec<String>,
}

impl LoraConfig {
    /// Creates a standard `LoRA` config with `alpha = 2 * rank` and `Bf16` adapters.
    #[must_use]
    pub fn rank(r: usize) -> Self {
        Self {
            rank: r.max(1),
            alpha: (r.max(1) * 2) as f32,
            adapter_dtype: DType::Bf16,
            target_modules: Vec::new(),
        }
    }

    /// Overrides the `alpha` scaling factor.
    #[must_use]
    pub const fn alpha(mut self, alpha: f32) -> Self {
        self.alpha = alpha;
        self
    }

    /// Overrides the adapter parameter dtype (`Bf16`, `F16`, `F32`).
    #[must_use]
    pub const fn adapter_dtype(mut self, dtype: DType) -> Self {
        self.adapter_dtype = dtype;
        self
    }

    /// Restricts LoRA injection to projections whose name ends with one of `targets`.
    #[must_use]
    pub fn targets<I, S>(mut self, targets: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.target_modules = targets.into_iter().map(Into::into).collect();
        self
    }

    /// Returns `true` if `proj_name` should receive a LoRA adapter under this config.
    #[must_use]
    pub fn matches(&self, proj_name: &str) -> bool {
        if self.target_modules.is_empty() {
            return true;
        }
        self.target_modules
            .iter()
            .any(|t| proj_name == t || proj_name.ends_with(t))
    }

    /// Effective adapter scaling `alpha / rank`.
    #[must_use]
    pub fn scale(&self) -> f32 {
        self.alpha / (self.rank.max(1) as f32)
    }
}

/// RMSNorm layer (`x / rms(x) * weight` or `x / rms(x) * (1 + weight)`).
#[derive(Debug, Clone)]
pub struct RmsNorm {
    /// Norm scale weight `[hidden_size]`.
    pub weight: Tensor,
    /// Variance stabilization epsilon.
    pub eps: f32,
    /// Uses `(1 + w)` offset when `true` (Qwen 3.5/4, Gemma 2/3).
    pub one_plus_weight: bool,
}

impl RmsNorm {
    /// Declares a new [`RmsNorm`] module under `graph` with parameter `<name>.weight`.
    #[must_use]
    pub fn new(
        graph: &Graph,
        name: &str,
        hidden_size: usize,
        eps: f32,
        one_plus_weight: bool,
        dtype: DType,
    ) -> Self {
        let scope = graph.scope(name);
        let weight = scope.param("weight", [Dim::Const(hidden_size)], dtype);
        Self {
            weight,
            eps,
            one_plus_weight,
        }
    }

    /// Marks the norm weight as trainable.
    #[must_use]
    pub fn trainable(mut self) -> Self {
        self.weight = self.weight.trainable();
        self
    }

    /// Applies RMSNorm to `x`.
    #[must_use]
    pub fn forward(&self, x: &Tensor) -> Tensor {
        x.rms_norm_ex(&self.weight, self.eps, self.one_plus_weight)
    }
}

/// Dense linear projection `y = x @ W^T` (`W: [out_features, in_features]`).
#[derive(Debug, Clone)]
pub struct Linear {
    /// Weight matrix `[out_features, in_features]`.
    pub weight: Tensor,
}

impl Linear {
    /// Declares a new frozen [`Linear`] module under `graph` with parameter `<name>.weight`.
    #[must_use]
    pub fn new(
        graph: &Graph,
        name: &str,
        in_features: usize,
        out_features: usize,
        weight_dtype: DType,
    ) -> Self {
        let scope = graph.scope(name);
        let weight = scope.param(
            "weight",
            [Dim::Const(out_features), Dim::Const(in_features)],
            weight_dtype,
        );
        Self { weight }
    }

    /// Marks the linear weight as trainable (`requires_grad = true`).
    #[must_use]
    pub fn trainable(mut self) -> Self {
        self.weight = self.weight.trainable();
        self
    }

    /// Applies the linear projection to `x`.
    #[must_use]
    pub fn forward(&self, x: &Tensor) -> Tensor {
        x.linear(&self.weight)
    }
}

/// Quantized or dense base [`Linear`] augmented with trainable low-rank `LoRA` / `QLoRA` adapters:
///
/// `y = x @ W_base^T + (alpha / r) * ((x @ A^T) @ B^T)`
///
/// where `W_base` is frozen (e.g. `DType::Int4`, `DType::Nvfp4`, `DType::Fp8E4m3`, or `DType::Bf16`)
/// and `A: [r, in]`, `B: [out, r]` are trainable (`requires_grad = true`).
#[derive(Debug, Clone)]
pub struct LoRALinear {
    /// Frozen base weight `[out_features, in_features]`.
    pub base: Tensor,
    /// Trainable down-projection adapter `[rank, in_features]`.
    pub lora_a: Tensor,
    /// Trainable up-projection adapter `[out_features, rank]`.
    pub lora_b: Tensor,
    /// Effective scaling factor `alpha / rank`.
    pub scale: f32,
}

impl LoRALinear {
    /// Declares a new [`LoRALinear`] under `graph` with frozen `base` and trainable `lora_a`/`lora_b`.
    #[must_use]
    pub fn new(
        graph: &Graph,
        name: &str,
        in_features: usize,
        out_features: usize,
        base_dtype: DType,
        lora: &LoraConfig,
    ) -> Self {
        let scope = graph.scope(name);
        let base = scope
            .param(
                "weight",
                [Dim::Const(out_features), Dim::Const(in_features)],
                base_dtype,
            )
            .frozen();
        let lora_a = scope.trainable_param(
            "lora_a.weight",
            [Dim::Const(lora.rank), Dim::Const(in_features)],
            lora.adapter_dtype,
        );
        let lora_b = scope.trainable_param(
            "lora_b.weight",
            [Dim::Const(out_features), Dim::Const(lora.rank)],
            lora.adapter_dtype,
        );
        Self {
            base,
            lora_a,
            lora_b,
            scale: lora.scale(),
        }
    }

    /// Applies `x @ base^T + scale * ((x @ lora_a^T) @ lora_b^T)`.
    #[must_use]
    pub fn forward(&self, x: &Tensor) -> Tensor {
        let base_out = x.linear(&self.base);
        let adapter = x
            .linear(&self.lora_a)
            .linear(&self.lora_b)
            .scale(self.scale);
        base_out + adapter
    }
}

/// Linear projection that may optionally wrap a frozen base weight with LoRA adapters.
#[derive(Debug, Clone)]
pub enum MaybeLoraLinear {
    /// Plain linear projection.
    Dense(Linear),
    /// Frozen base + trainable LoRA adapters.
    Lora(LoRALinear),
}

impl MaybeLoraLinear {
    /// Builds either a [`LoRALinear`] (if `lora` matches `name`) or a plain [`Linear`].
    #[must_use]
    pub fn new(
        graph: &Graph,
        name: &str,
        in_features: usize,
        out_features: usize,
        weight_dtype: DType,
        lora: Option<&LoraConfig>,
    ) -> Self {
        if let Some(cfg) = lora
            && cfg.matches(name)
        {
            Self::Lora(LoRALinear::new(
                graph,
                name,
                in_features,
                out_features,
                weight_dtype,
                cfg,
            ))
        } else {
            Self::Dense(Linear::new(
                graph,
                name,
                in_features,
                out_features,
                weight_dtype,
            ))
        }
    }

    /// Marks dense weights trainable (no-op for [`Self::Lora`] where adapters are already trainable).
    #[must_use]
    pub fn trainable_if_dense(self) -> Self {
        match self {
            Self::Dense(l) => Self::Dense(l.trainable()),
            Self::Lora(l) => Self::Lora(l),
        }
    }

    /// Applies the projection to `x`.
    #[must_use]
    pub fn forward(&self, x: &Tensor) -> Tensor {
        match self {
            Self::Dense(l) => l.forward(x),
            Self::Lora(l) => l.forward(x),
        }
    }
}

/// SwiGLU feed-forward MLP (`down_proj(silu(gate_proj(x)) * up_proj(x))`).
#[derive(Debug, Clone)]
pub struct SwiGluMlp {
    /// Gate projection `[intermediate, hidden]`.
    pub gate_proj: MaybeLoraLinear,
    /// Up projection `[intermediate, hidden]`.
    pub up_proj: MaybeLoraLinear,
    /// Down projection `[hidden, intermediate]`.
    pub down_proj: MaybeLoraLinear,
}

impl SwiGluMlp {
    /// Declares a new [`SwiGluMlp`] module under `graph`.
    #[must_use]
    pub fn new(
        graph: &Graph,
        name: &str,
        hidden_size: usize,
        intermediate_size: usize,
        weight_dtype: DType,
    ) -> Self {
        Self::with_lora(
            graph,
            name,
            hidden_size,
            intermediate_size,
            weight_dtype,
            None,
        )
    }

    /// Declares a new [`SwiGluMlp`] with optional LoRA adapters.
    #[must_use]
    pub fn with_lora(
        graph: &Graph,
        name: &str,
        hidden_size: usize,
        intermediate_size: usize,
        weight_dtype: DType,
        lora: Option<&LoraConfig>,
    ) -> Self {
        let scope = graph.scope(name);
        Self {
            gate_proj: MaybeLoraLinear::new(
                &scope,
                "gate_proj",
                hidden_size,
                intermediate_size,
                weight_dtype,
                lora,
            ),
            up_proj: MaybeLoraLinear::new(
                &scope,
                "up_proj",
                hidden_size,
                intermediate_size,
                weight_dtype,
                lora,
            ),
            down_proj: MaybeLoraLinear::new(
                &scope,
                "down_proj",
                intermediate_size,
                hidden_size,
                weight_dtype,
                lora,
            ),
        }
    }

    /// Marks all dense projections trainable (full fine-tuning).
    #[must_use]
    pub fn trainable(mut self) -> Self {
        self.gate_proj = self.gate_proj.trainable_if_dense();
        self.up_proj = self.up_proj.trainable_if_dense();
        self.down_proj = self.down_proj.trainable_if_dense();
        self
    }

    /// Computes `down_proj(silu(gate_proj(x)) * up_proj(x))`.
    #[must_use]
    pub fn forward(&self, x: &Tensor) -> Tensor {
        let gate = self.gate_proj.forward(x);
        let up = self.up_proj.forward(x);
        self.down_proj.forward(&gate.silu_mul(&up))
    }
}

/// Grouped-query causal self-attention block with RoPE (`Q/K/V -> RoPE -> SDPA -> O`).
#[derive(Debug, Clone)]
pub struct GqaAttention {
    /// Query projection `[num_q_heads * head_dim, hidden]`.
    pub q_proj: MaybeLoraLinear,
    /// Key projection `[num_kv_heads * head_dim, hidden]`.
    pub k_proj: MaybeLoraLinear,
    /// Value projection `[num_kv_heads * head_dim, hidden]`.
    pub v_proj: MaybeLoraLinear,
    /// Output projection `[hidden, num_q_heads * head_dim]`.
    pub o_proj: MaybeLoraLinear,
    /// Query head count.
    pub num_q_heads: usize,
    /// KV head count.
    pub num_kv_heads: usize,
    /// Per-head dimension.
    pub head_dim: usize,
    /// RoPE base frequency.
    pub rope_theta: f64,
    /// Causal mask toggle.
    pub causal: bool,
    /// Optional sliding-window size.
    pub sliding_window: Option<usize>,
}

impl GqaAttention {
    /// Declares a new [`GqaAttention`] module under `graph`.
    #[expect(
        clippy::too_many_arguments,
        reason = "explicit architectural dimensions for grouped-query attention"
    )]
    #[must_use]
    pub fn new(
        graph: &Graph,
        name: &str,
        hidden_size: usize,
        num_q_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        rope_theta: f64,
        weight_dtype: DType,
        lora: Option<&LoraConfig>,
    ) -> Self {
        let scope = graph.scope(name);
        let q_dim = num_q_heads * head_dim;
        let kv_dim = num_kv_heads * head_dim;
        Self {
            q_proj: MaybeLoraLinear::new(&scope, "q_proj", hidden_size, q_dim, weight_dtype, lora),
            k_proj: MaybeLoraLinear::new(&scope, "k_proj", hidden_size, kv_dim, weight_dtype, lora),
            v_proj: MaybeLoraLinear::new(&scope, "v_proj", hidden_size, kv_dim, weight_dtype, lora),
            o_proj: MaybeLoraLinear::new(&scope, "o_proj", q_dim, hidden_size, weight_dtype, lora),
            num_q_heads,
            num_kv_heads,
            head_dim,
            rope_theta,
            causal: true,
            sliding_window: None,
        }
    }

    /// Marks all dense projections trainable.
    #[must_use]
    pub fn trainable(mut self) -> Self {
        self.q_proj = self.q_proj.trainable_if_dense();
        self.k_proj = self.k_proj.trainable_if_dense();
        self.v_proj = self.v_proj.trainable_if_dense();
        self.o_proj = self.o_proj.trainable_if_dense();
        self
    }

    /// Executes `Q/K/V -> RoPE -> SDPA -> O`.
    #[must_use]
    pub fn forward(&self, x: &Tensor) -> Tensor {
        let q = self.q_proj.forward(x);
        let k = self.k_proj.forward(x);
        let v = self.v_proj.forward(x);
        let (q_rot, k_rot) = q.rope(&k, self.head_dim, self.rope_theta, None);
        let attn = q_rot.sdpa(
            &k_rot,
            &v,
            self.num_q_heads,
            self.num_kv_heads,
            self.head_dim,
            self.causal,
            self.sliding_window,
            None,
        );
        self.o_proj.forward(&attn)
    }
}

/// Configuration for a complete pre-norm [`TransformerBlock`].
#[derive(Debug, Clone)]
pub struct TransformerBlockConfig {
    /// Model hidden dimension.
    pub hidden_size: usize,
    /// SwiGLU MLP intermediate dimension.
    pub intermediate_size: usize,
    /// Query attention head count.
    pub num_q_heads: usize,
    /// KV attention head count.
    pub num_kv_heads: usize,
    /// Per-head dimension.
    pub head_dim: usize,
    /// RMSNorm epsilon.
    pub rms_norm_eps: f32,
    /// Whether RMSNorm uses `(1 + w)` offset.
    pub one_plus_weight: bool,
    /// RoPE base frequency.
    pub rope_theta: f64,
    /// Linear weight storage dtype (`Bf16`, `Fp8E4m3`, `Nvfp4`, `Int4`, `F32`).
    pub weight_dtype: DType,
    /// Activation & norm weight dtype (`Bf16`, `F16`, `F32`).
    pub act_dtype: DType,
    /// Optional LoRA / QLoRA adapter config.
    pub lora: Option<LoraConfig>,
}

/// Standard pre-norm Transformer decoder block (`RmsNorm -> GqaAttention -> Add -> RmsNorm -> SwiGluMlp -> Add`).
#[derive(Debug, Clone)]
pub struct TransformerBlock {
    /// Pre-attention RMSNorm.
    pub input_layernorm: RmsNorm,
    /// Grouped-query self-attention.
    pub self_attn: GqaAttention,
    /// Pre-MLP RMSNorm.
    pub post_attention_layernorm: RmsNorm,
    /// SwiGLU feed-forward network.
    pub mlp: SwiGluMlp,
}

impl TransformerBlock {
    /// Declares a new [`TransformerBlock`] under `graph` (typically a `layer_scope`).
    #[must_use]
    pub fn new(graph: &Graph, cfg: &TransformerBlockConfig) -> Self {
        Self {
            input_layernorm: RmsNorm::new(
                graph,
                "input_layernorm",
                cfg.hidden_size,
                cfg.rms_norm_eps,
                cfg.one_plus_weight,
                cfg.act_dtype,
            ),
            self_attn: GqaAttention::new(
                graph,
                "self_attn",
                cfg.hidden_size,
                cfg.num_q_heads,
                cfg.num_kv_heads,
                cfg.head_dim,
                cfg.rope_theta,
                cfg.weight_dtype,
                cfg.lora.as_ref(),
            ),
            post_attention_layernorm: RmsNorm::new(
                graph,
                "post_attention_layernorm",
                cfg.hidden_size,
                cfg.rms_norm_eps,
                cfg.one_plus_weight,
                cfg.act_dtype,
            ),
            mlp: SwiGluMlp::with_lora(
                graph,
                "mlp",
                cfg.hidden_size,
                cfg.intermediate_size,
                cfg.weight_dtype,
                cfg.lora.as_ref(),
            ),
        }
    }

    /// Marks all non-LoRA parameters in this block trainable (full fine-tuning).
    #[must_use]
    pub fn trainable(mut self) -> Self {
        self.input_layernorm = self.input_layernorm.trainable();
        self.self_attn = self.self_attn.trainable();
        self.post_attention_layernorm = self.post_attention_layernorm.trainable();
        self.mlp = self.mlp.trainable();
        self
    }

    /// Runs pre-norm attention + residual + pre-norm SwiGLU MLP + residual.
    #[must_use]
    pub fn forward(&self, x: &Tensor) -> Tensor {
        let h = x.add_tensor(&self.self_attn.forward(&self.input_layernorm.forward(x)));
        h.add_tensor(&self.mlp.forward(&self.post_attention_layernorm.forward(&h)))
    }
}
