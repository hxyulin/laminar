//! Composable Attention Descriptor IR (`AttentionSpec`).
//!
//! Unifies QK-norm + RoPE + KV cache append (`QkNormKvAppend`), causal/sliding-window GQA
//! attention (`GqaAttn`), FlashDecoding Split-K GQA (`GqaSplitk`), Split-K log-sum-exp reduction
//! (`SplitkReduce`), DSA MQA KV append (`DsaKvAppend`), and sparse top-K MQA attention (`MqaAttn`)
//! along orthogonal axes:
//! - `op`: operation family
//! - `kv_enc`: KV cache storage encoding (`Bf16`, `F16`, `Fp8E4m3`, `Nvfp4`)
//! - `pos_enc`: positional encoding (`None`, `RopeHalfSplit`, `RopeInterleaved`)
//! - `mask`: masking strategy (`Causal`, `SlidingWindow`, `SparseTopK`)
//! - `qk_norm`: QK-RMSNorm mode (`None`, `Weightless`, `Standard`, `OnePlusW`)
//! - `output_gate`: output gating (`None`, `SigmoidGate`)
//! - `batch_mode`: single-slot contiguous vs multi-stream indirect batched (`SingleSlot`, `BatchedIndirect`)
//!
//! Lowers to zero-spill CUDA Tensor Core FlashDecoding (`sm_120a` / `sm_89`) and Apple Silicon
//! Metal 4.0 Neural Accelerator (`#if __METAL_VERSION__ >= 400`, OOB-safe `sTail` partial/ring-wrap
//! tiles, fast-math-safe ALU E2M1 dequant) + MSL 3.1 fallback, while preserving exact C/CUDA/Metal
//! symbol names and parameter ABIs.

use std::collections::BTreeSet;

use anyhow::ensure;
use serde::{Deserialize, Serialize};

use crate::dsl::{
    epilogue_expr::TileParam,
    schedule::{
        KReductionOrder, L2Swizzle, LoadPolicy, MmaInst, OccupancyContract, PdlPolicy, ReduceScope,
        StagingMode, TargetArch, TileSchedule, WarpSpecialize,
    },
    spec::{ArgRole, KernelArgSpec, MemLayout, QuantEncoding},
};

/// Core attention operation family described by [`AttentionSpec`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AttentionOp {
    /// QK-RMSNorm + optional RoPE + KV cache append (`BF16`/`F16`/`FP8`/`NVFP4`).
    QkNormKvAppend,
    /// Fused causal / sliding-window GQA attention producing final output (with optional sigmoid gate).
    GqaAttn,
    /// Split-K FlashDecoding stage-1 producing `(part_o, part_ml)` across KV partitions.
    GqaSplitk,
    /// Split-K FlashDecoding stage-2 log-sum-exp reduction with optional sigmoid output gate.
    SplitkReduce,
    /// Strided MQA single-KV-head append (DeepSeek / Mistral 5 DSA, `BF16` or `NVFP4`).
    DsaKvAppend,
    /// Online sparse top-K / dense causal MQA attention (DeepSeek / Mistral 5 DSA, `BF16` or `NVFP4`).
    MqaAttn,
    /// DFlash-2 weighted QK-RMSNorm + half-split RoPE + optional SWA ring KV append.
    DflashQkNormKvAppend,
    /// DFlash-2 hybrid context-SWA + bidirectional draft-block GQA attention.
    DflashBlockAttn,
    /// DSA lightning indexer causal score computation (`BF16`, `FP8`, or block-32 `INT4`).
    DsaIndexerScores,
    /// DSA lightning indexer K LayerNorm + quantized cache append (block-32 `INT4`).
    DsaIdxKNormAppend,
    /// Exact GPU top-K selection via 32-bit monotonic ordered-float binary search + compaction.
    DsaIndexerTopk,
    /// Causal / sliding-window GQA attention over BF16 KV cache with learned per-head attention
    /// sink logit initialized into online softmax (`m = sinks[q_head], l = 1.0`).
    GqaAttnSink,
    /// In-place interleaved adjacent-pair partial RoPE (forward or conjugate inverse) on
    /// `[rope_offset .. rope_offset + rope_dim]` of `x[n_tokens, n_heads, head_dim]`.
    RopeInterleavedPartial,
    /// Sparse indirect shared-KV (`K == V`) attention with `-1` sentinel skipping and per-head sink.
    SparseKvAttnSink,
    /// Sparse indexer scoring: `scores[t, s] = sum_h relu(dot(q[t, h], k[s])) * weights[t, h]`.
    IndexerScore,
}

impl AttentionOp {
    /// Canonical lowercase `.lam` keyword.
    #[must_use]
    pub const fn keyword(self) -> &'static str {
        match self {
            Self::QkNormKvAppend => "qk_norm_kv_append",
            Self::GqaAttn => "gqa_attn",
            Self::GqaSplitk => "gqa_splitk",
            Self::SplitkReduce => "splitk_reduce",
            Self::DsaKvAppend => "dsa_kv_append",
            Self::MqaAttn => "mqa_attn",
            Self::DflashQkNormKvAppend => "dflash_qk_norm_kv_append",
            Self::DflashBlockAttn => "dflash_block_attn",
            Self::DsaIndexerScores => "dsa_indexer_scores",
            Self::DsaIdxKNormAppend => "dsa_idx_k_norm_append",
            Self::DsaIndexerTopk => "dsa_indexer_topk",
            Self::GqaAttnSink => "gqa_attn_sink",
            Self::RopeInterleavedPartial => "rope_interleaved_partial",
            Self::SparseKvAttnSink => "sparse_kv_attn_sink",
            Self::IndexerScore => "indexer_score",
        }
    }
}

/// Positional encoding mode for [`AttentionSpec`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PosEncKind {
    /// No rotary positional embedding (NoPE).
    #[default]
    None,
    /// Half-split RoPE pairing `(d, d + head_dim / 2)` (Llama / Qwen / Muse Glimmer).
    RopeHalfSplit,
    /// Interleaved RoPE pairing `(2 * d, 2 * d + 1)` (GPT-J / Mistral / DeepSeek).
    RopeInterleaved,
}

impl PosEncKind {
    /// Canonical lowercase `.lam` keyword.
    #[must_use]
    pub const fn keyword(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::RopeHalfSplit => "rope_half_split",
            Self::RopeInterleaved => "rope_interleaved",
        }
    }
}

/// Attention masking strategy for [`AttentionSpec`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AttentionMaskKind {
    /// Full causal attention over `[0, q_pos]`.
    #[default]
    Causal,
    /// Sliding-window causal attention with optional ring-buffer wrapping (`kv_cap`, `is_ring`).
    SlidingWindow,
    /// Sparse top-K index-gathered causal attention (falls back to dense causal when `q_pos < topk`).
    SparseTopK,
}

impl AttentionMaskKind {
    /// Canonical lowercase `.lam` keyword.
    #[must_use]
    pub const fn keyword(self) -> &'static str {
        match self {
            Self::Causal => "causal",
            Self::SlidingWindow => "sliding_window",
            Self::SparseTopK => "sparse_topk",
        }
    }
}

/// Per-head Q/K RMS normalization mode for [`AttentionSpec`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum QkNormKind {
    /// No QK normalization.
    #[default]
    None,
    /// Parameterless unit-variance RMSNorm (`x * rsqrt(mean(x^2) + eps)`).
    Weightless,
    /// Learned-weight RMSNorm (`x * rsqrt(mean(x^2) + eps) * w`).
    Standard,
    /// Centered `(1 + w)` RMSNorm (`x * rsqrt(mean(x^2) + eps) * (1 + w)`).
    OnePlusW,
}

impl QkNormKind {
    /// Canonical lowercase `.lam` keyword.
    #[must_use]
    pub const fn keyword(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Weightless => "weightless",
            Self::Standard => "standard",
            Self::OnePlusW => "one_plus_w",
        }
    }
}

/// Attention output gating mode for [`AttentionSpec`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OutputGateKind {
    /// No output gate.
    #[default]
    None,
    /// Elementwise sigmoid output gate (`out *= sigmoid(gate)` when `use_gate != 0`).
    SigmoidGate,
}

impl OutputGateKind {
    /// Canonical lowercase `.lam` keyword.
    #[must_use]
    pub const fn keyword(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::SigmoidGate => "sigmoid_gate",
        }
    }
}

/// Single-slot vs multi-stream indirect batched addressing for [`AttentionSpec`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AttentionBatchMode {
    /// Single sequence / contiguous prefill-verify batch (`pos = pos0 + t`, `tok_base = 0`).
    #[default]
    SingleSlot,
    /// Multi-stream indirect batch (`pos = pos_ids[b]`, per-slot `slot_kv_stride` or `slot_tok_offsets[b]`).
    BatchedIndirect,
}

impl AttentionBatchMode {
    /// Canonical lowercase `.lam` keyword.
    #[must_use]
    pub const fn keyword(self) -> &'static str {
        match self {
            Self::SingleSlot => "single_slot",
            Self::BatchedIndirect => "batched_indirect",
        }
    }
}

/// Complete composable Attention IR descriptor (`KernelBody::AttentionDesc`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AttentionSpec {
    /// Core attention operation family.
    pub op: AttentionOp,
    /// KV cache storage encoding (`Bf16`, `F16`, `Fp8E4m3`, `Nvfp4`).
    #[serde(default = "default_kv_enc")]
    pub kv_enc: QuantEncoding,
    /// Positional encoding applied in `QkNormKvAppend`.
    #[serde(default)]
    pub pos_enc: PosEncKind,
    /// Causal / sliding-window / sparse top-K masking strategy.
    #[serde(default)]
    pub mask: AttentionMaskKind,
    /// QK-RMSNorm mode (`None`, `Weightless`, `Standard`, `OnePlusW`).
    #[serde(default)]
    pub qk_norm: QkNormKind,
    /// Output gating mode (`None`, `SigmoidGate`).
    #[serde(default)]
    pub output_gate: OutputGateKind,
    /// Single-slot vs multi-stream indirect batched addressing.
    #[serde(default)]
    pub batch_mode: AttentionBatchMode,
    /// Nominal per-head dimension (`128` for GQA, `256` for DSA MQA).
    #[serde(default = "default_head_dim")]
    pub head_dim: usize,
    /// Nominal number of query heads (for cost modeling and static grid sizing).
    #[serde(default = "default_num_q_heads")]
    pub num_q_heads: usize,
    /// Nominal number of KV heads (`1` for MQA, `2` for GQA-16).
    #[serde(default = "default_num_kv_heads")]
    pub num_kv_heads: usize,
    /// Nominal split-K partition count (`1` for non-split ops).
    #[serde(default = "default_num_splits")]
    pub num_splits: usize,
    /// Optional explicit ordered parameter list (empty uses the canonical derived ABI).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub params: Vec<TileParam>,
}

const fn default_kv_enc() -> QuantEncoding {
    QuantEncoding::Bf16
}

const fn default_head_dim() -> usize {
    128
}

const fn default_num_q_heads() -> usize {
    32
}

const fn default_num_kv_heads() -> usize {
    2
}

const fn default_num_splits() -> usize {
    1
}

impl AttentionSpec {
    /// Primary encoding for summary tables and recipe lookup.
    #[must_use]
    pub const fn primary_encoding(&self) -> QuantEncoding {
        self.kv_enc
    }

    /// Output storage encoding for Metal/runtime harnesses.
    #[must_use]
    pub const fn output_encoding(&self) -> QuantEncoding {
        match self.op {
            AttentionOp::GqaSplitk | AttentionOp::DsaIndexerScores | AttentionOp::IndexerScore => {
                QuantEncoding::F32
            }
            AttentionOp::DsaIndexerTopk => QuantEncoding::U32,
            AttentionOp::QkNormKvAppend
            | AttentionOp::DsaKvAppend
            | AttentionOp::DflashQkNormKvAppend
            | AttentionOp::DsaIdxKNormAppend => self.kv_enc,
            AttentionOp::GqaAttn
            | AttentionOp::SplitkReduce
            | AttentionOp::MqaAttn
            | AttentionOp::DflashBlockAttn
            | AttentionOp::GqaAttnSink
            | AttentionOp::RopeInterleavedPartial
            | AttentionOp::SparseKvAttnSink => QuantEncoding::Bf16,
        }
    }

    /// Returns the ordered CUDA/Metal ABI parameter list for this descriptor.
    #[expect(
        clippy::too_many_lines,
        reason = "Derives exact canonical parameter ABIs across all AttentionOp x kv_enc x batch_mode combinations."
    )]
    #[must_use]
    pub fn full_cuda_params(&self) -> Vec<TileParam> {
        if !self.params.is_empty() {
            return self.params.clone();
        }
        let buf = |name: &str, role: ArgRole, encoding: QuantEncoding, read_only: bool| {
            TileParam::Buffer {
                name: name.to_owned(),
                role,
                encoding,
                read_only,
                layout: MemLayout::RowMajor,
                shape: None,
            }
        };
        let scl = |name: &str, encoding: QuantEncoding| TileParam::Scalar {
            name: name.to_owned(),
            encoding,
        };
        let is_batched = self.batch_mode == AttentionBatchMode::BatchedIndirect;
        let has_qk_weights = matches!(self.qk_norm, QkNormKind::Standard | QkNormKind::OnePlusW);

        match self.op {
            AttentionOp::QkNormKvAppend => {
                let mut params = vec![
                    buf("q", ArgRole::State, QuantEncoding::Bf16, false),
                    buf("k", ArgRole::State, QuantEncoding::Bf16, false),
                    buf("v", ArgRole::ActivationIn, QuantEncoding::Bf16, true),
                ];
                if has_qk_weights {
                    params.push(buf(
                        "q_norm_w",
                        ArgRole::ReadOnlyWeight,
                        QuantEncoding::Bf16,
                        true,
                    ));
                    params.push(buf(
                        "k_norm_w",
                        ArgRole::ReadOnlyWeight,
                        QuantEncoding::Bf16,
                        true,
                    ));
                }
                if self.kv_enc == QuantEncoding::Nvfp4 {
                    params.push(buf("kv_k_u8", ArgRole::Output, QuantEncoding::U8, false));
                    params.push(buf("kv_k_sc", ArgRole::Output, QuantEncoding::U8, false));
                    params.push(buf("kv_v_u8", ArgRole::Output, QuantEncoding::U8, false));
                    params.push(buf("kv_v_sc", ArgRole::Output, QuantEncoding::U8, false));
                    if is_batched {
                        params.push(buf("pos_ids", ArgRole::Metadata, QuantEncoding::U32, true));
                        params.push(buf(
                            "slot_tok_offsets",
                            ArgRole::Metadata,
                            QuantEncoding::U32,
                            true,
                        ));
                        params.push(scl("batch", QuantEncoding::U32));
                    } else {
                        params.push(scl("pos0", QuantEncoding::U32));
                        params.push(scl("n_toks", QuantEncoding::U32));
                    }
                    params.push(scl("n_q", QuantEncoding::U32));
                    params.push(scl("n_kv", QuantEncoding::U32));
                    params.push(scl("head_dim", QuantEncoding::U32));
                    params.push(scl("eps", QuantEncoding::F32));
                } else {
                    let kv_ty = if self.kv_enc == QuantEncoding::Fp8E4m3 {
                        QuantEncoding::U8
                    } else {
                        self.kv_enc
                    };
                    params.push(buf("kv_k", ArgRole::Output, kv_ty, false));
                    params.push(buf("kv_v", ArgRole::Output, kv_ty, false));
                    if is_batched {
                        params.push(buf("pos_ids", ArgRole::Metadata, QuantEncoding::U32, true));
                        params.push(scl("batch", QuantEncoding::U32));
                    } else {
                        params.push(scl("pos0", QuantEncoding::U32));
                        params.push(scl("n_toks", QuantEncoding::U32));
                    }
                    params.push(scl("n_q", QuantEncoding::U32));
                    params.push(scl("n_kv", QuantEncoding::U32));
                    params.push(scl("head_dim", QuantEncoding::U32));
                    params.push(scl("eps", QuantEncoding::F32));
                    params.push(scl("rope_theta", QuantEncoding::F32));
                    params.push(scl("use_rope", QuantEncoding::U32));
                    params.push(scl("kv_cap", QuantEncoding::U32));
                    params.push(scl("is_ring", QuantEncoding::U32));
                    if is_batched {
                        params.push(scl("slot_kv_stride", QuantEncoding::U32));
                    }
                }
                params
            }
            AttentionOp::GqaAttn => {
                let kv_ty = if self.kv_enc == QuantEncoding::Fp8E4m3 {
                    QuantEncoding::U8
                } else {
                    self.kv_enc
                };
                let mut params = vec![
                    buf("q", ArgRole::ActivationIn, QuantEncoding::Bf16, true),
                    buf("kv_k", ArgRole::ActivationIn, kv_ty, true),
                    buf("kv_v", ArgRole::ActivationIn, kv_ty, true),
                    buf("gate", ArgRole::ActivationIn, QuantEncoding::Bf16, true),
                    buf("out_y", ArgRole::Output, QuantEncoding::Bf16, false),
                ];
                if is_batched {
                    params.push(buf("pos_ids", ArgRole::Metadata, QuantEncoding::U32, true));
                    params.push(scl("batch", QuantEncoding::U32));
                } else {
                    params.push(scl("pos0", QuantEncoding::U32));
                    params.push(scl("n_toks", QuantEncoding::U32));
                }
                params.push(scl("n_q", QuantEncoding::U32));
                params.push(scl("n_kv", QuantEncoding::U32));
                params.push(scl("head_dim", QuantEncoding::U32));
                params.push(scl("scale", QuantEncoding::F32));
                params.push(scl("window", QuantEncoding::U32));
                params.push(scl("kv_cap", QuantEncoding::U32));
                params.push(scl("is_ring", QuantEncoding::U32));
                params.push(scl("use_gate", QuantEncoding::U32));
                if is_batched {
                    params.push(scl("slot_kv_stride", QuantEncoding::U32));
                }
                params
            }
            AttentionOp::GqaSplitk => {
                let mut params = vec![buf("q", ArgRole::ActivationIn, QuantEncoding::Bf16, true)];
                if self.kv_enc == QuantEncoding::Nvfp4 {
                    params.push(buf(
                        "kv_k_u8",
                        ArgRole::ActivationIn,
                        QuantEncoding::U8,
                        true,
                    ));
                    params.push(buf(
                        "kv_k_sc",
                        ArgRole::ActivationIn,
                        QuantEncoding::U8,
                        true,
                    ));
                    params.push(buf(
                        "kv_v_u8",
                        ArgRole::ActivationIn,
                        QuantEncoding::U8,
                        true,
                    ));
                    params.push(buf(
                        "kv_v_sc",
                        ArgRole::ActivationIn,
                        QuantEncoding::U8,
                        true,
                    ));
                    params.push(buf("part_o", ArgRole::Output, QuantEncoding::F32, false));
                    params.push(buf("part_ml", ArgRole::Output, QuantEncoding::F32, false));
                    if is_batched {
                        params.push(buf("pos_ids", ArgRole::Metadata, QuantEncoding::U32, true));
                        params.push(buf(
                            "slot_tok_offsets",
                            ArgRole::Metadata,
                            QuantEncoding::U32,
                            true,
                        ));
                        params.push(scl("batch", QuantEncoding::U32));
                    } else {
                        params.push(scl("pos0", QuantEncoding::U32));
                        params.push(scl("n_toks", QuantEncoding::U32));
                    }
                    params.push(scl("n_q", QuantEncoding::U32));
                    params.push(scl("n_kv", QuantEncoding::U32));
                    params.push(scl("head_dim", QuantEncoding::U32));
                    params.push(scl("scale", QuantEncoding::F32));
                    params.push(scl("n_splits", QuantEncoding::U32));
                } else {
                    let kv_ty = if self.kv_enc == QuantEncoding::Fp8E4m3 {
                        QuantEncoding::U8
                    } else {
                        self.kv_enc
                    };
                    params.push(buf("kv_k", ArgRole::ActivationIn, kv_ty, true));
                    params.push(buf("kv_v", ArgRole::ActivationIn, kv_ty, true));
                    params.push(buf("part_o", ArgRole::Output, QuantEncoding::F32, false));
                    params.push(buf("part_ml", ArgRole::Output, QuantEncoding::F32, false));
                    if is_batched {
                        params.push(buf("pos_ids", ArgRole::Metadata, QuantEncoding::U32, true));
                        params.push(scl("batch", QuantEncoding::U32));
                    } else {
                        params.push(scl("pos0", QuantEncoding::U32));
                        params.push(scl("n_toks", QuantEncoding::U32));
                    }
                    params.push(scl("n_q", QuantEncoding::U32));
                    params.push(scl("n_kv", QuantEncoding::U32));
                    params.push(scl("head_dim", QuantEncoding::U32));
                    params.push(scl("scale", QuantEncoding::F32));
                    params.push(scl("window", QuantEncoding::U32));
                    params.push(scl("kv_cap", QuantEncoding::U32));
                    params.push(scl("is_ring", QuantEncoding::U32));
                    params.push(scl("n_splits", QuantEncoding::U32));
                    if is_batched {
                        params.push(scl("slot_kv_stride", QuantEncoding::U32));
                    }
                }
                params
            }
            AttentionOp::SplitkReduce => vec![
                buf("part_o", ArgRole::ActivationIn, QuantEncoding::F32, true),
                buf("part_ml", ArgRole::ActivationIn, QuantEncoding::F32, true),
                buf("gate", ArgRole::ActivationIn, QuantEncoding::Bf16, true),
                buf("out_y", ArgRole::Output, QuantEncoding::Bf16, false),
                scl("n_toks", QuantEncoding::U32),
                scl("n_q", QuantEncoding::U32),
                scl("head_dim", QuantEncoding::U32),
                scl("n_splits", QuantEncoding::U32),
                scl("use_gate", QuantEncoding::U32),
            ],
            AttentionOp::DsaKvAppend => {
                let mut params = vec![buf("qkv", ArgRole::ActivationIn, QuantEncoding::Bf16, true)];
                if self.kv_enc == QuantEncoding::Nvfp4 {
                    params.push(buf("k_q", ArgRole::State, QuantEncoding::U8, false));
                    params.push(buf("k_s", ArgRole::State, QuantEncoding::F16, false));
                    params.push(buf("v_q", ArgRole::State, QuantEncoding::U8, false));
                    params.push(buf("v_s", ArgRole::State, QuantEncoding::F16, false));
                } else {
                    params.push(buf("k_cache", ArgRole::State, self.kv_enc, false));
                    params.push(buf("v_cache", ArgRole::State, self.kv_enc, false));
                }
                params.push(scl("num_tokens", QuantEncoding::U32));
                params.push(scl("start_pos", QuantEncoding::U32));
                params.push(scl("head_dim", QuantEncoding::U32));
                params.push(scl("qkv_stride", QuantEncoding::U32));
                params.push(scl("k_offset", QuantEncoding::U32));
                params.push(scl("v_offset", QuantEncoding::U32));
                params
            }
            AttentionOp::MqaAttn => {
                let mut params = vec![buf("qkv", ArgRole::ActivationIn, QuantEncoding::Bf16, true)];
                if self.kv_enc == QuantEncoding::Nvfp4 {
                    params.push(buf("k_q", ArgRole::ActivationIn, QuantEncoding::U8, true));
                    params.push(buf("k_s", ArgRole::ActivationIn, QuantEncoding::F16, true));
                    params.push(buf("v_q", ArgRole::ActivationIn, QuantEncoding::U8, true));
                    params.push(buf("v_s", ArgRole::ActivationIn, QuantEncoding::F16, true));
                } else {
                    params.push(buf("k_cache", ArgRole::ActivationIn, self.kv_enc, true));
                    params.push(buf("v_cache", ArgRole::ActivationIn, self.kv_enc, true));
                }
                params.push(buf(
                    "topk_indices",
                    ArgRole::Metadata,
                    QuantEncoding::U32,
                    true,
                ));
                params.push(buf("out", ArgRole::Output, QuantEncoding::Bf16, false));
                params.push(scl("num_tokens", QuantEncoding::U32));
                params.push(scl("start_pos", QuantEncoding::U32));
                params.push(scl("n_heads", QuantEncoding::U32));
                params.push(scl("head_dim", QuantEncoding::U32));
                params.push(scl("qkv_stride", QuantEncoding::U32));
                params.push(scl("topk", QuantEncoding::U32));
                params.push(scl("scale", QuantEncoding::F32));
                params
            }
            AttentionOp::DflashQkNormKvAppend => vec![
                buf("q", ArgRole::State, QuantEncoding::Bf16, false),
                buf("k", ArgRole::State, QuantEncoding::Bf16, false),
                buf("v", ArgRole::ActivationIn, QuantEncoding::Bf16, true),
                buf(
                    "q_norm_w",
                    ArgRole::ReadOnlyWeight,
                    QuantEncoding::Bf16,
                    true,
                ),
                buf(
                    "k_norm_w",
                    ArgRole::ReadOnlyWeight,
                    QuantEncoding::Bf16,
                    true,
                ),
                buf("kv_k", ArgRole::Output, QuantEncoding::Bf16, false),
                buf("kv_v", ArgRole::Output, QuantEncoding::Bf16, false),
                scl("pos0", QuantEncoding::U32),
                scl("n_toks", QuantEncoding::U32),
                scl("n_q", QuantEncoding::U32),
                scl("n_kv", QuantEncoding::U32),
                scl("head_dim", QuantEncoding::U32),
                scl("eps", QuantEncoding::F32),
                scl("rope_theta", QuantEncoding::F32),
                scl("kv_cap", QuantEncoding::U32),
                scl("do_q", QuantEncoding::U32),
                scl("write_kv", QuantEncoding::U32),
            ],
            AttentionOp::DflashBlockAttn => vec![
                buf("q", ArgRole::ActivationIn, QuantEncoding::Bf16, true),
                buf("k_blk", ArgRole::ActivationIn, QuantEncoding::Bf16, true),
                buf("v_blk", ArgRole::ActivationIn, QuantEncoding::Bf16, true),
                buf("kv_k", ArgRole::ActivationIn, QuantEncoding::Bf16, true),
                buf("kv_v", ArgRole::ActivationIn, QuantEncoding::Bf16, true),
                buf("out_y", ArgRole::Output, QuantEncoding::Bf16, false),
                scl("ctx_len", QuantEncoding::U32),
                scl("blk_len", QuantEncoding::U32),
                scl("n_q", QuantEncoding::U32),
                scl("n_kv", QuantEncoding::U32),
                scl("head_dim", QuantEncoding::U32),
                scl("scale", QuantEncoding::F32),
                scl("window", QuantEncoding::U32),
                scl("kv_cap", QuantEncoding::U32),
            ],
            AttentionOp::DsaIndexerScores => {
                let mut params = vec![
                    buf("q_idx", ArgRole::ActivationIn, QuantEncoding::Bf16, true),
                    buf("kw", ArgRole::ActivationIn, QuantEncoding::Bf16, true),
                ];
                match self.kv_enc {
                    QuantEncoding::Fp8E4m3 => {
                        params.push(buf(
                            "idx_k_q",
                            ArgRole::ActivationIn,
                            QuantEncoding::U8,
                            true,
                        ));
                        params.push(buf(
                            "idx_k_s",
                            ArgRole::ActivationIn,
                            QuantEncoding::F32,
                            true,
                        ));
                    }
                    QuantEncoding::Int4G32 => {
                        params.push(buf(
                            "idx_k_q",
                            ArgRole::ActivationIn,
                            QuantEncoding::U8,
                            true,
                        ));
                        params.push(buf(
                            "idx_k_s",
                            ArgRole::ActivationIn,
                            QuantEncoding::F16,
                            true,
                        ));
                    }
                    _ => {
                        params.push(buf("idx_k_cache", ArgRole::ActivationIn, self.kv_enc, true));
                    }
                }
                params.push(buf("scores", ArgRole::Output, QuantEncoding::F32, false));
                params.push(scl("num_tokens", QuantEncoding::U32));
                params.push(scl("start_pos", QuantEncoding::U32));
                params.push(scl("idx_heads", QuantEncoding::U32));
                params.push(scl("idx_dim", QuantEncoding::U32));
                params.push(scl("kw_stride", QuantEncoding::U32));
                params.push(scl("score_stride", QuantEncoding::U32));
                params.push(scl("weights_scale", QuantEncoding::F32));
                params
            }
            AttentionOp::DsaIdxKNormAppend => vec![
                buf("kw", ArgRole::ActivationIn, QuantEncoding::Bf16, true),
                buf(
                    "k_norm_w",
                    ArgRole::ReadOnlyWeight,
                    QuantEncoding::Bf16,
                    true,
                ),
                buf(
                    "k_norm_b",
                    ArgRole::ReadOnlyWeight,
                    QuantEncoding::Bf16,
                    true,
                ),
                buf("idx_k_q", ArgRole::State, QuantEncoding::U8, false),
                buf("idx_k_s", ArgRole::State, QuantEncoding::F16, false),
                scl("num_tokens", QuantEncoding::U32),
                scl("start_pos", QuantEncoding::U32),
                scl("idx_dim", QuantEncoding::U32),
                scl("kw_stride", QuantEncoding::U32),
                scl("eps", QuantEncoding::F32),
            ],
            AttentionOp::DsaIndexerTopk => vec![
                buf("scores", ArgRole::ActivationIn, QuantEncoding::F32, true),
                buf("topk_indices", ArgRole::Output, QuantEncoding::U32, false),
                scl("num_tokens", QuantEncoding::U32),
                scl("start_pos", QuantEncoding::U32),
                scl("topk", QuantEncoding::U32),
                scl("score_stride", QuantEncoding::U32),
            ],
            AttentionOp::GqaAttnSink => vec![
                buf("q", ArgRole::ActivationIn, QuantEncoding::Bf16, true),
                buf("k_cache", ArgRole::State, self.kv_enc, true),
                buf("v_cache", ArgRole::State, self.kv_enc, true),
                buf("sinks", ArgRole::ReadOnlyWeight, QuantEncoding::F32, true),
                buf("out", ArgRole::Output, QuantEncoding::Bf16, false),
                scl("pos0", QuantEncoding::U32),
                scl("n_toks", QuantEncoding::U32),
                scl("n_q_heads", QuantEncoding::U32),
                scl("n_kv_heads", QuantEncoding::U32),
                scl("head_dim", QuantEncoding::U32),
                scl("kv_cap", QuantEncoding::U32),
                scl("window", QuantEncoding::U32),
                scl("is_ring", QuantEncoding::U32),
                scl("scale", QuantEncoding::F32),
                scl("softcap", QuantEncoding::F32),
            ],
            AttentionOp::RopeInterleavedPartial => vec![
                buf("x", ArgRole::State, QuantEncoding::Bf16, false),
                buf(
                    "cos_table",
                    ArgRole::ReadOnlyWeight,
                    QuantEncoding::F32,
                    true,
                ),
                buf(
                    "sin_table",
                    ArgRole::ReadOnlyWeight,
                    QuantEncoding::F32,
                    true,
                ),
                buf("pos_ids", ArgRole::Metadata, QuantEncoding::U32, true),
                scl("n_tokens", QuantEncoding::U32),
                scl("n_heads", QuantEncoding::U32),
                scl("head_dim", QuantEncoding::U32),
                scl("rope_offset", QuantEncoding::U32),
                scl("rope_dim", QuantEncoding::U32),
                scl("inverse", QuantEncoding::U32),
            ],
            AttentionOp::SparseKvAttnSink => {
                if self.kv_enc == QuantEncoding::Nvfp4 {
                    vec![
                        buf("q", ArgRole::ActivationIn, QuantEncoding::Bf16, true),
                        buf("kv_q", ArgRole::ActivationIn, QuantEncoding::U8, true),
                        buf("kv_s", ArgRole::ActivationIn, QuantEncoding::U8, true),
                        buf("topk_idxs", ArgRole::Metadata, QuantEncoding::I32, true),
                        buf(
                            "attn_sink",
                            ArgRole::ReadOnlyWeight,
                            QuantEncoding::F32,
                            true,
                        ),
                        buf("out", ArgRole::Output, QuantEncoding::Bf16, false),
                        scl("n_tokens", QuantEncoding::U32),
                        scl("n_heads", QuantEncoding::U32),
                        scl("head_dim", QuantEncoding::U32),
                        scl("kv_len", QuantEncoding::U32),
                        scl("max_k", QuantEncoding::U32),
                        scl("softmax_scale", QuantEncoding::F32),
                    ]
                } else {
                    vec![
                        buf("q", ArgRole::ActivationIn, QuantEncoding::Bf16, true),
                        buf("kv", ArgRole::ActivationIn, self.kv_enc, true),
                        buf("topk_idxs", ArgRole::Metadata, QuantEncoding::I32, true),
                        buf(
                            "attn_sink",
                            ArgRole::ReadOnlyWeight,
                            QuantEncoding::F32,
                            true,
                        ),
                        buf("out", ArgRole::Output, QuantEncoding::Bf16, false),
                        scl("n_tokens", QuantEncoding::U32),
                        scl("n_heads", QuantEncoding::U32),
                        scl("head_dim", QuantEncoding::U32),
                        scl("kv_len", QuantEncoding::U32),
                        scl("max_k", QuantEncoding::U32),
                        scl("softmax_scale", QuantEncoding::F32),
                    ]
                }
            }
            AttentionOp::IndexerScore => vec![
                buf("q", ArgRole::ActivationIn, QuantEncoding::Bf16, true),
                buf("k", ArgRole::ActivationIn, QuantEncoding::Bf16, true),
                buf("weights", ArgRole::ActivationIn, QuantEncoding::F32, true),
                buf("scores_out", ArgRole::Output, QuantEncoding::F32, false),
                scl("n_tokens", QuantEncoding::U32),
                scl("n_heads", QuantEncoding::U32),
                scl("head_dim", QuantEncoding::U32),
                scl("kv_len", QuantEncoding::U32),
            ],
        }
    }

    /// Converts the canonical parameter list into `(args, scalars, param_is_arg)` for `codegen_rust`
    /// and `typecheck`.
    #[must_use]
    pub fn to_cuda_abi(&self) -> (Vec<KernelArgSpec>, Vec<(String, String)>, Vec<bool>) {
        crate::dsl::abi::KernelAbi::from_tile_params(&self.full_cuda_params()).to_cuda_abi_legacy()
    }

    /// Returns read-only parameter names safe ahead of `pdl_wait()`.
    #[must_use]
    pub fn read_only_param_names(&self) -> BTreeSet<String> {
        let mut out = BTreeSet::new();
        for p in self.full_cuda_params() {
            if let TileParam::Buffer { name, role, .. } = p
                && role.safe_before_pdl_wait()
            {
                out.insert(name);
            }
        }
        out
    }

    /// Estimates CTA shared / threadgroup memory footprint in bytes (CUDA default).
    #[must_use]
    pub const fn estimated_smem_bytes(&self) -> usize {
        match self.op {
            AttentionOp::QkNormKvAppend => {
                if matches!(self.kv_enc, QuantEncoding::Nvfp4) {
                    (4 + 128 + 128) * 4
                } else {
                    2 * 4
                }
            }
            AttentionOp::GqaAttn | AttentionOp::DflashBlockAttn => {
                4 * 2 * 256 * 16 + 2 * 4 * 16 * 4
            }
            AttentionOp::GqaSplitk => {
                if matches!(self.kv_enc, QuantEncoding::Nvfp4) {
                    4 * 2 * 256 * 16 + 2 * 4 * 16 * 4
                } else {
                    0
                }
            }
            AttentionOp::SplitkReduce
            | AttentionOp::DsaKvAppend
            | AttentionOp::DsaIndexerScores
            | AttentionOp::RopeInterleavedPartial => 0,
            AttentionOp::DflashQkNormKvAppend => 2 * 4,
            AttentionOp::DsaIdxKNormAppend => 4 * 4,
            AttentionOp::DsaIndexerTopk => 9 * 4,
            AttentionOp::MqaAttn => 4 * 256 * 4 + 32,
            AttentionOp::GqaAttnSink => (256 * 2 + 8) * 4,
            AttentionOp::SparseKvAttnSink => 4 * 1024 * 4 + 48,
            AttentionOp::IndexerScore => 128 * 4,
        }
    }

    /// Architecture-aware shared / threadgroup memory estimate (respects Metal's 32 KB TG limit).
    #[must_use]
    pub const fn estimated_smem_bytes_for_arch(&self, arch: TargetArch) -> usize {
        if matches!(arch, TargetArch::WebGpu | TargetArch::WebGl2) {
            return match self.op {
                AttentionOp::GqaAttn | AttentionOp::GqaSplitk | AttentionOp::DflashBlockAttn => {
                    4 * 1024
                }
                _ => 0,
            };
        }
        if matches!(arch, TargetArch::Metal) {
            return match self.op {
                AttentionOp::QkNormKvAppend => {
                    if matches!(self.kv_enc, QuantEncoding::Nvfp4) {
                        (4 + 128 + 128) * 4
                    } else {
                        2 * 4
                    }
                }
                AttentionOp::GqaAttn => match self.batch_mode {
                    AttentionBatchMode::SingleSlot => 23_808,
                    AttentionBatchMode::BatchedIndirect => 4 * 8 * 128 * 4 + 2 * 4 * 16 * 4,
                },
                AttentionOp::GqaSplitk => match (self.kv_enc, self.batch_mode) {
                    (_, AttentionBatchMode::SingleSlot) => 64 * 128 * 2,
                    (QuantEncoding::Nvfp4, AttentionBatchMode::BatchedIndirect) => 2 * 16 * 128 * 2,
                    (_, AttentionBatchMode::BatchedIndirect) => 0,
                },
                AttentionOp::SplitkReduce => 256 * 4,
                AttentionOp::DsaKvAppend
                | AttentionOp::DflashBlockAttn
                | AttentionOp::DsaIndexerScores
                | AttentionOp::RopeInterleavedPartial => 0,
                AttentionOp::DflashQkNormKvAppend => 2 * 4,
                AttentionOp::DsaIdxKNormAppend => 4 * 4,
                AttentionOp::DsaIndexerTopk => 9 * 4,
                AttentionOp::MqaAttn => 4 * 256 * 4 + 32,
                AttentionOp::GqaAttnSink => (256 * 2 + 8) * 4,
                AttentionOp::SparseKvAttnSink => 4 * 1024 * 4 + 48,
                AttentionOp::IndexerScore => 128 * 4,
            };
        }
        self.estimated_smem_bytes()
    }

    /// Default [`TileSchedule`] matching the exact block/tile geometry of this attention op.
    #[must_use]
    pub const fn default_schedule(&self) -> TileSchedule {
        let (threads, tile_n, tile_k, unroll) = match self.op {
            AttentionOp::QkNormKvAppend => {
                if matches!(self.kv_enc, QuantEncoding::Nvfp4) {
                    (128, 1, 128, 1)
                } else {
                    (64, 1, 64, 1)
                }
            }
            AttentionOp::DflashQkNormKvAppend | AttentionOp::RopeInterleavedPartial => {
                (64, 1, 64, 1)
            }
            AttentionOp::GqaAttn
            | AttentionOp::GqaSplitk
            | AttentionOp::SplitkReduce
            | AttentionOp::DflashBlockAttn
            | AttentionOp::DsaIdxKNormAppend
            | AttentionOp::GqaAttnSink
            | AttentionOp::SparseKvAttnSink
            | AttentionOp::IndexerScore => (128, 1, 128, 1),
            AttentionOp::DsaIndexerScores => (128, 1, 128, 4),
            AttentionOp::DsaIndexerTopk => (256, 1, 256, 1),
            AttentionOp::DsaKvAppend => {
                if matches!(self.kv_enc, QuantEncoding::Nvfp4) {
                    (32, 1, 256, 1)
                } else {
                    (256, 1, 256, 1)
                }
            }
            AttentionOp::MqaAttn => (128, 256, 64, 4),
        };
        TileSchedule {
            block_threads: threads,
            rows_per_warp: 1,
            tile_m: 1,
            tile_n,
            tile_k,
            split_k: 1,
            vec_bytes: 16,
            unroll,
            load_policy: LoadPolicy::CachedCa,
            stages: 1,
            preload_stages: 0,
            reduce_scope: ReduceScope::Warp,
            mma: MmaInst::None,
            pdl: PdlPolicy::disabled(),
            occupancy: OccupancyContract {
                min_blocks_per_sm: 2,
                max_registers: None,
                max_spills: 0,
                max_dynamic_smem: 0,
                smem_carveout: None,
            },
            staging: StagingMode::Smem,
            l2_swizzle: L2Swizzle::None,
            k_reduce: KReductionOrder::Default,
            warp_spec: WarpSpecialize::None,
            transforms: Vec::new(),
        }
    }

    /// Validates all orthogonal axes and dimension invariants of this [`AttentionSpec`].
    pub fn validate(&self) -> anyhow::Result<()> {
        ensure!(
            matches!(
                self.kv_enc,
                QuantEncoding::Bf16
                    | QuantEncoding::F16
                    | QuantEncoding::Fp8E4m3
                    | QuantEncoding::Int8
                    | QuantEncoding::Nvfp4
                    | QuantEncoding::Int4G32
            ),
            "attention_desc `kv_enc` ({}) must be one of bf16, f16, fp8_e4m3, int8, nvfp4, int4_g32",
            self.kv_enc
        );
        let requires_block16 = !matches!(self.op, AttentionOp::SplitkReduce)
            && matches!(self.kv_enc, QuantEncoding::Nvfp4 | QuantEncoding::Int4G32);
        if requires_block16 {
            ensure!(
                self.head_dim > 0 && self.head_dim.is_multiple_of(16),
                "attention_desc `head_dim` ({}) must be a positive multiple of 16 for {} KV cache",
                self.head_dim,
                self.kv_enc
            );
        } else {
            ensure!(
                self.head_dim > 0,
                "attention_desc `head_dim` ({}) must be positive",
                self.head_dim
            );
        }
        ensure!(
            self.num_q_heads > 0 && self.num_kv_heads > 0,
            "attention_desc `num_q_heads` ({}) and `num_kv_heads` ({}) must be positive",
            self.num_q_heads,
            self.num_kv_heads
        );
        ensure!(
            self.num_q_heads.is_multiple_of(self.num_kv_heads),
            "attention_desc `num_q_heads` ({}) must be divisible by `num_kv_heads` ({})",
            self.num_q_heads,
            self.num_kv_heads
        );
        ensure!(
            self.num_splits >= 1,
            "attention_desc `num_splits` ({}) must be >= 1",
            self.num_splits
        );
        if matches!(self.op, AttentionOp::GqaAttn) {
            ensure!(
                self.kv_enc != QuantEncoding::Nvfp4,
                "attention_desc `gqa_attn` with `kv_enc = nvfp4` should use `gqa_splitk` + `splitk_reduce`"
            );
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        dsl::{
            KernelBody, KernelBuilder, KernelProgram, STDLIB_CORE_SUBMODULE_SOURCES, TargetArch,
            canonical_core_programs, embedded_stdlib_vfs_lookup,
        },
        lang::{format_lam_module, parse_lam_module_unresolved, parse_lam_module_with_imports_vfs},
    };

    #[cfg_attr(
        not(all(
            feature = "backend-cuda",
            feature = "backend-metal",
            feature = "backend-vulkan"
        )),
        ignore = "requires backend-cuda, backend-metal, backend-vulkan"
    )]
    #[test]
    fn canonical_core_attn_all_13_kernels_are_declarative_attention_desc_and_roundtrip() {
        let root_src = include_str!("../../../../stdlib/core/mod.lam");
        let root_parsed =
            parse_lam_module_unresolved(root_src, Some("stdlib/core/mod.lam")).expect("parse mod");
        assert_eq!(
            format_lam_module(&root_parsed),
            root_src,
            "stdlib/core/mod.lam must be canonically formatted"
        );
        for &(sub_path, sub_src) in STDLIB_CORE_SUBMODULE_SOURCES {
            let sub_parsed = parse_lam_module_unresolved(sub_src, Some(sub_path))
                .unwrap_or_else(|e| panic!("parse {sub_path}: {e}"));
            assert_eq!(
                format_lam_module(&sub_parsed),
                sub_src,
                "stdlib/{sub_path} must be canonically formatted"
            );
        }
        let all_progs = parse_lam_module_with_imports_vfs(
            "stdlib/core/mod.lam",
            embedded_stdlib_vfs_lookup,
            &[],
        )
        .expect("parse core/mod.lam with imports")
        .kernels;
        let progs: Vec<_> = all_progs
            .into_iter()
            .filter(|p| {
                matches!(p.body, KernelBody::AttentionDesc(_))
                    || p.name.contains("attn")
                    || p.name.contains("rope")
                    || p.name.contains("qk_norm")
            })
            .collect();
        assert!(
            progs.len() >= 13,
            "expected >= 13 canonical attention/rope kernels in stdlib/core/mod.lam, got {}",
            progs.len()
        );

        for prog in &progs {
            for arch in [
                TargetArch::CudaSm120a,
                TargetArch::CudaSm89,
                TargetArch::Metal,
                TargetArch::VulkanCoopMat,
            ] {
                let adapted = prog.adapted_for(arch);
                let emitted = adapted
                    .emit(arch)
                    .unwrap_or_else(|e| panic!("emit {} for {arch}: {e:#}", prog.name));
                if matches!(arch, TargetArch::VulkanCoopMat) {
                    assert!(emitted.source.contains("void main()"));
                } else {
                    assert!(
                        emitted.source.contains(&prog.name),
                        "emitted {arch} source missing exact symbol {}",
                        prog.name
                    );
                }
            }
        }

        // Verify Metal 4 NA FlashAttention, OOB-safe sTail, and fast-math-safe E2M1 decoder are preserved.
        let core = canonical_core_programs();
        let metal_bundle =
            crate::dsl::emit_metal_bundle(&core).expect("emit canonical core Metal bundle");
        assert!(metal_bundle.contains("#if __METAL_VERSION__ >= 400"));
        assert!(metal_bundle.contains("threadgroup uint4 sTailRaw[2 * 16 * 16]"));
        assert!(metal_bundle.contains("threadgroup bfloat* sTail = (threadgroup bfloat*)sTailRaw"));
        assert!(metal_bundle.contains("threadgroup bfloat sTail[4 * 16 * 128]"));
        assert!(metal_bundle.contains("::e2m1_u16_to_h4"));
        assert!(metal_bundle.contains("unpack32_nvfp4_to_half4_alu"));
    }

    #[cfg_attr(
        not(all(feature = "backend-cuda", feature = "backend-metal")),
        ignore = "requires backend-cuda, backend-metal"
    )]
    #[test]
    fn attention_spec_orthogonal_axes_roundtrip_and_emit_cuda_metal() {
        let specs = [
            AttentionSpec {
                op: AttentionOp::QkNormKvAppend,
                kv_enc: QuantEncoding::F16,
                pos_enc: PosEncKind::RopeInterleaved,
                mask: AttentionMaskKind::SlidingWindow,
                qk_norm: QkNormKind::Standard,
                output_gate: OutputGateKind::None,
                batch_mode: AttentionBatchMode::SingleSlot,
                head_dim: 128,
                num_q_heads: 32,
                num_kv_heads: 4,
                num_splits: 1,
                params: Vec::new(),
            },
            AttentionSpec {
                op: AttentionOp::QkNormKvAppend,
                kv_enc: QuantEncoding::Fp8E4m3,
                pos_enc: PosEncKind::RopeHalfSplit,
                mask: AttentionMaskKind::Causal,
                qk_norm: QkNormKind::OnePlusW,
                output_gate: OutputGateKind::None,
                batch_mode: AttentionBatchMode::BatchedIndirect,
                head_dim: 128,
                num_q_heads: 32,
                num_kv_heads: 2,
                num_splits: 1,
                params: Vec::new(),
            },
            AttentionSpec {
                op: AttentionOp::GqaAttn,
                kv_enc: QuantEncoding::Fp8E4m3,
                pos_enc: PosEncKind::None,
                mask: AttentionMaskKind::SlidingWindow,
                qk_norm: QkNormKind::None,
                output_gate: OutputGateKind::SigmoidGate,
                batch_mode: AttentionBatchMode::SingleSlot,
                head_dim: 128,
                num_q_heads: 32,
                num_kv_heads: 2,
                num_splits: 1,
                params: Vec::new(),
            },
            AttentionSpec {
                op: AttentionOp::GqaSplitk,
                kv_enc: QuantEncoding::F16,
                pos_enc: PosEncKind::None,
                mask: AttentionMaskKind::Causal,
                qk_norm: QkNormKind::None,
                output_gate: OutputGateKind::None,
                batch_mode: AttentionBatchMode::BatchedIndirect,
                head_dim: 128,
                num_q_heads: 32,
                num_kv_heads: 2,
                num_splits: 4,
                params: Vec::new(),
            },
        ];

        for (i, spec) in specs.into_iter().enumerate() {
            let prog = KernelBuilder::attention_desc(format!("test_attn_{i}"), spec).build();
            let lam = prog.to_lam();
            let parsed = KernelProgram::from_lam(&lam).unwrap_or_else(|e| {
                panic!("round-trip parse failed for test_attn_{i}: {e}\n{lam}")
            });
            assert_eq!(prog, parsed);
            for arch in [
                TargetArch::CudaSm120a,
                TargetArch::CudaSm89,
                TargetArch::Metal,
            ] {
                let emitted = prog
                    .adapted_for(arch)
                    .emit(arch)
                    .unwrap_or_else(|e| panic!("emit test_attn_{i} for {arch}: {e:#}"));
                assert!(emitted.source.contains(&format!("test_attn_{i}")));
            }
        }
    }
}
