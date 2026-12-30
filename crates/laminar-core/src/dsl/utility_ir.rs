//! Composable Decoder Utility & Activation Quantization Descriptor IR (`UtilitySpec`).
//!
//! Model-agnostic declarative IR for common LLM decoder utility & dynamic quantization ops:
//! - `EmbedQuant`: quantized embedding table lookup (NVFP4 E2M1 + FP8 E4M3 block-16 scales +
//!   global scale) with optional weightless RMSNorm
//! - `Argmax`: vectorized `float4` GPU greedy argmax with deterministic lowest-index tie-breaking
//! - `QuantActNvfp4`: on-the-fly BF16 -> Four-Over-Six NVFP4 activation quantizer (Blackwell
//!   `cvt.rn.satfinite.e2m1x2.f32` + Ada software fallback)
//! - `QuantActFp8E4m3`: per-row dynamic FP8 E4M3 activation quantizer (`scale = max(|x|)/240.0`)

use std::{collections::BTreeSet, error::Error, fmt};

use serde::{Deserialize, Serialize};

use crate::dsl::{
    epilogue_expr::TileParam,
    schedule::{
        KReductionOrder, L2Swizzle, LoadPolicy, MmaInst, OccupancyContract, PdlPolicy, ReduceScope,
        StagingMode, TargetArch, TileSchedule, WarpSpecialize,
    },
    spec::{ArgRole, KernelArgSpec, MemLayout, QuantEncoding},
};

/// Utility / quantization operation family described by [`UtilitySpec`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UtilityOp {
    /// ModelOpt W4A16 NVFP4 embedding lookup with optional weightless RMSNorm.
    EmbedQuant,
    /// Vectorized GPU greedy argmax over `[n_rows, vocab]` FP32 logits.
    Argmax,
    /// On-the-fly BF16 -> Four-Over-Six NVFP4 activation quantizer for W4A4 TC GEMM.
    QuantActNvfp4,
    /// Per-row dynamic FP8 E4M3 activation quantizer for W4A8 TC GEMM.
    QuantActFp8E4m3,
    /// Per-row symmetric INT8 activation quantizer (`[-127, 127]` + per-row F32 scale).
    QuantActInt8,
    /// Wide residual stream embedding lookup initializing all `num_streams` FP32 streams.
    EmbedWideInit,
    /// Per-row FP8 E4M3 GEMV (single-row SMEM-staged or small-batch 1..=8 rows).
    GemvFp8,
    /// Multi-segment native INT8 `dp4a` GEMV (1-row fused quant, multi-row, or LM-head argmax).
    LinearInt8Dp4a,
    /// Multi-token Mamba-2 strided causal depthwise Conv1D + SiLU with in-place F32 `conv_state`.
    Mamba2Conv1dSilu,
    /// Multi-token Mamba-2 grouped SSD state-space scan (`g = h / (n_heads / n_groups)`) with in-place F32 `ssm_state`.
    Mamba2SsdScan,
    /// Multi-token Mamba-2 gated per-group RMSNorm (`norm_before_gate = false`: `RMSNorm(y * silu(z)) * w`).
    MambaRmsnormGated,
    /// Attention-over-Residuals (`AttnRes`): RMSNorm(states) · q -> softmax -> weighted sum over K stacked states.
    AttnResMix,
    /// Multi-stream Hyper-Connections (`mHC`): doubly-stochastic SxS residual stream mixing + branch injection.
    MhcMix,
    /// General causal depthwise short Conv1d over rolling shift state with optional bias and SiLU.
    Conv1dShort,
    /// Generic Gated Delta-Rule / KDA / GDN linear-attention recurrence (scalar or per-key-dim vector decay).
    DeltaRuleStep,
    /// Dynamic per-token mHC Sinkhorn projection (`mixes -> pre, post, doubly-stochastic comb`).
    MhcSinkhorn,
    /// Dynamic per-token mHC stream pre-contraction (`y[t, d] = sum_j pre[t, j] * x[t, j, d]`).
    MhcPre,
    /// Dynamic per-token mHC stream post-update (`out[t, k, d] = post[t, k] * branch[t, d] + sum_j comb[t, j, k] * residual[t, j, d]`).
    MhcPost,
    /// Multi-stream gated residual injection (`out[t, s, d] = h[t, s, d] + gate(h, key, qk_weight) * value[t, d]`).
    GatedStreamInject,
    /// Block-32x32 FP8 E4M3 + UE8M0 W8A16 GEMV/GEMM (`y[m, n] = sum_k x[m, k] * fp8(w[n, k]) * 2^(scale[n/32, k/32] - 127)`).
    GemmFp8B32Ue8m0,
    /// Zero-host-sync GPU top-K selection (`K <= 512`) over FP32 scores `[n_rows, score_stride]`,
    /// sorted ascending by index with `index_offset` added and `-1` padding for masked (`-inf`/NaN) slots.
    TopkF32I32,
    /// Model-native block-16 NVFP4 (E2M1 nibbles + FP8 E4M3 scales with `amax = max(amax, 6 * 2^-9)`) packer from BF16 `[n_rows, dim]`.
    QuantPackNvfp4B16,
    /// Fast row-wise symmetric INT8 weight `[n, k]` + per-row F32 scale `[n]` x BF16 `x[m, k]` -> FP32 `y[m, n]` (with optional `out_mul` and `softcap`).
    GemvInt8RowwiseF32,
    /// GPU NVFP4 -> AbsVQ-4D-256 (`96 B / 256w` + `f16` scales) quantizer via `H_256` FWHT + `GRID=9, CD=2` codebook search.
    QuantNvfp4ToAbsvq4d256,
    /// GPU NVFP4 -> AbsVQ-8D-4096 (`80 B / 256w` + `f16` scales) quantizer via `H_256` FWHT + `GRID=9, CD=2` codebook search.
    QuantNvfp4ToAbsvq4096,
    /// GPU NVFP4 -> AbsVQ-8D-256 (`64 B / 256w` + `f16` scales) quantizer via `H_256` FWHT + `GRID=9, CD=2` codebook search.
    QuantNvfp4ToAbsvq8d256,
    /// GPU NVFP4 -> AbsVQ-8D-16 (`48 B / 256w` + `f16` scales) quantizer via `H_256` FWHT + `GRID=9, CD=2` codebook search.
    QuantNvfp4ToAbsvq8d16,
    /// GPU Hybrid LDLQ NVFP4 expert slab dequant (+ optional `active_list` compaction) + `H_256` FWHT -> `f32 w_rot[rows, in_dim]`.
    LdlqDequantFwht256Nvfp4,
    /// GPU Hybrid LDLQ Block-4 `AbsVQ-4D-256` chunk encoder (`96 B / 256w` + `f16` scales, optional `r_cross` & `e_orig_out`).
    LdlqChunkAbsvq4d256,
    /// GPU Hybrid LDLQ Block-8 `AbsVQ-8D-4096` chunk encoder (`80 B / 256w` + `f16` scales, FP16 Tensor Core `m16n8k8`).
    LdlqChunkAbsvq4096,
    /// GPU Hybrid LDLQ Block-8 `AbsVQ-8D-256` chunk encoder (`64 B / 256w` + `f16` scales, FP16 Tensor Core `m16n8k8`).
    LdlqChunkAbsvq8d256,
    /// GPU Hybrid LDLQ Block-8 `AbsVQ-8D-16` chunk encoder (`48 B / 256w` + `f16` scales, FP16 Tensor Core `m16n8k8`).
    LdlqChunkAbsvq8d16,
    /// GPU Hybrid LDLQ 64-state QTIP V=2 (`K=3`, `48 B / 256w`, `1.5625 bpw` + `f16` scales) Per-State Viterbi-LDLQ chunk encoder.
    LdlqChunkQtipV2K3,
    /// GPU Hybrid LDLQ 64-state QTIP V=2 (`K=4`, `64 B / 256w`, `2.0625 bpw` + `f16` scales) Per-State Viterbi-LDLQ chunk encoder.
    LdlqChunkQtipV2K4,
    /// GPU Hybrid LDLQ 64-state QTIP V=2 (`K=5`, `80 B / 256w`, `2.5625 bpw` + `f16` scales) Per-State Viterbi-LDLQ chunk encoder.
    LdlqChunkQtipV2K5,
    /// GPU Hybrid LDLQ 64-state QTIP V=2 (`K=6`, `96 B / 256w`, `3.0625 bpw` + `f16` scales) Per-State Viterbi-LDLQ chunk encoder.
    LdlqChunkQtipV2K6,
    /// GPU Hybrid LDLQ 64-state QTIP V=2 (`K=7`, `112 B / 256w`, `3.5625 bpw` + `f16` scales) Per-State Viterbi-LDLQ chunk encoder.
    LdlqChunkQtipV2K7,
    /// GPU Hybrid LDLQ 1,024-state T16 Lookup-Free INT8 Trellis (`K=2`, `32 B / 256w`, `1.0625 bpw` + `f16` scales) chunk encoder.
    LdlqChunkT16K2,
    /// GPU Hybrid LDLQ 1,024-state T16 Lookup-Free INT8 Trellis (`K=3`, `48 B / 256w`, `1.5625 bpw` + `f16` scales) chunk encoder.
    LdlqChunkT16K3,
    /// GPU Hybrid LDLQ 1,024-state T16 Lookup-Free INT8 Trellis (`K=4`, `64 B / 256w`, `2.0625 bpw` + `f16` scales) chunk encoder.
    LdlqChunkT16K4,
    /// GPU Hybrid LDLQ 1,024-state T16 Lookup-Free INT8 Trellis (`K=5`, `80 B / 256w`, `2.5625 bpw` + `f16` scales) chunk encoder.
    LdlqChunkT16K5,
    /// GPU Hybrid LDLQ 1,024-state T16 Lookup-Free INT8 Trellis (`K=6`, `96 B / 256w`, `3.0625 bpw` + `f16` scales) chunk encoder.
    LdlqChunkT16K6,
    /// GPU Hybrid LDLQ 1,024-state T16 Lookup-Free INT8 Trellis (`K=7`, `112 B / 256w`, `3.5625 bpw` + `f16` scales) chunk encoder.
    LdlqChunkT16K7,
    /// GPU Hybrid LDLQ 1,024-state T16 Lookup-Free INT8 Trellis (`K=8`, `128 B / 256w`, `4.0625 bpw` + `f16` scales) chunk encoder.
    LdlqChunkT16K8,
    /// GPU Hybrid LDLQ 4,096-state T16 `S=12` Gaussian INT8 Trellis (`K=2`, `32 B / 256w`) persistent chunk encoder.
    LdlqChunkT16S12K2,
    /// GPU Hybrid LDLQ 4,096-state T16 `S=12` Gaussian INT8 Trellis (`K=3`, `48 B / 256w`) persistent chunk encoder.
    LdlqChunkT16S12K3,
    /// GPU Hybrid LDLQ 4,096-state T16 `S=12` Gaussian INT8 Trellis (`K=4`, `64 B / 256w`) persistent chunk encoder.
    LdlqChunkT16S12K4,
    /// Batched in-place 256x256 lower-triangular Cholesky (`L_256`, 1 CTA/block, zero strict upper triangle).
    LdlqBatchedChol256F32,
    /// Per-expert T16 (`K in 2..=8`) Data-Free output-gain statistics accumulator (`[sum_w2, sum_qw]` in `f64`).
    LdlqT16GainStats,
    /// GPU Hybrid LDLQ cross-chunk SGEMM `r_cross[0..rows, 0..b0] += e_orig[0..rows, 0..256] @ l_off[256, 0..b0]`.
    LdlqCrossChunkGemmF32,
    /// Batched 256-point normalized Fast Walsh-Hadamard Transform (`BF16 -> F32`, 1 warp per 256-chunk).
    Fwht256Bf16ToF32,
    /// Batched 256-point normalized Fast Walsh-Hadamard Transform (`BF16 -> BF16`, 1 warp per 256-chunk).
    Fwht256Bf16,
}

impl UtilityOp {
    /// Encodings that the operation needs for its input and output, if they are fixed.
    #[must_use]
    pub const fn required_encodings(self) -> (Option<QuantEncoding>, Option<QuantEncoding>) {
        const BF16: Option<QuantEncoding> = Some(QuantEncoding::Bf16);
        const F32: Option<QuantEncoding> = Some(QuantEncoding::F32);
        match self {
            Self::EmbedQuant => (None, BF16),
            Self::Argmax => (F32, None),
            Self::TopkF32I32 => (F32, Some(QuantEncoding::I32)),
            Self::QuantActNvfp4
            | Self::QuantActFp8E4m3
            | Self::QuantActInt8
            | Self::QuantPackNvfp4B16 => (BF16, None),
            Self::EmbedWideInit | Self::GemvInt8RowwiseF32 | Self::Fwht256Bf16ToF32 => (BF16, F32),
            Self::MhcSinkhorn => (F32, F32),
            Self::Mamba2Conv1dSilu
            | Self::Mamba2SsdScan
            | Self::MambaRmsnormGated
            | Self::AttnResMix
            | Self::MhcMix
            | Self::Conv1dShort
            | Self::DeltaRuleStep
            | Self::MhcPre
            | Self::MhcPost
            | Self::GatedStreamInject
            | Self::GemmFp8B32Ue8m0
            | Self::Fwht256Bf16 => (BF16, BF16),
            Self::GemvFp8
            | Self::LinearInt8Dp4a
            | Self::QuantNvfp4ToAbsvq4d256
            | Self::QuantNvfp4ToAbsvq4096
            | Self::QuantNvfp4ToAbsvq8d256
            | Self::QuantNvfp4ToAbsvq8d16
            | Self::LdlqDequantFwht256Nvfp4
            | Self::LdlqChunkAbsvq4d256
            | Self::LdlqChunkAbsvq4096
            | Self::LdlqChunkAbsvq8d256
            | Self::LdlqChunkAbsvq8d16
            | Self::LdlqChunkQtipV2K3
            | Self::LdlqChunkQtipV2K4
            | Self::LdlqChunkQtipV2K5
            | Self::LdlqChunkQtipV2K6
            | Self::LdlqChunkQtipV2K7
            | Self::LdlqChunkT16K2
            | Self::LdlqChunkT16K3
            | Self::LdlqChunkT16K4
            | Self::LdlqChunkT16K5
            | Self::LdlqChunkT16K6
            | Self::LdlqChunkT16K7
            | Self::LdlqChunkT16K8
            | Self::LdlqChunkT16S12K2
            | Self::LdlqChunkT16S12K3
            | Self::LdlqChunkT16S12K4
            | Self::LdlqBatchedChol256F32
            | Self::LdlqT16GainStats
            | Self::LdlqCrossChunkGemmF32 => (None, None),
        }
    }

    /// Canonical lowercase `.lam` keyword.
    #[must_use]
    pub const fn keyword(self) -> &'static str {
        match self {
            Self::EmbedQuant => "embed_quant",
            Self::Argmax => "argmax",
            Self::QuantActNvfp4 => "quant_act_nvfp4",
            Self::QuantActFp8E4m3 => "quant_act_fp8_e4m3",
            Self::QuantActInt8 => "quant_act_int8",
            Self::EmbedWideInit => "embed_wide_init",
            Self::GemvFp8 => "gemv_fp8",
            Self::LinearInt8Dp4a => "linear_int8_dp4a",
            Self::Mamba2Conv1dSilu => "mamba2_conv1d_silu",
            Self::Mamba2SsdScan => "mamba2_ssd_scan",
            Self::MambaRmsnormGated => "mamba_rmsnorm_gated",
            Self::AttnResMix => "attn_res_mix",
            Self::MhcMix => "mhc_mix",
            Self::Conv1dShort => "conv1d_short",
            Self::DeltaRuleStep => "delta_rule_step",
            Self::MhcSinkhorn => "mhc_sinkhorn",
            Self::MhcPre => "mhc_pre",
            Self::MhcPost => "mhc_post",
            Self::GatedStreamInject => "gated_stream_inject",
            Self::GemmFp8B32Ue8m0 => "gemm_fp8_b32_ue8m0",
            Self::TopkF32I32 => "topk_f32_i32",
            Self::QuantPackNvfp4B16 => "quant_pack_nvfp4_b16",
            Self::GemvInt8RowwiseF32 => "gemv_int8_rowwise_f32",
            Self::QuantNvfp4ToAbsvq4d256 => "quant_nvfp4_to_absvq4d256",
            Self::QuantNvfp4ToAbsvq4096 => "quant_nvfp4_to_absvq4096",
            Self::QuantNvfp4ToAbsvq8d256 => "quant_nvfp4_to_absvq8d256",
            Self::QuantNvfp4ToAbsvq8d16 => "quant_nvfp4_to_absvq8d16",
            Self::LdlqDequantFwht256Nvfp4 => "ldlq_dequant_fwht256_nvfp4",
            Self::LdlqChunkAbsvq4d256 => "ldlq_chunk_absvq4d256",
            Self::LdlqChunkAbsvq4096 => "ldlq_chunk_absvq4096",
            Self::LdlqChunkAbsvq8d256 => "ldlq_chunk_absvq8d256",
            Self::LdlqChunkAbsvq8d16 => "ldlq_chunk_absvq8d16",
            Self::LdlqChunkQtipV2K3 => "ldlq_chunk_qtip_v2_k3",
            Self::LdlqChunkQtipV2K4 => "ldlq_chunk_qtip_v2_k4",
            Self::LdlqChunkQtipV2K5 => "ldlq_chunk_qtip_v2_k5",
            Self::LdlqChunkQtipV2K6 => "ldlq_chunk_qtip_v2_k6",
            Self::LdlqChunkQtipV2K7 => "ldlq_chunk_qtip_v2_k7",
            Self::LdlqChunkT16K2 => "ldlq_chunk_t16_k2",
            Self::LdlqChunkT16K3 => "ldlq_chunk_t16_k3",
            Self::LdlqChunkT16K4 => "ldlq_chunk_t16_k4",
            Self::LdlqChunkT16K5 => "ldlq_chunk_t16_k5",
            Self::LdlqChunkT16K6 => "ldlq_chunk_t16_k6",
            Self::LdlqChunkT16K7 => "ldlq_chunk_t16_k7",
            Self::LdlqChunkT16K8 => "ldlq_chunk_t16_k8",
            Self::LdlqChunkT16S12K2 => "ldlq_chunk_t16_s12_k2",
            Self::LdlqChunkT16S12K3 => "ldlq_chunk_t16_s12_k3",
            Self::LdlqChunkT16S12K4 => "ldlq_chunk_t16_s12_k4",
            Self::LdlqBatchedChol256F32 => "ldlq_batched_chol256_f32",
            Self::LdlqT16GainStats => "ldlq_t16_gain_stats",
            Self::LdlqCrossChunkGemmF32 => "ldlq_cross_chunk_gemm_f32",
            Self::Fwht256Bf16ToF32 => "fwht256_bf16_to_f32",
            Self::Fwht256Bf16 => "fwht256_bf16",
        }
    }

    /// Canonical `(default_in_enc, default_out_enc)` pair for `.lam` parsing and printing.
    #[must_use]
    pub const fn default_encodings(self) -> (QuantEncoding, QuantEncoding) {
        let default_in = match self {
            Self::Argmax
            | Self::MhcSinkhorn
            | Self::TopkF32I32
            | Self::LdlqChunkAbsvq4d256
            | Self::LdlqChunkAbsvq4096
            | Self::LdlqChunkAbsvq8d256
            | Self::LdlqChunkAbsvq8d16
            | Self::LdlqChunkQtipV2K3
            | Self::LdlqChunkQtipV2K4
            | Self::LdlqChunkQtipV2K5
            | Self::LdlqChunkQtipV2K6
            | Self::LdlqChunkQtipV2K7
            | Self::LdlqChunkT16K2
            | Self::LdlqChunkT16K3
            | Self::LdlqChunkT16K4
            | Self::LdlqChunkT16K5
            | Self::LdlqChunkT16K6
            | Self::LdlqChunkT16K7
            | Self::LdlqChunkT16K8
            | Self::LdlqChunkT16S12K2
            | Self::LdlqChunkT16S12K3
            | Self::LdlqChunkT16S12K4
            | Self::LdlqBatchedChol256F32
            | Self::LdlqT16GainStats
            | Self::LdlqCrossChunkGemmF32 => QuantEncoding::F32,
            Self::EmbedQuant
            | Self::QuantNvfp4ToAbsvq4d256
            | Self::QuantNvfp4ToAbsvq4096
            | Self::QuantNvfp4ToAbsvq8d256
            | Self::QuantNvfp4ToAbsvq8d16
            | Self::LdlqDequantFwht256Nvfp4 => QuantEncoding::Nvfp4,
            _ => QuantEncoding::Bf16,
        };
        let default_out = match self {
            Self::EmbedQuant
            | Self::GemvFp8
            | Self::LinearInt8Dp4a
            | Self::Mamba2Conv1dSilu
            | Self::Mamba2SsdScan
            | Self::MambaRmsnormGated
            | Self::AttnResMix
            | Self::MhcMix
            | Self::Conv1dShort
            | Self::DeltaRuleStep
            | Self::MhcPre
            | Self::MhcPost
            | Self::GatedStreamInject
            | Self::GemmFp8B32Ue8m0
            | Self::Fwht256Bf16 => QuantEncoding::Bf16,
            Self::Argmax => QuantEncoding::U32,
            Self::TopkF32I32 => QuantEncoding::I32,
            Self::LdlqT16GainStats => QuantEncoding::F64,
            Self::QuantActFp8E4m3 => QuantEncoding::Fp8E4m3,
            Self::QuantActInt8 => QuantEncoding::Int8,
            Self::EmbedWideInit
            | Self::MhcSinkhorn
            | Self::GemvInt8RowwiseF32
            | Self::LdlqDequantFwht256Nvfp4
            | Self::LdlqBatchedChol256F32
            | Self::LdlqCrossChunkGemmF32
            | Self::Fwht256Bf16ToF32 => QuantEncoding::F32,
            _ => QuantEncoding::Nvfp4,
        };
        (default_in, default_out)
    }
}

/// Complete composable Utility / Quantization IR descriptor (`KernelBody::UtilityDesc`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct UtilitySpec {
    /// Utility operation family.
    pub op: UtilityOp,
    /// Input or weight encoding (`Nvfp4` for `EmbedQuant`, `F32` for `Argmax`, `Bf16` for quantizers).
    #[serde(default = "default_in_enc")]
    pub in_enc: QuantEncoding,
    /// Output encoding (`Bf16` for `EmbedQuant`, `U32` for `Argmax`, `Nvfp4`/`Fp8E4m3` for quantizers).
    #[serde(default = "default_out_enc")]
    pub out_enc: QuantEncoding,
    /// Optional explicit ordered parameter list (empty uses canonical derived ABI).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub params: Vec<TileParam>,
}

const fn default_in_enc() -> QuantEncoding {
    QuantEncoding::Bf16
}

const fn default_out_enc() -> QuantEncoding {
    QuantEncoding::Bf16
}

impl UtilitySpec {
    /// Primary encoding for summary tables and recipe lookup.
    #[must_use]
    pub const fn primary_encoding(&self) -> QuantEncoding {
        match self.op {
            UtilityOp::EmbedQuant
            | UtilityOp::QuantActNvfp4
            | UtilityOp::QuantPackNvfp4B16
            | UtilityOp::QuantNvfp4ToAbsvq4d256
            | UtilityOp::QuantNvfp4ToAbsvq4096
            | UtilityOp::QuantNvfp4ToAbsvq8d256
            | UtilityOp::QuantNvfp4ToAbsvq8d16
            | UtilityOp::LdlqDequantFwht256Nvfp4 => QuantEncoding::Nvfp4,
            UtilityOp::QuantActFp8E4m3 | UtilityOp::GemvFp8 | UtilityOp::GemmFp8B32Ue8m0 => {
                QuantEncoding::Fp8E4m3
            }
            UtilityOp::QuantActInt8 | UtilityOp::LinearInt8Dp4a | UtilityOp::GemvInt8RowwiseF32 => {
                QuantEncoding::Int8
            }
            UtilityOp::Argmax
            | UtilityOp::TopkF32I32
            | UtilityOp::EmbedWideInit
            | UtilityOp::Mamba2Conv1dSilu
            | UtilityOp::Mamba2SsdScan
            | UtilityOp::MambaRmsnormGated
            | UtilityOp::AttnResMix
            | UtilityOp::MhcMix
            | UtilityOp::Conv1dShort
            | UtilityOp::DeltaRuleStep
            | UtilityOp::MhcSinkhorn
            | UtilityOp::MhcPre
            | UtilityOp::MhcPost
            | UtilityOp::GatedStreamInject
            | UtilityOp::LdlqChunkAbsvq4d256
            | UtilityOp::LdlqChunkAbsvq4096
            | UtilityOp::LdlqChunkAbsvq8d256
            | UtilityOp::LdlqChunkAbsvq8d16
            | UtilityOp::LdlqChunkQtipV2K3
            | UtilityOp::LdlqChunkQtipV2K4
            | UtilityOp::LdlqChunkQtipV2K5
            | UtilityOp::LdlqChunkQtipV2K6
            | UtilityOp::LdlqChunkQtipV2K7
            | UtilityOp::LdlqChunkT16K2
            | UtilityOp::LdlqChunkT16K3
            | UtilityOp::LdlqChunkT16K4
            | UtilityOp::LdlqChunkT16K5
            | UtilityOp::LdlqChunkT16K6
            | UtilityOp::LdlqChunkT16K7
            | UtilityOp::LdlqChunkT16K8
            | UtilityOp::LdlqChunkT16S12K2
            | UtilityOp::LdlqChunkT16S12K3
            | UtilityOp::LdlqChunkT16S12K4
            | UtilityOp::LdlqBatchedChol256F32
            | UtilityOp::LdlqT16GainStats
            | UtilityOp::LdlqCrossChunkGemmF32
            | UtilityOp::Fwht256Bf16ToF32
            | UtilityOp::Fwht256Bf16 => self.in_enc,
        }
    }

    /// Output storage encoding for Metal/runtime harnesses.
    #[must_use]
    pub const fn output_encoding(&self) -> QuantEncoding {
        match self.op {
            UtilityOp::EmbedQuant
            | UtilityOp::EmbedWideInit
            | UtilityOp::GemvFp8
            | UtilityOp::LinearInt8Dp4a
            | UtilityOp::Mamba2Conv1dSilu
            | UtilityOp::Mamba2SsdScan
            | UtilityOp::MambaRmsnormGated
            | UtilityOp::AttnResMix
            | UtilityOp::MhcMix
            | UtilityOp::Conv1dShort
            | UtilityOp::DeltaRuleStep
            | UtilityOp::MhcSinkhorn
            | UtilityOp::MhcPre
            | UtilityOp::MhcPost
            | UtilityOp::GatedStreamInject
            | UtilityOp::GemmFp8B32Ue8m0
            | UtilityOp::GemvInt8RowwiseF32
            | UtilityOp::LdlqDequantFwht256Nvfp4
            | UtilityOp::LdlqBatchedChol256F32
            | UtilityOp::LdlqT16GainStats
            | UtilityOp::LdlqCrossChunkGemmF32
            | UtilityOp::Fwht256Bf16ToF32
            | UtilityOp::Fwht256Bf16 => self.out_enc,
            UtilityOp::Argmax => QuantEncoding::U32,
            UtilityOp::TopkF32I32 => QuantEncoding::I32,
            UtilityOp::QuantActNvfp4
            | UtilityOp::QuantActFp8E4m3
            | UtilityOp::QuantPackNvfp4B16
            | UtilityOp::QuantNvfp4ToAbsvq4d256
            | UtilityOp::QuantNvfp4ToAbsvq4096
            | UtilityOp::QuantNvfp4ToAbsvq8d256
            | UtilityOp::QuantNvfp4ToAbsvq8d16
            | UtilityOp::LdlqChunkAbsvq4d256
            | UtilityOp::LdlqChunkAbsvq4096
            | UtilityOp::LdlqChunkAbsvq8d256
            | UtilityOp::LdlqChunkAbsvq8d16
            | UtilityOp::LdlqChunkQtipV2K3
            | UtilityOp::LdlqChunkQtipV2K4
            | UtilityOp::LdlqChunkQtipV2K5
            | UtilityOp::LdlqChunkQtipV2K6
            | UtilityOp::LdlqChunkQtipV2K7
            | UtilityOp::LdlqChunkT16K2
            | UtilityOp::LdlqChunkT16K3
            | UtilityOp::LdlqChunkT16K4
            | UtilityOp::LdlqChunkT16K5
            | UtilityOp::LdlqChunkT16K6
            | UtilityOp::LdlqChunkT16K7
            | UtilityOp::LdlqChunkT16K8
            | UtilityOp::LdlqChunkT16S12K2
            | UtilityOp::LdlqChunkT16S12K3
            | UtilityOp::LdlqChunkT16S12K4 => QuantEncoding::U8,
            UtilityOp::QuantActInt8 => QuantEncoding::Int8,
        }
    }

    /// Returns the ordered CUDA/Metal ABI parameter list for this descriptor.
    #[expect(
        clippy::too_many_lines,
        reason = "Derives exact canonical ABIs across all UtilityOp variants."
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

        match self.op {
            UtilityOp::EmbedQuant => vec![
                buf("token_ids", ArgRole::Metadata, QuantEncoding::U32, true),
                buf("w_u8", ArgRole::ReadOnlyWeight, QuantEncoding::U8, true),
                buf("sc_u8", ArgRole::ReadOnlyWeight, QuantEncoding::U8, true),
                buf("y", ArgRole::Output, self.out_enc, false),
                scl("gs2", QuantEncoding::F32),
                scl("eps", QuantEncoding::F32),
                scl("hidden", QuantEncoding::U32),
                scl("n_toks", QuantEncoding::U32),
                scl("apply_norm", QuantEncoding::U32),
            ],
            UtilityOp::Argmax => vec![
                buf("logits", ArgRole::ActivationIn, self.in_enc, true),
                buf("out_ids", ArgRole::Output, QuantEncoding::U32, false),
                scl("n_rows", QuantEncoding::U32),
                scl("vocab", QuantEncoding::U32),
            ],
            UtilityOp::QuantActNvfp4 => vec![
                buf("x", ArgRole::ActivationIn, self.in_enc, true),
                buf("x_u8", ArgRole::Output, QuantEncoding::U8, false),
                buf("x_sc", ArgRole::Output, QuantEncoding::U8, false),
                buf("x_outer", ArgRole::Output, QuantEncoding::F32, false),
                scl("m", QuantEncoding::U32),
                scl("k", QuantEncoding::U32),
            ],
            UtilityOp::QuantActFp8E4m3 => vec![
                buf("x", ArgRole::ActivationIn, self.in_enc, true),
                buf("x_fp8", ArgRole::Output, QuantEncoding::U8, false),
                buf("x_scale", ArgRole::Output, QuantEncoding::F32, false),
                scl("m", QuantEncoding::U32),
                scl("k", QuantEncoding::U32),
            ],
            UtilityOp::QuantActInt8 => vec![
                buf("src", ArgRole::ReadOnlyWeight, self.in_enc, true),
                buf("dst_q", ArgRole::Output, QuantEncoding::Int8, false),
                buf("dst_scale", ArgRole::Output, QuantEncoding::F32, false),
                scl("rows", QuantEncoding::I32),
                scl("k", QuantEncoding::I32),
            ],
            UtilityOp::Fwht256Bf16ToF32 => vec![
                buf("src", ArgRole::ActivationIn, QuantEncoding::Bf16, true),
                buf("dst", ArgRole::Output, QuantEncoding::F32, false),
                scl("rows", QuantEncoding::U32),
                scl("k", QuantEncoding::U32),
            ],
            UtilityOp::Fwht256Bf16 => vec![
                buf("src", ArgRole::ActivationIn, QuantEncoding::Bf16, true),
                buf("dst", ArgRole::Output, QuantEncoding::Bf16, false),
                scl("rows", QuantEncoding::U32),
                scl("k", QuantEncoding::U32),
            ],
            UtilityOp::EmbedWideInit => vec![
                buf("embed_table", ArgRole::ReadOnlyWeight, self.in_enc, true),
                buf("token_ids", ArgRole::Metadata, QuantEncoding::U32, true),
                buf("streams", ArgRole::Output, self.out_enc, false),
                scl("num_tokens", QuantEncoding::U32),
                scl("dim", QuantEncoding::U32),
                scl("num_streams", QuantEncoding::U32),
            ],
            UtilityOp::GemvFp8 => vec![
                buf("w", ArgRole::ReadOnlyWeight, QuantEncoding::Fp8E4m3, true),
                buf("scale", ArgRole::ReadOnlyWeight, QuantEncoding::F32, true),
                buf("x", ArgRole::ReadOnlyWeight, QuantEncoding::Bf16, true),
                buf("out", ArgRole::Output, self.out_enc, false),
                scl("n", QuantEncoding::I32),
                scl("k", QuantEncoding::I32),
                scl("rows_per_warp", QuantEncoding::I32),
            ],
            UtilityOp::LinearInt8Dp4a => vec![
                buf("w", ArgRole::ReadOnlyWeight, QuantEncoding::Int8, true),
                buf("w_scale", ArgRole::ReadOnlyWeight, QuantEncoding::F32, true),
                buf("x", ArgRole::ActivationIn, QuantEncoding::Bf16, true),
                buf("partial_vals", ArgRole::Output, QuantEncoding::F32, false),
                buf("partial_idxs", ArgRole::Output, QuantEncoding::I32, false),
                scl("vocab", QuantEncoding::I32),
            ],
            UtilityOp::Mamba2Conv1dSilu => vec![
                buf("x_in", ArgRole::ActivationIn, QuantEncoding::Bf16, true),
                buf("conv_w", ArgRole::ReadOnlyWeight, QuantEncoding::F32, true),
                buf("conv_b", ArgRole::ReadOnlyWeight, QuantEncoding::F32, true),
                buf("conv_state", ArgRole::State, QuantEncoding::F32, false),
                buf("out_y", ArgRole::Output, QuantEncoding::Bf16, false),
                scl("n_toks", QuantEncoding::U32),
                scl("channels", QuantEncoding::U32),
                scl("kernel_size", QuantEncoding::U32),
                scl("in_stride", QuantEncoding::U32),
                scl("in_offset", QuantEncoding::U32),
                scl("has_bias", QuantEncoding::U32),
            ],
            UtilityOp::Mamba2SsdScan => vec![
                buf("x_bc", ArgRole::ActivationIn, QuantEncoding::Bf16, true),
                buf("dt_in", ArgRole::ActivationIn, QuantEncoding::Bf16, true),
                buf("dt_bias", ArgRole::ReadOnlyWeight, QuantEncoding::F32, true),
                buf("a_neg", ArgRole::ReadOnlyWeight, QuantEncoding::F32, true),
                buf("d_skip", ArgRole::ReadOnlyWeight, QuantEncoding::F32, true),
                buf("ssm_state", ArgRole::State, QuantEncoding::F32, false),
                buf("y_out", ArgRole::Output, QuantEncoding::Bf16, false),
                scl("n_toks", QuantEncoding::U32),
                scl("n_heads", QuantEncoding::U32),
                scl("head_dim", QuantEncoding::U32),
                scl("d_state", QuantEncoding::U32),
                scl("n_groups", QuantEncoding::U32),
                scl("dt_stride", QuantEncoding::U32),
                scl("dt_offset", QuantEncoding::U32),
                scl("dt_min", QuantEncoding::F32),
                scl("dt_max", QuantEncoding::F32),
            ],
            UtilityOp::MambaRmsnormGated => vec![
                buf("y", ArgRole::ActivationIn, QuantEncoding::Bf16, true),
                buf("z_in", ArgRole::ActivationIn, QuantEncoding::Bf16, true),
                buf("w", ArgRole::ReadOnlyWeight, QuantEncoding::F32, true),
                buf("out_y", ArgRole::Output, QuantEncoding::Bf16, false),
                scl("n_toks", QuantEncoding::U32),
                scl("n_groups", QuantEncoding::U32),
                scl("group_size", QuantEncoding::U32),
                scl("gate_stride", QuantEncoding::U32),
                scl("gate_offset", QuantEncoding::U32),
                scl("eps", QuantEncoding::F32),
            ],
            UtilityOp::AttnResMix => vec![
                buf("states", ArgRole::ActivationIn, QuantEncoding::Bf16, true),
                buf("q", ArgRole::ReadOnlyWeight, QuantEncoding::Bf16, true),
                buf("norm_w", ArgRole::ReadOnlyWeight, QuantEncoding::Bf16, true),
                buf("out", ArgRole::Output, QuantEncoding::Bf16, false),
                scl("n_tokens", QuantEncoding::U32),
                scl("num_states", QuantEncoding::U32),
                scl("dim", QuantEncoding::U32),
                scl("eps", QuantEncoding::F32),
                scl("has_norm_w", QuantEncoding::U32),
            ],
            UtilityOp::MhcMix => vec![
                buf(
                    "streams_in",
                    ArgRole::ActivationIn,
                    QuantEncoding::Bf16,
                    true,
                ),
                buf("branch", ArgRole::ActivationIn, QuantEncoding::Bf16, true),
                buf("h_res", ArgRole::ReadOnlyWeight, QuantEncoding::F32, true),
                buf("h_post", ArgRole::ReadOnlyWeight, QuantEncoding::F32, true),
                buf("streams_out", ArgRole::Output, QuantEncoding::Bf16, false),
                scl("n_tokens", QuantEncoding::U32),
                scl("num_streams", QuantEncoding::U32),
                scl("dim", QuantEncoding::U32),
            ],
            UtilityOp::Conv1dShort => vec![
                buf("x", ArgRole::ActivationIn, QuantEncoding::Bf16, true),
                buf("conv_w", ArgRole::ReadOnlyWeight, QuantEncoding::F32, true),
                buf("conv_b", ArgRole::ReadOnlyWeight, QuantEncoding::F32, true),
                buf("conv_state", ArgRole::State, QuantEncoding::F32, false),
                buf("y", ArgRole::Output, QuantEncoding::Bf16, false),
                scl("n_tokens", QuantEncoding::U32),
                scl("channels", QuantEncoding::U32),
                scl("k_size", QuantEncoding::U32),
                scl("has_bias", QuantEncoding::U32),
                scl("apply_silu", QuantEncoding::U32),
            ],
            UtilityOp::DeltaRuleStep => vec![
                buf("q", ArgRole::ActivationIn, QuantEncoding::Bf16, true),
                buf("k", ArgRole::ActivationIn, QuantEncoding::Bf16, true),
                buf("v", ArgRole::ActivationIn, QuantEncoding::Bf16, true),
                buf("decay", ArgRole::ActivationIn, QuantEncoding::F32, true),
                buf("beta", ArgRole::ActivationIn, QuantEncoding::F32, true),
                buf("state", ArgRole::State, QuantEncoding::F32, false),
                buf("y", ArgRole::Output, QuantEncoding::Bf16, false),
                scl("n_tokens", QuantEncoding::U32),
                scl("n_heads", QuantEncoding::U32),
                scl("k_dim", QuantEncoding::U32),
                scl("v_dim", QuantEncoding::U32),
                scl("vector_decay", QuantEncoding::U32),
            ],
            UtilityOp::MhcSinkhorn => vec![
                buf("mixes", ArgRole::ActivationIn, QuantEncoding::F32, true),
                buf("scale", ArgRole::ReadOnlyWeight, QuantEncoding::F32, true),
                buf("base", ArgRole::ReadOnlyWeight, QuantEncoding::F32, true),
                buf("pre", ArgRole::Output, QuantEncoding::F32, false),
                buf("post", ArgRole::Output, QuantEncoding::F32, false),
                buf("comb", ArgRole::Output, QuantEncoding::F32, false),
                scl("n_tokens", QuantEncoding::U32),
                scl("num_streams", QuantEncoding::U32),
                scl("sinkhorn_iters", QuantEncoding::U32),
                scl("eps", QuantEncoding::F32),
            ],
            UtilityOp::MhcPre => vec![
                buf("x", ArgRole::ActivationIn, QuantEncoding::Bf16, true),
                buf("pre", ArgRole::ActivationIn, QuantEncoding::F32, true),
                buf("y", ArgRole::Output, QuantEncoding::Bf16, false),
                scl("n_tokens", QuantEncoding::U32),
                scl("num_streams", QuantEncoding::U32),
                scl("dim", QuantEncoding::U32),
            ],
            UtilityOp::MhcPost => vec![
                buf("residual", ArgRole::ActivationIn, QuantEncoding::Bf16, true),
                buf("branch", ArgRole::ActivationIn, QuantEncoding::Bf16, true),
                buf("post", ArgRole::ActivationIn, QuantEncoding::F32, true),
                buf("comb", ArgRole::ActivationIn, QuantEncoding::F32, true),
                buf("out", ArgRole::Output, QuantEncoding::Bf16, false),
                scl("n_tokens", QuantEncoding::U32),
                scl("num_streams", QuantEncoding::U32),
                scl("dim", QuantEncoding::U32),
            ],
            UtilityOp::GatedStreamInject => vec![
                buf("h", ArgRole::ActivationIn, QuantEncoding::Bf16, true),
                buf("key", ArgRole::ActivationIn, QuantEncoding::Bf16, true),
                buf("value", ArgRole::ActivationIn, QuantEncoding::Bf16, true),
                buf(
                    "qk_weight",
                    ArgRole::ReadOnlyWeight,
                    QuantEncoding::Bf16,
                    true,
                ),
                buf("out", ArgRole::Output, QuantEncoding::Bf16, false),
                scl("n_tokens", QuantEncoding::U32),
                scl("num_streams", QuantEncoding::U32),
                scl("dim", QuantEncoding::U32),
                scl("eps", QuantEncoding::F32),
                scl("clamp_min", QuantEncoding::F32),
            ],
            UtilityOp::GemmFp8B32Ue8m0 => vec![
                buf("x", ArgRole::ActivationIn, QuantEncoding::Bf16, true),
                buf("w", ArgRole::ReadOnlyWeight, QuantEncoding::U8, true),
                buf("scale", ArgRole::ReadOnlyWeight, QuantEncoding::U8, true),
                buf("y", ArgRole::Output, QuantEncoding::Bf16, false),
                scl("m", QuantEncoding::U32),
                scl("n", QuantEncoding::U32),
                scl("k", QuantEncoding::U32),
                scl("s_stride", QuantEncoding::U32),
            ],
            UtilityOp::TopkF32I32 => vec![
                buf("scores", ArgRole::ActivationIn, QuantEncoding::F32, true),
                buf("topk_out", ArgRole::Output, QuantEncoding::I32, false),
                scl("n_rows", QuantEncoding::U32),
                scl("len", QuantEncoding::U32),
                scl("score_stride", QuantEncoding::U32),
                scl("top_k", QuantEncoding::U32),
                scl("index_offset", QuantEncoding::I32),
            ],
            UtilityOp::QuantPackNvfp4B16 => vec![
                buf("src", ArgRole::ActivationIn, QuantEncoding::Bf16, true),
                buf("dst_q", ArgRole::Output, QuantEncoding::U8, false),
                buf("dst_s", ArgRole::Output, QuantEncoding::U8, false),
                scl("n_rows", QuantEncoding::U32),
                scl("dim", QuantEncoding::U32),
            ],
            UtilityOp::GemvInt8RowwiseF32 => vec![
                buf("x", ArgRole::ActivationIn, QuantEncoding::Bf16, true),
                buf("w_q", ArgRole::ReadOnlyWeight, QuantEncoding::Int8, true),
                buf("w_scale", ArgRole::ReadOnlyWeight, QuantEncoding::F32, true),
                buf("y", ArgRole::Output, QuantEncoding::F32, false),
                scl("m", QuantEncoding::U32),
                scl("n", QuantEncoding::U32),
                scl("k", QuantEncoding::U32),
                scl("out_mul", QuantEncoding::F32),
                scl("softcap", QuantEncoding::F32),
            ],
            UtilityOp::QuantNvfp4ToAbsvq4d256
            | UtilityOp::QuantNvfp4ToAbsvq4096
            | UtilityOp::QuantNvfp4ToAbsvq8d256
            | UtilityOp::QuantNvfp4ToAbsvq8d16 => vec![
                buf("w_q", ArgRole::ReadOnlyWeight, QuantEncoding::U8, true),
                buf("w_s", ArgRole::ReadOnlyWeight, QuantEncoding::U8, true),
                buf(
                    "gs2_per_expert",
                    ArgRole::ReadOnlyWeight,
                    QuantEncoding::F32,
                    true,
                ),
                buf("cb_u8", ArgRole::ReadOnlyWeight, QuantEncoding::U8, true),
                buf("codes_out", ArgRole::Output, QuantEncoding::U8, false),
                buf("scales_out", ArgRole::Output, QuantEncoding::F16, false),
                scl("rows", QuantEncoding::U32),
                scl("k", QuantEncoding::U32),
                scl("rows_per_expert", QuantEncoding::U32),
                scl("group_shift", QuantEncoding::U32),
            ],
            UtilityOp::LdlqDequantFwht256Nvfp4 => vec![
                buf("w_q", ArgRole::ReadOnlyWeight, QuantEncoding::U8, true),
                buf("w_s", ArgRole::ReadOnlyWeight, QuantEncoding::U8, true),
                buf("gs2", ArgRole::ReadOnlyWeight, QuantEncoding::F32, true),
                buf(
                    "active_list",
                    ArgRole::ReadOnlyWeight,
                    QuantEncoding::U32,
                    true,
                ),
                buf("w_rot_out", ArgRole::Output, QuantEncoding::F32, false),
                scl("rows", QuantEncoding::U32),
                scl("out_dim", QuantEncoding::U32),
                scl("in_dim", QuantEncoding::U32),
            ],
            UtilityOp::LdlqChunkAbsvq4d256
            | UtilityOp::LdlqChunkAbsvq4096
            | UtilityOp::LdlqChunkAbsvq8d256
            | UtilityOp::LdlqChunkAbsvq8d16 => vec![
                buf("w_orig", ArgRole::ActivationIn, QuantEncoding::F32, true),
                buf("r_cross", ArgRole::ActivationIn, QuantEncoding::F32, true),
                buf(
                    "l_256_all",
                    ArgRole::ReadOnlyWeight,
                    QuantEncoding::F32,
                    true,
                ),
                buf(
                    "l_inv_all",
                    ArgRole::ReadOnlyWeight,
                    QuantEncoding::F32,
                    true,
                ),
                buf(
                    "inv_diag_all",
                    ArgRole::ReadOnlyWeight,
                    QuantEncoding::F32,
                    true,
                ),
                buf(
                    "factor_idx",
                    ArgRole::ReadOnlyWeight,
                    QuantEncoding::U32,
                    true,
                ),
                buf("cb_u8", ArgRole::ReadOnlyWeight, QuantEncoding::U8, true),
                buf("codes_out", ArgRole::Output, QuantEncoding::U8, false),
                buf("scales_out", ArgRole::Output, QuantEncoding::F16, false),
                buf("e_orig_out", ArgRole::Output, QuantEncoding::F32, false),
                scl("rows", QuantEncoding::U32),
                scl("in_dim", QuantEncoding::U32),
                scl("chunk_idx", QuantEncoding::U32),
            ],
            UtilityOp::LdlqChunkQtipV2K3
            | UtilityOp::LdlqChunkQtipV2K4
            | UtilityOp::LdlqChunkQtipV2K5
            | UtilityOp::LdlqChunkQtipV2K6
            | UtilityOp::LdlqChunkQtipV2K7
            | UtilityOp::LdlqChunkT16K2
            | UtilityOp::LdlqChunkT16K3
            | UtilityOp::LdlqChunkT16K4
            | UtilityOp::LdlqChunkT16K5
            | UtilityOp::LdlqChunkT16K6
            | UtilityOp::LdlqChunkT16K7
            | UtilityOp::LdlqChunkT16K8 => vec![
                buf("w_orig", ArgRole::ActivationIn, QuantEncoding::F32, true),
                buf("r_cross", ArgRole::ActivationIn, QuantEncoding::F32, true),
                buf(
                    "l_256_all",
                    ArgRole::ReadOnlyWeight,
                    QuantEncoding::F32,
                    true,
                ),
                buf(
                    "l_inv_all",
                    ArgRole::ReadOnlyWeight,
                    QuantEncoding::F32,
                    true,
                ),
                buf(
                    "factor_idx",
                    ArgRole::ReadOnlyWeight,
                    QuantEncoding::U32,
                    true,
                ),
                buf("codes_out", ArgRole::Output, QuantEncoding::U8, false),
                buf("scales_out", ArgRole::Output, QuantEncoding::F16, false),
                buf("e_orig_out", ArgRole::Output, QuantEncoding::F32, false),
                scl("rows", QuantEncoding::U32),
                scl("in_dim", QuantEncoding::U32),
                scl("chunk_idx", QuantEncoding::U32),
            ],
            UtilityOp::LdlqChunkT16S12K2
            | UtilityOp::LdlqChunkT16S12K3
            | UtilityOp::LdlqChunkT16S12K4 => vec![
                buf("w_orig", ArgRole::ActivationIn, QuantEncoding::F32, true),
                buf("r_cross", ArgRole::ActivationIn, QuantEncoding::F32, true),
                buf(
                    "l_256_all",
                    ArgRole::ReadOnlyWeight,
                    QuantEncoding::F32,
                    true,
                ),
                buf(
                    "l_inv_all",
                    ArgRole::ReadOnlyWeight,
                    QuantEncoding::F32,
                    true,
                ),
                buf(
                    "factor_idx",
                    ArgRole::ReadOnlyWeight,
                    QuantEncoding::U32,
                    true,
                ),
                buf("bp_scratch", ArgRole::Output, QuantEncoding::U8, false),
                buf("codes_out", ArgRole::Output, QuantEncoding::U8, false),
                buf("scales_out", ArgRole::Output, QuantEncoding::F16, false),
                buf("e_orig_out", ArgRole::Output, QuantEncoding::F32, false),
                scl("rows", QuantEncoding::U32),
                scl("in_dim", QuantEncoding::U32),
                scl("chunk_idx", QuantEncoding::U32),
            ],
            UtilityOp::LdlqCrossChunkGemmF32 => vec![
                buf("e_orig", ArgRole::ActivationIn, QuantEncoding::F32, true),
                buf("l_off", ArgRole::ReadOnlyWeight, QuantEncoding::F32, true),
                buf("r_cross", ArgRole::Output, QuantEncoding::F32, false),
                scl("rows", QuantEncoding::U32),
                scl("in_dim", QuantEncoding::U32),
                scl("b0", QuantEncoding::U32),
            ],
            UtilityOp::LdlqBatchedChol256F32 => vec![
                buf("blocks", ArgRole::Output, QuantEncoding::F32, false),
                scl("n_blocks", QuantEncoding::U32),
                scl("diag_floor", QuantEncoding::F32),
            ],
            UtilityOp::LdlqT16GainStats => vec![
                buf("w_rot", ArgRole::ActivationIn, QuantEncoding::F32, true),
                buf("codes", ArgRole::ReadOnlyWeight, QuantEncoding::U8, true),
                buf("scales", ArgRole::ReadOnlyWeight, QuantEncoding::F16, true),
                buf("stats_out", ArgRole::Output, QuantEncoding::F64, false),
                scl("n_experts", QuantEncoding::U32),
                scl("out_dim", QuantEncoding::U32),
                scl("in_dim", QuantEncoding::U32),
                scl("k_bits", QuantEncoding::U32),
            ],
        }
    }

    /// Converts the canonical ABI into `(args, scalars, param_is_arg)`.
    #[must_use]
    pub fn to_cuda_abi(&self) -> (Vec<KernelArgSpec>, Vec<(String, String)>, Vec<bool>) {
        crate::dsl::abi::KernelAbi::from_tile_params(&self.full_cuda_params()).to_cuda_abi_legacy()
    }

    /// Returns read-only weight parameter names safe ahead of `pdl_wait()`.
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

    /// Estimates CTA shared / threadgroup memory footprint in bytes.
    #[must_use]
    pub const fn estimated_smem_bytes(&self) -> usize {
        match self.op {
            UtilityOp::EmbedQuant
            | UtilityOp::QuantActNvfp4
            | UtilityOp::QuantActFp8E4m3
            | UtilityOp::MambaRmsnormGated => 8 * 4,
            UtilityOp::Argmax | UtilityOp::LdlqT16GainStats => 8 * 8,
            UtilityOp::AttnResMix => (64 * 2 + 8) * 4,
            UtilityOp::MhcSinkhorn => 64 * 4,
            UtilityOp::GatedStreamInject => 256 * 4,
            UtilityOp::TopkF32I32 => (2048 + 512 + 256 + 16) * 4,
            UtilityOp::QuantNvfp4ToAbsvq4d256 => (256 * 4 + 256) * 4,
            UtilityOp::QuantNvfp4ToAbsvq4096 => 4096 * 2,
            UtilityOp::QuantNvfp4ToAbsvq8d256 => 256 * 2,
            UtilityOp::QuantNvfp4ToAbsvq8d16 => (16 * 8 + 16) * 4,
            UtilityOp::LdlqChunkAbsvq4d256 => 40_608,
            UtilityOp::LdlqChunkAbsvq4096 => 45_984,
            UtilityOp::LdlqChunkAbsvq8d256 | UtilityOp::LdlqChunkAbsvq8d16 => 37_024,
            UtilityOp::LdlqChunkQtipV2K3 | UtilityOp::LdlqChunkQtipV2K4 => 16_244,
            UtilityOp::LdlqChunkQtipV2K5
            | UtilityOp::LdlqChunkQtipV2K6
            | UtilityOp::LdlqChunkQtipV2K7 => 24_436,
            UtilityOp::LdlqChunkT16K2
            | UtilityOp::LdlqChunkT16K3
            | UtilityOp::LdlqChunkT16K4
            | UtilityOp::LdlqChunkT16K5
            | UtilityOp::LdlqChunkT16K6
            | UtilityOp::LdlqChunkT16K7
            | UtilityOp::LdlqChunkT16K8 => 27_208,
            UtilityOp::LdlqChunkT16S12K2
            | UtilityOp::LdlqChunkT16S12K3
            | UtilityOp::LdlqChunkT16S12K4 => 35_528,
            UtilityOp::LdlqBatchedChol256F32 => 257 * 4,
            UtilityOp::LdlqCrossChunkGemmF32 => 8_448,
            UtilityOp::LdlqDequantFwht256Nvfp4
            | UtilityOp::QuantActInt8
            | UtilityOp::QuantPackNvfp4B16
            | UtilityOp::EmbedWideInit
            | UtilityOp::GemvFp8
            | UtilityOp::LinearInt8Dp4a
            | UtilityOp::Mamba2Conv1dSilu
            | UtilityOp::Mamba2SsdScan
            | UtilityOp::MhcMix
            | UtilityOp::Conv1dShort
            | UtilityOp::DeltaRuleStep
            | UtilityOp::MhcPre
            | UtilityOp::MhcPost
            | UtilityOp::GemmFp8B32Ue8m0
            | UtilityOp::GemvInt8RowwiseF32
            | UtilityOp::Fwht256Bf16ToF32
            | UtilityOp::Fwht256Bf16 => 0,
        }
    }

    /// Architecture-aware shared / threadgroup memory estimate.
    #[must_use]
    pub const fn estimated_smem_bytes_for_arch(&self, arch: TargetArch) -> usize {
        if matches!(arch, TargetArch::Metal) {
            return match self.op {
                UtilityOp::EmbedQuant
                | UtilityOp::QuantActNvfp4
                | UtilityOp::QuantActFp8E4m3
                | UtilityOp::MambaRmsnormGated => 8 * 4,
                UtilityOp::Argmax => 256 * 8,
                UtilityOp::AttnResMix => (64 * 2 + 8) * 4,
                UtilityOp::MhcSinkhorn => 64 * 4,
                UtilityOp::GatedStreamInject => 256 * 4,
                UtilityOp::TopkF32I32 => (2048 + 512 + 256 + 16) * 4,
                UtilityOp::QuantNvfp4ToAbsvq4d256 => (256 * 4 + 256) * 4,
                UtilityOp::QuantNvfp4ToAbsvq8d256 => (256 * 8 + 256) * 4,
                UtilityOp::QuantNvfp4ToAbsvq8d16 => (16 * 8 + 16) * 4,
                UtilityOp::QuantActInt8
                | UtilityOp::QuantPackNvfp4B16
                | UtilityOp::QuantNvfp4ToAbsvq4096
                | UtilityOp::LdlqDequantFwht256Nvfp4
                | UtilityOp::LdlqChunkAbsvq4d256
                | UtilityOp::LdlqChunkAbsvq4096
                | UtilityOp::LdlqChunkAbsvq8d256
                | UtilityOp::LdlqChunkAbsvq8d16
                | UtilityOp::LdlqChunkQtipV2K3
                | UtilityOp::LdlqChunkQtipV2K4
                | UtilityOp::LdlqChunkQtipV2K5
                | UtilityOp::LdlqChunkQtipV2K6
                | UtilityOp::LdlqChunkQtipV2K7
                | UtilityOp::LdlqChunkT16K2
                | UtilityOp::LdlqChunkT16K3
                | UtilityOp::LdlqChunkT16K4
                | UtilityOp::LdlqChunkT16K5
                | UtilityOp::LdlqChunkT16K6
                | UtilityOp::LdlqChunkT16K7
                | UtilityOp::LdlqChunkT16K8
                | UtilityOp::LdlqChunkT16S12K2
                | UtilityOp::LdlqChunkT16S12K3
                | UtilityOp::LdlqChunkT16S12K4
                | UtilityOp::LdlqBatchedChol256F32
                | UtilityOp::LdlqT16GainStats
                | UtilityOp::LdlqCrossChunkGemmF32
                | UtilityOp::EmbedWideInit
                | UtilityOp::GemvFp8
                | UtilityOp::LinearInt8Dp4a
                | UtilityOp::Mamba2Conv1dSilu
                | UtilityOp::Mamba2SsdScan
                | UtilityOp::MhcMix
                | UtilityOp::Conv1dShort
                | UtilityOp::DeltaRuleStep
                | UtilityOp::MhcPre
                | UtilityOp::MhcPost
                | UtilityOp::GemmFp8B32Ue8m0
                | UtilityOp::GemvInt8RowwiseF32
                | UtilityOp::Fwht256Bf16ToF32
                | UtilityOp::Fwht256Bf16 => 0,
            };
        }
        self.estimated_smem_bytes()
    }

    /// Default [`TileSchedule`] matching the exact block/tile geometry of this op.
    #[must_use]
    pub const fn default_schedule(&self) -> TileSchedule {
        let block_threads = match self.op {
            UtilityOp::Fwht256Bf16ToF32 | UtilityOp::Fwht256Bf16 => 32,
            UtilityOp::MhcSinkhorn | UtilityOp::QuantPackNvfp4B16 => 64,
            UtilityOp::Mamba2SsdScan
            | UtilityOp::GemmFp8B32Ue8m0
            | UtilityOp::GemvInt8RowwiseF32
            | UtilityOp::QuantNvfp4ToAbsvq4d256
            | UtilityOp::QuantNvfp4ToAbsvq4096
            | UtilityOp::QuantNvfp4ToAbsvq8d256
            | UtilityOp::QuantNvfp4ToAbsvq8d16
            | UtilityOp::LdlqDequantFwht256Nvfp4
            | UtilityOp::LdlqChunkAbsvq4d256
            | UtilityOp::LdlqChunkAbsvq4096
            | UtilityOp::LdlqChunkAbsvq8d256
            | UtilityOp::LdlqChunkAbsvq8d16
            | UtilityOp::LdlqChunkQtipV2K3
            | UtilityOp::LdlqChunkQtipV2K4
            | UtilityOp::LdlqChunkQtipV2K5
            | UtilityOp::LdlqChunkQtipV2K6
            | UtilityOp::LdlqChunkQtipV2K7
            | UtilityOp::LdlqT16GainStats => 128,
            _ => 256,
        };
        let min_blocks_per_sm = match self.op {
            UtilityOp::LdlqT16GainStats => 6,
            UtilityOp::LdlqChunkQtipV2K3 | UtilityOp::LdlqChunkQtipV2K4 => 5,
            UtilityOp::LdlqChunkQtipV2K5
            | UtilityOp::LdlqChunkQtipV2K6
            | UtilityOp::LdlqChunkQtipV2K7
            | UtilityOp::LdlqBatchedChol256F32 => 4,
            UtilityOp::LdlqChunkT16K2
            | UtilityOp::LdlqChunkT16K3
            | UtilityOp::LdlqChunkT16K4
            | UtilityOp::LdlqChunkT16K5
            | UtilityOp::LdlqChunkT16K6
            | UtilityOp::LdlqChunkT16K7
            | UtilityOp::LdlqChunkT16K8 => 3,
            _ => 2,
        };
        let reduce_scope = match self.op {
            UtilityOp::Fwht256Bf16ToF32 | UtilityOp::Fwht256Bf16 => ReduceScope::Warp,
            _ => ReduceScope::Block,
        };
        TileSchedule {
            block_threads,
            rows_per_warp: 1,
            tile_m: 1,
            tile_n: 1,
            tile_k: block_threads,
            split_k: 1,
            vec_bytes: 16,
            unroll: 1,
            load_policy: LoadPolicy::CachedCa,
            stages: 1,
            preload_stages: 0,
            reduce_scope,
            mma: MmaInst::None,
            pdl: PdlPolicy::disabled(),
            occupancy: OccupancyContract {
                min_blocks_per_sm,
                max_registers: None,
                max_spills: 0,
                max_dynamic_smem: 0,
                smem_carveout: None,
            },
            staging: StagingMode::RegisterDirect,
            l2_swizzle: L2Swizzle::None,
            k_reduce: KReductionOrder::Default,
            warp_spec: WarpSpecialize::None,
            transforms: Vec::new(),
        }
    }

    /// Validates the descriptor before lowering.
    ///
    /// # Errors
    /// Returns the issue found by [`Self::check`].
    pub fn validate(&self) -> anyhow::Result<()> {
        Ok(self.check()?)
    }

    /// Checks that the operation supports the input and output encodings.
    ///
    /// # Errors
    /// Returns the operation when it does not support them.
    pub fn check(&self) -> Result<(), UtilityIssue> {
        let (input, output) = self.op.required_encodings();
        let fits = |required: Option<QuantEncoding>, actual| {
            required.is_none_or(|encoding| encoding == actual)
        };
        if fits(input, self.in_enc) && fits(output, self.out_enc) {
            Ok(())
        } else {
            Err(UtilityIssue(self.op))
        }
    }
}

/// A utility operation does not support its input or output encoding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UtilityIssue(pub UtilityOp);

impl fmt::Display for UtilityIssue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let (input, output) = self.0.required_encodings();
        if matches!(
            self.0,
            UtilityOp::QuantActNvfp4
                | UtilityOp::QuantActFp8E4m3
                | UtilityOp::QuantActInt8
                | UtilityOp::QuantPackNvfp4B16
        ) {
            f.write_str("utility_desc activation quantizer requires ")?;
        } else {
            write!(f, "utility_desc `{}` requires ", self.0.keyword())?;
        }
        if let Some(input) = input {
            write!(f, "`in_enc = {input}`")?;
        }
        if input.is_some() && output.is_some() {
            f.write_str(" and ")?;
        }
        if let Some(output) = output {
            write!(f, "`out_enc = {output}`")?;
        }
        Ok(())
    }
}

impl Error for UtilityIssue {}
