//! Composable Contraction Descriptor IR (`ContractSpec`) with shared [`TileExpr`] Epilogue DAG.
//!
//! Unifies dense GEMV, grouped MoE gate+up dual projections, grouped MoE down+combine reductions,
//! and tiled GEMM along orthogonal axes:
//! - **Geometry / Indexing** ([`ContractGeometry`])
//! - **Operand Formats** (`weight_enc`, `act_enc`, `out_enc` lowered via [`crate::dsl::codec::FormatCodec`])
//! - **Typed Extra Epilogue Parameters** (`extra_params: Vec<TileParam>`) preserving exact drop-in C ABIs
//! - **Shared [`TileExpr`] Epilogue DAG** (reusing [`crate::dsl::tile_ir::TileExpr`] directly instead
//!   of proliferating fixed `EpilogueOp` variants)

use std::collections::BTreeSet;

use anyhow::{bail, ensure};
use serde::{Deserialize, Serialize};

use crate::dsl::{
    codec::{CompanionNaming, FormatCodec},
    schedule::{
        KReductionOrder, L2Swizzle, LoadPolicy, MmaInst, OccupancyContract, PdlPolicy, ReduceScope,
        StagingMode, TileSchedule, WarpSpecialize,
    },
    spec::{ArgRole, KernelArgSpec, MemLayout, QuantEncoding},
    tile_ir::{IndexExpr, TileExpr, TileParam},
};

/// AbsVQ codebook geometry variant for declarative MoE vector-quantized contractions.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AbsVqVariant {
    /// 4D codebook with 256 centroids (3.0 bpw: 96 bytes per 256-element Hadamard chunk).
    V4d256,
    /// 8D codebook with 16 centroids (1.5 bpw: 48 bytes per 256-element Hadamard chunk).
    V8d16,
    /// 8D codebook with 256 centroids (2.0 bpw: 32 × u16 codes per 256-element Hadamard chunk).
    V8d256,
}

impl AbsVqVariant {
    /// Canonical `.lam` identifier.
    #[must_use]
    pub const fn keyword(self) -> &'static str {
        match self {
            Self::V4d256 => "absvq_4d256",
            Self::V8d16 => "absvq_8d16",
            Self::V8d256 => "absvq_256",
        }
    }

    /// Parses a `.lam` variant identifier.
    #[must_use]
    pub fn from_keyword(s: &str) -> Option<Self> {
        match s {
            "absvq_4d256" => Some(Self::V4d256),
            "absvq_8d16" => Some(Self::V8d16),
            "absvq_256" | "absvq_8d256" => Some(Self::V8d256),
            _ => None,
        }
    }

    /// Payload storage element encoding (`u8` for packed byte-stream 4D-256/8D-16, `u16` for 8D-256).
    #[must_use]
    pub const fn payload_encoding(self) -> QuantEncoding {
        match self {
            Self::V4d256 | Self::V8d16 => QuantEncoding::U8,
            Self::V8d256 => QuantEncoding::U16,
        }
    }

    /// Effective bits per weight (excluding per-group FP16 scales).
    #[must_use]
    pub const fn payload_bits_f64(self) -> f64 {
        match self {
            Self::V4d256 => 3.0,
            Self::V8d16 => 1.5,
            Self::V8d256 => 2.0,
        }
    }
}

/// Contraction geometry and memory indexing pattern.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ContractGeometry {
    /// Dense decode matrix-vector product `acc[row] = dot(W[row, :], x[:])` (`[m, k] x [k] -> [m]`).
    DenseGemv {
        /// Output rows (`M`).
        m: usize,
        /// Inner reduction width (`K`).
        k: usize,
    },
    /// Grouped MoE dual projection (`gate[slot, n]`, `up[slot, n]`) for `e = topk_ids[slot]`.
    GroupedMoeGateUp {
        /// Input hidden dimension (`K`).
        hidden: usize,
        /// Per-expert intermediate dimension (`N`).
        intermediate: usize,
        /// Number of routed experts per token (`top_k`).
        top_k: usize,
    },
    /// Grouped MoE down-projection + weighted combine across `top_k` routed experts:
    /// `routed[d] = sum_{slot=0..top_k} topk_weights[slot] * down_proj(slot, d)`.
    GroupedMoeDownCombine {
        /// Output hidden dimension (`H`).
        hidden: usize,
        /// Per-expert intermediate dimension (`I`).
        intermediate: usize,
        /// Number of routed experts per token (`top_k`).
        top_k: usize,
    },
    /// Grouped MoE single projection (`W1`) using pre-rotated F32 activations + AbsVQ codebook LUT.
    GroupedMoeAbsVqW1 {
        /// Input latent/hidden dimension (`latent_dim`, multiple of 256).
        hidden: usize,
        /// Per-expert intermediate dimension (`hidden_dim`).
        intermediate: usize,
        /// Number of routed experts per token (`top_k`).
        top_k: usize,
        /// AbsVQ codebook geometry (`absvq_4d256`, `absvq_8d16`, or `absvq_256`).
        variant: AbsVqVariant,
    },
    /// Grouped MoE down-projection (`W2`) + weighted combine using pre-rotated F32 activations + AbsVQ LUT.
    GroupedMoeAbsVqW2Combine {
        /// Output latent/hidden dimension (`latent_dim`).
        hidden: usize,
        /// Per-expert intermediate dimension (`hidden_dim`, multiple of 256).
        intermediate: usize,
        /// Number of routed experts per token (`top_k`).
        top_k: usize,
        /// AbsVQ codebook geometry (`absvq_4d256`, `absvq_8d16`, or `absvq_256`).
        variant: AbsVqVariant,
    },
    /// Tiled matrix-matrix contraction `acc[row, col] = dot(A[row, :], B[col, :])` (`[m, k] x [n, k]^T -> [m, n]`).
    TiledGemm {
        /// Output rows (`M`).
        m: usize,
        /// Output columns (`N`).
        n: usize,
        /// Inner reduction width (`K`).
        k: usize,
    },
    /// 2D spatial convolution contraction (NHWC activations, OHWI weights, NHWC output):
    /// `acc[oh, ow, oc] = sum_{ky, kx, ic} x[oh*stride + ky - pad, ow*stride + kx - pad, ic] * w[oc, ky, kx, ic]`.
    Conv2d {
        /// Input channels (`C_in`).
        in_ch: usize,
        /// Output channels (`C_out`).
        out_ch: usize,
        /// Input spatial height (`H_in`).
        in_h: usize,
        /// Input spatial width (`W_in`).
        in_w: usize,
        /// Convolution kernel height (`K_h`).
        kernel_h: usize,
        /// Convolution kernel width (`K_w`).
        kernel_w: usize,
        /// Spatial stride (`>= 1`).
        stride: usize,
        /// Symmetric zero padding (`>= 0`).
        pad: usize,
        /// When `true`, weights are pre-packed offline in target-optimal layout (e.g. VNNI
        /// `[ceil(out_ch/16), kh*kw*ceil(in_ch/4), 2, 8, 4]` on x86_64 CPU) so per-call weight
        /// repacking is skipped.
        #[serde(default)]
        packed_weights: bool,
    },
}

impl ContractGeometry {
    /// Short lowercase syntax keyword for `.lam` printing and diagnostics.
    #[must_use]
    pub const fn keyword(&self) -> &'static str {
        match self {
            Self::DenseGemv { .. } => "dense_gemv",
            Self::GroupedMoeGateUp { .. } => "grouped_moe_gate_up",
            Self::GroupedMoeDownCombine { .. } => "grouped_moe_down_combine",
            Self::GroupedMoeAbsVqW1 { .. } => "grouped_moe_absvq_w1",
            Self::GroupedMoeAbsVqW2Combine { .. } => "grouped_moe_absvq_w2_combine",
            Self::TiledGemm { .. } => "tiled_gemm",
            Self::Conv2d { .. } => "conv2d",
        }
    }

    /// Accumulator symbol names exposed to the [`TileExpr`] epilogue DAG.
    #[must_use]
    pub const fn accumulator_symbols(&self, has_outer_scale: bool) -> &'static [&'static str] {
        match self {
            Self::DenseGemv { .. } | Self::TiledGemm { .. } | Self::Conv2d { .. } => {
                if has_outer_scale {
                    &["acc", "outer_scale"]
                } else {
                    &["acc"]
                }
            }
            Self::GroupedMoeAbsVqW1 { .. } => &["acc"],
            Self::GroupedMoeGateUp { .. } => &["gate", "up"],
            Self::GroupedMoeDownCombine { .. } | Self::GroupedMoeAbsVqW2Combine { .. } => {
                &["routed"]
            }
        }
    }
}

/// Complete composable Contraction IR descriptor (`KernelBody::Contract`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ContractSpec {
    /// Matrix / grouped-MoE geometry and indexing scheme.
    pub geometry: ContractGeometry,
    /// Weight tensor encoding (lowered through [`FormatCodec`]).
    pub weight_enc: QuantEncoding,
    /// Activation input encoding.
    pub act_enc: QuantEncoding,
    /// Output tensor encoding.
    pub out_enc: QuantEncoding,
    /// Optional per-expert intermediate rounding (e.g. `bf16` for bit-exact Siphon MoE down-combine).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub round_expert: Option<QuantEncoding>,
    /// Typed extra epilogue parameters (e.g. `residual`, `outer_scale`, `shared_out`, `shared_gate`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub extra_params: Vec<TileParam>,
    /// Optional shared [`TileExpr`] epilogue DAG producing the scalar `f32` value stored to output.
    /// When `None`, stores the primary accumulator (`acc` or `routed`; `silu(gate) * up` for gate-up).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub epilogue: Option<TileExpr>,
}

impl ContractSpec {
    /// Returns the weight [`FormatCodec`] if supported.
    #[must_use]
    pub const fn weight_codec(&self) -> Option<FormatCodec> {
        FormatCodec::for_encoding(self.weight_enc)
    }

    /// Returns the activation [`FormatCodec`] if supported.
    #[must_use]
    pub const fn act_codec(&self) -> Option<FormatCodec> {
        FormatCodec::for_encoding(self.act_enc)
    }

    /// Returns the output [`FormatCodec`] if supported.
    #[must_use]
    pub const fn out_codec(&self) -> Option<FormatCodec> {
        FormatCodec::for_encoding(self.out_enc)
    }

    /// Constructs the exact 12-arg drop-in Qwen 4 NVFP4 grouped expert gate+up+SwiGLU decode [`ContractSpec`].
    #[must_use]
    pub fn qwen4_experts_gate_up_nvfp4_decode(
        hidden: usize,
        intermediate: usize,
        top_k: usize,
    ) -> Self {
        Self {
            geometry: ContractGeometry::GroupedMoeGateUp {
                hidden,
                intermediate,
                top_k,
            },
            weight_enc: QuantEncoding::Nvfp4,
            act_enc: QuantEncoding::Bf16,
            out_enc: QuantEncoding::Bf16,
            round_expert: None,
            extra_params: Vec::new(),
            epilogue: Some(TileExpr::silu_mul(
                TileExpr::unary(
                    crate::dsl::tile_ir::TileUnaryOp::RoundTo(QuantEncoding::Bf16),
                    TileExpr::Var("gate".to_owned()),
                ),
                TileExpr::unary(
                    crate::dsl::tile_ir::TileUnaryOp::RoundTo(QuantEncoding::Bf16),
                    TileExpr::Var("up".to_owned()),
                ),
            )),
        }
    }

    /// Constructs the exact 12-arg drop-in Qwen 4 NVFP4 grouped expert down+combine + shared gate [`ContractSpec`].
    #[must_use]
    pub fn qwen4_experts_down_combine_nvfp4_decode(
        hidden: usize,
        intermediate: usize,
        top_k: usize,
    ) -> Self {
        Self {
            geometry: ContractGeometry::GroupedMoeDownCombine {
                hidden,
                intermediate,
                top_k,
            },
            weight_enc: QuantEncoding::Nvfp4,
            act_enc: QuantEncoding::Bf16,
            out_enc: QuantEncoding::Bf16,
            round_expert: Some(QuantEncoding::Bf16),
            extra_params: vec![
                TileParam::Buffer {
                    name: "shared_out".to_owned(),
                    role: ArgRole::ActivationIn,
                    encoding: QuantEncoding::Bf16,
                    read_only: true,
                    layout: MemLayout::RowMajor,
                    shape: None,
                },
                TileParam::Buffer {
                    name: "shared_gate".to_owned(),
                    role: ArgRole::ActivationIn,
                    encoding: QuantEncoding::Bf16,
                    read_only: true,
                    layout: MemLayout::RowMajor,
                    shape: None,
                },
            ],
            epilogue: Some(TileExpr::gated_add(
                TileExpr::load_scalar("shared_gate", IndexExpr::Const(0)),
                TileExpr::load_scalar("shared_out", IndexExpr::Row),
                TileExpr::Var("routed".to_owned()),
            )),
        }
    }

    /// Returns the complete ordered CUDA C ABI parameter list (core contraction params +
    /// codec companion scale params + `extra_params` + trailing dimension scalars).
    #[expect(
        clippy::too_many_lines,
        reason = "Synthesizes exact drop-in C ABI parameter lists for all 4 ContractGeometry variants."
    )]
    #[must_use]
    pub fn full_cuda_params(&self) -> Vec<TileParam> {
        let codec = self
            .weight_codec()
            .unwrap_or_else(|| FormatCodec::for_encoding(QuantEncoding::Bf16).expect("bf16 codec"));
        let mut params = Vec::new();
        match self.geometry {
            ContractGeometry::DenseGemv { .. } => {
                params.extend(codec.abi_params(
                    "w",
                    ArgRole::ReadOnlyWeight,
                    true,
                    CompanionNaming::LongSuffix,
                ));
                params.push(TileParam::Buffer {
                    name: "x".to_owned(),
                    role: ArgRole::ActivationIn,
                    encoding: self.act_enc,
                    read_only: true,
                    layout: MemLayout::RowMajor,
                    shape: None,
                });
                params.push(TileParam::Buffer {
                    name: "out".to_owned(),
                    role: ArgRole::Output,
                    encoding: self.out_enc,
                    read_only: false,
                    layout: MemLayout::RowMajor,
                    shape: None,
                });
                params.extend(self.extra_params.iter().cloned());
                params.push(TileParam::Scalar {
                    name: "M".to_owned(),
                    encoding: QuantEncoding::I32,
                });
                params.push(TileParam::Scalar {
                    name: "K".to_owned(),
                    encoding: QuantEncoding::I32,
                });
                params.push(TileParam::Scalar {
                    name: "pdl_active".to_owned(),
                    encoding: QuantEncoding::I32,
                });
            }
            ContractGeometry::GroupedMoeGateUp { .. } => {
                params.push(TileParam::Buffer {
                    name: "x".to_owned(),
                    role: ArgRole::ActivationIn,
                    encoding: self.act_enc,
                    read_only: true,
                    layout: MemLayout::RowMajor,
                    shape: None,
                });
                params.push(TileParam::Buffer {
                    name: "topk_ids".to_owned(),
                    role: ArgRole::Metadata,
                    encoding: QuantEncoding::I32,
                    read_only: true,
                    layout: MemLayout::RowMajor,
                    shape: None,
                });
                params.extend(codec.abi_params(
                    "gate",
                    ArgRole::ReadOnlyWeight,
                    true,
                    CompanionNaming::ShortSuffix,
                ));
                params.extend(codec.abi_params(
                    "up",
                    ArgRole::ReadOnlyWeight,
                    true,
                    CompanionNaming::ShortSuffix,
                ));
                params.push(TileParam::Buffer {
                    name: "mid".to_owned(),
                    role: ArgRole::Output,
                    encoding: self.out_enc,
                    read_only: false,
                    layout: MemLayout::RowMajor,
                    shape: None,
                });
                params.extend(self.extra_params.iter().cloned());
                params.push(TileParam::Scalar {
                    name: "top_k".to_owned(),
                    encoding: QuantEncoding::I32,
                });
                params.push(TileParam::Scalar {
                    name: "inter".to_owned(),
                    encoding: QuantEncoding::I32,
                });
                params.push(TileParam::Scalar {
                    name: "hidden".to_owned(),
                    encoding: QuantEncoding::I32,
                });
            }
            ContractGeometry::GroupedMoeDownCombine { .. } => {
                params.push(TileParam::Buffer {
                    name: "mid".to_owned(),
                    role: ArgRole::ActivationIn,
                    encoding: self.act_enc,
                    read_only: true,
                    layout: MemLayout::RowMajor,
                    shape: None,
                });
                params.push(TileParam::Buffer {
                    name: "topk_ids".to_owned(),
                    role: ArgRole::Metadata,
                    encoding: QuantEncoding::I32,
                    read_only: true,
                    layout: MemLayout::RowMajor,
                    shape: None,
                });
                params.push(TileParam::Buffer {
                    name: "topk_weights".to_owned(),
                    role: ArgRole::Metadata,
                    encoding: QuantEncoding::F32,
                    read_only: true,
                    layout: MemLayout::RowMajor,
                    shape: None,
                });
                params.extend(codec.abi_params(
                    "down",
                    ArgRole::ReadOnlyWeight,
                    true,
                    CompanionNaming::ShortSuffix,
                ));
                // Place extra_params (e.g. shared_out, shared_gate) right before `out`
                // to preserve the exact 12-arg Siphon `qwen4_experts_down_combine_nvfp4_decode` ABI.
                params.extend(self.extra_params.iter().cloned());
                params.push(TileParam::Buffer {
                    name: "out".to_owned(),
                    role: ArgRole::Output,
                    encoding: self.out_enc,
                    read_only: false,
                    layout: MemLayout::RowMajor,
                    shape: None,
                });
                params.push(TileParam::Scalar {
                    name: "top_k".to_owned(),
                    encoding: QuantEncoding::I32,
                });
                params.push(TileParam::Scalar {
                    name: "inter".to_owned(),
                    encoding: QuantEncoding::I32,
                });
                params.push(TileParam::Scalar {
                    name: "hidden".to_owned(),
                    encoding: QuantEncoding::I32,
                });
            }
            ContractGeometry::GroupedMoeAbsVqW1 { variant, .. } => {
                params.push(TileParam::Buffer {
                    name: "latent_rot".to_owned(),
                    role: ArgRole::ActivationIn,
                    encoding: self.act_enc,
                    read_only: true,
                    layout: MemLayout::RowMajor,
                    shape: None,
                });
                params.push(TileParam::Buffer {
                    name: "topk_ids".to_owned(),
                    role: ArgRole::Metadata,
                    encoding: QuantEncoding::U32,
                    read_only: true,
                    layout: MemLayout::RowMajor,
                    shape: None,
                });
                params.push(TileParam::Buffer {
                    name: "w1_q".to_owned(),
                    role: ArgRole::ReadOnlyWeight,
                    encoding: variant.payload_encoding(),
                    read_only: true,
                    layout: MemLayout::RowMajor,
                    shape: None,
                });
                params.push(TileParam::Buffer {
                    name: "w1_s".to_owned(),
                    role: ArgRole::ReadOnlyWeight,
                    encoding: QuantEncoding::F16,
                    read_only: true,
                    layout: MemLayout::RowMajor,
                    shape: None,
                });
                params.push(TileParam::Buffer {
                    name: "cb_u8".to_owned(),
                    role: ArgRole::ReadOnlyWeight,
                    encoding: QuantEncoding::U8,
                    read_only: true,
                    layout: MemLayout::RowMajor,
                    shape: None,
                });
                params.push(TileParam::Buffer {
                    name: "expert_hidden".to_owned(),
                    role: ArgRole::Output,
                    encoding: self.out_enc,
                    read_only: false,
                    layout: MemLayout::RowMajor,
                    shape: None,
                });
                params.push(TileParam::Scalar {
                    name: "num_tokens".to_owned(),
                    encoding: QuantEncoding::U32,
                });
                params.push(TileParam::Scalar {
                    name: "topk".to_owned(),
                    encoding: QuantEncoding::U32,
                });
                params.push(TileParam::Scalar {
                    name: "latent_dim".to_owned(),
                    encoding: QuantEncoding::U32,
                });
                params.push(TileParam::Scalar {
                    name: "hidden_dim".to_owned(),
                    encoding: QuantEncoding::U32,
                });
                params.push(TileParam::Scalar {
                    name: "group_shift".to_owned(),
                    encoding: QuantEncoding::U32,
                });
                params.extend(self.extra_params.iter().cloned());
            }
            ContractGeometry::GroupedMoeAbsVqW2Combine { variant, .. } => {
                params.push(TileParam::Buffer {
                    name: "hidden_rot".to_owned(),
                    role: ArgRole::ActivationIn,
                    encoding: self.act_enc,
                    read_only: true,
                    layout: MemLayout::RowMajor,
                    shape: None,
                });
                params.push(TileParam::Buffer {
                    name: "topk_ids".to_owned(),
                    role: ArgRole::Metadata,
                    encoding: QuantEncoding::U32,
                    read_only: true,
                    layout: MemLayout::RowMajor,
                    shape: None,
                });
                params.push(TileParam::Buffer {
                    name: "topk_weights".to_owned(),
                    role: ArgRole::Metadata,
                    encoding: QuantEncoding::F32,
                    read_only: true,
                    layout: MemLayout::RowMajor,
                    shape: None,
                });
                params.push(TileParam::Buffer {
                    name: "w2_q".to_owned(),
                    role: ArgRole::ReadOnlyWeight,
                    encoding: variant.payload_encoding(),
                    read_only: true,
                    layout: MemLayout::RowMajor,
                    shape: None,
                });
                params.push(TileParam::Buffer {
                    name: "w2_s".to_owned(),
                    role: ArgRole::ReadOnlyWeight,
                    encoding: QuantEncoding::F16,
                    read_only: true,
                    layout: MemLayout::RowMajor,
                    shape: None,
                });
                params.push(TileParam::Buffer {
                    name: "cb_u8".to_owned(),
                    role: ArgRole::ReadOnlyWeight,
                    encoding: QuantEncoding::U8,
                    read_only: true,
                    layout: MemLayout::RowMajor,
                    shape: None,
                });
                params.push(TileParam::Buffer {
                    name: "latent_out".to_owned(),
                    role: ArgRole::Output,
                    encoding: self.out_enc,
                    read_only: false,
                    layout: MemLayout::RowMajor,
                    shape: None,
                });
                params.push(TileParam::Scalar {
                    name: "num_tokens".to_owned(),
                    encoding: QuantEncoding::U32,
                });
                params.push(TileParam::Scalar {
                    name: "topk".to_owned(),
                    encoding: QuantEncoding::U32,
                });
                params.push(TileParam::Scalar {
                    name: "latent_dim".to_owned(),
                    encoding: QuantEncoding::U32,
                });
                params.push(TileParam::Scalar {
                    name: "hidden_dim".to_owned(),
                    encoding: QuantEncoding::U32,
                });
                params.push(TileParam::Scalar {
                    name: "group_shift".to_owned(),
                    encoding: QuantEncoding::U32,
                });
                params.extend(self.extra_params.iter().cloned());
            }
            ContractGeometry::TiledGemm { .. } => {
                params.push(TileParam::Buffer {
                    name: "a".to_owned(),
                    role: ArgRole::ActivationIn,
                    encoding: self.act_enc,
                    read_only: true,
                    layout: MemLayout::RowMajor,
                    shape: None,
                });
                params.extend(codec.abi_params(
                    "b",
                    ArgRole::ReadOnlyWeight,
                    true,
                    CompanionNaming::LongSuffix,
                ));
                params.push(TileParam::Buffer {
                    name: "c".to_owned(),
                    role: ArgRole::Output,
                    encoding: self.out_enc,
                    read_only: false,
                    layout: MemLayout::RowMajor,
                    shape: None,
                });
                params.extend(self.extra_params.iter().cloned());
                params.push(TileParam::Scalar {
                    name: "M".to_owned(),
                    encoding: QuantEncoding::I32,
                });
                params.push(TileParam::Scalar {
                    name: "N".to_owned(),
                    encoding: QuantEncoding::I32,
                });
                params.push(TileParam::Scalar {
                    name: "K".to_owned(),
                    encoding: QuantEncoding::I32,
                });
                params.push(TileParam::Scalar {
                    name: "pdl_active".to_owned(),
                    encoding: QuantEncoding::I32,
                });
            }
            ContractGeometry::Conv2d { .. } => {
                params.push(TileParam::Buffer {
                    name: "x".to_owned(),
                    role: ArgRole::ActivationIn,
                    encoding: self.act_enc,
                    read_only: true,
                    layout: MemLayout::RowMajor,
                    shape: None,
                });
                params.push(TileParam::Buffer {
                    name: "w".to_owned(),
                    role: ArgRole::ReadOnlyWeight,
                    encoding: self.weight_enc,
                    read_only: true,
                    layout: MemLayout::RowMajor,
                    shape: None,
                });
                params.push(TileParam::Buffer {
                    name: "out".to_owned(),
                    role: ArgRole::Output,
                    encoding: self.out_enc,
                    read_only: false,
                    layout: MemLayout::RowMajor,
                    shape: None,
                });
                params.extend(self.extra_params.iter().cloned());
                for name in ["in_h", "in_w", "in_ch", "out_ch", "out_h", "out_w"] {
                    params.push(TileParam::Scalar {
                        name: name.to_owned(),
                        encoding: QuantEncoding::I32,
                    });
                }
            }
        }
        params
    }

    /// Converts the full CUDA ABI into `(args, scalars, param_is_arg)` for `codegen_rust` and
    /// `typecheck`.
    #[must_use]
    pub fn to_cuda_abi(&self) -> (Vec<KernelArgSpec>, Vec<(String, String)>, Vec<bool>) {
        let full = self.full_cuda_params();
        let mut args = Vec::new();
        let mut scalars = Vec::new();
        let mut param_is_arg = Vec::with_capacity(full.len());
        for p in full {
            match p {
                TileParam::Buffer {
                    name,
                    role,
                    encoding,
                    read_only,
                    layout,
                    shape,
                } => {
                    args.push(KernelArgSpec {
                        name,
                        role,
                        encoding,
                        layout,
                        read_only,
                        shape,
                    });
                    param_is_arg.push(true);
                }
                TileParam::Scalar { name, encoding } => {
                    let c_ty = match encoding {
                        QuantEncoding::I32 => "int",
                        QuantEncoding::U32 => "uint32_t",
                        QuantEncoding::I64 => "int64_t",
                        QuantEncoding::U64 => "uint64_t",
                        QuantEncoding::F32 => "float",
                        QuantEncoding::F64 => "double",
                        other => other.cuda_storage_type(),
                    };
                    scalars.push((c_ty.to_owned(), name));
                    param_is_arg.push(false);
                }
            }
        }
        (args, scalars, param_is_arg)
    }

    /// Pointer parameter names safe for pre-`ACQBULK` loads and `.CONSTANT` caching under PDL.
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
        // In GroupedMoeDownCombine, topk_ids and topk_weights are produced by the router before
        // gate_up executes, making them safe to preload alongside down_w/down_s/down_s2 before
        // down_combine's pdl_wait() on gate_up's `mid` output.
        if matches!(
            self.geometry,
            ContractGeometry::GroupedMoeDownCombine { .. }
        ) {
            out.insert("topk_ids".to_owned());
            out.insert("topk_weights".to_owned());
        }
        out
    }

    /// Synthesizes a target-optimal default [`TileSchedule`] when omitted in `.lam` source.
    #[expect(
        clippy::too_many_lines,
        reason = "Synthesizes target-optimal schedules across all 6 ContractGeometry variants."
    )]
    #[must_use]
    pub fn default_schedule(&self, pdl: PdlPolicy, occupancy: OccupancyContract) -> TileSchedule {
        match self.geometry {
            ContractGeometry::DenseGemv { k, .. } => TileSchedule {
                block_threads: 128,
                rows_per_warp: 2,
                tile_m: 8,
                tile_n: 1,
                tile_k: (k as u32).clamp(32, 256),
                split_k: 1,
                vec_bytes: 16,
                unroll: 4,
                load_policy: LoadPolicy::EvictFirstL2,
                stages: 2,
                preload_stages: if pdl.enabled && pdl.wait_after_preload {
                    2
                } else {
                    0
                },
                reduce_scope: ReduceScope::Warp,
                mma: MmaInst::None,
                staging: StagingMode::Smem,
                pdl,
                occupancy,
                k_reduce: KReductionOrder::Default,
                l2_swizzle: L2Swizzle::None,
                warp_spec: WarpSpecialize::None,
            },
            ContractGeometry::GroupedMoeGateUp { hidden, .. } => TileSchedule {
                block_threads: 128,
                rows_per_warp: 1,
                tile_m: 4,
                tile_n: 1,
                tile_k: (hidden as u32).clamp(32, 2048),
                split_k: 1,
                vec_bytes: 16,
                unroll: 4,
                load_policy: LoadPolicy::EvictFirstL2,
                stages: 2,
                preload_stages: 2,
                reduce_scope: ReduceScope::Warp,
                mma: MmaInst::None,
                staging: StagingMode::Smem,
                pdl,
                occupancy,
                k_reduce: KReductionOrder::Default,
                l2_swizzle: L2Swizzle::None,
                warp_spec: WarpSpecialize::None,
            },
            ContractGeometry::GroupedMoeDownCombine { intermediate, .. } => TileSchedule {
                block_threads: 128,
                rows_per_warp: 1,
                tile_m: 4,
                tile_n: 1,
                tile_k: (intermediate as u32).clamp(32, 512),
                split_k: 1,
                vec_bytes: 16,
                unroll: 4,
                load_policy: LoadPolicy::EvictFirstL2,
                stages: 2,
                preload_stages: 2,
                reduce_scope: ReduceScope::Warp,
                mma: MmaInst::None,
                staging: StagingMode::Smem,
                pdl,
                occupancy,
                k_reduce: KReductionOrder::Default,
                l2_swizzle: L2Swizzle::None,
                warp_spec: WarpSpecialize::None,
            },
            ContractGeometry::GroupedMoeAbsVqW1 { .. } => TileSchedule {
                block_threads: 128,
                rows_per_warp: 1,
                tile_m: 4,
                tile_n: 1,
                tile_k: 256,
                split_k: 1,
                vec_bytes: 16,
                unroll: 4,
                load_policy: LoadPolicy::CachedCa,
                stages: 1,
                preload_stages: 0,
                reduce_scope: ReduceScope::Warp,
                mma: MmaInst::None,
                staging: StagingMode::Smem,
                pdl,
                occupancy,
                k_reduce: KReductionOrder::Default,
                l2_swizzle: L2Swizzle::None,
                warp_spec: WarpSpecialize::None,
            },
            ContractGeometry::GroupedMoeAbsVqW2Combine { .. } => TileSchedule {
                block_threads: 160,
                rows_per_warp: 1,
                tile_m: 1,
                tile_n: 1,
                tile_k: 256,
                split_k: 5,
                vec_bytes: 16,
                unroll: 4,
                load_policy: LoadPolicy::CachedCa,
                stages: 1,
                preload_stages: 0,
                reduce_scope: ReduceScope::Warp,
                mma: MmaInst::None,
                staging: StagingMode::Smem,
                pdl,
                occupancy,
                k_reduce: KReductionOrder::Default,
                l2_swizzle: L2Swizzle::None,
                warp_spec: WarpSpecialize::None,
            },
            ContractGeometry::TiledGemm { .. } => TileSchedule {
                block_threads: 128,
                rows_per_warp: 1,
                tile_m: 64,
                tile_n: 64,
                tile_k: 32,
                split_k: 1,
                vec_bytes: 16,
                unroll: 4,
                load_policy: LoadPolicy::CachedCa,
                stages: 2,
                preload_stages: 0,
                reduce_scope: ReduceScope::Warp,
                mma: MmaInst::None,
                staging: StagingMode::Smem,
                pdl,
                occupancy,
                k_reduce: KReductionOrder::Default,
                l2_swizzle: L2Swizzle::None,
                warp_spec: WarpSpecialize::None,
            },
            ContractGeometry::Conv2d { .. } => TileSchedule {
                block_threads: 64,
                rows_per_warp: 1,
                tile_m: 6,
                tile_n: 16,
                tile_k: 4,
                split_k: 1,
                vec_bytes: 16,
                unroll: 2,
                load_policy: LoadPolicy::CachedCa,
                stages: 1,
                preload_stages: 0,
                reduce_scope: ReduceScope::Warp,
                mma: MmaInst::None,
                staging: StagingMode::Smem,
                pdl,
                occupancy,
                k_reduce: KReductionOrder::Default,
                l2_swizzle: L2Swizzle::None,
                warp_spec: WarpSpecialize::None,
            },
        }
    }

    /// Computes default launch grid `[gx, gy, gz]` for a given [`TileSchedule`].
    #[must_use]
    pub fn default_grid(&self, sched: &TileSchedule) -> [u32; 3] {
        let warps = (sched.block_threads / 32).max(1);
        let rpw = sched.rows_per_warp.max(1);
        match self.geometry {
            ContractGeometry::DenseGemv { m, .. } => [
                (m as u32).div_ceil(warps * rpw).max(1),
                1,
                sched.split_k.max(1),
            ],
            ContractGeometry::GroupedMoeGateUp {
                intermediate,
                top_k,
                ..
            } => [
                ((top_k * intermediate) as u32).div_ceil(warps * rpw).max(1),
                1,
                1,
            ],
            ContractGeometry::GroupedMoeDownCombine { hidden, .. } => {
                [(hidden as u32).div_ceil(warps * rpw).max(1), 1, 1]
            }
            ContractGeometry::GroupedMoeAbsVqW1 {
                intermediate,
                top_k,
                ..
            } => [
                (intermediate as u32).div_ceil(warps).max(1),
                top_k as u32,
                1,
            ],
            ContractGeometry::GroupedMoeAbsVqW2Combine { hidden, .. } => {
                let split_slot = sched.split_k.clamp(1, warps);
                let out_per_cta = (warps / split_slot).max(1);
                [(hidden as u32).div_ceil(out_per_cta).max(1), 1, 1]
            }
            ContractGeometry::TiledGemm { m, n, .. } => {
                let tm = sched.tile_m.max(16);
                let tn = sched.tile_n.max(16);
                [
                    (n as u32).div_ceil(tn).max(1),
                    (m as u32).div_ceil(tm).max(1),
                    1,
                ]
            }
            ContractGeometry::Conv2d {
                out_ch,
                in_h,
                in_w,
                kernel_h,
                kernel_w,
                stride,
                pad,
                ..
            } => {
                let oh = (in_h + 2 * pad).saturating_sub(kernel_h) / stride.max(1) + 1;
                let ow = (in_w + 2 * pad).saturating_sub(kernel_w) / stride.max(1) + 1;
                let pixels = (oh * ow) as u32;
                let oc = out_ch as u32;
                [oc.div_ceil(16).max(1), pixels.div_ceil(16).max(1), 1]
            }
        }
    }

    /// Estimates floating-point operations (2 * MACs) for roofline cost modeling.
    #[must_use]
    pub fn estimate_flops(&self) -> f64 {
        match self.geometry {
            ContractGeometry::DenseGemv { m, k } => 2.0 * (m as f64) * (k as f64),
            ContractGeometry::GroupedMoeGateUp {
                hidden,
                intermediate,
                top_k,
            } => 4.0 * (top_k as f64) * (intermediate as f64) * (hidden as f64),
            ContractGeometry::GroupedMoeDownCombine {
                hidden,
                intermediate,
                top_k,
            }
            | ContractGeometry::GroupedMoeAbsVqW1 {
                hidden,
                intermediate,
                top_k,
                ..
            }
            | ContractGeometry::GroupedMoeAbsVqW2Combine {
                hidden,
                intermediate,
                top_k,
                ..
            } => 2.0 * (top_k as f64) * (hidden as f64) * (intermediate as f64),
            ContractGeometry::TiledGemm { m, n, k } => 2.0 * (m as f64) * (n as f64) * (k as f64),
            ContractGeometry::Conv2d {
                in_ch,
                out_ch,
                in_h,
                in_w,
                kernel_h,
                kernel_w,
                stride,
                pad,
                ..
            } => {
                let oh = (in_h + 2 * pad).saturating_sub(kernel_h) / stride.max(1) + 1;
                let ow = (in_w + 2 * pad).saturating_sub(kernel_w) / stride.max(1) + 1;
                2.0 * (oh as f64)
                    * (ow as f64)
                    * (out_ch as f64)
                    * (in_ch as f64)
                    * (kernel_h as f64)
                    * (kernel_w as f64)
            }
        }
    }

    /// Estimates DRAM bytes transferred (weights + scales + activations + output).
    #[must_use]
    pub fn estimate_bytes(&self) -> f64 {
        let w_bits = self.weight_enc.payload_bits() as f64;
        let s_bits = match self.weight_enc {
            QuantEncoding::Nvfp4 | QuantEncoding::Int4G64 => 0.5,
            QuantEncoding::Mxfp8 => 8.0 / 32.0,
            _ => 0.0,
        };
        let eff_w_bytes = (w_bits + s_bits) / 8.0;
        let a_bytes = (self.act_enc.payload_bits() as f64) / 8.0;
        let o_bytes = (self.out_enc.payload_bits() as f64) / 8.0;
        match self.geometry {
            ContractGeometry::DenseGemv { m, k } => {
                (m as f64) * (k as f64) * eff_w_bytes + (k as f64) * a_bytes + (m as f64) * o_bytes
            }
            ContractGeometry::GroupedMoeGateUp {
                hidden,
                intermediate,
                top_k,
            } => {
                2.0 * (top_k as f64) * (intermediate as f64) * (hidden as f64) * eff_w_bytes
                    + (hidden as f64) * a_bytes
                    + (top_k as f64) * (intermediate as f64) * o_bytes
            }
            ContractGeometry::GroupedMoeDownCombine {
                hidden,
                intermediate,
                top_k,
            } => {
                (top_k as f64) * (hidden as f64) * (intermediate as f64) * eff_w_bytes
                    + (top_k as f64) * (intermediate as f64) * a_bytes
                    + (hidden as f64) * o_bytes
            }
            ContractGeometry::GroupedMoeAbsVqW1 {
                hidden,
                intermediate,
                top_k,
                variant,
            } => {
                let eff = (variant.payload_bits_f64() + 0.25) / 8.0;
                (top_k as f64) * (intermediate as f64) * (hidden as f64) * eff
                    + (hidden as f64) * a_bytes
                    + (top_k as f64) * (intermediate as f64) * o_bytes
            }
            ContractGeometry::GroupedMoeAbsVqW2Combine {
                hidden,
                intermediate,
                top_k,
                variant,
            } => {
                let eff = (variant.payload_bits_f64() + 0.25) / 8.0;
                (top_k as f64) * (hidden as f64) * (intermediate as f64) * eff
                    + (top_k as f64) * (intermediate as f64) * a_bytes
                    + (hidden as f64) * o_bytes
            }
            ContractGeometry::TiledGemm { m, n, k } => {
                (m as f64) * (k as f64) * a_bytes
                    + (n as f64) * (k as f64) * eff_w_bytes
                    + (m as f64) * (n as f64) * o_bytes
            }
            ContractGeometry::Conv2d {
                in_ch,
                out_ch,
                in_h,
                in_w,
                kernel_h,
                kernel_w,
                stride,
                pad,
                ..
            } => {
                let oh = (in_h + 2 * pad).saturating_sub(kernel_h) / stride.max(1) + 1;
                let ow = (in_w + 2 * pad).saturating_sub(kernel_w) / stride.max(1) + 1;
                (in_h as f64) * (in_w as f64) * (in_ch as f64) * a_bytes
                    + (out_ch as f64)
                        * (in_ch as f64)
                        * (kernel_h as f64)
                        * (kernel_w as f64)
                        * eff_w_bytes
                    + (oh as f64) * (ow as f64) * (out_ch as f64) * o_bytes
            }
        }
    }

    /// Validates formats, geometry bounds, parameter uniqueness, and epilogue DAG well-formedness.
    #[expect(
        clippy::too_many_lines,
        reason = "Validates formats, geometry invariants, ABI uniqueness, and epilogue symbols across all ContractGeometry variants."
    )]
    pub fn validate(&self) -> anyhow::Result<()> {
        let is_absvq = matches!(
            self.geometry,
            ContractGeometry::GroupedMoeAbsVqW1 { .. }
                | ContractGeometry::GroupedMoeAbsVqW2Combine { .. }
        );
        let is_conv2d = matches!(self.geometry, ContractGeometry::Conv2d { .. });
        if !is_absvq {
            ensure!(
                self.weight_codec().is_some(),
                "Contract weight encoding `{:?}` is not supported by FormatCodec",
                self.weight_enc
            );
        }
        ensure!(
            self.act_codec().is_some() || (is_conv2d && self.act_enc == QuantEncoding::U8),
            "Contract activation encoding `{:?}` is not supported by FormatCodec",
            self.act_enc
        );
        ensure!(
            self.out_codec().is_some() || (is_conv2d && self.out_enc == QuantEncoding::U8),
            "Contract output encoding `{:?}` is not supported by FormatCodec",
            self.out_enc
        );
        match self.geometry {
            ContractGeometry::DenseGemv { m, k } => {
                ensure!(m > 0 && k > 0, "DenseGemv requires m > 0 and k > 0");
            }
            ContractGeometry::GroupedMoeGateUp {
                hidden,
                intermediate,
                top_k,
            } => {
                ensure!(
                    hidden > 0 && intermediate > 0 && top_k > 0,
                    "GroupedMoeGateUp requires hidden, intermediate, top_k > 0"
                );
            }
            ContractGeometry::GroupedMoeDownCombine {
                hidden,
                intermediate,
                top_k,
            } => {
                ensure!(
                    hidden > 0 && intermediate > 0 && top_k > 0,
                    "GroupedMoeDownCombine requires hidden, intermediate, top_k > 0"
                );
            }
            ContractGeometry::GroupedMoeAbsVqW1 {
                hidden,
                intermediate,
                top_k,
                ..
            } => {
                ensure!(
                    hidden > 0 && hidden.is_multiple_of(256) && intermediate > 0 && top_k > 0,
                    "GroupedMoeAbsVqW1 requires hidden > 0 (multiple of 256), intermediate > 0, top_k > 0"
                );
            }
            ContractGeometry::GroupedMoeAbsVqW2Combine {
                hidden,
                intermediate,
                top_k,
                ..
            } => {
                ensure!(
                    hidden > 0 && intermediate > 0 && intermediate.is_multiple_of(256) && top_k > 0,
                    "GroupedMoeAbsVqW2Combine requires hidden > 0, intermediate > 0 (multiple of 256), top_k > 0"
                );
            }
            ContractGeometry::TiledGemm { m, n, k } => {
                ensure!(m > 0 && n > 0 && k > 0, "TiledGemm requires m, n, k > 0");
            }
            ContractGeometry::Conv2d {
                in_ch,
                out_ch,
                in_h,
                in_w,
                kernel_h,
                kernel_w,
                stride,
                pad,
                ..
            } => {
                ensure!(
                    in_ch > 0
                        && out_ch > 0
                        && in_h > 0
                        && in_w > 0
                        && kernel_h > 0
                        && kernel_w > 0
                        && stride > 0,
                    "Conv2d requires positive in_ch, out_ch, in_h, in_w, kernel_h, kernel_w, stride"
                );
                ensure!(
                    in_h + 2 * pad >= kernel_h && in_w + 2 * pad >= kernel_w,
                    "Conv2d kernel ({kernel_h}x{kernel_w}) exceeds padded input ({in_h}x{in_w} + 2*{pad})"
                );
            }
        }

        // Verify no duplicate parameter names across core + extra params.
        let mut seen = BTreeSet::new();
        let mut bufs = BTreeSet::new();
        let mut scalars = BTreeSet::new();
        for p in self.full_cuda_params() {
            let name = p.name().to_owned();
            ensure!(!name.is_empty(), "Contract parameter name cannot be empty");
            ensure!(
                seen.insert(name.clone()),
                "duplicate Contract parameter `{name}` (collides with synthesized core ABI)"
            );
            match p {
                TileParam::Buffer { .. } => {
                    bufs.insert(name);
                }
                TileParam::Scalar { .. } => {
                    scalars.insert(name);
                }
            }
        }

        if let Some(epilogue) = &self.epilogue {
            let has_outer = self
                .weight_codec()
                .is_some_and(FormatCodec::has_outer_scale);
            let mut acc_syms: BTreeSet<&str> = self
                .geometry
                .accumulator_symbols(has_outer)
                .iter()
                .copied()
                .collect();
            // Also allow `outer_scale` if user declared an extra param with that name.
            if scalars.contains("outer_scale") {
                acc_syms.insert("outer_scale");
            }
            validate_epilogue_expr(epilogue, &acc_syms, &bufs, &scalars)?;
        }
        Ok(())
    }
}

fn validate_epilogue_expr(
    expr: &TileExpr,
    acc_syms: &BTreeSet<&str>,
    bufs: &BTreeSet<String>,
    scalars: &BTreeSet<String>,
) -> anyhow::Result<()> {
    match expr {
        TileExpr::Var(name) => {
            if !acc_syms.contains(name.as_str()) && !scalars.contains(name) {
                bail!(
                    "Contract epilogue references unknown symbol `{name}`; available symbols: {acc_syms:?}"
                );
            }
        }
        TileExpr::Param(name) => {
            ensure!(
                scalars.contains(name) || acc_syms.contains(name.as_str()),
                "Contract epilogue references unknown scalar parameter `{name}`"
            );
        }
        TileExpr::LoadScalar { buf, index } => {
            ensure!(
                bufs.contains(buf),
                "Contract epilogue `load_scalar` references unknown buffer `{buf}`"
            );
            validate_epilogue_index(index, bufs, scalars)?;
        }
        TileExpr::LoadScalarOpt {
            buf,
            index,
            default,
        } => {
            ensure!(
                bufs.contains(buf),
                "Contract epilogue `load_scalar_or` references unknown buffer `{buf}`"
            );
            validate_epilogue_index(index, bufs, scalars)?;
            validate_epilogue_expr(default, acc_syms, bufs, scalars)?;
        }
        TileExpr::Select {
            cond,
            then_val,
            else_val,
        } => {
            validate_epilogue_expr(cond, acc_syms, bufs, scalars)?;
            validate_epilogue_expr(then_val, acc_syms, bufs, scalars)?;
            validate_epilogue_expr(else_val, acc_syms, bufs, scalars)?;
        }
        TileExpr::LoadTile { buf, base } => {
            ensure!(
                bufs.contains(buf),
                "Contract epilogue `load_tile` references unknown buffer `{buf}`"
            );
            validate_epilogue_index(base, bufs, scalars)?;
        }
        TileExpr::ConstF32(_) | TileExpr::ConstI32(_) | TileExpr::IndexAsF32(_) => {}
        TileExpr::Unary { operand, .. } => {
            validate_epilogue_expr(operand, acc_syms, bufs, scalars)?;
        }
        TileExpr::Binary { lhs, rhs, .. } => {
            validate_epilogue_expr(lhs, acc_syms, bufs, scalars)?;
            validate_epilogue_expr(rhs, acc_syms, bufs, scalars)?;
        }
        TileExpr::Fma { a, b, c } => {
            validate_epilogue_expr(a, acc_syms, bufs, scalars)?;
            validate_epilogue_expr(b, acc_syms, bufs, scalars)?;
            validate_epilogue_expr(c, acc_syms, bufs, scalars)?;
        }
        TileExpr::LoadPtrTile { .. } => {
            bail!("Contract scalar epilogue DAG does not permit `load_ptr_tile` expressions");
        }
        TileExpr::Reduce { .. } | TileExpr::Mean(_) | TileExpr::Fwht256(_) => {
            bail!(
                "Contract scalar epilogue DAG does not permit CTA-wide `reduce`/`mean` expressions"
            );
        }
        TileExpr::Macro { op, args } => {
            ensure!(
                args.len() == op.arity(),
                "Contract epilogue `{}` expects {} argument(s), got {}",
                op.name(),
                op.arity(),
                args.len()
            );
            ensure!(
                !op.introduces_reduction(),
                "Contract scalar epilogue DAG does not permit reduction macro `{}`",
                op.name()
            );
            for arg in args {
                validate_epilogue_expr(arg, acc_syms, bufs, scalars)?;
            }
        }
    }
    Ok(())
}

fn validate_epilogue_index(
    index: &IndexExpr,
    bufs: &BTreeSet<String>,
    scalars: &BTreeSet<String>,
) -> anyhow::Result<()> {
    match index {
        IndexExpr::Const(_)
        | IndexExpr::Row
        | IndexExpr::Group
        | IndexExpr::Elem
        | IndexExpr::GridRows
        | IndexExpr::GridGroups => Ok(()),
        IndexExpr::Param(name) => {
            ensure!(
                scalars.contains(name),
                "Contract epilogue index references unknown scalar `{name}`"
            );
            Ok(())
        }
        IndexExpr::LoopVar(name) => {
            bail!("Contract epilogue index cannot reference loop variable `{name}`")
        }
        IndexExpr::LoadInt { buf, index } => {
            ensure!(
                bufs.contains(buf),
                "Contract epilogue `load_idx` references unknown buffer `{buf}`"
            );
            validate_epilogue_index(index, bufs, scalars)
        }
        IndexExpr::LoadPtrInt { ptr, index, .. } => {
            validate_epilogue_index(ptr, bufs, scalars)?;
            validate_epilogue_index(index, bufs, scalars)
        }
        IndexExpr::Select {
            then_val, else_val, ..
        } => {
            validate_epilogue_index(then_val, bufs, scalars)?;
            validate_epilogue_index(else_val, bufs, scalars)
        }
        IndexExpr::Add(a, b)
        | IndexExpr::Sub(a, b)
        | IndexExpr::Mul(a, b)
        | IndexExpr::Div(a, b)
        | IndexExpr::Mod(a, b) => {
            validate_epilogue_index(a, bufs, scalars)?;
            validate_epilogue_index(b, bufs, scalars)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dsl::tile_ir::{TileBinaryOp, TileUnaryOp};

    #[test]
    fn down_combine_abi_matches_exact_12_arg_siphon_signature() {
        let spec = ContractSpec {
            geometry: ContractGeometry::GroupedMoeDownCombine {
                hidden: 2048,
                intermediate: 512,
                top_k: 8,
            },
            weight_enc: QuantEncoding::Nvfp4,
            act_enc: QuantEncoding::Bf16,
            out_enc: QuantEncoding::Bf16,
            round_expert: Some(QuantEncoding::Bf16),
            extra_params: vec![
                TileParam::Buffer {
                    name: "shared_out".to_owned(),
                    role: ArgRole::ActivationIn,
                    encoding: QuantEncoding::Bf16,
                    read_only: true,
                    layout: MemLayout::RowMajor,
                    shape: None,
                },
                TileParam::Buffer {
                    name: "shared_gate".to_owned(),
                    role: ArgRole::ActivationIn,
                    encoding: QuantEncoding::Bf16,
                    read_only: true,
                    layout: MemLayout::RowMajor,
                    shape: None,
                },
            ],
            epilogue: Some(TileExpr::Fma {
                a: Box::new(TileExpr::Unary {
                    op: TileUnaryOp::Sigmoid,
                    operand: Box::new(TileExpr::LoadScalar {
                        buf: "shared_gate".to_owned(),
                        index: IndexExpr::Const(0),
                    }),
                }),
                b: Box::new(TileExpr::LoadScalar {
                    buf: "shared_out".to_owned(),
                    index: IndexExpr::Row,
                }),
                c: Box::new(TileExpr::Var("routed".to_owned())),
            }),
        };
        spec.validate().expect("valid down_combine spec");
        let names: Vec<String> = spec
            .full_cuda_params()
            .into_iter()
            .map(|p| p.name().to_owned())
            .collect();
        assert_eq!(
            names,
            vec![
                "mid",
                "topk_ids",
                "topk_weights",
                "down_w",
                "down_s",
                "down_s2",
                "shared_out",
                "shared_gate",
                "out",
                "top_k",
                "inter",
                "hidden"
            ]
        );
    }

    #[test]
    fn gate_up_abi_matches_exact_12_arg_siphon_signature() {
        let spec = ContractSpec {
            geometry: ContractGeometry::GroupedMoeGateUp {
                hidden: 2048,
                intermediate: 512,
                top_k: 8,
            },
            weight_enc: QuantEncoding::Nvfp4,
            act_enc: QuantEncoding::Bf16,
            out_enc: QuantEncoding::Bf16,
            round_expert: None,
            extra_params: Vec::new(),
            epilogue: Some(TileExpr::Binary {
                op: TileBinaryOp::Mul,
                lhs: Box::new(TileExpr::Unary {
                    op: TileUnaryOp::Silu,
                    operand: Box::new(TileExpr::Unary {
                        op: TileUnaryOp::RoundTo(QuantEncoding::Bf16),
                        operand: Box::new(TileExpr::Var("gate".to_owned())),
                    }),
                }),
                rhs: Box::new(TileExpr::Unary {
                    op: TileUnaryOp::RoundTo(QuantEncoding::Bf16),
                    operand: Box::new(TileExpr::Var("up".to_owned())),
                }),
            }),
        };
        spec.validate().expect("valid gate_up spec");
        let names: Vec<String> = spec
            .full_cuda_params()
            .into_iter()
            .map(|p| p.name().to_owned())
            .collect();
        assert_eq!(
            names,
            vec![
                "x", "topk_ids", "gate_w", "gate_s", "gate_s2", "up_w", "up_s", "up_s2", "mid",
                "top_k", "inter", "hidden"
            ]
        );
    }

    #[test]
    fn dense_gemv_nvfp4_with_residual_matches_9_arg_abi() {
        let spec = ContractSpec {
            geometry: ContractGeometry::DenseGemv { m: 2048, k: 2048 },
            weight_enc: QuantEncoding::Nvfp4,
            act_enc: QuantEncoding::Bf16,
            out_enc: QuantEncoding::Bf16,
            round_expert: None,
            extra_params: vec![TileParam::Buffer {
                name: "residual".to_owned(),
                role: ArgRole::ActivationIn,
                encoding: QuantEncoding::Bf16,
                read_only: true,
                layout: MemLayout::RowMajor,
                shape: None,
            }],
            epilogue: Some(TileExpr::Fma {
                a: Box::new(TileExpr::Var("acc".to_owned())),
                b: Box::new(TileExpr::Var("outer_scale".to_owned())),
                c: Box::new(TileExpr::LoadScalar {
                    buf: "residual".to_owned(),
                    index: IndexExpr::Row,
                }),
            }),
        };
        spec.validate().expect("valid dense gemv spec");
        let names: Vec<String> = spec
            .full_cuda_params()
            .into_iter()
            .map(|p| p.name().to_owned())
            .collect();
        assert_eq!(
            names,
            vec![
                "w",
                "w_scales",
                "w_outer",
                "x",
                "out",
                "residual",
                "M",
                "K",
                "pdl_active"
            ]
        );
    }

    #[test]
    fn contract_descriptors_stdlib_parse_print_roundtrip_and_multi_backend_emit() {
        let src = include_str!("../../../../stdlib/contract_descriptors.lam");
        let parsed = crate::lang::parse_lam(src).expect("parse contract_descriptors.lam");
        assert_eq!(parsed.len(), 4);

        for prog in &parsed {
            let printed = crate::lang::format_lam(prog);
            let reparsed = crate::lang::parse_lam_single(&printed).unwrap_or_else(|e| {
                panic!(
                    "round-trip reparse failed for {}: {e}\n{printed}",
                    prog.name
                )
            });
            assert_eq!(
                &reparsed, prog,
                "parse -> print -> parse mismatch for {}",
                prog.name
            );

            for arch in [
                crate::dsl::TargetArch::CudaSm120a,
                crate::dsl::TargetArch::CudaSm89,
                crate::dsl::TargetArch::Metal,
                crate::dsl::TargetArch::VulkanCoopMat,
                crate::dsl::TargetArch::CpuAvx2,
            ] {
                let emitted = prog
                    .adapted_for(arch)
                    .emit(arch)
                    .unwrap_or_else(|e| panic!("emit {:?} failed for {}: {e}", arch, prog.name));
                assert_ne!(emitted.source, "");
            }
        }

        // Verify Rust CUDA & Metal launch-wrapper codegen covers all 4 Contract kernels.
        let module = crate::lang::parse_lam_module(src).expect("parse module");
        let rust_cuda = crate::codegen_rust::emit_rust_bindings(
            &module,
            crate::codegen_rust::HostCodegenTarget::CudaRust,
            crate::dsl::TargetArch::CudaSm120a,
            "ContractCuda",
        )
        .expect("emit_rust_bindings cuda");
        assert!(rust_cuda.contains("pub fn launch_contract_qwen4_nvfp4_gemv_k2048"));
        assert!(rust_cuda.contains("pub fn launch_contract_qwen4_experts_gate_up_nvfp4_decode"));
        assert!(
            rust_cuda.contains("pub fn launch_contract_qwen4_experts_down_combine_nvfp4_decode")
        );
        assert!(rust_cuda.contains("pub fn launch_contract_qwen4_linear_fp8_gemv_bf16"));

        let rust_metal = crate::codegen_rust::emit_rust_bindings(
            &module,
            crate::codegen_rust::HostCodegenTarget::MetalRust,
            crate::dsl::TargetArch::Metal,
            "ContractMetal",
        )
        .expect("emit_rust_bindings metal");
        assert!(rust_metal.contains("pub fn contract_qwen4_linear_fp8_gemv_bf16_buffers"));

        // Verify PDL read-write "+r" anchor is emitted on preloaded CUDA kernels.
        let down = &parsed[2];
        let down_cu = down
            .emit(crate::dsl::TargetArch::CudaSm120a)
            .expect("emit down_combine sm120a");
        assert!(down_cu.source.contains("\"+r\"(dw_r[0].x)"));
        assert!(
            down_cu
                .source
                .contains("void qwen4_experts_down_combine_nvfp4_decode(")
        );

        let gemv = &parsed[0];
        let gemv_cu = gemv
            .emit(crate::dsl::TargetArch::CudaSm120a)
            .expect("emit gemv sm120a");
        assert!(gemv_cu.source.contains("\"+r\"(w_pre[0][0].x)"));
    }

    #[test]
    fn contract_tiled_gemm_roundtrip_and_emit() {
        let src = r"
kernel contract_demo_tiled_gemm(
    weight bias: f32,
) {
    contract tiled_gemm(
        m = 128,
        n = 256,
        k = 512,
        weight = mxfp8,
        act = bf16,
        out = bf16,
    ) {
        epilogue {
            acc + load_scalar(bias, elem)
        }
    }
}
";
        let prog = crate::lang::parse_lam_single(src).expect("parse tiled_gemm");
        let printed = crate::lang::format_lam(&prog);
        let reparsed = crate::lang::parse_lam_single(&printed).expect("reparse tiled_gemm");
        assert_eq!(reparsed, prog);
        for arch in [
            crate::dsl::TargetArch::CudaSm120a,
            crate::dsl::TargetArch::Metal,
            crate::dsl::TargetArch::VulkanCoopMat,
            crate::dsl::TargetArch::CpuNeon,
        ] {
            let emitted = prog.adapted_for(arch).emit(arch).expect("emit tiled_gemm");
            assert_ne!(emitted.source, "");
        }
    }

    #[test]
    fn vision_lam_stdlib_roundtrip_and_multi_backend_emit() {
        let src = include_str!("../../../../stdlib/vision.lam");
        let parsed = crate::lang::parse_lam(src).expect("parse stdlib/vision.lam");
        assert_eq!(parsed.len(), 7);
        let printed = crate::lang::format_lam_file(&parsed);
        let reparsed = crate::lang::parse_lam(&printed).expect("reparse stdlib/vision.lam");
        assert_eq!(reparsed, parsed);

        for prog in &parsed {
            for arch in [
                crate::dsl::TargetArch::CudaSm120a,
                crate::dsl::TargetArch::Metal,
                crate::dsl::TargetArch::VulkanCoopMat,
                crate::dsl::TargetArch::CpuAvx2,
                crate::dsl::TargetArch::CpuAvx512,
                crate::dsl::TargetArch::CpuNeon,
            ] {
                let adapted = prog.adapted_for(arch);
                adapted
                    .validate(arch)
                    .unwrap_or_else(|e| panic!("validate {} on {arch}: {e}", prog.name));
                let emitted = adapted
                    .emit(arch)
                    .unwrap_or_else(|e| panic!("emit {} on {arch}: {e}", prog.name));
                assert_ne!(emitted.source, "");
            }
            let l0_target =
                crate::target::TargetSpec::from_preset("nuc-iris-xe").expect("nuc-iris-xe");
            let l0_emitted = crate::dsl::emit_level_zero(prog, &l0_target)
                .unwrap_or_else(|e| panic!("emit_level_zero {}: {e}", prog.name));
            assert!(
                l0_emitted.source.contains("intel_reqd_sub_group_size(16)"),
                "expected SIMD16 subgroup attr in {}",
                prog.name
            );
        }
        let cpu_bundle = crate::dsl::emit_cpu_bundle(
            "vision_stdlib_bundle",
            &parsed,
            crate::dsl::TargetArch::CpuAvx2,
        )
        .expect("emit_cpu_bundle vision.lam");
        assert!(cpu_bundle.source.contains("laminar_cpu_bundle_run_graph"));
        assert!(
            cpu_bundle
                .source
                .contains("vision_conv2d_u8_i8_k1s1_tail_packed_thunk")
        );
        assert!(cpu_bundle.source.contains("vision_dsnt_soft_argmax_thunk"));
    }
}
