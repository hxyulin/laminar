//! Composable Tiled GEMM Descriptor IR (`TiledGemmSpec`) with pluggable [`FormatCodec`]
//! operand decoding and shared [`TileExpr`] epilogue DAGs.
//!
//! Unifies MMA / simdgroup-matrix tiled matrix multiplication (`C[M, N] = epilogue(A @ B^T)`)
//! across CUDA (`sm_120a` / `sm_89` / `sm_80` Tensor Core MMA with `cp.async` pipelining,
//! bank-conflict-free SMEM swizzle, PDL safety, and 0 spills) and Apple Silicon Metal
//! (`simdgroup_matrix` 8x8 tiles with threadgroup staging), plus portable Vulkan GLSL and C++20
//! CPU fallbacks.

use std::collections::BTreeSet;

use anyhow::{bail, ensure};
use serde::{Deserialize, Serialize};

use crate::dsl::{
    codec::{CompanionNaming, FormatCodec},
    epilogue_expr::{TileExpr, TileParam},
    schedule::{
        KReductionOrder, L2Swizzle, LoadPolicy, MmaInst, OccupancyContract, PdlPolicy, ReduceScope,
        StagingMode, TargetArch, TileSchedule, WarpSpecialize,
    },
    spec::{ArgRole, KernelArgSpec, MemLayout, QuantEncoding},
};

/// Shared-memory / L2 swizzle strategy for [`TiledGemmSpec`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TiledGemmSwizzle {
    /// Linear unswizzled shared-memory staging.
    None,
    /// 128-byte XOR bank-conflict-free swizzle (`(chunk ^ (row & mask)) << 4`).
    #[default]
    Xor128B,
    /// Stride-padded shared memory (`BK + 16` bytes) avoiding 32-bank conflicts for INT8/FP8.
    Pad16B,
    /// 2D CTA rasterization swizzle improving L2 cache reuse across M/N tiles.
    L2Raster,
}

impl TiledGemmSwizzle {
    /// Canonical lowercase `.lam` keyword.
    #[must_use]
    pub const fn keyword(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Xor128B => "xor_128b",
            Self::Pad16B => "pad_16b",
            Self::L2Raster => "l2_raster",
        }
    }
}

/// Output fusion / multi-projection topology for [`TiledGemmSpec`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OutputFusion {
    /// Single projection `Y = epilogue(X @ W^T)`.
    #[default]
    Single,
    /// Fused dual-weight SwiGLU projection `Y = silu(X @ W_gate^T) * (X @ W_up^T)`.
    DualSwiGlu,
    /// Fused 4-way Q/K/V/Gate multi-projection sharing `X` across CTA grid tiles (`[n_q, n_kv, n_kv, n_q]`).
    MultiConcat,
    /// LM-head FP32 logits projection with optional `out_mul` scale multiplier and `tanh` softcap.
    LmHead,
}

impl OutputFusion {
    /// Canonical lowercase `.lam` keyword.
    #[must_use]
    pub const fn keyword(self) -> &'static str {
        match self {
            Self::Single => "single",
            Self::DualSwiGlu => "dual_swiglu",
            Self::MultiConcat => "multi_concat",
            Self::LmHead => "lm_head",
        }
    }
}

/// Complete composable Tiled GEMM IR descriptor (`KernelBody::TiledGemmDesc`).
#[expect(
    clippy::struct_excessive_bools,
    reason = "Explicit orthogonal matrix-layout and ABI flags (trans_a, trans_b, accumulate, interleaved_scales, scalar_outer_scale)."
)]
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TiledGemmSpec {
    /// Nominal output rows (`M`).
    pub m: usize,
    /// Nominal output columns (`N`).
    pub n: usize,
    /// Nominal inner reduction dimension (`K`).
    pub k: usize,
    /// CTA tile height (`BM`, e.g. `1` for M=1 GEMV, `16`, `64`, or `128`).
    pub bm: u32,
    /// CTA tile width (`BN`, e.g. `4`/`8` for GEMV, `16`, `32`, `64`, or `128`).
    pub bn: u32,
    /// CTA inner K-step (`BK`, e.g. `32`, `64`, `128`, or `256`).
    pub bk: u32,
    /// RHS / weight matrix encoding (`B`, lowered via [`FormatCodec`]).
    pub weight_enc: QuantEncoding,
    /// LHS / activation matrix encoding (`A`).
    pub act_enc: QuantEncoding,
    /// Output matrix encoding (`C`).
    pub out_enc: QuantEncoding,
    /// Software pipeline depth in CTA shared memory (`1`, `2`, or `3`).
    #[serde(default = "default_stages")]
    pub stages: u32,
    /// Shared-memory / L2 swizzle strategy.
    #[serde(default)]
    pub swizzle: TiledGemmSwizzle,
    /// Output fusion / multi-projection topology (`single`, `dual_swiglu`, `multi_concat`, `lm_head`).
    #[serde(default)]
    pub output_fusion: OutputFusion,
    /// Transpose LHS matrix `A` (`[K, M]` when `true`, `[M, K]` when `false`).
    #[serde(default)]
    pub trans_a: bool,
    /// Transpose RHS matrix `B` (`[N, K]` when `true`, `[K, N]` when `false`).
    #[serde(default = "default_true")]
    pub trans_b: bool,
    /// Accumulate into existing `C` (`C += epilogue(acc)`) instead of overwriting.
    #[serde(default)]
    pub accumulate: bool,
    /// When `true`, emits the exact interleaved Siphon INT8/FP8 GEMM ABI
    /// `(x_q, x_scale, w_q, w_scale, out, m, n, k)` where the first two `extra_params`
    /// are per-row `x_scale` and per-col `w_scale` buffers.
    #[serde(default)]
    pub interleaved_scales: bool,
    /// When `true`, emits the ModelOpt per-tensor `f32` outer-scale (`gs2`) + `u32` dims ABI
    /// for NVFP4 W4A4 (`nvfp4 x nvfp4`), W4A8 (`fp8_e4m3 x nvfp4`), and W4A16 (`bf16 x nvfp4`).
    #[serde(default)]
    pub scalar_outer_scale: bool,
    /// When `true`, emits the compact `u32` dims ABI `(x, w, y, m, n, k)` for dense BF16 tiled
    /// GEMM and small-N K-reduction BF16 GEMM kernels.
    #[serde(default)]
    pub u32_dims: bool,
    /// When `true`, emits the strided-slice `u32` dims ABI `(x, w[_q, w_s], y, m, n, k, x_stride,
    /// y_stride, x_col_offset, y_col_offset)` for dense BF16 / MXFP8 / INT8 GEMV & tiled GEMM.
    #[serde(default)]
    pub strided_io: bool,
    /// Typed extra epilogue parameters (e.g. `bias`, `residual`, `x_scale`, `w_scale`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub extra_params: Vec<TileParam>,
    /// Optional fused [`TileExpr`] epilogue DAG evaluated per output element `(row, elem=col)`
    /// over accumulator `acc` (and `outer_scale` for NVFP4).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub epilogue: Option<TileExpr>,
}

const fn default_stages() -> u32 {
    2
}

const fn default_true() -> bool {
    true
}

impl TiledGemmSpec {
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

    /// Returns `true` when this descriptor uses the ModelOpt NVFP4 per-tensor outer-scale ABI
    /// (`W4A4`, `W4A8`, or `W4A16` with `scalar_outer_scale = true`).
    #[must_use]
    pub const fn is_modelopt_nvfp4(&self) -> bool {
        self.scalar_outer_scale && matches!(self.weight_enc, QuantEncoding::Nvfp4)
    }

    /// Returns `true` when this descriptor uses the compact `u32` dims dense BF16 GEMM/GEMV ABI
    /// (`(x, w, y, m, n, k[, out_mul, softcap])` with `bf16 x bf16 -> bf16|f32`).
    #[must_use]
    pub const fn is_u32_bf16(&self) -> bool {
        self.u32_dims
            && matches!(self.act_enc, QuantEncoding::Bf16)
            && matches!(self.weight_enc, QuantEncoding::Bf16)
            && matches!(self.out_enc, QuantEncoding::Bf16 | QuantEncoding::F32)
    }

    /// Returns `true` when this descriptor is a dedicated cooperative 2-row/CTA dense BF16 GEMV
    /// or LM-head projection (`bm == 1 && bn == 2`, 256 threads / 4 warps per row).
    #[must_use]
    pub const fn is_u32_bf16_gemv(&self) -> bool {
        self.is_u32_bf16() && self.bm == 1 && self.bn == 2
    }

    /// Returns `true` when this descriptor uses the strided-slice `u32` dims ABI
    /// (`(x, w[_q, w_s], y, m, n, k, x_stride, y_stride, x_col_offset, y_col_offset)`).
    #[must_use]
    pub const fn is_strided_io(&self) -> bool {
        self.strided_io
            && matches!(self.act_enc, QuantEncoding::Bf16)
            && matches!(
                self.weight_enc,
                QuantEncoding::Bf16 | QuantEncoding::Mxfp8 | QuantEncoding::Int8
            )
            && matches!(self.out_enc, QuantEncoding::Bf16 | QuantEncoding::F32)
    }

    /// Returns the ordered CUDA C ABI parameter list.
    #[expect(
        clippy::too_many_lines,
        reason = "Builds exact CUDA/Metal ABI parameter lists across standard, interleaved-scale, and ModelOpt NVFP4 W4A4/W4A8/W4A16 fused projections."
    )]
    #[must_use]
    pub fn full_cuda_params(&self) -> Vec<TileParam> {
        if self.is_modelopt_nvfp4() {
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
            let mut params = Vec::new();
            match self.act_enc {
                QuantEncoding::Nvfp4 => {
                    params.push(buf("x_u8", ArgRole::ActivationIn, QuantEncoding::U8, true));
                    params.push(buf("x_sc", ArgRole::ActivationIn, QuantEncoding::U8, true));
                    params.push(buf(
                        "x_outer",
                        ArgRole::ActivationIn,
                        QuantEncoding::F32,
                        true,
                    ));
                }
                QuantEncoding::Fp8E4m3 => {
                    params.push(buf("x_fp8", ArgRole::ActivationIn, QuantEncoding::U8, true));
                    params.push(buf(
                        "x_scale",
                        ArgRole::ActivationIn,
                        QuantEncoding::F32,
                        true,
                    ));
                }
                other => {
                    params.push(buf("x", ArgRole::ActivationIn, other, true));
                }
            }
            match self.output_fusion {
                OutputFusion::Single | OutputFusion::LmHead => {
                    params.push(buf(
                        "w_u8",
                        ArgRole::ReadOnlyWeight,
                        QuantEncoding::U8,
                        true,
                    ));
                    params.push(buf(
                        "sc_u8",
                        ArgRole::ReadOnlyWeight,
                        QuantEncoding::U8,
                        true,
                    ));
                }
                OutputFusion::DualSwiGlu => {
                    params.push(buf(
                        "w_gate",
                        ArgRole::ReadOnlyWeight,
                        QuantEncoding::U8,
                        true,
                    ));
                    params.push(buf(
                        "sc_gate",
                        ArgRole::ReadOnlyWeight,
                        QuantEncoding::U8,
                        true,
                    ));
                    params.push(buf(
                        "w_up",
                        ArgRole::ReadOnlyWeight,
                        QuantEncoding::U8,
                        true,
                    ));
                    params.push(buf(
                        "sc_up",
                        ArgRole::ReadOnlyWeight,
                        QuantEncoding::U8,
                        true,
                    ));
                }
                OutputFusion::MultiConcat => {
                    for (w_name, s_name) in [
                        ("w_q", "sc_q"),
                        ("w_k", "sc_k"),
                        ("w_v", "sc_v"),
                        ("w_g", "sc_g"),
                    ] {
                        params.push(buf(
                            w_name,
                            ArgRole::ReadOnlyWeight,
                            QuantEncoding::U8,
                            true,
                        ));
                        params.push(buf(
                            s_name,
                            ArgRole::ReadOnlyWeight,
                            QuantEncoding::U8,
                            true,
                        ));
                    }
                }
            }
            match self.output_fusion {
                OutputFusion::Single | OutputFusion::DualSwiGlu => {
                    params.push(buf("y", ArgRole::Output, self.out_enc, false));
                }
                OutputFusion::MultiConcat => {
                    for y_name in ["y_q", "y_k", "y_v", "y_g"] {
                        params.push(buf(y_name, ArgRole::Output, self.out_enc, false));
                    }
                }
                OutputFusion::LmHead => {
                    params.push(buf("logits", ArgRole::Output, self.out_enc, false));
                }
            }
            params.extend(self.extra_params.iter().cloned());
            match self.output_fusion {
                OutputFusion::Single => {
                    params.push(scl("gs2", QuantEncoding::F32));
                }
                OutputFusion::DualSwiGlu => {
                    params.push(scl("gs2_gate", QuantEncoding::F32));
                    params.push(scl("gs2_up", QuantEncoding::F32));
                }
                OutputFusion::MultiConcat => {
                    params.push(scl("gs2_q", QuantEncoding::F32));
                    params.push(scl("gs2_k", QuantEncoding::F32));
                    params.push(scl("gs2_v", QuantEncoding::F32));
                    params.push(scl("gs2_g", QuantEncoding::F32));
                }
                OutputFusion::LmHead => {
                    params.push(scl("gs2", QuantEncoding::F32));
                    params.push(scl("out_mul", QuantEncoding::F32));
                    params.push(scl("softcap", QuantEncoding::F32));
                }
            }
            if self.bm > 1 {
                params.push(scl("m", QuantEncoding::U32));
            }
            match self.output_fusion {
                OutputFusion::Single | OutputFusion::DualSwiGlu => {
                    params.push(scl("n", QuantEncoding::U32));
                }
                OutputFusion::MultiConcat => {
                    params.push(scl("n_q", QuantEncoding::U32));
                    params.push(scl("n_kv", QuantEncoding::U32));
                }
                OutputFusion::LmHead => {
                    params.push(scl("vocab", QuantEncoding::U32));
                }
            }
            params.push(scl("k", QuantEncoding::U32));
            return params;
        }

        if self.is_strided_io() {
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
            let mut params = vec![buf("x", ArgRole::ActivationIn, QuantEncoding::Bf16, true)];
            match self.weight_enc {
                QuantEncoding::Bf16 => {
                    params.push(buf("w", ArgRole::ReadOnlyWeight, QuantEncoding::Bf16, true));
                }
                QuantEncoding::Mxfp8 => {
                    params.push(buf("w_q", ArgRole::ReadOnlyWeight, QuantEncoding::U8, true));
                    params.push(buf("w_s", ArgRole::ReadOnlyWeight, QuantEncoding::U8, true));
                }
                QuantEncoding::Int8 => {
                    params.push(buf(
                        "w_q",
                        ArgRole::ReadOnlyWeight,
                        QuantEncoding::Int8,
                        true,
                    ));
                    params.push(buf(
                        "w_s",
                        ArgRole::ReadOnlyWeight,
                        QuantEncoding::F32,
                        true,
                    ));
                }
                _ => unreachable!("guarded by is_strided_io"),
            }
            params.push(buf("y", ArgRole::Output, self.out_enc, false));
            params.push(scl("m", QuantEncoding::U32));
            params.push(scl("n", QuantEncoding::U32));
            params.push(scl("k", QuantEncoding::U32));
            params.push(scl("x_stride", QuantEncoding::U32));
            params.push(scl("y_stride", QuantEncoding::U32));
            params.push(scl("x_col_offset", QuantEncoding::U32));
            params.push(scl("y_col_offset", QuantEncoding::U32));
            return params;
        }

        if self.is_u32_bf16() {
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
            let mut params = vec![buf("x", ArgRole::ActivationIn, QuantEncoding::Bf16, true)];
            match self.output_fusion {
                OutputFusion::DualSwiGlu => {
                    params.push(buf(
                        "w_gate",
                        ArgRole::ReadOnlyWeight,
                        QuantEncoding::Bf16,
                        true,
                    ));
                    params.push(buf(
                        "w_up",
                        ArgRole::ReadOnlyWeight,
                        QuantEncoding::Bf16,
                        true,
                    ));
                    params.push(buf("y", ArgRole::Output, self.out_enc, false));
                    params.extend(self.extra_params.iter().cloned());
                    params.push(scl("m", QuantEncoding::U32));
                    params.push(scl("n", QuantEncoding::U32));
                    params.push(scl("k", QuantEncoding::U32));
                    params.push(scl("act_kind", QuantEncoding::U32));
                }
                OutputFusion::MultiConcat => {
                    for w_name in ["w_q", "w_k", "w_v", "b_q", "b_k", "b_v"] {
                        params.push(buf(
                            w_name,
                            ArgRole::ReadOnlyWeight,
                            QuantEncoding::Bf16,
                            true,
                        ));
                    }
                    for y_name in ["y_q", "y_k", "y_v"] {
                        params.push(buf(y_name, ArgRole::Output, self.out_enc, false));
                    }
                    params.extend(self.extra_params.iter().cloned());
                    params.push(scl("m", QuantEncoding::U32));
                    params.push(scl("n_q", QuantEncoding::U32));
                    params.push(scl("n_k", QuantEncoding::U32));
                    params.push(scl("n_v", QuantEncoding::U32));
                    params.push(scl("k", QuantEncoding::U32));
                    params.push(scl("has_bias", QuantEncoding::U32));
                }
                OutputFusion::Single | OutputFusion::LmHead => {
                    params.push(buf("w", ArgRole::ReadOnlyWeight, QuantEncoding::Bf16, true));
                    params.push(buf("y", ArgRole::Output, self.out_enc, false));
                    params.extend(self.extra_params.iter().cloned());
                    params.push(scl("m", QuantEncoding::U32));
                    params.push(scl("n", QuantEncoding::U32));
                    params.push(scl("k", QuantEncoding::U32));
                    if self.output_fusion == OutputFusion::LmHead {
                        params.push(scl("out_mul", QuantEncoding::F32));
                        params.push(scl("softcap", QuantEncoding::F32));
                    }
                }
            }
            return params;
        }

        if self.interleaved_scales && self.extra_params.len() >= 2 {
            let mut params = vec![
                TileParam::Buffer {
                    name: "x_q".to_owned(),
                    role: ArgRole::ActivationIn,
                    encoding: self.act_enc,
                    read_only: true,
                    layout: MemLayout::RowMajor,
                    shape: None,
                },
                self.extra_params[0].clone(),
                TileParam::Buffer {
                    name: "w_q".to_owned(),
                    role: ArgRole::ReadOnlyWeight,
                    encoding: self.weight_enc,
                    read_only: true,
                    layout: MemLayout::RowMajor,
                    shape: None,
                },
                self.extra_params[1].clone(),
                TileParam::Buffer {
                    name: "out".to_owned(),
                    role: ArgRole::Output,
                    encoding: self.out_enc,
                    read_only: false,
                    layout: MemLayout::RowMajor,
                    shape: None,
                },
            ];
            params.extend(self.extra_params[2..].iter().cloned());
            params.push(TileParam::Scalar {
                name: "m".to_owned(),
                encoding: QuantEncoding::I32,
            });
            params.push(TileParam::Scalar {
                name: "n".to_owned(),
                encoding: QuantEncoding::I32,
            });
            params.push(TileParam::Scalar {
                name: "k".to_owned(),
                encoding: QuantEncoding::I32,
            });
            return params;
        }

        let codec = self
            .weight_codec()
            .unwrap_or_else(|| FormatCodec::for_encoding(QuantEncoding::Bf16).expect("bf16 codec"));
        let mut params = Vec::new();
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
        params
    }

    /// Converts the full CUDA ABI into `(args, scalars, param_is_arg)` for `codegen_rust` and
    /// `typecheck`.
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

    /// Synthesizes a clean default [`TileSchedule`] matched to this descriptor's tile geometry.
    #[must_use]
    pub fn default_schedule(&self) -> TileSchedule {
        let mma = match (self.act_enc, self.weight_enc) {
            (QuantEncoding::Int8, QuantEncoding::Int8) => MmaInst::CudaM16n8k32Int8,
            (QuantEncoding::Fp8E4m3, QuantEncoding::Fp8E4m3 | QuantEncoding::Nvfp4) => {
                MmaInst::CudaM16n8k32Fp8F16Accum
            }
            (QuantEncoding::Nvfp4, QuantEncoding::Nvfp4) => MmaInst::CudaMxf4Nvf4Sm120,
            (QuantEncoding::F16, QuantEncoding::F16) => MmaInst::CudaM16n8k16F16,
            (QuantEncoding::Bf16, QuantEncoding::Nvfp4) if self.bm == 1 => MmaInst::None,
            (QuantEncoding::Bf16, QuantEncoding::Bf16)
                if self.is_u32_bf16() && self.bm <= 4 && self.bn <= 8 =>
            {
                MmaInst::None
            }
            _ if self.is_strided_io() && self.bm <= 8 => MmaInst::None,
            _ => MmaInst::CudaM16n8k16Bf16,
        };
        let block_threads = if self.is_strided_io() {
            128
        } else if self.bm >= 128
            || self.bn >= 128
            || (self.is_u32_bf16() && self.bm <= 4 && self.bn <= 8)
            || (self.is_modelopt_nvfp4()
                && self.act_enc == QuantEncoding::Bf16
                && self.bm >= 64
                && self.output_fusion == OutputFusion::DualSwiGlu)
        {
            256
        } else {
            128
        };
        let (tile_m, tile_n, tile_k) = if self.bm == 1 || (self.is_strided_io() && self.bm <= 8) {
            (self.bm, self.bn.max(4), self.bk.max(16))
        } else if self.is_u32_bf16() && self.bm <= 4 && self.bn <= 8 {
            (self.bm, self.bn, self.bk.max(16))
        } else {
            (self.bm.max(16), self.bn.max(16), self.bk.max(16))
        };
        let split_k = if self.is_modelopt_nvfp4()
            && self.act_enc == QuantEncoding::Bf16
            && self.bm == 16
            && self.bk == 256
        {
            match self.output_fusion {
                OutputFusion::MultiConcat | OutputFusion::LmHead => 2,
                OutputFusion::Single | OutputFusion::DualSwiGlu => 4,
            }
        } else {
            1
        };
        TileSchedule {
            block_threads,
            rows_per_warp: 1,
            tile_m,
            tile_n,
            tile_k,
            split_k,
            vec_bytes: 16,
            unroll: 2,
            load_policy: if self.stages >= 2 && self.bm > 1 {
                LoadPolicy::CpAsync
            } else {
                LoadPolicy::CachedCa
            },
            stages: self.stages.max(1),
            preload_stages: 0,
            reduce_scope: ReduceScope::Warp,
            mma,
            pdl: PdlPolicy::disabled(),
            occupancy: OccupancyContract {
                min_blocks_per_sm: 1,
                max_registers: None,
                max_spills: 0,
                max_dynamic_smem: 0,
                smem_carveout: None,
            },
            staging: if self.bm == 1 {
                StagingMode::RegisterDirect
            } else {
                StagingMode::Smem
            },
            l2_swizzle: if self.swizzle == TiledGemmSwizzle::L2Raster {
                L2Swizzle::RowGroup { group_m: 8 }
            } else {
                L2Swizzle::None
            },
            k_reduce: KReductionOrder::Default,
            warp_spec: WarpSpecialize::None,
            transforms: Vec::new(),
        }
    }

    /// Estimates CTA shared-memory bytes required by this tiled GEMM descriptor for `arch`.
    #[must_use]
    pub fn estimated_smem_bytes_for_arch(&self, arch: TargetArch) -> usize {
        if self.is_modelopt_nvfp4() && arch == TargetArch::Metal {
            return match (self.act_enc, self.bm) {
                (QuantEncoding::Nvfp4 | QuantEncoding::Fp8E4m3, _) | (QuantEncoding::Bf16, 1) => 0,
                (QuantEncoding::Bf16, bm) if bm >= 64 => {
                    if self.output_fusion == OutputFusion::DualSwiGlu {
                        24_576
                    } else {
                        16_384
                    }
                }
                (QuantEncoding::Bf16, _) => {
                    if self.output_fusion == OutputFusion::DualSwiGlu {
                        22_528
                    } else {
                        13_312
                    }
                }
                _ => self.estimated_smem_bytes(),
            };
        }
        self.estimated_smem_bytes()
    }

    /// Estimates CTA shared-memory bytes required by this tiled GEMM descriptor.
    #[must_use]
    pub fn estimated_smem_bytes(&self) -> usize {
        if self.is_strided_io() {
            if self.bm <= 8 {
                return 0;
            }
            let extra = if self.weight_enc == QuantEncoding::Int8 {
                32 * 4
            } else {
                0
            };
            return 2 * 32 * 36 * 2 + extra;
        }
        if self.is_u32_bf16() {
            if self.is_u32_bf16_gemv() {
                return if self.output_fusion == OutputFusion::DualSwiGlu {
                    16 * 4
                } else {
                    8 * 4
                };
            }
            if self.bm <= 4 && self.bn <= 8 {
                return 8 * 8 * 4;
            }
            return 4 * 2 * 128 * 16;
        }
        if self.is_modelopt_nvfp4() {
            if self.bm == 1 {
                return 0;
            }
            let stages = self.stages.clamp(1, 3) as usize;
            let dual = usize::from(self.output_fusion == OutputFusion::DualSwiGlu) + 1;
            return match (self.act_enc, self.bm) {
                (QuantEncoding::Nvfp4, bm) if bm >= 64 => stages * 18_432 + 512,
                (QuantEncoding::Nvfp4, _) => {
                    if dual == 2 {
                        stages * 5_760 + 64
                    } else {
                        stages * 3_456 + 64
                    }
                }
                (QuantEncoding::Fp8E4m3, _) => stages * 17_408 + 512,
                (QuantEncoding::Bf16, bm) if bm >= 64 => {
                    stages * if dual == 2 { 12_800 } else { 10_496 }
                }
                (QuantEncoding::Bf16, _) => {
                    let warps = match self.output_fusion {
                        OutputFusion::MultiConcat | OutputFusion::LmHead => 2,
                        OutputFusion::Single | OutputFusion::DualSwiGlu => 4,
                    };
                    warps * 2 * dual * 144 * 16
                }
                _ => stages * (self.bm as usize + self.bn as usize) * self.bk as usize * 2,
            };
        }
        let stages = self.stages.clamp(1, 3) as usize;
        let bm = self.bm as usize;
        let bn = self.bn as usize;
        let bk = self.bk as usize;
        match (self.act_enc, self.weight_enc) {
            (QuantEncoding::Int8, QuantEncoding::Int8)
            | (QuantEncoding::Fp8E4m3, QuantEncoding::Fp8E4m3) => {
                let stride = match self.swizzle {
                    TiledGemmSwizzle::Pad16B => bk + 16,
                    _ => bk,
                };
                stages * (bm + bn) * stride
            }
            _ => {
                // BF16 / F16 / dequant-to-BF16 staging tiles (2 bytes per element)
                let stride = match self.swizzle {
                    TiledGemmSwizzle::Pad16B => bk + 8,
                    _ => bk,
                };
                stages * (bm + bn) * stride * 2
            }
        }
    }

    /// Validates structural invariants of this tiled GEMM descriptor.
    ///
    /// # Errors
    /// Returns an error if dimensions, tile geometry, codecs, or epilogue references are invalid.
    #[expect(
        clippy::too_many_lines,
        reason = "Validates orthogonal tile geometry, codec, scale, and epilogue invariants across standard, ModelOpt, u32_dims, and strided_io modes."
    )]
    pub fn validate(&self) -> anyhow::Result<()> {
        ensure!(self.m > 0, "tiled_gemm `m` must be > 0");
        ensure!(self.n > 0, "tiled_gemm `n` must be > 0");
        ensure!(self.k > 0, "tiled_gemm `k` must be > 0");
        if self.is_modelopt_nvfp4() && self.bm == 1 {
            ensure!(
                self.act_enc == QuantEncoding::Bf16,
                "tiled_gemm GEMV (`bm = 1`) requires `act = bf16`"
            );
            ensure!(
                self.bn >= 4 && self.bn.is_multiple_of(4),
                "tiled_gemm GEMV `bn` ({}) must be a multiple of 4",
                self.bn
            );
        } else if self.is_strided_io() && self.bm <= 8 {
            ensure!(
                (1..=8).contains(&self.bm) && self.bn >= 4 && self.bn.is_multiple_of(4),
                "tiled_gemm strided_io GEMV requires bm in 1..=8 and bn multiple of 4"
            );
        } else if self.is_u32_bf16() && self.bm <= 4 && self.bn <= 8 {
            ensure!(
                self.bm >= 1 && self.bn >= 1,
                "tiled_gemm small-N `bm`/`bn` must be >= 1"
            );
        } else {
            ensure!(
                self.bm >= 16 && self.bm.is_multiple_of(16),
                "tiled_gemm `bm` ({}) must be a multiple of 16",
                self.bm
            );
            ensure!(
                self.bn >= 16 && self.bn.is_multiple_of(16),
                "tiled_gemm `bn` ({}) must be a multiple of 16",
                self.bn
            );
        }
        ensure!(
            self.bk >= 16 && self.bk.is_multiple_of(16),
            "tiled_gemm `bk` ({}) must be a multiple of 16",
            self.bk
        );
        ensure!(
            (1..=4).contains(&self.stages),
            "tiled_gemm `stages` ({}) must be in 1..=4",
            self.stages
        );
        ensure!(
            self.weight_codec().is_some(),
            "tiled_gemm unsupported weight encoding `{}`",
            self.weight_enc
        );
        ensure!(
            self.act_codec().is_some(),
            "tiled_gemm unsupported activation encoding `{}`",
            self.act_enc
        );
        ensure!(
            self.out_codec().is_some(),
            "tiled_gemm unsupported output encoding `{}`",
            self.out_enc
        );
        ensure!(
            matches!(
                self.out_enc,
                QuantEncoding::Bf16 | QuantEncoding::F16 | QuantEncoding::F32
            ),
            "tiled_gemm output encoding must be bf16, f16, or f32 (got `{}`)",
            self.out_enc
        );
        if self.interleaved_scales {
            ensure!(
                self.extra_params.len() >= 2,
                "tiled_gemm with `interleaved_scales = true` requires at least 2 extra_params (x_scale, w_scale)"
            );
        }

        // Validate epilogue references against declared params + accumulator symbols.
        let full = self.full_cuda_params();
        let mut buf_names = BTreeSet::new();
        let mut scalar_names = BTreeSet::new();
        for p in &full {
            match p {
                TileParam::Buffer { name, .. } => {
                    if !buf_names.insert(name.as_str()) {
                        bail!("duplicate tiled_gemm buffer parameter `{name}`");
                    }
                }
                TileParam::Scalar { name, .. } => {
                    if !scalar_names.insert(name.as_str()) {
                        bail!("duplicate tiled_gemm scalar parameter `{name}`");
                    }
                }
            }
        }
        if let Some(ref ep) = self.epilogue {
            let mut vars = BTreeSet::new();
            vars.insert("acc");
            if self
                .weight_codec()
                .is_some_and(FormatCodec::has_outer_scale)
            {
                vars.insert("outer_scale");
            }
            validate_epilogue_expr(ep, &buf_names, &scalar_names, &vars)?;
        }
        Ok(())
    }
}

fn validate_epilogue_expr(
    expr: &TileExpr,
    bufs: &BTreeSet<&str>,
    scalars: &BTreeSet<&str>,
    vars: &BTreeSet<&str>,
) -> anyhow::Result<()> {
    match expr {
        TileExpr::LoadTile { .. } | TileExpr::LoadPtrTile { .. } => {
            bail!("tiled_gemm epilogue uses scalar `load_scalar(buf, idx)`, not `load_tile`")
        }
        TileExpr::LoadScalar { buf, .. } => {
            ensure!(
                bufs.contains(buf.as_str()),
                "tiled_gemm epilogue references undeclared buffer `{buf}`"
            );
            Ok(())
        }
        TileExpr::LoadScalarOpt { buf, default, .. } => {
            ensure!(
                bufs.contains(buf.as_str()),
                "tiled_gemm epilogue references undeclared buffer `{buf}`"
            );
            validate_epilogue_expr(default, bufs, scalars, vars)
        }
        TileExpr::Select {
            cond,
            then_val,
            else_val,
        } => {
            validate_epilogue_expr(cond, bufs, scalars, vars)?;
            validate_epilogue_expr(then_val, bufs, scalars, vars)?;
            validate_epilogue_expr(else_val, bufs, scalars, vars)
        }
        TileExpr::Param(p) => {
            ensure!(
                scalars.contains(p.as_str()),
                "tiled_gemm epilogue references undeclared scalar param `{p}`"
            );
            Ok(())
        }
        TileExpr::Var(v) => {
            ensure!(
                vars.contains(v.as_str()),
                "tiled_gemm epilogue references unknown variable `{v}`"
            );
            Ok(())
        }
        TileExpr::ConstF32(_) | TileExpr::ConstI32(_) | TileExpr::IndexAsF32(_) => Ok(()),
        TileExpr::Unary { operand, .. } => validate_epilogue_expr(operand, bufs, scalars, vars),
        TileExpr::Binary { lhs, rhs, .. } => {
            validate_epilogue_expr(lhs, bufs, scalars, vars)?;
            validate_epilogue_expr(rhs, bufs, scalars, vars)
        }
        TileExpr::Fma { a, b, c } => {
            validate_epilogue_expr(a, bufs, scalars, vars)?;
            validate_epilogue_expr(b, bufs, scalars, vars)?;
            validate_epilogue_expr(c, bufs, scalars, vars)
        }
        TileExpr::Macro { args, .. } => {
            for a in args {
                validate_epilogue_expr(a, bufs, scalars, vars)?;
            }
            Ok(())
        }
        TileExpr::Reduce { .. } | TileExpr::Mean(_) | TileExpr::Fwht256(_) => {
            bail!("tiled_gemm epilogue cannot contain CTA-wide reductions")
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::{
        dsl::{KernelContract, TargetArch},
        lang::{format_lam_file, parse_lam},
        target::TargetSpec,
    };

    #[cfg_attr(
        not(all(
            feature = "backend-cuda",
            feature = "backend-metal",
            feature = "backend-vulkan",
            feature = "backend-cpu-cpp"
        )),
        ignore = "requires backend-cuda, backend-metal, backend-vulkan, backend-cpu-cpp"
    )]
    #[test]
    fn tiled_gemm_descriptors_roundtrip_and_emit_all_backends() {
        let src = include_str!("../../../../stdlib/tiled_gemm_descriptors.lam");
        let progs = parse_lam(src).expect("parse tiled_gemm_descriptors.lam");
        assert_eq!(progs.len(), 4);
        assert_eq!(
            format_lam_file(&progs),
            src,
            "tiled_gemm_descriptors.lam must be canonically formatted"
        );
        for prog in &progs {
            for arch in [
                TargetArch::CudaSm120a,
                TargetArch::CudaSm89,
                TargetArch::Metal,
                TargetArch::VulkanCoopMat,
                TargetArch::CpuNeon,
            ] {
                let adapted = prog.adapted_for(arch);
                let emitted = adapted
                    .emit(arch)
                    .unwrap_or_else(|e| panic!("emit {} for {arch}: {e:#}", prog.name));
                assert_ne!(emitted.source, "");
            }
            let rtx5090 = TargetSpec::from_preset("rtx5090").unwrap();
            let contract =
                KernelContract::from_program(&prog.name, prog.clone()).with_auto_tactics(&rtx5090);
            assert!(
                contract.tactics.len() >= 3,
                "expected multiple auto tactics for {}",
                prog.name
            );
        }
    }

    #[cfg_attr(
        not(all(feature = "backend-cuda", feature = "backend-metal")),
        ignore = "requires backend-cuda, backend-metal"
    )]
    #[test]
    fn modelopt_nvfp4_fusions_and_quant_tiers_roundtrip_and_emit() {
        use super::OutputFusion;
        use crate::dsl::canonical::canonical_core_programs;

        let progs = canonical_core_programs();
        let tiled: Vec<_> = progs
            .iter()
            .filter(|p| matches!(p.body, crate::dsl::KernelBody::TiledGemmDesc(_)))
            .collect();
        assert_eq!(
            tiled.len(),
            25,
            "expected all 25 canonical hardware-fast-path NVFP4 + BF16 GEMV/GEMM kernels to use TiledGemmDesc"
        );
        assert!(
            progs.iter().any(|p| p.name == "laminar_gemm_bf16_small_n"
                && matches!(p.body, crate::dsl::KernelBody::BlockKernel(_))),
            "laminar_gemm_bf16_small_n should be a pure .lam BlockKernel"
        );

        let mut seen_fusions = std::collections::BTreeSet::new();
        for prog in &tiled {
            if let crate::dsl::KernelBody::TiledGemmDesc(spec) = &prog.body {
                seen_fusions.insert(spec.output_fusion.keyword());
                assert!(spec.is_modelopt_nvfp4() || spec.is_u32_bf16());
            }
            for arch in [
                TargetArch::CudaSm120a,
                TargetArch::CudaSm89,
                TargetArch::Metal,
            ] {
                let emitted = prog
                    .adapted_for(arch)
                    .emit(arch)
                    .unwrap_or_else(|e| panic!("emit {} for {arch}: {e:#}", prog.name));
                assert!(
                    emitted.source.contains(&prog.name),
                    "emitted {arch} source missing symbol {}",
                    prog.name
                );
            }
        }
        for expected in [
            OutputFusion::Single,
            OutputFusion::DualSwiGlu,
            OutputFusion::MultiConcat,
            OutputFusion::LmHead,
        ] {
            assert!(
                seen_fusions.contains(expected.keyword()),
                "missing OutputFusion::{} coverage",
                expected.keyword()
            );
        }
    }
}
