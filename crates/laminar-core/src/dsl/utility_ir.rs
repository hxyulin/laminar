//! Composable Decoder Utility & Activation Quantization Descriptor IR (`UtilitySpec`).
//!
//! Model-agnostic declarative IR for common LLM decoder utility & dynamic quantization ops:
//! - `EmbedQuant`: quantized embedding table lookup (NVFP4 E2M1 + FP8 E4M3 block-16 scales +
//!   global scale) with optional weightless RMSNorm
//! - `Argmax`: vectorized `float4` GPU greedy argmax with deterministic lowest-index tie-breaking
//! - `QuantActNvfp4`: on-the-fly BF16 -> Four-Over-Six NVFP4 activation quantizer (Blackwell
//!   `cvt.rn.satfinite.e2m1x2.f32` + Ada software fallback)
//! - `QuantActFp8E4m3`: per-row dynamic FP8 E4M3 activation quantizer (`scale = max(|x|)/240.0`)

use std::collections::BTreeSet;

use anyhow::ensure;
use serde::{Deserialize, Serialize};

use crate::dsl::{
    schedule::{
        KReductionOrder, L2Swizzle, LoadPolicy, MmaInst, OccupancyContract, PdlPolicy, ReduceScope,
        StagingMode, TargetArch, TileSchedule, WarpSpecialize,
    },
    spec::{ArgRole, KernelArgSpec, MemLayout, QuantEncoding},
    tile_ir::TileParam,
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
}

impl UtilityOp {
    /// Canonical lowercase `.lam` keyword.
    #[must_use]
    pub const fn keyword(self) -> &'static str {
        match self {
            Self::EmbedQuant => "embed_quant",
            Self::Argmax => "argmax",
            Self::QuantActNvfp4 => "quant_act_nvfp4",
            Self::QuantActFp8E4m3 => "quant_act_fp8_e4m3",
        }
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
            UtilityOp::EmbedQuant | UtilityOp::QuantActNvfp4 => QuantEncoding::Nvfp4,
            UtilityOp::QuantActFp8E4m3 => QuantEncoding::Fp8E4m3,
            UtilityOp::Argmax => self.in_enc,
        }
    }

    /// Output storage encoding for Metal/runtime harnesses.
    #[must_use]
    pub const fn output_encoding(&self) -> QuantEncoding {
        match self.op {
            UtilityOp::EmbedQuant => self.out_enc,
            UtilityOp::Argmax => QuantEncoding::U32,
            UtilityOp::QuantActNvfp4 | UtilityOp::QuantActFp8E4m3 => QuantEncoding::U8,
        }
    }

    /// Returns the ordered CUDA/Metal ABI parameter list for this descriptor.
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
        }
    }

    /// Converts the canonical ABI into `(args, scalars, param_is_arg)`.
    #[must_use]
    pub fn to_cuda_abi(&self) -> (Vec<KernelArgSpec>, Vec<(String, String)>, Vec<bool>) {
        let params = self.full_cuda_params();
        let mut args = Vec::new();
        let mut scalars = Vec::new();
        let mut param_is_arg = Vec::with_capacity(params.len());
        for p in params {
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
                    scalars.push((name, c_ty.to_owned()));
                    param_is_arg.push(false);
                }
            }
        }
        (args, scalars, param_is_arg)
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
            UtilityOp::EmbedQuant | UtilityOp::QuantActNvfp4 | UtilityOp::QuantActFp8E4m3 => 8 * 4,
            UtilityOp::Argmax => 8 * 8,
        }
    }

    /// Architecture-aware shared / threadgroup memory estimate.
    #[must_use]
    pub const fn estimated_smem_bytes_for_arch(&self, arch: TargetArch) -> usize {
        if matches!(arch, TargetArch::Metal) {
            return match self.op {
                UtilityOp::EmbedQuant => 8 * 4,
                UtilityOp::Argmax => 256 * 8,
                UtilityOp::QuantActNvfp4 | UtilityOp::QuantActFp8E4m3 => 0,
            };
        }
        self.estimated_smem_bytes()
    }

    /// Default [`TileSchedule`] matching the exact block/tile geometry of this op.
    #[must_use]
    pub const fn default_schedule(&self) -> TileSchedule {
        TileSchedule {
            block_threads: 256,
            rows_per_warp: 1,
            tile_m: 1,
            tile_n: 1,
            tile_k: 256,
            split_k: 1,
            vec_bytes: 16,
            unroll: 1,
            load_policy: LoadPolicy::CachedCa,
            stages: 1,
            preload_stages: 0,
            reduce_scope: ReduceScope::Block,
            mma: MmaInst::None,
            pdl: PdlPolicy::disabled(),
            occupancy: OccupancyContract {
                min_blocks_per_sm: 2,
                max_registers: None,
                max_spills: 0,
                max_dynamic_smem: 0,
                smem_carveout: None,
            },
            staging: StagingMode::RegisterDirect,
            l2_swizzle: L2Swizzle::None,
            k_reduce: KReductionOrder::Default,
            warp_spec: WarpSpecialize::None,
        }
    }

    /// Validates structural invariants of this utility descriptor.
    ///
    /// # Errors
    /// Returns an error if encodings are incompatible with `self.op`.
    pub fn validate(&self) -> anyhow::Result<()> {
        match self.op {
            UtilityOp::EmbedQuant => {
                ensure!(
                    self.out_enc == QuantEncoding::Bf16,
                    "utility_desc `embed_quant` requires `out_enc = bf16`"
                );
            }
            UtilityOp::Argmax => {
                ensure!(
                    self.in_enc == QuantEncoding::F32,
                    "utility_desc `argmax` requires `in_enc = f32`"
                );
            }
            UtilityOp::QuantActNvfp4 | UtilityOp::QuantActFp8E4m3 => {
                ensure!(
                    self.in_enc == QuantEncoding::Bf16,
                    "utility_desc activation quantizer requires `in_enc = bf16`"
                );
            }
        }
        Ok(())
    }
}
