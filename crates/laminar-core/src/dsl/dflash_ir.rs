//! Composable DFlash-2 Speculative Draft & Sampling Descriptor IR (`DflashSpec`).
//!
//! Model-agnostic declarative IR for DFlash-2 draft-block operators:
//! - `ConvApply`: grouped 2-tap dynamic convolution across a draft block
//! - `TopkVocab`: 1-pass per-thread top-4 -> 1024-candidate shared-memory vocab top-K extraction
//! - `SelectorScore`: bilinear candidate selector transition lattice scoring
//! - `PackTaps`: concatenate `num_taps` target hidden tap tensors into `[n_toks, num_taps * hidden]`
//! - `SampleTopkpVerify`: GPU-side exact temperature / top-k / top-p / min-p coupled rejection
//!   verify + residual / bonus token sampling (eliminates multi-MB logits DtoH copies)
//!
//! Lowers to zero-spill CUDA (`sm_120a` / `sm_89`) and Apple Silicon Metal (MSL 3.1/4.0) while
//! preserving exact C/CUDA/Metal parameter ABIs.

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

/// DFlash-2 speculative draft / verification operation family described by [`DflashSpec`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DflashOp {
    /// Grouped 2-tap dynamic convolution across a draft block.
    ConvApply,
    /// Extract top-K (`K <= 16`) candidate token IDs and logits per row from FP32 vocab logits.
    TopkVocab,
    /// Bilinear candidate selector transition lattice scoring.
    SelectorScore,
    /// Concatenate `num_taps` target hidden taps `[num_taps][n_toks, hidden] -> [n_toks, num_taps * hidden]`.
    PackTaps,
    /// GPU-side exact temperature / top-k / top-p / min-p coupled rejection verify + residual/bonus sampling.
    SampleTopkpVerify,
}

impl DflashOp {
    /// Canonical lowercase `.lam` keyword.
    #[must_use]
    pub const fn keyword(self) -> &'static str {
        match self {
            Self::ConvApply => "conv_apply",
            Self::TopkVocab => "topk_vocab",
            Self::SelectorScore => "selector_score",
            Self::PackTaps => "pack_taps",
            Self::SampleTopkpVerify => "sample_topkp_verify",
        }
    }
}

/// Complete composable DFlash-2 IR descriptor (`KernelBody::DflashDesc`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DflashSpec {
    /// DFlash-2 operation family.
    pub op: DflashOp,
    /// Activation tensor encoding (default `Bf16`).
    #[serde(default = "default_act_enc")]
    pub act_enc: QuantEncoding,
    /// Logits / score tensor encoding (default `F32`).
    #[serde(default = "default_logits_enc")]
    pub logits_enc: QuantEncoding,
    /// Number of target hidden taps concatenated by `PackTaps` (default `5`).
    #[serde(default = "default_num_taps")]
    pub num_taps: usize,
    /// Nominal maximum top-K candidates (default `16`).
    #[serde(default = "default_max_top_k")]
    pub max_top_k: usize,
    /// Optional explicit ordered parameter list (empty uses canonical derived ABI).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub params: Vec<TileParam>,
}

const fn default_act_enc() -> QuantEncoding {
    QuantEncoding::Bf16
}

const fn default_logits_enc() -> QuantEncoding {
    QuantEncoding::F32
}

const fn default_num_taps() -> usize {
    5
}

const fn default_max_top_k() -> usize {
    16
}

impl DflashSpec {
    /// Primary encoding for summary tables and recipe lookup.
    #[must_use]
    pub const fn primary_encoding(&self) -> QuantEncoding {
        match self.op {
            DflashOp::ConvApply | DflashOp::PackTaps => self.act_enc,
            DflashOp::TopkVocab | DflashOp::SelectorScore | DflashOp::SampleTopkpVerify => {
                self.logits_enc
            }
        }
    }

    /// Output storage encoding for Metal/runtime harnesses.
    #[must_use]
    pub const fn output_encoding(&self) -> QuantEncoding {
        match self.op {
            DflashOp::ConvApply | DflashOp::PackTaps => self.act_enc,
            DflashOp::TopkVocab | DflashOp::SelectorScore => self.logits_enc,
            DflashOp::SampleTopkpVerify => QuantEncoding::U32,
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
            DflashOp::ConvApply => vec![
                buf("x", ArgRole::ActivationIn, self.act_enc, true),
                buf("base_k", ArgRole::ReadOnlyWeight, self.act_enc, true),
                buf("delta", ArgRole::ActivationIn, self.act_enc, true),
                buf("y", ArgRole::Output, self.act_enc, false),
                scl("block_len", QuantEncoding::U32),
                scl("hidden", QuantEncoding::U32),
                scl("group_size", QuantEncoding::U32),
                scl("side", QuantEncoding::U32),
            ],
            DflashOp::TopkVocab => vec![
                buf("logits", ArgRole::ActivationIn, self.logits_enc, true),
                buf("top_ids", ArgRole::Output, QuantEncoding::U32, false),
                buf("top_vals", ArgRole::Output, self.logits_enc, false),
                scl("n_rows", QuantEncoding::U32),
                scl("vocab", QuantEncoding::U32),
                scl("k_top", QuantEncoding::U32),
            ],
            DflashOp::SelectorScore => vec![
                buf("cand_ids", ArgRole::Metadata, QuantEncoding::U32, true),
                buf("unary_logits", ArgRole::ActivationIn, self.logits_enc, true),
                buf("h_proj", ArgRole::ActivationIn, self.act_enc, true),
                buf("pred_cb", ArgRole::ReadOnlyWeight, self.act_enc, true),
                buf("succ_cb", ArgRole::ReadOnlyWeight, self.act_enc, true),
                buf("scores_out", ArgRole::Output, self.logits_enc, false),
                scl("anchor_tok", QuantEncoding::U32),
                scl("n_slots", QuantEncoding::U32),
                scl("top_k", QuantEncoding::U32),
                scl("rank", QuantEncoding::U32),
            ],
            DflashOp::PackTaps => {
                let mut params = Vec::with_capacity(self.num_taps + 3);
                for idx in 0..self.num_taps {
                    params.push(buf(
                        &format!("tap{idx}"),
                        ArgRole::ActivationIn,
                        self.act_enc,
                        true,
                    ));
                }
                params.push(buf("packed", ArgRole::Output, self.act_enc, false));
                params.push(scl("n_toks", QuantEncoding::U32));
                params.push(scl("hidden", QuantEncoding::U32));
                params
            }
            DflashOp::SampleTopkpVerify => vec![
                buf("logits", ArgRole::ActivationIn, self.logits_enc, true),
                buf("cand_ids", ArgRole::Metadata, QuantEncoding::U32, true),
                buf("draft_toks", ArgRole::Metadata, QuantEncoding::U32, true),
                buf("q_rows", ArgRole::ActivationIn, self.logits_enc, true),
                buf("rng_u", ArgRole::ActivationIn, self.logits_enc, true),
                buf("out_accept", ArgRole::Output, QuantEncoding::U32, false),
                buf("out_corr", ArgRole::Output, QuantEncoding::U32, false),
                buf("out_bonus", ArgRole::Output, QuantEncoding::U32, false),
                scl("blk_size", QuantEncoding::U32),
                scl("n_slots", QuantEncoding::U32),
                scl("vocab", QuantEncoding::U32),
                scl("k_cand", QuantEncoding::U32),
                scl("temperature", QuantEncoding::F32),
                scl("top_k", QuantEncoding::U32),
                scl("top_p", QuantEncoding::F32),
                scl("min_p", QuantEncoding::F32),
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
                    scalars.push((c_ty.to_owned(), name));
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
            DflashOp::ConvApply | DflashOp::PackTaps => 0,
            DflashOp::TopkVocab => (1024 * 2 + 256 * 3) * 4,
            DflashOp::SelectorScore => 8 * 4,
            DflashOp::SampleTopkpVerify => (2048 * 2 + 512 * 2 + 256 * 2 + 32 * 2 + 16) * 4,
        }
    }

    /// Architecture-aware shared / threadgroup memory estimate.
    #[must_use]
    pub const fn estimated_smem_bytes_for_arch(&self, arch: TargetArch) -> usize {
        if matches!(arch, TargetArch::Metal) && matches!(self.op, DflashOp::SampleTopkpVerify) {
            return 0;
        }
        self.estimated_smem_bytes()
    }

    /// Default [`TileSchedule`] matching the exact block/tile geometry of this op.
    #[must_use]
    pub const fn default_schedule(&self) -> TileSchedule {
        let min_blocks = match self.op {
            DflashOp::TopkVocab => 1,
            _ => 2,
        };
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
                min_blocks_per_sm: min_blocks,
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

    /// Validates structural invariants of this DFlash-2 descriptor.
    ///
    /// # Errors
    /// Returns an error if `num_taps` or encodings are invalid.
    pub fn validate(&self) -> anyhow::Result<()> {
        ensure!(
            matches!(
                self.act_enc,
                QuantEncoding::Bf16 | QuantEncoding::F16 | QuantEncoding::F32
            ),
            "dflash_desc `act_enc` must be bf16, f16, or f32 (got `{}`)",
            self.act_enc
        );
        ensure!(
            self.logits_enc == QuantEncoding::F32,
            "dflash_desc `logits_enc` must be f32 (got `{}`)",
            self.logits_enc
        );
        if self.op == DflashOp::PackTaps {
            ensure!(
                (1..=16).contains(&self.num_taps),
                "dflash_desc `num_taps` ({}) must be in 1..=16",
                self.num_taps
            );
        }
        ensure!(
            (1..=256).contains(&self.max_top_k),
            "dflash_desc `max_top_k` ({}) must be in 1..=256",
            self.max_top_k
        );
        Ok(())
    }
}
