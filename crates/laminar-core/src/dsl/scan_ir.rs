//! Composable Scan / Causal Conv1D / Linear-Recurrence Descriptor IR (`ScanSpec`).
//!
//! Unifies sequential and parallel causal / dilated 1D convolutions (GDN `conv1d_silu`,
//! PLE dilated conv1d with dilation 3, verify-mode history recording with optional branch-parent
//! replay, batched pointer-table indirect decode & verify, and pure sliding-window state update)
//! alongside first-order linear state-decay recurrences (`h_t = decay_t * h_{t-1} + x_t`).
//!
//! Preserves 100% exact C ABI parameter ordering via `params: Vec<TileParam>` while lowering
//! cleanly to zero-spill, PDL-safe CUDA (`sm_120a`/`sm_89`), Apple Silicon Metal, Vulkan GLSL,
//! and C++20 CPU code.

use std::collections::BTreeSet;

use anyhow::{bail, ensure};
use serde::{Deserialize, Serialize};

use crate::dsl::{
    epilogue_expr::{TileExpr, TileParam},
    schedule::{
        KReductionOrder, L2Swizzle, LoadPolicy, MmaInst, OccupancyContract, PdlPolicy, ReduceScope,
        StagingMode, TileSchedule, WarpSpecialize,
    },
    spec::{KernelArgSpec, QuantEncoding},
};

/// Algorithmic scan family described by [`ScanSpec`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ScanKind {
    /// Depthwise causal (optionally dilated) 1D convolution with sliding state window
    /// of `(kernel_size - 1) * dilation` rows and optional fused [`TileExpr`] epilogue.
    CausalConv1d,
    /// First-order linear state-decay recurrence `h_t = decay_t * h_{t-1} + x_t` with
    /// persistent per-channel state update and optional fused [`TileExpr`] epilogue.
    LinearRecurrence,
    /// Matrix-state Gated DeltaNet / Gated DeltaProduct Householder-`r` delta-rule recurrence
    /// (`S_t = g_t * S_{t-1}; for j in 0..r: S += beta_j * (v_j - S k_j) k_j^T; y_t = S_t q_t`)
    /// parameterized by `state_enc` (`F32 | F16 | Bf16 | Fp8E4m3`) and `householder_rank` (`1..=4`).
    DeltaRule,
}

impl ScanKind {
    /// Canonical lowercase `.lam` keyword.
    #[must_use]
    pub const fn keyword(self) -> &'static str {
        match self {
            Self::CausalConv1d => "causal_conv1d",
            Self::LinearRecurrence => "linear_recurrence",
            Self::DeltaRule => "delta_rule",
        }
    }
}

/// Execution and state-management mode for [`ScanSpec`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ScanExecMode {
    /// Single-stream stateful scan over `0..rows`, mutating `state` in place.
    #[default]
    Sequential,
    /// Chunk-parallel read-only scan over `rows` (`rows_per_block` rows per CTA, vectorized
    /// 8-channel `uint4` fast path when `dilation == 1 && (channels & 7) == 0`).
    Parallel {
        /// Number of rows processed per CTA along `blockIdx.x`.
        rows_per_block: u32,
    },
    /// Pure sliding-window state shift copying the trailing `state_len` rows from `input` / old
    /// `state` into `state` (zero weight loads, zero output writes).
    UpdateStateOnly,
    /// Speculative-verify scan over `0..rows` reading initial `state`, writing per-row `hist`
    /// snapshots, and supporting optional `branch_parent` snapshot/restore on the final row.
    VerifyHistory,
    /// Batched single-step decode with per-slot pointer-table indirection (`ptrs[slot_ids[b]]`),
    /// updating each active slot's state in place (`blockIdx.y` or `blockIdx.x` per `batch_on_y`).
    BatchIndirect {
        /// When `true`, `batch` maps to `blockIdx.y` and `channels` maps to `blockIdx.x` (GDN ABI);
        /// when `false`, `batch` maps to `blockIdx.x` and `channels` maps to `blockIdx.y` (PLE ABI).
        batch_on_y: bool,
    },
    /// Batched speculative-verify scan over `w` draft tokens per stream using `ptrs[slot_ids[b]]`
    /// and recording per-token raw input `hist` for later commit replay.
    BatchVerifyIndirect {
        /// When `true`, `batch` maps to `blockIdx.y` and `channels` maps to `blockIdx.x` (GDN ABI);
        /// when `false`, `batch` maps to `blockIdx.x` and `channels` maps to `blockIdx.y` (PLE ABI).
        batch_on_y: bool,
    },
    /// In-place strided causal conv1d with channel-major state `[c, K-1]` and optional per-token
    /// state snapshot saving (Mistral 5 GDP `ml5_gdp_conv1d_silu`).
    InPlaceSnapshots,
    /// Single-stream speculative verify-record recurrence recording `(rec_k, rec_v, rec_db)` with
    /// optional `branch_parent` snapshot/restore (Qwen 4 GDN MTP verify).
    VerifyRecord,
    /// Single-layer post-verify commit replay updating `state` (and optional `conv_dst`) from
    /// recorded `(rec_k, rec_v, rec_db)`.
    CommitReplay,
    /// Multi-layer single-stream post-verify commit replay via `layer_ptrs` table.
    CommitReplayBatch,
    /// Multi-layer multi-stream post-verify commit replay with heterogeneous `keep_per_stream[b]`.
    CommitReplayMultiSlot,
}

impl ScanExecMode {
    /// Canonical `.lam` mode keyword.
    #[must_use]
    pub const fn keyword(self) -> &'static str {
        match self {
            Self::Sequential => "sequential",
            Self::Parallel { .. } => "parallel",
            Self::UpdateStateOnly => "update_state",
            Self::VerifyHistory => "verify_history",
            Self::BatchIndirect { .. } => "batch_indirect",
            Self::BatchVerifyIndirect { .. } => "batch_verify_indirect",
            Self::InPlaceSnapshots => "in_place_snapshots",
            Self::VerifyRecord => "verify_record",
            Self::CommitReplay => "commit_replay",
            Self::CommitReplayBatch => "commit_replay_batch",
            Self::CommitReplayMultiSlot => "commit_replay_multi_slot",
        }
    }
}

/// Complete composable Scan / Causal Conv1D / Linear-Recurrence IR descriptor (`KernelBody::Scan`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ScanSpec {
    /// Exact ordered kernel parameter list preserving C/CUDA/Metal ABI.
    pub params: Vec<TileParam>,
    /// Algorithmic scan family (`CausalConv1d` or `LinearRecurrence`).
    pub kind: ScanKind,
    /// Execution and state-update strategy.
    #[serde(default)]
    pub mode: ScanExecMode,
    /// Convolution kernel width (`K`, e.g. `4`; ignored / `1` for `LinearRecurrence`).
    #[serde(default = "default_kernel_size")]
    pub kernel_size: usize,
    /// Convolution dilation factor (`1` for GDN, `3` for PLE dilated conv1d).
    #[serde(default = "default_dilation")]
    pub dilation: usize,
    /// Recurrent state storage encoding (`F32`, `F16`, `Bf16`, or `Fp8E4m3`; defaults to `F32`).
    #[serde(default = "default_state_enc")]
    pub state_enc: QuantEncoding,
    /// Householder rank for delta-rule / recurrence updates (`1` for Qwen4 GDN, `3` for Mistral5 GDP; defaults to `1`).
    #[serde(default = "default_householder_rank")]
    pub householder_rank: u32,
    /// Nominal channel count for cost modeling / static grid sizing (runtime param overrides).
    #[serde(default = "default_nominal_channels")]
    pub nominal_channels: usize,
    /// Nominal row/sequence length for cost modeling (runtime param overrides).
    #[serde(default = "default_nominal_rows")]
    pub nominal_rows: usize,
    /// Name of the primary input buffer parameter (e.g. `"x"` or `"x_normed"`).
    pub input_buf: String,
    /// Name of the optional filter weight buffer parameter (required for `CausalConv1d` unless `UpdateStateOnly`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub weight_buf: Option<String>,
    /// Name of the decay buffer parameter (required for `LinearRecurrence`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub decay_buf: Option<String>,
    /// Name of the contiguous state buffer parameter (used for `Sequential`, `Parallel`, `UpdateStateOnly`, `VerifyHistory`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub state_buf: Option<String>,
    /// Name of the primary output buffer parameter (optional for `UpdateStateOnly`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_buf: Option<String>,
    /// Optional history output buffer parameter (`conv_hist`, `raw_qkv_hist`, or `x_hist`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hist_buf: Option<String>,
    /// Optional per-slot device-pointer table buffer (`conv_ptrs: u64`) for batched indirect modes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ptrs_buf: Option<String>,
    /// Optional per-batch slot index buffer (`slot_ids: i32`) for batched indirect modes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub slot_ids_buf: Option<String>,
    /// Optional speculative branch parent pointer (`branch_parent_ptr: i32`) for `VerifyHistory`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub branch_parent_buf: Option<String>,
    /// Scalar parameter name for channel count (`channels`).
    pub channels_param: String,
    /// Optional scalar parameter name for sequence row count (`rows`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rows_param: Option<String>,
    /// Optional scalar parameter name for batch size (`batch`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub batch_param: Option<String>,
    /// Optional scalar parameter name for draft verify window (`w`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub window_param: Option<String>,
    /// Optional scalar parameter name for strided input row pitch (`qkv_stride`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub input_stride_param: Option<String>,
    /// Optional scalar parameter name controlling snapshot saving (`save_snapshots`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub save_snapshots_param: Option<String>,
    /// Optional fused [`TileExpr`] epilogue DAG evaluated per `(row, channel)` element where
    /// `acc` is the raw convolution / recurrence output and `elem` is the linear element offset
    /// `row * channels + c`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub epilogue: Option<TileExpr>,
}

const fn default_kernel_size() -> usize {
    4
}

const fn default_dilation() -> usize {
    1
}

const fn default_state_enc() -> QuantEncoding {
    QuantEncoding::F32
}

const fn default_householder_rank() -> u32 {
    1
}

const fn default_nominal_channels() -> usize {
    2048
}

const fn default_nominal_rows() -> usize {
    1
}

impl ScanSpec {
    /// Constructs a sequential depthwise causal 1D convolution [`ScanSpec`] with optional SiLU.
    #[must_use]
    pub fn causal_conv1d(
        channels: usize,
        kernel_size: usize,
        silu: bool,
        act_enc: QuantEncoding,
    ) -> Self {
        use crate::dsl::spec::{ArgRole, MemLayout};
        let buf = |name: &str, role: ArgRole, read_only: bool| TileParam::Buffer {
            name: name.to_owned(),
            role,
            encoding: act_enc,
            read_only,
            layout: MemLayout::RowMajor,
            shape: None,
        };
        let scalar = |name: &str| TileParam::Scalar {
            name: name.to_owned(),
            encoding: QuantEncoding::I32,
        };
        Self {
            params: vec![
                buf("x", ArgRole::ActivationIn, true),
                buf("weight", ArgRole::ReadOnlyWeight, true),
                buf("conv_state", ArgRole::State, false),
                buf("out", ArgRole::Output, false),
                scalar("rows"),
                scalar("channels"),
            ],
            kind: ScanKind::CausalConv1d,
            mode: ScanExecMode::Sequential,
            kernel_size: kernel_size.max(1),
            dilation: 1,
            state_enc: act_enc,
            householder_rank: 1,
            nominal_channels: channels.max(1),
            nominal_rows: 1,
            input_buf: "x".to_owned(),
            weight_buf: Some("weight".to_owned()),
            decay_buf: None,
            state_buf: Some("conv_state".to_owned()),
            output_buf: Some("out".to_owned()),
            hist_buf: None,
            ptrs_buf: None,
            slot_ids_buf: None,
            branch_parent_buf: None,
            channels_param: "channels".to_owned(),
            rows_param: Some("rows".to_owned()),
            batch_param: None,
            window_param: None,
            input_stride_param: None,
            save_snapshots_param: None,
            epilogue: if silu {
                Some(TileExpr::Unary {
                    op: crate::dsl::epilogue_expr::TileUnaryOp::Silu,
                    operand: Box::new(TileExpr::Var("acc".to_owned())),
                })
            } else {
                None
            },
        }
    }

    /// Constructs a sequential Gated DeltaNet delta-rule recurrence [`ScanSpec`].
    #[must_use]
    pub fn delta_rule(num_heads: usize, state_enc: QuantEncoding) -> Self {
        use crate::dsl::spec::{ArgRole, MemLayout};
        let eff_st = match state_enc {
            QuantEncoding::F32
            | QuantEncoding::F16
            | QuantEncoding::Bf16
            | QuantEncoding::Fp8E4m3 => state_enc,
            _ => QuantEncoding::F32,
        };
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
        let scalar = |name: &str| TileParam::Scalar {
            name: name.to_owned(),
            encoding: QuantEncoding::I32,
        };
        Self {
            params: vec![
                buf("qkv", ArgRole::ActivationIn, QuantEncoding::Bf16, true),
                buf(
                    "decay_beta",
                    ArgRole::ActivationIn,
                    QuantEncoding::Bf16,
                    true,
                ),
                buf("state", ArgRole::State, eff_st, false),
                buf("out", ArgRole::Output, QuantEncoding::Bf16, false),
                scalar("rows"),
                scalar("num_heads"),
            ],
            kind: ScanKind::DeltaRule,
            mode: ScanExecMode::Sequential,
            kernel_size: 1,
            dilation: 1,
            state_enc: eff_st,
            householder_rank: 1,
            nominal_channels: num_heads.max(1),
            nominal_rows: 1,
            input_buf: "qkv".to_owned(),
            weight_buf: None,
            decay_buf: Some("decay_beta".to_owned()),
            state_buf: Some("state".to_owned()),
            output_buf: Some("out".to_owned()),
            hist_buf: None,
            ptrs_buf: None,
            slot_ids_buf: None,
            branch_parent_buf: None,
            channels_param: "num_heads".to_owned(),
            rows_param: Some("rows".to_owned()),
            batch_param: None,
            window_param: None,
            input_stride_param: None,
            save_snapshots_param: None,
            epilogue: None,
        }
    }

    /// Number of historical rows stored in the sliding state buffer (`(K - 1) * dilation` for
    /// `CausalConv1d`, `1` for `LinearRecurrence`).
    #[must_use]
    pub const fn state_len(&self) -> usize {
        match self.kind {
            ScanKind::CausalConv1d => self.kernel_size.saturating_sub(1) * self.dilation,
            ScanKind::LinearRecurrence | ScanKind::DeltaRule => 1,
        }
    }

    /// Looks up the storage encoding of a declared buffer parameter.
    #[must_use]
    pub fn buffer_encoding(&self, name: &str) -> Option<QuantEncoding> {
        self.params.iter().find_map(|p| match p {
            TileParam::Buffer {
                name: n, encoding, ..
            } if n == name => Some(*encoding),
            _ => None,
        })
    }

    /// Primary activation/input encoding for tables and recipe matching.
    #[must_use]
    pub fn primary_encoding(&self) -> QuantEncoding {
        self.buffer_encoding(&self.input_buf)
            .unwrap_or(QuantEncoding::Bf16)
    }

    /// Output storage encoding (defaults to input encoding for state-only updates).
    #[must_use]
    pub fn output_encoding(&self) -> QuantEncoding {
        self.output_buf
            .as_deref()
            .and_then(|n| self.buffer_encoding(n))
            .unwrap_or_else(|| self.primary_encoding())
    }

    /// State storage encoding (`self.state_enc` when explicitly quantized or for `DeltaRule`,
    /// falling back to the declared `state_buf` encoding for backwards-compatible conv1d scans).
    #[must_use]
    pub fn state_encoding(&self) -> QuantEncoding {
        if self.state_enc != QuantEncoding::F32 || self.kind == ScanKind::DeltaRule {
            return self.state_enc;
        }
        self.state_buf
            .as_deref()
            .and_then(|n| self.buffer_encoding(n))
            .unwrap_or_else(|| self.primary_encoding())
    }

    /// Estimates CTA shared memory bytes required by this scan descriptor.
    #[must_use]
    pub const fn estimated_smem_bytes(&self) -> usize {
        match self.kind {
            ScanKind::DeltaRule => {
                let r = self.householder_rank as usize;
                // sh_q[128] + sh_k[r][128] + sh_v[r][64] + sh_q_sq[4] + sh_k_sq[r][4]
                (128 + r * 128 + r * 64 + 4 + r * 4) * 4
            }
            ScanKind::CausalConv1d | ScanKind::LinearRecurrence => 0,
        }
    }

    /// Converts the parameter list into `(args, scalars, param_is_arg)` for `codegen_rust` and
    /// `typecheck`.
    #[must_use]
    pub fn to_cuda_abi(&self) -> (Vec<KernelArgSpec>, Vec<(String, String)>, Vec<bool>) {
        crate::dsl::abi::KernelAbi::from_tile_params(&self.params).to_cuda_abi_legacy()
    }

    /// Returns read-only parameter names safe ahead of `pdl_wait()`.
    #[must_use]
    pub fn read_only_param_names(&self) -> BTreeSet<String> {
        let mut out = BTreeSet::new();
        for p in &self.params {
            if let TileParam::Buffer { name, role, .. } = p
                && role.safe_before_pdl_wait()
            {
                out.insert(name.clone());
            }
        }
        out
    }

    /// Default [`TileSchedule`] for this scan kernel.
    #[must_use]
    pub fn default_schedule(&self) -> TileSchedule {
        if self.kind == ScanKind::DeltaRule {
            return TileSchedule {
                block_threads: 128,
                rows_per_warp: 1,
                tile_m: 1,
                tile_n: 64,
                tile_k: 128,
                split_k: 1,
                vec_bytes: 16,
                unroll: 4,
                load_policy: LoadPolicy::CachedCa,
                stages: 1,
                preload_stages: 0,
                reduce_scope: ReduceScope::Warp,
                mma: MmaInst::None,
                pdl: PdlPolicy::disabled(),
                occupancy: OccupancyContract {
                    min_blocks_per_sm: 1,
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
            };
        }
        TileSchedule {
            block_threads: 256,
            rows_per_warp: 1,
            tile_m: 1,
            tile_n: 1,
            tile_k: self.kernel_size.max(1) as u32,
            split_k: 1,
            vec_bytes: 16,
            unroll: 4,
            load_policy: LoadPolicy::CachedCa,
            stages: 1,
            preload_stages: 0,
            reduce_scope: ReduceScope::Warp,
            mma: MmaInst::None,
            pdl: PdlPolicy::disabled(),
            occupancy: OccupancyContract {
                min_blocks_per_sm: 0,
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

    /// Validates all buffer/scalar bindings, dimensions, and epilogue references.
    ///
    /// # Errors
    /// Returns an error if any required binding is missing, undeclared, or incompatible with `mode`.
    #[expect(
        clippy::too_many_lines,
        reason = "Validates all required and optional ScanSpec bindings across all 6 ScanExecMode variants."
    )]
    pub fn validate(&self) -> anyhow::Result<()> {
        let mut bufs = BTreeSet::new();
        let mut scalars = BTreeSet::new();
        for p in &self.params {
            match p {
                TileParam::Buffer { name, .. } => {
                    if !bufs.insert(name.as_str()) {
                        bail!("duplicate scan buffer parameter `{name}`");
                    }
                }
                TileParam::Scalar { name, .. } => {
                    if !scalars.insert(name.as_str()) {
                        bail!("duplicate scan scalar parameter `{name}`");
                    }
                }
            }
        }

        ensure!(
            bufs.contains(self.input_buf.as_str()),
            "scan `input` references undeclared buffer `{}`",
            self.input_buf
        );
        ensure!(
            scalars.contains(self.channels_param.as_str()),
            "scan `channels` references undeclared scalar `{}`",
            self.channels_param
        );

        let check_opt_buf = |opt: &Option<String>, field: &str| -> anyhow::Result<()> {
            if let Some(name) = opt {
                ensure!(
                    bufs.contains(name.as_str()),
                    "scan `{field}` references undeclared buffer `{name}`"
                );
            }
            Ok(())
        };
        let check_opt_scalar = |opt: &Option<String>, field: &str| -> anyhow::Result<()> {
            if let Some(name) = opt {
                ensure!(
                    scalars.contains(name.as_str()),
                    "scan `{field}` references undeclared scalar `{name}`"
                );
            }
            Ok(())
        };

        check_opt_buf(&self.weight_buf, "weight")?;
        check_opt_buf(&self.decay_buf, "decay")?;
        check_opt_buf(&self.state_buf, "state")?;
        check_opt_buf(&self.output_buf, "output")?;
        check_opt_buf(&self.hist_buf, "hist")?;
        check_opt_buf(&self.ptrs_buf, "ptrs")?;
        check_opt_buf(&self.slot_ids_buf, "slot_ids")?;
        check_opt_buf(&self.branch_parent_buf, "branch_parent")?;
        check_opt_scalar(&self.rows_param, "rows")?;
        check_opt_scalar(&self.batch_param, "batch")?;
        check_opt_scalar(&self.window_param, "window")?;

        ensure!(
            matches!(
                self.state_enc,
                QuantEncoding::F32
                    | QuantEncoding::F16
                    | QuantEncoding::Bf16
                    | QuantEncoding::Fp8E4m3
            ),
            "scan `state_enc` ({}) must be one of f32, f16, bf16, fp8_e4m3",
            self.state_enc
        );
        ensure!(
            (1..=4).contains(&self.householder_rank),
            "scan `householder_rank` ({}) must be in 1..=4",
            self.householder_rank
        );

        match self.kind {
            ScanKind::CausalConv1d => {
                ensure!(
                    self.kernel_size >= 2 && self.kernel_size <= 16,
                    "scan causal_conv1d `kernel_size` ({}) must be in 2..=16",
                    self.kernel_size
                );
                ensure!(
                    self.dilation >= 1 && self.dilation <= 16,
                    "scan causal_conv1d `dilation` ({}) must be in 1..=16",
                    self.dilation
                );
                if !matches!(
                    self.mode,
                    ScanExecMode::UpdateStateOnly | ScanExecMode::InPlaceSnapshots
                ) {
                    ensure!(
                        self.weight_buf.is_some(),
                        "scan causal_conv1d requires `weight = <buf>`"
                    );
                    ensure!(
                        self.output_buf.is_some(),
                        "scan causal_conv1d requires `output = <buf>`"
                    );
                } else if self.mode == ScanExecMode::InPlaceSnapshots {
                    ensure!(
                        self.weight_buf.is_some(),
                        "scan causal_conv1d in_place_snapshots requires `weight = <buf>`"
                    );
                }
            }
            ScanKind::LinearRecurrence => {
                ensure!(
                    self.decay_buf.is_some(),
                    "scan {} requires `decay = <buf>`",
                    self.kind.keyword()
                );
                ensure!(
                    self.output_buf.is_some(),
                    "scan {} requires `output = <buf>`",
                    self.kind.keyword()
                );
            }
            ScanKind::DeltaRule => {
                if !matches!(
                    self.mode,
                    ScanExecMode::CommitReplay
                        | ScanExecMode::CommitReplayBatch
                        | ScanExecMode::CommitReplayMultiSlot
                ) {
                    ensure!(
                        self.decay_buf.is_some(),
                        "scan delta_rule requires `decay = <buf>`"
                    );
                    ensure!(
                        self.output_buf.is_some(),
                        "scan delta_rule requires `output = <buf>`"
                    );
                }
            }
        }

        match self.mode {
            ScanExecMode::Sequential
            | ScanExecMode::Parallel { .. }
            | ScanExecMode::UpdateStateOnly
            | ScanExecMode::VerifyRecord => {
                ensure!(
                    self.state_buf.is_some(),
                    "scan mode `{}` requires `state = <buf>`",
                    self.mode.keyword()
                );
                ensure!(
                    self.rows_param.is_some(),
                    "scan mode `{}` requires `rows = <param>`",
                    self.mode.keyword()
                );
                if let ScanExecMode::Parallel { rows_per_block } = self.mode {
                    ensure!(
                        rows_per_block >= 1,
                        "scan parallel `rows_per_block` must be >= 1"
                    );
                }
            }
            ScanExecMode::CommitReplay
            | ScanExecMode::CommitReplayBatch
            | ScanExecMode::CommitReplayMultiSlot => {}
            ScanExecMode::VerifyHistory | ScanExecMode::InPlaceSnapshots => {
                ensure!(
                    self.state_buf.is_some(),
                    "scan {} requires `state = <buf>`",
                    self.mode.keyword()
                );
                ensure!(
                    self.hist_buf.is_some(),
                    "scan {} requires `hist = <buf>`",
                    self.mode.keyword()
                );
                ensure!(
                    self.rows_param.is_some(),
                    "scan {} requires `rows = <param>`",
                    self.mode.keyword()
                );
            }
            ScanExecMode::BatchIndirect { .. } => {
                ensure!(
                    self.ptrs_buf.is_some(),
                    "scan batch_indirect requires `ptrs = <buf>`"
                );
                ensure!(
                    self.slot_ids_buf.is_some(),
                    "scan batch_indirect requires `slot_ids = <buf>`"
                );
                ensure!(
                    self.batch_param.is_some(),
                    "scan batch_indirect requires `batch = <param>`"
                );
            }
            ScanExecMode::BatchVerifyIndirect { .. } => {
                ensure!(
                    self.ptrs_buf.is_some(),
                    "scan batch_verify_indirect requires `ptrs = <buf>`"
                );
                ensure!(
                    self.slot_ids_buf.is_some(),
                    "scan batch_verify_indirect requires `slot_ids = <buf>`"
                );
                ensure!(
                    self.hist_buf.is_some(),
                    "scan batch_verify_indirect requires `hist = <buf>`"
                );
                ensure!(
                    self.batch_param.is_some(),
                    "scan batch_verify_indirect requires `batch = <param>`"
                );
                ensure!(
                    self.window_param.is_some(),
                    "scan batch_verify_indirect requires `window = <param>`"
                );
            }
        }

        if let Some(ref ep) = self.epilogue {
            let mut vars = BTreeSet::new();
            vars.insert("acc");
            validate_scan_epilogue(ep, &bufs, &scalars, &vars)?;
        }
        Ok(())
    }
}

fn validate_scan_epilogue(
    expr: &TileExpr,
    bufs: &BTreeSet<&str>,
    scalars: &BTreeSet<&str>,
    vars: &BTreeSet<&str>,
) -> anyhow::Result<()> {
    match expr {
        TileExpr::LoadTile { .. } | TileExpr::LoadPtrTile { .. } => {
            bail!("scan epilogue uses `load_scalar(buf, elem)`, not `load_tile`")
        }
        TileExpr::LoadScalar { buf, .. } => {
            ensure!(
                bufs.contains(buf.as_str()),
                "scan epilogue references undeclared buffer `{buf}`"
            );
            Ok(())
        }
        TileExpr::LoadScalarOpt { buf, default, .. } => {
            ensure!(
                bufs.contains(buf.as_str()),
                "scan epilogue references undeclared buffer `{buf}`"
            );
            validate_scan_epilogue(default, bufs, scalars, vars)
        }
        TileExpr::Select {
            cond,
            then_val,
            else_val,
        } => {
            validate_scan_epilogue(cond, bufs, scalars, vars)?;
            validate_scan_epilogue(then_val, bufs, scalars, vars)?;
            validate_scan_epilogue(else_val, bufs, scalars, vars)
        }
        TileExpr::Param(p) => {
            ensure!(
                scalars.contains(p.as_str()),
                "scan epilogue references undeclared scalar `{p}`"
            );
            Ok(())
        }
        TileExpr::Var(v) => {
            ensure!(
                vars.contains(v.as_str()),
                "scan epilogue references unknown variable `{v}`"
            );
            Ok(())
        }
        TileExpr::ConstF32(_) | TileExpr::ConstI32(_) | TileExpr::IndexAsF32(_) => Ok(()),
        TileExpr::Unary { operand, .. } => validate_scan_epilogue(operand, bufs, scalars, vars),
        TileExpr::Binary { lhs, rhs, .. } => {
            validate_scan_epilogue(lhs, bufs, scalars, vars)?;
            validate_scan_epilogue(rhs, bufs, scalars, vars)
        }
        TileExpr::Fma { a, b, c } => {
            validate_scan_epilogue(a, bufs, scalars, vars)?;
            validate_scan_epilogue(b, bufs, scalars, vars)?;
            validate_scan_epilogue(c, bufs, scalars, vars)
        }
        TileExpr::Macro { args, .. } => {
            for a in args {
                validate_scan_epilogue(a, bufs, scalars, vars)?;
            }
            Ok(())
        }
        TileExpr::Reduce { .. } | TileExpr::Mean(_) | TileExpr::Fwht256(_) => {
            bail!("scan epilogue cannot contain CTA-wide reductions")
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
    fn scan_descriptors_roundtrip_and_emit_all_backends() {
        let src = include_str!("../../../../stdlib/scan_descriptors.lam");
        let progs = parse_lam(src).expect("parse scan_descriptors.lam");
        assert_eq!(progs.len(), 3);
        assert_eq!(
            format_lam_file(&progs),
            src,
            "scan_descriptors.lam must be canonically formatted"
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
                contract.tactics.len() >= 2,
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
    #[expect(
        clippy::too_many_lines,
        reason = "Tests full {F32, F16, Bf16, Fp8E4m3} x {rank=1, rank=3} cross product and Mistral 5 GDP."
    )]
    fn scan_state_enc_and_householder_rank_cross_product_roundtrips_and_emits() {
        use crate::dsl::{
            ArgRole, KernelBody, KernelBuilder, KernelProgram, MemLayout, QuantEncoding, ScanKind,
            ScanSpec, TileParam, mistral5_suite_programs,
        };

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

        for state_enc in [
            QuantEncoding::F32,
            QuantEncoding::F16,
            QuantEncoding::Bf16,
            QuantEncoding::Fp8E4m3,
        ] {
            for rank in [1u32, 3u32] {
                let state_buf_enc = if state_enc == QuantEncoding::Fp8E4m3 {
                    QuantEncoding::U8
                } else {
                    state_enc
                };
                let spec = ScanSpec {
                    params: vec![
                        buf("qkv_gate", ArgRole::ActivationIn, QuantEncoding::Bf16, true),
                        buf(
                            "decay_beta",
                            ArgRole::ActivationIn,
                            QuantEncoding::Bf16,
                            true,
                        ),
                        buf("a_log", ArgRole::ReadOnlyWeight, QuantEncoding::F32, true),
                        buf("dt_bias", ArgRole::ReadOnlyWeight, QuantEncoding::F32, true),
                        buf("ssm_state", ArgRole::State, state_buf_enc, false),
                        buf("out", ArgRole::Output, QuantEncoding::Bf16, false),
                        scl("num_tokens", QuantEncoding::U32),
                        scl("n_heads", QuantEncoding::U32),
                    ],
                    kind: ScanKind::DeltaRule,
                    mode: super::ScanExecMode::Sequential,
                    kernel_size: 1,
                    dilation: 1,
                    state_enc,
                    householder_rank: rank,
                    nominal_channels: 24,
                    nominal_rows: 1,
                    input_buf: "qkv_gate".to_owned(),
                    weight_buf: None,
                    decay_buf: Some("decay_beta".to_owned()),
                    state_buf: Some("ssm_state".to_owned()),
                    output_buf: Some("out".to_owned()),
                    hist_buf: None,
                    ptrs_buf: None,
                    slot_ids_buf: None,
                    branch_parent_buf: None,
                    channels_param: "n_heads".to_owned(),
                    rows_param: Some("num_tokens".to_owned()),
                    batch_param: None,
                    window_param: None,
                    input_stride_param: None,
                    save_snapshots_param: None,
                    epilogue: None,
                };
                let name = format!("delta_rule_{state_enc}_r{rank}");
                let prog = KernelBuilder::scan(&name, spec).build();
                let lam = prog.to_lam();
                let parsed = KernelProgram::from_lam(&lam)
                    .unwrap_or_else(|e| panic!("round-trip parse failed for {name}: {e}\n{lam}"));
                assert_eq!(prog, parsed, "round-trip mismatch for {name}");

                for arch in [
                    TargetArch::CudaSm120a,
                    TargetArch::CudaSm89,
                    TargetArch::Metal,
                ] {
                    let emitted = prog
                        .adapted_for(arch)
                        .emit(arch)
                        .unwrap_or_else(|e| panic!("emit {name} for {arch}: {e:#}"));
                    assert!(emitted.source.contains(&name));
                    assert!(
                        emitted.source.contains(&format!("sh_k[{rank}][128]"))
                            || emitted.source.contains(&format!("tg_k[{rank}][128]"))
                            || emitted.source.contains(&format!("sh_k[{}]", rank * 128)),
                        "expected rank-{rank} Householder staging in {arch} output for {name}"
                    );
                }
            }
        }

        // Verify Mistral 5 `ml5_gdp_delta_householder3` is lowered via ScanSpec(DeltaRule, rank=3).
        let ml5 = mistral5_suite_programs();
        let gdp = ml5
            .iter()
            .find(|p| p.name == "ml5_gdp_delta_householder3")
            .expect("ml5_gdp_delta_householder3 present");
        assert!(matches!(
            &gdp.body,
            KernelBody::Scan(ScanSpec {
                kind: ScanKind::DeltaRule,
                householder_rank: 3,
                state_enc: QuantEncoding::F32,
                ..
            })
        ));
    }
}
