//! Canonical Apple10 Metal 4 (`__METAL_VERSION__ >= 400`, `mpp::tensor_ops::matmul2d`) fast-path
//! kernel catalog, feature flags, and exact `#[repr(C)]` parameter structs.
//!
//! Always compiled (independent of `backend-metal`) so [`crate::dsl::CanonicalBundleSpec`] and
//! downstream runtimes (e.g. Siphon) can share exact ABI structs and symbol registries across all
//! build targets.

use serde::{Deserialize, Serialize};

/// Canonical names of all 23 Apple10 Metal 4 (`mpp::tensor_ops::matmul2d`) fast-path kernels
/// emitted under `#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400 && defined(__HAVE_TENSOR__)`.
pub const CANONICAL_METAL4_KERNEL_NAMES: &[&str] = &[
    // FP8 E4M3 + Block-32x32 UE8M0 Neural Accelerator GEMMs (6)
    "laminar_fp8_b32_gemm_m4_64x32x64",
    "laminar_fp8_b32_gemm_m4_128x64x64",
    "laminar_grouped_fp8_b32_m4_64x32x64",
    "laminar_grouped_fp8_b32_m4_128x64x64",
    "laminar_fp8_b32_gate_up_swiglu_m4_64x32x64",
    "laminar_fp8_b32_gate_up_swiglu_m4_128x64x64",
    // Rowwise INT8 LM Head, Direct-Device BF16 Scaled GEMM, & Split-K mHC Projection (3)
    "laminar_gemm_int8_rowwise_m4_64x32x64",
    "laminar_bf16_gemm_f32_scale_m4_64x32x64",
    "laminar_mhc_proj_m4_64x32x64",
    // T16 (K=2, 3) Direct-Device-A Metal 4 Prefill (BM=16, 32, 64) (12)
    "laminar_t16_k2_gu_prefill_m4_16",
    "laminar_t16_k3_gu_prefill_m4_16",
    "laminar_t16_k2_gu_prefill_m4_32",
    "laminar_t16_k3_gu_prefill_m4_32",
    "laminar_t16_k2_gu_prefill_m4_64",
    "laminar_t16_k3_gu_prefill_m4_64",
    "laminar_t16_k2_w2_prefill_m4_16",
    "laminar_t16_k3_w2_prefill_m4_16",
    "laminar_t16_k2_w2_prefill_m4_32",
    "laminar_t16_k3_w2_prefill_m4_32",
    "laminar_t16_k2_w2_prefill_m4_64",
    "laminar_t16_k3_w2_prefill_m4_64",
    // Shared-KV NVFP4 MQA FlashAttention (hd=512, 32Q & 64Q) (2)
    "laminar_sparse_kv_attn_32q_m4_nvfp4_hd512",
    "laminar_sparse_kv_attn_64q_m4_nvfp4_hd512",
];

/// Canonical names of the 7 MSL 3.1+ companion kernels paired with the Metal 4 fast paths
/// (always available on both MSL 3.1 and Metal 4.0).
pub const CANONICAL_METAL4_AUX_KERNEL_NAMES: &[&str] = &[
    "laminar_mhc_row_sumsq_bf16",
    "laminar_t16_gather_x_sorted_bf16",
    "laminar_t16_k2_gu_prefill_sc_r2",
    "laminar_t16_k3_gu_prefill_sc_r2",
    "laminar_t16_k2_w2_prefill_ep_r4",
    "laminar_t16_k3_w2_prefill_ep_r4",
    "laminar_t16_slot_combine_bf16",
];

/// Feature toggles selecting which Apple10 Metal 4 fast-path families are emitted into a Metal TU.
#[expect(
    clippy::struct_excessive_bools,
    reason = "Orthogonal Metal 4 fast-path families map 1-to-1 onto emitted shader sections."
)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Metal4FastPathFlags {
    /// FP8 E4M3 + block-32x32 UE8M0 GEMM, grouped GEMM, and fused Gate+Up+SwiGLU (`64x32x64` & `128x64x64`).
    pub fp8_b32: bool,
    /// Rowwise INT8 LM head GEMM (`64x32x64`, `half` double-buffered `s_w_all`).
    pub int8_rowwise: bool,
    /// Direct-device BF16 `f32`-scaled GEMM (`64x32x64`, zero TG memory).
    pub bf16_scale: bool,
    /// Direct-device Split-K BF16 mHC projection (`64x32x64`) + row sum-squares companion kernel.
    pub mhc_proj: bool,
    /// `T16` (`K=2, 3`) `8 KiB` Pair-LUT multi-bucket prefill (gather, scalar `bc=1..4`,
    /// Direct-Device-A Metal 4 `BM=16/32/64`, and vectorized top-K slot combine).
    pub t16_prefill: bool,
    /// Shared-KV NVFP4 MQA FlashAttention (`hd=512`, `32Q` and `64Q` tiles).
    pub sparse_kv_attn_nvfp4_hd512: bool,
}

impl Metal4FastPathFlags {
    /// All Apple10 Metal 4 fast-path families enabled.
    #[must_use]
    pub const fn all() -> Self {
        Self {
            fp8_b32: true,
            int8_rowwise: true,
            bf16_scale: true,
            mhc_proj: true,
            t16_prefill: true,
            sparse_kv_attn_nvfp4_hd512: true,
        }
    }

    /// Returns `true` if no fast-path family is enabled.
    #[must_use]
    pub const fn is_empty(self) -> bool {
        !(self.fp8_b32
            || self.int8_rowwise
            || self.bf16_scale
            || self.mhc_proj
            || self.t16_prefill
            || self.sparse_kv_attn_nvfp4_hd512)
    }

    /// Returns the ordered list of Metal 4 (`mpp::tensor_ops::matmul2d`) kernel names selected.
    #[must_use]
    pub fn selected_metal4_kernel_names(self) -> Vec<&'static str> {
        let mut names = Vec::with_capacity(CANONICAL_METAL4_KERNEL_NAMES.len());
        if self.fp8_b32 {
            names.extend_from_slice(&[
                "laminar_fp8_b32_gemm_m4_64x32x64",
                "laminar_fp8_b32_gemm_m4_128x64x64",
                "laminar_grouped_fp8_b32_m4_64x32x64",
                "laminar_grouped_fp8_b32_m4_128x64x64",
                "laminar_fp8_b32_gate_up_swiglu_m4_64x32x64",
                "laminar_fp8_b32_gate_up_swiglu_m4_128x64x64",
            ]);
        }
        if self.int8_rowwise {
            names.push("laminar_gemm_int8_rowwise_m4_64x32x64");
        }
        if self.bf16_scale {
            names.push("laminar_bf16_gemm_f32_scale_m4_64x32x64");
        }
        if self.mhc_proj {
            names.push("laminar_mhc_proj_m4_64x32x64");
        }
        if self.t16_prefill {
            names.extend_from_slice(&[
                "laminar_t16_k2_gu_prefill_m4_16",
                "laminar_t16_k3_gu_prefill_m4_16",
                "laminar_t16_k2_gu_prefill_m4_32",
                "laminar_t16_k3_gu_prefill_m4_32",
                "laminar_t16_k2_gu_prefill_m4_64",
                "laminar_t16_k3_gu_prefill_m4_64",
                "laminar_t16_k2_w2_prefill_m4_16",
                "laminar_t16_k3_w2_prefill_m4_16",
                "laminar_t16_k2_w2_prefill_m4_32",
                "laminar_t16_k3_w2_prefill_m4_32",
                "laminar_t16_k2_w2_prefill_m4_64",
                "laminar_t16_k3_w2_prefill_m4_64",
            ]);
        }
        if self.sparse_kv_attn_nvfp4_hd512 {
            names.extend_from_slice(&[
                "laminar_sparse_kv_attn_32q_m4_nvfp4_hd512",
                "laminar_sparse_kv_attn_64q_m4_nvfp4_hd512",
            ]);
        }
        names
    }

    /// Returns the ordered list of MSL 3.1+ companion kernel names selected.
    #[must_use]
    pub fn selected_aux_kernel_names(self) -> Vec<&'static str> {
        let mut names = Vec::with_capacity(CANONICAL_METAL4_AUX_KERNEL_NAMES.len());
        if self.mhc_proj {
            names.push("laminar_mhc_row_sumsq_bf16");
        }
        if self.t16_prefill {
            names.extend_from_slice(&[
                "laminar_t16_gather_x_sorted_bf16",
                "laminar_t16_k2_gu_prefill_sc_r2",
                "laminar_t16_k3_gu_prefill_sc_r2",
                "laminar_t16_k2_w2_prefill_ep_r4",
                "laminar_t16_k3_w2_prefill_ep_r4",
                "laminar_t16_slot_combine_bf16",
            ]);
        }
        names
    }
}

/// ABI parameter struct for `laminar_fp8_b32_gemm_m4_{64x32x64,128x64x64}` (`[[buffer(4)]]`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LaminarFp8GemmM4Params {
    /// Batch / token count `M`.
    pub m: u32,
    /// Output features `N`.
    pub n: u32,
    /// Input features `K` (`K % 64 == 0`).
    pub k: u32,
    /// Scale matrix row stride in UE8M0 blocks (`>= ceil(K / 32)`).
    pub s_stride: u32,
    /// Non-zero to accumulate `y += x @ w^T` in place; zero to overwrite `y`.
    pub add_inplace: u32,
}

/// ABI parameter struct for `laminar_grouped_fp8_b32_m4_{64x32x64,128x64x64}` (`[[buffer(4)]]`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LaminarGroupedFp8M4Params {
    /// Batch / token count `M`.
    pub m: u32,
    /// Number of independent groups (`grid.z = o_groups`).
    pub o_groups: u32,
    /// Output rank per group.
    pub o_rank: u32,
    /// Input dimension per group (`group_in % 64 == 0`).
    pub group_in: u32,
    /// Scale matrix row stride in UE8M0 blocks.
    pub s_stride: u32,
}

/// ABI parameter struct for `laminar_fp8_b32_gate_up_swiglu_m4_{64x32x64,128x64x64}` (`[[buffer(6)]]`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LaminarFp8GateUpM4Params {
    /// Batch / token count `M`.
    pub m: u32,
    /// Intermediate output features `N`.
    pub n: u32,
    /// Input features `K` (`K % 64 == 0`).
    pub k: u32,
    /// Scale matrix row stride in UE8M0 blocks.
    pub s_stride: u32,
    /// Symmetric clamp limit for gate and up projections (`<= 0.0` disables clamping).
    pub limit: f32,
}

/// ABI parameter struct for `laminar_gemm_int8_rowwise_m4_64x32x64` (`[[buffer(4)]]`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LaminarInt8RowwiseM4Params {
    /// Batch / token count `M`.
    pub m: u32,
    /// Vocabulary / output features `N`.
    pub n: u32,
    /// Input features `K` (`K % 64 == 0`).
    pub k: u32,
}

/// ABI parameter struct for `laminar_bf16_gemm_f32_scale_m4_64x32x64` (`[[buffer(3)]]`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LaminarBf16GemmScaleM4Params {
    /// Batch / token count `M`.
    pub m: u32,
    /// Output features `N`.
    pub n: u32,
    /// Input features `K` (`K % 64 == 0`).
    pub k: u32,
    /// Output scalar multiplier applied in FP32.
    pub scale: f32,
}

/// ABI parameter struct for `laminar_mhc_proj_m4_64x32x64` (`[[buffer(3)]]`) and
/// `laminar_mhc_row_sumsq_bf16` (`[[buffer(2)]]`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LaminarMhcProjM4Params {
    /// Batch / token count `M`.
    pub m: u32,
    /// Number of mHC mixing projection outputs (`mixes_out` stride is `mix_hc + 1`).
    pub mix_hc: u32,
    /// Flattened stream dimension `hc * dim` (`hc_dim % (k_split * 64) == 0`).
    pub hc_dim: u32,
    /// Number of Split-K partitions along `hc_dim`.
    pub k_split: u32,
}

/// ABI parameter struct for `laminar_t16_gather_x_sorted_bf16` (`[[buffer(3)]]`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LaminarT16GatherSortedParams {
    /// Total routed token-expert slots (`num_tokens * topk`).
    pub total_slots: u32,
    /// Routed top-K experts per token.
    pub topk: u32,
    /// Hidden dimension (`hidden_dim % 4 == 0`).
    pub hidden_dim: u32,
}

/// ABI parameter struct for `laminar_t16_k{2,3}_gu_prefill_{sc_r2,m4_16,m4_32,m4_64}` (`[[buffer(11)]]`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LaminarT16PrefillGuParams {
    /// Number of input tokens `T`.
    pub num_tokens: u32,
    /// Routed top-K experts per token.
    pub topk: u32,
    /// Input hidden dimension (`hidden_dim % 256 == 0`).
    pub hidden_dim: u32,
    /// Expert intermediate dimension.
    pub inter_dim: u32,
    /// Log2 scale group size (`group_size = 1 << group_shift`).
    pub group_shift: u32,
    /// SwiGLU clamp limit (`<= 0.0` disables clamping; gate clamped `<= limit`, up `[-limit, limit]`).
    pub swiglu_limit: f32,
    /// Inclusive minimum expert token count `bc` handled by this bucket.
    pub min_bc: u32,
    /// Exclusive maximum expert token count `bc` handled by this bucket.
    pub max_bc_excl: u32,
    /// Grid Z split factor across `bc` tiles (`>= 1`).
    pub grid_z: u32,
}

/// ABI parameter struct for `laminar_t16_k{2,3}_w2_prefill_{ep_r4,m4_16,m4_32,m4_64}` (`[[buffer(10)]]`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LaminarT16PrefillW2Params {
    /// Number of input tokens `T`.
    pub num_tokens: u32,
    /// Routed top-K experts per token.
    pub topk: u32,
    /// Output latent / hidden dimension.
    pub latent_dim: u32,
    /// Input expert intermediate dimension (`hidden_dim % 256 == 0`).
    pub hidden_dim: u32,
    /// Log2 scale group size (`group_size = 1 << group_shift`).
    pub group_shift: u32,
    /// Inclusive minimum expert token count `bc` handled by this bucket.
    pub min_bc: u32,
    /// Exclusive maximum expert token count `bc` handled by this bucket.
    pub max_bc_excl: u32,
    /// Grid Z split factor across `bc` tiles (`>= 1`).
    pub grid_z: u32,
}

/// ABI parameter struct for `laminar_t16_slot_combine_bf16` (`[[buffer(2)]]`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LaminarT16SlotCombineParams {
    /// Number of input tokens `T`.
    pub num_tokens: u32,
    /// Routed top-K experts per token.
    pub topk: u32,
    /// Output latent / hidden dimension.
    pub latent_dim: u32,
}

/// ABI parameter struct for `laminar_sparse_kv_attn_{32q,64q}_m4_nvfp4_hd512` (`[[buffer(10)]]`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LaminarSparseKvAttnNvfp4M4Params {
    /// Query token count `T`.
    pub n_tokens: u32,
    /// Query head count (`H`).
    pub n_heads: u32,
    /// Starting sequence position of token `0`.
    pub start_pos: u32,
    /// Sliding-window capacity `W`.
    pub win: u32,
    /// Number of top-K compressed KV index slots per token.
    pub n_comp_slots: u32,
    /// Valid compressed KV table length.
    pub comp_len: u32,
    /// Non-zero when SWA ring buffer has wrapped (`new_q`/`new_s` hold positions `>= start_pos`).
    pub wrapped: u32,
    /// Softmax attention logit scale (`1 / sqrt(head_dim)`).
    pub softmax_scale: f32,
}
