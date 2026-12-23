//! Kernel program specification and quantized tensor algebra for Laminar's Tile-Schedule DSL.
//!
//! A [`KernelProgram`] pairs an abstract [`KernelBody`] (quantized GEMV, tiled GEMM, fused
//! RMSNorm, SwiGLU, MoE combine, split-KV decode attention, recurrent Gated DeltaNet step, or
//! [`CustomKernelOp`]) with a hardware [`TileSchedule`] and composable [`EpilogueOp`] chain.
//! Programs are authored in Laminar's `.lam` language ([`crate::lang`]) and lower cleanly across
//! CUDA, Metal, Vulkan, and CPU SIMD.

use std::fmt;

use serde::{Deserialize, Serialize};

use crate::{
    dsl::{
        EmittedKernelSource,
        attention_ir::AttentionSpec,
        contract_ir::ContractSpec,
        dflash_ir::DflashSpec,
        epilogue::EpilogueOp,
        ext::CustomKernelOp,
        moe_ir::MoeSpec,
        scan_ir::ScanSpec,
        schedule::{TargetArch, TileSchedule},
        tiled_gemm_ir::TiledGemmSpec,
        tune::TuneSpace,
        utility_ir::UtilitySpec,
    },
    dtype::PointwiseStep,
    lang::types::DimExpr,
};

/// Element / block-quantized tensor encoding supported by Siphon's kernels.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum QuantEncoding {
    /// IEEE-754 64-bit floating point (`double`).
    F64,
    /// IEEE-754 32-bit floating point.
    F32,
    /// Brain floating point 16-bit (`bfloat16`).
    Bf16,
    /// IEEE-754 16-bit floating point (`half`).
    F16,
    /// OCP FP8 E4M3 without block scales.
    Fp8E4m3,
    /// Signed 8-bit integer (`int8_t`) for native INT8 Tensor Core (`m16n8k32`) and `dp4a` kernels.
    Int8,
    /// OCP MXFP8: FP8 E4M3 elements with one UE8M0 power-of-two scale per 32 elements.
    Mxfp8,
    /// NVIDIA NVFP4: E2M1 nibbles with one FP8 E4M3 scale per 16 elements and an F32 outer scale.
    Nvfp4,
    /// 4-bit symmetric/affine integer quantization with one FP16 scale per 32 elements.
    Int4G32,
    /// 4-bit affine integer quantization (`w = q * scale + bias`) with one FP16 scale/bias per 64 elements.
    Int4G64,
    /// Unsigned 8-bit integer / raw byte (`uint8_t`).
    U8,
    /// Unsigned 16-bit integer (`uint16_t`).
    U16,
    /// Signed 32-bit integer metadata/index element (`int32_t`).
    I32,
    /// Unsigned 32-bit integer metadata/packed-word element (`uint32_t`).
    U32,
    /// Signed 64-bit integer metadata/history element (`int64_t`).
    I64,
    /// Unsigned 64-bit integer pointer-table / device-address element (`uint64_t`).
    U64,
}

impl QuantEncoding {
    /// Nominal storage bits per logical element (excluding separate scale buffers).
    #[must_use]
    pub const fn payload_bits(self) -> usize {
        match self {
            Self::F64 | Self::I64 | Self::U64 => 64,
            Self::F32 | Self::I32 | Self::U32 => 32,
            Self::Bf16 | Self::F16 | Self::U16 => 16,
            Self::Fp8E4m3 | Self::Mxfp8 | Self::Int8 | Self::U8 => 8,
            Self::Nvfp4 | Self::Int4G32 | Self::Int4G64 => 4,
        }
    }

    /// Block scale group size in elements, if this encoding uses per-group scales.
    #[must_use]
    pub const fn group_size(self) -> Option<usize> {
        match self {
            Self::Int4G64 => Some(64),
            Self::Mxfp8 | Self::Int4G32 => Some(32),
            Self::Nvfp4 => Some(16),
            Self::F64
            | Self::F32
            | Self::Bf16
            | Self::F16
            | Self::Fp8E4m3
            | Self::Int8
            | Self::U8
            | Self::U16
            | Self::I32
            | Self::U32
            | Self::I64
            | Self::U64 => None,
        }
    }

    /// Returns `true` for 4-bit encodings packed two elements per byte.
    #[must_use]
    pub const fn is_sub_byte(self) -> bool {
        matches!(self, Self::Nvfp4 | Self::Int4G32 | Self::Int4G64)
    }

    /// Returns `true` for block-scaled encodings requiring a companion scale buffer.
    #[must_use]
    pub const fn has_block_scales(self) -> bool {
        self.group_size().is_some()
    }

    /// Returns `true` if this encoding carries a per-row/tensor F32 outer scale (`Nvfp4`).
    #[must_use]
    pub const fn has_outer_scale(self) -> bool {
        matches!(self, Self::Nvfp4)
    }

    /// Byte size of one contiguous payload row of `cols` elements.
    #[must_use]
    pub const fn payload_row_bytes(self, cols: usize) -> usize {
        (cols * self.payload_bits()).div_ceil(8)
    }

    /// Canonical CUDA C++ scalar/storage element type name.
    #[must_use]
    pub const fn cuda_storage_type(self) -> &'static str {
        match self {
            Self::F64 => "double",
            Self::F32 => "float",
            Self::Bf16 => "__nv_bfloat16",
            Self::F16 => "__half",
            Self::Fp8E4m3 | Self::Mxfp8 | Self::Nvfp4 | Self::Int4G32 | Self::U8 => "uint8_t",
            Self::Int8 => "int8_t",
            Self::U16 => "uint16_t",
            Self::Int4G64 | Self::U32 => "uint32_t",
            Self::I64 => "int64_t",
            Self::U64 => "uint64_t",
            Self::I32 => "int32_t",
        }
    }

    /// Canonical Metal Shading Language storage element type name.
    #[must_use]
    pub const fn metal_storage_type(self) -> &'static str {
        match self {
            Self::F64 | Self::F32 => "float",
            Self::Bf16 => "bfloat",
            Self::F16 => "half",
            Self::Fp8E4m3 | Self::Mxfp8 | Self::Nvfp4 | Self::Int4G32 | Self::U8 => "uchar",
            Self::Int8 => "char",
            Self::U16 => "ushort",
            Self::Int4G64 | Self::U32 => "uint",
            Self::I64 => "long",
            Self::U64 => "ulong",
            Self::I32 => "int",
        }
    }

    /// Canonical GLSL 4.60 buffer element type name.
    #[must_use]
    pub const fn glsl_storage_type(self) -> &'static str {
        match self {
            Self::F64 => "double",
            Self::F32 => "float",
            Self::F16 => "float16_t",
            Self::I32 => "int",
            Self::Bf16
            | Self::Fp8E4m3
            | Self::Int8
            | Self::U8
            | Self::Mxfp8
            | Self::Nvfp4
            | Self::Int4G32
            | Self::Int4G64
            | Self::U16
            | Self::U32 => "uint",
            Self::I64 => "int64_t",
            Self::U64 => "uint64_t",
        }
    }

    /// Canonical C++20 host SIMD element storage type name.
    #[must_use]
    pub const fn cpp_storage_type(self) -> &'static str {
        match self {
            Self::F64 => "double",
            Self::F32 => "float",
            Self::Bf16 | Self::F16 | Self::U16 => "uint16_t",
            Self::Fp8E4m3 | Self::Mxfp8 | Self::Nvfp4 | Self::Int4G32 | Self::U8 => "uint8_t",
            Self::Int8 => "int8_t",
            Self::Int4G64 | Self::U32 => "uint32_t",
            Self::I64 => "int64_t",
            Self::U64 => "uint64_t",
            Self::I32 => "int32_t",
        }
    }

    /// Converts this encoding into its unified [`crate::format::TensorFormat`].
    #[must_use]
    pub const fn to_tensor_format(self) -> crate::format::TensorFormat {
        crate::format::TensorFormat::from_quant_encoding(self)
    }

    /// Converts this encoding into its scalar payload [`crate::format::NumberFormat`].
    #[must_use]
    pub const fn to_number_format(self) -> crate::format::NumberFormat {
        crate::format::NumberFormat::from_quant_encoding(self)
    }

    /// Short lowercase identifier for tables and diagnostics.
    #[must_use]
    pub const fn short_name(self) -> &'static str {
        match self {
            Self::F64 => "f64",
            Self::F32 => "f32",
            Self::Bf16 => "bf16",
            Self::F16 => "f16",
            Self::Fp8E4m3 => "fp8_e4m3",
            Self::Int8 => "int8",
            Self::Mxfp8 => "mxfp8",
            Self::Nvfp4 => "nvfp4",
            Self::Int4G32 => "int4_g32",
            Self::Int4G64 => "int4_g64",
            Self::U8 => "u8",
            Self::U16 => "u16",
            Self::I32 => "i32",
            Self::U32 => "u32",
            Self::I64 => "i64",
            Self::U64 => "u64",
        }
    }
}

impl fmt::Display for QuantEncoding {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.short_name())
    }
}

/// Semantic memory role of a kernel pointer argument.
///
/// Controls CUDA pointer qualification and PDL (Programmatic Dependent Launch) safety:
/// under PDL, only [`ArgRole::ReadOnlyWeight`] pointers may carry `__restrict__` or be
/// preloaded before `pdl_wait()`. Marking [`ArgRole::ActivationIn`], [`ArgRole::Scratch`],
/// [`ArgRole::State`], or [`ArgRole::Metadata`] as `__restrict__` permits `ptxas` to emit
/// `ld.global.nc` and hoist reads of an earlier kernel's output above `pdl_wait()`, reading
/// stale data.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ArgRole {
    /// Immutable model weight or scale tensor safe for `__restrict__` and pre-`pdl_wait()` loads.
    ReadOnlyWeight,
    /// Dynamic activation input produced by a preceding kernel (MUST NOT be `__restrict__` under PDL).
    ActivationIn,
    /// Kernel output tensor.
    Output,
    /// Temporary workspace / split-K partial scratch buffer.
    Scratch,
    /// Persistent mutable state (KV cache, GDN recurrent state, conv state).
    State,
    /// Dynamic runtime metadata (expert routing IDs, token counts, sequence lengths).
    Metadata,
}

impl ArgRole {
    /// Returns `true` if a CUDA pointer parameter with this role may carry `__restrict__`.
    ///
    /// When `pdl_enabled` is `true`, ONLY [`Self::ReadOnlyWeight`] is permitted to carry
    /// `__restrict__`, matching the invariant audited by `scripts/pdl_audit.py`.
    #[must_use]
    pub const fn allows_cuda_restrict(self, pdl_enabled: bool) -> bool {
        if pdl_enabled {
            matches!(self, Self::ReadOnlyWeight)
        } else {
            matches!(
                self,
                Self::ReadOnlyWeight | Self::ActivationIn | Self::Output | Self::Metadata
            )
        }
    }

    /// Returns `true` if this argument may be read ahead of `pdl_wait()`.
    #[must_use]
    pub const fn safe_before_pdl_wait(self) -> bool {
        matches!(self, Self::ReadOnlyWeight)
    }
}

/// Memory layout of a tensor operand.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MemLayout {
    /// Standard contiguous row-major `[rows, cols]`.
    RowMajor,
    /// Column-major `[cols, rows]`.
    ColMajor,
    /// MMA fragment-paired / swizzled layout for tensor core `ldmatrix` / `mma.sync`.
    PairedMma,
    /// Block-paged KV cache `[num_blocks, num_kv_heads, block_tokens, head_dim]`.
    PagedKv,
}

/// Typed pointer argument descriptor derived from a [`KernelBody`] + epilogue chain.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct KernelArgSpec {
    /// Parameter identifier in emitted code.
    pub name: String,
    /// Semantic role (drives PDL `__restrict__` and preload legality).
    pub role: ArgRole,
    /// Element/block encoding.
    pub encoding: QuantEncoding,
    /// Tensor memory layout.
    pub layout: MemLayout,
    /// Whether the buffer is read-only (`const` in C++/CUDA/MSL, `readonly` in GLSL).
    pub read_only: bool,
    /// Optional symbolic tensor shape (`Tensor<[B, H], bf16>`). `None` denotes an unshaped buffer.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shape: Option<Vec<DimExpr>>,
}

/// Declarative algorithmic kernel body lowered across CUDA, Metal, Vulkan, and CPU SIMD.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum KernelBody {
    /// Decode / single-token quantized matrix-vector product `y = W @ x` (with optional grouped MoE).
    QuantGemv {
        /// Output rows (`M`).
        m: usize,
        /// Inner reduction dimension (`K`).
        k: usize,
        /// Weight matrix quantization encoding.
        weight_enc: QuantEncoding,
        /// Input activation encoding.
        act_enc: QuantEncoding,
        /// Output tensor encoding.
        out_enc: QuantEncoding,
        /// Optional number of routed experts sharing the weight tensor layout.
        grouped_experts: Option<usize>,
    },
    /// Prefill / speculative-verify / training tiled matrix-matrix multiplication:
    /// `C (+)= op(A) @ op(B)` (default `trans_a=false, trans_b=true` computes `C = A @ B^T`).
    TiledGemm {
        /// Output rows (`M`).
        m: usize,
        /// Output columns (`N`).
        n: usize,
        /// Inner reduction dimension (`K`).
        k: usize,
        /// Weight / RHS matrix encoding (`B`).
        weight_enc: QuantEncoding,
        /// Activation / LHS matrix encoding (`A`).
        act_enc: QuantEncoding,
        /// Output matrix encoding (`C`).
        out_enc: QuantEncoding,
        /// Transpose LHS matrix `A` (`A` stored as `[K, M]` when `true`, `[M, K]` when `false`).
        #[serde(default)]
        trans_a: bool,
        /// Transpose RHS matrix `B` (`B` stored as `[N, K]` when `true`, `[K, N]` when `false`).
        #[serde(default = "default_true")]
        trans_b: bool,
        /// Accumulate into output `C += acc` instead of overwriting (gradient accumulation).
        #[serde(default)]
        accumulate: bool,
    },
    /// RMS normalization with optional `(1 + w)` offset (Qwen/Gemma style) and fused residual add.
    RmsNorm {
        /// Hidden dimension (`K`).
        hidden: usize,
        /// Epsilon added to mean-square variance before `rsqrt`.
        eps: f32,
        /// Uses `(1.0 + weight[i])` when `true`, or `weight[i]` when `false`.
        one_plus_weight: bool,
        /// Fuses `x[i] += residual[i]` prior to normalization.
        residual_add: bool,
        /// Optional input/weight activation encoding (`None` defaults to `Bf16`).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        act_enc: Option<QuantEncoding>,
        /// Grouped-modulo weight layout (`w_base = (g * group_size) % weight_len`) with Qwen 4 exact 7-arg ABI.
        #[serde(default)]
        grouped: bool,
        /// Round normalized `x * inv_rms` to BF16 before multiplying by weight (Inkling 2 exact 4-arg ABI).
        #[serde(default)]
        round_normed_bf16: bool,
    },
    /// Fused dual-projection SwiGLU (`silu(x @ W_gate^T) * (x @ W_up^T)`).
    SwiGluFused {
        /// Input hidden dimension (`K`).
        hidden: usize,
        /// Intermediate FFN dimension (`N`).
        intermediate: usize,
        /// Weight encoding for both `W_gate` and `W_up`.
        weight_enc: QuantEncoding,
        /// Input activation encoding.
        act_enc: QuantEncoding,
        /// Output tensor encoding.
        out_enc: QuantEncoding,
        /// Optional top-k routed expert count (enables Qwen 4 drop-in grouped MoE decode ABI).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        grouped_experts: Option<usize>,
    },
    /// MoE expert down-projection + top-K weighted scatter-add combine into hidden state.
    MoeCombine {
        /// Model hidden dimension.
        hidden: usize,
        /// Number of active experts combined per token (`top_k`).
        top_k: usize,
        /// Expert down-projection weight encoding.
        weight_enc: QuantEncoding,
        /// Fuses single-CTA zero-atomic top-K combine with `+ sigmoid(shared_gate[0]) * shared_out[d]`.
        #[serde(default)]
        shared_gate: bool,
    },
    /// Split-KV grouped-query attention (GQA) decode kernel with online softmax.
    AttentionDecode {
        /// Per-head dimension (`D`).
        head_dim: usize,
        /// Number of query heads.
        num_q_heads: usize,
        /// Number of KV heads (`num_q_heads % num_kv_heads == 0`).
        num_kv_heads: usize,
        /// KV cache encoding (e.g. `Fp8E4m3`, `Bf16`, `F16`).
        kv_enc: QuantEncoding,
        /// Number of K/V sequence splits computed in parallel across blocks.
        split_kv: usize,
        /// Optional sliding window size (`None` = full causal; `Some(W)` = attend to last `W` tokens).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        sliding_window: Option<usize>,
        /// Number of initial attention sink tokens (`[0 .. sink_tokens)`) always attended in addition to `sliding_window`.
        #[serde(default)]
        sink_tokens: usize,
        /// Optional Gemma 2/3 logit softcap (`cap * tanhf(qk / cap)`).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        logit_softcap: Option<f32>,
        /// When `true`, one CTA/TG handles all `G = num_q_heads / num_kv_heads` query heads per KV head, loading K/V once.
        #[serde(default)]
        gqa_group_shared: bool,
        /// When `true`, applies Qwen 3.5/4 output gating `o * sigmoid(gate)`.
        #[serde(default)]
        output_gate: bool,
        /// Optional paged KV-cache block size (`Some(B)` indexes via `block_table[t / B] * B + (t % B)`).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        paged_block_size: Option<usize>,
    },
    /// FlashDecoding stage-2 log-sum-exp reduction combining `out_partial` + `lse_partial` across KV splits.
    AttentionSplitReduce {
        /// Per-head dimension (`D`).
        head_dim: usize,
        /// Number of query heads.
        num_q_heads: usize,
        /// Maximum / static number of KV splits.
        split_kv: usize,
        /// Final reduced output encoding (`Bf16`, `F16`, `F32`).
        out_enc: QuantEncoding,
        /// Optional sigmoid output gate applied to the final reduced attention output (`out *= sigmoid(gate)`).
        #[serde(default)]
        output_gate: bool,
    },
    /// Tiled causal FlashAttention-style prefill kernel with optional sliding window and softcap.
    AttentionPrefill {
        /// Per-head dimension (`D`).
        head_dim: usize,
        /// Number of query heads.
        num_q_heads: usize,
        /// Number of KV heads (`num_q_heads % num_kv_heads == 0`).
        num_kv_heads: usize,
        /// Optional sliding window size.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        sliding_window: Option<usize>,
        /// Optional Gemma 2/3 logit softcap (`cap * tanhf(qk / cap)`).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        logit_softcap: Option<f32>,
        /// Whether causal masking (`kv_pos <= q_pos`) is enforced.
        #[serde(default = "default_true")]
        causal: bool,
        /// Whether to write per-row natural log-sum-exp (`[batch, num_q_heads, seq_q]`) for KV-outer FA2 backward.
        #[serde(default)]
        save_lse: bool,
        /// Packed variable-length sequences indexed by `cu_seqlens` (`u32 [batch + 1]`).
        #[serde(default)]
        varlen: bool,
        /// Optional direct output storage encoding (`Bf16`, `F16`, `F32`).
        /// When `None`, falls back to epilogue `QuantizeOut` or `F32`.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        out_enc: Option<QuantEncoding>,
    },
    /// Absorbed Multi-Head Latent Attention (MLA) decode over compressed latent cache (DeepSeek-V2/V3/R1, Kimi K2).
    MlaDecode {
        /// Compressed KV latent dimension (`c_kv` width, e.g. `512`).
        kv_lora_rank: usize,
        /// Decoupled RoPE key/query head dimension (e.g. `64`).
        qk_rope_head_dim: usize,
        /// Value head dimension for downstream `W_UV` projection metadata (e.g. `128`).
        v_head_dim: usize,
        /// Number of query heads (e.g. `128`).
        num_q_heads: usize,
        /// Compressed latent cache encoding (`Fp8E4m3`, `Bf16`, `F16`, `F32`).
        kv_enc: QuantEncoding,
        /// Number of parallel sequence splits across blocks.
        split_kv: usize,
    },
    /// Recurrent Gated DeltaNet (GDN) linear-attention state update step.
    RecurrentGdnStep {
        /// Per-head state dimension (`D`, state is `[D, D]` per value head).
        head_dim: usize,
        /// Number of recurrent value heads (`V`).
        num_heads: usize,
        /// Recurrent state encoding (`F32`, `Bf16`, `F16`).
        state_enc: QuantEncoding,
        /// Number of key/query heads (`0` means equal to `num_heads`; non-zero maps `k_head = v_head / (num_heads / num_k_heads)`).
        #[serde(default)]
        num_k_heads: usize,
        /// When `true`, fuses per-head L2 normalization on `q` and `k` before the delta rule.
        #[serde(default)]
        l2_norm_qk: bool,
        /// When `true`, fuses gated RMSNorm (`rmsnorm(o) * norm_w * silu(z)`) on the output.
        #[serde(default)]
        gated_rmsnorm: bool,
    },
    /// Depthwise causal 1D convolution decode step with in-place state shift (shared by GDN & Mamba-2).
    CausalConv1dStep {
        /// Number of depthwise channels.
        channels: usize,
        /// Convolution kernel width (`K`, state stores previous `K - 1` tokens).
        kernel_size: usize,
        /// Whether to apply fused SiLU activation to the convolution output.
        #[serde(default)]
        silu: bool,
        /// Activation input/output encoding (`Bf16`, `F16`, `F32`).
        act_enc: QuantEncoding,
    },
    /// Mamba-2 / SSD recurrent state-space model step (`dt = softplus(dt_in + dt_bias)`, `h = exp(A*dt)*h + dt*B*x`).
    RecurrentSsmStep {
        /// Number of SSM heads.
        num_heads: usize,
        /// Per-head channel dimension (`P`).
        head_dim: usize,
        /// Per-head SSM state dimension (`N` / `d_state`).
        d_state: usize,
        /// Recurrent state storage encoding (`F32`, `Bf16`, `F16`).
        state_enc: QuantEncoding,
    },
    /// Fused partial RoPE (`rot_dim <= head_dim`), optional `(1 + w)` QK-RMSNorm, and quantized KV cache write.
    RopeQkNormKvWrite {
        /// Per-head dimension (`D`).
        head_dim: usize,
        /// Number of query heads.
        num_q_heads: usize,
        /// Number of KV heads.
        num_kv_heads: usize,
        /// Number of leading rotary dimensions (`rot_dim <= head_dim`, even).
        rot_dim: usize,
        /// RoPE base frequency (`theta`, e.g. `10_000_000.0`).
        rope_theta: f32,
        /// Uses `(1.0 + weight[i])` when `true`, or `weight[i]` when `false` for QK-RMSNorm.
        #[serde(default)]
        one_plus_weight: bool,
        /// Enables per-head QK-RMSNorm before RoPE.
        #[serde(default)]
        qk_norm: bool,
        /// Target KV cache storage encoding (`Fp8E4m3`, `Bf16`, `F16`, `F32`).
        kv_enc: QuantEncoding,
    },
    /// Fused online log-sum-exp cross-entropy loss (and optional fused `d_logits` backward)
    /// without materializing `[B*S, vocab]` softmax probabilities.
    CrossEntropyLoss {
        /// Vocabulary size (`V`).
        vocab_size: usize,
        /// Logits / gradient encoding (`F32`, `Bf16`, `F16`).
        act_enc: QuantEncoding,
        /// When `true`, also writes scaled `d_logits = (softmax(logits) - one_hot(target)) / N`.
        #[serde(default)]
        backward: bool,
    },
    /// Backward pass of RMSNorm computing `d_x` and reducing `d_w` across rows.
    RmsNormBwd {
        /// Hidden dimension (`K`).
        hidden: usize,
        /// RMSNorm epsilon.
        eps: f32,
        /// Uses `(1 + weight)` when `true`.
        one_plus_weight: bool,
        /// Activation / gradient encoding (`F32`, `Bf16`, `F16`).
        act_enc: QuantEncoding,
    },
    /// Elementwise fused SwiGLU backward (`d_gate = d_y * up * silu'(gate)`, `d_up = d_y * silu(gate)`).
    SiluMulBwd {
        /// Hidden / intermediate width per row.
        hidden: usize,
        /// Activation / gradient encoding (`F32`, `Bf16`, `F16`).
        act_enc: QuantEncoding,
    },
    /// Inverse Rotary Position Embedding backward (`[[cos, sin], [-sin, cos]]`) on `d_q` and `d_k`.
    RopeBwd {
        /// Per-head dimension (`D`).
        head_dim: usize,
        /// Number of query heads.
        num_q_heads: usize,
        /// Number of KV heads.
        num_kv_heads: usize,
        /// Leading rotary dimension (`rot_dim <= head_dim`, even).
        rot_dim: usize,
        /// RoPE base frequency (`theta`).
        rope_theta: f32,
        /// Gradient encoding (`F32`, `Bf16`, `F16`).
        act_enc: QuantEncoding,
    },
    /// FlashAttention-style recompute backward pass computing `dQ`, `dK`, `dV`.
    AttentionBwd {
        /// Per-head dimension (`D`).
        head_dim: usize,
        /// Number of query heads.
        num_q_heads: usize,
        /// Number of KV heads.
        num_kv_heads: usize,
        /// Whether causal masking is active.
        #[serde(default = "default_true")]
        causal: bool,
        /// Optional sliding window size.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        sliding_window: Option<usize>,
        /// Activation / gradient encoding (`F32`, `Bf16`, `F16`).
        act_enc: QuantEncoding,
        /// When `true`, emits the KV-outer FlashAttention-2 backward pipeline (`{sym}_prep`, `{sym}`, `{sym}_dq_cast`)
        /// consuming saved `lse` from `AttentionPrefill(save_lse = true)` with zero Pass-1 recomputation and zero `dK`/`dV` atomics.
        #[serde(default)]
        use_lse: bool,
        /// Packed variable-length sequences indexed by `cu_seqlens` (`u32 [batch + 1]`).
        #[serde(default)]
        varlen: bool,
        /// Optional direct output storage encoding for `d_k` and `d_v` (`Bf16`, `F16`, `F32`).
        /// Defaults to `F32` when `None`. When `Bf16`, KV-outer FA2 backward writes `d_k`/`d_v`
        /// directly as vectorized `__nv_bfloat162` with zero atomics and zero extra FP32 buffers.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        out_enc: Option<QuantEncoding>,
    },
    /// Single-pass fused decoupled AdamW parameter + moment update kernel.
    AdamWStep {
        /// Static parameter element count (runtime `n` overrides when dynamic).
        num_elems: usize,
        /// Learning rate.
        lr: f32,
        /// First-moment decay (`beta1`).
        beta1: f32,
        /// Second-moment decay (`beta2`).
        beta2: f32,
        /// Numerical stability epsilon.
        eps: f32,
        /// Decoupled weight decay coefficient.
        weight_decay: f32,
        /// Parameter & gradient encoding (`F32`, `Bf16`, `F16`).
        param_enc: QuantEncoding,
        /// Optimizer state (`m`, `v`) encoding (`F32`, `Bf16`, `F16`).
        state_enc: QuantEncoding,
    },
    /// Generic Inductor-lite fused elementwise micro-DAG kernel across `num_inputs` tensors.
    FusedElementwise {
        /// Number of input tensors bound to slots `0..num_inputs`.
        num_inputs: usize,
        /// Sequence of SSA pointwise micro-operations.
        steps: Vec<PointwiseStep>,
        /// Step indices written to output buffers.
        output_steps: Vec<usize>,
        /// Element storage encoding (`F32`, `Bf16`, `F16`).
        act_enc: QuantEncoding,
    },
    /// Token embedding table lookup `out[t, d] = weight[token_ids[t], d]`.
    EmbedLookup {
        /// Vocabulary table row count.
        vocab_size: usize,
        /// Embedding width (`hidden_size`).
        hidden: usize,
        /// Embedding table weight encoding (`F32`, `Bf16`, `F16`).
        weight_enc: QuantEncoding,
        /// Output activation encoding (`F32`, `Bf16`, `F16`).
        out_enc: QuantEncoding,
    },
    /// Embedding table backward scatter-add `d_weight[token_ids[t], d] += d_out[t, d]`.
    EmbedBwd {
        /// Vocabulary table row count.
        vocab_size: usize,
        /// Embedding width (`hidden_size`).
        hidden: usize,
        /// Upstream gradient encoding (`F32`, `Bf16`, `F16`).
        act_enc: QuantEncoding,
    },
    /// Global / per-tensor L2 gradient norm clipping (`{sym}_norm_sq` + `{sym}` scale kernel).
    GradClipNorm {
        /// Static element count (runtime `n` overrides when dynamic).
        num_elems: usize,
        /// Maximum allowed L2 norm.
        max_norm: f32,
        /// Gradient encoding (`F32`, `Bf16`, `F16`).
        act_enc: QuantEncoding,
    },
    /// Standard LayerNorm `(x - mean) * rsqrt(var + eps) * weight (+ bias)`.
    LayerNorm {
        /// Hidden row width.
        hidden: usize,
        /// Variance epsilon.
        eps: f32,
        /// Whether an additive bias vector is applied.
        has_bias: bool,
        /// Input/output encoding (`F32`, `Bf16`, `F16`).
        act_enc: QuantEncoding,
    },
    /// Standard LayerNorm backward computing `d_x`, `d_w`, and optional `d_b`.
    LayerNormBwd {
        /// Hidden row width.
        hidden: usize,
        /// Variance epsilon.
        eps: f32,
        /// Whether bias gradients are accumulated.
        has_bias: bool,
        /// Activation/gradient encoding (`F32`, `Bf16`, `F16`).
        act_enc: QuantEncoding,
    },
    /// Numerically stable row-wise softmax (or softmax backward when `backward = true`).
    Softmax {
        /// Row width along the softmax reduction axis.
        cols: usize,
        /// Activation/gradient encoding (`F32`, `Bf16`, `F16`).
        act_enc: QuantEncoding,
        /// When `true`, computes `d_x = y * (d_y - dot(d_y, y))`.
        #[serde(default)]
        backward: bool,
    },
    /// 1x32 OCP MXFP8 block quantizer (`BF16/F16/F32 -> E4M3 payload + UE8M0 scale per 32 elements`).
    QuantizeMxfp8 {
        /// Row width (`cols % 32 == 0`).
        cols: usize,
        /// Input activation/weight encoding (`Bf16`, `F16`, `F32`).
        act_enc: QuantEncoding,
    },
    /// Multi-stream Hyper-Connections up-mix (`H_pre` + fused `(1+w)` RMSNorm), down-mix (`H_res`/`H_post`),
    /// or residual broadcast-inject (`inject` / `inject_rms_norm`).
    HyperConnectionsMix {
        /// Hidden dimension (`hidden % 4 == 0`).
        hidden: usize,
        /// Number of hyper-connection residual streams (e.g. `4` for Qwen 4).
        streams: usize,
        /// `false` = up-mix + fused `(1+w)` RMSNorm; `true` = in-place residual down-mix.
        #[serde(default)]
        is_down: bool,
        /// RMSNorm epsilon (used for up-mix and fused inject+RMSNorm).
        eps: f32,
        /// Activation encoding (`Bf16`, `F16`, `F32`).
        act_enc: QuantEncoding,
        /// Optional residual broadcast-inject mode (`None` = standard up/down mix).
        #[serde(default)]
        inject_mode: HcInjectMode,
    },
    /// Per-Layer Embedding (PLE) table gather + scale + in-place residual add.
    PleGatherAdd {
        /// Hidden dimension.
        hidden: usize,
        /// Activation / table encoding (`Bf16`, `F16`, `F32`).
        act_enc: QuantEncoding,
    },
    /// Randomized 256-point Walsh-Hadamard transform + B256F INT8 block quantizer.
    H256QuantB256f {
        /// Row width (`cols % 256 == 0`).
        cols: usize,
        /// Input activation encoding (`Bf16`, `F16`, `F32`).
        act_enc: QuantEncoding,
    },
    /// HINT4XL (`L4G16M8-H256-B256F`) 4-bit LUT-quantized INT8 prefill GEMM.
    Hint4XlGemm {
        /// Nominal M rows.
        m: usize,
        /// Nominal N output columns.
        n: usize,
        /// Nominal K reduction dimension (`k % 256 == 0`).
        k: usize,
        /// `false` = exact per-256-K B256F scaling; `true` = per-row scaling (single int32 accumulator).
        #[serde(default)]
        per_row: bool,
        /// Output encoding (`Bf16`, `F16`, `F32`).
        out_enc: QuantEncoding,
    },
    /// HINT4XL (`L4G16M8-H256-B256F`) top-k MoE decode (`gate_up` SwiGLU or `down_combine`).
    Hint4XlMoe {
        /// Model hidden dimension (`hidden % 256 == 0`).
        hidden: usize,
        /// Per-expert intermediate dimension (`intermediate % 256 == 0`).
        intermediate: usize,
        /// Active experts per token (`top_k`).
        top_k: usize,
        /// `false` = fused Gate+Up+SwiGLU; `true` = Down + weighted combine across `top_k` slots.
        #[serde(default)]
        is_down: bool,
        /// Output encoding (`Bf16`, `F16`, `F32`).
        out_enc: QuantEncoding,
    },
    /// Top-K MoE router with warp bitonic sort and optional sigmoid + gate bias normalization.
    MoeRouter {
        /// Number of routed experts (e.g. `128`).
        num_experts: usize,
        /// Number of active experts selected per token (`top_k`).
        top_k: usize,
        /// Uses sigmoid scoring + gate bias + route scaling (DeepSeek / Inkling 2 style) when `true`.
        #[serde(default)]
        sigmoid_bias: bool,
    },
    /// Deterministic NaN-aware partial argmax final reduction (`(vals, idxs) -> out_ids`).
    ArgmaxPartials {
        /// Reduction block size (e.g. `256`).
        block_threads: usize,
    },
    /// First-class inline `.lam` scalar kernel (`map` / `reduce_rows`) lowered directly to
    /// 4-pass-verified [`BlockIr`](super::block_ir) for CUDA, Metal, Vulkan, Keel, CPU, and FP64 oracle.
    ScalarKernel(super::scalar_ir::ScalarKernelSpec),
    /// Direct declarative `.lam` `block { ... }` kernel authored directly in typed [`BlockIr`](super::block_ir)
    /// and verified by all 4 deterministic `BlockIr` passes across every backend.
    BlockKernel(Box<super::block_ir::BlockKernel>),
    /// Composable Contraction IR (`DenseGemv`, `GroupedMoeGateUp`, `GroupedMoeDownCombine`, `TiledGemm`)
    /// with pluggable [`crate::dsl::codec::FormatCodec`] and shared [`crate::dsl::epilogue_expr::TileExpr`] epilogue DAG.
    Contract(ContractSpec),
    /// Composable Tensor Core / `simdgroup_matrix` Tiled GEMM IR with pluggable [`crate::dsl::codec::FormatCodec`]
    /// and shared [`crate::dsl::epilogue_expr::TileExpr`] epilogue DAG.
    TiledGemmDesc(TiledGemmSpec),
    /// Composable Causal / Dilated Conv1D & Linear-Recurrence Scan IR with exact C ABI preservation
    /// and shared [`crate::dsl::epilogue_expr::TileExpr`] epilogue DAG.
    Scan(ScanSpec),
    /// Composable Attention IR (`QkNormKvAppend`, `GqaAttn`, `GqaSplitk`, `SplitkReduce`,
    /// `DsaKvAppend`, `MqaAttn`) lowering to zero-spill CUDA Tensor Core FlashDecoding and
    /// Apple Metal 4.0 Neural Accelerator / MSL 3.1 kernels.
    AttentionDesc(AttentionSpec),
    /// Composable DFlash-2 speculative draft & GPU-side coupled sampling IR (`ConvApply`,
    /// `TopkVocab`, `SelectorScore`, `PackTaps`, `SampleTopkpVerify`).
    DflashDesc(DflashSpec),
    /// Composable Decoder Utility & Dynamic Quantization IR (`EmbedQuant`, `Argmax`,
    /// `QuantActNvfp4`, `QuantActFp8E4m3`).
    UtilityDesc(UtilitySpec),
    /// Composable Mixture-of-Experts IR (`RouterTopK`, `ExpertW1Act`, `ExpertGateUp`,
    /// `ExpertDownCombine`) across MXFP4, NVFP4, BF16, and AbsVQ encodings.
    MoeDesc(MoeSpec),
    /// Open extension operator carrying typed per-backend inline intrinsics while inheriting
    /// all DSL safety contracts (PDL `__restrict__` hygiene, `__launch_bounds__`, validation).
    Custom(CustomKernelOp),
}

impl KernelBody {
    /// Short lowercase operator family name.
    #[must_use]
    pub const fn kind_name(&self) -> &'static str {
        match self {
            Self::QuantGemv { .. } => "quant_gemv",
            Self::TiledGemm { .. } => "tiled_gemm",
            Self::RmsNorm { .. } => "rms_norm",
            Self::SwiGluFused { .. } => "swiglu_fused",
            Self::MoeCombine { .. } => "moe_combine",
            Self::AttentionDecode { .. } => "attention_decode",
            Self::AttentionSplitReduce { .. } => "attention_split_reduce",
            Self::AttentionPrefill { .. } => "attention_prefill",
            Self::MlaDecode { .. } => "mla_decode",
            Self::RecurrentGdnStep { .. } => "recurrent_gdn_step",
            Self::CausalConv1dStep { .. } => "causal_conv1d_step",
            Self::RecurrentSsmStep { .. } => "recurrent_ssm_step",
            Self::RopeQkNormKvWrite { .. } => "rope_qknorm_kv_write",
            Self::CrossEntropyLoss { .. } => "cross_entropy_loss",
            Self::RmsNormBwd { .. } => "rms_norm_bwd",
            Self::SiluMulBwd { .. } => "silu_mul_bwd",
            Self::RopeBwd { .. } => "rope_bwd",
            Self::AttentionBwd { .. } => "attention_bwd",
            Self::AdamWStep { .. } => "adamw_step",
            Self::FusedElementwise { .. } => "fused_elementwise",
            Self::EmbedLookup { .. } => "embed_lookup",
            Self::EmbedBwd { .. } => "embed_bwd",
            Self::GradClipNorm { .. } => "grad_clip_norm",
            Self::LayerNorm { .. } => "layer_norm",
            Self::LayerNormBwd { .. } => "layer_norm_bwd",
            Self::Softmax { .. } => "softmax",
            Self::QuantizeMxfp8 { .. } => "quantize_mxfp8",
            Self::HyperConnectionsMix { .. } => "hyper_connections",
            Self::PleGatherAdd { .. } => "ple_gather_add",
            Self::H256QuantB256f { .. } => "h256_quant_b256f",
            Self::Hint4XlGemm { .. } => "hint4xl_gemm",
            Self::Hint4XlMoe { .. } => "hint4xl_moe",
            Self::MoeRouter { .. } => "moe_router",
            Self::ArgmaxPartials { .. } => "argmax_partials",
            Self::ScalarKernel(_) => "scalar_kernel",
            Self::BlockKernel(_) => "block_kernel",
            Self::Contract(_) => "contract",
            Self::TiledGemmDesc(_) => "tiled_gemm_desc",
            Self::Scan(_) => "scan",
            Self::AttentionDesc(_) => "attention_desc",
            Self::DflashDesc(_) => "dflash_desc",
            Self::UtilityDesc(_) => "utility_desc",
            Self::MoeDesc(_) => "moe_desc",
            Self::Custom(_) => "custom",
        }
    }

    /// Primary weight/cache/state encoding for summary tables.
    #[must_use]
    pub fn primary_encoding(&self) -> QuantEncoding {
        match self {
            Self::QuantGemv { weight_enc, .. }
            | Self::TiledGemm { weight_enc, .. }
            | Self::SwiGluFused { weight_enc, .. }
            | Self::MoeCombine { weight_enc, .. }
            | Self::EmbedLookup { weight_enc, .. } => *weight_enc,
            Self::RmsNorm { act_enc, .. } => act_enc.unwrap_or(QuantEncoding::Bf16),
            Self::AttentionPrefill { .. } => QuantEncoding::Bf16,
            Self::AttentionDecode { kv_enc, .. }
            | Self::MlaDecode { kv_enc, .. }
            | Self::RopeQkNormKvWrite { kv_enc, .. } => *kv_enc,
            Self::AttentionSplitReduce { out_enc, .. } => *out_enc,
            Self::RecurrentGdnStep { state_enc, .. } | Self::RecurrentSsmStep { state_enc, .. } => {
                *state_enc
            }
            Self::CausalConv1dStep { act_enc, .. }
            | Self::CrossEntropyLoss { act_enc, .. }
            | Self::RmsNormBwd { act_enc, .. }
            | Self::SiluMulBwd { act_enc, .. }
            | Self::RopeBwd { act_enc, .. }
            | Self::AttentionBwd { act_enc, .. }
            | Self::FusedElementwise { act_enc, .. }
            | Self::EmbedBwd { act_enc, .. }
            | Self::GradClipNorm { act_enc, .. }
            | Self::LayerNorm { act_enc, .. }
            | Self::LayerNormBwd { act_enc, .. }
            | Self::Softmax { act_enc, .. }
            | Self::HyperConnectionsMix { act_enc, .. }
            | Self::PleGatherAdd { act_enc, .. }
            | Self::H256QuantB256f { act_enc, .. } => *act_enc,
            Self::QuantizeMxfp8 { .. } => QuantEncoding::Mxfp8,
            Self::Hint4XlGemm { .. } | Self::Hint4XlMoe { .. } => QuantEncoding::Int8,
            Self::MoeRouter { .. } | Self::ArgmaxPartials { .. } => QuantEncoding::F32,
            Self::AdamWStep { param_enc, .. } => *param_enc,
            Self::ScalarKernel(s) => s.primary_encoding(),
            Self::BlockKernel(bk) => bk
                .abi
                .buffers()
                .next()
                .map_or(QuantEncoding::F32, |b| b.encoding),
            Self::Contract(c) => c.weight_enc,
            Self::TiledGemmDesc(g) => g.weight_enc,
            Self::Scan(s) => s.primary_encoding(),
            Self::AttentionDesc(a) => a.primary_encoding(),
            Self::DflashDesc(d) => d.primary_encoding(),
            Self::UtilityDesc(u) => u.primary_encoding(),
            Self::MoeDesc(m) => m.primary_encoding(),
            Self::Custom(custom) => custom.primary_encoding(),
        }
    }
}

/// Hyper-Connections residual broadcast-inject mode.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HcInjectMode {
    /// Standard Hyper-Connections up-mix or down-mix (selected by `is_down`).
    #[default]
    None,
    /// In-place residual broadcast-inject (`hyper[r,s,d] += block_out[r,d] * inj_w[r,s]`).
    Inject,
    /// Fused in-place residual broadcast-inject + 1-centered RMSNorm with PDL preload.
    InjectRmsNorm1p,
}

const fn default_true() -> bool {
    true
}

/// Complete declarative kernel program combining algorithm, hardware tile schedule, and epilogue.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct KernelProgram {
    /// Unique kernel identifier / default emitted entry symbol.
    pub name: String,
    /// Optional explicit emitted C/Metal entry symbol override (`#[entry("...")]`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub entry_symbol: Option<String>,
    /// Core operator algorithm and tensor shapes/encodings.
    pub body: KernelBody,
    /// Hardware tiling, pipelining, MMA, occupancy, and PDL schedule.
    pub schedule: TileSchedule,
    /// Ordered post-accumulation epilogue transformations and store policy.
    #[serde(default)]
    pub epilogue: Vec<EpilogueOp>,
    /// Optional declarative autotuning search space (`tune { ... }` block in `.lam`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tune_space: Option<TuneSpace>,
    /// Human-readable description of the kernel's purpose and model provenance.
    #[serde(default)]
    pub description: String,
}

impl KernelProgram {
    /// Formats this kernel program as canonical `.lam` source.
    #[must_use]
    pub fn to_lam(&self) -> String {
        crate::lang::format_lam(self)
    }

    /// Parses a single [`KernelProgram`] from `.lam` source text.
    pub fn from_lam(src: &str) -> anyhow::Result<Self> {
        crate::lang::parse_lam_single(src).map_err(anyhow::Error::new)
    }

    /// Validates architecture-independent structural invariants of this program.
    pub fn validate_structural(&self) -> anyhow::Result<()> {
        anyhow::ensure!(
            !self.name.trim().is_empty(),
            "kernel program name must not be empty"
        );
        self.schedule.validate_structural(&self.body)?;
        if let KernelBody::ScalarKernel(spec) = &self.body {
            let abi = self
                .kernel_abi()
                .ok_or_else(|| anyhow::anyhow!("scalar kernel `{}` missing ABI", self.name))?;
            let launch = super::lower_to_block_ir::launch_from_program(self);
            let _ = super::scalar_ir::lower_scalar_kernel_to_block_ir_with_schedule(
                &self.name,
                abi,
                launch,
                spec,
                &self.schedule,
            )?;
        }
        if matches!(self.body, KernelBody::BlockKernel(_))
            && let Some(res) = super::lower_to_block_ir::try_lower_to_block_ir(self)
        {
            let _ = res?;
        }
        Ok(())
    }

    /// Validates that this program's schedule, body, and CTA shared-memory barrier-epoch model
    /// obey all hardware and race-freedom laws for `arch`.
    pub fn validate(&self, arch: TargetArch) -> anyhow::Result<()> {
        anyhow::ensure!(
            !self.name.trim().is_empty(),
            "kernel program name must not be empty"
        );
        self.schedule.validate(&self.body, arch)?;
        if let Err(races) = super::memory_model::verify_program_memory_model(self) {
            let summary = races
                .iter()
                .map(|r| r.message.as_str())
                .collect::<Vec<_>>()
                .join("; ");
            anyhow::bail!(
                "CTA shared-memory race(s) detected in `{}`: {summary}",
                self.name
            );
        }
        Ok(())
    }

    /// Returns a copy of this program with its [`TileSchedule`] cleanly adapted for `arch`.
    #[must_use]
    pub fn adapted_for(&self, arch: TargetArch) -> Self {
        let mut copy = self.clone();
        copy.schedule = self.schedule.adapt_for_arch(&self.body, arch);
        copy
    }

    /// Returns all pointer parameter names guaranteed read-only (`ArgRole::ReadOnlyWeight`)
    /// for PDL pre-`ACQBULK` and `.CONSTANT` safety auditing.
    #[must_use]
    #[expect(
        clippy::too_many_lines,
        reason = "Dispatches read-only PDL parameter roles across every KernelBody variant."
    )]
    pub fn read_only_param_names(&self) -> std::collections::BTreeSet<String> {
        let mut out = std::collections::BTreeSet::new();
        match &self.body {
            KernelBody::ScalarKernel(s) => {
                out.extend(s.read_only_param_names());
            }
            KernelBody::BlockKernel(bk) => {
                out.extend(bk.pdl_readonly_buffers.iter().cloned());
            }
            KernelBody::Contract(c) => {
                out.extend(c.read_only_param_names());
            }
            KernelBody::TiledGemmDesc(g) => {
                out.extend(g.read_only_param_names());
            }
            KernelBody::Scan(s) => {
                out.extend(s.read_only_param_names());
            }
            KernelBody::AttentionDesc(a) => {
                out.extend(a.read_only_param_names());
            }
            KernelBody::DflashDesc(d) => {
                out.extend(d.read_only_param_names());
            }
            KernelBody::UtilityDesc(u) => {
                out.extend(u.read_only_param_names());
            }
            KernelBody::MoeDesc(m) => {
                out.extend(m.read_only_param_names());
            }
            KernelBody::Custom(custom) => {
                for arg in &custom.args {
                    if arg.role.safe_before_pdl_wait() {
                        out.insert(arg.name.clone());
                    }
                }
            }
            KernelBody::QuantGemv { .. } => {
                for name in [
                    "param_0", "param_1", "param_2", "w", "w_scales", "w_outer", "scales", "s2",
                    "weight", "w0", "s0", "s2_0", "w1", "s1", "s2_1", "w2", "s2_2", "w3", "s3",
                    "s2_3", "bias",
                ] {
                    out.insert(name.to_owned());
                }
            }
            KernelBody::TiledGemm { .. } => {
                for name in [
                    "b",
                    "b_scales",
                    "b_s2",
                    "scale_b",
                    "global_scale",
                    "scales",
                    "s2",
                    "bias",
                ] {
                    out.insert(name.to_owned());
                }
            }
            KernelBody::SwiGluFused { .. } => {
                for name in [
                    "w_gate",
                    "gate_scales",
                    "gate_outer",
                    "s_gate",
                    "s2_gate",
                    "w_up",
                    "up_scales",
                    "up_outer",
                    "s_up",
                    "s2_up",
                    "gate_w",
                    "gate_s",
                    "gate_s2",
                    "up_w",
                    "up_s",
                    "up_s2",
                ] {
                    out.insert(name.to_owned());
                }
            }
            KernelBody::MoeCombine { shared_gate, .. } => {
                for name in [
                    "w_down", "w_scales", "w_outer", "s_down", "s2_down", "down_w", "down_s",
                    "down_s2",
                ] {
                    out.insert(name.to_owned());
                }
                if *shared_gate {
                    out.insert("topk_ids".to_owned());
                    out.insert("topk_weights".to_owned());
                }
            }
            KernelBody::HyperConnectionsMix { inject_mode, .. } => {
                out.insert("norm_w".to_owned());
                if *inject_mode == HcInjectMode::InjectRmsNorm1p {
                    out.insert("hyper".to_owned());
                    out.insert("inj_w".to_owned());
                }
            }
            KernelBody::RmsNorm { .. }
            | KernelBody::LayerNorm { .. }
            | KernelBody::CausalConv1dStep { .. }
            | KernelBody::RecurrentGdnStep { .. }
            | KernelBody::RecurrentSsmStep { .. }
            | KernelBody::RopeQkNormKvWrite { .. }
            | KernelBody::FusedElementwise { .. }
            | KernelBody::EmbedLookup { .. } => {
                for name in [
                    "weight",
                    "w",
                    "norm_weight",
                    "bias",
                    "norm_w",
                    "conv_w",
                    "a_log",
                    "a_param",
                    "d_skip",
                    "dt_bias",
                    "q_norm_w",
                    "k_norm_w",
                    "embed",
                    "table",
                ] {
                    out.insert(name.to_owned());
                }
            }
            _ => {
                for name in ["weight", "scales", "bias"] {
                    out.insert(name.to_owned());
                }
            }
        }
        out
    }

    /// Validates and lowers this kernel program into target backend source code.
    pub fn emit(&self, arch: TargetArch) -> anyhow::Result<EmittedKernelSource> {
        self.validate(arch)?;
        match arch {
            TargetArch::CudaSm75
            | TargetArch::CudaSm80
            | TargetArch::CudaSm86
            | TargetArch::CudaSm89
            | TargetArch::CudaSm90a
            | TargetArch::CudaSm120a
            | TargetArch::CudaSm121a => super::emit_cuda(self, arch),
            TargetArch::RocmGfx1201 => super::emit_rocm(self, arch),
            TargetArch::Metal => super::emit_metal(self),
            TargetArch::VulkanCoopMat => super::emit_vulkan(self),
            TargetArch::LevelZero => super::emit_level_zero(
                self,
                &crate::target::TargetSpec::for_arch(TargetArch::LevelZero),
            ),
            TargetArch::WebGpu => super::emit_wgsl(
                self,
                &crate::target::TargetSpec::for_arch(TargetArch::WebGpu),
            ),
            TargetArch::WebGl2 => super::emit_webgl(
                self,
                &crate::target::TargetSpec::for_arch(TargetArch::WebGl2),
            ),
            TargetArch::CpuAvx512 | TargetArch::CpuAvx2 | TargetArch::CpuNeon => {
                super::emit_cpu(self, arch)
            }
        }
    }
}
