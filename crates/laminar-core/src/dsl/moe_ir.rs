//! Composable Mixture-of-Experts Descriptor IR (`MoeSpec`).
//!
//! Unifies MoE routing (`RouterTopK`: sigmoid+bias, softmax, fast 256-expert softmax),
//! routed expert W1/Gate+Up projection with fused activation (`ExpertW1Act`, `ExpertGateUp`:
//! `ClampedRelu2`, `SwiGlu`), and routed expert W2 down-projection + weighted combine
//! (`ExpertDownCombine`) across quantization encodings (`Bf16`, `Fp8E4m3`, `Mxfp8`, `Mxfp4`,
//! `Nvfp4`, `Int8`, `AbsVq8d256`, `AbsVq4096`, `AbsVq4d256`, `AbsVq8d16`).
//!
//! Lowers to zero-spill CUDA (`sm_120a` / `sm_89`) and Apple Silicon Metal (MSL 3.1/4.0) while
//! preserving exact C/CUDA/Metal symbol names and parameter ABIs.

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

/// Core MoE operation family described by [`MoeSpec`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MoeOp {
    /// Router scoring + deterministic top-K expert selection + optional weight normalization/scaling.
    RouterTopK,
    /// Single-matrix routed expert up/W1 projection + fused activation (e.g. Mistral 5 clamped ReLU²).
    ExpertW1Act,
    /// Dual-matrix routed expert Gate + Up projection + fused SwiGLU (Llama/Qwen/Mixtral MoE).
    ExpertGateUp,
    /// Routed expert down/W2 projection + weighted combine across all `top_k` active slots.
    ExpertDownCombine,
    /// Block-1024 expert token-pair histogram, prefix scan, tile generation, and permutation.
    ExpertGroup,
    /// Single-CTA deterministic GPU unique-expert CSR grouping (`topk_ids[N*K] -> unique_expert_ids, csr_offsets, sorted_tok_slot, num_unique_out`), skipping `>= num_experts` / `u32::MAX` masked slots.
    ExpertCsrGroup,
}

impl MoeOp {
    /// Canonical lowercase `.lam` keyword.
    #[must_use]
    pub const fn keyword(self) -> &'static str {
        match self {
            Self::RouterTopK => "router_topk",
            Self::ExpertW1Act => "expert_w1_act",
            Self::ExpertGateUp => "expert_gate_up",
            Self::ExpertDownCombine => "expert_down_combine",
            Self::ExpertGroup => "expert_group",
            Self::ExpertCsrGroup => "expert_csr_group",
        }
    }
}

/// Router scoring & normalization strategy for [`MoeOp::RouterTopK`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MoeRouterMode {
    /// Sigmoid scoring + load-balancing bias + top-K + `routed_scale` renormalization (DeepSeek / Mistral 5).
    #[default]
    SigmoidBias,
    /// Softmax over `num_experts <= 256` BF16 logits + top-K + optional `norm_topk` + BF16 rounding (Qwen / Mixtral).
    Softmax,
    /// Fast 1-warp 256-expert softmax router with PDL wait/trigger (Qwen 4 decode).
    Softmax256,
    /// Unified DeepSeek-V3/V4 / GLM-5 / Kimi-K3 grouped Top-K router (softmax / sigmoid /
    /// sqrtsoftplus, optional bias, `n_group` + `topk_group`, renorm, and `routed_scaling_factor`).
    GroupTopk,
}

impl MoeRouterMode {
    /// Canonical lowercase `.lam` keyword.
    #[must_use]
    pub const fn keyword(self) -> &'static str {
        match self {
            Self::SigmoidBias => "sigmoid_bias",
            Self::Softmax => "softmax",
            Self::Softmax256 => "softmax_256",
            Self::GroupTopk => "group_topk",
        }
    }
}

/// Expert weight storage encoding for [`MoeSpec`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MoeWeightEnc {
    /// Dense BF16 expert weights.
    #[default]
    Bf16,
    /// FP8 E4M3 expert weights (per-row scale).
    Fp8E4m3,
    /// Block-128x128 FP8 E4M3 expert weights (`[E, ceil(N/128), ceil(K/128)]` F32 scales).
    Fp8B128,
    /// OCP MXFP8 (E4M3 + UE8M0 block-32 scales).
    Mxfp8,
    /// OCP MXFP4 (E2M1 + UE8M0 block-32 scales).
    Mxfp4,
    /// NVIDIA NVFP4 (E2M1 + FP8 E4M3 block-16 scales + F32 global scale).
    Nvfp4,
    /// NVIDIA NVFP4 with per-expert F32 `w_gs2[num_experts]` scale2 arrays (ModelOpt MoE).
    Nvfp4Pe,
    /// Symmetric INT8 expert weights.
    Int8,
    /// AbsVQ-8D-256 canonical (64 B/256w u8 codes: 32 x [idx_u8, sgn_u8] + F16 scales + 2 KB LUT + FWHT-256).
    AbsVq8d256,
    /// AbsVQ-8D-4096 (80 B/256w packed 12-bit idx + 8-bit signs + F16 scales + 32 KB LUT + FWHT-256).
    AbsVq4096,
    /// AbsVQ-4D-256 (96 B/256w 64 B u8 idxs + 32 B signs + F16 scales + 1 KB LUT + FWHT-256).
    AbsVq4d256,
    /// AbsVQ-8D-16 (48 B/256w 16 B nibbles + 32 B signs + F16 scales + 128 B LUT + FWHT-256).
    AbsVq8d16,
    /// QTIP V=2 (`PAIR1`, `S=6`, `K=3`, `48 B/256w`, `1.5625 bpw` + F16 scales + 512 B Gaussian LUT + FWHT-256).
    QtipV2K3,
    /// QTIP V=2 (`PAIR1`, `S=6`, `K=4`, `64 B/256w`, `2.0625 bpw` + F16 scales + 512 B Gaussian LUT + FWHT-256).
    QtipV2K4,
    /// QTIP V=2 (`PAIR1`, `S=6`, `K=5`, `80 B/256w`, `2.5625 bpw` + F16 scales + 512 B Gaussian LUT + FWHT-256).
    QtipV2K5,
    /// QTIP V=2 (`PAIR1`, `S=6`, `K=6`, `96 B/256w`, `3.0625 bpw` + F16 scales + 512 B Gaussian LUT + FWHT-256).
    QtipV2K6,
    /// QTIP V=2 (`PAIR1`, `S=6`, `K=7`, `112 B/256w`, `3.5625 bpw` + F16 scales + 512 B Gaussian LUT + FWHT-256).
    QtipV2K7,
    /// T16 Lookup-Free INT8 Trellis (`S=10`, `MUL=0x9597`, `K=2`, `32 B/256w`, `1.0625 bpw` + F16 scales, `0 B` LUT + FWHT-256).
    T16K2,
    /// T16 Lookup-Free INT8 Trellis (`S=10`, `MUL=0x9597`, `K=3`, `48 B/256w`, `1.5625 bpw` + F16 scales, `0 B` LUT + FWHT-256).
    T16K3,
    /// T16 Lookup-Free INT8 Trellis (`S=10`, `MUL=0x9597`, `K=4`, `64 B/256w`, `2.0625 bpw` + F16 scales, `0 B` LUT + FWHT-256).
    T16K4,
    /// T16 Lookup-Free INT8 Trellis (`S=10`, `MUL=0x9597`, `K=5`, `80 B/256w`, `2.5625 bpw` + F16 scales, `0 B` LUT + FWHT-256).
    T16K5,
    /// T16 Lookup-Free INT8 Trellis (`S=10`, `MUL=0x9597`, `K=6`, `96 B/256w`, `3.0625 bpw` + F16 scales, `0 B` LUT + FWHT-256).
    T16K6,
    /// T16 Lookup-Free INT8 Trellis (`S=10`, `MUL=0x9597`, `K=7`, `112 B/256w`, `3.5625 bpw` + F16 scales, `0 B` LUT + FWHT-256).
    T16K7,
    /// T16 Lookup-Free INT8 Trellis (`S=10`, `MUL=0x9597`, `K=8`, `128 B/256w`, `4.0625 bpw` + F16 scales, `0 B` LUT + FWHT-256).
    T16K8,
}

impl MoeWeightEnc {
    /// Canonical lowercase `.lam` keyword.
    #[must_use]
    pub const fn keyword(self) -> &'static str {
        match self {
            Self::Bf16 => "bf16",
            Self::Fp8E4m3 => "fp8_e4m3",
            Self::Fp8B128 => "fp8_b128",
            Self::Mxfp8 => "mxfp8",
            Self::Mxfp4 => "mxfp4",
            Self::Nvfp4 => "nvfp4",
            Self::Nvfp4Pe => "nvfp4_pe",
            Self::Int8 => "int8",
            Self::AbsVq8d256 => "absvq_8d256",
            Self::AbsVq4096 => "absvq_4096",
            Self::AbsVq4d256 => "absvq_4d256",
            Self::AbsVq8d16 => "absvq_8d16",
            Self::QtipV2K3 => "qtip_v2_k3",
            Self::QtipV2K4 => "qtip_v2_k4",
            Self::QtipV2K5 => "qtip_v2_k5",
            Self::QtipV2K6 => "qtip_v2_k6",
            Self::QtipV2K7 => "qtip_v2_k7",
            Self::T16K2 => "t16_k2",
            Self::T16K3 => "t16_k3",
            Self::T16K4 => "t16_k4",
            Self::T16K5 => "t16_k5",
            Self::T16K6 => "t16_k6",
            Self::T16K7 => "t16_k7",
            Self::T16K8 => "t16_k8",
        }
    }

    /// Maps to the closest [`QuantEncoding`] for cost-model / summary tables.
    #[must_use]
    pub const fn to_quant_encoding(self) -> QuantEncoding {
        match self {
            Self::Bf16 => QuantEncoding::Bf16,
            Self::Fp8E4m3 | Self::Fp8B128 => QuantEncoding::Fp8E4m3,
            Self::Mxfp8 => QuantEncoding::Mxfp8,
            Self::Int8 => QuantEncoding::Int8,
            Self::Mxfp4
            | Self::Nvfp4
            | Self::Nvfp4Pe
            | Self::AbsVq8d256
            | Self::AbsVq4096
            | Self::AbsVq4d256
            | Self::AbsVq8d16
            | Self::QtipV2K3
            | Self::QtipV2K4
            | Self::QtipV2K5
            | Self::QtipV2K6
            | Self::QtipV2K7
            | Self::T16K2
            | Self::T16K3
            | Self::T16K4
            | Self::T16K5
            | Self::T16K6
            | Self::T16K7
            | Self::T16K8 => QuantEncoding::Nvfp4,
        }
    }

    /// Returns `true` for Hadamard-rotated AbsVQ codebook encodings.
    #[must_use]
    pub const fn is_absvq(self) -> bool {
        matches!(
            self,
            Self::AbsVq8d256 | Self::AbsVq4096 | Self::AbsVq4d256 | Self::AbsVq8d16
        )
    }

    /// Returns `true` for QTIP V=2 (`PAIR1`, `S=6`) bitshift trellis encodings.
    #[must_use]
    pub const fn is_qtip_v2(self) -> bool {
        matches!(
            self,
            Self::QtipV2K3 | Self::QtipV2K4 | Self::QtipV2K5 | Self::QtipV2K6 | Self::QtipV2K7
        )
    }

    /// Returns the `K` input bit width (`3`, `4`, `5`, `6`, or `7`) for QTIP V=2 encodings.
    #[must_use]
    pub const fn qtip_v2_k_bits(self) -> Option<u32> {
        match self {
            Self::QtipV2K3 => Some(3),
            Self::QtipV2K4 => Some(4),
            Self::QtipV2K5 => Some(5),
            Self::QtipV2K6 => Some(6),
            Self::QtipV2K7 => Some(7),
            _ => None,
        }
    }

    /// Returns `true` for canonical `T16` Lookup-Free INT8 Trellis (`S=10`, `MUL=0x9597`) encodings.
    #[must_use]
    pub const fn is_t16(self) -> bool {
        matches!(
            self,
            Self::T16K2
                | Self::T16K3
                | Self::T16K4
                | Self::T16K5
                | Self::T16K6
                | Self::T16K7
                | Self::T16K8
        )
    }

    /// Returns the `K` bit-pair width (`2`..=`8`) for `T16` encodings.
    #[must_use]
    pub const fn t16_k_bits(self) -> Option<u32> {
        match self {
            Self::T16K2 => Some(2),
            Self::T16K3 => Some(3),
            Self::T16K4 => Some(4),
            Self::T16K5 => Some(5),
            Self::T16K6 => Some(6),
            Self::T16K7 => Some(7),
            Self::T16K8 => Some(8),
            _ => None,
        }
    }

    /// Returns the shared [`MoeQuantDecodeSpec`] for quantized MoE encodings
    /// (`AbsVq4d256`, `AbsVq4096`, `AbsVq8d256`, `AbsVq8d16`, `Mxfp4`, `Nvfp4`,
    /// `Nvfp4Pe`), or `None` for dense / non-block formats.
    #[cfg(any(
        feature = "backend-cuda",
        feature = "backend-metal",
        feature = "backend-vulkan"
    ))]
    #[must_use]
    pub(crate) const fn quant_decode_spec(self) -> Option<MoeQuantDecodeSpec> {
        MoeQuantDecodeSpec::for_enc(self)
    }
}

/// Compact per-encoding schedule & bit-layout specification shared across CUDA, Metal, and
/// Vulkan MoE codegen for AbsVQ (`4d256`, `4096`, `8d256`, `8d16`) and E2M1 block
/// (`Mxfp4`, `Nvfp4`, `Nvfp4Pe`) formats.
#[cfg(any(
    feature = "backend-cuda",
    feature = "backend-metal",
    feature = "backend-vulkan"
))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct MoeQuantDecodeSpec {
    pub(crate) enc: MoeWeightEnc,
    /// Bytes per 256-weight AbsVQ chunk (`96`, `80`, `64`, `48`; `0` for non-AbsVQ).
    pub(crate) chunk_bytes: u32,
    /// 128-bit `uint4` loads per 256-weight AbsVQ chunk (`chunk_bytes / 16`: `6`, `5`, `4`, `3`).
    pub(crate) u4_per_chunk: u32,
    /// Number of codebook entries (`256`, `4096`, `16`; `0` for non-AbsVQ).
    pub(crate) cb_entries: u32,
    /// True for 4D codebook (2 indices per 8-element lane); false for 8D codebook.
    pub(crate) is_4d: bool,
    /// True when the CUDA SMEM codebook + pipelined `uint4` streaming schedule applies.
    pub(crate) has_smem_lut_pipeline: bool,
    /// Number of `float4` entries in Metal threadgroup codebook LUT (`256`, `512`, `32`).
    pub(crate) metal_tg_cb_f4: u32,
    /// E2M1 block size log2 (`4` for NVFP4 block-16, `5` for MXFP4 block-32; `0` otherwise).
    pub(crate) e2m1_block_shift: u32,
}

#[cfg(any(
    feature = "backend-cuda",
    feature = "backend-metal",
    feature = "backend-vulkan"
))]
impl MoeQuantDecodeSpec {
    #[must_use]
    pub(crate) const fn for_enc(enc: MoeWeightEnc) -> Option<Self> {
        match enc {
            MoeWeightEnc::AbsVq4d256 => Some(Self {
                enc,
                chunk_bytes: 96,
                u4_per_chunk: 6,
                cb_entries: 256,
                is_4d: true,
                has_smem_lut_pipeline: true,
                metal_tg_cb_f4: 256,
                e2m1_block_shift: 0,
            }),
            MoeWeightEnc::AbsVq4096 => Some(Self {
                enc,
                chunk_bytes: 80,
                u4_per_chunk: 5,
                cb_entries: 4096,
                is_4d: false,
                has_smem_lut_pipeline: false,
                metal_tg_cb_f4: 0,
                e2m1_block_shift: 0,
            }),
            MoeWeightEnc::AbsVq8d256 => Some(Self {
                enc,
                chunk_bytes: 64,
                u4_per_chunk: 4,
                cb_entries: 256,
                is_4d: false,
                has_smem_lut_pipeline: true,
                metal_tg_cb_f4: 512,
                e2m1_block_shift: 0,
            }),
            MoeWeightEnc::AbsVq8d16 => Some(Self {
                enc,
                chunk_bytes: 48,
                u4_per_chunk: 3,
                cb_entries: 16,
                is_4d: false,
                has_smem_lut_pipeline: true,
                metal_tg_cb_f4: 32,
                e2m1_block_shift: 0,
            }),
            MoeWeightEnc::Mxfp4 => Some(Self {
                enc,
                chunk_bytes: 0,
                u4_per_chunk: 0,
                cb_entries: 0,
                is_4d: false,
                has_smem_lut_pipeline: false,
                metal_tg_cb_f4: 0,
                e2m1_block_shift: 5,
            }),
            MoeWeightEnc::Nvfp4 | MoeWeightEnc::Nvfp4Pe => Some(Self {
                enc,
                chunk_bytes: 0,
                u4_per_chunk: 0,
                cb_entries: 0,
                is_4d: false,
                has_smem_lut_pipeline: false,
                metal_tg_cb_f4: 0,
                e2m1_block_shift: 4,
            }),
            _ => None,
        }
    }

    /// CUDA extraction of `{pfx}idx` / `{pfx}sgn` (or `{pfx}idxs` for 4D) from an AbsVQ chunk
    /// pointer `sq_var` (`const uint8_t*`) for one lane.
    #[cfg(feature = "backend-cuda")]
    #[must_use]
    pub(crate) fn cuda_extract_absvq_chunk(self, sq_var: &str, pfx: &str) -> String {
        match self.enc {
            MoeWeightEnc::AbsVq8d16 => format!(
                "const uint8_t {pfx}nb = {sq_var}[lane >> 1u];\n\
                 const uint32_t {pfx}idx = ((lane & 1u) != 0u) ? ({pfx}nb >> 4u) : ({pfx}nb & 0x0fu);\n\
                 const uint32_t {pfx}sgn = {sq_var}[16u + lane];"
            ),
            MoeWeightEnc::AbsVq8d256 => format!(
                "const uint16_t {pfx}cd = reinterpret_cast<const uint16_t*>({sq_var})[lane];\n\
                 const uint32_t {pfx}idx = {pfx}cd & 0xffu;\n\
                 const uint32_t {pfx}sgn = {pfx}cd >> 8u;"
            ),
            MoeWeightEnc::AbsVq4096 => format!(
                "const uint32_t {pfx}idx = odd_lane\n\
                     ? ((static_cast<uint32_t>({sq_var}[pair_off + 1u]) >> 4u) | (static_cast<uint32_t>({sq_var}[pair_off + 2u]) << 4u))\n\
                     : (static_cast<uint32_t>({sq_var}[pair_off]) | ((static_cast<uint32_t>({sq_var}[pair_off + 1u]) & 0x0fu) << 8u));\n\
                 const uint32_t {pfx}sgn = {sq_var}[48u + lane];"
            ),
            MoeWeightEnc::AbsVq4d256 => format!(
                "const uint32_t {pfx}idxs = *reinterpret_cast<const uint16_t*>({sq_var} + lane * 2u);\n\
                 const uint32_t {pfx}sgn = {sq_var}[64u + lane];"
            ),
            _ => unreachable!("not a byte-packed AbsVQ chunk encoding"),
        }
    }

    /// Metal extraction of `{pfx}idx`/`{pfx}sgn` (or `{pfx}idxs`/`{pfx}sgn` for 4D) from `ch_var`.
    #[cfg(feature = "backend-metal")]
    #[must_use]
    pub(crate) fn metal_extract_absvq_chunk(self, ch_var: &str, pfx: &str) -> String {
        match self.enc {
            MoeWeightEnc::AbsVq8d16 => format!(
                "uchar {pfx}nb = {ch_var}[lane >> 1u];\n\
                 uint {pfx}idx = ((lane & 1u) != 0u) ? uint({pfx}nb >> 4u) : uint({pfx}nb & 0x0fu);\n\
                 uint {pfx}sgn = uint({ch_var}[16u + lane]);"
            ),
            MoeWeightEnc::AbsVq8d256 => format!(
                "ushort {pfx}cd = *(device const ushort*)({ch_var} + lane * 2u);\n\
                 uint {pfx}idx = uint({pfx}cd & 0xffu);\n\
                 uint {pfx}sgn = uint({pfx}cd >> 8u);"
            ),
            MoeWeightEnc::AbsVq4096 => format!(
                "uint {pfx}idx = odd_lane\n\
                     ? ((uint({ch_var}[pair_off + 1u]) >> 4u) | (uint({ch_var}[pair_off + 2u]) << 4u))\n\
                     : (uint({ch_var}[pair_off]) | ((uint({ch_var}[pair_off + 1u]) & 0x0fu) << 8u));\n\
                 uint {pfx}sgn = uint({ch_var}[48u + lane]);"
            ),
            MoeWeightEnc::AbsVq4d256 => format!(
                "uint {pfx}idxs = uint(*(device const ushort*)({ch_var} + lane * 2u));\n\
                 uint {pfx}sgn = uint({ch_var}[64u + lane]);"
            ),
            _ => unreachable!("not a byte-packed AbsVQ chunk encoding"),
        }
    }

    /// Vulkan GLSL extraction of `{pfx}i0`/`{pfx}i1`/`{pfx}sgn` (4D) or `{pfx}idx`/`{pfx}sgn` (8D)
    /// from buffer `buf` at offset `q_base` for lane variable `ln_var`.
    #[cfg(feature = "backend-vulkan")]
    #[must_use]
    pub(crate) fn vulkan_extract_absvq_chunk(self, buf: &str, ln_var: &str, pfx: &str) -> String {
        match self.enc {
            MoeWeightEnc::AbsVq4d256 => format!(
                "uint {pfx}i0 = uint({buf}[q_base + {ln_var} * 2u]);\n\
                 uint {pfx}i1 = uint({buf}[q_base + {ln_var} * 2u + 1u]);\n\
                 uint {pfx}sgn = uint({buf}[q_base + 64u + {ln_var}]);"
            ),
            MoeWeightEnc::AbsVq4096 => format!(
                "uint {pfx}po = ({ln_var} >> 1u) * 3u;\n\
                 uint {pfx}idx = (({ln_var} & 1u) != 0u)\n\
                     ? ((uint({buf}[q_base + {pfx}po + 1u]) >> 4u) | (uint({buf}[q_base + {pfx}po + 2u]) << 4u))\n\
                     : (uint({buf}[q_base + {pfx}po]) | ((uint({buf}[q_base + {pfx}po + 1u]) & 0xFu) << 8u));\n\
                 uint {pfx}sgn = uint({buf}[q_base + 48u + {ln_var}]);"
            ),
            MoeWeightEnc::AbsVq8d256 => format!(
                "uint {pfx}idx = uint({buf}[q_base + {ln_var} * 2u]);\n\
                 uint {pfx}sgn = uint({buf}[q_base + {ln_var} * 2u + 1u]);"
            ),
            MoeWeightEnc::AbsVq8d16 => format!(
                "uint {pfx}nb = uint({buf}[q_base + ({ln_var} >> 1u)]);\n\
                 uint {pfx}idx = (({ln_var} & 1u) != 0u) ? ({pfx}nb >> 4u) : ({pfx}nb & 0xFu);\n\
                 uint {pfx}sgn = uint({buf}[q_base + 16u + {ln_var}]);"
            ),
            _ => unreachable!("not a byte-packed AbsVQ chunk encoding"),
        }
    }
}

/// Fused activation function for routed expert projections.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MoeActivation {
    /// No activation (used by `RouterTopK` and `ExpertDownCombine`).
    #[default]
    None,
    /// Fused SwiGLU (`silu(gate) * up`).
    SwiGlu,
    /// Clamped SwiGLU (`gate = min(gate, limit); up = clamp(up, -limit, limit); silu(gate) * up` when `limit > 0`, else unclamped).
    ClampedSwiGlu,
    /// Clamped tanh + squared ReLU (`relu(bf16(clamp_scale * tanh(clamp(x * inv_clamp_scale, -10, 10))))^2`).
    ClampedRelu2,
    /// Unclamped squared ReLU (`max(0.0, x) * max(0.0, x)`).
    Relu2,
}

impl MoeActivation {
    /// Canonical lowercase `.lam` keyword.
    #[must_use]
    pub const fn keyword(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::SwiGlu => "swiglu",
            Self::ClampedSwiGlu => "clamped_swiglu",
            Self::ClampedRelu2 => "clamped_relu2",
            Self::Relu2 => "relu2",
        }
    }
}

/// Token dispatch / grouping mode for [`MoeSpec`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MoeBatchMode {
    /// Token-parallel routed dispatch (`grid = (ceil(dim/4), topk, num_tokens)` or `(ceil(dim/4), num_tokens, 1)`).
    #[default]
    TokenParallel,
    /// Grouped-expert tile dispatch over permuted token-expert pairs.
    Grouped,
    /// Unique-expert CSR weight-reuse dispatch over compacted `(unique_expert_ids, csr_offsets, sorted_tok_slot, num_unique_out)`.
    Csr,
}

impl MoeBatchMode {
    /// Canonical lowercase `.lam` keyword.
    #[must_use]
    pub const fn keyword(self) -> &'static str {
        match self {
            Self::TokenParallel => "token_parallel",
            Self::Grouped => "grouped",
            Self::Csr => "csr",
        }
    }
}

/// Complete composable MoE IR descriptor (`KernelBody::MoeDesc`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MoeSpec {
    /// Core MoE operation family.
    pub op: MoeOp,
    /// Expert weight storage encoding.
    #[serde(default)]
    pub weight_enc: MoeWeightEnc,
    /// Router scoring strategy (for `RouterTopK`).
    #[serde(default)]
    pub router_mode: MoeRouterMode,
    /// Fused expert activation (for `ExpertW1Act` / `ExpertGateUp`).
    #[serde(default)]
    pub activation: MoeActivation,
    /// Input activation encoding (default `Bf16`).
    #[serde(default = "default_bf16")]
    pub act_enc: QuantEncoding,
    /// Output tensor encoding (default `Bf16`).
    #[serde(default = "default_bf16")]
    pub out_enc: QuantEncoding,
    /// Nominal total expert count (e.g. `512` for Mistral 5, `256` for Qwen 4).
    #[serde(default = "default_num_experts")]
    pub num_experts: usize,
    /// Nominal active experts per token (`top_k`).
    #[serde(default = "default_top_k")]
    pub top_k: usize,
    /// Nominal model / latent hidden dimension.
    #[serde(default = "default_hidden_dim")]
    pub hidden_dim: usize,
    /// Nominal per-expert intermediate dimension.
    #[serde(default = "default_intermediate_dim")]
    pub intermediate_dim: usize,
    /// Token-parallel vs grouped batch dispatch mode.
    #[serde(default)]
    pub batch_mode: MoeBatchMode,
    /// Optional explicit ordered parameter list (empty uses canonical derived ABI).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub params: Vec<TileParam>,
}

const fn default_bf16() -> QuantEncoding {
    QuantEncoding::Bf16
}

const fn default_num_experts() -> usize {
    512
}

const fn default_top_k() -> usize {
    10
}

const fn default_hidden_dim() -> usize {
    768
}

const fn default_intermediate_dim() -> usize {
    4096
}

impl MoeSpec {
    /// Primary encoding for summary tables and recipe lookup.
    #[must_use]
    pub const fn primary_encoding(&self) -> QuantEncoding {
        match self.op {
            MoeOp::RouterTopK => match self.router_mode {
                MoeRouterMode::SigmoidBias | MoeRouterMode::GroupTopk => QuantEncoding::F32,
                MoeRouterMode::Softmax | MoeRouterMode::Softmax256 => QuantEncoding::Bf16,
            },
            MoeOp::ExpertW1Act | MoeOp::ExpertGateUp | MoeOp::ExpertDownCombine => {
                self.weight_enc.to_quant_encoding()
            }
            MoeOp::ExpertGroup => QuantEncoding::I32,
            MoeOp::ExpertCsrGroup => QuantEncoding::U32,
        }
    }

    /// Output storage encoding for Metal/runtime harnesses.
    #[must_use]
    pub const fn output_encoding(&self) -> QuantEncoding {
        match self.op {
            MoeOp::RouterTopK => QuantEncoding::F32,
            MoeOp::ExpertGroup => QuantEncoding::I32,
            MoeOp::ExpertCsrGroup => QuantEncoding::U32,
            MoeOp::ExpertW1Act | MoeOp::ExpertGateUp | MoeOp::ExpertDownCombine => self.out_enc,
        }
    }

    /// Returns the ordered CUDA/Metal ABI parameter list for this descriptor.
    #[expect(
        clippy::too_many_lines,
        reason = "Derives exact canonical ABIs across RouterTopK, ExpertW1Act, ExpertGateUp, and ExpertDownCombine encodings."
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
            MoeOp::RouterTopK => match self.router_mode {
                MoeRouterMode::SigmoidBias => vec![
                    buf("logits", ArgRole::ActivationIn, QuantEncoding::F32, true),
                    buf("biases", ArgRole::ReadOnlyWeight, QuantEncoding::F32, true),
                    buf("topk_ids", ArgRole::Output, QuantEncoding::U32, false),
                    buf("topk_weights", ArgRole::Output, QuantEncoding::F32, false),
                    scl("num_tokens", QuantEncoding::U32),
                    scl("num_experts", QuantEncoding::U32),
                    scl("topk", QuantEncoding::U32),
                    scl("bias_on_logits", QuantEncoding::U32),
                    scl("routed_scale", QuantEncoding::F32),
                ],
                MoeRouterMode::Softmax => vec![
                    buf("logits", ArgRole::ReadOnlyWeight, QuantEncoding::Bf16, true),
                    buf("topk_ids", ArgRole::Output, QuantEncoding::I32, false),
                    buf("topk_weights", ArgRole::Output, QuantEncoding::F32, false),
                    scl("rows", QuantEncoding::I32),
                    scl("num_experts", QuantEncoding::I32),
                    scl("top_k", QuantEncoding::I32),
                    scl("norm_topk", QuantEncoding::I32),
                ],
                MoeRouterMode::Softmax256 => vec![
                    buf("logits", ArgRole::ActivationIn, QuantEncoding::Bf16, true),
                    buf("topk_ids", ArgRole::Output, QuantEncoding::I32, false),
                    buf("topk_weights", ArgRole::Output, QuantEncoding::F32, false),
                    scl("rows", QuantEncoding::I32),
                    scl("top_k", QuantEncoding::I32),
                    scl("norm_topk", QuantEncoding::I32),
                ],
                MoeRouterMode::GroupTopk => vec![
                    buf("logits", ArgRole::ActivationIn, QuantEncoding::F32, true),
                    buf("bias", ArgRole::ReadOnlyWeight, QuantEncoding::F32, true),
                    buf("topk_ids", ArgRole::Output, QuantEncoding::U32, false),
                    buf("topk_weights", ArgRole::Output, QuantEncoding::F32, false),
                    scl("n_tokens", QuantEncoding::U32),
                    scl("num_experts", QuantEncoding::U32),
                    scl("top_k", QuantEncoding::U32),
                    scl("n_group", QuantEncoding::U32),
                    scl("topk_group", QuantEncoding::U32),
                    scl("scoring_mode", QuantEncoding::U32),
                    scl("has_bias", QuantEncoding::U32),
                    scl("renorm", QuantEncoding::U32),
                    scl("routed_scaling_factor", QuantEncoding::F32),
                ],
            },
            MoeOp::ExpertW1Act => {
                let mut params = vec![
                    buf("latent_in", ArgRole::ActivationIn, self.act_enc, true),
                    buf("topk_ids", ArgRole::Metadata, QuantEncoding::U32, true),
                ];
                match self.weight_enc {
                    MoeWeightEnc::Mxfp4
                    | MoeWeightEnc::Nvfp4
                    | MoeWeightEnc::Nvfp4Pe
                    | MoeWeightEnc::Fp8E4m3
                    | MoeWeightEnc::Fp8B128
                    | MoeWeightEnc::Mxfp8 => {
                        params.push(buf(
                            "w1_q",
                            ArgRole::ReadOnlyWeight,
                            QuantEncoding::U8,
                            true,
                        ));
                        params.push(buf(
                            "w1_s",
                            ArgRole::ReadOnlyWeight,
                            QuantEncoding::U8,
                            true,
                        ));
                    }
                    MoeWeightEnc::AbsVq4096
                    | MoeWeightEnc::AbsVq4d256
                    | MoeWeightEnc::AbsVq8d256
                    | MoeWeightEnc::AbsVq8d16
                    | MoeWeightEnc::QtipV2K3
                    | MoeWeightEnc::QtipV2K4
                    | MoeWeightEnc::QtipV2K5
                    | MoeWeightEnc::QtipV2K6
                    | MoeWeightEnc::QtipV2K7
                    | MoeWeightEnc::T16K2
                    | MoeWeightEnc::T16K3
                    | MoeWeightEnc::T16K4
                    | MoeWeightEnc::T16K5
                    | MoeWeightEnc::T16K6
                    | MoeWeightEnc::T16K7
                    | MoeWeightEnc::T16K8 => {
                        params.push(buf(
                            "w1_q",
                            ArgRole::ReadOnlyWeight,
                            QuantEncoding::U8,
                            true,
                        ));
                        params.push(buf(
                            "w1_s",
                            ArgRole::ReadOnlyWeight,
                            QuantEncoding::F16,
                            true,
                        ));
                        params.push(buf(
                            "cb_u8",
                            ArgRole::ReadOnlyWeight,
                            QuantEncoding::U8,
                            true,
                        ));
                    }
                    MoeWeightEnc::Bf16 => {
                        params.push(buf(
                            "w1",
                            ArgRole::ReadOnlyWeight,
                            QuantEncoding::Bf16,
                            true,
                        ));
                    }
                    MoeWeightEnc::Int8 => {
                        params.push(buf(
                            "w1_q",
                            ArgRole::ReadOnlyWeight,
                            QuantEncoding::Int8,
                            true,
                        ));
                        params.push(buf(
                            "w1_s",
                            ArgRole::ReadOnlyWeight,
                            QuantEncoding::F32,
                            true,
                        ));
                    }
                }
                params.push(buf("expert_hidden", ArgRole::Output, self.out_enc, false));
                params.push(scl("num_tokens", QuantEncoding::U32));
                params.push(scl("topk", QuantEncoding::U32));
                params.push(scl("latent_dim", QuantEncoding::U32));
                params.push(scl("hidden_dim", QuantEncoding::U32));
                if self.weight_enc == MoeWeightEnc::Nvfp4 {
                    params.push(scl("global_scale", QuantEncoding::F32));
                }
                if self.weight_enc.is_absvq()
                    || self.weight_enc.is_qtip_v2()
                    || self.weight_enc.is_t16()
                {
                    params.push(scl("group_shift", QuantEncoding::U32));
                }
                if self.activation == MoeActivation::ClampedRelu2 {
                    params.push(scl("clamp_scale", QuantEncoding::F32));
                    params.push(scl("inv_clamp_scale", QuantEncoding::F32));
                }
                params
            }
            MoeOp::ExpertGateUp => {
                let mut params = if self.batch_mode == MoeBatchMode::Csr {
                    vec![
                        buf("x", ArgRole::ActivationIn, self.act_enc, true),
                        buf(
                            "unique_expert_ids",
                            ArgRole::Metadata,
                            QuantEncoding::U32,
                            true,
                        ),
                        buf("csr_offsets", ArgRole::Metadata, QuantEncoding::U32, true),
                        buf(
                            "sorted_tok_slot",
                            ArgRole::Metadata,
                            QuantEncoding::U32,
                            true,
                        ),
                        buf(
                            "num_unique_out",
                            ArgRole::Metadata,
                            QuantEncoding::U32,
                            true,
                        ),
                    ]
                } else {
                    vec![
                        buf("x", ArgRole::ActivationIn, self.act_enc, true),
                        buf("topk_ids", ArgRole::Metadata, QuantEncoding::U32, true),
                    ]
                };
                match self.weight_enc {
                    MoeWeightEnc::Nvfp4 | MoeWeightEnc::Mxfp4 => {
                        params.push(buf(
                            "w_gate_q",
                            ArgRole::ReadOnlyWeight,
                            QuantEncoding::U8,
                            true,
                        ));
                        params.push(buf(
                            "w_gate_s",
                            ArgRole::ReadOnlyWeight,
                            QuantEncoding::U8,
                            true,
                        ));
                        params.push(buf(
                            "w_up_q",
                            ArgRole::ReadOnlyWeight,
                            QuantEncoding::U8,
                            true,
                        ));
                        params.push(buf(
                            "w_up_s",
                            ArgRole::ReadOnlyWeight,
                            QuantEncoding::U8,
                            true,
                        ));
                    }
                    MoeWeightEnc::Nvfp4Pe => {
                        params.push(buf(
                            "w_gate_q",
                            ArgRole::ReadOnlyWeight,
                            QuantEncoding::U8,
                            true,
                        ));
                        params.push(buf(
                            "w_gate_s",
                            ArgRole::ReadOnlyWeight,
                            QuantEncoding::U8,
                            true,
                        ));
                        params.push(buf(
                            "w_gate_gs2",
                            ArgRole::ReadOnlyWeight,
                            QuantEncoding::F32,
                            true,
                        ));
                        params.push(buf(
                            "w_up_q",
                            ArgRole::ReadOnlyWeight,
                            QuantEncoding::U8,
                            true,
                        ));
                        params.push(buf(
                            "w_up_s",
                            ArgRole::ReadOnlyWeight,
                            QuantEncoding::U8,
                            true,
                        ));
                        params.push(buf(
                            "w_up_gs2",
                            ArgRole::ReadOnlyWeight,
                            QuantEncoding::F32,
                            true,
                        ));
                    }
                    MoeWeightEnc::AbsVq4d256
                    | MoeWeightEnc::AbsVq4096
                    | MoeWeightEnc::AbsVq8d256
                    | MoeWeightEnc::AbsVq8d16
                    | MoeWeightEnc::QtipV2K3
                    | MoeWeightEnc::QtipV2K4
                    | MoeWeightEnc::QtipV2K5
                    | MoeWeightEnc::QtipV2K6
                    | MoeWeightEnc::QtipV2K7
                    | MoeWeightEnc::T16K2
                    | MoeWeightEnc::T16K3
                    | MoeWeightEnc::T16K4
                    | MoeWeightEnc::T16K5
                    | MoeWeightEnc::T16K6
                    | MoeWeightEnc::T16K7
                    | MoeWeightEnc::T16K8 => {
                        params.push(buf(
                            "w_gate_q",
                            ArgRole::ReadOnlyWeight,
                            QuantEncoding::U8,
                            true,
                        ));
                        params.push(buf(
                            "w_gate_s",
                            ArgRole::ReadOnlyWeight,
                            QuantEncoding::F16,
                            true,
                        ));
                        params.push(buf(
                            "w_up_q",
                            ArgRole::ReadOnlyWeight,
                            QuantEncoding::U8,
                            true,
                        ));
                        params.push(buf(
                            "w_up_s",
                            ArgRole::ReadOnlyWeight,
                            QuantEncoding::F16,
                            true,
                        ));
                        params.push(buf(
                            "cb_u8",
                            ArgRole::ReadOnlyWeight,
                            QuantEncoding::U8,
                            true,
                        ));
                    }
                    _ => {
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
                    }
                }
                params.push(buf("expert_hidden", ArgRole::Output, self.out_enc, false));
                params.push(scl("num_tokens", QuantEncoding::U32));
                params.push(scl("topk", QuantEncoding::U32));
                params.push(scl("hidden_dim", QuantEncoding::U32));
                params.push(scl("inter_dim", QuantEncoding::U32));
                if self.weight_enc == MoeWeightEnc::Nvfp4 {
                    params.push(scl("gs2_gate", QuantEncoding::F32));
                    params.push(scl("gs2_up", QuantEncoding::F32));
                }
                if self.weight_enc.is_absvq()
                    || self.weight_enc.is_qtip_v2()
                    || self.weight_enc.is_t16()
                {
                    params.push(scl("group_shift", QuantEncoding::U32));
                }
                if self.activation == MoeActivation::ClampedSwiGlu {
                    params.push(scl("swiglu_limit", QuantEncoding::F32));
                }
                if self.batch_mode == MoeBatchMode::Csr
                    && (self.weight_enc.is_absvq()
                        || self.weight_enc.is_qtip_v2()
                        || self.weight_enc.is_t16())
                {
                    params.push(scl("pre_rotated", QuantEncoding::U32));
                }
                params
            }
            MoeOp::ExpertDownCombine => {
                let mut params = if self.batch_mode == MoeBatchMode::Csr {
                    vec![
                        buf("expert_hidden", ArgRole::ActivationIn, self.act_enc, true),
                        buf("topk_weights", ArgRole::Metadata, QuantEncoding::F32, true),
                        buf(
                            "unique_expert_ids",
                            ArgRole::Metadata,
                            QuantEncoding::U32,
                            true,
                        ),
                        buf("csr_offsets", ArgRole::Metadata, QuantEncoding::U32, true),
                        buf(
                            "sorted_tok_slot",
                            ArgRole::Metadata,
                            QuantEncoding::U32,
                            true,
                        ),
                        buf(
                            "num_unique_out",
                            ArgRole::Metadata,
                            QuantEncoding::U32,
                            true,
                        ),
                    ]
                } else {
                    vec![
                        buf("expert_hidden", ArgRole::ActivationIn, self.act_enc, true),
                        buf("topk_ids", ArgRole::Metadata, QuantEncoding::U32, true),
                        buf("topk_weights", ArgRole::Metadata, QuantEncoding::F32, true),
                    ]
                };
                match self.weight_enc {
                    MoeWeightEnc::Mxfp4
                    | MoeWeightEnc::Nvfp4
                    | MoeWeightEnc::Fp8E4m3
                    | MoeWeightEnc::Fp8B128
                    | MoeWeightEnc::Mxfp8 => {
                        params.push(buf(
                            "w2_q",
                            ArgRole::ReadOnlyWeight,
                            QuantEncoding::U8,
                            true,
                        ));
                        params.push(buf(
                            "w2_s",
                            ArgRole::ReadOnlyWeight,
                            QuantEncoding::U8,
                            true,
                        ));
                    }
                    MoeWeightEnc::Nvfp4Pe => {
                        params.push(buf(
                            "w2_q",
                            ArgRole::ReadOnlyWeight,
                            QuantEncoding::U8,
                            true,
                        ));
                        params.push(buf(
                            "w2_s",
                            ArgRole::ReadOnlyWeight,
                            QuantEncoding::U8,
                            true,
                        ));
                        params.push(buf(
                            "w_gs2",
                            ArgRole::ReadOnlyWeight,
                            QuantEncoding::F32,
                            true,
                        ));
                    }
                    MoeWeightEnc::AbsVq4096
                    | MoeWeightEnc::AbsVq4d256
                    | MoeWeightEnc::AbsVq8d256
                    | MoeWeightEnc::AbsVq8d16
                    | MoeWeightEnc::QtipV2K3
                    | MoeWeightEnc::QtipV2K4
                    | MoeWeightEnc::QtipV2K5
                    | MoeWeightEnc::QtipV2K6
                    | MoeWeightEnc::QtipV2K7
                    | MoeWeightEnc::T16K2
                    | MoeWeightEnc::T16K3
                    | MoeWeightEnc::T16K4
                    | MoeWeightEnc::T16K5
                    | MoeWeightEnc::T16K6
                    | MoeWeightEnc::T16K7
                    | MoeWeightEnc::T16K8 => {
                        params.push(buf(
                            "w2_q",
                            ArgRole::ReadOnlyWeight,
                            QuantEncoding::U8,
                            true,
                        ));
                        params.push(buf(
                            "w2_s",
                            ArgRole::ReadOnlyWeight,
                            QuantEncoding::F16,
                            true,
                        ));
                        params.push(buf(
                            "cb_u8",
                            ArgRole::ReadOnlyWeight,
                            QuantEncoding::U8,
                            true,
                        ));
                    }
                    MoeWeightEnc::Bf16 => {
                        params.push(buf(
                            "w2",
                            ArgRole::ReadOnlyWeight,
                            QuantEncoding::Bf16,
                            true,
                        ));
                    }
                    MoeWeightEnc::Int8 => {
                        params.push(buf(
                            "w2_q",
                            ArgRole::ReadOnlyWeight,
                            QuantEncoding::Int8,
                            true,
                        ));
                        params.push(buf(
                            "w2_s",
                            ArgRole::ReadOnlyWeight,
                            QuantEncoding::F32,
                            true,
                        ));
                    }
                }
                params.push(buf("latent_out", ArgRole::Output, self.out_enc, false));
                params.push(scl("num_tokens", QuantEncoding::U32));
                params.push(scl("topk", QuantEncoding::U32));
                params.push(scl("latent_dim", QuantEncoding::U32));
                params.push(scl("hidden_dim", QuantEncoding::U32));
                if self.weight_enc == MoeWeightEnc::Nvfp4 {
                    params.push(scl("global_scale", QuantEncoding::F32));
                }
                if self.weight_enc.is_absvq()
                    || self.weight_enc.is_qtip_v2()
                    || self.weight_enc.is_t16()
                {
                    params.push(scl("group_shift", QuantEncoding::U32));
                    if self.batch_mode == MoeBatchMode::Csr {
                        params.push(scl("pre_rotated", QuantEncoding::U32));
                    }
                }
                params
            }
            MoeOp::ExpertGroup => vec![
                buf(
                    "topk_ids",
                    ArgRole::ReadOnlyWeight,
                    QuantEncoding::I32,
                    true,
                ),
                buf("perm", ArgRole::Output, QuantEncoding::I32, false),
                buf("tiles", ArgRole::Output, QuantEncoding::I32, false),
                buf("group_counts", ArgRole::Output, QuantEncoding::I32, false),
                scl("pairs", QuantEncoding::I32),
                scl("num_experts", QuantEncoding::I32),
            ],
            MoeOp::ExpertCsrGroup => vec![
                buf("topk_ids", ArgRole::Metadata, QuantEncoding::U32, true),
                buf(
                    "unique_expert_ids",
                    ArgRole::Output,
                    QuantEncoding::U32,
                    false,
                ),
                buf("csr_offsets", ArgRole::Output, QuantEncoding::U32, false),
                buf(
                    "sorted_tok_slot",
                    ArgRole::Output,
                    QuantEncoding::U32,
                    false,
                ),
                buf("num_unique_out", ArgRole::Output, QuantEncoding::U32, false),
                scl("total_slots", QuantEncoding::U32),
                scl("num_experts", QuantEncoding::U32),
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
    #[expect(
        clippy::too_many_lines,
        reason = "static SMEM table covering every MoE op, weight encoding, and batch mode"
    )]
    pub const fn estimated_smem_bytes(&self) -> usize {
        match self.op {
            MoeOp::RouterTopK => match self.router_mode {
                MoeRouterMode::SigmoidBias => (512 * 2 + 4 * 2 + 16) * 4,
                MoeRouterMode::Softmax => (8 * 3 + 16 * 2 + 1) * 4,
                MoeRouterMode::Softmax256 => 0,
                MoeRouterMode::GroupTopk => (512 * 2 + 64 * 2 + 8) * 4,
            },
            MoeOp::ExpertW1Act => 0,
            MoeOp::ExpertGateUp => {
                if matches!(self.weight_enc, MoeWeightEnc::AbsVq4d256) {
                    if matches!(self.batch_mode, MoeBatchMode::Csr) {
                        256 * 4 + 12 * 32 * 16 + 4 * 24 * 16 * 2 + 4 * 16 * 2 * 2 + 6 * 4 + 6 * 8
                    } else {
                        256 * 4 + 2 * 4 * 32 * 16 + 4 * 24 * 16 * 2 + 4 * 16 * 2 * 2
                    }
                } else if matches!(self.weight_enc, MoeWeightEnc::AbsVq8d256) {
                    if matches!(self.batch_mode, MoeBatchMode::Csr) {
                        256 * 16 + 12 * 32 * 16 + 4 * 32 * 16 * 2 + 4 * 32 * 2 * 2 + 6 * 4 + 6 * 8
                    } else {
                        256 * 16 + 8 * 32 * 16 + 4 * 32 * 16 * 2 + 4 * 32 * 2 * 2
                    }
                } else if matches!(self.weight_enc, MoeWeightEnc::AbsVq8d16) {
                    if matches!(self.batch_mode, MoeBatchMode::Csr) {
                        16 * 16 + 12 * 32 * 16 + 4 * 24 * 16 * 2 + 4 * 32 * 2 * 2 + 6 * 4 + 6 * 8
                    } else {
                        16 * 16 + 10 * 32 * 16 + 4 * 30 * 16 * 2 + 4 * 32 * 2 * 2
                    }
                } else if matches!(self.weight_enc, MoeWeightEnc::QtipV2K3) {
                    10_824
                } else if matches!(self.weight_enc, MoeWeightEnc::QtipV2K4) {
                    11_848
                } else if matches!(
                    self.weight_enc,
                    MoeWeightEnc::QtipV2K5 | MoeWeightEnc::QtipV2K6
                ) {
                    11_592
                } else if matches!(self.weight_enc, MoeWeightEnc::QtipV2K7) {
                    11_336
                } else if matches!(self.weight_enc, MoeWeightEnc::T16K2) {
                    9_160
                } else if matches!(self.weight_enc, MoeWeightEnc::T16K3) {
                    10_184
                } else if matches!(self.weight_enc, MoeWeightEnc::T16K4 | MoeWeightEnc::T16K8) {
                    11_208
                } else if matches!(self.weight_enc, MoeWeightEnc::T16K5 | MoeWeightEnc::T16K6) {
                    10_952
                } else if matches!(self.weight_enc, MoeWeightEnc::T16K7) {
                    10_696
                } else if matches!(self.weight_enc, MoeWeightEnc::Mxfp4)
                    && matches!(self.batch_mode, MoeBatchMode::Csr)
                {
                    4 * 6 * 4 + 4 * 6 * 8
                } else {
                    0
                }
            }
            MoeOp::ExpertDownCombine => {
                if matches!(self.weight_enc, MoeWeightEnc::AbsVq4d256) {
                    if matches!(self.batch_mode, MoeBatchMode::Csr) {
                        256 * 4
                            + 12 * 32 * 16
                            + 4 * 30 * 16
                            + 4 * 20 * 2
                            + 4 * 8 * 4
                            + 4 * 4 * 2
                            + 4 * 8
                    } else {
                        256 * 4 + 12 * 32 * 16 + 4 * 30 * 16 + 4 * 20 * 2
                    }
                } else if matches!(self.weight_enc, MoeWeightEnc::AbsVq8d256) {
                    if matches!(self.batch_mode, MoeBatchMode::Csr) {
                        256 * 16
                            + 9 * 32 * 16
                            + 4 * 32 * 16
                            + 4 * 32 * 2
                            + 4 * 8 * 4
                            + 4 * 4 * 2
                            + 4 * 8
                    } else {
                        256 * 16 + 9 * 32 * 16 + 4 * 32 * 16 + 4 * 32 * 2
                    }
                } else if matches!(self.weight_enc, MoeWeightEnc::AbsVq8d16) {
                    if matches!(self.batch_mode, MoeBatchMode::Csr) {
                        16 * 16
                            + 12 * 32 * 16
                            + 4 * 24 * 16
                            + 4 * 32 * 2
                            + 4 * 8 * 4
                            + 4 * 4 * 2
                            + 4 * 8
                    } else {
                        16 * 16 + 12 * 32 * 16 + 4 * 30 * 16 + 4 * 32 * 2
                    }
                } else if matches!(self.weight_enc, MoeWeightEnc::QtipV2K3) {
                    9_152
                } else if matches!(self.weight_enc, MoeWeightEnc::QtipV2K4) {
                    9_664
                } else if matches!(
                    self.weight_enc,
                    MoeWeightEnc::QtipV2K5 | MoeWeightEnc::QtipV2K6
                ) {
                    9_536
                } else if matches!(self.weight_enc, MoeWeightEnc::QtipV2K7) {
                    9_408
                } else if matches!(self.weight_enc, MoeWeightEnc::T16K2) {
                    8_000
                } else if matches!(self.weight_enc, MoeWeightEnc::T16K3) {
                    8_512
                } else if matches!(self.weight_enc, MoeWeightEnc::T16K4 | MoeWeightEnc::T16K8) {
                    9_024
                } else if matches!(self.weight_enc, MoeWeightEnc::T16K5 | MoeWeightEnc::T16K6) {
                    8_896
                } else if matches!(self.weight_enc, MoeWeightEnc::T16K7) {
                    8_768
                } else if matches!(self.weight_enc, MoeWeightEnc::Mxfp4)
                    && matches!(self.batch_mode, MoeBatchMode::Csr)
                {
                    4 * 8 * 4 + 4 * 6 * 4 * 2 + 4 * 6 * 8
                } else if matches!(self.batch_mode, MoeBatchMode::Csr) {
                    4 * 8 * 4
                } else {
                    0
                }
            }
            MoeOp::ExpertGroup => (1024 * 2 + 32) * 4,
            MoeOp::ExpertCsrGroup => (512 * 2 + 16) * 4,
        }
    }

    /// Architecture-aware shared / threadgroup memory estimate.
    #[must_use]
    pub const fn estimated_smem_bytes_for_arch(&self, arch: TargetArch) -> usize {
        let _ = arch;
        self.estimated_smem_bytes()
    }

    /// Default [`TileSchedule`] matching the exact block/tile geometry of this MoE op.
    #[must_use]
    pub const fn default_schedule(&self) -> TileSchedule {
        let (threads, tile_m, tile_k, reduce, unroll, min_blocks) = match self.op {
            MoeOp::RouterTopK => match self.router_mode {
                MoeRouterMode::SigmoidBias => (128, 1, 512, ReduceScope::Block, 1, 2),
                MoeRouterMode::Softmax => (256, 1, 256, ReduceScope::Block, 1, 0),
                MoeRouterMode::Softmax256 => (256, 1, 256, ReduceScope::Warp, 1, 0),
                MoeRouterMode::GroupTopk => (256, 1, 512, ReduceScope::Block, 1, 2),
            },
            MoeOp::ExpertGroup => (1024, 1, 1, ReduceScope::Block, 1, 1),
            MoeOp::ExpertCsrGroup => (256, 1, 512, ReduceScope::Block, 1, 2),
            MoeOp::ExpertW1Act | MoeOp::ExpertGateUp | MoeOp::ExpertDownCombine => {
                let tk = match self.weight_enc {
                    MoeWeightEnc::Nvfp4 | MoeWeightEnc::Nvfp4Pe => 512,
                    MoeWeightEnc::Mxfp4 | MoeWeightEnc::AbsVq4096
                        if matches!(self.op, MoeOp::ExpertDownCombine) =>
                    {
                        512
                    }
                    _ => 256,
                };
                (128, 4, tk, ReduceScope::Warp, 4, 2)
            }
        };
        TileSchedule {
            block_threads: threads,
            rows_per_warp: 1,
            tile_m,
            tile_n: 1,
            tile_k,
            split_k: 1,
            vec_bytes: 16,
            unroll,
            load_policy: LoadPolicy::CachedCa,
            stages: 1,
            preload_stages: 0,
            reduce_scope: reduce,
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
            transforms: Vec::new(),
        }
    }

    /// Validates structural invariants of this MoE descriptor.
    ///
    /// # Errors
    /// Returns an error if dimensions or encoding combinations are invalid.
    pub fn validate(&self) -> anyhow::Result<()> {
        ensure!(self.num_experts > 0, "moe_desc `num_experts` must be > 0");
        ensure!(self.top_k > 0, "moe_desc `top_k` must be > 0");
        ensure!(self.hidden_dim > 0, "moe_desc `hidden_dim` must be > 0");
        ensure!(
            self.intermediate_dim > 0,
            "moe_desc `intermediate_dim` must be > 0"
        );
        if self.op == MoeOp::RouterTopK {
            ensure!(
                self.top_k <= 16,
                "moe_desc `router_topk` supports `top_k <= 16` (got {})",
                self.top_k
            );
            if matches!(
                self.router_mode,
                MoeRouterMode::SigmoidBias | MoeRouterMode::GroupTopk
            ) {
                ensure!(
                    self.num_experts <= 512,
                    "moe_desc `sigmoid_bias` router supports `num_experts <= 512` (got {})",
                    self.num_experts
                );
            }
        }
        Ok(())
    }
}
