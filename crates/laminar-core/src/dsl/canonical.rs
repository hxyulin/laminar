//! Canonical Cross-Model Kernel Library (`stdlib/core_ops.lam`).
//!
//! Provides a model-agnostic registry ([`CanonicalOpSet`] / [`DecoderKernelRequirements`] /
//! [`CanonicalBundleSpec`]) and bundle emitters ([`emit_canonical_decoder_cuda_source`],
//! [`emit_canonical_decoder_metal_source`]) so Siphon's `GenericDecoderEngine` can compile
//! one minimal, exact CUDA or Metal kernel bundle for ANY transformer / MoE / speculative
//! decoder architecture (Llama 3/4, Qwen 3, Gemma 3/4, Muse Glimmer, Mistral, etc.) by passing
//! feature flags — without writing model-prefixed `.lam` files.

use std::collections::BTreeSet;

use serde::{Deserialize, Serialize};

use crate::{
    dsl::{
        KernelProgram, TargetArch, embedded_program, emit_cpu_bundle, emit_cuda_bundle,
        emit_level_zero_bundle, emit_metal_bundle, lower_vulkan,
    },
    target::TargetSpec,
};

/// Canonical names of all 57 model-agnostic declarative kernels in `stdlib/core_ops.lam`.
pub const CANONICAL_CORE_KERNEL_NAMES: &[&str] = &[
    // Elementwise, norms, and utilities (8)
    "laminar_rmsnorm_bf16",
    "laminar_post_norm_add_rmsnorm_bf16",
    "laminar_swiglu_bf16",
    "laminar_add_inplace_bf16",
    "laminar_embed_nvfp4_bf16",
    "laminar_argmax_f32",
    "laminar_quant_act_nvfp4",
    "laminar_quant_act_fp8_e4m3",
    // NVFP4 W4A16 GEMV/GEMM/LM-head (10)
    "laminar_gemv_nvfp4_bf16",
    "laminar_gemv_nvfp4_qkvg_bf16",
    "laminar_gemv_nvfp4_gate_up_swiglu_bf16",
    "laminar_gemm_nvfp4_bf16",
    "laminar_gemm_nvfp4_qkvg_bf16",
    "laminar_gemm_nvfp4_gate_up_swiglu_bf16",
    "laminar_gemm_nvfp4_prefill_bf16",
    "laminar_gemm_nvfp4_prefill_qkvg_bf16",
    "laminar_gemm_nvfp4_prefill_gate_up_swiglu_bf16",
    "laminar_lm_head_nvfp4_f32",
    // NVFP4 W4A4 & W4A8 TC GEMMs (10)
    "laminar_gemm_nvfp4_w4a4_bf16",
    "laminar_gemm_nvfp4_w4a4_qkvg_bf16",
    "laminar_gemm_nvfp4_w4a4_gate_up_swiglu_bf16",
    "laminar_lm_head_nvfp4_w4a4_f32",
    "laminar_gemm_nvfp4_w4a4_prefill_bf16",
    "laminar_gemm_nvfp4_w4a4_prefill_qkvg_bf16",
    "laminar_gemm_nvfp4_w4a4_prefill_gate_up_swiglu_bf16",
    "laminar_gemm_nvfp4_w4a8_prefill_bf16",
    "laminar_gemm_nvfp4_w4a8_prefill_qkvg_bf16",
    "laminar_gemm_nvfp4_w4a8_prefill_gate_up_swiglu_bf16",
    // Dense BF16 GEMM (2)
    "laminar_gemm_bf16",
    "laminar_gemm_bf16_small_n",
    // Attention (11)
    "laminar_qk_norm_rope_kv_append_bf16",
    "laminar_qk_norm_rope_kv_append_bf16_batched",
    "laminar_qk_norm_kv_append_nvfp4",
    "laminar_qk_norm_kv_append_nvfp4_batched",
    "laminar_gqa_attn_bf16",
    "laminar_gqa_attn_bf16_batched",
    "laminar_gqa_attn_bf16_splitk",
    "laminar_gqa_attn_bf16_batched_splitk",
    "laminar_gqa_attn_nvfp4_splitk",
    "laminar_gqa_attn_nvfp4_splitk_batched",
    "laminar_gqa_attn_splitk_reduce",
    // MoE (9)
    "laminar_moe_router_sigmoid_bias_topk",
    "laminar_moe_router_softmax_topk",
    "laminar_moe_mxfp4_w1_act",
    "laminar_moe_mxfp4_w2_combine",
    "laminar_moe_nvfp4_w1_act",
    "laminar_moe_nvfp4_w2_combine",
    "laminar_moe_nvfp4_gate_up_swiglu",
    "laminar_moe_bf16_gate_up_swiglu",
    "laminar_moe_bf16_down_combine",
    // DFlash-2 Speculative Draft & Verify (7)
    "laminar_dflash_qk_norm_rope_kv_append",
    "laminar_dflash_conv_apply",
    "laminar_dflash_attn_bf16",
    "laminar_dflash_topk_vocab",
    "laminar_dflash_selector_score",
    "laminar_dflash_pack_taps",
    "laminar_sample_topkp_dflash_f32",
];

/// Weight precision family requested for a canonical decoder bundle.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CanonicalWeightPrecision {
    /// Dense BF16 linear projections.
    Bf16,
    /// ModelOpt W4A16 NVFP4 linear projections (BF16 activations x NVFP4 weights).
    Nvfp4W4A16,
    /// Blackwell `sm_120a` native W4A4 NVFP4 Tensor Core GEMMs + on-the-fly NVFP4 activation quantizer.
    Nvfp4W4A4,
    /// Ada `sm_89+` W4A8 FP8 TC prefill GEMMs + per-row dynamic FP8 activation quantizer.
    Nvfp4W4A8,
}

/// KV cache precision family requested for a canonical decoder bundle.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CanonicalKvPrecision {
    /// BF16 KV cache (linear or sliding-window ring).
    #[default]
    Bf16,
    /// Unit-scale NVFP4 KV cache (Split-K FlashDecoding).
    Nvfp4,
    /// Hybrid SWA BF16 + global NVFP4 KV cache (Muse Glimmer / hybrid architectures).
    HybridBf16Nvfp4,
}

/// Attention dispatch variants requested for a canonical decoder bundle.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CanonicalAttentionKind {
    /// Single-slot / contiguous prefill & verify attention (`pos = pos0 + t`).
    GqaSingleSlot,
    /// Multi-stream indirect batched attention (`pos = pos_ids[b]`).
    GqaBatched,
    /// Multi-CTA Split-K FlashDecoding + log-sum-exp reduction.
    GqaSplitK,
}

/// Mixture-of-Experts op family requested for a canonical decoder bundle.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CanonicalMoeKind {
    /// Dense transformer (no MoE kernels emitted).
    #[default]
    None,
    /// Sigmoid+bias top-K router + OCP MXFP4 clamped-ReLU² experts (Mistral 5 style).
    SigmoidBiasMxfp4,
    /// Sigmoid+bias top-K router + NVFP4 clamped-ReLU² experts.
    SigmoidBiasNvfp4,
    /// Softmax top-K router + NVFP4 SwiGLU experts (Qwen / Mixtral NVFP4 style).
    SoftmaxNvfp4SwiGlu,
    /// Softmax top-K router + dense BF16 SwiGLU experts.
    SoftmaxBf16SwiGlu,
    /// Include all canonical MoE router + expert kernels.
    All,
}

/// Declarative feature specification selecting a minimal, exact cross-model kernel bundle
/// from `stdlib/core_ops.lam`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CanonicalBundleSpec {
    /// Weight precision families needed for linear projections & LM head.
    pub weight_precisions: Vec<CanonicalWeightPrecision>,
    /// KV cache storage precision.
    pub kv_precision: CanonicalKvPrecision,
    /// Attention dispatch variants (single-slot, batched, split-K).
    pub attention_modes: Vec<CanonicalAttentionKind>,
    /// Optional MoE routing & expert kernel family.
    pub moe: CanonicalMoeKind,
    /// Whether to include DFlash-2 speculative draft & GPU-side coupled sampling kernels.
    pub include_dflash: bool,
    /// Whether to include ModelOpt NVFP4 embedding lookup (`laminar_embed_nvfp4_bf16`).
    pub include_nvfp4_embed: bool,
}

/// Alias emphasizing architecture-level kernel requirements for `GenericDecoderEngine`.
pub type DecoderKernelRequirements = CanonicalBundleSpec;

impl Default for CanonicalBundleSpec {
    fn default() -> Self {
        Self::dense_nvfp4_decoder()
    }
}

impl CanonicalBundleSpec {
    /// Full canonical suite containing all 57 declarative kernels in `stdlib/core_ops.lam`.
    #[must_use]
    pub fn full() -> Self {
        Self {
            weight_precisions: vec![
                CanonicalWeightPrecision::Bf16,
                CanonicalWeightPrecision::Nvfp4W4A16,
                CanonicalWeightPrecision::Nvfp4W4A4,
                CanonicalWeightPrecision::Nvfp4W4A8,
            ],
            kv_precision: CanonicalKvPrecision::HybridBf16Nvfp4,
            attention_modes: vec![
                CanonicalAttentionKind::GqaSingleSlot,
                CanonicalAttentionKind::GqaBatched,
                CanonicalAttentionKind::GqaSplitK,
            ],
            moe: CanonicalMoeKind::All,
            include_dflash: true,
            include_nvfp4_embed: true,
        }
    }

    /// Minimal dense NVFP4 decoder bundle (W4A16 + W4A4 + W4A8 + hybrid BF16/NVFP4 KV + batched + split-K).
    #[must_use]
    pub fn dense_nvfp4_decoder() -> Self {
        Self {
            weight_precisions: vec![
                CanonicalWeightPrecision::Nvfp4W4A16,
                CanonicalWeightPrecision::Nvfp4W4A4,
                CanonicalWeightPrecision::Nvfp4W4A8,
                CanonicalWeightPrecision::Bf16,
            ],
            kv_precision: CanonicalKvPrecision::HybridBf16Nvfp4,
            attention_modes: vec![
                CanonicalAttentionKind::GqaSingleSlot,
                CanonicalAttentionKind::GqaBatched,
                CanonicalAttentionKind::GqaSplitK,
            ],
            moe: CanonicalMoeKind::None,
            include_dflash: false,
            include_nvfp4_embed: true,
        }
    }

    /// Minimal dense BF16 decoder bundle (BF16 GEMM + BF16 GQA attention + norms/SwiGLU/argmax).
    #[must_use]
    pub fn dense_bf16_decoder() -> Self {
        Self {
            weight_precisions: vec![CanonicalWeightPrecision::Bf16],
            kv_precision: CanonicalKvPrecision::Bf16,
            attention_modes: vec![
                CanonicalAttentionKind::GqaSingleSlot,
                CanonicalAttentionKind::GqaBatched,
            ],
            moe: CanonicalMoeKind::None,
            include_dflash: false,
            include_nvfp4_embed: false,
        }
    }

    /// Sparse MoE NVFP4 decoder bundle (W4A16 + NVFP4 SwiGLU experts + softmax router).
    #[must_use]
    pub fn moe_nvfp4_decoder() -> Self {
        Self {
            weight_precisions: vec![
                CanonicalWeightPrecision::Nvfp4W4A16,
                CanonicalWeightPrecision::Bf16,
            ],
            kv_precision: CanonicalKvPrecision::Bf16,
            attention_modes: vec![
                CanonicalAttentionKind::GqaSingleSlot,
                CanonicalAttentionKind::GqaSplitK,
            ],
            moe: CanonicalMoeKind::SoftmaxNvfp4SwiGlu,
            include_dflash: false,
            include_nvfp4_embed: true,
        }
    }

    /// Resolves the ordered, deduplicated list of canonical kernel symbol names required.
    #[expect(
        clippy::too_many_lines,
        reason = "Maps orthogonal weight, KV, attention, MoE, and DFlash feature flags to canonical kernel symbols."
    )]
    #[must_use]
    pub fn selected_kernel_names(&self) -> Vec<&'static str> {
        let mut selected: BTreeSet<&'static str> = BTreeSet::new();

        // Always-needed core decoder ops
        selected.insert("laminar_rmsnorm_bf16");
        selected.insert("laminar_post_norm_add_rmsnorm_bf16");
        selected.insert("laminar_swiglu_bf16");
        selected.insert("laminar_add_inplace_bf16");
        selected.insert("laminar_argmax_f32");
        if self.include_nvfp4_embed {
            selected.insert("laminar_embed_nvfp4_bf16");
        }

        for &wp in &self.weight_precisions {
            match wp {
                CanonicalWeightPrecision::Bf16 => {
                    selected.insert("laminar_gemm_bf16");
                    selected.insert("laminar_gemm_bf16_small_n");
                }
                CanonicalWeightPrecision::Nvfp4W4A16 => {
                    selected.insert("laminar_gemv_nvfp4_bf16");
                    selected.insert("laminar_gemv_nvfp4_qkvg_bf16");
                    selected.insert("laminar_gemv_nvfp4_gate_up_swiglu_bf16");
                    selected.insert("laminar_gemm_nvfp4_bf16");
                    selected.insert("laminar_gemm_nvfp4_qkvg_bf16");
                    selected.insert("laminar_gemm_nvfp4_gate_up_swiglu_bf16");
                    selected.insert("laminar_gemm_nvfp4_prefill_bf16");
                    selected.insert("laminar_gemm_nvfp4_prefill_qkvg_bf16");
                    selected.insert("laminar_gemm_nvfp4_prefill_gate_up_swiglu_bf16");
                    selected.insert("laminar_lm_head_nvfp4_f32");
                }
                CanonicalWeightPrecision::Nvfp4W4A4 => {
                    selected.insert("laminar_quant_act_nvfp4");
                    selected.insert("laminar_gemm_nvfp4_w4a4_bf16");
                    selected.insert("laminar_gemm_nvfp4_w4a4_qkvg_bf16");
                    selected.insert("laminar_gemm_nvfp4_w4a4_gate_up_swiglu_bf16");
                    selected.insert("laminar_lm_head_nvfp4_w4a4_f32");
                    selected.insert("laminar_gemm_nvfp4_w4a4_prefill_bf16");
                    selected.insert("laminar_gemm_nvfp4_w4a4_prefill_qkvg_bf16");
                    selected.insert("laminar_gemm_nvfp4_w4a4_prefill_gate_up_swiglu_bf16");
                }
                CanonicalWeightPrecision::Nvfp4W4A8 => {
                    selected.insert("laminar_quant_act_fp8_e4m3");
                    selected.insert("laminar_gemm_nvfp4_w4a8_prefill_bf16");
                    selected.insert("laminar_gemm_nvfp4_w4a8_prefill_qkvg_bf16");
                    selected.insert("laminar_gemm_nvfp4_w4a8_prefill_gate_up_swiglu_bf16");
                }
            }
        }

        let want_bf16_kv = matches!(
            self.kv_precision,
            CanonicalKvPrecision::Bf16 | CanonicalKvPrecision::HybridBf16Nvfp4
        );
        let want_nvfp4_kv = matches!(
            self.kv_precision,
            CanonicalKvPrecision::Nvfp4 | CanonicalKvPrecision::HybridBf16Nvfp4
        );
        let want_single = self
            .attention_modes
            .contains(&CanonicalAttentionKind::GqaSingleSlot);
        let want_batched = self
            .attention_modes
            .contains(&CanonicalAttentionKind::GqaBatched);
        let want_splitk = self
            .attention_modes
            .contains(&CanonicalAttentionKind::GqaSplitK);

        if want_bf16_kv {
            if want_single {
                selected.insert("laminar_qk_norm_rope_kv_append_bf16");
                selected.insert("laminar_gqa_attn_bf16");
            }
            if want_batched {
                selected.insert("laminar_qk_norm_rope_kv_append_bf16_batched");
                selected.insert("laminar_gqa_attn_bf16_batched");
            }
            if want_splitk {
                selected.insert("laminar_gqa_attn_bf16_splitk");
                selected.insert("laminar_gqa_attn_splitk_reduce");
                if want_batched {
                    selected.insert("laminar_gqa_attn_bf16_batched_splitk");
                }
            }
        }
        if want_nvfp4_kv {
            if want_single || want_splitk {
                selected.insert("laminar_qk_norm_kv_append_nvfp4");
                selected.insert("laminar_gqa_attn_nvfp4_splitk");
                selected.insert("laminar_gqa_attn_splitk_reduce");
            }
            if want_batched {
                selected.insert("laminar_qk_norm_kv_append_nvfp4_batched");
                selected.insert("laminar_gqa_attn_nvfp4_splitk_batched");
                selected.insert("laminar_gqa_attn_splitk_reduce");
            }
        }

        match self.moe {
            CanonicalMoeKind::None => {}
            CanonicalMoeKind::SigmoidBiasMxfp4 => {
                selected.insert("laminar_moe_router_sigmoid_bias_topk");
                selected.insert("laminar_moe_mxfp4_w1_act");
                selected.insert("laminar_moe_mxfp4_w2_combine");
            }
            CanonicalMoeKind::SigmoidBiasNvfp4 => {
                selected.insert("laminar_moe_router_sigmoid_bias_topk");
                selected.insert("laminar_moe_nvfp4_w1_act");
                selected.insert("laminar_moe_nvfp4_w2_combine");
            }
            CanonicalMoeKind::SoftmaxNvfp4SwiGlu => {
                selected.insert("laminar_moe_router_softmax_topk");
                selected.insert("laminar_moe_nvfp4_gate_up_swiglu");
                selected.insert("laminar_moe_nvfp4_w2_combine");
            }
            CanonicalMoeKind::SoftmaxBf16SwiGlu => {
                selected.insert("laminar_moe_router_softmax_topk");
                selected.insert("laminar_moe_bf16_gate_up_swiglu");
                selected.insert("laminar_moe_bf16_down_combine");
            }
            CanonicalMoeKind::All => {
                selected.insert("laminar_moe_router_sigmoid_bias_topk");
                selected.insert("laminar_moe_router_softmax_topk");
                selected.insert("laminar_moe_mxfp4_w1_act");
                selected.insert("laminar_moe_mxfp4_w2_combine");
                selected.insert("laminar_moe_nvfp4_w1_act");
                selected.insert("laminar_moe_nvfp4_w2_combine");
                selected.insert("laminar_moe_nvfp4_gate_up_swiglu");
                selected.insert("laminar_moe_bf16_gate_up_swiglu");
                selected.insert("laminar_moe_bf16_down_combine");
            }
        }

        if self.include_dflash {
            selected.insert("laminar_dflash_qk_norm_rope_kv_append");
            selected.insert("laminar_dflash_conv_apply");
            selected.insert("laminar_dflash_attn_bf16");
            selected.insert("laminar_dflash_topk_vocab");
            selected.insert("laminar_dflash_selector_score");
            selected.insert("laminar_dflash_pack_taps");
            selected.insert("laminar_sample_topkp_dflash_f32");
        }

        // Preserve canonical declaration order from CANONICAL_CORE_KERNEL_NAMES.
        CANONICAL_CORE_KERNEL_NAMES
            .iter()
            .copied()
            .filter(|name| selected.contains(name))
            .collect()
    }
}

/// Registry wrapper around `stdlib/core_ops.lam` supporting symbol lookup and alias resolution.
#[derive(Clone, Debug)]
pub struct CanonicalOpSet {
    programs: Vec<KernelProgram>,
}

impl CanonicalOpSet {
    /// Loads the embedded canonical cross-model kernel library from `stdlib/core_ops.lam`.
    #[must_use]
    pub fn load() -> Self {
        Self {
            programs: canonical_core_programs(),
        }
    }

    /// Returns all canonical [`KernelProgram`] definitions.
    #[must_use]
    pub fn programs(&self) -> &[KernelProgram] {
        &self.programs
    }

    /// Resolves either a canonical `laminar_*` name or a legacy `mg_*` / `ml5_*` alias.
    #[must_use]
    pub fn resolve(&self, name: &str) -> Option<&KernelProgram> {
        let canonical = resolve_canonical_alias(name).unwrap_or(name);
        self.programs.iter().find(|p| p.name == canonical)
    }
}

/// Returns all 57 canonical model-agnostic [`KernelProgram`]s from `stdlib/core_ops.lam`.
#[must_use]
pub fn canonical_core_programs() -> Vec<KernelProgram> {
    CANONICAL_CORE_KERNEL_NAMES
        .iter()
        .map(|&name| {
            embedded_program(name)
                .unwrap_or_else(|| panic!("missing embedded canonical kernel `{name}`"))
        })
        .collect()
}

/// Selects the minimal exact subset of canonical [`KernelProgram`]s matching `spec`.
#[must_use]
pub fn select_canonical_decoder_programs(spec: &CanonicalBundleSpec) -> Vec<KernelProgram> {
    spec.selected_kernel_names()
        .into_iter()
        .map(|name| {
            embedded_program(name)
                .unwrap_or_else(|| panic!("missing embedded canonical kernel `{name}`"))
        })
        .collect()
}

/// Emits one minimal, self-contained CUDA C++ source bundle for `spec` targeting `arch`
/// (`TargetArch::CudaSm120a` or `TargetArch::CudaSm89`).
///
/// # Errors
/// Returns an error if any selected kernel fails validation or CUDA lowering.
pub fn emit_canonical_decoder_cuda_source(
    spec: &CanonicalBundleSpec,
    arch: TargetArch,
) -> anyhow::Result<String> {
    let programs = select_canonical_decoder_programs(spec);
    emit_cuda_bundle(&programs, arch)
}

/// Emits one minimal, self-contained Apple Silicon Metal Shading Language (MSL 3.1/4.0) source
/// bundle for `spec`.
///
/// # Errors
/// Returns an error if any selected kernel fails validation or Metal lowering.
pub fn emit_canonical_decoder_metal_source(spec: &CanonicalBundleSpec) -> anyhow::Result<String> {
    let programs = select_canonical_decoder_programs(spec);
    emit_metal_bundle(&programs)
}

/// Emits one minimal, self-contained C++20 CPU SIMD (`AVX-512` / `AVX2` / `NEON`) source bundle
/// for `spec`, selecting the local host SIMD target (`CpuNeon` on `aarch64`, `CpuAvx512` on `x86_64`).
///
/// # Errors
/// Returns an error if any selected kernel fails validation or CPU lowering.
pub fn emit_canonical_decoder_cpu_source(spec: &CanonicalBundleSpec) -> anyhow::Result<String> {
    let arch = if cfg!(target_arch = "aarch64") {
        TargetArch::CpuNeon
    } else {
        TargetArch::CpuAvx512
    };
    emit_canonical_decoder_cpu_source_for_arch(spec, arch)
}

/// Emits one minimal, self-contained C++20 CPU SIMD source bundle for `spec` targeting an explicit
/// CPU [`TargetArch`] (`CpuAvx512`, `CpuAvx2`, or `CpuNeon`).
///
/// # Errors
/// Returns an error if any selected kernel fails validation or CPU lowering.
pub fn emit_canonical_decoder_cpu_source_for_arch(
    spec: &CanonicalBundleSpec,
    arch: TargetArch,
) -> anyhow::Result<String> {
    let programs = select_canonical_decoder_programs(spec);
    let emitted = emit_cpu_bundle("laminar_canonical_cpu", &programs, arch)?;
    Ok(emitted.source)
}

/// Emits one GLSL 4.60 / SPIR-V 1.3 compute shader per selected canonical kernel in `spec`,
/// returning ordered `(kernel_name, glsl_source)` pairs ready for `glslc` + `spirv-val` + `ash`.
///
/// # Errors
/// Returns an error if any selected kernel fails Vulkan lowering.
pub fn emit_canonical_decoder_vulkan_shaders(
    spec: &CanonicalBundleSpec,
) -> anyhow::Result<Vec<(String, String)>> {
    let programs = select_canonical_decoder_programs(spec);
    let mut shaders = Vec::with_capacity(programs.len());
    for prog in &programs {
        let emitted = lower_vulkan::emit_vulkan(prog)?;
        shaders.push((prog.name.clone(), emitted.source));
    }
    Ok(shaders)
}

/// Emits one Intel Level Zero OpenCL-C 2.0 source bundle covering all selected canonical kernels
/// in `spec`.
///
/// # Errors
/// Returns an error if any selected kernel fails Level Zero OpenCL-C lowering.
pub fn emit_canonical_decoder_level_zero_source(
    spec: &CanonicalBundleSpec,
) -> anyhow::Result<String> {
    let programs = select_canonical_decoder_programs(spec);
    emit_level_zero_bundle(&programs, &TargetSpec::for_arch(TargetArch::LevelZero))
}

/// Mapping from legacy model-prefixed kernel symbols (`mg_*`, `ml5_*`, `qwen4_*`) to their
/// model-agnostic canonical `laminar_*` counterparts in `stdlib/core_ops.lam`.
const CANONICAL_SYMBOL_ALIASES: &[(&str, &str)] = &[
    // Muse Glimmer (48/48 mapped)
    ("mg_embed_nvfp4", "laminar_embed_nvfp4_bf16"),
    ("mg_rmsnorm_bf16", "laminar_rmsnorm_bf16"),
    (
        "mg_post_norm_add_rmsnorm_bf16",
        "laminar_post_norm_add_rmsnorm_bf16",
    ),
    ("mg_swiglu_bf16", "laminar_swiglu_bf16"),
    ("mg_add_inplace_bf16", "laminar_add_inplace_bf16"),
    ("mg_argmax_f32", "laminar_argmax_f32"),
    ("mg_quant_act_nvfp4", "laminar_quant_act_nvfp4"),
    ("mg_quant_act_fp8_e4m3", "laminar_quant_act_fp8_e4m3"),
    ("mg_gemv_nvfp4_bf16", "laminar_gemv_nvfp4_bf16"),
    ("mg_gemv_nvfp4_qkvg_bf16", "laminar_gemv_nvfp4_qkvg_bf16"),
    (
        "mg_gemv_nvfp4_gate_up_swiglu_bf16",
        "laminar_gemv_nvfp4_gate_up_swiglu_bf16",
    ),
    ("mg_gemm_nvfp4_bf16", "laminar_gemm_nvfp4_bf16"),
    ("mg_gemm_nvfp4_qkvg_bf16", "laminar_gemm_nvfp4_qkvg_bf16"),
    (
        "mg_gemm_nvfp4_gate_up_swiglu_bf16",
        "laminar_gemm_nvfp4_gate_up_swiglu_bf16",
    ),
    (
        "mg_gemm_nvfp4_prefill_bf16",
        "laminar_gemm_nvfp4_prefill_bf16",
    ),
    (
        "mg_gemm_nvfp4_prefill_qkvg_bf16",
        "laminar_gemm_nvfp4_prefill_qkvg_bf16",
    ),
    (
        "mg_gemm_nvfp4_prefill_gate_up_swiglu_bf16",
        "laminar_gemm_nvfp4_prefill_gate_up_swiglu_bf16",
    ),
    ("mg_lm_head_nvfp4_f32", "laminar_lm_head_nvfp4_f32"),
    ("mg_gemm_nvfp4_w4a4_bf16", "laminar_gemm_nvfp4_w4a4_bf16"),
    (
        "mg_gemm_nvfp4_w4a4_qkvg_bf16",
        "laminar_gemm_nvfp4_w4a4_qkvg_bf16",
    ),
    (
        "mg_gemm_nvfp4_w4a4_gate_up_swiglu_bf16",
        "laminar_gemm_nvfp4_w4a4_gate_up_swiglu_bf16",
    ),
    (
        "mg_lm_head_nvfp4_w4a4_f32",
        "laminar_lm_head_nvfp4_w4a4_f32",
    ),
    (
        "mg_gemm_nvfp4_w4a4_prefill_bf16",
        "laminar_gemm_nvfp4_w4a4_prefill_bf16",
    ),
    (
        "mg_gemm_nvfp4_w4a4_prefill_qkvg_bf16",
        "laminar_gemm_nvfp4_w4a4_prefill_qkvg_bf16",
    ),
    (
        "mg_gemm_nvfp4_w4a4_prefill_gate_up_swiglu_bf16",
        "laminar_gemm_nvfp4_w4a4_prefill_gate_up_swiglu_bf16",
    ),
    (
        "mg_gemm_nvfp4_w4a8_prefill_bf16",
        "laminar_gemm_nvfp4_w4a8_prefill_bf16",
    ),
    (
        "mg_gemm_nvfp4_w4a8_prefill_qkvg_bf16",
        "laminar_gemm_nvfp4_w4a8_prefill_qkvg_bf16",
    ),
    (
        "mg_gemm_nvfp4_w4a8_prefill_gate_up_swiglu_bf16",
        "laminar_gemm_nvfp4_w4a8_prefill_gate_up_swiglu_bf16",
    ),
    ("mg_gemm_bf16", "laminar_gemm_bf16"),
    ("mg_gemm_bf16_small_n", "laminar_gemm_bf16_small_n"),
    (
        "mg_qk_norm_rope_kv_append_bf16",
        "laminar_qk_norm_rope_kv_append_bf16",
    ),
    (
        "mg_qk_norm_rope_kv_append_bf16_batched",
        "laminar_qk_norm_rope_kv_append_bf16_batched",
    ),
    (
        "mg_qk_norm_kv_append_nvfp4",
        "laminar_qk_norm_kv_append_nvfp4",
    ),
    (
        "mg_qk_norm_kv_append_nvfp4_batched",
        "laminar_qk_norm_kv_append_nvfp4_batched",
    ),
    ("mg_gqa_attn_bf16", "laminar_gqa_attn_bf16"),
    ("mg_gqa_attn_bf16_batched", "laminar_gqa_attn_bf16_batched"),
    ("mg_gqa_attn_bf16_splitk", "laminar_gqa_attn_bf16_splitk"),
    (
        "mg_gqa_attn_bf16_batched_splitk",
        "laminar_gqa_attn_bf16_batched_splitk",
    ),
    ("mg_gqa_attn_nvfp4_splitk", "laminar_gqa_attn_nvfp4_splitk"),
    (
        "mg_gqa_attn_nvfp4_splitk_batched",
        "laminar_gqa_attn_nvfp4_splitk_batched",
    ),
    (
        "mg_gqa_attn_splitk_reduce",
        "laminar_gqa_attn_splitk_reduce",
    ),
    (
        "mg_dflash_qk_norm_rope_kv_append",
        "laminar_dflash_qk_norm_rope_kv_append",
    ),
    ("mg_dflash_conv_apply", "laminar_dflash_conv_apply"),
    ("mg_dflash_attn_bf16", "laminar_dflash_attn_bf16"),
    ("mg_dflash_topk_vocab", "laminar_dflash_topk_vocab"),
    ("mg_dflash_selector_score", "laminar_dflash_selector_score"),
    ("mg_dflash_pack_taps", "laminar_dflash_pack_taps"),
    (
        "mg_sample_topkp_dflash_f32",
        "laminar_sample_topkp_dflash_f32",
    ),
    // Mistral 5 MoE & norms
    (
        "ml5_moe_sigmoid_bias_topk",
        "laminar_moe_router_sigmoid_bias_topk",
    ),
    ("ml5_moe_mxfp4_w1_act", "laminar_moe_mxfp4_w1_act"),
    ("ml5_moe_mxfp4_w2_combine", "laminar_moe_mxfp4_w2_combine"),
    ("ml5_moe_nvfp4_w1_act", "laminar_moe_nvfp4_w1_act"),
    ("ml5_moe_nvfp4_w2_combine", "laminar_moe_nvfp4_w2_combine"),
    // Qwen 4 MoE router
    ("qwen4_moe_router", "laminar_moe_router_softmax_topk"),
];

/// Returns the static alias table mapping legacy `mg_*` / `ml5_*` / `qwen4_*` names to
/// canonical `laminar_*` kernel symbols.
#[must_use]
pub const fn canonical_symbol_aliases() -> &'static [(&'static str, &'static str)] {
    CANONICAL_SYMBOL_ALIASES
}

/// Resolves a legacy symbol alias to its canonical `laminar_*` symbol name, if any.
#[must_use]
pub fn resolve_canonical_alias(legacy_name: &str) -> Option<&'static str> {
    CANONICAL_SYMBOL_ALIASES
        .iter()
        .find_map(|&(legacy, canonical)| (legacy == legacy_name).then_some(canonical))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dsl::{KernelBody, MUSE_GLIMMER_KERNEL_NAMES, muse_glimmer_suite_programs};

    #[test]
    fn canonical_core_suite_is_100_percent_declarative_and_emits_cuda_metal() {
        let progs = canonical_core_programs();
        assert_eq!(progs.len(), CANONICAL_CORE_KERNEL_NAMES.len());
        for p in &progs {
            assert!(
                !matches!(p.body, KernelBody::Custom(_)),
                "canonical kernel `{}` must be 100% declarative (not Custom)",
                p.name
            );
        }

        let spec = CanonicalBundleSpec::full();
        let cuda_sm120 = emit_canonical_decoder_cuda_source(&spec, TargetArch::CudaSm120a)
            .expect("emit full canonical CUDA sm_120a bundle");
        let cuda_sm89 = emit_canonical_decoder_cuda_source(&spec, TargetArch::CudaSm89)
            .expect("emit full canonical CUDA sm_89 bundle");
        let metal_src =
            emit_canonical_decoder_metal_source(&spec).expect("emit full canonical Metal bundle");

        for &name in CANONICAL_CORE_KERNEL_NAMES {
            assert!(
                cuda_sm120.contains(&format!("void {name}(")),
                "canonical CUDA sm_120a bundle missing `void {name}(`"
            );
            assert!(
                cuda_sm89.contains(&format!("void {name}(")),
                "canonical CUDA sm_89 bundle missing `void {name}(`"
            );
            assert!(
                metal_src.contains(&format!("kernel void {name}(")),
                "canonical Metal bundle missing `kernel void {name}(`"
            );
        }

        if let Ok(dir) = std::env::var("LAMINAR_DUMP_CUDA_DIR") {
            let out_dir = std::path::Path::new(&dir);
            std::fs::create_dir_all(out_dir).expect("create LAMINAR_DUMP_CUDA_DIR");
            let mg = crate::dsl::muse_glimmer_suite_programs();
            let ml5 = crate::dsl::mistral5_suite_programs();
            let mg_sm120 = emit_cuda_bundle(&mg, TargetArch::CudaSm120a).expect("mg sm120a");
            let mg_sm89 = emit_cuda_bundle(&mg, TargetArch::CudaSm89).expect("mg sm89");
            let ml5_sm120 = emit_cuda_bundle(&ml5, TargetArch::CudaSm120a).expect("ml5 sm120a");
            let ml5_sm89 = emit_cuda_bundle(&ml5, TargetArch::CudaSm89).expect("ml5 sm89");
            std::fs::write(out_dir.join("muse_glimmer_sm120a.cu"), mg_sm120).expect("write");
            std::fs::write(out_dir.join("muse_glimmer_sm89.cu"), mg_sm89).expect("write");
            std::fs::write(out_dir.join("mistral5_sm120a.cu"), ml5_sm120).expect("write");
            std::fs::write(out_dir.join("mistral5_sm89.cu"), ml5_sm89).expect("write");
            std::fs::write(out_dir.join("canonical_sm120a.cu"), cuda_sm120).expect("write");
            std::fs::write(out_dir.join("canonical_sm89.cu"), cuda_sm89).expect("write");
        }
    }

    #[test]
    fn canonical_bundle_spec_selects_minimal_subsets() {
        let bf16 = CanonicalBundleSpec::dense_bf16_decoder();
        let bf16_names = bf16.selected_kernel_names();
        assert!(bf16_names.contains(&"laminar_rmsnorm_bf16"));
        assert!(bf16_names.contains(&"laminar_gemm_bf16"));
        assert!(bf16_names.contains(&"laminar_gqa_attn_bf16"));
        assert!(!bf16_names.contains(&"laminar_gemv_nvfp4_bf16"));
        assert!(!bf16_names.contains(&"laminar_dflash_conv_apply"));
        assert!(!bf16_names.contains(&"laminar_moe_router_sigmoid_bias_topk"));

        let moe = CanonicalBundleSpec::moe_nvfp4_decoder();
        let moe_names = moe.selected_kernel_names();
        assert!(moe_names.contains(&"laminar_moe_router_softmax_topk"));
        assert!(moe_names.contains(&"laminar_moe_nvfp4_gate_up_swiglu"));
        assert!(moe_names.contains(&"laminar_moe_nvfp4_w2_combine"));
        assert!(!moe_names.contains(&"laminar_dflash_pack_taps"));
    }

    #[test]
    fn canonical_aliases_cover_all_48_muse_glimmer_kernels() {
        let opset = CanonicalOpSet::load();
        for &mg_name in MUSE_GLIMMER_KERNEL_NAMES {
            let resolved = opset
                .resolve(mg_name)
                .unwrap_or_else(|| panic!("legacy alias `{mg_name}` failed to resolve"));
            assert!(resolved.name.starts_with("laminar_"));
        }
        // Confirm Muse Glimmer suite itself is now 48/48 declarative!
        let mg_progs = muse_glimmer_suite_programs();
        assert_eq!(mg_progs.len(), 48);
        for p in &mg_progs {
            assert!(
                !matches!(p.body, KernelBody::Custom(_)),
                "Muse Glimmer kernel `{}` must be declarative (not Custom)",
                p.name
            );
        }
    }

    #[test]
    fn canonical_core_suite_emits_all_57_for_cpu_vulkan_and_level_zero() {
        let spec = CanonicalBundleSpec::full();

        // 1. CPU SIMD (NEON & AVX-512)
        let cpu_neon = emit_canonical_decoder_cpu_source_for_arch(&spec, TargetArch::CpuNeon)
            .expect("emit full canonical CPU NEON bundle");
        let cpu_avx512 = emit_canonical_decoder_cpu_source_for_arch(&spec, TargetArch::CpuAvx512)
            .expect("emit full canonical CPU AVX-512 bundle");
        let cpu_host =
            emit_canonical_decoder_cpu_source(&spec).expect("emit full canonical CPU host bundle");
        assert_ne!(cpu_host, "");
        for &name in CANONICAL_CORE_KERNEL_NAMES {
            assert!(
                cpu_neon.contains(&format!("void {name}(")),
                "canonical CPU NEON bundle missing `void {name}(`"
            );
            assert!(
                cpu_avx512.contains(&format!("void {name}(")),
                "canonical CPU AVX-512 bundle missing `void {name}(`"
            );
            assert!(
                cpu_neon.contains(&format!("void {name}_thunk(")),
                "canonical CPU bundle missing thunk `{name}_thunk`"
            );
        }

        // 2. Vulkan GLSL 4.60 / SPIR-V 1.3
        let vk_shaders = emit_canonical_decoder_vulkan_shaders(&spec)
            .expect("emit full canonical Vulkan shaders");
        assert_eq!(vk_shaders.len(), CANONICAL_CORE_KERNEL_NAMES.len());
        for ((kname, glsl), &expected_name) in
            vk_shaders.iter().zip(CANONICAL_CORE_KERNEL_NAMES.iter())
        {
            assert_eq!(kname, expected_name);
            assert!(
                glsl.contains("#version 460") && glsl.contains("void main()"),
                "canonical Vulkan shader `{kname}` missing GLSL 4.60 header or main()"
            );
        }

        // 3. Intel Level Zero OpenCL-C 2.0 (all 57 canonical kernels with 0 errors)
        let l0_src = emit_canonical_decoder_level_zero_source(&spec)
            .expect("emit full canonical Level Zero OpenCL-C bundle");
        for &name in CANONICAL_CORE_KERNEL_NAMES {
            assert!(
                l0_src.contains(&format!("kernel void {name}(")),
                "canonical Level Zero OpenCL-C bundle missing `kernel void {name}(`"
            );
        }
        // Also verify per-kernel TargetArch::LevelZero emission across all 57 kernels.
        for prog in canonical_core_programs() {
            let emitted = prog
                .adapted_for(TargetArch::LevelZero)
                .emit(TargetArch::LevelZero)
                .unwrap_or_else(|e| panic!("LevelZero emit `{}` failed: {e:#}", prog.name));
            assert_eq!(emitted.file_ext, "cl");
            assert!(
                emitted
                    .source
                    .contains(&format!("kernel void {}(", prog.name))
            );
        }
    }
}
