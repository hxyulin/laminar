//! Canonical Cross-Model Kernel Library (`stdlib/core/mod.lam`).
//!
//! Provides a model-agnostic registry ([`CanonicalOpSet`] / [`DecoderKernelRequirements`] /
//! [`CanonicalBundleSpec`]) and bundle emitters ([`emit_canonical_decoder_cuda_source`],
//! [`emit_canonical_decoder_metal_source`]) so Siphon's `GenericDecoderEngine` can compile
//! one minimal, exact CUDA or Metal kernel bundle for ANY transformer / MoE / speculative
//! decoder architecture (Llama 3/4, Qwen 3, Gemma 3/4, Muse Glimmer, Mistral, etc.) by passing
//! feature flags — without writing model-prefixed `.lam` files.

use std::collections::BTreeSet;

use serde::{Deserialize, Serialize};

pub use crate::dsl::abi::canonical_written_buf_mask;

use crate::{
    dsl::{
        KernelProgram, TargetArch, embedded_program, emit_cuda_bundle, emit_level_zero_bundle,
        emit_metal_bundle, emit_rocm_bundle, emit_vulkan, metal4_abi::Metal4FastPathFlags,
    },
    target::TargetSpec,
};

/// Matches `kernel_name` against a comma-separated list of substring or `*`-wildcard patterns
/// (ASCII case-insensitive).
///
/// - If a pattern contains `*`, matches the entire `kernel_name` against the `*` glob.
/// - Otherwise, matches if `kernel_name` contains the pattern as a substring (which also matches
///   exact kernel names).
/// - Multiple patterns may be separated by `,` (OR semantics); empty patterns are ignored.
#[must_use]
pub fn kernel_pattern_matches(kernel_name: &str, pattern_list: &str) -> bool {
    let name_lc = kernel_name.to_ascii_lowercase();
    let mut any_nonempty = false;
    for raw_pat in pattern_list.split(',') {
        let pat = raw_pat.trim().to_ascii_lowercase();
        if pat.is_empty() {
            continue;
        }
        any_nonempty = true;
        if pat.contains('*') {
            if wildcard_match(&name_lc, &pat) {
                return true;
            }
        } else if name_lc.contains(&pat) {
            return true;
        }
    }
    !any_nonempty
}

fn wildcard_match(text: &str, pattern: &str) -> bool {
    let t = text.as_bytes();
    let p = pattern.as_bytes();
    let (mut ti, mut pi) = (0usize, 0usize);
    let mut star_pattern_idx: Option<usize> = None;
    let mut star_text_idx = 0usize;
    while ti < t.len() {
        if pi < p.len() && p[pi] == t[ti] {
            ti += 1;
            pi += 1;
        } else if pi < p.len() && p[pi] == b'*' {
            star_pattern_idx = Some(pi);
            pi += 1;
            star_text_idx = ti;
        } else if let Some(sp) = star_pattern_idx {
            pi = sp + 1;
            star_text_idx += 1;
            ti = star_text_idx;
        } else {
            return false;
        }
    }
    while pi < p.len() && p[pi] == b'*' {
        pi += 1;
    }
    pi == p.len()
}

/// Canonical names of the generic frontier operators added across `stdlib/core/*.lam`.
pub const CANONICAL_FRONTIER_KERNEL_NAMES: &[&str] = &[
    "laminar_layernorm_bf16",
    "laminar_row_mean_center_bf16",
    "laminar_add_bias_bf16",
    "laminar_v_residual_lerp_bf16",
    "laminar_scale_add_bf16",
    "laminar_gated_ple_mix_bf16",
    "laminar_ssmax_q_scale_bf16",
    "laminar_qk_norm_rope_kv_append_bf16_batched_indexed",
    "laminar_gqa_attn_bf16_batched_indexed",
    "laminar_gqa_attn_bf16_group64_batched",
    "laminar_attn_res_pack_bf16",
    "laminar_moe_gather_bf16",
    "laminar_moe_scatter_combine_bf16",
    "laminar_bf16_logits_scale_f32",
    "laminar_argmax_bf16",
    "laminar_conv1d_silu_batched_bf16",
    "laminar_clipped_swiglu_bf16",
    "laminar_situ_bf16",
    "laminar_gelu_bf16",
    "laminar_geglu_bf16",
    "laminar_moe_router_group_topk",
    "laminar_attn_res_mix_bf16",
    "laminar_mhc_mix_bf16",
    "laminar_mhc_sinkhorn_f32",
    "laminar_mhc_pre_bf16",
    "laminar_mhc_pre_rmsnorm_bf16",
    "laminar_mhc_post_bf16",
    "laminar_gated_stream_inject_bf16",
    "laminar_conv1d_short_bf16",
    "laminar_delta_rule_step_bf16",
    "laminar_gqa_attn_sink_bf16",
    "laminar_rope_interleaved_partial_bf16",
    "laminar_rope_kv_append_bf16",
    "laminar_sparse_kv_attn_sink_bf16",
    "laminar_sparse_kv_attn_sink_nvfp4",
    "laminar_indexer_score_bf16",
    "laminar_gemm_fp8_b32_ue8m0_bf16",
    "laminar_gemv_int8_rowwise_f32",
    "laminar_topk_f32_i32",
    "laminar_quant_pack_nvfp4_b16_bf16",
    "laminar_quant_nvfp4_to_absvq4d256",
    "laminar_quant_nvfp4_to_absvq4096",
    "laminar_quant_nvfp4_to_absvq8d256",
    "laminar_quant_nvfp4_to_absvq8d16",
    "laminar_ldlq_dequant_fwht256_nvfp4",
    "laminar_ldlq_chunk_absvq4d256",
    "laminar_ldlq_chunk_absvq4096",
    "laminar_ldlq_chunk_absvq8d256",
    "laminar_ldlq_chunk_absvq8d16",
    "laminar_ldlq_chunk_qtip_v2_k3",
    "laminar_ldlq_chunk_qtip_v2_k4",
    "laminar_ldlq_chunk_qtip_v2_k5",
    "laminar_ldlq_chunk_qtip_v2_k6",
    "laminar_ldlq_chunk_qtip_v2_k7",
    "laminar_ldlq_chunk_t16_k2",
    "laminar_ldlq_chunk_t16_k3",
    "laminar_ldlq_chunk_t16_k4",
    "laminar_ldlq_chunk_t16_k5",
    "laminar_ldlq_chunk_t16_k6",
    "laminar_ldlq_chunk_t16_k7",
    "laminar_ldlq_chunk_t16_k8",
    "laminar_ldlq_chunk_t16_s12_k2",
    "laminar_ldlq_chunk_t16_s12_k3",
    "laminar_ldlq_chunk_t16_s12_k4",
    "laminar_ldlq_batched_chol256_f32",
    "laminar_ldlq_t16_gain_stats",
    "laminar_ldlq_cross_chunk_gemm_f32",
    "laminar_moe_absvq8d256_gate_up_swiglu",
    "laminar_moe_absvq8d256_w2_combine",
    "laminar_moe_absvq8d256_gate_up_swiglu_csr",
    "laminar_moe_absvq8d256_w2_combine_csr",
    "laminar_moe_absvq8d16_gate_up_swiglu",
    "laminar_moe_absvq8d16_w2_combine",
    "laminar_moe_absvq8d16_gate_up_swiglu_csr",
    "laminar_moe_absvq8d16_w2_combine_csr",
    "laminar_moe_qtip_v2_k3_gate_up_swiglu_csr",
    "laminar_moe_qtip_v2_k3_w2_combine_csr",
    "laminar_moe_qtip_v2_k4_gate_up_swiglu_csr",
    "laminar_moe_qtip_v2_k4_w2_combine_csr",
    "laminar_moe_qtip_v2_k5_gate_up_swiglu_csr",
    "laminar_moe_qtip_v2_k5_w2_combine_csr",
    "laminar_moe_qtip_v2_k6_gate_up_swiglu_csr",
    "laminar_moe_qtip_v2_k6_w2_combine_csr",
    "laminar_moe_qtip_v2_k7_gate_up_swiglu_csr",
    "laminar_moe_qtip_v2_k7_w2_combine_csr",
    "laminar_moe_t16_k2_gate_up_swiglu_csr",
    "laminar_moe_t16_k2_w2_combine_csr",
    "laminar_moe_t16_k3_gate_up_swiglu_csr",
    "laminar_moe_t16_k3_w2_combine_csr",
    "laminar_moe_t16_k4_gate_up_swiglu_csr",
    "laminar_moe_t16_k4_w2_combine_csr",
    "laminar_moe_t16_k5_gate_up_swiglu_csr",
    "laminar_moe_t16_k5_w2_combine_csr",
    "laminar_moe_t16_k6_gate_up_swiglu_csr",
    "laminar_moe_t16_k6_w2_combine_csr",
    "laminar_moe_t16_k7_gate_up_swiglu_csr",
    "laminar_moe_t16_k7_w2_combine_csr",
    "laminar_moe_t16_k8_gate_up_swiglu_csr",
    "laminar_moe_t16_k8_w2_combine_csr",
    // Hy4.1-flash-INT4 & DFly2.1 canonical primitives
    "laminar_ihc_pre_mix_bf16",
    "laminar_ihc_post_inject_bf16",
    "laminar_ihc_post_inject_pre_mix_bf16",
    "laminar_compressed_indexer_key_pool_f32",
    "laminar_compressed_indexer_group_score_f32",
    "laminar_attn_sigmoid_gate_bf16",
    "laminar_gemm_fp8_b128_bf16",
    "laminar_gemm_int4_g128_bf16",
    "laminar_bmm_strided_bf16",
    "laminar_moe_int4_g128_gate_up_swiglu_bf16",
    "laminar_moe_int4_g128_down_combine_bf16",
    "laminar_moe_csr_group_u32",
    "laminar_moe_int4_g128_gate_up_swiglu_csr_bf16",
    "laminar_moe_int4_g128_down_csr_bf16",
    "laminar_moe_weighted_combine_bf16",
    "laminar_dfly_mtp_fusion_bf16",
    "laminar_dfly_slot_scale_residual_bf16",
    "laminar_mla_sparse_kv_share_attn_sink_bf16",
    "laminar_mla_kv_rope_prep_bf16",
    "laminar_mla_swa_topk_i32",
    "laminar_indexer_tok_k_append_f32",
    "laminar_compressed_indexer_key_pool_rope_f32",
    "laminar_compressed_indexer_q_rope_f32",
    "laminar_compressed_indexer_select_topk_i32",
    "laminar_compressed_indexer_expand_groups_i32",
    "laminar_engram_gated_residual_bf16",
    "laminar_dfly_mtp_slot_add_bf16",
    "laminar_dfly_build_draft_idx_i32",
    "laminar_dfly_lc_add_argmax_conf_bf16",
    "laminar_dfly_lc_embed_norm_concat_bf16",
];

/// Canonical names of the 5 generic 2D/4D spatial ML operators in `stdlib/core/spatial.lam`.
///
/// Available on all backends (CUDA, Metal, Vulkan, Keel, Level Zero, pure-Rust CPU + FP64 oracle)
/// via core `BlockIr` without requiring the legacy `vision` feature.
pub const CANONICAL_SPATIAL_KERNEL_NAMES: &[&str] = &[
    "laminar_conv2d_nchw_f32",
    "laminar_dwconv2d_nchw_f32",
    "laminar_maxpool2d_nchw_f32",
    "laminar_bilinear_resize_add_nchw_f32",
    "laminar_softmax2d_spatial_f32",
];

/// Canonical names of all 120 model-agnostic declarative kernels in `stdlib/core/mod.lam`.
pub const CANONICAL_CORE_KERNEL_NAMES: &[&str] = &[
    // Elementwise, norms, residuals, and utilities (27)
    "laminar_rmsnorm_bf16",
    "laminar_add_rmsnorm_bf16",
    "laminar_post_norm_add_rmsnorm_bf16",
    "laminar_layernorm_bf16",
    "laminar_row_mean_center_bf16",
    "laminar_swiglu_bf16",
    "laminar_relu2_bf16",
    "laminar_clipped_swiglu_bf16",
    "laminar_situ_bf16",
    "laminar_gelu_bf16",
    "laminar_geglu_bf16",
    "laminar_add_inplace_bf16",
    "laminar_v_residual_lerp_bf16",
    "laminar_scale_add_bf16",
    "laminar_gated_ple_mix_bf16",
    "laminar_ssmax_q_scale_bf16",
    "laminar_qk_norm_rope_kv_append_bf16_batched_indexed",
    "laminar_gqa_attn_bf16_batched_indexed",
    "laminar_gqa_attn_bf16_group64_batched",
    "laminar_attn_res_pack_bf16",
    "laminar_moe_gather_bf16",
    "laminar_moe_scatter_combine_bf16",
    "laminar_bf16_logits_scale_f32",
    "laminar_argmax_bf16",
    "laminar_conv1d_silu_batched_bf16",
    "laminar_add_bias_bf16",
    "laminar_attn_res_mix_bf16",
    "laminar_mhc_mix_bf16",
    "laminar_mhc_sinkhorn_f32",
    "laminar_mhc_pre_bf16",
    "laminar_mhc_pre_rmsnorm_bf16",
    "laminar_mhc_post_bf16",
    "laminar_gated_stream_inject_bf16",
    "laminar_ihc_pre_mix_bf16",
    "laminar_ihc_post_inject_bf16",
    "laminar_ihc_post_inject_pre_mix_bf16",
    "laminar_embed_nvfp4_bf16",
    "laminar_argmax_f32",
    "laminar_topk_f32_i32",
    "laminar_quant_act_nvfp4",
    "laminar_quant_act_fp8_e4m3",
    "laminar_quant_pack_nvfp4_b16_bf16",
    "laminar_quant_nvfp4_to_absvq4d256",
    "laminar_quant_nvfp4_to_absvq4096",
    "laminar_quant_nvfp4_to_absvq8d256",
    "laminar_quant_nvfp4_to_absvq8d16",
    "laminar_ldlq_dequant_fwht256_nvfp4",
    "laminar_ldlq_chunk_absvq4d256",
    "laminar_ldlq_chunk_absvq4096",
    "laminar_ldlq_chunk_absvq8d256",
    "laminar_ldlq_chunk_absvq8d16",
    "laminar_ldlq_chunk_qtip_v2_k3",
    "laminar_ldlq_chunk_qtip_v2_k4",
    "laminar_ldlq_chunk_qtip_v2_k5",
    "laminar_ldlq_chunk_qtip_v2_k6",
    "laminar_ldlq_chunk_qtip_v2_k7",
    "laminar_ldlq_chunk_t16_k2",
    "laminar_ldlq_chunk_t16_k3",
    "laminar_ldlq_chunk_t16_k4",
    "laminar_ldlq_chunk_t16_k5",
    "laminar_ldlq_chunk_t16_k6",
    "laminar_ldlq_chunk_t16_k7",
    "laminar_ldlq_chunk_t16_k8",
    "laminar_ldlq_chunk_t16_s12_k2",
    "laminar_ldlq_chunk_t16_s12_k3",
    "laminar_ldlq_chunk_t16_s12_k4",
    "laminar_ldlq_batched_chol256_f32",
    "laminar_ldlq_t16_gain_stats",
    "laminar_ldlq_cross_chunk_gemm_f32",
    "laminar_fwht256_bf16_to_f32",
    "laminar_fwht256_bf16",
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
    // Dense BF16, FP8 Block-32 UE8M0, & INT8 Rowwise GEMM/GEMV (4)
    "laminar_gemm_bf16",
    "laminar_gemv_bf16",
    "laminar_lm_head_bf16_f32",
    "laminar_gemv_bf16_dual_act",
    "laminar_gemv_bf16_qkv",
    "laminar_gemm_bf16_small_n",
    "laminar_gemm_fp8_b32_ue8m0_bf16",
    "laminar_gemm_fp8_b128_bf16",
    "laminar_gemm_int4_g128_bf16",
    "laminar_bmm_strided_bf16",
    "laminar_gemv_int8_rowwise_f32",
    // Attention & RoPE (19)
    "laminar_rope_kv_append_bf16",
    "laminar_rope_kv_append_bf16_batched",
    "laminar_rope_partial_kv_append_bf16",
    "laminar_rope_partial_kv_append_bf16_batched",
    "laminar_weighted_qk_norm_rope_kv_append_bf16_batched",
    "laminar_qk_norm_rope_kv_append_bf16",
    "laminar_qk_norm_rope_kv_append_bf16_batched",
    "laminar_qk_norm_kv_append_nvfp4",
    "laminar_qk_norm_kv_append_nvfp4_batched",
    "laminar_rope_interleaved_partial_bf16",
    "laminar_gqa_attn_bf16",
    "laminar_gqa_attn_bf16_batched",
    "laminar_gqa_attn_bf16_splitk",
    "laminar_gqa_attn_bf16_batched_splitk",
    "laminar_gqa_attn_nvfp4_splitk",
    "laminar_gqa_attn_nvfp4_splitk_batched",
    "laminar_gqa_attn_splitk_reduce",
    "laminar_gqa_attn_sink_bf16",
    "laminar_sparse_kv_attn_sink_bf16",
    "laminar_sparse_kv_attn_sink_nvfp4",
    "laminar_indexer_score_bf16",
    "laminar_compressed_indexer_key_pool_f32",
    "laminar_compressed_indexer_group_score_f32",
    "laminar_attn_sigmoid_gate_bf16",
    // MoE (37)
    "laminar_moe_router_gemm_bf16_f32",
    "laminar_moe_router_sigmoid_bias_topk",
    "laminar_moe_router_softmax_topk",
    "laminar_moe_router_group_topk",
    "laminar_moe_csr_group_u32",
    "laminar_moe_mxfp4_w1_act",
    "laminar_moe_mxfp4_gate_up_swiglu",
    "laminar_moe_mxfp4_w2_combine",
    "laminar_moe_mxfp4_gate_up_swiglu_csr",
    "laminar_moe_mxfp4_w2_combine_csr",
    "laminar_moe_nvfp4_w1_act",
    "laminar_moe_nvfp4_w2_combine",
    "laminar_moe_nvfp4_gate_up_swiglu",
    "laminar_moe_nvfp4_pe_gate_up_swiglu",
    "laminar_moe_nvfp4_pe_w2_combine",
    "laminar_moe_nvfp4_pe_gate_up_swiglu_csr",
    "laminar_moe_nvfp4_pe_w2_combine_csr",
    "laminar_moe_bf16_gate_up_swiglu",
    "laminar_moe_bf16_down_combine",
    "laminar_moe_bf16_w1_relu2",
    "laminar_moe_nvfp4_w1_relu2",
    "laminar_moe_absvq4d256_gate_up_swiglu",
    "laminar_moe_absvq4d256_w2_combine",
    "laminar_moe_absvq4d256_gate_up_swiglu_csr",
    "laminar_moe_absvq4d256_w2_combine_csr",
    "laminar_moe_absvq4096_gate_up_swiglu",
    "laminar_moe_absvq4096_w2_combine",
    "laminar_moe_absvq4096_gate_up_swiglu_csr",
    "laminar_moe_absvq4096_w2_combine_csr",
    "laminar_moe_absvq8d256_gate_up_swiglu",
    "laminar_moe_absvq8d256_w2_combine",
    "laminar_moe_absvq8d256_gate_up_swiglu_csr",
    "laminar_moe_absvq8d256_w2_combine_csr",
    "laminar_moe_absvq8d16_gate_up_swiglu",
    "laminar_moe_absvq8d16_w2_combine",
    "laminar_moe_absvq8d16_gate_up_swiglu_csr",
    "laminar_moe_absvq8d16_w2_combine_csr",
    "laminar_moe_qtip_v2_k3_gate_up_swiglu_csr",
    "laminar_moe_qtip_v2_k3_w2_combine_csr",
    "laminar_moe_qtip_v2_k4_gate_up_swiglu_csr",
    "laminar_moe_qtip_v2_k4_w2_combine_csr",
    "laminar_moe_qtip_v2_k5_gate_up_swiglu_csr",
    "laminar_moe_qtip_v2_k5_w2_combine_csr",
    "laminar_moe_qtip_v2_k6_gate_up_swiglu_csr",
    "laminar_moe_qtip_v2_k6_w2_combine_csr",
    "laminar_moe_qtip_v2_k7_gate_up_swiglu_csr",
    "laminar_moe_qtip_v2_k7_w2_combine_csr",
    "laminar_moe_t16_k2_gate_up_swiglu_csr",
    "laminar_moe_t16_k2_w2_combine_csr",
    "laminar_moe_t16_k3_gate_up_swiglu_csr",
    "laminar_moe_t16_k3_w2_combine_csr",
    "laminar_moe_t16_k4_gate_up_swiglu_csr",
    "laminar_moe_t16_k4_w2_combine_csr",
    "laminar_moe_t16_k5_gate_up_swiglu_csr",
    "laminar_moe_t16_k5_w2_combine_csr",
    "laminar_moe_t16_k6_gate_up_swiglu_csr",
    "laminar_moe_t16_k6_w2_combine_csr",
    "laminar_moe_t16_k7_gate_up_swiglu_csr",
    "laminar_moe_t16_k7_w2_combine_csr",
    "laminar_moe_t16_k8_gate_up_swiglu_csr",
    "laminar_moe_t16_k8_w2_combine_csr",
    "laminar_moe_int4_g128_gate_up_swiglu_bf16",
    "laminar_moe_int4_g128_down_combine_bf16",
    "laminar_moe_int4_g128_gate_up_swiglu_csr_bf16",
    "laminar_moe_int4_g128_down_csr_bf16",
    "laminar_moe_weighted_combine_bf16",
    // SSM / Linear Attention (5)
    "laminar_mamba2_conv1d_silu",
    "laminar_mamba2_ssd_scan",
    "laminar_mamba_rmsnorm_gated_bf16",
    "laminar_conv1d_short_bf16",
    "laminar_delta_rule_step_bf16",
    // DFlash-2 Speculative Draft & Verify (7)
    "laminar_dflash_qk_norm_rope_kv_append",
    "laminar_dflash_conv_apply",
    "laminar_dflash_attn_bf16",
    "laminar_dflash_topk_vocab",
    "laminar_dflash_selector_score",
    "laminar_dflash_pack_taps",
    "laminar_sample_topkp_dflash_f32",
    // Generic 2D/4D Spatial ML Operators (5 — stdlib/core/spatial.lam, zero `vision` feature required)
    "laminar_conv2d_nchw_f32",
    "laminar_dwconv2d_nchw_f32",
    "laminar_maxpool2d_nchw_f32",
    "laminar_bilinear_resize_add_nchw_f32",
    "laminar_softmax2d_spatial_f32",
    // DFly-2.1 Speculative Drafter & Sparse Shared-KV MLA Primitives (11 — stdlib/core/dfly.lam)
    "laminar_dfly_mtp_fusion_bf16",
    "laminar_dfly_slot_scale_residual_bf16",
    "laminar_mla_sparse_kv_share_attn_sink_bf16",
    "laminar_mla_kv_rope_prep_bf16",
    "laminar_mla_swa_topk_i32",
    "laminar_indexer_tok_k_append_f32",
    "laminar_compressed_indexer_key_pool_rope_f32",
    "laminar_compressed_indexer_q_rope_f32",
    "laminar_compressed_indexer_select_topk_i32",
    "laminar_compressed_indexer_expand_groups_i32",
    "laminar_engram_gated_residual_bf16",
    "laminar_dfly_mtp_slot_add_bf16",
    "laminar_dfly_build_draft_idx_i32",
    "laminar_dfly_lc_add_argmax_conf_bf16",
    "laminar_dfly_lc_embed_norm_concat_bf16",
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
    /// Block-32x32 FP8 E4M3 + UE8M0 W8A16 GEMV/GEMM (`laminar_gemm_fp8_b32_ue8m0_bf16`).
    Fp8B32Ue8m0,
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
    /// Weighted RMSNorm Q/K normalization + RoPE + BF16 KV append (`Qwen 3` / `Gemma 3`).
    GqaWeightedQkNorm,
    /// Plain half-split RoPE without QK-norm + BF16 KV append (`Llama 3` / `Mistral` / `Qwen 2`).
    GqaPlainRope,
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
    /// Sigmoid+bias top-K router + dense BF16 unclamped ReLU² experts (Nemotron-H / Mamba-2 MoE).
    SigmoidBiasBf16Relu2,
    /// Sigmoid+bias top-K router + NVFP4 unclamped ReLU² experts.
    SigmoidBiasNvfp4Relu2,
    /// AbsVQ-4D-256 / AbsVQ-8D-4096 clamped-SwiGLU experts + FWHT-256 + grouped/sigmoid/softmax routers.
    AbsVqSwiGlu,
    /// OCP MXFP4 clamped-SwiGLU experts + grouped/softmax routers (DSpark / DFly-2).
    Mxfp4SwiGlu,
    /// ModelOpt NVFP4 per-expert `w_gs2` clamped-SwiGLU experts + grouped/softmax routers.
    Nvfp4PeSwiGlu,
    /// Include all canonical MoE router + expert kernels.
    All,
}

/// Declarative feature specification selecting a minimal, exact cross-model kernel bundle
/// from `stdlib/core/mod.lam`.
#[expect(
    clippy::struct_excessive_bools,
    reason = "Orthogonal optional feature toggles (dflash, nvfp4_embed, mamba2, frontier_ops) map directly to kernel subsets."
)]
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
    /// Whether to include generic Mamba-2 SSM kernels (`conv1d_silu`, `ssd_scan`, `rmsnorm_gated`).
    #[serde(default)]
    pub include_mamba2: bool,
    /// Whether to include the 10 generic frontier operators (`layernorm`, `add_bias`,
    /// `clipped_swiglu`, `situ`, `moe_router_group_topk`, `attn_res_mix`, `mhc_mix`,
    /// `conv1d_short`, `delta_rule_step`, `gqa_attn_sink`).
    #[serde(default)]
    pub include_frontier_ops: bool,
}

/// Alias emphasizing architecture-level kernel requirements for `GenericDecoderEngine`.
pub type DecoderKernelRequirements = CanonicalBundleSpec;

impl Default for CanonicalBundleSpec {
    fn default() -> Self {
        Self::dense_nvfp4_decoder()
    }
}

impl CanonicalBundleSpec {
    /// Full canonical suite containing all 88 declarative kernels in `stdlib/core/mod.lam`.
    #[must_use]
    pub fn full() -> Self {
        Self {
            weight_precisions: vec![
                CanonicalWeightPrecision::Bf16,
                CanonicalWeightPrecision::Nvfp4W4A16,
                CanonicalWeightPrecision::Nvfp4W4A4,
                CanonicalWeightPrecision::Nvfp4W4A8,
                CanonicalWeightPrecision::Fp8B32Ue8m0,
            ],
            kv_precision: CanonicalKvPrecision::HybridBf16Nvfp4,
            attention_modes: vec![
                CanonicalAttentionKind::GqaSingleSlot,
                CanonicalAttentionKind::GqaBatched,
                CanonicalAttentionKind::GqaSplitK,
                CanonicalAttentionKind::GqaWeightedQkNorm,
                CanonicalAttentionKind::GqaPlainRope,
            ],
            moe: CanonicalMoeKind::All,
            include_dflash: true,
            include_nvfp4_embed: true,
            include_mamba2: true,
            include_frontier_ops: true,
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
            include_mamba2: false,
            include_frontier_ops: false,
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
            include_mamba2: false,
            include_frontier_ops: false,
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
            include_mamba2: false,
            include_frontier_ops: false,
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
        selected.insert("laminar_add_rmsnorm_bf16");
        selected.insert("laminar_post_norm_add_rmsnorm_bf16");
        selected.insert("laminar_swiglu_bf16");
        selected.insert("laminar_relu2_bf16");
        selected.insert("laminar_add_inplace_bf16");
        selected.insert("laminar_argmax_f32");
        if self.include_nvfp4_embed {
            selected.insert("laminar_embed_nvfp4_bf16");
        }

        for &wp in &self.weight_precisions {
            match wp {
                CanonicalWeightPrecision::Bf16 => {
                    selected.insert("laminar_gemm_bf16");
                    selected.insert("laminar_gemv_bf16");
                    selected.insert("laminar_lm_head_bf16_f32");
                    selected.insert("laminar_gemv_bf16_dual_act");
                    selected.insert("laminar_gemv_bf16_qkv");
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
                CanonicalWeightPrecision::Fp8B32Ue8m0 => {
                    selected.insert("laminar_gemm_fp8_b32_ue8m0_bf16");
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
        let want_weighted_qk = self
            .attention_modes
            .contains(&CanonicalAttentionKind::GqaWeightedQkNorm);
        let want_plain_rope = self
            .attention_modes
            .contains(&CanonicalAttentionKind::GqaPlainRope);

        if want_bf16_kv {
            if want_single {
                selected.insert("laminar_qk_norm_rope_kv_append_bf16");
                selected.insert("laminar_gqa_attn_bf16");
            }
            if want_weighted_qk {
                selected.insert("laminar_dflash_qk_norm_rope_kv_append");
                if want_batched {
                    selected.insert("laminar_weighted_qk_norm_rope_kv_append_bf16_batched");
                }
            }
            if want_plain_rope {
                selected.insert("laminar_rope_kv_append_bf16");
                selected.insert("laminar_rope_partial_kv_append_bf16");
                if want_batched {
                    selected.insert("laminar_rope_kv_append_bf16_batched");
                    selected.insert("laminar_rope_partial_kv_append_bf16_batched");
                }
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

        if self.moe != CanonicalMoeKind::None {
            selected.insert("laminar_moe_router_gemm_bf16_f32");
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
            CanonicalMoeKind::SigmoidBiasBf16Relu2 => {
                selected.insert("laminar_moe_router_sigmoid_bias_topk");
                selected.insert("laminar_moe_bf16_w1_relu2");
                selected.insert("laminar_moe_bf16_down_combine");
            }
            CanonicalMoeKind::SigmoidBiasNvfp4Relu2 => {
                selected.insert("laminar_moe_router_sigmoid_bias_topk");
                selected.insert("laminar_moe_nvfp4_w1_relu2");
                selected.insert("laminar_moe_nvfp4_w2_combine");
            }
            CanonicalMoeKind::AbsVqSwiGlu => {
                selected.insert("laminar_moe_router_group_topk");
                selected.insert("laminar_moe_router_sigmoid_bias_topk");
                selected.insert("laminar_moe_router_softmax_topk");
                selected.insert("laminar_moe_csr_group_u32");
                selected.insert("laminar_fwht256_bf16_to_f32");
                selected.insert("laminar_fwht256_bf16");
                selected.insert("laminar_quant_nvfp4_to_absvq4d256");
                selected.insert("laminar_quant_nvfp4_to_absvq4096");
                selected.insert("laminar_quant_nvfp4_to_absvq8d256");
                selected.insert("laminar_quant_nvfp4_to_absvq8d16");
                selected.insert("laminar_moe_absvq4d256_gate_up_swiglu");
                selected.insert("laminar_moe_absvq4d256_w2_combine");
                selected.insert("laminar_moe_absvq4d256_gate_up_swiglu_csr");
                selected.insert("laminar_moe_absvq4d256_w2_combine_csr");
                selected.insert("laminar_moe_absvq4096_gate_up_swiglu");
                selected.insert("laminar_moe_absvq4096_w2_combine");
                selected.insert("laminar_moe_absvq4096_gate_up_swiglu_csr");
                selected.insert("laminar_moe_absvq4096_w2_combine_csr");
                selected.insert("laminar_moe_absvq8d256_gate_up_swiglu");
                selected.insert("laminar_moe_absvq8d256_w2_combine");
                selected.insert("laminar_moe_absvq8d256_gate_up_swiglu_csr");
                selected.insert("laminar_moe_absvq8d256_w2_combine_csr");
                selected.insert("laminar_moe_absvq8d16_gate_up_swiglu");
                selected.insert("laminar_moe_absvq8d16_w2_combine");
                selected.insert("laminar_moe_absvq8d16_gate_up_swiglu_csr");
                selected.insert("laminar_moe_absvq8d16_w2_combine_csr");
                selected.insert("laminar_moe_qtip_v2_k3_gate_up_swiglu_csr");
                selected.insert("laminar_moe_qtip_v2_k3_w2_combine_csr");
                selected.insert("laminar_moe_qtip_v2_k4_gate_up_swiglu_csr");
                selected.insert("laminar_moe_qtip_v2_k4_w2_combine_csr");
                selected.insert("laminar_moe_qtip_v2_k5_gate_up_swiglu_csr");
                selected.insert("laminar_moe_qtip_v2_k5_w2_combine_csr");
                selected.insert("laminar_moe_qtip_v2_k6_gate_up_swiglu_csr");
                selected.insert("laminar_moe_qtip_v2_k6_w2_combine_csr");
                selected.insert("laminar_moe_qtip_v2_k7_gate_up_swiglu_csr");
                selected.insert("laminar_moe_qtip_v2_k7_w2_combine_csr");
                selected.insert("laminar_moe_t16_k2_gate_up_swiglu_csr");
                selected.insert("laminar_moe_t16_k2_w2_combine_csr");
                selected.insert("laminar_moe_t16_k3_gate_up_swiglu_csr");
                selected.insert("laminar_moe_t16_k3_w2_combine_csr");
                selected.insert("laminar_moe_t16_k4_gate_up_swiglu_csr");
                selected.insert("laminar_moe_t16_k4_w2_combine_csr");
                selected.insert("laminar_moe_t16_k5_gate_up_swiglu_csr");
                selected.insert("laminar_moe_t16_k5_w2_combine_csr");
                selected.insert("laminar_moe_t16_k6_gate_up_swiglu_csr");
                selected.insert("laminar_moe_t16_k6_w2_combine_csr");
                selected.insert("laminar_moe_t16_k7_gate_up_swiglu_csr");
                selected.insert("laminar_moe_t16_k7_w2_combine_csr");
                selected.insert("laminar_moe_t16_k8_gate_up_swiglu_csr");
                selected.insert("laminar_moe_t16_k8_w2_combine_csr");
            }
            CanonicalMoeKind::Mxfp4SwiGlu => {
                selected.insert("laminar_moe_router_group_topk");
                selected.insert("laminar_moe_router_softmax_topk");
                selected.insert("laminar_moe_csr_group_u32");
                selected.insert("laminar_moe_mxfp4_gate_up_swiglu");
                selected.insert("laminar_moe_mxfp4_w2_combine");
                selected.insert("laminar_moe_mxfp4_gate_up_swiglu_csr");
                selected.insert("laminar_moe_mxfp4_w2_combine_csr");
            }
            CanonicalMoeKind::Nvfp4PeSwiGlu => {
                selected.insert("laminar_moe_router_group_topk");
                selected.insert("laminar_moe_router_softmax_topk");
                selected.insert("laminar_moe_csr_group_u32");
                selected.insert("laminar_moe_nvfp4_pe_gate_up_swiglu");
                selected.insert("laminar_moe_nvfp4_pe_w2_combine");
                selected.insert("laminar_moe_nvfp4_pe_gate_up_swiglu_csr");
                selected.insert("laminar_moe_nvfp4_pe_w2_combine_csr");
            }
            CanonicalMoeKind::All => {
                selected.insert("laminar_fwht256_bf16_to_f32");
                selected.insert("laminar_fwht256_bf16");
                selected.insert("laminar_quant_nvfp4_to_absvq4d256");
                selected.insert("laminar_quant_nvfp4_to_absvq4096");
                selected.insert("laminar_quant_nvfp4_to_absvq8d256");
                selected.insert("laminar_quant_nvfp4_to_absvq8d16");
                selected.insert("laminar_moe_router_sigmoid_bias_topk");
                selected.insert("laminar_moe_router_softmax_topk");
                selected.insert("laminar_moe_router_group_topk");
                selected.insert("laminar_moe_csr_group_u32");
                selected.insert("laminar_moe_mxfp4_w1_act");
                selected.insert("laminar_moe_mxfp4_gate_up_swiglu");
                selected.insert("laminar_moe_mxfp4_w2_combine");
                selected.insert("laminar_moe_mxfp4_gate_up_swiglu_csr");
                selected.insert("laminar_moe_mxfp4_w2_combine_csr");
                selected.insert("laminar_moe_nvfp4_w1_act");
                selected.insert("laminar_moe_nvfp4_w2_combine");
                selected.insert("laminar_moe_nvfp4_gate_up_swiglu");
                selected.insert("laminar_moe_nvfp4_pe_gate_up_swiglu");
                selected.insert("laminar_moe_nvfp4_pe_w2_combine");
                selected.insert("laminar_moe_nvfp4_pe_gate_up_swiglu_csr");
                selected.insert("laminar_moe_nvfp4_pe_w2_combine_csr");
                selected.insert("laminar_moe_bf16_gate_up_swiglu");
                selected.insert("laminar_moe_bf16_down_combine");
                selected.insert("laminar_moe_bf16_w1_relu2");
                selected.insert("laminar_moe_nvfp4_w1_relu2");
                selected.insert("laminar_moe_absvq4d256_gate_up_swiglu");
                selected.insert("laminar_moe_absvq4d256_w2_combine");
                selected.insert("laminar_moe_absvq4d256_gate_up_swiglu_csr");
                selected.insert("laminar_moe_absvq4d256_w2_combine_csr");
                selected.insert("laminar_moe_absvq4096_gate_up_swiglu");
                selected.insert("laminar_moe_absvq4096_w2_combine");
                selected.insert("laminar_moe_absvq4096_gate_up_swiglu_csr");
                selected.insert("laminar_moe_absvq4096_w2_combine_csr");
                selected.insert("laminar_moe_absvq8d256_gate_up_swiglu");
                selected.insert("laminar_moe_absvq8d256_w2_combine");
                selected.insert("laminar_moe_absvq8d256_gate_up_swiglu_csr");
                selected.insert("laminar_moe_absvq8d256_w2_combine_csr");
                selected.insert("laminar_moe_absvq8d16_gate_up_swiglu");
                selected.insert("laminar_moe_absvq8d16_w2_combine");
                selected.insert("laminar_moe_absvq8d16_gate_up_swiglu_csr");
                selected.insert("laminar_moe_absvq8d16_w2_combine_csr");
                selected.insert("laminar_moe_qtip_v2_k3_gate_up_swiglu_csr");
                selected.insert("laminar_moe_qtip_v2_k3_w2_combine_csr");
                selected.insert("laminar_moe_qtip_v2_k4_gate_up_swiglu_csr");
                selected.insert("laminar_moe_qtip_v2_k4_w2_combine_csr");
                selected.insert("laminar_moe_qtip_v2_k5_gate_up_swiglu_csr");
                selected.insert("laminar_moe_qtip_v2_k5_w2_combine_csr");
                selected.insert("laminar_moe_qtip_v2_k6_gate_up_swiglu_csr");
                selected.insert("laminar_moe_qtip_v2_k6_w2_combine_csr");
                selected.insert("laminar_moe_qtip_v2_k7_gate_up_swiglu_csr");
                selected.insert("laminar_moe_qtip_v2_k7_w2_combine_csr");
                selected.insert("laminar_moe_t16_k2_gate_up_swiglu_csr");
                selected.insert("laminar_moe_t16_k2_w2_combine_csr");
                selected.insert("laminar_moe_t16_k3_gate_up_swiglu_csr");
                selected.insert("laminar_moe_t16_k3_w2_combine_csr");
                selected.insert("laminar_moe_t16_k4_gate_up_swiglu_csr");
                selected.insert("laminar_moe_t16_k4_w2_combine_csr");
                selected.insert("laminar_moe_t16_k5_gate_up_swiglu_csr");
                selected.insert("laminar_moe_t16_k5_w2_combine_csr");
                selected.insert("laminar_moe_t16_k6_gate_up_swiglu_csr");
                selected.insert("laminar_moe_t16_k6_w2_combine_csr");
                selected.insert("laminar_moe_t16_k7_gate_up_swiglu_csr");
                selected.insert("laminar_moe_t16_k7_w2_combine_csr");
                selected.insert("laminar_moe_t16_k8_gate_up_swiglu_csr");
                selected.insert("laminar_moe_t16_k8_w2_combine_csr");
            }
        }

        if self.include_mamba2 {
            selected.insert("laminar_mamba2_conv1d_silu");
            selected.insert("laminar_mamba2_ssd_scan");
            selected.insert("laminar_mamba_rmsnorm_gated_bf16");
        }

        if self.include_frontier_ops {
            for &name in CANONICAL_FRONTIER_KERNEL_NAMES {
                selected.insert(name);
            }
            for &name in CANONICAL_SPATIAL_KERNEL_NAMES {
                selected.insert(name);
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

    /// Resolves which Apple10 Metal 4 (`__METAL_VERSION__ >= 400`, `mpp::tensor_ops::matmul2d`)
    /// fast-path families apply to this bundle specification.
    #[must_use]
    pub fn metal4_fast_path_flags(&self) -> Metal4FastPathFlags {
        let has_fp8 = self
            .weight_precisions
            .contains(&CanonicalWeightPrecision::Fp8B32Ue8m0)
            || self.include_frontier_ops;
        let has_nvfp4 = self
            .weight_precisions
            .contains(&CanonicalWeightPrecision::Nvfp4W4A16)
            || self.include_frontier_ops;
        let has_bf16 = self
            .weight_precisions
            .contains(&CanonicalWeightPrecision::Bf16)
            || self.include_frontier_ops;
        let has_t16 = matches!(
            self.moe,
            CanonicalMoeKind::AbsVqSwiGlu | CanonicalMoeKind::All
        ) || self.include_frontier_ops;
        let has_dense_moe =
            has_bf16 && (self.moe != CanonicalMoeKind::None || self.include_frontier_ops);
        Metal4FastPathFlags {
            fp8_b32: has_fp8,
            fp8_4r_h4: has_fp8,
            nvfp4_fast: has_nvfp4,
            int8_rowwise: self.include_frontier_ops,
            bf16_scale: has_bf16,
            mhc_proj: self.include_frontier_ops,
            t16_prefill: has_t16,
            t16_verify: has_t16,
            macro_fused: self.include_frontier_ops,
            sparse_kv_attn_nvfp4_hd512: self.include_frontier_ops,
            dense_bf16_fast: has_bf16,
            dense_moe_fast: has_dense_moe,
        }
    }

    /// Returns the ordered list of Apple10 Metal 4 (`mpp::tensor_ops::matmul2d`) kernel names
    /// emitted by [`emit_canonical_decoder_metal_source`] for this bundle specification.
    #[must_use]
    pub fn selected_metal4_kernel_names(&self) -> Vec<&'static str> {
        self.metal4_fast_path_flags().selected_metal4_kernel_names()
    }

    /// Returns the ordered list of MSL 3.1+ companion kernel names emitted alongside the Metal 4
    /// fast paths by [`emit_canonical_decoder_metal_source`] for this bundle specification.
    #[must_use]
    pub fn selected_metal4_aux_kernel_names(&self) -> Vec<&'static str> {
        self.metal4_fast_path_flags().selected_aux_kernel_names()
    }
}

/// Registry wrapper around `stdlib/core/mod.lam` supporting symbol lookup and alias resolution.
#[derive(Clone, Debug)]
pub struct CanonicalOpSet {
    programs: Vec<KernelProgram>,
}

impl CanonicalOpSet {
    /// Loads the embedded canonical cross-model kernel library from `stdlib/core/mod.lam`.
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

    /// Resolves a canonical `laminar_*` kernel name directly.
    #[must_use]
    pub fn resolve(&self, name: &str) -> Option<&KernelProgram> {
        self.programs.iter().find(|p| p.name == name)
    }
}

/// Returns all canonical model-agnostic [`KernelProgram`]s from `stdlib/core/mod.lam`.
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

/// Returns the 5 generic 2D/4D spatial ML [`KernelProgram`]s from `stdlib/core/spatial.lam`.
#[must_use]
pub fn canonical_spatial_programs() -> Vec<KernelProgram> {
    CANONICAL_SPATIAL_KERNEL_NAMES
        .iter()
        .map(|&name| {
            embedded_program(name)
                .unwrap_or_else(|| panic!("missing embedded canonical spatial kernel `{name}`"))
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

/// Emits one minimal, self-contained AMD ROCm / HIP C++ source bundle for `spec` targeting `arch`
/// (`TargetArch::RocmGfx1201`).
///
/// # Errors
/// Returns an error if any selected kernel fails validation or ROCm lowering.
pub fn emit_canonical_decoder_rocm_source(
    spec: &CanonicalBundleSpec,
    arch: TargetArch,
) -> anyhow::Result<String> {
    let programs = select_canonical_decoder_programs(spec);
    emit_rocm_bundle(&programs, arch)
}

/// Emits one minimal, self-contained Apple Silicon Metal Shading Language (MSL 3.1/4.0) source
/// bundle for `spec`, including guarded Apple10 Metal 4 (`__METAL_VERSION__ >= 400`,
/// `mpp::tensor_ops::matmul2d`) fast-path kernels matching `spec.metal4_fast_path_flags()`.
///
/// # Errors
/// Returns an error if any selected kernel fails validation or Metal lowering.
pub fn emit_canonical_decoder_metal_source(spec: &CanonicalBundleSpec) -> anyhow::Result<String> {
    let programs = select_canonical_decoder_programs(spec);
    #[cfg(feature = "backend-metal")]
    {
        let mut src = emit_metal_bundle(&programs)?;
        crate::dsl::lower_metal::append_canonical_metal4_fast_paths(
            &mut src,
            spec.metal4_fast_path_flags(),
        );
        Ok(src)
    }
    #[cfg(not(feature = "backend-metal"))]
    {
        emit_metal_bundle(&programs)
    }
}

/// Emits a standalone Apple10 Metal 4 (`__METAL_VERSION__ >= 400`, `mpp::tensor_ops::matmul2d`)
/// fast-path MSL source bundle for the families selected by `spec`.
///
/// # Errors
/// Returns an error if `laminar-core` was built without the `backend-metal` feature.
pub fn emit_canonical_metal4_fast_paths_source(
    spec: &CanonicalBundleSpec,
) -> anyhow::Result<String> {
    #[cfg(feature = "backend-metal")]
    {
        Ok(
            crate::dsl::lower_metal::emit_canonical_metal4_fast_paths_source(
                spec.metal4_fast_path_flags(),
            ),
        )
    }
    #[cfg(not(feature = "backend-metal"))]
    {
        let _ = spec;
        anyhow::bail!("laminar-core was built without the `backend-metal` feature")
    }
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
        let emitted = emit_vulkan(prog)?;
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dsl::KernelBody;

    #[test]
    #[cfg(all(feature = "backend-cuda", feature = "backend-metal"))]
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
            let ml5 = crate::dsl::mistral5_suite_programs();
            let ml5_sm120 = emit_cuda_bundle(&ml5, TargetArch::CudaSm120a).expect("ml5 sm120a");
            let ml5_sm89 = emit_cuda_bundle(&ml5, TargetArch::CudaSm89).expect("ml5 sm89");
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

        let mut plain_rope = CanonicalBundleSpec::dense_bf16_decoder();
        assert!(
            !plain_rope
                .selected_kernel_names()
                .contains(&"laminar_rope_kv_append_bf16")
        );
        plain_rope
            .attention_modes
            .push(CanonicalAttentionKind::GqaPlainRope);
        assert!(
            plain_rope
                .selected_kernel_names()
                .contains(&"laminar_rope_kv_append_bf16")
        );
        plain_rope
            .attention_modes
            .push(CanonicalAttentionKind::GqaBatched);
        assert!(
            plain_rope
                .selected_kernel_names()
                .contains(&"laminar_rope_kv_append_bf16_batched")
        );
        plain_rope
            .attention_modes
            .push(CanonicalAttentionKind::GqaWeightedQkNorm);
        assert!(
            plain_rope
                .selected_kernel_names()
                .contains(&"laminar_weighted_qk_norm_rope_kv_append_bf16_batched")
        );
    }

    #[test]
    #[cfg(feature = "backend-cuda")]
    fn canonical_decoder_and_bundle_emit_for_dgx_spark_sm121a() {
        let spec = CanonicalBundleSpec::full();
        let cuda_sm121 = emit_canonical_decoder_cuda_source(&spec, TargetArch::CudaSm121a)
            .expect("emit full canonical CUDA sm_121a bundle");

        assert!(
            cuda_sm121.contains("#define SIPHON_CUDA_SM 121"),
            "sm_121a bundle must set SIPHON_CUDA_SM 121"
        );
        assert!(
            cuda_sm121.contains("#define SIPHON_CLUSTER16 0"),
            "sm_121a bundle must default SIPHON_CLUSTER16 to 0"
        );
        assert!(
            cuda_sm121.contains("cvt.rn.f16x2.e2m1x2"),
            "sm_121a bundle must use Blackwell native FP4 decode"
        );
        for &name in CANONICAL_CORE_KERNEL_NAMES {
            assert!(
                cuda_sm121.contains(&format!("void {name}(")),
                "canonical CUDA sm_121a bundle missing `void {name}(`"
            );
        }

        let progs = canonical_core_programs();
        let bundle =
            emit_cuda_bundle(&progs, TargetArch::CudaSm121a).expect("emit_cuda_bundle sm_121a");
        assert!(bundle.contains("cvt.rn.f16x2.e2m1x2"));
        assert!(bundle.contains("#define SIPHON_CLUSTER16 0"));
        for &name in CANONICAL_CORE_KERNEL_NAMES {
            assert!(
                bundle.contains(&format!("void {name}(")),
                "emit_cuda_bundle sm_121a missing `void {name}(`"
            );
        }
    }

    #[test]
    fn canonical_opset_resolves_canonical_names_directly_with_zero_legacy_aliases() {
        let opset = CanonicalOpSet::load();
        assert_eq!(opset.programs().len(), CANONICAL_CORE_KERNEL_NAMES.len());
        for &name in CANONICAL_CORE_KERNEL_NAMES {
            let resolved = opset
                .resolve(name)
                .unwrap_or_else(|| panic!("canonical kernel `{name}` failed to resolve"));
            assert_eq!(resolved.name, name);
            assert!(
                !matches!(resolved.body, KernelBody::Custom(_)),
                "canonical kernel `{name}` must be declarative (not Custom)"
            );
        }
        assert!(opset.resolve("mg_rmsnorm_bf16").is_none());
        assert!(opset.resolve("mg_gemv_nvfp4_bf16").is_none());
        assert!(opset.resolve("ml5_moe_sigmoid_bias_topk").is_none());
    }

    #[test]
    #[cfg(all(feature = "backend-vulkan", feature = "backend-level-zero"))]
    fn canonical_core_suite_emits_all_for_vulkan_and_level_zero() {
        let spec = CanonicalBundleSpec::full();

        // 1. Vulkan GLSL 4.60 / SPIR-V 1.3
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

        // 2. Intel Level Zero OpenCL-C 2.0 (all canonical kernels with 0 errors)
        let l0_src = emit_canonical_decoder_level_zero_source(&spec)
            .expect("emit full canonical Level Zero OpenCL-C bundle");
        for &name in CANONICAL_CORE_KERNEL_NAMES {
            assert!(
                l0_src.contains(&format!("kernel void {name}(")),
                "canonical Level Zero OpenCL-C bundle missing `kernel void {name}(`"
            );
        }
        // Also verify per-kernel TargetArch::LevelZero emission across all canonical kernels.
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

    #[test]
    #[cfg(all(feature = "backend-cuda", feature = "backend-metal"))]
    fn qtip_v2_ldlq_and_moe_csr_kernels_parse_format_and_emit_cuda_metal() {
        let opset = CanonicalOpSet::load();
        let ldlq_names = [
            "laminar_ldlq_chunk_qtip_v2_k3",
            "laminar_ldlq_chunk_qtip_v2_k4",
            "laminar_ldlq_chunk_qtip_v2_k5",
            "laminar_ldlq_chunk_qtip_v2_k6",
            "laminar_ldlq_chunk_qtip_v2_k7",
        ];
        let moe_names = [
            "laminar_moe_qtip_v2_k3_gate_up_swiglu_csr",
            "laminar_moe_qtip_v2_k3_w2_combine_csr",
            "laminar_moe_qtip_v2_k4_gate_up_swiglu_csr",
            "laminar_moe_qtip_v2_k4_w2_combine_csr",
            "laminar_moe_qtip_v2_k5_gate_up_swiglu_csr",
            "laminar_moe_qtip_v2_k5_w2_combine_csr",
            "laminar_moe_qtip_v2_k6_gate_up_swiglu_csr",
            "laminar_moe_qtip_v2_k6_w2_combine_csr",
            "laminar_moe_qtip_v2_k7_gate_up_swiglu_csr",
            "laminar_moe_qtip_v2_k7_w2_combine_csr",
        ];
        for name in ldlq_names.into_iter().chain(moe_names) {
            let prog = opset
                .resolve(name)
                .unwrap_or_else(|| panic!("QTIP V=2 kernel `{name}` missing from CanonicalOpSet"));
            let printed = crate::lang::printer::format_program(prog);
            let reparsed = crate::lang::parse_lam_module(&printed)
                .unwrap_or_else(|e| panic!("reparse `{name}` failed: {e}"));
            assert_eq!(reparsed.kernels.len(), 1);
            assert_eq!(reparsed.kernels[0].name, name);

            for arch in [TargetArch::CudaSm120a, TargetArch::CudaSm89] {
                let emitted = prog
                    .adapted_for(arch)
                    .emit(arch)
                    .unwrap_or_else(|e| panic!("CUDA {arch:?} emit `{name}` failed: {e:#}"));
                assert!(emitted.source.contains("namespace siphon_qtip_cuda"));
                assert!(emitted.source.contains(&format!("void {name}(")));
            }
            let metal = prog
                .adapted_for(TargetArch::Metal)
                .emit(TargetArch::Metal)
                .unwrap_or_else(|e| panic!("Metal emit `{name}` failed: {e:#}"));
            assert!(metal.source.contains(&format!("kernel void {name}(")));
            if moe_names.contains(&name) {
                assert!(metal.source.contains("namespace laminar_qtip_metal"));
            }
        }
        // Non-QTIP CUDA/Metal TUs must not bloat with QTIP helper LUTs.
        let rms = opset.resolve("laminar_rmsnorm_bf16").expect("rmsnorm");
        let rms_cu = rms.emit(TargetArch::CudaSm120a).expect("rmsnorm cuda");
        assert!(!rms_cu.source.contains("siphon_qtip_cuda"));
        let rms_mtl = rms.emit(TargetArch::Metal).expect("rmsnorm metal");
        assert!(!rms_mtl.source.contains("laminar_qtip_metal"));
    }

    #[test]
    #[cfg(all(feature = "backend-cuda", feature = "backend-metal"))]
    fn t16_ldlq_and_moe_csr_kernels_parse_format_and_emit_cuda_metal() {
        let opset = CanonicalOpSet::load();
        let ldlq_names = [
            "laminar_ldlq_chunk_t16_k2",
            "laminar_ldlq_chunk_t16_k3",
            "laminar_ldlq_chunk_t16_k4",
            "laminar_ldlq_chunk_t16_k5",
            "laminar_ldlq_chunk_t16_k6",
            "laminar_ldlq_chunk_t16_k7",
            "laminar_ldlq_chunk_t16_k8",
            "laminar_ldlq_chunk_t16_s12_k2",
            "laminar_ldlq_chunk_t16_s12_k3",
            "laminar_ldlq_chunk_t16_s12_k4",
            "laminar_ldlq_t16_gain_stats",
        ];
        let aux_names = ["laminar_ldlq_batched_chol256_f32"];
        let moe_names = [
            "laminar_moe_t16_k2_gate_up_swiglu_csr",
            "laminar_moe_t16_k2_w2_combine_csr",
            "laminar_moe_t16_k3_gate_up_swiglu_csr",
            "laminar_moe_t16_k3_w2_combine_csr",
            "laminar_moe_t16_k4_gate_up_swiglu_csr",
            "laminar_moe_t16_k4_w2_combine_csr",
            "laminar_moe_t16_k5_gate_up_swiglu_csr",
            "laminar_moe_t16_k5_w2_combine_csr",
            "laminar_moe_t16_k6_gate_up_swiglu_csr",
            "laminar_moe_t16_k6_w2_combine_csr",
            "laminar_moe_t16_k7_gate_up_swiglu_csr",
            "laminar_moe_t16_k7_w2_combine_csr",
            "laminar_moe_t16_k8_gate_up_swiglu_csr",
            "laminar_moe_t16_k8_w2_combine_csr",
        ];
        for name in ldlq_names.into_iter().chain(aux_names).chain(moe_names) {
            let prog = opset
                .resolve(name)
                .unwrap_or_else(|| panic!("T16 kernel `{name}` missing from CanonicalOpSet"));
            let printed = crate::lang::printer::format_program(prog);
            let reparsed = crate::lang::parse_lam_module(&printed)
                .unwrap_or_else(|e| panic!("reparse `{name}` failed: {e}"));
            assert_eq!(reparsed.kernels.len(), 1);
            assert_eq!(reparsed.kernels[0].name, name);

            for arch in [TargetArch::CudaSm120a, TargetArch::CudaSm89] {
                let emitted = prog
                    .adapted_for(arch)
                    .emit(arch)
                    .unwrap_or_else(|e| panic!("CUDA {arch:?} emit `{name}` failed: {e:#}"));
                if !aux_names.contains(&name) {
                    assert!(emitted.source.contains("namespace siphon_t16_cuda"));
                }
                assert!(emitted.source.contains(&format!("void {name}(")));
            }
            let metal = prog
                .adapted_for(TargetArch::Metal)
                .emit(TargetArch::Metal)
                .unwrap_or_else(|e| panic!("Metal emit `{name}` failed: {e:#}"));
            assert!(metal.source.contains(&format!("kernel void {name}(")));
            if moe_names.contains(&name) {
                assert!(metal.source.contains("namespace laminar_t16_metal"));
            }
        }
        // Non-T16 CUDA/Metal TUs must not bloat with T16 helpers.
        let rms = opset.resolve("laminar_rmsnorm_bf16").expect("rmsnorm");
        let rms_cu = rms.emit(TargetArch::CudaSm120a).expect("rmsnorm cuda");
        assert!(!rms_cu.source.contains("siphon_t16_cuda"));
        let rms_mtl = rms.emit(TargetArch::Metal).expect("rmsnorm metal");
        assert!(!rms_mtl.source.contains("laminar_t16_metal"));
    }

    #[test]
    #[cfg(feature = "backend-metal")]
    #[expect(
        clippy::too_many_lines,
        reason = "Validates canonical Metal 4 symbol emission, minimal selection, LUT parity, and ABI sizes."
    )]
    fn metal4_fast_paths_emit_verify_and_select_cleanly() {
        use crate::dsl::{
            CANONICAL_METAL4_AUX_KERNEL_NAMES, CANONICAL_METAL4_KERNEL_NAMES,
            LaminarArgmaxF32Params, LaminarBf16GemmScaleFastParams, LaminarBf16GemmScaleM4Params,
            LaminarFp8GateUp2rH4Params, LaminarFp8GateUpM4Params, LaminarFp8Gemm4rH4Params,
            LaminarFp8Gemm4rH4RopeParams, LaminarFp8GemmM4Params, LaminarFp8GemmM4RopeParams,
            LaminarFwht256Params, LaminarGroupedFp8M4Params, LaminarGroupedFp84rH4Params,
            LaminarGroupedNvfp4M4Params, LaminarGroupedNvfp44rParams,
            LaminarInt8RowwiseAddBaseParams, LaminarInt8RowwiseM4Params, LaminarLmHeadNvfp4Params,
            LaminarMhcPostPreRmsParams, LaminarMhcProjM4Params, LaminarNvfp4GateUp2rParams,
            LaminarNvfp4GateUpM4Params, LaminarNvfp4Gemm4rParams, LaminarNvfp4Gemm4rRopeParams,
            LaminarNvfp4GemmM4Params, LaminarNvfp4GemmM4RopeParams,
            LaminarSparseKvAttnNvfp4M4Params, LaminarT16GatherSortedParams,
            LaminarT16PrefillGuParams, LaminarT16PrefillW2Params, LaminarT16SlotCombineParams,
            LaminarT16VerifyGuParams, LaminarT16VerifyW2Params, LaminarWkvNormRopeSwaNvfp4Params,
            LoweredBackend, build_t16_metal_pair_lut_8k_raw_bytes, build_t16_metal_pair_lut_bytes,
            verify_lowered_source,
        };

        let full = CanonicalBundleSpec::full();
        assert_eq!(
            full.selected_metal4_kernel_names(),
            CANONICAL_METAL4_KERNEL_NAMES
        );
        assert_eq!(
            full.selected_metal4_aux_kernel_names(),
            CANONICAL_METAL4_AUX_KERNEL_NAMES
        );

        let full_src =
            emit_canonical_decoder_metal_source(&full).expect("emit full canonical Metal bundle");
        let standalone_src = emit_canonical_metal4_fast_paths_source(&full)
            .expect("emit standalone Metal 4 fast paths");
        for src in [&full_src, &standalone_src] {
            assert!(src.contains("__METAL_VERSION__ >= 400"));
            assert!(src.contains("mpp::tensor_ops::matmul2d"));
            for &name in CANONICAL_METAL4_KERNEL_NAMES {
                assert!(
                    src.contains(&format!("kernel void {name}(")),
                    "Metal 4 bundle missing `kernel void {name}(`"
                );
            }
            for &name in CANONICAL_METAL4_AUX_KERNEL_NAMES {
                assert!(
                    src.contains(&format!("kernel void {name}(")),
                    "Metal 4 bundle missing companion `kernel void {name}(`"
                );
            }
            let report = verify_lowered_source(LoweredBackend::Metal, "canonical_metal4", src);
            assert!(
                report.hazards.is_empty(),
                "Metal 4 lowered verifier reported hazards: {:#?}",
                report.hazards
            );
        }

        // Pure dense BF16 decoder gets only the lean 21-kernel dense BF16 fast path (no MoE/FP8/NVFP4/T16 bloat).
        let bf16 = CanonicalBundleSpec::dense_bf16_decoder();
        assert!(
            bf16.selected_metal4_kernel_names()
                .contains(&"laminar_gemm_bf16_m4_64x32x64")
        );
        assert!(
            bf16.selected_metal4_aux_kernel_names()
                .contains(&"laminar_gemm_bf16_fast_4r_128b")
        );
        let bf16_src = emit_canonical_decoder_metal_source(&bf16).expect("emit dense BF16 Metal");
        assert!(bf16_src.contains("laminar_gemm_bf16_m4_64x32x64"));
        assert!(!bf16_src.contains("laminar_fp8_b32_gemm_m4_64x32x64"));
        assert!(!bf16_src.contains("laminar_nvfp4_gemm_m4_64x32x64"));
        assert!(!bf16_src.contains("laminar_lm_head_nvfp4_f32_fast_m1"));
        assert!(!bf16_src.contains("laminar_lm_head_nvfp4_f32_fast_m2_8"));
        assert!(!bf16_src.contains("laminar_moe_int4_g128_gu_csr_m4_fast"));
        assert!(!bf16_src.contains("laminar_t16_k2_gu_prefill_m4_16"));
        assert!(!bf16_src.contains("laminar_sparse_kv_attn_32q_m4_nvfp4_hd512"));

        // Frontier BF16/MoE decoder gets full dense-MoE fast paths (INT4 MoE, F32-scale LM head, fast argmax).
        let mut frontier_bf16 = bf16;
        frontier_bf16.include_frontier_ops = true;
        assert!(
            frontier_bf16
                .selected_metal4_kernel_names()
                .contains(&"laminar_bf16_gemm_f32_scale_m4_64x32x64")
        );
        assert!(
            frontier_bf16
                .selected_metal4_aux_kernel_names()
                .contains(&"laminar_bf16_gemm_f32_scale_fast_t1")
        );
        let frontier_src =
            emit_canonical_decoder_metal_source(&frontier_bf16).expect("emit frontier BF16 Metal");
        assert!(frontier_src.contains("laminar_bf16_gemm_f32_scale_m4_64x32x64"));
        assert!(frontier_src.contains("laminar_argmax_f32_fast_f4"));
        assert!(frontier_src.contains("laminar_moe_int4_g128_gu_csr_m4_fast"));
        assert!(frontier_src.contains("laminar_moe_int4_g128_dn_csr_m4_fast"));

        // Raw 8 KiB T16 Pair-LUT must match payload of headered Pair-LUT for both K=2 and K=3.
        let raw_8k = build_t16_metal_pair_lut_8k_raw_bytes();
        assert_eq!(raw_8k.len(), 2048 * 4);
        assert_eq!(&build_t16_metal_pair_lut_bytes(2)[16..], raw_8k.as_slice());
        assert_eq!(&build_t16_metal_pair_lut_bytes(3)[16..], raw_8k.as_slice());

        // Exact C ABI struct byte sizes matching Metal `constant` parameter structs.
        assert_eq!(size_of::<LaminarFp8GemmM4Params>(), 20);
        assert_eq!(size_of::<LaminarFp8GemmM4RopeParams>(), 24);
        assert_eq!(size_of::<LaminarGroupedFp8M4Params>(), 20);
        assert_eq!(size_of::<LaminarFp8GateUpM4Params>(), 20);
        assert_eq!(size_of::<LaminarInt8RowwiseM4Params>(), 12);
        assert_eq!(size_of::<LaminarBf16GemmScaleM4Params>(), 16);
        assert_eq!(size_of::<LaminarBf16GemmScaleFastParams>(), 12);
        assert_eq!(size_of::<LaminarNvfp4Gemm4rParams>(), 16);
        assert_eq!(size_of::<LaminarNvfp4Gemm4rRopeParams>(), 20);
        assert_eq!(size_of::<LaminarGroupedNvfp44rParams>(), 16);
        assert_eq!(size_of::<LaminarNvfp4GateUp2rParams>(), 20);
        assert_eq!(size_of::<LaminarNvfp4GemmM4Params>(), 20);
        assert_eq!(size_of::<LaminarNvfp4GemmM4RopeParams>(), 24);
        assert_eq!(size_of::<LaminarGroupedNvfp4M4Params>(), 20);
        assert_eq!(size_of::<LaminarNvfp4GateUpM4Params>(), 24);
        assert_eq!(size_of::<LaminarMhcProjM4Params>(), 16);
        assert_eq!(size_of::<LaminarT16GatherSortedParams>(), 12);
        assert_eq!(size_of::<LaminarT16PrefillGuParams>(), 36);
        assert_eq!(size_of::<LaminarT16PrefillW2Params>(), 32);
        assert_eq!(size_of::<LaminarT16SlotCombineParams>(), 12);
        assert_eq!(size_of::<LaminarSparseKvAttnNvfp4M4Params>(), 36);
        assert_eq!(size_of::<LaminarFp8Gemm4rH4Params>(), 16);
        assert_eq!(size_of::<LaminarFp8Gemm4rH4RopeParams>(), 20);
        assert_eq!(size_of::<LaminarGroupedFp84rH4Params>(), 16);
        assert_eq!(size_of::<LaminarFp8GateUp2rH4Params>(), 16);
        assert_eq!(size_of::<LaminarInt8RowwiseAddBaseParams>(), 8);
        assert_eq!(size_of::<LaminarT16VerifyGuParams>(), 24);
        assert_eq!(size_of::<LaminarT16VerifyW2Params>(), 20);
        assert_eq!(size_of::<LaminarFwht256Params>(), 8);
        assert_eq!(size_of::<LaminarMhcPostPreRmsParams>(), 16);
        assert_eq!(size_of::<LaminarWkvNormRopeSwaNvfp4Params>(), 40);
        assert_eq!(size_of::<LaminarLmHeadNvfp4Params>(), 24);
        assert_eq!(size_of::<LaminarArgmaxF32Params>(), 8);
    }
}
