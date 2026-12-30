//! Declarative Laminar Kernels -> 4-Pass Verified [`BlockKernel`].
//!
//! Lowers `ScalarKernel` (`map` / `reduce_rows` / `for`) and canonical `stdlib/core/mod.lam`
//! kernels into Laminar's typed mid-level `BlockIr`, verifying every kernel through all four
//! deterministic passes ([`run_block_passes`]) before handing off to thin backend printers
//! (CUDA, Metal, Vulkan GLSL 4.60, Keel SSA IR) and `eval_block_ir` (`f32` CPU / `FP64` oracle).

use crate::dsl::{
    abi::{KernelAbi, KernelAbiParam},
    attention_ir::{AttentionBatchMode, AttentionOp, QkNormKind},
    block_ir::{
        AlignProof, AsyncCopyOp, BlockBinaryOp, BlockBuiltin, BlockExpr, BlockKernel, BlockStmt,
        BlockType, LaneStmt, LaunchGeometry, MemSpace, MmaTailGuard, PdlOp, ScalarType,
        SharedAlloc, SyncOp, VecLoadStore,
    },
    block_passes::{BlockPassError, BlockPassReport, run_block_passes},
    moe_ir::{MoeBatchMode, MoeOp, MoeRouterMode, MoeWeightEnc},
    schedule::{BindAxis, ReduceScope, ScheduleTransform, StageCopyKind, VectorizeProofHint},
    spec::{KernelBody, KernelProgram, QuantEncoding},
    tiled_gemm_ir::TiledGemmSwizzle,
    utility_ir::UtilityOp,
};

/// Resolves a migrated legacy descriptor directly from its canonical pure-`.lam` `BlockKernel`
/// definition in `stdlib/core/*.lam` / `stdlib/mistral5.lam` (single source of truth, zero
/// duplicated Rust builder code, 100% backward compatibility for JSON / Python SDK / FFI callers).
fn lookup_migrated_block_kernel(canonical_name: &str, sym: &str) -> Option<BlockKernel> {
    let prog = super::stdlib::embedded_program(canonical_name)?;
    if let KernelBody::BlockKernel(bk) = prog.body {
        let mut k = *bk;
        sym.clone_into(&mut k.name);
        return Some(k);
    }
    None
}

/// Canonical kernel names lowered end-to-end through `BlockIr` in Phase 1 (14 kernels).
pub const BLOCK_IR_PHASE1_KERNEL_NAMES: [&str; 15] = [
    "laminar_rmsnorm_bf16",
    "laminar_add_rmsnorm_bf16",
    "laminar_post_norm_add_rmsnorm_bf16",
    "laminar_swiglu_bf16",
    "laminar_add_inplace_bf16",
    "laminar_embed_nvfp4_bf16",
    "laminar_argmax_f32",
    "laminar_quant_act_nvfp4",
    "laminar_quant_act_fp8_e4m3",
    "laminar_dflash_conv_apply",
    "laminar_dflash_pack_taps",
    "laminar_dflash_selector_score",
    "laminar_dflash_topk_vocab",
    "laminar_moe_router_sigmoid_bias_topk",
    "laminar_moe_router_softmax_topk",
];

/// Canonical Attention kernel names added to `BlockIr` in Phase 2A (5 kernels).
pub const BLOCK_IR_PHASE2A_KERNEL_NAMES: [&str; 5] = [
    "laminar_gqa_attn_splitk_reduce",
    "laminar_qk_norm_rope_kv_append_bf16",
    "laminar_qk_norm_rope_kv_append_bf16_batched",
    "laminar_qk_norm_kv_append_nvfp4",
    "laminar_qk_norm_kv_append_nvfp4_batched",
];

/// Canonical Attention & TiledGemm kernel names added to `BlockIr` in Phase 2B (2 canonical
/// `core_ops.lam` kernels; plus 9 `mistral5.lam` SIMT kernels and all generalized F16/FP8
/// `QkNormKvAppend` / `GqaAttn` / `GqaSplitk` descriptors).
pub const BLOCK_IR_PHASE2B_KERNEL_NAMES: [&str; 2] = [
    "laminar_dflash_qk_norm_rope_kv_append",
    "laminar_gemm_bf16_small_n",
];

/// All generic frontier canonical operators lowered end-to-end through `BlockIr`.
pub const BLOCK_IR_FRONTIER_KERNEL_NAMES: &[&str] = &[
    "laminar_layernorm_bf16",
    "laminar_add_bias_bf16",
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
    "laminar_rope_kv_append_bf16_batched",
    "laminar_rope_partial_kv_append_bf16",
    "laminar_rope_partial_kv_append_bf16_batched",
    "laminar_weighted_qk_norm_rope_kv_append_bf16_batched",
    "laminar_sparse_kv_attn_sink_bf16",
    "laminar_sparse_kv_attn_sink_nvfp4",
    "laminar_indexer_score_bf16",
    "laminar_gemm_fp8_b32_ue8m0_bf16",
    "laminar_gemm_fp8_b128_bf16",
    "laminar_gemm_int4_g128_bf16",
    "laminar_bmm_strided_bf16",
    "laminar_quant_pack_nvfp4_b16_bf16",
    "laminar_ihc_pre_mix_bf16",
    "laminar_ihc_post_inject_bf16",
    "laminar_ihc_post_inject_pre_mix_bf16",
    "laminar_compressed_indexer_key_pool_f32",
    "laminar_compressed_indexer_group_score_f32",
    "laminar_attn_sigmoid_gate_bf16",
    "laminar_moe_int4_g128_gate_up_swiglu_bf16",
    "laminar_moe_int4_g128_down_combine_bf16",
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

/// All generic 2D/4D spatial ML operators from `stdlib/core/spatial.lam` lowered through `BlockIr`.
pub const BLOCK_IR_SPATIAL_KERNEL_NAMES: &[&str] = &[
    "laminar_conv2d_nchw_f32",
    "laminar_dwconv2d_nchw_f32",
    "laminar_maxpool2d_nchw_f32",
    "laminar_bilinear_resize_add_nchw_f32",
    "laminar_softmax2d_spatial_f32",
];

/// Canonical Mamba-2 SSM kernel names added to `BlockIr` in Phase 3 (3 kernels).
pub const BLOCK_IR_PHASE3_KERNEL_NAMES: [&str; 3] = [
    "laminar_mamba2_conv1d_silu",
    "laminar_mamba2_ssd_scan",
    "laminar_mamba_rmsnorm_gated_bf16",
];

/// Canonical Horizon 1 / Phase 4 kernel names added to `BlockIr` (3 canonical `core` kernels;
/// plus `ml5_embed_wide_init`, `qwen4_quantize_int8_rows`, `ml5_dsa_indexer_scores{,_fp8,_int4}`,
/// `ml5_dsa_indexer_topk`, and `qwen4_expert_group` in model stdlibs).
pub const BLOCK_IR_PHASE4_KERNEL_NAMES: [&str; 3] = [
    "laminar_topk_f32_i32",
    "laminar_sample_topkp_dflash_f32",
    "laminar_moe_csr_group_u32",
];

/// Canonical Horizon 2 kernel names added to `BlockIr` (4 canonical `core` MoE kernels; plus
/// `KernelBody::H256QuantB256f` / `qwen4_metal_h256_quant_b256f_bf16` in model stdlibs).
pub const BLOCK_IR_HORIZON2_KERNEL_NAMES: [&str; 4] = [
    "laminar_moe_bf16_gate_up_swiglu",
    "laminar_moe_nvfp4_gate_up_swiglu",
    "laminar_moe_nvfp4_pe_gate_up_swiglu",
    "laminar_moe_nvfp4_pe_w2_combine",
];

/// Canonical Horizon 3 kernel names added to `BlockIr` (16 canonical `core` kernels:
/// 6 GQA Attention + 1 DFlash-2 Block Attention + 8 Dense MoE Experts + `laminar_gemm_bf16`).
pub const BLOCK_IR_HORIZON3_KERNEL_NAMES: [&str; 20] = [
    "laminar_gqa_attn_bf16",
    "laminar_gqa_attn_bf16_batched",
    "laminar_gqa_attn_bf16_splitk",
    "laminar_gqa_attn_bf16_batched_splitk",
    "laminar_gqa_attn_nvfp4_splitk",
    "laminar_gqa_attn_nvfp4_splitk_batched",
    "laminar_dflash_attn_bf16",
    "laminar_moe_bf16_w1_relu2",
    "laminar_moe_nvfp4_w1_relu2",
    "laminar_moe_nvfp4_w1_act",
    "laminar_moe_mxfp4_w1_act",
    "laminar_moe_mxfp4_gate_up_swiglu",
    "laminar_moe_bf16_down_combine",
    "laminar_moe_nvfp4_w2_combine",
    "laminar_moe_mxfp4_w2_combine",
    "laminar_gemm_bf16",
    "laminar_gemv_bf16",
    "laminar_lm_head_bf16_f32",
    "laminar_gemv_bf16_dual_act",
    "laminar_gemv_bf16_qkv",
];

/// All canonical `stdlib/core/mod.lam` kernels lowered end-to-end through `BlockIr`
/// (Phase 1 + Phase 2A + Wave L1 + Phase 2B + Phase 3 + Phase 4 + Horizon 2 + Horizon 3 + Frontier Ops + FWHT256 Ops + Spatial Ops).
pub const BLOCK_IR_CANONICAL_KERNEL_NAMES: &[&str] = &[
    "laminar_rmsnorm_bf16",
    "laminar_add_rmsnorm_bf16",
    "laminar_post_norm_add_rmsnorm_bf16",
    "laminar_layernorm_bf16",
    "laminar_swiglu_bf16",
    "laminar_relu2_bf16",
    "laminar_clipped_swiglu_bf16",
    "laminar_situ_bf16",
    "laminar_gelu_bf16",
    "laminar_geglu_bf16",
    "laminar_add_inplace_bf16",
    "laminar_add_bias_bf16",
    "laminar_attn_res_mix_bf16",
    "laminar_mhc_mix_bf16",
    "laminar_mhc_sinkhorn_f32",
    "laminar_mhc_pre_bf16",
    "laminar_mhc_pre_rmsnorm_bf16",
    "laminar_mhc_post_bf16",
    "laminar_gated_stream_inject_bf16",
    "laminar_embed_nvfp4_bf16",
    "laminar_argmax_f32",
    "laminar_topk_f32_i32",
    "laminar_quant_act_nvfp4",
    "laminar_quant_act_fp8_e4m3",
    "laminar_quant_pack_nvfp4_b16_bf16",
    "laminar_fwht256_bf16_to_f32",
    "laminar_fwht256_bf16",
    "laminar_gemm_bf16",
    "laminar_gemv_bf16",
    "laminar_lm_head_bf16_f32",
    "laminar_gemv_bf16_dual_act",
    "laminar_gemv_bf16_qkv",
    "laminar_gemm_bf16_small_n",
    "laminar_gemm_fp8_b32_ue8m0_bf16",
    "laminar_dflash_conv_apply",
    "laminar_dflash_pack_taps",
    "laminar_dflash_selector_score",
    "laminar_dflash_topk_vocab",
    "laminar_sample_topkp_dflash_f32",
    "laminar_dflash_qk_norm_rope_kv_append",
    "laminar_dflash_attn_bf16",
    "laminar_moe_router_gemm_bf16_f32",
    "laminar_moe_router_sigmoid_bias_topk",
    "laminar_moe_router_softmax_topk",
    "laminar_moe_router_group_topk",
    "laminar_moe_csr_group_u32",
    "laminar_moe_bf16_w1_relu2",
    "laminar_moe_nvfp4_w1_relu2",
    "laminar_moe_nvfp4_w1_act",
    "laminar_moe_mxfp4_w1_act",
    "laminar_moe_bf16_gate_up_swiglu",
    "laminar_moe_nvfp4_gate_up_swiglu",
    "laminar_moe_nvfp4_pe_gate_up_swiglu",
    "laminar_moe_mxfp4_gate_up_swiglu",
    "laminar_moe_bf16_down_combine",
    "laminar_moe_nvfp4_w2_combine",
    "laminar_moe_nvfp4_pe_w2_combine",
    "laminar_moe_mxfp4_w2_combine",
    "laminar_mamba2_conv1d_silu",
    "laminar_mamba2_ssd_scan",
    "laminar_mamba_rmsnorm_gated_bf16",
    "laminar_conv1d_short_bf16",
    "laminar_delta_rule_step_bf16",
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
    "laminar_rope_interleaved_partial_bf16",
    "laminar_rope_kv_append_bf16",
    "laminar_rope_kv_append_bf16_batched",
    "laminar_rope_partial_kv_append_bf16",
    "laminar_rope_partial_kv_append_bf16_batched",
    "laminar_weighted_qk_norm_rope_kv_append_bf16_batched",
    "laminar_qk_norm_rope_kv_append_bf16",
    "laminar_qk_norm_rope_kv_append_bf16_batched",
    "laminar_qk_norm_kv_append_nvfp4",
    "laminar_qk_norm_kv_append_nvfp4_batched",
    "laminar_conv2d_nchw_f32",
    "laminar_dwconv2d_nchw_f32",
    "laminar_maxpool2d_nchw_f32",
    "laminar_bilinear_resize_add_nchw_f32",
    "laminar_softmax2d_spatial_f32",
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

/// Attempts to lower `program` into a 4-pass-verified [`BlockKernel`].
///
/// Returns `None` when `program` is outside the Phase 1 vertical slice so callers can fall
/// back cleanly to existing specialized lowerers.
///
/// # Errors
/// Returns `Some(Err(..))` if a Phase 1 kernel fails any of the four `BlockIr` verification
/// passes.
#[must_use]
pub fn try_lower_to_block_ir(
    program: &KernelProgram,
) -> Option<anyhow::Result<(BlockKernel, BlockPassReport)>> {
    let mut kernel = match build_block_kernel(program)? {
        Ok(kernel) => kernel,
        Err(err) => return Some(Err(err)),
    };
    match run_block_passes(&mut kernel) {
        Ok(report) => Some(Ok((kernel, report))),
        Err(err) => Some(Err(anyhow::Error::new(err))),
    }
}

/// Lowers `program` to a [`BlockKernel`] that Passes 1–4 have not checked yet.
#[expect(
    clippy::too_many_lines,
    reason = "Dispatches all Phase 1, Phase 2A, Wave L1, and Phase 2B declarative kernels onto BlockIr."
)]
pub(crate) fn build_block_kernel(program: &KernelProgram) -> Option<anyhow::Result<BlockKernel>> {
    let sym = program_entry_symbol(program);
    let abi = program.kernel_abi()?;
    let launch = launch_from_program(program);

    let mut kernel = match &program.body {
        KernelBody::BlockKernel(bk) => {
            if let Some(spec) = bk.scalar_source() {
                match super::scalar_ir::lower_scalar_kernel_to_block_ir_with_schedule(
                    sym,
                    abi,
                    launch,
                    spec,
                    &program.schedule,
                ) {
                    Ok(k) => k,
                    Err(e) => return Some(Err(e)),
                }
            } else {
                let mut k = (**bk).clone();
                sym.clone_into(&mut k.name);
                if k.launch.block_dim[1] == 1 && k.launch.block_dim[2] == 1 {
                    k.launch.block_dim[0] = program.schedule.block_threads.max(32);
                }
                k.launch.min_blocks_per_sm = program.schedule.occupancy.min_blocks_per_sm;
                k.pdl = program.schedule.pdl;
                k.launch.cluster_size = match program.schedule.reduce_scope {
                    ReduceScope::Cluster { size } => u32::from(size),
                    _ => 0,
                };
                if super::block_comptime::has_unspecialized_comptime(&k) {
                    match super::block_comptime::specialize_block_kernel(
                        &k,
                        &std::collections::BTreeMap::new(),
                    ) {
                        Ok(spec_k) => k = spec_k,
                        Err(e) => return Some(Err(e)),
                    }
                }
                k
            }
        }
        KernelBody::UtilityDesc(u) if u.params.is_empty() => match u.op {
            UtilityOp::EmbedQuant if u.out_enc == QuantEncoding::Bf16 => {
                lookup_migrated_block_kernel("laminar_embed_nvfp4_bf16", sym)?
            }
            UtilityOp::Argmax if u.in_enc == QuantEncoding::F32 => {
                lookup_migrated_block_kernel("laminar_argmax_f32", sym)?
            }
            UtilityOp::TopkF32I32
                if u.in_enc == QuantEncoding::F32 && u.out_enc == QuantEncoding::I32 =>
            {
                lookup_migrated_block_kernel("laminar_topk_f32_i32", sym)?
            }
            UtilityOp::QuantActNvfp4 if u.in_enc == QuantEncoding::Bf16 => {
                lookup_migrated_block_kernel("laminar_quant_act_nvfp4", sym)?
            }
            UtilityOp::QuantActFp8E4m3 if u.in_enc == QuantEncoding::Bf16 => {
                lookup_migrated_block_kernel("laminar_quant_act_fp8_e4m3", sym)?
            }
            UtilityOp::Fwht256Bf16ToF32 => {
                lookup_migrated_block_kernel("laminar_fwht256_bf16_to_f32", sym)?
            }
            UtilityOp::Fwht256Bf16 => lookup_migrated_block_kernel("laminar_fwht256_bf16", sym)?,
            UtilityOp::AttnResMix if u.in_enc == QuantEncoding::Bf16 => {
                lookup_migrated_block_kernel("laminar_attn_res_mix_bf16", sym)?
            }
            UtilityOp::MhcMix if u.in_enc == QuantEncoding::Bf16 => {
                lookup_migrated_block_kernel("laminar_mhc_mix_bf16", sym)?
            }
            UtilityOp::Conv1dShort if u.in_enc == QuantEncoding::Bf16 => {
                lookup_migrated_block_kernel("laminar_conv1d_short_bf16", sym)?
            }
            UtilityOp::DeltaRuleStep if u.in_enc == QuantEncoding::Bf16 => {
                lookup_migrated_block_kernel("laminar_delta_rule_step_bf16", sym)?
            }
            UtilityOp::MhcSinkhorn if u.in_enc == QuantEncoding::F32 => {
                lookup_migrated_block_kernel("laminar_mhc_sinkhorn_f32", sym)?
            }
            UtilityOp::MhcPre if u.in_enc == QuantEncoding::Bf16 => {
                lookup_migrated_block_kernel("laminar_mhc_pre_bf16", sym)?
            }
            UtilityOp::MhcPost if u.in_enc == QuantEncoding::Bf16 => {
                lookup_migrated_block_kernel("laminar_mhc_post_bf16", sym)?
            }
            UtilityOp::GatedStreamInject if u.in_enc == QuantEncoding::Bf16 => {
                lookup_migrated_block_kernel("laminar_gated_stream_inject_bf16", sym)?
            }
            UtilityOp::Mamba2Conv1dSilu if u.in_enc == QuantEncoding::Bf16 => {
                lookup_migrated_block_kernel("laminar_mamba2_conv1d_silu", sym)?
            }
            UtilityOp::Mamba2SsdScan if u.in_enc == QuantEncoding::Bf16 => {
                lookup_migrated_block_kernel("laminar_mamba2_ssd_scan", sym)?
            }
            UtilityOp::MambaRmsnormGated if u.in_enc == QuantEncoding::Bf16 => {
                lookup_migrated_block_kernel("laminar_mamba_rmsnorm_gated_bf16", sym)?
            }
            UtilityOp::QuantPackNvfp4B16 if u.in_enc == QuantEncoding::Bf16 => {
                lookup_migrated_block_kernel("laminar_quant_pack_nvfp4_b16_bf16", sym)?
            }
            UtilityOp::EmbedWideInit
                if u.in_enc == QuantEncoding::Bf16 && u.out_enc == QuantEncoding::F32 =>
            {
                lookup_migrated_block_kernel("ml5_embed_wide_init", sym)?
            }
            UtilityOp::GemmFp8B32Ue8m0 if u.in_enc == QuantEncoding::Bf16 => {
                super::lower_to_block_ir_frontier_ext::build_gemm_fp8_b32_ue8m0_bf16(
                    sym, abi, launch,
                )
            }
            UtilityOp::QuantActInt8 if u.in_enc == QuantEncoding::Bf16 => {
                super::lower_to_block_ir_phase4::build_quant_act_int8(sym, abi, launch)
            }
            _ => return None,
        },
        KernelBody::MoeDesc(m) if m.params.is_empty() => match m.op {
            MoeOp::RouterTopK => match m.router_mode {
                MoeRouterMode::SigmoidBias => {
                    lookup_migrated_block_kernel("laminar_moe_router_sigmoid_bias_topk", sym)?
                }
                MoeRouterMode::Softmax => {
                    lookup_migrated_block_kernel("laminar_moe_router_softmax_topk", sym)?
                }
                MoeRouterMode::GroupTopk => {
                    lookup_migrated_block_kernel("laminar_moe_router_group_topk", sym)?
                }
                MoeRouterMode::Softmax256 => return None,
            },
            MoeOp::ExpertCsrGroup => {
                lookup_migrated_block_kernel("laminar_moe_csr_group_u32", sym)?
            }
            MoeOp::ExpertGroup => {
                super::lower_to_block_ir_phase4::build_expert_group(sym, abi, launch)
            }
            MoeOp::ExpertGateUp
                if m.batch_mode == MoeBatchMode::TokenParallel
                    && m.weight_enc == MoeWeightEnc::Mxfp4 =>
            {
                super::lower_to_block_ir_horizon3::build_moe_expert_gate_up_mxfp4(
                    sym, abi, launch, m,
                )
            }
            MoeOp::ExpertDownCombine
                if m.batch_mode == MoeBatchMode::TokenParallel
                    && m.weight_enc == MoeWeightEnc::Mxfp4 =>
            {
                super::lower_to_block_ir_horizon3::build_moe_expert_down_combine_mxfp4(
                    sym, abi, launch,
                )
            }
            _ => return None,
        },
        KernelBody::AttentionDesc(a) if a.params.is_empty() => match a.op {
            AttentionOp::SplitkReduce => {
                lookup_migrated_block_kernel("laminar_gqa_attn_splitk_reduce", sym)?
            }
            AttentionOp::QkNormKvAppend if a.kv_enc == QuantEncoding::Nvfp4 => {
                if a.qk_norm == QkNormKind::Weightless {
                    let cname = if a.batch_mode == AttentionBatchMode::BatchedIndirect {
                        "laminar_qk_norm_kv_append_nvfp4_batched"
                    } else {
                        "laminar_qk_norm_kv_append_nvfp4"
                    };
                    lookup_migrated_block_kernel(cname, sym)?
                } else {
                    super::lower_to_block_ir_phase3::build_qk_norm_kv_append_nvfp4_general(
                        sym, abi, launch, a,
                    )
                }
            }
            AttentionOp::QkNormKvAppend
                if matches!(
                    a.kv_enc,
                    QuantEncoding::Bf16 | QuantEncoding::F16 | QuantEncoding::Fp8E4m3
                ) =>
            {
                super::lower_to_block_ir_phase2b::build_qk_norm_kv_append_general(
                    sym, abi, launch, a,
                )
            }
            AttentionOp::DflashQkNormKvAppend => {
                lookup_migrated_block_kernel("laminar_dflash_qk_norm_rope_kv_append", sym)?
            }
            AttentionOp::DsaKvAppend => {
                let cname = if a.kv_enc == QuantEncoding::Nvfp4 {
                    "ml5_dsa_kv_append_nvfp4"
                } else {
                    "ml5_dsa_kv_append"
                };
                lookup_migrated_block_kernel(cname, sym)?
            }
            AttentionOp::DsaIdxKNormAppend => {
                lookup_migrated_block_kernel("ml5_dsa_idx_k_norm_append_int4", sym)?
            }
            AttentionOp::GqaAttnSink if a.kv_enc == QuantEncoding::Bf16 => {
                lookup_migrated_block_kernel("laminar_gqa_attn_sink_bf16", sym)?
            }
            AttentionOp::RopeInterleavedPartial if a.kv_enc == QuantEncoding::Bf16 => {
                lookup_migrated_block_kernel("laminar_rope_interleaved_partial_bf16", sym)?
            }
            AttentionOp::IndexerScore if a.kv_enc == QuantEncoding::Bf16 => {
                lookup_migrated_block_kernel("laminar_indexer_score_bf16", sym)?
            }
            AttentionOp::DsaIndexerScores => {
                let cname = match a.kv_enc {
                    QuantEncoding::Fp8E4m3 => "ml5_dsa_indexer_scores_fp8",
                    QuantEncoding::Int4G32 => "ml5_dsa_indexer_scores_int4",
                    _ => "ml5_dsa_indexer_scores",
                };
                lookup_migrated_block_kernel(cname, sym)?
            }
            AttentionOp::DsaIndexerTopk => {
                lookup_migrated_block_kernel("ml5_dsa_indexer_topk", sym)?
            }
            AttentionOp::GqaAttn if a.kv_enc == QuantEncoding::Bf16 => {
                super::lower_to_block_ir_horizon3::build_gqa_attn_bf16(sym, abi, launch, a)
            }
            AttentionOp::GqaAttn
                if matches!(
                    a.kv_enc,
                    QuantEncoding::F16 | QuantEncoding::Fp8E4m3 | QuantEncoding::Int8
                ) =>
            {
                super::lower_to_block_ir_phase2b::build_gqa_attn_f16_fp8(sym, abi, launch, a)
            }
            AttentionOp::GqaSplitk
                if matches!(a.kv_enc, QuantEncoding::Bf16 | QuantEncoding::Nvfp4) =>
            {
                super::lower_to_block_ir_horizon3::build_gqa_splitk_bf16_nvfp4(sym, abi, launch, a)
            }
            AttentionOp::GqaSplitk
                if matches!(
                    a.kv_enc,
                    QuantEncoding::F16 | QuantEncoding::Fp8E4m3 | QuantEncoding::Int8
                ) =>
            {
                super::lower_to_block_ir_phase2b::build_gqa_splitk_f16_fp8(sym, abi, launch, a)
            }
            AttentionOp::DflashBlockAttn if a.kv_enc == QuantEncoding::Bf16 => {
                super::lower_to_block_ir_horizon3::build_dflash_block_attn(sym, abi, launch)
            }
            AttentionOp::SparseKvAttnSink if a.kv_enc == QuantEncoding::Bf16 => {
                super::lower_to_block_ir_frontier_ext::build_sparse_kv_attn_sink_bf16(
                    sym, abi, launch,
                )
            }
            AttentionOp::SparseKvAttnSink if a.kv_enc == QuantEncoding::Nvfp4 => {
                super::lower_to_block_ir_frontier_ext::build_sparse_kv_attn_sink_nvfp4(
                    sym, abi, launch,
                )
            }
            _ => return None,
        },
        KernelBody::TiledGemmDesc(g) if g.extra_params.is_empty() && g.epilogue.is_none() => {
            if g.is_u32_bf16_gemv() {
                match g.output_fusion {
                    super::tiled_gemm_ir::OutputFusion::DualSwiGlu => {
                        super::lower_to_block_ir_horizon3::build_gemv_bf16_dual_act_u32(
                            sym, abi, launch,
                        )
                    }
                    super::tiled_gemm_ir::OutputFusion::MultiConcat => {
                        super::lower_to_block_ir_horizon3::build_gemv_bf16_qkv_u32(sym, abi, launch)
                    }
                    super::tiled_gemm_ir::OutputFusion::Single
                    | super::tiled_gemm_ir::OutputFusion::LmHead => {
                        let is_lm_head = g.output_fusion
                            == super::tiled_gemm_ir::OutputFusion::LmHead
                            || matches!(g.out_enc, QuantEncoding::F32);
                        super::lower_to_block_ir_horizon3::build_gemv_bf16_u32(
                            sym, abi, launch, is_lm_head,
                        )
                    }
                }
            } else if g.is_u32_bf16() {
                if g.bm <= 4 && g.bn <= 8 {
                    lookup_migrated_block_kernel("laminar_gemm_bf16_small_n", sym)?
                } else {
                    super::lower_to_block_ir_horizon3::build_gemm_bf16_u32(sym, abi, launch)
                }
            } else if g.is_strided_io() && g.bm <= 8 {
                super::lower_to_block_ir_phase2b::build_strided_io_gemv(sym, abi, launch, g)
            } else {
                return None;
            }
        }
        KernelBody::Scan(s) => super::lower_to_block_ir_scan::try_build_scan_block_kernel(
            sym,
            abi,
            launch,
            s,
            program.schedule.pdl,
        )?,
        KernelBody::Contract(c) => {
            super::lower_to_block_ir_contract::try_build_contract_block_kernel(
                sym,
                abi,
                launch,
                c,
                &program.schedule,
            )?
        }
        _ => return None,
    };

    kernel.populate_pdl_readonly_from_abi();
    transform_block_kernel(&mut kernel, &program.schedule.transforms);
    Some(Ok(kernel))
}

/// Applies composable Exo-style [`ScheduleTransform`] directives directly to `kernel` and
/// immediately executes [`run_block_passes`] (Passes 1–4) so any unsound transformation
/// (e.g., SMEM budget overflow, unverified vector alignment, or non-uniform MMA tail guard)
/// is deterministically rejected.
///
/// # Errors
/// Returns [`BlockPassError`] if any of Passes 1–4 rejects the transformed [`BlockKernel`].
pub fn apply_schedule_transforms(
    kernel: &mut BlockKernel,
    transforms: &[ScheduleTransform],
) -> Result<BlockPassReport, BlockPassError> {
    transform_block_kernel(kernel, transforms);
    run_block_passes(kernel)
}

#[expect(
    clippy::too_many_lines,
    reason = "Applies all 6 Exo-style schedule transforms to BlockKernel."
)]
fn transform_block_kernel(kernel: &mut BlockKernel, transforms: &[ScheduleTransform]) {
    let mut current_tile: Option<(u32, u32, u32)> = None;

    for tr in transforms {
        match tr {
            ScheduleTransform::Tile { m, n, k } => {
                current_tile = Some((*m, *n, *k));
                update_mma_tile_dims(&mut kernel.body, *m, *n, *k);
            }
            ScheduleTransform::StageTo {
                space,
                buf,
                copy,
                stages,
                swizzle,
            } => {
                let elem_ty = lookup_buf_scalar_type(&kernel.abi, buf).unwrap_or(ScalarType::Bf16);
                let tile_elems = match current_tile {
                    Some((m, _n, k)) => (m as usize).max(1) * (k as usize).max(1),
                    None => (kernel.launch.block_dim[0] as usize).max(128) * 16,
                };
                let count = tile_elems.saturating_mul((*stages as usize).max(1));
                let align_bytes = match swizzle {
                    TiledGemmSwizzle::Xor128B => 128,
                    TiledGemmSwizzle::Pad16B => 16,
                    TiledGemmSwizzle::None | TiledGemmSwizzle::L2Raster => {
                        elem_ty.byte_size().max(16)
                    }
                };
                if *space == MemSpace::Shared {
                    let raw_end = kernel
                        .shared_allocs
                        .iter()
                        .map(|a| a.offset_bytes + a.size_bytes())
                        .max()
                        .unwrap_or(0);
                    let offset_bytes = raw_end.next_multiple_of(align_bytes);
                    let stage_name = format!("stage_{buf}");
                    kernel.shared_allocs.push(SharedAlloc {
                        name: stage_name.clone(),
                        elem_ty,
                        count,
                        offset_bytes,
                        align_bytes,
                        init_values: None,
                    });
                    if matches!(copy, StageCopyKind::CpAsync | StageCopyKind::TmaBulk) {
                        let idx_expr = BlockExpr::Binary {
                            op: BlockBinaryOp::Mul,
                            lhs: Box::new(BlockExpr::Builtin(BlockBuiltin::ThreadIdxX)),
                            rhs: Box::new(BlockExpr::u32_lit(16)),
                        };
                        let insert_pos = kernel
                            .body
                            .iter()
                            .position(|s| matches!(s, BlockStmt::Pdl(PdlOp::Wait)))
                            .map_or(0, |p| p + 1);
                        let mut stmts = Vec::new();
                        if *stages >= 3 {
                            let pre_stages = (*stages - 1).min(4);
                            let pending = (*stages - 2).min(3);
                            for s in 0..pre_stages {
                                let stage_off = BlockExpr::u32_lit(
                                    u32::try_from(s as usize * tile_elems).unwrap_or(0),
                                );
                                let dst_idx = if s == 0 {
                                    idx_expr.clone()
                                } else {
                                    BlockExpr::Binary {
                                        op: BlockBinaryOp::Add,
                                        lhs: Box::new(stage_off),
                                        rhs: Box::new(idx_expr.clone()),
                                    }
                                };
                                stmts.push(BlockStmt::AsyncCopy(AsyncCopyOp::Copy {
                                    label: format!("stage_{buf}_copy_s{s}"),
                                    dst_shared: stage_name.clone(),
                                    dst_index: dst_idx,
                                    src_global: buf.clone(),
                                    src_index: idx_expr.clone(),
                                    bytes: 16,
                                    align: AlignProof::StaticMultiple(16),
                                }));
                                stmts.push(BlockStmt::AsyncCopy(AsyncCopyOp::CommitGroup));
                            }
                            stmts.push(BlockStmt::AsyncCopy(AsyncCopyOp::WaitGroup { pending }));
                            stmts.push(BlockStmt::Sync(SyncOp::cta_shared()));
                            // Drain remaining in-flight stages at kernel exit if no downstream drain exists.
                            stmts.push(BlockStmt::AsyncCopy(AsyncCopyOp::WaitGroup { pending: 0 }));
                            stmts.push(BlockStmt::Sync(SyncOp::cta_shared()));
                        } else {
                            stmts.extend([
                                BlockStmt::AsyncCopy(AsyncCopyOp::Copy {
                                    label: format!("stage_{buf}_copy"),
                                    dst_shared: stage_name,
                                    dst_index: idx_expr.clone(),
                                    src_global: buf.clone(),
                                    src_index: idx_expr,
                                    bytes: 16,
                                    align: AlignProof::StaticMultiple(16),
                                }),
                                BlockStmt::AsyncCopy(AsyncCopyOp::CommitGroup),
                                BlockStmt::AsyncCopy(AsyncCopyOp::WaitGroup { pending: 0 }),
                                BlockStmt::Sync(SyncOp::cta_shared()),
                            ]);
                        }
                        for (offset, st) in stmts.into_iter().enumerate() {
                            kernel.body.insert(insert_pos + offset, st);
                        }
                    }
                }
            }
            ScheduleTransform::Vectorize { buf, width, proof } => {
                let align_proof = match proof {
                    VectorizeProofHint::StaticMultiple(n) => AlignProof::StaticMultiple(*n),
                    VectorizeProofHint::RuntimeGuarded {
                        alignment,
                        guard_expr,
                    } => AlignProof::RuntimeGuarded {
                        alignment: *alignment,
                        guard_expr: guard_expr.clone(),
                    },
                    VectorizeProofHint::Unaligned => AlignProof::Unaligned,
                };
                let updated = update_existing_vec_ops(&mut kernel.body, buf, *width, &align_proof);
                if !updated {
                    let inserted = insert_vec_load_from_scalar_load(
                        &mut kernel.body,
                        buf,
                        *width,
                        &align_proof,
                    );
                    if !inserted {
                        let elem_ty =
                            lookup_buf_scalar_type(&kernel.abi, buf).unwrap_or(ScalarType::Bf16);
                        kernel.body.push(BlockStmt::Let {
                            name: format!("__vec_{buf}"),
                            ty: BlockType::Vector {
                                elem: elem_ty,
                                lanes: *width,
                            },
                            expr: BlockExpr::VecLoad(Box::new(VecLoadStore {
                                label: format!("vectorize_{buf}"),
                                space: MemSpace::Global,
                                buf: buf.clone(),
                                elem_ty,
                                lanes: *width,
                                index: BlockExpr::Builtin(BlockBuiltin::ThreadIdxX),
                                value: None,
                                align: align_proof,
                            })),
                        });
                    }
                }
            }
            ScheduleTransform::GuardTail {
                mma_label,
                cond_var,
            } => {
                apply_mma_guard_tail(&mut kernel.body, mma_label, cond_var);
            }
            ScheduleTransform::Unroll { loop_var, factor } => {
                apply_loop_unroll(&mut kernel.body, loop_var, *factor);
            }
            ScheduleTransform::Bind { axis, dim } => {
                let builtin = match dim {
                    BindAxis::BlockX => BlockBuiltin::BlockIdxX,
                    BindAxis::BlockY => BlockBuiltin::BlockIdxY,
                    BindAxis::BlockZ => BlockBuiltin::BlockIdxZ,
                    BindAxis::ThreadX => BlockBuiltin::ThreadIdxX,
                    BindAxis::ThreadY => BlockBuiltin::ThreadIdxY,
                    BindAxis::ThreadZ => BlockBuiltin::ThreadIdxZ,
                    BindAxis::Warp => BlockBuiltin::WarpId,
                    BindAxis::Lane => BlockBuiltin::LaneId,
                };
                bind_axis_in_block_stmts(&mut kernel.body, axis, builtin);
            }
        }
    }
}

fn lookup_buf_scalar_type(abi: &KernelAbi, buf: &str) -> Option<ScalarType> {
    abi.params.iter().find_map(|p| match p {
        KernelAbiParam::Buffer(arg) if arg.name == buf => {
            Some(ScalarType::from_quant_encoding(arg.encoding))
        }
        _ => None,
    })
}

fn update_mma_tile_dims(stmts: &mut [BlockStmt], m: u32, n: u32, k: u32) {
    for stmt in stmts {
        match stmt {
            BlockStmt::MmaTile(mma) => {
                mma.m = m;
                mma.n = n;
                mma.k = k;
                update_mma_tile_dims(&mut mma.fast_body, m, n, k);
                if let MmaTailGuard::UniformGuarded { tail_fallback, .. } = &mut mma.tail_guard {
                    update_mma_tile_dims(tail_fallback, m, n, k);
                }
            }
            BlockStmt::UniformIf {
                then_body,
                else_body,
                ..
            } => {
                update_mma_tile_dims(then_body, m, n, k);
                update_mma_tile_dims(else_body, m, n, k);
            }
            BlockStmt::UniformFor { body, .. } => update_mma_tile_dims(body, m, n, k),
            _ => {}
        }
    }
}

fn update_existing_vec_ops_expr(
    expr: &mut BlockExpr,
    buf: &str,
    width: u8,
    align: &AlignProof,
) -> bool {
    match expr {
        BlockExpr::VecLoad(op) if op.buf == buf => {
            op.lanes = width;
            op.align = align.clone();
            true
        }
        BlockExpr::VecExtract { vec: inner, .. }
        | BlockExpr::Unary { expr: inner, .. }
        | BlockExpr::Cast { expr: inner, .. }
        | BlockExpr::CodecConvert { expr: inner, .. }
        | BlockExpr::WarpReduce { value: inner, .. } => {
            update_existing_vec_ops_expr(inner, buf, width, align)
        }
        BlockExpr::Binary { lhs, rhs, .. }
        | BlockExpr::WarpShuffleXor {
            value: lhs,
            mask: rhs,
        } => {
            update_existing_vec_ops_expr(lhs, buf, width, align)
                | update_existing_vec_ops_expr(rhs, buf, width, align)
        }
        BlockExpr::Fma { a, b, c }
        | BlockExpr::Dot4I8 { a, b, acc: c }
        | BlockExpr::Select {
            cond: a,
            then_val: b,
            else_val: c,
        } => {
            update_existing_vec_ops_expr(a, buf, width, align)
                | update_existing_vec_ops_expr(b, buf, width, align)
                | update_existing_vec_ops_expr(c, buf, width, align)
        }
        _ => false,
    }
}

fn update_existing_vec_ops(
    stmts: &mut [BlockStmt],
    buf: &str,
    width: u8,
    align: &AlignProof,
) -> bool {
    let mut hit = false;
    for stmt in stmts {
        match stmt {
            BlockStmt::VecStore(op) if op.buf == buf => {
                op.lanes = width;
                op.align = align.clone();
                hit = true;
            }
            BlockStmt::Let { expr, .. } | BlockStmt::Assign { expr, .. } => {
                hit |= update_existing_vec_ops_expr(expr, buf, width, align);
            }
            BlockStmt::Store { value, .. } | BlockStmt::AtomicRmw { value, .. } => {
                hit |= update_existing_vec_ops_expr(value, buf, width, align);
            }
            BlockStmt::UniformIf {
                then_body,
                else_body,
                ..
            } => {
                hit |= update_existing_vec_ops(then_body, buf, width, align);
                hit |= update_existing_vec_ops(else_body, buf, width, align);
            }
            BlockStmt::UniformFor { body, .. } => {
                hit |= update_existing_vec_ops(body, buf, width, align);
            }
            BlockStmt::LanePredicated { body, .. } | BlockStmt::LaneFor { body, .. } => {
                hit |= update_existing_vec_ops_lane(body, buf, width, align);
            }
            BlockStmt::LaneIf {
                then_body,
                else_body,
                ..
            } => {
                hit |= update_existing_vec_ops_lane(then_body, buf, width, align);
                hit |= update_existing_vec_ops_lane(else_body, buf, width, align);
            }
            BlockStmt::MmaTile(mma) => {
                hit |= update_existing_vec_ops(&mut mma.fast_body, buf, width, align);
                if let MmaTailGuard::UniformGuarded { tail_fallback, .. } = &mut mma.tail_guard {
                    hit |= update_existing_vec_ops(tail_fallback, buf, width, align);
                }
            }
            _ => {}
        }
    }
    hit
}

fn update_existing_vec_ops_lane(
    stmts: &mut [LaneStmt],
    buf: &str,
    width: u8,
    align: &AlignProof,
) -> bool {
    let mut hit = false;
    for stmt in stmts {
        match stmt {
            LaneStmt::VecStore(op) if op.buf == buf => {
                op.lanes = width;
                op.align = align.clone();
                hit = true;
            }
            LaneStmt::Let { expr, .. } | LaneStmt::Assign { expr, .. } => {
                hit |= update_existing_vec_ops_expr(expr, buf, width, align);
            }
            LaneStmt::Store { value, .. } | LaneStmt::AtomicRmw { value, .. } => {
                hit |= update_existing_vec_ops_expr(value, buf, width, align);
            }
            LaneStmt::If {
                then_body,
                else_body,
                ..
            } => {
                hit |= update_existing_vec_ops_lane(then_body, buf, width, align);
                hit |= update_existing_vec_ops_lane(else_body, buf, width, align);
            }
            LaneStmt::For { body, .. } => {
                hit |= update_existing_vec_ops_lane(body, buf, width, align);
            }
            _ => {}
        }
    }
    hit
}

fn find_load_in_expr(expr: &BlockExpr, buf: &str) -> Option<(MemSpace, ScalarType, BlockExpr)> {
    match expr {
        BlockExpr::Load {
            space,
            buf: b,
            elem_ty,
            index,
            ..
        } if b == buf => Some((*space, *elem_ty, (**index).clone())),
        BlockExpr::Unary { expr, .. }
        | BlockExpr::Cast { expr, .. }
        | BlockExpr::CodecConvert { expr, .. }
        | BlockExpr::WarpReduce { value: expr, .. } => find_load_in_expr(expr, buf),
        BlockExpr::Binary { lhs, rhs, .. }
        | BlockExpr::WarpShuffleXor {
            value: lhs,
            mask: rhs,
        } => find_load_in_expr(lhs, buf).or_else(|| find_load_in_expr(rhs, buf)),
        BlockExpr::Fma { a, b, c }
        | BlockExpr::Dot4I8 { a, b, acc: c }
        | BlockExpr::Select {
            cond: a,
            then_val: b,
            else_val: c,
        } => find_load_in_expr(a, buf)
            .or_else(|| find_load_in_expr(b, buf))
            .or_else(|| find_load_in_expr(c, buf)),
        _ => None,
    }
}

fn insert_vec_load_from_scalar_load(
    stmts: &mut Vec<BlockStmt>,
    buf: &str,
    width: u8,
    align: &AlignProof,
) -> bool {
    for idx in 0..stmts.len() {
        let found = match &stmts[idx] {
            BlockStmt::Let { expr, .. }
            | BlockStmt::Assign { expr, .. }
            | BlockStmt::Store { value: expr, .. } => find_load_in_expr(expr, buf),
            _ => None,
        };
        if let Some((space, elem_ty, index)) = found {
            stmts.insert(
                idx,
                BlockStmt::Let {
                    name: format!("__vec_{buf}"),
                    ty: BlockType::Vector {
                        elem: elem_ty,
                        lanes: width,
                    },
                    expr: BlockExpr::VecLoad(Box::new(VecLoadStore {
                        label: format!("vectorize_{buf}"),
                        space,
                        buf: buf.to_owned(),
                        elem_ty,
                        lanes: width,
                        index,
                        value: None,
                        align: align.clone(),
                    })),
                },
            );
            return true;
        }
        match &mut stmts[idx] {
            BlockStmt::UniformIf {
                then_body,
                else_body,
                ..
            } => {
                if insert_vec_load_from_scalar_load(then_body, buf, width, align)
                    || insert_vec_load_from_scalar_load(else_body, buf, width, align)
                {
                    return true;
                }
            }
            BlockStmt::UniformFor { body, .. } => {
                if insert_vec_load_from_scalar_load(body, buf, width, align) {
                    return true;
                }
            }
            _ => {}
        }
    }
    false
}

fn apply_mma_guard_tail(stmts: &mut [BlockStmt], mma_label: &str, cond_var: &str) {
    for stmt in stmts {
        match stmt {
            BlockStmt::MmaTile(mma) => {
                if mma.label == mma_label {
                    let existing_fallback = match &mma.tail_guard {
                        MmaTailGuard::UniformGuarded { tail_fallback, .. }
                            if !tail_fallback.is_empty() =>
                        {
                            tail_fallback.clone()
                        }
                        _ => vec![BlockStmt::Comment(format!(
                            "scalar tail fallback for {mma_label}"
                        ))],
                    };
                    mma.tail_guard = MmaTailGuard::UniformGuarded {
                        guard_cond: BlockExpr::Var(cond_var.to_owned()),
                        tail_fallback: existing_fallback,
                    };
                } else if let MmaTailGuard::UniformGuarded { tail_fallback, .. } =
                    &mut mma.tail_guard
                {
                    apply_mma_guard_tail(tail_fallback, mma_label, cond_var);
                }
            }
            BlockStmt::UniformIf {
                then_body,
                else_body,
                ..
            } => {
                apply_mma_guard_tail(then_body, mma_label, cond_var);
                apply_mma_guard_tail(else_body, mma_label, cond_var);
            }
            BlockStmt::UniformFor { body, .. } => apply_mma_guard_tail(body, mma_label, cond_var),
            _ => {}
        }
    }
}

fn apply_loop_unroll(stmts: &mut [BlockStmt], loop_var: &str, factor: u32) {
    for stmt in stmts {
        match stmt {
            BlockStmt::UniformFor {
                var, unroll, body, ..
            } => {
                if var == loop_var {
                    *unroll = Some(factor);
                }
                apply_loop_unroll(body, loop_var, factor);
            }
            BlockStmt::LaneFor {
                var, unroll, body, ..
            } => {
                if var == loop_var {
                    *unroll = Some(factor);
                }
                apply_loop_unroll_lane(body, loop_var, factor);
            }
            BlockStmt::UniformIf {
                then_body,
                else_body,
                ..
            } => {
                apply_loop_unroll(then_body, loop_var, factor);
                apply_loop_unroll(else_body, loop_var, factor);
            }
            BlockStmt::LanePredicated { body, .. } => {
                apply_loop_unroll_lane(body, loop_var, factor);
            }
            BlockStmt::LaneIf {
                then_body,
                else_body,
                ..
            } => {
                apply_loop_unroll_lane(then_body, loop_var, factor);
                apply_loop_unroll_lane(else_body, loop_var, factor);
            }
            BlockStmt::MmaTile(mma) => {
                apply_loop_unroll(&mut mma.fast_body, loop_var, factor);
                if let MmaTailGuard::UniformGuarded { tail_fallback, .. } = &mut mma.tail_guard {
                    apply_loop_unroll(tail_fallback, loop_var, factor);
                }
            }
            _ => {}
        }
    }
}

fn apply_loop_unroll_lane(stmts: &mut [LaneStmt], loop_var: &str, factor: u32) {
    for stmt in stmts {
        match stmt {
            LaneStmt::For {
                var, unroll, body, ..
            } => {
                if var == loop_var {
                    *unroll = Some(factor);
                }
                apply_loop_unroll_lane(body, loop_var, factor);
            }
            LaneStmt::If {
                then_body,
                else_body,
                ..
            } => {
                apply_loop_unroll_lane(then_body, loop_var, factor);
                apply_loop_unroll_lane(else_body, loop_var, factor);
            }
            _ => {}
        }
    }
}

fn bind_axis_in_expr(expr: &mut BlockExpr, axis: &str, builtin: BlockBuiltin) {
    match expr {
        BlockExpr::Var(name) if name == axis => {
            *expr = BlockExpr::Builtin(builtin);
        }
        BlockExpr::Unary { expr: inner, .. }
        | BlockExpr::Cast { expr: inner, .. }
        | BlockExpr::CodecConvert { expr: inner, .. }
        | BlockExpr::WarpReduce { value: inner, .. } => {
            bind_axis_in_expr(inner, axis, builtin);
        }
        BlockExpr::Binary { lhs, rhs, .. }
        | BlockExpr::WarpShuffleXor {
            value: lhs,
            mask: rhs,
        } => {
            bind_axis_in_expr(lhs, axis, builtin);
            bind_axis_in_expr(rhs, axis, builtin);
        }
        BlockExpr::Fma { a, b, c }
        | BlockExpr::Dot4I8 { a, b, acc: c }
        | BlockExpr::Select {
            cond: a,
            then_val: b,
            else_val: c,
        } => {
            bind_axis_in_expr(a, axis, builtin);
            bind_axis_in_expr(b, axis, builtin);
            bind_axis_in_expr(c, axis, builtin);
        }
        BlockExpr::Load { index, .. } => {
            bind_axis_in_expr(index, axis, builtin);
        }
        BlockExpr::VecLoad(op) => {
            bind_axis_in_expr(&mut op.index, axis, builtin);
            if let Some(v) = &mut op.value {
                bind_axis_in_expr(v, axis, builtin);
            }
        }
        BlockExpr::VecExtract { vec, .. } => {
            bind_axis_in_expr(vec, axis, builtin);
        }
        BlockExpr::QuantRead(q) => {
            bind_axis_in_expr(&mut q.data_base, axis, builtin);
            bind_axis_in_expr(&mut q.scale_base, axis, builtin);
            bind_axis_in_expr(&mut q.block_index, axis, builtin);
            bind_axis_in_expr(&mut q.n_blocks, axis, builtin);
            bind_axis_in_expr(&mut q.elem_in_block, axis, builtin);
            if let Some(os) = &mut q.outer_scale {
                bind_axis_in_expr(os, axis, builtin);
            }
        }
        _ => {}
    }
}

fn bind_axis_in_block_stmts(stmts: &mut [BlockStmt], axis: &str, builtin: BlockBuiltin) {
    for stmt in stmts {
        match stmt {
            BlockStmt::Let { name, expr, .. } => {
                if name == axis {
                    *expr = BlockExpr::Builtin(builtin);
                } else {
                    bind_axis_in_expr(expr, axis, builtin);
                }
            }
            BlockStmt::Assign { expr, .. } => bind_axis_in_expr(expr, axis, builtin),
            BlockStmt::Store { index, value, .. } | BlockStmt::AtomicRmw { index, value, .. } => {
                bind_axis_in_expr(index, axis, builtin);
                bind_axis_in_expr(value, axis, builtin);
            }
            BlockStmt::VecStore(op) => {
                bind_axis_in_expr(&mut op.index, axis, builtin);
                if let Some(v) = &mut op.value {
                    bind_axis_in_expr(v, axis, builtin);
                }
            }
            BlockStmt::UniformIf {
                cond,
                then_body,
                else_body,
            } => {
                bind_axis_in_expr(cond, axis, builtin);
                bind_axis_in_block_stmts(then_body, axis, builtin);
                bind_axis_in_block_stmts(else_body, axis, builtin);
            }
            BlockStmt::UniformFor {
                start, end, body, ..
            } => {
                bind_axis_in_expr(start, axis, builtin);
                bind_axis_in_expr(end, axis, builtin);
                bind_axis_in_block_stmts(body, axis, builtin);
            }
            BlockStmt::UniformEarlyReturn { cond } => bind_axis_in_expr(cond, axis, builtin),
            BlockStmt::LanePredicated { cond, body } => {
                bind_axis_in_expr(cond, axis, builtin);
                bind_axis_in_lane_stmts(body, axis, builtin);
            }
            BlockStmt::LaneIf {
                cond,
                then_body,
                else_body,
            } => {
                bind_axis_in_expr(cond, axis, builtin);
                bind_axis_in_lane_stmts(then_body, axis, builtin);
                bind_axis_in_lane_stmts(else_body, axis, builtin);
            }
            BlockStmt::LaneFor {
                start, end, body, ..
            } => {
                bind_axis_in_expr(start, axis, builtin);
                bind_axis_in_expr(end, axis, builtin);
                bind_axis_in_lane_stmts(body, axis, builtin);
            }
            BlockStmt::BlockReduce { value, .. } => bind_axis_in_expr(value, axis, builtin),
            BlockStmt::AsyncCopy(AsyncCopyOp::Copy {
                dst_index,
                src_index,
                ..
            }) => {
                bind_axis_in_expr(dst_index, axis, builtin);
                bind_axis_in_expr(src_index, axis, builtin);
            }
            BlockStmt::MmaTile(mma) => {
                bind_axis_in_block_stmts(&mut mma.fast_body, axis, builtin);
                if let MmaTailGuard::UniformGuarded {
                    guard_cond,
                    tail_fallback,
                } = &mut mma.tail_guard
                {
                    bind_axis_in_expr(guard_cond, axis, builtin);
                    bind_axis_in_block_stmts(tail_fallback, axis, builtin);
                }
            }
            _ => {}
        }
    }
}

fn bind_axis_in_lane_stmts(stmts: &mut [LaneStmt], axis: &str, builtin: BlockBuiltin) {
    for stmt in stmts {
        match stmt {
            LaneStmt::Let { name, expr, .. } => {
                if name == axis {
                    *expr = BlockExpr::Builtin(builtin);
                } else {
                    bind_axis_in_expr(expr, axis, builtin);
                }
            }
            LaneStmt::Assign { expr, .. } => bind_axis_in_expr(expr, axis, builtin),
            LaneStmt::Store { index, value, .. } | LaneStmt::AtomicRmw { index, value, .. } => {
                bind_axis_in_expr(index, axis, builtin);
                bind_axis_in_expr(value, axis, builtin);
            }
            LaneStmt::VecStore(op) => {
                bind_axis_in_expr(&mut op.index, axis, builtin);
                if let Some(v) = &mut op.value {
                    bind_axis_in_expr(v, axis, builtin);
                }
            }
            LaneStmt::If {
                cond,
                then_body,
                else_body,
            }
            | LaneStmt::ComptimeIf {
                cond,
                then_body,
                else_body,
            } => {
                bind_axis_in_expr(cond, axis, builtin);
                bind_axis_in_lane_stmts(then_body, axis, builtin);
                bind_axis_in_lane_stmts(else_body, axis, builtin);
            }
            LaneStmt::For {
                start, end, body, ..
            }
            | LaneStmt::ComptimeFor {
                start, end, body, ..
            } => {
                bind_axis_in_expr(start, axis, builtin);
                bind_axis_in_expr(end, axis, builtin);
                bind_axis_in_lane_stmts(body, axis, builtin);
            }
            LaneStmt::LocalArray { .. } | LaneStmt::Comment(_) => {}
        }
    }
}

fn program_entry_symbol(program: &KernelProgram) -> &str {
    if let Some(entry) = &program.entry_symbol
        && !entry.trim().is_empty()
    {
        return entry;
    }
    match &program.body {
        KernelBody::Custom(c) => &c.op_name,
        _ => &program.name,
    }
}

pub(crate) fn launch_from_program(program: &KernelProgram) -> LaunchGeometry {
    let sched = &program.schedule;
    let cluster_size = match sched.reduce_scope {
        ReduceScope::Cluster { size } => size,
        _ => 0,
    };
    let default_grid = match &program.body {
        KernelBody::AttentionDesc(a) if a.op == AttentionOp::SplitkReduce => {
            [a.num_q_heads as u32, 1, 1]
        }
        KernelBody::AttentionDesc(a) if a.op == AttentionOp::QkNormKvAppend => {
            [(a.num_q_heads + a.num_kv_heads) as u32, 1, 1]
        }
        KernelBody::AttentionDesc(a) if a.op == AttentionOp::DsaKvAppend => {
            if a.kv_enc == QuantEncoding::Nvfp4 {
                [1, 2, 1]
            } else {
                [(a.head_dim as u32).div_ceil(256).max(1), 1, 1]
            }
        }
        KernelBody::AttentionDesc(a) if a.op == AttentionOp::GqaAttn => {
            [a.num_kv_heads as u32, 1, 1]
        }
        KernelBody::AttentionDesc(a)
            if matches!(
                a.op,
                AttentionOp::GqaAttnSink
                    | AttentionOp::RopeInterleavedPartial
                    | AttentionOp::SparseKvAttnSink
            ) =>
        {
            [a.num_q_heads as u32, 1, 1]
        }
        KernelBody::AttentionDesc(a) if a.op == AttentionOp::GqaSplitk => {
            [a.num_kv_heads as u32, 1, a.num_splits as u32]
        }
        KernelBody::TiledGemmDesc(g) if g.is_u32_bf16() && g.bm <= 4 && g.bn <= 8 => [
            u32::try_from(g.n.div_ceil(4)).unwrap_or(1).max(1),
            u32::try_from(g.m.div_ceil(2)).unwrap_or(1).max(1),
            1,
        ],
        KernelBody::TiledGemmDesc(g) if g.is_strided_io() && g.bm <= 8 => {
            [u32::try_from(g.n.div_ceil(4)).unwrap_or(1).max(1), 1, 1]
        }
        KernelBody::MoeDesc(m) if m.op == MoeOp::ExpertGateUp => [
            u32::try_from(m.intermediate_dim.div_ceil(4))
                .unwrap_or(1)
                .max(1),
            u32::try_from(m.top_k).unwrap_or(1).max(1),
            1,
        ],
        KernelBody::MoeDesc(m) if m.op == MoeOp::ExpertDownCombine => [
            u32::try_from(m.hidden_dim.div_ceil(4)).unwrap_or(1).max(1),
            1,
            1,
        ],
        KernelBody::BlockKernel(bk) => {
            if let Some(spec) = bk.scalar_source() {
                let min_threads = if sched.reduce_scope == ReduceScope::Warp {
                    32
                } else {
                    16
                };
                spec.default_grid_with_reduce(
                    sched.block_threads.max(min_threads),
                    sched.reduce_scope,
                )
            } else {
                bk.launch.default_grid
            }
        }
        _ => [1, 1, 1],
    };
    let block_threads = match &program.body {
        KernelBody::MoeDesc(m)
            if matches!(
                m.op,
                MoeOp::ExpertGateUp | MoeOp::ExpertDownCombine | MoeOp::ExpertW1Act
            ) =>
        {
            128
        }
        KernelBody::BlockKernel(bk)
            if bk.scalar_source().is_some() && sched.reduce_scope != ReduceScope::Warp =>
        {
            sched.block_threads.max(16)
        }
        _ => sched.block_threads.max(32),
    };
    LaunchGeometry {
        block_dim: [block_threads, 1, 1],
        default_grid,
        min_blocks_per_sm: sched.occupancy.min_blocks_per_sm,
        cluster_size: u32::from(cluster_size),
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use super::*;
    #[cfg(all(
        feature = "backend-cuda",
        feature = "backend-keel",
        feature = "backend-metal",
        feature = "backend-vulkan"
    ))]
    use crate::dsl::{
        PdlPolicy, canonical_core_programs,
        emit_block_cuda::emit_block_kernel_cuda,
        emit_block_keel::emit_block_kernel_keel,
        emit_block_metal::emit_block_kernel_metal,
        emit_block_vulkan::emit_block_kernel_vulkan,
        lowered_verifier::{LoweredBackend, verify_lowered_source},
    };

    #[cfg(all(
        feature = "backend-cuda",
        feature = "backend-keel",
        feature = "backend-metal",
        feature = "backend-vulkan"
    ))]
    #[test]
    fn all_22_canonical_kernels_lower_verify_and_emit_all_4_backends() {
        let progs = canonical_core_programs();
        let mut lowered_names = Vec::new();

        for prog in &progs {
            if let Some(res) = try_lower_to_block_ir(prog) {
                let (kernel, report) = res
                    .unwrap_or_else(|e| panic!("BlockIr passes failed for `{}`: {e:#}", prog.name));
                assert_eq!(report.verified_backends.len(), 4);
                lowered_names.push(kernel.name.clone());

                // 1. CUDA printer + static lowered verifier
                let mut cu = String::new();
                emit_block_kernel_cuda(&mut cu, &kernel, false, false);
                assert!(cu.contains(&format!("void {}(", kernel.name)));
                let cu_rep = verify_lowered_source(LoweredBackend::Cuda, &kernel.name, &cu);
                assert!(
                    cu_rep.passed,
                    "CUDA lowered verifier failed for `{}`: {:?}",
                    kernel.name, cu_rep.hazards
                );

                // 2. Metal printer + static lowered verifier
                let mut msl = String::new();
                emit_block_kernel_metal(&mut msl, &kernel);
                assert!(msl.contains(&format!("kernel void {}(", kernel.name)));
                let msl_rep = verify_lowered_source(LoweredBackend::Metal, &kernel.name, &msl);
                assert!(
                    msl_rep.passed,
                    "Metal lowered verifier failed for `{}`: {:?}",
                    kernel.name, msl_rep.hazards
                );

                // 3. Vulkan printer + static lowered verifier
                let mut vk = String::new();
                emit_block_kernel_vulkan(&mut vk, &kernel);
                assert!(vk.contains("#version 460"));
                let vk_rep = verify_lowered_source(LoweredBackend::Vulkan, &kernel.name, &vk);
                assert!(
                    vk_rep.passed,
                    "Vulkan lowered verifier failed for `{}`: {:?}",
                    kernel.name, vk_rep.hazards
                );

                // 4. Keel IR textual emitter (kernel + uniform 5-arg grid-loop thunk)
                let keel = emit_block_kernel_keel(&kernel, &report);
                assert!(
                    keel.contains(&format!("func @{}(", kernel.name)),
                    "Keel IR missing function header for `{}`",
                    kernel.name
                );
                assert!(
                    keel.contains(&format!("func @{}_thunk(", kernel.name)),
                    "Keel IR missing grid-loop thunk for `{}`",
                    kernel.name
                );
            }
        }

        assert_eq!(lowered_names.len(), BLOCK_IR_CANONICAL_KERNEL_NAMES.len());
        for expected in BLOCK_IR_CANONICAL_KERNEL_NAMES {
            assert!(
                lowered_names.iter().any(|n| n == expected),
                "expected canonical BlockIr kernel `{expected}` was not lowered"
            );
        }
    }

    #[cfg(all(
        feature = "backend-cuda",
        feature = "backend-keel",
        feature = "backend-metal",
        feature = "backend-vulkan"
    ))]
    #[test]
    fn phase2b_mistral5_simt_kernels_lower_verify_and_emit_all_4_backends() {
        let expected = [
            "ml5_dsa_kv_append",
            "ml5_dsa_kv_append_nvfp4",
            "ml5_dsa_idx_k_norm_append_int4",
            "ml5_gemv_bf16",
            "ml5_gemv_bf16_f32",
            "ml5_gemv_mxfp8",
            "ml5_gemv_mxfp8_f32",
            "ml5_gemv_int8",
            "ml5_gemv_int8_f32",
        ];
        let progs = crate::dsl::stdlib::mistral5_suite_programs();
        let mut count = 0usize;
        for name in expected {
            let prog = progs
                .iter()
                .find(|p| p.name == name)
                .unwrap_or_else(|| panic!("missing mistral5 kernel `{name}`"));
            let (kernel, report) = try_lower_to_block_ir(prog)
                .unwrap_or_else(|| panic!("expected `{name}` to lower via BlockIr Phase 2B"))
                .unwrap_or_else(|e| panic!("BlockIr passes failed for `{name}`: {e:#}"));
            assert_eq!(report.verified_backends.len(), 4);

            let mut cu = String::new();
            emit_block_kernel_cuda(&mut cu, &kernel, false, false);
            assert!(verify_lowered_source(LoweredBackend::Cuda, name, &cu).passed);

            let mut msl = String::new();
            emit_block_kernel_metal(&mut msl, &kernel);
            assert!(verify_lowered_source(LoweredBackend::Metal, name, &msl).passed);

            let mut vk = String::new();
            emit_block_kernel_vulkan(&mut vk, &kernel);
            assert!(verify_lowered_source(LoweredBackend::Vulkan, name, &vk).passed);
            if name != "ml5_dsa_kv_append" {
                assert!(
                    vk.contains("GL_KHR_shader_subgroup_basic"),
                    "expected Vulkan subgroup extension in `{name}`"
                );
            }

            let keel = emit_block_kernel_keel(&kernel, &report);
            assert!(keel.contains(&format!("func @{name}_thunk(")));
            count += 1;
        }
        assert_eq!(count, expected.len());
    }

    #[cfg(all(
        feature = "backend-cuda",
        feature = "backend-keel",
        feature = "backend-metal",
        feature = "backend-vulkan"
    ))]
    #[test]
    fn mma_tile_uniform_guarded_emits_both_fast_and_fallback_branches_all_4_backends() {
        use crate::dsl::{
            ArgRole, KernelArgSpec, MemLayout, MmaSourceKind, MmaTileOp,
            abi::{KernelAbi, KernelAbiParam, ScalarParam},
        };

        let mut kernel = BlockKernel {
            name: "mma_guarded_demo".to_owned(),
            abi: KernelAbi {
                params: vec![
                    KernelAbiParam::Buffer(KernelArgSpec {
                        name: "a".to_owned(),
                        role: ArgRole::ReadOnlyWeight,
                        encoding: QuantEncoding::Bf16,
                        read_only: true,
                        layout: MemLayout::RowMajor,
                        shape: None,
                    }),
                    KernelAbiParam::Buffer(KernelArgSpec {
                        name: "b".to_owned(),
                        role: ArgRole::ReadOnlyWeight,
                        encoding: QuantEncoding::Bf16,
                        read_only: true,
                        layout: MemLayout::RowMajor,
                        shape: None,
                    }),
                    KernelAbiParam::Scalar(ScalarParam::new("rem_k", QuantEncoding::U32)),
                ],
            },
            launch: LaunchGeometry::default(),
            pdl: PdlPolicy::default(),
            pdl_readonly_buffers: BTreeSet::new(),
            shared_allocs: Vec::new(),
            body: vec![BlockStmt::MmaTile(MmaTileOp {
                label: "qk_mma".to_owned(),
                m: 16,
                n: 16,
                k: 64,
                a_src: MmaSourceKind::DeviceTensor,
                b_src: MmaSourceKind::DeviceTensor,
                a_buf: "a".to_owned(),
                b_buf: "b".to_owned(),
                in_dynamic_loop: true,
                compute: None,
                fast_body: vec![BlockStmt::Comment("tensor_core_fast_path".to_owned())],
                tail_guard: MmaTailGuard::UniformGuarded {
                    guard_cond: BlockExpr::var("rem_k")
                        .bin(BlockBinaryOp::Ge, BlockExpr::u32_lit(64)),
                    tail_fallback: vec![BlockStmt::Comment("scalar_tail_path".to_owned())],
                },
            })],
            grid_exprs: None,
            scalar_source: None,
        };

        let report = run_block_passes(&mut kernel).expect("UniformGuarded MmaTile must pass");
        assert_eq!(report.checked_mma_ops, 1);

        let mut cu = String::new();
        emit_block_kernel_cuda(&mut cu, &kernel, false, false);
        assert!(cu.contains("if ((rem_k >= 64u)) {"));
        assert!(cu.contains("tensor_core_fast_path"));
        assert!(cu.contains("} else {"));
        assert!(cu.contains("scalar_tail_path"));

        let mut msl = String::new();
        emit_block_kernel_metal(&mut msl, &kernel);
        assert!(msl.contains("if ((p.rem_k >= 64u)) {"));
        assert!(msl.contains("tensor_core_fast_path"));
        assert!(msl.contains("} else {"));
        assert!(msl.contains("scalar_tail_path"));

        let mut vk = String::new();
        emit_block_kernel_vulkan(&mut vk, &kernel);
        assert!(vk.contains("if ((pc.rem_k >= 64u)) {"));
        assert!(vk.contains("tensor_core_fast_path"));
        assert!(vk.contains("} else {"));
        assert!(vk.contains("scalar_tail_path"));

        let keel = emit_block_kernel_keel(&kernel, &report);
        assert!(keel.contains("brif "));
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "Tests .lam parse/print round-trip and Pass 1-4 verification of all 6 schedule transforms."
    )]
    fn schedule_transforms_parse_print_roundtrip_and_apply_cleanly() {
        use crate::{
            dsl::{
                ArgRole, BlockKernel, KernelArgSpec, LaunchGeometry, MemLayout, MemSpace,
                MmaSourceKind, MmaTailGuard, MmaTileOp, PdlPolicy, QuantEncoding, ScalarType,
                ScheduleTransform, StageCopyKind, VectorizeProofHint,
                abi::{KernelAbi, KernelAbiParam, ScalarParam},
            },
            lang::{format_lam, parse_lam_single},
        };

        // 1. Parse/print round-trip of all 6 Exo-style schedule transforms inside `schedule { ... }`
        let lam_src = r"kernel sched_demo(
    act x: bf16,
    weight w: bf16,
    out out: bf16,
    param rows: i32,
    param eps: f32,
) {
    reduce_rows r in 0..rows, c in 0..1024 {
        let xv = x[r, c];
        let inv = rsqrt(mean(xv * xv) + eps);
        out[r, c] = xv * inv * w[c];
    }
    schedule {
        threads: 128,
        rows_per_warp: 1,
        tile: (16, 32, 64),
        split_k: 1,
        vec_bytes: 16,
        unroll: 4,
        load: cp_async,
        stages: 2,
        preload: 0,
        reduce: block,
        mma: none,
        tile(16, 32, 64);
        stage_to(shared, x, copy = cp_async, stages = 2, swizzle = xor_128b);
        vectorize(x, width = 8, proof = static_multiple(16));
        guard_tail(mma_qk, is_full_tile);
        unroll(k, 4);
        bind(m, block_x);
    }
}
";
        let prog = parse_lam_single(lam_src).expect("parse kernel with schedule transforms");
        assert_eq!(prog.schedule.transforms.len(), 6);
        let printed = format_lam(&prog);
        let reparsed = parse_lam_single(&printed).expect("reparse printed schedule transforms");
        assert_eq!(
            prog, reparsed,
            "schedule transforms must round-trip losslessly"
        );
        assert_eq!(
            format_lam(&reparsed),
            printed,
            "schedule transforms formatter must be idempotent"
        );

        // 2. Positive apply_schedule_transforms: Tile + StageTo (fits SMEM) + Vectorize (proven) + GuardTail (uniform) + Unroll + Bind
        let abi = KernelAbi {
            params: vec![
                KernelAbiParam::Buffer(KernelArgSpec {
                    name: "x".to_owned(),
                    role: ArgRole::ReadOnlyWeight,
                    encoding: QuantEncoding::Bf16,
                    read_only: true,
                    layout: MemLayout::RowMajor,
                    shape: None,
                }),
                KernelAbiParam::Scalar(ScalarParam::new("n_tiles", QuantEncoding::U32)),
            ],
        };
        let mut kernel = BlockKernel {
            name: "exo_good".to_owned(),
            abi,
            launch: LaunchGeometry {
                block_dim: [128, 1, 1],
                default_grid: [1, 1, 1],
                min_blocks_per_sm: 2,
                cluster_size: 0,
            },
            pdl: PdlPolicy::default(),
            pdl_readonly_buffers: BTreeSet::new(),
            shared_allocs: Vec::new(),
            body: vec![
                BlockStmt::Let {
                    name: "row".to_owned(),
                    ty: BlockType::scalar(ScalarType::U32),
                    expr: BlockExpr::u32_lit(0),
                },
                BlockStmt::Let {
                    name: "is_full".to_owned(),
                    ty: BlockType::scalar(ScalarType::Bool),
                    expr: BlockExpr::Binary {
                        op: BlockBinaryOp::Lt,
                        lhs: Box::new(BlockExpr::Var("row".to_owned())),
                        rhs: Box::new(BlockExpr::Var("n_tiles".to_owned())),
                    },
                },
                BlockStmt::UniformFor {
                    var: "k".to_owned(),
                    ty: ScalarType::U32,
                    start: BlockExpr::u32_lit(0),
                    end: BlockExpr::Var("n_tiles".to_owned()),
                    step: crate::dsl::block_ir::ForStep::Add(BlockExpr::u32_lit(1)),
                    unroll: None,
                    body: vec![
                        BlockStmt::Let {
                            name: "xv".to_owned(),
                            ty: BlockType::Vector {
                                elem: ScalarType::Bf16,
                                lanes: 4,
                            },
                            expr: BlockExpr::VecLoad(Box::new(VecLoadStore {
                                label: "x_load".to_owned(),
                                space: MemSpace::Global,
                                buf: "x".to_owned(),
                                elem_ty: ScalarType::Bf16,
                                lanes: 4,
                                index: BlockExpr::Binary {
                                    op: BlockBinaryOp::Mul,
                                    lhs: Box::new(BlockExpr::Builtin(BlockBuiltin::ThreadIdxX)),
                                    rhs: Box::new(BlockExpr::u32_lit(8)),
                                },
                                value: None,
                                align: AlignProof::StaticMultiple(8),
                            })),
                        },
                        BlockStmt::MmaTile(MmaTileOp {
                            label: "mma_qk".to_owned(),
                            m: 8,
                            n: 8,
                            k: 8,
                            a_src: MmaSourceKind::SharedTile,
                            b_src: MmaSourceKind::DeviceTensor,
                            a_buf: "stage_x".to_owned(),
                            b_buf: "x".to_owned(),
                            in_dynamic_loop: true,
                            compute: None,
                            fast_body: Vec::new(),
                            tail_guard: MmaTailGuard::StaticallyFull,
                        }),
                    ],
                },
            ],
            grid_exprs: None,
            scalar_source: None,
        };
        let transforms = vec![
            ScheduleTransform::Bind {
                axis: "row".to_owned(),
                dim: BindAxis::BlockX,
            },
            ScheduleTransform::Tile {
                m: 16,
                n: 16,
                k: 32,
            },
            ScheduleTransform::StageTo {
                space: MemSpace::Shared,
                buf: "x".to_owned(),
                copy: StageCopyKind::CpAsync,
                stages: 2,
                swizzle: TiledGemmSwizzle::Xor128B,
            },
            ScheduleTransform::Vectorize {
                buf: "x".to_owned(),
                width: 8,
                proof: VectorizeProofHint::StaticMultiple(16),
            },
            ScheduleTransform::GuardTail {
                mma_label: "mma_qk".to_owned(),
                cond_var: "is_full".to_owned(),
            },
            ScheduleTransform::Unroll {
                loop_var: "k".to_owned(),
                factor: 4,
            },
        ];
        let report = apply_schedule_transforms(&mut kernel, &transforms)
            .expect("sound schedule transforms must pass Passes 1-4");
        assert!(report.checked_mma_ops >= 1);
        assert!(report.checked_vec_accesses >= 2);
        assert!(report.shared_bytes_total > 0);
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "Exercises negative Pass 1, Pass 3, and Pass 4 rejections of unsound schedule transforms."
    )]
    fn negative_unsound_schedule_transforms_are_rejected_by_passes_1_to_4() {
        use crate::dsl::{
            ArgRole, BlockKernel, KernelArgSpec, LaunchGeometry, MemLayout, MemSpace,
            MmaSourceKind, MmaTailGuard, MmaTileOp, PdlPolicy, QuantEncoding, ScalarType,
            ScheduleTransform, StageCopyKind, VectorizeProofHint,
            abi::{KernelAbi, KernelAbiParam},
        };

        let base_kernel = || BlockKernel {
            name: "exo_bad".to_owned(),
            abi: KernelAbi {
                params: vec![KernelAbiParam::Buffer(KernelArgSpec {
                    name: "x".to_owned(),
                    role: ArgRole::ReadOnlyWeight,
                    encoding: QuantEncoding::Bf16,
                    read_only: true,
                    layout: MemLayout::RowMajor,
                    shape: None,
                })],
            },
            launch: LaunchGeometry {
                block_dim: [128, 1, 1],
                default_grid: [1, 1, 1],
                min_blocks_per_sm: 2,
                cluster_size: 0,
            },
            pdl: PdlPolicy::default(),
            pdl_readonly_buffers: BTreeSet::new(),
            shared_allocs: Vec::new(),
            body: vec![
                BlockStmt::Let {
                    name: "lane_cond".to_owned(),
                    ty: BlockType::scalar(ScalarType::Bool),
                    expr: BlockExpr::Binary {
                        op: BlockBinaryOp::Lt,
                        lhs: Box::new(BlockExpr::Builtin(BlockBuiltin::ThreadIdxX)),
                        rhs: Box::new(BlockExpr::u32_lit(64)),
                    },
                },
                BlockStmt::MmaTile(MmaTileOp {
                    label: "mma_0".to_owned(),
                    m: 16,
                    n: 16,
                    k: 16,
                    a_src: MmaSourceKind::DeviceTensor,
                    b_src: MmaSourceKind::DeviceTensor,
                    a_buf: "x".to_owned(),
                    b_buf: "x".to_owned(),
                    in_dynamic_loop: true,
                    compute: None,
                    fast_body: Vec::new(),
                    tail_guard: MmaTailGuard::StaticallyFull,
                }),
            ],
            grid_exprs: None,
            scalar_source: None,
        };

        // Negative 1: StageTo exceeding Metal 32 KiB SMEM budget (Pass 4 rejects)
        let mut k_smem = base_kernel();
        k_smem.body.clear();
        let err_smem = apply_schedule_transforms(
            &mut k_smem,
            &[
                ScheduleTransform::Tile {
                    m: 128,
                    n: 128,
                    k: 128,
                },
                ScheduleTransform::StageTo {
                    space: MemSpace::Shared,
                    buf: "x".to_owned(),
                    copy: StageCopyKind::Sync,
                    stages: 4,
                    swizzle: TiledGemmSwizzle::None,
                },
            ],
        )
        .expect_err("StageTo exceeding SMEM budget must be rejected by Pass 4");
        assert!(
            matches!(err_smem, BlockPassError::SmemCapacityExceeded { .. }),
            "expected SmemCapacityExceeded, got {err_smem:?}"
        );

        // Negative 2: Vectorize violating alignment proof (Pass 3 rejects)
        let mut k_vec = base_kernel();
        k_vec.body.clear();
        let err_vec = apply_schedule_transforms(
            &mut k_vec,
            &[ScheduleTransform::Vectorize {
                buf: "x".to_owned(),
                width: 8,
                proof: VectorizeProofHint::StaticMultiple(16),
            }],
        )
        .expect_err("Vectorize on unprovable ThreadIdxX index must be rejected by Pass 3");
        assert!(
            matches!(err_vec, BlockPassError::AlignmentProofFailed { .. }),
            "expected AlignmentProofFailed, got {err_vec:?}"
        );

        // Negative 3: GuardTail with non-uniform ThreadIdx condition (Pass 1 rejects)
        let mut k_guard = base_kernel();
        let err_guard = apply_schedule_transforms(
            &mut k_guard,
            &[ScheduleTransform::GuardTail {
                mma_label: "mma_0".to_owned(),
                cond_var: "lane_cond".to_owned(),
            }],
        )
        .expect_err("GuardTail with LaneVarying condition must be rejected by Pass 1");
        assert!(
            matches!(err_guard, BlockPassError::NonUniformControlFlow { .. }),
            "expected NonUniformControlFlow, got {err_guard:?}"
        );
    }
}
