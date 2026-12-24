//! Declarative Laminar Kernels -> 4-Pass Verified [`BlockKernel`].
//!
//! Lowers `ScalarKernel` (`map` / `reduce_rows` / `for`) and canonical `stdlib/core/mod.lam`
//! kernels into Laminar's typed mid-level `BlockIr`, verifying every kernel through all four
//! deterministic passes ([`run_block_passes`]) before handing off to thin backend printers
//! (CUDA, Metal, Vulkan GLSL 4.60, Keel SSA IR) and `eval_block_ir` (`f32` CPU / `FP64` oracle).

use crate::dsl::{
    abi::{KernelAbi, KernelAbiParam},
    attention_ir::{AttentionBatchMode, AttentionOp, QkNormKind},
    block_dsl::{
        assign, bdim_x, bid_x, bid_y, block_reduce_max, block_reduce_sum, early_return_if, f32_lit,
        fma, grid_stride_for, i32_lit, l_add_assign, l_assign, l_fma_assign, l_for, l_for_u32,
        l_for_u32_unroll, l_if, l_let_bool, l_let_f32, l_let_i32, l_let_u8, l_let_u32, l_let_u64,
        l_local_array, l_store_bf16, l_store_bf16_raw, l_store_f32, l_store_i32, l_store_local,
        l_store_shared_f32, l_store_shared_i32, l_store_shared_u32, l_store_u8, l_store_u32,
        l_when, lane_for, lane_pred, let_f32, let_i32, let_u32, let_u64, load_bf16, load_bf16_raw,
        load_f32, load_local_f32, load_local_u8, load_shared_f32, load_shared_i32, load_shared_u32,
        load_u32, mk_kernel, select, store_shared_f32, store_shared_u32, sync_cta, tid_x, u32_lit,
        u64_lit, uniform_for_shr, uniform_for_u32, uniform_if, uniform_when, var,
    },
    block_ir::{
        AlignProof, AsyncCopyOp, BlockBinaryOp, BlockBuiltin, BlockExpr, BlockKernel,
        BlockQuantAccess, BlockStmt, BlockType, ForStep, LaneStmt, LaunchGeometry, MemSpace,
        MmaTailGuard, PdlOp, QuantDecodeMode, ScalarType, SharedAlloc, SyncOp, VecLoadStore,
    },
    block_passes::{BlockPassError, BlockPassReport, run_block_passes},
    dflash_ir::{DflashOp, DflashSpec},
    memory_model::AccessScope,
    moe_ir::{MoeBatchMode, MoeOp, MoeRouterMode, MoeSpec, MoeWeightEnc},
    schedule::{BindAxis, ReduceScope, ScheduleTransform, StageCopyKind, VectorizeProofHint},
    spec::{KernelBody, KernelProgram, QuantEncoding},
    tiled_gemm_ir::TiledGemmSwizzle,
    utility_ir::{UtilityOp, UtilitySpec},
};

/// Canonical kernel names lowered end-to-end through `BlockIr` in Phase 1 (14 kernels).
pub const BLOCK_IR_PHASE1_KERNEL_NAMES: [&str; 14] = [
    "laminar_rmsnorm_bf16",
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
    "laminar_sparse_kv_attn_sink_bf16",
    "laminar_sparse_kv_attn_sink_nvfp4",
    "laminar_indexer_score_bf16",
    "laminar_gemm_fp8_b32_ue8m0_bf16",
    "laminar_gemm_fp8_b128_bf16",
    "laminar_gemm_int4_g128_bf16",
    "laminar_quant_pack_nvfp4_b16_bf16",
    "laminar_ihc_pre_mix_bf16",
    "laminar_ihc_post_inject_bf16",
    "laminar_compressed_indexer_key_pool_f32",
    "laminar_compressed_indexer_group_score_f32",
    "laminar_attn_sigmoid_gate_bf16",
    "laminar_moe_int4_g128_gate_up_swiglu_bf16",
    "laminar_moe_int4_g128_down_combine_bf16",
    "laminar_dfly_mtp_fusion_bf16",
    "laminar_dfly_slot_scale_residual_bf16",
    "laminar_mla_sparse_kv_share_attn_sink_bf16",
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
pub const BLOCK_IR_HORIZON3_KERNEL_NAMES: [&str; 16] = [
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
];

/// All canonical `stdlib/core/mod.lam` kernels lowered end-to-end through `BlockIr`
/// (Phase 1 + Phase 2A + Wave L1 + Phase 2B + Phase 3 + Phase 4 + Horizon 2 + Horizon 3 + Frontier Ops + FWHT256 Ops + Spatial Ops).
pub const BLOCK_IR_CANONICAL_KERNEL_NAMES: &[&str] = &[
    "laminar_rmsnorm_bf16",
    "laminar_post_norm_add_rmsnorm_bf16",
    "laminar_layernorm_bf16",
    "laminar_swiglu_bf16",
    "laminar_relu2_bf16",
    "laminar_clipped_swiglu_bf16",
    "laminar_situ_bf16",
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
    "laminar_compressed_indexer_key_pool_f32",
    "laminar_compressed_indexer_group_score_f32",
    "laminar_attn_sigmoid_gate_bf16",
    "laminar_gemm_fp8_b128_bf16",
    "laminar_gemm_int4_g128_bf16",
    "laminar_moe_int4_g128_gate_up_swiglu_bf16",
    "laminar_moe_int4_g128_down_combine_bf16",
    "laminar_dfly_mtp_fusion_bf16",
    "laminar_dfly_slot_scale_residual_bf16",
    "laminar_mla_sparse_kv_share_attn_sink_bf16",
];

/// Attempts to lower `program` into a 4-pass-verified [`BlockKernel`].
///
/// Returns `None` when `program` is outside the Phase 1 vertical slice so callers can fall
/// back cleanly to existing specialized lowerers.
///
/// # Errors
/// Returns `Some(Err(..))` if a Phase 1 kernel fails any of the four `BlockIr` verification
/// passes.
#[expect(
    clippy::too_many_lines,
    reason = "Dispatches all Phase 1, Phase 2A, Wave L1, and Phase 2B declarative kernels onto BlockIr."
)]
#[must_use]
pub fn try_lower_to_block_ir(
    program: &KernelProgram,
) -> Option<anyhow::Result<(BlockKernel, BlockPassReport)>> {
    let sym = program_entry_symbol(program);
    let abi = program.kernel_abi()?;
    let launch = launch_from_program(program);

    let mut kernel = match &program.body {
        KernelBody::BlockKernel(bk) => {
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
        KernelBody::ScalarKernel(spec) => {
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
        }
        KernelBody::UtilityDesc(u) if u.params.is_empty() => match u.op {
            UtilityOp::EmbedQuant if u.out_enc == QuantEncoding::Bf16 => {
                build_embed_nvfp4_bf16(sym, abi, launch)
            }
            UtilityOp::Argmax if u.in_enc == QuantEncoding::F32 => {
                build_argmax_f32(sym, abi, launch)
            }
            UtilityOp::QuantActNvfp4 if u.in_enc == QuantEncoding::Bf16 => {
                build_quant_act_nvfp4(sym, abi, launch)
            }
            UtilityOp::QuantActFp8E4m3 if u.in_enc == QuantEncoding::Bf16 => {
                build_quant_act_fp8_e4m3(sym, abi, launch)
            }
            UtilityOp::Fwht256Bf16ToF32 => {
                super::lower_to_block_ir_frontier::build_fwht256(sym, abi, launch, false)
            }
            UtilityOp::Fwht256Bf16 => {
                super::lower_to_block_ir_frontier::build_fwht256(sym, abi, launch, true)
            }
            UtilityOp::AttnResMix if u.in_enc == QuantEncoding::Bf16 => {
                super::lower_to_block_ir_frontier::build_attn_res_mix_bf16(sym, abi, launch)
            }
            UtilityOp::MhcMix if u.in_enc == QuantEncoding::Bf16 => {
                super::lower_to_block_ir_frontier::build_mhc_mix_bf16(sym, abi, launch)
            }
            UtilityOp::Conv1dShort if u.in_enc == QuantEncoding::Bf16 => {
                super::lower_to_block_ir_frontier::build_conv1d_short_bf16(sym, abi, launch)
            }
            UtilityOp::DeltaRuleStep if u.in_enc == QuantEncoding::Bf16 => {
                super::lower_to_block_ir_frontier::build_delta_rule_step_bf16(sym, abi, launch)
            }
            UtilityOp::MhcSinkhorn if u.in_enc == QuantEncoding::F32 => {
                super::lower_to_block_ir_frontier_ext::build_mhc_sinkhorn_f32(sym, abi, launch)
            }
            UtilityOp::MhcPre if u.in_enc == QuantEncoding::Bf16 => {
                super::lower_to_block_ir_frontier_ext::build_mhc_pre_bf16(sym, abi, launch)
            }
            UtilityOp::MhcPost if u.in_enc == QuantEncoding::Bf16 => {
                super::lower_to_block_ir_frontier_ext::build_mhc_post_bf16(sym, abi, launch)
            }
            UtilityOp::GatedStreamInject if u.in_enc == QuantEncoding::Bf16 => {
                super::lower_to_block_ir_frontier_ext::build_gated_stream_inject_bf16(
                    sym, abi, launch,
                )
            }
            UtilityOp::GemmFp8B32Ue8m0 if u.in_enc == QuantEncoding::Bf16 => {
                super::lower_to_block_ir_frontier_ext::build_gemm_fp8_b32_ue8m0_bf16(
                    sym, abi, launch,
                )
            }
            UtilityOp::Mamba2Conv1dSilu if u.in_enc == QuantEncoding::Bf16 => {
                super::lower_to_block_ir_phase3::build_mamba2_conv1d_silu(sym, abi, launch)
            }
            UtilityOp::Mamba2SsdScan if u.in_enc == QuantEncoding::Bf16 => {
                super::lower_to_block_ir_phase3::build_mamba2_ssd_scan(sym, abi, launch)
            }
            UtilityOp::MambaRmsnormGated if u.in_enc == QuantEncoding::Bf16 => {
                super::lower_to_block_ir_phase3::build_mamba_rmsnorm_gated(sym, abi, launch)
            }
            UtilityOp::QuantPackNvfp4B16 if u.in_enc == QuantEncoding::Bf16 => {
                super::lower_to_block_ir_frontier_ext::build_quant_pack_nvfp4_b16_bf16(
                    sym, abi, launch,
                )
            }
            UtilityOp::EmbedWideInit
                if u.in_enc == QuantEncoding::Bf16 && u.out_enc == QuantEncoding::F32 =>
            {
                super::lower_to_block_ir_phase4::build_embed_wide_init(sym, abi, launch)
            }
            UtilityOp::QuantActInt8 if u.in_enc == QuantEncoding::Bf16 => {
                super::lower_to_block_ir_phase4::build_quant_act_int8(sym, abi, launch)
            }
            UtilityOp::TopkF32I32
                if u.in_enc == QuantEncoding::F32 && u.out_enc == QuantEncoding::I32 =>
            {
                super::lower_to_block_ir_phase4::build_topk_f32_i32(sym, abi, launch)
            }
            _ => return None,
        },
        KernelBody::DflashDesc(d) if d.params.is_empty() => match d.op {
            DflashOp::ConvApply if d.act_enc == QuantEncoding::Bf16 => {
                build_dflash_conv_apply(sym, abi, launch)
            }
            DflashOp::PackTaps if d.act_enc == QuantEncoding::Bf16 => {
                build_dflash_pack_taps(sym, abi, launch, d)
            }
            DflashOp::SelectorScore
                if d.act_enc == QuantEncoding::Bf16 && d.logits_enc == QuantEncoding::F32 =>
            {
                build_dflash_selector_score(sym, abi, launch, d)
            }
            DflashOp::TopkVocab if d.logits_enc == QuantEncoding::F32 => {
                build_dflash_topk_vocab(sym, abi, launch)
            }
            DflashOp::SampleTopkpVerify if d.logits_enc == QuantEncoding::F32 => {
                super::lower_to_block_ir_phase4_sample::build_sample_topkp_verify(sym, abi, launch)
            }
            _ => return None,
        },
        KernelBody::MoeDesc(m) if m.params.is_empty() => match m.op {
            MoeOp::RouterTopK => match m.router_mode {
                MoeRouterMode::SigmoidBias => build_moe_router_sigmoid_bias(sym, abi, launch, m),
                MoeRouterMode::Softmax => build_moe_router_softmax(sym, abi, launch),
                MoeRouterMode::GroupTopk => {
                    super::lower_to_block_ir_frontier::build_moe_router_group_topk(sym, abi, launch)
                }
                MoeRouterMode::Softmax256 => return None,
            },
            MoeOp::ExpertCsrGroup => {
                super::lower_to_block_ir_phase4::build_expert_csr_group(sym, abi, launch)
            }
            MoeOp::ExpertGroup => {
                super::lower_to_block_ir_phase4::build_expert_group(sym, abi, launch)
            }
            MoeOp::ExpertW1Act
                if m.batch_mode == MoeBatchMode::TokenParallel
                    && matches!(
                        m.weight_enc,
                        MoeWeightEnc::Bf16 | MoeWeightEnc::Nvfp4 | MoeWeightEnc::Mxfp4
                    ) =>
            {
                super::lower_to_block_ir_horizon3::build_moe_expert_w1_act_horizon3(
                    sym, abi, launch, m,
                )
            }
            MoeOp::ExpertGateUp
                if m.batch_mode == MoeBatchMode::TokenParallel
                    && matches!(
                        m.weight_enc,
                        MoeWeightEnc::Bf16 | MoeWeightEnc::Nvfp4 | MoeWeightEnc::Nvfp4Pe
                    ) =>
            {
                super::lower_to_block_ir_horizon2::build_moe_expert_gate_up(sym, abi, launch, m)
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
                    && matches!(
                        m.weight_enc,
                        MoeWeightEnc::Bf16 | MoeWeightEnc::Nvfp4 | MoeWeightEnc::Nvfp4Pe
                    ) =>
            {
                super::lower_to_block_ir_horizon2::build_moe_expert_down_combine(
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
            AttentionOp::SplitkReduce => build_gqa_attn_splitk_reduce(sym, abi, launch),
            AttentionOp::QkNormKvAppend if a.kv_enc == QuantEncoding::Nvfp4 => {
                if a.qk_norm == QkNormKind::Weightless {
                    build_qk_norm_kv_append_nvfp4(
                        sym,
                        abi,
                        launch,
                        a.batch_mode == AttentionBatchMode::BatchedIndirect,
                    )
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
                super::lower_to_block_ir_phase2b::build_dflash_qk_norm_kv_append(sym, abi, launch)
            }
            AttentionOp::DsaKvAppend => {
                super::lower_to_block_ir_phase2b::build_dsa_kv_append(sym, abi, launch, a.kv_enc)
            }
            AttentionOp::DsaIdxKNormAppend => {
                super::lower_to_block_ir_phase2b::build_dsa_idx_k_norm_append(sym, abi, launch)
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
            AttentionOp::GqaAttnSink if a.kv_enc == QuantEncoding::Bf16 => {
                super::lower_to_block_ir_frontier::build_gqa_attn_sink_bf16(sym, abi, launch)
            }
            AttentionOp::RopeInterleavedPartial if a.kv_enc == QuantEncoding::Bf16 => {
                super::lower_to_block_ir_frontier_ext::build_rope_interleaved_partial_bf16(
                    sym, abi, launch,
                )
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
            AttentionOp::IndexerScore if a.kv_enc == QuantEncoding::Bf16 => {
                super::lower_to_block_ir_frontier_ext::build_indexer_score_bf16(sym, abi, launch)
            }
            AttentionOp::DsaIndexerScores => {
                super::lower_to_block_ir_phase4::build_dsa_indexer_scores(
                    sym, abi, launch, a.kv_enc,
                )
            }
            AttentionOp::DsaIndexerTopk => {
                super::lower_to_block_ir_phase4::build_dsa_indexer_topk(sym, abi, launch)
            }
            _ => return None,
        },
        KernelBody::TiledGemmDesc(g) if g.extra_params.is_empty() && g.epilogue.is_none() => {
            if g.is_u32_bf16() {
                if g.bm <= 4 && g.bn <= 8 {
                    super::lower_to_block_ir_phase2b::build_gemm_bf16_small_n(sym, abi, launch)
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
    let res = if program.schedule.transforms.is_empty() {
        run_block_passes(&mut kernel)
    } else {
        apply_schedule_transforms(&mut kernel, &program.schedule.transforms)
    };
    match res {
        Ok(report) => Some(Ok((kernel, report))),
        Err(err) => Some(Err(anyhow::Error::new(err))),
    }
}

/// Applies composable Exo-style [`ScheduleTransform`] directives directly to `kernel` and
/// immediately executes [`run_block_passes`] (Passes 1–4) so any unsound transformation
/// (e.g., SMEM budget overflow, unverified vector alignment, or non-uniform MMA tail guard)
/// is deterministically rejected.
///
/// # Errors
/// Returns [`BlockPassError`] if any of Passes 1–4 rejects the transformed [`BlockKernel`].
#[expect(
    clippy::too_many_lines,
    reason = "Applies all 6 Exo-style schedule transforms to BlockKernel before verifying with Passes 1-4."
)]
pub fn apply_schedule_transforms(
    kernel: &mut BlockKernel,
    transforms: &[ScheduleTransform],
) -> Result<BlockPassReport, BlockPassError> {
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

    run_block_passes(kernel)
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

#[expect(
    clippy::too_many_lines,
    reason = "Derives default grid and block launch geometry across all declarative IR variants."
)]
pub(crate) fn launch_from_program(program: &KernelProgram) -> LaunchGeometry {
    let sched = &program.schedule;
    let cluster_size = match sched.reduce_scope {
        ReduceScope::Cluster { size } => size,
        _ => 0,
    };
    let default_grid = match &program.body {
        KernelBody::DflashDesc(d) if d.op == DflashOp::SelectorScore => [d.max_top_k as u32, 1, 1],
        KernelBody::UtilityDesc(UtilitySpec {
            op: UtilityOp::EmbedWideInit,
            ..
        }) => [12, 1, 1],
        KernelBody::UtilityDesc(UtilitySpec {
            op: UtilityOp::Mamba2Conv1dSilu,
            ..
        }) => [24, 1, 1],
        KernelBody::UtilityDesc(UtilitySpec {
            op: UtilityOp::Mamba2SsdScan,
            ..
        }) => [16, 64, 1],
        KernelBody::UtilityDesc(UtilitySpec {
            op: UtilityOp::MambaRmsnormGated,
            ..
        }) => [8, 1, 1],
        KernelBody::AttentionDesc(a) if a.op == AttentionOp::DsaIndexerScores => [512, 1, 1],
        KernelBody::AttentionDesc(a) if a.op == AttentionOp::SplitkReduce => {
            [a.num_q_heads as u32, 1, 1]
        }
        KernelBody::AttentionDesc(a)
            if matches!(
                a.op,
                AttentionOp::QkNormKvAppend | AttentionOp::DflashQkNormKvAppend
            ) =>
        {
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
        KernelBody::ScalarKernel(spec) => {
            let min_threads = if sched.reduce_scope == ReduceScope::Warp {
                32
            } else {
                16
            };
            spec.default_grid_with_reduce(sched.block_threads.max(min_threads), sched.reduce_scope)
        }
        KernelBody::BlockKernel(bk) => bk.launch.default_grid,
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
        KernelBody::ScalarKernel(_) if sched.reduce_scope != ReduceScope::Warp => {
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

// ============================================================================
// 5. laminar_embed_nvfp4_bf16 (uses verified BlockQuantAccess!)
// ============================================================================

fn build_embed_nvfp4_bf16(name: &str, abi: KernelAbi, launch: LaunchGeometry) -> BlockKernel {
    let threads = launch.block_dim[0];
    let quant_elem = |elem_offset: u32| {
        let c_expr = if elem_offset == 0 {
            var("c")
        } else {
            var("c") + u32_lit(elem_offset)
        };
        BlockExpr::QuantRead(Box::new(BlockQuantAccess {
            label: format!("embed_nvfp4_e{elem_offset}"),
            format: QuantEncoding::Nvfp4,
            data_buf: "w_u8".to_owned(),
            scale_buf: "sc_u8".to_owned(),
            outer_scale: Some(Box::new(var("gs2"))),
            data_base: Box::new(var("w_base")),
            scale_base: Box::new(var("s_base")),
            block_index: Box::new(var("c") >> u32_lit(4)),
            n_blocks: Box::new(var("hidden") >> u32_lit(4)),
            elem_in_block: Box::new(c_expr & u32_lit(15)),
            decode_mode: QuantDecodeMode::LutF32,
            predicated: false,
        }))
    };

    let body = vec![
        let_u32("row", bid_x()),
        early_return_if(var("row").ge(var("n_toks"))),
        let_u64("tok", load_u32("token_ids", var("row").to_u64()).to_u64()),
        let_u64(
            "w_base",
            var("tok") * (var("hidden") >> u32_lit(1)).to_u64(),
        ),
        let_u64(
            "s_base",
            var("tok") * (var("hidden") >> u32_lit(4)).to_u64(),
        ),
        let_u64("y_base", var("row").to_u64() * var("hidden").to_u64()),
        let_f32("ss", f32_lit(0.0)),
        grid_stride_for(
            "c",
            tid_x() * u32_lit(2),
            var("hidden"),
            u32_lit(threads * 2),
            vec![
                l_let_f32("v0", quant_elem(0)),
                l_let_f32("v1", quant_elem(1)),
                l_store_bf16("y", var("y_base") + var("c").to_u64(), var("v0")),
                l_store_bf16(
                    "y",
                    var("y_base") + (var("c") + u32_lit(1)).to_u64(),
                    var("v1"),
                ),
                l_assign(
                    "ss",
                    fma(var("v1"), var("v1"), fma(var("v0"), var("v0"), var("ss"))),
                ),
            ],
        ),
        uniform_when(
            var("apply_norm").ne_val(u32_lit(0)),
            vec![
                block_reduce_sum("total_ss", var("ss"), "s_red", threads, false),
                let_f32(
                    "inv",
                    (var("total_ss") / var("hidden").to_f32() + var("eps")).rsqrt(),
                ),
                grid_stride_for(
                    "c",
                    tid_x(),
                    var("hidden"),
                    u32_lit(threads),
                    vec![
                        l_let_u64("idx", var("y_base") + var("c").to_u64()),
                        l_let_f32("yv", load_bf16("y", var("idx"))),
                        l_store_bf16("y", var("idx"), var("yv") * var("inv")),
                    ],
                ),
            ],
        ),
    ];

    mk_kernel(
        name,
        abi,
        launch,
        vec![SharedAlloc::new(
            "s_red",
            ScalarType::F32,
            threads as usize,
            0,
        )],
        body,
    )
}

// ============================================================================
// 6. laminar_argmax_f32
// ============================================================================

#[expect(
    clippy::too_many_lines,
    reason = "Encodes exact deterministic lowest-index tie-breaking argmax with tree reduction."
)]
fn build_argmax_f32(name: &str, abi: KernelAbi, launch: LaunchGeometry) -> BlockKernel {
    let threads = launch.block_dim[0];
    let sent_idx = u32_lit(u32::MAX);

    let body = vec![
        let_u32("row", bid_x()),
        early_return_if(var("row").ge(var("n_rows"))),
        let_u64("base", var("row").to_u64() * var("vocab").to_u64()),
        let_f32("best_v", f32_lit(-3.402_823_5e38)),
        let_u32("best_i", sent_idx.clone()),
        grid_stride_for(
            "i",
            tid_x(),
            var("vocab"),
            u32_lit(threads),
            vec![
                l_let_f32("v", load_f32("logits", var("base") + var("i").to_u64())),
                l_when(
                    var("best_i")
                        .eq_val(sent_idx.clone())
                        .or(var("v").gt(var("best_v")).or(var("v")
                            .eq_val(var("best_v"))
                            .and(var("i").lt(var("best_i"))))),
                    vec![l_assign("best_v", var("v")), l_assign("best_i", var("i"))],
                ),
            ],
        ),
        store_shared_f32("s_v", tid_x(), var("best_v"), AccessScope::DisjointPerLane),
        store_shared_u32("s_i", tid_x(), var("best_i"), AccessScope::DisjointPerLane),
        sync_cta(),
        uniform_for_shr(
            "stride",
            u32_lit(threads / 2),
            u32_lit(0),
            1,
            vec![
                lane_pred(
                    tid_x().lt(var("stride")),
                    vec![
                        l_let_u32(
                            "oi",
                            load_shared_u32(
                                "s_i",
                                tid_x() + var("stride"),
                                AccessScope::DisjointPerLane,
                            ),
                        ),
                        l_let_f32(
                            "ov",
                            load_shared_f32(
                                "s_v",
                                tid_x() + var("stride"),
                                AccessScope::DisjointPerLane,
                            ),
                        ),
                        l_let_u32(
                            "ci",
                            load_shared_u32("s_i", tid_x(), AccessScope::DisjointPerLane),
                        ),
                        l_let_f32(
                            "cv",
                            load_shared_f32("s_v", tid_x(), AccessScope::DisjointPerLane),
                        ),
                        l_when(
                            var("oi").ne_val(sent_idx.clone()).and(
                                var("ci").eq_val(sent_idx.clone()).or(var("ov")
                                    .gt(var("cv"))
                                    .or(var("ov").eq_val(var("cv")).and(var("oi").lt(var("ci"))))),
                            ),
                            vec![
                                l_store_shared_f32(
                                    "s_v",
                                    tid_x(),
                                    var("ov"),
                                    AccessScope::DisjointPerLane,
                                ),
                                l_store_shared_u32(
                                    "s_i",
                                    tid_x(),
                                    var("oi"),
                                    AccessScope::DisjointPerLane,
                                ),
                            ],
                        ),
                    ],
                ),
                // Trailing barrier inside UniformFor prevents WAR race across iterations!
                sync_cta(),
            ],
        ),
        lane_pred(
            tid_x().eq_val(u32_lit(0)),
            vec![
                l_let_u32(
                    "win",
                    load_shared_u32("s_i", u32_lit(0), AccessScope::SingleThread),
                ),
                l_store_u32(
                    "out_ids",
                    var("row").to_u64(),
                    select(var("win").eq_val(sent_idx), u32_lit(0), var("win")),
                ),
            ],
        ),
    ];

    mk_kernel(
        name,
        abi,
        launch,
        vec![
            SharedAlloc::new("s_v", ScalarType::F32, threads as usize, 0),
            SharedAlloc::new(
                "s_i",
                ScalarType::U32,
                threads as usize,
                (threads as usize) * 4,
            ),
        ],
        body,
    )
}

// ============================================================================
// 7. laminar_quant_act_nvfp4 (Four-Over-Six NVFP4 Activation Quantizer)
// ============================================================================

#[expect(
    clippy::too_many_lines,
    reason = "Encodes exact Four-Over-Six NVFP4 dynamic activation quantization across 16-element blocks."
)]
fn build_quant_act_nvfp4(name: &str, abi: KernelAbi, launch: LaunchGeometry) -> BlockKernel {
    let threads = launch.block_dim[0];
    let fmax = f32_lit(3.402_823_5e38);
    let pack_nibbles =
        |lo: &str, hi: &str| (var(lo).to_u32() | (var(hi).to_u32() << u32_lit(4))).to_u8();

    let body = vec![
        let_u32("row", bid_x()),
        early_return_if(var("row").ge(var("m"))),
        let_u64("x_base", var("row").to_u64() * var("k").to_u64()),
        let_u32("n_blk", var("k") >> u32_lit(4)),
        let_u32("half_k", var("k") >> u32_lit(1)),
        let_f32("amax", f32_lit(0.0)),
        grid_stride_for(
            "c",
            tid_x(),
            var("k"),
            u32_lit(threads),
            vec![
                l_let_f32(
                    "av",
                    load_bf16("x", var("x_base") + var("c").to_u64()).abs(),
                ),
                l_assign("amax", var("amax").max(var("av"))),
            ],
        ),
        block_reduce_max("row_amax", var("amax"), "s_red", threads, false),
        let_f32(
            "encoder",
            select(
                var("row_amax").gt(f32_lit(0.0)),
                (f32_lit(1536.0) / var("row_amax")).min(fmax.clone()),
                fmax.clone(),
            ),
        ),
        let_f32("decoder", f32_lit(1.0) / var("encoder")),
        let_f32("outer", var("row_amax") * f32_lit(1.0 / 1536.0)),
        lane_pred(
            tid_x().eq_val(u32_lit(0)),
            vec![l_store_f32("x_outer", var("row").to_u64(), var("outer"))],
        ),
        let_f32("enc6", var("encoder") * f32_lit(1.0 / 6.0)),
        let_f32("enc4", var("encoder") * f32_lit(0.25)),
        let_u64("u8_base", var("row").to_u64() * var("half_k").to_u64()),
        let_u64("sc_base", var("row").to_u64() * var("n_blk").to_u64()),
        grid_stride_for(
            "b",
            tid_x(),
            var("n_blk"),
            u32_lit(threads),
            vec![
                l_local_array("blk", ScalarType::F32, 16),
                l_let_f32("bmax", f32_lit(0.0)),
                l_for_u32_unroll(
                    "j",
                    u32_lit(0),
                    u32_lit(16),
                    u32_lit(1),
                    0,
                    vec![
                        l_let_f32(
                            "v",
                            load_bf16(
                                "x",
                                var("x_base") + (var("b") * u32_lit(16) + var("j")).to_u64(),
                            ),
                        ),
                        l_store_local("blk", ScalarType::F32, var("j"), var("v")),
                        l_assign("bmax", var("bmax").max(var("v").abs())),
                    ],
                ),
                l_let_u8(
                    "sc6_b",
                    (var("bmax") * var("enc6"))
                        .min(f32_lit(448.0))
                        .f32_to_e4m3(),
                ),
                l_let_u8(
                    "sc4_b",
                    (var("bmax") * var("enc4"))
                        .min(f32_lit(448.0))
                        .f32_to_e4m3(),
                ),
                l_let_f32("sc6", var("sc6_b").e4m3_to_f32()),
                l_let_f32("sc4", var("sc4_b").e4m3_to_f32()),
                l_let_f32("sd6", var("sc6") * var("decoder")),
                l_let_f32("sd4", var("sc4") * var("decoder")),
                l_let_f32(
                    "inv6",
                    select(
                        var("sd6").gt(f32_lit(0.0)),
                        (f32_lit(1.0) / var("sd6")).min(fmax.clone()),
                        fmax.clone(),
                    ),
                ),
                l_let_f32(
                    "inv4",
                    select(
                        var("sd4").gt(f32_lit(0.0)),
                        (f32_lit(1.0) / var("sd4")).min(fmax.clone()),
                        fmax,
                    ),
                ),
                l_let_f32("e6", f32_lit(0.0)),
                l_let_f32("e4", f32_lit(0.0)),
                l_local_array("p6", ScalarType::U8, 8),
                l_local_array("p4", ScalarType::U8, 8),
                l_for_u32_unroll(
                    "j",
                    u32_lit(0),
                    u32_lit(8),
                    u32_lit(1),
                    0,
                    vec![
                        l_let_f32("x0", load_local_f32("blk", var("j") * u32_lit(2))),
                        l_let_f32(
                            "x1",
                            load_local_f32("blk", var("j") * u32_lit(2) + u32_lit(1)),
                        ),
                        l_let_u8("a0", (var("x0") * var("inv6")).f32_to_e2m1()),
                        l_let_u8("a1", (var("x1") * var("inv6")).f32_to_e2m1()),
                        l_store_local("p6", ScalarType::U8, var("j"), pack_nibbles("a0", "a1")),
                        l_let_f32(
                            "d0",
                            var("a0").e2m1_to_f32() * var("sc6") * var("outer") - var("x0"),
                        ),
                        l_let_f32(
                            "d1",
                            var("a1").e2m1_to_f32() * var("sc6") * var("outer") - var("x1"),
                        ),
                        l_assign(
                            "e6",
                            fma(var("d0"), var("d0"), fma(var("d1"), var("d1"), var("e6"))),
                        ),
                        l_let_u8("b0", (var("x0") * var("inv4")).f32_to_e2m1()),
                        l_let_u8("b1", (var("x1") * var("inv4")).f32_to_e2m1()),
                        l_store_local("p4", ScalarType::U8, var("j"), pack_nibbles("b0", "b1")),
                        l_let_f32(
                            "q0",
                            var("b0").e2m1_to_f32() * var("sc4") * var("outer") - var("x0"),
                        ),
                        l_let_f32(
                            "q1",
                            var("b1").e2m1_to_f32() * var("sc4") * var("outer") - var("x1"),
                        ),
                        l_assign(
                            "e4",
                            fma(var("q0"), var("q0"), fma(var("q1"), var("q1"), var("e4"))),
                        ),
                    ],
                ),
                l_let_bool("use4", var("e4").lt(var("e6"))),
                l_store_u8(
                    "x_sc",
                    var("sc_base") + var("b").to_u64(),
                    select(var("use4"), var("sc4_b"), var("sc6_b")),
                ),
                l_for_u32_unroll(
                    "j",
                    u32_lit(0),
                    u32_lit(8),
                    u32_lit(1),
                    0,
                    vec![l_store_u8(
                        "x_u8",
                        var("u8_base") + (var("b") * u32_lit(8) + var("j")).to_u64(),
                        select(
                            var("use4"),
                            load_local_u8("p4", var("j")),
                            load_local_u8("p6", var("j")),
                        ),
                    )],
                ),
            ],
        ),
    ];

    mk_kernel(
        name,
        abi,
        launch,
        vec![SharedAlloc::new(
            "s_red",
            ScalarType::F32,
            threads as usize,
            0,
        )],
        body,
    )
}

// ============================================================================
// 8. laminar_quant_act_fp8_e4m3
// ============================================================================

fn build_quant_act_fp8_e4m3(name: &str, abi: KernelAbi, launch: LaunchGeometry) -> BlockKernel {
    let threads = launch.block_dim[0];
    let body = vec![
        let_u32("row", bid_x()),
        early_return_if(var("row").ge(var("m"))),
        let_u64("base", var("row").to_u64() * var("k").to_u64()),
        let_f32("amax", f32_lit(0.0)),
        grid_stride_for(
            "c",
            tid_x(),
            var("k"),
            u32_lit(threads),
            vec![
                l_let_f32("av", load_bf16("x", var("base") + var("c").to_u64()).abs()),
                l_assign("amax", var("amax").max(var("av"))),
            ],
        ),
        block_reduce_max("row_amax", var("amax"), "s_red", threads, false),
        let_f32(
            "sc",
            (var("row_amax") * f32_lit(1.0 / 240.0)).max(f32_lit(1e-12)),
        ),
        let_f32("inv_sc", f32_lit(1.0) / var("sc")),
        lane_pred(
            tid_x().eq_val(u32_lit(0)),
            vec![l_store_f32("x_scale", var("row").to_u64(), var("sc"))],
        ),
        grid_stride_for(
            "c",
            tid_x(),
            var("k"),
            u32_lit(threads),
            vec![
                l_let_u64("idx", var("base") + var("c").to_u64()),
                l_let_f32("xv", load_bf16("x", var("idx"))),
                l_store_u8(
                    "x_fp8",
                    var("idx"),
                    (var("xv") * var("inv_sc")).f32_to_e4m3(),
                ),
            ],
        ),
    ];
    mk_kernel(
        name,
        abi,
        launch,
        vec![SharedAlloc::new(
            "s_red",
            ScalarType::F32,
            threads as usize,
            0,
        )],
        body,
    )
}

// ============================================================================
// 9. laminar_dflash_conv_apply
// ============================================================================

fn build_dflash_conv_apply(name: &str, abi: KernelAbi, launch: LaunchGeometry) -> BlockKernel {
    let threads = launch.block_dim[0];
    let body = vec![
        let_u32("r", bid_y()),
        early_return_if(var("r").ge(var("block_len"))),
        let_u32("c", bid_x() * u32_lit(threads) + tid_x()),
        lane_pred(
            var("c").lt(var("hidden")),
            vec![
                l_let_u32("num_groups", var("hidden") / var("group_size")),
                l_let_u32("g", var("c") / var("group_size")),
                l_let_u32("b_base", var("side") * u32_lit(2) * var("hidden")),
                l_let_u32(
                    "d_base",
                    (var("r") * u32_lit(4) + var("side") * u32_lit(2)) * var("num_groups"),
                ),
                l_let_f32(
                    "c0",
                    load_bf16("base_k", (var("b_base") + var("c")).to_u64())
                        + load_bf16("delta", (var("d_base") + var("g")).to_u64()),
                ),
                l_let_f32(
                    "c1",
                    load_bf16(
                        "base_k",
                        (var("b_base") + var("hidden") + var("c")).to_u64(),
                    ) + load_bf16(
                        "delta",
                        (var("d_base") + var("num_groups") + var("g")).to_u64(),
                    ),
                ),
                l_let_u64(
                    "cur_off",
                    var("r").to_u64() * var("hidden").to_u64() + var("c").to_u64(),
                ),
                l_let_f32("acc", var("c0") * load_bf16("x", var("cur_off"))),
                l_when(
                    var("r").gt(u32_lit(0)),
                    vec![l_fma_assign(
                        "acc",
                        var("c1"),
                        load_bf16(
                            "x",
                            (var("r") - u32_lit(1)).to_u64() * var("hidden").to_u64()
                                + var("c").to_u64(),
                        ),
                    )],
                ),
                l_store_bf16("y", var("cur_off"), var("acc")),
            ],
        ),
    ];
    mk_kernel(name, abi, launch, Vec::new(), body)
}

// ============================================================================
// 10. laminar_dflash_pack_taps
// ============================================================================

fn build_dflash_pack_taps(
    name: &str,
    abi: KernelAbi,
    launch: LaunchGeometry,
    spec: &DflashSpec,
) -> BlockKernel {
    let threads = launch.block_dim[0];
    let n_taps = spec.num_taps as u32;
    let mut lane_body = vec![
        l_let_u64(
            "src_off",
            var("r").to_u64() * var("hidden").to_u64() + var("c").to_u64(),
        ),
        l_let_u64(
            "dst_base",
            var("r").to_u64() * (u64_lit(u64::from(n_taps)) * var("hidden").to_u64())
                + var("c").to_u64(),
        ),
    ];
    for i in 0..spec.num_taps {
        lane_body.push(l_store_bf16_raw(
            "packed",
            var("dst_base") + u64_lit(i as u64) * var("hidden").to_u64(),
            load_bf16_raw(format!("tap{i}"), var("src_off")),
        ));
    }
    let body = vec![
        let_u32("r", bid_y()),
        early_return_if(var("r").ge(var("n_toks"))),
        let_u32("c", bid_x() * u32_lit(threads) + tid_x()),
        lane_pred(var("c").lt(var("hidden")), lane_body),
    ];
    mk_kernel(name, abi, launch, Vec::new(), body)
}

// ============================================================================
// 11. laminar_dflash_selector_score
// ============================================================================

fn build_dflash_selector_score(
    name: &str,
    abi: KernelAbi,
    mut launch: LaunchGeometry,
    spec: &DflashSpec,
) -> BlockKernel {
    launch.default_grid = [spec.max_top_k as u32, 1, 1];
    let threads = launch.block_dim[0];
    let body = vec![
        let_u32("p_idx", bid_x()),
        let_u32("e", bid_y()),
        early_return_if(
            var("e")
                .ge(var("n_slots"))
                .or(var("p_idx").ge(var("top_k"))),
        ),
        early_return_if(var("e").eq_val(u32_lit(0)).and(var("p_idx").gt(u32_lit(0)))),
        let_u32("pred_tok", var("anchor_tok")),
        uniform_when(
            var("e").gt(u32_lit(0)),
            vec![assign(
                "pred_tok",
                load_u32(
                    "cand_ids",
                    ((var("e") - u32_lit(1)) * var("top_k") + var("p_idx")).to_u64(),
                ),
            )],
        ),
        let_f32("ph", f32_lit(0.0)),
        lane_pred(
            tid_x().lt(var("rank")),
            vec![l_assign(
                "ph",
                load_bf16(
                    "pred_cb",
                    var("pred_tok").to_u64() * var("rank").to_u64() + tid_x().to_u64(),
                ) * load_bf16(
                    "h_proj",
                    var("e").to_u64() * var("rank").to_u64() + tid_x().to_u64(),
                ),
            )],
        ),
        uniform_for_u32(
            "c",
            u32_lit(0),
            var("top_k"),
            u32_lit(1),
            vec![
                let_u32(
                    "succ_tok",
                    load_u32("cand_ids", (var("e") * var("top_k") + var("c")).to_u64()),
                ),
                let_f32("prod", f32_lit(0.0)),
                lane_pred(
                    tid_x().lt(var("rank")),
                    vec![l_assign(
                        "prod",
                        var("ph")
                            * load_bf16(
                                "succ_cb",
                                var("succ_tok").to_u64() * var("rank").to_u64() + tid_x().to_u64(),
                            ),
                    )],
                ),
                // Pass 2 automatically upgrades trailing_barrier = true inside UniformFor!
                block_reduce_sum("tot", var("prod"), "s_red", threads, false),
                lane_pred(
                    tid_x().eq_val(u32_lit(0)),
                    vec![l_store_f32(
                        "scores_out",
                        ((var("e") * var("top_k") + var("p_idx")) * var("top_k") + var("c"))
                            .to_u64(),
                        load_f32(
                            "unary_logits",
                            (var("e") * var("top_k") + var("c")).to_u64(),
                        ) + var("tot"),
                    )],
                ),
            ],
        ),
    ];
    mk_kernel(
        name,
        abi,
        launch,
        vec![SharedAlloc::new(
            "s_red",
            ScalarType::F32,
            threads as usize,
            0,
        )],
        body,
    )
}

// ============================================================================
// 12. laminar_dflash_topk_vocab
// ============================================================================

#[expect(
    clippy::too_many_lines,
    reason = "Encodes 1-pass per-thread top-4 -> 1024-candidate shared-memory top-K vocab extraction with exact tie breaking."
)]
fn build_dflash_topk_vocab(name: &str, abi: KernelAbi, launch: LaunchGeometry) -> BlockKernel {
    let threads = launch.block_dim[0];
    let neg_inf = f32_lit(-1.0e30);
    let mut body = vec![
        let_u32("row", bid_x()),
        early_return_if(var("row").ge(var("n_rows"))),
        let_u64("base", var("row").to_u64() * var("vocab").to_u64()),
    ];
    for k in 0..4 {
        body.push(let_f32(format!("lv{k}"), neg_inf.clone()));
    }
    for k in 0..4 {
        body.push(let_u32(format!("li{k}"), u32_lit(0)));
    }
    body.push(grid_stride_for(
        "i",
        tid_x(),
        var("vocab"),
        u32_lit(threads),
        vec![
            l_let_f32("v", load_f32("logits", var("base") + var("i").to_u64())),
            l_when(
                var("v").gt(var("lv3")),
                vec![l_if(
                    var("v").gt(var("lv0")),
                    vec![
                        l_assign("lv3", var("lv2")),
                        l_assign("li3", var("li2")),
                        l_assign("lv2", var("lv1")),
                        l_assign("li2", var("li1")),
                        l_assign("lv1", var("lv0")),
                        l_assign("li1", var("li0")),
                        l_assign("lv0", var("v")),
                        l_assign("li0", var("i")),
                    ],
                    vec![l_if(
                        var("v").gt(var("lv1")),
                        vec![
                            l_assign("lv3", var("lv2")),
                            l_assign("li3", var("li2")),
                            l_assign("lv2", var("lv1")),
                            l_assign("li2", var("li1")),
                            l_assign("lv1", var("v")),
                            l_assign("li1", var("i")),
                        ],
                        vec![l_if(
                            var("v").gt(var("lv2")),
                            vec![
                                l_assign("lv3", var("lv2")),
                                l_assign("li3", var("li2")),
                                l_assign("lv2", var("v")),
                                l_assign("li2", var("i")),
                            ],
                            vec![l_assign("lv3", var("v")), l_assign("li3", var("i"))],
                        )],
                    )],
                )],
            ),
        ],
    ));
    for k in 0u32..4 {
        let slot = if k == 0 {
            tid_x() * u32_lit(4)
        } else {
            tid_x() * u32_lit(4) + u32_lit(k)
        };
        body.push(store_shared_f32(
            "c_val",
            slot.clone(),
            var(format!("lv{k}")),
            AccessScope::DisjointPerLane,
        ));
        body.push(store_shared_u32(
            "c_id",
            slot,
            var(format!("li{k}")),
            AccessScope::DisjointPerLane,
        ));
    }
    body.extend([
        sync_cta(),
        uniform_for_u32(
            "step",
            u32_lit(0),
            var("k_top"),
            u32_lit(1),
            vec![
                let_f32("best_v", neg_inf.clone()),
                let_u32("best_i", u32_lit(0)),
                let_u32("best_p", u32_lit(0)),
                BlockStmt::LaneFor {
                    var: "j".to_owned(),
                    ty: ScalarType::U32,
                    start: u32_lit(0),
                    end: u32_lit(4),
                    step: ForStep::Add(u32_lit(1)),
                    unroll: Some(0),
                    body: vec![
                        l_let_u32("p_i", tid_x() * u32_lit(4) + var("j")),
                        l_let_f32(
                            "cv",
                            load_shared_f32("c_val", var("p_i"), AccessScope::DisjointPerLane),
                        ),
                        l_let_u32(
                            "ci",
                            load_shared_u32("c_id", var("p_i"), AccessScope::DisjointPerLane),
                        ),
                        l_when(
                            var("cv").gt(var("best_v")).or(var("cv")
                                .eq_val(var("best_v"))
                                .and(var("ci").lt(var("best_i")))),
                            vec![
                                l_assign("best_v", var("cv")),
                                l_assign("best_i", var("ci")),
                                l_assign("best_p", var("p_i")),
                            ],
                        ),
                    ],
                },
                store_shared_f32(
                    "s_val",
                    tid_x(),
                    var("best_v"),
                    AccessScope::DisjointPerLane,
                ),
                store_shared_u32("s_id", tid_x(), var("best_i"), AccessScope::DisjointPerLane),
                store_shared_u32(
                    "s_pos",
                    tid_x(),
                    var("best_p"),
                    AccessScope::DisjointPerLane,
                ),
                sync_cta(),
                uniform_for_shr(
                    "stride",
                    u32_lit(threads / 2),
                    u32_lit(0),
                    1,
                    vec![
                        lane_pred(
                            tid_x().lt(var("stride")),
                            vec![
                                l_let_f32(
                                    "ov",
                                    load_shared_f32(
                                        "s_val",
                                        tid_x() + var("stride"),
                                        AccessScope::DisjointPerLane,
                                    ),
                                ),
                                l_let_u32(
                                    "oi",
                                    load_shared_u32(
                                        "s_id",
                                        tid_x() + var("stride"),
                                        AccessScope::DisjointPerLane,
                                    ),
                                ),
                                l_let_u32(
                                    "op",
                                    load_shared_u32(
                                        "s_pos",
                                        tid_x() + var("stride"),
                                        AccessScope::DisjointPerLane,
                                    ),
                                ),
                                l_let_f32(
                                    "cv",
                                    load_shared_f32("s_val", tid_x(), AccessScope::DisjointPerLane),
                                ),
                                l_let_u32(
                                    "ci",
                                    load_shared_u32("s_id", tid_x(), AccessScope::DisjointPerLane),
                                ),
                                l_when(
                                    var("ov").gt(var("cv")).or(var("ov")
                                        .eq_val(var("cv"))
                                        .and(var("oi").lt(var("ci")))),
                                    vec![
                                        l_store_shared_f32(
                                            "s_val",
                                            tid_x(),
                                            var("ov"),
                                            AccessScope::DisjointPerLane,
                                        ),
                                        l_store_shared_u32(
                                            "s_id",
                                            tid_x(),
                                            var("oi"),
                                            AccessScope::DisjointPerLane,
                                        ),
                                        l_store_shared_u32(
                                            "s_pos",
                                            tid_x(),
                                            var("op"),
                                            AccessScope::DisjointPerLane,
                                        ),
                                    ],
                                ),
                            ],
                        ),
                        sync_cta(),
                    ],
                ),
                lane_pred(
                    tid_x().eq_val(u32_lit(0)),
                    vec![
                        l_let_u64(
                            "out_idx",
                            (var("row") * var("k_top") + var("step")).to_u64(),
                        ),
                        l_store_u32(
                            "top_ids",
                            var("out_idx"),
                            load_shared_u32("s_id", u32_lit(0), AccessScope::SingleThread),
                        ),
                        l_store_f32(
                            "top_vals",
                            var("out_idx"),
                            load_shared_f32("s_val", u32_lit(0), AccessScope::SingleThread),
                        ),
                        l_let_u32(
                            "win_pos",
                            load_shared_u32("s_pos", u32_lit(0), AccessScope::SingleThread),
                        ),
                        l_store_shared_f32(
                            "c_val",
                            var("win_pos"),
                            neg_inf,
                            AccessScope::SingleThread,
                        ),
                    ],
                ),
                sync_cta(),
            ],
        ),
    ]);

    let n = threads as usize;
    let c_len = n * 4;
    mk_kernel(
        name,
        abi,
        launch,
        vec![
            SharedAlloc::new("c_val", ScalarType::F32, c_len, 0),
            SharedAlloc::new("c_id", ScalarType::U32, c_len, c_len * 4),
            SharedAlloc::new("s_val", ScalarType::F32, n, c_len * 8),
            SharedAlloc::new("s_id", ScalarType::U32, n, c_len * 8 + n * 4),
            SharedAlloc::new("s_pos", ScalarType::U32, n, c_len * 8 + n * 8),
        ],
        body,
    )
}

// ============================================================================
// 13. laminar_moe_router_sigmoid_bias_topk
// ============================================================================

#[expect(
    clippy::too_many_lines,
    reason = "Encodes exact MoE sigmoid + load-balancing bias top-K router with routed_scale normalization."
)]
fn build_moe_router_sigmoid_bias(
    name: &str,
    abi: KernelAbi,
    launch: LaunchGeometry,
    _spec: &MoeSpec,
) -> BlockKernel {
    let threads = launch.block_dim[0];
    let neg_inf = f32_lit(-3.402_823_5e38);
    let body = vec![
        let_u32("row", bid_x()),
        early_return_if(var("row").ge(var("num_tokens"))),
        let_u64(
            "row_base",
            var("row").to_u64() * var("num_experts").to_u64(),
        ),
        grid_stride_for(
            "e",
            tid_x(),
            var("num_experts"),
            u32_lit(threads),
            vec![
                l_let_f32("l", load_f32("logits", var("row_base") + var("e").to_u64())),
                l_let_f32("sc", var("l").sigmoid()),
                l_let_f32("b", load_f32("biases", var("e").to_u64())),
                l_store_shared_f32(
                    "tg_scores",
                    var("e"),
                    var("sc"),
                    AccessScope::DisjointPerLane,
                ),
                l_store_shared_f32(
                    "tg_keys",
                    var("e"),
                    select(
                        var("bias_on_logits").ne_val(u32_lit(0)),
                        var("l") + var("b"),
                        var("sc") + var("b"),
                    ),
                    AccessScope::DisjointPerLane,
                ),
            ],
        ),
        sync_cta(),
        lane_pred(
            tid_x().eq_val(u32_lit(0)),
            vec![
                l_let_f32("w_sum", f32_lit(0.0)),
                l_for_u32(
                    "k",
                    u32_lit(0),
                    var("topk"),
                    u32_lit(1),
                    vec![
                        l_let_f32("best_key", neg_inf.clone()),
                        l_let_u32("best_e", u32_lit(0)),
                        l_for_u32(
                            "e",
                            u32_lit(0),
                            var("num_experts"),
                            u32_lit(1),
                            vec![
                                l_let_f32(
                                    "kv",
                                    load_shared_f32("tg_keys", var("e"), AccessScope::SingleThread),
                                ),
                                l_when(
                                    var("kv").gt(var("best_key")),
                                    vec![
                                        l_assign("best_key", var("kv")),
                                        l_assign("best_e", var("e")),
                                    ],
                                ),
                            ],
                        ),
                        l_store_shared_u32(
                            "tg_chosen",
                            var("k"),
                            var("best_e"),
                            AccessScope::SingleThread,
                        ),
                        l_store_shared_f32(
                            "tg_keys",
                            var("best_e"),
                            neg_inf,
                            AccessScope::SingleThread,
                        ),
                        l_add_assign(
                            "w_sum",
                            load_shared_f32("tg_scores", var("best_e"), AccessScope::SingleThread),
                        ),
                    ],
                ),
                l_let_f32(
                    "inv_sum",
                    var("routed_scale") / (var("w_sum") + f32_lit(1e-20)),
                ),
                l_let_u64("out_base", var("row").to_u64() * var("topk").to_u64()),
                l_for_u32(
                    "k",
                    u32_lit(0),
                    var("topk"),
                    u32_lit(1),
                    vec![
                        l_let_u32(
                            "e",
                            load_shared_u32("tg_chosen", var("k"), AccessScope::SingleThread),
                        ),
                        l_store_u32("topk_ids", var("out_base") + var("k").to_u64(), var("e")),
                        l_store_f32(
                            "topk_weights",
                            var("out_base") + var("k").to_u64(),
                            load_shared_f32("tg_scores", var("e"), AccessScope::SingleThread)
                                * var("inv_sum"),
                        ),
                    ],
                ),
            ],
        ),
    ];
    mk_kernel(
        name,
        abi,
        launch,
        vec![
            SharedAlloc::new("tg_keys", ScalarType::F32, 512, 0),
            SharedAlloc::new("tg_scores", ScalarType::F32, 512, 512 * 4),
            SharedAlloc::new("tg_chosen", ScalarType::U32, 16, 1024 * 4),
        ],
        body,
    )
}

// ============================================================================
// 14. laminar_moe_router_softmax_topk
// ============================================================================

#[expect(
    clippy::too_many_lines,
    reason = "Encodes exact MoE BF16 softmax top-K router with optional renormalization."
)]
fn build_moe_router_softmax(name: &str, abi: KernelAbi, launch: LaunchGeometry) -> BlockKernel {
    let threads = launch.block_dim[0].cast_signed();
    let neg_inf = f32_lit(-3.402_823_5e38);
    let for_i32 = |v: &str, end: BlockExpr, b: Vec<LaneStmt>| {
        l_for(
            v,
            ScalarType::I32,
            i32_lit(0),
            end,
            ForStep::Add(i32_lit(1)),
            b,
        )
    };
    let body = vec![
        let_i32("r", bid_x().to_i32()),
        early_return_if(var("r").ge(var("rows"))),
        let_u64("row_base", var("r").to_u64() * var("num_experts").to_u64()),
        lane_for(
            "e",
            ScalarType::I32,
            tid_x().to_i32(),
            var("num_experts"),
            ForStep::Add(i32_lit(threads)),
            vec![l_store_shared_f32(
                "tg_p",
                var("e"),
                load_bf16("logits", var("row_base") + var("e").to_u64()),
                AccessScope::DisjointPerLane,
            )],
        ),
        sync_cta(),
        lane_pred(
            tid_x().eq_val(u32_lit(0)),
            vec![
                l_let_f32("m", neg_inf),
                for_i32(
                    "e",
                    var("num_experts"),
                    vec![l_assign(
                        "m",
                        var("m").max(load_shared_f32("tg_p", var("e"), AccessScope::SingleThread)),
                    )],
                ),
                l_let_f32("total", f32_lit(0.0)),
                for_i32(
                    "e",
                    var("num_experts"),
                    vec![
                        l_let_f32(
                            "ex",
                            (load_shared_f32("tg_p", var("e"), AccessScope::SingleThread)
                                - var("m"))
                            .exp(),
                        ),
                        l_store_shared_f32("tg_p", var("e"), var("ex"), AccessScope::SingleThread),
                        l_add_assign("total", var("ex")),
                    ],
                ),
                l_let_f32(
                    "inv_tot",
                    select(
                        var("total").gt(f32_lit(0.0)),
                        f32_lit(1.0) / var("total"),
                        f32_lit(0.0),
                    ),
                ),
                for_i32(
                    "e",
                    var("num_experts"),
                    vec![l_store_shared_f32(
                        "tg_p",
                        var("e"),
                        load_shared_f32("tg_p", var("e"), AccessScope::SingleThread)
                            * var("inv_tot"),
                        AccessScope::SingleThread,
                    )],
                ),
                l_let_f32("w_sum", f32_lit(0.0)),
                for_i32(
                    "k",
                    var("top_k"),
                    vec![
                        l_let_f32("bv", f32_lit(-2.0)),
                        l_let_i32("bi", i32_lit(0)),
                        for_i32(
                            "e",
                            var("num_experts"),
                            vec![
                                l_let_f32(
                                    "pv",
                                    load_shared_f32("tg_p", var("e"), AccessScope::SingleThread),
                                ),
                                l_when(
                                    var("pv").gt(var("bv")),
                                    vec![l_assign("bv", var("pv")), l_assign("bi", var("e"))],
                                ),
                            ],
                        ),
                        l_store_shared_i32(
                            "tg_chosen",
                            var("k"),
                            var("bi"),
                            AccessScope::SingleThread,
                        ),
                        l_store_shared_f32("tg_ws", var("k"), var("bv"), AccessScope::SingleThread),
                        l_add_assign("w_sum", var("bv")),
                        l_store_shared_f32(
                            "tg_p",
                            var("bi"),
                            f32_lit(-2.0),
                            AccessScope::SingleThread,
                        ),
                    ],
                ),
                l_let_f32(
                    "inv",
                    select(
                        var("norm_topk")
                            .ne_val(i32_lit(0))
                            .and(var("w_sum").gt(f32_lit(0.0))),
                        f32_lit(1.0) / var("w_sum"),
                        f32_lit(1.0),
                    ),
                ),
                for_i32(
                    "k",
                    var("top_k"),
                    vec![
                        l_let_i32("out_idx", var("r") * var("top_k") + var("k")),
                        l_store_i32(
                            "topk_ids",
                            var("out_idx").to_u64(),
                            load_shared_i32("tg_chosen", var("k"), AccessScope::SingleThread),
                        ),
                        l_store_f32(
                            "topk_weights",
                            var("out_idx").to_u64(),
                            (load_shared_f32("tg_ws", var("k"), AccessScope::SingleThread)
                                * var("inv"))
                            .f32_to_bf16()
                            .bf16_to_f32(),
                        ),
                    ],
                ),
            ],
        ),
    ];
    mk_kernel(
        name,
        abi,
        launch,
        vec![
            SharedAlloc::new("tg_p", ScalarType::F32, 256, 0),
            SharedAlloc::new("tg_chosen", ScalarType::I32, 16, 256 * 4),
            SharedAlloc::new("tg_ws", ScalarType::F32, 16, (256 + 16) * 4),
        ],
        body,
    )
}

// ============================================================================
// 15. laminar_gqa_attn_splitk_reduce (Phase 2A)
// ============================================================================

#[expect(
    clippy::too_many_lines,
    reason = "Encodes exact Split-K LSE reduction with optional sigmoid output gate in BlockIr."
)]
fn build_gqa_attn_splitk_reduce(name: &str, abi: KernelAbi, launch: LaunchGeometry) -> BlockKernel {
    let ml_idx = |sp_var: &str, lane_off: u32| {
        (var("base_slot") + var(sp_var).to_u64()) * u64_lit(2) + u64_lit(u64::from(lane_off))
    };
    let body = vec![
        let_u32("qh", bid_x()),
        let_u32("t", bid_y()),
        early_return_if(var("qh").ge(var("n_q")).or(var("t").ge(var("n_toks")))),
        let_u64(
            "base_slot",
            (var("t").to_u64() * var("n_q").to_u64() + var("qh").to_u64())
                * var("n_splits").to_u64(),
        ),
        let_f32("m_max", f32_lit(-1e30)),
        uniform_for_u32(
            "sp_m",
            u32_lit(0),
            var("n_splits"),
            u32_lit(1),
            vec![
                let_f32("l_sp_m", load_f32("part_ml", ml_idx("sp_m", 1))),
                let_f32("m_sp_m", load_f32("part_ml", ml_idx("sp_m", 0))),
                assign(
                    "m_max",
                    select(
                        var("l_sp_m").gt(f32_lit(0.0)),
                        var("m_max").max(var("m_sp_m")),
                        var("m_max"),
                    ),
                ),
            ],
        ),
        let_f32("l_tot", f32_lit(0.0)),
        uniform_for_u32(
            "sp_l",
            u32_lit(0),
            var("n_splits"),
            u32_lit(1),
            vec![
                let_f32("l_sp_l", load_f32("part_ml", ml_idx("sp_l", 1))),
                let_f32("m_sp_l", load_f32("part_ml", ml_idx("sp_l", 0))),
                let_f32(
                    "w_l",
                    select(
                        var("l_sp_l").gt(f32_lit(0.0)),
                        (var("m_sp_l") - var("m_max")).exp(),
                        f32_lit(0.0),
                    ),
                ),
                assign("l_tot", fma(var("l_sp_l"), var("w_l"), var("l_tot"))),
            ],
        ),
        let_f32(
            "inv_l",
            select(
                var("l_tot").gt(f32_lit(0.0)),
                f32_lit(1.0) / var("l_tot"),
                f32_lit(0.0),
            ),
        ),
        let_u64(
            "q_off",
            (var("t").to_u64() * var("n_q").to_u64() + var("qh").to_u64())
                * var("head_dim").to_u64(),
        ),
        grid_stride_for(
            "d",
            tid_x(),
            var("head_dim"),
            bdim_x(),
            vec![
                l_let_f32("o_tot", f32_lit(0.0)),
                l_for_u32(
                    "sp_o",
                    u32_lit(0),
                    var("n_splits"),
                    u32_lit(1),
                    vec![
                        l_let_f32("l_sp_o", load_f32("part_ml", ml_idx("sp_o", 1))),
                        l_when(
                            var("l_sp_o").gt(f32_lit(0.0)),
                            vec![
                                l_let_f32(
                                    "w_o",
                                    (load_f32("part_ml", ml_idx("sp_o", 0)) - var("m_max")).exp(),
                                ),
                                l_let_u64(
                                    "po_idx",
                                    (var("base_slot") + var("sp_o").to_u64())
                                        * var("head_dim").to_u64()
                                        + var("d").to_u64(),
                                ),
                                l_fma_assign(
                                    "o_tot",
                                    load_f32("part_o", var("po_idx")),
                                    var("w_o"),
                                ),
                            ],
                        ),
                    ],
                ),
                l_let_f32("res", var("o_tot") * var("inv_l")),
                l_when(
                    var("use_gate").ne_val(u32_lit(0)),
                    vec![l_assign(
                        "res",
                        var("res") * load_bf16("gate", var("q_off") + var("d").to_u64()).sigmoid(),
                    )],
                ),
                l_store_bf16("out_y", var("q_off") + var("d").to_u64(), var("res")),
            ],
        ),
    ];
    mk_kernel(name, abi, launch, Vec::new(), body)
}

// ============================================================================
// 18 & 19. laminar_qk_norm_kv_append_nvfp4{,_batched} (Phase 2A)
// ============================================================================

#[expect(
    clippy::too_many_lines,
    reason = "Encodes weightless QK-RMSNorm + unit-scale NVFP4 block-16 KV append (single & batched) in BlockIr."
)]
fn build_qk_norm_kv_append_nvfp4(
    name: &str,
    abi: KernelAbi,
    launch: LaunchGeometry,
    batched: bool,
) -> BlockKernel {
    let threads = launch.block_dim[0];
    let count_var = if batched { "batch" } else { "n_toks" };
    let tok_slot_expr = if batched {
        load_u32("slot_tok_offsets", var("row").to_u64()).to_u64()
            + load_u32("pos_ids", var("row").to_u64()).to_u64()
    } else {
        var("pos0").to_u64() + var("row").to_u64()
    };
    let pack_nib =
        |lo: &str, hi: &str| (var(lo).to_u32() | (var(hi).to_u32() << u32_lit(4))).to_u8();

    let body = vec![
        let_u32("h_idx", bid_x()),
        let_u32("row", bid_y()),
        early_return_if(
            var("row")
                .ge(var(count_var))
                .or(var("h_idx").ge(var("n_q") + var("n_kv"))),
        ),
        uniform_if(
            var("h_idx").lt(var("n_q")),
            vec![
                let_u64(
                    "q_off",
                    (var("row").to_u64() * var("n_q").to_u64() + var("h_idx").to_u64())
                        * var("head_dim").to_u64(),
                ),
                let_f32("ss_q", f32_lit(0.0)),
                grid_stride_for(
                    "dq",
                    tid_x(),
                    var("head_dim"),
                    bdim_x(),
                    vec![
                        l_let_f32("qv", load_bf16("q", var("q_off") + var("dq").to_u64())),
                        l_fma_assign("ss_q", var("qv"), var("qv")),
                    ],
                ),
                block_reduce_sum("tot_ss_q", var("ss_q"), "s_red", threads, false),
                let_f32(
                    "inv_q",
                    (var("tot_ss_q") / var("head_dim").to_f32() + var("eps")).rsqrt(),
                ),
                grid_stride_for(
                    "dq2",
                    tid_x(),
                    var("head_dim"),
                    bdim_x(),
                    vec![l_store_bf16(
                        "q",
                        var("q_off") + var("dq2").to_u64(),
                        load_bf16("q", var("q_off") + var("dq2").to_u64()) * var("inv_q"),
                    )],
                ),
            ],
            vec![
                let_u32("h_kv", var("h_idx") - var("n_q")),
                let_u64(
                    "k_off",
                    (var("row").to_u64() * var("n_kv").to_u64() + var("h_kv").to_u64())
                        * var("head_dim").to_u64(),
                ),
                let_f32("ss_k", f32_lit(0.0)),
                grid_stride_for(
                    "dk",
                    tid_x(),
                    var("head_dim"),
                    bdim_x(),
                    vec![
                        l_let_f32("kv", load_bf16("k", var("k_off") + var("dk").to_u64())),
                        l_let_f32("vv", load_bf16("v", var("k_off") + var("dk").to_u64())),
                        l_store_shared_f32(
                            "s_k",
                            var("dk"),
                            var("kv"),
                            AccessScope::DisjointPerLane,
                        ),
                        l_store_shared_f32(
                            "s_v",
                            var("dk"),
                            var("vv"),
                            AccessScope::DisjointPerLane,
                        ),
                        l_fma_assign("ss_k", var("kv"), var("kv")),
                    ],
                ),
                block_reduce_sum("tot_ss_k", var("ss_k"), "s_red", threads, false),
                let_f32(
                    "inv_k",
                    (var("tot_ss_k") / var("head_dim").to_f32() + var("eps")).rsqrt(),
                ),
                grid_stride_for(
                    "dk2",
                    tid_x(),
                    var("head_dim"),
                    bdim_x(),
                    vec![
                        l_let_f32(
                            "kn",
                            load_shared_f32("s_k", var("dk2"), AccessScope::DisjointPerLane)
                                * var("inv_k"),
                        ),
                        l_store_shared_f32(
                            "s_k",
                            var("dk2"),
                            var("kn"),
                            AccessScope::DisjointPerLane,
                        ),
                        l_store_bf16("k", var("k_off") + var("dk2").to_u64(), var("kn")),
                    ],
                ),
                sync_cta(),
                let_u64(
                    "slot_h",
                    tok_slot_expr * var("n_kv").to_u64() + var("h_kv").to_u64(),
                ),
                let_u32("half_d", var("head_dim") >> u32_lit(1)),
                let_u32("n_blk", var("head_dim") >> u32_lit(4)),
                grid_stride_for(
                    "blk",
                    tid_x(),
                    var("n_blk"),
                    bdim_x(),
                    vec![
                        l_let_f32("kamax", f32_lit(0.0)),
                        l_let_f32("vamax", f32_lit(0.0)),
                        l_for_u32_unroll(
                            "j",
                            u32_lit(0),
                            u32_lit(16),
                            u32_lit(1),
                            16,
                            vec![
                                l_let_u32("sidx", var("blk") * u32_lit(16) + var("j")),
                                l_assign(
                                    "kamax",
                                    var("kamax").max(
                                        load_shared_f32("s_k", var("sidx"), AccessScope::CrossWarp)
                                            .abs(),
                                    ),
                                ),
                                l_assign(
                                    "vamax",
                                    var("vamax").max(
                                        load_shared_f32("s_v", var("sidx"), AccessScope::CrossWarp)
                                            .abs(),
                                    ),
                                ),
                            ],
                        ),
                        l_let_u8(
                            "ksc_u8",
                            (var("kamax") / f32_lit(6.0))
                                .max(f32_lit(1.0 / 512.0))
                                .f32_to_e4m3(),
                        ),
                        l_let_u8(
                            "vsc_u8",
                            (var("vamax") / f32_lit(6.0))
                                .max(f32_lit(1.0 / 512.0))
                                .f32_to_e4m3(),
                        ),
                        l_let_f32("kinv", f32_lit(1.0) / var("ksc_u8").e4m3_to_f32()),
                        l_let_f32("vinv", f32_lit(1.0) / var("vsc_u8").e4m3_to_f32()),
                        l_let_u64(
                            "sc_idx",
                            var("slot_h") * var("n_blk").to_u64() + var("blk").to_u64(),
                        ),
                        l_store_u8("kv_k_sc", var("sc_idx"), var("ksc_u8")),
                        l_store_u8("kv_v_sc", var("sc_idx"), var("vsc_u8")),
                        l_let_u64(
                            "u_off",
                            var("slot_h") * var("half_d").to_u64()
                                + (var("blk") * u32_lit(8)).to_u64(),
                        ),
                        l_for_u32_unroll(
                            "p",
                            u32_lit(0),
                            u32_lit(8),
                            u32_lit(1),
                            8,
                            vec![
                                l_let_u32("e0", var("blk") * u32_lit(16) + var("p") * u32_lit(2)),
                                l_let_u8(
                                    "kn0",
                                    (load_shared_f32("s_k", var("e0"), AccessScope::CrossWarp)
                                        * var("kinv"))
                                    .f32_to_e2m1(),
                                ),
                                l_let_u8(
                                    "kn1",
                                    (load_shared_f32(
                                        "s_k",
                                        var("e0") + u32_lit(1),
                                        AccessScope::CrossWarp,
                                    ) * var("kinv"))
                                    .f32_to_e2m1(),
                                ),
                                l_store_u8(
                                    "kv_k_u8",
                                    var("u_off") + var("p").to_u64(),
                                    pack_nib("kn0", "kn1"),
                                ),
                                l_let_u8(
                                    "vn0",
                                    (load_shared_f32("s_v", var("e0"), AccessScope::CrossWarp)
                                        * var("vinv"))
                                    .f32_to_e2m1(),
                                ),
                                l_let_u8(
                                    "vn1",
                                    (load_shared_f32(
                                        "s_v",
                                        var("e0") + u32_lit(1),
                                        AccessScope::CrossWarp,
                                    ) * var("vinv"))
                                    .f32_to_e2m1(),
                                ),
                                l_store_u8(
                                    "kv_v_u8",
                                    var("u_off") + var("p").to_u64(),
                                    pack_nib("vn0", "vn1"),
                                ),
                            ],
                        ),
                    ],
                ),
            ],
        ),
    ];

    let red_bytes = (threads as usize) * 4;
    mk_kernel(
        name,
        abi,
        launch,
        vec![
            SharedAlloc::new("s_red", ScalarType::F32, threads as usize, 0),
            SharedAlloc::new("s_k", ScalarType::F32, 256, red_bytes),
            SharedAlloc::new("s_v", ScalarType::F32, 256, red_bytes + 256 * 4),
        ],
        body,
    )
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use super::*;
    use crate::dsl::{
        PdlPolicy, canonical_core_programs,
        emit_block_cuda::emit_block_kernel_cuda,
        emit_block_keel::emit_block_kernel_keel,
        emit_block_metal::emit_block_kernel_metal,
        emit_block_vulkan::emit_block_kernel_vulkan,
        lowered_verifier::{LoweredBackend, verify_lowered_source},
    };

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
                    step: ForStep::Add(BlockExpr::u32_lit(1)),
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
