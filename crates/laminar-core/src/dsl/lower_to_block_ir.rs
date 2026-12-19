//! Phase 1 Vertical Slice Lowering: Declarative Laminar Kernels -> Verified [`BlockKernel`].
//!
//! Lowers **14 canonical kernels** from `stdlib/core_ops.lam` into Laminar's typed mid-level
//! `BlockIr` and verifies every kernel through all four deterministic passes
//! ([`run_block_passes`]) before handing off to the thin backend printers (CUDA, Metal,
//! Vulkan GLSL 4.60, and Keel SSA IR):
//!
//! 1. `laminar_rmsnorm_bf16` (`TileProgram`)
//! 2. `laminar_post_norm_add_rmsnorm_bf16` (`TileProgram`, dual `BlockReduce` -> Pass 2 trailing barrier)
//! 3. `laminar_swiglu_bf16` (`TileProgram`)
//! 4. `laminar_add_inplace_bf16` (`TileProgram`)
//! 5. `laminar_embed_nvfp4_bf16` (`UtilityDesc::EmbedQuant`, verified `BlockQuantAccess`)
//! 6. `laminar_argmax_f32` (`UtilityDesc::Argmax`, tree reduction + Pass 2 barrier synthesis)
//! 7. `laminar_quant_act_nvfp4` (`UtilityDesc::QuantActNvfp4`, Four-Over-Six NVFP4 quantizer)
//! 8. `laminar_quant_act_fp8_e4m3` (`UtilityDesc::QuantActFp8E4m3`, per-row dynamic FP8)
//! 9. `laminar_dflash_conv_apply` (`DflashDesc::ConvApply`)
//! 10. `laminar_dflash_pack_taps` (`DflashDesc::PackTaps`)
//! 11. `laminar_dflash_selector_score` (`DflashDesc::SelectorScore`, loop `BlockReduce` -> Pass 2 trailing barrier)
//! 12. `laminar_dflash_topk_vocab` (`DflashDesc::TopkVocab`, 1024-candidate SMEM top-K)
//! 13. `laminar_moe_router_sigmoid_bias_topk` (`MoeDesc::RouterTopK`, SigmoidBias)
//! 14. `laminar_moe_router_softmax_topk` (`MoeDesc::RouterTopK`, Softmax)

use std::collections::BTreeSet;

use crate::dsl::{
    abi::{KernelAbi, KernelAbiParam},
    attention_ir::{AttentionBatchMode, AttentionOp, PosEncKind, QkNormKind},
    block_ir::{
        AlignProof, AsyncCopyOp, BlockBinaryOp, BlockBuiltin, BlockExpr, BlockKernel,
        BlockQuantAccess, BlockReduceOp, BlockStmt, BlockType, BlockUnaryOp, CodecConvertOp,
        ForStep, LaneStmt, LaunchGeometry, MemSpace, MmaTailGuard, PdlOp, QuantDecodeMode,
        ScalarType, SharedAlloc, SyncOp, VecLoadStore,
    },
    block_passes::{BlockPassError, BlockPassReport, run_block_passes},
    dflash_ir::{DflashOp, DflashSpec},
    memory_model::AccessScope,
    moe_ir::{MoeOp, MoeRouterMode, MoeSpec},
    schedule::{
        BindAxis, PdlPolicy, ReduceScope, ScheduleTransform, StageCopyKind, VectorizeProofHint,
    },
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

/// All 20 canonical `stdlib/core_ops.lam` kernels lowered end-to-end through `BlockIr` (Phase 1 + Phase 2A + Wave L1).
pub const BLOCK_IR_CANONICAL_KERNEL_NAMES: [&str; 20] = [
    "laminar_rmsnorm_bf16",
    "laminar_post_norm_add_rmsnorm_bf16",
    "laminar_swiglu_bf16",
    "laminar_relu2_bf16",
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
    "laminar_gqa_attn_splitk_reduce",
    "laminar_qk_norm_rope_kv_append_bf16",
    "laminar_qk_norm_rope_kv_append_bf16_batched",
    "laminar_qk_norm_kv_append_nvfp4",
    "laminar_qk_norm_kv_append_nvfp4_batched",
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
    let sym = program_entry_symbol(program);
    let abi = program.kernel_abi()?;
    let launch = launch_from_program(program);

    let mut kernel = match &program.body {
        KernelBody::TileProgram(_) => match sym {
            "laminar_rmsnorm_bf16" => build_rmsnorm_bf16(sym, abi, launch),
            "laminar_post_norm_add_rmsnorm_bf16" => {
                build_post_norm_add_rmsnorm_bf16(sym, abi, launch)
            }
            "laminar_swiglu_bf16" => build_swiglu_bf16(sym, abi, launch),
            "laminar_relu2_bf16" => build_relu2_bf16(sym, abi, launch),
            "laminar_add_inplace_bf16" => build_add_inplace_bf16(sym, abi, launch),
            _ => return None,
        },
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
            _ => return None,
        },
        KernelBody::MoeDesc(m) if m.params.is_empty() && m.op == MoeOp::RouterTopK => {
            match m.router_mode {
                MoeRouterMode::SigmoidBias => build_moe_router_sigmoid_bias(sym, abi, launch, m),
                MoeRouterMode::Softmax => build_moe_router_softmax(sym, abi, launch),
                MoeRouterMode::Softmax256 => return None,
            }
        }
        KernelBody::AttentionDesc(a) if a.params.is_empty() => match a.op {
            AttentionOp::SplitkReduce if a.kv_enc == QuantEncoding::Bf16 => {
                build_gqa_attn_splitk_reduce(sym, abi, launch)
            }
            AttentionOp::QkNormKvAppend
                if a.kv_enc == QuantEncoding::Bf16
                    && a.qk_norm == QkNormKind::Weightless
                    && matches!(a.pos_enc, PosEncKind::RopeHalfSplit | PosEncKind::None) =>
            {
                build_qk_norm_rope_kv_append_bf16(
                    sym,
                    abi,
                    launch,
                    a.batch_mode == AttentionBatchMode::BatchedIndirect,
                )
            }
            AttentionOp::QkNormKvAppend
                if a.kv_enc == QuantEncoding::Nvfp4 && a.qk_norm == QkNormKind::Weightless =>
            {
                build_qk_norm_kv_append_nvfp4(
                    sym,
                    abi,
                    launch,
                    a.batch_mode == AttentionBatchMode::BatchedIndirect,
                )
            }
            _ => return None,
        },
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
                        let stmts = [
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
                        ];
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
        BlockExpr::Unary { expr: inner, .. }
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
            BlockStmt::Store { value, .. } => {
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
            LaneStmt::Store { value, .. } => {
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
            BlockStmt::Store { index, value, .. } => {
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
            LaneStmt::Store { index, value, .. } => {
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
            } => {
                bind_axis_in_expr(cond, axis, builtin);
                bind_axis_in_lane_stmts(then_body, axis, builtin);
                bind_axis_in_lane_stmts(else_body, axis, builtin);
            }
            LaneStmt::For {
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

fn launch_from_program(program: &KernelProgram) -> LaunchGeometry {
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
        KernelBody::AttentionDesc(a) if a.op == AttentionOp::SplitkReduce => {
            [a.num_q_heads as u32, 1, 1]
        }
        KernelBody::AttentionDesc(a) if a.op == AttentionOp::QkNormKvAppend => {
            [(a.num_q_heads + a.num_kv_heads) as u32, 1, 1]
        }
        _ => [1, 1, 1],
    };
    LaunchGeometry {
        block_dim: [sched.block_threads.max(32), 1, 1],
        default_grid,
        min_blocks_per_sm: sched.occupancy.min_blocks_per_sm,
        cluster_size: u32::from(cluster_size),
    }
}

fn mk_kernel(
    name: &str,
    abi: KernelAbi,
    launch: LaunchGeometry,
    shared_allocs: Vec<SharedAlloc>,
    body: Vec<BlockStmt>,
) -> BlockKernel {
    BlockKernel {
        name: name.to_owned(),
        abi,
        pdl_readonly_buffers: BTreeSet::new(),
        launch,
        pdl: PdlPolicy::disabled(),
        shared_allocs,
        body,
    }
}

// ============================================================================
// 1. laminar_rmsnorm_bf16
// ============================================================================

#[expect(
    clippy::too_many_lines,
    reason = "Encodes exact canonical RMSNorm (Standard and 1+w modes) in BlockIr."
)]
fn build_rmsnorm_bf16(name: &str, abi: KernelAbi, launch: LaunchGeometry) -> BlockKernel {
    let threads = launch.block_dim[0];
    let tid = BlockExpr::Builtin(BlockBuiltin::ThreadIdxX);
    let row = BlockExpr::var("row");
    let row_base = BlockExpr::var("row_base");

    let body = vec![
        BlockStmt::Let {
            name: "row".to_owned(),
            ty: BlockType::scalar(ScalarType::U32),
            expr: BlockExpr::Builtin(BlockBuiltin::BlockIdxX),
        },
        BlockStmt::UniformEarlyReturn {
            cond: row.clone().bin(BlockBinaryOp::Ge, BlockExpr::var("rows")),
        },
        BlockStmt::Let {
            name: "row_base".to_owned(),
            ty: BlockType::scalar(ScalarType::U64),
            expr: row.cast(ScalarType::U64).bin(
                BlockBinaryOp::Mul,
                BlockExpr::var("dim").cast(ScalarType::U64),
            ),
        },
        BlockStmt::Let {
            name: "ss".to_owned(),
            ty: BlockType::scalar(ScalarType::F32),
            expr: BlockExpr::f32_lit(0.0),
        },
        BlockStmt::LaneFor {
            var: "c".to_owned(),
            ty: ScalarType::U32,
            start: tid.clone(),
            end: BlockExpr::var("dim"),
            step: ForStep::Add(BlockExpr::u32_lit(threads)),
            unroll: None,
            body: vec![
                LaneStmt::Let {
                    name: "xv".to_owned(),
                    ty: BlockType::scalar(ScalarType::F32),
                    expr: BlockExpr::load_global(
                        "x",
                        ScalarType::Bf16,
                        row_base.clone().bin(
                            BlockBinaryOp::Add,
                            BlockExpr::var("c").cast(ScalarType::U64),
                        ),
                    )
                    .codec(CodecConvertOp::Bf16ToF32),
                },
                LaneStmt::Assign {
                    name: "ss".to_owned(),
                    expr: BlockExpr::fma(
                        BlockExpr::var("xv"),
                        BlockExpr::var("xv"),
                        BlockExpr::var("ss"),
                    ),
                },
            ],
        },
        BlockStmt::BlockReduce {
            dst: "total_ss".to_owned(),
            op: BlockReduceOp::Sum,
            value: BlockExpr::var("ss"),
            scratch: "s_red".to_owned(),
            width: threads,
            trailing_barrier: false,
        },
        BlockStmt::Let {
            name: "inv_rms".to_owned(),
            ty: BlockType::scalar(ScalarType::F32),
            expr: BlockExpr::var("total_ss")
                .bin(
                    BlockBinaryOp::Div,
                    BlockExpr::var("dim").cast(ScalarType::F32),
                )
                .bin(BlockBinaryOp::Add, BlockExpr::var("eps"))
                .unary(BlockUnaryOp::Rsqrt),
        },
        BlockStmt::LaneFor {
            var: "c".to_owned(),
            ty: ScalarType::U32,
            start: tid,
            end: BlockExpr::var("dim"),
            step: ForStep::Add(BlockExpr::u32_lit(threads)),
            unroll: None,
            body: vec![
                LaneStmt::Let {
                    name: "xv".to_owned(),
                    ty: BlockType::scalar(ScalarType::F32),
                    expr: BlockExpr::load_global(
                        "x",
                        ScalarType::Bf16,
                        row_base.clone().bin(
                            BlockBinaryOp::Add,
                            BlockExpr::var("c").cast(ScalarType::U64),
                        ),
                    )
                    .codec(CodecConvertOp::Bf16ToF32),
                },
                LaneStmt::Let {
                    name: "wt".to_owned(),
                    ty: BlockType::scalar(ScalarType::F32),
                    expr: BlockExpr::load_global(
                        "w",
                        ScalarType::Bf16,
                        BlockExpr::var("c").cast(ScalarType::U64),
                    )
                    .codec(CodecConvertOp::Bf16ToF32),
                },
                LaneStmt::Let {
                    name: "scale".to_owned(),
                    ty: BlockType::scalar(ScalarType::F32),
                    expr: BlockExpr::select(
                        BlockExpr::var("plus_one").bin(BlockBinaryOp::Ne, BlockExpr::u32_lit(0)),
                        BlockExpr::f32_lit(1.0).bin(BlockBinaryOp::Add, BlockExpr::var("wt")),
                        BlockExpr::var("wt"),
                    ),
                },
                LaneStmt::Store {
                    space: MemSpace::Global,
                    buf: "y".to_owned(),
                    elem_ty: ScalarType::Bf16,
                    index: row_base.bin(
                        BlockBinaryOp::Add,
                        BlockExpr::var("c").cast(ScalarType::U64),
                    ),
                    value: BlockExpr::var("xv")
                        .bin(BlockBinaryOp::Mul, BlockExpr::var("inv_rms"))
                        .bin(BlockBinaryOp::Mul, BlockExpr::var("scale"))
                        .codec(CodecConvertOp::F32ToBf16),
                    scope: AccessScope::DisjointPerLane,
                    align: AlignProof::Unaligned,
                },
            ],
        },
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
// 2. laminar_post_norm_add_rmsnorm_bf16
// ============================================================================

#[expect(
    clippy::too_many_lines,
    reason = "Encodes exact two-stage fused post-RMSNorm + residual add + optional next-RMSNorm with BF16 rounding."
)]
fn build_post_norm_add_rmsnorm_bf16(
    name: &str,
    abi: KernelAbi,
    launch: LaunchGeometry,
) -> BlockKernel {
    let threads = launch.block_dim[0];
    let tid = BlockExpr::Builtin(BlockBuiltin::ThreadIdxX);
    let row_base = BlockExpr::var("row_base");

    let body = vec![
        BlockStmt::Let {
            name: "row".to_owned(),
            ty: BlockType::scalar(ScalarType::U32),
            expr: BlockExpr::Builtin(BlockBuiltin::BlockIdxX),
        },
        BlockStmt::UniformEarlyReturn {
            cond: BlockExpr::var("row").bin(BlockBinaryOp::Ge, BlockExpr::var("rows")),
        },
        BlockStmt::Let {
            name: "row_base".to_owned(),
            ty: BlockType::scalar(ScalarType::U64),
            expr: BlockExpr::var("row").cast(ScalarType::U64).bin(
                BlockBinaryOp::Mul,
                BlockExpr::var("dim").cast(ScalarType::U64),
            ),
        },
        // Stage 1: post-RMSNorm sum of squares on sub_out.
        BlockStmt::Let {
            name: "ss_post".to_owned(),
            ty: BlockType::scalar(ScalarType::F32),
            expr: BlockExpr::f32_lit(0.0),
        },
        BlockStmt::LaneFor {
            var: "c".to_owned(),
            ty: ScalarType::U32,
            start: tid.clone(),
            end: BlockExpr::var("dim"),
            step: ForStep::Add(BlockExpr::u32_lit(threads)),
            unroll: None,
            body: vec![
                LaneStmt::Let {
                    name: "sr".to_owned(),
                    ty: BlockType::scalar(ScalarType::F32),
                    expr: BlockExpr::load_global(
                        "sub_out",
                        ScalarType::Bf16,
                        row_base.clone().bin(
                            BlockBinaryOp::Add,
                            BlockExpr::var("c").cast(ScalarType::U64),
                        ),
                    )
                    .codec(CodecConvertOp::Bf16ToF32),
                },
                LaneStmt::Assign {
                    name: "ss_post".to_owned(),
                    expr: BlockExpr::fma(
                        BlockExpr::var("sr"),
                        BlockExpr::var("sr"),
                        BlockExpr::var("ss_post"),
                    ),
                },
            ],
        },
        // Pass 2 automatically upgrades trailing_barrier = true because s_red is reused below!
        BlockStmt::BlockReduce {
            dst: "tot_post".to_owned(),
            op: BlockReduceOp::Sum,
            value: BlockExpr::var("ss_post"),
            scratch: "s_red".to_owned(),
            width: threads,
            trailing_barrier: false,
        },
        BlockStmt::Let {
            name: "inv_post".to_owned(),
            ty: BlockType::scalar(ScalarType::F32),
            expr: BlockExpr::var("tot_post")
                .bin(
                    BlockBinaryOp::Div,
                    BlockExpr::var("dim").cast(ScalarType::F32),
                )
                .bin(BlockBinaryOp::Add, BlockExpr::var("post_eps"))
                .unary(BlockUnaryOp::Rsqrt),
        },
        // Stage 2: residual = bf16(residual + bf16(sr * inv_post * (1 + w_post))), accumulate ss_next.
        BlockStmt::Let {
            name: "ss_next".to_owned(),
            ty: BlockType::scalar(ScalarType::F32),
            expr: BlockExpr::f32_lit(0.0),
        },
        BlockStmt::LaneFor {
            var: "c".to_owned(),
            ty: ScalarType::U32,
            start: tid.clone(),
            end: BlockExpr::var("dim"),
            step: ForStep::Add(BlockExpr::u32_lit(threads)),
            unroll: None,
            body: vec![
                LaneStmt::Let {
                    name: "idx".to_owned(),
                    ty: BlockType::scalar(ScalarType::U64),
                    expr: row_base.clone().bin(
                        BlockBinaryOp::Add,
                        BlockExpr::var("c").cast(ScalarType::U64),
                    ),
                },
                LaneStmt::Let {
                    name: "sr".to_owned(),
                    ty: BlockType::scalar(ScalarType::F32),
                    expr: BlockExpr::load_global(
                        "sub_out",
                        ScalarType::Bf16,
                        BlockExpr::var("idx"),
                    )
                    .codec(CodecConvertOp::Bf16ToF32),
                },
                LaneStmt::Let {
                    name: "wp".to_owned(),
                    ty: BlockType::scalar(ScalarType::F32),
                    expr: BlockExpr::load_global(
                        "w_post",
                        ScalarType::Bf16,
                        BlockExpr::var("c").cast(ScalarType::U64),
                    )
                    .codec(CodecConvertOp::Bf16ToF32),
                },
                LaneStmt::Let {
                    name: "post".to_owned(),
                    ty: BlockType::scalar(ScalarType::F32),
                    expr: BlockExpr::var("sr")
                        .bin(BlockBinaryOp::Mul, BlockExpr::var("inv_post"))
                        .bin(
                            BlockBinaryOp::Mul,
                            BlockExpr::f32_lit(1.0).bin(BlockBinaryOp::Add, BlockExpr::var("wp")),
                        )
                        .codec(CodecConvertOp::F32ToBf16)
                        .codec(CodecConvertOp::Bf16ToF32),
                },
                LaneStmt::Let {
                    name: "res_old".to_owned(),
                    ty: BlockType::scalar(ScalarType::F32),
                    expr: BlockExpr::load_global(
                        "residual",
                        ScalarType::Bf16,
                        BlockExpr::var("idx"),
                    )
                    .codec(CodecConvertOp::Bf16ToF32),
                },
                LaneStmt::Let {
                    name: "r_bf".to_owned(),
                    ty: BlockType::scalar(ScalarType::Bf16),
                    expr: BlockExpr::var("res_old")
                        .bin(BlockBinaryOp::Add, BlockExpr::var("post"))
                        .codec(CodecConvertOp::F32ToBf16),
                },
                LaneStmt::Store {
                    space: MemSpace::Global,
                    buf: "residual".to_owned(),
                    elem_ty: ScalarType::Bf16,
                    index: BlockExpr::var("idx"),
                    value: BlockExpr::var("r_bf"),
                    scope: AccessScope::DisjointPerLane,
                    align: AlignProof::Unaligned,
                },
                LaneStmt::Let {
                    name: "r_new".to_owned(),
                    ty: BlockType::scalar(ScalarType::F32),
                    expr: BlockExpr::var("r_bf").codec(CodecConvertOp::Bf16ToF32),
                },
                LaneStmt::Assign {
                    name: "ss_next".to_owned(),
                    expr: BlockExpr::fma(
                        BlockExpr::var("r_new"),
                        BlockExpr::var("r_new"),
                        BlockExpr::var("ss_next"),
                    ),
                },
            ],
        },
        BlockStmt::BlockReduce {
            dst: "tot_next".to_owned(),
            op: BlockReduceOp::Sum,
            value: BlockExpr::var("ss_next"),
            scratch: "s_red".to_owned(),
            width: threads,
            trailing_barrier: false,
        },
        BlockStmt::UniformIf {
            cond: BlockExpr::var("do_next").bin(BlockBinaryOp::Ne, BlockExpr::u32_lit(0)),
            then_body: vec![
                BlockStmt::Let {
                    name: "inv_next".to_owned(),
                    ty: BlockType::scalar(ScalarType::F32),
                    expr: BlockExpr::var("tot_next")
                        .bin(
                            BlockBinaryOp::Div,
                            BlockExpr::var("dim").cast(ScalarType::F32),
                        )
                        .bin(BlockBinaryOp::Add, BlockExpr::var("next_eps"))
                        .unary(BlockUnaryOp::Rsqrt),
                },
                BlockStmt::LaneFor {
                    var: "c".to_owned(),
                    ty: ScalarType::U32,
                    start: tid,
                    end: BlockExpr::var("dim"),
                    step: ForStep::Add(BlockExpr::u32_lit(threads)),
                    unroll: None,
                    body: vec![
                        LaneStmt::Let {
                            name: "idx".to_owned(),
                            ty: BlockType::scalar(ScalarType::U64),
                            expr: row_base.bin(
                                BlockBinaryOp::Add,
                                BlockExpr::var("c").cast(ScalarType::U64),
                            ),
                        },
                        LaneStmt::Let {
                            name: "rv".to_owned(),
                            ty: BlockType::scalar(ScalarType::F32),
                            expr: BlockExpr::load_global(
                                "residual",
                                ScalarType::Bf16,
                                BlockExpr::var("idx"),
                            )
                            .codec(CodecConvertOp::Bf16ToF32),
                        },
                        LaneStmt::Let {
                            name: "wn".to_owned(),
                            ty: BlockType::scalar(ScalarType::F32),
                            expr: BlockExpr::load_global(
                                "w_next",
                                ScalarType::Bf16,
                                BlockExpr::var("c").cast(ScalarType::U64),
                            )
                            .codec(CodecConvertOp::Bf16ToF32),
                        },
                        LaneStmt::Store {
                            space: MemSpace::Global,
                            buf: "out_normed".to_owned(),
                            elem_ty: ScalarType::Bf16,
                            index: BlockExpr::var("idx"),
                            value: BlockExpr::var("rv")
                                .bin(BlockBinaryOp::Mul, BlockExpr::var("inv_next"))
                                .bin(
                                    BlockBinaryOp::Mul,
                                    BlockExpr::f32_lit(1.0)
                                        .bin(BlockBinaryOp::Add, BlockExpr::var("wn")),
                                )
                                .codec(CodecConvertOp::F32ToBf16),
                            scope: AccessScope::DisjointPerLane,
                            align: AlignProof::Unaligned,
                        },
                    ],
                },
            ],
            else_body: Vec::new(),
        },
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
// 3. laminar_swiglu_bf16
// ============================================================================

fn build_swiglu_bf16(name: &str, abi: KernelAbi, launch: LaunchGeometry) -> BlockKernel {
    let threads = launch.block_dim[0];
    let start_idx = BlockExpr::Builtin(BlockBuiltin::BlockIdxX)
        .bin(BlockBinaryOp::Mul, BlockExpr::u32_lit(threads))
        .bin(
            BlockBinaryOp::Add,
            BlockExpr::Builtin(BlockBuiltin::ThreadIdxX),
        );
    let stride = BlockExpr::Builtin(BlockBuiltin::GridDimX)
        .bin(BlockBinaryOp::Mul, BlockExpr::u32_lit(threads));

    let body = vec![BlockStmt::LaneFor {
        var: "idx".to_owned(),
        ty: ScalarType::U32,
        start: start_idx,
        end: BlockExpr::var("n_elems"),
        step: ForStep::Add(stride),
        unroll: None,
        body: vec![
            LaneStmt::Let {
                name: "g".to_owned(),
                ty: BlockType::scalar(ScalarType::F32),
                expr: BlockExpr::load_global(
                    "gate",
                    ScalarType::Bf16,
                    BlockExpr::var("idx").cast(ScalarType::U64),
                )
                .codec(CodecConvertOp::Bf16ToF32),
            },
            LaneStmt::Let {
                name: "u".to_owned(),
                ty: BlockType::scalar(ScalarType::F32),
                expr: BlockExpr::load_global(
                    "up",
                    ScalarType::Bf16,
                    BlockExpr::var("idx").cast(ScalarType::U64),
                )
                .codec(CodecConvertOp::Bf16ToF32),
            },
            LaneStmt::Store {
                space: MemSpace::Global,
                buf: "y".to_owned(),
                elem_ty: ScalarType::Bf16,
                index: BlockExpr::var("idx").cast(ScalarType::U64),
                value: BlockExpr::var("g")
                    .unary(BlockUnaryOp::Silu)
                    .bin(BlockBinaryOp::Mul, BlockExpr::var("u"))
                    .codec(CodecConvertOp::F32ToBf16),
                scope: AccessScope::DisjointPerLane,
                align: AlignProof::Unaligned,
            },
        ],
    }];

    mk_kernel(name, abi, launch, Vec::new(), body)
}

// ============================================================================
// 3b. laminar_relu2_bf16
// ============================================================================

fn build_relu2_bf16(name: &str, abi: KernelAbi, launch: LaunchGeometry) -> BlockKernel {
    let threads = launch.block_dim[0];
    let start_idx = BlockExpr::Builtin(BlockBuiltin::BlockIdxX)
        .bin(BlockBinaryOp::Mul, BlockExpr::u32_lit(threads))
        .bin(
            BlockBinaryOp::Add,
            BlockExpr::Builtin(BlockBuiltin::ThreadIdxX),
        );
    let stride = BlockExpr::Builtin(BlockBuiltin::GridDimX)
        .bin(BlockBinaryOp::Mul, BlockExpr::u32_lit(threads));

    let body = vec![BlockStmt::LaneFor {
        var: "idx".to_owned(),
        ty: ScalarType::U32,
        start: start_idx,
        end: BlockExpr::var("n_elems"),
        step: ForStep::Add(stride),
        unroll: None,
        body: vec![
            LaneStmt::Let {
                name: "xv".to_owned(),
                ty: BlockType::scalar(ScalarType::F32),
                expr: BlockExpr::load_global(
                    "x",
                    ScalarType::Bf16,
                    BlockExpr::var("idx").cast(ScalarType::U64),
                )
                .codec(CodecConvertOp::Bf16ToF32),
            },
            LaneStmt::Let {
                name: "r".to_owned(),
                ty: BlockType::scalar(ScalarType::F32),
                expr: BlockExpr::var("xv").bin(BlockBinaryOp::Max, BlockExpr::f32_lit(0.0)),
            },
            LaneStmt::Store {
                space: MemSpace::Global,
                buf: "y".to_owned(),
                elem_ty: ScalarType::Bf16,
                index: BlockExpr::var("idx").cast(ScalarType::U64),
                value: BlockExpr::var("r")
                    .bin(BlockBinaryOp::Mul, BlockExpr::var("r"))
                    .codec(CodecConvertOp::F32ToBf16),
                scope: AccessScope::DisjointPerLane,
                align: AlignProof::Unaligned,
            },
        ],
    }];

    mk_kernel(name, abi, launch, Vec::new(), body)
}

// ============================================================================
// 4. laminar_add_inplace_bf16
// ============================================================================

fn build_add_inplace_bf16(name: &str, abi: KernelAbi, launch: LaunchGeometry) -> BlockKernel {
    let threads = launch.block_dim[0];
    let start_idx = BlockExpr::Builtin(BlockBuiltin::BlockIdxX)
        .bin(BlockBinaryOp::Mul, BlockExpr::u32_lit(threads))
        .bin(
            BlockBinaryOp::Add,
            BlockExpr::Builtin(BlockBuiltin::ThreadIdxX),
        );
    let stride = BlockExpr::Builtin(BlockBuiltin::GridDimX)
        .bin(BlockBinaryOp::Mul, BlockExpr::u32_lit(threads));

    let body = vec![BlockStmt::LaneFor {
        var: "idx".to_owned(),
        ty: ScalarType::U32,
        start: start_idx,
        end: BlockExpr::var("n_elems"),
        step: ForStep::Add(stride),
        unroll: None,
        body: vec![
            LaneStmt::Let {
                name: "av".to_owned(),
                ty: BlockType::scalar(ScalarType::F32),
                expr: BlockExpr::load_global(
                    "a",
                    ScalarType::Bf16,
                    BlockExpr::var("idx").cast(ScalarType::U64),
                )
                .codec(CodecConvertOp::Bf16ToF32),
            },
            LaneStmt::Let {
                name: "bv".to_owned(),
                ty: BlockType::scalar(ScalarType::F32),
                expr: BlockExpr::load_global(
                    "b",
                    ScalarType::Bf16,
                    BlockExpr::var("idx").cast(ScalarType::U64),
                )
                .codec(CodecConvertOp::Bf16ToF32),
            },
            LaneStmt::Store {
                space: MemSpace::Global,
                buf: "a".to_owned(),
                elem_ty: ScalarType::Bf16,
                index: BlockExpr::var("idx").cast(ScalarType::U64),
                value: BlockExpr::var("av")
                    .bin(BlockBinaryOp::Add, BlockExpr::var("bv"))
                    .codec(CodecConvertOp::F32ToBf16),
                scope: AccessScope::DisjointPerLane,
                align: AlignProof::Unaligned,
            },
        ],
    }];

    mk_kernel(name, abi, launch, Vec::new(), body)
}

// ============================================================================
// 5. laminar_embed_nvfp4_bf16 (uses verified BlockQuantAccess!)
// ============================================================================

#[expect(
    clippy::too_many_lines,
    reason = "Encodes exact NVFP4 embedding dequant via verified BlockQuantAccess + optional weightless RMSNorm."
)]
fn build_embed_nvfp4_bf16(name: &str, abi: KernelAbi, launch: LaunchGeometry) -> BlockKernel {
    let threads = launch.block_dim[0];
    let tid = BlockExpr::Builtin(BlockBuiltin::ThreadIdxX);

    let quant_elem = |elem_offset: u32| {
        let c_expr = if elem_offset == 0 {
            BlockExpr::var("c")
        } else {
            BlockExpr::var("c").bin(BlockBinaryOp::Add, BlockExpr::u32_lit(elem_offset))
        };
        BlockExpr::QuantRead(Box::new(BlockQuantAccess {
            label: format!("embed_nvfp4_e{elem_offset}"),
            format: QuantEncoding::Nvfp4,
            data_buf: "w_u8".to_owned(),
            scale_buf: "sc_u8".to_owned(),
            outer_scale: Some(Box::new(BlockExpr::var("gs2"))),
            data_base: Box::new(BlockExpr::var("w_base")),
            scale_base: Box::new(BlockExpr::var("s_base")),
            block_index: Box::new(
                BlockExpr::var("c").bin(BlockBinaryOp::Shr, BlockExpr::u32_lit(4)),
            ),
            n_blocks: Box::new(
                BlockExpr::var("hidden").bin(BlockBinaryOp::Shr, BlockExpr::u32_lit(4)),
            ),
            elem_in_block: Box::new(c_expr.bin(BlockBinaryOp::BitAnd, BlockExpr::u32_lit(15))),
            decode_mode: QuantDecodeMode::LutF32,
            predicated: false,
        }))
    };

    let body = vec![
        BlockStmt::Let {
            name: "row".to_owned(),
            ty: BlockType::scalar(ScalarType::U32),
            expr: BlockExpr::Builtin(BlockBuiltin::BlockIdxX),
        },
        BlockStmt::UniformEarlyReturn {
            cond: BlockExpr::var("row").bin(BlockBinaryOp::Ge, BlockExpr::var("n_toks")),
        },
        BlockStmt::Let {
            name: "tok".to_owned(),
            ty: BlockType::scalar(ScalarType::U64),
            expr: BlockExpr::load_global(
                "token_ids",
                ScalarType::U32,
                BlockExpr::var("row").cast(ScalarType::U64),
            )
            .cast(ScalarType::U64),
        },
        BlockStmt::Let {
            name: "w_base".to_owned(),
            ty: BlockType::scalar(ScalarType::U64),
            expr: BlockExpr::var("tok").bin(
                BlockBinaryOp::Mul,
                BlockExpr::var("hidden")
                    .bin(BlockBinaryOp::Shr, BlockExpr::u32_lit(1))
                    .cast(ScalarType::U64),
            ),
        },
        BlockStmt::Let {
            name: "s_base".to_owned(),
            ty: BlockType::scalar(ScalarType::U64),
            expr: BlockExpr::var("tok").bin(
                BlockBinaryOp::Mul,
                BlockExpr::var("hidden")
                    .bin(BlockBinaryOp::Shr, BlockExpr::u32_lit(4))
                    .cast(ScalarType::U64),
            ),
        },
        BlockStmt::Let {
            name: "y_base".to_owned(),
            ty: BlockType::scalar(ScalarType::U64),
            expr: BlockExpr::var("row").cast(ScalarType::U64).bin(
                BlockBinaryOp::Mul,
                BlockExpr::var("hidden").cast(ScalarType::U64),
            ),
        },
        BlockStmt::Let {
            name: "ss".to_owned(),
            ty: BlockType::scalar(ScalarType::F32),
            expr: BlockExpr::f32_lit(0.0),
        },
        BlockStmt::LaneFor {
            var: "c".to_owned(),
            ty: ScalarType::U32,
            start: tid.clone().bin(BlockBinaryOp::Mul, BlockExpr::u32_lit(2)),
            end: BlockExpr::var("hidden"),
            step: ForStep::Add(BlockExpr::u32_lit(threads * 2)),
            unroll: None,
            body: vec![
                LaneStmt::Let {
                    name: "v0".to_owned(),
                    ty: BlockType::scalar(ScalarType::F32),
                    expr: quant_elem(0),
                },
                LaneStmt::Let {
                    name: "v1".to_owned(),
                    ty: BlockType::scalar(ScalarType::F32),
                    expr: quant_elem(1),
                },
                LaneStmt::Store {
                    space: MemSpace::Global,
                    buf: "y".to_owned(),
                    elem_ty: ScalarType::Bf16,
                    index: BlockExpr::var("y_base").bin(
                        BlockBinaryOp::Add,
                        BlockExpr::var("c").cast(ScalarType::U64),
                    ),
                    value: BlockExpr::var("v0").codec(CodecConvertOp::F32ToBf16),
                    scope: AccessScope::DisjointPerLane,
                    align: AlignProof::Unaligned,
                },
                LaneStmt::Store {
                    space: MemSpace::Global,
                    buf: "y".to_owned(),
                    elem_ty: ScalarType::Bf16,
                    index: BlockExpr::var("y_base").bin(
                        BlockBinaryOp::Add,
                        BlockExpr::var("c")
                            .bin(BlockBinaryOp::Add, BlockExpr::u32_lit(1))
                            .cast(ScalarType::U64),
                    ),
                    value: BlockExpr::var("v1").codec(CodecConvertOp::F32ToBf16),
                    scope: AccessScope::DisjointPerLane,
                    align: AlignProof::Unaligned,
                },
                LaneStmt::Assign {
                    name: "ss".to_owned(),
                    expr: BlockExpr::fma(
                        BlockExpr::var("v1"),
                        BlockExpr::var("v1"),
                        BlockExpr::fma(
                            BlockExpr::var("v0"),
                            BlockExpr::var("v0"),
                            BlockExpr::var("ss"),
                        ),
                    ),
                },
            ],
        },
        BlockStmt::UniformIf {
            cond: BlockExpr::var("apply_norm").bin(BlockBinaryOp::Ne, BlockExpr::u32_lit(0)),
            then_body: vec![
                BlockStmt::BlockReduce {
                    dst: "total_ss".to_owned(),
                    op: BlockReduceOp::Sum,
                    value: BlockExpr::var("ss"),
                    scratch: "s_red".to_owned(),
                    width: threads,
                    trailing_barrier: false,
                },
                BlockStmt::Let {
                    name: "inv".to_owned(),
                    ty: BlockType::scalar(ScalarType::F32),
                    expr: BlockExpr::var("total_ss")
                        .bin(
                            BlockBinaryOp::Div,
                            BlockExpr::var("hidden").cast(ScalarType::F32),
                        )
                        .bin(BlockBinaryOp::Add, BlockExpr::var("eps"))
                        .unary(BlockUnaryOp::Rsqrt),
                },
                BlockStmt::LaneFor {
                    var: "c".to_owned(),
                    ty: ScalarType::U32,
                    start: tid,
                    end: BlockExpr::var("hidden"),
                    step: ForStep::Add(BlockExpr::u32_lit(threads)),
                    unroll: None,
                    body: vec![
                        LaneStmt::Let {
                            name: "idx".to_owned(),
                            ty: BlockType::scalar(ScalarType::U64),
                            expr: BlockExpr::var("y_base").bin(
                                BlockBinaryOp::Add,
                                BlockExpr::var("c").cast(ScalarType::U64),
                            ),
                        },
                        LaneStmt::Let {
                            name: "yv".to_owned(),
                            ty: BlockType::scalar(ScalarType::F32),
                            expr: BlockExpr::load_global(
                                "y",
                                ScalarType::Bf16,
                                BlockExpr::var("idx"),
                            )
                            .codec(CodecConvertOp::Bf16ToF32),
                        },
                        LaneStmt::Store {
                            space: MemSpace::Global,
                            buf: "y".to_owned(),
                            elem_ty: ScalarType::Bf16,
                            index: BlockExpr::var("idx"),
                            value: BlockExpr::var("yv")
                                .bin(BlockBinaryOp::Mul, BlockExpr::var("inv"))
                                .codec(CodecConvertOp::F32ToBf16),
                            scope: AccessScope::DisjointPerLane,
                            align: AlignProof::Unaligned,
                        },
                    ],
                },
            ],
            else_body: Vec::new(),
        },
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
    reason = "Encodes exact deterministic lowest-index tie-breaking argmax with tree reduction and Pass-2 barrier synthesis."
)]
fn build_argmax_f32(name: &str, abi: KernelAbi, launch: LaunchGeometry) -> BlockKernel {
    let threads = launch.block_dim[0];
    let tid = BlockExpr::Builtin(BlockBuiltin::ThreadIdxX);
    let sent_idx = BlockExpr::u32_lit(u32::MAX);

    let body = vec![
        BlockStmt::Let {
            name: "row".to_owned(),
            ty: BlockType::scalar(ScalarType::U32),
            expr: BlockExpr::Builtin(BlockBuiltin::BlockIdxX),
        },
        BlockStmt::UniformEarlyReturn {
            cond: BlockExpr::var("row").bin(BlockBinaryOp::Ge, BlockExpr::var("n_rows")),
        },
        BlockStmt::Let {
            name: "base".to_owned(),
            ty: BlockType::scalar(ScalarType::U64),
            expr: BlockExpr::var("row").cast(ScalarType::U64).bin(
                BlockBinaryOp::Mul,
                BlockExpr::var("vocab").cast(ScalarType::U64),
            ),
        },
        BlockStmt::Let {
            name: "best_v".to_owned(),
            ty: BlockType::scalar(ScalarType::F32),
            expr: BlockExpr::f32_lit(-3.402_823_5e38),
        },
        BlockStmt::Let {
            name: "best_i".to_owned(),
            ty: BlockType::scalar(ScalarType::U32),
            expr: sent_idx.clone(),
        },
        BlockStmt::LaneFor {
            var: "i".to_owned(),
            ty: ScalarType::U32,
            start: tid.clone(),
            end: BlockExpr::var("vocab"),
            step: ForStep::Add(BlockExpr::u32_lit(threads)),
            unroll: None,
            body: vec![
                LaneStmt::Let {
                    name: "v".to_owned(),
                    ty: BlockType::scalar(ScalarType::F32),
                    expr: BlockExpr::load_global(
                        "logits",
                        ScalarType::F32,
                        BlockExpr::var("base").bin(
                            BlockBinaryOp::Add,
                            BlockExpr::var("i").cast(ScalarType::U64),
                        ),
                    ),
                },
                LaneStmt::If {
                    cond: BlockExpr::var("best_i")
                        .bin(BlockBinaryOp::Eq, sent_idx.clone())
                        .bin(
                            BlockBinaryOp::Or,
                            BlockExpr::var("v")
                                .bin(BlockBinaryOp::Gt, BlockExpr::var("best_v"))
                                .bin(
                                    BlockBinaryOp::Or,
                                    BlockExpr::var("v")
                                        .bin(BlockBinaryOp::Eq, BlockExpr::var("best_v"))
                                        .bin(
                                            BlockBinaryOp::And,
                                            BlockExpr::var("i")
                                                .bin(BlockBinaryOp::Lt, BlockExpr::var("best_i")),
                                        ),
                                ),
                        ),
                    then_body: vec![
                        LaneStmt::Assign {
                            name: "best_v".to_owned(),
                            expr: BlockExpr::var("v"),
                        },
                        LaneStmt::Assign {
                            name: "best_i".to_owned(),
                            expr: BlockExpr::var("i"),
                        },
                    ],
                    else_body: Vec::new(),
                },
            ],
        },
        BlockStmt::Store {
            space: MemSpace::Shared,
            buf: "s_v".to_owned(),
            elem_ty: ScalarType::F32,
            index: tid.clone(),
            value: BlockExpr::var("best_v"),
            scope: AccessScope::DisjointPerLane,
            align: AlignProof::Unaligned,
        },
        BlockStmt::Store {
            space: MemSpace::Shared,
            buf: "s_i".to_owned(),
            elem_ty: ScalarType::U32,
            index: tid.clone(),
            value: BlockExpr::var("best_i"),
            scope: AccessScope::DisjointPerLane,
            align: AlignProof::Unaligned,
        },
        BlockStmt::Sync(SyncOp::cta_shared()),
        BlockStmt::UniformFor {
            var: "stride".to_owned(),
            ty: ScalarType::U32,
            start: BlockExpr::u32_lit(threads / 2),
            end: BlockExpr::u32_lit(0),
            step: ForStep::Shr(1),
            unroll: None,
            body: vec![
                BlockStmt::LanePredicated {
                    cond: tid.clone().bin(BlockBinaryOp::Lt, BlockExpr::var("stride")),
                    body: vec![
                        LaneStmt::Let {
                            name: "oi".to_owned(),
                            ty: BlockType::scalar(ScalarType::U32),
                            expr: BlockExpr::load_shared(
                                "s_i",
                                ScalarType::U32,
                                tid.clone()
                                    .bin(BlockBinaryOp::Add, BlockExpr::var("stride")),
                                AccessScope::DisjointPerLane,
                            ),
                        },
                        LaneStmt::Let {
                            name: "ov".to_owned(),
                            ty: BlockType::scalar(ScalarType::F32),
                            expr: BlockExpr::load_shared(
                                "s_v",
                                ScalarType::F32,
                                tid.clone()
                                    .bin(BlockBinaryOp::Add, BlockExpr::var("stride")),
                                AccessScope::DisjointPerLane,
                            ),
                        },
                        LaneStmt::Let {
                            name: "ci".to_owned(),
                            ty: BlockType::scalar(ScalarType::U32),
                            expr: BlockExpr::load_shared(
                                "s_i",
                                ScalarType::U32,
                                tid.clone(),
                                AccessScope::DisjointPerLane,
                            ),
                        },
                        LaneStmt::Let {
                            name: "cv".to_owned(),
                            ty: BlockType::scalar(ScalarType::F32),
                            expr: BlockExpr::load_shared(
                                "s_v",
                                ScalarType::F32,
                                tid.clone(),
                                AccessScope::DisjointPerLane,
                            ),
                        },
                        LaneStmt::If {
                            cond: BlockExpr::var("oi")
                                .bin(BlockBinaryOp::Ne, sent_idx.clone())
                                .bin(
                                    BlockBinaryOp::And,
                                    BlockExpr::var("ci")
                                        .bin(BlockBinaryOp::Eq, sent_idx.clone())
                                        .bin(
                                            BlockBinaryOp::Or,
                                            BlockExpr::var("ov")
                                                .bin(BlockBinaryOp::Gt, BlockExpr::var("cv"))
                                                .bin(
                                                    BlockBinaryOp::Or,
                                                    BlockExpr::var("ov")
                                                        .bin(
                                                            BlockBinaryOp::Eq,
                                                            BlockExpr::var("cv"),
                                                        )
                                                        .bin(
                                                            BlockBinaryOp::And,
                                                            BlockExpr::var("oi").bin(
                                                                BlockBinaryOp::Lt,
                                                                BlockExpr::var("ci"),
                                                            ),
                                                        ),
                                                ),
                                        ),
                                ),
                            then_body: vec![
                                LaneStmt::Store {
                                    space: MemSpace::Shared,
                                    buf: "s_v".to_owned(),
                                    elem_ty: ScalarType::F32,
                                    index: tid.clone(),
                                    value: BlockExpr::var("ov"),
                                    scope: AccessScope::DisjointPerLane,
                                    align: AlignProof::Unaligned,
                                },
                                LaneStmt::Store {
                                    space: MemSpace::Shared,
                                    buf: "s_i".to_owned(),
                                    elem_ty: ScalarType::U32,
                                    index: tid.clone(),
                                    value: BlockExpr::var("oi"),
                                    scope: AccessScope::DisjointPerLane,
                                    align: AlignProof::Unaligned,
                                },
                            ],
                            else_body: Vec::new(),
                        },
                    ],
                },
                // Trailing barrier inside UniformFor prevents WAR race across iterations!
                BlockStmt::Sync(SyncOp::cta_shared()),
            ],
        },
        BlockStmt::LanePredicated {
            cond: tid.bin(BlockBinaryOp::Eq, BlockExpr::u32_lit(0)),
            body: vec![
                LaneStmt::Let {
                    name: "win".to_owned(),
                    ty: BlockType::scalar(ScalarType::U32),
                    expr: BlockExpr::load_shared(
                        "s_i",
                        ScalarType::U32,
                        BlockExpr::u32_lit(0),
                        AccessScope::SingleThread,
                    ),
                },
                LaneStmt::Store {
                    space: MemSpace::Global,
                    buf: "out_ids".to_owned(),
                    elem_ty: ScalarType::U32,
                    index: BlockExpr::var("row").cast(ScalarType::U64),
                    value: BlockExpr::select(
                        BlockExpr::var("win").bin(BlockBinaryOp::Eq, sent_idx),
                        BlockExpr::u32_lit(0),
                        BlockExpr::var("win"),
                    ),
                    scope: AccessScope::SingleThread,
                    align: AlignProof::Unaligned,
                },
            ],
        },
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
    let tid = BlockExpr::Builtin(BlockBuiltin::ThreadIdxX);
    let fmax = BlockExpr::f32_lit(3.402_823_5e38);

    let body = vec![
        BlockStmt::Let {
            name: "row".to_owned(),
            ty: BlockType::scalar(ScalarType::U32),
            expr: BlockExpr::Builtin(BlockBuiltin::BlockIdxX),
        },
        BlockStmt::UniformEarlyReturn {
            cond: BlockExpr::var("row").bin(BlockBinaryOp::Ge, BlockExpr::var("m")),
        },
        BlockStmt::Let {
            name: "x_base".to_owned(),
            ty: BlockType::scalar(ScalarType::U64),
            expr: BlockExpr::var("row").cast(ScalarType::U64).bin(
                BlockBinaryOp::Mul,
                BlockExpr::var("k").cast(ScalarType::U64),
            ),
        },
        BlockStmt::Let {
            name: "n_blk".to_owned(),
            ty: BlockType::scalar(ScalarType::U32),
            expr: BlockExpr::var("k").bin(BlockBinaryOp::Shr, BlockExpr::u32_lit(4)),
        },
        BlockStmt::Let {
            name: "half_k".to_owned(),
            ty: BlockType::scalar(ScalarType::U32),
            expr: BlockExpr::var("k").bin(BlockBinaryOp::Shr, BlockExpr::u32_lit(1)),
        },
        BlockStmt::Let {
            name: "amax".to_owned(),
            ty: BlockType::scalar(ScalarType::F32),
            expr: BlockExpr::f32_lit(0.0),
        },
        BlockStmt::LaneFor {
            var: "c".to_owned(),
            ty: ScalarType::U32,
            start: tid.clone(),
            end: BlockExpr::var("k"),
            step: ForStep::Add(BlockExpr::u32_lit(threads)),
            unroll: None,
            body: vec![
                LaneStmt::Let {
                    name: "av".to_owned(),
                    ty: BlockType::scalar(ScalarType::F32),
                    expr: BlockExpr::load_global(
                        "x",
                        ScalarType::Bf16,
                        BlockExpr::var("x_base").bin(
                            BlockBinaryOp::Add,
                            BlockExpr::var("c").cast(ScalarType::U64),
                        ),
                    )
                    .codec(CodecConvertOp::Bf16ToF32)
                    .unary(BlockUnaryOp::Abs),
                },
                LaneStmt::Assign {
                    name: "amax".to_owned(),
                    expr: BlockExpr::var("amax").bin(BlockBinaryOp::Max, BlockExpr::var("av")),
                },
            ],
        },
        BlockStmt::BlockReduce {
            dst: "row_amax".to_owned(),
            op: BlockReduceOp::Max,
            value: BlockExpr::var("amax"),
            scratch: "s_red".to_owned(),
            width: threads,
            trailing_barrier: false,
        },
        BlockStmt::Let {
            name: "encoder".to_owned(),
            ty: BlockType::scalar(ScalarType::F32),
            expr: BlockExpr::select(
                BlockExpr::var("row_amax").bin(BlockBinaryOp::Gt, BlockExpr::f32_lit(0.0)),
                BlockExpr::f32_lit(1536.0)
                    .bin(BlockBinaryOp::Div, BlockExpr::var("row_amax"))
                    .bin(BlockBinaryOp::Min, fmax.clone()),
                fmax.clone(),
            ),
        },
        BlockStmt::Let {
            name: "decoder".to_owned(),
            ty: BlockType::scalar(ScalarType::F32),
            expr: BlockExpr::f32_lit(1.0).bin(BlockBinaryOp::Div, BlockExpr::var("encoder")),
        },
        BlockStmt::Let {
            name: "outer".to_owned(),
            ty: BlockType::scalar(ScalarType::F32),
            expr: BlockExpr::var("row_amax")
                .bin(BlockBinaryOp::Mul, BlockExpr::f32_lit(1.0 / 1536.0)),
        },
        BlockStmt::LanePredicated {
            cond: tid.clone().bin(BlockBinaryOp::Eq, BlockExpr::u32_lit(0)),
            body: vec![LaneStmt::Store {
                space: MemSpace::Global,
                buf: "x_outer".to_owned(),
                elem_ty: ScalarType::F32,
                index: BlockExpr::var("row").cast(ScalarType::U64),
                value: BlockExpr::var("outer"),
                scope: AccessScope::SingleThread,
                align: AlignProof::Unaligned,
            }],
        },
        BlockStmt::Let {
            name: "enc6".to_owned(),
            ty: BlockType::scalar(ScalarType::F32),
            expr: BlockExpr::var("encoder").bin(BlockBinaryOp::Mul, BlockExpr::f32_lit(1.0 / 6.0)),
        },
        BlockStmt::Let {
            name: "enc4".to_owned(),
            ty: BlockType::scalar(ScalarType::F32),
            expr: BlockExpr::var("encoder").bin(BlockBinaryOp::Mul, BlockExpr::f32_lit(0.25)),
        },
        BlockStmt::Let {
            name: "u8_base".to_owned(),
            ty: BlockType::scalar(ScalarType::U64),
            expr: BlockExpr::var("row").cast(ScalarType::U64).bin(
                BlockBinaryOp::Mul,
                BlockExpr::var("half_k").cast(ScalarType::U64),
            ),
        },
        BlockStmt::Let {
            name: "sc_base".to_owned(),
            ty: BlockType::scalar(ScalarType::U64),
            expr: BlockExpr::var("row").cast(ScalarType::U64).bin(
                BlockBinaryOp::Mul,
                BlockExpr::var("n_blk").cast(ScalarType::U64),
            ),
        },
        BlockStmt::LaneFor {
            var: "b".to_owned(),
            ty: ScalarType::U32,
            start: tid,
            end: BlockExpr::var("n_blk"),
            step: ForStep::Add(BlockExpr::u32_lit(threads)),
            unroll: None,
            body: vec![
                LaneStmt::LocalArray {
                    name: "blk".to_owned(),
                    elem_ty: ScalarType::F32,
                    len: 16,
                },
                LaneStmt::Let {
                    name: "bmax".to_owned(),
                    ty: BlockType::scalar(ScalarType::F32),
                    expr: BlockExpr::f32_lit(0.0),
                },
                LaneStmt::For {
                    var: "j".to_owned(),
                    ty: ScalarType::U32,
                    start: BlockExpr::u32_lit(0),
                    end: BlockExpr::u32_lit(16),
                    step: ForStep::Add(BlockExpr::u32_lit(1)),
                    unroll: Some(0),
                    body: vec![
                        LaneStmt::Let {
                            name: "v".to_owned(),
                            ty: BlockType::scalar(ScalarType::F32),
                            expr: BlockExpr::load_global(
                                "x",
                                ScalarType::Bf16,
                                BlockExpr::var("x_base").bin(
                                    BlockBinaryOp::Add,
                                    BlockExpr::var("b")
                                        .bin(BlockBinaryOp::Mul, BlockExpr::u32_lit(16))
                                        .bin(BlockBinaryOp::Add, BlockExpr::var("j"))
                                        .cast(ScalarType::U64),
                                ),
                            )
                            .codec(CodecConvertOp::Bf16ToF32),
                        },
                        LaneStmt::Store {
                            space: MemSpace::Register,
                            buf: "blk".to_owned(),
                            elem_ty: ScalarType::F32,
                            index: BlockExpr::var("j"),
                            value: BlockExpr::var("v"),
                            scope: AccessScope::DisjointPerLane,
                            align: AlignProof::Unaligned,
                        },
                        LaneStmt::Assign {
                            name: "bmax".to_owned(),
                            expr: BlockExpr::var("bmax").bin(
                                BlockBinaryOp::Max,
                                BlockExpr::var("v").unary(BlockUnaryOp::Abs),
                            ),
                        },
                    ],
                },
                LaneStmt::Let {
                    name: "sc6_b".to_owned(),
                    ty: BlockType::scalar(ScalarType::U8),
                    expr: BlockExpr::var("bmax")
                        .bin(BlockBinaryOp::Mul, BlockExpr::var("enc6"))
                        .bin(BlockBinaryOp::Min, BlockExpr::f32_lit(448.0))
                        .codec(CodecConvertOp::F32ToE4m3),
                },
                LaneStmt::Let {
                    name: "sc4_b".to_owned(),
                    ty: BlockType::scalar(ScalarType::U8),
                    expr: BlockExpr::var("bmax")
                        .bin(BlockBinaryOp::Mul, BlockExpr::var("enc4"))
                        .bin(BlockBinaryOp::Min, BlockExpr::f32_lit(448.0))
                        .codec(CodecConvertOp::F32ToE4m3),
                },
                LaneStmt::Let {
                    name: "sc6".to_owned(),
                    ty: BlockType::scalar(ScalarType::F32),
                    expr: BlockExpr::var("sc6_b").codec(CodecConvertOp::E4m3ToF32),
                },
                LaneStmt::Let {
                    name: "sc4".to_owned(),
                    ty: BlockType::scalar(ScalarType::F32),
                    expr: BlockExpr::var("sc4_b").codec(CodecConvertOp::E4m3ToF32),
                },
                LaneStmt::Let {
                    name: "sd6".to_owned(),
                    ty: BlockType::scalar(ScalarType::F32),
                    expr: BlockExpr::var("sc6").bin(BlockBinaryOp::Mul, BlockExpr::var("decoder")),
                },
                LaneStmt::Let {
                    name: "sd4".to_owned(),
                    ty: BlockType::scalar(ScalarType::F32),
                    expr: BlockExpr::var("sc4").bin(BlockBinaryOp::Mul, BlockExpr::var("decoder")),
                },
                LaneStmt::Let {
                    name: "inv6".to_owned(),
                    ty: BlockType::scalar(ScalarType::F32),
                    expr: BlockExpr::select(
                        BlockExpr::var("sd6").bin(BlockBinaryOp::Gt, BlockExpr::f32_lit(0.0)),
                        BlockExpr::f32_lit(1.0)
                            .bin(BlockBinaryOp::Div, BlockExpr::var("sd6"))
                            .bin(BlockBinaryOp::Min, fmax.clone()),
                        fmax.clone(),
                    ),
                },
                LaneStmt::Let {
                    name: "inv4".to_owned(),
                    ty: BlockType::scalar(ScalarType::F32),
                    expr: BlockExpr::select(
                        BlockExpr::var("sd4").bin(BlockBinaryOp::Gt, BlockExpr::f32_lit(0.0)),
                        BlockExpr::f32_lit(1.0)
                            .bin(BlockBinaryOp::Div, BlockExpr::var("sd4"))
                            .bin(BlockBinaryOp::Min, fmax.clone()),
                        fmax,
                    ),
                },
                LaneStmt::Let {
                    name: "e6".to_owned(),
                    ty: BlockType::scalar(ScalarType::F32),
                    expr: BlockExpr::f32_lit(0.0),
                },
                LaneStmt::Let {
                    name: "e4".to_owned(),
                    ty: BlockType::scalar(ScalarType::F32),
                    expr: BlockExpr::f32_lit(0.0),
                },
                LaneStmt::LocalArray {
                    name: "p6".to_owned(),
                    elem_ty: ScalarType::U8,
                    len: 8,
                },
                LaneStmt::LocalArray {
                    name: "p4".to_owned(),
                    elem_ty: ScalarType::U8,
                    len: 8,
                },
                LaneStmt::For {
                    var: "j".to_owned(),
                    ty: ScalarType::U32,
                    start: BlockExpr::u32_lit(0),
                    end: BlockExpr::u32_lit(8),
                    step: ForStep::Add(BlockExpr::u32_lit(1)),
                    unroll: Some(0),
                    body: vec![
                        LaneStmt::Let {
                            name: "x0".to_owned(),
                            ty: BlockType::scalar(ScalarType::F32),
                            expr: BlockExpr::load_local(
                                "blk",
                                ScalarType::F32,
                                BlockExpr::var("j").bin(BlockBinaryOp::Mul, BlockExpr::u32_lit(2)),
                            ),
                        },
                        LaneStmt::Let {
                            name: "x1".to_owned(),
                            ty: BlockType::scalar(ScalarType::F32),
                            expr: BlockExpr::load_local(
                                "blk",
                                ScalarType::F32,
                                BlockExpr::var("j")
                                    .bin(BlockBinaryOp::Mul, BlockExpr::u32_lit(2))
                                    .bin(BlockBinaryOp::Add, BlockExpr::u32_lit(1)),
                            ),
                        },
                        LaneStmt::Let {
                            name: "a0".to_owned(),
                            ty: BlockType::scalar(ScalarType::U8),
                            expr: BlockExpr::var("x0")
                                .bin(BlockBinaryOp::Mul, BlockExpr::var("inv6"))
                                .codec(CodecConvertOp::F32ToE2m1Nibble),
                        },
                        LaneStmt::Let {
                            name: "a1".to_owned(),
                            ty: BlockType::scalar(ScalarType::U8),
                            expr: BlockExpr::var("x1")
                                .bin(BlockBinaryOp::Mul, BlockExpr::var("inv6"))
                                .codec(CodecConvertOp::F32ToE2m1Nibble),
                        },
                        LaneStmt::Store {
                            space: MemSpace::Register,
                            buf: "p6".to_owned(),
                            elem_ty: ScalarType::U8,
                            index: BlockExpr::var("j"),
                            value: BlockExpr::var("a0")
                                .cast(ScalarType::U32)
                                .bin(
                                    BlockBinaryOp::BitOr,
                                    BlockExpr::var("a1")
                                        .cast(ScalarType::U32)
                                        .bin(BlockBinaryOp::Shl, BlockExpr::u32_lit(4)),
                                )
                                .cast(ScalarType::U8),
                            scope: AccessScope::DisjointPerLane,
                            align: AlignProof::Unaligned,
                        },
                        LaneStmt::Let {
                            name: "d0".to_owned(),
                            ty: BlockType::scalar(ScalarType::F32),
                            expr: BlockExpr::var("a0")
                                .codec(CodecConvertOp::E2m1NibbleToF32)
                                .bin(BlockBinaryOp::Mul, BlockExpr::var("sc6"))
                                .bin(BlockBinaryOp::Mul, BlockExpr::var("outer"))
                                .bin(BlockBinaryOp::Sub, BlockExpr::var("x0")),
                        },
                        LaneStmt::Let {
                            name: "d1".to_owned(),
                            ty: BlockType::scalar(ScalarType::F32),
                            expr: BlockExpr::var("a1")
                                .codec(CodecConvertOp::E2m1NibbleToF32)
                                .bin(BlockBinaryOp::Mul, BlockExpr::var("sc6"))
                                .bin(BlockBinaryOp::Mul, BlockExpr::var("outer"))
                                .bin(BlockBinaryOp::Sub, BlockExpr::var("x1")),
                        },
                        LaneStmt::Assign {
                            name: "e6".to_owned(),
                            expr: BlockExpr::fma(
                                BlockExpr::var("d0"),
                                BlockExpr::var("d0"),
                                BlockExpr::fma(
                                    BlockExpr::var("d1"),
                                    BlockExpr::var("d1"),
                                    BlockExpr::var("e6"),
                                ),
                            ),
                        },
                        LaneStmt::Let {
                            name: "b0".to_owned(),
                            ty: BlockType::scalar(ScalarType::U8),
                            expr: BlockExpr::var("x0")
                                .bin(BlockBinaryOp::Mul, BlockExpr::var("inv4"))
                                .codec(CodecConvertOp::F32ToE2m1Nibble),
                        },
                        LaneStmt::Let {
                            name: "b1".to_owned(),
                            ty: BlockType::scalar(ScalarType::U8),
                            expr: BlockExpr::var("x1")
                                .bin(BlockBinaryOp::Mul, BlockExpr::var("inv4"))
                                .codec(CodecConvertOp::F32ToE2m1Nibble),
                        },
                        LaneStmt::Store {
                            space: MemSpace::Register,
                            buf: "p4".to_owned(),
                            elem_ty: ScalarType::U8,
                            index: BlockExpr::var("j"),
                            value: BlockExpr::var("b0")
                                .cast(ScalarType::U32)
                                .bin(
                                    BlockBinaryOp::BitOr,
                                    BlockExpr::var("b1")
                                        .cast(ScalarType::U32)
                                        .bin(BlockBinaryOp::Shl, BlockExpr::u32_lit(4)),
                                )
                                .cast(ScalarType::U8),
                            scope: AccessScope::DisjointPerLane,
                            align: AlignProof::Unaligned,
                        },
                        LaneStmt::Let {
                            name: "q0".to_owned(),
                            ty: BlockType::scalar(ScalarType::F32),
                            expr: BlockExpr::var("b0")
                                .codec(CodecConvertOp::E2m1NibbleToF32)
                                .bin(BlockBinaryOp::Mul, BlockExpr::var("sc4"))
                                .bin(BlockBinaryOp::Mul, BlockExpr::var("outer"))
                                .bin(BlockBinaryOp::Sub, BlockExpr::var("x0")),
                        },
                        LaneStmt::Let {
                            name: "q1".to_owned(),
                            ty: BlockType::scalar(ScalarType::F32),
                            expr: BlockExpr::var("b1")
                                .codec(CodecConvertOp::E2m1NibbleToF32)
                                .bin(BlockBinaryOp::Mul, BlockExpr::var("sc4"))
                                .bin(BlockBinaryOp::Mul, BlockExpr::var("outer"))
                                .bin(BlockBinaryOp::Sub, BlockExpr::var("x1")),
                        },
                        LaneStmt::Assign {
                            name: "e4".to_owned(),
                            expr: BlockExpr::fma(
                                BlockExpr::var("q0"),
                                BlockExpr::var("q0"),
                                BlockExpr::fma(
                                    BlockExpr::var("q1"),
                                    BlockExpr::var("q1"),
                                    BlockExpr::var("e4"),
                                ),
                            ),
                        },
                    ],
                },
                LaneStmt::Let {
                    name: "use4".to_owned(),
                    ty: BlockType::scalar(ScalarType::Bool),
                    expr: BlockExpr::var("e4").bin(BlockBinaryOp::Lt, BlockExpr::var("e6")),
                },
                LaneStmt::Store {
                    space: MemSpace::Global,
                    buf: "x_sc".to_owned(),
                    elem_ty: ScalarType::U8,
                    index: BlockExpr::var("sc_base").bin(
                        BlockBinaryOp::Add,
                        BlockExpr::var("b").cast(ScalarType::U64),
                    ),
                    value: BlockExpr::select(
                        BlockExpr::var("use4"),
                        BlockExpr::var("sc4_b"),
                        BlockExpr::var("sc6_b"),
                    ),
                    scope: AccessScope::DisjointPerLane,
                    align: AlignProof::Unaligned,
                },
                LaneStmt::For {
                    var: "j".to_owned(),
                    ty: ScalarType::U32,
                    start: BlockExpr::u32_lit(0),
                    end: BlockExpr::u32_lit(8),
                    step: ForStep::Add(BlockExpr::u32_lit(1)),
                    unroll: Some(0),
                    body: vec![LaneStmt::Store {
                        space: MemSpace::Global,
                        buf: "x_u8".to_owned(),
                        elem_ty: ScalarType::U8,
                        index: BlockExpr::var("u8_base").bin(
                            BlockBinaryOp::Add,
                            BlockExpr::var("b")
                                .bin(BlockBinaryOp::Mul, BlockExpr::u32_lit(8))
                                .bin(BlockBinaryOp::Add, BlockExpr::var("j"))
                                .cast(ScalarType::U64),
                        ),
                        value: BlockExpr::select(
                            BlockExpr::var("use4"),
                            BlockExpr::load_local("p4", ScalarType::U8, BlockExpr::var("j")),
                            BlockExpr::load_local("p6", ScalarType::U8, BlockExpr::var("j")),
                        ),
                        scope: AccessScope::DisjointPerLane,
                        align: AlignProof::Unaligned,
                    }],
                },
            ],
        },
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

#[expect(
    clippy::too_many_lines,
    reason = "Encodes exact per-row dynamic FP8 E4M3 activation quantization in BlockIr."
)]
fn build_quant_act_fp8_e4m3(name: &str, abi: KernelAbi, launch: LaunchGeometry) -> BlockKernel {
    let threads = launch.block_dim[0];
    let tid = BlockExpr::Builtin(BlockBuiltin::ThreadIdxX);

    let body = vec![
        BlockStmt::Let {
            name: "row".to_owned(),
            ty: BlockType::scalar(ScalarType::U32),
            expr: BlockExpr::Builtin(BlockBuiltin::BlockIdxX),
        },
        BlockStmt::UniformEarlyReturn {
            cond: BlockExpr::var("row").bin(BlockBinaryOp::Ge, BlockExpr::var("m")),
        },
        BlockStmt::Let {
            name: "base".to_owned(),
            ty: BlockType::scalar(ScalarType::U64),
            expr: BlockExpr::var("row").cast(ScalarType::U64).bin(
                BlockBinaryOp::Mul,
                BlockExpr::var("k").cast(ScalarType::U64),
            ),
        },
        BlockStmt::Let {
            name: "amax".to_owned(),
            ty: BlockType::scalar(ScalarType::F32),
            expr: BlockExpr::f32_lit(0.0),
        },
        BlockStmt::LaneFor {
            var: "c".to_owned(),
            ty: ScalarType::U32,
            start: tid.clone(),
            end: BlockExpr::var("k"),
            step: ForStep::Add(BlockExpr::u32_lit(threads)),
            unroll: None,
            body: vec![
                LaneStmt::Let {
                    name: "av".to_owned(),
                    ty: BlockType::scalar(ScalarType::F32),
                    expr: BlockExpr::load_global(
                        "x",
                        ScalarType::Bf16,
                        BlockExpr::var("base").bin(
                            BlockBinaryOp::Add,
                            BlockExpr::var("c").cast(ScalarType::U64),
                        ),
                    )
                    .codec(CodecConvertOp::Bf16ToF32)
                    .unary(BlockUnaryOp::Abs),
                },
                LaneStmt::Assign {
                    name: "amax".to_owned(),
                    expr: BlockExpr::var("amax").bin(BlockBinaryOp::Max, BlockExpr::var("av")),
                },
            ],
        },
        BlockStmt::BlockReduce {
            dst: "row_amax".to_owned(),
            op: BlockReduceOp::Max,
            value: BlockExpr::var("amax"),
            scratch: "s_red".to_owned(),
            width: threads,
            trailing_barrier: false,
        },
        BlockStmt::Let {
            name: "sc".to_owned(),
            ty: BlockType::scalar(ScalarType::F32),
            expr: BlockExpr::var("row_amax")
                .bin(BlockBinaryOp::Mul, BlockExpr::f32_lit(1.0 / 240.0))
                .bin(BlockBinaryOp::Max, BlockExpr::f32_lit(1e-12)),
        },
        BlockStmt::Let {
            name: "inv_sc".to_owned(),
            ty: BlockType::scalar(ScalarType::F32),
            expr: BlockExpr::f32_lit(1.0).bin(BlockBinaryOp::Div, BlockExpr::var("sc")),
        },
        BlockStmt::LanePredicated {
            cond: tid.clone().bin(BlockBinaryOp::Eq, BlockExpr::u32_lit(0)),
            body: vec![LaneStmt::Store {
                space: MemSpace::Global,
                buf: "x_scale".to_owned(),
                elem_ty: ScalarType::F32,
                index: BlockExpr::var("row").cast(ScalarType::U64),
                value: BlockExpr::var("sc"),
                scope: AccessScope::SingleThread,
                align: AlignProof::Unaligned,
            }],
        },
        BlockStmt::LaneFor {
            var: "c".to_owned(),
            ty: ScalarType::U32,
            start: tid,
            end: BlockExpr::var("k"),
            step: ForStep::Add(BlockExpr::u32_lit(threads)),
            unroll: None,
            body: vec![
                LaneStmt::Let {
                    name: "idx".to_owned(),
                    ty: BlockType::scalar(ScalarType::U64),
                    expr: BlockExpr::var("base").bin(
                        BlockBinaryOp::Add,
                        BlockExpr::var("c").cast(ScalarType::U64),
                    ),
                },
                LaneStmt::Let {
                    name: "xv".to_owned(),
                    ty: BlockType::scalar(ScalarType::F32),
                    expr: BlockExpr::load_global("x", ScalarType::Bf16, BlockExpr::var("idx"))
                        .codec(CodecConvertOp::Bf16ToF32),
                },
                LaneStmt::Store {
                    space: MemSpace::Global,
                    buf: "x_fp8".to_owned(),
                    elem_ty: ScalarType::U8,
                    index: BlockExpr::var("idx"),
                    value: BlockExpr::var("xv")
                        .bin(BlockBinaryOp::Mul, BlockExpr::var("inv_sc"))
                        .codec(CodecConvertOp::F32ToE4m3),
                    scope: AccessScope::DisjointPerLane,
                    align: AlignProof::Unaligned,
                },
            ],
        },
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

#[expect(
    clippy::too_many_lines,
    reason = "Encodes exact DFlash-2 grouped 2-tap dynamic convolution in BlockIr."
)]
fn build_dflash_conv_apply(name: &str, abi: KernelAbi, launch: LaunchGeometry) -> BlockKernel {
    let threads = launch.block_dim[0];
    let body = vec![
        BlockStmt::Let {
            name: "r".to_owned(),
            ty: BlockType::scalar(ScalarType::U32),
            expr: BlockExpr::Builtin(BlockBuiltin::BlockIdxY),
        },
        BlockStmt::UniformEarlyReturn {
            cond: BlockExpr::var("r").bin(BlockBinaryOp::Ge, BlockExpr::var("block_len")),
        },
        BlockStmt::Let {
            name: "c".to_owned(),
            ty: BlockType::scalar(ScalarType::U32),
            expr: BlockExpr::Builtin(BlockBuiltin::BlockIdxX)
                .bin(BlockBinaryOp::Mul, BlockExpr::u32_lit(threads))
                .bin(
                    BlockBinaryOp::Add,
                    BlockExpr::Builtin(BlockBuiltin::ThreadIdxX),
                ),
        },
        BlockStmt::LanePredicated {
            cond: BlockExpr::var("c").bin(BlockBinaryOp::Lt, BlockExpr::var("hidden")),
            body: vec![
                LaneStmt::Let {
                    name: "num_groups".to_owned(),
                    ty: BlockType::scalar(ScalarType::U32),
                    expr: BlockExpr::var("hidden")
                        .bin(BlockBinaryOp::Div, BlockExpr::var("group_size")),
                },
                LaneStmt::Let {
                    name: "g".to_owned(),
                    ty: BlockType::scalar(ScalarType::U32),
                    expr: BlockExpr::var("c").bin(BlockBinaryOp::Div, BlockExpr::var("group_size")),
                },
                LaneStmt::Let {
                    name: "b_base".to_owned(),
                    ty: BlockType::scalar(ScalarType::U32),
                    expr: BlockExpr::var("side")
                        .bin(BlockBinaryOp::Mul, BlockExpr::u32_lit(2))
                        .bin(BlockBinaryOp::Mul, BlockExpr::var("hidden")),
                },
                LaneStmt::Let {
                    name: "d_base".to_owned(),
                    ty: BlockType::scalar(ScalarType::U32),
                    expr: BlockExpr::var("r")
                        .bin(BlockBinaryOp::Mul, BlockExpr::u32_lit(4))
                        .bin(
                            BlockBinaryOp::Add,
                            BlockExpr::var("side").bin(BlockBinaryOp::Mul, BlockExpr::u32_lit(2)),
                        )
                        .bin(BlockBinaryOp::Mul, BlockExpr::var("num_groups")),
                },
                LaneStmt::Let {
                    name: "c0".to_owned(),
                    ty: BlockType::scalar(ScalarType::F32),
                    expr: BlockExpr::load_global(
                        "base_k",
                        ScalarType::Bf16,
                        BlockExpr::var("b_base")
                            .bin(BlockBinaryOp::Add, BlockExpr::var("c"))
                            .cast(ScalarType::U64),
                    )
                    .codec(CodecConvertOp::Bf16ToF32)
                    .bin(
                        BlockBinaryOp::Add,
                        BlockExpr::load_global(
                            "delta",
                            ScalarType::Bf16,
                            BlockExpr::var("d_base")
                                .bin(BlockBinaryOp::Add, BlockExpr::var("g"))
                                .cast(ScalarType::U64),
                        )
                        .codec(CodecConvertOp::Bf16ToF32),
                    ),
                },
                LaneStmt::Let {
                    name: "c1".to_owned(),
                    ty: BlockType::scalar(ScalarType::F32),
                    expr: BlockExpr::load_global(
                        "base_k",
                        ScalarType::Bf16,
                        BlockExpr::var("b_base")
                            .bin(BlockBinaryOp::Add, BlockExpr::var("hidden"))
                            .bin(BlockBinaryOp::Add, BlockExpr::var("c"))
                            .cast(ScalarType::U64),
                    )
                    .codec(CodecConvertOp::Bf16ToF32)
                    .bin(
                        BlockBinaryOp::Add,
                        BlockExpr::load_global(
                            "delta",
                            ScalarType::Bf16,
                            BlockExpr::var("d_base")
                                .bin(BlockBinaryOp::Add, BlockExpr::var("num_groups"))
                                .bin(BlockBinaryOp::Add, BlockExpr::var("g"))
                                .cast(ScalarType::U64),
                        )
                        .codec(CodecConvertOp::Bf16ToF32),
                    ),
                },
                LaneStmt::Let {
                    name: "cur_off".to_owned(),
                    ty: BlockType::scalar(ScalarType::U64),
                    expr: BlockExpr::var("r")
                        .cast(ScalarType::U64)
                        .bin(
                            BlockBinaryOp::Mul,
                            BlockExpr::var("hidden").cast(ScalarType::U64),
                        )
                        .bin(
                            BlockBinaryOp::Add,
                            BlockExpr::var("c").cast(ScalarType::U64),
                        ),
                },
                LaneStmt::Let {
                    name: "acc".to_owned(),
                    ty: BlockType::scalar(ScalarType::F32),
                    expr: BlockExpr::var("c0").bin(
                        BlockBinaryOp::Mul,
                        BlockExpr::load_global("x", ScalarType::Bf16, BlockExpr::var("cur_off"))
                            .codec(CodecConvertOp::Bf16ToF32),
                    ),
                },
                LaneStmt::If {
                    cond: BlockExpr::var("r").bin(BlockBinaryOp::Gt, BlockExpr::u32_lit(0)),
                    then_body: vec![LaneStmt::Assign {
                        name: "acc".to_owned(),
                        expr: BlockExpr::fma(
                            BlockExpr::var("c1"),
                            BlockExpr::load_global(
                                "x",
                                ScalarType::Bf16,
                                BlockExpr::var("r")
                                    .bin(BlockBinaryOp::Sub, BlockExpr::u32_lit(1))
                                    .cast(ScalarType::U64)
                                    .bin(
                                        BlockBinaryOp::Mul,
                                        BlockExpr::var("hidden").cast(ScalarType::U64),
                                    )
                                    .bin(
                                        BlockBinaryOp::Add,
                                        BlockExpr::var("c").cast(ScalarType::U64),
                                    ),
                            )
                            .codec(CodecConvertOp::Bf16ToF32),
                            BlockExpr::var("acc"),
                        ),
                    }],
                    else_body: Vec::new(),
                },
                LaneStmt::Store {
                    space: MemSpace::Global,
                    buf: "y".to_owned(),
                    elem_ty: ScalarType::Bf16,
                    index: BlockExpr::var("cur_off"),
                    value: BlockExpr::var("acc").codec(CodecConvertOp::F32ToBf16),
                    scope: AccessScope::DisjointPerLane,
                    align: AlignProof::Unaligned,
                },
            ],
        },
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
        LaneStmt::Let {
            name: "src_off".to_owned(),
            ty: BlockType::scalar(ScalarType::U64),
            expr: BlockExpr::var("r")
                .cast(ScalarType::U64)
                .bin(
                    BlockBinaryOp::Mul,
                    BlockExpr::var("hidden").cast(ScalarType::U64),
                )
                .bin(
                    BlockBinaryOp::Add,
                    BlockExpr::var("c").cast(ScalarType::U64),
                ),
        },
        LaneStmt::Let {
            name: "dst_base".to_owned(),
            ty: BlockType::scalar(ScalarType::U64),
            expr: BlockExpr::var("r")
                .cast(ScalarType::U64)
                .bin(
                    BlockBinaryOp::Mul,
                    BlockExpr::u64_lit(u64::from(n_taps)).bin(
                        BlockBinaryOp::Mul,
                        BlockExpr::var("hidden").cast(ScalarType::U64),
                    ),
                )
                .bin(
                    BlockBinaryOp::Add,
                    BlockExpr::var("c").cast(ScalarType::U64),
                ),
        },
    ];
    for i in 0..spec.num_taps {
        lane_body.push(LaneStmt::Store {
            space: MemSpace::Global,
            buf: "packed".to_owned(),
            elem_ty: ScalarType::Bf16,
            index: BlockExpr::var("dst_base").bin(
                BlockBinaryOp::Add,
                BlockExpr::u64_lit(i as u64).bin(
                    BlockBinaryOp::Mul,
                    BlockExpr::var("hidden").cast(ScalarType::U64),
                ),
            ),
            value: BlockExpr::load_global(
                format!("tap{i}"),
                ScalarType::Bf16,
                BlockExpr::var("src_off"),
            ),
            scope: AccessScope::DisjointPerLane,
            align: AlignProof::Unaligned,
        });
    }

    let body = vec![
        BlockStmt::Let {
            name: "r".to_owned(),
            ty: BlockType::scalar(ScalarType::U32),
            expr: BlockExpr::Builtin(BlockBuiltin::BlockIdxY),
        },
        BlockStmt::UniformEarlyReturn {
            cond: BlockExpr::var("r").bin(BlockBinaryOp::Ge, BlockExpr::var("n_toks")),
        },
        BlockStmt::Let {
            name: "c".to_owned(),
            ty: BlockType::scalar(ScalarType::U32),
            expr: BlockExpr::Builtin(BlockBuiltin::BlockIdxX)
                .bin(BlockBinaryOp::Mul, BlockExpr::u32_lit(threads))
                .bin(
                    BlockBinaryOp::Add,
                    BlockExpr::Builtin(BlockBuiltin::ThreadIdxX),
                ),
        },
        BlockStmt::LanePredicated {
            cond: BlockExpr::var("c").bin(BlockBinaryOp::Lt, BlockExpr::var("hidden")),
            body: lane_body,
        },
    ];

    mk_kernel(name, abi, launch, Vec::new(), body)
}

// ============================================================================
// 11. laminar_dflash_selector_score
// ============================================================================

#[expect(
    clippy::too_many_lines,
    reason = "Encodes exact DFlash-2 bilinear candidate transition lattice scoring in BlockIr."
)]
fn build_dflash_selector_score(
    name: &str,
    abi: KernelAbi,
    mut launch: LaunchGeometry,
    spec: &DflashSpec,
) -> BlockKernel {
    launch.default_grid = [spec.max_top_k as u32, 1, 1];
    let threads = launch.block_dim[0];
    let tid = BlockExpr::Builtin(BlockBuiltin::ThreadIdxX);

    let body = vec![
        BlockStmt::Let {
            name: "p_idx".to_owned(),
            ty: BlockType::scalar(ScalarType::U32),
            expr: BlockExpr::Builtin(BlockBuiltin::BlockIdxX),
        },
        BlockStmt::Let {
            name: "e".to_owned(),
            ty: BlockType::scalar(ScalarType::U32),
            expr: BlockExpr::Builtin(BlockBuiltin::BlockIdxY),
        },
        BlockStmt::UniformEarlyReturn {
            cond: BlockExpr::var("e")
                .bin(BlockBinaryOp::Ge, BlockExpr::var("n_slots"))
                .bin(
                    BlockBinaryOp::Or,
                    BlockExpr::var("p_idx").bin(BlockBinaryOp::Ge, BlockExpr::var("top_k")),
                ),
        },
        BlockStmt::UniformEarlyReturn {
            cond: BlockExpr::var("e")
                .bin(BlockBinaryOp::Eq, BlockExpr::u32_lit(0))
                .bin(
                    BlockBinaryOp::And,
                    BlockExpr::var("p_idx").bin(BlockBinaryOp::Gt, BlockExpr::u32_lit(0)),
                ),
        },
        BlockStmt::Let {
            name: "pred_tok".to_owned(),
            ty: BlockType::scalar(ScalarType::U32),
            expr: BlockExpr::var("anchor_tok"),
        },
        BlockStmt::UniformIf {
            cond: BlockExpr::var("e").bin(BlockBinaryOp::Gt, BlockExpr::u32_lit(0)),
            then_body: vec![BlockStmt::Assign {
                name: "pred_tok".to_owned(),
                expr: BlockExpr::load_global(
                    "cand_ids",
                    ScalarType::U32,
                    BlockExpr::var("e")
                        .bin(BlockBinaryOp::Sub, BlockExpr::u32_lit(1))
                        .bin(BlockBinaryOp::Mul, BlockExpr::var("top_k"))
                        .bin(BlockBinaryOp::Add, BlockExpr::var("p_idx"))
                        .cast(ScalarType::U64),
                ),
            }],
            else_body: Vec::new(),
        },
        BlockStmt::Let {
            name: "ph".to_owned(),
            ty: BlockType::scalar(ScalarType::F32),
            expr: BlockExpr::f32_lit(0.0),
        },
        BlockStmt::LanePredicated {
            cond: tid.clone().bin(BlockBinaryOp::Lt, BlockExpr::var("rank")),
            body: vec![LaneStmt::Assign {
                name: "ph".to_owned(),
                expr: BlockExpr::load_global(
                    "pred_cb",
                    ScalarType::Bf16,
                    BlockExpr::var("pred_tok")
                        .cast(ScalarType::U64)
                        .bin(
                            BlockBinaryOp::Mul,
                            BlockExpr::var("rank").cast(ScalarType::U64),
                        )
                        .bin(BlockBinaryOp::Add, tid.clone().cast(ScalarType::U64)),
                )
                .codec(CodecConvertOp::Bf16ToF32)
                .bin(
                    BlockBinaryOp::Mul,
                    BlockExpr::load_global(
                        "h_proj",
                        ScalarType::Bf16,
                        BlockExpr::var("e")
                            .cast(ScalarType::U64)
                            .bin(
                                BlockBinaryOp::Mul,
                                BlockExpr::var("rank").cast(ScalarType::U64),
                            )
                            .bin(BlockBinaryOp::Add, tid.clone().cast(ScalarType::U64)),
                    )
                    .codec(CodecConvertOp::Bf16ToF32),
                ),
            }],
        },
        BlockStmt::UniformFor {
            var: "c".to_owned(),
            ty: ScalarType::U32,
            start: BlockExpr::u32_lit(0),
            end: BlockExpr::var("top_k"),
            step: ForStep::Add(BlockExpr::u32_lit(1)),
            unroll: None,
            body: vec![
                BlockStmt::Let {
                    name: "succ_tok".to_owned(),
                    ty: BlockType::scalar(ScalarType::U32),
                    expr: BlockExpr::load_global(
                        "cand_ids",
                        ScalarType::U32,
                        BlockExpr::var("e")
                            .bin(BlockBinaryOp::Mul, BlockExpr::var("top_k"))
                            .bin(BlockBinaryOp::Add, BlockExpr::var("c"))
                            .cast(ScalarType::U64),
                    ),
                },
                BlockStmt::Let {
                    name: "prod".to_owned(),
                    ty: BlockType::scalar(ScalarType::F32),
                    expr: BlockExpr::f32_lit(0.0),
                },
                BlockStmt::LanePredicated {
                    cond: tid.clone().bin(BlockBinaryOp::Lt, BlockExpr::var("rank")),
                    body: vec![LaneStmt::Assign {
                        name: "prod".to_owned(),
                        expr: BlockExpr::var("ph").bin(
                            BlockBinaryOp::Mul,
                            BlockExpr::load_global(
                                "succ_cb",
                                ScalarType::Bf16,
                                BlockExpr::var("succ_tok")
                                    .cast(ScalarType::U64)
                                    .bin(
                                        BlockBinaryOp::Mul,
                                        BlockExpr::var("rank").cast(ScalarType::U64),
                                    )
                                    .bin(BlockBinaryOp::Add, tid.clone().cast(ScalarType::U64)),
                            )
                            .codec(CodecConvertOp::Bf16ToF32),
                        ),
                    }],
                },
                // Pass 2 automatically upgrades trailing_barrier = true inside UniformFor!
                BlockStmt::BlockReduce {
                    dst: "tot".to_owned(),
                    op: BlockReduceOp::Sum,
                    value: BlockExpr::var("prod"),
                    scratch: "s_red".to_owned(),
                    width: threads,
                    trailing_barrier: false,
                },
                BlockStmt::LanePredicated {
                    cond: tid.clone().bin(BlockBinaryOp::Eq, BlockExpr::u32_lit(0)),
                    body: vec![LaneStmt::Store {
                        space: MemSpace::Global,
                        buf: "scores_out".to_owned(),
                        elem_ty: ScalarType::F32,
                        index: BlockExpr::var("e")
                            .bin(BlockBinaryOp::Mul, BlockExpr::var("top_k"))
                            .bin(BlockBinaryOp::Add, BlockExpr::var("p_idx"))
                            .bin(BlockBinaryOp::Mul, BlockExpr::var("top_k"))
                            .bin(BlockBinaryOp::Add, BlockExpr::var("c"))
                            .cast(ScalarType::U64),
                        value: BlockExpr::load_global(
                            "unary_logits",
                            ScalarType::F32,
                            BlockExpr::var("e")
                                .bin(BlockBinaryOp::Mul, BlockExpr::var("top_k"))
                                .bin(BlockBinaryOp::Add, BlockExpr::var("c"))
                                .cast(ScalarType::U64),
                        )
                        .bin(BlockBinaryOp::Add, BlockExpr::var("tot")),
                        scope: AccessScope::SingleThread,
                        align: AlignProof::Unaligned,
                    }],
                },
            ],
        },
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
    let tid = BlockExpr::Builtin(BlockBuiltin::ThreadIdxX);
    let neg_inf = BlockExpr::f32_lit(-1.0e30);

    let body = vec![
        BlockStmt::Let {
            name: "row".to_owned(),
            ty: BlockType::scalar(ScalarType::U32),
            expr: BlockExpr::Builtin(BlockBuiltin::BlockIdxX),
        },
        BlockStmt::UniformEarlyReturn {
            cond: BlockExpr::var("row").bin(BlockBinaryOp::Ge, BlockExpr::var("n_rows")),
        },
        BlockStmt::Let {
            name: "base".to_owned(),
            ty: BlockType::scalar(ScalarType::U64),
            expr: BlockExpr::var("row").cast(ScalarType::U64).bin(
                BlockBinaryOp::Mul,
                BlockExpr::var("vocab").cast(ScalarType::U64),
            ),
        },
        BlockStmt::Let {
            name: "lv0".to_owned(),
            ty: BlockType::scalar(ScalarType::F32),
            expr: neg_inf.clone(),
        },
        BlockStmt::Let {
            name: "lv1".to_owned(),
            ty: BlockType::scalar(ScalarType::F32),
            expr: neg_inf.clone(),
        },
        BlockStmt::Let {
            name: "lv2".to_owned(),
            ty: BlockType::scalar(ScalarType::F32),
            expr: neg_inf.clone(),
        },
        BlockStmt::Let {
            name: "lv3".to_owned(),
            ty: BlockType::scalar(ScalarType::F32),
            expr: neg_inf.clone(),
        },
        BlockStmt::Let {
            name: "li0".to_owned(),
            ty: BlockType::scalar(ScalarType::U32),
            expr: BlockExpr::u32_lit(0),
        },
        BlockStmt::Let {
            name: "li1".to_owned(),
            ty: BlockType::scalar(ScalarType::U32),
            expr: BlockExpr::u32_lit(0),
        },
        BlockStmt::Let {
            name: "li2".to_owned(),
            ty: BlockType::scalar(ScalarType::U32),
            expr: BlockExpr::u32_lit(0),
        },
        BlockStmt::Let {
            name: "li3".to_owned(),
            ty: BlockType::scalar(ScalarType::U32),
            expr: BlockExpr::u32_lit(0),
        },
        BlockStmt::LaneFor {
            var: "i".to_owned(),
            ty: ScalarType::U32,
            start: tid.clone(),
            end: BlockExpr::var("vocab"),
            step: ForStep::Add(BlockExpr::u32_lit(threads)),
            unroll: None,
            body: vec![
                LaneStmt::Let {
                    name: "v".to_owned(),
                    ty: BlockType::scalar(ScalarType::F32),
                    expr: BlockExpr::load_global(
                        "logits",
                        ScalarType::F32,
                        BlockExpr::var("base").bin(
                            BlockBinaryOp::Add,
                            BlockExpr::var("i").cast(ScalarType::U64),
                        ),
                    ),
                },
                LaneStmt::If {
                    cond: BlockExpr::var("v").bin(BlockBinaryOp::Gt, BlockExpr::var("lv3")),
                    then_body: vec![LaneStmt::If {
                        cond: BlockExpr::var("v").bin(BlockBinaryOp::Gt, BlockExpr::var("lv0")),
                        then_body: vec![
                            LaneStmt::Assign {
                                name: "lv3".to_owned(),
                                expr: BlockExpr::var("lv2"),
                            },
                            LaneStmt::Assign {
                                name: "li3".to_owned(),
                                expr: BlockExpr::var("li2"),
                            },
                            LaneStmt::Assign {
                                name: "lv2".to_owned(),
                                expr: BlockExpr::var("lv1"),
                            },
                            LaneStmt::Assign {
                                name: "li2".to_owned(),
                                expr: BlockExpr::var("li1"),
                            },
                            LaneStmt::Assign {
                                name: "lv1".to_owned(),
                                expr: BlockExpr::var("lv0"),
                            },
                            LaneStmt::Assign {
                                name: "li1".to_owned(),
                                expr: BlockExpr::var("li0"),
                            },
                            LaneStmt::Assign {
                                name: "lv0".to_owned(),
                                expr: BlockExpr::var("v"),
                            },
                            LaneStmt::Assign {
                                name: "li0".to_owned(),
                                expr: BlockExpr::var("i"),
                            },
                        ],
                        else_body: vec![LaneStmt::If {
                            cond: BlockExpr::var("v").bin(BlockBinaryOp::Gt, BlockExpr::var("lv1")),
                            then_body: vec![
                                LaneStmt::Assign {
                                    name: "lv3".to_owned(),
                                    expr: BlockExpr::var("lv2"),
                                },
                                LaneStmt::Assign {
                                    name: "li3".to_owned(),
                                    expr: BlockExpr::var("li2"),
                                },
                                LaneStmt::Assign {
                                    name: "lv2".to_owned(),
                                    expr: BlockExpr::var("lv1"),
                                },
                                LaneStmt::Assign {
                                    name: "li2".to_owned(),
                                    expr: BlockExpr::var("li1"),
                                },
                                LaneStmt::Assign {
                                    name: "lv1".to_owned(),
                                    expr: BlockExpr::var("v"),
                                },
                                LaneStmt::Assign {
                                    name: "li1".to_owned(),
                                    expr: BlockExpr::var("i"),
                                },
                            ],
                            else_body: vec![LaneStmt::If {
                                cond: BlockExpr::var("v")
                                    .bin(BlockBinaryOp::Gt, BlockExpr::var("lv2")),
                                then_body: vec![
                                    LaneStmt::Assign {
                                        name: "lv3".to_owned(),
                                        expr: BlockExpr::var("lv2"),
                                    },
                                    LaneStmt::Assign {
                                        name: "li3".to_owned(),
                                        expr: BlockExpr::var("li2"),
                                    },
                                    LaneStmt::Assign {
                                        name: "lv2".to_owned(),
                                        expr: BlockExpr::var("v"),
                                    },
                                    LaneStmt::Assign {
                                        name: "li2".to_owned(),
                                        expr: BlockExpr::var("i"),
                                    },
                                ],
                                else_body: vec![
                                    LaneStmt::Assign {
                                        name: "lv3".to_owned(),
                                        expr: BlockExpr::var("v"),
                                    },
                                    LaneStmt::Assign {
                                        name: "li3".to_owned(),
                                        expr: BlockExpr::var("i"),
                                    },
                                ],
                            }],
                        }],
                    }],
                    else_body: Vec::new(),
                },
            ],
        },
        BlockStmt::Store {
            space: MemSpace::Shared,
            buf: "c_val".to_owned(),
            elem_ty: ScalarType::F32,
            index: tid.clone().bin(BlockBinaryOp::Mul, BlockExpr::u32_lit(4)),
            value: BlockExpr::var("lv0"),
            scope: AccessScope::DisjointPerLane,
            align: AlignProof::Unaligned,
        },
        BlockStmt::Store {
            space: MemSpace::Shared,
            buf: "c_id".to_owned(),
            elem_ty: ScalarType::U32,
            index: tid.clone().bin(BlockBinaryOp::Mul, BlockExpr::u32_lit(4)),
            value: BlockExpr::var("li0"),
            scope: AccessScope::DisjointPerLane,
            align: AlignProof::Unaligned,
        },
        BlockStmt::Store {
            space: MemSpace::Shared,
            buf: "c_val".to_owned(),
            elem_ty: ScalarType::F32,
            index: tid
                .clone()
                .bin(BlockBinaryOp::Mul, BlockExpr::u32_lit(4))
                .bin(BlockBinaryOp::Add, BlockExpr::u32_lit(1)),
            value: BlockExpr::var("lv1"),
            scope: AccessScope::DisjointPerLane,
            align: AlignProof::Unaligned,
        },
        BlockStmt::Store {
            space: MemSpace::Shared,
            buf: "c_id".to_owned(),
            elem_ty: ScalarType::U32,
            index: tid
                .clone()
                .bin(BlockBinaryOp::Mul, BlockExpr::u32_lit(4))
                .bin(BlockBinaryOp::Add, BlockExpr::u32_lit(1)),
            value: BlockExpr::var("li1"),
            scope: AccessScope::DisjointPerLane,
            align: AlignProof::Unaligned,
        },
        BlockStmt::Store {
            space: MemSpace::Shared,
            buf: "c_val".to_owned(),
            elem_ty: ScalarType::F32,
            index: tid
                .clone()
                .bin(BlockBinaryOp::Mul, BlockExpr::u32_lit(4))
                .bin(BlockBinaryOp::Add, BlockExpr::u32_lit(2)),
            value: BlockExpr::var("lv2"),
            scope: AccessScope::DisjointPerLane,
            align: AlignProof::Unaligned,
        },
        BlockStmt::Store {
            space: MemSpace::Shared,
            buf: "c_id".to_owned(),
            elem_ty: ScalarType::U32,
            index: tid
                .clone()
                .bin(BlockBinaryOp::Mul, BlockExpr::u32_lit(4))
                .bin(BlockBinaryOp::Add, BlockExpr::u32_lit(2)),
            value: BlockExpr::var("li2"),
            scope: AccessScope::DisjointPerLane,
            align: AlignProof::Unaligned,
        },
        BlockStmt::Store {
            space: MemSpace::Shared,
            buf: "c_val".to_owned(),
            elem_ty: ScalarType::F32,
            index: tid
                .clone()
                .bin(BlockBinaryOp::Mul, BlockExpr::u32_lit(4))
                .bin(BlockBinaryOp::Add, BlockExpr::u32_lit(3)),
            value: BlockExpr::var("lv3"),
            scope: AccessScope::DisjointPerLane,
            align: AlignProof::Unaligned,
        },
        BlockStmt::Store {
            space: MemSpace::Shared,
            buf: "c_id".to_owned(),
            elem_ty: ScalarType::U32,
            index: tid
                .clone()
                .bin(BlockBinaryOp::Mul, BlockExpr::u32_lit(4))
                .bin(BlockBinaryOp::Add, BlockExpr::u32_lit(3)),
            value: BlockExpr::var("li3"),
            scope: AccessScope::DisjointPerLane,
            align: AlignProof::Unaligned,
        },
        BlockStmt::Sync(SyncOp::cta_shared()),
        BlockStmt::UniformFor {
            var: "step".to_owned(),
            ty: ScalarType::U32,
            start: BlockExpr::u32_lit(0),
            end: BlockExpr::var("k_top"),
            step: ForStep::Add(BlockExpr::u32_lit(1)),
            unroll: None,
            body: vec![
                BlockStmt::Let {
                    name: "best_v".to_owned(),
                    ty: BlockType::scalar(ScalarType::F32),
                    expr: neg_inf.clone(),
                },
                BlockStmt::Let {
                    name: "best_i".to_owned(),
                    ty: BlockType::scalar(ScalarType::U32),
                    expr: BlockExpr::u32_lit(0),
                },
                BlockStmt::Let {
                    name: "best_p".to_owned(),
                    ty: BlockType::scalar(ScalarType::U32),
                    expr: BlockExpr::u32_lit(0),
                },
                BlockStmt::LaneFor {
                    var: "j".to_owned(),
                    ty: ScalarType::U32,
                    start: BlockExpr::u32_lit(0),
                    end: BlockExpr::u32_lit(4),
                    step: ForStep::Add(BlockExpr::u32_lit(1)),
                    unroll: Some(0),
                    body: vec![
                        LaneStmt::Let {
                            name: "p_i".to_owned(),
                            ty: BlockType::scalar(ScalarType::U32),
                            expr: tid
                                .clone()
                                .bin(BlockBinaryOp::Mul, BlockExpr::u32_lit(4))
                                .bin(BlockBinaryOp::Add, BlockExpr::var("j")),
                        },
                        LaneStmt::Let {
                            name: "cv".to_owned(),
                            ty: BlockType::scalar(ScalarType::F32),
                            expr: BlockExpr::load_shared(
                                "c_val",
                                ScalarType::F32,
                                BlockExpr::var("p_i"),
                                AccessScope::DisjointPerLane,
                            ),
                        },
                        LaneStmt::Let {
                            name: "ci".to_owned(),
                            ty: BlockType::scalar(ScalarType::U32),
                            expr: BlockExpr::load_shared(
                                "c_id",
                                ScalarType::U32,
                                BlockExpr::var("p_i"),
                                AccessScope::DisjointPerLane,
                            ),
                        },
                        LaneStmt::If {
                            cond: BlockExpr::var("cv")
                                .bin(BlockBinaryOp::Gt, BlockExpr::var("best_v"))
                                .bin(
                                    BlockBinaryOp::Or,
                                    BlockExpr::var("cv")
                                        .bin(BlockBinaryOp::Eq, BlockExpr::var("best_v"))
                                        .bin(
                                            BlockBinaryOp::And,
                                            BlockExpr::var("ci")
                                                .bin(BlockBinaryOp::Lt, BlockExpr::var("best_i")),
                                        ),
                                ),
                            then_body: vec![
                                LaneStmt::Assign {
                                    name: "best_v".to_owned(),
                                    expr: BlockExpr::var("cv"),
                                },
                                LaneStmt::Assign {
                                    name: "best_i".to_owned(),
                                    expr: BlockExpr::var("ci"),
                                },
                                LaneStmt::Assign {
                                    name: "best_p".to_owned(),
                                    expr: BlockExpr::var("p_i"),
                                },
                            ],
                            else_body: Vec::new(),
                        },
                    ],
                },
                BlockStmt::Store {
                    space: MemSpace::Shared,
                    buf: "s_val".to_owned(),
                    elem_ty: ScalarType::F32,
                    index: tid.clone(),
                    value: BlockExpr::var("best_v"),
                    scope: AccessScope::DisjointPerLane,
                    align: AlignProof::Unaligned,
                },
                BlockStmt::Store {
                    space: MemSpace::Shared,
                    buf: "s_id".to_owned(),
                    elem_ty: ScalarType::U32,
                    index: tid.clone(),
                    value: BlockExpr::var("best_i"),
                    scope: AccessScope::DisjointPerLane,
                    align: AlignProof::Unaligned,
                },
                BlockStmt::Store {
                    space: MemSpace::Shared,
                    buf: "s_pos".to_owned(),
                    elem_ty: ScalarType::U32,
                    index: tid.clone(),
                    value: BlockExpr::var("best_p"),
                    scope: AccessScope::DisjointPerLane,
                    align: AlignProof::Unaligned,
                },
                BlockStmt::Sync(SyncOp::cta_shared()),
                BlockStmt::UniformFor {
                    var: "stride".to_owned(),
                    ty: ScalarType::U32,
                    start: BlockExpr::u32_lit(threads / 2),
                    end: BlockExpr::u32_lit(0),
                    step: ForStep::Shr(1),
                    unroll: None,
                    body: vec![
                        BlockStmt::LanePredicated {
                            cond: tid.clone().bin(BlockBinaryOp::Lt, BlockExpr::var("stride")),
                            body: vec![
                                LaneStmt::Let {
                                    name: "ov".to_owned(),
                                    ty: BlockType::scalar(ScalarType::F32),
                                    expr: BlockExpr::load_shared(
                                        "s_val",
                                        ScalarType::F32,
                                        tid.clone()
                                            .bin(BlockBinaryOp::Add, BlockExpr::var("stride")),
                                        AccessScope::DisjointPerLane,
                                    ),
                                },
                                LaneStmt::Let {
                                    name: "oi".to_owned(),
                                    ty: BlockType::scalar(ScalarType::U32),
                                    expr: BlockExpr::load_shared(
                                        "s_id",
                                        ScalarType::U32,
                                        tid.clone()
                                            .bin(BlockBinaryOp::Add, BlockExpr::var("stride")),
                                        AccessScope::DisjointPerLane,
                                    ),
                                },
                                LaneStmt::Let {
                                    name: "op".to_owned(),
                                    ty: BlockType::scalar(ScalarType::U32),
                                    expr: BlockExpr::load_shared(
                                        "s_pos",
                                        ScalarType::U32,
                                        tid.clone()
                                            .bin(BlockBinaryOp::Add, BlockExpr::var("stride")),
                                        AccessScope::DisjointPerLane,
                                    ),
                                },
                                LaneStmt::Let {
                                    name: "cv".to_owned(),
                                    ty: BlockType::scalar(ScalarType::F32),
                                    expr: BlockExpr::load_shared(
                                        "s_val",
                                        ScalarType::F32,
                                        tid.clone(),
                                        AccessScope::DisjointPerLane,
                                    ),
                                },
                                LaneStmt::Let {
                                    name: "ci".to_owned(),
                                    ty: BlockType::scalar(ScalarType::U32),
                                    expr: BlockExpr::load_shared(
                                        "s_id",
                                        ScalarType::U32,
                                        tid.clone(),
                                        AccessScope::DisjointPerLane,
                                    ),
                                },
                                LaneStmt::If {
                                    cond: BlockExpr::var("ov")
                                        .bin(BlockBinaryOp::Gt, BlockExpr::var("cv"))
                                        .bin(
                                            BlockBinaryOp::Or,
                                            BlockExpr::var("ov")
                                                .bin(BlockBinaryOp::Eq, BlockExpr::var("cv"))
                                                .bin(
                                                    BlockBinaryOp::And,
                                                    BlockExpr::var("oi").bin(
                                                        BlockBinaryOp::Lt,
                                                        BlockExpr::var("ci"),
                                                    ),
                                                ),
                                        ),
                                    then_body: vec![
                                        LaneStmt::Store {
                                            space: MemSpace::Shared,
                                            buf: "s_val".to_owned(),
                                            elem_ty: ScalarType::F32,
                                            index: tid.clone(),
                                            value: BlockExpr::var("ov"),
                                            scope: AccessScope::DisjointPerLane,
                                            align: AlignProof::Unaligned,
                                        },
                                        LaneStmt::Store {
                                            space: MemSpace::Shared,
                                            buf: "s_id".to_owned(),
                                            elem_ty: ScalarType::U32,
                                            index: tid.clone(),
                                            value: BlockExpr::var("oi"),
                                            scope: AccessScope::DisjointPerLane,
                                            align: AlignProof::Unaligned,
                                        },
                                        LaneStmt::Store {
                                            space: MemSpace::Shared,
                                            buf: "s_pos".to_owned(),
                                            elem_ty: ScalarType::U32,
                                            index: tid.clone(),
                                            value: BlockExpr::var("op"),
                                            scope: AccessScope::DisjointPerLane,
                                            align: AlignProof::Unaligned,
                                        },
                                    ],
                                    else_body: Vec::new(),
                                },
                            ],
                        },
                        BlockStmt::Sync(SyncOp::cta_shared()),
                    ],
                },
                BlockStmt::LanePredicated {
                    cond: tid.clone().bin(BlockBinaryOp::Eq, BlockExpr::u32_lit(0)),
                    body: vec![
                        LaneStmt::Let {
                            name: "out_idx".to_owned(),
                            ty: BlockType::scalar(ScalarType::U64),
                            expr: BlockExpr::var("row")
                                .bin(BlockBinaryOp::Mul, BlockExpr::var("k_top"))
                                .bin(BlockBinaryOp::Add, BlockExpr::var("step"))
                                .cast(ScalarType::U64),
                        },
                        LaneStmt::Store {
                            space: MemSpace::Global,
                            buf: "top_ids".to_owned(),
                            elem_ty: ScalarType::U32,
                            index: BlockExpr::var("out_idx"),
                            value: BlockExpr::load_shared(
                                "s_id",
                                ScalarType::U32,
                                BlockExpr::u32_lit(0),
                                AccessScope::SingleThread,
                            ),
                            scope: AccessScope::SingleThread,
                            align: AlignProof::Unaligned,
                        },
                        LaneStmt::Store {
                            space: MemSpace::Global,
                            buf: "top_vals".to_owned(),
                            elem_ty: ScalarType::F32,
                            index: BlockExpr::var("out_idx"),
                            value: BlockExpr::load_shared(
                                "s_val",
                                ScalarType::F32,
                                BlockExpr::u32_lit(0),
                                AccessScope::SingleThread,
                            ),
                            scope: AccessScope::SingleThread,
                            align: AlignProof::Unaligned,
                        },
                        LaneStmt::Let {
                            name: "win_pos".to_owned(),
                            ty: BlockType::scalar(ScalarType::U32),
                            expr: BlockExpr::load_shared(
                                "s_pos",
                                ScalarType::U32,
                                BlockExpr::u32_lit(0),
                                AccessScope::SingleThread,
                            ),
                        },
                        LaneStmt::Store {
                            space: MemSpace::Shared,
                            buf: "c_val".to_owned(),
                            elem_ty: ScalarType::F32,
                            index: BlockExpr::var("win_pos"),
                            value: neg_inf,
                            scope: AccessScope::SingleThread,
                            align: AlignProof::Unaligned,
                        },
                    ],
                },
                BlockStmt::Sync(SyncOp::cta_shared()),
            ],
        },
    ];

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
    let tid = BlockExpr::Builtin(BlockBuiltin::ThreadIdxX);
    let neg_inf = BlockExpr::f32_lit(-3.402_823_5e38);

    let body = vec![
        BlockStmt::Let {
            name: "row".to_owned(),
            ty: BlockType::scalar(ScalarType::U32),
            expr: BlockExpr::Builtin(BlockBuiltin::BlockIdxX),
        },
        BlockStmt::UniformEarlyReturn {
            cond: BlockExpr::var("row").bin(BlockBinaryOp::Ge, BlockExpr::var("num_tokens")),
        },
        BlockStmt::Let {
            name: "row_base".to_owned(),
            ty: BlockType::scalar(ScalarType::U64),
            expr: BlockExpr::var("row").cast(ScalarType::U64).bin(
                BlockBinaryOp::Mul,
                BlockExpr::var("num_experts").cast(ScalarType::U64),
            ),
        },
        BlockStmt::LaneFor {
            var: "e".to_owned(),
            ty: ScalarType::U32,
            start: tid.clone(),
            end: BlockExpr::var("num_experts"),
            step: ForStep::Add(BlockExpr::u32_lit(threads)),
            unroll: None,
            body: vec![
                LaneStmt::Let {
                    name: "l".to_owned(),
                    ty: BlockType::scalar(ScalarType::F32),
                    expr: BlockExpr::load_global(
                        "logits",
                        ScalarType::F32,
                        BlockExpr::var("row_base").bin(
                            BlockBinaryOp::Add,
                            BlockExpr::var("e").cast(ScalarType::U64),
                        ),
                    ),
                },
                LaneStmt::Let {
                    name: "sc".to_owned(),
                    ty: BlockType::scalar(ScalarType::F32),
                    expr: BlockExpr::var("l").unary(BlockUnaryOp::Sigmoid),
                },
                LaneStmt::Let {
                    name: "b".to_owned(),
                    ty: BlockType::scalar(ScalarType::F32),
                    expr: BlockExpr::load_global(
                        "biases",
                        ScalarType::F32,
                        BlockExpr::var("e").cast(ScalarType::U64),
                    ),
                },
                LaneStmt::Store {
                    space: MemSpace::Shared,
                    buf: "tg_scores".to_owned(),
                    elem_ty: ScalarType::F32,
                    index: BlockExpr::var("e"),
                    value: BlockExpr::var("sc"),
                    scope: AccessScope::DisjointPerLane,
                    align: AlignProof::Unaligned,
                },
                LaneStmt::Store {
                    space: MemSpace::Shared,
                    buf: "tg_keys".to_owned(),
                    elem_ty: ScalarType::F32,
                    index: BlockExpr::var("e"),
                    value: BlockExpr::select(
                        BlockExpr::var("bias_on_logits")
                            .bin(BlockBinaryOp::Ne, BlockExpr::u32_lit(0)),
                        BlockExpr::var("l").bin(BlockBinaryOp::Add, BlockExpr::var("b")),
                        BlockExpr::var("sc").bin(BlockBinaryOp::Add, BlockExpr::var("b")),
                    ),
                    scope: AccessScope::DisjointPerLane,
                    align: AlignProof::Unaligned,
                },
            ],
        },
        BlockStmt::Sync(SyncOp::cta_shared()),
        BlockStmt::LanePredicated {
            cond: tid.bin(BlockBinaryOp::Eq, BlockExpr::u32_lit(0)),
            body: vec![
                LaneStmt::Let {
                    name: "w_sum".to_owned(),
                    ty: BlockType::scalar(ScalarType::F32),
                    expr: BlockExpr::f32_lit(0.0),
                },
                LaneStmt::For {
                    var: "k".to_owned(),
                    ty: ScalarType::U32,
                    start: BlockExpr::u32_lit(0),
                    end: BlockExpr::var("topk"),
                    step: ForStep::Add(BlockExpr::u32_lit(1)),
                    unroll: None,
                    body: vec![
                        LaneStmt::Let {
                            name: "best_key".to_owned(),
                            ty: BlockType::scalar(ScalarType::F32),
                            expr: neg_inf.clone(),
                        },
                        LaneStmt::Let {
                            name: "best_e".to_owned(),
                            ty: BlockType::scalar(ScalarType::U32),
                            expr: BlockExpr::u32_lit(0),
                        },
                        LaneStmt::For {
                            var: "e".to_owned(),
                            ty: ScalarType::U32,
                            start: BlockExpr::u32_lit(0),
                            end: BlockExpr::var("num_experts"),
                            step: ForStep::Add(BlockExpr::u32_lit(1)),
                            unroll: None,
                            body: vec![
                                LaneStmt::Let {
                                    name: "kv".to_owned(),
                                    ty: BlockType::scalar(ScalarType::F32),
                                    expr: BlockExpr::load_shared(
                                        "tg_keys",
                                        ScalarType::F32,
                                        BlockExpr::var("e"),
                                        AccessScope::SingleThread,
                                    ),
                                },
                                LaneStmt::If {
                                    cond: BlockExpr::var("kv")
                                        .bin(BlockBinaryOp::Gt, BlockExpr::var("best_key")),
                                    then_body: vec![
                                        LaneStmt::Assign {
                                            name: "best_key".to_owned(),
                                            expr: BlockExpr::var("kv"),
                                        },
                                        LaneStmt::Assign {
                                            name: "best_e".to_owned(),
                                            expr: BlockExpr::var("e"),
                                        },
                                    ],
                                    else_body: Vec::new(),
                                },
                            ],
                        },
                        LaneStmt::Store {
                            space: MemSpace::Shared,
                            buf: "tg_chosen".to_owned(),
                            elem_ty: ScalarType::U32,
                            index: BlockExpr::var("k"),
                            value: BlockExpr::var("best_e"),
                            scope: AccessScope::SingleThread,
                            align: AlignProof::Unaligned,
                        },
                        LaneStmt::Store {
                            space: MemSpace::Shared,
                            buf: "tg_keys".to_owned(),
                            elem_ty: ScalarType::F32,
                            index: BlockExpr::var("best_e"),
                            value: neg_inf,
                            scope: AccessScope::SingleThread,
                            align: AlignProof::Unaligned,
                        },
                        LaneStmt::Assign {
                            name: "w_sum".to_owned(),
                            expr: BlockExpr::var("w_sum").bin(
                                BlockBinaryOp::Add,
                                BlockExpr::load_shared(
                                    "tg_scores",
                                    ScalarType::F32,
                                    BlockExpr::var("best_e"),
                                    AccessScope::SingleThread,
                                ),
                            ),
                        },
                    ],
                },
                LaneStmt::Let {
                    name: "inv_sum".to_owned(),
                    ty: BlockType::scalar(ScalarType::F32),
                    expr: BlockExpr::var("routed_scale").bin(
                        BlockBinaryOp::Div,
                        BlockExpr::var("w_sum").bin(BlockBinaryOp::Add, BlockExpr::f32_lit(1e-20)),
                    ),
                },
                LaneStmt::Let {
                    name: "out_base".to_owned(),
                    ty: BlockType::scalar(ScalarType::U64),
                    expr: BlockExpr::var("row").cast(ScalarType::U64).bin(
                        BlockBinaryOp::Mul,
                        BlockExpr::var("topk").cast(ScalarType::U64),
                    ),
                },
                LaneStmt::For {
                    var: "k".to_owned(),
                    ty: ScalarType::U32,
                    start: BlockExpr::u32_lit(0),
                    end: BlockExpr::var("topk"),
                    step: ForStep::Add(BlockExpr::u32_lit(1)),
                    unroll: None,
                    body: vec![
                        LaneStmt::Let {
                            name: "e".to_owned(),
                            ty: BlockType::scalar(ScalarType::U32),
                            expr: BlockExpr::load_shared(
                                "tg_chosen",
                                ScalarType::U32,
                                BlockExpr::var("k"),
                                AccessScope::SingleThread,
                            ),
                        },
                        LaneStmt::Store {
                            space: MemSpace::Global,
                            buf: "topk_ids".to_owned(),
                            elem_ty: ScalarType::U32,
                            index: BlockExpr::var("out_base").bin(
                                BlockBinaryOp::Add,
                                BlockExpr::var("k").cast(ScalarType::U64),
                            ),
                            value: BlockExpr::var("e"),
                            scope: AccessScope::SingleThread,
                            align: AlignProof::Unaligned,
                        },
                        LaneStmt::Store {
                            space: MemSpace::Global,
                            buf: "topk_weights".to_owned(),
                            elem_ty: ScalarType::F32,
                            index: BlockExpr::var("out_base").bin(
                                BlockBinaryOp::Add,
                                BlockExpr::var("k").cast(ScalarType::U64),
                            ),
                            value: BlockExpr::load_shared(
                                "tg_scores",
                                ScalarType::F32,
                                BlockExpr::var("e"),
                                AccessScope::SingleThread,
                            )
                            .bin(BlockBinaryOp::Mul, BlockExpr::var("inv_sum")),
                            scope: AccessScope::SingleThread,
                            align: AlignProof::Unaligned,
                        },
                    ],
                },
            ],
        },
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
    reason = "Encodes exact MoE BF16 softmax top-K router with optional top-K renormalization and BF16 weight rounding."
)]
fn build_moe_router_softmax(name: &str, abi: KernelAbi, launch: LaunchGeometry) -> BlockKernel {
    let threads = launch.block_dim[0].cast_signed();
    let tid = BlockExpr::Builtin(BlockBuiltin::ThreadIdxX);
    let neg_inf = BlockExpr::f32_lit(-3.402_823_5e38);

    let body = vec![
        BlockStmt::Let {
            name: "r".to_owned(),
            ty: BlockType::scalar(ScalarType::I32),
            expr: BlockExpr::Builtin(BlockBuiltin::BlockIdxX).cast(ScalarType::I32),
        },
        BlockStmt::UniformEarlyReturn {
            cond: BlockExpr::var("r").bin(BlockBinaryOp::Ge, BlockExpr::var("rows")),
        },
        BlockStmt::Let {
            name: "row_base".to_owned(),
            ty: BlockType::scalar(ScalarType::U64),
            expr: BlockExpr::var("r").cast(ScalarType::U64).bin(
                BlockBinaryOp::Mul,
                BlockExpr::var("num_experts").cast(ScalarType::U64),
            ),
        },
        BlockStmt::LaneFor {
            var: "e".to_owned(),
            ty: ScalarType::I32,
            start: tid.clone().cast(ScalarType::I32),
            end: BlockExpr::var("num_experts"),
            step: ForStep::Add(BlockExpr::i32_lit(threads)),
            unroll: None,
            body: vec![LaneStmt::Store {
                space: MemSpace::Shared,
                buf: "tg_p".to_owned(),
                elem_ty: ScalarType::F32,
                index: BlockExpr::var("e"),
                value: BlockExpr::load_global(
                    "logits",
                    ScalarType::Bf16,
                    BlockExpr::var("row_base").bin(
                        BlockBinaryOp::Add,
                        BlockExpr::var("e").cast(ScalarType::U64),
                    ),
                )
                .codec(CodecConvertOp::Bf16ToF32),
                scope: AccessScope::DisjointPerLane,
                align: AlignProof::Unaligned,
            }],
        },
        BlockStmt::Sync(SyncOp::cta_shared()),
        BlockStmt::LanePredicated {
            cond: tid.bin(BlockBinaryOp::Eq, BlockExpr::u32_lit(0)),
            body: vec![
                LaneStmt::Let {
                    name: "m".to_owned(),
                    ty: BlockType::scalar(ScalarType::F32),
                    expr: neg_inf,
                },
                LaneStmt::For {
                    var: "e".to_owned(),
                    ty: ScalarType::I32,
                    start: BlockExpr::i32_lit(0),
                    end: BlockExpr::var("num_experts"),
                    step: ForStep::Add(BlockExpr::i32_lit(1)),
                    unroll: None,
                    body: vec![LaneStmt::Assign {
                        name: "m".to_owned(),
                        expr: BlockExpr::var("m").bin(
                            BlockBinaryOp::Max,
                            BlockExpr::load_shared(
                                "tg_p",
                                ScalarType::F32,
                                BlockExpr::var("e"),
                                AccessScope::SingleThread,
                            ),
                        ),
                    }],
                },
                LaneStmt::Let {
                    name: "total".to_owned(),
                    ty: BlockType::scalar(ScalarType::F32),
                    expr: BlockExpr::f32_lit(0.0),
                },
                LaneStmt::For {
                    var: "e".to_owned(),
                    ty: ScalarType::I32,
                    start: BlockExpr::i32_lit(0),
                    end: BlockExpr::var("num_experts"),
                    step: ForStep::Add(BlockExpr::i32_lit(1)),
                    unroll: None,
                    body: vec![
                        LaneStmt::Let {
                            name: "ex".to_owned(),
                            ty: BlockType::scalar(ScalarType::F32),
                            expr: BlockExpr::load_shared(
                                "tg_p",
                                ScalarType::F32,
                                BlockExpr::var("e"),
                                AccessScope::SingleThread,
                            )
                            .bin(BlockBinaryOp::Sub, BlockExpr::var("m"))
                            .unary(BlockUnaryOp::Exp),
                        },
                        LaneStmt::Store {
                            space: MemSpace::Shared,
                            buf: "tg_p".to_owned(),
                            elem_ty: ScalarType::F32,
                            index: BlockExpr::var("e"),
                            value: BlockExpr::var("ex"),
                            scope: AccessScope::SingleThread,
                            align: AlignProof::Unaligned,
                        },
                        LaneStmt::Assign {
                            name: "total".to_owned(),
                            expr: BlockExpr::var("total")
                                .bin(BlockBinaryOp::Add, BlockExpr::var("ex")),
                        },
                    ],
                },
                LaneStmt::Let {
                    name: "inv_tot".to_owned(),
                    ty: BlockType::scalar(ScalarType::F32),
                    expr: BlockExpr::select(
                        BlockExpr::var("total").bin(BlockBinaryOp::Gt, BlockExpr::f32_lit(0.0)),
                        BlockExpr::f32_lit(1.0).bin(BlockBinaryOp::Div, BlockExpr::var("total")),
                        BlockExpr::f32_lit(0.0),
                    ),
                },
                LaneStmt::For {
                    var: "e".to_owned(),
                    ty: ScalarType::I32,
                    start: BlockExpr::i32_lit(0),
                    end: BlockExpr::var("num_experts"),
                    step: ForStep::Add(BlockExpr::i32_lit(1)),
                    unroll: None,
                    body: vec![LaneStmt::Store {
                        space: MemSpace::Shared,
                        buf: "tg_p".to_owned(),
                        elem_ty: ScalarType::F32,
                        index: BlockExpr::var("e"),
                        value: BlockExpr::load_shared(
                            "tg_p",
                            ScalarType::F32,
                            BlockExpr::var("e"),
                            AccessScope::SingleThread,
                        )
                        .bin(BlockBinaryOp::Mul, BlockExpr::var("inv_tot")),
                        scope: AccessScope::SingleThread,
                        align: AlignProof::Unaligned,
                    }],
                },
                LaneStmt::Let {
                    name: "w_sum".to_owned(),
                    ty: BlockType::scalar(ScalarType::F32),
                    expr: BlockExpr::f32_lit(0.0),
                },
                LaneStmt::For {
                    var: "k".to_owned(),
                    ty: ScalarType::I32,
                    start: BlockExpr::i32_lit(0),
                    end: BlockExpr::var("top_k"),
                    step: ForStep::Add(BlockExpr::i32_lit(1)),
                    unroll: None,
                    body: vec![
                        LaneStmt::Let {
                            name: "bv".to_owned(),
                            ty: BlockType::scalar(ScalarType::F32),
                            expr: BlockExpr::f32_lit(-2.0),
                        },
                        LaneStmt::Let {
                            name: "bi".to_owned(),
                            ty: BlockType::scalar(ScalarType::I32),
                            expr: BlockExpr::i32_lit(0),
                        },
                        LaneStmt::For {
                            var: "e".to_owned(),
                            ty: ScalarType::I32,
                            start: BlockExpr::i32_lit(0),
                            end: BlockExpr::var("num_experts"),
                            step: ForStep::Add(BlockExpr::i32_lit(1)),
                            unroll: None,
                            body: vec![
                                LaneStmt::Let {
                                    name: "pv".to_owned(),
                                    ty: BlockType::scalar(ScalarType::F32),
                                    expr: BlockExpr::load_shared(
                                        "tg_p",
                                        ScalarType::F32,
                                        BlockExpr::var("e"),
                                        AccessScope::SingleThread,
                                    ),
                                },
                                LaneStmt::If {
                                    cond: BlockExpr::var("pv")
                                        .bin(BlockBinaryOp::Gt, BlockExpr::var("bv")),
                                    then_body: vec![
                                        LaneStmt::Assign {
                                            name: "bv".to_owned(),
                                            expr: BlockExpr::var("pv"),
                                        },
                                        LaneStmt::Assign {
                                            name: "bi".to_owned(),
                                            expr: BlockExpr::var("e"),
                                        },
                                    ],
                                    else_body: Vec::new(),
                                },
                            ],
                        },
                        LaneStmt::Store {
                            space: MemSpace::Shared,
                            buf: "tg_chosen".to_owned(),
                            elem_ty: ScalarType::I32,
                            index: BlockExpr::var("k"),
                            value: BlockExpr::var("bi"),
                            scope: AccessScope::SingleThread,
                            align: AlignProof::Unaligned,
                        },
                        LaneStmt::Store {
                            space: MemSpace::Shared,
                            buf: "tg_ws".to_owned(),
                            elem_ty: ScalarType::F32,
                            index: BlockExpr::var("k"),
                            value: BlockExpr::var("bv"),
                            scope: AccessScope::SingleThread,
                            align: AlignProof::Unaligned,
                        },
                        LaneStmt::Assign {
                            name: "w_sum".to_owned(),
                            expr: BlockExpr::var("w_sum")
                                .bin(BlockBinaryOp::Add, BlockExpr::var("bv")),
                        },
                        LaneStmt::Store {
                            space: MemSpace::Shared,
                            buf: "tg_p".to_owned(),
                            elem_ty: ScalarType::F32,
                            index: BlockExpr::var("bi"),
                            value: BlockExpr::f32_lit(-2.0),
                            scope: AccessScope::SingleThread,
                            align: AlignProof::Unaligned,
                        },
                    ],
                },
                LaneStmt::Let {
                    name: "inv".to_owned(),
                    ty: BlockType::scalar(ScalarType::F32),
                    expr: BlockExpr::select(
                        BlockExpr::var("norm_topk")
                            .bin(BlockBinaryOp::Ne, BlockExpr::i32_lit(0))
                            .bin(
                                BlockBinaryOp::And,
                                BlockExpr::var("w_sum")
                                    .bin(BlockBinaryOp::Gt, BlockExpr::f32_lit(0.0)),
                            ),
                        BlockExpr::f32_lit(1.0).bin(BlockBinaryOp::Div, BlockExpr::var("w_sum")),
                        BlockExpr::f32_lit(1.0),
                    ),
                },
                LaneStmt::For {
                    var: "k".to_owned(),
                    ty: ScalarType::I32,
                    start: BlockExpr::i32_lit(0),
                    end: BlockExpr::var("top_k"),
                    step: ForStep::Add(BlockExpr::i32_lit(1)),
                    unroll: None,
                    body: vec![
                        LaneStmt::Let {
                            name: "out_idx".to_owned(),
                            ty: BlockType::scalar(ScalarType::I32),
                            expr: BlockExpr::var("r")
                                .bin(BlockBinaryOp::Mul, BlockExpr::var("top_k"))
                                .bin(BlockBinaryOp::Add, BlockExpr::var("k")),
                        },
                        LaneStmt::Store {
                            space: MemSpace::Global,
                            buf: "topk_ids".to_owned(),
                            elem_ty: ScalarType::I32,
                            index: BlockExpr::var("out_idx").cast(ScalarType::U64),
                            value: BlockExpr::load_shared(
                                "tg_chosen",
                                ScalarType::I32,
                                BlockExpr::var("k"),
                                AccessScope::SingleThread,
                            ),
                            scope: AccessScope::SingleThread,
                            align: AlignProof::Unaligned,
                        },
                        LaneStmt::Store {
                            space: MemSpace::Global,
                            buf: "topk_weights".to_owned(),
                            elem_ty: ScalarType::F32,
                            index: BlockExpr::var("out_idx").cast(ScalarType::U64),
                            value: BlockExpr::load_shared(
                                "tg_ws",
                                ScalarType::F32,
                                BlockExpr::var("k"),
                                AccessScope::SingleThread,
                            )
                            .bin(BlockBinaryOp::Mul, BlockExpr::var("inv"))
                            .codec(CodecConvertOp::F32ToBf16)
                            .codec(CodecConvertOp::Bf16ToF32),
                            scope: AccessScope::SingleThread,
                            align: AlignProof::Unaligned,
                        },
                    ],
                },
            ],
        },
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
    let tid = BlockExpr::Builtin(BlockBuiltin::ThreadIdxX);
    let bdim = BlockExpr::Builtin(BlockBuiltin::BlockDimX);

    let ml_idx = |sp_var: &str, lane_off: u32| {
        BlockExpr::var("base_slot")
            .bin(
                BlockBinaryOp::Add,
                BlockExpr::var(sp_var).cast(ScalarType::U64),
            )
            .bin(BlockBinaryOp::Mul, BlockExpr::u64_lit(2))
            .bin(BlockBinaryOp::Add, BlockExpr::u64_lit(u64::from(lane_off)))
    };

    let body = vec![
        BlockStmt::Let {
            name: "qh".to_owned(),
            ty: BlockType::scalar(ScalarType::U32),
            expr: BlockExpr::Builtin(BlockBuiltin::BlockIdxX),
        },
        BlockStmt::Let {
            name: "t".to_owned(),
            ty: BlockType::scalar(ScalarType::U32),
            expr: BlockExpr::Builtin(BlockBuiltin::BlockIdxY),
        },
        BlockStmt::UniformEarlyReturn {
            cond: BlockExpr::var("qh")
                .bin(BlockBinaryOp::Ge, BlockExpr::var("n_q"))
                .bin(
                    BlockBinaryOp::Or,
                    BlockExpr::var("t").bin(BlockBinaryOp::Ge, BlockExpr::var("n_toks")),
                ),
        },
        BlockStmt::Let {
            name: "base_slot".to_owned(),
            ty: BlockType::scalar(ScalarType::U64),
            expr: BlockExpr::var("t")
                .cast(ScalarType::U64)
                .bin(
                    BlockBinaryOp::Mul,
                    BlockExpr::var("n_q").cast(ScalarType::U64),
                )
                .bin(
                    BlockBinaryOp::Add,
                    BlockExpr::var("qh").cast(ScalarType::U64),
                )
                .bin(
                    BlockBinaryOp::Mul,
                    BlockExpr::var("n_splits").cast(ScalarType::U64),
                ),
        },
        BlockStmt::Let {
            name: "m_max".to_owned(),
            ty: BlockType::scalar(ScalarType::F32),
            expr: BlockExpr::f32_lit(-1e30),
        },
        BlockStmt::UniformFor {
            var: "sp_m".to_owned(),
            ty: ScalarType::U32,
            start: BlockExpr::u32_lit(0),
            end: BlockExpr::var("n_splits"),
            step: ForStep::Add(BlockExpr::u32_lit(1)),
            unroll: None,
            body: vec![
                BlockStmt::Let {
                    name: "l_sp_m".to_owned(),
                    ty: BlockType::scalar(ScalarType::F32),
                    expr: BlockExpr::load_global("part_ml", ScalarType::F32, ml_idx("sp_m", 1)),
                },
                BlockStmt::Let {
                    name: "m_sp_m".to_owned(),
                    ty: BlockType::scalar(ScalarType::F32),
                    expr: BlockExpr::load_global("part_ml", ScalarType::F32, ml_idx("sp_m", 0)),
                },
                BlockStmt::Assign {
                    name: "m_max".to_owned(),
                    expr: BlockExpr::select(
                        BlockExpr::var("l_sp_m").bin(BlockBinaryOp::Gt, BlockExpr::f32_lit(0.0)),
                        BlockExpr::var("m_max").bin(BlockBinaryOp::Max, BlockExpr::var("m_sp_m")),
                        BlockExpr::var("m_max"),
                    ),
                },
            ],
        },
        BlockStmt::Let {
            name: "l_tot".to_owned(),
            ty: BlockType::scalar(ScalarType::F32),
            expr: BlockExpr::f32_lit(0.0),
        },
        BlockStmt::UniformFor {
            var: "sp_l".to_owned(),
            ty: ScalarType::U32,
            start: BlockExpr::u32_lit(0),
            end: BlockExpr::var("n_splits"),
            step: ForStep::Add(BlockExpr::u32_lit(1)),
            unroll: None,
            body: vec![
                BlockStmt::Let {
                    name: "l_sp_l".to_owned(),
                    ty: BlockType::scalar(ScalarType::F32),
                    expr: BlockExpr::load_global("part_ml", ScalarType::F32, ml_idx("sp_l", 1)),
                },
                BlockStmt::Let {
                    name: "m_sp_l".to_owned(),
                    ty: BlockType::scalar(ScalarType::F32),
                    expr: BlockExpr::load_global("part_ml", ScalarType::F32, ml_idx("sp_l", 0)),
                },
                BlockStmt::Let {
                    name: "w_l".to_owned(),
                    ty: BlockType::scalar(ScalarType::F32),
                    expr: BlockExpr::select(
                        BlockExpr::var("l_sp_l").bin(BlockBinaryOp::Gt, BlockExpr::f32_lit(0.0)),
                        BlockExpr::var("m_sp_l")
                            .bin(BlockBinaryOp::Sub, BlockExpr::var("m_max"))
                            .unary(BlockUnaryOp::Exp),
                        BlockExpr::f32_lit(0.0),
                    ),
                },
                BlockStmt::Assign {
                    name: "l_tot".to_owned(),
                    expr: BlockExpr::fma(
                        BlockExpr::var("l_sp_l"),
                        BlockExpr::var("w_l"),
                        BlockExpr::var("l_tot"),
                    ),
                },
            ],
        },
        BlockStmt::Let {
            name: "inv_l".to_owned(),
            ty: BlockType::scalar(ScalarType::F32),
            expr: BlockExpr::select(
                BlockExpr::var("l_tot").bin(BlockBinaryOp::Gt, BlockExpr::f32_lit(0.0)),
                BlockExpr::f32_lit(1.0).bin(BlockBinaryOp::Div, BlockExpr::var("l_tot")),
                BlockExpr::f32_lit(0.0),
            ),
        },
        BlockStmt::Let {
            name: "q_off".to_owned(),
            ty: BlockType::scalar(ScalarType::U64),
            expr: BlockExpr::var("t")
                .cast(ScalarType::U64)
                .bin(
                    BlockBinaryOp::Mul,
                    BlockExpr::var("n_q").cast(ScalarType::U64),
                )
                .bin(
                    BlockBinaryOp::Add,
                    BlockExpr::var("qh").cast(ScalarType::U64),
                )
                .bin(
                    BlockBinaryOp::Mul,
                    BlockExpr::var("head_dim").cast(ScalarType::U64),
                ),
        },
        BlockStmt::LaneFor {
            var: "d".to_owned(),
            ty: ScalarType::U32,
            start: tid,
            end: BlockExpr::var("head_dim"),
            step: ForStep::Add(bdim),
            unroll: None,
            body: vec![
                LaneStmt::Let {
                    name: "o_tot".to_owned(),
                    ty: BlockType::scalar(ScalarType::F32),
                    expr: BlockExpr::f32_lit(0.0),
                },
                LaneStmt::For {
                    var: "sp_o".to_owned(),
                    ty: ScalarType::U32,
                    start: BlockExpr::u32_lit(0),
                    end: BlockExpr::var("n_splits"),
                    step: ForStep::Add(BlockExpr::u32_lit(1)),
                    unroll: None,
                    body: vec![
                        LaneStmt::Let {
                            name: "l_sp_o".to_owned(),
                            ty: BlockType::scalar(ScalarType::F32),
                            expr: BlockExpr::load_global(
                                "part_ml",
                                ScalarType::F32,
                                ml_idx("sp_o", 1),
                            ),
                        },
                        LaneStmt::If {
                            cond: BlockExpr::var("l_sp_o")
                                .bin(BlockBinaryOp::Gt, BlockExpr::f32_lit(0.0)),
                            then_body: vec![
                                LaneStmt::Let {
                                    name: "w_o".to_owned(),
                                    ty: BlockType::scalar(ScalarType::F32),
                                    expr: BlockExpr::load_global(
                                        "part_ml",
                                        ScalarType::F32,
                                        ml_idx("sp_o", 0),
                                    )
                                    .bin(BlockBinaryOp::Sub, BlockExpr::var("m_max"))
                                    .unary(BlockUnaryOp::Exp),
                                },
                                LaneStmt::Let {
                                    name: "po_idx".to_owned(),
                                    ty: BlockType::scalar(ScalarType::U64),
                                    expr: BlockExpr::var("base_slot")
                                        .bin(
                                            BlockBinaryOp::Add,
                                            BlockExpr::var("sp_o").cast(ScalarType::U64),
                                        )
                                        .bin(
                                            BlockBinaryOp::Mul,
                                            BlockExpr::var("head_dim").cast(ScalarType::U64),
                                        )
                                        .bin(
                                            BlockBinaryOp::Add,
                                            BlockExpr::var("d").cast(ScalarType::U64),
                                        ),
                                },
                                LaneStmt::Assign {
                                    name: "o_tot".to_owned(),
                                    expr: BlockExpr::fma(
                                        BlockExpr::load_global(
                                            "part_o",
                                            ScalarType::F32,
                                            BlockExpr::var("po_idx"),
                                        ),
                                        BlockExpr::var("w_o"),
                                        BlockExpr::var("o_tot"),
                                    ),
                                },
                            ],
                            else_body: Vec::new(),
                        },
                    ],
                },
                LaneStmt::Let {
                    name: "res".to_owned(),
                    ty: BlockType::scalar(ScalarType::F32),
                    expr: BlockExpr::var("o_tot").bin(BlockBinaryOp::Mul, BlockExpr::var("inv_l")),
                },
                LaneStmt::If {
                    cond: BlockExpr::var("use_gate").bin(BlockBinaryOp::Ne, BlockExpr::u32_lit(0)),
                    then_body: vec![LaneStmt::Assign {
                        name: "res".to_owned(),
                        expr: BlockExpr::var("res").bin(
                            BlockBinaryOp::Mul,
                            BlockExpr::load_global(
                                "gate",
                                ScalarType::Bf16,
                                BlockExpr::var("q_off").bin(
                                    BlockBinaryOp::Add,
                                    BlockExpr::var("d").cast(ScalarType::U64),
                                ),
                            )
                            .codec(CodecConvertOp::Bf16ToF32)
                            .unary(BlockUnaryOp::Sigmoid),
                        ),
                    }],
                    else_body: Vec::new(),
                },
                LaneStmt::Store {
                    space: MemSpace::Global,
                    buf: "out_y".to_owned(),
                    elem_ty: ScalarType::Bf16,
                    index: BlockExpr::var("q_off").bin(
                        BlockBinaryOp::Add,
                        BlockExpr::var("d").cast(ScalarType::U64),
                    ),
                    value: BlockExpr::var("res").codec(CodecConvertOp::F32ToBf16),
                    scope: AccessScope::CrossWarp,
                    align: AlignProof::Unaligned,
                },
            ],
        },
    ];

    mk_kernel(name, abi, launch, Vec::new(), body)
}

// ============================================================================
// 16 & 17. laminar_qk_norm_rope_kv_append_bf16{,_batched} (Phase 2A)
// ============================================================================

#[expect(
    clippy::too_many_lines,
    reason = "Encodes weightless QK-RMSNorm + half-split RoPE + BF16 KV ring/linear append (single & batched) in BlockIr."
)]
fn build_qk_norm_rope_kv_append_bf16(
    name: &str,
    abi: KernelAbi,
    launch: LaunchGeometry,
    batched: bool,
) -> BlockKernel {
    let threads = launch.block_dim[0];
    let tid = BlockExpr::Builtin(BlockBuiltin::ThreadIdxX);
    let bdim = BlockExpr::Builtin(BlockBuiltin::BlockDimX);
    let count_var = if batched { "batch" } else { "n_toks" };

    let pos_expr = if batched {
        BlockExpr::load_global(
            "pos_ids",
            ScalarType::U32,
            BlockExpr::var("row").cast(ScalarType::U64),
        )
    } else {
        BlockExpr::var("pos0").bin(BlockBinaryOp::Add, BlockExpr::var("row"))
    };

    let slot_base_expr = if batched {
        BlockExpr::var("row").cast(ScalarType::U64).bin(
            BlockBinaryOp::Mul,
            BlockExpr::var("slot_kv_stride").cast(ScalarType::U64),
        )
    } else {
        BlockExpr::u64_lit(0)
    };

    let make_rope_body = |x0_var: &str, x1_var: &str, d_var: &str, prefix: &str| -> Vec<LaneStmt> {
        vec![LaneStmt::If {
            cond: BlockExpr::var("use_rope").bin(BlockBinaryOp::Ne, BlockExpr::u32_lit(0)),
            then_body: vec![
                LaneStmt::Let {
                    name: format!("{prefix}_exp"),
                    ty: BlockType::scalar(ScalarType::F32),
                    expr: BlockExpr::u32_lit(2)
                        .bin(BlockBinaryOp::Mul, BlockExpr::var(d_var))
                        .cast(ScalarType::F32)
                        .bin(
                            BlockBinaryOp::Div,
                            BlockExpr::var("head_dim").cast(ScalarType::F32),
                        ),
                },
                LaneStmt::Let {
                    name: format!("{prefix}_freq"),
                    ty: BlockType::scalar(ScalarType::F32),
                    expr: BlockExpr::var("pos").cast(ScalarType::F32).bin(
                        BlockBinaryOp::Div,
                        BlockExpr::var("rope_theta")
                            .bin(BlockBinaryOp::Pow, BlockExpr::var(format!("{prefix}_exp"))),
                    ),
                },
                LaneStmt::Let {
                    name: format!("{prefix}_sn"),
                    ty: BlockType::scalar(ScalarType::F32),
                    expr: BlockExpr::var(format!("{prefix}_freq")).unary(BlockUnaryOp::Sin),
                },
                LaneStmt::Let {
                    name: format!("{prefix}_cs"),
                    ty: BlockType::scalar(ScalarType::F32),
                    expr: BlockExpr::var(format!("{prefix}_freq")).unary(BlockUnaryOp::Cos),
                },
                LaneStmt::Let {
                    name: format!("{prefix}_r0"),
                    ty: BlockType::scalar(ScalarType::F32),
                    expr: BlockExpr::var(x0_var)
                        .bin(BlockBinaryOp::Mul, BlockExpr::var(format!("{prefix}_cs")))
                        .bin(
                            BlockBinaryOp::Sub,
                            BlockExpr::var(x1_var)
                                .bin(BlockBinaryOp::Mul, BlockExpr::var(format!("{prefix}_sn"))),
                        ),
                },
                LaneStmt::Let {
                    name: format!("{prefix}_r1"),
                    ty: BlockType::scalar(ScalarType::F32),
                    expr: BlockExpr::var(x1_var)
                        .bin(BlockBinaryOp::Mul, BlockExpr::var(format!("{prefix}_cs")))
                        .bin(
                            BlockBinaryOp::Add,
                            BlockExpr::var(x0_var)
                                .bin(BlockBinaryOp::Mul, BlockExpr::var(format!("{prefix}_sn"))),
                        ),
                },
                LaneStmt::Assign {
                    name: x0_var.to_owned(),
                    expr: BlockExpr::var(format!("{prefix}_r0")),
                },
                LaneStmt::Assign {
                    name: x1_var.to_owned(),
                    expr: BlockExpr::var(format!("{prefix}_r1")),
                },
            ],
            else_body: Vec::new(),
        }]
    };

    let mut q_store_body = vec![
        LaneStmt::Let {
            name: "qx0".to_owned(),
            ty: BlockType::scalar(ScalarType::F32),
            expr: BlockExpr::load_global(
                "q",
                ScalarType::Bf16,
                BlockExpr::var("q_off").bin(
                    BlockBinaryOp::Add,
                    BlockExpr::var("dq2").cast(ScalarType::U64),
                ),
            )
            .codec(CodecConvertOp::Bf16ToF32)
            .bin(BlockBinaryOp::Mul, BlockExpr::var("inv_q")),
        },
        LaneStmt::Let {
            name: "qx1".to_owned(),
            ty: BlockType::scalar(ScalarType::F32),
            expr: BlockExpr::load_global(
                "q",
                ScalarType::Bf16,
                BlockExpr::var("q_off").bin(
                    BlockBinaryOp::Add,
                    BlockExpr::var("dq2")
                        .bin(BlockBinaryOp::Add, BlockExpr::var("half_d"))
                        .cast(ScalarType::U64),
                ),
            )
            .codec(CodecConvertOp::Bf16ToF32)
            .bin(BlockBinaryOp::Mul, BlockExpr::var("inv_q")),
        },
    ];
    q_store_body.extend(make_rope_body("qx0", "qx1", "dq2", "qr"));
    q_store_body.push(LaneStmt::Store {
        space: MemSpace::Global,
        buf: "q".to_owned(),
        elem_ty: ScalarType::Bf16,
        index: BlockExpr::var("q_off").bin(
            BlockBinaryOp::Add,
            BlockExpr::var("dq2").cast(ScalarType::U64),
        ),
        value: BlockExpr::var("qx0").codec(CodecConvertOp::F32ToBf16),
        scope: AccessScope::CrossWarp,
        align: AlignProof::Unaligned,
    });
    q_store_body.push(LaneStmt::Store {
        space: MemSpace::Global,
        buf: "q".to_owned(),
        elem_ty: ScalarType::Bf16,
        index: BlockExpr::var("q_off").bin(
            BlockBinaryOp::Add,
            BlockExpr::var("dq2")
                .bin(BlockBinaryOp::Add, BlockExpr::var("half_d"))
                .cast(ScalarType::U64),
        ),
        value: BlockExpr::var("qx1").codec(CodecConvertOp::F32ToBf16),
        scope: AccessScope::CrossWarp,
        align: AlignProof::Unaligned,
    });

    let mut k_store_body = vec![
        LaneStmt::Let {
            name: "kx0".to_owned(),
            ty: BlockType::scalar(ScalarType::F32),
            expr: BlockExpr::load_global(
                "k",
                ScalarType::Bf16,
                BlockExpr::var("k_off").bin(
                    BlockBinaryOp::Add,
                    BlockExpr::var("dk2").cast(ScalarType::U64),
                ),
            )
            .codec(CodecConvertOp::Bf16ToF32)
            .bin(BlockBinaryOp::Mul, BlockExpr::var("inv_k")),
        },
        LaneStmt::Let {
            name: "kx1".to_owned(),
            ty: BlockType::scalar(ScalarType::F32),
            expr: BlockExpr::load_global(
                "k",
                ScalarType::Bf16,
                BlockExpr::var("k_off").bin(
                    BlockBinaryOp::Add,
                    BlockExpr::var("dk2")
                        .bin(BlockBinaryOp::Add, BlockExpr::var("half_d"))
                        .cast(ScalarType::U64),
                ),
            )
            .codec(CodecConvertOp::Bf16ToF32)
            .bin(BlockBinaryOp::Mul, BlockExpr::var("inv_k")),
        },
    ];
    k_store_body.extend(make_rope_body("kx0", "kx1", "dk2", "kr"));
    k_store_body.extend([
        LaneStmt::Let {
            name: "k0_bf16".to_owned(),
            ty: BlockType::scalar(ScalarType::Bf16),
            expr: BlockExpr::var("kx0").codec(CodecConvertOp::F32ToBf16),
        },
        LaneStmt::Let {
            name: "k1_bf16".to_owned(),
            ty: BlockType::scalar(ScalarType::Bf16),
            expr: BlockExpr::var("kx1").codec(CodecConvertOp::F32ToBf16),
        },
        LaneStmt::Store {
            space: MemSpace::Global,
            buf: "k".to_owned(),
            elem_ty: ScalarType::Bf16,
            index: BlockExpr::var("k_off").bin(
                BlockBinaryOp::Add,
                BlockExpr::var("dk2").cast(ScalarType::U64),
            ),
            value: BlockExpr::var("k0_bf16"),
            scope: AccessScope::CrossWarp,
            align: AlignProof::Unaligned,
        },
        LaneStmt::Store {
            space: MemSpace::Global,
            buf: "k".to_owned(),
            elem_ty: ScalarType::Bf16,
            index: BlockExpr::var("k_off").bin(
                BlockBinaryOp::Add,
                BlockExpr::var("dk2")
                    .bin(BlockBinaryOp::Add, BlockExpr::var("half_d"))
                    .cast(ScalarType::U64),
            ),
            value: BlockExpr::var("k1_bf16"),
            scope: AccessScope::CrossWarp,
            align: AlignProof::Unaligned,
        },
        LaneStmt::Store {
            space: MemSpace::Global,
            buf: "kv_k".to_owned(),
            elem_ty: ScalarType::Bf16,
            index: BlockExpr::var("dst_off").bin(
                BlockBinaryOp::Add,
                BlockExpr::var("dk2").cast(ScalarType::U64),
            ),
            value: BlockExpr::var("k0_bf16"),
            scope: AccessScope::CrossWarp,
            align: AlignProof::Unaligned,
        },
        LaneStmt::Store {
            space: MemSpace::Global,
            buf: "kv_k".to_owned(),
            elem_ty: ScalarType::Bf16,
            index: BlockExpr::var("dst_off").bin(
                BlockBinaryOp::Add,
                BlockExpr::var("dk2")
                    .bin(BlockBinaryOp::Add, BlockExpr::var("half_d"))
                    .cast(ScalarType::U64),
            ),
            value: BlockExpr::var("k1_bf16"),
            scope: AccessScope::CrossWarp,
            align: AlignProof::Unaligned,
        },
        LaneStmt::Store {
            space: MemSpace::Global,
            buf: "kv_v".to_owned(),
            elem_ty: ScalarType::Bf16,
            index: BlockExpr::var("dst_off").bin(
                BlockBinaryOp::Add,
                BlockExpr::var("dk2").cast(ScalarType::U64),
            ),
            value: BlockExpr::load_global(
                "v",
                ScalarType::Bf16,
                BlockExpr::var("k_off").bin(
                    BlockBinaryOp::Add,
                    BlockExpr::var("dk2").cast(ScalarType::U64),
                ),
            ),
            scope: AccessScope::CrossWarp,
            align: AlignProof::Unaligned,
        },
        LaneStmt::Store {
            space: MemSpace::Global,
            buf: "kv_v".to_owned(),
            elem_ty: ScalarType::Bf16,
            index: BlockExpr::var("dst_off").bin(
                BlockBinaryOp::Add,
                BlockExpr::var("dk2")
                    .bin(BlockBinaryOp::Add, BlockExpr::var("half_d"))
                    .cast(ScalarType::U64),
            ),
            value: BlockExpr::load_global(
                "v",
                ScalarType::Bf16,
                BlockExpr::var("k_off").bin(
                    BlockBinaryOp::Add,
                    BlockExpr::var("dk2")
                        .bin(BlockBinaryOp::Add, BlockExpr::var("half_d"))
                        .cast(ScalarType::U64),
                ),
            ),
            scope: AccessScope::CrossWarp,
            align: AlignProof::Unaligned,
        },
    ]);

    let body = vec![
        BlockStmt::Let {
            name: "h_idx".to_owned(),
            ty: BlockType::scalar(ScalarType::U32),
            expr: BlockExpr::Builtin(BlockBuiltin::BlockIdxX),
        },
        BlockStmt::Let {
            name: "row".to_owned(),
            ty: BlockType::scalar(ScalarType::U32),
            expr: BlockExpr::Builtin(BlockBuiltin::BlockIdxY),
        },
        BlockStmt::UniformEarlyReturn {
            cond: BlockExpr::var("row")
                .bin(BlockBinaryOp::Ge, BlockExpr::var(count_var))
                .bin(
                    BlockBinaryOp::Or,
                    BlockExpr::var("h_idx").bin(
                        BlockBinaryOp::Ge,
                        BlockExpr::var("n_q").bin(BlockBinaryOp::Add, BlockExpr::var("n_kv")),
                    ),
                ),
        },
        BlockStmt::Let {
            name: "half_d".to_owned(),
            ty: BlockType::scalar(ScalarType::U32),
            expr: BlockExpr::var("head_dim").bin(BlockBinaryOp::Shr, BlockExpr::u32_lit(1)),
        },
        BlockStmt::Let {
            name: "pos".to_owned(),
            ty: BlockType::scalar(ScalarType::U32),
            expr: pos_expr,
        },
        BlockStmt::UniformIf {
            cond: BlockExpr::var("h_idx").bin(BlockBinaryOp::Lt, BlockExpr::var("n_q")),
            then_body: vec![
                BlockStmt::Let {
                    name: "q_off".to_owned(),
                    ty: BlockType::scalar(ScalarType::U64),
                    expr: BlockExpr::var("row")
                        .cast(ScalarType::U64)
                        .bin(
                            BlockBinaryOp::Mul,
                            BlockExpr::var("n_q").cast(ScalarType::U64),
                        )
                        .bin(
                            BlockBinaryOp::Add,
                            BlockExpr::var("h_idx").cast(ScalarType::U64),
                        )
                        .bin(
                            BlockBinaryOp::Mul,
                            BlockExpr::var("head_dim").cast(ScalarType::U64),
                        ),
                },
                BlockStmt::Let {
                    name: "ss_q".to_owned(),
                    ty: BlockType::scalar(ScalarType::F32),
                    expr: BlockExpr::f32_lit(0.0),
                },
                BlockStmt::LaneFor {
                    var: "dq".to_owned(),
                    ty: ScalarType::U32,
                    start: tid.clone(),
                    end: BlockExpr::var("half_d"),
                    step: ForStep::Add(bdim.clone()),
                    unroll: None,
                    body: vec![
                        LaneStmt::Let {
                            name: "v0".to_owned(),
                            ty: BlockType::scalar(ScalarType::F32),
                            expr: BlockExpr::load_global(
                                "q",
                                ScalarType::Bf16,
                                BlockExpr::var("q_off").bin(
                                    BlockBinaryOp::Add,
                                    BlockExpr::var("dq").cast(ScalarType::U64),
                                ),
                            )
                            .codec(CodecConvertOp::Bf16ToF32),
                        },
                        LaneStmt::Let {
                            name: "v1".to_owned(),
                            ty: BlockType::scalar(ScalarType::F32),
                            expr: BlockExpr::load_global(
                                "q",
                                ScalarType::Bf16,
                                BlockExpr::var("q_off").bin(
                                    BlockBinaryOp::Add,
                                    BlockExpr::var("dq")
                                        .bin(BlockBinaryOp::Add, BlockExpr::var("half_d"))
                                        .cast(ScalarType::U64),
                                ),
                            )
                            .codec(CodecConvertOp::Bf16ToF32),
                        },
                        LaneStmt::Assign {
                            name: "ss_q".to_owned(),
                            expr: BlockExpr::fma(
                                BlockExpr::var("v0"),
                                BlockExpr::var("v0"),
                                BlockExpr::fma(
                                    BlockExpr::var("v1"),
                                    BlockExpr::var("v1"),
                                    BlockExpr::var("ss_q"),
                                ),
                            ),
                        },
                    ],
                },
                BlockStmt::BlockReduce {
                    dst: "tot_ss_q".to_owned(),
                    op: BlockReduceOp::Sum,
                    value: BlockExpr::var("ss_q"),
                    scratch: "s_red".to_owned(),
                    width: threads,
                    trailing_barrier: false,
                },
                BlockStmt::Let {
                    name: "inv_q".to_owned(),
                    ty: BlockType::scalar(ScalarType::F32),
                    expr: BlockExpr::var("tot_ss_q")
                        .bin(
                            BlockBinaryOp::Div,
                            BlockExpr::var("head_dim").cast(ScalarType::F32),
                        )
                        .bin(BlockBinaryOp::Add, BlockExpr::var("eps"))
                        .unary(BlockUnaryOp::Rsqrt),
                },
                BlockStmt::LaneFor {
                    var: "dq2".to_owned(),
                    ty: ScalarType::U32,
                    start: tid.clone(),
                    end: BlockExpr::var("half_d"),
                    step: ForStep::Add(bdim.clone()),
                    unroll: None,
                    body: q_store_body,
                },
            ],
            else_body: vec![
                BlockStmt::Let {
                    name: "h_kv".to_owned(),
                    ty: BlockType::scalar(ScalarType::U32),
                    expr: BlockExpr::var("h_idx").bin(BlockBinaryOp::Sub, BlockExpr::var("n_q")),
                },
                BlockStmt::Let {
                    name: "k_off".to_owned(),
                    ty: BlockType::scalar(ScalarType::U64),
                    expr: BlockExpr::var("row")
                        .cast(ScalarType::U64)
                        .bin(
                            BlockBinaryOp::Mul,
                            BlockExpr::var("n_kv").cast(ScalarType::U64),
                        )
                        .bin(
                            BlockBinaryOp::Add,
                            BlockExpr::var("h_kv").cast(ScalarType::U64),
                        )
                        .bin(
                            BlockBinaryOp::Mul,
                            BlockExpr::var("head_dim").cast(ScalarType::U64),
                        ),
                },
                BlockStmt::Let {
                    name: "slot".to_owned(),
                    ty: BlockType::scalar(ScalarType::U32),
                    expr: BlockExpr::select(
                        BlockExpr::var("is_ring").bin(BlockBinaryOp::Ne, BlockExpr::u32_lit(0)),
                        BlockExpr::var("pos").bin(BlockBinaryOp::Rem, BlockExpr::var("kv_cap")),
                        BlockExpr::var("pos"),
                    ),
                },
                BlockStmt::Let {
                    name: "dst_off".to_owned(),
                    ty: BlockType::scalar(ScalarType::U64),
                    expr: slot_base_expr.bin(
                        BlockBinaryOp::Add,
                        BlockExpr::var("slot")
                            .cast(ScalarType::U64)
                            .bin(
                                BlockBinaryOp::Mul,
                                BlockExpr::var("n_kv").cast(ScalarType::U64),
                            )
                            .bin(
                                BlockBinaryOp::Add,
                                BlockExpr::var("h_kv").cast(ScalarType::U64),
                            )
                            .bin(
                                BlockBinaryOp::Mul,
                                BlockExpr::var("head_dim").cast(ScalarType::U64),
                            ),
                    ),
                },
                BlockStmt::Let {
                    name: "ss_k".to_owned(),
                    ty: BlockType::scalar(ScalarType::F32),
                    expr: BlockExpr::f32_lit(0.0),
                },
                BlockStmt::LaneFor {
                    var: "dk".to_owned(),
                    ty: ScalarType::U32,
                    start: tid.clone(),
                    end: BlockExpr::var("half_d"),
                    step: ForStep::Add(bdim.clone()),
                    unroll: None,
                    body: vec![
                        LaneStmt::Let {
                            name: "kv0".to_owned(),
                            ty: BlockType::scalar(ScalarType::F32),
                            expr: BlockExpr::load_global(
                                "k",
                                ScalarType::Bf16,
                                BlockExpr::var("k_off").bin(
                                    BlockBinaryOp::Add,
                                    BlockExpr::var("dk").cast(ScalarType::U64),
                                ),
                            )
                            .codec(CodecConvertOp::Bf16ToF32),
                        },
                        LaneStmt::Let {
                            name: "kv1".to_owned(),
                            ty: BlockType::scalar(ScalarType::F32),
                            expr: BlockExpr::load_global(
                                "k",
                                ScalarType::Bf16,
                                BlockExpr::var("k_off").bin(
                                    BlockBinaryOp::Add,
                                    BlockExpr::var("dk")
                                        .bin(BlockBinaryOp::Add, BlockExpr::var("half_d"))
                                        .cast(ScalarType::U64),
                                ),
                            )
                            .codec(CodecConvertOp::Bf16ToF32),
                        },
                        LaneStmt::Assign {
                            name: "ss_k".to_owned(),
                            expr: BlockExpr::fma(
                                BlockExpr::var("kv0"),
                                BlockExpr::var("kv0"),
                                BlockExpr::fma(
                                    BlockExpr::var("kv1"),
                                    BlockExpr::var("kv1"),
                                    BlockExpr::var("ss_k"),
                                ),
                            ),
                        },
                    ],
                },
                BlockStmt::BlockReduce {
                    dst: "tot_ss_k".to_owned(),
                    op: BlockReduceOp::Sum,
                    value: BlockExpr::var("ss_k"),
                    scratch: "s_red".to_owned(),
                    width: threads,
                    trailing_barrier: false,
                },
                BlockStmt::Let {
                    name: "inv_k".to_owned(),
                    ty: BlockType::scalar(ScalarType::F32),
                    expr: BlockExpr::var("tot_ss_k")
                        .bin(
                            BlockBinaryOp::Div,
                            BlockExpr::var("head_dim").cast(ScalarType::F32),
                        )
                        .bin(BlockBinaryOp::Add, BlockExpr::var("eps"))
                        .unary(BlockUnaryOp::Rsqrt),
                },
                BlockStmt::LaneFor {
                    var: "dk2".to_owned(),
                    ty: ScalarType::U32,
                    start: tid,
                    end: BlockExpr::var("half_d"),
                    step: ForStep::Add(bdim),
                    unroll: None,
                    body: k_store_body,
                },
            ],
        },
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
    let tid = BlockExpr::Builtin(BlockBuiltin::ThreadIdxX);
    let bdim = BlockExpr::Builtin(BlockBuiltin::BlockDimX);
    let count_var = if batched { "batch" } else { "n_toks" };

    let tok_slot_expr = if batched {
        BlockExpr::load_global(
            "slot_tok_offsets",
            ScalarType::U32,
            BlockExpr::var("row").cast(ScalarType::U64),
        )
        .cast(ScalarType::U64)
        .bin(
            BlockBinaryOp::Add,
            BlockExpr::load_global(
                "pos_ids",
                ScalarType::U32,
                BlockExpr::var("row").cast(ScalarType::U64),
            )
            .cast(ScalarType::U64),
        )
    } else {
        BlockExpr::var("pos0").cast(ScalarType::U64).bin(
            BlockBinaryOp::Add,
            BlockExpr::var("row").cast(ScalarType::U64),
        )
    };

    let body = vec![
        BlockStmt::Let {
            name: "h_idx".to_owned(),
            ty: BlockType::scalar(ScalarType::U32),
            expr: BlockExpr::Builtin(BlockBuiltin::BlockIdxX),
        },
        BlockStmt::Let {
            name: "row".to_owned(),
            ty: BlockType::scalar(ScalarType::U32),
            expr: BlockExpr::Builtin(BlockBuiltin::BlockIdxY),
        },
        BlockStmt::UniformEarlyReturn {
            cond: BlockExpr::var("row")
                .bin(BlockBinaryOp::Ge, BlockExpr::var(count_var))
                .bin(
                    BlockBinaryOp::Or,
                    BlockExpr::var("h_idx").bin(
                        BlockBinaryOp::Ge,
                        BlockExpr::var("n_q").bin(BlockBinaryOp::Add, BlockExpr::var("n_kv")),
                    ),
                ),
        },
        BlockStmt::UniformIf {
            cond: BlockExpr::var("h_idx").bin(BlockBinaryOp::Lt, BlockExpr::var("n_q")),
            then_body: vec![
                BlockStmt::Let {
                    name: "q_off".to_owned(),
                    ty: BlockType::scalar(ScalarType::U64),
                    expr: BlockExpr::var("row")
                        .cast(ScalarType::U64)
                        .bin(
                            BlockBinaryOp::Mul,
                            BlockExpr::var("n_q").cast(ScalarType::U64),
                        )
                        .bin(
                            BlockBinaryOp::Add,
                            BlockExpr::var("h_idx").cast(ScalarType::U64),
                        )
                        .bin(
                            BlockBinaryOp::Mul,
                            BlockExpr::var("head_dim").cast(ScalarType::U64),
                        ),
                },
                BlockStmt::Let {
                    name: "ss_q".to_owned(),
                    ty: BlockType::scalar(ScalarType::F32),
                    expr: BlockExpr::f32_lit(0.0),
                },
                BlockStmt::LaneFor {
                    var: "dq".to_owned(),
                    ty: ScalarType::U32,
                    start: tid.clone(),
                    end: BlockExpr::var("head_dim"),
                    step: ForStep::Add(bdim.clone()),
                    unroll: None,
                    body: vec![
                        LaneStmt::Let {
                            name: "qv".to_owned(),
                            ty: BlockType::scalar(ScalarType::F32),
                            expr: BlockExpr::load_global(
                                "q",
                                ScalarType::Bf16,
                                BlockExpr::var("q_off").bin(
                                    BlockBinaryOp::Add,
                                    BlockExpr::var("dq").cast(ScalarType::U64),
                                ),
                            )
                            .codec(CodecConvertOp::Bf16ToF32),
                        },
                        LaneStmt::Assign {
                            name: "ss_q".to_owned(),
                            expr: BlockExpr::fma(
                                BlockExpr::var("qv"),
                                BlockExpr::var("qv"),
                                BlockExpr::var("ss_q"),
                            ),
                        },
                    ],
                },
                BlockStmt::BlockReduce {
                    dst: "tot_ss_q".to_owned(),
                    op: BlockReduceOp::Sum,
                    value: BlockExpr::var("ss_q"),
                    scratch: "s_red".to_owned(),
                    width: threads,
                    trailing_barrier: false,
                },
                BlockStmt::Let {
                    name: "inv_q".to_owned(),
                    ty: BlockType::scalar(ScalarType::F32),
                    expr: BlockExpr::var("tot_ss_q")
                        .bin(
                            BlockBinaryOp::Div,
                            BlockExpr::var("head_dim").cast(ScalarType::F32),
                        )
                        .bin(BlockBinaryOp::Add, BlockExpr::var("eps"))
                        .unary(BlockUnaryOp::Rsqrt),
                },
                BlockStmt::LaneFor {
                    var: "dq2".to_owned(),
                    ty: ScalarType::U32,
                    start: tid.clone(),
                    end: BlockExpr::var("head_dim"),
                    step: ForStep::Add(bdim.clone()),
                    unroll: None,
                    body: vec![LaneStmt::Store {
                        space: MemSpace::Global,
                        buf: "q".to_owned(),
                        elem_ty: ScalarType::Bf16,
                        index: BlockExpr::var("q_off").bin(
                            BlockBinaryOp::Add,
                            BlockExpr::var("dq2").cast(ScalarType::U64),
                        ),
                        value: BlockExpr::load_global(
                            "q",
                            ScalarType::Bf16,
                            BlockExpr::var("q_off").bin(
                                BlockBinaryOp::Add,
                                BlockExpr::var("dq2").cast(ScalarType::U64),
                            ),
                        )
                        .codec(CodecConvertOp::Bf16ToF32)
                        .bin(BlockBinaryOp::Mul, BlockExpr::var("inv_q"))
                        .codec(CodecConvertOp::F32ToBf16),
                        scope: AccessScope::CrossWarp,
                        align: AlignProof::Unaligned,
                    }],
                },
            ],
            else_body: vec![
                BlockStmt::Let {
                    name: "h_kv".to_owned(),
                    ty: BlockType::scalar(ScalarType::U32),
                    expr: BlockExpr::var("h_idx").bin(BlockBinaryOp::Sub, BlockExpr::var("n_q")),
                },
                BlockStmt::Let {
                    name: "k_off".to_owned(),
                    ty: BlockType::scalar(ScalarType::U64),
                    expr: BlockExpr::var("row")
                        .cast(ScalarType::U64)
                        .bin(
                            BlockBinaryOp::Mul,
                            BlockExpr::var("n_kv").cast(ScalarType::U64),
                        )
                        .bin(
                            BlockBinaryOp::Add,
                            BlockExpr::var("h_kv").cast(ScalarType::U64),
                        )
                        .bin(
                            BlockBinaryOp::Mul,
                            BlockExpr::var("head_dim").cast(ScalarType::U64),
                        ),
                },
                BlockStmt::Let {
                    name: "ss_k".to_owned(),
                    ty: BlockType::scalar(ScalarType::F32),
                    expr: BlockExpr::f32_lit(0.0),
                },
                BlockStmt::LaneFor {
                    var: "dk".to_owned(),
                    ty: ScalarType::U32,
                    start: tid.clone(),
                    end: BlockExpr::var("head_dim"),
                    step: ForStep::Add(bdim.clone()),
                    unroll: None,
                    body: vec![
                        LaneStmt::Let {
                            name: "kv".to_owned(),
                            ty: BlockType::scalar(ScalarType::F32),
                            expr: BlockExpr::load_global(
                                "k",
                                ScalarType::Bf16,
                                BlockExpr::var("k_off").bin(
                                    BlockBinaryOp::Add,
                                    BlockExpr::var("dk").cast(ScalarType::U64),
                                ),
                            )
                            .codec(CodecConvertOp::Bf16ToF32),
                        },
                        LaneStmt::Let {
                            name: "vv".to_owned(),
                            ty: BlockType::scalar(ScalarType::F32),
                            expr: BlockExpr::load_global(
                                "v",
                                ScalarType::Bf16,
                                BlockExpr::var("k_off").bin(
                                    BlockBinaryOp::Add,
                                    BlockExpr::var("dk").cast(ScalarType::U64),
                                ),
                            )
                            .codec(CodecConvertOp::Bf16ToF32),
                        },
                        LaneStmt::Store {
                            space: MemSpace::Shared,
                            buf: "s_k".to_owned(),
                            elem_ty: ScalarType::F32,
                            index: BlockExpr::var("dk"),
                            value: BlockExpr::var("kv"),
                            scope: AccessScope::DisjointPerLane,
                            align: AlignProof::Unaligned,
                        },
                        LaneStmt::Store {
                            space: MemSpace::Shared,
                            buf: "s_v".to_owned(),
                            elem_ty: ScalarType::F32,
                            index: BlockExpr::var("dk"),
                            value: BlockExpr::var("vv"),
                            scope: AccessScope::DisjointPerLane,
                            align: AlignProof::Unaligned,
                        },
                        LaneStmt::Assign {
                            name: "ss_k".to_owned(),
                            expr: BlockExpr::fma(
                                BlockExpr::var("kv"),
                                BlockExpr::var("kv"),
                                BlockExpr::var("ss_k"),
                            ),
                        },
                    ],
                },
                BlockStmt::BlockReduce {
                    dst: "tot_ss_k".to_owned(),
                    op: BlockReduceOp::Sum,
                    value: BlockExpr::var("ss_k"),
                    scratch: "s_red".to_owned(),
                    width: threads,
                    trailing_barrier: false,
                },
                BlockStmt::Let {
                    name: "inv_k".to_owned(),
                    ty: BlockType::scalar(ScalarType::F32),
                    expr: BlockExpr::var("tot_ss_k")
                        .bin(
                            BlockBinaryOp::Div,
                            BlockExpr::var("head_dim").cast(ScalarType::F32),
                        )
                        .bin(BlockBinaryOp::Add, BlockExpr::var("eps"))
                        .unary(BlockUnaryOp::Rsqrt),
                },
                BlockStmt::LaneFor {
                    var: "dk2".to_owned(),
                    ty: ScalarType::U32,
                    start: tid.clone(),
                    end: BlockExpr::var("head_dim"),
                    step: ForStep::Add(bdim.clone()),
                    unroll: None,
                    body: vec![
                        LaneStmt::Let {
                            name: "kn".to_owned(),
                            ty: BlockType::scalar(ScalarType::F32),
                            expr: BlockExpr::load_shared(
                                "s_k",
                                ScalarType::F32,
                                BlockExpr::var("dk2"),
                                AccessScope::DisjointPerLane,
                            )
                            .bin(BlockBinaryOp::Mul, BlockExpr::var("inv_k")),
                        },
                        LaneStmt::Store {
                            space: MemSpace::Shared,
                            buf: "s_k".to_owned(),
                            elem_ty: ScalarType::F32,
                            index: BlockExpr::var("dk2"),
                            value: BlockExpr::var("kn"),
                            scope: AccessScope::DisjointPerLane,
                            align: AlignProof::Unaligned,
                        },
                        LaneStmt::Store {
                            space: MemSpace::Global,
                            buf: "k".to_owned(),
                            elem_ty: ScalarType::Bf16,
                            index: BlockExpr::var("k_off").bin(
                                BlockBinaryOp::Add,
                                BlockExpr::var("dk2").cast(ScalarType::U64),
                            ),
                            value: BlockExpr::var("kn").codec(CodecConvertOp::F32ToBf16),
                            scope: AccessScope::CrossWarp,
                            align: AlignProof::Unaligned,
                        },
                    ],
                },
                BlockStmt::Sync(SyncOp::cta_shared()),
                BlockStmt::Let {
                    name: "slot_h".to_owned(),
                    ty: BlockType::scalar(ScalarType::U64),
                    expr: tok_slot_expr
                        .bin(
                            BlockBinaryOp::Mul,
                            BlockExpr::var("n_kv").cast(ScalarType::U64),
                        )
                        .bin(
                            BlockBinaryOp::Add,
                            BlockExpr::var("h_kv").cast(ScalarType::U64),
                        ),
                },
                BlockStmt::Let {
                    name: "half_d".to_owned(),
                    ty: BlockType::scalar(ScalarType::U32),
                    expr: BlockExpr::var("head_dim").bin(BlockBinaryOp::Shr, BlockExpr::u32_lit(1)),
                },
                BlockStmt::Let {
                    name: "n_blk".to_owned(),
                    ty: BlockType::scalar(ScalarType::U32),
                    expr: BlockExpr::var("head_dim").bin(BlockBinaryOp::Shr, BlockExpr::u32_lit(4)),
                },
                BlockStmt::LaneFor {
                    var: "blk".to_owned(),
                    ty: ScalarType::U32,
                    start: tid,
                    end: BlockExpr::var("n_blk"),
                    step: ForStep::Add(bdim),
                    unroll: None,
                    body: vec![
                        LaneStmt::Let {
                            name: "kamax".to_owned(),
                            ty: BlockType::scalar(ScalarType::F32),
                            expr: BlockExpr::f32_lit(0.0),
                        },
                        LaneStmt::Let {
                            name: "vamax".to_owned(),
                            ty: BlockType::scalar(ScalarType::F32),
                            expr: BlockExpr::f32_lit(0.0),
                        },
                        LaneStmt::For {
                            var: "j".to_owned(),
                            ty: ScalarType::U32,
                            start: BlockExpr::u32_lit(0),
                            end: BlockExpr::u32_lit(16),
                            step: ForStep::Add(BlockExpr::u32_lit(1)),
                            unroll: Some(16),
                            body: vec![
                                LaneStmt::Let {
                                    name: "sidx".to_owned(),
                                    ty: BlockType::scalar(ScalarType::U32),
                                    expr: BlockExpr::var("blk")
                                        .bin(BlockBinaryOp::Mul, BlockExpr::u32_lit(16))
                                        .bin(BlockBinaryOp::Add, BlockExpr::var("j")),
                                },
                                LaneStmt::Assign {
                                    name: "kamax".to_owned(),
                                    expr: BlockExpr::var("kamax").bin(
                                        BlockBinaryOp::Max,
                                        BlockExpr::load_shared(
                                            "s_k",
                                            ScalarType::F32,
                                            BlockExpr::var("sidx"),
                                            AccessScope::CrossWarp,
                                        )
                                        .unary(BlockUnaryOp::Abs),
                                    ),
                                },
                                LaneStmt::Assign {
                                    name: "vamax".to_owned(),
                                    expr: BlockExpr::var("vamax").bin(
                                        BlockBinaryOp::Max,
                                        BlockExpr::load_shared(
                                            "s_v",
                                            ScalarType::F32,
                                            BlockExpr::var("sidx"),
                                            AccessScope::CrossWarp,
                                        )
                                        .unary(BlockUnaryOp::Abs),
                                    ),
                                },
                            ],
                        },
                        LaneStmt::Let {
                            name: "ksc_u8".to_owned(),
                            ty: BlockType::scalar(ScalarType::U8),
                            expr: BlockExpr::var("kamax")
                                .bin(BlockBinaryOp::Div, BlockExpr::f32_lit(6.0))
                                .bin(BlockBinaryOp::Max, BlockExpr::f32_lit(1.0 / 512.0))
                                .codec(CodecConvertOp::F32ToE4m3),
                        },
                        LaneStmt::Let {
                            name: "vsc_u8".to_owned(),
                            ty: BlockType::scalar(ScalarType::U8),
                            expr: BlockExpr::var("vamax")
                                .bin(BlockBinaryOp::Div, BlockExpr::f32_lit(6.0))
                                .bin(BlockBinaryOp::Max, BlockExpr::f32_lit(1.0 / 512.0))
                                .codec(CodecConvertOp::F32ToE4m3),
                        },
                        LaneStmt::Let {
                            name: "kinv".to_owned(),
                            ty: BlockType::scalar(ScalarType::F32),
                            expr: BlockExpr::f32_lit(1.0).bin(
                                BlockBinaryOp::Div,
                                BlockExpr::var("ksc_u8").codec(CodecConvertOp::E4m3ToF32),
                            ),
                        },
                        LaneStmt::Let {
                            name: "vinv".to_owned(),
                            ty: BlockType::scalar(ScalarType::F32),
                            expr: BlockExpr::f32_lit(1.0).bin(
                                BlockBinaryOp::Div,
                                BlockExpr::var("vsc_u8").codec(CodecConvertOp::E4m3ToF32),
                            ),
                        },
                        LaneStmt::Let {
                            name: "sc_idx".to_owned(),
                            ty: BlockType::scalar(ScalarType::U64),
                            expr: BlockExpr::var("slot_h")
                                .bin(
                                    BlockBinaryOp::Mul,
                                    BlockExpr::var("n_blk").cast(ScalarType::U64),
                                )
                                .bin(
                                    BlockBinaryOp::Add,
                                    BlockExpr::var("blk").cast(ScalarType::U64),
                                ),
                        },
                        LaneStmt::Store {
                            space: MemSpace::Global,
                            buf: "kv_k_sc".to_owned(),
                            elem_ty: ScalarType::U8,
                            index: BlockExpr::var("sc_idx"),
                            value: BlockExpr::var("ksc_u8"),
                            scope: AccessScope::CrossWarp,
                            align: AlignProof::Unaligned,
                        },
                        LaneStmt::Store {
                            space: MemSpace::Global,
                            buf: "kv_v_sc".to_owned(),
                            elem_ty: ScalarType::U8,
                            index: BlockExpr::var("sc_idx"),
                            value: BlockExpr::var("vsc_u8"),
                            scope: AccessScope::CrossWarp,
                            align: AlignProof::Unaligned,
                        },
                        LaneStmt::Let {
                            name: "u_off".to_owned(),
                            ty: BlockType::scalar(ScalarType::U64),
                            expr: BlockExpr::var("slot_h")
                                .bin(
                                    BlockBinaryOp::Mul,
                                    BlockExpr::var("half_d").cast(ScalarType::U64),
                                )
                                .bin(
                                    BlockBinaryOp::Add,
                                    BlockExpr::var("blk")
                                        .bin(BlockBinaryOp::Mul, BlockExpr::u32_lit(8))
                                        .cast(ScalarType::U64),
                                ),
                        },
                        LaneStmt::For {
                            var: "p".to_owned(),
                            ty: ScalarType::U32,
                            start: BlockExpr::u32_lit(0),
                            end: BlockExpr::u32_lit(8),
                            step: ForStep::Add(BlockExpr::u32_lit(1)),
                            unroll: Some(8),
                            body: vec![
                                LaneStmt::Let {
                                    name: "e0".to_owned(),
                                    ty: BlockType::scalar(ScalarType::U32),
                                    expr: BlockExpr::var("blk")
                                        .bin(BlockBinaryOp::Mul, BlockExpr::u32_lit(16))
                                        .bin(
                                            BlockBinaryOp::Add,
                                            BlockExpr::var("p")
                                                .bin(BlockBinaryOp::Mul, BlockExpr::u32_lit(2)),
                                        ),
                                },
                                LaneStmt::Let {
                                    name: "kn0".to_owned(),
                                    ty: BlockType::scalar(ScalarType::U8),
                                    expr: BlockExpr::load_shared(
                                        "s_k",
                                        ScalarType::F32,
                                        BlockExpr::var("e0"),
                                        AccessScope::CrossWarp,
                                    )
                                    .bin(BlockBinaryOp::Mul, BlockExpr::var("kinv"))
                                    .codec(CodecConvertOp::F32ToE2m1Nibble),
                                },
                                LaneStmt::Let {
                                    name: "kn1".to_owned(),
                                    ty: BlockType::scalar(ScalarType::U8),
                                    expr: BlockExpr::load_shared(
                                        "s_k",
                                        ScalarType::F32,
                                        BlockExpr::var("e0")
                                            .bin(BlockBinaryOp::Add, BlockExpr::u32_lit(1)),
                                        AccessScope::CrossWarp,
                                    )
                                    .bin(BlockBinaryOp::Mul, BlockExpr::var("kinv"))
                                    .codec(CodecConvertOp::F32ToE2m1Nibble),
                                },
                                LaneStmt::Store {
                                    space: MemSpace::Global,
                                    buf: "kv_k_u8".to_owned(),
                                    elem_ty: ScalarType::U8,
                                    index: BlockExpr::var("u_off").bin(
                                        BlockBinaryOp::Add,
                                        BlockExpr::var("p").cast(ScalarType::U64),
                                    ),
                                    value: BlockExpr::var("kn0")
                                        .cast(ScalarType::U32)
                                        .bin(
                                            BlockBinaryOp::BitOr,
                                            BlockExpr::var("kn1")
                                                .cast(ScalarType::U32)
                                                .bin(BlockBinaryOp::Shl, BlockExpr::u32_lit(4)),
                                        )
                                        .cast(ScalarType::U8),
                                    scope: AccessScope::CrossWarp,
                                    align: AlignProof::Unaligned,
                                },
                                LaneStmt::Let {
                                    name: "vn0".to_owned(),
                                    ty: BlockType::scalar(ScalarType::U8),
                                    expr: BlockExpr::load_shared(
                                        "s_v",
                                        ScalarType::F32,
                                        BlockExpr::var("e0"),
                                        AccessScope::CrossWarp,
                                    )
                                    .bin(BlockBinaryOp::Mul, BlockExpr::var("vinv"))
                                    .codec(CodecConvertOp::F32ToE2m1Nibble),
                                },
                                LaneStmt::Let {
                                    name: "vn1".to_owned(),
                                    ty: BlockType::scalar(ScalarType::U8),
                                    expr: BlockExpr::load_shared(
                                        "s_v",
                                        ScalarType::F32,
                                        BlockExpr::var("e0")
                                            .bin(BlockBinaryOp::Add, BlockExpr::u32_lit(1)),
                                        AccessScope::CrossWarp,
                                    )
                                    .bin(BlockBinaryOp::Mul, BlockExpr::var("vinv"))
                                    .codec(CodecConvertOp::F32ToE2m1Nibble),
                                },
                                LaneStmt::Store {
                                    space: MemSpace::Global,
                                    buf: "kv_v_u8".to_owned(),
                                    elem_ty: ScalarType::U8,
                                    index: BlockExpr::var("u_off").bin(
                                        BlockBinaryOp::Add,
                                        BlockExpr::var("p").cast(ScalarType::U64),
                                    ),
                                    value: BlockExpr::var("vn0")
                                        .cast(ScalarType::U32)
                                        .bin(
                                            BlockBinaryOp::BitOr,
                                            BlockExpr::var("vn1")
                                                .cast(ScalarType::U32)
                                                .bin(BlockBinaryOp::Shl, BlockExpr::u32_lit(4)),
                                        )
                                        .cast(ScalarType::U8),
                                    scope: AccessScope::CrossWarp,
                                    align: AlignProof::Unaligned,
                                },
                            ],
                        },
                    ],
                },
            ],
        },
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
    use super::*;
    use crate::dsl::{
        canonical_core_programs,
        emit_block_cuda::emit_block_kernel_cuda,
        emit_block_keel::emit_block_kernel_keel,
        emit_block_metal::emit_block_kernel_metal,
        emit_block_vulkan::emit_block_kernel_vulkan,
        lowered_verifier::{LoweredBackend, verify_lowered_source},
    };

    #[test]
    fn all_19_canonical_kernels_lower_verify_and_emit_all_4_backends() {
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

                // 4. Keel IR textual emitter
                let keel = emit_block_kernel_keel(&kernel, &report);
                assert!(
                    keel.contains(&format!("func @{}(", kernel.name)),
                    "Keel IR missing function header for `{}`",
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
        let lam_src = r"kernel sched_demo {
    op rms_norm(
        hidden = 1024,
        eps = 1e-6,
        act = bf16,
    );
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
