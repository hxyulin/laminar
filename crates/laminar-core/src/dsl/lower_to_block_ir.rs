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
    abi::KernelAbi,
    block_ir::{
        AlignProof, BlockBinaryOp, BlockBuiltin, BlockExpr, BlockKernel, BlockQuantAccess,
        BlockReduceOp, BlockStmt, BlockType, BlockUnaryOp, CodecConvertOp, ForStep, LaneStmt,
        LaunchGeometry, MemSpace, QuantDecodeMode, ScalarType, SharedAlloc, SyncOp,
    },
    block_passes::{BlockPassReport, run_block_passes},
    dflash_ir::{DflashOp, DflashSpec},
    memory_model::AccessScope,
    moe_ir::{MoeOp, MoeRouterMode, MoeSpec},
    schedule::{PdlPolicy, ReduceScope},
    spec::{KernelBody, KernelProgram, QuantEncoding},
    utility_ir::{UtilityOp, UtilitySpec},
};

/// Canonical kernel names lowered end-to-end through `BlockIr` in Phase 1.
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
        _ => return None,
    };

    kernel.populate_pdl_readonly_from_abi();
    match run_block_passes(&mut kernel) {
        Ok(report) => Some(Ok((kernel, report))),
        Err(err) => Some(Err(anyhow::Error::new(err))),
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
                LaneStmt::LocalArray {
                    name: "chosen".to_owned(),
                    elem_ty: ScalarType::U32,
                    len: 16,
                },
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
                            space: MemSpace::Register,
                            buf: "chosen".to_owned(),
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
                    expr: BlockExpr::select(
                        BlockExpr::var("w_sum").bin(BlockBinaryOp::Gt, BlockExpr::f32_lit(0.0)),
                        BlockExpr::var("routed_scale")
                            .bin(BlockBinaryOp::Div, BlockExpr::var("w_sum")),
                        BlockExpr::f32_lit(0.0),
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
                            expr: BlockExpr::load_local(
                                "chosen",
                                ScalarType::U32,
                                BlockExpr::var("k"),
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
                LaneStmt::LocalArray {
                    name: "chosen".to_owned(),
                    elem_ty: ScalarType::I32,
                    len: 16,
                },
                LaneStmt::LocalArray {
                    name: "ws".to_owned(),
                    elem_ty: ScalarType::F32,
                    len: 16,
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
                            space: MemSpace::Register,
                            buf: "chosen".to_owned(),
                            elem_ty: ScalarType::I32,
                            index: BlockExpr::var("k"),
                            value: BlockExpr::var("bi"),
                            scope: AccessScope::SingleThread,
                            align: AlignProof::Unaligned,
                        },
                        LaneStmt::Store {
                            space: MemSpace::Register,
                            buf: "ws".to_owned(),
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
                            value: BlockExpr::load_local(
                                "chosen",
                                ScalarType::I32,
                                BlockExpr::var("k"),
                            ),
                            scope: AccessScope::SingleThread,
                            align: AlignProof::Unaligned,
                        },
                        LaneStmt::Store {
                            space: MemSpace::Global,
                            buf: "topk_weights".to_owned(),
                            elem_ty: ScalarType::F32,
                            index: BlockExpr::var("out_idx").cast(ScalarType::U64),
                            value: BlockExpr::load_local(
                                "ws",
                                ScalarType::F32,
                                BlockExpr::var("k"),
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
        vec![SharedAlloc::new("tg_p", ScalarType::F32, 256, 0)],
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
    fn all_14_phase1_canonical_kernels_lower_verify_and_emit_all_4_backends() {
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

        assert_eq!(lowered_names.len(), BLOCK_IR_PHASE1_KERNEL_NAMES.len());
        for expected in BLOCK_IR_PHASE1_KERNEL_NAMES {
            assert!(
                lowered_names.iter().any(|n| n == expected),
                "expected Phase 1 BlockIr kernel `{expected}` was not lowered"
            );
        }
    }
}
