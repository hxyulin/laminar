//! Frontier Canonical `BlockIr` Builders (10 Generic Cross-Architecture Operators).
//!
//! Lowers all 10 generic frontier operators from `stdlib/core/*.lam` directly into
//! Laminar's 4-pass-verified [`BlockKernel`] IR (`CUDA`, `Metal`, `Vulkan GLSL 4.60`,
//! and `Keel SSA IR`):
//!
//! 1. `laminar_layernorm_bf16` — Classic LayerNorm with optional `beta` bias
//! 2. `laminar_add_bias_bf16` — Broadcast row bias add (`y[r, c] = x[r, c] + bias[c]`)
//! 3. `laminar_clipped_swiglu_bf16` — Clamped/alpha SwiGLU with `up_offset`
//! 4. `laminar_situ_bf16` — SiTU activation (`x * sigmoid(beta * x) + linear_beta * x`)
//! 5. `laminar_moe_router_group_topk` — Unified DeepSeek/GLM-5/Kimi grouped Top-K MoE router
//! 6. `laminar_attn_res_mix_bf16` — Attention-over-Residuals (`AttnRes`) over K stacked states
//! 7. `laminar_mhc_mix_bf16` — Multi-stream Hyper-Connections (`mHC`) SxS stream mixing
//! 8. `laminar_conv1d_short_bf16` — General causal depthwise short Conv1D over shift state
//! 9. `laminar_delta_rule_step_bf16` — Gated Delta-Rule / KDA / GDN linear-attention recurrence
//! 10. `laminar_gqa_attn_sink_bf16` — Causal/SWA GQA decode attention with learned per-head sink

use std::collections::BTreeSet;

use crate::dsl::{
    abi::KernelAbi,
    block_ir::{
        AlignProof, BlockBinaryOp, BlockBuiltin, BlockExpr, BlockKernel, BlockReduceOp, BlockStmt,
        BlockType, BlockUnaryOp, CodecConvertOp, ForStep, LaneStmt, LaunchGeometry, MemSpace,
        ScalarType, SharedAlloc, SyncOp,
    },
    memory_model::AccessScope,
    schedule::PdlPolicy,
};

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

fn load_shared_f32(buf: &str, index: BlockExpr, scope: AccessScope) -> BlockExpr {
    BlockExpr::Load {
        space: MemSpace::Shared,
        buf: buf.to_owned(),
        elem_ty: ScalarType::F32,
        index: Box::new(index),
        scope,
        align: AlignProof::Unaligned,
    }
}

fn load_shared_u32(buf: &str, index: BlockExpr, scope: AccessScope) -> BlockExpr {
    BlockExpr::Load {
        space: MemSpace::Shared,
        buf: buf.to_owned(),
        elem_ty: ScalarType::U32,
        index: Box::new(index),
        scope,
        align: AlignProof::Unaligned,
    }
}

// ============================================================================
// 1. laminar_layernorm_bf16
// ============================================================================

/// Builds `BlockKernel` for `laminar_layernorm_bf16`:
/// `y[r, c] = bf16((x[r, c] - mean) * rsqrt(var + eps) * gamma[c] + (has_bias ? beta[c] : 0))`.
#[expect(
    clippy::too_many_lines,
    reason = "Encodes 2-pass mean + variance CTA reduction LayerNorm with optional beta bias."
)]
pub(crate) fn build_layernorm_bf16(
    name: &str,
    abi: KernelAbi,
    launch: LaunchGeometry,
) -> BlockKernel {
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
            name: "sum_x".to_owned(),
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
            body: vec![LaneStmt::Assign {
                name: "sum_x".to_owned(),
                expr: BlockExpr::var("sum_x").bin(
                    BlockBinaryOp::Add,
                    BlockExpr::load_global(
                        "x",
                        ScalarType::Bf16,
                        row_base.clone().bin(
                            BlockBinaryOp::Add,
                            BlockExpr::var("c").cast(ScalarType::U64),
                        ),
                    )
                    .codec(CodecConvertOp::Bf16ToF32),
                ),
            }],
        },
        BlockStmt::BlockReduce {
            dst: "total_x".to_owned(),
            op: BlockReduceOp::Sum,
            value: BlockExpr::var("sum_x"),
            scratch: "s_red".to_owned(),
            width: threads,
            trailing_barrier: true,
        },
        BlockStmt::Let {
            name: "mean".to_owned(),
            ty: BlockType::scalar(ScalarType::F32),
            expr: BlockExpr::var("total_x").bin(
                BlockBinaryOp::Div,
                BlockExpr::var("dim").cast(ScalarType::F32),
            ),
        },
        BlockStmt::Let {
            name: "sum_sq".to_owned(),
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
                    name: "dx".to_owned(),
                    ty: BlockType::scalar(ScalarType::F32),
                    expr: BlockExpr::load_global(
                        "x",
                        ScalarType::Bf16,
                        row_base.clone().bin(
                            BlockBinaryOp::Add,
                            BlockExpr::var("c").cast(ScalarType::U64),
                        ),
                    )
                    .codec(CodecConvertOp::Bf16ToF32)
                    .bin(BlockBinaryOp::Sub, BlockExpr::var("mean")),
                },
                LaneStmt::Assign {
                    name: "sum_sq".to_owned(),
                    expr: BlockExpr::fma(
                        BlockExpr::var("dx"),
                        BlockExpr::var("dx"),
                        BlockExpr::var("sum_sq"),
                    ),
                },
            ],
        },
        BlockStmt::BlockReduce {
            dst: "total_sq".to_owned(),
            op: BlockReduceOp::Sum,
            value: BlockExpr::var("sum_sq"),
            scratch: "s_red".to_owned(),
            width: threads,
            trailing_barrier: false,
        },
        BlockStmt::Let {
            name: "inv_std".to_owned(),
            ty: BlockType::scalar(ScalarType::F32),
            expr: BlockExpr::var("total_sq")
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
                    name: "g".to_owned(),
                    ty: BlockType::scalar(ScalarType::F32),
                    expr: BlockExpr::load_global(
                        "gamma",
                        ScalarType::Bf16,
                        BlockExpr::var("c").cast(ScalarType::U64),
                    )
                    .codec(CodecConvertOp::Bf16ToF32),
                },
                LaneStmt::Let {
                    name: "out_val".to_owned(),
                    ty: BlockType::scalar(ScalarType::F32),
                    expr: BlockExpr::var("xv")
                        .bin(BlockBinaryOp::Sub, BlockExpr::var("mean"))
                        .bin(BlockBinaryOp::Mul, BlockExpr::var("inv_std"))
                        .bin(BlockBinaryOp::Mul, BlockExpr::var("g")),
                },
                LaneStmt::If {
                    cond: BlockExpr::var("has_bias").bin(BlockBinaryOp::Ne, BlockExpr::u32_lit(0)),
                    then_body: vec![LaneStmt::Assign {
                        name: "out_val".to_owned(),
                        expr: BlockExpr::var("out_val").bin(
                            BlockBinaryOp::Add,
                            BlockExpr::load_global(
                                "beta",
                                ScalarType::Bf16,
                                BlockExpr::var("c").cast(ScalarType::U64),
                            )
                            .codec(CodecConvertOp::Bf16ToF32),
                        ),
                    }],
                    else_body: Vec::new(),
                },
                LaneStmt::Store {
                    space: MemSpace::Global,
                    buf: "y".to_owned(),
                    elem_ty: ScalarType::Bf16,
                    index: row_base.bin(
                        BlockBinaryOp::Add,
                        BlockExpr::var("c").cast(ScalarType::U64),
                    ),
                    value: BlockExpr::var("out_val").codec(CodecConvertOp::F32ToBf16),
                    scope: AccessScope::CrossWarp,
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
// 2. laminar_add_bias_bf16
// ============================================================================

/// Builds `BlockKernel` for `laminar_add_bias_bf16`:
/// `y[row, c] = bf16(x[row, c] + bias[c])` (safe both out-of-place and in-place).
pub(crate) fn build_add_bias_bf16(
    name: &str,
    abi: KernelAbi,
    launch: LaunchGeometry,
) -> BlockKernel {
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
                    name: "bv".to_owned(),
                    ty: BlockType::scalar(ScalarType::F32),
                    expr: BlockExpr::load_global(
                        "bias",
                        ScalarType::Bf16,
                        BlockExpr::var("c").cast(ScalarType::U64),
                    )
                    .codec(CodecConvertOp::Bf16ToF32),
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
                        .bin(BlockBinaryOp::Add, BlockExpr::var("bv"))
                        .codec(CodecConvertOp::F32ToBf16),
                    scope: AccessScope::CrossWarp,
                    align: AlignProof::Unaligned,
                },
            ],
        },
    ];

    mk_kernel(name, abi, launch, Vec::new(), body)
}

// ============================================================================
// 3. laminar_clipped_swiglu_bf16
// ============================================================================

/// Builds `BlockKernel` for `laminar_clipped_swiglu_bf16`:
/// `g = clamp(gate, -limit, limit); u = clamp(up, -limit, limit);`
/// `y = bf16(g * sigmoid(alpha * g) * (u + up_offset))`.
pub(crate) fn build_clipped_swiglu_bf16(
    name: &str,
    abi: KernelAbi,
    launch: LaunchGeometry,
) -> BlockKernel {
    let threads = launch.block_dim[0];
    let idx = BlockExpr::Builtin(BlockBuiltin::BlockIdxX)
        .bin(BlockBinaryOp::Mul, BlockExpr::u32_lit(threads))
        .bin(
            BlockBinaryOp::Add,
            BlockExpr::Builtin(BlockBuiltin::ThreadIdxX),
        );
    let stride = BlockExpr::Builtin(BlockBuiltin::GridDimX)
        .bin(BlockBinaryOp::Mul, BlockExpr::u32_lit(threads));
    let neg_limit = BlockExpr::var("limit").unary(BlockUnaryOp::Neg);

    let body = vec![BlockStmt::LaneFor {
        var: "i".to_owned(),
        ty: ScalarType::U32,
        start: idx,
        end: BlockExpr::var("n_elems"),
        step: ForStep::Add(stride),
        unroll: None,
        body: vec![
            LaneStmt::Let {
                name: "g_raw".to_owned(),
                ty: BlockType::scalar(ScalarType::F32),
                expr: BlockExpr::load_global(
                    "gate",
                    ScalarType::Bf16,
                    BlockExpr::var("i").cast(ScalarType::U64),
                )
                .codec(CodecConvertOp::Bf16ToF32),
            },
            LaneStmt::Let {
                name: "u_raw".to_owned(),
                ty: BlockType::scalar(ScalarType::F32),
                expr: BlockExpr::load_global(
                    "up",
                    ScalarType::Bf16,
                    BlockExpr::var("i").cast(ScalarType::U64),
                )
                .codec(CodecConvertOp::Bf16ToF32),
            },
            LaneStmt::Let {
                name: "g".to_owned(),
                ty: BlockType::scalar(ScalarType::F32),
                expr: BlockExpr::var("g_raw")
                    .bin(BlockBinaryOp::Max, neg_limit.clone())
                    .bin(BlockBinaryOp::Min, BlockExpr::var("limit")),
            },
            LaneStmt::Let {
                name: "u".to_owned(),
                ty: BlockType::scalar(ScalarType::F32),
                expr: BlockExpr::var("u_raw")
                    .bin(BlockBinaryOp::Max, neg_limit)
                    .bin(BlockBinaryOp::Min, BlockExpr::var("limit")),
            },
            LaneStmt::Let {
                name: "sig".to_owned(),
                ty: BlockType::scalar(ScalarType::F32),
                expr: BlockExpr::var("alpha")
                    .bin(BlockBinaryOp::Mul, BlockExpr::var("g"))
                    .unary(BlockUnaryOp::Sigmoid),
            },
            LaneStmt::Store {
                space: MemSpace::Global,
                buf: "y".to_owned(),
                elem_ty: ScalarType::Bf16,
                index: BlockExpr::var("i").cast(ScalarType::U64),
                value: BlockExpr::var("g")
                    .bin(BlockBinaryOp::Mul, BlockExpr::var("sig"))
                    .bin(
                        BlockBinaryOp::Mul,
                        BlockExpr::var("u").bin(BlockBinaryOp::Add, BlockExpr::var("up_offset")),
                    )
                    .codec(CodecConvertOp::F32ToBf16),
                scope: AccessScope::CrossWarp,
                align: AlignProof::Unaligned,
            },
        ],
    }];

    mk_kernel(name, abi, launch, Vec::new(), body)
}

// ============================================================================
// 4. laminar_situ_bf16
// ============================================================================

/// Builds `BlockKernel` for `laminar_situ_bf16`:
/// `y[i] = bf16(x[i] * sigmoid(beta * x[i]) + linear_beta * x[i])`.
pub(crate) fn build_situ_bf16(name: &str, abi: KernelAbi, launch: LaunchGeometry) -> BlockKernel {
    let threads = launch.block_dim[0];
    let idx = BlockExpr::Builtin(BlockBuiltin::BlockIdxX)
        .bin(BlockBinaryOp::Mul, BlockExpr::u32_lit(threads))
        .bin(
            BlockBinaryOp::Add,
            BlockExpr::Builtin(BlockBuiltin::ThreadIdxX),
        );
    let stride = BlockExpr::Builtin(BlockBuiltin::GridDimX)
        .bin(BlockBinaryOp::Mul, BlockExpr::u32_lit(threads));

    let body = vec![BlockStmt::LaneFor {
        var: "i".to_owned(),
        ty: ScalarType::U32,
        start: idx,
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
                    BlockExpr::var("i").cast(ScalarType::U64),
                )
                .codec(CodecConvertOp::Bf16ToF32),
            },
            LaneStmt::Let {
                name: "sig".to_owned(),
                ty: BlockType::scalar(ScalarType::F32),
                expr: BlockExpr::var("beta")
                    .bin(BlockBinaryOp::Mul, BlockExpr::var("xv"))
                    .unary(BlockUnaryOp::Sigmoid),
            },
            LaneStmt::Store {
                space: MemSpace::Global,
                buf: "y".to_owned(),
                elem_ty: ScalarType::Bf16,
                index: BlockExpr::var("i").cast(ScalarType::U64),
                value: BlockExpr::fma(
                    BlockExpr::var("xv"),
                    BlockExpr::var("sig"),
                    BlockExpr::var("linear_beta").bin(BlockBinaryOp::Mul, BlockExpr::var("xv")),
                )
                .codec(CodecConvertOp::F32ToBf16),
                scope: AccessScope::CrossWarp,
                align: AlignProof::Unaligned,
            },
        ],
    }];

    mk_kernel(name, abi, launch, Vec::new(), body)
}

// ============================================================================
// 5. laminar_moe_router_group_topk
// ============================================================================

/// Builds `BlockKernel` for `laminar_moe_router_group_topk`:
/// Unified DeepSeek-V3/V4 / GLM-5 / Kimi-K3 grouped Top-K router supporting:
/// - `scoring_mode`: `0 = softmax`, `1 = sigmoid`, `2 = sqrtsoftplus` (`sqrt(log(1 + exp(x)))`)
/// - Optional expert `bias` (`has_bias != 0`) added to selection scores only
/// - Grouped selection (`n_group > 1 && topk_group < n_group` selects `topk_group` groups by
///   sum of top-2 selection scores per group; `n_group == 1` reduces cleanly to flat top-K)
/// - Optional renormalization (`renorm != 0`: `w / (w_sum + 1e-20)`) + `routed_scaling_factor`.
#[expect(
    clippy::too_many_lines,
    reason = "Encodes softmax/sigmoid/sqrtsoftplus scoring, optional bias, top-2 group selection, top-K extraction, and renorm/scaling in one verified BlockIr kernel."
)]
pub(crate) fn build_moe_router_group_topk(
    name: &str,
    abi: KernelAbi,
    launch: LaunchGeometry,
) -> BlockKernel {
    let threads = launch.block_dim[0];
    let tid = BlockExpr::Builtin(BlockBuiltin::ThreadIdxX);
    let neg_inf = BlockExpr::f32_lit(-3.402_823_5e38);
    let mask_val = BlockExpr::f32_lit(-1.0e30);

    let body = vec![
        BlockStmt::Let {
            name: "tok".to_owned(),
            ty: BlockType::scalar(ScalarType::U32),
            expr: BlockExpr::Builtin(BlockBuiltin::BlockIdxX),
        },
        BlockStmt::UniformEarlyReturn {
            cond: BlockExpr::var("tok").bin(BlockBinaryOp::Ge, BlockExpr::var("n_tokens")),
        },
        BlockStmt::Let {
            name: "row_base".to_owned(),
            ty: BlockType::scalar(ScalarType::U64),
            expr: BlockExpr::var("tok").cast(ScalarType::U64).bin(
                BlockBinaryOp::Mul,
                BlockExpr::var("num_experts").cast(ScalarType::U64),
            ),
        },
        // Step 1: Compute per-expert base scores into s_scores[0..num_experts]
        BlockStmt::UniformIf {
            cond: BlockExpr::var("scoring_mode").bin(BlockBinaryOp::Eq, BlockExpr::u32_lit(0)),
            then_body: vec![
                BlockStmt::Let {
                    name: "lmax".to_owned(),
                    ty: BlockType::scalar(ScalarType::F32),
                    expr: neg_inf.clone(),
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
                            name: "lv".to_owned(),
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
                        LaneStmt::Assign {
                            name: "lmax".to_owned(),
                            expr: BlockExpr::var("lmax")
                                .bin(BlockBinaryOp::Max, BlockExpr::var("lv")),
                        },
                    ],
                },
                BlockStmt::BlockReduce {
                    dst: "row_max".to_owned(),
                    op: BlockReduceOp::Max,
                    value: BlockExpr::var("lmax"),
                    scratch: "s_red".to_owned(),
                    width: threads,
                    trailing_barrier: true,
                },
                BlockStmt::Let {
                    name: "lsum".to_owned(),
                    ty: BlockType::scalar(ScalarType::F32),
                    expr: BlockExpr::f32_lit(0.0),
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
                            name: "lv".to_owned(),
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
                            name: "ex".to_owned(),
                            ty: BlockType::scalar(ScalarType::F32),
                            expr: BlockExpr::var("lv")
                                .bin(BlockBinaryOp::Sub, BlockExpr::var("row_max"))
                                .unary(BlockUnaryOp::Exp),
                        },
                        LaneStmt::Store {
                            space: MemSpace::Shared,
                            buf: "s_scores".to_owned(),
                            elem_ty: ScalarType::F32,
                            index: BlockExpr::var("e"),
                            value: BlockExpr::var("ex"),
                            scope: AccessScope::DisjointPerLane,
                            align: AlignProof::Unaligned,
                        },
                        LaneStmt::Assign {
                            name: "lsum".to_owned(),
                            expr: BlockExpr::var("lsum")
                                .bin(BlockBinaryOp::Add, BlockExpr::var("ex")),
                        },
                    ],
                },
                BlockStmt::BlockReduce {
                    dst: "row_sum".to_owned(),
                    op: BlockReduceOp::Sum,
                    value: BlockExpr::var("lsum"),
                    scratch: "s_red".to_owned(),
                    width: threads,
                    trailing_barrier: true,
                },
                BlockStmt::Let {
                    name: "inv_sum".to_owned(),
                    ty: BlockType::scalar(ScalarType::F32),
                    expr: BlockExpr::f32_lit(1.0).bin(
                        BlockBinaryOp::Div,
                        BlockExpr::var("row_sum")
                            .bin(BlockBinaryOp::Add, BlockExpr::f32_lit(1e-20)),
                    ),
                },
                BlockStmt::LaneFor {
                    var: "e".to_owned(),
                    ty: ScalarType::U32,
                    start: tid.clone(),
                    end: BlockExpr::var("num_experts"),
                    step: ForStep::Add(BlockExpr::u32_lit(threads)),
                    unroll: None,
                    body: vec![LaneStmt::Store {
                        space: MemSpace::Shared,
                        buf: "s_scores".to_owned(),
                        elem_ty: ScalarType::F32,
                        index: BlockExpr::var("e"),
                        value: load_shared_f32(
                            "s_scores",
                            BlockExpr::var("e"),
                            AccessScope::DisjointPerLane,
                        )
                        .bin(BlockBinaryOp::Mul, BlockExpr::var("inv_sum")),
                        scope: AccessScope::DisjointPerLane,
                        align: AlignProof::Unaligned,
                    }],
                },
            ],
            else_body: vec![BlockStmt::LaneFor {
                var: "e".to_owned(),
                ty: ScalarType::U32,
                start: tid.clone(),
                end: BlockExpr::var("num_experts"),
                step: ForStep::Add(BlockExpr::u32_lit(threads)),
                unroll: None,
                body: vec![
                    LaneStmt::Let {
                        name: "lv".to_owned(),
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
                        expr: BlockExpr::f32_lit(0.0),
                    },
                    LaneStmt::If {
                        cond: BlockExpr::var("scoring_mode")
                            .bin(BlockBinaryOp::Eq, BlockExpr::u32_lit(1)),
                        then_body: vec![LaneStmt::Assign {
                            name: "sc".to_owned(),
                            expr: BlockExpr::var("lv").unary(BlockUnaryOp::Sigmoid),
                        }],
                        else_body: vec![
                            // scoring_mode == 2: sqrtsoftplus = sqrt(max(0, softplus(x)))
                            // Stable softplus: x > 20 ? x : log(1 + exp(x))
                            LaneStmt::Let {
                                name: "sp".to_owned(),
                                ty: BlockType::scalar(ScalarType::F32),
                                expr: BlockExpr::select(
                                    BlockExpr::var("lv")
                                        .bin(BlockBinaryOp::Gt, BlockExpr::f32_lit(20.0)),
                                    BlockExpr::var("lv"),
                                    BlockExpr::f32_lit(1.0)
                                        .bin(
                                            BlockBinaryOp::Add,
                                            BlockExpr::var("lv").unary(BlockUnaryOp::Exp),
                                        )
                                        .unary(BlockUnaryOp::Log),
                                ),
                            },
                            LaneStmt::Assign {
                                name: "sc".to_owned(),
                                expr: BlockExpr::var("sp")
                                    .bin(BlockBinaryOp::Max, BlockExpr::f32_lit(0.0))
                                    .unary(BlockUnaryOp::Sqrt),
                            },
                        ],
                    },
                    LaneStmt::Store {
                        space: MemSpace::Shared,
                        buf: "s_scores".to_owned(),
                        elem_ty: ScalarType::F32,
                        index: BlockExpr::var("e"),
                        value: BlockExpr::var("sc"),
                        scope: AccessScope::DisjointPerLane,
                        align: AlignProof::Unaligned,
                    },
                ],
            }],
        },
        // Step 2: Populate s_sel[e] = s_scores[e] + (has_bias != 0 ? bias[e] : 0)
        BlockStmt::LaneFor {
            var: "e".to_owned(),
            ty: ScalarType::U32,
            start: tid.clone(),
            end: BlockExpr::var("num_experts"),
            step: ForStep::Add(BlockExpr::u32_lit(threads)),
            unroll: None,
            body: vec![
                LaneStmt::Let {
                    name: "sel".to_owned(),
                    ty: BlockType::scalar(ScalarType::F32),
                    expr: load_shared_f32(
                        "s_scores",
                        BlockExpr::var("e"),
                        AccessScope::DisjointPerLane,
                    ),
                },
                LaneStmt::If {
                    cond: BlockExpr::var("has_bias").bin(BlockBinaryOp::Ne, BlockExpr::u32_lit(0)),
                    then_body: vec![LaneStmt::Assign {
                        name: "sel".to_owned(),
                        expr: BlockExpr::var("sel").bin(
                            BlockBinaryOp::Add,
                            BlockExpr::load_global(
                                "bias",
                                ScalarType::F32,
                                BlockExpr::var("e").cast(ScalarType::U64),
                            ),
                        ),
                    }],
                    else_body: Vec::new(),
                },
                LaneStmt::Store {
                    space: MemSpace::Shared,
                    buf: "s_sel".to_owned(),
                    elem_ty: ScalarType::F32,
                    index: BlockExpr::var("e"),
                    value: BlockExpr::var("sel"),
                    scope: AccessScope::DisjointPerLane,
                    align: AlignProof::Unaligned,
                },
            ],
        },
        BlockStmt::Sync(SyncOp::cta_shared()),
        // Step 3: Lane 0 performs deterministic group selection + top-K + renorm + scaling
        BlockStmt::LanePredicated {
            cond: tid.bin(BlockBinaryOp::Eq, BlockExpr::u32_lit(0)),
            body: vec![
                LaneStmt::If {
                    cond: BlockExpr::var("n_group")
                        .bin(BlockBinaryOp::Gt, BlockExpr::u32_lit(1))
                        .bin(
                            BlockBinaryOp::And,
                            BlockExpr::var("topk_group")
                                .bin(BlockBinaryOp::Lt, BlockExpr::var("n_group")),
                        ),
                    then_body: vec![
                        LaneStmt::Let {
                            name: "gs".to_owned(),
                            ty: BlockType::scalar(ScalarType::U32),
                            expr: BlockExpr::var("num_experts")
                                .bin(BlockBinaryOp::Div, BlockExpr::var("n_group")),
                        },
                        LaneStmt::For {
                            var: "g".to_owned(),
                            ty: ScalarType::U32,
                            start: BlockExpr::u32_lit(0),
                            end: BlockExpr::var("n_group"),
                            step: ForStep::Add(BlockExpr::u32_lit(1)),
                            unroll: None,
                            body: vec![
                                LaneStmt::Let {
                                    name: "b1".to_owned(),
                                    ty: BlockType::scalar(ScalarType::F32),
                                    expr: mask_val.clone(),
                                },
                                LaneStmt::Let {
                                    name: "b2".to_owned(),
                                    ty: BlockType::scalar(ScalarType::F32),
                                    expr: mask_val.clone(),
                                },
                                LaneStmt::Let {
                                    name: "g_base".to_owned(),
                                    ty: BlockType::scalar(ScalarType::U32),
                                    expr: BlockExpr::var("g")
                                        .bin(BlockBinaryOp::Mul, BlockExpr::var("gs")),
                                },
                                LaneStmt::For {
                                    var: "j".to_owned(),
                                    ty: ScalarType::U32,
                                    start: BlockExpr::u32_lit(0),
                                    end: BlockExpr::var("gs"),
                                    step: ForStep::Add(BlockExpr::u32_lit(1)),
                                    unroll: None,
                                    body: vec![
                                        LaneStmt::Let {
                                            name: "sv".to_owned(),
                                            ty: BlockType::scalar(ScalarType::F32),
                                            expr: load_shared_f32(
                                                "s_sel",
                                                BlockExpr::var("g_base")
                                                    .bin(BlockBinaryOp::Add, BlockExpr::var("j")),
                                                AccessScope::SingleThread,
                                            ),
                                        },
                                        LaneStmt::If {
                                            cond: BlockExpr::var("sv")
                                                .bin(BlockBinaryOp::Gt, BlockExpr::var("b1")),
                                            then_body: vec![
                                                LaneStmt::Assign {
                                                    name: "b2".to_owned(),
                                                    expr: BlockExpr::var("b1"),
                                                },
                                                LaneStmt::Assign {
                                                    name: "b1".to_owned(),
                                                    expr: BlockExpr::var("sv"),
                                                },
                                            ],
                                            else_body: vec![LaneStmt::If {
                                                cond: BlockExpr::var("sv")
                                                    .bin(BlockBinaryOp::Gt, BlockExpr::var("b2")),
                                                then_body: vec![LaneStmt::Assign {
                                                    name: "b2".to_owned(),
                                                    expr: BlockExpr::var("sv"),
                                                }],
                                                else_body: Vec::new(),
                                            }],
                                        },
                                    ],
                                },
                                LaneStmt::Store {
                                    space: MemSpace::Shared,
                                    buf: "s_grp".to_owned(),
                                    elem_ty: ScalarType::F32,
                                    index: BlockExpr::var("g"),
                                    value: BlockExpr::select(
                                        BlockExpr::var("gs")
                                            .bin(BlockBinaryOp::Ge, BlockExpr::u32_lit(2)),
                                        BlockExpr::var("b1")
                                            .bin(BlockBinaryOp::Add, BlockExpr::var("b2")),
                                        BlockExpr::var("b1"),
                                    ),
                                    scope: AccessScope::SingleThread,
                                    align: AlignProof::Unaligned,
                                },
                                LaneStmt::Store {
                                    space: MemSpace::Shared,
                                    buf: "s_grp_ok".to_owned(),
                                    elem_ty: ScalarType::U32,
                                    index: BlockExpr::var("g"),
                                    value: BlockExpr::u32_lit(0),
                                    scope: AccessScope::SingleThread,
                                    align: AlignProof::Unaligned,
                                },
                            ],
                        },
                        // Pick topk_group winning groups
                        LaneStmt::For {
                            var: "gk".to_owned(),
                            ty: ScalarType::U32,
                            start: BlockExpr::u32_lit(0),
                            end: BlockExpr::var("topk_group"),
                            step: ForStep::Add(BlockExpr::u32_lit(1)),
                            unroll: None,
                            body: vec![
                                LaneStmt::Let {
                                    name: "best_gv".to_owned(),
                                    ty: BlockType::scalar(ScalarType::F32),
                                    expr: neg_inf.clone(),
                                },
                                LaneStmt::Let {
                                    name: "best_gi".to_owned(),
                                    ty: BlockType::scalar(ScalarType::U32),
                                    expr: BlockExpr::u32_lit(0),
                                },
                                LaneStmt::For {
                                    var: "g".to_owned(),
                                    ty: ScalarType::U32,
                                    start: BlockExpr::u32_lit(0),
                                    end: BlockExpr::var("n_group"),
                                    step: ForStep::Add(BlockExpr::u32_lit(1)),
                                    unroll: None,
                                    body: vec![LaneStmt::If {
                                        cond: load_shared_u32(
                                            "s_grp_ok",
                                            BlockExpr::var("g"),
                                            AccessScope::SingleThread,
                                        )
                                        .bin(BlockBinaryOp::Eq, BlockExpr::u32_lit(0)),
                                        then_body: vec![
                                            LaneStmt::Let {
                                                name: "gv".to_owned(),
                                                ty: BlockType::scalar(ScalarType::F32),
                                                expr: load_shared_f32(
                                                    "s_grp",
                                                    BlockExpr::var("g"),
                                                    AccessScope::SingleThread,
                                                ),
                                            },
                                            LaneStmt::If {
                                                cond: BlockExpr::var("gv").bin(
                                                    BlockBinaryOp::Gt,
                                                    BlockExpr::var("best_gv"),
                                                ),
                                                then_body: vec![
                                                    LaneStmt::Assign {
                                                        name: "best_gv".to_owned(),
                                                        expr: BlockExpr::var("gv"),
                                                    },
                                                    LaneStmt::Assign {
                                                        name: "best_gi".to_owned(),
                                                        expr: BlockExpr::var("g"),
                                                    },
                                                ],
                                                else_body: Vec::new(),
                                            },
                                        ],
                                        else_body: Vec::new(),
                                    }],
                                },
                                LaneStmt::Store {
                                    space: MemSpace::Shared,
                                    buf: "s_grp_ok".to_owned(),
                                    elem_ty: ScalarType::U32,
                                    index: BlockExpr::var("best_gi"),
                                    value: BlockExpr::u32_lit(1),
                                    scope: AccessScope::SingleThread,
                                    align: AlignProof::Unaligned,
                                },
                            ],
                        },
                        // Mask out unselected groups in s_sel
                        LaneStmt::For {
                            var: "e".to_owned(),
                            ty: ScalarType::U32,
                            start: BlockExpr::u32_lit(0),
                            end: BlockExpr::var("num_experts"),
                            step: ForStep::Add(BlockExpr::u32_lit(1)),
                            unroll: None,
                            body: vec![LaneStmt::If {
                                cond: load_shared_u32(
                                    "s_grp_ok",
                                    BlockExpr::var("e")
                                        .bin(BlockBinaryOp::Div, BlockExpr::var("gs")),
                                    AccessScope::SingleThread,
                                )
                                .bin(BlockBinaryOp::Eq, BlockExpr::u32_lit(0)),
                                then_body: vec![LaneStmt::Store {
                                    space: MemSpace::Shared,
                                    buf: "s_sel".to_owned(),
                                    elem_ty: ScalarType::F32,
                                    index: BlockExpr::var("e"),
                                    value: mask_val.clone(),
                                    scope: AccessScope::SingleThread,
                                    align: AlignProof::Unaligned,
                                }],
                                else_body: Vec::new(),
                            }],
                        },
                    ],
                    else_body: Vec::new(),
                },
                // Select top_k experts across s_sel[0..num_experts]
                LaneStmt::Let {
                    name: "out_base".to_owned(),
                    ty: BlockType::scalar(ScalarType::U64),
                    expr: BlockExpr::var("tok").cast(ScalarType::U64).bin(
                        BlockBinaryOp::Mul,
                        BlockExpr::var("top_k").cast(ScalarType::U64),
                    ),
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
                    end: BlockExpr::var("top_k"),
                    step: ForStep::Add(BlockExpr::u32_lit(1)),
                    unroll: None,
                    body: vec![
                        LaneStmt::Let {
                            name: "best_v".to_owned(),
                            ty: BlockType::scalar(ScalarType::F32),
                            expr: neg_inf,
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
                                    name: "sv".to_owned(),
                                    ty: BlockType::scalar(ScalarType::F32),
                                    expr: load_shared_f32(
                                        "s_sel",
                                        BlockExpr::var("e"),
                                        AccessScope::SingleThread,
                                    ),
                                },
                                LaneStmt::If {
                                    cond: BlockExpr::var("sv")
                                        .bin(BlockBinaryOp::Gt, BlockExpr::var("best_v")),
                                    then_body: vec![
                                        LaneStmt::Assign {
                                            name: "best_v".to_owned(),
                                            expr: BlockExpr::var("sv"),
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
                        LaneStmt::Let {
                            name: "w_val".to_owned(),
                            ty: BlockType::scalar(ScalarType::F32),
                            expr: load_shared_f32(
                                "s_scores",
                                BlockExpr::var("best_e"),
                                AccessScope::SingleThread,
                            ),
                        },
                        LaneStmt::Store {
                            space: MemSpace::Shared,
                            buf: "s_sel".to_owned(),
                            elem_ty: ScalarType::F32,
                            index: BlockExpr::var("best_e"),
                            value: mask_val,
                            scope: AccessScope::SingleThread,
                            align: AlignProof::Unaligned,
                        },
                        LaneStmt::Store {
                            space: MemSpace::Global,
                            buf: "topk_ids".to_owned(),
                            elem_ty: ScalarType::U32,
                            index: BlockExpr::var("out_base").bin(
                                BlockBinaryOp::Add,
                                BlockExpr::var("k").cast(ScalarType::U64),
                            ),
                            value: BlockExpr::var("best_e"),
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
                            value: BlockExpr::var("w_val"),
                            scope: AccessScope::SingleThread,
                            align: AlignProof::Unaligned,
                        },
                        LaneStmt::Assign {
                            name: "w_sum".to_owned(),
                            expr: BlockExpr::var("w_sum")
                                .bin(BlockBinaryOp::Add, BlockExpr::var("w_val")),
                        },
                    ],
                },
                LaneStmt::Let {
                    name: "scale".to_owned(),
                    ty: BlockType::scalar(ScalarType::F32),
                    expr: BlockExpr::select(
                        BlockExpr::var("renorm").bin(BlockBinaryOp::Ne, BlockExpr::u32_lit(0)),
                        BlockExpr::var("routed_scaling_factor").bin(
                            BlockBinaryOp::Div,
                            BlockExpr::var("w_sum")
                                .bin(BlockBinaryOp::Add, BlockExpr::f32_lit(1e-20)),
                        ),
                        BlockExpr::var("routed_scaling_factor"),
                    ),
                },
                LaneStmt::For {
                    var: "k".to_owned(),
                    ty: ScalarType::U32,
                    start: BlockExpr::u32_lit(0),
                    end: BlockExpr::var("top_k"),
                    step: ForStep::Add(BlockExpr::u32_lit(1)),
                    unroll: None,
                    body: vec![
                        LaneStmt::Let {
                            name: "w_idx".to_owned(),
                            ty: BlockType::scalar(ScalarType::U64),
                            expr: BlockExpr::var("out_base").bin(
                                BlockBinaryOp::Add,
                                BlockExpr::var("k").cast(ScalarType::U64),
                            ),
                        },
                        LaneStmt::Let {
                            name: "cur_w".to_owned(),
                            ty: BlockType::scalar(ScalarType::F32),
                            expr: BlockExpr::load_global(
                                "topk_weights",
                                ScalarType::F32,
                                BlockExpr::var("w_idx"),
                            ),
                        },
                        LaneStmt::Store {
                            space: MemSpace::Global,
                            buf: "topk_weights".to_owned(),
                            elem_ty: ScalarType::F32,
                            index: BlockExpr::var("w_idx"),
                            value: BlockExpr::var("cur_w")
                                .bin(BlockBinaryOp::Mul, BlockExpr::var("scale")),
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
            SharedAlloc::new("s_scores", ScalarType::F32, 512, 0),
            SharedAlloc::new("s_sel", ScalarType::F32, 512, 512 * 4),
            SharedAlloc::new("s_grp", ScalarType::F32, 64, 1024 * 4),
            SharedAlloc::new("s_grp_ok", ScalarType::U32, 64, 1088 * 4),
            SharedAlloc::new("s_red", ScalarType::F32, threads as usize, 1152 * 4),
        ],
        body,
    )
}

// ============================================================================
// 6. laminar_attn_res_mix_bf16
// ============================================================================

/// Builds `BlockKernel` for `laminar_attn_res_mix_bf16`:
/// Attention-over-Residuals (`AttnRes`):
/// For each token `t` and stacked state `k in 0..num_states`:
/// `logit[k] = dot(RMSNorm(states[t, k], norm_w, eps), q)`
/// `alpha = softmax(logit)`
/// `out[t, h] = bf16(sum_k alpha[k] * states[t, k, h])`.
#[expect(
    clippy::too_many_lines,
    reason = "Encodes per-state RMSNorm-dot-q CTA reduction, softmax over K states, and weighted sum."
)]
pub(crate) fn build_attn_res_mix_bf16(
    name: &str,
    abi: KernelAbi,
    launch: LaunchGeometry,
) -> BlockKernel {
    let threads = launch.block_dim[0];
    let tid = BlockExpr::Builtin(BlockBuiltin::ThreadIdxX);
    let neg_inf = BlockExpr::f32_lit(-3.402_823_5e38);

    let body = vec![
        BlockStmt::Let {
            name: "tok".to_owned(),
            ty: BlockType::scalar(ScalarType::U32),
            expr: BlockExpr::Builtin(BlockBuiltin::BlockIdxX),
        },
        BlockStmt::UniformEarlyReturn {
            cond: BlockExpr::var("tok").bin(BlockBinaryOp::Ge, BlockExpr::var("n_tokens")),
        },
        BlockStmt::Let {
            name: "tok_state_base".to_owned(),
            ty: BlockType::scalar(ScalarType::U64),
            expr: BlockExpr::var("tok")
                .cast(ScalarType::U64)
                .bin(
                    BlockBinaryOp::Mul,
                    BlockExpr::var("num_states").cast(ScalarType::U64),
                )
                .bin(
                    BlockBinaryOp::Mul,
                    BlockExpr::var("dim").cast(ScalarType::U64),
                ),
        },
        // Compute logit[k] = inv_rms(states[tok, k]) * sum_h (states[tok, k, h] * w[h] * q[h])
        BlockStmt::UniformFor {
            var: "k".to_owned(),
            ty: ScalarType::U32,
            start: BlockExpr::u32_lit(0),
            end: BlockExpr::var("num_states"),
            step: ForStep::Add(BlockExpr::u32_lit(1)),
            unroll: None,
            body: vec![
                BlockStmt::Let {
                    name: "st_base".to_owned(),
                    ty: BlockType::scalar(ScalarType::U64),
                    expr: BlockExpr::var("tok_state_base").bin(
                        BlockBinaryOp::Add,
                        BlockExpr::var("k").cast(ScalarType::U64).bin(
                            BlockBinaryOp::Mul,
                            BlockExpr::var("dim").cast(ScalarType::U64),
                        ),
                    ),
                },
                BlockStmt::Let {
                    name: "ss".to_owned(),
                    ty: BlockType::scalar(ScalarType::F32),
                    expr: BlockExpr::f32_lit(0.0),
                },
                BlockStmt::Let {
                    name: "dot_acc".to_owned(),
                    ty: BlockType::scalar(ScalarType::F32),
                    expr: BlockExpr::f32_lit(0.0),
                },
                BlockStmt::LaneFor {
                    var: "h".to_owned(),
                    ty: ScalarType::U32,
                    start: tid.clone(),
                    end: BlockExpr::var("dim"),
                    step: ForStep::Add(BlockExpr::u32_lit(threads)),
                    unroll: None,
                    body: vec![
                        LaneStmt::Let {
                            name: "sv".to_owned(),
                            ty: BlockType::scalar(ScalarType::F32),
                            expr: BlockExpr::load_global(
                                "states",
                                ScalarType::Bf16,
                                BlockExpr::var("st_base").bin(
                                    BlockBinaryOp::Add,
                                    BlockExpr::var("h").cast(ScalarType::U64),
                                ),
                            )
                            .codec(CodecConvertOp::Bf16ToF32),
                        },
                        LaneStmt::Let {
                            name: "qv".to_owned(),
                            ty: BlockType::scalar(ScalarType::F32),
                            expr: BlockExpr::load_global(
                                "q",
                                ScalarType::Bf16,
                                BlockExpr::var("h").cast(ScalarType::U64),
                            )
                            .codec(CodecConvertOp::Bf16ToF32),
                        },
                        LaneStmt::Let {
                            name: "nw".to_owned(),
                            ty: BlockType::scalar(ScalarType::F32),
                            expr: BlockExpr::f32_lit(1.0),
                        },
                        LaneStmt::If {
                            cond: BlockExpr::var("has_norm_w")
                                .bin(BlockBinaryOp::Ne, BlockExpr::u32_lit(0)),
                            then_body: vec![LaneStmt::Assign {
                                name: "nw".to_owned(),
                                expr: BlockExpr::load_global(
                                    "norm_w",
                                    ScalarType::Bf16,
                                    BlockExpr::var("h").cast(ScalarType::U64),
                                )
                                .codec(CodecConvertOp::Bf16ToF32),
                            }],
                            else_body: Vec::new(),
                        },
                        LaneStmt::Assign {
                            name: "ss".to_owned(),
                            expr: BlockExpr::fma(
                                BlockExpr::var("sv"),
                                BlockExpr::var("sv"),
                                BlockExpr::var("ss"),
                            ),
                        },
                        LaneStmt::Assign {
                            name: "dot_acc".to_owned(),
                            expr: BlockExpr::fma(
                                BlockExpr::var("sv").bin(BlockBinaryOp::Mul, BlockExpr::var("nw")),
                                BlockExpr::var("qv"),
                                BlockExpr::var("dot_acc"),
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
                    trailing_barrier: true,
                },
                BlockStmt::BlockReduce {
                    dst: "total_dot".to_owned(),
                    op: BlockReduceOp::Sum,
                    value: BlockExpr::var("dot_acc"),
                    scratch: "s_red".to_owned(),
                    width: threads,
                    trailing_barrier: true,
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
                BlockStmt::LanePredicated {
                    cond: tid.clone().bin(BlockBinaryOp::Eq, BlockExpr::u32_lit(0)),
                    body: vec![LaneStmt::Store {
                        space: MemSpace::Shared,
                        buf: "s_logits".to_owned(),
                        elem_ty: ScalarType::F32,
                        index: BlockExpr::var("k"),
                        value: BlockExpr::var("total_dot")
                            .bin(BlockBinaryOp::Mul, BlockExpr::var("inv_rms")),
                        scope: AccessScope::SingleThread,
                        align: AlignProof::Unaligned,
                    }],
                },
            ],
        },
        BlockStmt::Sync(SyncOp::cta_shared()),
        // Lane 0 computes softmax over s_logits[0..num_states] -> s_weights[0..num_states]
        BlockStmt::LanePredicated {
            cond: tid.clone().bin(BlockBinaryOp::Eq, BlockExpr::u32_lit(0)),
            body: vec![
                LaneStmt::Let {
                    name: "m_max".to_owned(),
                    ty: BlockType::scalar(ScalarType::F32),
                    expr: neg_inf,
                },
                LaneStmt::For {
                    var: "k".to_owned(),
                    ty: ScalarType::U32,
                    start: BlockExpr::u32_lit(0),
                    end: BlockExpr::var("num_states"),
                    step: ForStep::Add(BlockExpr::u32_lit(1)),
                    unroll: None,
                    body: vec![LaneStmt::Assign {
                        name: "m_max".to_owned(),
                        expr: BlockExpr::var("m_max").bin(
                            BlockBinaryOp::Max,
                            load_shared_f32(
                                "s_logits",
                                BlockExpr::var("k"),
                                AccessScope::SingleThread,
                            ),
                        ),
                    }],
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
                    end: BlockExpr::var("num_states"),
                    step: ForStep::Add(BlockExpr::u32_lit(1)),
                    unroll: None,
                    body: vec![
                        LaneStmt::Let {
                            name: "ex".to_owned(),
                            ty: BlockType::scalar(ScalarType::F32),
                            expr: load_shared_f32(
                                "s_logits",
                                BlockExpr::var("k"),
                                AccessScope::SingleThread,
                            )
                            .bin(BlockBinaryOp::Sub, BlockExpr::var("m_max"))
                            .unary(BlockUnaryOp::Exp),
                        },
                        LaneStmt::Store {
                            space: MemSpace::Shared,
                            buf: "s_weights".to_owned(),
                            elem_ty: ScalarType::F32,
                            index: BlockExpr::var("k"),
                            value: BlockExpr::var("ex"),
                            scope: AccessScope::SingleThread,
                            align: AlignProof::Unaligned,
                        },
                        LaneStmt::Assign {
                            name: "w_sum".to_owned(),
                            expr: BlockExpr::var("w_sum")
                                .bin(BlockBinaryOp::Add, BlockExpr::var("ex")),
                        },
                    ],
                },
                LaneStmt::Let {
                    name: "inv_w".to_owned(),
                    ty: BlockType::scalar(ScalarType::F32),
                    expr: BlockExpr::f32_lit(1.0).bin(
                        BlockBinaryOp::Div,
                        BlockExpr::var("w_sum").bin(BlockBinaryOp::Add, BlockExpr::f32_lit(1e-20)),
                    ),
                },
                LaneStmt::For {
                    var: "k".to_owned(),
                    ty: ScalarType::U32,
                    start: BlockExpr::u32_lit(0),
                    end: BlockExpr::var("num_states"),
                    step: ForStep::Add(BlockExpr::u32_lit(1)),
                    unroll: None,
                    body: vec![LaneStmt::Store {
                        space: MemSpace::Shared,
                        buf: "s_weights".to_owned(),
                        elem_ty: ScalarType::F32,
                        index: BlockExpr::var("k"),
                        value: load_shared_f32(
                            "s_weights",
                            BlockExpr::var("k"),
                            AccessScope::SingleThread,
                        )
                        .bin(BlockBinaryOp::Mul, BlockExpr::var("inv_w")),
                        scope: AccessScope::SingleThread,
                        align: AlignProof::Unaligned,
                    }],
                },
            ],
        },
        BlockStmt::Sync(SyncOp::cta_shared()),
        // Weighted sum across K states into out[tok, h]
        BlockStmt::Let {
            name: "out_base".to_owned(),
            ty: BlockType::scalar(ScalarType::U64),
            expr: BlockExpr::var("tok").cast(ScalarType::U64).bin(
                BlockBinaryOp::Mul,
                BlockExpr::var("dim").cast(ScalarType::U64),
            ),
        },
        BlockStmt::LaneFor {
            var: "h".to_owned(),
            ty: ScalarType::U32,
            start: tid,
            end: BlockExpr::var("dim"),
            step: ForStep::Add(BlockExpr::u32_lit(threads)),
            unroll: None,
            body: vec![
                LaneStmt::Let {
                    name: "acc".to_owned(),
                    ty: BlockType::scalar(ScalarType::F32),
                    expr: BlockExpr::f32_lit(0.0),
                },
                LaneStmt::For {
                    var: "k".to_owned(),
                    ty: ScalarType::U32,
                    start: BlockExpr::u32_lit(0),
                    end: BlockExpr::var("num_states"),
                    step: ForStep::Add(BlockExpr::u32_lit(1)),
                    unroll: None,
                    body: vec![
                        LaneStmt::Let {
                            name: "wk".to_owned(),
                            ty: BlockType::scalar(ScalarType::F32),
                            expr: load_shared_f32(
                                "s_weights",
                                BlockExpr::var("k"),
                                AccessScope::CrossWarp,
                            ),
                        },
                        LaneStmt::Let {
                            name: "sv".to_owned(),
                            ty: BlockType::scalar(ScalarType::F32),
                            expr: BlockExpr::load_global(
                                "states",
                                ScalarType::Bf16,
                                BlockExpr::var("tok_state_base")
                                    .bin(
                                        BlockBinaryOp::Add,
                                        BlockExpr::var("k").cast(ScalarType::U64).bin(
                                            BlockBinaryOp::Mul,
                                            BlockExpr::var("dim").cast(ScalarType::U64),
                                        ),
                                    )
                                    .bin(
                                        BlockBinaryOp::Add,
                                        BlockExpr::var("h").cast(ScalarType::U64),
                                    ),
                            )
                            .codec(CodecConvertOp::Bf16ToF32),
                        },
                        LaneStmt::Assign {
                            name: "acc".to_owned(),
                            expr: BlockExpr::fma(
                                BlockExpr::var("wk"),
                                BlockExpr::var("sv"),
                                BlockExpr::var("acc"),
                            ),
                        },
                    ],
                },
                LaneStmt::Store {
                    space: MemSpace::Global,
                    buf: "out".to_owned(),
                    elem_ty: ScalarType::Bf16,
                    index: BlockExpr::var("out_base").bin(
                        BlockBinaryOp::Add,
                        BlockExpr::var("h").cast(ScalarType::U64),
                    ),
                    value: BlockExpr::var("acc").codec(CodecConvertOp::F32ToBf16),
                    scope: AccessScope::CrossWarp,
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
            SharedAlloc::new("s_logits", ScalarType::F32, 64, 0),
            SharedAlloc::new("s_weights", ScalarType::F32, 64, 64 * 4),
            SharedAlloc::new("s_red", ScalarType::F32, threads as usize, 128 * 4),
        ],
        body,
    )
}

// ============================================================================
// 7. laminar_mhc_mix_bf16
// ============================================================================

/// Builds `BlockKernel` for `laminar_mhc_mix_bf16`:
/// Multi-stream Hyper-Connections (`mHC`):
/// `streams_out[t, s_out, h] = bf16(sum_{s_in} h_res[s_out, s_in] * streams_in[t, s_in, h] + h_post[s_out] * branch[t, h])`.
/// Launch: `grid = [n_tokens, num_streams, 1]`, `block = [256, 1, 1]`.
#[expect(
    clippy::too_many_lines,
    reason = "Encodes 2D (token, stream) doubly-stochastic stream mixing plus branch injection in BlockIr."
)]
pub(crate) fn build_mhc_mix_bf16(
    name: &str,
    abi: KernelAbi,
    launch: LaunchGeometry,
) -> BlockKernel {
    let threads = launch.block_dim[0];
    let tid = BlockExpr::Builtin(BlockBuiltin::ThreadIdxX);

    let body = vec![
        BlockStmt::Let {
            name: "tok".to_owned(),
            ty: BlockType::scalar(ScalarType::U32),
            expr: BlockExpr::Builtin(BlockBuiltin::BlockIdxX),
        },
        BlockStmt::Let {
            name: "s_out".to_owned(),
            ty: BlockType::scalar(ScalarType::U32),
            expr: BlockExpr::Builtin(BlockBuiltin::BlockIdxY),
        },
        BlockStmt::UniformEarlyReturn {
            cond: BlockExpr::var("tok")
                .bin(BlockBinaryOp::Ge, BlockExpr::var("n_tokens"))
                .bin(
                    BlockBinaryOp::Or,
                    BlockExpr::var("s_out").bin(BlockBinaryOp::Ge, BlockExpr::var("num_streams")),
                ),
        },
        BlockStmt::Let {
            name: "hp".to_owned(),
            ty: BlockType::scalar(ScalarType::F32),
            expr: BlockExpr::load_global(
                "h_post",
                ScalarType::F32,
                BlockExpr::var("s_out").cast(ScalarType::U64),
            ),
        },
        BlockStmt::Let {
            name: "h_res_row".to_owned(),
            ty: BlockType::scalar(ScalarType::U64),
            expr: BlockExpr::var("s_out").cast(ScalarType::U64).bin(
                BlockBinaryOp::Mul,
                BlockExpr::var("num_streams").cast(ScalarType::U64),
            ),
        },
        BlockStmt::Let {
            name: "tok_stream_base".to_owned(),
            ty: BlockType::scalar(ScalarType::U64),
            expr: BlockExpr::var("tok")
                .cast(ScalarType::U64)
                .bin(
                    BlockBinaryOp::Mul,
                    BlockExpr::var("num_streams").cast(ScalarType::U64),
                )
                .bin(
                    BlockBinaryOp::Mul,
                    BlockExpr::var("dim").cast(ScalarType::U64),
                ),
        },
        BlockStmt::Let {
            name: "branch_base".to_owned(),
            ty: BlockType::scalar(ScalarType::U64),
            expr: BlockExpr::var("tok").cast(ScalarType::U64).bin(
                BlockBinaryOp::Mul,
                BlockExpr::var("dim").cast(ScalarType::U64),
            ),
        },
        BlockStmt::Let {
            name: "out_base".to_owned(),
            ty: BlockType::scalar(ScalarType::U64),
            expr: BlockExpr::var("tok_stream_base").bin(
                BlockBinaryOp::Add,
                BlockExpr::var("s_out").cast(ScalarType::U64).bin(
                    BlockBinaryOp::Mul,
                    BlockExpr::var("dim").cast(ScalarType::U64),
                ),
            ),
        },
        BlockStmt::LaneFor {
            var: "h".to_owned(),
            ty: ScalarType::U32,
            start: tid,
            end: BlockExpr::var("dim"),
            step: ForStep::Add(BlockExpr::u32_lit(threads)),
            unroll: None,
            body: vec![
                LaneStmt::Let {
                    name: "acc".to_owned(),
                    ty: BlockType::scalar(ScalarType::F32),
                    expr: BlockExpr::var("hp").bin(
                        BlockBinaryOp::Mul,
                        BlockExpr::load_global(
                            "branch",
                            ScalarType::Bf16,
                            BlockExpr::var("branch_base").bin(
                                BlockBinaryOp::Add,
                                BlockExpr::var("h").cast(ScalarType::U64),
                            ),
                        )
                        .codec(CodecConvertOp::Bf16ToF32),
                    ),
                },
                LaneStmt::For {
                    var: "s_in".to_owned(),
                    ty: ScalarType::U32,
                    start: BlockExpr::u32_lit(0),
                    end: BlockExpr::var("num_streams"),
                    step: ForStep::Add(BlockExpr::u32_lit(1)),
                    unroll: None,
                    body: vec![
                        LaneStmt::Let {
                            name: "coeff".to_owned(),
                            ty: BlockType::scalar(ScalarType::F32),
                            expr: BlockExpr::load_global(
                                "h_res",
                                ScalarType::F32,
                                BlockExpr::var("h_res_row").bin(
                                    BlockBinaryOp::Add,
                                    BlockExpr::var("s_in").cast(ScalarType::U64),
                                ),
                            ),
                        },
                        LaneStmt::Let {
                            name: "sv".to_owned(),
                            ty: BlockType::scalar(ScalarType::F32),
                            expr: BlockExpr::load_global(
                                "streams_in",
                                ScalarType::Bf16,
                                BlockExpr::var("tok_stream_base")
                                    .bin(
                                        BlockBinaryOp::Add,
                                        BlockExpr::var("s_in").cast(ScalarType::U64).bin(
                                            BlockBinaryOp::Mul,
                                            BlockExpr::var("dim").cast(ScalarType::U64),
                                        ),
                                    )
                                    .bin(
                                        BlockBinaryOp::Add,
                                        BlockExpr::var("h").cast(ScalarType::U64),
                                    ),
                            )
                            .codec(CodecConvertOp::Bf16ToF32),
                        },
                        LaneStmt::Assign {
                            name: "acc".to_owned(),
                            expr: BlockExpr::fma(
                                BlockExpr::var("coeff"),
                                BlockExpr::var("sv"),
                                BlockExpr::var("acc"),
                            ),
                        },
                    ],
                },
                LaneStmt::Store {
                    space: MemSpace::Global,
                    buf: "streams_out".to_owned(),
                    elem_ty: ScalarType::Bf16,
                    index: BlockExpr::var("out_base").bin(
                        BlockBinaryOp::Add,
                        BlockExpr::var("h").cast(ScalarType::U64),
                    ),
                    value: BlockExpr::var("acc").codec(CodecConvertOp::F32ToBf16),
                    scope: AccessScope::CrossWarp,
                    align: AlignProof::Unaligned,
                },
            ],
        },
    ];

    mk_kernel(name, abi, launch, Vec::new(), body)
}

// ============================================================================
// 8. laminar_conv1d_short_bf16
// ============================================================================

/// Builds `BlockKernel` for `laminar_conv1d_short_bf16`:
/// General causal depthwise short Conv1D over rolling shift state `[channels, k_size - 1]`
/// with optional `conv_b` bias (`has_bias != 0`) and optional SiLU (`apply_silu != 0`).
/// Launch: `grid = [ceil(channels / 256), 1, 1]`, `block = [256, 1, 1]`.
#[expect(
    clippy::too_many_lines,
    reason = "Encodes arbitrary k_size >= 1 causal depthwise short Conv1D with in-place shift state, optional bias, and optional SiLU."
)]
pub(crate) fn build_conv1d_short_bf16(
    name: &str,
    abi: KernelAbi,
    launch: LaunchGeometry,
) -> BlockKernel {
    let threads = launch.block_dim[0];
    let c_expr = BlockExpr::Builtin(BlockBuiltin::BlockIdxX)
        .bin(BlockBinaryOp::Mul, BlockExpr::u32_lit(threads))
        .bin(
            BlockBinaryOp::Add,
            BlockExpr::Builtin(BlockBuiltin::ThreadIdxX),
        );

    let body = vec![
        BlockStmt::UniformEarlyReturn {
            cond: BlockExpr::var("n_tokens")
                .bin(BlockBinaryOp::Eq, BlockExpr::u32_lit(0))
                .bin(
                    BlockBinaryOp::Or,
                    BlockExpr::var("k_size").bin(BlockBinaryOp::Eq, BlockExpr::u32_lit(0)),
                ),
        },
        BlockStmt::Let {
            name: "state_len".to_owned(),
            ty: BlockType::scalar(ScalarType::U32),
            expr: BlockExpr::var("k_size").bin(BlockBinaryOp::Sub, BlockExpr::u32_lit(1)),
        },
        BlockStmt::LanePredicated {
            cond: c_expr
                .clone()
                .bin(BlockBinaryOp::Lt, BlockExpr::var("channels")),
            body: vec![
                LaneStmt::Let {
                    name: "c".to_owned(),
                    ty: BlockType::scalar(ScalarType::U32),
                    expr: c_expr,
                },
                LaneStmt::Let {
                    name: "bias".to_owned(),
                    ty: BlockType::scalar(ScalarType::F32),
                    expr: BlockExpr::f32_lit(0.0),
                },
                LaneStmt::If {
                    cond: BlockExpr::var("has_bias").bin(BlockBinaryOp::Ne, BlockExpr::u32_lit(0)),
                    then_body: vec![LaneStmt::Assign {
                        name: "bias".to_owned(),
                        expr: BlockExpr::load_global(
                            "conv_b",
                            ScalarType::F32,
                            BlockExpr::var("c").cast(ScalarType::U64),
                        ),
                    }],
                    else_body: Vec::new(),
                },
                LaneStmt::Let {
                    name: "st_base".to_owned(),
                    ty: BlockType::scalar(ScalarType::U64),
                    expr: BlockExpr::var("c").cast(ScalarType::U64).bin(
                        BlockBinaryOp::Mul,
                        BlockExpr::var("state_len").cast(ScalarType::U64),
                    ),
                },
                LaneStmt::Let {
                    name: "w_base".to_owned(),
                    ty: BlockType::scalar(ScalarType::U64),
                    expr: BlockExpr::var("c").cast(ScalarType::U64).bin(
                        BlockBinaryOp::Mul,
                        BlockExpr::var("k_size").cast(ScalarType::U64),
                    ),
                },
                LaneStmt::For {
                    var: "t".to_owned(),
                    ty: ScalarType::U32,
                    start: BlockExpr::u32_lit(0),
                    end: BlockExpr::var("n_tokens"),
                    step: ForStep::Add(BlockExpr::u32_lit(1)),
                    unroll: None,
                    body: vec![
                        LaneStmt::Let {
                            name: "io_idx".to_owned(),
                            ty: BlockType::scalar(ScalarType::U64),
                            expr: BlockExpr::var("t")
                                .cast(ScalarType::U64)
                                .bin(
                                    BlockBinaryOp::Mul,
                                    BlockExpr::var("channels").cast(ScalarType::U64),
                                )
                                .bin(
                                    BlockBinaryOp::Add,
                                    BlockExpr::var("c").cast(ScalarType::U64),
                                ),
                        },
                        LaneStmt::Let {
                            name: "xt".to_owned(),
                            ty: BlockType::scalar(ScalarType::F32),
                            expr: BlockExpr::load_global(
                                "x",
                                ScalarType::Bf16,
                                BlockExpr::var("io_idx"),
                            )
                            .codec(CodecConvertOp::Bf16ToF32),
                        },
                        LaneStmt::Let {
                            name: "acc".to_owned(),
                            ty: BlockType::scalar(ScalarType::F32),
                            expr: BlockExpr::var("bias"),
                        },
                        LaneStmt::For {
                            var: "k".to_owned(),
                            ty: ScalarType::U32,
                            start: BlockExpr::u32_lit(0),
                            end: BlockExpr::var("state_len"),
                            step: ForStep::Add(BlockExpr::u32_lit(1)),
                            unroll: None,
                            body: vec![LaneStmt::Assign {
                                name: "acc".to_owned(),
                                expr: BlockExpr::fma(
                                    BlockExpr::load_global(
                                        "conv_state",
                                        ScalarType::F32,
                                        BlockExpr::var("st_base").bin(
                                            BlockBinaryOp::Add,
                                            BlockExpr::var("k").cast(ScalarType::U64),
                                        ),
                                    ),
                                    BlockExpr::load_global(
                                        "conv_w",
                                        ScalarType::F32,
                                        BlockExpr::var("w_base").bin(
                                            BlockBinaryOp::Add,
                                            BlockExpr::var("k").cast(ScalarType::U64),
                                        ),
                                    ),
                                    BlockExpr::var("acc"),
                                ),
                            }],
                        },
                        LaneStmt::Assign {
                            name: "acc".to_owned(),
                            expr: BlockExpr::fma(
                                BlockExpr::var("xt"),
                                BlockExpr::load_global(
                                    "conv_w",
                                    ScalarType::F32,
                                    BlockExpr::var("w_base").bin(
                                        BlockBinaryOp::Add,
                                        BlockExpr::var("state_len").cast(ScalarType::U64),
                                    ),
                                ),
                                BlockExpr::var("acc"),
                            ),
                        },
                        // Shift conv_state left by 1 and push xt into newest slot
                        LaneStmt::If {
                            cond: BlockExpr::var("state_len")
                                .bin(BlockBinaryOp::Gt, BlockExpr::u32_lit(0)),
                            then_body: vec![
                                LaneStmt::Let {
                                    name: "shift_end".to_owned(),
                                    ty: BlockType::scalar(ScalarType::U32),
                                    expr: BlockExpr::var("state_len")
                                        .bin(BlockBinaryOp::Sub, BlockExpr::u32_lit(1)),
                                },
                                LaneStmt::For {
                                    var: "k".to_owned(),
                                    ty: ScalarType::U32,
                                    start: BlockExpr::u32_lit(0),
                                    end: BlockExpr::var("shift_end"),
                                    step: ForStep::Add(BlockExpr::u32_lit(1)),
                                    unroll: None,
                                    body: vec![LaneStmt::Store {
                                        space: MemSpace::Global,
                                        buf: "conv_state".to_owned(),
                                        elem_ty: ScalarType::F32,
                                        index: BlockExpr::var("st_base").bin(
                                            BlockBinaryOp::Add,
                                            BlockExpr::var("k").cast(ScalarType::U64),
                                        ),
                                        value: BlockExpr::load_global(
                                            "conv_state",
                                            ScalarType::F32,
                                            BlockExpr::var("st_base")
                                                .bin(
                                                    BlockBinaryOp::Add,
                                                    BlockExpr::var("k").cast(ScalarType::U64),
                                                )
                                                .bin(BlockBinaryOp::Add, BlockExpr::u64_lit(1)),
                                        ),
                                        scope: AccessScope::CrossWarp,
                                        align: AlignProof::Unaligned,
                                    }],
                                },
                                LaneStmt::Store {
                                    space: MemSpace::Global,
                                    buf: "conv_state".to_owned(),
                                    elem_ty: ScalarType::F32,
                                    index: BlockExpr::var("st_base").bin(
                                        BlockBinaryOp::Add,
                                        BlockExpr::var("shift_end").cast(ScalarType::U64),
                                    ),
                                    value: BlockExpr::var("xt"),
                                    scope: AccessScope::CrossWarp,
                                    align: AlignProof::Unaligned,
                                },
                            ],
                            else_body: Vec::new(),
                        },
                        LaneStmt::Let {
                            name: "out_val".to_owned(),
                            ty: BlockType::scalar(ScalarType::F32),
                            expr: BlockExpr::select(
                                BlockExpr::var("apply_silu")
                                    .bin(BlockBinaryOp::Ne, BlockExpr::u32_lit(0)),
                                BlockExpr::var("acc").unary(BlockUnaryOp::Silu),
                                BlockExpr::var("acc"),
                            ),
                        },
                        LaneStmt::Store {
                            space: MemSpace::Global,
                            buf: "y".to_owned(),
                            elem_ty: ScalarType::Bf16,
                            index: BlockExpr::var("io_idx"),
                            value: BlockExpr::var("out_val").codec(CodecConvertOp::F32ToBf16),
                            scope: AccessScope::CrossWarp,
                            align: AlignProof::Unaligned,
                        },
                    ],
                },
            ],
        },
    ];

    mk_kernel(name, abi, launch, Vec::new(), body)
}

// ============================================================================
// 9. laminar_delta_rule_step_bf16
// ============================================================================

/// Builds `BlockKernel` for `laminar_delta_rule_step_bf16`:
/// Generic Gated Delta-Rule / KDA / GDN linear-attention recurrence with state layout
/// `[n_heads, k_dim, v_dim]` (100% coalesced across `v_dim`):
/// 1. `S_dec[h, d, j] = decay_t * S_{t-1}[h, d, j]` (`vector_decay == 0`: scalar per head; `!= 0`: per `d`)
/// 2. `v_pred[j] = sum_d S_dec[h, d, j] * k_t[h, d]`
/// 3. `delta[j] = beta_t[h] * (v_t[h, j] - v_pred[j])`
/// 4. `S_t[h, d, j] = S_dec[h, d, j] + k_t[h, d] * delta[j]`
/// 5. `y_t[h, j] = bf16(sum_d S_t[h, d, j] * q_t[h, d])`.
///
/// Launch: `grid = [n_heads, 1, 1]`, `block = [256, 1, 1]`.
#[expect(
    clippy::too_many_lines,
    reason = "Encodes coalesced Gated Delta-Rule / KDA recurrence with both scalar and vector decay modes."
)]
pub(crate) fn build_delta_rule_step_bf16(
    name: &str,
    abi: KernelAbi,
    launch: LaunchGeometry,
) -> BlockKernel {
    let threads = launch.block_dim[0];
    let tid = BlockExpr::Builtin(BlockBuiltin::ThreadIdxX);

    let body = vec![
        BlockStmt::Let {
            name: "h".to_owned(),
            ty: BlockType::scalar(ScalarType::U32),
            expr: BlockExpr::Builtin(BlockBuiltin::BlockIdxX),
        },
        BlockStmt::UniformEarlyReturn {
            cond: BlockExpr::var("h").bin(BlockBinaryOp::Ge, BlockExpr::var("n_heads")),
        },
        BlockStmt::Let {
            name: "head_state_base".to_owned(),
            ty: BlockType::scalar(ScalarType::U64),
            expr: BlockExpr::var("h")
                .cast(ScalarType::U64)
                .bin(
                    BlockBinaryOp::Mul,
                    BlockExpr::var("k_dim").cast(ScalarType::U64),
                )
                .bin(
                    BlockBinaryOp::Mul,
                    BlockExpr::var("v_dim").cast(ScalarType::U64),
                ),
        },
        BlockStmt::UniformFor {
            var: "t".to_owned(),
            ty: ScalarType::U32,
            start: BlockExpr::u32_lit(0),
            end: BlockExpr::var("n_tokens"),
            step: ForStep::Add(BlockExpr::u32_lit(1)),
            unroll: None,
            body: vec![
                BlockStmt::Let {
                    name: "th".to_owned(),
                    ty: BlockType::scalar(ScalarType::U64),
                    expr: BlockExpr::var("t")
                        .cast(ScalarType::U64)
                        .bin(
                            BlockBinaryOp::Mul,
                            BlockExpr::var("n_heads").cast(ScalarType::U64),
                        )
                        .bin(
                            BlockBinaryOp::Add,
                            BlockExpr::var("h").cast(ScalarType::U64),
                        ),
                },
                BlockStmt::Let {
                    name: "qk_base".to_owned(),
                    ty: BlockType::scalar(ScalarType::U64),
                    expr: BlockExpr::var("th").bin(
                        BlockBinaryOp::Mul,
                        BlockExpr::var("k_dim").cast(ScalarType::U64),
                    ),
                },
                BlockStmt::Let {
                    name: "v_base".to_owned(),
                    ty: BlockType::scalar(ScalarType::U64),
                    expr: BlockExpr::var("th").bin(
                        BlockBinaryOp::Mul,
                        BlockExpr::var("v_dim").cast(ScalarType::U64),
                    ),
                },
                BlockStmt::Let {
                    name: "beta_t".to_owned(),
                    ty: BlockType::scalar(ScalarType::F32),
                    expr: BlockExpr::load_global("beta", ScalarType::F32, BlockExpr::var("th")),
                },
                BlockStmt::LaneFor {
                    var: "j".to_owned(),
                    ty: ScalarType::U32,
                    start: tid.clone(),
                    end: BlockExpr::var("v_dim"),
                    step: ForStep::Add(BlockExpr::u32_lit(threads)),
                    unroll: None,
                    body: vec![
                        LaneStmt::Let {
                            name: "v_pred".to_owned(),
                            ty: BlockType::scalar(ScalarType::F32),
                            expr: BlockExpr::f32_lit(0.0),
                        },
                        // Pass 1: decay state in-place and accumulate v_pred[j] = sum_d S_dec[d, j] * k[d]
                        LaneStmt::For {
                            var: "d".to_owned(),
                            ty: ScalarType::U32,
                            start: BlockExpr::u32_lit(0),
                            end: BlockExpr::var("k_dim"),
                            step: ForStep::Add(BlockExpr::u32_lit(1)),
                            unroll: None,
                            body: vec![
                                LaneStmt::Let {
                                    name: "s_idx".to_owned(),
                                    ty: BlockType::scalar(ScalarType::U64),
                                    expr: BlockExpr::var("head_state_base")
                                        .bin(
                                            BlockBinaryOp::Add,
                                            BlockExpr::var("d").cast(ScalarType::U64).bin(
                                                BlockBinaryOp::Mul,
                                                BlockExpr::var("v_dim").cast(ScalarType::U64),
                                            ),
                                        )
                                        .bin(
                                            BlockBinaryOp::Add,
                                            BlockExpr::var("j").cast(ScalarType::U64),
                                        ),
                                },
                                LaneStmt::Let {
                                    name: "g".to_owned(),
                                    ty: BlockType::scalar(ScalarType::F32),
                                    expr: BlockExpr::f32_lit(1.0),
                                },
                                LaneStmt::If {
                                    cond: BlockExpr::var("vector_decay")
                                        .bin(BlockBinaryOp::Ne, BlockExpr::u32_lit(0)),
                                    then_body: vec![LaneStmt::Assign {
                                        name: "g".to_owned(),
                                        expr: BlockExpr::load_global(
                                            "decay",
                                            ScalarType::F32,
                                            BlockExpr::var("qk_base").bin(
                                                BlockBinaryOp::Add,
                                                BlockExpr::var("d").cast(ScalarType::U64),
                                            ),
                                        ),
                                    }],
                                    else_body: vec![LaneStmt::Assign {
                                        name: "g".to_owned(),
                                        expr: BlockExpr::load_global(
                                            "decay",
                                            ScalarType::F32,
                                            BlockExpr::var("th"),
                                        ),
                                    }],
                                },
                                LaneStmt::Let {
                                    name: "s_dec".to_owned(),
                                    ty: BlockType::scalar(ScalarType::F32),
                                    expr: BlockExpr::load_global(
                                        "state",
                                        ScalarType::F32,
                                        BlockExpr::var("s_idx"),
                                    )
                                    .bin(BlockBinaryOp::Mul, BlockExpr::var("g")),
                                },
                                LaneStmt::Store {
                                    space: MemSpace::Global,
                                    buf: "state".to_owned(),
                                    elem_ty: ScalarType::F32,
                                    index: BlockExpr::var("s_idx"),
                                    value: BlockExpr::var("s_dec"),
                                    scope: AccessScope::CrossWarp,
                                    align: AlignProof::Unaligned,
                                },
                                LaneStmt::Let {
                                    name: "kd".to_owned(),
                                    ty: BlockType::scalar(ScalarType::F32),
                                    expr: BlockExpr::load_global(
                                        "k",
                                        ScalarType::Bf16,
                                        BlockExpr::var("qk_base").bin(
                                            BlockBinaryOp::Add,
                                            BlockExpr::var("d").cast(ScalarType::U64),
                                        ),
                                    )
                                    .codec(CodecConvertOp::Bf16ToF32),
                                },
                                LaneStmt::Assign {
                                    name: "v_pred".to_owned(),
                                    expr: BlockExpr::fma(
                                        BlockExpr::var("s_dec"),
                                        BlockExpr::var("kd"),
                                        BlockExpr::var("v_pred"),
                                    ),
                                },
                            ],
                        },
                        LaneStmt::Let {
                            name: "vj".to_owned(),
                            ty: BlockType::scalar(ScalarType::F32),
                            expr: BlockExpr::load_global(
                                "v",
                                ScalarType::Bf16,
                                BlockExpr::var("v_base").bin(
                                    BlockBinaryOp::Add,
                                    BlockExpr::var("j").cast(ScalarType::U64),
                                ),
                            )
                            .codec(CodecConvertOp::Bf16ToF32),
                        },
                        LaneStmt::Let {
                            name: "delta".to_owned(),
                            ty: BlockType::scalar(ScalarType::F32),
                            expr: BlockExpr::var("beta_t").bin(
                                BlockBinaryOp::Mul,
                                BlockExpr::var("vj")
                                    .bin(BlockBinaryOp::Sub, BlockExpr::var("v_pred")),
                            ),
                        },
                        // Pass 2: rank-1 update S_t[d, j] += k[d] * delta and readout y[j] = sum_d S_t[d, j] * q[d]
                        LaneStmt::Let {
                            name: "y_acc".to_owned(),
                            ty: BlockType::scalar(ScalarType::F32),
                            expr: BlockExpr::f32_lit(0.0),
                        },
                        LaneStmt::For {
                            var: "d".to_owned(),
                            ty: ScalarType::U32,
                            start: BlockExpr::u32_lit(0),
                            end: BlockExpr::var("k_dim"),
                            step: ForStep::Add(BlockExpr::u32_lit(1)),
                            unroll: None,
                            body: vec![
                                LaneStmt::Let {
                                    name: "s_idx".to_owned(),
                                    ty: BlockType::scalar(ScalarType::U64),
                                    expr: BlockExpr::var("head_state_base")
                                        .bin(
                                            BlockBinaryOp::Add,
                                            BlockExpr::var("d").cast(ScalarType::U64).bin(
                                                BlockBinaryOp::Mul,
                                                BlockExpr::var("v_dim").cast(ScalarType::U64),
                                            ),
                                        )
                                        .bin(
                                            BlockBinaryOp::Add,
                                            BlockExpr::var("j").cast(ScalarType::U64),
                                        ),
                                },
                                LaneStmt::Let {
                                    name: "kd".to_owned(),
                                    ty: BlockType::scalar(ScalarType::F32),
                                    expr: BlockExpr::load_global(
                                        "k",
                                        ScalarType::Bf16,
                                        BlockExpr::var("qk_base").bin(
                                            BlockBinaryOp::Add,
                                            BlockExpr::var("d").cast(ScalarType::U64),
                                        ),
                                    )
                                    .codec(CodecConvertOp::Bf16ToF32),
                                },
                                LaneStmt::Let {
                                    name: "qd".to_owned(),
                                    ty: BlockType::scalar(ScalarType::F32),
                                    expr: BlockExpr::load_global(
                                        "q",
                                        ScalarType::Bf16,
                                        BlockExpr::var("qk_base").bin(
                                            BlockBinaryOp::Add,
                                            BlockExpr::var("d").cast(ScalarType::U64),
                                        ),
                                    )
                                    .codec(CodecConvertOp::Bf16ToF32),
                                },
                                LaneStmt::Let {
                                    name: "s_new".to_owned(),
                                    ty: BlockType::scalar(ScalarType::F32),
                                    expr: BlockExpr::fma(
                                        BlockExpr::var("kd"),
                                        BlockExpr::var("delta"),
                                        BlockExpr::load_global(
                                            "state",
                                            ScalarType::F32,
                                            BlockExpr::var("s_idx"),
                                        ),
                                    ),
                                },
                                LaneStmt::Store {
                                    space: MemSpace::Global,
                                    buf: "state".to_owned(),
                                    elem_ty: ScalarType::F32,
                                    index: BlockExpr::var("s_idx"),
                                    value: BlockExpr::var("s_new"),
                                    scope: AccessScope::CrossWarp,
                                    align: AlignProof::Unaligned,
                                },
                                LaneStmt::Assign {
                                    name: "y_acc".to_owned(),
                                    expr: BlockExpr::fma(
                                        BlockExpr::var("s_new"),
                                        BlockExpr::var("qd"),
                                        BlockExpr::var("y_acc"),
                                    ),
                                },
                            ],
                        },
                        LaneStmt::Store {
                            space: MemSpace::Global,
                            buf: "y".to_owned(),
                            elem_ty: ScalarType::Bf16,
                            index: BlockExpr::var("v_base").bin(
                                BlockBinaryOp::Add,
                                BlockExpr::var("j").cast(ScalarType::U64),
                            ),
                            value: BlockExpr::var("y_acc").codec(CodecConvertOp::F32ToBf16),
                            scope: AccessScope::CrossWarp,
                            align: AlignProof::Unaligned,
                        },
                    ],
                },
            ],
        },
    ];

    mk_kernel(name, abi, launch, Vec::new(), body)
}

// ============================================================================
// 10. laminar_gqa_attn_sink_bf16
// ============================================================================

/// Builds `BlockKernel` for `laminar_gqa_attn_sink_bf16`:
/// Causal / sliding-window GQA attention over BF16 KV cache with learned per-head attention
/// sink logit initialized into online softmax (`m = sinks[q_head], l = 1.0`) and optional
/// logit softcapping (`softcap > 0.0`).
/// Launch: `grid = [n_q_heads, n_toks, 1]`, `block = [128, 1, 1]`.
#[expect(
    clippy::too_many_lines,
    reason = "Encodes online-softmax GQA attention initialized with learned per-head sink logit, optional sliding window, ring-wrap, and logit softcap."
)]
pub(crate) fn build_gqa_attn_sink_bf16(
    name: &str,
    abi: KernelAbi,
    launch: LaunchGeometry,
) -> BlockKernel {
    let threads = launch.block_dim[0];
    let tid = BlockExpr::Builtin(BlockBuiltin::ThreadIdxX);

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
                .bin(BlockBinaryOp::Ge, BlockExpr::var("n_q_heads"))
                .bin(
                    BlockBinaryOp::Or,
                    BlockExpr::var("t").bin(BlockBinaryOp::Ge, BlockExpr::var("n_toks")),
                ),
        },
        BlockStmt::Let {
            name: "gqa".to_owned(),
            ty: BlockType::scalar(ScalarType::U32),
            expr: BlockExpr::var("n_q_heads").bin(BlockBinaryOp::Div, BlockExpr::var("n_kv_heads")),
        },
        BlockStmt::Let {
            name: "kvh".to_owned(),
            ty: BlockType::scalar(ScalarType::U32),
            expr: BlockExpr::var("qh").bin(BlockBinaryOp::Div, BlockExpr::var("gqa")),
        },
        BlockStmt::Let {
            name: "q_pos".to_owned(),
            ty: BlockType::scalar(ScalarType::U32),
            expr: BlockExpr::var("pos0").bin(BlockBinaryOp::Add, BlockExpr::var("t")),
        },
        BlockStmt::Let {
            name: "end_pos".to_owned(),
            ty: BlockType::scalar(ScalarType::U32),
            expr: BlockExpr::var("q_pos").bin(BlockBinaryOp::Add, BlockExpr::u32_lit(1)),
        },
        BlockStmt::Let {
            name: "start_pos".to_owned(),
            ty: BlockType::scalar(ScalarType::U32),
            expr: BlockExpr::select(
                BlockExpr::var("window")
                    .bin(BlockBinaryOp::Gt, BlockExpr::u32_lit(0))
                    .bin(
                        BlockBinaryOp::And,
                        BlockExpr::var("end_pos").bin(BlockBinaryOp::Gt, BlockExpr::var("window")),
                    ),
                BlockExpr::var("end_pos").bin(BlockBinaryOp::Sub, BlockExpr::var("window")),
                BlockExpr::u32_lit(0),
            ),
        },
        BlockStmt::Let {
            name: "q_base".to_owned(),
            ty: BlockType::scalar(ScalarType::U64),
            expr: BlockExpr::var("t")
                .cast(ScalarType::U64)
                .bin(
                    BlockBinaryOp::Mul,
                    BlockExpr::var("n_q_heads").cast(ScalarType::U64),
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
        // Stage Q into s_q and initialize s_acc = 0.0 (disjoint per lane!)
        BlockStmt::LaneFor {
            var: "d".to_owned(),
            ty: ScalarType::U32,
            start: tid.clone(),
            end: BlockExpr::var("head_dim"),
            step: ForStep::Add(BlockExpr::u32_lit(threads)),
            unroll: None,
            body: vec![
                LaneStmt::Store {
                    space: MemSpace::Shared,
                    buf: "s_q".to_owned(),
                    elem_ty: ScalarType::F32,
                    index: BlockExpr::var("d"),
                    value: BlockExpr::load_global(
                        "q",
                        ScalarType::Bf16,
                        BlockExpr::var("q_base").bin(
                            BlockBinaryOp::Add,
                            BlockExpr::var("d").cast(ScalarType::U64),
                        ),
                    )
                    .codec(CodecConvertOp::Bf16ToF32),
                    scope: AccessScope::DisjointPerLane,
                    align: AlignProof::Unaligned,
                },
                LaneStmt::Store {
                    space: MemSpace::Shared,
                    buf: "s_acc".to_owned(),
                    elem_ty: ScalarType::F32,
                    index: BlockExpr::var("d"),
                    value: BlockExpr::f32_lit(0.0),
                    scope: AccessScope::DisjointPerLane,
                    align: AlignProof::Unaligned,
                },
            ],
        },
        BlockStmt::Sync(SyncOp::cta_shared()),
        // Initialize online softmax with learned per-head attention sink logit: m = sinks[qh], l = 1.0
        BlockStmt::Let {
            name: "m_run".to_owned(),
            ty: BlockType::scalar(ScalarType::F32),
            expr: BlockExpr::load_global(
                "sinks",
                ScalarType::F32,
                BlockExpr::var("qh").cast(ScalarType::U64),
            ),
        },
        BlockStmt::Let {
            name: "l_run".to_owned(),
            ty: BlockType::scalar(ScalarType::F32),
            expr: BlockExpr::f32_lit(1.0),
        },
        BlockStmt::UniformFor {
            var: "kv_pos".to_owned(),
            ty: ScalarType::U32,
            start: BlockExpr::var("start_pos"),
            end: BlockExpr::var("end_pos"),
            step: ForStep::Add(BlockExpr::u32_lit(1)),
            unroll: None,
            body: vec![
                BlockStmt::Let {
                    name: "slot".to_owned(),
                    ty: BlockType::scalar(ScalarType::U32),
                    expr: BlockExpr::select(
                        BlockExpr::var("is_ring").bin(BlockBinaryOp::Ne, BlockExpr::u32_lit(0)),
                        BlockExpr::var("kv_pos").bin(BlockBinaryOp::Rem, BlockExpr::var("kv_cap")),
                        BlockExpr::var("kv_pos"),
                    ),
                },
                BlockStmt::Let {
                    name: "kv_base".to_owned(),
                    ty: BlockType::scalar(ScalarType::U64),
                    expr: BlockExpr::var("slot")
                        .cast(ScalarType::U64)
                        .bin(
                            BlockBinaryOp::Mul,
                            BlockExpr::var("n_kv_heads").cast(ScalarType::U64),
                        )
                        .bin(
                            BlockBinaryOp::Add,
                            BlockExpr::var("kvh").cast(ScalarType::U64),
                        )
                        .bin(
                            BlockBinaryOp::Mul,
                            BlockExpr::var("head_dim").cast(ScalarType::U64),
                        ),
                },
                BlockStmt::Let {
                    name: "pdot".to_owned(),
                    ty: BlockType::scalar(ScalarType::F32),
                    expr: BlockExpr::f32_lit(0.0),
                },
                BlockStmt::LaneFor {
                    var: "d".to_owned(),
                    ty: ScalarType::U32,
                    start: tid.clone(),
                    end: BlockExpr::var("head_dim"),
                    step: ForStep::Add(BlockExpr::u32_lit(threads)),
                    unroll: None,
                    body: vec![LaneStmt::Assign {
                        name: "pdot".to_owned(),
                        expr: BlockExpr::fma(
                            load_shared_f32(
                                "s_q",
                                BlockExpr::var("d"),
                                AccessScope::DisjointPerLane,
                            ),
                            BlockExpr::load_global(
                                "k_cache",
                                ScalarType::Bf16,
                                BlockExpr::var("kv_base").bin(
                                    BlockBinaryOp::Add,
                                    BlockExpr::var("d").cast(ScalarType::U64),
                                ),
                            )
                            .codec(CodecConvertOp::Bf16ToF32),
                            BlockExpr::var("pdot"),
                        ),
                    }],
                },
                BlockStmt::BlockReduce {
                    dst: "dot".to_owned(),
                    op: BlockReduceOp::Sum,
                    value: BlockExpr::var("pdot"),
                    scratch: "s_red".to_owned(),
                    width: threads,
                    trailing_barrier: true,
                },
                BlockStmt::Let {
                    name: "raw_logit".to_owned(),
                    ty: BlockType::scalar(ScalarType::F32),
                    expr: BlockExpr::var("dot").bin(BlockBinaryOp::Mul, BlockExpr::var("scale")),
                },
                BlockStmt::Let {
                    name: "logit".to_owned(),
                    ty: BlockType::scalar(ScalarType::F32),
                    expr: BlockExpr::select(
                        BlockExpr::var("softcap").bin(BlockBinaryOp::Gt, BlockExpr::f32_lit(0.0)),
                        BlockExpr::var("softcap").bin(
                            BlockBinaryOp::Mul,
                            BlockExpr::var("raw_logit")
                                .bin(BlockBinaryOp::Div, BlockExpr::var("softcap"))
                                .unary(BlockUnaryOp::Tanh),
                        ),
                        BlockExpr::var("raw_logit"),
                    ),
                },
                BlockStmt::Let {
                    name: "m_new".to_owned(),
                    ty: BlockType::scalar(ScalarType::F32),
                    expr: BlockExpr::var("m_run").bin(BlockBinaryOp::Max, BlockExpr::var("logit")),
                },
                BlockStmt::Let {
                    name: "alpha".to_owned(),
                    ty: BlockType::scalar(ScalarType::F32),
                    expr: BlockExpr::var("m_run")
                        .bin(BlockBinaryOp::Sub, BlockExpr::var("m_new"))
                        .unary(BlockUnaryOp::Exp),
                },
                BlockStmt::Let {
                    name: "prob".to_owned(),
                    ty: BlockType::scalar(ScalarType::F32),
                    expr: BlockExpr::var("logit")
                        .bin(BlockBinaryOp::Sub, BlockExpr::var("m_new"))
                        .unary(BlockUnaryOp::Exp),
                },
                BlockStmt::Assign {
                    name: "l_run".to_owned(),
                    expr: BlockExpr::fma(
                        BlockExpr::var("l_run"),
                        BlockExpr::var("alpha"),
                        BlockExpr::var("prob"),
                    ),
                },
                BlockStmt::Assign {
                    name: "m_run".to_owned(),
                    expr: BlockExpr::var("m_new"),
                },
                BlockStmt::LaneFor {
                    var: "d".to_owned(),
                    ty: ScalarType::U32,
                    start: tid.clone(),
                    end: BlockExpr::var("head_dim"),
                    step: ForStep::Add(BlockExpr::u32_lit(threads)),
                    unroll: None,
                    body: vec![
                        LaneStmt::Let {
                            name: "vv".to_owned(),
                            ty: BlockType::scalar(ScalarType::F32),
                            expr: BlockExpr::load_global(
                                "v_cache",
                                ScalarType::Bf16,
                                BlockExpr::var("kv_base").bin(
                                    BlockBinaryOp::Add,
                                    BlockExpr::var("d").cast(ScalarType::U64),
                                ),
                            )
                            .codec(CodecConvertOp::Bf16ToF32),
                        },
                        LaneStmt::Store {
                            space: MemSpace::Shared,
                            buf: "s_acc".to_owned(),
                            elem_ty: ScalarType::F32,
                            index: BlockExpr::var("d"),
                            value: BlockExpr::fma(
                                BlockExpr::var("prob"),
                                BlockExpr::var("vv"),
                                load_shared_f32(
                                    "s_acc",
                                    BlockExpr::var("d"),
                                    AccessScope::DisjointPerLane,
                                )
                                .bin(BlockBinaryOp::Mul, BlockExpr::var("alpha")),
                            ),
                            scope: AccessScope::DisjointPerLane,
                            align: AlignProof::Unaligned,
                        },
                    ],
                },
            ],
        },
        BlockStmt::Let {
            name: "inv_l".to_owned(),
            ty: BlockType::scalar(ScalarType::F32),
            expr: BlockExpr::f32_lit(1.0).bin(BlockBinaryOp::Div, BlockExpr::var("l_run")),
        },
        BlockStmt::LaneFor {
            var: "d".to_owned(),
            ty: ScalarType::U32,
            start: tid,
            end: BlockExpr::var("head_dim"),
            step: ForStep::Add(BlockExpr::u32_lit(threads)),
            unroll: None,
            body: vec![LaneStmt::Store {
                space: MemSpace::Global,
                buf: "out".to_owned(),
                elem_ty: ScalarType::Bf16,
                index: BlockExpr::var("q_base").bin(
                    BlockBinaryOp::Add,
                    BlockExpr::var("d").cast(ScalarType::U64),
                ),
                value: load_shared_f32("s_acc", BlockExpr::var("d"), AccessScope::DisjointPerLane)
                    .bin(BlockBinaryOp::Mul, BlockExpr::var("inv_l"))
                    .codec(CodecConvertOp::F32ToBf16),
                scope: AccessScope::CrossWarp,
                align: AlignProof::Unaligned,
            }],
        },
    ];

    mk_kernel(
        name,
        abi,
        launch,
        vec![
            SharedAlloc::new("s_q", ScalarType::F32, 256, 0),
            SharedAlloc::new("s_acc", ScalarType::F32, 256, 256 * 4),
            SharedAlloc::new("s_red", ScalarType::F32, threads as usize, 512 * 4),
        ],
        body,
    )
}
