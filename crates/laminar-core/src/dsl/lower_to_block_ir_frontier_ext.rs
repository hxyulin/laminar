//! Extended Frontier Canonical `BlockIr` Builders (8 Generic Cross-Architecture Operators).
//!
//! Lowers 8 generic operators from `stdlib/core/*.lam` directly into Laminar's 4-pass-verified
//! [`BlockKernel`] IR (`CUDA`, `Metal`, `Vulkan GLSL 4.60`, and `Keel SSA IR`):
//!
//! 1. `laminar_mhc_sinkhorn_f32` — Dynamic per-token mHC Sinkhorn projection (`mixes -> pre, post, comb`)
//! 2. `laminar_mhc_pre_bf16` — Dynamic per-token mHC stream pre-contraction
//! 3. `laminar_mhc_post_bf16` — Dynamic per-token mHC stream post-update with column contraction
//! 4. `laminar_gated_stream_inject_bf16` — Multi-stream gated residual injection (Engram / general)
//! 5. `laminar_rope_interleaved_partial_bf16` — In-place interleaved partial RoPE (forward + inverse)
//! 6. `laminar_sparse_kv_attn_sink_bf16` — Sparse indirect shared-KV (`K == V`) attention with sink
//! 7. `laminar_indexer_score_bf16` — Sparse indexer ReLU-weighted dot-product scoring
//! 8. `laminar_gemm_fp8_b32_ue8m0_bf16` — Block-32x32 FP8 E4M3 + UE8M0 W8A16 GEMV/GEMM

use std::collections::BTreeSet;

use crate::dsl::{
    abi::KernelAbi,
    block_ir::{
        AlignProof, BlockBinaryOp, BlockBuiltin, BlockExpr, BlockKernel, BlockReduceOp, BlockStmt,
        BlockType, BlockUnaryOp, CodecConvertOp, ForStep, LaneStmt, LaunchGeometry, MemSpace,
        ScalarType, SharedAlloc, SyncOp, VecLoadStore,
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

// ============================================================================
// 1. laminar_mhc_sinkhorn_f32
// ============================================================================

/// Builds `BlockKernel` for `laminar_mhc_sinkhorn_f32`:
/// Given `mixes[N, (2+S)*S]`, `scale[3]`, `base[(2+S)*S]`, computes:
/// - `pre[t, j] = sigmoid(mixes[t, j] * scale[0] + base[j]) + eps`
/// - `post[t, j] = 2 * sigmoid(mixes[t, S + j] * scale[1] + base[S + j])`
/// - `comb[t, j, k]` via `sinkhorn_iters` Sinkhorn iterations (iter 0: row-softmax + eps then
///   col-norm `/(col_sum + eps)`; iters `1..sinkhorn_iters`: row-norm `/(row_sum + eps)` then
///   col-norm `/(col_sum + eps)`).
///
/// Launch: `grid = [n_tokens, 1, 1]`, `block = [64, 1, 1]`, `num_streams <= 8`.
#[expect(
    clippy::too_many_lines,
    reason = "Encodes per-token mHC pre/post sigmoid and doubly-stochastic Sinkhorn iterations in SMEM."
)]
pub(crate) fn build_mhc_sinkhorn_f32(
    name: &str,
    abi: KernelAbi,
    launch: LaunchGeometry,
) -> BlockKernel {
    let tid = BlockExpr::Builtin(BlockBuiltin::ThreadIdxX);
    let s = BlockExpr::var("num_streams");
    let ss = BlockExpr::var("ss");
    let two_s = BlockExpr::var("two_s");
    let mix_base = BlockExpr::var("mix_base");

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
            name: "ss".to_owned(),
            ty: BlockType::scalar(ScalarType::U32),
            expr: s.clone().bin(BlockBinaryOp::Mul, s.clone()),
        },
        BlockStmt::Let {
            name: "two_s".to_owned(),
            ty: BlockType::scalar(ScalarType::U32),
            expr: s.clone().bin(BlockBinaryOp::Shl, BlockExpr::u32_lit(1)),
        },
        BlockStmt::Let {
            name: "stride".to_owned(),
            ty: BlockType::scalar(ScalarType::U32),
            expr: two_s.clone().bin(BlockBinaryOp::Add, ss.clone()),
        },
        BlockStmt::Let {
            name: "mix_base".to_owned(),
            ty: BlockType::scalar(ScalarType::U64),
            expr: BlockExpr::var("tok").cast(ScalarType::U64).bin(
                BlockBinaryOp::Mul,
                BlockExpr::var("stride").cast(ScalarType::U64),
            ),
        },
        BlockStmt::Let {
            name: "sc0".to_owned(),
            ty: BlockType::scalar(ScalarType::F32),
            expr: BlockExpr::load_global("scale", ScalarType::F32, BlockExpr::u64_lit(0)),
        },
        BlockStmt::Let {
            name: "sc1".to_owned(),
            ty: BlockType::scalar(ScalarType::F32),
            expr: BlockExpr::load_global("scale", ScalarType::F32, BlockExpr::u64_lit(1)),
        },
        BlockStmt::Let {
            name: "sc2".to_owned(),
            ty: BlockType::scalar(ScalarType::F32),
            expr: BlockExpr::load_global("scale", ScalarType::F32, BlockExpr::u64_lit(2)),
        },
        // Compute pre[t, j] and post[t, j] for j = tid < num_streams.
        BlockStmt::LaneIf {
            cond: tid.clone().bin(BlockBinaryOp::Lt, s.clone()),
            then_body: vec![
                LaneStmt::Let {
                    name: "p_idx".to_owned(),
                    ty: BlockType::scalar(ScalarType::U64),
                    expr: BlockExpr::var("tok")
                        .cast(ScalarType::U64)
                        .bin(BlockBinaryOp::Mul, s.clone().cast(ScalarType::U64))
                        .bin(BlockBinaryOp::Add, tid.clone().cast(ScalarType::U64)),
                },
                LaneStmt::Let {
                    name: "pre_in".to_owned(),
                    ty: BlockType::scalar(ScalarType::F32),
                    expr: BlockExpr::fma(
                        BlockExpr::load_global(
                            "mixes",
                            ScalarType::F32,
                            mix_base
                                .clone()
                                .bin(BlockBinaryOp::Add, tid.clone().cast(ScalarType::U64)),
                        ),
                        BlockExpr::var("sc0"),
                        BlockExpr::load_global(
                            "base",
                            ScalarType::F32,
                            tid.clone().cast(ScalarType::U64),
                        ),
                    ),
                },
                LaneStmt::Store {
                    space: MemSpace::Global,
                    buf: "pre".to_owned(),
                    elem_ty: ScalarType::F32,
                    index: BlockExpr::var("p_idx"),
                    value: BlockExpr::var("pre_in")
                        .unary(BlockUnaryOp::Sigmoid)
                        .bin(BlockBinaryOp::Add, BlockExpr::var("eps")),
                    scope: AccessScope::CrossWarp,
                    align: AlignProof::Unaligned,
                },
                LaneStmt::Let {
                    name: "s_tid".to_owned(),
                    ty: BlockType::scalar(ScalarType::U64),
                    expr: s
                        .clone()
                        .bin(BlockBinaryOp::Add, tid.clone())
                        .cast(ScalarType::U64),
                },
                LaneStmt::Let {
                    name: "post_in".to_owned(),
                    ty: BlockType::scalar(ScalarType::F32),
                    expr: BlockExpr::fma(
                        BlockExpr::load_global(
                            "mixes",
                            ScalarType::F32,
                            mix_base
                                .clone()
                                .bin(BlockBinaryOp::Add, BlockExpr::var("s_tid")),
                        ),
                        BlockExpr::var("sc1"),
                        BlockExpr::load_global("base", ScalarType::F32, BlockExpr::var("s_tid")),
                    ),
                },
                LaneStmt::Store {
                    space: MemSpace::Global,
                    buf: "post".to_owned(),
                    elem_ty: ScalarType::F32,
                    index: BlockExpr::var("p_idx"),
                    value: BlockExpr::f32_lit(2.0).bin(
                        BlockBinaryOp::Mul,
                        BlockExpr::var("post_in").unary(BlockUnaryOp::Sigmoid),
                    ),
                    scope: AccessScope::CrossWarp,
                    align: AlignProof::Unaligned,
                },
            ],
            else_body: Vec::new(),
        },
        // Load raw SxS matrix into s_mat[0..S*S].
        BlockStmt::LaneIf {
            cond: tid.clone().bin(BlockBinaryOp::Lt, ss.clone()),
            then_body: vec![
                LaneStmt::Let {
                    name: "c_off".to_owned(),
                    ty: BlockType::scalar(ScalarType::U64),
                    expr: two_s
                        .bin(BlockBinaryOp::Add, tid.clone())
                        .cast(ScalarType::U64),
                },
                LaneStmt::Store {
                    space: MemSpace::Shared,
                    buf: "s_mat".to_owned(),
                    elem_ty: ScalarType::F32,
                    index: tid.clone(),
                    value: BlockExpr::fma(
                        BlockExpr::load_global(
                            "mixes",
                            ScalarType::F32,
                            mix_base.bin(BlockBinaryOp::Add, BlockExpr::var("c_off")),
                        ),
                        BlockExpr::var("sc2"),
                        BlockExpr::load_global("base", ScalarType::F32, BlockExpr::var("c_off")),
                    ),
                    scope: AccessScope::DisjointPerLane,
                    align: AlignProof::Unaligned,
                },
            ],
            else_body: Vec::new(),
        },
        BlockStmt::Sync(SyncOp::cta_shared()),
        // Sinkhorn iterations (if sinkhorn_iters > 0).
        BlockStmt::UniformIf {
            cond: BlockExpr::var("sinkhorn_iters").bin(BlockBinaryOp::Gt, BlockExpr::u32_lit(0)),
            then_body: vec![
                // Iter 0: row-softmax + eps (thread j = tid owns row j).
                BlockStmt::LaneIf {
                    cond: tid.clone().bin(BlockBinaryOp::Lt, s.clone()),
                    then_body: vec![
                        LaneStmt::Let {
                            name: "row_off".to_owned(),
                            ty: BlockType::scalar(ScalarType::U32),
                            expr: tid.clone().bin(BlockBinaryOp::Mul, s.clone()),
                        },
                        LaneStmt::Let {
                            name: "rmax".to_owned(),
                            ty: BlockType::scalar(ScalarType::F32),
                            expr: load_shared_f32(
                                "s_mat",
                                BlockExpr::var("row_off"),
                                AccessScope::DisjointPerLane,
                            ),
                        },
                        LaneStmt::For {
                            var: "k".to_owned(),
                            ty: ScalarType::U32,
                            start: BlockExpr::u32_lit(1),
                            end: s.clone(),
                            step: ForStep::Add(BlockExpr::u32_lit(1)),
                            unroll: None,
                            body: vec![LaneStmt::Assign {
                                name: "rmax".to_owned(),
                                expr: BlockExpr::var("rmax").bin(
                                    BlockBinaryOp::Max,
                                    load_shared_f32(
                                        "s_mat",
                                        BlockExpr::var("row_off")
                                            .bin(BlockBinaryOp::Add, BlockExpr::var("k")),
                                        AccessScope::DisjointPerLane,
                                    ),
                                ),
                            }],
                        },
                        LaneStmt::Let {
                            name: "rsum".to_owned(),
                            ty: BlockType::scalar(ScalarType::F32),
                            expr: BlockExpr::f32_lit(0.0),
                        },
                        LaneStmt::For {
                            var: "k".to_owned(),
                            ty: ScalarType::U32,
                            start: BlockExpr::u32_lit(0),
                            end: s.clone(),
                            step: ForStep::Add(BlockExpr::u32_lit(1)),
                            unroll: None,
                            body: vec![
                                LaneStmt::Let {
                                    name: "ev".to_owned(),
                                    ty: BlockType::scalar(ScalarType::F32),
                                    expr: load_shared_f32(
                                        "s_mat",
                                        BlockExpr::var("row_off")
                                            .bin(BlockBinaryOp::Add, BlockExpr::var("k")),
                                        AccessScope::DisjointPerLane,
                                    )
                                    .bin(BlockBinaryOp::Sub, BlockExpr::var("rmax"))
                                    .unary(BlockUnaryOp::Exp),
                                },
                                LaneStmt::Store {
                                    space: MemSpace::Shared,
                                    buf: "s_mat".to_owned(),
                                    elem_ty: ScalarType::F32,
                                    index: BlockExpr::var("row_off")
                                        .bin(BlockBinaryOp::Add, BlockExpr::var("k")),
                                    value: BlockExpr::var("ev"),
                                    scope: AccessScope::DisjointPerLane,
                                    align: AlignProof::Unaligned,
                                },
                                LaneStmt::Assign {
                                    name: "rsum".to_owned(),
                                    expr: BlockExpr::var("rsum")
                                        .bin(BlockBinaryOp::Add, BlockExpr::var("ev")),
                                },
                            ],
                        },
                        LaneStmt::Let {
                            name: "inv_r".to_owned(),
                            ty: BlockType::scalar(ScalarType::F32),
                            expr: BlockExpr::f32_lit(1.0)
                                .bin(BlockBinaryOp::Div, BlockExpr::var("rsum")),
                        },
                        LaneStmt::For {
                            var: "k".to_owned(),
                            ty: ScalarType::U32,
                            start: BlockExpr::u32_lit(0),
                            end: s.clone(),
                            step: ForStep::Add(BlockExpr::u32_lit(1)),
                            unroll: None,
                            body: vec![LaneStmt::Store {
                                space: MemSpace::Shared,
                                buf: "s_mat".to_owned(),
                                elem_ty: ScalarType::F32,
                                index: BlockExpr::var("row_off")
                                    .bin(BlockBinaryOp::Add, BlockExpr::var("k")),
                                value: BlockExpr::fma(
                                    load_shared_f32(
                                        "s_mat",
                                        BlockExpr::var("row_off")
                                            .bin(BlockBinaryOp::Add, BlockExpr::var("k")),
                                        AccessScope::DisjointPerLane,
                                    ),
                                    BlockExpr::var("inv_r"),
                                    BlockExpr::var("eps"),
                                ),
                                scope: AccessScope::DisjointPerLane,
                                align: AlignProof::Unaligned,
                            }],
                        },
                    ],
                    else_body: Vec::new(),
                },
                BlockStmt::Sync(SyncOp::cta_shared()),
                // Iter 0: col-normalize /(col_sum + eps) (thread k = tid owns col k).
                BlockStmt::LaneIf {
                    cond: tid.clone().bin(BlockBinaryOp::Lt, s.clone()),
                    then_body: vec![
                        LaneStmt::Let {
                            name: "csum".to_owned(),
                            ty: BlockType::scalar(ScalarType::F32),
                            expr: BlockExpr::f32_lit(0.0),
                        },
                        LaneStmt::For {
                            var: "j".to_owned(),
                            ty: ScalarType::U32,
                            start: BlockExpr::u32_lit(0),
                            end: s.clone(),
                            step: ForStep::Add(BlockExpr::u32_lit(1)),
                            unroll: None,
                            body: vec![LaneStmt::Assign {
                                name: "csum".to_owned(),
                                expr: BlockExpr::var("csum").bin(
                                    BlockBinaryOp::Add,
                                    load_shared_f32(
                                        "s_mat",
                                        BlockExpr::var("j")
                                            .bin(BlockBinaryOp::Mul, s.clone())
                                            .bin(BlockBinaryOp::Add, tid.clone()),
                                        AccessScope::DisjointPerLane,
                                    ),
                                ),
                            }],
                        },
                        LaneStmt::Let {
                            name: "inv_c".to_owned(),
                            ty: BlockType::scalar(ScalarType::F32),
                            expr: BlockExpr::f32_lit(1.0).bin(
                                BlockBinaryOp::Div,
                                BlockExpr::var("csum")
                                    .bin(BlockBinaryOp::Add, BlockExpr::var("eps")),
                            ),
                        },
                        LaneStmt::For {
                            var: "j".to_owned(),
                            ty: ScalarType::U32,
                            start: BlockExpr::u32_lit(0),
                            end: s.clone(),
                            step: ForStep::Add(BlockExpr::u32_lit(1)),
                            unroll: None,
                            body: vec![LaneStmt::Store {
                                space: MemSpace::Shared,
                                buf: "s_mat".to_owned(),
                                elem_ty: ScalarType::F32,
                                index: BlockExpr::var("j")
                                    .bin(BlockBinaryOp::Mul, s.clone())
                                    .bin(BlockBinaryOp::Add, tid.clone()),
                                value: load_shared_f32(
                                    "s_mat",
                                    BlockExpr::var("j")
                                        .bin(BlockBinaryOp::Mul, s.clone())
                                        .bin(BlockBinaryOp::Add, tid.clone()),
                                    AccessScope::DisjointPerLane,
                                )
                                .bin(BlockBinaryOp::Mul, BlockExpr::var("inv_c")),
                                scope: AccessScope::DisjointPerLane,
                                align: AlignProof::Unaligned,
                            }],
                        },
                    ],
                    else_body: Vec::new(),
                },
                BlockStmt::Sync(SyncOp::cta_shared()),
                // Iters 1..sinkhorn_iters: row-normalize then col-normalize.
                BlockStmt::UniformFor {
                    var: "it".to_owned(),
                    ty: ScalarType::U32,
                    start: BlockExpr::u32_lit(1),
                    end: BlockExpr::var("sinkhorn_iters"),
                    step: ForStep::Add(BlockExpr::u32_lit(1)),
                    unroll: None,
                    body: vec![
                        BlockStmt::LaneIf {
                            cond: tid.clone().bin(BlockBinaryOp::Lt, s.clone()),
                            then_body: vec![
                                LaneStmt::Let {
                                    name: "row_off".to_owned(),
                                    ty: BlockType::scalar(ScalarType::U32),
                                    expr: tid.clone().bin(BlockBinaryOp::Mul, s.clone()),
                                },
                                LaneStmt::Let {
                                    name: "rsum".to_owned(),
                                    ty: BlockType::scalar(ScalarType::F32),
                                    expr: BlockExpr::f32_lit(0.0),
                                },
                                LaneStmt::For {
                                    var: "k".to_owned(),
                                    ty: ScalarType::U32,
                                    start: BlockExpr::u32_lit(0),
                                    end: s.clone(),
                                    step: ForStep::Add(BlockExpr::u32_lit(1)),
                                    unroll: None,
                                    body: vec![LaneStmt::Assign {
                                        name: "rsum".to_owned(),
                                        expr: BlockExpr::var("rsum").bin(
                                            BlockBinaryOp::Add,
                                            load_shared_f32(
                                                "s_mat",
                                                BlockExpr::var("row_off")
                                                    .bin(BlockBinaryOp::Add, BlockExpr::var("k")),
                                                AccessScope::DisjointPerLane,
                                            ),
                                        ),
                                    }],
                                },
                                LaneStmt::Let {
                                    name: "inv_r".to_owned(),
                                    ty: BlockType::scalar(ScalarType::F32),
                                    expr: BlockExpr::f32_lit(1.0).bin(
                                        BlockBinaryOp::Div,
                                        BlockExpr::var("rsum")
                                            .bin(BlockBinaryOp::Add, BlockExpr::var("eps")),
                                    ),
                                },
                                LaneStmt::For {
                                    var: "k".to_owned(),
                                    ty: ScalarType::U32,
                                    start: BlockExpr::u32_lit(0),
                                    end: s.clone(),
                                    step: ForStep::Add(BlockExpr::u32_lit(1)),
                                    unroll: None,
                                    body: vec![LaneStmt::Store {
                                        space: MemSpace::Shared,
                                        buf: "s_mat".to_owned(),
                                        elem_ty: ScalarType::F32,
                                        index: BlockExpr::var("row_off")
                                            .bin(BlockBinaryOp::Add, BlockExpr::var("k")),
                                        value: load_shared_f32(
                                            "s_mat",
                                            BlockExpr::var("row_off")
                                                .bin(BlockBinaryOp::Add, BlockExpr::var("k")),
                                            AccessScope::DisjointPerLane,
                                        )
                                        .bin(BlockBinaryOp::Mul, BlockExpr::var("inv_r")),
                                        scope: AccessScope::DisjointPerLane,
                                        align: AlignProof::Unaligned,
                                    }],
                                },
                            ],
                            else_body: Vec::new(),
                        },
                        BlockStmt::Sync(SyncOp::cta_shared()),
                        BlockStmt::LaneIf {
                            cond: tid.clone().bin(BlockBinaryOp::Lt, s.clone()),
                            then_body: vec![
                                LaneStmt::Let {
                                    name: "csum".to_owned(),
                                    ty: BlockType::scalar(ScalarType::F32),
                                    expr: BlockExpr::f32_lit(0.0),
                                },
                                LaneStmt::For {
                                    var: "j".to_owned(),
                                    ty: ScalarType::U32,
                                    start: BlockExpr::u32_lit(0),
                                    end: s.clone(),
                                    step: ForStep::Add(BlockExpr::u32_lit(1)),
                                    unroll: None,
                                    body: vec![LaneStmt::Assign {
                                        name: "csum".to_owned(),
                                        expr: BlockExpr::var("csum").bin(
                                            BlockBinaryOp::Add,
                                            load_shared_f32(
                                                "s_mat",
                                                BlockExpr::var("j")
                                                    .bin(BlockBinaryOp::Mul, s.clone())
                                                    .bin(BlockBinaryOp::Add, tid.clone()),
                                                AccessScope::DisjointPerLane,
                                            ),
                                        ),
                                    }],
                                },
                                LaneStmt::Let {
                                    name: "inv_c".to_owned(),
                                    ty: BlockType::scalar(ScalarType::F32),
                                    expr: BlockExpr::f32_lit(1.0).bin(
                                        BlockBinaryOp::Div,
                                        BlockExpr::var("csum")
                                            .bin(BlockBinaryOp::Add, BlockExpr::var("eps")),
                                    ),
                                },
                                LaneStmt::For {
                                    var: "j".to_owned(),
                                    ty: ScalarType::U32,
                                    start: BlockExpr::u32_lit(0),
                                    end: s.clone(),
                                    step: ForStep::Add(BlockExpr::u32_lit(1)),
                                    unroll: None,
                                    body: vec![LaneStmt::Store {
                                        space: MemSpace::Shared,
                                        buf: "s_mat".to_owned(),
                                        elem_ty: ScalarType::F32,
                                        index: BlockExpr::var("j")
                                            .bin(BlockBinaryOp::Mul, s.clone())
                                            .bin(BlockBinaryOp::Add, tid.clone()),
                                        value: load_shared_f32(
                                            "s_mat",
                                            BlockExpr::var("j")
                                                .bin(BlockBinaryOp::Mul, s.clone())
                                                .bin(BlockBinaryOp::Add, tid.clone()),
                                            AccessScope::DisjointPerLane,
                                        )
                                        .bin(BlockBinaryOp::Mul, BlockExpr::var("inv_c")),
                                        scope: AccessScope::DisjointPerLane,
                                        align: AlignProof::Unaligned,
                                    }],
                                },
                            ],
                            else_body: Vec::new(),
                        },
                        BlockStmt::Sync(SyncOp::cta_shared()),
                    ],
                },
            ],
            else_body: Vec::new(),
        },
        // Store final comb[t, j, k].
        BlockStmt::LaneIf {
            cond: tid.clone().bin(BlockBinaryOp::Lt, ss.clone()),
            then_body: vec![LaneStmt::Store {
                space: MemSpace::Global,
                buf: "comb".to_owned(),
                elem_ty: ScalarType::F32,
                index: BlockExpr::var("tok")
                    .cast(ScalarType::U64)
                    .bin(BlockBinaryOp::Mul, ss.cast(ScalarType::U64))
                    .bin(BlockBinaryOp::Add, tid.clone().cast(ScalarType::U64)),
                value: load_shared_f32("s_mat", tid, AccessScope::DisjointPerLane),
                scope: AccessScope::CrossWarp,
                align: AlignProof::Unaligned,
            }],
            else_body: Vec::new(),
        },
    ];

    mk_kernel(
        name,
        abi,
        launch,
        vec![SharedAlloc::new("s_mat", ScalarType::F32, 64, 0)],
        body,
    )
}

// ============================================================================
// 2. laminar_mhc_pre_bf16
// ============================================================================

/// Builds `BlockKernel` for `laminar_mhc_pre_bf16`:
/// `y[t, d] = bf16(sum_{j=0..S-1} pre[t, j] * float(x[t, j, d]))`.
/// Launch: `grid = [ceil(dim / 256), n_tokens, 1]`, `block = [256, 1, 1]`.
#[expect(
    clippy::too_many_lines,
    reason = "Encodes 2D (dim_tile, token) mHC stream pre-contraction in BlockIr."
)]
pub(crate) fn build_mhc_pre_bf16(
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
            expr: BlockExpr::Builtin(BlockBuiltin::BlockIdxY),
        },
        BlockStmt::UniformEarlyReturn {
            cond: BlockExpr::var("tok").bin(BlockBinaryOp::Ge, BlockExpr::var("n_tokens")),
        },
        BlockStmt::Let {
            name: "d".to_owned(),
            ty: BlockType::scalar(ScalarType::U32),
            expr: BlockExpr::Builtin(BlockBuiltin::BlockIdxX)
                .bin(BlockBinaryOp::Mul, BlockExpr::u32_lit(threads))
                .bin(BlockBinaryOp::Add, tid),
        },
        BlockStmt::Let {
            name: "pre_base".to_owned(),
            ty: BlockType::scalar(ScalarType::U64),
            expr: BlockExpr::var("tok").cast(ScalarType::U64).bin(
                BlockBinaryOp::Mul,
                BlockExpr::var("num_streams").cast(ScalarType::U64),
            ),
        },
        BlockStmt::Let {
            name: "x_tok_base".to_owned(),
            ty: BlockType::scalar(ScalarType::U64),
            expr: BlockExpr::var("pre_base").bin(
                BlockBinaryOp::Mul,
                BlockExpr::var("dim").cast(ScalarType::U64),
            ),
        },
        BlockStmt::LaneIf {
            cond: BlockExpr::var("d").bin(BlockBinaryOp::Lt, BlockExpr::var("dim")),
            then_body: vec![
                LaneStmt::Let {
                    name: "acc".to_owned(),
                    ty: BlockType::scalar(ScalarType::F32),
                    expr: BlockExpr::f32_lit(0.0),
                },
                LaneStmt::For {
                    var: "j".to_owned(),
                    ty: ScalarType::U32,
                    start: BlockExpr::u32_lit(0),
                    end: BlockExpr::var("num_streams"),
                    step: ForStep::Add(BlockExpr::u32_lit(1)),
                    unroll: None,
                    body: vec![
                        LaneStmt::Let {
                            name: "w".to_owned(),
                            ty: BlockType::scalar(ScalarType::F32),
                            expr: BlockExpr::load_global(
                                "pre",
                                ScalarType::F32,
                                BlockExpr::var("pre_base").bin(
                                    BlockBinaryOp::Add,
                                    BlockExpr::var("j").cast(ScalarType::U64),
                                ),
                            ),
                        },
                        LaneStmt::Let {
                            name: "xv".to_owned(),
                            ty: BlockType::scalar(ScalarType::F32),
                            expr: BlockExpr::load_global(
                                "x",
                                ScalarType::Bf16,
                                BlockExpr::var("x_tok_base")
                                    .bin(
                                        BlockBinaryOp::Add,
                                        BlockExpr::var("j").cast(ScalarType::U64).bin(
                                            BlockBinaryOp::Mul,
                                            BlockExpr::var("dim").cast(ScalarType::U64),
                                        ),
                                    )
                                    .bin(
                                        BlockBinaryOp::Add,
                                        BlockExpr::var("d").cast(ScalarType::U64),
                                    ),
                            )
                            .codec(CodecConvertOp::Bf16ToF32),
                        },
                        LaneStmt::Assign {
                            name: "acc".to_owned(),
                            expr: BlockExpr::fma(
                                BlockExpr::var("w"),
                                BlockExpr::var("xv"),
                                BlockExpr::var("acc"),
                            ),
                        },
                    ],
                },
                LaneStmt::Store {
                    space: MemSpace::Global,
                    buf: "y".to_owned(),
                    elem_ty: ScalarType::Bf16,
                    index: BlockExpr::var("tok")
                        .cast(ScalarType::U64)
                        .bin(
                            BlockBinaryOp::Mul,
                            BlockExpr::var("dim").cast(ScalarType::U64),
                        )
                        .bin(
                            BlockBinaryOp::Add,
                            BlockExpr::var("d").cast(ScalarType::U64),
                        ),
                    value: BlockExpr::var("acc").codec(CodecConvertOp::F32ToBf16),
                    scope: AccessScope::CrossWarp,
                    align: AlignProof::Unaligned,
                },
            ],
            else_body: Vec::new(),
        },
    ];

    mk_kernel(name, abi, launch, Vec::new(), body)
}

// ============================================================================
// 3. laminar_mhc_post_bf16
// ============================================================================

/// Builds `BlockKernel` for `laminar_mhc_post_bf16`:
/// `out[t, k, d] = bf16(post[t, k] * float(branch[t, d]) + sum_{j=0..S-1} comb[t, j, k] * float(residual[t, j, d]))`.
/// Launch: `grid = [ceil(dim / 256), num_streams, n_tokens]`, `block = [256, 1, 1]`.
#[expect(
    clippy::too_many_lines,
    reason = "Encodes 3D (dim_tile, stream_k, token) column-contracted mHC post update."
)]
pub(crate) fn build_mhc_post_bf16(
    name: &str,
    abi: KernelAbi,
    launch: LaunchGeometry,
) -> BlockKernel {
    let threads = launch.block_dim[0];
    let tid = BlockExpr::Builtin(BlockBuiltin::ThreadIdxX);

    let body = vec![
        BlockStmt::Let {
            name: "k".to_owned(),
            ty: BlockType::scalar(ScalarType::U32),
            expr: BlockExpr::Builtin(BlockBuiltin::BlockIdxY),
        },
        BlockStmt::Let {
            name: "tok".to_owned(),
            ty: BlockType::scalar(ScalarType::U32),
            expr: BlockExpr::Builtin(BlockBuiltin::BlockIdxZ),
        },
        BlockStmt::UniformEarlyReturn {
            cond: BlockExpr::var("k")
                .bin(BlockBinaryOp::Ge, BlockExpr::var("num_streams"))
                .bin(
                    BlockBinaryOp::Or,
                    BlockExpr::var("tok").bin(BlockBinaryOp::Ge, BlockExpr::var("n_tokens")),
                ),
        },
        BlockStmt::Let {
            name: "d".to_owned(),
            ty: BlockType::scalar(ScalarType::U32),
            expr: BlockExpr::Builtin(BlockBuiltin::BlockIdxX)
                .bin(BlockBinaryOp::Mul, BlockExpr::u32_lit(threads))
                .bin(BlockBinaryOp::Add, tid),
        },
        BlockStmt::Let {
            name: "s64".to_owned(),
            ty: BlockType::scalar(ScalarType::U64),
            expr: BlockExpr::var("num_streams").cast(ScalarType::U64),
        },
        BlockStmt::Let {
            name: "dim64".to_owned(),
            ty: BlockType::scalar(ScalarType::U64),
            expr: BlockExpr::var("dim").cast(ScalarType::U64),
        },
        BlockStmt::Let {
            name: "tok_s".to_owned(),
            ty: BlockType::scalar(ScalarType::U64),
            expr: BlockExpr::var("tok")
                .cast(ScalarType::U64)
                .bin(BlockBinaryOp::Mul, BlockExpr::var("s64")),
        },
        BlockStmt::Let {
            name: "post_k".to_owned(),
            ty: BlockType::scalar(ScalarType::F32),
            expr: BlockExpr::load_global(
                "post",
                ScalarType::F32,
                BlockExpr::var("tok_s").bin(
                    BlockBinaryOp::Add,
                    BlockExpr::var("k").cast(ScalarType::U64),
                ),
            ),
        },
        BlockStmt::Let {
            name: "comb_base".to_owned(),
            ty: BlockType::scalar(ScalarType::U64),
            expr: BlockExpr::var("tok_s")
                .bin(BlockBinaryOp::Mul, BlockExpr::var("s64"))
                .bin(
                    BlockBinaryOp::Add,
                    BlockExpr::var("k").cast(ScalarType::U64),
                ),
        },
        BlockStmt::Let {
            name: "res_tok_base".to_owned(),
            ty: BlockType::scalar(ScalarType::U64),
            expr: BlockExpr::var("tok_s").bin(BlockBinaryOp::Mul, BlockExpr::var("dim64")),
        },
        BlockStmt::Let {
            name: "branch_base".to_owned(),
            ty: BlockType::scalar(ScalarType::U64),
            expr: BlockExpr::var("tok")
                .cast(ScalarType::U64)
                .bin(BlockBinaryOp::Mul, BlockExpr::var("dim64")),
        },
        BlockStmt::Let {
            name: "out_base".to_owned(),
            ty: BlockType::scalar(ScalarType::U64),
            expr: BlockExpr::var("res_tok_base").bin(
                BlockBinaryOp::Add,
                BlockExpr::var("k")
                    .cast(ScalarType::U64)
                    .bin(BlockBinaryOp::Mul, BlockExpr::var("dim64")),
            ),
        },
        BlockStmt::LaneIf {
            cond: BlockExpr::var("d").bin(BlockBinaryOp::Lt, BlockExpr::var("dim")),
            then_body: vec![
                LaneStmt::Let {
                    name: "acc".to_owned(),
                    ty: BlockType::scalar(ScalarType::F32),
                    expr: BlockExpr::var("post_k").bin(
                        BlockBinaryOp::Mul,
                        BlockExpr::load_global(
                            "branch",
                            ScalarType::Bf16,
                            BlockExpr::var("branch_base").bin(
                                BlockBinaryOp::Add,
                                BlockExpr::var("d").cast(ScalarType::U64),
                            ),
                        )
                        .codec(CodecConvertOp::Bf16ToF32),
                    ),
                },
                LaneStmt::For {
                    var: "j".to_owned(),
                    ty: ScalarType::U32,
                    start: BlockExpr::u32_lit(0),
                    end: BlockExpr::var("num_streams"),
                    step: ForStep::Add(BlockExpr::u32_lit(1)),
                    unroll: None,
                    body: vec![
                        LaneStmt::Let {
                            name: "c_jk".to_owned(),
                            ty: BlockType::scalar(ScalarType::F32),
                            expr: BlockExpr::load_global(
                                "comb",
                                ScalarType::F32,
                                BlockExpr::var("comb_base").bin(
                                    BlockBinaryOp::Add,
                                    BlockExpr::var("j")
                                        .cast(ScalarType::U64)
                                        .bin(BlockBinaryOp::Mul, BlockExpr::var("s64")),
                                ),
                            ),
                        },
                        LaneStmt::Let {
                            name: "rv".to_owned(),
                            ty: BlockType::scalar(ScalarType::F32),
                            expr: BlockExpr::load_global(
                                "residual",
                                ScalarType::Bf16,
                                BlockExpr::var("res_tok_base")
                                    .bin(
                                        BlockBinaryOp::Add,
                                        BlockExpr::var("j")
                                            .cast(ScalarType::U64)
                                            .bin(BlockBinaryOp::Mul, BlockExpr::var("dim64")),
                                    )
                                    .bin(
                                        BlockBinaryOp::Add,
                                        BlockExpr::var("d").cast(ScalarType::U64),
                                    ),
                            )
                            .codec(CodecConvertOp::Bf16ToF32),
                        },
                        LaneStmt::Assign {
                            name: "acc".to_owned(),
                            expr: BlockExpr::fma(
                                BlockExpr::var("c_jk"),
                                BlockExpr::var("rv"),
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
                        BlockExpr::var("d").cast(ScalarType::U64),
                    ),
                    value: BlockExpr::var("acc").codec(CodecConvertOp::F32ToBf16),
                    scope: AccessScope::CrossWarp,
                    align: AlignProof::Unaligned,
                },
            ],
            else_body: Vec::new(),
        },
    ];

    mk_kernel(name, abi, launch, Vec::new(), body)
}

// ============================================================================
// 4. laminar_gated_stream_inject_bf16
// ============================================================================

/// Builds `BlockKernel` for `laminar_gated_stream_inject_bf16`:
/// Per `(t, s)`:
/// - `rstd = rsqrt(mean(h^2) + eps) * rsqrt(mean(key^2) + eps)`
/// - `dot = sum_d(h[t,s,d] * qk_weight[s,d] * key[t,s,d]) * rstd * rsqrt(D)`
/// - `gate = sigmoid(copysign(sqrt(max(|dot|, clamp_min)), dot))`
/// - `out[t, s, d] = bf16(h[t, s, d] + gate * value[t, d])`.
///
/// Launch: `grid = [n_tokens, num_streams, 1]`, `block = [256, 1, 1]`.
#[expect(
    clippy::too_many_lines,
    reason = "Encodes 3-reduction RMS-normalized QK-gated stream injection in BlockIr."
)]
pub(crate) fn build_gated_stream_inject_bf16(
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
            name: "s".to_owned(),
            ty: BlockType::scalar(ScalarType::U32),
            expr: BlockExpr::Builtin(BlockBuiltin::BlockIdxY),
        },
        BlockStmt::UniformEarlyReturn {
            cond: BlockExpr::var("tok")
                .bin(BlockBinaryOp::Ge, BlockExpr::var("n_tokens"))
                .bin(
                    BlockBinaryOp::Or,
                    BlockExpr::var("s").bin(BlockBinaryOp::Ge, BlockExpr::var("num_streams")),
                ),
        },
        BlockStmt::Let {
            name: "dim64".to_owned(),
            ty: BlockType::scalar(ScalarType::U64),
            expr: BlockExpr::var("dim").cast(ScalarType::U64),
        },
        BlockStmt::Let {
            name: "hs_base".to_owned(),
            ty: BlockType::scalar(ScalarType::U64),
            expr: BlockExpr::var("tok")
                .cast(ScalarType::U64)
                .bin(
                    BlockBinaryOp::Mul,
                    BlockExpr::var("num_streams").cast(ScalarType::U64),
                )
                .bin(
                    BlockBinaryOp::Add,
                    BlockExpr::var("s").cast(ScalarType::U64),
                )
                .bin(BlockBinaryOp::Mul, BlockExpr::var("dim64")),
        },
        BlockStmt::Let {
            name: "val_base".to_owned(),
            ty: BlockType::scalar(ScalarType::U64),
            expr: BlockExpr::var("tok")
                .cast(ScalarType::U64)
                .bin(BlockBinaryOp::Mul, BlockExpr::var("dim64")),
        },
        BlockStmt::Let {
            name: "w_base".to_owned(),
            ty: BlockType::scalar(ScalarType::U64),
            expr: BlockExpr::var("s")
                .cast(ScalarType::U64)
                .bin(BlockBinaryOp::Mul, BlockExpr::var("dim64")),
        },
        BlockStmt::Let {
            name: "sum_h2".to_owned(),
            ty: BlockType::scalar(ScalarType::F32),
            expr: BlockExpr::f32_lit(0.0),
        },
        BlockStmt::Let {
            name: "sum_k2".to_owned(),
            ty: BlockType::scalar(ScalarType::F32),
            expr: BlockExpr::f32_lit(0.0),
        },
        BlockStmt::Let {
            name: "sum_dot".to_owned(),
            ty: BlockType::scalar(ScalarType::F32),
            expr: BlockExpr::f32_lit(0.0),
        },
        BlockStmt::LaneFor {
            var: "d".to_owned(),
            ty: ScalarType::U32,
            start: tid.clone(),
            end: BlockExpr::var("dim"),
            step: ForStep::Add(BlockExpr::u32_lit(threads)),
            unroll: None,
            body: vec![
                LaneStmt::Let {
                    name: "hv".to_owned(),
                    ty: BlockType::scalar(ScalarType::F32),
                    expr: BlockExpr::load_global(
                        "h",
                        ScalarType::Bf16,
                        BlockExpr::var("hs_base").bin(
                            BlockBinaryOp::Add,
                            BlockExpr::var("d").cast(ScalarType::U64),
                        ),
                    )
                    .codec(CodecConvertOp::Bf16ToF32),
                },
                LaneStmt::Let {
                    name: "kv".to_owned(),
                    ty: BlockType::scalar(ScalarType::F32),
                    expr: BlockExpr::load_global(
                        "key",
                        ScalarType::Bf16,
                        BlockExpr::var("hs_base").bin(
                            BlockBinaryOp::Add,
                            BlockExpr::var("d").cast(ScalarType::U64),
                        ),
                    )
                    .codec(CodecConvertOp::Bf16ToF32),
                },
                LaneStmt::Let {
                    name: "wv".to_owned(),
                    ty: BlockType::scalar(ScalarType::F32),
                    expr: BlockExpr::load_global(
                        "qk_weight",
                        ScalarType::Bf16,
                        BlockExpr::var("w_base").bin(
                            BlockBinaryOp::Add,
                            BlockExpr::var("d").cast(ScalarType::U64),
                        ),
                    )
                    .codec(CodecConvertOp::Bf16ToF32),
                },
                LaneStmt::Assign {
                    name: "sum_h2".to_owned(),
                    expr: BlockExpr::fma(
                        BlockExpr::var("hv"),
                        BlockExpr::var("hv"),
                        BlockExpr::var("sum_h2"),
                    ),
                },
                LaneStmt::Assign {
                    name: "sum_k2".to_owned(),
                    expr: BlockExpr::fma(
                        BlockExpr::var("kv"),
                        BlockExpr::var("kv"),
                        BlockExpr::var("sum_k2"),
                    ),
                },
                LaneStmt::Assign {
                    name: "sum_dot".to_owned(),
                    expr: BlockExpr::fma(
                        BlockExpr::var("hv").bin(BlockBinaryOp::Mul, BlockExpr::var("wv")),
                        BlockExpr::var("kv"),
                        BlockExpr::var("sum_dot"),
                    ),
                },
            ],
        },
        BlockStmt::BlockReduce {
            dst: "tot_h2".to_owned(),
            op: BlockReduceOp::Sum,
            value: BlockExpr::var("sum_h2"),
            scratch: "s_red".to_owned(),
            width: threads,
            trailing_barrier: true,
        },
        BlockStmt::BlockReduce {
            dst: "tot_k2".to_owned(),
            op: BlockReduceOp::Sum,
            value: BlockExpr::var("sum_k2"),
            scratch: "s_red".to_owned(),
            width: threads,
            trailing_barrier: true,
        },
        BlockStmt::BlockReduce {
            dst: "tot_dot".to_owned(),
            op: BlockReduceOp::Sum,
            value: BlockExpr::var("sum_dot"),
            scratch: "s_red".to_owned(),
            width: threads,
            trailing_barrier: true,
        },
        BlockStmt::Let {
            name: "dim_f".to_owned(),
            ty: BlockType::scalar(ScalarType::F32),
            expr: BlockExpr::var("dim").cast(ScalarType::F32),
        },
        BlockStmt::Let {
            name: "inv_d".to_owned(),
            ty: BlockType::scalar(ScalarType::F32),
            expr: BlockExpr::f32_lit(1.0).bin(BlockBinaryOp::Div, BlockExpr::var("dim_f")),
        },
        BlockStmt::Let {
            name: "rstd_h".to_owned(),
            ty: BlockType::scalar(ScalarType::F32),
            expr: BlockExpr::fma(
                BlockExpr::var("tot_h2"),
                BlockExpr::var("inv_d"),
                BlockExpr::var("eps"),
            )
            .unary(BlockUnaryOp::Rsqrt),
        },
        BlockStmt::Let {
            name: "rstd_k".to_owned(),
            ty: BlockType::scalar(ScalarType::F32),
            expr: BlockExpr::fma(
                BlockExpr::var("tot_k2"),
                BlockExpr::var("inv_d"),
                BlockExpr::var("eps"),
            )
            .unary(BlockUnaryOp::Rsqrt),
        },
        BlockStmt::Let {
            name: "dot".to_owned(),
            ty: BlockType::scalar(ScalarType::F32),
            expr: BlockExpr::var("tot_dot")
                .bin(
                    BlockBinaryOp::Mul,
                    BlockExpr::var("rstd_h").bin(BlockBinaryOp::Mul, BlockExpr::var("rstd_k")),
                )
                .bin(
                    BlockBinaryOp::Mul,
                    BlockExpr::var("dim_f").unary(BlockUnaryOp::Rsqrt),
                ),
        },
        BlockStmt::Let {
            name: "mag".to_owned(),
            ty: BlockType::scalar(ScalarType::F32),
            expr: BlockExpr::var("dot")
                .unary(BlockUnaryOp::Abs)
                .bin(BlockBinaryOp::Max, BlockExpr::var("clamp_min"))
                .unary(BlockUnaryOp::Sqrt),
        },
        BlockStmt::Let {
            name: "gate".to_owned(),
            ty: BlockType::scalar(ScalarType::F32),
            expr: BlockExpr::select(
                BlockExpr::var("dot").bin(BlockBinaryOp::Lt, BlockExpr::f32_lit(0.0)),
                BlockExpr::var("mag").unary(BlockUnaryOp::Neg),
                BlockExpr::var("mag"),
            )
            .unary(BlockUnaryOp::Sigmoid),
        },
        BlockStmt::LaneFor {
            var: "d".to_owned(),
            ty: ScalarType::U32,
            start: tid,
            end: BlockExpr::var("dim"),
            step: ForStep::Add(BlockExpr::u32_lit(threads)),
            unroll: None,
            body: vec![
                LaneStmt::Let {
                    name: "hv".to_owned(),
                    ty: BlockType::scalar(ScalarType::F32),
                    expr: BlockExpr::load_global(
                        "h",
                        ScalarType::Bf16,
                        BlockExpr::var("hs_base").bin(
                            BlockBinaryOp::Add,
                            BlockExpr::var("d").cast(ScalarType::U64),
                        ),
                    )
                    .codec(CodecConvertOp::Bf16ToF32),
                },
                LaneStmt::Let {
                    name: "vv".to_owned(),
                    ty: BlockType::scalar(ScalarType::F32),
                    expr: BlockExpr::load_global(
                        "value",
                        ScalarType::Bf16,
                        BlockExpr::var("val_base").bin(
                            BlockBinaryOp::Add,
                            BlockExpr::var("d").cast(ScalarType::U64),
                        ),
                    )
                    .codec(CodecConvertOp::Bf16ToF32),
                },
                LaneStmt::Store {
                    space: MemSpace::Global,
                    buf: "out".to_owned(),
                    elem_ty: ScalarType::Bf16,
                    index: BlockExpr::var("hs_base").bin(
                        BlockBinaryOp::Add,
                        BlockExpr::var("d").cast(ScalarType::U64),
                    ),
                    value: BlockExpr::fma(
                        BlockExpr::var("gate"),
                        BlockExpr::var("vv"),
                        BlockExpr::var("hv"),
                    )
                    .codec(CodecConvertOp::F32ToBf16),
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
// 5. laminar_rope_interleaved_partial_bf16
// ============================================================================

/// Builds `BlockKernel` for `laminar_rope_interleaved_partial_bf16`:
/// In-place interleaved adjacent-pair rotation `(x_{2i}, x_{2i+1})` on channels
/// `[rope_offset .. rope_offset + rope_dim]` of `x[n_tokens, n_heads, head_dim]`:
/// - `inverse == 0`: `(a*c - b*s, a*s + b*c)`
/// - `inverse != 0`: `(a*c + b*s, -a*s + b*c)`.
///
/// Launch: `grid = [n_heads, n_tokens, 1]`, `block = [64, 1, 1]`.
#[expect(
    clippy::too_many_lines,
    reason = "Encodes in-place interleaved adjacent-pair forward/inverse partial RoPE in BlockIr."
)]
pub(crate) fn build_rope_interleaved_partial_bf16(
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
        BlockStmt::Let {
            name: "t".to_owned(),
            ty: BlockType::scalar(ScalarType::U32),
            expr: BlockExpr::Builtin(BlockBuiltin::BlockIdxY),
        },
        BlockStmt::UniformEarlyReturn {
            cond: BlockExpr::var("h")
                .bin(BlockBinaryOp::Ge, BlockExpr::var("n_heads"))
                .bin(
                    BlockBinaryOp::Or,
                    BlockExpr::var("t").bin(BlockBinaryOp::Ge, BlockExpr::var("n_tokens")),
                ),
        },
        BlockStmt::Let {
            name: "half_rope".to_owned(),
            ty: BlockType::scalar(ScalarType::U32),
            expr: BlockExpr::var("rope_dim").bin(BlockBinaryOp::Shr, BlockExpr::u32_lit(1)),
        },
        BlockStmt::Let {
            name: "pos".to_owned(),
            ty: BlockType::scalar(ScalarType::U32),
            expr: BlockExpr::load_global(
                "pos_ids",
                ScalarType::U32,
                BlockExpr::var("t").cast(ScalarType::U64),
            ),
        },
        BlockStmt::Let {
            name: "tbl_base".to_owned(),
            ty: BlockType::scalar(ScalarType::U64),
            expr: BlockExpr::var("pos").cast(ScalarType::U64).bin(
                BlockBinaryOp::Mul,
                BlockExpr::var("half_rope").cast(ScalarType::U64),
            ),
        },
        BlockStmt::Let {
            name: "x_base".to_owned(),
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
                )
                .bin(
                    BlockBinaryOp::Mul,
                    BlockExpr::var("head_dim").cast(ScalarType::U64),
                )
                .bin(
                    BlockBinaryOp::Add,
                    BlockExpr::var("rope_offset").cast(ScalarType::U64),
                ),
        },
        BlockStmt::LaneFor {
            var: "i".to_owned(),
            ty: ScalarType::U32,
            start: tid,
            end: BlockExpr::var("half_rope"),
            step: ForStep::Add(BlockExpr::u32_lit(threads)),
            unroll: None,
            body: vec![
                LaneStmt::Let {
                    name: "c".to_owned(),
                    ty: BlockType::scalar(ScalarType::F32),
                    expr: BlockExpr::load_global(
                        "cos_table",
                        ScalarType::F32,
                        BlockExpr::var("tbl_base").bin(
                            BlockBinaryOp::Add,
                            BlockExpr::var("i").cast(ScalarType::U64),
                        ),
                    ),
                },
                LaneStmt::Let {
                    name: "s_raw".to_owned(),
                    ty: BlockType::scalar(ScalarType::F32),
                    expr: BlockExpr::load_global(
                        "sin_table",
                        ScalarType::F32,
                        BlockExpr::var("tbl_base").bin(
                            BlockBinaryOp::Add,
                            BlockExpr::var("i").cast(ScalarType::U64),
                        ),
                    ),
                },
                LaneStmt::Let {
                    name: "s".to_owned(),
                    ty: BlockType::scalar(ScalarType::F32),
                    expr: BlockExpr::select(
                        BlockExpr::var("inverse").bin(BlockBinaryOp::Ne, BlockExpr::u32_lit(0)),
                        BlockExpr::var("s_raw").unary(BlockUnaryOp::Neg),
                        BlockExpr::var("s_raw"),
                    ),
                },
                LaneStmt::Let {
                    name: "off".to_owned(),
                    ty: BlockType::scalar(ScalarType::U64),
                    expr: BlockExpr::var("x_base").bin(
                        BlockBinaryOp::Add,
                        BlockExpr::var("i")
                            .bin(BlockBinaryOp::Shl, BlockExpr::u32_lit(1))
                            .cast(ScalarType::U64),
                    ),
                },
                LaneStmt::Let {
                    name: "a".to_owned(),
                    ty: BlockType::scalar(ScalarType::F32),
                    expr: BlockExpr::load_global("x", ScalarType::Bf16, BlockExpr::var("off"))
                        .codec(CodecConvertOp::Bf16ToF32),
                },
                LaneStmt::Let {
                    name: "b".to_owned(),
                    ty: BlockType::scalar(ScalarType::F32),
                    expr: BlockExpr::load_global(
                        "x",
                        ScalarType::Bf16,
                        BlockExpr::var("off").bin(BlockBinaryOp::Add, BlockExpr::u64_lit(1)),
                    )
                    .codec(CodecConvertOp::Bf16ToF32),
                },
                LaneStmt::Store {
                    space: MemSpace::Global,
                    buf: "x".to_owned(),
                    elem_ty: ScalarType::Bf16,
                    index: BlockExpr::var("off"),
                    value: BlockExpr::var("a")
                        .bin(BlockBinaryOp::Mul, BlockExpr::var("c"))
                        .bin(
                            BlockBinaryOp::Sub,
                            BlockExpr::var("b").bin(BlockBinaryOp::Mul, BlockExpr::var("s")),
                        )
                        .codec(CodecConvertOp::F32ToBf16),
                    scope: AccessScope::CrossWarp,
                    align: AlignProof::Unaligned,
                },
                LaneStmt::Store {
                    space: MemSpace::Global,
                    buf: "x".to_owned(),
                    elem_ty: ScalarType::Bf16,
                    index: BlockExpr::var("off").bin(BlockBinaryOp::Add, BlockExpr::u64_lit(1)),
                    value: BlockExpr::fma(
                        BlockExpr::var("a"),
                        BlockExpr::var("s"),
                        BlockExpr::var("b").bin(BlockBinaryOp::Mul, BlockExpr::var("c")),
                    )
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
// 6. laminar_sparse_kv_attn_sink_bf16
// ============================================================================

/// Builds `BlockKernel` for `laminar_sparse_kv_attn_sink_bf16`:
/// Shared `K == V == kv[kv_len, head_dim]`, `q[n_tokens, n_heads, head_dim]`,
/// `topk_idxs[n_tokens, max_k]` (`i32`, `-1` skipped), `attn_sink[n_heads]` (`f32`).
/// Online FP32 softmax with `max_score = -1e30`, then `sum_exp += exp(attn_sink[h] - max_score)`
/// (overflow-safe form; `out = 0` when zero valid indices). Supports `head_dim <= 1024` (incl. 512)
/// with 0 spills and 8704 B SMEM.
///
/// Launch: `grid = [n_heads, n_tokens, 1]`, `block = [128, 1, 1]`.
#[expect(
    clippy::too_many_lines,
    reason = "Encodes sparse indirect shared-KV online-softmax attention with per-head sink in BlockIr."
)]
pub(crate) fn build_sparse_kv_attn_sink_bf16(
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
        BlockStmt::Let {
            name: "t".to_owned(),
            ty: BlockType::scalar(ScalarType::U32),
            expr: BlockExpr::Builtin(BlockBuiltin::BlockIdxY),
        },
        BlockStmt::UniformEarlyReturn {
            cond: BlockExpr::var("h")
                .bin(BlockBinaryOp::Ge, BlockExpr::var("n_heads"))
                .bin(
                    BlockBinaryOp::Or,
                    BlockExpr::var("t").bin(BlockBinaryOp::Ge, BlockExpr::var("n_tokens")),
                ),
        },
        BlockStmt::Let {
            name: "q_base".to_owned(),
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
                )
                .bin(
                    BlockBinaryOp::Mul,
                    BlockExpr::var("head_dim").cast(ScalarType::U64),
                ),
        },
        BlockStmt::Let {
            name: "idx_row_base".to_owned(),
            ty: BlockType::scalar(ScalarType::U64),
            expr: BlockExpr::var("t").cast(ScalarType::U64).bin(
                BlockBinaryOp::Mul,
                BlockExpr::var("max_k").cast(ScalarType::U64),
            ),
        },
        // Stage Q into s_q and zero s_acc (disjoint per lane, supports head_dim <= 1024).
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
        BlockStmt::Let {
            name: "max_score".to_owned(),
            ty: BlockType::scalar(ScalarType::F32),
            expr: BlockExpr::f32_lit(-1e30),
        },
        BlockStmt::Let {
            name: "sum_exp".to_owned(),
            ty: BlockType::scalar(ScalarType::F32),
            expr: BlockExpr::f32_lit(0.0),
        },
        BlockStmt::Let {
            name: "valid_cnt".to_owned(),
            ty: BlockType::scalar(ScalarType::U32),
            expr: BlockExpr::u32_lit(0),
        },
        BlockStmt::UniformFor {
            var: "j".to_owned(),
            ty: ScalarType::U32,
            start: BlockExpr::u32_lit(0),
            end: BlockExpr::var("max_k"),
            step: ForStep::Add(BlockExpr::u32_lit(1)),
            unroll: None,
            body: vec![
                BlockStmt::Let {
                    name: "raw_idx".to_owned(),
                    ty: BlockType::scalar(ScalarType::I32),
                    expr: BlockExpr::load_global(
                        "topk_idxs",
                        ScalarType::I32,
                        BlockExpr::var("idx_row_base").bin(
                            BlockBinaryOp::Add,
                            BlockExpr::var("j").cast(ScalarType::U64),
                        ),
                    ),
                },
                BlockStmt::UniformIf {
                    cond: BlockExpr::var("raw_idx")
                        .bin(BlockBinaryOp::Ge, BlockExpr::i32_lit(0))
                        .bin(
                            BlockBinaryOp::And,
                            BlockExpr::var("raw_idx")
                                .cast(ScalarType::U32)
                                .bin(BlockBinaryOp::Lt, BlockExpr::var("kv_len")),
                        ),
                    then_body: vec![
                        BlockStmt::Assign {
                            name: "valid_cnt".to_owned(),
                            expr: BlockExpr::var("valid_cnt")
                                .bin(BlockBinaryOp::Add, BlockExpr::u32_lit(1)),
                        },
                        BlockStmt::Let {
                            name: "kv_base".to_owned(),
                            ty: BlockType::scalar(ScalarType::U64),
                            expr: BlockExpr::var("raw_idx")
                                .cast(ScalarType::U32)
                                .cast(ScalarType::U64)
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
                                        "kv",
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
                            name: "score".to_owned(),
                            ty: BlockType::scalar(ScalarType::F32),
                            expr: BlockExpr::var("dot")
                                .bin(BlockBinaryOp::Mul, BlockExpr::var("softmax_scale")),
                        },
                        BlockStmt::Let {
                            name: "new_max".to_owned(),
                            ty: BlockType::scalar(ScalarType::F32),
                            expr: BlockExpr::var("max_score")
                                .bin(BlockBinaryOp::Max, BlockExpr::var("score")),
                        },
                        BlockStmt::Let {
                            name: "alpha".to_owned(),
                            ty: BlockType::scalar(ScalarType::F32),
                            expr: BlockExpr::var("max_score")
                                .bin(BlockBinaryOp::Sub, BlockExpr::var("new_max"))
                                .unary(BlockUnaryOp::Exp),
                        },
                        BlockStmt::Let {
                            name: "prob".to_owned(),
                            ty: BlockType::scalar(ScalarType::F32),
                            expr: BlockExpr::var("score")
                                .bin(BlockBinaryOp::Sub, BlockExpr::var("new_max"))
                                .unary(BlockUnaryOp::Exp),
                        },
                        BlockStmt::Assign {
                            name: "sum_exp".to_owned(),
                            expr: BlockExpr::fma(
                                BlockExpr::var("sum_exp"),
                                BlockExpr::var("alpha"),
                                BlockExpr::var("prob"),
                            ),
                        },
                        BlockStmt::Assign {
                            name: "max_score".to_owned(),
                            expr: BlockExpr::var("new_max"),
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
                                        "kv",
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
                    else_body: Vec::new(),
                },
            ],
        },
        BlockStmt::Let {
            name: "sink_val".to_owned(),
            ty: BlockType::scalar(ScalarType::F32),
            expr: BlockExpr::load_global(
                "attn_sink",
                ScalarType::F32,
                BlockExpr::var("h").cast(ScalarType::U64),
            ),
        },
        BlockStmt::Let {
            name: "m_final".to_owned(),
            ty: BlockType::scalar(ScalarType::F32),
            expr: BlockExpr::var("max_score").bin(BlockBinaryOp::Max, BlockExpr::var("sink_val")),
        },
        BlockStmt::Let {
            name: "scale_prev".to_owned(),
            ty: BlockType::scalar(ScalarType::F32),
            expr: BlockExpr::var("max_score")
                .bin(BlockBinaryOp::Sub, BlockExpr::var("m_final"))
                .unary(BlockUnaryOp::Exp),
        },
        BlockStmt::Let {
            name: "sink_exp".to_owned(),
            ty: BlockType::scalar(ScalarType::F32),
            expr: BlockExpr::var("sink_val")
                .bin(BlockBinaryOp::Sub, BlockExpr::var("m_final"))
                .unary(BlockUnaryOp::Exp),
        },
        BlockStmt::Let {
            name: "denom".to_owned(),
            ty: BlockType::scalar(ScalarType::F32),
            expr: BlockExpr::fma(
                BlockExpr::var("sum_exp"),
                BlockExpr::var("scale_prev"),
                BlockExpr::var("sink_exp"),
            ),
        },
        BlockStmt::Let {
            name: "inv_denom".to_owned(),
            ty: BlockType::scalar(ScalarType::F32),
            expr: BlockExpr::select(
                BlockExpr::var("valid_cnt").bin(BlockBinaryOp::Gt, BlockExpr::u32_lit(0)),
                BlockExpr::var("scale_prev").bin(BlockBinaryOp::Div, BlockExpr::var("denom")),
                BlockExpr::f32_lit(0.0),
            ),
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
                    .bin(BlockBinaryOp::Mul, BlockExpr::var("inv_denom"))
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
            SharedAlloc::new("s_q", ScalarType::F32, 1024, 0),
            SharedAlloc::new("s_acc", ScalarType::F32, 1024, 1024 * 4),
            SharedAlloc::new("s_red", ScalarType::F32, threads as usize, 2048 * 4),
        ],
        body,
    )
}

// ============================================================================
// 7. laminar_indexer_score_bf16
// ============================================================================

/// Builds `BlockKernel` for `laminar_indexer_score_bf16`:
/// `scores_out[t, s] = sum_{h=0..n_heads-1} relu(dot(q[t, h], k[s])) * weights[t, h]`.
///
/// Launch: `grid = [kv_len, n_tokens, 1]`, `block = [128, 1, 1]`.
#[expect(
    clippy::too_many_lines,
    reason = "Encodes multi-head ReLU-weighted sparse indexer scoring in BlockIr."
)]
pub(crate) fn build_indexer_score_bf16(
    name: &str,
    abi: KernelAbi,
    launch: LaunchGeometry,
) -> BlockKernel {
    let threads = launch.block_dim[0];
    let tid = BlockExpr::Builtin(BlockBuiltin::ThreadIdxX);

    let body = vec![
        BlockStmt::Let {
            name: "s".to_owned(),
            ty: BlockType::scalar(ScalarType::U32),
            expr: BlockExpr::Builtin(BlockBuiltin::BlockIdxX),
        },
        BlockStmt::Let {
            name: "t".to_owned(),
            ty: BlockType::scalar(ScalarType::U32),
            expr: BlockExpr::Builtin(BlockBuiltin::BlockIdxY),
        },
        BlockStmt::UniformEarlyReturn {
            cond: BlockExpr::var("s")
                .bin(BlockBinaryOp::Ge, BlockExpr::var("kv_len"))
                .bin(
                    BlockBinaryOp::Or,
                    BlockExpr::var("t").bin(BlockBinaryOp::Ge, BlockExpr::var("n_tokens")),
                ),
        },
        BlockStmt::Let {
            name: "k_base".to_owned(),
            ty: BlockType::scalar(ScalarType::U64),
            expr: BlockExpr::var("s").cast(ScalarType::U64).bin(
                BlockBinaryOp::Mul,
                BlockExpr::var("head_dim").cast(ScalarType::U64),
            ),
        },
        BlockStmt::Let {
            name: "w_row_base".to_owned(),
            ty: BlockType::scalar(ScalarType::U64),
            expr: BlockExpr::var("t").cast(ScalarType::U64).bin(
                BlockBinaryOp::Mul,
                BlockExpr::var("n_heads").cast(ScalarType::U64),
            ),
        },
        BlockStmt::Let {
            name: "q_tok_base".to_owned(),
            ty: BlockType::scalar(ScalarType::U64),
            expr: BlockExpr::var("w_row_base").bin(
                BlockBinaryOp::Mul,
                BlockExpr::var("head_dim").cast(ScalarType::U64),
            ),
        },
        BlockStmt::Let {
            name: "total".to_owned(),
            ty: BlockType::scalar(ScalarType::F32),
            expr: BlockExpr::f32_lit(0.0),
        },
        BlockStmt::UniformFor {
            var: "h".to_owned(),
            ty: ScalarType::U32,
            start: BlockExpr::u32_lit(0),
            end: BlockExpr::var("n_heads"),
            step: ForStep::Add(BlockExpr::u32_lit(1)),
            unroll: None,
            body: vec![
                BlockStmt::Let {
                    name: "q_base".to_owned(),
                    ty: BlockType::scalar(ScalarType::U64),
                    expr: BlockExpr::var("q_tok_base").bin(
                        BlockBinaryOp::Add,
                        BlockExpr::var("h").cast(ScalarType::U64).bin(
                            BlockBinaryOp::Mul,
                            BlockExpr::var("head_dim").cast(ScalarType::U64),
                        ),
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
                            BlockExpr::load_global(
                                "q",
                                ScalarType::Bf16,
                                BlockExpr::var("q_base").bin(
                                    BlockBinaryOp::Add,
                                    BlockExpr::var("d").cast(ScalarType::U64),
                                ),
                            )
                            .codec(CodecConvertOp::Bf16ToF32),
                            BlockExpr::load_global(
                                "k",
                                ScalarType::Bf16,
                                BlockExpr::var("k_base").bin(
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
                    name: "w_th".to_owned(),
                    ty: BlockType::scalar(ScalarType::F32),
                    expr: BlockExpr::load_global(
                        "weights",
                        ScalarType::F32,
                        BlockExpr::var("w_row_base").bin(
                            BlockBinaryOp::Add,
                            BlockExpr::var("h").cast(ScalarType::U64),
                        ),
                    ),
                },
                BlockStmt::Assign {
                    name: "total".to_owned(),
                    expr: BlockExpr::fma(
                        BlockExpr::var("dot").bin(BlockBinaryOp::Max, BlockExpr::f32_lit(0.0)),
                        BlockExpr::var("w_th"),
                        BlockExpr::var("total"),
                    ),
                },
            ],
        },
        BlockStmt::LaneIf {
            cond: tid.bin(BlockBinaryOp::Eq, BlockExpr::u32_lit(0)),
            then_body: vec![LaneStmt::Store {
                space: MemSpace::Global,
                buf: "scores_out".to_owned(),
                elem_ty: ScalarType::F32,
                index: BlockExpr::var("t")
                    .cast(ScalarType::U64)
                    .bin(
                        BlockBinaryOp::Mul,
                        BlockExpr::var("kv_len").cast(ScalarType::U64),
                    )
                    .bin(
                        BlockBinaryOp::Add,
                        BlockExpr::var("s").cast(ScalarType::U64),
                    ),
                value: BlockExpr::var("total"),
                scope: AccessScope::CrossWarp,
                align: AlignProof::Unaligned,
            }],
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
// 8. laminar_gemm_fp8_b32_ue8m0_bf16
// ============================================================================

/// Builds `BlockKernel` for `laminar_gemm_fp8_b32_ue8m0_bf16`:
/// W8A16 block-32x32 FP8 E4M3 + UE8M0 linear projection with `T_TILE = 8` multi-token weight
/// reuse and vectorized 4-byte FP8 (`uchar4`) + 8-byte BF16 (`uint2`/`bfloat4`) loads when
/// `k % 32 == 0`:
/// `y[m, n] = bf16(sum_{k=0..K-1} bf16(x[m, k]) * fp8_e4m3(w[n, k]) * 2^(scale[(n/32)*s_stride + k/32] - 127))`.
///
/// Launch: `grid = [ceil(n / 4), ceil(m / 8), 1]`, `block = [128, 1, 1]` (4 warps, 1 warp per
/// output `n`, up to 8 tokens per CTA).
#[expect(
    clippy::too_many_lines,
    reason = "Encodes T_TILE=8 multi-token weight-reuse vectorized FP8 E4M3 + UE8M0 GEMV/GEMM in BlockIr."
)]
pub(crate) fn build_gemm_fp8_b32_ue8m0_bf16(
    name: &str,
    abi: KernelAbi,
    launch: LaunchGeometry,
) -> BlockKernel {
    let warp = BlockExpr::Builtin(BlockBuiltin::WarpId);
    let lane = BlockExpr::Builtin(BlockBuiltin::LaneId);

    let vec_load_u8x4 = |label: &str, index: BlockExpr| -> BlockExpr {
        BlockExpr::VecLoad(Box::new(VecLoadStore {
            label: label.to_owned(),
            space: MemSpace::Global,
            buf: "w".to_owned(),
            elem_ty: ScalarType::U8,
            lanes: 4,
            index,
            value: None,
            align: AlignProof::RuntimeGuarded {
                alignment: 4,
                guard_expr: "k".to_owned(),
            },
        }))
    };
    let vec_load_bf16x4 = |label: &str, index: BlockExpr| -> BlockExpr {
        BlockExpr::VecLoad(Box::new(VecLoadStore {
            label: label.to_owned(),
            space: MemSpace::Global,
            buf: "x".to_owned(),
            elem_ty: ScalarType::Bf16,
            lanes: 4,
            index,
            value: None,
            align: AlignProof::RuntimeGuarded {
                alignment: 8,
                guard_expr: "k".to_owned(),
            },
        }))
    };
    let tok_x_off = |t: u32| -> BlockExpr {
        if t == 0 {
            BlockExpr::var("x_off")
        } else if t == 1 {
            BlockExpr::var("x_off").bin(BlockBinaryOp::Add, BlockExpr::var("k_u64"))
        } else {
            BlockExpr::var("x_off").bin(
                BlockBinaryOp::Add,
                BlockExpr::var("k_u64").bin(BlockBinaryOp::Mul, BlockExpr::u64_lit(u64::from(t))),
            )
        }
    };
    let tok_y_idx = |t: u32| -> BlockExpr {
        let base = BlockExpr::var("y_off");
        if t == 0 {
            base
        } else if t == 1 {
            base.bin(BlockBinaryOp::Add, BlockExpr::var("n_u64"))
        } else {
            base.bin(
                BlockBinaryOp::Add,
                BlockExpr::var("n_u64").bin(BlockBinaryOp::Mul, BlockExpr::u64_lit(u64::from(t))),
            )
        }
    };
    let make_acc_stmts_vec4 = |t: u32| -> Vec<LaneStmt> {
        let acc_name = format!("acc{t}");
        let x4_name = format!("x4_{t}");
        vec![
            LaneStmt::Let {
                name: x4_name.clone(),
                ty: BlockType::Vector {
                    elem: ScalarType::Bf16,
                    lanes: 4,
                },
                expr: vec_load_bf16x4("x_bf16x4", tok_x_off(t)),
            },
            LaneStmt::Assign {
                name: acc_name.clone(),
                expr: BlockExpr::fma(
                    BlockExpr::var(&x4_name)
                        .vec_extract(ScalarType::Bf16, 0)
                        .codec(CodecConvertOp::Bf16ToF32),
                    BlockExpr::var("w0"),
                    BlockExpr::var(&acc_name),
                ),
            },
            LaneStmt::Assign {
                name: acc_name.clone(),
                expr: BlockExpr::fma(
                    BlockExpr::var(&x4_name)
                        .vec_extract(ScalarType::Bf16, 1)
                        .codec(CodecConvertOp::Bf16ToF32),
                    BlockExpr::var("w1"),
                    BlockExpr::var(&acc_name),
                ),
            },
            LaneStmt::Assign {
                name: acc_name.clone(),
                expr: BlockExpr::fma(
                    BlockExpr::var(&x4_name)
                        .vec_extract(ScalarType::Bf16, 2)
                        .codec(CodecConvertOp::Bf16ToF32),
                    BlockExpr::var("w2"),
                    BlockExpr::var(&acc_name),
                ),
            },
            LaneStmt::Assign {
                name: acc_name.clone(),
                expr: BlockExpr::fma(
                    BlockExpr::var(&x4_name)
                        .vec_extract(ScalarType::Bf16, 3)
                        .codec(CodecConvertOp::Bf16ToF32),
                    BlockExpr::var("w3"),
                    BlockExpr::var(&acc_name),
                ),
            },
        ]
    };
    let make_acc_stmt_scalar = |t: u32| -> LaneStmt {
        let acc_name = format!("acc{t}");
        LaneStmt::Assign {
            name: acc_name.clone(),
            expr: BlockExpr::fma(
                BlockExpr::load_global("x", ScalarType::Bf16, tok_x_off(t))
                    .codec(CodecConvertOp::Bf16ToF32),
                BlockExpr::var("ws"),
                BlockExpr::var(&acc_name),
            ),
        }
    };
    let make_w_init = || -> Vec<LaneStmt> {
        vec![
            LaneStmt::Let {
                name: "w_base".to_owned(),
                ty: BlockType::scalar(ScalarType::U64),
                expr: BlockExpr::var("out_n")
                    .cast(ScalarType::U64)
                    .bin(BlockBinaryOp::Mul, BlockExpr::var("k_u64")),
            },
            LaneStmt::Let {
                name: "s_row_base".to_owned(),
                ty: BlockType::scalar(ScalarType::U64),
                expr: BlockExpr::var("out_n")
                    .bin(BlockBinaryOp::Shr, BlockExpr::u32_lit(5))
                    .cast(ScalarType::U64)
                    .bin(
                        BlockBinaryOp::Mul,
                        BlockExpr::var("s_stride").cast(ScalarType::U64),
                    ),
            },
        ]
    };

    // Helper building the full multi-token loop body (either unguarded 8-token or guarded 2..7-token).
    let build_multi_token_k_loops = |max_toks: u32, guarded: bool| -> BlockStmt {
        let mut vec_tok_body = vec![
            LaneStmt::Let {
                name: "sc".to_owned(),
                ty: BlockType::scalar(ScalarType::F32),
                expr: BlockExpr::load_global(
                    "scale",
                    ScalarType::U8,
                    BlockExpr::var("s_row_base").bin(
                        BlockBinaryOp::Add,
                        BlockExpr::var("bk4")
                            .bin(BlockBinaryOp::Add, BlockExpr::var("blk_off"))
                            .cast(ScalarType::U64),
                    ),
                )
                .codec(CodecConvertOp::Ue8m0ToF32),
            },
            LaneStmt::Let {
                name: "col64".to_owned(),
                ty: BlockType::scalar(ScalarType::U64),
                expr: BlockExpr::var("bk4")
                    .bin(BlockBinaryOp::Shl, BlockExpr::u32_lit(5))
                    .bin(BlockBinaryOp::Add, BlockExpr::var("elem_off"))
                    .cast(ScalarType::U64),
            },
            LaneStmt::Let {
                name: "w4".to_owned(),
                ty: BlockType::Vector {
                    elem: ScalarType::U8,
                    lanes: 4,
                },
                expr: vec_load_u8x4(
                    "w_fp8x4",
                    BlockExpr::var("w_base").bin(BlockBinaryOp::Add, BlockExpr::var("col64")),
                ),
            },
            LaneStmt::Let {
                name: "w0".to_owned(),
                ty: BlockType::scalar(ScalarType::F32),
                expr: BlockExpr::var("w4")
                    .vec_extract(ScalarType::U8, 0)
                    .codec(CodecConvertOp::E4m3ToF32)
                    .bin(BlockBinaryOp::Mul, BlockExpr::var("sc")),
            },
            LaneStmt::Let {
                name: "w1".to_owned(),
                ty: BlockType::scalar(ScalarType::F32),
                expr: BlockExpr::var("w4")
                    .vec_extract(ScalarType::U8, 1)
                    .codec(CodecConvertOp::E4m3ToF32)
                    .bin(BlockBinaryOp::Mul, BlockExpr::var("sc")),
            },
            LaneStmt::Let {
                name: "w2".to_owned(),
                ty: BlockType::scalar(ScalarType::F32),
                expr: BlockExpr::var("w4")
                    .vec_extract(ScalarType::U8, 2)
                    .codec(CodecConvertOp::E4m3ToF32)
                    .bin(BlockBinaryOp::Mul, BlockExpr::var("sc")),
            },
            LaneStmt::Let {
                name: "w3".to_owned(),
                ty: BlockType::scalar(ScalarType::F32),
                expr: BlockExpr::var("w4")
                    .vec_extract(ScalarType::U8, 3)
                    .codec(CodecConvertOp::E4m3ToF32)
                    .bin(BlockBinaryOp::Mul, BlockExpr::var("sc")),
            },
            LaneStmt::Let {
                name: "x_off".to_owned(),
                ty: BlockType::scalar(ScalarType::U64),
                expr: BlockExpr::var("x_base0").bin(BlockBinaryOp::Add, BlockExpr::var("col64")),
            },
        ];
        for t in 0..max_toks {
            if guarded && t >= 2 {
                vec_tok_body.push(LaneStmt::If {
                    cond: BlockExpr::var("n_tok").bin(BlockBinaryOp::Ge, BlockExpr::u32_lit(t + 1)),
                    then_body: make_acc_stmts_vec4(t),
                    else_body: Vec::new(),
                });
            } else {
                vec_tok_body.extend(make_acc_stmts_vec4(t));
            }
        }

        let mut tail_body = vec![
            LaneStmt::Let {
                name: "sc".to_owned(),
                ty: BlockType::scalar(ScalarType::F32),
                expr: BlockExpr::load_global(
                    "scale",
                    ScalarType::U8,
                    BlockExpr::var("s_row_base").bin(
                        BlockBinaryOp::Add,
                        BlockExpr::var("bk").cast(ScalarType::U64),
                    ),
                )
                .codec(CodecConvertOp::Ue8m0ToF32),
            },
            LaneStmt::Let {
                name: "col64".to_owned(),
                ty: BlockType::scalar(ScalarType::U64),
                expr: BlockExpr::var("bk")
                    .bin(BlockBinaryOp::Shl, BlockExpr::u32_lit(5))
                    .bin(BlockBinaryOp::Add, lane.clone())
                    .cast(ScalarType::U64),
            },
            LaneStmt::Let {
                name: "ws".to_owned(),
                ty: BlockType::scalar(ScalarType::F32),
                expr: BlockExpr::load_global(
                    "w",
                    ScalarType::U8,
                    BlockExpr::var("w_base").bin(BlockBinaryOp::Add, BlockExpr::var("col64")),
                )
                .codec(CodecConvertOp::E4m3ToF32)
                .bin(BlockBinaryOp::Mul, BlockExpr::var("sc")),
            },
            LaneStmt::Let {
                name: "x_off".to_owned(),
                ty: BlockType::scalar(ScalarType::U64),
                expr: BlockExpr::var("x_base0").bin(BlockBinaryOp::Add, BlockExpr::var("col64")),
            },
        ];
        for t in 0..max_toks {
            if guarded && t >= 2 {
                tail_body.push(LaneStmt::If {
                    cond: BlockExpr::var("n_tok").bin(BlockBinaryOp::Ge, BlockExpr::u32_lit(t + 1)),
                    then_body: vec![make_acc_stmt_scalar(t)],
                    else_body: Vec::new(),
                });
            } else {
                tail_body.push(make_acc_stmt_scalar(t));
            }
        }

        let mut fast_k_lane = make_w_init();
        fast_k_lane.push(LaneStmt::For {
            var: "bk4".to_owned(),
            ty: ScalarType::U32,
            start: BlockExpr::u32_lit(0),
            end: BlockExpr::var("blk4_end"),
            step: ForStep::Add(BlockExpr::u32_lit(4)),
            unroll: None,
            body: vec_tok_body,
        });
        fast_k_lane.push(LaneStmt::For {
            var: "bk".to_owned(),
            ty: ScalarType::U32,
            start: BlockExpr::var("blk4_end"),
            end: BlockExpr::var("n_blk_k"),
            step: ForStep::Add(BlockExpr::u32_lit(1)),
            unroll: None,
            body: tail_body.clone(),
        });

        let mut slow_k_lane = make_w_init();
        slow_k_lane.push(LaneStmt::For {
            var: "bk".to_owned(),
            ty: ScalarType::U32,
            start: BlockExpr::u32_lit(0),
            end: BlockExpr::var("n_blk_k"),
            step: ForStep::Add(BlockExpr::u32_lit(1)),
            unroll: None,
            body: vec![
                LaneStmt::Let {
                    name: "col".to_owned(),
                    ty: BlockType::scalar(ScalarType::U32),
                    expr: BlockExpr::var("bk")
                        .bin(BlockBinaryOp::Shl, BlockExpr::u32_lit(5))
                        .bin(BlockBinaryOp::Add, lane.clone()),
                },
                LaneStmt::If {
                    cond: BlockExpr::var("col").bin(BlockBinaryOp::Lt, BlockExpr::var("k")),
                    then_body: tail_body,
                    else_body: Vec::new(),
                },
            ],
        });

        BlockStmt::UniformIf {
            cond: BlockExpr::var("k")
                .bin(BlockBinaryOp::BitAnd, BlockExpr::u32_lit(31))
                .bin(BlockBinaryOp::Eq, BlockExpr::u32_lit(0)),
            then_body: vec![BlockStmt::LaneIf {
                cond: BlockExpr::var("n_ok"),
                then_body: fast_k_lane,
                else_body: Vec::new(),
            }],
            else_body: vec![BlockStmt::LaneIf {
                cond: BlockExpr::var("n_ok"),
                then_body: slow_k_lane,
                else_body: Vec::new(),
            }],
        }
    };

    // Fast path 1: n_tok == 1 (M=1 single-token decode or single-token tail).
    let m1_fast_k = {
        let mut s = make_w_init();
        s.push(LaneStmt::For {
            var: "bk4".to_owned(),
            ty: ScalarType::U32,
            start: BlockExpr::u32_lit(0),
            end: BlockExpr::var("blk4_end"),
            step: ForStep::Add(BlockExpr::u32_lit(4)),
            unroll: Some(2),
            body: vec![
                LaneStmt::Let {
                    name: "sc".to_owned(),
                    ty: BlockType::scalar(ScalarType::F32),
                    expr: BlockExpr::load_global(
                        "scale",
                        ScalarType::U8,
                        BlockExpr::var("s_row_base").bin(
                            BlockBinaryOp::Add,
                            BlockExpr::var("bk4")
                                .bin(BlockBinaryOp::Add, BlockExpr::var("blk_off"))
                                .cast(ScalarType::U64),
                        ),
                    )
                    .codec(CodecConvertOp::Ue8m0ToF32),
                },
                LaneStmt::Let {
                    name: "col64".to_owned(),
                    ty: BlockType::scalar(ScalarType::U64),
                    expr: BlockExpr::var("bk4")
                        .bin(BlockBinaryOp::Shl, BlockExpr::u32_lit(5))
                        .bin(BlockBinaryOp::Add, BlockExpr::var("elem_off"))
                        .cast(ScalarType::U64),
                },
                LaneStmt::Let {
                    name: "w4".to_owned(),
                    ty: BlockType::Vector {
                        elem: ScalarType::U8,
                        lanes: 4,
                    },
                    expr: vec_load_u8x4(
                        "w_fp8x4_m1",
                        BlockExpr::var("w_base").bin(BlockBinaryOp::Add, BlockExpr::var("col64")),
                    ),
                },
                LaneStmt::Let {
                    name: "x4".to_owned(),
                    ty: BlockType::Vector {
                        elem: ScalarType::Bf16,
                        lanes: 4,
                    },
                    expr: vec_load_bf16x4(
                        "x_bf16x4_m1",
                        BlockExpr::var("x_base0").bin(BlockBinaryOp::Add, BlockExpr::var("col64")),
                    ),
                },
                LaneStmt::Let {
                    name: "sub".to_owned(),
                    ty: BlockType::scalar(ScalarType::F32),
                    expr: BlockExpr::fma(
                        BlockExpr::var("x4")
                            .vec_extract(ScalarType::Bf16, 0)
                            .codec(CodecConvertOp::Bf16ToF32),
                        BlockExpr::var("w4")
                            .vec_extract(ScalarType::U8, 0)
                            .codec(CodecConvertOp::E4m3ToF32),
                        BlockExpr::f32_lit(0.0),
                    ),
                },
                LaneStmt::Assign {
                    name: "sub".to_owned(),
                    expr: BlockExpr::fma(
                        BlockExpr::var("x4")
                            .vec_extract(ScalarType::Bf16, 1)
                            .codec(CodecConvertOp::Bf16ToF32),
                        BlockExpr::var("w4")
                            .vec_extract(ScalarType::U8, 1)
                            .codec(CodecConvertOp::E4m3ToF32),
                        BlockExpr::var("sub"),
                    ),
                },
                LaneStmt::Assign {
                    name: "sub".to_owned(),
                    expr: BlockExpr::fma(
                        BlockExpr::var("x4")
                            .vec_extract(ScalarType::Bf16, 2)
                            .codec(CodecConvertOp::Bf16ToF32),
                        BlockExpr::var("w4")
                            .vec_extract(ScalarType::U8, 2)
                            .codec(CodecConvertOp::E4m3ToF32),
                        BlockExpr::var("sub"),
                    ),
                },
                LaneStmt::Assign {
                    name: "sub".to_owned(),
                    expr: BlockExpr::fma(
                        BlockExpr::var("x4")
                            .vec_extract(ScalarType::Bf16, 3)
                            .codec(CodecConvertOp::Bf16ToF32),
                        BlockExpr::var("w4")
                            .vec_extract(ScalarType::U8, 3)
                            .codec(CodecConvertOp::E4m3ToF32),
                        BlockExpr::var("sub"),
                    ),
                },
                LaneStmt::Assign {
                    name: "acc0".to_owned(),
                    expr: BlockExpr::fma(
                        BlockExpr::var("sub"),
                        BlockExpr::var("sc"),
                        BlockExpr::var("acc0"),
                    ),
                },
            ],
        });
        s.push(LaneStmt::For {
            var: "bk".to_owned(),
            ty: ScalarType::U32,
            start: BlockExpr::var("blk4_end"),
            end: BlockExpr::var("n_blk_k"),
            step: ForStep::Add(BlockExpr::u32_lit(1)),
            unroll: None,
            body: vec![
                LaneStmt::Let {
                    name: "sc".to_owned(),
                    ty: BlockType::scalar(ScalarType::F32),
                    expr: BlockExpr::load_global(
                        "scale",
                        ScalarType::U8,
                        BlockExpr::var("s_row_base").bin(
                            BlockBinaryOp::Add,
                            BlockExpr::var("bk").cast(ScalarType::U64),
                        ),
                    )
                    .codec(CodecConvertOp::Ue8m0ToF32),
                },
                LaneStmt::Let {
                    name: "col64".to_owned(),
                    ty: BlockType::scalar(ScalarType::U64),
                    expr: BlockExpr::var("bk")
                        .bin(BlockBinaryOp::Shl, BlockExpr::u32_lit(5))
                        .bin(BlockBinaryOp::Add, lane.clone())
                        .cast(ScalarType::U64),
                },
                LaneStmt::Assign {
                    name: "acc0".to_owned(),
                    expr: BlockExpr::fma(
                        BlockExpr::load_global(
                            "x",
                            ScalarType::Bf16,
                            BlockExpr::var("x_base0")
                                .bin(BlockBinaryOp::Add, BlockExpr::var("col64")),
                        )
                        .codec(CodecConvertOp::Bf16ToF32)
                        .bin(
                            BlockBinaryOp::Mul,
                            BlockExpr::load_global(
                                "w",
                                ScalarType::U8,
                                BlockExpr::var("w_base")
                                    .bin(BlockBinaryOp::Add, BlockExpr::var("col64")),
                            )
                            .codec(CodecConvertOp::E4m3ToF32),
                        ),
                        BlockExpr::var("sc"),
                        BlockExpr::var("acc0"),
                    ),
                },
            ],
        });
        s
    };

    let m1_slow_k = {
        let mut s = make_w_init();
        s.push(LaneStmt::For {
            var: "bk".to_owned(),
            ty: ScalarType::U32,
            start: BlockExpr::u32_lit(0),
            end: BlockExpr::var("n_blk_k"),
            step: ForStep::Add(BlockExpr::u32_lit(1)),
            unroll: None,
            body: vec![
                LaneStmt::Let {
                    name: "col".to_owned(),
                    ty: BlockType::scalar(ScalarType::U32),
                    expr: BlockExpr::var("bk")
                        .bin(BlockBinaryOp::Shl, BlockExpr::u32_lit(5))
                        .bin(BlockBinaryOp::Add, lane.clone()),
                },
                LaneStmt::If {
                    cond: BlockExpr::var("col").bin(BlockBinaryOp::Lt, BlockExpr::var("k")),
                    then_body: vec![
                        LaneStmt::Let {
                            name: "sc".to_owned(),
                            ty: BlockType::scalar(ScalarType::F32),
                            expr: BlockExpr::load_global(
                                "scale",
                                ScalarType::U8,
                                BlockExpr::var("s_row_base").bin(
                                    BlockBinaryOp::Add,
                                    BlockExpr::var("bk").cast(ScalarType::U64),
                                ),
                            )
                            .codec(CodecConvertOp::Ue8m0ToF32),
                        },
                        LaneStmt::Assign {
                            name: "acc0".to_owned(),
                            expr: BlockExpr::fma(
                                BlockExpr::load_global(
                                    "x",
                                    ScalarType::Bf16,
                                    BlockExpr::var("x_base0").bin(
                                        BlockBinaryOp::Add,
                                        BlockExpr::var("col").cast(ScalarType::U64),
                                    ),
                                )
                                .codec(CodecConvertOp::Bf16ToF32)
                                .bin(
                                    BlockBinaryOp::Mul,
                                    BlockExpr::load_global(
                                        "w",
                                        ScalarType::U8,
                                        BlockExpr::var("w_base").bin(
                                            BlockBinaryOp::Add,
                                            BlockExpr::var("col").cast(ScalarType::U64),
                                        ),
                                    )
                                    .codec(CodecConvertOp::E4m3ToF32),
                                ),
                                BlockExpr::var("sc"),
                                BlockExpr::var("acc0"),
                            ),
                        },
                    ],
                    else_body: Vec::new(),
                },
            ],
        });
        s
    };

    let single_tok_branch = vec![
        BlockStmt::Let {
            name: "acc0".to_owned(),
            ty: BlockType::scalar(ScalarType::F32),
            expr: BlockExpr::f32_lit(0.0),
        },
        BlockStmt::UniformIf {
            cond: BlockExpr::var("k")
                .bin(BlockBinaryOp::BitAnd, BlockExpr::u32_lit(31))
                .bin(BlockBinaryOp::Eq, BlockExpr::u32_lit(0)),
            then_body: vec![BlockStmt::LaneIf {
                cond: BlockExpr::var("n_ok"),
                then_body: m1_fast_k,
                else_body: Vec::new(),
            }],
            else_body: vec![BlockStmt::LaneIf {
                cond: BlockExpr::var("n_ok"),
                then_body: m1_slow_k,
                else_body: Vec::new(),
            }],
        },
        BlockStmt::Let {
            name: "sum0".to_owned(),
            ty: BlockType::scalar(ScalarType::F32),
            expr: BlockExpr::WarpReduce {
                op: BlockReduceOp::Sum,
                value: Box::new(BlockExpr::var("acc0")),
            },
        },
        BlockStmt::LaneIf {
            cond: BlockExpr::var("n_ok").bin(
                BlockBinaryOp::And,
                lane.clone().bin(BlockBinaryOp::Eq, BlockExpr::u32_lit(0)),
            ),
            then_body: vec![LaneStmt::Store {
                space: MemSpace::Global,
                buf: "y".to_owned(),
                elem_ty: ScalarType::Bf16,
                index: BlockExpr::var("y_off"),
                value: BlockExpr::var("sum0").codec(CodecConvertOp::F32ToBf16),
                scope: AccessScope::CrossWarp,
                align: AlignProof::Unaligned,
            }],
            else_body: Vec::new(),
        },
    ];

    // Fast path 2: n_tok == 8 (full 8-token prefill tile).
    let mut full_tile_branch: Vec<BlockStmt> = (0u32..8)
        .map(|t| BlockStmt::Let {
            name: format!("acc{t}"),
            ty: BlockType::scalar(ScalarType::F32),
            expr: BlockExpr::f32_lit(0.0),
        })
        .collect();
    full_tile_branch.push(build_multi_token_k_loops(8, false));
    for t in 0u32..8 {
        full_tile_branch.push(BlockStmt::Let {
            name: format!("sum{t}"),
            ty: BlockType::scalar(ScalarType::F32),
            expr: BlockExpr::WarpReduce {
                op: BlockReduceOp::Sum,
                value: Box::new(BlockExpr::var(format!("acc{t}"))),
            },
        });
    }
    let full_tile_stores: Vec<LaneStmt> = (0u32..8)
        .map(|t| LaneStmt::Store {
            space: MemSpace::Global,
            buf: "y".to_owned(),
            elem_ty: ScalarType::Bf16,
            index: tok_y_idx(t),
            value: BlockExpr::var(format!("sum{t}")).codec(CodecConvertOp::F32ToBf16),
            scope: AccessScope::CrossWarp,
            align: AlignProof::Unaligned,
        })
        .collect();
    full_tile_branch.push(BlockStmt::LaneIf {
        cond: BlockExpr::var("n_ok").bin(
            BlockBinaryOp::And,
            lane.clone().bin(BlockBinaryOp::Eq, BlockExpr::u32_lit(0)),
        ),
        then_body: full_tile_stores,
        else_body: Vec::new(),
    });

    // Path 3: 2 <= n_tok <= 7 (e.g. M=6 DSpark/DFly-2 speculative verify or partial prefill tail).
    let mut partial_tile_branch: Vec<BlockStmt> = (0u32..7)
        .map(|t| BlockStmt::Let {
            name: format!("acc{t}"),
            ty: BlockType::scalar(ScalarType::F32),
            expr: BlockExpr::f32_lit(0.0),
        })
        .collect();
    partial_tile_branch.push(build_multi_token_k_loops(7, true));
    for t in 0u32..2 {
        partial_tile_branch.push(BlockStmt::Let {
            name: format!("sum{t}"),
            ty: BlockType::scalar(ScalarType::F32),
            expr: BlockExpr::WarpReduce {
                op: BlockReduceOp::Sum,
                value: Box::new(BlockExpr::var(format!("acc{t}"))),
            },
        });
    }
    partial_tile_branch.push(BlockStmt::LaneIf {
        cond: BlockExpr::var("n_ok").bin(
            BlockBinaryOp::And,
            lane.clone().bin(BlockBinaryOp::Eq, BlockExpr::u32_lit(0)),
        ),
        then_body: vec![
            LaneStmt::Store {
                space: MemSpace::Global,
                buf: "y".to_owned(),
                elem_ty: ScalarType::Bf16,
                index: tok_y_idx(0),
                value: BlockExpr::var("sum0").codec(CodecConvertOp::F32ToBf16),
                scope: AccessScope::CrossWarp,
                align: AlignProof::Unaligned,
            },
            LaneStmt::Store {
                space: MemSpace::Global,
                buf: "y".to_owned(),
                elem_ty: ScalarType::Bf16,
                index: tok_y_idx(1),
                value: BlockExpr::var("sum1").codec(CodecConvertOp::F32ToBf16),
                scope: AccessScope::CrossWarp,
                align: AlignProof::Unaligned,
            },
        ],
        else_body: Vec::new(),
    });
    for t in 2u32..7 {
        partial_tile_branch.push(BlockStmt::UniformIf {
            cond: BlockExpr::var("n_tok").bin(BlockBinaryOp::Ge, BlockExpr::u32_lit(t + 1)),
            then_body: vec![
                BlockStmt::Let {
                    name: format!("sum{t}"),
                    ty: BlockType::scalar(ScalarType::F32),
                    expr: BlockExpr::WarpReduce {
                        op: BlockReduceOp::Sum,
                        value: Box::new(BlockExpr::var(format!("acc{t}"))),
                    },
                },
                BlockStmt::LaneIf {
                    cond: BlockExpr::var("n_ok").bin(
                        BlockBinaryOp::And,
                        lane.clone().bin(BlockBinaryOp::Eq, BlockExpr::u32_lit(0)),
                    ),
                    then_body: vec![LaneStmt::Store {
                        space: MemSpace::Global,
                        buf: "y".to_owned(),
                        elem_ty: ScalarType::Bf16,
                        index: tok_y_idx(t),
                        value: BlockExpr::var(format!("sum{t}")).codec(CodecConvertOp::F32ToBf16),
                        scope: AccessScope::CrossWarp,
                        align: AlignProof::Unaligned,
                    }],
                    else_body: Vec::new(),
                },
            ],
            else_body: Vec::new(),
        });
    }

    let body = vec![
        BlockStmt::Let {
            name: "t_base".to_owned(),
            ty: BlockType::scalar(ScalarType::U32),
            expr: BlockExpr::Builtin(BlockBuiltin::BlockIdxY)
                .bin(BlockBinaryOp::Mul, BlockExpr::u32_lit(8)),
        },
        BlockStmt::UniformEarlyReturn {
            cond: BlockExpr::var("t_base").bin(BlockBinaryOp::Ge, BlockExpr::var("m")),
        },
        BlockStmt::Let {
            name: "n_tok".to_owned(),
            ty: BlockType::scalar(ScalarType::U32),
            expr: BlockExpr::var("m")
                .bin(BlockBinaryOp::Sub, BlockExpr::var("t_base"))
                .bin(BlockBinaryOp::Min, BlockExpr::u32_lit(8)),
        },
        BlockStmt::Let {
            name: "out_n".to_owned(),
            ty: BlockType::scalar(ScalarType::U32),
            expr: BlockExpr::Builtin(BlockBuiltin::BlockIdxX)
                .bin(BlockBinaryOp::Mul, BlockExpr::u32_lit(4))
                .bin(BlockBinaryOp::Add, warp),
        },
        BlockStmt::Let {
            name: "n_ok".to_owned(),
            ty: BlockType::scalar(ScalarType::Bool),
            expr: BlockExpr::var("out_n").bin(BlockBinaryOp::Lt, BlockExpr::var("n")),
        },
        BlockStmt::Let {
            name: "k_u64".to_owned(),
            ty: BlockType::scalar(ScalarType::U64),
            expr: BlockExpr::var("k").cast(ScalarType::U64),
        },
        BlockStmt::Let {
            name: "n_u64".to_owned(),
            ty: BlockType::scalar(ScalarType::U64),
            expr: BlockExpr::var("n").cast(ScalarType::U64),
        },
        BlockStmt::Let {
            name: "x_base0".to_owned(),
            ty: BlockType::scalar(ScalarType::U64),
            expr: BlockExpr::var("t_base")
                .cast(ScalarType::U64)
                .bin(BlockBinaryOp::Mul, BlockExpr::var("k_u64")),
        },
        BlockStmt::Let {
            name: "y_off".to_owned(),
            ty: BlockType::scalar(ScalarType::U64),
            expr: BlockExpr::var("t_base")
                .cast(ScalarType::U64)
                .bin(BlockBinaryOp::Mul, BlockExpr::var("n_u64"))
                .bin(
                    BlockBinaryOp::Add,
                    BlockExpr::var("out_n").cast(ScalarType::U64),
                ),
        },
        BlockStmt::Let {
            name: "n_blk_k".to_owned(),
            ty: BlockType::scalar(ScalarType::U32),
            expr: BlockExpr::var("k")
                .bin(BlockBinaryOp::Add, BlockExpr::u32_lit(31))
                .bin(BlockBinaryOp::Shr, BlockExpr::u32_lit(5)),
        },
        BlockStmt::Let {
            name: "blk4_end".to_owned(),
            ty: BlockType::scalar(ScalarType::U32),
            expr: BlockExpr::var("n_blk_k").bin(BlockBinaryOp::BitAnd, BlockExpr::u32_lit(!3u32)),
        },
        BlockStmt::Let {
            name: "blk_off".to_owned(),
            ty: BlockType::scalar(ScalarType::U32),
            expr: lane.clone().bin(BlockBinaryOp::Shr, BlockExpr::u32_lit(3)),
        },
        BlockStmt::Let {
            name: "elem_off".to_owned(),
            ty: BlockType::scalar(ScalarType::U32),
            expr: lane.bin(BlockBinaryOp::Shl, BlockExpr::u32_lit(2)),
        },
        BlockStmt::UniformIf {
            cond: BlockExpr::var("n_tok").bin(BlockBinaryOp::Eq, BlockExpr::u32_lit(1)),
            then_body: single_tok_branch,
            else_body: vec![BlockStmt::UniformIf {
                cond: BlockExpr::var("n_tok").bin(BlockBinaryOp::Eq, BlockExpr::u32_lit(8)),
                then_body: full_tile_branch,
                else_body: partial_tile_branch,
            }],
        },
    ];

    mk_kernel(name, abi, launch, Vec::new(), body)
}

// ============================================================================
// 9. laminar_sparse_kv_attn_sink_nvfp4
// ============================================================================

/// Builds `BlockKernel` for `laminar_sparse_kv_attn_sink_nvfp4`:
/// Shared `K == V` stored in model-native packed block-16 NVFP4 (`kv_q[kv_len, head_dim/2]` u8
/// E2M1 nibbles + `kv_s[kv_len, head_dim/16]` u8 FP8 E4M3 scales), `q[n_tokens, n_heads, head_dim]`,
/// `topk_idxs[n_tokens, max_k]` (`i32`, `-1` or `>= kv_len` skipped), `attn_sink[n_heads]` (`f32`).
/// Stages dequantized KV into disjoint-per-lane `s_kv[1024]` during the Q·K pass so V accumulation
/// requires zero second DRAM reads and zero second dequantization. Supports `head_dim <= 1024`.
///
/// Launch: `grid = [n_heads, n_tokens, 1]`, `block = [128, 1, 1]`.
#[expect(
    clippy::too_many_lines,
    reason = "Encodes packed block-16 NVFP4 sparse shared-KV online-softmax attention with per-head sink in BlockIr."
)]
pub(crate) fn build_sparse_kv_attn_sink_nvfp4(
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
        BlockStmt::Let {
            name: "t".to_owned(),
            ty: BlockType::scalar(ScalarType::U32),
            expr: BlockExpr::Builtin(BlockBuiltin::BlockIdxY),
        },
        BlockStmt::UniformEarlyReturn {
            cond: BlockExpr::var("h")
                .bin(BlockBinaryOp::Ge, BlockExpr::var("n_heads"))
                .bin(
                    BlockBinaryOp::Or,
                    BlockExpr::var("t").bin(BlockBinaryOp::Ge, BlockExpr::var("n_tokens")),
                ),
        },
        BlockStmt::Let {
            name: "q_base".to_owned(),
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
                )
                .bin(
                    BlockBinaryOp::Mul,
                    BlockExpr::var("head_dim").cast(ScalarType::U64),
                ),
        },
        BlockStmt::Let {
            name: "idx_row_base".to_owned(),
            ty: BlockType::scalar(ScalarType::U64),
            expr: BlockExpr::var("t").cast(ScalarType::U64).bin(
                BlockBinaryOp::Mul,
                BlockExpr::var("max_k").cast(ScalarType::U64),
            ),
        },
        BlockStmt::Let {
            name: "half_d".to_owned(),
            ty: BlockType::scalar(ScalarType::U64),
            expr: BlockExpr::var("head_dim")
                .bin(BlockBinaryOp::Shr, BlockExpr::u32_lit(1))
                .cast(ScalarType::U64),
        },
        BlockStmt::Let {
            name: "n_blk16".to_owned(),
            ty: BlockType::scalar(ScalarType::U64),
            expr: BlockExpr::var("head_dim")
                .bin(BlockBinaryOp::Shr, BlockExpr::u32_lit(4))
                .cast(ScalarType::U64),
        },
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
        BlockStmt::Let {
            name: "max_score".to_owned(),
            ty: BlockType::scalar(ScalarType::F32),
            expr: BlockExpr::f32_lit(-1e30),
        },
        BlockStmt::Let {
            name: "sum_exp".to_owned(),
            ty: BlockType::scalar(ScalarType::F32),
            expr: BlockExpr::f32_lit(0.0),
        },
        BlockStmt::Let {
            name: "valid_cnt".to_owned(),
            ty: BlockType::scalar(ScalarType::U32),
            expr: BlockExpr::u32_lit(0),
        },
        BlockStmt::UniformFor {
            var: "j".to_owned(),
            ty: ScalarType::U32,
            start: BlockExpr::u32_lit(0),
            end: BlockExpr::var("max_k"),
            step: ForStep::Add(BlockExpr::u32_lit(1)),
            unroll: None,
            body: vec![
                BlockStmt::Let {
                    name: "raw_idx".to_owned(),
                    ty: BlockType::scalar(ScalarType::I32),
                    expr: BlockExpr::load_global(
                        "topk_idxs",
                        ScalarType::I32,
                        BlockExpr::var("idx_row_base").bin(
                            BlockBinaryOp::Add,
                            BlockExpr::var("j").cast(ScalarType::U64),
                        ),
                    ),
                },
                BlockStmt::UniformIf {
                    cond: BlockExpr::var("raw_idx")
                        .bin(BlockBinaryOp::Ge, BlockExpr::i32_lit(0))
                        .bin(
                            BlockBinaryOp::And,
                            BlockExpr::var("raw_idx")
                                .cast(ScalarType::U32)
                                .bin(BlockBinaryOp::Lt, BlockExpr::var("kv_len")),
                        ),
                    then_body: vec![
                        BlockStmt::Assign {
                            name: "valid_cnt".to_owned(),
                            expr: BlockExpr::var("valid_cnt")
                                .bin(BlockBinaryOp::Add, BlockExpr::u32_lit(1)),
                        },
                        BlockStmt::Let {
                            name: "kv_row".to_owned(),
                            ty: BlockType::scalar(ScalarType::U64),
                            expr: BlockExpr::var("raw_idx")
                                .cast(ScalarType::U32)
                                .cast(ScalarType::U64),
                        },
                        BlockStmt::Let {
                            name: "kv_q_base".to_owned(),
                            ty: BlockType::scalar(ScalarType::U64),
                            expr: BlockExpr::var("kv_row")
                                .bin(BlockBinaryOp::Mul, BlockExpr::var("half_d")),
                        },
                        BlockStmt::Let {
                            name: "kv_s_base".to_owned(),
                            ty: BlockType::scalar(ScalarType::U64),
                            expr: BlockExpr::var("kv_row")
                                .bin(BlockBinaryOp::Mul, BlockExpr::var("n_blk16")),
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
                            body: vec![
                                LaneStmt::Let {
                                    name: "qb".to_owned(),
                                    ty: BlockType::scalar(ScalarType::U32),
                                    expr: BlockExpr::load_global(
                                        "kv_q",
                                        ScalarType::U8,
                                        BlockExpr::var("kv_q_base").bin(
                                            BlockBinaryOp::Add,
                                            BlockExpr::var("d")
                                                .bin(BlockBinaryOp::Shr, BlockExpr::u32_lit(1))
                                                .cast(ScalarType::U64),
                                        ),
                                    )
                                    .cast(ScalarType::U32),
                                },
                                LaneStmt::Let {
                                    name: "nib".to_owned(),
                                    ty: BlockType::scalar(ScalarType::U8),
                                    expr: BlockExpr::select(
                                        BlockExpr::var("d")
                                            .bin(BlockBinaryOp::BitAnd, BlockExpr::u32_lit(1))
                                            .bin(BlockBinaryOp::Eq, BlockExpr::u32_lit(0)),
                                        BlockExpr::var("qb")
                                            .bin(BlockBinaryOp::BitAnd, BlockExpr::u32_lit(0xF)),
                                        BlockExpr::var("qb")
                                            .bin(BlockBinaryOp::Shr, BlockExpr::u32_lit(4)),
                                    )
                                    .cast(ScalarType::U8),
                                },
                                LaneStmt::Let {
                                    name: "sc".to_owned(),
                                    ty: BlockType::scalar(ScalarType::F32),
                                    expr: BlockExpr::load_global(
                                        "kv_s",
                                        ScalarType::U8,
                                        BlockExpr::var("kv_s_base").bin(
                                            BlockBinaryOp::Add,
                                            BlockExpr::var("d")
                                                .bin(BlockBinaryOp::Shr, BlockExpr::u32_lit(4))
                                                .cast(ScalarType::U64),
                                        ),
                                    )
                                    .codec(CodecConvertOp::E4m3ToF32),
                                },
                                LaneStmt::Let {
                                    name: "kv_v".to_owned(),
                                    ty: BlockType::scalar(ScalarType::F32),
                                    expr: BlockExpr::var("nib")
                                        .codec(CodecConvertOp::E2m1NibbleToF32)
                                        .bin(BlockBinaryOp::Mul, BlockExpr::var("sc")),
                                },
                                LaneStmt::Store {
                                    space: MemSpace::Shared,
                                    buf: "s_kv".to_owned(),
                                    elem_ty: ScalarType::F32,
                                    index: BlockExpr::var("d"),
                                    value: BlockExpr::var("kv_v"),
                                    scope: AccessScope::DisjointPerLane,
                                    align: AlignProof::Unaligned,
                                },
                                LaneStmt::Assign {
                                    name: "pdot".to_owned(),
                                    expr: BlockExpr::fma(
                                        load_shared_f32(
                                            "s_q",
                                            BlockExpr::var("d"),
                                            AccessScope::DisjointPerLane,
                                        ),
                                        BlockExpr::var("kv_v"),
                                        BlockExpr::var("pdot"),
                                    ),
                                },
                            ],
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
                            name: "score".to_owned(),
                            ty: BlockType::scalar(ScalarType::F32),
                            expr: BlockExpr::var("dot")
                                .bin(BlockBinaryOp::Mul, BlockExpr::var("softmax_scale")),
                        },
                        BlockStmt::Let {
                            name: "new_max".to_owned(),
                            ty: BlockType::scalar(ScalarType::F32),
                            expr: BlockExpr::var("max_score")
                                .bin(BlockBinaryOp::Max, BlockExpr::var("score")),
                        },
                        BlockStmt::Let {
                            name: "alpha".to_owned(),
                            ty: BlockType::scalar(ScalarType::F32),
                            expr: BlockExpr::var("max_score")
                                .bin(BlockBinaryOp::Sub, BlockExpr::var("new_max"))
                                .unary(BlockUnaryOp::Exp),
                        },
                        BlockStmt::Let {
                            name: "prob".to_owned(),
                            ty: BlockType::scalar(ScalarType::F32),
                            expr: BlockExpr::var("score")
                                .bin(BlockBinaryOp::Sub, BlockExpr::var("new_max"))
                                .unary(BlockUnaryOp::Exp),
                        },
                        BlockStmt::Assign {
                            name: "sum_exp".to_owned(),
                            expr: BlockExpr::fma(
                                BlockExpr::var("sum_exp"),
                                BlockExpr::var("alpha"),
                                BlockExpr::var("prob"),
                            ),
                        },
                        BlockStmt::Assign {
                            name: "max_score".to_owned(),
                            expr: BlockExpr::var("new_max"),
                        },
                        BlockStmt::LaneFor {
                            var: "d".to_owned(),
                            ty: ScalarType::U32,
                            start: tid.clone(),
                            end: BlockExpr::var("head_dim"),
                            step: ForStep::Add(BlockExpr::u32_lit(threads)),
                            unroll: None,
                            body: vec![LaneStmt::Store {
                                space: MemSpace::Shared,
                                buf: "s_acc".to_owned(),
                                elem_ty: ScalarType::F32,
                                index: BlockExpr::var("d"),
                                value: BlockExpr::fma(
                                    BlockExpr::var("prob"),
                                    load_shared_f32(
                                        "s_kv",
                                        BlockExpr::var("d"),
                                        AccessScope::DisjointPerLane,
                                    ),
                                    load_shared_f32(
                                        "s_acc",
                                        BlockExpr::var("d"),
                                        AccessScope::DisjointPerLane,
                                    )
                                    .bin(BlockBinaryOp::Mul, BlockExpr::var("alpha")),
                                ),
                                scope: AccessScope::DisjointPerLane,
                                align: AlignProof::Unaligned,
                            }],
                        },
                    ],
                    else_body: Vec::new(),
                },
            ],
        },
        BlockStmt::Let {
            name: "sink_val".to_owned(),
            ty: BlockType::scalar(ScalarType::F32),
            expr: BlockExpr::load_global(
                "attn_sink",
                ScalarType::F32,
                BlockExpr::var("h").cast(ScalarType::U64),
            ),
        },
        BlockStmt::Let {
            name: "m_final".to_owned(),
            ty: BlockType::scalar(ScalarType::F32),
            expr: BlockExpr::var("max_score").bin(BlockBinaryOp::Max, BlockExpr::var("sink_val")),
        },
        BlockStmt::Let {
            name: "scale_prev".to_owned(),
            ty: BlockType::scalar(ScalarType::F32),
            expr: BlockExpr::var("max_score")
                .bin(BlockBinaryOp::Sub, BlockExpr::var("m_final"))
                .unary(BlockUnaryOp::Exp),
        },
        BlockStmt::Let {
            name: "sink_exp".to_owned(),
            ty: BlockType::scalar(ScalarType::F32),
            expr: BlockExpr::var("sink_val")
                .bin(BlockBinaryOp::Sub, BlockExpr::var("m_final"))
                .unary(BlockUnaryOp::Exp),
        },
        BlockStmt::Let {
            name: "denom".to_owned(),
            ty: BlockType::scalar(ScalarType::F32),
            expr: BlockExpr::fma(
                BlockExpr::var("sum_exp"),
                BlockExpr::var("scale_prev"),
                BlockExpr::var("sink_exp"),
            ),
        },
        BlockStmt::Let {
            name: "inv_denom".to_owned(),
            ty: BlockType::scalar(ScalarType::F32),
            expr: BlockExpr::select(
                BlockExpr::var("valid_cnt").bin(BlockBinaryOp::Gt, BlockExpr::u32_lit(0)),
                BlockExpr::var("scale_prev").bin(BlockBinaryOp::Div, BlockExpr::var("denom")),
                BlockExpr::f32_lit(0.0),
            ),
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
                    .bin(BlockBinaryOp::Mul, BlockExpr::var("inv_denom"))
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
            SharedAlloc::new("s_q", ScalarType::F32, 1024, 0),
            SharedAlloc::new("s_acc", ScalarType::F32, 1024, 1024 * 4),
            SharedAlloc::new("s_kv", ScalarType::F32, 1024, 2048 * 4),
            SharedAlloc::new("s_red", ScalarType::F32, threads as usize, 3072 * 4),
        ],
        body,
    )
}

// ============================================================================
// 10. laminar_quant_pack_nvfp4_b16_bf16
// ============================================================================

/// Builds `BlockKernel` for `laminar_quant_pack_nvfp4_b16_bf16`:
/// Packs `[n_rows, dim]` BF16 rows into model-native block-16 NVFP4 (`dst_q[n_rows, dim/2]` u8
/// E2M1 nibbles + `dst_s[n_rows, dim/16]` u8 FP8 E4M3 scales) with `amax = max(amax, 6 * 2^-9)`
/// (`0.01171875f`) so scales are strictly positive and never divide by zero.
///
/// Launch: `grid = [n_rows, 1, 1]`, `block = [64, 1, 1]`.
#[expect(
    clippy::too_many_lines,
    reason = "Encodes model-native block-16 E2M1 + FP8 E4M3 quantization in BlockIr."
)]
pub(crate) fn build_quant_pack_nvfp4_b16_bf16(
    name: &str,
    abi: KernelAbi,
    launch: LaunchGeometry,
) -> BlockKernel {
    let threads = launch.block_dim[0];
    let tid = BlockExpr::Builtin(BlockBuiltin::ThreadIdxX);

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
            name: "n_blk".to_owned(),
            ty: BlockType::scalar(ScalarType::U32),
            expr: BlockExpr::var("dim").bin(BlockBinaryOp::Shr, BlockExpr::u32_lit(4)),
        },
        BlockStmt::Let {
            name: "src_base".to_owned(),
            ty: BlockType::scalar(ScalarType::U64),
            expr: BlockExpr::var("row").cast(ScalarType::U64).bin(
                BlockBinaryOp::Mul,
                BlockExpr::var("dim").cast(ScalarType::U64),
            ),
        },
        BlockStmt::Let {
            name: "q_base".to_owned(),
            ty: BlockType::scalar(ScalarType::U64),
            expr: BlockExpr::var("row").cast(ScalarType::U64).bin(
                BlockBinaryOp::Mul,
                BlockExpr::var("dim")
                    .bin(BlockBinaryOp::Shr, BlockExpr::u32_lit(1))
                    .cast(ScalarType::U64),
            ),
        },
        BlockStmt::Let {
            name: "s_base".to_owned(),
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
                    expr: BlockExpr::f32_lit(0.011_718_75), // 6.0 * 2^-9
                },
                LaneStmt::Let {
                    name: "blk_src".to_owned(),
                    ty: BlockType::scalar(ScalarType::U64),
                    expr: BlockExpr::var("src_base").bin(
                        BlockBinaryOp::Add,
                        BlockExpr::var("b")
                            .bin(BlockBinaryOp::Shl, BlockExpr::u32_lit(4))
                            .cast(ScalarType::U64),
                    ),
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
                                "src",
                                ScalarType::Bf16,
                                BlockExpr::var("blk_src").bin(
                                    BlockBinaryOp::Add,
                                    BlockExpr::var("j").cast(ScalarType::U64),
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
                    name: "sc_u8".to_owned(),
                    ty: BlockType::scalar(ScalarType::U8),
                    expr: BlockExpr::var("bmax")
                        .bin(BlockBinaryOp::Div, BlockExpr::f32_lit(6.0))
                        .bin(BlockBinaryOp::Min, BlockExpr::f32_lit(448.0))
                        .codec(CodecConvertOp::F32ToE4m3),
                },
                LaneStmt::Store {
                    space: MemSpace::Global,
                    buf: "dst_s".to_owned(),
                    elem_ty: ScalarType::U8,
                    index: BlockExpr::var("s_base").bin(
                        BlockBinaryOp::Add,
                        BlockExpr::var("b").cast(ScalarType::U64),
                    ),
                    value: BlockExpr::var("sc_u8"),
                    scope: AccessScope::DisjointPerLane,
                    align: AlignProof::Unaligned,
                },
                LaneStmt::Let {
                    name: "sc".to_owned(),
                    ty: BlockType::scalar(ScalarType::F32),
                    expr: BlockExpr::var("sc_u8").codec(CodecConvertOp::E4m3ToF32),
                },
                LaneStmt::Let {
                    name: "inv_sc".to_owned(),
                    ty: BlockType::scalar(ScalarType::F32),
                    expr: BlockExpr::select(
                        BlockExpr::var("sc").bin(BlockBinaryOp::Gt, BlockExpr::f32_lit(0.0)),
                        BlockExpr::f32_lit(1.0).bin(BlockBinaryOp::Div, BlockExpr::var("sc")),
                        BlockExpr::f32_lit(0.0),
                    ),
                },
                LaneStmt::Let {
                    name: "blk_q".to_owned(),
                    ty: BlockType::scalar(ScalarType::U64),
                    expr: BlockExpr::var("q_base").bin(
                        BlockBinaryOp::Add,
                        BlockExpr::var("b")
                            .bin(BlockBinaryOp::Shl, BlockExpr::u32_lit(3))
                            .cast(ScalarType::U64),
                    ),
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
                                BlockExpr::var("j").bin(BlockBinaryOp::Shl, BlockExpr::u32_lit(1)),
                            ),
                        },
                        LaneStmt::Let {
                            name: "x1".to_owned(),
                            ty: BlockType::scalar(ScalarType::F32),
                            expr: BlockExpr::load_local(
                                "blk",
                                ScalarType::F32,
                                BlockExpr::var("j")
                                    .bin(BlockBinaryOp::Shl, BlockExpr::u32_lit(1))
                                    .bin(BlockBinaryOp::Add, BlockExpr::u32_lit(1)),
                            ),
                        },
                        LaneStmt::Let {
                            name: "q0".to_owned(),
                            ty: BlockType::scalar(ScalarType::U8),
                            expr: BlockExpr::var("x0")
                                .bin(BlockBinaryOp::Mul, BlockExpr::var("inv_sc"))
                                .codec(CodecConvertOp::F32ToE2m1Nibble),
                        },
                        LaneStmt::Let {
                            name: "q1".to_owned(),
                            ty: BlockType::scalar(ScalarType::U8),
                            expr: BlockExpr::var("x1")
                                .bin(BlockBinaryOp::Mul, BlockExpr::var("inv_sc"))
                                .codec(CodecConvertOp::F32ToE2m1Nibble),
                        },
                        LaneStmt::Store {
                            space: MemSpace::Global,
                            buf: "dst_q".to_owned(),
                            elem_ty: ScalarType::U8,
                            index: BlockExpr::var("blk_q").bin(
                                BlockBinaryOp::Add,
                                BlockExpr::var("j").cast(ScalarType::U64),
                            ),
                            value: BlockExpr::var("q0")
                                .cast(ScalarType::U32)
                                .bin(
                                    BlockBinaryOp::BitOr,
                                    BlockExpr::var("q1")
                                        .cast(ScalarType::U32)
                                        .bin(BlockBinaryOp::Shl, BlockExpr::u32_lit(4)),
                                )
                                .cast(ScalarType::U8),
                            scope: AccessScope::DisjointPerLane,
                            align: AlignProof::Unaligned,
                        },
                    ],
                },
            ],
        },
    ];

    mk_kernel(name, abi, launch, Vec::new(), body)
}
