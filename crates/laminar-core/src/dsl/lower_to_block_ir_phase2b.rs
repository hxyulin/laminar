//! Phase 2B `BlockIr` Builders: SIMT Attention & SIMT TiledGemm.
//!
//! Lowers pure-SIMT Attention and TiledGemm descriptors onto Laminar's 4-pass-verified
//! [`BlockKernel`] IR while leaving Tensor Core / Metal-4 `matmul2d` prefill GEMMs,
//! TC `GqaAttn`/`GqaSplitk` BF16/NVFP4, Vulkan Wave-L1 `uvec2` BF16 `GqaAttn`/`GqaSplitk`,
//! and vectorized `M=1` NVFP4 GEMVs on their dedicated hardware fast paths.
//!
//! Covered families:
//! - **SIMT Attention**:
//!   - All non-NVFP4 `AttentionOp::QkNormKvAppend` (`BF16`/`F16`/`FP8`, `None`/`Weightless`/`Standard`/`OnePlusW`, `None`/`RopeHalfSplit`/`RopeInterleaved`, `SingleSlot`/`BatchedIndirect`)
//!   - `AttentionOp::DflashQkNormKvAppend` (`laminar_dflash_qk_norm_rope_kv_append`)
//!   - `AttentionOp::DsaKvAppend` (`BF16` & `NVFP4`: `ml5_dsa_kv_append`, `ml5_dsa_kv_append_nvfp4`)
//!   - `AttentionOp::DsaIdxKNormAppend` (`ml5_dsa_idx_k_norm_append_int4`)
//!   - Generalized `F16` / `FP8_E4M3` `AttentionOp::GqaAttn` & `AttentionOp::GqaSplitk` (`SingleSlot` & `BatchedIndirect`)
//! - **SIMT TiledGemm**:
//!   - `laminar_gemm_bf16_small_n` (`is_u32_bf16() && bm <= 4 && bn <= 8`)
//!   - Strided-I/O SIMT GEMVs (`is_strided_io() && bm <= 8` across `BF16` / `MXFP8` / `INT8` -> `BF16` / `F32`)

use std::collections::BTreeSet;

use crate::dsl::{
    abi::KernelAbi,
    attention_ir::{AttentionBatchMode, AttentionSpec, OutputGateKind, PosEncKind, QkNormKind},
    block_ir::{
        AlignProof, BlockBinaryOp, BlockBuiltin, BlockExpr, BlockKernel, BlockReduceOp, BlockStmt,
        BlockType, BlockUnaryOp, CodecConvertOp, ForStep, LaneStmt, LaunchGeometry, MemSpace,
        ScalarType, SharedAlloc,
    },
    memory_model::AccessScope,
    schedule::PdlPolicy,
    spec::QuantEncoding,
    tiled_gemm_ir::TiledGemmSpec,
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

fn kv_storage_scalar(enc: QuantEncoding) -> ScalarType {
    match enc {
        QuantEncoding::F16 => ScalarType::F16,
        QuantEncoding::Fp8E4m3 => ScalarType::U8,
        _ => ScalarType::Bf16,
    }
}

fn encode_kv_expr(enc: QuantEncoding, val: BlockExpr) -> BlockExpr {
    match enc {
        QuantEncoding::F16 => val.codec(CodecConvertOp::F32ToF16),
        QuantEncoding::Fp8E4m3 => val.codec(CodecConvertOp::F32ToE4m3),
        _ => val.codec(CodecConvertOp::F32ToBf16),
    }
}

fn decode_kv_expr(enc: QuantEncoding, raw: BlockExpr) -> BlockExpr {
    match enc {
        QuantEncoding::F16 => raw.codec(CodecConvertOp::F16ToF32),
        QuantEncoding::Fp8E4m3 => raw.codec(CodecConvertOp::E4m3ToF32),
        _ => raw.codec(CodecConvertOp::Bf16ToF32),
    }
}

// ============================================================================
// 1. Generalized AttentionOp::QkNormKvAppend (all non-NVFP4 combinations)
// ============================================================================

/// Builds `BlockKernel` for all non-NVFP4 `AttentionOp::QkNormKvAppend` variants
/// (`BF16`/`F16`/`FP8_E4M3`, `None`/`Weightless`/`Standard`/`OnePlusW`,
/// `None`/`RopeHalfSplit`/`RopeInterleaved`, `SingleSlot`/`BatchedIndirect`).
#[expect(
    clippy::too_many_lines,
    reason = "Parameterizes QK-RMSNorm (None/Weightless/Standard/OnePlusW), RoPE (HalfSplit/Interleaved), KV encoding (BF16/F16/FP8), and Single/Batched layouts in one BlockIr builder."
)]
pub(crate) fn build_qk_norm_kv_append_general(
    name: &str,
    abi: KernelAbi,
    launch: LaunchGeometry,
    spec: &AttentionSpec,
) -> BlockKernel {
    let threads = launch.block_dim[0];
    let tid = BlockExpr::Builtin(BlockBuiltin::ThreadIdxX);
    let bdim = BlockExpr::Builtin(BlockBuiltin::BlockDimX);
    let batched = spec.batch_mode == AttentionBatchMode::BatchedIndirect;
    let count_var = if batched { "batch" } else { "n_toks" };
    let kv_scalar = kv_storage_scalar(spec.kv_enc);
    let interleaved = spec.pos_enc == PosEncKind::RopeInterleaved;
    let has_norm = spec.qk_norm != QkNormKind::None;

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

    let pair_i0 = |d_var: &str| -> BlockExpr {
        if interleaved {
            BlockExpr::var(d_var).bin(BlockBinaryOp::Mul, BlockExpr::u32_lit(2))
        } else {
            BlockExpr::var(d_var)
        }
    };
    let pair_i1 = |d_var: &str| -> BlockExpr {
        if interleaved {
            BlockExpr::var(d_var)
                .bin(BlockBinaryOp::Mul, BlockExpr::u32_lit(2))
                .bin(BlockBinaryOp::Add, BlockExpr::u32_lit(1))
        } else {
            BlockExpr::var(d_var).bin(BlockBinaryOp::Add, BlockExpr::var("half_d"))
        }
    };

    let apply_norm_weight = |x_expr: BlockExpr, w_buf: &str, idx_expr: BlockExpr| -> BlockExpr {
        match spec.qk_norm {
            QkNormKind::None | QkNormKind::Weightless => x_expr,
            QkNormKind::Standard => x_expr.bin(
                BlockBinaryOp::Mul,
                BlockExpr::load_global(w_buf, ScalarType::Bf16, idx_expr.cast(ScalarType::U64))
                    .codec(CodecConvertOp::Bf16ToF32),
            ),
            QkNormKind::OnePlusW => x_expr.bin(
                BlockBinaryOp::Mul,
                BlockExpr::f32_lit(1.0).bin(
                    BlockBinaryOp::Add,
                    BlockExpr::load_global(w_buf, ScalarType::Bf16, idx_expr.cast(ScalarType::U64))
                        .codec(CodecConvertOp::Bf16ToF32),
                ),
            ),
        }
    };

    // Q branch statements
    let mut q_branch = vec![BlockStmt::Let {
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
    }];

    if has_norm {
        q_branch.extend([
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
                            BlockExpr::var("q_off")
                                .bin(BlockBinaryOp::Add, pair_i0("dq").cast(ScalarType::U64)),
                        )
                        .codec(CodecConvertOp::Bf16ToF32),
                    },
                    LaneStmt::Let {
                        name: "v1".to_owned(),
                        ty: BlockType::scalar(ScalarType::F32),
                        expr: BlockExpr::load_global(
                            "q",
                            ScalarType::Bf16,
                            BlockExpr::var("q_off")
                                .bin(BlockBinaryOp::Add, pair_i1("dq").cast(ScalarType::U64)),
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
        ]);
    }

    let q_x0_base = BlockExpr::load_global(
        "q",
        ScalarType::Bf16,
        BlockExpr::var("q_off").bin(BlockBinaryOp::Add, pair_i0("dq2").cast(ScalarType::U64)),
    )
    .codec(CodecConvertOp::Bf16ToF32);
    let q_x1_base = BlockExpr::load_global(
        "q",
        ScalarType::Bf16,
        BlockExpr::var("q_off").bin(BlockBinaryOp::Add, pair_i1("dq2").cast(ScalarType::U64)),
    )
    .codec(CodecConvertOp::Bf16ToF32);
    let q_x0_expr = if has_norm {
        apply_norm_weight(
            q_x0_base.bin(BlockBinaryOp::Mul, BlockExpr::var("inv_q")),
            "q_norm_w",
            pair_i0("dq2"),
        )
    } else {
        q_x0_base
    };
    let q_x1_expr = if has_norm {
        apply_norm_weight(
            q_x1_base.bin(BlockBinaryOp::Mul, BlockExpr::var("inv_q")),
            "q_norm_w",
            pair_i1("dq2"),
        )
    } else {
        q_x1_base
    };

    q_branch.push(BlockStmt::LaneFor {
        var: "dq2".to_owned(),
        ty: ScalarType::U32,
        start: tid.clone(),
        end: BlockExpr::var("half_d"),
        step: ForStep::Add(bdim.clone()),
        unroll: None,
        body: vec![
            LaneStmt::Let {
                name: "x0".to_owned(),
                ty: BlockType::scalar(ScalarType::F32),
                expr: q_x0_expr,
            },
            LaneStmt::Let {
                name: "x1".to_owned(),
                ty: BlockType::scalar(ScalarType::F32),
                expr: q_x1_expr,
            },
            LaneStmt::If {
                cond: BlockExpr::var("use_rope").bin(BlockBinaryOp::Ne, BlockExpr::u32_lit(0)),
                then_body: vec![
                    LaneStmt::Let {
                        name: "freq".to_owned(),
                        ty: BlockType::scalar(ScalarType::F32),
                        expr: BlockExpr::var("pos").cast(ScalarType::F32).bin(
                            BlockBinaryOp::Mul,
                            BlockExpr::var("rope_theta").bin(
                                BlockBinaryOp::Pow,
                                BlockExpr::var("dq2")
                                    .bin(BlockBinaryOp::Mul, BlockExpr::u32_lit(2))
                                    .cast(ScalarType::F32)
                                    .unary(BlockUnaryOp::Neg)
                                    .bin(
                                        BlockBinaryOp::Div,
                                        BlockExpr::var("head_dim").cast(ScalarType::F32),
                                    ),
                            ),
                        ),
                    },
                    LaneStmt::Let {
                        name: "cs".to_owned(),
                        ty: BlockType::scalar(ScalarType::F32),
                        expr: BlockExpr::var("freq").unary(BlockUnaryOp::Cos),
                    },
                    LaneStmt::Let {
                        name: "sn".to_owned(),
                        ty: BlockType::scalar(ScalarType::F32),
                        expr: BlockExpr::var("freq").unary(BlockUnaryOp::Sin),
                    },
                    LaneStmt::Let {
                        name: "r0".to_owned(),
                        ty: BlockType::scalar(ScalarType::F32),
                        expr: BlockExpr::var("x0")
                            .bin(BlockBinaryOp::Mul, BlockExpr::var("cs"))
                            .bin(
                                BlockBinaryOp::Sub,
                                BlockExpr::var("x1").bin(BlockBinaryOp::Mul, BlockExpr::var("sn")),
                            ),
                    },
                    LaneStmt::Let {
                        name: "r1".to_owned(),
                        ty: BlockType::scalar(ScalarType::F32),
                        expr: BlockExpr::var("x1")
                            .bin(BlockBinaryOp::Mul, BlockExpr::var("cs"))
                            .bin(
                                BlockBinaryOp::Add,
                                BlockExpr::var("x0").bin(BlockBinaryOp::Mul, BlockExpr::var("sn")),
                            ),
                    },
                    LaneStmt::Assign {
                        name: "x0".to_owned(),
                        expr: BlockExpr::var("r0"),
                    },
                    LaneStmt::Assign {
                        name: "x1".to_owned(),
                        expr: BlockExpr::var("r1"),
                    },
                ],
                else_body: Vec::new(),
            },
            LaneStmt::Store {
                space: MemSpace::Global,
                buf: "q".to_owned(),
                elem_ty: ScalarType::Bf16,
                index: BlockExpr::var("q_off")
                    .bin(BlockBinaryOp::Add, pair_i0("dq2").cast(ScalarType::U64)),
                value: BlockExpr::var("x0").codec(CodecConvertOp::F32ToBf16),
                scope: AccessScope::CrossWarp,
                align: AlignProof::Unaligned,
            },
            LaneStmt::Store {
                space: MemSpace::Global,
                buf: "q".to_owned(),
                elem_ty: ScalarType::Bf16,
                index: BlockExpr::var("q_off")
                    .bin(BlockBinaryOp::Add, pair_i1("dq2").cast(ScalarType::U64)),
                value: BlockExpr::var("x1").codec(CodecConvertOp::F32ToBf16),
                scope: AccessScope::CrossWarp,
                align: AlignProof::Unaligned,
            },
        ],
    });

    // K/V branch statements
    let mut kv_branch = vec![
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
    ];

    if has_norm {
        kv_branch.extend([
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
                            BlockExpr::var("k_off")
                                .bin(BlockBinaryOp::Add, pair_i0("dk").cast(ScalarType::U64)),
                        )
                        .codec(CodecConvertOp::Bf16ToF32),
                    },
                    LaneStmt::Let {
                        name: "kv1".to_owned(),
                        ty: BlockType::scalar(ScalarType::F32),
                        expr: BlockExpr::load_global(
                            "k",
                            ScalarType::Bf16,
                            BlockExpr::var("k_off")
                                .bin(BlockBinaryOp::Add, pair_i1("dk").cast(ScalarType::U64)),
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
        ]);
    }

    let k_x0_base = BlockExpr::load_global(
        "k",
        ScalarType::Bf16,
        BlockExpr::var("k_off").bin(BlockBinaryOp::Add, pair_i0("dk2").cast(ScalarType::U64)),
    )
    .codec(CodecConvertOp::Bf16ToF32);
    let k_x1_base = BlockExpr::load_global(
        "k",
        ScalarType::Bf16,
        BlockExpr::var("k_off").bin(BlockBinaryOp::Add, pair_i1("dk2").cast(ScalarType::U64)),
    )
    .codec(CodecConvertOp::Bf16ToF32);
    let k_x0_expr = if has_norm {
        apply_norm_weight(
            k_x0_base.bin(BlockBinaryOp::Mul, BlockExpr::var("inv_k")),
            "k_norm_w",
            pair_i0("dk2"),
        )
    } else {
        k_x0_base
    };
    let k_x1_expr = if has_norm {
        apply_norm_weight(
            k_x1_base.bin(BlockBinaryOp::Mul, BlockExpr::var("inv_k")),
            "k_norm_w",
            pair_i1("dk2"),
        )
    } else {
        k_x1_base
    };

    let v0_load = BlockExpr::load_global(
        "v",
        ScalarType::Bf16,
        BlockExpr::var("k_off").bin(BlockBinaryOp::Add, pair_i0("dk2").cast(ScalarType::U64)),
    );
    let v1_load = BlockExpr::load_global(
        "v",
        ScalarType::Bf16,
        BlockExpr::var("k_off").bin(BlockBinaryOp::Add, pair_i1("dk2").cast(ScalarType::U64)),
    );
    let kv_v0_val = if spec.kv_enc == QuantEncoding::Bf16 {
        v0_load
    } else {
        encode_kv_expr(spec.kv_enc, v0_load.codec(CodecConvertOp::Bf16ToF32))
    };
    let kv_v1_val = if spec.kv_enc == QuantEncoding::Bf16 {
        v1_load
    } else {
        encode_kv_expr(spec.kv_enc, v1_load.codec(CodecConvertOp::Bf16ToF32))
    };

    kv_branch.push(BlockStmt::LaneFor {
        var: "dk2".to_owned(),
        ty: ScalarType::U32,
        start: tid,
        end: BlockExpr::var("half_d"),
        step: ForStep::Add(bdim),
        unroll: None,
        body: vec![
            LaneStmt::Let {
                name: "x0".to_owned(),
                ty: BlockType::scalar(ScalarType::F32),
                expr: k_x0_expr,
            },
            LaneStmt::Let {
                name: "x1".to_owned(),
                ty: BlockType::scalar(ScalarType::F32),
                expr: k_x1_expr,
            },
            LaneStmt::If {
                cond: BlockExpr::var("use_rope").bin(BlockBinaryOp::Ne, BlockExpr::u32_lit(0)),
                then_body: vec![
                    LaneStmt::Let {
                        name: "freq".to_owned(),
                        ty: BlockType::scalar(ScalarType::F32),
                        expr: BlockExpr::var("pos").cast(ScalarType::F32).bin(
                            BlockBinaryOp::Mul,
                            BlockExpr::var("rope_theta").bin(
                                BlockBinaryOp::Pow,
                                BlockExpr::var("dk2")
                                    .bin(BlockBinaryOp::Mul, BlockExpr::u32_lit(2))
                                    .cast(ScalarType::F32)
                                    .unary(BlockUnaryOp::Neg)
                                    .bin(
                                        BlockBinaryOp::Div,
                                        BlockExpr::var("head_dim").cast(ScalarType::F32),
                                    ),
                            ),
                        ),
                    },
                    LaneStmt::Let {
                        name: "cs".to_owned(),
                        ty: BlockType::scalar(ScalarType::F32),
                        expr: BlockExpr::var("freq").unary(BlockUnaryOp::Cos),
                    },
                    LaneStmt::Let {
                        name: "sn".to_owned(),
                        ty: BlockType::scalar(ScalarType::F32),
                        expr: BlockExpr::var("freq").unary(BlockUnaryOp::Sin),
                    },
                    LaneStmt::Let {
                        name: "r0".to_owned(),
                        ty: BlockType::scalar(ScalarType::F32),
                        expr: BlockExpr::var("x0")
                            .bin(BlockBinaryOp::Mul, BlockExpr::var("cs"))
                            .bin(
                                BlockBinaryOp::Sub,
                                BlockExpr::var("x1").bin(BlockBinaryOp::Mul, BlockExpr::var("sn")),
                            ),
                    },
                    LaneStmt::Let {
                        name: "r1".to_owned(),
                        ty: BlockType::scalar(ScalarType::F32),
                        expr: BlockExpr::var("x1")
                            .bin(BlockBinaryOp::Mul, BlockExpr::var("cs"))
                            .bin(
                                BlockBinaryOp::Add,
                                BlockExpr::var("x0").bin(BlockBinaryOp::Mul, BlockExpr::var("sn")),
                            ),
                    },
                    LaneStmt::Assign {
                        name: "x0".to_owned(),
                        expr: BlockExpr::var("r0"),
                    },
                    LaneStmt::Assign {
                        name: "x1".to_owned(),
                        expr: BlockExpr::var("r1"),
                    },
                ],
                else_body: Vec::new(),
            },
            LaneStmt::Store {
                space: MemSpace::Global,
                buf: "k".to_owned(),
                elem_ty: ScalarType::Bf16,
                index: BlockExpr::var("k_off")
                    .bin(BlockBinaryOp::Add, pair_i0("dk2").cast(ScalarType::U64)),
                value: BlockExpr::var("x0").codec(CodecConvertOp::F32ToBf16),
                scope: AccessScope::CrossWarp,
                align: AlignProof::Unaligned,
            },
            LaneStmt::Store {
                space: MemSpace::Global,
                buf: "k".to_owned(),
                elem_ty: ScalarType::Bf16,
                index: BlockExpr::var("k_off")
                    .bin(BlockBinaryOp::Add, pair_i1("dk2").cast(ScalarType::U64)),
                value: BlockExpr::var("x1").codec(CodecConvertOp::F32ToBf16),
                scope: AccessScope::CrossWarp,
                align: AlignProof::Unaligned,
            },
            LaneStmt::Store {
                space: MemSpace::Global,
                buf: "kv_k".to_owned(),
                elem_ty: kv_scalar,
                index: BlockExpr::var("dst_off")
                    .bin(BlockBinaryOp::Add, pair_i0("dk2").cast(ScalarType::U64)),
                value: encode_kv_expr(spec.kv_enc, BlockExpr::var("x0")),
                scope: AccessScope::CrossWarp,
                align: AlignProof::Unaligned,
            },
            LaneStmt::Store {
                space: MemSpace::Global,
                buf: "kv_k".to_owned(),
                elem_ty: kv_scalar,
                index: BlockExpr::var("dst_off")
                    .bin(BlockBinaryOp::Add, pair_i1("dk2").cast(ScalarType::U64)),
                value: encode_kv_expr(spec.kv_enc, BlockExpr::var("x1")),
                scope: AccessScope::CrossWarp,
                align: AlignProof::Unaligned,
            },
            LaneStmt::Store {
                space: MemSpace::Global,
                buf: "kv_v".to_owned(),
                elem_ty: kv_scalar,
                index: BlockExpr::var("dst_off")
                    .bin(BlockBinaryOp::Add, pair_i0("dk2").cast(ScalarType::U64)),
                value: kv_v0_val,
                scope: AccessScope::CrossWarp,
                align: AlignProof::Unaligned,
            },
            LaneStmt::Store {
                space: MemSpace::Global,
                buf: "kv_v".to_owned(),
                elem_ty: kv_scalar,
                index: BlockExpr::var("dst_off")
                    .bin(BlockBinaryOp::Add, pair_i1("dk2").cast(ScalarType::U64)),
                value: kv_v1_val,
                scope: AccessScope::CrossWarp,
                align: AlignProof::Unaligned,
            },
        ],
    });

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
            then_body: q_branch,
            else_body: kv_branch,
        },
    ];

    let shared = if has_norm {
        vec![SharedAlloc::new(
            "s_red",
            ScalarType::F32,
            threads as usize,
            0,
        )]
    } else {
        Vec::new()
    };

    mk_kernel(name, abi, launch, shared, body)
}

// ============================================================================
// 2. AttentionOp::DflashQkNormKvAppend (laminar_dflash_qk_norm_rope_kv_append)
// ============================================================================

/// Builds `BlockKernel` for `laminar_dflash_qk_norm_rope_kv_append`.
#[expect(
    clippy::too_many_lines,
    reason = "Encodes DFlash-2 weighted QK-RMSNorm + half-split RoPE + optional SWA ring KV append in BlockIr."
)]
pub(crate) fn build_dflash_qk_norm_kv_append(
    name: &str,
    abi: KernelAbi,
    launch: LaunchGeometry,
) -> BlockKernel {
    let threads = launch.block_dim[0];
    let tid = BlockExpr::Builtin(BlockBuiltin::ThreadIdxX);
    let bdim = BlockExpr::Builtin(BlockBuiltin::BlockDimX);

    let freq_expr = |d_var: &str| {
        BlockExpr::var("pos").cast(ScalarType::F32).bin(
            BlockBinaryOp::Mul,
            BlockExpr::var("rope_theta").bin(
                BlockBinaryOp::Pow,
                BlockExpr::var(d_var)
                    .bin(BlockBinaryOp::Mul, BlockExpr::u32_lit(2))
                    .cast(ScalarType::F32)
                    .unary(BlockUnaryOp::Neg)
                    .bin(
                        BlockBinaryOp::Div,
                        BlockExpr::var("head_dim").cast(ScalarType::F32),
                    ),
            ),
        )
    };

    let body = vec![
        BlockStmt::Let {
            name: "h_idx".to_owned(),
            ty: BlockType::scalar(ScalarType::U32),
            expr: BlockExpr::Builtin(BlockBuiltin::BlockIdxX),
        },
        BlockStmt::Let {
            name: "t".to_owned(),
            ty: BlockType::scalar(ScalarType::U32),
            expr: BlockExpr::Builtin(BlockBuiltin::BlockIdxY),
        },
        BlockStmt::UniformEarlyReturn {
            cond: BlockExpr::var("t").bin(BlockBinaryOp::Ge, BlockExpr::var("n_toks")),
        },
        BlockStmt::Let {
            name: "is_q".to_owned(),
            ty: BlockType::scalar(ScalarType::Bool),
            expr: BlockExpr::var("do_q")
                .bin(BlockBinaryOp::Ne, BlockExpr::u32_lit(0))
                .bin(
                    BlockBinaryOp::And,
                    BlockExpr::var("h_idx").bin(BlockBinaryOp::Lt, BlockExpr::var("n_q")),
                ),
        },
        BlockStmt::Let {
            name: "max_h".to_owned(),
            ty: BlockType::scalar(ScalarType::U32),
            expr: BlockExpr::select(
                BlockExpr::var("do_q").bin(BlockBinaryOp::Ne, BlockExpr::u32_lit(0)),
                BlockExpr::var("n_q").bin(BlockBinaryOp::Add, BlockExpr::var("n_kv")),
                BlockExpr::var("n_kv"),
            ),
        },
        BlockStmt::UniformEarlyReturn {
            cond: BlockExpr::var("h_idx").bin(BlockBinaryOp::Ge, BlockExpr::var("max_h")),
        },
        BlockStmt::Let {
            name: "half_d".to_owned(),
            ty: BlockType::scalar(ScalarType::U32),
            expr: BlockExpr::var("head_dim").bin(BlockBinaryOp::Shr, BlockExpr::u32_lit(1)),
        },
        BlockStmt::Let {
            name: "pos".to_owned(),
            ty: BlockType::scalar(ScalarType::U32),
            expr: BlockExpr::var("pos0").bin(BlockBinaryOp::Add, BlockExpr::var("t")),
        },
        BlockStmt::UniformIf {
            cond: BlockExpr::var("is_q"),
            then_body: vec![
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
                    body: vec![
                        LaneStmt::Let {
                            name: "x0".to_owned(),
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
                            .bin(BlockBinaryOp::Mul, BlockExpr::var("inv_q"))
                            .bin(
                                BlockBinaryOp::Mul,
                                BlockExpr::load_global(
                                    "q_norm_w",
                                    ScalarType::Bf16,
                                    BlockExpr::var("dq2").cast(ScalarType::U64),
                                )
                                .codec(CodecConvertOp::Bf16ToF32),
                            ),
                        },
                        LaneStmt::Let {
                            name: "x1".to_owned(),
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
                            .bin(BlockBinaryOp::Mul, BlockExpr::var("inv_q"))
                            .bin(
                                BlockBinaryOp::Mul,
                                BlockExpr::load_global(
                                    "q_norm_w",
                                    ScalarType::Bf16,
                                    BlockExpr::var("dq2")
                                        .bin(BlockBinaryOp::Add, BlockExpr::var("half_d"))
                                        .cast(ScalarType::U64),
                                )
                                .codec(CodecConvertOp::Bf16ToF32),
                            ),
                        },
                        LaneStmt::Let {
                            name: "freq".to_owned(),
                            ty: BlockType::scalar(ScalarType::F32),
                            expr: freq_expr("dq2"),
                        },
                        LaneStmt::Let {
                            name: "cs".to_owned(),
                            ty: BlockType::scalar(ScalarType::F32),
                            expr: BlockExpr::var("freq").unary(BlockUnaryOp::Cos),
                        },
                        LaneStmt::Let {
                            name: "sn".to_owned(),
                            ty: BlockType::scalar(ScalarType::F32),
                            expr: BlockExpr::var("freq").unary(BlockUnaryOp::Sin),
                        },
                        LaneStmt::Store {
                            space: MemSpace::Global,
                            buf: "q".to_owned(),
                            elem_ty: ScalarType::Bf16,
                            index: BlockExpr::var("q_off").bin(
                                BlockBinaryOp::Add,
                                BlockExpr::var("dq2").cast(ScalarType::U64),
                            ),
                            value: BlockExpr::var("x0")
                                .bin(BlockBinaryOp::Mul, BlockExpr::var("cs"))
                                .bin(
                                    BlockBinaryOp::Sub,
                                    BlockExpr::var("x1")
                                        .bin(BlockBinaryOp::Mul, BlockExpr::var("sn")),
                                )
                                .codec(CodecConvertOp::F32ToBf16),
                            scope: AccessScope::CrossWarp,
                            align: AlignProof::Unaligned,
                        },
                        LaneStmt::Store {
                            space: MemSpace::Global,
                            buf: "q".to_owned(),
                            elem_ty: ScalarType::Bf16,
                            index: BlockExpr::var("q_off").bin(
                                BlockBinaryOp::Add,
                                BlockExpr::var("dq2")
                                    .bin(BlockBinaryOp::Add, BlockExpr::var("half_d"))
                                    .cast(ScalarType::U64),
                            ),
                            value: BlockExpr::var("x1")
                                .bin(BlockBinaryOp::Mul, BlockExpr::var("cs"))
                                .bin(
                                    BlockBinaryOp::Add,
                                    BlockExpr::var("x0")
                                        .bin(BlockBinaryOp::Mul, BlockExpr::var("sn")),
                                )
                                .codec(CodecConvertOp::F32ToBf16),
                            scope: AccessScope::CrossWarp,
                            align: AlignProof::Unaligned,
                        },
                    ],
                },
            ],
            else_body: vec![
                BlockStmt::Let {
                    name: "h_kv".to_owned(),
                    ty: BlockType::scalar(ScalarType::U32),
                    expr: BlockExpr::select(
                        BlockExpr::var("do_q").bin(BlockBinaryOp::Ne, BlockExpr::u32_lit(0)),
                        BlockExpr::var("h_idx").bin(BlockBinaryOp::Sub, BlockExpr::var("n_q")),
                        BlockExpr::var("h_idx"),
                    ),
                },
                BlockStmt::Let {
                    name: "k_off".to_owned(),
                    ty: BlockType::scalar(ScalarType::U64),
                    expr: BlockExpr::var("t")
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
                        BlockExpr::var("kv_cap").bin(BlockBinaryOp::Gt, BlockExpr::u32_lit(0)),
                        BlockExpr::var("pos").bin(BlockBinaryOp::Rem, BlockExpr::var("kv_cap")),
                        BlockExpr::var("pos"),
                    ),
                },
                BlockStmt::Let {
                    name: "dst_off".to_owned(),
                    ty: BlockType::scalar(ScalarType::U64),
                    expr: BlockExpr::var("slot")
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
                    body: vec![
                        LaneStmt::Let {
                            name: "x0".to_owned(),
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
                            .bin(BlockBinaryOp::Mul, BlockExpr::var("inv_k"))
                            .bin(
                                BlockBinaryOp::Mul,
                                BlockExpr::load_global(
                                    "k_norm_w",
                                    ScalarType::Bf16,
                                    BlockExpr::var("dk2").cast(ScalarType::U64),
                                )
                                .codec(CodecConvertOp::Bf16ToF32),
                            ),
                        },
                        LaneStmt::Let {
                            name: "x1".to_owned(),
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
                            .bin(BlockBinaryOp::Mul, BlockExpr::var("inv_k"))
                            .bin(
                                BlockBinaryOp::Mul,
                                BlockExpr::load_global(
                                    "k_norm_w",
                                    ScalarType::Bf16,
                                    BlockExpr::var("dk2")
                                        .bin(BlockBinaryOp::Add, BlockExpr::var("half_d"))
                                        .cast(ScalarType::U64),
                                )
                                .codec(CodecConvertOp::Bf16ToF32),
                            ),
                        },
                        LaneStmt::Let {
                            name: "freq".to_owned(),
                            ty: BlockType::scalar(ScalarType::F32),
                            expr: freq_expr("dk2"),
                        },
                        LaneStmt::Let {
                            name: "cs".to_owned(),
                            ty: BlockType::scalar(ScalarType::F32),
                            expr: BlockExpr::var("freq").unary(BlockUnaryOp::Cos),
                        },
                        LaneStmt::Let {
                            name: "sn".to_owned(),
                            ty: BlockType::scalar(ScalarType::F32),
                            expr: BlockExpr::var("freq").unary(BlockUnaryOp::Sin),
                        },
                        LaneStmt::Let {
                            name: "b0".to_owned(),
                            ty: BlockType::scalar(ScalarType::Bf16),
                            expr: BlockExpr::var("x0")
                                .bin(BlockBinaryOp::Mul, BlockExpr::var("cs"))
                                .bin(
                                    BlockBinaryOp::Sub,
                                    BlockExpr::var("x1")
                                        .bin(BlockBinaryOp::Mul, BlockExpr::var("sn")),
                                )
                                .codec(CodecConvertOp::F32ToBf16),
                        },
                        LaneStmt::Let {
                            name: "b1".to_owned(),
                            ty: BlockType::scalar(ScalarType::Bf16),
                            expr: BlockExpr::var("x1")
                                .bin(BlockBinaryOp::Mul, BlockExpr::var("cs"))
                                .bin(
                                    BlockBinaryOp::Add,
                                    BlockExpr::var("x0")
                                        .bin(BlockBinaryOp::Mul, BlockExpr::var("sn")),
                                )
                                .codec(CodecConvertOp::F32ToBf16),
                        },
                        LaneStmt::Store {
                            space: MemSpace::Global,
                            buf: "k".to_owned(),
                            elem_ty: ScalarType::Bf16,
                            index: BlockExpr::var("k_off").bin(
                                BlockBinaryOp::Add,
                                BlockExpr::var("dk2").cast(ScalarType::U64),
                            ),
                            value: BlockExpr::var("b0"),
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
                            value: BlockExpr::var("b1"),
                            scope: AccessScope::CrossWarp,
                            align: AlignProof::Unaligned,
                        },
                        LaneStmt::If {
                            cond: BlockExpr::var("write_kv")
                                .bin(BlockBinaryOp::Ne, BlockExpr::u32_lit(0)),
                            then_body: vec![
                                LaneStmt::Store {
                                    space: MemSpace::Global,
                                    buf: "kv_k".to_owned(),
                                    elem_ty: ScalarType::Bf16,
                                    index: BlockExpr::var("dst_off").bin(
                                        BlockBinaryOp::Add,
                                        BlockExpr::var("dk2").cast(ScalarType::U64),
                                    ),
                                    value: BlockExpr::var("b0"),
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
                                    value: BlockExpr::var("b1"),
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
                            ],
                            else_body: Vec::new(),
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
// 3. AttentionOp::DsaKvAppend (BF16 & NVFP4: ml5_dsa_kv_append{,_nvfp4})
// ============================================================================

/// Builds `BlockKernel` for `AttentionOp::DsaKvAppend` (`BF16` or `NVFP4`).
#[expect(
    clippy::too_many_lines,
    reason = "Handles both BF16 strided copy and NVFP4 block-16 F16-scale quantize+pack for DSA KV append."
)]
pub(crate) fn build_dsa_kv_append(
    name: &str,
    abi: KernelAbi,
    launch: LaunchGeometry,
    kv_enc: QuantEncoding,
) -> BlockKernel {
    if kv_enc != QuantEncoding::Nvfp4 {
        let kv_scalar = kv_storage_scalar(kv_enc);
        let body = vec![
            BlockStmt::Let {
                name: "t".to_owned(),
                ty: BlockType::scalar(ScalarType::U32),
                expr: BlockExpr::Builtin(BlockBuiltin::BlockIdxY),
            },
            BlockStmt::UniformEarlyReturn {
                cond: BlockExpr::var("t").bin(BlockBinaryOp::Ge, BlockExpr::var("num_tokens")),
            },
            BlockStmt::Let {
                name: "d".to_owned(),
                ty: BlockType::scalar(ScalarType::U32),
                expr: BlockExpr::Builtin(BlockBuiltin::BlockIdxX)
                    .bin(
                        BlockBinaryOp::Mul,
                        BlockExpr::Builtin(BlockBuiltin::BlockDimX),
                    )
                    .bin(
                        BlockBinaryOp::Add,
                        BlockExpr::Builtin(BlockBuiltin::ThreadIdxX),
                    ),
            },
            BlockStmt::LanePredicated {
                cond: BlockExpr::var("d").bin(BlockBinaryOp::Lt, BlockExpr::var("head_dim")),
                body: vec![
                    LaneStmt::Let {
                        name: "src".to_owned(),
                        ty: BlockType::scalar(ScalarType::U64),
                        expr: BlockExpr::var("t").cast(ScalarType::U64).bin(
                            BlockBinaryOp::Mul,
                            BlockExpr::var("qkv_stride").cast(ScalarType::U64),
                        ),
                    },
                    LaneStmt::Let {
                        name: "dst".to_owned(),
                        ty: BlockType::scalar(ScalarType::U64),
                        expr: BlockExpr::var("start_pos")
                            .bin(BlockBinaryOp::Add, BlockExpr::var("t"))
                            .cast(ScalarType::U64)
                            .bin(
                                BlockBinaryOp::Mul,
                                BlockExpr::var("head_dim").cast(ScalarType::U64),
                            )
                            .bin(
                                BlockBinaryOp::Add,
                                BlockExpr::var("d").cast(ScalarType::U64),
                            ),
                    },
                    LaneStmt::Store {
                        space: MemSpace::Global,
                        buf: "k_cache".to_owned(),
                        elem_ty: kv_scalar,
                        index: BlockExpr::var("dst"),
                        value: BlockExpr::load_global(
                            "qkv",
                            ScalarType::Bf16,
                            BlockExpr::var("src")
                                .bin(
                                    BlockBinaryOp::Add,
                                    BlockExpr::var("k_offset").cast(ScalarType::U64),
                                )
                                .bin(
                                    BlockBinaryOp::Add,
                                    BlockExpr::var("d").cast(ScalarType::U64),
                                ),
                        ),
                        scope: AccessScope::CrossWarp,
                        align: AlignProof::Unaligned,
                    },
                    LaneStmt::Store {
                        space: MemSpace::Global,
                        buf: "v_cache".to_owned(),
                        elem_ty: kv_scalar,
                        index: BlockExpr::var("dst"),
                        value: BlockExpr::load_global(
                            "qkv",
                            ScalarType::Bf16,
                            BlockExpr::var("src")
                                .bin(
                                    BlockBinaryOp::Add,
                                    BlockExpr::var("v_offset").cast(ScalarType::U64),
                                )
                                .bin(
                                    BlockBinaryOp::Add,
                                    BlockExpr::var("d").cast(ScalarType::U64),
                                ),
                        ),
                        scope: AccessScope::CrossWarp,
                        align: AlignProof::Unaligned,
                    },
                ],
            },
        ];
        return mk_kernel(name, abi, launch, Vec::new(), body);
    }

    // NVFP4 block-16 quantize + F16 scale (32 lanes x 8 elems = 256 head_dim).
    let lane = BlockExpr::Builtin(BlockBuiltin::LaneId);
    let make_store_branch = |q_buf: &str, s_buf: &str| -> Vec<BlockStmt> {
        vec![
            BlockStmt::LaneFor {
                var: "j".to_owned(),
                ty: ScalarType::U32,
                start: BlockExpr::u32_lit(0),
                end: BlockExpr::u32_lit(4),
                step: ForStep::Add(BlockExpr::u32_lit(1)),
                unroll: Some(4),
                body: vec![
                    LaneStmt::Let {
                        name: "v_lo".to_owned(),
                        ty: BlockType::scalar(ScalarType::F32),
                        expr: BlockExpr::Load {
                            space: MemSpace::Register,
                            buf: "vals".to_owned(),
                            elem_ty: ScalarType::F32,
                            index: Box::new(
                                BlockExpr::var("j").bin(BlockBinaryOp::Mul, BlockExpr::u32_lit(2)),
                            ),
                            scope: AccessScope::DisjointPerLane,
                            align: AlignProof::Unaligned,
                        },
                    },
                    LaneStmt::Let {
                        name: "v_hi".to_owned(),
                        ty: BlockType::scalar(ScalarType::F32),
                        expr: BlockExpr::Load {
                            space: MemSpace::Register,
                            buf: "vals".to_owned(),
                            elem_ty: ScalarType::F32,
                            index: Box::new(
                                BlockExpr::var("j")
                                    .bin(BlockBinaryOp::Mul, BlockExpr::u32_lit(2))
                                    .bin(BlockBinaryOp::Add, BlockExpr::u32_lit(1)),
                            ),
                            scope: AccessScope::DisjointPerLane,
                            align: AlignProof::Unaligned,
                        },
                    },
                    LaneStmt::Let {
                        name: "n_lo".to_owned(),
                        ty: BlockType::scalar(ScalarType::U32),
                        expr: BlockExpr::var("v_lo")
                            .bin(BlockBinaryOp::Mul, BlockExpr::var("inv_sc"))
                            .codec(CodecConvertOp::F32ToE2m1Nibble),
                    },
                    LaneStmt::Let {
                        name: "n_hi".to_owned(),
                        ty: BlockType::scalar(ScalarType::U32),
                        expr: BlockExpr::var("v_hi")
                            .bin(BlockBinaryOp::Mul, BlockExpr::var("inv_sc"))
                            .codec(CodecConvertOp::F32ToE2m1Nibble),
                    },
                    LaneStmt::Store {
                        space: MemSpace::Global,
                        buf: q_buf.to_owned(),
                        elem_ty: ScalarType::U8,
                        index: BlockExpr::var("pos")
                            .bin(BlockBinaryOp::Mul, BlockExpr::u64_lit(128))
                            .bin(
                                BlockBinaryOp::Add,
                                lane.clone()
                                    .cast(ScalarType::U64)
                                    .bin(BlockBinaryOp::Mul, BlockExpr::u64_lit(4)),
                            )
                            .bin(
                                BlockBinaryOp::Add,
                                BlockExpr::var("j").cast(ScalarType::U64),
                            ),
                        value: BlockExpr::var("n_lo").bin(
                            BlockBinaryOp::BitOr,
                            BlockExpr::var("n_hi").bin(BlockBinaryOp::Shl, BlockExpr::u32_lit(4)),
                        ),
                        scope: AccessScope::CrossWarp,
                        align: AlignProof::Unaligned,
                    },
                ],
            },
            BlockStmt::LanePredicated {
                cond: lane
                    .clone()
                    .bin(BlockBinaryOp::BitAnd, BlockExpr::u32_lit(1))
                    .bin(BlockBinaryOp::Eq, BlockExpr::u32_lit(0)),
                body: vec![LaneStmt::Store {
                    space: MemSpace::Global,
                    buf: s_buf.to_owned(),
                    elem_ty: ScalarType::F16,
                    index: BlockExpr::var("pos")
                        .bin(BlockBinaryOp::Mul, BlockExpr::u64_lit(16))
                        .bin(
                            BlockBinaryOp::Add,
                            lane.clone()
                                .bin(BlockBinaryOp::Shr, BlockExpr::u32_lit(1))
                                .cast(ScalarType::U64),
                        ),
                    value: BlockExpr::var("sc_h"),
                    scope: AccessScope::CrossWarp,
                    align: AlignProof::Unaligned,
                }],
            },
        ]
    };

    let body = vec![
        BlockStmt::Let {
            name: "tok".to_owned(),
            ty: BlockType::scalar(ScalarType::U32),
            expr: BlockExpr::Builtin(BlockBuiltin::BlockIdxX),
        },
        BlockStmt::Let {
            name: "is_v".to_owned(),
            ty: BlockType::scalar(ScalarType::U32),
            expr: BlockExpr::Builtin(BlockBuiltin::BlockIdxY),
        },
        BlockStmt::UniformEarlyReturn {
            cond: BlockExpr::var("tok").bin(BlockBinaryOp::Ge, BlockExpr::var("num_tokens")),
        },
        BlockStmt::Let {
            name: "src_off".to_owned(),
            ty: BlockType::scalar(ScalarType::U64),
            expr: BlockExpr::var("tok")
                .cast(ScalarType::U64)
                .bin(
                    BlockBinaryOp::Mul,
                    BlockExpr::var("qkv_stride").cast(ScalarType::U64),
                )
                .bin(
                    BlockBinaryOp::Add,
                    BlockExpr::select(
                        BlockExpr::var("is_v").bin(BlockBinaryOp::Eq, BlockExpr::u32_lit(0)),
                        BlockExpr::var("k_offset"),
                        BlockExpr::var("v_offset"),
                    )
                    .cast(ScalarType::U64),
                )
                .bin(
                    BlockBinaryOp::Add,
                    lane.clone()
                        .cast(ScalarType::U64)
                        .bin(BlockBinaryOp::Mul, BlockExpr::u64_lit(8)),
                ),
        },
        BlockStmt::LocalArray {
            name: "vals".to_owned(),
            elem_ty: ScalarType::F32,
            len: 8,
        },
        BlockStmt::Let {
            name: "am".to_owned(),
            ty: BlockType::scalar(ScalarType::F32),
            expr: BlockExpr::f32_lit(0.0),
        },
        BlockStmt::LaneFor {
            var: "i".to_owned(),
            ty: ScalarType::U32,
            start: BlockExpr::u32_lit(0),
            end: BlockExpr::u32_lit(8),
            step: ForStep::Add(BlockExpr::u32_lit(1)),
            unroll: Some(8),
            body: vec![
                LaneStmt::Let {
                    name: "fv".to_owned(),
                    ty: BlockType::scalar(ScalarType::F32),
                    expr: BlockExpr::load_global(
                        "qkv",
                        ScalarType::Bf16,
                        BlockExpr::var("src_off").bin(
                            BlockBinaryOp::Add,
                            BlockExpr::var("i").cast(ScalarType::U64),
                        ),
                    )
                    .codec(CodecConvertOp::Bf16ToF32),
                },
                LaneStmt::Store {
                    space: MemSpace::Register,
                    buf: "vals".to_owned(),
                    elem_ty: ScalarType::F32,
                    index: BlockExpr::var("i"),
                    value: BlockExpr::var("fv"),
                    scope: AccessScope::DisjointPerLane,
                    align: AlignProof::Unaligned,
                },
                LaneStmt::Assign {
                    name: "am".to_owned(),
                    expr: BlockExpr::var("am").bin(
                        BlockBinaryOp::Max,
                        BlockExpr::var("fv").unary(BlockUnaryOp::Abs),
                    ),
                },
            ],
        },
        BlockStmt::Let {
            name: "am_peer".to_owned(),
            ty: BlockType::scalar(ScalarType::F32),
            expr: BlockExpr::WarpShuffleXor {
                value: Box::new(BlockExpr::var("am")),
                mask: Box::new(BlockExpr::u32_lit(1)),
            },
        },
        BlockStmt::Assign {
            name: "am".to_owned(),
            expr: BlockExpr::var("am").bin(BlockBinaryOp::Max, BlockExpr::var("am_peer")),
        },
        BlockStmt::Let {
            name: "sc_h".to_owned(),
            ty: BlockType::scalar(ScalarType::F16),
            expr: BlockExpr::var("am")
                .bin(BlockBinaryOp::Mul, BlockExpr::f32_lit(1.0 / 6.0))
                .codec(CodecConvertOp::F32ToF16),
        },
        BlockStmt::Let {
            name: "sc".to_owned(),
            ty: BlockType::scalar(ScalarType::F32),
            expr: BlockExpr::var("sc_h").codec(CodecConvertOp::F16ToF32),
        },
        BlockStmt::Let {
            name: "inv_sc".to_owned(),
            ty: BlockType::scalar(ScalarType::F32),
            expr: BlockExpr::select(
                BlockExpr::var("sc").bin(BlockBinaryOp::Gt, BlockExpr::f32_lit(1e-12)),
                BlockExpr::f32_lit(1.0).bin(BlockBinaryOp::Div, BlockExpr::var("sc")),
                BlockExpr::f32_lit(0.0),
            ),
        },
        BlockStmt::Let {
            name: "pos".to_owned(),
            ty: BlockType::scalar(ScalarType::U64),
            expr: BlockExpr::var("start_pos")
                .bin(BlockBinaryOp::Add, BlockExpr::var("tok"))
                .cast(ScalarType::U64),
        },
        BlockStmt::UniformIf {
            cond: BlockExpr::var("is_v").bin(BlockBinaryOp::Eq, BlockExpr::u32_lit(0)),
            then_body: make_store_branch("k_q", "k_s"),
            else_body: make_store_branch("v_q", "v_s"),
        },
    ];

    mk_kernel(name, abi, launch, Vec::new(), body)
}

// ============================================================================
// 4. AttentionOp::DsaIdxKNormAppend (ml5_dsa_idx_k_norm_append_int4)
// ============================================================================

/// Builds `BlockKernel` for `AttentionOp::DsaIdxKNormAppend` (128-thread LayerNorm +
/// affine + block-32 symmetric INT4 quantize & nibble pack).
#[expect(
    clippy::too_many_lines,
    reason = "Encodes 128-thread LayerNorm + affine + block-32 symmetric INT4 quantize & nibble pack in BlockIr."
)]
pub(crate) fn build_dsa_idx_k_norm_append(
    name: &str,
    abi: KernelAbi,
    launch: LaunchGeometry,
) -> BlockKernel {
    let threads = launch.block_dim[0];
    let tid = BlockExpr::Builtin(BlockBuiltin::ThreadIdxX);
    let warp = BlockExpr::Builtin(BlockBuiltin::WarpId);
    let lane = BlockExpr::Builtin(BlockBuiltin::LaneId);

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
            name: "xv".to_owned(),
            ty: BlockType::scalar(ScalarType::F32),
            expr: BlockExpr::load_global(
                "kw",
                ScalarType::Bf16,
                BlockExpr::var("row")
                    .cast(ScalarType::U64)
                    .bin(
                        BlockBinaryOp::Mul,
                        BlockExpr::var("kw_stride").cast(ScalarType::U64),
                    )
                    .bin(BlockBinaryOp::Add, tid.clone().cast(ScalarType::U64)),
            )
            .codec(CodecConvertOp::Bf16ToF32),
        },
        BlockStmt::BlockReduce {
            dst: "tot_sum".to_owned(),
            op: BlockReduceOp::Sum,
            value: BlockExpr::var("xv"),
            scratch: "s_red".to_owned(),
            width: threads,
            trailing_barrier: false,
        },
        BlockStmt::Let {
            name: "mean_v".to_owned(),
            ty: BlockType::scalar(ScalarType::F32),
            expr: BlockExpr::var("tot_sum")
                .bin(BlockBinaryOp::Mul, BlockExpr::f32_lit(1.0 / 128.0)),
        },
        BlockStmt::Let {
            name: "diff_v".to_owned(),
            ty: BlockType::scalar(ScalarType::F32),
            expr: BlockExpr::var("xv").bin(BlockBinaryOp::Sub, BlockExpr::var("mean_v")),
        },
        BlockStmt::BlockReduce {
            dst: "tot_sq".to_owned(),
            op: BlockReduceOp::Sum,
            value: BlockExpr::var("diff_v").bin(BlockBinaryOp::Mul, BlockExpr::var("diff_v")),
            scratch: "s_red".to_owned(),
            width: threads,
            trailing_barrier: false,
        },
        BlockStmt::Let {
            name: "inv_std".to_owned(),
            ty: BlockType::scalar(ScalarType::F32),
            expr: BlockExpr::var("tot_sq")
                .bin(BlockBinaryOp::Mul, BlockExpr::f32_lit(1.0 / 128.0))
                .bin(BlockBinaryOp::Add, BlockExpr::var("eps"))
                .unary(BlockUnaryOp::Rsqrt),
        },
        BlockStmt::Let {
            name: "yv".to_owned(),
            ty: BlockType::scalar(ScalarType::F32),
            expr: BlockExpr::fma(
                BlockExpr::var("diff_v").bin(BlockBinaryOp::Mul, BlockExpr::var("inv_std")),
                BlockExpr::load_global(
                    "k_norm_w",
                    ScalarType::Bf16,
                    tid.clone().cast(ScalarType::U64),
                )
                .codec(CodecConvertOp::Bf16ToF32),
                BlockExpr::load_global(
                    "k_norm_b",
                    ScalarType::Bf16,
                    tid.clone().cast(ScalarType::U64),
                )
                .codec(CodecConvertOp::Bf16ToF32),
            ),
        },
        BlockStmt::Let {
            name: "amax".to_owned(),
            ty: BlockType::scalar(ScalarType::F32),
            expr: BlockExpr::WarpReduce {
                op: BlockReduceOp::Max,
                value: Box::new(BlockExpr::var("yv").unary(BlockUnaryOp::Abs)),
            },
        },
        BlockStmt::Let {
            name: "sc_h".to_owned(),
            ty: BlockType::scalar(ScalarType::F16),
            expr: BlockExpr::var("amax")
                .bin(BlockBinaryOp::Mul, BlockExpr::f32_lit(1.0 / 7.0))
                .bin(BlockBinaryOp::Max, BlockExpr::f32_lit(1e-12))
                .codec(CodecConvertOp::F32ToF16),
        },
        BlockStmt::Let {
            name: "sc".to_owned(),
            ty: BlockType::scalar(ScalarType::F32),
            expr: BlockExpr::var("sc_h").codec(CodecConvertOp::F16ToF32),
        },
        BlockStmt::Let {
            name: "dst_pos".to_owned(),
            ty: BlockType::scalar(ScalarType::U64),
            expr: BlockExpr::var("start_pos").cast(ScalarType::U64).bin(
                BlockBinaryOp::Add,
                BlockExpr::var("row").cast(ScalarType::U64),
            ),
        },
        BlockStmt::LanePredicated {
            cond: lane.bin(BlockBinaryOp::Eq, BlockExpr::u32_lit(0)),
            body: vec![LaneStmt::Store {
                space: MemSpace::Global,
                buf: "idx_k_s".to_owned(),
                elem_ty: ScalarType::F16,
                index: BlockExpr::var("dst_pos")
                    .bin(BlockBinaryOp::Mul, BlockExpr::u64_lit(4))
                    .bin(BlockBinaryOp::Add, warp.cast(ScalarType::U64)),
                value: BlockExpr::var("sc_h"),
                scope: AccessScope::CrossWarp,
                align: AlignProof::Unaligned,
            }],
        },
        BlockStmt::Let {
            name: "q_u".to_owned(),
            ty: BlockType::scalar(ScalarType::U32),
            expr: BlockExpr::var("yv")
                .bin(BlockBinaryOp::Div, BlockExpr::var("sc"))
                .unary(BlockUnaryOp::RoundEven)
                .bin(BlockBinaryOp::Max, BlockExpr::f32_lit(-7.0))
                .bin(BlockBinaryOp::Min, BlockExpr::f32_lit(7.0))
                .bin(BlockBinaryOp::Add, BlockExpr::f32_lit(8.0))
                .cast(ScalarType::U32),
        },
        BlockStmt::Let {
            name: "peer".to_owned(),
            ty: BlockType::scalar(ScalarType::U32),
            expr: BlockExpr::WarpShuffleXor {
                value: Box::new(BlockExpr::var("q_u")),
                mask: Box::new(BlockExpr::u32_lit(1)),
            },
        },
        BlockStmt::LanePredicated {
            cond: tid
                .clone()
                .bin(BlockBinaryOp::BitAnd, BlockExpr::u32_lit(1))
                .bin(BlockBinaryOp::Eq, BlockExpr::u32_lit(0)),
            body: vec![LaneStmt::Store {
                space: MemSpace::Global,
                buf: "idx_k_q".to_owned(),
                elem_ty: ScalarType::U8,
                index: BlockExpr::var("dst_pos")
                    .bin(BlockBinaryOp::Mul, BlockExpr::u64_lit(64))
                    .bin(
                        BlockBinaryOp::Add,
                        tid.bin(BlockBinaryOp::Shr, BlockExpr::u32_lit(1))
                            .cast(ScalarType::U64),
                    ),
                value: BlockExpr::var("q_u")
                    .bin(BlockBinaryOp::BitAnd, BlockExpr::u32_lit(15))
                    .bin(
                        BlockBinaryOp::BitOr,
                        BlockExpr::var("peer")
                            .bin(BlockBinaryOp::BitAnd, BlockExpr::u32_lit(15))
                            .bin(BlockBinaryOp::Shl, BlockExpr::u32_lit(4)),
                    ),
                scope: AccessScope::CrossWarp,
                align: AlignProof::Unaligned,
            }],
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
// 5. Generalized F16 / FP8_E4M3 AttentionOp::GqaAttn & GqaSplitk
// ============================================================================

/// Builds `BlockKernel` for generalized `F16` / `FP8_E4M3` `AttentionOp::GqaAttn`.
#[expect(
    clippy::too_many_lines,
    reason = "Encodes 4-warp online-softmax GQA attention over F16/FP8 KV caches with optional sliding window, ring wrap, and sigmoid output gate."
)]
pub(crate) fn build_gqa_attn_f16_fp8(
    name: &str,
    abi: KernelAbi,
    launch: LaunchGeometry,
    spec: &AttentionSpec,
) -> BlockKernel {
    let batched = spec.batch_mode == AttentionBatchMode::BatchedIndirect;
    let count_var = if batched { "batch" } else { "n_toks" };
    let kv_scalar = kv_storage_scalar(spec.kv_enc);
    let warp = BlockExpr::Builtin(BlockBuiltin::WarpId);
    let lane = BlockExpr::Builtin(BlockBuiltin::LaneId);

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

    let mut store_elem_body = vec![LaneStmt::Let {
        name: "res".to_owned(),
        ty: BlockType::scalar(ScalarType::F32),
        expr: BlockExpr::select(
            BlockExpr::var("l_run").bin(BlockBinaryOp::Gt, BlockExpr::f32_lit(0.0)),
            BlockExpr::Load {
                space: MemSpace::Register,
                buf: "o_acc".to_owned(),
                elem_ty: ScalarType::F32,
                index: Box::new(BlockExpr::var("j")),
                scope: AccessScope::DisjointPerLane,
                align: AlignProof::Unaligned,
            }
            .bin(BlockBinaryOp::Div, BlockExpr::var("l_run")),
            BlockExpr::f32_lit(0.0),
        ),
    }];
    if spec.output_gate == OutputGateKind::SigmoidGate {
        store_elem_body.push(LaneStmt::If {
            cond: BlockExpr::var("use_gate").bin(BlockBinaryOp::Ne, BlockExpr::u32_lit(0)),
            then_body: vec![LaneStmt::Assign {
                name: "res".to_owned(),
                expr: BlockExpr::var("res").bin(
                    BlockBinaryOp::Mul,
                    BlockExpr::load_global(
                        "gate",
                        ScalarType::Bf16,
                        BlockExpr::var("q_base").bin(
                            BlockBinaryOp::Add,
                            BlockExpr::var("d").cast(ScalarType::U64),
                        ),
                    )
                    .codec(CodecConvertOp::Bf16ToF32)
                    .unary(BlockUnaryOp::Sigmoid),
                ),
            }],
            else_body: Vec::new(),
        });
    }
    store_elem_body.push(LaneStmt::Store {
        space: MemSpace::Global,
        buf: "out_y".to_owned(),
        elem_ty: ScalarType::Bf16,
        index: BlockExpr::var("q_base").bin(
            BlockBinaryOp::Add,
            BlockExpr::var("d").cast(ScalarType::U64),
        ),
        value: BlockExpr::var("res").codec(CodecConvertOp::F32ToBf16),
        scope: AccessScope::CrossWarp,
        align: AlignProof::Unaligned,
    });

    let body = vec![
        BlockStmt::Let {
            name: "kvh".to_owned(),
            ty: BlockType::scalar(ScalarType::U32),
            expr: BlockExpr::Builtin(BlockBuiltin::BlockIdxX),
        },
        BlockStmt::Let {
            name: "row".to_owned(),
            ty: BlockType::scalar(ScalarType::U32),
            expr: BlockExpr::Builtin(BlockBuiltin::BlockIdxY),
        },
        BlockStmt::UniformEarlyReturn {
            cond: BlockExpr::var("kvh")
                .bin(BlockBinaryOp::Ge, BlockExpr::var("n_kv"))
                .bin(
                    BlockBinaryOp::Or,
                    BlockExpr::var("row").bin(BlockBinaryOp::Ge, BlockExpr::var(count_var)),
                ),
        },
        BlockStmt::Let {
            name: "gqa".to_owned(),
            ty: BlockType::scalar(ScalarType::U32),
            expr: BlockExpr::var("n_q").bin(BlockBinaryOp::Div, BlockExpr::var("n_kv")),
        },
        BlockStmt::Let {
            name: "qh0".to_owned(),
            ty: BlockType::scalar(ScalarType::U32),
            expr: BlockExpr::var("kvh").bin(BlockBinaryOp::Mul, BlockExpr::var("gqa")),
        },
        BlockStmt::Let {
            name: "q_pos".to_owned(),
            ty: BlockType::scalar(ScalarType::U32),
            expr: pos_expr,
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
            name: "slot_base".to_owned(),
            ty: BlockType::scalar(ScalarType::U64),
            expr: slot_base_expr,
        },
        BlockStmt::LocalArray {
            name: "o_acc".to_owned(),
            elem_ty: ScalarType::F32,
            len: 4,
        },
        BlockStmt::UniformFor {
            var: "base_r".to_owned(),
            ty: ScalarType::U32,
            start: BlockExpr::u32_lit(0),
            end: BlockExpr::var("gqa"),
            step: ForStep::Add(BlockExpr::u32_lit(4)),
            unroll: None,
            body: vec![
                BlockStmt::Let {
                    name: "r".to_owned(),
                    ty: BlockType::scalar(ScalarType::U32),
                    expr: BlockExpr::var("base_r").bin(BlockBinaryOp::Add, warp.clone()),
                },
                BlockStmt::Let {
                    name: "r_ok".to_owned(),
                    ty: BlockType::scalar(ScalarType::Bool),
                    expr: BlockExpr::var("r").bin(BlockBinaryOp::Lt, BlockExpr::var("gqa")),
                },
                BlockStmt::Let {
                    name: "qh".to_owned(),
                    ty: BlockType::scalar(ScalarType::U32),
                    expr: BlockExpr::select(
                        BlockExpr::var("r_ok"),
                        BlockExpr::var("qh0").bin(BlockBinaryOp::Add, BlockExpr::var("r")),
                        BlockExpr::var("qh0"),
                    ),
                },
                BlockStmt::Let {
                    name: "q_base".to_owned(),
                    ty: BlockType::scalar(ScalarType::U64),
                    expr: BlockExpr::var("row")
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
                BlockStmt::Let {
                    name: "m_run".to_owned(),
                    ty: BlockType::scalar(ScalarType::F32),
                    expr: BlockExpr::f32_lit(-1e30),
                },
                BlockStmt::Let {
                    name: "l_run".to_owned(),
                    ty: BlockType::scalar(ScalarType::F32),
                    expr: BlockExpr::f32_lit(0.0),
                },
                BlockStmt::LaneFor {
                    var: "z".to_owned(),
                    ty: ScalarType::U32,
                    start: BlockExpr::u32_lit(0),
                    end: BlockExpr::u32_lit(4),
                    step: ForStep::Add(BlockExpr::u32_lit(1)),
                    unroll: Some(4),
                    body: vec![LaneStmt::Store {
                        space: MemSpace::Register,
                        buf: "o_acc".to_owned(),
                        elem_ty: ScalarType::F32,
                        index: BlockExpr::var("z"),
                        value: BlockExpr::f32_lit(0.0),
                        scope: AccessScope::DisjointPerLane,
                        align: AlignProof::Unaligned,
                    }],
                },
                BlockStmt::UniformFor {
                    var: "p_idx".to_owned(),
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
                                BlockExpr::var("is_ring")
                                    .bin(BlockBinaryOp::Ne, BlockExpr::u32_lit(0)),
                                BlockExpr::var("p_idx")
                                    .bin(BlockBinaryOp::Rem, BlockExpr::var("kv_cap")),
                                BlockExpr::var("p_idx"),
                            ),
                        },
                        BlockStmt::Let {
                            name: "kv_base".to_owned(),
                            ty: BlockType::scalar(ScalarType::U64),
                            expr: BlockExpr::var("slot_base").bin(
                                BlockBinaryOp::Add,
                                BlockExpr::var("slot")
                                    .cast(ScalarType::U64)
                                    .bin(
                                        BlockBinaryOp::Mul,
                                        BlockExpr::var("n_kv").cast(ScalarType::U64),
                                    )
                                    .bin(
                                        BlockBinaryOp::Add,
                                        BlockExpr::var("kvh").cast(ScalarType::U64),
                                    )
                                    .bin(
                                        BlockBinaryOp::Mul,
                                        BlockExpr::var("head_dim").cast(ScalarType::U64),
                                    ),
                            ),
                        },
                        BlockStmt::Let {
                            name: "dot_v".to_owned(),
                            ty: BlockType::scalar(ScalarType::F32),
                            expr: BlockExpr::f32_lit(0.0),
                        },
                        BlockStmt::LanePredicated {
                            cond: BlockExpr::var("r_ok"),
                            body: vec![LaneStmt::For {
                                var: "d".to_owned(),
                                ty: ScalarType::U32,
                                start: lane.clone(),
                                end: BlockExpr::var("head_dim"),
                                step: ForStep::Add(BlockExpr::u32_lit(32)),
                                unroll: None,
                                body: vec![LaneStmt::Assign {
                                    name: "dot_v".to_owned(),
                                    expr: BlockExpr::fma(
                                        BlockExpr::load_global(
                                            "q",
                                            ScalarType::Bf16,
                                            BlockExpr::var("q_base").bin(
                                                BlockBinaryOp::Add,
                                                BlockExpr::var("d").cast(ScalarType::U64),
                                            ),
                                        )
                                        .codec(CodecConvertOp::Bf16ToF32)
                                        .bin(BlockBinaryOp::Mul, BlockExpr::var("scale")),
                                        decode_kv_expr(
                                            spec.kv_enc,
                                            BlockExpr::load_global(
                                                "kv_k",
                                                kv_scalar,
                                                BlockExpr::var("kv_base").bin(
                                                    BlockBinaryOp::Add,
                                                    BlockExpr::var("d").cast(ScalarType::U64),
                                                ),
                                            ),
                                        ),
                                        BlockExpr::var("dot_v"),
                                    ),
                                }],
                            }],
                        },
                        BlockStmt::Let {
                            name: "sc".to_owned(),
                            ty: BlockType::scalar(ScalarType::F32),
                            expr: BlockExpr::WarpReduce {
                                op: BlockReduceOp::Sum,
                                value: Box::new(BlockExpr::var("dot_v")),
                            },
                        },
                        BlockStmt::Let {
                            name: "m_new".to_owned(),
                            ty: BlockType::scalar(ScalarType::F32),
                            expr: BlockExpr::var("m_run")
                                .bin(BlockBinaryOp::Max, BlockExpr::var("sc")),
                        },
                        BlockStmt::Let {
                            name: "alpha".to_owned(),
                            ty: BlockType::scalar(ScalarType::F32),
                            expr: BlockExpr::select(
                                BlockExpr::var("l_run")
                                    .bin(BlockBinaryOp::Gt, BlockExpr::f32_lit(0.0)),
                                BlockExpr::var("m_run")
                                    .bin(BlockBinaryOp::Sub, BlockExpr::var("m_new"))
                                    .unary(BlockUnaryOp::Exp),
                                BlockExpr::f32_lit(0.0),
                            ),
                        },
                        BlockStmt::Let {
                            name: "pw".to_owned(),
                            ty: BlockType::scalar(ScalarType::F32),
                            expr: BlockExpr::var("sc")
                                .bin(BlockBinaryOp::Sub, BlockExpr::var("m_new"))
                                .unary(BlockUnaryOp::Exp),
                        },
                        BlockStmt::LanePredicated {
                            cond: BlockExpr::var("r_ok"),
                            body: vec![LaneStmt::For {
                                var: "j".to_owned(),
                                ty: ScalarType::U32,
                                start: BlockExpr::u32_lit(0),
                                end: BlockExpr::u32_lit(4),
                                step: ForStep::Add(BlockExpr::u32_lit(1)),
                                unroll: Some(4),
                                body: vec![
                                    LaneStmt::Let {
                                        name: "d".to_owned(),
                                        ty: BlockType::scalar(ScalarType::U32),
                                        expr: lane.clone().bin(
                                            BlockBinaryOp::Add,
                                            BlockExpr::var("j")
                                                .bin(BlockBinaryOp::Mul, BlockExpr::u32_lit(32)),
                                        ),
                                    },
                                    LaneStmt::If {
                                        cond: BlockExpr::var("d")
                                            .bin(BlockBinaryOp::Lt, BlockExpr::var("head_dim")),
                                        then_body: vec![LaneStmt::Store {
                                            space: MemSpace::Register,
                                            buf: "o_acc".to_owned(),
                                            elem_ty: ScalarType::F32,
                                            index: BlockExpr::var("j"),
                                            value: BlockExpr::fma(
                                                BlockExpr::var("pw"),
                                                decode_kv_expr(
                                                    spec.kv_enc,
                                                    BlockExpr::load_global(
                                                        "kv_v",
                                                        kv_scalar,
                                                        BlockExpr::var("kv_base").bin(
                                                            BlockBinaryOp::Add,
                                                            BlockExpr::var("d")
                                                                .cast(ScalarType::U64),
                                                        ),
                                                    ),
                                                ),
                                                BlockExpr::Load {
                                                    space: MemSpace::Register,
                                                    buf: "o_acc".to_owned(),
                                                    elem_ty: ScalarType::F32,
                                                    index: Box::new(BlockExpr::var("j")),
                                                    scope: AccessScope::DisjointPerLane,
                                                    align: AlignProof::Unaligned,
                                                }
                                                .bin(BlockBinaryOp::Mul, BlockExpr::var("alpha")),
                                            ),
                                            scope: AccessScope::DisjointPerLane,
                                            align: AlignProof::Unaligned,
                                        }],
                                        else_body: Vec::new(),
                                    },
                                ],
                            }],
                        },
                        BlockStmt::Assign {
                            name: "l_run".to_owned(),
                            expr: BlockExpr::fma(
                                BlockExpr::var("l_run"),
                                BlockExpr::var("alpha"),
                                BlockExpr::var("pw"),
                            ),
                        },
                        BlockStmt::Assign {
                            name: "m_run".to_owned(),
                            expr: BlockExpr::var("m_new"),
                        },
                    ],
                },
                BlockStmt::LanePredicated {
                    cond: BlockExpr::var("r_ok"),
                    body: vec![LaneStmt::For {
                        var: "j".to_owned(),
                        ty: ScalarType::U32,
                        start: BlockExpr::u32_lit(0),
                        end: BlockExpr::u32_lit(4),
                        step: ForStep::Add(BlockExpr::u32_lit(1)),
                        unroll: Some(4),
                        body: vec![
                            LaneStmt::Let {
                                name: "d".to_owned(),
                                ty: BlockType::scalar(ScalarType::U32),
                                expr: lane.clone().bin(
                                    BlockBinaryOp::Add,
                                    BlockExpr::var("j")
                                        .bin(BlockBinaryOp::Mul, BlockExpr::u32_lit(32)),
                                ),
                            },
                            LaneStmt::If {
                                cond: BlockExpr::var("d")
                                    .bin(BlockBinaryOp::Lt, BlockExpr::var("head_dim")),
                                then_body: store_elem_body,
                                else_body: Vec::new(),
                            },
                        ],
                    }],
                },
            ],
        },
    ];

    mk_kernel(name, abi, launch, Vec::new(), body)
}

/// Builds `BlockKernel` for generalized `F16` / `FP8_E4M3` `AttentionOp::GqaSplitk`.
#[expect(
    clippy::too_many_lines,
    reason = "Encodes 4-warp Split-K online-softmax GQA stage-1 over F16/FP8 KV caches (single & batched)."
)]
pub(crate) fn build_gqa_splitk_f16_fp8(
    name: &str,
    abi: KernelAbi,
    launch: LaunchGeometry,
    spec: &AttentionSpec,
) -> BlockKernel {
    let batched = spec.batch_mode == AttentionBatchMode::BatchedIndirect;
    let count_var = if batched { "batch" } else { "n_toks" };
    let kv_scalar = kv_storage_scalar(spec.kv_enc);
    let warp = BlockExpr::Builtin(BlockBuiltin::WarpId);
    let lane = BlockExpr::Builtin(BlockBuiltin::LaneId);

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

    let body = vec![
        BlockStmt::Let {
            name: "kvh".to_owned(),
            ty: BlockType::scalar(ScalarType::U32),
            expr: BlockExpr::Builtin(BlockBuiltin::BlockIdxX),
        },
        BlockStmt::Let {
            name: "row".to_owned(),
            ty: BlockType::scalar(ScalarType::U32),
            expr: BlockExpr::Builtin(BlockBuiltin::BlockIdxY),
        },
        BlockStmt::Let {
            name: "sp".to_owned(),
            ty: BlockType::scalar(ScalarType::U32),
            expr: BlockExpr::Builtin(BlockBuiltin::BlockIdxZ),
        },
        BlockStmt::UniformEarlyReturn {
            cond: BlockExpr::var("kvh")
                .bin(BlockBinaryOp::Ge, BlockExpr::var("n_kv"))
                .bin(
                    BlockBinaryOp::Or,
                    BlockExpr::var("row")
                        .bin(BlockBinaryOp::Ge, BlockExpr::var(count_var))
                        .bin(
                            BlockBinaryOp::Or,
                            BlockExpr::var("sp").bin(BlockBinaryOp::Ge, BlockExpr::var("n_splits")),
                        ),
                ),
        },
        BlockStmt::Let {
            name: "gqa".to_owned(),
            ty: BlockType::scalar(ScalarType::U32),
            expr: BlockExpr::var("n_q").bin(BlockBinaryOp::Div, BlockExpr::var("n_kv")),
        },
        BlockStmt::Let {
            name: "qh0".to_owned(),
            ty: BlockType::scalar(ScalarType::U32),
            expr: BlockExpr::var("kvh").bin(BlockBinaryOp::Mul, BlockExpr::var("gqa")),
        },
        BlockStmt::Let {
            name: "q_pos".to_owned(),
            ty: BlockType::scalar(ScalarType::U32),
            expr: pos_expr,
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
            name: "kv_len".to_owned(),
            ty: BlockType::scalar(ScalarType::U32),
            expr: BlockExpr::var("end_pos").bin(BlockBinaryOp::Sub, BlockExpr::var("start_pos")),
        },
        BlockStmt::Let {
            name: "chunk".to_owned(),
            ty: BlockType::scalar(ScalarType::U32),
            expr: BlockExpr::var("kv_len")
                .bin(BlockBinaryOp::Add, BlockExpr::var("n_splits"))
                .bin(BlockBinaryOp::Sub, BlockExpr::u32_lit(1))
                .bin(BlockBinaryOp::Div, BlockExpr::var("n_splits")),
        },
        BlockStmt::Let {
            name: "s_start".to_owned(),
            ty: BlockType::scalar(ScalarType::U32),
            expr: BlockExpr::var("start_pos").bin(
                BlockBinaryOp::Add,
                BlockExpr::var("sp").bin(BlockBinaryOp::Mul, BlockExpr::var("chunk")),
            ),
        },
        BlockStmt::Let {
            name: "s_end".to_owned(),
            ty: BlockType::scalar(ScalarType::U32),
            expr: BlockExpr::var("end_pos").bin(
                BlockBinaryOp::Min,
                BlockExpr::var("s_start").bin(BlockBinaryOp::Add, BlockExpr::var("chunk")),
            ),
        },
        BlockStmt::Let {
            name: "slot_base".to_owned(),
            ty: BlockType::scalar(ScalarType::U64),
            expr: slot_base_expr,
        },
        BlockStmt::LocalArray {
            name: "qv".to_owned(),
            elem_ty: ScalarType::F32,
            len: 4,
        },
        BlockStmt::LocalArray {
            name: "o_run".to_owned(),
            elem_ty: ScalarType::F32,
            len: 4,
        },
        BlockStmt::UniformFor {
            var: "base_r".to_owned(),
            ty: ScalarType::U32,
            start: BlockExpr::u32_lit(0),
            end: BlockExpr::var("gqa"),
            step: ForStep::Add(BlockExpr::u32_lit(4)),
            unroll: None,
            body: vec![
                BlockStmt::Let {
                    name: "r".to_owned(),
                    ty: BlockType::scalar(ScalarType::U32),
                    expr: BlockExpr::var("base_r").bin(BlockBinaryOp::Add, warp),
                },
                BlockStmt::Let {
                    name: "r_ok".to_owned(),
                    ty: BlockType::scalar(ScalarType::Bool),
                    expr: BlockExpr::var("r").bin(BlockBinaryOp::Lt, BlockExpr::var("gqa")),
                },
                BlockStmt::Let {
                    name: "qh".to_owned(),
                    ty: BlockType::scalar(ScalarType::U32),
                    expr: BlockExpr::select(
                        BlockExpr::var("r_ok"),
                        BlockExpr::var("qh0").bin(BlockBinaryOp::Add, BlockExpr::var("r")),
                        BlockExpr::var("qh0"),
                    ),
                },
                BlockStmt::Let {
                    name: "q_base".to_owned(),
                    ty: BlockType::scalar(ScalarType::U64),
                    expr: BlockExpr::var("row")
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
                    var: "j".to_owned(),
                    ty: ScalarType::U32,
                    start: BlockExpr::u32_lit(0),
                    end: BlockExpr::u32_lit(4),
                    step: ForStep::Add(BlockExpr::u32_lit(1)),
                    unroll: Some(4),
                    body: vec![
                        LaneStmt::Let {
                            name: "d".to_owned(),
                            ty: BlockType::scalar(ScalarType::U32),
                            expr: lane.clone().bin(
                                BlockBinaryOp::Add,
                                BlockExpr::var("j").bin(BlockBinaryOp::Mul, BlockExpr::u32_lit(32)),
                            ),
                        },
                        LaneStmt::Store {
                            space: MemSpace::Register,
                            buf: "qv".to_owned(),
                            elem_ty: ScalarType::F32,
                            index: BlockExpr::var("j"),
                            value: BlockExpr::select(
                                BlockExpr::var("r_ok").bin(
                                    BlockBinaryOp::And,
                                    BlockExpr::var("d")
                                        .bin(BlockBinaryOp::Lt, BlockExpr::var("head_dim")),
                                ),
                                BlockExpr::load_global(
                                    "q",
                                    ScalarType::Bf16,
                                    BlockExpr::var("q_base").bin(
                                        BlockBinaryOp::Add,
                                        BlockExpr::select(
                                            BlockExpr::var("d")
                                                .bin(BlockBinaryOp::Lt, BlockExpr::var("head_dim")),
                                            BlockExpr::var("d"),
                                            BlockExpr::u32_lit(0),
                                        )
                                        .cast(ScalarType::U64),
                                    ),
                                )
                                .codec(CodecConvertOp::Bf16ToF32)
                                .bin(BlockBinaryOp::Mul, BlockExpr::var("scale")),
                                BlockExpr::f32_lit(0.0),
                            ),
                            scope: AccessScope::DisjointPerLane,
                            align: AlignProof::Unaligned,
                        },
                        LaneStmt::Store {
                            space: MemSpace::Register,
                            buf: "o_run".to_owned(),
                            elem_ty: ScalarType::F32,
                            index: BlockExpr::var("j"),
                            value: BlockExpr::f32_lit(0.0),
                            scope: AccessScope::DisjointPerLane,
                            align: AlignProof::Unaligned,
                        },
                    ],
                },
                BlockStmt::Let {
                    name: "m_run".to_owned(),
                    ty: BlockType::scalar(ScalarType::F32),
                    expr: BlockExpr::f32_lit(-1e30),
                },
                BlockStmt::Let {
                    name: "l_run".to_owned(),
                    ty: BlockType::scalar(ScalarType::F32),
                    expr: BlockExpr::f32_lit(0.0),
                },
                BlockStmt::UniformFor {
                    var: "p_idx".to_owned(),
                    ty: ScalarType::U32,
                    start: BlockExpr::var("s_start"),
                    end: BlockExpr::var("s_end"),
                    step: ForStep::Add(BlockExpr::u32_lit(1)),
                    unroll: None,
                    body: vec![
                        BlockStmt::Let {
                            name: "slot".to_owned(),
                            ty: BlockType::scalar(ScalarType::U32),
                            expr: BlockExpr::select(
                                BlockExpr::var("is_ring")
                                    .bin(BlockBinaryOp::Ne, BlockExpr::u32_lit(0)),
                                BlockExpr::var("p_idx")
                                    .bin(BlockBinaryOp::Rem, BlockExpr::var("kv_cap")),
                                BlockExpr::var("p_idx"),
                            ),
                        },
                        BlockStmt::Let {
                            name: "kv_base".to_owned(),
                            ty: BlockType::scalar(ScalarType::U64),
                            expr: BlockExpr::var("slot_base").bin(
                                BlockBinaryOp::Add,
                                BlockExpr::var("slot")
                                    .cast(ScalarType::U64)
                                    .bin(
                                        BlockBinaryOp::Mul,
                                        BlockExpr::var("n_kv").cast(ScalarType::U64),
                                    )
                                    .bin(
                                        BlockBinaryOp::Add,
                                        BlockExpr::var("kvh").cast(ScalarType::U64),
                                    )
                                    .bin(
                                        BlockBinaryOp::Mul,
                                        BlockExpr::var("head_dim").cast(ScalarType::U64),
                                    ),
                            ),
                        },
                        BlockStmt::Let {
                            name: "dot_loc".to_owned(),
                            ty: BlockType::scalar(ScalarType::F32),
                            expr: BlockExpr::f32_lit(0.0),
                        },
                        BlockStmt::LanePredicated {
                            cond: BlockExpr::var("r_ok"),
                            body: vec![LaneStmt::For {
                                var: "j".to_owned(),
                                ty: ScalarType::U32,
                                start: BlockExpr::u32_lit(0),
                                end: BlockExpr::u32_lit(4),
                                step: ForStep::Add(BlockExpr::u32_lit(1)),
                                unroll: Some(4),
                                body: vec![
                                    LaneStmt::Let {
                                        name: "d".to_owned(),
                                        ty: BlockType::scalar(ScalarType::U32),
                                        expr: lane.clone().bin(
                                            BlockBinaryOp::Add,
                                            BlockExpr::var("j")
                                                .bin(BlockBinaryOp::Mul, BlockExpr::u32_lit(32)),
                                        ),
                                    },
                                    LaneStmt::If {
                                        cond: BlockExpr::var("d")
                                            .bin(BlockBinaryOp::Lt, BlockExpr::var("head_dim")),
                                        then_body: vec![LaneStmt::Assign {
                                            name: "dot_loc".to_owned(),
                                            expr: BlockExpr::fma(
                                                BlockExpr::Load {
                                                    space: MemSpace::Register,
                                                    buf: "qv".to_owned(),
                                                    elem_ty: ScalarType::F32,
                                                    index: Box::new(BlockExpr::var("j")),
                                                    scope: AccessScope::DisjointPerLane,
                                                    align: AlignProof::Unaligned,
                                                },
                                                decode_kv_expr(
                                                    spec.kv_enc,
                                                    BlockExpr::load_global(
                                                        "kv_k",
                                                        kv_scalar,
                                                        BlockExpr::var("kv_base").bin(
                                                            BlockBinaryOp::Add,
                                                            BlockExpr::var("d")
                                                                .cast(ScalarType::U64),
                                                        ),
                                                    ),
                                                ),
                                                BlockExpr::var("dot_loc"),
                                            ),
                                        }],
                                        else_body: Vec::new(),
                                    },
                                ],
                            }],
                        },
                        BlockStmt::Let {
                            name: "sc".to_owned(),
                            ty: BlockType::scalar(ScalarType::F32),
                            expr: BlockExpr::WarpReduce {
                                op: BlockReduceOp::Sum,
                                value: Box::new(BlockExpr::var("dot_loc")),
                            },
                        },
                        BlockStmt::Let {
                            name: "m_new".to_owned(),
                            ty: BlockType::scalar(ScalarType::F32),
                            expr: BlockExpr::var("m_run")
                                .bin(BlockBinaryOp::Max, BlockExpr::var("sc")),
                        },
                        BlockStmt::Let {
                            name: "alpha".to_owned(),
                            ty: BlockType::scalar(ScalarType::F32),
                            expr: BlockExpr::select(
                                BlockExpr::var("l_run")
                                    .bin(BlockBinaryOp::Gt, BlockExpr::f32_lit(0.0)),
                                BlockExpr::var("m_run")
                                    .bin(BlockBinaryOp::Sub, BlockExpr::var("m_new"))
                                    .unary(BlockUnaryOp::Exp),
                                BlockExpr::f32_lit(0.0),
                            ),
                        },
                        BlockStmt::Let {
                            name: "pw".to_owned(),
                            ty: BlockType::scalar(ScalarType::F32),
                            expr: BlockExpr::var("sc")
                                .bin(BlockBinaryOp::Sub, BlockExpr::var("m_new"))
                                .unary(BlockUnaryOp::Exp),
                        },
                        BlockStmt::LanePredicated {
                            cond: BlockExpr::var("r_ok"),
                            body: vec![LaneStmt::For {
                                var: "j".to_owned(),
                                ty: ScalarType::U32,
                                start: BlockExpr::u32_lit(0),
                                end: BlockExpr::u32_lit(4),
                                step: ForStep::Add(BlockExpr::u32_lit(1)),
                                unroll: Some(4),
                                body: vec![
                                    LaneStmt::Let {
                                        name: "d".to_owned(),
                                        ty: BlockType::scalar(ScalarType::U32),
                                        expr: lane.clone().bin(
                                            BlockBinaryOp::Add,
                                            BlockExpr::var("j")
                                                .bin(BlockBinaryOp::Mul, BlockExpr::u32_lit(32)),
                                        ),
                                    },
                                    LaneStmt::If {
                                        cond: BlockExpr::var("d")
                                            .bin(BlockBinaryOp::Lt, BlockExpr::var("head_dim")),
                                        then_body: vec![LaneStmt::Store {
                                            space: MemSpace::Register,
                                            buf: "o_run".to_owned(),
                                            elem_ty: ScalarType::F32,
                                            index: BlockExpr::var("j"),
                                            value: BlockExpr::fma(
                                                decode_kv_expr(
                                                    spec.kv_enc,
                                                    BlockExpr::load_global(
                                                        "kv_v",
                                                        kv_scalar,
                                                        BlockExpr::var("kv_base").bin(
                                                            BlockBinaryOp::Add,
                                                            BlockExpr::var("d")
                                                                .cast(ScalarType::U64),
                                                        ),
                                                    ),
                                                ),
                                                BlockExpr::var("pw"),
                                                BlockExpr::Load {
                                                    space: MemSpace::Register,
                                                    buf: "o_run".to_owned(),
                                                    elem_ty: ScalarType::F32,
                                                    index: Box::new(BlockExpr::var("j")),
                                                    scope: AccessScope::DisjointPerLane,
                                                    align: AlignProof::Unaligned,
                                                }
                                                .bin(BlockBinaryOp::Mul, BlockExpr::var("alpha")),
                                            ),
                                            scope: AccessScope::DisjointPerLane,
                                            align: AlignProof::Unaligned,
                                        }],
                                        else_body: Vec::new(),
                                    },
                                ],
                            }],
                        },
                        BlockStmt::Assign {
                            name: "l_run".to_owned(),
                            expr: BlockExpr::fma(
                                BlockExpr::var("l_run"),
                                BlockExpr::var("alpha"),
                                BlockExpr::var("pw"),
                            ),
                        },
                        BlockStmt::Assign {
                            name: "m_run".to_owned(),
                            expr: BlockExpr::var("m_new"),
                        },
                    ],
                },
                BlockStmt::LanePredicated {
                    cond: BlockExpr::var("r_ok"),
                    body: vec![
                        LaneStmt::Let {
                            name: "slot_out".to_owned(),
                            ty: BlockType::scalar(ScalarType::U64),
                            expr: BlockExpr::var("row")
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
                                )
                                .bin(
                                    BlockBinaryOp::Add,
                                    BlockExpr::var("sp").cast(ScalarType::U64),
                                ),
                        },
                        LaneStmt::For {
                            var: "j".to_owned(),
                            ty: ScalarType::U32,
                            start: BlockExpr::u32_lit(0),
                            end: BlockExpr::u32_lit(4),
                            step: ForStep::Add(BlockExpr::u32_lit(1)),
                            unroll: Some(4),
                            body: vec![
                                LaneStmt::Let {
                                    name: "d".to_owned(),
                                    ty: BlockType::scalar(ScalarType::U32),
                                    expr: lane.clone().bin(
                                        BlockBinaryOp::Add,
                                        BlockExpr::var("j")
                                            .bin(BlockBinaryOp::Mul, BlockExpr::u32_lit(32)),
                                    ),
                                },
                                LaneStmt::If {
                                    cond: BlockExpr::var("d")
                                        .bin(BlockBinaryOp::Lt, BlockExpr::var("head_dim")),
                                    then_body: vec![LaneStmt::Store {
                                        space: MemSpace::Global,
                                        buf: "part_o".to_owned(),
                                        elem_ty: ScalarType::F32,
                                        index: BlockExpr::var("slot_out")
                                            .bin(
                                                BlockBinaryOp::Mul,
                                                BlockExpr::var("head_dim").cast(ScalarType::U64),
                                            )
                                            .bin(
                                                BlockBinaryOp::Add,
                                                BlockExpr::var("d").cast(ScalarType::U64),
                                            ),
                                        value: BlockExpr::Load {
                                            space: MemSpace::Register,
                                            buf: "o_run".to_owned(),
                                            elem_ty: ScalarType::F32,
                                            index: Box::new(BlockExpr::var("j")),
                                            scope: AccessScope::DisjointPerLane,
                                            align: AlignProof::Unaligned,
                                        },
                                        scope: AccessScope::CrossWarp,
                                        align: AlignProof::Unaligned,
                                    }],
                                    else_body: Vec::new(),
                                },
                            ],
                        },
                        LaneStmt::If {
                            cond: lane.bin(BlockBinaryOp::Eq, BlockExpr::u32_lit(0)),
                            then_body: vec![
                                LaneStmt::Store {
                                    space: MemSpace::Global,
                                    buf: "part_ml".to_owned(),
                                    elem_ty: ScalarType::F32,
                                    index: BlockExpr::var("slot_out")
                                        .bin(BlockBinaryOp::Mul, BlockExpr::u64_lit(2)),
                                    value: BlockExpr::select(
                                        BlockExpr::var("l_run")
                                            .bin(BlockBinaryOp::Gt, BlockExpr::f32_lit(0.0)),
                                        BlockExpr::var("m_run"),
                                        BlockExpr::f32_lit(-1e30),
                                    ),
                                    scope: AccessScope::CrossWarp,
                                    align: AlignProof::Unaligned,
                                },
                                LaneStmt::Store {
                                    space: MemSpace::Global,
                                    buf: "part_ml".to_owned(),
                                    elem_ty: ScalarType::F32,
                                    index: BlockExpr::var("slot_out")
                                        .bin(BlockBinaryOp::Mul, BlockExpr::u64_lit(2))
                                        .bin(BlockBinaryOp::Add, BlockExpr::u64_lit(1)),
                                    value: BlockExpr::var("l_run"),
                                    scope: AccessScope::CrossWarp,
                                    align: AlignProof::Unaligned,
                                },
                            ],
                            else_body: Vec::new(),
                        },
                    ],
                },
            ],
        },
    ];

    mk_kernel(name, abi, launch, Vec::new(), body)
}

// ============================================================================
// 6. TiledGemmSpec: laminar_gemm_bf16_small_n (BM=2, BN=4, 256-thread K-reduce)
// ============================================================================

/// Builds `BlockKernel` for `laminar_gemm_bf16_small_n` (`is_u32_bf16() && bm <= 4 && bn <= 8`).
#[expect(
    clippy::too_many_lines,
    reason = "Encodes BM=2 x BN=4 K-reduction BF16 GEMM with 2-level BlockReduce across 256 threads."
)]
pub(crate) fn build_gemm_bf16_small_n(
    name: &str,
    abi: KernelAbi,
    launch: LaunchGeometry,
) -> BlockKernel {
    let threads = launch.block_dim[0];
    let tid = BlockExpr::Builtin(BlockBuiltin::ThreadIdxX);
    let bdim = BlockExpr::Builtin(BlockBuiltin::BlockDimX);

    let mut body = vec![
        BlockStmt::Let {
            name: "n0".to_owned(),
            ty: BlockType::scalar(ScalarType::U32),
            expr: BlockExpr::Builtin(BlockBuiltin::BlockIdxX)
                .bin(BlockBinaryOp::Mul, BlockExpr::u32_lit(4)),
        },
        BlockStmt::Let {
            name: "m0".to_owned(),
            ty: BlockType::scalar(ScalarType::U32),
            expr: BlockExpr::Builtin(BlockBuiltin::BlockIdxY)
                .bin(BlockBinaryOp::Mul, BlockExpr::u32_lit(2)),
        },
        BlockStmt::UniformEarlyReturn {
            cond: BlockExpr::var("n0")
                .bin(BlockBinaryOp::Ge, BlockExpr::var("n"))
                .bin(
                    BlockBinaryOp::Or,
                    BlockExpr::var("m0").bin(BlockBinaryOp::Ge, BlockExpr::var("m")),
                ),
        },
        BlockStmt::Let {
            name: "x0_base".to_owned(),
            ty: BlockType::scalar(ScalarType::U64),
            expr: BlockExpr::var("m0").cast(ScalarType::U64).bin(
                BlockBinaryOp::Mul,
                BlockExpr::var("k").cast(ScalarType::U64),
            ),
        },
        BlockStmt::Let {
            name: "x1_base".to_owned(),
            ty: BlockType::scalar(ScalarType::U64),
            expr: BlockExpr::var("m0")
                .bin(BlockBinaryOp::Add, BlockExpr::u32_lit(1))
                .bin(
                    BlockBinaryOp::Min,
                    BlockExpr::var("m").bin(BlockBinaryOp::Sub, BlockExpr::u32_lit(1)),
                )
                .cast(ScalarType::U64)
                .bin(
                    BlockBinaryOp::Mul,
                    BlockExpr::var("k").cast(ScalarType::U64),
                ),
        },
    ];

    for ni in 0u32..4 {
        body.push(BlockStmt::Let {
            name: format!("w{ni}_base"),
            ty: BlockType::scalar(ScalarType::U64),
            expr: BlockExpr::var("n0")
                .bin(BlockBinaryOp::Add, BlockExpr::u32_lit(ni))
                .bin(
                    BlockBinaryOp::Min,
                    BlockExpr::var("n").bin(BlockBinaryOp::Sub, BlockExpr::u32_lit(1)),
                )
                .cast(ScalarType::U64)
                .bin(
                    BlockBinaryOp::Mul,
                    BlockExpr::var("k").cast(ScalarType::U64),
                ),
        });
    }

    for mi in 0u32..2 {
        for ni in 0u32..4 {
            body.push(BlockStmt::Let {
                name: format!("a{mi}{ni}"),
                ty: BlockType::scalar(ScalarType::F32),
                expr: BlockExpr::f32_lit(0.0),
            });
        }
    }

    let mut k_body = vec![
        LaneStmt::Let {
            name: "xv0".to_owned(),
            ty: BlockType::scalar(ScalarType::F32),
            expr: BlockExpr::load_global(
                "x",
                ScalarType::Bf16,
                BlockExpr::var("x0_base").bin(
                    BlockBinaryOp::Add,
                    BlockExpr::var("c").cast(ScalarType::U64),
                ),
            )
            .codec(CodecConvertOp::Bf16ToF32),
        },
        LaneStmt::Let {
            name: "xv1".to_owned(),
            ty: BlockType::scalar(ScalarType::F32),
            expr: BlockExpr::load_global(
                "x",
                ScalarType::Bf16,
                BlockExpr::var("x1_base").bin(
                    BlockBinaryOp::Add,
                    BlockExpr::var("c").cast(ScalarType::U64),
                ),
            )
            .codec(CodecConvertOp::Bf16ToF32),
        },
    ];
    for ni in 0u32..4 {
        let wv = format!("wv{ni}");
        k_body.push(LaneStmt::Let {
            name: wv.clone(),
            ty: BlockType::scalar(ScalarType::F32),
            expr: BlockExpr::load_global(
                "w",
                ScalarType::Bf16,
                BlockExpr::var(format!("w{ni}_base")).bin(
                    BlockBinaryOp::Add,
                    BlockExpr::var("c").cast(ScalarType::U64),
                ),
            )
            .codec(CodecConvertOp::Bf16ToF32),
        });
        k_body.push(LaneStmt::Assign {
            name: format!("a0{ni}"),
            expr: BlockExpr::fma(
                BlockExpr::var("xv0"),
                BlockExpr::var(&wv),
                BlockExpr::var(format!("a0{ni}")),
            ),
        });
        k_body.push(LaneStmt::Assign {
            name: format!("a1{ni}"),
            expr: BlockExpr::fma(
                BlockExpr::var("xv1"),
                BlockExpr::var(&wv),
                BlockExpr::var(format!("a1{ni}")),
            ),
        });
    }

    body.push(BlockStmt::LaneFor {
        var: "c".to_owned(),
        ty: ScalarType::U32,
        start: tid.clone(),
        end: BlockExpr::var("k"),
        step: ForStep::Add(bdim),
        unroll: None,
        body: k_body,
    });

    for mi in 0u32..2 {
        for ni in 0u32..4 {
            body.push(BlockStmt::BlockReduce {
                dst: format!("tot{mi}{ni}"),
                op: BlockReduceOp::Sum,
                value: BlockExpr::var(format!("a{mi}{ni}")),
                scratch: "s_red".to_owned(),
                width: threads,
                trailing_barrier: false,
            });
        }
    }

    let mut store_stmts = Vec::new();
    for mi in 0u32..2 {
        for ni in 0u32..4 {
            store_stmts.push(LaneStmt::If {
                cond: BlockExpr::var("m0")
                    .bin(BlockBinaryOp::Add, BlockExpr::u32_lit(mi))
                    .bin(BlockBinaryOp::Lt, BlockExpr::var("m"))
                    .bin(
                        BlockBinaryOp::And,
                        BlockExpr::var("n0")
                            .bin(BlockBinaryOp::Add, BlockExpr::u32_lit(ni))
                            .bin(BlockBinaryOp::Lt, BlockExpr::var("n")),
                    ),
                then_body: vec![LaneStmt::Store {
                    space: MemSpace::Global,
                    buf: "y".to_owned(),
                    elem_ty: ScalarType::Bf16,
                    index: BlockExpr::var("m0")
                        .bin(BlockBinaryOp::Add, BlockExpr::u32_lit(mi))
                        .cast(ScalarType::U64)
                        .bin(
                            BlockBinaryOp::Mul,
                            BlockExpr::var("n").cast(ScalarType::U64),
                        )
                        .bin(
                            BlockBinaryOp::Add,
                            BlockExpr::var("n0")
                                .bin(BlockBinaryOp::Add, BlockExpr::u32_lit(ni))
                                .cast(ScalarType::U64),
                        ),
                    value: BlockExpr::var(format!("tot{mi}{ni}")).codec(CodecConvertOp::F32ToBf16),
                    scope: AccessScope::CrossWarp,
                    align: AlignProof::Unaligned,
                }],
                else_body: Vec::new(),
            });
        }
    }

    body.push(BlockStmt::LanePredicated {
        cond: tid.bin(BlockBinaryOp::Eq, BlockExpr::u32_lit(0)),
        body: store_stmts,
    });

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
// 7. TiledGemmSpec: Strided-I/O SIMT GEMVs (BF16 / MXFP8 / INT8 -> BF16 / F32)
// ============================================================================

/// Builds `BlockKernel` for strided-slice multi-row SIMT GEMV (`is_strided_io() && bm <= 8`).
#[expect(
    clippy::too_many_lines,
    reason = "Parameterizes BF16, MXFP8 (UE8M0+E4M3 block-32), and per-row symmetric INT8 strided-I/O GEMVs."
)]
pub(crate) fn build_strided_io_gemv(
    name: &str,
    abi: KernelAbi,
    launch: LaunchGeometry,
    spec: &TiledGemmSpec,
) -> BlockKernel {
    let warp = BlockExpr::Builtin(BlockBuiltin::WarpId);
    let lane = BlockExpr::Builtin(BlockBuiltin::LaneId);
    let out_f32 = spec.out_enc == QuantEncoding::F32;
    let out_scalar = if out_f32 {
        ScalarType::F32
    } else {
        ScalarType::Bf16
    };

    let row0_expr = if spec.bm >= 8 {
        BlockExpr::Builtin(BlockBuiltin::BlockIdxY).bin(BlockBinaryOp::Mul, BlockExpr::u32_lit(8))
    } else {
        BlockExpr::u32_lit(0)
    };

    let accum_stmts: Vec<LaneStmt> = match spec.weight_enc {
        QuantEncoding::Bf16 => vec![LaneStmt::For {
            var: "c".to_owned(),
            ty: ScalarType::U32,
            start: lane.clone(),
            end: BlockExpr::var("k"),
            step: ForStep::Add(BlockExpr::u32_lit(32)),
            unroll: None,
            body: vec![LaneStmt::Assign {
                name: "acc".to_owned(),
                expr: BlockExpr::fma(
                    BlockExpr::load_global(
                        "x",
                        ScalarType::Bf16,
                        BlockExpr::var("x_base").bin(
                            BlockBinaryOp::Add,
                            BlockExpr::var("c").cast(ScalarType::U64),
                        ),
                    )
                    .codec(CodecConvertOp::Bf16ToF32),
                    BlockExpr::load_global(
                        "w",
                        ScalarType::Bf16,
                        BlockExpr::var("w_base").bin(
                            BlockBinaryOp::Add,
                            BlockExpr::var("c").cast(ScalarType::U64),
                        ),
                    )
                    .codec(CodecConvertOp::Bf16ToF32),
                    BlockExpr::var("acc"),
                ),
            }],
        }],
        QuantEncoding::Mxfp8 => vec![
            LaneStmt::Let {
                name: "n_blk".to_owned(),
                ty: BlockType::scalar(ScalarType::U32),
                expr: BlockExpr::var("k").bin(BlockBinaryOp::Shr, BlockExpr::u32_lit(5)),
            },
            LaneStmt::Let {
                name: "ws_base".to_owned(),
                ty: BlockType::scalar(ScalarType::U64),
                expr: BlockExpr::var("safe_n").cast(ScalarType::U64).bin(
                    BlockBinaryOp::Mul,
                    BlockExpr::var("n_blk").cast(ScalarType::U64),
                ),
            },
            LaneStmt::For {
                var: "b".to_owned(),
                ty: ScalarType::U32,
                start: BlockExpr::u32_lit(0),
                end: BlockExpr::var("n_blk"),
                step: ForStep::Add(BlockExpr::u32_lit(1)),
                unroll: None,
                body: vec![
                    LaneStmt::Let {
                        name: "sc".to_owned(),
                        ty: BlockType::scalar(ScalarType::F32),
                        expr: BlockExpr::load_global(
                            "w_s",
                            ScalarType::U8,
                            BlockExpr::var("ws_base").bin(
                                BlockBinaryOp::Add,
                                BlockExpr::var("b").cast(ScalarType::U64),
                            ),
                        )
                        .codec(CodecConvertOp::Ue8m0ToF32),
                    },
                    LaneStmt::Let {
                        name: "elem".to_owned(),
                        ty: BlockType::scalar(ScalarType::U64),
                        expr: BlockExpr::var("b")
                            .bin(BlockBinaryOp::Shl, BlockExpr::u32_lit(5))
                            .bin(BlockBinaryOp::Add, lane.clone())
                            .cast(ScalarType::U64),
                    },
                    LaneStmt::Assign {
                        name: "acc".to_owned(),
                        expr: BlockExpr::fma(
                            BlockExpr::load_global(
                                "w_q",
                                ScalarType::U8,
                                BlockExpr::var("w_base")
                                    .bin(BlockBinaryOp::Add, BlockExpr::var("elem")),
                            )
                            .codec(CodecConvertOp::E4m3ToF32)
                            .bin(
                                BlockBinaryOp::Mul,
                                BlockExpr::load_global(
                                    "x",
                                    ScalarType::Bf16,
                                    BlockExpr::var("x_base")
                                        .bin(BlockBinaryOp::Add, BlockExpr::var("elem")),
                                )
                                .codec(CodecConvertOp::Bf16ToF32),
                            ),
                            BlockExpr::var("sc"),
                            BlockExpr::var("acc"),
                        ),
                    },
                ],
            },
        ],
        QuantEncoding::Int8 => vec![LaneStmt::For {
            var: "c".to_owned(),
            ty: ScalarType::U32,
            start: lane.clone(),
            end: BlockExpr::var("k"),
            step: ForStep::Add(BlockExpr::u32_lit(32)),
            unroll: None,
            body: vec![LaneStmt::Assign {
                name: "acc".to_owned(),
                expr: BlockExpr::fma(
                    BlockExpr::load_global(
                        "w_q",
                        ScalarType::I8,
                        BlockExpr::var("w_base").bin(
                            BlockBinaryOp::Add,
                            BlockExpr::var("c").cast(ScalarType::U64),
                        ),
                    )
                    .cast(ScalarType::F32),
                    BlockExpr::load_global(
                        "x",
                        ScalarType::Bf16,
                        BlockExpr::var("x_base").bin(
                            BlockBinaryOp::Add,
                            BlockExpr::var("c").cast(ScalarType::U64),
                        ),
                    )
                    .codec(CodecConvertOp::Bf16ToF32),
                    BlockExpr::var("acc"),
                ),
            }],
        }],
        _ => Vec::new(),
    };

    let scaled_s = if spec.weight_enc == QuantEncoding::Int8 {
        BlockExpr::var("s_raw").bin(
            BlockBinaryOp::Mul,
            BlockExpr::load_global(
                "w_s",
                ScalarType::F32,
                BlockExpr::var("safe_n").cast(ScalarType::U64),
            ),
        )
    } else {
        BlockExpr::var("s_raw")
    };
    let store_val = if out_f32 {
        scaled_s
    } else {
        scaled_s.codec(CodecConvertOp::F32ToBf16)
    };

    let body = vec![
        BlockStmt::Let {
            name: "n_base".to_owned(),
            ty: BlockType::scalar(ScalarType::U32),
            expr: BlockExpr::Builtin(BlockBuiltin::BlockIdxX)
                .bin(BlockBinaryOp::Mul, BlockExpr::u32_lit(4)),
        },
        BlockStmt::Let {
            name: "row0".to_owned(),
            ty: BlockType::scalar(ScalarType::U32),
            expr: row0_expr,
        },
        BlockStmt::UniformEarlyReturn {
            cond: BlockExpr::var("row0")
                .bin(BlockBinaryOp::Ge, BlockExpr::var("m"))
                .bin(
                    BlockBinaryOp::Or,
                    BlockExpr::var("n_base").bin(BlockBinaryOp::Ge, BlockExpr::var("n")),
                ),
        },
        BlockStmt::Let {
            name: "rows".to_owned(),
            ty: BlockType::scalar(ScalarType::U32),
            expr: BlockExpr::var("m")
                .bin(BlockBinaryOp::Sub, BlockExpr::var("row0"))
                .bin(BlockBinaryOp::Min, BlockExpr::u32_lit(8)),
        },
        BlockStmt::Let {
            name: "out_n".to_owned(),
            ty: BlockType::scalar(ScalarType::U32),
            expr: BlockExpr::var("n_base").bin(BlockBinaryOp::Add, warp),
        },
        BlockStmt::Let {
            name: "n_ok".to_owned(),
            ty: BlockType::scalar(ScalarType::Bool),
            expr: BlockExpr::var("out_n").bin(BlockBinaryOp::Lt, BlockExpr::var("n")),
        },
        BlockStmt::Let {
            name: "safe_n".to_owned(),
            ty: BlockType::scalar(ScalarType::U32),
            expr: BlockExpr::select(
                BlockExpr::var("n_ok"),
                BlockExpr::var("out_n"),
                BlockExpr::u32_lit(0),
            ),
        },
        BlockStmt::Let {
            name: "w_base".to_owned(),
            ty: BlockType::scalar(ScalarType::U64),
            expr: BlockExpr::var("safe_n").cast(ScalarType::U64).bin(
                BlockBinaryOp::Mul,
                BlockExpr::var("k").cast(ScalarType::U64),
            ),
        },
        BlockStmt::UniformFor {
            var: "r".to_owned(),
            ty: ScalarType::U32,
            start: BlockExpr::u32_lit(0),
            end: BlockExpr::var("rows"),
            step: ForStep::Add(BlockExpr::u32_lit(1)),
            unroll: None,
            body: vec![
                BlockStmt::Let {
                    name: "x_base".to_owned(),
                    ty: BlockType::scalar(ScalarType::U64),
                    expr: BlockExpr::var("row0")
                        .bin(BlockBinaryOp::Add, BlockExpr::var("r"))
                        .cast(ScalarType::U64)
                        .bin(
                            BlockBinaryOp::Mul,
                            BlockExpr::var("x_stride").cast(ScalarType::U64),
                        )
                        .bin(
                            BlockBinaryOp::Add,
                            BlockExpr::var("x_col_offset").cast(ScalarType::U64),
                        ),
                },
                BlockStmt::Let {
                    name: "acc".to_owned(),
                    ty: BlockType::scalar(ScalarType::F32),
                    expr: BlockExpr::f32_lit(0.0),
                },
                BlockStmt::LanePredicated {
                    cond: BlockExpr::var("n_ok"),
                    body: accum_stmts,
                },
                BlockStmt::Let {
                    name: "s_raw".to_owned(),
                    ty: BlockType::scalar(ScalarType::F32),
                    expr: BlockExpr::WarpReduce {
                        op: BlockReduceOp::Sum,
                        value: Box::new(BlockExpr::var("acc")),
                    },
                },
                BlockStmt::LanePredicated {
                    cond: BlockExpr::var("n_ok").bin(
                        BlockBinaryOp::And,
                        lane.bin(BlockBinaryOp::Eq, BlockExpr::u32_lit(0)),
                    ),
                    body: vec![LaneStmt::Store {
                        space: MemSpace::Global,
                        buf: "y".to_owned(),
                        elem_ty: out_scalar,
                        index: BlockExpr::var("row0")
                            .bin(BlockBinaryOp::Add, BlockExpr::var("r"))
                            .cast(ScalarType::U64)
                            .bin(
                                BlockBinaryOp::Mul,
                                BlockExpr::var("y_stride").cast(ScalarType::U64),
                            )
                            .bin(
                                BlockBinaryOp::Add,
                                BlockExpr::var("y_col_offset").cast(ScalarType::U64),
                            )
                            .bin(
                                BlockBinaryOp::Add,
                                BlockExpr::var("safe_n").cast(ScalarType::U64),
                            ),
                        value: store_val,
                        scope: AccessScope::CrossWarp,
                        align: AlignProof::Unaligned,
                    }],
                },
            ],
        },
    ];

    mk_kernel(name, abi, launch, Vec::new(), body)
}
