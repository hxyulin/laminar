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

use crate::dsl::{
    abi::KernelAbi,
    attention_ir::{AttentionBatchMode, AttentionSpec, OutputGateKind, PosEncKind, QkNormKind},
    block_dsl::{
        assign, bdim_x, bid_x, bid_y, bid_z, block_reduce_sum, early_return_if, f32_lit, fma,
        grid_stride_for, l_add_assign, l_assign, l_fma_assign, l_for_u32, l_for_u32_unroll,
        l_let_bf16, l_let_f32, l_let_u32, l_let_u64, l_let_vec, l_store_bf16, l_store_bf16_raw,
        l_store_f32, l_store_global, l_store_local, l_store_u8, l_when, lane_id, lane_pred,
        let_bool, let_f16, let_f32, let_u32, let_u64, load_bf16, load_bf16_raw, load_e4m3,
        load_f32, load_global, load_local_f32, load_u32, load_ue8m0, local_array, mk_kernel,
        select, tid_x, u32_lit, u64_lit, uniform_for_u32, uniform_if, var, warp_id,
        warp_reduce_max, warp_reduce_sum, warp_shfl_xor,
    },
    block_ir::{
        AlignProof, BlockExpr, BlockKernel, BlockStmt, ForStep, LaneStmt, LaunchGeometry, MemSpace,
        ScalarType, SharedAlloc, VecLoadStore,
    },
    spec::QuantEncoding,
    tiled_gemm_ir::TiledGemmSpec,
};

fn kv_storage_scalar(enc: QuantEncoding) -> ScalarType {
    match enc {
        QuantEncoding::F16 => ScalarType::F16,
        QuantEncoding::Fp8E4m3 => ScalarType::U8,
        QuantEncoding::Int8 => ScalarType::I8,
        _ => ScalarType::Bf16,
    }
}

fn encode_kv_expr(enc: QuantEncoding, val: BlockExpr) -> BlockExpr {
    match enc {
        QuantEncoding::F16 => val.f32_to_f16(),
        QuantEncoding::Fp8E4m3 => val.f32_to_e4m3(),
        QuantEncoding::Int8 => BlockExpr::Cast {
            expr: Box::new(val),
            to: ScalarType::I8,
        },
        _ => val.f32_to_bf16(),
    }
}

fn decode_kv_expr(enc: QuantEncoding, raw: BlockExpr) -> BlockExpr {
    match enc {
        QuantEncoding::F16 => raw.f16_to_f32(),
        QuantEncoding::Fp8E4m3 => raw.e4m3_to_f32(),
        QuantEncoding::Int8 => raw.to_f32(),
        _ => raw.bf16_to_f32(),
    }
}

fn lane_for_u32_unroll(
    var_name: impl Into<String>,
    start: BlockExpr,
    end: BlockExpr,
    step: BlockExpr,
    unroll: u32,
    body: Vec<LaneStmt>,
) -> BlockStmt {
    BlockStmt::LaneFor {
        var: var_name.into(),
        ty: ScalarType::U32,
        start,
        end,
        step: ForStep::Add(step),
        unroll: Some(unroll),
        body,
    }
}

fn batch_pos_and_slot_base(batched: bool) -> (BlockExpr, BlockExpr) {
    let pos_expr = if batched {
        load_u32("pos_ids", var("row").to_u64())
    } else {
        var("pos0") + var("row")
    };
    let slot_base_expr = if batched {
        var("row").to_u64() * var("slot_kv_stride").to_u64()
    } else {
        u64_lit(0)
    };
    (pos_expr, slot_base_expr)
}

fn rope_freq_expr(d_var: &str) -> BlockExpr {
    var("pos").to_f32()
        * var("rope_theta").pow((-(var(d_var) * u32_lit(2)).to_f32()) / var("head_dim").to_f32())
}

fn rope_rotate_if(d_var: &str) -> LaneStmt {
    l_when(
        var("use_rope").ne_val(u32_lit(0)),
        vec![
            l_let_f32("freq", rope_freq_expr(d_var)),
            l_let_f32("cs", var("freq").cos()),
            l_let_f32("sn", var("freq").sin()),
            l_let_f32("r0", var("x0") * var("cs") - var("x1") * var("sn")),
            l_let_f32("r1", var("x1") * var("cs") + var("x0") * var("sn")),
            l_assign("x0", var("r0")),
            l_assign("x1", var("r1")),
        ],
    )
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
    let batched = spec.batch_mode == AttentionBatchMode::BatchedIndirect;
    let count_var = if batched { "batch" } else { "n_toks" };
    let kv_scalar = kv_storage_scalar(spec.kv_enc);
    let interleaved = spec.pos_enc == PosEncKind::RopeInterleaved;
    let has_norm = spec.qk_norm != QkNormKind::None;
    let (pos_expr, slot_base_expr) = batch_pos_and_slot_base(batched);

    let pair_i0 = |d_var: &str| -> BlockExpr {
        if interleaved {
            var(d_var) * u32_lit(2)
        } else {
            var(d_var)
        }
    };
    let pair_i1 = |d_var: &str| -> BlockExpr {
        if interleaved {
            var(d_var) * u32_lit(2) + u32_lit(1)
        } else {
            var(d_var) + var("half_d")
        }
    };
    let apply_norm_weight = |x_expr: BlockExpr, w_buf: &str, idx_expr: BlockExpr| -> BlockExpr {
        match spec.qk_norm {
            QkNormKind::None | QkNormKind::Weightless => x_expr,
            QkNormKind::Standard => x_expr * load_bf16(w_buf, idx_expr.to_u64()),
            QkNormKind::OnePlusW => x_expr * (f32_lit(1.0) + load_bf16(w_buf, idx_expr.to_u64())),
        }
    };

    // Q branch statements
    let mut q_branch = vec![let_u64(
        "q_off",
        (var("row").to_u64() * var("n_q").to_u64() + var("h_idx").to_u64())
            * var("head_dim").to_u64(),
    )];
    if has_norm {
        q_branch.extend([
            let_f32("ss_q", f32_lit(0.0)),
            grid_stride_for(
                "dq",
                tid_x(),
                var("half_d"),
                bdim_x(),
                vec![
                    l_let_f32("v0", load_bf16("q", var("q_off") + pair_i0("dq").to_u64())),
                    l_let_f32("v1", load_bf16("q", var("q_off") + pair_i1("dq").to_u64())),
                    l_assign(
                        "ss_q",
                        fma(var("v0"), var("v0"), fma(var("v1"), var("v1"), var("ss_q"))),
                    ),
                ],
            ),
            block_reduce_sum("tot_ss_q", var("ss_q"), "s_red", threads, false),
            let_f32(
                "inv_q",
                (var("tot_ss_q") / var("head_dim").to_f32() + var("eps")).rsqrt(),
            ),
        ]);
    }
    let q_x0_base = load_bf16("q", var("q_off") + pair_i0("dq2").to_u64());
    let q_x1_base = load_bf16("q", var("q_off") + pair_i1("dq2").to_u64());
    let q_x0_expr = if has_norm {
        apply_norm_weight(q_x0_base * var("inv_q"), "q_norm_w", pair_i0("dq2"))
    } else {
        q_x0_base
    };
    let q_x1_expr = if has_norm {
        apply_norm_weight(q_x1_base * var("inv_q"), "q_norm_w", pair_i1("dq2"))
    } else {
        q_x1_base
    };
    q_branch.push(grid_stride_for(
        "dq2",
        tid_x(),
        var("half_d"),
        bdim_x(),
        vec![
            l_let_f32("x0", q_x0_expr),
            l_let_f32("x1", q_x1_expr),
            rope_rotate_if("dq2"),
            l_store_bf16("q", var("q_off") + pair_i0("dq2").to_u64(), var("x0")),
            l_store_bf16("q", var("q_off") + pair_i1("dq2").to_u64(), var("x1")),
        ],
    ));

    // K/V branch statements
    let mut kv_branch = vec![
        let_u32("h_kv", var("h_idx") - var("n_q")),
        let_u64(
            "k_off",
            (var("row").to_u64() * var("n_kv").to_u64() + var("h_kv").to_u64())
                * var("head_dim").to_u64(),
        ),
        let_u32(
            "slot",
            select(
                var("is_ring").ne_val(u32_lit(0)),
                var("pos") % var("kv_cap"),
                var("pos"),
            ),
        ),
        let_u64(
            "dst_off",
            slot_base_expr
                + (var("slot").to_u64() * var("n_kv").to_u64() + var("h_kv").to_u64())
                    * var("head_dim").to_u64(),
        ),
    ];
    if has_norm {
        kv_branch.extend([
            let_f32("ss_k", f32_lit(0.0)),
            grid_stride_for(
                "dk",
                tid_x(),
                var("half_d"),
                bdim_x(),
                vec![
                    l_let_f32("kv0", load_bf16("k", var("k_off") + pair_i0("dk").to_u64())),
                    l_let_f32("kv1", load_bf16("k", var("k_off") + pair_i1("dk").to_u64())),
                    l_assign(
                        "ss_k",
                        fma(
                            var("kv0"),
                            var("kv0"),
                            fma(var("kv1"), var("kv1"), var("ss_k")),
                        ),
                    ),
                ],
            ),
            block_reduce_sum("tot_ss_k", var("ss_k"), "s_red", threads, false),
            let_f32(
                "inv_k",
                (var("tot_ss_k") / var("head_dim").to_f32() + var("eps")).rsqrt(),
            ),
        ]);
    }
    let k_x0_base = load_bf16("k", var("k_off") + pair_i0("dk2").to_u64());
    let k_x1_base = load_bf16("k", var("k_off") + pair_i1("dk2").to_u64());
    let k_x0_expr = if has_norm {
        apply_norm_weight(k_x0_base * var("inv_k"), "k_norm_w", pair_i0("dk2"))
    } else {
        k_x0_base
    };
    let k_x1_expr = if has_norm {
        apply_norm_weight(k_x1_base * var("inv_k"), "k_norm_w", pair_i1("dk2"))
    } else {
        k_x1_base
    };
    let v0_load = load_bf16_raw("v", var("k_off") + pair_i0("dk2").to_u64());
    let v1_load = load_bf16_raw("v", var("k_off") + pair_i1("dk2").to_u64());
    let kv_v0_val = if spec.kv_enc == QuantEncoding::Bf16 {
        v0_load
    } else {
        encode_kv_expr(spec.kv_enc, v0_load.bf16_to_f32())
    };
    let kv_v1_val = if spec.kv_enc == QuantEncoding::Bf16 {
        v1_load
    } else {
        encode_kv_expr(spec.kv_enc, v1_load.bf16_to_f32())
    };
    kv_branch.push(grid_stride_for(
        "dk2",
        tid_x(),
        var("half_d"),
        bdim_x(),
        vec![
            l_let_f32("x0", k_x0_expr),
            l_let_f32("x1", k_x1_expr),
            rope_rotate_if("dk2"),
            l_store_bf16("k", var("k_off") + pair_i0("dk2").to_u64(), var("x0")),
            l_store_bf16("k", var("k_off") + pair_i1("dk2").to_u64(), var("x1")),
            l_store_global(
                "kv_k",
                kv_scalar,
                var("dst_off") + pair_i0("dk2").to_u64(),
                encode_kv_expr(spec.kv_enc, var("x0")),
            ),
            l_store_global(
                "kv_k",
                kv_scalar,
                var("dst_off") + pair_i1("dk2").to_u64(),
                encode_kv_expr(spec.kv_enc, var("x1")),
            ),
            l_store_global(
                "kv_v",
                kv_scalar,
                var("dst_off") + pair_i0("dk2").to_u64(),
                kv_v0_val,
            ),
            l_store_global(
                "kv_v",
                kv_scalar,
                var("dst_off") + pair_i1("dk2").to_u64(),
                kv_v1_val,
            ),
        ],
    ));

    let body = vec![
        let_u32("h_idx", bid_x()),
        let_u32("row", bid_y()),
        early_return_if(
            var("row")
                .ge(var(count_var))
                .or(var("h_idx").ge(var("n_q") + var("n_kv"))),
        ),
        let_u32("half_d", var("head_dim") >> u32_lit(1)),
        let_u32("pos", pos_expr),
        uniform_if(var("h_idx").lt(var("n_q")), q_branch, kv_branch),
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

    let q_branch = vec![
        let_u64(
            "q_off",
            (var("t").to_u64() * var("n_q").to_u64() + var("h_idx").to_u64())
                * var("head_dim").to_u64(),
        ),
        let_f32("ss_q", f32_lit(0.0)),
        grid_stride_for(
            "dq",
            tid_x(),
            var("half_d"),
            bdim_x(),
            vec![
                l_let_f32("v0", load_bf16("q", var("q_off") + var("dq").to_u64())),
                l_let_f32(
                    "v1",
                    load_bf16("q", var("q_off") + (var("dq") + var("half_d")).to_u64()),
                ),
                l_assign(
                    "ss_q",
                    fma(var("v0"), var("v0"), fma(var("v1"), var("v1"), var("ss_q"))),
                ),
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
            var("half_d"),
            bdim_x(),
            vec![
                l_let_f32(
                    "x0",
                    load_bf16("q", var("q_off") + var("dq2").to_u64())
                        * var("inv_q")
                        * load_bf16("q_norm_w", var("dq2").to_u64()),
                ),
                l_let_f32(
                    "x1",
                    load_bf16("q", var("q_off") + (var("dq2") + var("half_d")).to_u64())
                        * var("inv_q")
                        * load_bf16("q_norm_w", (var("dq2") + var("half_d")).to_u64()),
                ),
                l_let_f32("freq", rope_freq_expr("dq2")),
                l_let_f32("cs", var("freq").cos()),
                l_let_f32("sn", var("freq").sin()),
                l_store_bf16(
                    "q",
                    var("q_off") + var("dq2").to_u64(),
                    var("x0") * var("cs") - var("x1") * var("sn"),
                ),
                l_store_bf16(
                    "q",
                    var("q_off") + (var("dq2") + var("half_d")).to_u64(),
                    var("x1") * var("cs") + var("x0") * var("sn"),
                ),
            ],
        ),
    ];

    let kv_branch = vec![
        let_u32(
            "h_kv",
            select(
                var("do_q").ne_val(u32_lit(0)),
                var("h_idx") - var("n_q"),
                var("h_idx"),
            ),
        ),
        let_u64(
            "k_off",
            (var("t").to_u64() * var("n_kv").to_u64() + var("h_kv").to_u64())
                * var("head_dim").to_u64(),
        ),
        let_u32(
            "slot",
            select(
                var("kv_cap").gt(u32_lit(0)),
                var("pos") % var("kv_cap"),
                var("pos"),
            ),
        ),
        let_u64(
            "dst_off",
            (var("slot").to_u64() * var("n_kv").to_u64() + var("h_kv").to_u64())
                * var("head_dim").to_u64(),
        ),
        let_f32("ss_k", f32_lit(0.0)),
        grid_stride_for(
            "dk",
            tid_x(),
            var("half_d"),
            bdim_x(),
            vec![
                l_let_f32("kv0", load_bf16("k", var("k_off") + var("dk").to_u64())),
                l_let_f32(
                    "kv1",
                    load_bf16("k", var("k_off") + (var("dk") + var("half_d")).to_u64()),
                ),
                l_assign(
                    "ss_k",
                    fma(
                        var("kv0"),
                        var("kv0"),
                        fma(var("kv1"), var("kv1"), var("ss_k")),
                    ),
                ),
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
            var("half_d"),
            bdim_x(),
            vec![
                l_let_f32(
                    "x0",
                    load_bf16("k", var("k_off") + var("dk2").to_u64())
                        * var("inv_k")
                        * load_bf16("k_norm_w", var("dk2").to_u64()),
                ),
                l_let_f32(
                    "x1",
                    load_bf16("k", var("k_off") + (var("dk2") + var("half_d")).to_u64())
                        * var("inv_k")
                        * load_bf16("k_norm_w", (var("dk2") + var("half_d")).to_u64()),
                ),
                l_let_f32("freq", rope_freq_expr("dk2")),
                l_let_f32("cs", var("freq").cos()),
                l_let_f32("sn", var("freq").sin()),
                l_let_bf16(
                    "b0",
                    (var("x0") * var("cs") - var("x1") * var("sn")).f32_to_bf16(),
                ),
                l_let_bf16(
                    "b1",
                    (var("x1") * var("cs") + var("x0") * var("sn")).f32_to_bf16(),
                ),
                l_store_bf16_raw("k", var("k_off") + var("dk2").to_u64(), var("b0")),
                l_store_bf16_raw(
                    "k",
                    var("k_off") + (var("dk2") + var("half_d")).to_u64(),
                    var("b1"),
                ),
                l_when(
                    var("write_kv").ne_val(u32_lit(0)),
                    vec![
                        l_store_bf16_raw("kv_k", var("dst_off") + var("dk2").to_u64(), var("b0")),
                        l_store_bf16_raw(
                            "kv_k",
                            var("dst_off") + (var("dk2") + var("half_d")).to_u64(),
                            var("b1"),
                        ),
                        l_store_bf16_raw(
                            "kv_v",
                            var("dst_off") + var("dk2").to_u64(),
                            load_bf16_raw("v", var("k_off") + var("dk2").to_u64()),
                        ),
                        l_store_bf16_raw(
                            "kv_v",
                            var("dst_off") + (var("dk2") + var("half_d")).to_u64(),
                            load_bf16_raw(
                                "v",
                                var("k_off") + (var("dk2") + var("half_d")).to_u64(),
                            ),
                        ),
                    ],
                ),
            ],
        ),
    ];

    let body = vec![
        let_u32("h_idx", bid_x()),
        let_u32("t", bid_y()),
        early_return_if(var("t").ge(var("n_toks"))),
        let_bool(
            "is_q",
            var("do_q")
                .ne_val(u32_lit(0))
                .and(var("h_idx").lt(var("n_q"))),
        ),
        let_u32(
            "max_h",
            select(
                var("do_q").ne_val(u32_lit(0)),
                var("n_q") + var("n_kv"),
                var("n_kv"),
            ),
        ),
        early_return_if(var("h_idx").ge(var("max_h"))),
        let_u32("half_d", var("head_dim") >> u32_lit(1)),
        let_u32("pos", var("pos0") + var("t")),
        uniform_if(var("is_q"), q_branch, kv_branch),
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
            let_u32("t", bid_y()),
            early_return_if(var("t").ge(var("num_tokens"))),
            let_u32("d", bid_x() * bdim_x() + tid_x()),
            lane_pred(
                var("d").lt(var("head_dim")),
                vec![
                    l_let_u64("src", var("t").to_u64() * var("qkv_stride").to_u64()),
                    l_let_u64(
                        "dst",
                        (var("start_pos") + var("t")).to_u64() * var("head_dim").to_u64()
                            + var("d").to_u64(),
                    ),
                    l_store_global(
                        "k_cache",
                        kv_scalar,
                        var("dst"),
                        load_bf16_raw(
                            "qkv",
                            var("src") + var("k_offset").to_u64() + var("d").to_u64(),
                        ),
                    ),
                    l_store_global(
                        "v_cache",
                        kv_scalar,
                        var("dst"),
                        load_bf16_raw(
                            "qkv",
                            var("src") + var("v_offset").to_u64() + var("d").to_u64(),
                        ),
                    ),
                ],
            ),
        ];
        return mk_kernel(name, abi, launch, Vec::new(), body);
    }

    // NVFP4 block-16 quantize + F16 scale (32 lanes x 8 elems = 256 head_dim).
    let make_store_branch = |q_buf: &str, s_buf: &str| -> Vec<BlockStmt> {
        vec![
            lane_for_u32_unroll(
                "j",
                u32_lit(0),
                u32_lit(4),
                u32_lit(1),
                4,
                vec![
                    l_let_f32("v_lo", load_local_f32("vals", var("j") * u32_lit(2))),
                    l_let_f32(
                        "v_hi",
                        load_local_f32("vals", var("j") * u32_lit(2) + u32_lit(1)),
                    ),
                    l_let_u32("n_lo", (var("v_lo") * var("inv_sc")).f32_to_e2m1()),
                    l_let_u32("n_hi", (var("v_hi") * var("inv_sc")).f32_to_e2m1()),
                    l_store_u8(
                        q_buf,
                        var("pos") * u64_lit(128)
                            + lane_id().to_u64() * u64_lit(4)
                            + var("j").to_u64(),
                        var("n_lo") | (var("n_hi") << u32_lit(4)),
                    ),
                ],
            ),
            lane_pred(
                (lane_id() & u32_lit(1)).eq_val(u32_lit(0)),
                vec![l_store_global(
                    s_buf,
                    ScalarType::F16,
                    var("pos") * u64_lit(16) + (lane_id() >> u32_lit(1)).to_u64(),
                    var("sc_h"),
                )],
            ),
        ]
    };

    let body = vec![
        let_u32("tok", bid_x()),
        let_u32("is_v", bid_y()),
        early_return_if(var("tok").ge(var("num_tokens"))),
        let_u64(
            "src_off",
            var("tok").to_u64() * var("qkv_stride").to_u64()
                + select(
                    var("is_v").eq_val(u32_lit(0)),
                    var("k_offset"),
                    var("v_offset"),
                )
                .to_u64()
                + lane_id().to_u64() * u64_lit(8),
        ),
        local_array("vals", ScalarType::F32, 8),
        let_f32("am", f32_lit(0.0)),
        lane_for_u32_unroll(
            "i",
            u32_lit(0),
            u32_lit(8),
            u32_lit(1),
            8,
            vec![
                l_let_f32("fv", load_bf16("qkv", var("src_off") + var("i").to_u64())),
                l_store_local("vals", ScalarType::F32, var("i"), var("fv")),
                l_assign("am", var("am").max(var("fv").abs())),
            ],
        ),
        let_f32("am_peer", warp_shfl_xor(var("am"), u32_lit(1))),
        assign("am", var("am").max(var("am_peer"))),
        let_f16("sc_h", (var("am") * f32_lit(1.0 / 6.0)).f32_to_f16()),
        let_f32("sc", var("sc_h").f16_to_f32()),
        let_f32(
            "inv_sc",
            select(
                var("sc").gt(f32_lit(1e-12)),
                f32_lit(1.0) / var("sc"),
                f32_lit(0.0),
            ),
        ),
        let_u64("pos", (var("start_pos") + var("tok")).to_u64()),
        uniform_if(
            var("is_v").eq_val(u32_lit(0)),
            make_store_branch("k_q", "k_s"),
            make_store_branch("v_q", "v_s"),
        ),
    ];

    mk_kernel(name, abi, launch, Vec::new(), body)
}

// ============================================================================
// 4. AttentionOp::DsaIdxKNormAppend (ml5_dsa_idx_k_norm_append_int4)
// ============================================================================

/// Builds `BlockKernel` for `AttentionOp::DsaIdxKNormAppend` (128-thread LayerNorm +
/// affine + block-32 symmetric INT4 quantize & nibble pack).
pub(crate) fn build_dsa_idx_k_norm_append(
    name: &str,
    abi: KernelAbi,
    launch: LaunchGeometry,
) -> BlockKernel {
    let threads = launch.block_dim[0];

    let body = vec![
        let_u32("row", bid_x()),
        early_return_if(var("row").ge(var("num_tokens"))),
        let_f32(
            "xv",
            load_bf16(
                "kw",
                var("row").to_u64() * var("kw_stride").to_u64() + tid_x().to_u64(),
            ),
        ),
        block_reduce_sum("tot_sum", var("xv"), "s_red", threads, false),
        let_f32("mean_v", var("tot_sum") * f32_lit(1.0 / 128.0)),
        let_f32("diff_v", var("xv") - var("mean_v")),
        block_reduce_sum(
            "tot_sq",
            var("diff_v") * var("diff_v"),
            "s_red",
            threads,
            false,
        ),
        let_f32(
            "inv_std",
            (var("tot_sq") * f32_lit(1.0 / 128.0) + var("eps")).rsqrt(),
        ),
        let_f32(
            "yv",
            fma(
                var("diff_v") * var("inv_std"),
                load_bf16("k_norm_w", tid_x().to_u64()),
                load_bf16("k_norm_b", tid_x().to_u64()),
            ),
        ),
        let_f32("amax", warp_reduce_max(var("yv").abs())),
        let_f16(
            "sc_h",
            (var("amax") * f32_lit(1.0 / 7.0))
                .max(f32_lit(1e-12))
                .f32_to_f16(),
        ),
        let_f32("sc", var("sc_h").f16_to_f32()),
        let_u64("dst_pos", var("start_pos").to_u64() + var("row").to_u64()),
        lane_pred(
            lane_id().eq_val(u32_lit(0)),
            vec![l_store_global(
                "idx_k_s",
                ScalarType::F16,
                var("dst_pos") * u64_lit(4) + warp_id().to_u64(),
                var("sc_h"),
            )],
        ),
        let_u32(
            "q_u",
            ((var("yv") / var("sc"))
                .round_even()
                .clamp(f32_lit(-7.0), f32_lit(7.0))
                + f32_lit(8.0))
            .to_u32(),
        ),
        let_u32("peer", warp_shfl_xor(var("q_u"), u32_lit(1))),
        lane_pred(
            (tid_x() & u32_lit(1)).eq_val(u32_lit(0)),
            vec![l_store_u8(
                "idx_k_q",
                var("dst_pos") * u64_lit(64) + (tid_x() >> u32_lit(1)).to_u64(),
                (var("q_u") & u32_lit(15)) | ((var("peer") & u32_lit(15)) << u32_lit(4)),
            )],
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
    let (pos_expr, slot_base_expr) = batch_pos_and_slot_base(batched);

    let mut store_elem_body = vec![l_let_f32(
        "res",
        select(
            var("l_run").gt(f32_lit(0.0)),
            load_local_f32("o_acc", var("j")) / var("l_run"),
            f32_lit(0.0),
        ),
    )];
    if spec.output_gate == OutputGateKind::SigmoidGate {
        store_elem_body.push(l_when(
            var("use_gate").ne_val(u32_lit(0)),
            vec![l_assign(
                "res",
                var("res") * load_bf16("gate", var("q_base") + var("d").to_u64()).sigmoid(),
            )],
        ));
    }
    store_elem_body.push(l_store_bf16(
        "out_y",
        var("q_base") + var("d").to_u64(),
        var("res"),
    ));

    let body = vec![
        let_u32("kvh", bid_x()),
        let_u32("row", bid_y()),
        early_return_if(var("kvh").ge(var("n_kv")).or(var("row").ge(var(count_var)))),
        let_u32("gqa", var("n_q") / var("n_kv")),
        let_u32("qh0", var("kvh") * var("gqa")),
        let_u32("q_pos", pos_expr),
        let_u32("end_pos", var("q_pos") + u32_lit(1)),
        let_u32(
            "start_pos",
            select(
                var("window")
                    .gt(u32_lit(0))
                    .and(var("end_pos").gt(var("window"))),
                var("end_pos") - var("window"),
                u32_lit(0),
            ),
        ),
        let_u64("slot_base", slot_base_expr),
        local_array("o_acc", ScalarType::F32, 4),
        uniform_for_u32(
            "base_r",
            u32_lit(0),
            var("gqa"),
            u32_lit(4),
            vec![
                let_u32("r", var("base_r") + warp_id()),
                let_bool("r_ok", var("r").lt(var("gqa"))),
                let_u32("qh", select(var("r_ok"), var("qh0") + var("r"), var("qh0"))),
                let_u64(
                    "q_base",
                    (var("row").to_u64() * var("n_q").to_u64() + var("qh").to_u64())
                        * var("head_dim").to_u64(),
                ),
                let_f32("m_run", f32_lit(-1e30)),
                let_f32("l_run", f32_lit(0.0)),
                lane_for_u32_unroll(
                    "z",
                    u32_lit(0),
                    u32_lit(4),
                    u32_lit(1),
                    4,
                    vec![l_store_local(
                        "o_acc",
                        ScalarType::F32,
                        var("z"),
                        f32_lit(0.0),
                    )],
                ),
                uniform_for_u32(
                    "p_idx",
                    var("start_pos"),
                    var("end_pos"),
                    u32_lit(1),
                    vec![
                        let_u32(
                            "slot",
                            select(
                                var("is_ring").ne_val(u32_lit(0)),
                                var("p_idx") % var("kv_cap"),
                                var("p_idx"),
                            ),
                        ),
                        let_u64(
                            "kv_base",
                            var("slot_base")
                                + (var("slot").to_u64() * var("n_kv").to_u64()
                                    + var("kvh").to_u64())
                                    * var("head_dim").to_u64(),
                        ),
                        let_f32("dot_v", f32_lit(0.0)),
                        lane_pred(
                            var("r_ok"),
                            vec![l_for_u32(
                                "d",
                                lane_id(),
                                var("head_dim"),
                                u32_lit(32),
                                vec![l_fma_assign(
                                    "dot_v",
                                    load_bf16("q", var("q_base") + var("d").to_u64())
                                        * var("scale"),
                                    decode_kv_expr(
                                        spec.kv_enc,
                                        load_global(
                                            "kv_k",
                                            kv_scalar,
                                            var("kv_base") + var("d").to_u64(),
                                        ),
                                    ),
                                )],
                            )],
                        ),
                        let_f32("sc", warp_reduce_sum(var("dot_v"))),
                        let_f32("m_new", var("m_run").max(var("sc"))),
                        let_bool(
                            "need_rescale",
                            var("r_ok")
                                .and(var("m_new").gt(var("m_run")))
                                .and(var("l_run").gt(f32_lit(0.0))),
                        ),
                        let_f32(
                            "alpha",
                            select(
                                var("need_rescale"),
                                ((var("m_run") - var("m_new")) * f32_lit(std::f32::consts::LOG2_E))
                                    .fast_exp2(),
                                f32_lit(1.0),
                            ),
                        ),
                        let_f32(
                            "pw",
                            select(
                                var("m_new").gt(var("m_run")),
                                f32_lit(1.0),
                                ((var("sc") - var("m_new")) * f32_lit(std::f32::consts::LOG2_E))
                                    .fast_exp2(),
                            ),
                        ),
                        lane_pred(
                            var("need_rescale"),
                            vec![l_for_u32_unroll(
                                "j",
                                u32_lit(0),
                                u32_lit(4),
                                u32_lit(1),
                                4,
                                vec![l_store_local(
                                    "o_acc",
                                    ScalarType::F32,
                                    var("j"),
                                    load_local_f32("o_acc", var("j")) * var("alpha"),
                                )],
                            )],
                        ),
                        lane_pred(
                            var("r_ok"),
                            vec![l_for_u32_unroll(
                                "j",
                                u32_lit(0),
                                u32_lit(4),
                                u32_lit(1),
                                4,
                                vec![
                                    l_let_u32("d", lane_id() + var("j") * u32_lit(32)),
                                    l_when(
                                        var("d").lt(var("head_dim")),
                                        vec![l_store_local(
                                            "o_acc",
                                            ScalarType::F32,
                                            var("j"),
                                            fma(
                                                var("pw"),
                                                decode_kv_expr(
                                                    spec.kv_enc,
                                                    load_global(
                                                        "kv_v",
                                                        kv_scalar,
                                                        var("kv_base") + var("d").to_u64(),
                                                    ),
                                                ),
                                                load_local_f32("o_acc", var("j")),
                                            ),
                                        )],
                                    ),
                                ],
                            )],
                        ),
                        assign(
                            "l_run",
                            select(
                                var("need_rescale"),
                                fma(var("l_run"), var("alpha"), var("pw")),
                                var("l_run") + var("pw"),
                            ),
                        ),
                        assign("m_run", var("m_new")),
                    ],
                ),
                lane_pred(
                    var("r_ok"),
                    vec![l_for_u32_unroll(
                        "j",
                        u32_lit(0),
                        u32_lit(4),
                        u32_lit(1),
                        4,
                        vec![
                            l_let_u32("d", lane_id() + var("j") * u32_lit(32)),
                            l_when(var("d").lt(var("head_dim")), store_elem_body),
                        ],
                    )],
                ),
            ],
        ),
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
    let (pos_expr, slot_base_expr) = batch_pos_and_slot_base(batched);

    let body = vec![
        let_u32("kvh", bid_x()),
        let_u32("row", bid_y()),
        let_u32("sp", bid_z()),
        early_return_if(
            var("kvh").ge(var("n_kv")).or(var("row")
                .ge(var(count_var))
                .or(var("sp").ge(var("n_splits")))),
        ),
        let_u32("gqa", var("n_q") / var("n_kv")),
        let_u32("qh0", var("kvh") * var("gqa")),
        let_u32("q_pos", pos_expr),
        let_u32("end_pos", var("q_pos") + u32_lit(1)),
        let_u32(
            "start_pos",
            select(
                var("window")
                    .gt(u32_lit(0))
                    .and(var("end_pos").gt(var("window"))),
                var("end_pos") - var("window"),
                u32_lit(0),
            ),
        ),
        let_u32("kv_len", var("end_pos") - var("start_pos")),
        let_u32(
            "chunk",
            (var("kv_len") + var("n_splits") - u32_lit(1)) / var("n_splits"),
        ),
        let_u32("s_start", var("start_pos") + var("sp") * var("chunk")),
        let_u32("s_end", var("end_pos").min(var("s_start") + var("chunk"))),
        let_u64("slot_base", slot_base_expr),
        local_array("qv", ScalarType::F32, 4),
        local_array("o_run", ScalarType::F32, 4),
        uniform_for_u32(
            "base_r",
            u32_lit(0),
            var("gqa"),
            u32_lit(4),
            vec![
                let_u32("r", var("base_r") + warp_id()),
                let_bool("r_ok", var("r").lt(var("gqa"))),
                let_u32("qh", select(var("r_ok"), var("qh0") + var("r"), var("qh0"))),
                let_u64(
                    "q_base",
                    (var("row").to_u64() * var("n_q").to_u64() + var("qh").to_u64())
                        * var("head_dim").to_u64(),
                ),
                lane_for_u32_unroll(
                    "j",
                    u32_lit(0),
                    u32_lit(4),
                    u32_lit(1),
                    4,
                    vec![
                        l_let_u32("d", lane_id() + var("j") * u32_lit(32)),
                        l_store_local(
                            "qv",
                            ScalarType::F32,
                            var("j"),
                            select(
                                var("r_ok").and(var("d").lt(var("head_dim"))),
                                load_bf16(
                                    "q",
                                    var("q_base")
                                        + select(
                                            var("d").lt(var("head_dim")),
                                            var("d"),
                                            u32_lit(0),
                                        )
                                        .to_u64(),
                                ) * var("scale"),
                                f32_lit(0.0),
                            ),
                        ),
                        l_store_local("o_run", ScalarType::F32, var("j"), f32_lit(0.0)),
                    ],
                ),
                let_f32("m_run", f32_lit(-1e30)),
                let_f32("l_run", f32_lit(0.0)),
                uniform_for_u32(
                    "p_idx",
                    var("s_start"),
                    var("s_end"),
                    u32_lit(1),
                    vec![
                        let_u32(
                            "slot",
                            select(
                                var("is_ring").ne_val(u32_lit(0)),
                                var("p_idx") % var("kv_cap"),
                                var("p_idx"),
                            ),
                        ),
                        let_u64(
                            "kv_base",
                            var("slot_base")
                                + (var("slot").to_u64() * var("n_kv").to_u64()
                                    + var("kvh").to_u64())
                                    * var("head_dim").to_u64(),
                        ),
                        let_f32("dot_loc", f32_lit(0.0)),
                        lane_pred(
                            var("r_ok"),
                            vec![l_for_u32_unroll(
                                "j",
                                u32_lit(0),
                                u32_lit(4),
                                u32_lit(1),
                                4,
                                vec![
                                    l_let_u32("d", lane_id() + var("j") * u32_lit(32)),
                                    l_when(
                                        var("d").lt(var("head_dim")),
                                        vec![l_fma_assign(
                                            "dot_loc",
                                            load_local_f32("qv", var("j")),
                                            decode_kv_expr(
                                                spec.kv_enc,
                                                load_global(
                                                    "kv_k",
                                                    kv_scalar,
                                                    var("kv_base") + var("d").to_u64(),
                                                ),
                                            ),
                                        )],
                                    ),
                                ],
                            )],
                        ),
                        let_f32("sc", warp_reduce_sum(var("dot_loc"))),
                        let_f32("m_new", var("m_run").max(var("sc"))),
                        let_bool(
                            "need_rescale",
                            var("r_ok")
                                .and(var("m_new").gt(var("m_run")))
                                .and(var("l_run").gt(f32_lit(0.0))),
                        ),
                        let_f32(
                            "alpha",
                            select(
                                var("need_rescale"),
                                ((var("m_run") - var("m_new")) * f32_lit(std::f32::consts::LOG2_E))
                                    .fast_exp2(),
                                f32_lit(1.0),
                            ),
                        ),
                        let_f32(
                            "pw",
                            select(
                                var("m_new").gt(var("m_run")),
                                f32_lit(1.0),
                                ((var("sc") - var("m_new")) * f32_lit(std::f32::consts::LOG2_E))
                                    .fast_exp2(),
                            ),
                        ),
                        lane_pred(
                            var("need_rescale"),
                            vec![l_for_u32_unroll(
                                "j",
                                u32_lit(0),
                                u32_lit(4),
                                u32_lit(1),
                                4,
                                vec![l_store_local(
                                    "o_run",
                                    ScalarType::F32,
                                    var("j"),
                                    load_local_f32("o_run", var("j")) * var("alpha"),
                                )],
                            )],
                        ),
                        lane_pred(
                            var("r_ok"),
                            vec![l_for_u32_unroll(
                                "j",
                                u32_lit(0),
                                u32_lit(4),
                                u32_lit(1),
                                4,
                                vec![
                                    l_let_u32("d", lane_id() + var("j") * u32_lit(32)),
                                    l_when(
                                        var("d").lt(var("head_dim")),
                                        vec![l_store_local(
                                            "o_run",
                                            ScalarType::F32,
                                            var("j"),
                                            fma(
                                                decode_kv_expr(
                                                    spec.kv_enc,
                                                    load_global(
                                                        "kv_v",
                                                        kv_scalar,
                                                        var("kv_base") + var("d").to_u64(),
                                                    ),
                                                ),
                                                var("pw"),
                                                load_local_f32("o_run", var("j")),
                                            ),
                                        )],
                                    ),
                                ],
                            )],
                        ),
                        assign(
                            "l_run",
                            select(
                                var("need_rescale"),
                                fma(var("l_run"), var("alpha"), var("pw")),
                                var("l_run") + var("pw"),
                            ),
                        ),
                        assign("m_run", var("m_new")),
                    ],
                ),
                lane_pred(
                    var("r_ok"),
                    vec![
                        l_let_u64(
                            "slot_out",
                            (var("row").to_u64() * var("n_q").to_u64() + var("qh").to_u64())
                                * var("n_splits").to_u64()
                                + var("sp").to_u64(),
                        ),
                        l_for_u32_unroll(
                            "j",
                            u32_lit(0),
                            u32_lit(4),
                            u32_lit(1),
                            4,
                            vec![
                                l_let_u32("d", lane_id() + var("j") * u32_lit(32)),
                                l_when(
                                    var("d").lt(var("head_dim")),
                                    vec![l_store_f32(
                                        "part_o",
                                        var("slot_out") * var("head_dim").to_u64()
                                            + var("d").to_u64(),
                                        load_local_f32("o_run", var("j")),
                                    )],
                                ),
                            ],
                        ),
                        l_when(
                            lane_id().eq_val(u32_lit(0)),
                            vec![
                                l_store_f32(
                                    "part_ml",
                                    var("slot_out") * u64_lit(2),
                                    select(
                                        var("l_run").gt(f32_lit(0.0)),
                                        var("m_run"),
                                        f32_lit(-1e30),
                                    ),
                                ),
                                l_store_f32(
                                    "part_ml",
                                    var("slot_out") * u64_lit(2) + u64_lit(1),
                                    var("l_run"),
                                ),
                            ],
                        ),
                    ],
                ),
            ],
        ),
    ];

    mk_kernel(name, abi, launch, Vec::new(), body)
}

// ============================================================================
// 6. TiledGemmSpec: laminar_gemm_bf16_small_n (BM=2, BN=4, 256-thread K-reduce)
// ============================================================================

/// Builds `BlockKernel` for `laminar_gemm_bf16_small_n` (`is_u32_bf16() && bm <= 4 && bn <= 8`).
pub(crate) fn build_gemm_bf16_small_n(
    name: &str,
    abi: KernelAbi,
    launch: LaunchGeometry,
) -> BlockKernel {
    let threads = launch.block_dim[0];

    let mut body = vec![
        let_u32("n0", bid_x() * u32_lit(4)),
        let_u32("m0", bid_y() * u32_lit(2)),
        early_return_if(var("n0").ge(var("n")).or(var("m0").ge(var("m")))),
        let_u64("x0_base", var("m0").to_u64() * var("k").to_u64()),
        let_u64(
            "x1_base",
            (var("m0") + u32_lit(1)).min(var("m") - u32_lit(1)).to_u64() * var("k").to_u64(),
        ),
    ];
    for ni in 0u32..4 {
        body.push(let_u64(
            format!("w{ni}_base"),
            (var("n0") + u32_lit(ni))
                .min(var("n") - u32_lit(1))
                .to_u64()
                * var("k").to_u64(),
        ));
    }
    for mi in 0u32..2 {
        for ni in 0u32..4 {
            body.push(let_f32(format!("a{mi}{ni}"), f32_lit(0.0)));
        }
    }

    let mut k_body = vec![
        l_let_f32("xv0", load_bf16("x", var("x0_base") + var("c").to_u64())),
        l_let_f32("xv1", load_bf16("x", var("x1_base") + var("c").to_u64())),
    ];
    for ni in 0u32..4 {
        let wv = format!("wv{ni}");
        k_body.push(l_let_f32(
            &wv,
            load_bf16("w", var(format!("w{ni}_base")) + var("c").to_u64()),
        ));
        k_body.push(l_fma_assign(&format!("a0{ni}"), var("xv0"), var(&wv)));
        k_body.push(l_fma_assign(&format!("a1{ni}"), var("xv1"), var(&wv)));
    }
    body.push(grid_stride_for("c", tid_x(), var("k"), bdim_x(), k_body));

    for mi in 0u32..2 {
        for ni in 0u32..4 {
            body.push(block_reduce_sum(
                format!("tot{mi}{ni}"),
                var(format!("a{mi}{ni}")),
                "s_red",
                threads,
                false,
            ));
        }
    }

    let mut store_stmts = Vec::new();
    for mi in 0u32..2 {
        for ni in 0u32..4 {
            store_stmts.push(l_when(
                (var("m0") + u32_lit(mi))
                    .lt(var("m"))
                    .and((var("n0") + u32_lit(ni)).lt(var("n"))),
                vec![l_store_bf16(
                    "y",
                    (var("m0") + u32_lit(mi)).to_u64() * var("n").to_u64()
                        + (var("n0") + u32_lit(ni)).to_u64(),
                    var(format!("tot{mi}{ni}")),
                )],
            ));
        }
    }
    body.push(lane_pred(tid_x().eq_val(u32_lit(0)), store_stmts));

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

fn strided_io_gemv_accum_stmts(weight_enc: QuantEncoding) -> Vec<LaneStmt> {
    match weight_enc {
        QuantEncoding::Bf16 => vec![l_for_u32(
            "c",
            lane_id(),
            var("k"),
            u32_lit(32),
            vec![l_fma_assign(
                "acc",
                load_bf16("x", var("x_base") + var("c").to_u64()),
                load_bf16("w", var("w_base") + var("c").to_u64()),
            )],
        )],
        QuantEncoding::Mxfp8 => vec![
            l_let_u32("n_blk", var("k") >> u32_lit(5)),
            l_let_u64("ws_base", var("safe_n").to_u64() * var("n_blk").to_u64()),
            l_for_u32(
                "b",
                u32_lit(0),
                var("n_blk"),
                u32_lit(1),
                vec![
                    l_let_f32("sc", load_ue8m0("w_s", var("ws_base") + var("b").to_u64())),
                    l_let_u64("elem", ((var("b") << u32_lit(5)) + lane_id()).to_u64()),
                    l_fma_assign(
                        "acc",
                        load_e4m3("w_q", var("w_base") + var("elem"))
                            * load_bf16("x", var("x_base") + var("elem")),
                        var("sc"),
                    ),
                ],
            ),
        ],
        QuantEncoding::Int8 => vec![l_for_u32(
            "c",
            lane_id(),
            var("k"),
            u32_lit(32),
            vec![l_fma_assign(
                "acc",
                load_global("w_q", ScalarType::I8, var("w_base") + var("c").to_u64()).to_f32(),
                load_bf16("x", var("x_base") + var("c").to_u64()),
            )],
        )],
        _ => Vec::new(),
    }
}

/// Decodes four consecutive weights of the current output row into `q0..q3` (plus the MXFP8
/// block scale `sc`), starting at column `elem`.
fn strided_io_gemv_load_w4(weight_enc: QuantEncoding) -> Vec<LaneStmt> {
    let (buf, elem_ty) = match weight_enc {
        QuantEncoding::Mxfp8 => ("w_q", ScalarType::U8),
        QuantEncoding::Int8 => ("w_q", ScalarType::I8),
        _ => ("w", ScalarType::Bf16),
    };
    let mut stmts = vec![l_let_vec(
        "wv",
        elem_ty,
        4,
        guarded_vec4_load(buf, elem_ty, var("w_base") + var("elem"), "k"),
    )];
    for i in 0u8..4 {
        let raw = var("wv").vec_extract(elem_ty, i);
        stmts.push(l_let_f32(
            format!("q{i}"),
            match weight_enc {
                QuantEncoding::Mxfp8 => raw.e4m3_to_f32(),
                QuantEncoding::Int8 => raw.to_f32(),
                _ => raw.bf16_to_f32(),
            },
        ));
    }
    if weight_enc == QuantEncoding::Mxfp8 {
        stmts.push(l_let_f32(
            "sc",
            load_ue8m0("w_s", var("ws_base") + (var("elem") >> u32_lit(5))),
        ));
    }
    stmts
}

/// Four-element load whose alignment follows from the caller's `vec_ok` guard on `guard_var`.
fn guarded_vec4_load(
    buf: &str,
    elem_ty: ScalarType,
    index: BlockExpr,
    guard_var: &str,
) -> BlockExpr {
    BlockExpr::VecLoad(Box::new(VecLoadStore {
        label: format!("{buf}_x4"),
        space: MemSpace::Global,
        buf: buf.to_owned(),
        elem_ty,
        lanes: 4,
        index,
        value: None,
        align: AlignProof::RuntimeGuarded {
            alignment: 4 * elem_ty.byte_size(),
            guard_expr: guard_var.to_owned(),
        },
    }))
}

/// Columns past the last full 128-wide step, one per lane.
fn strided_io_gemv_tail_body(weight_enc: QuantEncoding, max_rows: u32) -> Vec<LaneStmt> {
    let mut tail_body = vec![l_let_u64("elem", var("c").to_u64())];
    let w = match weight_enc {
        QuantEncoding::Mxfp8 => {
            load_e4m3("w_q", var("w_base") + var("elem"))
                * load_ue8m0("w_s", var("ws_base") + (var("elem") >> u32_lit(5)))
        }
        QuantEncoding::Int8 => {
            load_global("w_q", ScalarType::I8, var("w_base") + var("elem")).to_f32()
        }
        _ => load_bf16("w", var("w_base") + var("elem")),
    };
    tail_body.push(l_let_f32("q", w));
    for r in 0..max_rows {
        tail_body.push(l_fma_assign(
            &format!("a{r}"),
            var("q"),
            load_bf16("x", var(format!("xb{r}")) + var("elem")),
        ));
    }
    tail_body
}

/// Multi-row GEMV body that streams each weight row once and applies it to `max_rows` inputs.
///
/// `rows` must lie in `min_rows..=max_rows`. Rows past `rows` re-read row 0 and are not stored,
/// which keeps the column loop free of branches.
fn strided_io_gemv_rows_branch(
    spec: &TiledGemmSpec,
    min_rows: u32,
    max_rows: u32,
    store: impl Fn(BlockExpr, BlockExpr) -> LaneStmt,
) -> Vec<BlockStmt> {
    let mxfp8 = spec.weight_enc == QuantEncoding::Mxfp8;
    let mut stmts = Vec::new();
    for r in 0..max_rows {
        let row = var("row0") + u32_lit(r);
        let row = if r < min_rows {
            row
        } else {
            select(var("rows").gt(u32_lit(r)), row, var("row0"))
        };
        stmts.push(let_u64(
            format!("xb{r}"),
            row.to_u64() * var("x_stride").to_u64() + var("x_col_offset").to_u64(),
        ));
    }
    for r in 0..max_rows {
        stmts.push(let_f32(format!("a{r}"), f32_lit(0.0)));
    }

    // 32 lanes x 4 elements cover 128 columns (four MXFP8 blocks) per step.
    let mut vec_body = vec![l_let_u64(
        "elem",
        (var("c") + (lane_id() << u32_lit(2))).to_u64(),
    )];
    vec_body.extend(strided_io_gemv_load_w4(spec.weight_enc));
    for r in 0..max_rows {
        let xv = format!("xv{r}");
        vec_body.push(l_let_vec(
            xv.as_str(),
            ScalarType::Bf16,
            4,
            guarded_vec4_load(
                "x",
                ScalarType::Bf16,
                var(format!("xb{r}")) + var("elem"),
                "x_stride",
            ),
        ));
        let x = |i: u8| {
            var(xv.as_str())
                .vec_extract(ScalarType::Bf16, i)
                .bf16_to_f32()
        };
        let dot = fma(
            var("q0"),
            x(0),
            fma(var("q1"), x(1), fma(var("q2"), x(2), var("q3") * x(3))),
        );
        let acc = format!("a{r}");
        vec_body.push(if mxfp8 {
            l_fma_assign(&acc, dot, var("sc"))
        } else {
            l_add_assign(&acc, dot)
        });
    }

    let mut accum = Vec::new();
    if mxfp8 {
        accum.push(l_let_u64(
            "ws_base",
            var("safe_n").to_u64() * (var("k") >> u32_lit(5)).to_u64(),
        ));
    }
    accum.push(l_for_u32(
        "c",
        u32_lit(0),
        var("k_vec"),
        u32_lit(128),
        vec_body,
    ));
    accum.push(l_for_u32(
        "c",
        var("k_vec") + lane_id(),
        var("k"),
        u32_lit(32),
        strided_io_gemv_tail_body(spec.weight_enc, max_rows),
    ));
    stmts.push(let_u32("k_vec", (var("k") >> u32_lit(7)) << u32_lit(7)));
    stmts.push(lane_pred(var("n_ok"), accum));

    let mut writes = Vec::new();
    for r in 0..max_rows {
        let sum = format!("s{r}");
        stmts.push(let_f32(sum.as_str(), warp_reduce_sum(var(format!("a{r}")))));
        let write = store(u32_lit(r), var(sum));
        writes.push(if r < min_rows {
            write
        } else {
            l_when(var("rows").gt(u32_lit(r)), vec![write])
        });
    }
    stmts.push(lane_pred(
        var("n_ok").and(lane_id().eq_val(u32_lit(0))),
        writes,
    ));
    stmts
}

/// Builds `BlockKernel` for strided-slice multi-row SIMT GEMV (`is_strided_io() && bm <= 8`).
pub(crate) fn build_strided_io_gemv(
    name: &str,
    abi: KernelAbi,
    launch: LaunchGeometry,
    spec: &TiledGemmSpec,
) -> BlockKernel {
    let out_f32 = spec.out_enc == QuantEncoding::F32;
    let out_scalar = if out_f32 {
        ScalarType::F32
    } else {
        ScalarType::Bf16
    };
    let row0_expr = if spec.bm >= 8 {
        bid_y() * u32_lit(8)
    } else {
        u32_lit(0)
    };
    let accum_stmts = strided_io_gemv_accum_stmts(spec.weight_enc);

    let store = |r: BlockExpr, sum: BlockExpr| {
        let sum = if spec.weight_enc == QuantEncoding::Int8 {
            sum * load_f32("w_s", var("safe_n").to_u64())
        } else {
            sum
        };
        l_store_global(
            "y",
            out_scalar,
            (var("row0") + r).to_u64() * var("y_stride").to_u64()
                + var("y_col_offset").to_u64()
                + var("safe_n").to_u64(),
            if out_f32 { sum } else { sum.f32_to_bf16() },
        )
    };

    // Unaligned slices: one element per lane, one pass over the weights per row.
    let scalar_branch = vec![uniform_for_u32(
        "r",
        u32_lit(0),
        var("rows"),
        u32_lit(1),
        vec![
            let_u64(
                "x_base",
                (var("row0") + var("r")).to_u64() * var("x_stride").to_u64()
                    + var("x_col_offset").to_u64(),
            ),
            let_f32("acc", f32_lit(0.0)),
            lane_pred(var("n_ok"), accum_stmts),
            let_f32("s_raw", warp_reduce_sum(var("acc"))),
            lane_pred(
                var("n_ok").and(lane_id().eq_val(u32_lit(0))),
                vec![store(var("r"), var("s_raw"))],
            ),
        ],
    )];

    // Aligned slices: one pass over the weights, shared by every row.
    let vec_ok =
        ((var("k") | var("x_stride") | var("x_col_offset")) & u32_lit(7)).eq_val(u32_lit(0));
    let mut rows_branch = strided_io_gemv_rows_branch(spec, 5, 8, store);
    for r in (1u32..=4).rev() {
        rows_branch = vec![uniform_if(
            var("rows").eq_val(u32_lit(r)),
            strided_io_gemv_rows_branch(spec, r, r, store),
            rows_branch,
        )];
    }

    let body = vec![
        let_u32("n_base", bid_x() * u32_lit(4)),
        let_u32("row0", row0_expr),
        early_return_if(var("row0").ge(var("m")).or(var("n_base").ge(var("n")))),
        let_u32("rows", (var("m") - var("row0")).min(u32_lit(8))),
        let_u32("out_n", var("n_base") + warp_id()),
        let_bool("n_ok", var("out_n").lt(var("n"))),
        let_u32("safe_n", select(var("n_ok"), var("out_n"), u32_lit(0))),
        let_u64("w_base", var("safe_n").to_u64() * var("k").to_u64()),
        uniform_if(vec_ok, rows_branch, scalar_branch),
    ];

    mk_kernel(name, abi, launch, Vec::new(), body)
}
