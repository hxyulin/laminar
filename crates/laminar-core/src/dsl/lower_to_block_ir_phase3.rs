//! Phase 3 Universal `BlockIr` Lowers:
//!
//! 1. **Mamba-2 SSM Suite (`stdlib/core/ssm.lam`)**:
//!    - `UtilityOp::Mamba2Conv1dSilu` (`laminar_mamba2_conv1d_silu`):
//!      Multi-token strided causal depthwise Conv1D + SiLU with in-place F32 `conv_state`
//!      (preserves the register-resident `kernel_size == 4` fast path + arbitrary `kernel_size` fallback).
//!    - `UtilityOp::Mamba2SsdScan` (`laminar_mamba2_ssd_scan`):
//!      Multi-token grouped SSD state-space scan (`g = h / (n_heads / n_groups)`) with in-place
//!      F32 `ssm_state` (preserves the 4-register-per-lane `d_state == 128` fast path + arbitrary
//!      `d_state` fallback, warp-uniform convergence across CUDA/Metal/Vulkan/ROCm/CPU/Keel).
//!    - `UtilityOp::MambaRmsnormGated` (`laminar_mamba_rmsnorm_gated_bf16`):
//!      Multi-token gated per-group RMSNorm (`norm_before_gate = false`: `RMSNorm(y * silu(z)) * w`).
//!
//! 2. **Generalized NVFP4 `AttentionOp::QkNormKvAppend`**:
//!    - Extends `BlockIr` NVFP4 `QkNormKvAppend` (single-slot and batched-indirect) from
//!      `QkNormKind::Weightless` to ALL `QkNormKind` variants (`None`, `Weightless`, `Standard`,
//!      `OnePlusW`), eliminating the last remaining `QkNormKvAppend` gap across all backends.

use crate::dsl::{
    abi::KernelAbi,
    attention_ir::{AttentionBatchMode, AttentionSpec, QkNormKind},
    block_dsl::{
        bdim_x, bid_x, bid_y, block_reduce_sum, early_return_if, f32_lit, fma, grid_stride_for,
        l_assign, l_fma_assign, l_for_u32, l_for_u32_unroll, l_if, l_let_f32, l_let_u8, l_let_u32,
        l_let_u64, l_store_bf16, l_store_f32, l_store_shared_f32, l_store_u8, l_when, lane_id,
        lane_pred, let_bool, let_f32, let_u32, let_u64, load_bf16, load_f32, load_shared_f32,
        load_u32, mk_kernel, select, sync_cta, tid_x, u32_lit, u64_lit, uniform_for_u32,
        uniform_if, var, warp_id, warp_reduce_sum,
    },
    block_ir::{BlockKernel, LaunchGeometry, ScalarType, SharedAlloc},
    memory_model::AccessScope,
};

// ============================================================================
// 1. laminar_mamba2_conv1d_silu (UtilityOp::Mamba2Conv1dSilu)
// ============================================================================

/// Builds `BlockKernel` for `laminar_mamba2_conv1d_silu`:
/// Multi-token strided causal depthwise Conv1D + SiLU with in-place F32 `conv_state`.
/// Preserves the exact register-resident `kernel_size == 4` fast path and general fallback.
///
/// Launch: `grid = [ceil(channels / 256), 1, 1]`, `block = [256, 1, 1]`.
#[expect(
    clippy::too_many_lines,
    reason = "Encodes both register-resident k=4 fast path and generic causal Conv1D + SiLU in BlockIr."
)]
pub(crate) fn build_mamba2_conv1d_silu(
    name: &str,
    abi: KernelAbi,
    launch: LaunchGeometry,
) -> BlockKernel {
    let threads = launch.block_dim[0];
    let c_expr = bid_x() * u32_lit(threads) + tid_x();

    let fast_k4 = vec![
        l_let_u64("st_base", var("c").to_u64() * u64_lit(3)),
        l_let_u64("w_base", var("c").to_u64() * u64_lit(4)),
        l_let_f32("s0", load_f32("conv_state", var("st_base"))),
        l_let_f32("s1", load_f32("conv_state", var("st_base") + u64_lit(1))),
        l_let_f32("s2", load_f32("conv_state", var("st_base") + u64_lit(2))),
        l_let_f32("w0", load_f32("conv_w", var("w_base"))),
        l_let_f32("w1", load_f32("conv_w", var("w_base") + u64_lit(1))),
        l_let_f32("w2", load_f32("conv_w", var("w_base") + u64_lit(2))),
        l_let_f32("w3", load_f32("conv_w", var("w_base") + u64_lit(3))),
        l_for_u32(
            "t",
            u32_lit(0),
            var("n_toks"),
            u32_lit(1),
            vec![
                l_let_f32(
                    "x_t",
                    load_bf16(
                        "x_in",
                        var("t").to_u64() * var("in_stride").to_u64()
                            + var("in_offset").to_u64()
                            + var("c").to_u64(),
                    ),
                ),
                l_let_f32("acc", fma(var("x_t"), var("w3"), var("bias"))),
                l_fma_assign("acc", var("s2"), var("w2")),
                l_fma_assign("acc", var("s1"), var("w1")),
                l_fma_assign("acc", var("s0"), var("w0")),
                l_assign("s0", var("s1")),
                l_assign("s1", var("s2")),
                l_assign("s2", var("x_t")),
                l_store_bf16(
                    "out_y",
                    var("t").to_u64() * var("channels").to_u64() + var("c").to_u64(),
                    var("acc").silu(),
                ),
            ],
        ),
        l_store_f32("conv_state", var("st_base"), var("s0")),
        l_store_f32("conv_state", var("st_base") + u64_lit(1), var("s1")),
        l_store_f32("conv_state", var("st_base") + u64_lit(2), var("s2")),
    ];

    let generic_k = vec![
        l_let_u32("state_len", var("kernel_size") - u32_lit(1)),
        l_let_u64("st_base", var("c").to_u64() * var("state_len").to_u64()),
        l_let_u64("w_base", var("c").to_u64() * var("kernel_size").to_u64()),
        l_for_u32(
            "t",
            u32_lit(0),
            var("n_toks"),
            u32_lit(1),
            vec![
                l_let_f32(
                    "x_t",
                    load_bf16(
                        "x_in",
                        var("t").to_u64() * var("in_stride").to_u64()
                            + var("in_offset").to_u64()
                            + var("c").to_u64(),
                    ),
                ),
                l_let_f32("acc", var("bias")),
                l_for_u32(
                    "k",
                    u32_lit(0),
                    var("state_len"),
                    u32_lit(1),
                    vec![l_fma_assign(
                        "acc",
                        load_f32("conv_state", var("st_base") + var("k").to_u64()),
                        load_f32("conv_w", var("w_base") + var("k").to_u64()),
                    )],
                ),
                l_fma_assign(
                    "acc",
                    var("x_t"),
                    load_f32("conv_w", var("w_base") + var("state_len").to_u64()),
                ),
                l_when(
                    var("state_len").gt(u32_lit(0)),
                    vec![
                        l_let_u32("shift_end", var("state_len") - u32_lit(1)),
                        l_for_u32(
                            "k",
                            u32_lit(0),
                            var("shift_end"),
                            u32_lit(1),
                            vec![l_store_f32(
                                "conv_state",
                                var("st_base") + var("k").to_u64(),
                                load_f32(
                                    "conv_state",
                                    var("st_base") + var("k").to_u64() + u64_lit(1),
                                ),
                            )],
                        ),
                        l_store_f32(
                            "conv_state",
                            var("st_base") + var("shift_end").to_u64(),
                            var("x_t"),
                        ),
                    ],
                ),
                l_store_bf16(
                    "out_y",
                    var("t").to_u64() * var("channels").to_u64() + var("c").to_u64(),
                    var("acc").silu(),
                ),
            ],
        ),
    ];

    let body = vec![
        early_return_if(
            var("n_toks")
                .eq_val(u32_lit(0))
                .or(var("kernel_size").eq_val(u32_lit(0))),
        ),
        lane_pred(
            c_expr.clone().lt(var("channels")),
            vec![
                l_let_u32("c", c_expr),
                l_let_f32("bias", f32_lit(0.0)),
                l_when(
                    var("has_bias").ne_val(u32_lit(0)),
                    vec![l_assign("bias", load_f32("conv_b", var("c").to_u64()))],
                ),
                l_if(var("kernel_size").eq_val(u32_lit(4)), fast_k4, generic_k),
            ],
        ),
    ];

    mk_kernel(name, abi, launch, Vec::new(), body)
}

// ============================================================================
// 2. laminar_mamba2_ssd_scan (UtilityOp::Mamba2SsdScan)
// ============================================================================

/// Builds `BlockKernel` for `laminar_mamba2_ssd_scan`:
/// Multi-token grouped SSD state-space scan (`g = h / (n_heads / n_groups)`) with in-place
/// F32 `ssm_state`. Preserves the register-resident `d_state == 128` 4-float/lane fast path
/// and arbitrary `d_state` fallback while keeping `warp_reduce_sum` CTA-convergent.
///
/// Launch: `grid = [ceil(head_dim / 4), n_heads, 1]`, `block = [128, 1, 1]`.
#[expect(
    clippy::too_many_lines,
    reason = "Encodes both register-resident d_state=128 fast path and arbitrary d_state grouped SSD scan."
)]
pub(crate) fn build_mamba2_ssd_scan(
    name: &str,
    abi: KernelAbi,
    launch: LaunchGeometry,
) -> BlockKernel {
    let softplus_dt_stmts = || {
        vec![
            let_f32(
                "raw",
                load_bf16(
                    "dt_in",
                    var("t").to_u64() * var("dt_stride").to_u64()
                        + var("dt_offset").to_u64()
                        + var("h").to_u64(),
                ) + var("bias_h"),
            ),
            let_f32(
                "sp",
                select(
                    var("raw").gt(f32_lit(20.0)),
                    var("raw"),
                    select(
                        var("raw").lt(f32_lit(-20.0)),
                        var("raw").exp(),
                        (f32_lit(1.0) + var("raw").exp()).log(),
                    ),
                ),
            ),
            let_f32("dt", var("sp").clamp(var("dt_min"), var("dt_max"))),
            let_f32("dA", (var("dt") * var("aneg_h")).exp()),
            let_u64("xbc_row", var("t").to_u64() * var("x_bc_stride").to_u64()),
        ]
    };

    // Fast path: d_state == 128 (4 state floats per lane kept in registers across all n_toks).
    let mut fast_t_body = softplus_dt_stmts();
    fast_t_body.extend([
        let_u64(
            "b_base",
            var("xbc_row") + var("d_inner").to_u64() + var("g").to_u64() * u64_lit(128),
        ),
        let_u64("c_base", var("b_base") + var("ng_ds").to_u64()),
        let_f32("x_val", f32_lit(0.0)),
        let_f32("dot_p", f32_lit(0.0)),
        lane_pred(
            var("is_active"),
            vec![
                l_assign("x_val", load_bf16("x_bc", var("xbc_row") + var("hp_off"))),
                l_let_f32("dtx", var("dt") * var("x_val")),
                l_assign(
                    "st0",
                    fma(
                        var("st0"),
                        var("dA"),
                        var("dtx") * load_bf16("x_bc", var("b_base") + var("lane").to_u64()),
                    ),
                ),
                l_assign(
                    "st1",
                    fma(
                        var("st1"),
                        var("dA"),
                        var("dtx")
                            * load_bf16(
                                "x_bc",
                                var("b_base") + (var("lane") + u32_lit(32)).to_u64(),
                            ),
                    ),
                ),
                l_assign(
                    "st2",
                    fma(
                        var("st2"),
                        var("dA"),
                        var("dtx")
                            * load_bf16(
                                "x_bc",
                                var("b_base") + (var("lane") + u32_lit(64)).to_u64(),
                            ),
                    ),
                ),
                l_assign(
                    "st3",
                    fma(
                        var("st3"),
                        var("dA"),
                        var("dtx")
                            * load_bf16(
                                "x_bc",
                                var("b_base") + (var("lane") + u32_lit(96)).to_u64(),
                            ),
                    ),
                ),
                l_assign(
                    "dot_p",
                    var("st0") * load_bf16("x_bc", var("c_base") + var("lane").to_u64()),
                ),
                l_fma_assign(
                    "dot_p",
                    var("st1"),
                    load_bf16("x_bc", var("c_base") + (var("lane") + u32_lit(32)).to_u64()),
                ),
                l_fma_assign(
                    "dot_p",
                    var("st2"),
                    load_bf16("x_bc", var("c_base") + (var("lane") + u32_lit(64)).to_u64()),
                ),
                l_fma_assign(
                    "dot_p",
                    var("st3"),
                    load_bf16("x_bc", var("c_base") + (var("lane") + u32_lit(96)).to_u64()),
                ),
            ],
        ),
        let_f32("sum_y", warp_reduce_sum(var("dot_p"))),
        lane_pred(
            var("is_active").and(var("lane").eq_val(u32_lit(0))),
            vec![l_store_bf16(
                "y_out",
                var("t").to_u64() * var("d_inner").to_u64() + var("hp_off"),
                fma(var("dskip_h"), var("x_val"), var("sum_y")),
            )],
        ),
    ]);

    let fast_128 = vec![
        let_f32("st0", f32_lit(0.0)),
        let_f32("st1", f32_lit(0.0)),
        let_f32("st2", f32_lit(0.0)),
        let_f32("st3", f32_lit(0.0)),
        lane_pred(
            var("is_active"),
            vec![
                l_assign(
                    "st0",
                    load_f32("ssm_state", var("st_base") + var("lane").to_u64()),
                ),
                l_assign(
                    "st1",
                    load_f32(
                        "ssm_state",
                        var("st_base") + (var("lane") + u32_lit(32)).to_u64(),
                    ),
                ),
                l_assign(
                    "st2",
                    load_f32(
                        "ssm_state",
                        var("st_base") + (var("lane") + u32_lit(64)).to_u64(),
                    ),
                ),
                l_assign(
                    "st3",
                    load_f32(
                        "ssm_state",
                        var("st_base") + (var("lane") + u32_lit(96)).to_u64(),
                    ),
                ),
            ],
        ),
        uniform_for_u32("t", u32_lit(0), var("n_toks"), u32_lit(1), fast_t_body),
        lane_pred(
            var("is_active"),
            vec![
                l_store_f32(
                    "ssm_state",
                    var("st_base") + var("lane").to_u64(),
                    var("st0"),
                ),
                l_store_f32(
                    "ssm_state",
                    var("st_base") + (var("lane") + u32_lit(32)).to_u64(),
                    var("st1"),
                ),
                l_store_f32(
                    "ssm_state",
                    var("st_base") + (var("lane") + u32_lit(64)).to_u64(),
                    var("st2"),
                ),
                l_store_f32(
                    "ssm_state",
                    var("st_base") + (var("lane") + u32_lit(96)).to_u64(),
                    var("st3"),
                ),
            ],
        ),
    ];

    // Generic path: arbitrary d_state.
    let mut generic_t_body = softplus_dt_stmts();
    generic_t_body.extend([
        let_u64(
            "b_base",
            var("xbc_row") + var("d_inner").to_u64() + var("g").to_u64() * var("d_state").to_u64(),
        ),
        let_u64("c_base", var("b_base") + var("ng_ds").to_u64()),
        let_f32("x_val", f32_lit(0.0)),
        let_f32("dot_p", f32_lit(0.0)),
        lane_pred(
            var("is_active"),
            vec![
                l_assign("x_val", load_bf16("x_bc", var("xbc_row") + var("hp_off"))),
                l_let_f32("dtx", var("dt") * var("x_val")),
                l_for_u32(
                    "s",
                    var("lane"),
                    var("d_state"),
                    u32_lit(32),
                    vec![
                        l_let_f32(
                            "ns",
                            fma(
                                load_f32("ssm_state", var("st_base") + var("s").to_u64()),
                                var("dA"),
                                var("dtx") * load_bf16("x_bc", var("b_base") + var("s").to_u64()),
                            ),
                        ),
                        l_store_f32("ssm_state", var("st_base") + var("s").to_u64(), var("ns")),
                        l_fma_assign(
                            "dot_p",
                            var("ns"),
                            load_bf16("x_bc", var("c_base") + var("s").to_u64()),
                        ),
                    ],
                ),
            ],
        ),
        let_f32("sum_y", warp_reduce_sum(var("dot_p"))),
        lane_pred(
            var("is_active").and(var("lane").eq_val(u32_lit(0))),
            vec![l_store_bf16(
                "y_out",
                var("t").to_u64() * var("d_inner").to_u64() + var("hp_off"),
                fma(var("dskip_h"), var("x_val"), var("sum_y")),
            )],
        ),
    ]);

    let generic_d = vec![uniform_for_u32(
        "t",
        u32_lit(0),
        var("n_toks"),
        u32_lit(1),
        generic_t_body,
    )];

    let body = vec![
        let_u32("h", bid_y()),
        early_return_if(
            var("h")
                .ge(var("n_heads"))
                .or(var("n_toks").eq_val(u32_lit(0)))
                .or(var("head_dim").eq_val(u32_lit(0)))
                .or(var("d_state").eq_val(u32_lit(0)))
                .or(var("n_groups").eq_val(u32_lit(0))),
        ),
        let_u32("lane", lane_id()),
        let_u32("p_idx", bid_x() * u32_lit(4) + warp_id()),
        let_bool("is_active", var("p_idx").lt(var("head_dim"))),
        let_u32("heads_per_group", var("n_heads") / var("n_groups")),
        let_u32("g", var("h") / var("heads_per_group")),
        let_u32("d_inner", var("n_heads") * var("head_dim")),
        let_u32("ng_ds", var("n_groups") * var("d_state")),
        let_u32("x_bc_stride", var("d_inner") + u32_lit(2) * var("ng_ds")),
        let_f32("bias_h", load_f32("dt_bias", var("h").to_u64())),
        let_f32("aneg_h", load_f32("a_neg", var("h").to_u64())),
        let_f32("dskip_h", load_f32("d_skip", var("h").to_u64())),
        let_u64(
            "hp_off",
            select(
                var("is_active"),
                var("h").to_u64() * var("head_dim").to_u64() + var("p_idx").to_u64(),
                u64_lit(0),
            ),
        ),
        let_u64("st_base", var("hp_off") * var("d_state").to_u64()),
        uniform_if(var("d_state").eq_val(u32_lit(128)), fast_128, generic_d),
    ];

    mk_kernel(name, abi, launch, Vec::new(), body)
}

// ============================================================================
// 3. laminar_mamba_rmsnorm_gated_bf16 (UtilityOp::MambaRmsnormGated)
// ============================================================================

/// Builds `BlockKernel` for `laminar_mamba_rmsnorm_gated_bf16`:
/// Multi-token Mamba-2 gated per-group RMSNorm (`norm_before_gate = false`:
/// `out_y = bf16(y * silu(z_in) * rsqrt(mean((y * silu(z_in))^2) + eps) * w)`).
///
/// Launch: `grid = [n_groups, n_toks, 1]`, `block = [256, 1, 1]`.
pub(crate) fn build_mamba_rmsnorm_gated(
    name: &str,
    abi: KernelAbi,
    launch: LaunchGeometry,
) -> BlockKernel {
    let threads = launch.block_dim[0];

    let body = vec![
        let_u32("g", bid_x()),
        let_u32("t", bid_y()),
        early_return_if(
            var("g")
                .ge(var("n_groups"))
                .or(var("t").ge(var("n_toks")))
                .or(var("group_size").eq_val(u32_lit(0))),
        ),
        let_u32("d_inner", var("n_groups") * var("group_size")),
        let_u64(
            "y_base",
            var("t").to_u64() * var("d_inner").to_u64()
                + var("g").to_u64() * var("group_size").to_u64(),
        ),
        let_u64(
            "z_base",
            var("t").to_u64() * var("gate_stride").to_u64()
                + var("gate_offset").to_u64()
                + var("g").to_u64() * var("group_size").to_u64(),
        ),
        let_u64("w_base", var("g").to_u64() * var("group_size").to_u64()),
        let_f32("ss", f32_lit(0.0)),
        grid_stride_for(
            "i",
            tid_x(),
            var("group_size"),
            u32_lit(threads),
            vec![
                l_let_f32(
                    "gv",
                    load_bf16("y", var("y_base") + var("i").to_u64())
                        * load_bf16("z_in", var("z_base") + var("i").to_u64()).silu(),
                ),
                l_fma_assign("ss", var("gv"), var("gv")),
            ],
        ),
        block_reduce_sum("total_ss", var("ss"), "s_red", threads, false),
        let_f32(
            "inv_rms",
            (var("total_ss") / var("group_size").to_f32() + var("eps")).rsqrt(),
        ),
        grid_stride_for(
            "i2",
            tid_x(),
            var("group_size"),
            u32_lit(threads),
            vec![
                l_let_f32(
                    "gv2",
                    load_bf16("y", var("y_base") + var("i2").to_u64())
                        * load_bf16("z_in", var("z_base") + var("i2").to_u64()).silu(),
                ),
                l_store_bf16(
                    "out_y",
                    var("y_base") + var("i2").to_u64(),
                    var("gv2") * var("inv_rms") * load_f32("w", var("w_base") + var("i2").to_u64()),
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
// 4. Generalized NVFP4 AttentionOp::QkNormKvAppend (All QkNormKind variants)
// ============================================================================

/// Builds `BlockKernel` for NVFP4 `AttentionOp::QkNormKvAppend` supporting ALL
/// [`QkNormKind`] modes (`None`, `Weightless`, `Standard`, `OnePlusW`) across both
/// `SingleSlot` and `BatchedIndirect` modes.
///
/// Launch: `grid = [n_q + n_kv, n_toks/batch, 1]`, `block = [head_dim, 1, 1]`.
#[expect(
    clippy::too_many_lines,
    reason = "Generalizes NVFP4 QK-norm + unit-scale block-16 KV append across all QkNormKind variants."
)]
pub(crate) fn build_qk_norm_kv_append_nvfp4_general(
    name: &str,
    abi: KernelAbi,
    launch: LaunchGeometry,
    spec: &AttentionSpec,
) -> BlockKernel {
    let threads = launch.block_dim[0];
    let batched = spec.batch_mode == AttentionBatchMode::BatchedIndirect;
    let count_var = if batched { "batch" } else { "n_toks" };
    let tok_slot_expr = if batched {
        load_u32("slot_tok_offsets", var("row").to_u64()).to_u64()
            + load_u32("pos_ids", var("row").to_u64()).to_u64()
    } else {
        var("pos0").to_u64() + var("row").to_u64()
    };
    let pack_nib =
        |lo: &str, hi: &str| (var(lo).to_u32() | (var(hi).to_u32() << u32_lit(4))).to_u8();

    let q_scaled = |idx_var: &str| {
        let base = load_bf16("q", var("q_off") + var(idx_var).to_u64()) * var("inv_q");
        match spec.qk_norm {
            QkNormKind::Standard => base * load_bf16("q_norm_w", var(idx_var).to_u64()),
            QkNormKind::OnePlusW => {
                base * (f32_lit(1.0) + load_bf16("q_norm_w", var(idx_var).to_u64()))
            }
            QkNormKind::Weightless | QkNormKind::None => base,
        }
    };
    let k_scaled = |idx_var: &str| {
        let base =
            load_shared_f32("s_k", var(idx_var), AccessScope::DisjointPerLane) * var("inv_k");
        match spec.qk_norm {
            QkNormKind::Standard => base * load_bf16("k_norm_w", var(idx_var).to_u64()),
            QkNormKind::OnePlusW => {
                base * (f32_lit(1.0) + load_bf16("k_norm_w", var(idx_var).to_u64()))
            }
            QkNormKind::Weightless | QkNormKind::None => base,
        }
    };

    let q_branch = if spec.qk_norm == QkNormKind::None {
        Vec::new()
    } else {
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
                    q_scaled("dq2"),
                )],
            ),
        ]
    };

    let mut kv_branch = vec![
        let_u32("h_kv", var("h_idx") - var("n_q")),
        let_u64(
            "k_off",
            (var("row").to_u64() * var("n_kv").to_u64() + var("h_kv").to_u64())
                * var("head_dim").to_u64(),
        ),
    ];

    if spec.qk_norm == QkNormKind::None {
        kv_branch.push(grid_stride_for(
            "dk",
            tid_x(),
            var("head_dim"),
            bdim_x(),
            vec![
                l_store_shared_f32(
                    "s_k",
                    var("dk"),
                    load_bf16("k", var("k_off") + var("dk").to_u64()),
                    AccessScope::DisjointPerLane,
                ),
                l_store_shared_f32(
                    "s_v",
                    var("dk"),
                    load_bf16("v", var("k_off") + var("dk").to_u64()),
                    AccessScope::DisjointPerLane,
                ),
            ],
        ));
    } else {
        kv_branch.extend([
            let_f32("ss_k", f32_lit(0.0)),
            grid_stride_for(
                "dk",
                tid_x(),
                var("head_dim"),
                bdim_x(),
                vec![
                    l_let_f32("kv", load_bf16("k", var("k_off") + var("dk").to_u64())),
                    l_let_f32("vv", load_bf16("v", var("k_off") + var("dk").to_u64())),
                    l_store_shared_f32("s_k", var("dk"), var("kv"), AccessScope::DisjointPerLane),
                    l_store_shared_f32("s_v", var("dk"), var("vv"), AccessScope::DisjointPerLane),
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
                    l_let_f32("kn", k_scaled("dk2")),
                    l_store_shared_f32("s_k", var("dk2"), var("kn"), AccessScope::DisjointPerLane),
                    l_store_bf16("k", var("k_off") + var("dk2").to_u64(), var("kn")),
                ],
            ),
        ]);
    }

    kv_branch.extend([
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
                                load_shared_f32("s_k", var("sidx"), AccessScope::CrossWarp).abs(),
                            ),
                        ),
                        l_assign(
                            "vamax",
                            var("vamax").max(
                                load_shared_f32("s_v", var("sidx"), AccessScope::CrossWarp).abs(),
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
                    var("slot_h") * var("half_d").to_u64() + (var("blk") * u32_lit(8)).to_u64(),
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
    ]);

    let body = vec![
        let_u32("h_idx", bid_x()),
        let_u32("row", bid_y()),
        early_return_if(
            var("row")
                .ge(var(count_var))
                .or(var("h_idx").ge(var("n_q") + var("n_kv"))),
        ),
        uniform_if(var("h_idx").lt(var("n_q")), q_branch, kv_branch),
    ];

    let kv_slots = spec.head_dim.max(256);
    let red_bytes = (threads as usize) * 4;
    let mut shared = Vec::with_capacity(3);
    let mut off = 0usize;
    if spec.qk_norm != QkNormKind::None {
        shared.push(SharedAlloc::new(
            "s_red",
            ScalarType::F32,
            threads as usize,
            0,
        ));
        off = red_bytes;
    }
    shared.push(SharedAlloc::new("s_k", ScalarType::F32, kv_slots, off));
    shared.push(SharedAlloc::new(
        "s_v",
        ScalarType::F32,
        kv_slots,
        off + kv_slots * 4,
    ));

    mk_kernel(name, abi, launch, shared, body)
}

#[cfg(test)]
mod tests {
    use crate::dsl::{
        AttentionBatchMode, AttentionMaskKind, AttentionOp, AttentionSpec, EvalPrecision,
        EvalScalar, KernelBody, KernelProgram, OutputGateKind, PosEncKind, QkNormKind,
        QuantEncoding, TargetArch, canonical_core_programs,
        emit_block_cuda::emit_block_kernel_cuda,
        emit_block_keel::emit_block_kernel_keel,
        emit_block_metal::emit_block_kernel_metal,
        emit_block_rocm::emit_block_kernel_rocm,
        emit_block_vulkan::emit_block_kernel_vulkan,
        eval_canonical_block_ir,
        lowered_verifier::{LoweredBackend, verify_lowered_source},
        try_lower_to_block_ir,
    };

    #[cfg(feature = "reference-eval")]
    use crate::dsl::reference_eval::{
        bf16_to_f64, f64_to_bf16, ref_mamba_rmsnorm_gated_bf16, ref_mamba2_conv1d_silu,
        ref_mamba2_ssd_scan,
    };

    #[cfg(feature = "reference-eval")]
    fn u16_as_bytes(s: &[u16]) -> Vec<u8> {
        s.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    #[cfg(feature = "reference-eval")]
    fn f32_as_bytes(s: &[f32]) -> Vec<u8> {
        s.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    #[cfg(feature = "reference-eval")]
    fn bytes_to_u16(b: &[u8]) -> Vec<u16> {
        b.as_chunks::<2>()
            .0
            .iter()
            .map(|&c| u16::from_le_bytes(c))
            .collect()
    }

    #[cfg(feature = "reference-eval")]
    fn bytes_to_f32(b: &[u8]) -> Vec<f32> {
        b.as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect()
    }

    #[test]
    fn phase3_mamba2_kernels_lower_verify_and_emit_all_backends() {
        let progs = canonical_core_programs();
        for name in [
            "laminar_mamba2_conv1d_silu",
            "laminar_mamba2_ssd_scan",
            "laminar_mamba_rmsnorm_gated_bf16",
        ] {
            let prog = progs
                .iter()
                .find(|p| p.name == name)
                .unwrap_or_else(|| panic!("missing canonical kernel `{name}`"));
            let (kernel, report) = try_lower_to_block_ir(prog)
                .unwrap_or_else(|| panic!("`{name}` should lower via BlockIr Phase 3"))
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

            let mut rocm = String::new();
            emit_block_kernel_rocm(&mut rocm, &kernel);
            assert!(rocm.contains(&format!("void {name}(")));

            let keel = emit_block_kernel_keel(&kernel, &report);
            assert!(keel.contains(&format!("func @{name}_thunk(")));
        }
    }

    #[test]
    fn phase3_generalized_nvfp4_qk_norm_kv_append_all_modes_verify() {
        for qk_norm in [
            QkNormKind::None,
            QkNormKind::Weightless,
            QkNormKind::Standard,
            QkNormKind::OnePlusW,
        ] {
            for batch_mode in [
                AttentionBatchMode::SingleSlot,
                AttentionBatchMode::BatchedIndirect,
            ] {
                let spec = AttentionSpec {
                    op: AttentionOp::QkNormKvAppend,
                    kv_enc: QuantEncoding::Nvfp4,
                    pos_enc: PosEncKind::None,
                    mask: AttentionMaskKind::Causal,
                    qk_norm,
                    output_gate: OutputGateKind::None,
                    batch_mode,
                    head_dim: 128,
                    num_q_heads: 16,
                    num_kv_heads: 2,
                    num_splits: 1,
                    params: Vec::new(),
                };
                let prog = KernelProgram {
                    name: format!("test_qk_nvfp4_{qk_norm:?}_{batch_mode:?}").to_lowercase(),
                    entry_symbol: None,
                    schedule: spec.default_schedule(),
                    body: KernelBody::AttentionDesc(spec),
                    epilogue: Vec::new(),
                    tune_space: None,
                    description: String::new(),
                };
                let (kernel, report) = try_lower_to_block_ir(&prog)
                    .expect("all NVFP4 QkNormKvAppend modes must lower via BlockIr")
                    .expect("all 4 BlockIr passes must succeed");
                assert_eq!(report.verified_backends.len(), 4);

                let mut cu = String::new();
                emit_block_kernel_cuda(&mut cu, &kernel, false, false);
                assert!(verify_lowered_source(LoweredBackend::Cuda, &kernel.name, &cu).passed);

                let mut msl = String::new();
                emit_block_kernel_metal(&mut msl, &kernel);
                assert!(verify_lowered_source(LoweredBackend::Metal, &kernel.name, &msl).passed);

                let mut vk = String::new();
                emit_block_kernel_vulkan(&mut vk, &kernel);
                assert!(verify_lowered_source(LoweredBackend::Vulkan, &kernel.name, &vk).passed);

                let rocm = crate::dsl::lower_rocm::emit_rocm(&prog, TargetArch::RocmGfx1201)
                    .expect("ROCm emit via BlockIr");
                assert!(rocm.source.contains(&format!("void {}(", kernel.name)));
            }
        }
    }

    #[cfg(feature = "reference-eval")]
    #[test]
    fn phase3_mamba2_conv1d_silu_matches_fp64_reference() {
        // Test both k=4 fast path (with bias & stride/offset) and generic k=3 (no bias).
        for &(n_toks, channels, kernel_size, in_stride, in_offset, has_bias) in &[
            (4usize, 19usize, 4usize, 32usize, 5usize, true),
            (3, 11, 3, 16, 2, false),
        ] {
            let x_in: Vec<u16> = (0..(n_toks * in_stride))
                .map(|i| f64_to_bf16(((i as f64 * 0.37).sin()) * 1.5))
                .collect();
            let conv_w: Vec<f32> = (0..(channels * kernel_size))
                .map(|i| ((i as f32 * 0.19).cos()) * 0.5)
                .collect();
            let conv_b: Vec<f32> = (0..channels).map(|i| (i as f32 - 5.0) * 0.05).collect();
            let state_init: Vec<f32> = (0..(channels * (kernel_size - 1)))
                .map(|i| ((i as f32 * 0.23).sin()) * 0.4)
                .collect();

            let expected = ref_mamba2_conv1d_silu(
                &x_in,
                &conv_w,
                &conv_b,
                &state_init,
                n_toks,
                channels,
                kernel_size,
                in_stride,
                in_offset,
                has_bias,
            );

            for prec in [EvalPrecision::F64, EvalPrecision::F32] {
                let mut b_x = u16_as_bytes(&x_in);
                let mut b_w = f32_as_bytes(&conv_w);
                let mut b_b = f32_as_bytes(&conv_b);
                let mut b_st = f32_as_bytes(&state_init);
                let mut b_y = vec![0u8; n_toks * channels * 2];

                eval_canonical_block_ir(
                    "laminar_mamba2_conv1d_silu",
                    &mut [&mut b_x, &mut b_w, &mut b_b, &mut b_st, &mut b_y],
                    &[
                        EvalScalar::U32(n_toks as u32),
                        EvalScalar::U32(channels as u32),
                        EvalScalar::U32(kernel_size as u32),
                        EvalScalar::U32(in_stride as u32),
                        EvalScalar::U32(in_offset as u32),
                        EvalScalar::U32(u32::from(has_bias)),
                    ],
                    prec,
                )
                .expect("eval laminar_mamba2_conv1d_silu");

                let got_y = bytes_to_u16(&b_y);
                let got_st = bytes_to_f32(&b_st);
                let max_y_err = got_y
                    .iter()
                    .zip(&expected.out_y)
                    .map(|(&a, &b)| (bf16_to_f64(a) - bf16_to_f64(b)).abs())
                    .fold(0.0_f64, f64::max);
                let max_st_err = got_st
                    .iter()
                    .zip(&expected.conv_state)
                    .map(|(&a, &b)| (a - b).abs())
                    .fold(0.0_f32, f32::max);
                assert!(
                    max_y_err <= 1e-2,
                    "conv1d y mismatch (k={kernel_size}, prec={prec:?}): max_err={max_y_err}"
                );
                assert!(
                    max_st_err <= 1e-5,
                    "conv1d state mismatch (k={kernel_size}, prec={prec:?}): max_err={max_st_err}"
                );
            }
        }
    }

    #[cfg(feature = "reference-eval")]
    #[test]
    fn phase3_mamba2_ssd_scan_matches_fp64_reference() {
        // Test both d_state=128 fast path (partial head_dim=6 to exercise inactive warps)
        // and generic d_state=16 path.
        for &(n_toks, n_heads, head_dim, d_state, n_groups) in
            &[(3usize, 4usize, 6usize, 128usize, 2usize), (3, 4, 5, 16, 2)]
        {
            let d_inner = n_heads * head_dim;
            let ng_ds = n_groups * d_state;
            let x_bc_stride = d_inner + 2 * ng_ds;
            let dt_stride = x_bc_stride + n_heads + 4;
            let dt_offset = x_bc_stride + 2;

            let x_bc: Vec<u16> = (0..(n_toks * x_bc_stride))
                .map(|i| f64_to_bf16(((i as f64 * 0.13).sin()) * 0.5))
                .collect();
            let dt_in: Vec<u16> = (0..(n_toks * dt_stride))
                .map(|i| f64_to_bf16(((i as f64 * 0.29).cos()) * 1.2 - 0.5))
                .collect();
            let dt_bias: Vec<f32> = (0..n_heads).map(|h| -1.0 + 0.3 * (h as f32)).collect();
            let a_neg: Vec<f32> = (0..n_heads).map(|h| -0.5 - 0.2 * (h as f32)).collect();
            let d_skip: Vec<f32> = (0..n_heads).map(|h| 0.25 + 0.1 * (h as f32)).collect();
            let state_init: Vec<f32> = (0..(n_heads * head_dim * d_state))
                .map(|i| ((i as f32 * 0.07).sin()) * 0.2)
                .collect();

            let expected = ref_mamba2_ssd_scan(
                &x_bc,
                &dt_in,
                &dt_bias,
                &a_neg,
                &d_skip,
                &state_init,
                n_toks,
                n_heads,
                head_dim,
                d_state,
                n_groups,
                dt_stride,
                dt_offset,
                0.001,
                100.0,
            );

            for prec in [EvalPrecision::F64, EvalPrecision::F32] {
                let mut b_xbc = u16_as_bytes(&x_bc);
                let mut b_dt = u16_as_bytes(&dt_in);
                let mut b_bias = f32_as_bytes(&dt_bias);
                let mut b_aneg = f32_as_bytes(&a_neg);
                let mut b_dskip = f32_as_bytes(&d_skip);
                let mut b_ssm_state = f32_as_bytes(&state_init);
                let mut b_y = vec![0u8; n_toks * d_inner * 2];

                eval_canonical_block_ir(
                    "laminar_mamba2_ssd_scan",
                    &mut [
                        &mut b_xbc,
                        &mut b_dt,
                        &mut b_bias,
                        &mut b_aneg,
                        &mut b_dskip,
                        &mut b_ssm_state,
                        &mut b_y,
                    ],
                    &[
                        EvalScalar::U32(n_toks as u32),
                        EvalScalar::U32(n_heads as u32),
                        EvalScalar::U32(head_dim as u32),
                        EvalScalar::U32(d_state as u32),
                        EvalScalar::U32(n_groups as u32),
                        EvalScalar::U32(dt_stride as u32),
                        EvalScalar::U32(dt_offset as u32),
                        EvalScalar::F32(0.001),
                        EvalScalar::F32(100.0),
                    ],
                    prec,
                )
                .expect("eval laminar_mamba2_ssd_scan");

                let got_y = bytes_to_u16(&b_y);
                let got_st = bytes_to_f32(&b_ssm_state);
                let max_y_err = got_y
                    .iter()
                    .zip(&expected.y_out)
                    .map(|(&a, &b)| (bf16_to_f64(a) - bf16_to_f64(b)).abs())
                    .fold(0.0_f64, f64::max);
                let max_st_err = got_st
                    .iter()
                    .zip(&expected.ssm_state)
                    .map(|(&a, &b)| (a - b).abs())
                    .fold(0.0_f32, f32::max);
                assert!(
                    max_y_err <= 2e-2,
                    "ssd_scan y mismatch (d_state={d_state}, prec={prec:?}): max_err={max_y_err}"
                );
                assert!(
                    max_st_err <= 1e-4,
                    "ssd_scan state mismatch (d_state={d_state}, prec={prec:?}): max_err={max_st_err}"
                );
            }
        }
    }

    #[cfg(feature = "reference-eval")]
    #[test]
    fn phase3_mamba_rmsnorm_gated_matches_fp64_reference() {
        for &(n_toks, n_groups, group_size) in &[(3usize, 4usize, 512usize), (2, 3, 137)] {
            let d_inner = n_groups * group_size;
            let gate_stride = d_inner + 32;
            let gate_offset = 16;
            let eps = 1e-5_f32;

            let y: Vec<u16> = (0..(n_toks * d_inner))
                .map(|i| f64_to_bf16(((i as f64 * 0.17).sin()) * 1.4))
                .collect();
            let z_in: Vec<u16> = (0..(n_toks * gate_stride))
                .map(|i| f64_to_bf16(((i as f64 * 0.23).cos()) * 1.6))
                .collect();
            let w: Vec<f32> = (0..d_inner)
                .map(|i| 0.8 + 0.4 * ((i as f32 * 0.11).sin()))
                .collect();

            let expected = ref_mamba_rmsnorm_gated_bf16(
                &y,
                &z_in,
                &w,
                n_toks,
                n_groups,
                group_size,
                gate_stride,
                gate_offset,
                f64::from(eps),
            );

            for prec in [EvalPrecision::F64, EvalPrecision::F32] {
                let mut b_y = u16_as_bytes(&y);
                let mut b_z = u16_as_bytes(&z_in);
                let mut b_w = f32_as_bytes(&w);
                let mut b_out = vec![0u8; n_toks * d_inner * 2];

                eval_canonical_block_ir(
                    "laminar_mamba_rmsnorm_gated_bf16",
                    &mut [&mut b_y, &mut b_z, &mut b_w, &mut b_out],
                    &[
                        EvalScalar::U32(n_toks as u32),
                        EvalScalar::U32(n_groups as u32),
                        EvalScalar::U32(group_size as u32),
                        EvalScalar::U32(gate_stride as u32),
                        EvalScalar::U32(gate_offset as u32),
                        EvalScalar::F32(eps),
                    ],
                    prec,
                )
                .expect("eval laminar_mamba_rmsnorm_gated_bf16");

                let got = bytes_to_u16(&b_out);
                let max_err = got
                    .iter()
                    .zip(&expected)
                    .map(|(&a, &b)| (bf16_to_f64(a) - bf16_to_f64(b)).abs())
                    .fold(0.0_f64, f64::max);
                assert!(
                    max_err <= 2e-2,
                    "mamba_rmsnorm_gated mismatch (gs={group_size}, prec={prec:?}): max_err={max_err}"
                );
            }
        }
    }
}
