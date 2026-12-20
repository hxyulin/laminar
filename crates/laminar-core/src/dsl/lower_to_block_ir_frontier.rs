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

use crate::dsl::{
    abi::KernelAbi,
    block_dsl::{
        assign, bid_x, bid_y, block_reduce_max, block_reduce_sum, early_return_if, f32_lit, fma,
        gdim_x, grid_stride_for, l_add_assign, l_assign, l_fma_assign, l_for_u32, l_if, l_let_f32,
        l_let_u32, l_let_u64, l_store_bf16, l_store_f32, l_store_shared_f32, l_store_shared_u32,
        l_when, lane_pred, let_f32, let_u32, let_u64, load_bf16, load_f32, load_shared_f32,
        load_shared_u32, mk_kernel, row_reduce_1d, select, sync_cta, tid_x, u32_lit, u64_lit,
        uniform_for_u32, uniform_if, var,
    },
    block_ir::{
        AlignProof, BlockExpr, BlockKernel, LaneStmt, LaunchGeometry, MemSpace, ScalarType,
        SharedAlloc,
    },
    memory_model::AccessScope,
};

fn l_store_global_st(
    buf: &str,
    elem_ty: ScalarType,
    index: BlockExpr,
    value: BlockExpr,
) -> LaneStmt {
    LaneStmt::Store {
        space: MemSpace::Global,
        buf: buf.to_owned(),
        elem_ty,
        index,
        value,
        scope: AccessScope::SingleThread,
        align: AlignProof::Unaligned,
    }
}

// ============================================================================
// 1. laminar_layernorm_bf16
// ============================================================================

/// Builds `BlockKernel` for `laminar_layernorm_bf16`:
/// `y[r, c] = bf16((x[r, c] - mean) * rsqrt(var + eps) * gamma[c] + (has_bias ? beta[c] : 0))`.
pub(crate) fn build_layernorm_bf16(
    name: &str,
    abi: KernelAbi,
    launch: LaunchGeometry,
) -> BlockKernel {
    let threads = launch.block_dim[0];

    row_reduce_1d(
        name,
        abi,
        launch,
        "rows",
        "dim",
        vec![SharedAlloc::new(
            "s_red",
            ScalarType::F32,
            threads as usize,
            0,
        )],
        |_row, row_base| {
            vec![
                let_f32("sum_x", f32_lit(0.0)),
                grid_stride_for(
                    "c",
                    tid_x(),
                    var("dim"),
                    u32_lit(threads),
                    vec![l_add_assign(
                        "sum_x",
                        load_bf16("x", &row_base + var("c").to_u64()),
                    )],
                ),
                block_reduce_sum("total_x", var("sum_x"), "s_red", threads, true),
                let_f32("mean", var("total_x") / var("dim").to_f32()),
                let_f32("sum_sq", f32_lit(0.0)),
                grid_stride_for(
                    "c",
                    tid_x(),
                    var("dim"),
                    u32_lit(threads),
                    vec![
                        l_let_f32(
                            "dx",
                            load_bf16("x", &row_base + var("c").to_u64()) - var("mean"),
                        ),
                        l_fma_assign("sum_sq", var("dx"), var("dx")),
                    ],
                ),
                block_reduce_sum("total_sq", var("sum_sq"), "s_red", threads, false),
                let_f32(
                    "inv_std",
                    (var("total_sq") / var("dim").to_f32() + var("eps")).rsqrt(),
                ),
                grid_stride_for(
                    "c",
                    tid_x(),
                    var("dim"),
                    u32_lit(threads),
                    vec![
                        l_let_f32("xv", load_bf16("x", &row_base + var("c").to_u64())),
                        l_let_f32("g", load_bf16("gamma", var("c").to_u64())),
                        l_let_f32(
                            "out_val",
                            (var("xv") - var("mean")) * var("inv_std") * var("g"),
                        ),
                        l_when(
                            var("has_bias").ne_val(u32_lit(0)),
                            vec![l_add_assign(
                                "out_val",
                                load_bf16("beta", var("c").to_u64()),
                            )],
                        ),
                        l_store_bf16("y", row_base + var("c").to_u64(), var("out_val")),
                    ],
                ),
            ]
        },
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

    row_reduce_1d(
        name,
        abi,
        launch,
        "rows",
        "dim",
        Vec::new(),
        |_row, row_base| {
            vec![grid_stride_for(
                "c",
                tid_x(),
                var("dim"),
                u32_lit(threads),
                vec![
                    l_let_f32("xv", load_bf16("x", &row_base + var("c").to_u64())),
                    l_let_f32("bv", load_bf16("bias", var("c").to_u64())),
                    l_store_bf16("y", row_base + var("c").to_u64(), var("xv") + var("bv")),
                ],
            )]
        },
    )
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
    let idx = bid_x() * u32_lit(threads) + tid_x();
    let stride = gdim_x() * u32_lit(threads);
    let neg_limit = -var("limit");

    let body = vec![grid_stride_for(
        "i",
        idx,
        var("n_elems"),
        stride,
        vec![
            l_let_f32("g_raw", load_bf16("gate", var("i").to_u64())),
            l_let_f32("u_raw", load_bf16("up", var("i").to_u64())),
            l_let_f32("g", var("g_raw").clamp(neg_limit.clone(), var("limit"))),
            l_let_f32("u", var("u_raw").clamp(neg_limit, var("limit"))),
            l_let_f32("sig", (var("alpha") * var("g")).sigmoid()),
            l_store_bf16(
                "y",
                var("i").to_u64(),
                var("g") * var("sig") * (var("u") + var("up_offset")),
            ),
        ],
    )];

    mk_kernel(name, abi, launch, Vec::new(), body)
}

// ============================================================================
// 4. laminar_situ_bf16
// ============================================================================

/// Builds `BlockKernel` for `laminar_situ_bf16`:
/// `y[i] = bf16(x[i] * sigmoid(beta * x[i]) + linear_beta * x[i])`.
pub(crate) fn build_situ_bf16(name: &str, abi: KernelAbi, launch: LaunchGeometry) -> BlockKernel {
    let threads = launch.block_dim[0];
    let idx = bid_x() * u32_lit(threads) + tid_x();
    let stride = gdim_x() * u32_lit(threads);

    let body = vec![grid_stride_for(
        "i",
        idx,
        var("n_elems"),
        stride,
        vec![
            l_let_f32("xv", load_bf16("x", var("i").to_u64())),
            l_let_f32("sig", (var("beta") * var("xv")).sigmoid()),
            l_store_bf16(
                "y",
                var("i").to_u64(),
                fma(var("xv"), var("sig"), var("linear_beta") * var("xv")),
            ),
        ],
    )];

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
    let neg_inf = f32_lit(-3.402_823_5e38);
    let mask_val = f32_lit(-1.0e30);

    let body = vec![
        let_u32("tok", bid_x()),
        early_return_if(var("tok").ge(var("n_tokens"))),
        let_u64(
            "row_base",
            var("tok").to_u64() * var("num_experts").to_u64(),
        ),
        // Step 1: Compute per-expert base scores into s_scores[0..num_experts]
        uniform_if(
            var("scoring_mode").eq_val(u32_lit(0)),
            vec![
                let_f32("lmax", neg_inf.clone()),
                grid_stride_for(
                    "e",
                    tid_x(),
                    var("num_experts"),
                    u32_lit(threads),
                    vec![
                        l_let_f32(
                            "lv",
                            load_f32("logits", var("row_base") + var("e").to_u64()),
                        ),
                        l_assign("lmax", var("lmax").max(var("lv"))),
                    ],
                ),
                block_reduce_max("row_max", var("lmax"), "s_red", threads, true),
                let_f32("lsum", f32_lit(0.0)),
                grid_stride_for(
                    "e",
                    tid_x(),
                    var("num_experts"),
                    u32_lit(threads),
                    vec![
                        l_let_f32(
                            "lv",
                            load_f32("logits", var("row_base") + var("e").to_u64()),
                        ),
                        l_let_f32("ex", (var("lv") - var("row_max")).exp()),
                        l_store_shared_f32(
                            "s_scores",
                            var("e"),
                            var("ex"),
                            AccessScope::DisjointPerLane,
                        ),
                        l_add_assign("lsum", var("ex")),
                    ],
                ),
                block_reduce_sum("row_sum", var("lsum"), "s_red", threads, true),
                let_f32("inv_sum", f32_lit(1.0) / (var("row_sum") + f32_lit(1e-20))),
                grid_stride_for(
                    "e",
                    tid_x(),
                    var("num_experts"),
                    u32_lit(threads),
                    vec![l_store_shared_f32(
                        "s_scores",
                        var("e"),
                        load_shared_f32("s_scores", var("e"), AccessScope::DisjointPerLane)
                            * var("inv_sum"),
                        AccessScope::DisjointPerLane,
                    )],
                ),
            ],
            vec![grid_stride_for(
                "e",
                tid_x(),
                var("num_experts"),
                u32_lit(threads),
                vec![
                    l_let_f32(
                        "lv",
                        load_f32("logits", var("row_base") + var("e").to_u64()),
                    ),
                    l_let_f32("sc", f32_lit(0.0)),
                    l_if(
                        var("scoring_mode").eq_val(u32_lit(1)),
                        vec![l_assign("sc", var("lv").sigmoid())],
                        vec![
                            // scoring_mode == 2: sqrtsoftplus = sqrt(max(0, softplus(x)))
                            // Stable softplus: x > 20 ? x : log(1 + exp(x))
                            l_let_f32(
                                "sp",
                                select(
                                    var("lv").gt(f32_lit(20.0)),
                                    var("lv"),
                                    (f32_lit(1.0) + var("lv").exp()).log(),
                                ),
                            ),
                            l_assign("sc", var("sp").max(f32_lit(0.0)).sqrt()),
                        ],
                    ),
                    l_store_shared_f32(
                        "s_scores",
                        var("e"),
                        var("sc"),
                        AccessScope::DisjointPerLane,
                    ),
                ],
            )],
        ),
        // Step 2: Populate s_sel[e] = s_scores[e] + (has_bias != 0 ? bias[e] : 0)
        grid_stride_for(
            "e",
            tid_x(),
            var("num_experts"),
            u32_lit(threads),
            vec![
                l_let_f32(
                    "sel",
                    load_shared_f32("s_scores", var("e"), AccessScope::DisjointPerLane),
                ),
                l_when(
                    var("has_bias").ne_val(u32_lit(0)),
                    vec![l_add_assign("sel", load_f32("bias", var("e").to_u64()))],
                ),
                l_store_shared_f32("s_sel", var("e"), var("sel"), AccessScope::DisjointPerLane),
            ],
        ),
        sync_cta(),
        // Step 3: Lane 0 performs deterministic group selection + top-K + renorm + scaling
        lane_pred(
            tid_x().eq_val(u32_lit(0)),
            vec![
                l_when(
                    var("n_group")
                        .gt(u32_lit(1))
                        .and(var("topk_group").lt(var("n_group"))),
                    vec![
                        l_let_u32("gs", var("num_experts") / var("n_group")),
                        l_for_u32(
                            "g",
                            u32_lit(0),
                            var("n_group"),
                            u32_lit(1),
                            vec![
                                l_let_f32("b1", mask_val.clone()),
                                l_let_f32("b2", mask_val.clone()),
                                l_let_u32("g_base", var("g") * var("gs")),
                                l_for_u32(
                                    "j",
                                    u32_lit(0),
                                    var("gs"),
                                    u32_lit(1),
                                    vec![
                                        l_let_f32(
                                            "sv",
                                            load_shared_f32(
                                                "s_sel",
                                                var("g_base") + var("j"),
                                                AccessScope::SingleThread,
                                            ),
                                        ),
                                        l_if(
                                            var("sv").gt(var("b1")),
                                            vec![
                                                l_assign("b2", var("b1")),
                                                l_assign("b1", var("sv")),
                                            ],
                                            vec![l_when(
                                                var("sv").gt(var("b2")),
                                                vec![l_assign("b2", var("sv"))],
                                            )],
                                        ),
                                    ],
                                ),
                                l_store_shared_f32(
                                    "s_grp",
                                    var("g"),
                                    select(
                                        var("gs").ge(u32_lit(2)),
                                        var("b1") + var("b2"),
                                        var("b1"),
                                    ),
                                    AccessScope::SingleThread,
                                ),
                                l_store_shared_u32(
                                    "s_grp_ok",
                                    var("g"),
                                    u32_lit(0),
                                    AccessScope::SingleThread,
                                ),
                            ],
                        ),
                        // Pick topk_group winning groups
                        l_for_u32(
                            "gk",
                            u32_lit(0),
                            var("topk_group"),
                            u32_lit(1),
                            vec![
                                l_let_f32("best_gv", neg_inf.clone()),
                                l_let_u32("best_gi", u32_lit(0)),
                                l_for_u32(
                                    "g",
                                    u32_lit(0),
                                    var("n_group"),
                                    u32_lit(1),
                                    vec![l_when(
                                        load_shared_u32(
                                            "s_grp_ok",
                                            var("g"),
                                            AccessScope::SingleThread,
                                        )
                                        .eq_val(u32_lit(0)),
                                        vec![
                                            l_let_f32(
                                                "gv",
                                                load_shared_f32(
                                                    "s_grp",
                                                    var("g"),
                                                    AccessScope::SingleThread,
                                                ),
                                            ),
                                            l_when(
                                                var("gv").gt(var("best_gv")),
                                                vec![
                                                    l_assign("best_gv", var("gv")),
                                                    l_assign("best_gi", var("g")),
                                                ],
                                            ),
                                        ],
                                    )],
                                ),
                                l_store_shared_u32(
                                    "s_grp_ok",
                                    var("best_gi"),
                                    u32_lit(1),
                                    AccessScope::SingleThread,
                                ),
                            ],
                        ),
                        // Mask out unselected groups in s_sel
                        l_for_u32(
                            "e",
                            u32_lit(0),
                            var("num_experts"),
                            u32_lit(1),
                            vec![l_when(
                                load_shared_u32(
                                    "s_grp_ok",
                                    var("e") / var("gs"),
                                    AccessScope::SingleThread,
                                )
                                .eq_val(u32_lit(0)),
                                vec![l_store_shared_f32(
                                    "s_sel",
                                    var("e"),
                                    mask_val.clone(),
                                    AccessScope::SingleThread,
                                )],
                            )],
                        ),
                    ],
                ),
                // Select top_k experts across s_sel[0..num_experts]
                l_let_u64("out_base", var("tok").to_u64() * var("top_k").to_u64()),
                l_let_f32("w_sum", f32_lit(0.0)),
                l_for_u32(
                    "k",
                    u32_lit(0),
                    var("top_k"),
                    u32_lit(1),
                    vec![
                        l_let_f32("best_v", neg_inf),
                        l_let_u32("best_e", u32_lit(0)),
                        l_for_u32(
                            "e",
                            u32_lit(0),
                            var("num_experts"),
                            u32_lit(1),
                            vec![
                                l_let_f32(
                                    "sv",
                                    load_shared_f32("s_sel", var("e"), AccessScope::SingleThread),
                                ),
                                l_when(
                                    var("sv").gt(var("best_v")),
                                    vec![
                                        l_assign("best_v", var("sv")),
                                        l_assign("best_e", var("e")),
                                    ],
                                ),
                            ],
                        ),
                        l_let_f32(
                            "w_val",
                            load_shared_f32("s_scores", var("best_e"), AccessScope::SingleThread),
                        ),
                        l_store_shared_f32(
                            "s_sel",
                            var("best_e"),
                            mask_val,
                            AccessScope::SingleThread,
                        ),
                        l_store_global_st(
                            "topk_ids",
                            ScalarType::U32,
                            var("out_base") + var("k").to_u64(),
                            var("best_e"),
                        ),
                        l_store_global_st(
                            "topk_weights",
                            ScalarType::F32,
                            var("out_base") + var("k").to_u64(),
                            var("w_val"),
                        ),
                        l_add_assign("w_sum", var("w_val")),
                    ],
                ),
                l_let_f32(
                    "scale",
                    select(
                        var("renorm").ne_val(u32_lit(0)),
                        var("routed_scaling_factor") / (var("w_sum") + f32_lit(1e-20)),
                        var("routed_scaling_factor"),
                    ),
                ),
                l_for_u32(
                    "k",
                    u32_lit(0),
                    var("top_k"),
                    u32_lit(1),
                    vec![
                        l_let_u64("w_idx", var("out_base") + var("k").to_u64()),
                        l_let_f32("cur_w", load_f32("topk_weights", var("w_idx"))),
                        l_store_global_st(
                            "topk_weights",
                            ScalarType::F32,
                            var("w_idx"),
                            var("cur_w") * var("scale"),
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
    let neg_inf = f32_lit(-3.402_823_5e38);

    let body = vec![
        let_u32("tok", bid_x()),
        early_return_if(var("tok").ge(var("n_tokens"))),
        let_u64(
            "tok_state_base",
            var("tok").to_u64() * var("num_states").to_u64() * var("dim").to_u64(),
        ),
        // Compute logit[k] = inv_rms(states[tok, k]) * sum_h (states[tok, k, h] * w[h] * q[h])
        uniform_for_u32(
            "k",
            u32_lit(0),
            var("num_states"),
            u32_lit(1),
            vec![
                let_u64(
                    "st_base",
                    var("tok_state_base") + var("k").to_u64() * var("dim").to_u64(),
                ),
                let_f32("ss", f32_lit(0.0)),
                let_f32("dot_acc", f32_lit(0.0)),
                grid_stride_for(
                    "h",
                    tid_x(),
                    var("dim"),
                    u32_lit(threads),
                    vec![
                        l_let_f32(
                            "sv",
                            load_bf16("states", var("st_base") + var("h").to_u64()),
                        ),
                        l_let_f32("qv", load_bf16("q", var("h").to_u64())),
                        l_let_f32("nw", f32_lit(1.0)),
                        l_when(
                            var("has_norm_w").ne_val(u32_lit(0)),
                            vec![l_assign("nw", load_bf16("norm_w", var("h").to_u64()))],
                        ),
                        l_fma_assign("ss", var("sv"), var("sv")),
                        l_fma_assign("dot_acc", var("sv") * var("nw"), var("qv")),
                    ],
                ),
                block_reduce_sum("total_ss", var("ss"), "s_red", threads, true),
                block_reduce_sum("total_dot", var("dot_acc"), "s_red", threads, true),
                let_f32(
                    "inv_rms",
                    (var("total_ss") / var("dim").to_f32() + var("eps")).rsqrt(),
                ),
                lane_pred(
                    tid_x().eq_val(u32_lit(0)),
                    vec![l_store_shared_f32(
                        "s_logits",
                        var("k"),
                        var("total_dot") * var("inv_rms"),
                        AccessScope::SingleThread,
                    )],
                ),
            ],
        ),
        sync_cta(),
        // Lane 0 computes softmax over s_logits[0..num_states] -> s_weights[0..num_states]
        lane_pred(
            tid_x().eq_val(u32_lit(0)),
            vec![
                l_let_f32("m_max", neg_inf),
                l_for_u32(
                    "k",
                    u32_lit(0),
                    var("num_states"),
                    u32_lit(1),
                    vec![l_assign(
                        "m_max",
                        var("m_max").max(load_shared_f32(
                            "s_logits",
                            var("k"),
                            AccessScope::SingleThread,
                        )),
                    )],
                ),
                l_let_f32("w_sum", f32_lit(0.0)),
                l_for_u32(
                    "k",
                    u32_lit(0),
                    var("num_states"),
                    u32_lit(1),
                    vec![
                        l_let_f32(
                            "ex",
                            (load_shared_f32("s_logits", var("k"), AccessScope::SingleThread)
                                - var("m_max"))
                            .exp(),
                        ),
                        l_store_shared_f32(
                            "s_weights",
                            var("k"),
                            var("ex"),
                            AccessScope::SingleThread,
                        ),
                        l_add_assign("w_sum", var("ex")),
                    ],
                ),
                l_let_f32("inv_w", f32_lit(1.0) / (var("w_sum") + f32_lit(1e-20))),
                l_for_u32(
                    "k",
                    u32_lit(0),
                    var("num_states"),
                    u32_lit(1),
                    vec![l_store_shared_f32(
                        "s_weights",
                        var("k"),
                        load_shared_f32("s_weights", var("k"), AccessScope::SingleThread)
                            * var("inv_w"),
                        AccessScope::SingleThread,
                    )],
                ),
            ],
        ),
        sync_cta(),
        // Weighted sum across K states into out[tok, h]
        let_u64("out_base", var("tok").to_u64() * var("dim").to_u64()),
        grid_stride_for(
            "h",
            tid_x(),
            var("dim"),
            u32_lit(threads),
            vec![
                l_let_f32("acc", f32_lit(0.0)),
                l_for_u32(
                    "k",
                    u32_lit(0),
                    var("num_states"),
                    u32_lit(1),
                    vec![
                        l_let_f32(
                            "wk",
                            load_shared_f32("s_weights", var("k"), AccessScope::CrossWarp),
                        ),
                        l_let_f32(
                            "sv",
                            load_bf16(
                                "states",
                                var("tok_state_base")
                                    + var("k").to_u64() * var("dim").to_u64()
                                    + var("h").to_u64(),
                            ),
                        ),
                        l_fma_assign("acc", var("wk"), var("sv")),
                    ],
                ),
                l_store_bf16("out", var("out_base") + var("h").to_u64(), var("acc")),
            ],
        ),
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
pub(crate) fn build_mhc_mix_bf16(
    name: &str,
    abi: KernelAbi,
    launch: LaunchGeometry,
) -> BlockKernel {
    let threads = launch.block_dim[0];

    let body = vec![
        let_u32("tok", bid_x()),
        let_u32("s_out", bid_y()),
        early_return_if(
            var("tok")
                .ge(var("n_tokens"))
                .or(var("s_out").ge(var("num_streams"))),
        ),
        let_f32("hp", load_f32("h_post", var("s_out").to_u64())),
        let_u64(
            "h_res_row",
            var("s_out").to_u64() * var("num_streams").to_u64(),
        ),
        let_u64(
            "tok_stream_base",
            var("tok").to_u64() * var("num_streams").to_u64() * var("dim").to_u64(),
        ),
        let_u64("branch_base", var("tok").to_u64() * var("dim").to_u64()),
        let_u64(
            "out_base",
            var("tok_stream_base") + var("s_out").to_u64() * var("dim").to_u64(),
        ),
        grid_stride_for(
            "h",
            tid_x(),
            var("dim"),
            u32_lit(threads),
            vec![
                l_let_f32(
                    "acc",
                    var("hp") * load_bf16("branch", var("branch_base") + var("h").to_u64()),
                ),
                l_for_u32(
                    "s_in",
                    u32_lit(0),
                    var("num_streams"),
                    u32_lit(1),
                    vec![
                        l_let_f32(
                            "coeff",
                            load_f32("h_res", var("h_res_row") + var("s_in").to_u64()),
                        ),
                        l_let_f32(
                            "sv",
                            load_bf16(
                                "streams_in",
                                var("tok_stream_base")
                                    + var("s_in").to_u64() * var("dim").to_u64()
                                    + var("h").to_u64(),
                            ),
                        ),
                        l_fma_assign("acc", var("coeff"), var("sv")),
                    ],
                ),
                l_store_bf16(
                    "streams_out",
                    var("out_base") + var("h").to_u64(),
                    var("acc"),
                ),
            ],
        ),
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
pub(crate) fn build_conv1d_short_bf16(
    name: &str,
    abi: KernelAbi,
    launch: LaunchGeometry,
) -> BlockKernel {
    let threads = launch.block_dim[0];
    let c_expr = bid_x() * u32_lit(threads) + tid_x();

    let body = vec![
        early_return_if(
            var("n_tokens")
                .eq_val(u32_lit(0))
                .or(var("k_size").eq_val(u32_lit(0))),
        ),
        let_u32("state_len", var("k_size") - u32_lit(1)),
        lane_pred(
            c_expr.clone().lt(var("channels")),
            vec![
                l_let_u32("c", c_expr),
                l_let_f32("bias", f32_lit(0.0)),
                l_when(
                    var("has_bias").ne_val(u32_lit(0)),
                    vec![l_assign("bias", load_f32("conv_b", var("c").to_u64()))],
                ),
                l_let_u64("st_base", var("c").to_u64() * var("state_len").to_u64()),
                l_let_u64("w_base", var("c").to_u64() * var("k_size").to_u64()),
                l_for_u32(
                    "t",
                    u32_lit(0),
                    var("n_tokens"),
                    u32_lit(1),
                    vec![
                        l_let_u64(
                            "io_idx",
                            var("t").to_u64() * var("channels").to_u64() + var("c").to_u64(),
                        ),
                        l_let_f32("xt", load_bf16("x", var("io_idx"))),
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
                            var("xt"),
                            load_f32("conv_w", var("w_base") + var("state_len").to_u64()),
                        ),
                        // Shift conv_state left by 1 and push xt into newest slot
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
                                    var("xt"),
                                ),
                            ],
                        ),
                        l_let_f32(
                            "out_val",
                            select(
                                var("apply_silu").ne_val(u32_lit(0)),
                                var("acc").silu(),
                                var("acc"),
                            ),
                        ),
                        l_store_bf16("y", var("io_idx"), var("out_val")),
                    ],
                ),
            ],
        ),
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
pub(crate) fn build_delta_rule_step_bf16(
    name: &str,
    abi: KernelAbi,
    launch: LaunchGeometry,
) -> BlockKernel {
    let threads = launch.block_dim[0];

    let body = vec![
        let_u32("h", bid_x()),
        early_return_if(var("h").ge(var("n_heads"))),
        let_u64(
            "head_state_base",
            var("h").to_u64() * var("k_dim").to_u64() * var("v_dim").to_u64(),
        ),
        uniform_for_u32(
            "t",
            u32_lit(0),
            var("n_tokens"),
            u32_lit(1),
            vec![
                let_u64(
                    "th",
                    var("t").to_u64() * var("n_heads").to_u64() + var("h").to_u64(),
                ),
                let_u64("qk_base", var("th") * var("k_dim").to_u64()),
                let_u64("v_base", var("th") * var("v_dim").to_u64()),
                let_f32("beta_t", load_f32("beta", var("th"))),
                grid_stride_for(
                    "j",
                    tid_x(),
                    var("v_dim"),
                    u32_lit(threads),
                    vec![
                        l_let_f32("v_pred", f32_lit(0.0)),
                        // Pass 1: decay state in-place and accumulate v_pred[j] = sum_d S_dec[d, j] * k[d]
                        l_for_u32(
                            "d",
                            u32_lit(0),
                            var("k_dim"),
                            u32_lit(1),
                            vec![
                                l_let_u64(
                                    "s_idx",
                                    var("head_state_base")
                                        + var("d").to_u64() * var("v_dim").to_u64()
                                        + var("j").to_u64(),
                                ),
                                l_let_f32("g", f32_lit(1.0)),
                                l_if(
                                    var("vector_decay").ne_val(u32_lit(0)),
                                    vec![l_assign(
                                        "g",
                                        load_f32("decay", var("qk_base") + var("d").to_u64()),
                                    )],
                                    vec![l_assign("g", load_f32("decay", var("th")))],
                                ),
                                l_let_f32("s_dec", load_f32("state", var("s_idx")) * var("g")),
                                l_store_f32("state", var("s_idx"), var("s_dec")),
                                l_let_f32("kd", load_bf16("k", var("qk_base") + var("d").to_u64())),
                                l_fma_assign("v_pred", var("s_dec"), var("kd")),
                            ],
                        ),
                        l_let_f32("vj", load_bf16("v", var("v_base") + var("j").to_u64())),
                        l_let_f32("delta", var("beta_t") * (var("vj") - var("v_pred"))),
                        // Pass 2: rank-1 update S_t[d, j] += k[d] * delta and readout y[j] = sum_d S_t[d, j] * q[d]
                        l_let_f32("y_acc", f32_lit(0.0)),
                        l_for_u32(
                            "d",
                            u32_lit(0),
                            var("k_dim"),
                            u32_lit(1),
                            vec![
                                l_let_u64(
                                    "s_idx",
                                    var("head_state_base")
                                        + var("d").to_u64() * var("v_dim").to_u64()
                                        + var("j").to_u64(),
                                ),
                                l_let_f32("kd", load_bf16("k", var("qk_base") + var("d").to_u64())),
                                l_let_f32("qd", load_bf16("q", var("qk_base") + var("d").to_u64())),
                                l_let_f32(
                                    "s_new",
                                    fma(var("kd"), var("delta"), load_f32("state", var("s_idx"))),
                                ),
                                l_store_f32("state", var("s_idx"), var("s_new")),
                                l_fma_assign("y_acc", var("s_new"), var("qd")),
                            ],
                        ),
                        l_store_bf16("y", var("v_base") + var("j").to_u64(), var("y_acc")),
                    ],
                ),
            ],
        ),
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

    let body = vec![
        let_u32("qh", bid_x()),
        let_u32("t", bid_y()),
        early_return_if(
            var("qh")
                .ge(var("n_q_heads"))
                .or(var("t").ge(var("n_toks"))),
        ),
        let_u32("gqa", var("n_q_heads") / var("n_kv_heads")),
        let_u32("kvh", var("qh") / var("gqa")),
        let_u32("q_pos", var("pos0") + var("t")),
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
        let_u64(
            "q_base",
            (var("t").to_u64() * var("n_q_heads").to_u64() + var("qh").to_u64())
                * var("head_dim").to_u64(),
        ),
        // Stage Q into s_q and initialize s_acc = 0.0 (disjoint per lane!)
        grid_stride_for(
            "d",
            tid_x(),
            var("head_dim"),
            u32_lit(threads),
            vec![
                l_store_shared_f32(
                    "s_q",
                    var("d"),
                    load_bf16("q", var("q_base") + var("d").to_u64()),
                    AccessScope::DisjointPerLane,
                ),
                l_store_shared_f32(
                    "s_acc",
                    var("d"),
                    f32_lit(0.0),
                    AccessScope::DisjointPerLane,
                ),
            ],
        ),
        sync_cta(),
        // Initialize online softmax with learned per-head attention sink logit: m = sinks[qh], l = 1.0
        let_f32("m_run", load_f32("sinks", var("qh").to_u64())),
        let_f32("l_run", f32_lit(1.0)),
        uniform_for_u32(
            "kv_pos",
            var("start_pos"),
            var("end_pos"),
            u32_lit(1),
            vec![
                let_u32(
                    "slot",
                    select(
                        var("is_ring").ne_val(u32_lit(0)),
                        var("kv_pos") % var("kv_cap"),
                        var("kv_pos"),
                    ),
                ),
                let_u64(
                    "kv_base",
                    (var("slot").to_u64() * var("n_kv_heads").to_u64() + var("kvh").to_u64())
                        * var("head_dim").to_u64(),
                ),
                let_f32("pdot", f32_lit(0.0)),
                grid_stride_for(
                    "d",
                    tid_x(),
                    var("head_dim"),
                    u32_lit(threads),
                    vec![l_fma_assign(
                        "pdot",
                        load_shared_f32("s_q", var("d"), AccessScope::DisjointPerLane),
                        load_bf16("k_cache", var("kv_base") + var("d").to_u64()),
                    )],
                ),
                block_reduce_sum("dot", var("pdot"), "s_red", threads, true),
                let_f32("raw_logit", var("dot") * var("scale")),
                let_f32(
                    "logit",
                    select(
                        var("softcap").gt(f32_lit(0.0)),
                        var("softcap") * (var("raw_logit") / var("softcap")).tanh(),
                        var("raw_logit"),
                    ),
                ),
                let_f32("m_new", var("m_run").max(var("logit"))),
                let_f32("alpha", (var("m_run") - var("m_new")).exp()),
                let_f32("prob", (var("logit") - var("m_new")).exp()),
                assign("l_run", fma(var("l_run"), var("alpha"), var("prob"))),
                assign("m_run", var("m_new")),
                grid_stride_for(
                    "d",
                    tid_x(),
                    var("head_dim"),
                    u32_lit(threads),
                    vec![
                        l_let_f32(
                            "vv",
                            load_bf16("v_cache", var("kv_base") + var("d").to_u64()),
                        ),
                        l_store_shared_f32(
                            "s_acc",
                            var("d"),
                            fma(
                                var("prob"),
                                var("vv"),
                                load_shared_f32("s_acc", var("d"), AccessScope::DisjointPerLane)
                                    * var("alpha"),
                            ),
                            AccessScope::DisjointPerLane,
                        ),
                    ],
                ),
            ],
        ),
        let_f32("inv_l", f32_lit(1.0) / var("l_run")),
        grid_stride_for(
            "d",
            tid_x(),
            var("head_dim"),
            u32_lit(threads),
            vec![l_store_bf16(
                "out",
                var("q_base") + var("d").to_u64(),
                load_shared_f32("s_acc", var("d"), AccessScope::DisjointPerLane) * var("inv_l"),
            )],
        ),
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
