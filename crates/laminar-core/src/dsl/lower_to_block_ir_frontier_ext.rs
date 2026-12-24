//! Extended Frontier Canonical `BlockIr` Builders (10 Generic Cross-Architecture Operators).
//!
//! Lowers 10 generic operators from `stdlib/core/*.lam` directly into Laminar's 4-pass-verified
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
//! 9. `laminar_sparse_kv_attn_sink_nvfp4` — Packed block-16 NVFP4 sparse shared-KV attention with sink
//! 10. `laminar_quant_pack_nvfp4_b16_bf16` — Block-16 E2M1 + FP8 E4M3 NVFP4 quantization packer

use crate::dsl::{
    abi::KernelAbi,
    block_dsl::{
        add_assign, assign, bid_x, bid_y, bid_z, block_reduce_sum, early_return_if, f32_lit, fma,
        fma_assign, grid_stride_for, i32_lit, l_add_assign, l_assign, l_fma_assign, l_for_u32,
        l_for_u32_unroll, l_let_f32, l_let_u8, l_let_u32, l_let_u64, l_let_vec, l_local_array,
        l_store_bf16, l_store_f32, l_store_local, l_store_shared_f32, l_store_u8, l_when, lane_id,
        lane_if, let_bool, let_f32, let_i32, let_u32, let_u64, load_bf16, load_e4m3, load_f32,
        load_i32, load_local_f32, load_shared_f32, load_u8, load_u32, load_ue8m0, mk_kernel,
        select, sync_cta, tid_x, u32_lit, u64_lit, uniform_for_u32, uniform_if, uniform_when, var,
        warp_id, warp_reduce_sum,
    },
    block_ir::{
        AlignProof, BlockExpr, BlockKernel, BlockStmt, LaneStmt, LaunchGeometry, MemSpace,
        ScalarType, SharedAlloc, VecLoadStore,
    },
    memory_model::AccessScope,
};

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
    let s = var("num_streams");
    let ss = var("ss");
    let two_s = var("two_s");
    let mix_base = var("mix_base");
    let disjoint = AccessScope::DisjointPerLane;

    let col_norm = || -> BlockStmt {
        lane_if(
            tid_x().lt(s.clone()),
            vec![
                l_let_f32("csum", f32_lit(0.0)),
                l_for_u32(
                    "j",
                    u32_lit(0),
                    s.clone(),
                    u32_lit(1),
                    vec![l_add_assign(
                        "csum",
                        load_shared_f32("s_mat", var("j") * &s + tid_x(), disjoint),
                    )],
                ),
                l_let_f32("inv_c", f32_lit(1.0) / (var("csum") + var("eps"))),
                l_for_u32(
                    "j",
                    u32_lit(0),
                    s.clone(),
                    u32_lit(1),
                    vec![l_store_shared_f32(
                        "s_mat",
                        var("j") * &s + tid_x(),
                        load_shared_f32("s_mat", var("j") * &s + tid_x(), disjoint) * var("inv_c"),
                        disjoint,
                    )],
                ),
            ],
            vec![],
        )
    };

    let body = vec![
        let_u32("tok", bid_x()),
        early_return_if(var("tok").ge(var("n_tokens"))),
        let_u32("ss", &s * &s),
        let_u32("two_s", &s << u32_lit(1)),
        let_u32("stride", &two_s + &ss),
        let_u64("mix_base", var("tok").to_u64() * var("stride").to_u64()),
        let_f32("sc0", load_f32("scale", u64_lit(0))),
        let_f32("sc1", load_f32("scale", u64_lit(1))),
        let_f32("sc2", load_f32("scale", u64_lit(2))),
        // Compute pre[t, j] and post[t, j] for j = tid < num_streams.
        lane_if(
            tid_x().lt(s.clone()),
            vec![
                l_let_u64(
                    "p_idx",
                    var("tok").to_u64() * s.clone().to_u64() + tid_x().to_u64(),
                ),
                l_let_f32(
                    "pre_in",
                    fma(
                        load_f32("mixes", &mix_base + tid_x().to_u64()),
                        var("sc0"),
                        load_f32("base", tid_x().to_u64()),
                    ),
                ),
                l_store_f32("pre", var("p_idx"), var("pre_in").sigmoid() + var("eps")),
                l_let_u64("s_tid", (&s + tid_x()).to_u64()),
                l_let_f32(
                    "post_in",
                    fma(
                        load_f32("mixes", &mix_base + var("s_tid")),
                        var("sc1"),
                        load_f32("base", var("s_tid")),
                    ),
                ),
                l_store_f32(
                    "post",
                    var("p_idx"),
                    f32_lit(2.0) * var("post_in").sigmoid(),
                ),
            ],
            vec![],
        ),
        // Load raw SxS matrix into s_mat[0..S*S].
        lane_if(
            tid_x().lt(ss.clone()),
            vec![
                l_let_u64("c_off", (two_s + tid_x()).to_u64()),
                l_store_shared_f32(
                    "s_mat",
                    tid_x(),
                    fma(
                        load_f32("mixes", mix_base + var("c_off")),
                        var("sc2"),
                        load_f32("base", var("c_off")),
                    ),
                    disjoint,
                ),
            ],
            vec![],
        ),
        sync_cta(),
        // Sinkhorn iterations (if sinkhorn_iters > 0).
        uniform_when(
            var("sinkhorn_iters").gt(u32_lit(0)),
            vec![
                // Iter 0: row-softmax + eps (thread j = tid owns row j).
                lane_if(
                    tid_x().lt(s.clone()),
                    vec![
                        l_let_u32("row_off", tid_x() * &s),
                        l_let_f32("rmax", load_shared_f32("s_mat", var("row_off"), disjoint)),
                        l_for_u32(
                            "k",
                            u32_lit(1),
                            s.clone(),
                            u32_lit(1),
                            vec![l_assign(
                                "rmax",
                                var("rmax").max(load_shared_f32(
                                    "s_mat",
                                    var("row_off") + var("k"),
                                    disjoint,
                                )),
                            )],
                        ),
                        l_let_f32("rsum", f32_lit(0.0)),
                        l_for_u32(
                            "k",
                            u32_lit(0),
                            s.clone(),
                            u32_lit(1),
                            vec![
                                l_let_f32(
                                    "ev",
                                    (load_shared_f32("s_mat", var("row_off") + var("k"), disjoint)
                                        - var("rmax"))
                                    .exp(),
                                ),
                                l_store_shared_f32(
                                    "s_mat",
                                    var("row_off") + var("k"),
                                    var("ev"),
                                    disjoint,
                                ),
                                l_add_assign("rsum", var("ev")),
                            ],
                        ),
                        l_let_f32("inv_r", f32_lit(1.0) / var("rsum")),
                        l_for_u32(
                            "k",
                            u32_lit(0),
                            s.clone(),
                            u32_lit(1),
                            vec![l_store_shared_f32(
                                "s_mat",
                                var("row_off") + var("k"),
                                fma(
                                    load_shared_f32("s_mat", var("row_off") + var("k"), disjoint),
                                    var("inv_r"),
                                    var("eps"),
                                ),
                                disjoint,
                            )],
                        ),
                    ],
                    vec![],
                ),
                sync_cta(),
                // Iter 0: col-normalize /(col_sum + eps) (thread k = tid owns col k).
                col_norm(),
                sync_cta(),
                // Iters 1..sinkhorn_iters: row-normalize then col-normalize.
                uniform_for_u32(
                    "it",
                    u32_lit(1),
                    var("sinkhorn_iters"),
                    u32_lit(1),
                    vec![
                        lane_if(
                            tid_x().lt(s.clone()),
                            vec![
                                l_let_u32("row_off", tid_x() * &s),
                                l_let_f32("rsum", f32_lit(0.0)),
                                l_for_u32(
                                    "k",
                                    u32_lit(0),
                                    s.clone(),
                                    u32_lit(1),
                                    vec![l_add_assign(
                                        "rsum",
                                        load_shared_f32(
                                            "s_mat",
                                            var("row_off") + var("k"),
                                            disjoint,
                                        ),
                                    )],
                                ),
                                l_let_f32("inv_r", f32_lit(1.0) / (var("rsum") + var("eps"))),
                                l_for_u32(
                                    "k",
                                    u32_lit(0),
                                    s.clone(),
                                    u32_lit(1),
                                    vec![l_store_shared_f32(
                                        "s_mat",
                                        var("row_off") + var("k"),
                                        load_shared_f32(
                                            "s_mat",
                                            var("row_off") + var("k"),
                                            disjoint,
                                        ) * var("inv_r"),
                                        disjoint,
                                    )],
                                ),
                            ],
                            vec![],
                        ),
                        sync_cta(),
                        col_norm(),
                        sync_cta(),
                    ],
                ),
            ],
        ),
        // Store final comb[t, j, k].
        lane_if(
            tid_x().lt(ss.clone()),
            vec![l_store_f32(
                "comb",
                var("tok").to_u64() * ss.to_u64() + tid_x().to_u64(),
                load_shared_f32("s_mat", tid_x(), disjoint),
            )],
            vec![],
        ),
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
pub(crate) fn build_mhc_pre_bf16(
    name: &str,
    abi: KernelAbi,
    launch: LaunchGeometry,
) -> BlockKernel {
    let threads = launch.block_dim[0];

    let body = vec![
        let_u32("tok", bid_y()),
        early_return_if(var("tok").ge(var("n_tokens"))),
        let_u32("d", bid_x() * u32_lit(threads) + tid_x()),
        let_u64(
            "pre_base",
            var("tok").to_u64() * var("num_streams").to_u64(),
        ),
        let_u64("x_tok_base", var("pre_base") * var("dim").to_u64()),
        lane_if(
            var("d").lt(var("dim")),
            vec![
                l_let_f32("acc", f32_lit(0.0)),
                l_for_u32(
                    "j",
                    u32_lit(0),
                    var("num_streams"),
                    u32_lit(1),
                    vec![
                        l_let_f32("w", load_f32("pre", var("pre_base") + var("j").to_u64())),
                        l_let_f32(
                            "xv",
                            load_bf16(
                                "x",
                                var("x_tok_base")
                                    + var("j").to_u64() * var("dim").to_u64()
                                    + var("d").to_u64(),
                            ),
                        ),
                        l_fma_assign("acc", var("w"), var("xv")),
                    ],
                ),
                l_store_bf16(
                    "y",
                    var("tok").to_u64() * var("dim").to_u64() + var("d").to_u64(),
                    var("acc"),
                ),
            ],
            vec![],
        ),
    ];

    mk_kernel(name, abi, launch, Vec::new(), body)
}

// ============================================================================
// 3. laminar_mhc_post_bf16
// ============================================================================

/// Builds `BlockKernel` for `laminar_mhc_post_bf16`:
/// `out[t, k, d] = bf16(post[t, k] * float(branch[t, d]) + sum_{j=0..S-1} comb[t, j, k] * float(residual[t, j, d]))`.
/// Launch: `grid = [ceil(dim / 256), num_streams, n_tokens]`, `block = [256, 1, 1]`.
pub(crate) fn build_mhc_post_bf16(
    name: &str,
    abi: KernelAbi,
    launch: LaunchGeometry,
) -> BlockKernel {
    let threads = launch.block_dim[0];

    let body = vec![
        let_u32("k", bid_y()),
        let_u32("tok", bid_z()),
        early_return_if(
            var("k")
                .ge(var("num_streams"))
                .or(var("tok").ge(var("n_tokens"))),
        ),
        let_u32("d", bid_x() * u32_lit(threads) + tid_x()),
        let_u64("s64", var("num_streams").to_u64()),
        let_u64("dim64", var("dim").to_u64()),
        let_u64("tok_s", var("tok").to_u64() * var("s64")),
        let_f32("post_k", load_f32("post", var("tok_s") + var("k").to_u64())),
        let_u64("comb_base", var("tok_s") * var("s64") + var("k").to_u64()),
        let_u64("res_tok_base", var("tok_s") * var("dim64")),
        let_u64("branch_base", var("tok").to_u64() * var("dim64")),
        let_u64(
            "out_base",
            var("res_tok_base") + var("k").to_u64() * var("dim64"),
        ),
        lane_if(
            var("d").lt(var("dim")),
            vec![
                l_let_f32(
                    "acc",
                    var("post_k") * load_bf16("branch", var("branch_base") + var("d").to_u64()),
                ),
                l_for_u32(
                    "j",
                    u32_lit(0),
                    var("num_streams"),
                    u32_lit(1),
                    vec![
                        l_let_f32(
                            "c_jk",
                            load_f32("comb", var("comb_base") + var("j").to_u64() * var("s64")),
                        ),
                        l_let_f32(
                            "rv",
                            load_bf16(
                                "residual",
                                var("res_tok_base")
                                    + var("j").to_u64() * var("dim64")
                                    + var("d").to_u64(),
                            ),
                        ),
                        l_fma_assign("acc", var("c_jk"), var("rv")),
                    ],
                ),
                l_store_bf16("out", var("out_base") + var("d").to_u64(), var("acc")),
            ],
            vec![],
        ),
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
pub(crate) fn build_gated_stream_inject_bf16(
    name: &str,
    abi: KernelAbi,
    launch: LaunchGeometry,
) -> BlockKernel {
    let threads = launch.block_dim[0];

    let body = vec![
        let_u32("tok", bid_x()),
        let_u32("s", bid_y()),
        early_return_if(
            var("tok")
                .ge(var("n_tokens"))
                .or(var("s").ge(var("num_streams"))),
        ),
        let_u64("dim64", var("dim").to_u64()),
        let_u64(
            "hs_base",
            (var("tok").to_u64() * var("num_streams").to_u64() + var("s").to_u64()) * var("dim64"),
        ),
        let_u64("val_base", var("tok").to_u64() * var("dim64")),
        let_u64("w_base", var("s").to_u64() * var("dim64")),
        let_f32("sum_h2", f32_lit(0.0)),
        let_f32("sum_k2", f32_lit(0.0)),
        let_f32("sum_dot", f32_lit(0.0)),
        grid_stride_for(
            "d",
            tid_x(),
            var("dim"),
            u32_lit(threads),
            vec![
                l_let_f32("hv", load_bf16("h", var("hs_base") + var("d").to_u64())),
                l_let_f32("kv", load_bf16("key", var("hs_base") + var("d").to_u64())),
                l_let_f32(
                    "wv",
                    load_bf16("qk_weight", var("w_base") + var("d").to_u64()),
                ),
                l_fma_assign("sum_h2", var("hv"), var("hv")),
                l_fma_assign("sum_k2", var("kv"), var("kv")),
                l_fma_assign("sum_dot", var("hv") * var("wv"), var("kv")),
            ],
        ),
        block_reduce_sum("tot_h2", var("sum_h2"), "s_red", threads, true),
        block_reduce_sum("tot_k2", var("sum_k2"), "s_red", threads, true),
        block_reduce_sum("tot_dot", var("sum_dot"), "s_red", threads, true),
        let_f32("dim_f", var("dim").to_f32()),
        let_f32("inv_d", f32_lit(1.0) / var("dim_f")),
        let_f32(
            "rstd_h",
            fma(var("tot_h2"), var("inv_d"), var("eps")).rsqrt(),
        ),
        let_f32(
            "rstd_k",
            fma(var("tot_k2"), var("inv_d"), var("eps")).rsqrt(),
        ),
        let_f32(
            "dot",
            var("tot_dot") * (var("rstd_h") * var("rstd_k")) * var("dim_f").rsqrt(),
        ),
        let_f32("mag", var("dot").abs().max(var("clamp_min")).sqrt()),
        let_f32(
            "gate",
            select(var("dot").lt(f32_lit(0.0)), -var("mag"), var("mag")).sigmoid(),
        ),
        grid_stride_for(
            "d",
            tid_x(),
            var("dim"),
            u32_lit(threads),
            vec![
                l_let_f32("hv", load_bf16("h", var("hs_base") + var("d").to_u64())),
                l_let_f32(
                    "vv",
                    load_bf16("value", var("val_base") + var("d").to_u64()),
                ),
                l_store_bf16(
                    "out",
                    var("hs_base") + var("d").to_u64(),
                    fma(var("gate"), var("vv"), var("hv")),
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
// 5. laminar_rope_interleaved_partial_bf16
// ============================================================================

/// Builds `BlockKernel` for `laminar_rope_interleaved_partial_bf16`:
/// In-place interleaved adjacent-pair rotation `(x_{2i}, x_{2i+1})` on channels
/// `[rope_offset .. rope_offset + rope_dim]` of `x[n_tokens, n_heads, head_dim]`:
/// - `inverse == 0`: `(a*c - b*s, a*s + b*c)`
/// - `inverse != 0`: `(a*c + b*s, -a*s + b*c)`.
///
/// Launch: `grid = [n_heads, n_tokens, 1]`, `block = [64, 1, 1]`.
pub(crate) fn build_rope_interleaved_partial_bf16(
    name: &str,
    abi: KernelAbi,
    launch: LaunchGeometry,
) -> BlockKernel {
    let threads = launch.block_dim[0];

    let body = vec![
        let_u32("h", bid_x()),
        let_u32("t", bid_y()),
        early_return_if(var("h").ge(var("n_heads")).or(var("t").ge(var("n_tokens")))),
        let_u32("half_rope", var("rope_dim") >> u32_lit(1)),
        let_u32("pos", load_u32("pos_ids", var("t").to_u64())),
        let_u64("tbl_base", var("pos").to_u64() * var("half_rope").to_u64()),
        let_u64(
            "x_base",
            (var("t").to_u64() * var("n_heads").to_u64() + var("h").to_u64())
                * var("head_dim").to_u64()
                + var("rope_offset").to_u64(),
        ),
        grid_stride_for(
            "i",
            tid_x(),
            var("half_rope"),
            u32_lit(threads),
            vec![
                l_let_f32(
                    "c",
                    load_f32("cos_table", var("tbl_base") + var("i").to_u64()),
                ),
                l_let_f32(
                    "s_raw",
                    load_f32("sin_table", var("tbl_base") + var("i").to_u64()),
                ),
                l_let_f32(
                    "s",
                    select(
                        var("inverse").ne_val(u32_lit(0)),
                        -var("s_raw"),
                        var("s_raw"),
                    ),
                ),
                l_let_u64("off", var("x_base") + (var("i") << u32_lit(1)).to_u64()),
                l_let_f32("a", load_bf16("x", var("off"))),
                l_let_f32("b", load_bf16("x", var("off") + u64_lit(1))),
                l_store_bf16("x", var("off"), var("a") * var("c") - var("b") * var("s")),
                l_store_bf16(
                    "x",
                    var("off") + u64_lit(1),
                    fma(var("a"), var("s"), var("b") * var("c")),
                ),
            ],
        ),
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
    let disjoint = AccessScope::DisjointPerLane;

    let body = vec![
        let_u32("h", bid_x()),
        let_u32("t", bid_y()),
        early_return_if(var("h").ge(var("n_heads")).or(var("t").ge(var("n_tokens")))),
        let_u64(
            "q_base",
            (var("t").to_u64() * var("n_heads").to_u64() + var("h").to_u64())
                * var("head_dim").to_u64(),
        ),
        let_u64("idx_row_base", var("t").to_u64() * var("max_k").to_u64()),
        // Stage Q into s_q and zero s_acc (disjoint per lane, supports head_dim <= 1024).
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
                    disjoint,
                ),
                l_store_shared_f32("s_acc", var("d"), f32_lit(0.0), disjoint),
            ],
        ),
        sync_cta(),
        let_f32("max_score", f32_lit(-1e30)),
        let_f32("sum_exp", f32_lit(0.0)),
        let_u32("valid_cnt", u32_lit(0)),
        uniform_for_u32(
            "j",
            u32_lit(0),
            var("max_k"),
            u32_lit(1),
            vec![
                let_i32(
                    "raw_idx",
                    load_i32("topk_idxs", var("idx_row_base") + var("j").to_u64()),
                ),
                uniform_when(
                    var("raw_idx")
                        .ge(i32_lit(0))
                        .and(var("raw_idx").to_u32().lt(var("kv_len"))),
                    vec![
                        add_assign("valid_cnt", u32_lit(1)),
                        let_u64(
                            "kv_base",
                            var("raw_idx").to_u32().to_u64() * var("head_dim").to_u64(),
                        ),
                        let_f32("pdot", f32_lit(0.0)),
                        grid_stride_for(
                            "d",
                            tid_x(),
                            var("head_dim"),
                            u32_lit(threads),
                            vec![l_fma_assign(
                                "pdot",
                                load_shared_f32("s_q", var("d"), disjoint),
                                load_bf16("kv", var("kv_base") + var("d").to_u64()),
                            )],
                        ),
                        block_reduce_sum("dot", var("pdot"), "s_red", threads, true),
                        let_f32("score", var("dot") * var("softmax_scale")),
                        let_f32("new_max", var("max_score").max(var("score"))),
                        let_bool(
                            "need_rescale",
                            var("new_max")
                                .gt(var("max_score"))
                                .and(var("sum_exp").gt(f32_lit(0.0))),
                        ),
                        let_f32(
                            "alpha",
                            select(
                                var("need_rescale"),
                                ((var("max_score") - var("new_max"))
                                    * f32_lit(std::f32::consts::LOG2_E))
                                .fast_exp2(),
                                f32_lit(1.0),
                            ),
                        ),
                        let_f32(
                            "prob",
                            select(
                                var("new_max").gt(var("max_score")),
                                f32_lit(1.0),
                                ((var("score") - var("new_max"))
                                    * f32_lit(std::f32::consts::LOG2_E))
                                .fast_exp2(),
                            ),
                        ),
                        assign(
                            "sum_exp",
                            select(
                                var("need_rescale"),
                                fma(var("sum_exp"), var("alpha"), var("prob")),
                                var("sum_exp") + var("prob"),
                            ),
                        ),
                        assign("max_score", var("new_max")),
                        BlockStmt::UniformIf {
                            cond: var("need_rescale"),
                            then_body: vec![grid_stride_for(
                                "d",
                                tid_x(),
                                var("head_dim"),
                                u32_lit(threads),
                                vec![l_store_shared_f32(
                                    "s_acc",
                                    var("d"),
                                    load_shared_f32("s_acc", var("d"), disjoint) * var("alpha"),
                                    disjoint,
                                )],
                            )],
                            else_body: Vec::new(),
                        },
                        grid_stride_for(
                            "d",
                            tid_x(),
                            var("head_dim"),
                            u32_lit(threads),
                            vec![
                                l_let_f32(
                                    "vv",
                                    load_bf16("kv", var("kv_base") + var("d").to_u64()),
                                ),
                                l_store_shared_f32(
                                    "s_acc",
                                    var("d"),
                                    fma(
                                        var("prob"),
                                        var("vv"),
                                        load_shared_f32("s_acc", var("d"), disjoint),
                                    ),
                                    disjoint,
                                ),
                            ],
                        ),
                    ],
                ),
            ],
        ),
        let_f32("sink_val", load_f32("attn_sink", var("h").to_u64())),
        let_f32("m_final", var("max_score").max(var("sink_val"))),
        let_f32("scale_prev", (var("max_score") - var("m_final")).exp()),
        let_f32("sink_exp", (var("sink_val") - var("m_final")).exp()),
        let_f32(
            "denom",
            fma(var("sum_exp"), var("scale_prev"), var("sink_exp")),
        ),
        let_f32(
            "inv_denom",
            select(
                var("valid_cnt").gt(u32_lit(0)),
                var("scale_prev") / var("denom"),
                f32_lit(0.0),
            ),
        ),
        grid_stride_for(
            "d",
            tid_x(),
            var("head_dim"),
            u32_lit(threads),
            vec![l_store_bf16(
                "out",
                var("q_base") + var("d").to_u64(),
                load_shared_f32("s_acc", var("d"), disjoint) * var("inv_denom"),
            )],
        ),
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
pub(crate) fn build_indexer_score_bf16(
    name: &str,
    abi: KernelAbi,
    launch: LaunchGeometry,
) -> BlockKernel {
    let threads = launch.block_dim[0];

    let body = vec![
        let_u32("s", bid_x()),
        let_u32("t", bid_y()),
        early_return_if(var("s").ge(var("kv_len")).or(var("t").ge(var("n_tokens")))),
        let_u64("k_base", var("s").to_u64() * var("head_dim").to_u64()),
        let_u64("w_row_base", var("t").to_u64() * var("n_heads").to_u64()),
        let_u64("q_tok_base", var("w_row_base") * var("head_dim").to_u64()),
        let_f32("total", f32_lit(0.0)),
        uniform_for_u32(
            "h",
            u32_lit(0),
            var("n_heads"),
            u32_lit(1),
            vec![
                let_u64(
                    "q_base",
                    var("q_tok_base") + var("h").to_u64() * var("head_dim").to_u64(),
                ),
                let_f32("pdot", f32_lit(0.0)),
                grid_stride_for(
                    "d",
                    tid_x(),
                    var("head_dim"),
                    u32_lit(threads),
                    vec![l_fma_assign(
                        "pdot",
                        load_bf16("q", var("q_base") + var("d").to_u64()),
                        load_bf16("k", var("k_base") + var("d").to_u64()),
                    )],
                ),
                block_reduce_sum("dot", var("pdot"), "s_red", threads, true),
                let_f32(
                    "w_th",
                    load_f32("weights", var("w_row_base") + var("h").to_u64()),
                ),
                fma_assign("total", var("dot").max(f32_lit(0.0)), var("w_th")),
            ],
        ),
        lane_if(
            tid_x().eq_val(u32_lit(0)),
            vec![l_store_f32(
                "scores_out",
                var("t").to_u64() * var("kv_len").to_u64() + var("s").to_u64(),
                var("total"),
            )],
            vec![],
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
// 8. laminar_gemm_fp8_b32_ue8m0_bf16
// ============================================================================

/// Builds `BlockKernel` for `laminar_gemm_fp8_b32_ue8m0_bf16`:
/// W8A16 block-32x32 FP8 E4M3 + UE8M0 linear projection with `T_TILE = 8` multi-token weight
/// reuse and vectorized 4-byte FP8 (`uchar4`) + 8-byte BF16 (`uint2`/`bfloat4`) loads when
/// `k % 32 == 0`:
/// `y[m, n] = bf16(sum_{k=0..K-1} bf16(x[m, k]) * fp8_e4m3(w[n, k]) * 2^(scale[(n/32)*s_stride + k/32] - 127))`.
///
/// Launch: `grid = [ceil(n / 4), ceil(m / 8), 1]`, `block = [128, 1, 1]` (4 warps, 4 output rows
/// per CTA, up to 8 tokens per CTA).
///
/// - `n_tok == 1`: single-token low-register fast path (1 row per warp, zero SMEM/barrier).
/// - `n_tok in 2..=8`: zero-branch-in-K-loop 4-way K-split across the 4 warps with 4-row `x` &
///   `scale` reuse per warp (all 4 CTA rows `bid_x*4 + 0..3` share the same 32-row scale block)
///   specialized into clean paths (`2..=4`, `5`, `6`, `7..=8`) with precomputed clamped token
///   base offsets and a tiny 512-byte SMEM warp-partial reduction (`s_part[128]`).
#[expect(
    clippy::too_many_lines,
    reason = "Encodes T_TILE=8 multi-token weight-reuse and 4-row K-split vectorized FP8 E4M3 + UE8M0 GEMV/GEMM in BlockIr."
)]
pub(crate) fn build_gemm_fp8_b32_ue8m0_bf16(
    name: &str,
    abi: KernelAbi,
    launch: LaunchGeometry,
) -> BlockKernel {
    let disjoint = AccessScope::DisjointPerLane;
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
    let tok_y_idx = |t: u32| -> BlockExpr {
        match t {
            0 => var("y_off"),
            1 => var("y_off") + var("n_u64"),
            _ => var("y_off") + var("n_u64") * u64_lit(u64::from(t)),
        }
    };
    let make_w_init = || -> Vec<LaneStmt> {
        vec![
            l_let_u64("w_base", var("out_n").to_u64() * var("k_u64")),
            l_let_u64(
                "s_row_base",
                (var("out_n") >> u32_lit(5)).to_u64() * var("s_stride").to_u64(),
            ),
        ]
    };
    let lane0_ok = || var("n_ok").and(lane_id().eq_val(u32_lit(0)));

    // Helper building a 100% branch-free aligned-K (`k % 128 == 0`) 4-row x 4-way K-split path.
    // All 4 warps cooperate on the 4 CTA rows `r_base + 0..3` (sharing 1 scale load + 1 x load
    // per token across all 4 rows = 4x fewer x/scale loads and 4x fewer bf16->f32 conversions).
    let build_ksplit4_aligned_branch = |max_toks: u32, min_toks: u32| -> Vec<BlockStmt> {
        let mut stmts: Vec<BlockStmt> = Vec::new();
        // Precompute clamped token base offsets ONCE before the K-loop (CTA-uniform!).
        for t in 1u32..max_toks {
            let row_off = if t == 1 {
                var("x_base0") + var("k_u64")
            } else {
                var("x_base0") + var("k_u64") * u64_lit(u64::from(t))
            };
            let expr = if t < min_toks {
                row_off
            } else {
                select(var("n_tok").ge(u32_lit(t + 1)), row_off, var("x_base0"))
            };
            stmts.push(let_u64(format!("x_base{t}"), expr));
        }
        for r in 0u32..4 {
            for t in 0u32..max_toks {
                stmts.push(let_f32(format!("a{r}_{t}"), f32_lit(0.0)));
            }
        }

        // Vectorized fast K-loop body (k % 128 == 0): issue all 4 weight loads first so DRAM
        // fetches overlap, decode weights * sc once, then stream x one token at a time across all 4 rows.
        let mut vec_body = vec![
            l_let_f32(
                "sc",
                load_ue8m0(
                    "scale",
                    var("s_row_base_cta") + (var("bk4") + var("blk_off")).to_u64(),
                ),
            ),
            l_let_u64(
                "col64",
                ((var("bk4") << u32_lit(5)) + var("elem_off")).to_u64(),
            ),
        ];
        for r in 0u32..4 {
            vec_body.push(l_let_vec(
                format!("w4_{r}"),
                ScalarType::U8,
                4,
                vec_load_u8x4("w_fp8x4", var(format!("wb{r}")) + var("col64")),
            ));
        }
        for r in 0u32..4 {
            for i in 0u8..4 {
                vec_body.push(l_let_f32(
                    format!("w{r}_{i}"),
                    var(format!("w4_{r}"))
                        .vec_extract(ScalarType::U8, i)
                        .e4m3_to_f32()
                        * var("sc"),
                ));
            }
        }
        for t in 0u32..max_toks {
            let bx = format!("bx_{t}");
            vec_body.push(l_let_vec(
                bx.as_str(),
                ScalarType::Bf16,
                4,
                vec_load_bf16x4("x_bf16x4", var(format!("x_base{t}")) + var("col64")),
            ));
            for i in 0u8..4 {
                vec_body.push(l_let_f32(
                    format!("x{t}_{i}"),
                    var(bx.as_str())
                        .vec_extract(ScalarType::Bf16, i)
                        .bf16_to_f32(),
                ));
            }
            for r in 0u32..4 {
                let acc = format!("a{r}_{t}");
                for i in 0u8..4 {
                    vec_body.push(l_fma_assign(
                        &acc,
                        var(format!("x{t}_{i}")),
                        var(format!("w{r}_{i}")),
                    ));
                }
            }
        }

        stmts.push(grid_stride_for(
            "bk4",
            warp_id() << u32_lit(2),
            var("n_blk_k"),
            u32_lit(16),
            vec_body,
        ));

        // Reduce & store one row at a time (only 4 `lane == 0` checks and max_toks live sums).
        stmts.push(let_u32("w_slot", warp_id() << u32_lit(5)));
        for r in 0u32..4 {
            let mut row_writes = Vec::with_capacity(max_toks as usize);
            for t in 0u32..max_toks {
                let s_name = format!("s{r}_{t}");
                stmts.push(let_f32(
                    s_name.as_str(),
                    warp_reduce_sum(var(format!("a{r}_{t}"))),
                ));
                row_writes.push(l_store_shared_f32(
                    "s_part",
                    var("w_slot") + u32_lit(r * 8 + t),
                    var(s_name.as_str()),
                    disjoint,
                ));
            }
            stmts.push(lane_if(lane_id().eq_val(u32_lit(0)), row_writes, vec![]));
        }
        stmts.push(sync_cta());

        // Each warp `sg` owns output row `r_base + sg`: sum the 4 warp partials and store `y`.
        let mut y_stores = vec![l_let_u32("r_slot", warp_id() << u32_lit(3))];
        for t in 0u32..max_toks {
            let p0 = load_shared_f32("s_part", var("r_slot") + u32_lit(t), disjoint);
            let p1 = load_shared_f32("s_part", var("r_slot") + u32_lit(32 + t), disjoint);
            let p2 = load_shared_f32("s_part", var("r_slot") + u32_lit(64 + t), disjoint);
            let p3 = load_shared_f32("s_part", var("r_slot") + u32_lit(96 + t), disjoint);
            let total = (p0 + p1) + (p2 + p3);
            let store = l_store_bf16("y", tok_y_idx(t), total);
            if t < min_toks {
                y_stores.push(store);
            } else {
                y_stores.push(l_when(var("n_tok").ge(u32_lit(t + 1)), vec![store]));
            }
        }
        stmts.push(lane_if(lane0_ok(), y_stores, vec![]));
        stmts
    };

    // Compact generic fallback for `k % 128 != 0` (handles arbitrary K with 1 accumulator and
    // early-returns before the fast `k % 128 == 0` paths so backend register allocators never
    // keep slow-path live ranges across the fast paths).
    let k_unaligned = (var("k") & u32_lit(127)).ne_val(u32_lit(0));
    let unaligned_k_branch = vec![
        uniform_for_u32(
            "ti",
            u32_lit(0),
            var("n_tok"),
            u32_lit(1),
            vec![
                let_f32("au", f32_lit(0.0)),
                let_u64("xu", var("x_base0") + var("ti").to_u64() * var("k_u64")),
                lane_if(
                    var("n_ok"),
                    {
                        let mut s = make_w_init();
                        s.push(l_for_u32(
                            "bk",
                            u32_lit(0),
                            var("n_blk_k"),
                            u32_lit(1),
                            vec![
                                l_let_u32("col", (var("bk") << u32_lit(5)) + lane_id()),
                                l_when(
                                    var("col").lt(var("k")),
                                    vec![
                                        l_let_f32(
                                            "sc",
                                            load_ue8m0(
                                                "scale",
                                                var("s_row_base") + var("bk").to_u64(),
                                            ),
                                        ),
                                        l_fma_assign(
                                            "au",
                                            load_bf16("x", var("xu") + var("col").to_u64())
                                                * load_e4m3(
                                                    "w",
                                                    var("w_base") + var("col").to_u64(),
                                                ),
                                            var("sc"),
                                        ),
                                    ],
                                ),
                            ],
                        ));
                        s
                    },
                    vec![],
                ),
                let_f32("su", warp_reduce_sum(var("au"))),
                lane_if(
                    lane0_ok(),
                    vec![l_store_bf16(
                        "y",
                        var("y_off") + var("ti").to_u64() * var("n_u64"),
                        var("su"),
                    )],
                    vec![],
                ),
            ],
        ),
        early_return_if(k_unaligned.clone()),
    ];

    // Fast path 1: n_tok == 1, k % 128 == 0 (M=1 single-token decode or single-token tail).
    let m1_fast_k = {
        let mut bk4_body = vec![
            l_let_f32(
                "sc",
                load_ue8m0(
                    "scale",
                    var("s_row_base") + (var("bk4") + var("blk_off")).to_u64(),
                ),
            ),
            l_let_u64(
                "col64",
                ((var("bk4") << u32_lit(5)) + var("elem_off")).to_u64(),
            ),
            l_let_vec(
                "w4",
                ScalarType::U8,
                4,
                vec_load_u8x4("w_fp8x4_m1", var("w_base") + var("col64")),
            ),
            l_let_vec(
                "x4",
                ScalarType::Bf16,
                4,
                vec_load_bf16x4("x_bf16x4_m1", var("x_base0") + var("col64")),
            ),
            l_let_f32(
                "sub",
                fma(
                    var("x4").vec_extract(ScalarType::Bf16, 0).bf16_to_f32(),
                    var("w4").vec_extract(ScalarType::U8, 0).e4m3_to_f32(),
                    f32_lit(0.0),
                ),
            ),
        ];
        for i in 1u8..4 {
            bk4_body.push(l_fma_assign(
                "sub",
                var("x4").vec_extract(ScalarType::Bf16, i).bf16_to_f32(),
                var("w4").vec_extract(ScalarType::U8, i).e4m3_to_f32(),
            ));
        }
        bk4_body.push(l_fma_assign("acc0", var("sub"), var("sc")));

        let mut s = make_w_init();
        s.push(l_for_u32_unroll(
            "bk4",
            u32_lit(0),
            var("n_blk_k"),
            u32_lit(4),
            2,
            bk4_body,
        ));
        s
    };

    let single_tok_aligned_branch = vec![
        let_f32("acc0", f32_lit(0.0)),
        lane_if(var("n_ok"), m1_fast_k, vec![]),
        let_f32("sum0", warp_reduce_sum(var("acc0"))),
        lane_if(
            lane0_ok(),
            vec![l_store_bf16("y", var("y_off"), var("sum0"))],
            vec![],
        ),
    ];

    let tok4_branch = build_ksplit4_aligned_branch(4, 2);
    let tok5_branch = build_ksplit4_aligned_branch(5, 5);
    let tok6_branch = build_ksplit4_aligned_branch(6, 6);
    let tok8_branch = build_ksplit4_aligned_branch(8, 7);

    let body = vec![
        let_u32("t_base", bid_y() * u32_lit(8)),
        let_u32("r_base", bid_x() * u32_lit(4)),
        early_return_if(var("t_base").ge(var("m"))),
        let_u32("n_tok", (var("m") - var("t_base")).min(u32_lit(8))),
        let_u32("out_n", var("r_base") + warp_id()),
        let_bool("n_ok", var("out_n").lt(var("n"))),
        let_u64("k_u64", var("k").to_u64()),
        let_u64("n_u64", var("n").to_u64()),
        let_u64("x_base0", var("t_base").to_u64() * var("k_u64")),
        let_u64(
            "y_off",
            var("t_base").to_u64() * var("n_u64") + var("out_n").to_u64(),
        ),
        let_u32("n_blk_k", (var("k") + u32_lit(31)) >> u32_lit(5)),
        let_u32("blk_off", lane_id() >> u32_lit(3)),
        let_u32("elem_off", lane_id() << u32_lit(2)),
        uniform_when(k_unaligned, unaligned_k_branch),
        uniform_when(
            (var("k") & u32_lit(127)).eq_val(u32_lit(0)),
            vec![uniform_if(
                var("n_tok").eq_val(u32_lit(1)),
                single_tok_aligned_branch,
                vec![
                    let_u32(
                        "n_m1",
                        select(var("n").gt(u32_lit(0)), var("n") - u32_lit(1), u32_lit(0)),
                    ),
                    let_u32("r0", var("r_base").min(var("n_m1"))),
                    let_u64("wb0", var("r0").to_u64() * var("k_u64")),
                    let_u64(
                        "wb1",
                        (var("r_base") + u32_lit(1)).min(var("n_m1")).to_u64() * var("k_u64"),
                    ),
                    let_u64(
                        "wb2",
                        (var("r_base") + u32_lit(2)).min(var("n_m1")).to_u64() * var("k_u64"),
                    ),
                    let_u64(
                        "wb3",
                        (var("r_base") + u32_lit(3)).min(var("n_m1")).to_u64() * var("k_u64"),
                    ),
                    let_u64(
                        "s_row_base_cta",
                        (var("r0") >> u32_lit(5)).to_u64() * var("s_stride").to_u64(),
                    ),
                    uniform_if(
                        var("n_tok").le(u32_lit(4)),
                        tok4_branch,
                        vec![uniform_if(
                            var("n_tok").eq_val(u32_lit(5)),
                            tok5_branch,
                            vec![uniform_if(
                                var("n_tok").eq_val(u32_lit(6)),
                                tok6_branch,
                                tok8_branch,
                            )],
                        )],
                    ),
                ],
            )],
        ),
    ];

    mk_kernel(
        name,
        abi,
        launch,
        vec![SharedAlloc::new("s_part", ScalarType::F32, 128, 0)],
        body,
    )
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
    let disjoint = AccessScope::DisjointPerLane;

    let body = vec![
        let_u32("h", bid_x()),
        let_u32("t", bid_y()),
        early_return_if(var("h").ge(var("n_heads")).or(var("t").ge(var("n_tokens")))),
        let_u64(
            "q_base",
            (var("t").to_u64() * var("n_heads").to_u64() + var("h").to_u64())
                * var("head_dim").to_u64(),
        ),
        let_u64("idx_row_base", var("t").to_u64() * var("max_k").to_u64()),
        let_u64("half_d", (var("head_dim") >> u32_lit(1)).to_u64()),
        let_u64("n_blk16", (var("head_dim") >> u32_lit(4)).to_u64()),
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
                    disjoint,
                ),
                l_store_shared_f32("s_acc", var("d"), f32_lit(0.0), disjoint),
            ],
        ),
        sync_cta(),
        let_f32("max_score", f32_lit(-1e30)),
        let_f32("sum_exp", f32_lit(0.0)),
        let_u32("valid_cnt", u32_lit(0)),
        uniform_for_u32(
            "j",
            u32_lit(0),
            var("max_k"),
            u32_lit(1),
            vec![
                let_i32(
                    "raw_idx",
                    load_i32("topk_idxs", var("idx_row_base") + var("j").to_u64()),
                ),
                uniform_when(
                    var("raw_idx")
                        .ge(i32_lit(0))
                        .and(var("raw_idx").to_u32().lt(var("kv_len"))),
                    vec![
                        add_assign("valid_cnt", u32_lit(1)),
                        let_u64("kv_row", var("raw_idx").to_u32().to_u64()),
                        let_u64("kv_q_base", var("kv_row") * var("half_d")),
                        let_u64("kv_s_base", var("kv_row") * var("n_blk16")),
                        let_f32("pdot", f32_lit(0.0)),
                        grid_stride_for(
                            "d",
                            tid_x(),
                            var("head_dim"),
                            u32_lit(threads),
                            vec![
                                l_let_u32(
                                    "qb",
                                    load_u8(
                                        "kv_q",
                                        var("kv_q_base") + (var("d") >> u32_lit(1)).to_u64(),
                                    )
                                    .to_u32(),
                                ),
                                l_let_u8(
                                    "nib",
                                    select(
                                        (var("d") & u32_lit(1)).eq_val(u32_lit(0)),
                                        var("qb") & u32_lit(0xF),
                                        var("qb") >> u32_lit(4),
                                    )
                                    .to_u8(),
                                ),
                                l_let_f32(
                                    "sc",
                                    load_e4m3(
                                        "kv_s",
                                        var("kv_s_base") + (var("d") >> u32_lit(4)).to_u64(),
                                    ),
                                ),
                                l_let_f32("kv_v", var("nib").e2m1_to_f32() * var("sc")),
                                l_store_shared_f32("s_kv", var("d"), var("kv_v"), disjoint),
                                l_fma_assign(
                                    "pdot",
                                    load_shared_f32("s_q", var("d"), disjoint),
                                    var("kv_v"),
                                ),
                            ],
                        ),
                        block_reduce_sum("dot", var("pdot"), "s_red", threads, true),
                        let_f32("score", var("dot") * var("softmax_scale")),
                        let_f32("new_max", var("max_score").max(var("score"))),
                        let_bool(
                            "need_rescale",
                            var("new_max")
                                .gt(var("max_score"))
                                .and(var("sum_exp").gt(f32_lit(0.0))),
                        ),
                        let_f32(
                            "alpha",
                            select(
                                var("need_rescale"),
                                ((var("max_score") - var("new_max"))
                                    * f32_lit(std::f32::consts::LOG2_E))
                                .fast_exp2(),
                                f32_lit(1.0),
                            ),
                        ),
                        let_f32(
                            "prob",
                            select(
                                var("new_max").gt(var("max_score")),
                                f32_lit(1.0),
                                ((var("score") - var("new_max"))
                                    * f32_lit(std::f32::consts::LOG2_E))
                                .fast_exp2(),
                            ),
                        ),
                        assign(
                            "sum_exp",
                            select(
                                var("need_rescale"),
                                fma(var("sum_exp"), var("alpha"), var("prob")),
                                var("sum_exp") + var("prob"),
                            ),
                        ),
                        assign("max_score", var("new_max")),
                        BlockStmt::UniformIf {
                            cond: var("need_rescale"),
                            then_body: vec![grid_stride_for(
                                "d",
                                tid_x(),
                                var("head_dim"),
                                u32_lit(threads),
                                vec![l_store_shared_f32(
                                    "s_acc",
                                    var("d"),
                                    load_shared_f32("s_acc", var("d"), disjoint) * var("alpha"),
                                    disjoint,
                                )],
                            )],
                            else_body: Vec::new(),
                        },
                        grid_stride_for(
                            "d",
                            tid_x(),
                            var("head_dim"),
                            u32_lit(threads),
                            vec![l_store_shared_f32(
                                "s_acc",
                                var("d"),
                                fma(
                                    var("prob"),
                                    load_shared_f32("s_kv", var("d"), disjoint),
                                    load_shared_f32("s_acc", var("d"), disjoint),
                                ),
                                disjoint,
                            )],
                        ),
                    ],
                ),
            ],
        ),
        let_f32("sink_val", load_f32("attn_sink", var("h").to_u64())),
        let_f32("m_final", var("max_score").max(var("sink_val"))),
        let_f32("scale_prev", (var("max_score") - var("m_final")).exp()),
        let_f32("sink_exp", (var("sink_val") - var("m_final")).exp()),
        let_f32(
            "denom",
            fma(var("sum_exp"), var("scale_prev"), var("sink_exp")),
        ),
        let_f32(
            "inv_denom",
            select(
                var("valid_cnt").gt(u32_lit(0)),
                var("scale_prev") / var("denom"),
                f32_lit(0.0),
            ),
        ),
        grid_stride_for(
            "d",
            tid_x(),
            var("head_dim"),
            u32_lit(threads),
            vec![l_store_bf16(
                "out",
                var("q_base") + var("d").to_u64(),
                load_shared_f32("s_acc", var("d"), disjoint) * var("inv_denom"),
            )],
        ),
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
pub(crate) fn build_quant_pack_nvfp4_b16_bf16(
    name: &str,
    abi: KernelAbi,
    launch: LaunchGeometry,
) -> BlockKernel {
    let threads = launch.block_dim[0];

    let body = vec![
        let_u32("row", bid_x()),
        early_return_if(var("row").ge(var("n_rows"))),
        let_u32("n_blk", var("dim") >> u32_lit(4)),
        let_u64("src_base", var("row").to_u64() * var("dim").to_u64()),
        let_u64(
            "q_base",
            var("row").to_u64() * (var("dim") >> u32_lit(1)).to_u64(),
        ),
        let_u64("s_base", var("row").to_u64() * var("n_blk").to_u64()),
        grid_stride_for(
            "b",
            tid_x(),
            var("n_blk"),
            u32_lit(threads),
            vec![
                l_local_array("blk", ScalarType::F32, 16),
                l_let_f32("bmax", f32_lit(0.011_718_75)), // 6.0 * 2^-9
                l_let_u64(
                    "blk_src",
                    var("src_base") + (var("b") << u32_lit(4)).to_u64(),
                ),
                l_for_u32_unroll(
                    "j",
                    u32_lit(0),
                    u32_lit(16),
                    u32_lit(1),
                    0,
                    vec![
                        l_let_f32("v", load_bf16("src", var("blk_src") + var("j").to_u64())),
                        l_store_local("blk", ScalarType::F32, var("j"), var("v")),
                        l_assign("bmax", var("bmax").max(var("v").abs())),
                    ],
                ),
                l_let_u8(
                    "sc_u8",
                    (var("bmax") / f32_lit(6.0))
                        .min(f32_lit(448.0))
                        .f32_to_e4m3(),
                ),
                l_store_u8("dst_s", var("s_base") + var("b").to_u64(), var("sc_u8")),
                l_let_f32("sc", var("sc_u8").e4m3_to_f32()),
                l_let_f32(
                    "inv_sc",
                    select(
                        var("sc").gt(f32_lit(0.0)),
                        f32_lit(1.0) / var("sc"),
                        f32_lit(0.0),
                    ),
                ),
                l_let_u64("blk_q", var("q_base") + (var("b") << u32_lit(3)).to_u64()),
                l_for_u32_unroll(
                    "j",
                    u32_lit(0),
                    u32_lit(8),
                    u32_lit(1),
                    0,
                    vec![
                        l_let_f32("x0", load_local_f32("blk", var("j") << u32_lit(1))),
                        l_let_f32(
                            "x1",
                            load_local_f32("blk", (var("j") << u32_lit(1)) + u32_lit(1)),
                        ),
                        l_let_u8("q0", (var("x0") * var("inv_sc")).f32_to_e2m1()),
                        l_let_u8("q1", (var("x1") * var("inv_sc")).f32_to_e2m1()),
                        l_store_u8(
                            "dst_q",
                            var("blk_q") + var("j").to_u64(),
                            (var("q0").to_u32() | (var("q1").to_u32() << u32_lit(4))).to_u8(),
                        ),
                    ],
                ),
            ],
        ),
    ];

    mk_kernel(name, abi, launch, Vec::new(), body)
}
