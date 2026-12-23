//! Phase 4 (Horizon 1) Universal `BlockIr` Lowering for `DflashOp::SampleTopkpVerify`
//! (`laminar_sample_topkp_dflash_f32`).
//!
//! Promotes the last remaining `DflashDesc` op into 4-pass-verified universal `BlockIr`,
//! achieving 100% `DflashDesc` coverage across all 8 backends (`CUDA`, `ROCm`, `Metal`,
//! `Vulkan`, `Level Zero`, `WGSL`, `CPU`, `Keel`) and `eval_block_ir` (`F32`/`F64` oracle)
//! with zero `goto`s and zero register spills.

use crate::dsl::{
    abi::KernelAbi,
    block_dsl::{
        assign, bid_x, bool_lit, early_return_if, f32_lit, l_add_assign, l_assign,
        l_atomic_add_shared_f32, l_atomic_add_shared_u32, l_for_u32, l_if, l_let_bool, l_let_f32,
        l_let_u32, l_store_shared_f32, l_store_shared_u32, l_store_u32, l_when, lane_for,
        lane_pred, let_bool, let_f32, let_u32, let_u64, load_f32, load_shared_f32, load_shared_u32,
        load_u32, mk_kernel, select, store_shared_f32, store_shared_u32, sync_cta, tid_x, u32_lit,
        u64_lit, uniform_for_shr, uniform_for_u32, uniform_if, uniform_when, var,
    },
    block_ir::{BlockExpr, BlockKernel, BlockStmt, ForStep, LaneStmt, LaunchGeometry, ScalarType},
    lower_to_block_ir_phase4::{is_not_nan_f32, pack_shared_allocs},
    memory_model::AccessScope,
};

/// Loads `logits[lr_base + idx]`, scales by `inv_t`, and maps NaN to `-1e38f`.
fn load_scaled_logit(idx: BlockExpr) -> BlockExpr {
    let raw = load_f32("logits", var("lr_base") + idx.to_u64());
    select(
        is_not_nan_f32(raw.clone()),
        raw * var("inv_t"),
        f32_lit(-1e38),
    )
}

/// Evaluates `prob_of_v(v)` in the full-vocab chunked fallback branch.
fn prob_of_v_expr(v: BlockExpr) -> BlockExpr {
    let active = v.clone().ge(var("min_p_thresh")).and(
        (!var("use_topp"))
            .or((v.clone().f32_to_ordered_u32() >> u32_lit(21)).ge(var("topp_min_bin"))),
    );
    select(
        active,
        (v - var("g_max_v")).exp() * var("inv_sum"),
        f32_lit(0.0),
    )
}

/// Helper: descending histogram scan on `tid == 0` for top-k radix selection.
fn build_sample_hist_scan_lane(n_bins: u32, init_cum: BlockExpr, bin_var: &str) -> Vec<LaneStmt> {
    vec![
        l_let_u32("cum", init_cum),
        l_let_u32(bin_var, u32_lit(0)),
        l_let_bool("found", bool_lit(false)),
        l_for_u32(
            "bi",
            u32_lit(0),
            u32_lit(n_bins),
            u32_lit(1),
            vec![l_when(
                !var("found"),
                vec![
                    l_let_u32("b", u32_lit(n_bins - 1) - var("bi")),
                    l_let_u32(
                        "c",
                        load_shared_u32("s_hist", var("b"), AccessScope::SingleThread),
                    ),
                    l_if(
                        (var("cum") + var("c")).ge(var("top_k")),
                        vec![
                            l_assign(bin_var, var("b")),
                            l_assign("found", bool_lit(true)),
                        ],
                        vec![l_add_assign("cum", var("c"))],
                    ),
                ],
            )],
        ),
    ]
}

/// Clears `s_cand_v[0..512]` and `s_cand_id[0..512]` across 256 threads + CTA sync.
fn clear_cand_buffers() -> Vec<BlockStmt> {
    vec![
        lane_for(
            "i",
            ScalarType::U32,
            tid_x(),
            u32_lit(512),
            ForStep::Add(u32_lit(256)),
            vec![
                l_store_shared_f32(
                    "s_cand_v",
                    var("i"),
                    f32_lit(-1e38),
                    AccessScope::DisjointPerLane,
                ),
                l_store_shared_u32(
                    "s_cand_id",
                    var("i"),
                    u32_lit(0xFFFF_FFFF),
                    AccessScope::DisjointPerLane,
                ),
            ],
        ),
        sync_cta(),
    ]
}

/// Builds the `use_topk` branch (fast <=512 candidate collect + 3-pass radix fallback).
#[expect(
    clippy::too_many_lines,
    reason = "Encodes fast <=512 top-k path and 3-pass exact radix fallback."
)]
fn build_topk_branch() -> Vec<BlockStmt> {
    let mut b1_scan = build_sample_hist_scan_lane(2048, u32_lit(0), "b1_sel");
    b1_scan.extend([
        l_let_u32(
            "c_b1",
            load_shared_u32("s_hist", var("b1_sel"), AccessScope::SingleThread),
        ),
        l_store_shared_u32(
            "s_meta",
            u32_lit(0),
            var("b1_sel"),
            AccessScope::SingleThread,
        ),
        l_store_shared_u32("s_meta", u32_lit(1), var("cum"), AccessScope::SingleThread),
        l_store_shared_u32(
            "s_meta",
            u32_lit(2),
            var("cum") + var("c_b1"),
            AccessScope::SingleThread,
        ),
        l_store_shared_u32("s_pos", u32_lit(0), u32_lit(0), AccessScope::SingleThread),
        l_store_shared_u32("s_pos", u32_lit(1), u32_lit(0), AccessScope::SingleThread),
    ]);

    let mut b2_scan = build_sample_hist_scan_lane(
        2048,
        load_shared_u32("s_meta", u32_lit(1), AccessScope::SingleThread),
        "b2_sel",
    );
    b2_scan.extend([
        l_store_shared_u32(
            "s_meta",
            u32_lit(5),
            (var("b1") << u32_lit(11)) | var("b2_sel"),
            AccessScope::SingleThread,
        ),
        l_store_shared_u32("s_meta", u32_lit(6), var("cum"), AccessScope::SingleThread),
    ]);

    let mut b3_scan = build_sample_hist_scan_lane(
        1024,
        load_shared_u32("s_meta", u32_lit(6), AccessScope::SingleThread),
        "b3_sel",
    );
    b3_scan.extend([
        l_store_shared_u32(
            "s_meta",
            u32_lit(8),
            (var("p2") << u32_lit(10)) | var("b3_sel"),
            AccessScope::SingleThread,
        ),
        l_store_shared_u32("s_meta", u32_lit(9), var("cum"), AccessScope::SingleThread),
        l_store_shared_u32("s_pos", u32_lit(0), u32_lit(0), AccessScope::SingleThread),
        l_store_shared_u32("s_pos", u32_lit(1), u32_lit(0), AccessScope::SingleThread),
    ]);

    let mut fast_body = clear_cand_buffers();
    fast_body.extend([
        lane_for(
            "i",
            ScalarType::U32,
            tid_x(),
            var("vocab"),
            ForStep::Add(u32_lit(256)),
            vec![
                l_let_f32("v", load_scaled_logit(var("i"))),
                l_when(
                    (var("v").f32_to_ordered_u32() >> u32_lit(21)).ge(var("b1")),
                    vec![
                        l_let_u32("pos", u32_lit(0)),
                        l_atomic_add_shared_u32(Some("pos"), "s_pos", u32_lit(0), u32_lit(1)),
                        l_when(
                            var("pos").lt(u32_lit(512)),
                            vec![
                                l_store_shared_f32(
                                    "s_cand_v",
                                    var("pos"),
                                    var("v"),
                                    AccessScope::DisjointPerLane,
                                ),
                                l_store_shared_u32(
                                    "s_cand_id",
                                    var("pos"),
                                    var("i"),
                                    AccessScope::DisjointPerLane,
                                ),
                            ],
                        ),
                    ],
                ),
            ],
        ),
        sync_cta(),
        let_u32(
            "n_collected",
            load_shared_u32("s_pos", u32_lit(0), AccessScope::CrossWarp),
        ),
        assign(
            "smem_n_cand",
            select(
                var("n_collected").lt(u32_lit(512)),
                var("n_collected"),
                u32_lit(512),
            ),
        ),
        assign("smem_k_cap", var("top_k")),
        assign("do_smem_finish", bool_lit(true)),
    ]);

    let mut slow_body = vec![
        lane_for(
            "i",
            ScalarType::U32,
            tid_x(),
            u32_lit(2048),
            ForStep::Add(u32_lit(256)),
            vec![l_store_shared_u32(
                "s_hist",
                var("i"),
                u32_lit(0),
                AccessScope::DisjointPerLane,
            )],
        ),
        sync_cta(),
        lane_for(
            "i",
            ScalarType::U32,
            tid_x(),
            var("vocab"),
            ForStep::Add(u32_lit(256)),
            vec![
                l_let_f32("v", load_scaled_logit(var("i"))),
                l_let_u32("key", var("v").f32_to_ordered_u32()),
                l_when(
                    (var("key") >> u32_lit(21)).eq_val(var("b1")),
                    vec![l_atomic_add_shared_u32(
                        None,
                        "s_hist",
                        (var("key") >> u32_lit(10)) & u32_lit(2047),
                        u32_lit(1),
                    )],
                ),
            ],
        ),
        sync_cta(),
        lane_pred(tid_x().eq_val(u32_lit(0)), b2_scan),
        sync_cta(),
        let_u32(
            "p2",
            load_shared_u32("s_meta", u32_lit(5), AccessScope::CrossWarp),
        ),
        lane_for(
            "i",
            ScalarType::U32,
            tid_x(),
            u32_lit(1024),
            ForStep::Add(u32_lit(256)),
            vec![l_store_shared_u32(
                "s_hist",
                var("i"),
                u32_lit(0),
                AccessScope::DisjointPerLane,
            )],
        ),
        sync_cta(),
        lane_for(
            "i",
            ScalarType::U32,
            tid_x(),
            var("vocab"),
            ForStep::Add(u32_lit(256)),
            vec![
                l_let_f32("v", load_scaled_logit(var("i"))),
                l_let_u32("key", var("v").f32_to_ordered_u32()),
                l_when(
                    (var("key") >> u32_lit(10)).eq_val(var("p2")),
                    vec![l_atomic_add_shared_u32(
                        None,
                        "s_hist",
                        var("key") & u32_lit(1023),
                        u32_lit(1),
                    )],
                ),
            ],
        ),
        sync_cta(),
        lane_pred(tid_x().eq_val(u32_lit(0)), b3_scan),
        sync_cta(),
        let_u32(
            "kth_key",
            load_shared_u32("s_meta", u32_lit(8), AccessScope::CrossWarp),
        ),
        let_u32(
            "strict_above",
            load_shared_u32("s_meta", u32_lit(9), AccessScope::CrossWarp),
        ),
        let_u32("tie_need", var("top_k") - var("strict_above")),
    ];
    slow_body.extend(clear_cand_buffers());
    slow_body.extend([
        lane_for(
            "i",
            ScalarType::U32,
            tid_x(),
            var("vocab"),
            ForStep::Add(u32_lit(256)),
            vec![
                l_let_f32("v", load_scaled_logit(var("i"))),
                l_let_u32("key", var("v").f32_to_ordered_u32()),
                l_if(
                    var("key").gt(var("kth_key")),
                    vec![
                        l_let_u32("pos", u32_lit(0)),
                        l_atomic_add_shared_u32(Some("pos"), "s_pos", u32_lit(0), u32_lit(1)),
                        l_when(
                            var("pos").lt(u32_lit(512)),
                            vec![
                                l_store_shared_f32(
                                    "s_cand_v",
                                    var("pos"),
                                    var("v"),
                                    AccessScope::DisjointPerLane,
                                ),
                                l_store_shared_u32(
                                    "s_cand_id",
                                    var("pos"),
                                    var("i"),
                                    AccessScope::DisjointPerLane,
                                ),
                            ],
                        ),
                    ],
                    vec![l_when(
                        var("key").eq_val(var("kth_key")),
                        vec![
                            l_let_u32("tp", u32_lit(0)),
                            l_atomic_add_shared_u32(Some("tp"), "s_pos", u32_lit(1), u32_lit(1)),
                            l_when(
                                var("tp")
                                    .lt(var("tie_need"))
                                    .and((var("strict_above") + var("tp")).lt(u32_lit(512))),
                                vec![
                                    l_store_shared_f32(
                                        "s_cand_v",
                                        var("strict_above") + var("tp"),
                                        var("v"),
                                        AccessScope::DisjointPerLane,
                                    ),
                                    l_store_shared_u32(
                                        "s_cand_id",
                                        var("strict_above") + var("tp"),
                                        var("i"),
                                        AccessScope::DisjointPerLane,
                                    ),
                                ],
                            ),
                        ],
                    )],
                ),
            ],
        ),
        sync_cta(),
        assign("smem_n_cand", var("top_k")),
        assign("smem_k_cap", var("top_k")),
        assign("do_smem_finish", bool_lit(true)),
    ]);

    vec![
        lane_pred(tid_x().eq_val(u32_lit(0)), b1_scan),
        sync_cta(),
        let_u32(
            "b1",
            load_shared_u32("s_meta", u32_lit(0), AccessScope::CrossWarp),
        ),
        let_u32(
            "c_up_to_b1",
            load_shared_u32("s_meta", u32_lit(2), AccessScope::CrossWarp),
        ),
        uniform_if(var("c_up_to_b1").le(u32_lit(512)), fast_body, slow_body),
    ]
}

/// Builds the `!use_topk` branch (full-vocab softmax + optional `min_p` + optional `top_p` fast
/// path and chunked exact fallback).
#[expect(
    clippy::too_many_lines,
    reason = "Encodes full-vocab softmax, top-p fast path, and exact chunked residual sampling."
)]
fn build_full_vocab_branch() -> Vec<BlockStmt> {
    let mut topp_fast_collect = clear_cand_buffers();
    topp_fast_collect.extend([
        lane_for(
            "i",
            ScalarType::U32,
            tid_x(),
            var("vocab"),
            ForStep::Add(u32_lit(256)),
            vec![
                l_let_f32("v", load_scaled_logit(var("i"))),
                l_when(
                    var("v").ge(var("min_p_thresh")).and(
                        (var("v").f32_to_ordered_u32() >> u32_lit(21)).ge(var("topp_min_bin")),
                    ),
                    vec![
                        l_let_u32("pos", u32_lit(0)),
                        l_atomic_add_shared_u32(Some("pos"), "s_pos", u32_lit(0), u32_lit(1)),
                        l_when(
                            var("pos").lt(u32_lit(512)),
                            vec![
                                l_store_shared_f32(
                                    "s_cand_v",
                                    var("pos"),
                                    var("v"),
                                    AccessScope::DisjointPerLane,
                                ),
                                l_store_shared_u32(
                                    "s_cand_id",
                                    var("pos"),
                                    var("i"),
                                    AccessScope::DisjointPerLane,
                                ),
                            ],
                        ),
                    ],
                ),
            ],
        ),
        sync_cta(),
        let_u32(
            "n_col_p",
            load_shared_u32("s_pos", u32_lit(0), AccessScope::CrossWarp),
        ),
        assign(
            "smem_n_cand",
            select(
                var("n_col_p").lt(u32_lit(512)),
                var("n_col_p"),
                u32_lit(512),
            ),
        ),
        assign("smem_k_cap", u32_lit(256)),
        assign("do_smem_finish", bool_lit(true)),
    ]);

    let chunked_fallback = vec![
        let_f32("inv_sum", f32_lit(1.0) / var("total_exp")),
        lane_pred(
            tid_x().eq_val(u32_lit(0)).and(var("is_verify")),
            vec![
                l_let_u32("d_tok", load_u32("draft_toks", var("e").to_u64())),
                l_let_f32("vd", load_scaled_logit(var("d_tok"))),
                l_let_f32("p_draft", prob_of_v_expr(var("vd"))),
                l_let_f32("q_draft", f32_lit(0.0)),
                l_let_bool("q_found", bool_lit(false)),
                l_for_u32(
                    "c",
                    u32_lit(0),
                    var("kc"),
                    u32_lit(1),
                    vec![l_when(
                        (!var("q_found")).and(
                            load_shared_u32("s_d_ids", var("c"), AccessScope::SingleThread)
                                .eq_val(var("d_tok")),
                        ),
                        vec![
                            l_assign(
                                "q_draft",
                                load_shared_f32("s_d_qs", var("c"), AccessScope::SingleThread),
                            ),
                            l_assign("q_found", bool_lit(true)),
                        ],
                    )],
                ),
                l_store_u32(
                    "out_accept",
                    var("e").to_u64(),
                    select(
                        var("q_draft")
                            .gt(f32_lit(0.0))
                            .and((var("u_acc") * var("q_draft")).le(var("p_draft"))),
                        u32_lit(1),
                        u32_lit(0),
                    ),
                ),
                l_let_f32("sub_mass", f32_lit(0.0)),
                l_for_u32(
                    "c",
                    u32_lit(0),
                    var("kc"),
                    u32_lit(1),
                    vec![
                        l_let_u32(
                            "cid",
                            load_shared_u32("s_d_ids", var("c"), AccessScope::SingleThread),
                        ),
                        l_let_bool("dup", bool_lit(false)),
                        l_for_u32(
                            "p",
                            u32_lit(0),
                            var("c"),
                            u32_lit(1),
                            vec![l_when(
                                load_shared_u32("s_d_ids", var("p"), AccessScope::SingleThread)
                                    .eq_val(var("cid")),
                                vec![l_assign("dup", bool_lit(true))],
                            )],
                        ),
                        l_when(
                            (!var("dup")).and(var("cid").lt(var("vocab"))),
                            vec![
                                l_let_f32("qc", f32_lit(0.0)),
                                l_for_u32(
                                    "p",
                                    var("c"),
                                    var("kc"),
                                    u32_lit(1),
                                    vec![l_when(
                                        load_shared_u32(
                                            "s_d_ids",
                                            var("p"),
                                            AccessScope::SingleThread,
                                        )
                                        .eq_val(var("cid")),
                                        vec![l_add_assign(
                                            "qc",
                                            load_shared_f32(
                                                "s_d_qs",
                                                var("p"),
                                                AccessScope::SingleThread,
                                            ),
                                        )],
                                    )],
                                ),
                                l_let_f32("vc", load_scaled_logit(var("cid"))),
                                l_let_f32("pc", prob_of_v_expr(var("vc"))),
                                l_add_assign("sub_mass", var("pc").min(var("qc"))),
                            ],
                        ),
                    ],
                ),
                l_let_f32(
                    "res_sum",
                    (f32_lit(1.0) - var("sub_mass")).max(f32_lit(0.0)),
                ),
                l_store_shared_u32(
                    "s_meta",
                    u32_lit(10),
                    var("res_sum").f32_bits_to_u32(),
                    AccessScope::SingleThread,
                ),
            ],
        ),
        sync_cta(),
        let_bool(
            "res_zero",
            var("is_verify").and(
                load_shared_u32("s_meta", u32_lit(10), AccessScope::CrossWarp)
                    .u32_bits_to_f32()
                    .le(f32_lit(1e-12)),
            ),
        ),
        uniform_if(
            var("res_zero"),
            vec![lane_pred(
                tid_x().eq_val(u32_lit(0)),
                vec![l_store_u32("out_corr", var("e").to_u64(), var("g_argmax"))],
            )],
            vec![
                let_u32("chunk", (var("vocab") + u32_lit(255)) >> u32_lit(8)),
                let_u32("lo", tid_x() * var("chunk")),
                let_u32(
                    "hi",
                    select(
                        (var("lo") + var("chunk")).lt(var("vocab")),
                        var("lo") + var("chunk"),
                        var("vocab"),
                    ),
                ),
                let_f32("chunk_mass", f32_lit(0.0)),
                lane_for(
                    "i",
                    ScalarType::U32,
                    var("lo"),
                    var("hi"),
                    ForStep::Add(u32_lit(1)),
                    vec![
                        l_let_f32("v", load_scaled_logit(var("i"))),
                        l_add_assign("chunk_mass", prob_of_v_expr(var("v"))),
                    ],
                ),
                lane_pred(
                    var("is_verify"),
                    vec![
                        l_for_u32(
                            "c",
                            u32_lit(0),
                            var("kc"),
                            u32_lit(1),
                            vec![
                                l_let_u32(
                                    "cid",
                                    load_shared_u32("s_d_ids", var("c"), AccessScope::CrossWarp),
                                ),
                                l_when(
                                    var("cid").ge(var("lo")).and(var("cid").lt(var("hi"))),
                                    vec![
                                        l_let_bool("dup", bool_lit(false)),
                                        l_for_u32(
                                            "p",
                                            u32_lit(0),
                                            var("c"),
                                            u32_lit(1),
                                            vec![l_when(
                                                load_shared_u32(
                                                    "s_d_ids",
                                                    var("p"),
                                                    AccessScope::CrossWarp,
                                                )
                                                .eq_val(var("cid")),
                                                vec![l_assign("dup", bool_lit(true))],
                                            )],
                                        ),
                                        l_when(
                                            !var("dup"),
                                            vec![
                                                l_let_f32("qc", f32_lit(0.0)),
                                                l_for_u32(
                                                    "p",
                                                    var("c"),
                                                    var("kc"),
                                                    u32_lit(1),
                                                    vec![l_when(
                                                        load_shared_u32(
                                                            "s_d_ids",
                                                            var("p"),
                                                            AccessScope::CrossWarp,
                                                        )
                                                        .eq_val(var("cid")),
                                                        vec![l_add_assign(
                                                            "qc",
                                                            load_shared_f32(
                                                                "s_d_qs",
                                                                var("p"),
                                                                AccessScope::CrossWarp,
                                                            ),
                                                        )],
                                                    )],
                                                ),
                                                l_let_f32("vc", load_scaled_logit(var("cid"))),
                                                l_let_f32("pc", prob_of_v_expr(var("vc"))),
                                                l_assign(
                                                    "chunk_mass",
                                                    var("chunk_mass") - var("pc").min(var("qc")),
                                                ),
                                            ],
                                        ),
                                    ],
                                ),
                            ],
                        ),
                        l_assign("chunk_mass", var("chunk_mass").max(f32_lit(0.0))),
                    ],
                ),
                store_shared_f32(
                    "s_red_v",
                    tid_x(),
                    var("chunk_mass"),
                    AccessScope::DisjointPerLane,
                ),
                sync_cta(),
                lane_pred(
                    tid_x().eq_val(u32_lit(0)),
                    vec![
                        l_let_f32("acc", f32_lit(0.0)),
                        l_for_u32(
                            "i",
                            u32_lit(0),
                            u32_lit(256),
                            u32_lit(1),
                            vec![
                                l_add_assign(
                                    "acc",
                                    load_shared_f32("s_red_v", var("i"), AccessScope::SingleThread),
                                ),
                                l_store_shared_f32(
                                    "s_red_v",
                                    var("i"),
                                    var("acc"),
                                    AccessScope::SingleThread,
                                ),
                            ],
                        ),
                        l_let_f32("target", var("u_samp") * var("acc")),
                        l_let_u32("chosen_chunk", u32_lit(255)),
                        l_let_bool("c_found", bool_lit(false)),
                        l_for_u32(
                            "i",
                            u32_lit(0),
                            u32_lit(256),
                            u32_lit(1),
                            vec![l_when(
                                (!var("c_found")).and(var("target").lt(load_shared_f32(
                                    "s_red_v",
                                    var("i"),
                                    AccessScope::SingleThread,
                                ))),
                                vec![
                                    l_assign("chosen_chunk", var("i")),
                                    l_assign("c_found", bool_lit(true)),
                                ],
                            )],
                        ),
                        l_let_f32("prev_mass", f32_lit(0.0)),
                        l_when(
                            var("chosen_chunk").gt(u32_lit(0)),
                            vec![l_assign(
                                "prev_mass",
                                load_shared_f32(
                                    "s_red_v",
                                    var("chosen_chunk") - u32_lit(1),
                                    AccessScope::SingleThread,
                                ),
                            )],
                        ),
                        l_store_shared_u32(
                            "s_meta",
                            u32_lit(11),
                            var("chosen_chunk"),
                            AccessScope::SingleThread,
                        ),
                        l_store_shared_u32(
                            "s_meta",
                            u32_lit(12),
                            (var("target") - var("prev_mass"))
                                .max(f32_lit(0.0))
                                .f32_bits_to_u32(),
                            AccessScope::SingleThread,
                        ),
                    ],
                ),
                sync_cta(),
                lane_pred(
                    tid_x().eq_val(load_shared_u32(
                        "s_meta",
                        u32_lit(11),
                        AccessScope::CrossWarp,
                    )),
                    vec![
                        l_let_f32(
                            "local_target",
                            load_shared_u32("s_meta", u32_lit(12), AccessScope::CrossWarp)
                                .u32_bits_to_f32(),
                        ),
                        l_let_f32("acc", f32_lit(0.0)),
                        l_let_u32(
                            "sampled",
                            select(
                                var("hi").gt(var("lo")),
                                var("hi") - u32_lit(1),
                                var("g_argmax"),
                            ),
                        ),
                        l_let_bool("s_found", bool_lit(false)),
                        l_for_u32(
                            "i",
                            var("lo"),
                            var("hi"),
                            u32_lit(1),
                            vec![l_when(
                                !var("s_found"),
                                vec![
                                    l_let_f32("v", load_scaled_logit(var("i"))),
                                    l_let_f32("pi", prob_of_v_expr(var("v"))),
                                    l_when(
                                        var("is_verify").and(var("pi").gt(f32_lit(0.0))),
                                        vec![
                                            l_let_f32("qi", f32_lit(0.0)),
                                            l_for_u32(
                                                "c",
                                                u32_lit(0),
                                                var("kc"),
                                                u32_lit(1),
                                                vec![l_when(
                                                    load_shared_u32(
                                                        "s_d_ids",
                                                        var("c"),
                                                        AccessScope::CrossWarp,
                                                    )
                                                    .eq_val(var("i")),
                                                    vec![l_add_assign(
                                                        "qi",
                                                        load_shared_f32(
                                                            "s_d_qs",
                                                            var("c"),
                                                            AccessScope::CrossWarp,
                                                        ),
                                                    )],
                                                )],
                                            ),
                                            l_assign(
                                                "pi",
                                                (var("pi") - var("qi")).max(f32_lit(0.0)),
                                            ),
                                        ],
                                    ),
                                    l_add_assign("acc", var("pi")),
                                    l_when(
                                        var("local_target").lt(var("acc")),
                                        vec![
                                            l_assign("sampled", var("i")),
                                            l_assign("s_found", bool_lit(true)),
                                        ],
                                    ),
                                ],
                            )],
                        ),
                        l_if(
                            var("is_verify"),
                            vec![l_store_u32("out_corr", var("e").to_u64(), var("sampled"))],
                            vec![l_when(
                                var("e").eq_val(var("n_slots")),
                                vec![l_store_u32("out_bonus", u64_lit(0), var("sampled"))],
                            )],
                        ),
                    ],
                ),
            ],
        ),
    ];

    vec![
        let_f32(
            "min_p_thresh",
            select(
                var("min_p").gt(f32_lit(0.0)),
                var("g_max_v") + var("min_p").log(),
                f32_lit(-1e37),
            ),
        ),
        uniform_when(
            var("use_topp"),
            vec![
                lane_for(
                    "i",
                    ScalarType::U32,
                    tid_x(),
                    u32_lit(2048),
                    ForStep::Add(u32_lit(256)),
                    vec![l_store_shared_f32(
                        "s_bin_mass",
                        var("i"),
                        f32_lit(0.0),
                        AccessScope::DisjointPerLane,
                    )],
                ),
                sync_cta(),
            ],
        ),
        let_f32("local_sum", f32_lit(0.0)),
        lane_for(
            "i",
            ScalarType::U32,
            tid_x(),
            var("vocab"),
            ForStep::Add(u32_lit(256)),
            vec![
                l_let_f32("v", load_scaled_logit(var("i"))),
                l_let_f32(
                    "w",
                    select(
                        var("v").ge(var("min_p_thresh")),
                        (var("v") - var("g_max_v")).exp(),
                        f32_lit(0.0),
                    ),
                ),
                l_add_assign("local_sum", var("w")),
                l_when(
                    var("use_topp").and(var("w").gt(f32_lit(0.0))),
                    vec![l_atomic_add_shared_f32(
                        None,
                        "s_bin_mass",
                        var("v").f32_to_ordered_u32() >> u32_lit(21),
                        var("w"),
                    )],
                ),
            ],
        ),
        store_shared_f32(
            "s_red_v",
            tid_x(),
            var("local_sum"),
            AccessScope::DisjointPerLane,
        ),
        sync_cta(),
        uniform_for_shr(
            "stride",
            u32_lit(128),
            u32_lit(0),
            1,
            vec![
                lane_pred(
                    tid_x().lt(var("stride")),
                    vec![l_store_shared_f32(
                        "s_red_v",
                        tid_x(),
                        load_shared_f32("s_red_v", tid_x(), AccessScope::DisjointPerLane)
                            + load_shared_f32(
                                "s_red_v",
                                tid_x() + var("stride"),
                                AccessScope::DisjointPerLane,
                            ),
                        AccessScope::DisjointPerLane,
                    )],
                ),
                sync_cta(),
            ],
        ),
        let_f32(
            "total_exp",
            load_shared_f32("s_red_v", u32_lit(0), AccessScope::CrossWarp).max(f32_lit(1e-30)),
        ),
        sync_cta(),
        let_u32("topp_min_bin", u32_lit(0)),
        uniform_when(
            var("use_topp"),
            vec![
                lane_pred(
                    tid_x().eq_val(u32_lit(0)),
                    vec![
                        l_let_f32("cum_m", f32_lit(0.0)),
                        l_let_u32("cum_cnt", u32_lit(0)),
                        l_let_u32("b_cut", u32_lit(0)),
                        l_let_f32("target_m", var("top_p") * var("total_exp")),
                        l_let_bool("p_found", bool_lit(false)),
                        l_for_u32(
                            "bi",
                            u32_lit(0),
                            u32_lit(2048),
                            u32_lit(1),
                            vec![l_when(
                                !var("p_found"),
                                vec![
                                    l_let_u32("b", u32_lit(2047) - var("bi")),
                                    l_add_assign(
                                        "cum_m",
                                        load_shared_f32(
                                            "s_bin_mass",
                                            var("b"),
                                            AccessScope::SingleThread,
                                        ),
                                    ),
                                    l_add_assign(
                                        "cum_cnt",
                                        load_shared_u32(
                                            "s_hist",
                                            var("b"),
                                            AccessScope::SingleThread,
                                        ),
                                    ),
                                    l_when(
                                        var("cum_m").ge(var("target_m")),
                                        vec![
                                            l_assign("b_cut", var("b")),
                                            l_assign("p_found", bool_lit(true)),
                                        ],
                                    ),
                                ],
                            )],
                        ),
                        l_store_shared_u32(
                            "s_meta",
                            u32_lit(0),
                            var("b_cut"),
                            AccessScope::SingleThread,
                        ),
                        l_store_shared_u32(
                            "s_meta",
                            u32_lit(1),
                            var("cum_cnt"),
                            AccessScope::SingleThread,
                        ),
                        l_store_shared_u32(
                            "s_meta",
                            u32_lit(2),
                            var("cum_m").f32_bits_to_u32(),
                            AccessScope::SingleThread,
                        ),
                        l_store_shared_u32(
                            "s_pos",
                            u32_lit(0),
                            u32_lit(0),
                            AccessScope::SingleThread,
                        ),
                    ],
                ),
                sync_cta(),
                assign(
                    "topp_min_bin",
                    load_shared_u32("s_meta", u32_lit(0), AccessScope::CrossWarp),
                ),
                let_u32(
                    "p_cnt",
                    load_shared_u32("s_meta", u32_lit(1), AccessScope::CrossWarp),
                ),
                uniform_if(
                    var("p_cnt").le(u32_lit(512)),
                    topp_fast_collect,
                    vec![
                        assign(
                            "total_exp",
                            load_shared_u32("s_meta", u32_lit(2), AccessScope::CrossWarp)
                                .u32_bits_to_f32()
                                .max(f32_lit(1e-30)),
                        ),
                        sync_cta(),
                    ],
                ),
            ],
        ),
        uniform_when(!var("do_smem_finish"), chunked_fallback),
    ]
}

/// Builds the shared-memory finish stage (`do_smem_finish == true`):
/// 512-element bitonic sort descending by `(v, -id)` -> softmax + `min_p` + `top_p` -> coupled
/// rejection verify / residual correction / bonus token sampling.
#[expect(
    clippy::too_many_lines,
    reason = "Encodes 512-element descending bitonic sort and exact top-k/top-p/min-p verify + sample."
)]
fn build_smem_finish_branch() -> Vec<BlockStmt> {
    vec![
        uniform_for_u32(
            "stage",
            u32_lit(1),
            u32_lit(10),
            u32_lit(1),
            vec![
                let_u32("k_sz", u32_lit(1) << var("stage")),
                uniform_for_shr(
                    "j",
                    u32_lit(1) << (var("stage") - u32_lit(1)),
                    u32_lit(0),
                    1,
                    vec![
                        lane_pred(
                            bool_lit(true),
                            vec![
                                l_let_u32("blk_id", tid_x() / var("j")),
                                l_let_u32("in_blk", tid_x() % var("j")),
                                l_let_u32(
                                    "ix",
                                    var("blk_id") * (var("j") << u32_lit(1)) + var("in_blk"),
                                ),
                                l_let_u32("iy", var("ix") + var("j")),
                                l_let_bool("desc", (var("ix") & var("k_sz")).eq_val(u32_lit(0))),
                                l_let_f32(
                                    "vx",
                                    load_shared_f32(
                                        "s_cand_v",
                                        var("ix"),
                                        AccessScope::DisjointPerLane,
                                    ),
                                ),
                                l_let_f32(
                                    "vy",
                                    load_shared_f32(
                                        "s_cand_v",
                                        var("iy"),
                                        AccessScope::DisjointPerLane,
                                    ),
                                ),
                                l_let_u32(
                                    "idx",
                                    load_shared_u32(
                                        "s_cand_id",
                                        var("ix"),
                                        AccessScope::DisjointPerLane,
                                    ),
                                ),
                                l_let_u32(
                                    "idy",
                                    load_shared_u32(
                                        "s_cand_id",
                                        var("iy"),
                                        AccessScope::DisjointPerLane,
                                    ),
                                ),
                                l_let_bool(
                                    "x_gt_y",
                                    var("vx").gt(var("vy")).or(var("vx")
                                        .eq_val(var("vy"))
                                        .and(var("idx").lt(var("idy")))),
                                ),
                                l_when(
                                    select(var("desc"), !var("x_gt_y"), var("x_gt_y")),
                                    vec![
                                        l_store_shared_f32(
                                            "s_cand_v",
                                            var("ix"),
                                            var("vy"),
                                            AccessScope::DisjointPerLane,
                                        ),
                                        l_store_shared_u32(
                                            "s_cand_id",
                                            var("ix"),
                                            var("idy"),
                                            AccessScope::DisjointPerLane,
                                        ),
                                        l_store_shared_f32(
                                            "s_cand_v",
                                            var("iy"),
                                            var("vx"),
                                            AccessScope::DisjointPerLane,
                                        ),
                                        l_store_shared_u32(
                                            "s_cand_id",
                                            var("iy"),
                                            var("idx"),
                                            AccessScope::DisjointPerLane,
                                        ),
                                    ],
                                ),
                            ],
                        ),
                        sync_cta(),
                    ],
                ),
            ],
        ),
        let_u32(
            "kk",
            select(
                var("smem_n_cand").lt(var("smem_k_cap")),
                var("smem_n_cand"),
                var("smem_k_cap"),
            ),
        ),
        lane_pred(
            tid_x().lt(u32_lit(256)),
            vec![
                l_let_f32("w", f32_lit(0.0)),
                l_when(
                    tid_x().lt(var("kk")),
                    vec![
                        l_let_f32(
                            "ex",
                            (load_shared_f32("s_cand_v", tid_x(), AccessScope::DisjointPerLane)
                                - var("g_max_v"))
                            .exp(),
                        ),
                        l_assign(
                            "w",
                            select(
                                var("min_p")
                                    .gt(f32_lit(0.0))
                                    .and(tid_x().gt(u32_lit(0)))
                                    .and(var("ex").lt(var("min_p"))),
                                f32_lit(0.0),
                                var("ex"),
                            ),
                        ),
                    ],
                ),
                l_store_shared_f32("s_red_v", tid_x(), var("w"), AccessScope::DisjointPerLane),
            ],
        ),
        sync_cta(),
        lane_pred(
            tid_x().eq_val(u32_lit(0)),
            vec![
                l_let_f32("sum_w", f32_lit(0.0)),
                l_for_u32(
                    "j",
                    u32_lit(0),
                    var("kk"),
                    u32_lit(1),
                    vec![l_add_assign(
                        "sum_w",
                        load_shared_f32("s_red_v", var("j"), AccessScope::SingleThread),
                    )],
                ),
                l_let_f32(
                    "inv_w",
                    select(
                        var("sum_w").gt(f32_lit(0.0)),
                        f32_lit(1.0) / var("sum_w"),
                        f32_lit(0.0),
                    ),
                ),
                l_for_u32(
                    "j",
                    u32_lit(0),
                    var("kk"),
                    u32_lit(1),
                    vec![l_store_shared_f32(
                        "s_red_v",
                        var("j"),
                        load_shared_f32("s_red_v", var("j"), AccessScope::SingleThread)
                            * var("inv_w"),
                        AccessScope::SingleThread,
                    )],
                ),
                l_let_u32("kept", var("kk")),
                l_when(
                    var("use_topp"),
                    vec![
                        l_let_f32("cdf", f32_lit(0.0)),
                        l_let_u32("cut", var("kk")),
                        l_let_bool("cut_found", bool_lit(false)),
                        l_for_u32(
                            "j",
                            u32_lit(0),
                            var("kk"),
                            u32_lit(1),
                            vec![l_when(
                                !var("cut_found"),
                                vec![
                                    l_add_assign(
                                        "cdf",
                                        load_shared_f32(
                                            "s_red_v",
                                            var("j"),
                                            AccessScope::SingleThread,
                                        ),
                                    ),
                                    l_when(
                                        var("cdf").ge(var("top_p")),
                                        vec![
                                            l_assign("cut", var("j") + u32_lit(1)),
                                            l_assign("cut_found", bool_lit(true)),
                                        ],
                                    ),
                                ],
                            )],
                        ),
                        l_assign(
                            "kept",
                            select(var("cut").gt(u32_lit(1)), var("cut"), u32_lit(1)),
                        ),
                        l_let_f32("renorm", f32_lit(0.0)),
                        l_for_u32(
                            "j",
                            u32_lit(0),
                            var("kept"),
                            u32_lit(1),
                            vec![l_add_assign(
                                "renorm",
                                load_shared_f32("s_red_v", var("j"), AccessScope::SingleThread),
                            )],
                        ),
                        l_let_f32(
                            "inv_r",
                            select(
                                var("renorm").gt(f32_lit(0.0)),
                                f32_lit(1.0) / var("renorm"),
                                f32_lit(0.0),
                            ),
                        ),
                        l_for_u32(
                            "j",
                            u32_lit(0),
                            var("kept"),
                            u32_lit(1),
                            vec![l_store_shared_f32(
                                "s_red_v",
                                var("j"),
                                load_shared_f32("s_red_v", var("j"), AccessScope::SingleThread)
                                    * var("inv_r"),
                                AccessScope::SingleThread,
                            )],
                        ),
                    ],
                ),
                l_if(
                    var("is_verify"),
                    vec![
                        l_let_u32("d_tok", load_u32("draft_toks", var("e").to_u64())),
                        l_let_f32("p_draft", f32_lit(0.0)),
                        l_let_bool("pd_found", bool_lit(false)),
                        l_for_u32(
                            "j",
                            u32_lit(0),
                            var("kept"),
                            u32_lit(1),
                            vec![l_when(
                                (!var("pd_found")).and(
                                    load_shared_u32(
                                        "s_cand_id",
                                        var("j"),
                                        AccessScope::SingleThread,
                                    )
                                    .eq_val(var("d_tok")),
                                ),
                                vec![
                                    l_assign(
                                        "p_draft",
                                        load_shared_f32(
                                            "s_red_v",
                                            var("j"),
                                            AccessScope::SingleThread,
                                        ),
                                    ),
                                    l_assign("pd_found", bool_lit(true)),
                                ],
                            )],
                        ),
                        l_let_f32("q_draft", f32_lit(0.0)),
                        l_let_bool("qd_found", bool_lit(false)),
                        l_for_u32(
                            "c",
                            u32_lit(0),
                            var("kc"),
                            u32_lit(1),
                            vec![l_when(
                                (!var("qd_found")).and(
                                    load_shared_u32("s_d_ids", var("c"), AccessScope::SingleThread)
                                        .eq_val(var("d_tok")),
                                ),
                                vec![
                                    l_assign(
                                        "q_draft",
                                        load_shared_f32(
                                            "s_d_qs",
                                            var("c"),
                                            AccessScope::SingleThread,
                                        ),
                                    ),
                                    l_assign("qd_found", bool_lit(true)),
                                ],
                            )],
                        ),
                        l_store_u32(
                            "out_accept",
                            var("e").to_u64(),
                            select(
                                var("q_draft")
                                    .gt(f32_lit(0.0))
                                    .and((var("u_acc") * var("q_draft")).le(var("p_draft"))),
                                u32_lit(1),
                                u32_lit(0),
                            ),
                        ),
                        l_let_f32("res_sum", f32_lit(0.0)),
                        l_for_u32(
                            "j",
                            u32_lit(0),
                            var("kept"),
                            u32_lit(1),
                            vec![
                                l_let_u32(
                                    "idj",
                                    load_shared_u32(
                                        "s_cand_id",
                                        var("j"),
                                        AccessScope::SingleThread,
                                    ),
                                ),
                                l_let_f32("qj", f32_lit(0.0)),
                                l_for_u32(
                                    "c",
                                    u32_lit(0),
                                    var("kc"),
                                    u32_lit(1),
                                    vec![l_when(
                                        load_shared_u32(
                                            "s_d_ids",
                                            var("c"),
                                            AccessScope::SingleThread,
                                        )
                                        .eq_val(var("idj")),
                                        vec![l_add_assign(
                                            "qj",
                                            load_shared_f32(
                                                "s_d_qs",
                                                var("c"),
                                                AccessScope::SingleThread,
                                            ),
                                        )],
                                    )],
                                ),
                                l_let_f32(
                                    "rv",
                                    (load_shared_f32(
                                        "s_red_v",
                                        var("j"),
                                        AccessScope::SingleThread,
                                    ) - var("qj"))
                                    .max(f32_lit(0.0)),
                                ),
                                l_store_shared_f32(
                                    "s_red_v",
                                    var("j"),
                                    var("rv"),
                                    AccessScope::SingleThread,
                                ),
                                l_add_assign("res_sum", var("rv")),
                            ],
                        ),
                        l_let_u32(
                            "corr",
                            load_shared_u32("s_cand_id", u32_lit(0), AccessScope::SingleThread),
                        ),
                        l_when(
                            var("res_sum").gt(f32_lit(1e-12)),
                            vec![
                                l_let_f32("target", var("u_samp") * var("res_sum")),
                                l_let_f32("acc", f32_lit(0.0)),
                                l_assign(
                                    "corr",
                                    load_shared_u32(
                                        "s_cand_id",
                                        var("kept") - u32_lit(1),
                                        AccessScope::SingleThread,
                                    ),
                                ),
                                l_let_bool("c_found", bool_lit(false)),
                                l_for_u32(
                                    "j",
                                    u32_lit(0),
                                    var("kept"),
                                    u32_lit(1),
                                    vec![l_when(
                                        !var("c_found"),
                                        vec![
                                            l_add_assign(
                                                "acc",
                                                load_shared_f32(
                                                    "s_red_v",
                                                    var("j"),
                                                    AccessScope::SingleThread,
                                                ),
                                            ),
                                            l_when(
                                                var("target").lt(var("acc")),
                                                vec![
                                                    l_assign(
                                                        "corr",
                                                        load_shared_u32(
                                                            "s_cand_id",
                                                            var("j"),
                                                            AccessScope::SingleThread,
                                                        ),
                                                    ),
                                                    l_assign("c_found", bool_lit(true)),
                                                ],
                                            ),
                                        ],
                                    )],
                                ),
                            ],
                        ),
                        l_store_u32("out_corr", var("e").to_u64(), var("corr")),
                    ],
                    vec![l_when(
                        var("e").eq_val(var("n_slots")),
                        vec![
                            l_let_f32("acc", f32_lit(0.0)),
                            l_let_u32(
                                "bonus",
                                load_shared_u32(
                                    "s_cand_id",
                                    var("kept") - u32_lit(1),
                                    AccessScope::SingleThread,
                                ),
                            ),
                            l_let_bool("b_found", bool_lit(false)),
                            l_for_u32(
                                "j",
                                u32_lit(0),
                                var("kept"),
                                u32_lit(1),
                                vec![l_when(
                                    !var("b_found"),
                                    vec![
                                        l_add_assign(
                                            "acc",
                                            load_shared_f32(
                                                "s_red_v",
                                                var("j"),
                                                AccessScope::SingleThread,
                                            ),
                                        ),
                                        l_when(
                                            var("u_samp").lt(var("acc")),
                                            vec![
                                                l_assign(
                                                    "bonus",
                                                    load_shared_u32(
                                                        "s_cand_id",
                                                        var("j"),
                                                        AccessScope::SingleThread,
                                                    ),
                                                ),
                                                l_assign("b_found", bool_lit(true)),
                                            ],
                                        ),
                                    ],
                                )],
                            ),
                            l_store_u32("out_bonus", u64_lit(0), var("bonus")),
                        ],
                    )],
                ),
            ],
        ),
    ]
}

/// Builds `BlockKernel` for `DflashOp::SampleTopkpVerify` (`laminar_sample_topkp_dflash_f32`).
///
/// Launch: `grid = [blk_size, 1, 1]`, `block = [256, 1, 1]`.
#[expect(
    clippy::too_many_lines,
    reason = "Coordinates draft-candidate preload, pass-1 argmax/histogram, greedy exit, and stochastic dispatch."
)]
pub(crate) fn build_sample_topkp_verify(
    name: &str,
    abi: KernelAbi,
    launch: LaunchGeometry,
) -> BlockKernel {
    let shared = pack_shared_allocs(&[
        ("s_hist", ScalarType::U32, 2048),
        ("s_bin_mass", ScalarType::F32, 2048),
        ("s_cand_v", ScalarType::F32, 512),
        ("s_cand_id", ScalarType::U32, 512),
        ("s_red_v", ScalarType::F32, 256),
        ("s_red_id", ScalarType::U32, 256),
        ("s_d_ids", ScalarType::U32, 32),
        ("s_d_qs", ScalarType::F32, 32),
        ("s_meta", ScalarType::U32, 16),
        ("s_pos", ScalarType::U32, 2),
    ]);

    let stochastic_body = vec![
        let_f32("u_acc", load_f32("rng_u", (var("e") * u32_lit(2)).to_u64())),
        let_f32(
            "u_samp",
            load_f32("rng_u", (var("e") * u32_lit(2) + u32_lit(1)).to_u64()),
        ),
        let_u32("smem_n_cand", u32_lit(0)),
        let_u32("smem_k_cap", u32_lit(0)),
        let_bool("do_smem_finish", bool_lit(false)),
        uniform_if(
            var("use_topk"),
            build_topk_branch(),
            build_full_vocab_branch(),
        ),
        uniform_when(var("do_smem_finish"), build_smem_finish_branch()),
    ];

    let body = vec![
        let_u32("e", bid_x()),
        early_return_if(var("e").ge(var("blk_size"))),
        let_u64("lr_base", var("e").to_u64() * var("vocab").to_u64()),
        let_bool("is_verify", var("e").lt(var("n_slots"))),
        let_u32(
            "kc",
            select(var("k_cand").lt(u32_lit(32)), var("k_cand"), u32_lit(32)),
        ),
        lane_pred(
            var("is_verify").and(tid_x().lt(var("kc"))),
            vec![
                l_store_shared_u32(
                    "s_d_ids",
                    tid_x(),
                    load_u32(
                        "cand_ids",
                        var("e").to_u64() * var("k_cand").to_u64() + tid_x().to_u64(),
                    ),
                    AccessScope::DisjointPerLane,
                ),
                l_store_shared_f32(
                    "s_d_qs",
                    tid_x(),
                    load_f32(
                        "q_rows",
                        var("e").to_u64() * var("k_cand").to_u64() + tid_x().to_u64(),
                    ),
                    AccessScope::DisjointPerLane,
                ),
            ],
        ),
        let_bool("greedy", var("temperature").le(f32_lit(0.0))),
        let_f32(
            "inv_t",
            select(
                var("greedy"),
                f32_lit(1.0),
                f32_lit(1.0) / var("temperature").max(f32_lit(1e-6)),
            ),
        ),
        let_bool(
            "use_topk",
            (!var("greedy"))
                .and(var("top_k").gt(u32_lit(0)))
                .and(var("top_k").le(u32_lit(256))),
        ),
        let_bool(
            "use_topp",
            (!var("greedy"))
                .and(var("top_p").gt(f32_lit(0.0)))
                .and(var("top_p").lt(f32_lit(1.0))),
        ),
        let_bool("need_hist", var("use_topk").or(var("use_topp"))),
        uniform_when(
            var("need_hist"),
            vec![lane_for(
                "i",
                ScalarType::U32,
                tid_x(),
                u32_lit(2048),
                ForStep::Add(u32_lit(256)),
                vec![l_store_shared_u32(
                    "s_hist",
                    var("i"),
                    u32_lit(0),
                    AccessScope::DisjointPerLane,
                )],
            )],
        ),
        sync_cta(),
        // Pass 1: find row max + argmax and populate 11-bit top histogram when needed.
        let_f32("max_v", f32_lit(-1e38)),
        let_u32("max_id", u32_lit(0)),
        lane_for(
            "i",
            ScalarType::U32,
            tid_x(),
            var("vocab"),
            ForStep::Add(u32_lit(256)),
            vec![
                l_let_f32("v", load_scaled_logit(var("i"))),
                l_when(
                    var("v").gt(var("max_v")).or(var("v")
                        .eq_val(var("max_v"))
                        .and(var("i").lt(var("max_id")))),
                    vec![l_assign("max_v", var("v")), l_assign("max_id", var("i"))],
                ),
                l_when(
                    var("need_hist"),
                    vec![l_atomic_add_shared_u32(
                        None,
                        "s_hist",
                        var("v").f32_to_ordered_u32() >> u32_lit(21),
                        u32_lit(1),
                    )],
                ),
            ],
        ),
        store_shared_f32(
            "s_red_v",
            tid_x(),
            var("max_v"),
            AccessScope::DisjointPerLane,
        ),
        store_shared_u32(
            "s_red_id",
            tid_x(),
            var("max_id"),
            AccessScope::DisjointPerLane,
        ),
        sync_cta(),
        uniform_for_shr(
            "stride",
            u32_lit(128),
            u32_lit(0),
            1,
            vec![
                lane_pred(
                    tid_x().lt(var("stride")),
                    vec![
                        l_let_f32(
                            "cur_v",
                            load_shared_f32("s_red_v", tid_x(), AccessScope::DisjointPerLane),
                        ),
                        l_let_u32(
                            "cur_id",
                            load_shared_u32("s_red_id", tid_x(), AccessScope::DisjointPerLane),
                        ),
                        l_let_f32(
                            "ov",
                            load_shared_f32(
                                "s_red_v",
                                tid_x() + var("stride"),
                                AccessScope::DisjointPerLane,
                            ),
                        ),
                        l_let_u32(
                            "oi",
                            load_shared_u32(
                                "s_red_id",
                                tid_x() + var("stride"),
                                AccessScope::DisjointPerLane,
                            ),
                        ),
                        l_when(
                            var("ov").gt(var("cur_v")).or(var("ov")
                                .eq_val(var("cur_v"))
                                .and(var("oi").lt(var("cur_id")))),
                            vec![
                                l_store_shared_f32(
                                    "s_red_v",
                                    tid_x(),
                                    var("ov"),
                                    AccessScope::DisjointPerLane,
                                ),
                                l_store_shared_u32(
                                    "s_red_id",
                                    tid_x(),
                                    var("oi"),
                                    AccessScope::DisjointPerLane,
                                ),
                            ],
                        ),
                    ],
                ),
                sync_cta(),
            ],
        ),
        let_f32(
            "g_max_v",
            load_shared_f32("s_red_v", u32_lit(0), AccessScope::CrossWarp),
        ),
        let_u32(
            "g_argmax",
            load_shared_u32("s_red_id", u32_lit(0), AccessScope::CrossWarp),
        ),
        sync_cta(),
        uniform_if(
            var("greedy"),
            vec![lane_pred(
                tid_x().eq_val(u32_lit(0)),
                vec![l_if(
                    var("is_verify"),
                    vec![
                        l_store_u32(
                            "out_accept",
                            var("e").to_u64(),
                            select(
                                var("g_argmax").eq_val(load_u32("draft_toks", var("e").to_u64())),
                                u32_lit(1),
                                u32_lit(0),
                            ),
                        ),
                        l_store_u32("out_corr", var("e").to_u64(), var("g_argmax")),
                    ],
                    vec![l_when(
                        var("e").eq_val(var("n_slots")),
                        vec![l_store_u32("out_bonus", u64_lit(0), var("g_argmax"))],
                    )],
                )],
            )],
            stochastic_body,
        ),
    ];

    mk_kernel(name, abi, launch, shared, body)
}
