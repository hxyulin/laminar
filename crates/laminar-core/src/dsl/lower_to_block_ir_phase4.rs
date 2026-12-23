//! Phase 4 (Horizon 1) Universal `BlockIr` Lowers:
//!
//! Promotes the remaining non-tensor-core descriptors into 4-pass-verified universal `BlockIr`
//! using the Horizon 1 universal primitives (`AtomicRmw`, `CodecConvertOp` bitcasts /
//! `F32ToOrderedU32`, and `Dot4I8`):
//!
//! 1. `UtilityOp::EmbedWideInit` (`ml5_embed_wide_init`)
//! 2. `UtilityOp::QuantActInt8` (`qwen4_quantize_int8_rows`)
//! 3. `UtilityOp::TopkF32I32` (`laminar_topk_f32_i32`)
//! 4. `AttentionOp::DsaIndexerScores` (`ml5_dsa_indexer_scores{,_fp8,_int4}`)
//! 5. `AttentionOp::DsaIndexerTopk` (`ml5_dsa_indexer_topk`)
//! 6. `MoeOp::ExpertCsrGroup` (`laminar_moe_csr_group_u32`)
//! 7. `MoeOp::ExpertGroup` (`qwen4_expert_group`)
//!
//! (`DflashOp::SampleTopkpVerify` lives in `lower_to_block_ir_phase4_sample.rs` to keep modules
//! small and readable.)

use crate::dsl::{
    abi::KernelAbi,
    block_dsl::{
        assign, bdim_x, bid_x, bid_y, bool_lit, early_return_if, f32_lit, fma, i32_lit,
        l_add_assign, l_assign, l_atomic_add_shared_u32, l_fma_assign, l_for, l_for_u32, l_if,
        l_let_bool, l_let_f32, l_let_i32, l_let_u32, l_let_u64, l_store_f32, l_store_global,
        l_store_i32, l_store_shared_u32, l_store_u32, l_when, lane_for, lane_id, lane_pred,
        let_bool, let_f32, let_i32, let_u32, let_u64, load_bf16, load_e4m3, load_f16, load_f32,
        load_i32, load_shared_u32, load_u8, load_u32, mk_kernel, select, store_shared_u32,
        sync_cta, tid_x, u32_lit, u64_lit, uniform_for_shr, uniform_for_u32, uniform_if,
        uniform_when, var, warp_id, warp_reduce_max, warp_reduce_sum,
    },
    block_ir::{
        BlockExpr, BlockKernel, ForStep, LaneStmt, LaunchGeometry, ScalarType, SharedAlloc,
    },
    memory_model::AccessScope,
    spec::QuantEncoding,
};

// ============================================================================
// Shared helper: exact IEEE-754 finite check and -0.0 normalization
// ============================================================================

/// Returns `true` iff `v` is finite (neither NaN nor `±inf`), safe even under fast-math.
pub(crate) fn is_finite_f32(v: BlockExpr) -> BlockExpr {
    (v.f32_bits_to_u32() & u32_lit(0x7F80_0000)).ne_val(u32_lit(0x7F80_0000))
}

/// Returns `true` iff `v` is NOT NaN, safe even under fast-math.
pub(crate) fn is_not_nan_f32(v: BlockExpr) -> BlockExpr {
    (v.f32_bits_to_u32() & u32_lit(0x7FFF_FFFF)).le(u32_lit(0x7F80_0000))
}

/// Normalizes `-0.0f` to `+0.0f` so `-0.0f` and `+0.0f` map to the identical ordered `u32` key.
pub(crate) fn norm_zero_f32(v: BlockExpr) -> BlockExpr {
    select(v.clone().eq_val(f32_lit(0.0)), f32_lit(0.0), v)
}

/// Computes packed `SharedAlloc` offsets automatically from `(name, elem_ty, count)` descriptors.
pub(crate) fn pack_shared_allocs(specs: &[(&str, ScalarType, usize)]) -> Vec<SharedAlloc> {
    let mut allocs = Vec::with_capacity(specs.len());
    let mut offset = 0usize;
    for &(name, elem_ty, count) in specs {
        let align = elem_ty.byte_size().max(4);
        offset = offset.next_multiple_of(align);
        let size = count * elem_ty.byte_size();
        allocs.push(SharedAlloc {
            name: name.to_owned(),
            elem_ty,
            count,
            offset_bytes: offset,
            align_bytes: align,
            init_values: None,
        });
        offset += size;
    }
    allocs
}

// ============================================================================
// 1. UtilityOp::EmbedWideInit (ml5_embed_wide_init)
// ============================================================================

/// Builds `BlockKernel` for `UtilityOp::EmbedWideInit`:
/// Looks up BF16 token embeddings and broadcasts each token's embedding into all `num_streams`
/// FP32 residual streams.
///
/// Launch: `grid = [ceil(dim / 256), num_tokens, 1]`, `block = [256, 1, 1]`.
pub(crate) fn build_embed_wide_init(
    name: &str,
    abi: KernelAbi,
    launch: LaunchGeometry,
) -> BlockKernel {
    let body = vec![
        let_u32("row", bid_y()),
        early_return_if(var("row").ge(var("num_tokens"))),
        let_u32("col", bid_x() * bdim_x() + tid_x()),
        lane_pred(
            var("col").lt(var("dim")),
            vec![
                l_let_u32("tok", load_u32("token_ids", var("row").to_u64())),
                l_let_f32(
                    "val",
                    load_bf16(
                        "embed_table",
                        var("tok").to_u64() * var("dim").to_u64() + var("col").to_u64(),
                    ),
                ),
                l_let_u64(
                    "base",
                    var("row").to_u64() * var("num_streams").to_u64() * var("dim").to_u64()
                        + var("col").to_u64(),
                ),
                l_for_u32(
                    "s",
                    u32_lit(0),
                    var("num_streams"),
                    u32_lit(1),
                    vec![l_store_f32(
                        "streams",
                        var("base") + var("s").to_u64() * var("dim").to_u64(),
                        var("val"),
                    )],
                ),
            ],
        ),
    ];
    mk_kernel(name, abi, launch, vec![], body)
}

// ============================================================================
// 2. UtilityOp::QuantActInt8 (qwen4_quantize_int8_rows)
// ============================================================================

/// Builds `BlockKernel` for `UtilityOp::QuantActInt8`:
/// Per-row symmetric INT8 activation quantizer (8 warps per 256-thread CTA, 1 warp per row).
///
/// Launch: `grid = [ceil(rows / 8), 1, 1]`, `block = [256, 1, 1]`.
pub(crate) fn build_quant_act_int8(
    name: &str,
    abi: KernelAbi,
    launch: LaunchGeometry,
) -> BlockKernel {
    let body = vec![
        let_i32("row", bid_x().to_i32() * i32_lit(8) + warp_id().to_i32()),
        let_bool(
            "row_valid",
            var("row").lt(var("rows")).and(var("k").gt(i32_lit(0))),
        ),
        let_f32("amax", f32_lit(0.0)),
        lane_pred(
            var("row_valid"),
            vec![
                l_let_u64("row_base", var("row").to_u64() * var("k").to_u64()),
                l_for(
                    "c",
                    ScalarType::I32,
                    lane_id().to_i32(),
                    var("k"),
                    ForStep::Add(i32_lit(32)),
                    vec![
                        l_let_f32(
                            "av",
                            load_bf16("src", var("row_base") + var("c").to_u64()).abs(),
                        ),
                        l_assign("amax", var("amax").max(var("av"))),
                    ],
                ),
            ],
        ),
        let_f32("amax_w", warp_reduce_max(var("amax"))),
        lane_pred(
            var("row_valid"),
            vec![
                l_let_f32(
                    "scale",
                    select(
                        var("amax_w").gt(f32_lit(0.0)),
                        var("amax_w") / f32_lit(127.0),
                        f32_lit(1.0),
                    ),
                ),
                l_let_f32(
                    "inv",
                    select(
                        var("amax_w").gt(f32_lit(0.0)),
                        f32_lit(127.0) / var("amax_w"),
                        f32_lit(0.0),
                    ),
                ),
                l_when(
                    lane_id().eq_val(u32_lit(0)),
                    vec![l_store_f32("dst_scale", var("row").to_u64(), var("scale"))],
                ),
                l_let_u64("row_base", var("row").to_u64() * var("k").to_u64()),
                l_for(
                    "c",
                    ScalarType::I32,
                    lane_id().to_i32(),
                    var("k"),
                    ForStep::Add(i32_lit(32)),
                    vec![
                        l_let_f32(
                            "qf",
                            (load_bf16("src", var("row_base") + var("c").to_u64()) * var("inv"))
                                .round_even()
                                .max(f32_lit(-127.0))
                                .min(f32_lit(127.0)),
                        ),
                        l_store_global(
                            "dst_q",
                            ScalarType::I8,
                            var("row_base") + var("c").to_u64(),
                            var("qf").to_i32().cast(ScalarType::I8),
                        ),
                    ],
                ),
            ],
        ),
    ];
    mk_kernel(name, abi, launch, vec![], body)
}

// ============================================================================
// 3. UtilityOp::TopkF32I32 (laminar_topk_f32_i32)
// ============================================================================

/// Helper: descending histogram scan on `tid == 0` finding the highest bin where cumulative count
/// reaches `k_cap`. Stores bin in `meta[bin_slot]` and strictly-above count in `meta[cum_slot]`.
fn build_topk_hist_scan_lane(n_bins: u32, init_cum: BlockExpr, bin_var: &str) -> Vec<LaneStmt> {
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
                        (var("cum") + var("c")).ge(var("k_cap")),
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

/// Builds `BlockKernel` for `UtilityOp::TopkF32I32` (`laminar_topk_f32_i32`):
/// Zero-host-sync GPU radix top-K selection (`K <= 512`) over `[n_rows, score_stride]` FP32 scores,
/// sorted ascending by index with `index_offset` and `-1` sentinel padding for non-finite / unused
/// slots. Exact tie-breaking by ascending index.
///
/// Launch: `grid = [n_rows, 1, 1]`, `block = [256, 1, 1]`.
#[expect(
    clippy::too_many_lines,
    reason = "Encodes 3-pass radix top-K selection, deterministic tie-breaking, and 512-element bitonic sort."
)]
pub(crate) fn build_topk_f32_i32(
    name: &str,
    abi: KernelAbi,
    launch: LaunchGeometry,
) -> BlockKernel {
    let shared = pack_shared_allocs(&[
        ("s_hist", ScalarType::U32, 2048),
        ("s_cand_id", ScalarType::U32, 512),
        ("s_tie_cnt", ScalarType::U32, 256),
        ("s_meta", ScalarType::U32, 16),
        ("s_pos", ScalarType::U32, 1),
    ]);

    // 3-pass radix selection when valid_count > k_cap.
    let mut b1_scan = build_topk_hist_scan_lane(2048, u32_lit(0), "b1_sel");
    b1_scan.push(l_store_shared_u32(
        "s_meta",
        u32_lit(0),
        var("b1_sel"),
        AccessScope::SingleThread,
    ));
    b1_scan.push(l_store_shared_u32(
        "s_meta",
        u32_lit(1),
        var("cum"),
        AccessScope::SingleThread,
    ));

    let mut b2_scan = build_topk_hist_scan_lane(
        2048,
        load_shared_u32("s_meta", u32_lit(1), AccessScope::SingleThread),
        "b2_sel",
    );
    b2_scan.push(l_store_shared_u32(
        "s_meta",
        u32_lit(5),
        (var("b1") << u32_lit(11)) | var("b2_sel"),
        AccessScope::SingleThread,
    ));
    b2_scan.push(l_store_shared_u32(
        "s_meta",
        u32_lit(6),
        var("cum"),
        AccessScope::SingleThread,
    ));

    let mut b3_scan = build_topk_hist_scan_lane(
        1024,
        load_shared_u32("s_meta", u32_lit(6), AccessScope::SingleThread),
        "b3_sel",
    );
    b3_scan.push(l_store_shared_u32(
        "s_meta",
        u32_lit(8),
        (var("p2") << u32_lit(10)) | var("b3_sel"),
        AccessScope::SingleThread,
    ));
    b3_scan.push(l_store_shared_u32(
        "s_meta",
        u32_lit(9),
        var("cum"),
        AccessScope::SingleThread,
    ));
    b3_scan.push(l_store_shared_u32(
        "s_pos",
        u32_lit(0),
        u32_lit(0),
        AccessScope::SingleThread,
    ));

    let radix_branch = vec![
        // Pass 1 bucket selection (top 11 bits)
        lane_pred(tid_x().eq_val(u32_lit(0)), b1_scan),
        sync_cta(),
        let_u32(
            "b1",
            load_shared_u32("s_meta", u32_lit(0), AccessScope::CrossWarp),
        ),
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
        // Pass 2 histogram (middle 11 bits)
        lane_for(
            "i",
            ScalarType::U32,
            tid_x(),
            var("len"),
            ForStep::Add(u32_lit(256)),
            vec![
                l_let_f32(
                    "v",
                    load_f32("scores", var("row_score_base") + var("i").to_u64()),
                ),
                l_when(
                    is_finite_f32(var("v")),
                    vec![
                        l_let_u32("key", norm_zero_f32(var("v")).f32_to_ordered_u32()),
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
        // Pass 3 histogram (low 10 bits)
        lane_for(
            "i",
            ScalarType::U32,
            tid_x(),
            var("len"),
            ForStep::Add(u32_lit(256)),
            vec![
                l_let_f32(
                    "v",
                    load_f32("scores", var("row_score_base") + var("i").to_u64()),
                ),
                l_when(
                    is_finite_f32(var("v")),
                    vec![
                        l_let_u32("key", norm_zero_f32(var("v")).f32_to_ordered_u32()),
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
        let_u32("tie_need", var("k_cap") - var("strict_above")),
        let_u32("chunk", (var("len") + u32_lit(255)) >> u32_lit(8)),
        let_u32("lo", tid_x() * var("chunk")),
        let_u32(
            "hi",
            select(
                (var("lo") + var("chunk")).lt(var("len")),
                var("lo") + var("chunk"),
                var("len"),
            ),
        ),
        let_u32("local_ties", u32_lit(0)),
        lane_for(
            "i",
            ScalarType::U32,
            var("lo"),
            var("hi"),
            ForStep::Add(u32_lit(1)),
            vec![
                l_let_f32(
                    "v",
                    load_f32("scores", var("row_score_base") + var("i").to_u64()),
                ),
                l_when(
                    is_finite_f32(var("v")),
                    vec![
                        l_let_u32("key", norm_zero_f32(var("v")).f32_to_ordered_u32()),
                        l_if(
                            var("key").gt(var("kth_key")),
                            vec![
                                l_let_u32("pos", u32_lit(0)),
                                l_atomic_add_shared_u32(
                                    Some("pos"),
                                    "s_pos",
                                    u32_lit(0),
                                    u32_lit(1),
                                ),
                                l_when(
                                    var("pos").lt(var("strict_above")),
                                    vec![l_store_shared_u32(
                                        "s_cand_id",
                                        var("pos"),
                                        var("i"),
                                        AccessScope::DisjointPerLane,
                                    )],
                                ),
                            ],
                            vec![l_when(
                                var("key").eq_val(var("kth_key")),
                                vec![l_add_assign("local_ties", u32_lit(1))],
                            )],
                        ),
                    ],
                ),
            ],
        ),
        store_shared_u32(
            "s_tie_cnt",
            tid_x(),
            var("local_ties"),
            AccessScope::DisjointPerLane,
        ),
        sync_cta(),
        // Prefix sum tie counts into s_hist[0..256] for deterministic ascending-index tie break.
        lane_pred(
            tid_x().eq_val(u32_lit(0)),
            vec![
                l_let_u32("pref", u32_lit(0)),
                l_for_u32(
                    "i",
                    u32_lit(0),
                    u32_lit(256),
                    u32_lit(1),
                    vec![
                        l_let_u32(
                            "c",
                            load_shared_u32("s_tie_cnt", var("i"), AccessScope::SingleThread),
                        ),
                        l_store_shared_u32(
                            "s_hist",
                            var("i"),
                            var("pref"),
                            AccessScope::SingleThread,
                        ),
                        l_add_assign("pref", var("c")),
                    ],
                ),
            ],
        ),
        sync_cta(),
        let_u32(
            "tie_off",
            load_shared_u32("s_hist", tid_x(), AccessScope::DisjointPerLane),
        ),
        lane_pred(
            var("local_ties")
                .gt(u32_lit(0))
                .and(var("tie_off").lt(var("tie_need"))),
            vec![l_for_u32(
                "i",
                var("lo"),
                var("hi"),
                u32_lit(1),
                vec![l_when(
                    var("tie_off").lt(var("tie_need")),
                    vec![
                        l_let_f32(
                            "v",
                            load_f32("scores", var("row_score_base") + var("i").to_u64()),
                        ),
                        l_when(
                            is_finite_f32(var("v")),
                            vec![l_when(
                                norm_zero_f32(var("v"))
                                    .f32_to_ordered_u32()
                                    .eq_val(var("kth_key")),
                                vec![
                                    l_store_shared_u32(
                                        "s_cand_id",
                                        var("strict_above") + var("tie_off"),
                                        var("i"),
                                        AccessScope::DisjointPerLane,
                                    ),
                                    l_add_assign("tie_off", u32_lit(1)),
                                ],
                            )],
                        ),
                    ],
                )],
            )],
        ),
        sync_cta(),
    ];

    let non_empty_branch = vec![
        store_shared_u32(
            "s_cand_id",
            tid_x(),
            u32_lit(0xFFFF_FFFF),
            AccessScope::DisjointPerLane,
        ),
        store_shared_u32(
            "s_cand_id",
            tid_x() + u32_lit(256),
            u32_lit(0xFFFF_FFFF),
            AccessScope::DisjointPerLane,
        ),
        sync_cta(),
        let_u32(
            "keep",
            select(
                var("valid_count").lt(var("k_cap")),
                var("valid_count"),
                var("k_cap"),
            ),
        ),
        uniform_if(
            var("valid_count").le(var("k_cap")),
            vec![
                lane_for(
                    "i",
                    ScalarType::U32,
                    tid_x(),
                    var("len"),
                    ForStep::Add(u32_lit(256)),
                    vec![
                        l_let_f32(
                            "v",
                            load_f32("scores", var("row_score_base") + var("i").to_u64()),
                        ),
                        l_when(
                            is_finite_f32(var("v")),
                            vec![
                                l_let_u32("pos", u32_lit(0)),
                                l_atomic_add_shared_u32(
                                    Some("pos"),
                                    "s_pos",
                                    u32_lit(0),
                                    u32_lit(1),
                                ),
                                l_when(
                                    var("pos").lt(u32_lit(512)),
                                    vec![l_store_shared_u32(
                                        "s_cand_id",
                                        var("pos"),
                                        var("i"),
                                        AccessScope::DisjointPerLane,
                                    )],
                                ),
                            ],
                        ),
                    ],
                ),
                sync_cta(),
            ],
            radix_branch,
        ),
        // 512-element bitonic sort ascending: 256 threads each own a disjoint (ix, iy) pair.
        uniform_for_u32(
            "stage",
            u32_lit(1),
            u32_lit(10),
            u32_lit(1),
            vec![
                let_u32("ks", u32_lit(1) << var("stage")),
                uniform_for_shr(
                    "js",
                    u32_lit(1) << (var("stage") - u32_lit(1)),
                    u32_lit(0),
                    1,
                    vec![
                        lane_pred(
                            bool_lit(true),
                            vec![
                                l_let_u32("blk_id", tid_x() / var("js")),
                                l_let_u32("in_blk", tid_x() % var("js")),
                                l_let_u32(
                                    "ix",
                                    var("blk_id") * (var("js") << u32_lit(1)) + var("in_blk"),
                                ),
                                l_let_u32("iy", var("ix") + var("js")),
                                l_let_u32(
                                    "a",
                                    load_shared_u32(
                                        "s_cand_id",
                                        var("ix"),
                                        AccessScope::DisjointPerLane,
                                    ),
                                ),
                                l_let_u32(
                                    "b",
                                    load_shared_u32(
                                        "s_cand_id",
                                        var("iy"),
                                        AccessScope::DisjointPerLane,
                                    ),
                                ),
                                l_let_bool("asc", (var("ix") & var("ks")).eq_val(u32_lit(0))),
                                l_when(
                                    (var("asc").and(var("a").gt(var("b"))))
                                        .or((!var("asc")).and(var("a").lt(var("b")))),
                                    vec![
                                        l_store_shared_u32(
                                            "s_cand_id",
                                            var("ix"),
                                            var("b"),
                                            AccessScope::DisjointPerLane,
                                        ),
                                        l_store_shared_u32(
                                            "s_cand_id",
                                            var("iy"),
                                            var("a"),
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
        lane_for(
            "j",
            ScalarType::U32,
            tid_x(),
            var("top_k"),
            ForStep::Add(u32_lit(256)),
            vec![l_if(
                var("j").lt(var("keep")),
                vec![l_store_i32(
                    "topk_out",
                    var("row_out_base") + var("j").to_u64(),
                    load_shared_u32("s_cand_id", var("j"), AccessScope::DisjointPerLane).to_i32()
                        + var("index_offset"),
                )],
                vec![l_store_i32(
                    "topk_out",
                    var("row_out_base") + var("j").to_u64(),
                    i32_lit(-1),
                )],
            )],
        ),
    ];

    let body = vec![
        let_u32("row", bid_x()),
        early_return_if(
            var("row")
                .ge(var("n_rows"))
                .or(var("top_k").eq_val(u32_lit(0))),
        ),
        let_u32(
            "k_cap",
            select(var("top_k").le(u32_lit(512)), var("top_k"), u32_lit(512)),
        ),
        let_u64(
            "row_score_base",
            var("row").to_u64() * var("score_stride").to_u64(),
        ),
        let_u64("row_out_base", var("row").to_u64() * var("top_k").to_u64()),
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
        lane_pred(
            tid_x().lt(u32_lit(16)),
            vec![l_store_shared_u32(
                "s_meta",
                tid_x(),
                u32_lit(0),
                AccessScope::DisjointPerLane,
            )],
        ),
        lane_pred(
            tid_x().eq_val(u32_lit(0)),
            vec![l_store_shared_u32(
                "s_pos",
                u32_lit(0),
                u32_lit(0),
                AccessScope::SingleThread,
            )],
        ),
        sync_cta(),
        let_u32("local_valid", u32_lit(0)),
        lane_for(
            "i",
            ScalarType::U32,
            tid_x(),
            var("len"),
            ForStep::Add(u32_lit(256)),
            vec![
                l_let_f32(
                    "v",
                    load_f32("scores", var("row_score_base") + var("i").to_u64()),
                ),
                l_when(
                    is_finite_f32(var("v")),
                    vec![
                        l_add_assign("local_valid", u32_lit(1)),
                        l_let_u32("key", norm_zero_f32(var("v")).f32_to_ordered_u32()),
                        l_atomic_add_shared_u32(
                            None,
                            "s_hist",
                            var("key") >> u32_lit(21),
                            u32_lit(1),
                        ),
                    ],
                ),
            ],
        ),
        store_shared_u32(
            "s_tie_cnt",
            tid_x(),
            var("local_valid"),
            AccessScope::DisjointPerLane,
        ),
        sync_cta(),
        lane_pred(
            tid_x().eq_val(u32_lit(0)),
            vec![
                l_let_u32("tot_v", u32_lit(0)),
                l_for_u32(
                    "i",
                    u32_lit(0),
                    u32_lit(256),
                    u32_lit(1),
                    vec![l_add_assign(
                        "tot_v",
                        load_shared_u32("s_tie_cnt", var("i"), AccessScope::SingleThread),
                    )],
                ),
                l_store_shared_u32(
                    "s_meta",
                    u32_lit(12),
                    var("tot_v"),
                    AccessScope::SingleThread,
                ),
            ],
        ),
        sync_cta(),
        let_u32(
            "valid_count",
            load_shared_u32("s_meta", u32_lit(12), AccessScope::CrossWarp),
        ),
        uniform_if(
            var("valid_count").eq_val(u32_lit(0)),
            vec![lane_for(
                "j",
                ScalarType::U32,
                tid_x(),
                var("top_k"),
                ForStep::Add(u32_lit(256)),
                vec![l_store_i32(
                    "topk_out",
                    var("row_out_base") + var("j").to_u64(),
                    i32_lit(-1),
                )],
            )],
            non_empty_branch,
        ),
    ];

    mk_kernel(name, abi, launch, shared, body)
}

// ============================================================================
// 4. AttentionOp::DsaIndexerScores (ml5_dsa_indexer_scores{,_fp8,_int4})
// ============================================================================

/// Builds `BlockKernel` for `AttentionOp::DsaIndexerScores` across `Bf16`, `Fp8E4m3`, and
/// `Int4G32` key encodings (`4` warps per CTA, `128` threads, `4` indexer heads x `128` dim).
///
/// Launch: `grid = [ceil((start_pos + num_tokens) / 4), num_tokens, 1]`, `block = [128, 1, 1]`.
#[expect(
    clippy::too_many_lines,
    reason = "Handles Bf16, Fp8E4m3, and Int4G32 key dequantization with warp-convergent 4-head ReLU dot product."
)]
pub(crate) fn build_dsa_indexer_scores(
    name: &str,
    abi: KernelAbi,
    launch: LaunchGeometry,
    kv_enc: QuantEncoding,
) -> BlockKernel {
    let k_load_lane: Vec<LaneStmt> = match kv_enc {
        QuantEncoding::Fp8E4m3 => vec![
            l_let_u64(
                "kc_base",
                var("k_pos").to_u64() * u64_lit(128) + lane_id().to_u64() * u64_lit(4),
            ),
            l_let_f32("ks", load_f32("idx_k_s", var("k_pos").to_u64())),
            l_assign("k0", load_e4m3("idx_k_q", var("kc_base")) * var("ks")),
            l_assign(
                "k1",
                load_e4m3("idx_k_q", var("kc_base") + u64_lit(1)) * var("ks"),
            ),
            l_assign(
                "k2",
                load_e4m3("idx_k_q", var("kc_base") + u64_lit(2)) * var("ks"),
            ),
            l_assign(
                "k3",
                load_e4m3("idx_k_q", var("kc_base") + u64_lit(3)) * var("ks"),
            ),
        ],
        QuantEncoding::Int4G32 => vec![
            l_let_u64(
                "kc_base",
                var("k_pos").to_u64() * u64_lit(64) + lane_id().to_u64() * u64_lit(2),
            ),
            l_let_u32("b0", load_u8("idx_k_q", var("kc_base")).to_u32()),
            l_let_u32(
                "b1",
                load_u8("idx_k_q", var("kc_base") + u64_lit(1)).to_u32(),
            ),
            l_let_f32(
                "ks",
                load_f16(
                    "idx_k_s",
                    var("k_pos").to_u64() * u64_lit(4) + (lane_id() >> u32_lit(3)).to_u64(),
                ),
            ),
            l_assign(
                "k0",
                ((var("b0") & u32_lit(0xF)).to_i32() - i32_lit(8)).to_f32() * var("ks"),
            ),
            l_assign(
                "k1",
                (((var("b0") >> u32_lit(4)) & u32_lit(0xF)).to_i32() - i32_lit(8)).to_f32()
                    * var("ks"),
            ),
            l_assign(
                "k2",
                ((var("b1") & u32_lit(0xF)).to_i32() - i32_lit(8)).to_f32() * var("ks"),
            ),
            l_assign(
                "k3",
                (((var("b1") >> u32_lit(4)) & u32_lit(0xF)).to_i32() - i32_lit(8)).to_f32()
                    * var("ks"),
            ),
        ],
        _ => vec![
            l_let_u64(
                "kc_base",
                var("k_pos").to_u64() * u64_lit(128) + lane_id().to_u64() * u64_lit(4),
            ),
            l_assign("k0", load_bf16("idx_k_cache", var("kc_base"))),
            l_assign("k1", load_bf16("idx_k_cache", var("kc_base") + u64_lit(1))),
            l_assign("k2", load_bf16("idx_k_cache", var("kc_base") + u64_lit(2))),
            l_assign("k3", load_bf16("idx_k_cache", var("kc_base") + u64_lit(3))),
        ],
    };

    let body = vec![
        let_u32("row", bid_y()),
        early_return_if(var("row").ge(var("num_tokens"))),
        let_u32("q_pos", var("start_pos") + var("row")),
        let_u32("k_pos", bid_x() * u32_lit(4) + warp_id()),
        let_bool("k_lt_q", var("k_pos").lt(var("q_pos"))),
        let_f32("k0", f32_lit(0.0)),
        let_f32("k1", f32_lit(0.0)),
        let_f32("k2", f32_lit(0.0)),
        let_f32("k3", f32_lit(0.0)),
        lane_pred(var("k_lt_q"), k_load_lane),
        let_u64("qr_base", var("row").to_u64() * u64_lit(512)),
        let_u64(
            "wr_base",
            var("row").to_u64() * var("kw_stride").to_u64() + u64_lit(128),
        ),
        let_f32("total", f32_lit(0.0)),
        uniform_for_u32(
            "h",
            u32_lit(0),
            u32_lit(4),
            u32_lit(1),
            vec![
                let_f32("partial", f32_lit(0.0)),
                lane_pred(
                    var("k_lt_q"),
                    vec![
                        l_let_u64(
                            "qb",
                            var("qr_base")
                                + var("h").to_u64() * u64_lit(128)
                                + lane_id().to_u64() * u64_lit(4),
                        ),
                        l_let_f32("q0", load_bf16("q_idx", var("qb"))),
                        l_let_f32("q1", load_bf16("q_idx", var("qb") + u64_lit(1))),
                        l_let_f32("q2", load_bf16("q_idx", var("qb") + u64_lit(2))),
                        l_let_f32("q3", load_bf16("q_idx", var("qb") + u64_lit(3))),
                        l_let_f32("p", var("q3") * var("k3")),
                        l_fma_assign("p", var("q2"), var("k2")),
                        l_fma_assign("p", var("q1"), var("k1")),
                        l_fma_assign("p", var("q0"), var("k0")),
                        l_assign("partial", var("p")),
                    ],
                ),
                let_f32("dot", warp_reduce_sum(var("partial"))),
                lane_pred(
                    var("k_lt_q"),
                    vec![
                        l_let_f32(
                            "w",
                            load_bf16("kw", var("wr_base") + var("h").to_u64())
                                * var("weights_scale"),
                        ),
                        l_assign(
                            "total",
                            fma(var("w"), var("dot").max(f32_lit(0.0)), var("total")),
                        ),
                    ],
                ),
            ],
        ),
        lane_pred(
            lane_id().eq_val(u32_lit(0)),
            vec![l_if(
                var("k_pos").eq_val(var("q_pos")),
                vec![l_store_f32(
                    "scores",
                    var("row").to_u64() * var("score_stride").to_u64() + var("k_pos").to_u64(),
                    f32_lit(3.402_823e38),
                )],
                vec![l_when(
                    var("k_lt_q"),
                    vec![l_store_f32(
                        "scores",
                        var("row").to_u64() * var("score_stride").to_u64() + var("k_pos").to_u64(),
                        var("total"),
                    )],
                )],
            )],
        ),
    ];

    mk_kernel(name, abi, launch, vec![], body)
}

// ============================================================================
// 5. AttentionOp::DsaIndexerTopk (ml5_dsa_indexer_topk)
// ============================================================================

/// Builds `BlockKernel` for `AttentionOp::DsaIndexerTopk`:
/// 32-step CTA-uniform binary search over order-preserving `u32` score keys + 2-pass atomic
/// scatter (`>` then `==`).
///
/// Launch: `grid = [num_tokens, 1, 1]`, `block = [256, 1, 1]`.
#[expect(
    clippy::too_many_lines,
    reason = "Encodes 32-step CTA-uniform binary search over ordered keys plus 2-pass atomic scatter."
)]
pub(crate) fn build_dsa_indexer_topk(
    name: &str,
    abi: KernelAbi,
    launch: LaunchGeometry,
) -> BlockKernel {
    let shared = pack_shared_allocs(&[
        ("sh_cnt", ScalarType::U32, 256),
        ("out_cursor", ScalarType::U32, 1),
    ]);

    let body = vec![
        let_u32("row", bid_x()),
        early_return_if(var("row").ge(var("num_tokens"))),
        let_u32("n_keys", var("start_pos") + var("row") + u32_lit(1)),
        early_return_if(var("n_keys").le(var("topk"))),
        let_u64(
            "row_score_base",
            var("row").to_u64() * var("score_stride").to_u64(),
        ),
        let_u64("out_base", var("row").to_u64() * var("topk").to_u64()),
        let_u32("lo", u32_lit(0)),
        let_u32("hi", u32_lit(0xFFFF_FFFF)),
        // 32-bit binary search terminates in <= 32 iterations.
        uniform_for_u32(
            "step",
            u32_lit(0),
            u32_lit(32),
            u32_lit(1),
            vec![uniform_when(
                var("lo").lt(var("hi")),
                vec![
                    let_u32(
                        "mid",
                        var("lo") + ((var("hi") - var("lo")) >> u32_lit(1)) + u32_lit(1),
                    ),
                    let_u32("local_c", u32_lit(0)),
                    lane_for(
                        "k",
                        ScalarType::U32,
                        tid_x(),
                        var("n_keys"),
                        ForStep::Add(u32_lit(256)),
                        vec![l_when(
                            load_f32("scores", var("row_score_base") + var("k").to_u64())
                                .f32_to_ordered_u32()
                                .ge(var("mid")),
                            vec![l_add_assign("local_c", u32_lit(1))],
                        )],
                    ),
                    store_shared_u32(
                        "sh_cnt",
                        tid_x(),
                        var("local_c"),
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
                                vec![l_store_shared_u32(
                                    "sh_cnt",
                                    tid_x(),
                                    load_shared_u32(
                                        "sh_cnt",
                                        tid_x(),
                                        AccessScope::DisjointPerLane,
                                    ) + load_shared_u32(
                                        "sh_cnt",
                                        tid_x() + var("stride"),
                                        AccessScope::DisjointPerLane,
                                    ),
                                    AccessScope::DisjointPerLane,
                                )],
                            ),
                            sync_cta(),
                        ],
                    ),
                    let_u32(
                        "total",
                        load_shared_u32("sh_cnt", u32_lit(0), AccessScope::CrossWarp),
                    ),
                    sync_cta(),
                    uniform_if(
                        var("total").ge(var("topk")),
                        vec![assign("lo", var("mid"))],
                        vec![assign("hi", var("mid") - u32_lit(1))],
                    ),
                ],
            )],
        ),
        lane_pred(
            tid_x().eq_val(u32_lit(0)),
            vec![l_store_shared_u32(
                "out_cursor",
                u32_lit(0),
                u32_lit(0),
                AccessScope::SingleThread,
            )],
        ),
        sync_cta(),
        lane_for(
            "k",
            ScalarType::U32,
            tid_x(),
            var("n_keys"),
            ForStep::Add(u32_lit(256)),
            vec![l_when(
                load_f32("scores", var("row_score_base") + var("k").to_u64())
                    .f32_to_ordered_u32()
                    .gt(var("lo")),
                vec![
                    l_let_u32("pos", u32_lit(0)),
                    l_atomic_add_shared_u32(Some("pos"), "out_cursor", u32_lit(0), u32_lit(1)),
                    l_when(
                        var("pos").lt(var("topk")),
                        vec![l_store_u32(
                            "topk_indices",
                            var("out_base") + var("pos").to_u64(),
                            var("k"),
                        )],
                    ),
                ],
            )],
        ),
        sync_cta(),
        lane_for(
            "k",
            ScalarType::U32,
            tid_x(),
            var("n_keys"),
            ForStep::Add(u32_lit(256)),
            vec![l_when(
                load_f32("scores", var("row_score_base") + var("k").to_u64())
                    .f32_to_ordered_u32()
                    .eq_val(var("lo")),
                vec![
                    l_let_u32("pos", u32_lit(0)),
                    l_atomic_add_shared_u32(Some("pos"), "out_cursor", u32_lit(0), u32_lit(1)),
                    l_when(
                        var("pos").lt(var("topk")),
                        vec![l_store_u32(
                            "topk_indices",
                            var("out_base") + var("pos").to_u64(),
                            var("k"),
                        )],
                    ),
                ],
            )],
        ),
    ];

    mk_kernel(name, abi, launch, shared, body)
}

// ============================================================================
// 6. MoeOp::ExpertCsrGroup (laminar_moe_csr_group_u32)
// ============================================================================

/// Builds `BlockKernel` for `MoeOp::ExpertCsrGroup` (`laminar_moe_csr_group_u32`):
/// Single-CTA deterministic GPU unique-expert CSR grouping (`<= 512` experts, skips
/// `>= num_experts` / `u32::MAX` masked slots).
///
/// Launch: `grid = [1, 1, 1]`, `block = [256, 1, 1]`.
#[expect(
    clippy::too_many_lines,
    reason = "Encodes histogram, CSR compaction, deterministic small-slot scatter, and large-slot atomic scatter + insertion sort."
)]
pub(crate) fn build_expert_csr_group(
    name: &str,
    abi: KernelAbi,
    launch: LaunchGeometry,
) -> BlockKernel {
    let shared = pack_shared_allocs(&[
        ("s_counts", ScalarType::U32, 512),
        ("s_offsets", ScalarType::U32, 512),
        ("s_num_unique", ScalarType::U32, 1),
    ]);

    let body = vec![
        let_u32(
            "n_exp",
            select(
                var("num_experts").le(u32_lit(512)),
                var("num_experts"),
                u32_lit(512),
            ),
        ),
        store_shared_u32(
            "s_counts",
            tid_x(),
            u32_lit(0),
            AccessScope::DisjointPerLane,
        ),
        store_shared_u32(
            "s_counts",
            tid_x() + u32_lit(256),
            u32_lit(0),
            AccessScope::DisjointPerLane,
        ),
        sync_cta(),
        lane_for(
            "i",
            ScalarType::U32,
            tid_x(),
            var("total_slots"),
            ForStep::Add(u32_lit(256)),
            vec![
                l_let_u32("e", load_u32("topk_ids", var("i").to_u64())),
                l_when(
                    var("e").lt(var("n_exp")),
                    vec![l_atomic_add_shared_u32(
                        None,
                        "s_counts",
                        var("e"),
                        u32_lit(1),
                    )],
                ),
            ],
        ),
        sync_cta(),
        lane_pred(
            tid_x().eq_val(u32_lit(0)),
            vec![
                l_let_u32("u", u32_lit(0)),
                l_let_u32("off", u32_lit(0)),
                l_for_u32(
                    "e",
                    u32_lit(0),
                    var("n_exp"),
                    u32_lit(1),
                    vec![
                        l_let_u32(
                            "c",
                            load_shared_u32("s_counts", var("e"), AccessScope::SingleThread),
                        ),
                        l_when(
                            var("c").gt(u32_lit(0)),
                            vec![
                                l_store_u32("unique_expert_ids", var("u").to_u64(), var("e")),
                                l_store_u32("csr_offsets", var("u").to_u64(), var("off")),
                                l_store_shared_u32(
                                    "s_offsets",
                                    var("e"),
                                    var("off"),
                                    AccessScope::SingleThread,
                                ),
                                l_add_assign("u", u32_lit(1)),
                                l_add_assign("off", var("c")),
                            ],
                        ),
                    ],
                ),
                l_store_u32("csr_offsets", var("u").to_u64(), var("off")),
                l_store_u32("num_unique_out", u64_lit(0), var("u")),
                l_store_shared_u32(
                    "s_num_unique",
                    u32_lit(0),
                    var("u"),
                    AccessScope::SingleThread,
                ),
            ],
        ),
        sync_cta(),
        uniform_if(
            var("total_slots").le(u32_lit(1024)),
            vec![
                lane_pred(
                    tid_x().eq_val(u32_lit(0)),
                    vec![l_for_u32(
                        "i",
                        u32_lit(0),
                        var("total_slots"),
                        u32_lit(1),
                        vec![
                            l_let_u32("e", load_u32("topk_ids", var("i").to_u64())),
                            l_when(
                                var("e").lt(var("n_exp")),
                                vec![
                                    l_let_u32(
                                        "pos",
                                        load_shared_u32(
                                            "s_offsets",
                                            var("e"),
                                            AccessScope::SingleThread,
                                        ),
                                    ),
                                    l_store_shared_u32(
                                        "s_offsets",
                                        var("e"),
                                        var("pos") + u32_lit(1),
                                        AccessScope::SingleThread,
                                    ),
                                    l_store_u32("sorted_tok_slot", var("pos").to_u64(), var("i")),
                                ],
                            ),
                        ],
                    )],
                ),
                sync_cta(),
            ],
            vec![
                lane_for(
                    "i",
                    ScalarType::U32,
                    tid_x(),
                    var("total_slots"),
                    ForStep::Add(u32_lit(256)),
                    vec![
                        l_let_u32("e", load_u32("topk_ids", var("i").to_u64())),
                        l_when(
                            var("e").lt(var("n_exp")),
                            vec![
                                l_let_u32("pos", u32_lit(0)),
                                l_atomic_add_shared_u32(
                                    Some("pos"),
                                    "s_offsets",
                                    var("e"),
                                    u32_lit(1),
                                ),
                                l_store_u32("sorted_tok_slot", var("pos").to_u64(), var("i")),
                            ],
                        ),
                    ],
                ),
                sync_cta(),
                let_u32(
                    "nu",
                    load_shared_u32("s_num_unique", u32_lit(0), AccessScope::CrossWarp),
                ),
                lane_for(
                    "u",
                    ScalarType::U32,
                    tid_x(),
                    var("nu"),
                    ForStep::Add(u32_lit(256)),
                    vec![
                        l_let_u32("lo", load_u32("csr_offsets", var("u").to_u64())),
                        l_let_u32(
                            "hi",
                            load_u32("csr_offsets", (var("u") + u32_lit(1)).to_u64()),
                        ),
                        l_when(
                            var("hi").gt(var("lo") + u32_lit(1)),
                            vec![l_for_u32(
                                "a",
                                var("lo") + u32_lit(1),
                                var("hi"),
                                u32_lit(1),
                                vec![
                                    l_let_u32(
                                        "key",
                                        load_u32("sorted_tok_slot", var("a").to_u64()),
                                    ),
                                    l_let_u32("b", var("a")),
                                    l_let_bool("done", bool_lit(false)),
                                    l_for_u32(
                                        "st",
                                        u32_lit(0),
                                        var("a") - var("lo"),
                                        u32_lit(1),
                                        vec![l_when(
                                            !var("done"),
                                            vec![
                                                l_let_u32(
                                                    "prev",
                                                    load_u32(
                                                        "sorted_tok_slot",
                                                        (var("b") - u32_lit(1)).to_u64(),
                                                    ),
                                                ),
                                                l_if(
                                                    var("prev").gt(var("key")),
                                                    vec![
                                                        l_store_u32(
                                                            "sorted_tok_slot",
                                                            var("b").to_u64(),
                                                            var("prev"),
                                                        ),
                                                        l_assign("b", var("b") - u32_lit(1)),
                                                    ],
                                                    vec![l_assign("done", bool_lit(true))],
                                                ),
                                            ],
                                        )],
                                    ),
                                    l_store_u32("sorted_tok_slot", var("b").to_u64(), var("key")),
                                ],
                            )],
                        ),
                    ],
                ),
            ],
        ),
    ];

    mk_kernel(name, abi, launch, shared, body)
}

// ============================================================================
// 7. MoeOp::ExpertGroup (qwen4_expert_group)
// ============================================================================

/// Builds `BlockKernel` for `MoeOp::ExpertGroup` (`qwen4_expert_group`):
/// Single-CTA expert histogram, prefix scan, 64-pair tile generation (`tiles[4*t + 0..4] =
/// [expert, start_pos, tile_len, 0]`), and permutation scatter (`perm[dst] = p`).
///
/// Launch: `grid = [1, 1, 1]`, `block = [1024, 1, 1]` (also works cleanly with `256` on WGSL via
/// `bdim_x()` stride).
#[expect(
    clippy::too_many_lines,
    reason = "Encodes expert histogram, prefix scan, 64-pair tile generation, and permute scatter."
)]
pub(crate) fn build_expert_group(
    name: &str,
    abi: KernelAbi,
    launch: LaunchGeometry,
) -> BlockKernel {
    let shared = pack_shared_allocs(&[
        ("s_counts", ScalarType::U32, 1024),
        ("s_write_off", ScalarType::U32, 1024),
        ("s_start_tile", ScalarType::U32, 1024),
    ]);

    let body = vec![
        let_u32(
            "n_exp",
            select(
                var("num_experts").le(i32_lit(0)),
                u32_lit(0),
                select(
                    var("num_experts").le(i32_lit(1024)),
                    var("num_experts").to_u32(),
                    u32_lit(1024),
                ),
            ),
        ),
        let_u32(
            "n_pairs",
            select(
                var("pairs").le(i32_lit(0)),
                u32_lit(0),
                var("pairs").to_u32(),
            ),
        ),
        lane_for(
            "i",
            ScalarType::U32,
            tid_x(),
            u32_lit(1024),
            ForStep::Add(bdim_x()),
            vec![l_store_shared_u32(
                "s_counts",
                var("i"),
                u32_lit(0),
                AccessScope::DisjointPerLane,
            )],
        ),
        sync_cta(),
        lane_for(
            "p",
            ScalarType::U32,
            tid_x(),
            var("n_pairs"),
            ForStep::Add(bdim_x()),
            vec![
                l_let_i32("e", load_i32("topk_ids", var("p").to_u64())),
                l_when(
                    var("e")
                        .ge(i32_lit(0))
                        .and(var("e").to_u32().lt(var("n_exp"))),
                    vec![l_atomic_add_shared_u32(
                        None,
                        "s_counts",
                        var("e").to_u32(),
                        u32_lit(1),
                    )],
                ),
            ],
        ),
        sync_cta(),
        // Exclusive prefix scan for start_pos and start_tile + write group_counts[0..2].
        lane_pred(
            tid_x().eq_val(u32_lit(0)),
            vec![
                l_let_u32("pos_acc", u32_lit(0)),
                l_let_u32("tile_acc", u32_lit(0)),
                l_for_u32(
                    "e",
                    u32_lit(0),
                    var("n_exp"),
                    u32_lit(1),
                    vec![
                        l_let_u32(
                            "cnt",
                            load_shared_u32("s_counts", var("e"), AccessScope::SingleThread),
                        ),
                        l_let_u32("t_cnt", (var("cnt") + u32_lit(63)) >> u32_lit(6)),
                        l_store_shared_u32(
                            "s_write_off",
                            var("e"),
                            var("pos_acc"),
                            AccessScope::SingleThread,
                        ),
                        l_store_shared_u32(
                            "s_start_tile",
                            var("e"),
                            var("tile_acc"),
                            AccessScope::SingleThread,
                        ),
                        l_add_assign("pos_acc", var("cnt")),
                        l_add_assign("tile_acc", var("t_cnt")),
                    ],
                ),
                l_store_i32("group_counts", u64_lit(0), var("tile_acc").to_i32()),
                l_store_i32("group_counts", u64_lit(1), var("pos_acc").to_i32()),
            ],
        ),
        sync_cta(),
        // Generate tile descriptors: tiles[4 * t + 0..4] = {expert, start_pos, tile_len, 0}.
        lane_for(
            "e",
            ScalarType::U32,
            tid_x(),
            var("n_exp"),
            ForStep::Add(bdim_x()),
            vec![
                l_let_u32(
                    "cnt",
                    load_shared_u32("s_counts", var("e"), AccessScope::DisjointPerLane),
                ),
                l_let_u32(
                    "start_pos",
                    load_shared_u32("s_write_off", var("e"), AccessScope::DisjointPerLane),
                ),
                l_let_u32(
                    "start_tile",
                    load_shared_u32("s_start_tile", var("e"), AccessScope::DisjointPerLane),
                ),
                l_let_u32("t_cnt", (var("cnt") + u32_lit(63)) >> u32_lit(6)),
                l_for_u32(
                    "ti",
                    u32_lit(0),
                    var("t_cnt"),
                    u32_lit(1),
                    vec![
                        l_let_u64("tb", (var("start_tile") + var("ti")).to_u64() * u64_lit(4)),
                        l_let_u32("rem", var("cnt") - var("ti") * u32_lit(64)),
                        l_let_u32(
                            "t_len",
                            select(var("rem").lt(u32_lit(64)), var("rem"), u32_lit(64)),
                        ),
                        l_store_i32("tiles", var("tb"), var("e").to_i32()),
                        l_store_i32(
                            "tiles",
                            var("tb") + u64_lit(1),
                            (var("start_pos") + var("ti") * u32_lit(64)).to_i32(),
                        ),
                        l_store_i32("tiles", var("tb") + u64_lit(2), var("t_len").to_i32()),
                        l_store_i32("tiles", var("tb") + u64_lit(3), i32_lit(0)),
                    ],
                ),
            ],
        ),
        sync_cta(),
        // Scatter perm[dst] = p using atomicAdd on s_write_off[e].
        lane_for(
            "p",
            ScalarType::U32,
            tid_x(),
            var("n_pairs"),
            ForStep::Add(bdim_x()),
            vec![
                l_let_i32("e", load_i32("topk_ids", var("p").to_u64())),
                l_when(
                    var("e")
                        .ge(i32_lit(0))
                        .and(var("e").to_u32().lt(var("n_exp"))),
                    vec![
                        l_let_u32("dst", u32_lit(0)),
                        l_atomic_add_shared_u32(
                            Some("dst"),
                            "s_write_off",
                            var("e").to_u32(),
                            u32_lit(1),
                        ),
                        l_store_i32("perm", var("dst").to_u64(), var("p").to_i32()),
                    ],
                ),
            ],
        ),
    ];

    mk_kernel(name, abi, launch, shared, body)
}

#[cfg(test)]
#[path = "lower_to_block_ir_phase4_tests.rs"]
mod tests;
