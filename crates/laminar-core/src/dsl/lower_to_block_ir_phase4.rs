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
        bdim_x, bid_x, f32_lit, i32_lit, l_add_assign, l_assign, l_atomic_add_shared_u32, l_for,
        l_for_u32, l_let_f32, l_let_i32, l_let_u32, l_let_u64, l_store_f32, l_store_global,
        l_store_i32, l_store_shared_u32, l_when, lane_for, lane_id, lane_pred, let_bool, let_f32,
        let_i32, let_u32, load_bf16, load_i32, load_shared_u32, mk_kernel, select, sync_cta, tid_x,
        u32_lit, u64_lit, var, warp_id, warp_reduce_max,
    },
    block_ir::{BlockKernel, ForStep, LaunchGeometry, ScalarType, SharedAlloc},
    memory_model::AccessScope,
};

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

#[cfg(all(
    test,
    feature = "backend-cuda",
    feature = "backend-keel",
    feature = "backend-metal",
    feature = "backend-vulkan",
    feature = "backend-rocm",
    feature = "backend-cpu-cpp",
    feature = "backend-level-zero",
    feature = "backend-wgsl"
))]
#[path = "lower_to_block_ir_phase4_tests.rs"]
mod tests;
