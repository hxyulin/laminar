//! Horizon 3 Universal `BlockIr` Promotions & Launch-Grid Unification:
//!
//! Promotes the remaining canonical dense/quantized Attention, DFlash-2, MoE Expert, and Dense
//! BF16 GEMM descriptor families into 4-pass-verified universal `BlockIr`:
//!
//! 1. **GQA Attention (`AttentionOp::GqaAttn`, `AttentionOp::GqaSplitk` — 6 canonical kernels)**:
//!    - `laminar_gqa_attn_bf16`, `laminar_gqa_attn_bf16_batched`
//!    - `laminar_gqa_attn_bf16_splitk`, `laminar_gqa_attn_bf16_batched_splitk`
//!    - `laminar_gqa_attn_nvfp4_splitk`, `laminar_gqa_attn_nvfp4_splitk_batched`
//!    - Canonical `BlockIr` launch: `grid = [n_q, n_toks | batch, 1 | n_splits]`, `block = [128, 1, 1]`
//!      (4-warp KV-striped online softmax with 2 CTA barriers, zero inner-loop CTA barriers,
//!      matching ROCm, Vulkan, and `laminar-runtime` with zero host grid changes; CUDA Tensor Core
//!      and Metal 4.0 Neural Accelerator fast paths stay cleanly gated in `lower_cuda`/`lower_metal`).
//!
//! 2. **DFlash-2 Hybrid Block Attention (`AttentionOp::DflashBlockAttn` — 1 canonical kernel)**:
//!    - `laminar_dflash_attn_bf16`
//!    - Grid-adaptive via `GridDimX` & `BlockDimX`: supports BOTH canonical `[n_kv, blk_len, 1]` /
//!      `[128, 1, 1]` (CUDA / ROCm) AND `[n_q, blk_len, 1]` / `[32 or 128, 1, 1]` (Metal / Vulkan)
//!      from one verified `BlockKernel` with zero host grid changes; CUDA TC fast path stays gated.
//!
//! 3. **Dense MoE Experts (`MoeOp::ExpertW1Act`, `MoeOp::ExpertGateUp`, `MoeOp::ExpertDownCombine` — 8 canonical kernels)**:
//!    - `laminar_moe_bf16_w1_relu2`, `laminar_moe_nvfp4_w1_relu2`, `laminar_moe_nvfp4_w1_act`,
//!      `laminar_moe_mxfp4_w1_act`
//!    - `laminar_moe_mxfp4_gate_up_swiglu`
//!    - `laminar_moe_bf16_down_combine`, `laminar_moe_nvfp4_w2_combine`, `laminar_moe_mxfp4_w2_combine`
//!    - Canonical `BlockIr` launch:
//!      - `ExpertW1Act`: `[ceil(hidden_dim / 4), topk, num_tokens]`, `block = [128, 1, 1]`
//!      - `ExpertGateUp`: `[ceil(inter_dim / 4), topk, num_tokens]`, `block = [128, 1, 1]`
//!      - `ExpertDownCombine`: `[ceil(latent_dim / 4), num_tokens, 1]`, `block = [128, 1, 1]`
//!
//!      CUDA pipelined `uint4` MXFP4 `ExpertGateUp`/`ExpertDownCombine` fast paths stay gated.
//!
//! 4. **Dense BF16 GEMM (`TiledGemmDesc`: `laminar_gemm_bf16` — 1 canonical kernel)**:
//!    - Backed by Horizon 2's `TileMmaCompute` `build_tiled_gemm_bf16_mma(..., 16, 16, 32, false)`
//!      with `grid = [ceil(n / 16), ceil(m / 16), 1]`, `block = [128, 1, 1]` (replaces Vulkan &
//!      Level Zero naive scalar loops; CUDA TC, ROCm 64x64 WMMA, and Metal `simdgroup_half8x8`
//!      fast paths stay cleanly gated).

use crate::dsl::{
    abi::KernelAbi,
    attention_ir::{AttentionBatchMode, AttentionSpec, OutputGateKind},
    block_dsl::{
        assign, bdim_x, bid_x, bid_y, bid_z, early_return_if, f32_lit, fma, gdim_x,
        grid_stride_for, l_assign, l_fma_assign, l_for_u32, l_for_u32_unroll, l_if, l_let_f32,
        l_let_u32, l_let_u64, l_store_bf16, l_store_f32, l_store_shared_f32, l_when, lane_id,
        lane_pred, let_bool, let_f32, let_u32, let_u64, load_bf16, load_e4m3, load_f32,
        load_shared_f32, load_u8, load_u32, load_ue8m0, mk_kernel, select, sync_cta, tid_x,
        u32_lit, u64_lit, uniform_for_u32, var, warp_id, warp_reduce_sum,
    },
    block_ir::{BlockExpr, BlockKernel, BlockStmt, LaneStmt, LaunchGeometry, ScalarType},
    lower_to_block_ir_horizon2::build_tiled_gemm_bf16_mma,
    lower_to_block_ir_phase4::pack_shared_allocs,
    memory_model::AccessScope,
    moe_ir::{MoeActivation, MoeSpec},
    spec::QuantEncoding,
};

const ATTN_MAX_HEAD_DIM: usize = 512;
const ATTN_MAX_HEAD_DIM_U32: u32 = 512;
const ATTN_NUM_WARPS: usize = 4;

// ============================================================================
// Shared 4-Warp Online-Softmax Attention Helpers
// ============================================================================

/// Packs `[s_q(512), s_o(4*512), s_m(4), s_l(4)]` (10,272 B total — fits CUDA/ROCm/Metal/Vulkan).
fn attn_shared_allocs() -> Vec<crate::dsl::block_ir::SharedAlloc> {
    pack_shared_allocs(&[
        ("s_q", ScalarType::F32, ATTN_MAX_HEAD_DIM),
        ("s_o", ScalarType::F32, ATTN_NUM_WARPS * ATTN_MAX_HEAD_DIM),
        ("s_m", ScalarType::F32, ATTN_NUM_WARPS),
        ("s_l", ScalarType::F32, ATTN_NUM_WARPS),
    ])
}

/// Emits Epoch-0 setup: loads `q[q_base + d]` into `s_q[d]`, zeros `s_o` across the 4 warp
/// slices `[0 .. 4 * head_dim]`, and initializes `s_m[0..4] = -1e30`, `s_l[0..4] = 0.0`,
/// followed by `sync_cta()`.
fn push_attn_init_smem(body: &mut Vec<BlockStmt>, q_base_var: &str) {
    body.push(grid_stride_for(
        "d",
        tid_x(),
        var("head_dim"),
        bdim_x(),
        vec![l_store_shared_f32(
            "s_q",
            var("d"),
            load_bf16("q", var(q_base_var) + var("d").to_u64()),
            AccessScope::DisjointPerLane,
        )],
    ));
    body.push(grid_stride_for(
        "zi",
        tid_x(),
        u32_lit(ATTN_NUM_WARPS as u32) * var("head_dim"),
        bdim_x(),
        vec![
            l_let_u32("zw", var("zi") / var("head_dim")),
            l_let_u32("zd", var("zi") % var("head_dim")),
            l_store_shared_f32(
                "s_o",
                var("zw") * u32_lit(ATTN_MAX_HEAD_DIM_U32) + var("zd"),
                f32_lit(0.0),
                AccessScope::DisjointPerLane,
            ),
        ],
    ));
    body.push(lane_pred(
        tid_x().lt(u32_lit(ATTN_NUM_WARPS as u32)),
        vec![
            l_store_shared_f32("s_m", tid_x(), f32_lit(-1e30), AccessScope::DisjointPerLane),
            l_store_shared_f32("s_l", tid_x(), f32_lit(0.0), AccessScope::DisjointPerLane),
        ],
    ));
    body.push(sync_cta());
}

/// Emits the 4-warp shared-memory merge preamble after warps publish `s_m[warp]` / `s_l[warp]`:
/// computes CTA-uniform `m_tot`, `w0..w3`, and `l_tot`.
fn push_attn_warp_merge_weights(body: &mut Vec<BlockStmt>) {
    body.push(lane_pred(
        lane_id().eq_val(u32_lit(0)).and(warp_id().lt(u32_lit(4))),
        vec![
            l_store_shared_f32("s_m", warp_id(), var("m_run"), AccessScope::DisjointPerLane),
            l_store_shared_f32("s_l", warp_id(), var("l_run"), AccessScope::DisjointPerLane),
        ],
    ));
    body.push(sync_cta());
    for w in 0u32..4 {
        body.push(let_f32(
            format!("sm_{w}"),
            load_shared_f32("s_m", u32_lit(w), AccessScope::CrossWarp),
        ));
        body.push(let_f32(
            format!("sl_{w}"),
            load_shared_f32("s_l", u32_lit(w), AccessScope::CrossWarp),
        ));
    }
    body.push(let_f32("m_tot", f32_lit(-1e30)));
    for w in 0u32..4 {
        body.push(assign(
            "m_tot",
            select(
                var(format!("sl_{w}")).gt(f32_lit(0.0)),
                var("m_tot").max(var(format!("sm_{w}"))),
                var("m_tot"),
            ),
        ));
    }
    for w in 0u32..4 {
        body.push(let_f32(
            format!("mw_{w}"),
            select(
                var(format!("sl_{w}")).gt(f32_lit(0.0)),
                (var(format!("sm_{w}")) - var("m_tot")).exp(),
                f32_lit(0.0),
            ),
        ));
    }
    body.push(let_f32(
        "l_tot",
        fma(
            var("mw_0"),
            var("sl_0"),
            fma(
                var("mw_1"),
                var("sl_1"),
                fma(var("mw_2"), var("sl_2"), var("mw_3") * var("sl_3")),
            ),
        ),
    ));
}

/// Expression combining the 4 warp accumulators `s_o[w * 512 + d]` with weights `mw_0..mw_3`.
fn attn_merged_o_expr(d_var: &str) -> BlockExpr {
    let o0 = load_shared_f32("s_o", var(d_var), AccessScope::CrossWarp);
    let o1 = load_shared_f32(
        "s_o",
        u32_lit(ATTN_MAX_HEAD_DIM_U32) + var(d_var),
        AccessScope::CrossWarp,
    );
    let o2 = load_shared_f32(
        "s_o",
        u32_lit(2 * ATTN_MAX_HEAD_DIM_U32) + var(d_var),
        AccessScope::CrossWarp,
    );
    let o3 = load_shared_f32(
        "s_o",
        u32_lit(3 * ATTN_MAX_HEAD_DIM_U32) + var(d_var),
        AccessScope::CrossWarp,
    );
    fma(
        var("mw_0"),
        o0,
        fma(var("mw_1"), o1, fma(var("mw_2"), o2, var("mw_3") * o3)),
    )
}

/// Builds the FlashAttention-4 online-softmax update statements inside a 4-warp KV-striped
/// `uniform_for_u32`: reduces `dot_v` across the warp, computes `(m_new, need_rescale, alpha, pw)`
/// using FMA-polynomial `fast_exp2` (`LOG2_E * diff`), conditionally rescales `s_o[warp * 512 + d]`
/// ONLY when `m_new > m_run && l_run > 0.0`, accumulates `pw * v`, and advances `l_run` and `m_run`.
fn push_online_softmax_step(
    loop_body: &mut Vec<BlockStmt>,
    t_ok_var: &str,
    v_update_stmts: Vec<LaneStmt>,
) {
    const LOG2_E: f32 = std::f32::consts::LOG2_E;
    loop_body.push(let_f32("dot_sum", warp_reduce_sum(var("dot_v"))));
    loop_body.push(let_f32("sc", var("dot_sum") * var("scale")));
    loop_body.push(let_f32(
        "m_new",
        select(var(t_ok_var), var("m_run").max(var("sc")), var("m_run")),
    ));
    loop_body.push(let_bool(
        "need_rescale",
        var(t_ok_var)
            .and(var("m_new").gt(var("m_run")))
            .and(var("l_run").gt(f32_lit(0.0))),
    ));
    loop_body.push(let_f32(
        "alpha",
        select(
            var("need_rescale"),
            ((var("m_run") - var("m_new")) * f32_lit(LOG2_E)).fast_exp2(),
            f32_lit(1.0),
        ),
    ));
    loop_body.push(let_f32(
        "pw",
        select(
            var(t_ok_var),
            select(
                var("m_new").gt(var("m_run")),
                f32_lit(1.0),
                ((var("sc") - var("m_new")) * f32_lit(LOG2_E)).fast_exp2(),
            ),
            f32_lit(0.0),
        ),
    ));
    // FlashAttention-4 conditional output rescaling: skip O *= alpha whenever m_new <= m_run.
    loop_body.push(lane_pred(
        var("need_rescale"),
        vec![l_for_u32(
            "d",
            lane_id(),
            var("head_dim"),
            u32_lit(32),
            vec![
                l_let_u32("oi", var("w_off") + var("d")),
                l_store_shared_f32(
                    "s_o",
                    var("oi"),
                    load_shared_f32("s_o", var("oi"), AccessScope::DisjointPerLane) * var("alpha"),
                    AccessScope::DisjointPerLane,
                ),
            ],
        )],
    ));
    loop_body.push(lane_pred(var(t_ok_var), v_update_stmts));
    loop_body.push(assign(
        "l_run",
        select(
            var(t_ok_var),
            select(
                var("need_rescale"),
                fma(var("l_run"), var("alpha"), var("pw")),
                var("l_run") + var("pw"),
            ),
            var("l_run"),
        ),
    ));
    loop_body.push(assign("m_run", var("m_new")));
}

// ============================================================================
// 1. AttentionOp::GqaAttn (BF16 SingleSlot & BatchedIndirect) — PROMOTED
// ============================================================================

/// Builds a 4-pass-verified `BlockKernel` for canonical BF16 `AttentionOp::GqaAttn`
/// (`laminar_gqa_attn_bf16` and `laminar_gqa_attn_bf16_batched`).
///
/// Launch: `grid = [n_q, n_toks | batch, 1]`, `block = [128, 1, 1]`.
#[expect(
    clippy::too_many_lines,
    reason = "Encodes 4-warp KV-striped online-softmax BF16 GQA with ring wrap, sliding window, and optional sigmoid output gate."
)]
pub(crate) fn build_gqa_attn_bf16(
    name: &str,
    abi: KernelAbi,
    mut launch: LaunchGeometry,
    spec: &AttentionSpec,
) -> BlockKernel {
    launch.block_dim = [128, 1, 1];
    let is_batched = spec.batch_mode == AttentionBatchMode::BatchedIndirect;
    let count_var = if is_batched { "batch" } else { "n_toks" };
    let pos_expr = if is_batched {
        load_u32("pos_ids", var("tok").to_u64())
    } else {
        var("pos0") + var("tok")
    };
    let slot_base_expr = if is_batched {
        var("tok").to_u64() * var("slot_kv_stride").to_u64()
    } else {
        u64_lit(0)
    };

    let mut body = vec![
        let_u32("qh", bid_x()),
        let_u32("tok", bid_y()),
        early_return_if(var("qh").ge(var("n_q")).or(var("tok").ge(var(count_var)))),
        let_u32("kvh", (var("qh") * var("n_kv")) / var("n_q")),
        let_u32("q_pos", pos_expr),
        let_u32("end_t", var("q_pos") + u32_lit(1)),
        let_u32(
            "start_t",
            select(
                var("window")
                    .gt(u32_lit(0))
                    .and(var("end_t").gt(var("window"))),
                var("end_t") - var("window"),
                u32_lit(0),
            ),
        ),
        let_u64("slot_base", slot_base_expr),
        let_u64(
            "q_base",
            (var("tok").to_u64() * var("n_q").to_u64() + var("qh").to_u64())
                * var("head_dim").to_u64(),
        ),
        let_u32("w_off", warp_id() * u32_lit(ATTN_MAX_HEAD_DIM_U32)),
    ];

    push_attn_init_smem(&mut body, "q_base");

    body.push(let_f32("m_run", f32_lit(-1e30)));
    body.push(let_f32("l_run", f32_lit(0.0)));

    let mut kv_loop = vec![
        let_u32("t_idx", var("base_t") + warp_id()),
        let_bool("t_ok", var("t_idx").lt(var("end_t"))),
        let_u32(
            "kv_pos",
            select(
                var("is_ring")
                    .ne_val(u32_lit(0))
                    .and(var("kv_cap").gt(u32_lit(0))),
                var("t_idx") % var("kv_cap"),
                var("t_idx"),
            ),
        ),
        let_u64(
            "kv_base",
            var("slot_base")
                + (var("kv_pos").to_u64() * var("n_kv").to_u64() + var("kvh").to_u64())
                    * var("head_dim").to_u64(),
        ),
        let_f32("dot_v", f32_lit(0.0)),
        lane_pred(
            var("t_ok"),
            vec![l_for_u32(
                "d",
                lane_id(),
                var("head_dim"),
                u32_lit(32),
                vec![l_fma_assign(
                    "dot_v",
                    load_shared_f32("s_q", var("d"), AccessScope::CrossWarp),
                    load_bf16("kv_k", var("kv_base") + var("d").to_u64()),
                )],
            )],
        ),
    ];
    push_online_softmax_step(
        &mut kv_loop,
        "t_ok",
        vec![l_for_u32(
            "d",
            lane_id(),
            var("head_dim"),
            u32_lit(32),
            vec![
                l_let_u32("oi", var("w_off") + var("d")),
                l_store_shared_f32(
                    "s_o",
                    var("oi"),
                    fma(
                        var("pw"),
                        load_bf16("kv_v", var("kv_base") + var("d").to_u64()),
                        load_shared_f32("s_o", var("oi"), AccessScope::DisjointPerLane),
                    ),
                    AccessScope::DisjointPerLane,
                ),
            ],
        )],
    );
    body.push(uniform_for_u32(
        "base_t",
        var("start_t"),
        var("end_t"),
        u32_lit(ATTN_NUM_WARPS as u32),
        kv_loop,
    ));

    push_attn_warp_merge_weights(&mut body);
    body.push(let_f32(
        "inv_l",
        select(
            var("l_tot").gt(f32_lit(0.0)),
            f32_lit(1.0) / var("l_tot"),
            f32_lit(0.0),
        ),
    ));

    let mut store_elem = vec![l_let_f32("res", attn_merged_o_expr("d") * var("inv_l"))];
    if spec.output_gate == OutputGateKind::SigmoidGate {
        store_elem.push(l_when(
            var("use_gate").ne_val(u32_lit(0)),
            vec![l_assign(
                "res",
                var("res") * load_bf16("gate", var("q_base") + var("d").to_u64()).sigmoid(),
            )],
        ));
    }
    store_elem.push(l_store_bf16(
        "out_y",
        var("q_base") + var("d").to_u64(),
        var("res"),
    ));
    body.push(grid_stride_for(
        "d",
        tid_x(),
        var("head_dim"),
        bdim_x(),
        store_elem,
    ));

    mk_kernel(name, abi, launch, attn_shared_allocs(), body)
}

// ============================================================================
// 2. AttentionOp::GqaSplitk (BF16 & NVFP4, SingleSlot & Batched) — PROMOTED
// ============================================================================

/// Builds a 4-pass-verified `BlockKernel` for canonical Split-K stage-1 `AttentionOp::GqaSplitk`
/// across BF16 and unit-scale NVFP4 KV caches in both single-slot and batched-indirect modes:
/// - `laminar_gqa_attn_bf16_splitk`
/// - `laminar_gqa_attn_bf16_batched_splitk`
/// - `laminar_gqa_attn_nvfp4_splitk`
/// - `laminar_gqa_attn_nvfp4_splitk_batched`
///
/// Launch: `grid = [n_q, n_toks | batch, n_splits]`, `block = [128, 1, 1]`.
#[expect(
    clippy::too_many_lines,
    reason = "Encodes 4-warp Split-K online softmax across BF16 and NVFP4 KV caches in single-slot and batched modes."
)]
pub(crate) fn build_gqa_splitk_bf16_nvfp4(
    name: &str,
    abi: KernelAbi,
    mut launch: LaunchGeometry,
    spec: &AttentionSpec,
) -> BlockKernel {
    launch.block_dim = [128, 1, 1];
    let is_batched = spec.batch_mode == AttentionBatchMode::BatchedIndirect;
    let is_nvfp4 = spec.kv_enc == QuantEncoding::Nvfp4;
    let count_var = if is_batched { "batch" } else { "n_toks" };
    let pos_expr = if is_batched {
        load_u32("pos_ids", var("tok").to_u64())
    } else {
        var("pos0") + var("tok")
    };

    let mut body = vec![
        let_u32("qh", bid_x()),
        let_u32("tok", bid_y()),
        let_u32("sp", bid_z()),
        early_return_if(
            var("qh")
                .ge(var("n_q"))
                .or(var("tok").ge(var(count_var)))
                .or(var("sp").ge(var("n_splits"))),
        ),
        let_u32("kvh", (var("qh") * var("n_kv")) / var("n_q")),
        let_u32("q_pos", pos_expr),
        let_u32("end_t", var("q_pos") + u32_lit(1)),
    ];

    if is_nvfp4 {
        body.push(let_u32("start_t", u32_lit(0)));
        body.push(let_u64(
            "slot_tok_base",
            if is_batched {
                load_u32("slot_tok_offsets", var("tok").to_u64()).to_u64()
            } else {
                u64_lit(0)
            },
        ));
        body.push(let_u32("half_d", var("head_dim") >> u32_lit(1)));
        body.push(let_u32("n_blk16", var("head_dim") >> u32_lit(4)));
    } else {
        body.push(let_u32(
            "start_t",
            select(
                var("window")
                    .gt(u32_lit(0))
                    .and(var("end_t").gt(var("window"))),
                var("end_t") - var("window"),
                u32_lit(0),
            ),
        ));
        body.push(let_u64(
            "slot_base",
            if is_batched {
                var("tok").to_u64() * var("slot_kv_stride").to_u64()
            } else {
                u64_lit(0)
            },
        ));
    }

    body.extend([
        let_u32("span", var("end_t") - var("start_t")),
        let_u32(
            "chunk",
            (var("span") + var("n_splits") - u32_lit(1)) / var("n_splits"),
        ),
        let_u32("s_start", var("start_t") + var("sp") * var("chunk")),
        let_u32("s_end", var("end_t").min(var("s_start") + var("chunk"))),
        let_u64(
            "q_base",
            (var("tok").to_u64() * var("n_q").to_u64() + var("qh").to_u64())
                * var("head_dim").to_u64(),
        ),
        let_u32("w_off", warp_id() * u32_lit(ATTN_MAX_HEAD_DIM_U32)),
    ]);

    push_attn_init_smem(&mut body, "q_base");

    body.push(let_f32("m_run", f32_lit(-1e30)));
    body.push(let_f32("l_run", f32_lit(0.0)));

    let mut kv_loop = vec![
        let_u32("t_idx", var("base_t") + warp_id()),
        let_bool("t_ok", var("t_idx").lt(var("s_end"))),
        let_f32("dot_v", f32_lit(0.0)),
    ];

    if is_nvfp4 {
        kv_loop.push(let_u64(
            "kv_head_idx",
            (var("slot_tok_base") + var("t_idx").to_u64()) * var("n_kv").to_u64()
                + var("kvh").to_u64(),
        ));
        kv_loop.push(let_u64(
            "base_q",
            var("kv_head_idx") * var("half_d").to_u64(),
        ));
        kv_loop.push(let_u64(
            "base_s",
            var("kv_head_idx") * var("n_blk16").to_u64(),
        ));
        kv_loop.push(lane_pred(
            var("t_ok"),
            vec![l_for_u32(
                "d",
                lane_id(),
                var("head_dim"),
                u32_lit(32),
                vec![
                    l_let_f32(
                        "ksc",
                        load_e4m3("kv_k_sc", var("base_s") + (var("d") >> u32_lit(4)).to_u64()),
                    ),
                    l_let_u32(
                        "kpk",
                        load_u8("kv_k_u8", var("base_q") + (var("d") >> u32_lit(1)).to_u64())
                            .to_u32(),
                    ),
                    l_let_u32(
                        "knib",
                        select(
                            (var("d") & u32_lit(1)).eq_val(u32_lit(0)),
                            var("kpk") & u32_lit(0xF),
                            (var("kpk") >> u32_lit(4)) & u32_lit(0xF),
                        ),
                    ),
                    l_fma_assign(
                        "dot_v",
                        load_shared_f32("s_q", var("d"), AccessScope::CrossWarp),
                        var("knib").e2m1_to_f32() * var("ksc"),
                    ),
                ],
            )],
        ));
        push_online_softmax_step(
            &mut kv_loop,
            "t_ok",
            vec![l_for_u32(
                "d",
                lane_id(),
                var("head_dim"),
                u32_lit(32),
                vec![
                    l_let_f32(
                        "vsc",
                        load_e4m3("kv_v_sc", var("base_s") + (var("d") >> u32_lit(4)).to_u64()),
                    ),
                    l_let_u32(
                        "vpk",
                        load_u8("kv_v_u8", var("base_q") + (var("d") >> u32_lit(1)).to_u64())
                            .to_u32(),
                    ),
                    l_let_u32(
                        "vnib",
                        select(
                            (var("d") & u32_lit(1)).eq_val(u32_lit(0)),
                            var("vpk") & u32_lit(0xF),
                            (var("vpk") >> u32_lit(4)) & u32_lit(0xF),
                        ),
                    ),
                    l_let_u32("oi", var("w_off") + var("d")),
                    l_store_shared_f32(
                        "s_o",
                        var("oi"),
                        fma(
                            var("pw"),
                            var("vnib").e2m1_to_f32() * var("vsc"),
                            load_shared_f32("s_o", var("oi"), AccessScope::DisjointPerLane),
                        ),
                        AccessScope::DisjointPerLane,
                    ),
                ],
            )],
        );
    } else {
        kv_loop.push(let_u32(
            "kv_pos",
            select(
                var("is_ring")
                    .ne_val(u32_lit(0))
                    .and(var("kv_cap").gt(u32_lit(0))),
                var("t_idx") % var("kv_cap"),
                var("t_idx"),
            ),
        ));
        kv_loop.push(let_u64(
            "kv_base",
            var("slot_base")
                + (var("kv_pos").to_u64() * var("n_kv").to_u64() + var("kvh").to_u64())
                    * var("head_dim").to_u64(),
        ));
        kv_loop.push(lane_pred(
            var("t_ok"),
            vec![l_for_u32(
                "d",
                lane_id(),
                var("head_dim"),
                u32_lit(32),
                vec![l_fma_assign(
                    "dot_v",
                    load_shared_f32("s_q", var("d"), AccessScope::CrossWarp),
                    load_bf16("kv_k", var("kv_base") + var("d").to_u64()),
                )],
            )],
        ));
        push_online_softmax_step(
            &mut kv_loop,
            "t_ok",
            vec![l_for_u32(
                "d",
                lane_id(),
                var("head_dim"),
                u32_lit(32),
                vec![
                    l_let_u32("oi", var("w_off") + var("d")),
                    l_store_shared_f32(
                        "s_o",
                        var("oi"),
                        fma(
                            var("pw"),
                            load_bf16("kv_v", var("kv_base") + var("d").to_u64()),
                            load_shared_f32("s_o", var("oi"), AccessScope::DisjointPerLane),
                        ),
                        AccessScope::DisjointPerLane,
                    ),
                ],
            )],
        );
    }

    body.push(uniform_for_u32(
        "base_t",
        var("s_start"),
        var("s_end"),
        u32_lit(ATTN_NUM_WARPS as u32),
        kv_loop,
    ));

    push_attn_warp_merge_weights(&mut body);

    body.push(let_u64(
        "part_idx",
        (var("tok").to_u64() * var("n_q").to_u64() + var("qh").to_u64()) * var("n_splits").to_u64()
            + var("sp").to_u64(),
    ));
    body.push(lane_pred(
        tid_x().eq_val(u32_lit(0)),
        vec![
            l_store_f32(
                "part_ml",
                var("part_idx") * u64_lit(2),
                select(var("l_tot").gt(f32_lit(0.0)), var("m_tot"), f32_lit(-1e30)),
            ),
            l_store_f32(
                "part_ml",
                var("part_idx") * u64_lit(2) + u64_lit(1),
                var("l_tot"),
            ),
        ],
    ));
    body.push(grid_stride_for(
        "d",
        tid_x(),
        var("head_dim"),
        bdim_x(),
        vec![l_store_f32(
            "part_o",
            var("part_idx") * var("head_dim").to_u64() + var("d").to_u64(),
            attn_merged_o_expr("d"),
        )],
    ));

    mk_kernel(name, abi, launch, attn_shared_allocs(), body)
}

// ============================================================================
// 3. AttentionOp::DflashBlockAttn (`laminar_dflash_attn_bf16`) — PROMOTED
// ============================================================================

/// Builds a grid-adaptive 4-pass-verified `BlockKernel` for `laminar_dflash_attn_bf16`
/// (hybrid context-SWA ring + bidirectional draft-block GQA attention).
///
/// Adapts dynamically via `GridDimX` & `BlockDimX` so one verified kernel works identically
/// across EVERY existing host launch grid with zero host changes:
/// - Canonical `[n_kv, blk_len, 1]`, `[128, 1, 1]` (CUDA / ROCm)
/// - Per-query-head `[n_q, blk_len, 1]`, `[128, 1, 1]` (Vulkan) or `[32, 1, 1]` (Metal)
#[expect(
    clippy::too_many_lines,
    reason = "Encodes grid-adaptive DFlash-2 hybrid context-SWA + bidirectional block GQA attention."
)]
pub(crate) fn build_dflash_block_attn(
    name: &str,
    abi: KernelAbi,
    mut launch: LaunchGeometry,
) -> BlockKernel {
    launch.block_dim = [128, 1, 1];

    let mut qh_loop = vec![let_u64(
        "q_base",
        (var("t").to_u64() * var("n_q").to_u64() + var("qh").to_u64()) * var("head_dim").to_u64(),
    )];
    push_attn_init_smem(&mut qh_loop, "q_base");

    qh_loop.push(let_f32("m_run", f32_lit(-1e30)));
    qh_loop.push(let_f32("l_run", f32_lit(0.0)));

    let mut kv_loop = vec![
        let_u32("v_idx", var("base_v") + warp_id()),
        let_bool("v_ok", var("v_idx").lt(var("total_len"))),
        let_bool("in_ctx", var("v_idx").lt(var("ctx_cnt"))),
        let_u32(
            "ctx_slot",
            select(
                var("kv_cap").gt(u32_lit(0)),
                (var("ctx_start") + var("v_idx")) % var("kv_cap"),
                var("ctx_start") + var("v_idx"),
            ),
        ),
        let_u32(
            "slot",
            select(
                var("in_ctx"),
                var("ctx_slot"),
                select(
                    var("v_idx").ge(var("ctx_cnt")),
                    var("v_idx") - var("ctx_cnt"),
                    u32_lit(0),
                ),
            ),
        ),
        let_u64(
            "kv_base",
            (var("slot").to_u64() * var("n_kv").to_u64() + var("kvh").to_u64())
                * var("head_dim").to_u64(),
        ),
        let_f32("dot_v", f32_lit(0.0)),
        lane_pred(
            var("v_ok"),
            vec![l_for_u32(
                "d",
                lane_id(),
                var("head_dim"),
                u32_lit(32),
                vec![
                    l_let_f32("kv_val", f32_lit(0.0)),
                    l_if(
                        var("in_ctx"),
                        vec![l_assign(
                            "kv_val",
                            load_bf16("kv_k", var("kv_base") + var("d").to_u64()),
                        )],
                        vec![l_assign(
                            "kv_val",
                            load_bf16("k_blk", var("kv_base") + var("d").to_u64()),
                        )],
                    ),
                    l_fma_assign(
                        "dot_v",
                        load_shared_f32("s_q", var("d"), AccessScope::CrossWarp),
                        var("kv_val"),
                    ),
                ],
            )],
        ),
    ];
    push_online_softmax_step(
        &mut kv_loop,
        "v_ok",
        vec![l_for_u32(
            "d",
            lane_id(),
            var("head_dim"),
            u32_lit(32),
            vec![
                l_let_f32("vv_val", f32_lit(0.0)),
                l_if(
                    var("in_ctx"),
                    vec![l_assign(
                        "vv_val",
                        load_bf16("kv_v", var("kv_base") + var("d").to_u64()),
                    )],
                    vec![l_assign(
                        "vv_val",
                        load_bf16("v_blk", var("kv_base") + var("d").to_u64()),
                    )],
                ),
                l_let_u32("oi", var("w_off") + var("d")),
                l_store_shared_f32(
                    "s_o",
                    var("oi"),
                    fma(
                        var("pw"),
                        var("vv_val"),
                        load_shared_f32("s_o", var("oi"), AccessScope::DisjointPerLane),
                    ),
                    AccessScope::DisjointPerLane,
                ),
            ],
        )],
    );
    qh_loop.push(uniform_for_u32(
        "base_v",
        u32_lit(0),
        var("total_len"),
        var("n_warps"),
        kv_loop,
    ));

    push_attn_warp_merge_weights(&mut qh_loop);
    qh_loop.push(let_f32(
        "inv_l",
        select(
            var("l_tot").gt(f32_lit(0.0)),
            f32_lit(1.0) / var("l_tot"),
            f32_lit(0.0),
        ),
    ));
    qh_loop.push(grid_stride_for(
        "d",
        tid_x(),
        var("head_dim"),
        bdim_x(),
        vec![l_store_bf16(
            "out_y",
            var("q_base") + var("d").to_u64(),
            attn_merged_o_expr("d") * var("inv_l"),
        )],
    ));
    // Barrier before next query head reuses shared s_q/s_o/s_m/s_l.
    qh_loop.push(sync_cta());

    let body = vec![
        let_u32("bx", bid_x()),
        let_u32("t", bid_y()),
        let_u32("gqa", var("n_q") / var("n_kv")),
        let_bool(
            "per_qh",
            var("gqa").gt(u32_lit(1)).and(gdim_x().ge(var("n_q"))),
        ),
        let_u32("max_bx", select(var("per_qh"), var("n_q"), var("n_kv"))),
        early_return_if(var("bx").ge(var("max_bx")).or(var("t").ge(var("blk_len")))),
        let_u32(
            "kvh",
            select(var("per_qh"), var("bx") / var("gqa"), var("bx")),
        ),
        let_u32(
            "qh_start",
            select(var("per_qh"), var("bx"), var("kvh") * var("gqa")),
        ),
        let_u32(
            "qh_end",
            select(
                var("per_qh"),
                var("bx") + u32_lit(1),
                var("qh_start") + var("gqa"),
            ),
        ),
        let_u32("raw_warps", bdim_x() >> u32_lit(5)),
        let_u32(
            "n_warps",
            select(
                var("raw_warps").gt(u32_lit(0)),
                var("raw_warps"),
                u32_lit(1),
            ),
        ),
        let_u32("q_pos", var("ctx_len") + var("t")),
        let_u32(
            "ctx_start",
            select(
                var("window")
                    .gt(u32_lit(0))
                    .and((var("q_pos") + u32_lit(1)).gt(var("window"))),
                var("q_pos") + u32_lit(1) - var("window"),
                u32_lit(0),
            ),
        ),
        let_u32(
            "ctx_cnt",
            select(
                var("ctx_len").gt(var("ctx_start")),
                var("ctx_len") - var("ctx_start"),
                u32_lit(0),
            ),
        ),
        let_u32("total_len", var("ctx_cnt") + var("blk_len")),
        let_u32("w_off", warp_id() * u32_lit(ATTN_MAX_HEAD_DIM_U32)),
        uniform_for_u32("qh", var("qh_start"), var("qh_end"), u32_lit(1), qh_loop),
    ];

    mk_kernel(name, abi, launch, attn_shared_allocs(), body)
}

// ============================================================================
// 4. Dense MoE Expert Builders (Bf16, Nvfp4, Mxfp4) — PROMOTED
// ============================================================================

/// Appends an unrolled 32-element OCP MXFP4 (`e2m1` packed nibbles x `bf16` activations) sub-dot
/// accumulating into `sub_var` for block `b_var` (16 packed bytes -> 32 activations).
fn push_mxfp4_block32_dot(
    stmts: &mut Vec<LaneStmt>,
    sub_var: &str,
    x_buf: &str,
    x_base_expr: BlockExpr,
    wq_buf: &str,
    wq_base_expr: BlockExpr,
    b_var: &str,
) {
    stmts.push(l_let_f32(sub_var, f32_lit(0.0)));
    stmts.push(l_let_u64(
        format!("{sub_var}_xb"),
        x_base_expr + (var(b_var).to_u64() << u64_lit(5)),
    ));
    stmts.push(l_let_u64(
        format!("{sub_var}_qb"),
        wq_base_expr + (var(b_var).to_u64() << u64_lit(4)),
    ));
    stmts.push(l_for_u32_unroll(
        format!("{sub_var}_j"),
        u32_lit(0),
        u32_lit(16),
        u32_lit(1),
        16,
        vec![
            l_let_u32(
                format!("{sub_var}_pk"),
                load_u8(
                    wq_buf,
                    var(format!("{sub_var}_qb")) + var(format!("{sub_var}_j")).to_u64(),
                )
                .to_u32(),
            ),
            l_let_u64(
                format!("{sub_var}_xi"),
                var(format!("{sub_var}_xb")) + (var(format!("{sub_var}_j")).to_u64() << u64_lit(1)),
            ),
            l_fma_assign(
                sub_var,
                (var(format!("{sub_var}_pk")) & u32_lit(0xF)).e2m1_to_f32(),
                load_bf16(x_buf, var(format!("{sub_var}_xi"))),
            ),
            l_fma_assign(
                sub_var,
                ((var(format!("{sub_var}_pk")) >> u32_lit(4)) & u32_lit(0xF)).e2m1_to_f32(),
                load_bf16(x_buf, var(format!("{sub_var}_xi")) + u64_lit(1)),
            ),
        ],
    ));
}

/// Builds a 4-pass-verified `BlockKernel` for dense OCP MXFP4 `MoeOp::ExpertGateUp`
/// (`laminar_moe_mxfp4_gate_up_swiglu`).
///
/// Launch: `grid = [ceil(inter_dim / 4), topk, num_tokens]`, `block = [128, 1, 1]`.
#[expect(
    clippy::too_many_lines,
    reason = "Encodes dense OCP MXFP4 dual Gate+Up block-32 E2M1/UE8M0 dot product with optional SwiGLU clamp."
)]
pub(crate) fn build_moe_expert_gate_up_mxfp4(
    name: &str,
    abi: KernelAbi,
    mut launch: LaunchGeometry,
    spec: &MoeSpec,
) -> BlockKernel {
    launch.block_dim = [128, 1, 1];
    let accum_body: Vec<LaneStmt> = vec![
        l_let_u64(
            "slot_idx",
            var("row").to_u64() * var("topk").to_u64() + var("slot").to_u64(),
        ),
        l_let_u32("expert_id", load_u32("topk_ids", var("slot_idx"))),
        l_let_u64(
            "erow",
            var("expert_id").to_u64() * var("inter_dim").to_u64() + var("out_n").to_u64(),
        ),
        l_let_u64("x_base", var("row").to_u64() * var("hidden_dim").to_u64()),
        l_let_u32("n_blk", var("hidden_dim") >> u32_lit(5)),
        l_let_u64(
            "wq_base",
            var("erow") * (var("hidden_dim") >> u32_lit(1)).to_u64(),
        ),
        l_let_u64("ws_base", var("erow") * var("n_blk").to_u64()),
        l_for_u32(
            "b",
            var("lane"),
            var("n_blk"),
            u32_lit(32),
            vec![
                l_let_f32(
                    "scg",
                    load_ue8m0("w_gate_s", var("ws_base") + var("b").to_u64()),
                ),
                l_let_f32(
                    "scu",
                    load_ue8m0("w_up_s", var("ws_base") + var("b").to_u64()),
                ),
                l_let_f32("sub_g", f32_lit(0.0)),
                l_let_f32("sub_u", f32_lit(0.0)),
                l_let_u64("xb", var("x_base") + (var("b").to_u64() << u64_lit(5))),
                l_let_u64("qb", var("wq_base") + (var("b").to_u64() << u64_lit(4))),
                l_for_u32_unroll(
                    "j",
                    u32_lit(0),
                    u32_lit(16),
                    u32_lit(1),
                    16,
                    vec![
                        l_let_u64("xi", var("xb") + (var("j").to_u64() << u64_lit(1))),
                        l_let_f32("xv0", load_bf16("x", var("xi"))),
                        l_let_f32("xv1", load_bf16("x", var("xi") + u64_lit(1))),
                        l_let_u32(
                            "bg",
                            load_u8("w_gate_q", var("qb") + var("j").to_u64()).to_u32(),
                        ),
                        l_let_u32(
                            "bu",
                            load_u8("w_up_q", var("qb") + var("j").to_u64()).to_u32(),
                        ),
                        l_fma_assign(
                            "sub_g",
                            (var("bg") & u32_lit(0xF)).e2m1_to_f32(),
                            var("xv0"),
                        ),
                        l_fma_assign(
                            "sub_g",
                            ((var("bg") >> u32_lit(4)) & u32_lit(0xF)).e2m1_to_f32(),
                            var("xv1"),
                        ),
                        l_fma_assign(
                            "sub_u",
                            (var("bu") & u32_lit(0xF)).e2m1_to_f32(),
                            var("xv0"),
                        ),
                        l_fma_assign(
                            "sub_u",
                            ((var("bu") >> u32_lit(4)) & u32_lit(0xF)).e2m1_to_f32(),
                            var("xv1"),
                        ),
                    ],
                ),
                l_fma_assign("acc_g", var("sub_g"), var("scg")),
                l_fma_assign("acc_u", var("sub_u"), var("scu")),
            ],
        ),
    ];

    let mut store_body: Vec<LaneStmt> = vec![l_let_u64(
        "slot_idx",
        var("row").to_u64() * var("topk").to_u64() + var("slot").to_u64(),
    )];
    if spec.activation == MoeActivation::ClampedSwiGlu {
        store_body.push(l_when(
            var("swiglu_limit").gt(f32_lit(0.0)),
            vec![
                l_assign("acc_g", var("acc_g").min(var("swiglu_limit"))),
                l_assign(
                    "acc_u",
                    var("acc_u").clamp(-var("swiglu_limit"), var("swiglu_limit")),
                ),
            ],
        ));
    }
    store_body.push(l_store_bf16(
        "expert_hidden",
        var("slot_idx") * var("inter_dim").to_u64() + var("out_n").to_u64(),
        var("acc_g").silu() * var("acc_u"),
    ));

    let body = vec![
        let_u32("slot", bid_y()),
        let_u32("row", bid_z()),
        early_return_if(
            var("slot")
                .ge(var("topk"))
                .or(var("row").ge(var("num_tokens"))),
        ),
        let_u32("lane", lane_id()),
        let_u32("out_n", bid_x() * u32_lit(4) + warp_id()),
        let_bool("in_bounds", var("out_n").lt(var("inter_dim"))),
        let_f32("acc_g", f32_lit(0.0)),
        let_f32("acc_u", f32_lit(0.0)),
        lane_pred(var("in_bounds"), accum_body),
        assign("acc_g", warp_reduce_sum(var("acc_g"))),
        assign("acc_u", warp_reduce_sum(var("acc_u"))),
        lane_pred(
            var("in_bounds").and(var("lane").eq_val(u32_lit(0))),
            store_body,
        ),
    ];

    mk_kernel(name, abi, launch, Vec::new(), body)
}

/// Builds a 4-pass-verified `BlockKernel` for dense OCP MXFP4 `MoeOp::ExpertDownCombine`
/// (`laminar_moe_mxfp4_w2_combine`).
///
/// Launch: `grid = [ceil(latent_dim / 4), num_tokens, 1]`, `block = [128, 1, 1]`.
pub(crate) fn build_moe_expert_down_combine_mxfp4(
    name: &str,
    abi: KernelAbi,
    mut launch: LaunchGeometry,
) -> BlockKernel {
    launch.block_dim = [128, 1, 1];
    let mut blk_body = vec![l_let_f32(
        "sc",
        load_ue8m0("w2_s", var("ws_base") + var("b").to_u64()),
    )];
    push_mxfp4_block32_dot(
        &mut blk_body,
        "sub",
        "expert_hidden",
        var("h_base"),
        "w2_q",
        var("wq_base"),
        "b",
    );
    blk_body.push(l_fma_assign("acc", var("sub"), var("sc")));

    let slot_lane_body: Vec<LaneStmt> = vec![
        l_let_u64(
            "slot_idx",
            var("row").to_u64() * var("topk").to_u64() + var("slot").to_u64(),
        ),
        l_let_u32("expert_id", load_u32("topk_ids", var("slot_idx"))),
        l_let_u64(
            "erow",
            var("expert_id").to_u64() * var("latent_dim").to_u64() + var("out_d").to_u64(),
        ),
        l_let_u64("h_base", var("slot_idx") * var("hidden_dim").to_u64()),
        l_let_u32("n_blk", var("hidden_dim") >> u32_lit(5)),
        l_let_u64(
            "wq_base",
            var("erow") * (var("hidden_dim") >> u32_lit(1)).to_u64(),
        ),
        l_let_u64("ws_base", var("erow") * var("n_blk").to_u64()),
        l_for_u32("b", var("lane"), var("n_blk"), u32_lit(32), blk_body),
    ];

    let wt_combine: Vec<LaneStmt> = vec![
        l_let_u64(
            "slot_idx",
            var("row").to_u64() * var("topk").to_u64() + var("slot").to_u64(),
        ),
        l_fma_assign("tot", var("acc"), load_f32("topk_weights", var("slot_idx"))),
    ];

    let body = vec![
        let_u32("row", bid_y()),
        early_return_if(var("row").ge(var("num_tokens"))),
        let_u32("lane", lane_id()),
        let_u32("out_d", bid_x() * u32_lit(4) + warp_id()),
        let_bool("in_bounds", var("out_d").lt(var("latent_dim"))),
        let_f32("tot", f32_lit(0.0)),
        uniform_for_u32(
            "slot",
            u32_lit(0),
            var("topk"),
            u32_lit(1),
            vec![
                let_f32("acc", f32_lit(0.0)),
                lane_pred(var("in_bounds"), slot_lane_body),
                assign("acc", warp_reduce_sum(var("acc"))),
                lane_pred(var("in_bounds"), wt_combine),
            ],
        ),
        lane_pred(
            var("in_bounds").and(var("lane").eq_val(u32_lit(0))),
            vec![l_store_bf16(
                "latent_out",
                var("row").to_u64() * var("latent_dim").to_u64() + var("out_d").to_u64(),
                var("tot"),
            )],
        ),
    ];

    mk_kernel(name, abi, launch, Vec::new(), body)
}

// ============================================================================
// 5. Dense BF16 GEMM (`laminar_gemm_bf16`) — PROMOTED
// ============================================================================

/// Builds a 4-pass-verified universal `TileMmaCompute` `BlockKernel` for canonical
/// `laminar_gemm_bf16` (`16x16x32` shared-memory tiled GEMM).
///
/// Launch: `grid = [ceil(n / 16), ceil(m / 16), 1]`, `block = [128, 1, 1]`.
pub(crate) fn build_gemm_bf16_u32(
    name: &str,
    abi: KernelAbi,
    mut launch: LaunchGeometry,
) -> BlockKernel {
    launch.block_dim = [128, 1, 1];
    build_tiled_gemm_bf16_mma(name, abi, launch, 16, 16, 32, false)
}

/// Emits a subgroup-size-agnostic 128-lane tree reduction within each half of a 256-thread CTA
/// (`sub_row = tid_x >> 7`, `sub_lane = tid_x & 127`). Result for `sub_row` is stored at
/// `shared_name[sub_row * 128]`. Works identically on Wave8/16/32/64 (NVIDIA, AMD RADV, Intel, CPU).
fn push_half_cta_sum_reduce(
    body: &mut Vec<BlockStmt>,
    shared_name: &'static str,
    acc_var: &'static str,
) {
    let tid = tid_x();
    body.push(lane_pred(
        tid.clone().lt(u32_lit(256)),
        vec![l_store_shared_f32(
            shared_name,
            tid.clone(),
            var(acc_var),
            AccessScope::DisjointPerLane,
        )],
    ));
    body.push(sync_cta());
    for stride in [64u32, 32, 16, 8, 4, 2, 1] {
        body.push(lane_pred(
            var("sub_lane").lt(u32_lit(stride)),
            vec![l_assign(
                acc_var,
                load_shared_f32(shared_name, tid.clone(), AccessScope::CrossWarp)
                    + load_shared_f32(
                        shared_name,
                        tid.clone() + u32_lit(stride),
                        AccessScope::CrossWarp,
                    ),
            )],
        ));
        body.push(sync_cta());
        body.push(lane_pred(
            var("sub_lane").lt(u32_lit(stride)),
            vec![l_store_shared_f32(
                shared_name,
                tid.clone(),
                var(acc_var),
                AccessScope::DisjointPerLane,
            )],
        ));
        body.push(sync_cta());
    }
}

/// Builds a 4-pass-verified universal `BlockKernel` for canonical `laminar_gemv_bf16` and
/// `laminar_lm_head_bf16_f32` (subgroup-size-agnostic cooperative 2 rows/CTA, 128 threads/row).
///
/// Launch: `grid = [ceil(n / 2), m, 1]`, `block = [256, 1, 1]`.
pub(crate) fn build_gemv_bf16_u32(
    name: &str,
    abi: KernelAbi,
    mut launch: LaunchGeometry,
    is_lm_head: bool,
) -> BlockKernel {
    launch.block_dim = [256, 1, 1];
    let shared = pack_shared_allocs(&[("s_red", ScalarType::F32, 256)]);
    let row_m = bid_y();
    let tid = tid_x();
    let sub_row = var("sub_row");
    let sub_lane = var("sub_lane");
    let row = var("row");
    let x_base = var("x_base");
    let w_base = var("w_base");
    let c = var("c");
    let out_idx = var("out_idx");
    let tot = var("tot");

    let store_stmts = if is_lm_head {
        let v = var("v");
        let sc = var("softcap");
        let sc_v = select(
            sc.clone().gt(f32_lit(0.0)),
            sc.clone() * (v.clone() / sc).tanh(),
            v.clone(),
        );
        vec![
            l_let_f32("v", tot * var("out_mul")),
            l_store_f32("y", out_idx, sc_v),
        ]
    } else {
        vec![l_store_bf16("y", out_idx, tot)]
    };

    let mut body = vec![
        early_return_if(row_m.clone().ge(var("m"))),
        let_u32("sub_row", tid.clone() >> u32_lit(7)),
        let_u32("sub_lane", tid.clone() & u32_lit(127)),
        let_u32("row", bid_x() * u32_lit(2) + sub_row.clone()),
        let_f32("acc", f32_lit(0.0)),
        lane_pred(
            row.clone().lt(var("n")),
            vec![
                l_let_u64("x_base", row_m.clone().to_u64() * var("k").to_u64()),
                l_let_u64("w_base", row.clone().to_u64() * var("k").to_u64()),
                l_for_u32(
                    "c",
                    sub_lane.clone(),
                    var("k"),
                    u32_lit(128),
                    vec![l_fma_assign(
                        "acc",
                        load_bf16("w", w_base + c.clone().to_u64()),
                        load_bf16("x", x_base + c.to_u64()),
                    )],
                ),
            ],
        ),
    ];
    push_half_cta_sum_reduce(&mut body, "s_red", "acc");
    body.push(lane_pred(
        sub_lane.eq_val(u32_lit(0)).and(row.clone().lt(var("n"))),
        {
            let mut stmts = vec![
                l_let_f32(
                    "tot",
                    load_shared_f32("s_red", sub_row * u32_lit(128), AccessScope::CrossWarp),
                ),
                l_let_u64("out_idx", row_m.to_u64() * var("n").to_u64() + row.to_u64()),
            ];
            stmts.extend(store_stmts);
            stmts
        },
    ));

    mk_kernel(name, abi, launch, shared, body)
}

/// Builds `BlockKernel` for `laminar_gemv_bf16_dual_act` (subgroup-size-agnostic cooperative
/// 2-row/CTA fused gate + up + SwiGLU/GeGLU GEMV, `act_kind == 0` -> SwiGLU, `!= 0` -> GeGLU).
///
/// Launch: `grid = [ceil(n / 2), m, 1]`, `block = [256, 1, 1]`.
pub(crate) fn build_gemv_bf16_dual_act_u32(
    name: &str,
    abi: KernelAbi,
    mut launch: LaunchGeometry,
) -> BlockKernel {
    launch.block_dim = [256, 1, 1];
    let shared =
        pack_shared_allocs(&[("s_g", ScalarType::F32, 256), ("s_u", ScalarType::F32, 256)]);
    let row_m = bid_y();
    let tid = tid_x();
    let sub_row = var("sub_row");
    let sub_lane = var("sub_lane");
    let row = var("row");
    let x_base = var("x_base");
    let w_base = var("w_base");
    let c = var("c");
    let g = var("g");
    let u = var("u");
    let silu_g = g.clone() / (f32_lit(1.0) + (f32_lit(0.0) - g.clone()).exp());
    let gelu_inner =
        f32_lit(0.797_884_6) * (g.clone() + f32_lit(0.044_715) * g.clone() * g.clone() * g.clone());
    let gelu_g = f32_lit(0.5) * g.clone() * (f32_lit(1.0) + gelu_inner.tanh());
    let act_g = select(var("act_kind").eq_val(u32_lit(0)), silu_g, gelu_g);

    let mut body = vec![
        early_return_if(row_m.clone().ge(var("m"))),
        let_u32("sub_row", tid.clone() >> u32_lit(7)),
        let_u32("sub_lane", tid & u32_lit(127)),
        let_u32("row", bid_x() * u32_lit(2) + sub_row.clone()),
        let_f32("ag", f32_lit(0.0)),
        let_f32("au", f32_lit(0.0)),
        lane_pred(
            row.clone().lt(var("n")),
            vec![
                l_let_u64("x_base", row_m.clone().to_u64() * var("k").to_u64()),
                l_let_u64("w_base", row.clone().to_u64() * var("k").to_u64()),
                l_for_u32(
                    "c",
                    sub_lane.clone(),
                    var("k"),
                    u32_lit(128),
                    vec![
                        l_let_f32("xv", load_bf16("x", x_base + c.clone().to_u64())),
                        l_fma_assign(
                            "ag",
                            load_bf16("w_gate", w_base.clone() + c.clone().to_u64()),
                            var("xv"),
                        ),
                        l_fma_assign(
                            "au",
                            load_bf16("w_up", w_base + c.clone().to_u64()),
                            var("xv"),
                        ),
                    ],
                ),
            ],
        ),
    ];
    push_half_cta_sum_reduce(&mut body, "s_g", "ag");
    push_half_cta_sum_reduce(&mut body, "s_u", "au");
    body.push(lane_pred(
        sub_lane.eq_val(u32_lit(0)).and(row.clone().lt(var("n"))),
        vec![
            l_let_f32(
                "g",
                load_shared_f32(
                    "s_g",
                    sub_row.clone() * u32_lit(128),
                    AccessScope::CrossWarp,
                ),
            ),
            l_let_f32(
                "u",
                load_shared_f32("s_u", sub_row * u32_lit(128), AccessScope::CrossWarp),
            ),
            l_let_u64("out_idx", row_m.to_u64() * var("n").to_u64() + row.to_u64()),
            l_store_bf16("y", var("out_idx"), act_g * u),
        ],
    ));

    mk_kernel(name, abi, launch, shared, body)
}

/// Builds `BlockKernel` for `laminar_gemv_bf16_qkv` (subgroup-size-agnostic cooperative
/// 2-row/CTA fused 3-way Q/K/V GEMV with optional inline bias).
///
/// Launch: `grid = [ceil((n_q + n_k + n_v) / 2), m, 1]`, `block = [256, 1, 1]`.
pub(crate) fn build_gemv_bf16_qkv_u32(
    name: &str,
    abi: KernelAbi,
    mut launch: LaunchGeometry,
) -> BlockKernel {
    launch.block_dim = [256, 1, 1];
    let shared = pack_shared_allocs(&[("s_red", ScalarType::F32, 256)]);
    let row_m = bid_y();
    let tid = tid_x();
    let sub_row = var("sub_row");
    let sub_lane = var("sub_lane");
    let g_row = var("g_row");
    let n_qk = var("n_qk");
    let n_tot = var("n_tot");
    let x_base = var("x_base");
    let c = var("c");
    let tot = var("tot");

    let dot_loop = |w_buf: &'static str, lrow_expr: BlockExpr| {
        vec![
            l_let_u64("w_base", lrow_expr.to_u64() * var("k").to_u64()),
            l_for_u32(
                "c",
                sub_lane.clone(),
                var("k"),
                u32_lit(128),
                vec![l_fma_assign(
                    "acc",
                    load_bf16(w_buf, var("w_base") + c.clone().to_u64()),
                    load_bf16("x", x_base.clone() + c.clone().to_u64()),
                )],
            ),
        ]
    };

    let store_branch =
        |b_buf: &'static str, y_buf: &'static str, lrow_expr: BlockExpr, ln_expr: BlockExpr| {
            vec![
                l_let_u32("lrow", lrow_expr),
                l_let_f32(
                    "val",
                    select(
                        var("has_bias").ne_val(u32_lit(0)),
                        tot.clone() + load_bf16(b_buf, var("lrow").to_u64()),
                        tot.clone(),
                    ),
                ),
                l_let_u64(
                    "out_idx",
                    row_m.clone().to_u64() * ln_expr.to_u64() + var("lrow").to_u64(),
                ),
                l_store_bf16(y_buf, var("out_idx"), var("val")),
            ]
        };

    let mut body = vec![
        early_return_if(row_m.clone().ge(var("m"))),
        let_u32("sub_row", tid.clone() >> u32_lit(7)),
        let_u32("sub_lane", tid & u32_lit(127)),
        let_u32("g_row", bid_x() * u32_lit(2) + sub_row.clone()),
        let_u32("n_qk", var("n_q") + var("n_k")),
        let_u32("n_tot", n_qk.clone() + var("n_v")),
        let_u64("x_base", row_m.clone().to_u64() * var("k").to_u64()),
        let_f32("acc", f32_lit(0.0)),
        lane_pred(g_row.clone().lt(var("n_q")), dot_loop("w_q", g_row.clone())),
        lane_pred(
            g_row
                .clone()
                .ge(var("n_q"))
                .and(g_row.clone().lt(n_qk.clone())),
            dot_loop("w_k", g_row.clone() - var("n_q")),
        ),
        lane_pred(
            g_row
                .clone()
                .ge(n_qk.clone())
                .and(g_row.clone().lt(n_tot.clone())),
            dot_loop("w_v", g_row.clone() - n_qk.clone()),
        ),
    ];
    push_half_cta_sum_reduce(&mut body, "s_red", "acc");
    body.push(lane_pred(
        sub_lane
            .eq_val(u32_lit(0))
            .and(g_row.clone().lt(n_tot.clone())),
        vec![
            l_let_f32(
                "tot",
                load_shared_f32("s_red", sub_row * u32_lit(128), AccessScope::CrossWarp),
            ),
            l_if(
                g_row.clone().lt(var("n_q")),
                store_branch("b_q", "y_q", g_row.clone(), var("n_q")),
                vec![l_if(
                    g_row.clone().lt(n_qk.clone()),
                    store_branch("b_k", "y_k", g_row.clone() - var("n_q"), var("n_k")),
                    store_branch("b_v", "y_v", g_row - n_qk, var("n_v")),
                )],
            ),
        ],
    ));

    mk_kernel(name, abi, launch, shared, body)
}
