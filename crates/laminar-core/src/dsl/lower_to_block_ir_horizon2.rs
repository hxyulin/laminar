//! Horizon 2 Universal `BlockIr` Composable Builders & Promotions:
//!
//! 1. **Promoted Canonical MoE Expert Kernels** (identical `[ceil(out/4), ...]` / `[128, 1, 1]`
//!    launch geometry across CUDA, Metal, Vulkan, ROCm, and `laminar-runtime` verify suite, with
//!    no CUDA Tensor Core grouped-GEMM fast path sacrificed):
//!    - `MoeOp::ExpertGateUp` (`Dense`, `Bf16` | `Nvfp4` | `Nvfp4Pe`):
//!      `laminar_moe_bf16_gate_up_swiglu`, `laminar_moe_nvfp4_gate_up_swiglu`,
//!      `laminar_moe_nvfp4_pe_gate_up_swiglu`
//!    - `MoeOp::ExpertDownCombine` (`Dense`, `Nvfp4Pe`):
//!      `laminar_moe_nvfp4_pe_w2_combine`
//!    - Note: `ExpertW1Act` (`Bf16`/`Nvfp4`) and `ExpertDownCombine` (`Bf16`/`Nvfp4`) remain gated
//!      in `try_lower_to_block_ir` because `siphon-runtime`'s Vulkan (`ceil(dim/128)`) and ROCm
//!      (2D `[ceil(inter/4), n_toks * top_k, 1]`) callers still use distinct grids; their reusable
//!      `BlockIr` builders (`build_moe_expert_w1_act`, `build_moe_expert_down_combine`) are
//!      provided here and verified via `eval_block_ir` FP64 parity for future grid unification.
//!
//! 2. **Promoted Universal `H256QuantB256f` Activation Quantizer**:
//!    - `KernelBody::H256QuantB256f` (`qwen4_metal_h256_quant_b256f_bf16` and any `op h256_quant_b256f`):
//!      SplitMix64 sign flip (via portable 16-bit packed `SharedAlloc::with_init_values` LUT so
//!      even 32-bit Vulkan/WGSL backends produce bit-exact signs) + 256-point orthonormal FWHT
//!      (3 local radix-2 + 5 `warp_shfl_xor` stages) + block-256 symmetric INT8 quantization.
//!
//! 3. **Composable Universal `BlockIr` GEMV / `Dot4I8` HINT4XL / `TileMmaCompute` GEMM Templates**:
//!    - `build_gemv_int8_rowwise_f32`: universal 4-warp multi-token (`T_TILE=4`) row-wise INT8 x
//!      BF16 -> FP32 GEMV with `out_mul` + `softcap` (wired into ROCm's `emit_utility_desc_rocm`
//!      while preserving CUDA's `PRMT+HADD2+L2::256B` fast path).
//!    - `build_hint4xl_dot4_i8_gemv`: universal `Dot4I8` (`__dp4a` on CUDA,
//!      `__builtin_amdgcn_sdot4` on ROCm `gfx1201`, scalar unpack elsewhere) `L4G16M8` (`HINT4XL`)
//!      decode GEMV with shared-memory 256x16 `int8` LUT staging and optional residual add.
//!    - `build_tiled_gemm_bf16_mma`: universal `TileMmaCompute` dense BF16/F16 tiled GEMM lowering
//!      to native hardware matrix units across CUDA (`mma.sync.aligned.m16n8k16`), ROCm
//!      (`wmma_{bf16,f16}_16x16x16`), and Metal 4 (`matmul2d`), plus cooperative FMA on all other
//!      backends. (Note: `laminar_gemm_bf16` retains backend-specific grids in `siphon-runtime`:
//!      CUDA `16x16` + `m==1` special case vs ROCm `64x64` WMMA vs Metal MPP.)

use crate::dsl::{
    abi::KernelAbi,
    block_dsl::{
        assign, bdim_x, bid_x, bid_y, bid_z, dot4_i8, early_return_if, f32_lit, grid_stride_for,
        i32_lit, l_add_assign, l_assign, l_fma_assign, l_for_u32, l_for_u32_unroll, l_let_f32,
        l_let_i32, l_let_u32, l_let_u64, l_store_bf16, l_store_f32, l_store_global, l_store_shared,
        l_store_shared_f32, l_store_shared_u32, l_when, lane_id, lane_pred, let_bool, let_f32,
        let_u32, load_bf16, load_e4m3, load_f16, load_f32, load_global, load_shared_f32,
        load_shared_u32, load_u8, load_u32, mk_kernel, select, sync_cta, tid_x, tile_mma_shared,
        u32_lit, u64_lit, uniform_for_u32, var, warp_id, warp_reduce_max, warp_reduce_sum,
        warp_shfl_xor,
    },
    block_ir::{
        BlockExpr, BlockKernel, BlockQuantAccess, LaneStmt, LaunchGeometry, QuantDecodeMode,
        ScalarType, SharedAlloc,
    },
    lower_to_block_ir_phase4::pack_shared_allocs,
    memory_model::AccessScope,
    moe_ir::{MoeActivation, MoeSpec, MoeWeightEnc},
    spec::QuantEncoding,
};

#[cfg(test)]
#[path = "lower_to_block_ir_horizon2_tests.rs"]
mod tests;

// ============================================================================
// Shared NVFP4 block-16 helper
// ============================================================================

/// Appends an unrolled 16-element NVFP4 (`e2m1` packed nibbles x `bf16` activations) sub-dot
/// accumulating into `sub_var` for block `b_var` (8 packed bytes -> 16 activations).
fn push_nvfp4_block16_dot_stmts(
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
        x_base_expr + (var(b_var).to_u64() << u64_lit(4)),
    ));
    stmts.push(l_let_u64(
        format!("{sub_var}_qb"),
        wq_base_expr + (var(b_var).to_u64() << u64_lit(3)),
    ));
    stmts.push(l_for_u32_unroll(
        format!("{sub_var}_j"),
        u32_lit(0),
        u32_lit(8),
        u32_lit(1),
        8,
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

// ============================================================================
// 1. MoeOp::ExpertGateUp (Dense: Bf16, Nvfp4, Nvfp4Pe) — PROMOTED
// ============================================================================

/// Builds a 4-pass-verified `BlockKernel` for dense `MoeOp::ExpertGateUp` across `Bf16`, `Nvfp4`,
/// and `Nvfp4Pe` (`SwiGlu` and `ClampedSwiGlu`).
///
/// Launch: `grid = [ceil(inter_dim / 4), topk, num_tokens]`, `block = [128, 1, 1]`.
#[expect(
    clippy::too_many_lines,
    reason = "Encodes dense ExpertGateUp across Bf16, Nvfp4, and Nvfp4Pe with optional SwiGLU clamp."
)]
pub(crate) fn build_moe_expert_gate_up(
    name: &str,
    abi: KernelAbi,
    launch: LaunchGeometry,
    spec: &MoeSpec,
) -> BlockKernel {
    let mut accum_body: Vec<LaneStmt> = vec![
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
    ];

    match spec.weight_enc {
        MoeWeightEnc::Bf16 => {
            accum_body.push(l_let_u64(
                "w_base",
                var("erow") * var("hidden_dim").to_u64(),
            ));
            accum_body.push(l_for_u32(
                "c",
                var("lane"),
                var("hidden_dim"),
                u32_lit(32),
                vec![
                    l_let_f32("xv", load_bf16("x", var("x_base") + var("c").to_u64())),
                    l_fma_assign(
                        "acc_g",
                        load_bf16("w_gate", var("w_base") + var("c").to_u64()),
                        var("xv"),
                    ),
                    l_fma_assign(
                        "acc_u",
                        load_bf16("w_up", var("w_base") + var("c").to_u64()),
                        var("xv"),
                    ),
                ],
            ));
        }
        MoeWeightEnc::Nvfp4 | MoeWeightEnc::Nvfp4Pe => {
            accum_body.push(l_let_u32("n_blk", var("hidden_dim") >> u32_lit(4)));
            accum_body.push(l_let_u64(
                "wq_base",
                var("erow") * (var("hidden_dim") >> u32_lit(1)).to_u64(),
            ));
            accum_body.push(l_let_u64("ws_base", var("erow") * var("n_blk").to_u64()));
            let blk_body = vec![
                l_let_f32(
                    "scg",
                    load_e4m3("w_gate_s", var("ws_base") + var("b").to_u64()),
                ),
                l_let_f32(
                    "scu",
                    load_e4m3("w_up_s", var("ws_base") + var("b").to_u64()),
                ),
                l_let_f32("sub_g", f32_lit(0.0)),
                l_let_f32("sub_u", f32_lit(0.0)),
                l_let_u64("xb", var("x_base") + (var("b").to_u64() << u64_lit(4))),
                l_let_u64("qb", var("wq_base") + (var("b").to_u64() << u64_lit(3))),
                l_for_u32_unroll(
                    "j",
                    u32_lit(0),
                    u32_lit(8),
                    u32_lit(1),
                    8,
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
            ];
            accum_body.push(l_for_u32(
                "b",
                var("lane"),
                var("n_blk"),
                u32_lit(32),
                blk_body,
            ));
        }
        other => unreachable!("build_moe_expert_gate_up does not handle {other:?}"),
    }

    let mut store_body: Vec<LaneStmt> = vec![l_let_u64(
        "slot_idx",
        var("row").to_u64() * var("topk").to_u64() + var("slot").to_u64(),
    )];
    if spec.weight_enc == MoeWeightEnc::Nvfp4Pe {
        store_body.push(l_let_u32(
            "expert_id",
            load_u32("topk_ids", var("slot_idx")),
        ));
        store_body.push(l_assign(
            "acc_g",
            var("acc_g") * load_f32("w_gate_gs2", var("expert_id").to_u64()),
        ));
        store_body.push(l_assign(
            "acc_u",
            var("acc_u") * load_f32("w_up_gs2", var("expert_id").to_u64()),
        ));
    } else if spec.weight_enc == MoeWeightEnc::Nvfp4 {
        store_body.push(l_assign("acc_g", var("acc_g") * var("gs2_gate")));
        store_body.push(l_assign("acc_u", var("acc_u") * var("gs2_up")));
    }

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

// ============================================================================
// 2. MoeOp::ExpertDownCombine (Dense: Nvfp4Pe promoted; Bf16 & Nvfp4 reusable)
// ============================================================================

/// Builds a 4-pass-verified `BlockKernel` for dense `MoeOp::ExpertDownCombine` across `Bf16`,
/// `Nvfp4`, and `Nvfp4Pe`.
///
/// Launch: `grid = [ceil(latent_dim / 4), num_tokens, 1]`, `block = [128, 1, 1]`.
#[expect(
    clippy::too_many_lines,
    reason = "Encodes dense ExpertDownCombine across Bf16, Nvfp4, and Nvfp4Pe with lockstep warp reduction."
)]
pub(crate) fn build_moe_expert_down_combine(
    name: &str,
    abi: KernelAbi,
    launch: LaunchGeometry,
    spec: &MoeSpec,
) -> BlockKernel {
    let mut slot_lane_body: Vec<LaneStmt> = vec![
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
    ];

    match spec.weight_enc {
        MoeWeightEnc::Bf16 => {
            slot_lane_body.push(l_let_u64(
                "w_base",
                var("erow") * var("hidden_dim").to_u64(),
            ));
            slot_lane_body.push(l_for_u32(
                "c",
                var("lane"),
                var("hidden_dim"),
                u32_lit(32),
                vec![l_fma_assign(
                    "acc",
                    load_bf16("w2", var("w_base") + var("c").to_u64()),
                    load_bf16("expert_hidden", var("h_base") + var("c").to_u64()),
                )],
            ));
        }
        MoeWeightEnc::Nvfp4 | MoeWeightEnc::Nvfp4Pe => {
            slot_lane_body.push(l_let_u32("n_blk", var("hidden_dim") >> u32_lit(4)));
            slot_lane_body.push(l_let_u64(
                "wq_base",
                var("erow") * (var("hidden_dim") >> u32_lit(1)).to_u64(),
            ));
            slot_lane_body.push(l_let_u64("ws_base", var("erow") * var("n_blk").to_u64()));
            let mut blk_body = vec![l_let_f32(
                "sc",
                load_e4m3("w2_s", var("ws_base") + var("b").to_u64()),
            )];
            push_nvfp4_block16_dot_stmts(
                &mut blk_body,
                "sub",
                "expert_hidden",
                var("h_base"),
                "w2_q",
                var("wq_base"),
                "b",
            );
            blk_body.push(l_fma_assign("acc", var("sub"), var("sc")));
            slot_lane_body.push(l_for_u32(
                "b",
                var("lane"),
                var("n_blk"),
                u32_lit(32),
                blk_body,
            ));
        }
        other => unreachable!("build_moe_expert_down_combine does not handle {other:?}"),
    }

    let wt_combine: Vec<LaneStmt> = match spec.weight_enc {
        MoeWeightEnc::Bf16 => vec![
            l_let_u64(
                "slot_idx",
                var("row").to_u64() * var("topk").to_u64() + var("slot").to_u64(),
            ),
            l_fma_assign("tot", var("acc"), load_f32("topk_weights", var("slot_idx"))),
        ],
        MoeWeightEnc::Nvfp4 => vec![
            l_let_u64(
                "slot_idx",
                var("row").to_u64() * var("topk").to_u64() + var("slot").to_u64(),
            ),
            l_fma_assign(
                "tot",
                var("acc"),
                load_f32("topk_weights", var("slot_idx")) * var("global_scale"),
            ),
        ],
        MoeWeightEnc::Nvfp4Pe => vec![
            l_let_u64(
                "slot_idx",
                var("row").to_u64() * var("topk").to_u64() + var("slot").to_u64(),
            ),
            l_let_u32("expert_id", load_u32("topk_ids", var("slot_idx"))),
            l_fma_assign(
                "tot",
                var("acc"),
                load_f32("topk_weights", var("slot_idx"))
                    * load_f32("w_gs2", var("expert_id").to_u64()),
            ),
        ],
        _ => unreachable!(),
    };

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
// 3. MoeOp::ExpertW1Act (Composable reusable builder: Bf16 & Nvfp4)
// ============================================================================

/// Builds a 4-pass-verified `BlockKernel` for `MoeOp::ExpertW1Act` across `Bf16` and `Nvfp4`
/// (using Pass-3-verified [`BlockQuantAccess`] for NVFP4 block-16 decode) with `Relu2`,
/// `ClampedRelu2`, `SwiGlu`, or `None` activation.
///
/// Launch: `grid = [ceil(hidden_dim / 4), topk, num_tokens]`, `block = [128, 1, 1]`.
#[must_use]
#[expect(
    clippy::too_many_lines,
    reason = "Encodes ExpertW1Act across Bf16 and BlockQuantAccess-verified Nvfp4 with all activation modes."
)]
pub fn build_moe_expert_w1_act(
    name: &str,
    abi: KernelAbi,
    launch: LaunchGeometry,
    spec: &MoeSpec,
) -> BlockKernel {
    let mut accum_body: Vec<LaneStmt> = vec![
        l_let_u64(
            "slot_idx",
            var("row").to_u64() * var("topk").to_u64() + var("slot").to_u64(),
        ),
        l_let_u32("expert_id", load_u32("topk_ids", var("slot_idx"))),
        l_let_u64(
            "erow",
            var("expert_id").to_u64() * var("hidden_dim").to_u64() + var("out_n").to_u64(),
        ),
        l_let_u64("x_base", var("row").to_u64() * var("latent_dim").to_u64()),
    ];

    match spec.weight_enc {
        MoeWeightEnc::Bf16 => {
            accum_body.push(l_let_u64(
                "w_base",
                var("erow") * var("latent_dim").to_u64(),
            ));
            accum_body.push(l_for_u32(
                "c",
                var("lane"),
                var("latent_dim"),
                u32_lit(32),
                vec![l_fma_assign(
                    "acc",
                    load_bf16("w1", var("w_base") + var("c").to_u64()),
                    load_bf16("latent_in", var("x_base") + var("c").to_u64()),
                )],
            ));
        }
        MoeWeightEnc::Nvfp4 => {
            accum_body.push(l_let_u32("n_blk", var("latent_dim") >> u32_lit(4)));
            accum_body.push(l_let_u64(
                "wq_base",
                var("erow") * (var("latent_dim") >> u32_lit(1)).to_u64(),
            ));
            accum_body.push(l_let_u64("ws_base", var("erow") * var("n_blk").to_u64()));
            accum_body.push(l_for_u32(
                "b",
                var("lane"),
                var("n_blk"),
                u32_lit(32),
                vec![
                    l_let_u64("xb", var("x_base") + (var("b").to_u64() << u64_lit(4))),
                    l_for_u32_unroll(
                        "e",
                        u32_lit(0),
                        u32_lit(16),
                        u32_lit(1),
                        16,
                        vec![
                            l_let_f32(
                                "wv",
                                BlockExpr::QuantRead(Box::new(BlockQuantAccess {
                                    label: "w1_nvfp4".to_owned(),
                                    format: QuantEncoding::Nvfp4,
                                    data_buf: "w1_q".to_owned(),
                                    scale_buf: "w1_s".to_owned(),
                                    outer_scale: None,
                                    data_base: Box::new(var("wq_base")),
                                    scale_base: Box::new(var("ws_base")),
                                    block_index: Box::new(var("b")),
                                    n_blocks: Box::new(var("n_blk")),
                                    elem_in_block: Box::new(var("e")),
                                    decode_mode: QuantDecodeMode::LutF32,
                                    predicated: true,
                                })),
                            ),
                            l_fma_assign(
                                "acc",
                                var("wv"),
                                load_bf16("latent_in", var("xb") + var("e").to_u64()),
                            ),
                        ],
                    ),
                ],
            ));
        }
        other => unreachable!("build_moe_expert_w1_act does not handle {other:?}"),
    }

    let mut store_body: Vec<LaneStmt> = vec![l_let_u64(
        "slot_idx",
        var("row").to_u64() * var("topk").to_u64() + var("slot").to_u64(),
    )];
    if spec.weight_enc == MoeWeightEnc::Nvfp4 {
        store_body.push(l_assign("acc", var("acc") * var("global_scale")));
    }

    let act_val = match spec.activation {
        MoeActivation::Relu2 => {
            store_body.push(l_let_f32("r", var("acc").max(f32_lit(0.0))));
            var("r") * var("r")
        }
        MoeActivation::ClampedRelu2 => {
            store_body.push(l_let_f32(
                "cv",
                (var("clamp_scale")
                    * (var("acc") * var("inv_clamp_scale"))
                        .clamp(f32_lit(-10.0), f32_lit(10.0))
                        .tanh())
                .f32_to_bf16()
                .bf16_to_f32(),
            ));
            store_body.push(l_let_f32("r", var("cv").max(f32_lit(0.0))));
            var("r") * var("r")
        }
        MoeActivation::SwiGlu | MoeActivation::ClampedSwiGlu => var("acc").silu(),
        MoeActivation::None => var("acc"),
    };

    store_body.push(l_store_bf16(
        "expert_hidden",
        var("slot_idx") * var("hidden_dim").to_u64() + var("out_n").to_u64(),
        act_val,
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
        let_bool("in_bounds", var("out_n").lt(var("hidden_dim"))),
        let_f32("acc", f32_lit(0.0)),
        lane_pred(var("in_bounds"), accum_body),
        assign("acc", warp_reduce_sum(var("acc"))),
        lane_pred(
            var("in_bounds").and(var("lane").eq_val(u32_lit(0))),
            store_body,
        ),
    ];

    mk_kernel(name, abi, launch, Vec::new(), body)
}

// ============================================================================
// 4. UtilityOp::GemvInt8RowwiseF32 (Universal 4-warp T_TILE=4, ROCm + reusable)
// ============================================================================

/// Builds a 4-pass-verified `BlockKernel` for `UtilityOp::GemvInt8RowwiseF32`:
/// Row-wise symmetric INT8 weight (`[N, K]`) x BF16 activation (`[M, K]`) -> FP32 logits (`[M, N]`)
/// with 4-token weight reuse (`T_TILE = 4`), `out_mul`, and optional Gemma-style `softcap`.
///
/// Launch: `grid = [ceil(n / 4), ceil(m / 4), 1]`, `block = [128, 1, 1]`.
#[must_use]
#[expect(
    clippy::too_many_lines,
    reason = "Encodes 4-token multi-row weight reuse with optional softcap epilogue."
)]
pub fn build_gemv_int8_rowwise_f32(
    name: &str,
    abi: KernelAbi,
    launch: LaunchGeometry,
) -> BlockKernel {
    let accum_body: Vec<LaneStmt> = vec![
        l_let_u64("k64", var("k").to_u64()),
        l_let_u64("wb", var("out_n").to_u64() * var("k64")),
        l_let_u64("x0", var("t_base").to_u64() * var("k64")),
        l_let_u64(
            "x1",
            select(var("tc").ge(u32_lit(2)), var("x0") + var("k64"), var("x0")),
        ),
        l_let_u64(
            "x2",
            select(
                var("tc").ge(u32_lit(3)),
                var("x0") + u64_lit(2) * var("k64"),
                var("x0"),
            ),
        ),
        l_let_u64(
            "x3",
            select(
                var("tc").ge(u32_lit(4)),
                var("x0") + u64_lit(3) * var("k64"),
                var("x0"),
            ),
        ),
        l_for_u32(
            "c",
            var("lane"),
            var("k"),
            u32_lit(32),
            vec![
                l_let_u64("c64", var("c").to_u64()),
                l_let_f32(
                    "wf",
                    load_global("w_q", ScalarType::I8, var("wb") + var("c64")).to_f32(),
                ),
                l_fma_assign("acc0", var("wf"), load_bf16("x", var("x0") + var("c64"))),
                l_when(
                    var("tc").ge(u32_lit(2)),
                    vec![l_fma_assign(
                        "acc1",
                        var("wf"),
                        load_bf16("x", var("x1") + var("c64")),
                    )],
                ),
                l_when(
                    var("tc").ge(u32_lit(3)),
                    vec![l_fma_assign(
                        "acc2",
                        var("wf"),
                        load_bf16("x", var("x2") + var("c64")),
                    )],
                ),
                l_when(
                    var("tc").ge(u32_lit(4)),
                    vec![l_fma_assign(
                        "acc3",
                        var("wf"),
                        load_bf16("x", var("x3") + var("c64")),
                    )],
                ),
            ],
        ),
    ];

    let apply_softcap =
        |acc: &str| l_assign(acc, var("softcap") * (var(acc) * var("inv_sc")).tanh());
    let store_body: Vec<LaneStmt> = vec![
        l_let_f32(
            "sc",
            load_f32("w_scale", var("out_n").to_u64()) * var("out_mul"),
        ),
        l_assign("acc0", var("acc0") * var("sc")),
        l_assign("acc1", var("acc1") * var("sc")),
        l_assign("acc2", var("acc2") * var("sc")),
        l_assign("acc3", var("acc3") * var("sc")),
        l_when(
            var("softcap").gt(f32_lit(0.0)),
            vec![
                l_let_f32("inv_sc", f32_lit(1.0) / var("softcap")),
                apply_softcap("acc0"),
                apply_softcap("acc1"),
                apply_softcap("acc2"),
                apply_softcap("acc3"),
            ],
        ),
        l_let_u64("n64", var("n").to_u64()),
        l_let_u64(
            "y0",
            var("t_base").to_u64() * var("n64") + var("out_n").to_u64(),
        ),
        l_store_f32("y", var("y0"), var("acc0")),
        l_when(
            var("tc").ge(u32_lit(2)),
            vec![l_store_f32("y", var("y0") + var("n64"), var("acc1"))],
        ),
        l_when(
            var("tc").ge(u32_lit(3)),
            vec![l_store_f32(
                "y",
                var("y0") + u64_lit(2) * var("n64"),
                var("acc2"),
            )],
        ),
        l_when(
            var("tc").ge(u32_lit(4)),
            vec![l_store_f32(
                "y",
                var("y0") + u64_lit(3) * var("n64"),
                var("acc3"),
            )],
        ),
    ];

    let body = vec![
        let_u32("t_base", bid_y() * u32_lit(4)),
        early_return_if(var("t_base").ge(var("m"))),
        let_u32("rem", var("m") - var("t_base")),
        let_u32(
            "tc",
            select(var("rem").lt(u32_lit(4)), var("rem"), u32_lit(4)),
        ),
        let_u32("lane", lane_id()),
        let_u32("out_n", bid_x() * u32_lit(4) + warp_id()),
        let_bool("in_bounds", var("out_n").lt(var("n"))),
        let_f32("acc0", f32_lit(0.0)),
        let_f32("acc1", f32_lit(0.0)),
        let_f32("acc2", f32_lit(0.0)),
        let_f32("acc3", f32_lit(0.0)),
        lane_pred(var("in_bounds"), accum_body),
        assign("acc0", warp_reduce_sum(var("acc0"))),
        assign("acc1", warp_reduce_sum(var("acc1"))),
        assign("acc2", warp_reduce_sum(var("acc2"))),
        assign("acc3", warp_reduce_sum(var("acc3"))),
        lane_pred(
            var("in_bounds").and(var("lane").eq_val(u32_lit(0))),
            store_body,
        ),
    ];

    mk_kernel(name, abi, launch, Vec::new(), body)
}

// ============================================================================
// 5. KernelBody::H256QuantB256f — PROMOTED
// ============================================================================

/// Exact SplitMix64 sign bit (`0` => `+1.0`, `1` => `-1.0`) matching `siphon_hint4` and
/// `laminar_h256::simd_h256_fwht`.
#[must_use]
pub const fn splitmix64_h256_sign_bit(k: u64) -> u32 {
    let mut z = k.wrapping_add(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^= z >> 31;
    (z & 1) as u32
}

/// Builds a 4-pass-verified `BlockKernel` for `KernelBody::H256QuantB256f`:
/// Randomized SplitMix64 sign flip + 256-point orthonormal FWHT (`1/16 * H_256`) + symmetric
/// block-256 INT8 quantization (`x_scales[gb] = amax / 127`, `x_i8 = rint(v * 127 / amax)`).
///
/// Packs 16 SplitMix64 sign bits per `u32` entry in a static `SharedAlloc::with_init_values` LUT
/// (values in `0..=65535`, lossless in IEEE-754 `f32`/`f64`) so every backend — including 32-bit
/// Vulkan GLSL and WebGPU WGSL — computes bit-identical signs without 64-bit integer arithmetic.
///
/// Launch: `grid = [ceil((rows * (K / 256)) / warps), 1, 1]`, `block = [threads, 1, 1]`.
#[expect(
    clippy::too_many_lines,
    reason = "Encodes SplitMix64 sign LUT, 8-stage FWHT-256 (3 local + 5 warp XOR), and block-256 INT8 quant."
)]
pub(crate) fn build_h256_quant_b256f(
    name: &str,
    abi: KernelAbi,
    launch: LaunchGeometry,
    cols: usize,
    act_enc: QuantEncoding,
) -> BlockKernel {
    let warps = (launch.block_dim[0] / 32).max(1);
    let table_k = cols.max(8192).next_multiple_of(256);
    let table_words = table_k / 16;
    let mut sign_words = Vec::with_capacity(table_words);
    for w in 0..table_words {
        let mut mask = 0u32;
        for b in 0..16u32 {
            let bit = splitmix64_h256_sign_bit((w as u64) * 16 + u64::from(b));
            mask |= bit << b;
        }
        sign_words.push(f64::from(mask));
    }
    let shared = vec![SharedAlloc::with_init_values(
        "s_sign16",
        ScalarType::U32,
        sign_words,
        0,
    )];

    let mut load_and_local_fwht: Vec<LaneStmt> = vec![
        l_let_u32("row", var("gb") / var("num_hblks")),
        l_let_u32("hb", var("gb") - var("row") * var("num_hblks")),
        l_let_u32(
            "k_base",
            (var("hb") << u32_lit(8)) + (var("lane") << u32_lit(3)),
        ),
        l_let_u64(
            "elem_base",
            var("row").to_u64() * var("K").to_u64() + var("k_base").to_u64(),
        ),
        l_let_u32(
            "sign_word",
            load_shared_u32(
                "s_sign16",
                (var("k_base") >> u32_lit(4)) % u32_lit(table_words as u32),
                AccessScope::CrossWarp,
            ),
        ),
        l_let_u32("bit_base", (var("lane") & u32_lit(1)) << u32_lit(3)),
    ];

    for i in 0..8u32 {
        let idx = if i == 0 {
            var("elem_base")
        } else {
            var("elem_base") + u64_lit(u64::from(i))
        };
        let raw = match act_enc {
            QuantEncoding::F16 => load_f16("x_in", idx),
            QuantEncoding::F32 => load_f32("x_in", idx),
            _ => load_bf16("x_in", idx),
        };
        let neg_bit =
            ((var("sign_word") >> (var("bit_base") + u32_lit(i))) & u32_lit(1)).ne_val(u32_lit(0));
        load_and_local_fwht.push(l_let_f32(format!("raw_{i}"), raw));
        load_and_local_fwht.push(l_assign(
            format!("v{i}"),
            select(neg_bit, -var(format!("raw_{i}")), var(format!("raw_{i}"))),
        ));
    }

    // 3 local radix-2 Walsh-Hadamard stages (stride 1, 2, 4 within each lane's 8 elements).
    for (stage, pairs) in [
        (1usize, [(0, 1), (2, 3), (4, 5), (6, 7)]),
        (2usize, [(0, 2), (1, 3), (4, 6), (5, 7)]),
        (3usize, [(0, 4), (1, 5), (2, 6), (3, 7)]),
    ] {
        for (a, b) in pairs {
            let ta = format!("s{stage}_a_{a}");
            let tb = format!("s{stage}_b_{b}");
            load_and_local_fwht.push(l_let_f32(&ta, var(format!("v{a}"))));
            load_and_local_fwht.push(l_let_f32(&tb, var(format!("v{b}"))));
            load_and_local_fwht.push(l_assign(format!("v{a}"), var(&ta) + var(&tb)));
            load_and_local_fwht.push(l_assign(format!("v{b}"), var(&ta) - var(&tb)));
        }
    }

    let mut body = vec![
        let_u32("num_hblks", var("K") >> u32_lit(8)),
        let_u32("total_blks", var("rows") * var("num_hblks")),
        let_u32("lane", lane_id()),
        let_u32("gb", bid_x() * u32_lit(warps) + warp_id()),
        let_bool("in_bounds", var("gb").lt(var("total_blks"))),
    ];
    for i in 0..8u32 {
        body.push(let_f32(format!("v{i}"), f32_lit(0.0)));
    }
    body.push(lane_pred(var("in_bounds"), load_and_local_fwht));

    // 5 cross-lane warp XOR butterfly stages (stride 8, 16, 32, 64, 128) at top-level lockstep.
    for bit in [1u32, 2, 4, 8, 16] {
        let lo_name = format!("lo_{bit}");
        body.push(let_bool(
            &lo_name,
            (var("lane") & u32_lit(bit)).eq_val(u32_lit(0)),
        ));
        for i in 0..8u32 {
            let vi = format!("v{i}");
            let peer = format!("o_{bit}_{i}");
            body.push(let_f32(&peer, warp_shfl_xor(var(&vi), u32_lit(bit))));
            body.push(assign(
                &vi,
                select(var(&lo_name), var(&vi) + var(&peer), var(&peer) - var(&vi)),
            ));
        }
    }

    // Scale by 1 / sqrt(256) = 0.0625 and find warp-wide absmax.
    body.push(let_f32("amax", f32_lit(0.0)));
    for i in 0..8u32 {
        let vi = format!("v{i}");
        body.push(assign(&vi, var(&vi) * f32_lit(0.0625)));
        body.push(assign("amax", var("amax").max(var(&vi).abs())));
    }
    body.push(assign("amax", warp_reduce_max(var("amax"))));

    let mut store_body: Vec<LaneStmt> = vec![
        l_let_u32("row", var("gb") / var("num_hblks")),
        l_let_u32("hb", var("gb") - var("row") * var("num_hblks")),
        l_let_u32(
            "k_base",
            (var("hb") << u32_lit(8)) + (var("lane") << u32_lit(3)),
        ),
        l_let_u64(
            "elem_base",
            var("row").to_u64() * var("K").to_u64() + var("k_base").to_u64(),
        ),
        l_let_f32(
            "inv",
            select(
                var("amax").gt(f32_lit(1e-8)),
                f32_lit(127.0) / var("amax"),
                f32_lit(0.0),
            ),
        ),
        l_when(
            var("lane").eq_val(u32_lit(0)),
            vec![l_store_f32(
                "x_scales",
                var("gb").to_u64(),
                var("amax") / f32_lit(127.0),
            )],
        ),
    ];
    for i in 0..8u32 {
        let idx = if i == 0 {
            var("elem_base")
        } else {
            var("elem_base") + u64_lit(u64::from(i))
        };
        let qf = (var(format!("v{i}")) * var("inv"))
            .round_even()
            .clamp(f32_lit(-127.0), f32_lit(127.0));
        store_body.push(l_store_global(
            "x_i8",
            ScalarType::I8,
            idx,
            qf.to_i32().cast(ScalarType::I8),
        ));
    }
    body.push(lane_pred(var("in_bounds"), store_body));

    mk_kernel(name, abi, launch, shared, body)
}

// ============================================================================
// 6. Universal BlockIr Dot4I8 HINT4XL (L4G16M8-H256-B256F) Decode GEMV
// ============================================================================

/// Builds a composable, 4-pass-verified universal `BlockIr` `Dot4I8` `HINT4XL` (`L4G16M8`) decode
/// GEMV kernel.
///
/// Consumes pre-rotated & quantized INT8 activations (`x_i8: [K]`, `x_scales: [K / 256]`) as
/// produced by [`build_h256_quant_b256f`], stages the 256x16 `int8` LUT table into 4 KiB of
/// packed `u32` shared memory (`s_lut[1024]`, 100% portable across Vulkan/WGSL without `shared i8`),
/// decodes 4-bit nibble codes (`w_q4: [M, K / 2]`) with group-16 row selectors (`sel_q4: [M, K / 16]`),
/// and accumulates signed 4-byte dot products via [`BlockExpr::Dot4I8`] (`__dp4a` on CUDA,
/// `__builtin_amdgcn_sdot4` on ROCm `gfx1201`, portable unpack on Metal/Vulkan/L0/WGSL/CPU/Keel).
///
/// Launch: `grid = [ceil(M / 4), 1, 1]`, `block = [128, 1, 1]`.
#[must_use]
#[expect(
    clippy::too_many_lines,
    reason = "Stages packed 256x16 INT8 LUT into shared memory and emits two Dot4I8 accumulators per lane per 256-block."
)]
pub fn build_hint4xl_dot4_i8_gemv(
    name: &str,
    abi: KernelAbi,
    launch: LaunchGeometry,
) -> BlockKernel {
    let shared = vec![SharedAlloc::new("s_lut", ScalarType::U32, 1024, 0)];

    // Helper: extracts unsigned low byte (0..255) of a signed i8 LUT entry from packed s_lut[1024].
    let lut_byte = |sel_base: &str, nib_expr: BlockExpr| -> BlockExpr {
        let word = load_shared_u32(
            "s_lut",
            var(sel_base) + (nib_expr.clone() >> u32_lit(2)),
            AccessScope::CrossWarp,
        );
        (word >> ((nib_expr & u32_lit(3)) << u32_lit(3))) & u32_lit(0xFF)
    };

    // Helper: packs 4 signed i8 activations from global `x_i8[base + 0..4]` into one u32 word.
    let pack_act4 = |base_var: &str, off: u64| -> BlockExpr {
        let b = |d: u64| {
            load_global("x_i8", ScalarType::I8, var(base_var) + u64_lit(off + d))
                .to_i32()
                .to_u32()
                & u32_lit(0xFF)
        };
        b(0) | (b(1) << u32_lit(8)) | (b(2) << u32_lit(16)) | (b(3) << u32_lit(24))
    };

    // Helper: packs 4 decoded weight LUT bytes from two nibble-packed code bytes into one u32 word.
    let pack_wt4 = |sel_base: &str, c0_var: &str, c1_var: &str| -> BlockExpr {
        let w0 = lut_byte(sel_base, var(c0_var) & u32_lit(0xF));
        let w1 = lut_byte(sel_base, (var(c0_var) >> u32_lit(4)) & u32_lit(0xF));
        let w2 = lut_byte(sel_base, var(c1_var) & u32_lit(0xF));
        let w3 = lut_byte(sel_base, (var(c1_var) >> u32_lit(4)) & u32_lit(0xF));
        w0 | (w1 << u32_lit(8)) | (w2 << u32_lit(16)) | (w3 << u32_lit(24))
    };

    // Stage 4096 LUT i8 entries -> 1024 packed u32 entries cooperatively (128 threads x 8 words).
    let stage_lut = grid_stride_for(
        "wi",
        tid_x(),
        u32_lit(1024),
        bdim_x(),
        vec![
            l_let_u64("lb", (var("wi") << u32_lit(2)).to_u64()),
            l_let_u32(
                "p0",
                load_global("lut_table", ScalarType::I8, var("lb"))
                    .to_i32()
                    .to_u32()
                    & u32_lit(0xFF),
            ),
            l_let_u32(
                "p1",
                load_global("lut_table", ScalarType::I8, var("lb") + u64_lit(1))
                    .to_i32()
                    .to_u32()
                    & u32_lit(0xFF),
            ),
            l_let_u32(
                "p2",
                load_global("lut_table", ScalarType::I8, var("lb") + u64_lit(2))
                    .to_i32()
                    .to_u32()
                    & u32_lit(0xFF),
            ),
            l_let_u32(
                "p3",
                load_global("lut_table", ScalarType::I8, var("lb") + u64_lit(3))
                    .to_i32()
                    .to_u32()
                    & u32_lit(0xFF),
            ),
            l_store_shared_u32(
                "s_lut",
                var("wi"),
                var("p0")
                    | (var("p1") << u32_lit(8))
                    | (var("p2") << u32_lit(16))
                    | (var("p3") << u32_lit(24)),
                AccessScope::DisjointPerLane,
            ),
        ],
    );

    let accum_body: Vec<LaneStmt> = vec![
        l_let_u32("n_hblks", var("K") >> u32_lit(8)),
        l_let_u64(
            "row_q_base",
            var("row").to_u64() * (var("K") >> u32_lit(1)).to_u64(),
        ),
        l_let_u64(
            "row_s_base",
            var("row").to_u64() * (var("K") >> u32_lit(4)).to_u64(),
        ),
        l_for_u32(
            "hb",
            u32_lit(0),
            var("n_hblks"),
            u32_lit(1),
            vec![
                l_let_u32(
                    "k_off",
                    (var("hb") << u32_lit(8)) + (var("lane") << u32_lit(3)),
                ),
                l_let_u64("k64", var("k_off").to_u64()),
                l_let_u64("q64", var("row_q_base") + (var("k64") >> u64_lit(1))),
                l_let_u32(
                    "sel",
                    load_u8(
                        "sel_q4",
                        var("row_s_base")
                            + ((var("hb") << u32_lit(4)) + (var("lane") >> u32_lit(1))).to_u64(),
                    )
                    .to_u32(),
                ),
                l_let_u32("sel_wbase", var("sel") << u32_lit(2)),
                l_let_u32("c0", load_u8("w_q4", var("q64")).to_u32()),
                l_let_u32("c1", load_u8("w_q4", var("q64") + u64_lit(1)).to_u32()),
                l_let_u32("c2", load_u8("w_q4", var("q64") + u64_lit(2)).to_u32()),
                l_let_u32("c3", load_u8("w_q4", var("q64") + u64_lit(3)).to_u32()),
                l_let_u32("xp0", pack_act4("k64", 0)),
                l_let_u32("wp0", pack_wt4("sel_wbase", "c0", "c1")),
                l_let_i32("idot", dot4_i8(var("xp0"), var("wp0"), i32_lit(0))),
                l_let_u32("xp1", pack_act4("k64", 4)),
                l_let_u32("wp1", pack_wt4("sel_wbase", "c2", "c3")),
                l_assign("idot", dot4_i8(var("xp1"), var("wp1"), var("idot"))),
                l_fma_assign(
                    "acc",
                    var("idot").to_f32(),
                    load_f32("x_scales", var("hb").to_u64()),
                ),
            ],
        ),
    ];

    let store_body: Vec<LaneStmt> = vec![
        l_assign(
            "acc",
            var("acc") * load_f32("w_scales", var("row").to_u64()),
        ),
        l_when(
            var("has_residual").ne_val(u32_lit(0)),
            vec![l_add_assign(
                "acc",
                load_bf16("residual", var("row").to_u64()),
            )],
        ),
        l_store_bf16("out", var("row").to_u64(), var("acc")),
    ];

    let body = vec![
        stage_lut,
        sync_cta(),
        let_u32("lane", lane_id()),
        let_u32("row", bid_x() * u32_lit(4) + warp_id()),
        let_bool("in_bounds", var("row").lt(var("M"))),
        let_f32("acc", f32_lit(0.0)),
        lane_pred(var("in_bounds"), accum_body),
        assign("acc", warp_reduce_sum(var("acc"))),
        lane_pred(
            var("in_bounds").and(var("lane").eq_val(u32_lit(0))),
            store_body,
        ),
    ];

    mk_kernel(name, abi, launch, shared, body)
}

// ============================================================================
// 7. Universal BlockIr TileMmaCompute Dense BF16 / F16 Tiled GEMM
// ============================================================================

/// Builds a composable, 4-pass-verified universal `BlockIr` dense tiled GEMM (`C[M, N] = A[M, K]
/// @ B[N, K]^T`) backed by [`BlockStmt::MmaTile`] (`TileMmaCompute`).
///
/// When `tile_m`, `tile_n`, `tile_k` are positive multiples of `16` and `block_dim` is a multiple
/// of `32`, `TileMmaCompute` lowers directly to native hardware matrix units across all three
/// major GPU families:
/// - **CUDA (`sm_80+`)**: `mma.sync.aligned.m16n8k16.row.col.f32.{bf16,f16}.{bf16,f16}.f32`
/// - **ROCm (`gfx1201`)**: `wmma_{bf16,f16}_16x16x16` (`__builtin_amdgcn_wmma_f32_16x16x16_*`)
/// - **Metal 4**: `mpp::tensor_ops::matmul2d`
/// - **Vulkan / Level Zero / WGSL / CPU / Keel**: verified cooperative tiled FMA.
///
/// ABI: `(x: bf16|f16, w: bf16|f16, y: bf16|f16, m: u32, n: u32, k: u32)`.
/// Launch: `grid = [ceil(n / tile_n), ceil(m / tile_m), 1]`, `block = [128, 1, 1]`.
#[must_use]
#[expect(
    clippy::too_many_lines,
    reason = "Stages A and B tiles cooperatively into shared memory around TileMmaCompute and stores epilogue."
)]
pub fn build_tiled_gemm_bf16_mma(
    name: &str,
    abi: KernelAbi,
    launch: LaunchGeometry,
    tile_m: u32,
    tile_n: u32,
    tile_k: u32,
    is_f16: bool,
) -> BlockKernel {
    let elem_ty = if is_f16 {
        ScalarType::F16
    } else {
        ScalarType::Bf16
    };
    let a_elems = (tile_m * tile_k) as usize;
    let b_elems = (tile_n * tile_k) as usize;
    let c_elems = (tile_m * tile_n) as usize;
    let shared = pack_shared_allocs(&[
        ("s_a", elem_ty, a_elems),
        ("s_b", elem_ty, b_elems),
        ("s_c", ScalarType::F32, c_elems),
    ]);

    let zero_c = grid_stride_for(
        "ci",
        tid_x(),
        u32_lit(tile_m * tile_n),
        bdim_x(),
        vec![l_store_shared_f32(
            "s_c",
            var("ci"),
            f32_lit(0.0),
            AccessScope::DisjointPerLane,
        )],
    );

    let load_a = grid_stride_for(
        "ai",
        tid_x(),
        u32_lit(tile_m * tile_k),
        bdim_x(),
        vec![
            l_let_u32("ar", var("ai") / u32_lit(tile_k)),
            l_let_u32("ac", var("ai") % u32_lit(tile_k)),
            l_let_u32("gr", var("m0") + var("ar")),
            l_let_u32("gc", var("k0") + var("ac")),
            l_let_f32("av", f32_lit(0.0)),
            l_when(
                var("gr").lt(var("m")).and(var("gc").lt(var("k"))),
                vec![l_assign(
                    "av",
                    if is_f16 {
                        load_f16(
                            "x",
                            var("gr").to_u64() * var("k").to_u64() + var("gc").to_u64(),
                        )
                    } else {
                        load_bf16(
                            "x",
                            var("gr").to_u64() * var("k").to_u64() + var("gc").to_u64(),
                        )
                    },
                )],
            ),
            l_store_shared(
                "s_a",
                elem_ty,
                var("ai"),
                if is_f16 {
                    var("av").f32_to_f16()
                } else {
                    var("av").f32_to_bf16()
                },
                AccessScope::DisjointPerLane,
            ),
        ],
    );

    let load_b = grid_stride_for(
        "bi",
        tid_x(),
        u32_lit(tile_n * tile_k),
        bdim_x(),
        vec![
            l_let_u32("br", var("bi") / u32_lit(tile_k)),
            l_let_u32("bc", var("bi") % u32_lit(tile_k)),
            l_let_u32("gn", var("n0") + var("br")),
            l_let_u32("gk", var("k0") + var("bc")),
            l_let_f32("bv", f32_lit(0.0)),
            l_when(
                var("gn").lt(var("n")).and(var("gk").lt(var("k"))),
                vec![l_assign(
                    "bv",
                    if is_f16 {
                        load_f16(
                            "w",
                            var("gn").to_u64() * var("k").to_u64() + var("gk").to_u64(),
                        )
                    } else {
                        load_bf16(
                            "w",
                            var("gn").to_u64() * var("k").to_u64() + var("gk").to_u64(),
                        )
                    },
                )],
            ),
            l_store_shared(
                "s_b",
                elem_ty,
                var("bi"),
                if is_f16 {
                    var("bv").f32_to_f16()
                } else {
                    var("bv").f32_to_bf16()
                },
                AccessScope::DisjointPerLane,
            ),
        ],
    );

    let k_loop = uniform_for_u32(
        "k0",
        u32_lit(0),
        var("k"),
        u32_lit(tile_k),
        vec![
            load_a,
            load_b,
            sync_cta(),
            tile_mma_shared(
                "mma_tile", tile_m, tile_n, tile_k, "s_a", elem_ty, "s_b", elem_ty, "s_c", true,
                false,
            ),
            sync_cta(),
        ],
    );

    let store_c = grid_stride_for(
        "oi",
        tid_x(),
        u32_lit(tile_m * tile_n),
        bdim_x(),
        vec![
            l_let_u32("or", var("oi") / u32_lit(tile_n)),
            l_let_u32("oc", var("oi") % u32_lit(tile_n)),
            l_let_u32("gm", var("m0") + var("or")),
            l_let_u32("gn", var("n0") + var("oc")),
            l_when(
                var("gm").lt(var("m")).and(var("gn").lt(var("n"))),
                vec![{
                    let val = load_shared_f32("s_c", var("oi"), AccessScope::CrossWarp);
                    let idx = var("gm").to_u64() * var("n").to_u64() + var("gn").to_u64();
                    if is_f16 {
                        l_store_global("y", ScalarType::F16, idx, val.f32_to_f16())
                    } else {
                        l_store_bf16("y", idx, val)
                    }
                }],
            ),
        ],
    );

    let body = vec![
        let_u32("m0", bid_y() * u32_lit(tile_m)),
        let_u32("n0", bid_x() * u32_lit(tile_n)),
        early_return_if(var("m0").ge(var("m")).or(var("n0").ge(var("n")))),
        zero_c,
        sync_cta(),
        k_loop,
        store_c,
    ];

    mk_kernel(name, abi, launch, shared, body)
}
