//! Universal `BlockIr` lowering for [`crate::dsl::contract_ir::ContractSpec`]
//! (`KernelBody::Contract`).
//!
//! Lowers all 7 [`ContractGeometry`] families into 4-pass-verified [`BlockKernel`]s supporting
//! every [`FormatCodec`] weight encoding (`Nvfp4`, `Fp8E4m3`, `Mxfp8`, `Int8`, `Int4G64`,
//! `Bf16`, `F16`, `F32`), every activation/output encoding, and arbitrary [`TileExpr`] epilogues:
//! 1. [`ContractGeometry::DenseGemv`]
//! 2. [`ContractGeometry::GroupedMoeGateUp`]
//! 3. [`ContractGeometry::GroupedMoeDownCombine`]
//! 4. [`ContractGeometry::GroupedMoeAbsVqW1`] (`V4d256`, `V8d16`, `V8d256`)
//! 5. [`ContractGeometry::GroupedMoeAbsVqW2Combine`] (`V4d256`, `V8d16`, `V8d256`, tunable `split_k`)
//! 6. [`ContractGeometry::TiledGemm`]
//! 7. [`ContractGeometry::Conv2d`] (direct NHWC and offline `oc16_ic4` packed weights)

use std::collections::BTreeMap;

use crate::dsl::{
    abi::KernelAbi,
    block_dsl::{
        bdim_x, bid_x, bid_y, bid_z, early_return_if, f32_lit, grid_stride_for, i32_lit,
        l_add_assign, l_assign, l_fma_assign, l_for, l_for_u32, l_let_f32, l_let_i32, l_let_u32,
        l_let_u64, l_store_shared_f32, l_when, lane_id, lane_pred, let_f32, let_i32, let_u32,
        load_e4m3, load_f16, load_f32, load_global, load_i32, load_shared_f32, load_u8, load_u32,
        load_ue8m0, mk_kernel, select, sync_cta, tid_x, u32_lit, u64_lit, var, warp_id,
        warp_reduce_sum,
    },
    block_ir::{BlockExpr, BlockKernel, BlockStmt, LaneStmt, LaunchGeometry, PdlOp, ScalarType},
    codec::FormatCodec,
    contract_ir::{AbsVqVariant, ContractGeometry, ContractSpec},
    epilogue_expr::TileParam,
    lower_to_block_ir_epilogue::{
        EpilogueCtx, decode_global_f32, f16_bits_u32_to_f32, l_store_encoded_f32, lower_tile_expr,
        tile_expr_is_block_ir_lowerable,
    },
    lower_to_block_ir_phase4::pack_shared_allocs,
    memory_model::AccessScope,
    schedule::{PdlPolicy, TileSchedule},
    spec::QuantEncoding,
};

/// Attempts to lower a [`ContractSpec`] into a universal 4-pass-verified [`BlockKernel`].
#[expect(
    clippy::too_many_lines,
    reason = "Dispatches all 7 ContractGeometry variants into their BlockKernel builders."
)]
#[must_use]
pub(crate) fn try_build_contract_block_kernel(
    name: &str,
    abi: KernelAbi,
    mut launch: LaunchGeometry,
    spec: &ContractSpec,
    sched: &TileSchedule,
) -> Option<BlockKernel> {
    if let Some(ref ep) = spec.epilogue
        && !tile_expr_is_block_ir_lowerable(ep)
    {
        return None;
    }

    let full_params = spec.full_cuda_params();
    let mut buf_encs = BTreeMap::new();
    let mut scalar_encs = BTreeMap::new();
    for p in &full_params {
        match p {
            TileParam::Buffer { name, encoding, .. } => {
                buf_encs.insert(name.clone(), *encoding);
            }
            TileParam::Scalar { name, encoding } => {
                scalar_encs.insert(name.clone(), *encoding);
            }
        }
    }

    let threads = sched.block_threads.max(32);
    launch.block_dim = [threads, 1, 1];
    let pdl = sched.pdl;

    match spec.geometry {
        ContractGeometry::DenseGemv { m, .. } => {
            let warps = (threads / 32).max(1);
            let rpw = sched.rows_per_warp.max(1);
            launch.default_grid = [(m as u32).div_ceil(warps * rpw).max(1), 1, 1];
            Some(build_dense_gemv(
                name,
                abi,
                launch,
                spec,
                rpw,
                &buf_encs,
                &scalar_encs,
                pdl,
            ))
        }
        ContractGeometry::GroupedMoeGateUp {
            intermediate,
            top_k,
            ..
        } => {
            let warps = (threads / 32).max(1);
            let rpw = sched.rows_per_warp.max(1);
            launch.default_grid = [
                ((top_k * intermediate) as u32).div_ceil(warps * rpw).max(1),
                1,
                1,
            ];
            Some(build_grouped_moe_gate_up(
                name,
                abi,
                launch,
                spec,
                rpw,
                &buf_encs,
                &scalar_encs,
                pdl,
            ))
        }
        ContractGeometry::GroupedMoeDownCombine { hidden, .. } => {
            let warps = (threads / 32).max(1);
            let rpw = sched.rows_per_warp.max(1);
            launch.default_grid = [(hidden as u32).div_ceil(warps * rpw).max(1), 1, 1];
            Some(build_grouped_moe_down_combine(
                name,
                abi,
                launch,
                spec,
                rpw,
                &buf_encs,
                &scalar_encs,
                pdl,
            ))
        }
        ContractGeometry::GroupedMoeAbsVqW1 {
            intermediate,
            top_k,
            variant,
            ..
        } => {
            let warps = (threads / 32).max(1);
            launch.default_grid = [
                (intermediate as u32).div_ceil(warps).max(1),
                top_k as u32,
                1,
            ];
            Some(build_grouped_moe_absvq_w1(
                name,
                abi,
                launch,
                spec,
                variant,
                &buf_encs,
                &scalar_encs,
            ))
        }
        ContractGeometry::GroupedMoeAbsVqW2Combine {
            hidden, variant, ..
        } => {
            let warps = (threads / 32).max(1);
            let split_slot = sched.split_k.clamp(1, warps);
            let out_per_cta = (warps / split_slot).max(1);
            launch.default_grid = [(hidden as u32).div_ceil(out_per_cta).max(1), 1, 1];
            Some(build_grouped_moe_absvq_w2_combine(
                name,
                abi,
                launch,
                spec,
                variant,
                split_slot,
                &buf_encs,
                &scalar_encs,
            ))
        }
        ContractGeometry::TiledGemm { m, n, .. } => {
            let warps = (threads / 32).max(1);
            launch.default_grid = [(n as u32).div_ceil(warps).max(1), m.max(1) as u32, 1];
            Some(build_tiled_gemm(
                name,
                abi,
                launch,
                spec,
                &buf_encs,
                &scalar_encs,
                pdl,
            ))
        }
        ContractGeometry::Conv2d {
            out_ch,
            in_h,
            in_w,
            kernel_h,
            kernel_w,
            stride,
            pad,
            packed_weights,
            ..
        } => {
            let oh = (in_h + 2 * pad).saturating_sub(kernel_h) / stride.max(1) + 1;
            let ow = (in_w + 2 * pad).saturating_sub(kernel_w) / stride.max(1) + 1;
            let pixels = (oh * ow) as u32;
            launch.default_grid = [(out_ch as u32).div_ceil(threads).max(1), pixels.max(1), 1];
            Some(build_conv2d(
                name,
                abi,
                launch,
                spec,
                kernel_h,
                kernel_w,
                stride,
                pad,
                packed_weights,
                &buf_encs,
                &scalar_encs,
            ))
        }
    }
}

/// Emits warp-striped dot-product statements accumulating `dot(W[row_idx, 0..k_u], X[act_base..])`
/// into `acc_var` (`f32`) for any supported [`FormatCodec`] weight encoding.
#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "Unified warp-striped quantized dot emitter parameterized by buffer names, row index, and encoding."
)]
fn push_warp_dot_stmts(
    stmts: &mut Vec<LaneStmt>,
    acc_var: &str,
    w_buf: &str,
    s_buf: Option<&str>,
    act_buf: &str,
    act_base: BlockExpr,
    row_idx_u64: BlockExpr,
    k_u32: BlockExpr,
    w_enc: QuantEncoding,
    act_enc: QuantEncoding,
    suffix: &str,
) {
    match w_enc {
        QuantEncoding::Nvfp4 => {
            let sb = s_buf.expect("nvfp4 requires block scale buffer");
            let n_blks_var = format!("_nb_{suffix}");
            let half_k_var = format!("_hk_{suffix}");
            let blk_var = format!("_blk_{suffix}");
            let sc_var = format!("_sc_{suffix}");
            let bacc_var = format!("_bacc_{suffix}");
            let byte_var = format!("_by_{suffix}");
            let w_off_var = format!("_wo_{suffix}");
            let x_off_var = format!("_xo_{suffix}");
            stmts.push(l_let_u32(&n_blks_var, k_u32.clone() >> u32_lit(4)));
            stmts.push(l_let_u64(&half_k_var, (k_u32 >> u32_lit(1)).to_u64()));
            let mut inner = vec![
                l_let_f32(
                    &sc_var,
                    load_e4m3(
                        sb,
                        row_idx_u64.clone() * var(&n_blks_var).to_u64() + var(&blk_var).to_u64(),
                    ),
                ),
                l_let_f32(&bacc_var, f32_lit(0.0)),
                l_let_u64(
                    &w_off_var,
                    row_idx_u64 * var(&half_k_var) + (var(&blk_var).to_u64() << u64_lit(3)),
                ),
                l_let_u64(
                    &x_off_var,
                    act_base + (var(&blk_var).to_u64() << u64_lit(4)),
                ),
                l_let_u32(&byte_var, u32_lit(0)),
            ];
            for j in 0..8u64 {
                inner.push(l_assign(
                    &byte_var,
                    load_u8(w_buf, var(&w_off_var) + u64_lit(j)).to_u32(),
                ));
                inner.push(l_fma_assign(
                    &bacc_var,
                    (var(&byte_var) & u32_lit(0xF)).e2m1_to_f32(),
                    decode_global_f32(act_buf, var(&x_off_var) + u64_lit(j * 2), act_enc),
                ));
                inner.push(l_fma_assign(
                    &bacc_var,
                    (var(&byte_var) >> u32_lit(4)).e2m1_to_f32(),
                    decode_global_f32(act_buf, var(&x_off_var) + u64_lit(j * 2 + 1), act_enc),
                ));
            }
            inner.push(l_fma_assign(acc_var, var(&bacc_var), var(&sc_var)));
            stmts.push(l_for(
                &blk_var,
                ScalarType::U32,
                lane_id(),
                var(&n_blks_var),
                crate::dsl::block_ir::ForStep::Add(u32_lit(32)),
                inner,
            ));
        }
        QuantEncoding::Mxfp8 => {
            let sb = s_buf.expect("mxfp8 requires block scale buffer");
            let j_var = format!("_j_{suffix}");
            let sc_blks = (k_u32.clone() >> u32_lit(5)).to_u64();
            let w_off = row_idx_u64.clone() * k_u32.clone().to_u64() + var(&j_var).to_u64();
            let s_off = row_idx_u64 * sc_blks + (var(&j_var) >> u32_lit(5)).to_u64();
            stmts.push(l_for(
                &j_var,
                ScalarType::U32,
                lane_id(),
                k_u32,
                crate::dsl::block_ir::ForStep::Add(u32_lit(32)),
                vec![l_fma_assign(
                    acc_var,
                    load_e4m3(w_buf, w_off) * load_ue8m0(sb, s_off),
                    decode_global_f32(act_buf, act_base + var(&j_var).to_u64(), act_enc),
                )],
            ));
        }
        QuantEncoding::Int4G64 => {
            let sb = s_buf.expect("int4_g64 requires scale/bias buffer");
            let j_var = format!("_j_{suffix}");
            let word_var = format!("_qw_{suffix}");
            let sb_var = format!("_qsb_{suffix}");
            let scale_var = format!("_qs_{suffix}");
            let bias_var = format!("_qb_{suffix}");
            let dot_var = format!("_qd_{suffix}");
            let xsum_var = format!("_xs_{suffix}");
            let n_words_var = format!("_nw_{suffix}");
            stmts.push(l_let_u32(&n_words_var, k_u32.clone() >> u32_lit(3)));
            let n_sc = (k_u32 >> u32_lit(6)).to_u64();
            let mut inner = vec![
                l_let_u32(
                    &word_var,
                    load_u32(
                        w_buf,
                        row_idx_u64.clone() * var(&n_words_var).to_u64() + var(&j_var).to_u64(),
                    ),
                ),
                l_let_u32(
                    &sb_var,
                    load_u32(
                        sb,
                        row_idx_u64 * n_sc + (var(&j_var) >> u32_lit(3)).to_u64(),
                    ),
                ),
                l_let_f32(
                    &scale_var,
                    f16_bits_u32_to_f32(var(&sb_var) & u32_lit(0xFFFF)),
                ),
                l_let_f32(&bias_var, f16_bits_u32_to_f32(var(&sb_var) >> u32_lit(16))),
                l_let_f32(&dot_var, f32_lit(0.0)),
                l_let_f32(&xsum_var, f32_lit(0.0)),
            ];
            for nib in 0..8u32 {
                let xv_name = format!("_qxv_{suffix}_{nib}");
                let q_val = ((var(&word_var) >> u32_lit(nib * 4)) & u32_lit(0xF)).to_f32();
                inner.push(l_let_f32(
                    &xv_name,
                    decode_global_f32(
                        act_buf,
                        act_base.clone() + (var(&j_var) * u32_lit(8) + u32_lit(nib)).to_u64(),
                        act_enc,
                    ),
                ));
                inner.push(l_fma_assign(&dot_var, q_val, var(&xv_name)));
                inner.push(l_add_assign(&xsum_var, var(&xv_name)));
            }
            inner.push(l_fma_assign(acc_var, var(&dot_var), var(&scale_var)));
            inner.push(l_fma_assign(acc_var, var(&xsum_var), var(&bias_var)));
            stmts.push(l_for(
                &j_var,
                ScalarType::U32,
                lane_id(),
                var(&n_words_var),
                crate::dsl::block_ir::ForStep::Add(u32_lit(32)),
                inner,
            ));
        }
        _ => {
            // Fp8E4m3, Int8, Bf16, F16, F32
            let j_var = format!("_j_{suffix}");
            let w_off = row_idx_u64 * k_u32.clone().to_u64() + var(&j_var).to_u64();
            stmts.push(l_for(
                &j_var,
                ScalarType::U32,
                lane_id(),
                k_u32,
                crate::dsl::block_ir::ForStep::Add(u32_lit(32)),
                vec![l_fma_assign(
                    acc_var,
                    decode_global_f32(w_buf, w_off, w_enc),
                    decode_global_f32(act_buf, act_base + var(&j_var).to_u64(), act_enc),
                )],
            ));
        }
    }
}

fn round_f32_to_enc(val: BlockExpr, enc: QuantEncoding) -> BlockExpr {
    match enc {
        QuantEncoding::Bf16 => val.f32_to_bf16().bf16_to_f32(),
        QuantEncoding::F16 => val.f32_to_f16().f16_to_f32(),
        QuantEncoding::Fp8E4m3 => val.f32_to_e4m3().e4m3_to_f32(),
        _ => val,
    }
}

// ============================================================================
// 1. DenseGemv
// ============================================================================

#[expect(
    clippy::too_many_arguments,
    reason = "Builds warp-cooperative DenseGemv BlockKernel for all FormatCodecs and TileExpr epilogues."
)]
fn build_dense_gemv(
    name: &str,
    abi: KernelAbi,
    launch: LaunchGeometry,
    spec: &ContractSpec,
    rpw: u32,
    buf_encs: &BTreeMap<String, QuantEncoding>,
    scalar_encs: &BTreeMap<String, QuantEncoding>,
    pdl: PdlPolicy,
) -> BlockKernel {
    let warps = (launch.block_dim[0] / 32).max(1);
    let has_outer = spec
        .weight_codec()
        .is_some_and(FormatCodec::has_outer_scale);
    let has_scales = spec
        .weight_codec()
        .is_some_and(FormatCodec::has_block_scales);

    let mut body = Vec::new();
    if pdl.enabled {
        body.push(BlockStmt::Pdl(PdlOp::Wait));
        body.push(BlockStmt::Pdl(PdlOp::Trigger));
    }
    body.push(let_u32("_m_u", var("M").to_u32()));
    body.push(let_u32("_k_u", var("K").to_u32()));
    body.push(let_u32(
        "_row0",
        (bid_x() * u32_lit(warps) + warp_id()) * u32_lit(rpw),
    ));

    let mut r_body = Vec::new();
    for r in 0..rpw {
        let row_v = format!("_row_{r}");
        let acc_v = format!("_acc_{r}");
        let red_v = format!("_red_{r}");
        let mut row_stmts = vec![l_let_f32(&acc_v, f32_lit(0.0))];
        push_warp_dot_stmts(
            &mut row_stmts,
            &acc_v,
            "w",
            has_scales.then_some("w_scales"),
            "x",
            u64_lit(0),
            var(&row_v).to_u64(),
            var("_k_u"),
            spec.weight_enc,
            spec.act_enc,
            &format!("g{r}"),
        );
        row_stmts.push(l_let_f32(&red_v, warp_reduce_sum(var(&acc_v))));
        let out_val = if let Some(ref ep) = spec.epilogue {
            let mut accs = BTreeMap::new();
            accs.insert("acc", var(&red_v));
            if has_outer {
                accs.insert("outer_scale", load_f32("w_outer", u64_lit(0)));
            }
            let ctx = EpilogueCtx {
                accs,
                buf_encs,
                scalar_encs,
                row_expr: var(&row_v),
                group_expr: u32_lit(0),
                elem_expr: u32_lit(0),
            };
            lower_tile_expr(ep, &ctx)
        } else if has_outer {
            var(&red_v) * load_f32("w_outer", u64_lit(0))
        } else {
            var(&red_v)
        };
        row_stmts.push(l_when(
            lane_id().eq_val(u32_lit(0)),
            vec![l_store_encoded_f32(
                "out",
                var(&row_v).to_u64(),
                out_val,
                spec.out_enc,
            )],
        ));
        r_body.push(l_let_u32(&row_v, var("_row0") + u32_lit(r)));
        r_body.push(l_when(var(&row_v).lt(var("_m_u")), row_stmts));
    }

    body.push(lane_pred(var("_row0").lt(var("_m_u")), r_body));

    let mut k = mk_kernel(name, abi, launch, vec![], body);
    k.pdl = pdl;
    k
}

// ============================================================================
// 2. GroupedMoeGateUp
// ============================================================================

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "Builds warp-cooperative GroupedMoeGateUp BlockKernel for all FormatCodecs and TileExpr epilogues."
)]
fn build_grouped_moe_gate_up(
    name: &str,
    abi: KernelAbi,
    launch: LaunchGeometry,
    spec: &ContractSpec,
    rpw: u32,
    buf_encs: &BTreeMap<String, QuantEncoding>,
    scalar_encs: &BTreeMap<String, QuantEncoding>,
    pdl: PdlPolicy,
) -> BlockKernel {
    let warps = (launch.block_dim[0] / 32).max(1);
    let has_outer = spec
        .weight_codec()
        .is_some_and(FormatCodec::has_outer_scale);
    let has_scales = spec
        .weight_codec()
        .is_some_and(FormatCodec::has_block_scales);

    let mut body = Vec::new();
    if pdl.enabled {
        body.push(BlockStmt::Pdl(PdlOp::Wait));
        body.push(BlockStmt::Pdl(PdlOp::Trigger));
    }
    body.push(let_u32("_hidden_u", var("hidden").to_u32()));
    body.push(let_u32("_inter_u", var("inter").to_u32()));
    body.push(let_u32("_topk_u", var("top_k").to_u32()));
    body.push(let_u32("_total_rows", var("_topk_u") * var("_inter_u")));
    body.push(let_u32(
        "_base_idx",
        (bid_x() * u32_lit(warps) + warp_id()) * u32_lit(rpw),
    ));

    let mut lane_body = Vec::new();
    for r in 0..rpw {
        let idx_v = format!("_idx_{r}");
        let slot_v = format!("_slot_{r}");
        let n_v = format!("_n_{r}");
        let e_v = format!("_e_{r}");
        let rr_v = format!("_rr_{r}");
        let gate_acc = format!("_ga_{r}");
        let up_acc = format!("_ua_{r}");
        let gate_red = format!("_gr_{r}");
        let up_red = format!("_ur_{r}");

        let mut row_stmts = vec![
            l_let_u32(&slot_v, var(&idx_v) / var("_inter_u")),
            l_let_u32(&n_v, var(&idx_v) - var(&slot_v) * var("_inter_u")),
            l_let_u32(&e_v, load_i32("topk_ids", var(&slot_v).to_u64()).to_u32()),
            l_let_u64(
                &rr_v,
                var(&e_v).to_u64() * var("_inter_u").to_u64() + var(&n_v).to_u64(),
            ),
            l_let_f32(&gate_acc, f32_lit(0.0)),
            l_let_f32(&up_acc, f32_lit(0.0)),
        ];
        push_warp_dot_stmts(
            &mut row_stmts,
            &gate_acc,
            "gate_w",
            has_scales.then_some("gate_s"),
            "x",
            u64_lit(0),
            var(&rr_v),
            var("_hidden_u"),
            spec.weight_enc,
            spec.act_enc,
            &format!("mg{r}"),
        );
        push_warp_dot_stmts(
            &mut row_stmts,
            &up_acc,
            "up_w",
            has_scales.then_some("up_s"),
            "x",
            u64_lit(0),
            var(&rr_v),
            var("_hidden_u"),
            spec.weight_enc,
            spec.act_enc,
            &format!("mu{r}"),
        );
        let g_red = if has_outer {
            warp_reduce_sum(var(&gate_acc)) * load_f32("gate_s2", var(&e_v).to_u64())
        } else {
            warp_reduce_sum(var(&gate_acc))
        };
        let up_reduced = if has_outer {
            warp_reduce_sum(var(&up_acc)) * load_f32("up_s2", var(&e_v).to_u64())
        } else {
            warp_reduce_sum(var(&up_acc))
        };
        row_stmts.push(l_let_f32(&gate_red, g_red));
        row_stmts.push(l_let_f32(&up_red, up_reduced));

        let out_val = if let Some(ref ep) = spec.epilogue {
            let mut accs = BTreeMap::new();
            accs.insert("gate", var(&gate_red));
            accs.insert("up", var(&up_red));
            let ctx = EpilogueCtx {
                accs,
                buf_encs,
                scalar_encs,
                row_expr: var(&n_v),
                group_expr: var(&slot_v),
                elem_expr: u32_lit(0),
            };
            lower_tile_expr(ep, &ctx)
        } else {
            var(&gate_red).silu() * var(&up_red)
        };
        row_stmts.push(l_when(
            lane_id().eq_val(u32_lit(0)),
            vec![l_store_encoded_f32(
                "mid",
                var(&idx_v).to_u64(),
                out_val,
                spec.out_enc,
            )],
        ));

        lane_body.push(l_let_u32(&idx_v, var("_base_idx") + u32_lit(r)));
        lane_body.push(l_when(var(&idx_v).lt(var("_total_rows")), row_stmts));
    }

    body.push(lane_pred(
        var("_base_idx").lt(var("_total_rows")),
        lane_body,
    ));

    let mut k = mk_kernel(name, abi, launch, vec![], body);
    k.pdl = pdl;
    k
}

// ============================================================================
// 3. GroupedMoeDownCombine
// ============================================================================

#[expect(
    clippy::too_many_arguments,
    reason = "Builds warp-cooperative GroupedMoeDownCombine BlockKernel with optional round_expert and TileExpr epilogue."
)]
fn build_grouped_moe_down_combine(
    name: &str,
    abi: KernelAbi,
    launch: LaunchGeometry,
    spec: &ContractSpec,
    rpw: u32,
    buf_encs: &BTreeMap<String, QuantEncoding>,
    scalar_encs: &BTreeMap<String, QuantEncoding>,
    pdl: PdlPolicy,
) -> BlockKernel {
    let warps = (launch.block_dim[0] / 32).max(1);
    let has_outer = spec
        .weight_codec()
        .is_some_and(FormatCodec::has_outer_scale);
    let has_scales = spec
        .weight_codec()
        .is_some_and(FormatCodec::has_block_scales);

    let mut body = Vec::new();
    if pdl.enabled {
        body.push(BlockStmt::Pdl(PdlOp::Wait));
        body.push(BlockStmt::Pdl(PdlOp::Trigger));
    }
    body.push(let_u32("_hidden_u", var("hidden").to_u32()));
    body.push(let_u32("_inter_u", var("inter").to_u32()));
    body.push(let_u32("_topk_u", var("top_k").to_u32()));
    body.push(let_u32(
        "_row0",
        (bid_x() * u32_lit(warps) + warp_id()) * u32_lit(rpw),
    ));

    let mut lane_body = Vec::new();
    for r in 0..rpw {
        let d_v = format!("_d_{r}");
        let tot_v = format!("_tot_{r}");
        let slot_v = format!("_slot_{r}");
        let eid_v = format!("_eid_{r}");
        let weight_v = format!("_rw_{r}");
        let row_idx_v = format!("_rr_{r}");
        let acc_v = format!("_acc_{r}");
        let red_v = format!("_red_{r}");

        let mut s_body = vec![
            l_let_u32(&eid_v, load_i32("topk_ids", var(&slot_v).to_u64()).to_u32()),
            l_let_f32(&weight_v, load_f32("topk_weights", var(&slot_v).to_u64())),
            l_let_u64(
                &row_idx_v,
                var(&eid_v).to_u64() * var("_hidden_u").to_u64() + var(&d_v).to_u64(),
            ),
            l_let_f32(&acc_v, f32_lit(0.0)),
        ];
        push_warp_dot_stmts(
            &mut s_body,
            &acc_v,
            "down_w",
            has_scales.then_some("down_s"),
            "mid",
            var(&slot_v).to_u64() * var("_inter_u").to_u64(),
            var(&row_idx_v),
            var("_inter_u"),
            spec.weight_enc,
            spec.act_enc,
            &format!("dc{r}"),
        );
        let scaled = if has_outer {
            warp_reduce_sum(var(&acc_v)) * load_f32("down_s2", var(&eid_v).to_u64())
        } else {
            warp_reduce_sum(var(&acc_v))
        };
        let expert_val = if let Some(re) = spec.round_expert {
            round_f32_to_enc(scaled, re)
        } else {
            scaled
        };
        s_body.push(l_let_f32(&red_v, expert_val));
        s_body.push(l_fma_assign(&tot_v, var(&red_v), var(&weight_v)));

        let out_val = if let Some(ref ep) = spec.epilogue {
            let mut accs = BTreeMap::new();
            accs.insert("routed", var(&tot_v));
            let ctx = EpilogueCtx {
                accs,
                buf_encs,
                scalar_encs,
                row_expr: var(&d_v),
                group_expr: u32_lit(0),
                elem_expr: u32_lit(0),
            };
            lower_tile_expr(ep, &ctx)
        } else {
            var(&tot_v)
        };

        let row_stmts = vec![
            l_let_f32(&tot_v, f32_lit(0.0)),
            l_for_u32(&slot_v, u32_lit(0), var("_topk_u"), u32_lit(1), s_body),
            l_when(
                lane_id().eq_val(u32_lit(0)),
                vec![l_store_encoded_f32(
                    "out",
                    var(&d_v).to_u64(),
                    out_val,
                    spec.out_enc,
                )],
            ),
        ];

        lane_body.push(l_let_u32(&d_v, var("_row0") + u32_lit(r)));
        lane_body.push(l_when(var(&d_v).lt(var("_hidden_u")), row_stmts));
    }

    body.push(lane_pred(var("_row0").lt(var("_hidden_u")), lane_body));

    let mut k = mk_kernel(name, abi, launch, vec![], body);
    k.pdl = pdl;
    k
}

// ============================================================================
// 4 & 5. GroupedMoeAbsVqW1 & GroupedMoeAbsVqW2Combine
// ============================================================================

fn absvq_lut_elems(variant: AbsVqVariant) -> usize {
    match variant {
        AbsVqVariant::V4d256 => 256 * 4,
        AbsVqVariant::V8d16 => 16 * 8,
        AbsVqVariant::V8d256 => 256 * 8,
    }
}

fn push_absvq_lut_load(body: &mut Vec<BlockStmt>, variant: AbsVqVariant) {
    let n = absvq_lut_elems(variant) as u32;
    body.push(grid_stride_for(
        "_li",
        tid_x(),
        u32_lit(n),
        bdim_x(),
        vec![l_store_shared_f32(
            "s_cb",
            var("_li"),
            load_u8("cb_u8", var("_li").to_u64()).to_f32() * f32_lit(0.015_625),
            AccessScope::DisjointPerLane,
        )],
    ));
    body.push(sync_cta());
}

#[expect(
    clippy::too_many_arguments,
    reason = "AbsVQ chunk dot helper parameterized by codebook variant and buffer/base bindings."
)]
fn push_absvq_chunk_dot(
    stmts: &mut Vec<LaneStmt>,
    variant: AbsVqVariant,
    q_buf: &str,
    s_buf: &str,
    x_buf: &str,
    q_base: &str,
    s_base: &str,
    x_base: &str,
) {
    stmts.push(l_let_u32("_c0", var("_ch") << u32_lit(8)));
    match variant {
        AbsVqVariant::V4d256 => {
            stmts.push(l_let_u64(
                "_ch_q",
                var(q_base) + var("_ch").to_u64() * u64_lit(96),
            ));
            stmts.push(l_let_u32(
                "_idx0",
                load_u8(q_buf, var("_ch_q") + (lane_id() * u32_lit(2)).to_u64()).to_u32(),
            ));
            stmts.push(l_let_u32(
                "_idx1",
                load_u8(
                    q_buf,
                    var("_ch_q") + (lane_id() * u32_lit(2) + u32_lit(1)).to_u64(),
                )
                .to_u32(),
            ));
            stmts.push(l_let_u32(
                "_sgn",
                load_u8(q_buf, var("_ch_q") + u64_lit(64) + lane_id().to_u64()).to_u32(),
            ));
        }
        AbsVqVariant::V8d16 => {
            stmts.push(l_let_u64(
                "_ch_q",
                var(q_base) + var("_ch").to_u64() * u64_lit(48),
            ));
            stmts.push(l_let_u32(
                "_pb",
                load_u8(q_buf, var("_ch_q") + (lane_id() >> u32_lit(1)).to_u64()).to_u32(),
            ));
            stmts.push(l_let_u32(
                "_idx",
                select(
                    (lane_id() & u32_lit(1)).eq_val(u32_lit(0)),
                    var("_pb") & u32_lit(0x0F),
                    var("_pb") >> u32_lit(4),
                ),
            ));
            stmts.push(l_let_u32(
                "_sgn",
                load_u8(q_buf, var("_ch_q") + u64_lit(16) + lane_id().to_u64()).to_u32(),
            ));
        }
        AbsVqVariant::V8d256 => {
            stmts.push(l_let_u32(
                "_code",
                load_global(
                    q_buf,
                    ScalarType::U16,
                    var(q_base) + ((var("_c0") >> u32_lit(3)) + lane_id()).to_u64(),
                )
                .to_u32(),
            ));
            stmts.push(l_let_u32("_idx", var("_code") & u32_lit(0xFF)));
            stmts.push(l_let_u32("_sgn", var("_code") >> u32_lit(8)));
        }
    }
    stmts.push(l_let_f32(
        "_sc",
        load_f16(
            s_buf,
            var(s_base) + ((var("_c0") + lane_id() * u32_lit(8)) >> var("group_shift")).to_u64(),
        ),
    ));
    stmts.push(l_let_f32("_sub", f32_lit(0.0)));
    for lane_e in 0..8u32 {
        let cb_idx = match variant {
            AbsVqVariant::V4d256 => {
                if lane_e < 4 {
                    var("_idx0") * u32_lit(4) + u32_lit(lane_e)
                } else {
                    var("_idx1") * u32_lit(4) + u32_lit(lane_e - 4)
                }
            }
            AbsVqVariant::V8d16 | AbsVqVariant::V8d256 => {
                var("_idx") * u32_lit(8) + u32_lit(lane_e)
            }
        };
        let cv = load_shared_f32("s_cb", cb_idx, AccessScope::CrossWarp);
        let signed_cv = select(
            (var("_sgn") & u32_lit(1u32 << lane_e)).ne_val(u32_lit(0)),
            -cv.clone(),
            cv,
        );
        let xv = load_f32(
            x_buf,
            var(x_base) + (var("_c0") + lane_id() * u32_lit(8) + u32_lit(lane_e)).to_u64(),
        );
        stmts.push(l_fma_assign("_sub", signed_cv, xv));
    }
    stmts.push(l_fma_assign("_acc", var("_sub"), var("_sc")));
}

fn absvq_row_stride_expr(variant: AbsVqVariant, dim_var: &str) -> BlockExpr {
    match variant {
        AbsVqVariant::V4d256 => var("_n_chunks") * u32_lit(96),
        AbsVqVariant::V8d16 => var("_n_chunks") * u32_lit(48),
        AbsVqVariant::V8d256 => var(dim_var) >> u32_lit(3),
    }
}

fn build_grouped_moe_absvq_w1(
    name: &str,
    abi: KernelAbi,
    launch: LaunchGeometry,
    spec: &ContractSpec,
    variant: AbsVqVariant,
    buf_encs: &BTreeMap<String, QuantEncoding>,
    scalar_encs: &BTreeMap<String, QuantEncoding>,
) -> BlockKernel {
    let warps = (launch.block_dim[0] / 32).max(1);
    let shared_allocs = pack_shared_allocs(&[("s_cb", ScalarType::F32, absvq_lut_elems(variant))]);

    let mut body = Vec::new();
    push_absvq_lut_load(&mut body, variant);
    body.push(let_u32("_out_n", bid_x() * u32_lit(warps) + warp_id()));
    body.push(let_u32("_slot", bid_y()));
    body.push(let_u32("_row", bid_z()));

    let mut ch_body = Vec::new();
    push_absvq_chunk_dot(
        &mut ch_body,
        variant,
        "w1_q",
        "w1_s",
        "latent_rot",
        "_q_base",
        "_s_base",
        "_x_base",
    );

    let out_val = if let Some(ref ep) = spec.epilogue {
        let mut accs = BTreeMap::new();
        accs.insert("acc", var("_acc"));
        let ctx = EpilogueCtx {
            accs,
            buf_encs,
            scalar_encs,
            row_expr: var("_row"),
            group_expr: var("_slot"),
            elem_expr: var("_out_n"),
        };
        lower_tile_expr(ep, &ctx)
    } else {
        var("_acc")
    };

    let lane_body = vec![
        l_let_u32(
            "_eid",
            load_u32(
                "topk_ids",
                var("_row").to_u64() * var("topk").to_u64() + var("_slot").to_u64(),
            ),
        ),
        l_let_u32("_n_chunks", var("latent_dim") >> u32_lit(8)),
        l_let_u32("_row_stride", absvq_row_stride_expr(variant, "latent_dim")),
        l_let_u32("_row_scales", var("latent_dim") >> var("group_shift")),
        l_let_u64(
            "_erow",
            var("_eid").to_u64() * var("hidden_dim").to_u64() + var("_out_n").to_u64(),
        ),
        l_let_u64("_q_base", var("_erow") * var("_row_stride").to_u64()),
        l_let_u64("_s_base", var("_erow") * var("_row_scales").to_u64()),
        l_let_u64("_x_base", var("_row").to_u64() * var("latent_dim").to_u64()),
        l_let_f32("_acc", f32_lit(0.0)),
        l_for_u32("_ch", u32_lit(0), var("_n_chunks"), u32_lit(1), ch_body),
        l_assign("_acc", warp_reduce_sum(var("_acc"))),
        l_when(
            lane_id().eq_val(u32_lit(0)),
            vec![l_store_encoded_f32(
                "expert_hidden",
                (var("_row").to_u64() * var("topk").to_u64() + var("_slot").to_u64())
                    * var("hidden_dim").to_u64()
                    + var("_out_n").to_u64(),
                out_val,
                spec.out_enc,
            )],
        ),
    ];

    body.push(lane_pred(
        var("_out_n")
            .lt(var("hidden_dim"))
            .and(var("_slot").lt(var("topk")))
            .and(var("_row").lt(var("num_tokens"))),
        lane_body,
    ));

    mk_kernel(name, abi, launch, shared_allocs, body)
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "Builds AbsVQ grouped MoE W2 + weighted combine BlockKernel with shared LUT and tunable split-slot reduction."
)]
fn build_grouped_moe_absvq_w2_combine(
    name: &str,
    abi: KernelAbi,
    launch: LaunchGeometry,
    spec: &ContractSpec,
    variant: AbsVqVariant,
    split_slot: u32,
    buf_encs: &BTreeMap<String, QuantEncoding>,
    scalar_encs: &BTreeMap<String, QuantEncoding>,
) -> BlockKernel {
    let warps = (launch.block_dim[0] / 32).max(1);
    let split_slot = split_slot.clamp(1, warps);
    let out_per_cta = (warps / split_slot).max(1);
    let active_warps = out_per_cta * split_slot;

    let mut alloc_specs = vec![("s_cb", ScalarType::F32, absvq_lut_elems(variant))];
    if split_slot > 1 {
        alloc_specs.push(("sh_part", ScalarType::F32, active_warps as usize));
    }
    let shared_allocs = pack_shared_allocs(&alloc_specs);

    let mut body = Vec::new();
    push_absvq_lut_load(&mut body, variant);
    body.push(let_u32("_sg", warp_id()));
    body.push(let_u32("_local_d", var("_sg") / u32_lit(split_slot)));
    body.push(let_u32(
        "_slot_part",
        var("_sg") - var("_local_d") * u32_lit(split_slot),
    ));
    body.push(let_u32(
        "_out_d",
        bid_x() * u32_lit(out_per_cta) + var("_local_d"),
    ));
    body.push(let_u32("_row", bid_y()));
    body.push(let_f32("_total", f32_lit(0.0)));

    let mut ch_body = Vec::new();
    push_absvq_chunk_dot(
        &mut ch_body,
        variant,
        "w2_q",
        "w2_s",
        "hidden_rot",
        "_q_base",
        "_s_base",
        "_h_base",
    );

    let slot_body = vec![
        l_let_u64(
            "_slot_idx",
            var("_row").to_u64() * var("topk").to_u64() + var("_slot").to_u64(),
        ),
        l_let_u32("_eid", load_u32("topk_ids", var("_slot_idx"))),
        l_let_f32("_weight", load_f32("topk_weights", var("_slot_idx"))),
        l_let_u64(
            "_erow",
            var("_eid").to_u64() * var("latent_dim").to_u64() + var("_out_d").to_u64(),
        ),
        l_let_u64("_q_base", var("_erow") * var("_row_stride").to_u64()),
        l_let_u64("_s_base", var("_erow") * var("_row_scales").to_u64()),
        l_let_u64("_h_base", var("_slot_idx") * var("hidden_dim").to_u64()),
        l_let_f32("_acc", f32_lit(0.0)),
        l_for_u32("_ch", u32_lit(0), var("_n_chunks"), u32_lit(1), ch_body),
        l_fma_assign("_total", var("_acc"), var("_weight")),
    ];

    let in_bounds = var("_sg")
        .lt(u32_lit(active_warps))
        .and(var("_out_d").lt(var("latent_dim")))
        .and(var("_row").lt(var("num_tokens")));

    body.push(lane_pred(
        in_bounds.clone(),
        vec![
            l_let_u32("_n_chunks", var("hidden_dim") >> u32_lit(8)),
            l_let_u32("_row_stride", absvq_row_stride_expr(variant, "hidden_dim")),
            l_let_u32("_row_scales", var("hidden_dim") >> var("group_shift")),
            l_for(
                "_slot",
                ScalarType::U32,
                var("_slot_part"),
                var("topk"),
                crate::dsl::block_ir::ForStep::Add(u32_lit(split_slot)),
                slot_body,
            ),
            l_assign("_total", warp_reduce_sum(var("_total"))),
        ],
    ));

    let epilogue_out = |combined: BlockExpr| -> BlockExpr {
        if let Some(ref ep) = spec.epilogue {
            let mut accs = BTreeMap::new();
            accs.insert("routed", combined);
            let ctx = EpilogueCtx {
                accs,
                buf_encs,
                scalar_encs,
                row_expr: var("_row"),
                group_expr: u32_lit(0),
                elem_expr: var("_out_d"),
            };
            lower_tile_expr(ep, &ctx)
        } else {
            combined
        }
    };

    if split_slot > 1 {
        body.push(lane_pred(
            lane_id()
                .eq_val(u32_lit(0))
                .and(var("_sg").lt(u32_lit(active_warps))),
            vec![l_store_shared_f32(
                "sh_part",
                var("_local_d") * u32_lit(split_slot) + var("_slot_part"),
                var("_total"),
                AccessScope::DisjointPerLane,
            )],
        ));
        body.push(sync_cta());
        let mut combine_stmts = vec![l_let_f32("_combined", var("_total"))];
        for p in 1..split_slot {
            combine_stmts.push(l_add_assign(
                "_combined",
                load_shared_f32(
                    "sh_part",
                    var("_local_d") * u32_lit(split_slot) + u32_lit(p),
                    AccessScope::CrossWarp,
                ),
            ));
        }
        combine_stmts.push(l_store_encoded_f32(
            "latent_out",
            var("_row").to_u64() * var("latent_dim").to_u64() + var("_out_d").to_u64(),
            epilogue_out(var("_combined")),
            spec.out_enc,
        ));
        body.push(lane_pred(
            var("_slot_part")
                .eq_val(u32_lit(0))
                .and(lane_id().eq_val(u32_lit(0)))
                .and(in_bounds),
            combine_stmts,
        ));
    } else {
        body.push(lane_pred(
            lane_id().eq_val(u32_lit(0)).and(in_bounds),
            vec![l_store_encoded_f32(
                "latent_out",
                var("_row").to_u64() * var("latent_dim").to_u64() + var("_out_d").to_u64(),
                epilogue_out(var("_total")),
                spec.out_enc,
            )],
        ));
    }

    mk_kernel(name, abi, launch, shared_allocs, body)
}

// ============================================================================
// 6. TiledGemm
// ============================================================================

fn build_tiled_gemm(
    name: &str,
    abi: KernelAbi,
    launch: LaunchGeometry,
    spec: &ContractSpec,
    buf_encs: &BTreeMap<String, QuantEncoding>,
    scalar_encs: &BTreeMap<String, QuantEncoding>,
    pdl: PdlPolicy,
) -> BlockKernel {
    let warps = (launch.block_dim[0] / 32).max(1);
    let has_outer = spec
        .weight_codec()
        .is_some_and(FormatCodec::has_outer_scale);
    let has_scales = spec
        .weight_codec()
        .is_some_and(FormatCodec::has_block_scales);

    let mut body = Vec::new();
    if pdl.enabled {
        body.push(BlockStmt::Pdl(PdlOp::Wait));
        body.push(BlockStmt::Pdl(PdlOp::Trigger));
    }
    body.push(let_u32("_m_u", var("M").to_u32()));
    body.push(let_u32("_n_u", var("N").to_u32()));
    body.push(let_u32("_k_u", var("K").to_u32()));
    body.push(let_u32("_row", bid_y()));
    body.push(early_return_if(var("_row").ge(var("_m_u"))));
    body.push(let_u32("_col", bid_x() * u32_lit(warps) + warp_id()));

    let mut lane_body = vec![l_let_f32("_acc", f32_lit(0.0))];
    push_warp_dot_stmts(
        &mut lane_body,
        "_acc",
        "b",
        has_scales.then_some("b_scales"),
        "a",
        var("_row").to_u64() * var("_k_u").to_u64(),
        var("_col").to_u64(),
        var("_k_u"),
        spec.weight_enc,
        spec.act_enc,
        "tg",
    );
    lane_body.push(l_let_f32("_val", warp_reduce_sum(var("_acc"))));
    let out_val = if let Some(ref ep) = spec.epilogue {
        let mut accs = BTreeMap::new();
        accs.insert("acc", var("_val"));
        if has_outer {
            accs.insert("outer_scale", load_f32("b_outer", u64_lit(0)));
        }
        let ctx = EpilogueCtx {
            accs,
            buf_encs,
            scalar_encs,
            row_expr: var("_row"),
            group_expr: u32_lit(0),
            elem_expr: var("_col"),
        };
        lower_tile_expr(ep, &ctx)
    } else if has_outer {
        var("_val") * load_f32("b_outer", u64_lit(0))
    } else {
        var("_val")
    };
    lane_body.push(l_when(
        lane_id().eq_val(u32_lit(0)),
        vec![l_store_encoded_f32(
            "c",
            var("_row").to_u64() * var("_n_u").to_u64() + var("_col").to_u64(),
            out_val,
            spec.out_enc,
        )],
    ));

    body.push(lane_pred(var("_col").lt(var("_n_u")), lane_body));

    let mut k = mk_kernel(name, abi, launch, vec![], body);
    k.pdl = pdl;
    k
}

// ============================================================================
// 7. Conv2d (NHWC direct & oc16_ic4 packed weights)
// ============================================================================

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "Builds portable NHWC 2D convolution BlockKernel supporting arbitrary encodings, packed weights, and TileExpr epilogues."
)]
fn build_conv2d(
    name: &str,
    abi: KernelAbi,
    launch: LaunchGeometry,
    spec: &ContractSpec,
    kernel_h: usize,
    kernel_w: usize,
    stride: usize,
    pad: usize,
    packed_weights: bool,
    buf_encs: &BTreeMap<String, QuantEncoding>,
    scalar_encs: &BTreeMap<String, QuantEncoding>,
) -> BlockKernel {
    let k_area_i32 = i32::try_from(kernel_h * kernel_w).unwrap_or(0);
    let stride_i32 = i32::try_from(stride).unwrap_or(1);
    let pad_i32 = i32::try_from(pad).unwrap_or(0);
    let mut lane_body = vec![
        l_let_i32("_oh", var("_row") / var("out_w")),
        l_let_i32("_ow", var("_row") - var("_oh") * var("out_w")),
        l_let_i32("_k_tot", i32_lit(k_area_i32) * var("in_ch")),
        l_let_f32("_acc", f32_lit(0.0)),
    ];

    if packed_weights {
        // Offline VNNI/dp4a oc16_ic4 layout: [ceil(out_ch/16), kh*kw*ceil(in_ch/4), 16, 4].
        lane_body.push(l_let_u32("_oc_blk", var("_oc").to_u32() >> u32_lit(4)));
        lane_body.push(l_let_u32("_oc_rem", var("_oc").to_u32() & u32_lit(15)));
        lane_body.push(l_let_u32(
            "_ic4",
            (var("in_ch").to_u32() + u32_lit(3)) >> u32_lit(2),
        ));
        lane_body.push(l_let_u32(
            "_k4_tot",
            u32_lit((kernel_h * kernel_w) as u32) * var("_ic4"),
        ));
        lane_body.push(l_let_u64(
            "_w_blk_base",
            var("_oc_blk").to_u64() * var("_k4_tot").to_u64() * u64_lit(64),
        ));
    }

    for ky in 0..kernel_h {
        let tap_y = i32::try_from(ky).unwrap_or(0);
        let row_y = format!("_iy_{ky}");
        lane_body.push(l_let_i32(
            &row_y,
            var("_oh") * i32_lit(stride_i32) + i32_lit(tap_y) - i32_lit(pad_i32),
        ));
        for kx in 0..kernel_w {
            let tap_x = i32::try_from(kx).unwrap_or(0);
            let col_x = format!("_ix_{ky}_{kx}");
            lane_body.push(l_let_i32(
                &col_x,
                var("_ow") * i32_lit(stride_i32) + i32_lit(tap_x) - i32_lit(pad_i32),
            ));
            let k_idx = (ky * kernel_w + kx) as u32;
            let x_base_expr =
                (var(&row_y) * var("in_w") + var(&col_x)).to_u64() * var("in_ch").to_u64();
            let w_idx_expr = if packed_weights {
                let packed_k_idx = u32_lit(k_idx) * var("_ic4") + (var("_ic") >> u32_lit(2));
                var("_w_blk_base")
                    + packed_k_idx.to_u64() * u64_lit(64)
                    + var("_oc_rem").to_u64() * u64_lit(4)
                    + (var("_ic") & u32_lit(3)).to_u64()
            } else {
                var("_oc").to_u64() * var("_k_tot").to_u64()
                    + u64_lit(u64::from(k_idx)) * var("in_ch").to_u64()
                    + var("_ic").to_u64()
            };
            let ic_loop = l_for_u32(
                "_ic",
                u32_lit(0),
                var("in_ch").to_u32(),
                u32_lit(1),
                vec![l_fma_assign(
                    "_acc",
                    decode_global_f32("x", var("_x_base") + var("_ic").to_u64(), spec.act_enc),
                    decode_global_f32("w", w_idx_expr, spec.weight_enc),
                )],
            );
            let in_bounds = var(&row_y)
                .ge(i32_lit(0))
                .and(var(&row_y).lt(var("in_h")))
                .and(var(&col_x).ge(i32_lit(0)))
                .and(var(&col_x).lt(var("in_w")));
            lane_body.push(l_when(
                in_bounds,
                vec![l_let_u64("_x_base", x_base_expr), ic_loop],
            ));
        }
    }

    let out_val = if let Some(ref ep) = spec.epilogue {
        let mut accs = BTreeMap::new();
        accs.insert("acc", var("_acc"));
        let ctx = EpilogueCtx {
            accs,
            buf_encs,
            scalar_encs,
            row_expr: var("_row"),
            group_expr: u32_lit(0),
            elem_expr: var("_oc"),
        };
        lower_tile_expr(ep, &ctx)
    } else {
        var("_acc")
    };
    lane_body.push(l_store_encoded_f32(
        "out",
        var("_row").to_u64() * var("out_ch").to_u64() + var("_oc").to_u64(),
        out_val,
        spec.out_enc,
    ));

    let body = vec![
        let_i32("_row", bid_y().to_i32()),
        let_i32("_pixels", var("out_h") * var("out_w")),
        early_return_if(var("_row").ge(var("_pixels"))),
        let_i32("_oc", (bid_x() * bdim_x() + tid_x()).to_i32()),
        lane_pred(var("_oc").lt(var("out_ch")), lane_body),
    ];

    mk_kernel(name, abi, launch, vec![], body)
}

#[cfg(test)]
mod tests {
    use crate::{
        dsl::{
            TargetArch,
            eval_block_ir::{EvalPrecision, EvalScalar, eval_block_ir},
            lower_to_block_ir::try_lower_to_block_ir,
            lowered_verifier::{verify_emitted_abi, verify_emitted_kernel},
            mistral5_suite_programs,
        },
        lang::parse_lam,
    };

    #[cfg_attr(
        not(all(
            feature = "backend-cuda",
            feature = "backend-metal",
            feature = "backend-vulkan",
            feature = "backend-rocm"
        )),
        ignore = "requires backend-cuda, backend-metal, backend-vulkan, backend-rocm"
    )]
    #[test]
    fn all_contract_stdlib_geometries_lower_through_block_ir_and_verify_abi() {
        let mut progs = parse_lam(include_str!("../../../../stdlib/contract_descriptors.lam"))
            .expect("parse contract_descriptors.lam");
        for p in parse_lam(include_str!("../../../../stdlib/vision.lam")).expect("parse vision.lam")
        {
            if matches!(p.body, crate::dsl::KernelBody::Contract(_)) {
                progs.push(p);
            }
        }
        for p in mistral5_suite_programs() {
            if matches!(p.body, crate::dsl::KernelBody::Contract(_)) {
                progs.push(p);
            }
        }
        assert!(progs.len() >= 13);

        for prog in &progs {
            let (bk, _report) = try_lower_to_block_ir(prog)
                .unwrap_or_else(|| panic!("expected `{}` to lower through BlockIr", prog.name))
                .unwrap_or_else(|e| panic!("BlockIr 4-pass error for `{}`: {e:#}", prog.name));
            assert_ne!(bk.name, "");

            for arch in [
                TargetArch::CudaSm120a,
                TargetArch::CudaSm89,
                TargetArch::Metal,
                TargetArch::VulkanCoopMat,
                TargetArch::RocmGfx1201,
            ] {
                let adapted = prog.adapted_for(arch);
                let emitted = adapted
                    .emit(arch)
                    .unwrap_or_else(|e| panic!("emit `{}` for {arch}: {e:#}", prog.name));
                assert!(emitted.source.contains(&emitted.entry_symbol));
                if matches!(
                    arch,
                    TargetArch::CudaSm120a | TargetArch::Metal | TargetArch::VulkanCoopMat
                ) {
                    let vrep = verify_emitted_kernel(&emitted);
                    assert!(
                        vrep.passed,
                        "verify_emitted_kernel failed for `{}` on {arch}: {:?}",
                        prog.name, vrep.hazards
                    );
                    if !matches!(
                        (arch, &adapted.body),
                        (TargetArch::CudaSm120a, _) if adapted.schedule.pdl.wait_after_preload
                    ) {
                        let arep = verify_emitted_abi(&adapted, &emitted);
                        assert!(
                            arep.passed,
                            "verify_emitted_abi failed for `{}` on {arch}: {:?}",
                            prog.name, arep.hazards
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn contract_conv2d_f32_eval_block_ir_matches_reference() {
        let progs =
            parse_lam(include_str!("../../../../stdlib/vision.lam")).expect("parse vision.lam");
        let prog = progs
            .iter()
            .find(|p| p.name == "vision_conv2d_f32_k3s1_bias_relu")
            .expect("vision_conv2d_f32_k3s1_bias_relu");
        let (bk, _) = try_lower_to_block_ir(prog).unwrap().unwrap();

        let (height, width, c_in, c_out) = (3usize, 3usize, 2usize, 4usize);
        let x: Vec<f32> = (0..height * width * c_in)
            .map(|i| (i as f32) * 0.1 - 0.3)
            .collect();
        let w: Vec<f32> = (0..c_out * 9 * c_in)
            .map(|i| ((i % 7) as f32 - 3.0) * 0.05)
            .collect();
        let bias: Vec<f32> = vec![-0.1, 0.2, 0.0, 0.15];

        let mut expected = vec![0.0f32; height * width * c_out];
        for oh in 0..height {
            for ow in 0..width {
                for oc in 0..c_out {
                    let mut acc = 0.0f64;
                    for ky in 0..3usize {
                        if let Some(iy) = (oh + ky).checked_sub(1)
                            && iy < height
                        {
                            for kx in 0..3usize {
                                if let Some(ix) = (ow + kx).checked_sub(1)
                                    && ix < width
                                {
                                    let xb = (iy * width + ix) * c_in;
                                    let wb = oc * 9 * c_in + (ky * 3 + kx) * c_in;
                                    for ic in 0..c_in {
                                        acc += f64::from(x[xb + ic]) * f64::from(w[wb + ic]);
                                    }
                                }
                            }
                        }
                    }
                    expected[(oh * width + ow) * c_out + oc] =
                        ((acc + f64::from(bias[oc])).max(0.0)) as f32;
                }
            }
        }

        let to_bytes = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|f| f.to_le_bytes()).collect() };
        let mut x_b = to_bytes(&x);
        let mut w_b = to_bytes(&w);
        let mut out_b = vec![0u8; height * width * c_out * 4];
        let mut bias_b = to_bytes(&bias);
        let mut bufs: [&mut [u8]; 4] = [&mut x_b, &mut w_b, &mut out_b, &mut bias_b];
        let h_i32 = i32::try_from(height).unwrap();
        let w_i32 = i32::try_from(width).unwrap();
        let scalars = [
            EvalScalar::I32(h_i32),
            EvalScalar::I32(w_i32),
            EvalScalar::I32(i32::try_from(c_in).unwrap()),
            EvalScalar::I32(i32::try_from(c_out).unwrap()),
            EvalScalar::I32(h_i32),
            EvalScalar::I32(w_i32),
        ];

        eval_block_ir(
            &bk,
            &mut bufs,
            &scalars,
            [1, (height * width) as u32, 1],
            bk.launch.block_dim,
            EvalPrecision::F64,
        )
        .expect("eval conv2d");

        let got: Vec<f32> = out_b
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect();
        for (a, b) in got.iter().zip(&expected) {
            assert!((a - b).abs() < 1e-5, "conv2d mismatch: got={a} exp={b}");
        }
    }
}
