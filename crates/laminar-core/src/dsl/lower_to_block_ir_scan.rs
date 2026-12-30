//! Universal `BlockIr` lowering for [`crate::dsl::scan_ir::ScanSpec`] (`KernelBody::Scan`).
//!
//! Lowers all portable `ScanSpec` families into 4-pass-verified [`BlockKernel`]s:
//! - [`ScanKind::LinearRecurrence`] (`Sequential`, any `householder_rank >= 1`, arbitrary `TileExpr` epilogue)
//! - [`ScanKind::CausalConv1d`]:
//!   - [`ScanExecMode::Sequential`] (any `kernel_size`, `dilation`, encodings, PDL preload, `TileExpr` epilogue)
//!   - [`ScanExecMode::Parallel`] (`rows_per_block`, any `kernel_size`, `dilation`, `TileExpr` epilogue)
//!   - [`ScanExecMode::UpdateStateOnly`] (pure sliding-window state shift)
//!   - [`ScanExecMode::VerifyHistory`] (when `branch_parent_buf.is_none()`)
//!   - [`ScanExecMode::InPlaceSnapshots`] (`ml5_gdp_conv1d_silu`: strided in-place conv + optional snapshots)
//! - [`ScanKind::DeltaRule`] (`Sequential` without Qwen4 `b_in` / CUDA-GDN-prelude pointer tables,
//!   supporting `householder_rank in 1..=4` and `state_enc in {F32, F16, Bf16, Fp8E4m3}`, including
//!   Mistral 5 `ml5_gdp_delta_householder3`).
//!
//! CUDA-specific raw device-pointer-table indirect modes (`BatchIndirect`, `BatchVerifyIndirect`,
//! `VerifyRecord`, `CommitReplay`, `CommitReplayBatch`, `CommitReplayMultiSlot`), nullable
//! `branch_parent_buf`, and Qwen4 GDN prelude-coupled `DeltaRule` (`b_in` present) cleanly return
//! `None` so callers keep their specialized CUDA paths.

use std::collections::BTreeMap;

use crate::dsl::{
    abi::KernelAbi,
    block_dsl::{
        bdim_x, bid_x, bid_y, early_return_if, f32_lit, fma, i32_lit, l_add_assign, l_assign,
        l_for_u32, l_let_f32, l_let_i32, l_let_u32, l_let_u64, l_local_array, l_store_bf16,
        l_store_local, l_store_shared_f32, l_when, lane_id, lane_pred, let_f32, let_u32, let_u64,
        load_bf16, load_f32, load_local_f32, load_shared_f32, mk_kernel, select, store_shared_f32,
        sync_cta, tid_x, u32_lit, u64_lit, uniform_for_u32, var, warp_id, warp_reduce_sum,
    },
    block_ir::{BlockExpr, BlockKernel, BlockStmt, LaneStmt, LaunchGeometry, PdlOp, ScalarType},
    epilogue_expr::TileParam,
    lower_to_block_ir_epilogue::{
        EpilogueCtx, decode_global_f32, l_store_encoded_f32, lower_tile_expr,
        tile_expr_is_block_ir_lowerable,
    },
    lower_to_block_ir_phase4::pack_shared_allocs,
    memory_model::AccessScope,
    scan_ir::{ScanExecMode, ScanKind, ScanSpec},
    schedule::PdlPolicy,
    spec::QuantEncoding,
};

/// Attempts to lower a [`ScanSpec`] into a universal [`BlockKernel`].
///
/// Returns `None` for CUDA-specific pointer-indirection / GDN-prelude modes that cannot be
/// expressed without raw `u64 -> T*` pointer casts or nullable pointer checks.
#[expect(
    clippy::too_many_lines,
    reason = "Dispatches all portable ScanKind and ScanExecMode variants onto universal BlockIr builders."
)]
#[must_use]
pub(crate) fn try_build_scan_block_kernel(
    name: &str,
    abi: KernelAbi,
    mut launch: LaunchGeometry,
    spec: &ScanSpec,
    pdl: PdlPolicy,
) -> Option<BlockKernel> {
    if let Some(ref ep) = spec.epilogue
        && !tile_expr_is_block_ir_lowerable(ep)
    {
        return None;
    }

    let mut buf_encs = BTreeMap::new();
    let mut scalar_encs = BTreeMap::new();
    for p in &spec.params {
        match p {
            TileParam::Buffer { name, encoding, .. } => {
                buf_encs.insert(name.clone(), *encoding);
            }
            TileParam::Scalar { name, encoding } => {
                scalar_encs.insert(name.clone(), *encoding);
            }
        }
    }

    let threads = launch.block_dim[0].max(32);
    launch.block_dim = [threads, 1, 1];
    let default_gx = (spec.nominal_channels as u32).div_ceil(threads).max(1);

    match spec.kind {
        ScanKind::LinearRecurrence => {
            if spec.mode != ScanExecMode::Sequential {
                return None;
            }
            launch.default_grid = [default_gx, 1, 1];
            Some(build_linear_recurrence(
                name,
                abi,
                launch,
                spec,
                &buf_encs,
                &scalar_encs,
                pdl,
            ))
        }
        ScanKind::CausalConv1d => match spec.mode {
            ScanExecMode::Sequential => {
                launch.default_grid = [default_gx, 1, 1];
                Some(build_conv1d_sequential(
                    name,
                    abi,
                    launch,
                    spec,
                    &buf_encs,
                    &scalar_encs,
                    pdl,
                ))
            }
            ScanExecMode::Parallel { rows_per_block } => {
                let gx = (spec.nominal_rows as u32).div_ceil(rows_per_block).max(1);
                launch.default_grid = [gx, default_gx, 1];
                Some(build_conv1d_parallel(
                    name,
                    abi,
                    launch,
                    spec,
                    rows_per_block,
                    &buf_encs,
                    &scalar_encs,
                ))
            }
            ScanExecMode::UpdateStateOnly => {
                launch.default_grid = [default_gx, 1, 1];
                Some(build_conv1d_update_state(name, abi, launch, spec))
            }
            ScanExecMode::VerifyHistory if spec.branch_parent_buf.is_none() => {
                launch.default_grid = [default_gx, 1, 1];
                Some(build_conv1d_verify_history(
                    name,
                    abi,
                    launch,
                    spec,
                    &buf_encs,
                    &scalar_encs,
                    pdl,
                ))
            }
            ScanExecMode::InPlaceSnapshots => {
                launch.default_grid = [default_gx, 1, 1];
                Some(build_conv1d_in_place_snapshots(
                    name,
                    abi,
                    launch,
                    spec,
                    &buf_encs,
                    &scalar_encs,
                ))
            }
            ScanExecMode::VerifyHistory
            | ScanExecMode::BatchIndirect { .. }
            | ScanExecMode::BatchVerifyIndirect { .. }
            | ScanExecMode::VerifyRecord
            | ScanExecMode::CommitReplay
            | ScanExecMode::CommitReplayBatch
            | ScanExecMode::CommitReplayMultiSlot => None,
        },
        ScanKind::DeltaRule => {
            if spec.mode != ScanExecMode::Sequential
                || buf_encs.contains_key("b_in")
                || !(1..=4).contains(&spec.householder_rank)
            {
                return None;
            }
            launch.block_dim = [128, 1, 1];
            launch.default_grid = [spec.nominal_channels.clamp(1, 256) as u32, 1, 1];
            Some(build_delta_rule(
                name,
                abi,
                launch,
                spec,
                &buf_encs,
                &scalar_encs,
                pdl,
            ))
        }
    }
}

fn eval_scan_epilogue(
    spec: &ScanSpec,
    buf_encs: &BTreeMap<String, QuantEncoding>,
    scalar_encs: &BTreeMap<String, QuantEncoding>,
    acc: BlockExpr,
    row_expr: BlockExpr,
    elem_expr: BlockExpr,
) -> BlockExpr {
    let Some(ref ep) = spec.epilogue else {
        return acc;
    };
    let mut accs = BTreeMap::new();
    accs.insert("acc", acc);
    let ctx = EpilogueCtx {
        accs,
        buf_encs,
        scalar_encs,
        row_expr,
        group_expr: u32_lit(0),
        elem_expr,
    };
    lower_tile_expr(ep, &ctx)
}

fn conv_dot_local(k: usize, dilation: usize, x_cur: BlockExpr) -> BlockExpr {
    let mut expr = load_local_f32("_sw", u32_lit((k - 1) as u32)) * x_cur;
    for tap in (0..(k - 1)).rev() {
        let s_idx = (tap * dilation) as u32;
        expr = fma(
            load_local_f32("_sw", u32_lit(tap as u32)),
            load_local_f32("_s", u32_lit(s_idx)),
            expr,
        );
    }
    expr
}

fn is_weight_ro(spec: &ScanSpec, buf_name: &str) -> bool {
    spec.params.iter().any(|p| {
        matches!(
            p,
            TileParam::Buffer { name, role, .. }
                if name == buf_name && role.safe_before_pdl_wait()
        )
    })
}

fn build_linear_recurrence(
    name: &str,
    abi: KernelAbi,
    launch: LaunchGeometry,
    spec: &ScanSpec,
    buf_encs: &BTreeMap<String, QuantEncoding>,
    scalar_encs: &BTreeMap<String, QuantEncoding>,
    pdl: PdlPolicy,
) -> BlockKernel {
    let in_buf = spec.input_buf.as_str();
    let decay_buf = spec.decay_buf.as_deref().expect("validated decay_buf");
    let st_buf = spec.state_buf.as_deref().expect("validated state_buf");
    let out_buf = spec.output_buf.as_deref().expect("validated output_buf");
    let in_enc = spec.primary_encoding();
    let decay_enc = buf_encs
        .get(decay_buf)
        .copied()
        .unwrap_or(QuantEncoding::F32);
    let st_enc = spec.state_encoding();
    let out_enc = spec.output_encoding();
    let ch_p = spec.channels_param.as_str();
    let rows_p = spec.rows_param.as_deref().expect("validated rows");
    let rank = spec.householder_rank.max(1);

    let mut body = Vec::new();
    if pdl.enabled {
        body.push(BlockStmt::Pdl(PdlOp::Wait));
        body.push(BlockStmt::Pdl(PdlOp::Trigger));
    }
    body.push(let_u32("_c", bid_x() * bdim_x() + tid_x()));
    body.push(let_u32("_ch_u", var(ch_p).to_u32()));
    body.push(let_u32("_rows_u", var(rows_p).to_u32()));

    let mut r_body = vec![
        l_let_u64(
            "_off",
            var("_r").to_u64() * var("_ch_u").to_u64() + var("_c").to_u64(),
        ),
        l_let_f32("_x_cur", decode_global_f32(in_buf, var("_off"), in_enc)),
        l_let_f32(
            "_d_cur",
            decode_global_f32(decay_buf, var("_off"), decay_enc),
        ),
    ];
    if rank == 1 {
        r_body.push(l_assign("_h", fma(var("_d_cur"), var("_h"), var("_x_cur"))));
    } else {
        let inv_r = 1.0f32 / (rank as f32);
        for _ in 0..rank {
            r_body.push(l_assign(
                "_h",
                fma(var("_d_cur"), var("_h"), var("_x_cur") * f32_lit(inv_r)),
            ));
        }
    }
    let out_val = eval_scan_epilogue(
        spec,
        buf_encs,
        scalar_encs,
        var("_h"),
        var("_r"),
        var("_off"),
    );
    r_body.push(l_store_encoded_f32(out_buf, var("_off"), out_val, out_enc));

    body.push(lane_pred(
        var("_c").lt(var("_ch_u")),
        vec![
            l_let_f32("_h", decode_global_f32(st_buf, var("_c").to_u64(), st_enc)),
            l_for_u32("_r", u32_lit(0), var("_rows_u"), u32_lit(1), r_body),
            l_store_encoded_f32(st_buf, var("_c").to_u64(), var("_h"), st_enc),
        ],
    ));

    let mut k = mk_kernel(name, abi, launch, vec![], body);
    k.pdl = pdl;
    k
}

#[expect(
    clippy::too_many_lines,
    reason = "Builds PDL-safe sequential causal/dilated Conv1d BlockKernel with arbitrary K, dilation, encodings, and TileExpr epilogue."
)]
fn build_conv1d_sequential(
    name: &str,
    abi: KernelAbi,
    launch: LaunchGeometry,
    spec: &ScanSpec,
    buf_encs: &BTreeMap<String, QuantEncoding>,
    scalar_encs: &BTreeMap<String, QuantEncoding>,
    pdl: PdlPolicy,
) -> BlockKernel {
    let in_buf = spec.input_buf.as_str();
    let w_buf = spec.weight_buf.as_deref().expect("validated weight");
    let st_buf = spec.state_buf.as_deref().expect("validated state");
    let out_buf = spec.output_buf.as_deref().expect("validated output");
    let in_enc = spec.primary_encoding();
    let w_enc = buf_encs.get(w_buf).copied().unwrap_or(QuantEncoding::Bf16);
    let st_enc = spec.state_encoding();
    let out_enc = spec.output_encoding();
    let ch_p = spec.channels_param.as_str();
    let rows_p = spec.rows_param.as_deref().expect("validated rows");
    let k = spec.kernel_size;
    let dil = spec.dilation;
    let st_len = spec.state_len();

    let mut body = vec![
        let_u32("_c", bid_x() * bdim_x() + tid_x()),
        let_u32("_ch_u", var(ch_p).to_u32()),
        let_u32("_rows_u", var(rows_p).to_u32()),
        crate::dsl::block_dsl::local_array("_sw", ScalarType::F32, k),
    ];

    let preload_weights = || {
        let mut w_loads = Vec::with_capacity(k);
        for i in 0..k {
            w_loads.push(l_store_local(
                "_sw",
                ScalarType::F32,
                u32_lit(i as u32),
                decode_global_f32(
                    w_buf,
                    var("_c").to_u64() * u64_lit(k as u64) + u64_lit(i as u64),
                    w_enc,
                ),
            ));
        }
        lane_pred(var("_c").lt(var("_ch_u")), w_loads)
    };

    if pdl.enabled && is_weight_ro(spec, w_buf) {
        body.push(preload_weights());
        body.push(BlockStmt::Pdl(PdlOp::Wait));
        body.push(BlockStmt::Pdl(PdlOp::Trigger));
    } else {
        if pdl.enabled {
            body.push(BlockStmt::Pdl(PdlOp::Wait));
            body.push(BlockStmt::Pdl(PdlOp::Trigger));
        }
        body.push(preload_weights());
    }

    let mut lane_body = vec![l_local_array("_s", ScalarType::F32, st_len)];
    for i in 0..st_len {
        lane_body.push(l_store_local(
            "_s",
            ScalarType::F32,
            u32_lit(i as u32),
            decode_global_f32(
                st_buf,
                u64_lit(i as u64) * var("_ch_u").to_u64() + var("_c").to_u64(),
                st_enc,
            ),
        ));
    }

    let mut r_body = vec![
        l_let_u64(
            "_off",
            var("_r").to_u64() * var("_ch_u").to_u64() + var("_c").to_u64(),
        ),
        l_let_f32("_x_cur", decode_global_f32(in_buf, var("_off"), in_enc)),
        l_let_f32("_acc", conv_dot_local(k, dil, var("_x_cur"))),
    ];
    let out_val = eval_scan_epilogue(
        spec,
        buf_encs,
        scalar_encs,
        var("_acc"),
        var("_r"),
        var("_off"),
    );
    r_body.push(l_store_encoded_f32(out_buf, var("_off"), out_val, out_enc));
    for i in 0..(st_len - 1) {
        r_body.push(l_store_local(
            "_s",
            ScalarType::F32,
            u32_lit(i as u32),
            load_local_f32("_s", u32_lit((i + 1) as u32)),
        ));
    }
    r_body.push(l_store_local(
        "_s",
        ScalarType::F32,
        u32_lit((st_len - 1) as u32),
        var("_x_cur"),
    ));
    lane_body.push(l_for_u32(
        "_r",
        u32_lit(0),
        var("_rows_u"),
        u32_lit(1),
        r_body,
    ));
    for i in 0..st_len {
        lane_body.push(l_store_encoded_f32(
            st_buf,
            u64_lit(i as u64) * var("_ch_u").to_u64() + var("_c").to_u64(),
            load_local_f32("_s", u32_lit(i as u32)),
            st_enc,
        ));
    }
    body.push(lane_pred(var("_c").lt(var("_ch_u")), lane_body));

    let mut kernel = mk_kernel(name, abi, launch, vec![], body);
    kernel.pdl = pdl;
    kernel
}

fn build_conv1d_parallel(
    name: &str,
    abi: KernelAbi,
    launch: LaunchGeometry,
    spec: &ScanSpec,
    rows_per_block: u32,
    buf_encs: &BTreeMap<String, QuantEncoding>,
    scalar_encs: &BTreeMap<String, QuantEncoding>,
) -> BlockKernel {
    let in_buf = spec.input_buf.as_str();
    let w_buf = spec.weight_buf.as_deref().expect("validated weight");
    let st_buf = spec.state_buf.as_deref().expect("validated state");
    let out_buf = spec.output_buf.as_deref().expect("validated output");
    let in_enc = spec.primary_encoding();
    let w_enc = buf_encs.get(w_buf).copied().unwrap_or(QuantEncoding::Bf16);
    let st_enc = spec.state_encoding();
    let out_enc = spec.output_encoding();
    let ch_p = spec.channels_param.as_str();
    let rows_p = spec.rows_param.as_deref().expect("validated rows");
    let k = spec.kernel_size;
    let dil = spec.dilation;
    let st_len = i32::try_from(spec.state_len()).unwrap_or(0);

    let mut lane_body = vec![
        l_let_u32(
            "_r_end",
            var("_rows_u").min(var("_r_base") + u32_lit(rows_per_block)),
        ),
        l_local_array("_sw", ScalarType::F32, k),
    ];
    for i in 0..k {
        lane_body.push(l_store_local(
            "_sw",
            ScalarType::F32,
            u32_lit(i as u32),
            decode_global_f32(
                w_buf,
                var("_c").to_u64() * u64_lit(k as u64) + u64_lit(i as u64),
                w_enc,
            ),
        ));
    }

    let mut r_body = Vec::new();
    for tap in 0..(k - 1) {
        let lag = i32::try_from((k - 1 - tap) * dil).unwrap_or(0);
        let idx_name = format!("_idx_{tap}");
        let t_name = format!("_t_{tap}");
        r_body.push(l_let_i32(&idx_name, var("_r").to_i32() - i32_lit(lag)));
        let st_off = (var(&idx_name) + i32_lit(st_len)).to_u64() * var("_ch_u").to_u64()
            + var("_c").to_u64();
        let in_off = var(&idx_name).to_u64() * var("_ch_u").to_u64() + var("_c").to_u64();
        r_body.push(l_let_f32(&t_name, f32_lit(0.0)));
        r_body.push(LaneStmt::If {
            cond: var(&idx_name).lt(i32_lit(0)),
            then_body: vec![l_assign(&t_name, decode_global_f32(st_buf, st_off, st_enc))],
            else_body: vec![l_assign(&t_name, decode_global_f32(in_buf, in_off, in_enc))],
        });
    }
    r_body.push(l_let_u64(
        "_off",
        var("_r").to_u64() * var("_ch_u").to_u64() + var("_c").to_u64(),
    ));
    r_body.push(l_let_f32(
        "_x_cur",
        decode_global_f32(in_buf, var("_off"), in_enc),
    ));
    let mut dot = load_local_f32("_sw", u32_lit((k - 1) as u32)) * var("_x_cur");
    for tap in (0..(k - 1)).rev() {
        dot = fma(
            load_local_f32("_sw", u32_lit(tap as u32)),
            var(format!("_t_{tap}")),
            dot,
        );
    }
    r_body.push(l_let_f32("_acc", dot));
    let out_val = eval_scan_epilogue(
        spec,
        buf_encs,
        scalar_encs,
        var("_acc"),
        var("_r"),
        var("_off"),
    );
    r_body.push(l_store_encoded_f32(out_buf, var("_off"), out_val, out_enc));
    lane_body.push(l_for_u32(
        "_r",
        var("_r_base"),
        var("_r_end"),
        u32_lit(1),
        r_body,
    ));

    let body = vec![
        let_u32("_r_base", bid_x() * u32_lit(rows_per_block)),
        let_u32("_rows_u", var(rows_p).to_u32()),
        early_return_if(var("_r_base").ge(var("_rows_u"))),
        let_u32("_c", bid_y() * bdim_x() + tid_x()),
        let_u32("_ch_u", var(ch_p).to_u32()),
        lane_pred(var("_c").lt(var("_ch_u")), lane_body),
    ];

    mk_kernel(name, abi, launch, vec![], body)
}

fn build_conv1d_update_state(
    name: &str,
    abi: KernelAbi,
    launch: LaunchGeometry,
    spec: &ScanSpec,
) -> BlockKernel {
    let in_buf = spec.input_buf.as_str();
    let st_buf = spec.state_buf.as_deref().expect("validated state");
    let in_enc = spec.primary_encoding();
    let st_enc = spec.state_encoding();
    let ch_p = spec.channels_param.as_str();
    let rows_p = spec.rows_param.as_deref().expect("validated rows");
    let st_len = spec.state_len();

    let mut lane_body = vec![l_local_array("_s", ScalarType::F32, st_len)];
    let st_len_i32 = i32::try_from(st_len).unwrap_or(0);
    for t in 0..st_len {
        let t_i32 = i32::try_from(t).unwrap_or(0);
        let src_name = format!("_src_{t}");
        lane_body.push(l_let_i32(
            &src_name,
            var(rows_p).to_i32() - i32_lit(st_len_i32) + i32_lit(t_i32),
        ));
        let st_off = (var(&src_name) + i32_lit(st_len_i32)).to_u64() * var("_ch_u").to_u64()
            + var("_c").to_u64();
        let in_off = var(&src_name).to_u64() * var("_ch_u").to_u64() + var("_c").to_u64();
        lane_body.push(LaneStmt::If {
            cond: var(&src_name).lt(i32_lit(0)),
            then_body: vec![l_store_local(
                "_s",
                ScalarType::F32,
                u32_lit(t as u32),
                decode_global_f32(st_buf, st_off, st_enc),
            )],
            else_body: vec![l_store_local(
                "_s",
                ScalarType::F32,
                u32_lit(t as u32),
                decode_global_f32(in_buf, in_off, in_enc),
            )],
        });
    }
    for t in 0..st_len {
        lane_body.push(l_store_encoded_f32(
            st_buf,
            u64_lit(t as u64) * var("_ch_u").to_u64() + var("_c").to_u64(),
            load_local_f32("_s", u32_lit(t as u32)),
            st_enc,
        ));
    }

    let body = vec![
        let_u32("_c", bid_x() * bdim_x() + tid_x()),
        let_u32("_ch_u", var(ch_p).to_u32()),
        lane_pred(var("_c").lt(var("_ch_u")), lane_body),
    ];
    mk_kernel(name, abi, launch, vec![], body)
}

#[expect(
    clippy::too_many_lines,
    reason = "Builds verify-history causal/dilated Conv1d BlockKernel recording per-row sliding state snapshots."
)]
fn build_conv1d_verify_history(
    name: &str,
    abi: KernelAbi,
    launch: LaunchGeometry,
    spec: &ScanSpec,
    buf_encs: &BTreeMap<String, QuantEncoding>,
    scalar_encs: &BTreeMap<String, QuantEncoding>,
    pdl: PdlPolicy,
) -> BlockKernel {
    let in_buf = spec.input_buf.as_str();
    let w_buf = spec.weight_buf.as_deref().expect("validated weight");
    let st_buf = spec.state_buf.as_deref().expect("validated state");
    let hist_buf = spec.hist_buf.as_deref().expect("validated hist");
    let out_buf = spec.output_buf.as_deref().expect("validated output");
    let in_enc = spec.primary_encoding();
    let w_enc = buf_encs.get(w_buf).copied().unwrap_or(QuantEncoding::Bf16);
    let st_enc = spec.state_encoding();
    let hist_enc = buf_encs.get(hist_buf).copied().unwrap_or(st_enc);
    let out_enc = spec.output_encoding();
    let ch_p = spec.channels_param.as_str();
    let rows_p = spec.rows_param.as_deref().expect("validated rows");
    let k = spec.kernel_size;
    let dil = spec.dilation;
    let st_len = spec.state_len();

    let mut body = vec![
        let_u32("_c", bid_x() * bdim_x() + tid_x()),
        let_u32("_ch_u", var(ch_p).to_u32()),
        let_u32("_rows_u", var(rows_p).to_u32()),
        crate::dsl::block_dsl::local_array("_sw", ScalarType::F32, k),
    ];

    let preload_weights = || {
        let mut w_loads = Vec::with_capacity(k);
        for i in 0..k {
            w_loads.push(l_store_local(
                "_sw",
                ScalarType::F32,
                u32_lit(i as u32),
                decode_global_f32(
                    w_buf,
                    var("_c").to_u64() * u64_lit(k as u64) + u64_lit(i as u64),
                    w_enc,
                ),
            ));
        }
        lane_pred(var("_c").lt(var("_ch_u")), w_loads)
    };

    if pdl.enabled && is_weight_ro(spec, w_buf) {
        body.push(preload_weights());
        body.push(BlockStmt::Pdl(PdlOp::Wait));
        body.push(BlockStmt::Pdl(PdlOp::Trigger));
    } else {
        if pdl.enabled {
            body.push(BlockStmt::Pdl(PdlOp::Wait));
            body.push(BlockStmt::Pdl(PdlOp::Trigger));
        }
        body.push(preload_weights());
    }

    let mut lane_body = vec![
        l_local_array("_s", ScalarType::F32, st_len),
        l_let_u64(
            "_hist_stride",
            u64_lit(st_len as u64) * var("_ch_u").to_u64(),
        ),
    ];
    for i in 0..st_len {
        lane_body.push(l_store_local(
            "_s",
            ScalarType::F32,
            u32_lit(i as u32),
            decode_global_f32(
                st_buf,
                u64_lit(i as u64) * var("_ch_u").to_u64() + var("_c").to_u64(),
                st_enc,
            ),
        ));
    }

    let mut r_body = vec![
        l_let_u64(
            "_off",
            var("_r").to_u64() * var("_ch_u").to_u64() + var("_c").to_u64(),
        ),
        l_let_f32("_x_cur", decode_global_f32(in_buf, var("_off"), in_enc)),
        l_let_f32("_acc", conv_dot_local(k, dil, var("_x_cur"))),
    ];
    let out_val = eval_scan_epilogue(
        spec,
        buf_encs,
        scalar_encs,
        var("_acc"),
        var("_r"),
        var("_off"),
    );
    r_body.push(l_store_encoded_f32(out_buf, var("_off"), out_val, out_enc));
    for i in 0..(st_len - 1) {
        r_body.push(l_store_local(
            "_s",
            ScalarType::F32,
            u32_lit(i as u32),
            load_local_f32("_s", u32_lit((i + 1) as u32)),
        ));
    }
    r_body.push(l_store_local(
        "_s",
        ScalarType::F32,
        u32_lit((st_len - 1) as u32),
        var("_x_cur"),
    ));
    for i in 0..st_len {
        let h_idx = var("_r").to_u64() * var("_hist_stride")
            + u64_lit(i as u64) * var("_ch_u").to_u64()
            + var("_c").to_u64();
        r_body.push(l_store_encoded_f32(
            hist_buf,
            h_idx,
            load_local_f32("_s", u32_lit(i as u32)),
            hist_enc,
        ));
    }
    lane_body.push(l_for_u32(
        "_r",
        u32_lit(0),
        var("_rows_u"),
        u32_lit(1),
        r_body,
    ));
    body.push(lane_pred(var("_c").lt(var("_ch_u")), lane_body));

    let mut kernel = mk_kernel(name, abi, launch, vec![], body);
    kernel.pdl = pdl;
    kernel
}

#[expect(
    clippy::too_many_lines,
    reason = "Builds in-place strided causal Conv1d BlockKernel with optional per-token state snapshots."
)]
fn build_conv1d_in_place_snapshots(
    name: &str,
    abi: KernelAbi,
    launch: LaunchGeometry,
    spec: &ScanSpec,
    buf_encs: &BTreeMap<String, QuantEncoding>,
    scalar_encs: &BTreeMap<String, QuantEncoding>,
) -> BlockKernel {
    let in_buf = spec.input_buf.as_str();
    let w_buf = spec.weight_buf.as_deref().expect("validated weight");
    let st_buf = spec.state_buf.as_deref().expect("validated state");
    let hist_buf = spec.hist_buf.as_deref().expect("validated hist");
    let in_enc = spec.primary_encoding();
    let w_enc = buf_encs.get(w_buf).copied().unwrap_or(QuantEncoding::Bf16);
    let st_enc = spec.state_encoding();
    let hist_enc = buf_encs
        .get(hist_buf)
        .copied()
        .unwrap_or(QuantEncoding::F32);
    let ch_p = spec.channels_param.as_str();
    let rows_p = spec.rows_param.as_deref().expect("validated rows");
    let stride_expr = spec
        .input_stride_param
        .as_deref()
        .map_or_else(|| var("_ch_u").to_u64(), |s| var(s).to_u64());
    let k = spec.kernel_size;
    let dil = spec.dilation;
    let st_len = spec.state_len();

    let mut lane_body = vec![
        l_let_u64("_w_base", var("_c").to_u64() * u64_lit(k as u64)),
        l_local_array("_sw", ScalarType::F32, k),
        l_let_u64("_s_base", var("_c").to_u64() * u64_lit(st_len as u64)),
        l_local_array("_s", ScalarType::F32, st_len),
        l_let_u64(
            "_snap_stride",
            var("_ch_u").to_u64() * u64_lit(st_len as u64),
        ),
    ];
    for i in 0..k {
        lane_body.push(l_store_local(
            "_sw",
            ScalarType::F32,
            u32_lit(i as u32),
            decode_global_f32(w_buf, var("_w_base") + u64_lit(i as u64), w_enc),
        ));
    }
    for i in 0..st_len {
        lane_body.push(l_store_local(
            "_s",
            ScalarType::F32,
            u32_lit(i as u32),
            decode_global_f32(st_buf, var("_s_base") + u64_lit(i as u64), st_enc),
        ));
    }

    let mut t_body = vec![
        l_let_u64(
            "_idx",
            var("_t").to_u64() * stride_expr + var("_c").to_u64(),
        ),
        l_let_f32("_x_cur", decode_global_f32(in_buf, var("_idx"), in_enc)),
        l_let_f32("_acc", conv_dot_local(k, dil, var("_x_cur"))),
    ];
    for i in 0..(st_len - 1) {
        t_body.push(l_store_local(
            "_s",
            ScalarType::F32,
            u32_lit(i as u32),
            load_local_f32("_s", u32_lit((i + 1) as u32)),
        ));
    }
    t_body.push(l_store_local(
        "_s",
        ScalarType::F32,
        u32_lit((st_len - 1) as u32),
        var("_x_cur"),
    ));
    let out_val = eval_scan_epilogue(
        spec,
        buf_encs,
        scalar_encs,
        var("_acc"),
        var("_t"),
        var("_idx"),
    );
    t_body.push(l_store_encoded_f32(in_buf, var("_idx"), out_val, in_enc));
    if let Some(ref sp) = spec.save_snapshots_param {
        let mut snap_stmts = vec![l_let_u64(
            "_sb",
            var("_t").to_u64() * var("_snap_stride") + var("_s_base"),
        )];
        for i in 0..st_len {
            snap_stmts.push(l_store_encoded_f32(
                hist_buf,
                var("_sb") + u64_lit(i as u64),
                load_local_f32("_s", u32_lit(i as u32)),
                hist_enc,
            ));
        }
        t_body.push(l_when(var(sp).to_u32().ne_val(u32_lit(0)), snap_stmts));
    }

    lane_body.push(l_for_u32(
        "_t",
        u32_lit(0),
        var("_rows_u"),
        u32_lit(1),
        t_body,
    ));
    for i in 0..st_len {
        lane_body.push(l_store_encoded_f32(
            st_buf,
            var("_s_base") + u64_lit(i as u64),
            load_local_f32("_s", u32_lit(i as u32)),
            st_enc,
        ));
    }

    let body = vec![
        let_u32("_c", bid_x() * bdim_x() + tid_x()),
        let_u32("_ch_u", var(ch_p).to_u32()),
        let_u32("_rows_u", var(rows_p).to_u32()),
        lane_pred(var("_c").lt(var("_ch_u")), lane_body),
    ];
    mk_kernel(name, abi, launch, vec![], body)
}

#[expect(
    clippy::too_many_lines,
    reason = "Builds register-resident Householder-r DeltaRule BlockKernel across F32/F16/Bf16/Fp8E4m3 states with 0 spills."
)]
fn build_delta_rule(
    name: &str,
    abi: KernelAbi,
    launch: LaunchGeometry,
    spec: &ScanSpec,
    buf_encs: &BTreeMap<String, QuantEncoding>,
    scalar_encs: &BTreeMap<String, QuantEncoding>,
    pdl: crate::dsl::schedule::PdlPolicy,
) -> BlockKernel {
    let rank = spec.householder_rank as usize;
    let st_enc = spec.state_encoding();
    let in_buf = spec.input_buf.as_str();
    let decay_buf = spec.decay_buf.as_deref().expect("validated decay_buf");
    let st_buf = spec.state_buf.as_deref().expect("validated state_buf");
    let out_buf = spec.output_buf.as_deref().expect("validated output_buf");
    let heads_p = spec.channels_param.as_str();
    let rows_p = spec.rows_param.as_deref().expect("validated rows");

    let has_buf = |n: &str| buf_encs.contains_key(n);
    let has_scalar = |n: &str| scalar_encs.contains_key(n);

    let shared_allocs = pack_shared_allocs(&[
        ("sh_q", ScalarType::F32, 128),
        ("sh_k", ScalarType::F32, rank * 128),
        ("sh_v", ScalarType::F32, rank * 64),
        ("sh_q_sq", ScalarType::F32, 4),
        ("sh_k_sq", ScalarType::F32, rank * 4),
    ]);

    let qk_dim_expr = if has_scalar("qk_head_dim") {
        var("qk_head_dim").to_u32()
    } else {
        u32_lit(128)
    };
    let v_dim_expr = if has_scalar("v_head_dim") {
        var("v_head_dim").to_u32()
    } else {
        u32_lit(64)
    };
    let nh_expr = if has_scalar("num_householder") {
        var("num_householder").to_u32()
    } else {
        u32_lit(rank as u32)
    };
    let qkv_stride_expr = if has_scalar("qkv_stride") {
        var("qkv_stride").to_u64()
    } else {
        (var("_q_dim") + var("_k_dim") + var("_n_heads") * var("_num_h") * var("_v_dim")).to_u64()
    };
    let db_stride_expr = if has_scalar("decay_beta_stride") {
        var("decay_beta_stride").to_u64()
    } else {
        (var("_n_heads") * (u32_lit(1) + var("_num_h"))).to_u64()
    };
    let q_scale_expr = if has_scalar("q_scale") {
        var("q_scale")
    } else {
        f32_lit(0.088_388_35)
    };
    let a_val_expr = if has_buf("a_log") {
        load_f32("a_log", var("_head").to_u64()).exp()
    } else {
        f32_lit(1.0)
    };
    let dt_b_expr = if has_buf("dt_bias") {
        load_f32("dt_bias", var("_head").to_u64())
    } else {
        f32_lit(0.0)
    };

    // Unrolled register-resident 16x4 state tile: s_{r}_{c} keeps 100% in registers (0 B stack).
    let mut body = Vec::new();
    if pdl.enabled {
        body.push(BlockStmt::Pdl(PdlOp::Wait));
        body.push(BlockStmt::Pdl(PdlOp::Trigger));
    }
    body.extend([
        let_u32("_head", bid_x()),
        let_u32("_n_heads", var(heads_p).to_u32()),
        early_return_if(var("_head").ge(var("_n_heads"))),
        let_u32("_sg", warp_id()),
        let_u32("_lane", lane_id()),
        let_u32("_tid", tid_x()),
        let_u32("_qk_dim", qk_dim_expr),
        let_u32("_v_dim", v_dim_expr),
        let_u32("_num_h", nh_expr),
        let_u32("_q_dim", var("_n_heads") * var("_qk_dim")),
        let_u32("_k_dim", var("_n_heads") * var("_num_h") * var("_qk_dim")),
        let_u32("_out_dim", var("_n_heads") * var("_v_dim")),
        let_u64("_qkv_stride", qkv_stride_expr),
        let_u64("_db_stride", db_stride_expr),
        let_u64("_st_head_off", var("_head").to_u64() * u64_lit(64 * 128)),
        let_f32("_a_val", a_val_expr),
        let_f32("_dt_b", dt_b_expr),
    ]);

    for r in 0..16u32 {
        let v_row = var("_sg") + u32_lit(r * 4);
        let row_off = var("_st_head_off")
            + v_row.to_u64() * u64_lit(128)
            + var("_lane").to_u64() * u64_lit(4);
        for c in 0..4u32 {
            body.push(let_f32(
                format!("_sr_{r}_{c}"),
                decode_global_f32(st_buf, row_off.clone() + u64_lit(u64::from(c)), st_enc),
            ));
        }
    }

    // Per-token recurrence loop.
    let mut t_body = vec![
        let_u64("_row_qkv", var("_t").to_u64() * var("_qkv_stride")),
        let_u64("_row_db", var("_t").to_u64() * var("_db_stride")),
        let_f32(
            "_q_elem",
            load_bf16(
                in_buf,
                var("_row_qkv") + (var("_head") * u32_lit(128) + var("_tid")).to_u64(),
            ),
        ),
        let_f32("_q_sq", warp_reduce_sum(var("_q_elem") * var("_q_elem"))),
        lane_pred(
            var("_lane").eq_val(u32_lit(0)),
            vec![l_store_shared_f32(
                "sh_q_sq",
                var("_sg"),
                var("_q_sq"),
                AccessScope::DisjointPerLane,
            )],
        ),
    ];

    for j in 0..rank {
        let ju = j as u32;
        let k_name = format!("_k_elem_{j}");
        let k_sq_name = format!("_k_sq_{j}");
        t_body.push(let_f32(
            &k_name,
            load_bf16(
                in_buf,
                var("_row_qkv")
                    + var("_q_dim").to_u64()
                    + ((var("_head") * u32_lit(rank as u32) + u32_lit(ju)) * u32_lit(128)
                        + var("_tid"))
                    .to_u64(),
            ),
        ));
        t_body.push(let_f32(
            &k_sq_name,
            warp_reduce_sum(var(&k_name) * var(&k_name)),
        ));
        t_body.push(lane_pred(
            var("_lane").eq_val(u32_lit(0)),
            vec![l_store_shared_f32(
                "sh_k_sq",
                u32_lit(ju * 4) + var("_sg"),
                var(&k_sq_name),
                AccessScope::DisjointPerLane,
            )],
        ));
        t_body.push(lane_pred(
            var("_tid").lt(u32_lit(64)),
            vec![l_store_shared_f32(
                "sh_v",
                u32_lit(ju * 64) + var("_tid"),
                load_bf16(
                    in_buf,
                    var("_row_qkv")
                        + var("_q_dim").to_u64()
                        + var("_k_dim").to_u64()
                        + ((var("_head") * u32_lit(rank as u32) + u32_lit(ju)) * u32_lit(64)
                            + var("_tid"))
                        .to_u64(),
                ),
                AccessScope::DisjointPerLane,
            )],
        ));
    }

    t_body.push(sync_cta());
    t_body.push(let_f32(
        "_q_tot",
        load_shared_f32("sh_q_sq", u32_lit(0), AccessScope::CrossWarp)
            + load_shared_f32("sh_q_sq", u32_lit(1), AccessScope::CrossWarp)
            + load_shared_f32("sh_q_sq", u32_lit(2), AccessScope::CrossWarp)
            + load_shared_f32("sh_q_sq", u32_lit(3), AccessScope::CrossWarp),
    ));
    t_body.push(store_shared_f32(
        "sh_q",
        var("_tid"),
        var("_q_elem") * (var("_q_tot") + f32_lit(1e-6)).rsqrt() * q_scale_expr,
        AccessScope::DisjointPerLane,
    ));

    for j in 0..rank {
        let ju = j as u32;
        let k_tot_name = format!("_k_tot_{j}");
        t_body.push(let_f32(
            &k_tot_name,
            load_shared_f32("sh_k_sq", u32_lit(ju * 4), AccessScope::CrossWarp)
                + load_shared_f32("sh_k_sq", u32_lit(ju * 4 + 1), AccessScope::CrossWarp)
                + load_shared_f32("sh_k_sq", u32_lit(ju * 4 + 2), AccessScope::CrossWarp)
                + load_shared_f32("sh_k_sq", u32_lit(ju * 4 + 3), AccessScope::CrossWarp),
        ));
        t_body.push(store_shared_f32(
            "sh_k",
            u32_lit(ju * 128) + var("_tid"),
            var(format!("_k_elem_{j}")) * (var(&k_tot_name) + f32_lit(1e-6)).rsqrt(),
            AccessScope::DisjointPerLane,
        ));
    }
    t_body.push(sync_cta());

    // softplus(x) = x > 20.0 ? x : log(1.0 + exp(x))
    t_body.push(let_f32(
        "_sp_in",
        load_bf16(decay_buf, var("_row_db") + var("_head").to_u64()) + var("_dt_b"),
    ));
    t_body.push(let_f32(
        "_sp",
        select(
            var("_sp_in").gt(f32_lit(20.0)),
            var("_sp_in"),
            (f32_lit(1.0) + var("_sp_in").exp()).log(),
        ),
    ));
    t_body.push(let_f32("_g", (-var("_a_val") * var("_sp")).exp()));

    for j in 0..rank {
        let ju = j as u32;
        t_body.push(let_f32(
            format!("_beta_{j}"),
            load_bf16(
                decay_buf,
                var("_row_db")
                    + (var("_n_heads") + var("_head") * u32_lit(rank as u32) + u32_lit(ju))
                        .to_u64(),
            )
            .sigmoid(),
        ));
        for c in 0..4u32 {
            t_body.push(let_f32(
                format!("_k_{j}_{c}"),
                load_shared_f32(
                    "sh_k",
                    u32_lit(ju * 128) + var("_lane") * u32_lit(4) + u32_lit(c),
                    AccessScope::CrossWarp,
                ),
            ));
        }
    }
    for c in 0..4u32 {
        t_body.push(let_f32(
            format!("_qv_{c}"),
            load_shared_f32(
                "sh_q",
                var("_lane") * u32_lit(4) + u32_lit(c),
                AccessScope::CrossWarp,
            ),
        ));
    }

    let snap_hist = if has_scalar("save_snapshots") {
        spec.hist_buf.as_deref()
    } else {
        None
    };

    for r in 0..16u32 {
        let vr_name = format!("_vrow_{r}");
        t_body.push(let_u32(&vr_name, var("_sg") + u32_lit(r * 4)));
        for c in 0..4u32 {
            let sr = format!("_sr_{r}_{c}");
            t_body.push(crate::dsl::block_dsl::assign(&sr, var(&sr) * var("_g")));
        }
        for j in 0..rank {
            let ju = j as u32;
            let dot_expr = var(format!("_sr_{r}_0")) * var(format!("_k_{j}_0"))
                + var(format!("_sr_{r}_1")) * var(format!("_k_{j}_1"))
                + var(format!("_sr_{r}_2")) * var(format!("_k_{j}_2"))
                + var(format!("_sr_{r}_3")) * var(format!("_k_{j}_3"));
            let d_name = format!("_d_{r}_{j}");
            let sc_name = format!("_upd_{r}_{j}");
            t_body.push(let_f32(&d_name, warp_reduce_sum(dot_expr)));
            t_body.push(let_f32(
                &sc_name,
                var(format!("_beta_{j}"))
                    * (load_shared_f32(
                        "sh_v",
                        u32_lit(ju * 64) + var(&vr_name),
                        AccessScope::CrossWarp,
                    ) - var(&d_name)),
            ));
            for c in 0..4u32 {
                let sr = format!("_sr_{r}_{c}");
                t_body.push(crate::dsl::block_dsl::fma_assign(
                    &sr,
                    var(&sc_name),
                    var(format!("_k_{j}_{c}")),
                ));
            }
        }
        let y_dot = var(format!("_sr_{r}_0")) * var("_qv_0")
            + var(format!("_sr_{r}_1")) * var("_qv_1")
            + var(format!("_sr_{r}_2")) * var("_qv_2")
            + var(format!("_sr_{r}_3")) * var("_qv_3");
        let y_name = format!("_yv_{r}");
        t_body.push(let_f32(&y_name, warp_reduce_sum(y_dot)));
        t_body.push(lane_pred(
            var("_lane").eq_val(u32_lit(0)),
            vec![l_store_bf16(
                out_buf,
                var("_t").to_u64() * var("_out_dim").to_u64()
                    + (var("_head") * u32_lit(64) + var(&vr_name)).to_u64(),
                var(&y_name),
            )],
        ));
        if let Some(hb) = snap_hist {
            let mut snap_writes = vec![l_let_u64(
                "_snap_off",
                (var("_t").to_u64() * var("_n_heads").to_u64() + var("_head").to_u64())
                    * u64_lit(64 * 128)
                    + var(&vr_name).to_u64() * u64_lit(128)
                    + var("_lane").to_u64() * u64_lit(4),
            )];
            for c in 0..4u32 {
                snap_writes.push(l_store_encoded_f32(
                    hb,
                    var("_snap_off") + u64_lit(u64::from(c)),
                    var(format!("_sr_{r}_{c}")),
                    QuantEncoding::F32,
                ));
            }
            t_body.push(lane_pred(
                var("save_snapshots").to_u32().ne_val(u32_lit(0)),
                snap_writes,
            ));
        }
    }
    t_body.push(sync_cta());

    body.push(uniform_for_u32(
        "_t",
        u32_lit(0),
        var(rows_p).to_u32(),
        u32_lit(1),
        t_body,
    ));

    // Write back register-resident state.
    let mut wb_stmts = Vec::with_capacity(64);
    for r in 0..16u32 {
        let v_row = var("_sg") + u32_lit(r * 4);
        let row_off = var("_st_head_off")
            + v_row.to_u64() * u64_lit(128)
            + var("_lane").to_u64() * u64_lit(4);
        for c in 0..4u32 {
            wb_stmts.push(l_store_encoded_f32(
                st_buf,
                row_off.clone() + u64_lit(u64::from(c)),
                var(format!("_sr_{r}_{c}")),
                st_enc,
            ));
        }
    }
    body.push(lane_pred(BlockExpr::BoolLit(true), wb_stmts));

    let _ = l_add_assign;
    mk_kernel(name, abi, launch, shared_allocs, body)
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
            feature = "backend-cpu-cpp",
            feature = "backend-rocm"
        )),
        ignore = "requires backend-cuda, backend-metal, backend-vulkan, backend-cpu-cpp, backend-rocm"
    )]
    #[test]
    fn scan_descriptors_and_mistral5_gdp_lower_through_block_ir_all_backends() {
        let mut progs =
            parse_lam(include_str!("../../../../stdlib/scan_descriptors.lam")).expect("parse scan");
        for p in mistral5_suite_programs() {
            if p.name == "ml5_gdp_conv1d_silu" || p.name == "ml5_gdp_delta_householder3" {
                progs.push(p);
            }
        }
        assert!(progs.len() >= 5);

        for prog in &progs {
            let (bk, _report) = try_lower_to_block_ir(prog)
                .unwrap_or_else(|| panic!("expected `{}` to lower through BlockIr", prog.name))
                .unwrap_or_else(|e| panic!("BlockIr 4-pass error for `{}`: {e:#}", prog.name));
            assert_eq!(bk.name, prog.name);

            for arch in [
                TargetArch::CudaSm120a,
                TargetArch::CudaSm89,
                TargetArch::Metal,
                TargetArch::VulkanCoopMat,
                TargetArch::RocmGfx1201,
                TargetArch::CpuNeon,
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

    #[test]
    fn scan_linear_recurrence_eval_block_ir_matches_fp64_oracle() {
        let progs =
            parse_lam(include_str!("../../../../stdlib/scan_descriptors.lam")).expect("parse scan");
        let prog = progs
            .iter()
            .find(|p| p.name == "scan_linear_decay_f32")
            .expect("scan_linear_decay_f32");
        let (bk, _) = try_lower_to_block_ir(prog).unwrap().unwrap();

        let rows = 4usize;
        let ch = 8usize;
        let x: Vec<f32> = (0..rows * ch).map(|i| (i as f32) * 0.1 - 0.5).collect();
        let decay: Vec<f32> = (0..rows * ch)
            .map(|i| 0.5 + (i % 5) as f32 * 0.08)
            .collect();
        let st_init: Vec<f32> = (0..ch).map(|c| c as f32 * 0.25).collect();

        let mut expected_out = vec![0.0f32; rows * ch];
        let mut expected_st = st_init.clone();
        for (c, st_slot) in expected_st.iter_mut().enumerate().take(ch) {
            let mut h = f64::from(*st_slot);
            for r in 0..rows {
                let off = r * ch + c;
                h = f64::from(decay[off]).mul_add(h, f64::from(x[off]));
                expected_out[off] = h as f32;
            }
            *st_slot = h as f32;
        }

        let to_bytes = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|f| f.to_le_bytes()).collect() };
        let mut x_b = to_bytes(&x);
        let mut decay_b = to_bytes(&decay);
        let mut st_b = to_bytes(&st_init);
        let mut out_b = vec![0u8; rows * ch * 4];
        let mut bufs: [&mut [u8]; 4] = [&mut x_b, &mut decay_b, &mut st_b, &mut out_b];
        let scalars = [
            EvalScalar::I32(i32::try_from(rows).unwrap()),
            EvalScalar::I32(i32::try_from(ch).unwrap()),
        ];

        eval_block_ir(
            &bk,
            &mut bufs,
            &scalars,
            [1, 1, 1],
            bk.launch.block_dim,
            EvalPrecision::F64,
        )
        .expect("eval scan_linear_decay_f32");

        let got_out: Vec<f32> = out_b
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect();
        let got_st: Vec<f32> = st_b
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect();

        for (a, b) in got_out.iter().zip(&expected_out) {
            assert!((a - b).abs() < 1e-5, "out mismatch: got={a} exp={b}");
        }
        for (a, b) in got_st.iter().zip(&expected_st) {
            assert!((a - b).abs() < 1e-5, "state mismatch: got={a} exp={b}");
        }
    }
}
