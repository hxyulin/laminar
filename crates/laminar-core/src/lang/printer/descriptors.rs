//! Canonical pretty-printing for `ScalarKernel`, `Contract`, `TiledGemmDesc`, `Scan`,
//! `AttentionDesc`, `DflashDesc`, `UtilityDesc`, `MoeDesc`, and tile expressions.

use std::fmt::Write as _;

use crate::dsl::{
    AttentionBatchMode, AttentionMaskKind, AttentionSpec, ContractGeometry, ContractSpec,
    DflashSpec, IndexCond, IndexExpr, KernelArgSpec, MoeActivation, MoeBatchMode, MoeOp,
    MoeRouterMode, MoeSpec, MoeWeightEnc, OutputFusion, OutputGateKind, PosEncKind, QkNormKind,
    QuantEncoding, ScalarBinaryOp, ScalarBound, ScalarDomain, ScalarExpr, ScalarIndex,
    ScalarKernelSpec, ScalarStmt, ScalarUnaryOp, ScanExecMode, ScanKind, ScanSpec, TileBinaryOp,
    TileExpr, TileParam, TileReduceKind, TileUnaryOp, TiledGemmSpec, TiledGemmSwizzle, UtilitySpec,
};

use super::{format_f64_lit, write_arg_spec};

pub(super) fn write_scalar_kernel_header(out: &mut String, name: &str, sk: &ScalarKernelSpec) {
    if sk.params.is_empty() {
        let _ = writeln!(out, "kernel {name}() {{");
        return;
    }
    let _ = writeln!(out, "kernel {name}(");
    write_tile_params(out, &sk.params);
    out.push_str(") {\n");
}

fn format_scalar_bound(bound: &ScalarBound) -> String {
    match bound {
        ScalarBound::Param(name) => name.clone(),
        ScalarBound::Lit(n) => format!("{n}"),
        ScalarBound::Expr(expr) => format_scalar_expr(expr, 0),
        ScalarBound::GridX => "grid_rows".to_owned(),
        ScalarBound::GridY => "grid_groups".to_owned(),
    }
}

fn format_scalar_index(idx: &ScalarIndex) -> String {
    match idx {
        ScalarIndex::Idx1(e) => format_scalar_expr(e, 0),
        ScalarIndex::Idx2(r, c) => {
            format!("{}, {}", format_scalar_expr(r, 0), format_scalar_expr(c, 0))
        }
    }
}

fn format_scalar_expr(expr: &ScalarExpr, parent_prec: u8) -> String {
    match expr {
        ScalarExpr::Float(v) => format_f64_lit(*v),
        ScalarExpr::Int(v) => format!("{v}"),
        ScalarExpr::Bool(b) => if *b { "true" } else { "false" }.to_owned(),
        ScalarExpr::Var(name) => name.clone(),
        ScalarExpr::Load { buf, index } => format!("{buf}[{}]", format_scalar_index(index)),
        ScalarExpr::Unary { op, expr: inner } => {
            if let Some(fn_name) = op.fn_name() {
                format!("{fn_name}({})", format_scalar_expr(inner, 0))
            } else {
                match op {
                    ScalarUnaryOp::RoundToBf16 => {
                        format!("round_to(bf16, {})", format_scalar_expr(inner, 0))
                    }
                    ScalarUnaryOp::RoundToF16 => {
                        format!("round_to(f16, {})", format_scalar_expr(inner, 0))
                    }
                    ScalarUnaryOp::Neg | ScalarUnaryOp::Not => {
                        let prefix = if *op == ScalarUnaryOp::Neg { "-" } else { "!" };
                        let s = format!("{prefix}{}", format_scalar_expr(inner, 10));
                        if parent_prec > 10 {
                            format!("({s})")
                        } else {
                            s
                        }
                    }
                    _ => unreachable!(),
                }
            }
        }
        ScalarExpr::Binary { op, lhs, rhs } => {
            if let Some(tok) = op.infix_token() {
                let prec = op.precedence();
                let left_s = format_scalar_expr(lhs, prec);
                let right_prec = match op {
                    ScalarBinaryOp::Sub
                    | ScalarBinaryOp::Div
                    | ScalarBinaryOp::Rem
                    | ScalarBinaryOp::Shl
                    | ScalarBinaryOp::Shr
                    | ScalarBinaryOp::Eq
                    | ScalarBinaryOp::Ne
                    | ScalarBinaryOp::Lt
                    | ScalarBinaryOp::Le
                    | ScalarBinaryOp::Gt
                    | ScalarBinaryOp::Ge => prec + 1,
                    _ => prec,
                };
                let right_s = format_scalar_expr(rhs, right_prec);
                let s = format!("{left_s} {tok} {right_s}");
                if prec < parent_prec {
                    format!("({s})")
                } else {
                    s
                }
            } else {
                let fn_name = match op {
                    ScalarBinaryOp::Max => "max",
                    ScalarBinaryOp::Min => "min",
                    ScalarBinaryOp::Pow => "pow",
                    _ => unreachable!(),
                };
                format!(
                    "{fn_name}({}, {})",
                    format_scalar_expr(lhs, 0),
                    format_scalar_expr(rhs, 0)
                )
            }
        }
        ScalarExpr::Clamp { x, lo, hi } => format!(
            "clamp({}, {}, {})",
            format_scalar_expr(x, 0),
            format_scalar_expr(lo, 0),
            format_scalar_expr(hi, 0)
        ),
        ScalarExpr::Fma { a, b, c } => format!(
            "fma({}, {}, {})",
            format_scalar_expr(a, 0),
            format_scalar_expr(b, 0),
            format_scalar_expr(c, 0)
        ),
        ScalarExpr::Select {
            cond,
            then_val,
            else_val,
        } => format!(
            "select({}, {}, {})",
            format_scalar_expr(cond, 0),
            format_scalar_expr(then_val, 0),
            format_scalar_expr(else_val, 0)
        ),
        ScalarExpr::Reduce { op, expr: inner } => {
            format!("{}({})", op.fn_name(), format_scalar_expr(inner, 0))
        }
    }
}

fn write_scalar_stmts(out: &mut String, stmts: &[ScalarStmt], indent: &str) {
    for stmt in stmts {
        match stmt {
            ScalarStmt::Let { name, expr } => {
                let _ = writeln!(out, "{indent}let {name} = {};", format_scalar_expr(expr, 0));
            }
            ScalarStmt::LetMut { name, expr } => {
                let _ = writeln!(
                    out,
                    "{indent}let mut {name} = {};",
                    format_scalar_expr(expr, 0)
                );
            }
            ScalarStmt::Assign { name, expr } => {
                let _ = writeln!(out, "{indent}{name} = {};", format_scalar_expr(expr, 0));
            }
            ScalarStmt::Store { buf, index, value } => {
                let _ = writeln!(
                    out,
                    "{indent}{buf}[{}] = {};",
                    format_scalar_index(index),
                    format_scalar_expr(value, 0)
                );
            }
            ScalarStmt::AtomicAdd { buf, index, value } => {
                let _ = writeln!(
                    out,
                    "{indent}atomic_add({buf}[{}], {});",
                    format_scalar_index(index),
                    format_scalar_expr(value, 0)
                );
            }
            ScalarStmt::If {
                cond,
                then_stmts,
                else_stmts,
            } => {
                let _ = writeln!(out, "{indent}if {} {{", format_scalar_expr(cond, 0));
                let inner = format!("{indent}    ");
                write_scalar_stmts(out, then_stmts, &inner);
                if else_stmts.is_empty() {
                    let _ = writeln!(out, "{indent}}}");
                } else if let [ScalarStmt::If { .. }] = else_stmts.as_slice() {
                    let mut tmp = String::new();
                    write_scalar_stmts(&mut tmp, else_stmts, indent);
                    let trimmed = tmp.strip_prefix(indent).unwrap_or(&tmp);
                    let _ = write!(out, "{indent}}} else {trimmed}");
                } else {
                    let _ = writeln!(out, "{indent}}} else {{");
                    write_scalar_stmts(out, else_stmts, &inner);
                    let _ = writeln!(out, "{indent}}}");
                }
            }
            ScalarStmt::Once { body } => {
                let _ = writeln!(out, "{indent}once {{");
                write_scalar_stmts(out, body, &format!("{indent}    "));
                let _ = writeln!(out, "{indent}}}");
            }
            ScalarStmt::For { var, bound, body } => {
                let _ = writeln!(
                    out,
                    "{indent}for {var} in 0..{} {{",
                    format_scalar_bound(bound)
                );
                write_scalar_stmts(out, body, &format!("{indent}    "));
                let _ = writeln!(out, "{indent}}}");
            }
        }
    }
}

pub(super) fn write_scalar_kernel_body(out: &mut String, sk: &ScalarKernelSpec) {
    match &sk.domain {
        ScalarDomain::Map { var, bound } => {
            let _ = writeln!(out, "    map {var} in 0..{} {{", format_scalar_bound(bound));
        }
        ScalarDomain::ReduceRows {
            group_var,
            groups_bound,
            row_var,
            rows_bound,
            col_var,
            cols_bound,
        } => {
            if let (Some(gv), Some(gb)) = (group_var, groups_bound) {
                let _ = writeln!(
                    out,
                    "    reduce_rows {gv} in 0..{}, {row_var} in 0..{}, {col_var} in 0..{} {{",
                    format_scalar_bound(gb),
                    format_scalar_bound(rows_bound),
                    format_scalar_bound(cols_bound)
                );
            } else {
                let _ = writeln!(
                    out,
                    "    reduce_rows {row_var} in 0..{}, {col_var} in 0..{} {{",
                    format_scalar_bound(rows_bound),
                    format_scalar_bound(cols_bound)
                );
            }
        }
    }
    write_scalar_stmts(out, &sk.stmts, "        ");
    out.push_str("    }\n");
}

pub(super) fn write_contract_header(out: &mut String, name: &str, contract: &ContractSpec) {
    write_params_header(out, name, &contract.extra_params);
}

pub(super) fn write_params_header(out: &mut String, name: &str, params: &[TileParam]) {
    if params.is_empty() {
        let _ = writeln!(out, "kernel {name} {{");
    } else {
        let _ = writeln!(out, "kernel {name}(");
        write_tile_params(out, params);
        out.push_str(") {\n");
    }
}

fn write_tile_params(out: &mut String, params: &[TileParam]) {
    for p in params {
        match p {
            TileParam::Buffer {
                name,
                role,
                encoding,
                read_only,
                layout,
                shape,
            } => {
                let spec = KernelArgSpec {
                    name: name.clone(),
                    role: *role,
                    encoding: *encoding,
                    layout: *layout,
                    read_only: *read_only,
                    shape: shape.clone(),
                };
                write_arg_spec(out, &spec);
            }
            TileParam::Scalar { name, encoding } => {
                let _ = writeln!(
                    out,
                    "    param {name}: {},",
                    format_tile_scalar_enc(*encoding)
                );
            }
        }
    }
}

fn write_close_with_optional_epilogue(out: &mut String, epilogue: Option<&TileExpr>) {
    if let Some(epi) = epilogue {
        out.push_str("    ) {\n        epilogue {\n");
        let _ = writeln!(out, "            {}", format_tile_expr(epi, 0));
        out.push_str("        }\n    }\n");
    } else {
        out.push_str("    );\n");
    }
}

pub(super) fn write_contract_body(out: &mut String, contract: &ContractSpec) {
    let _ = writeln!(out, "    contract {}(", contract.geometry.keyword());
    match contract.geometry {
        ContractGeometry::DenseGemv { m, k } => {
            let _ = write!(out, "        m = {m},\n        k = {k},\n");
        }
        ContractGeometry::GroupedMoeGateUp {
            hidden,
            intermediate,
            top_k,
        }
        | ContractGeometry::GroupedMoeDownCombine {
            hidden,
            intermediate,
            top_k,
        } => {
            let _ = write!(
                out,
                "        hidden = {hidden},\n        intermediate = {intermediate},\n        top_k = {top_k},\n"
            );
        }
        ContractGeometry::GroupedMoeAbsVqW1 {
            hidden,
            intermediate,
            top_k,
            variant,
        }
        | ContractGeometry::GroupedMoeAbsVqW2Combine {
            hidden,
            intermediate,
            top_k,
            variant,
        } => {
            let _ = write!(
                out,
                "        hidden = {hidden},\n        intermediate = {intermediate},\n        top_k = {top_k},\n        variant = {},\n",
                variant.keyword()
            );
        }
        ContractGeometry::TiledGemm { m, n, k } => {
            let _ = write!(
                out,
                "        m = {m},\n        n = {n},\n        k = {k},\n"
            );
        }
        ContractGeometry::Conv2d {
            in_ch,
            out_ch,
            in_h,
            in_w,
            kernel_h,
            kernel_w,
            stride,
            pad,
            packed_weights,
        } => {
            let _ = write!(
                out,
                "        in_ch = {in_ch},\n        out_ch = {out_ch},\n        in_h = {in_h},\n        in_w = {in_w},\n        kernel_h = {kernel_h},\n        kernel_w = {kernel_w},\n        stride = {stride},\n        pad = {pad},\n"
            );
            if packed_weights {
                out.push_str("        packed_weights = true,\n");
            }
        }
    }
    if !matches!(
        contract.geometry,
        ContractGeometry::GroupedMoeAbsVqW1 { .. }
            | ContractGeometry::GroupedMoeAbsVqW2Combine { .. }
    ) {
        let _ = writeln!(out, "        weight = {},", contract.weight_enc);
    }
    let _ = writeln!(out, "        act = {},", contract.act_enc);
    let _ = writeln!(out, "        out = {},", contract.out_enc);
    if let Some(re) = contract.round_expert {
        let _ = writeln!(out, "        round_expert = {re},");
    }
    write_close_with_optional_epilogue(out, contract.epilogue.as_ref());
}

pub(super) fn write_tiled_gemm_desc_body(out: &mut String, gemm: &TiledGemmSpec) {
    let _ = write!(
        out,
        "    tiled_gemm(\n        m = {},\n        n = {},\n        k = {},\n        tile = ({}, {}, {}),\n        weight = {},\n        act = {},\n        out = {},\n",
        gemm.m,
        gemm.n,
        gemm.k,
        gemm.bm,
        gemm.bn,
        gemm.bk,
        gemm.weight_enc,
        gemm.act_enc,
        gemm.out_enc
    );
    if gemm.stages != 2 {
        let _ = writeln!(out, "        stages = {},", gemm.stages);
    }
    if gemm.swizzle != TiledGemmSwizzle::Xor128B {
        let _ = writeln!(out, "        swizzle = {},", gemm.swizzle.keyword());
    }
    if gemm.output_fusion != OutputFusion::Single {
        let _ = writeln!(out, "        fusion = {},", gemm.output_fusion.keyword());
    }
    for (flag, name, val) in [
        (gemm.trans_a, "trans_a", "true"),
        (!gemm.trans_b, "trans_b", "false"),
        (gemm.accumulate, "accumulate", "true"),
        (gemm.interleaved_scales, "interleaved_scales", "true"),
        (gemm.scalar_outer_scale, "scalar_outer_scale", "true"),
        (gemm.u32_dims, "u32_dims", "true"),
        (gemm.strided_io, "strided_io", "true"),
    ] {
        if flag {
            let _ = writeln!(out, "        {name} = {val},");
        }
    }
    write_close_with_optional_epilogue(out, gemm.epilogue.as_ref());
}

pub(super) fn write_scan_body(out: &mut String, scan: &ScanSpec) {
    let _ = writeln!(out, "    scan {}(", scan.kind.keyword());
    match scan.mode {
        ScanExecMode::Sequential => {}
        ScanExecMode::Parallel { rows_per_block } => {
            let _ = writeln!(out, "        mode = parallel({rows_per_block}),");
        }
        ScanExecMode::UpdateStateOnly => out.push_str("        mode = update_state,\n"),
        ScanExecMode::VerifyHistory => out.push_str("        mode = verify_history,\n"),
        ScanExecMode::BatchIndirect { batch_on_y } => {
            let _ = writeln!(
                out,
                "        mode = batch_indirect({}),",
                if batch_on_y { "y" } else { "x" }
            );
        }
        ScanExecMode::BatchVerifyIndirect { batch_on_y } => {
            let _ = writeln!(
                out,
                "        mode = batch_verify_indirect({}),",
                if batch_on_y { "y" } else { "x" }
            );
        }
        ScanExecMode::InPlaceSnapshots => out.push_str("        mode = in_place_snapshots,\n"),
        ScanExecMode::VerifyRecord => out.push_str("        mode = verify_record,\n"),
        ScanExecMode::CommitReplay => out.push_str("        mode = commit_replay,\n"),
        ScanExecMode::CommitReplayBatch => out.push_str("        mode = commit_replay_batch,\n"),
        ScanExecMode::CommitReplayMultiSlot => {
            out.push_str("        mode = commit_replay_multi_slot,\n");
        }
    }
    if scan.kind == ScanKind::CausalConv1d {
        let _ = writeln!(out, "        kernel_size = {},", scan.kernel_size);
        if scan.dilation != 1 {
            let _ = writeln!(out, "        dilation = {},", scan.dilation);
        }
    }
    if scan.state_enc != QuantEncoding::F32 {
        let _ = writeln!(out, "        state_enc = {},", scan.state_enc);
    }
    if scan.householder_rank != 1 {
        let _ = writeln!(out, "        householder_rank = {},", scan.householder_rank);
    }
    if scan.nominal_channels != 2048 {
        let _ = writeln!(out, "        nominal_channels = {},", scan.nominal_channels);
    }
    if scan.nominal_rows != 1 {
        let _ = writeln!(out, "        nominal_rows = {},", scan.nominal_rows);
    }
    let _ = writeln!(out, "        channels = {},", scan.channels_param);
    for (k, v) in [
        ("rows", scan.rows_param.as_deref()),
        ("batch", scan.batch_param.as_deref()),
        ("window", scan.window_param.as_deref()),
        ("input_stride", scan.input_stride_param.as_deref()),
        ("save_snapshots", scan.save_snapshots_param.as_deref()),
    ] {
        if let Some(val) = v {
            let _ = writeln!(out, "        {k} = {val},");
        }
    }
    let _ = writeln!(out, "        input = {},", scan.input_buf);
    for (k, v) in [
        ("weight", scan.weight_buf.as_deref()),
        ("decay", scan.decay_buf.as_deref()),
        ("state", scan.state_buf.as_deref()),
        ("output", scan.output_buf.as_deref()),
        ("hist", scan.hist_buf.as_deref()),
        ("ptrs", scan.ptrs_buf.as_deref()),
        ("slot_ids", scan.slot_ids_buf.as_deref()),
        ("branch_parent", scan.branch_parent_buf.as_deref()),
    ] {
        if let Some(val) = v {
            let _ = writeln!(out, "        {k} = {val},");
        }
    }
    write_close_with_optional_epilogue(out, scan.epilogue.as_ref());
}

pub(super) fn write_attention_desc_body(out: &mut String, attn: &AttentionSpec) {
    let _ = write!(
        out,
        "    attention_desc(\n        op = {},\n        kv_enc = {},\n",
        attn.op.keyword(),
        attn.kv_enc
    );
    if attn.pos_enc != PosEncKind::None {
        let _ = writeln!(out, "        pos_enc = {},", attn.pos_enc.keyword());
    }
    if attn.mask != AttentionMaskKind::Causal {
        let _ = writeln!(out, "        mask = {},", attn.mask.keyword());
    }
    if attn.qk_norm != QkNormKind::None {
        let _ = writeln!(out, "        qk_norm = {},", attn.qk_norm.keyword());
    }
    if attn.output_gate != OutputGateKind::None {
        let _ = writeln!(out, "        output_gate = {},", attn.output_gate.keyword());
    }
    if attn.batch_mode != AttentionBatchMode::SingleSlot {
        let _ = writeln!(out, "        batch_mode = {},", attn.batch_mode.keyword());
    }
    for (name, val, def) in [
        ("head_dim", attn.head_dim, 128),
        ("num_q_heads", attn.num_q_heads, 32),
        ("num_kv_heads", attn.num_kv_heads, 2),
        ("num_splits", attn.num_splits, 1),
    ] {
        if val != def {
            let _ = writeln!(out, "        {name} = {val},");
        }
    }
    out.push_str("    );\n");
}

pub(super) fn write_dflash_desc_body(out: &mut String, dflash: &DflashSpec) {
    let _ = write!(
        out,
        "    dflash_desc(\n        op = {},\n",
        dflash.op.keyword()
    );
    if dflash.act_enc != QuantEncoding::Bf16 {
        let _ = writeln!(out, "        act_enc = {},", dflash.act_enc);
    }
    if dflash.logits_enc != QuantEncoding::F32 {
        let _ = writeln!(out, "        logits_enc = {},", dflash.logits_enc);
    }
    if dflash.num_taps != 5 {
        let _ = writeln!(out, "        num_taps = {},", dflash.num_taps);
    }
    if dflash.max_top_k != 16 {
        let _ = writeln!(out, "        max_top_k = {},", dflash.max_top_k);
    }
    out.push_str("    );\n");
}

pub(super) fn write_utility_desc_body(out: &mut String, util: &UtilitySpec) {
    let _ = write!(
        out,
        "    utility_desc(\n        op = {},\n",
        util.op.keyword()
    );
    let (default_in, default_out) = util.op.default_encodings();
    if util.in_enc != default_in {
        let _ = writeln!(out, "        in_enc = {},", util.in_enc);
    }
    if util.out_enc != default_out {
        let _ = writeln!(out, "        out_enc = {},", util.out_enc);
    }
    out.push_str("    );\n");
}

pub(super) fn write_moe_desc_body(out: &mut String, moe: &MoeSpec) {
    let _ = write!(out, "    moe_desc(\n        op = {},\n", moe.op.keyword());
    if moe.op == MoeOp::RouterTopK {
        if moe.router_mode != MoeRouterMode::SigmoidBias {
            let _ = writeln!(out, "        router = {},", moe.router_mode.keyword());
        }
    } else if moe.weight_enc != MoeWeightEnc::Bf16 {
        let _ = writeln!(out, "        weight = {},", moe.weight_enc.keyword());
    }
    if moe.activation != MoeActivation::None {
        let _ = writeln!(out, "        activation = {},", moe.activation.keyword());
    }
    if moe.act_enc != QuantEncoding::Bf16 {
        let _ = writeln!(out, "        act = {},", moe.act_enc);
    }
    if moe.out_enc != QuantEncoding::Bf16 {
        let _ = writeln!(out, "        out = {},", moe.out_enc);
    }
    for (name, val, def) in [
        ("num_experts", moe.num_experts, 512),
        ("top_k", moe.top_k, 10),
        ("hidden_dim", moe.hidden_dim, 768),
        ("intermediate_dim", moe.intermediate_dim, 4096),
    ] {
        if val != def {
            let _ = writeln!(out, "        {name} = {val},");
        }
    }
    if moe.batch_mode != MoeBatchMode::TokenParallel {
        let _ = writeln!(out, "        batch_mode = {},", moe.batch_mode.keyword());
    }
    out.push_str("    );\n");
}

const fn format_tile_scalar_enc(enc: QuantEncoding) -> &'static str {
    match enc {
        QuantEncoding::U32 => "u32",
        QuantEncoding::I64 => "i64",
        QuantEncoding::U64 => "u64",
        QuantEncoding::F32 => "f32",
        QuantEncoding::F64 => "f64",
        QuantEncoding::U8 => "u8",
        QuantEncoding::Int8 => "int8",
        QuantEncoding::U16 => "u16",
        _ => "i32",
    }
}

fn format_tile_cond(cond: &IndexCond, parent_prec: u8) -> String {
    let (prec, s) = match cond {
        IndexCond::NonNull(buf) => (3, format!("non_null({buf})")),
        IndexCond::Cmp { op, lhs, rhs } => (
            2,
            format!(
                "{} {} {}",
                format_tile_index(lhs, 0),
                op.as_str(),
                format_tile_index(rhs, 0)
            ),
        ),
        IndexCond::And(a, b) => (
            1,
            format!("{} && {}", format_tile_cond(a, 1), format_tile_cond(b, 1)),
        ),
        IndexCond::Or(a, b) => (
            0,
            format!("{} || {}", format_tile_cond(a, 0), format_tile_cond(b, 0)),
        ),
    };
    if prec < parent_prec {
        format!("({s})")
    } else {
        s
    }
}

fn format_tile_index(expr: &IndexExpr, parent_prec: u8) -> String {
    let (prec, s) = match expr {
        IndexExpr::Const(v) => (3, v.to_string()),
        IndexExpr::Param(n) | IndexExpr::LoopVar(n) => (3, n.clone()),
        IndexExpr::GridRows => (3, "grid_rows".to_owned()),
        IndexExpr::GridGroups => (3, "grid_groups".to_owned()),
        IndexExpr::Row => (3, "row".to_owned()),
        IndexExpr::Group => (3, "group".to_owned()),
        IndexExpr::Elem => (3, "elem".to_owned()),
        IndexExpr::LoadInt { buf, index } => (
            3,
            format!("load_idx({buf}, {})", format_tile_index(index, 0)),
        ),
        IndexExpr::LoadPtrInt {
            ptr,
            encoding,
            index,
        } => (
            3,
            format!(
                "load_ptr_idx({encoding}, {}, {})",
                format_tile_index(ptr, 0),
                format_tile_index(index, 0)
            ),
        ),
        IndexExpr::Select {
            cond,
            then_val,
            else_val,
        } => (
            3,
            format!(
                "select_idx({}, {}, {})",
                format_tile_cond(cond, 0),
                format_tile_index(then_val, 0),
                format_tile_index(else_val, 0)
            ),
        ),
        IndexExpr::Add(a, b) => (
            1,
            format!("{} + {}", format_tile_index(a, 1), format_tile_index(b, 1)),
        ),
        IndexExpr::Sub(a, b) => (
            1,
            format!("{} - {}", format_tile_index(a, 1), format_tile_index(b, 2)),
        ),
        IndexExpr::Mul(a, b) => (
            2,
            format!("{} * {}", format_tile_index(a, 2), format_tile_index(b, 2)),
        ),
        IndexExpr::Div(a, b) => (
            2,
            format!("{} / {}", format_tile_index(a, 2), format_tile_index(b, 3)),
        ),
        IndexExpr::Mod(a, b) => (
            2,
            format!("{} % {}", format_tile_index(a, 2), format_tile_index(b, 3)),
        ),
    };
    if prec < parent_prec {
        format!("({s})")
    } else {
        s
    }
}

#[expect(
    clippy::too_many_lines,
    reason = "Formats all TileExpr variants with minimal parenthesization for lossless round-trip."
)]
fn format_tile_expr(expr: &TileExpr, parent_prec: u8) -> String {
    let (prec, s) = match expr {
        TileExpr::LoadTile { buf, base } => (
            4,
            format!("load_tile({buf}, {})", format_tile_index(base, 0)),
        ),
        TileExpr::LoadPtrTile {
            ptr,
            encoding,
            base,
        } => (
            4,
            format!(
                "load_ptr_tile({encoding}, {}, {})",
                format_tile_index(ptr, 0),
                format_tile_index(base, 0)
            ),
        ),
        TileExpr::LoadScalar { buf, index } => (
            4,
            format!("load_scalar({buf}, {})", format_tile_index(index, 0)),
        ),
        TileExpr::LoadScalarOpt {
            buf,
            index,
            default,
        } => (
            4,
            format!(
                "load_scalar_or({buf}, {}, {})",
                format_tile_index(index, 0),
                format_tile_expr(default, 0)
            ),
        ),
        TileExpr::Select {
            cond,
            then_val,
            else_val,
        } => (
            4,
            format!(
                "select({}, {}, {})",
                format_tile_expr(cond, 0),
                format_tile_expr(then_val, 0),
                format_tile_expr(else_val, 0)
            ),
        ),
        TileExpr::Param(n) | TileExpr::Var(n) => (4, n.clone()),
        TileExpr::ConstF32(v) => {
            let raw = format!("{v}");
            let lit = if raw.contains('.') || raw.contains('e') || raw.contains('E') {
                raw
            } else {
                format!("{raw}.0")
            };
            (4, lit)
        }
        TileExpr::ConstI32(v) => (4, v.to_string()),
        TileExpr::IndexAsF32(idx) => (4, format!("float_idx({})", format_tile_index(idx, 0))),
        TileExpr::Unary {
            op: TileUnaryOp::Neg,
            operand,
        } => (3, format!("-{}", format_tile_expr(operand, 3))),
        TileExpr::Unary {
            op: TileUnaryOp::RoundTo(enc),
            operand,
        } => (
            4,
            format!("round_to({enc}, {})", format_tile_expr(operand, 0)),
        ),
        TileExpr::Unary { op, operand } => {
            let fname = match op {
                TileUnaryOp::Abs => "abs",
                TileUnaryOp::Sqrt => "sqrt",
                TileUnaryOp::Rsqrt => "rsqrt",
                TileUnaryOp::Exp => "exp",
                TileUnaryOp::Sigmoid => "sigmoid",
                TileUnaryOp::Silu => "silu",
                TileUnaryOp::Tanh => "tanh",
                TileUnaryOp::GeluTanh => "gelu_tanh",
                TileUnaryOp::GeluErf => "gelu_erf",
                TileUnaryOp::Log => "log",
                TileUnaryOp::Relu2 => "relu2",
                TileUnaryOp::Sign => "sign",
                TileUnaryOp::Neg | TileUnaryOp::RoundTo(_) => unreachable!(),
            };
            (4, format!("{fname}({})", format_tile_expr(operand, 0)))
        }
        TileExpr::Binary {
            op: TileBinaryOp::Add,
            lhs,
            rhs,
        } => (
            1,
            format!(
                "{} + {}",
                format_tile_expr(lhs, 1),
                format_tile_expr(rhs, 1)
            ),
        ),
        TileExpr::Binary {
            op: TileBinaryOp::Sub,
            lhs,
            rhs,
        } => (
            1,
            format!(
                "{} - {}",
                format_tile_expr(lhs, 1),
                format_tile_expr(rhs, 2)
            ),
        ),
        TileExpr::Binary {
            op: TileBinaryOp::Mul,
            lhs,
            rhs,
        } => (
            2,
            format!(
                "{} * {}",
                format_tile_expr(lhs, 2),
                format_tile_expr(rhs, 2)
            ),
        ),
        TileExpr::Binary {
            op: TileBinaryOp::Div,
            lhs,
            rhs,
        } => (
            2,
            format!(
                "{} / {}",
                format_tile_expr(lhs, 2),
                format_tile_expr(rhs, 3)
            ),
        ),
        TileExpr::Binary {
            op: TileBinaryOp::Max,
            lhs,
            rhs,
        } => (
            4,
            format!(
                "max({}, {})",
                format_tile_expr(lhs, 0),
                format_tile_expr(rhs, 0)
            ),
        ),
        TileExpr::Binary {
            op: TileBinaryOp::Min,
            lhs,
            rhs,
        } => (
            4,
            format!(
                "min({}, {})",
                format_tile_expr(lhs, 0),
                format_tile_expr(rhs, 0)
            ),
        ),
        TileExpr::Fma { a, b, c } => (
            4,
            format!(
                "fma({}, {}, {})",
                format_tile_expr(a, 0),
                format_tile_expr(b, 0),
                format_tile_expr(c, 0)
            ),
        ),
        TileExpr::Reduce { kind, expr: inner } => {
            let fname = match kind {
                TileReduceKind::Sum => "reduce_sum",
                TileReduceKind::Max => "reduce_max",
                TileReduceKind::Min => "reduce_min",
            };
            (4, format!("{fname}({})", format_tile_expr(inner, 0)))
        }
        TileExpr::Mean(inner) => (4, format!("mean({})", format_tile_expr(inner, 0))),
        TileExpr::Fwht256(inner) => (4, format!("fwht256({})", format_tile_expr(inner, 0))),
        TileExpr::Macro { op, args } => {
            let formatted_args: Vec<String> = args.iter().map(|a| format_tile_expr(a, 0)).collect();
            (4, format!("{}({})", op.name(), formatted_args.join(", ")))
        }
    };
    if prec < parent_prec {
        format!("({s})")
    } else {
        s
    }
}
