//! Shared Apple Silicon Metal Shading Language (MSL 3.1) `TileExpr` epilogue printer.
//!
//! All [`crate::dsl::contract_ir::ContractSpec`] geometries now lower through universal
//! `BlockIr` (`try_lower_to_block_ir` -> `emit_block_metal.rs`); this module retains only
//! [`emit_metal_epilogue_expr`] for Metal `TiledGemmDesc` fast-path epilogues.

use std::collections::BTreeMap;

use crate::dsl::{
    codec::FormatCodec,
    epilogue_expr::{IndexExpr, TileBinaryOp, TileExpr, TileUnaryOp},
    spec::QuantEncoding,
};

#[expect(
    clippy::too_many_lines,
    reason = "Lowers all TileExpr epilogue variants including optional loads and ternary selects to MSL."
)]
pub(crate) fn emit_metal_epilogue_expr(
    expr: &TileExpr,
    acc_map: &BTreeMap<&str, &str>,
    buf_encs: &BTreeMap<&str, QuantEncoding>,
    scalars: &[(&str, QuantEncoding)],
    row_m: &str,
    group_m: &str,
    elem_m: &str,
) -> String {
    match expr {
        TileExpr::Var(name) | TileExpr::Param(name) => {
            if let Some(&m_var) = acc_map.get(name.as_str()) {
                m_var.to_owned()
            } else if scalars.iter().any(|&(s, _)| s == name) {
                format!("float(p.{name})")
            } else {
                format!("float({name})")
            }
        }
        TileExpr::LoadScalar { buf, index } | TileExpr::LoadTile { buf, base: index } => {
            let idx = emit_metal_index_expr(index, scalars, row_m, group_m, elem_m);
            let enc = buf_encs
                .get(buf.as_str())
                .copied()
                .unwrap_or(QuantEncoding::F32);
            let raw = format!("{buf}[{idx}]");
            FormatCodec::for_encoding(enc)
                .map_or_else(|| format!("float({raw})"), |c| c.metal_decode_scalar(&raw))
        }
        TileExpr::LoadScalarOpt {
            buf,
            index,
            default,
        } => {
            let idx = emit_metal_index_expr(index, scalars, row_m, group_m, elem_m);
            let enc = buf_encs
                .get(buf.as_str())
                .copied()
                .unwrap_or(QuantEncoding::F32);
            let raw = format!("{buf}[{idx}]");
            let loaded = FormatCodec::for_encoding(enc)
                .map_or_else(|| format!("float({raw})"), |c| c.metal_decode_scalar(&raw));
            let def = emit_metal_epilogue_expr(
                default, acc_map, buf_encs, scalars, row_m, group_m, elem_m,
            );
            format!("((({buf}) != nullptr) ? ({loaded}) : ({def}))")
        }
        TileExpr::Select {
            cond,
            then_val,
            else_val,
        } => {
            let c =
                emit_metal_epilogue_expr(cond, acc_map, buf_encs, scalars, row_m, group_m, elem_m);
            let t = emit_metal_epilogue_expr(
                then_val, acc_map, buf_encs, scalars, row_m, group_m, elem_m,
            );
            let e = emit_metal_epilogue_expr(
                else_val, acc_map, buf_encs, scalars, row_m, group_m, elem_m,
            );
            format!("((({c}) != 0.0f) ? ({t}) : ({e}))")
        }
        TileExpr::ConstF32(v) => format_msl_f32(*v),
        TileExpr::ConstI32(v) => format!("{v}.0f"),
        TileExpr::IndexAsF32(idx) => format!(
            "float({})",
            emit_metal_index_expr(idx, scalars, row_m, group_m, elem_m)
        ),
        TileExpr::Unary { op, operand } => {
            let a = emit_metal_epilogue_expr(
                operand, acc_map, buf_encs, scalars, row_m, group_m, elem_m,
            );
            match op {
                TileUnaryOp::Neg => format!("(-({a}))"),
                TileUnaryOp::Abs => format!("abs({a})"),
                TileUnaryOp::Sqrt => format!("sqrt({a})"),
                TileUnaryOp::Rsqrt => format!("rsqrt({a})"),
                TileUnaryOp::Exp => format!("exp({a})"),
                TileUnaryOp::Sigmoid => format!("sigmoid_f32({a})"),
                TileUnaryOp::Silu => format!("silu_f32({a})"),
                TileUnaryOp::Tanh => format!("tanh({a})"),
                TileUnaryOp::GeluTanh => format!("gelu_tanh_f32({a})"),
                TileUnaryOp::GeluErf => format!("gelu_erf_f32({a})"),
                TileUnaryOp::Log => format!("log({a})"),
                TileUnaryOp::Relu2 => format!("relu2_f32({a})"),
                TileUnaryOp::Sign => format!("sign_f32({a})"),
                TileUnaryOp::RoundTo(QuantEncoding::Bf16) => format!("float(bfloat({a}))"),
                TileUnaryOp::RoundTo(QuantEncoding::F16) => format!("float(half({a}))"),
                TileUnaryOp::RoundTo(QuantEncoding::Fp8E4m3) => {
                    format!("e4m3_to_f32(f32_to_fp8_e4m3_bits({a}))")
                }
                TileUnaryOp::RoundTo(_) => a,
            }
        }
        TileExpr::Binary { op, lhs, rhs } => {
            let l =
                emit_metal_epilogue_expr(lhs, acc_map, buf_encs, scalars, row_m, group_m, elem_m);
            let r =
                emit_metal_epilogue_expr(rhs, acc_map, buf_encs, scalars, row_m, group_m, elem_m);
            match op {
                TileBinaryOp::Add => format!("({l} + {r})"),
                TileBinaryOp::Sub => format!("({l} - {r})"),
                TileBinaryOp::Mul => format!("({l} * {r})"),
                TileBinaryOp::Div => format!("({l} / {r})"),
                TileBinaryOp::Max => format!("max({l}, {r})"),
                TileBinaryOp::Min => format!("min({l}, {r})"),
            }
        }
        TileExpr::Fma { a, b, c } => {
            let ea =
                emit_metal_epilogue_expr(a, acc_map, buf_encs, scalars, row_m, group_m, elem_m);
            let eb =
                emit_metal_epilogue_expr(b, acc_map, buf_encs, scalars, row_m, group_m, elem_m);
            let ec =
                emit_metal_epilogue_expr(c, acc_map, buf_encs, scalars, row_m, group_m, elem_m);
            format!("fma({ea}, {eb}, {ec})")
        }
        TileExpr::LoadPtrTile { .. }
        | TileExpr::Reduce { .. }
        | TileExpr::Mean(_)
        | TileExpr::Fwht256(_) => "0.0f".to_owned(),
        TileExpr::Macro { .. } => {
            let expanded = expr.desugar();
            emit_metal_epilogue_expr(
                &expanded, acc_map, buf_encs, scalars, row_m, group_m, elem_m,
            )
        }
    }
}

fn emit_metal_index_expr(
    idx: &IndexExpr,
    scalars: &[(&str, QuantEncoding)],
    row_m: &str,
    group_m: &str,
    elem_m: &str,
) -> String {
    match idx {
        IndexExpr::Const(v) => format!("{v}l"),
        IndexExpr::Param(name) => {
            if scalars.iter().any(|&(s, _)| s == name) {
                format!("long(p.{name})")
            } else {
                format!("long({name})")
            }
        }
        IndexExpr::GridRows => "long(tgid.x)".to_owned(),
        IndexExpr::GridGroups => "long(tgid.y)".to_owned(),
        IndexExpr::Row => format!("long({row_m})"),
        IndexExpr::Group => format!("long({group_m})"),
        IndexExpr::Elem => format!("long({elem_m})"),
        IndexExpr::LoopVar(name) => format!("long({name})"),
        IndexExpr::LoadInt { buf, index } => {
            let i = emit_metal_index_expr(index, scalars, row_m, group_m, elem_m);
            format!("long({buf}[{i}])")
        }
        IndexExpr::LoadPtrInt {
            ptr,
            encoding,
            index,
        } => {
            let p = emit_metal_index_expr(ptr, scalars, row_m, group_m, elem_m);
            let i = emit_metal_index_expr(index, scalars, row_m, group_m, elem_m);
            let m_ty = encoding.metal_storage_type();
            format!("long(((const device {m_ty}*)(ulong({p})))[{i}])")
        }
        IndexExpr::Select {
            then_val, else_val, ..
        } => format!(
            "(true ? {} : {})",
            emit_metal_index_expr(then_val, scalars, row_m, group_m, elem_m),
            emit_metal_index_expr(else_val, scalars, row_m, group_m, elem_m)
        ),
        IndexExpr::Add(a, b) => format!(
            "({} + {})",
            emit_metal_index_expr(a, scalars, row_m, group_m, elem_m),
            emit_metal_index_expr(b, scalars, row_m, group_m, elem_m)
        ),
        IndexExpr::Sub(a, b) => format!(
            "({} - {})",
            emit_metal_index_expr(a, scalars, row_m, group_m, elem_m),
            emit_metal_index_expr(b, scalars, row_m, group_m, elem_m)
        ),
        IndexExpr::Mul(a, b) => format!(
            "({} * {})",
            emit_metal_index_expr(a, scalars, row_m, group_m, elem_m),
            emit_metal_index_expr(b, scalars, row_m, group_m, elem_m)
        ),
        IndexExpr::Div(a, b) => format!(
            "({} / {})",
            emit_metal_index_expr(a, scalars, row_m, group_m, elem_m),
            emit_metal_index_expr(b, scalars, row_m, group_m, elem_m)
        ),
        IndexExpr::Mod(a, b) => format!(
            "({} % {})",
            emit_metal_index_expr(a, scalars, row_m, group_m, elem_m),
            emit_metal_index_expr(b, scalars, row_m, group_m, elem_m)
        ),
    }
}

fn format_msl_f32(v: f32) -> String {
    let s = format!("{v}");
    if s.contains('.') || s.contains('e') || s.contains('E') {
        format!("{s}f")
    } else {
        format!("{s}.0f")
    }
}
