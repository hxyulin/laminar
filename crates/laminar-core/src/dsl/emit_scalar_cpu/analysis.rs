//! Pure AST analysis, substitution, and C++20 type helpers for `emit_scalar_cpu`.

use std::collections::{BTreeMap, BTreeSet};

use crate::dsl::{
    block_ir::ScalarType,
    scalar_ir::{ScalarBinaryOp, ScalarBound, ScalarExpr, ScalarIndex, ScalarStmt, ScalarUnaryOp},
    spec::QuantEncoding,
};

pub(super) struct Dot4Match {
    pub(super) ox_var: String,
    pub(super) ox_bound: ScalarBound,
    pub(super) k_bound: ScalarBound,
    pub(super) x_enc: QuantEncoding,
    pub(super) x_buf: String,
    pub(super) x_base: ScalarExpr,
    pub(super) x_stride: ScalarExpr,
    pub(super) w_buf: String,
    pub(super) w_base: ScalarExpr,
    pub(super) dst_buf: String,
    pub(super) dst_base: ScalarExpr,
    pub(super) scale_opt: Option<ScalarExpr>,
    pub(super) bias_expr: ScalarExpr,
}

pub(super) fn unwrap_u8_clamp_round(expr: &ScalarExpr) -> Option<&ScalarExpr> {
    let inner = match expr {
        ScalarExpr::Unary {
            op: ScalarUnaryOp::CastU32 | ScalarUnaryOp::CastI32,
            expr: e,
        } => e.as_ref(),
        other => other,
    };
    let clamped = match inner {
        ScalarExpr::Binary {
            op: ScalarBinaryOp::Add,
            lhs,
            rhs,
        } if matches!(rhs.as_ref(), ScalarExpr::Float(f) if (*f - 0.5).abs() < 1e-6) => {
            lhs.as_ref()
        }
        ScalarExpr::Binary {
            op: ScalarBinaryOp::Add,
            lhs,
            rhs,
        } if matches!(lhs.as_ref(), ScalarExpr::Float(f) if (*f - 0.5).abs() < 1e-6) => {
            rhs.as_ref()
        }
        other => other,
    };
    if let ScalarExpr::Clamp { x, lo, hi } = clamped
        && matches!(lo.as_ref(), ScalarExpr::Float(f) if f.abs() < 1e-6)
        && matches!(hi.as_ref(), ScalarExpr::Float(f) if (*f - 255.0).abs() < 1e-4)
    {
        return Some(x.as_ref());
    }
    None
}

pub(super) fn split_expr_add_var(expr: &ScalarExpr, target_var: &str) -> Option<ScalarExpr> {
    match expr {
        ScalarExpr::Var(n) if n == target_var => Some(ScalarExpr::Int(0)),
        ScalarExpr::Unary {
            op:
                ScalarUnaryOp::CastU32
                | ScalarUnaryOp::CastU64
                | ScalarUnaryOp::CastI32
                | ScalarUnaryOp::CastI64,
            expr: inner,
        } => split_expr_add_var(inner, target_var),
        ScalarExpr::Binary {
            op: ScalarBinaryOp::Add,
            lhs,
            rhs,
        } => {
            if !expr_mentions_var(lhs, target_var)
                && let Some(r_base) = split_expr_add_var(rhs, target_var)
            {
                return Some(if matches!(r_base, ScalarExpr::Int(0)) {
                    (**lhs).clone()
                } else {
                    ScalarExpr::Binary {
                        op: ScalarBinaryOp::Add,
                        lhs: lhs.clone(),
                        rhs: Box::new(r_base),
                    }
                });
            }
            if !expr_mentions_var(rhs, target_var)
                && let Some(l_base) = split_expr_add_var(lhs, target_var)
            {
                return Some(if matches!(l_base, ScalarExpr::Int(0)) {
                    (**rhs).clone()
                } else {
                    ScalarExpr::Binary {
                        op: ScalarBinaryOp::Add,
                        lhs: Box::new(l_base),
                        rhs: rhs.clone(),
                    }
                });
            }
            None
        }
        _ => None,
    }
}

pub(super) fn split_expr_add_mul_var(
    expr: &ScalarExpr,
    target_var: &str,
) -> Option<(ScalarExpr, ScalarExpr)> {
    if let ScalarExpr::Binary {
        op: ScalarBinaryOp::Add,
        lhs,
        rhs,
    } = expr
    {
        if !expr_mentions_var(lhs, target_var)
            && let Some(stride) = extract_mul_var(rhs, target_var)
        {
            return Some(((**lhs).clone(), stride));
        }
        if !expr_mentions_var(rhs, target_var)
            && let Some(stride) = extract_mul_var(lhs, target_var)
        {
            return Some(((**rhs).clone(), stride));
        }
    }
    if let Some(stride) = extract_mul_var(expr, target_var) {
        return Some((ScalarExpr::Int(0), stride));
    }
    None
}

pub(super) fn extract_mul_var(expr: &ScalarExpr, target_var: &str) -> Option<ScalarExpr> {
    if let ScalarExpr::Binary {
        op: ScalarBinaryOp::Mul,
        lhs,
        rhs,
    } = expr
    {
        if matches!(lhs.as_ref(), ScalarExpr::Var(n) if n == target_var)
            && !expr_mentions_var(rhs, target_var)
        {
            return Some((**rhs).clone());
        }
        if matches!(rhs.as_ref(), ScalarExpr::Var(n) if n == target_var)
            && !expr_mentions_var(lhs, target_var)
        {
            return Some((**lhs).clone());
        }
    }
    None
}

pub(super) fn subst_expr_vars(
    expr: &ScalarExpr,
    defs: &BTreeMap<String, ScalarExpr>,
) -> ScalarExpr {
    match expr {
        ScalarExpr::Var(n) => defs.get(n).cloned().unwrap_or_else(|| expr.clone()),
        ScalarExpr::Load { buf, index } => ScalarExpr::Load {
            buf: buf.clone(),
            index: match index {
                ScalarIndex::Idx1(e) => ScalarIndex::Idx1(Box::new(subst_expr_vars(e, defs))),
                ScalarIndex::Idx2(a, b) => ScalarIndex::Idx2(
                    Box::new(subst_expr_vars(a, defs)),
                    Box::new(subst_expr_vars(b, defs)),
                ),
            },
        },
        ScalarExpr::Unary { op, expr: inner } => ScalarExpr::Unary {
            op: *op,
            expr: Box::new(subst_expr_vars(inner, defs)),
        },
        ScalarExpr::Binary { op, lhs, rhs } => ScalarExpr::Binary {
            op: *op,
            lhs: Box::new(subst_expr_vars(lhs, defs)),
            rhs: Box::new(subst_expr_vars(rhs, defs)),
        },
        ScalarExpr::Clamp { x, lo, hi } => ScalarExpr::Clamp {
            x: Box::new(subst_expr_vars(x, defs)),
            lo: Box::new(subst_expr_vars(lo, defs)),
            hi: Box::new(subst_expr_vars(hi, defs)),
        },
        ScalarExpr::Fma { a, b, c } => ScalarExpr::Fma {
            a: Box::new(subst_expr_vars(a, defs)),
            b: Box::new(subst_expr_vars(b, defs)),
            c: Box::new(subst_expr_vars(c, defs)),
        },
        ScalarExpr::Select {
            cond,
            then_val,
            else_val,
        } => ScalarExpr::Select {
            cond: Box::new(subst_expr_vars(cond, defs)),
            then_val: Box::new(subst_expr_vars(then_val, defs)),
            else_val: Box::new(subst_expr_vars(else_val, defs)),
        },
        ScalarExpr::Reduce { op, expr: inner } => ScalarExpr::Reduce {
            op: *op,
            expr: Box::new(subst_expr_vars(inner, defs)),
        },
        other => other.clone(),
    }
}

pub(super) fn can_interchange_for_outside_col(body: &[ScalarStmt], col_var: &str) -> bool {
    let mut written_bufs = BTreeSet::new();
    let mut read_bufs = BTreeSet::new();
    let mut local_muts = BTreeSet::new();
    for s in body {
        if let ScalarStmt::LetMut { name, .. } = s {
            local_muts.insert(name.clone());
        }
        if stmt_has_nested_for_or_reduction(s) {
            return false;
        }
        collect_bufs_stmt(s, &mut read_bufs, &mut written_bufs);
    }
    if !written_bufs.is_disjoint(&read_bufs) {
        return false;
    }
    // Disallow mutating local `let mut` defined inside the loop when interchanging (only outer
    // materialized col arrays like `acc[c] = fma(...)` are safe to interchange!).
    let _ = col_var;
    local_muts.is_empty()
}

pub(super) fn stmt_has_nested_for_or_reduction(stmt: &ScalarStmt) -> bool {
    if stmt_has_reduction(stmt) {
        return true;
    }
    match stmt {
        ScalarStmt::For { .. } | ScalarStmt::Once { .. } => true,
        ScalarStmt::If {
            then_stmts,
            else_stmts,
            ..
        } => {
            then_stmts.iter().any(stmt_has_nested_for_or_reduction)
                || else_stmts.iter().any(stmt_has_nested_for_or_reduction)
        }
        _ => false,
    }
}

pub(super) fn collect_bufs_stmt(
    stmt: &ScalarStmt,
    reads: &mut BTreeSet<String>,
    writes: &mut BTreeSet<String>,
) {
    match stmt {
        ScalarStmt::Let { expr, .. }
        | ScalarStmt::LetMut { expr, .. }
        | ScalarStmt::Assign { expr, .. } => collect_bufs_expr(expr, reads),
        ScalarStmt::Store { buf, index, value } | ScalarStmt::AtomicAdd { buf, index, value } => {
            writes.insert(buf.clone());
            collect_bufs_index(index, reads);
            collect_bufs_expr(value, reads);
        }
        ScalarStmt::If {
            cond,
            then_stmts,
            else_stmts,
        } => {
            collect_bufs_expr(cond, reads);
            for s in then_stmts {
                collect_bufs_stmt(s, reads, writes);
            }
            for s in else_stmts {
                collect_bufs_stmt(s, reads, writes);
            }
        }
        ScalarStmt::Once { body } | ScalarStmt::For { body, .. } => {
            for s in body {
                collect_bufs_stmt(s, reads, writes);
            }
        }
    }
}

pub(super) fn collect_bufs_index(index: &ScalarIndex, reads: &mut BTreeSet<String>) {
    match index {
        ScalarIndex::Idx1(e) => collect_bufs_expr(e, reads),
        ScalarIndex::Idx2(a, b) => {
            collect_bufs_expr(a, reads);
            collect_bufs_expr(b, reads);
        }
    }
}

pub(super) fn collect_bufs_expr(expr: &ScalarExpr, reads: &mut BTreeSet<String>) {
    match expr {
        ScalarExpr::Load { buf, index } => {
            reads.insert(buf.clone());
            collect_bufs_index(index, reads);
        }
        ScalarExpr::Unary { expr: inner, .. } | ScalarExpr::Reduce { expr: inner, .. } => {
            collect_bufs_expr(inner, reads);
        }
        ScalarExpr::Binary { lhs, rhs, .. } => {
            collect_bufs_expr(lhs, reads);
            collect_bufs_expr(rhs, reads);
        }
        ScalarExpr::Clamp { x, lo, hi } => {
            collect_bufs_expr(x, reads);
            collect_bufs_expr(lo, reads);
            collect_bufs_expr(hi, reads);
        }
        ScalarExpr::Fma { a, b, c } => {
            collect_bufs_expr(a, reads);
            collect_bufs_expr(b, reads);
            collect_bufs_expr(c, reads);
        }
        ScalarExpr::Select {
            cond,
            then_val,
            else_val,
        } => {
            collect_bufs_expr(cond, reads);
            collect_bufs_expr(then_val, reads);
            collect_bufs_expr(else_val, reads);
        }
        _ => {}
    }
}

pub(super) fn expr_reads_any_written_buf(expr: &ScalarExpr, rest: &[ScalarStmt]) -> bool {
    let mut reads = BTreeSet::new();
    collect_bufs_expr(expr, &mut reads);
    if reads.is_empty() {
        return false;
    }
    let mut dummy_r = BTreeSet::new();
    let mut writes = BTreeSet::new();
    for s in rest {
        collect_bufs_stmt(s, &mut dummy_r, &mut writes);
    }
    !reads.is_disjoint(&writes)
}

pub(super) fn expr_has_expensive_op(expr: &ScalarExpr) -> bool {
    match expr {
        ScalarExpr::Unary { op, expr: inner } => {
            matches!(
                op,
                ScalarUnaryOp::Exp
                    | ScalarUnaryOp::Log
                    | ScalarUnaryOp::Sqrt
                    | ScalarUnaryOp::Rsqrt
                    | ScalarUnaryOp::Sin
                    | ScalarUnaryOp::Cos
                    | ScalarUnaryOp::Tanh
                    | ScalarUnaryOp::Sigmoid
                    | ScalarUnaryOp::Silu
                    | ScalarUnaryOp::Gelu
                    | ScalarUnaryOp::Erf
            ) || expr_has_expensive_op(inner)
        }
        ScalarExpr::Binary { op, lhs, rhs } => {
            *op == ScalarBinaryOp::Pow || expr_has_expensive_op(lhs) || expr_has_expensive_op(rhs)
        }
        ScalarExpr::Clamp { x, lo, hi } => {
            expr_has_expensive_op(x) || expr_has_expensive_op(lo) || expr_has_expensive_op(hi)
        }
        ScalarExpr::Fma { a, b, c } => {
            expr_has_expensive_op(a) || expr_has_expensive_op(b) || expr_has_expensive_op(c)
        }
        ScalarExpr::Select {
            cond,
            then_val,
            else_val,
        } => {
            expr_has_expensive_op(cond)
                || expr_has_expensive_op(then_val)
                || expr_has_expensive_op(else_val)
        }
        ScalarExpr::Reduce { expr: inner, .. } => expr_has_expensive_op(inner),
        _ => false,
    }
}

pub(super) fn count_var_uses_stmts(stmts: &[ScalarStmt], var: &str) -> usize {
    stmts.iter().map(|s| count_var_uses_stmt(s, var)).sum()
}

pub(super) fn count_var_uses_stmt(stmt: &ScalarStmt, var: &str) -> usize {
    match stmt {
        ScalarStmt::Let { expr, .. }
        | ScalarStmt::LetMut { expr, .. }
        | ScalarStmt::Assign { expr, .. } => count_var_uses_expr(expr, var),
        ScalarStmt::Store { index, value, .. } | ScalarStmt::AtomicAdd { index, value, .. } => {
            count_var_uses_index(index, var) + count_var_uses_expr(value, var)
        }
        ScalarStmt::If {
            cond,
            then_stmts,
            else_stmts,
        } => {
            count_var_uses_expr(cond, var)
                + count_var_uses_stmts(then_stmts, var)
                + count_var_uses_stmts(else_stmts, var)
        }
        ScalarStmt::Once { body } | ScalarStmt::For { body, .. } => count_var_uses_stmts(body, var),
    }
}

pub(super) fn count_var_uses_index(idx: &ScalarIndex, var: &str) -> usize {
    match idx {
        ScalarIndex::Idx1(e) => count_var_uses_expr(e, var),
        ScalarIndex::Idx2(a, b) => count_var_uses_expr(a, var) + count_var_uses_expr(b, var),
    }
}

pub(super) fn count_var_uses_expr(expr: &ScalarExpr, var: &str) -> usize {
    match expr {
        ScalarExpr::Var(n) => usize::from(n == var),
        ScalarExpr::Load { index, .. } => count_var_uses_index(index, var),
        ScalarExpr::Unary { expr: inner, .. } | ScalarExpr::Reduce { expr: inner, .. } => {
            count_var_uses_expr(inner, var)
        }
        ScalarExpr::Binary { lhs, rhs, .. } => {
            count_var_uses_expr(lhs, var) + count_var_uses_expr(rhs, var)
        }
        ScalarExpr::Clamp { x, lo, hi } => {
            count_var_uses_expr(x, var)
                + count_var_uses_expr(lo, var)
                + count_var_uses_expr(hi, var)
        }
        ScalarExpr::Fma { a, b, c } => {
            count_var_uses_expr(a, var) + count_var_uses_expr(b, var) + count_var_uses_expr(c, var)
        }
        ScalarExpr::Select {
            cond,
            then_val,
            else_val,
        } => {
            count_var_uses_expr(cond, var)
                + count_var_uses_expr(then_val, var)
                + count_var_uses_expr(else_val, var)
        }
        _ => 0,
    }
}

pub(super) fn stmt_has_reduction(stmt: &ScalarStmt) -> bool {
    match stmt {
        ScalarStmt::Let { expr, .. }
        | ScalarStmt::LetMut { expr, .. }
        | ScalarStmt::Assign { expr, .. } => expr_has_reduction(expr),
        ScalarStmt::Store { value, .. } | ScalarStmt::AtomicAdd { value, .. } => {
            expr_has_reduction(value)
        }
        ScalarStmt::If {
            cond,
            then_stmts,
            else_stmts,
        } => {
            expr_has_reduction(cond)
                || then_stmts.iter().any(stmt_has_reduction)
                || else_stmts.iter().any(stmt_has_reduction)
        }
        ScalarStmt::Once { body } | ScalarStmt::For { body, .. } => {
            body.iter().any(stmt_has_reduction)
        }
    }
}

pub(super) fn expr_has_reduction(expr: &ScalarExpr) -> bool {
    match expr {
        ScalarExpr::Reduce { .. } => true,
        ScalarExpr::Unary { expr: inner, .. } => expr_has_reduction(inner),
        ScalarExpr::Binary { lhs, rhs, .. } => expr_has_reduction(lhs) || expr_has_reduction(rhs),
        ScalarExpr::Clamp { x, lo, hi } => {
            expr_has_reduction(x) || expr_has_reduction(lo) || expr_has_reduction(hi)
        }
        ScalarExpr::Fma { a, b, c } => {
            expr_has_reduction(a) || expr_has_reduction(b) || expr_has_reduction(c)
        }
        ScalarExpr::Select {
            cond,
            then_val,
            else_val,
        } => {
            expr_has_reduction(cond) || expr_has_reduction(then_val) || expr_has_reduction(else_val)
        }
        _ => false,
    }
}

pub(super) fn expr_mentions_var(expr: &ScalarExpr, var: &str) -> bool {
    count_var_uses_expr(expr, var) > 0
}

pub(super) fn expr_depends_on_any(expr: &ScalarExpr, vars: &BTreeSet<String>) -> bool {
    match expr {
        ScalarExpr::Var(n) => vars.contains(n),
        ScalarExpr::Load { index, .. } => index_depends_on_any(index, vars),
        ScalarExpr::Unary { expr: inner, .. } | ScalarExpr::Reduce { expr: inner, .. } => {
            expr_depends_on_any(inner, vars)
        }
        ScalarExpr::Binary { lhs, rhs, .. } => {
            expr_depends_on_any(lhs, vars) || expr_depends_on_any(rhs, vars)
        }
        ScalarExpr::Clamp { x, lo, hi } => {
            expr_depends_on_any(x, vars)
                || expr_depends_on_any(lo, vars)
                || expr_depends_on_any(hi, vars)
        }
        ScalarExpr::Fma { a, b, c } => {
            expr_depends_on_any(a, vars)
                || expr_depends_on_any(b, vars)
                || expr_depends_on_any(c, vars)
        }
        ScalarExpr::Select {
            cond,
            then_val,
            else_val,
        } => {
            expr_depends_on_any(cond, vars)
                || expr_depends_on_any(then_val, vars)
                || expr_depends_on_any(else_val, vars)
        }
        _ => false,
    }
}

pub(super) fn index_depends_on_any(idx: &ScalarIndex, vars: &BTreeSet<String>) -> bool {
    match idx {
        ScalarIndex::Idx1(e) => expr_depends_on_any(e, vars),
        ScalarIndex::Idx2(a, b) => expr_depends_on_any(a, vars) || expr_depends_on_any(b, vars),
    }
}

pub(super) fn bound_depends_on_any(bound: &ScalarBound, vars: &BTreeSet<String>) -> bool {
    match bound {
        ScalarBound::Param(p) => vars.contains(p),
        ScalarBound::Expr(e) => expr_depends_on_any(e, vars),
        _ => false,
    }
}

pub(super) const fn common_scalar_type(a: ScalarType, b: ScalarType) -> ScalarType {
    if matches!(a, ScalarType::F64) || matches!(b, ScalarType::F64) {
        ScalarType::F64
    } else if matches!(a, ScalarType::F32) || matches!(b, ScalarType::F32) {
        ScalarType::F32
    } else if matches!(a, ScalarType::I64) || matches!(b, ScalarType::I64) {
        ScalarType::I64
    } else if matches!(a, ScalarType::U64) || matches!(b, ScalarType::U64) {
        ScalarType::U64
    } else if matches!(a, ScalarType::I32) || matches!(b, ScalarType::I32) {
        ScalarType::I32
    } else if matches!(a, ScalarType::U32) || matches!(b, ScalarType::U32) {
        ScalarType::U32
    } else {
        a
    }
}

pub(super) const fn cpu_buf_storage_type(enc: QuantEncoding) -> &'static str {
    match enc {
        QuantEncoding::Bf16 | QuantEncoding::F16 | QuantEncoding::U16 => "uint16_t",
        QuantEncoding::F32 => "float",
        QuantEncoding::F64 => "double",
        QuantEncoding::I32 => "int",
        QuantEncoding::U32 => "uint32_t",
        QuantEncoding::I64 => "int64_t",
        QuantEncoding::U64 => "uint64_t",
        QuantEncoding::Int8 => "int8_t",
        _ => "uint8_t",
    }
}

pub(super) const fn cpu_scalar_param_type(enc: QuantEncoding) -> &'static str {
    match enc {
        QuantEncoding::F32 => "float",
        QuantEncoding::F64 => "double",
        QuantEncoding::I32 => "int",
        QuantEncoding::U32 => "uint32_t",
        QuantEncoding::I64 => "int64_t",
        QuantEncoding::U64 => "uint64_t",
        other => other.cpp_storage_type(),
    }
}

pub(super) const fn cpu_scalar_type(ty: ScalarType) -> &'static str {
    match ty {
        ScalarType::Bool => "bool",
        ScalarType::I8 => "int8_t",
        ScalarType::U8 | ScalarType::Fp8E4m3 => "uint8_t",
        ScalarType::I16 => "int16_t",
        ScalarType::U16 | ScalarType::Bf16 | ScalarType::F16 => "uint16_t",
        ScalarType::I32 => "int32_t",
        ScalarType::U32 => "uint32_t",
        ScalarType::I64 => "int64_t",
        ScalarType::U64 => "uint64_t",
        ScalarType::F32 => "float",
        ScalarType::F64 => "double",
    }
}

pub(super) fn cpp_safe_ident(name: &str) -> String {
    match name {
        "alignas" | "alignof" | "and" | "and_eq" | "asm" | "auto" | "bitand" | "bitor" | "bool"
        | "break" | "case" | "catch" | "char" | "class" | "compl" | "const" | "constexpr"
        | "continue" | "default" | "delete" | "do" | "double" | "else" | "enum" | "explicit"
        | "export" | "extern" | "false" | "float" | "for" | "friend" | "goto" | "if" | "inline"
        | "int" | "long" | "mutable" | "namespace" | "new" | "noexcept" | "not" | "nullptr"
        | "operator" | "or" | "private" | "protected" | "public" | "register" | "return"
        | "short" | "signed" | "sizeof" | "static" | "struct" | "switch" | "template" | "this"
        | "throw" | "true" | "try" | "typedef" | "typename" | "union" | "unsigned" | "using"
        | "virtual" | "void" | "volatile" | "while" | "xor" => format!("l_{name}"),
        _ => name.to_owned(),
    }
}
