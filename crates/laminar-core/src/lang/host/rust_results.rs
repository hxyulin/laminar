//! Emit tuple maps and row reductions from the same scalar IR as BlockIR.
//! Independent row values live outside the column loop. A column-local let
//! is materialized on demand once per reduction or final output loop.

use std::fmt::Write as _;

use anyhow::{Context as _, bail, ensure};

use super::{Expression, expression, reserve, scalar, tensor};
use crate::{
    dsl::{
        ArgRole, MemLayout, QuantEncoding, ScalarBinaryOp, ScalarBound, ScalarDomain, ScalarExpr,
        ScalarIndex, ScalarReduceOp, ScalarStmt, TileParam,
    },
    lang::host::{HostIr, HostProgram, OutputShape},
};

pub(super) fn emit(
    source: &mut String,
    program: &HostProgram,
    ir: &HostIr,
    targets: &[usize],
    indent: &str,
) -> anyhow::Result<()> {
    ensure!(
        targets.len() == ir.outputs().len(),
        "mismatched result arity"
    );
    let [input] = ir.inputs.as_slice() else {
        bail!("expected one input to the value kernel")
    };
    let input = tensor(*input, program.inputs().len());
    writeln!(source, "{indent}let _n = {input}.len();")?;
    if ir.is_rows() {
        ensure!(program.is_matrix(), "row kernel requires matrix input");
        let captures = ir
            .captures
            .iter()
            .map(|&i| scalar(i, program.scalars().len()))
            .collect::<Vec<_>>()
            .join(", ");
        writeln!(source, "{indent}require_length(_n, len)?;")?;
        writeln!(
            source,
            "{indent}validate_rows([_axes[0], _axes[1]], &[{captures}], {:?})?;",
            ir.epsilon()
        )?;
    }
    writeln!(source, "{indent}plan_for(_n, None)?;")?;
    for (to, shape) in targets.iter().zip(ir.outputs()) {
        let len = match shape {
            OutputShape::Rows if ir.is_rows() => "_axes[0] as usize",
            _ => "_n",
        };
        reserve(source, &format!("_t{to}"), len, indent)?;
    }

    let mut body = String::new();
    if ir.is_rows() {
        writeln!(body, "let _width = _axes[1] as usize;")?;
        writeln!(body, "for _row in 0.._axes[0] as usize {{")?;
        writeln!(body, "    let _base = _row * _width;")?;
    }
    let (uniform, lanes) = statements(program, ir, targets)?;
    let mut prefix = "";
    if ir.is_rows() {
        prefix = "    ";
        for line in uniform.lines() {
            writeln!(body, "{prefix}{line}")?;
        }
    }
    if !lanes.is_empty() {
        let range = if ir.is_rows() {
            "_base..(_base + _width)"
        } else {
            "0.._n"
        };
        writeln!(body, "{prefix}for _i in {range} {{")?;
        for line in lanes.lines() {
            writeln!(body, "{prefix}    {line}")?;
        }
        writeln!(body, "{prefix}}}")?;
    }
    if ir.is_rows() {
        writeln!(body, "}}")?;
    }
    for line in body.lines() {
        writeln!(source, "{indent}{line}")?;
    }
    Ok(())
}

// Check the two permitted domains before producing any memory accesses.
fn indices(
    ir: &HostIr,
    params: &[TileParam],
) -> anyhow::Result<(ScalarIndex, Option<ScalarIndex>)> {
    let var = |name: &str| Box::new(ScalarExpr::Var(name.to_owned()));
    let matches_extent = |p: &TileParam, id: &str| {
        matches!(
            p,
            TileParam::Scalar { name, encoding: QuantEncoding::U32 } if name == id
        )
    };
    match (&ir.kernel().domain, params) {
        (
            ScalarDomain::Map {
                var: i,
                bound: ScalarBound::Param(n),
            },
            [length],
        ) if matches_extent(length, n) => Ok((ScalarIndex::Idx1(var(i)), None)),
        (
            ScalarDomain::ReduceRows {
                group_var: None,
                groups_bound: None,
                row_var,
                col_var,
                rows_bound: ScalarBound::Param(r),
                cols_bound: ScalarBound::Param(c),
            },
            [rows, cols],
        ) if matches_extent(rows, r) && matches_extent(cols, c) => Ok((
            ScalarIndex::Idx2(var(row_var), var(col_var)),
            Some(ScalarIndex::Idx1(var(row_var))),
        )),
        _ => bail!("unsupported value kernel domain"),
    }
}

fn statements(
    program: &HostProgram,
    ir: &HostIr,
    targets: &[usize],
) -> anyhow::Result<(String, String)> {
    let spec = ir.kernel();
    let (inputs, rest) = spec
        .params
        .split_at_checked(ir.inputs.len())
        .context("missing input")?;
    let (outputs, rest) = rest
        .split_at_checked(targets.len())
        .context("missing result")?;
    let (scalars, extents) = rest
        .split_at_checked(ir.captures.len())
        .context("missing captures")?;
    let (index, row_index) = indices(ir, extents)?;
    let mut emitter = expression(
        &index,
        inputs,
        scalars,
        &ir.inputs,
        &ir.captures,
        program.inputs().len(),
        program.scalars().len(),
    )?;
    let mut uniform = String::new();
    let mut lanes = String::new();

    let boundary = spec
        .stmts
        .len()
        .checked_sub(targets.len())
        .context("missing result stores")?;
    let (bindings, stores) = spec.stmts.split_at(boundary);
    for stmt in bindings {
        let ScalarStmt::Let { name, expr } = stmt else {
            bail!("expected a local before result stores")
        };
        if ir.is_rows() && emitter.per_column(expr) {
            emitter.columns.insert(name, expr);
            continue;
        }
        let value = if let ScalarExpr::Reduce {
            op: ScalarReduceOp::Sum,
            expr,
        } = expr
        {
            ensure!(ir.is_rows(), "sum requires a row kernel");
            emitter.sum(&mut uniform, expr)?
        } else if ir.is_rows() {
            emitter.emit(&mut uniform, expr)?
        } else {
            emitter.emit(&mut lanes, expr)?
        };
        emitter.captures.insert(name, value);
    }

    // Emit all row stores before materializing column locals for the final pass.
    let mut per_element = Vec::new();
    for (i, stmt) in stores.iter().enumerate() {
        let ScalarStmt::Store {
            buf,
            index: at,
            value,
        } = stmt
        else {
            bail!("expected one store per result")
        };
        ensure!(
            matches!(
                &outputs[i],
                TileParam::Buffer {
                    name,
                    role: ArgRole::Output,
                    encoding: QuantEncoding::F32,
                    read_only: false,
                    layout: MemLayout::RowMajor,
                    shape: None,
                } if name == buf
            ),
            "expected a fresh f32 result buffer"
        );
        let to = targets[i];
        match ir.outputs()[i] {
            OutputShape::Rows if ir.is_rows() => {
                ensure!(
                    Some(at) == row_index.as_ref() && !emitter.per_column(value),
                    "expected a row-independent store"
                );
                let result = emitter.emit(&mut uniform, value)?;
                writeln!(uniform, "_t{to}.push({result});")?;
            }
            _ => {
                ensure!(*at == index, "expected a same-coordinate result");
                per_element.push((to, value));
            }
        }
    }
    for (to, value) in per_element {
        let result = emitter.emit(&mut lanes, value)?;
        writeln!(lanes, "_t{to}.push({result});")?;
    }
    Ok((uniform, lanes))
}

impl Expression<'_> {
    fn per_column(&self, expr: &ScalarExpr) -> bool {
        match expr {
            ScalarExpr::Load { .. } => true,
            ScalarExpr::Var(name) => self.columns.contains_key(name.as_str()),
            ScalarExpr::Unary { expr, .. } => self.per_column(expr),
            ScalarExpr::Binary { lhs, rhs, .. } => self.per_column(lhs) || self.per_column(rhs),
            ScalarExpr::Clamp { x, lo, hi } => {
                self.per_column(x) || self.per_column(lo) || self.per_column(hi)
            }
            _ => false,
        }
    }

    fn sum(&mut self, source: &mut String, expr: &ScalarExpr) -> anyhow::Result<String> {
        let mut lane = self.clone();
        let mut locals = String::new();
        // ScalarIR lowers sum(a * b) to a fused lane update. Keep the same
        // strided partial sums and thread-order merge as the F32 interpreter.
        let update = if let ScalarExpr::Binary {
            op: ScalarBinaryOp::Mul,
            lhs,
            rhs,
        } = expr
        {
            let a = lane.emit(&mut locals, lhs)?;
            let b = lane.emit(&mut locals, rhs)?;
            format!("*_acc = ({a}).mul_add({b}, *_acc);")
        } else {
            let value = lane.emit(&mut locals, expr)?;
            format!("*_acc += {value};")
        };
        let result = format!("_sum{}", self.next);
        self.next += 1;
        writeln!(source, "let mut _partials = [0.0_f32; BLOCK[0] as usize];")?;
        writeln!(source, "for _col in 0.._width {{")?;
        writeln!(source, "    let _i = _base + _col;")?;
        writeln!(
            source,
            "    let _acc = &mut _partials[_col % BLOCK[0] as usize];"
        )?;
        for line in locals.lines() {
            writeln!(source, "    {line}")?;
        }
        writeln!(source, "    {update}\n}}")?;
        writeln!(
            source,
            "let {result} = _partials.into_iter().fold(0.0_f32, |a, b| a + b);"
        )?;
        Ok(result)
    }
}
