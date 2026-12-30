//! Bind the domain of each result after scalar helper expansion. A column-
//! dependent value cannot be stored to a buffer with one element per row.
use std::collections::BTreeMap;

use super::{
    super::resolve::{KernelMode, Resolver},
    OutputShape, ParsedMap, ValueMap, current_index, parameters,
};
use crate::{
    dsl::{
        ScalarBinaryOp, ScalarBound, ScalarDomain, ScalarExpr as E, ScalarIndex, ScalarKernelSpec,
        ScalarStmt, ScalarUnaryOp,
    },
    lang::{ParseError, Span},
};

#[derive(Default)]
struct Lower {
    stmts: Vec<ScalarStmt>,
    // Local name -> (column-dependent, index of defining Let).
    locals: BTreeMap<String, (bool, usize)>,
    reductions: usize,
    epsilon: Option<usize>,
}

fn element(rows: bool) -> ScalarIndex {
    if rows {
        ScalarIndex::Idx2(Box::new(E::Var("r".into())), Box::new(E::Var("c".into())))
    } else {
        current_index()
    }
}

impl Lower {
    // Keep sums in separate statements. The row lowering executes each
    // collective once, then makes its result available to all columns.
    fn column_dependent(
        &mut self,
        expr: &mut E,
        site: Span,
        inside_sum: bool,
    ) -> Result<bool, ParseError> {
        Ok(match expr {
            E::Var(name) => self.locals.get(name).is_some_and(|entry| entry.0),
            E::Load { index, .. } => {
                *index = element(true);
                true
            }
            E::Reduce { expr: arg, .. } => {
                if inside_sum {
                    return Err(ParseError::new(site, "nested reductions are unsupported"));
                }
                self.column_dependent(arg, site, true)?;
                let name = format!("reduce{}", self.reductions);
                self.reductions += 1;
                let sum = std::mem::replace(expr, E::Var(name.clone()));
                self.stmts.push(ScalarStmt::Let { name, expr: sum });
                false
            }
            E::Binary { lhs, rhs, .. } => {
                let left = self.column_dependent(lhs, site, inside_sum)?;
                let right = self.column_dependent(rhs, site, inside_sum)?;
                left || right
            }
            E::Unary { op, expr: inner } => {
                let column = self.column_dependent(inner, site, inside_sum)?;
                if *op == ScalarUnaryOp::Rsqrt && !column {
                    self.stabilizer(inner, site)?;
                }
                column
            }
            E::Clamp { x, lo, hi } => {
                let mut column = false;
                for arg in [x, lo, hi] {
                    column |= self.column_dependent(arg, site, inside_sum)?;
                }
                column
            }
            E::Float(_) => false,
            _ => return Err(ParseError::new(site, "unsupported row expression")),
        })
    }

    // Follow only direct references. An alias must not hide a normalization
    // precondition, and an arbitrary arithmetic expression is not a capture.
    fn definition<'a>(&'a self, mut expr: &'a E) -> &'a E {
        while let E::Var(name) = expr
            && let Some(&(_, slot)) = self.locals.get(name)
            && let ScalarStmt::Let { expr: value, .. } = &self.stmts[slot]
        {
            expr = value;
        }
        expr
    }

    fn stabilizer(&mut self, inner: &E, site: Span) -> Result<(), ParseError> {
        let mut epsilon = self.epsilon;
        if let E::Binary {
            op: ScalarBinaryOp::Add,
            lhs,
            rhs,
        } = self.definition(inner)
        {
            for operand in [lhs, rhs] {
                if let E::Var(name) = self.definition(operand)
                    && let Some(slot) = name.strip_prefix("capture")
                    && let Ok(slot) = slot.parse()
                {
                    if epsilon.is_some_and(|index| index != slot) {
                        return Err(ParseError::new(
                            site,
                            "only one scalar stabilizer is supported",
                        ));
                    }
                    epsilon = Some(slot);
                }
            }
        }
        self.epsilon = epsilon;
        Ok(())
    }
}

impl ParsedMap {
    pub(in crate::lang::host) fn lower(
        self,
        resolver: &Resolver<'_>,
    ) -> Result<ValueMap, ParseError> {
        let mode = if self.rows {
            KernelMode::Rows
        } else {
            KernelMode::Scalar
        };
        let mut slots: Vec<_> = (0..self.scalars.len())
            .map(|i| E::Var(format!("capture{i}")))
            .collect();
        let mut state = Lower::default();
        for (i, (_, site, body)) in self.locals.iter().enumerate() {
            let mut expr = resolver.kernel_expr(body, *site, &slots, mode)?;
            let column = self.rows && state.column_dependent(&mut expr, *site, false)?;
            let name = format!("local{i}");
            slots.push(E::Var(name.clone()));
            state
                .locals
                .insert(name.clone(), (column, state.stmts.len()));
            state.stmts.push(ScalarStmt::Let { name, expr });
        }

        // Hoist even a bare sum in the final tuple before either store.
        let mut stores = Vec::new();
        for (i, (site, body)) in self.body.iter().enumerate() {
            let mut value = resolver.kernel_expr(body, *site, &slots, mode)?;
            let column = self.rows && state.column_dependent(&mut value, *site, false)?;
            let index = match self.outputs[i] {
                OutputShape::Left | OutputShape::Right | OutputShape::Transposed => {
                    unreachable!("value kernels preserve axis order")
                }
                OutputShape::Full => element(self.rows),
                OutputShape::Rows if column => {
                    return Err(ParseError::new(
                        *site,
                        "row result depends on the column index, reduce it first",
                    ));
                }
                OutputShape::Rows => ScalarIndex::Idx1(Box::new(E::Var("r".into()))),
            };
            stores.push(ScalarStmt::Store {
                buf: if i == 0 { "output" } else { "output1" }.into(),
                index,
                value,
            });
        }
        state.stmts.extend(stores);
        let domain = if self.rows {
            ScalarDomain::ReduceRows {
                group_var: None,
                groups_bound: None,
                row_var: "r".into(),
                col_var: "c".into(),
                rows_bound: ScalarBound::Param("rows".into()),
                cols_bound: ScalarBound::Param("cols".into()),
            }
        } else {
            ScalarDomain::Map {
                var: "i".into(),
                bound: ScalarBound::Param("n".into()),
            }
        };
        let spec = ScalarKernelSpec {
            params: parameters(1, self.scalars.len(), self.outputs.len(), self.rows),
            domain,
            stmts: state.stmts,
        };
        Ok(ValueMap {
            name: self.name,
            span: self.span,
            input: self.input,
            axes: self.axes,
            scalars: self.scalars,
            outputs: self.outputs,
            rows: self.rows,
            epsilon: state.epsilon,
            locals: self.locals,
            body: self.body,
            spec,
        })
    }
}
