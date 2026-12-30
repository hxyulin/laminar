//! Resolve pure scalar calls before handing a map to any backend.
//! Each helper is reduced once, with positional slots for its own parameters.

use std::collections::BTreeMap;

use super::{
    function::Function,
    scalar::{Expr, Helper, MAX_COMPLEXITY},
    value::{ParsedMap, ValueMap, current_index},
};
use crate::{
    dsl::{ScalarBinaryOp, ScalarExpr, ScalarReduceOp, ScalarUnaryOp},
    lang::{ParseError, Span},
};

impl<'a> Resolver<'a> {
    pub(super) fn new(
        maps: &BTreeMap<String, ParsedMap>,
        buffers: &BTreeMap<String, super::legacy::BufferMap>,
        helpers: &'a [Helper],
        hosts: &[Function],
    ) -> Result<Self, ParseError> {
        let mut resolver = Resolver {
            helpers: helpers.iter().map(|h| (h.name.as_str(), h)).collect(),
            forbidden: hosts
                .iter()
                .map(|f| (f.name.clone(), ("host function", f.span)))
                .chain(
                    buffers
                        .values()
                        .map(|m| (m.name.clone(), ("buffer kernel", m.span))),
                )
                .chain(maps.values().map(|m| (m.name.clone(), ("kernel", m.span))))
                .collect(),
            active: Vec::new(),
            ready: BTreeMap::new(),
        };
        for helper in helpers {
            resolver.prepare(helper, helper.span)?;
        }
        Ok(resolver)
    }

    pub(super) fn helper(&self, name: &str) -> Option<&Helper> {
        self.helpers.get(name).copied()
    }

    pub(super) fn lower_maps(
        &self,
        maps: BTreeMap<String, ParsedMap>,
    ) -> Result<BTreeMap<String, ValueMap>, ParseError> {
        maps.into_iter()
            .map(|(name, map)| Ok((name, map.lower(self)?)))
            .collect()
    }

    pub(super) fn kernel_expr(
        &self,
        body: &Expr,
        span: Span,
        slots: &[ScalarExpr],
        mode: KernelMode,
    ) -> Result<ScalarExpr, ParseError> {
        self.check(body, &mut Vec::new(), mode)?;
        Ok(into_scalar(self.expand_body(body, span)?, slots))
    }

    pub(super) fn callback(
        &self,
        body: &Expr,
        span: Span,
        slots: &[ScalarExpr],
    ) -> Result<ScalarExpr, ParseError> {
        self.kernel_expr(body, span, slots, KernelMode::Scalar)
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum KernelMode {
    Scalar,
    Rows,
}

pub(super) struct Resolver<'a> {
    helpers: BTreeMap<&'a str, &'a Helper>,
    forbidden: BTreeMap<String, (&'static str, Span)>,
    active: Vec<&'a str>,
    ready: BTreeMap<&'a str, (Expr, usize)>,
}

impl<'a> Resolver<'a> {
    // Collect direct dependencies separately so expression nesting and call
    // depth never multiply the number of recursive frames. Check every argument,
    // including those ignored by the callee.
    fn check(
        &self,
        expr: &Expr,
        calls: &mut Vec<(&'a Helper, Span)>,
        mode: KernelMode,
    ) -> Result<(), ParseError> {
        match expr {
            Expr::Param(_) | Expr::Literal(_) | Expr::Load | Expr::Width => {}
            Expr::Neg(inner) => self.check(inner, calls, mode)?,
            Expr::Binary(_, lhs, rhs) => {
                self.check(lhs, calls, mode)?;
                self.check(rhs, calls, mode)?;
            }
            Expr::Call { name, span, args } => {
                let (count, origin) = if let Some(&helper) = self.helpers.get(name.as_str()) {
                    calls.push((helper, *span));
                    (helper.params.len(), format!(" declared at {}", helper.span))
                } else if let Some((kind, site)) = self.forbidden.get(name.as_str()) {
                    return Err(ParseError::new(
                        *span,
                        format!(
                            "{kind} `{name}` declared at {site} cannot be called from a scalar expression"
                        ),
                    ));
                } else {
                    let arity = match name.as_str() {
                        "clamp" => 3,
                        "silu" | "rsqrt" => 1,
                        "max" => 2,
                        "sum" if mode == KernelMode::Rows => 1,
                        _ => {
                            return Err(ParseError::new(
                                *span,
                                format!("unknown scalar helper `{name}`"),
                            ));
                        }
                    };
                    (arity, String::new())
                };
                if args.len() != count {
                    return Err(ParseError::new(
                        *span,
                        format!(
                            "scalar helper `{name}`{origin} expects {count} f32 arguments, got {}",
                            args.len()
                        ),
                    ));
                }
                for arg in args {
                    self.check(arg, calls, mode)?;
                }
            }
        }
        Ok(())
    }

    fn prepare(&mut self, helper: &'a Helper, call: Span) -> Result<usize, ParseError> {
        let name = helper.name.as_str();
        if let Some((_, depth)) = self.ready.get(name) {
            return Ok(*depth);
        }
        if self.active.contains(&name) {
            return Err(ParseError::new(
                call,
                format!(
                    "recursive call to scalar helper `{name}` declared at {}",
                    helper.span
                ),
            ));
        }
        if self.active.len() >= MAX_COMPLEXITY {
            return Err(depth_error(call));
        }
        self.active.push(name);
        let mut calls = Vec::new();
        self.check(&helper.body, &mut calls, KernelMode::Scalar)?;
        let mut depth = 1;
        for (callee, span) in calls {
            depth = depth.max(1 + self.prepare(callee, span)?);
            if depth > MAX_COMPLEXITY {
                return Err(depth_error(span));
            }
        }
        self.active.pop();
        let body = self.expand_body(&helper.body, helper.span)?;
        self.ready.insert(name, (body, depth));
        Ok(depth)
    }

    fn expand_body(&self, expr: &Expr, site: Span) -> Result<Expr, ParseError> {
        let mut remaining = MAX_COMPLEXITY;
        self.expand(expr, &[], &mut remaining, site)
    }

    // A callee's template contains no calls. Substitute each argument in its
    // caller's scope, charging repeated operations before building their copies.
    fn expand(
        &self,
        expr: &Expr,
        bindings: &[Expr],
        remaining: &mut usize,
        site: Span,
    ) -> Result<Expr, ParseError> {
        match expr {
            Expr::Param(slot) if !bindings.is_empty() => {
                self.expand(&bindings[*slot], &[], remaining, site)
            }
            Expr::Param(slot) => Ok(Expr::Param(*slot)),
            Expr::Load => Ok(Expr::Load),
            Expr::Width => Ok(Expr::Width),
            Expr::Neg(inner) => {
                charge(remaining, site)?;
                Ok(Expr::Neg(Box::new(
                    self.expand(inner, bindings, remaining, site)?,
                )))
            }
            Expr::Literal(n) => Ok(Expr::Literal(*n)),
            Expr::Binary(op, lhs, rhs) => {
                charge(remaining, site)?;
                Ok(Expr::Binary(
                    *op,
                    Box::new(self.expand(lhs, bindings, remaining, site)?),
                    Box::new(self.expand(rhs, bindings, remaining, site)?),
                ))
            }
            Expr::Call { name, span, args } => {
                let Some((body, _)) = self.ready.get(name.as_str()) else {
                    // Builtins survive inlining. Substitute their operands in the current scope.
                    charge(remaining, *span)?;
                    let args = args
                        .iter()
                        .map(|arg| self.expand(arg, bindings, remaining, site))
                        .collect::<Result<_, _>>()?;
                    return Ok(Expr::Call {
                        name: name.clone(),
                        span: *span,
                        args,
                    });
                };
                let args = args
                    .iter()
                    .map(|arg| self.expand_body(arg, *span))
                    .collect::<Result<Vec<_>, _>>()?;
                self.expand(body, &args, remaining, *span)
            }
        }
    }
}

fn depth_error(span: Span) -> ParseError {
    ParseError::new(
        span,
        format!("scalar helper chain exceeds {MAX_COMPLEXITY} calls"),
    )
}

fn charge(remaining: &mut usize, site: Span) -> Result<(), ParseError> {
    *remaining = remaining.checked_sub(1).ok_or_else(|| {
        ParseError::new(
            site,
            format!("expanded scalar expression exceeds {MAX_COMPLEXITY} operations"),
        )
    })?;
    Ok(())
}

fn into_scalar(expr: Expr, slots: &[ScalarExpr]) -> ScalarExpr {
    match expr {
        Expr::Neg(inner) => ScalarExpr::Unary {
            op: ScalarUnaryOp::Neg,
            expr: Box::new(into_scalar(*inner, slots)),
        },
        Expr::Width => ScalarExpr::Unary {
            op: ScalarUnaryOp::CastF32,
            expr: Box::new(ScalarExpr::Var("cols".into())),
        },
        Expr::Load => ScalarExpr::Load {
            buf: "input".into(),
            index: current_index(),
        },
        Expr::Binary(op, lhs, rhs) => ScalarExpr::Binary {
            op,
            lhs: Box::new(into_scalar(*lhs, slots)),
            rhs: Box::new(into_scalar(*rhs, slots)),
        },
        Expr::Literal(v) => ScalarExpr::Float(f64::from(v)),
        Expr::Param(slot) => slots[slot].clone(),
        Expr::Call { name, args, .. } => {
            let mut args = args.into_iter().map(|e| Box::new(into_scalar(e, slots)));
            let mut next = || args.next().expect("checked builtin arity");
            match name.as_str() {
                "max" => ScalarExpr::Binary {
                    op: ScalarBinaryOp::Max,
                    lhs: next(),
                    rhs: next(),
                },
                "sum" => ScalarExpr::Reduce {
                    op: ScalarReduceOp::Sum,
                    expr: next(),
                },
                "rsqrt" => ScalarExpr::Unary {
                    op: ScalarUnaryOp::Rsqrt,
                    expr: next(),
                },
                "silu" => ScalarExpr::Unary {
                    op: ScalarUnaryOp::Silu,
                    expr: next(),
                },
                "clamp" => ScalarExpr::Clamp {
                    x: next(),
                    lo: next(),
                    hi: next(),
                },
                _ => unreachable!("user calls were inlined"),
            }
        }
    }
}
