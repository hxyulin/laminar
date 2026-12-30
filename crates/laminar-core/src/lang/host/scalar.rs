//! Pure f32 expressions shared by value maps and scalar helpers.
//! Keep calls in the source tree so formatting survives inlining.

use std::fmt;

use super::{FunctionHead, value::Axis};
use crate::{
    dsl::ScalarBinaryOp,
    lang::{ParseError, Span, cursor::TokenCursor, lexer::TokenKind as K},
};

#[derive(Debug)]
pub(super) struct Helper {
    pub(super) name: String,
    pub(super) span: Span,
    pub(super) params: Vec<(String, Span)>,
    pub(super) body: Expr,
}

#[derive(Debug)]
pub(super) enum Expr {
    Width,
    Neg(Box<Expr>),
    Load,
    Literal(f32),
    Param(usize),
    Binary(ScalarBinaryOp, Box<Expr>, Box<Expr>),
    Call {
        name: String,
        span: Span,
        args: Vec<Expr>,
    },
}

// Bound both parser recursion and left-associated trees traversed later.
// The arity limit also bounds the number of leaves in a single wide call.
pub(super) const MAX_COMPLEXITY: usize = 64;
const MAX_ARITY: usize = 64;

pub(super) fn parse(
    cur: &mut TokenCursor<'_>,
    FunctionHead { name, span, first }: FunctionHead,
) -> Result<Helper, ParseError> {
    scalar_type(cur, "parameter")?;
    let mut params = vec![first];
    while cur.at(&K::Comma) {
        cur.bump();
        if cur.at(&K::RParen) {
            break;
        }
        check_arity(params.len(), cur.peek().span)?;
        let (param, site) = cur.expect_ident("scalar parameter")?;
        if let Some((_, first)) = params.iter().find(|(other, _)| *other == param) {
            return Err(ParseError::new(
                site,
                format!("duplicate parameter `{param}`, first declared at {first}"),
            ));
        }
        cur.expect(&K::Colon)?;
        scalar_type(cur, "parameter")?;
        params.push((param, site));
    }
    cur.expect(&K::RParen)?;
    cur.expect(&K::Arrow)?;
    scalar_type(cur, "result")?;
    cur.expect(&K::LBrace)?;
    let body = Scope::Helper(&params).parse_body(cur).map_err(|err| {
        ParseError::new(
            err.span,
            format!(
                "{} (scalar helper `{name}` declared at {span})",
                err.message
            ),
        )
    })?;
    Ok(Helper {
        name,
        span,
        params,
        body,
    })
}

fn scalar_type(cur: &mut TokenCursor<'_>, what: &str) -> Result<(), ParseError> {
    if !cur.at_ident("f32") || cur.peek_next().kind == K::LBracket {
        return Err(ParseError::new(
            cur.peek().span,
            format!("expected f32 scalar helper {what}"),
        ));
    }
    cur.bump();
    Ok(())
}

fn check_arity(count: usize, span: Span) -> Result<(), ParseError> {
    if count >= MAX_ARITY {
        return Err(ParseError::new(
            span,
            format!("a scalar helper accepts at most {MAX_ARITY} arguments"),
        ));
    }
    Ok(())
}

pub(super) enum Scope<'a> {
    Map {
        input: &'a str,
        axes: &'a [Axis],
        params: &'a [String],
        rows: bool,
    },
    Helper(&'a [(String, Span)]),
}

impl Scope<'_> {
    pub(super) fn parse_body(&self, cur: &mut TokenCursor<'_>) -> Result<Expr, ParseError> {
        let value = self.parse_expr(cur)?;
        cur.expect(&K::RBrace)?;
        Ok(value)
    }

    pub(super) fn parse_expr(&self, cur: &mut TokenCursor<'_>) -> Result<Expr, ParseError> {
        let mut budget = MAX_COMPLEXITY;
        self.expression(cur, 0, &mut budget)
    }

    fn expression(
        &self,
        cur: &mut TokenCursor<'_>,
        min_prec: u8,
        budget: &mut usize,
    ) -> Result<Expr, ParseError> {
        let mut lhs = if cur.at(&K::LParen) {
            charge(budget, cur.bump().span)?;
            let inner = self.expression(cur, 0, budget)?;
            cur.expect(&K::RParen)?;
            inner
        } else if cur.at(&K::Minus) && !matches!(cur.peek_next().kind, K::Float(_) | K::Int(_)) {
            charge(budget, cur.bump().span)?;
            Expr::Neg(Box::new(self.expression(cur, u8::MAX, budget)?))
        } else if matches!(cur.peek().kind, K::Minus | K::Float(_) | K::Int(_)) {
            let span = cur.peek().span;
            let value = cur.expect_f32("an f32 literal")?;
            if !value.is_finite() {
                return Err(ParseError::new(span, "literal exceeds finite f32 range"));
            }
            Expr::Literal(value)
        } else {
            let (name, span) = cur.expect_ident("f32 scalar expression")?;
            if cur.at_colon_colon() || cur.at(&K::Dot) {
                return Err(ParseError::new(
                    span,
                    format!("calls involving `{name}` are unsupported inside a scalar expression"),
                ));
            }
            if cur.at(&K::LParen) {
                self.call(cur, name, span, budget)?
            } else {
                self.reference(cur, &name, span)?
            }
        };
        loop {
            let op = match cur.peek().kind {
                K::Plus => ScalarBinaryOp::Add,
                K::Star => ScalarBinaryOp::Mul,
                K::Slash => ScalarBinaryOp::Div,
                _ => break,
            };
            if op.precedence() < min_prec {
                break;
            }
            charge(budget, cur.bump().span)?;
            let rhs = self.expression(cur, op.precedence() + 1, budget)?;
            lhs = Expr::Binary(op, Box::new(lhs), Box::new(rhs));
        }
        Ok(lhs)
    }

    fn call(
        &self,
        cur: &mut TokenCursor<'_>,
        name: String,
        span: Span,
        budget: &mut usize,
    ) -> Result<Expr, ParseError> {
        let local = match self {
            Self::Map {
                input,
                axes,
                params,
                ..
            } => {
                *input == name
                    || params.contains(&name)
                    || axes.iter().any(|a| a.dim == name || a.index == name)
            }
            Self::Helper(params) => params.iter().any(|(param, _)| param == &name),
        };
        if local {
            return Err(ParseError::new(
                span,
                format!("local binding `{name}` is not callable"),
            ));
        }
        charge(budget, span)?;
        cur.bump();
        if let Self::Map {
            rows: true, axes, ..
        } = self
            && name == "f32"
        {
            cur.expect_keyword(&axes[1].dim)?;
            cur.expect(&K::RParen)?;
            return Ok(Expr::Width);
        }
        let mut args = Vec::new();
        while !cur.at(&K::RParen) {
            check_arity(args.len(), cur.peek().span)?;
            args.push(self.expression(cur, 0, budget)?);
            if !cur.at(&K::Comma) {
                break;
            }
            cur.bump();
        }
        cur.expect(&K::RParen)?;
        Ok(Expr::Call { name, span, args })
    }

    fn reference(
        &self,
        cur: &mut TokenCursor<'_>,
        name: &str,
        span: Span,
    ) -> Result<Expr, ParseError> {
        match self {
            Self::Helper(params) => {
                let Some(slot) = params.iter().position(|(param, _)| param == name) else {
                    return Err(ParseError::new(
                        span,
                        format!("unknown capture `{name}` in scalar helper"),
                    ));
                };
                if cur.at(&K::LBracket) {
                    return Err(ParseError::new(
                        span,
                        format!(
                            "cannot index f32 parameter `{name}` declared at {}",
                            params[slot].1
                        ),
                    ));
                }
                Ok(Expr::Param(slot))
            }
            Self::Map {
                input,
                axes,
                params,
                ..
            } => {
                if let Some(slot) = params.iter().position(|param| param == name) {
                    return Ok(Expr::Param(slot));
                }
                if axes.iter().any(|a| a.dim == name || a.index == name) {
                    return Err(ParseError::new(
                        span,
                        format!("expected f32, found integer `{name}`"),
                    ));
                }
                if name != *input {
                    return Err(ParseError::new(
                        span,
                        format!("unknown capture `{name}` in value map"),
                    ));
                }
                let expected = || {
                    axes.iter()
                        .map(|a| a.index.as_str())
                        .collect::<Vec<_>>()
                        .join(", ")
                };
                if !cur.at(&K::LBracket) {
                    return Err(ParseError::new(
                        span,
                        format!(
                            "expected f32 element `{input}[{}]`, found tensor `{input}`",
                            expected()
                        ),
                    ));
                }
                cur.bump();
                // The flattened pointwise lowering is valid only when the
                // complete coordinate tuple matches the declared axis order.
                for (i, axis) in axes.iter().enumerate() {
                    let delimiter = if i + 1 == axes.len() {
                        K::RBracket
                    } else {
                        K::Comma
                    };
                    if !cur.at_ident(&axis.index) || cur.peek_next().kind != delimiter {
                        return Err(ParseError::new(
                            cur.peek().span,
                            format!(
                                "cannot establish bounds for this access, expected `{name}[{}]`",
                                expected()
                            ),
                        ));
                    }
                    cur.bump();
                    cur.bump();
                }
                Ok(Expr::Load)
            }
        }
    }

    pub(super) fn write_expr(
        &self,
        f: &mut fmt::Formatter<'_>,
        expr: &Expr,
        parent: u8,
    ) -> fmt::Result {
        match (self, expr) {
            (_, Expr::Literal(v)) => write!(f, "{v:?}"),
            (Self::Map { params, .. }, Expr::Param(slot)) => f.write_str(&params[*slot]),
            (Self::Map { axes, .. }, Expr::Width) => write!(f, "f32({})", axes[1].dim),
            (_, Expr::Neg(inner)) => {
                f.write_str("-")?;
                self.write_expr(f, inner, u8::MAX)
            }
            (Self::Map { input, axes, .. }, Expr::Load) => {
                write!(f, "{input}[")?;
                for (i, axis) in axes.iter().enumerate() {
                    if i > 0 {
                        f.write_str(", ")?;
                    }
                    f.write_str(&axis.index)?;
                }
                f.write_str("]")
            }
            (Self::Helper(params), Expr::Param(slot)) => f.write_str(&params[*slot].0),
            (_, Expr::Call { name, args, .. }) => {
                write!(f, "{name}(")?;
                for (i, arg) in args.iter().enumerate() {
                    if i != 0 {
                        f.write_str(", ")?;
                    }
                    self.write_expr(f, arg, 0)?;
                }
                f.write_str(")")
            }
            (_, Expr::Binary(op, lhs, rhs)) => {
                let prec = op.precedence();
                if prec < parent {
                    f.write_str("(")?;
                }
                self.write_expr(f, lhs, prec)?;
                write!(
                    f,
                    " {} ",
                    op.infix_token().expect("scalar operators are infix")
                )?;
                // Preserve grouping even for addition and multiplication on f32.
                self.write_expr(f, rhs, prec + 1)?;
                if prec < parent {
                    f.write_str(")")?;
                }
                Ok(())
            }
            _ => unreachable!("a scalar reference belongs to its original scope"),
        }
    }
}

fn charge(budget: &mut usize, span: Span) -> Result<(), ParseError> {
    *budget = budget
        .checked_sub(1)
        .ok_or_else(|| ParseError::new(span, "scalar expression is too complex"))?;
    Ok(())
}

impl fmt::Display for Helper {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "fn {}(", self.name)?;
        for (i, (param, _)) in self.params.iter().enumerate() {
            if i != 0 {
                f.write_str(", ")?;
            }
            write!(f, "{param}: f32")?;
        }
        f.write_str(") -> f32 {\n    ")?;
        Scope::Helper(&self.params).write_expr(f, &self.body, 0)?;
        f.write_str("\n}")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lang::lexer::tokenize;

    fn helper(source: &str) -> Result<Helper, ParseError> {
        let tokens = tokenize(source)?;
        let mut pos = 0;
        let mut cur = TokenCursor::new(&tokens, &mut pos);
        let head = FunctionHead::parse(&mut cur)?;
        let item = parse(&mut cur, head)?;
        cur.expect(&K::Eof)?;
        Ok(item)
    }

    #[test]
    fn scalar_calls_share_the_expression_budget() {
        let calls = "g(".repeat(MAX_COMPLEXITY);
        let closes = ")".repeat(MAX_COMPLEXITY);
        let source = format!("fn f(x:f32)->f32 {{ {calls}x{closes} }}");
        assert!(helper(&source).is_ok());
        for extra in ["x+x", "(x)", "g(x)"] {
            let error = helper(&source.replace("x)", &format!("{extra})"))).unwrap_err();
            assert!(error.message.contains("too complex"), "{error}");
        }
    }

    #[test]
    fn parameter_and_argument_limits_agree() {
        let names: Vec<_> = (0..MAX_ARITY).map(|i| format!("x{i}")).collect();
        let params = names.join(": f32, ");
        let args = names.join(", ");
        let source = format!("fn f({params}: f32,) -> f32 {{ g({args},) }}");
        let canonical = helper(&source).unwrap().to_string();
        assert_eq!(
            canonical,
            format!("fn f({params}: f32) -> f32 {{\n    g({args})\n}}")
        );
        for item in [
            source.replace("fn f(", "fn f(y:f32,"),
            source.replace("g(", "g(x0,"),
        ] {
            assert!(helper(&item).unwrap_err().message.contains("at most"));
        }
    }
}
