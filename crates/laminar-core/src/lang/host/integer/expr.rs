//! Contextual integer literals keep their full magnitude until type checking.
//! Maps and host checks share typed arithmetic and comparison predicates.
use super::{IntType, K, ParseError, Span, TokenCursor, fmt};
use crate::dsl::ScalarBinaryOp as Op;

#[derive(Debug)]
pub(super) struct Expression {
    pub(super) node: Node,
    pub(super) ty: Option<IntType>,
    span: Span,
}

#[derive(Debug)]
pub(super) enum Node {
    Input,
    Index,
    Scalar(usize),
    Literal(i64, Option<String>),
    Binary(Op, Box<Expression>, Box<Expression>),
    Cast(IntType, Box<Expression>),
    Select(Box<Expression>, Box<Expression>, Box<Expression>),
}

pub(super) fn comparison(op: Op) -> bool {
    matches!(op, Op::Eq | Op::Ne | Op::Lt | Op::Le | Op::Gt | Op::Ge)
}

#[derive(Clone, Copy)]
pub(super) struct Scope<'a> {
    pub vector: Option<(&'a str, &'a str, IntType)>,
    pub scalars: &'a [(String, IntType)],
}

struct Reader<'a> {
    scope: Scope<'a>,
    budget: usize,
}

impl Reader<'_> {
    fn expression(&mut self, cur: &mut TokenCursor<'_>, min: u8) -> Result<Expression, ParseError> {
        let span = cur.peek().span;
        self.budget = self
            .budget
            .checked_sub(1)
            .ok_or_else(|| ParseError::new(span, "integer expression is too complex"))?;
        let mut lhs = if cur.at(&K::LParen) {
            cur.bump();
            let e = self.expression(cur, 0)?;
            cur.expect(&K::RParen)?;
            e
        } else if matches!(cur.peek().kind, K::Minus | K::Int(_)) {
            literal(cur)?
        } else {
            let (name, site) = cur.expect_ident("integer expression")?;
            let (node, ty) = if let Some((input, index, ty)) = self.scope.vector
                && name == input
            {
                cur.expect(&K::LBracket)?;
                cur.expect_keyword(index)?;
                cur.expect(&K::RBracket)?;
                (Node::Input, Some(ty))
            } else if self.scope.vector.is_some_and(|(_, index, _)| name == index) {
                (Node::Index, Some(IntType::U32))
            } else if let Some(slot) = self.scope.scalars.iter().position(|(n, _)| n == &name) {
                (Node::Scalar(slot), Some(self.scope.scalars[slot].1))
            } else if name == "select" {
                cur.expect(&K::LParen)?;
                let pred = self.expression(cur, 0)?;
                cur.expect(&K::Comma)?;
                let yes = self.expression(cur, 0)?;
                cur.expect(&K::Comma)?;
                let no = self.expression(cur, 0)?;
                cur.expect(&K::RParen)?;
                let ty = yes.ty.or(no.ty);
                (
                    Node::Select(Box::new(pred), Box::new(yes), Box::new(no)),
                    ty,
                )
            } else if let Some(to) = IntType::named(&name) {
                cur.expect(&K::LParen)?;
                let operand = self.expression(cur, 0)?;
                cur.expect(&K::RParen)?;
                (Node::Cast(to, Box::new(operand)), Some(to))
            } else {
                return Err(ParseError::new(
                    site,
                    format!("unknown integer expression `{name}`"),
                ));
            };
            Expression { node, ty, span }
        };
        loop {
            let op = match cur.peek().kind {
                K::Plus => Op::Add,
                K::Minus => Op::Sub,
                K::Star => Op::Mul,
                K::EqEq => Op::Eq,
                K::BangEq => Op::Ne,
                K::Lt => Op::Lt,
                K::Le => Op::Le,
                K::Gt => Op::Gt,
                K::Ge => Op::Ge,
                K::Slash | K::Percent => {
                    return Err(ParseError::new(
                        cur.peek().span,
                        "integer division and remainder are not supported",
                    ));
                }
                _ => break,
            };
            if op.precedence() < min {
                break;
            }
            let site = cur.bump().span;
            let rhs = self.expression(cur, op.precedence() + 1)?;
            let ty = if comparison(op) {
                None
            } else {
                lhs.ty.or(rhs.ty)
            };
            lhs = Expression {
                node: Node::Binary(op, Box::new(lhs), Box::new(rhs)),
                ty,
                span: site,
            };
        }
        Ok(lhs)
    }
}

fn literal(cur: &mut TokenCursor<'_>) -> Result<Expression, ParseError> {
    let span = cur.peek().span;
    let negative = cur.at(&K::Minus);
    if negative {
        cur.bump();
    }
    let magnitude = cur.expect_u32("integer literal")?;
    let v = if negative {
        -i64::from(magnitude)
    } else {
        i64::from(magnitude)
    };
    let mut suffix = None;
    let mut ty = None;
    if let K::Ident(text) = &cur.peek().kind {
        ty = IntType::named(text);
        if ty.is_some() || text == "u" {
            suffix = Some(text.clone());
            cur.bump();
        }
    }
    Ok(Expression {
        node: Node::Literal(v, suffix),
        ty,
        span,
    })
}

impl Scope<'_> {
    fn read(self, cur: &mut TokenCursor<'_>) -> Result<Expression, ParseError> {
        Reader {
            scope: self,
            budget: super::super::scalar::MAX_COMPLEXITY,
        }
        .expression(cur, 0)
    }

    pub(super) fn value(
        self,
        cur: &mut TokenCursor<'_>,
        ty: IntType,
    ) -> Result<Expression, ParseError> {
        let mut e = self.read(cur)?;
        e.check(ty)?;
        Ok(e)
    }

    pub(super) fn predicate(self, cur: &mut TokenCursor<'_>) -> Result<Expression, ParseError> {
        let mut e = self.read(cur)?;
        e.check_predicate()?;
        Ok(e)
    }
}

impl Expression {
    fn check_predicate(&mut self) -> Result<(), ParseError> {
        if let Node::Binary(op, a, b) = &mut self.node
            && comparison(*op)
        {
            let operand = a.ty.or(b.ty).unwrap_or(IntType::U32);
            a.check(operand)?;
            return b.check(operand);
        }
        Err(ParseError::new(self.span, "expected an integer comparison"))
    }

    fn check(&mut self, want: IntType) -> Result<(), ParseError> {
        if let Some(actual) = self.ty
            && actual != want
        {
            return Err(ParseError::new(
                self.span,
                format!("expected {want}, found {actual}, use an explicit integer cast"),
            ));
        }
        self.ty = Some(want);
        match &mut self.node {
            Node::Input | Node::Index | Node::Scalar(_) => {}
            Node::Literal(v, suffix) => {
                if !want.contains(*v) || (suffix.as_deref() == Some("u") && want == IntType::I32) {
                    return Err(ParseError::new(
                        self.span,
                        format!("literal {v} does not fit {want}"),
                    ));
                }
            }
            Node::Cast(_, arg) => arg.check(arg.ty.unwrap_or(want))?,
            Node::Binary(op, a, b) => {
                if comparison(*op) {
                    return Err(ParseError::new(
                        self.span,
                        "comparison produces a predicate, use select(condition, yes, no)",
                    ));
                }
                a.check(want)?;
                b.check(want)?;
            }
            Node::Select(pred, yes, no) => {
                pred.check_predicate()?;
                yes.check(want)?;
                no.check(want)?;
            }
        }
        Ok(())
    }

    pub(super) fn write(
        &self,
        f: &mut fmt::Formatter<'_>,
        scope: Scope<'_>,
        parent: u8,
    ) -> fmt::Result {
        match &self.node {
            Node::Input => {
                let (input, index, _) = scope.vector.unwrap();
                write!(f, "{input}[{index}]")
            }
            Node::Index => f.write_str(scope.vector.unwrap().1),
            Node::Scalar(i) => f.write_str(&scope.scalars[*i].0),
            Node::Literal(v, suffix) => write!(f, "{v}{}", suffix.as_deref().unwrap_or_default()),
            Node::Cast(to, arg) => {
                write!(f, "{to}(")?;
                arg.write(f, scope, 0)?;
                f.write_str(")")
            }
            Node::Select(p, a, b) => {
                f.write_str("select(")?;
                p.write(f, scope, 0)?;
                f.write_str(", ")?;
                a.write(f, scope, 0)?;
                f.write_str(", ")?;
                b.write(f, scope, 0)?;
                f.write_str(")")
            }
            Node::Binary(op, l, r) => {
                let prec = op.precedence();
                if prec < parent {
                    f.write_str("(")?;
                }
                l.write(f, scope, prec)?;
                write!(f, " {} ", op.infix_token().unwrap())?;
                r.write(f, scope, prec + 1)?;
                if prec < parent {
                    f.write_str(")")?;
                }
                Ok(())
            }
        }
    }
}
