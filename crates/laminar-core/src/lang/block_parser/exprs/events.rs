//! Resolve postfix block expression events in the current kernel scope.
//! Each operand carries its source range so reductions cannot skip tokens or
//! cross a nested expression boundary. Calls resolve in source order.

use std::ops::Range;

use super::{BlockExpr, BlockParser, BlockUnaryOp, ParseError, TokenCursor, TokenKind as K};
use crate::lang::{Span, lexer::Token};

/// Syntax operations emitted by the block expression grammar.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BlockExprEvent {
    /// Start a nested expression at the given token.
    Begin = 1,
    /// Finish an expression at its exclusive end.
    End,
    /// Numeric literal, including any suffix.
    Number,
    /// Numeric literal beginning with a minus sign.
    Negative,
    /// Boolean literal.
    Bool,
    /// Reference to a variable.
    Name,
    /// Architecture, backend or scalar type predicate.
    Predicate,
    /// Associated codec constant.
    Assoc,
    /// Apply a prefix operator to the last operand.
    Unary,
    /// Combine two operands at a binary operator.
    Binary,
    /// Convert the previous operand to a scalar type.
    Cast,
    /// Select a vector lane from the previous operand.
    Lane,
    /// Open a parenthesized expression.
    Group,
    /// Closing parenthesis of a group.
    CloseGroup,
    /// Function, intrinsic or qualified method call.
    Call,
    /// Closing parenthesis of the call.
    CloseCall,
    /// Begin a buffer read.
    Index,
    /// Closing bracket of the buffer index.
    CloseIndex,
    /// Begin a conditional expression.
    Select,
    /// Closing brace of the last alternative.
    CloseSelect,
    /// Intrinsic with explicit type arguments.
    Generic,
    /// Closing parenthesis of a generic intrinsic.
    CloseGeneric,
}

/// Parsed expression or the event prefix preceding a syntax diagnostic.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BlockExprSyntax {
    /// Number of tokens before the next delimiter or the first error.
    pub consumed: usize,
    /// Postfix operations with offsets relative to the first input token.
    pub events: Vec<(BlockExprEvent, usize)>,
    /// Report this after checking earlier terms for semantic errors.
    pub error: Option<ParseError>,
}

/// Read one expression from a token suffix that includes the final EOF.
pub type BlockExprParser<'a> = dyn Fn(&[Token]) -> Result<BlockExprSyntax, ParseError> + 'a;

use BlockExprEvent as E;

struct Events {
    start: usize,
    span: Span,
    remaining: std::vec::IntoIter<(E, usize)>,
    error: Option<ParseError>,
}

impl Events {
    fn invalid(&self) -> ParseError {
        ParseError::new(self.span, "invalid block expression parser events")
    }

    fn next(&mut self) -> Result<(E, usize), ParseError> {
        match self.remaining.next() {
            Some((event, offset)) => Ok((event, self.start + offset)),
            None => Err(self.error.take().unwrap_or_else(|| self.invalid())),
        }
    }

    fn expect(&mut self, event: E, position: usize) -> Result<(), ParseError> {
        if self.next()? != (event, position) {
            return Err(self.invalid());
        }
        Ok(())
    }
}

struct Operand {
    expr: BlockExpr,
    range: Range<usize>,
}

impl BlockParser<'_> {
    pub(in crate::lang::block_parser) fn resolve_expression(
        &mut self,
        syntax: BlockExprSyntax,
    ) -> Result<BlockExpr, ParseError> {
        let start = *self.cur.pos;
        let span = self.cur.peek().span;
        if syntax.consumed >= self.cur.tokens.len() - start
            || syntax
                .events
                .iter()
                .any(|&(_, offset)| offset > syntax.consumed)
        {
            return Err(ParseError::new(
                span,
                "invalid block expression token count",
            ));
        }
        let mut events = Events {
            start,
            span,
            remaining: syntax.events.into_iter(),
            error: syntax.error,
        };
        let result = self.expression_events(&mut events)?;
        if events.remaining.len() != 0 || *self.cur.pos != start + syntax.consumed {
            return Err(events.invalid());
        }
        if let Some(err) = events.error {
            return Err(err);
        }
        Ok(result)
    }

    fn expression_events(&mut self, events: &mut Events) -> Result<BlockExpr, ParseError> {
        let start = *self.cur.pos;
        events.expect(E::Begin, start)?;
        let mut stack = Vec::<Operand>::new();
        loop {
            let (event, at) = events.next()?;
            let end = *self.cur.pos;
            let mut pop = || stack.pop().ok_or_else(|| events.invalid());
            let (first, expr) = match event {
                E::End => {
                    let result = pop()?;
                    if end != at || result.range != (start..at) || !stack.is_empty() {
                        return Err(events.invalid());
                    }
                    return Ok(result.expr);
                }
                E::Unary => {
                    let arg = pop()?;
                    if at + 1 != arg.range.start || at < start {
                        return Err(events.invalid());
                    }
                    let op = match self.cur.tokens[at].kind {
                        K::Minus => BlockUnaryOp::Neg,
                        K::Bang => BlockUnaryOp::Not,
                        _ => return Err(events.invalid()),
                    };
                    (at, arg.expr.unary(op))
                }
                E::Binary => {
                    let rhs = pop()?;
                    let lhs = pop()?;
                    let mut position = at;
                    let cursor = TokenCursor::new(self.cur.tokens, &mut position);
                    let (op, _, width) =
                        Self::binary_operator(&cursor).ok_or_else(|| events.invalid())?;
                    if lhs.range.end != at || rhs.range.start != at + width {
                        return Err(events.invalid());
                    }
                    (lhs.range.start, lhs.expr.bin(op, rhs.expr))
                }
                E::Cast if at == end && self.cur.at_ident("as") => {
                    let arg = pop()?;
                    self.cur.bump();
                    let to = self.expect_scalar_type("cast target type")?;
                    (arg.range.start, arg.expr.cast(to))
                }
                E::Lane if at == end && self.cur.at(&K::Dot) && !self.cur.at_range_dots() => {
                    let arg = pop()?;
                    (arg.range.start, self.vector_lane(arg.expr)?)
                }
                _ if at >= end => {
                    // Infix operators and unary prefixes are visited after their operands.
                    *self.cur.pos = at;
                    (at, self.expression_atom(event, events)?)
                }
                _ => return Err(events.invalid()),
            };
            stack.push(Operand {
                expr,
                range: first..*self.cur.pos,
            });
        }
    }

    fn expression_atom(&mut self, event: E, events: &mut Events) -> Result<BlockExpr, ParseError> {
        match event {
            E::Number | E::Negative => {
                let neg = event == E::Negative;
                if neg {
                    self.cur.expect(&K::Minus)?;
                }
                match self.cur.peek().kind {
                    K::Int(_) => self.parse_int_literal(neg),
                    K::Float(_) => self.parse_float_literal(neg),
                    _ => Err(events.invalid()),
                }
            }
            E::Bool => {
                let value = self.cur.expect_bool("boolean literal")?;
                Ok(BlockExpr::BoolLit(value))
            }
            E::Name => {
                let (name, span) = self.cur.expect_ident("variable name")?;
                self.check_declared(&name, span)?;
                Ok(BlockExpr::Var(name))
            }
            E::Predicate => self
                .try_parse_target_or_dtype_predicate()?
                .ok_or_else(|| events.invalid()),
            E::Assoc => {
                let (name, _) = self.cur.expect_ident("codec name")?;
                self.cur.bump_colon_colon()?;
                let (member, span) = self.cur.expect_ident("associated member name")?;
                self.eval_block_codec_assoc(&name, &member, span)
            }
            E::Group => {
                self.cur.expect(&K::LParen)?;
                let expr = self.expression_events(events)?;
                events.expect(E::CloseGroup, *self.cur.pos)?;
                self.cur.expect(&K::RParen)?;
                Ok(expr)
            }
            E::Generic => {
                let (name, span) = self.cur.expect_ident("generic intrinsic name")?;
                let expr =
                    self.parse_generic_expr_call(&name, span, |p| p.expression_events(events))?;
                events.expect(E::CloseGeneric, *self.cur.pos - 1)?;
                Ok(expr)
            }
            E::Index => {
                let (buf, span) = self.cur.expect_ident("buffer name")?;
                let binding = self.lookup_buffer(&buf, span)?;
                self.cur.expect(&K::LBracket)?;
                let index = self.expression_events(events)?;
                events.expect(E::CloseIndex, *self.cur.pos)?;
                self.cur.expect(&K::RBracket)?;
                Ok(self.index_load(buf, binding, index))
            }
            E::Call => self.call_events(events),
            E::Select => self.select_events(events),
            _ => Err(events.invalid()),
        }
    }

    fn call_events(&mut self, events: &mut Events) -> Result<BlockExpr, ParseError> {
        let (mut name, mut span) = self.cur.expect_ident("function name")?;
        if self.cur.at_colon_colon() {
            self.cur.bump_colon_colon()?;
            let (member, member_span) = self.cur.expect_ident("associated member name")?;
            name = format!("{name}::{member}");
            span = member_span;
        }
        self.cur.expect(&K::LParen)?;
        let mut args = Vec::new();
        while matches!(events.remaining.as_slice().first(), Some((E::Begin, _))) {
            args.push(self.expression_events(events)?);
            if !self.cur.at(&K::Comma) {
                break;
            }
            self.cur.bump();
        }
        events.expect(E::CloseCall, *self.cur.pos)?;
        self.cur.expect(&K::RParen)?;
        self.resolve_call(&name, span, args)
    }

    fn select_events(&mut self, events: &mut Events) -> Result<BlockExpr, ParseError> {
        self.cur.expect_keyword("if")?;
        let cond = self.expression_events(events)?;
        self.cur.expect(&K::LBrace)?;
        let when_true = self.expression_events(events)?;
        self.cur.expect(&K::RBrace)?;
        self.cur.expect_keyword("else")?;
        let when_false = if self.cur.at_ident("if") {
            self.expression_events(events)?
        } else {
            self.cur.expect(&K::LBrace)?;
            let value = self.expression_events(events)?;
            self.cur.expect(&K::RBrace)?;
            value
        };
        events.expect(E::CloseSelect, *self.cur.pos - 1)?;
        Ok(BlockExpr::select(cond, when_true, when_false))
    }
}
