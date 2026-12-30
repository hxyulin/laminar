//! Resolve postfix events with the same intrinsic constructors as the Rust grammar.

use super::{
    Arguments, IndexCond, IndexExpr, ParseError, QuantEncoding, Span, TileBinaryOp, TileExpr,
    TileUnaryOp, Token, TokenCursor, TokenKind as K, comparison, index_integer, index_name,
    intrinsic, negate_index, tile_integer, tile_name,
};
use TileEvent as E;
use std::collections::BTreeSet;

/// Syntax for a descriptor suffix. Operators and intrinsic calls follow their operands.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TileEvent {
    /// A descriptor ending in a semicolon.
    Semi = 1,
    /// Outer opening brace.
    Open,
    /// Epilogue keyword.
    Epilogue,
    /// Epilogue opening brace.
    Body,
    /// Tile integer literal.
    Int,
    /// Tile floating-point literal.
    Float,
    /// Tile variable or scalar parameter.
    Name,
    /// Tile negation.
    Unary,
    /// Tile arithmetic.
    Binary,
    /// Buffer parameter.
    Buffer,
    /// First token of an encoding.
    Encoding,
    /// Integer index literal.
    IndexInt,
    /// Coordinate, bound or parameter.
    IndexName,
    /// Index negation.
    IndexNeg,
    /// Index arithmetic.
    IndexBinary,
    /// Index load or select.
    IndexCall,
    /// Buffer non-null test.
    NonNull,
    /// Index comparison.
    Compare,
    /// Conjunction or disjunction.
    Logic,
    /// Tile intrinsic.
    Call,
    /// Epilogue closing brace.
    EndBody,
    /// Outer closing brace.
    Close,
}

/// Parsed descriptor suffix, or completed events before a syntax error.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TileSyntax {
    /// Number of consumed tokens, excluding EOF.
    pub consumed: usize,
    /// Event and zero-based offset of its source token.
    pub events: Vec<(TileEvent, usize)>,
    /// Resolve preceding integer literals and encodings before reporting this error.
    pub error: Option<ParseError>,
}

/// Parse the suffix after the descriptor's closing parenthesis.
/// The container is `contract`, `tiled_gemm` or `scan`.
pub type TileParser<'a> = dyn Fn(&[Token], &str) -> Result<TileSyntax, ParseError> + 'a;

fn invalid(span: Span) -> ParseError {
    ParseError::new(span, "invalid tile parser events")
}

enum Value {
    Tile(TileExpr),
    Index(IndexExpr),
    Condition(IndexCond),
    Buffer(String),
    Encoding(QuantEncoding),
}

struct Stack {
    operands: Vec<(usize, Value)>,
    span: Span,
}

impl Arguments for Stack {
    fn tile(&mut self) -> Result<TileExpr, ParseError> {
        match self.operands.pop() {
            Some((_, Value::Tile(x))) => Ok(x),
            _ => Err(invalid(self.span)),
        }
    }

    fn index(&mut self) -> Result<IndexExpr, ParseError> {
        match self.operands.pop() {
            Some((_, Value::Index(x))) => Ok(x),
            _ => Err(invalid(self.span)),
        }
    }

    fn buffer(&mut self) -> Result<String, ParseError> {
        match self.operands.pop() {
            Some((_, Value::Buffer(x))) => Ok(x),
            _ => Err(invalid(self.span)),
        }
    }

    fn encoding(&mut self) -> Result<QuantEncoding, ParseError> {
        match self.operands.pop() {
            Some((_, Value::Encoding(x))) => Ok(x),
            _ => Err(invalid(self.span)),
        }
    }
}

impl Stack {
    fn condition(&mut self) -> Result<IndexCond, ParseError> {
        match self.operands.pop() {
            Some((_, Value::Condition(x))) => Ok(x),
            _ => Err(invalid(self.span)),
        }
    }

    fn call(&mut self, event: E, at: usize, name: &str) -> Result<Value, ParseError> {
        // A call's arguments are the suffix with token positions after its name.
        // Reverse that suffix so the shared resolver gets the first argument first.
        let start = self
            .operands
            .iter()
            .rposition(|&(pos, _)| pos <= at)
            .map_or(0, |i| i + 1);
        self.operands[start..].reverse();
        let value = match (event, name) {
            (E::Call, _) => Value::Tile(intrinsic(name, self.span, self)?),
            (E::IndexCall, "load_idx") => {
                Value::Index(IndexExpr::load_int(self.buffer()?, self.index()?))
            }
            (E::IndexCall, "load_ptr_idx") => Value::Index(IndexExpr::load_ptr_int(
                self.encoding()?,
                self.index()?,
                self.index()?,
            )),
            (E::IndexCall, "select_idx") => Value::Index(IndexExpr::select(
                self.condition()?,
                self.index()?,
                self.index()?,
            )),
            (E::NonNull, "non_null") => Value::Condition(IndexCond::NonNull(self.buffer()?)),
            _ => return Err(invalid(self.span)),
        };
        if self.operands.len() != start {
            return Err(invalid(self.span));
        }
        Ok(value)
    }

    fn binary(&mut self, event: E, tok: &Token) -> Result<Value, ParseError> {
        match event {
            E::Binary => {
                let op = match tok.kind {
                    K::Plus => TileBinaryOp::Add,
                    K::Minus => TileBinaryOp::Sub,
                    K::Star => TileBinaryOp::Mul,
                    K::Slash => TileBinaryOp::Div,
                    _ => return Err(invalid(tok.span)),
                };
                let rhs = self.tile()?;
                Ok(Value::Tile(TileExpr::binary(op, self.tile()?, rhs)))
            }
            E::IndexBinary => {
                let rhs = self.index()?;
                let lhs = self.index()?;
                Ok(Value::Index(match tok.kind {
                    K::Plus => IndexExpr::add_expr(lhs, rhs),
                    K::Minus => IndexExpr::sub_expr(lhs, rhs),
                    K::Star => IndexExpr::mul_expr(lhs, rhs),
                    K::Slash => IndexExpr::div_expr(lhs, rhs),
                    K::Percent => IndexExpr::modulo(lhs, rhs),
                    _ => return Err(invalid(tok.span)),
                }))
            }
            E::Compare => {
                let rhs = self.index()?;
                Ok(Value::Condition(IndexCond::cmp(
                    comparison(tok)?,
                    self.index()?,
                    rhs,
                )))
            }
            E::Logic => {
                let rhs = self.condition()?;
                let lhs = self.condition()?;
                Ok(Value::Condition(match tok.kind {
                    K::AndAnd => IndexCond::and_expr(lhs, rhs),
                    K::OrOr => IndexCond::or_expr(lhs, rhs),
                    _ => return Err(invalid(tok.span)),
                }))
            }
            _ => Err(invalid(tok.span)),
        }
    }
}

impl TileSyntax {
    pub(super) fn resolve(
        self,
        tokens: &[Token],
        locals: &[&str],
        params: &BTreeSet<String>,
    ) -> Result<Option<TileExpr>, ParseError> {
        let span = tokens[0].span;
        if self.consumed >= tokens.len() {
            return Err(invalid(span));
        }
        let mut stack = Stack {
            operands: Vec::new(),
            span,
        };
        // A balanced stack alone cannot detect an omitted negation or unary
        // call. The last slot allows a failing encoding to start at EOF.
        let mut covered = vec![false; self.consumed + 1];
        for &(event, at) in &self.events {
            if at >= self.consumed
                && !(event == E::Encoding && self.error.is_some() && at == self.consumed)
            {
                return Err(invalid(span));
            }
            let token = &tokens[at];
            if std::mem::replace(&mut covered[at], true) {
                return Err(invalid(token.span));
            }
            stack.span = token.span;
            let value = match (event, &token.kind) {
                (E::Semi, K::Semi)
                | (E::Open | E::Body, K::LBrace)
                | (E::Close | E::EndBody, K::RBrace) => continue,
                (E::Epilogue, K::Ident(name)) if name == "epilogue" => continue,
                (E::Int, K::Int(n)) => Value::Tile(tile_integer(*n, token.span)?),
                (E::Float, K::Float(n)) => Value::Tile(TileExpr::ConstF32(*n as f32)),
                (E::Name, K::Ident(name)) => Value::Tile(tile_name(name.clone(), params, locals)),
                (E::Unary, K::Minus) => {
                    Value::Tile(TileExpr::unary(TileUnaryOp::Neg, stack.tile()?))
                }
                (E::Buffer, K::Ident(name)) => Value::Buffer(name.clone()),
                (E::Encoding, _) => {
                    let mut pos = at;
                    let encoding = TokenCursor::new(tokens, &mut pos)
                        .expect_encoding("quantization encoding")?;
                    if self.error.is_none() {
                        if pos > self.consumed || covered[at + 1..pos].contains(&true) {
                            return Err(invalid(token.span));
                        }
                        covered[at + 1..pos].fill(true);
                    }
                    Value::Encoding(encoding)
                }
                (E::IndexInt, K::Int(n)) => Value::Index(index_integer(*n, token.span)?),
                (E::IndexName, K::Ident(name)) => Value::Index(index_name(name.clone())),
                (E::IndexNeg, K::Minus) => Value::Index(negate_index(stack.index()?)),
                (E::Binary | E::IndexBinary | E::Compare | E::Logic, _) => {
                    stack.binary(event, token)?
                }
                (E::Call | E::IndexCall | E::NonNull, K::Ident(name)) => {
                    stack.call(event, at, name)?
                }
                _ => return Err(invalid(token.span)),
            };
            stack.operands.push((at, value));
        }
        if let Some(error) = self.error {
            return Err(error);
        }
        // Parentheses and commas have no semantic event. The optional
        // semicolon is legal only immediately before the two closing braces.
        for (i, token) in tokens[..self.consumed].iter().enumerate() {
            if covered[i]
                || matches!(token.kind, K::LParen | K::RParen | K::Comma)
                || (i + 3 == self.consumed && token.kind == K::Semi)
            {
                continue;
            }
            return Err(invalid(token.span));
        }
        self.finish(stack, span)
    }

    fn finish(&self, mut stack: Stack, span: Span) -> Result<Option<TileExpr>, ParseError> {
        match self.events.as_slice() {
            [(E::Semi, 0)] if self.consumed == 1 => Ok(None),
            [(E::Open, 0), (E::Close, 1)] if self.consumed == 2 => Ok(None),
            [
                (E::Open, 0),
                (E::Epilogue, 1),
                (E::Body, 2),
                expr @ ..,
                (E::EndBody, end),
                (E::Close, close),
            ] if *close + 1 == self.consumed
                && *end + 1 == *close
                && stack.operands.len() == 1
                && expr.iter().all(|&(event, i)| {
                    (3..*end).contains(&i)
                        && !matches!(
                            event,
                            E::Semi | E::Open | E::Epilogue | E::Body | E::EndBody | E::Close
                        )
                }) =>
            {
                Ok(Some(stack.tile()?))
            }
            _ => Err(invalid(span)),
        }
    }
}
