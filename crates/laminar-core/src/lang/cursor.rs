//! Shared token cursor, literal/dimension/encoding/role/memory-space parsers, and field helpers
//! used across `lang/parser`, `lang/block_parser`, and `lang/scalar_parser`.

use std::str::FromStr as _;

use crate::dsl::{ArgRole, BlockQuantSpec, MemSpace, QuantEncoding, QuantFormat};

use super::{
    ParseError, Span,
    lexer::{Token, TokenKind},
    types::DimExpr,
};

/// Borrowed cursor over a tokenized `.lam` stream.
pub(super) struct TokenCursor<'a> {
    pub(super) tokens: &'a [Token],
    pub(super) pos: &'a mut usize,
}

impl<'a> TokenCursor<'a> {
    pub(super) const fn new(tokens: &'a [Token], pos: &'a mut usize) -> Self {
        Self { tokens, pos }
    }

    pub(super) fn peek(&self) -> &Token {
        &self.tokens[(*self.pos).min(self.tokens.len() - 1)]
    }

    pub(super) fn peek_at(&self, offset: usize) -> &Token {
        &self.tokens[(*self.pos + offset).min(self.tokens.len() - 1)]
    }

    pub(super) fn peek_next(&self) -> &Token {
        self.peek_at(1)
    }

    pub(super) fn at(&self, kind: &TokenKind) -> bool {
        &self.peek().kind == kind
    }

    pub(super) fn at_ident(&self, kw: &str) -> bool {
        matches!(&self.peek().kind, TokenKind::Ident(s) if s == kw)
    }

    pub(super) fn at_range_dots(&self) -> bool {
        self.peek().kind == TokenKind::Dot && self.peek_at(1).kind == TokenKind::Dot
    }

    pub(super) fn at_colon_colon(&self) -> bool {
        self.peek().kind == TokenKind::Colon && self.peek_at(1).kind == TokenKind::Colon
    }

    pub(super) fn bump_colon_colon(&mut self) -> Result<Span, ParseError> {
        let sp = self.expect(&TokenKind::Colon)?;
        self.expect(&TokenKind::Colon)?;
        Ok(sp)
    }

    pub(super) fn at_adjacent_shift(&self, kind: &TokenKind) -> bool {
        let cur = self.peek();
        let next = self.peek_at(1);
        &cur.kind == kind
            && &next.kind == kind
            && next.span.line == cur.span.line
            && next.span.col == cur.span.col + 1
    }

    pub(super) fn bump(&mut self) -> Token {
        let tok = self.peek().clone();
        if *self.pos + 1 < self.tokens.len() {
            *self.pos += 1;
        }
        tok
    }

    pub(super) fn expect(&mut self, expected: &TokenKind) -> Result<Span, ParseError> {
        let tok = self.peek().clone();
        if &tok.kind == expected {
            self.bump();
            Ok(tok.span)
        } else {
            Err(ParseError::new(
                tok.span,
                format!(
                    "expected {}, found {}",
                    expected.describe(),
                    tok.kind.describe()
                ),
            ))
        }
    }

    pub(super) fn expect_ident(&mut self, what: &str) -> Result<(String, Span), ParseError> {
        let tok = self.peek().clone();
        match tok.kind {
            TokenKind::Ident(s) => {
                self.bump();
                Ok((s, tok.span))
            }
            other => Err(ParseError::new(
                tok.span,
                format!("expected {what}, found {}", other.describe()),
            )),
        }
    }

    pub(super) fn expect_keyword(&mut self, kw: &str) -> Result<Span, ParseError> {
        let tok = self.peek().clone();
        match &tok.kind {
            TokenKind::Ident(s) if s == kw => {
                self.bump();
                Ok(tok.span)
            }
            other => Err(ParseError::new(
                tok.span,
                format!("expected `{kw}`, found {}", other.describe()),
            )),
        }
    }

    pub(super) fn expect_string(&mut self, what: &str) -> Result<(String, Span), ParseError> {
        let tok = self.peek().clone();
        match tok.kind {
            TokenKind::String(s) => {
                self.bump();
                Ok((s, tok.span))
            }
            other => Err(ParseError::new(
                tok.span,
                format!("expected {what}, found {}", other.describe()),
            )),
        }
    }

    pub(super) fn expect_u64(&mut self, what: &str) -> Result<(u64, Span), ParseError> {
        let tok = self.peek().clone();
        if let TokenKind::Int(n) = tok.kind {
            self.bump();
            Ok((n, tok.span))
        } else {
            Err(ParseError::new(
                tok.span,
                format!("expected {what}, found {}", tok.kind.describe()),
            ))
        }
    }

    pub(super) fn expect_u32(&mut self, what: &str) -> Result<u32, ParseError> {
        let (n, span) = self.expect_u64(what)?;
        u32::try_from(n)
            .map_err(|_| ParseError::new(span, format!("{what} value `{n}` overflows u32")))
    }

    pub(super) fn expect_u8(&mut self, what: &str) -> Result<u8, ParseError> {
        let (n, span) = self.expect_u64(what)?;
        u8::try_from(n)
            .map_err(|_| ParseError::new(span, format!("{what} value `{n}` overflows u8")))
    }

    pub(super) fn expect_usize(&mut self, what: &str) -> Result<usize, ParseError> {
        let (n, span) = self.expect_u64(what)?;
        usize::try_from(n)
            .map_err(|_| ParseError::new(span, format!("{what} value `{n}` overflows usize")))
    }

    pub(super) fn expect_bool(&mut self, what: &str) -> Result<bool, ParseError> {
        let (ident, span) = self.expect_ident(what)?;
        match ident.as_str() {
            "true" => Ok(true),
            "false" => Ok(false),
            _ => Err(ParseError::new(
                span,
                format!("expected `true` or `false` for {what}, found `{ident}`"),
            )),
        }
    }

    pub(super) fn expect_f64_lit(&mut self, what: &str) -> Result<f64, ParseError> {
        let neg = if self.at(&TokenKind::Minus) {
            self.bump();
            true
        } else {
            false
        };
        let tok = self.peek().clone();
        let val = match tok.kind {
            TokenKind::Float(v) => {
                self.bump();
                v
            }
            TokenKind::Int(v) => {
                self.bump();
                v as f64
            }
            other => {
                return Err(ParseError::new(
                    tok.span,
                    format!("expected {what}, found {}", other.describe()),
                ));
            }
        };
        Ok(if neg { -val } else { val })
    }

    pub(super) fn expect_f32(&mut self, what: &str) -> Result<f32, ParseError> {
        Ok(self.expect_f64_lit(what)? as f32)
    }

    pub(super) fn at_comptime_if(&self) -> bool {
        self.at_ident("comptime_if")
            || (self.at_ident("comptime")
                && matches!(&self.peek_at(1).kind, TokenKind::Ident(s) if s == "if"))
    }

    pub(super) fn at_comptime_for(&self) -> bool {
        self.at_ident("comptime_for")
            || (self.at_ident("comptime")
                && matches!(&self.peek_at(1).kind, TokenKind::Ident(s) if s == "for"))
    }

    pub(super) fn bump_comptime_if(&mut self) -> Result<Span, ParseError> {
        if self.at_ident("comptime_if") {
            Ok(self.bump().span)
        } else {
            let sp = self.expect_keyword("comptime")?;
            self.expect_keyword("if")?;
            Ok(sp)
        }
    }

    pub(super) fn bump_comptime_for(&mut self) -> Result<Span, ParseError> {
        if self.at_ident("comptime_for") {
            Ok(self.bump().span)
        } else {
            let sp = self.expect_keyword("comptime")?;
            self.expect_keyword("for")?;
            Ok(sp)
        }
    }

    pub(super) fn expect_const_u64(&mut self, what: &str) -> Result<u64, ParseError> {
        self.parse_const_add(what)
    }

    fn parse_const_add(&mut self, what: &str) -> Result<u64, ParseError> {
        let mut lhs = self.parse_const_mul(what)?;
        loop {
            if self.at(&TokenKind::Plus) {
                self.bump();
                lhs = lhs.saturating_add(self.parse_const_mul(what)?);
            } else if self.at(&TokenKind::Minus) {
                let sp = self.bump().span;
                let rhs = self.parse_const_mul(what)?;
                lhs = lhs.checked_sub(rhs).ok_or_else(|| {
                    ParseError::new(sp, format!("{what} expression underflows below 0"))
                })?;
            } else {
                break;
            }
        }
        Ok(lhs)
    }

    fn parse_const_mul(&mut self, what: &str) -> Result<u64, ParseError> {
        let mut lhs = self.parse_const_atom(what)?;
        loop {
            if self.at(&TokenKind::Star) {
                self.bump();
                lhs = lhs.saturating_mul(self.parse_const_atom(what)?);
            } else if self.at(&TokenKind::Slash) {
                let sp = self.bump().span;
                let rhs = self.parse_const_atom(what)?;
                if rhs == 0 {
                    return Err(ParseError::new(sp, format!("division by zero in {what}")));
                }
                lhs /= rhs;
            } else if self.at(&TokenKind::Percent) {
                let sp = self.bump().span;
                let rhs = self.parse_const_atom(what)?;
                if rhs == 0 {
                    return Err(ParseError::new(sp, format!("modulo by zero in {what}")));
                }
                lhs %= rhs;
            } else {
                break;
            }
        }
        Ok(lhs)
    }

    fn parse_const_atom(&mut self, what: &str) -> Result<u64, ParseError> {
        let tok = self.peek().clone();
        match tok.kind {
            TokenKind::Int(v) => {
                self.bump();
                if let TokenKind::Ident(ref s) = self.peek().kind
                    && self.peek().span.line == tok.span.line
                    && matches!(s.as_str(), "u" | "u32" | "u64" | "usize")
                {
                    self.bump();
                }
                Ok(v)
            }
            TokenKind::LParen => {
                self.bump();
                let v = self.parse_const_add(what)?;
                self.expect(&TokenKind::RParen)?;
                Ok(v)
            }
            other => Err(ParseError::new(
                tok.span,
                format!("expected {what}, found {}", other.describe()),
            )),
        }
    }

    pub(super) fn expect_const_u8(&mut self, what: &str) -> Result<u8, ParseError> {
        let span = self.peek().span;
        let v = self.expect_const_u64(what)?;
        u8::try_from(v).map_err(|_| ParseError::new(span, format!("{what} `{v}` exceeds u8::MAX")))
    }

    pub(super) fn expect_const_u32(&mut self, what: &str) -> Result<u32, ParseError> {
        let span = self.peek().span;
        let v = self.expect_const_u64(what)?;
        u32::try_from(v)
            .map_err(|_| ParseError::new(span, format!("{what} `{v}` exceeds u32::MAX")))
    }

    pub(super) fn expect_const_usize(&mut self, what: &str) -> Result<usize, ParseError> {
        let span = self.peek().span;
        let v = self.expect_const_u64(what)?;
        usize::try_from(v)
            .map_err(|_| ParseError::new(span, format!("{what} `{v}` exceeds usize::MAX")))
    }

    pub(super) fn parse_dim_expr(&mut self) -> Result<DimExpr, ParseError> {
        let mut lhs = self.parse_dim_term()?;
        loop {
            if self.at(&TokenKind::Plus) {
                self.bump();
                lhs = DimExpr::Add(Box::new(lhs), Box::new(self.parse_dim_term()?));
            } else if self.at(&TokenKind::Minus) {
                self.bump();
                lhs = DimExpr::Sub(Box::new(lhs), Box::new(self.parse_dim_term()?));
            } else {
                break;
            }
        }
        Ok(lhs)
    }

    fn parse_dim_term(&mut self) -> Result<DimExpr, ParseError> {
        let mut lhs = self.parse_dim_atom()?;
        loop {
            if self.at(&TokenKind::Star) {
                self.bump();
                lhs = DimExpr::Mul(Box::new(lhs), Box::new(self.parse_dim_atom()?));
            } else if self.at(&TokenKind::Slash) {
                self.bump();
                lhs = DimExpr::Div(Box::new(lhs), Box::new(self.parse_dim_atom()?));
            } else {
                break;
            }
        }
        Ok(lhs)
    }

    fn parse_dim_atom(&mut self) -> Result<DimExpr, ParseError> {
        let tok = self.peek().clone();
        match tok.kind {
            TokenKind::Int(n) => {
                self.bump();
                Ok(DimExpr::Const(n))
            }
            TokenKind::Ident(s) => {
                self.bump();
                if s == "ceil_div" && self.at(&TokenKind::LParen) {
                    self.bump();
                    let a = self.parse_dim_expr()?;
                    self.expect(&TokenKind::Comma)?;
                    let b = self.parse_dim_expr()?;
                    if self.at(&TokenKind::Comma) {
                        self.bump();
                    }
                    self.expect(&TokenKind::RParen)?;
                    Ok(DimExpr::CeilDiv(Box::new(a), Box::new(b)))
                } else {
                    Ok(DimExpr::Sym(s))
                }
            }
            TokenKind::LParen => {
                self.bump();
                let inner = self.parse_dim_expr()?;
                self.expect(&TokenKind::RParen)?;
                Ok(inner)
            }
            _ => Err(ParseError::new(
                tok.span,
                format!(
                    "expected dimension expression, found {}",
                    tok.kind.describe()
                ),
            )),
        }
    }

    pub(super) fn expect_encoding(&mut self, what: &str) -> Result<QuantEncoding, ParseError> {
        let (ident, span) = self.expect_ident(what)?;
        if ident == "BlockQuant" && self.at(&TokenKind::Lt) {
            return self.parse_block_quant_encoding(span);
        }
        parse_encoding(&ident, span)
    }

    pub(super) fn parse_block_quant_encoding(
        &mut self,
        span: Span,
    ) -> Result<QuantEncoding, ParseError> {
        self.expect(&TokenKind::Lt)?;
        let (fmt_ident, fmt_span) = self.expect_ident("BlockQuant format")?;
        let format = QuantFormat::from_str(&fmt_ident)
            .map_err(|err| ParseError::new(fmt_span, err.to_string()))?;
        let spec = if self.at(&TokenKind::Comma) {
            self.bump();
            let group_size = self.expect_u32("BlockQuant group_size")?;
            if self.at(&TokenKind::Comma) {
                self.bump();
            }
            BlockQuantSpec::from_format_and_group(format, group_size)
                .map_err(|err| ParseError::new(span, err.to_string()))?
        } else {
            format.default_spec()
        };
        self.expect(&TokenKind::Gt)?;
        Ok(spec.to_quant_encoding())
    }

    pub(super) fn parse_string_list(&mut self, what: &str) -> Result<Vec<String>, ParseError> {
        self.expect(&TokenKind::LBracket)?;
        let mut items = Vec::new();
        while !self.at(&TokenKind::RBracket) {
            items.push(self.expect_string(what)?.0);
            if self.at(&TokenKind::Comma) {
                self.bump();
            } else {
                break;
            }
        }
        self.expect(&TokenKind::RBracket)?;
        Ok(items)
    }

    pub(super) fn parse_u32_triple(&mut self, what: &str) -> Result<[u32; 3], ParseError> {
        self.expect(&TokenKind::LBracket)?;
        let x = self.expect_const_u32(what)?;
        self.expect(&TokenKind::Comma)?;
        let y = self.expect_const_u32(what)?;
        self.expect(&TokenKind::Comma)?;
        let z = self.expect_const_u32(what)?;
        if self.at(&TokenKind::Comma) {
            self.bump();
        }
        self.expect(&TokenKind::RBracket)?;
        Ok([x, y, z])
    }

    pub(super) fn parse_mem_space(&mut self) -> Result<MemSpace, ParseError> {
        let (ident, span) = self.expect_ident("memory space")?;
        match ident.as_str() {
            "global" | "Global" => Ok(MemSpace::Global),
            "shared" | "Shared" => Ok(MemSpace::Shared),
            "register" | "Register" | "reg" | "local" => Ok(MemSpace::Register),
            "constant" | "Constant" => Ok(MemSpace::Constant),
            other => Err(ParseError::new(
                span,
                format!(
                    "unknown memory space `{other}`; expected `global`, `shared`, `register`, `local`, or `constant`"
                ),
            )),
        }
    }
}

pub(super) fn set_once<T>(
    slot: &mut Option<T>,
    val: T,
    name: &str,
    span: Span,
) -> Result<(), ParseError> {
    if slot.is_some() {
        return Err(ParseError::new(span, format!("duplicate field `{name}`")));
    }
    *slot = Some(val);
    Ok(())
}

pub(super) fn require_field<T>(
    slot: Option<T>,
    field: &str,
    container: &str,
    span: Span,
) -> Result<T, ParseError> {
    slot.ok_or_else(|| {
        ParseError::new(
            span,
            format!("missing required field `{field}` in `{container}`"),
        )
    })
}

/// Maps a simple element encoding name to its ABI value.
pub fn parse_encoding(ident: &str, span: Span) -> Result<QuantEncoding, ParseError> {
    match ident {
        "f64" => Ok(QuantEncoding::F64),
        "f32" => Ok(QuantEncoding::F32),
        "bf16" => Ok(QuantEncoding::Bf16),
        "f16" => Ok(QuantEncoding::F16),
        "fp8_e4m3" => Ok(QuantEncoding::Fp8E4m3),
        "int8" | "i8" => Ok(QuantEncoding::Int8),
        "mxfp8" => Ok(QuantEncoding::Mxfp8),
        "nvfp4" => Ok(QuantEncoding::Nvfp4),
        "int4_g32" => Ok(QuantEncoding::Int4G32),
        "int4_g64" => Ok(QuantEncoding::Int4G64),
        "u8" => Ok(QuantEncoding::U8),
        "u16" => Ok(QuantEncoding::U16),
        "i32" => Ok(QuantEncoding::I32),
        "u32" => Ok(QuantEncoding::U32),
        "i64" => Ok(QuantEncoding::I64),
        "u64" => Ok(QuantEncoding::U64),
        other => Err(ParseError::new(
            span,
            format!(
                "unknown encoding `{other}`; expected `f64`, `f32`, `bf16`, `f16`, `fp8_e4m3`, `int8`, `mxfp8`, `nvfp4`, `int4_g32`, `int4_g64`, `u8`, `u16`, `i32`, `u32`, `i64`, or `u64`"
            ),
        )),
    }
}

pub(super) fn is_arg_role_keyword(ident: &str) -> bool {
    matches!(
        ident,
        "weight" | "act" | "out" | "scratch" | "state" | "meta"
    )
}

pub(super) const fn arg_role_keyword(role: ArgRole) -> &'static str {
    match role {
        ArgRole::ReadOnlyWeight => "weight",
        ArgRole::ActivationIn => "act",
        ArgRole::Output => "out",
        ArgRole::Scratch => "scratch",
        ArgRole::State => "state",
        ArgRole::Metadata => "meta",
    }
}

/// Maps a buffer role name to its ABI value.
pub fn parse_arg_role(ident: &str, span: Span) -> Result<ArgRole, ParseError> {
    match ident {
        "weight" => Ok(ArgRole::ReadOnlyWeight),
        "act" => Ok(ArgRole::ActivationIn),
        "out" => Ok(ArgRole::Output),
        "scratch" => Ok(ArgRole::Scratch),
        "state" => Ok(ArgRole::State),
        "meta" => Ok(ArgRole::Metadata),
        other => Err(ParseError::new(
            span,
            format!(
                "unknown parameter role `{other}`; expected `weight`, `act`, `out`, `scratch`, `state`, `meta`, or `param`"
            ),
        )),
    }
}
