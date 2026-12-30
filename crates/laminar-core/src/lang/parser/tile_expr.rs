//! Tile index & epilogue expression parsers shared by `contract`, `tiled_gemm`, and `scan`.

mod events;

pub use events::{TileEvent, TileParser, TileSyntax};

use std::collections::BTreeSet;

use crate::dsl::{
    IndexCmpOp, IndexCond, IndexExpr, QuantEncoding, TileBinaryOp, TileExpr, TileReduceKind,
    TileUnaryOp,
};

use super::{
    super::{ParseError, lexer::TokenKind},
    Parser, Span, Token, TokenCursor,
};

impl Parser<'_> {
    /// Parses either `{ epilogue { <TileExpr> [;] } }` or `;` after a descriptor's `(...)`.
    pub(super) fn parse_optional_epilogue_block(
        &mut self,
        container: &str,
        local_syms: &[&str],
        scalar_params: &BTreeSet<String>,
    ) -> Result<Option<TileExpr>, ParseError> {
        if let Some(parse) = self.v2_registry.tiles {
            let tokens = &self.tokens[self.pos..];
            let syntax = parse(tokens, container)?;
            let consumed = syntax.consumed;
            let expr = syntax.resolve(tokens, local_syms, scalar_params)?;
            self.pos += consumed;
            return Ok(expr);
        }
        let mut epilogue_expr: Option<TileExpr> = None;
        if self.at(&TokenKind::LBrace) {
            self.cur().bump();
            while !self.at(&TokenKind::RBrace) {
                let (kw, kw_span) = self
                    .cur()
                    .expect_ident(&format!("`epilogue` inside `{container} {{ ... }}`"))?;
                if kw != "epilogue" {
                    return Err(ParseError::new(
                        kw_span,
                        format!(
                            "unexpected member `{kw}` in `{container}` block; expected `epilogue`"
                        ),
                    ));
                }
                if epilogue_expr.is_some() {
                    return Err(ParseError::new(
                        kw_span,
                        format!("duplicate `epilogue` block inside `{container}`"),
                    ));
                }
                self.cur().expect(&TokenKind::LBrace)?;
                let expr = self.parse_tile_expr(scalar_params, local_syms)?;
                if self.at(&TokenKind::Semi) {
                    self.cur().bump();
                }
                self.cur().expect(&TokenKind::RBrace)?;
                epilogue_expr = Some(expr);
            }
            self.cur().expect(&TokenKind::RBrace)?;
        } else {
            self.cur().expect(&TokenKind::Semi)?;
        }
        Ok(epilogue_expr)
    }

    fn parse_tile_index_expr(&mut self) -> Result<IndexExpr, ParseError> {
        let mut lhs = self.parse_tile_index_term()?;
        loop {
            if self.at(&TokenKind::Plus) {
                self.cur().bump();
                lhs = IndexExpr::add_expr(lhs, self.parse_tile_index_term()?);
            } else if self.at(&TokenKind::Minus) {
                self.cur().bump();
                lhs = IndexExpr::sub_expr(lhs, self.parse_tile_index_term()?);
            } else {
                break;
            }
        }
        Ok(lhs)
    }

    fn parse_tile_index_term(&mut self) -> Result<IndexExpr, ParseError> {
        let mut lhs = self.parse_tile_index_factor()?;
        loop {
            if self.at(&TokenKind::Star) {
                self.cur().bump();
                lhs = IndexExpr::mul_expr(lhs, self.parse_tile_index_factor()?);
            } else if self.at(&TokenKind::Slash) {
                self.cur().bump();
                lhs = IndexExpr::div_expr(lhs, self.parse_tile_index_factor()?);
            } else if self.at(&TokenKind::Percent) {
                self.cur().bump();
                lhs = IndexExpr::modulo(lhs, self.parse_tile_index_factor()?);
            } else {
                break;
            }
        }
        Ok(lhs)
    }

    fn parse_tile_index_factor(&mut self) -> Result<IndexExpr, ParseError> {
        let tok = self.peek().clone();
        match tok.kind {
            TokenKind::Minus => {
                self.cur().bump();
                let inner = self.parse_tile_index_factor()?;
                Ok(negate_index(inner))
            }
            TokenKind::Int(n) => {
                self.cur().bump();
                index_integer(n, tok.span)
            }
            TokenKind::Ident(s) => {
                self.cur().bump();
                if self.at(&TokenKind::LParen) {
                    match s.as_str() {
                        "load_idx" => {
                            self.cur().bump();
                            let (buf, _) =
                                self.cur().expect_ident("index buffer parameter name")?;
                            self.cur().expect(&TokenKind::Comma)?;
                            let index = self.parse_tile_index_expr()?;
                            self.cur().expect(&TokenKind::RParen)?;
                            return Ok(IndexExpr::load_int(buf, index));
                        }
                        "load_ptr_idx" => {
                            self.cur().bump();
                            let encoding = self.expect_encoding()?;
                            self.cur().expect(&TokenKind::Comma)?;
                            let ptr = self.parse_tile_index_expr()?;
                            self.cur().expect(&TokenKind::Comma)?;
                            let index = self.parse_tile_index_expr()?;
                            self.cur().expect(&TokenKind::RParen)?;
                            return Ok(IndexExpr::load_ptr_int(encoding, ptr, index));
                        }
                        "select_idx" => {
                            self.cur().bump();
                            let cond = self.parse_tile_index_cond()?;
                            self.cur().expect(&TokenKind::Comma)?;
                            let then_val = self.parse_tile_index_expr()?;
                            self.cur().expect(&TokenKind::Comma)?;
                            let else_val = self.parse_tile_index_expr()?;
                            self.cur().expect(&TokenKind::RParen)?;
                            return Ok(IndexExpr::select(cond, then_val, else_val));
                        }
                        _ => {}
                    }
                }
                Ok(index_name(s))
            }
            TokenKind::LParen => {
                self.cur().bump();
                let inner = self.parse_tile_index_expr()?;
                self.cur().expect(&TokenKind::RParen)?;
                Ok(inner)
            }
            _ => Err(ParseError::new(
                tok.span,
                format!("expected index expression, found {}", tok.kind.describe()),
            )),
        }
    }

    fn parse_tile_index_cond(&mut self) -> Result<IndexCond, ParseError> {
        let mut lhs = self.parse_tile_index_cond_and()?;
        while self.at(&TokenKind::OrOr) {
            self.cur().bump();
            lhs = IndexCond::or_expr(lhs, self.parse_tile_index_cond_and()?);
        }
        Ok(lhs)
    }

    fn parse_tile_index_cond_and(&mut self) -> Result<IndexCond, ParseError> {
        let mut lhs = self.parse_tile_index_cond_atom()?;
        while self.at(&TokenKind::AndAnd) {
            self.cur().bump();
            lhs = IndexCond::and_expr(lhs, self.parse_tile_index_cond_atom()?);
        }
        Ok(lhs)
    }

    fn parse_tile_index_cond_atom(&mut self) -> Result<IndexCond, ParseError> {
        if self.cur().at_ident("non_null") {
            self.cur().bump();
            self.cur().expect(&TokenKind::LParen)?;
            let (buf, _) = self.cur().expect_ident("buffer parameter name")?;
            self.cur().expect(&TokenKind::RParen)?;
            return Ok(IndexCond::NonNull(buf));
        }
        let lhs = self.parse_tile_index_expr()?;
        let tok = self.peek().clone();
        let op = comparison(&tok)?;
        self.cur().bump();
        let rhs = self.parse_tile_index_expr()?;
        Ok(IndexCond::cmp(op, lhs, rhs))
    }

    fn parse_tile_expr(
        &mut self,
        scalar_params: &BTreeSet<String>,
        local_vars: &[&str],
    ) -> Result<TileExpr, ParseError> {
        self.parse_tile_bin_expr(1, scalar_params, local_vars)
    }

    fn parse_tile_bin_expr(
        &mut self,
        min_prec: u8,
        scalar_params: &BTreeSet<String>,
        local_vars: &[&str],
    ) -> Result<TileExpr, ParseError> {
        let mut lhs = self.parse_tile_expr_unary(scalar_params, local_vars)?;
        loop {
            let (op, prec) = match self.peek().kind {
                TokenKind::Plus => (TileBinaryOp::Add, 1),
                TokenKind::Minus => (TileBinaryOp::Sub, 1),
                TokenKind::Star => (TileBinaryOp::Mul, 2),
                TokenKind::Slash => (TileBinaryOp::Div, 2),
                _ => break,
            };
            if prec < min_prec {
                break;
            }
            self.cur().bump();
            let rhs = self.parse_tile_bin_expr(prec + 1, scalar_params, local_vars)?;
            lhs = TileExpr::binary(op, lhs, rhs);
        }
        Ok(lhs)
    }

    fn parse_tile_expr_unary(
        &mut self,
        scalar_params: &BTreeSet<String>,
        local_vars: &[&str],
    ) -> Result<TileExpr, ParseError> {
        if self.at(&TokenKind::Minus) {
            self.cur().bump();
            return Ok(TileExpr::unary(
                TileUnaryOp::Neg,
                self.parse_tile_expr_unary(scalar_params, local_vars)?,
            ));
        }
        self.parse_tile_expr_primary(scalar_params, local_vars)
    }

    fn parse_tile_expr_primary(
        &mut self,
        scalar_params: &BTreeSet<String>,
        local_vars: &[&str],
    ) -> Result<TileExpr, ParseError> {
        let tok = self.peek().clone();
        match tok.kind {
            TokenKind::Float(f) => {
                self.cur().bump();
                Ok(TileExpr::ConstF32(f as f32))
            }
            TokenKind::Int(n) => {
                self.cur().bump();
                tile_integer(n, tok.span)
            }
            TokenKind::LParen => {
                self.cur().bump();
                let inner = self.parse_tile_expr(scalar_params, local_vars)?;
                self.cur().expect(&TokenKind::RParen)?;
                Ok(inner)
            }
            TokenKind::Ident(name) => {
                self.cur().bump();
                if !self.at(&TokenKind::LParen) {
                    return Ok(tile_name(name, scalar_params, local_vars));
                }
                self.cur().bump();
                let expr = intrinsic(
                    &name,
                    tok.span,
                    &mut SourceArgs {
                        parser: self,
                        scalar_params,
                        local_vars,
                        first: true,
                    },
                )?;
                self.cur().expect(&TokenKind::RParen)?;
                Ok(expr)
            }
            _ => Err(ParseError::new(
                tok.span,
                format!("expected tile expression, found {}", tok.kind.describe()),
            )),
        }
    }
}

fn comparison(tok: &Token) -> Result<IndexCmpOp, ParseError> {
    Ok(match tok.kind {
        TokenKind::EqEq => IndexCmpOp::Eq,
        TokenKind::BangEq => IndexCmpOp::Ne,
        TokenKind::Lt => IndexCmpOp::Lt,
        TokenKind::Le => IndexCmpOp::Le,
        TokenKind::Gt => IndexCmpOp::Gt,
        TokenKind::Ge => IndexCmpOp::Ge,
        _ => {
            return Err(ParseError::new(
                tok.span,
                format!(
                    "expected comparison operator (`==`, `!=`, `<`, `<=`, `>`, `>=`), found {}",
                    tok.kind.describe()
                ),
            ));
        }
    })
}

fn tile_integer(n: u64, span: Span) -> Result<TileExpr, ParseError> {
    i32::try_from(n)
        .map(TileExpr::ConstI32)
        .map_err(|_| ParseError::new(span, format!("integer `{n}` overflows i32")))
}

fn index_integer(n: u64, span: Span) -> Result<IndexExpr, ParseError> {
    i64::try_from(n)
        .map(IndexExpr::Const)
        .map_err(|_| ParseError::new(span, format!("index integer `{n}` overflows i64")))
}

fn negate_index(inner: IndexExpr) -> IndexExpr {
    match inner {
        IndexExpr::Const(v) => IndexExpr::Const(-v),
        other => IndexExpr::sub_expr(IndexExpr::Const(0), other),
    }
}

fn index_name(name: String) -> IndexExpr {
    match name.as_str() {
        "row" => IndexExpr::Row,
        "group" => IndexExpr::Group,
        "elem" => IndexExpr::Elem,
        "grid_rows" => IndexExpr::GridRows,
        "grid_groups" => IndexExpr::GridGroups,
        _ => IndexExpr::Param(name),
    }
}

fn tile_name(name: String, params: &BTreeSet<String>, locals: &[&str]) -> TileExpr {
    if !locals.contains(&name.as_str())
        && (params.contains(&name) || name == "row" || name == "group")
    {
        TileExpr::Param(name)
    } else {
        TileExpr::Var(name)
    }
}

// Share intrinsic arities and constructors between the token parser and the
// postfix reader. Each supplies arguments in source order.
trait Arguments {
    fn tile(&mut self) -> Result<TileExpr, ParseError>;
    fn index(&mut self) -> Result<IndexExpr, ParseError>;
    fn buffer(&mut self) -> Result<String, ParseError>;
    fn encoding(&mut self) -> Result<QuantEncoding, ParseError>;
}

struct SourceArgs<'a, 'p> {
    parser: &'a mut Parser<'p>,
    scalar_params: &'a BTreeSet<String>,
    local_vars: &'a [&'a str],
    first: bool,
}

impl SourceArgs<'_, '_> {
    fn separator(&mut self) -> Result<(), ParseError> {
        if !self.first {
            self.parser.cur().expect(&TokenKind::Comma)?;
        }
        self.first = false;
        Ok(())
    }
}

impl Arguments for SourceArgs<'_, '_> {
    fn tile(&mut self) -> Result<TileExpr, ParseError> {
        self.separator()?;
        self.parser
            .parse_tile_expr(self.scalar_params, self.local_vars)
    }

    fn index(&mut self) -> Result<IndexExpr, ParseError> {
        self.separator()?;
        self.parser.parse_tile_index_expr()
    }

    fn buffer(&mut self) -> Result<String, ParseError> {
        self.separator()?;
        Ok(self.parser.cur().expect_ident("buffer parameter name")?.0)
    }

    fn encoding(&mut self) -> Result<QuantEncoding, ParseError> {
        self.separator()?;
        self.parser.expect_encoding()
    }
}

fn intrinsic(name: &str, span: Span, args: &mut impl Arguments) -> Result<TileExpr, ParseError> {
    use TileExpr as T;
    use TileUnaryOp as U;
    let unary = match name {
        "abs" => Some(U::Abs),
        "sqrt" => Some(U::Sqrt),
        "rsqrt" => Some(U::Rsqrt),
        "exp" => Some(U::Exp),
        "sigmoid" => Some(U::Sigmoid),
        "silu" => Some(U::Silu),
        "tanh" => Some(U::Tanh),
        "gelu_tanh" => Some(U::GeluTanh),
        "gelu_erf" => Some(U::GeluErf),
        "log" => Some(U::Log),
        "relu2" => Some(U::Relu2),
        "sign" => Some(U::Sign),
        "round_to" => Some(U::RoundTo(args.encoding()?)),
        _ => None,
    };
    if let Some(op) = unary {
        return Ok(T::unary(op, args.tile()?));
    }
    Ok(match name {
        "load_tile" => T::load_tile(args.buffer()?, args.index()?),
        "load_ptr_tile" => T::load_ptr_tile(args.encoding()?, args.index()?, args.index()?),
        "load_scalar" => T::load_scalar(args.buffer()?, args.index()?),
        "float_idx" => T::IndexAsF32(args.index()?),
        "load_scalar_or" => T::load_scalar_opt(args.buffer()?, args.index()?, args.tile()?),
        "relu" => T::relu(args.tile()?),
        "softmax_norm" => T::softmax_norm(args.tile()?),
        "reduce_sum" => T::reduce(TileReduceKind::Sum, args.tile()?),
        "reduce_max" => T::reduce(TileReduceKind::Max, args.tile()?),
        "reduce_min" => T::reduce(TileReduceKind::Min, args.tile()?),
        "mean" => T::mean(args.tile()?),
        "fwht256" => T::fwht256(args.tile()?),
        "rms_norm_weightless" => T::rms_norm_weightless(args.tile()?, args.tile()?),
        "silu_mul" => T::silu_mul(args.tile()?, args.tile()?),
        "unit_norm" => T::unit_norm(args.tile()?, args.tile()?),
        "softcap" => T::softcap(args.tile()?, args.tile()?),
        "requant_u8" => T::requant_u8(args.tile()?, args.tile()?),
        "max" => T::binary(TileBinaryOp::Max, args.tile()?, args.tile()?),
        "min" => T::binary(TileBinaryOp::Min, args.tile()?, args.tile()?),
        "select" => T::select(args.tile()?, args.tile()?, args.tile()?),
        "rms_norm" => T::rms_norm(args.tile()?, args.tile()?, args.tile()?),
        "rms_norm_1p" => T::rms_norm_1p(args.tile()?, args.tile()?, args.tile()?),
        "rms_norm_centered" => T::rms_norm_centered(args.tile()?, args.tile()?, args.tile()?),
        "gated_add" => T::gated_add(args.tile()?, args.tile()?, args.tile()?),
        "fma" => T::fma(args.tile()?, args.tile()?, args.tile()?),
        "rms_norm_mode" => T::rms_norm_mode(args.tile()?, args.tile()?, args.tile()?, args.tile()?),
        "upsample_add" => T::upsample_add(args.tile()?, args.tile()?, args.tile()?, args.tile()?),
        _ => {
            return Err(ParseError::new(
                span,
                format!("unknown epilogue intrinsic `{name}(...)`"),
            ));
        }
    })
}
