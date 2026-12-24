//! Tile index & epilogue expression parsers shared by `contract`, `tiled_gemm`, and `scan`.

use std::collections::BTreeSet;

use crate::dsl::{
    IndexCmpOp, IndexCond, IndexExpr, TileBinaryOp, TileExpr, TileReduceKind, TileUnaryOp,
};

use super::{
    super::{ParseError, lexer::TokenKind},
    Parser,
};

impl Parser {
    /// Parses either `{ epilogue { <TileExpr> [;] } }` or `;` after a descriptor's `(...)`.
    pub(super) fn parse_optional_epilogue_block(
        &mut self,
        container: &str,
        local_syms: &[&str],
        scalar_params: &BTreeSet<String>,
    ) -> Result<Option<TileExpr>, ParseError> {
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
                let local_vars: BTreeSet<String> =
                    local_syms.iter().map(|&s| s.to_owned()).collect();
                let empty_loops = BTreeSet::new();
                let expr = self.parse_tile_expr(scalar_params, &local_vars, &empty_loops)?;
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

    fn parse_tile_index_expr(
        &mut self,
        loop_vars: &BTreeSet<String>,
    ) -> Result<IndexExpr, ParseError> {
        let mut lhs = self.parse_tile_index_term(loop_vars)?;
        loop {
            if self.at(&TokenKind::Plus) {
                self.cur().bump();
                lhs = IndexExpr::add_expr(lhs, self.parse_tile_index_term(loop_vars)?);
            } else if self.at(&TokenKind::Minus) {
                self.cur().bump();
                lhs = IndexExpr::sub_expr(lhs, self.parse_tile_index_term(loop_vars)?);
            } else {
                break;
            }
        }
        Ok(lhs)
    }

    fn parse_tile_index_term(
        &mut self,
        loop_vars: &BTreeSet<String>,
    ) -> Result<IndexExpr, ParseError> {
        let mut lhs = self.parse_tile_index_factor(loop_vars)?;
        loop {
            if self.at(&TokenKind::Star) {
                self.cur().bump();
                lhs = IndexExpr::mul_expr(lhs, self.parse_tile_index_factor(loop_vars)?);
            } else if self.at(&TokenKind::Slash) {
                self.cur().bump();
                lhs = IndexExpr::div_expr(lhs, self.parse_tile_index_factor(loop_vars)?);
            } else if self.at(&TokenKind::Percent) {
                self.cur().bump();
                lhs = IndexExpr::modulo(lhs, self.parse_tile_index_factor(loop_vars)?);
            } else {
                break;
            }
        }
        Ok(lhs)
    }

    fn parse_tile_index_factor(
        &mut self,
        loop_vars: &BTreeSet<String>,
    ) -> Result<IndexExpr, ParseError> {
        let tok = self.peek().clone();
        match tok.kind {
            TokenKind::Minus => {
                self.cur().bump();
                let inner = self.parse_tile_index_factor(loop_vars)?;
                Ok(match inner {
                    IndexExpr::Const(v) => IndexExpr::Const(-v),
                    other => IndexExpr::sub_expr(IndexExpr::Const(0), other),
                })
            }
            TokenKind::Int(n) => {
                self.cur().bump();
                let v = i64::try_from(n).map_err(|_| {
                    ParseError::new(tok.span, format!("index integer `{n}` overflows i64"))
                })?;
                Ok(IndexExpr::Const(v))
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
                            let index = self.parse_tile_index_expr(loop_vars)?;
                            self.cur().expect(&TokenKind::RParen)?;
                            return Ok(IndexExpr::load_int(buf, index));
                        }
                        "load_ptr_idx" => {
                            self.cur().bump();
                            let encoding = self.expect_encoding()?;
                            self.cur().expect(&TokenKind::Comma)?;
                            let ptr = self.parse_tile_index_expr(loop_vars)?;
                            self.cur().expect(&TokenKind::Comma)?;
                            let index = self.parse_tile_index_expr(loop_vars)?;
                            self.cur().expect(&TokenKind::RParen)?;
                            return Ok(IndexExpr::load_ptr_int(encoding, ptr, index));
                        }
                        "select_idx" => {
                            self.cur().bump();
                            let cond = self.parse_tile_index_cond(loop_vars)?;
                            self.cur().expect(&TokenKind::Comma)?;
                            let then_val = self.parse_tile_index_expr(loop_vars)?;
                            self.cur().expect(&TokenKind::Comma)?;
                            let else_val = self.parse_tile_index_expr(loop_vars)?;
                            self.cur().expect(&TokenKind::RParen)?;
                            return Ok(IndexExpr::select(cond, then_val, else_val));
                        }
                        _ => {}
                    }
                }
                Ok(match s.as_str() {
                    "row" => IndexExpr::Row,
                    "group" => IndexExpr::Group,
                    "elem" => IndexExpr::Elem,
                    "grid_rows" => IndexExpr::GridRows,
                    "grid_groups" => IndexExpr::GridGroups,
                    _ if loop_vars.contains(&s) => IndexExpr::LoopVar(s),
                    _ => IndexExpr::Param(s),
                })
            }
            TokenKind::LParen => {
                self.cur().bump();
                let inner = self.parse_tile_index_expr(loop_vars)?;
                self.cur().expect(&TokenKind::RParen)?;
                Ok(inner)
            }
            _ => Err(ParseError::new(
                tok.span,
                format!("expected index expression, found {}", tok.kind.describe()),
            )),
        }
    }

    fn parse_tile_index_cond(
        &mut self,
        loop_vars: &BTreeSet<String>,
    ) -> Result<IndexCond, ParseError> {
        let mut lhs = self.parse_tile_index_cond_and(loop_vars)?;
        while self.at(&TokenKind::OrOr) {
            self.cur().bump();
            lhs = IndexCond::or_expr(lhs, self.parse_tile_index_cond_and(loop_vars)?);
        }
        Ok(lhs)
    }

    fn parse_tile_index_cond_and(
        &mut self,
        loop_vars: &BTreeSet<String>,
    ) -> Result<IndexCond, ParseError> {
        let mut lhs = self.parse_tile_index_cond_atom(loop_vars)?;
        while self.at(&TokenKind::AndAnd) {
            self.cur().bump();
            lhs = IndexCond::and_expr(lhs, self.parse_tile_index_cond_atom(loop_vars)?);
        }
        Ok(lhs)
    }

    fn parse_tile_index_cond_atom(
        &mut self,
        loop_vars: &BTreeSet<String>,
    ) -> Result<IndexCond, ParseError> {
        if self.cur().at_ident("non_null") {
            self.cur().bump();
            self.cur().expect(&TokenKind::LParen)?;
            let (buf, _) = self.cur().expect_ident("buffer parameter name")?;
            self.cur().expect(&TokenKind::RParen)?;
            return Ok(IndexCond::NonNull(buf));
        }
        let lhs = self.parse_tile_index_expr(loop_vars)?;
        let tok = self.peek().clone();
        let op = match tok.kind {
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
        };
        self.cur().bump();
        let rhs = self.parse_tile_index_expr(loop_vars)?;
        Ok(IndexCond::cmp(op, lhs, rhs))
    }

    fn parse_tile_expr(
        &mut self,
        scalar_params: &BTreeSet<String>,
        local_vars: &BTreeSet<String>,
        loop_vars: &BTreeSet<String>,
    ) -> Result<TileExpr, ParseError> {
        self.parse_tile_bin_expr(1, scalar_params, local_vars, loop_vars)
    }

    fn parse_tile_bin_expr(
        &mut self,
        min_prec: u8,
        scalar_params: &BTreeSet<String>,
        local_vars: &BTreeSet<String>,
        loop_vars: &BTreeSet<String>,
    ) -> Result<TileExpr, ParseError> {
        let mut lhs = self.parse_tile_expr_unary(scalar_params, local_vars, loop_vars)?;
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
            let rhs = self.parse_tile_bin_expr(prec + 1, scalar_params, local_vars, loop_vars)?;
            lhs = TileExpr::binary(op, lhs, rhs);
        }
        Ok(lhs)
    }

    fn parse_tile_expr_unary(
        &mut self,
        scalar_params: &BTreeSet<String>,
        local_vars: &BTreeSet<String>,
        loop_vars: &BTreeSet<String>,
    ) -> Result<TileExpr, ParseError> {
        if self.at(&TokenKind::Minus) {
            self.cur().bump();
            return Ok(TileExpr::unary(
                TileUnaryOp::Neg,
                self.parse_tile_expr_unary(scalar_params, local_vars, loop_vars)?,
            ));
        }
        self.parse_tile_expr_primary(scalar_params, local_vars, loop_vars)
    }

    fn parse_tile_expr_args(
        &mut self,
        count: usize,
        scalar_params: &BTreeSet<String>,
        local_vars: &BTreeSet<String>,
        loop_vars: &BTreeSet<String>,
    ) -> Result<Vec<TileExpr>, ParseError> {
        let mut args = Vec::with_capacity(count);
        for i in 0..count {
            if i > 0 {
                self.cur().expect(&TokenKind::Comma)?;
            }
            args.push(self.parse_tile_expr(scalar_params, local_vars, loop_vars)?);
        }
        Ok(args)
    }

    #[expect(
        clippy::too_many_lines,
        reason = "Parses all TileExpr primary literals, loads, reductions, and builtin macros."
    )]
    fn parse_tile_expr_primary(
        &mut self,
        scalar_params: &BTreeSet<String>,
        local_vars: &BTreeSet<String>,
        loop_vars: &BTreeSet<String>,
    ) -> Result<TileExpr, ParseError> {
        let tok = self.peek().clone();
        match tok.kind {
            TokenKind::Float(f) => {
                self.cur().bump();
                Ok(TileExpr::ConstF32(f as f32))
            }
            TokenKind::Int(n) => {
                self.cur().bump();
                let v = i32::try_from(n).map_err(|_| {
                    ParseError::new(tok.span, format!("integer `{n}` overflows i32"))
                })?;
                Ok(TileExpr::ConstI32(v))
            }
            TokenKind::LParen => {
                self.cur().bump();
                let inner = self.parse_tile_expr(scalar_params, local_vars, loop_vars)?;
                self.cur().expect(&TokenKind::RParen)?;
                Ok(inner)
            }
            TokenKind::Ident(name) => {
                self.cur().bump();
                if !self.at(&TokenKind::LParen) {
                    return Ok(if local_vars.contains(&name) {
                        TileExpr::Var(name)
                    } else if scalar_params.contains(&name) || name == "row" || name == "group" {
                        TileExpr::Param(name)
                    } else {
                        TileExpr::Var(name)
                    });
                }
                self.cur().bump();
                let expr = if let Some(uop) = match name.as_str() {
                    "abs" => Some(TileUnaryOp::Abs),
                    "sqrt" => Some(TileUnaryOp::Sqrt),
                    "rsqrt" => Some(TileUnaryOp::Rsqrt),
                    "exp" => Some(TileUnaryOp::Exp),
                    "sigmoid" => Some(TileUnaryOp::Sigmoid),
                    "silu" => Some(TileUnaryOp::Silu),
                    "tanh" => Some(TileUnaryOp::Tanh),
                    "gelu_tanh" => Some(TileUnaryOp::GeluTanh),
                    "gelu_erf" => Some(TileUnaryOp::GeluErf),
                    "log" => Some(TileUnaryOp::Log),
                    "relu2" => Some(TileUnaryOp::Relu2),
                    "sign" => Some(TileUnaryOp::Sign),
                    _ => None,
                } {
                    TileExpr::unary(
                        uop,
                        self.parse_tile_expr(scalar_params, local_vars, loop_vars)?,
                    )
                } else {
                    match name.as_str() {
                        "load_tile" => {
                            let (buf, _) = self.cur().expect_ident("buffer parameter name")?;
                            self.cur().expect(&TokenKind::Comma)?;
                            TileExpr::load_tile(buf, self.parse_tile_index_expr(loop_vars)?)
                        }
                        "load_ptr_tile" => {
                            let enc = self.expect_encoding()?;
                            self.cur().expect(&TokenKind::Comma)?;
                            let ptr = self.parse_tile_index_expr(loop_vars)?;
                            self.cur().expect(&TokenKind::Comma)?;
                            TileExpr::load_ptr_tile(
                                enc,
                                ptr,
                                self.parse_tile_index_expr(loop_vars)?,
                            )
                        }
                        "load_scalar" => {
                            let (buf, _) = self.cur().expect_ident("buffer parameter name")?;
                            self.cur().expect(&TokenKind::Comma)?;
                            TileExpr::load_scalar(buf, self.parse_tile_index_expr(loop_vars)?)
                        }
                        "float_idx" => TileExpr::IndexAsF32(self.parse_tile_index_expr(loop_vars)?),
                        "load_scalar_or" => {
                            let (buf, _) = self.cur().expect_ident("buffer parameter name")?;
                            self.cur().expect(&TokenKind::Comma)?;
                            let index = self.parse_tile_index_expr(loop_vars)?;
                            self.cur().expect(&TokenKind::Comma)?;
                            let default =
                                self.parse_tile_expr(scalar_params, local_vars, loop_vars)?;
                            TileExpr::load_scalar_opt(buf, index, default)
                        }
                        "round_to" => {
                            let enc = self.expect_encoding()?;
                            self.cur().expect(&TokenKind::Comma)?;
                            TileExpr::unary(
                                TileUnaryOp::RoundTo(enc),
                                self.parse_tile_expr(scalar_params, local_vars, loop_vars)?,
                            )
                        }
                        "relu" | "softmax_norm" | "reduce_sum" | "reduce_max" | "reduce_min"
                        | "mean" | "fwht256" => {
                            let x = self.parse_tile_expr(scalar_params, local_vars, loop_vars)?;
                            match name.as_str() {
                                "relu" => TileExpr::relu(x),
                                "softmax_norm" => TileExpr::softmax_norm(x),
                                "reduce_sum" => TileExpr::reduce(TileReduceKind::Sum, x),
                                "reduce_max" => TileExpr::reduce(TileReduceKind::Max, x),
                                "reduce_min" => TileExpr::reduce(TileReduceKind::Min, x),
                                "mean" => TileExpr::mean(x),
                                _ => TileExpr::fwht256(x),
                            }
                        }
                        "rms_norm_weightless"
                        | "silu_mul"
                        | "unit_norm"
                        | "softcap"
                        | "requant_u8"
                        | "max"
                        | "min" => {
                            let mut a =
                                self.parse_tile_expr_args(2, scalar_params, local_vars, loop_vars)?;
                            let (y, x) = (a.pop().unwrap(), a.pop().unwrap());
                            match name.as_str() {
                                "rms_norm_weightless" => TileExpr::rms_norm_weightless(x, y),
                                "silu_mul" => TileExpr::silu_mul(x, y),
                                "unit_norm" => TileExpr::unit_norm(x, y),
                                "softcap" => TileExpr::softcap(x, y),
                                "requant_u8" => TileExpr::requant_u8(x, y),
                                "max" => TileExpr::binary(TileBinaryOp::Max, x, y),
                                _ => TileExpr::binary(TileBinaryOp::Min, x, y),
                            }
                        }
                        "select" | "rms_norm" | "rms_norm_1p" | "rms_norm_centered"
                        | "gated_add" | "fma" => {
                            let mut a =
                                self.parse_tile_expr_args(3, scalar_params, local_vars, loop_vars)?;
                            let (z, y, x) = (a.pop().unwrap(), a.pop().unwrap(), a.pop().unwrap());
                            match name.as_str() {
                                "select" => TileExpr::select(x, y, z),
                                "rms_norm" => TileExpr::rms_norm(x, y, z),
                                "rms_norm_1p" => TileExpr::rms_norm_1p(x, y, z),
                                "rms_norm_centered" => TileExpr::rms_norm_centered(x, y, z),
                                "gated_add" => TileExpr::gated_add(x, y, z),
                                _ => TileExpr::fma(x, y, z),
                            }
                        }
                        "rms_norm_mode" | "upsample_add" => {
                            let mut args =
                                self.parse_tile_expr_args(4, scalar_params, local_vars, loop_vars)?;
                            let (a3, a2, a1, a0) = (
                                args.pop().unwrap(),
                                args.pop().unwrap(),
                                args.pop().unwrap(),
                                args.pop().unwrap(),
                            );
                            if name == "rms_norm_mode" {
                                TileExpr::rms_norm_mode(a0, a1, a2, a3)
                            } else {
                                TileExpr::upsample_add(a0, a1, a2, a3)
                            }
                        }
                        other => {
                            return Err(ParseError::new(
                                tok.span,
                                format!("unknown epilogue intrinsic `{other}(...)`"),
                            ));
                        }
                    }
                };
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
