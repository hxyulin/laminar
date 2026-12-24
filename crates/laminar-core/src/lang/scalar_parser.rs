//! Recursive-descent parser for first-class inline `.lam` scalar kernel blocks:
//! - `map idx in 0..n_elems { ... }`
//! - `reduce_rows r in 0..rows, c in 0..cols { ... }`

use crate::dsl::{
    ScalarBinaryOp, ScalarBound, ScalarDomain, ScalarExpr, ScalarIndex, ScalarReduceOp, ScalarStmt,
    ScalarUnaryOp,
};

use super::{
    ParseError, Span,
    lexer::{Token, TokenKind},
};

struct ScalarCursor<'a> {
    tokens: &'a [Token],
    pos: &'a mut usize,
}

impl ScalarCursor<'_> {
    fn peek(&self) -> &Token {
        &self.tokens[(*self.pos).min(self.tokens.len() - 1)]
    }

    fn peek_next(&self) -> &Token {
        &self.tokens[(*self.pos + 1).min(self.tokens.len() - 1)]
    }

    fn at(&self, kind: &TokenKind) -> bool {
        &self.peek().kind == kind
    }

    fn at_ident(&self, kw: &str) -> bool {
        matches!(&self.peek().kind, TokenKind::Ident(s) if s == kw)
    }

    fn bump(&mut self) -> Token {
        let tok = self.peek().clone();
        if *self.pos + 1 < self.tokens.len() {
            *self.pos += 1;
        }
        tok
    }

    fn expect(&mut self, expected: &TokenKind) -> Result<Span, ParseError> {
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

    fn expect_ident(&mut self, what: &str) -> Result<(String, Span), ParseError> {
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

    fn expect_keyword(&mut self, kw: &str) -> Result<Span, ParseError> {
        let tok = self.peek().clone();
        match &tok.kind {
            TokenKind::Ident(s) if s == kw => {
                self.bump();
                Ok(tok.span)
            }
            other => Err(ParseError::new(
                tok.span,
                format!("expected keyword `{kw}`, found {}", other.describe()),
            )),
        }
    }

    fn parse_zero_to_bound(&mut self) -> Result<ScalarBound, ParseError> {
        let start_tok = self.bump();
        match start_tok.kind {
            TokenKind::Int(0) => {}
            other => {
                return Err(ParseError::new(
                    start_tok.span,
                    format!(
                        "range start must be `0` in `0..bound`, found {}",
                        other.describe()
                    ),
                ));
            }
        }
        self.expect(&TokenKind::Dot)?;
        self.expect(&TokenKind::Dot)?;
        let expr_span = self.peek().span;
        let expr = self.parse_expr(false)?;
        match expr {
            ScalarExpr::Var(ref name) if name == "grid_rows" => Ok(ScalarBound::GridX),
            ScalarExpr::Var(ref name) if name == "grid_groups" => Ok(ScalarBound::GridY),
            ScalarExpr::Var(name) => Ok(ScalarBound::Param(name)),
            ScalarExpr::Int(n) => {
                let n32 = u32::try_from(n).map_err(|_| {
                    ParseError::new(
                        expr_span,
                        format!("range upper bound `{n}` exceeds u32::MAX"),
                    )
                })?;
                Ok(ScalarBound::Lit(n32))
            }
            other => Ok(ScalarBound::Expr(Box::new(other))),
        }
    }

    fn parse_block_stmts(&mut self, is_reduce_rows: bool) -> Result<Vec<ScalarStmt>, ParseError> {
        self.expect(&TokenKind::LBrace)?;
        let mut stmts = Vec::new();
        while !self.at(&TokenKind::RBrace) {
            stmts.push(self.parse_stmt(is_reduce_rows)?);
        }
        self.expect(&TokenKind::RBrace)?;
        Ok(stmts)
    }

    fn parse_stmt(&mut self, is_reduce_rows: bool) -> Result<ScalarStmt, ParseError> {
        if self.at_ident("let") {
            self.bump();
            let is_mut = if self.at_ident("mut") {
                self.bump();
                true
            } else {
                false
            };
            let (name, _) = self.expect_ident("local variable name")?;
            self.expect(&TokenKind::Eq)?;
            let expr = self.parse_expr(is_reduce_rows)?;
            self.expect(&TokenKind::Semi)?;
            return Ok(if is_mut {
                ScalarStmt::LetMut { name, expr }
            } else {
                ScalarStmt::Let { name, expr }
            });
        }

        if self.at_ident("if") {
            return self.parse_if_stmt(is_reduce_rows);
        }

        if self.at_ident("once") {
            self.bump();
            let body = self.parse_block_stmts(is_reduce_rows)?;
            return Ok(ScalarStmt::Once { body });
        }

        if self.at_ident("for") {
            self.bump();
            let (var, _) = self.expect_ident("loop index variable")?;
            self.expect_keyword("in")?;
            let bound = self.parse_zero_to_bound()?;
            let body = self.parse_block_stmts(is_reduce_rows)?;
            return Ok(ScalarStmt::For { var, bound, body });
        }

        if self.at_ident("atomic_add") {
            self.bump();
            self.expect(&TokenKind::LParen)?;
            let (buf, _) = self.expect_ident("atomic_add buffer name")?;
            let index = self.parse_index(is_reduce_rows)?;
            self.expect(&TokenKind::Comma)?;
            let value = self.parse_expr(is_reduce_rows)?;
            self.expect(&TokenKind::RParen)?;
            self.expect(&TokenKind::Semi)?;
            return Ok(ScalarStmt::AtomicAdd { buf, index, value });
        }

        // Mutable variable assignment `name = expr;` or buffer store `buf[...] = expr;`
        let (ident, span) = self.expect_ident(
            "statement (`let`, `for`, `if`, variable assignment `x = ...`, or buffer store `buf[...] = ...`)",
        )?;
        if self.at(&TokenKind::Eq) {
            self.bump();
            let expr = self.parse_expr(is_reduce_rows)?;
            self.expect(&TokenKind::Semi)?;
            return Ok(ScalarStmt::Assign { name: ident, expr });
        }
        if !self.at(&TokenKind::LBracket) {
            return Err(ParseError::new(
                span,
                format!("expected `=` for assignment or `[` for buffer store after `{ident}`"),
            ));
        }
        let index = self.parse_index(is_reduce_rows)?;
        self.expect(&TokenKind::Eq)?;
        let value = self.parse_expr(is_reduce_rows)?;
        self.expect(&TokenKind::Semi)?;
        Ok(ScalarStmt::Store {
            buf: ident,
            index,
            value,
        })
    }

    fn parse_if_stmt(&mut self, is_reduce_rows: bool) -> Result<ScalarStmt, ParseError> {
        self.expect_keyword("if")?;
        let cond = self.parse_expr(is_reduce_rows)?;
        let then_stmts = self.parse_block_stmts(is_reduce_rows)?;
        let else_stmts = if self.at_ident("else") {
            self.bump();
            if self.at_ident("if") {
                vec![self.parse_if_stmt(is_reduce_rows)?]
            } else {
                self.parse_block_stmts(is_reduce_rows)?
            }
        } else {
            Vec::new()
        };
        Ok(ScalarStmt::If {
            cond,
            then_stmts,
            else_stmts,
        })
    }

    fn parse_index(&mut self, is_reduce_rows: bool) -> Result<ScalarIndex, ParseError> {
        self.expect(&TokenKind::LBracket)?;
        let first = self.parse_expr(is_reduce_rows)?;
        let idx = if self.at(&TokenKind::Comma) {
            self.bump();
            let second = self.parse_expr(is_reduce_rows)?;
            ScalarIndex::Idx2(Box::new(first), Box::new(second))
        } else {
            ScalarIndex::Idx1(Box::new(first))
        };
        self.expect(&TokenKind::RBracket)?;
        Ok(idx)
    }

    fn parse_expr(&mut self, is_reduce_rows: bool) -> Result<ScalarExpr, ParseError> {
        self.parse_or(is_reduce_rows)
    }

    fn parse_or(&mut self, is_reduce_rows: bool) -> Result<ScalarExpr, ParseError> {
        let mut lhs = self.parse_and(is_reduce_rows)?;
        while self.at(&TokenKind::OrOr) {
            self.bump();
            let rhs = self.parse_and(is_reduce_rows)?;
            lhs = ScalarExpr::Binary {
                op: ScalarBinaryOp::Or,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
            };
        }
        Ok(lhs)
    }

    fn parse_and(&mut self, is_reduce_rows: bool) -> Result<ScalarExpr, ParseError> {
        let mut lhs = self.parse_cmp(is_reduce_rows)?;
        while self.at(&TokenKind::AndAnd) {
            self.bump();
            let rhs = self.parse_cmp(is_reduce_rows)?;
            lhs = ScalarExpr::Binary {
                op: ScalarBinaryOp::And,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
            };
        }
        Ok(lhs)
    }

    fn at_adjacent_shift(&self, kind: &TokenKind) -> bool {
        let cur = self.peek();
        let next = self.peek_next();
        &cur.kind == kind
            && &next.kind == kind
            && next.span.line == cur.span.line
            && next.span.col == cur.span.col + 1
    }

    fn parse_cmp(&mut self, is_reduce_rows: bool) -> Result<ScalarExpr, ParseError> {
        let mut lhs = self.parse_bitor(is_reduce_rows)?;
        loop {
            let op = match self.peek().kind {
                TokenKind::EqEq => ScalarBinaryOp::Eq,
                TokenKind::BangEq => ScalarBinaryOp::Ne,
                TokenKind::Lt if !self.at_adjacent_shift(&TokenKind::Lt) => ScalarBinaryOp::Lt,
                TokenKind::Le => ScalarBinaryOp::Le,
                TokenKind::Gt if !self.at_adjacent_shift(&TokenKind::Gt) => ScalarBinaryOp::Gt,
                TokenKind::Ge => ScalarBinaryOp::Ge,
                _ => break,
            };
            self.bump();
            let rhs = self.parse_bitor(is_reduce_rows)?;
            lhs = ScalarExpr::Binary {
                op,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
            };
        }
        Ok(lhs)
    }

    fn parse_bitor(&mut self, is_reduce_rows: bool) -> Result<ScalarExpr, ParseError> {
        let mut lhs = self.parse_bitxor(is_reduce_rows)?;
        while self.at(&TokenKind::Pipe) {
            self.bump();
            let rhs = self.parse_bitxor(is_reduce_rows)?;
            lhs = ScalarExpr::Binary {
                op: ScalarBinaryOp::BitOr,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
            };
        }
        Ok(lhs)
    }

    fn parse_bitxor(&mut self, is_reduce_rows: bool) -> Result<ScalarExpr, ParseError> {
        let mut lhs = self.parse_bitand(is_reduce_rows)?;
        while self.at(&TokenKind::Caret) {
            self.bump();
            let rhs = self.parse_bitand(is_reduce_rows)?;
            lhs = ScalarExpr::Binary {
                op: ScalarBinaryOp::BitXor,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
            };
        }
        Ok(lhs)
    }

    fn parse_bitand(&mut self, is_reduce_rows: bool) -> Result<ScalarExpr, ParseError> {
        let mut lhs = self.parse_shift(is_reduce_rows)?;
        while self.at(&TokenKind::Amp) {
            self.bump();
            let rhs = self.parse_shift(is_reduce_rows)?;
            lhs = ScalarExpr::Binary {
                op: ScalarBinaryOp::BitAnd,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
            };
        }
        Ok(lhs)
    }

    fn parse_shift(&mut self, is_reduce_rows: bool) -> Result<ScalarExpr, ParseError> {
        let mut lhs = self.parse_add(is_reduce_rows)?;
        loop {
            let op = if self.at_adjacent_shift(&TokenKind::Lt) {
                self.bump();
                self.bump();
                ScalarBinaryOp::Shl
            } else if self.at_adjacent_shift(&TokenKind::Gt) {
                self.bump();
                self.bump();
                ScalarBinaryOp::Shr
            } else {
                break;
            };
            let rhs = self.parse_add(is_reduce_rows)?;
            lhs = ScalarExpr::Binary {
                op,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
            };
        }
        Ok(lhs)
    }

    fn parse_add(&mut self, is_reduce_rows: bool) -> Result<ScalarExpr, ParseError> {
        let mut lhs = self.parse_mul(is_reduce_rows)?;
        loop {
            let op = match self.peek().kind {
                TokenKind::Plus => ScalarBinaryOp::Add,
                TokenKind::Minus => ScalarBinaryOp::Sub,
                _ => break,
            };
            self.bump();
            let rhs = self.parse_mul(is_reduce_rows)?;
            lhs = ScalarExpr::Binary {
                op,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
            };
        }
        Ok(lhs)
    }

    fn parse_mul(&mut self, is_reduce_rows: bool) -> Result<ScalarExpr, ParseError> {
        let mut lhs = self.parse_unary(is_reduce_rows)?;
        loop {
            let op = match self.peek().kind {
                TokenKind::Star => ScalarBinaryOp::Mul,
                TokenKind::Slash => ScalarBinaryOp::Div,
                TokenKind::Percent => ScalarBinaryOp::Rem,
                _ => break,
            };
            self.bump();
            let rhs = self.parse_unary(is_reduce_rows)?;
            lhs = ScalarExpr::Binary {
                op,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
            };
        }
        Ok(lhs)
    }

    fn parse_unary(&mut self, is_reduce_rows: bool) -> Result<ScalarExpr, ParseError> {
        if self.at(&TokenKind::Minus) {
            self.bump();
            // Fold negative numeric literal cleanly when followed by a float literal.
            if let TokenKind::Float(v) = self.peek().kind {
                self.bump();
                return Ok(ScalarExpr::Float(-v));
            }
            let inner = self.parse_unary(is_reduce_rows)?;
            return Ok(ScalarExpr::Unary {
                op: ScalarUnaryOp::Neg,
                expr: Box::new(inner),
            });
        }
        if self.at(&TokenKind::Bang) {
            self.bump();
            let inner = self.parse_unary(is_reduce_rows)?;
            return Ok(ScalarExpr::Unary {
                op: ScalarUnaryOp::Not,
                expr: Box::new(inner),
            });
        }
        self.parse_primary(is_reduce_rows)
    }

    fn parse_primary(&mut self, is_reduce_rows: bool) -> Result<ScalarExpr, ParseError> {
        let tok = self.peek().clone();
        match tok.kind {
            TokenKind::Float(v) => {
                self.bump();
                Ok(ScalarExpr::Float(v))
            }
            TokenKind::Int(v) => {
                self.bump();
                Ok(ScalarExpr::Int(v))
            }
            TokenKind::LParen => {
                self.bump();
                let inner = self.parse_expr(is_reduce_rows)?;
                self.expect(&TokenKind::RParen)?;
                Ok(inner)
            }
            TokenKind::Ident(ref name) if name == "true" => {
                self.bump();
                Ok(ScalarExpr::Bool(true))
            }
            TokenKind::Ident(ref name) if name == "false" => {
                self.bump();
                Ok(ScalarExpr::Bool(false))
            }
            TokenKind::Ident(name) => {
                let next_kind = self.peek_next().kind.clone();
                if next_kind == TokenKind::LParen {
                    self.bump();
                    self.parse_call(&name, tok.span, is_reduce_rows)
                } else if next_kind == TokenKind::LBracket {
                    self.bump();
                    let index = self.parse_index(is_reduce_rows)?;
                    Ok(ScalarExpr::Load { buf: name, index })
                } else {
                    self.bump();
                    Ok(ScalarExpr::Var(name))
                }
            }
            other => Err(ParseError::new(
                tok.span,
                format!("expected scalar expression, found {}", other.describe()),
            )),
        }
    }

    #[expect(
        clippy::too_many_lines,
        reason = "Dispatches all scalar math, cast, ternary, and row-reduction builtins with arity validation."
    )]
    fn parse_call(
        &mut self,
        fn_name: &str,
        span: Span,
        is_reduce_rows: bool,
    ) -> Result<ScalarExpr, ParseError> {
        self.expect(&TokenKind::LParen)?;
        if fn_name == "round_to" {
            let (enc, enc_span) = self.expect_ident("rounding target (`bf16` or `f16`)")?;
            let op = match enc.as_str() {
                "bf16" => ScalarUnaryOp::RoundToBf16,
                "f16" => ScalarUnaryOp::RoundToF16,
                other => {
                    return Err(ParseError::new(
                        enc_span,
                        format!("`round_to` target must be `bf16` or `f16`, found `{other}`"),
                    ));
                }
            };
            self.expect(&TokenKind::Comma)?;
            let inner = self.parse_expr(is_reduce_rows)?;
            if self.at(&TokenKind::Comma) {
                self.bump();
            }
            self.expect(&TokenKind::RParen)?;
            return Ok(ScalarExpr::Unary {
                op,
                expr: Box::new(inner),
            });
        }
        let mut args = Vec::new();
        if !self.at(&TokenKind::RParen) {
            loop {
                args.push(self.parse_expr(is_reduce_rows)?);
                if self.at(&TokenKind::Comma) {
                    self.bump();
                    if self.at(&TokenKind::RParen) {
                        break;
                    }
                } else {
                    break;
                }
            }
        }
        self.expect(&TokenKind::RParen)?;

        let expect_arity = |want: usize| -> Result<(), ParseError> {
            if args.len() == want {
                Ok(())
            } else {
                Err(ParseError::new(
                    span,
                    format!(
                        "`{fn_name}(...)` expects {want} argument(s), found {}",
                        args.len()
                    ),
                ))
            }
        };

        let unary = match fn_name {
            "silu" => Some(ScalarUnaryOp::Silu),
            "sigmoid" => Some(ScalarUnaryOp::Sigmoid),
            "gelu" => Some(ScalarUnaryOp::Gelu),
            "erf" => Some(ScalarUnaryOp::Erf),
            "relu" => Some(ScalarUnaryOp::Relu),
            "relu2" => Some(ScalarUnaryOp::Relu2),
            "sign" => Some(ScalarUnaryOp::Sign),
            "exp" => Some(ScalarUnaryOp::Exp),
            "log" => Some(ScalarUnaryOp::Log),
            "sqrt" => Some(ScalarUnaryOp::Sqrt),
            "rsqrt" => Some(ScalarUnaryOp::Rsqrt),
            "abs" => Some(ScalarUnaryOp::Abs),
            "tanh" => Some(ScalarUnaryOp::Tanh),
            "floor" => Some(ScalarUnaryOp::Floor),
            "ceil" => Some(ScalarUnaryOp::Ceil),
            "sin" => Some(ScalarUnaryOp::Sin),
            "cos" => Some(ScalarUnaryOp::Cos),
            "f32" => Some(ScalarUnaryOp::CastF32),
            "u32" => Some(ScalarUnaryOp::CastU32),
            "i32" => Some(ScalarUnaryOp::CastI32),
            "u64" => Some(ScalarUnaryOp::CastU64),
            "i64" => Some(ScalarUnaryOp::CastI64),
            _ => None,
        };
        if let Some(op) = unary {
            expect_arity(1)?;
            return Ok(ScalarExpr::Unary {
                op,
                expr: Box::new(args.remove(0)),
            });
        }

        match fn_name {
            "sum" => {
                expect_arity(1)?;
                Ok(ScalarExpr::Reduce {
                    op: ScalarReduceOp::Sum,
                    expr: Box::new(args.remove(0)),
                })
            }
            "mean" => {
                expect_arity(1)?;
                Ok(ScalarExpr::Reduce {
                    op: ScalarReduceOp::Mean,
                    expr: Box::new(args.remove(0)),
                })
            }
            "max" => match args.len() {
                1 => Ok(ScalarExpr::Reduce {
                    op: ScalarReduceOp::Max,
                    expr: Box::new(args.remove(0)),
                }),
                2 => {
                    let rhs = args.remove(1);
                    let lhs = args.remove(0);
                    Ok(ScalarExpr::Binary {
                        op: ScalarBinaryOp::Max,
                        lhs: Box::new(lhs),
                        rhs: Box::new(rhs),
                    })
                }
                n => Err(ParseError::new(
                    span,
                    format!(
                        "`max(...)` expects 1 argument (row reduction) or 2 arguments (binary max), found {n}"
                    ),
                )),
            },
            "min" => match args.len() {
                1 => Ok(ScalarExpr::Reduce {
                    op: ScalarReduceOp::Min,
                    expr: Box::new(args.remove(0)),
                }),
                2 => {
                    let rhs = args.remove(1);
                    let lhs = args.remove(0);
                    Ok(ScalarExpr::Binary {
                        op: ScalarBinaryOp::Min,
                        lhs: Box::new(lhs),
                        rhs: Box::new(rhs),
                    })
                }
                n => Err(ParseError::new(
                    span,
                    format!(
                        "`min(...)` expects 1 argument (row reduction) or 2 arguments (binary min), found {n}"
                    ),
                )),
            },
            "pow" => {
                expect_arity(2)?;
                let rhs = args.remove(1);
                let lhs = args.remove(0);
                Ok(ScalarExpr::Binary {
                    op: ScalarBinaryOp::Pow,
                    lhs: Box::new(lhs),
                    rhs: Box::new(rhs),
                })
            }
            "clamp" => {
                expect_arity(3)?;
                let hi = args.remove(2);
                let lo = args.remove(1);
                let x = args.remove(0);
                Ok(ScalarExpr::Clamp {
                    x: Box::new(x),
                    lo: Box::new(lo),
                    hi: Box::new(hi),
                })
            }
            "fma" => {
                expect_arity(3)?;
                let c = args.remove(2);
                let b = args.remove(1);
                let a = args.remove(0);
                Ok(ScalarExpr::Fma {
                    a: Box::new(a),
                    b: Box::new(b),
                    c: Box::new(c),
                })
            }
            "select" => {
                expect_arity(3)?;
                let else_val = args.remove(2);
                let then_val = args.remove(1);
                let cond = args.remove(0);
                Ok(ScalarExpr::Select {
                    cond: Box::new(cond),
                    then_val: Box::new(then_val),
                    else_val: Box::new(else_val),
                })
            }
            other => Err(ParseError::new(
                span,
                format!("unknown scalar math builtin `{other}(...)`"),
            )),
        }
    }
}

/// Parses `map <var> in 0..<bound> { <stmts> }` (after `map` keyword has already been consumed).
pub(super) fn parse_scalar_map_block(
    tokens: &[Token],
    pos: &mut usize,
) -> Result<(ScalarDomain, Vec<ScalarStmt>), ParseError> {
    let mut cur = ScalarCursor { tokens, pos };
    let (var, _) = cur.expect_ident("map index variable")?;
    cur.expect_keyword("in")?;
    let bound = cur.parse_zero_to_bound()?;
    let stmts = cur.parse_block_stmts(false)?;
    Ok((ScalarDomain::Map { var, bound }, stmts))
}

/// Parses `reduce_rows [g in 0..groups,] r in 0..rows, c in 0..cols { <stmts> }`
/// (after `reduce_rows` keyword has already been consumed).
pub(super) fn parse_scalar_reduce_rows_block(
    tokens: &[Token],
    pos: &mut usize,
) -> Result<(ScalarDomain, Vec<ScalarStmt>), ParseError> {
    let mut cur = ScalarCursor { tokens, pos };
    let (var1, _) = cur.expect_ident("reduce_rows axis variable")?;
    cur.expect_keyword("in")?;
    let bound1 = cur.parse_zero_to_bound()?;
    cur.expect(&TokenKind::Comma)?;
    let (var2, _) = cur.expect_ident("reduce_rows second axis variable")?;
    cur.expect_keyword("in")?;
    let bound2 = cur.parse_zero_to_bound()?;
    let (group_var, groups_bound, row_var, rows_bound, col_var, cols_bound) =
        if cur.at(&TokenKind::Comma) {
            cur.bump();
            let (var3, _) = cur.expect_ident("reduce_rows column variable")?;
            cur.expect_keyword("in")?;
            let bound3 = cur.parse_zero_to_bound()?;
            (Some(var1), Some(bound1), var2, bound2, var3, bound3)
        } else {
            (None, None, var1, bound1, var2, bound2)
        };
    let stmts = cur.parse_block_stmts(true)?;
    Ok((
        ScalarDomain::ReduceRows {
            group_var,
            groups_bound,
            row_var,
            rows_bound,
            col_var,
            cols_bound,
        },
        stmts,
    ))
}
