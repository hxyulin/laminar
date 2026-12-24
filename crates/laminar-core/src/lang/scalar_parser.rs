//! Recursive-descent parser for first-class inline `.lam` scalar kernel blocks:
//! - `map idx in 0..n_elems { ... }`
//! - `reduce_rows [g in 0..groups,] r in 0..rows, c in 0..cols { ... }`

use crate::dsl::{
    ScalarBinaryOp, ScalarBound, ScalarDomain, ScalarExpr, ScalarIndex, ScalarReduceOp, ScalarStmt,
    ScalarUnaryOp,
};

use super::{
    ParseError, Span,
    cursor::TokenCursor,
    lexer::{Token, TokenKind},
};

struct ScalarParser<'a> {
    cur: TokenCursor<'a>,
}

impl<'a> ScalarParser<'a> {
    const fn new(tokens: &'a [Token], pos: &'a mut usize) -> Self {
        Self {
            cur: TokenCursor::new(tokens, pos),
        }
    }

    fn parse_zero_to_bound(&mut self) -> Result<ScalarBound, ParseError> {
        let start_tok = self.cur.bump();
        if start_tok.kind != TokenKind::Int(0) {
            return Err(ParseError::new(
                start_tok.span,
                format!(
                    "range start must be `0` in `0..bound`, found {}",
                    start_tok.kind.describe()
                ),
            ));
        }
        self.cur.expect(&TokenKind::Dot)?;
        self.cur.expect(&TokenKind::Dot)?;
        let expr_span = self.cur.peek().span;
        match self.parse_expr()? {
            ScalarExpr::Var(ref name) if name == "grid_rows" => Ok(ScalarBound::GridX),
            ScalarExpr::Var(ref name) if name == "grid_groups" => Ok(ScalarBound::GridY),
            ScalarExpr::Var(name) => Ok(ScalarBound::Param(name)),
            ScalarExpr::Int(n) => u32::try_from(n).map(ScalarBound::Lit).map_err(|_| {
                ParseError::new(
                    expr_span,
                    format!("range upper bound `{n}` exceeds u32::MAX"),
                )
            }),
            other => Ok(ScalarBound::Expr(Box::new(other))),
        }
    }

    fn parse_block_stmts(&mut self) -> Result<Vec<ScalarStmt>, ParseError> {
        self.cur.expect(&TokenKind::LBrace)?;
        let mut stmts = Vec::new();
        while !self.cur.at(&TokenKind::RBrace) {
            stmts.push(self.parse_stmt()?);
        }
        self.cur.expect(&TokenKind::RBrace)?;
        Ok(stmts)
    }

    fn parse_stmt(&mut self) -> Result<ScalarStmt, ParseError> {
        if self.cur.at_ident("let") {
            self.cur.bump();
            let is_mut = if self.cur.at_ident("mut") {
                self.cur.bump();
                true
            } else {
                false
            };
            let (name, _) = self.cur.expect_ident("local variable name")?;
            self.cur.expect(&TokenKind::Eq)?;
            let expr = self.parse_expr()?;
            self.cur.expect(&TokenKind::Semi)?;
            return Ok(if is_mut {
                ScalarStmt::LetMut { name, expr }
            } else {
                ScalarStmt::Let { name, expr }
            });
        }
        if self.cur.at_ident("if") {
            return self.parse_if_stmt();
        }
        if self.cur.at_ident("once") {
            self.cur.bump();
            return Ok(ScalarStmt::Once {
                body: self.parse_block_stmts()?,
            });
        }
        if self.cur.at_ident("for") {
            self.cur.bump();
            let (var, _) = self.cur.expect_ident("loop index variable")?;
            self.cur.expect_keyword("in")?;
            let bound = self.parse_zero_to_bound()?;
            let body = self.parse_block_stmts()?;
            return Ok(ScalarStmt::For { var, bound, body });
        }
        if self.cur.at_ident("atomic_add") {
            self.cur.bump();
            self.cur.expect(&TokenKind::LParen)?;
            let (buf, _) = self.cur.expect_ident("atomic_add buffer name")?;
            let index = self.parse_index()?;
            self.cur.expect(&TokenKind::Comma)?;
            let value = self.parse_expr()?;
            self.cur.expect(&TokenKind::RParen)?;
            self.cur.expect(&TokenKind::Semi)?;
            return Ok(ScalarStmt::AtomicAdd { buf, index, value });
        }

        let (ident, span) = self.cur.expect_ident(
            "statement (`let`, `for`, `if`, variable assignment `x = ...`, or buffer store `buf[...] = ...`)",
        )?;
        if self.cur.at(&TokenKind::Eq) {
            self.cur.bump();
            let expr = self.parse_expr()?;
            self.cur.expect(&TokenKind::Semi)?;
            return Ok(ScalarStmt::Assign { name: ident, expr });
        }
        if !self.cur.at(&TokenKind::LBracket) {
            return Err(ParseError::new(
                span,
                format!("expected `=` for assignment or `[` for buffer store after `{ident}`"),
            ));
        }
        let index = self.parse_index()?;
        self.cur.expect(&TokenKind::Eq)?;
        let value = self.parse_expr()?;
        self.cur.expect(&TokenKind::Semi)?;
        Ok(ScalarStmt::Store {
            buf: ident,
            index,
            value,
        })
    }

    fn parse_if_stmt(&mut self) -> Result<ScalarStmt, ParseError> {
        self.cur.expect_keyword("if")?;
        let cond = self.parse_expr()?;
        let then_stmts = self.parse_block_stmts()?;
        let else_stmts = if self.cur.at_ident("else") {
            self.cur.bump();
            if self.cur.at_ident("if") {
                vec![self.parse_if_stmt()?]
            } else {
                self.parse_block_stmts()?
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

    fn parse_index(&mut self) -> Result<ScalarIndex, ParseError> {
        self.cur.expect(&TokenKind::LBracket)?;
        let first = self.parse_expr()?;
        let idx = if self.cur.at(&TokenKind::Comma) {
            self.cur.bump();
            ScalarIndex::Idx2(Box::new(first), Box::new(self.parse_expr()?))
        } else {
            ScalarIndex::Idx1(Box::new(first))
        };
        self.cur.expect(&TokenKind::RBracket)?;
        Ok(idx)
    }

    fn peek_binary_op(&self) -> Option<(ScalarBinaryOp, u8, usize)> {
        if self.cur.at_adjacent_shift(&TokenKind::Lt) {
            return Some((ScalarBinaryOp::Shl, 7, 2));
        }
        if self.cur.at_adjacent_shift(&TokenKind::Gt) {
            return Some((ScalarBinaryOp::Shr, 7, 2));
        }
        let (op, prec) = match self.cur.peek().kind {
            TokenKind::OrOr => (ScalarBinaryOp::Or, 1),
            TokenKind::AndAnd => (ScalarBinaryOp::And, 2),
            TokenKind::EqEq => (ScalarBinaryOp::Eq, 3),
            TokenKind::BangEq => (ScalarBinaryOp::Ne, 3),
            TokenKind::Lt => (ScalarBinaryOp::Lt, 3),
            TokenKind::Le => (ScalarBinaryOp::Le, 3),
            TokenKind::Gt => (ScalarBinaryOp::Gt, 3),
            TokenKind::Ge => (ScalarBinaryOp::Ge, 3),
            TokenKind::Pipe => (ScalarBinaryOp::BitOr, 4),
            TokenKind::Caret => (ScalarBinaryOp::BitXor, 5),
            TokenKind::Amp => (ScalarBinaryOp::BitAnd, 6),
            TokenKind::Plus => (ScalarBinaryOp::Add, 8),
            TokenKind::Minus => (ScalarBinaryOp::Sub, 8),
            TokenKind::Star => (ScalarBinaryOp::Mul, 9),
            TokenKind::Slash => (ScalarBinaryOp::Div, 9),
            TokenKind::Percent => (ScalarBinaryOp::Rem, 9),
            _ => return None,
        };
        Some((op, prec, 1))
    }

    fn parse_expr(&mut self) -> Result<ScalarExpr, ParseError> {
        self.parse_bin_expr(1)
    }

    fn parse_bin_expr(&mut self, min_prec: u8) -> Result<ScalarExpr, ParseError> {
        let mut lhs = self.parse_unary()?;
        while let Some((op, prec, width)) = self.peek_binary_op() {
            if prec < min_prec {
                break;
            }
            for _ in 0..width {
                self.cur.bump();
            }
            let rhs = self.parse_bin_expr(prec + 1)?;
            lhs = ScalarExpr::Binary {
                op,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
            };
        }
        Ok(lhs)
    }

    fn parse_unary(&mut self) -> Result<ScalarExpr, ParseError> {
        if self.cur.at(&TokenKind::Minus) {
            self.cur.bump();
            if let TokenKind::Float(v) = self.cur.peek().kind {
                self.cur.bump();
                return Ok(ScalarExpr::Float(-v));
            }
            return Ok(ScalarExpr::Unary {
                op: ScalarUnaryOp::Neg,
                expr: Box::new(self.parse_unary()?),
            });
        }
        if self.cur.at(&TokenKind::Bang) {
            self.cur.bump();
            return Ok(ScalarExpr::Unary {
                op: ScalarUnaryOp::Not,
                expr: Box::new(self.parse_unary()?),
            });
        }
        self.parse_primary()
    }

    fn parse_primary(&mut self) -> Result<ScalarExpr, ParseError> {
        let tok = self.cur.peek().clone();
        match tok.kind {
            TokenKind::Float(v) => {
                self.cur.bump();
                Ok(ScalarExpr::Float(v))
            }
            TokenKind::Int(v) => {
                self.cur.bump();
                Ok(ScalarExpr::Int(v))
            }
            TokenKind::LParen => {
                self.cur.bump();
                let inner = self.parse_expr()?;
                self.cur.expect(&TokenKind::RParen)?;
                Ok(inner)
            }
            TokenKind::Ident(ref name) if name == "true" => {
                self.cur.bump();
                Ok(ScalarExpr::Bool(true))
            }
            TokenKind::Ident(ref name) if name == "false" => {
                self.cur.bump();
                Ok(ScalarExpr::Bool(false))
            }
            TokenKind::Ident(name) => {
                let next_kind = self.cur.peek_next().kind.clone();
                self.cur.bump();
                if next_kind == TokenKind::LParen {
                    self.parse_call(&name, tok.span)
                } else if next_kind == TokenKind::LBracket {
                    Ok(ScalarExpr::Load {
                        buf: name,
                        index: self.parse_index()?,
                    })
                } else {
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
        reason = "Parses all builtin ScalarKernel function calls and reductions."
    )]
    fn parse_call(&mut self, fn_name: &str, span: Span) -> Result<ScalarExpr, ParseError> {
        self.cur.expect(&TokenKind::LParen)?;
        if fn_name == "round_to" {
            let (enc, enc_span) = self.cur.expect_ident("rounding target (`bf16` or `f16`)")?;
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
            self.cur.expect(&TokenKind::Comma)?;
            let inner = self.parse_expr()?;
            if self.cur.at(&TokenKind::Comma) {
                self.cur.bump();
            }
            self.cur.expect(&TokenKind::RParen)?;
            return Ok(ScalarExpr::Unary {
                op,
                expr: Box::new(inner),
            });
        }

        let mut args = Vec::new();
        while !self.cur.at(&TokenKind::RParen) {
            args.push(self.parse_expr()?);
            if self.cur.at(&TokenKind::Comma) {
                self.cur.bump();
            } else {
                break;
            }
        }
        self.cur.expect(&TokenKind::RParen)?;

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
            "sum" | "mean" => {
                expect_arity(1)?;
                let op = if fn_name == "sum" {
                    ScalarReduceOp::Sum
                } else {
                    ScalarReduceOp::Mean
                };
                Ok(ScalarExpr::Reduce {
                    op,
                    expr: Box::new(args.remove(0)),
                })
            }
            "max" | "min" => {
                let (rop, bop) = if fn_name == "max" {
                    (ScalarReduceOp::Max, ScalarBinaryOp::Max)
                } else {
                    (ScalarReduceOp::Min, ScalarBinaryOp::Min)
                };
                match args.len() {
                    1 => Ok(ScalarExpr::Reduce {
                        op: rop,
                        expr: Box::new(args.remove(0)),
                    }),
                    2 => {
                        let rhs = args.remove(1);
                        Ok(ScalarExpr::Binary {
                            op: bop,
                            lhs: Box::new(args.remove(0)),
                            rhs: Box::new(rhs),
                        })
                    }
                    n => Err(ParseError::new(
                        span,
                        format!(
                            "`{fn_name}(...)` expects 1 argument (row reduction) or 2 arguments (binary {fn_name}), found {n}"
                        ),
                    )),
                }
            }
            "pow" => {
                expect_arity(2)?;
                let rhs = args.remove(1);
                Ok(ScalarExpr::Binary {
                    op: ScalarBinaryOp::Pow,
                    lhs: Box::new(args.remove(0)),
                    rhs: Box::new(rhs),
                })
            }
            "clamp" => {
                expect_arity(3)?;
                let hi = args.remove(2);
                let lo = args.remove(1);
                Ok(ScalarExpr::Clamp {
                    x: Box::new(args.remove(0)),
                    lo: Box::new(lo),
                    hi: Box::new(hi),
                })
            }
            "fma" => {
                expect_arity(3)?;
                let c = args.remove(2);
                let b = args.remove(1);
                Ok(ScalarExpr::Fma {
                    a: Box::new(args.remove(0)),
                    b: Box::new(b),
                    c: Box::new(c),
                })
            }
            "select" => {
                expect_arity(3)?;
                let else_val = args.remove(2);
                let then_val = args.remove(1);
                Ok(ScalarExpr::Select {
                    cond: Box::new(args.remove(0)),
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
    let mut p = ScalarParser::new(tokens, pos);
    let (var, _) = p.cur.expect_ident("map index variable")?;
    p.cur.expect_keyword("in")?;
    let bound = p.parse_zero_to_bound()?;
    let stmts = p.parse_block_stmts()?;
    Ok((ScalarDomain::Map { var, bound }, stmts))
}

/// Parses `reduce_rows [g in 0..groups,] r in 0..rows, c in 0..cols { <stmts> }`.
pub(super) fn parse_scalar_reduce_rows_block(
    tokens: &[Token],
    pos: &mut usize,
) -> Result<(ScalarDomain, Vec<ScalarStmt>), ParseError> {
    let mut p = ScalarParser::new(tokens, pos);
    let (var1, _) = p.cur.expect_ident("reduce_rows axis variable")?;
    p.cur.expect_keyword("in")?;
    let bound1 = p.parse_zero_to_bound()?;
    p.cur.expect(&TokenKind::Comma)?;
    let (var2, _) = p.cur.expect_ident("reduce_rows second axis variable")?;
    p.cur.expect_keyword("in")?;
    let bound2 = p.parse_zero_to_bound()?;
    let (group_var, groups_bound, row_var, rows_bound, col_var, cols_bound) =
        if p.cur.at(&TokenKind::Comma) {
            p.cur.bump();
            let (var3, _) = p.cur.expect_ident("reduce_rows column variable")?;
            p.cur.expect_keyword("in")?;
            let bound3 = p.parse_zero_to_bound()?;
            (Some(var1), Some(bound1), var2, bound2, var3, bound3)
        } else {
            (None, None, var1, bound1, var2, bound2)
        };
    let stmts = p.parse_block_stmts()?;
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
