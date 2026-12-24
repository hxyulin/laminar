//! Recursive-descent parser for first-class inline `.lam` scalar kernel blocks:
//! - `map idx in 0..n_elems { ... }`
//! - `reduce_rows [g in 0..groups,] r in 0..rows, c in 0..cols { ... }`

use std::collections::BTreeMap;

use crate::dsl::{
    ScalarBinaryOp, ScalarBound, ScalarDomain, ScalarExpr, ScalarIndex, ScalarReduceOp, ScalarStmt,
    ScalarUnaryOp,
};

use super::{
    ParseError, Span,
    cursor::TokenCursor,
    generics::ComptimeValue,
    lexer::{Token, TokenKind},
    v2::{
        FnDef, FnKind, FnParamType, V2Registry,
        eval_comptime::eval_codec_assoc,
        inline::{MAX_INLINE_DEPTH, alpha_rename_fn_body_tokens, try_eval_comptime_fn_call},
    },
};

struct ScalarParser<'a> {
    cur: TokenCursor<'a>,
    v2_registry: &'a V2Registry,
    pending_stmts: Vec<ScalarStmt>,
    inline_counter: &'a mut usize,
    inline_depth: usize,
}

impl<'a> ScalarParser<'a> {
    const fn new(
        tokens: &'a [Token],
        pos: &'a mut usize,
        v2_registry: &'a V2Registry,
        inline_counter: &'a mut usize,
    ) -> Self {
        Self {
            cur: TokenCursor::new(tokens, pos),
            v2_registry,
            pending_stmts: Vec::new(),
            inline_counter,
            inline_depth: 0,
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
        let saved_pending = std::mem::take(&mut self.pending_stmts);
        let mut stmts = Vec::new();
        let res = (|| {
            while !self.cur.at(&TokenKind::RBrace) {
                self.parse_stmt_into(&mut stmts)?;
            }
            self.cur.expect(&TokenKind::RBrace)?;
            Ok(())
        })();
        self.pending_stmts = saved_pending;
        res?;
        Ok(stmts)
    }

    fn parse_stmt_into(&mut self, out: &mut Vec<ScalarStmt>) -> Result<(), ParseError> {
        if let Some(inlined) = self.try_parse_inline_call_stmt()? {
            out.append(&mut self.pending_stmts);
            out.extend(inlined);
            return Ok(());
        }
        let stmt = self.parse_stmt()?;
        out.append(&mut self.pending_stmts);
        out.push(stmt);
        Ok(())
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
            if self.cur.at(&TokenKind::Colon) {
                self.cur.bump();
                let _ = self.cur.expect_ident("local variable type")?;
            }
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
                if let TokenKind::Ident(ref suf) = self.cur.peek().kind
                    && self.cur.peek().span.line == tok.span.line
                    && matches!(
                        suf.as_str(),
                        "u" | "u32" | "u64" | "u16" | "u8" | "i" | "i32" | "i64" | "i16" | "i8"
                    )
                {
                    self.cur.bump();
                }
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
            TokenKind::Ident(ref name) if name == "if" => self.parse_if_select_expr(),
            TokenKind::Ident(name) => {
                let next_kind = self.cur.peek_next().kind.clone();
                if next_kind == TokenKind::Colon && self.cur.peek_at(2).kind == TokenKind::Colon {
                    self.cur.bump();
                    self.cur.bump_colon_colon()?;
                    let (member, mspan) = self.cur.expect_ident("associated member name")?;
                    if self.cur.at(&TokenKind::LParen) {
                        let qname = format!("{name}::{member}");
                        return self.parse_call(&qname, mspan);
                    }
                    let val = eval_codec_assoc(&name, &member, self.v2_registry, mspan)?;
                    return comptime_val_to_scalar_expr(&val, mspan);
                }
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
            other => {
                if let Some(inlined) = self.try_inline_call_expr(other, args, span)? {
                    return Ok(inlined);
                }
                Err(ParseError::new(
                    span,
                    format!("unknown scalar math builtin `{other}(...)`"),
                ))
            }
        }
    }

    fn parse_if_select_expr(&mut self) -> Result<ScalarExpr, ParseError> {
        self.cur.expect_keyword("if")?;
        let cond = self.parse_expr()?;
        self.cur.expect(&TokenKind::LBrace)?;
        let then_val = self.parse_expr()?;
        self.cur.expect(&TokenKind::RBrace)?;
        self.cur.expect_keyword("else")?;
        let else_val = if self.cur.at_ident("if") {
            self.parse_if_select_expr()?
        } else {
            self.cur.expect(&TokenKind::LBrace)?;
            let ev = self.parse_expr()?;
            self.cur.expect(&TokenKind::RBrace)?;
            ev
        };
        Ok(ScalarExpr::Select {
            cond: Box::new(cond),
            then_val: Box::new(then_val),
            else_val: Box::new(else_val),
        })
    }

    fn try_inline_call_expr(
        &mut self,
        fn_name: &str,
        args: Vec<ScalarExpr>,
        span: Span,
    ) -> Result<Option<ScalarExpr>, ParseError> {
        let Some(def) = self.v2_registry.lookup_fn(fn_name).cloned() else {
            return Ok(None);
        };
        if def.kind == FnKind::Uniform {
            return Err(ParseError::new(
                span,
                format!(
                    "cannot call `uniform fn {fn_name}` inside `map` / `reduce_rows`; `uniform fn` is only valid at CTA-uniform level inside `block {{ ... }}`"
                ),
            ));
        }
        if def.kind == FnKind::Comptime {
            let const_args = try_extract_scalar_ct_args(&args);
            if let Some(val) =
                try_eval_comptime_fn_call(fn_name, const_args, self.v2_registry, span)?
            {
                return Ok(Some(comptime_val_to_scalar_expr(&val, span)?));
            }
        }
        if def.ret_type.is_none() {
            return Err(ParseError::new(
                span,
                format!(
                    "`{} {fn_name}` returns `()` and cannot be used as an expression",
                    def.kind.as_str()
                ),
            ));
        }
        let (mut stmts, ret_expr) = self.inline_scalar_fn(&def, args, span, true)?;
        self.pending_stmts.append(&mut stmts);
        let Some(expr) = ret_expr else {
            return Err(ParseError::new(
                span,
                format!(
                    "`{} {fn_name}` did not produce a return expression",
                    def.kind.as_str()
                ),
            ));
        };
        Ok(Some(expr))
    }

    fn try_parse_inline_call_stmt(&mut self) -> Result<Option<Vec<ScalarStmt>>, ParseError> {
        let saved_pos = *self.cur.pos;
        let TokenKind::Ident(first) = self.cur.peek().kind.clone() else {
            return Ok(None);
        };
        let span = self.cur.peek().span;
        let fn_name = if self.cur.peek_at(1).kind == TokenKind::LParen {
            first
        } else if self.cur.peek_at(1).kind == TokenKind::Colon
            && self.cur.peek_at(2).kind == TokenKind::Colon
            && let TokenKind::Ident(ref member) = self.cur.peek_at(3).kind
            && self.cur.peek_at(4).kind == TokenKind::LParen
        {
            format!("{first}::{member}")
        } else {
            return Ok(None);
        };
        let Some(def) = self.v2_registry.lookup_fn(&fn_name).cloned() else {
            return Ok(None);
        };
        if def.kind == FnKind::Uniform {
            return Err(ParseError::new(
                span,
                format!(
                    "cannot call `uniform fn {fn_name}` inside `map` / `reduce_rows`; `uniform fn` is only valid at CTA-uniform level inside `block {{ ... }}`"
                ),
            ));
        }
        self.cur.bump();
        if fn_name.contains("::") {
            self.cur.bump_colon_colon()?;
            self.cur.bump();
        }
        self.cur.expect(&TokenKind::LParen)?;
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
        if !self.cur.at(&TokenKind::Semi) {
            *self.cur.pos = saved_pos;
            return Ok(None);
        }
        self.cur.bump();
        let (stmts, _) = self.inline_scalar_fn(&def, args, span, false)?;
        Ok(Some(stmts))
    }

    fn inline_scalar_fn(
        &mut self,
        def: &FnDef,
        args: Vec<ScalarExpr>,
        span: Span,
        expect_value: bool,
    ) -> Result<(Vec<ScalarStmt>, Option<ScalarExpr>), ParseError> {
        if self.inline_depth >= MAX_INLINE_DEPTH {
            return Err(ParseError::new(
                span,
                format!(
                    "inline expansion depth limit ({MAX_INLINE_DEPTH}) exceeded while inlining `{}`",
                    def.name
                ),
            ));
        }
        if args.len() != def.params.len() {
            return Err(ParseError::new(
                span,
                format!(
                    "`{} {}` expects {} argument(s), got {}",
                    def.kind.as_str(),
                    def.name,
                    def.params.len(),
                    args.len()
                ),
            ));
        }

        let inline_id = *self.inline_counter;
        *self.inline_counter += 1;
        let mut param_renames = BTreeMap::new();
        let mut preamble = Vec::new();

        for (param, arg_expr) in def.params.iter().zip(args) {
            match &param.ty {
                FnParamType::BufRef { .. }
                | FnParamType::FragRef { .. }
                | FnParamType::MutScalar(_) => {
                    let ScalarExpr::Var(actual_name) = arg_expr else {
                        return Err(ParseError::new(
                            span,
                            format!(
                                "by-reference parameter `{}` of `{}` requires a variable or buffer identifier",
                                param.name, def.name
                            ),
                        ));
                    };
                    param_renames.insert(param.name.clone(), actual_name);
                }
                FnParamType::Scalar(_) => {
                    let tmp_name = format!("__inl{inline_id}_{}", param.name);
                    preamble.push(ScalarStmt::Let {
                        name: tmp_name.clone(),
                        expr: arg_expr,
                    });
                    param_renames.insert(param.name.clone(), tmp_name);
                }
            }
        }

        let renamed_tokens = alpha_rename_fn_body_tokens(def, inline_id, &param_renames)?;
        let mut child_pos = 0usize;
        let mut child = ScalarParser {
            cur: TokenCursor::new(&renamed_tokens, &mut child_pos),
            v2_registry: self.v2_registry,
            pending_stmts: Vec::new(),
            inline_counter: self.inline_counter,
            inline_depth: self.inline_depth + 1,
        };

        child.cur.expect(&TokenKind::LBrace)?;
        let mut body_stmts = Vec::new();
        let mut ret_expr = None;
        while !child.cur.at(&TokenKind::RBrace) {
            if child.cur.at_ident("return") {
                child.cur.bump();
                if child.cur.at(&TokenKind::Semi) {
                    child.cur.bump();
                } else {
                    let e = child.parse_expr()?;
                    body_stmts.append(&mut child.pending_stmts);
                    child.cur.expect(&TokenKind::Semi)?;
                    ret_expr = Some(e);
                }
                break;
            }
            if expect_value && child.looks_like_tail_expr() {
                let e = child.parse_expr()?;
                body_stmts.append(&mut child.pending_stmts);
                if child.cur.at(&TokenKind::RBrace) {
                    ret_expr = Some(e);
                    break;
                }
                return Err(ParseError::new(
                    child.cur.peek().span,
                    "expected `}` after tail return expression in `fn` body",
                ));
            }
            child.parse_stmt_into(&mut body_stmts)?;
        }
        child.cur.expect(&TokenKind::RBrace)?;
        preamble.append(&mut body_stmts);
        Ok((preamble, ret_expr))
    }

    fn looks_like_tail_expr(&self) -> bool {
        match &self.cur.peek().kind {
            TokenKind::Int(_)
            | TokenKind::Float(_)
            | TokenKind::LParen
            | TokenKind::Minus
            | TokenKind::Bang => true,
            TokenKind::Ident(s) => {
                if s == "if" {
                    let mut k = 1usize;
                    let mut bdepth = 0usize;
                    let mut saw_else = false;
                    loop {
                        match &self.cur.peek_at(k).kind {
                            TokenKind::LBrace => bdepth += 1,
                            TokenKind::RBrace => {
                                if bdepth == 0 {
                                    return saw_else;
                                }
                                bdepth -= 1;
                            }
                            TokenKind::Semi if bdepth == 0 => return false,
                            TokenKind::Ident(kw) if bdepth == 0 && kw == "else" => saw_else = true,
                            TokenKind::Eof => return false,
                            _ => {}
                        }
                        k += 1;
                    }
                }
                if matches!(s.as_str(), "let" | "for" | "once" | "atomic_add" | "return") {
                    return false;
                }
                if self.cur.peek_at(1).kind == TokenKind::Eq {
                    return false;
                }
                let mut k = 0usize;
                let mut paren_depth = 0usize;
                let mut bracket_depth = 0usize;
                let mut brace_depth = 0usize;
                loop {
                    match self.cur.peek_at(k).kind {
                        TokenKind::LParen => paren_depth += 1,
                        TokenKind::RParen => paren_depth = paren_depth.saturating_sub(1),
                        TokenKind::LBracket => bracket_depth += 1,
                        TokenKind::RBracket => bracket_depth = bracket_depth.saturating_sub(1),
                        TokenKind::LBrace => brace_depth += 1,
                        TokenKind::RBrace => {
                            if paren_depth == 0 && bracket_depth == 0 && brace_depth == 0 {
                                return true;
                            }
                            brace_depth = brace_depth.saturating_sub(1);
                        }
                        TokenKind::Semi
                            if paren_depth == 0 && bracket_depth == 0 && brace_depth == 0 =>
                        {
                            return false;
                        }
                        TokenKind::Eof => return false,
                        _ => {}
                    }
                    k += 1;
                }
            }
            _ => false,
        }
    }
}

fn try_extract_scalar_ct_args(args: &[ScalarExpr]) -> Option<Vec<ComptimeValue>> {
    let mut out = Vec::with_capacity(args.len());
    for a in args {
        match a {
            ScalarExpr::Int(n) => out.push(ComptimeValue::Int(i64::try_from(*n).ok()?)),
            ScalarExpr::Bool(b) => out.push(ComptimeValue::Bool(*b)),
            _ => return None,
        }
    }
    Some(out)
}

fn comptime_val_to_scalar_expr(val: &ComptimeValue, span: Span) -> Result<ScalarExpr, ParseError> {
    match val {
        ComptimeValue::Int(n) => {
            if *n < 0 {
                Ok(ScalarExpr::Unary {
                    op: ScalarUnaryOp::Neg,
                    expr: Box::new(ScalarExpr::Int(n.unsigned_abs())),
                })
            } else {
                Ok(ScalarExpr::Int(n.cast_unsigned()))
            }
        }
        ComptimeValue::Bool(b) => Ok(ScalarExpr::Bool(*b)),
        other => Err(ParseError::new(
            span,
            format!(
                "comptime value `{}` cannot be lowered to a `ScalarKernel` expression",
                other.display_text()
            ),
        )),
    }
}

/// Parses `map <var> in 0..<bound> { <stmts> }` with `.lam` v2 function/codec visibility.
pub(super) fn parse_scalar_map_block_with_v2(
    tokens: &[Token],
    pos: &mut usize,
    v2_registry: &V2Registry,
) -> Result<(ScalarDomain, Vec<ScalarStmt>), ParseError> {
    let mut inline_counter = 0usize;
    let mut p = ScalarParser::new(tokens, pos, v2_registry, &mut inline_counter);
    let (var, _) = p.cur.expect_ident("map index variable")?;
    p.cur.expect_keyword("in")?;
    let bound = p.parse_zero_to_bound()?;
    let stmts = p.parse_block_stmts()?;
    Ok((ScalarDomain::Map { var, bound }, stmts))
}

/// Parses `reduce_rows ... { <stmts> }` with `.lam` v2 function/codec visibility.
pub(super) fn parse_scalar_reduce_rows_block_with_v2(
    tokens: &[Token],
    pos: &mut usize,
    v2_registry: &V2Registry,
) -> Result<(ScalarDomain, Vec<ScalarStmt>), ParseError> {
    let mut inline_counter = 0usize;
    let mut p = ScalarParser::new(tokens, pos, v2_registry, &mut inline_counter);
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
