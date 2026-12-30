//! Fuel-bounded pure compile-time evaluator for `.lam` v2 `comptime fn` definitions and
//! codec associated constants (`Codec::group_size`, `Codec::elems_per_word`, `Codec::storage`).

use std::collections::BTreeMap;

use super::{ExpansionRegistry, FnKind, FnParamType};
use crate::lang::{
    ParseError, Span,
    cursor::TokenCursor,
    generics::{ComptimeUnaryOp, ComptimeValue, assemble::CodecMember, is_valid_lam_dtype},
    lexer::TokenKind,
    parser::COMPTIME_FUNCTION_BATCH,
};

/// Maximum evaluation steps per top-level `comptime fn` invocation to prevent non-termination.
const MAX_COMPTIME_FUEL: usize = 10_000;

/// Maximum nested `comptime fn` call depth.
const MAX_CALL_DEPTH: usize = 64;

/// Evaluates a `comptime fn` call `fn_name(args...)` with fuel and recursion-depth bounds.
pub(crate) fn eval_comptime_fn_call(
    fn_name: &str,
    args: &[ComptimeValue],
    registry: &ExpansionRegistry<'_>,
    span: Span,
) -> Result<ComptimeValue, ParseError> {
    let mut fuel = MAX_COMPTIME_FUEL;
    eval_comptime_fn_inner(fn_name, args, registry, span, &mut fuel, 0)
}

/// Evaluates a codec associated constant (`Codec::storage`, `Codec::group_size`,
/// `Codec::elems_per_word`, `Codec::num_companions`).
pub(crate) fn eval_codec_assoc(
    codec_name: &str,
    member: &str,
    registry: &ExpansionRegistry<'_>,
    span: Span,
) -> Result<ComptimeValue, ParseError> {
    let Some(codec) = registry.items.lookup_codec(codec_name) else {
        return Err(ParseError::new(
            span,
            format!("unknown codec `{codec_name}` in `{codec_name}::{member}`"),
        ));
    };
    match registry.codec_member(member, span)? {
        Some(CodecMember::Storage) => Ok(ComptimeValue::Dtype(codec.storage.clone())),
        Some(CodecMember::GroupSize) => Ok(ComptimeValue::Int(i64::from(codec.group_size))),
        Some(CodecMember::ElemsPerWord) => Ok(ComptimeValue::Int(i64::from(codec.elems_per_word))),
        Some(CodecMember::NumCompanions) => Ok(ComptimeValue::Int(
            i64::try_from(codec.companions.len()).unwrap_or(i64::MAX),
        )),
        None => Err(ParseError::new(
            span,
            format!(
                "codec `{codec_name}` has no associated constant `{member}` (expected `storage`, `group_size`, `elems_per_word`, or `num_companions`)"
            ),
        )),
    }
}

/// Evaluates a constant integer expression (supporting arithmetic, bitwise, `comptime fn` calls,
/// and `Codec::const`) directly from a [`TokenCursor`], returning `u64`.
pub(in crate::lang) fn eval_const_u64_tokens(
    cur: &mut TokenCursor<'_>,
    registry: &ExpansionRegistry<'_>,
    what: &str,
) -> Result<u64, ParseError> {
    let span = cur.peek().span;
    let mut fuel = MAX_COMPTIME_FUEL;
    let mut eval = CtEval {
        registry,
        env: BTreeMap::new(),
        fuel: &mut fuel,
        depth: 0,
    };
    let val = eval.eval_expr(cur, true)?;
    match val {
        ComptimeValue::Int(n) => u64::try_from(n).map_err(|_| {
            ParseError::new(span, format!("{what} evaluated to negative value `{n}`"))
        }),
        other => Err(ParseError::new(
            span,
            format!(
                "expected compile-time integer for {what}, got `{}`",
                other.display_text()
            ),
        )),
    }
}

/// Evaluates a constant `u32` expression from `cur`.
pub(in crate::lang) fn eval_const_u32_tokens(
    cur: &mut TokenCursor<'_>,
    registry: &ExpansionRegistry<'_>,
    what: &str,
) -> Result<u32, ParseError> {
    let span = cur.peek().span;
    let n = eval_const_u64_tokens(cur, registry, what)?;
    u32::try_from(n).map_err(|_| ParseError::new(span, format!("{what} value `{n}` overflows u32")))
}

/// Evaluates a constant `usize` expression from `cur`.
pub(in crate::lang) fn eval_const_usize_tokens(
    cur: &mut TokenCursor<'_>,
    registry: &ExpansionRegistry<'_>,
    what: &str,
) -> Result<usize, ParseError> {
    let span = cur.peek().span;
    let n = eval_const_u64_tokens(cur, registry, what)?;
    usize::try_from(n)
        .map_err(|_| ParseError::new(span, format!("{what} value `{n}` overflows usize")))
}

fn eval_comptime_fn_inner(
    fn_name: &str,
    args: &[ComptimeValue],
    registry: &ExpansionRegistry<'_>,
    span: Span,
    fuel: &mut usize,
    depth: usize,
) -> Result<ComptimeValue, ParseError> {
    if depth >= MAX_CALL_DEPTH {
        return Err(ParseError::new(
            span,
            format!(
                "`comptime fn {fn_name}` exceeded maximum call depth ({MAX_CALL_DEPTH}); check for unbounded recursion"
            ),
        ));
    }
    let Some(def) = registry.items.lookup_fn(fn_name) else {
        return Err(ParseError::new(
            span,
            format!("unknown `comptime fn` `{fn_name}`"),
        ));
    };
    if def.kind != FnKind::Comptime {
        return Err(ParseError::new(
            span,
            format!(
                "`{fn_name}` is declared as `{}` and cannot be evaluated at compile time (expected `comptime fn`)",
                def.kind.as_str()
            ),
        ));
    }
    if args.len() != def.params.len() {
        return Err(ParseError::new(
            span,
            format!(
                "`comptime fn {fn_name}` expects {} argument(s), got {}",
                def.params.len(),
                args.len()
            ),
        ));
    }

    let mut env = BTreeMap::new();
    for (param, arg) in def.params.iter().zip(args.iter()) {
        let coerced = registry.coerce_ct_value(def, &param.ty, arg, span)?;
        env.insert(param.name.clone(), coerced);
    }

    let mut tokens = registry.tokenize(&def.body_source)?;
    let line_offset = def.body_start_line.saturating_sub(1);
    for t in &mut tokens {
        t.span.line += line_offset;
    }
    let mut pos = 0usize;
    let mut cur = TokenCursor::new(&tokens, &mut pos);
    let mut eval = CtEval {
        registry,
        env,
        fuel,
        depth: depth + 1,
    };
    let result = match eval.eval_block(&mut cur)? {
        BlockFlow::Return(v) | BlockFlow::Value(v) => v,
        BlockFlow::Unit => {
            return Err(ParseError::new(
                span,
                format!("`comptime fn {fn_name}` finished without returning a value"),
            ));
        }
    };
    if let Some(ret_ty) = &def.ret_type {
        registry.coerce_ct_value(def, &FnParamType::Scalar(ret_ty.clone()), &result, span)
    } else {
        Ok(result)
    }
}

enum BlockFlow {
    Unit,
    Value(ComptimeValue),
    Return(ComptimeValue),
}

struct CtEval<'a> {
    registry: &'a ExpansionRegistry<'a>,
    env: BTreeMap<String, ComptimeValue>,
    fuel: &'a mut usize,
    depth: usize,
}

impl CtEval<'_> {
    fn tick(&mut self, span: Span) -> Result<(), ParseError> {
        if *self.fuel == 0 {
            return Err(ParseError::new(
                span,
                format!(
                    "compile-time evaluation exceeded fuel limit ({MAX_COMPTIME_FUEL} steps); check for infinite loop"
                ),
            ));
        }
        *self.fuel -= 1;
        Ok(())
    }

    fn eval_block(&mut self, cur: &mut TokenCursor<'_>) -> Result<BlockFlow, ParseError> {
        cur.expect(&TokenKind::LBrace)?;
        let mut last = BlockFlow::Unit;
        while !cur.at(&TokenKind::RBrace) {
            let span = cur.peek().span;
            self.tick(span)?;

            if cur.at_ident("let") {
                cur.bump();
                if cur.at_ident("mut") {
                    cur.bump();
                }
                let (name, _) = cur.expect_ident("local variable name")?;
                if cur.at(&TokenKind::Colon) {
                    cur.bump();
                    let _ = cur.expect_ident("local variable type")?;
                }
                cur.expect(&TokenKind::Eq)?;
                let val = self.eval_expr(cur, false)?;
                cur.expect(&TokenKind::Semi)?;
                self.env.insert(name, val);
                last = BlockFlow::Unit;
                continue;
            }

            if cur.at_ident("return") {
                cur.bump();
                let val = self.eval_expr(cur, false)?;
                cur.expect(&TokenKind::Semi)?;
                // Skip remaining tokens up to closing brace of this block.
                Self::skip_to_matching_rbrace(cur)?;
                return Ok(BlockFlow::Return(val));
            }

            if cur.at_ident("while") {
                self.eval_while(cur)?;
                last = BlockFlow::Unit;
                continue;
            }

            if cur.at_ident("for") {
                if let Some(ret) = self.eval_for(cur)? {
                    Self::skip_to_matching_rbrace(cur)?;
                    return Ok(BlockFlow::Return(ret));
                }
                last = BlockFlow::Unit;
                continue;
            }

            if cur.at_ident("if") {
                let flow = self.eval_if(cur)?;
                match flow {
                    BlockFlow::Return(v) => {
                        Self::skip_to_matching_rbrace(cur)?;
                        return Ok(BlockFlow::Return(v));
                    }
                    other => {
                        if cur.at(&TokenKind::Semi) {
                            cur.bump();
                            last = BlockFlow::Unit;
                        } else {
                            last = other;
                        }
                    }
                }
                continue;
            }

            // Assignment `x = expr;`
            if matches!(cur.peek().kind, TokenKind::Ident(_))
                && cur.peek_next().kind == TokenKind::Eq
            {
                let (name, nspan) = cur.expect_ident("variable name")?;
                cur.bump(); // `=`
                let val = self.eval_expr(cur, false)?;
                cur.expect(&TokenKind::Semi)?;
                if !self.env.contains_key(&name) {
                    return Err(ParseError::new(
                        nspan,
                        format!("assignment to undeclared comptime variable `{name}`"),
                    ));
                }
                self.env.insert(name, val);
                last = BlockFlow::Unit;
                continue;
            }

            // Expression statement or trailing value expression
            let val = self.eval_expr(cur, false)?;
            if cur.at(&TokenKind::Semi) {
                cur.bump();
                last = BlockFlow::Unit;
            } else {
                last = BlockFlow::Value(val);
            }
        }
        cur.expect(&TokenKind::RBrace)?;
        Ok(last)
    }

    fn skip_to_matching_rbrace(cur: &mut TokenCursor<'_>) -> Result<(), ParseError> {
        let mut depth = 1usize;
        while depth > 0 {
            let t = cur.peek().clone();
            match t.kind {
                TokenKind::LBrace => {
                    depth += 1;
                    cur.bump();
                }
                TokenKind::RBrace => {
                    depth -= 1;
                    if depth == 0 {
                        cur.bump();
                        break;
                    }
                    cur.bump();
                }
                TokenKind::Eof => {
                    return Err(ParseError::new(t.span, "unterminated `{` in comptime fn"));
                }
                _ => {
                    cur.bump();
                }
            }
        }
        Ok(())
    }

    fn skip_balanced_block(cur: &mut TokenCursor<'_>) -> Result<(), ParseError> {
        let open_span = cur.expect(&TokenKind::LBrace)?;
        let mut depth = 1usize;
        while depth > 0 {
            let t = cur.bump();
            match t.kind {
                TokenKind::LBrace => depth += 1,
                TokenKind::RBrace => depth -= 1,
                TokenKind::Eof => {
                    return Err(ParseError::new(
                        open_span,
                        "unterminated `{` in comptime fn",
                    ));
                }
                _ => {}
            }
        }
        Ok(())
    }

    fn eval_if(&mut self, cur: &mut TokenCursor<'_>) -> Result<BlockFlow, ParseError> {
        cur.expect_keyword("if")?;
        let cspan = cur.peek().span;
        let cond = match self.eval_expr(cur, false)? {
            ComptimeValue::Bool(b) => b,
            other => {
                return Err(ParseError::new(
                    cspan,
                    format!(
                        "expected `bool` in comptime `if`, found `{}`",
                        other.display_text()
                    ),
                ));
            }
        };
        let flow = if cond {
            self.eval_block(cur)?
        } else {
            Self::skip_balanced_block(cur)?;
            BlockFlow::Unit
        };
        if cur.at_ident("else") {
            cur.bump();
            if cur.at_ident("if") {
                if cond {
                    Self::skip_if_chain(cur)?;
                } else {
                    return self.eval_if(cur);
                }
            } else if cond {
                Self::skip_balanced_block(cur)?;
            } else {
                return self.eval_block(cur);
            }
        }
        Ok(flow)
    }

    fn skip_if_chain(cur: &mut TokenCursor<'_>) -> Result<(), ParseError> {
        cur.expect_keyword("if")?;
        while !cur.at(&TokenKind::LBrace) && cur.peek().kind != TokenKind::Eof {
            cur.bump();
        }
        Self::skip_balanced_block(cur)?;
        if cur.at_ident("else") {
            cur.bump();
            if cur.at_ident("if") {
                Self::skip_if_chain(cur)?;
            } else {
                Self::skip_balanced_block(cur)?;
            }
        }
        Ok(())
    }

    fn eval_while(&mut self, cur: &mut TokenCursor<'_>) -> Result<(), ParseError> {
        let wspan = cur.expect_keyword("while")?;
        let cond_pos = *cur.pos;
        loop {
            self.tick(wspan)?;
            *cur.pos = cond_pos;
            let cond = match self.eval_expr(cur, false)? {
                ComptimeValue::Bool(b) => b,
                other => {
                    return Err(ParseError::new(
                        wspan,
                        format!(
                            "expected `bool` in comptime `while`, found `{}`",
                            other.display_text()
                        ),
                    ));
                }
            };
            if !cond {
                Self::skip_balanced_block(cur)?;
                break;
            }
            if let BlockFlow::Return(_) = self.eval_block(cur)? {
                return Err(ParseError::new(
                    wspan,
                    "`return` inside `comptime fn` `while` loop is not supported; assign to a `let mut` variable",
                ));
            }
        }
        Ok(())
    }

    fn eval_for(&mut self, cur: &mut TokenCursor<'_>) -> Result<Option<ComptimeValue>, ParseError> {
        let fspan = cur.expect_keyword("for")?;
        let (var, _) = cur.expect_ident("loop variable")?;
        cur.expect_keyword("in")?;
        let start = self.eval_int(cur, false)?;
        cur.expect(&TokenKind::Dot)?;
        cur.expect(&TokenKind::Dot)?;
        let inclusive = if cur.at(&TokenKind::Eq) {
            cur.bump();
            true
        } else {
            false
        };
        let end = self.eval_int(cur, false)?;
        let body_pos = *cur.pos;
        let saved = self.env.get(&var).cloned();
        let mut first = start;
        let result = 'batches: loop {
            let values = self
                .registry
                .range_values(first, end, inclusive, true, fspan)?;
            if values.is_empty() {
                if *cur.pos == body_pos {
                    Self::skip_balanced_block(cur)?;
                }
                break None;
            }
            for &idx in &values {
                self.tick(fspan)?;
                self.env.insert(var.clone(), ComptimeValue::Int(idx));
                *cur.pos = body_pos;
                if let BlockFlow::Return(v) = self.eval_block(cur)? {
                    break 'batches Some(v);
                }
            }
            if values.len() < COMPTIME_FUNCTION_BATCH {
                break None;
            }
            // Inclusive ranges may reach i64::MAX. Do not form end + 1.
            let Some(next) = values.last().and_then(|n| n.checked_add(1)) else {
                break None;
            };
            if next <= first {
                return Err(ParseError::new(fspan, "invalid generic expansion decision"));
            }
            first = next;
        };
        if let Some(prev) = saved {
            self.env.insert(var, prev);
        } else {
            self.env.remove(&var);
        }
        Ok(result)
    }

    fn eval_int(&mut self, cur: &mut TokenCursor<'_>, stop_at_gt: bool) -> Result<i64, ParseError> {
        let sp = cur.peek().span;
        match self.eval_expr(cur, stop_at_gt)? {
            ComptimeValue::Int(n) => Ok(n),
            other => Err(ParseError::new(
                sp,
                format!(
                    "expected comptime integer, found `{}`",
                    other.display_text()
                ),
            )),
        }
    }

    fn eval_expr(
        &mut self,
        cur: &mut TokenCursor<'_>,
        stop_at_gt: bool,
    ) -> Result<ComptimeValue, ParseError> {
        if cur.at_ident("if") {
            let sp = cur.peek().span;
            return match self.eval_if(cur)? {
                BlockFlow::Value(v) | BlockFlow::Return(v) => Ok(v),
                BlockFlow::Unit => Err(ParseError::new(
                    sp,
                    "`if` expression in `comptime fn` must yield a value in both branches",
                )),
            };
        }
        self.eval_binary(cur, 1, stop_at_gt)
    }

    fn eval_binary(
        &mut self,
        cur: &mut TokenCursor<'_>,
        min_prec: u8,
        stop_at_gt: bool,
    ) -> Result<ComptimeValue, ParseError> {
        let mut lhs = self.eval_unary(cur)?;
        loop {
            let span = cur.peek().span;
            let (op, prec, width) = match cur.peek().kind {
                TokenKind::OrOr => (ConstantOp::Or, 1, 1),
                TokenKind::AndAnd => (ConstantOp::And, 2, 1),
                TokenKind::EqEq => (ConstantOp::Eq, 3, 1),
                TokenKind::BangEq => (ConstantOp::Ne, 3, 1),
                TokenKind::Le => (ConstantOp::Le, 3, 1),
                TokenKind::Ge => (ConstantOp::Ge, 3, 1),
                TokenKind::Lt if cur.at_adjacent_shift(&TokenKind::Lt) => (ConstantOp::Shl, 7, 2),
                TokenKind::Gt if !stop_at_gt && cur.at_adjacent_shift(&TokenKind::Gt) => {
                    (ConstantOp::Shr, 7, 2)
                }
                TokenKind::Lt => (ConstantOp::Lt, 3, 1),
                TokenKind::Gt if !stop_at_gt => (ConstantOp::Gt, 3, 1),
                TokenKind::Pipe => (ConstantOp::BitOr, 4, 1),
                TokenKind::Caret => (ConstantOp::BitXor, 5, 1),
                TokenKind::Amp => (ConstantOp::BitAnd, 6, 1),
                TokenKind::Plus => (ConstantOp::Add, 8, 1),
                TokenKind::Minus => (ConstantOp::Sub, 8, 1),
                TokenKind::Star => (ConstantOp::Mul, 9, 1),
                TokenKind::Slash => (ConstantOp::Div, 9, 1),
                TokenKind::Percent => (ConstantOp::Rem, 9, 1),
                _ => break,
            };
            if prec < min_prec {
                break;
            }
            for _ in 0..width {
                cur.bump();
            }
            let rhs = self.eval_binary(cur, prec + 1, stop_at_gt)?;
            lhs = apply_bin(self.registry.constant_evaluator, op, &lhs, &rhs, span)?;
        }
        Ok(lhs)
    }

    fn eval_unary(&mut self, cur: &mut TokenCursor<'_>) -> Result<ComptimeValue, ParseError> {
        let op = match cur.peek().kind {
            TokenKind::Minus => ComptimeUnaryOp::Neg,
            TokenKind::Bang => ComptimeUnaryOp::Not,
            _ => return self.eval_primary(cur),
        };
        let span = cur.bump().span;
        let operand = self.eval_unary(cur)?;
        self.registry.eval_unary_value(op, &operand, span)
    }

    #[expect(
        clippy::too_many_lines,
        reason = "Evaluates literals, hex ints, parenthesized exprs, codec paths, builtin calls, and comptime fn calls."
    )]
    fn eval_primary(&mut self, cur: &mut TokenCursor<'_>) -> Result<ComptimeValue, ParseError> {
        let tok = cur.peek().clone();
        self.tick(tok.span)?;
        match tok.kind {
            TokenKind::Int(n) => {
                cur.bump();
                // Support optional hex `0x...` or integer suffix (`u`, `u32`, `i32`, ...).
                if n == 0
                    && let TokenKind::Ident(ref suf) = cur.peek().kind
                    && cur.peek().span.line == tok.span.line
                    && cur.peek().span.col == tok.span.col + 1
                    && (suf.starts_with('x') || suf.starts_with('X'))
                {
                    let TokenKind::Ident(hex) = cur.bump().kind else {
                        unreachable!();
                    };
                    let trimmed = hex[1..]
                        .trim_end_matches(['u', 'U', 'i', 'I'])
                        .trim_end_matches("32")
                        .trim_end_matches("64");
                    let clean: String = trimmed.chars().filter(|&c| c != '_').collect();
                    let v = u64::from_str_radix(&clean, 16).map_err(|_| {
                        ParseError::new(tok.span, format!("invalid hex literal `0x{}`", &hex[1..]))
                    })?;
                    return Ok(ComptimeValue::Int(i64::try_from(v).map_err(|_| {
                        ParseError::new(tok.span, format!("hex literal `0x{clean}` overflows i64"))
                    })?));
                }
                if let TokenKind::Ident(ref suf) = cur.peek().kind
                    && cur.peek().span.line == tok.span.line
                    && matches!(suf.as_str(), "u" | "u32" | "u64" | "i" | "i32" | "i64")
                {
                    cur.bump();
                }
                let v = i64::try_from(n).map_err(|_| {
                    ParseError::new(tok.span, format!("comptime integer `{n}` overflows i64"))
                })?;
                Ok(ComptimeValue::Int(v))
            }
            TokenKind::String(s) => {
                cur.bump();
                Ok(ComptimeValue::Str(s))
            }
            TokenKind::LParen => {
                cur.bump();
                let v = self.eval_expr(cur, false)?;
                cur.expect(&TokenKind::RParen)?;
                Ok(v)
            }
            TokenKind::Ident(s) if s == "true" => {
                cur.bump();
                Ok(ComptimeValue::Bool(true))
            }
            TokenKind::Ident(s) if s == "false" => {
                cur.bump();
                Ok(ComptimeValue::Bool(false))
            }
            TokenKind::Ident(name) => {
                cur.bump();
                // Qualified `Codec::member` or `Codec::method(...)`
                if cur.at_colon_colon() {
                    cur.bump_colon_colon()?;
                    let (member, mspan) = cur.expect_ident("associated member name")?;
                    if cur.at(&TokenKind::LParen) {
                        let args = self.parse_call_args(cur)?;
                        let qname = format!("{name}::{member}");
                        return eval_comptime_fn_inner(
                            &qname,
                            &args,
                            self.registry,
                            mspan,
                            self.fuel,
                            self.depth,
                        );
                    }
                    return eval_codec_assoc(&name, &member, self.registry, mspan);
                }
                if cur.at(&TokenKind::LParen) {
                    let args = self.parse_call_args(cur)?;
                    // Built-in comptime helper intrinsics
                    if let Some(val) = self.registry.eval_builtin(&name, &args, tok.span)? {
                        return Ok(val);
                    }
                    return eval_comptime_fn_inner(
                        &name,
                        &args,
                        self.registry,
                        tok.span,
                        self.fuel,
                        self.depth,
                    );
                }
                if let Some(v) = self.env.get(&name) {
                    Ok(v.clone())
                } else if is_valid_lam_dtype(&name) {
                    Ok(ComptimeValue::Dtype(name))
                } else {
                    Err(ParseError::new(
                        tok.span,
                        format!("undeclared comptime identifier `{name}`"),
                    ))
                }
            }
            other => Err(ParseError::new(
                tok.span,
                format!("expected comptime expression, found {}", other.describe()),
            )),
        }
    }

    fn parse_call_args(
        &mut self,
        cur: &mut TokenCursor<'_>,
    ) -> Result<Vec<ComptimeValue>, ParseError> {
        cur.expect(&TokenKind::LParen)?;
        let mut args = Vec::new();
        while !cur.at(&TokenKind::RParen) {
            args.push(self.eval_expr(cur, false)?);
            if cur.at(&TokenKind::Comma) {
                cur.bump();
            } else {
                break;
            }
        }
        cur.expect(&TokenKind::RParen)?;
        Ok(args)
    }
}

/// Binary operation in a compile-time function or constant token expression.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConstantOp {
    /// Integer addition or string concatenation.
    Add,
    /// Integer subtraction.
    Sub,
    /// Integer multiplication.
    Mul,
    /// Signed integer division.
    Div,
    /// Signed integer remainder.
    Rem,
    /// Bitwise AND.
    BitAnd,
    /// Bitwise OR.
    BitOr,
    /// Bitwise exclusive OR.
    BitXor,
    /// Left shift.
    Shl,
    /// Arithmetic right shift.
    Shr,
    /// Equality of tagged values.
    Eq,
    /// Inequality of tagged values.
    Ne,
    /// Less than.
    Lt,
    /// Less than or equal.
    Le,
    /// Greater than.
    Gt,
    /// Greater than or equal.
    Ge,
    /// Logical AND.
    And,
    /// Logical OR.
    Or,
}

/// Result or source-level error for a compile-time operation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ConstantDecision {
    /// The computed value.
    Value(ComptimeValue),
    /// Division with a zero divisor.
    DivisionByZero,
    /// Remainder with a zero divisor.
    RemainderByZero,
    /// Shift count outside the unsigned 32-bit range.
    InvalidShift,
    /// The operand types do not support this operation.
    Incompatible,
}

/// Compute a binary result from two fully evaluated compile-time operands.
pub type ConstantEvaluator<'a> =
    dyn Fn(ConstantOp, &ComptimeValue, &ComptimeValue) -> Result<ConstantDecision, ParseError> + 'a;

fn apply_bin(
    evaluator: Option<&ConstantEvaluator<'_>>,
    op: ConstantOp,
    lhs: &ComptimeValue,
    rhs: &ComptimeValue,
    span: Span,
) -> Result<ComptimeValue, ParseError> {
    use ConstantDecision as D;
    let decision = match evaluator {
        Some(evaluate) => evaluate(op, lhs, rhs)?,
        None => evaluate_binary(op, lhs, rhs),
    };
    let message = match decision {
        D::Value(value) => return Ok(value),
        D::DivisionByZero => "comptime division by zero".to_owned(),
        D::RemainderByZero => "comptime remainder by zero".to_owned(),
        D::InvalidShift => format!("invalid negative shift amount `{}`", rhs.display_text()),
        D::Incompatible => format!(
            "incompatible operands `{}` and `{}` in comptime binary expression",
            lhs.display_text(),
            rhs.display_text()
        ),
    };
    Err(ParseError::new(span, message))
}

fn evaluate_binary(op: ConstantOp, lhs: &ComptimeValue, rhs: &ComptimeValue) -> ConstantDecision {
    use ComptimeValue::{Bool, Int, Str};
    use ConstantDecision as D;
    use ConstantOp as Op;
    D::Value(match (op, lhs, rhs) {
        (Op::Add, Int(a), Int(b)) => Int(a.wrapping_add(*b)),
        (Op::Add, Str(a), Str(b)) => Str(format!("{a}{b}")),
        (Op::Sub, Int(a), Int(b)) => Int(a.wrapping_sub(*b)),
        (Op::Mul, Int(a), Int(b)) => Int(a.wrapping_mul(*b)),
        (Op::Div, Int(_), Int(0)) => return D::DivisionByZero,
        (Op::Div, Int(a), Int(b)) => Int(a.wrapping_div(*b)),
        (Op::Rem, Int(_), Int(0)) => return D::RemainderByZero,
        (Op::Rem, Int(a), Int(b)) => Int(a.wrapping_rem(*b)),
        (Op::BitAnd, Int(a), Int(b)) => Int(a & b),
        (Op::BitOr, Int(a), Int(b)) => Int(a | b),
        (Op::BitXor, Int(a), Int(b)) => Int(a ^ b),
        (Op::Shl | Op::Shr, Int(a), Int(b)) => {
            let Ok(sh) = u32::try_from(*b) else {
                return D::InvalidShift;
            };
            Int(if op == Op::Shl {
                a.wrapping_shl(sh)
            } else {
                a.wrapping_shr(sh)
            })
        }
        (Op::Lt, Int(a), Int(b)) => Bool(a < b),
        (Op::Le, Int(a), Int(b)) => Bool(a <= b),
        (Op::Gt, Int(a), Int(b)) => Bool(a > b),
        (Op::Ge, Int(a), Int(b)) => Bool(a >= b),
        (Op::And, Bool(a), Bool(b)) => Bool(*a && *b),
        (Op::Or, Bool(a), Bool(b)) => Bool(*a || *b),
        (Op::Eq, a, b) => Bool(a == b),
        (Op::Ne, a, b) => Bool(a != b),
        _ => return D::Incompatible,
    })
}
