//! Fuel-bounded pure compile-time evaluator for `.lam` v2 `comptime fn` definitions and
//! codec associated constants (`Codec::group_size`, `Codec::elems_per_word`, `Codec::storage`).

use std::collections::BTreeMap;

use super::{FnDef, FnKind, FnParamType, V2Registry};
use crate::lang::{
    ParseError, Span,
    cursor::TokenCursor,
    generics::{ComptimeValue, is_valid_lam_dtype},
    lexer::{TokenKind, tokenize},
};

/// Maximum evaluation steps per top-level `comptime fn` invocation to prevent non-termination.
const MAX_COMPTIME_FUEL: usize = 10_000;

/// Maximum nested `comptime fn` call depth.
const MAX_CALL_DEPTH: usize = 64;

/// Evaluates a `comptime fn` call `fn_name(args...)` with fuel and recursion-depth bounds.
pub(crate) fn eval_comptime_fn_call(
    fn_name: &str,
    args: &[ComptimeValue],
    registry: &V2Registry,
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
    registry: &V2Registry,
    span: Span,
) -> Result<ComptimeValue, ParseError> {
    let Some(codec) = registry.lookup_codec(codec_name) else {
        return Err(ParseError::new(
            span,
            format!("unknown codec `{codec_name}` in `{codec_name}::{member}`"),
        ));
    };
    match member {
        "storage" => Ok(ComptimeValue::Dtype(codec.storage.clone())),
        "group_size" => Ok(ComptimeValue::Int(i64::from(codec.group_size))),
        "elems_per_word" => Ok(ComptimeValue::Int(i64::from(codec.elems_per_word))),
        "num_companions" => Ok(ComptimeValue::Int(
            i64::try_from(codec.companions.len()).unwrap_or(i64::MAX),
        )),
        other => Err(ParseError::new(
            span,
            format!(
                "codec `{codec_name}` has no associated constant `{other}` (expected `storage`, `group_size`, `elems_per_word`, or `num_companions`)"
            ),
        )),
    }
}

/// Evaluates a constant integer expression (supporting arithmetic, bitwise, `comptime fn` calls,
/// and `Codec::const`) directly from a [`TokenCursor`], returning `u64`.
pub(in crate::lang) fn eval_const_u64_tokens(
    cur: &mut TokenCursor<'_>,
    registry: &V2Registry,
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
    registry: &V2Registry,
    what: &str,
) -> Result<u32, ParseError> {
    let span = cur.peek().span;
    let n = eval_const_u64_tokens(cur, registry, what)?;
    u32::try_from(n).map_err(|_| ParseError::new(span, format!("{what} value `{n}` overflows u32")))
}

/// Evaluates a constant `usize` expression from `cur`.
pub(in crate::lang) fn eval_const_usize_tokens(
    cur: &mut TokenCursor<'_>,
    registry: &V2Registry,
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
    registry: &V2Registry,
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
    let Some(def) = registry.lookup_fn(fn_name) else {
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
        let coerced = coerce_ct_value(def, &param.ty, arg.clone(), span)?;
        env.insert(param.name.clone(), coerced);
    }

    let mut tokens = tokenize(&def.body_source)?;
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
        coerce_ct_value(def, &FnParamType::Scalar(ret_ty.clone()), result, span)
    } else {
        Ok(result)
    }
}

fn coerce_ct_value(
    def: &FnDef,
    ty: &FnParamType,
    val: ComptimeValue,
    span: Span,
) -> Result<ComptimeValue, ParseError> {
    let FnParamType::Scalar(tname) = ty else {
        return Err(ParseError::new(
            span,
            format!(
                "`comptime fn {}` does not support reference types",
                def.name
            ),
        ));
    };
    match (tname.as_str(), val) {
        ("u32", ComptimeValue::Int(n)) => {
            if u32::try_from(n).is_err() {
                return Err(ParseError::new(
                    span,
                    format!(
                        "`comptime fn {}` value `{n}` out of range for `u32`",
                        def.name
                    ),
                ));
            }
            Ok(ComptimeValue::Int(n))
        }
        ("i32", ComptimeValue::Int(n)) => {
            if i32::try_from(n).is_err() {
                return Err(ParseError::new(
                    span,
                    format!(
                        "`comptime fn {}` value `{n}` out of range for `i32`",
                        def.name
                    ),
                ));
            }
            Ok(ComptimeValue::Int(n))
        }
        ("u64" | "i64" | "u16" | "i16" | "u8" | "i8", ComptimeValue::Int(n)) => {
            Ok(ComptimeValue::Int(n))
        }
        ("bool", ComptimeValue::Bool(b)) => Ok(ComptimeValue::Bool(b)),
        ("str", ComptimeValue::Str(s)) => Ok(ComptimeValue::Str(s)),
        ("dtype", ComptimeValue::Dtype(d)) => Ok(ComptimeValue::Dtype(d)),
        ("dtype", ComptimeValue::Ident(d)) if is_valid_lam_dtype(&d) => Ok(ComptimeValue::Dtype(d)),
        ("ident", ComptimeValue::Ident(s) | ComptimeValue::Dtype(s)) => Ok(ComptimeValue::Ident(s)),
        (expected, other) => Err(ParseError::new(
            span,
            format!(
                "`comptime fn {}` expected `{expected}`, found `{}`",
                def.name,
                other.display_text()
            ),
        )),
    }
}

enum BlockFlow {
    Unit,
    Value(ComptimeValue),
    Return(ComptimeValue),
}

struct CtEval<'a> {
    registry: &'a V2Registry,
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
        let end_val = if inclusive {
            end.saturating_add(1)
        } else {
            end
        };
        if start >= end_val {
            Self::skip_balanced_block(cur)?;
            return Ok(None);
        }
        let saved = self.env.get(&var).cloned();
        let mut after_pos = body_pos;
        for idx in start..end_val {
            self.tick(fspan)?;
            self.env.insert(var.clone(), ComptimeValue::Int(idx));
            *cur.pos = body_pos;
            if let BlockFlow::Return(v) = self.eval_block(cur)? {
                if let Some(prev) = saved {
                    self.env.insert(var, prev);
                } else {
                    self.env.remove(&var);
                }
                return Ok(Some(v));
            }
            after_pos = *cur.pos;
        }
        *cur.pos = after_pos;
        if let Some(prev) = saved {
            self.env.insert(var, prev);
        } else {
            self.env.remove(&var);
        }
        Ok(None)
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
                TokenKind::OrOr => (CtBinOp::Or, 1, 1),
                TokenKind::AndAnd => (CtBinOp::And, 2, 1),
                TokenKind::EqEq => (CtBinOp::Eq, 3, 1),
                TokenKind::BangEq => (CtBinOp::Ne, 3, 1),
                TokenKind::Le => (CtBinOp::Le, 3, 1),
                TokenKind::Ge => (CtBinOp::Ge, 3, 1),
                TokenKind::Lt if cur.at_adjacent_shift(&TokenKind::Lt) => (CtBinOp::Shl, 7, 2),
                TokenKind::Gt if !stop_at_gt && cur.at_adjacent_shift(&TokenKind::Gt) => {
                    (CtBinOp::Shr, 7, 2)
                }
                TokenKind::Lt => (CtBinOp::Lt, 3, 1),
                TokenKind::Gt if !stop_at_gt => (CtBinOp::Gt, 3, 1),
                TokenKind::Pipe => (CtBinOp::BitOr, 4, 1),
                TokenKind::Caret => (CtBinOp::BitXor, 5, 1),
                TokenKind::Amp => (CtBinOp::BitAnd, 6, 1),
                TokenKind::Plus => (CtBinOp::Add, 8, 1),
                TokenKind::Minus => (CtBinOp::Sub, 8, 1),
                TokenKind::Star => (CtBinOp::Mul, 9, 1),
                TokenKind::Slash => (CtBinOp::Div, 9, 1),
                TokenKind::Percent => (CtBinOp::Rem, 9, 1),
                _ => break,
            };
            if prec < min_prec {
                break;
            }
            for _ in 0..width {
                cur.bump();
            }
            let rhs = self.eval_binary(cur, prec + 1, stop_at_gt)?;
            lhs = apply_bin(op, lhs, rhs, span)?;
        }
        Ok(lhs)
    }

    fn eval_unary(&mut self, cur: &mut TokenCursor<'_>) -> Result<ComptimeValue, ParseError> {
        if cur.at(&TokenKind::Minus) {
            let sp = cur.bump().span;
            match self.eval_unary(cur)? {
                ComptimeValue::Int(n) => Ok(ComptimeValue::Int(n.wrapping_neg())),
                other => Err(ParseError::new(
                    sp,
                    format!(
                        "unary `-` requires integer operand, found `{}`",
                        other.display_text()
                    ),
                )),
            }
        } else if cur.at(&TokenKind::Bang) {
            let sp = cur.bump().span;
            match self.eval_unary(cur)? {
                ComptimeValue::Bool(b) => Ok(ComptimeValue::Bool(!b)),
                other => Err(ParseError::new(
                    sp,
                    format!(
                        "unary `!` requires bool operand, found `{}`",
                        other.display_text()
                    ),
                )),
            }
        } else {
            self.eval_primary(cur)
        }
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
                    if let Some(val) = eval_builtin_comptime_call(&name, &args, tok.span)? {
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

fn eval_builtin_comptime_call(
    name: &str,
    args: &[ComptimeValue],
    span: Span,
) -> Result<Option<ComptimeValue>, ParseError> {
    match name {
        "u32" | "i32" | "i64" | "u64" => {
            if args.len() != 1 {
                return Err(ParseError::new(
                    span,
                    format!("`{name}(...)` expects 1 argument, got {}", args.len()),
                ));
            }
            match &args[0] {
                ComptimeValue::Int(n) => Ok(Some(ComptimeValue::Int(*n))),
                ComptimeValue::Bool(b) => Ok(Some(ComptimeValue::Int(i64::from(*b)))),
                other => Err(ParseError::new(
                    span,
                    format!("cannot cast `{}` to `{name}`", other.display_text()),
                )),
            }
        }
        "min" | "max" => {
            if args.len() != 2 {
                return Err(ParseError::new(
                    span,
                    format!("`{name}(a, b)` expects 2 arguments, got {}", args.len()),
                ));
            }
            if let (ComptimeValue::Int(a), ComptimeValue::Int(b)) = (&args[0], &args[1]) {
                let res = if name == "min" {
                    (*a).min(*b)
                } else {
                    (*a).max(*b)
                };
                Ok(Some(ComptimeValue::Int(res)))
            } else {
                Err(ParseError::new(
                    span,
                    format!("`{name}` requires integer arguments"),
                ))
            }
        }
        _ => Ok(None),
    }
}

#[derive(Clone, Copy)]
enum CtBinOp {
    Add,
    Sub,
    Mul,
    Div,
    Rem,
    BitAnd,
    BitOr,
    BitXor,
    Shl,
    Shr,
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    And,
    Or,
}

fn apply_bin(
    op: CtBinOp,
    lhs: ComptimeValue,
    rhs: ComptimeValue,
    span: Span,
) -> Result<ComptimeValue, ParseError> {
    match (op, lhs, rhs) {
        (CtBinOp::Add, ComptimeValue::Int(a), ComptimeValue::Int(b)) => {
            Ok(ComptimeValue::Int(a.wrapping_add(b)))
        }
        (CtBinOp::Add, ComptimeValue::Str(a), ComptimeValue::Str(b)) => {
            Ok(ComptimeValue::Str(format!("{a}{b}")))
        }
        (CtBinOp::Sub, ComptimeValue::Int(a), ComptimeValue::Int(b)) => {
            Ok(ComptimeValue::Int(a.wrapping_sub(b)))
        }
        (CtBinOp::Mul, ComptimeValue::Int(a), ComptimeValue::Int(b)) => {
            Ok(ComptimeValue::Int(a.wrapping_mul(b)))
        }
        (CtBinOp::Div, ComptimeValue::Int(a), ComptimeValue::Int(b)) => {
            if b == 0 {
                return Err(ParseError::new(span, "comptime division by zero"));
            }
            Ok(ComptimeValue::Int(a / b))
        }
        (CtBinOp::Rem, ComptimeValue::Int(a), ComptimeValue::Int(b)) => {
            if b == 0 {
                return Err(ParseError::new(span, "comptime remainder by zero"));
            }
            Ok(ComptimeValue::Int(a % b))
        }
        (CtBinOp::BitAnd, ComptimeValue::Int(a), ComptimeValue::Int(b)) => {
            Ok(ComptimeValue::Int(a & b))
        }
        (CtBinOp::BitOr, ComptimeValue::Int(a), ComptimeValue::Int(b)) => {
            Ok(ComptimeValue::Int(a | b))
        }
        (CtBinOp::BitXor, ComptimeValue::Int(a), ComptimeValue::Int(b)) => {
            Ok(ComptimeValue::Int(a ^ b))
        }
        (CtBinOp::Shl, ComptimeValue::Int(a), ComptimeValue::Int(b)) => {
            let sh = u32::try_from(b).map_err(|_| {
                ParseError::new(span, format!("invalid negative shift amount `{b}`"))
            })?;
            Ok(ComptimeValue::Int(a.wrapping_shl(sh)))
        }
        (CtBinOp::Shr, ComptimeValue::Int(a), ComptimeValue::Int(b)) => {
            let sh = u32::try_from(b).map_err(|_| {
                ParseError::new(span, format!("invalid negative shift amount `{b}`"))
            })?;
            Ok(ComptimeValue::Int(a.wrapping_shr(sh)))
        }
        (CtBinOp::Lt, ComptimeValue::Int(a), ComptimeValue::Int(b)) => {
            Ok(ComptimeValue::Bool(a < b))
        }
        (CtBinOp::Le, ComptimeValue::Int(a), ComptimeValue::Int(b)) => {
            Ok(ComptimeValue::Bool(a <= b))
        }
        (CtBinOp::Gt, ComptimeValue::Int(a), ComptimeValue::Int(b)) => {
            Ok(ComptimeValue::Bool(a > b))
        }
        (CtBinOp::Ge, ComptimeValue::Int(a), ComptimeValue::Int(b)) => {
            Ok(ComptimeValue::Bool(a >= b))
        }
        (CtBinOp::And, ComptimeValue::Bool(a), ComptimeValue::Bool(b)) => {
            Ok(ComptimeValue::Bool(a && b))
        }
        (CtBinOp::Or, ComptimeValue::Bool(a), ComptimeValue::Bool(b)) => {
            Ok(ComptimeValue::Bool(a || b))
        }
        (CtBinOp::Eq, a, b) => Ok(ComptimeValue::Bool(a == b)),
        (CtBinOp::Ne, a, b) => Ok(ComptimeValue::Bool(a != b)),
        (_, a, b) => Err(ParseError::new(
            span,
            format!(
                "incompatible operands `{}` and `{}` in comptime binary expression",
                a.display_text(),
                b.display_text()
            ),
        )),
    }
}
