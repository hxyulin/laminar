//! Hygienic `.lam` v2 function inlining (`comptime fn`, `fn`, `uniform fn`) and codec
//! associated-const / method evaluation inside `BlockParser`.

use crate::dsl::block_ir::{BlockExpr, BlockStmt, BlockType, LaneStmt, ScalarType};

use super::{
    super::{
        ParseError, Span,
        generics::ComptimeValue,
        lexer::TokenKind,
        v2::{
            FnKind,
            eval_comptime::eval_codec_assoc,
            inline::{lane_stmt_to_block_stmt, try_eval_comptime_fn_call},
            plan::{InlineCall, InlineRegion},
        },
    },
    BlockExprSyntax, BlockParser, Token, parse_scalar_type_opt,
    statement_events::{Events, StatementEvent},
    stmts::StmtFactory,
};

/// Which part of a registered helper to parse.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BlockHelperRequest {
    /// A potential statement call, after name lookup and uniformity checks.
    Call,
    /// One body item where a trailing expression may supply a value.
    Value,
    /// One body item in a call used as a statement.
    Void,
}

/// Syntax markers for a helper call or a single item in its inlined body.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BlockHelperEvent {
    /// First identifier of the callee path.
    Call,
    /// Method identifier in a qualified call.
    Member,
    /// Opening parenthesis.
    Open,
    /// Argument, explicit return value or trailing expression.
    Expr(BlockExprSyntax),
    /// Closing parenthesis.
    Close,
    /// Statement terminator.
    Semi,
    /// Explicit return keyword.
    Return,
    /// Closing brace immediately after a trailing expression.
    End,
    /// Delegate to statement dispatch without advancing the cursor.
    Statement,
}

/// Helper syntax or the prefix preceding a grammar diagnostic.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BlockHelperSyntax {
    /// Length including any terminator. For `Statement`, the positive lookahead length.
    pub consumed: usize,
    /// Markers with token offsets relative to the requested suffix.
    pub events: Vec<(BlockHelperEvent, usize)>,
    /// Report after resolving earlier expressions in the current scope.
    pub error: Option<ParseError>,
}

/// Parse a helper fragment from a token suffix including EOF.
pub type BlockHelperParser<'a> =
    dyn Fn(&[Token], BlockHelperRequest) -> Result<BlockHelperSyntax, ParseError> + 'a;

use BlockHelperEvent as E;
use BlockHelperRequest as R;

impl StatementEvent for E {
    const NAME: &'static str = "helper";

    fn into_expr(self) -> Option<BlockExprSyntax> {
        match self {
            Self::Expr(expr) => Some(expr),
            _ => None,
        }
    }
}

type Helper = Events<E>;

impl Helper {
    fn begin(p: &BlockParser<'_>, request: R) -> Result<Self, ParseError> {
        let Some(parse) = p.v2_registry.block_helpers else {
            return Ok(Self::Rust);
        };
        let reply = parse(&p.cur.tokens[*p.cur.pos..], request)?;
        Self::saved(&p.cur, reply.consumed, reply.events, reply.error)
    }

    fn is_statement(&self, p: &BlockParser<'_>, expect_value: bool) -> Result<bool, ParseError> {
        if !self.at(&p.cur, &E::Statement, || {
            !expect_value || !p.looks_like_tail_expr()
        })? {
            return Ok(false);
        }
        if let Self::Saved {
            consumed,
            events,
            error,
            ..
        } = self
            && (*consumed == 0 || events.as_slice() != [(E::Statement, 0)] || error.is_some())
        {
            return Err(self.invalid(&p.cur));
        }
        Ok(true)
    }
}

/// Result of inlining a `.lam` v2 function body into `BlockIr`.
pub(super) struct InlinedBlockStmts {
    pub(super) ret_expr: Option<BlockExpr>,
    pub(super) block_stmts: Vec<BlockStmt>,
    pub(super) lane_stmts: Vec<LaneStmt>,
}

fn try_extract_comptime_args(args: &[BlockExpr]) -> Option<Vec<ComptimeValue>> {
    let mut out = Vec::with_capacity(args.len());
    for a in args {
        match a {
            BlockExpr::UIntLit(n, _) => out.push(ComptimeValue::Int(i64::try_from(*n).ok()?)),
            BlockExpr::IntLit(n, _) => out.push(ComptimeValue::Int(*n)),
            BlockExpr::BoolLit(b) => out.push(ComptimeValue::Bool(*b)),
            _ => return None,
        }
    }
    Some(out)
}

fn comptime_value_to_block_expr(
    val: &ComptimeValue,
    ret_ty_hint: Option<&str>,
    span: Span,
) -> Result<BlockExpr, ParseError> {
    match val {
        ComptimeValue::Int(n) => {
            let st = ret_ty_hint
                .and_then(parse_scalar_type_opt)
                .unwrap_or(if *n < 0 {
                    ScalarType::I32
                } else {
                    ScalarType::U32
                });
            if st.is_signed_int() {
                Ok(BlockExpr::IntLit(*n, st))
            } else {
                let u = u64::try_from(*n).map_err(|_| {
                    ParseError::new(
                        span,
                        format!("comptime negative integer `{n}` cannot convert to `{st:?}`"),
                    )
                })?;
                Ok(BlockExpr::UIntLit(u, st))
            }
        }
        ComptimeValue::Bool(b) => Ok(BlockExpr::BoolLit(*b)),
        other => Err(ParseError::new(
            span,
            format!(
                "comptime value `{}` cannot be lowered to a `BlockIr` expression",
                other.display_text()
            ),
        )),
    }
}

impl BlockParser<'_> {
    /// Evaluates `CodecName::member` in `BlockExpr` position (when not a method call).
    pub(super) fn eval_block_codec_assoc(
        &self,
        codec_name: &str,
        member: &str,
        span: Span,
    ) -> Result<BlockExpr, ParseError> {
        let val = eval_codec_assoc(codec_name, member, self.v2_registry, span)?;
        comptime_value_to_block_expr(&val, Some("u32"), span)
    }

    /// Inlines a value-returning `fn` / `uniform fn` / `comptime fn` call in `BlockExpr` position.
    ///
    /// - `comptime fn` with constant arguments evaluates purely at compile time via fuel-bounded
    ///   evaluation; with runtime arguments (e.g. `cdiv(k, 16u)`) it inlines cleanly as `BlockIr`.
    /// - `uniform fn` is strictly rejected when `self.in_lane_region` is `true`!
    pub(super) fn try_inline_call_expr(
        &mut self,
        fn_name: &str,
        args: Vec<BlockExpr>,
        span: Span,
    ) -> Result<Option<BlockExpr>, ParseError> {
        let caller = if self.in_lane_region {
            InlineRegion::Lane
        } else {
            InlineRegion::Block
        };
        let Some(call) = self
            .v2_registry
            .resolve_call(fn_name, span, caller, self.inline_depth)
        else {
            return Ok(None);
        };

        let def = call.def;
        if def.kind == FnKind::Comptime {
            let const_args = try_extract_comptime_args(&args);
            if let Some(val) =
                try_eval_comptime_fn_call(fn_name, const_args, self.v2_registry, span)?
            {
                return Ok(Some(comptime_value_to_block_expr(
                    &val,
                    def.ret_type.as_deref(),
                    span,
                )?));
            }
            // Runtime args passed to a `comptime fn` (e.g. `cdiv(k, BK)`): inline cleanly!
        }

        let inlined = self.inline_fn_impl(call, args, true)?;
        if self.in_lane_region {
            self.pending_lane_stmts.extend(inlined.lane_stmts);
        } else {
            self.pending_block_stmts.extend(inlined.block_stmts);
        }
        let Some(expr) = inlined.ret_expr else {
            return Err(ParseError::new(
                span,
                format!(
                    "`{} {fn_name}` body did not produce a return expression",
                    def.kind.as_str()
                ),
            ));
        };
        Ok(Some(expr))
    }

    /// Attempts to parse and inline a statement-level function call (`foo(...);` or
    /// `Codec::method(...);`) at `BlockStmt` or `LaneStmt` level.
    ///
    /// Returns `Ok(Some((block_stmts, lane_stmts)))` if the current token starts a registered v2
    /// function call statement, or `Ok(None)` otherwise (leaving the cursor untouched).
    pub(super) fn try_parse_inline_call_stmt(
        &mut self,
        is_lane: bool,
    ) -> Result<Option<InlinedBlockStmts>, ParseError> {
        let saved_pos = *self.cur.pos;
        let TokenKind::Ident(first) = self.cur.peek().kind.clone() else {
            return Ok(None);
        };
        let span = self.cur.peek().span;

        // Match `fn_name(` or `Codec::method(`.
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

        let caller = if is_lane || self.in_lane_region {
            InlineRegion::Lane
        } else {
            InlineRegion::Block
        };
        let Some(call) = self
            .v2_registry
            .resolve_call(&fn_name, span, caller, self.inline_depth)
        else {
            return Ok(None);
        };
        call.check_head()?;

        let mut events = Helper::begin(self, R::Call)?;
        events.take(&self.cur, E::Call)?;
        self.cur.bump();
        if fn_name.contains("::") {
            self.cur.bump_colon_colon()?;
            events.take(&self.cur, E::Member)?;
            self.cur.bump();
        }
        events.take(&self.cur, E::Open)?;
        self.cur.expect(&TokenKind::LParen)?;
        let mut args = Vec::new();
        while !self.cur.at(&TokenKind::RParen) {
            args.push(events.expr(self)?);
            if self.cur.at(&TokenKind::Comma) {
                self.cur.bump();
            } else {
                break;
            }
        }
        events.take(&self.cur, E::Close)?;
        self.cur.expect(&TokenKind::RParen)?;
        if !self.cur.at(&TokenKind::Semi) {
            events.finish(&self.cur, *self.cur.pos)?;
            *self.cur.pos = saved_pos;
            return Ok(None);
        }
        events.semi(self, E::Semi)?;

        let inlined = self.inline_fn_impl(call, args, false)?;
        Ok(Some(inlined))
    }

    fn inline_fn_impl(
        &mut self,
        call: InlineCall<'_>,
        args: Vec<BlockExpr>,
        expect_value: bool,
    ) -> Result<InlinedBlockStmts, ParseError> {
        let expansion = call.expand(args, expect_value, self.inline_counter, |arg| match arg {
            BlockExpr::Var(name) => Some(name),
            _ => None,
        })?;
        let child_in_lane = expansion.region == InlineRegion::Lane;
        let mut preamble_block = Vec::new();
        let mut preamble_lane = Vec::new();
        let mut child_var_types = self.var_types.clone();
        let mut child_tid_vars = self.tid_vars.clone();

        for (name, ty_name, expr) in expansion.temporaries {
            let scalar_ty = parse_scalar_type_opt(ty_name).unwrap_or_else(|| {
                match self.infer_expr_type(&expr) {
                    BlockType::Scalar(st) => st,
                    _ => ScalarType::F32,
                }
            });
            let ty = BlockType::Scalar(scalar_ty);
            child_var_types.insert(name.clone(), ty);
            if super::expr_is_disjoint_tid_index(&expr, &self.tid_vars) {
                child_tid_vars.insert(name.clone());
            }
            if child_in_lane {
                preamble_lane.push(LaneStmt::Let { name, ty, expr });
            } else {
                preamble_block.push(BlockStmt::Let { name, ty, expr });
            }
        }

        let mut child_pos = 0usize;
        let mut child = BlockParser {
            cur: super::super::cursor::TokenCursor::new(&expansion.tokens, &mut child_pos),
            buffers: self.buffers.clone(),
            shared_names: self.shared_names.clone(),
            shared_tiles: self.shared_tiles.clone(),
            tile_views: self.tile_views.clone(),
            var_types: child_var_types,
            tid_vars: child_tid_vars,
            in_single_thread: self.in_single_thread,
            shared_cursor: self.shared_cursor,
            shared_allocs: Vec::new(),
            v2_registry: self.v2_registry,
            pending_block_stmts: Vec::new(),
            pending_lane_stmts: Vec::new(),
            in_lane_region: child_in_lane,
            inline_counter: self.inline_counter,
            inline_depth: self.inline_depth + 1,
        };

        if child_in_lane {
            let (mut body_lane, ret_expr) = child.parse_inlined_body::<LaneStmt>(expect_value)?;
            preamble_lane.append(&mut body_lane);
            let block_stmts = if self.in_lane_region {
                Vec::new()
            } else {
                preamble_lane
                    .iter()
                    .cloned()
                    .map(lane_stmt_to_block_stmt)
                    .collect()
            };
            Ok(InlinedBlockStmts {
                ret_expr,
                block_stmts,
                lane_stmts: preamble_lane,
            })
        } else {
            let (mut body_block, ret_expr) = child.parse_inlined_body::<BlockStmt>(expect_value)?;
            preamble_block.append(&mut body_block);
            Ok(InlinedBlockStmts {
                ret_expr,
                block_stmts: preamble_block,
                lane_stmts: Vec::new(),
            })
        }
    }

    fn parse_inlined_body<S: StmtFactory>(
        &mut self,
        expect_value: bool,
    ) -> Result<(Vec<S>, Option<BlockExpr>), ParseError> {
        self.cur.expect(&TokenKind::LBrace)?;
        let request = if expect_value { R::Value } else { R::Void };
        let mut stmts = Vec::new();
        let mut ret_expr = None;
        while !self.cur.at(&TokenKind::RBrace) {
            let mut events = Helper::begin(self, request)?;
            if self.cur.at_ident("return") {
                events.take(&self.cur, E::Return)?;
                self.cur.bump();
                if !self.cur.at(&TokenKind::Semi) {
                    ret_expr = Some(events.expr(self)?);
                    S::flush_pending(self, &mut stmts);
                }
                events.semi(self, E::Semi)?;
                break;
            }
            if events.is_statement(self, expect_value)? {
                S::parse_into(self, &mut stmts)?;
                continue;
            }
            if !expect_value {
                return Err(events.invalid(&self.cur));
            }
            ret_expr = Some(events.expr(self)?);
            S::flush_pending(self, &mut stmts);
            if !self.cur.at(&TokenKind::RBrace) {
                let kind = if S::IS_LANE { "fn" } else { "uniform fn" };
                return Err(ParseError::new(
                    self.cur.peek().span,
                    format!("expected `}}` after tail return expression in `{kind}` body"),
                ));
            }
            events.take(&self.cur, E::End)?;
            events.finish(&self.cur, *self.cur.pos + 1)?;
            break;
        }
        self.cur.expect(&TokenKind::RBrace)?;
        Ok((stmts, ret_expr))
    }

    /// Heuristic check: returns `true` when the next statement is a trailing value expression
    /// rather than a statement keyword (`let`, `local`, `lane_if`, `lane_for`, `for_uniform`,
    /// `if_uniform`, `sync`, `store`, `assign`, `buf[...] = ...`, etc.).
    fn looks_like_tail_expr(&self) -> bool {
        let tok = self.cur.peek();
        match &tok.kind {
            TokenKind::Int(_)
            | TokenKind::Float(_)
            | TokenKind::LParen
            | TokenKind::Minus
            | TokenKind::Bang => true,
            TokenKind::Ident(s) => {
                // `if cond { a } else { b }` expression (when followed by `else` and no `;` at end)
                if s == "if" {
                    return self.if_expr_reaches_rbrace();
                }
                if matches!(
                    s.as_str(),
                    "let"
                        | "local"
                        | "shared"
                        | "if_uniform"
                        | "for_uniform"
                        | "lane_if"
                        | "lane_for"
                        | "for"
                        | "comptime_if"
                        | "comptime_for"
                        | "comptime"
                        | "sync"
                        | "pdl_wait"
                        | "pdl_trigger"
                        | "async_copy"
                        | "async_commit"
                        | "async_wait"
                        | "mma_tile"
                        | "copy_tile"
                        | "frag_zero"
                        | "mma_accum"
                        | "frag_store"
                        | "atomic_add"
                        | "vec_store"
                        | "store"
                        | "comment"
                        | "return"
                ) {
                    return false;
                }
                // If followed by `=` or `[ ... ] =`, it's a statement (assignment or store), NOT a tail expr!
                if self.cur.peek_at(1).kind == TokenKind::Eq {
                    return false;
                }
                if self.cur.peek_at(1).kind == TokenKind::LBracket {
                    // Scan past `[...]` to check if `=` follows.
                    let mut k = 2usize;
                    let mut depth = 1usize;
                    while depth > 0 {
                        match self.cur.peek_at(k).kind {
                            TokenKind::LBracket => depth += 1,
                            TokenKind::RBracket => depth -= 1,
                            TokenKind::Eof => break,
                            _ => {}
                        }
                        k += 1;
                    }
                    if self.cur.peek_at(k).kind == TokenKind::Eq {
                        return false;
                    }
                }
                // Check if this expression ends at `}` (no trailing `;`).
                self.expr_reaches_rbrace_without_semi()
            }
            _ => false,
        }
    }

    fn if_expr_reaches_rbrace(&self) -> bool {
        // Scan `if <cond> { ... } else ...` at brace depth 0 until `}` of enclosing fn body.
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
                TokenKind::Ident(s) if bdepth == 0 && s == "else" => saw_else = true,
                TokenKind::Eof => return false,
                _ => {}
            }
            k += 1;
        }
    }

    fn expr_reaches_rbrace_without_semi(&self) -> bool {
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
                TokenKind::Semi if paren_depth == 0 && bracket_depth == 0 && brace_depth == 0 => {
                    return false;
                }
                TokenKind::Eof => return false,
                _ => {}
            }
            k += 1;
        }
    }
}
