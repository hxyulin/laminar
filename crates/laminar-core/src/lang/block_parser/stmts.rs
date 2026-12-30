//! Statement parsers (`BlockStmt` & `LaneStmt`) unified via [`StmtFactory`].

use crate::dsl::{
    block_ir::{
        AlignProof, AsyncCopyOp, AtomicOp, BlockExpr, BlockReduceOp, BlockStmt, BlockType,
        LaneStmt, MemSpace, PdlOp, ScalarType, VecLoadStore,
    },
    memory_model::AccessScope,
};

use super::{
    super::{ParseError, lexer::TokenKind},
    BlockParser, cond_is_single_thread,
    dispatch::{BlockContext, BlockHead as H},
    flow::{BlockFlowRequest as R, ElseBranch},
};

/// Shared statement constructor unifying common `BlockStmt` and `LaneStmt` parsing.
pub(super) trait StmtFactory: Sized {
    const LABEL: &'static str;
    const IS_LANE: bool;
    fn parse_into(p: &mut BlockParser<'_>, out: &mut Vec<Self>) -> Result<(), ParseError>;
    fn flush_pending(p: &mut BlockParser<'_>, out: &mut Vec<Self>);
    fn local_array(name: String, elem_ty: ScalarType, len: usize) -> Self;
    fn assign(name: String, expr: BlockExpr) -> Self;
    fn store(
        space: MemSpace,
        buf: String,
        elem_ty: ScalarType,
        index: BlockExpr,
        value: BlockExpr,
        scope: AccessScope,
        align: AlignProof,
    ) -> Self;
    fn vec_store(vs: VecLoadStore) -> Self;
    fn atomic_rmw(
        dst: Option<String>,
        space: MemSpace,
        buf: String,
        elem_ty: ScalarType,
        index: BlockExpr,
        value: BlockExpr,
        op: AtomicOp,
    ) -> Self;
    fn comptime_if(cond: BlockExpr, then_body: Vec<Self>, else_body: Vec<Self>) -> Self;
    fn comptime_for(var: String, start: BlockExpr, end: BlockExpr, body: Vec<Self>) -> Self;
    fn comment(text: String) -> Self;
}

macro_rules! impl_stmt_factory {
    ($ty:ty, $label:literal, $is_lane:literal, $parse_into:ident, $pending:ident) => {
        impl StmtFactory for $ty {
            const LABEL: &'static str = $label;
            const IS_LANE: bool = $is_lane;
            fn parse_into(p: &mut BlockParser<'_>, out: &mut Vec<Self>) -> Result<(), ParseError> {
                p.$parse_into(out)
            }
            fn flush_pending(p: &mut BlockParser<'_>, out: &mut Vec<Self>) {
                out.append(&mut p.$pending);
            }
            fn local_array(name: String, elem_ty: ScalarType, len: usize) -> Self {
                Self::LocalArray { name, elem_ty, len }
            }
            fn assign(name: String, expr: BlockExpr) -> Self {
                Self::Assign { name, expr }
            }
            fn store(
                space: MemSpace,
                buf: String,
                elem_ty: ScalarType,
                index: BlockExpr,
                value: BlockExpr,
                scope: AccessScope,
                align: AlignProof,
            ) -> Self {
                Self::Store {
                    space,
                    buf,
                    elem_ty,
                    index,
                    value,
                    scope,
                    align,
                }
            }
            fn vec_store(vs: VecLoadStore) -> Self {
                Self::VecStore(vs)
            }
            fn atomic_rmw(
                dst: Option<String>,
                space: MemSpace,
                buf: String,
                elem_ty: ScalarType,
                index: BlockExpr,
                value: BlockExpr,
                op: AtomicOp,
            ) -> Self {
                Self::AtomicRmw {
                    dst,
                    space,
                    buf,
                    elem_ty,
                    index,
                    value,
                    op,
                }
            }
            fn comptime_if(cond: BlockExpr, then_body: Vec<Self>, else_body: Vec<Self>) -> Self {
                Self::ComptimeIf {
                    cond,
                    then_body,
                    else_body,
                }
            }
            fn comptime_for(
                var: String,
                start: BlockExpr,
                end: BlockExpr,
                body: Vec<Self>,
            ) -> Self {
                Self::ComptimeFor {
                    var,
                    start,
                    end,
                    body,
                }
            }
            fn comment(text: String) -> Self {
                Self::Comment(text)
            }
        }
    };
}

impl_stmt_factory!(
    BlockStmt,
    "block statement",
    false,
    parse_block_stmt_into,
    pending_block_stmts
);
impl_stmt_factory!(
    LaneStmt,
    "lane statement",
    true,
    parse_lane_stmt_into,
    pending_lane_stmts
);

impl BlockParser<'_> {
    pub(super) fn parse_top_block_body(&mut self) -> Result<Vec<BlockStmt>, ParseError> {
        self.cur.expect(&TokenKind::LBrace)?;
        let mut stmts = Vec::new();
        while !self.cur.at(&TokenKind::RBrace) {
            self.parse_uniform_stmt_into(&mut stmts, BlockContext::Top)?;
        }
        self.cur.expect(&TokenKind::RBrace)?;
        Ok(stmts)
    }

    pub(super) fn parse_block_stmt_into(
        &mut self,
        out: &mut Vec<BlockStmt>,
    ) -> Result<(), ParseError> {
        self.parse_uniform_stmt_into(out, BlockContext::Block)
    }

    fn parse_uniform_stmt_into(
        &mut self,
        out: &mut Vec<BlockStmt>,
        context: BlockContext,
    ) -> Result<(), ParseError> {
        // A top-level shared allocation takes precedence even if a helper
        // called `shared` is registered. Other registered calls expand first.
        if !(context == BlockContext::Top && self.cur.at_ident("shared"))
            && let Some(inlined) = self.try_parse_inline_call_stmt(false)?
        {
            out.append(&mut self.pending_block_stmts);
            out.extend(inlined.block_stmts);
            return Ok(());
        }
        let head = self.statement_head(context)?;
        let stmt = match head {
            H::Shared if context == BlockContext::Top => return self.parse_shared_decl(),
            H::TileView => {
                self.cur.expect_keyword("let")?;
                let (var_name, _) = self.cur.expect_ident("TileView variable name")?;
                self.cur.expect(&TokenKind::Eq)?;
                self.parse_tile_view_binding(var_name)?;
                out.append(&mut self.pending_block_stmts);
                return Ok(());
            }
            H::Let => self.parse_block_let_stmt()?,
            H::UniformIf => self.parse_uniform_if()?,
            H::UniformFor => self.parse_uniform_for()?,
            H::LaneIf => self.parse_block_lane_if()?,
            H::LaneFor => self.parse_block_lane_for()?,
            H::Sync(op) => BlockStmt::Sync(op),
            H::PdlWait => BlockStmt::Pdl(PdlOp::Wait),
            H::PdlTrigger => BlockStmt::Pdl(PdlOp::Trigger),
            H::AsyncCopy => BlockStmt::AsyncCopy(self.parse_async_copy_stmt()?),
            H::AsyncCommit => BlockStmt::AsyncCopy(AsyncCopyOp::CommitGroup),
            H::AsyncWait(pending) => BlockStmt::AsyncCopy(AsyncCopyOp::WaitGroup { pending }),
            H::MmaTile => BlockStmt::MmaTile(self.parse_mma_tile_stmt()?),
            H::CopyTile => BlockStmt::CopyTile(self.parse_copy_tile_stmt()?),
            H::CopyTileSugar => BlockStmt::CopyTile(self.parse_copy_tile_sugar()?),
            H::FragZero => self.parse_frag_zero_stmt()?,
            H::MmaAccum => BlockStmt::MmaAccum(self.parse_mma_accum_stmt()?),
            H::MmaAccumSugar => BlockStmt::MmaAccum(self.parse_mma_accum_sugar()?),
            H::FragStore => BlockStmt::FragStore(self.parse_frag_store_stmt()?),
            H::FragStoreSugar => BlockStmt::FragStore(self.parse_frag_store_sugar()?),
            _ => self.parse_common_stmt::<BlockStmt>(head)?,
        };
        out.append(&mut self.pending_block_stmts);
        out.push(stmt);
        Ok(())
    }

    pub(super) fn parse_lane_stmt_into(
        &mut self,
        out: &mut Vec<LaneStmt>,
    ) -> Result<(), ParseError> {
        let prev_lane = self.in_lane_region;
        self.in_lane_region = true;
        let res = (|| {
            if let Some(inlined) = self.try_parse_inline_call_stmt(true)? {
                out.append(&mut self.pending_lane_stmts);
                out.extend(inlined.lane_stmts);
                return Ok(());
            }
            let stmt = self.parse_lane_stmt()?;
            out.append(&mut self.pending_lane_stmts);
            out.push(stmt);
            Ok(())
        })();
        self.in_lane_region = prev_lane;
        res
    }

    pub(super) fn parse_scoped_block_stmts(&mut self) -> Result<Vec<BlockStmt>, ParseError> {
        self.parse_scoped_stmts::<BlockStmt>()
    }

    fn parse_scoped_stmts<S: StmtFactory>(&mut self) -> Result<Vec<S>, ParseError> {
        self.cur.expect(&TokenKind::LBrace)?;
        let saved_vars = self.var_types.clone();
        let saved_tids = self.tid_vars.clone();
        let saved_bufs = self.buffers.clone();
        let saved_views = self.tile_views.clone();
        let saved_pending_block = std::mem::take(&mut self.pending_block_stmts);
        let saved_pending_lane = std::mem::take(&mut self.pending_lane_stmts);
        let prev_lane = self.in_lane_region;
        if S::IS_LANE {
            self.in_lane_region = true;
        }
        let mut stmts = Vec::new();
        let res = (|| {
            while !self.cur.at(&TokenKind::RBrace) {
                S::parse_into(self, &mut stmts)?;
            }
            self.cur.expect(&TokenKind::RBrace)?;
            Ok(())
        })();
        self.var_types = saved_vars;
        self.tid_vars = saved_tids;
        self.buffers = saved_bufs;
        self.tile_views = saved_views;
        self.pending_block_stmts = saved_pending_block;
        self.pending_lane_stmts = saved_pending_lane;
        self.in_lane_region = prev_lane;
        res?;
        Ok(stmts)
    }

    fn parse_comptime_if_after_kw<S: StmtFactory>(&mut self) -> Result<S, ParseError> {
        let (cond, _) = self.parse_condition(R::ComptimeIf)?;
        let then_body = self.parse_scoped_stmts::<S>()?;
        let else_body = match self.parse_else(R::ComptimeElse)? {
            ElseBranch::None => Vec::new(),
            ElseBranch::If => vec![self.parse_comptime_if_after_kw::<S>()?],
            ElseBranch::Body => self.parse_scoped_stmts::<S>()?,
        };
        Ok(S::comptime_if(cond, then_body, else_body))
    }

    fn parse_comptime_for<S: StmtFactory>(&mut self) -> Result<S, ParseError> {
        self.cur.bump_comptime_for()?;
        let h = self.parse_for_header(R::ComptimeFor)?;
        let body = self.parse_loop_body::<S>(&h.var, h.ty)?;
        Ok(S::comptime_for(h.var, h.start, h.end, body))
    }

    fn parse_loop_body<S: StmtFactory>(
        &mut self,
        var: &str,
        ty: ScalarType,
    ) -> Result<Vec<S>, ParseError> {
        let saved_vars = self.var_types.clone();
        self.var_types.insert(var.to_owned(), BlockType::Scalar(ty));
        let body = self.parse_scoped_stmts::<S>();
        self.var_types = saved_vars;
        body
    }

    /// Parse the selected statement identically in uniform and lane regions.
    fn parse_common_stmt<S: StmtFactory>(&mut self, head: H) -> Result<S, ParseError> {
        match head {
            H::Local => {
                let (name, elem_ty, len) = self.parse_local_decl()?;
                Ok(S::local_array(name, elem_ty, len))
            }
            H::ComptimeIf => {
                self.cur.bump_comptime_if()?;
                self.parse_comptime_if_after_kw::<S>()
            }
            H::ComptimeFor => self.parse_comptime_for::<S>(),
            H::AtomicAdd => self.parse_atomic_add(),
            H::VecStore => Ok(S::vec_store(self.parse_vec_store_stmt()?)),
            H::Store => self.parse_explicit_store_stmt(),
            H::Comment(text) => Ok(S::comment(text)),
            H::Assign => self.parse_assignment(),
            H::IndexedStore => self.parse_indexed_store(),
            _ => Err(ParseError::new(
                self.cur.peek().span,
                format!("invalid {} grammar", S::LABEL),
            )),
        }
    }

    fn parse_lane_stmt(&mut self) -> Result<LaneStmt, ParseError> {
        match self.statement_head(BlockContext::Lane)? {
            H::Let => self.parse_lane_let_stmt(),
            H::LaneIf => {
                self.cur.bump();
                self.parse_lane_if_after_kw()
            }
            H::LaneFor => {
                self.cur.bump();
                let h = self.parse_for_header(R::For)?;
                let body = self.parse_loop_body::<LaneStmt>(&h.var, h.ty)?;
                Ok(LaneStmt::For {
                    var: h.var,
                    ty: h.ty,
                    start: h.start,
                    end: h.end,
                    step: h.step,
                    unroll: h.unroll,
                    body,
                })
            }
            head => self.parse_common_stmt::<LaneStmt>(head),
        }
    }

    fn parse_block_let_stmt(&mut self) -> Result<BlockStmt, ParseError> {
        let let_span = self.cur.peek().span;
        let (name, explicit_ty) = self.parse_let_header()?;
        if self.cur.at_ident("frag_zero") && self.cur.peek_at(1).kind == TokenKind::LParen {
            return self.finish_frag_zero_let(name, explicit_ty, let_span);
        }
        if let TokenKind::Ident(ref fn_name) = self.cur.peek().kind
            && let Some(op) = match fn_name.as_str() {
                "block_reduce_sum" => Some(BlockReduceOp::Sum),
                "block_reduce_max" => Some(BlockReduceOp::Max),
                "block_reduce_min" => Some(BlockReduceOp::Min),
                _ => None,
            }
            && self.cur.peek_at(1).kind == TokenKind::LParen
        {
            self.cur.bump();
            self.cur.expect(&TokenKind::LParen)?;
            let value = self.parse_expr()?;
            self.cur.expect(&TokenKind::Comma)?;
            let (scratch, _) = self
                .cur
                .expect_ident("block_reduce scratch shared buffer")?;
            self.cur.expect(&TokenKind::Comma)?;
            let width = self.cur.expect_const_u32("block_reduce width")?;
            let trailing_barrier = if self.cur.at(&TokenKind::Comma) {
                self.cur.bump();
                if self.cur.at(&TokenKind::RParen) {
                    false
                } else {
                    let tb = self.cur.expect_bool("trailing_barrier")?;
                    if self.cur.at(&TokenKind::Comma) {
                        self.cur.bump();
                    }
                    tb
                }
            } else {
                false
            };
            self.cur.expect(&TokenKind::RParen)?;
            self.cur.expect(&TokenKind::Semi)?;
            self.var_types
                .insert(name.clone(), BlockType::Scalar(ScalarType::F32));
            return Ok(BlockStmt::BlockReduce {
                dst: name,
                op,
                value,
                scratch,
                width,
                trailing_barrier,
            });
        }
        let expr = self.parse_expr()?;
        self.cur.expect(&TokenKind::Semi)?;
        let ty = explicit_ty.unwrap_or_else(|| self.infer_expr_type(&expr));
        self.register_local_var(&name, ty, &expr);
        Ok(BlockStmt::Let { name, ty, expr })
    }

    fn parse_lane_let_stmt(&mut self) -> Result<LaneStmt, ParseError> {
        let (name, explicit_ty) = self.parse_let_header()?;
        if let TokenKind::Ident(ref fn_name) = self.cur.peek().kind
            && matches!(
                fn_name.as_str(),
                "block_reduce_sum" | "block_reduce_max" | "block_reduce_min"
            )
        {
            return Err(ParseError::new(
                self.cur.peek().span,
                format!(
                    "`{fn_name}` is a CTA-collective reduction and is illegal inside a lane-divergent region"
                ),
            ));
        }
        let expr = self.parse_expr()?;
        self.cur.expect(&TokenKind::Semi)?;
        let ty = explicit_ty.unwrap_or_else(|| self.infer_expr_type(&expr));
        self.register_local_var(&name, ty, &expr);
        Ok(LaneStmt::Let { name, ty, expr })
    }

    fn parse_uniform_if(&mut self) -> Result<BlockStmt, ParseError> {
        self.cur.expect_keyword("if_uniform")?;
        self.parse_uniform_if_after_kw()
    }

    fn parse_uniform_if_after_kw(&mut self) -> Result<BlockStmt, ParseError> {
        let (cond, early_return) = self.parse_condition(R::UniformIf)?;
        if early_return {
            return Ok(BlockStmt::UniformEarlyReturn { cond });
        }
        let then_body = self.parse_scoped_stmts::<BlockStmt>()?;
        let else_body = match self.parse_else(R::UniformElse)? {
            ElseBranch::None => Vec::new(),
            ElseBranch::If => vec![self.parse_uniform_if_after_kw()?],
            ElseBranch::Body => self.parse_scoped_stmts::<BlockStmt>()?,
        };
        Ok(BlockStmt::UniformIf {
            cond,
            then_body,
            else_body,
        })
    }

    fn parse_uniform_for(&mut self) -> Result<BlockStmt, ParseError> {
        self.cur.expect_keyword("for_uniform")?;
        let h = self.parse_for_header(R::For)?;
        let body = self.parse_loop_body::<BlockStmt>(&h.var, h.ty)?;
        Ok(BlockStmt::UniformFor {
            var: h.var,
            ty: h.ty,
            start: h.start,
            end: h.end,
            step: h.step,
            unroll: h.unroll,
            body,
        })
    }

    fn parse_block_lane_if(&mut self) -> Result<BlockStmt, ParseError> {
        self.cur.expect_keyword("lane_if")?;
        let (cond, then_body) = self.parse_lane_then()?;
        if let Some(else_body) = self.parse_lane_else()? {
            Ok(BlockStmt::LaneIf {
                cond,
                then_body,
                else_body,
            })
        } else {
            Ok(BlockStmt::LanePredicated {
                cond,
                body: then_body,
            })
        }
    }

    fn parse_block_lane_for(&mut self) -> Result<BlockStmt, ParseError> {
        self.cur.expect_keyword("lane_for")?;
        let h = self.parse_for_header(R::For)?;
        let body = self.parse_loop_body::<LaneStmt>(&h.var, h.ty)?;
        Ok(BlockStmt::LaneFor {
            var: h.var,
            ty: h.ty,
            start: h.start,
            end: h.end,
            step: h.step,
            unroll: h.unroll,
            body,
        })
    }

    fn parse_lane_then(&mut self) -> Result<(BlockExpr, Vec<LaneStmt>), ParseError> {
        let (cond, _) = self.parse_condition(R::LaneIf)?;
        let prev_single = self.in_single_thread;
        self.in_single_thread = prev_single || cond_is_single_thread(&cond, &self.tid_vars);
        let then_body = self.parse_scoped_stmts::<LaneStmt>();
        self.in_single_thread = prev_single;
        Ok((cond, then_body?))
    }

    fn parse_lane_else(&mut self) -> Result<Option<Vec<LaneStmt>>, ParseError> {
        match self.parse_else(R::LaneElse)? {
            ElseBranch::None => Ok(None),
            ElseBranch::Body => self.parse_scoped_stmts::<LaneStmt>().map(Some),
            ElseBranch::If => {
                let prev_lane = self.in_lane_region;
                self.in_lane_region = true;
                let res = self.parse_lane_if_after_kw();
                self.in_lane_region = prev_lane;
                Ok(Some(vec![res?]))
            }
        }
    }

    fn parse_lane_if_after_kw(&mut self) -> Result<LaneStmt, ParseError> {
        let (cond, then_body) = self.parse_lane_then()?;
        let else_body = self.parse_lane_else()?.unwrap_or_default();
        Ok(LaneStmt::If {
            cond,
            then_body,
            else_body,
        })
    }

    // ------------------------------------------------------------------------
    // Atomics, Memory & Tile/MMA Statements
    // ------------------------------------------------------------------------

    pub(super) fn parse_align_proof(&mut self) -> Result<AlignProof, ParseError> {
        let (kind, span) = self
            .cur
            .expect_ident("alignment proof (`static`, `runtime`, `unaligned`)")?;
        match kind.as_str() {
            "unaligned" => Ok(AlignProof::Unaligned),
            "static" => {
                self.cur.expect(&TokenKind::LParen)?;
                let bytes = self.cur.expect_const_usize("static alignment bytes")?;
                self.cur.expect(&TokenKind::RParen)?;
                Ok(AlignProof::StaticMultiple(bytes))
            }
            "runtime" => {
                self.cur.expect(&TokenKind::LParen)?;
                let alignment = self.cur.expect_const_usize("runtime alignment bytes")?;
                self.cur.expect(&TokenKind::Comma)?;
                let (guard_expr, _) = self
                    .cur
                    .expect_string("runtime alignment guard identifier")?;
                self.cur.expect(&TokenKind::RParen)?;
                Ok(AlignProof::RuntimeGuarded {
                    alignment,
                    guard_expr,
                })
            }
            other => Err(ParseError::new(
                span,
                format!(
                    "unknown alignment proof `{other}`; expected `static(N)`, `runtime(N, \"guard\")`, or `unaligned`"
                ),
            )),
        }
    }

    pub(super) fn parse_access_scope(&mut self) -> Result<AccessScope, ParseError> {
        let (s, span) = self
            .cur
            .expect_ident("access scope (`single_thread`, `disjoint`, or `cross_warp`)")?;
        match s.as_str() {
            "single_thread" | "single" => Ok(AccessScope::SingleThread),
            "disjoint" | "disjoint_per_lane" => Ok(AccessScope::DisjointPerLane),
            "cross_warp" | "cross" => Ok(AccessScope::CrossWarp),
            other => Err(ParseError::new(
                span,
                format!("unknown access scope `{other}`"),
            )),
        }
    }
}
