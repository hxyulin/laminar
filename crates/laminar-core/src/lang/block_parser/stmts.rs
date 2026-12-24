//! Statement parsers (`BlockStmt` & `LaneStmt`) unified via [`StmtFactory`].

use crate::dsl::{
    block_ir::{
        AlignProof, AsyncCopyOp, AtomicOp, BlockExpr, BlockReduceOp, BlockStmt, BlockType, ForStep,
        LaneStmt, MemSpace, MmaSourceKind, MmaTailGuard, MmaTileOp, PdlOp, ScalarType, SyncKind,
        SyncOp, SyncScope, SynthesizedBarrier, TileMmaCompute, TileMmaDirectDst, VecLoadStore,
    },
    memory_model::AccessScope,
};

use super::{
    super::{ParseError, Span, lexer::TokenKind, v2::eval_comptime::eval_const_usize_tokens},
    BlockParser, BufferBinding, cond_is_single_thread, default_step_for_ty,
    infer_default_access_scope, infer_for_loop_ty, parse_vector_type_opt,
};

struct ForHeader {
    var: String,
    ty: ScalarType,
    start: BlockExpr,
    end: BlockExpr,
    step: ForStep,
    unroll: Option<u32>,
}

/// Shared statement constructor unifying common `BlockStmt` and `LaneStmt` parsing.
trait StmtFactory: Sized {
    const LABEL: &'static str;
    const IS_LANE: bool;
    fn parse_into(p: &mut BlockParser<'_>, out: &mut Vec<Self>) -> Result<(), ParseError>;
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
    ($ty:ty, $label:literal, $is_lane:literal, $parse_into:ident) => {
        impl StmtFactory for $ty {
            const LABEL: &'static str = $label;
            const IS_LANE: bool = $is_lane;
            fn parse_into(p: &mut BlockParser<'_>, out: &mut Vec<Self>) -> Result<(), ParseError> {
                p.$parse_into(out)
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

impl_stmt_factory!(BlockStmt, "block statement", false, parse_block_stmt_into);
impl_stmt_factory!(LaneStmt, "lane statement", true, parse_lane_stmt_into);

impl BlockParser<'_> {
    pub(super) fn parse_top_block_body(&mut self) -> Result<Vec<BlockStmt>, ParseError> {
        self.cur.expect(&TokenKind::LBrace)?;
        let mut stmts = Vec::new();
        while !self.cur.at(&TokenKind::RBrace) {
            if self.cur.at_ident("shared") {
                self.parse_shared_decl()?;
                continue;
            }
            self.parse_block_stmt_into(&mut stmts)?;
        }
        self.cur.expect(&TokenKind::RBrace)?;
        Ok(stmts)
    }

    pub(super) fn parse_block_stmt_into(
        &mut self,
        out: &mut Vec<BlockStmt>,
    ) -> Result<(), ParseError> {
        // Compile-time `let g_a = TileView::from_global(...);` sugar (zero runtime IR emitted).
        if self.cur.at_ident("let")
            && matches!(self.cur.peek_at(1).kind, TokenKind::Ident(_))
            && self.cur.peek_at(2).kind == TokenKind::Eq
            && matches!(&self.cur.peek_at(3).kind, TokenKind::Ident(s) if s == "TileView")
        {
            self.cur.bump(); // `let`
            let (var_name, _) = self.cur.expect_ident("TileView variable name")?;
            self.cur.expect(&TokenKind::Eq)?;
            self.parse_tile_view_binding(var_name)?;
            out.append(&mut self.pending_block_stmts);
            return Ok(());
        }
        // Statement-level inlined `uniform fn` or void `fn` call.
        if let Some(inlined) = self.try_parse_inline_call_stmt(false)? {
            out.append(&mut self.pending_block_stmts);
            out.extend(inlined.block_stmts);
            return Ok(());
        }
        let stmt = self.parse_block_stmt()?;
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
        let cond = self.parse_expr()?;
        let then_body = self.parse_scoped_stmts::<S>()?;
        let else_body = if self.cur.at_ident("else") {
            self.cur.bump();
            if self.cur.at_comptime_if() {
                self.cur.bump_comptime_if()?;
                vec![self.parse_comptime_if_after_kw::<S>()?]
            } else if self.cur.at_ident("if") {
                self.cur.bump();
                vec![self.parse_comptime_if_after_kw::<S>()?]
            } else {
                self.parse_scoped_stmts::<S>()?
            }
        } else {
            Vec::new()
        };
        Ok(S::comptime_if(cond, then_body, else_body))
    }

    fn parse_comptime_for<S: StmtFactory>(&mut self) -> Result<S, ParseError> {
        self.cur.bump_comptime_for()?;
        let (var, _) = self.cur.expect_ident("comptime loop variable")?;
        self.cur.expect_keyword("in")?;
        let start = self.parse_expr()?;
        self.cur.expect(&TokenKind::Dot)?;
        self.cur.expect(&TokenKind::Dot)?;
        let end = self.parse_expr()?;
        let saved_vars = self.var_types.clone();
        self.var_types
            .insert(var.clone(), BlockType::Scalar(ScalarType::U32));
        let body = self.parse_scoped_stmts::<S>()?;
        self.var_types = saved_vars;
        Ok(S::comptime_for(var, start, end, body))
    }

    /// Parses statement forms shared identically by `BlockStmt` and `LaneStmt`.
    fn parse_common_stmt<S: StmtFactory>(&mut self) -> Result<S, ParseError> {
        if self.cur.at_ident("local") {
            let (name, elem_ty, len) = self.parse_local_decl()?;
            return Ok(S::local_array(name, elem_ty, len));
        }
        if self.cur.at_comptime_if() {
            self.cur.bump_comptime_if()?;
            return self.parse_comptime_if_after_kw::<S>();
        }
        if self.cur.at_comptime_for() {
            return self.parse_comptime_for::<S>();
        }
        if self.cur.at_ident("atomic_add") {
            let (dst, space, buf, elem_ty, index, value, op) = self.parse_atomic_add_parts()?;
            return Ok(S::atomic_rmw(dst, space, buf, elem_ty, index, value, op));
        }
        if self.cur.at_ident("vec_store") {
            return Ok(S::vec_store(self.parse_vec_store_stmt()?));
        }
        if self.cur.at_ident("store") && self.cur.peek_at(1).kind == TokenKind::Lt {
            let (space, buf, elem_ty, index, value, scope, align) =
                self.parse_explicit_store_stmt()?;
            return Ok(S::store(space, buf, elem_ty, index, value, scope, align));
        }
        if self.cur.at_ident("comment") && self.cur.peek_at(1).kind == TokenKind::LParen {
            self.cur.bump();
            self.cur.expect(&TokenKind::LParen)?;
            let (text, _) = self.cur.expect_string("comment text")?;
            self.cur.expect(&TokenKind::RParen)?;
            self.cur.expect(&TokenKind::Semi)?;
            return Ok(S::comment(text));
        }
        let (ident, span) = self.cur.expect_ident(S::LABEL)?;
        if self.cur.at(&TokenKind::Eq) {
            self.cur.bump();
            let expr = self.parse_expr()?;
            self.cur.expect(&TokenKind::Semi)?;
            self.update_tid_var_on_assign(&ident, &expr);
            return Ok(S::assign(ident, expr));
        }
        if self.cur.at(&TokenKind::LBracket) {
            let (space, elem_ty, index, value, scope) = self.parse_indexed_store(&ident, span)?;
            return Ok(S::store(
                space,
                ident,
                elem_ty,
                index,
                value,
                scope,
                AlignProof::Unaligned,
            ));
        }
        Err(ParseError::new(
            span,
            format!("unexpected {} starting with `{ident}`", S::LABEL),
        ))
    }

    fn parse_block_stmt(&mut self) -> Result<BlockStmt, ParseError> {
        if self.cur.at_ident("let") {
            return self.parse_block_let_stmt();
        }
        if self.cur.at_ident("if_uniform") {
            return self.parse_uniform_if();
        }
        if self.cur.at_ident("for_uniform") {
            return self.parse_uniform_for();
        }
        if self.cur.at_ident("lane_if") {
            return self.parse_block_lane_if();
        }
        if self.cur.at_ident("lane_for") {
            return self.parse_block_lane_for();
        }
        if self.cur.at_ident("sync") {
            return self.parse_sync_stmt();
        }
        if self.cur.at_ident("pdl_wait") || self.cur.at_ident("pdl_trigger") {
            let is_wait = self.cur.at_ident("pdl_wait");
            self.cur.bump();
            self.cur.expect(&TokenKind::LParen)?;
            self.cur.expect(&TokenKind::RParen)?;
            self.cur.expect(&TokenKind::Semi)?;
            return Ok(BlockStmt::Pdl(if is_wait {
                PdlOp::Wait
            } else {
                PdlOp::Trigger
            }));
        }
        if self.cur.at_ident("async_copy") {
            return Ok(BlockStmt::AsyncCopy(self.parse_async_copy_stmt()?));
        }
        if self.cur.at_ident("async_commit") {
            self.cur.bump();
            self.cur.expect(&TokenKind::LParen)?;
            self.cur.expect(&TokenKind::RParen)?;
            self.cur.expect(&TokenKind::Semi)?;
            return Ok(BlockStmt::AsyncCopy(AsyncCopyOp::CommitGroup));
        }
        if self.cur.at_ident("async_wait") {
            self.cur.bump();
            self.cur.expect(&TokenKind::LParen)?;
            let pending = self.cur.expect_const_u32("async_wait pending count")?;
            self.cur.expect(&TokenKind::RParen)?;
            self.cur.expect(&TokenKind::Semi)?;
            return Ok(BlockStmt::AsyncCopy(AsyncCopyOp::WaitGroup { pending }));
        }
        if self.cur.at_ident("mma_tile") {
            return Ok(BlockStmt::MmaTile(self.parse_mma_tile_stmt()?));
        }
        if self.cur.at_ident("copy_tile") {
            if self.cur.peek_at(1).kind == TokenKind::LParen {
                return Ok(BlockStmt::CopyTile(self.parse_copy_tile_sugar()?));
            }
            return Ok(BlockStmt::CopyTile(self.parse_copy_tile_stmt()?));
        }
        if self.cur.at_ident("frag_zero") {
            return self.parse_frag_zero_stmt();
        }
        if self.cur.at_ident("mma_accum") {
            if self.cur.peek_at(1).kind == TokenKind::LParen {
                return Ok(BlockStmt::MmaAccum(self.parse_mma_accum_sugar()?));
            }
            return Ok(BlockStmt::MmaAccum(self.parse_mma_accum_stmt()?));
        }
        if self.cur.at_ident("frag_store") {
            if self.cur.peek_at(1).kind == TokenKind::LParen {
                return Ok(BlockStmt::FragStore(self.parse_frag_store_sugar()?));
            }
            return Ok(BlockStmt::FragStore(self.parse_frag_store_stmt()?));
        }
        self.parse_common_stmt::<BlockStmt>()
    }

    fn parse_lane_stmt(&mut self) -> Result<LaneStmt, ParseError> {
        if let TokenKind::Ident(ref kw) = self.cur.peek().kind
            && matches!(
                kw.as_str(),
                "sync"
                    | "pdl_wait"
                    | "pdl_trigger"
                    | "mma_tile"
                    | "copy_tile"
                    | "frag_zero"
                    | "mma_accum"
                    | "frag_store"
                    | "async_copy"
                    | "async_commit"
                    | "async_wait"
                    | "if_uniform"
                    | "for_uniform"
                    | "return"
                    | "shared"
            )
        {
            return Err(ParseError::new(
                self.cur.peek().span,
                format!(
                    "CTA-collective statement `{kw}` is illegal inside a lane-divergent (`lane_if` / `lane_for`) region"
                ),
            ));
        }
        if self.cur.at_ident("let") {
            return self.parse_lane_let_stmt();
        }
        if self.cur.at_ident("lane_if") || self.cur.at_ident("if") {
            return self.parse_lane_if_stmt();
        }
        if self.cur.at_ident("lane_for") || self.cur.at_ident("for") {
            self.cur.bump();
            let h = self.parse_for_header()?;
            let saved_vars = self.var_types.clone();
            self.var_types
                .insert(h.var.clone(), BlockType::Scalar(h.ty));
            let body = self.parse_scoped_stmts::<LaneStmt>()?;
            self.var_types = saved_vars;
            return Ok(LaneStmt::For {
                var: h.var,
                ty: h.ty,
                start: h.start,
                end: h.end,
                step: h.step,
                unroll: h.unroll,
                body,
            });
        }
        self.parse_common_stmt::<LaneStmt>()
    }

    fn parse_local_decl(&mut self) -> Result<(String, ScalarType, usize), ParseError> {
        self.cur.expect_keyword("local")?;
        let (name, _) = self.cur.expect_ident("local array name")?;
        self.cur.expect(&TokenKind::Colon)?;
        self.cur.expect(&TokenKind::LBracket)?;
        let elem_ty = self.expect_scalar_type("local array element type")?;
        self.cur.expect(&TokenKind::Semi)?;
        let len = eval_const_usize_tokens(&mut self.cur, self.v2_registry, "local array length")?;
        self.cur.expect(&TokenKind::RBracket)?;
        self.cur.expect(&TokenKind::Semi)?;
        self.buffers.insert(
            name.clone(),
            BufferBinding {
                space: MemSpace::Register,
                elem_ty,
            },
        );
        self.var_types
            .insert(name.clone(), BlockType::Array { elem: elem_ty, len });
        Ok((name, elem_ty, len))
    }

    fn parse_let_header(&mut self) -> Result<(String, Option<BlockType>), ParseError> {
        self.cur.expect_keyword("let")?;
        if self.cur.at_ident("mut") {
            self.cur.bump();
        }
        let (name, _) = self.cur.expect_ident("variable name")?;
        let explicit_ty = if self.cur.at(&TokenKind::Colon) {
            self.cur.bump();
            Some(self.expect_block_type("variable type")?)
        } else {
            None
        };
        self.cur.expect(&TokenKind::Eq)?;
        Ok((name, explicit_ty))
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
        let cond = self.parse_expr()?;
        self.cur.expect(&TokenKind::LBrace)?;
        if self.cur.at_ident("return") {
            let ret_span = self.cur.bump().span;
            self.cur.expect(&TokenKind::Semi)?;
            self.cur.expect(&TokenKind::RBrace)?;
            if self.cur.at_ident("else") {
                return Err(ParseError::new(
                    ret_span,
                    "`if_uniform (...) { return; }` cannot have an `else` branch",
                ));
            }
            return Ok(BlockStmt::UniformEarlyReturn { cond });
        }
        let saved = (
            self.var_types.clone(),
            self.tid_vars.clone(),
            self.buffers.clone(),
            self.tile_views.clone(),
            std::mem::take(&mut self.pending_block_stmts),
        );
        let mut then_body = Vec::new();
        while !self.cur.at(&TokenKind::RBrace) {
            self.parse_block_stmt_into(&mut then_body)?;
        }
        self.cur.expect(&TokenKind::RBrace)?;
        (
            self.var_types,
            self.tid_vars,
            self.buffers,
            self.tile_views,
            self.pending_block_stmts,
        ) = saved;

        let else_body = if self.cur.at_ident("else") {
            self.cur.bump();
            if self.cur.at_ident("if_uniform") {
                vec![self.parse_uniform_if()?]
            } else {
                self.parse_scoped_stmts::<BlockStmt>()?
            }
        } else {
            Vec::new()
        };
        Ok(BlockStmt::UniformIf {
            cond,
            then_body,
            else_body,
        })
    }

    fn parse_for_header(&mut self) -> Result<ForHeader, ParseError> {
        let (var, _) = self.cur.expect_ident("loop induction variable")?;
        let explicit_ty = if self.cur.at(&TokenKind::Colon) {
            self.cur.bump();
            Some(self.expect_scalar_type("loop variable type")?)
        } else {
            None
        };
        self.cur.expect_keyword("in")?;
        let start = self.parse_expr()?;
        self.cur.expect(&TokenKind::Dot)?;
        self.cur.expect(&TokenKind::Dot)?;
        let end = self.parse_expr()?;
        let ty = explicit_ty.unwrap_or_else(|| infer_for_loop_ty(&start, &self.var_types));

        let step = if self.cur.at_ident("step") {
            self.cur.bump();
            ForStep::Add(self.parse_expr()?)
        } else if self.cur.at_ident("shr") {
            self.cur.bump();
            ForStep::Shr(self.cur.expect_const_u32("shr shift amount")?)
        } else {
            default_step_for_ty(ty)
        };

        let unroll = if self.cur.at_ident("unroll") {
            self.cur.bump();
            if matches!(self.cur.peek().kind, TokenKind::Int(_)) {
                Some(self.cur.expect_const_u32("unroll factor")?)
            } else {
                Some(0)
            }
        } else {
            None
        };
        Ok(ForHeader {
            var,
            ty,
            start,
            end,
            step,
            unroll,
        })
    }

    fn parse_uniform_for(&mut self) -> Result<BlockStmt, ParseError> {
        self.cur.expect_keyword("for_uniform")?;
        let h = self.parse_for_header()?;
        let saved_vars = self.var_types.clone();
        self.var_types
            .insert(h.var.clone(), BlockType::Scalar(h.ty));
        let body = self.parse_scoped_stmts::<BlockStmt>()?;
        self.var_types = saved_vars;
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
        let cond = self.parse_expr()?;
        let prev_single = self.in_single_thread;
        self.in_single_thread = prev_single || cond_is_single_thread(&cond, &self.tid_vars);
        let then_body = self.parse_scoped_stmts::<LaneStmt>()?;
        self.in_single_thread = prev_single;

        if self.cur.at_ident("else") {
            self.cur.bump();
            let else_body = if self.cur.at_ident("lane_if") || self.cur.at_ident("if") {
                let prev_lane = self.in_lane_region;
                self.in_lane_region = true;
                let res = self.parse_lane_if_stmt();
                self.in_lane_region = prev_lane;
                vec![res?]
            } else {
                self.parse_scoped_stmts::<LaneStmt>()?
            };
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
        let h = self.parse_for_header()?;
        let saved_vars = self.var_types.clone();
        self.var_types
            .insert(h.var.clone(), BlockType::Scalar(h.ty));
        let body = self.parse_scoped_stmts::<LaneStmt>()?;
        self.var_types = saved_vars;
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

    fn parse_lane_if_stmt(&mut self) -> Result<LaneStmt, ParseError> {
        self.cur.bump(); // `lane_if` or `if`
        let cond = self.parse_expr()?;
        let prev_single = self.in_single_thread;
        self.in_single_thread = prev_single || cond_is_single_thread(&cond, &self.tid_vars);
        let then_body = self.parse_scoped_stmts::<LaneStmt>()?;
        self.in_single_thread = prev_single;
        let else_body = if self.cur.at_ident("else") {
            self.cur.bump();
            if self.cur.at_ident("lane_if") || self.cur.at_ident("if") {
                vec![self.parse_lane_if_stmt()?]
            } else {
                self.parse_scoped_stmts::<LaneStmt>()?
            }
        } else {
            Vec::new()
        };
        Ok(LaneStmt::If {
            cond,
            then_body,
            else_body,
        })
    }

    // ------------------------------------------------------------------------
    // Sync, Atomics, Memory & Tile/MMA Statements
    // ------------------------------------------------------------------------

    pub(super) fn parse_optional_kv_args(
        &mut self,
        what: &str,
        mut handle: impl FnMut(&mut Self, &str, Span) -> Result<(), ParseError>,
    ) -> Result<(), ParseError> {
        while self.cur.at(&TokenKind::Comma) {
            self.cur.bump();
            if self.cur.at(&TokenKind::RParen) {
                break;
            }
            let (opt, ospan) = self.cur.expect_ident(what)?;
            self.cur.expect(&TokenKind::Eq)?;
            handle(self, &opt, ospan)?;
        }
        Ok(())
    }

    fn parse_sync_stmt(&mut self) -> Result<BlockStmt, ParseError> {
        self.cur.expect_keyword("sync")?;
        self.cur.expect(&TokenKind::LParen)?;
        let (scope_s, scope_span) = self
            .cur
            .expect_ident("sync scope (`cta`, `warp`, `cluster`, or `device`)")?;
        let scope = match scope_s.as_str() {
            "cta" => SyncScope::Cta,
            "warp" => SyncScope::Warp,
            "cluster" => SyncScope::Cluster,
            "device" => SyncScope::Device,
            other => {
                return Err(ParseError::new(
                    scope_span,
                    format!(
                        "unknown sync scope `{other}`; expected `cta`, `warp`, `cluster`, or `device`"
                    ),
                ));
            }
        };
        self.cur.expect(&TokenKind::Comma)?;
        let (mem_s, mem_span) = self
            .cur
            .expect_ident("sync memory space (`shared`, `global`, or `none`)")?;
        let (mem_space, mut kind) = match mem_s.as_str() {
            "shared" => (MemSpace::Shared, SyncKind::ExecAndMem),
            "global" => (MemSpace::Global, SyncKind::ExecAndMem),
            "none" => (MemSpace::Shared, SyncKind::ExecOnly),
            "register" => (MemSpace::Register, SyncKind::ExecOnly),
            "constant" => (MemSpace::Constant, SyncKind::ExecOnly),
            other => {
                return Err(ParseError::new(
                    mem_span,
                    format!(
                        "unknown sync memory space `{other}`; expected `shared`, `global`, or `none`"
                    ),
                ));
            }
        };
        if self.cur.at(&TokenKind::Comma) {
            self.cur.bump();
            if !self.cur.at(&TokenKind::RParen) {
                let (kind_s, kind_span) = self
                    .cur
                    .expect_ident("sync kind (`exec_only`, `mem_only`, or `exec_and_mem`)")?;
                kind = match kind_s.as_str() {
                    "exec_only" => SyncKind::ExecOnly,
                    "mem_only" => SyncKind::MemOnly,
                    "exec_and_mem" => SyncKind::ExecAndMem,
                    other => {
                        return Err(ParseError::new(
                            kind_span,
                            format!(
                                "unknown sync kind `{other}`; expected `exec_only`, `mem_only`, or `exec_and_mem`"
                            ),
                        ));
                    }
                };
            }
        }
        self.cur.expect(&TokenKind::RParen)?;
        self.cur.expect(&TokenKind::Semi)?;
        Ok(BlockStmt::Sync(SyncOp {
            scope,
            mem_space,
            kind,
            synthesized: SynthesizedBarrier::default(),
        }))
    }

    #[expect(
        clippy::type_complexity,
        reason = "Returns parsed components of an AtomicRmw shared by BlockStmt and LaneStmt."
    )]
    fn parse_atomic_add_parts(
        &mut self,
    ) -> Result<
        (
            Option<String>,
            MemSpace,
            String,
            ScalarType,
            BlockExpr,
            BlockExpr,
            AtomicOp,
        ),
        ParseError,
    > {
        self.cur.expect_keyword("atomic_add")?;
        self.cur.expect(&TokenKind::LParen)?;
        let (space_s, space_span) = self
            .cur
            .expect_ident("atomic memory space (`shared` or `global`)")?;
        let space = match space_s.as_str() {
            "shared" => MemSpace::Shared,
            "global" => MemSpace::Global,
            other => {
                return Err(ParseError::new(
                    space_span,
                    format!("atomic_add space must be `shared` or `global`, found `{other}`"),
                ));
            }
        };
        self.cur.expect(&TokenKind::Comma)?;
        let (buf, buf_span) = self.cur.expect_ident("atomic target buffer")?;
        self.cur.expect(&TokenKind::LBracket)?;
        let index = self.parse_expr()?;
        self.cur.expect(&TokenKind::RBracket)?;
        self.cur.expect(&TokenKind::Comma)?;
        let value = self.parse_expr()?;
        if self.cur.at(&TokenKind::Comma) {
            self.cur.bump();
        }
        self.cur.expect(&TokenKind::RParen)?;
        let dst = if self.cur.at(&TokenKind::Arrow) {
            self.cur.bump();
            Some(self.cur.expect_ident("atomic destination variable")?.0)
        } else {
            None
        };
        self.cur.expect(&TokenKind::Semi)?;
        let binding = self.lookup_buffer(&buf, buf_span)?;
        Ok((
            dst,
            space,
            buf,
            binding.elem_ty,
            index,
            value,
            AtomicOp::Add,
        ))
    }

    fn parse_vec_store_stmt(&mut self) -> Result<VecLoadStore, ParseError> {
        self.cur.expect_keyword("vec_store")?;
        self.cur.expect(&TokenKind::Lt)?;
        let (vty, vspan) = self
            .cur
            .expect_ident("vector type (e.g. `u32x4`, `f32x4`)")?;
        let (elem_ty, lanes) = parse_vector_type_opt(&vty).ok_or_else(|| {
            ParseError::new(
                vspan,
                format!("invalid vector type `{vty}`; expected `<scalar>x<2|4|8>`"),
            )
        })?;
        self.cur.expect(&TokenKind::Gt)?;
        self.cur.expect(&TokenKind::LParen)?;
        let (buf, buf_span) = self.cur.expect_ident("vec_store target buffer")?;
        let binding = self.lookup_buffer(&buf, buf_span)?;
        self.cur.expect(&TokenKind::Comma)?;
        let index = self.parse_expr()?;
        self.cur.expect(&TokenKind::Comma)?;
        let value = self.parse_expr()?;
        let default_align = AlignProof::StaticMultiple(elem_ty.byte_size() * usize::from(lanes));
        let (align, label) =
            self.parse_optional_vec_opts(default_align, format!("vec_store_{buf}"))?;
        self.cur.expect(&TokenKind::RParen)?;
        self.cur.expect(&TokenKind::Semi)?;
        Ok(VecLoadStore {
            label,
            space: binding.space,
            buf,
            elem_ty,
            lanes,
            index,
            value: Some(value),
            align,
        })
    }

    pub(super) fn parse_optional_vec_opts(
        &mut self,
        default_align: AlignProof,
        default_label: String,
    ) -> Result<(AlignProof, String), ParseError> {
        let mut align = default_align;
        let mut label = default_label;
        self.parse_optional_kv_args("vector option (`align` or `label`)", |p, opt, ospan| {
            match opt {
                "align" => align = p.parse_align_proof()?,
                "label" => label = p.cur.expect_string("label string")?.0,
                other => {
                    return Err(ParseError::new(
                        ospan,
                        format!("unknown vector option `{other}`; expected `align` or `label`"),
                    ));
                }
            }
            Ok(())
        })?;
        Ok((align, label))
    }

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

    #[expect(
        clippy::type_complexity,
        reason = "Returns parsed fields of explicit `store<T>(...)` for BlockStmt and LaneStmt."
    )]
    fn parse_explicit_store_stmt(
        &mut self,
    ) -> Result<
        (
            MemSpace,
            String,
            ScalarType,
            BlockExpr,
            BlockExpr,
            AccessScope,
            AlignProof,
        ),
        ParseError,
    > {
        self.cur.expect_keyword("store")?;
        self.cur.expect(&TokenKind::Lt)?;
        let elem_ty = self.expect_scalar_type("store element type")?;
        self.cur.expect(&TokenKind::Gt)?;
        self.cur.expect(&TokenKind::LParen)?;
        let space = self.parse_mem_space()?;
        self.cur.expect(&TokenKind::Comma)?;
        let (buf, _) = self.cur.expect_ident("store target buffer")?;
        self.cur.expect(&TokenKind::Comma)?;
        let index = self.parse_expr()?;
        self.cur.expect(&TokenKind::Comma)?;
        let value = self.parse_expr()?;
        let mut scope =
            infer_default_access_scope(space, &index, &self.tid_vars, self.in_single_thread);
        let mut align = AlignProof::Unaligned;
        self.parse_optional_kv_args("store option (`scope` or `align`)", |p, opt, ospan| {
            match opt {
                "scope" => scope = p.parse_access_scope()?,
                "align" => align = p.parse_align_proof()?,
                other => {
                    return Err(ParseError::new(
                        ospan,
                        format!("unknown store option `{other}`; expected `scope` or `align`"),
                    ));
                }
            }
            Ok(())
        })?;
        self.cur.expect(&TokenKind::RParen)?;
        self.cur.expect(&TokenKind::Semi)?;
        Ok((space, buf, elem_ty, index, value, scope, align))
    }

    fn parse_async_copy_stmt(&mut self) -> Result<AsyncCopyOp, ParseError> {
        self.cur.expect_keyword("async_copy")?;
        self.cur.expect(&TokenKind::LParen)?;
        let (dst_shared, _) = self
            .cur
            .expect_ident("async_copy destination shared buffer")?;
        self.cur.expect(&TokenKind::LBracket)?;
        let dst_index = self.parse_expr()?;
        self.cur.expect(&TokenKind::RBracket)?;
        self.cur.expect(&TokenKind::Comma)?;
        let (src_global, _) = self.cur.expect_ident("async_copy source global buffer")?;
        self.cur.expect(&TokenKind::LBracket)?;
        let src_index = self.parse_expr()?;
        self.cur.expect(&TokenKind::RBracket)?;
        self.cur.expect(&TokenKind::Comma)?;
        let bytes = self.cur.expect_const_usize("async_copy byte count")?;
        let (align, label) = self.parse_optional_vec_opts(
            AlignProof::StaticMultiple(bytes),
            format!("async_copy_{dst_shared}_{src_global}"),
        )?;
        self.cur.expect(&TokenKind::RParen)?;
        self.cur.expect(&TokenKind::Semi)?;
        Ok(AsyncCopyOp::Copy {
            label,
            dst_shared,
            dst_index,
            src_global,
            src_index,
            bytes,
            align,
        })
    }

    fn mma_source_kind(&self, buf: &str) -> MmaSourceKind {
        if self.shared_names.contains(buf) {
            MmaSourceKind::SharedTile
        } else {
            MmaSourceKind::DeviceTensor
        }
    }

    #[expect(
        clippy::too_many_lines,
        reason = "Parses full 11-arg compute mma_tile plus optional direct_dst, fast, and guard clauses."
    )]
    fn parse_mma_tile_stmt(&mut self) -> Result<MmaTileOp, ParseError> {
        self.cur.expect_keyword("mma_tile")?;
        self.cur.expect(&TokenKind::Lt)?;
        let m = self.cur.expect_const_u32("MMA M")?;
        self.cur.expect(&TokenKind::Comma)?;
        let n = self.cur.expect_const_u32("MMA N")?;
        self.cur.expect(&TokenKind::Comma)?;
        let k = self.cur.expect_const_u32("MMA K")?;
        self.cur.expect(&TokenKind::Gt)?;
        self.cur.expect(&TokenKind::LParen)?;

        let (a_buf, a_span) = self.cur.expect_ident("MMA operand A buffer")?;
        let a_binding = self.lookup_buffer(&a_buf, a_span)?;
        let a_src = self.mma_source_kind(&a_buf);
        self.cur.expect(&TokenKind::Comma)?;

        let (b_buf, b_src, mut compute) = if matches!(self.cur.peek().kind, TokenKind::Ident(_))
            && self.cur.peek_at(1).kind == TokenKind::RParen
        {
            let (b_buf, _) = self.cur.expect_ident("MMA operand B buffer")?;
            let b_src = self.mma_source_kind(&b_buf);
            (b_buf, b_src, None)
        } else {
            let a_offset = self.parse_expr()?;
            self.cur.expect(&TokenKind::Comma)?;
            let lda = self.parse_expr()?;
            self.cur.expect(&TokenKind::Comma)?;
            let (b_buf, b_span) = self.cur.expect_ident("MMA operand B buffer")?;
            let b_binding = self.lookup_buffer(&b_buf, b_span)?;
            let b_src = self.mma_source_kind(&b_buf);
            self.cur.expect(&TokenKind::Comma)?;
            let b_offset = self.parse_expr()?;
            self.cur.expect(&TokenKind::Comma)?;
            let ldb = self.parse_expr()?;
            self.cur.expect(&TokenKind::Comma)?;
            let (c_shared, _) = self.cur.expect_ident("MMA accumulator C shared buffer")?;
            self.cur.expect(&TokenKind::Comma)?;
            let m_valid = self.parse_expr()?;
            self.cur.expect(&TokenKind::Comma)?;
            let n_valid = self.parse_expr()?;
            self.cur.expect(&TokenKind::Comma)?;
            let transpose_b = self.cur.expect_bool("transpose_b")?;
            self.cur.expect(&TokenKind::Comma)?;
            let zero_init_c = self.cur.expect_bool("zero_init")?;
            if self.cur.at(&TokenKind::Comma) {
                self.cur.bump();
            }
            (
                b_buf,
                b_src,
                Some(Box::new(TileMmaCompute {
                    c_shared,
                    direct_dst: None,
                    a_ty: a_binding.elem_ty,
                    b_ty: b_binding.elem_ty,
                    transpose_b,
                    lda,
                    ldb,
                    a_offset,
                    b_offset,
                    m_valid,
                    n_valid,
                    zero_init_c,
                })),
            )
        };
        self.cur.expect(&TokenKind::RParen)?;

        let mut label = format!("mma_{m}x{n}x{k}_{a_buf}_{b_buf}");
        let mut in_dynamic_loop = false;
        let mut fast_body = Vec::new();
        let mut tail_guard = MmaTailGuard::StaticallyFull;
        let mut ended_with_brace = false;

        loop {
            if self.cur.at_ident("direct_dst") {
                self.cur.bump();
                self.cur.expect(&TokenKind::LParen)?;
                let (dst_buf, dst_span) = self.cur.expect_ident("direct_dst buffer")?;
                let dst_binding = self.lookup_buffer(&dst_buf, dst_span)?;
                self.cur.expect(&TokenKind::Comma)?;
                let c_offset = self.parse_expr()?;
                self.cur.expect(&TokenKind::Comma)?;
                let ldc = self.parse_expr()?;
                self.cur.expect(&TokenKind::Comma)?;
                let add_inplace = self.cur.expect_bool("add_inplace")?;
                self.cur.expect(&TokenKind::RParen)?;
                if let Some(comp) = compute.as_deref_mut() {
                    comp.direct_dst = Some(TileMmaDirectDst {
                        dst_buf,
                        dst_ty: dst_binding.elem_ty,
                        ldc,
                        c_offset,
                        add_inplace,
                    });
                }
                ended_with_brace = false;
            } else if self.cur.at_ident("dynamic") {
                self.cur.bump();
                in_dynamic_loop = true;
                ended_with_brace = false;
            } else if self.cur.at_ident("label") {
                self.cur.bump();
                label = self.cur.expect_string("mma label")?.0;
                ended_with_brace = false;
            } else if self.cur.at_ident("fast") {
                self.cur.bump();
                fast_body = self.parse_scoped_stmts::<BlockStmt>()?;
                ended_with_brace = true;
            } else if self.cur.at_ident("guard") {
                self.cur.bump();
                let guard_cond = self.parse_expr()?;
                self.cur.expect_keyword("else")?;
                let tail_fallback = self.parse_scoped_stmts::<BlockStmt>()?;
                tail_guard = MmaTailGuard::UniformGuarded {
                    guard_cond,
                    tail_fallback,
                };
                ended_with_brace = true;
            } else {
                break;
            }
        }
        if ended_with_brace {
            if self.cur.at(&TokenKind::Semi) {
                self.cur.bump();
            }
        } else {
            self.cur.expect(&TokenKind::Semi)?;
        }

        Ok(MmaTileOp {
            label,
            m,
            n,
            k,
            a_src,
            b_src,
            a_buf,
            b_buf,
            in_dynamic_loop,
            compute,
            fast_body,
            tail_guard,
        })
    }

    fn parse_indexed_store(
        &mut self,
        buf: &str,
        span: Span,
    ) -> Result<(MemSpace, ScalarType, BlockExpr, BlockExpr, AccessScope), ParseError> {
        let binding = self.lookup_buffer(buf, span)?;
        self.cur.expect(&TokenKind::LBracket)?;
        let index = self.parse_expr()?;
        self.cur.expect(&TokenKind::RBracket)?;
        self.cur.expect(&TokenKind::Eq)?;
        let value = self.parse_expr()?;
        self.cur.expect(&TokenKind::Semi)?;
        let scope = infer_default_access_scope(
            binding.space,
            &index,
            &self.tid_vars,
            self.in_single_thread,
        );
        Ok((binding.space, binding.elem_ty, index, value, scope))
    }
}
