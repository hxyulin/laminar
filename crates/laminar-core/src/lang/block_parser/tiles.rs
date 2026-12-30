//! Explicit tile operations and matrix clauses. Each fragment ends at a
//! semicolon or the opening brace of a scoped body. Nested statements use
//! the regular block parser with its own lexical scope and event streams.

use crate::dsl::block_ir::{
    AlignProof, BlockStmt, BlockType, CopyTileOp, FragStoreOp, MmaAccumOp, MmaSourceKind,
    MmaTailGuard, MmaTileOp, ScalarType, SwizzleMode, TileMmaCompute, TileMmaDirectDst,
};

use super::{
    BlockExprSyntax, BlockParser, ParseError, Token, TokenKind as K,
    statement_events::{Events, StatementEvent},
};

/// Starting point for a saved tile statement fragment.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BlockTileRequest {
    /// Explicit tile copy.
    CopyTile,
    /// Initialize an accumulator fragment.
    FragZero,
    /// Multiply and accumulate into a register fragment.
    MmaAccum,
    /// Write a fragment to a buffer.
    FragStore,
    /// Short or full matrix operation, including its initial clauses.
    MmaTile,
    /// Further matrix clauses following a scoped body.
    MmaClause,
}

/// Operand and clause markers in source order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BlockTileEvent {
    /// Initial statement keyword.
    Head,
    /// Positional name, type or memory space.
    Ident,
    /// Start of a dimension expression.
    Constant,
    /// Positional boolean argument.
    Bool,
    /// An operand, limit or guard with expression-relative offsets.
    Expr(BlockExprSyntax),
    /// Named argument key.
    Option,
    /// Label clause.
    Label,
    /// Direct output clause.
    DirectDst,
    /// Dynamic loop flag.
    Dynamic,
    /// Fast implementation clause.
    Fast,
    /// Guarded fallback clause.
    Guard,
    /// Opening brace of a scoped body.
    Open,
    /// Final semicolon.
    Semi,
}

/// A tile statement fragment or a prefix preceding a syntax error.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BlockTileSyntax {
    /// Number of tokens including the final opening brace or semicolon on success.
    pub consumed: usize,
    /// Events paired with offsets relative to this fragment.
    pub events: Vec<(BlockTileEvent, usize)>,
    /// Report only after resolving the earlier operands and options.
    pub error: Option<ParseError>,
}

/// Parse a tile statement fragment from the token suffix including EOF.
pub type BlockTileParser<'a> =
    dyn Fn(&[Token], BlockTileRequest) -> Result<BlockTileSyntax, ParseError> + 'a;

use BlockTileEvent as E;
use BlockTileRequest as R;

impl StatementEvent for E {
    const NAME: &'static str = "tile";

    fn into_expr(self) -> Option<BlockExprSyntax> {
        match self {
            Self::Expr(expr) => Some(expr),
            _ => None,
        }
    }
}

type Tile = Events<E>;

impl Tile {
    fn begin(p: &BlockParser<'_>, request: R) -> Result<Self, ParseError> {
        let Some(parse) = p.v2_registry.block_tiles else {
            return Ok(Self::Rust);
        };
        let reply = parse(&p.cur.tokens[*p.cur.pos..], request)?;
        let mut events = Self::saved(&p.cur, reply.consumed, reply.events, reply.error)?;
        if request != R::MmaClause {
            events.take(&p.cur, E::Head)?;
        }
        Ok(events)
    }

    fn body(mut self, p: &mut BlockParser<'_>) -> Result<Vec<BlockStmt>, ParseError> {
        self.take(&p.cur, E::Open)?;
        // The scoped reader consumes the opening brace.
        self.finish(&p.cur, *p.cur.pos + 1)?;
        p.parse_scoped_block_stmts()
    }

    fn guard(mut self, p: &mut BlockParser<'_>) -> Result<MmaTailGuard, ParseError> {
        self.take(&p.cur, E::Guard)?;
        p.cur.expect_keyword("guard")?;
        let guard_cond = self.expr(p)?;
        p.cur.expect_keyword("else")?;
        let tail_fallback = self.body(p)?;
        Ok(MmaTailGuard::UniformGuarded {
            guard_cond,
            tail_fallback,
        })
    }
}

impl BlockParser<'_> {
    pub(super) fn parse_copy_tile_stmt(&mut self) -> Result<CopyTileOp, ParseError> {
        let mut events = Tile::begin(self, R::CopyTile)?;
        self.cur.expect_keyword("copy_tile")?;
        self.cur.expect(&K::Lt)?;
        events.take(&self.cur, E::Ident)?;
        let elem_ty = self.expect_scalar_type("copy_tile element type")?;
        self.cur.expect(&K::Comma)?;
        events.take(&self.cur, E::Constant)?;
        let rows = self.cur.expect_const_u32("copy_tile rows")?;
        self.cur.expect(&K::Comma)?;
        events.take(&self.cur, E::Constant)?;
        let cols = self.cur.expect_const_u32("copy_tile cols")?;
        self.cur.expect(&K::Gt)?;
        self.cur.expect(&K::LParen)?;
        events.take(&self.cur, E::Ident)?;
        let src_space = self.parse_mem_space()?;
        self.cur.expect(&K::Comma)?;
        events.take(&self.cur, E::Ident)?;
        let (src_buf, _) = self.cur.expect_ident("copy_tile source buffer")?;
        self.cur.expect(&K::Comma)?;
        let src_offset = events.expr(self)?;
        self.cur.expect(&K::Comma)?;
        let src_stride = events.expr(self)?;
        self.cur.expect(&K::Comma)?;
        events.take(&self.cur, E::Ident)?;
        let dst_space = self.parse_mem_space()?;
        self.cur.expect(&K::Comma)?;
        events.take(&self.cur, E::Ident)?;
        let (dst_buf, _) = self.cur.expect_ident("copy_tile destination buffer")?;
        self.cur.expect(&K::Comma)?;
        let dst_offset = events.expr(self)?;
        self.cur.expect(&K::Comma)?;
        let dst_stride = events.expr(self)?;
        let mut swizzle = SwizzleMode::None;
        let mut align = AlignProof::Unaligned;
        let mut row_limit = None;
        let mut col_limit = None;
        let mut label = format!("copy_tile_{src_buf}_to_{dst_buf}");
        while let Some((opt, ospan)) = events.next_option(self, E::Option, "copy_tile option")? {
            match opt.as_str() {
                "swizzle" => swizzle = self.parse_swizzle_mode()?,
                "align" => align = self.parse_align_proof()?,
                "row_limit" => row_limit = Some(events.expr(self)?),
                "col_limit" => col_limit = Some(events.expr(self)?),
                "label" => label = self.cur.expect_string("copy_tile label")?.0,
                other => {
                    return Err(ParseError::new(
                        ospan,
                        format!("unknown copy_tile option `{other}`"),
                    ));
                }
            }
        }
        self.cur.expect(&K::RParen)?;
        events.semi(self, E::Semi)?;
        Ok(CopyTileOp {
            label,
            src_space,
            src_buf,
            src_offset,
            src_stride,
            dst_space,
            dst_buf,
            dst_offset,
            dst_stride,
            elem_ty,
            rows,
            cols,
            swizzle,
            align,
            row_limit,
            col_limit,
        })
    }

    pub(super) fn parse_frag_zero_stmt(&mut self) -> Result<BlockStmt, ParseError> {
        let mut events = Tile::begin(self, R::FragZero)?;
        self.cur.expect_keyword("frag_zero")?;
        events.take(&self.cur, E::Ident)?;
        let (name, _) = self.cur.expect_ident("fragment accumulator name")?;
        self.cur.expect(&K::Colon)?;
        self.cur.expect_keyword("frag")?;
        self.cur.expect(&K::Lt)?;
        events.take(&self.cur, E::Ident)?;
        let elem_ty = self.expect_scalar_type("fragment element type")?;
        self.cur.expect(&K::Comma)?;
        events.take(&self.cur, E::Constant)?;
        let rows = self.cur.expect_const_u8("fragment rows")?;
        self.cur.expect(&K::Comma)?;
        events.take(&self.cur, E::Constant)?;
        let cols = self.cur.expect_const_u8("fragment cols")?;
        self.cur.expect(&K::Gt)?;
        events.semi(self, E::Semi)?;
        self.var_types.insert(
            name.clone(),
            BlockType::TileFragment {
                elem: elem_ty,
                rows,
                cols,
            },
        );
        Ok(BlockStmt::FragZero {
            name,
            rows,
            cols,
            elem_ty,
        })
    }

    pub(super) fn parse_mma_accum_stmt(&mut self) -> Result<MmaAccumOp, ParseError> {
        let mut events = Tile::begin(self, R::MmaAccum)?;
        self.cur.expect_keyword("mma_accum")?;
        self.cur.expect(&K::Lt)?;
        events.take(&self.cur, E::Constant)?;
        let m = self.cur.expect_const_u8("mma_accum M")?;
        self.cur.expect(&K::Comma)?;
        events.take(&self.cur, E::Constant)?;
        let n = self.cur.expect_const_u8("mma_accum N")?;
        self.cur.expect(&K::Comma)?;
        events.take(&self.cur, E::Constant)?;
        let k = self.cur.expect_const_u8("mma_accum K")?;
        self.cur.expect(&K::Gt)?;
        self.cur.expect(&K::LParen)?;
        events.take(&self.cur, E::Ident)?;
        let (acc, _) = self.cur.expect_ident("mma_accum accumulator")?;
        self.cur.expect(&K::Comma)?;
        events.take(&self.cur, E::Ident)?;
        let (a_buf, a_span) = self.cur.expect_ident("mma_accum A buffer")?;
        let mut a_ty = self
            .lookup_buffer(&a_buf, a_span)
            .map_or(ScalarType::F16, |b| b.elem_ty);
        self.cur.expect(&K::Comma)?;
        let a_offset = events.expr(self)?;
        self.cur.expect(&K::Comma)?;
        let a_stride = events.expr(self)?;
        self.cur.expect(&K::Comma)?;
        events.take(&self.cur, E::Ident)?;
        let (b_buf, b_span) = self.cur.expect_ident("mma_accum B buffer")?;
        let mut b_ty = self
            .lookup_buffer(&b_buf, b_span)
            .map_or(ScalarType::F16, |b| b.elem_ty);
        self.cur.expect(&K::Comma)?;
        let b_offset = events.expr(self)?;
        self.cur.expect(&K::Comma)?;
        let b_stride = events.expr(self)?;
        self.cur.expect(&K::Comma)?;
        events.take(&self.cur, E::Bool)?;
        let b_transposed = self.cur.expect_bool("b_transposed")?;
        let mut a_swizzle = SwizzleMode::None;
        let mut b_swizzle = SwizzleMode::None;
        let mut label = format!("mma_accum_{m}x{n}x{k}_{acc}");
        while let Some((opt, ospan)) = events.next_option(self, E::Option, "mma_accum option")? {
            match opt.as_str() {
                "a_ty" => a_ty = self.expect_scalar_type("a_ty")?,
                "b_ty" => b_ty = self.expect_scalar_type("b_ty")?,
                "a_swizzle" => a_swizzle = self.parse_swizzle_mode()?,
                "b_swizzle" => b_swizzle = self.parse_swizzle_mode()?,
                "label" => label = self.cur.expect_string("mma_accum label")?.0,
                other => {
                    return Err(ParseError::new(
                        ospan,
                        format!("unknown mma_accum option `{other}`"),
                    ));
                }
            }
        }
        self.cur.expect(&K::RParen)?;
        events.semi(self, E::Semi)?;
        Ok(MmaAccumOp {
            label,
            acc,
            a_buf,
            a_offset,
            a_stride,
            a_swizzle,
            a_ty,
            b_buf,
            b_offset,
            b_stride,
            b_swizzle,
            b_ty,
            b_transposed,
            m,
            n,
            k,
        })
    }

    pub(super) fn parse_frag_store_stmt(&mut self) -> Result<FragStoreOp, ParseError> {
        let mut events = Tile::begin(self, R::FragStore)?;
        self.cur.expect_keyword("frag_store")?;
        self.cur.expect(&K::Lt)?;
        events.take(&self.cur, E::Ident)?;
        let dst_ty = self.expect_scalar_type("frag_store dst_ty")?;
        self.cur.expect(&K::Comma)?;
        events.take(&self.cur, E::Constant)?;
        let m = self.cur.expect_const_u8("frag_store M")?;
        self.cur.expect(&K::Comma)?;
        events.take(&self.cur, E::Constant)?;
        let n = self.cur.expect_const_u8("frag_store N")?;
        self.cur.expect(&K::Gt)?;
        self.cur.expect(&K::LParen)?;
        events.take(&self.cur, E::Ident)?;
        let (src, _) = self.cur.expect_ident("frag_store source fragment")?;
        self.cur.expect(&K::Comma)?;
        events.take(&self.cur, E::Ident)?;
        let dst_space = self.parse_mem_space()?;
        self.cur.expect(&K::Comma)?;
        events.take(&self.cur, E::Ident)?;
        let (dst_buf, _) = self.cur.expect_ident("frag_store dst buffer")?;
        self.cur.expect(&K::Comma)?;
        let dst_offset = events.expr(self)?;
        self.cur.expect(&K::Comma)?;
        let dst_stride = events.expr(self)?;
        let mut row_limit = None;
        let mut col_limit = None;
        let mut label = format!("frag_store_{src}_to_{dst_buf}");
        while let Some((opt, ospan)) = events.next_option(self, E::Option, "frag_store option")? {
            match opt.as_str() {
                "row_limit" => row_limit = Some(events.expr(self)?),
                "col_limit" => col_limit = Some(events.expr(self)?),
                "label" => label = self.cur.expect_string("frag_store label")?.0,
                other => {
                    return Err(ParseError::new(
                        ospan,
                        format!("unknown frag_store option `{other}`"),
                    ));
                }
            }
        }
        self.cur.expect(&K::RParen)?;
        let guard = if events.at(&self.cur, &E::Guard, || self.cur.at_ident("guard"))? {
            let guard = events.guard(self)?;
            if self.cur.at(&K::Semi) {
                self.cur.bump();
            }
            Some(guard)
        } else {
            events.semi(self, E::Semi)?;
            None
        };
        Ok(FragStoreOp {
            label,
            src,
            dst_space,
            dst_buf,
            dst_offset,
            dst_stride,
            m,
            n,
            dst_ty,
            row_limit,
            col_limit,
            guard,
        })
    }

    fn mma_source_kind(&self, buf: &str) -> MmaSourceKind {
        if self.shared_names.contains(buf) {
            MmaSourceKind::SharedTile
        } else {
            MmaSourceKind::DeviceTensor
        }
    }

    pub(super) fn parse_mma_tile_stmt(&mut self) -> Result<MmaTileOp, ParseError> {
        let mut events = Tile::begin(self, R::MmaTile)?;
        self.cur.expect_keyword("mma_tile")?;
        self.cur.expect(&K::Lt)?;
        events.take(&self.cur, E::Constant)?;
        let m = self.cur.expect_const_u32("MMA M")?;
        self.cur.expect(&K::Comma)?;
        events.take(&self.cur, E::Constant)?;
        let n = self.cur.expect_const_u32("MMA N")?;
        self.cur.expect(&K::Comma)?;
        events.take(&self.cur, E::Constant)?;
        let k = self.cur.expect_const_u32("MMA K")?;
        self.cur.expect(&K::Gt)?;
        self.cur.expect(&K::LParen)?;

        events.take(&self.cur, E::Ident)?;
        let (a_buf, a_span) = self.cur.expect_ident("MMA operand A buffer")?;
        let a_binding = self.lookup_buffer(&a_buf, a_span)?;
        let a_src = self.mma_source_kind(&a_buf);
        self.cur.expect(&K::Comma)?;

        let (b_buf, b_src, compute) = if events.at(&self.cur, &E::Ident, || {
            matches!(self.cur.peek().kind, K::Ident(_)) && self.cur.peek_at(1).kind == K::RParen
        })? {
            events.take(&self.cur, E::Ident)?;
            let (b_buf, _) = self.cur.expect_ident("MMA operand B buffer")?;
            let b_src = self.mma_source_kind(&b_buf);
            (b_buf, b_src, None)
        } else {
            let a_offset = events.expr(self)?;
            self.cur.expect(&K::Comma)?;
            let lda = events.expr(self)?;
            self.cur.expect(&K::Comma)?;
            events.take(&self.cur, E::Ident)?;
            let (b_buf, b_span) = self.cur.expect_ident("MMA operand B buffer")?;
            let b_binding = self.lookup_buffer(&b_buf, b_span)?;
            let b_src = self.mma_source_kind(&b_buf);
            self.cur.expect(&K::Comma)?;
            let b_offset = events.expr(self)?;
            self.cur.expect(&K::Comma)?;
            let ldb = events.expr(self)?;
            self.cur.expect(&K::Comma)?;
            events.take(&self.cur, E::Ident)?;
            let (c_shared, _) = self.cur.expect_ident("MMA accumulator C shared buffer")?;
            self.cur.expect(&K::Comma)?;
            let m_valid = events.expr(self)?;
            self.cur.expect(&K::Comma)?;
            let n_valid = events.expr(self)?;
            self.cur.expect(&K::Comma)?;
            events.take(&self.cur, E::Bool)?;
            let transpose_b = self.cur.expect_bool("transpose_b")?;
            self.cur.expect(&K::Comma)?;
            events.take(&self.cur, E::Bool)?;
            let zero_init_c = self.cur.expect_bool("zero_init")?;
            if self.cur.at(&K::Comma) {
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
        self.cur.expect(&K::RParen)?;

        let mut op = MmaTileOp {
            label: format!("mma_{m}x{n}x{k}_{a_buf}_{b_buf}"),
            m,
            n,
            k,
            a_src,
            b_src,
            a_buf,
            b_buf,
            in_dynamic_loop: false,
            compute,
            fast_body: Vec::new(),
            tail_guard: MmaTailGuard::StaticallyFull,
        };
        self.mma_clauses(events, &mut op)?;
        Ok(op)
    }

    fn mma_clauses(&mut self, mut events: Tile, op: &mut MmaTileOp) -> Result<(), ParseError> {
        loop {
            if events.at(&self.cur, &E::DirectDst, || self.cur.at_ident("direct_dst"))? {
                events.take(&self.cur, E::DirectDst)?;
                self.cur.expect_keyword("direct_dst")?;
                self.cur.expect(&K::LParen)?;
                events.take(&self.cur, E::Ident)?;
                let (dst_buf, dst_span) = self.cur.expect_ident("direct_dst buffer")?;
                let dst_binding = self.lookup_buffer(&dst_buf, dst_span)?;
                self.cur.expect(&K::Comma)?;
                let c_offset = events.expr(self)?;
                self.cur.expect(&K::Comma)?;
                let ldc = events.expr(self)?;
                self.cur.expect(&K::Comma)?;
                events.take(&self.cur, E::Bool)?;
                let add_inplace = self.cur.expect_bool("add_inplace")?;
                self.cur.expect(&K::RParen)?;
                if let Some(comp) = op.compute.as_deref_mut() {
                    comp.direct_dst = Some(TileMmaDirectDst {
                        dst_buf,
                        dst_ty: dst_binding.elem_ty,
                        ldc,
                        c_offset,
                        add_inplace,
                    });
                }
                continue;
            }
            if events.at(&self.cur, &E::Dynamic, || self.cur.at_ident("dynamic"))? {
                events.take(&self.cur, E::Dynamic)?;
                self.cur.expect_keyword("dynamic")?;
                op.in_dynamic_loop = true;
                continue;
            }
            if events.at(&self.cur, &E::Label, || self.cur.at_ident("label"))? {
                events.take(&self.cur, E::Label)?;
                self.cur.expect_keyword("label")?;
                op.label = self.cur.expect_string("mma label")?.0;
                continue;
            }
            if events.at(&self.cur, &E::Fast, || self.cur.at_ident("fast"))? {
                events.take(&self.cur, E::Fast)?;
                self.cur.expect_keyword("fast")?;
                op.fast_body = events.body(self)?;
            } else if events.at(&self.cur, &E::Guard, || self.cur.at_ident("guard"))? {
                op.tail_guard = events.guard(self)?;
            } else {
                return events.semi(self, E::Semi);
            }

            // Only a scoped body may end the operation without a semicolon.
            if !matches!(&self.cur.peek().kind, K::Ident(s)
                if matches!(s.as_str(), "direct_dst" | "dynamic" | "label" | "fast" | "guard"))
            {
                if self.cur.at(&K::Semi) {
                    self.cur.bump();
                }
                return Ok(());
            }
            events = Tile::begin(self, R::MmaClause)?;
        }
    }
}
