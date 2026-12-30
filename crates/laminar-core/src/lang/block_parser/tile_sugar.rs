//! Typed `SharedTile<T, M, N [, swizzle = ...]>`, `TileView`, and ergonomic `copy_tile` /
//! `Frag` / `mma_accum` / `frag_store` sugar for `.lam` v2 `block { ... }` kernels.
//!
//! All sugar lowers directly to existing `BlockIr` nodes (`SharedAlloc`, `CopyTileOp`,
//! `BlockStmt::FragZero`, `MmaAccumOp`, `FragStoreOp`) so Passes 1–4, `eval_block_ir`, and all
//! backend emitters inherit full verification and hardware codegen with zero extra IR variants.

use crate::dsl::block_ir::{
    AlignProof, BlockBinaryOp, BlockExpr, BlockStmt, BlockType, CopyTileOp, FragStoreOp, MemSpace,
    MmaAccumOp, ScalarType, SharedAlloc, SwizzleMode,
};

use super::{
    super::v2::eval_comptime::{eval_const_u32_tokens, eval_const_usize_tokens},
    BlockExprSyntax, BlockParser, BufferBinding, ParseError, Span, Token, TokenKind,
    statement_events::{Events, StatementEvent},
};

/// The fragment begins at the type, constructor or operation keyword.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BlockViewRequest {
    /// Shared tile type and allocation options following the colon.
    SharedTile,
    /// View constructor following a binding's equals sign.
    TileView,
    /// Bidirectional copy between a shared tile and a subtile.
    CopyTile,
    /// Multiply shared tiles into a fragment.
    MmaAccum,
    /// Store a fragment into a subtile.
    FragStore,
    /// Initialize a typed fragment binding.
    FragZero,
}

/// Ordered markers and operands for one tile declaration or shorthand call.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BlockViewEvent {
    /// Type, constructor or operation keyword.
    Head,
    /// Element type, constructor method, buffer, shared tile or fragment.
    Ident,
    /// Dimension, allocation value or stage count evaluated at compile time.
    Constant,
    /// Positional or named view argument, or a subtile offset.
    Expr(BlockExprSyntax),
    /// Named argument key.
    Option,
    /// View name preceding a subtile selection.
    Subtile,
    /// Shared alignment keyword.
    Align,
    /// Shared byte offset keyword.
    Offset,
    /// Final semicolon.
    Semi,
}

/// A complete fragment or the valid prefix before a syntax error.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BlockViewSyntax {
    /// Number of tokens including the final semicolon on success.
    pub consumed: usize,
    /// Events paired with positions relative to the fragment head.
    pub events: Vec<(BlockViewEvent, usize)>,
    /// Report after resolving preceding operands in the enclosing scope.
    pub error: Option<ParseError>,
}

/// Parse one fragment from a token suffix including EOF.
pub type BlockViewParser<'a> =
    dyn Fn(&[Token], BlockViewRequest) -> Result<BlockViewSyntax, ParseError> + 'a;

use BlockViewEvent as E;
use BlockViewRequest as R;

impl StatementEvent for E {
    const NAME: &'static str = "view";

    fn into_expr(self) -> Option<BlockExprSyntax> {
        match self {
            Self::Expr(expr) => Some(expr),
            _ => None,
        }
    }
}

type View = Events<E>;

impl View {
    fn begin(p: &BlockParser<'_>, request: R) -> Result<Self, ParseError> {
        let Some(parse) = p.v2_registry.block_views else {
            return Ok(Self::Rust);
        };
        let reply = parse(&p.cur.tokens[*p.cur.pos..], request)?;
        let mut events = Self::saved(&p.cur, reply.consumed, reply.events, reply.error)?;
        events.take(&p.cur, E::Head)?;
        Ok(events)
    }

    fn ident(&mut self, p: &mut BlockParser<'_>, what: &str) -> Result<(String, Span), ParseError> {
        self.take(&p.cur, E::Ident)?;
        p.cur.expect_ident(what)
    }

    fn constant(&mut self, p: &mut BlockParser<'_>, what: &str) -> Result<u32, ParseError> {
        self.take(&p.cur, E::Constant)?;
        eval_const_u32_tokens(&mut p.cur, p.v2_registry, what)
    }
}

/// Compile-time layout metadata attached to a `shared s: SharedTile<T, M, N, swizzle = ...>;`
/// declaration.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct SharedTileMeta {
    pub(super) elem_ty: ScalarType,
    pub(super) rows: u32,
    pub(super) cols: u32,
    pub(super) swizzle: SwizzleMode,
}

/// Compile-time 2D view metadata attached to `let g_a = TileView::from_global(...);`.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct TileViewMeta {
    pub(super) space: MemSpace,
    pub(super) buf: String,
    pub(super) elem_ty: ScalarType,
    pub(super) rows: BlockExpr,
    pub(super) cols: BlockExpr,
    pub(super) stride: BlockExpr,
    pub(super) base_offset: BlockExpr,
}

struct SubtileSlice {
    view: TileViewMeta,
    row_off: BlockExpr,
    col_off: BlockExpr,
    tile_rows: u32,
    tile_cols: u32,
}

fn expr_is_zero(e: &BlockExpr) -> bool {
    matches!(e, BlockExpr::UIntLit(0, _) | BlockExpr::IntLit(0, _))
}

fn build_2d_offset(
    base: &BlockExpr,
    row_off: &BlockExpr,
    stride: &BlockExpr,
    col_off: &BlockExpr,
) -> BlockExpr {
    let row_term = if expr_is_zero(row_off) {
        None
    } else {
        Some(row_off.clone().bin(BlockBinaryOp::Mul, stride.clone()))
    };
    let mut acc = if expr_is_zero(base) {
        None
    } else {
        Some(base.clone())
    };
    for term in [
        row_term,
        if expr_is_zero(col_off) {
            None
        } else {
            Some(col_off.clone())
        },
    ]
    .into_iter()
    .flatten()
    {
        acc = Some(match acc {
            None => term,
            Some(prev) => prev.bin(BlockBinaryOp::Add, term),
        });
    }
    acc.unwrap_or_else(|| BlockExpr::u32_lit(0))
}

fn remaining_extent(total: &BlockExpr, offset: &BlockExpr) -> BlockExpr {
    if expr_is_zero(offset) {
        total.clone()
    } else {
        BlockExpr::select(
            offset.clone().bin(BlockBinaryOp::Lt, total.clone()),
            total.clone().bin(BlockBinaryOp::Sub, offset.clone()),
            BlockExpr::u32_lit(0),
        )
    }
}

impl BlockParser<'_> {
    /// Parses `SharedTile<T, M, N [, swizzle = xor(b, base, s) | none]>` after `shared name:`
    /// has already been consumed.
    pub(super) fn parse_shared_tile_after_colon(&mut self, name: String) -> Result<(), ParseError> {
        let mut events = View::begin(self, R::SharedTile)?;
        self.cur.expect_keyword("SharedTile")?;
        self.cur.expect(&TokenKind::Lt)?;
        events.take(&self.cur, E::Ident)?;
        let elem_ty = self.expect_scalar_type("SharedTile element type")?;
        self.cur.expect(&TokenKind::Comma)?;
        let rows = events.constant(self, "SharedTile rows")?;
        self.cur.expect(&TokenKind::Comma)?;
        let cols = events.constant(self, "SharedTile cols")?;

        let mut swizzle = SwizzleMode::None;
        while self.cur.at(&TokenKind::Comma) {
            self.cur.bump();
            if self.cur.at(&TokenKind::Gt) {
                break;
            }
            events.take(&self.cur, E::Option)?;
            let (opt, ospan) = self.cur.expect_ident("SharedTile option (`swizzle`)")?;
            self.cur.expect(&TokenKind::Eq)?;
            match opt.as_str() {
                "swizzle" => swizzle = self.parse_swizzle_mode()?,
                other => {
                    return Err(ParseError::new(
                        ospan,
                        format!("unknown `SharedTile` option `{other}`; expected `swizzle`"),
                    ));
                }
            }
        }
        self.cur.expect(&TokenKind::Gt)?;

        let mut align_bytes = elem_ty.byte_size().max(4);
        let mut explicit_offset: Option<usize> = None;
        while self.cur.at_ident("align") || self.cur.at_ident("offset") {
            if events.at(&self.cur, &E::Align, || self.cur.at_ident("align"))? {
                events.take(&self.cur, E::Align)?;
                self.cur.expect_keyword("align")?;
                events.take(&self.cur, E::Constant)?;
                align_bytes =
                    eval_const_usize_tokens(&mut self.cur, self.v2_registry, "shared alignment")?;
            } else {
                events.take(&self.cur, E::Offset)?;
                self.cur.expect_keyword("offset")?;
                events.take(&self.cur, E::Constant)?;
                explicit_offset = Some(eval_const_usize_tokens(
                    &mut self.cur,
                    self.v2_registry,
                    "shared byte offset",
                )?);
            }
        }
        // A constant scanner can include a stray token after an operand.
        // Diagnose that token before checking the saved terminal offset.
        if self.cur.at(&TokenKind::Semi) {
            events.take(&self.cur, E::Semi)?;
        }
        self.cur.expect(&TokenKind::Semi)?;
        events.finish(&self.cur, *self.cur.pos)?;

        let count = (rows as usize).saturating_mul(cols as usize);
        let offset_bytes = explicit_offset
            .unwrap_or_else(|| self.shared_cursor.next_multiple_of(align_bytes.max(1)));
        let end_bytes = offset_bytes.saturating_add(elem_ty.byte_size().saturating_mul(count));
        self.shared_cursor = self.shared_cursor.max(end_bytes);

        self.shared_names.insert(name.clone());
        self.buffers.insert(
            name.clone(),
            BufferBinding {
                space: MemSpace::Shared,
                elem_ty,
            },
        );
        self.shared_tiles.insert(
            name.clone(),
            SharedTileMeta {
                elem_ty,
                rows,
                cols,
                swizzle,
            },
        );
        self.shared_allocs.push(SharedAlloc {
            name,
            elem_ty,
            count,
            offset_bytes,
            align_bytes,
            init_values: None,
        });
        Ok(())
    }

    /// Parses `TileView::from_global(buf, rows = m, cols = k, stride = k [, offset = ...]);` or
    /// `TileView::from_shared(...)` after `let name = ` has been consumed, registering the view.
    #[expect(
        clippy::too_many_lines,
        reason = "Parses named and positional TileView::from_global/from_shared arguments with space validation."
    )]
    pub(super) fn parse_tile_view_binding(&mut self, var_name: String) -> Result<(), ParseError> {
        let mut events = View::begin(self, R::TileView)?;
        self.cur.expect_keyword("TileView")?;
        self.cur.bump_colon_colon()?;
        let (ctor, cspan) = events.ident(
            self,
            "TileView constructor (`from_global` or `from_shared`)",
        )?;
        let expected_space = match ctor.as_str() {
            "from_global" => MemSpace::Global,
            "from_shared" => MemSpace::Shared,
            other => {
                return Err(ParseError::new(
                    cspan,
                    format!(
                        "unknown `TileView::{other}`; expected `TileView::from_global` or `TileView::from_shared`"
                    ),
                ));
            }
        };
        self.cur.expect(&TokenKind::LParen)?;
        let (buf, bspan) = events.ident(self, "TileView buffer name")?;
        let binding = self.lookup_buffer(&buf, bspan)?;
        if binding.space != expected_space {
            return Err(ParseError::new(
                bspan,
                format!(
                    "`TileView::{ctor}` expects a {:?} buffer, but `{buf}` is in {:?}",
                    expected_space, binding.space
                ),
            ));
        }

        let mut rows: Option<BlockExpr> = None;
        let mut cols: Option<BlockExpr> = None;
        let mut stride: Option<BlockExpr> = None;
        let mut base_offset = BlockExpr::u32_lit(0);
        let mut pos_idx = 0usize;

        while self.cur.at(&TokenKind::Comma) {
            self.cur.bump();
            if self.cur.at(&TokenKind::RParen) {
                break;
            }
            if events.at(&self.cur, &E::Option, || {
                matches!(self.cur.peek().kind, TokenKind::Ident(_))
                    && self.cur.peek_next().kind == TokenKind::Eq
            })? {
                events.take(&self.cur, E::Option)?;
                let (key, kspan) = self.cur.expect_ident("TileView named argument")?;
                self.cur.expect(&TokenKind::Eq)?;
                let val = events.expr(self)?;
                match key.as_str() {
                    "rows" => rows = Some(val),
                    "cols" => cols = Some(val),
                    "stride" => stride = Some(val),
                    "offset" => base_offset = val,
                    other => {
                        return Err(ParseError::new(
                            kspan,
                            format!(
                                "unknown `TileView::{ctor}` argument `{other}`; expected `rows`, `cols`, `stride`, or `offset`"
                            ),
                        ));
                    }
                }
            } else {
                let val = events.expr(self)?;
                match pos_idx {
                    0 => rows = Some(val),
                    1 => cols = Some(val),
                    2 => stride = Some(val),
                    3 => base_offset = val,
                    _ => {
                        return Err(ParseError::new(
                            cspan,
                            format!("too many positional arguments to `TileView::{ctor}`"),
                        ));
                    }
                }
                pos_idx += 1;
            }
        }
        self.cur.expect(&TokenKind::RParen)?;
        events.semi(self, E::Semi)?;

        let Some(rows) = rows else {
            return Err(ParseError::new(
                cspan,
                format!("`TileView::{ctor}` requires `rows = ...`"),
            ));
        };
        let Some(cols) = cols else {
            return Err(ParseError::new(
                cspan,
                format!("`TileView::{ctor}` requires `cols = ...`"),
            ));
        };
        let stride = stride.unwrap_or_else(|| cols.clone());

        self.tile_views.insert(
            var_name,
            TileViewMeta {
                space: binding.space,
                buf,
                elem_ty: binding.elem_ty,
                rows,
                cols,
                stride,
                base_offset,
            },
        );
        Ok(())
    }

    fn parse_subtile_expr(
        &mut self,
        events: &mut View,
        default_dims: Option<(u32, u32)>,
    ) -> Result<SubtileSlice, ParseError> {
        events.take(&self.cur, E::Subtile)?;
        let (view_name, vspan) = self.cur.expect_ident("TileView variable name")?;
        let Some(view) = self.tile_views.get(&view_name).cloned() else {
            return Err(ParseError::new(
                vspan,
                format!(
                    "undeclared `TileView` `{view_name}` (create with `let {view_name} = TileView::from_global(...)`)"
                ),
            ));
        };
        self.cur.expect(&TokenKind::Dot)?;
        self.cur.expect_keyword("subtile")?;
        self.cur.expect(&TokenKind::LParen)?;
        let row_off = events.expr(self)?;
        self.cur.expect(&TokenKind::Comma)?;
        let col_off = events.expr(self)?;
        let (tile_rows, tile_cols) = if self.cur.at(&TokenKind::Comma) {
            self.cur.bump();
            let tr = events.constant(self, "subtile rows")?;
            self.cur.expect(&TokenKind::Comma)?;
            let tc = events.constant(self, "subtile cols")?;
            if self.cur.at(&TokenKind::Comma) {
                self.cur.bump();
            }
            (tr, tc)
        } else if let Some(dims) = default_dims {
            dims
        } else {
            return Err(ParseError::new(
                vspan,
                "`.subtile(row_off, col_off, rows, cols)` requires explicit tile dimensions here",
            ));
        };
        self.cur.expect(&TokenKind::RParen)?;
        Ok(SubtileSlice {
            view,
            row_off,
            col_off,
            tile_rows,
            tile_cols,
        })
    }

    /// Parses ergonomic `copy_tile(smem_a, g_a.subtile(row, col, BM, BK) [, stages = 3, align = ..., label = "..."]);`
    /// (called when `copy_tile` is followed by `(` instead of `<`).
    #[expect(
        clippy::too_many_lines,
        reason = "Desugars bidirectional copy_tile(SharedTile, TileView.subtile) with swizzle and auto bounds."
    )]
    pub(super) fn parse_copy_tile_sugar(&mut self) -> Result<CopyTileOp, ParseError> {
        let mut events = View::begin(self, R::CopyTile)?;
        self.cur.expect_keyword("copy_tile")?;
        self.cur.expect(&TokenKind::LParen)?;

        // Case 1: `copy_tile(smem_tile, g_view.subtile(...), ...)` (Global -> Shared)
        // Case 2: `copy_tile(g_view.subtile(...), smem_tile, ...)` (Shared -> Global)
        let first_is_subtile = events.at(&self.cur, &E::Subtile, || {
            self.cur.peek_at(1).kind == TokenKind::Dot
        })?;
        let (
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
            row_limit,
            col_limit,
        ) = if first_is_subtile {
            let dst_sub = self.parse_subtile_expr(&mut events, None)?;
            self.cur.expect(&TokenKind::Comma)?;
            let (smem_name, sspan) = events.ident(self, "SharedTile name")?;
            let Some(&tile) = self.shared_tiles.get(&smem_name) else {
                return Err(ParseError::new(
                    sspan,
                    format!(
                        "`{smem_name}` is not a `SharedTile` (declare `shared {smem_name}: SharedTile<...>;`)"
                    ),
                ));
            };
            if tile.rows != dst_sub.tile_rows || tile.cols != dst_sub.tile_cols {
                return Err(ParseError::new(
                    sspan,
                    format!(
                        "SharedTile `{smem_name}` ({}x{}) does not match subtile ({}x{})",
                        tile.rows, tile.cols, dst_sub.tile_rows, dst_sub.tile_cols
                    ),
                ));
            }
            let dst_off = build_2d_offset(
                &dst_sub.view.base_offset,
                &dst_sub.row_off,
                &dst_sub.view.stride,
                &dst_sub.col_off,
            );
            (
                MemSpace::Shared,
                smem_name,
                BlockExpr::u32_lit(0),
                BlockExpr::u32_lit(tile.cols),
                dst_sub.view.space,
                dst_sub.view.buf.clone(),
                dst_off,
                dst_sub.view.stride.clone(),
                tile.elem_ty,
                tile.rows,
                tile.cols,
                tile.swizzle,
                Some(remaining_extent(&dst_sub.view.rows, &dst_sub.row_off)),
                Some(remaining_extent(&dst_sub.view.cols, &dst_sub.col_off)),
            )
        } else {
            let (smem_name, sspan) = events.ident(self, "SharedTile destination name")?;
            let Some(&tile) = self.shared_tiles.get(&smem_name) else {
                return Err(ParseError::new(
                    sspan,
                    format!(
                        "`{smem_name}` is not a `SharedTile` (declare `shared {smem_name}: SharedTile<...>;`)"
                    ),
                ));
            };
            self.cur.expect(&TokenKind::Comma)?;
            let src_sub = self.parse_subtile_expr(&mut events, Some((tile.rows, tile.cols)))?;
            if tile.rows != src_sub.tile_rows || tile.cols != src_sub.tile_cols {
                return Err(ParseError::new(
                    sspan,
                    format!(
                        "SharedTile `{smem_name}` ({}x{}) does not match subtile ({}x{})",
                        tile.rows, tile.cols, src_sub.tile_rows, src_sub.tile_cols
                    ),
                ));
            }
            let src_off = build_2d_offset(
                &src_sub.view.base_offset,
                &src_sub.row_off,
                &src_sub.view.stride,
                &src_sub.col_off,
            );
            (
                src_sub.view.space,
                src_sub.view.buf.clone(),
                src_off,
                src_sub.view.stride.clone(),
                MemSpace::Shared,
                smem_name,
                BlockExpr::u32_lit(0),
                BlockExpr::u32_lit(tile.cols),
                tile.elem_ty,
                tile.rows,
                tile.cols,
                tile.swizzle,
                Some(remaining_extent(&src_sub.view.rows, &src_sub.row_off)),
                Some(remaining_extent(&src_sub.view.cols, &src_sub.col_off)),
            )
        };

        let mut align = AlignProof::Unaligned;
        let mut label = format!("copy_tile_{src_buf}_to_{dst_buf}");
        while let Some((opt, ospan)) = events.next_option(self, E::Option, "copy_tile option")? {
            match opt.as_str() {
                "stages" => {
                    let s = events.constant(self, "copy_tile stages")?;
                    if s == 0 {
                        return Err(ParseError::new(ospan, "copy_tile `stages` must be >= 1"));
                    }
                }
                "align" => align = self.parse_align_proof()?,
                "label" => label = self.cur.expect_string("copy_tile label")?.0,
                other => {
                    return Err(ParseError::new(
                        ospan,
                        format!(
                            "unknown copy_tile option `{other}`; expected `stages`, `align`, or `label`"
                        ),
                    ));
                }
            }
        }
        self.cur.expect(&TokenKind::RParen)?;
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

    /// Parses ergonomic `mma_accum(acc, smem_a, smem_b [, b_transposed = true, label = "..."]);`
    /// (called when `mma_accum` is followed by `(` instead of `<`).
    pub(super) fn parse_mma_accum_sugar(&mut self) -> Result<MmaAccumOp, ParseError> {
        let mut events = View::begin(self, R::MmaAccum)?;
        let kw_span = self.cur.expect_keyword("mma_accum")?;
        self.cur.expect(&TokenKind::LParen)?;
        let (acc, acc_span) = events.ident(self, "mma_accum fragment accumulator")?;
        let Some(BlockType::TileFragment {
            rows: m, cols: n, ..
        }) = self.var_types.get(&acc).copied()
        else {
            return Err(ParseError::new(
                acc_span,
                format!(
                    "`{acc}` is not a declared `Frag<T, M, N>` accumulator (declare with `let mut {acc}: Frag<f32, M, N> = frag_zero();`)"
                ),
            ));
        };
        self.cur.expect(&TokenKind::Comma)?;
        let (a_buf, a_span) = events.ident(self, "mma_accum A SharedTile")?;
        let Some(&a_tile) = self.shared_tiles.get(&a_buf) else {
            return Err(ParseError::new(
                a_span,
                format!("`{a_buf}` is not a `SharedTile`"),
            ));
        };
        self.cur.expect(&TokenKind::Comma)?;
        let (b_buf, b_span) = events.ident(self, "mma_accum B SharedTile")?;
        let Some(&b_tile) = self.shared_tiles.get(&b_buf) else {
            return Err(ParseError::new(
                b_span,
                format!("`{b_buf}` is not a `SharedTile`"),
            ));
        };

        let k = u8::try_from(a_tile.cols).map_err(|_| {
            ParseError::new(
                a_span,
                format!(
                    "SharedTile `{a_buf}` K dimension {} exceeds u8",
                    a_tile.cols
                ),
            )
        })?;
        // Default `b_transposed`: true if B is [N, K] (row-major transposed B), false if [K, N].
        let mut b_transposed = b_tile.rows == u32::from(n) && b_tile.cols == u32::from(k);
        let mut label = format!("mma_accum_{m}x{n}x{k}_{acc}");
        while let Some((opt, ospan)) = events.next_option(self, E::Option, "mma_accum option")? {
            match opt.as_str() {
                "b_transposed" => b_transposed = self.cur.expect_bool("b_transposed")?,
                "label" => label = self.cur.expect_string("mma_accum label")?.0,
                other => {
                    return Err(ParseError::new(
                        ospan,
                        format!(
                            "unknown mma_accum option `{other}`; expected `b_transposed` or `label`"
                        ),
                    ));
                }
            }
        }
        self.cur.expect(&TokenKind::RParen)?;
        events.semi(self, E::Semi)?;

        if a_tile.rows != u32::from(m) {
            return Err(ParseError::new(
                kw_span,
                format!(
                    "mma_accum `{acc}` M={m} does not match SharedTile `{a_buf}` rows={}",
                    a_tile.rows
                ),
            ));
        }
        Ok(MmaAccumOp {
            label,
            acc,
            a_buf,
            a_offset: BlockExpr::u32_lit(0),
            a_stride: BlockExpr::u32_lit(a_tile.cols),
            a_swizzle: a_tile.swizzle,
            a_ty: a_tile.elem_ty,
            b_buf,
            b_offset: BlockExpr::u32_lit(0),
            b_stride: BlockExpr::u32_lit(b_tile.cols),
            b_swizzle: b_tile.swizzle,
            b_ty: b_tile.elem_ty,
            b_transposed,
            m,
            n,
            k,
        })
    }

    /// Parses ergonomic `frag_store(acc, g_c.subtile(row, col [, M, N]) [, label = "..."]);`
    /// (called when `frag_store` is followed by `(` instead of `<`).
    pub(super) fn parse_frag_store_sugar(&mut self) -> Result<FragStoreOp, ParseError> {
        let mut events = View::begin(self, R::FragStore)?;
        self.cur.expect_keyword("frag_store")?;
        self.cur.expect(&TokenKind::LParen)?;
        let (src, src_span) = events.ident(self, "frag_store fragment source")?;
        let Some(BlockType::TileFragment {
            rows: m, cols: n, ..
        }) = self.var_types.get(&src).copied()
        else {
            return Err(ParseError::new(
                src_span,
                format!("`{src}` is not a declared `Frag<T, M, N>` accumulator"),
            ));
        };
        self.cur.expect(&TokenKind::Comma)?;
        let dst_sub = self.parse_subtile_expr(&mut events, Some((u32::from(m), u32::from(n))))?;
        let mut label = format!("frag_store_{src}_to_{}", dst_sub.view.buf);
        while let Some((opt, ospan)) = events.next_option(self, E::Option, "frag_store option")? {
            match opt.as_str() {
                "label" => label = self.cur.expect_string("frag_store label")?.0,
                other => {
                    return Err(ParseError::new(
                        ospan,
                        format!("unknown frag_store option `{other}`; expected `label`"),
                    ));
                }
            }
        }
        self.cur.expect(&TokenKind::RParen)?;
        events.semi(self, E::Semi)?;

        let dst_offset = build_2d_offset(
            &dst_sub.view.base_offset,
            &dst_sub.row_off,
            &dst_sub.view.stride,
            &dst_sub.col_off,
        );
        Ok(FragStoreOp {
            label,
            src,
            dst_space: dst_sub.view.space,
            dst_buf: dst_sub.view.buf.clone(),
            dst_offset,
            dst_stride: dst_sub.view.stride.clone(),
            m,
            n,
            dst_ty: dst_sub.view.elem_ty,
            row_limit: Some(remaining_extent(&dst_sub.view.rows, &dst_sub.row_off)),
            col_limit: Some(remaining_extent(&dst_sub.view.cols, &dst_sub.col_off)),
            guard: None,
        })
    }

    /// Parses `let [mut] acc: Frag<T, M, N> = frag_zero();` once `name` and `explicit_ty` have
    /// already been parsed by `parse_let_header`.
    pub(super) fn finish_frag_zero_let(
        &mut self,
        name: String,
        explicit_ty: Option<BlockType>,
        span: Span,
    ) -> Result<BlockStmt, ParseError> {
        let events = View::begin(self, R::FragZero)?;
        self.cur.expect_keyword("frag_zero")?;
        self.cur.expect(&TokenKind::LParen)?;
        self.cur.expect(&TokenKind::RParen)?;
        events.semi(self, E::Semi)?;
        let Some(BlockType::TileFragment {
            elem: elem_ty,
            rows,
            cols,
        }) = explicit_ty
        else {
            return Err(ParseError::new(
                span,
                format!(
                    "`let {name} = frag_zero();` requires an explicit `: Frag<T, M, N>` type annotation"
                ),
            ));
        };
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

    pub(super) fn parse_swizzle_mode(&mut self) -> Result<SwizzleMode, ParseError> {
        let (kw, span) = self.cur.expect_ident("swizzle mode (`none` or `xor`)")?;
        match kw.as_str() {
            "none" => Ok(SwizzleMode::None),
            "xor" => {
                self.cur.expect(&TokenKind::LParen)?;
                let bits = self.cur.expect_const_u8("swizzle bits")?;
                self.cur.expect(&TokenKind::Comma)?;
                let base = self.cur.expect_const_u8("swizzle base")?;
                self.cur.expect(&TokenKind::Comma)?;
                let shift = self.cur.expect_const_u8("swizzle shift")?;
                self.cur.expect(&TokenKind::RParen)?;
                Ok(SwizzleMode::Xor { bits, base, shift })
            }
            other => Err(ParseError::new(
                span,
                format!(
                    "unknown swizzle mode `{other}`; expected `none` or `xor(bits, base, shift)`"
                ),
            )),
        }
    }
}
