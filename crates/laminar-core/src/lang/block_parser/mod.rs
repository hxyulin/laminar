//! Direct `.lam` `block { ... }` frontend parser for Laminar's [`BlockKernel`] (`BlockIr`).
//!
//! Enables authoring CTA-level GPU/CPU kernels directly in `.lam` with:
//! - Typed parameter ABIs (`act`, `weight`, `meta`, `out`, `scratch`, `state`, `param`)
//! - Auto-aligned `shared` memory allocations and thread-private `local` arrays
//! - Statically separated uniformity control flow (`if_uniform`, `for_uniform`, `lane_if`,
//!   `lane_for`, `comptime_if`, `comptime_for`) making divergent barriers unrepresentable
//! - Full `BlockIr` intrinsic coverage: `sync`, `block_reduce_{sum,max,min}`,
//!   `warp_reduce_{sum,max,min}`, `warp_shuffle_xor`, `atomic_add`, `dot4_i8`, `vec_load` /
//!   `vec_store`, `quant_read`, `async_copy` / `async_commit` / `async_wait`, `mma_tile`,
//!   `pdl_wait` / `pdl_trigger`, codecs, bitcasts, casts, and math ops.

mod exprs;
mod stmts;
#[cfg(test)]
mod tests;
mod tile_sugar;
mod v2_inline;

use std::{
    collections::{BTreeMap, BTreeSet},
    sync::LazyLock,
};

use crate::dsl::{
    KernelArgSpec, MemLayout, PdlPolicy, PdlTrigger, QuantEncoding,
    abi::{KernelAbi, KernelAbiParam, ScalarParam},
    block_ir::{
        BlockBinaryOp, BlockBuiltin, BlockExpr, BlockKernel, BlockStmt, BlockType, BlockUnaryOp,
        CodecConvertOp, ForStep, LaunchGeometry, MemSpace, ScalarType, SharedAlloc,
    },
    memory_model::AccessScope,
};

use super::{
    ParseError, Span,
    cursor::{TokenCursor, parse_arg_role},
    lexer::{Token, TokenKind, tokenize},
    parser::default_read_only,
    v2::{
        V2Registry,
        eval_comptime::{eval_const_u32_tokens, eval_const_usize_tokens},
    },
};

use tile_sugar::{SharedTileMeta, TileViewMeta};

static EMPTY_V2_REGISTRY: LazyLock<V2Registry> = LazyLock::new(V2Registry::default);

/// Parses a single `.lam` `kernel ... { block { ... } [schedule { ... }] }` definition directly
/// into a [`BlockKernel`].
pub fn parse_block_kernel_source(src: &str) -> anyhow::Result<BlockKernel> {
    let tokens = tokenize(src)?;
    let mut pos = 0usize;
    let kernel = parse_block_kernel_from_tokens(&tokens, &mut pos)?;
    if tokens[pos.min(tokens.len() - 1)].kind != TokenKind::Eof {
        let tok = &tokens[pos.min(tokens.len() - 1)];
        return Err(ParseError::new(
            tok.span,
            format!(
                "unexpected trailing token {} after `kernel` definition",
                tok.kind.describe()
            ),
        )
        .into());
    }
    Ok(kernel)
}

/// Parses a `.lam` `kernel <name>(...) { block { ... } [schedule { ... }] }` starting at `*pos`
/// inside an existing token stream.
///
/// Designed for direct integration into `lang/parser.rs` (`KernelBody::BlockKernel`).
pub fn parse_block_kernel_from_tokens(
    tokens: &[Token],
    pos: &mut usize,
) -> Result<BlockKernel, ParseError> {
    let mut inline_counter = 0usize;
    let mut p = BlockParser::new(tokens, pos, &EMPTY_V2_REGISTRY, &mut inline_counter);
    p.parse_kernel()
}

/// Parses `{ shared ...; <block_stmts> }` with access to module-level `.lam` v2 functions & codecs.
pub(super) fn parse_block_body_from_tokens_with_v2(
    tokens: &[Token],
    pos: &mut usize,
    abi: &KernelAbi,
    v2_registry: &V2Registry,
) -> Result<(Vec<SharedAlloc>, Vec<BlockStmt>), ParseError> {
    let mut inline_counter = 0usize;
    let mut p = BlockParser::new(tokens, pos, v2_registry, &mut inline_counter);
    p.seed_abi_bindings(abi);
    let body = p.parse_top_block_body()?;
    Ok((p.shared_allocs, body))
}

/// Parses a `block`-kernel `schedule { ... }` block with `.lam` v2 `comptime fn` evaluation.
pub(super) fn parse_block_schedule_from_tokens_with_v2(
    tokens: &[Token],
    pos: &mut usize,
    launch: &mut LaunchGeometry,
    pdl: &mut PdlPolicy,
    v2_registry: &V2Registry,
) -> Result<(), ParseError> {
    let mut inline_counter = 0usize;
    let mut p = BlockParser::new(tokens, pos, v2_registry, &mut inline_counter);
    p.parse_schedule(launch, pdl)
}

/// Builds a canonical [`crate::dsl::TileSchedule`] synchronized with a [`BlockKernel`]'s
/// [`LaunchGeometry`] and [`PdlPolicy`].
#[must_use]
pub(super) fn tile_schedule_from_block_kernel(bk: &BlockKernel) -> crate::dsl::TileSchedule {
    let block_threads = bk
        .launch
        .block_dim
        .iter()
        .copied()
        .fold(1u32, u32::saturating_mul)
        .max(32);
    let reduce_scope = if bk.launch.cluster_size > 1 {
        crate::dsl::ReduceScope::Cluster {
            size: u8::try_from(bk.launch.cluster_size).unwrap_or(8),
        }
    } else {
        crate::dsl::ReduceScope::Warp
    };
    crate::dsl::TileSchedule {
        block_threads,
        rows_per_warp: 1,
        tile_m: 1,
        tile_n: 1,
        tile_k: 1,
        split_k: 1,
        vec_bytes: 16,
        unroll: 1,
        load_policy: crate::dsl::LoadPolicy::CachedCa,
        stages: 1,
        preload_stages: 0,
        pdl: bk.pdl,
        reduce_scope,
        mma: crate::dsl::MmaInst::None,
        staging: crate::dsl::StagingMode::Smem,
        k_reduce: crate::dsl::KReductionOrder::Default,
        l2_swizzle: crate::dsl::L2Swizzle::None,
        warp_spec: crate::dsl::WarpSpecialize::None,
        occupancy: crate::dsl::OccupancyContract {
            min_blocks_per_sm: bk.launch.min_blocks_per_sm,
            ..crate::dsl::OccupancyContract::default()
        },
        transforms: Vec::new(),
    }
}

// ============================================================================
// Shared Helpers (also used by `block_printer` for lossless minimal printing)
// ============================================================================

/// Canonical `.lam` type name for a [`ScalarType`].
#[must_use]
pub(super) const fn scalar_type_name(ty: ScalarType) -> &'static str {
    match ty {
        ScalarType::Bool => "bool",
        ScalarType::I8 => "i8",
        ScalarType::U8 => "u8",
        ScalarType::Fp8E4m3 => "fp8_e4m3",
        ScalarType::I16 => "i16",
        ScalarType::U16 => "u16",
        ScalarType::I32 => "i32",
        ScalarType::U32 => "u32",
        ScalarType::I64 => "i64",
        ScalarType::U64 => "u64",
        ScalarType::F16 => "f16",
        ScalarType::Bf16 => "bf16",
        ScalarType::F32 => "f32",
        ScalarType::F64 => "f64",
    }
}

/// Parses a `.lam` scalar type identifier.
pub(super) fn parse_scalar_type_opt(s: &str) -> Option<ScalarType> {
    match s {
        "bool" => Some(ScalarType::Bool),
        "i8" => Some(ScalarType::I8),
        "u8" => Some(ScalarType::U8),
        "fp8_e4m3" | "e4m3" => Some(ScalarType::Fp8E4m3),
        "i16" => Some(ScalarType::I16),
        "u16" => Some(ScalarType::U16),
        "i32" => Some(ScalarType::I32),
        "u32" => Some(ScalarType::U32),
        "i64" => Some(ScalarType::I64),
        "u64" => Some(ScalarType::U64),
        "f16" => Some(ScalarType::F16),
        "bf16" => Some(ScalarType::Bf16),
        "f32" => Some(ScalarType::F32),
        "f64" => Some(ScalarType::F64),
        _ => None,
    }
}

/// Parses a vector type identifier like `u32x4`, `f32x4`, `f16x2`, `u8x8`.
pub(super) fn parse_vector_type_opt(s: &str) -> Option<(ScalarType, u8)> {
    let (elem_str, lanes_str) = s.rsplit_once('x')?;
    let elem = parse_scalar_type_opt(elem_str)?;
    let lanes: u8 = lanes_str.parse().ok()?;
    matches!(lanes, 2 | 4 | 8).then_some((elem, lanes))
}

/// Returns `true` when `expr` is an affine / injective function of a hardware thread ID
/// (`tid_x`, `tid_y`, `tid_z`, or a local variable directly bound to one), making indexed
/// shared-memory accesses provably disjoint across lanes (`AccessScope::DisjointPerLane`).
#[must_use]
pub(super) fn expr_is_disjoint_tid_index(expr: &BlockExpr, tid_vars: &BTreeSet<String>) -> bool {
    match expr {
        BlockExpr::Builtin(
            BlockBuiltin::ThreadIdxX | BlockBuiltin::ThreadIdxY | BlockBuiltin::ThreadIdxZ,
        ) => true,
        BlockExpr::Var(name) => tid_vars.contains(name),
        BlockExpr::Cast { expr, .. } => expr_is_disjoint_tid_index(expr, tid_vars),
        BlockExpr::Binary {
            op:
                BlockBinaryOp::Add
                | BlockBinaryOp::Sub
                | BlockBinaryOp::Mul
                | BlockBinaryOp::BitOr
                | BlockBinaryOp::BitXor
                | BlockBinaryOp::Shl,
            lhs,
            rhs,
        } => expr_is_disjoint_tid_index(lhs, tid_vars) || expr_is_disjoint_tid_index(rhs, tid_vars),
        _ => false,
    }
}

/// Returns `true` when `cond` is a single-thread guard such as `tid == 0u` or `tid_x() == 0u`.
#[must_use]
pub(super) fn cond_is_single_thread(cond: &BlockExpr, tid_vars: &BTreeSet<String>) -> bool {
    match cond {
        BlockExpr::Binary {
            op: BlockBinaryOp::Eq,
            lhs,
            rhs,
        } => {
            let is_tid = |e: &BlockExpr| {
                matches!(e, BlockExpr::Builtin(BlockBuiltin::ThreadIdxX))
                    || matches!(e, BlockExpr::Var(v) if tid_vars.contains(v))
            };
            let is_const =
                |e: &BlockExpr| matches!(e, BlockExpr::UIntLit(..) | BlockExpr::IntLit(..));
            (is_tid(lhs) && is_const(rhs)) || (is_tid(rhs) && is_const(lhs))
        }
        BlockExpr::Binary {
            op: BlockBinaryOp::And,
            lhs,
            rhs,
        } => cond_is_single_thread(lhs, tid_vars) || cond_is_single_thread(rhs, tid_vars),
        _ => false,
    }
}

/// Infers the default [`AccessScope`] for a scalar load/store into `space` at `index`.
#[must_use]
pub(super) fn infer_default_access_scope(
    space: MemSpace,
    index: &BlockExpr,
    tid_vars: &BTreeSet<String>,
    in_single_thread: bool,
) -> AccessScope {
    match space {
        MemSpace::Register => AccessScope::DisjointPerLane,
        MemSpace::Global | MemSpace::Constant => AccessScope::CrossWarp,
        MemSpace::Shared => {
            if in_single_thread {
                AccessScope::SingleThread
            } else if expr_is_disjoint_tid_index(index, tid_vars) {
                AccessScope::DisjointPerLane
            } else {
                AccessScope::CrossWarp
            }
        }
    }
}

/// Infers the loop induction variable [`ScalarType`] from `start` when `: <ty>` is omitted.
#[must_use]
pub(super) fn infer_for_loop_ty(
    start: &BlockExpr,
    var_types: &BTreeMap<String, BlockType>,
) -> ScalarType {
    match start {
        BlockExpr::UIntLit(_, ty) | BlockExpr::IntLit(_, ty) | BlockExpr::FloatLit(_, ty) => *ty,
        BlockExpr::Cast { to, .. } => *to,
        BlockExpr::Var(name) => match var_types.get(name) {
            Some(BlockType::Scalar(st)) => *st,
            _ => ScalarType::U32,
        },
        _ => ScalarType::U32,
    }
}

/// Default unit `ForStep::Add(1)` literal matching induction variable `ty`.
#[must_use]
pub(super) const fn default_step_for_ty(ty: ScalarType) -> ForStep {
    if ty.is_signed_int() {
        ForStep::Add(BlockExpr::IntLit(1, ty))
    } else {
        ForStep::Add(BlockExpr::UIntLit(1, ty))
    }
}

// ============================================================================
// Recursive-Descent Parser
// ============================================================================

#[derive(Clone, Copy, Debug)]
pub(super) struct BufferBinding {
    pub(super) space: MemSpace,
    pub(super) elem_ty: ScalarType,
}

pub(super) struct BlockParser<'a> {
    pub(super) cur: TokenCursor<'a>,
    /// Global buffers, shared allocations, and local arrays currently in scope.
    pub(super) buffers: BTreeMap<String, BufferBinding>,
    /// Shared allocation names (for distinguishing `MmaSourceKind::SharedTile` vs `DeviceTensor`).
    pub(super) shared_names: BTreeSet<String>,
    /// Layout metadata for `SharedTile<T, M, N, swizzle = ...>` declarations.
    shared_tiles: BTreeMap<String, SharedTileMeta>,
    /// Compile-time 2D view metadata for `TileView::from_global(...)` bindings.
    tile_views: BTreeMap<String, TileViewMeta>,
    /// Declared scalar/vector/array local variables and scalar parameters.
    pub(super) var_types: BTreeMap<String, BlockType>,
    /// Variables whose value is directly derived from `tid_x`/`tid_y`/`tid_z`.
    pub(super) tid_vars: BTreeSet<String>,
    /// True while inside a single-thread guard (`lane_if (tid == 0u)`).
    pub(super) in_single_thread: bool,
    /// Running byte cursor for auto-aligned `shared` allocations.
    pub(super) shared_cursor: usize,
    /// Collected `SharedAlloc` declarations.
    pub(super) shared_allocs: Vec<SharedAlloc>,
    /// Visible `.lam` v2 functions and codecs.
    pub(super) v2_registry: &'a V2Registry,
    /// Statements hoisted by expression-level function inlining at `BlockStmt` scope.
    pub(super) pending_block_stmts: Vec<BlockStmt>,
    /// Statements hoisted by expression-level function inlining at `LaneStmt` scope.
    pub(super) pending_lane_stmts: Vec<crate::dsl::block_ir::LaneStmt>,
    /// `true` while parsing inside `lane_if` / `lane_for` / plain `fn` (forbids `uniform fn`).
    pub(super) in_lane_region: bool,
    /// Monotonic hygiene counter shared across nested inlined function parsers.
    pub(super) inline_counter: &'a mut usize,
    /// Current nested inline expansion depth.
    pub(super) inline_depth: usize,
}

impl<'a> BlockParser<'a> {
    fn new(
        tokens: &'a [Token],
        pos: &'a mut usize,
        v2_registry: &'a V2Registry,
        inline_counter: &'a mut usize,
    ) -> Self {
        Self {
            cur: TokenCursor::new(tokens, pos),
            buffers: BTreeMap::new(),
            shared_names: BTreeSet::new(),
            shared_tiles: BTreeMap::new(),
            tile_views: BTreeMap::new(),
            var_types: BTreeMap::new(),
            tid_vars: BTreeSet::new(),
            in_single_thread: false,
            shared_cursor: 0,
            shared_allocs: Vec::new(),
            v2_registry,
            pending_block_stmts: Vec::new(),
            pending_lane_stmts: Vec::new(),
            in_lane_region: false,
            inline_counter,
            inline_depth: 0,
        }
    }

    fn seed_abi_bindings(&mut self, abi: &KernelAbi) {
        for param in &abi.params {
            match param {
                KernelAbiParam::Buffer(arg) => {
                    self.buffers.insert(
                        arg.name.clone(),
                        BufferBinding {
                            space: MemSpace::Global,
                            elem_ty: ScalarType::from_quant_encoding(arg.encoding),
                        },
                    );
                }
                KernelAbiParam::Scalar(s) => {
                    self.var_types.insert(
                        s.name.clone(),
                        BlockType::Scalar(ScalarType::from_quant_encoding(s.encoding)),
                    );
                }
            }
        }
    }

    pub(super) fn expect_scalar_type(&mut self, what: &str) -> Result<ScalarType, ParseError> {
        let (ident, span) = self.cur.expect_ident(what)?;
        parse_scalar_type_opt(&ident).ok_or_else(|| {
            ParseError::new(
                span,
                format!(
                    "unknown scalar type `{ident}`; expected `bool`, `i8`, `u8`, `i16`, `u16`, `i32`, `u32`, `i64`, `u64`, `f16`, `bf16`, `f32`, or `f64`"
                ),
            )
        })
    }

    pub(super) fn expect_block_type(&mut self, what: &str) -> Result<BlockType, ParseError> {
        if self.cur.at(&TokenKind::LBracket) {
            self.cur.bump();
            let elem = self.expect_scalar_type("array element type")?;
            self.cur.expect(&TokenKind::Semi)?;
            let len = self.cur.expect_const_usize("array length")?;
            self.cur.expect(&TokenKind::RBracket)?;
            return Ok(BlockType::Array { elem, len });
        }
        if (self.cur.at_ident("frag") || self.cur.at_ident("Frag"))
            && self.cur.peek_at(1).kind == TokenKind::Lt
        {
            self.cur.bump();
            self.cur.expect(&TokenKind::Lt)?;
            let elem = self.expect_scalar_type("fragment element type")?;
            self.cur.expect(&TokenKind::Comma)?;
            let rows = u8::try_from(eval_const_u32_tokens(
                &mut self.cur,
                self.v2_registry,
                "fragment rows",
            )?)
            .map_err(|_| ParseError::new(self.cur.peek().span, "fragment rows overflows u8"))?;
            self.cur.expect(&TokenKind::Comma)?;
            let cols = u8::try_from(eval_const_u32_tokens(
                &mut self.cur,
                self.v2_registry,
                "fragment cols",
            )?)
            .map_err(|_| ParseError::new(self.cur.peek().span, "fragment cols overflows u8"))?;
            self.cur.expect(&TokenKind::Gt)?;
            return Ok(BlockType::TileFragment { elem, rows, cols });
        }
        let (ident, span) = self.cur.expect_ident(what)?;
        if let Some(st) = parse_scalar_type_opt(&ident) {
            return Ok(BlockType::Scalar(st));
        }
        if let Some((elem, lanes)) = parse_vector_type_opt(&ident) {
            return Ok(BlockType::Vector { elem, lanes });
        }
        Err(ParseError::new(
            span,
            format!("unknown BlockIr type `{ident}`"),
        ))
    }

    pub(super) fn expect_quant_encoding(
        &mut self,
        what: &str,
    ) -> Result<QuantEncoding, ParseError> {
        self.cur.expect_encoding(what)
    }

    pub(super) fn parse_mem_space(&mut self) -> Result<MemSpace, ParseError> {
        self.cur.parse_mem_space()
    }

    // ------------------------------------------------------------------------
    // Kernel Header, Parameters, Schedule, Shared Declarations
    // ------------------------------------------------------------------------

    fn parse_kernel(&mut self) -> Result<BlockKernel, ParseError> {
        self.cur.expect_keyword("kernel")?;
        let (name, _) = self.cur.expect_ident("kernel name")?;
        let abi = self.parse_param_list()?;
        self.seed_abi_bindings(&abi);

        self.cur.expect(&TokenKind::LBrace)?;
        let mut body: Option<Vec<BlockStmt>> = None;
        let mut launch = LaunchGeometry::default();
        let mut pdl = PdlPolicy::disabled();
        let mut seen_schedule = false;

        while !self.cur.at(&TokenKind::RBrace) {
            let tok = self.cur.peek().clone();
            if self.cur.at_ident("block") {
                if body.is_some() {
                    return Err(ParseError::new(
                        tok.span,
                        "duplicate `block { ... }` section",
                    ));
                }
                self.cur.bump();
                body = Some(self.parse_top_block_body()?);
            } else if self.cur.at_ident("schedule") {
                if seen_schedule {
                    return Err(ParseError::new(
                        tok.span,
                        "duplicate `schedule { ... }` section",
                    ));
                }
                seen_schedule = true;
                self.cur.bump();
                self.parse_schedule(&mut launch, &mut pdl)?;
            } else {
                return Err(ParseError::new(
                    tok.span,
                    format!(
                        "expected `block` or `schedule` section inside kernel `{name}`, found {}",
                        tok.kind.describe()
                    ),
                ));
            }
        }
        let close_span = self.cur.expect(&TokenKind::RBrace)?;
        let Some(body) = body else {
            return Err(ParseError::new(
                close_span,
                format!("kernel `{name}` is missing a `block {{ ... }}` section"),
            ));
        };

        let mut kernel = BlockKernel {
            name,
            abi,
            pdl_readonly_buffers: BTreeSet::new(),
            launch,
            pdl,
            shared_allocs: std::mem::take(&mut self.shared_allocs),
            body,
            scalar_source: None,
        };
        kernel.populate_pdl_readonly_from_abi();
        Ok(kernel)
    }

    fn parse_dim_list_brackets(&mut self) -> Result<Vec<super::types::DimExpr>, ParseError> {
        self.cur.expect(&TokenKind::LBracket)?;
        let mut dims = Vec::new();
        while !self.cur.at(&TokenKind::RBracket) {
            dims.push(self.cur.parse_dim_expr()?);
            if self.cur.at(&TokenKind::Comma) {
                self.cur.bump();
            } else {
                break;
            }
        }
        self.cur.expect(&TokenKind::RBracket)?;
        Ok(dims)
    }

    fn parse_param_list(&mut self) -> Result<KernelAbi, ParseError> {
        self.cur.expect(&TokenKind::LParen)?;
        let mut params = Vec::new();
        while !self.cur.at(&TokenKind::RParen) {
            let (role_kw, role_span) = self.cur.expect_ident(
                "parameter role (`act`, `weight`, `meta`, `out`, `scratch`, `state`, or `param`)",
            )?;
            if role_kw == "param" {
                let (pname, _) = self.cur.expect_ident("scalar parameter name")?;
                self.cur.expect(&TokenKind::Colon)?;
                let encoding = self.expect_quant_encoding("scalar parameter type")?;
                params.push(KernelAbiParam::Scalar(ScalarParam::new(pname, encoding)));
            } else {
                let role = parse_arg_role(&role_kw, role_span)?;
                let mut read_only = default_read_only(role);
                let mut layout = MemLayout::RowMajor;
                if self.cur.at(&TokenKind::LParen) {
                    self.cur.bump();
                    while !self.cur.at(&TokenKind::RParen) {
                        let (m, mspan) = self.cur.expect_ident("argument modifier")?;
                        match m.as_str() {
                            "const" => read_only = true,
                            "mut" => read_only = false,
                            "row_major" => layout = MemLayout::RowMajor,
                            "col_major" => layout = MemLayout::ColMajor,
                            "paired_mma" => layout = MemLayout::PairedMma,
                            "paged_kv" => layout = MemLayout::PagedKv,
                            other => {
                                return Err(ParseError::new(
                                    mspan,
                                    format!(
                                        "unknown argument modifier `{other}`; expected `const`, `mut`, `row_major`, `col_major`, `paired_mma`, or `paged_kv`"
                                    ),
                                ));
                            }
                        }
                        if self.cur.at(&TokenKind::Comma) {
                            self.cur.bump();
                        } else {
                            break;
                        }
                    }
                    self.cur.expect(&TokenKind::RParen)?;
                }
                let (aname, _) = self.cur.expect_ident("buffer parameter name")?;
                self.cur.expect(&TokenKind::Colon)?;
                let (encoding, shape) = if self.cur.at_ident("Tensor") {
                    self.cur.bump();
                    self.cur.expect(&TokenKind::Lt)?;
                    let dims = self.parse_dim_list_brackets()?;
                    self.cur.expect(&TokenKind::Comma)?;
                    let enc = self.expect_quant_encoding("Tensor element encoding")?;
                    self.cur.expect(&TokenKind::Gt)?;
                    (enc, Some(dims))
                } else {
                    let enc = self.expect_quant_encoding("buffer element encoding")?;
                    let shape = if self.cur.at(&TokenKind::LBracket) {
                        Some(self.parse_dim_list_brackets()?)
                    } else {
                        None
                    };
                    (enc, shape)
                };
                params.push(KernelAbiParam::Buffer(KernelArgSpec {
                    name: aname,
                    role,
                    encoding,
                    layout,
                    read_only,
                    shape,
                }));
            }
            if self.cur.at(&TokenKind::Comma) {
                self.cur.bump();
            } else {
                break;
            }
        }
        self.cur.expect(&TokenKind::RParen)?;
        Ok(KernelAbi { params })
    }

    fn parse_schedule(
        &mut self,
        launch: &mut LaunchGeometry,
        pdl: &mut PdlPolicy,
    ) -> Result<(), ParseError> {
        self.cur.expect(&TokenKind::LBrace)?;
        while !self.cur.at(&TokenKind::RBrace) {
            let (field, fspan) = self.cur.expect_ident("schedule field")?;
            self.cur.expect(&TokenKind::Colon)?;
            match field.as_str() {
                "threads" => {
                    launch.block_dim = if self.cur.at(&TokenKind::LBracket) {
                        self.cur.parse_u32_triple("threads")?
                    } else {
                        [
                            eval_const_u32_tokens(&mut self.cur, self.v2_registry, "threads")?,
                            1,
                            1,
                        ]
                    };
                }
                "grid" => {
                    launch.default_grid = if self.cur.at(&TokenKind::LBracket) {
                        self.cur.parse_u32_triple("grid")?
                    } else {
                        [
                            eval_const_u32_tokens(&mut self.cur, self.v2_registry, "grid")?,
                            1,
                            1,
                        ]
                    };
                }
                "min_blocks" => {
                    launch.min_blocks_per_sm =
                        eval_const_u32_tokens(&mut self.cur, self.v2_registry, "min_blocks")?;
                }
                "cluster" => {
                    launch.cluster_size =
                        eval_const_u32_tokens(&mut self.cur, self.v2_registry, "cluster")?;
                }
                "pdl" => pdl.enabled = self.cur.expect_bool("pdl")?,
                "pdl_wait_after_preload" => {
                    pdl.wait_after_preload = self.cur.expect_bool("pdl_wait_after_preload")?;
                }
                "pdl_trigger" => {
                    let (trig, tspan) = self.cur.expect_ident("pdl_trigger")?;
                    pdl.trigger = match trig.as_str() {
                        "none" => PdlTrigger::None,
                        "before_epilogue" => PdlTrigger::BeforeEpilogue,
                        "after_store" => PdlTrigger::AfterStore,
                        "early_stage" => {
                            self.cur.expect(&TokenKind::LParen)?;
                            let stage = self.cur.expect_const_u8("early_stage")?;
                            self.cur.expect(&TokenKind::RParen)?;
                            PdlTrigger::EarlyStage(stage)
                        }
                        other => {
                            return Err(ParseError::new(
                                tspan,
                                format!(
                                    "unknown pdl_trigger `{other}`; expected `none`, `early_stage(N)`, `before_epilogue`, or `after_store`"
                                ),
                            ));
                        }
                    };
                }
                other => {
                    return Err(ParseError::new(
                        fspan,
                        format!("unknown schedule field `{other}`"),
                    ));
                }
            }
            if self.cur.at(&TokenKind::Comma) || self.cur.at(&TokenKind::Semi) {
                self.cur.bump();
            } else {
                break;
            }
        }
        self.cur.expect(&TokenKind::RBrace)?;
        Ok(())
    }

    pub(super) fn parse_shared_decl(&mut self) -> Result<(), ParseError> {
        self.cur.expect_keyword("shared")?;
        let (name, span) = self.cur.expect_ident("shared allocation name")?;
        if self.shared_names.contains(&name) {
            return Err(ParseError::new(
                span,
                format!("duplicate shared allocation `{name}`"),
            ));
        }
        self.cur.expect(&TokenKind::Colon)?;
        if self.cur.at_ident("SharedTile") {
            return self.parse_shared_tile_after_colon(name);
        }
        self.cur.expect(&TokenKind::LBracket)?;
        let elem_ty = self.expect_scalar_type("shared element type")?;
        self.cur.expect(&TokenKind::Semi)?;
        let count =
            eval_const_usize_tokens(&mut self.cur, self.v2_registry, "shared element count")?;
        self.cur.expect(&TokenKind::RBracket)?;

        let mut align_bytes = elem_ty.byte_size().max(4);
        let mut explicit_offset: Option<usize> = None;
        let mut init_values: Option<Vec<f64>> = None;

        loop {
            if self.cur.at_ident("align") {
                self.cur.bump();
                align_bytes = self.cur.expect_const_usize("shared alignment")?;
            } else if self.cur.at_ident("offset") {
                self.cur.bump();
                explicit_offset = Some(self.cur.expect_const_usize("shared byte offset")?);
            } else if self.cur.at(&TokenKind::Eq) {
                self.cur.bump();
                self.cur.expect(&TokenKind::LBracket)?;
                let mut vals = Vec::new();
                while !self.cur.at(&TokenKind::RBracket) {
                    vals.push(self.cur.expect_f64_lit("shared initializer element")?);
                    if self.cur.at(&TokenKind::Comma) {
                        self.cur.bump();
                    } else {
                        break;
                    }
                }
                self.cur.expect(&TokenKind::RBracket)?;
                init_values = Some(vals);
            } else {
                break;
            }
        }
        self.cur.expect(&TokenKind::Semi)?;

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
        self.shared_allocs.push(SharedAlloc {
            name,
            elem_ty,
            count,
            offset_bytes,
            align_bytes,
            init_values,
        });
        Ok(())
    }

    // ------------------------------------------------------------------------
    // Symbol Table & Type Inference Helpers
    // ------------------------------------------------------------------------

    pub(super) fn lookup_buffer(
        &self,
        name: &str,
        span: Span,
    ) -> Result<BufferBinding, ParseError> {
        self.buffers.get(name).copied().ok_or_else(|| {
            ParseError::new(
                span,
                format!("undeclared buffer, shared allocation, or local array `{name}`"),
            )
        })
    }

    pub(super) fn register_local_var(&mut self, name: &str, ty: BlockType, expr: &BlockExpr) {
        self.var_types.insert(name.to_owned(), ty);
        self.update_tid_var_on_assign(name, expr);
    }

    pub(super) fn update_tid_var_on_assign(&mut self, name: &str, expr: &BlockExpr) {
        if expr_is_disjoint_tid_index(expr, &self.tid_vars) {
            self.tid_vars.insert(name.to_owned());
        } else {
            self.tid_vars.remove(name);
        }
    }

    pub(super) fn infer_expr_type(&self, expr: &BlockExpr) -> BlockType {
        match expr {
            BlockExpr::IntLit(_, ty) | BlockExpr::UIntLit(_, ty) | BlockExpr::FloatLit(_, ty) => {
                BlockType::Scalar(*ty)
            }
            BlockExpr::BoolLit(_) => BlockType::Scalar(ScalarType::Bool),
            BlockExpr::Var(name) => {
                if let Some(&ty) = self.var_types.get(name) {
                    ty
                } else if crate::dsl::block_comptime::ComptimePredicate::from_var_name(name)
                    .is_some()
                {
                    BlockType::Scalar(ScalarType::Bool)
                } else {
                    BlockType::Scalar(ScalarType::U32)
                }
            }
            BlockExpr::Builtin(_) => BlockType::Scalar(ScalarType::U32),
            BlockExpr::Cast { to, .. } => BlockType::Scalar(*to),
            BlockExpr::CodecConvert { op, .. } => BlockType::Scalar(match op {
                CodecConvertOp::Bf16ToF32
                | CodecConvertOp::F16ToF32
                | CodecConvertOp::E4m3ToF32
                | CodecConvertOp::E2m1NibbleToF32
                | CodecConvertOp::Ue8m0ToF32
                | CodecConvertOp::U32BitsToF32 => ScalarType::F32,
                CodecConvertOp::F32ToBf16 => ScalarType::Bf16,
                CodecConvertOp::F32ToF16 => ScalarType::F16,
                CodecConvertOp::F32ToE4m3 | CodecConvertOp::F32ToE2m1Nibble => ScalarType::U8,
                CodecConvertOp::F32BitsToU32 | CodecConvertOp::F32ToOrderedU32 => ScalarType::U32,
            }),
            BlockExpr::Unary { op, expr } => match op {
                BlockUnaryOp::Not => BlockType::Scalar(ScalarType::Bool),
                BlockUnaryOp::Neg => self.infer_expr_type(expr),
                _ => BlockType::Scalar(ScalarType::F32),
            },
            BlockExpr::Binary { op, lhs, .. } => match op {
                BlockBinaryOp::Eq
                | BlockBinaryOp::Ne
                | BlockBinaryOp::Lt
                | BlockBinaryOp::Le
                | BlockBinaryOp::Gt
                | BlockBinaryOp::Ge
                | BlockBinaryOp::And
                | BlockBinaryOp::Or => BlockType::Scalar(ScalarType::Bool),
                _ => self.infer_expr_type(lhs),
            },
            BlockExpr::Fma { .. } | BlockExpr::QuantRead(_) | BlockExpr::WarpReduce { .. } => {
                BlockType::Scalar(ScalarType::F32)
            }
            BlockExpr::Select { then_val, .. } => self.infer_expr_type(then_val),
            BlockExpr::Load { elem_ty, .. } | BlockExpr::VecExtract { elem_ty, .. } => {
                BlockType::Scalar(*elem_ty)
            }
            BlockExpr::VecLoad(vl) => BlockType::Vector {
                elem: vl.elem_ty,
                lanes: vl.lanes,
            },
            BlockExpr::WarpShuffleXor { value, .. } => self.infer_expr_type(value),
            BlockExpr::Dot4I8 { .. } => BlockType::Scalar(ScalarType::I32),
        }
    }
}
