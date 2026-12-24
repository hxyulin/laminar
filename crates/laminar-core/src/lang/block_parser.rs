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

use std::collections::{BTreeMap, BTreeSet};

use crate::dsl::{
    ArgRole, KernelArgSpec, MemLayout, PdlPolicy, PdlTrigger, QuantEncoding,
    abi::{KernelAbi, KernelAbiParam, ScalarParam},
    block_ir::{
        AlignProof, AsyncCopyOp, AtomicOp, BlockBinaryOp, BlockBuiltin, BlockExpr, BlockKernel,
        BlockQuantAccess, BlockReduceOp, BlockStmt, BlockType, BlockUnaryOp, CodecConvertOp,
        CopyTileOp, ForStep, FragStoreOp, LaneStmt, LaunchGeometry, MemSpace, MmaAccumOp,
        MmaSourceKind, MmaTailGuard, MmaTileOp, PdlOp, QuantDecodeMode, ScalarType, SharedAlloc,
        SwizzleMode, SyncKind, SyncOp, SyncScope, SynthesizedBarrier, TileMmaCompute,
        TileMmaDirectDst, VecLoadStore,
    },
    memory_model::AccessScope,
};

use super::{
    ParseError, Span,
    lexer::{Token, TokenKind, tokenize},
    parser::default_read_only,
    types::DimExpr,
};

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
    let mut p = BlockParser::new(tokens, pos);
    p.parse_kernel()
}

/// Parses `{ shared ...; <block_stmts> }` (after the `block` keyword has already been consumed)
/// using a pre-parsed [`KernelAbi`] from `lang/parser.rs`.
pub(super) fn parse_block_body_from_tokens(
    tokens: &[Token],
    pos: &mut usize,
    abi: &KernelAbi,
) -> Result<(Vec<SharedAlloc>, Vec<BlockStmt>), ParseError> {
    let mut p = BlockParser::new(tokens, pos);
    for param in &abi.params {
        match param {
            KernelAbiParam::Buffer(arg) => {
                p.buffers.insert(
                    arg.name.clone(),
                    BufferBinding {
                        space: MemSpace::Global,
                        elem_ty: ScalarType::from_quant_encoding(arg.encoding),
                    },
                );
            }
            KernelAbiParam::Scalar(s) => {
                p.var_types.insert(
                    s.name.clone(),
                    BlockType::Scalar(ScalarType::from_quant_encoding(s.encoding)),
                );
            }
        }
    }
    let body = p.parse_top_block_body()?;
    Ok((p.shared_allocs, body))
}

/// Parses a `block`-kernel `schedule { threads: ..., grid: ..., min_blocks: ..., cluster: ..., pdl: ... }`
/// block (after the `schedule` keyword has already been consumed).
pub(super) fn parse_block_schedule_from_tokens(
    tokens: &[Token],
    pos: &mut usize,
    launch: &mut LaunchGeometry,
    pdl: &mut PdlPolicy,
) -> Result<(), ParseError> {
    let mut p = BlockParser::new(tokens, pos);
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
    if matches!(lanes, 2 | 4 | 8) {
        Some((elem, lanes))
    } else {
        None
    }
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
struct BufferBinding {
    space: MemSpace,
    elem_ty: ScalarType,
}

struct ForHeader {
    var: String,
    ty: ScalarType,
    start: BlockExpr,
    end: BlockExpr,
    step: ForStep,
    unroll: Option<u32>,
}

struct BlockParser<'a> {
    tokens: &'a [Token],
    pos: &'a mut usize,
    /// Global buffers, shared allocations, and local arrays currently in scope.
    buffers: BTreeMap<String, BufferBinding>,
    /// Shared allocation names (for distinguishing `MmaSourceKind::SharedTile` vs `DeviceTensor`).
    shared_names: BTreeSet<String>,
    /// Declared scalar/vector/array local variables and scalar parameters.
    var_types: BTreeMap<String, BlockType>,
    /// Variables whose value is directly derived from `tid_x`/`tid_y`/`tid_z`.
    tid_vars: BTreeSet<String>,
    /// True while inside a single-thread guard (`lane_if (tid == 0u)`).
    in_single_thread: bool,
    /// Running byte cursor for auto-aligned `shared` allocations.
    shared_cursor: usize,
    /// Collected `SharedAlloc` declarations.
    shared_allocs: Vec<SharedAlloc>,
}

impl<'a> BlockParser<'a> {
    fn new(tokens: &'a [Token], pos: &'a mut usize) -> Self {
        Self {
            tokens,
            pos,
            buffers: BTreeMap::new(),
            shared_names: BTreeSet::new(),
            var_types: BTreeMap::new(),
            tid_vars: BTreeSet::new(),
            in_single_thread: false,
            shared_cursor: 0,
            shared_allocs: Vec::new(),
        }
    }

    fn peek(&self) -> &Token {
        &self.tokens[(*self.pos).min(self.tokens.len() - 1)]
    }

    fn peek_at(&self, offset: usize) -> &Token {
        &self.tokens[(*self.pos + offset).min(self.tokens.len() - 1)]
    }

    fn at(&self, kind: &TokenKind) -> bool {
        &self.peek().kind == kind
    }

    fn at_ident(&self, kw: &str) -> bool {
        matches!(&self.peek().kind, TokenKind::Ident(s) if s == kw)
    }

    fn at_range_dots(&self) -> bool {
        self.peek().kind == TokenKind::Dot && self.peek_at(1).kind == TokenKind::Dot
    }

    fn at_adjacent_shift(&self, kind: &TokenKind) -> bool {
        let cur = self.peek();
        let next = self.peek_at(1);
        &cur.kind == kind
            && &next.kind == kind
            && next.span.line == cur.span.line
            && next.span.col == cur.span.col + 1
    }

    fn bump(&mut self) -> Token {
        let tok = self.peek().clone();
        if *self.pos + 1 < self.tokens.len() {
            *self.pos += 1;
        }
        tok
    }

    fn expect(&mut self, expected: &TokenKind) -> Result<Span, ParseError> {
        let tok = self.peek().clone();
        if &tok.kind == expected {
            self.bump();
            Ok(tok.span)
        } else {
            Err(ParseError::new(
                tok.span,
                format!(
                    "expected {}, found {}",
                    expected.describe(),
                    tok.kind.describe()
                ),
            ))
        }
    }

    fn expect_ident(&mut self, what: &str) -> Result<(String, Span), ParseError> {
        let tok = self.peek().clone();
        match tok.kind {
            TokenKind::Ident(s) => {
                self.bump();
                Ok((s, tok.span))
            }
            other => Err(ParseError::new(
                tok.span,
                format!("expected {what}, found {}", other.describe()),
            )),
        }
    }

    fn expect_keyword(&mut self, kw: &str) -> Result<Span, ParseError> {
        let tok = self.peek().clone();
        match &tok.kind {
            TokenKind::Ident(s) if s == kw => {
                self.bump();
                Ok(tok.span)
            }
            other => Err(ParseError::new(
                tok.span,
                format!("expected keyword `{kw}`, found {}", other.describe()),
            )),
        }
    }

    fn expect_string(&mut self, what: &str) -> Result<(String, Span), ParseError> {
        let tok = self.peek().clone();
        match tok.kind {
            TokenKind::String(s) => {
                self.bump();
                Ok((s, tok.span))
            }
            other => Err(ParseError::new(
                tok.span,
                format!("expected {what}, found {}", other.describe()),
            )),
        }
    }

    fn at_comptime_if(&self) -> bool {
        self.at_ident("comptime_if")
            || (self.at_ident("comptime")
                && matches!(&self.peek_at(1).kind, TokenKind::Ident(s) if s == "if"))
    }

    fn at_comptime_for(&self) -> bool {
        self.at_ident("comptime_for")
            || (self.at_ident("comptime")
                && matches!(&self.peek_at(1).kind, TokenKind::Ident(s) if s == "for"))
    }

    fn bump_comptime_if(&mut self) -> Result<Span, ParseError> {
        if self.at_ident("comptime_if") {
            Ok(self.bump().span)
        } else {
            let sp = self.expect_keyword("comptime")?;
            self.expect_keyword("if")?;
            Ok(sp)
        }
    }

    fn bump_comptime_for(&mut self) -> Result<Span, ParseError> {
        if self.at_ident("comptime_for") {
            Ok(self.bump().span)
        } else {
            let sp = self.expect_keyword("comptime")?;
            self.expect_keyword("for")?;
            Ok(sp)
        }
    }

    fn expect_const_u64(&mut self, what: &str) -> Result<u64, ParseError> {
        self.parse_const_add(what)
    }

    fn parse_const_add(&mut self, what: &str) -> Result<u64, ParseError> {
        let mut lhs = self.parse_const_mul(what)?;
        loop {
            if self.at(&TokenKind::Plus) {
                self.bump();
                let rhs = self.parse_const_mul(what)?;
                lhs = lhs.saturating_add(rhs);
            } else if self.at(&TokenKind::Minus) {
                let sp = self.bump().span;
                let rhs = self.parse_const_mul(what)?;
                lhs = lhs.checked_sub(rhs).ok_or_else(|| {
                    ParseError::new(sp, format!("{what} expression underflows below 0"))
                })?;
            } else {
                break;
            }
        }
        Ok(lhs)
    }

    fn parse_const_mul(&mut self, what: &str) -> Result<u64, ParseError> {
        let mut lhs = self.parse_const_atom(what)?;
        loop {
            if self.at(&TokenKind::Star) {
                self.bump();
                let rhs = self.parse_const_atom(what)?;
                lhs = lhs.saturating_mul(rhs);
            } else if self.at(&TokenKind::Slash) {
                let sp = self.bump().span;
                let rhs = self.parse_const_atom(what)?;
                if rhs == 0 {
                    return Err(ParseError::new(sp, format!("division by zero in {what}")));
                }
                lhs /= rhs;
            } else if self.at(&TokenKind::Percent) {
                let sp = self.bump().span;
                let rhs = self.parse_const_atom(what)?;
                if rhs == 0 {
                    return Err(ParseError::new(sp, format!("remainder by zero in {what}")));
                }
                lhs %= rhs;
            } else {
                break;
            }
        }
        Ok(lhs)
    }

    fn parse_const_atom(&mut self, what: &str) -> Result<u64, ParseError> {
        if self.at(&TokenKind::LParen) {
            self.bump();
            let v = self.parse_const_add(what)?;
            self.expect(&TokenKind::RParen)?;
            return Ok(v);
        }
        let tok = self.bump();
        match tok.kind {
            TokenKind::Int(v) => {
                // Consume optional `u` / `u32` / `u64` / `usize` suffix if present on same line.
                if let TokenKind::Ident(ref s) = self.peek().kind
                    && self.peek().span.line == tok.span.line
                    && matches!(s.as_str(), "u" | "u32" | "u64" | "usize")
                {
                    self.bump();
                }
                Ok(v)
            }
            other => Err(ParseError::new(
                tok.span,
                format!("expected {what} integer, found {}", other.describe()),
            )),
        }
    }

    fn expect_u32(&mut self, what: &str) -> Result<u32, ParseError> {
        let span = self.peek().span;
        let v = self.expect_const_u64(what)?;
        u32::try_from(v)
            .map_err(|_| ParseError::new(span, format!("{what} value `{v}` exceeds u32::MAX")))
    }

    fn expect_usize(&mut self, what: &str) -> Result<usize, ParseError> {
        let span = self.peek().span;
        let v = self.expect_const_u64(what)?;
        usize::try_from(v)
            .map_err(|_| ParseError::new(span, format!("{what} value `{v}` exceeds usize::MAX")))
    }

    fn parse_dim_expr(&mut self) -> Result<DimExpr, ParseError> {
        let mut lhs = self.parse_dim_term()?;
        loop {
            if self.at(&TokenKind::Plus) {
                self.bump();
                let rhs = self.parse_dim_term()?;
                lhs = DimExpr::Add(Box::new(lhs), Box::new(rhs));
            } else if self.at(&TokenKind::Minus) {
                self.bump();
                let rhs = self.parse_dim_term()?;
                lhs = DimExpr::Sub(Box::new(lhs), Box::new(rhs));
            } else {
                break;
            }
        }
        Ok(lhs)
    }

    fn parse_dim_term(&mut self) -> Result<DimExpr, ParseError> {
        let mut lhs = self.parse_dim_atom()?;
        loop {
            if self.at(&TokenKind::Star) {
                self.bump();
                let rhs = self.parse_dim_atom()?;
                lhs = DimExpr::Mul(Box::new(lhs), Box::new(rhs));
            } else if self.at(&TokenKind::Slash) {
                self.bump();
                let rhs = self.parse_dim_atom()?;
                lhs = DimExpr::Div(Box::new(lhs), Box::new(rhs));
            } else {
                break;
            }
        }
        Ok(lhs)
    }

    fn parse_dim_atom(&mut self) -> Result<DimExpr, ParseError> {
        let tok = self.peek().clone();
        match tok.kind {
            TokenKind::Int(n) => {
                self.bump();
                Ok(DimExpr::Const(n))
            }
            TokenKind::LParen => {
                self.bump();
                let inner = self.parse_dim_expr()?;
                self.expect(&TokenKind::RParen)?;
                Ok(inner)
            }
            TokenKind::Ident(ref s)
                if s == "ceil_div" && self.peek_at(1).kind == TokenKind::LParen =>
            {
                self.bump();
                self.expect(&TokenKind::LParen)?;
                let a = self.parse_dim_expr()?;
                self.expect(&TokenKind::Comma)?;
                let b = self.parse_dim_expr()?;
                self.expect(&TokenKind::RParen)?;
                Ok(DimExpr::CeilDiv(Box::new(a), Box::new(b)))
            }
            TokenKind::Ident(s) => {
                self.bump();
                Ok(DimExpr::Sym(s))
            }
            other => Err(ParseError::new(
                tok.span,
                format!("expected dimension expression, found {}", other.describe()),
            )),
        }
    }

    fn expect_bool(&mut self, what: &str) -> Result<bool, ParseError> {
        let (ident, span) = self.expect_ident(what)?;
        match ident.as_str() {
            "true" => Ok(true),
            "false" => Ok(false),
            other => Err(ParseError::new(
                span,
                format!("expected boolean (`true` or `false`) for {what}, found `{other}`"),
            )),
        }
    }

    fn expect_f64_lit(&mut self, what: &str) -> Result<f64, ParseError> {
        let neg = if self.at(&TokenKind::Minus) {
            self.bump();
            true
        } else {
            false
        };
        let tok = self.bump();
        let val = match tok.kind {
            TokenKind::Float(v) => v,
            TokenKind::Int(v) => v as f64,
            other => {
                return Err(ParseError::new(
                    tok.span,
                    format!(
                        "expected numeric literal for {what}, found {}",
                        other.describe()
                    ),
                ));
            }
        };
        Ok(if neg { -val } else { val })
    }

    fn expect_scalar_type(&mut self, what: &str) -> Result<ScalarType, ParseError> {
        let (ident, span) = self.expect_ident(what)?;
        parse_scalar_type_opt(&ident).ok_or_else(|| {
            ParseError::new(
                span,
                format!(
                    "unknown scalar type `{ident}`; expected `bool`, `i8`, `u8`, `i16`, `u16`, `i32`, `u32`, `i64`, `u64`, `f16`, `bf16`, `f32`, or `f64`"
                ),
            )
        })
    }

    fn expect_block_type(&mut self, what: &str) -> Result<BlockType, ParseError> {
        if self.at(&TokenKind::LBracket) {
            self.bump();
            let elem = self.expect_scalar_type("array element type")?;
            self.expect(&TokenKind::Semi)?;
            let len = self.expect_usize("array length")?;
            self.expect(&TokenKind::RBracket)?;
            return Ok(BlockType::Array { elem, len });
        }
        if self.at_ident("frag") && self.peek_at(1).kind == TokenKind::Lt {
            let span = self.bump().span;
            self.expect(&TokenKind::Lt)?;
            let elem = self.expect_scalar_type("fragment element type")?;
            self.expect(&TokenKind::Comma)?;
            let rows = u8::try_from(self.expect_u32("fragment rows")?)
                .map_err(|_| ParseError::new(span, "fragment rows exceeds u8::MAX"))?;
            self.expect(&TokenKind::Comma)?;
            let cols = u8::try_from(self.expect_u32("fragment cols")?)
                .map_err(|_| ParseError::new(span, "fragment cols exceeds u8::MAX"))?;
            self.expect(&TokenKind::Gt)?;
            return Ok(BlockType::TileFragment { elem, rows, cols });
        }
        let (ident, span) = self.expect_ident(what)?;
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

    fn expect_quant_encoding(&mut self, what: &str) -> Result<QuantEncoding, ParseError> {
        let (ident, span) = self.expect_ident(what)?;
        parse_quant_encoding(&ident, span)
    }

    // ------------------------------------------------------------------------
    // Kernel Header, Parameters, Body, Schedule
    // ------------------------------------------------------------------------

    fn parse_kernel(&mut self) -> Result<BlockKernel, ParseError> {
        self.expect_keyword("kernel")?;
        let (name, _) = self.expect_ident("kernel name")?;
        let abi = self.parse_param_list()?;

        for param in &abi.params {
            match param {
                KernelAbiParam::Buffer(arg) => {
                    let elem_ty = ScalarType::from_quant_encoding(arg.encoding);
                    self.buffers.insert(
                        arg.name.clone(),
                        BufferBinding {
                            space: MemSpace::Global,
                            elem_ty,
                        },
                    );
                }
                KernelAbiParam::Scalar(s) => {
                    let st = ScalarType::from_quant_encoding(s.encoding);
                    self.var_types.insert(s.name.clone(), BlockType::Scalar(st));
                }
            }
        }

        self.expect(&TokenKind::LBrace)?;
        let mut body: Option<Vec<BlockStmt>> = None;
        let mut launch = LaunchGeometry::default();
        let mut pdl = PdlPolicy::disabled();
        let mut seen_schedule = false;

        while !self.at(&TokenKind::RBrace) {
            let tok = self.peek().clone();
            if self.at_ident("block") {
                if body.is_some() {
                    return Err(ParseError::new(
                        tok.span,
                        "duplicate `block { ... }` section",
                    ));
                }
                self.bump();
                body = Some(self.parse_top_block_body()?);
            } else if self.at_ident("schedule") {
                if seen_schedule {
                    return Err(ParseError::new(
                        tok.span,
                        "duplicate `schedule { ... }` section",
                    ));
                }
                seen_schedule = true;
                self.bump();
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
        let close_span = self.expect(&TokenKind::RBrace)?;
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
        };
        kernel.populate_pdl_readonly_from_abi();
        Ok(kernel)
    }

    fn parse_param_list(&mut self) -> Result<KernelAbi, ParseError> {
        self.expect(&TokenKind::LParen)?;
        let mut params = Vec::new();
        while !self.at(&TokenKind::RParen) {
            let (role_kw, role_span) = self.expect_ident(
                "parameter role (`act`, `weight`, `meta`, `out`, `scratch`, `state`, or `param`)",
            )?;
            if role_kw == "param" {
                let (pname, _) = self.expect_ident("scalar parameter name")?;
                self.expect(&TokenKind::Colon)?;
                let encoding = self.expect_quant_encoding("scalar parameter type")?;
                params.push(KernelAbiParam::Scalar(ScalarParam::new(pname, encoding)));
            } else {
                let role = parse_arg_role(&role_kw, role_span)?;
                let mut read_only = default_read_only(role);
                let mut layout = MemLayout::RowMajor;
                if self.at(&TokenKind::LParen) {
                    self.bump();
                    while !self.at(&TokenKind::RParen) {
                        let (m, mspan) = self.expect_ident("argument modifier")?;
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
                        if self.at(&TokenKind::Comma) {
                            self.bump();
                        } else {
                            break;
                        }
                    }
                    self.expect(&TokenKind::RParen)?;
                }
                let (aname, _) = self.expect_ident("buffer parameter name")?;
                self.expect(&TokenKind::Colon)?;
                let (encoding, shape) = if self.at_ident("Tensor") {
                    self.bump();
                    self.expect(&TokenKind::Lt)?;
                    self.expect(&TokenKind::LBracket)?;
                    let mut dims = Vec::new();
                    while !self.at(&TokenKind::RBracket) {
                        dims.push(self.parse_dim_expr()?);
                        if self.at(&TokenKind::Comma) {
                            self.bump();
                        } else {
                            break;
                        }
                    }
                    self.expect(&TokenKind::RBracket)?;
                    self.expect(&TokenKind::Comma)?;
                    let enc = self.expect_quant_encoding("Tensor element encoding")?;
                    self.expect(&TokenKind::Gt)?;
                    (enc, Some(dims))
                } else {
                    let enc = self.expect_quant_encoding("buffer element encoding")?;
                    let shape = if self.at(&TokenKind::LBracket) {
                        self.bump();
                        let mut dims = Vec::new();
                        while !self.at(&TokenKind::RBracket) {
                            dims.push(self.parse_dim_expr()?);
                            if self.at(&TokenKind::Comma) {
                                self.bump();
                            } else {
                                break;
                            }
                        }
                        self.expect(&TokenKind::RBracket)?;
                        Some(dims)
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
            if self.at(&TokenKind::Comma) {
                self.bump();
            } else {
                break;
            }
        }
        self.expect(&TokenKind::RParen)?;
        Ok(KernelAbi { params })
    }

    fn parse_schedule(
        &mut self,
        launch: &mut LaunchGeometry,
        pdl: &mut PdlPolicy,
    ) -> Result<(), ParseError> {
        self.expect(&TokenKind::LBrace)?;
        while !self.at(&TokenKind::RBrace) {
            let (field, fspan) = self.expect_ident("schedule field")?;
            self.expect(&TokenKind::Colon)?;
            match field.as_str() {
                "threads" => {
                    if self.at(&TokenKind::LBracket) {
                        launch.block_dim = self.parse_u32_triple("threads")?;
                    } else {
                        let x = self.expect_u32("threads")?;
                        launch.block_dim = [x, 1, 1];
                    }
                }
                "grid" => {
                    if self.at(&TokenKind::LBracket) {
                        launch.default_grid = self.parse_u32_triple("grid")?;
                    } else {
                        let x = self.expect_u32("grid")?;
                        launch.default_grid = [x, 1, 1];
                    }
                }
                "min_blocks" => {
                    launch.min_blocks_per_sm = self.expect_u32("min_blocks")?;
                }
                "cluster" => {
                    launch.cluster_size = self.expect_u32("cluster")?;
                }
                "pdl" => {
                    pdl.enabled = self.expect_bool("pdl")?;
                }
                "pdl_wait_after_preload" => {
                    pdl.wait_after_preload = self.expect_bool("pdl_wait_after_preload")?;
                }
                "pdl_trigger" => {
                    let (trig, tspan) = self.expect_ident("pdl_trigger")?;
                    pdl.trigger = match trig.as_str() {
                        "none" => PdlTrigger::None,
                        "before_epilogue" => PdlTrigger::BeforeEpilogue,
                        "after_store" => PdlTrigger::AfterStore,
                        "early_stage" => {
                            self.expect(&TokenKind::LParen)?;
                            let stage =
                                u8::try_from(self.expect_u32("early_stage")?).map_err(|_| {
                                    ParseError::new(tspan, "early_stage exceeds u8::MAX")
                                })?;
                            self.expect(&TokenKind::RParen)?;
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
            if self.at(&TokenKind::Comma) || self.at(&TokenKind::Semi) {
                self.bump();
            } else {
                break;
            }
        }
        self.expect(&TokenKind::RBrace)?;
        Ok(())
    }

    fn parse_u32_triple(&mut self, what: &str) -> Result<[u32; 3], ParseError> {
        self.expect(&TokenKind::LBracket)?;
        let x = self.expect_u32(what)?;
        self.expect(&TokenKind::Comma)?;
        let y = self.expect_u32(what)?;
        self.expect(&TokenKind::Comma)?;
        let z = self.expect_u32(what)?;
        if self.at(&TokenKind::Comma) {
            self.bump();
        }
        self.expect(&TokenKind::RBracket)?;
        Ok([x, y, z])
    }

    // ------------------------------------------------------------------------
    // Block-Level Statements (`BlockStmt`) & `shared` Declarations
    // ------------------------------------------------------------------------

    fn parse_top_block_body(&mut self) -> Result<Vec<BlockStmt>, ParseError> {
        self.expect(&TokenKind::LBrace)?;
        let mut stmts = Vec::new();
        while !self.at(&TokenKind::RBrace) {
            if self.at_ident("shared") {
                self.parse_shared_decl()?;
                continue;
            }
            stmts.push(self.parse_block_stmt()?);
        }
        self.expect(&TokenKind::RBrace)?;
        Ok(stmts)
    }

    fn parse_block_stmts(&mut self) -> Result<Vec<BlockStmt>, ParseError> {
        self.expect(&TokenKind::LBrace)?;
        let saved_vars = self.var_types.clone();
        let saved_tids = self.tid_vars.clone();
        let saved_bufs = self.buffers.clone();
        let mut stmts = Vec::new();
        while !self.at(&TokenKind::RBrace) {
            stmts.push(self.parse_block_stmt()?);
        }
        self.expect(&TokenKind::RBrace)?;
        self.var_types = saved_vars;
        self.tid_vars = saved_tids;
        self.buffers = saved_bufs;
        Ok(stmts)
    }

    fn parse_shared_decl(&mut self) -> Result<(), ParseError> {
        self.expect_keyword("shared")?;
        let (name, span) = self.expect_ident("shared allocation name")?;
        if self.shared_names.contains(&name) {
            return Err(ParseError::new(
                span,
                format!("duplicate shared allocation `{name}`"),
            ));
        }
        self.expect(&TokenKind::Colon)?;
        self.expect(&TokenKind::LBracket)?;
        let elem_ty = self.expect_scalar_type("shared element type")?;
        self.expect(&TokenKind::Semi)?;
        let count = self.expect_usize("shared element count")?;
        self.expect(&TokenKind::RBracket)?;

        let mut align_bytes = elem_ty.byte_size().max(4);
        let mut explicit_offset: Option<usize> = None;
        let mut init_values: Option<Vec<f64>> = None;

        loop {
            if self.at_ident("align") {
                self.bump();
                align_bytes = self.expect_usize("shared alignment")?;
            } else if self.at_ident("offset") {
                self.bump();
                explicit_offset = Some(self.expect_usize("shared byte offset")?);
            } else if self.at(&TokenKind::Eq) {
                self.bump();
                self.expect(&TokenKind::LBracket)?;
                let mut vals = Vec::new();
                while !self.at(&TokenKind::RBracket) {
                    vals.push(self.expect_f64_lit("shared initializer element")?);
                    if self.at(&TokenKind::Comma) {
                        self.bump();
                    } else {
                        break;
                    }
                }
                self.expect(&TokenKind::RBracket)?;
                init_values = Some(vals);
            } else {
                break;
            }
        }
        self.expect(&TokenKind::Semi)?;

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

    #[expect(
        clippy::too_many_lines,
        reason = "Dispatches all BlockStmt syntactic forms in LL(1) recursive descent."
    )]
    fn parse_block_stmt(&mut self) -> Result<BlockStmt, ParseError> {
        if self.at_ident("local") {
            let (name, elem_ty, len) = self.parse_local_decl()?;
            return Ok(BlockStmt::LocalArray { name, elem_ty, len });
        }

        if self.at_ident("let") {
            return self.parse_block_let_stmt();
        }

        if self.at_ident("if_uniform") {
            return self.parse_uniform_if();
        }

        if self.at_ident("for_uniform") {
            return self.parse_uniform_for();
        }

        if self.at_ident("lane_if") {
            return self.parse_block_lane_if();
        }

        if self.at_ident("lane_for") {
            return self.parse_block_lane_for();
        }

        if self.at_comptime_if() {
            return self.parse_block_comptime_if();
        }

        if self.at_comptime_for() {
            return self.parse_block_comptime_for();
        }

        if self.at_ident("sync") {
            return self.parse_sync_stmt();
        }

        if self.at_ident("pdl_wait") {
            self.bump();
            self.expect(&TokenKind::LParen)?;
            self.expect(&TokenKind::RParen)?;
            self.expect(&TokenKind::Semi)?;
            return Ok(BlockStmt::Pdl(PdlOp::Wait));
        }

        if self.at_ident("pdl_trigger") {
            self.bump();
            self.expect(&TokenKind::LParen)?;
            self.expect(&TokenKind::RParen)?;
            self.expect(&TokenKind::Semi)?;
            return Ok(BlockStmt::Pdl(PdlOp::Trigger));
        }

        if self.at_ident("atomic_add") {
            let (dst, space, buf, elem_ty, index, value, op) = self.parse_atomic_add_parts()?;
            return Ok(BlockStmt::AtomicRmw {
                dst,
                space,
                buf,
                elem_ty,
                index,
                value,
                op,
            });
        }

        if self.at_ident("vec_store") {
            let vs = self.parse_vec_store_stmt()?;
            return Ok(BlockStmt::VecStore(vs));
        }

        if self.at_ident("store") && self.peek_at(1).kind == TokenKind::Lt {
            let (space, buf, elem_ty, index, value, scope, align) =
                self.parse_explicit_store_stmt()?;
            return Ok(BlockStmt::Store {
                space,
                buf,
                elem_ty,
                index,
                value,
                scope,
                align,
            });
        }

        if self.at_ident("async_copy") {
            let op = self.parse_async_copy_stmt()?;
            return Ok(BlockStmt::AsyncCopy(op));
        }

        if self.at_ident("async_commit") {
            self.bump();
            self.expect(&TokenKind::LParen)?;
            self.expect(&TokenKind::RParen)?;
            self.expect(&TokenKind::Semi)?;
            return Ok(BlockStmt::AsyncCopy(AsyncCopyOp::CommitGroup));
        }

        if self.at_ident("async_wait") {
            self.bump();
            self.expect(&TokenKind::LParen)?;
            let pending = self.expect_u32("async_wait pending count")?;
            self.expect(&TokenKind::RParen)?;
            self.expect(&TokenKind::Semi)?;
            return Ok(BlockStmt::AsyncCopy(AsyncCopyOp::WaitGroup { pending }));
        }

        if self.at_ident("mma_tile") {
            let mma = self.parse_mma_tile_stmt()?;
            return Ok(BlockStmt::MmaTile(mma));
        }

        if self.at_ident("copy_tile") {
            let ct = self.parse_copy_tile_stmt()?;
            return Ok(BlockStmt::CopyTile(ct));
        }

        if self.at_ident("frag_zero") {
            return self.parse_frag_zero_stmt();
        }

        if self.at_ident("mma_accum") {
            let ma = self.parse_mma_accum_stmt()?;
            return Ok(BlockStmt::MmaAccum(ma));
        }

        if self.at_ident("frag_store") {
            let fs = self.parse_frag_store_stmt()?;
            return Ok(BlockStmt::FragStore(fs));
        }

        if self.at_ident("comment") && self.peek_at(1).kind == TokenKind::LParen {
            self.bump();
            self.expect(&TokenKind::LParen)?;
            let (text, _) = self.expect_string("comment text")?;
            self.expect(&TokenKind::RParen)?;
            self.expect(&TokenKind::Semi)?;
            return Ok(BlockStmt::Comment(text));
        }

        // Assignment `name = expr;` or indexed store `buf[idx] = expr;`
        let (ident, span) = self.expect_ident("block statement")?;
        if self.at(&TokenKind::Eq) {
            self.bump();
            let expr = self.parse_expr()?;
            self.expect(&TokenKind::Semi)?;
            self.update_tid_var_on_assign(&ident, &expr);
            return Ok(BlockStmt::Assign { name: ident, expr });
        }
        if self.at(&TokenKind::LBracket) {
            let (space, elem_ty, index, value, scope) = self.parse_indexed_store(&ident, span)?;
            return Ok(BlockStmt::Store {
                space,
                buf: ident,
                elem_ty,
                index,
                value,
                scope,
                align: AlignProof::Unaligned,
            });
        }
        Err(ParseError::new(
            span,
            format!("unexpected statement starting with `{ident}`"),
        ))
    }

    fn parse_local_decl(&mut self) -> Result<(String, ScalarType, usize), ParseError> {
        self.expect_keyword("local")?;
        let (name, _) = self.expect_ident("local array name")?;
        self.expect(&TokenKind::Colon)?;
        self.expect(&TokenKind::LBracket)?;
        let elem_ty = self.expect_scalar_type("local array element type")?;
        self.expect(&TokenKind::Semi)?;
        let len = self.expect_usize("local array length")?;
        self.expect(&TokenKind::RBracket)?;
        self.expect(&TokenKind::Semi)?;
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

    fn parse_block_let_stmt(&mut self) -> Result<BlockStmt, ParseError> {
        self.expect_keyword("let")?;
        if self.at_ident("mut") {
            self.bump();
        }
        let (name, _) = self.expect_ident("variable name")?;
        let explicit_ty = if self.at(&TokenKind::Colon) {
            self.bump();
            Some(self.expect_block_type("variable type")?)
        } else {
            None
        };
        self.expect(&TokenKind::Eq)?;

        // Special-case `block_reduce_{sum,max,min}(val, scratch, width [, trailing_barrier])`
        // which lowers directly to `BlockStmt::BlockReduce`.
        if let TokenKind::Ident(ref fn_name) = self.peek().kind
            && let Some(reduce_op) = match fn_name.as_str() {
                "block_reduce_sum" => Some(BlockReduceOp::Sum),
                "block_reduce_max" => Some(BlockReduceOp::Max),
                "block_reduce_min" => Some(BlockReduceOp::Min),
                _ => None,
            }
            && self.peek_at(1).kind == TokenKind::LParen
        {
            self.bump();
            self.expect(&TokenKind::LParen)?;
            let value = self.parse_expr()?;
            self.expect(&TokenKind::Comma)?;
            let (scratch, _) = self.expect_ident("block_reduce scratch shared buffer")?;
            self.expect(&TokenKind::Comma)?;
            let width = self.expect_u32("block_reduce width")?;
            let trailing_barrier = if self.at(&TokenKind::Comma) {
                self.bump();
                if self.at(&TokenKind::RParen) {
                    false
                } else {
                    let tb = self.expect_bool("trailing_barrier")?;
                    if self.at(&TokenKind::Comma) {
                        self.bump();
                    }
                    tb
                }
            } else {
                false
            };
            self.expect(&TokenKind::RParen)?;
            self.expect(&TokenKind::Semi)?;
            self.var_types
                .insert(name.clone(), BlockType::Scalar(ScalarType::F32));
            return Ok(BlockStmt::BlockReduce {
                dst: name,
                op: reduce_op,
                value,
                scratch,
                width,
                trailing_barrier,
            });
        }

        let expr = self.parse_expr()?;
        self.expect(&TokenKind::Semi)?;
        let ty = explicit_ty.unwrap_or_else(|| self.infer_expr_type(&expr));
        self.register_local_var(&name, ty, &expr);
        Ok(BlockStmt::Let { name, ty, expr })
    }

    fn parse_uniform_if(&mut self) -> Result<BlockStmt, ParseError> {
        self.expect_keyword("if_uniform")?;
        let cond = self.parse_expr()?;

        // Check for `if_uniform (<cond>) { return; }` -> `UniformEarlyReturn`
        self.expect(&TokenKind::LBrace)?;
        if self.at_ident("return") {
            let ret_span = self.bump().span;
            self.expect(&TokenKind::Semi)?;
            self.expect(&TokenKind::RBrace)?;
            if self.at_ident("else") {
                return Err(ParseError::new(
                    ret_span,
                    "`if_uniform (...) { return; }` cannot have an `else` branch",
                ));
            }
            return Ok(BlockStmt::UniformEarlyReturn { cond });
        }

        let saved_vars = self.var_types.clone();
        let saved_tids = self.tid_vars.clone();
        let saved_bufs = self.buffers.clone();
        let mut then_body = Vec::new();
        while !self.at(&TokenKind::RBrace) {
            then_body.push(self.parse_block_stmt()?);
        }
        self.expect(&TokenKind::RBrace)?;
        self.var_types = saved_vars;
        self.tid_vars = saved_tids;
        self.buffers = saved_bufs;

        let else_body = if self.at_ident("else") {
            self.bump();
            if self.at_ident("if_uniform") {
                vec![self.parse_uniform_if()?]
            } else {
                self.parse_block_stmts()?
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
        let (var, _) = self.expect_ident("loop induction variable")?;
        let explicit_ty = if self.at(&TokenKind::Colon) {
            self.bump();
            Some(self.expect_scalar_type("loop variable type")?)
        } else {
            None
        };
        self.expect_keyword("in")?;
        let start = self.parse_expr()?;
        self.expect(&TokenKind::Dot)?;
        self.expect(&TokenKind::Dot)?;
        let end = self.parse_expr()?;
        let ty = explicit_ty.unwrap_or_else(|| infer_for_loop_ty(&start, &self.var_types));

        let step = if self.at_ident("step") {
            self.bump();
            ForStep::Add(self.parse_expr()?)
        } else if self.at_ident("shr") {
            self.bump();
            ForStep::Shr(self.expect_u32("shr shift amount")?)
        } else {
            default_step_for_ty(ty)
        };

        let unroll = if self.at_ident("unroll") {
            self.bump();
            if matches!(self.peek().kind, TokenKind::Int(_)) {
                Some(self.expect_u32("unroll factor")?)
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
        self.expect_keyword("for_uniform")?;
        let h = self.parse_for_header()?;
        let saved_vars = self.var_types.clone();
        self.var_types
            .insert(h.var.clone(), BlockType::Scalar(h.ty));
        let body = self.parse_block_stmts()?;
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
        self.expect_keyword("lane_if")?;
        let cond = self.parse_expr()?;
        let prev_single = self.in_single_thread;
        self.in_single_thread = prev_single || cond_is_single_thread(&cond, &self.tid_vars);
        let then_body = self.parse_lane_stmts()?;
        self.in_single_thread = prev_single;

        if self.at_ident("else") {
            self.bump();
            let else_body = if self.at_ident("lane_if") || self.at_ident("if") {
                vec![self.parse_lane_if_stmt()?]
            } else {
                self.parse_lane_stmts()?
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
        self.expect_keyword("lane_for")?;
        let h = self.parse_for_header()?;
        let saved_vars = self.var_types.clone();
        self.var_types
            .insert(h.var.clone(), BlockType::Scalar(h.ty));
        let body = self.parse_lane_stmts()?;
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

    fn parse_block_comptime_if(&mut self) -> Result<BlockStmt, ParseError> {
        self.bump_comptime_if()?;
        self.parse_block_comptime_if_after_kw()
    }

    fn parse_block_comptime_if_after_kw(&mut self) -> Result<BlockStmt, ParseError> {
        let cond = self.parse_expr()?;
        let then_body = self.parse_block_stmts()?;
        let else_body = if self.at_ident("else") {
            self.bump();
            if self.at_comptime_if() {
                vec![self.parse_block_comptime_if()?]
            } else if self.at_ident("if") {
                self.bump();
                vec![self.parse_block_comptime_if_after_kw()?]
            } else {
                self.parse_block_stmts()?
            }
        } else {
            Vec::new()
        };
        Ok(BlockStmt::ComptimeIf {
            cond,
            then_body,
            else_body,
        })
    }

    fn parse_block_comptime_for(&mut self) -> Result<BlockStmt, ParseError> {
        self.bump_comptime_for()?;
        let (var, _) = self.expect_ident("comptime loop variable")?;
        self.expect_keyword("in")?;
        let start = self.parse_expr()?;
        self.expect(&TokenKind::Dot)?;
        self.expect(&TokenKind::Dot)?;
        let end = self.parse_expr()?;
        let saved_vars = self.var_types.clone();
        self.var_types
            .insert(var.clone(), BlockType::Scalar(ScalarType::U32));
        let body = self.parse_block_stmts()?;
        self.var_types = saved_vars;
        Ok(BlockStmt::ComptimeFor {
            var,
            start,
            end,
            body,
        })
    }

    fn parse_sync_stmt(&mut self) -> Result<BlockStmt, ParseError> {
        self.expect_keyword("sync")?;
        self.expect(&TokenKind::LParen)?;
        let (scope_s, scope_span) =
            self.expect_ident("sync scope (`cta`, `warp`, `cluster`, or `device`)")?;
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
        self.expect(&TokenKind::Comma)?;
        let (mem_s, mem_span) =
            self.expect_ident("sync memory space (`shared`, `global`, or `none`)")?;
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
        if self.at(&TokenKind::Comma) {
            self.bump();
            if !self.at(&TokenKind::RParen) {
                let (kind_s, kind_span) =
                    self.expect_ident("sync kind (`exec_only`, `mem_only`, or `exec_and_mem`)")?;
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
        self.expect(&TokenKind::RParen)?;
        self.expect(&TokenKind::Semi)?;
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
        self.expect_keyword("atomic_add")?;
        self.expect(&TokenKind::LParen)?;
        let (space_s, space_span) =
            self.expect_ident("atomic memory space (`shared` or `global`)")?;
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
        self.expect(&TokenKind::Comma)?;
        let (buf, buf_span) = self.expect_ident("atomic target buffer")?;
        self.expect(&TokenKind::LBracket)?;
        let index = self.parse_expr()?;
        self.expect(&TokenKind::RBracket)?;
        self.expect(&TokenKind::Comma)?;
        let value = self.parse_expr()?;
        if self.at(&TokenKind::Comma) {
            self.bump();
        }
        self.expect(&TokenKind::RParen)?;
        let dst = if self.at(&TokenKind::Arrow) {
            self.bump();
            let (d, _) = self.expect_ident("atomic destination variable")?;
            Some(d)
        } else {
            None
        };
        self.expect(&TokenKind::Semi)?;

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
        self.expect_keyword("vec_store")?;
        self.expect(&TokenKind::Lt)?;
        let (vty, vspan) = self.expect_ident("vector type (e.g. `u32x4`, `f32x4`)")?;
        let (elem_ty, lanes) = parse_vector_type_opt(&vty).ok_or_else(|| {
            ParseError::new(
                vspan,
                format!("invalid vector type `{vty}`; expected `<scalar>x<2|4|8>`"),
            )
        })?;
        self.expect(&TokenKind::Gt)?;
        self.expect(&TokenKind::LParen)?;
        let (buf, buf_span) = self.expect_ident("vec_store target buffer")?;
        let binding = self.lookup_buffer(&buf, buf_span)?;
        self.expect(&TokenKind::Comma)?;
        let index = self.parse_expr()?;
        self.expect(&TokenKind::Comma)?;
        let value = self.parse_expr()?;
        let default_align = AlignProof::StaticMultiple(elem_ty.byte_size() * usize::from(lanes));
        let (align, label) =
            self.parse_optional_vec_opts(default_align, format!("vec_store_{buf}"))?;
        self.expect(&TokenKind::RParen)?;
        self.expect(&TokenKind::Semi)?;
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

    fn parse_optional_vec_opts(
        &mut self,
        default_align: AlignProof,
        default_label: String,
    ) -> Result<(AlignProof, String), ParseError> {
        let mut align = default_align;
        let mut label = default_label;
        while self.at(&TokenKind::Comma) {
            self.bump();
            if self.at(&TokenKind::RParen) {
                break;
            }
            let (opt, ospan) = self.expect_ident("vector option (`align` or `label`)")?;
            self.expect(&TokenKind::Eq)?;
            match opt.as_str() {
                "align" => align = self.parse_align_proof()?,
                "label" => label = self.expect_string("label string")?.0,
                other => {
                    return Err(ParseError::new(
                        ospan,
                        format!("unknown vector option `{other}`; expected `align` or `label`"),
                    ));
                }
            }
        }
        Ok((align, label))
    }

    fn parse_align_proof(&mut self) -> Result<AlignProof, ParseError> {
        let (kind, span) =
            self.expect_ident("alignment proof (`static`, `runtime`, `unaligned`)")?;
        match kind.as_str() {
            "unaligned" => Ok(AlignProof::Unaligned),
            "static" => {
                self.expect(&TokenKind::LParen)?;
                let bytes = self.expect_usize("static alignment bytes")?;
                self.expect(&TokenKind::RParen)?;
                Ok(AlignProof::StaticMultiple(bytes))
            }
            "runtime" => {
                self.expect(&TokenKind::LParen)?;
                let alignment = self.expect_usize("runtime alignment bytes")?;
                self.expect(&TokenKind::Comma)?;
                let (guard_expr, _) = self.expect_string("runtime alignment guard identifier")?;
                self.expect(&TokenKind::RParen)?;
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

    fn parse_access_scope(&mut self) -> Result<AccessScope, ParseError> {
        let (s, span) =
            self.expect_ident("access scope (`single_thread`, `disjoint`, or `cross_warp`)")?;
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

    fn parse_mem_space(&mut self) -> Result<MemSpace, ParseError> {
        let (s, span) =
            self.expect_ident("memory space (`global`, `shared`, `local`, or `constant`)")?;
        match s.as_str() {
            "global" => Ok(MemSpace::Global),
            "shared" => Ok(MemSpace::Shared),
            "local" | "register" => Ok(MemSpace::Register),
            "constant" => Ok(MemSpace::Constant),
            other => Err(ParseError::new(
                span,
                format!("unknown memory space `{other}`"),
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
        self.expect_keyword("store")?;
        self.expect(&TokenKind::Lt)?;
        let elem_ty = self.expect_scalar_type("store element type")?;
        self.expect(&TokenKind::Gt)?;
        self.expect(&TokenKind::LParen)?;
        let space = self.parse_mem_space()?;
        self.expect(&TokenKind::Comma)?;
        let (buf, _) = self.expect_ident("store target buffer")?;
        self.expect(&TokenKind::Comma)?;
        let index = self.parse_expr()?;
        self.expect(&TokenKind::Comma)?;
        let value = self.parse_expr()?;
        let mut scope =
            infer_default_access_scope(space, &index, &self.tid_vars, self.in_single_thread);
        let mut align = AlignProof::Unaligned;
        while self.at(&TokenKind::Comma) {
            self.bump();
            if self.at(&TokenKind::RParen) {
                break;
            }
            let (opt, ospan) = self.expect_ident("store option (`scope` or `align`)")?;
            self.expect(&TokenKind::Eq)?;
            match opt.as_str() {
                "scope" => scope = self.parse_access_scope()?,
                "align" => align = self.parse_align_proof()?,
                other => {
                    return Err(ParseError::new(
                        ospan,
                        format!("unknown store option `{other}`; expected `scope` or `align`"),
                    ));
                }
            }
        }
        self.expect(&TokenKind::RParen)?;
        self.expect(&TokenKind::Semi)?;
        Ok((space, buf, elem_ty, index, value, scope, align))
    }

    fn parse_async_copy_stmt(&mut self) -> Result<AsyncCopyOp, ParseError> {
        self.expect_keyword("async_copy")?;
        self.expect(&TokenKind::LParen)?;
        let (dst_shared, _) = self.expect_ident("async_copy destination shared buffer")?;
        self.expect(&TokenKind::LBracket)?;
        let dst_index = self.parse_expr()?;
        self.expect(&TokenKind::RBracket)?;
        self.expect(&TokenKind::Comma)?;
        let (src_global, _) = self.expect_ident("async_copy source global buffer")?;
        self.expect(&TokenKind::LBracket)?;
        let src_index = self.parse_expr()?;
        self.expect(&TokenKind::RBracket)?;
        self.expect(&TokenKind::Comma)?;
        let bytes = self.expect_usize("async_copy byte count")?;
        let default_align = AlignProof::StaticMultiple(bytes);
        let (align, label) = self.parse_optional_vec_opts(
            default_align,
            format!("async_copy_{dst_shared}_{src_global}"),
        )?;
        self.expect(&TokenKind::RParen)?;
        self.expect(&TokenKind::Semi)?;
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

    #[expect(
        clippy::too_many_lines,
        reason = "Parses full 11-arg compute mma_tile plus optional direct_dst, fast, and guard clauses."
    )]
    fn parse_mma_tile_stmt(&mut self) -> Result<MmaTileOp, ParseError> {
        self.expect_keyword("mma_tile")?;
        self.expect(&TokenKind::Lt)?;
        let m = self.expect_u32("MMA M")?;
        self.expect(&TokenKind::Comma)?;
        let n = self.expect_u32("MMA N")?;
        self.expect(&TokenKind::Comma)?;
        let k = self.expect_u32("MMA K")?;
        self.expect(&TokenKind::Gt)?;
        self.expect(&TokenKind::LParen)?;

        let (a_buf, a_span) = self.expect_ident("MMA operand A buffer")?;
        let a_binding = self.lookup_buffer(&a_buf, a_span)?;
        let a_src = if self.shared_names.contains(&a_buf) {
            MmaSourceKind::SharedTile
        } else {
            MmaSourceKind::DeviceTensor
        };
        self.expect(&TokenKind::Comma)?;

        // Check 2-arg form `mma_tile<M, N, K>(a_buf, b_buf)` (compute = None) vs full 11-arg form.
        let (b_buf, b_src, compute) = if matches!(self.peek().kind, TokenKind::Ident(_))
            && self.peek_at(1).kind == TokenKind::RParen
        {
            let (b_buf, _) = self.expect_ident("MMA operand B buffer")?;
            let b_src = if self.shared_names.contains(&b_buf) {
                MmaSourceKind::SharedTile
            } else {
                MmaSourceKind::DeviceTensor
            };
            (b_buf, b_src, None)
        } else {
            let a_offset = self.parse_expr()?;
            self.expect(&TokenKind::Comma)?;
            let lda = self.parse_expr()?;
            self.expect(&TokenKind::Comma)?;
            let (b_buf, b_span) = self.expect_ident("MMA operand B buffer")?;
            let b_binding = self.lookup_buffer(&b_buf, b_span)?;
            let b_src = if self.shared_names.contains(&b_buf) {
                MmaSourceKind::SharedTile
            } else {
                MmaSourceKind::DeviceTensor
            };
            self.expect(&TokenKind::Comma)?;
            let b_offset = self.parse_expr()?;
            self.expect(&TokenKind::Comma)?;
            let ldb = self.parse_expr()?;
            self.expect(&TokenKind::Comma)?;
            let (c_shared, _) = self.expect_ident("MMA accumulator C shared buffer")?;
            self.expect(&TokenKind::Comma)?;
            let m_valid = self.parse_expr()?;
            self.expect(&TokenKind::Comma)?;
            let n_valid = self.parse_expr()?;
            self.expect(&TokenKind::Comma)?;
            let transpose_b = self.expect_bool("transpose_b")?;
            self.expect(&TokenKind::Comma)?;
            let zero_init_c = self.expect_bool("zero_init")?;
            if self.at(&TokenKind::Comma) {
                self.bump();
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
        self.expect(&TokenKind::RParen)?;

        let mut compute = compute;
        let mut label = format!("mma_{m}x{n}x{k}_{a_buf}_{b_buf}");
        let mut in_dynamic_loop = false;
        let mut fast_body = Vec::new();
        let mut tail_guard = MmaTailGuard::StaticallyFull;
        let mut ended_with_brace = false;

        loop {
            if self.at_ident("direct_dst") {
                self.bump();
                self.expect(&TokenKind::LParen)?;
                let (dst_buf, dst_span) = self.expect_ident("direct_dst buffer")?;
                let dst_binding = self.lookup_buffer(&dst_buf, dst_span)?;
                self.expect(&TokenKind::Comma)?;
                let c_offset = self.parse_expr()?;
                self.expect(&TokenKind::Comma)?;
                let ldc = self.parse_expr()?;
                self.expect(&TokenKind::Comma)?;
                let add_inplace = self.expect_bool("add_inplace")?;
                self.expect(&TokenKind::RParen)?;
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
            } else if self.at_ident("dynamic") {
                self.bump();
                in_dynamic_loop = true;
                ended_with_brace = false;
            } else if self.at_ident("label") {
                self.bump();
                label = self.expect_string("mma label")?.0;
                ended_with_brace = false;
            } else if self.at_ident("fast") {
                self.bump();
                fast_body = self.parse_block_stmts()?;
                ended_with_brace = true;
            } else if self.at_ident("guard") {
                self.bump();
                let guard_cond = self.parse_expr()?;
                self.expect_keyword("else")?;
                let tail_fallback = self.parse_block_stmts()?;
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
            if self.at(&TokenKind::Semi) {
                self.bump();
            }
        } else {
            self.expect(&TokenKind::Semi)?;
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

    fn parse_swizzle_mode(&mut self) -> Result<SwizzleMode, ParseError> {
        let (kw, span) = self.expect_ident("swizzle mode (`none` or `xor`)")?;
        match kw.as_str() {
            "none" => Ok(SwizzleMode::None),
            "xor" => {
                self.expect(&TokenKind::LParen)?;
                let bits = u8::try_from(self.expect_u32("swizzle bits")?)
                    .map_err(|_| ParseError::new(span, "swizzle bits exceeds u8::MAX"))?;
                self.expect(&TokenKind::Comma)?;
                let base = u8::try_from(self.expect_u32("swizzle base")?)
                    .map_err(|_| ParseError::new(span, "swizzle base exceeds u8::MAX"))?;
                self.expect(&TokenKind::Comma)?;
                let shift = u8::try_from(self.expect_u32("swizzle shift")?)
                    .map_err(|_| ParseError::new(span, "swizzle shift exceeds u8::MAX"))?;
                self.expect(&TokenKind::RParen)?;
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

    fn parse_copy_tile_stmt(&mut self) -> Result<CopyTileOp, ParseError> {
        self.expect_keyword("copy_tile")?;
        self.expect(&TokenKind::Lt)?;
        let elem_ty = self.expect_scalar_type("copy_tile element type")?;
        self.expect(&TokenKind::Comma)?;
        let rows = self.expect_u32("copy_tile rows")?;
        self.expect(&TokenKind::Comma)?;
        let cols = self.expect_u32("copy_tile cols")?;
        self.expect(&TokenKind::Gt)?;
        self.expect(&TokenKind::LParen)?;
        let src_space = self.parse_mem_space()?;
        self.expect(&TokenKind::Comma)?;
        let (src_buf, _) = self.expect_ident("copy_tile source buffer")?;
        self.expect(&TokenKind::Comma)?;
        let src_offset = self.parse_expr()?;
        self.expect(&TokenKind::Comma)?;
        let src_stride = self.parse_expr()?;
        self.expect(&TokenKind::Comma)?;
        let dst_space = self.parse_mem_space()?;
        self.expect(&TokenKind::Comma)?;
        let (dst_buf, _) = self.expect_ident("copy_tile destination buffer")?;
        self.expect(&TokenKind::Comma)?;
        let dst_offset = self.parse_expr()?;
        self.expect(&TokenKind::Comma)?;
        let dst_stride = self.parse_expr()?;
        let mut swizzle = SwizzleMode::None;
        let mut align = AlignProof::Unaligned;
        let mut row_limit = None;
        let mut col_limit = None;
        let mut label = format!("copy_tile_{src_buf}_to_{dst_buf}");
        while self.at(&TokenKind::Comma) {
            self.bump();
            if self.at(&TokenKind::RParen) {
                break;
            }
            let (opt, ospan) = self.expect_ident("copy_tile option")?;
            self.expect(&TokenKind::Eq)?;
            match opt.as_str() {
                "swizzle" => swizzle = self.parse_swizzle_mode()?,
                "align" => align = self.parse_align_proof()?,
                "row_limit" => row_limit = Some(self.parse_expr()?),
                "col_limit" => col_limit = Some(self.parse_expr()?),
                "label" => label = self.expect_string("copy_tile label")?.0,
                other => {
                    return Err(ParseError::new(
                        ospan,
                        format!("unknown copy_tile option `{other}`"),
                    ));
                }
            }
        }
        self.expect(&TokenKind::RParen)?;
        self.expect(&TokenKind::Semi)?;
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

    fn parse_frag_zero_stmt(&mut self) -> Result<BlockStmt, ParseError> {
        let span = self.expect_keyword("frag_zero")?;
        let (name, _) = self.expect_ident("fragment accumulator name")?;
        self.expect(&TokenKind::Colon)?;
        self.expect_keyword("frag")?;
        self.expect(&TokenKind::Lt)?;
        let elem_ty = self.expect_scalar_type("fragment element type")?;
        self.expect(&TokenKind::Comma)?;
        let rows = u8::try_from(self.expect_u32("fragment rows")?)
            .map_err(|_| ParseError::new(span, "fragment rows exceeds u8::MAX"))?;
        self.expect(&TokenKind::Comma)?;
        let cols = u8::try_from(self.expect_u32("fragment cols")?)
            .map_err(|_| ParseError::new(span, "fragment cols exceeds u8::MAX"))?;
        self.expect(&TokenKind::Gt)?;
        self.expect(&TokenKind::Semi)?;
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

    fn parse_mma_accum_stmt(&mut self) -> Result<MmaAccumOp, ParseError> {
        let span = self.expect_keyword("mma_accum")?;
        self.expect(&TokenKind::Lt)?;
        let m = u8::try_from(self.expect_u32("mma_accum M")?)
            .map_err(|_| ParseError::new(span, "mma_accum M exceeds u8::MAX"))?;
        self.expect(&TokenKind::Comma)?;
        let n = u8::try_from(self.expect_u32("mma_accum N")?)
            .map_err(|_| ParseError::new(span, "mma_accum N exceeds u8::MAX"))?;
        self.expect(&TokenKind::Comma)?;
        let k = u8::try_from(self.expect_u32("mma_accum K")?)
            .map_err(|_| ParseError::new(span, "mma_accum K exceeds u8::MAX"))?;
        self.expect(&TokenKind::Gt)?;
        self.expect(&TokenKind::LParen)?;
        let (acc, _) = self.expect_ident("mma_accum accumulator")?;
        self.expect(&TokenKind::Comma)?;
        let (a_buf, a_span) = self.expect_ident("mma_accum A buffer")?;
        let mut a_ty = self
            .lookup_buffer(&a_buf, a_span)
            .map_or(ScalarType::F16, |b| b.elem_ty);
        self.expect(&TokenKind::Comma)?;
        let a_offset = self.parse_expr()?;
        self.expect(&TokenKind::Comma)?;
        let a_stride = self.parse_expr()?;
        self.expect(&TokenKind::Comma)?;
        let (b_buf, b_span) = self.expect_ident("mma_accum B buffer")?;
        let mut b_ty = self
            .lookup_buffer(&b_buf, b_span)
            .map_or(ScalarType::F16, |b| b.elem_ty);
        self.expect(&TokenKind::Comma)?;
        let b_offset = self.parse_expr()?;
        self.expect(&TokenKind::Comma)?;
        let b_stride = self.parse_expr()?;
        self.expect(&TokenKind::Comma)?;
        let b_transposed = self.expect_bool("b_transposed")?;
        let mut a_swizzle = SwizzleMode::None;
        let mut b_swizzle = SwizzleMode::None;
        let mut label = format!("mma_accum_{m}x{n}x{k}_{acc}");
        while self.at(&TokenKind::Comma) {
            self.bump();
            if self.at(&TokenKind::RParen) {
                break;
            }
            let (opt, ospan) = self.expect_ident("mma_accum option")?;
            self.expect(&TokenKind::Eq)?;
            match opt.as_str() {
                "a_ty" => a_ty = self.expect_scalar_type("a_ty")?,
                "b_ty" => b_ty = self.expect_scalar_type("b_ty")?,
                "a_swizzle" => a_swizzle = self.parse_swizzle_mode()?,
                "b_swizzle" => b_swizzle = self.parse_swizzle_mode()?,
                "label" => label = self.expect_string("mma_accum label")?.0,
                other => {
                    return Err(ParseError::new(
                        ospan,
                        format!("unknown mma_accum option `{other}`"),
                    ));
                }
            }
        }
        self.expect(&TokenKind::RParen)?;
        self.expect(&TokenKind::Semi)?;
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

    fn parse_frag_store_stmt(&mut self) -> Result<FragStoreOp, ParseError> {
        let span = self.expect_keyword("frag_store")?;
        self.expect(&TokenKind::Lt)?;
        let dst_ty = self.expect_scalar_type("frag_store dst_ty")?;
        self.expect(&TokenKind::Comma)?;
        let m = u8::try_from(self.expect_u32("frag_store M")?)
            .map_err(|_| ParseError::new(span, "frag_store M exceeds u8::MAX"))?;
        self.expect(&TokenKind::Comma)?;
        let n = u8::try_from(self.expect_u32("frag_store N")?)
            .map_err(|_| ParseError::new(span, "frag_store N exceeds u8::MAX"))?;
        self.expect(&TokenKind::Gt)?;
        self.expect(&TokenKind::LParen)?;
        let (src, _) = self.expect_ident("frag_store source fragment")?;
        self.expect(&TokenKind::Comma)?;
        let dst_space = self.parse_mem_space()?;
        self.expect(&TokenKind::Comma)?;
        let (dst_buf, _) = self.expect_ident("frag_store dst buffer")?;
        self.expect(&TokenKind::Comma)?;
        let dst_offset = self.parse_expr()?;
        self.expect(&TokenKind::Comma)?;
        let dst_stride = self.parse_expr()?;
        let mut row_limit = None;
        let mut col_limit = None;
        let mut label = format!("frag_store_{src}_to_{dst_buf}");
        while self.at(&TokenKind::Comma) {
            self.bump();
            if self.at(&TokenKind::RParen) {
                break;
            }
            let (opt, ospan) = self.expect_ident("frag_store option")?;
            self.expect(&TokenKind::Eq)?;
            match opt.as_str() {
                "row_limit" => row_limit = Some(self.parse_expr()?),
                "col_limit" => col_limit = Some(self.parse_expr()?),
                "label" => label = self.expect_string("frag_store label")?.0,
                other => {
                    return Err(ParseError::new(
                        ospan,
                        format!("unknown frag_store option `{other}`"),
                    ));
                }
            }
        }
        self.expect(&TokenKind::RParen)?;
        let guard = if self.at_ident("guard") {
            self.bump();
            let guard_cond = self.parse_expr()?;
            self.expect_keyword("else")?;
            let tail_fallback = self.parse_block_stmts()?;
            if self.at(&TokenKind::Semi) {
                self.bump();
            }
            Some(MmaTailGuard::UniformGuarded {
                guard_cond,
                tail_fallback,
            })
        } else {
            self.expect(&TokenKind::Semi)?;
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

    fn parse_indexed_store(
        &mut self,
        buf: &str,
        span: Span,
    ) -> Result<(MemSpace, ScalarType, BlockExpr, BlockExpr, AccessScope), ParseError> {
        let binding = self.lookup_buffer(buf, span)?;
        self.expect(&TokenKind::LBracket)?;
        let index = self.parse_expr()?;
        self.expect(&TokenKind::RBracket)?;
        self.expect(&TokenKind::Eq)?;
        let value = self.parse_expr()?;
        self.expect(&TokenKind::Semi)?;
        let scope = infer_default_access_scope(
            binding.space,
            &index,
            &self.tid_vars,
            self.in_single_thread,
        );
        Ok((binding.space, binding.elem_ty, index, value, scope))
    }

    // ------------------------------------------------------------------------
    // Strictly Lane-Local Statements (`LaneStmt`)
    // ------------------------------------------------------------------------

    fn parse_lane_stmts(&mut self) -> Result<Vec<LaneStmt>, ParseError> {
        self.expect(&TokenKind::LBrace)?;
        let saved_vars = self.var_types.clone();
        let saved_tids = self.tid_vars.clone();
        let saved_bufs = self.buffers.clone();
        let mut stmts = Vec::new();
        while !self.at(&TokenKind::RBrace) {
            stmts.push(self.parse_lane_stmt()?);
        }
        self.expect(&TokenKind::RBrace)?;
        self.var_types = saved_vars;
        self.tid_vars = saved_tids;
        self.buffers = saved_bufs;
        Ok(stmts)
    }

    #[expect(
        clippy::too_many_lines,
        reason = "Parses all LaneStmt forms and rejects CTA-collective statements at parse time."
    )]
    fn parse_lane_stmt(&mut self) -> Result<LaneStmt, ParseError> {
        // Explicitly reject CTA-collective statements inside lane-divergent regions.
        if let TokenKind::Ident(ref kw) = self.peek().kind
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
                self.peek().span,
                format!(
                    "CTA-collective statement `{kw}` is illegal inside a lane-divergent (`lane_if` / `lane_for`) region"
                ),
            ));
        }

        if self.at_ident("local") {
            let (name, elem_ty, len) = self.parse_local_decl()?;
            return Ok(LaneStmt::LocalArray { name, elem_ty, len });
        }

        if self.at_ident("let") {
            self.bump();
            if self.at_ident("mut") {
                self.bump();
            }
            let (name, _) = self.expect_ident("variable name")?;
            let explicit_ty = if self.at(&TokenKind::Colon) {
                self.bump();
                Some(self.expect_block_type("variable type")?)
            } else {
                None
            };
            self.expect(&TokenKind::Eq)?;
            if let TokenKind::Ident(ref fn_name) = self.peek().kind
                && matches!(
                    fn_name.as_str(),
                    "block_reduce_sum" | "block_reduce_max" | "block_reduce_min"
                )
            {
                return Err(ParseError::new(
                    self.peek().span,
                    format!(
                        "`{fn_name}` is a CTA-collective reduction and is illegal inside a lane-divergent region"
                    ),
                ));
            }
            let expr = self.parse_expr()?;
            self.expect(&TokenKind::Semi)?;
            let ty = explicit_ty.unwrap_or_else(|| self.infer_expr_type(&expr));
            self.register_local_var(&name, ty, &expr);
            return Ok(LaneStmt::Let { name, ty, expr });
        }

        if self.at_ident("lane_if") || self.at_ident("if") {
            return self.parse_lane_if_stmt();
        }

        if self.at_ident("lane_for") || self.at_ident("for") {
            self.bump();
            let h = self.parse_for_header()?;
            let saved_vars = self.var_types.clone();
            self.var_types
                .insert(h.var.clone(), BlockType::Scalar(h.ty));
            let body = self.parse_lane_stmts()?;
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

        if self.at_comptime_if() {
            return self.parse_lane_comptime_if();
        }

        if self.at_comptime_for() {
            self.bump_comptime_for()?;
            let (var, _) = self.expect_ident("comptime loop variable")?;
            self.expect_keyword("in")?;
            let start = self.parse_expr()?;
            self.expect(&TokenKind::Dot)?;
            self.expect(&TokenKind::Dot)?;
            let end = self.parse_expr()?;
            let saved_vars = self.var_types.clone();
            self.var_types
                .insert(var.clone(), BlockType::Scalar(ScalarType::U32));
            let body = self.parse_lane_stmts()?;
            self.var_types = saved_vars;
            return Ok(LaneStmt::ComptimeFor {
                var,
                start,
                end,
                body,
            });
        }

        if self.at_ident("atomic_add") {
            let (dst, space, buf, elem_ty, index, value, op) = self.parse_atomic_add_parts()?;
            return Ok(LaneStmt::AtomicRmw {
                dst,
                space,
                buf,
                elem_ty,
                index,
                value,
                op,
            });
        }

        if self.at_ident("vec_store") {
            let vs = self.parse_vec_store_stmt()?;
            return Ok(LaneStmt::VecStore(vs));
        }

        if self.at_ident("store") && self.peek_at(1).kind == TokenKind::Lt {
            let (space, buf, elem_ty, index, value, scope, align) =
                self.parse_explicit_store_stmt()?;
            return Ok(LaneStmt::Store {
                space,
                buf,
                elem_ty,
                index,
                value,
                scope,
                align,
            });
        }

        if self.at_ident("comment") && self.peek_at(1).kind == TokenKind::LParen {
            self.bump();
            self.expect(&TokenKind::LParen)?;
            let (text, _) = self.expect_string("comment text")?;
            self.expect(&TokenKind::RParen)?;
            self.expect(&TokenKind::Semi)?;
            return Ok(LaneStmt::Comment(text));
        }

        let (ident, span) = self.expect_ident("lane statement")?;
        if self.at(&TokenKind::Eq) {
            self.bump();
            let expr = self.parse_expr()?;
            self.expect(&TokenKind::Semi)?;
            self.update_tid_var_on_assign(&ident, &expr);
            return Ok(LaneStmt::Assign { name: ident, expr });
        }
        if self.at(&TokenKind::LBracket) {
            let (space, elem_ty, index, value, scope) = self.parse_indexed_store(&ident, span)?;
            return Ok(LaneStmt::Store {
                space,
                buf: ident,
                elem_ty,
                index,
                value,
                scope,
                align: AlignProof::Unaligned,
            });
        }
        Err(ParseError::new(
            span,
            format!("unexpected lane statement starting with `{ident}`"),
        ))
    }

    fn parse_lane_if_stmt(&mut self) -> Result<LaneStmt, ParseError> {
        self.bump(); // `lane_if` or `if`
        let cond = self.parse_expr()?;
        let prev_single = self.in_single_thread;
        self.in_single_thread = prev_single || cond_is_single_thread(&cond, &self.tid_vars);
        let then_body = self.parse_lane_stmts()?;
        self.in_single_thread = prev_single;
        let else_body = if self.at_ident("else") {
            self.bump();
            if self.at_ident("lane_if") || self.at_ident("if") {
                vec![self.parse_lane_if_stmt()?]
            } else {
                self.parse_lane_stmts()?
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
    // Expressions (`BlockExpr`)
    // ------------------------------------------------------------------------

    fn parse_expr(&mut self) -> Result<BlockExpr, ParseError> {
        self.parse_or()
    }

    fn parse_or(&mut self) -> Result<BlockExpr, ParseError> {
        let mut lhs = self.parse_and()?;
        while self.at(&TokenKind::OrOr) {
            self.bump();
            let rhs = self.parse_and()?;
            lhs = lhs.bin(BlockBinaryOp::Or, rhs);
        }
        Ok(lhs)
    }

    fn parse_and(&mut self) -> Result<BlockExpr, ParseError> {
        let mut lhs = self.parse_cmp()?;
        while self.at(&TokenKind::AndAnd) {
            self.bump();
            let rhs = self.parse_cmp()?;
            lhs = lhs.bin(BlockBinaryOp::And, rhs);
        }
        Ok(lhs)
    }

    fn parse_lane_comptime_if(&mut self) -> Result<LaneStmt, ParseError> {
        self.bump_comptime_if()?;
        self.parse_lane_comptime_if_after_kw()
    }

    fn parse_lane_comptime_if_after_kw(&mut self) -> Result<LaneStmt, ParseError> {
        let cond = self.parse_expr()?;
        let then_body = self.parse_lane_stmts()?;
        let else_body = if self.at_ident("else") {
            self.bump();
            if self.at_comptime_if() {
                vec![self.parse_lane_comptime_if()?]
            } else if self.at_ident("if") {
                self.bump();
                vec![self.parse_lane_comptime_if_after_kw()?]
            } else {
                self.parse_lane_stmts()?
            }
        } else {
            Vec::new()
        };
        Ok(LaneStmt::ComptimeIf {
            cond,
            then_body,
            else_body,
        })
    }

    fn parse_cmp(&mut self) -> Result<BlockExpr, ParseError> {
        let mut lhs = if let Some(pred) = self.try_parse_target_or_dtype_predicate()? {
            pred
        } else {
            self.parse_bitor()?
        };
        loop {
            let op = match self.peek().kind {
                TokenKind::EqEq => BlockBinaryOp::Eq,
                TokenKind::BangEq => BlockBinaryOp::Ne,
                TokenKind::Lt if !self.at_adjacent_shift(&TokenKind::Lt) => BlockBinaryOp::Lt,
                TokenKind::Le => BlockBinaryOp::Le,
                TokenKind::Gt if !self.at_adjacent_shift(&TokenKind::Gt) => BlockBinaryOp::Gt,
                TokenKind::Ge => BlockBinaryOp::Ge,
                _ => break,
            };
            self.bump();
            let rhs = self.parse_bitor()?;
            lhs = lhs.bin(op, rhs);
        }
        Ok(lhs)
    }

    fn try_parse_target_or_dtype_predicate(&mut self) -> Result<Option<BlockExpr>, ParseError> {
        use crate::dsl::block_comptime::{
            ComptimePredicate, TargetBackend, parse_target_arch_name,
        };

        if self.at_ident("arch")
            && matches!(self.peek_at(1).kind, TokenKind::EqEq | TokenKind::BangEq)
        {
            self.bump();
            let is_ne = self.bump().kind == TokenKind::BangEq;
            let (arch_str, sspan) = self.expect_string("target architecture name")?;
            let arch = parse_target_arch_name(&arch_str).ok_or_else(|| {
                ParseError::new(
                    sspan,
                    format!(
                        "unknown target architecture `{arch_str}`; expected e.g. `cuda_sm120a`, `cuda_sm89`, `rocm_gfx1201`, `metal`, `metal_m5`, `vulkan`, `level_zero`, `webgpu`, `cpu_avx2`, or `cpu_neon`"
                    ),
                )
            })?;
            let mut expr = ComptimePredicate::Arch(arch).to_block_expr();
            if is_ne {
                expr = expr.unary(BlockUnaryOp::Not);
            }
            return Ok(Some(expr));
        }

        if self.at_ident("backend")
            && matches!(self.peek_at(1).kind, TokenKind::EqEq | TokenKind::BangEq)
        {
            self.bump();
            let is_ne = self.bump().kind == TokenKind::BangEq;
            let (backend_str, sspan) = self.expect_string("target backend name")?;
            let backend = TargetBackend::parse(&backend_str).ok_or_else(|| {
                ParseError::new(
                    sspan,
                    format!(
                        "unknown target backend `{backend_str}`; expected `cuda`, `rocm`, `metal`, `vulkan`, `level_zero`, `webgpu`, `webgl2`, or `cpu`"
                    ),
                )
            })?;
            let mut expr = ComptimePredicate::Backend(backend).to_block_expr();
            if is_ne {
                expr = expr.unary(BlockUnaryOp::Not);
            }
            return Ok(Some(expr));
        }

        // Allow substituted dtype comparisons like `comptime_if (bf16 == bf16)` or `comptime_if (f16 != f32)`.
        if let TokenKind::Ident(ref lhs_s) = self.peek().kind
            && let Some(lhs_ty) = parse_scalar_type_opt(lhs_s)
            && matches!(self.peek_at(1).kind, TokenKind::EqEq | TokenKind::BangEq)
            && let TokenKind::Ident(ref rhs_s) = self.peek_at(2).kind
            && let Some(rhs_ty) = parse_scalar_type_opt(rhs_s)
            && self.peek_at(3).kind != TokenKind::LParen
        {
            self.bump();
            let is_ne = self.bump().kind == TokenKind::BangEq;
            self.bump();
            let val = if is_ne {
                lhs_ty != rhs_ty
            } else {
                lhs_ty == rhs_ty
            };
            return Ok(Some(BlockExpr::BoolLit(val)));
        }

        Ok(None)
    }

    fn parse_bitor(&mut self) -> Result<BlockExpr, ParseError> {
        let mut lhs = self.parse_bitxor()?;
        while self.at(&TokenKind::Pipe) {
            self.bump();
            let rhs = self.parse_bitxor()?;
            lhs = lhs.bin(BlockBinaryOp::BitOr, rhs);
        }
        Ok(lhs)
    }

    fn parse_bitxor(&mut self) -> Result<BlockExpr, ParseError> {
        let mut lhs = self.parse_bitand()?;
        while self.at(&TokenKind::Caret) {
            self.bump();
            let rhs = self.parse_bitand()?;
            lhs = lhs.bin(BlockBinaryOp::BitXor, rhs);
        }
        Ok(lhs)
    }

    fn parse_bitand(&mut self) -> Result<BlockExpr, ParseError> {
        let mut lhs = self.parse_shift()?;
        while self.at(&TokenKind::Amp) {
            self.bump();
            let rhs = self.parse_shift()?;
            lhs = lhs.bin(BlockBinaryOp::BitAnd, rhs);
        }
        Ok(lhs)
    }

    fn parse_shift(&mut self) -> Result<BlockExpr, ParseError> {
        let mut lhs = self.parse_add()?;
        loop {
            let op = if self.at_adjacent_shift(&TokenKind::Lt) {
                self.bump();
                self.bump();
                BlockBinaryOp::Shl
            } else if self.at_adjacent_shift(&TokenKind::Gt) {
                self.bump();
                self.bump();
                BlockBinaryOp::Shr
            } else {
                break;
            };
            let rhs = self.parse_add()?;
            lhs = lhs.bin(op, rhs);
        }
        Ok(lhs)
    }

    fn parse_add(&mut self) -> Result<BlockExpr, ParseError> {
        let mut lhs = self.parse_mul()?;
        loop {
            let op = match self.peek().kind {
                TokenKind::Plus => BlockBinaryOp::Add,
                TokenKind::Minus => BlockBinaryOp::Sub,
                _ => break,
            };
            self.bump();
            let rhs = self.parse_mul()?;
            lhs = lhs.bin(op, rhs);
        }
        Ok(lhs)
    }

    fn parse_mul(&mut self) -> Result<BlockExpr, ParseError> {
        let mut lhs = self.parse_unary()?;
        loop {
            let op = match self.peek().kind {
                TokenKind::Star => BlockBinaryOp::Mul,
                TokenKind::Slash => BlockBinaryOp::Div,
                TokenKind::Percent => BlockBinaryOp::Rem,
                _ => break,
            };
            self.bump();
            let rhs = self.parse_unary()?;
            lhs = lhs.bin(op, rhs);
        }
        Ok(lhs)
    }

    fn parse_unary(&mut self) -> Result<BlockExpr, ParseError> {
        if self.at(&TokenKind::Minus) {
            self.bump();
            // Fold negative numeric literal cleanly: `-1i`, `-1.5`, `-1.5f64`.
            match self.peek().kind {
                TokenKind::Float(_) => {
                    let lit = self.parse_float_literal(true)?;
                    return self.parse_postfix(lit);
                }
                TokenKind::Int(_) => {
                    let lit = self.parse_int_literal(true)?;
                    return self.parse_postfix(lit);
                }
                _ => {}
            }
            let inner = self.parse_unary()?;
            return Ok(inner.unary(BlockUnaryOp::Neg));
        }
        if self.at(&TokenKind::Bang) {
            self.bump();
            let inner = self.parse_unary()?;
            return Ok(inner.unary(BlockUnaryOp::Not));
        }
        let primary = self.parse_primary()?;
        self.parse_postfix(primary)
    }

    fn parse_postfix(&mut self, mut expr: BlockExpr) -> Result<BlockExpr, ParseError> {
        loop {
            if self.at(&TokenKind::Dot) && !self.at_range_dots() {
                self.bump();
                let tok = self.bump();
                let lane = match tok.kind {
                    TokenKind::Int(n) if n < 8 => n as u8,
                    TokenKind::Ident(ref s) => match s.as_str() {
                        "x" => 0,
                        "y" => 1,
                        "z" => 2,
                        "w" => 3,
                        other => {
                            return Err(ParseError::new(
                                tok.span,
                                format!(
                                    "invalid vector lane `.{other}`; expected `.0`..`.7` or `.x`/`.y`/`.z`/`.w`"
                                ),
                            ));
                        }
                    },
                    other => {
                        return Err(ParseError::new(
                            tok.span,
                            format!(
                                "expected vector lane index after `.`, found {}",
                                other.describe()
                            ),
                        ));
                    }
                };
                let elem_ty = match self.infer_expr_type(&expr) {
                    BlockType::Vector { elem, .. }
                    | BlockType::Scalar(elem)
                    | BlockType::Array { elem, .. }
                    | BlockType::TileFragment { elem, .. } => elem,
                };
                expr = BlockExpr::VecExtract {
                    vec: Box::new(expr),
                    elem_ty,
                    lane,
                };
                continue;
            }
            if self.at_ident("as") {
                self.bump();
                let to = self.expect_scalar_type("cast target type")?;
                expr = expr.cast(to);
                continue;
            }
            break;
        }
        Ok(expr)
    }

    fn parse_primary(&mut self) -> Result<BlockExpr, ParseError> {
        let tok = self.peek().clone();
        match tok.kind {
            TokenKind::Float(_) => self.parse_float_literal(false),
            TokenKind::Int(_) => self.parse_int_literal(false),
            TokenKind::LParen => {
                self.bump();
                let inner = self.parse_expr()?;
                self.expect(&TokenKind::RParen)?;
                Ok(inner)
            }
            TokenKind::Ident(ref s) if s == "true" => {
                self.bump();
                Ok(BlockExpr::BoolLit(true))
            }
            TokenKind::Ident(ref s) if s == "false" => {
                self.bump();
                Ok(BlockExpr::BoolLit(false))
            }
            TokenKind::Ident(name) => {
                let next_kind = self.peek_at(1).kind.clone();
                if next_kind == TokenKind::Lt
                    && matches!(
                        name.as_str(),
                        "vec_load" | "vec_extract" | "quant_read" | "load"
                    )
                {
                    self.bump();
                    self.parse_generic_expr_call(&name, tok.span)
                } else if next_kind == TokenKind::LParen {
                    self.bump();
                    self.parse_call_expr(&name, tok.span)
                } else if next_kind == TokenKind::LBracket {
                    self.bump();
                    let binding = self.lookup_buffer(&name, tok.span)?;
                    self.expect(&TokenKind::LBracket)?;
                    let index = self.parse_expr()?;
                    self.expect(&TokenKind::RBracket)?;
                    let scope = infer_default_access_scope(
                        binding.space,
                        &index,
                        &self.tid_vars,
                        self.in_single_thread,
                    );
                    Ok(BlockExpr::Load {
                        space: binding.space,
                        buf: name,
                        elem_ty: binding.elem_ty,
                        index: Box::new(index),
                        scope,
                        align: AlignProof::Unaligned,
                    })
                } else {
                    self.bump();
                    Ok(BlockExpr::Var(name))
                }
            }
            other => Err(ParseError::new(
                tok.span,
                format!("expected BlockIr expression, found {}", other.describe()),
            )),
        }
    }

    fn parse_float_literal(&mut self, neg: bool) -> Result<BlockExpr, ParseError> {
        let tok = self.bump();
        let TokenKind::Float(v) = tok.kind else {
            return Err(ParseError::new(tok.span, "expected float literal"));
        };
        let signed = if neg { -v } else { v };
        let ty = if let TokenKind::Ident(ref suf) = self.peek().kind
            && self.peek().span.line == tok.span.line
        {
            match suf.as_str() {
                "f" | "f32" => {
                    self.bump();
                    ScalarType::F32
                }
                "f64" => {
                    self.bump();
                    ScalarType::F64
                }
                "f16" => {
                    self.bump();
                    ScalarType::F16
                }
                "bf16" => {
                    self.bump();
                    ScalarType::Bf16
                }
                _ => ScalarType::F32,
            }
        } else {
            ScalarType::F32
        };
        Ok(BlockExpr::FloatLit(signed, ty))
    }

    fn parse_int_literal(&mut self, neg: bool) -> Result<BlockExpr, ParseError> {
        let tok = self.bump();
        let TokenKind::Int(raw_val) = tok.kind else {
            return Err(ParseError::new(tok.span, "expected integer literal"));
        };

        // Support hex literals like `0x80000000u` or `0xFFu32` seamlessly with existing lexer.
        if raw_val == 0
            && let TokenKind::Ident(ref hex_ident) = self.peek().kind
            && self.peek().span.line == tok.span.line
            && self.peek().span.col == tok.span.col + 1
            && (hex_ident.starts_with('x') || hex_ident.starts_with('X'))
        {
            let hex_tok = self.bump();
            let TokenKind::Ident(hex_str) = hex_tok.kind else {
                unreachable!();
            };
            return parse_hex_literal(&hex_str[1..], neg, tok.span);
        }

        if let TokenKind::Ident(ref suf) = self.peek().kind
            && self.peek().span.line == tok.span.line
        {
            let parsed = match suf.as_str() {
                "u" | "u32" => Some((false, ScalarType::U32)),
                "u64" => Some((false, ScalarType::U64)),
                "u16" => Some((false, ScalarType::U16)),
                "u8" => Some((false, ScalarType::U8)),
                "i" | "i32" => Some((true, ScalarType::I32)),
                "i64" => Some((true, ScalarType::I64)),
                "i16" => Some((true, ScalarType::I16)),
                "i8" => Some((true, ScalarType::I8)),
                "f" | "f32" => {
                    self.bump();
                    let v = raw_val as f64;
                    return Ok(BlockExpr::FloatLit(
                        if neg { -v } else { v },
                        ScalarType::F32,
                    ));
                }
                "f64" => {
                    self.bump();
                    let v = raw_val as f64;
                    return Ok(BlockExpr::FloatLit(
                        if neg { -v } else { v },
                        ScalarType::F64,
                    ));
                }
                "f16" => {
                    self.bump();
                    let v = raw_val as f64;
                    return Ok(BlockExpr::FloatLit(
                        if neg { -v } else { v },
                        ScalarType::F16,
                    ));
                }
                "bf16" => {
                    self.bump();
                    let v = raw_val as f64;
                    return Ok(BlockExpr::FloatLit(
                        if neg { -v } else { v },
                        ScalarType::Bf16,
                    ));
                }
                _ => None,
            };
            if let Some((is_signed, ty)) = parsed {
                self.bump();
                return make_int_lit(raw_val, neg, is_signed, ty, tok.span);
            }
        }

        if neg {
            make_int_lit(raw_val, true, true, ScalarType::I32, tok.span)
        } else {
            Ok(BlockExpr::UIntLit(raw_val, ScalarType::U32))
        }
    }

    #[expect(
        clippy::too_many_lines,
        reason = "Parses generic BlockIr expression intrinsics: vec_load, vec_extract, load, and quant_read."
    )]
    fn parse_generic_expr_call(
        &mut self,
        fn_name: &str,
        span: Span,
    ) -> Result<BlockExpr, ParseError> {
        self.expect(&TokenKind::Lt)?;
        match fn_name {
            "vec_load" => {
                let (vty, vspan) = self.expect_ident("vector type (e.g. `u32x4`, `f32x4`)")?;
                let (elem_ty, lanes) = parse_vector_type_opt(&vty).ok_or_else(|| {
                    ParseError::new(vspan, format!("invalid vector type `{vty}`"))
                })?;
                self.expect(&TokenKind::Gt)?;
                self.expect(&TokenKind::LParen)?;
                let (buf, buf_span) = self.expect_ident("vec_load buffer")?;
                let binding = self.lookup_buffer(&buf, buf_span)?;
                self.expect(&TokenKind::Comma)?;
                let index = self.parse_expr()?;
                let default_align =
                    AlignProof::StaticMultiple(elem_ty.byte_size() * usize::from(lanes));
                let (align, label) =
                    self.parse_optional_vec_opts(default_align, format!("vec_load_{buf}"))?;
                self.expect(&TokenKind::RParen)?;
                Ok(BlockExpr::VecLoad(Box::new(VecLoadStore {
                    label,
                    space: binding.space,
                    buf,
                    elem_ty,
                    lanes,
                    index,
                    value: None,
                    align,
                })))
            }
            "vec_extract" => {
                let elem_ty = self.expect_scalar_type("vec_extract element type")?;
                self.expect(&TokenKind::Gt)?;
                self.expect(&TokenKind::LParen)?;
                let vec = self.parse_expr()?;
                self.expect(&TokenKind::Comma)?;
                let lane = u8::try_from(self.expect_u32("vec_extract lane")?)
                    .map_err(|_| ParseError::new(span, "vec_extract lane exceeds u8::MAX"))?;
                self.expect(&TokenKind::RParen)?;
                Ok(BlockExpr::VecExtract {
                    vec: Box::new(vec),
                    elem_ty,
                    lane,
                })
            }
            "load" => {
                let elem_ty = self.expect_scalar_type("load element type")?;
                self.expect(&TokenKind::Gt)?;
                self.expect(&TokenKind::LParen)?;
                let space = self.parse_mem_space()?;
                self.expect(&TokenKind::Comma)?;
                let (buf, _) = self.expect_ident("load buffer")?;
                self.expect(&TokenKind::Comma)?;
                let index = self.parse_expr()?;
                let mut scope = infer_default_access_scope(
                    space,
                    &index,
                    &self.tid_vars,
                    self.in_single_thread,
                );
                let mut align = AlignProof::Unaligned;
                while self.at(&TokenKind::Comma) {
                    self.bump();
                    if self.at(&TokenKind::RParen) {
                        break;
                    }
                    let (opt, ospan) = self.expect_ident("load option (`scope` or `align`)")?;
                    self.expect(&TokenKind::Eq)?;
                    match opt.as_str() {
                        "scope" => scope = self.parse_access_scope()?,
                        "align" => align = self.parse_align_proof()?,
                        other => {
                            return Err(ParseError::new(
                                ospan,
                                format!("unknown load option `{other}`"),
                            ));
                        }
                    }
                }
                self.expect(&TokenKind::RParen)?;
                Ok(BlockExpr::Load {
                    space,
                    buf,
                    elem_ty,
                    index: Box::new(index),
                    scope,
                    align,
                })
            }
            "quant_read" => {
                let format = self.expect_quant_encoding("quant_read format")?;
                self.expect(&TokenKind::Gt)?;
                self.expect(&TokenKind::LParen)?;
                let (data_buf, _) = self.expect_ident("quant_read data buffer")?;
                self.expect(&TokenKind::Comma)?;
                let (scale_buf, _) = self.expect_ident("quant_read scale buffer")?;
                self.expect(&TokenKind::Comma)?;
                let data_base = self.parse_expr()?;
                self.expect(&TokenKind::Comma)?;
                let scale_base = self.parse_expr()?;
                self.expect(&TokenKind::Comma)?;
                let block_index = self.parse_expr()?;
                self.expect(&TokenKind::Comma)?;
                let n_blocks = self.parse_expr()?;
                self.expect(&TokenKind::Comma)?;
                let elem_in_block = self.parse_expr()?;

                let mut outer_scale = None;
                let mut decode_mode = QuantDecodeMode::LutF32;
                let mut predicated = true;
                let mut label = format!("quant_read_{data_buf}");

                while self.at(&TokenKind::Comma) {
                    self.bump();
                    if self.at(&TokenKind::RParen) {
                        break;
                    }
                    let (opt, ospan) = self.expect_ident("quant_read option")?;
                    self.expect(&TokenKind::Eq)?;
                    match opt.as_str() {
                        "outer_scale" => outer_scale = Some(Box::new(self.parse_expr()?)),
                        "decode" => {
                            let (m, mspan) = self.expect_ident("quant decode mode")?;
                            decode_mode = match m.as_str() {
                                "bit_f16" | "bit_construct_f16" => QuantDecodeMode::BitConstructF16,
                                "lut_f32" => QuantDecodeMode::LutF32,
                                "hw_ptx" | "hardware_ptx_with_fallback" => {
                                    QuantDecodeMode::HardwarePtxWithFallback
                                }
                                other => {
                                    return Err(ParseError::new(
                                        mspan,
                                        format!("unknown decode mode `{other}`"),
                                    ));
                                }
                            };
                        }
                        "predicated" => predicated = self.expect_bool("predicated")?,
                        "label" => label = self.expect_string("quant_read label")?.0,
                        other => {
                            return Err(ParseError::new(
                                ospan,
                                format!("unknown quant_read option `{other}`"),
                            ));
                        }
                    }
                }
                self.expect(&TokenKind::RParen)?;
                Ok(BlockExpr::QuantRead(Box::new(BlockQuantAccess {
                    label,
                    format,
                    data_buf,
                    scale_buf,
                    outer_scale,
                    data_base: Box::new(data_base),
                    scale_base: Box::new(scale_base),
                    block_index: Box::new(block_index),
                    n_blocks: Box::new(n_blocks),
                    elem_in_block: Box::new(elem_in_block),
                    decode_mode,
                    predicated,
                })))
            }
            other => Err(ParseError::new(
                span,
                format!("unknown generic BlockIr intrinsic `{other}<...>`"),
            )),
        }
    }

    #[expect(
        clippy::too_many_lines,
        reason = "Dispatches all BlockIr builtins, codecs, math ops, warp collectives, casts, and dot4_i8."
    )]
    fn parse_call_expr(&mut self, fn_name: &str, span: Span) -> Result<BlockExpr, ParseError> {
        self.expect(&TokenKind::LParen)?;
        let mut args = Vec::new();
        if !self.at(&TokenKind::RParen) {
            loop {
                args.push(self.parse_expr()?);
                if self.at(&TokenKind::Comma) {
                    self.bump();
                    if self.at(&TokenKind::RParen) {
                        break;
                    }
                } else {
                    break;
                }
            }
        }
        self.expect(&TokenKind::RParen)?;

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

        // 0-arg hardware coordinate builtins
        let builtin = match fn_name {
            "tid_x" => Some(BlockBuiltin::ThreadIdxX),
            "tid_y" => Some(BlockBuiltin::ThreadIdxY),
            "tid_z" => Some(BlockBuiltin::ThreadIdxZ),
            "bid_x" => Some(BlockBuiltin::BlockIdxX),
            "bid_y" => Some(BlockBuiltin::BlockIdxY),
            "bid_z" => Some(BlockBuiltin::BlockIdxZ),
            "bdim_x" => Some(BlockBuiltin::BlockDimX),
            "gdim_x" => Some(BlockBuiltin::GridDimX),
            "gdim_y" => Some(BlockBuiltin::GridDimY),
            "lane_id" => Some(BlockBuiltin::LaneId),
            "warp_id" => Some(BlockBuiltin::WarpId),
            _ => None,
        };
        if let Some(b) = builtin {
            expect_arity(0)?;
            return Ok(BlockExpr::Builtin(b));
        }

        // 1-arg scalar casts: `f32(x)`, `u32(x)`, `i32(x)`, ...
        if let Some(to) = parse_scalar_type_opt(fn_name) {
            expect_arity(1)?;
            return Ok(args.remove(0).cast(to));
        }

        // 1-arg codecs & bitcasts
        let codec = match fn_name {
            "bf16_to_f32" => Some(CodecConvertOp::Bf16ToF32),
            "f32_to_bf16" => Some(CodecConvertOp::F32ToBf16),
            "f16_to_f32" => Some(CodecConvertOp::F16ToF32),
            "f32_to_f16" => Some(CodecConvertOp::F32ToF16),
            "e4m3_to_f32" => Some(CodecConvertOp::E4m3ToF32),
            "f32_to_e4m3" => Some(CodecConvertOp::F32ToE4m3),
            "e2m1_to_f32" => Some(CodecConvertOp::E2m1NibbleToF32),
            "f32_to_e2m1" => Some(CodecConvertOp::F32ToE2m1Nibble),
            "ue8m0_to_f32" => Some(CodecConvertOp::Ue8m0ToF32),
            "f32_bits_to_u32" => Some(CodecConvertOp::F32BitsToU32),
            "u32_bits_to_f32" => Some(CodecConvertOp::U32BitsToF32),
            "f32_to_ordered_u32" => Some(CodecConvertOp::F32ToOrderedU32),
            _ => None,
        };
        if let Some(op) = codec {
            expect_arity(1)?;
            return Ok(args.remove(0).codec(op));
        }

        // 1-arg math intrinsics
        let unary = match fn_name {
            "exp" => Some(BlockUnaryOp::Exp),
            "fast_exp2" => Some(BlockUnaryOp::FastExp2),
            "log" => Some(BlockUnaryOp::Log),
            "sqrt" => Some(BlockUnaryOp::Sqrt),
            "rsqrt" => Some(BlockUnaryOp::Rsqrt),
            "abs" => Some(BlockUnaryOp::Abs),
            "tanh" => Some(BlockUnaryOp::Tanh),
            "sigmoid" => Some(BlockUnaryOp::Sigmoid),
            "silu" => Some(BlockUnaryOp::Silu),
            "floor" => Some(BlockUnaryOp::Floor),
            "ceil" => Some(BlockUnaryOp::Ceil),
            "round_even" => Some(BlockUnaryOp::RoundEven),
            "sin" => Some(BlockUnaryOp::Sin),
            "cos" => Some(BlockUnaryOp::Cos),
            _ => None,
        };
        if let Some(op) = unary {
            expect_arity(1)?;
            return Ok(args.remove(0).unary(op));
        }

        match fn_name {
            "warp_reduce_sum" => {
                expect_arity(1)?;
                Ok(BlockExpr::WarpReduce {
                    op: BlockReduceOp::Sum,
                    value: Box::new(args.remove(0)),
                })
            }
            "warp_reduce_max" => {
                expect_arity(1)?;
                Ok(BlockExpr::WarpReduce {
                    op: BlockReduceOp::Max,
                    value: Box::new(args.remove(0)),
                })
            }
            "warp_reduce_min" => {
                expect_arity(1)?;
                Ok(BlockExpr::WarpReduce {
                    op: BlockReduceOp::Min,
                    value: Box::new(args.remove(0)),
                })
            }
            "warp_shuffle_xor" => {
                expect_arity(2)?;
                let mask = args.remove(1);
                let value = args.remove(0);
                Ok(BlockExpr::WarpShuffleXor {
                    value: Box::new(value),
                    mask: Box::new(mask),
                })
            }
            "min" => {
                expect_arity(2)?;
                let rhs = args.remove(1);
                let lhs = args.remove(0);
                Ok(lhs.bin(BlockBinaryOp::Min, rhs))
            }
            "max" => {
                expect_arity(2)?;
                let rhs = args.remove(1);
                let lhs = args.remove(0);
                Ok(lhs.bin(BlockBinaryOp::Max, rhs))
            }
            "pow" => {
                expect_arity(2)?;
                let rhs = args.remove(1);
                let lhs = args.remove(0);
                Ok(lhs.bin(BlockBinaryOp::Pow, rhs))
            }
            "fma" => {
                expect_arity(3)?;
                let c = args.remove(2);
                let b = args.remove(1);
                let a = args.remove(0);
                Ok(BlockExpr::fma(a, b, c))
            }
            "select" => {
                expect_arity(3)?;
                let else_val = args.remove(2);
                let then_val = args.remove(1);
                let cond = args.remove(0);
                Ok(BlockExpr::select(cond, then_val, else_val))
            }
            "dot4_i8" => {
                expect_arity(3)?;
                let acc = args.remove(2);
                let b = args.remove(1);
                let a = args.remove(0);
                Ok(BlockExpr::Dot4I8 {
                    a: Box::new(a),
                    b: Box::new(b),
                    acc: Box::new(acc),
                })
            }
            other => Err(ParseError::new(
                span,
                format!("unknown BlockIr intrinsic `{other}(...)`"),
            )),
        }
    }

    // ------------------------------------------------------------------------
    // Symbol Table & Type Inference Helpers
    // ------------------------------------------------------------------------

    fn lookup_buffer(&self, name: &str, span: Span) -> Result<BufferBinding, ParseError> {
        self.buffers.get(name).copied().ok_or_else(|| {
            ParseError::new(
                span,
                format!("undeclared buffer, shared allocation, or local array `{name}`"),
            )
        })
    }

    fn register_local_var(&mut self, name: &str, ty: BlockType, expr: &BlockExpr) {
        self.var_types.insert(name.to_owned(), ty);
        if expr_is_disjoint_tid_index(expr, &self.tid_vars) {
            self.tid_vars.insert(name.to_owned());
        } else {
            self.tid_vars.remove(name);
        }
    }

    fn update_tid_var_on_assign(&mut self, name: &str, expr: &BlockExpr) {
        if expr_is_disjoint_tid_index(expr, &self.tid_vars) {
            self.tid_vars.insert(name.to_owned());
        } else {
            self.tid_vars.remove(name);
        }
    }

    fn infer_expr_type(&self, expr: &BlockExpr) -> BlockType {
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

fn parse_arg_role(ident: &str, span: Span) -> Result<ArgRole, ParseError> {
    match ident {
        "weight" => Ok(ArgRole::ReadOnlyWeight),
        "act" => Ok(ArgRole::ActivationIn),
        "out" => Ok(ArgRole::Output),
        "scratch" => Ok(ArgRole::Scratch),
        "state" => Ok(ArgRole::State),
        "meta" => Ok(ArgRole::Metadata),
        other => Err(ParseError::new(
            span,
            format!(
                "unknown parameter role `{other}`; expected `weight`, `act`, `out`, `scratch`, `state`, `meta`, or `param`"
            ),
        )),
    }
}

fn parse_quant_encoding(ident: &str, span: Span) -> Result<QuantEncoding, ParseError> {
    match ident {
        "f64" => Ok(QuantEncoding::F64),
        "f32" => Ok(QuantEncoding::F32),
        "bf16" => Ok(QuantEncoding::Bf16),
        "f16" => Ok(QuantEncoding::F16),
        "fp8_e4m3" => Ok(QuantEncoding::Fp8E4m3),
        "int8" | "i8" => Ok(QuantEncoding::Int8),
        "mxfp8" => Ok(QuantEncoding::Mxfp8),
        "nvfp4" => Ok(QuantEncoding::Nvfp4),
        "int4_g32" => Ok(QuantEncoding::Int4G32),
        "int4_g64" => Ok(QuantEncoding::Int4G64),
        "u8" => Ok(QuantEncoding::U8),
        "u16" => Ok(QuantEncoding::U16),
        "i32" => Ok(QuantEncoding::I32),
        "u32" => Ok(QuantEncoding::U32),
        "i64" => Ok(QuantEncoding::I64),
        "u64" => Ok(QuantEncoding::U64),
        other => Err(ParseError::new(span, format!("unknown encoding `{other}`"))),
    }
}

fn make_int_lit(
    raw: u64,
    neg: bool,
    is_signed: bool,
    ty: ScalarType,
    span: Span,
) -> Result<BlockExpr, ParseError> {
    if is_signed {
        let val = if neg {
            if raw == i64::MIN.cast_unsigned() {
                i64::MIN
            } else {
                let pos = i64::try_from(raw).map_err(|_| {
                    ParseError::new(
                        span,
                        format!("signed integer literal `-{raw}` overflows i64"),
                    )
                })?;
                -pos
            }
        } else {
            i64::try_from(raw).map_err(|_| {
                ParseError::new(
                    span,
                    format!("signed integer literal `{raw}` overflows i64"),
                )
            })?
        };
        Ok(BlockExpr::IntLit(val, ty))
    } else if neg {
        Err(ParseError::new(
            span,
            format!("cannot negate unsigned integer literal `{raw}`"),
        ))
    } else {
        Ok(BlockExpr::UIntLit(raw, ty))
    }
}

fn parse_hex_literal(body: &str, neg: bool, span: Span) -> Result<BlockExpr, ParseError> {
    let (digits, is_signed, ty) = if let Some(d) = body.strip_suffix("u64") {
        (d, false, ScalarType::U64)
    } else if let Some(d) = body.strip_suffix("u32") {
        (d, false, ScalarType::U32)
    } else if let Some(d) = body.strip_suffix("u16") {
        (d, false, ScalarType::U16)
    } else if let Some(d) = body.strip_suffix("u8") {
        (d, false, ScalarType::U8)
    } else if let Some(d) = body.strip_suffix("i64") {
        (d, true, ScalarType::I64)
    } else if let Some(d) = body.strip_suffix("i32") {
        (d, true, ScalarType::I32)
    } else if let Some(d) = body.strip_suffix("i16") {
        (d, true, ScalarType::I16)
    } else if let Some(d) = body.strip_suffix("i8") {
        (d, true, ScalarType::I8)
    } else if let Some(d) = body.strip_suffix('u') {
        (d, false, ScalarType::U32)
    } else if let Some(d) = body.strip_suffix('i') {
        (d, true, ScalarType::I32)
    } else {
        (
            body,
            neg,
            if neg {
                ScalarType::I32
            } else {
                ScalarType::U32
            },
        )
    };
    let clean: String = digits.chars().filter(|&c| c != '_').collect();
    let val = u64::from_str_radix(&clean, 16)
        .map_err(|_| ParseError::new(span, format!("invalid hexadecimal literal `0x{body}`")))?;
    make_int_lit(val, neg, is_signed, ty, span)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        dsl::{
            block_passes::run_block_passes,
            eval_block_ir::{EvalPrecision, EvalScalar, eval_block_ir},
            scalar_codec::{bf16_to_f64, f64_to_bf16},
        },
        lang::block_printer::print_block_kernel_source,
    };

    fn check_all_backends_emit(kernel: &BlockKernel) {
        #[cfg(feature = "backend-cuda")]
        {
            let mut cuda = String::new();
            crate::dsl::emit_block_cuda::emit_block_kernel_cuda(
                &mut cuda,
                kernel,
                false,
                kernel.pdl.enabled,
            );
            assert!(
                cuda.contains(&kernel.name),
                "CUDA emit missing kernel name `{}`",
                kernel.name
            );
        }
        #[cfg(feature = "backend-rocm")]
        {
            let mut rocm = String::new();
            crate::dsl::emit_block_rocm::emit_block_kernel_rocm(&mut rocm, kernel);
            assert!(
                rocm.contains(&kernel.name),
                "ROCm emit missing kernel name `{}`",
                kernel.name
            );
        }
        #[cfg(feature = "backend-metal")]
        {
            let mut metal = String::new();
            crate::dsl::emit_block_metal::emit_block_kernel_metal(&mut metal, kernel);
            assert!(
                metal.contains(&kernel.name),
                "Metal emit missing kernel name `{}`",
                kernel.name
            );
        }
        #[cfg(feature = "backend-vulkan")]
        {
            let mut vk = String::new();
            crate::dsl::emit_block_vulkan::emit_block_kernel_vulkan(&mut vk, kernel);
            assert!(
                vk.contains("layout(local_size_x"),
                "Vulkan emit missing workgroup layout for `{}`",
                kernel.name
            );
        }
    }

    fn f32_to_ordered_u32_ref(v: f32) -> u32 {
        let u = v.to_bits();
        if (u & 0x8000_0000) != 0 {
            u ^ 0xFFFF_FFFF
        } else {
            u ^ 0x8000_0000
        }
    }

    #[test]
    fn histogram_atomic_ordered_u32_sync_block_reduce_end_to_end() {
        let src = r"
kernel lam_block_histogram_ordered(
    act x: bf16,
    out hist: u32,
    out sum_out: f32,
    param n: u32,
) {
    block {
        shared s_hist: [u32; 2048];
        shared s_red: [f32; 256];
        local tmp: [f32; 4];

        let tid: u32 = tid_x();
        let bid: u32 = bid_x();
        let lane: u32 = lane_id();
        let warp: u32 = warp_id();

        pdl_wait();
        if_uniform (bid >= 1u) { return; }

        for_uniform i in 0u..2048u step 256u {
            s_hist[i + tid] = 0u;
        }
        sync(cta, shared);

        let mut v: f32 = 0.0;
        let mut old: u32 = 0u;
        lane_if (tid < n) {
            v = bf16_to_f32(x[tid]);
            tmp[0u] = v + f32(lane) * 0.0 + f32(warp) * 0.0;
            let key: u32 = f32_to_ordered_u32(tmp[0u]);
            atomic_add(shared, s_hist[key >> 21u], 1u) -> old;
        }
        sync(cta, shared);

        for_uniform i in 0u..2048u step 256u {
            hist[i + tid] = s_hist[i + tid];
        }
        let bs: f32 = block_reduce_sum(v, s_red, 256);
        lane_if (tid == 0u) {
            sum_out[0u] = bs;
        }
        pdl_trigger();
    }
    schedule {
        threads: 256,
        min_blocks: 2,
        pdl: true,
    }
}
";

        let parsed = parse_block_kernel_source(src).expect("parse histogram kernel");
        // Lossless print -> re-parse round-trip before Pass 2 mutates synthesized barrier flags.
        let printed = print_block_kernel_source(&parsed);
        let reparsed = parse_block_kernel_source(&printed)
            .unwrap_or_else(|e| panic!("reparse failed: {e}\n{printed}"));
        assert_eq!(parsed, reparsed, "lossless print/parse round-trip mismatch");
        assert_eq!(print_block_kernel_source(&reparsed), printed);

        // Run all 4 BlockIr verification & barrier-synthesis passes.
        let mut verified = parsed.clone();
        let report = run_block_passes(&mut verified).expect("4-pass verification");
        assert_eq!(report.verified_backends.len(), 4);
        assert!(report.barriers_synthesized >= 2);

        // Execute numerically in FP64 via eval_block_ir and compare against reference oracle.
        let n = 137usize;
        let mut x_bf16 = Vec::with_capacity(n);
        let mut expected_hist = vec![0u32; 2048];
        let mut expected_sum = 0.0_f64;
        for i in 0..n {
            let raw = ((i as f64) - 64.0) * 0.375;
            let bits = f64_to_bf16(raw);
            let qval = bf16_to_f64(bits);
            x_bf16.push(bits);
            let bin = (f32_to_ordered_u32_ref(qval as f32) >> 21) as usize;
            expected_hist[bin] += 1;
            expected_sum += qval;
        }
        let mut x_bytes: Vec<u8> = x_bf16.iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut hist_bytes = vec![0u8; 2048 * 4];
        let mut sum_bytes = vec![0u8; 4];

        eval_block_ir(
            &verified,
            &mut [&mut x_bytes, &mut hist_bytes, &mut sum_bytes],
            &[EvalScalar::U32(n as u32)],
            [1, 1, 1],
            [256, 1, 1],
            EvalPrecision::F64,
        )
        .expect("eval_block_ir histogram FP64");

        let got_hist: Vec<u32> = hist_bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| u32::from_le_bytes(c))
            .collect();
        assert_eq!(got_hist, expected_hist, "histogram bin counts mismatch");
        let got_sum = f32::from_le_bytes(sum_bytes.try_into().unwrap());
        assert!(
            (f64::from(got_sum) - expected_sum).abs() < 1e-4,
            "block_reduce_sum mismatch: got={got_sum} expected={expected_sum}"
        );

        // Multi-backend emission check.
        check_all_backends_emit(&verified);
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "End-to-end parse, 4-pass verify, FP64 eval, multi-backend emit, and round-trip test for dot4_i8 GEMV."
    )]
    fn dot4_i8_warp_reduce_gemv_end_to_end() {
        let src = r"
kernel lam_block_dot4_i8_gemv(
    weight w_q: u32,
    act x_q: u32,
    weight w_scale: f32,
    act x_scale: f32,
    out y: f32,
    param rows: u32,
    param k_words: u32,
) {
    block {
        let row: u32 = bid_x();
        let lane: u32 = lane_id();

        if_uniform (row >= rows) { return; }

        let mut acc: i32 = 0i;
        lane_for k in lane..k_words step 32u {
            let a_u32: u32 = w_q[row * k_words + k];
            let b_u32: u32 = x_q[k];
            acc = dot4_i8(a_u32, b_u32, acc);
        }
        let ws: f32 = warp_reduce_sum(f32(acc));
        lane_if (lane == 0u) {
            y[row] = ws * w_scale[row] * x_scale[0u];
        }
    }
    schedule {
        threads: 32,
        min_blocks: 4,
    }
}
";

        let parsed = parse_block_kernel_source(src).expect("parse dot4_i8 GEMV");
        let printed = print_block_kernel_source(&parsed);
        let reparsed = parse_block_kernel_source(&printed)
            .unwrap_or_else(|e| panic!("reparse failed: {e}\n{printed}"));
        assert_eq!(parsed, reparsed, "dot4_i8 round-trip mismatch");

        let mut verified = parsed.clone();
        let report = run_block_passes(&mut verified).expect("4-pass dot4_i8 verification");
        assert_eq!(report.verified_backends.len(), 4);

        let rows = 6usize;
        let k_words = 40usize; // 160 int8 elements (> 32 lanes so each lane loops)
        let mut w_i8 = vec![0i8; rows * k_words * 4];
        let mut x_i8 = vec![0i8; k_words * 4];
        for (idx, v) in w_i8.iter_mut().enumerate() {
            *v = ((idx * 17 + 5) % 23) as i8 - 11;
        }
        for (idx, v) in x_i8.iter_mut().enumerate() {
            *v = ((idx * 13 + 3) % 19) as i8 - 9;
        }
        let w_scales: Vec<f32> = (0..rows).map(|r| 0.025 * (r as f32 + 1.0)).collect();
        let x_scale = 0.125_f32;

        let mut expected = vec![0.0_f64; rows];
        for r in 0..rows {
            let mut sum = 0i64;
            for j in 0..(k_words * 4) {
                sum += i64::from(w_i8[r * k_words * 4 + j]) * i64::from(x_i8[j]);
            }
            expected[r] = (sum as f64) * f64::from(w_scales[r]) * f64::from(x_scale);
        }

        let pack_u32_bytes = |vals: &[i8]| -> Vec<u8> {
            vals.as_chunks::<4>()
                .0
                .iter()
                .flat_map(|c| {
                    let word = u32::from_le_bytes([
                        c[0].cast_unsigned(),
                        c[1].cast_unsigned(),
                        c[2].cast_unsigned(),
                        c[3].cast_unsigned(),
                    ]);
                    word.to_le_bytes()
                })
                .collect()
        };

        let mut w_bytes = pack_u32_bytes(&w_i8);
        let mut x_bytes = pack_u32_bytes(&x_i8);
        let mut weight_scale_bytes: Vec<u8> =
            w_scales.iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut act_scale_bytes = x_scale.to_le_bytes().to_vec();
        let mut y_bytes = vec![0u8; rows * 4];

        eval_block_ir(
            &verified,
            &mut [
                &mut w_bytes,
                &mut x_bytes,
                &mut weight_scale_bytes,
                &mut act_scale_bytes,
                &mut y_bytes,
            ],
            &[
                EvalScalar::U32(rows as u32),
                EvalScalar::U32(k_words as u32),
            ],
            [rows as u32, 1, 1],
            [32, 1, 1],
            EvalPrecision::F64,
        )
        .expect("eval_block_ir dot4_i8 GEMV FP64");

        let got: Vec<f32> = y_bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect();
        for r in 0..rows {
            assert!(
                (f64::from(got[r]) - expected[r]).abs() < 1e-4,
                "row {r} mismatch: got={} expected={}",
                got[r],
                expected[r]
            );
        }

        check_all_backends_emit(&verified);
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "End-to-end parse, 4-pass verify, FP64 eval, multi-backend emit, and round-trip test for mma_tile GEMM."
    )]
    fn mma_tile_16x16x16_gemm_end_to_end() {
        let src = r"
kernel lam_block_mma_gemm_16x16x16(
    act a: f32,
    weight b: f32,
    out c: f32,
    param m: u32,
    param n: u32,
    param k_dim: u32,
) {
    block {
        shared s_a: [f32; 256];
        shared s_b: [f32; 256];
        shared s_c: [f32; 256];

        let tid: u32 = tid_x();
        let row_base: u32 = bid_y() * 16u;
        let col_base: u32 = bid_x() * 16u;
        let r: u32 = tid >> 4u;
        let col: u32 = tid & 15u;

        s_c[tid] = 0.0;
        sync(cta, shared);

        for_uniform k0 in 0u..k_dim step 16u {
            let mut av: f32 = 0.0;
            lane_if (row_base + r < m && k0 + col < k_dim) {
                av = a[(row_base + r) * k_dim + k0 + col];
            }
            let mut bv: f32 = 0.0;
            lane_if (k0 + r < k_dim && col_base + col < n) {
                bv = b[(k0 + r) * n + col_base + col];
            }
            s_a[tid] = av;
            s_b[tid] = bv;
            sync(cta, shared);
            mma_tile<16, 16, 16>(s_a, 0u, 16u, s_b, 0u, 16u, s_c, 16u, 16u, false, false);
            sync(cta, shared);
        }

        lane_if (row_base + r < m && col_base + col < n) {
            c[(row_base + r) * n + col_base + col] = s_c[tid];
        }
    }
    schedule {
        threads: 256,
        min_blocks: 2,
    }
}
";

        let parsed = parse_block_kernel_source(src).expect("parse mma_tile GEMM");
        let printed = print_block_kernel_source(&parsed);
        let reparsed = parse_block_kernel_source(&printed)
            .unwrap_or_else(|e| panic!("reparse failed: {e}\n{printed}"));
        assert_eq!(parsed, reparsed, "mma_tile round-trip mismatch");

        let mut verified = parsed.clone();
        let report = run_block_passes(&mut verified).expect("4-pass mma_tile verification");
        assert_eq!(report.verified_backends.len(), 4);
        assert_eq!(report.checked_mma_ops, 1);

        // Non-multiple-of-16 M and N with 2 K-tiles (K = 32) across 2x2 CTAs.
        let (m, n, k) = (20usize, 24usize, 32usize);
        let a_data: Vec<f32> = (0..m * k)
            .map(|i| (((i * 7 + 3) % 17) as f32 - 8.0) * 0.25)
            .collect();
        let b_data: Vec<f32> = (0..k * n)
            .map(|i| (((i * 11 + 1) % 13) as f32 - 6.0) * 0.25)
            .collect();
        let mut expected = vec![0.0_f64; m * n];
        for i in 0..m {
            for j in 0..n {
                let mut acc = 0.0_f64;
                for p in 0..k {
                    acc += f64::from(a_data[i * k + p]) * f64::from(b_data[p * n + j]);
                }
                expected[i * n + j] = acc;
            }
        }

        let mut a_bytes: Vec<u8> = a_data.iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut b_bytes: Vec<u8> = b_data.iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut c_bytes = vec![0u8; m * n * 4];

        eval_block_ir(
            &verified,
            &mut [&mut a_bytes, &mut b_bytes, &mut c_bytes],
            &[
                EvalScalar::U32(m as u32),
                EvalScalar::U32(n as u32),
                EvalScalar::U32(k as u32),
            ],
            [n.div_ceil(16) as u32, m.div_ceil(16) as u32, 1],
            [256, 1, 1],
            EvalPrecision::F64,
        )
        .expect("eval_block_ir mma_tile GEMM FP64");

        let got: Vec<f32> = c_bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect();
        for idx in 0..(m * n) {
            assert!(
                (f64::from(got[idx]) - expected[idx]).abs() < 1e-4,
                "C[{idx}] mismatch: got={} expected={}",
                got[idx],
                expected[idx]
            );
        }

        check_all_backends_emit(&verified);
    }

    #[test]
    fn rejects_divergent_cta_barrier_inside_lane_if() {
        let bad = r"
kernel bad_barrier(act x: f32, out y: f32, param n: u32) {
    block {
        let tid: u32 = tid_x();
        lane_if (tid < n) {
            sync(cta, shared);
            y[tid] = x[tid];
        }
    }
}
";
        let err = parse_block_kernel_source(bad).expect_err("must reject sync inside lane_if");
        assert!(
            err.to_string().contains("illegal inside a lane-divergent"),
            "unexpected error: {err}"
        );
    }
}
