//! Typed memory statements. The saved grammar supplies the operand trees
//! and named arguments. Resolution still uses the enclosing block's bindings,
//! thread indices, and single-thread scope.

use crate::dsl::block_ir::{AlignProof, AsyncCopyOp, AtomicOp, MemSpace, VecLoadStore};

use super::{
    BlockExprSyntax, BlockParser, ParseError, Span, Token, TokenKind as K,
    infer_default_access_scope, parse_vector_type_opt,
    statement_events::{Events, StatementEvent},
    stmts::StmtFactory,
};

/// Grammar selected at a block or lane statement head.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BlockMemoryRequest {
    /// Assign a local variable.
    Assign,
    /// Write an indexed buffer element.
    IndexedStore,
    /// Atomically add to a buffer and optionally bind the previous value.
    AtomicAdd,
    /// Store a scalar with an explicit memory space.
    Store,
    /// Store a vector.
    VecStore,
    /// Copy from global to shared memory.
    AsyncCopy,
}

/// Memory statement operations in source order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BlockMemoryEvent {
    /// Initial keyword or variable.
    Head,
    /// Scalar or vector type argument.
    Type,
    /// Explicit memory space.
    Space,
    /// Source or destination buffer name.
    Buffer,
    /// Index or value with positions relative to the first expression token.
    Expr(BlockExprSyntax),
    /// First token of an asynchronous copy's byte count.
    Bytes,
    /// Named argument key.
    Option,
    /// Atomic result name after the arrow.
    Dest,
    /// Final semicolon.
    Semi,
}

/// A complete statement or the valid prefix before a grammar error.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BlockMemorySyntax {
    /// Token count including the final semicolon on success.
    pub consumed: usize,
    /// Events paired with positions relative to the statement head.
    pub events: Vec<(BlockMemoryEvent, usize)>,
    /// Report after resolving earlier operands and options.
    pub error: Option<ParseError>,
}

/// Parse a memory statement starting at its head from tokens including EOF.
pub type BlockMemoryParser<'a> =
    dyn Fn(&[Token], BlockMemoryRequest) -> Result<BlockMemorySyntax, ParseError> + 'a;

use BlockMemoryEvent as E;
use BlockMemoryRequest as R;

impl StatementEvent for E {
    const NAME: &'static str = "memory";

    fn into_expr(self) -> Option<BlockExprSyntax> {
        match self {
            Self::Expr(expr) => Some(expr),
            _ => None,
        }
    }
}

type Memory = Events<E>;

impl Memory {
    fn begin(p: &BlockParser<'_>, request: R) -> Result<Self, ParseError> {
        let Some(parse) = p.v2_registry.block_memory else {
            return Ok(Self::Rust);
        };
        let reply = parse(&p.cur.tokens[*p.cur.pos..], request)?;
        let mut events = Self::saved(&p.cur, reply.consumed, reply.events, reply.error)?;
        events.take(&p.cur, E::Head)?;
        Ok(events)
    }

    fn options<'a>(
        &mut self,
        p: &mut BlockParser<'a>,
        what: &str,
        mut handle: impl FnMut(&mut BlockParser<'a>, &str, Span) -> Result<(), ParseError>,
    ) -> Result<(), ParseError> {
        while let Some((opt, ospan)) = self.next_option(p, E::Option, what)? {
            handle(p, &opt, ospan)?;
        }
        Ok(())
    }

    fn vector_options(
        &mut self,
        p: &mut BlockParser<'_>,
        mut align: AlignProof,
        mut label: String,
    ) -> Result<(AlignProof, String), ParseError> {
        self.options(p, "vector option (`align` or `label`)", |p, opt, ospan| {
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
}

impl BlockParser<'_> {
    pub(super) fn parse_optional_kv_args(
        &mut self,
        what: &str,
        handle: impl FnMut(&mut Self, &str, Span) -> Result<(), ParseError>,
    ) -> Result<(), ParseError> {
        Memory::Rust.options(self, what, handle)
    }

    pub(super) fn parse_optional_vec_opts(
        &mut self,
        default_align: AlignProof,
        default_label: String,
    ) -> Result<(AlignProof, String), ParseError> {
        Memory::Rust.vector_options(self, default_align, default_label)
    }

    pub(super) fn parse_assignment<S: StmtFactory>(&mut self) -> Result<S, ParseError> {
        let mut events = Memory::begin(self, R::Assign)?;
        let (ident, span) = self.cur.expect_ident(S::LABEL)?;
        self.check_declared(&ident, span)?;
        self.cur.expect(&K::Eq)?;
        let expr = events.expr(self)?;
        events.semi(self, E::Semi)?;
        self.update_tid_var_on_assign(&ident, &expr);
        Ok(S::assign(ident, expr))
    }

    pub(super) fn parse_indexed_store<S: StmtFactory>(&mut self) -> Result<S, ParseError> {
        let mut events = Memory::begin(self, R::IndexedStore)?;
        let (buf, span) = self.cur.expect_ident(S::LABEL)?;
        let binding = self.lookup_buffer(&buf, span)?;
        self.cur.expect(&K::LBracket)?;
        let index = events.expr(self)?;
        self.cur.expect(&K::RBracket)?;
        self.cur.expect(&K::Eq)?;
        let value = events.expr(self)?;
        events.semi(self, E::Semi)?;
        let scope = infer_default_access_scope(
            binding.space,
            &index,
            &self.tid_vars,
            self.in_single_thread,
        );
        Ok(S::store(
            binding.space,
            buf,
            binding.elem_ty,
            index,
            value,
            scope,
            AlignProof::Unaligned,
        ))
    }

    pub(super) fn parse_atomic_add<S: StmtFactory>(&mut self) -> Result<S, ParseError> {
        let mut events = Memory::begin(self, R::AtomicAdd)?;
        self.cur.expect_keyword("atomic_add")?;
        self.cur.expect(&K::LParen)?;
        events.take(&self.cur, E::Space)?;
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
        self.cur.expect(&K::Comma)?;
        events.take(&self.cur, E::Buffer)?;
        let (buf, buf_span) = self.cur.expect_ident("atomic target buffer")?;
        self.cur.expect(&K::LBracket)?;
        let index = events.expr(self)?;
        self.cur.expect(&K::RBracket)?;
        self.cur.expect(&K::Comma)?;
        let value = events.expr(self)?;
        if self.cur.at(&K::Comma) {
            self.cur.bump();
        }
        self.cur.expect(&K::RParen)?;
        let dst = if events.at(&self.cur, &E::Dest, || self.cur.at(&K::Arrow))? {
            self.cur.expect(&K::Arrow)?;
            events.take(&self.cur, E::Dest)?;
            let (name, span) = self.cur.expect_ident("atomic destination variable")?;
            self.check_declared(&name, span)?;
            Some(name)
        } else {
            None
        };
        events.semi(self, E::Semi)?;
        let binding = self.lookup_buffer(&buf, buf_span)?;
        Ok(S::atomic_rmw(
            dst,
            space,
            buf,
            binding.elem_ty,
            index,
            value,
            AtomicOp::Add,
        ))
    }

    pub(super) fn parse_vec_store_stmt(&mut self) -> Result<VecLoadStore, ParseError> {
        let mut events = Memory::begin(self, R::VecStore)?;
        self.cur.expect_keyword("vec_store")?;
        self.cur.expect(&K::Lt)?;
        events.take(&self.cur, E::Type)?;
        let (vty, vspan) = self
            .cur
            .expect_ident("vector type (e.g. `u32x4`, `f32x4`)")?;
        let (elem_ty, lanes) = parse_vector_type_opt(&vty).ok_or_else(|| {
            ParseError::new(
                vspan,
                format!("invalid vector type `{vty}`; expected `<scalar>x<2|4|8>`"),
            )
        })?;
        self.cur.expect(&K::Gt)?;
        self.cur.expect(&K::LParen)?;
        events.take(&self.cur, E::Buffer)?;
        let (buf, buf_span) = self.cur.expect_ident("vec_store target buffer")?;
        let binding = self.lookup_buffer(&buf, buf_span)?;
        self.cur.expect(&K::Comma)?;
        let index = events.expr(self)?;
        self.cur.expect(&K::Comma)?;
        let value = events.expr(self)?;
        let default_align = AlignProof::StaticMultiple(elem_ty.byte_size() * usize::from(lanes));
        let (align, label) =
            events.vector_options(self, default_align, format!("vec_store_{buf}"))?;
        self.cur.expect(&K::RParen)?;
        events.semi(self, E::Semi)?;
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

    pub(super) fn parse_explicit_store_stmt<S: StmtFactory>(&mut self) -> Result<S, ParseError> {
        let mut events = Memory::begin(self, R::Store)?;
        self.cur.expect_keyword("store")?;
        self.cur.expect(&K::Lt)?;
        events.take(&self.cur, E::Type)?;
        let elem_ty = self.expect_scalar_type("store element type")?;
        self.cur.expect(&K::Gt)?;
        self.cur.expect(&K::LParen)?;
        events.take(&self.cur, E::Space)?;
        let space = self.parse_mem_space()?;
        self.cur.expect(&K::Comma)?;
        events.take(&self.cur, E::Buffer)?;
        let (buf, _) = self.cur.expect_ident("store target buffer")?;
        self.cur.expect(&K::Comma)?;
        let index = events.expr(self)?;
        self.cur.expect(&K::Comma)?;
        let value = events.expr(self)?;
        let mut scope =
            infer_default_access_scope(space, &index, &self.tid_vars, self.in_single_thread);
        let mut align = AlignProof::Unaligned;
        events.options(
            self,
            "store option (`scope` or `align`)",
            |p, opt, ospan| {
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
            },
        )?;
        self.cur.expect(&K::RParen)?;
        events.semi(self, E::Semi)?;
        Ok(S::store(space, buf, elem_ty, index, value, scope, align))
    }

    pub(super) fn parse_async_copy_stmt(&mut self) -> Result<AsyncCopyOp, ParseError> {
        let mut events = Memory::begin(self, R::AsyncCopy)?;
        self.cur.expect_keyword("async_copy")?;
        self.cur.expect(&K::LParen)?;
        events.take(&self.cur, E::Buffer)?;
        let (dst_shared, _) = self
            .cur
            .expect_ident("async_copy destination shared buffer")?;
        self.cur.expect(&K::LBracket)?;
        let dst_index = events.expr(self)?;
        self.cur.expect(&K::RBracket)?;
        self.cur.expect(&K::Comma)?;
        events.take(&self.cur, E::Buffer)?;
        let (src_global, _) = self.cur.expect_ident("async_copy source global buffer")?;
        self.cur.expect(&K::LBracket)?;
        let src_index = events.expr(self)?;
        self.cur.expect(&K::RBracket)?;
        self.cur.expect(&K::Comma)?;
        events.take(&self.cur, E::Bytes)?;
        let bytes = self.cur.expect_const_usize("async_copy byte count")?;
        let (align, label) = events.vector_options(
            self,
            AlignProof::StaticMultiple(bytes),
            format!("async_copy_{dst_shared}_{src_global}"),
        )?;
        self.cur.expect(&K::RParen)?;
        events.semi(self, E::Semi)?;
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
}
