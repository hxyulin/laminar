//! Statement selection for kernel bodies and expanded inline functions.

use crate::dsl::block_ir::{MemSpace, SyncKind, SyncOp, SyncScope, SynthesizedBarrier};

use super::{BlockParser, ParseError, Span, Token, TokenCursor, TokenKind as K};

/// Statement grammars differ between the outer block, nested uniform scopes
/// and divergent lane regions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BlockContext {
    /// Outermost kernel body. Only this scope permits shared allocations.
    Top,
    /// Uniform statement body or inlined uniform function.
    Block,
    /// Divergent body or inlined lane function.
    Lane,
}

/// A selected grammar, or a complete synchronization or comment statement.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BlockHead {
    /// Shared allocation.
    Shared,
    /// Compile-time tile view binding.
    TileView,
    /// Local variable definition.
    Let,
    /// Uniform conditional.
    UniformIf,
    /// Uniform loop.
    UniformFor,
    /// Divergent conditional.
    LaneIf,
    /// Divergent loop.
    LaneFor,
    /// Explicit execution or memory barrier.
    Sync(SyncOp),
    /// Wait for a programmatic dependency.
    PdlWait,
    /// Trigger a programmatic dependency.
    PdlTrigger,
    /// Start an asynchronous copy.
    AsyncCopy,
    /// Commit an asynchronous copy group.
    AsyncCommit,
    /// Wait for all but the specified number of groups.
    AsyncWait(u32),
    /// Matrix multiply and accumulate.
    MmaTile,
    /// Explicit tile copy.
    CopyTile,
    /// Tile copy using views.
    CopyTileSugar,
    /// Initialize a zero fragment.
    FragZero,
    /// Explicit fragment accumulation.
    MmaAccum,
    /// Fragment accumulation using views.
    MmaAccumSugar,
    /// Explicit fragment store.
    FragStore,
    /// Fragment store using views.
    FragStoreSugar,
    /// Thread-local array declaration.
    Local,
    /// Compile-time conditional.
    ComptimeIf,
    /// Compile-time loop.
    ComptimeFor,
    /// Atomic read-modify-write.
    AtomicAdd,
    /// Vector store.
    VecStore,
    /// Explicit store.
    Store,
    /// Text emitted as a comment.
    Comment(String),
    /// Assignment to a variable.
    Assign,
    /// Assignment through a buffer index.
    IndexedStore,
}

/// A single block parser reply.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BlockSyntax {
    /// Selected statement grammar or parsed leaf.
    pub head: BlockHead,
    /// Full width including the semicolon for parsed calls, zero for other heads.
    pub consumed: usize,
}

/// Select a statement at the start of the remaining token stream, including EOF.
pub type BlockParserFn<'a> = dyn Fn(&[Token], BlockContext) -> Result<BlockSyntax, ParseError> + 'a;

use BlockHead as H;

impl BlockSyntax {
    fn valid_extent(&self, tokens: &[Token]) -> bool {
        let keyword = match self.head {
            H::Sync(_) if matches!(self.consumed, 7..=9) => "sync",
            H::PdlWait if self.consumed == 4 => "pdl_wait",
            H::PdlTrigger if self.consumed == 4 => "pdl_trigger",
            H::AsyncCommit if self.consumed == 4 => "async_commit",
            H::AsyncWait(_) if self.consumed >= 5 => "async_wait",
            H::Comment(_) if self.consumed == 5 => "comment",
            H::Sync(_)
            | H::PdlWait
            | H::PdlTrigger
            | H::AsyncCommit
            | H::AsyncWait(_)
            | H::Comment(_) => return false,
            _ => return self.consumed == 0,
        };
        self.consumed < tokens.len()
            && matches!(&tokens[0].kind, K::Ident(name) if name == keyword)
            && tokens[1].kind == K::LParen
            && tokens[self.consumed - 2].kind == K::RParen
            && tokens[self.consumed - 1].kind == K::Semi
            && !tokens[2..self.consumed - 2]
                .iter()
                .any(|t| matches!(t.kind, K::Semi | K::LBrace | K::RBrace))
    }
}

impl BlockParser<'_> {
    pub(super) fn statement_head(
        &mut self,
        context: BlockContext,
    ) -> Result<BlockHead, ParseError> {
        let Some(parse) = self.v2_registry.blocks else {
            return self.reference_head(context);
        };
        let tokens = &self.cur.tokens[*self.cur.pos..];
        let reply = parse(tokens, context)?;
        if !reply.valid_extent(tokens) {
            return Err(ParseError::new(
                tokens[0].span,
                "invalid block statement extent",
            ));
        }
        *self.cur.pos += reply.consumed;
        Ok(reply.head)
    }

    fn empty_call(&mut self, head: H) -> Result<H, ParseError> {
        self.cur.bump();
        self.cur.expect(&K::LParen)?;
        self.cur.expect(&K::RParen)?;
        self.cur.expect(&K::Semi)?;
        Ok(head)
    }

    fn reference_head(&mut self, context: BlockContext) -> Result<BlockHead, ParseError> {
        let lane = context == BlockContext::Lane;
        let label = if lane {
            "lane statement"
        } else {
            "block statement"
        };
        let keyword = match &self.cur.peek().kind {
            K::Ident(name) => name.as_str(),
            other => {
                return Err(ParseError::new(
                    self.cur.peek().span,
                    format!("expected {label}, found {}", other.describe()),
                ));
            }
        };
        let call = self.cur.peek_next().kind == K::LParen;
        Ok(match keyword {
            "sync" | "pdl_wait" | "pdl_trigger" | "mma_tile" | "copy_tile" | "frag_zero"
            | "mma_accum" | "frag_store" | "async_copy" | "async_commit" | "async_wait"
            | "if_uniform" | "for_uniform" | "return" | "shared"
                if lane =>
            {
                return Err(ParseError::new(
                    self.cur.peek().span,
                    format!(
                        "CTA-collective statement `{keyword}` is illegal inside a lane-divergent (`lane_if` / `lane_for`) region"
                    ),
                ));
            }
            "shared" if context == BlockContext::Top => H::Shared,
            "let"
                if !lane
                    && matches!(self.cur.peek_at(1).kind, K::Ident(_))
                    && self.cur.peek_at(2).kind == K::Eq
                    && matches!(&self.cur.peek_at(3).kind, K::Ident(s) if s == "TileView") =>
            {
                H::TileView
            }
            "let" => H::Let,
            "if_uniform" => H::UniformIf,
            "for_uniform" => H::UniformFor,
            "lane_if" => H::LaneIf,
            "lane_for" => H::LaneFor,
            "if" if lane => H::LaneIf,
            "for" if lane => H::LaneFor,
            "sync" => H::Sync(self.parse_sync_stmt()?),
            "pdl_wait" => self.empty_call(H::PdlWait)?,
            "pdl_trigger" => self.empty_call(H::PdlTrigger)?,
            "async_commit" => self.empty_call(H::AsyncCommit)?,

            "async_wait" => {
                self.cur.bump();
                self.cur.expect(&K::LParen)?;
                let pending = self.cur.expect_const_u32("async_wait pending count")?;
                self.cur.expect(&K::RParen)?;
                self.cur.expect(&K::Semi)?;
                H::AsyncWait(pending)
            }
            "async_copy" => H::AsyncCopy,
            "mma_tile" => H::MmaTile,
            "copy_tile" if call => H::CopyTileSugar,
            "copy_tile" => H::CopyTile,
            "frag_zero" => H::FragZero,
            "mma_accum" if call => H::MmaAccumSugar,
            "mma_accum" => H::MmaAccum,
            "frag_store" if call => H::FragStoreSugar,
            "frag_store" => H::FragStore,
            "local" => H::Local,
            _ if self.cur.at_comptime_if() => H::ComptimeIf,
            _ if self.cur.at_comptime_for() => H::ComptimeFor,
            "atomic_add" => H::AtomicAdd,
            "vec_store" => H::VecStore,
            "store" if self.cur.peek_next().kind == K::Lt => H::Store,
            "comment" if call => {
                self.cur.bump();
                self.cur.expect(&K::LParen)?;
                let (text, _) = self.cur.expect_string("comment text")?;
                self.cur.expect(&K::RParen)?;
                self.cur.expect(&K::Semi)?;
                H::Comment(text)
            }
            _ if self.cur.peek_next().kind == K::Eq => H::Assign,
            _ if self.cur.peek_next().kind == K::LBracket => H::IndexedStore,
            _ => {
                return Err(ParseError::new(
                    self.cur.peek().span,
                    format!("unexpected {label} starting with `{keyword}`"),
                ));
            }
        })
    }
}

/// Evaluate the constant pending group count at the start of an EOF-terminated
/// token stream. The width excludes the closing parenthesis.
pub fn resolve_async_wait(tokens: &[Token]) -> Result<(u32, usize), ParseError> {
    if !matches!(tokens.last().map(|t| &t.kind), Some(K::Eof)) {
        return Err(ParseError::new(
            tokens.last().map_or(Span { line: 1, col: 1 }, |t| t.span),
            "expected EOF after async_wait token stream",
        ));
    }
    let mut pos = 0;
    let pending =
        TokenCursor::new(tokens, &mut pos).expect_const_u32("async_wait pending count")?;
    Ok((pending, pos))
}

fn argument<'a>(token: &'a Token, name: &str, choices: &str) -> Result<&'a str, ParseError> {
    match &token.kind {
        K::Ident(s) => Ok(s),
        other => Err(ParseError::new(
            token.span,
            format!(
                "expected sync {name} ({choices}), found {}",
                other.describe()
            ),
        )),
    }
}

/// Check the first argument even if the following comma is missing.
pub fn resolve_sync_scope(token: &Token) -> Result<SyncScope, ParseError> {
    let choices = "`cta`, `warp`, `cluster`, or `device`";
    match argument(token, "scope", choices)? {
        "cta" => Ok(SyncScope::Cta),
        "warp" => Ok(SyncScope::Warp),
        "cluster" => Ok(SyncScope::Cluster),
        "device" => Ok(SyncScope::Device),
        other => Err(ParseError::new(
            token.span,
            format!("unknown sync scope `{other}`; expected {choices}"),
        )),
    }
}

fn sync_space(token: &Token) -> Result<(MemSpace, SyncKind), ParseError> {
    let choices = "`shared`, `global`, or `none`";
    match argument(token, "memory space", choices)? {
        "shared" => Ok((MemSpace::Shared, SyncKind::ExecAndMem)),
        "global" => Ok((MemSpace::Global, SyncKind::ExecAndMem)),
        "none" => Ok((MemSpace::Shared, SyncKind::ExecOnly)),
        "register" => Ok((MemSpace::Register, SyncKind::ExecOnly)),
        "constant" => Ok((MemSpace::Constant, SyncKind::ExecOnly)),
        other => Err(ParseError::new(
            token.span,
            format!("unknown sync memory space `{other}`; expected {choices}"),
        )),
    }
}

fn sync_kind(token: &Token) -> Result<SyncKind, ParseError> {
    let choices = "`exec_only`, `mem_only`, or `exec_and_mem`";
    match argument(token, "kind", choices)? {
        "exec_only" => Ok(SyncKind::ExecOnly),
        "mem_only" => Ok(SyncKind::MemOnly),
        "exec_and_mem" => Ok(SyncKind::ExecAndMem),
        other => Err(ParseError::new(
            token.span,
            format!("unknown sync kind `{other}`; expected {choices}"),
        )),
    }
}

/// Validate synchronization arguments in source order and apply the default
/// barrier kind for the given memory space.
pub fn resolve_block_sync(
    scope: &Token,
    space: &Token,
    kind: Option<&Token>,
) -> Result<SyncOp, ParseError> {
    let scope = resolve_sync_scope(scope)?;
    let (mem_space, default) = sync_space(space)?;
    Ok(SyncOp {
        scope,
        mem_space,
        kind: kind.map_or(Ok(default), sync_kind)?,
        synthesized: SynthesizedBarrier::default(),
    })
}

impl BlockParser<'_> {
    fn parse_sync_stmt(&mut self) -> Result<SyncOp, ParseError> {
        self.cur.expect_keyword("sync")?;
        self.cur.expect(&K::LParen)?;
        let scope = resolve_sync_scope(&self.cur.bump())?;
        self.cur.expect(&K::Comma)?;
        let (mem_space, mut kind) = sync_space(&self.cur.bump())?;
        if self.cur.at(&K::Comma) {
            self.cur.bump();
            if !self.cur.at(&K::RParen) {
                kind = sync_kind(&self.cur.bump())?;
            }
        }
        self.cur.expect(&K::RParen)?;
        self.cur.expect(&K::Semi)?;
        Ok(SyncOp {
            scope,
            mem_space,
            kind,
            synthesized: SynthesizedBarrier::default(),
        })
    }
}
