//! Resolve block declarations against the active scope. The selected grammar
//! chooses type shapes, expression boundaries, shared options and initializers.
//! Resolve the event prefix before surfacing a later syntax error.

use super::{
    BlockParser, BlockType, BufferBinding, MemSpace, ParseError, ScalarType, SharedAlloc, Token,
    TokenCursor, TokenKind as K, parse_scalar_type_opt, parse_vector_type_opt,
};
use crate::lang::v2::eval_comptime::{eval_const_u32_tokens, eval_const_usize_tokens};

/// The statement whose binding starts at the first token.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BlockBindingRequest {
    /// A local variable header through the equals sign.
    Let,
    /// A register array declaration through the semicolon.
    Local,
    /// A shared array declaration or the prefix through `SharedTile`.
    Shared,
}

/// Source positions in a block declaration. Expressions refer to their first
/// token. The next event or delimiter determines the end of the expression.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BlockBindingEvent {
    /// Variable keyword.
    Let = 1,
    /// Register array keyword.
    Local,
    /// Shared memory keyword.
    Shared,
    /// Optional mutability qualifier.
    Mut,
    /// Declared identifier.
    Name,
    /// Scalar or vector type name.
    Type,
    /// Array type opening bracket.
    Array,
    /// Fragment type name.
    Frag,
    /// Scalar component type.
    Element,
    /// Array element count.
    Length,
    /// Fragment row count.
    Rows,
    /// Fragment column count.
    Cols,
    /// Array type closing bracket.
    EndArray,
    /// Fragment closing angle.
    EndFrag,
    /// Shared alignment keyword.
    Align,
    /// Explicit byte offset keyword.
    Offset,
    /// Unsigned argument to an alignment or offset.
    Integer,
    /// Equals sign before an initializer list.
    Init,
    /// A signed initializer literal.
    Value,
    /// Closing bracket of a shared initializer.
    EndInit,
    /// End of a variable header.
    Eq,
    /// End of an array declaration.
    Semi,
    /// Start of a tile type, whose arguments use the tile grammar.
    SharedTile,
}

/// Declaration events and a deferred syntax error, if any.
#[derive(Debug, Clone, PartialEq)]
pub struct BlockBindingSyntax {
    /// Token count through the end of the declaration or the valid prefix.
    pub consumed: usize,
    /// Events with indices relative to the declaration keyword.
    pub events: Vec<(BlockBindingEvent, usize)>,
    /// The first syntax error, reported after earlier typed values.
    pub error: Option<ParseError>,
}

/// Parse a declaration starting at the keyword, with following statements and EOF.
pub type BlockBindingParser<'a> =
    dyn Fn(&[Token], BlockBindingRequest) -> Result<BlockBindingSyntax, ParseError> + 'a;

use BlockBindingEvent as E;
use BlockBindingRequest as R;

struct Binding {
    start: usize,
    syntax: Option<BlockBindingSyntax>,
    next: usize,
}

impl Binding {
    fn new(p: &BlockParser<'_>, request: R) -> Result<Self, ParseError> {
        let start = *p.cur.pos;
        let tokens = &p.cur.tokens[start..];
        let syntax = p
            .v2_registry
            .block_bindings
            .map(|parse| parse(tokens, request))
            .transpose()?;
        if let Some(reply) = &syntax
            && reply.consumed >= tokens.len()
        {
            return Err(ParseError::new(
                p.cur.peek().span,
                "invalid block binding token count",
            ));
        }
        Ok(Self {
            start,
            syntax,
            next: 0,
        })
    }

    fn invalid(&self, cur: &TokenCursor<'_>) -> ParseError {
        if let Some(reply) = &self.syntax
            && self.next == reply.events.len()
            && let Some(error) = &reply.error
        {
            return error.clone();
        }
        ParseError::new(cur.peek().span, "invalid block binding parser events")
    }

    fn select(
        &self,
        cur: &TokenCursor<'_>,
        reference: impl FnOnce() -> E,
    ) -> Result<E, ParseError> {
        match &self.syntax {
            None => Ok(reference()),
            Some(reply) => reply
                .events
                .get(self.next)
                .map(|&(event, _)| event)
                .ok_or_else(|| self.invalid(cur)),
        }
    }

    fn take(&mut self, cur: &TokenCursor<'_>, event: E) -> Result<(), ParseError> {
        if let Some(reply) = &self.syntax {
            if reply.events.get(self.next) != Some(&(event, *cur.pos - self.start)) {
                return Err(self.invalid(cur));
            }
            self.next += 1;
        }
        Ok(())
    }

    fn finish(&self, cur: &TokenCursor<'_>, end: usize) -> Result<(), ParseError> {
        if let Some(reply) = &self.syntax
            && (self.next != reply.events.len()
                || reply.error.is_some()
                || end - self.start != reply.consumed)
        {
            return Err(self.invalid(cur));
        }
        Ok(())
    }

    // A malformed expression may have ended before the grammar's delimiter.
    // Diagnose the first unexpected token at the evaluator's cursor.
    fn delimiter(
        &mut self,
        cur: &mut TokenCursor<'_>,
        event: E,
        token: &K,
    ) -> Result<(), ParseError> {
        let check = self.take(cur, event);
        cur.expect(token)?;
        check
    }
}

impl BlockParser<'_> {
    pub(super) fn parse_let_header(&mut self) -> Result<(String, Option<BlockType>), ParseError> {
        let mut b = Binding::new(self, R::Let)?;
        b.take(&self.cur, E::Let)?;
        self.cur.expect_keyword("let")?;
        if b.select(&self.cur, || {
            if self.cur.at_ident("mut") {
                E::Mut
            } else {
                E::Name
            }
        })? == E::Mut
        {
            b.take(&self.cur, E::Mut)?;
            self.cur.expect_keyword("mut")?;
        }
        b.take(&self.cur, E::Name)?;
        let (name, _) = self.cur.expect_ident("variable name")?;
        let shape = b.select(&self.cur, || {
            if !self.cur.at(&K::Colon) {
                return E::Eq;
            }
            match &self.cur.peek_at(1).kind {
                K::LBracket => E::Array,
                K::Ident(s)
                    if (s == "frag" || s == "Frag") && self.cur.peek_at(2).kind == K::Lt =>
                {
                    E::Frag
                }
                _ => E::Type,
            }
        })?;
        let explicit_ty = if shape == E::Eq {
            None
        } else {
            self.cur.expect(&K::Colon)?;
            Some(self.binding_type(&mut b, shape)?)
        };
        b.delimiter(&mut self.cur, E::Eq, &K::Eq)?;
        b.finish(&self.cur, *self.cur.pos)?;
        Ok((name, explicit_ty))
    }

    fn binding_type(&mut self, b: &mut Binding, shape: E) -> Result<BlockType, ParseError> {
        match shape {
            E::Array => {
                let (elem, len) = self.array_type(b, R::Let)?;
                Ok(BlockType::Array { elem, len })
            }
            E::Frag => {
                b.take(&self.cur, E::Frag)?;
                if !self.cur.at_ident("frag") && !self.cur.at_ident("Frag") {
                    return Err(b.invalid(&self.cur));
                }
                self.cur.bump();
                self.cur.expect(&K::Lt)?;
                b.take(&self.cur, E::Element)?;
                let elem = self.expect_scalar_type("fragment element type")?;
                let rows = self.fragment_size(b, E::Rows, "fragment rows")?;
                let cols = self.fragment_size(b, E::Cols, "fragment cols")?;
                b.delimiter(&mut self.cur, E::EndFrag, &K::Gt)?;
                Ok(BlockType::TileFragment { elem, rows, cols })
            }
            E::Type => {
                b.take(&self.cur, E::Type)?;
                let (ident, span) = self.cur.expect_ident("variable type")?;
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
            _ => Err(b.invalid(&self.cur)),
        }
    }

    fn fragment_size(&mut self, b: &mut Binding, event: E, what: &str) -> Result<u8, ParseError> {
        self.cur.expect(&K::Comma)?;
        b.take(&self.cur, event)?;
        u8::try_from(eval_const_u32_tokens(
            &mut self.cur,
            self.v2_registry,
            what,
        )?)
        .map_err(|_| ParseError::new(self.cur.peek().span, format!("{what} overflows u8")))
    }

    fn array_type(
        &mut self,
        b: &mut Binding,
        request: R,
    ) -> Result<(ScalarType, usize), ParseError> {
        b.take(&self.cur, E::Array)?;
        self.cur.expect(&K::LBracket)?;
        b.take(&self.cur, E::Element)?;
        let (elem_name, len_name) = match request {
            R::Let => ("array element type", "array length"),
            R::Local => ("local array element type", "local array length"),
            R::Shared => ("shared element type", "shared element count"),
        };
        let elem = self.expect_scalar_type(elem_name)?;
        self.cur.expect(&K::Semi)?;
        b.take(&self.cur, E::Length)?;
        let len = if request == R::Let {
            self.cur.expect_const_usize(len_name)?
        } else {
            eval_const_usize_tokens(&mut self.cur, self.v2_registry, len_name)?
        };
        b.delimiter(&mut self.cur, E::EndArray, &K::RBracket)?;
        Ok((elem, len))
    }

    pub(super) fn parse_local_decl(&mut self) -> Result<(String, ScalarType, usize), ParseError> {
        let mut b = Binding::new(self, R::Local)?;
        b.take(&self.cur, E::Local)?;
        self.cur.expect_keyword("local")?;
        b.take(&self.cur, E::Name)?;
        let (name, _) = self.cur.expect_ident("local array name")?;
        self.cur.expect(&K::Colon)?;
        let (elem_ty, len) = self.array_type(&mut b, R::Local)?;
        b.delimiter(&mut self.cur, E::Semi, &K::Semi)?;
        b.finish(&self.cur, *self.cur.pos)?;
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

    pub(super) fn parse_shared_decl(&mut self) -> Result<(), ParseError> {
        let mut b = Binding::new(self, R::Shared)?;
        b.take(&self.cur, E::Shared)?;
        self.cur.expect_keyword("shared")?;
        b.take(&self.cur, E::Name)?;
        let (name, span) = self.cur.expect_ident("shared allocation name")?;
        if self.shared_names.contains(&name) {
            return Err(ParseError::new(
                span,
                format!("duplicate shared allocation `{name}`"),
            ));
        }
        self.cur.expect(&K::Colon)?;
        if b.select(&self.cur, || {
            if self.cur.at_ident("SharedTile") {
                E::SharedTile
            } else {
                E::Array
            }
        })? == E::SharedTile
        {
            b.take(&self.cur, E::SharedTile)?;
            // The tile reader consumes its own type keyword.
            b.finish(&self.cur, *self.cur.pos + 1)?;
            return self.parse_shared_tile_after_colon(name);
        }
        let (elem_ty, count) = self.array_type(&mut b, R::Shared)?;
        let mut align_bytes = elem_ty.byte_size().max(4);
        let mut explicit_offset = None;
        let mut init_values = None;
        loop {
            let option = b.select(&self.cur, || {
                if self.cur.at_ident("align") {
                    E::Align
                } else if self.cur.at_ident("offset") {
                    E::Offset
                } else if self.cur.at(&K::Eq) {
                    E::Init
                } else {
                    E::Semi
                }
            })?;
            match option {
                E::Align | E::Offset => {
                    b.take(&self.cur, option)?;
                    let (key, what) = if option == E::Align {
                        ("align", "shared alignment")
                    } else {
                        ("offset", "shared byte offset")
                    };
                    self.cur.expect_keyword(key)?;
                    b.take(&self.cur, E::Integer)?;
                    let value = self.cur.expect_const_usize(what)?;
                    if option == E::Align {
                        align_bytes = value;
                    } else {
                        explicit_offset = Some(value);
                    }
                    if !self.cur.at_ident("align")
                        && !self.cur.at_ident("offset")
                        && !self.cur.at(&K::Eq)
                        && !self.cur.at(&K::Semi)
                    {
                        self.cur.expect(&K::Semi)?;
                    }
                }
                E::Init => init_values = Some(self.initializer(&mut b)?),
                E::Semi => break,
                _ => return Err(b.invalid(&self.cur)),
            }
        }
        b.delimiter(&mut self.cur, E::Semi, &K::Semi)?;
        b.finish(&self.cur, *self.cur.pos)?;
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

    fn initializer(&mut self, b: &mut Binding) -> Result<Vec<f64>, ParseError> {
        b.take(&self.cur, E::Init)?;
        self.cur.expect(&K::Eq)?;
        self.cur.expect(&K::LBracket)?;
        let mut vals = Vec::new();
        while b.select(&self.cur, || {
            if self.cur.at(&K::RBracket) {
                E::EndInit
            } else {
                E::Value
            }
        })? == E::Value
        {
            b.take(&self.cur, E::Value)?;
            vals.push(self.cur.expect_f64_lit("shared initializer element")?);
            if !self.cur.at(&K::Comma) {
                break;
            }
            self.cur.bump();
        }
        b.delimiter(&mut self.cur, E::EndInit, &K::RBracket)?;
        Ok(vals)
    }
}
