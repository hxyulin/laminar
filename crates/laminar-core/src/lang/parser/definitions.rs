//! Top-level functions and codecs share a source file and constant environment.

use super::{ExpansionRegistry, ParseError, Parser, Span, Token, TokenCursor, TokenKind, v2};
use crate::lang::{CodecDef, FnDef};

/// Complete declaration requested at the current cursor, including attributes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DefinitionRequest {
    /// An ordinary, uniform or compile-time function.
    Function,
    /// A codec, including its associated functions.
    Codec,
}

/// The parser must return the variant matching the request.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ParsedDefinition {
    /// One top-level function.
    Function(FnDef),
    /// One complete codec.
    Codec(CodecDef),
}

/// The type and evaluation rules of a constant within a declaration.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DefinitionConstant {
    /// The row count of a fragment parameter.
    Rows,
    /// The column count of a fragment parameter.
    Cols,
    /// A codec group size.
    GroupSize,
    /// The number of codec elements packed into a word.
    ElemsPerWord,
}

/// Input for one definition. Indices are relative to the first token of the
/// declaration, including its leading attributes.
#[derive(Clone, Copy)]
pub struct DefinitionInput<'a> {
    /// All remaining tokens, including the final EOF.
    pub tokens: &'a [Token],
    /// The full source file for a declaration, or empty during token expansion.
    pub source: &'a str,
    pub(super) registry: &'a ExpansionRegistry<'a>,
}

impl DefinitionInput<'_> {
    fn invalid(&self, message: &str) -> ParseError {
        ParseError::new(
            self.tokens
                .first()
                .map_or(Span { line: 1, col: 1 }, |t| t.span),
            message,
        )
    }

    /// Evaluate one constant and return its value and the first unconsumed index.
    /// Codec expressions see the functions already registered in this module.
    pub fn constant(
        &self,
        start: usize,
        kind: DefinitionConstant,
    ) -> Result<(u32, usize), ParseError> {
        if start >= self.tokens.len() {
            return Err(self.invalid("invalid definition constant index"));
        }
        let mut end = start;
        let mut cur = TokenCursor::new(self.tokens, &mut end);
        let value = match kind {
            DefinitionConstant::Rows => u32::from(cur.expect_const_u8("fragment rows")?),
            DefinitionConstant::Cols => u32::from(cur.expect_const_u8("fragment cols")?),
            DefinitionConstant::GroupSize => v2::eval_comptime::eval_const_u32_tokens(
                &mut cur,
                self.registry,
                "codec group_size",
            )?,
            DefinitionConstant::ElemsPerWord => v2::eval_comptime::eval_const_u32_tokens(
                &mut cur,
                self.registry,
                "codec elems_per_word",
            )?,
        };
        Ok((value, end))
    }

    /// Preserve the original source from a declaration or body through its closing brace.
    pub fn source_range(&self, start: usize, close: usize) -> Result<String, ParseError> {
        let invalid = || self.invalid("invalid definition source range");
        let first = self.tokens.get(start).ok_or_else(invalid)?;
        let last = self.tokens.get(close).ok_or_else(invalid)?;
        // The lexer validates ordered source spans and the closing brace character.
        if start >= close || last.kind != TokenKind::RBrace {
            return Err(invalid());
        }
        v2::slice_source_inclusive_brace(self.source, first.span, last.span)
    }
}

/// Parse one definition and return its consumed token count, excluding EOF.
pub type DefinitionParser<'a> = dyn Fn(DefinitionInput<'_>, DefinitionRequest) -> Result<(ParsedDefinition, usize), ParseError>
    + 'a;

impl Parser<'_> {
    pub(super) fn parse_function(&mut self, src: &str) -> Result<FnDef, ParseError> {
        let Some(parse) = self.v2_registry.definitions else {
            return v2::parse::parse_fn_def(&self.tokens, &mut self.pos, src);
        };
        self.parse_definition(
            src,
            parse,
            DefinitionRequest::Function,
            |parsed| match parsed {
                ParsedDefinition::Function(def) => Some(def),
                ParsedDefinition::Codec(_) => None,
            },
        )
    }

    pub(super) fn parse_codec(&mut self, src: &str) -> Result<CodecDef, ParseError> {
        let Some(parse) = self.v2_registry.definitions else {
            return v2::parse::parse_codec_def(&self.tokens, &mut self.pos, src, &self.v2_registry);
        };
        self.parse_definition(
            src,
            parse,
            DefinitionRequest::Codec,
            |parsed| match parsed {
                ParsedDefinition::Codec(def) => Some(def),
                ParsedDefinition::Function(_) => None,
            },
        )
    }

    fn parse_definition<T>(
        &mut self,
        source: &str,
        parse: &DefinitionParser<'_>,
        request: DefinitionRequest,
        extract: impl FnOnce(ParsedDefinition) -> Option<T>,
    ) -> Result<T, ParseError> {
        let start = self.pos;
        let result = TokenCursor::new(&self.tokens, &mut self.pos).parse_fragment(
            "definition",
            |tokens| {
                parse(
                    DefinitionInput {
                        tokens,
                        source,
                        registry: &self.v2_registry,
                    },
                    request,
                )
            },
            extract,
        )?;
        // The first balanced body must end exactly at the reported boundary.
        // Function and codec bodies may contain nested scopes.
        let mut depth = 0usize;
        for (i, token) in self.tokens[start..self.pos].iter().enumerate() {
            match token.kind {
                TokenKind::LBrace => depth += 1,
                TokenKind::RBrace if depth == 0 => break,
                TokenKind::RBrace => {
                    depth -= 1;
                    if depth == 0 {
                        if start + i + 1 == self.pos {
                            return Ok(result);
                        }
                        break;
                    }
                }
                _ => {}
            }
        }
        Err(ParseError::new(
            self.tokens[start].span,
            "invalid definition parser token count",
        ))
    }
}
