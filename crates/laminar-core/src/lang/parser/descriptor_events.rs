//! Resolve descriptor arguments at the original token positions. An invalid
//! value can precede the first syntax error, so consume the prefix in order.

use super::{ParseError, Parser, QuantEncoding, Span, Token, TokenCursor, TokenKind as K};
use crate::dsl::TiledGemmSwizzle;

/// Grammar selected by the kernel member keyword.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DescriptorRequest {
    /// Geometry name and contract parameters.
    Contract,
    /// Tiled matrix multiplication parameters.
    TiledGemm,
    /// Scan kind and parameters.
    Scan,
    /// Attention operation and parameters.
    Attention,
    /// Utility operation and parameters.
    Utility,
    /// Mixture of experts operation and parameters.
    Moe,
}

/// Syntax events paired with token offsets relative to the first token after
/// the kernel member keyword.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DescriptorEvent {
    /// Geometry name or scan kind.
    Kind = 1,
    /// Opening parenthesis of the parameter list.
    Open,
    /// Parameter name before an equals sign.
    Key,
    /// Start of a typed value, including a component of a compound value.
    Value,
    /// Opening parenthesis of the tile dimensions.
    Triple,
    /// Opening parenthesis of a scan mode argument.
    Argument,
    /// Closing delimiter of a triple, mode argument or block quantization type.
    EndValue,
    /// Closing parenthesis of the parameter list.
    Close,
    /// Required terminator for attention, utility and mixture of experts.
    Semi,
}

/// A descriptor parameter list or the prefix preceding a syntax error.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DescriptorSyntax {
    /// Number of consumed tokens, excluding EOF and any optional epilogue.
    pub consumed: usize,
    /// Events in source order.
    pub events: Vec<(DescriptorEvent, usize)>,
    /// The first syntax error, reported after checking earlier values.
    pub error: Option<ParseError>,
}

/// Parse a descriptor after its keyword. The input includes any following
/// members and the final EOF. For descriptors with optional tile epilogues,
/// stop at the closing parenthesis, leaving the semicolon or body to the caller.
pub type DescriptorParser<'a> =
    dyn Fn(&[Token], DescriptorRequest) -> Result<DescriptorSyntax, ParseError> + 'a;

use DescriptorEvent as E;

/// Both grammars use the same typed readers and descriptor constructors.
/// Only the reference grammar selects the next field or argument by lookahead.
pub(super) struct DescriptorReader<'p, 'a> {
    parser: &'p mut Parser<'a>,
    request: DescriptorRequest,
    start: usize,
    syntax: Option<DescriptorSyntax>,
    next: usize,
}

impl<'p, 'a> DescriptorReader<'p, 'a> {
    pub(super) fn new(
        parser: &'p mut Parser<'a>,
        request: DescriptorRequest,
    ) -> Result<Self, ParseError> {
        let start = parser.pos;
        let tokens = &parser.tokens[start..];
        let syntax = parser
            .v2_registry
            .descriptors
            .map(|parse| parse(tokens, request))
            .transpose()?;
        if let Some(reply) = &syntax
            && reply.consumed >= tokens.len()
        {
            return Err(ParseError::new(
                tokens[0].span,
                "invalid descriptor parser token count",
            ));
        }
        Ok(Self {
            parser,
            request,
            start,
            syntax,
            next: 0,
        })
    }

    fn invalid(&self) -> ParseError {
        if let Some(syntax) = &self.syntax
            && self.next == syntax.events.len()
            && let Some(error) = &syntax.error
        {
            return error.clone();
        }
        ParseError::new(
            self.parser.tokens[self.start].span,
            "invalid descriptor parser events",
        )
    }

    fn take(&mut self, expected: E, pos: usize) -> Result<(), ParseError> {
        if let Some(syntax) = &self.syntax {
            let offset = pos - self.start;
            if offset > syntax.consumed || syntax.events.get(self.next) != Some(&(expected, offset))
            {
                return Err(self.invalid());
            }
            self.next += 1;
        }
        Ok(())
    }

    fn delimiter(&mut self, event: E, kind: &K) -> Result<(), ParseError> {
        self.take(event, self.parser.pos)?;
        self.parser.cur().expect(kind)?;
        Ok(())
    }

    pub(super) fn kind(&mut self, what: &str) -> Result<(String, Span), ParseError> {
        self.take(E::Kind, self.parser.pos)?;
        self.parser.cur().expect_ident(what)
    }

    pub(super) fn arguments(
        mut self,
        what: &str,
        mut resolve: impl FnMut(&mut Self, &str, Span) -> Result<(), ParseError>,
    ) -> Result<(), ParseError> {
        self.delimiter(E::Open, &K::LParen)?;
        while match &self.syntax {
            Some(syntax) => matches!(syntax.events.get(self.next), Some((E::Key, _))),
            None => !self.parser.at(&K::RParen),
        } {
            self.take(E::Key, self.parser.pos)?;
            let (key, span) = self.parser.cur().expect_ident(what)?;
            self.parser.cur().expect(&K::Eq)?;
            resolve(&mut self, &key, span)?;
            if !self.parser.at(&K::Comma) {
                break;
            }
            self.parser.cur().bump();
        }
        self.delimiter(E::Close, &K::RParen)?;
        if matches!(
            self.request,
            DescriptorRequest::Attention | DescriptorRequest::Utility | DescriptorRequest::Moe
        ) {
            self.delimiter(E::Semi, &K::Semi)?;
        }
        if let Some(syntax) = &self.syntax
            && (syntax.error.is_some()
                || syntax.events.len() != self.next
                || syntax.consumed != self.parser.pos - self.start)
        {
            return Err(self.invalid());
        }
        Ok(())
    }

    pub(super) fn value(&mut self) -> Result<TokenCursor<'_>, ParseError> {
        self.take(E::Value, self.parser.pos)?;
        Ok(self.parser.cur())
    }

    pub(super) fn swizzle(&mut self) -> Result<TiledGemmSwizzle, ParseError> {
        self.take(E::Value, self.parser.pos)?;
        self.parser.parse_tiled_gemm_swizzle()
    }

    pub(super) fn expect_encoding(&mut self) -> Result<QuantEncoding, ParseError> {
        let start = self.parser.pos;
        self.take(E::Value, start)?;
        let enc = self.parser.expect_encoding()?;
        if self.parser.pos > start + 1 {
            self.take(E::EndValue, self.parser.pos - 1)?;
        }
        Ok(enc)
    }

    pub(super) fn triple(&mut self) -> Result<[u32; 3], ParseError> {
        self.delimiter(E::Triple, &K::LParen)?;
        let m = self.value()?.expect_u32("tile.bm")?;
        self.parser.cur().expect(&K::Comma)?;
        let n = self.value()?.expect_u32("tile.bn")?;
        self.parser.cur().expect(&K::Comma)?;
        let k = self.value()?.expect_u32("tile.bk")?;
        if self.parser.at(&K::Comma) {
            self.parser.cur().bump();
        }
        self.delimiter(E::EndValue, &K::RParen)?;
        Ok([m, n, k])
    }

    pub(super) fn argument<T>(
        &mut self,
        resolve: impl FnOnce(&mut TokenCursor<'_>) -> Result<T, ParseError>,
    ) -> Result<Option<T>, ParseError> {
        let present = match &self.syntax {
            Some(syntax) => matches!(syntax.events.get(self.next), Some((E::Argument, _))),
            None => self.parser.at(&K::LParen),
        };
        if !present {
            return Ok(None);
        }
        self.delimiter(E::Argument, &K::LParen)?;
        let arg = resolve(&mut self.value()?)?;
        self.delimiter(E::EndValue, &K::RParen)?;
        Ok(Some(arg))
    }

    pub(super) fn batch_axis(&mut self) -> Result<bool, ParseError> {
        let Some((axis, span)) =
            self.argument(|cur| cur.expect_ident("batch axis (`y` or `x`)"))?
        else {
            return Ok(true);
        };
        match axis.as_str() {
            "y" => Ok(true),
            "x" => Ok(false),
            other => Err(ParseError::new(
                span,
                format!("expected `x` or `y`, found `{other}`"),
            )),
        }
    }
}
