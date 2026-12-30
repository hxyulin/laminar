//! Saved generic grammar for top-level declarations and nested expansion sites.

use super::{
    DefinitionInput, ExpansionRegistry, ParseError, Parser, Span, Token, TokenCursor,
    TokenKind as K, generics,
};
use crate::lang::{ComptimeBinding, ComptimeExpr, ComptimeIterable, ExportItem, KernelTemplateDef};

/// The scope of a saved generic parsing request.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GenericRequest {
    /// One generic kernel from its first attribute through its closing brace.
    Template,
    /// One export, including an entire loop or conditional chain.
    Export,
    /// A compile-time expression before the caller's delimiter.
    Expression,
    /// A compile-time loop binding and iterable before the opening brace.
    Loop,
}

/// A parsed generic declaration or expansion fragment.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ParsedGeneric {
    /// A generic template with its original source.
    Template(KernelTemplateDef),
    /// One concrete export specification or group of exports.
    Export(ExportItem),
    /// A nested compile-time expression.
    Expression(ComptimeExpr),
    /// A loop binding and its iterable.
    Loop(ComptimeBinding, ComptimeIterable),
}

/// Parse a prefix and return its token count, excluding the final EOF.
pub type GenericParser<'a> =
    dyn Fn(DefinitionInput<'_>, GenericRequest) -> Result<(ParsedGeneric, usize), ParseError> + 'a;

impl Parser<'_> {
    pub(super) fn parse_template(&mut self, source: &str) -> Result<KernelTemplateDef, ParseError> {
        let Some(parse) = self.v2_registry.generics else {
            return generics::parse_kernel_template(&self.tokens, &mut self.pos, source);
        };
        TokenCursor::new(&self.tokens, &mut self.pos).parse_generic(
            &self.v2_registry,
            parse,
            source,
            GenericRequest::Template,
            |item| match item {
                ParsedGeneric::Template(def) => Some(def),
                _ => None,
            },
        )
    }

    pub(super) fn parse_export(&mut self, source: &str) -> Result<ExportItem, ParseError> {
        let Some(parse) = self.v2_registry.generics else {
            return generics::parse_export_item(&self.tokens, &mut self.pos);
        };
        TokenCursor::new(&self.tokens, &mut self.pos).parse_generic(
            &self.v2_registry,
            parse,
            source,
            GenericRequest::Export,
            |item| match item {
                ParsedGeneric::Export(export) => Some(export),
                _ => None,
            },
        )
    }
}

impl TokenCursor<'_> {
    pub(in crate::lang) fn parse_generic<T>(
        &mut self,
        registry: &ExpansionRegistry<'_>,
        parse: &GenericParser<'_>,
        source: &str,
        request: GenericRequest,
        extract: impl FnOnce(ParsedGeneric) -> Option<T>,
    ) -> Result<T, ParseError> {
        let start = *self.pos;
        let mut owned;
        let suffix = &self.tokens[start..];
        let tokens = if suffix.last().is_some_and(|t| t.kind == K::Eof) {
            suffix
        } else {
            // Expansion works with slices excluding the parent block's closing
            // delimiter. Expose exactly the same EOF contract as a whole file.
            owned = suffix.to_vec();
            owned.push(Token {
                kind: K::Eof,
                span: self
                    .tokens
                    .last()
                    .map_or(Span { line: 1, col: 1 }, |token| token.span),
            });
            &owned
        };
        let mut end = 0;
        let result = TokenCursor::new(tokens, &mut end).parse_fragment(
            "generic",
            |tokens| {
                parse(
                    DefinitionInput {
                        tokens,
                        source,
                        registry,
                    },
                    request,
                )
            },
            extract,
        )?;
        if !valid_prefix(tokens, end, request) {
            return Err(ParseError::new(
                tokens[0].span,
                "invalid generic parser token count",
            ));
        }
        *self.pos += end;
        Ok(result)
    }
}

// A declaration cannot consume the next item or stop inside a nested block.
// A conditional may have several braced branches, including in a default.
fn valid_prefix(tokens: &[Token], end: usize, request: GenericRequest) -> bool {
    let head = match request {
        GenericRequest::Template | GenericRequest::Export => generics::skip_attr_tokens(tokens, 0),
        GenericRequest::Expression | GenericRequest::Loop => 0,
    };
    let Some(prefix) = tokens.get(head..end) else {
        return false;
    };
    let plain_export = request == GenericRequest::Export
        && matches!(&tokens[head].kind, K::Ident(s) if s == "export");
    if plain_export {
        return prefix
            .iter()
            .position(|t| t.kind == K::Semi)
            .is_some_and(|i| i + 1 == prefix.len());
    }
    if matches!(request, GenericRequest::Template | GenericRequest::Export)
        && tokens[end - 1].kind != K::RBrace
    {
        return false;
    }
    if request == GenericRequest::Export
        && matches!(&tokens[head].kind, K::Ident(s) if s == "comptime")
        && matches!(&tokens[end].kind, K::Ident(s) if s == "else")
    {
        return false;
    }
    let mut depth = 0usize;
    let mut parens = 0usize;
    for (index, token) in prefix.iter().enumerate() {
        // A parameter list can contain conditional blocks. The template
        // body itself is opaque until a concrete export selects it.
        if depth == 0 {
            match token.kind {
                K::LParen => parens += 1,
                K::RParen if parens == 0 => return false,
                K::RParen => parens -= 1,
                _ => {}
            }
            if parens > 0 {
                continue;
            }
        }
        match token.kind {
            K::LBrace => depth += 1,
            K::RBrace => {
                let Some(next) = depth.checked_sub(1) else {
                    return false;
                };
                depth = next;
                if depth == 0
                    && let Some(next) = prefix.get(index + 1)
                    && (next.kind == K::Hash || matches!(&next.kind, K::Ident(s) if s != "else"))
                {
                    return false;
                }
            }
            K::Semi if depth == 0 => return false,
            _ => {}
        }
    }
    depth == 0 && parens == 0
}
