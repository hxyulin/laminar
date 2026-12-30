//! Select a module item's grammar before consuming any of its attributes.

use super::{KernelAttrs, ParseError, Parser, Span, Token, TokenKind, generics, v2};

/// Top-level grammar selected for the next item.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ItemKind {
    /// Diagnose an unrecognized declaration after parsing any attributes.
    Unknown,
    /// A module declaration.
    Mod,
    /// A file import.
    Import,
    /// A backend-specific prelude.
    Prelude,
    /// A module type alias.
    Alias,
    /// An ordinary, uniform or compile-time function.
    Function,
    /// A codec definition.
    Codec,
    /// A generic kernel template.
    Template,
    /// An export, compile-time loop or compile-time conditional.
    Export,
    /// A concrete kernel, possibly with symbolic dimensions.
    Kernel,
    /// A graph definition.
    Graph,
    /// A rewrite rule.
    Rewrite,
}

impl ItemKind {
    /// Check only the first keyword. The router decides which grammar to use
    /// when two items share a keyword. An unknown item can start at any token.
    #[must_use]
    pub fn matches_keyword(self, keyword: &TokenKind) -> bool {
        let TokenKind::Ident(word) = keyword else {
            return self == Self::Unknown;
        };
        match self {
            Self::Unknown => true,
            Self::Mod => word == "mod",
            Self::Import => word == "import",
            Self::Prelude => word == "prelude",
            Self::Alias => word == "type",
            Self::Function => matches!(word.as_str(), "fn" | "uniform" | "comptime"),
            Self::Codec => word == "codec",
            Self::Template | Self::Kernel => word == "kernel",
            Self::Export => matches!(word.as_str(), "export" | "for" | "comptime"),
            Self::Graph => word == "graph",
            Self::Rewrite => word == "rewrite",
        }
    }
}

/// Inspect the remaining tokens, including any leading attributes and EOF.
/// Return the selected grammar and the relative offset of its first keyword.
/// Only an unknown item may point at EOF. Routing consumes no tokens.
pub type ItemRouter<'a> = dyn Fn(&[Token]) -> Result<(ItemKind, usize), ParseError> + 'a;

impl Parser<'_> {
    pub(super) fn route_item(
        &mut self,
        route: Option<&ItemRouter<'_>>,
    ) -> Result<(ItemKind, Span, KernelAttrs), ParseError> {
        let tokens = &self.tokens[self.pos..];
        let (kind, offset) = if let Some(route) = route {
            let (kind, offset) = route(tokens)?;
            if !tokens
                .get(offset)
                .is_some_and(|token| kind.matches_keyword(&token.kind))
            {
                return Err(ParseError::new(
                    tokens[0].span,
                    "invalid item router keyword",
                ));
            }
            (kind, offset)
        } else {
            let offset = generics::skip_attr_tokens(tokens, 0);
            (reference_kind(tokens, offset), offset)
        };
        let span = tokens[offset].span;
        let keyword = self.pos + offset;
        let invalid_offset = || ParseError::new(span, "invalid item router attribute boundary");

        // These grammars consume their own attributes from the original start.
        // Check the offset used for diagnostics without classifying the header again.
        if matches!(
            kind,
            ItemKind::Function | ItemKind::Codec | ItemKind::Template | ItemKind::Export
        ) {
            if route.is_some() && generics::skip_attr_tokens(tokens, 0) != offset {
                return Err(invalid_offset());
            }
            return Ok((kind, span, KernelAttrs::default()));
        }

        // Even an unknown item must report an earlier malformed attribute first.
        let attrs = self.parse_attrs()?;
        if self.pos != keyword {
            return Err(invalid_offset());
        }
        Ok((kind, span, attrs))
    }
}

fn reference_kind(tokens: &[Token], keyword: usize) -> ItemKind {
    if v2::is_fn_def_at(tokens, keyword) {
        return ItemKind::Function;
    }
    if v2::is_codec_def_at(tokens, keyword) {
        return ItemKind::Codec;
    }
    if generics::is_generic_kernel_at(tokens, keyword) {
        return ItemKind::Template;
    }
    if generics::is_export_item_at(tokens, keyword) {
        return ItemKind::Export;
    }
    let TokenKind::Ident(name) = &tokens[keyword].kind else {
        return ItemKind::Unknown;
    };
    match name.as_str() {
        "mod" => ItemKind::Mod,
        "import" => ItemKind::Import,
        "prelude" => ItemKind::Prelude,
        "type" => ItemKind::Alias,
        "kernel" => ItemKind::Kernel,
        "graph" => ItemKind::Graph,
        "rewrite" => ItemKind::Rewrite,
        _ => ItemKind::Unknown,
    }
}
