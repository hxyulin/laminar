//! Decode graph events from the version four Laminar parser.

mod definition;
mod expressions;
mod rewrites;

use std::collections::BTreeMap;

use laminar_core::lang::{
    GraphTypeRef, TypeAliasDef,
    parser::{
        GraphBindings, GraphRequest, GraphSignature, ParsedGraph, ParsedType, TypeRequest,
        parse_arg_role,
    },
};

use super::{
    K, ParseError, Span, Token, WordExecutable, invalid, segments::Cursor as Decoder, types,
};

const INPUT: u32 = 40;
const ROLE: u32 = 10;
const TYPE_END: u32 = 41;
const ARROW: u32 = 42;
const BINDING: u32 = 43;
const VALUE: u32 = 44;

impl WordExecutable {
    /// Parse a signature starting at `(`, or the fragment after `let` or `return`.
    /// The consumed count excludes the graph body and includes the binding `=`
    /// or return `;`. Resolve each complete type before reporting later errors.
    pub fn parse_graph(
        &self,
        tokens: &[Token],
        request: GraphRequest,
        aliases: &BTreeMap<String, TypeAliasDef>,
    ) -> Result<(ParsedGraph, usize), ParseError> {
        let mode = match request {
            GraphRequest::Signature => 8,
            GraphRequest::Bindings => 9,
            GraphRequest::Return => 10,
        };
        self.parse_fragment(tokens, mode, |prefix, events, issue, site| {
            decode(request, aliases, prefix, events, issue, site)
        })
    }
}

fn decode(
    request: GraphRequest,
    aliases: &BTreeMap<String, TypeAliasDef>,
    prefix: &[Token],
    events: &[[u32; 2]],
    issue: u32,
    site: &Token,
) -> Result<ParsedGraph, ParseError> {
    let error = (issue != 0)
        .then(|| diagnostic(request, issue, site, prefix))
        .transpose()?;
    let mut decoder = Decoder {
        tokens: prefix,
        events,
        pos: 0,
        error,
    };
    let result = match request {
        GraphRequest::Signature => ParsedGraph::Signature(decoder.signature(aliases)?),
        GraphRequest::Bindings => ParsedGraph::Bindings(decoder.bindings(aliases)?),
        GraphRequest::Return => {
            let mut values = Vec::new();
            decoder.list(false, |d| {
                values.push(d.name(VALUE)?.to_owned());
                Ok(())
            })?;
            decoder.expect(&K::Semi)?;
            ParsedGraph::Return(values)
        }
    };
    if !decoder.events.is_empty() || decoder.pos != prefix.len() || decoder.error.is_some() {
        return Err(invalid("unexpected trailing graph data"));
    }
    Ok(result)
}

impl Decoder<'_> {
    fn signature(
        &mut self,
        aliases: &BTreeMap<String, TypeAliasDef>,
    ) -> Result<GraphSignature, ParseError> {
        let mut signature = GraphSignature::default();
        self.list(true, |d| {
            let name = d.name(INPUT)?.to_owned();
            d.expect(&K::Colon)?;
            let role = if matches!(d.events.first(), Some([ROLE, _])) {
                let i = d.pos;
                let role = d.name(ROLE)?;
                Some(
                    parse_arg_role(role, d.tokens[i].span)
                        .map_err(|_| invalid("invalid graph role"))?,
                )
            } else {
                None
            };
            let (ty, span) = d.reference()?;
            signature.push_input(name, role, ty, span, aliases)
        })?;
        self.event(ARROW)?;
        self.expect(&K::Arrow)?;
        self.list(false, |d| {
            let (ty, span) = d.reference()?;
            signature.push_output(ty, span, aliases)
        })?;
        Ok(signature)
    }

    fn bindings(
        &mut self,
        aliases: &BTreeMap<String, TypeAliasDef>,
    ) -> Result<GraphBindings, ParseError> {
        let mut bindings = GraphBindings::default();
        self.list(false, |d| {
            let name = d.name(BINDING)?.to_owned();
            let ty = d.consume(&K::Colon).then(|| d.reference()).transpose()?;
            bindings.push(name, ty, aliases)
        })?;
        self.expect(&K::Eq)?;
        Ok(bindings)
    }

    // Single values and tuples share the same events. Check punctuation
    // between them so the reply cannot omit a name or consume the next item.
    fn list(
        &mut self,
        require_tuple: bool,
        mut item: impl FnMut(&mut Self) -> Result<(), ParseError>,
    ) -> Result<(), ParseError> {
        if !self.consume(&K::LParen) {
            return if require_tuple {
                Err(self.missing())
            } else {
                item(self)
            };
        }
        while !self.consume(&K::RParen) {
            item(self)?;
            if !self.consume(&K::Comma) {
                return self.expect(&K::RParen);
            }
        }
        Ok(())
    }

    // A failed type has no end marker. Its events may still contain an
    // invalid encoding, which takes precedence over a later syntax error.
    fn reference(&mut self) -> Result<(GraphTypeRef, Span), ParseError> {
        let Some([11 | 12, index]) = self.events.first() else {
            return Err(self.missing());
        };
        if *index as usize != self.pos || self.pos >= self.tokens.len() {
            return Err(invalid("invalid graph type start"));
        }
        let span = self.tokens[self.pos].span;
        let ParsedType::Reference(ty) = self.nested(TYPE_END, TypeRequest::Reference)? else {
            return Err(invalid("expected graph type reference"));
        };
        Ok((ty, span))
    }

    // Type references and attribute values carry offsets relative to the
    // whole graph request, even when their own grammar fails mid-expression.
    fn nested(&mut self, marker: u32, request: TypeRequest) -> Result<ParsedType, ParseError> {
        let (events, end, error) = if let Some(n) = self.events.iter().position(|e| e[0] == marker)
        {
            let (events, rest) = self.events.split_at(n);
            self.events = &rest[1..];
            (events, rest[0][1] as usize, None)
        } else {
            let err = self
                .error
                .take()
                .ok_or_else(|| invalid("missing graph type end"))?;
            (self.events, self.tokens.len(), Some(err))
        };
        let prefix = self
            .tokens
            .get(..end)
            .ok_or_else(|| invalid("invalid graph type end"))?;
        let value = types::decode(request, prefix, self.pos, events, error)?;
        self.pos = end;
        Ok(value)
    }
}

fn diagnostic(
    request: GraphRequest,
    issue: u32,
    token: &Token,
    prefix: &[Token],
) -> Result<ParseError, ParseError> {
    use GraphRequest::{Bindings, Return, Signature};
    let expected = match (request, issue) {
        (Bindings | Signature, 1..=11) | (Return, 3 | 18) | (Bindings, 17) => {
            return types::diagnostic(issue, token, prefix);
        }
        (Signature, 19) => "`(`",
        (Signature, 20) => "`:`",
        (Signature, 55) => "graph parameter name",
        (Signature, 56) => "`->`",
        (Bindings, 57) => "binding name",
        (Return, 58) => "return value name",
        _ => return Err(invalid("unexpected graph diagnostic")),
    };
    Ok(ParseError::new(
        token.span,
        format!("expected {expected}, found {}", token.kind.describe()),
    ))
}
