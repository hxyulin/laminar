//! Decode graph operator calls and graph or rewrite attributes from version five.

use std::collections::BTreeMap;

use laminar_core::lang::{
    GraphAttrValue, GraphBinSugar,
    parser::{
        ExpressionRequest, GraphExpression, ParsedExpression, ParsedType, TypeRequest,
        parse_encoding,
    },
};

use super::{Decoder, K, ParseError, Token, WordExecutable, invalid, types};

pub(super) const OP: u32 = 45;
const ARG: u32 = 46;
const ADD: u32 = 47;
const MUL: u32 = 48;
pub(super) const KEY: u32 = 49;
const STRING: u32 = 50;
const FLOAT: u32 = 51;
const NEGATIVE: u32 = 52;
const BOOL: u32 = 53;
const END: u32 = 54;
pub(super) const DUPLICATE: u32 = 63;

impl WordExecutable {
    /// Read a graph right-hand side through its semicolon, or just one
    /// attribute value. Return the expression and consumed count excluding EOF.
    pub fn parse_expression(
        &self,
        tokens: &[Token],
        request: ExpressionRequest,
    ) -> Result<(ParsedExpression, usize), ParseError> {
        let mode = match request {
            ExpressionRequest::Statement => 11,
            ExpressionRequest::Attribute => 12,
        };
        self.parse_fragment(tokens, mode, |prefix, events, issue, site| {
            decode(request, prefix, events, issue, site)
        })
    }
}

pub(super) fn decode(
    request: ExpressionRequest,
    prefix: &[Token],
    events: &[[u32; 2]],
    issue: u32,
    site: &Token,
) -> Result<ParsedExpression, ParseError> {
    let error = (issue != 0 && issue != DUPLICATE)
        .then(|| diagnostic(request, issue, site, prefix))
        .transpose()?;
    let mut decoder = Decoder {
        tokens: prefix,
        events,
        pos: 0,
        error,
    };
    let result = match request {
        ExpressionRequest::Statement => {
            ParsedExpression::Statement(decoder.statement((issue == DUPLICATE).then_some(site))?)
        }
        ExpressionRequest::Attribute => ParsedExpression::Attribute(decoder.attribute()?),
    };
    if issue != 0 || !decoder.events.is_empty() || decoder.pos != prefix.len() {
        return Err(invalid("unexpected trailing expression data"));
    }
    Ok(result)
}

impl Decoder<'_> {
    fn statement(&mut self, duplicate: Option<&Token>) -> Result<GraphExpression, ParseError> {
        let mut args = Vec::new();
        let mut attrs = BTreeMap::new();
        let (op, bin_sugar) = if matches!(self.events.first(), Some([ARG, _])) {
            args.push(self.name(ARG)?.to_owned());
            let (tag, token, sugar, op) = match self.events.first() {
                Some([ADD, _]) => (ADD, K::Plus, GraphBinSugar::Add, "add"),
                Some([MUL, _]) => (MUL, K::Star, GraphBinSugar::Mul, "mul"),
                _ => return Err(invalid("expected binary operator event")),
            };
            self.event(tag)?;
            self.expect(&token)?;
            args.push(self.name(ARG)?.to_owned());
            (op.to_owned(), Some(sugar))
        } else {
            let op = self.name(OP)?.to_owned();
            self.list(true, |d| {
                if matches!(d.events.first(), Some([KEY, _])) {
                    d.named(&mut attrs, duplicate, "call to", &op)?;
                } else {
                    args.push(d.name(ARG)?.to_owned());
                }
                Ok(())
            })?;
            (op, None)
        };
        self.expect(&K::Semi)?;
        Ok(GraphExpression {
            op,
            args,
            attrs,
            bin_sugar,
        })
    }

    // Resolve the value first. A bad encoding on a repeated key must win
    // over a later duplicate-key diagnostic in both calls and patterns.
    pub(super) fn named(
        &mut self,
        attrs: &mut BTreeMap<String, GraphAttrValue>,
        duplicate: Option<&Token>,
        context: &str,
        op: &str,
    ) -> Result<(), ParseError> {
        let index = self.pos;
        let name = self.name(KEY)?;
        self.expect(&K::Eq)?;
        let value = self.attribute()?;
        if attrs.insert(name.to_owned(), value).is_some() {
            let key = &self.tokens[index];
            if !duplicate.is_some_and(|site| std::ptr::eq(site, key))
                || !self.events.is_empty()
                || self.pos != self.tokens.len()
            {
                return Err(invalid("unreported or misplaced duplicate key"));
            }
            return Err(ParseError::new(
                key.span,
                format!("duplicate attribute `{name}` in {context} `{op}`"),
            ));
        }
        Ok(())
    }

    fn attribute(&mut self) -> Result<GraphAttrValue, ParseError> {
        let tag = self.events.first().map(|event| event[0]);
        if let Some(kind @ STRING..=BOOL) = tag {
            if kind == NEGATIVE {
                self.expect(&K::Minus)?;
            }
            self.event(kind)?;
            let value = match (kind, &self.tokens[self.pos].kind) {
                (STRING, K::String(s)) => GraphAttrValue::Str(s.clone()),
                (FLOAT, K::Float(f)) => GraphAttrValue::Float(*f),
                // Negative graph attributes have always been rounded via f32.
                (NEGATIVE, K::Float(f)) => GraphAttrValue::Float(f64::from(-*f as f32)),
                (NEGATIVE, K::Int(n)) => GraphAttrValue::Float(f64::from(-(*n as f64) as f32)),
                (BOOL, K::Ident(s)) if s == "true" || s == "false" => {
                    GraphAttrValue::Bool(s == "true")
                }
                _ => return Err(invalid("invalid graph attribute literal")),
            };
            self.pos += 1;
            match self.events.split_first() {
                Some((&[END, index], rest)) if index as usize == self.pos => self.events = rest,
                _ => return Err(invalid("missing literal attribute boundary")),
            }
            return Ok(value);
        }
        // Incomplete negative literals stop at the token following the sign.
        if self.consume(&K::Minus) {
            return Err(self.missing());
        }
        let request = if matches!(tag, Some(13 | 14)) {
            TypeRequest::Buffer
        } else {
            if let Some(Token {
                kind: K::Ident(name),
                span,
            }) = self.tokens.get(self.pos)
                && (matches!(name.as_str(), "true" | "false")
                    || parse_encoding(name, *span).is_ok())
            {
                return Err(invalid("misclassified graph attribute"));
            }
            TypeRequest::Dimension
        };
        match self.nested(END, request)? {
            ParsedType::Dimension(dim) => Ok(GraphAttrValue::Dim(dim)),
            ParsedType::Buffer(encoding, None) => Ok(GraphAttrValue::Encoding(encoding)),
            _ => Err(invalid("invalid graph attribute type")),
        }
    }
}

fn diagnostic(
    request: ExpressionRequest,
    issue: u32,
    token: &Token,
    prefix: &[Token],
) -> Result<ParseError, ParseError> {
    use ExpressionRequest::Statement;
    let expected = match (request, issue) {
        (_, 1..=10) | (Statement, 18) => return types::diagnostic(issue, token, prefix),
        (Statement, 19) => "`(`",
        (Statement, 59) => "operator or kernel name",
        (Statement, 60) => "right tensor operand",
        (Statement, 61) => "tensor argument name",
        (_, 62) => "negative float attribute",
        _ => return Err(invalid("unexpected graph expression diagnostic")),
    };
    Ok(ParseError::new(
        token.span,
        format!("expected {expected}, found {}", token.kind.describe()),
    ))
}
