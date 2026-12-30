//! Decode postfix type events from the version two Laminar parser.

use laminar_core::{
    dsl::{BlockQuantSpec, QuantEncoding, QuantFormat},
    lang::{
        DimExpr, GraphTypeRef, TensorType, TypeAliasDef,
        parser::{ParsedType, TypeRequest, parse_arg_role, parse_encoding},
    },
};

use super::{K, ParseError, Span, Token, WordExecutable, invalid};

impl WordExecutable {
    /// Parse a type or dimension at the start of a token stream ending in EOF.
    /// The returned count excludes EOF and is relative to this slice.
    pub fn parse_type(
        &self,
        tokens: &[Token],
        request: TypeRequest,
    ) -> Result<(ParsedType, usize), ParseError> {
        let mode = match request {
            TypeRequest::Dimension => 1,
            TypeRequest::Reference => 2,
            TypeRequest::Alias => 3,
            TypeRequest::Buffer => 4,
        };
        self.parse_fragment(tokens, mode, |prefix, events, issue, site| {
            let error = (issue != 0)
                .then(|| diagnostic(issue, site, prefix))
                .transpose()?;
            decode(request, prefix, 0, events, error)
        })
    }
}

// Nested buffer events use absolute offsets in the parameter list.
pub(super) fn decode(
    request: TypeRequest,
    tokens: &[Token],
    start: usize,
    events: &[[u32; 2]],
    error: Option<ParseError>,
) -> Result<ParsedType, ParseError> {
    if error.is_none() {
        let body = tokens
            .get(start..)
            .ok_or_else(|| invalid("invalid type start"))?;
        check_coverage(request, body, events.len())?;
    }
    Decoder {
        tokens,
        events,
        floor: start,
        error,
    }
    .read(request)
}

// A successful fragment must account for every name, literal, shape opener
// and operator. Event references are disjoint and checked during decoding.
// A nested fragment must leave its caller's closing delimiters unconsumed.
fn check_coverage(request: TypeRequest, tokens: &[Token], count: usize) -> Result<(), ParseError> {
    let Some(last) = tokens.last() else {
        return Err(invalid("empty type"));
    };
    let valid_end = match request {
        TypeRequest::Alias => last.kind == K::Semi,
        TypeRequest::Dimension => matches!(last.kind, K::Int(_) | K::Ident(_) | K::RParen),
        TypeRequest::Reference => matches!(last.kind, K::Ident(_) | K::Gt),
        TypeRequest::Buffer => matches!(last.kind, K::Ident(_) | K::Gt | K::RBracket),
    };
    let mut expected = 0;
    let mut closing = Vec::new();
    for (i, token) in tokens.iter().enumerate() {
        match token.kind {
            K::Ident(_) if request == TypeRequest::Alias && i == 0 => {}
            K::Ident(_) | K::Int(_) | K::Plus | K::Minus | K::Star | K::Slash => {
                expected += 1;
            }
            K::LBracket => {
                expected += 1;
                closing.push(&K::RBracket);
            }
            K::Lt => closing.push(&K::Gt),
            K::LParen => closing.push(&K::RParen),
            K::Gt | K::RParen | K::RBracket => {
                if closing.pop() != Some(&token.kind) {
                    return Err(invalid("mismatched type delimiter"));
                }
            }
            K::Comma if !closing.is_empty() => {}
            K::Eq | K::Semi if request == TypeRequest::Alias => {}
            _ => return Err(invalid("unexpected token in consumed type")),
        }
    }
    if !closing.is_empty() || !valid_end || expected != count {
        return Err(invalid("incomplete type coverage"));
    }
    Ok(())
}

struct Decoder<'a> {
    tokens: &'a [Token],
    events: &'a [[u32; 2]],
    floor: usize,
    // Resolve earlier encoding and role events before reporting later syntax errors.
    error: Option<ParseError>,
}

fn ident(token: &Token) -> Result<&str, ParseError> {
    if let K::Ident(name) = &token.kind {
        Ok(name)
    } else {
        Err(invalid("expected an identifier in type event"))
    }
}

impl<'a> Decoder<'a> {
    fn at(&self, tag: u32) -> bool {
        self.events.first().is_some_and(|e| e[0] == tag)
    }

    fn take(&mut self, tag: u32) -> Result<&'a Token, ParseError> {
        let Some((&[kind, index], rest)) = self.events.split_first() else {
            return Err(self
                .error
                .take()
                .unwrap_or_else(|| invalid("missing type event")));
        };
        let i = index as usize;
        if tag != kind || i < self.floor || i >= self.tokens.len() {
            return Err(invalid("unexpected or misplaced type event"));
        }
        self.events = rest;
        self.floor = i + 1;
        Ok(&self.tokens[i])
    }

    fn read(&mut self, request: TypeRequest) -> Result<ParsedType, ParseError> {
        let parsed = match request {
            TypeRequest::Dimension => {
                let mut dims = self.dimensions()?;
                if let Some(err) = self.error.take() {
                    return Err(err);
                }
                if dims.len() != 1 {
                    return Err(invalid("expected one dimension"));
                }
                ParsedType::Dimension(dims.remove(0))
            }
            TypeRequest::Reference => ParsedType::Reference(self.reference()?.0),
            TypeRequest::Alias => self.alias()?,
            TypeRequest::Buffer if self.at(12) => {
                let (tensor, _) = self.tensor()?;
                ParsedType::Buffer(tensor.dtype, Some(tensor.shape))
            }
            TypeRequest::Buffer => {
                let dtype = self.encoding()?;
                let dims = self.at(17).then(|| self.shape()).transpose()?;
                ParsedType::Buffer(dtype, dims)
            }
        };
        if !self.events.is_empty() {
            return Err(invalid("unexpected trailing type events"));
        }
        if let Some(err) = self.error.take() {
            return Err(err);
        }
        Ok(parsed)
    }

    fn alias(&mut self) -> Result<ParsedType, ParseError> {
        let name = ident(self.take(8)?)?;
        if self.floor != 2 || ident(&self.tokens[0])? != "type" {
            return Err(invalid("invalid alias declaration"));
        }
        let mut params = Vec::new();
        while self.at(9) {
            params.push(ident(self.take(9)?)?.to_owned());
        }
        let role = if self.at(10) {
            let token = self.take(10)?;
            Some(parse_arg_role(ident(token)?, token.span)?)
        } else {
            None
        };
        let (target, span) = self.reference()?;
        Ok(ParsedType::Alias(
            TypeAliasDef {
                name: name.to_owned(),
                params,
                role,
                target,
            },
            span,
        ))
    }

    fn reference(&mut self) -> Result<(GraphTypeRef, Span), ParseError> {
        if self.at(11) {
            let token = self.take(11)?;
            let name = ident(token)?.to_owned();
            let args = self.dimensions()?;
            return Ok((GraphTypeRef::Alias { name, args }, token.span));
        }
        let (tensor, span) = self.tensor()?;
        Ok((GraphTypeRef::Tensor(tensor), span))
    }

    fn tensor(&mut self) -> Result<(TensorType, Span), ParseError> {
        let token = self.take(12)?;
        if ident(token)? != "Tensor" {
            return Err(invalid("expected Tensor keyword"));
        }
        Ok((TensorType::new(self.shape()?, self.encoding()?), token.span))
    }

    fn shape(&mut self) -> Result<Vec<DimExpr>, ParseError> {
        if self.take(17)?.kind != K::LBracket {
            return Err(invalid("expected shape opener"));
        }
        self.dimensions()
    }

    fn encoding(&mut self) -> Result<QuantEncoding, ParseError> {
        if self.at(13) {
            let token = self.take(13)?;
            return parse_encoding(ident(token)?, token.span);
        }
        let block = self.take(14)?;
        if ident(block)? != "BlockQuant" {
            return Err(invalid("expected BlockQuant keyword"));
        }
        let token = self.take(15)?;
        let format = ident(token)?
            .parse::<QuantFormat>()
            .map_err(|e| ParseError::new(token.span, e.to_string()))?;
        let spec = if self.at(16) {
            let token = self.take(16)?;
            let K::Int(n) = token.kind else {
                return Err(invalid("expected integer group size"));
            };
            let size = u32::try_from(n).map_err(|_| {
                ParseError::new(
                    token.span,
                    format!("BlockQuant group_size value `{n}` overflows u32"),
                )
            })?;
            BlockQuantSpec::from_format_and_group(format, size)
                .map_err(|e| ParseError::new(block.span, e.to_string()))?
        } else {
            format.default_spec()
        };
        Ok(spec.to_quant_encoding())
    }

    // A shape or argument list consists of adjacent postfix trees. Track the
    // source extent of each tree so an operator cannot reuse another operand.
    fn dimensions(&mut self) -> Result<Vec<DimExpr>, ParseError> {
        let mut stack: Vec<(usize, DimExpr, usize)> = Vec::new();
        while let Some((&[kind @ 1..=7, index], rest)) = self.events.split_first() {
            self.events = rest;
            let i = index as usize;
            let Some(token) = self.tokens.get(i).filter(|_| i >= self.floor) else {
                return Err(invalid("invalid dimension token index"));
            };
            let tree = match (kind, &token.kind) {
                (1, K::Int(n)) => (i, DimExpr::Const(*n), i),
                (2, K::Ident(name)) => (i, DimExpr::Sym(name.clone()), i),
                _ => {
                    let missing = || invalid("missing dimension operand");
                    let (right, rhs, end) = stack.pop().ok_or_else(missing)?;
                    let (left, lhs, last) = stack.pop().ok_or_else(missing)?;
                    let (lhs, rhs) = (Box::new(lhs), Box::new(rhs));
                    if kind == 7 {
                        if ident(token)? != "ceil_div" || i >= left {
                            return Err(invalid("invalid ceil_div event"));
                        }
                        (i, DimExpr::CeilDiv(lhs, rhs), end)
                    } else {
                        if i <= last || i >= right {
                            return Err(invalid("misplaced dimension operator"));
                        }
                        let expr = match (kind, &token.kind) {
                            (3, K::Plus) => DimExpr::Add(lhs, rhs),
                            (4, K::Minus) => DimExpr::Sub(lhs, rhs),
                            (5, K::Star) => DimExpr::Mul(lhs, rhs),
                            (6, K::Slash) => DimExpr::Div(lhs, rhs),
                            _ => return Err(invalid("invalid dimension event")),
                        };
                        (left, expr, end)
                    }
                }
            };
            if stack.last().is_some_and(|(_, _, last)| *last >= tree.0) {
                return Err(invalid("overlapping dimensions"));
            }
            stack.push(tree);
        }
        if let Some((_, _, last)) = stack.last() {
            self.floor = last + 1;
        }
        Ok(stack.into_iter().map(|(_, expr, _)| expr).collect())
    }
}

pub(super) fn diagnostic(
    issue: u32,
    token: &Token,
    prefix: &[Token],
) -> Result<ParseError, ParseError> {
    let expected = match issue {
        1 => "dimension expression",
        2 => "`,`",
        3 => "`)`",
        4 => "`<`",
        5 => "`[`",
        6 => "`]`",
        7 => "`>`",
        8 => "quantization encoding",
        9 => "BlockQuant format",
        10 => "BlockQuant group_size",
        11 => "tensor type or type alias",
        12 => "`type`",
        13 => "type alias name",
        14 => {
            return Ok(ParseError::new(
                token.span,
                format!(
                    "cannot name a `type` alias `{}` (reserved keyword)",
                    ident(token)?
                ),
            ));
        }
        15 => "type alias dimension parameter",
        16 => {
            let name = ident(prefix.get(1).ok_or_else(|| invalid("missing alias name"))?)?;
            return Ok(ParseError::new(
                token.span,
                format!(
                    "duplicate type alias parameter `{}` in `type {name}`",
                    ident(token)?
                ),
            ));
        }
        17 => "`=`",
        18 => "`;`",
        _ => return Err(invalid("unknown type diagnostic")),
    };
    Ok(ParseError::new(
        token.span,
        format!("expected {expected}, found {}", token.kind.describe()),
    ))
}
