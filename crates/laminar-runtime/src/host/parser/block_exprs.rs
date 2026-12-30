//! Version 17 block expressions. Keep spans, values and symbol resolution in
//! the typed reader. The saved parser supplies grouping and reduction order.

use laminar_core::lang::parser::{BlockExprEvent as E, BlockExprSyntax};

use super::{K, ParseError, Span, Token, WordExecutable, invalid, scalars};

pub(super) fn suffix(previous: &Token, name: &str, span: Span) -> bool {
    previous.span.line == span.line
        && (scalars::suffix(previous, name, span)
            || (matches!(previous.kind, K::Int(_) | K::Float(_))
                && matches!(name, "f" | "f16" | "bf16" | "f32" | "f64"))
            || (previous.kind == K::Int(0)
                && previous.span.col.checked_add(1) == Some(span.col)
                && name.starts_with(['x', 'X'])))
}

impl WordExecutable {
    /// Read one expression, leaving its delimiter for the enclosing statement.
    pub fn parse_block_expr(&self, tokens: &[Token]) -> Result<BlockExprSyntax, ParseError> {
        self.parse_fragment(tokens, 45, |body, pairs, issue, site| {
            decode(body, pairs, 0, diagnostic(issue, site)?)
        })
        .map(|(syntax, _)| syntax)
    }
}

// Control-flow headers embed this same event stream at an arbitrary offset.
fn decode(
    body: &[Token],
    pairs: &[[u32; 2]],
    base: u32,
    error: Option<ParseError>,
) -> Result<BlockExprSyntax, ParseError> {
    let consumed = body.len();
    if pairs.first() != Some(&[1, base]) {
        return Err(invalid("missing block expression start"));
    }
    let mut events = Vec::with_capacity(pairs.len());
    let mut stack = Vec::new();
    for &[tag, index] in pairs {
        let at = index
            .checked_sub(base)
            .ok_or_else(|| invalid("expression before its start"))? as usize;
        let op = event(body, tag, at, error.is_some())?;
        match op {
            E::Begin => stack.push((at, 0usize)),
            E::End => {
                let Some((start, 1)) = stack.pop() else {
                    return Err(invalid("unbalanced block expression"));
                };
                if at <= start || (stack.is_empty() && at != consumed) {
                    return Err(invalid("invalid block expression end"));
                }
            }
            _ => {
                let Some((_, count)) = stack.last_mut() else {
                    return Err(invalid("event outside block expression"));
                };
                match op {
                    E::Binary if *count >= 2 => *count -= 1,
                    E::Binary => return Err(invalid("missing block binary operand")),
                    E::Unary | E::Cast | E::Lane if *count == 0 => {
                        return Err(invalid("missing block operand"));
                    }
                    E::Number
                    | E::Negative
                    | E::Name
                    | E::Bool
                    | E::Predicate
                    | E::Assoc
                    | E::CloseGroup
                    | E::CloseCall
                    | E::CloseIndex
                    | E::CloseSelect
                    | E::CloseGeneric => *count += 1,
                    _ => {}
                }
            }
        }
        events.push((op, at));
    }
    // A failing expression keeps its prefix so an earlier semantic
    // failure takes precedence over the saved syntax diagnostic.
    if stack.is_empty() != error.is_none() {
        return Err(invalid("inconsistent block expression boundaries"));
    }
    Ok(BlockExprSyntax {
        consumed,
        events,
        error,
    })
}

// Block statements embed postfix expressions. Their
// markers must advance monotonically even though expression operators can
// point back to tokens before their operands.
pub(super) fn embedded<E>(
    body: &[Token],
    pairs: &[[u32; 2]],
    issue: u32,
    error: Option<&ParseError>,
    expression: impl Fn(BlockExprSyntax) -> E,
    marker: impl Fn(u32, usize) -> Result<E, ParseError>,
) -> Result<Vec<(E, usize)>, ParseError> {
    let mut events = Vec::new();
    let mut remaining = pairs;
    let mut next = 0;
    let mut failed_expr = false;
    while let Some(&[tag, index]) = remaining.first() {
        let at = index as usize;
        if at < next || at > body.len() {
            return Err(invalid("out-of-order block event"));
        }
        let event = if tag == 1 {
            let (len, end) = expression_extent(remaining);
            let (expr, rest) = remaining.split_at(len);
            remaining = rest;
            let failure = if end.is_none() {
                if !(1..=12).contains(&issue) || !rest.is_empty() {
                    return Err(invalid("unterminated embedded expression"));
                }
                failed_expr = true;
                error.cloned()
            } else {
                None
            };
            next = end.unwrap_or(body.len());
            let slice = body
                .get(at..next)
                .ok_or_else(|| invalid("bad expression range"))?;
            expression(decode(slice, expr, index, failure)?)
        } else {
            remaining = &remaining[1..];
            next = at + 1;
            marker(tag, at)?
        };
        events.push((event, at));
    }
    if failed_expr != (1..=12).contains(&issue) {
        return Err(invalid("inconsistent embedded expression diagnostic"));
    }
    Ok(events)
}

// Postfix events may point back to earlier tokens. Only a matching outer
// End marks the boundary between successive expressions.
fn expression_extent(pairs: &[[u32; 2]]) -> (usize, Option<usize>) {
    let mut depth = 0;
    for (i, &[tag, index]) in pairs.iter().enumerate() {
        match tag {
            1 => depth += 1,
            2 if depth == 1 => return (i + 1, Some(index as usize)),
            2 => depth -= 1,
            _ => {}
        }
    }
    (pairs.len(), None)
}

fn event(body: &[Token], tag: u32, at: usize, failed: bool) -> Result<E, ParseError> {
    if tag == 1 && (at < body.len() || (failed && at == body.len())) {
        return Ok(E::Begin);
    }
    if tag == 2 && at <= body.len() {
        return Ok(E::End);
    }
    let Some(t) = body.get(at) else {
        return Err(invalid("block expression event outside fragment"));
    };
    let next = body.get(at + 1).map(|t| &t.kind);
    Ok(match (tag, &t.kind) {
        (3, K::Int(_) | K::Float(_)) => E::Number,
        (4, K::Minus) if matches!(next, Some(K::Int(_) | K::Float(_))) => E::Negative,
        (5, K::Ident(s)) if matches!(s.as_str(), "true" | "false") => E::Bool,
        (6, K::Ident(s)) if !matches!(s.as_str(), "true" | "false" | "if") => E::Name,
        (7, K::Ident(_)) if matches!(next, Some(K::EqEq | K::BangEq)) => E::Predicate,
        (8, K::Ident(_)) if next == Some(&K::Colon) => E::Assoc,
        (9, K::Bang | K::Minus) => E::Unary,
        (
            10,
            K::Plus
            | K::Minus
            | K::Star
            | K::Slash
            | K::Percent
            | K::OrOr
            | K::AndAnd
            | K::Amp
            | K::Pipe
            | K::Caret
            | K::Gt
            | K::Ge
            | K::Lt
            | K::Le
            | K::EqEq
            | K::BangEq,
        ) => E::Binary,
        (11, K::Ident(s)) if s == "as" => E::Cast,
        (12, K::Dot) => E::Lane,
        (13, K::LParen) => E::Group,
        (14, K::RParen) => E::CloseGroup,
        (15, K::Ident(_)) if matches!(next, Some(K::LParen | K::Colon)) => E::Call,
        (16, K::RParen) => E::CloseCall,
        (17, K::Ident(_)) if next == Some(&K::LBracket) => E::Index,
        (18, K::RBracket) => E::CloseIndex,
        (19, K::Ident(s)) if s == "if" => E::Select,
        (20, K::RBrace) => E::CloseSelect,
        (21, K::Ident(s))
            if next == Some(&K::Lt)
                && matches!(
                    s.as_str(),
                    "vec_load" | "vec_extract" | "load" | "quant_read"
                ) =>
        {
            E::Generic
        }
        (22, K::RParen) => E::CloseGeneric,
        _ => return Err(invalid("invalid block expression event")),
    })
}

pub(super) fn diagnostic(issue: u32, site: &Token) -> Result<Option<ParseError>, ParseError> {
    let expected = match issue {
        0 => return Ok(None),
        1 => "BlockIr expression".to_owned(),
        2 => K::RParen.describe(),
        3 => K::RBracket.describe(),
        4 => K::LBrace.describe(),
        5 => K::RBrace.describe(),
        6 => "`else`".to_owned(),
        7 => "associated member name".to_owned(),
        8 => "cast target type".to_owned(),
        9 => "vector lane index after `.`".to_owned(),
        10 => "target architecture name".to_owned(),
        11 => "target backend name".to_owned(),
        // The generic reader knows the operation, option and required type.
        // It resolves those before it asks for a missing closing event.
        12 => "generic intrinsic argument".to_owned(),
        _ => return Err(invalid("unknown block expression diagnostic")),
    };
    Ok(Some(ParseError::new(
        site.span,
        format!("expected {expected}, found {}", site.kind.describe()),
    )))
}
