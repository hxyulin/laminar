//! Interpolation and export names. The planner sees byte ranges and resolved
//! values. Expression evaluation stays in the scope of each expansion.

use std::ops::Range;

use super::{
    ComptimeEnv, ComptimeValue, ExpansionRegistry, ParseError, Span, TokenCursor, TokenKind,
    eval_comptime_expr, is_valid_ident,
};

/// One text operation in a generic kernel expansion.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TextRequest<'a> {
    /// Split a decoded string into literal runs, escapes and expressions.
    Scan(&'a str),
    /// Format a value for interpolation or symbol provenance.
    Render(&'a ComptimeValue),
    /// Construct and check a default name from the template and its arguments.
    Name(&'a str, &'a [ComptimeValue]),
    /// Check the result of an explicit export alias expression.
    Alias(&'a ComptimeValue),
}

/// One part of an interpolated string. All offsets count UTF-8 bytes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TextPart {
    /// Source bytes without braces.
    Literal(Range<usize>),
    /// The first byte of a doubled opening or closing brace.
    Escape(usize),
    /// The expression source, excluding its surrounding braces.
    Expression(Range<usize>),
    /// A lone closing brace ends the scan.
    Unmatched,
    /// An unfinished interpolation ends the scan.
    Unterminated,
}

/// Result of a text operation, before applying source diagnostics.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TextDecision {
    /// Ordered scan results, including any terminal syntax error.
    Parts(Vec<TextPart>),
    /// Rendered text or a valid export name.
    Text(String),
    /// Name that cannot be used as an identifier.
    InvalidName(String),
    /// Alias of an incompatible type.
    Incompatible,
}

/// Callback for template interpolation, value formatting and export names.
pub type TextPlanner<'a> = dyn Fn(TextRequest<'_>) -> Result<TextDecision, ParseError> + 'a;

use ComptimeValue as V;
use TextDecision as D;
use TextPart as Part;
use TextRequest as R;

fn invalid(span: Span) -> ParseError {
    ParseError::new(span, "invalid template text decision")
}

impl ExpansionRegistry<'_> {
    fn text(&self, request: R<'_>) -> Result<D, ParseError> {
        match self.text_planner {
            Some(plan) => plan(request),
            None => Ok(reference(request)),
        }
    }

    pub(super) fn render(&self, value: &V, span: Span) -> Result<String, ParseError> {
        match self.text(R::Render(value))? {
            D::Text(text) => Ok(text),
            _ => Err(invalid(span)),
        }
    }

    pub(super) fn export_name(
        &self,
        template: &str,
        args: &[V],
        alias: Option<&V>,
        span: Span,
    ) -> Result<String, ParseError> {
        let request = alias.map_or(R::Name(template, args), R::Alias);
        match (self.text(request)?, alias) {
            (D::Incompatible, Some(value @ (V::Int(_) | V::Bool(_)))) => Err(ParseError::new(
                span,
                format!(
                    "`export ... as ...` expects an identifier or string, found `{}`",
                    value.display_text()
                ),
            )),
            (_, Some(V::Int(_) | V::Bool(_))) => Err(invalid(span)),
            (D::Text(name), _) if is_valid_ident(&name) => Ok(name),
            (D::InvalidName(name), _) if !is_valid_ident(&name) => Err(ParseError::new(
                span,
                format!("exported kernel name `{name}` is not a valid identifier"),
            )),
            _ => Err(invalid(span)),
        }
    }
}

fn expression(
    inner: &str,
    env: &ComptimeEnv,
    registry: &ExpansionRegistry<'_>,
    span: Span,
) -> Result<String, ParseError> {
    let diagnostic = |e: ParseError| {
        ParseError::new(
            span,
            format!("invalid interpolation `{{{inner}}}`: {}", e.message),
        )
    };
    let tokens = registry.tokenize(inner).map_err(diagnostic)?;
    let mut pos = 0;
    let mut cur = TokenCursor::new(&tokens, &mut pos);
    let expr = cur.expansion_expr(registry).map_err(diagnostic)?;
    if cur.peek().kind != TokenKind::Eof {
        return Err(ParseError::new(
            span,
            format!("unexpected trailing tokens in interpolation `{{{inner}}}`"),
        ));
    }
    registry.render(&eval_comptime_expr(&expr, env, registry, span)?, span)
}

/// Consume parts in order so a broken expression takes precedence over a
/// later unmatched brace. Reject gaps and invalid UTF-8 boundaries before use.
pub(super) fn interpolate_string(
    s: &str,
    env: &ComptimeEnv,
    registry: &ExpansionRegistry<'_>,
    span: Span,
) -> Result<String, ParseError> {
    if !s.contains(['{', '}']) {
        return Ok(s.to_owned());
    }
    let D::Parts(parts) = registry.text(R::Scan(s))? else {
        return Err(invalid(span));
    };
    let mut out = String::with_capacity(s.len());
    let mut pos = 0;
    let bytes = s.as_bytes();
    let mut parts = parts.into_iter();
    while let Some(part) = parts.next() {
        let single_brace =
            |brace| bytes.get(pos) == Some(&brace) && bytes.get(pos + 1) != Some(&brace);
        match part {
            Part::Literal(range) if range.start == pos && !range.is_empty() => {
                pos = range.end;
                let run = s.get(range).ok_or_else(|| invalid(span))?;
                if run.contains(['{', '}']) {
                    return Err(invalid(span));
                }
                out.push_str(run);
            }
            Part::Escape(i) if i == pos => {
                match bytes.get(i..i + 2) {
                    Some(b"{{") => out.push('{'),
                    Some(b"}}") => out.push('}'),
                    _ => return Err(invalid(span)),
                }
                pos += 2;
            }
            Part::Expression(range)
                if range.start == pos + 1
                    && single_brace(b'{')
                    && bytes.get(range.end) == Some(&b'}') =>
            {
                pos = range.end + 1;
                let inner = s.get(range).ok_or_else(|| invalid(span))?;
                out.push_str(&expression(inner, env, registry, span)?);
            }
            Part::Unmatched if parts.len() == 0 && single_brace(b'}') => {
                return Err(ParseError::new(
                    span,
                    format!("unmatched `}}` in interpolated string \"{s}\" (escape as `}}}}`)"),
                ));
            }
            Part::Unterminated if parts.len() == 0 && single_brace(b'{') => {
                return Err(ParseError::new(
                    span,
                    format!("unterminated `{{` interpolation in string \"{s}\""),
                ));
            }
            _ => return Err(invalid(span)),
        }
    }
    if pos != s.len() {
        return Err(invalid(span));
    }
    Ok(out)
}

fn reference(request: R<'_>) -> D {
    let name = match request {
        R::Scan(s) => return D::Parts(scan(s)),
        R::Render(v) => return D::Text(v.display_text()),
        R::Alias(V::Int(_) | V::Bool(_)) => return D::Incompatible,
        R::Alias(v) => v.display_text(),
        R::Name(template, args) => {
            let mut name = template.to_owned();
            for arg in args {
                name.push('_');
                name.push_str(&arg.display_text());
            }
            name
        }
    };
    if is_valid_ident(&name) {
        D::Text(name)
    } else {
        D::InvalidName(name)
    }
}

fn scan(s: &str) -> Vec<Part> {
    let bytes = s.as_bytes();
    let mut parts = Vec::new();
    let mut i = 0;
    while i < bytes.len() {
        let c = bytes[i];
        if !matches!(c, b'{' | b'}') {
            let start = i;
            while i < bytes.len() && !matches!(bytes[i], b'{' | b'}') {
                i += 1;
            }
            parts.push(Part::Literal(start..i));
        } else if bytes.get(i + 1) == Some(&c) {
            parts.push(Part::Escape(i));
            i += 2;
        } else if c == b'}' {
            parts.push(Part::Unmatched);
            break;
        } else {
            i += 1;
            let start = i;
            let mut depth = 1usize;
            while i < bytes.len() && depth > 0 {
                match bytes[i] {
                    b'{' => depth += 1,
                    b'}' => depth -= 1,
                    _ => {}
                }
                i += 1;
            }
            if depth != 0 {
                parts.push(Part::Unterminated);
                break;
            }
            parts.push(Part::Expression(start..i - 1));
        }
    }
    parts
}
