//! Version 28 handles text interpolation, value spelling and export names.
//! Scan offsets refer to the original UTF-8 bytes after the request header.

use laminar_core::lang::{
    ComptimeValue as V,
    parser::{TextDecision as D, TextPart, TextRequest as R},
};

use super::{ParseError, WordExecutable, invalid, values};

impl WordExecutable {
    /// Scan a literal or format values and identifiers using the selected parser.
    pub fn plan_text(&self, request: R<'_>) -> Result<D, ParseError> {
        let mut input = vec![255, 81];
        match request {
            R::Scan(source) => {
                input.push(0);
                input.extend_from_slice(source.as_bytes());
            }
            R::Render(value) | R::Alias(value) => {
                input.push(if matches!(request, R::Render(_)) {
                    1
                } else {
                    3
                });
                values::tagged(&mut input, value)?;
            }
            R::Name(template, args) => {
                input.push(2);
                values::tagged(&mut input, &V::Str(template.to_owned()))?;
                for value in args {
                    values::tagged(&mut input, value)?;
                }
            }
        }
        match (request, self.run_parser(&input)?.as_slice()) {
            (R::Scan(source), [28, 0, words @ ..]) => parts(source, words),
            (R::Alias(V::Int(_) | V::Bool(_)), [28, 3]) => Ok(D::Incompatible),
            (R::Alias(V::Int(_) | V::Bool(_)), _) => {
                Err(invalid("expected a non-text alias error"))
            }
            (R::Render(_) | R::Name(..) | R::Alias(_), [28, 1, bytes @ ..]) => {
                Ok(D::Text(values::text(bytes)?))
            }
            (R::Name(..) | R::Alias(_), [28, 2, bytes @ ..]) => {
                Ok(D::InvalidName(values::text(bytes)?))
            }
            _ => Err(invalid("unexpected interpolation or export reply")),
        }
    }
}

// Escape and error parts store only their position or kind in the typed plan.
// Check their end offsets here before discarding them. The core reader checks
// source coverage and delimiter order for all planners.
fn parts(source: &str, words: &[u32]) -> Result<D, ParseError> {
    let (records, tail) = words.as_chunks::<3>();
    if !tail.is_empty() {
        return Err(invalid("incomplete interpolation record"));
    }
    let mut parts = Vec::with_capacity(records.len());
    let mut next = 0;
    for &[kind, start, end] in records {
        let range = start as usize..end as usize;
        let Some(slice) = source.get(range.clone()) else {
            return Err(invalid("invalid interpolation byte range"));
        };
        parts.push(match kind {
            0 if !slice.is_empty() => TextPart::Literal(range),
            1 if matches!(slice, "{{" | "}}") => TextPart::Escape(range.start),
            2 => TextPart::Expression(range),
            3 if range.start == next && slice == "}" => TextPart::Unmatched,
            4 if range.start == next && slice.starts_with('{') && range.end == source.len() => {
                TextPart::Unterminated
            }
            _ => return Err(invalid("invalid interpolation record")),
        });
        next = end as usize + usize::from(kind == 2);
    }
    Ok(D::Parts(parts))
}
