//! Version 19 block memory statements. The saved parser locates the operands
//! and options. The typed reader resolves them in source order.

use laminar_core::lang::parser::{
    BlockMemoryEvent as E, BlockMemoryRequest as R, BlockMemorySyntax,
};

use super::{K, ParseError, Token, WordExecutable, block_exprs, invalid};

impl WordExecutable {
    /// Parse one assignment, store, atomic operation or asynchronous copy
    /// starting at its head and ending immediately after the semicolon.
    pub fn parse_block_memory(
        &self,
        tokens: &[Token],
        request: R,
    ) -> Result<BlockMemorySyntax, ParseError> {
        let mode = match request {
            R::Assign => 54,
            R::IndexedStore => 55,
            R::AtomicAdd => 56,
            R::Store => 57,
            R::VecStore => 58,
            R::AsyncCopy => 59,
        };
        self.parse_fragment(tokens, mode, |body, pairs, issue, site| {
            let error = diagnostic(request, issue, site, pairs)?;
            let events =
                block_exprs::embedded(body, pairs, issue, error.as_ref(), E::Expr, |tag, at| {
                    marker(body, request, tag, at, issue)
                })?;
            if issue != 21 && events.first() != Some(&(E::Head, 0)) {
                return Err(invalid("missing memory statement head"));
            }
            if (issue == 0) != matches!(events.last(), Some((E::Semi, _))) {
                return Err(invalid("inconsistent memory statement end"));
            }
            Ok(BlockMemorySyntax {
                consumed: body.len(),
                events,
                error,
            })
        })
        .map(|(syntax, _)| syntax)
    }
}

fn marker(body: &[Token], request: R, tag: u32, at: usize, issue: u32) -> Result<E, ParseError> {
    // The byte-count marker precedes evaluation, including a missing operand.
    if tag == 35 && request == R::AsyncCopy && (at < body.len() || issue == 37) {
        return Ok(E::Bytes);
    }
    let Some(token) = body.get(at) else {
        return Err(invalid("memory event outside statement"));
    };
    Ok(match (tag, &token.kind) {
        (31, K::Ident(s))
            if at == 0
                && match request {
                    R::Assign | R::IndexedStore => true,
                    R::AtomicAdd => s == "atomic_add",
                    R::Store => s == "store",
                    R::VecStore => s == "vec_store",
                    R::AsyncCopy => s == "async_copy",
                } =>
        {
            E::Head
        }
        (32, K::Ident(_)) if matches!(request, R::Store | R::VecStore) => E::Type,
        (33, K::Ident(_)) if matches!(request, R::Store | R::AtomicAdd) => E::Space,
        (34, K::Ident(_)) if !matches!(request, R::Assign | R::IndexedStore) => E::Buffer,
        (36, K::Ident(_)) if matches!(request, R::Store | R::VecStore | R::AsyncCopy) => E::Option,
        (37, K::Ident(_)) if request == R::AtomicAdd => E::Dest,
        (38, K::Semi) if at + 1 == body.len() => E::Semi,
        _ => return Err(invalid("invalid memory statement event")),
    })
}

fn diagnostic(
    request: R,
    issue: u32,
    site: &Token,
    pairs: &[[u32; 2]],
) -> Result<Option<ParseError>, ParseError> {
    let expected = match issue {
        0..=12 => return block_exprs::diagnostic(issue, site),
        21 => "memory statement".to_owned(),
        22 => K::Lt.describe(),
        23 if request == R::VecStore => "vector type (e.g. `u32x4`, `f32x4`)".to_owned(),
        23 => "store element type".to_owned(),
        24 => K::Gt.describe(),
        25 => K::LParen.describe(),
        26 if request == R::AtomicAdd => "atomic memory space (`shared` or `global`)".to_owned(),
        26 => "memory space".to_owned(),
        27 => K::Comma.describe(),
        28 => match request {
            R::AtomicAdd => "atomic target buffer",
            R::Store => "store target buffer",
            R::VecStore => "vec_store target buffer",
            R::AsyncCopy if pairs.iter().any(|p| p[0] == 34) => "async_copy source global buffer",
            R::AsyncCopy => "async_copy destination shared buffer",
            _ => return Err(invalid("unexpected memory buffer diagnostic")),
        }
        .to_owned(),
        29 => K::LBracket.describe(),
        30 => K::RBracket.describe(),
        31 => K::Eq.describe(),
        32 => K::RParen.describe(),
        33 if request == R::Store => "store option (`scope` or `align`)".to_owned(),
        33 => "vector option (`align` or `label`)".to_owned(),
        // The corresponding markers cause the typed reader to diagnose the
        // actual option or constant before reaching this fallback.
        34 => "memory option value".to_owned(),
        35 => "atomic destination variable".to_owned(),
        36 => K::Semi.describe(),
        37 => "async_copy byte count".to_owned(),
        _ => return Err(invalid("unknown memory statement diagnostic")),
    };
    Ok(Some(ParseError::new(
        site.span,
        format!("expected {expected}, found {}", site.kind.describe()),
    )))
}
