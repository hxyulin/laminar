//! Version 21 shorthand for typed tiles and views. Dimensions are compile-time
//! operands. View extents, strides and offsets carry block expression trees.

use laminar_core::lang::parser::{BlockViewEvent as E, BlockViewRequest as R, BlockViewSyntax};

use super::{K, ParseError, Token, WordExecutable, block_exprs, invalid};

impl WordExecutable {
    /// Parse one tile type, view constructor or shorthand call through its semicolon.
    pub fn parse_block_views(
        &self,
        tokens: &[Token],
        request: R,
    ) -> Result<BlockViewSyntax, ParseError> {
        let (mode, head) = match request {
            R::SharedTile => (66, "SharedTile"),
            R::TileView => (67, "TileView"),
            R::CopyTile => (68, "copy_tile"),
            R::MmaAccum => (69, "mma_accum"),
            R::FragStore => (70, "frag_store"),
            R::FragZero => (71, "frag_zero"),
        };
        self.parse_fragment(tokens, mode, |body, pairs, issue, site| {
            let error = diagnostic(issue, site)?;
            let events =
                block_exprs::embedded(body, pairs, issue, error.as_ref(), E::Expr, |tag, at| {
                    marker(body, request, head, tag, at, issue)
                })?;
            if issue == 21 {
                if !events.is_empty() || !body.is_empty() {
                    return Err(invalid("view head failure after statement start"));
                }
            } else if events.first() != Some(&(E::Head, 0)) {
                return Err(invalid("missing tile view head"));
            }
            if (issue == 0) != matches!(events.last(), Some((E::Semi, _))) {
                return Err(invalid("inconsistent tile view end"));
            }
            if !matches!(request, R::TileView | R::CopyTile | R::FragStore)
                && events.iter().any(|(event, _)| matches!(event, E::Expr(_)))
            {
                return Err(invalid("unexpected tile view expression"));
            }
            Ok(BlockViewSyntax {
                consumed: body.len(),
                events,
                error,
            })
        })
        .map(|(syntax, _)| syntax)
    }
}

fn marker(
    body: &[Token],
    request: R,
    head: &str,
    tag: u32,
    at: usize,
    issue: u32,
) -> Result<E, ParseError> {
    let subtile = matches!(request, R::CopyTile | R::FragStore);
    let dimension = request == R::SharedTile || subtile;
    let named = request != R::FragZero;
    let Some(token) = body.get(at) else {
        // A failed operand keeps its marker so the typed reader can identify
        // the missing argument and preserve any earlier semantic error.
        return match (tag, issue) {
            (32, 32) if named => Ok(E::Ident),
            (33, 33) if dimension => Ok(E::Constant),
            (34, 34) if named => Ok(E::Option),
            (35, 36) if subtile => Ok(E::Subtile),
            _ => Err(invalid("view event outside statement")),
        };
    };
    Ok(match (tag, &token.kind) {
        (31, K::Ident(s)) if at == 0 && s == head => E::Head,
        (32, K::Ident(_)) if named => E::Ident,
        (33, K::Int(_) | K::LParen | K::Ident(_) | K::Minus | K::Bang | K::String(_))
            if dimension =>
        {
            E::Constant
        }
        (34, K::Ident(_)) if named => E::Option,
        (35, K::Ident(_)) if subtile => E::Subtile,
        (36, K::Ident(s)) if request == R::SharedTile && s == "align" => E::Align,
        (37, K::Ident(s)) if request == R::SharedTile && s == "offset" => E::Offset,
        (38, K::Semi) if at + 1 == body.len() => E::Semi,
        _ => return Err(invalid("invalid tile view event")),
    })
}

fn diagnostic(issue: u32, site: &Token) -> Result<Option<ParseError>, ParseError> {
    let expected = match issue {
        0..=12 => return block_exprs::diagnostic(issue, site),
        21 => "tile view statement".to_owned(),
        22 => K::Lt.describe(),
        23 => K::Gt.describe(),
        24 => K::Comma.describe(),
        25 => K::Colon.describe(),
        26 => K::LParen.describe(),
        27 => K::RParen.describe(),
        28 => K::Eq.describe(),
        29 => K::Dot.describe(),
        30 => "`subtile`".to_owned(),
        31 => K::Semi.describe(),
        32 => "tile operand".to_owned(),
        33 => "compile-time integer".to_owned(),
        34 => "tile option".to_owned(),
        35 => "tile option value".to_owned(),
        36 => "TileView variable name".to_owned(),
        _ => return Err(invalid("unknown tile view diagnostic")),
    };
    Ok(Some(ParseError::new(
        site.span,
        format!("expected {expected}, found {}", site.kind.describe()),
    )))
}
