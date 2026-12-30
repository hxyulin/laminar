//! Version 20 explicit tile and matrix statements. Scoped bodies remain
//! separate requests so their bindings and diagnostics stay in source order.

use laminar_core::lang::parser::{BlockTileEvent as E, BlockTileRequest as R, BlockTileSyntax};

use super::{K, ParseError, Token, WordExecutable, block_exprs, invalid};

impl WordExecutable {
    /// Parse through the semicolon or the opening brace of a fast or fallback body.
    pub fn parse_block_tiles(
        &self,
        tokens: &[Token],
        request: R,
    ) -> Result<BlockTileSyntax, ParseError> {
        let mode = match request {
            R::CopyTile => 60,
            R::FragZero => 61,
            R::MmaAccum => 62,
            R::FragStore => 63,
            R::MmaTile => 64,
            R::MmaClause => 65,
        };
        self.parse_fragment(tokens, mode, |body, pairs, issue, site| {
            let error = diagnostic(issue, site)?;
            let events =
                block_exprs::embedded(body, pairs, issue, error.as_ref(), E::Expr, |tag, at| {
                    marker(body, request, tag, at, issue)
                })?;
            let valid_start = match request {
                R::MmaClause => matches!(
                    events.first(),
                    Some((E::DirectDst | E::Dynamic | E::Label | E::Fast | E::Guard, 0))
                ),
                _ => events.first() == Some(&(E::Head, 0)),
            };
            if issue == 21 {
                if !events.is_empty() || !body.is_empty() {
                    return Err(invalid("tile head failure after statement start"));
                }
            } else if !valid_start {
                return Err(invalid("missing tile statement head"));
            }
            if (issue == 0) != matches!(events.last(), Some((E::Semi | E::Open, _))) {
                return Err(invalid("inconsistent tile statement end"));
            }
            Ok(BlockTileSyntax {
                consumed: body.len(),
                events,
                error,
            })
        })
        .map(|(syntax, _)| syntax)
    }
}

fn marker(body: &[Token], request: R, tag: u32, at: usize, issue: u32) -> Result<E, ParseError> {
    let matrix = matches!(request, R::MmaTile | R::MmaClause);
    let options = matches!(request, R::CopyTile | R::MmaAccum | R::FragStore);
    let boolean = matrix || request == R::MmaAccum;
    let Some(token) = body.get(at) else {
        // A missing operand still has a marker. The typed reader supplies
        // the exact diagnostic for its position in the instruction.
        return match (tag, issue) {
            (32, 33) => Ok(E::Ident),
            (33, 34) if request != R::MmaClause => Ok(E::Constant),
            (34, 35) if boolean => Ok(E::Bool),
            (35, 36) if options => Ok(E::Option),
            _ => Err(invalid("tile event outside statement")),
        };
    };
    Ok(match (tag, &token.kind) {
        (31, K::Ident(s))
            if at == 0
                && matches!(
                    (request, s.as_str()),
                    (R::CopyTile, "copy_tile")
                        | (R::FragZero, "frag_zero")
                        | (R::MmaAccum, "mma_accum")
                        | (R::FragStore, "frag_store")
                        | (R::MmaTile, "mma_tile")
                ) =>
        {
            E::Head
        }
        (32, K::Ident(_)) => E::Ident,
        (33, K::Int(_) | K::LParen) if request != R::MmaClause => E::Constant,
        (34, K::Ident(s)) if boolean && matches!(s.as_str(), "true" | "false") => E::Bool,
        (35, K::Ident(_)) if options => E::Option,
        (36, K::Ident(s)) if matrix && s == "label" => E::Label,
        (37, K::Ident(s)) if matrix && s == "direct_dst" => E::DirectDst,
        (38, K::Ident(s)) if matrix && s == "dynamic" => E::Dynamic,
        (39, K::Ident(s)) if matrix && s == "fast" => E::Fast,
        (40, K::Ident(s)) if (matrix || request == R::FragStore) && s == "guard" => E::Guard,
        (41, K::LBrace) if (matrix || request == R::FragStore) && at + 1 == body.len() => E::Open,
        (42, K::Semi) if at + 1 == body.len() => E::Semi,
        _ => return Err(invalid("invalid tile statement event")),
    })
}

fn diagnostic(issue: u32, site: &Token) -> Result<Option<ParseError>, ParseError> {
    let expected = match issue {
        0..=12 => return block_exprs::diagnostic(issue, site),
        21 => "tile statement".to_owned(),
        22 => K::Lt.describe(),
        23 => K::Gt.describe(),
        24 => K::Comma.describe(),
        25 => K::Colon.describe(),
        26 => "`frag`".to_owned(),
        27 => K::LParen.describe(),
        28 => K::RParen.describe(),
        29 => K::Eq.describe(),
        30 => "`else`".to_owned(),
        31 => K::LBrace.describe(),
        32 => K::Semi.describe(),
        33 => "tile operand".to_owned(),
        34 => "tile dimension".to_owned(),
        35 => "boolean".to_owned(),
        36 => "tile option".to_owned(),
        37 => "tile option value".to_owned(),
        38 => "mma label".to_owned(),
        _ => return Err(invalid("unknown tile statement diagnostic")),
    };
    Ok(Some(ParseError::new(
        site.span,
        format!("expected {expected}, found {}", site.kind.describe()),
    )))
}
