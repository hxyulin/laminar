//! Version 14 returns schedule events in source order. Keep the prefix on
//! failure so typed arguments and constant expressions are checked first.

use laminar_core::lang::parser::{ScheduleEvent as E, ScheduleRequest, ScheduleSyntax};

use super::{K, ParseError, Token, WordExecutable, invalid};

impl WordExecutable {
    /// Parse a tile or block schedule after its keyword. The caller applies
    /// the kernel attributes and resolves values against the original tokens.
    pub fn parse_schedule(
        &self,
        tokens: &[Token],
        request: ScheduleRequest,
    ) -> Result<ScheduleSyntax, ParseError> {
        let mode = match request {
            ScheduleRequest::Tile => 30,
            ScheduleRequest::Block => 31,
        };
        self.parse_fragment(tokens, mode, |body, pairs, issue, site| {
            let error = diagnostic(request, issue, site)?;
            let consumed = body.len();
            let mut events = Vec::with_capacity(pairs.len());
            for &[tag, offset] in pairs {
                let at = offset as usize;
                // Invalid arguments and empty expressions can start at the
                // diagnostic token. It is outside the consumed prefix.
                let kind = match body.get(at) {
                    Some(token) => &token.kind,
                    None if at == consumed && issue != 0 => &site.kind,
                    None => return Err(invalid("schedule event outside consumed tokens")),
                };
                let tile = request == ScheduleRequest::Tile;
                let name = matches!(kind, K::Ident(_));
                let next = body.get(at + 1).map(|t| &t.kind);
                let event = match tag {
                    1 if at == 0 && *kind == K::LBrace && events.is_empty() => E::Open,
                    2 if at + 1 == consumed && *kind == K::RBrace && issue == 0 => E::Close,
                    3 if name && next == Some(&K::Colon) => E::Field,
                    4 if tile && name && next == Some(&K::LParen) => E::Transform,
                    5 if tile && name && next == Some(&K::Eq) => E::Key,
                    6 if tile && *kind != K::RParen => E::Positional,
                    7 if name || matches!(kind, K::Int(_)) || (issue == 12 && at == consumed) => {
                        E::Value
                    }
                    8 if tile && (*kind == K::RParen || (issue == 6 && at == consumed)) => {
                        E::EndArgs
                    }
                    9 if *kind == K::RParen
                        || (tile && *kind == K::Gt)
                        || (!tile && *kind == K::RBracket) =>
                    {
                        E::EndValue
                    }
                    10 if tile && matches!(kind, K::LParen | K::Lt) => E::Triple,
                    10 if !tile && *kind == K::LBracket => E::Triple,
                    11 if !tile => E::Expr,
                    12 if !tile => E::EndExpr,
                    _ => return Err(invalid("invalid schedule event")),
                };
                if let Some(&(previous, index)) = events.last()
                    && (index > at
                        || (index == at
                            && !matches!(
                                (previous, event),
                                (E::Positional, E::Value)
                                    | (E::Expr, E::EndExpr)
                                    | (E::EndExpr, E::EndValue | E::Close)
                            )))
                {
                    return Err(invalid("misordered schedule events"));
                }
                events.push((event, at));
            }
            if (issue == 1 && !events.is_empty())
                || (issue != 1 && events.first() != Some(&(E::Open, 0)))
                || (issue == 0 && events.last() != Some(&(E::Close, consumed - 1)))
            {
                return Err(invalid("invalid schedule fragment boundaries"));
            }
            Ok(ScheduleSyntax {
                consumed,
                events,
                error,
            })
        })
        .map(|(syntax, _)| syntax)
    }
}

fn diagnostic(
    request: ScheduleRequest,
    issue: u32,
    site: &Token,
) -> Result<Option<ParseError>, ParseError> {
    let found = &site.kind;
    let expected = match issue {
        0 => return Ok(None),
        1 if *found != K::LBrace => K::LBrace.describe(),
        2 if !matches!(found, K::Ident(_) | K::RBrace) => match request {
            ScheduleRequest::Tile => "schedule field or transform".to_owned(),
            ScheduleRequest::Block => "schedule field".to_owned(),
        },
        3 if *found != K::Colon => K::Colon.describe(),
        4 if *found != K::RBrace => K::RBrace.describe(),
        5 if *found != K::LParen => K::LParen.describe(),
        6 if *found != K::RParen => K::RParen.describe(),
        7 if *found != K::Comma => K::Comma.describe(),
        8 if *found != K::Semi && request == ScheduleRequest::Tile => K::Semi.describe(),
        9 if *found != K::Lt && request == ScheduleRequest::Tile => K::Lt.describe(),
        10 if *found != K::Gt && request == ScheduleRequest::Tile => K::Gt.describe(),
        11 if *found != K::RBracket && request == ScheduleRequest::Block => K::RBracket.describe(),
        // The semantic reader supplies the specific argument or field name.
        12 if !matches!(found, K::Ident(_) | K::Int(_)) => "schedule value".to_owned(),
        _ => return Err(invalid("invalid schedule diagnostic")),
    };
    Ok(Some(ParseError::new(
        site.span,
        format!("expected {expected}, found {}", found.describe()),
    )))
}
