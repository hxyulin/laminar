//! Version 22 helper calls and body items. Name lookup and inlining stay in
//! the typed reader. A statement decision reports lookahead, not a cursor move.

use laminar_core::lang::parser::{
    BlockHelperEvent as E, BlockHelperRequest as R, BlockHelperSyntax,
};

use super::{K, ParseError, Token, WordExecutable, block_exprs, invalid};

impl WordExecutable {
    /// Parse a registered statement call or classify one item of its body.
    pub fn parse_block_helpers(
        &self,
        tokens: &[Token],
        request: R,
    ) -> Result<BlockHelperSyntax, ParseError> {
        let mode = match request {
            R::Call => 72,
            R::Value => 73,
            R::Void => 74,
        };
        self.parse_fragment(tokens, mode, |body, pairs, issue, site| {
            let error = diagnostic(issue, site)?;
            let events = block_exprs::embedded(
                body,
                pairs,
                issue,
                error.as_ref(),
                E::Expr,
                |tag, at| match (tag, body.get(at).map(|t| &t.kind)) {
                    (31, Some(K::Ident(_))) => Ok(E::Call),
                    (32, Some(K::Ident(_))) => Ok(E::Member),
                    (33, Some(K::LParen)) => Ok(E::Open),
                    (34, Some(K::RParen)) => Ok(E::Close),
                    (35, Some(K::Semi)) => Ok(E::Semi),
                    (36, Some(K::Ident(name))) if name == "return" => Ok(E::Return),
                    (37, Some(K::RBrace)) => Ok(E::End),
                    (38, Some(_)) => Ok(E::Statement),
                    _ => Err(invalid("invalid helper event")),
                },
            )?;
            let valid = match (request, events.as_slice()) {
                (_, []) => issue == 21 && body.is_empty(),
                (R::Call, [(E::Call, 0), rest @ ..]) => valid_call(body, rest, issue),
                (R::Call, _) => false,
                (_, [(E::Statement, 0)]) => issue == 0,
                (_, [(E::Return, 0), (E::Semi, 1)]) => issue == 0 && body.len() == 2,
                (_, [(E::Return, 0), (E::Expr(expr), 1), rest @ ..]) => {
                    valid_end(rest, body.len(), 1 + expr.consumed, E::Semi, issue, 25)
                }
                (R::Value, [(E::Expr(expr), 0), rest @ ..]) => {
                    valid_end(rest, body.len(), expr.consumed, E::End, issue, 26)
                }
                _ => false,
            };
            if !valid {
                return Err(invalid("inconsistent helper events"));
            }
            Ok(BlockHelperSyntax {
                consumed: body.len(),
                events,
                error,
            })
        })
        .map(|(syntax, _)| syntax)
    }
}

fn valid_end(rest: &[(E, usize)], len: usize, at: usize, end: E, issue: u32, missing: u32) -> bool {
    if issue == 0 {
        rest == [(end, at)] && at + 1 == len
    } else {
        rest.is_empty() && at == len && ((1..=12).contains(&issue) || issue == missing)
    }
}

fn valid_call(body: &[Token], mut rest: &[(E, usize)], issue: u32) -> bool {
    let mut i = 1;
    if body.get(1).is_some_and(|t| t.kind == K::Colon) {
        if body.get(2).is_none_or(|t| t.kind != K::Colon) {
            return false;
        }
        if issue == 22 {
            return rest.is_empty() && body.len() == 3;
        }
        let [(E::Member, 3), tail @ ..] = rest else {
            return false;
        };
        i = 4;
        rest = tail;
    }
    if issue == 23 {
        return rest.is_empty() && body.len() == i;
    }
    let [(E::Open, open), tail @ ..] = rest else {
        return false;
    };
    if *open != i {
        return false;
    }
    i += 1;
    let mut args = tail;
    while let [(E::Expr(expr), at), tail @ ..] = args {
        if *at != i {
            return false;
        }
        i += expr.consumed;
        args = tail;
        if i == body.len() {
            return args.is_empty() && (issue == 24 || (1..=12).contains(&issue));
        }
        if body[i].kind != K::Comma {
            break;
        }
        i += 1;
    }
    // Without a semicolon, resolve the arguments before restoring the cursor.
    issue == 0
        && ((args == [(E::Close, i)] && body.len() == i + 1)
            || (args == [(E::Close, i), (E::Semi, i + 1)] && body.len() == i + 2))
}

fn diagnostic(issue: u32, site: &Token) -> Result<Option<ParseError>, ParseError> {
    let expected = match issue {
        0..=12 => return block_exprs::diagnostic(issue, site),
        21 => "helper".to_owned(),
        22 => "helper name".to_owned(),
        23 => K::LParen.describe(),
        24 => K::RParen.describe(),
        25 => K::Semi.describe(),
        26 => K::RBrace.describe(),
        _ => return Err(invalid("unknown helper diagnostic")),
    };
    Ok(Some(ParseError::new(
        site.span,
        format!("expected {expected}, found {}", site.kind.describe()),
    )))
}
