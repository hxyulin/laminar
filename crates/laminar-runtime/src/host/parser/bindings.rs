//! Decode version 16 block bindings. A declaration can fail after an earlier
//! type error or duplicate shared name, so keep the parsed event prefix.

use laminar_core::lang::parser::{
    BlockBindingEvent as E, BlockBindingRequest as R, BlockBindingSyntax,
};

use super::{K, ParseError, Token, WordExecutable, invalid};

impl WordExecutable {
    /// Read a variable header, local array, shared array or shared tile prefix.
    pub fn parse_block_binding(
        &self,
        tokens: &[Token],
        request: R,
    ) -> Result<BlockBindingSyntax, ParseError> {
        let (mode, first, keyword) = match request {
            R::Let => (42, E::Let, "let"),
            R::Local => (43, E::Local, "local"),
            R::Shared => (44, E::Shared, "shared"),
        };
        self.parse_fragment(tokens, mode, |body, pairs, issue, site| {
            let consumed = body.len();
            let mut events = Vec::with_capacity(pairs.len());
            for &[tag, offset] in pairs {
                let at = offset as usize;
                let kind = match body.get(at) {
                    Some(t) => &t.kind,
                    None if issue != 0 && at == consumed => &site.kind,
                    None => return Err(invalid("block binding event outside consumed tokens")),
                };
                let event = match (tag, kind) {
                    (1..=3, K::Ident(name))
                        if at == 0 && tag == first as u32 && name == keyword =>
                    {
                        first
                    }
                    (4, K::Ident(name)) if request == R::Let && at == 1 && name == "mut" => E::Mut,
                    (5, K::Ident(_))
                        if at == 1 + usize::from(events.last() == Some(&(E::Mut, 1))) =>
                    {
                        E::Name
                    }
                    (6, K::Ident(_)) if request == R::Let => E::Type,
                    (7, K::LBracket) => E::Array,
                    (8, K::Ident(s))
                        if request == R::Let
                            && (s == "frag" || s == "Frag")
                            && body.get(at + 1).is_some_and(|t| t.kind == K::Lt) =>
                    {
                        E::Frag
                    }
                    (9, K::Ident(_)) => E::Element,
                    (10, _) => E::Length,
                    (11, _) if request == R::Let => E::Rows,
                    (12, _) if request == R::Let => E::Cols,
                    (13, K::RBracket) => E::EndArray,
                    (14, K::Gt) if request == R::Let => E::EndFrag,
                    (15, K::Ident(s)) if request == R::Shared && s == "align" => E::Align,
                    (16, K::Ident(s)) if request == R::Shared && s == "offset" => E::Offset,
                    (17, _) if request == R::Shared => E::Integer,
                    (18, K::Eq) if request == R::Shared => E::Init,
                    (19, K::Int(_) | K::Float(_) | K::Minus) if request == R::Shared => E::Value,
                    (20, K::RBracket) if request == R::Shared => E::EndInit,
                    (21, K::Eq) if request == R::Let => E::Eq,
                    (22, K::Semi) if request != R::Let => E::Semi,
                    (23, K::Ident(s)) if request == R::Shared && at == 3 && s == "SharedTile" => {
                        E::SharedTile
                    }
                    _ => return Err(invalid("invalid block binding event")),
                };
                // Empty expressions still reach the evaluator for diagnostics.
                if let Some(&(previous, index)) = events.last()
                    && (index > at
                        || (index == at
                            && !matches!(
                                (previous, event),
                                (E::Length, E::EndArray)
                                    | (E::Cols, E::EndFrag)
                                    | (E::Integer, E::Align | E::Offset | E::Init | E::Semi)
                            )))
                {
                    return Err(invalid("misordered block binding events"));
                }
                events.push((event, at));
            }
            let terminal = match request {
                R::Let => E::Eq,
                R::Shared if events.last().is_some_and(|e| e.0 == E::SharedTile) => E::SharedTile,
                R::Shared | R::Local => E::Semi,
            };
            if (issue == 1 && (!events.is_empty() || consumed != 0))
                || (issue != 1 && events.first() != Some(&(first, 0)))
                || (issue == 0
                    && (events.last() != Some(&(terminal, consumed - 1))
                        || !events.iter().any(|&(e, _)| e == E::Name)))
            {
                return Err(invalid("invalid block binding boundaries"));
            }
            let last = events.last().map(|&(e, _)| e);
            let error = diagnostic(request, keyword, last, issue, site)?;
            Ok(BlockBindingSyntax {
                consumed,
                events,
                error,
            })
        })
        .map(|(syntax, _)| syntax)
    }
}

fn diagnostic(
    request: R,
    keyword: &str,
    last: Option<E>,
    issue: u32,
    site: &Token,
) -> Result<Option<ParseError>, ParseError> {
    let found = &site.kind;
    let expected = match issue {
        0 => return Ok(None),
        1 if !matches!(found, K::Ident(s) if s == keyword) => format!("`{keyword}`"),
        2 if !matches!(found, K::Ident(_)) => match request {
            R::Let => "variable name",
            R::Local => "local array name",
            R::Shared => "shared allocation name",
        }
        .to_owned(),
        3 if request != R::Let && *found != K::Colon => K::Colon.describe(),
        4 if request == R::Let && !matches!(found, K::Ident(_) | K::LBracket) => {
            "variable type".to_owned()
        }
        5 if request != R::Let && *found != K::LBracket => K::LBracket.describe(),
        6 if !matches!(found, K::Ident(_)) => match request {
            R::Let if last == Some(E::Frag) => "fragment element type",
            R::Let => "array element type",
            R::Local => "local array element type",
            R::Shared => "shared element type",
        }
        .to_owned(),
        7 if *found != K::Semi => K::Semi.describe(),
        9 if *found != K::RBracket => K::RBracket.describe(),
        10 if request == R::Let && *found != K::Eq => K::Eq.describe(),
        11 if request == R::Let && *found != K::Comma => K::Comma.describe(),
        12 if request == R::Let && *found != K::Gt => K::Gt.describe(),
        15 if request == R::Shared && !matches!(found, K::Int(_) | K::Float(_)) => {
            "shared initializer element".to_owned()
        }
        _ => return Err(invalid("invalid block binding diagnostic")),
    };
    Ok(Some(ParseError::new(
        site.span,
        format!("expected {expected}, found {}", found.describe()),
    )))
}
