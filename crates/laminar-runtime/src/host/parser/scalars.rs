//! Version 12 delegates scalar statement and expression syntax to Laminar.
//! Keep the event prefix on a syntax error so an earlier semantic error wins.

use laminar_core::lang::parser::{ScalarEvent as E, ScalarRequest, ScalarSyntax};

use super::{
    INITIAL_WINDOW, K, ParseError, Span, Token, V2Registry, WordExecutable, before_eof,
    encode_with_registry, invalid,
};

impl WordExecutable {
    /// Read a map, reduction, or inline function body. A source diagnostic is
    /// part of the syntax result. Invalid protocol replies are terminal.
    pub fn parse_scalar(
        &self,
        tokens: &[Token],
        request: ScalarRequest,
        registry: &V2Registry,
    ) -> Result<ScalarSyntax, ParseError> {
        let body = before_eof(tokens)?;
        let mode = match request {
            ScalarRequest::Map => 24,
            ScalarRequest::ReduceRows => 25,
            ScalarRequest::ValueBody => 26,
            ScalarRequest::VoidBody => 27,
        };
        // Helpers arrive in isolation. Their tail-expression scan can look
        // all the way to the closing brace before consuming a single token.
        let mut limit = if mode >= 26 {
            body.len()
        } else {
            body.len().min(INITIAL_WINDOW)
        };
        loop {
            let input = encode_with_registry(&[255, mode], &body[..limit], Some(registry))?;
            let reply = self.run_parser(&input)?;
            let [12, position, issue, site, payload @ ..] = reply.as_slice() else {
                return Err(invalid("invalid scalar header"));
            };
            let consumed = *position as usize;
            let (pairs, tail) = payload.as_chunks::<2>();
            let valid_site = match *issue {
                0 => *site == 0 && consumed > 0,
                22 => site < position,
                1..=28 => site == position,
                _ => false,
            };
            if !valid_site || !tail.is_empty() || consumed > limit {
                return Err(invalid(
                    "invalid scalar length, diagnostic or truncated event",
                ));
            }
            // A helper named like a keyword can be tried as a call first.
            // Its arguments can extend past the keyword's first syntax error.
            let mut examined = consumed;
            if *issue != 0 {
                for &[tag, at] in pairs {
                    if tag == 36 {
                        examined = examined.max((at as usize).saturating_add(1));
                    }
                }
            }
            if examined > limit {
                return Err(invalid("scalar call outside token window"));
            }
            // A qualified statement call can need four tokens of lookahead.
            if limit < body.len() && limit - examined <= 4 {
                limit = body.len().min(limit.saturating_mul(2));
                continue;
            }
            let error = diagnostic(tokens, request, consumed, *issue, *site as usize, registry)?;
            let mut events = Vec::with_capacity(pairs.len());
            for &[tag, index] in pairs {
                let at = index as usize;
                // Tail can be emitted just before its expression fails.
                if at >= examined && !(tag == 19 && error.is_some() && at == consumed) {
                    return Err(invalid("scalar event outside consumed tokens"));
                }
                let end = examined.max(at + 1);
                events.push((event(tag, &tokens[..end], at, registry)?, at));
            }
            if error.is_none() {
                let first = if mode >= 26 { E::Open } else { E::Axis };
                if events.first() != Some(&(first, 0))
                    || events.last() != Some(&(E::Close, consumed - 1))
                {
                    return Err(invalid("invalid scalar fragment boundaries"));
                }
            }
            return Ok(ScalarSyntax {
                consumed,
                events,
                error,
            });
        }
    }
}

pub(super) fn suffix(previous: &Token, name: &str, span: Span) -> bool {
    matches!(previous.kind, K::Int(_))
        && previous.span.line == span.line
        && matches!(
            name,
            "u" | "u32" | "u64" | "u16" | "u8" | "i" | "i32" | "i64" | "i16" | "i8"
        )
}

pub(super) fn shift(tokens: &[Token]) -> bool {
    matches!(tokens, [left, right, ..] if matches!(left.kind, K::Lt | K::Gt)
        && left.kind == right.kind && left.span.line == right.span.line
        && left.span.col.checked_add(1) == Some(right.span.col))
}

fn kind(tokens: &[Token], index: usize) -> &K {
    tokens.get(index).map_or(&K::Eof, |token| &token.kind)
}

fn member(tokens: &[Token]) -> Option<&str> {
    match (kind(tokens, 1), kind(tokens, 2), kind(tokens, 3)) {
        (K::Colon, K::Colon, K::Ident(name)) => Some(name),
        _ => None,
    }
}

pub(super) fn registered(tokens: &[Token], registry: &V2Registry) -> bool {
    let K::Ident(name) = kind(tokens, 0) else {
        return false;
    };
    if kind(tokens, 1) == &K::LParen {
        return registry.lookup_fn(name).is_some();
    }
    member(tokens).is_some_and(|method| {
        kind(tokens, 4) == &K::LParen && registry.lookup_fn(&format!("{name}::{method}")).is_some()
    })
}

fn expression_start(kind: &K) -> bool {
    matches!(
        kind,
        K::Ident(_) | K::Int(_) | K::Float(_) | K::LParen | K::Minus | K::Bang
    )
}

fn binary(kind: &K) -> bool {
    matches!(
        kind,
        K::OrOr
            | K::AndAnd
            | K::EqEq
            | K::BangEq
            | K::Lt
            | K::Le
            | K::Gt
            | K::Ge
            | K::Pipe
            | K::Caret
            | K::Amp
            | K::Plus
            | K::Minus
            | K::Star
            | K::Slash
            | K::Percent
    )
}

fn event(tag: u32, tokens: &[Token], at: usize, registry: &V2Registry) -> Result<E, ParseError> {
    let rest = &tokens[at..];
    let current = kind(rest, 0);
    let next = kind(rest, 1);
    let previous = at.checked_sub(1).map(|index| &tokens[index].kind);
    let is = |word: &str| matches!(current, K::Ident(name) if name == word);
    let after = |word: &str| matches!(previous, Some(K::Ident(name)) if name == word);
    let ident = matches!(current, K::Ident(_));
    let name = ident && !is("true") && !is("false") && !is("if");
    let pair = |word: &str, separator: &K| {
        at >= 2
            && matches!(&tokens[at - 2].kind, K::Ident(s) if s == word)
            && previous == Some(separator)
    };
    Ok(match tag {
        1 if ident && (at == 0 || previous == Some(&K::Comma)) => E::Axis,
        2 if expression_start(current)
            && at >= 3
            && tokens[at - 3].kind == K::Int(0)
            && tokens[at - 2].kind == K::Dot
            && previous == Some(&K::Dot) =>
        {
            E::Bound
        }
        3 if *current == K::LBrace => E::Open,
        4 if *current == K::RBrace => E::Close,
        5 if ident && after("let") => E::Let,
        6 if ident
            && after("mut")
            && at >= 2
            && matches!(&tokens[at - 2].kind, K::Ident(s) if s == "let") =>
        {
            E::LetMut
        }
        7 if ident && *next == K::Eq => E::Assign,
        8 if ident && *next == K::LBracket => E::Store,
        9 if ident && pair("atomic_add", &K::LParen) => E::Atomic,
        10 if ident && after("for") => E::For,
        11 if is("once") => E::Once,
        12 if is("if") => E::If,
        13 if is("else") => E::Else,
        14 if is("if") => E::EndIf,
        15 if registered(rest, registry) => E::StatementCall,
        16 if *current == K::RParen => E::EndStatementCall,
        17 if *current == K::Semi => E::Semi,
        18 if is("return") => E::Return,
        19 if expression_start(current) => E::Tail,
        20 if matches!(current, K::Int(_)) => E::Int,
        21 if matches!(current, K::Float(_)) => E::Float,
        22 if *current == K::Minus && matches!(next, K::Float(_)) => E::NegativeFloat,
        23 if is("true") || is("false") => E::Bool,
        24 if name && !matches!(next, K::LParen | K::LBracket) && member(rest).is_none() => {
            E::Variable
        }
        25 if name && *next == K::LBracket => E::Load,
        26 if *current == K::RBracket => E::Index1,
        27 if *current == K::RBracket => E::Index2,
        28 if *current == K::Bang || *current == K::Minus && !matches!(next, K::Float(_)) => {
            E::Unary
        }
        29 if binary(current) && !shift(rest) => E::Binary,
        30 if shift(rest) => E::Shift,
        31 if is("if") => E::Select,
        32 if name
            && (*next == K::LParen && !is("round_to")
                || member(rest).is_some() && *kind(rest, 4) == K::LParen) =>
        {
            E::Call
        }
        33 if *current == K::RParen => E::EndCall,
        34 if name && member(rest).is_some() && *kind(rest, 4) != K::LParen => E::Assoc,
        35 if (is("bf16") || is("f16")) && pair("round_to", &K::LParen) && *next == K::Comma => {
            E::Round
        }
        36 if *current == K::RParen && *next != K::Semi => E::RewindCall,
        _ => return Err(invalid("unknown or inconsistent scalar event")),
    })
}

fn diagnostic(
    tokens: &[Token],
    request: ScalarRequest,
    consumed: usize,
    issue: u32,
    site: usize,
    registry: &V2Registry,
) -> Result<Option<ParseError>, ParseError> {
    let token = &tokens[site];
    let found = &token.kind;
    let ident = matches!(found, K::Ident(_));
    let expected = |what: &str| format!("expected {what}, found {}", found.describe());
    let message = match issue {
        0 => return Ok(None),
        1 if request == ScalarRequest::Map && site == 0 && !ident => expected("map index variable"),
        2 if request == ScalarRequest::ReduceRows && site == 0 && !ident => {
            expected("reduce_rows axis variable")
        }
        3 if request == ScalarRequest::ReduceRows && !ident => {
            expected("reduce_rows second axis variable")
        }
        4 if request == ScalarRequest::ReduceRows && !ident => {
            expected("reduce_rows column variable")
        }
        5 if !matches!(found, K::Ident(name) if name == "in") => expected("`in`"),
        6 if *found != K::Int(0) => format!(
            "range start must be `0` in `0..bound`, found {}",
            found.describe()
        ),
        7 if *found != K::Dot => expected("`.`"),
        8 if *found != K::Comma => expected("`,`"),
        9 if *found != K::LBrace => expected("`{`"),
        10 if *found != K::RBrace => expected("`}`"),
        11 if !ident => expected("local variable name"),
        12 if !ident => expected("local variable type"),
        13 if *found != K::Eq => expected("`=`"),
        14 if *found != K::Semi => expected("`;`"),
        15 if !ident => expected("loop index variable"),
        16 if *found != K::LParen => expected("`(`"),
        17 if !ident => expected("atomic_add buffer name"),
        18 if *found != K::LBracket => expected("`[`"),
        19 if *found != K::RBracket => expected("`]`"),
        20 if *found != K::RParen => expected("`)`"),
        21 if !ident && *found != K::RBrace => expected(
            "statement (`let`, `for`, `if`, variable assignment `x = ...`, or buffer store `buf[...] = ...`)",
        ),
        22 => {
            let K::Ident(name) = found else {
                return Err(invalid("expected scalar assignment target"));
            };
            let valid = if registered(&tokens[site..], registry) {
                tokens[consumed - 1].kind == K::RParen && tokens[consumed].kind != K::Semi
            } else {
                site + 1 == consumed && !matches!(tokens[consumed].kind, K::Eq | K::LBracket)
            };
            if !valid {
                return Err(invalid("inconsistent scalar assignment site"));
            }
            format!("expected `=` for assignment or `[` for buffer store after `{name}`")
        }
        23 if !expression_start(found) => expected("scalar expression"),
        24 if !ident => expected("associated member name"),
        25 if !ident => expected("rounding target (`bf16` or `f16`)"),
        26 => {
            let K::Ident(target) = found else {
                return Err(invalid("expected scalar rounding target identifier"));
            };
            if matches!(target.as_str(), "bf16" | "f16") {
                return Err(invalid("inconsistent scalar rounding target"));
            }
            format!("`round_to` target must be `bf16` or `f16`, found `{target}`")
        }
        27 if !matches!(found, K::Ident(name) if name == "else") => expected("`else`"),
        28 if request == ScalarRequest::ValueBody && *found != K::RBrace => {
            "expected `}` after tail return expression in `fn` body".to_owned()
        }
        _ => return Err(invalid("unknown or inconsistent scalar diagnostic")),
    };
    Ok(Some(ParseError::new(token.span, message)))
}
