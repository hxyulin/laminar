//! Validate postfix tile expressions without resolving their names or types.
//! Each reduction must cover one contiguous range of the original tokens.

use std::ops::Range;

use laminar_core::lang::parser::{TileEvent as E, TileSyntax};

use super::{K, ParseError, Token, WordExecutable, invalid, types};

impl WordExecutable {
    /// Parse the terminator or epilogue following a contract, GEMM or scan.
    pub fn parse_tile(&self, tokens: &[Token], container: &str) -> Result<TileSyntax, ParseError> {
        self.parse_fragment(tokens, 38, |body, pairs, issue, site| {
            let error = diagnostic(issue, site, body, container)?;
            let consumed = body.len();
            let mut events = Vec::with_capacity(pairs.len());
            let mut ranges = Ranges {
                body,
                stack: Vec::new(),
            };
            for &[tag, offset] in pairs {
                let i = offset as usize;
                let kind = match body.get(i) {
                    Some(t) => &t.kind,
                    None if tag == 11 && issue == 8 && i == consumed => &site.kind,
                    None => return Err(invalid("tile event outside fragment")),
                };
                let event = match (tag, kind) {
                    (1, K::Semi) => E::Semi,
                    (2, K::LBrace) => E::Open,
                    (3, K::Ident(name)) if name == "epilogue" => E::Epilogue,
                    (4, K::LBrace) => E::Body,
                    (5, K::Int(_)) => E::Int,
                    (6, K::Float(_)) => E::Float,
                    (7, K::Ident(_)) => E::Name,
                    (8, K::Minus) => E::Unary,
                    (9, K::Plus | K::Minus | K::Star | K::Slash) => E::Binary,
                    (10, K::Ident(_)) => E::Buffer,
                    (11, K::Ident(_)) => E::Encoding,
                    (11, _) if issue == 8 && i == consumed => E::Encoding,
                    (12, K::Int(_)) => E::IndexInt,
                    (13, K::Ident(_)) => E::IndexName,
                    (14, K::Minus) => E::IndexNeg,
                    (15, K::Plus | K::Minus | K::Star | K::Slash | K::Percent) => E::IndexBinary,
                    (16, K::Ident(_)) => E::IndexCall,
                    (17, K::Ident(name)) if name == "non_null" => E::NonNull,
                    (18, K::EqEq | K::BangEq | K::Lt | K::Le | K::Gt | K::Ge) => E::Compare,
                    (19, K::AndAnd | K::OrOr) => E::Logic,
                    (20, K::Ident(_)) => E::Call,
                    (21, K::RBrace) => E::EndBody,
                    (22, K::RBrace) => E::Close,
                    // Grouping affects the source range but adds no typed operation.
                    (23, K::LParen) => {
                        if error.is_none() {
                            ranges.group(i)?;
                        }
                        continue;
                    }
                    _ => return Err(invalid("invalid tile event")),
                };
                // A syntax failure can leave a partial encoding or unjoined operands.
                if error.is_none() {
                    ranges.apply(event, i)?;
                }
                events.push((event, i));
            }
            if error.is_none() {
                ranges.finish(&events)?;
            }
            Ok(TileSyntax {
                consumed,
                events,
                error,
            })
        })
        .map(|(syntax, _)| syntax)
    }
}

struct Ranges<'a> {
    body: &'a [Token],
    stack: Vec<Range<usize>>,
}

impl Ranges<'_> {
    fn at(&self, i: usize, kind: &K) -> bool {
        self.body.get(i).is_some_and(|t| t.kind == *kind)
    }

    fn pop(&mut self) -> Result<Range<usize>, ParseError> {
        self.stack
            .pop()
            .ok_or_else(|| invalid("missing tile operand"))
    }

    fn group(&mut self, i: usize) -> Result<(), ParseError> {
        let inner = self.pop()?;
        if inner.start != i + 1 || !self.at(inner.end, &K::RParen) {
            return Err(invalid("invalid tile group"));
        }
        self.stack.push(i..inner.end + 1);
        Ok(())
    }

    fn call(&mut self, i: usize) -> Result<Range<usize>, ParseError> {
        let mut arg = self.pop()?;
        let end = arg.end;
        if !self.at(i + 1, &K::LParen) || !self.at(end, &K::RParen) {
            return Err(invalid("invalid tile call delimiters"));
        }
        while arg.start > i + 2 {
            let left = self.pop()?;
            if left.end + 1 != arg.start || !self.at(left.end, &K::Comma) {
                return Err(invalid("invalid tile argument separator"));
            }
            arg = left;
        }
        if arg.start != i + 2 {
            return Err(invalid("invalid tile argument list"));
        }
        Ok(i..end + 1)
    }

    fn apply(&mut self, event: E, i: usize) -> Result<(), ParseError> {
        let span = match event {
            E::Semi | E::Open | E::Epilogue | E::Body | E::EndBody | E::Close => return Ok(()),
            E::Binary | E::IndexBinary | E::Compare | E::Logic => {
                let rhs = self.pop()?;
                let lhs = self.pop()?;
                if lhs.end != i || rhs.start != i + 1 {
                    return Err(invalid("nonadjacent tile operands"));
                }
                lhs.start..rhs.end
            }
            E::Unary | E::IndexNeg => {
                let inner = self.pop()?;
                if inner.start != i + 1 {
                    return Err(invalid("misplaced tile negation"));
                }
                i..inner.end
            }
            E::IndexCall | E::NonNull | E::Call => self.call(i)?,
            E::Encoding if self.at(i + 1, &K::Lt) => {
                let mut end = i + 3;
                if self.at(end, &K::Comma) {
                    end += 2;
                    end += usize::from(self.at(end, &K::Comma));
                }
                if !matches!(&self.body[i].kind, K::Ident(name) if name == "BlockQuant")
                    || !self.at(end, &K::Gt)
                {
                    return Err(invalid("invalid tile encoding extent"));
                }
                i..end + 1
            }
            _ => i..i + 1,
        };
        if self.stack.last().is_some_and(|lhs| lhs.end > span.start) {
            return Err(invalid("overlapping tile operands"));
        }
        self.stack.push(span);
        Ok(())
    }

    fn finish(&self, events: &[(E, usize)]) -> Result<(), ParseError> {
        match events {
            [(E::Semi, 0)] if self.body.len() == 1 => Ok(()),
            [(E::Open, 0), (E::Close, 1)] if self.body.len() == 2 => Ok(()),
            [
                (E::Open, 0),
                (E::Epilogue, 1),
                (E::Body, 2),
                ..,
                (E::EndBody, end),
                (E::Close, close),
            ] if *close == end + 1
                && *close + 1 == self.body.len()
                && matches!(&self.stack[..], [span] if span.start == 3
                        && span.end + usize::from(self.at(span.end, &K::Semi)) == *end) =>
            {
                Ok(())
            }
            _ => Err(invalid("incomplete tile fragment")),
        }
    }
}

fn diagnostic(
    issue: u32,
    site: &Token,
    body: &[Token],
    container: &str,
) -> Result<Option<ParseError>, ParseError> {
    let found = &site.kind;
    let ident = matches!(found, K::Ident(_));
    let message = match (issue, found) {
        (0, _) => return Ok(None),
        (7..=10, _) => return types::diagnostic(issue, site, body).map(Some),
        (14, K::Ident(name)) if name != "epilogue" => {
            format!("unexpected member `{name}` in `{container}` block; expected `epilogue`")
        }
        (15, K::Ident(name)) if name == "epilogue" => {
            format!("duplicate `epilogue` block inside `{container}`")
        }
        (21, K::Ident(name)) if body.last().is_some_and(|t| t.kind == K::LParen) => {
            format!("unknown epilogue intrinsic `{name}(...)`")
        }
        _ => {
            let expected = match issue {
                2 if *found != K::LParen => K::LParen.describe(),
                3 if *found != K::RParen => K::RParen.describe(),
                11 if *found != K::Comma => K::Comma.describe(),
                12 if !matches!(found, K::LBrace | K::Semi) => K::Semi.describe(),
                13 if !ident && *found != K::RBrace => {
                    format!("`epilogue` inside `{container} {{ ... }}`")
                }
                16 if *found != K::LBrace => K::LBrace.describe(),
                17 if *found != K::RBrace => K::RBrace.describe(),
                18 => "tile expression".to_owned(),
                19 => "index expression".to_owned(),
                20 => "comparison operator (`==`, `!=`, `<`, `<=`, `>`, `>=`)".to_owned(),
                22 if !ident => "buffer parameter name".to_owned(),
                23 if !ident => "index buffer parameter name".to_owned(),
                _ => return Err(invalid("invalid tile diagnostic")),
            };
            format!("expected {expected}, found {}", found.describe())
        }
    };
    Ok(Some(ParseError::new(site.span, message)))
}
