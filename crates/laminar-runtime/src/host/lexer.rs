//! Decode the token wire format emitted by `host/compiler/lexer.lam`.
use laminar_core::lang::{
    ParseError, Span,
    host::WordLimits,
    lexer::{Token, TokenKind},
};

use super::WordExecutable;

const START: Span = Span { line: 1, col: 1 };
const LEXER_LIMITS: WordLimits = WordLimits {
    steps: 1_000_000_000,
    words: 16 * 1024 * 1024,
};

impl WordExecutable {
    /// Run a Laminar lexer over UTF-8 and check its reply before parsing.
    pub fn tokenize(&self, source: &str) -> Result<Vec<Token>, ParseError> {
        let reply = self
            .run_with_limits(source.as_bytes(), LEXER_LIMITS)
            .map_err(|err| ParseError::new(START, format!("running Laminar lexer: {err}")))?;
        match reply.as_slice() {
            [0, records @ ..] => decode(source, records),
            [1, line, col, message @ ..] => {
                let span = location(*line, *col);
                if span.line == 0
                    || span.col == 0
                    || message.is_empty()
                    || source
                        .split('\n')
                        .nth(span.line - 1)
                        .is_none_or(|s| span.col > s.chars().count() + 1)
                {
                    return Err(invalid("invalid diagnostic"));
                }
                Err(ParseError::new(span, utf8(message)?))
            }
            _ => Err(invalid("missing or invalid status or diagnostic header")),
        }
    }
}

fn location(line: u32, col: u32) -> Span {
    Span {
        line: line as usize,
        col: col as usize,
    }
}

fn invalid(reason: &str) -> ParseError {
    ParseError::new(START, format!("invalid Laminar lexer reply: {reason}"))
}

fn utf8(words: &[u32]) -> Result<String, ParseError> {
    let bytes = words
        .iter()
        .map(|&word| u8::try_from(word).map_err(|_| invalid("expected a byte")))
        .collect::<Result<Vec<_>, _>>()?;
    String::from_utf8(bytes).map_err(|_| invalid("invalid UTF-8"))
}

fn decode(source: &str, mut records: &[u32]) -> Result<Vec<Token>, ParseError> {
    let mut tokens = Vec::new();
    let mut span = START;
    let mut previous_start = 0;
    let mut previous_end = 0;
    loop {
        let &[tag, line, col, start, end, len, ref rest @ ..] = records else {
            return Err(invalid("missing EOF or truncated token header"));
        };
        let (payload, tail) = rest
            .split_at_checked(len as usize)
            .ok_or_else(|| invalid("truncated token payload"))?;
        let (start, end) = (start as usize, end as usize);
        let text = source
            .get(start..end)
            .ok_or_else(|| invalid("invalid source range"))?;
        if start < previous_end || (tag != 0 && text.is_empty()) {
            return Err(invalid("empty or overlapping token"));
        }

        // Advance between token starts so comments and multiline strings
        // contribute to positions exactly once, including before EOF.
        for ch in source[previous_start..start].chars() {
            if ch == '\n' {
                span.line += 1;
                span.col = 1;
            } else {
                span.col += 1;
            }
        }
        if span != location(line, col) {
            return Err(invalid("incorrect token location"));
        }
        let kind = token_kind(tag, text, payload)?;
        tokens.push(Token { kind, span });
        if tag == 0 {
            if start != source.len() || !tail.is_empty() {
                return Err(invalid("misplaced EOF"));
            }
            return Ok(tokens);
        }
        previous_start = start;
        previous_end = end;
        records = tail;
    }
}

fn token_kind(tag: u32, text: &str, payload: &[u32]) -> Result<TokenKind, ParseError> {
    use TokenKind as K;
    match tag {
        2 => {
            let &[lo, hi] = payload else {
                return Err(invalid("invalid integer payload"));
            };
            let value = u64::from(hi) << 32 | u64::from(lo);
            if !text.as_bytes()[0].is_ascii_digit()
                || text.replace('_', "").parse::<u64>() != Ok(value)
            {
                return Err(invalid("incorrect integer value"));
            }
            return Ok(K::Int(value));
        }
        3 => {
            let digits = utf8(payload)?;
            if !text.as_bytes()[0].is_ascii_digit()
                || !digits.contains(['.', 'e'])
                || text.split_once('.').is_some_and(|(_, fraction)| {
                    !fraction.as_bytes().first().is_some_and(u8::is_ascii_digit)
                })
                || !text
                    .bytes()
                    .filter(|b| *b != b'_')
                    .map(|b| b.to_ascii_lowercase())
                    .eq(digits.bytes())
            {
                return Err(invalid("incorrect float spelling"));
            }
            return digits
                .parse()
                .map(K::Float)
                .map_err(|_| invalid("invalid float"));
        }
        4 => {
            let value = utf8(payload)?;
            if !valid_string(text, &value) {
                return Err(invalid("invalid string payload"));
            }
            return Ok(K::String(value));
        }
        _ if !payload.is_empty() => return Err(invalid("unexpected payload")),
        _ => {}
    }
    Ok(match (tag, text) {
        (0, "") => K::Eof,
        (1, name)
            if !name.as_bytes()[0].is_ascii_digit()
                && name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_') =>
        {
            K::Ident(name.to_owned())
        }
        (5, "#") => K::Hash,
        (6, "[") => K::LBracket,
        (7, "]") => K::RBracket,
        (8, "(") => K::LParen,
        (9, ")") => K::RParen,
        (10, "{") => K::LBrace,
        (11, "}") => K::RBrace,
        (12, ",") => K::Comma,
        (13, ":") => K::Colon,
        (14, ";") => K::Semi,
        (15, "=") => K::Eq,
        (16, "+") => K::Plus,
        (17, "-") => K::Minus,
        (18, "*") => K::Star,
        (19, "/") => K::Slash,
        (20, "%") => K::Percent,
        (21, ".") => K::Dot,
        (22, "!") => K::Bang,
        (23, "==") => K::EqEq,
        (24, "!=") => K::BangEq,
        (25, "<") => K::Lt,
        (26, "<=") => K::Le,
        (27, ">") => K::Gt,
        (28, ">=") => K::Ge,
        (29, "&&") => K::AndAnd,
        (30, "||") => K::OrOr,
        (31, "&") => K::Amp,
        (32, "|") => K::Pipe,
        (33, "^") => K::Caret,
        (34, "->") => K::Arrow,
        (35, "=>") => K::FatArrow,
        (36, "?") => K::Question,
        _ => return Err(invalid("invalid token tag or spelling")),
    })
}

fn valid_string(text: &str, value: &str) -> bool {
    if let Some(raw) = text.strip_prefix('r') {
        let Some((hashes, rest)) = raw.split_once('"') else {
            return false;
        };
        return hashes.bytes().all(|b| b == b'#')
            && !value
                .split('"')
                .skip(1)
                .any(|tail| tail.starts_with(hashes))
            && rest.strip_suffix(hashes).and_then(|s| s.strip_suffix('"')) == Some(value);
    }

    let Some(body) = text.strip_prefix('"').and_then(|s| s.strip_suffix('"')) else {
        return false;
    };
    let mut bytes = body.bytes();
    for byte in value.bytes() {
        match bytes.next() {
            Some(b'\\') => {
                let escaped = match byte {
                    b'\n' => b'n',
                    b'\r' => b'r',
                    b'\t' => b't',
                    0 => b'0',
                    b'"' | b'\\' => byte,
                    _ => return false,
                };
                if bytes.next() != Some(escaped) {
                    return false;
                }
            }
            Some(b) if b != b'"' && b == byte => {}
            _ => return false,
        }
    }
    bytes.next().is_none()
}
