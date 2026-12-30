//! Deterministic lexer for Laminar's `.lam` kernel language.
//!
//! Tracks 1-based `(line, col)` [`Span`] positions across line comments (`// ...`),
//! nested block comments (`/* ... */`), numeric literals (integers and scientific-notation
//! floats), escaped string literals (`"..."`), and Rust-style raw string literals
//! (`r"..."`, `r#"..."#`, `r##"..."##`, ...).

use super::{ParseError, Span};

/// Lexical token kinds of the `.lam` language.
#[derive(Clone, Debug, PartialEq)]
pub enum TokenKind {
    /// Identifier or contextual keyword (`[A-Za-z_][A-Za-z0-9_]*`).
    Ident(String),
    /// Unsigned integer literal (`42`, `8_192`).
    Int(u64),
    /// Floating-point literal (`1e-6`, `6.0`, `3.14e+2`).
    Float(f64),
    /// Regular (`"..."`) or raw (`r#"..."#`) string literal.
    String(String),
    /// `#`
    Hash,
    /// `[`
    LBracket,
    /// `]`
    RBracket,
    /// `(`
    LParen,
    /// `)`
    RParen,
    /// `{`
    LBrace,
    /// `}`
    RBrace,
    /// `,`
    Comma,
    /// `:`
    Colon,
    /// `;`
    Semi,
    /// `=`
    Eq,
    /// `+`
    Plus,
    /// `-`
    Minus,
    /// `*`
    Star,
    /// `/`
    Slash,
    /// `%`
    Percent,
    /// `.`
    Dot,
    /// `!`
    Bang,
    /// `==`
    EqEq,
    /// `!=`
    BangEq,
    /// `<`
    Lt,
    /// `<=`
    Le,
    /// `>`
    Gt,
    /// `>=`
    Ge,
    /// `&&`
    AndAnd,
    /// `||`
    OrOr,
    /// `&`
    Amp,
    /// `|`
    Pipe,
    /// `^`
    Caret,
    /// `->`
    Arrow,
    /// `=>`
    FatArrow,
    /// Postfix error propagation in host functions.
    Question,
    /// End of input.
    Eof,
}

impl TokenKind {
    /// Short human-readable token description for error messages.
    #[must_use]
    pub fn describe(&self) -> String {
        match self {
            Self::Ident(s) => format!("identifier `{s}`"),
            Self::Int(n) => format!("integer `{n}`"),
            Self::Float(f) => format!("float `{f}`"),
            Self::String(_) => "string literal".to_owned(),
            Self::Hash => "`#`".to_owned(),
            Self::LBracket => "`[`".to_owned(),
            Self::RBracket => "`]`".to_owned(),
            Self::LParen => "`(`".to_owned(),
            Self::RParen => "`)`".to_owned(),
            Self::LBrace => "`{`".to_owned(),
            Self::RBrace => "`}`".to_owned(),
            Self::Comma => "`,`".to_owned(),
            Self::Colon => "`:`".to_owned(),
            Self::Semi => "`;`".to_owned(),
            Self::Eq => "`=`".to_owned(),
            Self::Plus => "`+`".to_owned(),
            Self::Minus => "`-`".to_owned(),
            Self::Star => "`*`".to_owned(),
            Self::Slash => "`/`".to_owned(),
            Self::Percent => "`%`".to_owned(),
            Self::Dot => "`.`".to_owned(),
            Self::Bang => "`!`".to_owned(),
            Self::EqEq => "`==`".to_owned(),
            Self::BangEq => "`!=`".to_owned(),
            Self::Lt => "`<`".to_owned(),
            Self::Le => "`<=`".to_owned(),
            Self::Gt => "`>`".to_owned(),
            Self::Ge => "`>=`".to_owned(),
            Self::AndAnd => "`&&`".to_owned(),
            Self::OrOr => "`||`".to_owned(),
            Self::Amp => "`&`".to_owned(),
            Self::Pipe => "`|`".to_owned(),
            Self::Caret => "`^`".to_owned(),
            Self::Arrow => "`->`".to_owned(),
            Self::FatArrow => "`=>`".to_owned(),
            Self::Question => "`?`".to_owned(),
            Self::Eof => "end of file".to_owned(),
        }
    }
}

/// A lexical token paired with its 1-based source [`Span`].
#[derive(Clone, Debug, PartialEq)]
pub struct Token {
    /// Token variant and payload.
    pub kind: TokenKind,
    /// Start location in the source file.
    pub span: Span,
}

/// A lexer for a complete source or expansion fragment. Token starts must increase
/// in source order, using one-based Unicode character columns, with one final EOF.
pub type Tokenizer<'a> = dyn Fn(&str) -> Result<Vec<Token>, ParseError> + 'a;

/// Check the invariants assumed by token cursors and inclusive source slicing.
/// The built-in lexer establishes these while scanning.
pub(super) fn tokenize_using(
    src: &str,
    lex: Option<&Tokenizer<'_>>,
) -> Result<Vec<Token>, ParseError> {
    let Some(lex) = lex else {
        return tokenize(src);
    };
    let tokens = lex(src)?;
    let Some((eof, body)) = tokens.split_last() else {
        return Err(ParseError::new(
            Span { line: 1, col: 1 },
            "missing EOF token",
        ));
    };
    if eof.kind != TokenKind::Eof {
        return Err(ParseError::new(eof.span, "missing EOF token"));
    }
    let mut cursor = Lexer::new(src);
    for token in body {
        if token.kind == TokenKind::Eof {
            return Err(ParseError::new(token.span, "unexpected early EOF token"));
        }
        let span = token.span;
        while (cursor.line, cursor.col) < (span.line, span.col) && cursor.bump().is_some() {}
        let Some(ch) = cursor.peek().filter(|_| cursor.span() == span) else {
            return Err(ParseError::new(span, "invalid or out-of-order token span"));
        };
        // A stored template or function ends one byte past the closing brace.
        if token.kind == TokenKind::RBrace && ch != '}' {
            return Err(ParseError::new(span, "invalid closing brace span"));
        }
        cursor.bump();
    }
    while cursor.bump().is_some() {}
    if cursor.span() != eof.span {
        return Err(ParseError::new(
            eof.span,
            "EOF span does not match end of source",
        ));
    }
    Ok(tokens)
}

/// Tokenizes `.lam` source text into a complete token stream ending with [`TokenKind::Eof`].
pub fn tokenize(src: &str) -> Result<Vec<Token>, ParseError> {
    let mut lexer = Lexer::new(src);
    let mut tokens = Vec::new();
    loop {
        let tok = lexer.next_token()?;
        let is_eof = tok.kind == TokenKind::Eof;
        tokens.push(tok);
        if is_eof {
            break;
        }
    }
    Ok(tokens)
}

struct Lexer<'a> {
    src: &'a str,
    pos: usize,
    line: usize,
    col: usize,
}

impl<'a> Lexer<'a> {
    const fn new(src: &'a str) -> Self {
        Self {
            src,
            pos: 0,
            line: 1,
            col: 1,
        }
    }

    const fn span(&self) -> Span {
        Span {
            line: self.line,
            col: self.col,
        }
    }

    fn rest(&self) -> &'a str {
        &self.src[self.pos..]
    }

    fn peek(&self) -> Option<char> {
        self.rest().chars().next()
    }

    fn peek_second(&self) -> Option<char> {
        let mut chars = self.rest().chars();
        chars.next()?;
        chars.next()
    }

    fn bump(&mut self) -> Option<char> {
        let ch = self.peek()?;
        self.pos += ch.len_utf8();
        if ch == '\n' {
            self.line += 1;
            self.col = 1;
        } else {
            self.col += 1;
        }
        Some(ch)
    }

    fn skip_ws_and_comments(&mut self) -> Result<(), ParseError> {
        loop {
            while let Some(ch) = self.peek() {
                if ch.is_whitespace() {
                    self.bump();
                } else {
                    break;
                }
            }
            if self.rest().starts_with("//") {
                self.bump();
                self.bump();
                while let Some(ch) = self.peek() {
                    self.bump();
                    if ch == '\n' {
                        break;
                    }
                }
                continue;
            }
            if self.rest().starts_with("/*") {
                let start = self.span();
                self.bump();
                self.bump();
                let mut depth = 1usize;
                while depth > 0 {
                    if self.rest().starts_with("/*") {
                        self.bump();
                        self.bump();
                        depth += 1;
                    } else if self.rest().starts_with("*/") {
                        self.bump();
                        self.bump();
                        depth -= 1;
                    } else if self.bump().is_none() {
                        return Err(ParseError::new(start, "unterminated block comment"));
                    }
                }
                continue;
            }
            break;
        }
        Ok(())
    }

    #[expect(
        clippy::too_many_lines,
        reason = "Single-pass token dispatch covering all .lam punctuation, comparison, and boolean operators."
    )]
    fn next_token(&mut self) -> Result<Token, ParseError> {
        self.skip_ws_and_comments()?;
        let span = self.span();
        let Some(ch) = self.peek() else {
            return Ok(Token {
                kind: TokenKind::Eof,
                span,
            });
        };

        let kind = match ch {
            '?' => {
                self.bump();
                TokenKind::Question
            }
            '#' => {
                self.bump();
                TokenKind::Hash
            }
            '[' => {
                self.bump();
                TokenKind::LBracket
            }
            ']' => {
                self.bump();
                TokenKind::RBracket
            }
            '(' => {
                self.bump();
                TokenKind::LParen
            }
            ')' => {
                self.bump();
                TokenKind::RParen
            }
            '{' => {
                self.bump();
                TokenKind::LBrace
            }
            '}' => {
                self.bump();
                TokenKind::RBrace
            }
            ',' => {
                self.bump();
                TokenKind::Comma
            }
            ':' => {
                self.bump();
                TokenKind::Colon
            }
            ';' => {
                self.bump();
                TokenKind::Semi
            }
            '=' => {
                self.bump();
                if self.peek() == Some('=') {
                    self.bump();
                    TokenKind::EqEq
                } else if self.peek() == Some('>') {
                    self.bump();
                    TokenKind::FatArrow
                } else {
                    TokenKind::Eq
                }
            }
            '!' => {
                self.bump();
                if self.peek() == Some('=') {
                    self.bump();
                    TokenKind::BangEq
                } else {
                    TokenKind::Bang
                }
            }
            '+' => {
                self.bump();
                TokenKind::Plus
            }
            '-' => {
                self.bump();
                if self.peek() == Some('>') {
                    self.bump();
                    TokenKind::Arrow
                } else {
                    TokenKind::Minus
                }
            }
            '*' => {
                self.bump();
                TokenKind::Star
            }
            '/' => {
                self.bump();
                TokenKind::Slash
            }
            '%' => {
                self.bump();
                TokenKind::Percent
            }
            '.' => {
                self.bump();
                TokenKind::Dot
            }
            '<' => {
                self.bump();
                if self.peek() == Some('=') {
                    self.bump();
                    TokenKind::Le
                } else {
                    TokenKind::Lt
                }
            }
            '>' => {
                self.bump();
                if self.peek() == Some('=') {
                    self.bump();
                    TokenKind::Ge
                } else {
                    TokenKind::Gt
                }
            }
            '&' => {
                self.bump();
                if self.peek() == Some('&') {
                    self.bump();
                    TokenKind::AndAnd
                } else {
                    TokenKind::Amp
                }
            }
            '|' => {
                self.bump();
                if self.peek() == Some('|') {
                    self.bump();
                    TokenKind::OrOr
                } else {
                    TokenKind::Pipe
                }
            }
            '^' => {
                self.bump();
                TokenKind::Caret
            }
            '"' => self.lex_quoted_string(span)?,
            'r' if matches!(self.peek_second(), Some('"' | '#')) => self.lex_raw_string(span)?,
            '0'..='9' => self.lex_number(span)?,
            c if c.is_ascii_alphabetic() || c == '_' => self.lex_ident(),
            other => {
                return Err(ParseError::new(
                    span,
                    format!("unexpected character `{other}`"),
                ));
            }
        };

        Ok(Token { kind, span })
    }

    fn lex_ident(&mut self) -> TokenKind {
        let start = self.pos;
        while let Some(ch) = self.peek() {
            if ch.is_ascii_alphanumeric() || ch == '_' {
                self.bump();
            } else {
                break;
            }
        }
        TokenKind::Ident(self.src[start..self.pos].to_owned())
    }

    fn lex_number(&mut self, span: Span) -> Result<TokenKind, ParseError> {
        let mut buf = String::new();
        let mut is_float = false;

        while let Some(ch) = self.peek() {
            if ch.is_ascii_digit() {
                buf.push(ch);
                self.bump();
            } else if ch == '_' {
                self.bump();
            } else {
                break;
            }
        }

        if self.peek() == Some('.') && self.peek_second().is_some_and(|c| c.is_ascii_digit()) {
            is_float = true;
            buf.push('.');
            self.bump();
            while let Some(ch) = self.peek() {
                if ch.is_ascii_digit() {
                    buf.push(ch);
                    self.bump();
                } else if ch == '_' {
                    self.bump();
                } else {
                    break;
                }
            }
        }

        if matches!(self.peek(), Some('e' | 'E')) {
            is_float = true;
            buf.push('e');
            self.bump();
            if let Some(sign @ ('+' | '-')) = self.peek() {
                buf.push(sign);
                self.bump();
            }
            let mut has_exp_digits = false;
            while let Some(ch) = self.peek() {
                if ch.is_ascii_digit() {
                    has_exp_digits = true;
                    buf.push(ch);
                    self.bump();
                } else if ch == '_' {
                    self.bump();
                } else {
                    break;
                }
            }
            if !has_exp_digits {
                return Err(ParseError::new(span, "invalid floating-point exponent"));
            }
        }

        if is_float {
            let val: f64 = buf
                .parse()
                .map_err(|_| ParseError::new(span, format!("invalid float literal `{buf}`")))?;
            Ok(TokenKind::Float(val))
        } else {
            let val: u64 = buf
                .parse()
                .map_err(|_| ParseError::new(span, format!("invalid integer literal `{buf}`")))?;
            Ok(TokenKind::Int(val))
        }
    }

    fn lex_quoted_string(&mut self, span: Span) -> Result<TokenKind, ParseError> {
        // Consume opening `"`
        self.bump();
        let mut out = String::new();
        loop {
            let Some(ch) = self.bump() else {
                return Err(ParseError::new(span, "unterminated string literal"));
            };
            match ch {
                '"' => return Ok(TokenKind::String(out)),
                '\\' => {
                    let esc_span = self.span();
                    let Some(esc) = self.bump() else {
                        return Err(ParseError::new(span, "unterminated string escape"));
                    };
                    match esc {
                        '"' => out.push('"'),
                        '\\' => out.push('\\'),
                        'n' => out.push('\n'),
                        'r' => out.push('\r'),
                        't' => out.push('\t'),
                        '0' => out.push('\0'),
                        other => {
                            return Err(ParseError::new(
                                esc_span,
                                format!("unknown escape sequence `\\{other}`"),
                            ));
                        }
                    }
                }
                other => out.push(other),
            }
        }
    }

    fn lex_raw_string(&mut self, span: Span) -> Result<TokenKind, ParseError> {
        // Consume leading `r`
        self.bump();
        let mut hashes = 0usize;
        while self.peek() == Some('#') {
            self.bump();
            hashes += 1;
        }
        if self.bump() != Some('"') {
            return Err(ParseError::new(
                span,
                "expected `\"` to open raw string literal",
            ));
        }

        let content_start = self.pos;
        loop {
            let Some(ch) = self.peek() else {
                return Err(ParseError::new(span, "unterminated raw string literal"));
            };
            if ch == '"' {
                let content_end = self.pos;
                self.bump(); // consume `"`
                let after_quote = self.rest();
                if after_quote.len() >= hashes
                    && after_quote.as_bytes()[..hashes].iter().all(|&b| b == b'#')
                {
                    for _ in 0..hashes {
                        self.bump();
                    }
                    return Ok(TokenKind::String(
                        self.src[content_start..content_end].to_owned(),
                    ));
                }
            } else {
                self.bump();
            }
        }
    }
}
