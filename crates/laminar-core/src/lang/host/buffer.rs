//! Explicit full-coverage output and state calls. Declaration validation lives in legacy.rs.
use std::fmt;

use super::function::{Bound, Name, Stmt};
use crate::lang::{ParseError, cursor::TokenCursor, lexer::TokenKind as K};

#[derive(Debug)]
pub(super) struct BufferCall {
    pub device: Name,
    pub kernel: Name,
    /// Buffer arguments in source order. Exactly one has an exclusive borrow.
    pub buffers: Vec<Name>,
    pub mutable: usize,
    pub arguments: Vec<Argument>,
}

#[derive(Debug)]
pub(super) struct Argument {
    pub value: Bound,
    converted: bool,
}

impl Argument {
    pub fn scalar(&self) -> Option<&Name> {
        match &self.value {
            Bound::Name(name) if !self.converted => Some(name),
            _ => None,
        }
    }
}

impl BufferCall {
    pub fn starts(cur: &TokenCursor<'_>) -> bool {
        if cur.peek_next().kind != K::Dot
            || !matches!(&cur.peek_at(2).kind, K::Ident(s) if s == "run")
        {
            return false;
        }
        // Skip shared arguments following device.run(kernel, ...). A value
        // kernel may also begin with &x, but never accepts a mutable borrow.
        let mut offset = 6;
        while cur.peek_at(offset).kind == K::Amp {
            if matches!(&cur.peek_at(offset + 1).kind, K::Ident(s) if s == "mut")
                && matches!(cur.peek_at(offset + 2).kind, K::Ident(_))
            {
                return true;
            }
            if cur.peek_at(offset + 2).kind != K::Comma {
                break;
            }
            offset += 3;
        }
        false
    }

    pub fn parse(cur: &mut TokenCursor<'_>) -> Result<Stmt, ParseError> {
        let device = Name::parse(cur, "device")?;
        cur.expect(&K::Dot)?;
        cur.expect_keyword("run")?;
        cur.expect(&K::LParen)?;
        let kernel = Name::parse(cur, "buffer kernel")?;
        cur.expect(&K::Comma)?;
        let mut buffers = Vec::new();
        let mut mutable = None;
        while cur.at(&K::Amp) {
            cur.bump();
            if cur.at_ident("mut") && matches!(cur.peek_next().kind, K::Ident(_)) {
                let marker = cur.bump();
                if mutable.replace(buffers.len()).is_some() {
                    return Err(ParseError::new(
                        marker.span,
                        "expected only one mutable buffer",
                    ));
                }
            }
            buffers.push(Name::parse(cur, "buffer binding")?);
            cur.expect(&K::Comma)?;
        }
        let mutable =
            mutable.ok_or_else(|| ParseError::new(kernel.span, "expected a mutable buffer"))?;
        let mut arguments = Vec::new();
        loop {
            let converted = cur.at_ident("u32") && cur.peek_next().kind == K::Colon;
            if converted {
                cur.bump();
                cur.bump_colon_colon()?;
                cur.expect_keyword("try_from")?;
                cur.expect(&K::LParen)?;
            }
            let value = Bound::parse(cur, "scalar or buffer extent")?;
            if converted {
                cur.expect(&K::RParen)?;
                cur.expect(&K::Question)?;
            }
            arguments.push(Argument { value, converted });
            if !cur.at(&K::Comma) {
                break;
            }
            cur.bump();
        }
        cur.expect(&K::RParen)?;
        cur.expect(&K::Question)?;
        cur.expect(&K::Semi)?;
        Ok(Stmt::Buffer(Box::new(Self {
            device,
            kernel,
            buffers,
            mutable,
            arguments,
        })))
    }
}

impl fmt::Display for BufferCall {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}.run({}, ", self.device.text, self.kernel.text)?;
        for (i, buffer) in self.buffers.iter().enumerate() {
            let prefix = if i == self.mutable { "&mut " } else { "&" };
            write!(f, "{prefix}{}, ", buffer.text)?;
        }
        for (i, arg) in self.arguments.iter().enumerate() {
            if i != 0 {
                f.write_str(", ")?;
            }
            if arg.converted {
                write!(f, "u32::try_from({})?", arg.value)?;
            } else {
                write!(f, "{}", arg.value)?;
            }
        }
        f.write_str(")?;")
    }
}

pub(super) fn zeros(cur: &mut TokenCursor<'_>, binding: Name) -> Result<Stmt, ParseError> {
    cur.expect_keyword("zeros")?;
    cur.bump_colon_colon()?;
    cur.expect(&K::Lt)?;
    cur.expect_keyword("f32")?;
    cur.expect(&K::Gt)?;
    cur.expect(&K::LParen)?;
    let dim = Name::parse(cur, "input dimension")?;
    let columns = if cur.at(&K::Comma) {
        cur.bump();
        Some(Name::parse(cur, "column dimension")?)
    } else {
        None
    };
    cur.expect(&K::RParen)?;
    cur.expect(&K::Question)?;
    cur.expect(&K::Semi)?;
    Ok(Stmt::Zeros(binding, dim, columns))
}
