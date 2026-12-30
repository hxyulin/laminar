//! Independent seed compiler. Emit postfix arithmetic and patch forward edges
//! only after the complete branch is known.
use super::{Instruction, K, Op, ParseError, Program, Token, TokenCursor, WordProgram};
use crate::lang::printer::format_quoted_string;
use std::{collections::BTreeMap, fmt::Write as _};

mod functions;
mod library;
mod records;
pub(in crate::lang::host) use records::Layouts;
use std::sync::Arc;
type Result<T> = std::result::Result<T, ParseError>;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Word,
    Local(bool),
    Slice,
    VectorRef,
    Vector,
    Records(usize),
    Input,
}

struct Parser<'a, 'b> {
    cur: &'a mut TokenCursor<'b>,
    src: &'a str,
    offsets: Vec<u32>,
    symbols: BTreeMap<String, (u32, Kind)>,
    layouts: Arc<Layouts>,
    cpu: Option<String>,
    functions: functions::Functions,
    helper: bool,
    locals: Vec<(String, Kind)>,
    scope: usize,
    code: Vec<Instruction>,
    text: String,
    indent: usize,
}

impl Program {
    pub(in crate::lang::host) fn parse(
        src: &str,
        cur: &mut TokenCursor<'_>,
        input: &str,
        entry: &str,
        mut header: String,
        layouts: &Arc<Layouts>,
    ) -> Result<Self> {
        if u32::try_from(src.len()).is_err() {
            return Err(ParseError::new(
                cur.peek().span,
                "program exceeds u32 byte offsets",
            ));
        }
        header.push_str(" {\n");
        let mut p = Parser {
            offsets: positions(src, cur.tokens),
            src,
            cur,
            symbols: BTreeMap::from([(input.to_owned(), (0, Kind::Input))]),
            code: Vec::new(),
            text: format!("{}{header}", layouts.text),
            layouts: Arc::clone(layouts),
            cpu: None,
            functions: functions::Functions::default(),
            helper: false,
            locals: Vec::new(),
            scope: 0,
            indent: 1,
        };
        p.cur.expect(&K::LBrace)?;
        while p.cur.at_ident("let") {
            if matches!(&p.cur.peek_next().kind, K::Ident(s) if s=="mut") {
                if !(matches!(&p.cur.peek_at(4).kind, K::Ident(s) if s=="Vec")
                    || matches!(p.cur.peek_at(4).kind, K::Int(_))
                        && p.cur.peek_at(5).kind == K::Semi)
                {
                    break;
                }
                p.declare()?;
            } else if matches!(&p.cur.peek_at(3).kind, K::Ident(s) if s=="Cpu")
                && p.cur.peek_at(4).kind == K::Colon
                && p.cur.peek_at(5).kind == K::Colon
                && matches!(&p.cur.peek_at(6).kind, K::Ident(s) if s=="new")
            {
                p.cur.bump();
                p.cpu()?;
                break;
            } else {
                break;
            }
        }
        p.statements()?;
        let byte = p.byte();
        p.cur.expect_keyword("Ok")?;
        p.cur.expect(&K::LParen)?;
        let (name, slot, kind) = p.symbol()?;
        let output = match kind {
            Kind::Vector => name,
            Kind::Records(_) => {
                p.cur.expect(&K::Dot)?;
                p.cur.expect_keyword("into_words")?;
                p.cur.expect(&K::LParen)?;
                p.cur.expect(&K::RParen)?;
                format!("{name}.into_words()")
            }
            _ => return Err(p.error("expected an owned word vector")),
        };
        p.cur.expect(&K::RParen)?;
        p.cur.expect(&K::RBrace)?;
        p.emit(Op::Return, slot, byte);
        p.line(&format!("Ok({output})"));
        p.text.push_str("}\n");
        p.helpers(entry)?;
        let code = WordProgram::verify(p.code).map_err(|error| {
            let span = error
                .byte
                .and_then(|byte| p.offsets.binary_search(&byte).ok())
                .map_or_else(|| p.cur.peek().span, |i| p.cur.tokens[i].span);
            ParseError::new(span, error.message)
        })?;
        Ok(Self {
            code,
            formatted: p.text,
        })
    }
}

// Lexer columns count Unicode scalars, not bytes. Advance through the source
// once, even for a whole program on a single line.
fn positions(src: &str, tokens: &[Token]) -> Vec<u32> {
    let mut line = 1;
    let mut col = 1;
    let mut byte = 0;
    let mut chars = src.chars();
    tokens
        .iter()
        .map(|t| {
            while (line, col) < (t.span.line, t.span.col) {
                let ch = chars.next().expect("span within source");
                byte += ch.len_utf8() as u32;
                if ch == '\n' {
                    line += 1;
                    col = 1;
                } else {
                    col += 1;
                }
            }
            byte
        })
        .collect()
}

impl Parser<'_, '_> {
    fn byte(&self) -> u32 {
        self.offsets[*self.cur.pos]
    }
    fn error(&self, msg: &str) -> ParseError {
        ParseError::new(self.cur.peek().span, msg)
    }
    fn emit(&mut self, op: Op, arg: u32, byte: u32) -> usize {
        let pc = self.code.len();
        self.code.push(Instruction { op, arg, byte });
        pc
    }
    fn patch(&mut self, jump: usize) {
        self.code[jump].arg = self.code.len() as u32;
    }
    fn pad(&mut self) {
        // Keep module indentation separate from lexical block depth.
        if self.functions.module.is_some() {
            self.text.push_str("    ");
        }
        self.text.push_str(&"    ".repeat(self.indent));
    }
    fn line(&mut self, text: &str) {
        self.pad();
        self.text.push_str(text);
        self.text.push('\n');
    }
    fn symbol(&mut self) -> Result<(String, u32, Kind)> {
        let (name, site) = self.cur.expect_ident("local or input")?;
        if let Some(slot) = self.locals.iter().rposition(|(s, _)| s == &name) {
            return Ok((name, slot as u32, self.locals[slot].1));
        }
        let &(slot, kind) = self
            .symbols
            .get(&name)
            .ok_or_else(|| ParseError::new(site, format!("unknown binding {name}")))?;
        Ok((name, slot, kind))
    }

    fn declare(&mut self) -> Result<()> {
        let byte = self.byte();
        self.cur.expect_keyword("let")?;
        self.cur.expect_keyword("mut")?;
        let (name, site) = self.cur.expect_ident("mutable binding")?;
        self.check_name(&name, site)?;
        self.cur.expect(&K::Eq)?;
        let kind = if self.cur.at_ident("Vec") {
            self.vector(byte, &name)?
        } else {
            let n = self.cur.expect_u32("word initializer")?;
            self.emit(Op::Scalar, n, byte);
            self.line(&format!("let mut {name} = {n};"));
            Kind::Word
        };
        self.cur.expect(&K::Semi)?;
        self.symbols.insert(name, (self.symbols.len() as u32, kind));
        Ok(())
    }

    fn statements(&mut self) -> Result<bool> {
        if self.indent > 64 {
            return Err(self.error("control flow nested too deeply"));
        }
        while !self.cur.at(&K::RBrace) && !self.cur.at_ident("Ok") {
            let byte = self.byte();
            if self.cur.at_ident("while") || self.cur.at_ident("if") {
                self.control(byte)?;
                continue;
            }
            self.pad();
            let returning = self.cur.at_ident("return");
            if self.cur.at_ident("let") {
                self.local(byte)?;
            } else if returning {
                if !self.helper {
                    return Err(self.error("expected Ok(vector) in the entry"));
                }
                self.cur.bump();
                self.text.push_str("return ");
                self.expr(0, 0)?;
                self.emit(Op::Ret, 0, byte);
                if self.cur.peek_next().kind != K::RBrace {
                    return Err(self.error("return must end its block"));
                }
            } else if self.cur.at_ident("ensure") {
                self.check(byte)?;
            } else if self.starts_call() {
                self.call(byte, 0)?;
                self.emit(Op::Drop, 0, byte);
            } else {
                self.assignment(byte)?;
            }
            self.cur.expect(&K::Semi)?;
            self.text.push_str(";\n");
            if returning {
                return Ok(true);
            }
        }
        Ok(false)
    }

    fn block(&mut self) -> Result<()> {
        self.cur.expect(&K::LBrace)?;
        let outer = std::mem::replace(&mut self.scope, self.locals.len());
        self.indent += 1;
        self.statements()?;
        self.indent -= 1;
        if self.locals.len() > self.scope {
            self.emit(
                Op::Leave,
                (self.locals.len() - self.scope) as u32,
                self.byte(),
            );
            self.locals.truncate(self.scope);
        }
        self.scope = outer;
        self.cur.expect(&K::RBrace)?;
        Ok(())
    }

    fn control(&mut self, byte: u32) -> Result<()> {
        let looping = self.cur.at_ident("while");
        self.cur.bump();
        self.pad();
        self.text.push_str(if looping { "while " } else { "if " });
        let start = self.code.len() as u32;
        self.expr(0, 0)?;
        let branch = self.emit(Op::Branch, 0, byte);
        self.text.push_str(" {\n");
        self.block()?;
        if looping {
            self.emit(Op::Jump, start, byte);
        } else if self.cur.at_ident("else") {
            let end = self.emit(Op::Jump, 0, self.byte());
            self.cur.bump();
            self.patch(branch);
            self.line("} else {");
            self.block()?;
            self.patch(end);
            self.line("}");
            return Ok(());
        }
        self.patch(branch);
        self.line("}");
        Ok(())
    }

    fn check(&mut self, byte: u32) -> Result<()> {
        self.cur.bump();
        self.cur.expect(&K::LParen)?;
        self.text.push_str("ensure(");
        self.expr(0, 0)?;
        self.cur.expect(&K::Comma)?;
        let number = self.cur.expect_u32("failure code")?;
        write!(self.text, ", {number}").unwrap();
        let op = if self.cur.at(&K::Comma) {
            self.cur.bump();
            self.text.push_str(", ");
            self.expr(0, 0)?;
            Op::CheckAt
        } else {
            Op::Check
        };
        self.cur.expect(&K::RParen)?;
        self.cur.expect(&K::Question)?;
        self.text.push_str(")?");
        self.emit(op, number, byte);
        Ok(())
    }

    fn assignment(&mut self, byte: u32) -> Result<()> {
        let (name, slot, kind) = self.symbol()?;
        self.text.push_str(&name);
        let op = match kind {
            Kind::Input => return Err(self.error("the source is read-only")),
            Kind::Slice => return Err(self.error("cannot write through a shared slice")),
            Kind::Word => Op::Store,
            Kind::Local(true) => Op::Set,
            Kind::Local(false) => return Err(self.error("cannot assign to immutable binding")),
            Kind::Vector if self.cur.at(&K::Eq) => return self.library(slot),
            Kind::Vector | Kind::VectorRef | Kind::Records(_) if self.cur.at(&K::Dot) => {
                self.cur.bump();
                let (method, site) = self.cur.expect_ident("vector operation")?;
                if method == "push_str" {
                    return self.push_str(kind, slot, byte);
                }
                let op = match (method.as_str(), kind == Kind::VectorRef) {
                    ("push", false) => Op::Push,
                    ("push", true) => Op::RefPush,
                    ("truncate", false) => Op::Truncate,
                    ("truncate", true) => Op::RefTruncate,
                    _ => return Err(ParseError::new(site, "expected push, push_str or truncate")),
                };
                self.cur.expect(&K::LParen)?;
                write!(self.text, ".{method}(").unwrap();
                if let (Op::Push, Kind::Records(id)) = (op, kind) {
                    self.record(id)?;
                } else {
                    self.expr(0, 0)?;
                }
                self.cur.expect(&K::RParen)?;
                self.cur.expect(&K::Question)?;
                self.text.push_str(")?");
                self.emit(op, slot, byte);
                return Ok(());
            }
            Kind::Records(_) => return Err(self.error("cannot overwrite a record")),
            Kind::Vector | Kind::VectorRef => {
                self.index(0)?;
                if kind == Kind::VectorRef {
                    Op::RefWrite
                } else {
                    Op::Write
                }
            }
        };
        self.cur.expect(&K::Eq)?;
        self.text.push_str(" = ");
        self.expr(0, 0)?;
        self.emit(op, slot, byte);
        Ok(())
    }

    fn push_str(&mut self, kind: Kind, slot: u32, byte: u32) -> Result<()> {
        let push = match kind {
            Kind::Vector => Op::Push,
            Kind::VectorRef => Op::RefPush,
            _ => return Err(self.error("push_str needs a mutable word vector")),
        };
        self.cur.expect(&K::LParen)?;
        // The shared lexer decodes raw and quoted strings into the same token.
        if self.src.as_bytes().get(self.byte() as usize) != Some(&b'"') {
            return Err(self.error("push_str expects a quoted string literal"));
        }
        let (text, _) = self.cur.expect_string("a quoted string literal")?;
        self.cur.expect(&K::RParen)?;
        self.cur.expect(&K::Question)?;
        write!(self.text, ".push_str({})?", format_quoted_string(&text)).unwrap();
        for value in text.bytes() {
            self.emit(Op::Constant, u32::from(value), byte);
            self.emit(push, slot, byte);
        }
        Ok(())
    }

    fn index(&mut self, depth: usize) -> Result<()> {
        self.cur.expect(&K::LBracket)?;
        self.text.push('[');
        self.expr(0, depth + 1)?;
        self.cur.expect(&K::RBracket)?;
        self.text.push(']');
        Ok(())
    }

    fn vector_operand(&mut self, kind: Kind) -> Result<Op> {
        self.cur.expect(&K::Dot)?;
        let (method, site) = self.cur.expect_ident("vector operation")?;
        let op = match (method.as_str(), kind) {
            ("len", Kind::Slice | Kind::VectorRef) => Op::RefLength,
            ("len", _) => Op::Length,
            ("pop", Kind::VectorRef) => Op::RefPop,
            ("pop", Kind::Vector) => Op::Pop,
            ("pop", _) => return Err(ParseError::new(site, "pop needs a mutable word vector")),
            _ => return Err(ParseError::new(site, "expected len or pop")),
        };
        self.cur.expect(&K::LParen)?;
        self.cur.expect(&K::RParen)?;
        write!(self.text, ".{method}()").unwrap();
        if matches!(op, Op::Pop | Op::RefPop) {
            self.cur.expect(&K::Question)?;
            self.text.push('?');
        }
        Ok(op)
    }

    fn expr(&mut self, min: u8, depth: usize) -> Result<()> {
        if depth > 64 {
            return Err(self.error("expression nested too deeply"));
        }
        let byte = self.byte();
        if self.cur.at(&K::LParen) {
            self.cur.bump();
            self.text.push('(');
            self.expr(0, depth + 1)?;
            self.cur.expect(&K::RParen)?;
            self.text.push(')');
        } else if matches!(self.cur.peek().kind, K::Int(_)) {
            let n = self.cur.expect_u32("word literal")?;
            self.text.push_str(&n.to_string());
            self.emit(Op::Constant, n, byte);
        } else if self.starts_call() {
            self.call(byte, depth)?;
        } else if self.cur.peek_next().kind == K::Colon && self.cur.peek_at(2).kind == K::Colon {
            self.variant()?;
        } else {
            let (name, slot, kind) = self.symbol()?;
            self.text.push_str(&name);
            let borrowed = matches!(kind, Kind::Slice | Kind::VectorRef);
            let op = if matches!(kind, Kind::Local(_)) {
                Op::Get
            } else if kind == Kind::Word {
                Op::Load
            } else if self.cur.at(&K::Dot) {
                self.vector_operand(kind)?
            } else {
                self.index(depth)?;
                if let Kind::Records(id) = kind {
                    self.field(id)?;
                }
                if borrowed { Op::RefIndex } else { Op::Index }
            };
            self.emit(op, slot, byte);
        }
        loop {
            let (prec, op, token) = match self.cur.peek().kind {
                K::Star => (3, Op::Mul, "*"),
                K::Slash => (3, Op::Div, "/"),
                K::Percent => (3, Op::Rem, "%"),
                K::Plus => (2, Op::Add, "+"),
                K::Minus => (2, Op::Sub, "-"),
                K::EqEq => (1, Op::Eq, "=="),
                K::BangEq => (1, Op::Ne, "!="),
                K::Lt => (1, Op::Lt, "<"),
                K::Le => (1, Op::Le, "<="),
                K::Gt => (1, Op::Gt, ">"),
                K::Ge => (1, Op::Ge, ">="),
                _ => break,
            };
            if prec < min {
                break;
            }
            let site = self.byte();
            self.cur.bump();
            self.text.push(' ');
            self.text.push_str(token);
            self.text.push(' ');
            self.expr(prec + 1, depth + 1)?;
            self.emit(op, 0, site);
        }
        Ok(())
    }
}
