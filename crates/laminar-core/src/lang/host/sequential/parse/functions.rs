//! Word functions use a separate namespace. Resolve calls after parsing all
//! bodies, so forward references and recursion use the same representation.
use super::{K, Kind, Op, ParseError, Parser, Result};
use crate::lang::Span;
use std::{
    collections::{BTreeMap, BTreeSet},
    fmt::Write as _,
};

#[derive(Default)]
pub(super) struct Functions {
    pub(super) module: Option<String>,
    definitions: BTreeMap<String, (u32, usize)>,
    calls: Vec<Call>,
}

impl Functions {
    // Identifiers never contain colons. A bare name inside a module therefore
    // has exactly one possible target, even when the root has the same name.
    fn qualify(&self, name: String) -> String {
        if let Some(module) = &self.module {
            format!("{module}::{name}")
        } else {
            name
        }
    }
}

struct Call {
    name: String,
    span: Span,
    arity: usize,
    pc: usize,
}

fn reserved(name: &str) -> bool {
    matches!(
        name,
        "fn" | "main"
            | "src"
            | "u8"
            | "N"
            | "Result"
            | "u32"
            | "_"
            | "let"
            | "mut"
            | "Vec"
            | "new"
            | "if"
            | "else"
            | "while"
            | "push"
            | "len"
            | "Ok"
            | "ensure"
            | "return"
    )
}

impl Parser<'_, '_> {
    pub(super) fn check_name(&self, name: &str, span: Span) -> Result<()> {
        if reserved(name)
            || self.locals[self.scope..].iter().any(|(s, _)| s == name)
            || (self.indent == 1
                && (self.symbols.contains_key(name) || self.cpu.as_deref() == Some(name)))
        {
            return Err(ParseError::new(
                span,
                format!("duplicate or reserved binding {name}"),
            ));
        }
        Ok(())
    }

    pub(super) fn local(&mut self, byte: u32) -> Result<()> {
        self.cur.bump();
        self.text.push_str("let ");
        let mutable = self.cur.at_ident("mut");
        if mutable {
            self.cur.bump();
            self.text.push_str("mut ");
        }
        let (name, span) = self.cur.expect_ident("local binding")?;
        self.check_name(&name, span)?;
        self.cur.expect(&K::Eq)?;
        write!(self.text, "{name} = ").unwrap();
        self.expr(0, 0)?;
        self.emit(Op::Bind, self.locals.len() as u32, byte);
        self.locals.push((name, Kind::Local(mutable)));
        Ok(())
    }

    // Scalar arguments are implicit in the arity. Only borrowed parameters
    // need metadata, so existing word functions keep their instruction triples.
    fn parameter(&mut self) -> Result<()> {
        let (name, site) = self.cur.expect_ident("parameter")?;
        self.check_name(&name, site)?;
        self.cur.expect(&K::Colon)?;
        if !self.locals.is_empty() {
            self.text.push_str(", ");
        }
        write!(self.text, "{name}: ").unwrap();
        let kind = if self.cur.at(&K::Amp) {
            let byte = self.byte();
            self.cur.bump();
            let (kind, op, ty) = if self.cur.at_ident("mut") {
                self.cur.bump();
                self.cur.expect_keyword("Vec")?;
                self.cur.expect(&K::Lt)?;
                self.cur.expect_keyword("u32")?;
                self.cur.expect(&K::Gt)?;
                (Kind::VectorRef, Op::VecParam, "&mut Vec<u32>")
            } else {
                self.cur.expect(&K::LBracket)?;
                let slice = if self.cur.at_ident("u8") {
                    self.cur.bump();
                    (Kind::Slice, Op::BytesParam, "&[u8]")
                } else {
                    self.cur.expect_keyword("u32")?;
                    (Kind::Slice, Op::WordsParam, "&[u32]")
                };
                self.cur.expect(&K::RBracket)?;
                slice
            };
            self.emit(op, self.locals.len() as u32, byte);
            self.text.push_str(ty);
            kind
        } else {
            self.cur.expect_keyword("u32")?;
            self.text.push_str("u32");
            Kind::Local(false)
        };
        self.locals.push((name, kind));
        Ok(())
    }

    pub(super) fn helpers(&mut self, entry: &str) -> Result<()> {
        self.helper = true;
        self.symbols.clear();
        self.cpu = None;
        let mut modules = BTreeSet::new();
        while !self.cur.at(&K::Eof) {
            self.text.push('\n');
            if !self.cur.at_ident("mod") {
                self.definition(entry)?;
                continue;
            }
            self.cur.bump();
            let (name, span) = self.cur.expect_ident("module name")?;
            if reserved(&name) || !modules.insert(name.clone()) {
                return Err(ParseError::new(
                    span,
                    format!("duplicate or reserved module {name}"),
                ));
            }
            self.cur.expect(&K::LBrace)?;
            if self.cur.at(&K::RBrace) {
                return Err(self.error("expected at least one function in module"));
            }
            writeln!(self.text, "mod {name} {{").unwrap();
            self.functions.module = Some(name);
            self.definition(entry)?;
            while self.cur.at_ident("fn") {
                self.text.push('\n');
                self.definition(entry)?;
            }
            self.cur.expect(&K::RBrace)?;
            self.functions.module = None;
            self.text.push_str("}\n");
        }
        for call in &self.functions.calls {
            let &(target, arity) = self.functions.definitions.get(&call.name).ok_or_else(|| {
                ParseError::new(call.span, format!("unknown function {}", call.name))
            })?;
            if call.arity != arity {
                return Err(ParseError::new(
                    call.span,
                    format!(
                        "{} expects {arity} arguments, got {}",
                        call.name, call.arity
                    ),
                ));
            }
            self.code[call.pc].arg = target;
        }
        self.cur.expect(&K::Eof)?;
        Ok(())
    }

    fn definition(&mut self, entry: &str) -> Result<()> {
        self.locals.clear();
        let byte = self.byte();
        self.cur.expect_keyword("fn")?;
        let (name, span) = self.cur.expect_ident("function name")?;
        let key = self.functions.qualify(name.clone());
        if reserved(&name) || key == entry || self.functions.definitions.contains_key(&key) {
            return Err(ParseError::new(
                span,
                format!("duplicate or reserved function {key}"),
            ));
        }
        self.cur.expect(&K::LParen)?;
        let margin = if self.functions.module.is_some() {
            "    "
        } else {
            ""
        };
        write!(self.text, "{margin}fn {name}(").unwrap();
        let pc = self.emit(Op::Function, 0, byte);
        if !self.cur.at(&K::RParen) {
            loop {
                self.parameter()?;
                if !self.cur.at(&K::Comma) {
                    break;
                }
                self.cur.bump();
            }
        }
        self.cur.expect(&K::RParen)?;
        self.cur.expect(&K::Arrow)?;
        self.cur.expect_keyword("u32")?;
        self.cur.expect(&K::LBrace)?;
        self.text.push_str(") -> u32 {\n");
        let arity = self.locals.len();
        self.code[pc].arg = arity as u32;
        self.functions.definitions.insert(key, (pc as u32, arity));
        if !self.statements()? {
            return Err(self.error("expected final return in word function"));
        }
        self.cur.expect(&K::RBrace)?;
        writeln!(self.text, "{margin}}}").unwrap();
        Ok(())
    }

    // Borrows are whole-variable call arguments only. The verifier checks the
    // complete signature and overlapping live arguments after call resolution.
    fn borrow_argument(&mut self) -> Result<()> {
        let byte = self.byte();
        let site = self.cur.expect(&K::Amp)?;
        let mutable = self.cur.at_ident("mut");
        if mutable {
            self.cur.bump();
        }
        let (name, slot, kind) = self.symbol()?;
        let op = match (kind, mutable) {
            (Kind::Input | Kind::Vector, false) => Op::Borrow,
            (Kind::Vector, true) => Op::BorrowMut,
            (Kind::Slice | Kind::VectorRef, false) => Op::Reborrow,
            (Kind::VectorRef, true) => Op::ReborrowMut,
            (Kind::Input | Kind::Slice, true) => {
                return Err(ParseError::new(
                    site,
                    "cannot borrow a shared slice mutably",
                ));
            }
            _ => {
                return Err(ParseError::new(
                    site,
                    "expected a byte slice or word vector",
                ));
            }
        };
        self.text.push_str(if mutable { "&mut " } else { "&" });
        self.text.push_str(&name);
        self.emit(op, slot, byte);
        Ok(())
    }

    // A qualified path without an argument list is an enum variant.
    pub(super) fn starts_call(&self) -> bool {
        self.cur.peek_next().kind == K::LParen
            || (self.cur.peek_next().kind == K::Colon
                && self.cur.peek_at(2).kind == K::Colon
                && self.cur.peek_at(4).kind == K::LParen)
    }

    pub(super) fn call(&mut self, byte: u32, depth: usize) -> Result<()> {
        let (head, span) = self.cur.expect_ident("function name")?;
        let name = if self.cur.at_colon_colon() {
            self.cur.bump_colon_colon()?;
            let (member, _) = self.cur.expect_ident("module function")?;
            write!(self.text, "{head}::{member}(").unwrap();
            format!("{head}::{member}")
        } else {
            write!(self.text, "{head}(").unwrap();
            self.functions.qualify(head)
        };
        self.cur.expect(&K::LParen)?;
        let mut arity = 0;
        if !self.cur.at(&K::RParen) {
            loop {
                if arity > 0 {
                    self.text.push_str(", ");
                }
                if self.cur.at(&K::Amp) {
                    self.borrow_argument()?;
                } else {
                    self.expr(0, depth + 1)?;
                }
                arity += 1;
                if !self.cur.at(&K::Comma) {
                    break;
                }
                self.cur.bump();
            }
        }
        self.cur.expect(&K::RParen)?;
        self.text.push(')');
        let pc = self.emit(Op::Call, 0, byte);
        self.functions.calls.push(Call {
            name,
            span,
            arity,
            pc,
        });
        Ok(())
    }
}
