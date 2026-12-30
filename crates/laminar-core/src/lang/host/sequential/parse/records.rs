//! Fixed-width host records. All fields are one word. A push evaluates all
//! fields before appending any of them, even when a field reads this vector.
use super::{K, Kind, Op, ParseError, Parser, Result, TokenCursor};
use std::{
    collections::{BTreeMap, BTreeSet},
    fmt::Write as _,
    sync::Arc,
};

#[derive(Default)]
pub(in crate::lang::host) struct Layouts {
    records: Vec<Record>,
    enums: BTreeMap<String, Vec<String>>,
    pub(super) text: String,
}

struct Record {
    name: String,
    fields: Vec<(String, String)>,
}

impl Layouts {
    pub(in crate::lang::host) fn parse(cur: &mut TokenCursor<'_>) -> Result<Self> {
        let mut layouts = Self::default();
        let mut names = BTreeSet::from(["u32".to_owned(), "Vec".to_owned()]);
        while cur.at_ident("enum") || cur.at_ident("struct") {
            let is_enum = cur.at_ident("enum");
            cur.bump();
            let (name, site) = cur.expect_ident("portable type name")?;
            if !names.insert(name.clone()) {
                return Err(ParseError::new(site, "duplicate portable type"));
            }
            cur.expect(&K::LBrace)?;
            let mut fields = Vec::new();
            let mut seen = BTreeSet::new();
            while !cur.at(&K::RBrace) {
                let (field, span) = cur.expect_ident("field or variant")?;
                if !seen.insert(field.clone()) {
                    return Err(ParseError::new(span, "duplicate field or variant"));
                }
                let ty = if is_enum {
                    String::new()
                } else {
                    cur.expect(&K::Colon)?;
                    let (ty, span) = cur.expect_ident("field type")?;
                    if ty != "u32" && !layouts.enums.contains_key(&ty) {
                        return Err(ParseError::new(
                            span,
                            "expected u32 or a previously declared fieldless enum",
                        ));
                    }
                    ty
                };
                fields.push((field, ty));
                if !cur.at(&K::Comma) {
                    break;
                }
                cur.bump();
            }
            cur.expect(&K::RBrace)?;
            if fields.is_empty() {
                return Err(ParseError::new(site, "empty portable type"));
            }
            if is_enum {
                let variants: Vec<_> = fields.into_iter().map(|(n, _)| n).collect();
                writeln!(layouts.text, "enum {name} {{ {} }}\n", variants.join(", ")).unwrap();
                layouts.enums.insert(name, variants);
            } else {
                writeln!(layouts.text, "struct {name} {{").unwrap();
                for (field, ty) in &fields {
                    writeln!(layouts.text, "    {field}: {ty},").unwrap();
                }
                layouts.text.push_str("}\n\n");
                layouts.records.push(Record { name, fields });
            }
        }
        Ok(layouts)
    }

    pub(in crate::lang::host) fn is_empty(&self) -> bool {
        self.text.is_empty()
    }
}

impl Parser<'_, '_> {
    pub(super) fn vector(&mut self, byte: u32, name: &str) -> Result<Kind> {
        self.cur.bump();
        self.cur.bump_colon_colon()?;
        let kind = if self.cur.at(&K::Lt) {
            self.cur.bump();
            let (ty, site) = self.cur.expect_ident("record type")?;
            let id = self
                .layouts
                .records
                .iter()
                .position(|r| r.name == ty)
                .ok_or_else(|| ParseError::new(site, "expected a portable record"))?;
            self.cur.expect(&K::Gt)?;
            self.cur.bump_colon_colon()?;
            self.emit(
                Op::Records,
                self.layouts.records[id].fields.len() as u32,
                byte,
            );
            self.line(&format!("let mut {name} = Vec::<{ty}>::new();"));
            Kind::Records(id)
        } else {
            self.emit(Op::Vector, 0, byte);
            self.line(&format!("let mut {name} = Vec::new();"));
            Kind::Vector
        };
        self.cur.expect_keyword("new")?;
        self.cur.expect(&K::LParen)?;
        self.cur.expect(&K::RParen)?;
        Ok(kind)
    }

    pub(super) fn variant(&mut self) -> Result<()> {
        let byte = self.byte();
        let (ty, site) = self.cur.expect_ident("enum type")?;
        let variants = self
            .layouts
            .enums
            .get(&ty)
            .ok_or_else(|| ParseError::new(site, format!("unknown enum {ty}")))?;
        self.cur.bump_colon_colon()?;
        let (variant, span) = self.cur.expect_ident("enum variant")?;
        let tag = variants
            .iter()
            .position(|v| v == &variant)
            .ok_or_else(|| ParseError::new(span, format!("unknown {ty} variant")))?;
        self.emit(Op::Constant, tag as u32, byte);
        write!(self.text, "{ty}::{variant}").unwrap();
        Ok(())
    }

    pub(super) fn record(&mut self, id: usize) -> Result<()> {
        let layouts = Arc::clone(&self.layouts);
        let record = &layouts.records[id];
        self.cur.expect_keyword(&record.name)?;
        self.cur.expect(&K::LBrace)?;
        write!(self.text, "{} {{ ", record.name).unwrap();
        for (j, (field, ty)) in record.fields.iter().enumerate() {
            if j > 0 {
                self.cur.expect(&K::Comma)?;
                self.text.push_str(", ");
            }
            self.cur.expect_keyword(field)?;
            self.cur.expect(&K::Colon)?;
            write!(self.text, "{field}: ").unwrap();
            if ty == "u32" {
                self.expr(0, 0)?;
            } else if self.cur.at_ident(ty) {
                self.variant()?;
            } else {
                return Err(self.error(&format!("expected {ty} variant")));
            }
        }
        if self.cur.at(&K::Comma) {
            self.cur.bump();
        }
        self.cur.expect(&K::RBrace)?;
        self.text.push_str(" }");
        Ok(())
    }

    pub(super) fn field(&mut self, id: usize) -> Result<()> {
        self.cur.expect(&K::Dot)?;
        let byte = self.byte();
        let (field, site) = self.cur.expect_ident("field")?;
        let fields = &self.layouts.records[id].fields;
        let offset = fields
            .iter()
            .position(|(n, _)| n == &field)
            .ok_or_else(|| ParseError::new(site, "unknown record field"))?;
        write!(self.text, ".{field}").unwrap();
        self.emit(Op::Constant, fields.len() as u32, byte);
        self.emit(Op::Mul, 0, byte);
        self.emit(Op::Constant, offset as u32, byte);
        self.emit(Op::Add, 0, byte);
        Ok(())
    }
}
