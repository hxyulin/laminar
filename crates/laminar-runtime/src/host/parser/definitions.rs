//! Decode v7 function and codec events. The parser chooses each declaration,
//! parameter form and body extent. Convert values in source order so an earlier
//! type or constant error wins over a later syntax error.

mod generics;

use std::collections::BTreeSet;

use laminar_core::lang::{
    CodecCompanion, CodecDef, FnDef, FnKind, FnParam, FnParamType,
    generics::is_valid_lam_dtype,
    parser::{
        DefinitionConstant, DefinitionInput, DefinitionRequest, ParsedDefinition, parse_arg_role,
    },
    v2::parse::CTA_ONLY_KEYWORDS,
};

use super::{K, ParseError, Span, Token, WordExecutable, invalid};

const BEGIN: u32 = 66;
const ATTR: u32 = 67;
const DOC: u32 = 68;
const INLINE: u32 = 69;
const UNIFORM: u32 = 70;
const COMPTIME: u32 = 71;
const NAME: u32 = 72;
const PARAM: u32 = 73;
const AMP: u32 = 74;
const MUT: u32 = 75;
const SCALAR: u32 = 76;
const BUFFER: u32 = 77;
const FRAG: u32 = 78;
const ELEMENT: u32 = 79;
const ROWS: u32 = 80;
const COLS: u32 = 81;
const PARAM_END: u32 = 82;
const RETURN: u32 = 83;
const OPEN: u32 = 84;
const CLOSE: u32 = 85;
const CODEC: u32 = 86;
const STORAGE: u32 = 87;
const GROUP: u32 = 88;
const ELEMS: u32 = 89;
const COMPANIONS: u32 = 90;
const UNKNOWN: u32 = 91;
const STORAGE_TYPE: u32 = 92;
const CONSTANT: u32 = 93;
const ROLE: u32 = 94;
const COMPANION: u32 = 95;
const COMPANION_TYPE: u32 = 96;

impl WordExecutable {
    /// Parse one complete function or codec, including its documentation.
    /// The returned token count ends immediately after the closing brace.
    pub fn parse_definition(
        &self,
        input: DefinitionInput<'_>,
        request: DefinitionRequest,
    ) -> Result<(ParsedDefinition, usize), ParseError> {
        let mode = match request {
            DefinitionRequest::Function => 14,
            DefinitionRequest::Codec => 15,
        };
        self.parse_fragment(input.tokens, mode, |tokens, events, issue, site| {
            let mut d = Decoder {
                input: &input,
                tokens,
                events,
                pos: 0,
                issue,
                site,
            };
            let result = match request {
                DefinitionRequest::Function => ParsedDefinition::Function(d.function()?),
                DefinitionRequest::Codec => ParsedDefinition::Codec(d.codec()?),
            };
            if issue != 0 || !d.events.is_empty() || d.pos != tokens.len() {
                return Err(invalid("trailing definition data"));
            }
            Ok(result)
        })
    }
}

struct Decoder<'a, 'src> {
    input: &'a DefinitionInput<'src>,
    tokens: &'a [Token],
    events: &'a [[u32; 2]],
    pos: usize,
    issue: u32,
    site: &'a Token,
}

impl<'a> Decoder<'a, '_> {
    fn peek(&self) -> Option<u32> {
        self.events.first().map(|e| e[0])
    }

    fn missing(&self) -> ParseError {
        if !self.events.is_empty() {
            return invalid("misplaced definition event");
        }
        let expected = match self.issue {
            1 => "`,`",
            2 => "`)`",
            3 => "`<`",
            4 => "`[`",
            5 => "`]`",
            6 => "`>`",
            7 => "`(`",
            8 => "`:`",
            9 => "attribute name",
            10 => "doc string",
            11 => "`fn`",
            12 => "function name",
            13 => "parameter name",
            14 => "function parameter type",
            15 => "buffer element type",
            16 => "fragment element type",
            17 => "return type",
            18 | 35 => "`{`",
            20 => "`codec`",
            21 => "codec name",
            23 => "codec field or method",
            24 => "codec storage dtype",
            25 => "companion buffer role (`weight`, `meta`, `act`, ...)",
            26 => "companion parameter name",
            27 => "companion dtype",
            28 => "`kernel`",
            29 => "generic kernel template name",
            30 => "generic parameter name",
            31 => "generic parameter kind",
            33 => "function return type",
            37 => "comptime expression",
            38 => "`}`",
            39 => "`else`",
            40 => "associated member name",
            41 => "`;`",
            42 => "`export`, `for comptime`, or `comptime if`",
            43 => "`comptime`",
            44 => "`if`",
            45 => "comptime loop variable name",
            46 => "`in`",
            47 => "`.`",
            _ => return invalid("incomplete definition"),
        };
        ParseError::new(
            self.site.span,
            format!("expected {expected}, found {}", self.site.kind.describe()),
        )
    }

    fn event(&mut self, tag: u32) -> Result<(), ParseError> {
        let Some((&[kind, index], rest)) = self.events.split_first() else {
            return Err(self.missing());
        };
        if kind != tag || index as usize != self.pos || self.pos > self.tokens.len() {
            return Err(invalid("misplaced definition event"));
        }
        self.events = rest;
        Ok(())
    }

    fn take(&mut self) -> Result<&'a Token, ParseError> {
        let token = self.tokens.get(self.pos).ok_or_else(|| self.missing())?;
        self.pos += 1;
        Ok(token)
    }

    fn ident(&mut self, tag: u32) -> Result<(&'a str, Span), ParseError> {
        self.event(tag)?;
        let token = self.take()?;
        let K::Ident(name) = &token.kind else {
            return Err(invalid("expected definition identifier"));
        };
        Ok((name, token.span))
    }

    fn keyword(&mut self, tag: u32, keyword: &str) -> Result<(), ParseError> {
        if self.ident(tag)?.0 != keyword {
            return Err(invalid("incorrect definition keyword"));
        }
        Ok(())
    }

    fn consume(&mut self, kind: &K) -> bool {
        if self.tokens.get(self.pos).is_some_and(|t| &t.kind == kind) {
            self.pos += 1;
            true
        } else {
            false
        }
    }

    fn expect(&mut self, kind: &K) -> Result<(), ParseError> {
        if !self.consume(kind) {
            return Err(self.missing());
        }
        Ok(())
    }

    fn doc(&mut self, item: &str) -> Result<Option<String>, ParseError> {
        self.event(BEGIN)?;
        let mut doc: Option<String> = None;
        let subject = if item == "export" {
            "statements"
        } else {
            "definitions"
        };
        while self.consume(&K::Hash) {
            let hash = self.tokens[self.pos - 1].span;
            self.expect(&K::LBracket)?;
            let (attr, span) = self.ident(ATTR)?;
            if attr != "doc" {
                return Err(ParseError::new(
                    span,
                    format!(
                        "only `#[doc(\"...\")]` is supported on `{item}` {subject} (found `#[{attr}]`)"
                    ),
                ));
            }
            if doc
                .as_ref()
                .is_some_and(|s| !s.is_empty() || item == "export")
            {
                return Err(ParseError::new(
                    hash,
                    format!("duplicate `#[doc(...)]` attribute on `{item}`"),
                ));
            }
            self.expect(&K::LParen)?;
            self.event(DOC)?;
            let K::String(text) = &self.take()?.kind else {
                return Err(invalid("expected doc string"));
            };
            doc = Some(text.clone());
            self.expect(&K::RParen)?;
            self.expect(&K::RBracket)?;
        }
        Ok(doc)
    }

    fn function(&mut self) -> Result<FnDef, ParseError> {
        let start = self.pos;
        let doc = self.doc("fn")?.unwrap_or_default();
        let kind = match self.peek() {
            Some(INLINE) => {
                self.event(INLINE)?;
                FnKind::Inline
            }
            Some(UNIFORM) => {
                self.keyword(UNIFORM, "uniform")?;
                FnKind::Uniform
            }
            Some(COMPTIME) => {
                self.keyword(COMPTIME, "comptime")?;
                FnKind::Comptime
            }
            _ => return Err(self.missing()),
        };
        self.expect(&K::Ident("fn".into()))?;
        let (name, span) = self.ident(NAME)?;
        let mut params = Vec::new();
        let mut seen = BTreeSet::new();
        self.expect(&K::LParen)?;
        while !self.consume(&K::RParen) {
            let (param, site) = self.ident(PARAM)?;
            if !seen.insert(param) {
                return Err(ParseError::new(
                    site,
                    format!(
                        "duplicate parameter `{param}` in `{}` `{name}`",
                        kind.as_str()
                    ),
                ));
            }
            self.expect(&K::Colon)?;
            let ty = self.parameter()?;
            self.event(PARAM_END)?;
            if kind == FnKind::Comptime && ty.is_by_ref() {
                return Err(ParseError::new(
                    site,
                    format!(
                        "`comptime fn {name}` parameter `{param}` cannot be a buffer or `&mut` reference"
                    ),
                ));
            }
            params.push(FnParam {
                name: param.into(),
                ty,
            });
            if !self.consume(&K::Comma) {
                self.expect(&K::RParen)?;
                break;
            }
        }

        let ret_type = if self.consume(&K::Arrow) {
            let (ty, site) = self.ident(RETURN)?;
            if !scalar(ty) {
                return Err(ParseError::new(
                    site,
                    format!("unknown return type `{ty}` on `{}` `{name}`", kind.as_str()),
                ));
            }
            Some(ty.into())
        } else {
            if kind == FnKind::Comptime {
                return Err(ParseError::new(
                    span,
                    format!(
                        "`comptime fn {name}` must declare an explicit return type (`-> u32`, ...)"
                    ),
                ));
            }
            None
        };
        let open = self.pos;
        self.event(OPEN)?;
        self.expect(&K::LBrace)?;
        let close = self.body(open, name, kind)?;
        Ok(FnDef {
            doc,
            name: name.into(),
            kind,
            params,
            ret_type,
            source: self.input.source_range(start, close)?,
            body_source: self.input.source_range(open, close)?,
            start_line: self.tokens[start].span.line,
            body_start_line: self.tokens[open].span.line,
        })
    }

    fn body(&mut self, open: usize, name: &str, kind: FnKind) -> Result<usize, ParseError> {
        if self.issue == 19 && self.events.is_empty() {
            return Err(ParseError::new(
                self.tokens[open].span,
                format!("unterminated body `{{` in `{}` `{name}`", kind.as_str()),
            ));
        }
        let Some(&[CLOSE, end]) = self.events.first() else {
            return Err(self.missing());
        };
        let close = end as usize;
        let body = self
            .tokens
            .get(self.pos..close)
            .ok_or_else(|| invalid("invalid function body extent"))?;
        self.pos = close;
        self.event(CLOSE)?;
        self.expect(&K::RBrace)?;
        let mut depth = 0_usize;
        for tok in body {
            match &tok.kind {
                K::LBrace => depth += 1,
                K::RBrace => {
                    depth = depth
                        .checked_sub(1)
                        .ok_or_else(|| invalid("extra function brace"))?;
                }
                K::Ident(kw)
                    if kind == FnKind::Inline && CTA_ONLY_KEYWORDS.contains(&kw.as_str()) =>
                {
                    return Err(ParseError::new(
                        tok.span,
                        format!(
                            "CTA-collective construct `{kw}` is not allowed inside plain `fn {name}`; declare it as `uniform fn {name}` instead"
                        ),
                    ));
                }
                _ => {}
            }
        }
        if depth != 0 {
            return Err(invalid("unbalanced function body"));
        }
        Ok(close)
    }

    fn parameter(&mut self) -> Result<FnParamType, ParseError> {
        let reference = self.peek() == Some(AMP);
        if reference {
            self.event(AMP)?;
            self.expect(&K::Amp)?;
        }
        let mutable = self.peek() == Some(MUT);
        if mutable {
            self.keyword(MUT, "mut")?;
        }
        let Some(tag @ (SCALAR | BUFFER | FRAG)) = self.peek() else {
            return Err(self.missing());
        };
        let (base, span) = self.ident(tag)?;
        if tag == SCALAR {
            if !scalar(base) {
                return Err(ParseError::new(
                    span,
                    format!("unknown function parameter type `{base}`"),
                ));
            }
            return match (reference, mutable) {
                (true, true) => Ok(FnParamType::MutScalar(base.into())),
                (false, true) => Err(ParseError::new(
                    span,
                    format!("use `&mut {base}` for mutable reference parameters"),
                )),
                _ => Ok(FnParamType::Scalar(base.into())),
            };
        }
        let label = match (tag, base) {
            (BUFFER, "global" | "shared" | "local" | "constant") => "buffer",
            (FRAG, "frag" | "Frag") => "fragment",
            _ => return Err(invalid("invalid parameter base")),
        };
        self.expect(&K::Lt)?;
        let (elem, site) = self.ident(ELEMENT)?;
        if !is_valid_lam_dtype(elem) {
            return Err(ParseError::new(
                site,
                format!("unknown {label} element dtype `{elem}`"),
            ));
        }
        let result = if tag == BUFFER {
            FnParamType::BufRef {
                space: base.into(),
                elem: elem.into(),
                mutable,
            }
        } else {
            self.expect(&K::Comma)?;
            let rows = self.constant(ROWS, DefinitionConstant::Rows)?;
            self.expect(&K::Comma)?;
            let cols = self.constant(COLS, DefinitionConstant::Cols)?;
            FnParamType::FragRef {
                elem: elem.into(),
                mutable,
                rows: u8::try_from(rows).map_err(|_| invalid("invalid rows"))?,
                cols: u8::try_from(cols).map_err(|_| invalid("invalid cols"))?,
            }
        };
        self.expect(&K::Gt)?;
        Ok(result)
    }

    fn constant(&mut self, tag: u32, kind: DefinitionConstant) -> Result<u32, ParseError> {
        self.event(tag)?;
        let (value, end) = self.input.constant(self.pos, kind)?;
        if end <= self.pos || end > self.tokens.len() {
            return Err(invalid("invalid definition constant extent"));
        }
        self.pos = end;
        Ok(value)
    }

    fn codec(&mut self) -> Result<CodecDef, ParseError> {
        let doc = self.doc("codec")?.unwrap_or_default();
        self.keyword(CODEC, "codec")?;
        let (name, span) = self.ident(NAME)?;
        let open = self.pos;
        self.event(OPEN)?;
        self.expect(&K::LBrace)?;
        let mut fields = BTreeSet::new();
        let mut methods = Vec::new();
        let mut names = BTreeSet::new();
        let mut storage = None;
        let mut group_size = 1;
        let mut elems_per_word = 1;
        let mut companions = Vec::new();
        loop {
            let tag = match self.peek() {
                Some(CLOSE) => break,
                Some(BEGIN) => {
                    methods.push(self.method(name, &mut names)?);
                    continue;
                }
                Some(tag @ STORAGE..=UNKNOWN) => tag,
                None if self.issue == 22 => {
                    return Err(ParseError::new(
                        self.tokens[open].span,
                        format!("unterminated `codec {name}` body"),
                    ));
                }
                _ => return Err(self.missing()),
            };
            let (field, site) = self.ident(tag)?;
            self.expect(&K::Colon)?;
            if !fields.insert(field) {
                return Err(ParseError::new(
                    site,
                    format!("duplicate `{field}` field in `codec {name}`"),
                ));
            }
            match (tag, field) {
                (STORAGE, "storage") => {
                    let (ty, loc) = self.ident(STORAGE_TYPE)?;
                    if !is_valid_lam_dtype(ty) {
                        return Err(ParseError::new(
                            loc,
                            format!("unknown codec storage dtype `{ty}`"),
                        ));
                    }
                    storage = Some(ty.into());
                }
                (GROUP, "group_size") | (ELEMS, "elems_per_word") => {
                    let (target, kind) = if tag == GROUP {
                        (&mut group_size, DefinitionConstant::GroupSize)
                    } else {
                        (&mut elems_per_word, DefinitionConstant::ElemsPerWord)
                    };
                    *target = self.constant(CONSTANT, kind)?;
                    if *target == 0 {
                        return Err(ParseError::new(
                            site,
                            format!("codec `{field}` must be >= 1"),
                        ));
                    }
                }
                (COMPANIONS, "companions") => companions = self.companions(name)?,
                (UNKNOWN, _) => {
                    return Err(ParseError::new(
                        site,
                        format!(
                            "unknown `codec {name}` field `{field}`; expected `storage`, `group_size`, `elems_per_word`, `companions`, or `fn`"
                        ),
                    ));
                }
                _ => return Err(invalid("incorrect codec field tag")),
            }
            if !self.consume(&K::Comma) {
                self.consume(&K::Semi);
            }
        }
        let close = self.pos;
        self.event(CLOSE)?;
        self.expect(&K::RBrace)?;
        let storage = storage.ok_or_else(|| {
            ParseError::new(
                span,
                format!("`codec {name}` is missing required field `storage: <dtype>,`"),
            )
        })?;
        Ok(CodecDef {
            doc,
            name: name.into(),
            storage,
            group_size,
            elems_per_word,
            companions,
            methods,
            source: self.input.source_range(0, close)?,
            start_line: self.tokens[0].span.line,
        })
    }

    fn method(&mut self, codec: &str, names: &mut BTreeSet<String>) -> Result<FnDef, ParseError> {
        let method = self.function()?;
        if !names.insert(method.name.clone()) {
            return Err(ParseError::new(
                Span {
                    line: method.start_line.max(1),
                    col: 1,
                },
                format!("duplicate method `{}` in `codec {codec}`", method.name),
            ));
        }
        Ok(method)
    }

    fn companions(&mut self, codec: &str) -> Result<Vec<CodecCompanion>, ParseError> {
        let mut names = BTreeSet::new();
        let mut companions = Vec::new();
        self.expect(&K::LParen)?;
        while !self.consume(&K::RParen) {
            let (role, span) = self.ident(ROLE)?;
            let role = parse_arg_role(role, span)?;
            let (name, site) = self.ident(COMPANION)?;
            if !names.insert(name) {
                return Err(ParseError::new(
                    site,
                    format!("duplicate companion `{name}` in `codec {codec}`"),
                ));
            }
            self.expect(&K::Colon)?;
            let (ty, loc) = self.ident(COMPANION_TYPE)?;
            if !is_valid_lam_dtype(ty) {
                return Err(ParseError::new(
                    loc,
                    format!("unknown companion dtype `{ty}` in `codec {codec}`"),
                ));
            }
            companions.push(CodecCompanion {
                role,
                name: name.into(),
                encoding: ty.into(),
            });
            if !self.consume(&K::Comma) {
                self.expect(&K::RParen)?;
                break;
            }
        }
        Ok(companions)
    }
}

fn scalar(name: &str) -> bool {
    matches!(name, "bool" | "str" | "dtype" | "ident") || is_valid_lam_dtype(name)
}
