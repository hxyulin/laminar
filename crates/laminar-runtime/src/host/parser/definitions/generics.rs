//! Decode generic templates, exports and the fragments used during expansion.
//! The AST retains source names, spans and literal values from checked tokens.

mod expressions;

use std::collections::BTreeSet;

use laminar_core::lang::{
    ComptimeBinding, ComptimeExpr, ComptimeIterable, DimParam, ExportItem, FnTypeSig,
    KernelExportSpec, KernelGenericParam, KernelGenericParamKind as ParamKind, KernelTemplateDef,
    parser::{DefinitionInput, GenericRequest, ParsedGeneric},
};

use super::{
    CLOSE, COMPTIME, Decoder, INLINE, K, NAME, OPEN, PARAM, PARAM_END, ParseError, RETURN, UNIFORM,
    WordExecutable, invalid, scalar,
};

const KERNEL: u32 = 97;
const KIND: u32 = 98;
const DIMENSION: u32 = 99;
const ARGS: u32 = 100;
const ARGS_END: u32 = 101;
const EXPORT: u32 = 115;
const ALIAS: u32 = 116;
const SEMI: u32 = 117;
const FOR: u32 = 118;
const IF: u32 = 119;
const ELSE: u32 = 120;
const BINDING: u32 = 121;
const TUPLE: u32 = 122;
const TUPLE_END: u32 = 123;
const IN: u32 = 124;
const LIST: u32 = 125;
const LIST_END: u32 = 126;
const TUPLE_LIST: u32 = 127;
const EXCLUSIVE: u32 = 128;
const INCLUSIVE: u32 = 129;

impl WordExecutable {
    /// Read one template, export tree, compile-time expression or loop header.
    pub fn parse_generic(
        &self,
        input: DefinitionInput<'_>,
        request: GenericRequest,
    ) -> Result<(ParsedGeneric, usize), ParseError> {
        let mode = match request {
            GenericRequest::Template => 16,
            GenericRequest::Export => 17,
            GenericRequest::Expression => 18,
            GenericRequest::Loop => 19,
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
                GenericRequest::Template => ParsedGeneric::Template(d.template()?),
                GenericRequest::Export => ParsedGeneric::Export(d.export()?),
                GenericRequest::Expression => ParsedGeneric::Expression(d.expr()?),
                GenericRequest::Loop => {
                    let (binding, iter) = d.loop_header()?;
                    ParsedGeneric::Loop(binding, iter)
                }
            };
            if issue != 0 || !d.events.is_empty() || d.pos != tokens.len() {
                return Err(invalid("trailing generic data"));
            }
            Ok(result)
        })
    }
}

impl Decoder<'_, '_> {
    fn punctuation(&mut self, tag: u32, kind: &K) -> Result<(), ParseError> {
        self.event(tag)?;
        self.expect(kind)
    }

    // The template preserves its original attributes, argument list and body
    // for specialization. Check that events cannot skip a following template.
    fn balanced(&mut self, open: &K, close: &K, end_tag: Option<u32>) -> Result<(), ParseError> {
        self.expect(open)?;
        let mut depth = 1usize;
        while depth != 0 {
            let token = self.tokens.get(self.pos).ok_or_else(|| self.missing())?;
            if token.kind == *open {
                depth += 1;
            } else if token.kind == *close {
                depth -= 1;
                if depth == 0
                    && let Some(tag) = end_tag
                {
                    self.event(tag)?;
                }
            }
            self.pos += 1;
        }
        Ok(())
    }

    fn template(&mut self) -> Result<KernelTemplateDef, ParseError> {
        while self.consume(&K::Hash) {
            self.balanced(&K::LBracket, &K::RBracket, None)?;
        }
        self.keyword(KERNEL, "kernel")?;
        let (name, _) = self.ident(NAME)?;
        self.expect(&K::Lt)?;
        let mut params = Vec::new();
        let mut dim_params = Vec::new();
        let mut seen = BTreeSet::new();
        while !self.consume(&K::Gt) {
            let comptime = self.peek() == Some(COMPTIME);
            if comptime {
                self.keyword(COMPTIME, "comptime")?;
            }
            let (key, span) = self.ident(PARAM)?;
            if !seen.insert(key) {
                return Err(ParseError::new(
                    span,
                    format!("duplicate generic parameter `{key}`"),
                ));
            }
            self.expect(&K::Colon)?;
            if let Some(kind) = self.param_kind(key, comptime)? {
                let default = if self.consume(&K::Eq) {
                    Some(self.expr()?)
                } else {
                    None
                };
                params.push(KernelGenericParam {
                    name: key.into(),
                    kind,
                    default,
                });
            } else {
                let default = if self.consume(&K::Eq) {
                    if self.issue == 32 && self.events.is_empty() {
                        return Err(ParseError::new(
                            self.site.span,
                            format!(
                                "expected integer default for dim parameter `{key}`, found {}",
                                self.site.kind.describe()
                            ),
                        ));
                    }
                    self.event(DIMENSION)?;
                    let K::Int(n) = self.take()?.kind else {
                        return Err(invalid("invalid dimension default"));
                    };
                    Some(n)
                } else {
                    None
                };
                dim_params.push(DimParam {
                    name: key.into(),
                    default,
                });
            }
            if !self.consume(&K::Comma) {
                self.expect(&K::Gt)?;
                break;
            }
        }
        if self.peek() == Some(ARGS) {
            self.event(ARGS)?;
            if self.issue == 34 && self.events.is_empty() {
                return Err(ParseError::new(
                    self.site.span,
                    format!("unterminated parameter list in generic kernel `{name}`"),
                ));
            }
            self.balanced(&K::LParen, &K::RParen, Some(ARGS_END))?;
        }
        self.event(OPEN)?;
        if self.issue == 36 && self.events.is_empty() {
            let span = self.take()?.span;
            return Err(ParseError::new(
                span,
                format!("unterminated body `{{` in generic kernel `{name}`"),
            ));
        }
        self.balanced(&K::LBrace, &K::RBrace, Some(CLOSE))?;
        Ok(KernelTemplateDef {
            name: name.into(),
            params,
            dim_params,
            source: self.input.source_range(0, self.pos - 1)?,
            start_line: self.tokens[0].span.line,
        })
    }

    fn param_kind(&mut self, key: &str, comptime: bool) -> Result<Option<ParamKind>, ParseError> {
        if comptime && matches!(self.peek(), Some(INLINE | UNIFORM)) {
            return Ok(Some(ParamKind::ComptimeFn(self.signature()?)));
        }
        let (kind, span) = self.ident(KIND)?;
        Ok(Some(match (comptime, kind) {
            (false, "dim") => return Ok(None),
            (false, "dtype") => ParamKind::Dtype,
            (false, "Codec") => ParamKind::Codec,
            (true, "u32") => ParamKind::ComptimeU32,
            (true, "i64") => ParamKind::ComptimeI64,
            (true, "bool") => ParamKind::ComptimeBool,
            (true, "str") => ParamKind::ComptimeStr,
            (true, "ident") => ParamKind::ComptimeIdent,
            (true, "dtype") => {
                return Err(ParseError::new(
                    span,
                    "use `T: dtype` without `comptime` prefix for dtype parameters",
                ));
            }
            (true, "Codec") => {
                return Err(ParseError::new(
                    span,
                    "use `W: Codec` without `comptime` prefix for codec parameters",
                ));
            }
            (false, other) => {
                return Err(ParseError::new(
                    span,
                    format!(
                        "unknown generic parameter kind `{other}`; expected `dtype`, `Codec`, `dim`, or `comptime {key}: u32|i64|bool|str|ident|fn(...)`"
                    ),
                ));
            }
            (true, other) => {
                return Err(ParseError::new(
                    span,
                    format!(
                        "unknown comptime parameter type `{other}`; expected `u32`, `i64`, `bool`, `str`, `ident`, or `fn(...)`"
                    ),
                ));
            }
        }))
    }

    fn signature(&mut self) -> Result<FnTypeSig, ParseError> {
        let is_uniform = self.peek() == Some(UNIFORM);
        if is_uniform {
            self.keyword(UNIFORM, "uniform")?;
        } else {
            self.event(INLINE)?;
        }
        self.expect(&K::Ident("fn".into()))?;
        self.expect(&K::LParen)?;
        let mut params = Vec::new();
        while !self.consume(&K::RParen) {
            params.push(self.parameter()?.canonical_label());
            self.event(PARAM_END)?;
            if !self.consume(&K::Comma) {
                self.expect(&K::RParen)?;
                break;
            }
        }
        let ret = if self.consume(&K::Arrow) {
            let (ty, site) = self.ident(RETURN)?;
            if !scalar(ty) {
                return Err(ParseError::new(
                    site,
                    format!("unknown function return type `{ty}`"),
                ));
            }
            Some(ty.into())
        } else {
            None
        };
        Ok(FnTypeSig {
            is_uniform,
            params,
            ret,
        })
    }

    fn expr_list(&mut self, close: &K) -> Result<Vec<ComptimeExpr>, ParseError> {
        let mut values = Vec::new();
        while !self.tokens.get(self.pos).is_some_and(|t| &t.kind == close) {
            values.push(self.expr()?);
            if !self.consume(&K::Comma) {
                break;
            }
        }
        Ok(values)
    }

    fn loop_header(&mut self) -> Result<(ComptimeBinding, ComptimeIterable), ParseError> {
        let binding = if self.peek() == Some(TUPLE) {
            self.punctuation(TUPLE, &K::LParen)?;
            let mut names = Vec::new();
            while self.peek() != Some(TUPLE_END) {
                names.push(self.ident(BINDING)?.0.into());
                if !self.consume(&K::Comma) {
                    break;
                }
            }
            self.punctuation(TUPLE_END, &K::RParen)?;
            if names.is_empty() {
                return Err(ParseError::new(
                    self.tokens[self.pos - 1].span,
                    "tuple binding in `for comptime` cannot be empty",
                ));
            }
            ComptimeBinding::Tuple(names)
        } else {
            ComptimeBinding::Single(self.ident(BINDING)?.0.into())
        };
        self.keyword(IN, "in")?;
        let iter = match self.peek() {
            Some(LIST) => {
                self.punctuation(LIST, &K::LBracket)?;
                let values = self.expr_list(&K::RBracket)?;
                self.punctuation(LIST_END, &K::RBracket)?;
                ComptimeIterable::List(values)
            }
            Some(TUPLE_LIST) => {
                self.punctuation(TUPLE_LIST, &K::LBracket)?;
                let mut rows = Vec::new();
                while self.peek() != Some(LIST_END) {
                    self.punctuation(TUPLE, &K::LParen)?;
                    rows.push(self.expr_list(&K::RParen)?);
                    self.punctuation(TUPLE_END, &K::RParen)?;
                    if !self.consume(&K::Comma) {
                        break;
                    }
                }
                self.punctuation(LIST_END, &K::RBracket)?;
                if rows.is_empty() {
                    return Err(invalid("empty tuple list"));
                }
                ComptimeIterable::TupleList(rows)
            }
            _ => {
                let start = self.expr()?;
                let inclusive = self.peek() == Some(INCLUSIVE);
                self.punctuation(if inclusive { INCLUSIVE } else { EXCLUSIVE }, &K::Dot)?;
                self.expect(&K::Dot)?;
                if inclusive {
                    self.expect(&K::Eq)?;
                }
                let end = self.expr()?;
                if inclusive {
                    ComptimeIterable::Inclusive { start, end }
                } else {
                    ComptimeIterable::Exclusive { start, end }
                }
            }
        };
        Ok((binding, iter))
    }

    fn spec(&mut self, doc: Option<String>) -> Result<ExportItem, ParseError> {
        let (name, span) = self.ident(EXPORT)?;
        if name != "export" {
            return Err(invalid("expected export keyword"));
        }
        let (template, _) = self.ident(NAME)?;
        let args = if self.consume(&K::Lt) {
            let args = self.expr_list(&K::Gt)?;
            self.expect(&K::Gt)?;
            args
        } else {
            Vec::new()
        };
        let alias = if self.peek() == Some(ALIAS) {
            self.keyword(ALIAS, "as")?;
            Some(self.expr()?)
        } else {
            None
        };
        self.punctuation(SEMI, &K::Semi)?;
        Ok(ExportItem::Export(KernelExportSpec {
            doc,
            template: template.into(),
            args,
            alias,
            line: span.line,
            col: span.col,
        }))
    }

    fn condition(&mut self) -> Result<ComptimeExpr, ParseError> {
        self.keyword(IF, "if")?;
        let cond = self.expr()?;
        self.punctuation(OPEN, &K::LBrace)?;
        Ok(cond)
    }

    // Keep nesting on an explicit stack. An "else if" becomes one child
    // in the else branch and shares its closing brace with its parent.
    fn export(&mut self) -> Result<ExportItem, ParseError> {
        let mut body = Vec::new();
        let mut stack = Vec::new();
        loop {
            let mut item = if self.peek() == Some(CLOSE) {
                self.punctuation(CLOSE, &K::RBrace)?;
                let Some((parent, frame)) = stack.pop() else {
                    return Err(invalid("unmatched export brace"));
                };
                let children = std::mem::replace(&mut body, parent);
                match frame {
                    Frame::For(binding, iter) => ExportItem::ForComptime {
                        binding,
                        iter,
                        body: children,
                    },
                    Frame::If(cond) if self.peek() == Some(ELSE) => {
                        self.keyword(ELSE, "else")?;
                        let parent = std::mem::take(&mut body);
                        if self.peek() == Some(IF) {
                            let child = self.condition()?;
                            stack.push((parent, Frame::Chain(cond, children)));
                            stack.push((Vec::new(), Frame::If(child)));
                        } else {
                            self.punctuation(OPEN, &K::LBrace)?;
                            stack.push((parent, Frame::Else(cond, children)));
                        }
                        continue;
                    }
                    Frame::If(cond) => ExportItem::ComptimeIf {
                        cond,
                        then_body: children,
                        else_body: Vec::new(),
                    },
                    Frame::Else(cond, then_body) => ExportItem::ComptimeIf {
                        cond,
                        then_body,
                        else_body: children,
                    },
                    Frame::Chain(..) => return Err(invalid("invalid conditional chain")),
                }
            } else {
                let doc = self.doc("export")?;
                if let Some(tag @ (FOR | COMPTIME)) = self.peek() {
                    if doc.is_some() {
                        let label = if tag == FOR {
                            "for comptime"
                        } else {
                            "comptime if"
                        };
                        return Err(ParseError::new(
                            self.take()?.span,
                            format!("`#[doc(...)]` is not supported on `{label}` blocks"),
                        ));
                    }
                    let frame = if tag == FOR {
                        self.keyword(FOR, "for")?;
                        self.expect(&K::Ident("comptime".into()))?;
                        let (binding, iter) = self.loop_header()?;
                        self.punctuation(OPEN, &K::LBrace)?;
                        Frame::For(binding, iter)
                    } else {
                        self.keyword(COMPTIME, "comptime")?;
                        Frame::If(self.condition()?)
                    };
                    stack.push((std::mem::take(&mut body), frame));
                    continue;
                }
                self.spec(doc)?
            };
            while matches!(stack.last(), Some((_, Frame::Chain(..)))) {
                let Some((parent, Frame::Chain(cond, then_body))) = stack.pop() else {
                    unreachable!()
                };
                body = parent;
                item = ExportItem::ComptimeIf {
                    cond,
                    then_body,
                    else_body: vec![item],
                };
            }
            if stack.is_empty() {
                return Ok(item);
            }
            body.push(item);
        }
    }
}

enum Frame {
    For(ComptimeBinding, ComptimeIterable),
    If(ComptimeExpr),
    Else(ComptimeExpr, Vec<ExportItem>),
    Chain(ComptimeExpr, Vec<ExportItem>),
}
