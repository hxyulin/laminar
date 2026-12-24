//! Dataflow `graph`, `type` alias, and `rewrite` rule parsers.

use std::collections::{BTreeMap, BTreeSet};

use crate::dsl::ArgRole;

use super::{
    super::{
        ParseError, Span,
        cursor::{arg_role_keyword, is_arg_role_keyword, parse_arg_role, parse_encoding},
        graph_ast::{
            GraphAttrValue, GraphBinSugar, GraphDef, GraphParam, GraphStmt, GraphTypeRef,
            PatternExpr, RewriteCmpOp, RewriteDef, RewriteGuard, RewriteParam, RewriteParamType,
            TypeAliasDef,
        },
        lexer::TokenKind,
        types::TensorType,
    },
    KernelAttrs, Parser,
};

impl Parser {
    pub(super) fn parse_graph_type_ref(&mut self) -> Result<GraphTypeRef, ParseError> {
        if self.cur().at_ident("Tensor") {
            return Ok(GraphTypeRef::Tensor(self.parse_tensor_type()?));
        }
        let (name, _) = self.cur().expect_ident("tensor type or type alias")?;
        let mut args = Vec::new();
        if self.at(&TokenKind::Lt) {
            self.cur().bump();
            while !self.at(&TokenKind::Gt) {
                args.push(self.cur().parse_dim_expr()?);
                if self.at(&TokenKind::Comma) {
                    self.cur().bump();
                } else {
                    break;
                }
            }
            self.cur().expect(&TokenKind::Gt)?;
        }
        Ok(GraphTypeRef::Alias { name, args })
    }

    pub(super) fn parse_type_alias(
        &mut self,
        scope_aliases: &BTreeMap<String, TypeAliasDef>,
    ) -> Result<TypeAliasDef, ParseError> {
        self.cur().expect_keyword("type")?;
        let (name, name_span) = self.cur().expect_ident("type alias name")?;
        if name == "Tensor" || is_arg_role_keyword(&name) {
            return Err(ParseError::new(
                name_span,
                format!("cannot name a `type` alias `{name}` (reserved keyword)"),
            ));
        }
        let mut params = Vec::new();
        if self.at(&TokenKind::Lt) {
            self.cur().bump();
            let mut seen_params = BTreeSet::new();
            while !self.at(&TokenKind::Gt) {
                let (p, pspan) = self.cur().expect_ident("type alias dimension parameter")?;
                if !seen_params.insert(p.clone()) {
                    return Err(ParseError::new(
                        pspan,
                        format!("duplicate type alias parameter `{p}` in `type {name}`"),
                    ));
                }
                params.push(p);
                if self.at(&TokenKind::Comma) {
                    self.cur().bump();
                } else {
                    break;
                }
            }
            self.cur().expect(&TokenKind::Gt)?;
        }
        self.cur().expect(&TokenKind::Eq)?;
        let role = if matches!(&self.peek().kind, TokenKind::Ident(kw) if is_arg_role_keyword(kw)) {
            let (rkw, rspan) = self.cur().expect_ident("type alias role")?;
            Some(parse_arg_role(&rkw, rspan)?)
        } else {
            None
        };
        let target_span = self.peek().span;
        let target = self.parse_graph_type_ref()?;
        self.cur().expect(&TokenKind::Semi)?;

        if matches!(target, GraphTypeRef::Alias { .. }) {
            let mut visiting = vec![name.clone()];
            let _ = resolve_graph_type_ref_inner(
                &target,
                role,
                scope_aliases,
                target_span,
                &mut visiting,
            )?;
        }
        Ok(TypeAliasDef {
            name,
            params,
            role,
            target,
        })
    }

    #[expect(
        clippy::too_many_lines,
        reason = "Parses complete graph signature, inputs, outputs, type aliases, statements, and return."
    )]
    pub(super) fn parse_graph_with_attrs(
        &mut self,
        attrs: KernelAttrs,
    ) -> Result<GraphDef, ParseError> {
        let graph_span = self.cur().expect_keyword("graph")?;
        if attrs.pdl.is_some()
            || attrs.occupancy.is_some()
            || attrs.entry.is_some()
            || attrs.op_doc.is_some()
        {
            return Err(ParseError::new(
                graph_span,
                "`graph` items only accept `#[doc(...)]` attributes",
            ));
        }
        let (name, _) = self.cur().expect_ident("graph name")?;
        let dim_params = if self.at(&TokenKind::Lt) {
            self.parse_dim_params()?
        } else {
            Vec::new()
        };

        self.cur().expect(&TokenKind::LParen)?;
        let mut inputs = Vec::new();
        while !self.at(&TokenKind::RParen) {
            let (pname, _) = self.cur().expect_ident("graph parameter name")?;
            self.cur().expect(&TokenKind::Colon)?;
            let explicit_role = if matches!(&self.peek().kind, TokenKind::Ident(kw) if is_arg_role_keyword(kw))
            {
                let (rkw, rspan) = self.cur().expect_ident("graph parameter role")?;
                Some(parse_arg_role(&rkw, rspan)?)
            } else {
                None
            };
            let type_span = self.peek().span;
            let type_ref = self.parse_graph_type_ref()?;
            let (resolved_role, ty, role_from_alias) = resolve_graph_type_ref(
                &type_ref,
                explicit_role,
                &self.module_type_aliases,
                type_span,
            )?;
            inputs.push(GraphParam {
                name: pname,
                role: resolved_role.unwrap_or(ArgRole::ActivationIn),
                ty,
                type_alias: match type_ref {
                    GraphTypeRef::Tensor(_) => None,
                    other @ GraphTypeRef::Alias { .. } => Some(other),
                },
                role_from_alias,
            });
            if self.at(&TokenKind::Comma) {
                self.cur().bump();
            } else {
                break;
            }
        }
        self.cur().expect(&TokenKind::RParen)?;

        self.cur().expect(&TokenKind::Arrow)?;
        let mut outputs = Vec::new();
        let mut output_type_refs = Vec::new();
        let mut parse_output = |parser: &mut Self| -> Result<(), ParseError> {
            let type_span = parser.peek().span;
            let type_ref = parser.parse_graph_type_ref()?;
            let (resolved_role, ty, _) =
                resolve_graph_type_ref(&type_ref, None, &parser.module_type_aliases, type_span)?;
            if let Some(r) = resolved_role {
                return Err(ParseError::new(
                    type_span,
                    format!(
                        "graph return type cannot carry parameter role `{}`",
                        arg_role_keyword(r)
                    ),
                ));
            }
            outputs.push(ty);
            output_type_refs.push(match type_ref {
                GraphTypeRef::Tensor(_) => None,
                other @ GraphTypeRef::Alias { .. } => Some(other),
            });
            Ok(())
        };
        if self.at(&TokenKind::LParen) {
            self.cur().bump();
            while !self.at(&TokenKind::RParen) {
                parse_output(self)?;
                if self.at(&TokenKind::Comma) {
                    self.cur().bump();
                } else {
                    break;
                }
            }
            self.cur().expect(&TokenKind::RParen)?;
        } else {
            parse_output(self)?;
        }
        if output_type_refs.iter().all(Option::is_none) {
            output_type_refs.clear();
        }

        self.cur().expect(&TokenKind::LBrace)?;
        let mut graph_aliases = self.module_type_aliases.clone();
        let mut local_aliases: Vec<TypeAliasDef> = Vec::new();
        let mut local_alias_names: BTreeSet<String> = BTreeSet::new();
        let mut stmts = Vec::new();
        let mut return_values: Option<Vec<String>> = None;

        while !self.at(&TokenKind::RBrace) {
            let tok = self.peek().clone();
            match &tok.kind {
                TokenKind::Ident(kw) if kw == "type" => {
                    if return_values.is_some() {
                        return Err(ParseError::new(
                            tok.span,
                            "unreachable `type` alias after `return`",
                        ));
                    }
                    let alias = self.parse_type_alias(&graph_aliases)?;
                    if !local_alias_names.insert(alias.name.clone()) {
                        return Err(ParseError::new(
                            tok.span,
                            format!(
                                "duplicate local `type` alias `{}` in graph `{name}`",
                                alias.name
                            ),
                        ));
                    }
                    graph_aliases.insert(alias.name.clone(), alias.clone());
                    local_aliases.push(alias);
                }
                TokenKind::Ident(kw) if kw == "let" => {
                    self.cur().bump();
                    if return_values.is_some() {
                        return Err(ParseError::new(
                            tok.span,
                            "unreachable `let` statement after `return`",
                        ));
                    }
                    stmts.push(self.parse_graph_let_stmt(&graph_aliases)?);
                }
                TokenKind::Ident(kw) if kw == "return" => {
                    self.cur().bump();
                    if return_values.is_some() {
                        return Err(ParseError::new(
                            tok.span,
                            format!("duplicate `return` statement in graph `{name}`"),
                        ));
                    }
                    let mut vals = Vec::new();
                    if self.at(&TokenKind::LParen) {
                        self.cur().bump();
                        while !self.at(&TokenKind::RParen) {
                            vals.push(self.cur().expect_ident("return value name")?.0);
                            if self.at(&TokenKind::Comma) {
                                self.cur().bump();
                            } else {
                                break;
                            }
                        }
                        self.cur().expect(&TokenKind::RParen)?;
                    } else {
                        vals.push(self.cur().expect_ident("return value name")?.0);
                    }
                    self.cur().expect(&TokenKind::Semi)?;
                    return_values = Some(vals);
                }
                _ => {
                    return Err(ParseError::new(
                        tok.span,
                        format!(
                            "unexpected graph statement {}; expected `type`, `let`, or `return`",
                            tok.kind.describe()
                        ),
                    ));
                }
            }
        }
        self.cur().expect(&TokenKind::RBrace)?;

        let return_values = return_values.ok_or_else(|| {
            ParseError::new(
                graph_span,
                format!("graph `{name}` is missing a `return ...;` statement"),
            )
        })?;
        Ok(GraphDef {
            name,
            doc: attrs.doc.unwrap_or_default(),
            dim_params,
            inputs,
            outputs,
            output_type_refs,
            type_aliases: local_aliases,
            stmts,
            return_values,
        })
    }

    #[expect(
        clippy::too_many_lines,
        reason = "Parses graph let statements including tuple destructuring, binary sugar, and call attrs."
    )]
    fn parse_graph_let_stmt(
        &mut self,
        graph_aliases: &BTreeMap<String, TypeAliasDef>,
    ) -> Result<GraphStmt, ParseError> {
        let mut bindings = Vec::new();
        let mut binding_type_refs = Vec::new();
        let mut parse_binding = |parser: &mut Self| -> Result<(), ParseError> {
            let (bname, _) = parser.cur().expect_ident("binding name")?;
            let (ty, tref) = if parser.at(&TokenKind::Colon) {
                parser.cur().bump();
                let tspan = parser.peek().span;
                let tr = parser.parse_graph_type_ref()?;
                let (resolved_role, tt, _) =
                    resolve_graph_type_ref(&tr, None, graph_aliases, tspan)?;
                if let Some(r) = resolved_role {
                    return Err(ParseError::new(
                        tspan,
                        format!(
                            "`let` binding `{bname}` type annotation cannot carry parameter role `{}`",
                            arg_role_keyword(r)
                        ),
                    ));
                }
                (
                    Some(tt),
                    match tr {
                        GraphTypeRef::Tensor(_) => None,
                        other @ GraphTypeRef::Alias { .. } => Some(other),
                    },
                )
            } else {
                (None, None)
            };
            bindings.push((bname, ty));
            binding_type_refs.push(tref);
            Ok(())
        };
        if self.at(&TokenKind::LParen) {
            self.cur().bump();
            while !self.at(&TokenKind::RParen) {
                parse_binding(self)?;
                if self.at(&TokenKind::Comma) {
                    self.cur().bump();
                } else {
                    break;
                }
            }
            self.cur().expect(&TokenKind::RParen)?;
        } else {
            parse_binding(self)?;
        }
        if binding_type_refs.iter().all(Option::is_none) {
            binding_type_refs.clear();
        }
        self.cur().expect(&TokenKind::Eq)?;

        let (op, args, op_attrs, bin_sugar) = if matches!(&self.peek().kind, TokenKind::Ident(_))
            && matches!(self.peek_next().kind, TokenKind::Plus | TokenKind::Star)
        {
            let (lhs, _) = self.cur().expect_ident("left tensor operand")?;
            let (sugar, op_name) = if self.at(&TokenKind::Plus) {
                self.cur().bump();
                (GraphBinSugar::Add, "add")
            } else {
                self.cur().bump();
                (GraphBinSugar::Mul, "mul")
            };
            let (rhs, _) = self.cur().expect_ident("right tensor operand")?;
            self.cur().expect(&TokenKind::Semi)?;
            (
                op_name.to_owned(),
                vec![lhs, rhs],
                BTreeMap::new(),
                Some(sugar),
            )
        } else {
            let (op, _) = self.cur().expect_ident("operator or kernel name")?;
            self.cur().expect(&TokenKind::LParen)?;
            let mut args = Vec::new();
            let mut op_attrs = BTreeMap::new();
            while !self.at(&TokenKind::RParen) {
                if matches!(&self.peek().kind, TokenKind::Ident(_))
                    && self.peek_next().kind == TokenKind::Eq
                {
                    let (ak, ak_span) = self.cur().expect_ident("attribute key")?;
                    self.cur().expect(&TokenKind::Eq)?;
                    let av = self.parse_graph_attr_value()?;
                    if op_attrs.insert(ak.clone(), av).is_some() {
                        return Err(ParseError::new(
                            ak_span,
                            format!("duplicate attribute `{ak}` in call to `{op}`"),
                        ));
                    }
                } else {
                    args.push(self.cur().expect_ident("tensor argument name")?.0);
                }
                if self.at(&TokenKind::Comma) {
                    self.cur().bump();
                } else {
                    break;
                }
            }
            self.cur().expect(&TokenKind::RParen)?;
            self.cur().expect(&TokenKind::Semi)?;
            (op, args, op_attrs, None)
        };
        Ok(GraphStmt {
            bindings,
            binding_type_refs,
            op,
            args,
            attrs: op_attrs,
            bin_sugar,
        })
    }

    pub(super) fn parse_rewrite_with_attrs(
        &mut self,
        attrs: KernelAttrs,
    ) -> Result<RewriteDef, ParseError> {
        let rw_span = self.cur().expect_keyword("rewrite")?;
        if attrs.pdl.is_some()
            || attrs.occupancy.is_some()
            || attrs.entry.is_some()
            || attrs.op_doc.is_some()
        {
            return Err(ParseError::new(
                rw_span,
                "`rewrite` items only accept `#[doc(...)]` attributes",
            ));
        }
        let (name, _) = self.cur().expect_ident("rewrite name")?;
        self.cur().expect(&TokenKind::LParen)?;
        let mut params = Vec::new();
        while !self.at(&TokenKind::RParen) {
            let (pname, _) = self.cur().expect_ident("rewrite parameter name")?;
            self.cur().expect(&TokenKind::Colon)?;
            let ty = self.parse_rewrite_param_type()?;
            params.push(RewriteParam { name: pname, ty });
            if self.at(&TokenKind::Comma) {
                self.cur().bump();
            } else {
                break;
            }
        }
        self.cur().expect(&TokenKind::RParen)?;

        self.cur().expect(&TokenKind::LBrace)?;
        let lhs = self.parse_pattern_expr()?;
        self.cur().expect(&TokenKind::FatArrow)?;
        let rhs = self.parse_pattern_expr()?;
        let guard = if self.cur().at_ident("where") {
            self.cur().bump();
            Some(self.parse_rewrite_guard_or()?)
        } else {
            None
        };
        self.cur().expect(&TokenKind::Semi)?;
        self.cur().expect(&TokenKind::RBrace)?;

        let max_abs_tol = guard
            .as_ref()
            .and_then(RewriteGuard::min_max_abs_err)
            .unwrap_or(1e-5);
        Ok(RewriteDef {
            name,
            doc: attrs.doc.unwrap_or_default(),
            params,
            lhs,
            rhs,
            guard,
            max_abs_tol,
        })
    }

    fn parse_rewrite_param_type(&mut self) -> Result<RewriteParamType, ParseError> {
        let tok = self.peek().clone();
        match &tok.kind {
            TokenKind::Ident(kw) if kw == "Tensor" => Ok(RewriteParamType::Tensor {
                role: ArgRole::ActivationIn,
                ty: self.parse_tensor_type()?,
            }),
            TokenKind::Ident(kw) if kw == "bool" => {
                self.cur().bump();
                Ok(RewriteParamType::Bool)
            }
            TokenKind::Ident(kw) if parse_encoding(kw, tok.span).is_ok() => {
                let enc = parse_encoding(kw, tok.span)?;
                self.cur().bump();
                Ok(RewriteParamType::Scalar(enc))
            }
            TokenKind::Ident(_) => {
                let (rkw, rspan) = self.cur().expect_ident("rewrite parameter role or type")?;
                let role = parse_arg_role(&rkw, rspan)?;
                let ty = self.parse_tensor_type()?;
                Ok(RewriteParamType::Tensor { role, ty })
            }
            _ => Err(ParseError::new(
                tok.span,
                format!(
                    "expected `Tensor`, role + `Tensor`, scalar dtype, or `bool`, found {}",
                    tok.kind.describe()
                ),
            )),
        }
    }

    fn parse_pattern_expr(&mut self) -> Result<PatternExpr, ParseError> {
        let (ident, _) = self.cur().expect_ident("pattern expression identifier")?;
        if !self.at(&TokenKind::LParen) {
            return Ok(PatternExpr::Var(ident));
        }
        self.cur().bump();
        let mut args = Vec::new();
        let mut attrs = BTreeMap::new();
        while !self.at(&TokenKind::RParen) {
            if matches!(&self.peek().kind, TokenKind::Ident(_))
                && self.peek_next().kind == TokenKind::Eq
            {
                let (ak, ak_span) = self.cur().expect_ident("pattern attribute key")?;
                self.cur().expect(&TokenKind::Eq)?;
                let av = self.parse_graph_attr_value()?;
                if attrs.insert(ak.clone(), av).is_some() {
                    return Err(ParseError::new(
                        ak_span,
                        format!("duplicate attribute `{ak}` in pattern `{ident}`"),
                    ));
                }
            } else {
                args.push(self.parse_pattern_expr()?);
            }
            if self.at(&TokenKind::Comma) {
                self.cur().bump();
            } else {
                break;
            }
        }
        self.cur().expect(&TokenKind::RParen)?;
        Ok(PatternExpr::Call {
            op: ident,
            args,
            attrs,
        })
    }

    fn parse_rewrite_guard_or(&mut self) -> Result<RewriteGuard, ParseError> {
        let mut lhs = self.parse_rewrite_guard_and()?;
        while self.at(&TokenKind::OrOr) {
            self.cur().bump();
            let rhs = self.parse_rewrite_guard_and()?;
            lhs = RewriteGuard::Or(Box::new(lhs), Box::new(rhs));
        }
        Ok(lhs)
    }

    fn parse_rewrite_guard_and(&mut self) -> Result<RewriteGuard, ParseError> {
        let mut lhs = self.parse_rewrite_guard_atom()?;
        while self.at(&TokenKind::AndAnd) {
            self.cur().bump();
            let rhs = self.parse_rewrite_guard_atom()?;
            lhs = RewriteGuard::And(Box::new(lhs), Box::new(rhs));
        }
        Ok(lhs)
    }

    fn parse_rewrite_guard_atom(&mut self) -> Result<RewriteGuard, ParseError> {
        if self.at(&TokenKind::LParen) {
            self.cur().bump();
            let inner = self.parse_rewrite_guard_or()?;
            self.cur().expect(&TokenKind::RParen)?;
            return Ok(inner);
        }
        let (kw, span) = self.cur().expect_ident("rewrite guard predicate")?;
        match kw.as_str() {
            "max_abs_err" => {
                self.cur().expect(&TokenKind::Le)?;
                let tok = self.peek().clone();
                let tol = match tok.kind {
                    TokenKind::Float(f) => {
                        self.cur().bump();
                        f
                    }
                    TokenKind::Int(n) => {
                        self.cur().bump();
                        n as f64
                    }
                    _ => {
                        return Err(ParseError::new(
                            tok.span,
                            format!(
                                "expected numeric tolerance after `max_abs_err <=`, found {}",
                                tok.kind.describe()
                            ),
                        ));
                    }
                };
                Ok(RewriteGuard::MaxAbsErrLe(tol))
            }
            "dtype" => {
                self.cur().expect(&TokenKind::LParen)?;
                let (var, _) = self.cur().expect_ident("tensor variable name")?;
                self.cur().expect(&TokenKind::RParen)?;
                let eq = if self.at(&TokenKind::EqEq) {
                    self.cur().bump();
                    true
                } else if self.at(&TokenKind::BangEq) {
                    self.cur().bump();
                    false
                } else {
                    return Err(ParseError::new(
                        self.peek().span,
                        format!(
                            "expected `==` or `!=` after `dtype({var})`, found {}",
                            self.peek().kind.describe()
                        ),
                    ));
                };
                let (enc_name, enc_span) = self.cur().expect_ident("dtype encoding")?;
                Ok(RewriteGuard::DtypeCmp {
                    var,
                    eq,
                    dtype: parse_encoding(&enc_name, enc_span)?,
                })
            }
            "rank" => {
                self.cur().expect(&TokenKind::LParen)?;
                let (var, _) = self.cur().expect_ident("tensor variable name")?;
                self.cur().expect(&TokenKind::RParen)?;
                let op = match self.peek().kind {
                    TokenKind::EqEq => RewriteCmpOp::Eq,
                    TokenKind::BangEq => RewriteCmpOp::Ne,
                    TokenKind::Lt => RewriteCmpOp::Lt,
                    TokenKind::Le => RewriteCmpOp::Le,
                    TokenKind::Gt => RewriteCmpOp::Gt,
                    TokenKind::Ge => RewriteCmpOp::Ge,
                    _ => {
                        return Err(ParseError::new(
                            self.peek().span,
                            format!(
                                "expected comparison operator after `rank({var})`, found {}",
                                self.peek().kind.describe()
                            ),
                        ));
                    }
                };
                self.cur().bump();
                Ok(RewriteGuard::RankCmp {
                    var,
                    op,
                    rank: self.cur().expect_usize("rank")?,
                })
            }
            other => Err(ParseError::new(
                span,
                format!(
                    "unknown rewrite guard predicate `{other}`; expected `max_abs_err`, `dtype(...)`, or `rank(...)`"
                ),
            )),
        }
    }

    fn parse_graph_attr_value(&mut self) -> Result<GraphAttrValue, ParseError> {
        let tok = self.peek().clone();
        match tok.kind {
            TokenKind::String(s) => {
                self.cur().bump();
                Ok(GraphAttrValue::Str(s))
            }
            TokenKind::Float(f) => {
                self.cur().bump();
                Ok(GraphAttrValue::Float(f))
            }
            TokenKind::Minus => Ok(GraphAttrValue::Float(f64::from(
                self.cur().expect_f32("negative float attribute")?,
            ))),
            TokenKind::Ident(ref s) if s == "true" || s == "false" => {
                let b = s == "true";
                self.cur().bump();
                Ok(GraphAttrValue::Bool(b))
            }
            TokenKind::Ident(ref s)
                if s == "BlockQuant" && self.peek_next().kind == TokenKind::Lt =>
            {
                self.cur().bump();
                Ok(GraphAttrValue::Encoding(
                    self.cur().parse_block_quant_encoding(tok.span)?,
                ))
            }
            TokenKind::Ident(ref s) if parse_encoding(s, tok.span).is_ok() => {
                let enc = parse_encoding(s, tok.span)?;
                self.cur().bump();
                Ok(GraphAttrValue::Encoding(enc))
            }
            _ => Ok(GraphAttrValue::Dim(self.cur().parse_dim_expr()?)),
        }
    }
}

fn resolve_graph_type_ref(
    ty_ref: &GraphTypeRef,
    explicit_role: Option<ArgRole>,
    aliases: &BTreeMap<String, TypeAliasDef>,
    span: Span,
) -> Result<(Option<ArgRole>, TensorType, bool), ParseError> {
    resolve_graph_type_ref_inner(ty_ref, explicit_role, aliases, span, &mut Vec::new())
}

fn resolve_graph_type_ref_inner(
    ty_ref: &GraphTypeRef,
    explicit_role: Option<ArgRole>,
    aliases: &BTreeMap<String, TypeAliasDef>,
    span: Span,
    visiting: &mut Vec<String>,
) -> Result<(Option<ArgRole>, TensorType, bool), ParseError> {
    match ty_ref {
        GraphTypeRef::Tensor(tt) => Ok((explicit_role, tt.clone(), false)),
        GraphTypeRef::Alias { name, args } => {
            if visiting.iter().any(|v| v == name) {
                return Err(ParseError::new(
                    span,
                    format!("cyclic `type` alias reference `{name}`"),
                ));
            }
            let def = aliases
                .get(name)
                .ok_or_else(|| ParseError::new(span, format!("unknown type alias `{name}`")))?;
            if args.len() != def.params.len() {
                return Err(ParseError::new(
                    span,
                    format!(
                        "type alias `{name}` expects {} dimension argument(s), found {}",
                        def.params.len(),
                        args.len()
                    ),
                ));
            }
            visiting.push(name.clone());
            let (inner_role, inner_tt, _) =
                resolve_graph_type_ref_inner(&def.target, None, aliases, span, visiting)?;
            visiting.pop();

            let alias_role = match (def.role, inner_role) {
                (Some(r1), Some(r2)) if r1 != r2 => {
                    return Err(ParseError::new(
                        span,
                        format!(
                            "conflicting parameter roles `{}` and `{}` in type alias `{name}`",
                            arg_role_keyword(r1),
                            arg_role_keyword(r2)
                        ),
                    ));
                }
                (r1, r2) => r1.or(r2),
            };
            let (final_role, role_from_alias) = match (explicit_role, alias_role) {
                (Some(er), Some(ar)) if er != ar => {
                    return Err(ParseError::new(
                        span,
                        format!(
                            "conflicting parameter role `{}` with type alias `{name}` (role `{}`)",
                            arg_role_keyword(er),
                            arg_role_keyword(ar)
                        ),
                    ));
                }
                (Some(er), _) => (Some(er), false),
                (None, Some(ar)) => (Some(ar), true),
                (None, None) => (None, false),
            };
            let resolved_tt = if def.params.is_empty() {
                inner_tt
            } else {
                let sub: BTreeMap<_, _> = def
                    .params
                    .iter()
                    .cloned()
                    .zip(args.iter().cloned())
                    .collect();
                inner_tt.substitute(&sub)
            };
            Ok((final_role, resolved_tt, role_from_alias))
        }
    }
}
