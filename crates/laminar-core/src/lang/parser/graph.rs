//! Dataflow `graph` and `type` alias parsers.

use std::collections::{BTreeMap, BTreeSet};

use crate::dsl::ArgRole;

use super::{
    super::{
        ParseError, Span,
        cursor::{arg_role_keyword, is_arg_role_keyword, parse_arg_role},
        graph_ast::{GraphDef, GraphParam, GraphStmt, GraphTypeRef, TypeAliasDef},
        lexer::TokenKind,
        types::{DimParam, TensorType},
    },
    GraphExpression, KernelAttrs, ParsedType, Parser, Token, TokenCursor, TypeRequest,
};

/// Graph fragments begin after the graph name and dimensions, `let` or `return`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GraphRequest {
    /// From the input list's `(` through the last output, excluding `{`.
    Signature,
    /// From the first binding or `(` through `=`, inclusive.
    Bindings,
    /// From the first value or `(` through `;`, inclusive.
    Return,
}

/// A graph fragment ready to incorporate into a graph definition.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ParsedGraph {
    /// Resolved parameters and result types.
    Signature(GraphSignature),
    /// Local variable names and optional type annotations.
    Bindings(GraphBindings),
    /// Names of returned values in source order.
    Return(Vec<String>),
}

/// Parse the requested prefix of a token stream ending in EOF. Return the
/// consumed token count excluding EOF. Resolve each type as it is read to
/// preserve the order of alias and syntax errors.
pub type GraphParser<'a> = dyn Fn(
        &[Token],
        GraphRequest,
        &BTreeMap<String, TypeAliasDef>,
    ) -> Result<(ParsedGraph, usize), ParseError>
    + 'a;

/// Parse a graph from its keyword through its closing brace. The tokens
/// include the rest of the file and EOF. The dispatcher sets the documentation.
pub type GraphDefinitionParser<'a> =
    dyn Fn(&[Token], &BTreeMap<String, TypeAliasDef>) -> Result<(GraphDef, usize), ParseError> + 'a;

/// Resolved graph inputs and outputs with surface alias references for printing.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct GraphSignature {
    inputs: Vec<GraphParam>,
    outputs: Vec<TensorType>,
    output_type_refs: Vec<Option<GraphTypeRef>>,
}

fn alias_ref(ty: GraphTypeRef) -> Option<GraphTypeRef> {
    match ty {
        GraphTypeRef::Tensor(_) => None,
        alias @ GraphTypeRef::Alias { .. } => Some(alias),
    }
}

// Omit the parallel list when every entry uses a concrete type.
fn alias_refs(refs: Vec<Option<GraphTypeRef>>) -> Vec<Option<GraphTypeRef>> {
    if refs.iter().any(Option::is_some) {
        refs
    } else {
        Vec::new()
    }
}

impl GraphSignature {
    /// Assemble the resolved graph. Its enclosing declaration supplies the documentation.
    #[must_use]
    pub fn into_graph(
        self,
        name: String,
        dim_params: Vec<DimParam>,
        type_aliases: Vec<TypeAliasDef>,
        stmts: Vec<GraphStmt>,
        return_values: Vec<String>,
    ) -> GraphDef {
        GraphDef {
            name,
            doc: String::new(),
            dim_params,
            inputs: self.inputs,
            outputs: self.outputs,
            output_type_refs: alias_refs(self.output_type_refs),
            type_aliases,
            stmts,
            return_values,
        }
    }

    /// Resolve a parameter against the graph's module scope and append it.
    pub fn push_input(
        &mut self,
        name: String,
        role: Option<ArgRole>,
        ty: GraphTypeRef,
        span: Span,
        aliases: &BTreeMap<String, TypeAliasDef>,
    ) -> Result<(), ParseError> {
        let (resolved_role, tensor, role_from_alias) =
            resolve_graph_type_ref(&ty, role, aliases, span)?;
        self.inputs.push(GraphParam {
            name,
            role: resolved_role.unwrap_or(ArgRole::ActivationIn),
            ty: tensor,
            type_alias: alias_ref(ty),
            role_from_alias,
        });
        Ok(())
    }

    /// Resolve and append an output. Only inputs can have a parameter role.
    pub fn push_output(
        &mut self,
        ty: GraphTypeRef,
        span: Span,
        aliases: &BTreeMap<String, TypeAliasDef>,
    ) -> Result<(), ParseError> {
        let (role, tensor, _) = resolve_graph_type_ref(&ty, None, aliases, span)?;
        if let Some(role) = role {
            return Err(ParseError::new(
                span,
                format!(
                    "graph return type cannot carry parameter role `{}`",
                    arg_role_keyword(role)
                ),
            ));
        }
        self.outputs.push(tensor);
        self.output_type_refs.push(alias_ref(ty));
        Ok(())
    }
}

/// Local bindings for one `let` statement in a graph.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct GraphBindings {
    bindings: Vec<(String, Option<TensorType>)>,
    binding_type_refs: Vec<Option<GraphTypeRef>>,
}

impl GraphBindings {
    /// Pair resolved bindings with one graph expression and its source syntax.
    #[must_use]
    pub fn into_statement(self, expression: GraphExpression) -> GraphStmt {
        GraphStmt {
            bindings: self.bindings,
            binding_type_refs: alias_refs(self.binding_type_refs),
            op: expression.op,
            args: expression.args,
            attrs: expression.attrs,
            bin_sugar: expression.bin_sugar,
        }
    }

    /// Resolve the optional annotation in the local scope and append the binding.
    pub fn push(
        &mut self,
        name: String,
        ty: Option<(GraphTypeRef, Span)>,
        aliases: &BTreeMap<String, TypeAliasDef>,
    ) -> Result<(), ParseError> {
        let (tensor, reference) = if let Some((ty, span)) = ty {
            let (role, tensor, _) = resolve_graph_type_ref(&ty, None, aliases, span)?;
            if let Some(role) = role {
                return Err(ParseError::new(
                    span,
                    format!(
                        "`let` binding `{name}` type annotation cannot carry parameter role `{}`",
                        arg_role_keyword(role)
                    ),
                ));
            }
            (Some(tensor), alias_ref(ty))
        } else {
            (None, None)
        };
        self.bindings.push((name, tensor));
        self.binding_type_refs.push(reference);
        Ok(())
    }
}

impl Parser<'_> {
    pub(super) fn parse_graph_type_ref(&mut self) -> Result<GraphTypeRef, ParseError> {
        if let Some(parse) = self.v2_registry.types {
            return self.cur().parse_type_with(
                parse,
                TypeRequest::Reference,
                |result| match result {
                    ParsedType::Reference(reference) => Some(reference),
                    _ => None,
                },
            );
        }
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
        let (alias, target_span) = if let Some(parse) = self.v2_registry.types {
            self.cur()
                .parse_type_with(parse, TypeRequest::Alias, |result| match result {
                    ParsedType::Alias(alias, span) => Some((alias, span)),
                    _ => None,
                })?
        } else {
            self.parse_alias_syntax()?
        };

        validate_graph_alias(&alias, target_span, scope_aliases)?;
        Ok(alias)
    }

    fn parse_alias_syntax(&mut self) -> Result<(TypeAliasDef, Span), ParseError> {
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

        Ok((
            TypeAliasDef {
                name,
                params,
                role,
                target,
            },
            target_span,
        ))
    }

    fn parse_graph_signature(&mut self) -> Result<GraphSignature, ParseError> {
        if let Some(parse) = self.v2_registry.graph {
            return TokenCursor::new(&self.tokens, &mut self.pos).parse_fragment(
                "graph",
                |tokens| parse(tokens, GraphRequest::Signature, &self.module_type_aliases),
                |result| match result {
                    ParsedGraph::Signature(signature) => Some(signature),
                    _ => None,
                },
            );
        }
        self.cur().expect(&TokenKind::LParen)?;
        let mut signature = GraphSignature::default();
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
            signature.push_input(
                pname,
                explicit_role,
                type_ref,
                type_span,
                &self.module_type_aliases,
            )?;
            if self.at(&TokenKind::Comma) {
                self.cur().bump();
            } else {
                break;
            }
        }
        self.cur().expect(&TokenKind::RParen)?;

        self.cur().expect(&TokenKind::Arrow)?;
        let mut parse_output = |parser: &mut Self| -> Result<(), ParseError> {
            let type_span = parser.peek().span;
            let type_ref = parser.parse_graph_type_ref()?;
            signature.push_output(type_ref, type_span, &parser.module_type_aliases)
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
        Ok(signature)
    }

    pub(super) fn parse_graph_with_attrs(
        &mut self,
        attrs: KernelAttrs,
    ) -> Result<GraphDef, ParseError> {
        // The host parser also reaches this point after an attribute on a
        // non-graph item. Check the keyword before the attribute restrictions.
        let mut after_keyword = self.pos;
        let graph_span =
            TokenCursor::new(&self.tokens, &mut after_keyword).expect_keyword("graph")?;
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
        let mut graph = if let Some(parse) = self.v2_registry.graph_definitions {
            TokenCursor::new(&self.tokens, &mut self.pos)
                .parse_flat_item("graph", |tokens| parse(tokens, &self.module_type_aliases))?
        } else {
            self.pos = after_keyword;
            self.parse_graph_definition(graph_span)?
        };
        graph.doc = attrs.doc.unwrap_or_default();
        Ok(graph)
    }

    fn parse_graph_definition(&mut self, graph_span: Span) -> Result<GraphDef, ParseError> {
        let (name, _) = self.cur().expect_ident("graph name")?;
        let dim_params = if self.at(&TokenKind::Lt) {
            self.parse_dim_params()?
        } else {
            Vec::new()
        };

        let signature = self.parse_graph_signature()?;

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
                    return_values = Some(self.parse_graph_return(&graph_aliases)?);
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
        Ok(signature.into_graph(name, dim_params, local_aliases, stmts, return_values))
    }

    fn parse_graph_return(
        &mut self,
        aliases: &BTreeMap<String, TypeAliasDef>,
    ) -> Result<Vec<String>, ParseError> {
        if let Some(parse) = self.v2_registry.graph {
            return self.cur().parse_fragment(
                "graph",
                |tokens| parse(tokens, GraphRequest::Return, aliases),
                |result| match result {
                    ParsedGraph::Return(names) => Some(names),
                    _ => None,
                },
            );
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
        Ok(vals)
    }

    fn parse_graph_bindings(
        &mut self,
        graph_aliases: &BTreeMap<String, TypeAliasDef>,
    ) -> Result<GraphBindings, ParseError> {
        if let Some(parse) = self.v2_registry.graph {
            return self.cur().parse_fragment(
                "graph",
                |tokens| parse(tokens, GraphRequest::Bindings, graph_aliases),
                |result| match result {
                    ParsedGraph::Bindings(bindings) => Some(bindings),
                    _ => None,
                },
            );
        }
        let mut bindings = GraphBindings::default();
        let mut parse_binding = |parser: &mut Self| -> Result<(), ParseError> {
            let (bname, _) = parser.cur().expect_ident("binding name")?;
            let annotation = if parser.at(&TokenKind::Colon) {
                parser.cur().bump();
                let span = parser.peek().span;
                Some((parser.parse_graph_type_ref()?, span))
            } else {
                None
            };
            bindings.push(bname, annotation, graph_aliases)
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
        self.cur().expect(&TokenKind::Eq)?;
        Ok(bindings)
    }

    fn parse_graph_let_stmt(
        &mut self,
        graph_aliases: &BTreeMap<String, TypeAliasDef>,
    ) -> Result<GraphStmt, ParseError> {
        let bindings = self.parse_graph_bindings(graph_aliases)?;

        let expression = self.parse_graph_expression()?;
        Ok(bindings.into_statement(expression))
    }
}

/// Resolve a new alias against the aliases visible before this declaration.
/// Start the cycle check at the new alias name.
pub fn validate_graph_alias(
    alias: &TypeAliasDef,
    target_span: Span,
    scope_aliases: &BTreeMap<String, TypeAliasDef>,
) -> Result<(), ParseError> {
    if matches!(alias.target, GraphTypeRef::Alias { .. }) {
        let mut visiting = vec![alias.name.clone()];
        let _ = resolve_graph_type_ref_inner(
            &alias.target,
            alias.role,
            scope_aliases,
            target_span,
            &mut visiting,
        )?;
    }
    Ok(())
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
