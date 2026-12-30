//! Version nine supplies complete graph definitions in one request. Each
//! delimited fragment uses the original type, signature or expression events.

use std::{
    borrow::Cow,
    collections::{BTreeMap, BTreeSet},
};

use laminar_core::lang::{
    GraphDef, GraphStmt, TypeAliasDef,
    parser::{
        ExpressionRequest, GraphRequest, ParsedExpression, ParsedGraph, ParsedType, TypeRequest,
        validate_graph_alias,
    },
};

use super::super::segments::{Reader, Segment};
use super::{K, ParseError, Token, WordExecutable, expressions, invalid, types};

const NAME: u32 = 72;
const OPEN: u32 = 84;
const CLOSE: u32 = 85;
const SIGNATURE: u32 = 131;
const ALIAS: u32 = 132;
const LET: u32 = 133;
const BINDINGS: u32 = 134;
const EXPRESSION: u32 = 135;
const RETURN: u32 = 136;
const VALUES: u32 = 137;

type Aliases = BTreeMap<String, TypeAliasDef>;

impl WordExecutable {
    /// Read a graph from its keyword through the matching closing brace.
    /// Documentation is supplied by the caller after checking outer attributes.
    pub fn parse_graph_definition(
        &self,
        tokens: &[Token],
        aliases: &Aliases,
    ) -> Result<(GraphDef, usize), ParseError> {
        self.parse_fragment(tokens, 20, |tokens, events, issue, site| {
            let mut reader = Reader::new(
                tokens,
                events,
                issue,
                site,
                outer_diagnostic(issue, site, tokens)?,
            );
            let graph = reader.graph(aliases)?;
            reader.finish()?;
            Ok(graph)
        })
    }
}

impl Reader<'_> {
    fn graph(&mut self, aliases: &Aliases) -> Result<GraphDef, ParseError> {
        self.cursor.expect(&K::Ident("graph".into()))?;
        let name = self.cursor.name(NAME)?.to_owned();
        let dims = self.dimensions()?;
        let ParsedGraph::Signature(signature) = self
            .segment(SIGNATURE)?
            .graph(GraphRequest::Signature, aliases)?
        else {
            return Err(invalid("expected graph signature"));
        };
        self.cursor.event(OPEN)?;
        self.cursor.expect(&K::LBrace)?;

        let mut scope = Cow::Borrowed(aliases);
        let mut local = Vec::new();
        let mut names = BTreeSet::new();
        let mut statements = Vec::new();
        loop {
            match self.peek() {
                Some(ALIAS) => {
                    let seg = self.segment(ALIAS)?;
                    let (alias, site) = seg.alias(&scope)?;
                    if !names.insert(alias.name.clone()) {
                        return Err(ParseError::new(
                            site.span,
                            format!(
                                "duplicate local `type` alias `{}` in graph `{name}`",
                                alias.name
                            ),
                        ));
                    }
                    scope.to_mut().insert(alias.name.clone(), alias.clone());
                    local.push(alias);
                }
                Some(LET) => statements.push(self.statement(&scope)?),
                Some(RETURN) => break,
                _ if matches!(self.issue, 86..=88) => {
                    return Err(invalid("graph diagnostic precedes return"));
                }
                _ => return Err(self.cursor.missing()),
            }
        }
        if self.cursor.name(RETURN)? != "return" {
            return Err(invalid("expected return keyword"));
        }
        let ParsedGraph::Return(values) =
            self.segment(VALUES)?.graph(GraphRequest::Return, &scope)?
        else {
            return Err(invalid("expected graph return values"));
        };
        if self.issue == 89 {
            return Err(invalid("missing return diagnostic after return"));
        }
        self.cursor.event(CLOSE)?;
        self.cursor.expect(&K::RBrace)?;
        Ok(signature.into_graph(name, dims, local, statements, values))
    }

    fn statement(&mut self, aliases: &Aliases) -> Result<GraphStmt, ParseError> {
        if self.cursor.name(LET)? != "let" {
            return Err(invalid("expected let keyword"));
        }
        let ParsedGraph::Bindings(bindings) = self
            .segment(BINDINGS)?
            .graph(GraphRequest::Bindings, aliases)?
        else {
            return Err(invalid("expected graph bindings"));
        };
        let seg = self.segment(EXPRESSION)?;
        let ParsedExpression::Statement(expression) = expressions::decode(
            ExpressionRequest::Statement,
            seg.tokens,
            seg.events,
            seg.issue,
            seg.site,
        )?
        else {
            return Err(invalid("expected graph expression"));
        };
        Ok(bindings.into_statement(expression))
    }
}

impl Segment<'_> {
    fn graph(&self, request: GraphRequest, aliases: &Aliases) -> Result<ParsedGraph, ParseError> {
        super::decode(
            request,
            aliases,
            self.tokens,
            self.events,
            self.issue,
            self.site,
        )
    }

    fn alias(&self, scope: &Aliases) -> Result<(TypeAliasDef, &Token), ParseError> {
        let error = (self.issue != 0)
            .then(|| types::diagnostic(self.issue, self.site, self.tokens))
            .transpose()?;
        let ParsedType::Alias(alias, target) =
            types::decode(TypeRequest::Alias, self.tokens, 0, self.events, error)?
        else {
            return Err(invalid("expected graph type alias"));
        };
        validate_graph_alias(&alias, target, scope)?;
        Ok((alias, &self.tokens[0]))
    }
}

fn outer_diagnostic(
    issue: u32,
    site: &Token,
    tokens: &[Token],
) -> Result<Option<ParseError>, ParseError> {
    let found = &site.kind;
    let keyword = |word: &str| matches!(found, K::Ident(name) if name == word);
    let name = || match tokens.get(1).map(|t| &t.kind) {
        Some(K::Ident(name)) => Ok(name),
        _ => Err(invalid("missing graph name")),
    };
    let message = match issue {
        82 if tokens.is_empty() && !keyword("graph") => {
            format!("expected `graph`, found {}", found.describe())
        }
        83 if tokens.len() == 1 && !matches!(found, K::Ident(_)) => {
            format!("expected graph name, found {}", found.describe())
        }
        84 if *found != K::LBrace => format!("expected `{{`, found {}", found.describe()),
        85 => format!(
            "unexpected graph statement {}; expected `type`, `let`, or `return`",
            found.describe()
        ),
        86 if keyword("type") => "unreachable `type` alias after `return`".to_owned(),
        87 if keyword("let") => "unreachable `let` statement after `return`".to_owned(),
        88 if keyword("return") => format!("duplicate `return` statement in graph `{}`", name()?),
        89 if *found == K::RBrace => {
            let graph = name()?;
            return Ok(Some(ParseError::new(
                tokens[0].span,
                format!("graph `{graph}` is missing a `return ...;` statement"),
            )));
        }
        0..=20 | 51..=53 | 55..=63 => return Ok(None),
        _ => return Err(invalid("unknown graph definition diagnostic")),
    };
    Ok(Some(ParseError::new(site.span, message)))
}
