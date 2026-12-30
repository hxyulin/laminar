//! Graph calls, binary operators and attribute literals shared with rewrites.

use std::collections::BTreeMap;

use super::{ParseError, Parser, Token, TokenKind, parse_encoding};
use crate::lang::{GraphAttrValue, GraphBinSugar};

/// Grammar requested at the current token position.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExpressionRequest {
    /// A graph right-hand side after the binding `=` through the semicolon.
    Statement,
    /// An attribute value without the following delimiter.
    Attribute,
}

/// The expression assigned to a graph statement's bindings.
#[derive(Clone, Debug, PartialEq)]
pub struct GraphExpression {
    /// Operator name after expanding binary operators.
    pub op: String,
    /// Tensor arguments in source order.
    pub args: Vec<String>,
    /// Named operator attributes.
    pub attrs: BTreeMap<String, GraphAttrValue>,
    /// Original binary operator, when present, for lossless formatting.
    pub bin_sugar: Option<GraphBinSugar>,
}

/// The parsed value must match the requested expression grammar.
#[derive(Clone, Debug, PartialEq)]
pub enum ParsedExpression {
    /// A complete graph right-hand side.
    Statement(GraphExpression),
    /// A standalone attribute value.
    Attribute(GraphAttrValue),
}

/// Parse a prefix of the remaining tokens including a final EOF in the input.
/// Return the consumed token count excluding EOF.
pub type ExpressionParser<'a> =
    dyn Fn(&[Token], ExpressionRequest) -> Result<(ParsedExpression, usize), ParseError> + 'a;

impl Parser<'_> {
    pub(super) fn parse_graph_expression(&mut self) -> Result<GraphExpression, ParseError> {
        if let Some(parse) = self.v2_registry.expressions {
            return self.cur().parse_fragment(
                "expression",
                |tokens| parse(tokens, ExpressionRequest::Statement),
                |result| match result {
                    ParsedExpression::Statement(expression) => Some(expression),
                    ParsedExpression::Attribute(_) => None,
                },
            );
        }
        if matches!(&self.peek().kind, TokenKind::Ident(_))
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
            return Ok(GraphExpression {
                op: op_name.to_owned(),
                args: vec![lhs, rhs],
                attrs: BTreeMap::new(),
                bin_sugar: Some(sugar),
            });
        }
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
        Ok(GraphExpression {
            op,
            args,
            attrs: op_attrs,
            bin_sugar: None,
        })
    }

    pub(super) fn parse_graph_attr_value(&mut self) -> Result<GraphAttrValue, ParseError> {
        if let Some(parse) = self.v2_registry.expressions {
            return self.cur().parse_fragment(
                "expression",
                |tokens| parse(tokens, ExpressionRequest::Attribute),
                |result| match result {
                    ParsedExpression::Attribute(value) => Some(value),
                    ParsedExpression::Statement(_) => None,
                },
            );
        }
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
            _ => Ok(GraphAttrValue::Dim(self.parse_dimension()?)),
        }
    }
}
