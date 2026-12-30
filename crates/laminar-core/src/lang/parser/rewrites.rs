//! Top-level `rewrite` rules, pattern expressions and guards.

use std::collections::BTreeMap;

use super::{KernelAttrs, ParseError, Parser, Token, TokenKind, parse_arg_role, parse_encoding};
use crate::{
    dsl::ArgRole,
    lang::{PatternExpr, RewriteCmpOp, RewriteDef, RewriteGuard, RewriteParam, RewriteParamType},
};

/// Parse one rule from the `rewrite` keyword through its closing brace.
/// The input includes following items and EOF. Return the rule and the number
/// of tokens consumed. The dispatcher supplies the rule's documentation.
pub type RewriteParser<'a> = dyn Fn(&[Token]) -> Result<(RewriteDef, usize), ParseError> + 'a;

impl Parser<'_> {
    pub(super) fn parse_rewrite_with_attrs(
        &mut self,
        attrs: KernelAttrs,
    ) -> Result<RewriteDef, ParseError> {
        let rw_span = self.peek().span;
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
        if let Some(parse) = self.v2_registry.rewrites {
            let mut rule = self.cur().parse_flat_item("rewrite", parse)?;
            rule.doc = attrs.doc.unwrap_or_default();
            return Ok(rule);
        }
        self.cur().expect_keyword("rewrite")?;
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
}
