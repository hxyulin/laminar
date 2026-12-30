//! Decode complete rewrite rules from version six of the Laminar parser.

use std::collections::BTreeMap;

use laminar_core::{
    dsl::ArgRole,
    lang::{
        GraphAttrValue, GraphTypeRef, PatternExpr, RewriteCmpOp, RewriteDef, RewriteGuard,
        RewriteParam, RewriteParamType,
        parser::{parse_arg_role, parse_encoding},
    },
};

use super::{
    Decoder, K, ParseError, ROLE, Token, WordExecutable,
    expressions::{DUPLICATE, KEY, OP},
    invalid, types,
};

const PARAM: u32 = 9;
const SCALAR: u32 = 13;
const RULE: u32 = 55;
const BOOL: u32 = 56;
const VAR: u32 = 57;
const CALL_END: u32 = 58;
const FAT_ARROW: u32 = 59;
const WHERE: u32 = 60;
const TOLERANCE: u32 = 61;
const DTYPE: u32 = 62;
const RANK: u32 = 63;
const AND: u32 = 64;
const OR: u32 = 65;

impl WordExecutable {
    /// Read a single rule from its keyword through the closing brace.
    /// The module dispatcher applies documentation from preceding attributes.
    pub fn parse_rewrite(&self, tokens: &[Token]) -> Result<(RewriteDef, usize), ParseError> {
        self.parse_fragment(tokens, 13, |prefix, events, issue, site| {
            let error = (issue != 0 && issue != DUPLICATE)
                .then(|| diagnostic(issue, site, prefix))
                .transpose()?;
            let mut decoder = Decoder {
                tokens: prefix,
                events,
                pos: 0,
                error,
            };
            let rule = decoder.rewrite((issue == DUPLICATE).then_some(site))?;
            if issue != 0 || !decoder.events.is_empty() || decoder.pos != prefix.len() {
                return Err(invalid("unexpected trailing rewrite data"));
            }
            Ok(rule)
        })
    }
}

struct Call<'a> {
    op: &'a str,
    args: Vec<PatternExpr>,
    attrs: BTreeMap<String, GraphAttrValue>,
}

impl<'a> Decoder<'a> {
    fn rewrite(&mut self, duplicate: Option<&Token>) -> Result<RewriteDef, ParseError> {
        self.expect(&K::Ident("rewrite".into()))?;
        let name = self.name(RULE)?.to_owned();
        let mut params = Vec::new();
        self.list(true, |d| {
            let name = d.name(PARAM)?.to_owned();
            d.expect(&K::Colon)?;
            params.push(RewriteParam {
                name,
                ty: d.rewrite_type()?,
            });
            Ok(())
        })?;
        self.expect(&K::LBrace)?;
        let lhs = self.pattern(duplicate)?;
        self.event(FAT_ARROW)?;
        self.expect(&K::FatArrow)?;
        let rhs = self.pattern(duplicate)?;
        let guard = if matches!(self.events.first(), Some([WHERE, _])) {
            if self.name(WHERE)? != "where" {
                return Err(invalid("expected where keyword"));
            }
            Some(self.guard()?)
        } else {
            None
        };
        self.expect(&K::Semi)?;
        self.expect(&K::RBrace)?;
        let max_abs_tol = guard
            .as_ref()
            .and_then(RewriteGuard::min_max_abs_err)
            .unwrap_or(1e-5);
        Ok(RewriteDef {
            name,
            doc: String::new(),
            params,
            lhs,
            rhs,
            guard,
            max_abs_tol,
        })
    }

    fn rewrite_type(&mut self) -> Result<RewriteParamType, ParseError> {
        let index = self.pos;
        let role = match self.events.first() {
            Some([BOOL, _]) => {
                if self.name(BOOL)? != "bool" {
                    return Err(invalid("expected bool type"));
                }
                return Ok(RewriteParamType::Bool);
            }
            Some([SCALAR, _]) => {
                let name = self.name(SCALAR)?;
                return Ok(RewriteParamType::Scalar(parse_encoding(
                    name,
                    self.tokens[index].span,
                )?));
            }
            Some([ROLE, _]) => parse_arg_role(self.name(ROLE)?, self.tokens[index].span)?,
            _ => ArgRole::ActivationIn,
        };
        let (GraphTypeRef::Tensor(ty), _) = self.reference()? else {
            return Err(invalid("expected concrete rewrite tensor"));
        };
        Ok(RewriteParamType::Tensor { role, ty })
    }

    // Each open call owns its argument list and attribute namespace. Avoid
    // recursive descent into a nesting depth supplied by the saved parser.
    fn pattern(&mut self, duplicate: Option<&Token>) -> Result<PatternExpr, ParseError> {
        let mut calls: Vec<Call<'a>> = Vec::new();
        loop {
            let value = match self.events.first() {
                Some([VAR, _]) => PatternExpr::Var(self.name(VAR)?.to_owned()),
                Some([OP, _]) => {
                    let op = self.name(OP)?;
                    self.expect(&K::LParen)?;
                    calls.push(Call {
                        op,
                        args: Vec::new(),
                        attrs: BTreeMap::new(),
                    });
                    continue;
                }
                Some([KEY, _]) => {
                    let call = calls
                        .last_mut()
                        .ok_or_else(|| invalid("attribute outside pattern call"))?;
                    self.named(&mut call.attrs, duplicate, "pattern", call.op)?;
                    self.pattern_separator()?;
                    continue;
                }
                Some([CALL_END, _]) => {
                    let call = calls
                        .pop()
                        .ok_or_else(|| invalid("unmatched pattern end"))?;
                    self.event(CALL_END)?;
                    self.expect(&K::RParen)?;
                    PatternExpr::Call {
                        op: call.op.into(),
                        args: call.args,
                        attrs: call.attrs,
                    }
                }
                _ => return Err(self.missing()),
            };
            let Some(call) = calls.last_mut() else {
                return Ok(value);
            };
            call.args.push(value);
            self.pattern_separator()?;
        }
    }

    fn pattern_separator(&mut self) -> Result<(), ParseError> {
        if matches!(self.events.first(), Some([CALL_END, _])) {
            self.consume(&K::Comma);
            Ok(())
        } else {
            self.expect(&K::Comma)
        }
    }

    // Fold postfix predicates and check each subtree's source extent. The
    // parser supplies precedence. A reduction must join adjacent operands.
    fn guard(&mut self) -> Result<RewriteGuard, ParseError> {
        let mut stack: Vec<(usize, RewriteGuard, usize)> = Vec::new();
        while let Some((&[tag @ TOLERANCE..=OR, index], rest)) = self.events.split_first() {
            self.events = rest;
            let i = index as usize;
            let token = self
                .tokens
                .get(i)
                .filter(|_| i >= self.pos)
                .ok_or_else(|| invalid("invalid predicate index"))?;
            let (mut start, value, mut end) = if matches!(tag, AND | OR) {
                let missing = || invalid("missing guard operand");
                let (right, rhs, end) = stack.pop().ok_or_else(missing)?;
                let (start, lhs, left) = stack.pop().ok_or_else(missing)?;
                if left != i || right != i + 1 {
                    return Err(invalid("misplaced guard operator"));
                }
                let value = match (tag, &token.kind) {
                    (AND, K::AndAnd) => RewriteGuard::And(Box::new(lhs), Box::new(rhs)),
                    (OR, K::OrOr) => RewriteGuard::Or(Box::new(lhs), Box::new(rhs)),
                    _ => return Err(invalid("incorrect guard operator")),
                };
                (start, value, end)
            } else {
                let width = if tag == TOLERANCE { 3 } else { 6 };
                let tokens = self
                    .tokens
                    .get(i..i + width)
                    .ok_or_else(|| invalid("truncated predicate"))?;
                (i, predicate(tag, tokens)?, i + width)
            };
            while start > self.pos
                && self.tokens[start - 1].kind == K::LParen
                && self.tokens.get(end).is_some_and(|t| t.kind == K::RParen)
            {
                start -= 1;
                end += 1;
            }
            if stack.last().is_some_and(|(_, _, prev)| *prev >= start) {
                return Err(invalid("overlapping guard operands"));
            }
            stack.push((start, value, end));
        }
        // Incomplete predicates emit no events. Earlier complete dtype and
        // rank conversions must still take precedence over a later error.
        if self.events.is_empty()
            && let Some(error) = self.error.take()
        {
            return Err(error);
        }
        let Some((start, guard, end)) = stack.pop() else {
            return Err(invalid("missing rewrite guard"));
        };
        if !stack.is_empty() || start != self.pos {
            return Err(invalid("incomplete rewrite guard"));
        }
        self.pos = end;
        Ok(guard)
    }
}

fn predicate(tag: u32, tokens: &[Token]) -> Result<RewriteGuard, ParseError> {
    let K::Ident(name) = &tokens[0].kind else {
        return Err(invalid("missing predicate name"));
    };
    if tag == TOLERANCE {
        if name != "max_abs_err" || tokens[1].kind != K::Le {
            return Err(invalid("invalid tolerance predicate"));
        }
        let tol = match tokens[2].kind {
            K::Float(f) => f,
            K::Int(n) => n as f64,
            _ => return Err(invalid("invalid tolerance value")),
        };
        return Ok(RewriteGuard::MaxAbsErrLe(tol));
    }
    let K::Ident(var) = &tokens[2].kind else {
        return Err(invalid("expected guard variable"));
    };
    if tokens[1].kind != K::LParen || tokens[3].kind != K::RParen {
        return Err(invalid("expected guard parentheses"));
    }
    let var = var.clone();
    let span = tokens[5].span;
    match (tag, name.as_str(), &tokens[5].kind) {
        (DTYPE, "dtype", K::Ident(encoding)) => {
            let eq = match tokens[4].kind {
                K::EqEq => true,
                K::BangEq => false,
                _ => return Err(invalid("invalid dtype operator")),
            };
            Ok(RewriteGuard::DtypeCmp {
                var,
                eq,
                dtype: parse_encoding(encoding, span)?,
            })
        }
        (RANK, "rank", K::Int(n)) => {
            let op = match tokens[4].kind {
                K::EqEq => RewriteCmpOp::Eq,
                K::BangEq => RewriteCmpOp::Ne,
                K::Lt => RewriteCmpOp::Lt,
                K::Le => RewriteCmpOp::Le,
                K::Gt => RewriteCmpOp::Gt,
                K::Ge => RewriteCmpOp::Ge,
                _ => return Err(invalid("invalid rank operator")),
            };
            let rank = usize::try_from(*n)
                .map_err(|_| ParseError::new(span, format!("rank value `{n}` overflows usize")))?;
            Ok(RewriteGuard::RankCmp { var, op, rank })
        }
        _ => Err(invalid("invalid guard predicate")),
    }
}

fn diagnostic(issue: u32, token: &Token, prefix: &[Token]) -> Result<ParseError, ParseError> {
    let expected = match issue {
        1..=10 | 18 => return types::diagnostic(issue, token, prefix),
        19 => "`(`",
        20 => "`:`",
        62 => "negative float attribute",
        64 => "`rewrite`",
        65 => "rewrite name",
        66 => "rewrite parameter name",
        67 => "`Tensor`, role + `Tensor`, scalar dtype, or `bool`",
        68 => "`Tensor`",
        69 => "`{`",
        70 => "pattern expression identifier",
        71 => "`=>`",
        72 => "`}`",
        73 => "rewrite guard predicate",
        74 => {
            let K::Ident(name) = &token.kind else {
                return Err(invalid("missing unknown predicate"));
            };
            return Ok(ParseError::new(
                token.span,
                format!(
                    "unknown rewrite guard predicate `{name}`; expected `max_abs_err`, `dtype(...)`, or `rank(...)`"
                ),
            ));
        }
        75 => "`<=`",
        76 => "numeric tolerance after `max_abs_err <=`",
        77 => "tensor variable name",
        78 | 80 => {
            let [
                ..,
                Token {
                    kind: K::Ident(var),
                    ..
                },
                Token {
                    kind: K::RParen, ..
                },
            ] = prefix
            else {
                return Err(invalid("missing guard variable"));
            };
            let op = if issue == 78 {
                format!("`==` or `!=` after `dtype({var})`")
            } else {
                format!("comparison operator after `rank({var})`")
            };
            return Ok(ParseError::new(
                token.span,
                format!("expected {op}, found {}", token.kind.describe()),
            ));
        }
        79 => "dtype encoding",
        81 => "rank",
        _ => return Err(invalid("unexpected rewrite diagnostic")),
    };
    Ok(ParseError::new(
        token.span,
        format!("expected {expected}, found {}", token.kind.describe()),
    ))
}
