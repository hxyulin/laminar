//! Fold the Laminar parser's postfix events without re-parsing precedence.
//! Every reduction must join adjacent spans in the original token sequence.

use laminar_core::lang::{
    ComptimeBinOp as Op, ComptimeExpr as Expr, ComptimeUnaryOp as Unary, lexer::Token,
};

use super::{Decoder, K, ParseError, invalid};

const EXPR: u32 = 102;
const END: u32 = 103;
const INT: u32 = 104;
const STRING: u32 = 105;
const BOOL: u32 = 106;
const IDENT: u32 = 107;
const ASSOC: u32 = 108;
const CALL: u32 = 109;
const CALL_END: u32 = 110;
const UNARY: u32 = 111;
const BINARY: u32 = 112;
const CONDITIONAL: u32 = 113;
const INTERP: u32 = 114;

struct Node {
    start: usize,
    value: Expr,
    end: usize,
}

struct Call {
    start: usize,
    name: String,
    first: usize,
    base: usize,
}

impl Decoder<'_, '_> {
    pub(super) fn expr(&mut self) -> Result<Expr, ParseError> {
        self.event(EXPR)?;
        let Some(n) = self.events.iter().position(|e| e[0] == END) else {
            // Partial expressions still report integer conversion errors before
            // the later syntax error, even when a surrounding group is open.
            for &[tag, index] in self.events {
                if tag == INT {
                    integer(self.tokens, index as usize)?;
                }
            }
            self.events = &[];
            return Err(self.missing());
        };
        let (events, tail) = self.events.split_at(n);
        self.events = tail;
        let end = tail[0][1] as usize;
        let tokens = self
            .tokens
            .get(..end)
            .ok_or_else(|| invalid("expression exceeds fragment"))?;
        let value = fold(tokens, self.pos, events)?;
        self.pos = end;
        self.event(END)?;
        Ok(value)
    }
}

fn integer(tokens: &[Token], i: usize) -> Result<i64, ParseError> {
    let Some(Token {
        kind: K::Int(n),
        span,
    }) = tokens.get(i)
    else {
        return Err(invalid("expected integer"));
    };
    i64::try_from(*n)
        .map_err(|_| ParseError::new(*span, format!("comptime integer `{n}` exceeds i64::MAX")))
}

fn malformed() -> ParseError {
    invalid("invalid compile-time expression")
}

fn fold(tokens: &[Token], start: usize, events: &[[u32; 2]]) -> Result<Expr, ParseError> {
    let mut stack: Vec<Node> = Vec::new();
    let mut calls: Vec<Call> = Vec::new();
    for &[tag, index] in events {
        let i = index as usize;
        let token = tokens.get(i).ok_or_else(malformed)?;
        let mut node = match (tag, &token.kind) {
            (CALL, K::Ident(name)) => {
                let (name, open) = if let [Some(K::Colon), Some(K::Colon), Some(K::Ident(member))] =
                    kinds(tokens, i + 1)
                {
                    (format!("{name}::{member}"), i + 4)
                } else {
                    (name.clone(), i + 1)
                };
                if kind(tokens, open) != Some(&K::LParen) {
                    return Err(malformed());
                }
                calls.push(Call {
                    start: i,
                    name,
                    first: open + 1,
                    base: stack.len(),
                });
                continue;
            }
            (CALL_END, K::RParen) => {
                let call = calls.pop().ok_or_else(malformed)?;
                call.finish(tokens, i, &mut stack)?
            }
            (UNARY, op) => {
                let rhs = stack.pop().ok_or_else(malformed)?;
                if rhs.start != i + 1 {
                    return Err(malformed());
                }
                let value = match (op, rhs.value) {
                    (K::Minus, Expr::Int(n)) => Expr::Int(-n),
                    (K::Minus, expr) => Expr::Unary {
                        op: Unary::Neg,
                        expr: Box::new(expr),
                    },
                    (K::Bang, expr) => Expr::Unary {
                        op: Unary::Not,
                        expr: Box::new(expr),
                    },
                    _ => return Err(malformed()),
                };
                Node {
                    start: i,
                    value,
                    end: rhs.end,
                }
            }
            (BINARY, op) => {
                let rhs = stack.pop().ok_or_else(malformed)?;
                let lhs = stack.pop().ok_or_else(malformed)?;
                if lhs.end != i || rhs.start != i + 1 {
                    return Err(malformed());
                }
                Node {
                    start: lhs.start,
                    value: Expr::Binary {
                        op: binary(op)?,
                        lhs: Box::new(lhs.value),
                        rhs: Box::new(rhs.value),
                    },
                    end: rhs.end,
                }
            }
            (CONDITIONAL, K::Ident(name)) if name == "if" => conditional(tokens, i, &mut stack)?,
            (INTERP, K::Ident(name)) if name == "ident" => {
                let inner = stack.pop().ok_or_else(malformed)?;
                if inner.start != i + 2
                    || kind(tokens, i + 1) != Some(&K::LParen)
                    || kind(tokens, inner.end) != Some(&K::RParen)
                {
                    return Err(malformed());
                }
                Node {
                    start: i,
                    value: Expr::IdentInterp(Box::new(inner.value)),
                    end: inner.end + 1,
                }
            }
            _ => atom(tokens, i, tag, token)?,
        };
        let first = calls.last().map_or(start, |call| call.first);
        node.group(tokens, first);
        if node.start < first || stack.last().is_some_and(|n| n.end > node.start) {
            return Err(malformed());
        }
        stack.push(node);
    }
    let node = stack.pop().ok_or_else(malformed)?;
    if !calls.is_empty() || !stack.is_empty() || node.start != start || node.end != tokens.len() {
        return Err(malformed());
    }
    Ok(node.value)
}

fn kind(tokens: &[Token], i: usize) -> Option<&K> {
    tokens.get(i).map(|t| &t.kind)
}

fn kinds(tokens: &[Token], i: usize) -> [Option<&K>; 3] {
    [kind(tokens, i), kind(tokens, i + 1), kind(tokens, i + 2)]
}

fn atom(tokens: &[Token], i: usize, tag: u32, token: &Token) -> Result<Node, ParseError> {
    let mut end = i + 1;
    let value = match (tag, &token.kind) {
        (INT, K::Int(_)) => {
            if let Some(Token {
                kind: K::Ident(name),
                span,
            }) = tokens.get(end)
                && span.line == token.span.line
                && matches!(name.as_str(), "u" | "u32" | "u64" | "i" | "i32" | "i64")
            {
                end += 1;
            }
            Expr::Int(integer(tokens, i)?)
        }
        (STRING, K::String(text)) => Expr::Str(text.clone()),
        (BOOL, K::Ident(name)) if matches!(name.as_str(), "true" | "false") => {
            Expr::Bool(name == "true")
        }
        (IDENT, K::Ident(name)) if !matches!(name.as_str(), "true" | "false" | "if") => {
            Expr::Ident(name.clone())
        }
        (ASSOC, K::Ident(codec)) => {
            let [Some(K::Colon), Some(K::Colon), Some(K::Ident(member))] = kinds(tokens, end)
            else {
                return Err(malformed());
            };
            end += 3;
            Expr::CodecAssoc {
                codec: codec.clone(),
                member: member.clone(),
            }
        }
        _ => return Err(malformed()),
    };
    Ok(Node {
        start: i,
        value,
        end,
    })
}

impl Node {
    fn group(&mut self, tokens: &[Token], first: usize) {
        while self.start > first
            && tokens[self.start - 1].kind == K::LParen
            && kind(tokens, self.end) == Some(&K::RParen)
        {
            if self.start >= first + 2
                && let K::Ident(name) = &tokens[self.start - 2].kind
            {
                if name == "ident" {
                    break;
                }
                if name == "comptime" {
                    self.start -= 1;
                }
            }
            self.start -= 1;
            self.end += 1;
        }
    }
}

impl Call {
    fn finish(
        self,
        tokens: &[Token],
        close: usize,
        stack: &mut Vec<Node>,
    ) -> Result<Node, ParseError> {
        if self.base > stack.len() {
            return Err(malformed());
        }
        let mut next = self.first;
        let mut args = Vec::new();
        for arg in stack.drain(self.base..) {
            if arg.start != next
                || arg.end > close
                || (arg.end != close && kind(tokens, arg.end) != Some(&K::Comma))
            {
                return Err(malformed());
            }
            next = arg.end + usize::from(arg.end != close);
            args.push(arg.value);
        }
        if next != close {
            return Err(malformed());
        }
        Ok(Node {
            start: self.start,
            value: Expr::Call {
                callee: self.name,
                args,
            },
            end: close + 1,
        })
    }
}

fn conditional(tokens: &[Token], i: usize, stack: &mut Vec<Node>) -> Result<Node, ParseError> {
    let no = stack.pop().ok_or_else(malformed)?;
    let yes = stack.pop().ok_or_else(malformed)?;
    let cond = stack.pop().ok_or_else(malformed)?;
    if cond.start != i + 1
        || kind(tokens, cond.end) != Some(&K::LBrace)
        || yes.start != cond.end + 1
        || kind(tokens, yes.end) != Some(&K::RBrace)
        || !matches!(kind(tokens,yes.end+1),Some(K::Ident(s)) if s=="else")
    {
        return Err(malformed());
    }
    let end = match kind(tokens, yes.end + 2) {
        Some(K::LBrace) if no.start == yes.end + 3 && kind(tokens, no.end) == Some(&K::RBrace) => {
            no.end + 1
        }
        Some(K::Ident(s)) if s == "if" && no.start == yes.end + 2 => no.end,
        _ => return Err(malformed()),
    };
    Ok(Node {
        start: i,
        end,
        value: Expr::If {
            cond: Box::new(cond.value),
            then_expr: Box::new(yes.value),
            else_expr: Box::new(no.value),
        },
    })
}

fn binary(kind: &K) -> Result<Op, ParseError> {
    Ok(match kind {
        K::Plus => Op::Add,
        K::Minus => Op::Sub,
        K::Star => Op::Mul,
        K::Slash => Op::Div,
        K::Percent => Op::Rem,
        K::EqEq => Op::Eq,
        K::BangEq => Op::Ne,
        K::Lt => Op::Lt,
        K::Le => Op::Le,
        K::Gt => Op::Gt,
        K::Ge => Op::Ge,
        K::AndAnd => Op::And,
        K::OrOr => Op::Or,
        _ => return Err(malformed()),
    })
}
