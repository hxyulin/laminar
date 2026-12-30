//! Assemble scalar IR from the selected grammar's events. Both grammars use
//! the same call resolver, including recursive helper expansion.

use super::{
    ParseError, ScalarBinaryOp, ScalarBound, ScalarDomain, ScalarExpr, ScalarIndex, ScalarParser,
    ScalarStmt, ScalarUnaryOp, Span, Token, TokenKind as K, comptime_val_to_scalar_expr,
    eval_codec_assoc,
};
use crate::lang::V2Registry;
use ScalarEvent as E;

/// The start token is the first axis name or an inline body's opening brace.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScalarRequest {
    /// One axis and a statement block.
    Map,
    /// Two or three axes and a statement block.
    ReduceRows,
    /// Inlined value helper. A final expression may supply its return value.
    ValueBody,
    /// Inlined statement helper.
    VoidBody,
}

/// Scalar syntax events paired with zero-based token offsets in [`ScalarSyntax`].
/// Statements start with their kind. Expressions use postfix operators and
/// delimit nested argument and index lists explicitly.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScalarEvent {
    /// Axis name before the bound expression.
    Axis = 1,
    /// End of a range expression, pointing back to its first token.
    Bound,
    /// Statement block opening brace.
    Open,
    /// Statement block closing brace.
    Close,
    /// Immutable binding name.
    Let,
    /// Mutable binding name.
    LetMut,
    /// Assignment target.
    Assign,
    /// Store buffer before its index and value.
    Store,
    /// Atomic addition buffer before its index and value.
    Atomic,
    /// Loop variable before the bound and block.
    For,
    /// Start of a once block.
    Once,
    /// Start of an if statement.
    If,
    /// Start of an else block or nested if statement.
    Else,
    /// End of an if statement, pointing back to its keyword.
    EndIf,
    /// First name of a known helper called as a statement.
    StatementCall,
    /// Closing parenthesis of a statement call.
    EndStatementCall,
    /// Terminating semicolon.
    Semi,
    /// Explicit return with an optional expression.
    Return,
    /// First token of an implicit return expression.
    Tail,
    /// Integer literal.
    Int,
    /// Floating-point literal.
    Float,
    /// Minus before a floating-point literal.
    NegativeFloat,
    /// Boolean literal.
    Bool,
    /// Variable reference.
    Variable,
    /// Buffer name before its index.
    Load,
    /// Closing bracket after one index.
    Index1,
    /// Closing bracket after two indices.
    Index2,
    /// Unary operator after its operand.
    Unary,
    /// Single-token binary operator after both operands.
    Binary,
    /// First token of a shift operator after both operands.
    Shift,
    /// If keyword after a condition and two expression branches.
    Select,
    /// First name of a call before its arguments.
    Call,
    /// Closing parenthesis of a call expression.
    EndCall,
    /// First name of an associated constant.
    Assoc,
    /// Rounding target after the input expression.
    Round,
    /// The call lacks a semicolon. Keep argument effects and retry the keyword.
    RewindCall,
}

/// A successful parse consumes through the matching closing brace, excluding EOF.
/// On a syntax error, completed events still run to surface earlier resolution errors.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ScalarSyntax {
    /// Length of the parsed token prefix.
    pub consumed: usize,
    /// Syntax in evaluation order.
    pub events: Vec<(ScalarEvent, usize)>,
    /// Terminal syntax error, if any.
    pub error: Option<ParseError>,
}

/// Parse a scalar prefix in the current helper and codec scope.
pub type ScalarGrammar<'a> =
    dyn Fn(&[Token], ScalarRequest, &V2Registry) -> Result<ScalarSyntax, ParseError> + 'a;

fn invalid(span: Span) -> ParseError {
    ParseError::new(span, "invalid scalar parser events")
}

struct Events<'a> {
    tokens: &'a [Token],
    rest: std::vec::IntoIter<(E, usize)>,
    error: Option<ParseError>,
    consumed: usize,
    next_brace: usize,
}

impl<'a> Events<'a> {
    fn new(
        tokens: &'a [Token],
        syntax: ScalarSyntax,
        request: ScalarRequest,
    ) -> Result<Self, ParseError> {
        let ScalarSyntax {
            consumed,
            events,
            error,
        } = syntax;
        let helper = matches!(request, ScalarRequest::ValueBody | ScalarRequest::VoidBody);
        let first = if helper { E::Open } else { E::Axis };
        if consumed >= tokens.len()
            || (error.is_none()
                && (consumed == 0
                    || events.first() != Some(&(first, 0))
                    || events.last() != Some(&(E::Close, consumed - 1))
                    || (helper && consumed + 1 != tokens.len())))
        {
            return Err(invalid(tokens[0].span));
        }
        Ok(Self {
            tokens: if error.is_some() {
                tokens
            } else {
                &tokens[..consumed]
            },
            rest: events.into_iter(),
            error,
            consumed,
            next_brace: 0,
        })
    }

    fn span(&self) -> Span {
        self.rest
            .as_slice()
            .first()
            .and_then(|&(_, pos)| self.tokens.get(pos))
            .unwrap_or(&self.tokens[0])
            .span
    }

    fn peek(&self) -> Result<E, ParseError> {
        self.rest
            .as_slice()
            .first()
            .map(|&(event, _)| event)
            .ok_or_else(|| self.error.clone().unwrap_or_else(|| invalid(self.span())))
    }

    fn take(&mut self, expected: E) -> Result<usize, ParseError> {
        if self.peek()? != expected {
            return Err(invalid(self.span()));
        }
        let (_, pos) = self.rest.next().ok_or_else(|| invalid(self.span()))?;
        let token = self.tokens.get(pos).ok_or_else(|| invalid(self.span()))?;
        let valid = match expected {
            E::Open | E::Close => {
                // Every nested block must make progress even on a malformed reply.
                if pos < self.next_brace {
                    return Err(invalid(token.span));
                }
                self.next_brace = pos + 1;
                token.kind
                    == if expected == E::Open {
                        K::LBrace
                    } else {
                        K::RBrace
                    }
            }
            E::Index1 | E::Index2 => token.kind == K::RBracket,
            E::EndCall | E::EndStatementCall => token.kind == K::RParen,
            E::Semi => token.kind == K::Semi,
            _ => true,
        };
        if !valid {
            return Err(invalid(token.span));
        }
        Ok(pos)
    }

    fn name(&self, pos: usize) -> Result<&'a str, ParseError> {
        match self.tokens.get(pos) {
            Some(Token {
                kind: K::Ident(name),
                ..
            }) => Ok(name),
            _ => Err(invalid(self.span())),
        }
    }

    fn member(&self, pos: usize) -> Result<Option<(&'a str, Span)>, ParseError> {
        if let [
            Token { kind: K::Colon, .. },
            Token { kind: K::Colon, .. },
            ..,
        ] = &self.tokens[pos + 1..]
        {
            let member = self.name(pos + 3)?;
            Ok(Some((member, self.tokens[pos + 3].span)))
        } else {
            Ok(None)
        }
    }

    fn qualified(&self, pos: usize) -> Result<(String, Span), ParseError> {
        let first = self.name(pos)?;
        if let Some((member, span)) = self.member(pos)? {
            Ok((format!("{first}::{member}"), span))
        } else {
            Ok((first.to_owned(), self.tokens[pos].span))
        }
    }

    fn finish(self, pos: &mut usize) -> Result<(), ParseError> {
        if let Some(error) = self.error {
            return Err(error);
        }
        if self.rest.len() != 0 {
            return Err(invalid(self.span()));
        }
        *pos += self.consumed;
        Ok(())
    }
}

impl<'a> ScalarParser<'a> {
    fn read_events(
        &self,
        grammar: &ScalarGrammar<'_>,
        request: ScalarRequest,
    ) -> Result<Events<'a>, ParseError> {
        let tokens = &self.cur.tokens[*self.cur.pos..];
        let syntax = grammar(tokens, request, &self.v2_registry.items)?;
        Events::new(tokens, syntax, request)
    }

    pub(super) fn kernel_events(
        &mut self,
        grammar: &ScalarGrammar<'_>,
        request: ScalarRequest,
    ) -> Result<(ScalarDomain, Vec<ScalarStmt>), ParseError> {
        let mut input = self.read_events(grammar, request)?;
        let (var, bound) = self.axis(&mut input)?;
        let domain = if request == ScalarRequest::Map {
            ScalarDomain::Map { var, bound }
        } else {
            let second = self.axis(&mut input)?;
            let (group_var, groups_bound, (row_var, rows_bound), (col_var, cols_bound)) =
                if input.peek()? == E::Axis {
                    (Some(var), Some(bound), second, self.axis(&mut input)?)
                } else {
                    (None, None, (var, bound), second)
                };
            ScalarDomain::ReduceRows {
                group_var,
                groups_bound,
                row_var,
                rows_bound,
                col_var,
                cols_bound,
            }
        };
        let body = self.block(&mut input)?;
        input.finish(self.cur.pos)?;
        Ok((domain, body))
    }

    fn axis(&mut self, input: &mut Events<'_>) -> Result<(String, ScalarBound), ParseError> {
        let pos = input.take(E::Axis)?;
        Ok((input.name(pos)?.to_owned(), self.event_bound(input)?))
    }

    fn event_bound(&mut self, input: &mut Events<'_>) -> Result<ScalarBound, ParseError> {
        let expr = self.value(input)?;
        let pos = input.take(E::Bound)?;
        Self::bound(expr, input.tokens[pos].span)
    }

    pub(super) fn helper_events(
        &mut self,
        grammar: &ScalarGrammar<'_>,
        expect_value: bool,
    ) -> Result<(Vec<ScalarStmt>, Option<ScalarExpr>), ParseError> {
        let request = if expect_value {
            ScalarRequest::ValueBody
        } else {
            ScalarRequest::VoidBody
        };
        let mut input = self.read_events(grammar, request)?;
        input.take(E::Open)?;
        let mut body = Vec::new();
        let mut value = None;
        loop {
            match input.peek()? {
                E::Close => break,
                E::Return => {
                    input.take(E::Return)?;
                    if input.peek()? != E::Semi {
                        value = Some(self.value(&mut input)?);
                    }
                    input.take(E::Semi)?;
                    break;
                }
                E::Tail if expect_value => {
                    input.take(E::Tail)?;
                    value = Some(self.value(&mut input)?);
                    break;
                }
                _ => self.statement(&mut input, &mut body)?,
            }
        }
        body.append(&mut self.pending_stmts);
        input.take(E::Close)?;
        input.finish(self.cur.pos)?;
        Ok((body, value))
    }

    fn block(&mut self, input: &mut Events<'_>) -> Result<Vec<ScalarStmt>, ParseError> {
        input.take(E::Open)?;
        // Inline calls in the condition or bound belong before the enclosing statement.
        let saved = std::mem::take(&mut self.pending_stmts);
        let mut body = Vec::new();
        while input.peek()? != E::Close {
            self.statement(input, &mut body)?;
        }
        input.take(E::Close)?;
        self.pending_stmts = saved;
        Ok(body)
    }

    fn statement(
        &mut self,
        input: &mut Events<'_>,
        out: &mut Vec<ScalarStmt>,
    ) -> Result<(), ParseError> {
        let event = input.peek()?;
        let pos = input.take(event)?;
        let span = input.tokens[pos].span;
        let stmt = match event {
            E::Let | E::LetMut | E::Assign => {
                let name = input.name(pos)?.to_owned();
                let expr = self.value(input)?;
                input.take(E::Semi)?;
                match event {
                    E::Let => ScalarStmt::Let { name, expr },
                    E::LetMut => ScalarStmt::LetMut { name, expr },
                    _ => ScalarStmt::Assign { name, expr },
                }
            }
            E::Store | E::Atomic => {
                let buf = input.name(pos)?.to_owned();
                let indices = self.values(input)?;
                let index = input.index(indices)?;
                let value = self.value(input)?;
                input.take(E::Semi)?;
                if event == E::Store {
                    ScalarStmt::Store { buf, index, value }
                } else {
                    ScalarStmt::AtomicAdd { buf, index, value }
                }
            }
            E::Once => ScalarStmt::Once {
                body: self.block(input)?,
            },
            E::For => ScalarStmt::For {
                var: input.name(pos)?.to_owned(),
                bound: self.event_bound(input)?,
                body: self.block(input)?,
            },
            E::If => self.conditional(input, pos)?,
            E::StatementCall => {
                let (name, _) = input.qualified(pos)?;
                let call = self
                    .scalar_statement(&name, span)?
                    .ok_or_else(|| invalid(span))?;
                let args = self.values(input)?;
                if input.peek()? == E::RewindCall {
                    // Mirror try_parse_inline_call_stmt rewinding the cursor. The
                    // next events describe a keyword statement at the same site.
                    input.take(E::RewindCall)?;
                    return Ok(());
                }
                input.take(E::EndStatementCall)?;
                input.take(E::Semi)?;
                let (body, _) = self.inline_scalar_fn(call, args, false)?;
                out.append(&mut self.pending_stmts);
                out.extend(body);
                return Ok(());
            }
            _ => return Err(invalid(span)),
        };
        out.append(&mut self.pending_stmts);
        out.push(stmt);
        Ok(())
    }

    fn conditional(
        &mut self,
        input: &mut Events<'_>,
        pos: usize,
    ) -> Result<ScalarStmt, ParseError> {
        let cond = self.value(input)?;
        let then_stmts = self.block(input)?;
        let else_stmts = if input.peek()? == E::Else {
            input.take(E::Else)?;
            if input.peek()? == E::If {
                let nested = input.take(E::If)?;
                vec![self.conditional(input, nested)?]
            } else {
                self.block(input)?
            }
        } else {
            Vec::new()
        };
        if input.take(E::EndIf)? != pos {
            return Err(invalid(input.tokens[pos].span));
        }
        Ok(ScalarStmt::If {
            cond,
            then_stmts,
            else_stmts,
        })
    }
}

impl Events<'_> {
    fn index(&mut self, mut values: Vec<ScalarExpr>) -> Result<ScalarIndex, ParseError> {
        let event = self.peek()?;
        let pos = self.take(event)?;
        let span = self.tokens[pos].span;
        let last = values.pop().ok_or_else(|| invalid(span))?;
        match (event, values.len()) {
            (E::Index1, 0) => Ok(ScalarIndex::Idx1(Box::new(last))),
            (E::Index2, 1) => Ok(ScalarIndex::Idx2(
                Box::new(values.remove(0)),
                Box::new(last),
            )),
            _ => Err(invalid(span)),
        }
    }
}

impl ScalarParser<'_> {
    fn value(&mut self, input: &mut Events<'_>) -> Result<ScalarExpr, ParseError> {
        self.values(input)?
            .try_into()
            .map(|[value]: [ScalarExpr; 1]| value)
            .map_err(|_| invalid(input.span()))
    }

    /// Each nested call or load gets its own operand stack. At a statement
    /// boundary the remaining operands are its argument list or single value.
    fn values(&mut self, input: &mut Events<'_>) -> Result<Vec<ScalarExpr>, ParseError> {
        let mut frames = Vec::new();
        let mut values = Vec::new();
        loop {
            let event = input.peek()?;
            let expr = match event {
                E::Load | E::Call => {
                    let pos = input.take(event)?;
                    frames.push((event, pos, std::mem::take(&mut values)));
                    continue;
                }
                E::EndCall => {
                    let Some((E::Call, pos, outer)) = frames.pop() else {
                        return Err(invalid(input.span()));
                    };
                    input.take(E::EndCall)?;
                    let (name, span) = input.qualified(pos)?;
                    let args = std::mem::replace(&mut values, outer);
                    self.resolve_call(&name, span, args)?
                }
                E::Index1 | E::Index2 if !frames.is_empty() => {
                    let Some((E::Load, pos, outer)) = frames.pop() else {
                        return Err(invalid(input.span()));
                    };
                    let indices = std::mem::replace(&mut values, outer);
                    ScalarExpr::Load {
                        buf: input.name(pos)?.to_owned(),
                        index: input.index(indices)?,
                    }
                }
                E::Int | E::Float | E::NegativeFloat | E::Bool | E::Variable | E::Assoc => {
                    let pos = input.take(event)?;
                    self.atom(input, event, pos)?
                }
                E::Unary | E::Binary | E::Shift | E::Select | E::Round => {
                    let pos = input.take(event)?;
                    Self::operator(input, event, pos, &mut values)?
                }
                _ if frames.is_empty() => return Ok(values),
                _ => return Err(invalid(input.span())),
            };
            values.push(expr);
        }
    }

    fn atom(&self, input: &Events<'_>, event: E, pos: usize) -> Result<ScalarExpr, ParseError> {
        let token = &input.tokens[pos];
        match (event, &token.kind) {
            (E::Int, K::Int(n)) => Ok(ScalarExpr::Int(*n)),
            (E::Float, K::Float(x)) => Ok(ScalarExpr::Float(*x)),
            (E::NegativeFloat, K::Minus) => match input.tokens.get(pos + 1).map(|t| &t.kind) {
                Some(K::Float(x)) => Ok(ScalarExpr::Float(-x)),
                _ => Err(invalid(token.span)),
            },
            (E::Bool, K::Ident(name)) if matches!(name.as_str(), "true" | "false") => {
                Ok(ScalarExpr::Bool(name == "true"))
            }
            (E::Variable, K::Ident(name)) => Ok(ScalarExpr::Var(name.clone())),
            (E::Assoc, K::Ident(name)) => {
                let (member, span) = input.member(pos)?.ok_or_else(|| invalid(token.span))?;
                let value = eval_codec_assoc(name, member, self.v2_registry, span)?;
                comptime_val_to_scalar_expr(&value, span)
            }
            _ => Err(invalid(token.span)),
        }
    }

    fn operator(
        input: &Events<'_>,
        event: E,
        pos: usize,
        values: &mut Vec<ScalarExpr>,
    ) -> Result<ScalarExpr, ParseError> {
        let Token { kind, span } = &input.tokens[pos];
        let mut pop = || values.pop().map(Box::new).ok_or_else(|| invalid(*span));
        match (event, kind) {
            (E::Select, K::Ident(name)) if name == "if" => Ok(ScalarExpr::Select {
                else_val: pop()?,
                then_val: pop()?,
                cond: pop()?,
            }),
            (E::Unary, K::Minus | K::Bang) => Ok(ScalarExpr::Unary {
                op: if *kind == K::Minus {
                    ScalarUnaryOp::Neg
                } else {
                    ScalarUnaryOp::Not
                },
                expr: pop()?,
            }),
            (E::Round, K::Ident(enc)) => Ok(ScalarExpr::Unary {
                op: Self::round_op(enc, *span)?,
                expr: pop()?,
            }),
            (E::Binary | E::Shift, _) => {
                let op = if event == E::Shift {
                    if input.tokens.get(pos + 1).map(|t| &t.kind) != Some(kind) {
                        return Err(invalid(*span));
                    }
                    match kind {
                        K::Lt => ScalarBinaryOp::Shl,
                        K::Gt => ScalarBinaryOp::Shr,
                        _ => return Err(invalid(*span)),
                    }
                } else {
                    Self::binary_op(kind).ok_or_else(|| invalid(*span))?.0
                };
                Ok(ScalarExpr::Binary {
                    op,
                    rhs: pop()?,
                    lhs: pop()?,
                })
            }
            _ => Err(invalid(*span)),
        }
    }
}
