//! Resolve saved block control flow in the active lexical scope. Each header
//! ends at the opening brace, so the body can install its own loop variable
//! and choose the uniform or lane statement grammar.

use super::{
    BlockExpr, BlockExprSyntax, BlockParser, ForStep, ParseError, ScalarType, Token, TokenCursor,
    TokenKind as K, default_step_for_ty, infer_for_loop_ty,
    statement_events::{Events, StatementEvent},
};

/// Loop and condition input starts after the keyword. A continuation starts at
/// `else` and selects the grammar for the next condition or body.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BlockFlowRequest {
    /// Uniform or lane loop.
    For,
    /// Compile-time loop.
    ComptimeFor,
    /// Uniform condition, including the special early return form.
    UniformIf,
    /// Divergent condition.
    LaneIf,
    /// Compile-time condition.
    ComptimeIf,
    /// Continuation of a uniform conditional.
    UniformElse,
    /// Continuation of a divergent conditional.
    LaneElse,
    /// Continuation of a compile-time conditional.
    ComptimeElse,
}

/// Operations in a loop header or conditional.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BlockFlowEvent {
    /// Induction variable.
    Var,
    /// Explicit scalar type.
    Type,
    /// A condition, range endpoint or additive step with expression-relative offsets.
    Expr(BlockExprSyntax),
    /// Additive step keyword.
    Step,
    /// Right shift keyword, followed by an unsigned constant expression.
    Shr,
    /// Unroll directive.
    Unroll,
    /// Explicit unroll factor, starting with an integer.
    Factor,
    /// Opening brace of a scoped body.
    Body,
    /// Return keyword inside a uniform guard.
    Return,
    /// Else keyword.
    Else,
    /// First keyword of a nested conditional.
    ElseIf,
}

/// A control-flow fragment or the prefix preceding the first syntax error.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BlockFlowSyntax {
    /// Tokens through the opening brace, early return body or nested condition keyword.
    pub consumed: usize,
    /// Events with offsets relative to the start of this fragment.
    pub events: Vec<(BlockFlowEvent, usize)>,
    /// Deferred until earlier typed values have been checked.
    pub error: Option<ParseError>,
}

/// Read a control-flow fragment from a token suffix including the final EOF.
pub type BlockFlowParser<'a> =
    dyn Fn(&[Token], BlockFlowRequest) -> Result<BlockFlowSyntax, ParseError> + 'a;

use BlockFlowEvent as E;
use BlockFlowRequest as R;

pub(super) struct ForHeader {
    pub(super) var: String,
    pub(super) ty: ScalarType,
    pub(super) start: BlockExpr,
    pub(super) end: BlockExpr,
    pub(super) step: ForStep,
    pub(super) unroll: Option<u32>,
}

pub(super) enum ElseBranch {
    None,
    Body,
    If,
}

impl StatementEvent for E {
    const NAME: &'static str = "control flow";

    fn into_expr(self) -> Option<BlockExprSyntax> {
        match self {
            Self::Expr(expr) => Some(expr),
            _ => None,
        }
    }
}

type Flow = Events<E>;

impl Flow {
    fn new(p: &BlockParser<'_>, request: R) -> Result<Self, ParseError> {
        let Some(parse) = p.v2_registry.block_flow else {
            return Ok(Self::Rust);
        };
        let reply = parse(&p.cur.tokens[*p.cur.pos..], request)?;
        Self::saved(&p.cur, reply.consumed, reply.events, reply.error)
    }

    fn body(&mut self, cur: &TokenCursor<'_>) -> Result<(), ParseError> {
        self.take(cur, E::Body)?;
        // The scoped statement reader consumes the brace.
        self.finish(cur, *cur.pos + 1)
    }
}

impl BlockParser<'_> {
    pub(super) fn parse_for_header(&mut self, request: R) -> Result<ForHeader, ParseError> {
        let mut flow = Flow::new(self, request)?;
        let comptime = request == R::ComptimeFor;
        flow.take(&self.cur, E::Var)?;
        let (var, _) = self.cur.expect_ident(if comptime {
            "comptime loop variable"
        } else {
            "loop induction variable"
        })?;
        let explicit_ty = if comptime {
            Some(ScalarType::U32)
        } else if flow.at(&self.cur, &E::Type, || self.cur.at(&K::Colon))? {
            self.cur.expect(&K::Colon)?;
            flow.take(&self.cur, E::Type)?;
            Some(self.expect_scalar_type("loop variable type")?)
        } else {
            None
        };
        self.cur.expect_keyword("in")?;
        let start = flow.expr(self)?;
        self.cur.expect(&K::Dot)?;
        self.cur.expect(&K::Dot)?;
        let end = flow.expr(self)?;
        let ty = explicit_ty.unwrap_or_else(|| infer_for_loop_ty(&start, &self.var_types));

        let step = if !comptime && flow.at(&self.cur, &E::Step, || self.cur.at_ident("step"))? {
            flow.take(&self.cur, E::Step)?;
            self.cur.expect_keyword("step")?;
            ForStep::Add(flow.expr(self)?)
        } else if !comptime && flow.at(&self.cur, &E::Shr, || self.cur.at_ident("shr"))? {
            flow.take(&self.cur, E::Shr)?;
            self.cur.expect_keyword("shr")?;
            ForStep::Shr(self.loop_constant("shr shift amount", true)?)
        } else {
            default_step_for_ty(ty)
        };
        let unroll =
            if !comptime && flow.at(&self.cur, &E::Unroll, || self.cur.at_ident("unroll"))? {
                flow.take(&self.cur, E::Unroll)?;
                self.cur.expect_keyword("unroll")?;
                if flow.at(&self.cur, &E::Factor, || {
                    matches!(self.cur.peek().kind, K::Int(_))
                })? {
                    flow.take(&self.cur, E::Factor)?;
                    if !matches!(self.cur.peek().kind, K::Int(_)) {
                        return Err(flow.invalid(&self.cur));
                    }
                    Some(self.loop_constant("unroll factor", false)?)
                } else {
                    Some(0)
                }
            } else {
                None
            };
        flow.body(&self.cur)?;
        Ok(ForHeader {
            var,
            ty,
            start,
            end,
            step,
            unroll,
        })
    }

    // A suffix accepted by the expression lexer may not be valid on an
    // unsigned constant. Report the unexpected token at the evaluator's cursor.
    fn loop_constant(&mut self, what: &str, allow_unroll: bool) -> Result<u32, ParseError> {
        let value = self.cur.expect_const_u32(what)?;
        if !(self.cur.at(&K::LBrace) || allow_unroll && self.cur.at_ident("unroll")) {
            self.cur.expect(&K::LBrace)?;
        }
        Ok(value)
    }

    pub(super) fn parse_condition(&mut self, request: R) -> Result<(BlockExpr, bool), ParseError> {
        let mut flow = Flow::new(self, request)?;
        let cond = flow.expr(self)?;
        if request == R::UniformIf
            && flow.at(
                &self.cur,
                &E::Return,
                || matches!(&self.cur.peek_next().kind, K::Ident(name) if name == "return"),
            )?
        {
            self.cur.expect(&K::LBrace)?;
            flow.take(&self.cur, E::Return)?;
            let ret_span = self.cur.expect_keyword("return")?;
            self.cur.expect(&K::Semi)?;
            self.cur.expect(&K::RBrace)?;
            if self.cur.at_ident("else") {
                return Err(ParseError::new(
                    ret_span,
                    "`if_uniform (...) { return; }` cannot have an `else` branch",
                ));
            }
            flow.finish(&self.cur, *self.cur.pos)?;
            return Ok((cond, true));
        }
        flow.body(&self.cur)?;
        Ok((cond, false))
    }

    pub(super) fn parse_else(&mut self, request: R) -> Result<ElseBranch, ParseError> {
        if !self.cur.at_ident("else") {
            return Ok(ElseBranch::None);
        }
        let mut flow = Flow::new(self, request)?;
        flow.take(&self.cur, E::Else)?;
        self.cur.bump();
        let nested = || match request {
            R::UniformElse => self.cur.at_ident("if_uniform"),
            R::LaneElse => self.cur.at_ident("lane_if") || self.cur.at_ident("if"),
            R::ComptimeElse => self.cur.at_comptime_if() || self.cur.at_ident("if"),
            _ => false,
        };
        if !flow.at(&self.cur, &E::ElseIf, nested)? {
            flow.body(&self.cur)?;
            return Ok(ElseBranch::Body);
        }
        flow.take(&self.cur, E::ElseIf)?;
        if !nested() {
            return Err(flow.invalid(&self.cur));
        }
        if self.cur.at_comptime_if() {
            self.cur.bump_comptime_if()?;
        } else {
            self.cur.bump();
        }
        flow.finish(&self.cur, *self.cur.pos)?;
        Ok(ElseBranch::If)
    }
}
