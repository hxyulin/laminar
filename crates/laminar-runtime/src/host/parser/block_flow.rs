//! Version 18 control-flow headers. Expression events retain the version 17
//! encoding, with positions measured from the start of the entire header.

use laminar_core::lang::parser::{BlockFlowEvent as E, BlockFlowRequest as R, BlockFlowSyntax};

use super::{K, ParseError, Token, WordExecutable, block_exprs, invalid};

impl WordExecutable {
    /// Parse the tokens after a loop or condition keyword, or starting at
    /// `else` for a continuation. Leave the scoped body to the typed reader.
    pub fn parse_block_flow(
        &self,
        tokens: &[Token],
        request: R,
    ) -> Result<BlockFlowSyntax, ParseError> {
        let mode = match request {
            R::For => 46,
            R::ComptimeFor => 47,
            R::UniformIf => 48,
            R::LaneIf => 49,
            R::ComptimeIf => 50,
            R::UniformElse => 51,
            R::LaneElse => 52,
            R::ComptimeElse => 53,
        };
        self.parse_fragment(tokens, mode, |body, pairs, issue, site| {
            let error = diagnostic(issue, site)?;
            let events =
                block_exprs::embedded(body, pairs, issue, error.as_ref(), E::Expr, |tag, at| {
                    control(body, request, tag, at)
                })?;
            if issue == 0 && !matches!(events.last(), Some((E::Body | E::Return | E::ElseIf, _))) {
                return Err(invalid("incomplete control-flow reply"));
            }
            Ok(BlockFlowSyntax {
                consumed: body.len(),
                events,
                error,
            })
        })
        .map(|(syntax, _)| syntax)
    }
}

fn control(body: &[Token], request: R, tag: u32, at: usize) -> Result<E, ParseError> {
    let Some(t) = body.get(at) else {
        return Err(invalid("control-flow event outside header"));
    };
    Ok(match (tag, &t.kind) {
        (31, K::Ident(_)) if at == 0 && matches!(request, R::For | R::ComptimeFor) => E::Var,
        (32, K::Ident(_)) if request == R::For => E::Type,
        (33, K::Ident(s)) if request == R::For && s == "step" => E::Step,
        (34, K::Ident(s)) if request == R::For && s == "shr" => E::Shr,
        (35, K::Ident(s)) if request == R::For && s == "unroll" => E::Unroll,
        (36, K::Int(_)) if request == R::For => E::Factor,
        (37, K::LBrace) if at + 1 == body.len() => E::Body,
        (38, K::Ident(s)) if request == R::UniformIf && s == "return" => E::Return,
        (39, K::Ident(s))
            if at == 0
                && s == "else"
                && matches!(request, R::UniformElse | R::LaneElse | R::ComptimeElse) =>
        {
            E::Else
        }
        (40, K::Ident(s))
            if at == 1
                && match request {
                    R::UniformElse => s == "if_uniform",
                    R::LaneElse => matches!(s.as_str(), "if" | "lane_if"),
                    R::ComptimeElse => {
                        matches!(s.as_str(), "if" | "comptime_if")
                            || (s == "comptime"
                                && matches!(body.get(2).map(|x| &x.kind), Some(K::Ident(k)) if k == "if"))
                    }
                    _ => false,
                } =>
        {
            E::ElseIf
        }
        _ => return Err(invalid("invalid control-flow event")),
    })
}

fn diagnostic(issue: u32, site: &Token) -> Result<Option<ParseError>, ParseError> {
    let expected = match issue {
        0..=12 => return block_exprs::diagnostic(issue, site),
        21 => "loop induction variable".to_owned(),
        22 => "comptime loop variable".to_owned(),
        23 => "loop variable type".to_owned(),
        24 => "`in`".to_owned(),
        25 => K::Dot.describe(),
        26 => K::LBrace.describe(),
        27 => K::Semi.describe(),
        28 => K::RBrace.describe(),
        29 if matches!(&site.kind, K::Ident(name) if name == "return") => {
            return Ok(Some(ParseError::new(
                site.span,
                "`if_uniform (...) { return; }` cannot have an `else` branch",
            )));
        }
        30 => "`else`".to_owned(),
        _ => return Err(invalid("unknown control-flow diagnostic")),
    };
    Ok(Some(ParseError::new(
        site.span,
        format!("expected {expected}, found {}", site.kind.describe()),
    )))
}
