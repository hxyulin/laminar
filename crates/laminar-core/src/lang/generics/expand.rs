//! A scan classifies tokens without evaluating expressions. Only the parts of
//! the plan reached by expansion can bind names or emit code.

use super::{ComptimeValue, ParseError, Token, TokenKind};

/// One step of template expansion.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ExpansionRequest<'a> {
    /// Source tokens without EOF and the sorted, distinct names in this scope.
    Scan(&'a [Token], &'a [&'a str]),
    /// Convert a resolved value to tokens at its point of use.
    Emit(&'a ComptimeValue),
    /// Select how a branch joins the current conditional chain.
    Branch {
        /// A previous compile-time arm was selected.
        taken: bool,
        /// A previous target-dependent predicate was retained for lowering.
        deferred: bool,
        /// The current condition, or the final else arm.
        test: BranchTest,
    },
}

/// Result of checking one conditional arm.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BranchTest {
    /// False, or unevaluated because a previous arm was selected.
    False,
    /// Condition evaluated to true.
    True,
    /// The predicate depends on the target.
    Target,
    /// Final unconditional arm.
    Else,
}

/// How to expand one arm of a compile-time conditional.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BranchAction {
    /// Consume the arm without expanding its body.
    Skip,
    /// Expand the body directly in the surrounding scope.
    Inline,
    /// Retain a final braced else arm after a deferred predicate.
    Else,
    /// Start a deferred conditional chain.
    Defer,
    /// Append a deferred predicate to an existing chain.
    ElseDefer,
}

/// Interpretation of a token if the expansion cursor reaches it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExpansionStep {
    /// Keep the original token.
    Copy,
    /// Substitute the value at this scope index.
    Bound(usize),
    /// Interpolate a string literal.
    Interpolate,
    /// Start a conditional chain.
    Condition,
    /// Expand a compile-time loop.
    Loop,
    /// Emit the result of a parenthesized compile-time expression.
    Value,
    /// Construct an identifier from a compile-time expression.
    Ident,
    /// Resolve a codec path, falling back to this binding or the source token.
    Codec(Option<usize>),
}

/// Output of a template planner before attaching source locations.
#[derive(Clone, Debug, PartialEq)]
pub enum ExpansionDecision {
    /// One step per input token, including tokens inside nested arms.
    Steps(Vec<ExpansionStep>),
    /// Concrete token kinds for a value.
    Tokens(Vec<TokenKind>),
    /// What to emit for the current arm.
    Branch(BranchAction),
}

/// Injectable planner for template token streams.
pub type ExpansionPlanner<'a> =
    dyn Fn(ExpansionRequest<'_>) -> Result<ExpansionDecision, ParseError> + 'a;

use super::assemble::{CodecPath, codec_path};
use super::{
    BTreeMap, ComptimeEnv, ComptimeExpr, ExpansionRegistry, Span, TokenCursor, eval_bool,
    eval_comptime_expr, eval_iterable, interpolate_string,
};
use crate::lang::v2::inline::{CodecParamBinding, expand_codec_path};
use BranchAction as Action;
use BranchTest as Test;
use ComptimeValue as V;
use ExpansionDecision as Decision;
use ExpansionRequest as Request;
use ExpansionStep as Step;
use TokenKind as K;

fn invalid(span: Span) -> ParseError {
    ParseError::new(span, "invalid template expansion decision")
}

fn keyword(token: Option<&Token>, expected: &str) -> bool {
    matches!(token, Some(Token {kind: K::Ident(s), ..}) if s == expected)
}

fn classify(tokens: &[Token], names: &[&str]) -> Step {
    let name = match &tokens[0].kind {
        K::Ident(name) => name.as_str(),
        K::String(_) => return Step::Interpolate,
        _ => return Step::Copy,
    };
    let slot = names.binary_search(&name).ok();
    if codec_path(tokens) {
        return Step::Codec(slot);
    }
    match (name, tokens.get(1).map(|t| &t.kind)) {
        ("comptime", Some(K::Ident(s))) if s == "if" => Step::Condition,
        ("comptime", Some(K::Ident(s))) if s == "for" => Step::Loop,
        ("comptime", Some(K::LParen)) => Step::Value,
        ("ident", Some(K::LParen)) => Step::Ident,
        _ => slot.map_or(Step::Copy, Step::Bound),
    }
}

fn reference(request: Request<'_>) -> Decision {
    match request {
        Request::Scan(tokens, names) => Decision::Steps(
            (0..tokens.len())
                .map(|i| classify(&tokens[i..], names))
                .collect(),
        ),
        Request::Emit(value) => Decision::Tokens(match value {
            V::Dtype(s) | V::Codec(s) | V::FnRef(s) | V::Ident(s) => vec![K::Ident(s.clone())],
            V::Bool(b) => vec![K::Ident(b.to_string())],
            V::Str(s) => vec![K::String(s.clone())],
            V::Int(n) if *n < 0 => vec![K::Minus, K::Int(n.unsigned_abs())],
            V::Int(n) => vec![K::Int(n.unsigned_abs())],
        }),
        Request::Branch {
            taken,
            deferred,
            test,
        } => Decision::Branch(match (taken, deferred, test) {
            (true, _, _) | (_, _, Test::False) => Action::Skip,
            (_, false, Test::Target) => Action::Defer,
            (_, true, Test::Target) => Action::ElseDefer,
            (_, true, _) => Action::Else,
            (_, false, _) => Action::Inline,
        }),
    }
}

impl ExpansionRegistry<'_> {
    fn plan_expansion(&self, request: Request<'_>) -> Result<Decision, ParseError> {
        match self.expansion_planner {
            Some(plan) => plan(request),
            None => Ok(reference(request)),
        }
    }

    fn emit_value(&self, value: &V, span: Span, out: &mut Vec<Token>) -> Result<(), ParseError> {
        let Decision::Tokens(kinds) = self.plan_expansion(Request::Emit(value))? else {
            return Err(invalid(span));
        };
        match (value, kinds.as_slice()) {
            (V::Int(n), [K::Minus, K::Int(_)]) if *n < 0 => {}
            (V::Int(n), [K::Int(_)]) if *n >= 0 => {}
            (V::Bool(_), [K::Ident(name)]) if matches!(name.as_str(), "true" | "false") => {}
            (V::Dtype(_) | V::Codec(_) | V::FnRef(_) | V::Ident(_), [K::Ident(_)])
            | (V::Str(_), [K::String(_)]) => {}
            _ => return Err(invalid(span)),
        }
        out.extend(kinds.into_iter().map(|kind| Token { kind, span }));
        Ok(())
    }
}

// TokenCursor pins its position to a final EOF. A codec argument or a
// loop body has no sentinel, and can end in a call's closing parenthesis
// or in a malformed expression. Append one once per slice that needs it.
fn cursor_tokens(tokens: &[Token], steps: &[Step]) -> Option<Vec<Token>> {
    if !steps.iter().any(|step| {
        matches!(
            step,
            Step::Condition | Step::Loop | Step::Value | Step::Ident
        )
    }) {
        return None;
    }
    let mut terminated = Vec::with_capacity(tokens.len() + 1);
    terminated.extend_from_slice(tokens);
    terminated.push(Token {
        kind: K::Eof,
        span: tokens.last()?.span,
    });
    Some(terminated)
}

pub(super) fn expand_token_slice(
    tokens: &[Token],
    env: &ComptimeEnv,
    registry: &ExpansionRegistry<'_>,
    codec_bindings: &BTreeMap<String, CodecParamBinding>,
    out: &mut Vec<Token>,
) -> Result<(), ParseError> {
    let Some(first) = tokens.first() else {
        return Ok(());
    };
    let (names, values): (Vec<_>, Vec<_>) = env.iter().map(|(k, v)| (k.as_str(), v)).unzip();
    let steps = match registry.plan_expansion(Request::Scan(tokens, &names))? {
        Decision::Steps(steps) if steps.len() == tokens.len() => steps,
        _ => return Err(invalid(first.span)),
    };
    let terminated = cursor_tokens(tokens, &steps);
    let for_cursor = terminated.as_deref().unwrap_or(tokens);
    let mut paths: Option<Vec<CodecPath>> = None;
    let mut i = 0;
    while let Some(tok) = tokens.get(i) {
        let span = tok.span;
        let mut step = steps[i];
        if let Step::Codec(fallback) = step {
            if !codec_path(&tokens[i..])
                || fallback.is_some_and(|slot| !matches!(&tok.kind, K::Ident(s) if names.get(slot) == Some(&s.as_str()))) {
                return Err(invalid(span));
            }
            // One plan covers the slice. Most slices have no codec paths.
            let paths = match &mut paths {
                Some(paths) => paths,
                none => none.insert(registry.codec_paths(tokens, env, codec_bindings, span)?),
            };
            if let Ok(index) = paths.binary_search_by_key(&i, |path| path.at) {
                i = expand_codec_path(
                    tokens,
                    &paths[index],
                    registry,
                    codec_bindings,
                    out,
                    |args, dst| expand_token_slice(args, env, registry, codec_bindings, dst),
                )?;
                continue;
            }
            step = fallback.map_or(Step::Copy, Step::Bound);
        }
        let next = tokens.get(i + 1);
        match (step, &tok.kind) {
            (Step::Copy, _) => {
                out.push(tok.clone());
                i += 1;
            }
            (Step::Bound(slot), K::Ident(name)) if names.get(slot) == Some(&name.as_str()) => {
                registry.emit_value(values[slot], span, out)?;
                i += 1;
            }
            (Step::Interpolate, K::String(s)) => {
                let text = interpolate_string(s, env, registry, span)?;
                out.push(Token {
                    kind: K::String(text),
                    span,
                });
                i += 1;
            }
            (Step::Condition, K::Ident(s)) if s == "comptime" && keyword(next, "if") => {
                i += 1;
                expand_comptime_if_tokens(for_cursor, &mut i, env, registry, codec_bindings, out)?;
            }
            (Step::Loop, K::Ident(s)) if s == "comptime" && keyword(next, "for") => {
                i += 2;
                let (binding, iter) =
                    TokenCursor::new(for_cursor, &mut i).expansion_loop(registry)?;
                let (start, end) = capture_braced_slice(tokens, &mut i)?;
                for row in eval_iterable(&binding, &iter, env, registry, span)? {
                    let mut child = env.clone();
                    child.extend(row);
                    expand_token_slice(&tokens[start..end], &child, registry, codec_bindings, out)?;
                }
            }
            (Step::Value | Step::Ident, K::Ident(s))
                if matches!(
                    (step, s.as_str()),
                    (Step::Value, "comptime") | (Step::Ident, "ident")
                ) && next.is_some_and(|t| t.kind == K::LParen) =>
            {
                i += 2;
                let mut cursor = TokenCursor::new(for_cursor, &mut i);
                let mut expr = cursor.expansion_expr(registry)?;
                cursor.expect(&K::RParen)?;
                if step == Step::Ident {
                    expr = ComptimeExpr::IdentInterp(Box::new(expr));
                }
                let value = eval_comptime_expr(&expr, env, registry, span)?;
                registry.emit_value(&value, span, out)?;
            }
            _ => return Err(invalid(span)),
        }
    }
    Ok(())
}

fn capture_braced_slice(tokens: &[Token], pos: &mut usize) -> Result<(usize, usize), ParseError> {
    if *pos >= tokens.len() || tokens[*pos].kind != TokenKind::LBrace {
        let sp = tokens
            .get(*pos)
            .map_or(Span { line: 1, col: 1 }, |t| t.span);
        return Err(ParseError::new(sp, "expected `{` in comptime block"));
    }
    let open_span = tokens[*pos].span;
    *pos += 1;
    let body_start = *pos;
    let mut depth = 1usize;
    while *pos < tokens.len() && depth > 0 {
        match tokens[*pos].kind {
            TokenKind::LBrace => depth += 1,
            TokenKind::RBrace => depth -= 1,
            TokenKind::Eof => {
                return Err(ParseError::new(
                    open_span,
                    "unterminated `{` in comptime block",
                ));
            }
            _ => {}
        }
        if depth > 0 {
            *pos += 1;
        }
    }
    if depth != 0 {
        return Err(ParseError::new(
            open_span,
            "unterminated `{` in comptime block",
        ));
    }
    let body_end = *pos;
    *pos += 1; // consume closing `}`
    Ok((body_start, body_end))
}

fn expr_references_target_predicate(expr: &ComptimeExpr, env: &ComptimeEnv) -> bool {
    match expr {
        ComptimeExpr::Ident(name) => {
            !env.contains_key(name) && crate::dsl::block_comptime::is_target_comptime_ident(name)
        }
        ComptimeExpr::IdentInterp(inner) | ComptimeExpr::Unary { expr: inner, .. } => {
            expr_references_target_predicate(inner, env)
        }
        ComptimeExpr::Binary { lhs, rhs, .. } => {
            expr_references_target_predicate(lhs, env) || expr_references_target_predicate(rhs, env)
        }
        ComptimeExpr::If {
            cond,
            then_expr,
            else_expr,
        } => {
            expr_references_target_predicate(cond, env)
                || expr_references_target_predicate(then_expr, env)
                || expr_references_target_predicate(else_expr, env)
        }
        ComptimeExpr::Call { args, .. } => args
            .iter()
            .any(|a| expr_references_target_predicate(a, env)),
        ComptimeExpr::CodecAssoc { .. }
        | ComptimeExpr::Int(_)
        | ComptimeExpr::Bool(_)
        | ComptimeExpr::Str(_) => false,
    }
}

fn expand_comptime_if_tokens(
    tokens: &[Token],
    pos: &mut usize,
    env: &ComptimeEnv,
    registry: &ExpansionRegistry<'_>,
    codec_bindings: &BTreeMap<String, CodecParamBinding>,
    out: &mut Vec<Token>,
) -> Result<(), ParseError> {
    let mut taken = false;
    let mut deferred = false;
    let mut final_else = false;
    loop {
        let span = tokens[*pos].span;
        *pos += 1; // if, comptime_if or the final else
        let start = *pos;
        let cond = if final_else {
            None
        } else {
            Some(TokenCursor::new(tokens, pos).expansion_expr(registry)?)
        };
        let end = *pos;
        let (body_start, body_end) = capture_braced_slice(tokens, pos)?;
        // The grammar still checks every arm, but a selected branch prevents
        // all later expressions and bodies from executing.
        let test = match cond {
            None => Test::Else,
            Some(_) if taken => Test::False,
            Some(ref expr) if expr_references_target_predicate(expr, env) => Test::Target,
            Some(ref expr) if eval_bool(expr, env, registry, span)? => Test::True,
            Some(_) => Test::False,
        };
        let Decision::Branch(action) = registry.plan_expansion(Request::Branch {
            taken,
            deferred,
            test,
        })?
        else {
            return Err(invalid(span));
        };
        if action == Action::Skip {
            if !taken && test != Test::False {
                return Err(invalid(span));
            }
        } else {
            let has_else = matches!(action, Action::Else | Action::ElseDefer);
            let target = matches!(action, Action::Defer | Action::ElseDefer);
            if taken
                || test == Test::False
                || target != (test == Test::Target)
                || has_else != deferred
            {
                return Err(invalid(span));
            }
            let mut push = |kind| out.push(Token { kind, span });
            if has_else {
                push(K::Ident("else".to_owned()));
            }
            if target {
                push(K::Ident("comptime_if".to_owned()));
                push(K::LParen);
                expand_token_slice(&tokens[start..end], env, registry, codec_bindings, out)?;
                out.push(Token {
                    kind: K::RParen,
                    span,
                });
                deferred = true;
            } else {
                taken = true;
            }
            if deferred {
                out.push(Token {
                    kind: K::LBrace,
                    span,
                });
            }
            expand_token_slice(
                &tokens[body_start..body_end],
                env,
                registry,
                codec_bindings,
                out,
            )?;
            if deferred {
                out.push(Token {
                    kind: K::RBrace,
                    span,
                });
            }
        }

        if final_else || !keyword(tokens.get(*pos), "else") {
            break;
        }
        let next = tokens.get(*pos + 1);
        if keyword(next, "if") || keyword(next, "comptime_if") {
            *pos += 1;
        } else if keyword(next, "comptime") && keyword(tokens.get(*pos + 2), "if") {
            *pos += 2;
        } else {
            final_else = true;
        }
    }
    Ok(())
}
