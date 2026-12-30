//! Runtime helper calls share the same obligations in scalar and block kernels.
//! The typed readers retain source names and spans for diagnostics.

use super::{
    ExpansionRegistry, FnDef, FnKind, FnParam, FnParamType,
    inline::{MAX_INLINE_DEPTH, alpha_rename_fn_body_tokens},
};
use crate::lang::{ParseError, Span, lexer::Token};
use InlineDecision as D;
use InlineRegion as R;
use std::collections::BTreeMap;

/// Region in which a helper is called or its body is expanded.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InlineRegion {
    /// A map or row reduction.
    Scalar,
    /// CTA-uniform control flow.
    Block,
    /// Per-lane control flow.
    Lane,
}

/// Phase of a registered call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InlineUse {
    /// Check uniformity before parsing a possible statement's operands.
    StatementHead,
    /// Expand a call ending in a semicolon.
    Statement,
    /// Require the result of a call.
    Value,
}

/// How an actual argument enters the callee.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InlineBinding {
    /// Evaluate the operand once into a fresh local.
    Temporary,
    /// Substitute the caller's variable or buffer name.
    Alias,
}

/// Facts available before expanding a runtime call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InlineRequest<'a> {
    /// Region containing this call.
    pub caller: InlineRegion,
    /// Staging category of the resolved callee.
    pub kind: FnKind,
    /// Statement lookahead, statement or value.
    pub usage: InlineUse,
    /// Whether a return type was declared.
    pub returns_value: bool,
    /// Number of enclosing inline expansions.
    pub depth: usize,
    /// Formal parameters in declaration order.
    pub params: &'a [FnParam],
    /// One flag per argument indicating a variable expression. Empty at statement heads.
    pub variables: &'a [bool],
}

/// Expansion plan or the first failed obligation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum InlineDecision {
    /// The statement may proceed to operand parsing.
    Head,
    /// Expand the body after applying the ordered bindings.
    Expand {
        /// Region in which the body is parsed.
        region: InlineRegion,
        /// One binding per argument.
        bindings: Vec<InlineBinding>,
    },
    /// A collective helper was called outside uniform control flow.
    Uniform,
    /// A value was requested from a helper without a return type.
    Void,
    /// Expansion reached the nesting limit.
    Depth,
    /// Formal and actual argument counts differ.
    Arity,
    /// The indicated zero-based argument cannot bind to a reference.
    Reference(usize),
}

/// Check a helper call or plan its expansion.
pub type InlinePlanner<'a> = dyn Fn(InlineRequest<'_>) -> Result<InlineDecision, ParseError> + 'a;

impl InlineRequest<'_> {
    fn reference(self) -> InlineDecision {
        if self.kind == FnKind::Uniform && self.caller != R::Block {
            return D::Uniform;
        }
        if self.usage == InlineUse::StatementHead {
            return D::Head;
        }
        if self.usage == InlineUse::Value && !self.returns_value {
            return D::Void;
        }
        if self.depth >= MAX_INLINE_DEPTH {
            return D::Depth;
        }
        if self.params.len() != self.variables.len() {
            return D::Arity;
        }
        let mut bindings = Vec::with_capacity(self.params.len());
        for (i, param) in self.params.iter().enumerate() {
            if param.ty.is_by_ref() {
                if !self.variables[i] {
                    return D::Reference(i);
                }
                bindings.push(InlineBinding::Alias);
            } else {
                bindings.push(InlineBinding::Temporary);
            }
        }
        let region = match (self.caller, self.kind) {
            (R::Scalar, _) => R::Scalar,
            (_, FnKind::Uniform) => R::Block,
            _ => R::Lane,
        };
        D::Expand { region, bindings }
    }
}

/// The spelling at the call site can include a codec qualifier absent from the definition.
pub(crate) struct InlineCall<'a> {
    registry: &'a ExpansionRegistry<'a>,
    pub def: &'a FnDef,
    name: &'a str,
    caller: InlineRegion,
    depth: usize,
    span: Span,
}

impl ExpansionRegistry<'_> {
    pub(crate) fn resolve_call<'a>(
        &'a self,
        name: &'a str,
        span: Span,
        caller: InlineRegion,
        depth: usize,
    ) -> Option<InlineCall<'a>> {
        let def = self.items.lookup_fn(name)?;
        Some(InlineCall {
            registry: self,
            def,
            name,
            caller,
            depth,
            span,
        })
    }
}

pub(crate) struct Expansion<'a, E> {
    pub region: InlineRegion,
    pub tokens: Vec<Token>,
    /// Generated local name, declared type and value in argument order.
    pub temporaries: Vec<(String, &'a str, E)>,
}

impl<'a> InlineCall<'a> {
    fn invalid(&self) -> ParseError {
        ParseError::new(self.span, "invalid inline expansion plan")
    }

    fn decide(&self, usage: InlineUse, variables: &[bool]) -> Result<InlineDecision, ParseError> {
        let def = self.def;
        let request = InlineRequest {
            caller: self.caller,
            kind: def.kind,
            usage,
            returns_value: def.ret_type.is_some(),
            depth: self.depth,
            params: &def.params,
            variables,
        };
        let decision = match self.registry.inline_planner {
            Some(plan) => plan(request)?,
            None => request.reference(),
        };
        let name = self.name;
        let message = match decision {
            D::Head | D::Expand { .. } => return Ok(decision),
            D::Uniform if self.caller == R::Scalar => format!(
                "cannot call `uniform fn {name}` inside `map` / `reduce_rows`; `uniform fn` is only valid at CTA-uniform level inside `block {{ ... }}`"
            ),
            D::Uniform => format!(
                "cannot call `uniform fn {name}` inside a lane-divergent region (`lane_if` / `lane_for` / plain `fn`); CTA-collective helpers require uniform control flow"
            ),
            D::Void => format!(
                "`{} {name}` returns `()` and cannot be used as an expression",
                def.kind.as_str()
            ),
            D::Depth => {
                let hint = if self.caller == R::Scalar {
                    ""
                } else {
                    " (check for recursive `fn` calls)"
                };
                format!(
                    "inline expansion depth limit ({MAX_INLINE_DEPTH}) exceeded while inlining `{}`{hint}",
                    def.name
                )
            }
            D::Arity => format!(
                "`{} {}` expects {} argument(s), got {}",
                def.kind.as_str(),
                def.name,
                def.params.len(),
                variables.len()
            ),
            D::Reference(i) => {
                let Some(param) = def.params.get(i) else {
                    return Err(self.invalid());
                };
                if !param.ty.is_by_ref() || variables.get(i) != Some(&false) {
                    return Err(self.invalid());
                }
                let label = if self.caller == R::Scalar {
                    param.name.clone()
                } else {
                    format!("{}: {}", param.name, param.ty.canonical_label())
                };
                format!(
                    "by-reference parameter `{label}` of `{}` requires a variable or buffer identifier",
                    def.name
                )
            }
        };
        Err(ParseError::new(self.span, message))
    }

    pub(crate) fn check_head(&self) -> Result<(), ParseError> {
        if self.decide(InlineUse::StatementHead, &[])? != D::Head
            || (self.def.kind == FnKind::Uniform && self.caller != R::Block)
        {
            return Err(self.invalid());
        }
        Ok(())
    }

    pub(crate) fn expand<E>(
        self,
        args: Vec<E>,
        expect_value: bool,
        counter: &mut usize,
        variable: fn(&E) -> Option<&str>,
    ) -> Result<Expansion<'a, E>, ParseError> {
        let usage = if expect_value {
            InlineUse::Value
        } else {
            InlineUse::Statement
        };
        let variables: Vec<_> = args.iter().map(|e| variable(e).is_some()).collect();
        let D::Expand { region, bindings } = self.decide(usage, &variables)? else {
            return Err(self.invalid());
        };
        // A saved plan cannot change the IR dialect, hide divergence, discard
        // arguments, or allow recursive expansion past the compiler's limit.
        let compatible = match region {
            R::Scalar => self.caller == R::Scalar && self.def.kind != FnKind::Uniform,
            R::Block => self.caller == R::Block && self.def.kind == FnKind::Uniform,
            R::Lane => self.caller != R::Scalar && self.def.kind != FnKind::Uniform,
        };
        if !compatible
            || self.depth >= MAX_INLINE_DEPTH
            || (expect_value && self.def.ret_type.is_none())
            || bindings.len() != args.len()
            || args.len() != self.def.params.len()
        {
            return Err(self.invalid());
        }

        let inline_id = *counter;
        let mut renames = BTreeMap::new();
        let mut temporaries = Vec::new();
        for ((param, expr), binding) in self.def.params.iter().zip(args).zip(bindings) {
            let target = match (binding, &param.ty) {
                (InlineBinding::Temporary, FnParamType::Scalar(ty)) => {
                    let name = format!("__inl{inline_id}_{}", param.name);
                    temporaries.push((name.clone(), ty.as_str(), expr));
                    name
                }
                (InlineBinding::Alias, ty) if ty.is_by_ref() => {
                    variable(&expr).ok_or_else(|| self.invalid())?.to_owned()
                }
                _ => return Err(self.invalid()),
            };
            renames.insert(param.name.clone(), target);
        }
        *counter += 1;
        let tokens = alpha_rename_fn_body_tokens(self.registry, self.def, inline_id, &renames)?;
        Ok(Expansion {
            region,
            tokens,
            temporaries,
        })
    }
}
