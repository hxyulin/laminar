//! Plans for template arguments and iteration. Expressions remain unevaluated until their
//! turn, so a later missing default or malformed tuple cannot mask an earlier error.
use super::{
    ComptimeBinding, ComptimeEnv, ComptimeIterable, ComptimeValue, ExpansionRegistry,
    KernelExportSpec, KernelGenericParam, KernelGenericParamKind, KernelTemplateDef,
    MAX_COMPTIME_ITERS, ParseError, Span, eval_comptime_expr, eval_int, is_valid_lam_dtype,
};
use crate::lang::v2::inline::validate_fn_arg_matches_sig;

/// One planning step with borrowed template and loop metadata.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GenericPlanRequest<'a> {
    /// Select a source for each parameter given the number of positional arguments.
    Arguments(&'a [KernelGenericParam], usize),
    /// Convert one evaluated argument to the declared parameter kind.
    Coerce(&'a KernelGenericParamKind, &'a ComptimeValue),
    /// Check the binding before evaluating any bounds or row expressions.
    Iterable(&'a ComptimeBinding, &'a ComptimeIterable),
    /// Enumerate an expansion range or one batch of a fuel-bounded function loop.
    Range {
        /// First integer to consider.
        start: i64,
        /// Upper bound.
        end: i64,
        /// Include the upper bound.
        inclusive: bool,
        /// Return at most 64 integers for a function, instead of the entire template range.
        function: bool,
    },
}

/// How to evaluate a generic parameter in declaration order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GenericSource {
    /// Evaluate the caller's argument in its original scope.
    Supplied,
    /// Evaluate the default using previously bound template parameters.
    Default,
    /// Report a missing argument when this parameter is reached.
    Missing,
}

/// Decision for one generic binding or iteration request.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GenericDecision {
    /// Source for each formal parameter.
    Arguments(Vec<GenericSource>),
    /// Too many positional arguments.
    TooMany,
    /// Accepted parameter value, including its resolved tag.
    Value(ComptimeValue),
    /// Incompatible parameter type.
    Incompatible,
    /// Integer outside the declared range.
    OutOfRange,
    /// Binding shape does not match the iterable.
    BindingMismatch,
    /// Evaluate the two integer bounds next.
    Bounds,
    /// Number of leading valid rows, stopping before the first tuple width error.
    Rows(usize),
    /// Integers in execution order.
    Integers(Vec<i64>),
    /// Template range exceeds the expansion limit.
    Limit,
}

/// Callback for typed generic binding and iteration.
pub type GenericPlanner<'a> =
    dyn Fn(GenericPlanRequest<'_>) -> Result<GenericDecision, ParseError> + 'a;

use ComptimeBinding as Binding;
use ComptimeIterable as Iter;
use ComptimeValue as V;
use GenericDecision as D;
use GenericPlanRequest as R;
use GenericSource as Source;
use KernelGenericParamKind as K;

/// Maximum values requested at once by a compile-time function loop.
pub const COMPTIME_FUNCTION_BATCH: usize = 64;

fn invalid(span: Span) -> ParseError {
    ParseError::new(span, "invalid generic expansion decision")
}

impl ExpansionRegistry<'_> {
    fn generic_plan(&self, request: R<'_>) -> Result<D, ParseError> {
        match self.generic_planner {
            Some(plan) => plan(request),
            None => Ok(reference(request)),
        }
    }
}

pub(super) fn bind(
    tmpl: &KernelTemplateDef,
    spec: &KernelExportSpec,
    outer_env: &ComptimeEnv,
    registry: &ExpansionRegistry<'_>,
    span: Span,
) -> Result<(ComptimeEnv, Vec<V>), ParseError> {
    let count = spec.args.len();
    let sources = match registry.generic_plan(R::Arguments(&tmpl.params, count))? {
        D::Arguments(sources) if sources.len() == tmpl.params.len() && count <= sources.len() => {
            sources
        }
        D::TooMany if count > tmpl.params.len() => {
            return Err(ParseError::new(
                span,
                format!(
                    "template `{}` takes at most {} generic argument(s), got {count}",
                    tmpl.name,
                    tmpl.params.len()
                ),
            ));
        }
        _ => return Err(invalid(span)),
    };

    let mut env = ComptimeEnv::new();
    let mut values = Vec::with_capacity(sources.len());
    for (i, (param, source)) in tmpl.params.iter().zip(sources).enumerate() {
        let (expr, scope) = match (source, spec.args.get(i), &param.default) {
            (Source::Supplied, Some(arg), _) => (arg, outer_env),
            (Source::Default, None, Some(expr)) => (expr, &env),
            (Source::Missing, None, None) => {
                return Err(ParseError::new(
                    span,
                    format!(
                        "missing required generic argument `{}` for template `{}`",
                        param.name, tmpl.name
                    ),
                ));
            }
            _ => return Err(invalid(span)),
        };
        let raw = eval_comptime_expr(expr, scope, registry, span)?;
        let value = coerce(param, &raw, registry, span)?;
        env.insert(param.name.clone(), value.clone());
        values.push(value);
    }
    Ok((env, values))
}

fn coerce(
    param: &KernelGenericParam,
    val: &V,
    registry: &ExpansionRegistry<'_>,
    span: Span,
) -> Result<V, ParseError> {
    let name = &param.name;
    let tag = &param.kind;
    let value = match registry.generic_plan(R::Coerce(tag, val))? {
        D::Value(value) => value,
        D::OutOfRange if *tag == K::ComptimeU32 => {
            return Err(ParseError::new(
                span,
                format!(
                    "comptime `u32` parameter `{name}` out of range: `{}`",
                    val.display_text()
                ),
            ));
        }
        D::Incompatible => {
            let text = val.display_text();
            let message = match tag {
                K::Dtype => format!(
                    "generic dtype parameter `{name}` expects a valid `.lam` dtype (`bf16`, `f16`, `f32`, ...), found `{text}`"
                ),
                K::Codec => format!(
                    "generic `Codec` parameter `{name}` expects a declared `codec` name, found `{text}`"
                ),
                _ => format!(
                    "comptime parameter `{name}: {}` received incompatible value `{text}`",
                    tag.display_label(),
                ),
            };
            return Err(ParseError::new(span, message));
        }
        _ => return Err(invalid(span)),
    };

    // Names returned by a saved plan still need registry resolution in this scope.
    match (tag, &value) {
        (K::Codec, V::Codec(c)) => {
            if registry.items.lookup_codec(c).is_none() {
                return Err(ParseError::new(
                    span,
                    format!(
                        "generic `Codec` parameter `{name}` references unknown codec `{c}` (declare `codec {c} {{ ... }}`)"
                    ),
                ));
            }
        }
        (K::ComptimeFn(sig), V::FnRef(f)) => validate_fn_arg_matches_sig(f, sig, registry, span)?,
        (K::Dtype, V::Dtype(_))
        | (K::ComptimeU32 | K::ComptimeI64, V::Int(_))
        | (K::ComptimeBool, V::Bool(_))
        | (K::ComptimeStr, V::Str(_))
        | (K::ComptimeIdent, V::Ident(_)) => {}
        _ => return Err(invalid(span)),
    }
    Ok(value)
}

pub(super) fn eval_iterable(
    binding: &Binding,
    iter: &Iter,
    env: &ComptimeEnv,
    registry: &ExpansionRegistry<'_>,
    span: Span,
) -> Result<Vec<Vec<(String, V)>>, ParseError> {
    let plan = registry.generic_plan(R::Iterable(binding, iter))?;
    match (plan, binding, iter) {
        (
            D::Bounds,
            Binding::Single(var),
            Iter::Exclusive { start, end } | Iter::Inclusive { start, end },
        ) => {
            let start = eval_int(start, env, registry, span)?;
            let end = eval_int(end, env, registry, span)?;
            let inclusive = matches!(iter, Iter::Inclusive { .. });
            let values = registry.range_values(start, end, inclusive, false, span)?;
            Ok(values
                .into_iter()
                .map(|n| vec![(var.clone(), V::Int(n))])
                .collect())
        }
        (D::Rows(count), Binding::Single(var), Iter::List(items)) if count == items.len() => items
            .iter()
            .map(|expr| {
                Ok(vec![(
                    var.clone(),
                    eval_comptime_expr(expr, env, registry, span)?,
                )])
            })
            .collect(),
        (D::Rows(count), Binding::Tuple(vars), Iter::TupleList(tuples))
            if count <= tuples.len() =>
        {
            let mut rows = Vec::with_capacity(count);
            for elems in &tuples[..count] {
                if elems.len() != vars.len() {
                    return Err(invalid(span));
                }
                let mut row = Vec::with_capacity(vars.len());
                for (var, expr) in vars.iter().zip(elems) {
                    row.push((var.clone(), eval_comptime_expr(expr, env, registry, span)?));
                }
                rows.push(row);
            }
            if let Some(elems) = tuples.get(count) {
                if elems.len() == vars.len() {
                    return Err(invalid(span));
                }
                return Err(ParseError::new(
                    span,
                    format!(
                        "comptime tuple arity mismatch: expected {} elements, found {}",
                        vars.len(),
                        elems.len()
                    ),
                ));
            }
            Ok(rows)
        }
        (
            D::BindingMismatch,
            Binding::Tuple(_),
            Iter::Exclusive { .. } | Iter::Inclusive { .. } | Iter::List(_),
        ) => Err(ParseError::new(
            span,
            "tuple binding `for comptime (a, b)` requires a list of tuples `[(...), ...]`",
        )),
        (D::BindingMismatch, Binding::Single(_), Iter::TupleList(_)) => Err(ParseError::new(
            span,
            "single binding `for comptime x` cannot iterate over a list of tuples; use `for comptime (a, b)`",
        )),
        _ => Err(invalid(span)),
    }
}

impl ExpansionRegistry<'_> {
    pub(in crate::lang) fn range_values(
        &self,
        start: i64,
        end: i64,
        inclusive: bool,
        function: bool,
        span: Span,
    ) -> Result<Vec<i64>, ParseError> {
        let cap = if function {
            COMPTIME_FUNCTION_BATCH
        } else {
            MAX_COMPTIME_ITERS
        };
        match self.generic_plan(R::Range {
            start,
            end,
            inclusive,
            function,
        })? {
            D::Integers(values) if values.len() <= cap => Ok(values),
            D::Limit if !function => {
                let op = if inclusive { "..=" } else { ".." };
                Err(ParseError::new(
                    span,
                    format!(
                        "comptime range `{start}{op}{end}` exceeds limit of {MAX_COMPTIME_ITERS} iterations"
                    ),
                ))
            }
            _ => Err(invalid(span)),
        }
    }
}

fn reference(request: R<'_>) -> D {
    match request {
        R::Arguments(params, supplied) => {
            if supplied > params.len() {
                return D::TooMany;
            }
            D::Arguments(
                params
                    .iter()
                    .enumerate()
                    .map(|(i, p)| {
                        if i < supplied {
                            Source::Supplied
                        } else if p.default.is_some() {
                            Source::Default
                        } else {
                            Source::Missing
                        }
                    })
                    .collect(),
            )
        }
        R::Coerce(kind, value) => reference_coercion(kind, value),
        R::Iterable(binding, iter) => match (binding, iter) {
            (Binding::Single(_), Iter::Exclusive { .. } | Iter::Inclusive { .. }) => D::Bounds,
            (Binding::Single(_), Iter::List(items)) => D::Rows(items.len()),
            (Binding::Tuple(vars), Iter::TupleList(items)) => D::Rows(
                items
                    .iter()
                    .take_while(|row| row.len() == vars.len())
                    .count(),
            ),
            _ => D::BindingMismatch,
        },
        R::Range {
            start,
            end,
            inclusive,
            function,
        } => {
            // Probe one extra element for templates. A function may return or run out
            // of fuel before it needs a second batch, even for an enormous range.
            let take = if function {
                COMPTIME_FUNCTION_BATCH
            } else {
                MAX_COMPTIME_ITERS + 1
            };
            let values: Vec<_> = if inclusive {
                (start..=end).take(take).collect()
            } else {
                (start..end).take(take).collect()
            };
            if values.len() > MAX_COMPTIME_ITERS {
                D::Limit
            } else {
                D::Integers(values)
            }
        }
    }
}

fn reference_coercion(kind: &K, value: &V) -> D {
    D::Value(match (kind, value) {
        (K::Dtype, V::Ident(s)) if is_valid_lam_dtype(s) => V::Dtype(s.clone()),
        (K::Codec, V::Ident(s)) => V::Codec(s.clone()),
        (K::ComptimeU32, V::Int(n)) if u32::try_from(*n).is_err() => return D::OutOfRange,
        (K::ComptimeIdent, V::Dtype(s) | V::Codec(s) | V::FnRef(s)) => V::Ident(s.clone()),
        (K::ComptimeFn(_), V::Ident(s)) => V::FnRef(s.clone()),
        (K::Dtype, V::Dtype(_))
        | (K::Codec, V::Codec(_))
        | (K::ComptimeU32 | K::ComptimeI64, V::Int(_))
        | (K::ComptimeBool, V::Bool(_))
        | (K::ComptimeStr, V::Str(_))
        | (K::ComptimeIdent, V::Ident(_))
        | (K::ComptimeFn(_), V::FnRef(_)) => value.clone(),
        _ => return D::Incompatible,
    })
}
