//! Value operations shared by template expansion and compile-time functions.
//! The caller retains control of evaluation order, fuel, names and source spans.

use super::{ExpansionRegistry, FnDef, FnParamType};
use crate::lang::{
    ComptimeBinOp, ComptimeUnaryOp, ComptimeValue, ParseError, Span,
    generics::{is_valid_ident, is_valid_lam_dtype},
};

/// Resolved operands of a compile-time expression. Logical template operators
/// request a decision before their right operand has been evaluated.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ValueRequest<'a> {
    /// Negate an integer or invert a boolean.
    Unary(ComptimeUnaryOp, &'a ComptimeValue),
    /// Check a scalar argument or return against its declared type.
    Coerce(&'a str, &'a ComptimeValue),
    /// Resolve an unqualified call in a compile-time function.
    Builtin(&'a str, &'a [ComptimeValue]),
    /// Construct an identifier from the operand of template `ident(...)`.
    Ident(&'a ComptimeValue),
    /// Evaluate a non-logical template operator.
    Binary(ComptimeBinOp, &'a ComptimeValue, &'a ComptimeValue),
    /// Decide whether a template `&&` or `||` needs its right operand.
    ShortCircuit(ComptimeBinOp, bool),
}

/// Result of one compile-time value operation, before diagnostic formatting.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ValueDecision {
    /// Computed value, including a short-circuit result.
    Value(ComptimeValue),
    /// Invalid operand or incompatible declared type.
    Incompatible,
    /// Integer outside the declared scalar range.
    Range,
    /// Continue normal lookup for a user-defined function.
    UnknownBuiltin,
    /// A cast needs exactly one argument.
    CastArity,
    /// A minimum or maximum needs exactly two arguments.
    MinMaxArity,
    /// The cast argument is neither an integer nor a boolean.
    InvalidCast,
    /// The arguments to minimum or maximum must both be integers.
    InvalidMinMax,
    /// The supplied text is not a valid identifier.
    InvalidIdent,
    /// Evaluate the right operand of a logical template operator.
    NeedRhs,
    /// Template integer division by zero.
    DivisionByZero,
    /// Template integer remainder by zero.
    RemainderByZero,
}

/// Evaluate one resolved operation. Errors from the selected frontend are terminal.
pub type ValueEvaluator<'a> = dyn Fn(ValueRequest<'_>) -> Result<ValueDecision, ParseError> + 'a;

use ComptimeValue as V;
use ValueDecision as D;
use ValueRequest as R;

fn invalid(span: Span) -> ParseError {
    ParseError::new(span, "invalid compile-time value decision")
}

impl ExpansionRegistry<'_> {
    fn decide_value(&self, request: ValueRequest<'_>) -> Result<D, ParseError> {
        match self.value_evaluator {
            Some(evaluate) => evaluate(request),
            None => Ok(reference(request)),
        }
    }

    pub(in crate::lang) fn eval_unary_value(
        &self,
        op: ComptimeUnaryOp,
        operand: &V,
        span: Span,
    ) -> Result<V, ParseError> {
        match self.decide_value(R::Unary(op, operand))? {
            D::Value(value) => Ok(value),
            D::Incompatible => {
                let (symbol, ty) = match op {
                    ComptimeUnaryOp::Neg => ("-", "integer"),
                    ComptimeUnaryOp::Not => ("!", "bool"),
                };
                Err(ParseError::new(
                    span,
                    format!(
                        "unary `{symbol}` requires {ty} operand, found `{}`",
                        operand.display_text()
                    ),
                ))
            }
            _ => Err(invalid(span)),
        }
    }

    pub(super) fn coerce_ct_value(
        &self,
        def: &FnDef,
        ty: &FnParamType,
        val: &V,
        span: Span,
    ) -> Result<V, ParseError> {
        let FnParamType::Scalar(name) = ty else {
            return Err(ParseError::new(
                span,
                format!(
                    "`comptime fn {}` does not support reference types",
                    def.name
                ),
            ));
        };
        let message = match self.decide_value(R::Coerce(name, val))? {
            D::Value(value) => return Ok(value),
            D::Range => format!(
                "`comptime fn {}` value `{}` out of range for `{name}`",
                def.name,
                val.display_text()
            ),
            D::Incompatible => format!(
                "`comptime fn {}` expected `{name}`, found `{}`",
                def.name,
                val.display_text()
            ),
            _ => return Err(invalid(span)),
        };
        Err(ParseError::new(span, message))
    }

    pub(super) fn eval_builtin(
        &self,
        name: &str,
        args: &[V],
        span: Span,
    ) -> Result<Option<V>, ParseError> {
        let message = match self.decide_value(R::Builtin(name, args))? {
            D::Value(value) => return Ok(Some(value)),
            D::UnknownBuiltin => return Ok(None),
            D::CastArity => format!("`{name}(...)` expects 1 argument, got {}", args.len()),
            D::MinMaxArity => format!("`{name}(a, b)` expects 2 arguments, got {}", args.len()),
            D::InvalidCast => {
                let [arg] = args else {
                    return Err(invalid(span));
                };
                format!("cannot cast `{}` to `{name}`", arg.display_text())
            }
            D::InvalidMinMax => format!("`{name}` requires integer arguments"),
            _ => return Err(invalid(span)),
        };
        Err(ParseError::new(span, message))
    }

    pub(in crate::lang) fn eval_ident(&self, val: &V, span: Span) -> Result<V, ParseError> {
        let message = match self.decide_value(R::Ident(val))? {
            D::Value(value @ V::Ident(_)) => return Ok(value),
            D::InvalidIdent => format!(
                "`ident(...)` produced invalid identifier `{}`",
                val.display_text()
            ),
            D::Incompatible => format!(
                "`ident(...)` expects a string expression, found `{}`",
                val.display_text()
            ),
            _ => return Err(invalid(span)),
        };
        Err(ParseError::new(span, message))
    }

    pub(in crate::lang) fn short_circuit(
        &self,
        op: ComptimeBinOp,
        lhs: bool,
        span: Span,
    ) -> Result<Option<bool>, ParseError> {
        match self.decide_value(R::ShortCircuit(op, lhs))? {
            D::Value(V::Bool(result)) => Ok(Some(result)),
            D::NeedRhs => Ok(None),
            _ => Err(invalid(span)),
        }
    }

    pub(in crate::lang) fn eval_template_binary(
        &self,
        op: ComptimeBinOp,
        lhs: &V,
        rhs: &V,
        span: Span,
    ) -> Result<V, ParseError> {
        let message = match self.decide_value(R::Binary(op, lhs, rhs))? {
            D::Value(value) => return Ok(value),
            D::DivisionByZero => "comptime integer division by zero".to_owned(),
            D::RemainderByZero => "comptime integer remainder by zero".to_owned(),
            D::Incompatible => format!(
                "invalid comptime binary operation `{}` on `{}` and `{}`",
                op.symbol(),
                lhs.display_text(),
                rhs.display_text()
            ),
            _ => return Err(invalid(span)),
        };
        Err(ParseError::new(span, message))
    }
}

fn reference(request: ValueRequest<'_>) -> D {
    match request {
        R::Unary(ComptimeUnaryOp::Neg, V::Int(n)) => D::Value(V::Int(n.wrapping_neg())),
        R::Unary(ComptimeUnaryOp::Not, V::Bool(b)) => D::Value(V::Bool(!b)),
        R::Unary(..) | R::Ident(V::Int(_) | V::Bool(_)) => D::Incompatible,
        R::Coerce(name, value) => coerce(name, value),
        R::Builtin(name, args) => builtin(name, args),
        R::Ident(value) => {
            let text = value.display_text();
            if is_valid_ident(&text) {
                D::Value(V::Ident(text))
            } else {
                D::InvalidIdent
            }
        }
        R::ShortCircuit(ComptimeBinOp::And, false) => D::Value(V::Bool(false)),
        R::ShortCircuit(ComptimeBinOp::Or, true) => D::Value(V::Bool(true)),
        R::ShortCircuit(..) => D::NeedRhs,
        R::Binary(op, lhs, rhs) => template_binary(op, lhs, rhs),
    }
}

fn coerce(name: &str, val: &V) -> D {
    match (name, val) {
        ("u32", V::Int(n)) if u32::try_from(*n).is_err() => D::Range,
        ("i32", V::Int(n)) if i32::try_from(*n).is_err() => D::Range,
        ("u32" | "i32" | "u64" | "i64" | "u16" | "i16" | "u8" | "i8", V::Int(_))
        | ("bool", V::Bool(_))
        | ("str", V::Str(_))
        | ("dtype", V::Dtype(_))
        | ("ident", V::Ident(_)) => D::Value(val.clone()),
        ("dtype", V::Ident(d)) if is_valid_lam_dtype(d) => D::Value(V::Dtype(d.clone())),
        ("ident", V::Dtype(d)) => D::Value(V::Ident(d.clone())),
        _ => D::Incompatible,
    }
}

fn builtin(name: &str, args: &[V]) -> D {
    match name {
        "u32" | "i32" | "i64" | "u64" => match args {
            [V::Int(n)] => D::Value(V::Int(*n)),
            [V::Bool(b)] => D::Value(V::Int(i64::from(*b))),
            [_] => D::InvalidCast,
            _ => D::CastArity,
        },
        "min" | "max" => match args {
            [V::Int(a), V::Int(b)] => {
                D::Value(V::Int(if name == "min" { *a.min(b) } else { *a.max(b) }))
            }
            [_, _] => D::InvalidMinMax,
            _ => D::MinMaxArity,
        },
        _ => D::UnknownBuiltin,
    }
}

fn template_binary(op: ComptimeBinOp, lhs: &V, rhs: &V) -> D {
    use ComptimeBinOp as Op;
    use V::{Bool, Int, Str};
    D::Value(match (op, lhs, rhs) {
        (Op::Add, Int(a), Int(b)) => Int(a.wrapping_add(*b)),
        (Op::Add, Str(a), Str(b)) => Str(format!("{a}{b}")),
        (Op::Sub, Int(a), Int(b)) => Int(a.wrapping_sub(*b)),
        (Op::Mul, Int(a), Int(b)) => Int(a.wrapping_mul(*b)),
        (Op::Div, Int(_), Int(0)) => return D::DivisionByZero,
        (Op::Div, Int(a), Int(b)) => Int(a.wrapping_div(*b)),
        (Op::Rem, Int(_), Int(0)) => return D::RemainderByZero,
        (Op::Rem, Int(a), Int(b)) => Int(a.wrapping_rem(*b)),
        (Op::Lt, Int(a), Int(b)) => Bool(a < b),
        (Op::Le, Int(a), Int(b)) => Bool(a <= b),
        (Op::Gt, Int(a), Int(b)) => Bool(a > b),
        (Op::Ge, Int(a), Int(b)) => Bool(a >= b),
        (Op::Eq | Op::Ne, a, b) => {
            // Template names compare by spelling even when they have different tags.
            let equal = match (a, b) {
                (
                    V::Dtype(x) | V::Ident(x) | V::Codec(x) | V::FnRef(x),
                    V::Dtype(y) | V::Ident(y) | V::Codec(y) | V::FnRef(y),
                ) => x == y,
                _ => a == b,
            };
            Bool(equal == (op == Op::Eq))
        }
        _ => return D::Incompatible,
    })
}
