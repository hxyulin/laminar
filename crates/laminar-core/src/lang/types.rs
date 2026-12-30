//! Static symbolic dimension algebra and shaped tensor types for Laminar's `.lam` language.
//!
//! Enables compile-time rank, shape, divisibility, and dtype verification across both
//! `kernel` parameter lists and high-level SSA dataflow `graph` definitions, plus
//! symbolic launch grid formulas such as `grid (ceil_div(H, 4), B, 1);`.

use std::{collections::BTreeMap, fmt};

use anyhow::{bail, ensure};
use serde::{Deserialize, Serialize};

use crate::dsl::{BlockQuantSpec, QuantEncoding, TileLayout};

/// Re-exported first-class `BlockQuant<format, group>` descriptor for `.lam` type annotations.
pub type BlockQuantType = BlockQuantSpec;

/// Re-exported first-class `Tile<M, N, K>` layout descriptor for `.lam` schedule annotations.
pub type TileType = TileLayout;

/// Symbolic integer dimension expression used in tensor shapes and launch grids.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DimExpr {
    /// Concrete non-negative integer constant (e.g. `2048`, `16`).
    Const(u64),
    /// Named symbolic dimension (e.g. `B`, `H`, `I`, `E`, `K`).
    Sym(String),
    /// Addition (`a + b`).
    Add(Box<Self>, Box<Self>),
    /// Subtraction (`a - b`).
    Sub(Box<Self>, Box<Self>),
    /// Multiplication (`a * b`).
    Mul(Box<Self>, Box<Self>),
    /// Exact integer division (`a / b`).
    Div(Box<Self>, Box<Self>),
    /// Ceiling integer division (`ceil_div(a, b)` = `(a + b - 1) / b`).
    CeilDiv(Box<Self>, Box<Self>),
}

impl DimExpr {
    /// Constant integer dimension.
    #[must_use]
    pub const fn constant(v: u64) -> Self {
        Self::Const(v)
    }

    /// Named symbolic dimension.
    #[must_use]
    pub fn sym(name: impl Into<String>) -> Self {
        Self::Sym(name.into())
    }

    /// Collects all symbolic dimension names referenced in this expression.
    pub fn collect_syms(&self, out: &mut Vec<String>) {
        match self {
            Self::Const(_) => {}
            Self::Sym(s) => {
                if !out.iter().any(|x| x == s) {
                    out.push(s.clone());
                }
            }
            Self::Add(a, b)
            | Self::Sub(a, b)
            | Self::Mul(a, b)
            | Self::Div(a, b)
            | Self::CeilDiv(a, b) => {
                a.collect_syms(out);
                b.collect_syms(out);
            }
        }
    }

    /// Constant-folds sub-expressions and applies basic algebraic identities.
    #[must_use]
    pub fn simplify(&self) -> Self {
        match self {
            Self::Const(n) => Self::Const(*n),
            Self::Sym(s) => Self::Sym(s.clone()),
            Self::Add(a, b) => match (a.simplify(), b.simplify()) {
                (Self::Const(x), Self::Const(y)) => Self::Const(x.saturating_add(y)),
                (Self::Const(0), y) | (y, Self::Const(0)) => y,
                (x, y) => Self::Add(Box::new(x), Box::new(y)),
            },
            Self::Sub(a, b) => match (a.simplify(), b.simplify()) {
                (Self::Const(x), Self::Const(y)) if x >= y => Self::Const(x - y),
                (x, Self::Const(0)) => x,
                (x, y) if x == y => Self::Const(0),
                (x, y) => Self::Sub(Box::new(x), Box::new(y)),
            },
            Self::Mul(a, b) => match (a.simplify(), b.simplify()) {
                (Self::Const(x), Self::Const(y)) => Self::Const(x.saturating_mul(y)),
                (Self::Const(0), _) | (_, Self::Const(0)) => Self::Const(0),
                (Self::Const(1), y) | (y, Self::Const(1)) => y,
                // Canonicalize constant on the left (`2 * I`).
                (x, Self::Const(k)) => Self::Mul(Box::new(Self::Const(k)), Box::new(x)),
                (x, y) => Self::Mul(Box::new(x), Box::new(y)),
            },
            Self::Div(a, b) => match (a.simplify(), b.simplify()) {
                (Self::Const(x), Self::Const(y)) if y > 0 && x % y == 0 => Self::Const(x / y),
                (x, Self::Const(1)) => x,
                (x, y) => Self::Div(Box::new(x), Box::new(y)),
            },
            Self::CeilDiv(a, b) => match (a.simplify(), b.simplify()) {
                (Self::Const(x), Self::Const(y)) if y > 0 => Self::Const(x.div_ceil(y)),
                (x, Self::Const(1)) => x,
                (x, y) => Self::CeilDiv(Box::new(x), Box::new(y)),
            },
        }
    }

    /// Substitutes symbolic dimensions from `env` and simplifies the resulting expression.
    #[must_use]
    pub fn substitute(&self, env: &BTreeMap<String, Self>) -> Self {
        match self {
            Self::Const(n) => Self::Const(*n),
            Self::Sym(s) => env.get(s).cloned().unwrap_or_else(|| Self::Sym(s.clone())),
            Self::Add(a, b) => {
                Self::Add(Box::new(a.substitute(env)), Box::new(b.substitute(env))).simplify()
            }
            Self::Sub(a, b) => {
                Self::Sub(Box::new(a.substitute(env)), Box::new(b.substitute(env))).simplify()
            }
            Self::Mul(a, b) => {
                Self::Mul(Box::new(a.substitute(env)), Box::new(b.substitute(env))).simplify()
            }
            Self::Div(a, b) => {
                Self::Div(Box::new(a.substitute(env)), Box::new(b.substitute(env))).simplify()
            }
            Self::CeilDiv(a, b) => {
                Self::CeilDiv(Box::new(a.substitute(env)), Box::new(b.substitute(env))).simplify()
            }
        }
    }

    /// Evaluates this expression to a concrete `u64` given concrete dimension bindings.
    pub fn eval(&self, env: &BTreeMap<String, u64>) -> anyhow::Result<u64> {
        match self {
            Self::Const(n) => Ok(*n),
            Self::Sym(s) => env
                .get(s)
                .copied()
                .ok_or_else(|| anyhow::anyhow!("unbound symbolic dimension `{s}`")),
            Self::Add(a, b) => Ok(a.eval(env)?.saturating_add(b.eval(env)?)),
            Self::Sub(a, b) => {
                let lv = a.eval(env)?;
                let rv = b.eval(env)?;
                ensure!(
                    lv >= rv,
                    "dimension underflow: `{self}` evaluated to {lv} - {rv}"
                );
                Ok(lv - rv)
            }
            Self::Mul(a, b) => Ok(a.eval(env)?.saturating_mul(b.eval(env)?)),
            Self::Div(a, b) => {
                let lv = a.eval(env)?;
                let rv = b.eval(env)?;
                ensure!(rv > 0, "division by zero in dimension `{self}`");
                ensure!(
                    lv % rv == 0,
                    "non-exact dimension division in `{self}`: {lv} is not divisible by {rv}"
                );
                Ok(lv / rv)
            }
            Self::CeilDiv(a, b) => {
                let lv = a.eval(env)?;
                let rv = b.eval(env)?;
                ensure!(rv > 0, "division by zero in dimension `{self}`");
                Ok(lv.div_ceil(rv))
            }
        }
    }

    /// Returns `true` if `self` and `other` are algebraically equivalent after simplification
    /// (and under concrete `defaults` if both evaluate cleanly).
    #[must_use]
    pub fn equivalent(&self, other: &Self, defaults: &BTreeMap<String, u64>) -> bool {
        let a = self.simplify();
        let b = other.simplify();
        if a == b {
            return true;
        }
        match (a.eval(defaults), b.eval(defaults)) {
            (Ok(x), Ok(y)) => x == y,
            _ => false,
        }
    }

    /// Emits a valid Rust integer expression (`u32`) referencing runtime parameter names.
    #[must_use]
    pub fn to_rust_u32_expr(&self) -> String {
        match self {
            Self::Const(n) => format!("{n}u32"),
            Self::Sym(s) => format!("({s} as u32)"),
            Self::Add(a, b) => format!("({} + {})", a.to_rust_u32_expr(), b.to_rust_u32_expr()),
            Self::Sub(a, b) => format!(
                "({}.saturating_sub({}))",
                a.to_rust_u32_expr(),
                b.to_rust_u32_expr()
            ),
            Self::Mul(a, b) => format!("({} * {})", a.to_rust_u32_expr(), b.to_rust_u32_expr()),
            Self::Div(a, b) => format!("({} / {})", a.to_rust_u32_expr(), b.to_rust_u32_expr()),
            Self::CeilDiv(a, b) => {
                format!(
                    "{}.div_ceil({})",
                    a.to_rust_u32_expr(),
                    b.to_rust_u32_expr()
                )
            }
        }
    }

    /// Parenthesize equal-precedence right operands to preserve evaluation
    /// order, including exact division and checked arithmetic.
    fn fmt_prec(&self, f: &mut fmt::Formatter<'_>, parent_prec: u8) -> fmt::Result {
        match self {
            Self::Const(n) => write!(f, "{n}"),
            Self::Sym(s) => f.write_str(s),
            Self::Add(a, b) => {
                if parent_prec > 1 {
                    f.write_str("(")?;
                }
                a.fmt_prec(f, 1)?;
                f.write_str(" + ")?;
                b.fmt_prec(f, 2)?;
                if parent_prec > 1 {
                    f.write_str(")")?;
                }
                Ok(())
            }
            Self::Sub(a, b) => {
                if parent_prec > 1 {
                    f.write_str("(")?;
                }
                a.fmt_prec(f, 1)?;
                f.write_str(" - ")?;
                b.fmt_prec(f, 2)?;
                if parent_prec > 1 {
                    f.write_str(")")?;
                }
                Ok(())
            }
            Self::Mul(a, b) => {
                if parent_prec > 2 {
                    f.write_str("(")?;
                }
                a.fmt_prec(f, 2)?;
                f.write_str(" * ")?;
                b.fmt_prec(f, 3)?;
                if parent_prec > 2 {
                    f.write_str(")")?;
                }
                Ok(())
            }
            Self::Div(a, b) => {
                if parent_prec > 2 {
                    f.write_str("(")?;
                }
                a.fmt_prec(f, 2)?;
                f.write_str(" / ")?;
                b.fmt_prec(f, 3)?;
                if parent_prec > 2 {
                    f.write_str(")")?;
                }
                Ok(())
            }
            Self::CeilDiv(a, b) => {
                f.write_str("ceil_div(")?;
                a.fmt_prec(f, 0)?;
                f.write_str(", ")?;
                b.fmt_prec(f, 0)?;
                f.write_str(")")
            }
        }
    }
}

impl fmt::Display for DimExpr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.fmt_prec(f, 0)
    }
}

/// Symbolic dimension generic parameter declaration: `H: dim = 2048` or `B: dim`.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct DimParam {
    /// Dimension symbol name (conventionally uppercase, e.g. `B`, `H`, `I`, `E`, `K`).
    pub name: String,
    /// Optional default concrete value for static verification and arena sizing.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub default: Option<u64>,
}

impl fmt::Display for DimParam {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.default {
            Some(v) => write!(f, "{}: dim = {v}", self.name),
            None => write!(f, "{}: dim", self.name),
        }
    }
}

/// Statically typed, symbolically shaped tensor type: `Tensor<[B, H], bf16>`.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct TensorType {
    /// Symbolic dimensions of the tensor (rank = `shape.len()`).
    pub shape: Vec<DimExpr>,
    /// Element / block-quantized encoding.
    pub dtype: QuantEncoding,
}

/// First difference between two tensor types.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TypeMismatch {
    /// The encodings differ.
    Dtype,
    /// The numbers of dimensions differ.
    Rank,
    /// The dimensions at this position are not equivalent.
    Dim(usize),
}

impl TensorType {
    /// Constructs a new [`TensorType`].
    #[must_use]
    pub const fn new(shape: Vec<DimExpr>, dtype: QuantEncoding) -> Self {
        Self { shape, dtype }
    }

    /// Rank of the tensor.
    #[must_use]
    pub fn rank(&self) -> usize {
        self.shape.len()
    }

    /// Substitutes dimension symbols from `env`.
    #[must_use]
    pub fn substitute(&self, env: &BTreeMap<String, DimExpr>) -> Self {
        Self {
            shape: self.shape.iter().map(|d| d.substitute(env)).collect(),
            dtype: self.dtype,
        }
    }

    /// Checks static compatibility with `expected`, returning a clear diagnostic on mismatch.
    pub fn check_matches(
        &self,
        expected: &Self,
        defaults: &BTreeMap<String, u64>,
        context: &str,
    ) -> anyhow::Result<()> {
        match self
            .mismatch(expected, defaults)
            .and_then(|mismatch| self.describe(expected, mismatch))
        {
            Some(problem) => bail!("{context}: {problem}"),
            None => Ok(()),
        }
    }

    /// The first difference from `expected` that the default sizes cannot resolve.
    #[must_use]
    pub fn mismatch(
        &self,
        expected: &Self,
        defaults: &BTreeMap<String, u64>,
    ) -> Option<TypeMismatch> {
        if self.dtype != expected.dtype {
            return Some(TypeMismatch::Dtype);
        }
        if self.rank() != expected.rank() {
            return Some(TypeMismatch::Rank);
        }
        let mut dims = self.shape.iter().zip(&expected.shape);
        dims.position(|(actual, expected)| !actual.equivalent(expected, defaults))
            .map(TypeMismatch::Dim)
    }

    /// Diagnostic for a mismatch, or `None` when the dimension does not exist.
    pub(super) fn describe(&self, expected: &Self, mismatch: TypeMismatch) -> Option<String> {
        Some(match mismatch {
            TypeMismatch::Dtype => format!(
                "dtype mismatch: expected `{}`, found `{}`",
                expected.dtype, self.dtype
            ),
            TypeMismatch::Rank => format!(
                "rank mismatch: expected `{expected}` (rank {}), found `{self}` (rank {})",
                expected.rank(),
                self.rank()
            ),
            TypeMismatch::Dim(index) => format!(
                "dimension {index} mismatch: expected `{}` in `{expected}`, found `{}` in `{self}`",
                expected.shape.get(index)?,
                self.shape.get(index)?
            ),
        })
    }
}

impl fmt::Display for TensorType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("Tensor<[")?;
        for (i, d) in self.shape.iter().enumerate() {
            if i > 0 {
                f.write_str(", ")?;
            }
            write!(f, "{d}")?;
        }
        write!(f, "], {}>", self.dtype)
    }
}
