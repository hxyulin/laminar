//! First-class declarative autotuning search spaces ([`TuneSpace`]) and hardware-aware
//! constraint expressions ([`TuneConstraint`] / [`TuneExpr`]).
//!
//! Enables `.lam` kernels to declare legal parameter grids (`min_blocks in [0, 2, 4, 6, 8];`)
//! and boolean/arithmetic predicates referencing both tune parameters and [`TargetSpec`]
//! hardware capabilities (`target.pdl_overlap`, `target.max_smem`, `target.native_fp4_mma`, ...),
//! pruning illegal schedules before compilation or benchmarking.

use std::{
    collections::{BTreeMap, BTreeSet},
    fmt,
};

use anyhow::{bail, ensure};
use serde::{Deserialize, Serialize};

use crate::{dsl::schedule::TileSchedule, dsl::spec::KernelBody, target::TargetSpec};

/// Hardware capability properties accessible via `target.<prop>` in `tune { where ...; }` clauses.
pub const KNOWN_TARGET_PROPS: &[&str] = &[
    "max_smem",
    "sm_count",
    "subgroup_size",
    "l2_bytes",
    "reg_file_per_sm",
    "pdl_overlap",
    "native_fp4_mma",
    "native_fp8_mma",
    "cp_async",
    "tma",
    "unified_memory",
    "cooperative_matrix",
    "arch",
    "id",
];

/// Kernel schedule fields implicitly visible in `tune { where ...; }` constraint expressions.
pub const KNOWN_SCHEDULE_FIELDS: &[&str] = &[
    "threads",
    "rows_per_warp",
    "tile_m",
    "tile_n",
    "tile_k",
    "split_k",
    "vec_bytes",
    "unroll",
    "stages",
    "preload",
    "min_blocks",
    "max_regs",
    "smem",
];

/// Scalar value in a [`TuneParam`] domain or evaluated [`TuneExpr`].
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(untagged)]
pub enum TuneValue {
    /// Signed 64-bit integer knob value (e.g. `0`, `4`, `128`, `16384`).
    Int(i64),
    /// Boolean knob value (`false`, `true`).
    Bool(bool),
    /// Identifier / symbolic enum knob value (e.g. `evict_first_l2`, `warp`, `before_epilogue`).
    Ident(String),
}

impl TuneValue {
    /// Returns the inner integer value if this is [`Self::Int`].
    #[must_use]
    pub const fn as_int(&self) -> Option<i64> {
        match self {
            Self::Int(v) => Some(*v),
            Self::Bool(_) | Self::Ident(_) => None,
        }
    }

    /// Returns the inner boolean value if this is [`Self::Bool`].
    #[must_use]
    pub const fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(b) => Some(*b),
            Self::Int(_) | Self::Ident(_) => None,
        }
    }

    /// Returns the inner identifier string if this is [`Self::Ident`].
    #[must_use]
    pub fn as_ident(&self) -> Option<&str> {
        match self {
            Self::Ident(s) => Some(s.as_str()),
            Self::Int(_) | Self::Bool(_) => None,
        }
    }
}

impl fmt::Display for TuneValue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Int(v) => write!(f, "{v}"),
            Self::Bool(b) => write!(f, "{b}"),
            Self::Ident(s) => f.write_str(s),
        }
    }
}

/// One tunable parameter declaration inside a `.lam` `tune { ... }` block.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TuneParam {
    /// Parameter name (e.g. `"min_blocks"`, `"split_k"`, `"use_pdl"`).
    pub name: String,
    /// Discrete legal candidate values for this parameter.
    pub values: Vec<TuneValue>,
    /// Optional explicit default value (must belong to `values`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub default: Option<TuneValue>,
}

/// Unary operator in a [`TuneExpr`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TuneUnaryOp {
    /// Logical negation (`!expr`).
    Not,
    /// Arithmetic negation (`-expr`).
    Neg,
}

/// Binary operator in a [`TuneExpr`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TuneBinOp {
    /// Addition (`+`).
    Add,
    /// Subtraction (`-`).
    Sub,
    /// Multiplication (`*`).
    Mul,
    /// Integer division (`/`).
    Div,
    /// Integer remainder (`%`).
    Mod,
    /// Equality (`==`).
    Eq,
    /// Inequality (`!=`).
    Ne,
    /// Strictly less than (`<`).
    Lt,
    /// Less than or equal (`<=`).
    Le,
    /// Strictly greater than (`>`).
    Gt,
    /// Greater than or equal (`>=`).
    Ge,
    /// Logical conjunction (`&&`).
    And,
    /// Logical disjunction (`||`).
    Or,
}

impl TuneBinOp {
    /// Operator symbol as rendered in `.lam` syntax.
    #[must_use]
    pub const fn symbol(self) -> &'static str {
        match self {
            Self::Add => "+",
            Self::Sub => "-",
            Self::Mul => "*",
            Self::Div => "/",
            Self::Mod => "%",
            Self::Eq => "==",
            Self::Ne => "!=",
            Self::Lt => "<",
            Self::Le => "<=",
            Self::Gt => ">",
            Self::Ge => ">=",
            Self::And => "&&",
            Self::Or => "||",
        }
    }

    const fn precedence(self) -> u8 {
        match self {
            Self::Or => 1,
            Self::And => 2,
            Self::Eq | Self::Ne | Self::Lt | Self::Le | Self::Gt | Self::Ge => 3,
            Self::Add | Self::Sub => 4,
            Self::Mul | Self::Div | Self::Mod => 5,
        }
    }
}

/// Expression AST for `where <expr>;` constraints in a [`TuneSpace`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum TuneExpr {
    /// Constant literal (`Int`, `Bool`, or `Ident`).
    Lit {
        /// Literal value.
        value: TuneValue,
    },
    /// Reference to a tune parameter, schedule field, or symbolic enum value.
    Param {
        /// Identifier name.
        name: String,
    },
    /// Hardware property reference `target.<prop>`.
    TargetProp {
        /// Property name on [`TargetSpec`] (e.g. `"max_smem"`, `"pdl_overlap"`).
        prop: String,
    },
    /// Unary operation (`!x` or `-x`).
    Unary {
        /// Unary operator.
        op: TuneUnaryOp,
        /// Operand expression.
        expr: Box<Self>,
    },
    /// Binary operation (`lhs <op> rhs`).
    Binary {
        /// Binary operator.
        op: TuneBinOp,
        /// Left operand.
        lhs: Box<Self>,
        /// Right operand.
        rhs: Box<Self>,
    },
}

/// 3-valued evaluation state allowing target-independent constraints to prune even when
/// `target` is `None`.
#[derive(Debug, Clone, PartialEq, Eq)]
enum EvalOutcome {
    Known(TuneValue),
    UnknownTarget,
}

impl TuneExpr {
    /// Convenience constructor for a literal expression.
    #[must_use]
    pub const fn lit(value: TuneValue) -> Self {
        Self::Lit { value }
    }

    /// Convenience constructor for a parameter / identifier reference.
    #[must_use]
    pub fn param(name: impl Into<String>) -> Self {
        Self::Param { name: name.into() }
    }

    /// Convenience constructor for a `target.<prop>` reference.
    #[must_use]
    pub fn target_prop(prop: impl Into<String>) -> Self {
        Self::TargetProp { prop: prop.into() }
    }

    /// Convenience constructor for a unary expression.
    #[must_use]
    pub fn unary(op: TuneUnaryOp, expr: Self) -> Self {
        Self::Unary {
            op,
            expr: Box::new(expr),
        }
    }

    /// Convenience constructor for a binary expression.
    #[must_use]
    pub fn binary(op: TuneBinOp, lhs: Self, rhs: Self) -> Self {
        Self::Binary {
            op,
            lhs: Box::new(lhs),
            rhs: Box::new(rhs),
        }
    }

    /// Collects every non-target identifier referenced by this expression.
    pub fn collect_params(&self, out: &mut Vec<String>) {
        match self {
            Self::Lit { .. } | Self::TargetProp { .. } => {}
            Self::Param { name } => {
                if !out.iter().any(|x| x == name) {
                    out.push(name.clone());
                }
            }
            Self::Unary { expr, .. } => expr.collect_params(out),
            Self::Binary { lhs, rhs, .. } => {
                lhs.collect_params(out);
                rhs.collect_params(out);
            }
        }
    }

    /// Collects every `target.<prop>` property name referenced by this expression.
    pub fn collect_target_props(&self, out: &mut Vec<String>) {
        match self {
            Self::Lit { .. } | Self::Param { .. } => {}
            Self::TargetProp { prop } => {
                if !out.iter().any(|x| x == prop) {
                    out.push(prop.clone());
                }
            }
            Self::Unary { expr, .. } => expr.collect_target_props(out),
            Self::Binary { lhs, rhs, .. } => {
                lhs.collect_target_props(out);
                rhs.collect_target_props(out);
            }
        }
    }

    /// Strictly evaluates this expression against `env` and `target`.
    pub fn eval(
        &self,
        env: &BTreeMap<String, TuneValue>,
        target: Option<&TargetSpec>,
    ) -> anyhow::Result<TuneValue> {
        let empty = BTreeSet::new();
        match self.eval_partial(env, target, &empty)? {
            EvalOutcome::Known(v) => Ok(v),
            EvalOutcome::UnknownTarget => {
                bail!("expression `{self}` references `target.*` but no TargetSpec was provided")
            }
        }
    }

    fn eval_partial(
        &self,
        env: &BTreeMap<String, TuneValue>,
        target: Option<&TargetSpec>,
        ident_literals: &BTreeSet<String>,
    ) -> anyhow::Result<EvalOutcome> {
        match self {
            Self::Lit { value } => Ok(EvalOutcome::Known(value.clone())),
            Self::Param { name } => {
                if let Some(val) = env.get(name) {
                    Ok(EvalOutcome::Known(val.clone()))
                } else if ident_literals.contains(name) {
                    Ok(EvalOutcome::Known(TuneValue::Ident(name.clone())))
                } else {
                    bail!("unbound tune parameter `{name}`")
                }
            }
            Self::TargetProp { prop } => {
                if let Some(spec) = target {
                    Ok(EvalOutcome::Known(lookup_target_prop(spec, prop)?))
                } else {
                    ensure!(
                        KNOWN_TARGET_PROPS.contains(&prop.as_str()),
                        "unknown target property `target.{prop}`"
                    );
                    Ok(EvalOutcome::UnknownTarget)
                }
            }
            Self::Unary { op, expr } => match expr.eval_partial(env, target, ident_literals)? {
                EvalOutcome::UnknownTarget => Ok(EvalOutcome::UnknownTarget),
                EvalOutcome::Known(val) => match op {
                    TuneUnaryOp::Not => {
                        let b = val
                            .as_bool()
                            .ok_or_else(|| anyhow::anyhow!("`!` expects bool, found `{val}`"))?;
                        Ok(EvalOutcome::Known(TuneValue::Bool(!b)))
                    }
                    TuneUnaryOp::Neg => {
                        let n = val.as_int().ok_or_else(|| {
                            anyhow::anyhow!("unary `-` expects int, found `{val}`")
                        })?;
                        Ok(EvalOutcome::Known(TuneValue::Int(n.saturating_neg())))
                    }
                },
            },
            Self::Binary { op, lhs, rhs } => match op {
                TuneBinOp::And => {
                    let lv = lhs.eval_partial(env, target, ident_literals)?;
                    let rv = rhs.eval_partial(env, target, ident_literals)?;
                    match (lv, rv) {
                        (EvalOutcome::Known(TuneValue::Bool(false)), _)
                        | (_, EvalOutcome::Known(TuneValue::Bool(false))) => {
                            Ok(EvalOutcome::Known(TuneValue::Bool(false)))
                        }
                        (
                            EvalOutcome::Known(TuneValue::Bool(true)),
                            EvalOutcome::Known(TuneValue::Bool(true)),
                        ) => Ok(EvalOutcome::Known(TuneValue::Bool(true))),
                        (
                            EvalOutcome::Known(TuneValue::Bool(true)) | EvalOutcome::UnknownTarget,
                            EvalOutcome::UnknownTarget,
                        )
                        | (EvalOutcome::UnknownTarget, EvalOutcome::Known(TuneValue::Bool(true))) => {
                            Ok(EvalOutcome::UnknownTarget)
                        }
                        _ => bail!("`&&` requires boolean operands in `{self}`"),
                    }
                }
                TuneBinOp::Or => {
                    let lv = lhs.eval_partial(env, target, ident_literals)?;
                    let rv = rhs.eval_partial(env, target, ident_literals)?;
                    match (lv, rv) {
                        (EvalOutcome::Known(TuneValue::Bool(true)), _)
                        | (_, EvalOutcome::Known(TuneValue::Bool(true))) => {
                            Ok(EvalOutcome::Known(TuneValue::Bool(true)))
                        }
                        (
                            EvalOutcome::Known(TuneValue::Bool(false)),
                            EvalOutcome::Known(TuneValue::Bool(false)),
                        ) => Ok(EvalOutcome::Known(TuneValue::Bool(false))),
                        (
                            EvalOutcome::Known(TuneValue::Bool(false)) | EvalOutcome::UnknownTarget,
                            EvalOutcome::UnknownTarget,
                        )
                        | (
                            EvalOutcome::UnknownTarget,
                            EvalOutcome::Known(TuneValue::Bool(false)),
                        ) => Ok(EvalOutcome::UnknownTarget),
                        _ => bail!("`||` requires boolean operands in `{self}`"),
                    }
                }
                other => {
                    let lv = lhs.eval_partial(env, target, ident_literals)?;
                    let rv = rhs.eval_partial(env, target, ident_literals)?;
                    let (EvalOutcome::Known(l), EvalOutcome::Known(r)) = (lv, rv) else {
                        return Ok(EvalOutcome::UnknownTarget);
                    };
                    eval_binary_known(*other, &l, &r).map(EvalOutcome::Known)
                }
            },
        }
    }

    const fn precedence(&self) -> u8 {
        match self {
            Self::Lit { .. } | Self::Param { .. } | Self::TargetProp { .. } => 7,
            Self::Unary { .. } => 6,
            Self::Binary { op, .. } => op.precedence(),
        }
    }

    fn fmt_prec(&self, f: &mut fmt::Formatter<'_>, parent_prec: u8) -> fmt::Result {
        match self {
            Self::Lit { value } => write!(f, "{value}"),
            Self::Param { name } => f.write_str(name),
            Self::TargetProp { prop } => write!(f, "target.{prop}"),
            Self::Unary { op, expr } => {
                let sym = match op {
                    TuneUnaryOp::Not => "!",
                    TuneUnaryOp::Neg => "-",
                };
                f.write_str(sym)?;
                if expr.precedence() < 6 {
                    f.write_str("(")?;
                    expr.fmt_prec(f, 0)?;
                    f.write_str(")")
                } else {
                    expr.fmt_prec(f, 6)
                }
            }
            Self::Binary { op, lhs, rhs } => {
                let prec = op.precedence();
                let need_parens = prec < parent_prec;
                if need_parens {
                    f.write_str("(")?;
                }
                let lhs_min = if matches!(
                    op,
                    TuneBinOp::Eq
                        | TuneBinOp::Ne
                        | TuneBinOp::Lt
                        | TuneBinOp::Le
                        | TuneBinOp::Gt
                        | TuneBinOp::Ge
                ) {
                    prec + 1
                } else {
                    prec
                };
                let rhs_min = if matches!(
                    op,
                    TuneBinOp::Sub
                        | TuneBinOp::Div
                        | TuneBinOp::Mod
                        | TuneBinOp::Eq
                        | TuneBinOp::Ne
                        | TuneBinOp::Lt
                        | TuneBinOp::Le
                        | TuneBinOp::Gt
                        | TuneBinOp::Ge
                ) {
                    prec + 1
                } else {
                    prec
                };
                lhs.fmt_prec(f, lhs_min)?;
                write!(f, " {} ", op.symbol())?;
                rhs.fmt_prec(f, rhs_min)?;
                if need_parens {
                    f.write_str(")")?;
                }
                Ok(())
            }
        }
    }
}

impl fmt::Display for TuneExpr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.fmt_prec(f, 0)
    }
}

fn eval_binary_known(op: TuneBinOp, lhs: &TuneValue, rhs: &TuneValue) -> anyhow::Result<TuneValue> {
    match op {
        TuneBinOp::Add => Ok(TuneValue::Int(
            expect_int(lhs, "+")?.saturating_add(expect_int(rhs, "+")?),
        )),
        TuneBinOp::Sub => Ok(TuneValue::Int(
            expect_int(lhs, "-")?.saturating_sub(expect_int(rhs, "-")?),
        )),
        TuneBinOp::Mul => Ok(TuneValue::Int(
            expect_int(lhs, "*")?.saturating_mul(expect_int(rhs, "*")?),
        )),
        TuneBinOp::Div => {
            let l = expect_int(lhs, "/")?;
            let r = expect_int(rhs, "/")?;
            ensure!(r != 0, "division by zero in tune constraint");
            Ok(TuneValue::Int(l / r))
        }
        TuneBinOp::Mod => {
            let l = expect_int(lhs, "%")?;
            let r = expect_int(rhs, "%")?;
            ensure!(r != 0, "modulo by zero in tune constraint");
            Ok(TuneValue::Int(l % r))
        }
        TuneBinOp::Eq => Ok(TuneValue::Bool(lhs == rhs)),
        TuneBinOp::Ne => Ok(TuneValue::Bool(lhs != rhs)),
        TuneBinOp::Lt => Ok(TuneValue::Bool(
            expect_int(lhs, "<")? < expect_int(rhs, "<")?,
        )),
        TuneBinOp::Le => Ok(TuneValue::Bool(
            expect_int(lhs, "<=")? <= expect_int(rhs, "<=")?,
        )),
        TuneBinOp::Gt => Ok(TuneValue::Bool(
            expect_int(lhs, ">")? > expect_int(rhs, ">")?,
        )),
        TuneBinOp::Ge => Ok(TuneValue::Bool(
            expect_int(lhs, ">=")? >= expect_int(rhs, ">=")?,
        )),
        TuneBinOp::And | TuneBinOp::Or => unreachable!("boolean ops handled separately"),
    }
}

fn expect_int(val: &TuneValue, op: &str) -> anyhow::Result<i64> {
    val.as_int()
        .ok_or_else(|| anyhow::anyhow!("operator `{op}` expects integer operand, found `{val}`"))
}

/// Resolves a `target.<prop>` property on a [`TargetSpec`].
pub fn lookup_target_prop(target: &TargetSpec, prop: &str) -> anyhow::Result<TuneValue> {
    match prop {
        "max_smem" => Ok(TuneValue::Int(
            i64::try_from(target.max_smem_per_block).unwrap_or(i64::MAX),
        )),
        "sm_count" => Ok(TuneValue::Int(i64::from(target.sm_count))),
        "subgroup_size" => Ok(TuneValue::Int(i64::from(target.subgroup_size))),
        "l2_bytes" => Ok(TuneValue::Int(
            i64::try_from(target.l2_bytes).unwrap_or(i64::MAX),
        )),
        "reg_file_per_sm" => Ok(TuneValue::Int(i64::from(target.reg_file_per_sm))),
        "pdl_overlap" => Ok(TuneValue::Bool(target.pdl_overlap)),
        "native_fp4_mma" => Ok(TuneValue::Bool(target.native_fp4_mma)),
        "native_fp8_mma" => Ok(TuneValue::Bool(target.native_fp8_mma)),
        "cp_async" => Ok(TuneValue::Bool(target.cp_async)),
        "tma" => Ok(TuneValue::Bool(target.tma)),
        "unified_memory" => Ok(TuneValue::Bool(target.unified_memory)),
        "cooperative_matrix" => Ok(TuneValue::Bool(target.cooperative_matrix)),
        "arch" => Ok(TuneValue::Ident(target.arch.as_str().to_owned())),
        "id" => Ok(TuneValue::Ident(target.id.clone())),
        other => bail!(
            "unknown target property `target.{other}`; known properties: {}",
            KNOWN_TARGET_PROPS.join(", ")
        ),
    }
}

/// Single boolean `where <expr>;` constraint inside a [`TuneSpace`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct TuneConstraint {
    /// Boolean predicate expression.
    pub expr: TuneExpr,
}

impl TuneConstraint {
    /// Wraps a [`TuneExpr`] as a [`TuneConstraint`].
    #[must_use]
    pub const fn new(expr: TuneExpr) -> Self {
        Self { expr }
    }

    /// Names of the parameters and of the target properties in this constraint.
    /// Each list keeps the order of first use.
    #[must_use]
    pub fn references(&self) -> (Vec<String>, Vec<String>) {
        let mut names = Vec::new();
        self.expr.collect_params(&mut names);
        let mut props = Vec::new();
        self.expr.collect_target_props(&mut props);
        (names, props)
    }

    /// Evaluates whether this constraint is satisfied at `point` under optional `target`.
    #[must_use]
    pub fn is_satisfied(
        &self,
        env: &BTreeMap<String, TuneValue>,
        target: Option<&TargetSpec>,
        ident_literals: &BTreeSet<String>,
    ) -> bool {
        match self.expr.eval_partial(env, target, ident_literals) {
            Ok(EvalOutcome::Known(TuneValue::Bool(b))) => b,
            Ok(EvalOutcome::UnknownTarget) => true,
            Ok(EvalOutcome::Known(_)) | Err(_) => false,
        }
    }
}

impl fmt::Display for TuneConstraint {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.expr)
    }
}

/// Declarative kernel autotuning search space (`tune { ... }` block in `.lam`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TuneSpace {
    /// Tunable parameter declarations and discrete legal domains.
    #[serde(default)]
    pub params: Vec<TuneParam>,
    /// Legal-schedule boolean predicates referencing tune params, schedule fields, and `target.*`.
    #[serde(default)]
    pub constraints: Vec<TuneConstraint>,
}

/// First error in the definitions of a [`TuneSpace`]. Numbers are positions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TuneIssue {
    /// A parameter has a blank name.
    EmptyName(usize),
    /// A parameter repeats an earlier name.
    DuplicateParam(usize),
    /// A parameter has no values.
    NoValues(usize),
    /// A default is not one of the values.
    DefaultOutsideValues(usize),
    /// A constraint uses an unknown name.
    UnknownIdentifier {
        /// Position of the constraint.
        constraint: usize,
        /// Position in the names of [`TuneConstraint::references`].
        name: usize,
    },
    /// A constraint uses an unknown target property.
    UnknownTarget {
        /// Position of the constraint.
        constraint: usize,
        /// Position in the properties of [`TuneConstraint::references`].
        property: usize,
    },
}

impl TuneSpace {
    /// Returns `true` if no parameters and no constraints are declared.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.params.is_empty() && self.constraints.is_empty()
    }

    /// Total Cartesian product size across all declared parameters (`0` if empty).
    #[must_use]
    pub fn total_cartesian_size(&self) -> usize {
        if self.params.is_empty() {
            return 0;
        }
        self.params
            .iter()
            .fold(1usize, |acc, param| acc.saturating_mul(param.values.len()))
    }

    /// Collects all symbolic `Ident` values appearing in any parameter domain so constraints
    /// like `load != tma_bulk || target.tma` resolve `tma_bulk` cleanly without false errors.
    fn declared_ident_values(&self) -> BTreeSet<String> {
        let mut out = BTreeSet::new();
        for p in &self.params {
            for v in &p.values {
                if let TuneValue::Ident(s) = v {
                    out.insert(s.clone());
                }
            }
        }
        out
    }

    /// Validates parameter uniqueness, non-empty domains, defaults, and identifier hygiene
    /// across all `where` constraints.
    pub fn validate_definitions(&self, context_name: &str) -> anyhow::Result<()> {
        let Err(issue) = self.check_definitions() else {
            return Ok(());
        };
        match self.describe_issue(context_name, issue) {
            Some(message) => bail!(message),
            None => bail!("invalid tuning space decision"),
        }
    }

    fn check_definitions(&self) -> Result<(), TuneIssue> {
        let mut declared = BTreeSet::new();
        for (index, param) in self.params.iter().enumerate() {
            if param.name.trim().is_empty() {
                return Err(TuneIssue::EmptyName(index));
            }
            if !declared.insert(param.name.clone()) {
                return Err(TuneIssue::DuplicateParam(index));
            }
            if param.values.is_empty() {
                return Err(TuneIssue::NoValues(index));
            }
            if let Some(default) = &param.default
                && !param.values.contains(default)
            {
                return Err(TuneIssue::DefaultOutsideValues(index));
            }
        }
        declared.append(&mut self.declared_ident_values());
        for (constraint, rule) in self.constraints.iter().enumerate() {
            let (names, props) = rule.references();
            let unknown = names.iter().position(|name| {
                !declared.contains(name) && !KNOWN_SCHEDULE_FIELDS.contains(&name.as_str())
            });
            if let Some(name) = unknown {
                return Err(TuneIssue::UnknownIdentifier { constraint, name });
            }
            let unknown = props
                .iter()
                .position(|prop| !KNOWN_TARGET_PROPS.contains(&prop.as_str()));
            if let Some(property) = unknown {
                return Err(TuneIssue::UnknownTarget {
                    constraint,
                    property,
                });
            }
        }
        Ok(())
    }

    /// Diagnostic for an issue, or `None` when it names something that does not exist.
    #[must_use]
    pub fn describe_issue(&self, context_name: &str, issue: TuneIssue) -> Option<String> {
        let problem = match issue {
            TuneIssue::EmptyName(index) => {
                self.params.get(index)?;
                "tune parameter name must not be empty".to_owned()
            }
            TuneIssue::DuplicateParam(index) => {
                format!(
                    "duplicate tune parameter `{}`",
                    self.params.get(index)?.name
                )
            }
            TuneIssue::NoValues(index) => format!(
                "tune parameter `{}` must declare at least one value",
                self.params.get(index)?.name
            ),
            TuneIssue::DefaultOutsideValues(index) => {
                let param = self.params.get(index)?;
                format!(
                    "tune parameter `{}` default `{}` is not in its value list",
                    param.name,
                    param.default.as_ref()?
                )
            }
            TuneIssue::UnknownIdentifier { constraint, name } => {
                let rule = self.constraints.get(constraint)?;
                format!(
                    "unknown identifier `{}` in tune `where` constraint #{constraint} (`{rule}`)",
                    rule.references().0.get(name)?
                )
            }
            TuneIssue::UnknownTarget {
                constraint,
                property,
            } => format!(
                "unknown target property `target.{}` in tune `where` constraint #{constraint}; valid properties: {}",
                self.constraints
                    .get(constraint)?
                    .references()
                    .1
                    .get(property)?,
                KNOWN_TARGET_PROPS.join(", ")
            ),
        };
        Some(format!("kernel `{context_name}`: {problem}"))
    }

    /// Checks whether a candidate `point` lies in the parameter domains and satisfies all
    /// `where` constraints for `target`.
    #[must_use]
    pub fn validate_point(
        &self,
        point: &BTreeMap<String, TuneValue>,
        target: Option<&TargetSpec>,
    ) -> bool {
        self.validate_point_with_context(point, None, target)
    }

    /// Checks whether `point` satisfies all domains and `where` constraints, merging fallback
    /// schedule context bindings (`threads`, `smem`, etc.) for fields not overridden in `point`.
    #[must_use]
    pub fn validate_point_with_context(
        &self,
        point: &BTreeMap<String, TuneValue>,
        base_context: Option<&BTreeMap<String, TuneValue>>,
        target: Option<&TargetSpec>,
    ) -> bool {
        for param in &self.params {
            let Some(val) = point.get(&param.name) else {
                return false;
            };
            if !param.values.contains(val) {
                return false;
            }
        }
        let ident_lits = self.declared_ident_values();
        if let Some(ctx) = base_context {
            let mut merged = ctx.clone();
            for (k, v) in point {
                merged.insert(k.clone(), v.clone());
            }
            self.constraints
                .iter()
                .all(|c| c.is_satisfied(&merged, target, &ident_lits))
        } else {
            self.constraints
                .iter()
                .all(|c| c.is_satisfied(point, target, &ident_lits))
        }
    }

    /// Enumerates up to `max_points` legal schedule points that satisfy all declared `where`
    /// constraints under `target`.
    #[must_use]
    pub fn enumerate_valid(
        &self,
        target: Option<&TargetSpec>,
        max_points: usize,
    ) -> Vec<BTreeMap<String, TuneValue>> {
        self.enumerate_valid_with_context(None, target, max_points)
    }

    /// Enumerates up to `max_points` legal schedule points using optional fallback schedule
    /// context values (`threads`, `smem`, etc.) when evaluating constraints.
    #[must_use]
    pub fn enumerate_valid_with_context(
        &self,
        base_context: Option<&BTreeMap<String, TuneValue>>,
        target: Option<&TargetSpec>,
        max_points: usize,
    ) -> Vec<BTreeMap<String, TuneValue>> {
        if self.params.is_empty() || max_points == 0 {
            return Vec::new();
        }
        if self.params.iter().any(|p| p.values.is_empty()) {
            return Vec::new();
        }

        let ident_lits = self.declared_ident_values();
        let mut results = Vec::new();
        let mut current = BTreeMap::new();
        self.dfs_enumerate(
            0,
            &mut current,
            base_context,
            target,
            &ident_lits,
            max_points,
            &mut results,
        );
        results
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "Recursive backtracking DFS enumerating legal points with bounded output size."
    )]
    fn dfs_enumerate(
        &self,
        idx: usize,
        current: &mut BTreeMap<String, TuneValue>,
        base_context: Option<&BTreeMap<String, TuneValue>>,
        target: Option<&TargetSpec>,
        ident_lits: &BTreeSet<String>,
        max_points: usize,
        results: &mut Vec<BTreeMap<String, TuneValue>>,
    ) {
        if results.len() >= max_points {
            return;
        }
        if idx == self.params.len() {
            let ok = if let Some(ctx) = base_context {
                let mut merged = ctx.clone();
                for (k, v) in current.iter() {
                    merged.insert(k.clone(), v.clone());
                }
                self.constraints
                    .iter()
                    .all(|c| c.is_satisfied(&merged, target, ident_lits))
            } else {
                self.constraints
                    .iter()
                    .all(|c| c.is_satisfied(current, target, ident_lits))
            };
            if ok {
                results.push(current.clone());
            }
            return;
        }

        let param = &self.params[idx];
        for val in &param.values {
            current.insert(param.name.clone(), val.clone());
            self.dfs_enumerate(
                idx + 1,
                current,
                base_context,
                target,
                ident_lits,
                max_points,
                results,
            );
            if results.len() >= max_points {
                break;
            }
        }
        current.remove(&param.name);
    }
}

/// Builds a default schedule context map from a kernel's [`TileSchedule`] and [`KernelBody`]
/// so `where` constraints referencing `threads`, `smem`, `tile_m`, etc. evaluate accurately.
#[must_use]
pub fn schedule_context_for(
    schedule: &TileSchedule,
    body: &KernelBody,
) -> BTreeMap<String, TuneValue> {
    let mut ctx = BTreeMap::new();
    ctx.insert(
        "threads".to_owned(),
        TuneValue::Int(i64::from(schedule.block_threads)),
    );
    ctx.insert(
        "rows_per_warp".to_owned(),
        TuneValue::Int(i64::from(schedule.rows_per_warp)),
    );
    ctx.insert(
        "tile_m".to_owned(),
        TuneValue::Int(i64::from(schedule.tile_m)),
    );
    ctx.insert(
        "tile_n".to_owned(),
        TuneValue::Int(i64::from(schedule.tile_n)),
    );
    ctx.insert(
        "tile_k".to_owned(),
        TuneValue::Int(i64::from(schedule.tile_k)),
    );
    ctx.insert(
        "split_k".to_owned(),
        TuneValue::Int(i64::from(schedule.split_k)),
    );
    ctx.insert(
        "vec_bytes".to_owned(),
        TuneValue::Int(i64::from(schedule.vec_bytes)),
    );
    ctx.insert(
        "unroll".to_owned(),
        TuneValue::Int(i64::from(schedule.unroll)),
    );
    ctx.insert(
        "stages".to_owned(),
        TuneValue::Int(i64::from(schedule.stages)),
    );
    ctx.insert(
        "preload".to_owned(),
        TuneValue::Int(i64::from(schedule.preload_stages)),
    );
    ctx.insert(
        "min_blocks".to_owned(),
        TuneValue::Int(i64::from(schedule.occupancy.min_blocks_per_sm)),
    );
    if let Some(regs) = schedule.occupancy.max_registers {
        ctx.insert("max_regs".to_owned(), TuneValue::Int(i64::from(regs)));
    }
    let smem = schedule.estimate_smem_bytes(body);
    ctx.insert(
        "smem".to_owned(),
        TuneValue::Int(i64::try_from(smem).unwrap_or(i64::MAX)),
    );
    ctx
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_tune_space() -> TuneSpace {
        TuneSpace {
            params: vec![
                TuneParam {
                    name: "min_blocks".to_owned(),
                    values: vec![
                        TuneValue::Int(0),
                        TuneValue::Int(2),
                        TuneValue::Int(4),
                        TuneValue::Int(6),
                        TuneValue::Int(8),
                    ],
                    default: Some(TuneValue::Int(4)),
                },
                TuneParam {
                    name: "split_k".to_owned(),
                    values: vec![TuneValue::Int(1), TuneValue::Int(2), TuneValue::Int(4)],
                    default: None,
                },
                TuneParam {
                    name: "use_pdl".to_owned(),
                    values: vec![TuneValue::Bool(false), TuneValue::Bool(true)],
                    default: None,
                },
            ],
            constraints: vec![TuneConstraint::new(TuneExpr::binary(
                TuneBinOp::And,
                TuneExpr::binary(
                    TuneBinOp::Or,
                    TuneExpr::unary(TuneUnaryOp::Not, TuneExpr::param("use_pdl")),
                    TuneExpr::target_prop("pdl_overlap"),
                ),
                TuneExpr::binary(
                    TuneBinOp::Le,
                    TuneExpr::binary(
                        TuneBinOp::Mul,
                        TuneExpr::param("split_k"),
                        TuneExpr::lit(TuneValue::Int(16_384)),
                    ),
                    TuneExpr::target_prop("max_smem"),
                ),
            ))],
        }
    }

    #[test]
    fn tune_space_prunes_by_target_pdl_and_smem() {
        let space = sample_tune_space();
        space.validate_definitions("demo").expect("valid space");
        assert_eq!(space.total_cartesian_size(), 5 * 3 * 2);

        let rtx5090 = TargetSpec::from_preset("rtx5090").expect("rtx5090");
        let rtx4090 = TargetSpec::from_preset("rtx4090").expect("rtx4090");
        let metal = TargetSpec::from_preset("metal-m5-max").expect("metal-m5-max");

        // RTX 5090: pdl_overlap=true, max_smem=99 KiB -> all 30 points valid (4*16KiB=64KiB <= 99KiB)
        let pts_5090 = space.enumerate_valid(Some(&rtx5090), 100);
        assert_eq!(pts_5090.len(), 30);

        // RTX 4090: pdl_overlap=false, max_smem=99 KiB -> only use_pdl=false valid (15 points)
        let pts_4090 = space.enumerate_valid(Some(&rtx4090), 100);
        assert_eq!(pts_4090.len(), 15);
        assert!(
            pts_4090
                .iter()
                .all(|p| p["use_pdl"] == TuneValue::Bool(false))
        );

        // Metal M5 Max: pdl_overlap=false, max_smem=32 KiB -> split_k in {1, 2} & use_pdl=false (10 points)
        let pts_metal = space.enumerate_valid(Some(&metal), 100);
        assert_eq!(pts_metal.len(), 10);
        assert!(pts_metal.iter().all(|p| {
            p["use_pdl"] == TuneValue::Bool(false) && p["split_k"].as_int().unwrap_or(99) <= 2
        }));

        // Cap via max_points
        let capped = space.enumerate_valid(Some(&rtx5090), 4);
        assert_eq!(capped.len(), 4);

        // Individual point validation
        let mut p_bad = BTreeMap::new();
        p_bad.insert("min_blocks".to_owned(), TuneValue::Int(4));
        p_bad.insert("split_k".to_owned(), TuneValue::Int(4));
        p_bad.insert("use_pdl".to_owned(), TuneValue::Bool(true));
        assert!(space.validate_point(&p_bad, Some(&rtx5090)));
        assert!(!space.validate_point(&p_bad, Some(&rtx4090)));
        assert!(!space.validate_point(&p_bad, Some(&metal)));
    }

    #[test]
    fn validate_definitions_rejects_unknown_params_and_target_props() {
        let bad_param = TuneSpace {
            params: vec![TuneParam {
                name: "split_k".to_owned(),
                values: vec![TuneValue::Int(1)],
                default: None,
            }],
            constraints: vec![TuneConstraint::new(TuneExpr::binary(
                TuneBinOp::Gt,
                TuneExpr::param("nonexistent_knob"),
                TuneExpr::lit(TuneValue::Int(0)),
            ))],
        };
        let err = bad_param
            .validate_definitions("k")
            .expect_err("must reject unknown param");
        assert!(err.to_string().contains("nonexistent_knob"));

        let bad_target = TuneSpace {
            params: vec![TuneParam {
                name: "split_k".to_owned(),
                values: vec![TuneValue::Int(1)],
                default: None,
            }],
            constraints: vec![TuneConstraint::new(TuneExpr::binary(
                TuneBinOp::Gt,
                TuneExpr::param("split_k"),
                TuneExpr::target_prop("warp_magic"),
            ))],
        };
        let err2 = bad_target
            .validate_definitions("k")
            .expect_err("must reject unknown target prop");
        assert!(err2.to_string().contains("target.warp_magic"));
    }
}
