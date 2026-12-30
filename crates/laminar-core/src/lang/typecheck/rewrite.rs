//! Check `rewrite` definitions. A pattern becomes a list of steps in evaluation
//! order. Checkers report positions in that list.

use std::collections::{BTreeMap, BTreeSet};

use anyhow::{anyhow, bail};

use super::{
    super::{
        ParseError,
        graph_ast::{
            GraphAttrValue, PatternExpr, RewriteCmpOp, RewriteDef, RewriteGuard, RewriteParamType,
        },
        types::{DimExpr, TensorType, TypeMismatch},
    },
    check::OperatorRule as Rule,
};
use crate::dsl::{QuantEncoding, TuneIssue, TuneSpace};

/// An operator that can appear in a rewrite pattern.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PatternOp {
    /// `add(a, b)`
    Add,
    /// `sub(a, b)`
    Sub,
    /// `mul(a, b)`
    Mul,
    /// `silu_mul(a, b)`
    SiluMul,
    /// `swiglu(a, b)`
    Swiglu,
    /// `neg(x)`
    Neg,
    /// `silu(x)`
    Silu,
    /// `gelu(x)`
    Gelu,
    /// `rms_norm(x, w)`
    RmsNorm,
    /// `post_norm_add_rmsnorm(res, x, w_post[, w_next])`
    PostNorm,
    /// `linear(x, w[, bias])`
    Linear,
    /// `lm_head(x, w[, bias])`
    LmHead,
    /// `swiglu_linear(x, w_gate, w_up)`
    SwigluLinear,
    /// `cast_quant(x, dtype = enc)`
    CastQuant,
}

impl PatternOp {
    /// Find an operator by its name in a pattern.
    #[must_use]
    pub fn from_name(name: &str) -> Option<Self> {
        Some(match name {
            "add" => Self::Add,
            "sub" => Self::Sub,
            "mul" => Self::Mul,
            "silu_mul" => Self::SiluMul,
            "swiglu" => Self::Swiglu,
            "neg" => Self::Neg,
            "silu" => Self::Silu,
            "gelu" => Self::Gelu,
            "rms_norm" => Self::RmsNorm,
            "post_norm_add_rmsnorm" => Self::PostNorm,
            "linear" => Self::Linear,
            "lm_head" => Self::LmHead,
            "swiglu_linear" => Self::SwigluLinear,
            "cast_quant" => Self::CastQuant,
            _ => return None,
        })
    }
}

/// One step of evaluating a pattern with a stack of types.
#[derive(Clone, Debug)]
pub enum PatternStep<'a> {
    /// Push the type of a tensor variable.
    Variable(&'a str),
    /// Check the dimensions in the attributes of a call before its operands.
    Attributes {
        /// Name of the operator.
        op: &'a str,
        /// Name and value of each attribute that holds a dimension.
        dims: Vec<(&'a str, &'a DimExpr)>,
    },
    /// Replace the operands of a call with its result.
    Call {
        /// Name of the operator.
        op: &'a str,
        /// Number of operands.
        args: usize,
        /// All attributes.
        attrs: &'a BTreeMap<String, GraphAttrValue>,
    },
}

/// List the steps of a pattern in evaluation order.
#[must_use]
pub fn pattern_steps(pattern: &PatternExpr) -> Vec<PatternStep<'_>> {
    fn visit<'a>(pattern: &'a PatternExpr, steps: &mut Vec<PatternStep<'a>>) {
        match pattern {
            PatternExpr::Var(name) => steps.push(PatternStep::Variable(name)),
            PatternExpr::Call { op, args, attrs } => {
                let dims: Vec<_> = attrs
                    .iter()
                    .filter_map(|(key, value)| match value {
                        GraphAttrValue::Dim(dim) => Some((key.as_str(), dim)),
                        _ => None,
                    })
                    .collect();
                if !dims.is_empty() {
                    steps.push(PatternStep::Attributes { op, dims });
                }
                for arg in args {
                    visit(arg, steps);
                }
                steps.push(PatternStep::Call {
                    op,
                    args: args.len(),
                    attrs,
                });
            }
        }
    }
    let mut steps = Vec::new();
    visit(pattern, &mut steps);
    steps
}

/// List the comparisons in a guard from left to right. Every comparison must
/// hold for the declared types, even under `||`.
#[must_use]
pub fn guard_comparisons(guard: Option<&RewriteGuard>) -> Vec<&RewriteGuard> {
    let mut pending: Vec<_> = guard.into_iter().collect();
    let mut found = Vec::new();
    while let Some(guard) = pending.pop() {
        match guard {
            RewriteGuard::And(a, b) | RewriteGuard::Or(a, b) => pending.extend([&**b, &**a]),
            _ => found.push(guard),
        }
    }
    found
}

/// A definition checked against fixed rules.
#[derive(Clone, Copy, Debug)]
pub enum RuleRequest<'a> {
    /// A rewrite with its patterns and guard.
    Rewrite(&'a RewriteDef),
    /// Parameters and constraints of a tuning space.
    Tune(&'a TuneSpace),
}

/// Reply to a [`RuleRequest`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RuleDecision {
    /// Types of a rewrite, or its first error.
    Rewrite(RewriteTypes),
    /// First error in a tuning space.
    Tune(Result<(), TuneIssue>),
}

/// Injectable checker for rewrites and tuning spaces.
pub type RuleChecker<'a> = dyn Fn(RuleRequest<'_>) -> Result<RuleDecision, ParseError> + 'a;

/// Types inferred for both patterns of a rewrite.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RewriteTypes {
    /// Result of each [`PatternStep::Call`], first in `lhs` and then in `rhs`.
    /// After an error this ends with the last call that has a type.
    pub values: Vec<TensorType>,
    /// First error in checking order.
    pub issue: Option<RewriteIssue>,
}

/// First error in a rewrite. Steps count through `lhs` and then `rhs`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RewriteIssue {
    /// The tolerance is negative or not finite.
    Tolerance,
    /// A parameter repeats an earlier name.
    DuplicateParam(usize),
    /// A tensor parameter has no dimensions.
    EmptyShape(usize),
    /// The variable at this step is not a tensor parameter.
    UnboundTensor(usize),
    /// An attribute uses an unknown name.
    UnboundSymbol {
        /// Position of the attribute check.
        step: usize,
        /// Position among the attributes that hold a dimension.
        attribute: usize,
        /// The unknown name.
        name: String,
    },
    /// The call at this step breaks a rule of its operator.
    Rule(usize, Rule),
    /// Two operands of a call differ.
    Operands {
        /// Position of the call.
        step: usize,
        /// Position of the operand.
        actual: usize,
        /// Position of the operand it must match.
        expected: usize,
        /// First difference.
        mismatch: TypeMismatch,
    },
    /// `rhs` uses a name that neither `lhs` nor the parameters bind.
    UnboundResult(String),
    /// A guard tolerance is negative or not finite. Guards count comparisons.
    GuardTolerance(usize),
    /// A guard names something other than a tensor parameter.
    GuardUnbound(usize),
    /// A guard contradicts the declared type.
    GuardContradiction(usize),
    /// The patterns have different types.
    Result(TypeMismatch),
}

fn invalid() -> anyhow::Error {
    anyhow!("invalid rewrite checking decision")
}

pub(super) fn check_rewrite(
    rewrite: &RewriteDef,
    checker: Option<&RuleChecker<'_>>,
) -> anyhow::Result<TensorType> {
    let types = match checker {
        Some(check) => match check(RuleRequest::Rewrite(rewrite))? {
            RuleDecision::Rewrite(types) => types,
            RuleDecision::Tune(_) => return Err(invalid()),
        },
        None => infer(rewrite),
    };
    let report = Report::new(rewrite, &types.values);
    if let Some(issue) = types.issue {
        bail!(report.describe(&issue).ok_or_else(invalid)?);
    }
    let calls = report.steps.iter().filter(|step| is_call(step)).count();
    if types.values.len() != calls {
        return Err(invalid());
    }
    report.result(0..report.split).ok_or_else(invalid)
}

pub(super) fn check_tune(
    name: &str,
    tune: &TuneSpace,
    checker: Option<&RuleChecker<'_>>,
) -> anyhow::Result<()> {
    let Some(check) = checker else {
        return tune.validate_definitions(name);
    };
    let invalid = || anyhow!("invalid tuning space decision");
    match check(RuleRequest::Tune(tune))? {
        RuleDecision::Tune(Ok(())) => Ok(()),
        RuleDecision::Tune(Err(issue)) => {
            bail!(tune.describe_issue(name, issue).ok_or_else(invalid)?)
        }
        RuleDecision::Rewrite(_) => Err(invalid()),
    }
}

fn is_call(step: &PatternStep<'_>) -> bool {
    matches!(step, PatternStep::Call { .. })
}

fn is_tolerance(value: f64) -> bool {
    value.is_finite() && value >= 0.0
}

fn infer(rewrite: &RewriteDef) -> RewriteTypes {
    let mut values = Vec::new();
    let issue = infer_steps(rewrite, &mut values).err();
    RewriteTypes { values, issue }
}

fn symbols(dim: &DimExpr) -> Vec<String> {
    let mut names = Vec::new();
    dim.collect_syms(&mut names);
    names
}

fn infer_steps(rewrite: &RewriteDef, values: &mut Vec<TensorType>) -> Result<(), RewriteIssue> {
    if !is_tolerance(rewrite.max_abs_tol) {
        return Err(RewriteIssue::Tolerance);
    }
    let mut params = BTreeSet::new();
    let mut tensors = BTreeMap::new();
    let mut known = BTreeSet::new();
    for (index, param) in rewrite.params.iter().enumerate() {
        if !params.insert(param.name.as_str()) {
            return Err(RewriteIssue::DuplicateParam(index));
        }
        match &param.ty {
            RewriteParamType::Tensor { ty, .. } => {
                if ty.shape.is_empty() {
                    return Err(RewriteIssue::EmptyShape(index));
                }
                known.extend(ty.shape.iter().flat_map(symbols));
                tensors.insert(param.name.as_str(), ty);
            }
            RewriteParamType::Scalar(_) | RewriteParamType::Bool => {
                known.insert(param.name.clone());
            }
        }
    }

    let lhs = pattern_steps(&rewrite.lhs);
    let split = lhs.len();
    let mut used = BTreeSet::new();
    let mut stack: Vec<TensorType> = Vec::new();
    // Only attributes of `rhs` can add names without a parameter.
    let mut unbound = BTreeSet::new();
    let steps = lhs.into_iter().chain(pattern_steps(&rewrite.rhs));
    for (step, action) in steps.enumerate() {
        match action {
            PatternStep::Variable(name) => {
                let ty = tensors.get(name).ok_or(RewriteIssue::UnboundTensor(step))?;
                stack.push((*ty).clone());
            }
            PatternStep::Attributes { dims, .. } => {
                for (attribute, (_, dim)) in dims.iter().enumerate() {
                    for name in symbols(dim) {
                        if !known.contains(&name) {
                            return Err(RewriteIssue::UnboundSymbol {
                                step,
                                attribute,
                                name,
                            });
                        }
                        if step < split {
                            used.insert(name);
                        } else if !used.contains(&name) && !params.contains(name.as_str()) {
                            unbound.insert(name);
                        }
                    }
                }
            }
            PatternStep::Call { op, args, attrs } => {
                let operands = stack.split_off(stack.len() - args);
                let ty = infer_call(op, &operands, attrs).map_err(|broken| match broken {
                    Broken::Rule(rule) => RewriteIssue::Rule(step, rule),
                    Broken::Operands(actual, expected, mismatch) => RewriteIssue::Operands {
                        step,
                        actual,
                        expected,
                        mismatch,
                    },
                })?;
                values.push(ty.clone());
                stack.push(ty);
            }
        }
    }
    if let Some(name) = unbound.pop_first() {
        return Err(RewriteIssue::UnboundResult(name));
    }
    let comparisons = guard_comparisons(rewrite.guard.as_ref());
    for (index, comparison) in comparisons.into_iter().enumerate() {
        check_comparison(index, comparison, &tensors)?;
    }
    match stack[0].mismatch(&stack[1], &BTreeMap::new()) {
        Some(mismatch) => Err(RewriteIssue::Result(mismatch)),
        None => Ok(()),
    }
}

fn check_comparison(
    index: usize,
    comparison: &RewriteGuard,
    tensors: &BTreeMap<&str, &TensorType>,
) -> Result<(), RewriteIssue> {
    let declared = |name: &str| {
        let ty = tensors.get(name).copied();
        ty.ok_or(RewriteIssue::GuardUnbound(index))
    };
    let holds = match comparison {
        RewriteGuard::MaxAbsErrLe(tolerance) => {
            return if is_tolerance(*tolerance) {
                Ok(())
            } else {
                Err(RewriteIssue::GuardTolerance(index))
            };
        }
        RewriteGuard::DtypeCmp { var, eq, dtype } => (declared(var)?.dtype == *dtype) == *eq,
        RewriteGuard::RankCmp { var, op, rank } => {
            let actual = declared(var)?.rank();
            match op {
                RewriteCmpOp::Eq => actual == *rank,
                RewriteCmpOp::Ne => actual != *rank,
                RewriteCmpOp::Lt => actual < *rank,
                RewriteCmpOp::Le => actual <= *rank,
                RewriteCmpOp::Gt => actual > *rank,
                RewriteCmpOp::Ge => actual >= *rank,
            }
        }
        // `guard_comparisons` replaces these with their operands.
        RewriteGuard::And(..) | RewriteGuard::Or(..) => true,
    };
    if holds {
        Ok(())
    } else {
        Err(RewriteIssue::GuardContradiction(index))
    }
}

enum Broken {
    Rule(Rule),
    Operands(usize, usize, TypeMismatch),
}

impl From<Rule> for Broken {
    fn from(rule: Rule) -> Self {
        Self::Rule(rule)
    }
}

fn encoding(attrs: &BTreeMap<String, GraphAttrValue>, key: &str) -> Option<QuantEncoding> {
    match attrs.get(key) {
        Some(GraphAttrValue::Encoding(encoding)) => Some(*encoding),
        _ => None,
    }
}

fn infer_call(
    name: &str,
    args: &[TensorType],
    attrs: &BTreeMap<String, GraphAttrValue>,
) -> Result<TensorType, Broken> {
    use PatternOp as Op;

    let sizes = BTreeMap::new();
    let need = |ok: bool, rule: Rule| if ok { Ok(()) } else { Err(rule) };
    let same = |actual: usize, expected: usize| {
        let mismatch = args[actual].mismatch(&args[expected], &sizes);
        mismatch.map_or(Ok(()), |m| Err(Broken::Operands(actual, expected, m)))
    };
    let hidden = |x: &TensorType, dim: &DimExpr| {
        let last = x.shape.last().ok_or(Rule::Empty)?;
        need(last.equivalent(dim, &sizes), Rule::Hidden)
    };
    // Replace the last dimension of an operand that passed `hidden`.
    let resized = |x: &TensorType, dim: &DimExpr, dtype| {
        let mut shape = x.shape[..x.rank() - 1].to_vec();
        shape.push(dim.clone());
        TensorType::new(shape, dtype)
    };
    Ok(
        match (PatternOp::from_name(name).ok_or(Rule::Unknown)?, args) {
            (Op::Add | Op::Sub | Op::Mul | Op::SiluMul | Op::Swiglu, [a, _]) => {
                same(0, 1)?;
                a.clone()
            }
            (Op::Neg | Op::Silu | Op::Gelu, [x]) => x.clone(),
            (Op::RmsNorm, [x, w]) => {
                need(w.rank() == 1, Rule::Rank)?;
                hidden(x, &w.shape[0])?;
                x.clone()
            }
            (Op::PostNorm, [res, x, w, next @ ..]) if next.len() <= 1 => {
                same(0, 1)?;
                need(w.rank() == 1, Rule::Rank)?;
                hidden(x, &w.shape[0])?;
                if !next.is_empty() {
                    same(3, 2)?;
                }
                res.clone()
            }
            (Op::Linear | Op::LmHead, [x, w] | [x, w, _]) => {
                need(x.rank() >= 2 && w.rank() == 2, Rule::Rank)?;
                hidden(x, &w.shape[1])?;
                let dtype = encoding(attrs, "out_dtype").unwrap_or(x.dtype);
                resized(x, &w.shape[0], dtype)
            }
            (Op::SwigluLinear, [x, gate, up]) => {
                need(gate.rank() == 2 && up.rank() == 2, Rule::Rank)?;
                same(1, 2)?;
                hidden(x, &gate.shape[1])?;
                resized(x, &gate.shape[0], x.dtype)
            }
            (Op::CastQuant, [x]) => {
                let dtype = encoding(attrs, "dtype").ok_or(Rule::Attribute)?;
                TensorType::new(x.shape.clone(), dtype)
            }
            _ => return Err(Rule::Args.into()),
        },
    )
}

struct Report<'a> {
    rewrite: &'a RewriteDef,
    steps: Vec<PatternStep<'a>>,
    /// Number of steps in `lhs`.
    split: usize,
    values: &'a [TensorType],
}

impl<'a> Report<'a> {
    fn new(rewrite: &'a RewriteDef, values: &'a [TensorType]) -> Self {
        let mut steps = pattern_steps(&rewrite.lhs);
        let split = steps.len();
        steps.extend(pattern_steps(&rewrite.rhs));
        Self {
            rewrite,
            steps,
            split,
            values,
        }
    }

    fn declared(&self, name: &str) -> Option<&'a TensorType> {
        let param = self.rewrite.params.iter().find(|p| p.name == name)?;
        match &param.ty {
            RewriteParamType::Tensor { ty, .. } => Some(ty),
            _ => None,
        }
    }

    /// Types on the stack after the steps in this range.
    fn stack(&self, steps: std::ops::Range<usize>) -> Option<Vec<&'a TensorType>> {
        let skipped = self.steps[..steps.start].iter().filter(|s| is_call(s));
        let mut values = self.values.get(skipped.count()..)?.iter();
        let mut stack = Vec::new();
        for step in &self.steps[steps] {
            match step {
                PatternStep::Variable(name) => stack.push(self.declared(name)?),
                PatternStep::Attributes { .. } => {}
                PatternStep::Call { args, .. } => {
                    stack.truncate(stack.len().checked_sub(*args)?);
                    stack.push(values.next()?);
                }
            }
        }
        Some(stack)
    }

    fn result(&self, steps: std::ops::Range<usize>) -> Option<TensorType> {
        self.stack(steps)?.pop().cloned()
    }

    /// The call at this step with its operands and the start of its message.
    fn call(&self, step: usize) -> Option<(String, &'a str, Vec<&'a TensorType>)> {
        let PatternStep::Call { op, args, .. } = self.steps.get(step)? else {
            return None;
        };
        let start = if step < self.split { 0 } else { self.split };
        let mut stack = self.stack(start..step)?;
        let operands = stack.split_off(stack.len().checked_sub(*args)?);
        Some((format!("{} op `{op}`", self.side(step)), op, operands))
    }

    fn side(&self, step: usize) -> String {
        let side = if step < self.split { "lhs" } else { "rhs" };
        format!("rewrite `{}` ({side})", self.rewrite.name)
    }

    fn describe(&self, issue: &RewriteIssue) -> Option<String> {
        let rewrite = self.rewrite;
        let name = &rewrite.name;
        Some(match issue {
            RewriteIssue::Tolerance => format!(
                "rewrite `{name}`: max_abs_tol must be finite and >= 0.0, found {}",
                rewrite.max_abs_tol
            ),
            RewriteIssue::DuplicateParam(index) => format!(
                "rewrite `{name}`: duplicate parameter `{}`",
                rewrite.params.get(*index)?.name
            ),
            RewriteIssue::EmptyShape(index) => format!(
                "rewrite `{name}`: tensor parameter `{}` has empty shape `[]`",
                rewrite.params.get(*index)?.name
            ),
            RewriteIssue::UnboundTensor(step) => {
                let PatternStep::Variable(variable) = self.steps.get(*step)? else {
                    return None;
                };
                format!("{}: unbound tensor variable `{variable}`", self.side(*step))
            }
            RewriteIssue::UnboundSymbol {
                step,
                attribute,
                name,
            } => {
                let PatternStep::Attributes { op, dims } = self.steps.get(*step)? else {
                    return None;
                };
                let (key, _) = dims.get(*attribute)?;
                format!(
                    "{}: attribute `{key}` on `{op}` references unbound symbol `{name}`",
                    self.side(*step)
                )
            }
            RewriteIssue::Rule(step, rule) => self.rule(*step, *rule)?,
            RewriteIssue::Operands {
                step,
                actual,
                expected,
                mismatch,
            } => {
                let (context, op, args) = self.call(*step)?;
                let label = match (PatternOp::from_name(op)?, actual, expected) {
                    (PatternOp::PostNorm, 0, 1) => ": res vs x mismatch",
                    (PatternOp::PostNorm, 3, 2) => ": w_next mismatch",
                    (PatternOp::SwigluLinear, 1, 2) => ": w_gate vs w_up mismatch",
                    (_, 0, 1) => "",
                    _ => return None,
                };
                let problem = args
                    .get(*actual)?
                    .describe(args.get(*expected)?, *mismatch)?;
                format!("{context}{label}: {problem}")
            }
            RewriteIssue::UnboundResult(variable) => {
                format!("rewrite `{name}`: rhs references unbound variable `{variable}`")
            }
            RewriteIssue::GuardTolerance(index)
            | RewriteIssue::GuardUnbound(index)
            | RewriteIssue::GuardContradiction(index) => {
                let comparisons = guard_comparisons(rewrite.guard.as_ref());
                let problem = self.guard(issue, comparisons.get(*index)?)?;
                format!("rewrite `{name}`: guard {problem}")
            }
            RewriteIssue::Result(mismatch) => {
                let lhs = self.result(0..self.split)?;
                let rhs = self.result(self.split..self.steps.len())?;
                format!(
                    "rewrite `{name}` lhs vs rhs type mismatch: {}",
                    lhs.describe(&rhs, *mismatch)?
                )
            }
        })
    }

    fn guard(&self, issue: &RewriteIssue, comparison: &RewriteGuard) -> Option<String> {
        use RewriteIssue as I;

        Some(match (issue, comparison) {
            (I::GuardTolerance(_), RewriteGuard::MaxAbsErrLe(tolerance)) => {
                format!("`max_abs_err <= {tolerance}` must be finite and >= 0")
            }
            (
                I::GuardUnbound(_),
                RewriteGuard::DtypeCmp { var, .. } | RewriteGuard::RankCmp { var, .. },
            ) => format!("references unbound tensor variable `{var}`"),
            (I::GuardContradiction(_), RewriteGuard::DtypeCmp { var, eq, dtype }) => {
                let op = if *eq { "==" } else { "!=" };
                let ty = self.declared(var)?;
                format!("`dtype({var}) {op} {dtype}` contradicts declared type `{ty}`")
            }
            (I::GuardContradiction(_), RewriteGuard::RankCmp { var, op, rank }) => format!(
                "`rank({var}) {} {rank}` contradicts declared rank {}",
                op.as_str(),
                self.declared(var)?.rank()
            ),
            _ => return None,
        })
    }

    fn rule(&self, step: usize, rule: Rule) -> Option<String> {
        use PatternOp as Op;

        let (context, name, args) = self.call(step)?;
        let Some(op) = PatternOp::from_name(name) else {
            return (rule == Rule::Unknown)
                .then(|| format!("{context}: unsupported pattern operator `{name}`"));
        };
        let problem = match (rule, op) {
            (Rule::Args, Op::Add | Op::Sub | Op::Mul | Op::SiluMul | Op::Swiglu) => {
                "expects 2 tensor args"
            }
            (Rule::Args, Op::Neg | Op::Silu | Op::Gelu) => "expects 1 tensor arg",
            (Rule::Args, Op::RmsNorm) => "expects 2 args (x, w)",
            (Rule::Args, Op::PostNorm) => {
                "expects 3 args (res, x, w_post) or 4 args (res, x, w_post, w_next)"
            }
            (Rule::Args, Op::Linear | Op::LmHead) => "expects 2 or 3 args (x, w[, bias])",
            (Rule::Args, Op::SwigluLinear) => "expects 3 args (x, w_gate, w_up)",
            (Rule::Args, Op::CastQuant) => "expects 1 arg",
            (Rule::Rank, Op::RmsNorm | Op::PostNorm) => "weight must be rank-1 `[H]`",
            (Rule::Rank, Op::Linear | Op::LmHead) => "expects x rank >= 2 and weight `[N, K]`",
            (Rule::Rank, Op::SwigluLinear) => "weights must be `[I, H]`",
            (Rule::Attribute, Op::CastQuant) => "requires `dtype = <enc>`",
            (Rule::Hidden, op) => {
                let (label, x, w, axis) = match op {
                    Op::RmsNorm => ("hidden dim", 0, 1, 0),
                    Op::PostNorm => ("hidden dim", 1, 2, 0),
                    Op::Linear | Op::LmHead => ("inner dim K", 0, 1, 1),
                    Op::SwigluLinear => ("hidden dim", 0, 1, 1),
                    _ => return None,
                };
                return Some(format!(
                    "{context}: {label} mismatch: x has `{}`, weight has `{}`",
                    args.get(x)?.shape.last()?,
                    args.get(w)?.shape.get(axis)?
                ));
            }
            // Parameters and results always have at least one dimension.
            _ => return None,
        };
        Some(format!("{context}: {problem}"))
    }
}
