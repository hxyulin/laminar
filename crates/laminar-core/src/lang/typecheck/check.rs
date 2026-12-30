//! Check graphs and intrinsic kernels. A checker reports positions in the
//! definition. The driver turns them into diagnostics.

use std::collections::{BTreeMap, BTreeSet};

use anyhow::{anyhow, bail};

use super::{
    super::{
        ParseError,
        graph_ast::{GraphAttrValue, GraphDef, GraphStmt},
        types::{DimExpr, DimParam, TensorType, TypeMismatch},
    },
    CheckedGraph,
};
use crate::dsl::{ArgRole, CustomKernelOp, KernelAbi, KernelArgSpec, QuantEncoding};

/// A builtin graph operator. These names take precedence over kernels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GraphOp {
    /// `embed(tokens, weight)`
    Embed,
    /// `rms_norm(x, weight)`
    RmsNorm,
    /// `linear(x, weight[, bias])`
    Linear,
    /// `lm_head(x, weight[, bias])`
    LmHead,
    /// `swiglu_linear(x, w_gate, w_up)`
    SwigluLinear,
    /// `silu_mul(a, b)`
    SiluMul,
    /// `add(a, b)`
    Add,
    /// `mul(a, b)`
    Mul,
    /// `gelu(x)`
    Gelu,
    /// `all_reduce(x)`
    AllReduce,
    /// `cast_quant(x, dtype = enc)`
    CastQuant,
    /// `rope(q, k)`
    Rope,
    /// `sdpa(q, k, v, kv_cache)`
    Sdpa,
    /// `qsa(q, k, v, kv_cache)`
    Qsa,
    /// `gdn_recurrent(qkv, state)`
    GdnRecurrent,
    /// `conv1d(x, weight, conv_state)`
    Conv1d,
    /// `moe_route(x, router_weight, top_k = dim)`
    MoeRoute,
    /// `moe_experts(x, topk_ids, topk_w, gate_up_w, down_w)`
    MoeExperts,
    /// `sample(logits)`
    Sample,
}

impl GraphOp {
    /// Find a builtin operator by its name in a graph.
    #[must_use]
    pub fn from_name(name: &str) -> Option<Self> {
        Some(match name {
            "embed" => Self::Embed,
            "rms_norm" => Self::RmsNorm,
            "linear" => Self::Linear,
            "lm_head" => Self::LmHead,
            "swiglu_linear" => Self::SwigluLinear,
            "silu_mul" => Self::SiluMul,
            "add" => Self::Add,
            "mul" => Self::Mul,
            "gelu" => Self::Gelu,
            "all_reduce" => Self::AllReduce,
            "cast_quant" => Self::CastQuant,
            "rope" => Self::Rope,
            "sdpa" => Self::Sdpa,
            "qsa" => Self::Qsa,
            "gdn_recurrent" => Self::GdnRecurrent,
            "conv1d" => Self::Conv1d,
            "moe_route" => Self::MoeRoute,
            "moe_experts" => Self::MoeExperts,
            "sample" => Self::Sample,
            _ => return None,
        })
    }
}

/// A definition to check.
#[derive(Clone, Copy, Debug)]
pub enum CheckRequest<'a> {
    /// A graph, and the interface of the kernel called by each statement.
    /// Builtin operators and unknown kernels have none.
    Graph(&'a GraphDef, &'a [Option<KernelAbi>]),
    /// Dimensions and parameters of an intrinsic kernel.
    Kernel(&'a CustomKernelOp),
}

/// Reply to a [`CheckRequest`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CheckDecision {
    /// Types of a graph, or its first error.
    Graph(GraphTypes),
    /// First error in a kernel.
    Kernel(Result<(), KernelIssue>),
}

/// Types inferred for a graph.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GraphTypes {
    /// Results of each statement. After an error this ends with the last
    /// statement that has inferred types.
    pub values: Vec<Vec<TensorType>>,
    /// First error in checking order.
    pub issue: Option<GraphIssue>,
}

/// A type written in a graph.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TypeSite {
    /// Type of an input.
    Input(usize),
    /// Type of an output in the signature.
    Output(usize),
    /// Annotation of a binding, by statement and position.
    Binding(usize, usize),
}

/// Two types that must match.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MatchSite {
    /// Operands of a statement, or both weights of `swiglu_linear`.
    Operands(usize),
    /// An inferred type and its annotation, by statement and position.
    Binding(usize, usize),
    /// A returned value and the output it fills.
    Return(usize),
}

/// A broken operator rule.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OperatorRule {
    /// Wrong number of arguments.
    Args,
    /// Wrong number of dimensions.
    Rank,
    /// The inner dimensions differ.
    Hidden,
    /// The first operand has no dimensions.
    Empty,
    /// A required attribute is missing.
    Attribute,
    /// Expert indices or weights have the wrong encoding.
    ExpertTypes,
    /// Neither an operator nor a kernel has this name.
    Unknown,
    /// Wrong number of kernel inputs.
    KernelArgs,
    /// Encoding of the kernel input at this position.
    KernelDtype(usize),
}

/// First error in a graph. Numbers are positions in the definition.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GraphIssue {
    /// A dimension parameter repeats an earlier name.
    DuplicateDim(usize),
    /// A dimension parameter defaults to zero.
    ZeroDefault(usize),
    /// An input repeats an earlier name.
    DuplicateInput(usize),
    /// A type has no dimensions.
    EmptyShape(TypeSite),
    /// A type uses a dimension without a declaration.
    Undeclared(TypeSite, String),
    /// A statement uses a value before its definition.
    UndefinedValue {
        /// Position of the statement.
        stmt: usize,
        /// Position of the argument.
        arg: usize,
    },
    /// A statement breaks a rule of its operator.
    Rule(usize, OperatorRule),
    /// A statement binds the wrong number of results.
    BindingCount(usize),
    /// Two types differ.
    Mismatch(MatchSite, TypeMismatch),
    /// A binding repeats an earlier name.
    DuplicateBinding {
        /// Position of the statement.
        stmt: usize,
        /// Position of the binding.
        binding: usize,
    },
    /// The number of returned values differs from the signature.
    ReturnArity,
    /// A returned value has no definition.
    UndefinedReturn(usize),
}

/// First error in an intrinsic kernel. Numbers are positions in the definition.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum KernelIssue {
    /// A dimension parameter repeats an earlier name.
    DuplicateDim(usize),
    /// A dimension parameter defaults to zero.
    ZeroDefault(usize),
    /// A buffer repeats an earlier name.
    DuplicateArg(usize),
    /// A buffer has an empty shape.
    EmptyShape(usize),
    /// A shape uses a dimension without a declaration.
    Undeclared {
        /// Position of the buffer.
        arg: usize,
        /// Position of the dimension.
        dim: usize,
        /// Name of the missing dimension.
        name: String,
    },
    /// A dimension of a buffer is zero, by buffer and position.
    ZeroDim(usize, usize),
    /// The inner dimension does not hold whole quantization groups.
    Indivisible(usize),
    /// A scalar repeats the name of another parameter.
    DuplicateScalar(usize),
    /// A grid axis uses an unknown name.
    UndeclaredGrid(usize, String),
    /// A grid axis is zero.
    ZeroGrid(usize),
}

/// Injectable checker for graphs and intrinsic kernels.
pub type TypeChecker<'a> = dyn Fn(CheckRequest<'_>) -> Result<CheckDecision, ParseError> + 'a;

type Defaults = BTreeMap<String, u64>;

fn invalid() -> anyhow::Error {
    anyhow!("invalid type checking decision")
}

pub(super) fn check_graph(
    graph: &GraphDef,
    mut lookup: impl FnMut(&str) -> Option<KernelAbi>,
    checker: Option<&TypeChecker<'_>>,
) -> anyhow::Result<CheckedGraph> {
    let abis: Vec<_> = graph
        .stmts
        .iter()
        .map(|stmt| match GraphOp::from_name(&stmt.op) {
            Some(_) => None,
            None => lookup(&stmt.op),
        })
        .collect();
    let types = match checker {
        Some(check) => match check(CheckRequest::Graph(graph, &abis))? {
            CheckDecision::Graph(types) => types,
            CheckDecision::Kernel(_) => return Err(invalid()),
        },
        None => infer_graph(graph, &abis),
    };
    if types.values.len() > graph.stmts.len() {
        return Err(invalid());
    }
    let mut env: BTreeMap<_, _> = graph
        .inputs
        .iter()
        .map(|input| (input.name.clone(), input.ty.clone()))
        .collect();
    if let Some(issue) = types.issue {
        // The last statement may have failed before binding its results.
        let bound = types.values.iter().zip(&graph.stmts);
        env.extend(bound.flat_map(|(values, stmt)| bind(stmt, values)));
        let message = GraphReport {
            graph,
            abis: &abis,
            values: &types.values,
            env: &env,
        }
        .describe(&issue);
        bail!(message.ok_or_else(invalid)?);
    }
    if types.values.len() != graph.stmts.len() {
        return Err(invalid());
    }
    for (stmt, values) in graph.stmts.iter().zip(&types.values) {
        if stmt.bindings.len() != values.len() {
            return Err(invalid());
        }
        env.extend(bind(stmt, values));
    }
    Ok(CheckedGraph {
        def: graph.clone(),
        env,
        defaults: defaults(&graph.dim_params),
    })
}

fn bind<'a>(
    stmt: &'a GraphStmt,
    values: &'a [TensorType],
) -> impl Iterator<Item = (String, TensorType)> + 'a {
    let names = stmt.bindings.iter().map(|(name, _)| name.clone());
    names.zip(values.iter().cloned())
}

pub(super) fn check_kernel(
    name: &str,
    kernel: &CustomKernelOp,
    checker: Option<&TypeChecker<'_>>,
) -> anyhow::Result<()> {
    let result = match checker {
        Some(check) => match check(CheckRequest::Kernel(kernel))? {
            CheckDecision::Kernel(result) => result,
            CheckDecision::Graph(_) => return Err(invalid()),
        },
        None => infer_kernel(kernel),
    };
    if let Err(issue) = result {
        bail!(describe_kernel(name, kernel, &issue).ok_or_else(invalid)?);
    }
    Ok(())
}

fn defaults(params: &[DimParam]) -> Defaults {
    let known = params
        .iter()
        .filter_map(|p| Some((p.name.clone(), p.default?)));
    known.collect()
}

/// Problem with a dimension parameter, shared by graphs and kernels.
enum DimIssue {
    Duplicate(usize),
    Zero(usize),
}

fn check_dims(params: &[DimParam]) -> Result<BTreeSet<&str>, DimIssue> {
    let mut names = BTreeSet::new();
    for (index, param) in params.iter().enumerate() {
        if !names.insert(param.name.as_str()) {
            return Err(DimIssue::Duplicate(index));
        }
        if param.default == Some(0) {
            return Err(DimIssue::Zero(index));
        }
    }
    Ok(names)
}

fn undeclared(dim: &DimExpr, declared: impl Fn(&str) -> bool) -> Option<String> {
    let mut names = Vec::new();
    dim.collect_syms(&mut names);
    names.into_iter().find(|name| !declared(name))
}

fn infer_kernel(kernel: &CustomKernelOp) -> Result<(), KernelIssue> {
    let declared = check_dims(&kernel.dim_params).map_err(|issue| match issue {
        DimIssue::Duplicate(index) => KernelIssue::DuplicateDim(index),
        DimIssue::Zero(index) => KernelIssue::ZeroDefault(index),
    })?;
    let defaults = defaults(&kernel.dim_params);
    let mut names = BTreeSet::new();
    for (index, arg) in kernel.args.iter().enumerate() {
        if !names.insert(arg.name.as_str()) {
            return Err(KernelIssue::DuplicateArg(index));
        }
        let Some(shape) = &arg.shape else {
            continue;
        };
        let last = shape.last().ok_or(KernelIssue::EmptyShape(index))?;
        for (axis, dim) in shape.iter().enumerate() {
            if let Some(name) = undeclared(dim, |name| declared.contains(name)) {
                return Err(KernelIssue::Undeclared {
                    arg: index,
                    dim: axis,
                    name,
                });
            }
            if dim.eval(&defaults).is_ok_and(|size| size == 0) {
                return Err(KernelIssue::ZeroDim(index, axis));
            }
        }
        // A division already describes a packed buffer in physical units.
        if !matches!(last, DimExpr::Div(..))
            && let Some(group) = arg.encoding.group_size()
            && let Ok(size) = last.eval(&defaults)
            && size % group as u64 != 0
        {
            return Err(KernelIssue::Indivisible(index));
        }
    }
    let mut scalars = BTreeSet::new();
    for (index, (_, name)) in kernel.scalar_params.iter().enumerate() {
        if !names.insert(name) {
            return Err(KernelIssue::DuplicateScalar(index));
        }
        scalars.insert(name.as_str());
    }
    for (axis, dim) in kernel.grid_sym.iter().flatten().enumerate() {
        let known = |name: &str| declared.contains(name) || scalars.contains(name);
        if let Some(name) = undeclared(dim, known) {
            return Err(KernelIssue::UndeclaredGrid(axis, name));
        }
        if dim.eval(&defaults).is_ok_and(|size| size == 0) {
            return Err(KernelIssue::ZeroGrid(axis));
        }
    }
    Ok(())
}

fn describe_kernel(name: &str, kernel: &CustomKernelOp, issue: &KernelIssue) -> Option<String> {
    let problem = match issue {
        KernelIssue::DuplicateDim(index) => format!(
            "duplicate symbolic dimension parameter `{}`",
            kernel.dim_params.get(*index)?.name
        ),
        KernelIssue::ZeroDefault(index) => format!(
            "symbolic dimension `{}` default must be > 0",
            kernel.dim_params.get(*index)?.name
        ),
        KernelIssue::DuplicateArg(index) => {
            format!(
                "duplicate parameter name `{}`",
                kernel.args.get(*index)?.name
            )
        }
        KernelIssue::EmptyShape(index) => format!(
            "tensor argument `{}` has an empty shape `[]`",
            kernel.args.get(*index)?.name
        ),
        KernelIssue::Undeclared { arg, dim, name } => format!(
            "undeclared symbolic dimension `{name}` in argument `{}` dim {dim}",
            kernel.args.get(*arg)?.name
        ),
        KernelIssue::ZeroDim(index, axis) => {
            let arg = kernel.args.get(*index)?;
            let dim = arg.shape.as_ref()?.get(*axis)?;
            format!(
                "argument `{}` dim {axis} (`{dim}`) evaluates to 0",
                arg.name
            )
        }
        KernelIssue::Indivisible(index) => {
            let arg = kernel.args.get(*index)?;
            let dim = arg.shape.as_ref()?.last()?;
            let size = dim.eval(&defaults(&kernel.dim_params)).ok()?;
            let group = arg.encoding.group_size()?;
            format!(
                "argument `{}` has encoding `{}` (group size {group}), but inner dim `{dim}` = {size} is not divisible by {group}",
                arg.name, arg.encoding
            )
        }
        KernelIssue::DuplicateScalar(index) => format!(
            "duplicate scalar parameter name `{}`",
            kernel.scalar_params.get(*index)?.1
        ),
        KernelIssue::UndeclaredGrid(axis, name) => format!(
            "undeclared symbol `{name}` in grid axis {axis} (`{}`)",
            kernel.grid_sym.as_ref()?.get(*axis)?
        ),
        KernelIssue::ZeroGrid(axis) => format!(
            "grid axis {axis} (`{}`) evaluates to 0",
            kernel.grid_sym.as_ref()?.get(*axis)?
        ),
    };
    Some(format!("kernel `{name}`: {problem}"))
}

fn infer_graph(graph: &GraphDef, abis: &[Option<KernelAbi>]) -> GraphTypes {
    let mut values = Vec::with_capacity(graph.stmts.len());
    let issue = infer_statements(graph, abis, &mut values).err();
    GraphTypes { values, issue }
}

fn infer_statements(
    graph: &GraphDef,
    abis: &[Option<KernelAbi>],
    values: &mut Vec<Vec<TensorType>>,
) -> Result<(), GraphIssue> {
    let declared = check_dims(&graph.dim_params).map_err(|issue| match issue {
        DimIssue::Duplicate(index) => GraphIssue::DuplicateDim(index),
        DimIssue::Zero(index) => GraphIssue::ZeroDefault(index),
    })?;
    let defaults = defaults(&graph.dim_params);
    let check = |ty: &TensorType, site| {
        if ty.shape.is_empty() {
            return Err(GraphIssue::EmptyShape(site));
        }
        let mut names = ty
            .shape
            .iter()
            .filter_map(|dim| undeclared(dim, |name| declared.contains(name)));
        match names.next() {
            Some(name) => Err(GraphIssue::Undeclared(site, name)),
            None => Ok(()),
        }
    };

    let mut env = BTreeMap::new();
    for (index, input) in graph.inputs.iter().enumerate() {
        check(&input.ty, TypeSite::Input(index))?;
        if env.insert(input.name.as_str(), input.ty.clone()).is_some() {
            return Err(GraphIssue::DuplicateInput(index));
        }
    }
    for (index, ty) in graph.outputs.iter().enumerate() {
        check(ty, TypeSite::Output(index))?;
    }
    for (index, (stmt, abi)) in graph.stmts.iter().zip(abis).enumerate() {
        let args = stmt
            .args
            .iter()
            .enumerate()
            .map(|(arg, name)| {
                let undefined = GraphIssue::UndefinedValue { stmt: index, arg };
                env.get(name.as_str()).ok_or(undefined)
            })
            .collect::<Result<Vec<_>, _>>()?;
        let inferred = match GraphOp::from_name(&stmt.op) {
            Some(op) => infer_operator(op, stmt, &args, &defaults),
            None => infer_call(abi.as_ref(), &args).map_err(Broken::Rule),
        }
        .map_err(|broken| match broken {
            Broken::Rule(rule) => GraphIssue::Rule(index, rule),
            Broken::Operands(mismatch) => {
                GraphIssue::Mismatch(MatchSite::Operands(index), mismatch)
            }
        })?;
        values.push(inferred.clone());
        if inferred.len() != stmt.bindings.len() {
            return Err(GraphIssue::BindingCount(index));
        }
        for (binding, ((name, annotation), ty)) in stmt.bindings.iter().zip(inferred).enumerate() {
            if let Some(expected) = annotation {
                check(expected, TypeSite::Binding(index, binding))?;
                if let Some(mismatch) = ty.mismatch(expected, &defaults) {
                    let site = MatchSite::Binding(index, binding);
                    return Err(GraphIssue::Mismatch(site, mismatch));
                }
            }
            if env.insert(name, ty).is_some() {
                return Err(GraphIssue::DuplicateBinding {
                    stmt: index,
                    binding,
                });
            }
        }
    }
    if graph.return_values.len() != graph.outputs.len() {
        return Err(GraphIssue::ReturnArity);
    }
    for (index, (name, expected)) in graph.return_values.iter().zip(&graph.outputs).enumerate() {
        let actual = env
            .get(name.as_str())
            .ok_or(GraphIssue::UndefinedReturn(index))?;
        if let Some(mismatch) = actual.mismatch(expected, &defaults) {
            return Err(GraphIssue::Mismatch(MatchSite::Return(index), mismatch));
        }
    }
    Ok(())
}

enum Broken {
    Rule(OperatorRule),
    Operands(TypeMismatch),
}

impl From<OperatorRule> for Broken {
    fn from(rule: OperatorRule) -> Self {
        Self::Rule(rule)
    }
}

fn infer_operator(
    op: GraphOp,
    stmt: &GraphStmt,
    args: &[&TensorType],
    defaults: &Defaults,
) -> Result<Vec<TensorType>, Broken> {
    use GraphOp as Op;
    use OperatorRule as Rule;

    let need = |ok: bool, rule: Rule| if ok { Ok(()) } else { Err(rule) };
    // Replace the last dimension of an operand.
    let resized = |ty: &TensorType, dim: &DimExpr, dtype| {
        let mut shape = ty.shape[..ty.rank() - 1].to_vec();
        shape.push(dim.clone());
        TensorType::new(shape, dtype)
    };
    let same = |a: &TensorType, b: &TensorType| match a.mismatch(b, defaults) {
        Some(mismatch) => Err(Broken::Operands(mismatch)),
        None => Ok(()),
    };
    let inner = |x: &TensorType, dim: &DimExpr| {
        let last = x.shape.last().ok_or(Rule::Empty)?;
        need(last.equivalent(dim, defaults), Rule::Hidden)
    };
    Ok(match (op, args) {
        (Op::Embed, &[tokens, weight]) => {
            need(weight.rank() == 2, Rule::Rank)?;
            let mut shape = tokens.shape.clone();
            shape.push(weight.shape[1].clone());
            vec![TensorType::new(shape, weight.dtype)]
        }
        (Op::RmsNorm, &[x, weight]) => {
            need(weight.rank() == 1, Rule::Rank)?;
            inner(x, &weight.shape[0])?;
            vec![x.clone()]
        }
        (Op::Linear | Op::LmHead, &[x, weight] | &[x, weight, _]) => {
            need(x.rank() >= 2 && weight.rank() == 2, Rule::Rank)?;
            inner(x, &weight.shape[1])?;
            let dtype = attr_encoding(stmt, "out_dtype").unwrap_or(x.dtype);
            vec![resized(x, &weight.shape[0], dtype)]
        }
        (Op::SwigluLinear, &[x, gate, up]) => {
            need(gate.rank() == 2 && up.rank() == 2, Rule::Rank)?;
            same(gate, up)?;
            inner(x, &gate.shape[1])?;
            vec![resized(x, &gate.shape[0], x.dtype)]
        }
        (Op::SiluMul | Op::Add | Op::Mul, &[a, b]) => {
            same(a, b)?;
            vec![a.clone()]
        }
        (Op::CastQuant, &[x]) => {
            let dtype = attr_encoding(stmt, "dtype").ok_or(Rule::Attribute)?;
            vec![TensorType::new(x.shape.clone(), dtype)]
        }
        (Op::Rope, &[q, k]) => vec![q.clone(), k.clone()],
        (Op::Gelu | Op::AllReduce, &[x])
        | (Op::Sdpa | Op::Qsa, &[x, _, _, _])
        | (Op::Conv1d, &[x, _, _]) => vec![x.clone()],
        (Op::GdnRecurrent, &[x, _]) => {
            let last = x.shape.last().ok_or(Rule::Empty)?;
            vec![resized(
                x,
                attr_dim(stmt, "out_dim").unwrap_or(last),
                x.dtype,
            )]
        }
        (Op::MoeRoute, &[x, router]) => {
            need(router.rank() == 2, Rule::Rank)?;
            inner(x, &router.shape[1])?;
            let top_k = attr_dim(stmt, "top_k").ok_or(Rule::Attribute)?;
            vec![
                resized(x, top_k, QuantEncoding::I32),
                resized(x, top_k, QuantEncoding::F32),
            ]
        }
        (Op::MoeExperts, &[x, ids, weights, _, _]) => {
            need(
                ids.dtype == QuantEncoding::I32 && weights.dtype == QuantEncoding::F32,
                Rule::ExpertTypes,
            )?;
            vec![x.clone()]
        }
        (Op::Sample, &[logits]) => {
            let shape = match logits.shape.split_last() {
                Some((_, batch)) if !batch.is_empty() => batch.to_vec(),
                _ => vec![DimExpr::Const(1)],
            };
            vec![TensorType::new(shape, QuantEncoding::U32)]
        }
        _ => return Err(Rule::Args.into()),
    })
}

fn split_abi(abi: &KernelAbi) -> (Vec<&KernelArgSpec>, Vec<&KernelArgSpec>) {
    abi.buffers().partition(|arg| arg.role == ArgRole::Output)
}

fn infer_call(
    abi: Option<&KernelAbi>,
    args: &[&TensorType],
) -> Result<Vec<TensorType>, OperatorRule> {
    let (outputs, inputs) = split_abi(abi.ok_or(OperatorRule::Unknown)?);
    if args.len() != inputs.len() {
        return Err(OperatorRule::KernelArgs);
    }
    if let Some(index) = args
        .iter()
        .zip(&inputs)
        .position(|(actual, spec)| actual.dtype != spec.encoding)
    {
        return Err(OperatorRule::KernelDtype(index));
    }
    // An output without a shape has the shape of the first input.
    let fallback = args
        .first()
        .map_or_else(|| vec![DimExpr::Const(1)], |ty| ty.shape.clone());
    let outputs = outputs.into_iter().map(|output| {
        let shape = output.shape.as_ref().unwrap_or(&fallback);
        TensorType::new(shape.clone(), output.encoding)
    });
    Ok(outputs.collect())
}

/// Attribute that must hold a dimension.
pub(super) fn attr_dim<'a>(stmt: &'a GraphStmt, key: &str) -> Option<&'a DimExpr> {
    match stmt.attrs.get(key) {
        Some(GraphAttrValue::Dim(dim)) => Some(dim),
        _ => None,
    }
}

/// Attribute that must hold an encoding.
pub(super) fn attr_encoding(stmt: &GraphStmt, key: &str) -> Option<QuantEncoding> {
    match stmt.attrs.get(key) {
        Some(GraphAttrValue::Encoding(encoding)) => Some(*encoding),
        _ => None,
    }
}

struct GraphReport<'a> {
    graph: &'a GraphDef,
    abis: &'a [Option<KernelAbi>],
    values: &'a [Vec<TensorType>],
    env: &'a BTreeMap<String, TensorType>,
}

impl GraphReport<'_> {
    fn describe(&self, issue: &GraphIssue) -> Option<String> {
        let graph = self.graph;
        let name = &graph.name;
        Some(match issue {
            GraphIssue::DuplicateDim(index) => format!(
                "graph `{name}`: duplicate symbolic dimension parameter `{}`",
                graph.dim_params.get(*index)?.name
            ),
            GraphIssue::ZeroDefault(index) => format!(
                "graph `{name}`: symbolic dimension `{}` default must be > 0",
                graph.dim_params.get(*index)?.name
            ),
            GraphIssue::DuplicateInput(index) => format!(
                "graph `{name}`: duplicate input parameter `{}`",
                graph.inputs.get(*index)?.name
            ),
            GraphIssue::EmptyShape(site) => {
                format!("{}: empty tensor shape `[]`", self.site(*site)?.0)
            }
            GraphIssue::Undeclared(site, dim) => {
                let (context, ty) = self.site(*site)?;
                format!("{context}: undeclared symbolic dimension `{dim}` in `{ty}`")
            }
            GraphIssue::UndefinedValue { stmt, arg } => format!(
                "{}: undefined SSA value `{}`",
                self.statement(*stmt)?,
                graph.stmts.get(*stmt)?.args.get(*arg)?
            ),
            GraphIssue::Rule(stmt, rule) => {
                format!("{}: {}", self.statement(*stmt)?, self.rule(*stmt, *rule)?)
            }
            GraphIssue::BindingCount(stmt) => format!(
                "{}: expected {} binding(s), found {}",
                self.statement(*stmt)?,
                self.values.get(*stmt)?.len(),
                graph.stmts.get(*stmt)?.bindings.len()
            ),
            GraphIssue::Mismatch(site, mismatch) => {
                let (context, actual, expected) = self.operands(*site)?;
                format!("{context}: {}", actual.describe(expected, *mismatch)?)
            }
            GraphIssue::DuplicateBinding { stmt, binding } => format!(
                "graph `{name}`: duplicate SSA binding `{}` (SSA values are immutable)",
                graph.stmts.get(*stmt)?.bindings.get(*binding)?.0
            ),
            GraphIssue::ReturnArity => format!(
                "graph `{name}`: return arity mismatch (returns {} value(s), signature expects {})",
                graph.return_values.len(),
                graph.outputs.len()
            ),
            GraphIssue::UndefinedReturn(index) => format!(
                "graph `{name}`: return value `{}` is not defined",
                graph.return_values.get(*index)?
            ),
        })
    }

    fn statement(&self, index: usize) -> Option<String> {
        let op = &self.graph.stmts.get(index)?.op;
        Some(format!(
            "graph `{}` stmt #{index} (`{op}`)",
            self.graph.name
        ))
    }

    fn site(&self, site: TypeSite) -> Option<(String, &TensorType)> {
        let name = &self.graph.name;
        Some(match site {
            TypeSite::Input(index) => {
                let input = self.graph.inputs.get(index)?;
                (format!("graph `{name}` input `{}`", input.name), &input.ty)
            }
            TypeSite::Output(index) => (
                format!("graph `{name}` output #{index}"),
                self.graph.outputs.get(index)?,
            ),
            TypeSite::Binding(stmt, binding) => {
                let (value, ty) = self.graph.stmts.get(stmt)?.bindings.get(binding)?;
                (format!("graph `{name}` binding `{value}`"), ty.as_ref()?)
            }
        })
    }

    fn operands(&self, site: MatchSite) -> Option<(String, &TensorType, &TensorType)> {
        Some(match site {
            MatchSite::Operands(stmt) => {
                let context = self.statement(stmt)?;
                if self.graph.stmts[stmt].op == "swiglu_linear" {
                    let context = format!("{context}: gate/up weight mismatch");
                    (context, self.arg(stmt, 1)?, self.arg(stmt, 2)?)
                } else {
                    (context, self.arg(stmt, 0)?, self.arg(stmt, 1)?)
                }
            }
            MatchSite::Binding(stmt, binding) => {
                let (context, expected) = self.site(TypeSite::Binding(stmt, binding))?;
                (context, self.values.get(stmt)?.get(binding)?, expected)
            }
            MatchSite::Return(index) => {
                let value = self.graph.return_values.get(index)?;
                let name = &self.graph.name;
                (
                    format!("graph `{name}` return value #{index} (`{value}`)"),
                    self.env.get(value)?,
                    self.graph.outputs.get(index)?,
                )
            }
        })
    }

    fn arg(&self, stmt: usize, index: usize) -> Option<&TensorType> {
        self.env.get(self.graph.stmts.get(stmt)?.args.get(index)?)
    }

    fn rule(&self, index: usize, rule: OperatorRule) -> Option<String> {
        use GraphOp as Op;
        use OperatorRule as Rule;

        let stmt = self.graph.stmts.get(index)?;
        let op = &stmt.op;
        let arg = |position| self.arg(index, position);
        let Some(builtin) = GraphOp::from_name(op) else {
            return match rule {
                Rule::Unknown => Some(format!("unknown graph operator or kernel `{op}`")),
                Rule::KernelArgs => {
                    let (_, inputs) = split_abi(self.abis.get(index)?.as_ref()?);
                    Some(format!(
                        "kernel `{op}` expects {} non-output tensor arg(s), found {}",
                        inputs.len(),
                        stmt.args.len()
                    ))
                }
                Rule::KernelDtype(position) => {
                    let (_, inputs) = split_abi(self.abis.get(index)?.as_ref()?);
                    let spec = inputs.get(position)?;
                    Some(format!(
                        "kernel `{op}` arg `{}` dtype mismatch: expected `{}`, found `{}`",
                        spec.name,
                        spec.encoding,
                        arg(position)?.dtype
                    ))
                }
                _ => None,
            };
        };
        let problem = match rule {
            Rule::Args => match builtin {
                Op::Embed => "expects 2 args (tokens, weight)",
                Op::RmsNorm => "expects 2 args (x, weight)",
                Op::Linear | Op::LmHead => "expects 2 or 3 args (x, weight[, bias])",
                Op::SwigluLinear => "expects 3 args (x, w_gate, w_up)",
                Op::SiluMul | Op::Add | Op::Mul => "expects 2 args",
                Op::Gelu | Op::AllReduce | Op::CastQuant => "expects 1 arg",
                Op::Rope => "expects 2 args (q, k)",
                Op::Sdpa | Op::Qsa => "expects 4 args (q, k, v, kv_cache)",
                Op::GdnRecurrent => "expects 2 args (qkv, state)",
                Op::Conv1d => "expects 3 args (x, weight, conv_state)",
                Op::MoeRoute => "expects 2 args (x, router_weight)",
                Op::MoeExperts => "expects 5 args (x, topk_ids, topk_w, gate_up_w, down_w)",
                Op::Sample => "expects 1 arg (logits)",
            }
            .to_owned(),
            Rule::Rank => match builtin {
                Op::Embed => format!("weight must be rank-2 `[V, H]`, found `{}`", arg(1)?),
                Op::RmsNorm => "weight must be rank-1 `[H]`".to_owned(),
                Op::Linear | Op::LmHead => format!(
                    "expects x rank >= 2 and weight `[N, K]`, found `{}` and `{}`",
                    arg(0)?,
                    arg(1)?
                ),
                Op::SwigluLinear => "weights must be rank-2 `[I, H]`".to_owned(),
                Op::MoeRoute => "router_weight must be rank-2 `[E, H]`".to_owned(),
                _ => return None,
            },
            Rule::Hidden => {
                let last = arg(0)?.shape.last()?;
                let weight = arg(1)?;
                let (label, owner, dim) = match builtin {
                    Op::RmsNorm => ("hidden dim", "weight", weight.shape.first()?),
                    Op::Linear | Op::LmHead => ("inner dim K", "weight", weight.shape.get(1)?),
                    Op::SwigluLinear => ("hidden dim", "weight", weight.shape.get(1)?),
                    Op::MoeRoute => ("hidden dim", "router", weight.shape.get(1)?),
                    _ => return None,
                };
                format!("{label} mismatch: x has `{last}`, {owner} has `{dim}`")
            }
            Rule::Empty => return Some("empty x shape".to_owned()),
            Rule::Attribute => match builtin {
                Op::CastQuant => "requires `dtype = <enc>`",
                Op::MoeRoute => "requires `top_k = <dim>`",
                _ => return None,
            }
            .to_owned(),
            Rule::ExpertTypes => "expects `topk_ids: i32` and `topk_w: f32`".to_owned(),
            Rule::Unknown | Rule::KernelArgs | Rule::KernelDtype(_) => return None,
        };
        Some(format!("`{op}` {problem}"))
    }
}
