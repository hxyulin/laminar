//! Adapt typed SSA graphs to ordinary synchronous host dispatches.
//! Keep the graph's namespace local. Slots index inputs followed by SSA lets.
use std::collections::{BTreeMap, BTreeSet};

use super::{
    OutputShape,
    scalar::MAX_COMPLEXITY,
    value::{self, ValueMap},
};
use crate::{
    dsl::{
        ArgRole, KernelAbi, QuantEncoding, ScalarBinaryOp, ScalarExpr, ScalarKernelSpec,
        ScalarUnaryOp,
    },
    lang::{
        DimExpr, GraphDef, LamModule, ParseError, Span, TypeAliasDef, format_lam_module,
        typecheck::typecheck_graph_with,
    },
};

pub(super) fn format_alias(alias: TypeAliasDef) -> String {
    format_lam_module(&LamModule {
        type_aliases: vec![alias],
        ..LamModule::default()
    })
    .trim_end()
    .to_owned()
}

pub(super) fn format_graph(def: GraphDef) -> String {
    format_lam_module(&LamModule {
        graphs: vec![def],
        ..LamModule::default()
    })
    .trim_end()
    .to_owned()
}

pub(super) struct Graph {
    pub span: Span,
    pub arity: usize,
    pub matrix: bool,
    nodes: Vec<Node>,
}

struct Node {
    binding: String,
    op: String,
    declaration: Span,
    inputs: Vec<usize>,
    spec: ScalarKernelSpec,
}

impl Graph {
    pub fn check(
        def: &GraphDef,
        span: Span,
        maps: &BTreeMap<String, ValueMap>,
    ) -> Result<Self, ParseError> {
        let error =
            |message: &str| ParseError::new(span, format!("graph `{}`: {message}", def.name));
        let Some(first) = def.inputs.first() else {
            return Err(error("expected at least one activation input"));
        };
        let ty = &first.ty;
        if ty.dtype != QuantEncoding::F32
            || !matches!(
                ty.shape.as_slice(),
                [DimExpr::Sym(_)] | [DimExpr::Sym(_), DimExpr::Sym(_)]
            )
            || (ty.rank() == 2 && ty.shape[0] == ty.shape[1])
        {
            return Err(error(
                "expected an f32 vector or matrix with distinct symbolic axes",
            ));
        }
        if def.inputs.iter().any(|p| p.role != ArgRole::ActivationIn) {
            return Err(error(
                "host graphs accept only activation inputs, without weights, metadata or mutable state",
            ));
        }
        // Graph defaults are planning hints. Equal default sizes cannot prove
        // two different symbolic axes equal for every host invocation.
        if def.inputs.iter().any(|p| p.ty != *ty)
            || def.outputs.as_slice() != std::slice::from_ref(ty)
            || def
                .stmts
                .iter()
                .flat_map(|s| &s.bindings)
                .any(|(_, ann)| ann.as_ref().is_some_and(|t| t != ty))
        {
            return Err(error(
                "expected one output and the same ordered shape and dtype throughout",
            ));
        }
        if def.stmts.is_empty() || def.stmts.len() > MAX_COMPLEXITY {
            return Err(error("expected 1 through 64 graph operations"));
        }
        let mut custom = BTreeSet::new();
        typecheck_graph_with(def, |name| {
            let map = maps.get(name)?;
            custom.insert(name.to_owned());
            Some(KernelAbi::from_tile_params(&map.spec.params))
        })
        .map_err(|e| ParseError::new(span, e.to_string()))?;
        let mut slots: BTreeMap<_, _> = def
            .inputs
            .iter()
            .enumerate()
            .map(|(i, p)| (p.name.as_str(), i))
            .collect();
        let mut nodes = Vec::with_capacity(def.stmts.len());
        for stmt in &def.stmts {
            if !stmt.attrs.is_empty() {
                return Err(error(&format!(
                    "operator `{}` does not accept host graph attributes",
                    stmt.op
                )));
            }
            let (spec, declaration) = if custom.contains(&stmt.op) {
                let map = &maps[&stmt.op];
                if map.is_matrix() != (ty.rank() == 2)
                    || map.is_rows()
                    || !map.scalars.is_empty()
                    || map.outputs != [OutputShape::Full]
                {
                    return Err(error(&format!(
                        "kernel `{}` must be a single-output pointwise map of matching rank without scalar parameters",
                        stmt.op
                    )));
                }
                (map.spec.clone(), map.span)
            } else {
                let spec = builtin(&stmt.op).ok_or_else(|| error(&format!(
                    "unsupported host graph operator `{}`, expected add, mul, silu_mul or a pointwise value kernel", stmt.op
                )))?;
                (spec, span)
            };
            // The type checker has proved every argument is defined and
            // every supported operation has precisely one binding.
            let binding = &stmt.bindings[0].0;
            let inputs = stmt.args.iter().map(|arg| slots[arg.as_str()]).collect();
            slots.insert(binding, def.inputs.len() + nodes.len());
            nodes.push(Node {
                binding: binding.clone(),
                inputs,
                op: stmt.op.clone(),
                declaration,
                spec,
            });
        }
        if def.return_values.first() != nodes.last().map(|node| &node.binding) {
            return Err(error("return the final graph binding as the owned result"));
        }
        Ok(Self {
            span,
            arity: def.inputs.len(),
            matrix: ty.rank() == 2,
            nodes,
        })
    }
}

fn builtin(name: &str) -> Option<ScalarKernelSpec> {
    let load = |slot| {
        Box::new(ScalarExpr::Load {
            buf: value::input_name(slot),
            index: value::current_index(),
        })
    };
    let (op, lhs) = match name {
        "add" => (ScalarBinaryOp::Add, load(0)),
        "mul" => (ScalarBinaryOp::Mul, load(0)),
        "silu_mul" => (
            ScalarBinaryOp::Mul,
            Box::new(ScalarExpr::Unary {
                op: ScalarUnaryOp::Silu,
                expr: load(0),
            }),
        ),
        _ => return None,
    };
    Some(value::lower(
        ScalarExpr::Binary {
            op,
            lhs,
            rhs: load(1),
        },
        2,
        0,
    ))
}

impl Graph {
    pub fn expand(
        &self,
        entry: &super::function::Function,
        target: &super::function::Name,
        open: super::OpenDevice,
        mut slots: Vec<usize>,
        shape: OutputShape,
        next: usize,
    ) -> Vec<super::HostIr> {
        self.nodes
            .iter()
            .enumerate()
            .map(|(index, node)| {
                let inputs = node.inputs.iter().map(|&i| slots[i]).collect();
                // The builder allocates one anonymous tensor per intermediate
                // in declaration order. Only the final result escapes this scope.
                slots.push(next + index);
                super::HostIr {
                    entry: entry.name.clone(),
                    entry_span: entry.span,
                    input: entry.inputs[0].clone(),
                    open,
                    inputs,
                    captures: Vec::new(),
                    output: Some(format!("{}.{}", target.text, node.binding)),
                    dispatch: super::F32MapDispatch {
                        name: node.op.clone(),
                        graph: Some(target.text.clone()),
                        span: target.span,
                        declaration: node.declaration,
                        helper: None,
                        accesses: Vec::new(),
                        block: None,
                        kind: super::legacy::BlockKind::Flat,
                        outputs: vec![shape],
                        epsilon: None,
                        spec: node.spec.clone(),
                    },
                }
            })
            .collect()
    }
}
