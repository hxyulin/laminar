//! Static type & shape checker and [`ModelGraph`] lowering pass for Laminar `.lam` modules.
//!
//! Verifies:
//! - Symbolic dimension parameter hygiene and concrete divisibility (`nvfp4` / `mxfp8` / `int4_g64`).
//! - Unique parameter and SSA binding names.
//! - Rank, symbolic dimension equivalence, and dtype compatibility across every operator edge
//!   and `return` signature in `graph` items.
//! - Direct lowering from typed `.lam` `graph` definitions into [`crate::graph::ModelGraph`]
//!   for backend fusion ([`crate::graph::optimize_graph`]) and static activation arena planning
//!   ([`crate::graph::plan_memory`]).

use std::collections::{BTreeMap, BTreeSet};

use anyhow::{Context as _, bail, ensure};

#[cfg(feature = "reference-eval")]
use crate::dsl::{
    NormWeightMode, bf16_to_f64, f16_to_f64, f64_to_bf16, f64_to_f16, ref_add_inplace_bf16,
    ref_gemm_bf16, ref_post_norm_add_rmsnorm_bf16, ref_rmsnorm_bf16, ref_swiglu_bf16,
};
#[cfg(feature = "graph")]
use crate::graph::{Dim, ExecTarget, ModelGraph, OpKind, Shape, TensorId};
use crate::{
    dsl::{ArgRole, KernelBody, KernelProgram, QuantEncoding},
    dtype::DType,
};

#[cfg(feature = "reference-eval")]
use super::graph_ast::RewriteVerifyReport;
use super::{
    graph_ast::{
        GraphAttrValue, GraphDef, GraphStmt, LamModule, PatternExpr, RewriteCmpOp, RewriteDef,
        RewriteGuard, RewriteParamType,
    },
    types::{DimExpr, TensorType},
};

/// Result of statically type-checking a [`GraphDef`].
#[derive(Clone, Debug)]
pub struct CheckedGraph {
    /// Original graph AST.
    pub def: GraphDef,
    /// Inferred and verified [`TensorType`] for every input parameter and SSA `let` binding.
    pub env: BTreeMap<String, TensorType>,
    /// Default concrete dimension environment derived from `dim_params`.
    pub defaults: BTreeMap<String, u64>,
}

/// Type-checks every `type` alias, `kernel`, `graph`, and `rewrite` in a [`LamModule`].
pub fn typecheck_module(module: &LamModule) -> anyhow::Result<Vec<CheckedGraph>> {
    let mut alias_names = BTreeSet::new();
    for ta in &module.type_aliases {
        ensure!(
            alias_names.insert(ta.name.as_str()),
            "duplicate top-level `type` alias `{}` in module",
            ta.name
        );
    }

    let mut kernel_names = BTreeSet::new();
    for k in &module.kernels {
        ensure!(
            kernel_names.insert(k.name.as_str()),
            "duplicate kernel definition `{}` in module",
            k.name
        );
        typecheck_kernel(k)?;
    }

    let mut graph_names = BTreeSet::new();
    let mut checked = Vec::with_capacity(module.graphs.len());
    for g in &module.graphs {
        ensure!(
            graph_names.insert(g.name.as_str()),
            "duplicate graph definition `{}` in module",
            g.name
        );
        checked.push(typecheck_graph(g, &module.kernels)?);
    }

    let mut rewrite_names = BTreeSet::new();
    for rw in &module.rewrites {
        ensure!(
            rewrite_names.insert(rw.name.as_str()),
            "duplicate rewrite definition `{}` in module",
            rw.name
        );
        typecheck_rewrite(rw)?;
    }
    Ok(checked)
}

/// Statically type-checks a [`KernelProgram`]'s symbolic dimensions, shaped tensor parameters,
/// and launch grid expressions.
#[expect(
    clippy::too_many_lines,
    reason = "Validates symbolic dims, parameter uniqueness, tensor shapes, quantization divisibility, and grid expressions together."
)]
pub fn typecheck_kernel(program: &KernelProgram) -> anyhow::Result<()> {
    if let Some(tune) = &program.tune_space {
        tune.validate_definitions(&program.name)?;
    }

    let KernelBody::Custom(custom) = &program.body else {
        program.validate_structural()?;
        return Ok(());
    };

    let mut declared_dims = BTreeSet::new();
    let mut defaults = BTreeMap::new();
    for dp in &custom.dim_params {
        ensure!(
            declared_dims.insert(dp.name.clone()),
            "kernel `{}`: duplicate symbolic dimension parameter `{}`",
            program.name,
            dp.name
        );
        if let Some(v) = dp.default {
            ensure!(
                v > 0,
                "kernel `{}`: symbolic dimension `{}` default must be > 0",
                program.name,
                dp.name
            );
            defaults.insert(dp.name.clone(), v);
        }
    }

    let mut param_names = BTreeSet::new();
    for arg in &custom.args {
        ensure!(
            param_names.insert(arg.name.clone()),
            "kernel `{}`: duplicate parameter name `{}`",
            program.name,
            arg.name
        );
        if let Some(shape) = &arg.shape {
            ensure!(
                !shape.is_empty(),
                "kernel `{}`: tensor argument `{}` has an empty shape `[]`",
                program.name,
                arg.name
            );
            for (dim_idx, dim) in shape.iter().enumerate() {
                let mut syms = Vec::new();
                dim.collect_syms(&mut syms);
                for sym in syms {
                    ensure!(
                        declared_dims.contains(&sym),
                        "kernel `{}`: undeclared symbolic dimension `{sym}` in argument `{}` dim {dim_idx}",
                        program.name,
                        arg.name
                    );
                }
                if let Ok(val) = dim.eval(&defaults) {
                    ensure!(
                        val > 0,
                        "kernel `{}`: argument `{}` dim {dim_idx} (`{dim}`) evaluates to 0",
                        program.name,
                        arg.name
                    );
                }
            }
            // Check inner-dimension divisibility for logical block-quantized weight tensors
            // when all default dimensions are known and the dimension is not already expressed
            // as a byte-packed `/ 2` or `/ 16` physical buffer stride.
            if let Some(last_dim) = shape.last()
                && !matches!(last_dim, DimExpr::Div(_, _))
                && let Some(group) = arg.encoding.group_size()
                && let Ok(val) = last_dim.eval(&defaults)
            {
                let g = group as u64;
                ensure!(
                    val % g == 0,
                    "kernel `{}`: argument `{}` has encoding `{}` (group size {group}), but inner dim `{last_dim}` = {val} is not divisible by {group}",
                    program.name,
                    arg.name,
                    arg.encoding
                );
            }
        }
    }

    let mut scalar_names = BTreeSet::new();
    for (_, sname) in &custom.scalar_params {
        ensure!(
            param_names.insert(sname.clone()),
            "kernel `{}`: duplicate scalar parameter name `{sname}`",
            program.name
        );
        scalar_names.insert(sname.clone());
    }

    if let Some(sym_grid) = &custom.grid_sym {
        for (axis, expr) in sym_grid.iter().enumerate() {
            let mut syms = Vec::new();
            expr.collect_syms(&mut syms);
            for sym in syms {
                ensure!(
                    declared_dims.contains(&sym) || scalar_names.contains(&sym),
                    "kernel `{}`: undeclared symbol `{sym}` in grid axis {axis} (`{expr}`)",
                    program.name
                );
            }
            if let Ok(val) = expr.eval(&defaults) {
                ensure!(
                    val > 0,
                    "kernel `{}`: grid axis {axis} (`{expr}`) evaluates to 0",
                    program.name
                );
            }
        }
    }

    Ok(())
}

/// Statically type-checks a [`GraphDef`] against canonical graph operators and optional
/// user/stdlib [`KernelProgram`] definitions.
#[expect(
    clippy::too_many_lines,
    reason = "Validates dim params, inputs, SSA statement inference, and return signatures in one pass."
)]
pub fn typecheck_graph(
    graph: &GraphDef,
    kernels: &[KernelProgram],
) -> anyhow::Result<CheckedGraph> {
    let mut declared_dims = BTreeSet::new();
    let mut defaults = BTreeMap::new();
    for dp in &graph.dim_params {
        ensure!(
            declared_dims.insert(dp.name.clone()),
            "graph `{}`: duplicate symbolic dimension parameter `{}`",
            graph.name,
            dp.name
        );
        if let Some(v) = dp.default {
            ensure!(
                v > 0,
                "graph `{}`: symbolic dimension `{}` default must be > 0",
                graph.name,
                dp.name
            );
            defaults.insert(dp.name.clone(), v);
        }
    }

    let check_tensor_dims = |tt: &TensorType, ctx: &str| -> anyhow::Result<()> {
        ensure!(!tt.shape.is_empty(), "{ctx}: empty tensor shape `[]`");
        for dim in &tt.shape {
            let mut syms = Vec::new();
            dim.collect_syms(&mut syms);
            for sym in syms {
                ensure!(
                    declared_dims.contains(&sym),
                    "{ctx}: undeclared symbolic dimension `{sym}` in `{tt}`"
                );
            }
        }
        Ok(())
    };

    let mut env: BTreeMap<String, TensorType> = BTreeMap::new();
    for inp in &graph.inputs {
        check_tensor_dims(
            &inp.ty,
            &format!("graph `{}` input `{}`", graph.name, inp.name),
        )?;
        ensure!(
            env.insert(inp.name.clone(), inp.ty.clone()).is_none(),
            "graph `{}`: duplicate input parameter `{}`",
            graph.name,
            inp.name
        );
    }

    for (idx, out_ty) in graph.outputs.iter().enumerate() {
        check_tensor_dims(out_ty, &format!("graph `{}` output #{idx}", graph.name))?;
    }

    for (stmt_idx, stmt) in graph.stmts.iter().enumerate() {
        let mut arg_types = Vec::with_capacity(stmt.args.len());
        for arg_name in &stmt.args {
            let Some(ty) = env.get(arg_name) else {
                bail!(
                    "graph `{}` stmt #{stmt_idx} (`{}`): undefined SSA value `{arg_name}`",
                    graph.name,
                    stmt.op
                );
            };
            arg_types.push(ty.clone());
        }

        let inferred = infer_stmt_types(graph, stmt_idx, stmt, &arg_types, &defaults, kernels)?;
        ensure!(
            inferred.len() == stmt.bindings.len(),
            "graph `{}` stmt #{stmt_idx} (`{}`): expected {} binding(s), found {}",
            graph.name,
            stmt.op,
            inferred.len(),
            stmt.bindings.len()
        );

        for ((bname, ann), inf_ty) in stmt.bindings.iter().zip(inferred) {
            if let Some(expected_ty) = ann {
                check_tensor_dims(
                    expected_ty,
                    &format!("graph `{}` binding `{bname}`", graph.name),
                )?;
                inf_ty.check_matches(
                    expected_ty,
                    &defaults,
                    &format!("graph `{}` binding `{bname}`", graph.name),
                )?;
            }
            ensure!(
                env.insert(bname.clone(), inf_ty).is_none(),
                "graph `{}`: duplicate SSA binding `{bname}` (SSA values are immutable)",
                graph.name
            );
        }
    }

    ensure!(
        graph.return_values.len() == graph.outputs.len(),
        "graph `{}`: return arity mismatch (returns {} value(s), signature expects {})",
        graph.name,
        graph.return_values.len(),
        graph.outputs.len()
    );
    for (idx, (ret_name, exp_ty)) in graph
        .return_values
        .iter()
        .zip(graph.outputs.iter())
        .enumerate()
    {
        let Some(actual_ty) = env.get(ret_name) else {
            bail!(
                "graph `{}`: return value `{ret_name}` is not defined",
                graph.name
            );
        };
        actual_ty.check_matches(
            exp_ty,
            &defaults,
            &format!("graph `{}` return value #{idx} (`{ret_name}`)", graph.name),
        )?;
    }

    Ok(CheckedGraph {
        def: graph.clone(),
        env,
        defaults,
    })
}

#[expect(
    clippy::too_many_lines,
    reason = "Type inference rules for all canonical Laminar graph operators and kernel calls."
)]
fn infer_stmt_types(
    graph: &GraphDef,
    stmt_idx: usize,
    stmt: &GraphStmt,
    args: &[TensorType],
    defaults: &BTreeMap<String, u64>,
    kernels: &[KernelProgram],
) -> anyhow::Result<Vec<TensorType>> {
    let ctx = format!("graph `{}` stmt #{stmt_idx} (`{}`)", graph.name, stmt.op);
    match stmt.op.as_str() {
        "embed" => {
            ensure!(
                args.len() == 2,
                "{ctx}: `embed` expects 2 args (tokens, weight)"
            );
            ensure!(
                args[1].rank() == 2,
                "{ctx}: `embed` weight must be rank-2 `[V, H]`, found `{}`",
                args[1]
            );
            let mut out_shape = args[0].shape.clone();
            out_shape.push(args[1].shape[1].clone());
            Ok(vec![TensorType::new(out_shape, args[1].dtype)])
        }
        "rms_norm" => {
            ensure!(
                args.len() == 2,
                "{ctx}: `rms_norm` expects 2 args (x, weight)"
            );
            let x = &args[0];
            let w = &args[1];
            ensure!(
                w.rank() == 1,
                "{ctx}: `rms_norm` weight must be rank-1 `[H]`"
            );
            let x_last = x.shape.last().context("empty x shape")?;
            ensure!(
                x_last.equivalent(&w.shape[0], defaults),
                "{ctx}: `rms_norm` hidden dim mismatch: x has `{x_last}`, weight has `{}`",
                w.shape[0]
            );
            Ok(vec![x.clone()])
        }
        "linear" | "lm_head" => {
            ensure!(
                args.len() == 2 || args.len() == 3,
                "{ctx}: `{}` expects 2 or 3 args (x, weight[, bias])",
                stmt.op
            );
            let x = &args[0];
            let w = &args[1];
            ensure!(
                x.rank() >= 2 && w.rank() == 2,
                "{ctx}: `{}` expects x rank >= 2 and weight `[N, K]`, found `{x}` and `{w}`",
                stmt.op
            );
            let x_k = x.shape.last().context("empty x shape")?;
            ensure!(
                x_k.equivalent(&w.shape[1], defaults),
                "{ctx}: `{}` inner dim K mismatch: x has `{x_k}`, weight has `{}`",
                stmt.op,
                w.shape[1]
            );
            let mut out_shape = x.shape[..x.shape.len() - 1].to_vec();
            out_shape.push(w.shape[0].clone());
            let out_dtype = attr_encoding(stmt, "out_dtype").unwrap_or(x.dtype);
            Ok(vec![TensorType::new(out_shape, out_dtype)])
        }
        "swiglu_linear" => {
            ensure!(
                args.len() == 3,
                "{ctx}: `swiglu_linear` expects 3 args (x, w_gate, w_up)"
            );
            let x = &args[0];
            let wg = &args[1];
            let wu = &args[2];
            ensure!(
                wg.rank() == 2 && wu.rank() == 2,
                "{ctx}: `swiglu_linear` weights must be rank-2 `[I, H]`"
            );
            wg.check_matches(wu, defaults, &format!("{ctx}: gate/up weight mismatch"))?;
            let x_k = x.shape.last().context("empty x shape")?;
            ensure!(
                x_k.equivalent(&wg.shape[1], defaults),
                "{ctx}: `swiglu_linear` hidden dim mismatch: x has `{x_k}`, weight has `{}`",
                wg.shape[1]
            );
            let mut out_shape = x.shape[..x.shape.len() - 1].to_vec();
            out_shape.push(wg.shape[0].clone());
            Ok(vec![TensorType::new(out_shape, x.dtype)])
        }
        "silu_mul" | "add" | "mul" => {
            ensure!(args.len() == 2, "{ctx}: `{}` expects 2 args", stmt.op);
            args[0].check_matches(&args[1], defaults, &ctx)?;
            Ok(vec![args[0].clone()])
        }
        "gelu" | "all_reduce" => {
            ensure!(args.len() == 1, "{ctx}: `{}` expects 1 arg", stmt.op);
            Ok(vec![args[0].clone()])
        }
        "cast_quant" => {
            ensure!(args.len() == 1, "{ctx}: `cast_quant` expects 1 arg");
            let dst = attr_encoding(stmt, "dtype")
                .ok_or_else(|| anyhow::anyhow!("{ctx}: `cast_quant` requires `dtype = <enc>`"))?;
            Ok(vec![TensorType::new(args[0].shape.clone(), dst)])
        }
        "rope" => {
            ensure!(args.len() == 2, "{ctx}: `rope` expects 2 args (q, k)");
            Ok(vec![args[0].clone(), args[1].clone()])
        }
        "sdpa" | "qsa" => {
            ensure!(
                args.len() == 4,
                "{ctx}: `{}` expects 4 args (q, k, v, kv_cache)",
                stmt.op
            );
            Ok(vec![args[0].clone()])
        }
        "gdn_recurrent" => {
            ensure!(
                args.len() == 2,
                "{ctx}: `gdn_recurrent` expects 2 args (qkv, state)"
            );
            let out_dim = attr_dim(stmt, "out_dim")
                .unwrap_or_else(|| args[0].shape.last().cloned().unwrap_or(DimExpr::Const(1)));
            let mut out_shape = args[0].shape[..args[0].shape.len() - 1].to_vec();
            out_shape.push(out_dim);
            Ok(vec![TensorType::new(out_shape, args[0].dtype)])
        }
        "conv1d" => {
            ensure!(
                args.len() == 3,
                "{ctx}: `conv1d` expects 3 args (x, weight, conv_state)"
            );
            Ok(vec![args[0].clone()])
        }
        "moe_route" => {
            ensure!(
                args.len() == 2,
                "{ctx}: `moe_route` expects 2 args (x, router_weight)"
            );
            let x = &args[0];
            let rw = &args[1];
            ensure!(
                rw.rank() == 2,
                "{ctx}: `moe_route` router_weight must be rank-2 `[E, H]`"
            );
            let x_k = x.shape.last().context("empty x shape")?;
            ensure!(
                x_k.equivalent(&rw.shape[1], defaults),
                "{ctx}: `moe_route` hidden dim mismatch: x has `{x_k}`, router has `{}`",
                rw.shape[1]
            );
            let top_k = attr_dim(stmt, "top_k")
                .ok_or_else(|| anyhow::anyhow!("{ctx}: `moe_route` requires `top_k = <dim>`"))?;
            let mut out_shape = x.shape[..x.shape.len() - 1].to_vec();
            out_shape.push(top_k);
            Ok(vec![
                TensorType::new(out_shape.clone(), QuantEncoding::I32),
                TensorType::new(out_shape, QuantEncoding::F32),
            ])
        }
        "moe_experts" => {
            ensure!(
                args.len() == 5,
                "{ctx}: `moe_experts` expects 5 args (x, topk_ids, topk_w, gate_up_w, down_w)"
            );
            let x = &args[0];
            let ids = &args[1];
            let tw = &args[2];
            ensure!(
                ids.dtype == QuantEncoding::I32 && tw.dtype == QuantEncoding::F32,
                "{ctx}: `moe_experts` expects `topk_ids: i32` and `topk_w: f32`"
            );
            Ok(vec![x.clone()])
        }
        "sample" => {
            ensure!(args.len() == 1, "{ctx}: `sample` expects 1 arg (logits)");
            let batch_dims = if args[0].shape.len() > 1 {
                args[0].shape[..args[0].shape.len() - 1].to_vec()
            } else {
                vec![DimExpr::Const(1)]
            };
            Ok(vec![TensorType::new(batch_dims, QuantEncoding::U32)])
        }
        other => {
            // Look up a custom or tile_program kernel in the same module so graphs can invoke `.lam` kernels directly!
            if let Some(kernel) = kernels.iter().find(|k| k.name == other) {
                let kernel_args: Option<Vec<crate::dsl::KernelArgSpec>> = kernel
                    .kernel_abi()
                    .map(|abi| abi.buffers().cloned().collect());
                if let Some(kargs) = kernel_args {
                    let in_args: Vec<_> =
                        kargs.iter().filter(|a| a.role != ArgRole::Output).collect();
                    let out_args: Vec<_> =
                        kargs.iter().filter(|a| a.role == ArgRole::Output).collect();
                    ensure!(
                        args.len() == in_args.len(),
                        "{ctx}: kernel `{other}` expects {} non-output tensor arg(s), found {}",
                        in_args.len(),
                        args.len()
                    );
                    for (actual, spec) in args.iter().zip(&in_args) {
                        ensure!(
                            actual.dtype == spec.encoding,
                            "{ctx}: kernel `{other}` arg `{}` dtype mismatch: expected `{}`, found `{}`",
                            spec.name,
                            spec.encoding,
                            actual.dtype
                        );
                    }
                    let mut outs = Vec::with_capacity(out_args.len());
                    for o in out_args {
                        let shape = o.shape.clone().unwrap_or_else(|| {
                            args.first()
                                .map_or_else(|| vec![DimExpr::Const(1)], |a| a.shape.clone())
                        });
                        outs.push(TensorType::new(shape, o.encoding));
                    }
                    return Ok(outs);
                }
            }
            bail!("{ctx}: unknown graph operator or kernel `{other}`");
        }
    }
}

fn attr_dim(stmt: &GraphStmt, key: &str) -> Option<DimExpr> {
    match stmt.attrs.get(key) {
        Some(GraphAttrValue::Dim(d)) => Some(d.clone()),
        _ => None,
    }
}

fn attr_encoding(stmt: &GraphStmt, key: &str) -> Option<QuantEncoding> {
    match stmt.attrs.get(key) {
        Some(GraphAttrValue::Encoding(e)) => Some(*e),
        _ => None,
    }
}

#[cfg(feature = "graph")]
fn attr_f32(stmt: &GraphStmt, key: &str, default: f32) -> f32 {
    match stmt.attrs.get(key) {
        Some(GraphAttrValue::Float(f)) => *f as f32,
        Some(GraphAttrValue::Dim(DimExpr::Const(n))) => *n as f32,
        _ => default,
    }
}

#[cfg(feature = "graph")]
fn attr_bool(stmt: &GraphStmt, key: &str, default: bool) -> bool {
    match stmt.attrs.get(key) {
        Some(GraphAttrValue::Bool(b)) => *b,
        _ => default,
    }
}

/// Converts a [`QuantEncoding`] to a graph IR [`DType`].
#[must_use]
pub const fn encoding_to_dtype(enc: QuantEncoding) -> DType {
    match enc {
        QuantEncoding::F64 => DType::F64,
        QuantEncoding::F32 => DType::F32,
        QuantEncoding::Bf16 => DType::Bf16,
        QuantEncoding::F16 => DType::F16,
        QuantEncoding::Fp8E4m3 => DType::Fp8E4m3,
        QuantEncoding::Int8 => DType::Int8,
        QuantEncoding::Mxfp8 => DType::Mxfp8,
        QuantEncoding::Nvfp4 => DType::Nvfp4,
        QuantEncoding::Int4G32 | QuantEncoding::Int4G64 => DType::Int4,
        QuantEncoding::U8 => DType::U8,
        QuantEncoding::U16 => DType::U16,
        QuantEncoding::I32 => DType::I32,
        QuantEncoding::U32 => DType::U32,
        QuantEncoding::I64 => DType::I64,
        QuantEncoding::U64 => DType::U64,
    }
}

#[cfg(feature = "graph")]
fn dim_expr_to_ir_dim(expr: &DimExpr, defaults: &BTreeMap<String, u64>) -> Dim {
    match expr.simplify() {
        DimExpr::Sym(ref s) if s == "B" => Dim::Batch,
        DimExpr::Sym(ref s) if s == "S" => Dim::SeqLen,
        DimExpr::Mul(a, b)
            if matches!(a.as_ref(), DimExpr::Sym(s) if s == "B")
                && matches!(b.as_ref(), DimExpr::Sym(s) if s == "S") =>
        {
            Dim::BatchSeq
        }
        other => Dim::Const(other.eval(defaults).unwrap_or(1) as usize),
    }
}

#[cfg(feature = "graph")]
fn tensor_type_to_ir_shape(tt: &TensorType, defaults: &BTreeMap<String, u64>) -> Shape {
    Shape::new(
        tt.shape
            .iter()
            .map(|d| dim_expr_to_ir_dim(d, defaults))
            .collect::<Vec<_>>(),
    )
}

/// Lowers a statically verified [`CheckedGraph`] directly into a [`ModelGraph`] IR suitable
/// for [`crate::graph::optimize_graph`] and [`crate::graph::plan_memory`].
#[cfg(feature = "graph")]
#[expect(
    clippy::too_many_lines,
    reason = "Lowers every canonical .lam graph operator into its corresponding ModelGraph OpKind."
)]
pub fn lower_checked_graph_to_ir(checked: &CheckedGraph) -> anyhow::Result<ModelGraph> {
    let gdef = &checked.def;
    let defaults = &checked.defaults;
    let mut g = ModelGraph::new(gdef.name.clone());
    let mut ids: BTreeMap<String, TensorId> = BTreeMap::new();

    for inp in &gdef.inputs {
        let shape = tensor_type_to_ir_shape(&inp.ty, defaults);
        let dtype = encoding_to_dtype(inp.ty.dtype);
        let tid = match inp.role {
            ArgRole::ReadOnlyWeight => {
                g.add_weight(inp.name.clone(), dtype, shape, Some(inp.name.clone()))
            }
            ArgRole::State => g.add_state(inp.name.clone(), dtype, shape),
            _ => g.add_input(inp.name.clone(), dtype, shape),
        };
        ids.insert(inp.name.clone(), tid);
    }

    for stmt in &gdef.stmts {
        let in_ids: Vec<TensorId> = stmt
            .args
            .iter()
            .map(|a| {
                ids.get(a)
                    .copied()
                    .ok_or_else(|| anyhow::anyhow!("missing lowered tensor `{a}`"))
            })
            .collect::<anyhow::Result<_>>()?;

        let mut out_ids = Vec::with_capacity(stmt.bindings.len());
        for (bname, _) in &stmt.bindings {
            let tt = checked
                .env
                .get(bname)
                .ok_or_else(|| anyhow::anyhow!("missing checked type for `{bname}`"))?;
            let tid = g.add_activation(
                bname.clone(),
                encoding_to_dtype(tt.dtype),
                tensor_type_to_ir_shape(tt, defaults),
            );
            ids.insert(bname.clone(), tid);
            out_ids.push(tid);
        }

        let op_kind = match stmt.op.as_str() {
            "embed" => {
                let w_ty = &checked.env[&stmt.args[1]];
                let vocab = w_ty.shape[0].eval(defaults).unwrap_or(1) as usize;
                let hidden = w_ty.shape[1].eval(defaults).unwrap_or(1) as usize;
                OpKind::Embed {
                    vocab_size: vocab,
                    hidden_size: hidden,
                }
            }
            "rms_norm" => OpKind::RmsNorm {
                eps: attr_f32(stmt, "eps", 1e-6),
                one_plus_weight: attr_bool(stmt, "one_plus_weight", false),
            },
            "linear" => {
                let w_ty = &checked.env[&stmt.args[1]];
                let out_f = w_ty.shape[0].eval(defaults).unwrap_or(1) as usize;
                let in_f = w_ty.shape[1].eval(defaults).unwrap_or(1) as usize;
                OpKind::Linear {
                    in_features: in_f,
                    out_features: out_f,
                    weight_dtype: encoding_to_dtype(w_ty.dtype),
                    has_bias: stmt.args.len() == 3,
                }
            }
            "swiglu_linear" => {
                let w_ty = &checked.env[&stmt.args[1]];
                let inter = w_ty.shape[0].eval(defaults).unwrap_or(1) as usize;
                let in_f = w_ty.shape[1].eval(defaults).unwrap_or(1) as usize;
                OpKind::FusedGateUpSilu {
                    in_features: in_f,
                    intermediate_size: inter,
                    weight_dtype: encoding_to_dtype(w_ty.dtype),
                }
            }
            "silu_mul" => OpKind::SiluMul,
            "gelu" => OpKind::Gelu,
            "add" => OpKind::Add,
            "mul" => OpKind::Mul,
            "cast_quant" => {
                let dst = attr_encoding(stmt, "dtype").unwrap_or(QuantEncoding::Fp8E4m3);
                OpKind::CastQuant {
                    dst_dtype: encoding_to_dtype(dst),
                }
            }
            "rope" => OpKind::Rope {
                head_dim: attr_dim(stmt, "head_dim")
                    .and_then(|d| d.eval(defaults).ok())
                    .unwrap_or(128) as usize,
                rope_theta: f64::from(attr_f32(stmt, "rope_theta", 1_000_000.0)),
                partial_rotary_dim: attr_dim(stmt, "partial_rotary_dim")
                    .and_then(|d| d.eval(defaults).ok())
                    .map(|v| v as usize),
                mrope: attr_bool(stmt, "mrope", false),
            },
            "sdpa" => {
                let kv_ty = &checked.env[&stmt.args[3]];
                OpKind::Sdpa {
                    num_q_heads: attr_dim(stmt, "num_q_heads")
                        .and_then(|d| d.eval(defaults).ok())
                        .unwrap_or(16) as usize,
                    num_kv_heads: attr_dim(stmt, "num_kv_heads")
                        .and_then(|d| d.eval(defaults).ok())
                        .unwrap_or(4) as usize,
                    head_dim: attr_dim(stmt, "head_dim")
                        .and_then(|d| d.eval(defaults).ok())
                        .unwrap_or(128) as usize,
                    causal: attr_bool(stmt, "causal", true),
                    sliding_window: attr_dim(stmt, "sliding_window")
                        .and_then(|d| d.eval(defaults).ok())
                        .map(|v| v as usize),
                    kv_dtype: encoding_to_dtype(kv_ty.dtype),
                    varlen: attr_bool(stmt, "varlen", false),
                }
            }
            "qsa" => {
                let kv_ty = &checked.env[&stmt.args[3]];
                OpKind::Qsa {
                    num_q_heads: attr_dim(stmt, "num_q_heads")
                        .and_then(|d| d.eval(defaults).ok())
                        .unwrap_or(16) as usize,
                    num_kv_heads: attr_dim(stmt, "num_kv_heads")
                        .and_then(|d| d.eval(defaults).ok())
                        .unwrap_or(2) as usize,
                    head_dim: attr_dim(stmt, "head_dim")
                        .and_then(|d| d.eval(defaults).ok())
                        .unwrap_or(256) as usize,
                    topk: attr_dim(stmt, "topk")
                        .and_then(|d| d.eval(defaults).ok())
                        .unwrap_or(512) as usize,
                    compress_ratio: attr_dim(stmt, "compress_ratio")
                        .and_then(|d| d.eval(defaults).ok())
                        .unwrap_or(4) as usize,
                    kv_dtype: encoding_to_dtype(kv_ty.dtype),
                }
            }
            "gdn_recurrent" => {
                let st_ty = &checked.env[&stmt.args[1]];
                OpKind::GdnRecurrent {
                    num_key_heads: attr_dim(stmt, "num_key_heads")
                        .and_then(|d| d.eval(defaults).ok())
                        .unwrap_or(16) as usize,
                    num_value_heads: attr_dim(stmt, "num_value_heads")
                        .and_then(|d| d.eval(defaults).ok())
                        .unwrap_or(32) as usize,
                    head_dim: attr_dim(stmt, "head_dim")
                        .and_then(|d| d.eval(defaults).ok())
                        .unwrap_or(128) as usize,
                    state_dtype: encoding_to_dtype(st_ty.dtype),
                }
            }
            "conv1d" => OpKind::Conv1d {
                channels: checked.env[&stmt.args[0]]
                    .shape
                    .last()
                    .and_then(|d| d.eval(defaults).ok())
                    .unwrap_or(2048) as usize,
                kernel_size: attr_dim(stmt, "kernel_size")
                    .and_then(|d| d.eval(defaults).ok())
                    .unwrap_or(4) as usize,
                dilation: attr_dim(stmt, "dilation")
                    .and_then(|d| d.eval(defaults).ok())
                    .unwrap_or(1) as usize,
            },
            "moe_route" => {
                let rw = &checked.env[&stmt.args[1]];
                OpKind::MoeRoute {
                    num_experts: rw.shape[0].eval(defaults).unwrap_or(256) as usize,
                    top_k: attr_dim(stmt, "top_k")
                        .and_then(|d| d.eval(defaults).ok())
                        .unwrap_or(8) as usize,
                    norm_topk_prob: attr_bool(stmt, "norm_topk_prob", true),
                }
            }
            "moe_experts" => {
                let x_ty = &checked.env[&stmt.args[0]];
                let gu_ty = &checked.env[&stmt.args[3]];
                let down_ty = &checked.env[&stmt.args[4]];
                OpKind::MoeExpertFfn {
                    num_experts: gu_ty.shape[0].eval(defaults).unwrap_or(256) as usize,
                    top_k: attr_dim(stmt, "top_k")
                        .and_then(|d| d.eval(defaults).ok())
                        .unwrap_or(8) as usize,
                    hidden_size: x_ty
                        .shape
                        .last()
                        .and_then(|d| d.eval(defaults).ok())
                        .unwrap_or(2048) as usize,
                    intermediate_size: down_ty
                        .shape
                        .last()
                        .and_then(|d| d.eval(defaults).ok())
                        .unwrap_or(512) as usize,
                    weight_dtype: encoding_to_dtype(gu_ty.dtype),
                    target: ExecTarget::Auto,
                }
            }
            "lm_head" => {
                let w_ty = &checked.env[&stmt.args[1]];
                OpKind::LmHead {
                    vocab_size: w_ty.shape[0].eval(defaults).unwrap_or(248_320) as usize,
                    hidden_size: w_ty.shape[1].eval(defaults).unwrap_or(2048) as usize,
                    weight_dtype: encoding_to_dtype(w_ty.dtype),
                }
            }
            "sample" => OpKind::Sample,
            "all_reduce" => OpKind::AllReduce {
                world_size: attr_dim(stmt, "world_size")
                    .and_then(|d| d.eval(defaults).ok())
                    .unwrap_or(2) as usize,
            },
            _ => {
                // Custom kernel call lowers as a generic residual/linear proxy node preserving exact
                // input/output SSA edges for static activation-arena liveness analysis.
                OpKind::Add
            }
        };

        g.add_node(op_kind, in_ids, out_ids, None, stmt.op.clone());
    }

    for ret_name in &gdef.return_values {
        let tid = ids[ret_name];
        g.mark_output(tid);
    }

    g.validate()?;
    Ok(g)
}

/// Statically type-checks a declarative [`RewriteDef`].
///
/// Verifies:
/// - Unique parameter names and valid finite non-negative `max_abs_tol`.
/// - Every tensor/scalar variable referenced in `lhs`, `rhs`, and `guard` is bound in `params`
///   (and every tensor variable referenced in `rhs` / `guard` is also bound in `params`/`lhs`).
/// - Both `lhs` and `rhs` infer well-typed shapes & dtypes that match exactly.
pub fn typecheck_rewrite(rw: &RewriteDef) -> anyhow::Result<TensorType> {
    ensure!(
        rw.max_abs_tol.is_finite() && rw.max_abs_tol >= 0.0,
        "rewrite `{}`: max_abs_tol must be finite and >= 0.0, found {}",
        rw.name,
        rw.max_abs_tol
    );

    let mut tensor_env: BTreeMap<String, TensorType> = BTreeMap::new();
    let mut scalar_env: BTreeMap<String, RewriteParamType> = BTreeMap::new();
    let mut all_params = BTreeSet::new();
    let mut declared_dims = BTreeSet::new();

    for p in &rw.params {
        ensure!(
            all_params.insert(p.name.clone()),
            "rewrite `{}`: duplicate parameter `{}`",
            rw.name,
            p.name
        );
        match &p.ty {
            RewriteParamType::Tensor { ty, .. } => {
                ensure!(
                    !ty.shape.is_empty(),
                    "rewrite `{}`: tensor parameter `{}` has empty shape `[]`",
                    rw.name,
                    p.name
                );
                for dim in &ty.shape {
                    let mut syms = Vec::new();
                    dim.collect_syms(&mut syms);
                    declared_dims.extend(syms);
                }
                tensor_env.insert(p.name.clone(), ty.clone());
            }
            RewriteParamType::Scalar(_) | RewriteParamType::Bool => {
                scalar_env.insert(p.name.clone(), p.ty.clone());
            }
        }
    }

    let mut lhs_vars = BTreeSet::new();
    let lhs_ty = infer_pattern_type(
        &rw.name,
        "lhs",
        &rw.lhs,
        &tensor_env,
        &scalar_env,
        &declared_dims,
        &mut lhs_vars,
    )?;

    let mut rhs_vars = BTreeSet::new();
    let rhs_ty = infer_pattern_type(
        &rw.name,
        "rhs",
        &rw.rhs,
        &tensor_env,
        &scalar_env,
        &declared_dims,
        &mut rhs_vars,
    )?;

    for v in &rhs_vars {
        ensure!(
            lhs_vars.contains(v) || all_params.contains(v),
            "rewrite `{}`: rhs references unbound variable `{v}`",
            rw.name
        );
    }

    if let Some(guard) = &rw.guard {
        check_rewrite_guard(&rw.name, guard, &tensor_env)?;
    }

    let defaults = BTreeMap::new();
    lhs_ty.check_matches(
        &rhs_ty,
        &defaults,
        &format!("rewrite `{}` lhs vs rhs type mismatch", rw.name),
    )?;
    Ok(lhs_ty)
}

fn check_rewrite_guard(
    rw_name: &str,
    guard: &RewriteGuard,
    tensor_env: &BTreeMap<String, TensorType>,
) -> anyhow::Result<()> {
    match guard {
        RewriteGuard::MaxAbsErrLe(tol) => {
            ensure!(
                tol.is_finite() && *tol >= 0.0,
                "rewrite `{rw_name}`: guard `max_abs_err <= {tol}` must be finite and >= 0"
            );
            Ok(())
        }
        RewriteGuard::DtypeCmp { var, eq, dtype } => {
            let Some(tt) = tensor_env.get(var) else {
                bail!("rewrite `{rw_name}`: guard references unbound tensor variable `{var}`");
            };
            if *eq && tt.dtype != *dtype {
                bail!(
                    "rewrite `{rw_name}`: guard `dtype({var}) == {dtype}` contradicts declared type `{tt}`"
                );
            }
            if !*eq && tt.dtype == *dtype {
                bail!(
                    "rewrite `{rw_name}`: guard `dtype({var}) != {dtype}` contradicts declared type `{tt}`"
                );
            }
            Ok(())
        }
        RewriteGuard::RankCmp { var, op, rank } => {
            let Some(tt) = tensor_env.get(var) else {
                bail!("rewrite `{rw_name}`: guard references unbound tensor variable `{var}`");
            };
            let actual = tt.rank();
            let ok = match op {
                RewriteCmpOp::Eq => actual == *rank,
                RewriteCmpOp::Ne => actual != *rank,
                RewriteCmpOp::Lt => actual < *rank,
                RewriteCmpOp::Le => actual <= *rank,
                RewriteCmpOp::Gt => actual > *rank,
                RewriteCmpOp::Ge => actual >= *rank,
            };
            ensure!(
                ok,
                "rewrite `{rw_name}`: guard `rank({var}) {} {rank}` contradicts declared rank {actual}",
                op.as_str()
            );
            Ok(())
        }
        RewriteGuard::And(a, b) | RewriteGuard::Or(a, b) => {
            check_rewrite_guard(rw_name, a, tensor_env)?;
            check_rewrite_guard(rw_name, b, tensor_env)
        }
    }
}

#[expect(
    clippy::too_many_lines,
    reason = "Recursive pattern type inference covering canonical algebraic and fusion operators."
)]
fn infer_pattern_type(
    rw_name: &str,
    side: &str,
    expr: &PatternExpr,
    tensor_env: &BTreeMap<String, TensorType>,
    scalar_env: &BTreeMap<String, RewriteParamType>,
    declared_dims: &BTreeSet<String>,
    used_vars: &mut BTreeSet<String>,
) -> anyhow::Result<TensorType> {
    match expr {
        PatternExpr::Var(name) => {
            let Some(ty) = tensor_env.get(name) else {
                bail!("rewrite `{rw_name}` ({side}): unbound tensor variable `{name}`");
            };
            used_vars.insert(name.clone());
            Ok(ty.clone())
        }
        PatternExpr::Call { op, args, attrs } => {
            for (k, v) in attrs {
                if let GraphAttrValue::Dim(dim) = v {
                    let mut syms = Vec::new();
                    dim.collect_syms(&mut syms);
                    for sym in syms {
                        ensure!(
                            scalar_env.contains_key(&sym) || declared_dims.contains(&sym),
                            "rewrite `{rw_name}` ({side}): attribute `{k}` on `{op}` references unbound symbol `{sym}`"
                        );
                        used_vars.insert(sym);
                    }
                }
            }

            let mut arg_tys = Vec::with_capacity(args.len());
            for arg in args {
                arg_tys.push(infer_pattern_type(
                    rw_name,
                    side,
                    arg,
                    tensor_env,
                    scalar_env,
                    declared_dims,
                    used_vars,
                )?);
            }

            let defaults = BTreeMap::new();
            let ctx = format!("rewrite `{rw_name}` ({side}) op `{op}`");
            match op.as_str() {
                "add" | "sub" | "mul" | "silu_mul" | "swiglu" => {
                    ensure!(arg_tys.len() == 2, "{ctx}: expects 2 tensor args");
                    arg_tys[0].check_matches(&arg_tys[1], &defaults, &ctx)?;
                    Ok(arg_tys[0].clone())
                }
                "neg" | "silu" | "gelu" => {
                    ensure!(arg_tys.len() == 1, "{ctx}: expects 1 tensor arg");
                    Ok(arg_tys[0].clone())
                }
                "rms_norm" => {
                    ensure!(arg_tys.len() == 2, "{ctx}: expects 2 args (x, w)");
                    let x = &arg_tys[0];
                    let w = &arg_tys[1];
                    ensure!(w.rank() == 1, "{ctx}: weight must be rank-1 `[H]`");
                    let x_last = x.shape.last().context("empty x shape")?;
                    ensure!(
                        x_last.equivalent(&w.shape[0], &defaults),
                        "{ctx}: hidden dim mismatch: x has `{x_last}`, weight has `{}`",
                        w.shape[0]
                    );
                    Ok(x.clone())
                }
                "post_norm_add_rmsnorm" => {
                    ensure!(
                        arg_tys.len() == 3 || arg_tys.len() == 4,
                        "{ctx}: expects 3 args (res, x, w_post) or 4 args (res, x, w_post, w_next)"
                    );
                    let res = &arg_tys[0];
                    let x = &arg_tys[1];
                    let w = &arg_tys[2];
                    res.check_matches(x, &defaults, &format!("{ctx}: res vs x mismatch"))?;
                    ensure!(w.rank() == 1, "{ctx}: weight must be rank-1 `[H]`");
                    let x_last = x.shape.last().context("empty x shape")?;
                    ensure!(
                        x_last.equivalent(&w.shape[0], &defaults),
                        "{ctx}: hidden dim mismatch: x has `{x_last}`, weight has `{}`",
                        w.shape[0]
                    );
                    if let Some(w_next) = arg_tys.get(3) {
                        w_next.check_matches(w, &defaults, &format!("{ctx}: w_next mismatch"))?;
                    }
                    Ok(res.clone())
                }
                "linear" | "lm_head" => {
                    ensure!(
                        arg_tys.len() == 2 || arg_tys.len() == 3,
                        "{ctx}: expects 2 or 3 args (x, w[, bias])"
                    );
                    let x = &arg_tys[0];
                    let w = &arg_tys[1];
                    ensure!(
                        x.rank() >= 2 && w.rank() == 2,
                        "{ctx}: expects x rank >= 2 and weight `[N, K]`"
                    );
                    let x_k = x.shape.last().context("empty x shape")?;
                    ensure!(
                        x_k.equivalent(&w.shape[1], &defaults),
                        "{ctx}: inner dim K mismatch: x has `{x_k}`, weight has `{}`",
                        w.shape[1]
                    );
                    let mut out_shape = x.shape[..x.shape.len() - 1].to_vec();
                    out_shape.push(w.shape[0].clone());
                    let out_dtype = attrs
                        .get("out_dtype")
                        .and_then(|v| match v {
                            GraphAttrValue::Encoding(e) => Some(*e),
                            _ => None,
                        })
                        .unwrap_or(x.dtype);
                    Ok(TensorType::new(out_shape, out_dtype))
                }
                "swiglu_linear" => {
                    ensure!(
                        arg_tys.len() == 3,
                        "{ctx}: expects 3 args (x, w_gate, w_up)"
                    );
                    let x = &arg_tys[0];
                    let wg = &arg_tys[1];
                    let wu = &arg_tys[2];
                    ensure!(
                        wg.rank() == 2 && wu.rank() == 2,
                        "{ctx}: weights must be `[I, H]`"
                    );
                    wg.check_matches(wu, &defaults, &format!("{ctx}: w_gate vs w_up mismatch"))?;
                    let x_k = x.shape.last().context("empty x shape")?;
                    ensure!(
                        x_k.equivalent(&wg.shape[1], &defaults),
                        "{ctx}: hidden dim mismatch: x has `{x_k}`, weight has `{}`",
                        wg.shape[1]
                    );
                    let mut out_shape = x.shape[..x.shape.len() - 1].to_vec();
                    out_shape.push(wg.shape[0].clone());
                    Ok(TensorType::new(out_shape, x.dtype))
                }
                "cast_quant" => {
                    ensure!(arg_tys.len() == 1, "{ctx}: expects 1 arg");
                    let Some(GraphAttrValue::Encoding(dst)) = attrs.get("dtype") else {
                        bail!("{ctx}: requires `dtype = <enc>`");
                    };
                    Ok(TensorType::new(arg_tys[0].shape.clone(), *dst))
                }
                other => bail!("{ctx}: unsupported pattern operator `{other}`"),
            }
        }
    }
}

#[cfg(feature = "reference-eval")]
#[derive(Clone)]
struct EvalTensor {
    shape: Vec<usize>,
    dtype: QuantEncoding,
    data: Vec<f64>,
}

#[cfg(feature = "reference-eval")]
impl EvalTensor {
    fn quantize_round_trip(dtype: QuantEncoding, val: f64) -> f64 {
        match dtype {
            QuantEncoding::Bf16 => bf16_to_f64(f64_to_bf16(val)),
            QuantEncoding::F16 => f16_to_f64(f64_to_f16(val)),
            QuantEncoding::F32 => f64::from(val as f32),
            _ => val,
        }
    }
}

/// Verifies numerical soundness of a declarative `.lam` [`RewriteDef`] using `reference_eval`.
///
/// 1. Runs static [`typecheck_rewrite`] to reject unbound variables or dtype/shape mismatches.
/// 2. Instantiates concrete small shapes for symbolic dimensions and evaluates both `lhs` and
///    `rhs` across deterministic normal + edge-case concrete inputs (near-zero, alternating signs,
///    and large-magnitude stress vectors).
/// 3. Asserts matching output shapes/dtypes, zero NaNs/Infs, and `max_abs_diff <= rw.max_abs_tol`.
///
/// # Errors
/// Returns a descriptive `Err(String)` if typechecking fails, an operator is unsupported,
/// any NaN/Inf is produced, or `max_abs_diff > rw.max_abs_tol`.
#[cfg(feature = "reference-eval")]
#[expect(
    clippy::too_many_lines,
    reason = "Instantiates deterministic + edge-case input vectors, evaluates lhs/rhs via reference_eval, and verifies tolerance."
)]
pub fn verify_rewrite_soundness(rw: &RewriteDef) -> Result<RewriteVerifyReport, String> {
    typecheck_rewrite(rw).map_err(|e| e.to_string())?;

    // Assign deterministic small concrete sizes to all symbolic dimensions.
    let mut dim_env: BTreeMap<String, u64> = BTreeMap::new();
    for p in &rw.params {
        if let RewriteParamType::Tensor { ty, .. } = &p.ty {
            for d in &ty.shape {
                let mut syms = Vec::new();
                d.collect_syms(&mut syms);
                for sym in syms {
                    dim_env
                        .entry(sym.clone())
                        .or_insert_with(|| match sym.as_str() {
                            "B" | "M" | "S" => 3,
                            _ => 16,
                        });
                }
            }
        }
    }

    // Four test profiles: normal pseudo-random, tiny/near-zero edge case, large magnitude, alternating signs.
    let profiles: [(u64, f64, f64); 4] = [
        (0x9E37_79B9_7F4A_7C15, 1.0, 1e-5),
        (0xBF58_476D_1CE4_E5B9, 1e-3, 1e-6),
        (0x94D0_49BB_1331_11EB, 4.0, 1e-5),
        (0xD6E8_FEB8_6659_FD93, 0.5, 1e-4),
    ];

    let mut max_abs_diff = 0.0_f64;
    let mut elements_checked = 0usize;

    for (case_idx, &(seed_base, scale, eps_val)) in profiles.iter().enumerate() {
        let mut tensor_vals: BTreeMap<String, EvalTensor> = BTreeMap::new();
        let mut scalar_vals: BTreeMap<String, f64> = BTreeMap::new();
        let mut bool_vals: BTreeMap<String, bool> = BTreeMap::new();

        for (p_idx, p) in rw.params.iter().enumerate() {
            match &p.ty {
                RewriteParamType::Tensor { ty, .. } => {
                    let mut shape = Vec::with_capacity(ty.shape.len());
                    for d in &ty.shape {
                        let v = d
                            .eval(&dim_env)
                            .map_err(|e| format!("rewrite `{}` dim eval failed: {e}", rw.name))?;
                        shape.push(v as usize);
                    }
                    let numel: usize = shape.iter().product();
                    let mut state =
                        seed_base ^ ((p_idx as u64 + 1).wrapping_mul(0x517C_C1B7_2722_0A95));
                    let mut data = Vec::with_capacity(numel);
                    for idx in 0..numel {
                        state = state
                            .wrapping_mul(6_364_136_223_846_793_005)
                            .wrapping_add(1_442_695_040_888_963_407);
                        let u = ((state >> 11) as f64) / ((1u64 << 53) as f64);
                        let raw = if case_idx == 1 && idx % 4 == 0 {
                            0.0
                        } else if case_idx == 3 {
                            let sign = if idx % 2 == 0 { 1.0 } else { -1.0 };
                            sign * (0.25 + u) * scale
                        } else {
                            (u * 2.0 - 1.0) * scale
                        };
                        data.push(EvalTensor::quantize_round_trip(ty.dtype, raw));
                    }
                    tensor_vals.insert(
                        p.name.clone(),
                        EvalTensor {
                            shape,
                            dtype: ty.dtype,
                            data,
                        },
                    );
                }
                RewriteParamType::Scalar(_) => {
                    scalar_vals.insert(p.name.clone(), eps_val);
                }
                RewriteParamType::Bool => {
                    bool_vals.insert(p.name.clone(), case_idx % 2 == 0);
                }
            }
        }

        let lhs_out = eval_pattern_expr(&rw.lhs, &tensor_vals, &scalar_vals, &bool_vals)?;
        let rhs_out = eval_pattern_expr(&rw.rhs, &tensor_vals, &scalar_vals, &bool_vals)?;

        if lhs_out.shape != rhs_out.shape {
            return Err(format!(
                "rewrite `{}` case #{case_idx}: output shape mismatch {:?} vs {:?}",
                rw.name, lhs_out.shape, rhs_out.shape
            ));
        }
        if lhs_out.dtype != rhs_out.dtype {
            return Err(format!(
                "rewrite `{}` case #{case_idx}: output dtype mismatch {} vs {}",
                rw.name, lhs_out.dtype, rhs_out.dtype
            ));
        }

        for (i, (&lv, &rv)) in lhs_out.data.iter().zip(&rhs_out.data).enumerate() {
            if !lv.is_finite() || !rv.is_finite() {
                return Err(format!(
                    "rewrite `{}` case #{case_idx} elem #{i}: non-finite output (lhs={lv}, rhs={rv})",
                    rw.name
                ));
            }
            let diff = (lv - rv).abs();
            if diff > max_abs_diff {
                max_abs_diff = diff;
            }
            elements_checked += 1;
        }
    }

    if max_abs_diff > rw.max_abs_tol {
        return Err(format!(
            "rewrite `{}` failed numerical soundness: max_abs_diff = {max_abs_diff:.6e} exceeds tolerance {:.6e}",
            rw.name, rw.max_abs_tol
        ));
    }

    Ok(RewriteVerifyReport {
        name: rw.name.clone(),
        cases_tested: profiles.len(),
        elements_checked,
        max_abs_diff,
        tolerance: rw.max_abs_tol,
    })
}

#[cfg(feature = "reference-eval")]
fn eval_attr_f64(
    attrs: &BTreeMap<String, GraphAttrValue>,
    key: &str,
    default: f64,
    scalar_vals: &BTreeMap<String, f64>,
) -> Result<f64, String> {
    let Some(v) = attrs.get(key) else {
        return Ok(default);
    };
    match v {
        GraphAttrValue::Float(f) => Ok(*f),
        GraphAttrValue::Dim(DimExpr::Const(c)) => Ok(*c as f64),
        GraphAttrValue::Dim(DimExpr::Sym(name)) => scalar_vals
            .get(name)
            .copied()
            .ok_or_else(|| format!("unbound scalar attribute `{name}`")),
        other => Err(format!(
            "attribute `{key}` cannot be evaluated as f64: {other:?}"
        )),
    }
}

#[cfg(feature = "reference-eval")]
fn eval_attr_bool(
    attrs: &BTreeMap<String, GraphAttrValue>,
    key: &str,
    default: bool,
    bool_vals: &BTreeMap<String, bool>,
) -> Result<bool, String> {
    let Some(v) = attrs.get(key) else {
        return Ok(default);
    };
    match v {
        GraphAttrValue::Bool(b) => Ok(*b),
        GraphAttrValue::Dim(DimExpr::Sym(name)) => bool_vals
            .get(name)
            .copied()
            .ok_or_else(|| format!("unbound bool attribute `{name}`")),
        other => Err(format!(
            "attribute `{key}` cannot be evaluated as bool: {other:?}"
        )),
    }
}

#[cfg(feature = "reference-eval")]
#[expect(
    clippy::too_many_lines,
    reason = "Reference evaluator for pattern expressions backed by reference_eval primitives."
)]
fn eval_pattern_expr(
    expr: &PatternExpr,
    tensors: &BTreeMap<String, EvalTensor>,
    scalars: &BTreeMap<String, f64>,
    bools: &BTreeMap<String, bool>,
) -> Result<EvalTensor, String> {
    match expr {
        PatternExpr::Var(name) => tensors
            .get(name)
            .cloned()
            .ok_or_else(|| format!("unbound tensor `{name}`")),
        PatternExpr::Call { op, args, attrs } => {
            let mut vals = Vec::with_capacity(args.len());
            for arg in args {
                vals.push(eval_pattern_expr(arg, tensors, scalars, bools)?);
            }
            match op.as_str() {
                "add" => {
                    let (a, b) = (&vals[0], &vals[1]);
                    if a.dtype == QuantEncoding::Bf16 {
                        let mut dst: Vec<u16> = a.data.iter().map(|&v| f64_to_bf16(v)).collect();
                        let src: Vec<u16> = b.data.iter().map(|&v| f64_to_bf16(v)).collect();
                        ref_add_inplace_bf16(&mut dst, &src);
                        let data = dst.into_iter().map(bf16_to_f64).collect();
                        Ok(EvalTensor {
                            shape: a.shape.clone(),
                            dtype: a.dtype,
                            data,
                        })
                    } else {
                        let data = a
                            .data
                            .iter()
                            .zip(&b.data)
                            .map(|(&x, &y)| EvalTensor::quantize_round_trip(a.dtype, x + y))
                            .collect();
                        Ok(EvalTensor {
                            shape: a.shape.clone(),
                            dtype: a.dtype,
                            data,
                        })
                    }
                }
                "sub" => {
                    let (a, b) = (&vals[0], &vals[1]);
                    let data = a
                        .data
                        .iter()
                        .zip(&b.data)
                        .map(|(&x, &y)| EvalTensor::quantize_round_trip(a.dtype, x - y))
                        .collect();
                    Ok(EvalTensor {
                        shape: a.shape.clone(),
                        dtype: a.dtype,
                        data,
                    })
                }
                "mul" => {
                    let (a, b) = (&vals[0], &vals[1]);
                    let data = a
                        .data
                        .iter()
                        .zip(&b.data)
                        .map(|(&x, &y)| EvalTensor::quantize_round_trip(a.dtype, x * y))
                        .collect();
                    Ok(EvalTensor {
                        shape: a.shape.clone(),
                        dtype: a.dtype,
                        data,
                    })
                }
                "neg" => {
                    let a = &vals[0];
                    let data = a.data.iter().map(|&x| -x).collect();
                    Ok(EvalTensor {
                        shape: a.shape.clone(),
                        dtype: a.dtype,
                        data,
                    })
                }
                "silu" => {
                    let a = &vals[0];
                    let data = a
                        .data
                        .iter()
                        .map(|&x| {
                            let s = x / (1.0 + (-x).exp());
                            EvalTensor::quantize_round_trip(a.dtype, s)
                        })
                        .collect();
                    Ok(EvalTensor {
                        shape: a.shape.clone(),
                        dtype: a.dtype,
                        data,
                    })
                }
                "silu_mul" | "swiglu" => {
                    let (gate, up) = (&vals[0], &vals[1]);
                    if gate.dtype == QuantEncoding::Bf16 {
                        let g_bf16: Vec<u16> = gate.data.iter().map(|&v| f64_to_bf16(v)).collect();
                        let u_bf16: Vec<u16> = up.data.iter().map(|&v| f64_to_bf16(v)).collect();
                        let out_bf16 = ref_swiglu_bf16(&g_bf16, &u_bf16);
                        Ok(EvalTensor {
                            shape: gate.shape.clone(),
                            dtype: gate.dtype,
                            data: out_bf16.into_iter().map(bf16_to_f64).collect(),
                        })
                    } else {
                        let data = gate
                            .data
                            .iter()
                            .zip(&up.data)
                            .map(|(&g, &u)| {
                                let s = (g / (1.0 + (-g).exp())) * u;
                                EvalTensor::quantize_round_trip(gate.dtype, s)
                            })
                            .collect();
                        Ok(EvalTensor {
                            shape: gate.shape.clone(),
                            dtype: gate.dtype,
                            data,
                        })
                    }
                }
                "rms_norm" => {
                    let (x, w) = (&vals[0], &vals[1]);
                    let dim = *x.shape.last().ok_or("empty x shape")?;
                    let rows = x.data.len() / dim;
                    let eps = eval_attr_f64(attrs, "eps", 1e-6, scalars)?;
                    let one_plus = eval_attr_bool(attrs, "one_plus_weight", false, bools)?;
                    let mode = if one_plus {
                        NormWeightMode::OnePlusW
                    } else {
                        NormWeightMode::Standard
                    };
                    if x.dtype == QuantEncoding::Bf16 {
                        let x_bf16: Vec<u16> = x.data.iter().map(|&v| f64_to_bf16(v)).collect();
                        let w_bf16: Vec<u16> = w.data.iter().map(|&v| f64_to_bf16(v)).collect();
                        let y_bf16 = ref_rmsnorm_bf16(&x_bf16, Some(&w_bf16), rows, dim, eps, mode);
                        Ok(EvalTensor {
                            shape: x.shape.clone(),
                            dtype: x.dtype,
                            data: y_bf16.into_iter().map(bf16_to_f64).collect(),
                        })
                    } else {
                        let mut data = vec![0.0; x.data.len()];
                        for r in 0..rows {
                            let row = &x.data[r * dim..(r + 1) * dim];
                            let ss: f64 = row.iter().map(|&v| v * v).sum();
                            let inv = 1.0 / (ss / (dim as f64) + eps).sqrt();
                            for c in 0..dim {
                                let scale = if one_plus { 1.0 + w.data[c] } else { w.data[c] };
                                data[r * dim + c] =
                                    EvalTensor::quantize_round_trip(x.dtype, row[c] * inv * scale);
                            }
                        }
                        Ok(EvalTensor {
                            shape: x.shape.clone(),
                            dtype: x.dtype,
                            data,
                        })
                    }
                }
                "post_norm_add_rmsnorm" => {
                    let (res, x, w_post) = (&vals[0], &vals[1], &vals[2]);
                    let dim = *x.shape.last().ok_or("empty x shape")?;
                    let rows = x.data.len() / dim;
                    let eps = eval_attr_f64(attrs, "eps", 1e-6, scalars)?;
                    let do_next = vals.len() == 4;
                    let w_next = if do_next { &vals[3] } else { w_post };
                    if x.dtype == QuantEncoding::Bf16 {
                        let mut res_bf16: Vec<u16> =
                            res.data.iter().map(|&v| f64_to_bf16(v)).collect();
                        let x_bf16: Vec<u16> = x.data.iter().map(|&v| f64_to_bf16(v)).collect();
                        let post_w_bf16: Vec<u16> =
                            w_post.data.iter().map(|&v| f64_to_bf16(v)).collect();
                        let next_w_bf16: Vec<u16> =
                            w_next.data.iter().map(|&v| f64_to_bf16(v)).collect();
                        let next_bf16 = ref_post_norm_add_rmsnorm_bf16(
                            &mut res_bf16,
                            &x_bf16,
                            &post_w_bf16,
                            &next_w_bf16,
                            rows,
                            dim,
                            eps,
                            eps,
                            do_next,
                        );
                        let out_bf16 = if do_next { next_bf16 } else { res_bf16 };
                        Ok(EvalTensor {
                            shape: res.shape.clone(),
                            dtype: res.dtype,
                            data: out_bf16.into_iter().map(bf16_to_f64).collect(),
                        })
                    } else {
                        let mut updated = vec![0.0; res.data.len()];
                        for r in 0..rows {
                            let row = &x.data[r * dim..(r + 1) * dim];
                            let ss: f64 = row.iter().map(|&v| v * v).sum();
                            let inv = 1.0 / (ss / (dim as f64) + eps).sqrt();
                            for c in 0..dim {
                                let post = EvalTensor::quantize_round_trip(
                                    x.dtype,
                                    row[c] * inv * (1.0 + w_post.data[c]),
                                );
                                updated[r * dim + c] = EvalTensor::quantize_round_trip(
                                    res.dtype,
                                    res.data[r * dim + c] + post,
                                );
                            }
                        }
                        Ok(EvalTensor {
                            shape: res.shape.clone(),
                            dtype: res.dtype,
                            data: updated,
                        })
                    }
                }
                "linear" | "lm_head" => {
                    let (act, weight) = (&vals[0], &vals[1]);
                    let k_dim = *act.shape.last().ok_or("empty x shape")?;
                    let rows = act.data.len() / k_dim;
                    let cols = weight.shape[0];
                    let out_dtype = attrs
                        .get("out_dtype")
                        .and_then(|v| match v {
                            GraphAttrValue::Encoding(enc) => Some(*enc),
                            _ => None,
                        })
                        .unwrap_or(act.dtype);
                    let mut out_shape = act.shape[..act.shape.len() - 1].to_vec();
                    out_shape.push(cols);
                    if act.dtype == QuantEncoding::Bf16 && out_dtype == QuantEncoding::Bf16 {
                        let x_bf16: Vec<u16> = act.data.iter().map(|&v| f64_to_bf16(v)).collect();
                        let w_bf16: Vec<u16> =
                            weight.data.iter().map(|&v| f64_to_bf16(v)).collect();
                        let out = ref_gemm_bf16(&x_bf16, &w_bf16, rows, cols, k_dim);
                        Ok(EvalTensor {
                            shape: out_shape,
                            dtype: out_dtype,
                            data: out.into_iter().map(bf16_to_f64).collect(),
                        })
                    } else {
                        let mut data = vec![0.0; rows * cols];
                        for row in 0..rows {
                            for col in 0..cols {
                                let mut acc = 0.0;
                                for kk in 0..k_dim {
                                    acc +=
                                        act.data[row * k_dim + kk] * weight.data[col * k_dim + kk];
                                }
                                data[row * cols + col] =
                                    EvalTensor::quantize_round_trip(out_dtype, acc);
                            }
                        }
                        Ok(EvalTensor {
                            shape: out_shape,
                            dtype: out_dtype,
                            data,
                        })
                    }
                }
                "swiglu_linear" => {
                    let g = eval_pattern_expr(
                        &PatternExpr::Call {
                            op: "linear".to_owned(),
                            args: vec![args[0].clone(), args[1].clone()],
                            attrs: BTreeMap::new(),
                        },
                        tensors,
                        scalars,
                        bools,
                    )?;
                    let u = eval_pattern_expr(
                        &PatternExpr::Call {
                            op: "linear".to_owned(),
                            args: vec![args[0].clone(), args[2].clone()],
                            attrs: BTreeMap::new(),
                        },
                        tensors,
                        scalars,
                        bools,
                    )?;
                    let mut tmp = tensors.clone();
                    tmp.insert("__g".to_owned(), g);
                    tmp.insert("__u".to_owned(), u);
                    eval_pattern_expr(
                        &PatternExpr::Call {
                            op: "swiglu".to_owned(),
                            args: vec![
                                PatternExpr::Var("__g".to_owned()),
                                PatternExpr::Var("__u".to_owned()),
                            ],
                            attrs: BTreeMap::new(),
                        },
                        &tmp,
                        scalars,
                        bools,
                    )
                }
                other => Err(format!(
                    "unsupported pattern operator `{other}` in evaluator"
                )),
            }
        }
    }
}

#[cfg(all(test, feature = "reference-eval"))]
mod rewrite_tests {
    use super::*;
    use crate::lang::{format_lam_module, parse_lam_module};

    #[test]
    fn rewrite_fuse_post_norm_add_roundtrips_typechecks_and_verifies_sound() {
        let src = r"rewrite fuse_post_norm_add(
    x: Tensor<[B, H], bf16>,
    res: Tensor<[B, H], bf16>,
    w: weight Tensor<[H], bf16>,
    eps: f32,
) {
    add(res, rms_norm(x, w, eps = eps, one_plus_weight = true))
        => post_norm_add_rmsnorm(res, x, w, eps = eps)
        where max_abs_err <= 1e-2 && dtype(x) == bf16;
}
";
        let module = parse_lam_module(src).expect("parse rewrite module");
        assert_eq!(module.rewrites.len(), 1);
        let printed = format_lam_module(&module);
        let reparsed = parse_lam_module(&printed).expect("reparse printed rewrite module");
        assert_eq!(module, reparsed, "rewrite AST must round-trip losslessly");
        assert_eq!(
            format_lam_module(&reparsed),
            printed,
            "rewrite formatter must be idempotent"
        );

        typecheck_module(&module).expect("typecheck rewrite module");
        let report =
            verify_rewrite_soundness(&module.rewrites[0]).expect("fuse_post_norm_add is sound");
        assert_eq!(report.name, "fuse_post_norm_add");
        assert!(report.max_abs_diff <= 1e-2);
        assert!(report.elements_checked > 0);
    }

    #[test]
    fn rewrite_fuse_swiglu_verifies_sound() {
        let src = r"rewrite fuse_swiglu(
    gate: Tensor<[B, I], bf16>,
    up: Tensor<[B, I], bf16>,
) {
    mul(silu(gate), up)
        => swiglu(gate, up)
        where max_abs_err <= 1e-1 && dtype(gate) == bf16 && rank(gate) == 2;
}
";
        let module = parse_lam_module(src).expect("parse fuse_swiglu");
        let printed = format_lam_module(&module);
        let reparsed = parse_lam_module(&printed).expect("reparse fuse_swiglu");
        assert_eq!(module, reparsed);
        typecheck_module(&module).expect("typecheck fuse_swiglu");
        let report = verify_rewrite_soundness(&module.rewrites[0]).expect("fuse_swiglu is sound");
        assert!(report.max_abs_diff <= 1e-1);
    }

    #[test]
    fn negative_unsound_rewrite_add_to_sub_is_rejected() {
        let src = r"rewrite bad_add_to_sub(
    a: Tensor<[B, H], f32>,
    b: Tensor<[B, H], f32>,
) {
    add(a, b)
        => sub(a, b)
        where max_abs_err <= 1e-3;
}
";
        let module = parse_lam_module(src).expect("parse bad rewrite");
        typecheck_module(&module).expect("types match so typecheck passes");
        let err = verify_rewrite_soundness(&module.rewrites[0])
            .expect_err("unsound add => sub must be rejected");
        assert!(
            err.contains("failed numerical soundness"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn negative_mismatched_dtype_shape_and_unbound_var_are_rejected() {
        let mismatched_dtype = r"rewrite bad_dtype(
    a: Tensor<[B, H], bf16>,
    b: Tensor<[B, H], f32>,
) {
    a => b;
}
";
        let m1 = parse_lam_module(mismatched_dtype).expect("parse");
        assert!(typecheck_module(&m1).is_err());
        assert!(verify_rewrite_soundness(&m1.rewrites[0]).is_err());

        let mismatched_shape = r"rewrite bad_shape(
    a: Tensor<[B, H], bf16>,
    b: Tensor<[B, N], bf16>,
) {
    a => b;
}
";
        let m2 = parse_lam_module(mismatched_shape).expect("parse");
        assert!(typecheck_module(&m2).is_err());

        let unbound = r"rewrite bad_unbound(
    a: Tensor<[B, H], bf16>,
) {
    a => add(a, ghost);
}
";
        let m3 = parse_lam_module(unbound).expect("parse");
        assert!(typecheck_module(&m3).is_err());
    }
}
