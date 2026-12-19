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

use crate::{
    dsl::{ArgRole, KernelBody, KernelProgram, QuantEncoding},
    graph::{DType, Dim, ExecTarget, ModelGraph, OpKind, Shape, TensorId},
};

use super::{
    graph_ast::{GraphAttrValue, GraphDef, GraphStmt, LamModule},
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

/// Type-checks every `kernel` and `graph` in a [`LamModule`].
pub fn typecheck_module(module: &LamModule) -> anyhow::Result<Vec<CheckedGraph>> {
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
                let kernel_args: Option<Vec<crate::dsl::KernelArgSpec>> = match &kernel.body {
                    KernelBody::Custom(custom) => Some(custom.args.clone()),
                    KernelBody::TileProgram(tp) => Some(tp.to_cuda_abi().0),
                    KernelBody::Contract(c) => Some(c.to_cuda_abi().0),
                    KernelBody::TiledGemmDesc(g) => Some(g.to_cuda_abi().0),
                    KernelBody::Scan(s) => Some(s.to_cuda_abi().0),
                    KernelBody::AttentionDesc(a) => Some(a.to_cuda_abi().0),
                    KernelBody::DflashDesc(d) => Some(d.to_cuda_abi().0),
                    KernelBody::UtilityDesc(u) => Some(u.to_cuda_abi().0),
                    KernelBody::MoeDesc(m) => Some(m.to_cuda_abi().0),
                    _ => None,
                };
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

fn attr_f32(stmt: &GraphStmt, key: &str, default: f32) -> f32 {
    match stmt.attrs.get(key) {
        Some(GraphAttrValue::Float(f)) => *f as f32,
        Some(GraphAttrValue::Dim(DimExpr::Const(n))) => *n as f32,
        _ => default,
    }
}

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
