//! Built-in [`ScalarKernelSpec`] constructors for common row-reduction, pointwise, gather,
//! training, and Hyper-Connections kernels lowered through 4-pass-verified `BlockIr`.

use crate::{
    dsl::{
        epilogue_expr::TileParam,
        scalar_ir::{
            ScalarBinaryOp, ScalarBound, ScalarDomain, ScalarExpr, ScalarIndex, ScalarKernelSpec,
            ScalarReduceOp, ScalarStmt, ScalarUnaryOp,
        },
        spec::{ArgRole, MemLayout, QuantEncoding},
    },
    dtype::{PointwiseOp, PointwiseStep},
};

fn buf_param(name: &str, role: ArgRole, encoding: QuantEncoding, read_only: bool) -> TileParam {
    TileParam::Buffer {
        name: name.to_owned(),
        role,
        encoding,
        read_only,
        layout: MemLayout::RowMajor,
        shape: None,
    }
}

fn scalar_param(name: &str, encoding: QuantEncoding) -> TileParam {
    TileParam::Scalar {
        name: name.to_owned(),
        encoding,
    }
}

fn var(name: &str) -> ScalarExpr {
    ScalarExpr::Var(name.to_owned())
}

const fn fl(v: f64) -> ScalarExpr {
    ScalarExpr::Float(v)
}

const fn int(v: u64) -> ScalarExpr {
    ScalarExpr::Int(v)
}

fn un(op: ScalarUnaryOp, expr: ScalarExpr) -> ScalarExpr {
    ScalarExpr::Unary {
        op,
        expr: Box::new(expr),
    }
}

fn bin(op: ScalarBinaryOp, lhs: ScalarExpr, rhs: ScalarExpr) -> ScalarExpr {
    ScalarExpr::Binary {
        op,
        lhs: Box::new(lhs),
        rhs: Box::new(rhs),
    }
}

fn add(a: ScalarExpr, b: ScalarExpr) -> ScalarExpr {
    bin(ScalarBinaryOp::Add, a, b)
}

fn sub(a: ScalarExpr, b: ScalarExpr) -> ScalarExpr {
    bin(ScalarBinaryOp::Sub, a, b)
}

fn mul(a: ScalarExpr, b: ScalarExpr) -> ScalarExpr {
    bin(ScalarBinaryOp::Mul, a, b)
}

fn div(a: ScalarExpr, b: ScalarExpr) -> ScalarExpr {
    bin(ScalarBinaryOp::Div, a, b)
}

fn rem(a: ScalarExpr, b: ScalarExpr) -> ScalarExpr {
    bin(ScalarBinaryOp::Rem, a, b)
}

fn lt(a: ScalarExpr, b: ScalarExpr) -> ScalarExpr {
    bin(ScalarBinaryOp::Lt, a, b)
}

fn eq(a: ScalarExpr, b: ScalarExpr) -> ScalarExpr {
    bin(ScalarBinaryOp::Eq, a, b)
}

fn u32_cast(expr: ScalarExpr) -> ScalarExpr {
    un(ScalarUnaryOp::CastU32, expr)
}

fn f32_cast(expr: ScalarExpr) -> ScalarExpr {
    un(ScalarUnaryOp::CastF32, expr)
}

fn load1(buf: &str, idx: ScalarExpr) -> ScalarExpr {
    ScalarExpr::Load {
        buf: buf.to_owned(),
        index: ScalarIndex::Idx1(Box::new(idx)),
    }
}

fn load2(buf: &str, r: ScalarExpr, c: ScalarExpr) -> ScalarExpr {
    ScalarExpr::Load {
        buf: buf.to_owned(),
        index: ScalarIndex::Idx2(Box::new(r), Box::new(c)),
    }
}

fn store1(buf: &str, idx: ScalarExpr, value: ScalarExpr) -> ScalarStmt {
    ScalarStmt::Store {
        buf: buf.to_owned(),
        index: ScalarIndex::Idx1(Box::new(idx)),
        value,
    }
}

fn store2(buf: &str, r: ScalarExpr, c: ScalarExpr, value: ScalarExpr) -> ScalarStmt {
    ScalarStmt::Store {
        buf: buf.to_owned(),
        index: ScalarIndex::Idx2(Box::new(r), Box::new(c)),
        value,
    }
}

fn atomic_add1(buf: &str, idx: ScalarExpr, value: ScalarExpr) -> ScalarStmt {
    ScalarStmt::AtomicAdd {
        buf: buf.to_owned(),
        index: ScalarIndex::Idx1(Box::new(idx)),
        value,
    }
}

fn fma(a: ScalarExpr, b: ScalarExpr, c: ScalarExpr) -> ScalarExpr {
    ScalarExpr::Fma {
        a: Box::new(a),
        b: Box::new(b),
        c: Box::new(c),
    }
}

fn sel(cond: ScalarExpr, then_val: ScalarExpr, else_val: ScalarExpr) -> ScalarExpr {
    ScalarExpr::Select {
        cond: Box::new(cond),
        then_val: Box::new(then_val),
        else_val: Box::new(else_val),
    }
}

fn red(op: ScalarReduceOp, expr: ScalarExpr) -> ScalarExpr {
    ScalarExpr::Reduce {
        op,
        expr: Box::new(expr),
    }
}

fn let_stmt(name: &str, expr: ScalarExpr) -> ScalarStmt {
    ScalarStmt::Let {
        name: name.to_owned(),
        expr,
    }
}

fn if_stmt(
    cond: ScalarExpr,
    then_stmts: Vec<ScalarStmt>,
    else_stmts: Vec<ScalarStmt>,
) -> ScalarStmt {
    ScalarStmt::If {
        cond,
        then_stmts,
        else_stmts,
    }
}

fn map_domain(bound: &str) -> ScalarDomain {
    ScalarDomain::Map {
        var: "idx".to_owned(),
        bound: ScalarBound::Param(bound.to_owned()),
    }
}

fn rows_domain(rows_bound: ScalarBound, cols_bound: ScalarBound) -> ScalarDomain {
    ScalarDomain::ReduceRows {
        group_var: None,
        groups_bound: None,
        row_var: "r".to_owned(),
        rows_bound,
        col_var: "c".to_owned(),
        cols_bound,
    }
}

fn rows_param_domain(rows: &str, cols: &str) -> ScalarDomain {
    rows_domain(
        ScalarBound::Param(rows.to_owned()),
        ScalarBound::Param(cols.to_owned()),
    )
}

fn inv_rms_expr(x_var: &str) -> ScalarExpr {
    un(
        ScalarUnaryOp::Rsqrt,
        add(
            red(ScalarReduceOp::Mean, mul(var(x_var), var(x_var))),
            var("eps"),
        ),
    )
}

fn rope_angle_expr(pos: ScalarExpr, pair: ScalarExpr, rope_theta: f32, rot_f: f64) -> ScalarExpr {
    div(
        pos,
        bin(
            ScalarBinaryOp::Pow,
            fl(f64::from(rope_theta)),
            div(mul(f32_cast(pair), fl(2.0)), fl(rot_f)),
        ),
    )
}

impl ScalarKernelSpec {
    /// Constructs a generic RMSNorm [`ScalarKernelSpec`] with optional `(1 + w)` centering,
    /// fused in-place residual add (`x += residual`), and optional dynamic per-row INT8 output
    /// quantization.
    #[must_use]
    pub fn rms_norm(
        one_plus_weight: bool,
        residual_add: bool,
        act_enc: QuantEncoding,
        out_enc: QuantEncoding,
    ) -> Self {
        let store_out_enc = match out_enc {
            QuantEncoding::Mxfp8 | QuantEncoding::Nvfp4 => QuantEncoding::Fp8E4m3,
            other => other,
        };
        let int8_quant = out_enc == QuantEncoding::Int8;
        let mut params = vec![
            buf_param(
                "x",
                if residual_add {
                    ArgRole::State
                } else {
                    ArgRole::ActivationIn
                },
                act_enc,
                !residual_add,
            ),
            buf_param("weight", ArgRole::ReadOnlyWeight, act_enc, true),
            buf_param("out", ArgRole::Output, store_out_enc, false),
        ];
        if residual_add {
            params.push(buf_param("residual", ArgRole::ActivationIn, act_enc, true));
        }
        if int8_quant {
            params.push(buf_param(
                "out_scales",
                ArgRole::Output,
                QuantEncoding::F32,
                false,
            ));
        }
        params.extend([
            scalar_param("rows", QuantEncoding::I32),
            scalar_param("hidden", QuantEncoding::I32),
            scalar_param("eps", QuantEncoding::F32),
        ]);

        let w = load1("weight", var("c"));
        let scale = if one_plus_weight { add(fl(1.0), w) } else { w };
        let mut stmts = Vec::with_capacity(8);
        if residual_add {
            stmts.push(store2(
                "x",
                var("r"),
                var("c"),
                add(
                    load2("x", var("r"), var("c")),
                    load2("residual", var("r"), var("c")),
                ),
            ));
        }
        stmts.push(let_stmt("xv", load2("x", var("r"), var("c"))));
        stmts.push(let_stmt("inv_rms", inv_rms_expr("xv")));
        let normed = mul(mul(var("xv"), var("inv_rms")), scale);
        if int8_quant {
            stmts.extend([
                let_stmt("y", normed),
                let_stmt(
                    "row_amax",
                    red(ScalarReduceOp::Max, un(ScalarUnaryOp::Abs, var("y"))),
                ),
                let_stmt(
                    "row_scale",
                    bin(
                        ScalarBinaryOp::Max,
                        div(var("row_amax"), fl(127.0)),
                        fl(1.0e-20),
                    ),
                ),
                if_stmt(
                    eq(var("c"), int(0)),
                    vec![store1("out_scales", var("r"), var("row_scale"))],
                    Vec::new(),
                ),
                store2(
                    "out",
                    var("r"),
                    var("c"),
                    ScalarExpr::Clamp {
                        x: Box::new(div(var("y"), var("row_scale"))),
                        lo: Box::new(fl(-127.0)),
                        hi: Box::new(fl(127.0)),
                    },
                ),
            ]);
        } else {
            stmts.push(store2("out", var("r"), var("c"), normed));
        }

        Self {
            params,
            domain: rows_param_domain("rows", "hidden"),
            stmts,
        }
    }

    /// Constructs the exact 7-arg Hyper-Connections up-mix + fused `(1+w)` RMSNorm [`ScalarKernelSpec`].
    #[must_use]
    pub fn hc_up_mix(streams: usize, act_enc: QuantEncoding) -> Self {
        let s_count = streams.max(1);
        let su_total = u64::try_from(s_count).unwrap_or(1);
        let mut stmts = Vec::with_capacity(s_count * 2 + 4);
        stmts.push(let_stmt("h_u", u32_cast(var("hidden"))));
        for s in 0..s_count {
            let idx = add(
                mul(var("r"), int(su_total)),
                int(u64::try_from(s).unwrap_or(0)),
            );
            stmts.push(let_stmt(&format!("hp_{s}"), load1("h_pre", idx.clone())));
            stmts.push(let_stmt(&format!("hb_{s}"), mul(idx, var("h_u"))));
        }
        let mut m_expr = mul(load1("hyper", add(var("hb_0"), var("c"))), var("hp_0"));
        for s in 1..s_count {
            m_expr = fma(
                load1("hyper", add(var(&format!("hb_{s}")), var("c"))),
                var(&format!("hp_{s}")),
                m_expr,
            );
        }
        stmts.extend([
            let_stmt("m", m_expr),
            let_stmt("inv_rms", inv_rms_expr("m")),
            store2(
                "out_norm",
                var("r"),
                var("c"),
                mul(
                    mul(var("m"), var("inv_rms")),
                    add(fl(1.0), load1("norm_w", var("c"))),
                ),
            ),
        ]);
        Self {
            params: vec![
                buf_param("hyper", ArgRole::ActivationIn, act_enc, true),
                buf_param("h_pre", ArgRole::ActivationIn, QuantEncoding::F32, true),
                buf_param("norm_w", ArgRole::ReadOnlyWeight, act_enc, true),
                buf_param("out_norm", ArgRole::Output, act_enc, false),
                scalar_param("rows", QuantEncoding::I32),
                scalar_param("hidden", QuantEncoding::I32),
                scalar_param("eps", QuantEncoding::F32),
            ],
            domain: rows_param_domain("rows", "hidden"),
            stmts,
        }
    }

    /// Constructs the exact 6-arg Hyper-Connections in-place residual down-mix [`ScalarKernelSpec`].
    #[must_use]
    pub fn hc_down_mix(streams: usize, act_enc: QuantEncoding) -> Self {
        let s_count = streams.max(1);
        let sc = u64::try_from(s_count).unwrap_or(1);
        let sc2 = sc * sc;
        let mut stmts = Vec::with_capacity(s_count * 4 + 3);
        stmts.push(let_stmt("h_u", u32_cast(var("hidden"))));
        for s in 0..s_count {
            let su = u64::try_from(s).unwrap_or(0);
            let idx = add(mul(var("r"), int(sc)), int(su));
            stmts.push(let_stmt(&format!("hb_{s}"), mul(idx, var("h_u"))));
            stmts.push(let_stmt(
                &format!("s_{s}"),
                load1("hyper", add(var(&format!("hb_{s}")), var("c"))),
            ));
        }
        stmts.push(let_stmt("b", load2("branch_out", var("r"), var("c"))));
        for s in 0..s_count {
            let su = u64::try_from(s).unwrap_or(0);
            let post_idx = add(mul(var("r"), int(sc)), int(su));
            let mut acc = mul(load1("h_post", post_idx), var("b"));
            for k in 0..s_count {
                let ku = u64::try_from(k).unwrap_or(0);
                let res_idx = add(mul(var("r"), int(sc2)), int(su * sc + ku));
                acc = fma(load1("h_res", res_idx), var(&format!("s_{k}")), acc);
            }
            stmts.push(store1("hyper", add(var(&format!("hb_{s}")), var("c")), acc));
        }
        Self {
            params: vec![
                buf_param("hyper", ArgRole::State, act_enc, false),
                buf_param("branch_out", ArgRole::ActivationIn, act_enc, true),
                buf_param("h_res", ArgRole::ActivationIn, QuantEncoding::F32, true),
                buf_param("h_post", ArgRole::ActivationIn, QuantEncoding::F32, true),
                scalar_param("rows", QuantEncoding::I32),
                scalar_param("hidden", QuantEncoding::I32),
            ],
            domain: rows_param_domain("rows", "hidden"),
            stmts,
        }
    }

    /// Constructs the exact 6-arg token embedding table lookup [`ScalarKernelSpec`].
    #[must_use]
    pub fn embed_lookup(weight_enc: QuantEncoding, out_enc: QuantEncoding) -> Self {
        Self {
            params: vec![
                buf_param("token_ids", ArgRole::Metadata, QuantEncoding::U32, true),
                buf_param("weight", ArgRole::ReadOnlyWeight, weight_enc, true),
                buf_param("out", ArgRole::Output, out_enc, false),
                scalar_param("num_tokens", QuantEncoding::I32),
                scalar_param("hidden", QuantEncoding::I32),
                scalar_param("vocab_size", QuantEncoding::I32),
            ],
            domain: rows_param_domain("num_tokens", "hidden"),
            stmts: vec![
                let_stmt("tok", load1("token_ids", var("r"))),
                if_stmt(
                    lt(var("tok"), u32_cast(var("vocab_size"))),
                    vec![store2(
                        "out",
                        var("r"),
                        var("c"),
                        load1(
                            "weight",
                            add(mul(var("tok"), u32_cast(var("hidden"))), var("c")),
                        ),
                    )],
                    Vec::new(),
                ),
            ],
        }
    }

    /// Constructs the exact 6-arg Per-Layer Embedding (PLE) gather + scale + in-place residual add.
    #[must_use]
    pub fn ple_gather_add(act_enc: QuantEncoding) -> Self {
        Self {
            params: vec![
                buf_param("x", ArgRole::State, act_enc, false),
                buf_param("ple_table", ArgRole::ReadOnlyWeight, act_enc, true),
                buf_param("ple_ids", ArgRole::Metadata, QuantEncoding::I32, true),
                scalar_param("rows", QuantEncoding::I32),
                scalar_param("hidden", QuantEncoding::I32),
                scalar_param("scale", QuantEncoding::F32),
            ],
            domain: rows_param_domain("rows", "hidden"),
            stmts: vec![
                let_stmt("pid", u32_cast(load1("ple_ids", var("r")))),
                let_stmt(
                    "pv",
                    load1(
                        "ple_table",
                        add(mul(var("pid"), u32_cast(var("hidden"))), var("c")),
                    ),
                ),
                store2(
                    "x",
                    var("r"),
                    var("c"),
                    fma(var("pv"), var("scale"), load2("x", var("r"), var("c"))),
                ),
            ],
        }
    }

    /// Constructs the exact-ABI LayerNorm [`ScalarKernelSpec`].
    #[must_use]
    pub fn layer_norm(has_bias: bool, act_enc: QuantEncoding) -> Self {
        let mut params = vec![
            buf_param("x", ArgRole::ActivationIn, act_enc, true),
            buf_param("weight", ArgRole::ReadOnlyWeight, act_enc, true),
        ];
        if has_bias {
            params.push(buf_param("bias", ArgRole::ReadOnlyWeight, act_enc, true));
        }
        params.extend([
            buf_param("out", ArgRole::Output, act_enc, false),
            scalar_param("num_rows", QuantEncoding::I32),
            scalar_param("hidden", QuantEncoding::I32),
            scalar_param("eps", QuantEncoding::F32),
        ]);
        let normed = mul(mul(var("d"), var("inv")), load1("weight", var("c")));
        let out_expr = if has_bias {
            add(normed, load1("bias", var("c")))
        } else {
            normed
        };
        Self {
            params,
            domain: rows_param_domain("num_rows", "hidden"),
            stmts: vec![
                let_stmt("xv", load2("x", var("r"), var("c"))),
                let_stmt("mu", red(ScalarReduceOp::Mean, var("xv"))),
                let_stmt("d", sub(var("xv"), var("mu"))),
                let_stmt("inv", inv_rms_expr("d")),
                store2("out", var("r"), var("c"), out_expr),
            ],
        }
    }

    /// Constructs the exact-ABI Softmax forward or backward [`ScalarKernelSpec`].
    #[must_use]
    pub fn softmax(backward: bool, act_enc: QuantEncoding) -> Self {
        let domain = rows_param_domain("num_rows", "cols");
        if backward {
            Self {
                params: vec![
                    buf_param("d_y", ArgRole::ActivationIn, act_enc, true),
                    buf_param("y", ArgRole::ActivationIn, act_enc, true),
                    buf_param("d_x", ArgRole::Output, act_enc, false),
                    scalar_param("num_rows", QuantEncoding::I32),
                    scalar_param("cols", QuantEncoding::I32),
                ],
                domain,
                stmts: vec![
                    let_stmt("dy", load2("d_y", var("r"), var("c"))),
                    let_stmt("yv", load2("y", var("r"), var("c"))),
                    let_stmt(
                        "row_dot",
                        red(ScalarReduceOp::Sum, mul(var("dy"), var("yv"))),
                    ),
                    store2(
                        "d_x",
                        var("r"),
                        var("c"),
                        mul(var("yv"), sub(var("dy"), var("row_dot"))),
                    ),
                ],
            }
        } else {
            Self {
                params: vec![
                    buf_param("x", ArgRole::ActivationIn, act_enc, true),
                    buf_param("out", ArgRole::Output, act_enc, false),
                    scalar_param("num_rows", QuantEncoding::I32),
                    scalar_param("cols", QuantEncoding::I32),
                ],
                domain,
                stmts: vec![
                    let_stmt("xv", load2("x", var("r"), var("c"))),
                    let_stmt("row_max", red(ScalarReduceOp::Max, var("xv"))),
                    let_stmt("ex", un(ScalarUnaryOp::Exp, sub(var("xv"), var("row_max")))),
                    let_stmt(
                        "inv",
                        div(
                            fl(1.0),
                            bin(
                                ScalarBinaryOp::Max,
                                red(ScalarReduceOp::Sum, var("ex")),
                                fl(1e-30),
                            ),
                        ),
                    ),
                    store2("out", var("r"), var("c"), mul(var("ex"), var("inv"))),
                ],
            }
        }
    }

    /// Converts any [`PointwiseStep`] DAG into an exact-ABI 1D `map` [`ScalarKernelSpec`].
    #[must_use]
    pub fn from_pointwise(
        num_inputs: usize,
        steps: &[PointwiseStep],
        output_steps: &[usize],
        act_enc: QuantEncoding,
    ) -> Self {
        let mut params = Vec::with_capacity(num_inputs + output_steps.len() + 1);
        let mut stmts = Vec::with_capacity(num_inputs + steps.len() + output_steps.len());
        for i in 0..num_inputs {
            let name = format!("in_{i}");
            params.push(buf_param(&name, ArgRole::ActivationIn, act_enc, true));
            stmts.push(let_stmt(&format!("v{i}"), load1(&name, var("idx"))));
        }
        for o in 0..output_steps.len() {
            params.push(buf_param(
                &format!("out_{o}"),
                ArgRole::Output,
                act_enc,
                false,
            ));
        }
        params.push(scalar_param("num_elems", QuantEncoding::I32));
        for (si, step) in steps.iter().enumerate() {
            let arg = |idx: usize| var(&format!("v{}", step.args[idx]));
            let expr = match step.op {
                PointwiseOp::Neg => un(ScalarUnaryOp::Neg, arg(0)),
                PointwiseOp::Abs => un(ScalarUnaryOp::Abs, arg(0)),
                PointwiseOp::Exp => un(ScalarUnaryOp::Exp, arg(0)),
                PointwiseOp::Log => un(ScalarUnaryOp::Log, arg(0)),
                PointwiseOp::Sqrt => un(ScalarUnaryOp::Sqrt, arg(0)),
                PointwiseOp::Rsqrt => un(ScalarUnaryOp::Rsqrt, arg(0)),
                PointwiseOp::Sin => un(ScalarUnaryOp::Sin, arg(0)),
                PointwiseOp::Cos => un(ScalarUnaryOp::Cos, arg(0)),
                PointwiseOp::Tanh => un(ScalarUnaryOp::Tanh, arg(0)),
                PointwiseOp::Sigmoid => un(ScalarUnaryOp::Sigmoid, arg(0)),
                PointwiseOp::Relu => un(ScalarUnaryOp::Relu, arg(0)),
                PointwiseOp::Relu2 => un(ScalarUnaryOp::Relu2, arg(0)),
                PointwiseOp::Silu => un(ScalarUnaryOp::Silu, arg(0)),
                PointwiseOp::Gelu => un(ScalarUnaryOp::Gelu, arg(0)),
                PointwiseOp::Square => mul(arg(0), arg(0)),
                PointwiseOp::Recip => div(fl(1.0), arg(0)),
                PointwiseOp::Scale(c) => mul(arg(0), fl(f64::from(c))),
                PointwiseOp::AddScalar(c) => add(arg(0), fl(f64::from(c))),
                PointwiseOp::Clamp { min, max } => ScalarExpr::Clamp {
                    x: Box::new(arg(0)),
                    lo: Box::new(fl(f64::from(min))),
                    hi: Box::new(fl(f64::from(max))),
                },
                PointwiseOp::LeakyRelu(alpha) => sel(
                    bin(ScalarBinaryOp::Ge, arg(0), fl(0.0)),
                    arg(0),
                    mul(arg(0), fl(f64::from(alpha))),
                ),
                PointwiseOp::Cast(_) => arg(0),
                PointwiseOp::Add => add(arg(0), arg(1)),
                PointwiseOp::Sub => sub(arg(0), arg(1)),
                PointwiseOp::Mul => mul(arg(0), arg(1)),
                PointwiseOp::Div => div(arg(0), arg(1)),
                PointwiseOp::Max => bin(ScalarBinaryOp::Max, arg(0), arg(1)),
                PointwiseOp::Min => bin(ScalarBinaryOp::Min, arg(0), arg(1)),
                PointwiseOp::Pow => bin(ScalarBinaryOp::Pow, arg(0), arg(1)),
                PointwiseOp::Where => sel(bin(ScalarBinaryOp::Ne, arg(0), fl(0.0)), arg(1), arg(2)),
            };
            stmts.push(let_stmt(&format!("v{}", num_inputs + si), expr));
        }
        for (oi, &ostep) in output_steps.iter().enumerate() {
            stmts.push(store1(
                &format!("out_{oi}"),
                var("idx"),
                var(&format!("v{}", num_inputs + ostep)),
            ));
        }
        Self {
            params,
            domain: map_domain("num_elems"),
            stmts,
        }
    }

    /// Fused online log-sum-exp cross-entropy loss (forward and optional `d_logits` backward).
    #[must_use]
    pub fn cross_entropy_loss(act_enc: QuantEncoding, backward: bool) -> Self {
        let mut params = vec![
            buf_param("logits", ArgRole::ActivationIn, act_enc, true),
            buf_param("targets", ArgRole::ActivationIn, QuantEncoding::U32, true),
            buf_param("loss_out", ArgRole::Output, QuantEncoding::F32, false),
        ];
        if backward {
            params.push(buf_param("d_logits", ArgRole::Output, act_enc, false));
        }
        params.extend([
            scalar_param("num_rows", QuantEncoding::I32),
            scalar_param("vocab_size", QuantEncoding::I32),
            scalar_param("ignore_index", QuantEncoding::I32),
            scalar_param("grad_scale", QuantEncoding::F32),
        ]);
        let valid = bin(
            ScalarBinaryOp::And,
            bin(
                ScalarBinaryOp::Ne,
                var("tgt"),
                u32_cast(var("ignore_index")),
            ),
            lt(var("tgt"), u32_cast(var("vocab_size"))),
        );
        let mut stmts = vec![
            let_stmt("tgt", load1("targets", var("r"))),
            let_stmt("lv", load2("logits", var("r"), var("c"))),
            let_stmt("row_max", red(ScalarReduceOp::Max, var("lv"))),
            let_stmt("ex", un(ScalarUnaryOp::Exp, sub(var("lv"), var("row_max")))),
            let_stmt("row_sum", red(ScalarReduceOp::Sum, var("ex"))),
            ScalarStmt::Once {
                body: vec![if_stmt(
                    valid.clone(),
                    vec![store1(
                        "loss_out",
                        var("r"),
                        sub(
                            add(un(ScalarUnaryOp::Log, var("row_sum")), var("row_max")),
                            load2("logits", var("r"), var("tgt")),
                        ),
                    )],
                    vec![store1("loss_out", var("r"), fl(0.0))],
                )],
            },
        ];
        if backward {
            let is_tgt = sel(eq(var("c"), var("tgt")), fl(1.0), fl(0.0));
            stmts.push(if_stmt(
                valid,
                vec![store2(
                    "d_logits",
                    var("r"),
                    var("c"),
                    mul(
                        sub(div(var("ex"), var("row_sum")), is_tgt),
                        var("grad_scale"),
                    ),
                )],
                vec![store2("d_logits", var("r"), var("c"), fl(0.0))],
            ));
        }
        Self {
            params,
            domain: rows_param_domain("num_rows", "vocab_size"),
            stmts,
        }
    }

    /// Backward pass of RMSNorm computing `d_x` and atomically accumulating `d_w`.
    #[must_use]
    pub fn rms_norm_bwd(one_plus_weight: bool, act_enc: QuantEncoding) -> Self {
        let w = load1("weight", var("c"));
        let scale = if one_plus_weight { add(fl(1.0), w) } else { w };
        Self {
            params: vec![
                buf_param("d_y", ArgRole::ActivationIn, act_enc, true),
                buf_param("x", ArgRole::ActivationIn, act_enc, true),
                buf_param("weight", ArgRole::ReadOnlyWeight, act_enc, true),
                buf_param("d_x", ArgRole::Output, act_enc, false),
                buf_param("d_w", ArgRole::Output, QuantEncoding::F32, false),
                scalar_param("rows", QuantEncoding::I32),
                scalar_param("hidden", QuantEncoding::I32),
                scalar_param("eps", QuantEncoding::F32),
            ],
            domain: rows_param_domain("rows", "hidden"),
            stmts: vec![
                let_stmt("xv", load2("x", var("r"), var("c"))),
                let_stmt("dy", load2("d_y", var("r"), var("c"))),
                let_stmt("inv_rms", inv_rms_expr("xv")),
                let_stmt("dy_w", mul(var("dy"), scale)),
                let_stmt(
                    "dot_mean",
                    red(ScalarReduceOp::Mean, mul(var("dy_w"), var("xv"))),
                ),
                store2(
                    "d_x",
                    var("r"),
                    var("c"),
                    mul(
                        var("inv_rms"),
                        sub(
                            var("dy_w"),
                            mul(
                                mul(var("xv"), mul(var("inv_rms"), var("inv_rms"))),
                                var("dot_mean"),
                            ),
                        ),
                    ),
                ),
                atomic_add1(
                    "d_w",
                    var("c"),
                    mul(mul(var("dy"), var("xv")), var("inv_rms")),
                ),
            ],
        }
    }

    /// Elementwise fused SwiGLU backward (`d_gate`, `d_up`).
    #[must_use]
    pub fn silu_mul_bwd(act_enc: QuantEncoding) -> Self {
        Self {
            params: vec![
                buf_param("d_y", ArgRole::ActivationIn, act_enc, true),
                buf_param("gate", ArgRole::ActivationIn, act_enc, true),
                buf_param("up", ArgRole::ActivationIn, act_enc, true),
                buf_param("d_gate", ArgRole::Output, act_enc, false),
                buf_param("d_up", ArgRole::Output, act_enc, false),
                scalar_param("num_elems", QuantEncoding::I32),
            ],
            domain: map_domain("num_elems"),
            stmts: vec![
                let_stmt("dy", load1("d_y", var("idx"))),
                let_stmt("g", load1("gate", var("idx"))),
                let_stmt("u", load1("up", var("idx"))),
                let_stmt("s", un(ScalarUnaryOp::Sigmoid, var("g"))),
                let_stmt(
                    "dsilu",
                    mul(
                        var("s"),
                        add(fl(1.0), mul(var("g"), sub(fl(1.0), var("s")))),
                    ),
                ),
                store1(
                    "d_gate",
                    var("idx"),
                    mul(mul(var("dy"), var("u")), var("dsilu")),
                ),
                store1("d_up", var("idx"), mul(var("dy"), mul(var("g"), var("s")))),
            ],
        }
    }

    /// Inverse Rotary Position Embedding backward on `d_q` and `d_k`.
    #[must_use]
    pub fn rope_bwd(
        head_dim: usize,
        num_q_heads: usize,
        num_kv_heads: usize,
        rot_dim: usize,
        rope_theta: f32,
        act_enc: QuantEncoding,
    ) -> Self {
        let half_rot = u64::try_from((rot_dim / 2).max(1)).unwrap_or(1);
        let rot_f = f64::from(u32::try_from(rot_dim.max(2)).unwrap_or(2));
        let hd = u64::try_from(head_dim.max(1)).unwrap_or(1);
        let nq = u64::try_from(num_q_heads.max(1)).unwrap_or(1);
        let nkv = u64::try_from(num_kv_heads.max(1)).unwrap_or(1);
        let total_cols =
            u32::try_from((num_q_heads + num_kv_heads) * (rot_dim / 2).max(1)).unwrap_or(u32::MAX);

        let inv_rot_branch = |buf: &str, base_var: &str, base_expr: ScalarExpr| {
            let i0 = add(var(base_var), var("pair"));
            let i1 = add(i0.clone(), int(half_rot));
            vec![
                let_stmt(base_var, base_expr),
                let_stmt("g0", load1(buf, i0.clone())),
                let_stmt("g1", load1(buf, i1.clone())),
                store1(
                    buf,
                    i0,
                    add(mul(var("g0"), var("cs")), mul(var("g1"), var("sn"))),
                ),
                store1(
                    buf,
                    i1,
                    sub(mul(var("g1"), var("cs")), mul(var("g0"), var("sn"))),
                ),
            ]
        };

        Self {
            params: vec![
                buf_param("d_q", ArgRole::State, act_enc, false),
                buf_param("d_k", ArgRole::State, act_enc, false),
                buf_param("positions", ArgRole::ActivationIn, QuantEncoding::U32, true),
                scalar_param("num_tokens", QuantEncoding::I32),
            ],
            domain: rows_domain(
                ScalarBound::Param("num_tokens".to_owned()),
                ScalarBound::Lit(total_cols),
            ),
            stmts: vec![
                let_stmt("pos", f32_cast(load1("positions", var("r")))),
                let_stmt("h", div(var("c"), int(half_rot))),
                let_stmt("pair", rem(var("c"), int(half_rot))),
                let_stmt(
                    "angle",
                    rope_angle_expr(var("pos"), var("pair"), rope_theta, rot_f),
                ),
                let_stmt("cs", un(ScalarUnaryOp::Cos, var("angle"))),
                let_stmt("sn", un(ScalarUnaryOp::Sin, var("angle"))),
                if_stmt(
                    lt(var("h"), int(nq)),
                    inv_rot_branch(
                        "d_q",
                        "q_base",
                        mul(add(mul(var("r"), int(nq)), var("h")), int(hd)),
                    ),
                    inv_rot_branch(
                        "d_k",
                        "k_base",
                        mul(
                            add(mul(var("r"), int(nkv)), sub(var("h"), int(nq))),
                            int(hd),
                        ),
                    ),
                ),
            ],
        }
    }

    /// Single-pass fused decoupled AdamW parameter and moment update.
    #[must_use]
    pub fn adamw_step(param_enc: QuantEncoding, state_enc: QuantEncoding) -> Self {
        Self {
            params: vec![
                buf_param("param", ArgRole::State, param_enc, false),
                buf_param("grad", ArgRole::ActivationIn, param_enc, true),
                buf_param("m", ArgRole::State, state_enc, false),
                buf_param("v", ArgRole::State, state_enc, false),
                scalar_param("n", QuantEncoding::I32),
                scalar_param("lr", QuantEncoding::F32),
                scalar_param("beta1", QuantEncoding::F32),
                scalar_param("beta2", QuantEncoding::F32),
                scalar_param("eps", QuantEncoding::F32),
                scalar_param("weight_decay", QuantEncoding::F32),
                scalar_param("inv_bc1", QuantEncoding::F32),
                scalar_param("inv_bc2", QuantEncoding::F32),
            ],
            domain: map_domain("n"),
            stmts: vec![
                let_stmt("p", load1("param", var("idx"))),
                let_stmt("g", load1("grad", var("idx"))),
                let_stmt(
                    "m_new",
                    fma(
                        var("beta1"),
                        load1("m", var("idx")),
                        mul(sub(fl(1.0), var("beta1")), var("g")),
                    ),
                ),
                let_stmt(
                    "v_new",
                    fma(
                        var("beta2"),
                        load1("v", var("idx")),
                        mul(sub(fl(1.0), var("beta2")), mul(var("g"), var("g"))),
                    ),
                ),
                store1("m", var("idx"), var("m_new")),
                store1("v", var("idx"), var("v_new")),
                let_stmt("m_hat", mul(var("m_new"), var("inv_bc1"))),
                let_stmt("v_hat", mul(var("v_new"), var("inv_bc2"))),
                let_stmt(
                    "p_decayed",
                    mul(var("p"), sub(fl(1.0), mul(var("lr"), var("weight_decay")))),
                ),
                store1(
                    "param",
                    var("idx"),
                    sub(
                        var("p_decayed"),
                        mul(
                            var("lr"),
                            div(
                                var("m_hat"),
                                add(un(ScalarUnaryOp::Sqrt, var("v_hat")), var("eps")),
                            ),
                        ),
                    ),
                ),
            ],
        }
    }

    /// Embedding table backward atomic scatter-add.
    #[must_use]
    pub fn embed_bwd(act_enc: QuantEncoding) -> Self {
        Self {
            params: vec![
                buf_param("d_out", ArgRole::ActivationIn, act_enc, true),
                buf_param("token_ids", ArgRole::ActivationIn, QuantEncoding::U32, true),
                buf_param("d_weight", ArgRole::State, QuantEncoding::F32, false),
                scalar_param("num_tokens", QuantEncoding::I32),
                scalar_param("hidden", QuantEncoding::I32),
                scalar_param("vocab_size", QuantEncoding::I32),
            ],
            domain: rows_param_domain("num_tokens", "hidden"),
            stmts: vec![
                let_stmt("tok", load1("token_ids", var("r"))),
                if_stmt(
                    lt(var("tok"), u32_cast(var("vocab_size"))),
                    vec![atomic_add1(
                        "d_weight",
                        add(mul(var("tok"), u32_cast(var("hidden"))), var("c")),
                        load2("d_out", var("r"), var("c")),
                    )],
                    Vec::new(),
                ),
            ],
        }
    }

    /// Single-pass L2 gradient norm clipping.
    #[must_use]
    pub fn grad_clip_norm(act_enc: QuantEncoding) -> Self {
        Self {
            params: vec![
                buf_param("grad", ArgRole::State, act_enc, false),
                scalar_param("n", QuantEncoding::I32),
                scalar_param("max_norm", QuantEncoding::F32),
            ],
            domain: rows_domain(ScalarBound::Lit(1), ScalarBound::Param("n".to_owned())),
            stmts: vec![
                let_stmt("g", load1("grad", var("c"))),
                let_stmt(
                    "norm",
                    un(
                        ScalarUnaryOp::Sqrt,
                        red(ScalarReduceOp::Sum, mul(var("g"), var("g"))),
                    ),
                ),
                let_stmt(
                    "scale",
                    sel(
                        bin(ScalarBinaryOp::Gt, var("norm"), var("max_norm")),
                        div(var("max_norm"), var("norm")),
                        fl(1.0),
                    ),
                ),
                store1("grad", var("c"), mul(var("g"), var("scale"))),
            ],
        }
    }

    /// Standard LayerNorm backward computing `d_x`, `d_w`, and optional `d_b`.
    #[must_use]
    pub fn layer_norm_bwd(has_bias: bool, act_enc: QuantEncoding) -> Self {
        let mut params = vec![
            buf_param("d_y", ArgRole::ActivationIn, act_enc, true),
            buf_param("x", ArgRole::ActivationIn, act_enc, true),
            buf_param("weight", ArgRole::ReadOnlyWeight, act_enc, true),
            buf_param("d_x", ArgRole::Output, act_enc, false),
            buf_param("d_w", ArgRole::Output, QuantEncoding::F32, false),
        ];
        if has_bias {
            params.push(buf_param("d_b", ArgRole::Output, QuantEncoding::F32, false));
        }
        params.extend([
            scalar_param("rows", QuantEncoding::I32),
            scalar_param("hidden", QuantEncoding::I32),
            scalar_param("eps", QuantEncoding::F32),
        ]);
        let mut stmts = vec![
            let_stmt("xv", load2("x", var("r"), var("c"))),
            let_stmt("dy", load2("d_y", var("r"), var("c"))),
            let_stmt("mu", red(ScalarReduceOp::Mean, var("xv"))),
            let_stmt("xc", sub(var("xv"), var("mu"))),
            let_stmt("inv_std", inv_rms_expr("xc")),
            let_stmt("xhat", mul(var("xc"), var("inv_std"))),
            let_stmt("dy_w", mul(var("dy"), load1("weight", var("c")))),
            let_stmt("mean_dyw", red(ScalarReduceOp::Mean, var("dy_w"))),
            let_stmt(
                "mean_dyw_xhat",
                red(ScalarReduceOp::Mean, mul(var("dy_w"), var("xhat"))),
            ),
            store2(
                "d_x",
                var("r"),
                var("c"),
                mul(
                    var("inv_std"),
                    sub(
                        sub(var("dy_w"), var("mean_dyw")),
                        mul(var("xhat"), var("mean_dyw_xhat")),
                    ),
                ),
            ),
            atomic_add1("d_w", var("c"), mul(var("dy"), var("xhat"))),
        ];
        if has_bias {
            stmts.push(atomic_add1("d_b", var("c"), var("dy")));
        }
        Self {
            params,
            domain: rows_param_domain("rows", "hidden"),
            stmts,
        }
    }

    /// Fused partial RoPE, optional QK-RMSNorm, and quantized KV cache write.
    #[must_use]
    pub fn rope_qknorm_kv_write(
        head_dim: usize,
        rot_dim: usize,
        rope_theta: f32,
        one_plus_weight: bool,
        qk_norm: bool,
        kv_enc: QuantEncoding,
    ) -> Self {
        let store_kv_enc = match kv_enc {
            QuantEncoding::Bf16
            | QuantEncoding::F16
            | QuantEncoding::F32
            | QuantEncoding::Fp8E4m3
            | QuantEncoding::Int8 => kv_enc,
            _ => QuantEncoding::Bf16,
        };
        let half_rot = u64::try_from((rot_dim / 2).max(1)).unwrap_or(1);
        let rot_u64 = u64::try_from(rot_dim.max(2)).unwrap_or(2);
        let rot_f = f64::from(u32::try_from(rot_dim.max(2)).unwrap_or(2));
        let hd_u32 = u32::try_from(head_dim.max(2)).unwrap_or(2);

        let mut params = vec![
            buf_param("k", ArgRole::ActivationIn, QuantEncoding::Bf16, true),
            buf_param("v", ArgRole::ActivationIn, QuantEncoding::Bf16, true),
        ];
        if qk_norm {
            params.push(buf_param(
                "k_norm_w",
                ArgRole::ReadOnlyWeight,
                QuantEncoding::Bf16,
                true,
            ));
        }
        params.extend([
            buf_param("k_cache", ArgRole::Output, store_kv_enc, false),
            buf_param("v_cache", ArgRole::Output, store_kv_enc, false),
            scalar_param("rows", QuantEncoding::I32),
            scalar_param("pos", QuantEncoding::I32),
            scalar_param("eps", QuantEncoding::F32),
        ]);

        let norm_scale = |col_expr: ScalarExpr| {
            let w = load1("k_norm_w", col_expr);
            if one_plus_weight { add(fl(1.0), w) } else { w }
        };

        let mut stmts = vec![let_stmt("kv", load2("k", var("r"), var("c")))];
        let k_normed_c = if qk_norm {
            stmts.push(let_stmt("inv_k", inv_rms_expr("kv")));
            mul(mul(var("kv"), var("inv_k")), norm_scale(var("c")))
        } else {
            var("kv")
        };
        stmts.push(let_stmt("kn", k_normed_c));

        let partner_col = sel(
            lt(var("c"), int(half_rot)),
            add(var("c"), int(half_rot)),
            sub(var("c"), int(half_rot)),
        );
        let k_other_raw = load2("k", var("r"), partner_col.clone());
        let k_other = if qk_norm {
            mul(mul(k_other_raw, var("inv_k")), norm_scale(partner_col))
        } else {
            k_other_raw
        };
        let k_rot_pair = sel(
            lt(var("c"), int(half_rot)),
            sub(mul(var("kn"), var("cs")), mul(var("k_other"), var("sn"))),
            add(mul(var("k_other"), var("sn")), mul(var("kn"), var("cs"))),
        );
        stmts.extend([
            let_stmt("pair", rem(var("c"), int(half_rot))),
            let_stmt(
                "angle",
                rope_angle_expr(f32_cast(var("pos")), var("pair"), rope_theta, rot_f),
            ),
            let_stmt("cs", un(ScalarUnaryOp::Cos, var("angle"))),
            let_stmt("sn", un(ScalarUnaryOp::Sin, var("angle"))),
            let_stmt("k_other", k_other),
            store2(
                "k_cache",
                var("r"),
                var("c"),
                sel(lt(var("c"), int(rot_u64)), k_rot_pair, var("kn")),
            ),
            store2(
                "v_cache",
                var("r"),
                var("c"),
                load2("v", var("r"), var("c")),
            ),
        ]);

        Self {
            params,
            domain: rows_domain(
                ScalarBound::Param("rows".to_owned()),
                ScalarBound::Lit(hd_u32),
            ),
            stmts,
        }
    }
}
