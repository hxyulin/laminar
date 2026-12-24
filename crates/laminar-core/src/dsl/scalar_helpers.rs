//! Built-in [`ScalarKernelSpec`] constructors for common row-reduction, pointwise, gather,
//! and Hyper-Connections kernels lowered through 4-pass-verified `BlockIr`.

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

fn u32_cast(expr: ScalarExpr) -> ScalarExpr {
    ScalarExpr::Unary {
        op: ScalarUnaryOp::CastU32,
        expr: Box::new(expr),
    }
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

fn f32_cast(expr: ScalarExpr) -> ScalarExpr {
    ScalarExpr::Unary {
        op: ScalarUnaryOp::CastF32,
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

fn un(op: ScalarUnaryOp, expr: ScalarExpr) -> ScalarExpr {
    ScalarExpr::Unary {
        op,
        expr: Box::new(expr),
    }
}

fn fma(a: ScalarExpr, b: ScalarExpr, c: ScalarExpr) -> ScalarExpr {
    ScalarExpr::Fma {
        a: Box::new(a),
        b: Box::new(b),
        c: Box::new(c),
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

impl ScalarKernelSpec {
    /// Constructs a generic RMSNorm [`ScalarKernelSpec`] with optional `(1 + w)` centering,
    /// fused in-place residual add (`x += residual`), and optional dynamic per-row INT8 output
    /// quantization.
    #[must_use]
    #[expect(
        clippy::too_many_lines,
        reason = "Constructs optional residual-add, 1+w centering, and dynamic per-row INT8 quantization in one spec."
    )]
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
        let int8_quant = out_enc == QuantEncoding::Int8;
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
        let scale = if one_plus_weight {
            bin(ScalarBinaryOp::Add, ScalarExpr::Float(1.0), w)
        } else {
            w
        };

        let mut stmts = Vec::with_capacity(8);
        if residual_add {
            stmts.push(store2(
                "x",
                var("r"),
                var("c"),
                bin(
                    ScalarBinaryOp::Add,
                    load2("x", var("r"), var("c")),
                    load2("residual", var("r"), var("c")),
                ),
            ));
        }
        stmts.push(let_stmt("xv", load2("x", var("r"), var("c"))));
        stmts.push(let_stmt(
            "inv_rms",
            un(
                ScalarUnaryOp::Rsqrt,
                bin(
                    ScalarBinaryOp::Add,
                    red(
                        ScalarReduceOp::Mean,
                        bin(ScalarBinaryOp::Mul, var("xv"), var("xv")),
                    ),
                    var("eps"),
                ),
            ),
        ));
        let normed = bin(
            ScalarBinaryOp::Mul,
            bin(ScalarBinaryOp::Mul, var("xv"), var("inv_rms")),
            scale,
        );
        if int8_quant {
            stmts.push(let_stmt("y", normed));
            stmts.push(let_stmt(
                "row_amax",
                red(ScalarReduceOp::Max, un(ScalarUnaryOp::Abs, var("y"))),
            ));
            stmts.push(let_stmt(
                "row_scale",
                bin(
                    ScalarBinaryOp::Max,
                    bin(
                        ScalarBinaryOp::Div,
                        var("row_amax"),
                        ScalarExpr::Float(127.0),
                    ),
                    ScalarExpr::Float(1.0e-20),
                ),
            ));
            stmts.push(ScalarStmt::If {
                cond: bin(ScalarBinaryOp::Eq, var("c"), ScalarExpr::Int(0)),
                then_stmts: vec![store1("out_scales", var("r"), var("row_scale"))],
                else_stmts: Vec::new(),
            });
            stmts.push(store2(
                "out",
                var("r"),
                var("c"),
                ScalarExpr::Clamp {
                    x: Box::new(bin(ScalarBinaryOp::Div, var("y"), var("row_scale"))),
                    lo: Box::new(ScalarExpr::Float(-127.0)),
                    hi: Box::new(ScalarExpr::Float(127.0)),
                },
            ));
        } else {
            stmts.push(store2("out", var("r"), var("c"), normed));
        }

        Self {
            params,
            domain: ScalarDomain::ReduceRows {
                group_var: None,
                groups_bound: None,
                row_var: "r".to_owned(),
                rows_bound: ScalarBound::Param("rows".to_owned()),
                col_var: "c".to_owned(),
                cols_bound: ScalarBound::Param("hidden".to_owned()),
            },
            stmts,
        }
    }

    /// Constructs the exact 4-arg Inkling 2 `round_normed_bf16` RMSNorm [`ScalarKernelSpec`].
    #[must_use]
    pub fn rms_norm_round_bf16(hidden: usize, one_plus_weight: bool) -> Self {
        let hidden_u32 = u32::try_from(hidden).unwrap_or(u32::MAX);
        let w = load1("weight", var("c"));
        let scale = if one_plus_weight {
            bin(ScalarBinaryOp::Add, ScalarExpr::Float(1.0), w)
        } else {
            w
        };
        let normed_bf16 = un(
            ScalarUnaryOp::RoundToBf16,
            bin(ScalarBinaryOp::Mul, var("xv"), var("inv_rms")),
        );
        Self {
            params: vec![
                buf_param("x", ArgRole::ActivationIn, QuantEncoding::Bf16, true),
                buf_param("weight", ArgRole::ReadOnlyWeight, QuantEncoding::Bf16, true),
                buf_param("out", ArgRole::Output, QuantEncoding::Bf16, false),
                scalar_param("eps", QuantEncoding::F32),
            ],
            domain: ScalarDomain::ReduceRows {
                group_var: None,
                groups_bound: None,
                row_var: "r".to_owned(),
                rows_bound: ScalarBound::GridX,
                col_var: "c".to_owned(),
                cols_bound: ScalarBound::Lit(hidden_u32),
            },
            stmts: vec![
                let_stmt("xv", load2("x", var("r"), var("c"))),
                let_stmt(
                    "inv_rms",
                    un(
                        ScalarUnaryOp::Rsqrt,
                        bin(
                            ScalarBinaryOp::Add,
                            red(
                                ScalarReduceOp::Mean,
                                bin(ScalarBinaryOp::Mul, var("xv"), var("xv")),
                            ),
                            var("eps"),
                        ),
                    ),
                ),
                store2(
                    "out",
                    var("r"),
                    var("c"),
                    bin(ScalarBinaryOp::Mul, normed_bf16, scale),
                ),
            ],
        }
    }

    /// Constructs the exact 7-arg Qwen 4 grouped RMSNorm [`ScalarKernelSpec`].
    #[must_use]
    pub fn rms_norm_grouped(one_plus_weight: bool) -> Self {
        let wt = load1("w", bin(ScalarBinaryOp::Add, var("w_base"), var("c")));
        let scale = if one_plus_weight {
            bin(ScalarBinaryOp::Add, ScalarExpr::Float(1.0), wt)
        } else {
            wt
        };
        Self {
            params: vec![
                buf_param("x", ArgRole::ActivationIn, QuantEncoding::Bf16, true),
                buf_param("w", ArgRole::ReadOnlyWeight, QuantEncoding::Bf16, true),
                buf_param("out", ArgRole::Output, QuantEncoding::Bf16, false),
                scalar_param("total_groups", QuantEncoding::I32),
                scalar_param("group_size", QuantEncoding::I32),
                scalar_param("weight_len", QuantEncoding::I32),
                scalar_param("eps", QuantEncoding::F32),
            ],
            domain: ScalarDomain::ReduceRows {
                group_var: None,
                groups_bound: None,
                row_var: "r".to_owned(),
                rows_bound: ScalarBound::Param("total_groups".to_owned()),
                col_var: "c".to_owned(),
                cols_bound: ScalarBound::Param("group_size".to_owned()),
            },
            stmts: vec![
                let_stmt(
                    "w_base",
                    bin(
                        ScalarBinaryOp::Rem,
                        bin(ScalarBinaryOp::Mul, var("r"), u32_cast(var("group_size"))),
                        u32_cast(var("weight_len")),
                    ),
                ),
                let_stmt("xv", load2("x", var("r"), var("c"))),
                let_stmt(
                    "inv_rms",
                    un(
                        ScalarUnaryOp::Rsqrt,
                        bin(
                            ScalarBinaryOp::Add,
                            red(
                                ScalarReduceOp::Mean,
                                bin(ScalarBinaryOp::Mul, var("xv"), var("xv")),
                            ),
                            var("eps"),
                        ),
                    ),
                ),
                store2(
                    "out",
                    var("r"),
                    var("c"),
                    bin(
                        ScalarBinaryOp::Mul,
                        bin(ScalarBinaryOp::Mul, var("xv"), var("inv_rms")),
                        scale,
                    ),
                ),
            ],
        }
    }

    /// Constructs the exact 6-arg Qwen 4 Hyper-Connections broadcast-inject [`ScalarKernelSpec`].
    #[must_use]
    pub fn hc_inject(act_enc: QuantEncoding) -> Self {
        let pair_idx = bin(
            ScalarBinaryOp::Add,
            bin(ScalarBinaryOp::Mul, var("r"), u32_cast(var("hc_count"))),
            var("g"),
        );
        let h_idx = bin(ScalarBinaryOp::Add, var("h_base"), var("c"));
        Self {
            params: vec![
                buf_param("hyper", ArgRole::State, act_enc, false),
                buf_param("block_out", ArgRole::ActivationIn, act_enc, true),
                buf_param("inj_w", ArgRole::ActivationIn, QuantEncoding::F32, true),
                scalar_param("rows", QuantEncoding::I32),
                scalar_param("hidden", QuantEncoding::I32),
                scalar_param("hc_count", QuantEncoding::I32),
            ],
            domain: ScalarDomain::ReduceRows {
                group_var: Some("g".to_owned()),
                groups_bound: Some(ScalarBound::Param("hc_count".to_owned())),
                row_var: "r".to_owned(),
                rows_bound: ScalarBound::Param("rows".to_owned()),
                col_var: "c".to_owned(),
                cols_bound: ScalarBound::Param("hidden".to_owned()),
            },
            stmts: vec![
                let_stmt("iw", load1("inj_w", pair_idx.clone())),
                let_stmt(
                    "h_base",
                    bin(ScalarBinaryOp::Mul, pair_idx, u32_cast(var("hidden"))),
                ),
                store1(
                    "hyper",
                    h_idx.clone(),
                    fma(
                        load2("block_out", var("r"), var("c")),
                        var("iw"),
                        load1("hyper", h_idx),
                    ),
                ),
            ],
        }
    }

    /// Constructs the exact 10-arg Qwen 4 fused HC inject + `(1+w)` RMSNorm [`ScalarKernelSpec`].
    #[must_use]
    pub fn hc_inject_rms_norm_1p(act_enc: QuantEncoding) -> Self {
        let pair_idx = bin(
            ScalarBinaryOp::Add,
            bin(ScalarBinaryOp::Mul, var("r"), u32_cast(var("hc_count"))),
            var("g"),
        );
        let h_idx = bin(ScalarBinaryOp::Add, var("h_base"), var("c"));
        Self {
            params: vec![
                buf_param("hyper", ArgRole::State, act_enc, false),
                buf_param("block_out", ArgRole::ActivationIn, act_enc, true),
                buf_param("inj_w", ArgRole::ActivationIn, QuantEncoding::F32, true),
                buf_param("norm_w", ArgRole::ReadOnlyWeight, act_enc, true),
                buf_param("hyper_normed", ArgRole::Output, act_enc, false),
                scalar_param("rows", QuantEncoding::I32),
                scalar_param("hidden", QuantEncoding::I32),
                scalar_param("hc_count", QuantEncoding::I32),
                scalar_param("weight_len", QuantEncoding::I32),
                scalar_param("eps", QuantEncoding::F32),
            ],
            domain: ScalarDomain::ReduceRows {
                group_var: Some("g".to_owned()),
                groups_bound: Some(ScalarBound::Param("hc_count".to_owned())),
                row_var: "r".to_owned(),
                rows_bound: ScalarBound::Param("rows".to_owned()),
                col_var: "c".to_owned(),
                cols_bound: ScalarBound::Param("hidden".to_owned()),
            },
            stmts: vec![
                let_stmt(
                    "w_base",
                    bin(
                        ScalarBinaryOp::Rem,
                        bin(ScalarBinaryOp::Mul, var("g"), u32_cast(var("hidden"))),
                        u32_cast(var("weight_len")),
                    ),
                ),
                let_stmt("iw", load1("inj_w", pair_idx.clone())),
                let_stmt(
                    "h_base",
                    bin(ScalarBinaryOp::Mul, pair_idx, u32_cast(var("hidden"))),
                ),
                store1(
                    "hyper",
                    h_idx.clone(),
                    fma(
                        load2("block_out", var("r"), var("c")),
                        var("iw"),
                        load1("hyper", h_idx.clone()),
                    ),
                ),
                let_stmt("nh", load1("hyper", h_idx.clone())),
                let_stmt(
                    "inv_rms",
                    un(
                        ScalarUnaryOp::Rsqrt,
                        bin(
                            ScalarBinaryOp::Add,
                            red(
                                ScalarReduceOp::Mean,
                                bin(ScalarBinaryOp::Mul, var("nh"), var("nh")),
                            ),
                            var("eps"),
                        ),
                    ),
                ),
                store1(
                    "hyper_normed",
                    h_idx,
                    bin(
                        ScalarBinaryOp::Mul,
                        bin(ScalarBinaryOp::Mul, var("nh"), var("inv_rms")),
                        bin(
                            ScalarBinaryOp::Add,
                            ScalarExpr::Float(1.0),
                            load1("norm_w", bin(ScalarBinaryOp::Add, var("w_base"), var("c"))),
                        ),
                    ),
                ),
            ],
        }
    }

    /// Constructs the exact 7-arg Hyper-Connections up-mix + fused `(1+w)` RMSNorm [`ScalarKernelSpec`].
    #[must_use]
    pub fn hc_up_mix(streams: usize, act_enc: QuantEncoding) -> Self {
        let streams_u64 = u64::try_from(streams.max(1)).unwrap_or(1);
        let mut stmts = Vec::with_capacity(streams * 2 + 4);
        stmts.push(let_stmt("h_u", u32_cast(var("hidden"))));
        for s in 0..streams.max(1) {
            let s_u64 = u64::try_from(s).unwrap_or(0);
            let idx = bin(
                ScalarBinaryOp::Add,
                bin(ScalarBinaryOp::Mul, var("r"), ScalarExpr::Int(streams_u64)),
                ScalarExpr::Int(s_u64),
            );
            stmts.push(let_stmt(&format!("hp_{s}"), load1("h_pre", idx.clone())));
            stmts.push(let_stmt(
                &format!("hb_{s}"),
                bin(ScalarBinaryOp::Mul, idx, var("h_u")),
            ));
        }
        let mut m_expr = bin(
            ScalarBinaryOp::Mul,
            load1("hyper", bin(ScalarBinaryOp::Add, var("hb_0"), var("c"))),
            var("hp_0"),
        );
        for s in 1..streams.max(1) {
            m_expr = fma(
                load1(
                    "hyper",
                    bin(ScalarBinaryOp::Add, var(&format!("hb_{s}")), var("c")),
                ),
                var(&format!("hp_{s}")),
                m_expr,
            );
        }
        stmts.push(let_stmt("m", m_expr));
        stmts.push(let_stmt(
            "inv_rms",
            un(
                ScalarUnaryOp::Rsqrt,
                bin(
                    ScalarBinaryOp::Add,
                    red(
                        ScalarReduceOp::Mean,
                        bin(ScalarBinaryOp::Mul, var("m"), var("m")),
                    ),
                    var("eps"),
                ),
            ),
        ));
        stmts.push(store2(
            "out_norm",
            var("r"),
            var("c"),
            bin(
                ScalarBinaryOp::Mul,
                bin(ScalarBinaryOp::Mul, var("m"), var("inv_rms")),
                bin(
                    ScalarBinaryOp::Add,
                    ScalarExpr::Float(1.0),
                    load1("norm_w", var("c")),
                ),
            ),
        ));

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
            domain: ScalarDomain::ReduceRows {
                group_var: None,
                groups_bound: None,
                row_var: "r".to_owned(),
                rows_bound: ScalarBound::Param("rows".to_owned()),
                col_var: "c".to_owned(),
                cols_bound: ScalarBound::Param("hidden".to_owned()),
            },
            stmts,
        }
    }

    /// Constructs the exact 6-arg Hyper-Connections in-place residual down-mix [`ScalarKernelSpec`]
    /// (`hyper, branch_out, h_res, h_post, rows, hidden`).
    #[must_use]
    pub fn hc_down_mix(streams: usize, act_enc: QuantEncoding) -> Self {
        let s_count = streams.max(1);
        let stream_count_u64 = u64::try_from(s_count).unwrap_or(1);
        let stream_sq_u64 = stream_count_u64 * stream_count_u64;
        let mut stmts = Vec::with_capacity(s_count * 4 + 3);
        stmts.push(let_stmt("h_u", u32_cast(var("hidden"))));
        for s in 0..s_count {
            let su = u64::try_from(s).unwrap_or(0);
            let idx = bin(
                ScalarBinaryOp::Add,
                bin(
                    ScalarBinaryOp::Mul,
                    var("r"),
                    ScalarExpr::Int(stream_count_u64),
                ),
                ScalarExpr::Int(su),
            );
            stmts.push(let_stmt(
                &format!("hb_{s}"),
                bin(ScalarBinaryOp::Mul, idx, var("h_u")),
            ));
            stmts.push(let_stmt(
                &format!("s_{s}"),
                load1(
                    "hyper",
                    bin(ScalarBinaryOp::Add, var(&format!("hb_{s}")), var("c")),
                ),
            ));
        }
        stmts.push(let_stmt("b", load2("branch_out", var("r"), var("c"))));
        for s in 0..s_count {
            let su = u64::try_from(s).unwrap_or(0);
            let post_idx = bin(
                ScalarBinaryOp::Add,
                bin(
                    ScalarBinaryOp::Mul,
                    var("r"),
                    ScalarExpr::Int(stream_count_u64),
                ),
                ScalarExpr::Int(su),
            );
            let mut acc = bin(ScalarBinaryOp::Mul, load1("h_post", post_idx), var("b"));
            for k in 0..s_count {
                let ku = u64::try_from(k).unwrap_or(0);
                let res_idx = bin(
                    ScalarBinaryOp::Add,
                    bin(
                        ScalarBinaryOp::Mul,
                        var("r"),
                        ScalarExpr::Int(stream_sq_u64),
                    ),
                    ScalarExpr::Int(su * stream_count_u64 + ku),
                );
                acc = fma(load1("h_res", res_idx), var(&format!("s_{k}")), acc);
            }
            stmts.push(store1(
                "hyper",
                bin(ScalarBinaryOp::Add, var(&format!("hb_{s}")), var("c")),
                acc,
            ));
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
            domain: ScalarDomain::ReduceRows {
                group_var: None,
                groups_bound: None,
                row_var: "r".to_owned(),
                rows_bound: ScalarBound::Param("rows".to_owned()),
                col_var: "c".to_owned(),
                cols_bound: ScalarBound::Param("hidden".to_owned()),
            },
            stmts,
        }
    }

    /// Constructs the exact 6-arg token embedding table lookup [`ScalarKernelSpec`]
    /// (`token_ids, weight, out, num_tokens, hidden, vocab_size`).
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
            domain: ScalarDomain::ReduceRows {
                group_var: None,
                groups_bound: None,
                row_var: "r".to_owned(),
                rows_bound: ScalarBound::Param("num_tokens".to_owned()),
                col_var: "c".to_owned(),
                cols_bound: ScalarBound::Param("hidden".to_owned()),
            },
            stmts: vec![
                let_stmt("tok", load1("token_ids", var("r"))),
                ScalarStmt::If {
                    cond: bin(ScalarBinaryOp::Lt, var("tok"), u32_cast(var("vocab_size"))),
                    then_stmts: vec![store2(
                        "out",
                        var("r"),
                        var("c"),
                        load1(
                            "weight",
                            bin(
                                ScalarBinaryOp::Add,
                                bin(ScalarBinaryOp::Mul, var("tok"), u32_cast(var("hidden"))),
                                var("c"),
                            ),
                        ),
                    )],
                    else_stmts: Vec::new(),
                },
            ],
        }
    }

    /// Constructs the exact 6-arg Per-Layer Embedding (PLE) gather + scale + in-place residual add
    /// [`ScalarKernelSpec`] (`x, ple_table, ple_ids, rows, hidden, scale`).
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
            domain: ScalarDomain::ReduceRows {
                group_var: None,
                groups_bound: None,
                row_var: "r".to_owned(),
                rows_bound: ScalarBound::Param("rows".to_owned()),
                col_var: "c".to_owned(),
                cols_bound: ScalarBound::Param("hidden".to_owned()),
            },
            stmts: vec![
                let_stmt("pid", u32_cast(load1("ple_ids", var("r")))),
                let_stmt(
                    "pv",
                    load1(
                        "ple_table",
                        bin(
                            ScalarBinaryOp::Add,
                            bin(ScalarBinaryOp::Mul, var("pid"), u32_cast(var("hidden"))),
                            var("c"),
                        ),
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

    /// Constructs the exact-ABI LayerNorm [`ScalarKernelSpec`]
    /// (`x, weight, [bias], out, num_rows, hidden, eps`).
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
        let normed = bin(
            ScalarBinaryOp::Mul,
            bin(ScalarBinaryOp::Mul, var("d"), var("inv")),
            load1("weight", var("c")),
        );
        let out_expr = if has_bias {
            bin(ScalarBinaryOp::Add, normed, load1("bias", var("c")))
        } else {
            normed
        };
        Self {
            params,
            domain: ScalarDomain::ReduceRows {
                group_var: None,
                groups_bound: None,
                row_var: "r".to_owned(),
                rows_bound: ScalarBound::Param("num_rows".to_owned()),
                col_var: "c".to_owned(),
                cols_bound: ScalarBound::Param("hidden".to_owned()),
            },
            stmts: vec![
                let_stmt("xv", load2("x", var("r"), var("c"))),
                let_stmt("mu", red(ScalarReduceOp::Mean, var("xv"))),
                let_stmt("d", bin(ScalarBinaryOp::Sub, var("xv"), var("mu"))),
                let_stmt(
                    "inv",
                    un(
                        ScalarUnaryOp::Rsqrt,
                        bin(
                            ScalarBinaryOp::Add,
                            red(
                                ScalarReduceOp::Mean,
                                bin(ScalarBinaryOp::Mul, var("d"), var("d")),
                            ),
                            var("eps"),
                        ),
                    ),
                ),
                store2("out", var("r"), var("c"), out_expr),
            ],
        }
    }

    /// Constructs the exact-ABI Softmax forward (`x, out, num_rows, cols`) or backward
    /// (`d_y, y, d_x, num_rows, cols`) [`ScalarKernelSpec`].
    #[must_use]
    pub fn softmax(backward: bool, act_enc: QuantEncoding) -> Self {
        if backward {
            Self {
                params: vec![
                    buf_param("d_y", ArgRole::ActivationIn, act_enc, true),
                    buf_param("y", ArgRole::ActivationIn, act_enc, true),
                    buf_param("d_x", ArgRole::Output, act_enc, false),
                    scalar_param("num_rows", QuantEncoding::I32),
                    scalar_param("cols", QuantEncoding::I32),
                ],
                domain: ScalarDomain::ReduceRows {
                    group_var: None,
                    groups_bound: None,
                    row_var: "r".to_owned(),
                    rows_bound: ScalarBound::Param("num_rows".to_owned()),
                    col_var: "c".to_owned(),
                    cols_bound: ScalarBound::Param("cols".to_owned()),
                },
                stmts: vec![
                    let_stmt("dy", load2("d_y", var("r"), var("c"))),
                    let_stmt("yv", load2("y", var("r"), var("c"))),
                    let_stmt(
                        "row_dot",
                        red(
                            ScalarReduceOp::Sum,
                            bin(ScalarBinaryOp::Mul, var("dy"), var("yv")),
                        ),
                    ),
                    store2(
                        "d_x",
                        var("r"),
                        var("c"),
                        bin(
                            ScalarBinaryOp::Mul,
                            var("yv"),
                            bin(ScalarBinaryOp::Sub, var("dy"), var("row_dot")),
                        ),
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
                domain: ScalarDomain::ReduceRows {
                    group_var: None,
                    groups_bound: None,
                    row_var: "r".to_owned(),
                    rows_bound: ScalarBound::Param("num_rows".to_owned()),
                    col_var: "c".to_owned(),
                    cols_bound: ScalarBound::Param("cols".to_owned()),
                },
                stmts: vec![
                    let_stmt("xv", load2("x", var("r"), var("c"))),
                    let_stmt("row_max", red(ScalarReduceOp::Max, var("xv"))),
                    let_stmt(
                        "ex",
                        un(
                            ScalarUnaryOp::Exp,
                            bin(ScalarBinaryOp::Sub, var("xv"), var("row_max")),
                        ),
                    ),
                    let_stmt(
                        "inv",
                        bin(
                            ScalarBinaryOp::Div,
                            ScalarExpr::Float(1.0),
                            bin(
                                ScalarBinaryOp::Max,
                                red(ScalarReduceOp::Sum, var("ex")),
                                ScalarExpr::Float(1e-30),
                            ),
                        ),
                    ),
                    store2(
                        "out",
                        var("r"),
                        var("c"),
                        bin(ScalarBinaryOp::Mul, var("ex"), var("inv")),
                    ),
                ],
            }
        }
    }

    /// Converts any [`PointwiseStep`] DAG into an exact-ABI 1D `map` [`ScalarKernelSpec`]
    /// (`in_0..in_{N-1}, out_0..out_{M-1}, num_elems`).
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
            let vid = num_inputs + si;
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
                PointwiseOp::Square => bin(ScalarBinaryOp::Mul, arg(0), arg(0)),
                PointwiseOp::Recip => bin(ScalarBinaryOp::Div, ScalarExpr::Float(1.0), arg(0)),
                PointwiseOp::Scale(c) => {
                    bin(ScalarBinaryOp::Mul, arg(0), ScalarExpr::Float(f64::from(c)))
                }
                PointwiseOp::AddScalar(c) => {
                    bin(ScalarBinaryOp::Add, arg(0), ScalarExpr::Float(f64::from(c)))
                }
                PointwiseOp::Clamp { min, max } => ScalarExpr::Clamp {
                    x: Box::new(arg(0)),
                    lo: Box::new(ScalarExpr::Float(f64::from(min))),
                    hi: Box::new(ScalarExpr::Float(f64::from(max))),
                },
                PointwiseOp::LeakyRelu(alpha) => ScalarExpr::Select {
                    cond: Box::new(bin(ScalarBinaryOp::Ge, arg(0), ScalarExpr::Float(0.0))),
                    then_val: Box::new(arg(0)),
                    else_val: Box::new(bin(
                        ScalarBinaryOp::Mul,
                        arg(0),
                        ScalarExpr::Float(f64::from(alpha)),
                    )),
                },
                PointwiseOp::Cast(_) => arg(0),
                PointwiseOp::Add => bin(ScalarBinaryOp::Add, arg(0), arg(1)),
                PointwiseOp::Sub => bin(ScalarBinaryOp::Sub, arg(0), arg(1)),
                PointwiseOp::Mul => bin(ScalarBinaryOp::Mul, arg(0), arg(1)),
                PointwiseOp::Div => bin(ScalarBinaryOp::Div, arg(0), arg(1)),
                PointwiseOp::Max => bin(ScalarBinaryOp::Max, arg(0), arg(1)),
                PointwiseOp::Min => bin(ScalarBinaryOp::Min, arg(0), arg(1)),
                PointwiseOp::Pow => bin(ScalarBinaryOp::Pow, arg(0), arg(1)),
                PointwiseOp::Where => ScalarExpr::Select {
                    cond: Box::new(bin(ScalarBinaryOp::Ne, arg(0), ScalarExpr::Float(0.0))),
                    then_val: Box::new(arg(1)),
                    else_val: Box::new(arg(2)),
                },
            };
            stmts.push(let_stmt(&format!("v{vid}"), expr));
        }
        for (oi, &ostep) in output_steps.iter().enumerate() {
            let vid = num_inputs + ostep;
            stmts.push(store1(
                &format!("out_{oi}"),
                var("idx"),
                var(&format!("v{vid}")),
            ));
        }
        Self {
            params,
            domain: ScalarDomain::Map {
                var: "idx".to_owned(),
                bound: ScalarBound::Param("num_elems".to_owned()),
            },
            stmts,
        }
    }

    /// Fallible alias for [`Self::from_pointwise`].
    #[must_use]
    pub fn try_from_pointwise(
        num_inputs: usize,
        steps: &[PointwiseStep],
        output_steps: &[usize],
        act_enc: QuantEncoding,
    ) -> Option<Self> {
        Some(Self::from_pointwise(
            num_inputs,
            steps,
            output_steps,
            act_enc,
        ))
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
            bin(ScalarBinaryOp::Lt, var("tgt"), u32_cast(var("vocab_size"))),
        );
        let mut stmts = vec![
            let_stmt("tgt", load1("targets", var("r"))),
            let_stmt("lv", load2("logits", var("r"), var("c"))),
            let_stmt("row_max", red(ScalarReduceOp::Max, var("lv"))),
            let_stmt(
                "ex",
                un(
                    ScalarUnaryOp::Exp,
                    bin(ScalarBinaryOp::Sub, var("lv"), var("row_max")),
                ),
            ),
            let_stmt("row_sum", red(ScalarReduceOp::Sum, var("ex"))),
            ScalarStmt::Once {
                body: vec![ScalarStmt::If {
                    cond: valid.clone(),
                    then_stmts: vec![store1(
                        "loss_out",
                        var("r"),
                        bin(
                            ScalarBinaryOp::Sub,
                            bin(
                                ScalarBinaryOp::Add,
                                un(ScalarUnaryOp::Log, var("row_sum")),
                                var("row_max"),
                            ),
                            load2("logits", var("r"), var("tgt")),
                        ),
                    )],
                    else_stmts: vec![store1("loss_out", var("r"), ScalarExpr::Float(0.0))],
                }],
            },
        ];
        if backward {
            let is_tgt = ScalarExpr::Select {
                cond: Box::new(bin(ScalarBinaryOp::Eq, var("c"), var("tgt"))),
                then_val: Box::new(ScalarExpr::Float(1.0)),
                else_val: Box::new(ScalarExpr::Float(0.0)),
            };
            stmts.push(ScalarStmt::If {
                cond: valid,
                then_stmts: vec![store2(
                    "d_logits",
                    var("r"),
                    var("c"),
                    bin(
                        ScalarBinaryOp::Mul,
                        bin(
                            ScalarBinaryOp::Sub,
                            bin(ScalarBinaryOp::Div, var("ex"), var("row_sum")),
                            is_tgt,
                        ),
                        var("grad_scale"),
                    ),
                )],
                else_stmts: vec![store2(
                    "d_logits",
                    var("r"),
                    var("c"),
                    ScalarExpr::Float(0.0),
                )],
            });
        }
        Self {
            params,
            domain: ScalarDomain::ReduceRows {
                group_var: None,
                groups_bound: None,
                row_var: "r".to_owned(),
                rows_bound: ScalarBound::Param("num_rows".to_owned()),
                col_var: "c".to_owned(),
                cols_bound: ScalarBound::Param("vocab_size".to_owned()),
            },
            stmts,
        }
    }

    /// Backward pass of RMSNorm computing `d_x` and atomically accumulating `d_w`.
    #[must_use]
    pub fn rms_norm_bwd(one_plus_weight: bool, act_enc: QuantEncoding) -> Self {
        let w = load1("weight", var("c"));
        let scale = if one_plus_weight {
            bin(ScalarBinaryOp::Add, ScalarExpr::Float(1.0), w)
        } else {
            w
        };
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
            domain: ScalarDomain::ReduceRows {
                group_var: None,
                groups_bound: None,
                row_var: "r".to_owned(),
                rows_bound: ScalarBound::Param("rows".to_owned()),
                col_var: "c".to_owned(),
                cols_bound: ScalarBound::Param("hidden".to_owned()),
            },
            stmts: vec![
                let_stmt("xv", load2("x", var("r"), var("c"))),
                let_stmt("dy", load2("d_y", var("r"), var("c"))),
                let_stmt(
                    "inv_rms",
                    un(
                        ScalarUnaryOp::Rsqrt,
                        bin(
                            ScalarBinaryOp::Add,
                            red(
                                ScalarReduceOp::Mean,
                                bin(ScalarBinaryOp::Mul, var("xv"), var("xv")),
                            ),
                            var("eps"),
                        ),
                    ),
                ),
                let_stmt("dy_w", bin(ScalarBinaryOp::Mul, var("dy"), scale)),
                let_stmt(
                    "dot_mean",
                    red(
                        ScalarReduceOp::Mean,
                        bin(ScalarBinaryOp::Mul, var("dy_w"), var("xv")),
                    ),
                ),
                store2(
                    "d_x",
                    var("r"),
                    var("c"),
                    bin(
                        ScalarBinaryOp::Mul,
                        var("inv_rms"),
                        bin(
                            ScalarBinaryOp::Sub,
                            var("dy_w"),
                            bin(
                                ScalarBinaryOp::Mul,
                                bin(
                                    ScalarBinaryOp::Mul,
                                    var("xv"),
                                    bin(ScalarBinaryOp::Mul, var("inv_rms"), var("inv_rms")),
                                ),
                                var("dot_mean"),
                            ),
                        ),
                    ),
                ),
                atomic_add1(
                    "d_w",
                    var("c"),
                    bin(
                        ScalarBinaryOp::Mul,
                        bin(ScalarBinaryOp::Mul, var("dy"), var("xv")),
                        var("inv_rms"),
                    ),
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
            domain: ScalarDomain::Map {
                var: "idx".to_owned(),
                bound: ScalarBound::Param("num_elems".to_owned()),
            },
            stmts: vec![
                let_stmt("dy", load1("d_y", var("idx"))),
                let_stmt("g", load1("gate", var("idx"))),
                let_stmt("u", load1("up", var("idx"))),
                let_stmt("s", un(ScalarUnaryOp::Sigmoid, var("g"))),
                let_stmt(
                    "dsilu",
                    bin(
                        ScalarBinaryOp::Mul,
                        var("s"),
                        bin(
                            ScalarBinaryOp::Add,
                            ScalarExpr::Float(1.0),
                            bin(
                                ScalarBinaryOp::Mul,
                                var("g"),
                                bin(ScalarBinaryOp::Sub, ScalarExpr::Float(1.0), var("s")),
                            ),
                        ),
                    ),
                ),
                store1(
                    "d_gate",
                    var("idx"),
                    bin(
                        ScalarBinaryOp::Mul,
                        bin(ScalarBinaryOp::Mul, var("dy"), var("u")),
                        var("dsilu"),
                    ),
                ),
                store1(
                    "d_up",
                    var("idx"),
                    bin(
                        ScalarBinaryOp::Mul,
                        var("dy"),
                        bin(ScalarBinaryOp::Mul, var("g"), var("s")),
                    ),
                ),
            ],
        }
    }

    /// Inverse Rotary Position Embedding backward on `d_q` and `d_k`.
    #[must_use]
    #[expect(
        clippy::too_many_lines,
        reason = "Constructs paired inverse-RoPE scalar AST for both query and key gradient tensors."
    )]
    pub fn rope_bwd(
        head_dim: usize,
        num_q_heads: usize,
        num_kv_heads: usize,
        rot_dim: usize,
        rope_theta: f32,
        act_enc: QuantEncoding,
    ) -> Self {
        let half_rot = u64::try_from((rot_dim / 2).max(1)).unwrap_or(1);
        let rot_dim_f = f64::from(u32::try_from(rot_dim.max(2)).unwrap_or(2));
        let hd = u64::try_from(head_dim.max(1)).unwrap_or(1);
        let nq = u64::try_from(num_q_heads.max(1)).unwrap_or(1);
        let nkv = u64::try_from(num_kv_heads.max(1)).unwrap_or(1);
        let total_cols =
            u32::try_from((num_q_heads + num_kv_heads) * (rot_dim / 2).max(1)).unwrap_or(u32::MAX);

        let q_base = bin(
            ScalarBinaryOp::Mul,
            bin(
                ScalarBinaryOp::Add,
                bin(ScalarBinaryOp::Mul, var("r"), ScalarExpr::Int(nq)),
                var("h"),
            ),
            ScalarExpr::Int(hd),
        );
        let k_base = bin(
            ScalarBinaryOp::Mul,
            bin(
                ScalarBinaryOp::Add,
                bin(ScalarBinaryOp::Mul, var("r"), ScalarExpr::Int(nkv)),
                bin(ScalarBinaryOp::Sub, var("h"), ScalarExpr::Int(nq)),
            ),
            ScalarExpr::Int(hd),
        );

        let q_i0 = bin(ScalarBinaryOp::Add, var("q_base"), var("pair"));
        let q_i1 = bin(ScalarBinaryOp::Add, q_i0.clone(), ScalarExpr::Int(half_rot));
        let k_i0 = bin(ScalarBinaryOp::Add, var("k_base"), var("pair"));
        let k_i1 = bin(ScalarBinaryOp::Add, k_i0.clone(), ScalarExpr::Int(half_rot));

        Self {
            params: vec![
                buf_param("d_q", ArgRole::State, act_enc, false),
                buf_param("d_k", ArgRole::State, act_enc, false),
                buf_param("positions", ArgRole::ActivationIn, QuantEncoding::U32, true),
                scalar_param("num_tokens", QuantEncoding::I32),
            ],
            domain: ScalarDomain::ReduceRows {
                group_var: None,
                groups_bound: None,
                row_var: "r".to_owned(),
                rows_bound: ScalarBound::Param("num_tokens".to_owned()),
                col_var: "c".to_owned(),
                cols_bound: ScalarBound::Lit(total_cols),
            },
            stmts: vec![
                let_stmt("pos", f32_cast(load1("positions", var("r")))),
                let_stmt(
                    "h",
                    bin(ScalarBinaryOp::Div, var("c"), ScalarExpr::Int(half_rot)),
                ),
                let_stmt(
                    "pair",
                    bin(ScalarBinaryOp::Rem, var("c"), ScalarExpr::Int(half_rot)),
                ),
                let_stmt(
                    "angle",
                    bin(
                        ScalarBinaryOp::Div,
                        var("pos"),
                        bin(
                            ScalarBinaryOp::Pow,
                            ScalarExpr::Float(f64::from(rope_theta)),
                            bin(
                                ScalarBinaryOp::Div,
                                bin(
                                    ScalarBinaryOp::Mul,
                                    f32_cast(var("pair")),
                                    ScalarExpr::Float(2.0),
                                ),
                                ScalarExpr::Float(rot_dim_f),
                            ),
                        ),
                    ),
                ),
                let_stmt("cs", un(ScalarUnaryOp::Cos, var("angle"))),
                let_stmt("sn", un(ScalarUnaryOp::Sin, var("angle"))),
                ScalarStmt::If {
                    cond: bin(ScalarBinaryOp::Lt, var("h"), ScalarExpr::Int(nq)),
                    then_stmts: vec![
                        let_stmt("q_base", q_base),
                        let_stmt("g0", load1("d_q", q_i0.clone())),
                        let_stmt("g1", load1("d_q", q_i1.clone())),
                        store1(
                            "d_q",
                            q_i0,
                            bin(
                                ScalarBinaryOp::Add,
                                bin(ScalarBinaryOp::Mul, var("g0"), var("cs")),
                                bin(ScalarBinaryOp::Mul, var("g1"), var("sn")),
                            ),
                        ),
                        store1(
                            "d_q",
                            q_i1,
                            bin(
                                ScalarBinaryOp::Sub,
                                bin(ScalarBinaryOp::Mul, var("g1"), var("cs")),
                                bin(ScalarBinaryOp::Mul, var("g0"), var("sn")),
                            ),
                        ),
                    ],
                    else_stmts: vec![
                        let_stmt("k_base", k_base),
                        let_stmt("g0", load1("d_k", k_i0.clone())),
                        let_stmt("g1", load1("d_k", k_i1.clone())),
                        store1(
                            "d_k",
                            k_i0,
                            bin(
                                ScalarBinaryOp::Add,
                                bin(ScalarBinaryOp::Mul, var("g0"), var("cs")),
                                bin(ScalarBinaryOp::Mul, var("g1"), var("sn")),
                            ),
                        ),
                        store1(
                            "d_k",
                            k_i1,
                            bin(
                                ScalarBinaryOp::Sub,
                                bin(ScalarBinaryOp::Mul, var("g1"), var("cs")),
                                bin(ScalarBinaryOp::Mul, var("g0"), var("sn")),
                            ),
                        ),
                    ],
                },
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
            domain: ScalarDomain::Map {
                var: "idx".to_owned(),
                bound: ScalarBound::Param("n".to_owned()),
            },
            stmts: vec![
                let_stmt("p", load1("param", var("idx"))),
                let_stmt("g", load1("grad", var("idx"))),
                let_stmt(
                    "m_new",
                    fma(
                        var("beta1"),
                        load1("m", var("idx")),
                        bin(
                            ScalarBinaryOp::Mul,
                            bin(ScalarBinaryOp::Sub, ScalarExpr::Float(1.0), var("beta1")),
                            var("g"),
                        ),
                    ),
                ),
                let_stmt(
                    "v_new",
                    fma(
                        var("beta2"),
                        load1("v", var("idx")),
                        bin(
                            ScalarBinaryOp::Mul,
                            bin(ScalarBinaryOp::Sub, ScalarExpr::Float(1.0), var("beta2")),
                            bin(ScalarBinaryOp::Mul, var("g"), var("g")),
                        ),
                    ),
                ),
                store1("m", var("idx"), var("m_new")),
                store1("v", var("idx"), var("v_new")),
                let_stmt(
                    "m_hat",
                    bin(ScalarBinaryOp::Mul, var("m_new"), var("inv_bc1")),
                ),
                let_stmt(
                    "v_hat",
                    bin(ScalarBinaryOp::Mul, var("v_new"), var("inv_bc2")),
                ),
                let_stmt(
                    "p_decayed",
                    bin(
                        ScalarBinaryOp::Mul,
                        var("p"),
                        bin(
                            ScalarBinaryOp::Sub,
                            ScalarExpr::Float(1.0),
                            bin(ScalarBinaryOp::Mul, var("lr"), var("weight_decay")),
                        ),
                    ),
                ),
                store1(
                    "param",
                    var("idx"),
                    bin(
                        ScalarBinaryOp::Sub,
                        var("p_decayed"),
                        bin(
                            ScalarBinaryOp::Mul,
                            var("lr"),
                            bin(
                                ScalarBinaryOp::Div,
                                var("m_hat"),
                                bin(
                                    ScalarBinaryOp::Add,
                                    un(ScalarUnaryOp::Sqrt, var("v_hat")),
                                    var("eps"),
                                ),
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
            domain: ScalarDomain::ReduceRows {
                group_var: None,
                groups_bound: None,
                row_var: "r".to_owned(),
                rows_bound: ScalarBound::Param("num_tokens".to_owned()),
                col_var: "c".to_owned(),
                cols_bound: ScalarBound::Param("hidden".to_owned()),
            },
            stmts: vec![
                let_stmt("tok", load1("token_ids", var("r"))),
                ScalarStmt::If {
                    cond: bin(ScalarBinaryOp::Lt, var("tok"), u32_cast(var("vocab_size"))),
                    then_stmts: vec![atomic_add1(
                        "d_weight",
                        bin(
                            ScalarBinaryOp::Add,
                            bin(ScalarBinaryOp::Mul, var("tok"), u32_cast(var("hidden"))),
                            var("c"),
                        ),
                        load2("d_out", var("r"), var("c")),
                    )],
                    else_stmts: Vec::new(),
                },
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
            domain: ScalarDomain::ReduceRows {
                group_var: None,
                groups_bound: None,
                row_var: "r".to_owned(),
                rows_bound: ScalarBound::Lit(1),
                col_var: "c".to_owned(),
                cols_bound: ScalarBound::Param("n".to_owned()),
            },
            stmts: vec![
                let_stmt("g", load1("grad", var("c"))),
                let_stmt(
                    "norm",
                    un(
                        ScalarUnaryOp::Sqrt,
                        red(
                            ScalarReduceOp::Sum,
                            bin(ScalarBinaryOp::Mul, var("g"), var("g")),
                        ),
                    ),
                ),
                let_stmt(
                    "scale",
                    ScalarExpr::Select {
                        cond: Box::new(bin(ScalarBinaryOp::Gt, var("norm"), var("max_norm"))),
                        then_val: Box::new(bin(ScalarBinaryOp::Div, var("max_norm"), var("norm"))),
                        else_val: Box::new(ScalarExpr::Float(1.0)),
                    },
                ),
                store1(
                    "grad",
                    var("c"),
                    bin(ScalarBinaryOp::Mul, var("g"), var("scale")),
                ),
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
            let_stmt("xc", bin(ScalarBinaryOp::Sub, var("xv"), var("mu"))),
            let_stmt(
                "inv_std",
                un(
                    ScalarUnaryOp::Rsqrt,
                    bin(
                        ScalarBinaryOp::Add,
                        red(
                            ScalarReduceOp::Mean,
                            bin(ScalarBinaryOp::Mul, var("xc"), var("xc")),
                        ),
                        var("eps"),
                    ),
                ),
            ),
            let_stmt("xhat", bin(ScalarBinaryOp::Mul, var("xc"), var("inv_std"))),
            let_stmt(
                "dy_w",
                bin(ScalarBinaryOp::Mul, var("dy"), load1("weight", var("c"))),
            ),
            let_stmt("mean_dyw", red(ScalarReduceOp::Mean, var("dy_w"))),
            let_stmt(
                "mean_dyw_xhat",
                red(
                    ScalarReduceOp::Mean,
                    bin(ScalarBinaryOp::Mul, var("dy_w"), var("xhat")),
                ),
            ),
            store2(
                "d_x",
                var("r"),
                var("c"),
                bin(
                    ScalarBinaryOp::Mul,
                    var("inv_std"),
                    bin(
                        ScalarBinaryOp::Sub,
                        bin(ScalarBinaryOp::Sub, var("dy_w"), var("mean_dyw")),
                        bin(ScalarBinaryOp::Mul, var("xhat"), var("mean_dyw_xhat")),
                    ),
                ),
            ),
            atomic_add1(
                "d_w",
                var("c"),
                bin(ScalarBinaryOp::Mul, var("dy"), var("xhat")),
            ),
        ];
        if has_bias {
            stmts.push(atomic_add1("d_b", var("c"), var("dy")));
        }
        Self {
            params,
            domain: ScalarDomain::ReduceRows {
                group_var: None,
                groups_bound: None,
                row_var: "r".to_owned(),
                rows_bound: ScalarBound::Param("rows".to_owned()),
                col_var: "c".to_owned(),
                cols_bound: ScalarBound::Param("hidden".to_owned()),
            },
            stmts,
        }
    }

    /// Fused partial RoPE, optional QK-RMSNorm, and quantized KV cache write.
    #[must_use]
    #[expect(
        clippy::too_many_lines,
        reason = "Constructs optional QK-RMSNorm, partial RoPE, and KV write scalar AST."
    )]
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
            if one_plus_weight {
                bin(ScalarBinaryOp::Add, ScalarExpr::Float(1.0), w)
            } else {
                w
            }
        };

        let mut stmts = vec![let_stmt("kv", load2("k", var("r"), var("c")))];
        let k_normed_c = if qk_norm {
            stmts.push(let_stmt(
                "inv_k",
                un(
                    ScalarUnaryOp::Rsqrt,
                    bin(
                        ScalarBinaryOp::Add,
                        red(
                            ScalarReduceOp::Mean,
                            bin(ScalarBinaryOp::Mul, var("kv"), var("kv")),
                        ),
                        var("eps"),
                    ),
                ),
            ));
            bin(
                ScalarBinaryOp::Mul,
                bin(ScalarBinaryOp::Mul, var("kv"), var("inv_k")),
                norm_scale(var("c")),
            )
        } else {
            var("kv")
        };
        stmts.push(let_stmt("kn", k_normed_c));

        let partner_col = ScalarExpr::Select {
            cond: Box::new(bin(ScalarBinaryOp::Lt, var("c"), ScalarExpr::Int(half_rot))),
            then_val: Box::new(bin(
                ScalarBinaryOp::Add,
                var("c"),
                ScalarExpr::Int(half_rot),
            )),
            else_val: Box::new(bin(
                ScalarBinaryOp::Sub,
                var("c"),
                ScalarExpr::Int(half_rot),
            )),
        };
        let k_other_raw = load2("k", var("r"), partner_col.clone());
        let k_other = if qk_norm {
            bin(
                ScalarBinaryOp::Mul,
                bin(ScalarBinaryOp::Mul, k_other_raw, var("inv_k")),
                norm_scale(partner_col),
            )
        } else {
            k_other_raw
        };

        stmts.push(let_stmt(
            "pair",
            bin(ScalarBinaryOp::Rem, var("c"), ScalarExpr::Int(half_rot)),
        ));
        stmts.push(let_stmt(
            "angle",
            bin(
                ScalarBinaryOp::Div,
                f32_cast(var("pos")),
                bin(
                    ScalarBinaryOp::Pow,
                    ScalarExpr::Float(f64::from(rope_theta)),
                    bin(
                        ScalarBinaryOp::Div,
                        bin(
                            ScalarBinaryOp::Mul,
                            f32_cast(var("pair")),
                            ScalarExpr::Float(2.0),
                        ),
                        ScalarExpr::Float(rot_f),
                    ),
                ),
            ),
        ));
        stmts.push(let_stmt("cs", un(ScalarUnaryOp::Cos, var("angle"))));
        stmts.push(let_stmt("sn", un(ScalarUnaryOp::Sin, var("angle"))));
        stmts.push(let_stmt("k_other", k_other));
        let k_rot_pair = ScalarExpr::Select {
            cond: Box::new(bin(ScalarBinaryOp::Lt, var("c"), ScalarExpr::Int(half_rot))),
            then_val: Box::new(bin(
                ScalarBinaryOp::Sub,
                bin(ScalarBinaryOp::Mul, var("kn"), var("cs")),
                bin(ScalarBinaryOp::Mul, var("k_other"), var("sn")),
            )),
            else_val: Box::new(bin(
                ScalarBinaryOp::Add,
                bin(ScalarBinaryOp::Mul, var("k_other"), var("sn")),
                bin(ScalarBinaryOp::Mul, var("kn"), var("cs")),
            )),
        };
        let k_out = ScalarExpr::Select {
            cond: Box::new(bin(ScalarBinaryOp::Lt, var("c"), ScalarExpr::Int(rot_u64))),
            then_val: Box::new(k_rot_pair),
            else_val: Box::new(var("kn")),
        };
        stmts.push(store2("k_cache", var("r"), var("c"), k_out));
        stmts.push(store2(
            "v_cache",
            var("r"),
            var("c"),
            load2("v", var("r"), var("c")),
        ));

        Self {
            params,
            domain: ScalarDomain::ReduceRows {
                group_var: None,
                groups_bound: None,
                row_var: "r".to_owned(),
                rows_bound: ScalarBound::Param("rows".to_owned()),
                col_var: "c".to_owned(),
                cols_bound: ScalarBound::Lit(hd_u32),
            },
            stmts,
        }
    }
}
