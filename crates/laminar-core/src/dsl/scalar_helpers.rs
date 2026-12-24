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
}
