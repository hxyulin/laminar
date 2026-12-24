//! Kernel item parser, structured `op` declarations, and unified `intrinsic` backend blocks.

use std::collections::{BTreeMap, BTreeSet};

use crate::dsl::{
    AttentionSpec, BlockKernel, BlockStmt, ContractSpec, CustomKernelOp, DflashSpec, EpilogueOp,
    InlineTarget, KernelAbi, KernelBody, KernelProgram, LaunchGeometry, MoeSpec, PdlMode,
    PdlPolicy, QuantEncoding, ReduceScope, ScalarDomain, ScalarKernelSpec, ScalarStmt, ScanSpec,
    SharedAlloc, SourceLoc, TileSchedule, TiledGemmSpec, TuneSpace, UtilitySpec,
};

use super::{
    super::{
        ParseError, Span, block_parser,
        cursor::{require_field, set_once},
        lexer::TokenKind,
        scalar_parser,
        types::DimExpr,
    },
    KernelAttrs, ParsedParams, Parser, collect_tile_params,
};

#[expect(
    clippy::large_enum_variant,
    reason = "Short-lived parser stack enum holding parsed structured kernel body before constructing KernelProgram."
)]
enum StructuredBody {
    Block(KernelAbi, Vec<SharedAlloc>, Vec<BlockStmt>),
    Scalar(ScalarDomain, Vec<ScalarStmt>),
    Contract(ContractSpec),
    TiledGemm(TiledGemmSpec),
    Scan(ScanSpec),
    AttentionDesc(AttentionSpec),
    DflashDesc(DflashSpec),
    UtilityDesc(UtilitySpec),
    MoeDesc(MoeSpec),
}

impl StructuredBody {
    const fn label(&self) -> &'static str {
        match self {
            Self::Block(..) => "block",
            Self::Scalar(..) => "map`/`reduce_rows",
            Self::Contract(_) => "contract",
            Self::TiledGemm(_) => "tiled_gemm",
            Self::Scan(_) => "scan",
            Self::AttentionDesc(_) => "attention_desc",
            Self::DflashDesc(_) => "dflash_desc",
            Self::UtilityDesc(_) => "utility_desc",
            Self::MoeDesc(_) => "moe_desc",
        }
    }
}

fn apply_attr_schedule(mut sched: TileSchedule, attrs: &KernelAttrs) -> TileSchedule {
    if let Some(pdl) = attrs.pdl {
        sched.pdl = pdl;
    }
    if let Some(occ) = attrs.occupancy {
        sched.occupancy = occ;
    }
    sched
}

impl Parser {
    #[expect(
        clippy::too_many_lines,
        reason = "Parses complete kernel declaration including generics, params, body variants, schedule, epilogue, tune, and intrinsics."
    )]
    pub(super) fn parse_kernel_with_attrs(
        &mut self,
        attrs: KernelAttrs,
    ) -> Result<KernelProgram, ParseError> {
        let kernel_span = self.cur().expect_keyword("kernel")?;
        let (name, _) = self.cur().expect_ident("kernel name")?;

        let dim_params = if self.at(&TokenKind::Lt) {
            self.parse_dim_params()?
        } else {
            Vec::new()
        };
        let (has_param_list, parsed_params) = if self.at(&TokenKind::LParen) {
            (true, self.parse_param_list()?)
        } else {
            (
                false,
                ParsedParams {
                    args: Vec::new(),
                    scalar_params: Vec::new(),
                    param_order: Vec::new(),
                    raw_order: Vec::new(),
                },
            )
        };
        let ParsedParams {
            args,
            scalar_params,
            param_order,
            raw_order,
        } = parsed_params;
        let scalar_name_set: BTreeSet<String> =
            scalar_params.iter().map(|(_, n)| n.clone()).collect();

        self.cur().expect(&TokenKind::LBrace)?;
        let mut op_body: Option<KernelBody> = None;
        let mut structured: Option<StructuredBody> = None;
        let mut block_schedule: Option<(LaunchGeometry, PdlPolicy)> = None;
        let mut fallback_op: Option<Box<KernelBody>> = None;
        let mut grid_exprs: Option<[DimExpr; 3]> = None;
        let mut smem: Option<usize> = None;
        let mut uses_preludes: Vec<String> = Vec::new();
        let mut schedule_parsed: Option<(TileSchedule, bool, Span)> = None;
        let mut epilogue: Option<Vec<EpilogueOp>> = None;
        let mut tune_space: Option<TuneSpace> = None;
        let mut targets: BTreeMap<String, InlineTarget> = BTreeMap::new();

        let set_structured = |slot: &mut Option<StructuredBody>,
                              next: StructuredBody,
                              kw_span: Span|
         -> Result<(), ParseError> {
            if let Some(prev) = slot.as_ref() {
                return Err(ParseError::new(
                    kw_span,
                    format!(
                        "kernel `{name}` cannot combine `{}` with `{}`",
                        next.label(),
                        prev.label()
                    ),
                ));
            }
            *slot = Some(next);
            Ok(())
        };

        while !self.at(&TokenKind::RBrace) {
            let (kw, kw_span) = self.cur().expect_ident(
                "kernel member (`op`, `map`, `reduce_rows`, `contract`, `tiled_gemm`, `scan`, `*_desc`, `grid`, `smem`, `uses`, `schedule`, `epilogue`, `tune`, or `intrinsic`)",
            )?;
            match kw.as_str() {
                "op" => {
                    if op_body.is_some() {
                        return Err(ParseError::new(
                            kw_span,
                            format!("duplicate `op` declaration in kernel `{name}`"),
                        ));
                    }
                    op_body = Some(self.parse_op_decl()?);
                }
                "block" => {
                    let tile_params =
                        collect_tile_params(&raw_order, &args, &scalar_params, kernel_span)?;
                    let abi = KernelAbi::from_tile_params(&tile_params);
                    let (shared_allocs, body) = block_parser::parse_block_body_from_tokens(
                        &self.tokens,
                        &mut self.pos,
                        &abi,
                    )?;
                    set_structured(
                        &mut structured,
                        StructuredBody::Block(abi, shared_allocs, body),
                        kw_span,
                    )?;
                }
                "map" => {
                    let (dom, stmts) =
                        scalar_parser::parse_scalar_map_block(&self.tokens, &mut self.pos)?;
                    set_structured(&mut structured, StructuredBody::Scalar(dom, stmts), kw_span)?;
                }
                "reduce_rows" => {
                    let (dom, stmts) =
                        scalar_parser::parse_scalar_reduce_rows_block(&self.tokens, &mut self.pos)?;
                    set_structured(&mut structured, StructuredBody::Scalar(dom, stmts), kw_span)?;
                }
                "contract" => {
                    let spec = self.parse_contract_block(&scalar_name_set)?;
                    set_structured(&mut structured, StructuredBody::Contract(spec), kw_span)?;
                }
                "tiled_gemm" => {
                    let spec = self.parse_tiled_gemm_block(&scalar_name_set)?;
                    set_structured(&mut structured, StructuredBody::TiledGemm(spec), kw_span)?;
                }
                "scan" => {
                    let spec = self.parse_scan_block(&scalar_name_set)?;
                    set_structured(&mut structured, StructuredBody::Scan(spec), kw_span)?;
                }
                "attention_desc" => {
                    let spec = self.parse_attention_desc_block(kw_span)?;
                    set_structured(
                        &mut structured,
                        StructuredBody::AttentionDesc(spec),
                        kw_span,
                    )?;
                }
                "dflash_desc" => {
                    let spec = self.parse_dflash_desc_block(kw_span)?;
                    set_structured(&mut structured, StructuredBody::DflashDesc(spec), kw_span)?;
                }
                "utility_desc" => {
                    let spec = self.parse_utility_desc_block(kw_span)?;
                    set_structured(&mut structured, StructuredBody::UtilityDesc(spec), kw_span)?;
                }
                "moe_desc" => {
                    let spec = self.parse_moe_desc_block(kw_span)?;
                    set_structured(&mut structured, StructuredBody::MoeDesc(spec), kw_span)?;
                }
                "fallback" => {
                    self.cur().expect_keyword("op")?;
                    if fallback_op.is_some() {
                        return Err(ParseError::new(
                            kw_span,
                            format!("duplicate `fallback op` declaration in kernel `{name}`"),
                        ));
                    }
                    fallback_op = Some(Box::new(self.parse_op_decl()?));
                }
                "uses" => {
                    loop {
                        let (pname, _) = self.cur().expect_ident("prelude name")?;
                        if !uses_preludes.contains(&pname) {
                            uses_preludes.push(pname);
                        }
                        if self.at(&TokenKind::Comma) {
                            self.cur().bump();
                        } else {
                            break;
                        }
                    }
                    self.cur().expect(&TokenKind::Semi)?;
                }
                "grid" => {
                    self.cur().expect(&TokenKind::LParen)?;
                    let gx = self.cur().parse_dim_expr()?;
                    self.cur().expect(&TokenKind::Comma)?;
                    let gy = self.cur().parse_dim_expr()?;
                    self.cur().expect(&TokenKind::Comma)?;
                    let gz = self.cur().parse_dim_expr()?;
                    if self.at(&TokenKind::Comma) {
                        self.cur().bump();
                    }
                    self.cur().expect(&TokenKind::RParen)?;
                    self.cur().expect(&TokenKind::Semi)?;
                    set_once(&mut grid_exprs, [gx, gy, gz], "grid", kw_span)?;
                }
                "smem" => {
                    let bytes = self.cur().expect_usize("smem bytes")?;
                    self.cur().expect(&TokenKind::Semi)?;
                    set_once(&mut smem, bytes, "smem", kw_span)?;
                }
                "schedule" => {
                    if schedule_parsed.is_some() || block_schedule.is_some() {
                        return Err(ParseError::new(
                            kw_span,
                            format!("duplicate `schedule` block in kernel `{name}`"),
                        ));
                    }
                    if matches!(structured, Some(StructuredBody::Block(..))) {
                        let mut launch = LaunchGeometry::default();
                        if let Some(occ) = attrs.occupancy {
                            launch.min_blocks_per_sm = occ.min_blocks_per_sm;
                        }
                        let mut pdl = attrs.pdl.unwrap_or_else(PdlPolicy::disabled);
                        block_parser::parse_block_schedule_from_tokens(
                            &self.tokens,
                            &mut self.pos,
                            &mut launch,
                            &mut pdl,
                        )?;
                        block_schedule = Some((launch, pdl));
                    } else {
                        schedule_parsed = Some(self.parse_schedule_block(
                            attrs.pdl.unwrap_or_else(PdlPolicy::disabled),
                            attrs.occupancy.unwrap_or_default(),
                        )?);
                    }
                }
                "epilogue" => {
                    let ep = self.parse_epilogue_block()?;
                    set_once(&mut epilogue, ep, "epilogue", kw_span)?;
                }
                "tune" => {
                    let ts = self.parse_tune_block()?;
                    set_once(&mut tune_space, ts, "tune", kw_span)?;
                }
                "intrinsic" => {
                    let (key, target, key_span) = self.parse_intrinsic_block()?;
                    if targets.insert(key.clone(), target).is_some() {
                        return Err(ParseError::new(
                            key_span,
                            format!("duplicate `intrinsic` target `{key}` in kernel `{name}`"),
                        ));
                    }
                }
                other => {
                    return Err(ParseError::new(
                        kw_span,
                        format!(
                            "unexpected kernel member `{other}`; expected `op`, `map`, `reduce_rows`, `contract`, `tiled_gemm`, `scan`, `*_desc`, `grid`, `smem`, `uses`, `schedule`, `epilogue`, `tune`, or `intrinsic`"
                        ),
                    ));
                }
            }
        }
        self.cur().expect(&TokenKind::RBrace)?;

        if let Some(sb) = structured {
            if op_body.is_some() || !targets.is_empty() || !uses_preludes.is_empty() {
                return Err(ParseError::new(
                    kernel_span,
                    format!(
                        "kernel `{name}` cannot combine `{}` with `op`, `uses`, or `intrinsic` blocks",
                        sb.label()
                    ),
                ));
            }
            let explicit_sched = schedule_parsed.map(|(s, _, _)| s);
            let (body, schedule) = match sb {
                StructuredBody::TiledGemm(mut spec) => {
                    spec.extra_params =
                        collect_tile_params(&raw_order, &args, &scalar_params, kernel_span)?;
                    let sched = explicit_sched
                        .unwrap_or_else(|| apply_attr_schedule(spec.default_schedule(), &attrs));
                    (KernelBody::TiledGemmDesc(spec), sched)
                }
                StructuredBody::Scan(mut spec) => {
                    spec.params =
                        collect_tile_params(&raw_order, &args, &scalar_params, kernel_span)?;
                    let sched = explicit_sched
                        .unwrap_or_else(|| apply_attr_schedule(spec.default_schedule(), &attrs));
                    (KernelBody::Scan(spec), sched)
                }
                StructuredBody::AttentionDesc(mut spec) => {
                    if !raw_order.is_empty() {
                        spec.params =
                            collect_tile_params(&raw_order, &args, &scalar_params, kernel_span)?;
                    }
                    let sched = explicit_sched
                        .unwrap_or_else(|| apply_attr_schedule(spec.default_schedule(), &attrs));
                    (KernelBody::AttentionDesc(spec), sched)
                }
                StructuredBody::DflashDesc(mut spec) => {
                    if !raw_order.is_empty() {
                        spec.params =
                            collect_tile_params(&raw_order, &args, &scalar_params, kernel_span)?;
                    }
                    let sched = explicit_sched
                        .unwrap_or_else(|| apply_attr_schedule(spec.default_schedule(), &attrs));
                    (KernelBody::DflashDesc(spec), sched)
                }
                StructuredBody::UtilityDesc(mut spec) => {
                    if !raw_order.is_empty() {
                        spec.params =
                            collect_tile_params(&raw_order, &args, &scalar_params, kernel_span)?;
                    }
                    let sched = explicit_sched
                        .unwrap_or_else(|| apply_attr_schedule(spec.default_schedule(), &attrs));
                    (KernelBody::UtilityDesc(spec), sched)
                }
                StructuredBody::MoeDesc(mut spec) => {
                    if !raw_order.is_empty() {
                        spec.params =
                            collect_tile_params(&raw_order, &args, &scalar_params, kernel_span)?;
                    }
                    let sched = explicit_sched
                        .unwrap_or_else(|| apply_attr_schedule(spec.default_schedule(), &attrs));
                    (KernelBody::MoeDesc(spec), sched)
                }
                StructuredBody::Contract(mut spec) => {
                    spec.extra_params =
                        collect_tile_params(&raw_order, &args, &scalar_params, kernel_span)?;
                    let sched = explicit_sched.unwrap_or_else(|| {
                        spec.default_schedule(
                            attrs.pdl.unwrap_or_else(PdlPolicy::disabled),
                            attrs.occupancy.unwrap_or_default(),
                        )
                    });
                    (KernelBody::Contract(spec), sched)
                }
                StructuredBody::Scalar(domain, stmts) => {
                    let spec = ScalarKernelSpec {
                        params: collect_tile_params(
                            &raw_order,
                            &args,
                            &scalar_params,
                            kernel_span,
                        )?,
                        domain,
                        stmts,
                    };
                    let sched = explicit_sched.unwrap_or_else(|| {
                        spec.default_schedule(
                            attrs.pdl.unwrap_or_else(PdlPolicy::disabled),
                            attrs.occupancy.unwrap_or_default(),
                        )
                    });
                    (KernelBody::ScalarKernel(spec), sched)
                }
                StructuredBody::Block(abi, shared_allocs, body) => {
                    let (launch, pdl) = if let Some(lp) = block_schedule {
                        lp
                    } else if let Some(sched) = explicit_sched {
                        let cluster_size = match sched.reduce_scope {
                            ReduceScope::Cluster { size } => u32::from(size),
                            _ => 0,
                        };
                        (
                            LaunchGeometry {
                                block_dim: [sched.block_threads.max(32), 1, 1],
                                default_grid: [1, 1, 1],
                                min_blocks_per_sm: sched.occupancy.min_blocks_per_sm,
                                cluster_size,
                            },
                            sched.pdl,
                        )
                    } else {
                        let mut l = LaunchGeometry::default();
                        if let Some(occ) = attrs.occupancy {
                            l.min_blocks_per_sm = occ.min_blocks_per_sm;
                        }
                        (l, attrs.pdl.unwrap_or_else(PdlPolicy::disabled))
                    };
                    let mut bk = BlockKernel {
                        name: name.clone(),
                        abi,
                        pdl_readonly_buffers: BTreeSet::new(),
                        launch,
                        pdl,
                        shared_allocs,
                        body,
                    };
                    bk.populate_pdl_readonly_from_abi();
                    let sched = block_parser::tile_schedule_from_block_kernel(&bk);
                    (KernelBody::BlockKernel(Box::new(bk)), sched)
                }
            };
            return Ok(KernelProgram {
                name,
                entry_symbol: attrs.entry,
                body,
                schedule,
                epilogue: epilogue.unwrap_or_default(),
                tune_space,
                description: attrs.doc.unwrap_or_default(),
            });
        }

        let Some((schedule, has_tile, sched_span)) = schedule_parsed else {
            return Err(ParseError::new(
                kernel_span,
                format!("kernel `{name}` is missing a `schedule {{ ... }}` block"),
            ));
        };
        let has_custom = has_param_list
            || !dim_params.is_empty()
            || grid_exprs.is_some()
            || smem.is_some()
            || !uses_preludes.is_empty()
            || !targets.is_empty()
            || attrs.op_doc.is_some();
        if !has_custom && !has_tile {
            return Err(ParseError::new(
                sched_span,
                "missing required field `tile` in `schedule`",
            ));
        }

        let mut entry_override = attrs.entry;
        let body = match (op_body, has_custom) {
            (Some(body), false) => body,
            (Some(_), true) => {
                return Err(ParseError::new(
                    kernel_span,
                    format!(
                        "kernel `{name}` cannot combine `op ...;` with custom parameters, `grid`, `smem`, or `intrinsic` blocks"
                    ),
                ));
            }
            (None, false) => {
                return Err(ParseError::new(
                    kernel_span,
                    format!(
                        "kernel `{name}` must define either an `op ...;` declaration or `intrinsic` target block(s)"
                    ),
                ));
            }
            (None, true) => {
                if targets.is_empty() {
                    return Err(ParseError::new(
                        kernel_span,
                        format!(
                            "custom kernel `{name}` must define at least one `intrinsic` target block"
                        ),
                    ));
                }
                let dim_env: BTreeMap<String, u64> = dim_params
                    .iter()
                    .map(|dp| (dp.name.clone(), dp.default.unwrap_or(1)))
                    .collect();
                let (grid_expr, grid_sym) = if let Some(exprs) = grid_exprs {
                    let all_const = exprs.iter().all(|e| matches!(e, DimExpr::Const(_)));
                    let mut concrete = [1u32; 3];
                    for (i, expr) in exprs.iter().enumerate() {
                        let val = expr.eval(&dim_env).unwrap_or(1).max(1);
                        concrete[i] = u32::try_from(val).map_err(|_| {
                            ParseError::new(
                                kernel_span,
                                format!("grid dimension {i} value `{val}` overflows u32"),
                            )
                        })?;
                    }
                    (concrete, (!all_const).then_some(exprs))
                } else {
                    ([1, 1, 1], None)
                };
                KernelBody::Custom(CustomKernelOp {
                    op_name: entry_override.take().unwrap_or_else(|| name.clone()),
                    dim_params,
                    args,
                    scalar_params,
                    param_order,
                    grid_expr,
                    grid_sym,
                    smem_bytes: smem.unwrap_or(0),
                    targets,
                    uses_preludes,
                    preludes: BTreeMap::new(),
                    fallback_op,
                    doc: attrs.op_doc.unwrap_or_default(),
                })
            }
        };

        Ok(KernelProgram {
            name,
            entry_symbol: entry_override,
            body,
            schedule,
            epilogue: epilogue.unwrap_or_default(),
            tune_space,
            description: attrs.doc.unwrap_or_default(),
        })
    }

    // ------------------------------------------------------------------------
    // Built-in `op <kind>(...)` Declarations
    // ------------------------------------------------------------------------

    fn parse_op_decl(&mut self) -> Result<KernelBody, ParseError> {
        let (kind, kind_span) = self.cur().expect_ident("op kind")?;
        self.cur().expect(&TokenKind::LParen)?;
        let body = match kind.as_str() {
            "quant_gemv" => self.parse_op_quant_gemv(kind_span)?,
            "tiled_gemm" => self.parse_op_tiled_gemm(kind_span)?,
            "swiglu_fused" => self.parse_op_swiglu_fused(kind_span)?,
            "attention_decode" => self.parse_op_attention_decode(kind_span)?,
            "attention_prefill" => self.parse_op_attention_prefill(kind_span)?,
            "attention_bwd" => self.parse_op_attention_bwd(kind_span)?,
            "hint4xl_gemm" => self.parse_op_hint4xl_gemm(kind_span)?,
            "hint4xl_moe" => self.parse_op_hint4xl_moe(kind_span)?,
            other => {
                return Err(ParseError::new(
                    kind_span,
                    format!(
                        "unknown op kind `{other}`; expected `quant_gemv`, `tiled_gemm`, `swiglu_fused`, `attention_decode`, `attention_prefill`, `attention_bwd`, `hint4xl_gemm`, or `hint4xl_moe`"
                    ),
                ));
            }
        };
        self.cur().expect(&TokenKind::RParen)?;
        self.cur().expect(&TokenKind::Semi)?;
        Ok(body)
    }

    fn parse_op_quant_gemv(&mut self, op_span: Span) -> Result<KernelBody, ParseError> {
        let (mut m, mut k, mut weight, mut act, mut out, mut grouped) =
            (None, None, None, None, None, None);
        self.parse_kv_until_rparen("quant_gemv field", |p, f, sp| {
            match f {
                "m" => set_once(&mut m, p.cur().expect_usize("m")?, "m", sp)?,
                "k" => set_once(&mut k, p.cur().expect_usize("k")?, "k", sp)?,
                "weight" => set_once(&mut weight, p.expect_encoding()?, "weight", sp)?,
                "act" => set_once(&mut act, p.expect_encoding()?, "act", sp)?,
                "out" => set_once(&mut out, p.expect_encoding()?, "out", sp)?,
                "grouped_experts" => set_once(
                    &mut grouped,
                    p.parse_optional_usize("grouped_experts")?,
                    "grouped_experts",
                    sp,
                )?,
                other => {
                    return Err(ParseError::new(
                        sp,
                        format!("unknown `quant_gemv` field `{other}`"),
                    ));
                }
            }
            Ok(())
        })?;
        Ok(KernelBody::QuantGemv {
            m: require_field(m, "m", "quant_gemv", op_span)?,
            k: require_field(k, "k", "quant_gemv", op_span)?,
            weight_enc: require_field(weight, "weight", "quant_gemv", op_span)?,
            act_enc: require_field(act, "act", "quant_gemv", op_span)?,
            out_enc: require_field(out, "out", "quant_gemv", op_span)?,
            grouped_experts: grouped.flatten(),
        })
    }

    fn parse_op_tiled_gemm(&mut self, op_span: Span) -> Result<KernelBody, ParseError> {
        let (mut m, mut n, mut k, mut weight, mut act, mut out) =
            (None, None, None, None, None, None);
        let (mut trans_a, mut trans_b, mut accumulate) = (None, None, None);
        self.parse_kv_until_rparen("tiled_gemm field", |p, f, sp| {
            match f {
                "m" => set_once(&mut m, p.cur().expect_usize("m")?, "m", sp)?,
                "n" => set_once(&mut n, p.cur().expect_usize("n")?, "n", sp)?,
                "k" => set_once(&mut k, p.cur().expect_usize("k")?, "k", sp)?,
                "weight" => set_once(&mut weight, p.expect_encoding()?, "weight", sp)?,
                "act" => set_once(&mut act, p.expect_encoding()?, "act", sp)?,
                "out" => set_once(&mut out, p.expect_encoding()?, "out", sp)?,
                "trans_a" => {
                    set_once(&mut trans_a, p.cur().expect_bool("trans_a")?, "trans_a", sp)?;
                }
                "trans_b" => {
                    set_once(&mut trans_b, p.cur().expect_bool("trans_b")?, "trans_b", sp)?;
                }
                "accumulate" => set_once(
                    &mut accumulate,
                    p.cur().expect_bool("accumulate")?,
                    "accumulate",
                    sp,
                )?,
                other => {
                    return Err(ParseError::new(
                        sp,
                        format!("unknown `tiled_gemm` field `{other}`"),
                    ));
                }
            }
            Ok(())
        })?;
        Ok(KernelBody::TiledGemm {
            m: require_field(m, "m", "tiled_gemm", op_span)?,
            n: require_field(n, "n", "tiled_gemm", op_span)?,
            k: require_field(k, "k", "tiled_gemm", op_span)?,
            weight_enc: require_field(weight, "weight", "tiled_gemm", op_span)?,
            act_enc: require_field(act, "act", "tiled_gemm", op_span)?,
            out_enc: require_field(out, "out", "tiled_gemm", op_span)?,
            trans_a: trans_a.unwrap_or(false),
            trans_b: trans_b.unwrap_or(true),
            accumulate: accumulate.unwrap_or(false),
        })
    }

    fn parse_op_swiglu_fused(&mut self, op_span: Span) -> Result<KernelBody, ParseError> {
        let (mut hidden, mut intermediate, mut weight, mut act, mut out, mut grouped) =
            (None, None, None, None, None, None);
        self.parse_kv_until_rparen("swiglu_fused field", |p, f, sp| {
            match f {
                "hidden" => set_once(&mut hidden, p.cur().expect_usize("hidden")?, "hidden", sp)?,
                "intermediate" => set_once(
                    &mut intermediate,
                    p.cur().expect_usize("intermediate")?,
                    "intermediate",
                    sp,
                )?,
                "weight" => set_once(&mut weight, p.expect_encoding()?, "weight", sp)?,
                "act" => set_once(&mut act, p.expect_encoding()?, "act", sp)?,
                "out" => set_once(&mut out, p.expect_encoding()?, "out", sp)?,
                "grouped_experts" => set_once(
                    &mut grouped,
                    p.parse_optional_usize("grouped_experts")?,
                    "grouped_experts",
                    sp,
                )?,
                other => {
                    return Err(ParseError::new(
                        sp,
                        format!("unknown `swiglu_fused` field `{other}`"),
                    ));
                }
            }
            Ok(())
        })?;
        Ok(KernelBody::SwiGluFused {
            hidden: require_field(hidden, "hidden", "swiglu_fused", op_span)?,
            intermediate: require_field(intermediate, "intermediate", "swiglu_fused", op_span)?,
            weight_enc: require_field(weight, "weight", "swiglu_fused", op_span)?,
            act_enc: require_field(act, "act", "swiglu_fused", op_span)?,
            out_enc: require_field(out, "out", "swiglu_fused", op_span)?,
            grouped_experts: grouped.flatten(),
        })
    }

    fn parse_op_attention_decode(&mut self, op_span: Span) -> Result<KernelBody, ParseError> {
        let (mut head_dim, mut q_heads, mut kv_heads, mut kv, mut split_kv, mut sink_tokens) =
            (None, None, None, None, None, None);
        let (mut sliding_window, mut softcap, mut gqa_shared, mut output_gate, mut paged) =
            (None, None, None, None, None);
        self.parse_kv_until_rparen("attention_decode field", |p, f, sp| {
            match f {
                "head_dim" => set_once(
                    &mut head_dim,
                    p.cur().expect_usize("head_dim")?,
                    "head_dim",
                    sp,
                )?,
                "q_heads" => set_once(
                    &mut q_heads,
                    p.cur().expect_usize("q_heads")?,
                    "q_heads",
                    sp,
                )?,
                "kv_heads" => set_once(
                    &mut kv_heads,
                    p.cur().expect_usize("kv_heads")?,
                    "kv_heads",
                    sp,
                )?,
                "kv" => set_once(&mut kv, p.expect_encoding()?, "kv", sp)?,
                "split_kv" => set_once(
                    &mut split_kv,
                    p.cur().expect_usize("split_kv")?,
                    "split_kv",
                    sp,
                )?,
                "sliding_window" => {
                    let v = match p.parse_optional_usize("sliding_window")? {
                        Some(0) | None => None,
                        Some(w) => Some(w),
                    };
                    set_once(&mut sliding_window, v, "sliding_window", sp)?;
                }
                "sink_tokens" => set_once(
                    &mut sink_tokens,
                    p.cur().expect_usize("sink_tokens")?,
                    "sink_tokens",
                    sp,
                )?,
                "logit_softcap" => set_once(
                    &mut softcap,
                    p.parse_optional_f32("logit_softcap")?,
                    "logit_softcap",
                    sp,
                )?,
                "gqa_group_shared" => set_once(
                    &mut gqa_shared,
                    p.cur().expect_bool("gqa_group_shared")?,
                    "gqa_group_shared",
                    sp,
                )?,
                "output_gate" => set_once(
                    &mut output_gate,
                    p.cur().expect_bool("output_gate")?,
                    "output_gate",
                    sp,
                )?,
                "paged_block_size" => set_once(
                    &mut paged,
                    p.parse_optional_usize("paged_block_size")?,
                    "paged_block_size",
                    sp,
                )?,
                other => {
                    return Err(ParseError::new(
                        sp,
                        format!("unknown `attention_decode` field `{other}`"),
                    ));
                }
            }
            Ok(())
        })?;
        Ok(KernelBody::AttentionDecode {
            head_dim: require_field(head_dim, "head_dim", "attention_decode", op_span)?,
            num_q_heads: require_field(q_heads, "q_heads", "attention_decode", op_span)?,
            num_kv_heads: require_field(kv_heads, "kv_heads", "attention_decode", op_span)?,
            kv_enc: require_field(kv, "kv", "attention_decode", op_span)?,
            split_kv: split_kv.unwrap_or(1),
            sliding_window: sliding_window.flatten(),
            sink_tokens: sink_tokens.unwrap_or(0),
            logit_softcap: softcap.flatten(),
            gqa_group_shared: gqa_shared.unwrap_or(false),
            output_gate: output_gate.unwrap_or(false),
            paged_block_size: paged.flatten(),
        })
    }

    fn parse_op_attention_prefill(&mut self, op_span: Span) -> Result<KernelBody, ParseError> {
        let (mut head_dim, mut q_heads, mut kv_heads, mut sliding_window, mut softcap) =
            (None, None, None, None, None);
        let (mut causal, mut save_lse, mut varlen, mut out_enc) = (None, None, None, None);
        self.parse_kv_until_rparen("attention_prefill field", |p, f, sp| {
            match f {
                "head_dim" => set_once(
                    &mut head_dim,
                    p.cur().expect_usize("head_dim")?,
                    "head_dim",
                    sp,
                )?,
                "q_heads" => set_once(
                    &mut q_heads,
                    p.cur().expect_usize("q_heads")?,
                    "q_heads",
                    sp,
                )?,
                "kv_heads" => set_once(
                    &mut kv_heads,
                    p.cur().expect_usize("kv_heads")?,
                    "kv_heads",
                    sp,
                )?,
                "sliding_window" => {
                    let v = match p.parse_optional_usize("sliding_window")? {
                        Some(0) | None => None,
                        Some(w) => Some(w),
                    };
                    set_once(&mut sliding_window, v, "sliding_window", sp)?;
                }
                "logit_softcap" => set_once(
                    &mut softcap,
                    p.parse_optional_f32("logit_softcap")?,
                    "logit_softcap",
                    sp,
                )?,
                "causal" => set_once(&mut causal, p.cur().expect_bool("causal")?, "causal", sp)?,
                "save_lse" => set_once(
                    &mut save_lse,
                    p.cur().expect_bool("save_lse")?,
                    "save_lse",
                    sp,
                )?,
                "varlen" => set_once(&mut varlen, p.cur().expect_bool("varlen")?, "varlen", sp)?,
                "out" | "out_enc" => set_once(&mut out_enc, p.expect_encoding()?, "out", sp)?,
                other => {
                    return Err(ParseError::new(
                        sp,
                        format!("unknown `attention_prefill` field `{other}`"),
                    ));
                }
            }
            Ok(())
        })?;
        Ok(KernelBody::AttentionPrefill {
            head_dim: require_field(head_dim, "head_dim", "attention_prefill", op_span)?,
            num_q_heads: require_field(q_heads, "q_heads", "attention_prefill", op_span)?,
            num_kv_heads: require_field(kv_heads, "kv_heads", "attention_prefill", op_span)?,
            sliding_window: sliding_window.flatten(),
            logit_softcap: softcap.flatten(),
            causal: causal.unwrap_or(true),
            save_lse: save_lse.unwrap_or(false),
            varlen: varlen.unwrap_or(false),
            out_enc,
        })
    }

    fn parse_op_attention_bwd(&mut self, op_span: Span) -> Result<KernelBody, ParseError> {
        let (mut head_dim, mut q_heads, mut kv_heads, mut causal, mut sliding_window) =
            (None, None, None, None, None);
        let (mut act, mut use_lse, mut varlen, mut out_enc) = (None, None, None, None);
        self.parse_kv_until_rparen("attention_bwd field", |p, f, sp| {
            match f {
                "head_dim" => set_once(
                    &mut head_dim,
                    p.cur().expect_usize("head_dim")?,
                    "head_dim",
                    sp,
                )?,
                "q_heads" => set_once(
                    &mut q_heads,
                    p.cur().expect_usize("q_heads")?,
                    "q_heads",
                    sp,
                )?,
                "kv_heads" => set_once(
                    &mut kv_heads,
                    p.cur().expect_usize("kv_heads")?,
                    "kv_heads",
                    sp,
                )?,
                "causal" => set_once(&mut causal, p.cur().expect_bool("causal")?, "causal", sp)?,
                "sliding_window" => set_once(
                    &mut sliding_window,
                    p.cur().expect_usize("sliding_window")?,
                    "sliding_window",
                    sp,
                )?,
                "act" => set_once(&mut act, p.expect_encoding()?, "act", sp)?,
                "use_lse" => {
                    set_once(&mut use_lse, p.cur().expect_bool("use_lse")?, "use_lse", sp)?;
                }
                "varlen" => set_once(&mut varlen, p.cur().expect_bool("varlen")?, "varlen", sp)?,
                "out" | "out_enc" => set_once(&mut out_enc, p.expect_encoding()?, "out", sp)?,
                other => {
                    return Err(ParseError::new(
                        sp,
                        format!("unknown `attention_bwd` field `{other}`"),
                    ));
                }
            }
            Ok(())
        })?;
        Ok(KernelBody::AttentionBwd {
            head_dim: require_field(head_dim, "head_dim", "attention_bwd", op_span)?,
            num_q_heads: require_field(q_heads, "q_heads", "attention_bwd", op_span)?,
            num_kv_heads: require_field(kv_heads, "kv_heads", "attention_bwd", op_span)?,
            causal: causal.unwrap_or(true),
            sliding_window,
            act_enc: act.unwrap_or(QuantEncoding::F32),
            use_lse: use_lse.unwrap_or(false),
            varlen: varlen.unwrap_or(false),
            out_enc,
        })
    }

    fn parse_op_hint4xl_gemm(&mut self, op_span: Span) -> Result<KernelBody, ParseError> {
        let (mut m, mut n, mut k, mut per_row, mut out) = (None, None, None, None, None);
        self.parse_kv_until_rparen("hint4xl_gemm field", |p, f, sp| {
            match f {
                "m" => set_once(&mut m, p.cur().expect_usize("m")?, "m", sp)?,
                "n" => set_once(&mut n, p.cur().expect_usize("n")?, "n", sp)?,
                "k" => set_once(&mut k, p.cur().expect_usize("k")?, "k", sp)?,
                "per_row" => {
                    set_once(&mut per_row, p.cur().expect_bool("per_row")?, "per_row", sp)?;
                }
                "out" => set_once(&mut out, p.expect_encoding()?, "out", sp)?,
                other => {
                    return Err(ParseError::new(
                        sp,
                        format!("unknown `hint4xl_gemm` field `{other}`"),
                    ));
                }
            }
            Ok(())
        })?;
        Ok(KernelBody::Hint4XlGemm {
            m: require_field(m, "m", "hint4xl_gemm", op_span)?,
            n: require_field(n, "n", "hint4xl_gemm", op_span)?,
            k: require_field(k, "k", "hint4xl_gemm", op_span)?,
            per_row: per_row.unwrap_or(false),
            out_enc: out.unwrap_or(QuantEncoding::Bf16),
        })
    }

    fn parse_op_hint4xl_moe(&mut self, op_span: Span) -> Result<KernelBody, ParseError> {
        let (mut hidden, mut intermediate, mut top_k, mut is_down, mut out) =
            (None, None, None, None, None);
        self.parse_kv_until_rparen("hint4xl_moe field", |p, f, sp| {
            match f {
                "hidden" => set_once(&mut hidden, p.cur().expect_usize("hidden")?, "hidden", sp)?,
                "intermediate" => set_once(
                    &mut intermediate,
                    p.cur().expect_usize("intermediate")?,
                    "intermediate",
                    sp,
                )?,
                "top_k" => set_once(&mut top_k, p.cur().expect_usize("top_k")?, "top_k", sp)?,
                "is_down" => set_once(&mut is_down, p.cur().expect_bool("is_down")?, "is_down", sp)?,
                "stage" => {
                    let (st, sspan) = p.cur().expect_ident("stage (`gate_up` or `down_combine`)")?;
                    let down = match st.as_str() {
                        "gate_up" => false,
                        "down_combine" => true,
                        other => {
                            return Err(ParseError::new(
                                sspan,
                                format!("unknown `stage` `{other}`; expected `gate_up` or `down_combine`"),
                            ));
                        }
                    };
                    set_once(&mut is_down, down, "stage", sp)?;
                }
                "out" => set_once(&mut out, p.expect_encoding()?, "out", sp)?,
                other => return Err(ParseError::new(sp, format!("unknown `hint4xl_moe` field `{other}`"))),
            }
            Ok(())
        })?;
        Ok(KernelBody::Hint4XlMoe {
            hidden: require_field(hidden, "hidden", "hint4xl_moe", op_span)?,
            intermediate: require_field(intermediate, "intermediate", "hint4xl_moe", op_span)?,
            top_k: top_k.unwrap_or(8),
            is_down: is_down.unwrap_or(false),
            out_enc: out.unwrap_or(QuantEncoding::Bf16),
        })
    }

    // ------------------------------------------------------------------------
    // Unified `intrinsic <backend>(...) { helper ...; body ...; }` Parser
    // ------------------------------------------------------------------------

    #[expect(
        clippy::too_many_lines,
        reason = "Unified parser for cuda/metal/vulkan/cpu intrinsic blocks."
    )]
    fn parse_intrinsic_block(&mut self) -> Result<(String, InlineTarget, Span), ParseError> {
        let (family, span) = self
            .cur()
            .expect_ident("intrinsic backend (`cuda`, `metal`, `vulkan`, or `cpu`)")?;
        if !matches!(family.as_str(), "cuda" | "metal" | "vulkan" | "cpu") {
            return Err(ParseError::new(
                span,
                format!(
                    "unknown intrinsic backend `{family}`; expected `cuda`, `metal`, `vulkan`, or `cpu`"
                ),
            ));
        }

        let mut arch_key: Option<String> = None;
        let mut min_sm: Option<u32> = None;
        let mut pdl_mode: Option<PdlMode> = None;
        let mut includes: Option<Vec<String>> = None;
        let mut extensions: Option<Vec<String>> = None;
        let mut target_attr: Option<String> = None;

        if self.at(&TokenKind::LParen) {
            self.cur().bump();
            let what = format!("{family} intrinsic option");
            self.parse_kv_until_rparen(&what, |p, k, kspan| {
                match (family.as_str(), k) {
                    (_, "arch") => set_once(
                        &mut arch_key,
                        p.cur().expect_string("arch key")?.0,
                        "arch",
                        kspan,
                    )?,
                    ("cuda", "min_sm") => {
                        set_once(&mut min_sm, p.cur().expect_u32("min_sm")?, "min_sm", kspan)?;
                    }
                    ("cuda", "pdl") => set_once(&mut pdl_mode, p.expect_pdl_mode()?, "pdl", kspan)?,
                    ("cuda" | "cpu", "includes") => set_once(
                        &mut includes,
                        p.cur().parse_string_list("include header")?,
                        "includes",
                        kspan,
                    )?,
                    ("vulkan", "ext" | "extensions") => set_once(
                        &mut extensions,
                        p.cur().parse_string_list("GLSL extension name")?,
                        "ext",
                        kspan,
                    )?,
                    ("cpu", "target") => set_once(
                        &mut target_attr,
                        p.cur().expect_string("CPU target attribute")?.0,
                        "target",
                        kspan,
                    )?,
                    _ => {
                        return Err(ParseError::new(
                            kspan,
                            format!("unknown `intrinsic {family}` option `{k}`"),
                        ));
                    }
                }
                Ok(())
            })?;
            self.cur().expect(&TokenKind::RParen)?;
        }

        let (helper_code, helper_line, body_code, body_line) =
            self.parse_intrinsic_body_members(span)?;
        let key = arch_key.unwrap_or_else(|| family.clone());
        let source_loc = SourceLoc {
            file: self.source_file.clone(),
            helper_line,
            body_line,
        };
        let target = match family.as_str() {
            "cuda" => {
                let (uses_pdl, canonical_mode) = match pdl_mode.unwrap_or(PdlMode::Off) {
                    PdlMode::Off => (false, None),
                    PdlMode::Auto => (true, None),
                    PdlMode::Manual => (true, Some(PdlMode::Manual)),
                };
                InlineTarget::CudaPtx {
                    min_sm: min_sm.unwrap_or(89),
                    includes: includes.unwrap_or_default(),
                    helper_code,
                    body_code,
                    uses_pdl,
                    pdl_mode: canonical_mode,
                    source_loc,
                }
            }
            "metal" => InlineTarget::MetalMsl {
                helper_code,
                body_code,
                source_loc,
            },
            "vulkan" => InlineTarget::VulkanGlsl {
                extensions: extensions.unwrap_or_default(),
                helper_code,
                body_code,
            },
            _ => InlineTarget::CpuSimd {
                target_attr,
                includes: includes.unwrap_or_default(),
                helper_code,
                body_code,
            },
        };
        Ok((key, target, span))
    }

    fn parse_intrinsic_body_members(
        &mut self,
        block_span: Span,
    ) -> Result<(String, Option<u32>, String, Option<u32>), ParseError> {
        self.cur().expect(&TokenKind::LBrace)?;
        let mut helper: Option<(String, u32)> = None;
        let mut body: Option<(String, u32)> = None;
        while !self.at(&TokenKind::RBrace) {
            let (member, mspan) = self
                .cur()
                .expect_ident("intrinsic member (`helper` or `body`)")?;
            match member.as_str() {
                "helper" | "body" => {
                    let (s, sspan) = self.cur().expect_string(&format!("{member} code string"))?;
                    self.cur().expect(&TokenKind::Semi)?;
                    let line = u32::try_from(sspan.line).unwrap_or(u32::MAX);
                    let slot = if member == "helper" {
                        &mut helper
                    } else {
                        &mut body
                    };
                    set_once(slot, (s, line), &member, mspan)?;
                }
                other => {
                    return Err(ParseError::new(
                        mspan,
                        format!("unknown intrinsic member `{other}`; expected `helper` or `body`"),
                    ));
                }
            }
        }
        self.cur().expect(&TokenKind::RBrace)?;
        let (body_code, body_line) = require_field(body, "body", "intrinsic", block_span)?;
        let (helper_code, helper_line) =
            helper.map_or((String::new(), None), |(c, l)| (c, Some(l)));
        Ok((helper_code, helper_line, body_code, Some(body_line)))
    }

    fn expect_pdl_mode(&mut self) -> Result<PdlMode, ParseError> {
        let (ident, span) = self
            .cur()
            .expect_ident("pdl mode (`manual`, `auto`, `off`, `true`, `false`)")?;
        match ident.as_str() {
            "manual" => Ok(PdlMode::Manual),
            "auto" | "true" => Ok(PdlMode::Auto),
            "off" | "false" => Ok(PdlMode::Off),
            other => Err(ParseError::new(
                span,
                format!(
                    "invalid `pdl` mode `{other}`; expected `manual`, `auto`, `off`, `true`, or `false`"
                ),
            )),
        }
    }
}
