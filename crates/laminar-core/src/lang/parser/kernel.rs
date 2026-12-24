//! Kernel item parser, structured `op` declarations, and unified `intrinsic` backend blocks.

use std::collections::{BTreeMap, BTreeSet};

use crate::dsl::{
    AttentionSpec, BlockKernel, BlockStmt, ContractSpec, CustomKernelOp, DflashSpec, EpilogueOp,
    InlineTarget, KernelAbi, KernelBody, KernelProgram, LaunchGeometry, MoeSpec, PdlMode,
    PdlPolicy, ReduceScope, ScalarDomain, ScalarKernelSpec, ScalarStmt, ScanSpec, SharedAlloc,
    SourceLoc, TileSchedule, TiledGemmSpec, TuneSpace, UtilitySpec,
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
        let mut structured: Option<StructuredBody> = None;
        let mut block_schedule: Option<(LaunchGeometry, PdlPolicy)> = None;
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
                "kernel member (`block`, `map`, `reduce_rows`, `contract`, `tiled_gemm`, `scan`, `*_desc`, `grid`, `smem`, `uses`, `schedule`, `epilogue`, `tune`, or `intrinsic`)",
            )?;
            match kw.as_str() {
                "block" => {
                    let tile_params =
                        collect_tile_params(&raw_order, &args, &scalar_params, kernel_span)?;
                    let abi = KernelAbi::from_tile_params(&tile_params);
                    let (shared_allocs, body) = block_parser::parse_block_body_from_tokens_with_v2(
                        &self.tokens,
                        &mut self.pos,
                        &abi,
                        &self.v2_registry,
                    )?;
                    set_structured(
                        &mut structured,
                        StructuredBody::Block(abi, shared_allocs, body),
                        kw_span,
                    )?;
                }
                "map" => {
                    let (dom, stmts) = scalar_parser::parse_scalar_map_block_with_v2(
                        &self.tokens,
                        &mut self.pos,
                        &self.v2_registry,
                    )?;
                    set_structured(&mut structured, StructuredBody::Scalar(dom, stmts), kw_span)?;
                }
                "reduce_rows" => {
                    let (dom, stmts) = scalar_parser::parse_scalar_reduce_rows_block_with_v2(
                        &self.tokens,
                        &mut self.pos,
                        &self.v2_registry,
                    )?;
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
                        block_parser::parse_block_schedule_from_tokens_with_v2(
                            &self.tokens,
                            &mut self.pos,
                            &mut launch,
                            &mut pdl,
                            &self.v2_registry,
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
            if !targets.is_empty() || !uses_preludes.is_empty() {
                return Err(ParseError::new(
                    kernel_span,
                    format!(
                        "kernel `{name}` cannot combine `{}` with `uses` or `intrinsic` blocks",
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
        let body = if has_custom {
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
                fallback_op: None,
                doc: attrs.op_doc.unwrap_or_default(),
            })
        } else {
            return Err(ParseError::new(
                kernel_span,
                format!(
                    "kernel `{name}` must define a structured descriptor, `block`/`map`/`reduce_rows`, or `intrinsic` target block(s)"
                ),
            ));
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
