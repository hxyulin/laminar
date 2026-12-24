//! Schedule, transform, epilogue, and tune-space parsers.

use crate::dsl::{
    BindAxis, EpilogueOp, KReductionOrder, L2Swizzle, LoadPolicy, MmaInst, OccupancyContract,
    PdlPolicy, ReduceScope, ScheduleTransform, StageCopyKind, StagingMode, TileSchedule,
    TiledGemmSwizzle, TuneBinOp, TuneConstraint, TuneExpr, TuneParam, TuneSpace, TuneUnaryOp,
    TuneValue, VectorizeProofHint, WarpSpecialize,
};

use super::{
    super::{
        ParseError, Span,
        cursor::{require_field, set_once},
        lexer::TokenKind,
    },
    Parser,
};

impl Parser {
    #[expect(
        clippy::too_many_lines,
        reason = "Parses all schedule block fields and schedule transforms."
    )]
    pub(super) fn parse_schedule_block(
        &mut self,
        pdl: PdlPolicy,
        occupancy: OccupancyContract,
    ) -> Result<(TileSchedule, bool, Span), ParseError> {
        let block_span = self.cur().expect(&TokenKind::LBrace)?;
        let (mut threads, mut rows_per_warp, mut tile, mut split_k, mut vec_bytes, mut unroll) =
            (None, None, None, None, None, None);
        let (mut load, mut stages, mut preload, mut reduce, mut mma) =
            (None, None, None, None, None);
        let (mut staging, mut k_reduce, mut l2_swizzle, mut warp_spec) = (None, None, None, None);
        let mut transforms = Vec::new();

        while !self.at(&TokenKind::RBrace) {
            let (field, fspan) = self.cur().expect_ident("schedule field or transform")?;
            if self.at(&TokenKind::LParen) {
                let tr = self.parse_schedule_transform(&field, fspan)?;
                self.cur().expect(&TokenKind::Semi)?;
                transforms.push(tr);
                continue;
            }
            self.cur().expect(&TokenKind::Colon)?;
            match field.as_str() {
                "threads" => set_once(
                    &mut threads,
                    self.cur().expect_u32("threads")?,
                    "threads",
                    fspan,
                )?,
                "rows_per_warp" => set_once(
                    &mut rows_per_warp,
                    self.cur().expect_u32("rows_per_warp")?,
                    "rows_per_warp",
                    fspan,
                )?,
                "tile" => {
                    let is_angle = self.cur().at_ident("Tile");
                    if is_angle {
                        self.cur().bump();
                    }
                    self.cur().expect(if is_angle {
                        &TokenKind::Lt
                    } else {
                        &TokenKind::LParen
                    })?;
                    let tm = self.cur().expect_u32("tile_m")?;
                    self.cur().expect(&TokenKind::Comma)?;
                    let tn = self.cur().expect_u32("tile_n")?;
                    self.cur().expect(&TokenKind::Comma)?;
                    let tk = self.cur().expect_u32("tile_k")?;
                    if self.at(&TokenKind::Comma) {
                        self.cur().bump();
                    }
                    self.cur().expect(if is_angle {
                        &TokenKind::Gt
                    } else {
                        &TokenKind::RParen
                    })?;
                    set_once(&mut tile, (tm, tn, tk), "tile", fspan)?;
                }
                "split_k" => set_once(
                    &mut split_k,
                    self.cur().expect_u32("split_k")?,
                    "split_k",
                    fspan,
                )?,
                "vec_bytes" => set_once(
                    &mut vec_bytes,
                    self.cur().expect_u32("vec_bytes")?,
                    "vec_bytes",
                    fspan,
                )?,
                "unroll" => set_once(
                    &mut unroll,
                    self.cur().expect_u32("unroll")?,
                    "unroll",
                    fspan,
                )?,
                "load" => set_once(&mut load, self.parse_load_policy()?, "load", fspan)?,
                "stages" => set_once(
                    &mut stages,
                    self.cur().expect_u32("stages")?,
                    "stages",
                    fspan,
                )?,
                "preload" => set_once(
                    &mut preload,
                    self.cur().expect_u32("preload")?,
                    "preload",
                    fspan,
                )?,
                "reduce" => set_once(&mut reduce, self.parse_reduce_scope()?, "reduce", fspan)?,
                "mma" => set_once(&mut mma, self.parse_mma_inst()?, "mma", fspan)?,
                "staging" => set_once(&mut staging, self.parse_staging_mode()?, "staging", fspan)?,
                "k_reduce" => set_once(
                    &mut k_reduce,
                    self.parse_k_reduction_order()?,
                    "k_reduce",
                    fspan,
                )?,
                "l2_swizzle" => set_once(
                    &mut l2_swizzle,
                    self.parse_l2_swizzle()?,
                    "l2_swizzle",
                    fspan,
                )?,
                "warp_spec" => set_once(
                    &mut warp_spec,
                    self.parse_warp_specialize()?,
                    "warp_spec",
                    fspan,
                )?,
                other => {
                    return Err(ParseError::new(
                        fspan,
                        format!("unknown `schedule` field `{other}`"),
                    ));
                }
            }
            if self.at(&TokenKind::Comma) {
                self.cur().bump();
            } else if !self.at(&TokenKind::RBrace) {
                break;
            }
        }
        self.cur().expect(&TokenKind::RBrace)?;

        let has_tile = tile.is_some();
        let (tile_m, tile_n, tile_k) = tile.unwrap_or((1, 1, 1));
        Ok((
            TileSchedule {
                block_threads: require_field(threads, "threads", "schedule", block_span)?,
                rows_per_warp: rows_per_warp.unwrap_or(1),
                tile_m,
                tile_n,
                tile_k,
                split_k: split_k.unwrap_or(1),
                vec_bytes: vec_bytes.unwrap_or(16),
                unroll: unroll.unwrap_or(1),
                load_policy: load.unwrap_or(LoadPolicy::CachedCa),
                stages: stages.unwrap_or(1),
                preload_stages: preload.unwrap_or(0),
                pdl,
                reduce_scope: reduce.unwrap_or(ReduceScope::Warp),
                mma: mma.unwrap_or(MmaInst::None),
                staging: staging.unwrap_or(StagingMode::Smem),
                k_reduce: k_reduce.unwrap_or(KReductionOrder::Default),
                l2_swizzle: l2_swizzle.unwrap_or(L2Swizzle::None),
                warp_spec: warp_spec.unwrap_or(WarpSpecialize::None),
                occupancy,
                transforms,
            },
            has_tile,
            block_span,
        ))
    }

    #[expect(
        clippy::too_many_lines,
        reason = "Parses all schedule transform statements (tile, stage_to, vectorize, guard_tail, unroll, bind)."
    )]
    fn parse_schedule_transform(
        &mut self,
        name: &str,
        span: Span,
    ) -> Result<ScheduleTransform, ParseError> {
        self.cur().expect(&TokenKind::LParen)?;
        let tr = match name {
            "tile" => {
                let (mut m, mut n, mut k) = (None, None, None);
                self.parse_call_args("tile", span, &["m", "n", "k"], |p, key, ksp| {
                    match key {
                        "m" => set_once(&mut m, p.cur().expect_u32("m")?, "m", ksp)?,
                        "n" => set_once(&mut n, p.cur().expect_u32("n")?, "n", ksp)?,
                        "k" => set_once(&mut k, p.cur().expect_u32("k")?, "k", ksp)?,
                        other => {
                            return Err(ParseError::new(
                                ksp,
                                format!("unknown `tile(...)` argument `{other}`"),
                            ));
                        }
                    }
                    Ok(())
                })?;
                ScheduleTransform::Tile {
                    m: require_field(m, "m", "tile", span)?,
                    n: require_field(n, "n", "tile", span)?,
                    k: require_field(k, "k", "tile", span)?,
                }
            }
            "stage_to" => {
                let (mut space, mut buf, mut copy, mut stages, mut swizzle) =
                    (None, None, None, None, None);
                self.parse_call_args(
                    "stage_to",
                    span,
                    &["space", "buf", "copy", "stages", "swizzle"],
                    |p, key, ksp| {
                        match key {
                            "space" => {
                                set_once(&mut space, p.cur().parse_mem_space()?, "space", ksp)?;
                            }
                            "buf" => set_once(
                                &mut buf,
                                p.cur().expect_ident("buffer name")?.0,
                                "buf",
                                ksp,
                            )?,
                            "copy" => set_once(&mut copy, p.parse_stage_copy_kind()?, "copy", ksp)?,
                            "stages" => {
                                set_once(
                                    &mut stages,
                                    p.cur().expect_u32("stages")?,
                                    "stages",
                                    ksp,
                                )?;
                            }
                            "swizzle" => set_once(
                                &mut swizzle,
                                p.parse_tiled_gemm_swizzle()?,
                                "swizzle",
                                ksp,
                            )?,
                            other => {
                                return Err(ParseError::new(
                                    ksp,
                                    format!("unknown `stage_to(...)` argument `{other}`"),
                                ));
                            }
                        }
                        Ok(())
                    },
                )?;
                ScheduleTransform::StageTo {
                    space: require_field(space, "space", "stage_to", span)?,
                    buf: require_field(buf, "buf", "stage_to", span)?,
                    copy: copy.unwrap_or(StageCopyKind::Sync),
                    stages: stages.unwrap_or(1),
                    swizzle: swizzle.unwrap_or(TiledGemmSwizzle::None),
                }
            }
            "vectorize" => {
                let (mut buf, mut width, mut proof) = (None, None, None);
                self.parse_call_args(
                    "vectorize",
                    span,
                    &["buf", "width", "proof"],
                    |p, key, ksp| {
                        match key {
                            "buf" => set_once(
                                &mut buf,
                                p.cur().expect_ident("buffer name")?.0,
                                "buf",
                                ksp,
                            )?,
                            "width" => {
                                set_once(&mut width, p.cur().expect_u8("width")?, "width", ksp)?;
                            }
                            "proof" => {
                                set_once(
                                    &mut proof,
                                    p.parse_vectorize_proof_hint()?,
                                    "proof",
                                    ksp,
                                )?;
                            }
                            other => {
                                return Err(ParseError::new(
                                    ksp,
                                    format!("unknown `vectorize(...)` argument `{other}`"),
                                ));
                            }
                        }
                        Ok(())
                    },
                )?;
                ScheduleTransform::Vectorize {
                    buf: require_field(buf, "buf", "vectorize", span)?,
                    width: require_field(width, "width", "vectorize", span)?,
                    proof: proof.unwrap_or(VectorizeProofHint::Unaligned),
                }
            }
            "guard_tail" => {
                let (mut mma_label, mut cond_var) = (None, None);
                self.parse_call_args(
                    "guard_tail",
                    span,
                    &["mma_label", "cond_var"],
                    |p, key, ksp| {
                        let (val, _) = p.cur().expect_ident(key)?;
                        match key {
                            "mma_label" => set_once(&mut mma_label, val, "mma_label", ksp)?,
                            "cond_var" => set_once(&mut cond_var, val, "cond_var", ksp)?,
                            other => {
                                return Err(ParseError::new(
                                    ksp,
                                    format!("unknown `guard_tail(...)` argument `{other}`"),
                                ));
                            }
                        }
                        Ok(())
                    },
                )?;
                ScheduleTransform::GuardTail {
                    mma_label: require_field(mma_label, "mma_label", "guard_tail", span)?,
                    cond_var: require_field(cond_var, "cond_var", "guard_tail", span)?,
                }
            }
            "unroll" => {
                let (mut loop_var, mut factor) = (None, None);
                self.parse_call_args("unroll", span, &["loop_var", "factor"], |p, key, ksp| {
                    match key {
                        "loop_var" => set_once(
                            &mut loop_var,
                            p.cur().expect_ident("loop_var")?.0,
                            "loop_var",
                            ksp,
                        )?,
                        "factor" => {
                            set_once(&mut factor, p.cur().expect_u32("factor")?, "factor", ksp)?;
                        }
                        other => {
                            return Err(ParseError::new(
                                ksp,
                                format!("unknown `unroll(...)` argument `{other}`"),
                            ));
                        }
                    }
                    Ok(())
                })?;
                ScheduleTransform::Unroll {
                    loop_var: require_field(loop_var, "loop_var", "unroll", span)?,
                    factor: require_field(factor, "factor", "unroll", span)?,
                }
            }
            "bind" => {
                let (mut axis, mut dim) = (None, None);
                self.parse_call_args("bind", span, &["axis", "dim"], |p, key, ksp| {
                    match key {
                        "axis" => {
                            set_once(&mut axis, p.cur().expect_ident("axis")?.0, "axis", ksp)?;
                        }
                        "dim" => set_once(&mut dim, p.parse_bind_axis()?, "dim", ksp)?,
                        other => {
                            return Err(ParseError::new(
                                ksp,
                                format!("unknown `bind(...)` argument `{other}`"),
                            ));
                        }
                    }
                    Ok(())
                })?;
                ScheduleTransform::Bind {
                    axis: require_field(axis, "axis", "bind", span)?,
                    dim: require_field(dim, "dim", "bind", span)?,
                }
            }
            other => {
                return Err(ParseError::new(
                    span,
                    format!(
                        "unknown schedule transform `{other}`; expected `tile`, `stage_to`, `vectorize`, `guard_tail`, `unroll`, or `bind`"
                    ),
                ));
            }
        };
        self.cur().expect(&TokenKind::RParen)?;
        Ok(tr)
    }

    fn parse_stage_copy_kind(&mut self) -> Result<StageCopyKind, ParseError> {
        let (ident, span) = self.cur().expect_ident("stage copy kind")?;
        match ident.as_str() {
            "sync" => Ok(StageCopyKind::Sync),
            "cp_async" => Ok(StageCopyKind::CpAsync),
            "tma_bulk" => Ok(StageCopyKind::TmaBulk),
            other => Err(ParseError::new(
                span,
                format!("unknown copy kind `{other}`; expected `sync`, `cp_async`, or `tma_bulk`"),
            )),
        }
    }

    pub(super) fn parse_tiled_gemm_swizzle(&mut self) -> Result<TiledGemmSwizzle, ParseError> {
        let (ident, span) = self.cur().expect_ident("swizzle mode")?;
        match ident.as_str() {
            "none" => Ok(TiledGemmSwizzle::None),
            "xor_128b" => Ok(TiledGemmSwizzle::Xor128B),
            "pad_16b" => Ok(TiledGemmSwizzle::Pad16B),
            "l2_raster" => Ok(TiledGemmSwizzle::L2Raster),
            other => Err(ParseError::new(
                span,
                format!(
                    "unknown swizzle `{other}`; expected `none`, `xor_128b`, `pad_16b`, or `l2_raster`"
                ),
            )),
        }
    }

    fn parse_vectorize_proof_hint(&mut self) -> Result<VectorizeProofHint, ParseError> {
        let (ident, span) = self.cur().expect_ident("vectorize proof hint")?;
        match ident.as_str() {
            "static_multiple" => {
                self.cur().expect(&TokenKind::LParen)?;
                let align = self.cur().expect_usize("alignment")?;
                self.cur().expect(&TokenKind::RParen)?;
                Ok(VectorizeProofHint::StaticMultiple(align))
            }
            "runtime_guarded" => {
                self.cur().expect(&TokenKind::LParen)?;
                let alignment = self.cur().expect_usize("alignment")?;
                self.cur().expect(&TokenKind::Comma)?;
                let (guard_expr, _) = self.cur().expect_ident("guard expression")?;
                self.cur().expect(&TokenKind::RParen)?;
                Ok(VectorizeProofHint::RuntimeGuarded {
                    alignment,
                    guard_expr,
                })
            }
            "unaligned" => Ok(VectorizeProofHint::Unaligned),
            other => Err(ParseError::new(
                span,
                format!(
                    "unknown vectorize proof `{other}`; expected `static_multiple(N)`, `runtime_guarded(N, guard)`, or `unaligned`"
                ),
            )),
        }
    }

    fn parse_bind_axis(&mut self) -> Result<BindAxis, ParseError> {
        let (ident, span) = self.cur().expect_ident("bind axis")?;
        match ident.as_str() {
            "block_x" => Ok(BindAxis::BlockX),
            "block_y" => Ok(BindAxis::BlockY),
            "block_z" => Ok(BindAxis::BlockZ),
            "thread_x" => Ok(BindAxis::ThreadX),
            "thread_y" => Ok(BindAxis::ThreadY),
            "thread_z" => Ok(BindAxis::ThreadZ),
            "warp" => Ok(BindAxis::Warp),
            "lane" => Ok(BindAxis::Lane),
            other => Err(ParseError::new(
                span,
                format!("unknown bind axis `{other}`"),
            )),
        }
    }

    fn parse_staging_mode(&mut self) -> Result<StagingMode, ParseError> {
        let (ident, span) = self.cur().expect_ident("staging mode")?;
        match ident.as_str() {
            "smem" => Ok(StagingMode::Smem),
            "register_direct" => Ok(StagingMode::RegisterDirect),
            other => Err(ParseError::new(
                span,
                format!("unknown staging mode `{other}`; expected `smem` or `register_direct`"),
            )),
        }
    }

    fn parse_k_reduction_order(&mut self) -> Result<KReductionOrder, ParseError> {
        let (ident, span) = self.cur().expect_ident("k_reduce mode")?;
        match ident.as_str() {
            "default" => Ok(KReductionOrder::Default),
            "row_invariant_tree" => Ok(KReductionOrder::RowInvariantTree),
            other => Err(ParseError::new(
                span,
                format!(
                    "unknown k_reduce mode `{other}`; expected `default` or `row_invariant_tree`"
                ),
            )),
        }
    }

    fn parse_l2_swizzle(&mut self) -> Result<L2Swizzle, ParseError> {
        let (ident, span) = self.cur().expect_ident("l2_swizzle")?;
        match ident.as_str() {
            "none" => Ok(L2Swizzle::None),
            "row_group" => {
                self.cur().expect(&TokenKind::LParen)?;
                let group_m = self.cur().expect_u32("group_m")?;
                self.cur().expect(&TokenKind::RParen)?;
                Ok(L2Swizzle::RowGroup { group_m })
            }
            "col_group" => {
                self.cur().expect(&TokenKind::LParen)?;
                let group_n = self.cur().expect_u32("group_n")?;
                self.cur().expect(&TokenKind::RParen)?;
                Ok(L2Swizzle::ColGroup { group_n })
            }
            other => Err(ParseError::new(
                span,
                format!(
                    "unknown l2_swizzle `{other}`; expected `none`, `row_group(N)`, or `col_group(N)`"
                ),
            )),
        }
    }

    fn parse_warp_specialize(&mut self) -> Result<WarpSpecialize, ParseError> {
        let (ident, span) = self.cur().expect_ident("warp_spec")?;
        match ident.as_str() {
            "none" => Ok(WarpSpecialize::None),
            "producer_consumer" => {
                self.cur().expect(&TokenKind::LParen)?;
                let producer_warps = self.cur().expect_u32("producer_warps")?;
                self.cur().expect(&TokenKind::Comma)?;
                let consumer_warps = self.cur().expect_u32("consumer_warps")?;
                self.cur().expect(&TokenKind::RParen)?;
                Ok(WarpSpecialize::ProducerConsumer {
                    producer_warps,
                    consumer_warps,
                })
            }
            other => Err(ParseError::new(
                span,
                format!(
                    "unknown warp_spec `{other}`; expected `none` or `producer_consumer(P, C)`"
                ),
            )),
        }
    }

    fn parse_load_policy(&mut self) -> Result<LoadPolicy, ParseError> {
        let (ident, span) = self.cur().expect_ident("load policy")?;
        match ident.as_str() {
            "cached_ca" => Ok(LoadPolicy::CachedCa),
            "streaming_cs" => Ok(LoadPolicy::StreamingCs),
            "evict_first_l2" => Ok(LoadPolicy::EvictFirstL2),
            "cp_async" => Ok(LoadPolicy::CpAsync),
            "tma_bulk" => Ok(LoadPolicy::TmaBulk),
            other => Err(ParseError::new(
                span,
                format!("unknown load policy `{other}`"),
            )),
        }
    }

    fn parse_reduce_scope(&mut self) -> Result<ReduceScope, ParseError> {
        let (ident, span) = self.cur().expect_ident("reduce scope")?;
        match ident.as_str() {
            "warp" => Ok(ReduceScope::Warp),
            "block" => Ok(ReduceScope::Block),
            "cluster" => {
                self.cur().expect(&TokenKind::LParen)?;
                let size = self.cur().expect_u8("cluster size")?;
                self.cur().expect(&TokenKind::RParen)?;
                Ok(ReduceScope::Cluster { size })
            }
            other => Err(ParseError::new(
                span,
                format!(
                    "unknown reduce scope `{other}`; expected `warp`, `block`, or `cluster(N)`"
                ),
            )),
        }
    }

    fn parse_mma_inst(&mut self) -> Result<MmaInst, ParseError> {
        let (ident, span) = self.cur().expect_ident("mma instruction")?;
        match ident.as_str() {
            "none" => Ok(MmaInst::None),
            "cuda_m16n8k8_f16" => Ok(MmaInst::CudaM16n8k8F16),
            "cuda_m16n8k8_f16_accum" => Ok(MmaInst::CudaM16n8k8F16Accum),
            "cuda_m8n8k16_int8" => Ok(MmaInst::CudaM8n8k16Int8),
            "cuda_m16n8k16_bf16" => Ok(MmaInst::CudaM16n8k16Bf16),
            "cuda_m16n8k16_f16" => Ok(MmaInst::CudaM16n8k16F16),
            "cuda_m16n8k16_f16_accum" => Ok(MmaInst::CudaM16n8k16F16Accum),
            "cuda_m16n8k32_int8" => Ok(MmaInst::CudaM16n8k32Int8),
            "cuda_m16n8k32_fp8_f16_accum" => Ok(MmaInst::CudaM16n8k32Fp8F16Accum),
            "cuda_wgmma_sm90" => Ok(MmaInst::CudaWgmmaSm90),
            "cuda_mxf4nvf4_sm120" => Ok(MmaInst::CudaMxf4Nvf4Sm120),
            "cuda_mxf8_sm120" => Ok(MmaInst::CudaMxf8Sm120),
            "metal_simdgroup_8x8" => Ok(MmaInst::MetalSimdgroup8x8),
            "vulkan_coopmat_16x16" => Ok(MmaInst::VulkanCoopMat16x16),
            "cpu_avx2_fma_16x4" => Ok(MmaInst::CpuAvx2Fma16x4),
            "cpu_avx2_vnni_16x6" => Ok(MmaInst::CpuAvx2Vnni16x6),
            "cpu_avx2_vnni_8x12" => Ok(MmaInst::CpuAvx2Vnni8x12),
            "cpu_avx512_fma_32x6" => Ok(MmaInst::CpuAvx512Fma32x6),
            "cpu_neon_fma_8x4" => Ok(MmaInst::CpuNeonFma8x4),
            other => Err(ParseError::new(
                span,
                format!("unknown mma instruction `{other}`"),
            )),
        }
    }

    pub(super) fn parse_epilogue_block(&mut self) -> Result<Vec<EpilogueOp>, ParseError> {
        self.cur().expect(&TokenKind::LBrace)?;
        let mut ops = Vec::new();
        while !self.at(&TokenKind::RBrace) {
            let (name, span) = self.cur().expect_ident("epilogue op")?;
            self.cur().expect(&TokenKind::LParen)?;
            let op = match name.as_str() {
                "scale_outer" => EpilogueOp::ScaleOuter,
                "add_residual" => EpilogueOp::AddResidual,
                "bias_add" => EpilogueOp::BiasAdd,
                "silu" => EpilogueOp::Silu,
                "silu_mul_gate" => EpilogueOp::SiluMulGate,
                "gelu" => EpilogueOp::Gelu,
                "relu2" => EpilogueOp::Relu2,
                "weighted_scatter_add" => EpilogueOp::WeightedScatterAdd,
                "split_k_atomic_add" => EpilogueOp::SplitKAtomicAdd,
                "quantize_out" => EpilogueOp::QuantizeOut(self.expect_encoding()?),
                "clamp" => {
                    let (mut min, mut max) = (None, None);
                    self.parse_kv_until_rparen("clamp bound (`min` or `max`)", |p, k, ksp| {
                        match k {
                            "min" => set_once(&mut min, p.cur().expect_f32("min")?, "min", ksp)?,
                            "max" => set_once(&mut max, p.cur().expect_f32("max")?, "max", ksp)?,
                            other => {
                                return Err(ParseError::new(
                                    ksp,
                                    format!("unknown `clamp` argument `{other}`; expected `min` or `max`"),
                                ));
                            }
                        }
                        Ok(())
                    })?;
                    EpilogueOp::Clamp {
                        min: require_field(min, "min", "clamp", span)?,
                        max: require_field(max, "max", "clamp", span)?,
                    }
                }
                other => {
                    return Err(ParseError::new(
                        span,
                        format!("unknown epilogue op `{other}`"),
                    ));
                }
            };
            self.cur().expect(&TokenKind::RParen)?;
            self.cur().expect(&TokenKind::Semi)?;
            ops.push(op);
        }
        self.cur().expect(&TokenKind::RBrace)?;
        Ok(ops)
    }

    pub(super) fn parse_tune_block(&mut self) -> Result<TuneSpace, ParseError> {
        self.cur().expect(&TokenKind::LBrace)?;
        let mut params = Vec::new();
        let mut constraints = Vec::new();
        while !self.at(&TokenKind::RBrace) {
            let (ident, _) = self.cur().expect_ident("tune parameter name or `where`")?;
            if ident == "where" {
                let expr = self.parse_tune_bin_expr(1)?;
                self.cur().expect(&TokenKind::Semi)?;
                constraints.push(TuneConstraint::new(expr));
            } else {
                self.cur().expect_keyword("in")?;
                self.cur().expect(&TokenKind::LBracket)?;
                let mut values = Vec::new();
                while !self.at(&TokenKind::RBracket) {
                    values.push(self.parse_tune_value()?);
                    if self.at(&TokenKind::Comma) {
                        self.cur().bump();
                    } else {
                        break;
                    }
                }
                self.cur().expect(&TokenKind::RBracket)?;
                let default = if self.cur().at_ident("default") {
                    self.cur().bump();
                    Some(self.parse_tune_value()?)
                } else {
                    None
                };
                self.cur().expect(&TokenKind::Semi)?;
                params.push(TuneParam {
                    name: ident,
                    values,
                    default,
                });
            }
        }
        self.cur().expect(&TokenKind::RBrace)?;
        Ok(TuneSpace {
            params,
            constraints,
        })
    }

    fn parse_tune_value(&mut self) -> Result<TuneValue, ParseError> {
        if self.at(&TokenKind::Minus) {
            self.cur().bump();
            let (n, span) = self.cur().expect_u64("negative integer tune value")?;
            let signed = i64::try_from(n).map_err(|_| {
                ParseError::new(span, format!("tune integer literal `-{n}` overflows i64"))
            })?;
            return Ok(TuneValue::Int(-signed));
        }
        let tok = self.peek().clone();
        match tok.kind {
            TokenKind::Int(n) => {
                self.cur().bump();
                let signed = i64::try_from(n).map_err(|_| {
                    ParseError::new(
                        tok.span,
                        format!("tune integer literal `{n}` overflows i64"),
                    )
                })?;
                Ok(TuneValue::Int(signed))
            }
            TokenKind::Ident(s) => {
                self.cur().bump();
                Ok(match s.as_str() {
                    "true" => TuneValue::Bool(true),
                    "false" => TuneValue::Bool(false),
                    _ => TuneValue::Ident(s),
                })
            }
            _ => Err(ParseError::new(
                tok.span,
                format!(
                    "expected tune value (integer, bool, or identifier), found {}",
                    tok.kind.describe()
                ),
            )),
        }
    }

    /// Precedence-climbing tune constraint parser (`1=||`, `2=&&`, `3=cmp`, `4=+-`, `5=*/%`).
    fn parse_tune_bin_expr(&mut self, min_prec: u8) -> Result<TuneExpr, ParseError> {
        let mut lhs = self.parse_tune_unary()?;
        loop {
            let (op, prec) = match self.peek().kind {
                TokenKind::OrOr => (TuneBinOp::Or, 1),
                TokenKind::AndAnd => (TuneBinOp::And, 2),
                TokenKind::EqEq => (TuneBinOp::Eq, 3),
                TokenKind::BangEq => (TuneBinOp::Ne, 3),
                TokenKind::Lt => (TuneBinOp::Lt, 3),
                TokenKind::Le => (TuneBinOp::Le, 3),
                TokenKind::Gt => (TuneBinOp::Gt, 3),
                TokenKind::Ge => (TuneBinOp::Ge, 3),
                TokenKind::Plus => (TuneBinOp::Add, 4),
                TokenKind::Minus => (TuneBinOp::Sub, 4),
                TokenKind::Star => (TuneBinOp::Mul, 5),
                TokenKind::Slash => (TuneBinOp::Div, 5),
                TokenKind::Percent => (TuneBinOp::Mod, 5),
                _ => break,
            };
            if prec < min_prec {
                break;
            }
            self.cur().bump();
            let rhs = self.parse_tune_bin_expr(prec + 1)?;
            lhs = TuneExpr::binary(op, lhs, rhs);
        }
        Ok(lhs)
    }

    fn parse_tune_unary(&mut self) -> Result<TuneExpr, ParseError> {
        if self.at(&TokenKind::Bang) {
            self.cur().bump();
            return Ok(TuneExpr::unary(TuneUnaryOp::Not, self.parse_tune_unary()?));
        }
        if self.at(&TokenKind::Minus) {
            self.cur().bump();
            return Ok(TuneExpr::unary(TuneUnaryOp::Neg, self.parse_tune_unary()?));
        }
        let tok = self.peek().clone();
        match tok.kind {
            TokenKind::LParen => {
                self.cur().bump();
                let inner = self.parse_tune_bin_expr(1)?;
                self.cur().expect(&TokenKind::RParen)?;
                Ok(inner)
            }
            TokenKind::Int(n) => {
                self.cur().bump();
                let signed = i64::try_from(n).map_err(|_| {
                    ParseError::new(
                        tok.span,
                        format!("tune integer literal `{n}` overflows i64"),
                    )
                })?;
                Ok(TuneExpr::lit(TuneValue::Int(signed)))
            }
            TokenKind::Ident(s) => {
                self.cur().bump();
                match s.as_str() {
                    "true" => Ok(TuneExpr::lit(TuneValue::Bool(true))),
                    "false" => Ok(TuneExpr::lit(TuneValue::Bool(false))),
                    "target" if self.at(&TokenKind::Dot) => {
                        self.cur().bump();
                        Ok(TuneExpr::target_prop(
                            self.cur().expect_ident("target hardware property")?.0,
                        ))
                    }
                    _ => Ok(TuneExpr::param(s)),
                }
            }
            _ => Err(ParseError::new(
                tok.span,
                format!(
                    "expected tune constraint expression, found {}",
                    tok.kind.describe()
                ),
            )),
        }
    }
}
