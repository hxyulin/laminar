//! Composable descriptor parsers (`contract`, `tiled_gemm`, `scan`, `*_desc`).

use std::collections::BTreeSet;

use crate::dsl::{
    AbsVqVariant, AttentionBatchMode, AttentionMaskKind, AttentionOp, AttentionSpec,
    ContractGeometry, ContractSpec, DflashOp, DflashSpec, MoeActivation, MoeBatchMode, MoeOp,
    MoeRouterMode, MoeSpec, MoeWeightEnc, OutputFusion, OutputGateKind, PosEncKind, QkNormKind,
    QuantEncoding, ScanExecMode, ScanKind, ScanSpec, TiledGemmSpec, UtilityOp, UtilitySpec,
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
        clippy::similar_names,
        clippy::too_many_lines,
        reason = "Contract geometry fields (in_ch/out_ch, in_h/in_w, kernel_h/kernel_w) mirror DSL syntax."
    )]
    pub(super) fn parse_contract_block(
        &mut self,
        scalar_params: &BTreeSet<String>,
    ) -> Result<ContractSpec, ParseError> {
        let (geom_kw, geom_span) = self.cur().expect_ident(
            "contract geometry (`dense_gemv`, `grouped_moe_gate_up`, `grouped_moe_down_combine`, `tiled_gemm`, or `conv2d`)",
        )?;
        self.cur().expect(&TokenKind::LParen)?;

        let (mut m, mut n, mut k, mut hidden, mut intermediate, mut top_k) =
            (None, None, None, None, None, None);
        let (mut in_ch, mut out_ch, mut in_h, mut in_w, mut kernel_h, mut kernel_w) =
            (None, None, None, None, None, None);
        let (mut stride, mut pad, mut packed_weights) = (None, None, None);
        let (mut weight_enc, mut act_enc, mut out_enc, mut round_expert, mut absvq_variant) =
            (None, None, None, None, None);

        self.parse_kv_until_rparen("contract parameter name", |p, f, sp| {
            match f {
                "m" => set_once(&mut m, p.cur().expect_usize("m")?, "m", sp)?,
                "n" => set_once(&mut n, p.cur().expect_usize("n")?, "n", sp)?,
                "k" => set_once(&mut k, p.cur().expect_usize("k")?, "k", sp)?,
                "hidden" => set_once(&mut hidden, p.cur().expect_usize("hidden")?, "hidden", sp)?,
                "intermediate" => set_once(&mut intermediate, p.cur().expect_usize("intermediate")?, "intermediate", sp)?,
                "top_k" => set_once(&mut top_k, p.cur().expect_usize("top_k")?, "top_k", sp)?,
                "in_ch" => set_once(&mut in_ch, p.cur().expect_usize("in_ch")?, "in_ch", sp)?,
                "out_ch" => set_once(&mut out_ch, p.cur().expect_usize("out_ch")?, "out_ch", sp)?,
                "in_h" => set_once(&mut in_h, p.cur().expect_usize("in_h")?, "in_h", sp)?,
                "in_w" => set_once(&mut in_w, p.cur().expect_usize("in_w")?, "in_w", sp)?,
                "kernel_h" => set_once(&mut kernel_h, p.cur().expect_usize("kernel_h")?, "kernel_h", sp)?,
                "kernel_w" => set_once(&mut kernel_w, p.cur().expect_usize("kernel_w")?, "kernel_w", sp)?,
                "stride" => set_once(&mut stride, p.cur().expect_usize("stride")?, "stride", sp)?,
                "pad" => set_once(&mut pad, p.cur().expect_usize("pad")?, "pad", sp)?,
                "packed_weights" => set_once(&mut packed_weights, p.cur().expect_bool("packed_weights")?, "packed_weights", sp)?,
                "variant" => {
                    let (vkw, vspan) = p.cur().expect_ident("AbsVQ variant (`absvq_4d256`, `absvq_8d16`, or `absvq_256`)")?;
                    let parsed = AbsVqVariant::from_keyword(&vkw).ok_or_else(|| {
                        ParseError::new(
                            vspan,
                            format!("unknown AbsVQ variant `{vkw}`; expected `absvq_4d256`, `absvq_8d16`, or `absvq_256`"),
                        )
                    })?;
                    set_once(&mut absvq_variant, parsed, "variant", sp)?;
                }
                "weight" => set_once(&mut weight_enc, p.expect_encoding()?, "weight", sp)?,
                "act" => set_once(&mut act_enc, p.expect_encoding()?, "act", sp)?,
                "out" => set_once(&mut out_enc, p.expect_encoding()?, "out", sp)?,
                "round_expert" => set_once(&mut round_expert, p.expect_encoding()?, "round_expert", sp)?,
                other => return Err(ParseError::new(sp, format!("unknown `contract {geom_kw}` parameter `{other}`"))),
            }
            Ok(())
        })?;
        self.cur().expect(&TokenKind::RParen)?;

        let c = format!("contract {geom_kw}");
        let geometry = match geom_kw.as_str() {
            "dense_gemv" => ContractGeometry::DenseGemv {
                m: require_field(m, "m", &c, geom_span)?,
                k: require_field(k, "k", &c, geom_span)?,
            },
            "grouped_moe_gate_up" => ContractGeometry::GroupedMoeGateUp {
                hidden: require_field(hidden, "hidden", &c, geom_span)?,
                intermediate: require_field(intermediate, "intermediate", &c, geom_span)?,
                top_k: require_field(top_k, "top_k", &c, geom_span)?,
            },
            "grouped_moe_down_combine" => ContractGeometry::GroupedMoeDownCombine {
                hidden: require_field(hidden, "hidden", &c, geom_span)?,
                intermediate: require_field(intermediate, "intermediate", &c, geom_span)?,
                top_k: require_field(top_k, "top_k", &c, geom_span)?,
            },
            "grouped_moe_absvq_w1" => ContractGeometry::GroupedMoeAbsVqW1 {
                hidden: require_field(hidden, "hidden", &c, geom_span)?,
                intermediate: require_field(intermediate, "intermediate", &c, geom_span)?,
                top_k: require_field(top_k, "top_k", &c, geom_span)?,
                variant: require_field(absvq_variant, "variant", &c, geom_span)?,
            },
            "grouped_moe_absvq_w2_combine" => ContractGeometry::GroupedMoeAbsVqW2Combine {
                hidden: require_field(hidden, "hidden", &c, geom_span)?,
                intermediate: require_field(intermediate, "intermediate", &c, geom_span)?,
                top_k: require_field(top_k, "top_k", &c, geom_span)?,
                variant: require_field(absvq_variant, "variant", &c, geom_span)?,
            },
            "tiled_gemm" => ContractGeometry::TiledGemm {
                m: require_field(m, "m", &c, geom_span)?,
                n: require_field(n, "n", &c, geom_span)?,
                k: require_field(k, "k", &c, geom_span)?,
            },
            "conv2d" => ContractGeometry::Conv2d {
                in_ch: require_field(in_ch, "in_ch", &c, geom_span)?,
                out_ch: require_field(out_ch, "out_ch", &c, geom_span)?,
                in_h: require_field(in_h, "in_h", &c, geom_span)?,
                in_w: require_field(in_w, "in_w", &c, geom_span)?,
                kernel_h: require_field(kernel_h, "kernel_h", &c, geom_span)?,
                kernel_w: require_field(kernel_w, "kernel_w", &c, geom_span)?,
                stride: stride.unwrap_or(1),
                pad: pad.unwrap_or(0),
                packed_weights: packed_weights.unwrap_or(false),
            },
            other => {
                return Err(ParseError::new(
                    geom_span,
                    format!("unknown contract geometry `{other}`"),
                ));
            }
        };

        let weight_enc = match geometry {
            ContractGeometry::GroupedMoeAbsVqW1 { variant, .. }
            | ContractGeometry::GroupedMoeAbsVqW2Combine { variant, .. } => {
                weight_enc.unwrap_or_else(|| variant.payload_encoding())
            }
            _ => require_field(weight_enc, "weight", "contract", geom_span)?,
        };
        let epilogue = self.parse_optional_epilogue_block(
            "contract",
            &["acc", "outer_scale", "gate", "up", "routed"],
            scalar_params,
        )?;
        Ok(ContractSpec {
            geometry,
            weight_enc,
            act_enc: act_enc.unwrap_or(QuantEncoding::Bf16),
            out_enc: out_enc.unwrap_or(QuantEncoding::Bf16),
            round_expert,
            extra_params: Vec::new(),
            epilogue,
        })
    }

    #[expect(
        clippy::too_many_lines,
        reason = "Parses all tiled_gemm descriptor fields and optional epilogue block."
    )]
    pub(super) fn parse_tiled_gemm_block(
        &mut self,
        scalar_params: &BTreeSet<String>,
    ) -> Result<TiledGemmSpec, ParseError> {
        let block_span = self.peek().span;
        self.cur().expect(&TokenKind::LParen)?;

        let (mut m, mut n, mut k, mut bm, mut bn, mut bk) = (None, None, None, None, None, None);
        let (mut weight_enc, mut act_enc, mut out_enc, mut stages, mut swizzle, mut output_fusion) =
            (None, None, None, None, None, None);
        let (mut trans_a, mut trans_b, mut accumulate, mut interleaved_scales) =
            (None, None, None, None);
        let (mut scalar_outer_scale, mut u32_dims, mut strided_io) = (None, None, None);

        self.parse_kv_until_rparen("tiled_gemm parameter name", |p, f, sp| {
            match f {
                "m" => set_once(&mut m, p.cur().expect_usize("m")?, "m", sp)?,
                "n" => set_once(&mut n, p.cur().expect_usize("n")?, "n", sp)?,
                "k" => set_once(&mut k, p.cur().expect_usize("k")?, "k", sp)?,
                "tile" => {
                    p.cur().expect(&TokenKind::LParen)?;
                    let t_m = p.cur().expect_u32("tile.bm")?;
                    p.cur().expect(&TokenKind::Comma)?;
                    let t_n = p.cur().expect_u32("tile.bn")?;
                    p.cur().expect(&TokenKind::Comma)?;
                    let t_k = p.cur().expect_u32("tile.bk")?;
                    if p.at(&TokenKind::Comma) {
                        p.cur().bump();
                    }
                    p.cur().expect(&TokenKind::RParen)?;
                    set_once(&mut bm, t_m, "bm", sp)?;
                    set_once(&mut bn, t_n, "bn", sp)?;
                    set_once(&mut bk, t_k, "bk", sp)?;
                }
                "bm" => set_once(&mut bm, p.cur().expect_u32("bm")?, "bm", sp)?,
                "bn" => set_once(&mut bn, p.cur().expect_u32("bn")?, "bn", sp)?,
                "bk" => set_once(&mut bk, p.cur().expect_u32("bk")?, "bk", sp)?,
                "weight" => set_once(&mut weight_enc, p.expect_encoding()?, "weight", sp)?,
                "act" => set_once(&mut act_enc, p.expect_encoding()?, "act", sp)?,
                "out" => set_once(&mut out_enc, p.expect_encoding()?, "out", sp)?,
                "stages" => set_once(&mut stages, p.cur().expect_u32("stages")?, "stages", sp)?,
                "swizzle" => set_once(&mut swizzle, p.parse_tiled_gemm_swizzle()?, "swizzle", sp)?,
                "fusion" | "output_fusion" => {
                    let (fu, fu_sp) = p.cur().expect_ident("output_fusion mode")?;
                    let parsed = match fu.as_str() {
                        "single" => OutputFusion::Single,
                        "dual_swiglu" => OutputFusion::DualSwiGlu,
                        "multi_concat" => OutputFusion::MultiConcat,
                        "lm_head" => OutputFusion::LmHead,
                        other => {
                            return Err(ParseError::new(
                                fu_sp,
                                format!("unknown output_fusion `{other}`"),
                            ));
                        }
                    };
                    set_once(&mut output_fusion, parsed, "fusion", sp)?;
                }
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
                "interleaved_scales" => set_once(
                    &mut interleaved_scales,
                    p.cur().expect_bool("interleaved_scales")?,
                    "interleaved_scales",
                    sp,
                )?,
                "scalar_outer_scale" => set_once(
                    &mut scalar_outer_scale,
                    p.cur().expect_bool("scalar_outer_scale")?,
                    "scalar_outer_scale",
                    sp,
                )?,
                "u32_dims" => set_once(
                    &mut u32_dims,
                    p.cur().expect_bool("u32_dims")?,
                    "u32_dims",
                    sp,
                )?,
                "strided_io" => set_once(
                    &mut strided_io,
                    p.cur().expect_bool("strided_io")?,
                    "strided_io",
                    sp,
                )?,
                other => {
                    return Err(ParseError::new(
                        sp,
                        format!("unknown `tiled_gemm` parameter `{other}`"),
                    ));
                }
            }
            Ok(())
        })?;
        self.cur().expect(&TokenKind::RParen)?;

        let epilogue = self.parse_optional_epilogue_block(
            "tiled_gemm",
            &["acc", "outer_scale"],
            scalar_params,
        )?;
        Ok(TiledGemmSpec {
            m: require_field(m, "m", "tiled_gemm", block_span)?,
            n: require_field(n, "n", "tiled_gemm", block_span)?,
            k: require_field(k, "k", "tiled_gemm", block_span)?,
            bm: bm.unwrap_or(64),
            bn: bn.unwrap_or(64),
            bk: bk.unwrap_or(32),
            weight_enc: require_field(weight_enc, "weight", "tiled_gemm", block_span)?,
            act_enc: act_enc.unwrap_or(QuantEncoding::Bf16),
            out_enc: out_enc.unwrap_or(QuantEncoding::Bf16),
            stages: stages.unwrap_or(2),
            swizzle: swizzle.unwrap_or_default(),
            output_fusion: output_fusion.unwrap_or_default(),
            trans_a: trans_a.unwrap_or(false),
            trans_b: trans_b.unwrap_or(true),
            accumulate: accumulate.unwrap_or(false),
            interleaved_scales: interleaved_scales.unwrap_or(false),
            scalar_outer_scale: scalar_outer_scale.unwrap_or(false),
            u32_dims: u32_dims.unwrap_or(false),
            strided_io: strided_io.unwrap_or(false),
            extra_params: Vec::new(),
            epilogue,
        })
    }

    fn parse_batch_axis_opt(&mut self) -> Result<bool, ParseError> {
        if !self.at(&TokenKind::LParen) {
            return Ok(true);
        }
        self.cur().bump();
        let (axis, aspan) = self.cur().expect_ident("batch axis (`y` or `x`)")?;
        self.cur().expect(&TokenKind::RParen)?;
        match axis.as_str() {
            "y" => Ok(true),
            "x" => Ok(false),
            other => Err(ParseError::new(
                aspan,
                format!("expected `x` or `y`, found `{other}`"),
            )),
        }
    }

    #[expect(
        clippy::too_many_lines,
        reason = "Parses all scan descriptor kinds, execution modes, buffer bindings, and epilogue."
    )]
    pub(super) fn parse_scan_block(
        &mut self,
        scalar_params: &BTreeSet<String>,
    ) -> Result<ScanSpec, ParseError> {
        let (kind_kw, kind_span) = self
            .cur()
            .expect_ident("scan kind (`causal_conv1d`, `linear_recurrence`, or `delta_rule`)")?;
        let kind = match kind_kw.as_str() {
            "causal_conv1d" => ScanKind::CausalConv1d,
            "linear_recurrence" => ScanKind::LinearRecurrence,
            "delta_rule" => ScanKind::DeltaRule,
            other => {
                return Err(ParseError::new(
                    kind_span,
                    format!(
                        "unknown scan kind `{other}`; expected `causal_conv1d`, `linear_recurrence`, or `delta_rule`"
                    ),
                ));
            }
        };
        self.cur().expect(&TokenKind::LParen)?;

        let (mut mode, mut kernel_size, mut dilation, mut state_enc, mut householder_rank) =
            (None, None, None, None, None);
        let (mut nominal_channels, mut nominal_rows) = (None, None);
        let (mut input_buf, mut weight_buf, mut decay_buf, mut state_buf, mut output_buf) =
            (None, None, None, None, None);
        let (mut hist_buf, mut ptrs_buf, mut slot_ids_buf, mut branch_parent_buf) =
            (None, None, None, None);
        let (mut channels_param, mut rows_param, mut batch_param, mut window_param) =
            (None, None, None, None);
        let (mut input_stride_param, mut save_snapshots_param) = (None, None);

        self.parse_kv_until_rparen("scan parameter name", |p, f, sp| {
            match f {
                "mode" => {
                    let (mkw, mspan) = p.cur().expect_ident("scan mode")?;
                    let parsed = match mkw.as_str() {
                        "sequential" => ScanExecMode::Sequential,
                        "parallel" => {
                            let rows_per_block = if p.at(&TokenKind::LParen) {
                                p.cur().bump();
                                let v = p.cur().expect_u32("rows_per_block")?;
                                p.cur().expect(&TokenKind::RParen)?;
                                v
                            } else {
                                32
                            };
                            ScanExecMode::Parallel { rows_per_block }
                        }
                        "update_state" => ScanExecMode::UpdateStateOnly,
                        "verify_history" => ScanExecMode::VerifyHistory,
                        "batch_indirect" => ScanExecMode::BatchIndirect {
                            batch_on_y: p.parse_batch_axis_opt()?,
                        },
                        "batch_verify_indirect" => ScanExecMode::BatchVerifyIndirect {
                            batch_on_y: p.parse_batch_axis_opt()?,
                        },
                        "in_place_snapshots" => ScanExecMode::InPlaceSnapshots,
                        "verify_record" => ScanExecMode::VerifyRecord,
                        "commit_replay" => ScanExecMode::CommitReplay,
                        "commit_replay_batch" => ScanExecMode::CommitReplayBatch,
                        "commit_replay_multi_slot" => ScanExecMode::CommitReplayMultiSlot,
                        other => {
                            return Err(ParseError::new(
                                mspan,
                                format!("unknown scan mode `{other}`"),
                            ));
                        }
                    };
                    set_once(&mut mode, parsed, "mode", sp)?;
                }
                "kernel_size" => set_once(
                    &mut kernel_size,
                    p.cur().expect_usize("kernel_size")?,
                    "kernel_size",
                    sp,
                )?,
                "dilation" => set_once(
                    &mut dilation,
                    p.cur().expect_usize("dilation")?,
                    "dilation",
                    sp,
                )?,
                "state_enc" => set_once(&mut state_enc, p.expect_encoding()?, "state_enc", sp)?,
                "householder_rank" => set_once(
                    &mut householder_rank,
                    p.cur().expect_u32("householder_rank")?,
                    "householder_rank",
                    sp,
                )?,
                "nominal_channels" => set_once(
                    &mut nominal_channels,
                    p.cur().expect_usize("nominal_channels")?,
                    "nominal_channels",
                    sp,
                )?,
                "nominal_rows" => set_once(
                    &mut nominal_rows,
                    p.cur().expect_usize("nominal_rows")?,
                    "nominal_rows",
                    sp,
                )?,
                "input" => set_once(
                    &mut input_buf,
                    p.cur().expect_ident("input")?.0,
                    "input",
                    sp,
                )?,
                "weight" => set_once(
                    &mut weight_buf,
                    p.cur().expect_ident("weight")?.0,
                    "weight",
                    sp,
                )?,
                "decay" => set_once(
                    &mut decay_buf,
                    p.cur().expect_ident("decay")?.0,
                    "decay",
                    sp,
                )?,
                "state" => set_once(
                    &mut state_buf,
                    p.cur().expect_ident("state")?.0,
                    "state",
                    sp,
                )?,
                "output" => set_once(
                    &mut output_buf,
                    p.cur().expect_ident("output")?.0,
                    "output",
                    sp,
                )?,
                "hist" => set_once(&mut hist_buf, p.cur().expect_ident("hist")?.0, "hist", sp)?,
                "ptrs" => set_once(&mut ptrs_buf, p.cur().expect_ident("ptrs")?.0, "ptrs", sp)?,
                "slot_ids" => set_once(
                    &mut slot_ids_buf,
                    p.cur().expect_ident("slot_ids")?.0,
                    "slot_ids",
                    sp,
                )?,
                "branch_parent" => set_once(
                    &mut branch_parent_buf,
                    p.cur().expect_ident("branch_parent")?.0,
                    "branch_parent",
                    sp,
                )?,
                "channels" => set_once(
                    &mut channels_param,
                    p.cur().expect_ident("channels")?.0,
                    "channels",
                    sp,
                )?,
                "rows" => set_once(&mut rows_param, p.cur().expect_ident("rows")?.0, "rows", sp)?,
                "batch" => set_once(
                    &mut batch_param,
                    p.cur().expect_ident("batch")?.0,
                    "batch",
                    sp,
                )?,
                "window" => set_once(
                    &mut window_param,
                    p.cur().expect_ident("window")?.0,
                    "window",
                    sp,
                )?,
                "input_stride" => set_once(
                    &mut input_stride_param,
                    p.cur().expect_ident("input_stride")?.0,
                    "input_stride",
                    sp,
                )?,
                "save_snapshots" => set_once(
                    &mut save_snapshots_param,
                    p.cur().expect_ident("save_snapshots")?.0,
                    "save_snapshots",
                    sp,
                )?,
                other => {
                    return Err(ParseError::new(
                        sp,
                        format!("unknown `scan {kind_kw}` parameter `{other}`"),
                    ));
                }
            }
            Ok(())
        })?;
        self.cur().expect(&TokenKind::RParen)?;

        let epilogue = self.parse_optional_epilogue_block("scan", &["acc"], scalar_params)?;
        Ok(ScanSpec {
            params: Vec::new(),
            kind,
            mode: mode.unwrap_or_default(),
            kernel_size: kernel_size.unwrap_or(if kind == ScanKind::CausalConv1d { 4 } else { 1 }),
            dilation: dilation.unwrap_or(1),
            state_enc: state_enc.unwrap_or(QuantEncoding::F32),
            householder_rank: householder_rank.unwrap_or(1),
            nominal_channels: nominal_channels.unwrap_or(2048),
            nominal_rows: nominal_rows.unwrap_or(1),
            input_buf: require_field(input_buf, "input", "scan", kind_span)?,
            weight_buf,
            decay_buf,
            state_buf,
            output_buf,
            hist_buf,
            ptrs_buf,
            slot_ids_buf,
            branch_parent_buf,
            channels_param: require_field(channels_param, "channels", "scan", kind_span)?,
            rows_param,
            batch_param,
            window_param,
            input_stride_param,
            save_snapshots_param,
            epilogue,
        })
    }

    #[expect(
        clippy::too_many_lines,
        reason = "Parses all attention_desc fields and enums."
    )]
    pub(super) fn parse_attention_desc_block(
        &mut self,
        block_span: Span,
    ) -> Result<AttentionSpec, ParseError> {
        self.cur().expect(&TokenKind::LParen)?;
        let (mut op, mut kv_enc, mut pos_enc, mut mask, mut qk_norm, mut output_gate) =
            (None, None, None, None, None, None);
        let (mut batch_mode, mut head_dim, mut num_q_heads, mut num_kv_heads, mut num_splits) =
            (None, None, None, None, None);

        self.parse_kv_until_rparen("attention_desc parameter name", |p, f, sp| {
            match f {
                "op" => {
                    let (kw, ksp) = p.cur().expect_ident("attention_desc op")?;
                    let parsed = match kw.as_str() {
                        "qk_norm_kv_append" => AttentionOp::QkNormKvAppend,
                        "gqa_attn" => AttentionOp::GqaAttn,
                        "gqa_splitk" => AttentionOp::GqaSplitk,
                        "splitk_reduce" => AttentionOp::SplitkReduce,
                        "dsa_kv_append" => AttentionOp::DsaKvAppend,
                        "mqa_attn" => AttentionOp::MqaAttn,
                        "dflash_qk_norm_kv_append" => AttentionOp::DflashQkNormKvAppend,
                        "dflash_block_attn" => AttentionOp::DflashBlockAttn,
                        "dsa_indexer_scores" => AttentionOp::DsaIndexerScores,
                        "dsa_idx_k_norm_append" => AttentionOp::DsaIdxKNormAppend,
                        "dsa_indexer_topk" => AttentionOp::DsaIndexerTopk,
                        "gqa_attn_sink" => AttentionOp::GqaAttnSink,
                        "rope_interleaved_partial" => AttentionOp::RopeInterleavedPartial,
                        "sparse_kv_attn_sink" => AttentionOp::SparseKvAttnSink,
                        "indexer_score" => AttentionOp::IndexerScore,
                        other => {
                            return Err(ParseError::new(
                                ksp,
                                format!("unknown attention_desc op `{other}`"),
                            ));
                        }
                    };
                    set_once(&mut op, parsed, "op", sp)?;
                }
                "kv_enc" => set_once(&mut kv_enc, p.expect_encoding()?, "kv_enc", sp)?,
                "pos_enc" => {
                    let (kw, ksp) = p.cur().expect_ident("pos_enc")?;
                    let parsed = match kw.as_str() {
                        "none" => PosEncKind::None,
                        "rope_half_split" => PosEncKind::RopeHalfSplit,
                        "rope_interleaved" => PosEncKind::RopeInterleaved,
                        other => {
                            return Err(ParseError::new(ksp, format!("unknown pos_enc `{other}`")));
                        }
                    };
                    set_once(&mut pos_enc, parsed, "pos_enc", sp)?;
                }
                "mask" => {
                    let (kw, ksp) = p.cur().expect_ident("mask")?;
                    let parsed = match kw.as_str() {
                        "causal" => AttentionMaskKind::Causal,
                        "sliding_window" => AttentionMaskKind::SlidingWindow,
                        "sparse_topk" => AttentionMaskKind::SparseTopK,
                        other => {
                            return Err(ParseError::new(ksp, format!("unknown mask `{other}`")));
                        }
                    };
                    set_once(&mut mask, parsed, "mask", sp)?;
                }
                "qk_norm" => {
                    let (kw, ksp) = p.cur().expect_ident("qk_norm")?;
                    let parsed = match kw.as_str() {
                        "none" => QkNormKind::None,
                        "weightless" => QkNormKind::Weightless,
                        "standard" => QkNormKind::Standard,
                        "one_plus_w" => QkNormKind::OnePlusW,
                        other => {
                            return Err(ParseError::new(ksp, format!("unknown qk_norm `{other}`")));
                        }
                    };
                    set_once(&mut qk_norm, parsed, "qk_norm", sp)?;
                }
                "output_gate" => {
                    let (kw, ksp) = p.cur().expect_ident("output_gate")?;
                    let parsed = match kw.as_str() {
                        "none" => OutputGateKind::None,
                        "sigmoid_gate" => OutputGateKind::SigmoidGate,
                        other => {
                            return Err(ParseError::new(
                                ksp,
                                format!("unknown output_gate `{other}`"),
                            ));
                        }
                    };
                    set_once(&mut output_gate, parsed, "output_gate", sp)?;
                }
                "batch_mode" => {
                    let (kw, ksp) = p.cur().expect_ident("batch_mode")?;
                    let parsed = match kw.as_str() {
                        "single_slot" => AttentionBatchMode::SingleSlot,
                        "batched_indirect" => AttentionBatchMode::BatchedIndirect,
                        other => {
                            return Err(ParseError::new(
                                ksp,
                                format!("unknown batch_mode `{other}`"),
                            ));
                        }
                    };
                    set_once(&mut batch_mode, parsed, "batch_mode", sp)?;
                }
                "head_dim" => set_once(
                    &mut head_dim,
                    p.cur().expect_usize("head_dim")?,
                    "head_dim",
                    sp,
                )?,
                "num_q_heads" => set_once(
                    &mut num_q_heads,
                    p.cur().expect_usize("num_q_heads")?,
                    "num_q_heads",
                    sp,
                )?,
                "num_kv_heads" => set_once(
                    &mut num_kv_heads,
                    p.cur().expect_usize("num_kv_heads")?,
                    "num_kv_heads",
                    sp,
                )?,
                "num_splits" => set_once(
                    &mut num_splits,
                    p.cur().expect_usize("num_splits")?,
                    "num_splits",
                    sp,
                )?,
                other => {
                    return Err(ParseError::new(
                        sp,
                        format!("unknown `attention_desc` parameter `{other}`"),
                    ));
                }
            }
            Ok(())
        })?;
        self.cur().expect(&TokenKind::RParen)?;
        self.cur().expect(&TokenKind::Semi)?;

        Ok(AttentionSpec {
            op: require_field(op, "op", "attention_desc", block_span)?,
            kv_enc: kv_enc.unwrap_or(QuantEncoding::Bf16),
            pos_enc: pos_enc.unwrap_or_default(),
            mask: mask.unwrap_or_default(),
            qk_norm: qk_norm.unwrap_or_default(),
            output_gate: output_gate.unwrap_or_default(),
            batch_mode: batch_mode.unwrap_or_default(),
            head_dim: head_dim.unwrap_or(128),
            num_q_heads: num_q_heads.unwrap_or(32),
            num_kv_heads: num_kv_heads.unwrap_or(2),
            num_splits: num_splits.unwrap_or(1),
            params: Vec::new(),
        })
    }

    pub(super) fn parse_dflash_desc_block(
        &mut self,
        block_span: Span,
    ) -> Result<DflashSpec, ParseError> {
        self.cur().expect(&TokenKind::LParen)?;
        let (mut op, mut act_enc, mut logits_enc, mut num_taps, mut max_top_k) =
            (None, None, None, None, None);

        self.parse_kv_until_rparen("dflash_desc parameter name", |p, f, sp| {
            match f {
                "op" => {
                    let (kw, ksp) = p.cur().expect_ident("dflash_desc op")?;
                    let parsed = match kw.as_str() {
                        "conv_apply" => DflashOp::ConvApply,
                        "topk_vocab" => DflashOp::TopkVocab,
                        "selector_score" => DflashOp::SelectorScore,
                        "pack_taps" => DflashOp::PackTaps,
                        "sample_topkp_verify" => DflashOp::SampleTopkpVerify,
                        other => {
                            return Err(ParseError::new(
                                ksp,
                                format!("unknown dflash_desc op `{other}`"),
                            ));
                        }
                    };
                    set_once(&mut op, parsed, "op", sp)?;
                }
                "act_enc" => set_once(&mut act_enc, p.expect_encoding()?, "act_enc", sp)?,
                "logits_enc" => set_once(&mut logits_enc, p.expect_encoding()?, "logits_enc", sp)?,
                "num_taps" => set_once(
                    &mut num_taps,
                    p.cur().expect_usize("num_taps")?,
                    "num_taps",
                    sp,
                )?,
                "max_top_k" => set_once(
                    &mut max_top_k,
                    p.cur().expect_usize("max_top_k")?,
                    "max_top_k",
                    sp,
                )?,
                other => {
                    return Err(ParseError::new(
                        sp,
                        format!("unknown `dflash_desc` parameter `{other}`"),
                    ));
                }
            }
            Ok(())
        })?;
        self.cur().expect(&TokenKind::RParen)?;
        self.cur().expect(&TokenKind::Semi)?;

        Ok(DflashSpec {
            op: require_field(op, "op", "dflash_desc", block_span)?,
            act_enc: act_enc.unwrap_or(QuantEncoding::Bf16),
            logits_enc: logits_enc.unwrap_or(QuantEncoding::F32),
            num_taps: num_taps.unwrap_or(5),
            max_top_k: max_top_k.unwrap_or(16),
            params: Vec::new(),
        })
    }

    pub(super) fn parse_utility_desc_block(
        &mut self,
        block_span: Span,
    ) -> Result<UtilitySpec, ParseError> {
        self.cur().expect(&TokenKind::LParen)?;
        let (mut op, mut in_enc, mut out_enc) = (None, None, None);

        self.parse_kv_until_rparen("utility_desc parameter name", |p, f, sp| {
            match f {
                "op" => {
                    let (kw, ksp) = p.cur().expect_ident("utility_desc op")?;
                    let parsed = parse_utility_op(&kw, ksp)?;
                    set_once(&mut op, parsed, "op", sp)?;
                }
                "in_enc" => set_once(&mut in_enc, p.expect_encoding()?, "in_enc", sp)?,
                "out_enc" => set_once(&mut out_enc, p.expect_encoding()?, "out_enc", sp)?,
                other => {
                    return Err(ParseError::new(
                        sp,
                        format!("unknown `utility_desc` parameter `{other}`"),
                    ));
                }
            }
            Ok(())
        })?;
        self.cur().expect(&TokenKind::RParen)?;
        self.cur().expect(&TokenKind::Semi)?;

        let op_val = require_field(op, "op", "utility_desc", block_span)?;
        let (default_in, default_out) = op_val.default_encodings();
        Ok(UtilitySpec {
            op: op_val,
            in_enc: in_enc.unwrap_or(default_in),
            out_enc: out_enc.unwrap_or(default_out),
            params: Vec::new(),
        })
    }

    #[expect(
        clippy::too_many_lines,
        reason = "Parses all moe_desc op, weight encoding, router mode, activation, and shape fields."
    )]
    pub(super) fn parse_moe_desc_block(&mut self, block_span: Span) -> Result<MoeSpec, ParseError> {
        self.cur().expect(&TokenKind::LParen)?;
        let (mut op, mut weight_enc, mut router_mode, mut activation, mut act_enc, mut out_enc) =
            (None, None, None, None, None, None);
        let (mut num_experts, mut top_k, mut hidden_dim, mut intermediate_dim, mut batch_mode) =
            (None, None, None, None, None);

        self.parse_kv_until_rparen("moe_desc parameter name", |p, f, sp| {
            match f {
                "op" => {
                    let (kw, ksp) = p.cur().expect_ident("moe_desc op")?;
                    let parsed = match kw.as_str() {
                        "router_topk" => MoeOp::RouterTopK,
                        "expert_w1_act" => MoeOp::ExpertW1Act,
                        "expert_gate_up" => MoeOp::ExpertGateUp,
                        "expert_down_combine" => MoeOp::ExpertDownCombine,
                        "expert_group" => MoeOp::ExpertGroup,
                        "expert_csr_group" => MoeOp::ExpertCsrGroup,
                        other => {
                            return Err(ParseError::new(
                                ksp,
                                format!("unknown moe_desc op `{other}`"),
                            ));
                        }
                    };
                    set_once(&mut op, parsed, "op", sp)?;
                }
                "weight" | "weight_enc" => {
                    let (kw, ksp) = p.cur().expect_ident("moe_desc weight")?;
                    let parsed = match kw.as_str() {
                        "bf16" => MoeWeightEnc::Bf16,
                        "fp8_e4m3" => MoeWeightEnc::Fp8E4m3,
                        "fp8_b128" => MoeWeightEnc::Fp8B128,
                        "mxfp8" => MoeWeightEnc::Mxfp8,
                        "mxfp4" => MoeWeightEnc::Mxfp4,
                        "nvfp4" => MoeWeightEnc::Nvfp4,
                        "nvfp4_pe" => MoeWeightEnc::Nvfp4Pe,
                        "int8" => MoeWeightEnc::Int8,
                        "absvq_8d256" => MoeWeightEnc::AbsVq8d256,
                        "absvq_4096" => MoeWeightEnc::AbsVq4096,
                        "absvq_4d256" => MoeWeightEnc::AbsVq4d256,
                        "absvq_8d16" => MoeWeightEnc::AbsVq8d16,
                        "qtip_v2_k3" => MoeWeightEnc::QtipV2K3,
                        "qtip_v2_k4" => MoeWeightEnc::QtipV2K4,
                        "qtip_v2_k5" => MoeWeightEnc::QtipV2K5,
                        "qtip_v2_k6" => MoeWeightEnc::QtipV2K6,
                        "qtip_v2_k7" => MoeWeightEnc::QtipV2K7,
                        "t16_k2" => MoeWeightEnc::T16K2,
                        "t16_k3" => MoeWeightEnc::T16K3,
                        "t16_k4" => MoeWeightEnc::T16K4,
                        "t16_k5" => MoeWeightEnc::T16K5,
                        "t16_k6" => MoeWeightEnc::T16K6,
                        "t16_k7" => MoeWeightEnc::T16K7,
                        "t16_k8" => MoeWeightEnc::T16K8,
                        other => {
                            return Err(ParseError::new(
                                ksp,
                                format!("unknown moe_desc weight encoding `{other}`"),
                            ));
                        }
                    };
                    set_once(&mut weight_enc, parsed, "weight", sp)?;
                }
                "router" | "router_mode" => {
                    let (kw, ksp) = p.cur().expect_ident("moe_desc router")?;
                    let parsed = match kw.as_str() {
                        "sigmoid_bias" => MoeRouterMode::SigmoidBias,
                        "softmax" => MoeRouterMode::Softmax,
                        "softmax_256" => MoeRouterMode::Softmax256,
                        "group_topk" => MoeRouterMode::GroupTopk,
                        other => {
                            return Err(ParseError::new(
                                ksp,
                                format!("unknown moe_desc router `{other}`"),
                            ));
                        }
                    };
                    set_once(&mut router_mode, parsed, "router", sp)?;
                }
                "activation" => {
                    let (kw, ksp) = p.cur().expect_ident("moe_desc activation")?;
                    let parsed = match kw.as_str() {
                        "none" => MoeActivation::None,
                        "swiglu" => MoeActivation::SwiGlu,
                        "clamped_swiglu" => MoeActivation::ClampedSwiGlu,
                        "clamped_relu2" => MoeActivation::ClampedRelu2,
                        "relu2" => MoeActivation::Relu2,
                        other => {
                            return Err(ParseError::new(
                                ksp,
                                format!("unknown moe_desc activation `{other}`"),
                            ));
                        }
                    };
                    set_once(&mut activation, parsed, "activation", sp)?;
                }
                "act" | "act_enc" => set_once(&mut act_enc, p.expect_encoding()?, "act_enc", sp)?,
                "out" | "out_enc" => set_once(&mut out_enc, p.expect_encoding()?, "out_enc", sp)?,
                "num_experts" => set_once(
                    &mut num_experts,
                    p.cur().expect_usize("num_experts")?,
                    "num_experts",
                    sp,
                )?,
                "top_k" => set_once(&mut top_k, p.cur().expect_usize("top_k")?, "top_k", sp)?,
                "hidden_dim" => set_once(
                    &mut hidden_dim,
                    p.cur().expect_usize("hidden_dim")?,
                    "hidden_dim",
                    sp,
                )?,
                "intermediate_dim" => set_once(
                    &mut intermediate_dim,
                    p.cur().expect_usize("intermediate_dim")?,
                    "intermediate_dim",
                    sp,
                )?,
                "batch_mode" => {
                    let (kw, ksp) = p.cur().expect_ident("moe_desc batch_mode")?;
                    let parsed = match kw.as_str() {
                        "token_parallel" => MoeBatchMode::TokenParallel,
                        "grouped" => MoeBatchMode::Grouped,
                        "csr" => MoeBatchMode::Csr,
                        other => {
                            return Err(ParseError::new(
                                ksp,
                                format!("unknown moe_desc batch_mode `{other}`"),
                            ));
                        }
                    };
                    set_once(&mut batch_mode, parsed, "batch_mode", sp)?;
                }
                other => {
                    return Err(ParseError::new(
                        sp,
                        format!("unknown `moe_desc` parameter `{other}`"),
                    ));
                }
            }
            Ok(())
        })?;
        self.cur().expect(&TokenKind::RParen)?;
        self.cur().expect(&TokenKind::Semi)?;

        Ok(MoeSpec {
            op: require_field(op, "op", "moe_desc", block_span)?,
            weight_enc: weight_enc.unwrap_or_default(),
            router_mode: router_mode.unwrap_or_default(),
            activation: activation.unwrap_or_default(),
            act_enc: act_enc.unwrap_or(QuantEncoding::Bf16),
            out_enc: out_enc.unwrap_or(QuantEncoding::Bf16),
            num_experts: num_experts.unwrap_or(512),
            top_k: top_k.unwrap_or(10),
            hidden_dim: hidden_dim.unwrap_or(768),
            intermediate_dim: intermediate_dim.unwrap_or(4096),
            batch_mode: batch_mode.unwrap_or_default(),
            params: Vec::new(),
        })
    }
}

fn parse_utility_op(kw: &str, sp: Span) -> Result<UtilityOp, ParseError> {
    Ok(match kw {
        "embed_quant" => UtilityOp::EmbedQuant,
        "argmax" => UtilityOp::Argmax,
        "quant_act_nvfp4" => UtilityOp::QuantActNvfp4,
        "quant_act_fp8_e4m3" => UtilityOp::QuantActFp8E4m3,
        "quant_act_int8" => UtilityOp::QuantActInt8,
        "embed_wide_init" => UtilityOp::EmbedWideInit,
        "gemv_fp8" => UtilityOp::GemvFp8,
        "linear_int8_dp4a" => UtilityOp::LinearInt8Dp4a,
        "mamba2_conv1d_silu" => UtilityOp::Mamba2Conv1dSilu,
        "mamba2_ssd_scan" => UtilityOp::Mamba2SsdScan,
        "mamba_rmsnorm_gated" => UtilityOp::MambaRmsnormGated,
        "attn_res_mix" => UtilityOp::AttnResMix,
        "mhc_mix" => UtilityOp::MhcMix,
        "conv1d_short" => UtilityOp::Conv1dShort,
        "delta_rule_step" => UtilityOp::DeltaRuleStep,
        "mhc_sinkhorn" => UtilityOp::MhcSinkhorn,
        "mhc_pre" => UtilityOp::MhcPre,
        "mhc_post" => UtilityOp::MhcPost,
        "gated_stream_inject" => UtilityOp::GatedStreamInject,
        "gemm_fp8_b32_ue8m0" => UtilityOp::GemmFp8B32Ue8m0,
        "topk_f32_i32" => UtilityOp::TopkF32I32,
        "quant_pack_nvfp4_b16" => UtilityOp::QuantPackNvfp4B16,
        "gemv_int8_rowwise_f32" => UtilityOp::GemvInt8RowwiseF32,
        "quant_nvfp4_to_absvq4d256" => UtilityOp::QuantNvfp4ToAbsvq4d256,
        "quant_nvfp4_to_absvq4096" => UtilityOp::QuantNvfp4ToAbsvq4096,
        "quant_nvfp4_to_absvq8d256" => UtilityOp::QuantNvfp4ToAbsvq8d256,
        "quant_nvfp4_to_absvq8d16" => UtilityOp::QuantNvfp4ToAbsvq8d16,
        "ldlq_dequant_fwht256_nvfp4" => UtilityOp::LdlqDequantFwht256Nvfp4,
        "ldlq_chunk_absvq4d256" => UtilityOp::LdlqChunkAbsvq4d256,
        "ldlq_chunk_absvq4096" => UtilityOp::LdlqChunkAbsvq4096,
        "ldlq_chunk_absvq8d256" => UtilityOp::LdlqChunkAbsvq8d256,
        "ldlq_chunk_absvq8d16" => UtilityOp::LdlqChunkAbsvq8d16,
        "ldlq_chunk_qtip_v2_k3" => UtilityOp::LdlqChunkQtipV2K3,
        "ldlq_chunk_qtip_v2_k4" => UtilityOp::LdlqChunkQtipV2K4,
        "ldlq_chunk_qtip_v2_k5" => UtilityOp::LdlqChunkQtipV2K5,
        "ldlq_chunk_qtip_v2_k6" => UtilityOp::LdlqChunkQtipV2K6,
        "ldlq_chunk_qtip_v2_k7" => UtilityOp::LdlqChunkQtipV2K7,
        "ldlq_chunk_t16_k2" => UtilityOp::LdlqChunkT16K2,
        "ldlq_chunk_t16_k3" => UtilityOp::LdlqChunkT16K3,
        "ldlq_chunk_t16_k4" => UtilityOp::LdlqChunkT16K4,
        "ldlq_chunk_t16_k5" => UtilityOp::LdlqChunkT16K5,
        "ldlq_chunk_t16_k6" => UtilityOp::LdlqChunkT16K6,
        "ldlq_chunk_t16_k7" => UtilityOp::LdlqChunkT16K7,
        "ldlq_chunk_t16_k8" => UtilityOp::LdlqChunkT16K8,
        "ldlq_chunk_t16_s12_k2" => UtilityOp::LdlqChunkT16S12K2,
        "ldlq_chunk_t16_s12_k3" => UtilityOp::LdlqChunkT16S12K3,
        "ldlq_chunk_t16_s12_k4" => UtilityOp::LdlqChunkT16S12K4,
        "ldlq_batched_chol256_f32" => UtilityOp::LdlqBatchedChol256F32,
        "ldlq_t16_gain_stats" => UtilityOp::LdlqT16GainStats,
        "ldlq_cross_chunk_gemm_f32" => UtilityOp::LdlqCrossChunkGemmF32,
        "fwht256_bf16_to_f32" => UtilityOp::Fwht256Bf16ToF32,
        "fwht256_bf16" => UtilityOp::Fwht256Bf16,
        other => {
            return Err(ParseError::new(
                sp,
                format!("unknown utility_desc op `{other}`"),
            ));
        }
    })
}
