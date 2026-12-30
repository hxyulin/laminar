//! Expression, literal, and intrinsic call parsers for `BlockIr`.

pub(super) mod events;

use crate::dsl::block_ir::{
    AlignProof, BlockBinaryOp, BlockBuiltin, BlockExpr, BlockQuantAccess, BlockReduceOp, BlockType,
    BlockUnaryOp, CodecConvertOp, QuantDecodeMode, ScalarType, VecLoadStore,
};

use super::{
    super::{ParseError, Span, lexer::TokenKind},
    BlockParser, BufferBinding, TokenCursor, infer_default_access_scope, parse_scalar_type_opt,
    parse_vector_type_opt,
};

impl BlockParser<'_> {
    pub(super) fn parse_expr(&mut self) -> Result<BlockExpr, ParseError> {
        if let Some(parse) = self.v2_registry.block_exprs {
            let syntax = parse(&self.cur.tokens[*self.cur.pos..])?;
            return self.resolve_expression(syntax);
        }
        self.parse_bin_expr(1)
    }

    /// Precedence-climbing binary expression parser (levels 1=`||` .. 9=`*`/`/`/`%`).
    fn parse_bin_expr(&mut self, min_prec: u8) -> Result<BlockExpr, ParseError> {
        let mut lhs = if min_prec <= 3
            && let Some(pred) = self.try_parse_target_or_dtype_predicate()?
        {
            pred
        } else {
            self.parse_unary()?
        };

        while let Some((op, prec, tok_count)) = Self::binary_operator(&self.cur) {
            if prec < min_prec {
                break;
            }
            for _ in 0..tok_count {
                self.cur.bump();
            }
            let rhs = self.parse_bin_expr(prec + 1)?;
            lhs = lhs.bin(op, rhs);
        }
        Ok(lhs)
    }

    fn binary_operator(cur: &TokenCursor<'_>) -> Option<(BlockBinaryOp, u8, usize)> {
        Some(match cur.peek().kind {
            TokenKind::OrOr => (BlockBinaryOp::Or, 1, 1),
            TokenKind::AndAnd => (BlockBinaryOp::And, 2, 1),
            TokenKind::EqEq => (BlockBinaryOp::Eq, 3, 1),
            TokenKind::BangEq => (BlockBinaryOp::Ne, 3, 1),
            TokenKind::Le => (BlockBinaryOp::Le, 3, 1),
            TokenKind::Ge => (BlockBinaryOp::Ge, 3, 1),
            TokenKind::Lt if cur.at_adjacent_shift(&TokenKind::Lt) => (BlockBinaryOp::Shl, 7, 2),
            TokenKind::Gt if cur.at_adjacent_shift(&TokenKind::Gt) => (BlockBinaryOp::Shr, 7, 2),
            TokenKind::Lt => (BlockBinaryOp::Lt, 3, 1),
            TokenKind::Gt => (BlockBinaryOp::Gt, 3, 1),
            TokenKind::Pipe => (BlockBinaryOp::BitOr, 4, 1),
            TokenKind::Caret => (BlockBinaryOp::BitXor, 5, 1),
            TokenKind::Amp => (BlockBinaryOp::BitAnd, 6, 1),
            TokenKind::Plus => (BlockBinaryOp::Add, 8, 1),
            TokenKind::Minus => (BlockBinaryOp::Sub, 8, 1),
            TokenKind::Star => (BlockBinaryOp::Mul, 9, 1),
            TokenKind::Slash => (BlockBinaryOp::Div, 9, 1),
            TokenKind::Percent => (BlockBinaryOp::Rem, 9, 1),
            _ => return None,
        })
    }

    fn try_parse_target_or_dtype_predicate(&mut self) -> Result<Option<BlockExpr>, ParseError> {
        use crate::dsl::block_comptime::{
            ComptimePredicate, TargetBackend, parse_target_arch_name,
        };

        if self.cur.at_ident("arch")
            && matches!(
                self.cur.peek_at(1).kind,
                TokenKind::EqEq | TokenKind::BangEq
            )
        {
            self.cur.bump();
            let is_ne = self.cur.bump().kind == TokenKind::BangEq;
            let (arch_str, sspan) = self.cur.expect_string("target architecture name")?;
            let arch = parse_target_arch_name(&arch_str).ok_or_else(|| {
                ParseError::new(
                    sspan,
                    format!(
                        "unknown target architecture `{arch_str}`; expected e.g. `cuda_sm120a`, `cuda_sm89`, `rocm_gfx1201`, `metal`, `metal_m5`, `vulkan`, `level_zero`, `webgpu`, `cpu_avx2`, or `cpu_neon`"
                    ),
                )
            })?;
            let expr = ComptimePredicate::Arch(arch).to_block_expr();
            return Ok(Some(if is_ne {
                expr.unary(BlockUnaryOp::Not)
            } else {
                expr
            }));
        }

        if self.cur.at_ident("backend")
            && matches!(
                self.cur.peek_at(1).kind,
                TokenKind::EqEq | TokenKind::BangEq
            )
        {
            self.cur.bump();
            let is_ne = self.cur.bump().kind == TokenKind::BangEq;
            let (backend_str, sspan) = self.cur.expect_string("target backend name")?;
            let backend = TargetBackend::parse(&backend_str).ok_or_else(|| {
                ParseError::new(
                    sspan,
                    format!(
                        "unknown target backend `{backend_str}`; expected `cuda`, `rocm`, `metal`, `vulkan`, `level_zero`, `webgpu`, `webgl2`, or `cpu`"
                    ),
                )
            })?;
            let expr = ComptimePredicate::Backend(backend).to_block_expr();
            return Ok(Some(if is_ne {
                expr.unary(BlockUnaryOp::Not)
            } else {
                expr
            }));
        }

        if let TokenKind::Ident(ref lhs_s) = self.cur.peek().kind
            && let Some(lhs_ty) = parse_scalar_type_opt(lhs_s)
            && matches!(
                self.cur.peek_at(1).kind,
                TokenKind::EqEq | TokenKind::BangEq
            )
            && let TokenKind::Ident(ref rhs_s) = self.cur.peek_at(2).kind
            && let Some(rhs_ty) = parse_scalar_type_opt(rhs_s)
            && self.cur.peek_at(3).kind != TokenKind::LParen
        {
            self.cur.bump();
            let is_ne = self.cur.bump().kind == TokenKind::BangEq;
            self.cur.bump();
            return Ok(Some(BlockExpr::BoolLit(if is_ne {
                lhs_ty != rhs_ty
            } else {
                lhs_ty == rhs_ty
            })));
        }

        Ok(None)
    }

    fn parse_unary(&mut self) -> Result<BlockExpr, ParseError> {
        if self.cur.at(&TokenKind::Minus) {
            self.cur.bump();
            match self.cur.peek().kind {
                TokenKind::Float(_) => {
                    let lit = self.parse_float_literal(true)?;
                    return self.parse_postfix(lit);
                }
                TokenKind::Int(_) => {
                    let lit = self.parse_int_literal(true)?;
                    return self.parse_postfix(lit);
                }
                _ => return Ok(self.parse_unary()?.unary(BlockUnaryOp::Neg)),
            }
        }
        if self.cur.at(&TokenKind::Bang) {
            self.cur.bump();
            return Ok(self.parse_unary()?.unary(BlockUnaryOp::Not));
        }
        let primary = self.parse_primary()?;
        self.parse_postfix(primary)
    }

    fn parse_postfix(&mut self, mut expr: BlockExpr) -> Result<BlockExpr, ParseError> {
        loop {
            if self.cur.at(&TokenKind::Dot) && !self.cur.at_range_dots() {
                expr = self.vector_lane(expr)?;
                continue;
            }
            if self.cur.at_ident("as") {
                self.cur.bump();
                let to = self.expect_scalar_type("cast target type")?;
                expr = expr.cast(to);
                continue;
            }
            break;
        }
        Ok(expr)
    }

    fn vector_lane(&mut self, expr: BlockExpr) -> Result<BlockExpr, ParseError> {
        self.cur.bump();
        let tok = self.cur.bump();
        let lane = match tok.kind {
            TokenKind::Int(n) if n < 8 => n as u8,
            TokenKind::Ident(ref s) => match s.as_str() {
                "x" => 0,
                "y" => 1,
                "z" => 2,
                "w" => 3,
                other => {
                    return Err(ParseError::new(
                        tok.span,
                        format!(
                            "invalid vector lane `.{other}`; expected `.0`..`.7` or `.x`/`.y`/`.z`/`.w`"
                        ),
                    ));
                }
            },
            other => {
                return Err(ParseError::new(
                    tok.span,
                    format!(
                        "expected vector lane index after `.`, found {}",
                        other.describe()
                    ),
                ));
            }
        };
        let elem_ty = match self.infer_expr_type(&expr) {
            BlockType::Vector { elem, .. }
            | BlockType::Scalar(elem)
            | BlockType::Array { elem, .. }
            | BlockType::TileFragment { elem, .. } => elem,
        };
        Ok(BlockExpr::VecExtract {
            vec: Box::new(expr),
            elem_ty,
            lane,
        })
    }

    fn parse_primary(&mut self) -> Result<BlockExpr, ParseError> {
        let tok = self.cur.peek().clone();
        match tok.kind {
            TokenKind::Float(_) => self.parse_float_literal(false),
            TokenKind::Int(_) => self.parse_int_literal(false),
            TokenKind::LParen => {
                self.cur.bump();
                let inner = self.parse_expr()?;
                self.cur.expect(&TokenKind::RParen)?;
                Ok(inner)
            }
            TokenKind::Ident(ref s) if s == "true" => {
                self.cur.bump();
                Ok(BlockExpr::BoolLit(true))
            }
            TokenKind::Ident(ref s) if s == "false" => {
                self.cur.bump();
                Ok(BlockExpr::BoolLit(false))
            }
            TokenKind::Ident(ref s) if s == "if" => self.parse_if_select_expr(),
            TokenKind::Ident(name) => {
                let next_kind = self.cur.peek_at(1).kind.clone();
                if next_kind == TokenKind::Colon && self.cur.peek_at(2).kind == TokenKind::Colon {
                    self.cur.bump();
                    self.cur.bump_colon_colon()?;
                    let (member, mspan) = self.cur.expect_ident("associated member name")?;
                    if self.cur.at(&TokenKind::LParen) {
                        let qname = format!("{name}::{member}");
                        return self.parse_call_expr(&qname, mspan);
                    }
                    return self.eval_block_codec_assoc(&name, &member, mspan);
                }
                if next_kind == TokenKind::Lt
                    && matches!(
                        name.as_str(),
                        "vec_load" | "vec_extract" | "quant_read" | "load"
                    )
                {
                    self.cur.bump();
                    self.parse_generic_expr_call(&name, tok.span, Self::parse_expr)
                } else if next_kind == TokenKind::LParen {
                    self.cur.bump();
                    self.parse_call_expr(&name, tok.span)
                } else if next_kind == TokenKind::LBracket {
                    self.cur.bump();
                    let binding = self.lookup_buffer(&name, tok.span)?;
                    self.cur.expect(&TokenKind::LBracket)?;
                    let index = self.parse_expr()?;
                    self.cur.expect(&TokenKind::RBracket)?;
                    Ok(self.index_load(name, binding, index))
                } else {
                    self.cur.bump();
                    self.check_declared(&name, tok.span)?;
                    Ok(BlockExpr::Var(name))
                }
            }
            other => Err(ParseError::new(
                tok.span,
                format!("expected BlockIr expression, found {}", other.describe()),
            )),
        }
    }

    fn index_load(&self, name: String, binding: BufferBinding, index: BlockExpr) -> BlockExpr {
        let scope = infer_default_access_scope(
            binding.space,
            &index,
            &self.tid_vars,
            self.in_single_thread,
        );
        BlockExpr::Load {
            space: binding.space,
            buf: name,
            elem_ty: binding.elem_ty,
            index: Box::new(index),
            scope,
            align: AlignProof::Unaligned,
        }
    }

    fn parse_float_literal(&mut self, neg: bool) -> Result<BlockExpr, ParseError> {
        let tok = self.cur.bump();
        let TokenKind::Float(v) = tok.kind else {
            return Err(ParseError::new(tok.span, "expected float literal"));
        };
        let signed = if neg { -v } else { v };
        let ty = if let TokenKind::Ident(ref suf) = self.cur.peek().kind
            && self.cur.peek().span.line == tok.span.line
            && let Some(ty) = match suf.as_str() {
                "f" | "f32" => Some(ScalarType::F32),
                "f64" => Some(ScalarType::F64),
                "f16" => Some(ScalarType::F16),
                "bf16" => Some(ScalarType::Bf16),
                _ => None,
            } {
            self.cur.bump();
            ty
        } else {
            ScalarType::F32
        };
        Ok(BlockExpr::FloatLit(signed, ty))
    }

    fn parse_int_literal(&mut self, neg: bool) -> Result<BlockExpr, ParseError> {
        let tok = self.cur.bump();
        let TokenKind::Int(raw_val) = tok.kind else {
            return Err(ParseError::new(tok.span, "expected integer literal"));
        };

        if raw_val == 0
            && let TokenKind::Ident(ref hex_ident) = self.cur.peek().kind
            && self.cur.peek().span.line == tok.span.line
            && self.cur.peek().span.col == tok.span.col + 1
            && (hex_ident.starts_with('x') || hex_ident.starts_with('X'))
        {
            let TokenKind::Ident(hex_str) = self.cur.bump().kind else {
                unreachable!();
            };
            return parse_hex_literal(&hex_str[1..], neg, tok.span);
        }

        if let TokenKind::Ident(ref suf) = self.cur.peek().kind
            && self.cur.peek().span.line == tok.span.line
        {
            if let Some(fty) = match suf.as_str() {
                "f" | "f32" => Some(ScalarType::F32),
                "f64" => Some(ScalarType::F64),
                "f16" => Some(ScalarType::F16),
                "bf16" => Some(ScalarType::Bf16),
                _ => None,
            } {
                self.cur.bump();
                let v = raw_val as f64;
                return Ok(BlockExpr::FloatLit(if neg { -v } else { v }, fty));
            }
            if let Some((is_signed, ty)) = match suf.as_str() {
                "u" | "u32" => Some((false, ScalarType::U32)),
                "u64" => Some((false, ScalarType::U64)),
                "u16" => Some((false, ScalarType::U16)),
                "u8" => Some((false, ScalarType::U8)),
                "i" | "i32" => Some((true, ScalarType::I32)),
                "i64" => Some((true, ScalarType::I64)),
                "i16" => Some((true, ScalarType::I16)),
                "i8" => Some((true, ScalarType::I8)),
                _ => None,
            } {
                self.cur.bump();
                return make_int_lit(raw_val, neg, is_signed, ty, tok.span);
            }
        }

        if neg {
            make_int_lit(raw_val, true, true, ScalarType::I32, tok.span)
        } else {
            Ok(BlockExpr::UIntLit(raw_val, ScalarType::U32))
        }
    }

    #[expect(
        clippy::too_many_lines,
        reason = "Parses all generic-type BlockIr expression calls (load, vec_load, cast, etc.)."
    )]
    fn parse_generic_expr_call(
        &mut self,
        fn_name: &str,
        span: Span,
        mut nested: impl FnMut(&mut Self) -> Result<BlockExpr, ParseError>,
    ) -> Result<BlockExpr, ParseError> {
        self.cur.expect(&TokenKind::Lt)?;
        match fn_name {
            "vec_load" => {
                let (vty, vspan) = self
                    .cur
                    .expect_ident("vector type (e.g. `u32x4`, `f32x4`)")?;
                let (elem_ty, lanes) = parse_vector_type_opt(&vty).ok_or_else(|| {
                    ParseError::new(vspan, format!("invalid vector type `{vty}`"))
                })?;
                self.cur.expect(&TokenKind::Gt)?;
                self.cur.expect(&TokenKind::LParen)?;
                let (buf, buf_span) = self.cur.expect_ident("vec_load buffer")?;
                let binding = self.lookup_buffer(&buf, buf_span)?;
                self.cur.expect(&TokenKind::Comma)?;
                let index = nested(self)?;
                let default_align =
                    AlignProof::StaticMultiple(elem_ty.byte_size() * usize::from(lanes));
                let (align, label) =
                    self.parse_optional_vec_opts(default_align, format!("vec_load_{buf}"))?;
                self.cur.expect(&TokenKind::RParen)?;
                Ok(BlockExpr::VecLoad(Box::new(VecLoadStore {
                    label,
                    space: binding.space,
                    buf,
                    elem_ty,
                    lanes,
                    index,
                    value: None,
                    align,
                })))
            }
            "vec_extract" => {
                let elem_ty = self.expect_scalar_type("vec_extract element type")?;
                self.cur.expect(&TokenKind::Gt)?;
                self.cur.expect(&TokenKind::LParen)?;
                let vec = nested(self)?;
                self.cur.expect(&TokenKind::Comma)?;
                let lane = self.cur.expect_const_u8("vec_extract lane")?;
                self.cur.expect(&TokenKind::RParen)?;
                Ok(BlockExpr::VecExtract {
                    vec: Box::new(vec),
                    elem_ty,
                    lane,
                })
            }
            "load" => {
                let elem_ty = self.expect_scalar_type("load element type")?;
                self.cur.expect(&TokenKind::Gt)?;
                self.cur.expect(&TokenKind::LParen)?;
                let space = self.parse_mem_space()?;
                self.cur.expect(&TokenKind::Comma)?;
                let (buf, _) = self.cur.expect_ident("load buffer")?;
                self.cur.expect(&TokenKind::Comma)?;
                let index = nested(self)?;
                let mut scope = infer_default_access_scope(
                    space,
                    &index,
                    &self.tid_vars,
                    self.in_single_thread,
                );
                let mut align = AlignProof::Unaligned;
                self.parse_optional_kv_args(
                    "load option (`scope` or `align`)",
                    |p, opt, ospan| {
                        match opt {
                            "scope" => scope = p.parse_access_scope()?,
                            "align" => align = p.parse_align_proof()?,
                            other => {
                                return Err(ParseError::new(
                                    ospan,
                                    format!("unknown load option `{other}`"),
                                ));
                            }
                        }
                        Ok(())
                    },
                )?;
                self.cur.expect(&TokenKind::RParen)?;
                Ok(BlockExpr::Load {
                    space,
                    buf,
                    elem_ty,
                    index: Box::new(index),
                    scope,
                    align,
                })
            }
            "quant_read" => {
                let format = self.expect_quant_encoding("quant_read format")?;
                self.cur.expect(&TokenKind::Gt)?;
                self.cur.expect(&TokenKind::LParen)?;
                let (data_buf, _) = self.cur.expect_ident("quant_read data buffer")?;
                self.cur.expect(&TokenKind::Comma)?;
                let (scale_buf, _) = self.cur.expect_ident("quant_read scale buffer")?;
                self.cur.expect(&TokenKind::Comma)?;
                let data_base = nested(self)?;
                self.cur.expect(&TokenKind::Comma)?;
                let scale_base = nested(self)?;
                self.cur.expect(&TokenKind::Comma)?;
                let block_index = nested(self)?;
                self.cur.expect(&TokenKind::Comma)?;
                let n_blocks = nested(self)?;
                self.cur.expect(&TokenKind::Comma)?;
                let elem_in_block = nested(self)?;

                let mut outer_scale = None;
                let mut decode_mode = QuantDecodeMode::LutF32;
                let mut predicated = true;
                let mut label = format!("quant_read_{data_buf}");
                self.parse_optional_kv_args("quant_read option", |p, opt, ospan| {
                    match opt {
                        "outer_scale" => outer_scale = Some(Box::new(nested(p)?)),
                        "decode" => {
                            let (m, mspan) = p.cur.expect_ident("quant decode mode")?;
                            decode_mode = match m.as_str() {
                                "bit_f16" | "bit_construct_f16" => QuantDecodeMode::BitConstructF16,
                                "lut_f32" => QuantDecodeMode::LutF32,
                                "hw_ptx" | "hardware_ptx_with_fallback" => {
                                    QuantDecodeMode::HardwarePtxWithFallback
                                }
                                other => {
                                    return Err(ParseError::new(
                                        mspan,
                                        format!("unknown decode mode `{other}`"),
                                    ));
                                }
                            };
                        }
                        "predicated" => predicated = p.cur.expect_bool("predicated")?,
                        "label" => label = p.cur.expect_string("quant_read label")?.0,
                        other => {
                            return Err(ParseError::new(
                                ospan,
                                format!("unknown quant_read option `{other}`"),
                            ));
                        }
                    }
                    Ok(())
                })?;
                self.cur.expect(&TokenKind::RParen)?;
                Ok(BlockExpr::QuantRead(Box::new(BlockQuantAccess {
                    label,
                    format,
                    data_buf,
                    scale_buf,
                    outer_scale,
                    data_base: Box::new(data_base),
                    scale_base: Box::new(scale_base),
                    block_index: Box::new(block_index),
                    n_blocks: Box::new(n_blocks),
                    elem_in_block: Box::new(elem_in_block),
                    decode_mode,
                    predicated,
                })))
            }
            other => Err(ParseError::new(
                span,
                format!("unknown generic BlockIr intrinsic `{other}<...>`"),
            )),
        }
    }

    fn parse_call_expr(&mut self, fn_name: &str, span: Span) -> Result<BlockExpr, ParseError> {
        self.cur.expect(&TokenKind::LParen)?;
        let mut args = Vec::new();
        while !self.cur.at(&TokenKind::RParen) {
            args.push(self.parse_expr()?);
            if self.cur.at(&TokenKind::Comma) {
                self.cur.bump();
            } else {
                break;
            }
        }
        self.cur.expect(&TokenKind::RParen)?;

        self.resolve_call(fn_name, span, args)
    }

    #[expect(
        clippy::too_many_lines,
        reason = "Resolves all builtin BlockIr expression calls and codec/math intrinsics."
    )]
    fn resolve_call(
        &mut self,
        fn_name: &str,
        span: Span,
        mut args: Vec<BlockExpr>,
    ) -> Result<BlockExpr, ParseError> {
        let expect_arity = |want: usize| -> Result<(), ParseError> {
            if args.len() == want {
                Ok(())
            } else {
                Err(ParseError::new(
                    span,
                    format!(
                        "`{fn_name}(...)` expects {want} argument(s), found {}",
                        args.len()
                    ),
                ))
            }
        };

        if let Some(b) = match fn_name {
            "tid_x" => Some(BlockBuiltin::ThreadIdxX),
            "tid_y" => Some(BlockBuiltin::ThreadIdxY),
            "tid_z" => Some(BlockBuiltin::ThreadIdxZ),
            "bid_x" => Some(BlockBuiltin::BlockIdxX),
            "bid_y" => Some(BlockBuiltin::BlockIdxY),
            "bid_z" => Some(BlockBuiltin::BlockIdxZ),
            "bdim_x" => Some(BlockBuiltin::BlockDimX),
            "gdim_x" => Some(BlockBuiltin::GridDimX),
            "gdim_y" => Some(BlockBuiltin::GridDimY),
            "lane_id" => Some(BlockBuiltin::LaneId),
            "warp_id" => Some(BlockBuiltin::WarpId),
            _ => None,
        } {
            expect_arity(0)?;
            return Ok(BlockExpr::Builtin(b));
        }

        if let Some(to) = parse_scalar_type_opt(fn_name) {
            expect_arity(1)?;
            return Ok(args.remove(0).cast(to));
        }

        if let Some(op) = match fn_name {
            "bf16_to_f32" => Some(CodecConvertOp::Bf16ToF32),
            "f32_to_bf16" => Some(CodecConvertOp::F32ToBf16),
            "f16_to_f32" => Some(CodecConvertOp::F16ToF32),
            "f32_to_f16" => Some(CodecConvertOp::F32ToF16),
            "e4m3_to_f32" => Some(CodecConvertOp::E4m3ToF32),
            "f32_to_e4m3" => Some(CodecConvertOp::F32ToE4m3),
            "e2m1_to_f32" => Some(CodecConvertOp::E2m1NibbleToF32),
            "f32_to_e2m1" => Some(CodecConvertOp::F32ToE2m1Nibble),
            "ue8m0_to_f32" => Some(CodecConvertOp::Ue8m0ToF32),
            "f32_bits_to_u32" => Some(CodecConvertOp::F32BitsToU32),
            "u32_bits_to_f32" => Some(CodecConvertOp::U32BitsToF32),
            "f32_to_ordered_u32" => Some(CodecConvertOp::F32ToOrderedU32),
            _ => None,
        } {
            expect_arity(1)?;
            return Ok(args.remove(0).codec(op));
        }

        if let Some(op) = match fn_name {
            "exp" => Some(BlockUnaryOp::Exp),
            "fast_exp2" => Some(BlockUnaryOp::FastExp2),
            "log" => Some(BlockUnaryOp::Log),
            "sqrt" => Some(BlockUnaryOp::Sqrt),
            "rsqrt" => Some(BlockUnaryOp::Rsqrt),
            "abs" => Some(BlockUnaryOp::Abs),
            "tanh" => Some(BlockUnaryOp::Tanh),
            "sigmoid" => Some(BlockUnaryOp::Sigmoid),
            "silu" => Some(BlockUnaryOp::Silu),
            "floor" => Some(BlockUnaryOp::Floor),
            "ceil" => Some(BlockUnaryOp::Ceil),
            "round_even" => Some(BlockUnaryOp::RoundEven),
            "sin" => Some(BlockUnaryOp::Sin),
            "cos" => Some(BlockUnaryOp::Cos),
            _ => None,
        } {
            expect_arity(1)?;
            return Ok(args.remove(0).unary(op));
        }

        if let Some(op) = match fn_name {
            "warp_reduce_sum" => Some(BlockReduceOp::Sum),
            "warp_reduce_max" => Some(BlockReduceOp::Max),
            "warp_reduce_min" => Some(BlockReduceOp::Min),
            _ => None,
        } {
            expect_arity(1)?;
            return Ok(BlockExpr::WarpReduce {
                op,
                value: Box::new(args.remove(0)),
            });
        }

        if let Some(op) = match fn_name {
            "min" => Some(BlockBinaryOp::Min),
            "max" => Some(BlockBinaryOp::Max),
            "pow" => Some(BlockBinaryOp::Pow),
            _ => None,
        } {
            expect_arity(2)?;
            let rhs = args.remove(1);
            return Ok(args.remove(0).bin(op, rhs));
        }

        match fn_name {
            "warp_shuffle_xor" => {
                expect_arity(2)?;
                let mask = args.remove(1);
                Ok(BlockExpr::WarpShuffleXor {
                    value: Box::new(args.remove(0)),
                    mask: Box::new(mask),
                })
            }
            "fma" => {
                expect_arity(3)?;
                let c = args.remove(2);
                let b = args.remove(1);
                Ok(BlockExpr::fma(args.remove(0), b, c))
            }
            "select" => {
                expect_arity(3)?;
                let else_val = args.remove(2);
                let then_val = args.remove(1);
                Ok(BlockExpr::select(args.remove(0), then_val, else_val))
            }
            "dot4_i8" => {
                expect_arity(3)?;
                let acc = args.remove(2);
                let b = args.remove(1);
                Ok(BlockExpr::Dot4I8 {
                    a: Box::new(args.remove(0)),
                    b: Box::new(b),
                    acc: Box::new(acc),
                })
            }
            "clamp" => {
                expect_arity(3)?;
                let hi = args.remove(2);
                let lo = args.remove(1);
                Ok(args
                    .remove(0)
                    .bin(BlockBinaryOp::Max, lo)
                    .bin(BlockBinaryOp::Min, hi))
            }
            "relu" => {
                expect_arity(1)?;
                Ok(args.remove(0).bin(
                    BlockBinaryOp::Max,
                    BlockExpr::FloatLit(0.0, ScalarType::F32),
                ))
            }
            other => {
                if let Some(inlined) = self.try_inline_call_expr(other, args, span)? {
                    return Ok(inlined);
                }
                Err(ParseError::new(
                    span,
                    format!("unknown BlockIr intrinsic `{other}(...)`"),
                ))
            }
        }
    }

    fn parse_if_select_expr(&mut self) -> Result<BlockExpr, ParseError> {
        self.cur.expect_keyword("if")?;
        let cond = self.parse_expr()?;
        self.cur.expect(&TokenKind::LBrace)?;
        let then_val = self.parse_expr()?;
        self.cur.expect(&TokenKind::RBrace)?;
        self.cur.expect_keyword("else")?;
        let else_val = if self.cur.at_ident("if") {
            self.parse_if_select_expr()?
        } else {
            self.cur.expect(&TokenKind::LBrace)?;
            let ev = self.parse_expr()?;
            self.cur.expect(&TokenKind::RBrace)?;
            ev
        };
        Ok(BlockExpr::select(cond, then_val, else_val))
    }
}

fn make_int_lit(
    raw: u64,
    neg: bool,
    is_signed: bool,
    ty: ScalarType,
    span: Span,
) -> Result<BlockExpr, ParseError> {
    if is_signed {
        let val = if neg {
            if raw == i64::MIN.cast_unsigned() {
                i64::MIN
            } else {
                -i64::try_from(raw).map_err(|_| {
                    ParseError::new(
                        span,
                        format!("signed integer literal `-{raw}` overflows i64"),
                    )
                })?
            }
        } else {
            i64::try_from(raw).map_err(|_| {
                ParseError::new(
                    span,
                    format!("signed integer literal `{raw}` overflows i64"),
                )
            })?
        };
        Ok(BlockExpr::IntLit(val, ty))
    } else if neg {
        Err(ParseError::new(
            span,
            format!("cannot negate unsigned integer literal `{raw}`"),
        ))
    } else {
        Ok(BlockExpr::UIntLit(raw, ty))
    }
}

fn parse_hex_literal(body: &str, neg: bool, span: Span) -> Result<BlockExpr, ParseError> {
    const SUFFIXES: &[(&str, bool, ScalarType)] = &[
        ("u64", false, ScalarType::U64),
        ("u32", false, ScalarType::U32),
        ("u16", false, ScalarType::U16),
        ("u8", false, ScalarType::U8),
        ("i64", true, ScalarType::I64),
        ("i32", true, ScalarType::I32),
        ("i16", true, ScalarType::I16),
        ("i8", true, ScalarType::I8),
        ("u", false, ScalarType::U32),
        ("i", true, ScalarType::I32),
    ];
    let (digits, is_signed, ty) = SUFFIXES
        .iter()
        .find_map(|&(suf, signed, st)| body.strip_suffix(suf).map(|d| (d, signed, st)))
        .unwrap_or((
            body,
            neg,
            if neg {
                ScalarType::I32
            } else {
                ScalarType::U32
            },
        ));
    let clean: String = digits.chars().filter(|&c| c != '_').collect();
    let val = u64::from_str_radix(&clean, 16)
        .map_err(|_| ParseError::new(span, format!("invalid hexadecimal literal `0x{body}`")))?;
    make_int_lit(val, neg, is_signed, ty, span)
}
