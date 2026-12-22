//! Hardware SIMD fast-path pattern matchers and emitters (`AVX2` `u8` linear-combination
//! and 4-pixel-unrolled `simd_dot4_{u8_f32,f32}`) for [`ScalarCpuEmitter`].

use std::{collections::BTreeMap, fmt::Write as _};

use crate::dsl::{
    block_ir::ScalarType,
    scalar_ir::{ScalarBinaryOp, ScalarBound, ScalarExpr, ScalarIndex, ScalarStmt, ScalarUnaryOp},
    spec::QuantEncoding,
};

use super::{
    ScalarCpuEmitter,
    analysis::{
        Dot4Match, cpp_safe_ident, expr_mentions_var, split_expr_add_mul_var, split_expr_add_var,
        subst_expr_vars, unwrap_u8_clamp_round,
    },
};

impl ScalarCpuEmitter {
    /// Attempts to emit a 16-wide / 8-wide AVX2 FMA + saturating `u8` linear-combination store
    /// for `dst[base + col] = u32(clamp(fma_chain, 0.0, 255.0) + 0.5)`.
    #[expect(
        clippy::too_many_lines,
        reason = "Emits complete 16-wide + 8-wide AVX2 u8 linear-combination kernel with scalar tail."
    )]
    pub(super) fn try_emit_avx2_u8_linear_store(
        &mut self,
        out: &mut String,
        indent: usize,
        dst_buf: &str,
        dst_idx: &ScalarIndex,
        value: &ScalarExpr,
        col_var: &str,
    ) -> bool {
        if self.buf_encs.get(dst_buf).copied() != Some(QuantEncoding::U8) {
            return false;
        }
        let Some(dst_base_expr) = self.split_index_add_col(dst_idx, col_var) else {
            return false;
        };
        let inlined_val = self.inline_expr_vars(value);
        let Some(clamped_inner) = unwrap_u8_clamp_round(&inlined_val) else {
            return false;
        };
        let mut terms: Vec<(ScalarExpr, String, ScalarExpr)> = Vec::new();
        if !self.collect_u8_linear_terms(clamped_inner, col_var, &mut terms)
            || terms.is_empty()
            || terms.len() > 6
        {
            return false;
        }

        let pad = "    ".repeat(indent);
        let sdst = cpp_safe_ident(dst_buf);
        let dst_base_cpp = self.emit_expr(&dst_base_expr, None);
        let _ = writeln!(out, "{pad}{{");
        let _ = writeln!(
            out,
            "{pad}    uint8_t* __restrict__ _u8_dst = {sdst} + static_cast<size_t>({dst_base_cpp});"
        );
        for (ti, (sc_e, src_buf, src_base_e)) in terms.iter().enumerate() {
            let scale_cpp = self.emit_expr(sc_e, None);
            let base_cpp = self.emit_expr(src_base_e, None);
            let ssrc = cpp_safe_ident(src_buf);
            let _ = writeln!(
                out,
                "{pad}    const float _ls_{ti} = static_cast<float>({scale_cpp});\n\
                 {pad}    const uint8_t* __restrict__ _lp_{ti} = {ssrc} + static_cast<size_t>({base_cpp});"
            );
        }
        let _ = writeln!(
            out,
            "{pad}    uint32_t _ue = 0u;\n\
             {pad}#if defined(__AVX2__) && defined(__FMA__)\n\
             {pad}    const __m256 _vzero = _mm256_setzero_ps();\n\
             {pad}    const __m256 _v255 = _mm256_set1_ps(255.0f);"
        );
        for ti in 0..terms.len() {
            let _ = writeln!(
                out,
                "{pad}    const __m256 _vw_{ti} = _mm256_set1_ps(_ls_{ti});"
            );
        }
        let _ = writeln!(
            out,
            "{pad}    for (; _ue + 16u <= _cols; _ue += 16u) {{\n\
             {pad}        __m128i _b0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(_lp_0 + _ue));\n\
             {pad}        __m256 _a0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_b0)), _vw_0);\n\
             {pad}        __m256 _a1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(_b0, 8))), _vw_0);"
        );
        for ti in 1..terms.len() {
            let _ = writeln!(
                out,
                "{pad}        {{\n\
                 {pad}            __m128i _bt = _mm_loadu_si128(reinterpret_cast<const __m128i*>(_lp_{ti} + _ue));\n\
                 {pad}            _a0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_bt)), _vw_{ti}, _a0);\n\
                 {pad}            _a1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(_bt, 8))), _vw_{ti}, _a1);\n\
                 {pad}        }}"
            );
        }
        let _ = writeln!(
            out,
            "{pad}        _a0 = _mm256_min_ps(_mm256_max_ps(_a0, _vzero), _v255);\n\
             {pad}        _a1 = _mm256_min_ps(_mm256_max_ps(_a1, _vzero), _v255);\n\
             {pad}        __m256i _p16 = _mm256_permute4x64_epi64(_mm256_packus_epi32(_mm256_cvtps_epi32(_a0), _mm256_cvtps_epi32(_a1)), 0xD8);\n\
             {pad}        _mm_storeu_si128(reinterpret_cast<__m128i*>(_u8_dst + _ue), _mm_packus_epi16(_mm256_castsi256_si128(_p16), _mm256_extracti128_si256(_p16, 1)));\n\
             {pad}    }}\n\
             {pad}    for (; _ue + 8u <= _cols; _ue += 8u) {{\n\
             {pad}        __m256 _a0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(_lp_0 + _ue)))), _vw_0);"
        );
        for ti in 1..terms.len() {
            let _ = writeln!(
                out,
                "{pad}        _a0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(_lp_{ti} + _ue)))), _vw_{ti}, _a0);"
            );
        }
        let _ = writeln!(
            out,
            "{pad}        _a0 = _mm256_min_ps(_mm256_max_ps(_a0, _vzero), _v255);\n\
             {pad}        __m256i _i32 = _mm256_cvtps_epi32(_a0);\n\
             {pad}        __m128i _p16 = _mm_packus_epi32(_mm256_castsi256_si128(_i32), _mm256_extracti128_si256(_i32, 1));\n\
             {pad}        _mm_storel_epi64(reinterpret_cast<__m128i*>(_u8_dst + _ue), _mm_packus_epi16(_p16, _p16));\n\
             {pad}    }}\n\
             {pad}#endif\n\
             {pad}    for (; _ue < _cols; ++_ue) {{\n\
             {pad}        float _acc = _ls_0 * static_cast<float>(_lp_0[_ue]);"
        );
        for ti in 1..terms.len() {
            let _ = writeln!(
                out,
                "{pad}        _acc += _ls_{ti} * static_cast<float>(_lp_{ti}[_ue]);"
            );
        }
        let _ = writeln!(
            out,
            "{pad}        _u8_dst[_ue] = static_cast<uint8_t>(std::min(std::max(_acc, 0.0f), 255.0f) + 0.5f);\n\
             {pad}    }}\n\
             {pad}}}"
        );
        true
    }

    pub(super) fn collect_u8_linear_terms(
        &self,
        expr: &ScalarExpr,
        col_var: &str,
        out_terms: &mut Vec<(ScalarExpr, String, ScalarExpr)>,
    ) -> bool {
        match expr {
            ScalarExpr::Fma { a, b, c } => {
                if let Some((buf, base)) = self.as_u8_col_load(b, col_var)
                    && !expr_mentions_var(a, col_var)
                {
                    out_terms.push(((**a).clone(), buf, base));
                    return self.collect_u8_linear_terms(c, col_var, out_terms);
                }
                if let Some((buf, base)) = self.as_u8_col_load(a, col_var)
                    && !expr_mentions_var(b, col_var)
                {
                    out_terms.push(((**b).clone(), buf, base));
                    return self.collect_u8_linear_terms(c, col_var, out_terms);
                }
                false
            }
            ScalarExpr::Binary {
                op: ScalarBinaryOp::Add,
                lhs,
                rhs,
            } => {
                self.collect_u8_linear_terms(lhs, col_var, out_terms)
                    && self.collect_u8_linear_terms(rhs, col_var, out_terms)
            }
            ScalarExpr::Binary {
                op: ScalarBinaryOp::Mul,
                lhs,
                rhs,
            } => {
                if let Some((buf, base)) = self.as_u8_col_load(lhs, col_var)
                    && !expr_mentions_var(rhs, col_var)
                {
                    out_terms.push(((**rhs).clone(), buf, base));
                    return true;
                }
                if let Some((buf, base)) = self.as_u8_col_load(rhs, col_var)
                    && !expr_mentions_var(lhs, col_var)
                {
                    out_terms.push(((**lhs).clone(), buf, base));
                    return true;
                }
                false
            }
            other => {
                if let Some((buf, base)) = self.as_u8_col_load(other, col_var) {
                    out_terms.push((ScalarExpr::Float(1.0), buf, base));
                    true
                } else {
                    false
                }
            }
        }
    }

    pub(super) fn as_u8_col_load(
        &self,
        expr: &ScalarExpr,
        col_var: &str,
    ) -> Option<(String, ScalarExpr)> {
        let inner = match expr {
            ScalarExpr::Unary {
                op: ScalarUnaryOp::CastF32,
                expr: inner,
            } => inner.as_ref(),
            other => other,
        };
        if let ScalarExpr::Load { buf, index } = inner
            && self.buf_encs.get(buf).copied() == Some(QuantEncoding::U8)
        {
            let base = self.split_index_add_col(index, col_var)?;
            return Some((buf.clone(), base));
        }
        None
    }

    pub(super) fn as_contiguous_ptr(
        &self,
        expr: &ScalarExpr,
        col_var: &str,
    ) -> Option<(QuantEncoding, String)> {
        match expr {
            ScalarExpr::Var(n) if self.mat_vars.contains(n) => {
                if self.var_types.get(n).copied() == Some(ScalarType::F32) {
                    Some((QuantEncoding::F32, cpp_safe_ident(n)))
                } else {
                    None
                }
            }
            ScalarExpr::Unary {
                op: ScalarUnaryOp::CastF32,
                expr: inner,
            } => {
                if let ScalarExpr::Load { buf, index } = inner.as_ref()
                    && self.buf_encs.get(buf).copied() == Some(QuantEncoding::U8)
                {
                    let base = self.split_index_add_col(index, col_var)?;
                    let base_cpp = self.emit_expr(&base, None);
                    Some((
                        QuantEncoding::U8,
                        format!(
                            "({} + static_cast<size_t>({base_cpp}))",
                            cpp_safe_ident(buf)
                        ),
                    ))
                } else {
                    None
                }
            }
            ScalarExpr::Load { buf, index } => {
                let enc = self.buf_encs.get(buf).copied()?;
                if enc != QuantEncoding::F32 && enc != QuantEncoding::U8 {
                    return None;
                }
                let base = self.split_index_add_col(index, col_var)?;
                let base_cpp = self.emit_expr(&base, None);
                Some((
                    enc,
                    format!(
                        "({} + static_cast<size_t>({base_cpp}))",
                        cpp_safe_ident(buf)
                    ),
                ))
            }
            _ => None,
        }
    }

    pub(super) fn split_index_add_col(
        &self,
        idx: &ScalarIndex,
        col_var: &str,
    ) -> Option<ScalarExpr> {
        match idx {
            ScalarIndex::Idx1(e) => {
                let inlined = self.inline_expr_vars(e);
                split_expr_add_var(&inlined, col_var)
            }
            ScalarIndex::Idx2(r_e, c_e) => {
                let r_in = self.inline_expr_vars(r_e);
                let c_in = self.inline_expr_vars(c_e);
                let c_base = split_expr_add_var(&c_in, col_var)?;
                if expr_mentions_var(&r_in, col_var) {
                    return None;
                }
                let width_var = ScalarExpr::Var(self.cols_ident.clone()?);
                let row_off = ScalarExpr::Binary {
                    op: ScalarBinaryOp::Mul,
                    lhs: Box::new(r_in),
                    rhs: Box::new(width_var),
                };
                if matches!(c_base, ScalarExpr::Int(0)) {
                    Some(row_off)
                } else {
                    Some(ScalarExpr::Binary {
                        op: ScalarBinaryOp::Add,
                        lhs: Box::new(row_off),
                        rhs: Box::new(c_base),
                    })
                }
            }
        }
    }

    /// Matches a 4-pixel-unrollable dot-product loop:
    /// `for ox in 0..W { [let x_off = xb + ox * xs;] let mut dot = 0.0; for c in 0..K { dot = fma(f32?(x[x_off + c]), w[wb + c], dot); } dst[db + ox] = fma(dot, sc, bv) | bv + dot; }`
    #[expect(
        clippy::too_many_lines,
        reason = "Pattern-matches commutative 4-pixel dot-product loop with optional scale/bias epilogue."
    )]
    pub(super) fn match_dot4_loop(
        &self,
        ox_var: &str,
        ox_bound: &ScalarBound,
        body: &[ScalarStmt],
    ) -> Option<Dot4Match> {
        let mut local_lets: BTreeMap<String, ScalarExpr> = self.inline_defs.clone();
        let mut idx = 0usize;
        while idx < body.len() {
            if let ScalarStmt::Let { name, expr } = &body[idx] {
                let inlined = subst_expr_vars(expr, &local_lets);
                local_lets.insert(name.clone(), inlined);
                idx += 1;
            } else {
                break;
            }
        }
        if body.len() - idx != 3 {
            return None;
        }
        let ScalarStmt::LetMut {
            name: dot_name,
            expr: ScalarExpr::Float(init_f),
        } = &body[idx]
        else {
            return None;
        };
        if *init_f != 0.0 {
            return None;
        }
        let ScalarStmt::For {
            var: k_var,
            bound: k_bound,
            body: inner_body,
        } = &body[idx + 1]
        else {
            return None;
        };
        if inner_body.len() != 1 {
            return None;
        }
        let ScalarStmt::Assign {
            name: assign_name,
            expr: ScalarExpr::Fma { a, b, c },
        } = &inner_body[0]
        else {
            return None;
        };
        if assign_name != dot_name || !matches!(c.as_ref(), ScalarExpr::Var(n) if n == dot_name) {
            return None;
        }

        let extract_load = |e: &ScalarExpr| -> Option<(QuantEncoding, String, ScalarExpr)> {
            let uncast = match e {
                ScalarExpr::Unary {
                    op: ScalarUnaryOp::CastF32,
                    expr: inner,
                } => inner.as_ref(),
                other => other,
            };
            let ScalarExpr::Load {
                buf,
                index: ScalarIndex::Idx1(ix),
            } = uncast
            else {
                return None;
            };
            let enc = self.buf_encs.get(buf).copied()?;
            let ix_in = subst_expr_vars(ix, &local_lets);
            let base = split_expr_add_var(&ix_in, k_var)?;
            Some((enc, buf.clone(), base))
        };

        let (ea, ba, base_a) = extract_load(a)?;
        let (eb, bb, base_b) = extract_load(b)?;
        // One operand depends on `ox_var` (`x[xb + ox * xs + k]`), the other does not (`w[wb + k]`).
        let (x_enc, x_buf, x_base_ox, w_buf, w_base) = if expr_mentions_var(&base_a, ox_var)
            && !expr_mentions_var(&base_b, ox_var)
        {
            if eb != QuantEncoding::F32 || (ea != QuantEncoding::U8 && ea != QuantEncoding::F32) {
                return None;
            }
            (ea, ba, base_a, bb, base_b)
        } else if expr_mentions_var(&base_b, ox_var) && !expr_mentions_var(&base_a, ox_var) {
            if ea != QuantEncoding::F32 || (eb != QuantEncoding::U8 && eb != QuantEncoding::F32) {
                return None;
            }
            (eb, bb, base_b, ba, base_a)
        } else {
            return None;
        };

        let (x_base, x_stride) = split_expr_add_mul_var(&x_base_ox, ox_var)?;
        if expr_mentions_var(&x_base, ox_var) || expr_mentions_var(&x_stride, ox_var) {
            return None;
        }

        let ScalarStmt::Store {
            buf: dst_buf,
            index: ScalarIndex::Idx1(dst_ix),
            value: st_val,
        } = &body[idx + 2]
        else {
            return None;
        };
        if self.buf_encs.get(dst_buf).copied() != Some(QuantEncoding::F32) {
            return None;
        }
        let dst_ix_in = subst_expr_vars(dst_ix, &local_lets);
        let dst_base = split_expr_add_var(&dst_ix_in, ox_var)?;
        if expr_mentions_var(&dst_base, ox_var) {
            return None;
        }

        let st_in = subst_expr_vars(st_val, &local_lets);
        let (scale_opt, bias_expr) = match &st_in {
            ScalarExpr::Fma { a, b, c } if matches!(a.as_ref(), ScalarExpr::Var(n) if n == dot_name) => {
                (Some((**b).clone()), (**c).clone())
            }
            ScalarExpr::Fma { a, b, c } if matches!(b.as_ref(), ScalarExpr::Var(n) if n == dot_name) => {
                (Some((**a).clone()), (**c).clone())
            }
            ScalarExpr::Binary {
                op: ScalarBinaryOp::Add,
                lhs,
                rhs,
            } if matches!(rhs.as_ref(), ScalarExpr::Var(n) if n == dot_name) => {
                (None, (**lhs).clone())
            }
            ScalarExpr::Binary {
                op: ScalarBinaryOp::Add,
                lhs,
                rhs,
            } if matches!(lhs.as_ref(), ScalarExpr::Var(n) if n == dot_name) => {
                (None, (**rhs).clone())
            }
            _ => return None,
        };
        if expr_mentions_var(&bias_expr, ox_var)
            || scale_opt
                .as_ref()
                .is_some_and(|s| expr_mentions_var(s, ox_var))
        {
            return None;
        }

        Some(Dot4Match {
            ox_var: ox_var.to_owned(),
            ox_bound: ox_bound.clone(),
            k_bound: k_bound.clone(),
            x_enc,
            x_buf,
            x_base,
            x_stride,
            w_buf,
            w_base,
            dst_buf: dst_buf.clone(),
            dst_base,
            scale_opt,
            bias_expr,
        })
    }

    pub(super) fn emit_dot4_loop(
        &mut self,
        out: &mut String,
        indent: usize,
        m: &Dot4Match,
        active_col: Option<&str>,
    ) {
        let pad = "    ".repeat(indent);
        let (fn4, fn1, x_cty) = if m.x_enc == QuantEncoding::U8 {
            ("simd_dot4_u8_f32", "simd_dot_u8_f32", "uint8_t")
        } else {
            ("simd_dot4_f32", "simd_dot_f32", "float")
        };
        let x_base_cpp = self.emit_expr(&m.x_base, active_col);
        let x_stride_cpp = self.emit_expr(&m.x_stride, active_col);
        let wb_cpp = self.emit_expr(&m.w_base, active_col);
        let db_cpp = self.emit_expr(&m.dst_base, active_col);
        let sc_cpp = m.scale_opt.as_ref().map_or_else(
            || "1.0f".to_owned(),
            |s| format!("static_cast<float>({})", self.emit_expr(s, active_col)),
        );
        let bv_cpp = format!(
            "static_cast<float>({})",
            self.emit_expr(&m.bias_expr, active_col)
        );
        let n_cpp = self.emit_bound_u32(&m.k_bound);
        let end_cpp = self.emit_bound_u32(&m.ox_bound);
        let sx = cpp_safe_ident(&m.x_buf);
        let sw = cpp_safe_ident(&m.w_buf);
        let sdst = cpp_safe_ident(&m.dst_buf);
        let sox = cpp_safe_ident(&m.ox_var);

        let _ = writeln!(
            out,
            "{pad}{{\n\
             {pad}    const {x_cty}* __restrict__ _d4_x = {sx} + static_cast<size_t>({x_base_cpp});\n\
             {pad}    const size_t _d4_xs = static_cast<size_t>({x_stride_cpp});\n\
             {pad}    const float* __restrict__ _d4_w = {sw} + static_cast<size_t>({wb_cpp});\n\
             {pad}    float* __restrict__ _d4_dst = {sdst} + static_cast<size_t>({db_cpp});\n\
             {pad}    const float _d4_sc = ({sc_cpp});\n\
             {pad}    const float _d4_bv = ({bv_cpp});\n\
             {pad}    const int32_t _d4_n = static_cast<int32_t>({n_cpp});\n\
             {pad}    const uint32_t _d4_end = {end_cpp};\n\
             {pad}#if defined(LAMINAR_HAS_SIMD_DOT)\n\
             {pad}    uint32_t {sox} = 0u;\n\
             {pad}    for (; {sox} + 4u <= _d4_end; {sox} += 4u) {{\n\
             {pad}        float _d4_o[4];\n\
             {pad}        {fn4}(\n\
             {pad}            _d4_x + static_cast<size_t>({sox} + 0u) * _d4_xs,\n\
             {pad}            _d4_x + static_cast<size_t>({sox} + 1u) * _d4_xs,\n\
             {pad}            _d4_x + static_cast<size_t>({sox} + 2u) * _d4_xs,\n\
             {pad}            _d4_x + static_cast<size_t>({sox} + 3u) * _d4_xs,\n\
             {pad}            _d4_w, _d4_n, _d4_o\n\
             {pad}        );\n\
             {pad}        _d4_dst[{sox} + 0u] = _d4_o[0] * _d4_sc + _d4_bv;\n\
             {pad}        _d4_dst[{sox} + 1u] = _d4_o[1] * _d4_sc + _d4_bv;\n\
             {pad}        _d4_dst[{sox} + 2u] = _d4_o[2] * _d4_sc + _d4_bv;\n\
             {pad}        _d4_dst[{sox} + 3u] = _d4_o[3] * _d4_sc + _d4_bv;\n\
             {pad}    }}\n\
             {pad}    for (; {sox} < _d4_end; ++{sox}) {{\n\
             {pad}        _d4_dst[{sox}] = {fn1}(_d4_x + static_cast<size_t>({sox}) * _d4_xs, _d4_w, _d4_n) * _d4_sc + _d4_bv;\n\
             {pad}    }}\n\
             {pad}#else\n\
             {pad}    for (uint32_t {sox} = 0u; {sox} < _d4_end; ++{sox}) {{\n\
             {pad}        const {x_cty}* _px = _d4_x + static_cast<size_t>({sox}) * _d4_xs;\n\
             {pad}        float _dot = 0.0f;\n\
             {pad}        for (int32_t _k = 0; _k < _d4_n; ++_k) _dot += static_cast<float>(_px[_k]) * _d4_w[_k];\n\
             {pad}        _d4_dst[{sox}] = _dot * _d4_sc + _d4_bv;\n\
             {pad}    }}\n\
             {pad}#endif\n\
             {pad}}}"
        );
    }
}
