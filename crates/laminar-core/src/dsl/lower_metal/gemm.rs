//! Quantized GEMV, Metal 4 MPP GEMM, and tiled GEMM Metal MSL codegen.

use std::fmt::Write as _;

use crate::dsl::{
    epilogue::EpilogueContext, epilogue::EpilogueRequirements, epilogue::emit_metal_epilogue,
    schedule::MmaInst, spec::KernelProgram, spec::QuantEncoding,
};

use super::{msl_load_fn, msl_store_fn};

pub(super) fn emit_msl_load_x_f4(
    var_prefix: &str,
    idx_expr: &str,
    count_f4: usize,
    act_enc: QuantEncoding,
    indent: &str,
) -> String {
    let mut s = String::new();
    match act_enc {
        QuantEncoding::Bf16 => {
            // Load 2 float4s (8 bfloats) per 128-bit uint4 transaction whenever count_f4 is even.
            let mut i = 0usize;
            while i + 1 < count_f4 {
                let u4_off = i / 2;
                let _ = writeln!(
                    s,
                    "{indent}uint4 _{var_prefix}_u{u4_off} = x_u4[({idx_expr}) * {}u + {u4_off}u];\n\
                     {indent}float4 {var_prefix}{i} = bf16x4_to_f4(uint2(_{var_prefix}_u{u4_off}.x, _{var_prefix}_u{u4_off}.y));\n\
                     {indent}float4 {var_prefix}{} = bf16x4_to_f4(uint2(_{var_prefix}_u{u4_off}.z, _{var_prefix}_u{u4_off}.w));",
                    count_f4 / 2,
                    i + 1
                );
                i += 2;
            }
            if i < count_f4 {
                let _ = writeln!(
                    s,
                    "{indent}float4 {var_prefix}{i} = bf16x4_to_f4(x_u2[({idx_expr}) * {count_f4}u + {i}u]);"
                );
            }
        }
        QuantEncoding::F16 => {
            for i in 0..count_f4 {
                let _ = writeln!(
                    s,
                    "{indent}float4 {var_prefix}{i} = float4(x_h4[({idx_expr}) * {count_f4}u + {i}u]);"
                );
            }
        }
        QuantEncoding::Fp8E4m3 | QuantEncoding::Mxfp8 => {
            for i in 0..count_f4 {
                let _ = writeln!(
                    s,
                    "{indent}uint _{var_prefix}_p{i} = x_u1[({idx_expr}) * {count_f4}u + {i}u];\n\
                     {indent}float4 {var_prefix}{i} = decode_e4m3x4_f4(_{var_prefix}_p{i});"
                );
            }
        }
        QuantEncoding::Int8 => {
            for i in 0..count_f4 {
                let _ = writeln!(
                    s,
                    "{indent}uint _{var_prefix}_p{i} = x_u1[({idx_expr}) * {count_f4}u + {i}u];\n\
                     {indent}float4 {var_prefix}{i} = decode_i8x4_f4(_{var_prefix}_p{i});"
                );
            }
        }
        _ => {
            for i in 0..count_f4 {
                let _ = writeln!(
                    s,
                    "{indent}float4 {var_prefix}{i} = x_f4[({idx_expr}) * {count_f4}u + {i}u];"
                );
            }
        }
    }
    s
}

pub(super) fn emit_msl_x_ptrs(act_enc: QuantEncoding) -> &'static str {
    match act_enc {
        QuantEncoding::Bf16 => {
            "    device const uint4* x_u4 = (device const uint4*)x;\n\
                 device const uint2* x_u2 = (device const uint2*)x;\n\
                 (void)x_u4; (void)x_u2;"
        }
        QuantEncoding::F16 => "    device const half4* x_h4 = (device const half4*)x;",
        QuantEncoding::Fp8E4m3 | QuantEncoding::Mxfp8 | QuantEncoding::Int8 => {
            "    device const uint* x_u1 = (device const uint*)x;"
        }
        _ => "    device const float4* x_f4 = (device const float4*)x;",
    }
}

pub(super) struct MslDotStream<'a> {
    pub(super) w_sym: &'a str,
    pub(super) scales_sym: &'a str,
    pub(super) wr_prefix: &'a str,
    pub(super) sr_prefix: &'a str,
    pub(super) acc_prefix: &'a str,
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::similar_names,
    reason = "Unified multi-row 1/2-stream quantized MSL K-loop emitter shared by QuantGemv, SwiGluFused, and MoeCombine."
)]
pub(super) fn emit_msl_dot_k_loop(
    out: &mut String,
    weight_enc: QuantEncoding,
    act_enc: QuantEncoding,
    rps: u32,
    streams: &[MslDotStream<'_>],
    k_expr: &str,
    row_idx_prefix: &str,
    split_k: bool,
    ind: &str,
) {
    let ind4 = format!("{ind}    ");
    let emit_bounds = |out: &mut String, per_row: &str| {
        if split_k {
            let _ = writeln!(
                out,
                "{ind}uint v_begin = ({per_row} * k_split_id) / k_splits;\n\
                 {ind}uint v_end = ({per_row} * (k_split_id + 1u)) / k_splits;"
            );
        } else {
            let _ = writeln!(out, "{ind}uint v_begin = 0u;\n{ind}uint v_end = {per_row};");
        }
    };
    match weight_enc {
        QuantEncoding::Int4G64 => {
            let load_xa = emit_msl_load_x_f4("xa", "v", 4, act_enc, &ind4);
            let load_xb = emit_msl_load_x_f4("xb", "vb", 4, act_enc, &ind4);
            let load_xt = emit_msl_load_x_f4("xt", "v", 4, act_enc, &ind4);
            let _ = writeln!(
                out,
                "{ind}uint u2_per_row = {k_expr} >> 4;\n\
                 {ind}uint groups_per_row = {k_expr} >> 6;"
            );
            emit_bounds(out, "u2_per_row");
            for (si, s) in streams.iter().enumerate() {
                let _ = writeln!(
                    out,
                    "{ind}device const uint2* _w_u2_{si} = (device const uint2*){w};\n\
                     {ind}device const half2* _sb_h2_{si} = (device const half2*){sc};",
                    w = s.w_sym,
                    sc = s.scales_sym,
                );
                for r in 0..rps {
                    let _ = writeln!(
                        out,
                        "{ind}device const uint2* {wr}_{r} = _w_u2_{si} + {rp}_{r} * size_t(u2_per_row);\n\
                         {ind}device const half2* {sr}_{r} = _sb_h2_{si} + {rp}_{r} * size_t(groups_per_row);",
                        wr = s.wr_prefix,
                        sr = s.sr_prefix,
                        rp = row_idx_prefix,
                    );
                }
            }
            let _ = writeln!(
                out,
                "{ind}uint v = v_begin + lane;\n\
                 {ind}for (; v + 32u < v_end; v += 64u) {{\n\
                 {ind}    uint vb = v + 32u;\n\
                 {load_xa}{load_xb}\
                 {ind}    float4 xsa = (xa0 + xa1) + (xa2 + xa3);\n\
                 {ind}    float xsum_a = (xsa.x + xsa.y) + (xsa.z + xsa.w);\n\
                 {ind}    float4 xsb = (xb0 + xb1) + (xb2 + xb3);\n\
                 {ind}    float xsum_b = (xsb.x + xsb.y) + (xsb.z + xsb.w);\n\
                 {ind}    uint ga = v >> 2;\n\
                 {ind}    uint gb = vb >> 2;"
            );
            for (si, s) in streams.iter().enumerate() {
                for r in 0..rps {
                    let _ = writeln!(
                        out,
                        "{ind}    uint2 wa_{si}_{r} = {wr}_{r}[v], wb_{si}_{r} = {wr}_{r}[vb];\n\
                         {ind}    half2 sba_{si}_{r} = {sr}_{r}[ga], sbb_{si}_{r} = {sr}_{r}[gb];\n\
                         {ind}    float da_{si}_{r} = q4_u32_dot(wa_{si}_{r}.x, xa0, xa1) + q4_u32_dot(wa_{si}_{r}.y, xa2, xa3);\n\
                         {ind}    float db_{si}_{r} = q4_u32_dot(wb_{si}_{r}.x, xb0, xb1) + q4_u32_dot(wb_{si}_{r}.y, xb2, xb3);\n\
                         {ind}    {acc}_{r} = fma(da_{si}_{r}, float(sba_{si}_{r}.x), fma(xsum_a, float(sba_{si}_{r}.y), {acc}_{r}));\n\
                         {ind}    {acc}_{r} = fma(db_{si}_{r}, float(sbb_{si}_{r}.x), fma(xsum_b, float(sbb_{si}_{r}.y), {acc}_{r}));",
                        wr = s.wr_prefix,
                        sr = s.sr_prefix,
                        acc = s.acc_prefix,
                    );
                }
            }
            let _ = writeln!(
                out,
                "{ind}}}\n\
                 {ind}for (; v < v_end; v += 32u) {{\n\
                 {load_xt}\
                 {ind}    float4 xst = (xt0 + xt1) + (xt2 + xt3);\n\
                 {ind}    float xsum = (xst.x + xst.y) + (xst.z + xst.w);\n\
                 {ind}    uint g = v >> 2;"
            );
            for (si, s) in streams.iter().enumerate() {
                for r in 0..rps {
                    let _ = writeln!(
                        out,
                        "{ind}    uint2 wt_{si}_{r} = {wr}_{r}[v];\n\
                         {ind}    half2 sbt_{si}_{r} = {sr}_{r}[g];\n\
                         {ind}    float dt_{si}_{r} = q4_u32_dot(wt_{si}_{r}.x, xt0, xt1) + q4_u32_dot(wt_{si}_{r}.y, xt2, xt3);\n\
                         {ind}    {acc}_{r} = fma(dt_{si}_{r}, float(sbt_{si}_{r}.x), fma(xsum, float(sbt_{si}_{r}.y), {acc}_{r}));",
                        wr = s.wr_prefix,
                        sr = s.sr_prefix,
                        acc = s.acc_prefix,
                    );
                }
            }
            let _ = writeln!(out, "{ind}}}");
        }
        QuantEncoding::Int4G32 => {
            let load_xa = emit_msl_load_x_f4("xa", "v", 4, act_enc, &ind4);
            let load_xb = emit_msl_load_x_f4("xb", "vb", 4, act_enc, &ind4);
            let load_xt = emit_msl_load_x_f4("xt", "v", 4, act_enc, &ind4);
            let _ = writeln!(
                out,
                "{ind}uint u2_per_row = {k_expr} >> 4;\n\
                 {ind}uint groups_per_row = {k_expr} >> 5;"
            );
            emit_bounds(out, "u2_per_row");
            for (si, s) in streams.iter().enumerate() {
                let _ = writeln!(
                    out,
                    "{ind}device const uint2* _w_u2_{si} = (device const uint2*){w};\n\
                     {ind}device const half* _sc_h_{si} = (device const half*){sc};",
                    w = s.w_sym,
                    sc = s.scales_sym,
                );
                for r in 0..rps {
                    let _ = writeln!(
                        out,
                        "{ind}device const uint2* {wr}_{r} = _w_u2_{si} + {rp}_{r} * size_t(u2_per_row);\n\
                         {ind}device const half* {sr}_{r} = _sc_h_{si} + {rp}_{r} * size_t(groups_per_row);",
                        wr = s.wr_prefix,
                        sr = s.sr_prefix,
                        rp = row_idx_prefix,
                    );
                }
            }
            let _ = writeln!(
                out,
                "{ind}uint v = v_begin + lane;\n\
                 {ind}for (; v + 32u < v_end; v += 64u) {{\n\
                 {ind}    uint vb = v + 32u;\n\
                 {load_xa}{load_xb}\
                 {ind}    float4 xsa = (xa0 + xa1) + (xa2 + xa3);\n\
                 {ind}    float xsum_a = (xsa.x + xsa.y) + (xsa.z + xsa.w);\n\
                 {ind}    float4 xsb = (xb0 + xb1) + (xb2 + xb3);\n\
                 {ind}    float xsum_b = (xsb.x + xsb.y) + (xsb.z + xsb.w);\n\
                 {ind}    uint ga = v >> 1;\n\
                 {ind}    uint gb = vb >> 1;"
            );
            for (si, s) in streams.iter().enumerate() {
                for r in 0..rps {
                    let _ = writeln!(
                        out,
                        "{ind}    uint2 wa_{si}_{r} = {wr}_{r}[v], wb_{si}_{r} = {wr}_{r}[vb];\n\
                         {ind}    float da_{si}_{r} = q4_u32_dot(wa_{si}_{r}.x, xa0, xa1) + q4_u32_dot(wa_{si}_{r}.y, xa2, xa3);\n\
                         {ind}    float db_{si}_{r} = q4_u32_dot(wb_{si}_{r}.x, xb0, xb1) + q4_u32_dot(wb_{si}_{r}.y, xb2, xb3);\n\
                         {ind}    {acc}_{r} = fma(float({sr}_{r}[ga]), fma(-8.0f, xsum_a, da_{si}_{r}), {acc}_{r});\n\
                         {ind}    {acc}_{r} = fma(float({sr}_{r}[gb]), fma(-8.0f, xsum_b, db_{si}_{r}), {acc}_{r});",
                        wr = s.wr_prefix,
                        sr = s.sr_prefix,
                        acc = s.acc_prefix,
                    );
                }
            }
            let _ = writeln!(
                out,
                "{ind}}}\n\
                 {ind}for (; v < v_end; v += 32u) {{\n\
                 {load_xt}\
                 {ind}    float4 xst = (xt0 + xt1) + (xt2 + xt3);\n\
                 {ind}    float xsum = (xst.x + xst.y) + (xst.z + xst.w);\n\
                 {ind}    uint g = v >> 1;"
            );
            for (si, s) in streams.iter().enumerate() {
                for r in 0..rps {
                    let _ = writeln!(
                        out,
                        "{ind}    uint2 wt_{si}_{r} = {wr}_{r}[v];\n\
                         {ind}    float dt_{si}_{r} = q4_u32_dot(wt_{si}_{r}.x, xt0, xt1) + q4_u32_dot(wt_{si}_{r}.y, xt2, xt3);\n\
                         {ind}    {acc}_{r} = fma(float({sr}_{r}[g]), fma(-8.0f, xsum, dt_{si}_{r}), {acc}_{r});",
                        wr = s.wr_prefix,
                        sr = s.sr_prefix,
                        acc = s.acc_prefix,
                    );
                }
            }
            let _ = writeln!(out, "{ind}}}");
        }
        QuantEncoding::Mxfp8 | QuantEncoding::Fp8E4m3 | QuantEncoding::Int8 => {
            let load_xa = emit_msl_load_x_f4("xa", "v", 4, act_enc, &ind4);
            let load_xb = emit_msl_load_x_f4("xb", "vb", 4, act_enc, &ind4);
            let load_xt = emit_msl_load_x_f4("xt", "v", 4, act_enc, &ind4);
            let is_mx = weight_enc == QuantEncoding::Mxfp8;
            let dot_fn = if weight_enc == QuantEncoding::Int8 {
                "i8_u32_dot"
            } else {
                "fp8_u32_dot"
            };
            let _ = writeln!(out, "{ind}uint u4_per_row = {k_expr} >> 4;");
            emit_bounds(out, "u4_per_row");
            for (si, s) in streams.iter().enumerate() {
                let _ = writeln!(
                    out,
                    "{ind}device const uint4* _w_u4_{si} = (device const uint4*){w};",
                    w = s.w_sym,
                );
                for r in 0..rps {
                    let _ = writeln!(
                        out,
                        "{ind}device const uint4* {wr}_{r} = _w_u4_{si} + {rp}_{r} * size_t(u4_per_row);",
                        wr = s.wr_prefix,
                        rp = row_idx_prefix,
                    );
                    if is_mx {
                        let _ = writeln!(
                            out,
                            "{ind}device const uchar* {sr}_{r} = {sc} + {rp}_{r} * size_t({k_expr} >> 5);",
                            sr = s.sr_prefix,
                            sc = s.scales_sym,
                            rp = row_idx_prefix,
                        );
                    }
                }
            }
            let _ = writeln!(
                out,
                "{ind}uint v = v_begin + lane;\n\
                 {ind}for (; v + 32u < v_end; v += 64u) {{\n\
                 {ind}    uint vb = v + 32u;\n\
                 {load_xa}{load_xb}"
            );
            for (si, s) in streams.iter().enumerate() {
                for r in 0..rps {
                    let _ = writeln!(
                        out,
                        "{ind}    uint4 wa_{si}_{r} = {wr}_{r}[v], wb_{si}_{r} = {wr}_{r}[vb];\n\
                         {ind}    float da_{si}_{r} = ({dot_fn}(wa_{si}_{r}.x, xa0) + {dot_fn}(wa_{si}_{r}.y, xa1)) +\n\
                         {ind}                        ({dot_fn}(wa_{si}_{r}.z, xa2) + {dot_fn}(wa_{si}_{r}.w, xa3));\n\
                         {ind}    float db_{si}_{r} = ({dot_fn}(wb_{si}_{r}.x, xb0) + {dot_fn}(wb_{si}_{r}.y, xb1)) +\n\
                         {ind}                        ({dot_fn}(wb_{si}_{r}.z, xb2) + {dot_fn}(wb_{si}_{r}.w, xb3));",
                        wr = s.wr_prefix,
                    );
                    if is_mx {
                        let _ = writeln!(
                            out,
                            "{ind}    {acc}_{r} = fma(ue8m0_to_f32({sr}_{r}[v >> 1]), da_{si}_{r}, {acc}_{r});\n\
                             {ind}    {acc}_{r} = fma(ue8m0_to_f32({sr}_{r}[vb >> 1]), db_{si}_{r}, {acc}_{r});",
                            acc = s.acc_prefix,
                            sr = s.sr_prefix,
                        );
                    } else {
                        let _ = writeln!(
                            out,
                            "{ind}    {acc}_{r} += da_{si}_{r} + db_{si}_{r};",
                            acc = s.acc_prefix,
                        );
                    }
                }
            }
            let _ = writeln!(
                out,
                "{ind}}}\n\
                 {ind}for (; v < v_end; v += 32u) {{\n\
                 {load_xt}"
            );
            for (si, s) in streams.iter().enumerate() {
                for r in 0..rps {
                    let _ = writeln!(
                        out,
                        "{ind}    uint4 wt_{si}_{r} = {wr}_{r}[v];\n\
                         {ind}    float dt_{si}_{r} = ({dot_fn}(wt_{si}_{r}.x, xt0) + {dot_fn}(wt_{si}_{r}.y, xt1)) +\n\
                         {ind}                        ({dot_fn}(wt_{si}_{r}.z, xt2) + {dot_fn}(wt_{si}_{r}.w, xt3));",
                        wr = s.wr_prefix,
                    );
                    if is_mx {
                        let _ = writeln!(
                            out,
                            "{ind}    {acc}_{r} = fma(ue8m0_to_f32({sr}_{r}[v >> 1]), dt_{si}_{r}, {acc}_{r});",
                            acc = s.acc_prefix,
                            sr = s.sr_prefix,
                        );
                    } else {
                        let _ = writeln!(
                            out,
                            "{ind}    {acc}_{r} += dt_{si}_{r};",
                            acc = s.acc_prefix
                        );
                    }
                }
            }
            let _ = writeln!(out, "{ind}}}");
        }
        QuantEncoding::Bf16 | QuantEncoding::F16 => {
            let load_xa = emit_msl_load_x_f4("xa", "v", 2, act_enc, &ind4);
            let load_xb = emit_msl_load_x_f4("xb", "vb", 2, act_enc, &ind4);
            let load_xt = emit_msl_load_x_f4("xt", "v", 2, act_enc, &ind4);
            let cvt = if weight_enc == QuantEncoding::Bf16 {
                "bf16x4_to_f4"
            } else {
                "float4(as_type<half4>"
            };
            let cvt_end = if weight_enc == QuantEncoding::Bf16 {
                ""
            } else {
                ")"
            };
            let _ = writeln!(out, "{ind}uint u4_per_row = {k_expr} >> 3;");
            emit_bounds(out, "u4_per_row");
            for (si, s) in streams.iter().enumerate() {
                let _ = writeln!(
                    out,
                    "{ind}device const uint4* _w_u4_{si} = (device const uint4*){w};",
                    w = s.w_sym,
                );
                for r in 0..rps {
                    let _ = writeln!(
                        out,
                        "{ind}device const uint4* {wr}_{r} = _w_u4_{si} + {rp}_{r} * size_t(u4_per_row);",
                        wr = s.wr_prefix,
                        rp = row_idx_prefix,
                    );
                }
            }
            let _ = writeln!(
                out,
                "{ind}uint v = v_begin + lane;\n\
                 {ind}for (; v + 32u < v_end; v += 64u) {{\n\
                 {ind}    uint vb = v + 32u;\n\
                 {load_xa}{load_xb}"
            );
            for (si, s) in streams.iter().enumerate() {
                for r in 0..rps {
                    let _ = writeln!(
                        out,
                        "{ind}    uint4 wa_{si}_{r} = {wr}_{r}[v], wb_{si}_{r} = {wr}_{r}[vb];\n\
                         {ind}    {acc}_{r} += (dot({cvt}(wa_{si}_{r}.xy){cvt_end}, xa0) + dot({cvt}(wa_{si}_{r}.zw){cvt_end}, xa1))\n\
                         {ind}               + (dot({cvt}(wb_{si}_{r}.xy){cvt_end}, xb0) + dot({cvt}(wb_{si}_{r}.zw){cvt_end}, xb1));",
                        wr = s.wr_prefix,
                        acc = s.acc_prefix,
                    );
                }
            }
            let _ = writeln!(
                out,
                "{ind}}}\n\
                 {ind}for (; v < v_end; v += 32u) {{\n\
                 {load_xt}"
            );
            for (si, s) in streams.iter().enumerate() {
                for r in 0..rps {
                    let _ = writeln!(
                        out,
                        "{ind}    uint4 wt_{si}_{r} = {wr}_{r}[v];\n\
                         {ind}    {acc}_{r} += dot({cvt}(wt_{si}_{r}.xy){cvt_end}, xt0) + dot({cvt}(wt_{si}_{r}.zw){cvt_end}, xt1);",
                        wr = s.wr_prefix,
                        acc = s.acc_prefix,
                    );
                }
            }
            let _ = writeln!(out, "{ind}}}");
        }
        _ => {
            let load_xt = emit_msl_load_x_f4("xt", "v", 1, act_enc, &ind4);
            let _ = writeln!(out, "{ind}uint f4_per_row = {k_expr} >> 2;");
            emit_bounds(out, "f4_per_row");
            for (si, s) in streams.iter().enumerate() {
                let _ = writeln!(
                    out,
                    "{ind}device const float4* _w_f4_{si} = (device const float4*){w};",
                    w = s.w_sym,
                );
                for r in 0..rps {
                    let _ = writeln!(
                        out,
                        "{ind}device const float4* {wr}_{r} = _w_f4_{si} + {rp}_{r} * size_t(f4_per_row);",
                        wr = s.wr_prefix,
                        rp = row_idx_prefix,
                    );
                }
            }
            let _ = writeln!(
                out,
                "{ind}for (uint v = v_begin + lane; v < v_end; v += 32u) {{\n\
                 {load_xt}"
            );
            for s in streams {
                for r in 0..rps {
                    let _ = writeln!(
                        out,
                        "{ind}    {acc}_{r} += dot({wr}_{r}[v], xt0);",
                        acc = s.acc_prefix,
                        wr = s.wr_prefix,
                    );
                }
            }
            let _ = writeln!(out, "{ind}}}");
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::similar_names,
    reason = "Vectorized multi-row uint4 MSL codegen for all QuantEncoding formats."
)]
pub(super) fn emit_quant_gemv(
    out: &mut String,
    sym: &str,
    m: usize,
    k: usize,
    weight_enc: QuantEncoding,
    act_enc: QuantEncoding,
    out_enc: QuantEncoding,
    grouped_experts: Option<usize>,
    program: &KernelProgram,
    req: EpilogueRequirements,
) -> [u32; 3] {
    let sched = &program.schedule;
    let sg_count = (sched.block_threads / 32).max(1);
    let rps = sched.rows_per_warp.max(1);
    let rows_per_tg = sg_count * rps;
    let grid_x = (m as u32).div_ceil(rows_per_tg);
    let grid_y = grouped_experts.unwrap_or(1) as u32;

    let w_ty = weight_enc.metal_storage_type();
    let act_ty = act_enc.metal_storage_type();
    let effective_out = req.quantize_out.unwrap_or(out_enc);
    let out_ty = if req.split_k_atomic_add || req.weighted_scatter_add {
        "float"
    } else {
        effective_out.metal_storage_type()
    };
    let x_ptrs = emit_msl_x_ptrs(act_enc);

    let _ = writeln!(
        out,
        "struct {sym}_params {{\n\
             uint M;\n\
             uint K;\n\
         }};\n\
         \n\
         kernel void {sym}(\n\
             device const {w_ty}* w [[buffer(0)]],\n\
             device const uchar* w_scales [[buffer(1)]],\n\
             device const float* w_outer [[buffer(2)]],\n\
             device const {act_ty}* x [[buffer(3)]],\n\
             device {out_ty}* out [[buffer(4)]],\n\
             device const {act_ty}* residual [[buffer(5)]],\n\
             device const float* bias [[buffer(6)]],\n\
             constant {sym}_params& p [[buffer(7)]],\n\
             uint3 tgid [[threadgroup_position_in_grid]],\n\
             uint3 grid_dims [[threadgroups_per_grid]],\n\
             uint sg [[simdgroup_index_in_threadgroup]],\n\
             uint lane [[thread_index_in_simdgroup]]\n\
         ) {{\n\
             constexpr uint kRowsPerSg = {rps}u;\n\
             constexpr uint kSgsPerTg = {sg_count}u;\n\
             constexpr uint kDefaultM = {m}u;\n\
             constexpr uint kDefaultK = {k}u;\n\
             (void)kDefaultM; (void)kDefaultK;\n\
             uint row0 = (tgid.x * kSgsPerTg + sg) * kRowsPerSg;\n\
             if (row0 >= p.M) return;\n\
             uint k_splits = max(grid_dims.z, 1u);\n\
             uint k_split_id = tgid.z;\n\
             size_t expert_row_off = size_t(tgid.y) * size_t(p.M);\n\
         {x_ptrs}"
    );
    // Unrolled scalar row variables (no thread-local pointer arrays -> zero Metal AGX stack spills).
    for r in 0..rps {
        let _ = writeln!(
            out,
            "    bool live_{r} = (row0 + {r}u) < p.M;\n\
             float acc_{r} = 0.0f;\n\
             size_t gr_{r} = expert_row_off + size_t(live_{r} ? (row0 + {r}u) : row0);"
        );
    }

    if weight_enc == QuantEncoding::Nvfp4 {
        // 128-bit uint4 = 32 NVFP4 weights (2 x 16-elem blocks) + ushort (2 E4M3 scales);
        // reuse x0..x3 registers across low/high 16-elem halves (half live register pressure).
        let use_halfwarp =
            k <= 512 && k.is_multiple_of(32) && rps.is_multiple_of(2) && !req.split_k_atomic_add;
        if use_halfwarp {
            let rows_per_hw = rps / 2;
            let load_xl = emit_msl_load_x_f4("xl", "pr * 2u", 4, act_enc, "            ");
            let load_xh = emit_msl_load_x_f4("xh", "pr * 2u + 1u", 4, act_enc, "            ");
            let _ = writeln!(
                out,
                "    // 16-lane half-warp NVFP4 (K <= 512): 100% lane utilization + 128-bit uint4 loads.\n\
                     uint half_id = lane >> 4;\n\
                     uint sub_lane = lane & 15u;\n\
                     uint u4_per_row = p.K >> 5;\n\
                     uint p_begin = (u4_per_row * k_split_id) / k_splits;\n\
                     uint p_end = (u4_per_row * (k_split_id + 1u)) / k_splits;\n\
                     device const uint4* w_u4 = (device const uint4*)w;\n\
                     device const ushort* s_u16 = (device const ushort*)w_scales;"
            );
            for hw_r in 0..rows_per_hw {
                let r_even = hw_r * 2;
                let r_odd = hw_r * 2 + 1;
                let _ = writeln!(
                    out,
                    "    size_t hgr_{hw_r} = (half_id == 0u) ? gr_{r_even} : gr_{r_odd};\n\
                         device const uint4* hwr_{hw_r} = w_u4 + hgr_{hw_r} * size_t(u4_per_row);\n\
                         device const ushort* hsr_{hw_r} = s_u16 + hgr_{hw_r} * size_t(u4_per_row);\n\
                         float hacc_{hw_r} = 0.0f;"
                );
            }
            let _ = writeln!(
                out,
                "    for (uint pr = p_begin + sub_lane; pr < p_end; pr += 16u) {{"
            );
            for hw_r in 0..rows_per_hw {
                let _ = writeln!(
                    out,
                    "        uint4 pw_{hw_r} = hwr_{hw_r}[pr];\n\
                         ushort ps_{hw_r} = hsr_{hw_r}[pr];"
                );
            }
            let _ = writeln!(out, "        {{\n{load_xl}");
            for hw_r in 0..rows_per_hw {
                let _ = writeln!(
                    out,
                    "            hacc_{hw_r} = fma(e2m1_u32_dot(pw_{hw_r}.x, xl0, xl1) + e2m1_u32_dot(pw_{hw_r}.y, xl2, xl3), e4m3_to_f32(uchar(ps_{hw_r} & 0xffu)), hacc_{hw_r});"
                );
            }
            let _ = writeln!(out, "        }}\n        {{\n{load_xh}");
            for hw_r in 0..rows_per_hw {
                let _ = writeln!(
                    out,
                    "            hacc_{hw_r} = fma(e2m1_u32_dot(pw_{hw_r}.z, xh0, xh1) + e2m1_u32_dot(pw_{hw_r}.w, xh2, xh3), e4m3_to_f32(uchar(ps_{hw_r} >> 8)), hacc_{hw_r});"
                );
            }
            let _ = writeln!(out, "        }}\n    }}");
            // Reduce each half-warp into lane 0 of each half-warp and route back to acc_{r_even}/acc_{r_odd}
            // so the shared post-loop simd_sum produces the exact sum for every row!
            for hw_r in 0..rows_per_hw {
                let r_even = hw_r * 2;
                let r_odd = hw_r * 2 + 1;
                let _ = writeln!(
                    out,
                    "    acc_{r_even} = (half_id == 0u) ? hacc_{hw_r} : 0.0f;\n\
                         acc_{r_odd} = (half_id == 1u) ? hacc_{hw_r} : 0.0f;"
                );
            }
        } else {
            let load_xl = emit_msl_load_x_f4("xl", "pr * 2u", 4, act_enc, "            ");
            let load_xh = emit_msl_load_x_f4("xh", "pr * 2u + 1u", 4, act_enc, "            ");
            let load_xt = emit_msl_load_x_f4("xt", "u2_tail", 4, act_enc, "            ");
            let _ = writeln!(
                out,
                "    // Zero-spill NVFP4: 128-bit uint4 = 32 nibbles (2 x 16-elem blocks), ushort scales, half-reg x reuse.\n\
                     uint u4_per_row = p.K >> 5;\n\
                     uint p_begin = (u4_per_row * k_split_id) / k_splits;\n\
                     uint p_end = (u4_per_row * (k_split_id + 1u)) / k_splits;\n\
                     device const uint4* w_u4 = (device const uint4*)w;\n\
                     device const ushort* s_u16 = (device const ushort*)w_scales;"
            );
            for r in 0..rps {
                let _ = writeln!(
                    out,
                    "    device const uint4* wr_{r} = w_u4 + gr_{r} * size_t(u4_per_row);\n\
                         device const ushort* sr_{r} = s_u16 + gr_{r} * size_t(u4_per_row);"
                );
            }
            let _ = writeln!(
                out,
                "    for (uint pr = p_begin + lane; pr < p_end; pr += 32u) {{"
            );
            for r in 0..rps {
                let _ = writeln!(
                    out,
                    "        uint4 pw_{r} = wr_{r}[pr];\n\
                         ushort ps_{r} = sr_{r}[pr];"
                );
            }
            let _ = writeln!(out, "        {{\n{load_xl}");
            for r in 0..rps {
                let _ = writeln!(
                    out,
                    "            acc_{r} = fma(e2m1_u32_dot(pw_{r}.x, xl0, xl1) + e2m1_u32_dot(pw_{r}.y, xl2, xl3), e4m3_to_f32(uchar(ps_{r} & 0xffu)), acc_{r});"
                );
            }
            let _ = writeln!(out, "        }}\n        {{\n{load_xh}");
            for r in 0..rps {
                let _ = writeln!(
                    out,
                    "            acc_{r} = fma(e2m1_u32_dot(pw_{r}.z, xh0, xh1) + e2m1_u32_dot(pw_{r}.w, xh2, xh3), e4m3_to_f32(uchar(ps_{r} >> 8)), acc_{r});"
                );
            }
            let _ = writeln!(
                out,
                "        }}\n\
                     }}\n\
                     if ((p.K & 16u) != 0u && k_split_id + 1u == k_splits && lane == 0u) {{\n\
                         uint u2_per_row = p.K >> 4;\n\
                         uint u2_tail = u2_per_row - 1u;\n\
                         device const uint2* w_u2 = (device const uint2*)w;\n\
                         {{\n{load_xt}"
            );
            for r in 0..rps {
                let _ = writeln!(
                    out,
                    "            uint2 wt_{r} = w_u2[gr_{r} * size_t(u2_per_row) + u2_tail];\n\
                         float st_{r} = e4m3_to_f32(w_scales[gr_{r} * size_t(u2_per_row) + u2_tail]);\n\
                         acc_{r} = fma(e2m1_u32_dot(wt_{r}.x, xt0, xt1) + e2m1_u32_dot(wt_{r}.y, xt2, xt3), st_{r}, acc_{r});"
                );
            }
            let _ = writeln!(out, "        }}\n    }}");
        }
    } else {
        let stream = [MslDotStream {
            w_sym: "w",
            scales_sym: "w_scales",
            wr_prefix: "wr",
            sr_prefix: "sr",
            acc_prefix: "acc",
        }];
        emit_msl_dot_k_loop(
            out, weight_enc, act_enc, rps, &stream, "p.K", "gr", true, "    ",
        );
    }

    let outer_expr = if weight_enc.has_outer_scale() || req.needs_outer_scale {
        "w_outer[out_idx]"
    } else {
        "1.0f"
    };
    let epilogue_ctx = EpilogueContext {
        acc: "val",
        gate: "val",
        outer_scale: "outer_scale",
        residual_expr: "float(residual[out_idx])",
        bias_expr: "bias[out_idx]",
        scatter_weight: "1.0f",
        out_buf: "out",
        out_scale_buf: "w_scales",
        out_idx: "out_idx",
        default_out_enc: effective_out,
        indent: "            ",
    };
    let epilogue_src = emit_metal_epilogue(&program.epilogue, &epilogue_ctx);
    for r in 0..rps {
        let _ = writeln!(
            out,
            "    if (live_{r}) {{\n\
                 uint row = row0 + {r}u;\n\
                 size_t out_idx = expert_row_off + size_t(row);\n\
                 float val = simd_sum(acc_{r});\n\
                 float outer_scale = {outer_expr};\n\
                 if (lane == 0u) {{"
        );
        out.push_str(&epilogue_src);
        let _ = writeln!(out, "        }}\n    }}");
    }
    let _ = writeln!(out, "}}");
    [grid_x, grid_y, sched.split_k]
}

fn pick_msl_sg_grid(row_tiles: u32, col_tiles: u32, sg_count: u32) -> (u32, u32) {
    let mut best = (1u32, 1u32);
    let mut best_prod = 1u32;
    for sm in 1..=row_tiles {
        if !row_tiles.is_multiple_of(sm) {
            continue;
        }
        for sn in 1..=col_tiles {
            if !col_tiles.is_multiple_of(sn) {
                continue;
            }
            let prod = sm * sn;
            if prod <= sg_count
                && (prod > best_prod
                    || (prod == best_prod && sm.abs_diff(sn) < best.0.abs_diff(best.1)))
            {
                best = (sm, sn);
                best_prod = prod;
            }
        }
    }
    best
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "Emits Metal 4 MPP DEV-A x TG-B quantized GEMM with in-register cooperative_tensor epilogue."
)]
fn emit_metal4_mpp_quant_gemm(
    out: &mut String,
    weight_enc: QuantEncoding,
    act_enc: QuantEncoding,
    effective_out: QuantEncoding,
    block_threads: u32,
    sg_count: u32,
    program: &KernelProgram,
    req: EpilogueRequirements,
) {
    let ab_ty = match act_enc {
        QuantEncoding::Bf16 => "bfloat",
        _ => "half",
    };
    let ab_vec4_ty = match act_enc {
        QuantEncoding::Bf16 => "bfloat4",
        _ => "half4",
    };
    let ab_zero = match act_enc {
        QuantEncoding::Bf16 => "bfloat4(bfloat(0.0f))",
        _ => "half4(0.0h)",
    };
    let cvt_f4 = |expr: &str| match act_enc {
        QuantEncoding::Bf16 => format!("bfloat4({expr})"),
        _ => format!("half4({expr})"),
    };
    let out_ty = effective_out.metal_storage_type();
    let uses_outer = req.needs_outer_scale
        && matches!(
            weight_enc,
            QuantEncoding::Nvfp4 | QuantEncoding::Fp8E4m3 | QuantEncoding::Int8
        );

    let b_dequant_loop = match weight_enc {
        QuantEncoding::Fp8E4m3 => format!(
            "device const uchar* b_u8 = (device const uchar*)b;\n\
             (void)w_scales;\n\
             for (uint i = tid; i < kTileN * (kTileK >> 2); i += {block_threads}u) {{\n\
                 uint r = i / (kTileK >> 2);\n\
                 uint c4 = (i - r * (kTileK >> 2)) << 2;\n\
                 {ab_vec4_ty} v = {ab_zero};\n\
                 if (n0 + r < p.N) {{\n\
                     if (k0 + c4 + 3u < p.K) {{\n\
                         uint raw = *((device const uint*)(b_u8 + size_t(n0 + r) * p.K + k0 + c4));\n\
                         v = {};\n\
                     }} else {{\n\
                         float4 vf = float4(0.0f);\n\
                         if (k0 + c4 + 0u < p.K) vf.x = e4m3_to_f32(b_u8[size_t(n0 + r) * p.K + k0 + c4 + 0u]);\n\
                         if (k0 + c4 + 1u < p.K) vf.y = e4m3_to_f32(b_u8[size_t(n0 + r) * p.K + k0 + c4 + 1u]);\n\
                         if (k0 + c4 + 2u < p.K) vf.z = e4m3_to_f32(b_u8[size_t(n0 + r) * p.K + k0 + c4 + 2u]);\n\
                         if (k0 + c4 + 3u < p.K) vf.w = e4m3_to_f32(b_u8[size_t(n0 + r) * p.K + k0 + c4 + 3u]);\n\
                         v = {};\n\
                     }}\n\
                 }}\n\
                 *((threadgroup {ab_vec4_ty}*)(b_tg + r * kTileK + c4)) = v;\n\
             }}",
            cvt_f4("decode_e4m3x4_f4(raw)"),
            cvt_f4("vf")
        ),
        QuantEncoding::Mxfp8 => format!(
            "device const uchar* b_u8 = (device const uchar*)b;\n\
             for (uint i = tid; i < kTileN * (kTileK >> 2); i += {block_threads}u) {{\n\
                 uint r = i / (kTileK >> 2);\n\
                 uint c4 = (i - r * (kTileK >> 2)) << 2;\n\
                 {ab_vec4_ty} v = {ab_zero};\n\
                 if (n0 + r < p.N && k0 + c4 + 3u < p.K) {{\n\
                     uint raw = *((device const uint*)(b_u8 + size_t(n0 + r) * p.K + k0 + c4));\n\
                     float sc = ue8m0_to_f32(w_scales[size_t(n0 + r) * (p.K >> 5) + ((k0 + c4) >> 5)]);\n\
                     v = {};\n\
                 }}\n\
                 *((threadgroup {ab_vec4_ty}*)(b_tg + r * kTileK + c4)) = v;\n\
             }}",
            cvt_f4("decode_e4m3x4_f4(raw) * sc")
        ),
        QuantEncoding::Nvfp4 => format!(
            "device const uchar* b_u8 = (device const uchar*)b;\n\
             for (uint i = tid; i < kTileN * (kTileK >> 3); i += {block_threads}u) {{\n\
                 uint r = i / (kTileK >> 3);\n\
                 uint c8 = (i - r * (kTileK >> 3)) << 3;\n\
                 {ab_vec4_ty} v0 = {ab_zero};\n\
                 {ab_vec4_ty} v1 = {ab_zero};\n\
                 if (n0 + r < p.N && k0 + c8 + 7u < p.K) {{\n\
                     uint pk = *((device const uint*)(b_u8 + size_t(n0 + r) * (p.K >> 1) + ((k0 + c8) >> 1)));\n\
                     float sc = e4m3_to_f32(w_scales[size_t(n0 + r) * (p.K >> 4) + ((k0 + c8) >> 4)]);\n\
                     v0 = {};\n\
                     v1 = {};\n\
                 }}\n\
                 *((threadgroup {ab_vec4_ty}*)(b_tg + r * kTileK + c8)) = v0;\n\
                 *((threadgroup {ab_vec4_ty}*)(b_tg + r * kTileK + c8 + 4u)) = v1;\n\
             }}",
            cvt_f4("e2m1_nib4(uint4(pk, pk >> 4u, pk >> 8u, pk >> 12u)) * sc"),
            cvt_f4("e2m1_nib4(uint4(pk >> 16u, pk >> 20u, pk >> 24u, pk >> 28u)) * sc")
        ),
        QuantEncoding::Int4G64 => format!(
            "device const uchar* b_u8 = (device const uchar*)b;\n\
             device const half2* sb_ptr = (device const half2*)w_scales;\n\
             for (uint i = tid; i < kTileN * (kTileK >> 3); i += {block_threads}u) {{\n\
                 uint r = i / (kTileK >> 3);\n\
                 uint c8 = (i - r * (kTileK >> 3)) << 3;\n\
                 {ab_vec4_ty} v0 = {ab_zero};\n\
                 {ab_vec4_ty} v1 = {ab_zero};\n\
                 if (n0 + r < p.N && k0 + c8 + 7u < p.K) {{\n\
                     uint pk = *((device const uint*)(b_u8 + size_t(n0 + r) * (p.K >> 1) + ((k0 + c8) >> 1)));\n\
                     half2 sb = sb_ptr[size_t(n0 + r) * (p.K >> 6) + ((k0 + c8) >> 6)];\n\
                     float sc = float(sb.x);\n\
                     float bs = float(sb.y);\n\
                     float4 q0 = float4(float(pk & 0xfu), float((pk >> 4u) & 0xfu), float((pk >> 8u) & 0xfu), float((pk >> 12u) & 0xfu));\n\
                     float4 q1 = float4(float((pk >> 16u) & 0xfu), float((pk >> 20u) & 0xfu), float((pk >> 24u) & 0xfu), float(pk >> 28u));\n\
                     v0 = {};\n\
                     v1 = {};\n\
                 }}\n\
                 *((threadgroup {ab_vec4_ty}*)(b_tg + r * kTileK + c8)) = v0;\n\
                 *((threadgroup {ab_vec4_ty}*)(b_tg + r * kTileK + c8 + 4u)) = v1;\n\
             }}",
            cvt_f4("fma(q0, sc, bs)"),
            cvt_f4("fma(q1, sc, bs)")
        ),
        QuantEncoding::Int4G32 => format!(
            "device const uchar* b_u8 = (device const uchar*)b;\n\
             device const half* sc_ptr = (device const half*)w_scales;\n\
             for (uint i = tid; i < kTileN * (kTileK >> 3); i += {block_threads}u) {{\n\
                 uint r = i / (kTileK >> 3);\n\
                 uint c8 = (i - r * (kTileK >> 3)) << 3;\n\
                 {ab_vec4_ty} v0 = {ab_zero};\n\
                 {ab_vec4_ty} v1 = {ab_zero};\n\
                 if (n0 + r < p.N && k0 + c8 + 7u < p.K) {{\n\
                     uint pk = *((device const uint*)(b_u8 + size_t(n0 + r) * (p.K >> 1) + ((k0 + c8) >> 1)));\n\
                     float sc = float(sc_ptr[size_t(n0 + r) * (p.K >> 5) + ((k0 + c8) >> 5)]);\n\
                     float4 q0 = float4(float(pk & 0xfu), float((pk >> 4u) & 0xfu), float((pk >> 8u) & 0xfu), float((pk >> 12u) & 0xfu)) - 8.0f;\n\
                     float4 q1 = float4(float((pk >> 16u) & 0xfu), float((pk >> 20u) & 0xfu), float((pk >> 24u) & 0xfu), float(pk >> 28u)) - 8.0f;\n\
                     v0 = {};\n\
                     v1 = {};\n\
                 }}\n\
                 *((threadgroup {ab_vec4_ty}*)(b_tg + r * kTileK + c8)) = v0;\n\
                 *((threadgroup {ab_vec4_ty}*)(b_tg + r * kTileK + c8 + 4u)) = v1;\n\
             }}",
            cvt_f4("q0 * sc"),
            cvt_f4("q1 * sc")
        ),
        _ => String::new(),
    };

    let mut epilogue_ops_src = String::new();
    for op in &program.epilogue {
        match *op {
            crate::dsl::epilogue::EpilogueOp::ScaleOuter if uses_outer => {
                let _ = writeln!(
                    epilogue_ops_src,
                    "            if (col < p.N) val *= w_outer[col];"
                );
            }
            crate::dsl::epilogue::EpilogueOp::AddResidual => {
                let _ = writeln!(
                    epilogue_ops_src,
                    "            if (row < p.M && col < p.N) val += float(residual[size_t(row) * p.N + col]);"
                );
            }
            crate::dsl::epilogue::EpilogueOp::Silu => {
                let _ = writeln!(epilogue_ops_src, "            val = silu_f32(val);");
            }
            crate::dsl::epilogue::EpilogueOp::Gelu => {
                let _ = writeln!(epilogue_ops_src, "            val = gelu_f32(val);");
            }
            crate::dsl::epilogue::EpilogueOp::Relu2 => {
                let _ = writeln!(
                    epilogue_ops_src,
                    "            float _r = max(val, 0.0f); val = _r * _r;"
                );
            }
            crate::dsl::epilogue::EpilogueOp::Clamp { min, max } => {
                let _ = writeln!(
                    epilogue_ops_src,
                    "            val = clamp(val, {min:?}f, {max:?}f);"
                );
            }
            _ => {}
        }
    }

    let _ = writeln!(
        out,
        "#if SIPHON_HAS_METAL4_MPP\n\
         (void)sg; (void)kStrideA; (void)kStrideB;"
    );
    if !req.needs_residual {
        let _ = writeln!(out, "    (void)residual;");
    }
    if !uses_outer {
        let _ = writeln!(out, "    (void)w_outer;");
    }
    let _ = writeln!(
        out,
        "    threadgroup {ab_ty} b_tg[kTileN * kTileK];\n\
         tensor<device {ab_ty}, dextents<int32_t, 2>, tensor_inline> tA(const_cast<device {ab_ty}*>((device const {ab_ty}*)a), dextents<int32_t, 2>(int32_t(p.K), int32_t(p.M)));\n\
         tensor<threadgroup {ab_ty}, dextents<int32_t, 2>, tensor_inline> tB(b_tg, dextents<int32_t, 2>(int32_t(kTileK), int32_t(kTileN)));\n\
         tensor<device {out_ty}, dextents<int32_t, 2>, tensor_inline> tC((device {out_ty}*)out, dextents<int32_t, 2>(int32_t(p.N), int32_t(p.M)));\n\
         constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(\n\
             int(kTileM), int(kTileN), int(kTileK),\n\
             false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);\n\
         mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroups<{sg_count}>> mm_op;\n\
         auto mA0 = tA.slice(0, int32_t(m0));\n\
         auto cT = mm_op.get_destination_cooperative_tensor<decltype(mA0), decltype(tB), float>();\n\
         #pragma clang loop unroll(full)\n\
         for (uint16_t i = 0; i < cT.get_capacity(); ++i) {{\n\
             if (cT.is_valid_element(i)) cT[i] = 0.0f;\n\
         }}\n\
         for (uint k0 = 0u; k0 < p.K; k0 += kTileK) {{\n\
             {b_dequant_loop}\n\
             threadgroup_barrier(mem_flags::mem_threadgroup);\n\
             auto mA = tA.slice(int32_t(k0), int32_t(m0));\n\
             mm_op.run(mA, tB, cT);\n\
             threadgroup_barrier(mem_flags::mem_threadgroup);\n\
         }}"
    );

    if !epilogue_ops_src.is_empty() {
        let _ = writeln!(
            out,
            "    #pragma clang loop unroll(full)\n\
             for (uint16_t i = 0; i < cT.get_capacity(); ++i) {{\n\
                 if (cT.is_valid_element(i)) {{\n\
                     auto idx = cT.get_multidimensional_index(i);\n\
                     uint col = n0 + uint(idx[0]);\n\
                     uint row = m0 + uint(idx[1]);\n\
                     (void)row; (void)col;\n\
                     float val = cT[i];\n\
                     {epilogue_ops_src}\
                     cT[i] = val;\n\
                 }}\n\
             }}"
        );
    }

    if effective_out == QuantEncoding::F32 {
        let _ = writeln!(
            out,
            "    auto mC = tC.slice(int32_t(n0), int32_t(m0));\n\
             cT.store(mC);"
        );
    } else {
        let _ = writeln!(
            out,
            "    auto cOut = mm_op.get_destination_cooperative_tensor<decltype(mA0), decltype(tB), {out_ty}>();\n\
             #pragma clang loop unroll(full)\n\
             for (uint16_t i = 0; i < cT.get_capacity(); ++i) {{\n\
                 if (cT.is_valid_element(i)) cOut[i] = {out_ty}(cT[i]);\n\
             }}\n\
             auto mC = tC.slice(int32_t(n0), int32_t(m0));\n\
             cOut.store(mC);"
        );
    }
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "Passes unpacked KernelBody::TiledGemm fields directly for scalar-unrolled vectorized & W4A16/W8A16 MSL simdgroup_matrix codegen."
)]
pub(super) fn emit_tiled_gemm(
    out: &mut String,
    sym: &str,
    m: usize,
    n: usize,
    k: usize,
    weight_enc: QuantEncoding,
    act_enc: QuantEncoding,
    out_enc: QuantEncoding,
    trans_a: bool,
    trans_b: bool,
    accumulate: bool,
    program: &KernelProgram,
    req: EpilogueRequirements,
) -> [u32; 3] {
    if trans_a || !trans_b || accumulate {
        return emit_tiled_gemm_general(
            out, sym, m, n, k, weight_enc, act_enc, out_enc, trans_a, trans_b, accumulate, program,
        );
    }
    let sched = &program.schedule;
    let tm = (sched.tile_m.clamp(16, 128) / 8) * 8;
    let tn = (sched.tile_n.clamp(16, 64) / 8) * 8;
    let tk = (sched.tile_k.clamp(16, 32) / 8) * 8;
    let grid_x = (n as u32).div_ceil(tn);
    let grid_y = (m as u32).div_ceil(tm);

    let act_ty = act_enc.metal_storage_type();
    let w_ty = weight_enc.metal_storage_type();
    let effective_out = req.quantize_out.unwrap_or(out_enc);
    let out_ty = effective_out.metal_storage_type();
    let is_quant_weight = matches!(
        weight_enc,
        QuantEncoding::Nvfp4
            | QuantEncoding::Int4G64
            | QuantEncoding::Int4G32
            | QuantEncoding::Fp8E4m3
            | QuantEncoding::Mxfp8
    );
    let use_simdgroup = sched.mma == MmaInst::MetalSimdgroup8x8 || is_quant_weight;
    let sg_count = (sched.block_threads / 32).max(1);
    let (sg_m, sg_n) = pick_msl_sg_grid(tm / 8, tn / 8, sg_count);
    let sub_m = (tm / 8) / sg_m;
    let sub_n = (tn / 8) / sg_n;
    let active_sgs = sg_m * sg_n;

    let a_load_fn = msl_load_fn(act_enc);
    let b_load_fn = msl_load_fn(weight_enc);
    // Both a_tile [kTileM, kTileK] and b_tile [kTileN, kTileK] are stored K-contiguous so
    // global memory loads on BOTH A and B (including quantized W4/W8) are 100% coalesced,
    // while Apple GPU Matrix Units perform the transpose on b_tile for free in simdgroup_load.
    let stride_a = tk + 8;
    let stride_b = tk + 8;
    let use_half_ab = use_simdgroup
        && (!matches!(act_enc, QuantEncoding::F32) || !matches!(weight_enc, QuantEncoding::F32));
    let ab_ty = if use_half_ab { "half" } else { "float" };
    let ab_vec4_ty = if use_half_ab { "half4" } else { "float4" };
    let ab_mat_ty = if use_simdgroup && use_half_ab {
        "simdgroup_half8x8"
    } else {
        "simdgroup_float8x8"
    };

    let quant_extra_args = if is_quant_weight || req.needs_outer_scale {
        ",\n    device const uchar* w_scales [[buffer(5)]],\n    device const float* w_outer [[buffer(6)]]"
    } else {
        ""
    };

    let can_use_mpp_dense = !is_quant_weight
        && !req.needs_residual
        && program.epilogue.is_empty()
        && matches!(
            (act_enc, weight_enc, effective_out),
            (
                QuantEncoding::F16,
                QuantEncoding::F16,
                QuantEncoding::F16 | QuantEncoding::F32
            ) | (
                QuantEncoding::Bf16,
                QuantEncoding::Bf16,
                QuantEncoding::Bf16 | QuantEncoding::F32
            ) | (QuantEncoding::F32, QuantEncoding::F32, QuantEncoding::F32)
                | (
                    QuantEncoding::Int8,
                    QuantEncoding::Int8,
                    QuantEncoding::F32
                        | QuantEncoding::F16
                        | QuantEncoding::Bf16
                        | QuantEncoding::I32
                )
        );
    let can_use_mpp_quant = is_quant_weight
        && use_simdgroup
        && matches!(act_enc, QuantEncoding::F16 | QuantEncoding::Bf16)
        && matches!(
            effective_out,
            QuantEncoding::F16 | QuantEncoding::Bf16 | QuantEncoding::F32
        )
        && !req.needs_bias
        && !req.needs_gate
        && !req.weighted_scatter_add
        && !req.split_k_atomic_add;
    let can_use_mpp = can_use_mpp_dense || can_use_mpp_quant;
    let mpp_elem_ty = match act_enc {
        QuantEncoding::Bf16 => "bfloat",
        QuantEncoding::F32 => "float",
        QuantEncoding::Int8 => "int8_t",
        _ => "half",
    };

    let _ = writeln!(
        out,
        "struct {sym}_params {{\n\
             uint M;\n\
             uint N;\n\
             uint K;\n\
         }};\n\
         \n\
         kernel void {sym}(\n\
             device const {act_ty}* a [[buffer(0)]],\n\
             device const {w_ty}* b [[buffer(1)]],\n\
             device {out_ty}* out [[buffer(2)]],\n\
             device const {act_ty}* residual [[buffer(3)]],\n\
             constant {sym}_params& p [[buffer(4)]]{quant_extra_args},\n\
             uint2 tgid [[threadgroup_position_in_grid]],\n\
             uint tid [[thread_index_in_threadgroup]],\n\
             uint sg [[simdgroup_index_in_threadgroup]],\n\
             uint lane [[thread_index_in_simdgroup]]\n\
         ) {{\n\
             constexpr uint kTileM = {tm}u;\n\
             constexpr uint kTileN = {tn}u;\n\
             constexpr uint kTileK = {tk}u;\n\
             constexpr uint kStrideA = {stride_a}u;\n\
             constexpr uint kStrideB = {stride_b}u;\n\
             constexpr uint kDefaultM = {m}u;\n\
             constexpr uint kDefaultN = {n}u;\n\
             constexpr uint kDefaultK = {k}u;\n\
             (void)kDefaultM; (void)kDefaultN; (void)kDefaultK; (void)lane;\n\
             uint m0 = tgid.y * kTileM;\n\
             uint n0 = tgid.x * kTileN;"
    );
    if can_use_mpp_dense {
        let int8_float_out = act_enc == QuantEncoding::Int8
            && weight_enc == QuantEncoding::Int8
            && effective_out != QuantEncoding::I32;
        let run_stmt = if int8_float_out {
            format!(
                "auto cInt = mm_op.get_destination_cooperative_tensor<decltype(mA), decltype(mB), int32_t>();\n\
                 mm_op.run(mA, mB, cInt);\n\
                 auto cOut = mm_op.get_destination_cooperative_tensor<decltype(mA), decltype(mB), {out_ty}>();\n\
                 #pragma clang loop unroll(full)\n\
                 for (uint16_t i = 0; i < cInt.get_capacity(); ++i) {{ if (cInt.is_valid_element(i)) cOut[i] = {out_ty}(float(cInt[i])); }}\n\
                 cOut.store(mC);"
            )
        } else {
            "mm_op.run(mA, mB, mC);".to_owned()
        };
        let _ = writeln!(
            out,
            "#if SIPHON_HAS_METAL4_MPP\n\
                 (void)residual; (void)tid; (void)sg; (void)kTileK; (void)kStrideA; (void)kStrideB;\n\
                 tensor<device {mpp_elem_ty}, dextents<int32_t, 2>, tensor_inline> tA(const_cast<device {mpp_elem_ty}*>((device const {mpp_elem_ty}*)a), dextents<int32_t, 2>(int32_t(p.K), int32_t(p.M)));\n\
                 tensor<device {mpp_elem_ty}, dextents<int32_t, 2>, tensor_inline> tB(const_cast<device {mpp_elem_ty}*>((device const {mpp_elem_ty}*)b), dextents<int32_t, 2>(int32_t(p.K), int32_t(p.N)));\n\
                 tensor<device {out_ty}, dextents<int32_t, 2>, tensor_inline> tC((device {out_ty}*)out, dextents<int32_t, 2>(int32_t(p.N), int32_t(p.M)));\n\
                 constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(\n\
                     int(kTileM), int(kTileN), static_cast<int>(metal::dynamic_extent),\n\
                     false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply);\n\
                 mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroups<{sg_count}>> mm_op;\n\
                 auto mA = tA.slice(0, int32_t(m0));\n\
                 auto mB = tB.slice(0, int32_t(n0));\n\
                 auto mC = tC.slice(int32_t(n0), int32_t(m0));\n\
                 {run_stmt}\n\
             #else\n\
                 threadgroup {ab_ty} a_tile[kTileM * kStrideA];\n\
                 threadgroup {ab_ty} b_tile[kTileN * kStrideB];"
        );
    } else if can_use_mpp_quant {
        emit_metal4_mpp_quant_gemm(
            out,
            weight_enc,
            act_enc,
            effective_out,
            sched.block_threads,
            sg_count,
            program,
            req,
        );
        let _ = writeln!(
            out,
            "#else\n\
                 threadgroup {ab_ty} a_tile[kTileM * kStrideA];\n\
                 threadgroup {ab_ty} b_tile[kTileN * kStrideB];"
        );
    } else {
        let _ = writeln!(
            out,
            "    threadgroup {ab_ty} a_tile[kTileM * kStrideA];\n\
                 threadgroup {ab_ty} b_tile[kTileN * kStrideB];"
        );
    }

    if use_simdgroup {
        let a_vec4_load = match act_enc {
            QuantEncoding::Bf16 => format!(
                "{ab_vec4_ty}(bf16x4_to_f4(*((device const uint2*)(a + size_t(m0 + r) * p.K + k0 + c4))))"
            ),
            QuantEncoding::F16 => format!(
                "{ab_vec4_ty}(*((device const half4*)(a + size_t(m0 + r) * p.K + k0 + c4)))"
            ),
            QuantEncoding::F32 => format!(
                "{ab_vec4_ty}(*((device const float4*)(a + size_t(m0 + r) * p.K + k0 + c4)))"
            ),
            _ => format!(
                "{ab_vec4_ty}({a_load_fn}(a[size_t(m0 + r) * p.K + k0 + c4]), \
                              {a_load_fn}(a[size_t(m0 + r) * p.K + k0 + c4 + 1u]), \
                              {a_load_fn}(a[size_t(m0 + r) * p.K + k0 + c4 + 2u]), \
                              {a_load_fn}(a[size_t(m0 + r) * p.K + k0 + c4 + 3u]))"
            ),
        };
        let b_tile_load = match weight_enc {
            QuantEncoding::Bf16 => format!(
                "if (n0 + kTileN <= p.N && k0 + kTileK <= p.K && (p.K & 3u) == 0u) {{\n\
                     for (uint i = tid; i < kTileN * (kTileK >> 2); i += {}u) {{\n\
                         uint r = i / (kTileK >> 2);\n\
                         uint c4 = (i - r * (kTileK >> 2)) << 2;\n\
                         *((threadgroup {ab_vec4_ty}*)(b_tile + r * kStrideB + c4)) = {ab_vec4_ty}(bf16x4_to_f4(*((device const uint2*)(b + size_t(n0 + r) * p.K + k0 + c4))));\n\
                     }}\n\
                 }} else {{\n\
                     for (uint i = tid; i < kTileN * kTileK; i += {}u) {{\n\
                         uint r = i / kTileK;\n\
                         uint c = i - r * kTileK;\n\
                         float v = (n0 + r < p.N && k0 + c < p.K) ? float(b[size_t(n0 + r) * p.K + k0 + c]) : 0.0f;\n\
                         b_tile[r * kStrideB + c] = {ab_ty}(v);\n\
                     }}\n\
                 }}",
                sched.block_threads, sched.block_threads
            ),
            QuantEncoding::F16 => format!(
                "if (n0 + kTileN <= p.N && k0 + kTileK <= p.K && (p.K & 3u) == 0u) {{\n\
                     for (uint i = tid; i < kTileN * (kTileK >> 2); i += {}u) {{\n\
                         uint r = i / (kTileK >> 2);\n\
                         uint c4 = (i - r * (kTileK >> 2)) << 2;\n\
                         *((threadgroup {ab_vec4_ty}*)(b_tile + r * kStrideB + c4)) = {ab_vec4_ty}(*((device const half4*)(b + size_t(n0 + r) * p.K + k0 + c4)));\n\
                     }}\n\
                 }} else {{\n\
                     for (uint i = tid; i < kTileN * kTileK; i += {}u) {{\n\
                         uint r = i / kTileK;\n\
                         uint c = i - r * kTileK;\n\
                         float v = (n0 + r < p.N && k0 + c < p.K) ? float(b[size_t(n0 + r) * p.K + k0 + c]) : 0.0f;\n\
                         b_tile[r * kStrideB + c] = {ab_ty}(v);\n\
                     }}\n\
                 }}",
                sched.block_threads, sched.block_threads
            ),
            QuantEncoding::F32 => format!(
                "if (n0 + kTileN <= p.N && k0 + kTileK <= p.K && (p.K & 3u) == 0u) {{\n\
                     for (uint i = tid; i < kTileN * (kTileK >> 2); i += {}u) {{\n\
                         uint r = i / (kTileK >> 2);\n\
                         uint c4 = (i - r * (kTileK >> 2)) << 2;\n\
                         *((threadgroup {ab_vec4_ty}*)(b_tile + r * kStrideB + c4)) = {ab_vec4_ty}(*((device const float4*)(b + size_t(n0 + r) * p.K + k0 + c4)));\n\
                     }}\n\
                 }} else {{\n\
                     for (uint i = tid; i < kTileN * kTileK; i += {}u) {{\n\
                         uint r = i / kTileK;\n\
                         uint c = i - r * kTileK;\n\
                         float v = (n0 + r < p.N && k0 + c < p.K) ? b[size_t(n0 + r) * p.K + k0 + c] : 0.0f;\n\
                         b_tile[r * kStrideB + c] = {ab_ty}(v);\n\
                     }}\n\
                 }}",
                sched.block_threads, sched.block_threads
            ),
            QuantEncoding::Fp8E4m3 => format!(
                "device const uchar* b_u8 = (device const uchar*)b;\n\
                 (void)w_scales; (void)w_outer;\n\
                 for (uint i = tid; i < kTileN * (kTileK >> 2); i += {}u) {{\n\
                     uint r = i / (kTileK >> 2);\n\
                     uint c4 = (i - r * (kTileK >> 2)) << 2;\n\
                     {ab_vec4_ty} v = {ab_vec4_ty}(0.0f);\n\
                     if (n0 + r < p.N && k0 + c4 + 3u < p.K) {{\n\
                         uint raw = *((device const uint*)(b_u8 + size_t(n0 + r) * p.K + k0 + c4));\n\
                         v = {ab_vec4_ty}(decode_e4m3x4_f4(raw));\n\
                     }} else if (n0 + r < p.N) {{\n\
                         float4 vf = float4(0.0f);\n\
                         if (k0 + c4 + 0u < p.K) vf.x = e4m3_to_f32(b_u8[size_t(n0 + r) * p.K + k0 + c4 + 0u]);\n\
                         if (k0 + c4 + 1u < p.K) vf.y = e4m3_to_f32(b_u8[size_t(n0 + r) * p.K + k0 + c4 + 1u]);\n\
                         if (k0 + c4 + 2u < p.K) vf.z = e4m3_to_f32(b_u8[size_t(n0 + r) * p.K + k0 + c4 + 2u]);\n\
                         if (k0 + c4 + 3u < p.K) vf.w = e4m3_to_f32(b_u8[size_t(n0 + r) * p.K + k0 + c4 + 3u]);\n\
                         v = {ab_vec4_ty}(vf);\n\
                     }}\n\
                     *((threadgroup {ab_vec4_ty}*)(b_tile + r * kStrideB + c4)) = v;\n\
                 }}",
                sched.block_threads
            ),
            QuantEncoding::Mxfp8 => format!(
                "device const uchar* b_u8 = (device const uchar*)b;\n\
                 (void)w_outer;\n\
                 for (uint i = tid; i < kTileN * (kTileK >> 2); i += {}u) {{\n\
                     uint r = i / (kTileK >> 2);\n\
                     uint c4 = (i - r * (kTileK >> 2)) << 2;\n\
                     {ab_vec4_ty} v = {ab_vec4_ty}(0.0f);\n\
                     if (n0 + r < p.N && k0 + c4 + 3u < p.K) {{\n\
                         uint raw = *((device const uint*)(b_u8 + size_t(n0 + r) * p.K + k0 + c4));\n\
                         float sc = ue8m0_to_f32(w_scales[size_t(n0 + r) * (p.K >> 5) + ((k0 + c4) >> 5)]);\n\
                         v = {ab_vec4_ty}(decode_e4m3x4_f4(raw) * sc);\n\
                     }}\n\
                     *((threadgroup {ab_vec4_ty}*)(b_tile + r * kStrideB + c4)) = v;\n\
                 }}",
                sched.block_threads
            ),
            QuantEncoding::Nvfp4 => format!(
                "device const uchar* b_u8 = (device const uchar*)b;\n\
                 for (uint i = tid; i < kTileN * (kTileK >> 3); i += {}u) {{\n\
                     uint r = i / (kTileK >> 3);\n\
                     uint c8 = (i - r * (kTileK >> 3)) << 3;\n\
                     {ab_vec4_ty} v0 = {ab_vec4_ty}(0.0f);\n\
                     {ab_vec4_ty} v1 = {ab_vec4_ty}(0.0f);\n\
                     if (n0 + r < p.N && k0 + c8 + 7u < p.K) {{\n\
                         uint pk = *((device const uint*)(b_u8 + size_t(n0 + r) * (p.K >> 1) + ((k0 + c8) >> 1)));\n\
                         float sc = e4m3_to_f32(w_scales[size_t(n0 + r) * (p.K >> 4) + ((k0 + c8) >> 4)]);\n\
                         v0 = {ab_vec4_ty}(e2m1_nib4(uint4(pk, pk >> 4u, pk >> 8u, pk >> 12u)) * sc);\n\
                         v1 = {ab_vec4_ty}(e2m1_nib4(uint4(pk >> 16u, pk >> 20u, pk >> 24u, pk >> 28u)) * sc);\n\
                     }}\n\
                     *((threadgroup {ab_vec4_ty}*)(b_tile + r * kStrideB + c8)) = v0;\n\
                     *((threadgroup {ab_vec4_ty}*)(b_tile + r * kStrideB + c8 + 4u)) = v1;\n\
                 }}",
                sched.block_threads
            ),
            QuantEncoding::Int4G64 => format!(
                "device const uchar* b_u8 = (device const uchar*)b;\n\
                 device const half2* sb_ptr = (device const half2*)w_scales;\n\
                 (void)w_outer;\n\
                 for (uint i = tid; i < kTileN * (kTileK >> 3); i += {}u) {{\n\
                     uint r = i / (kTileK >> 3);\n\
                     uint c8 = (i - r * (kTileK >> 3)) << 3;\n\
                     {ab_vec4_ty} v0 = {ab_vec4_ty}(0.0f);\n\
                     {ab_vec4_ty} v1 = {ab_vec4_ty}(0.0f);\n\
                     if (n0 + r < p.N && k0 + c8 + 7u < p.K) {{\n\
                         uint pk = *((device const uint*)(b_u8 + size_t(n0 + r) * (p.K >> 1) + ((k0 + c8) >> 1)));\n\
                         half2 sb = sb_ptr[size_t(n0 + r) * (p.K >> 6) + ((k0 + c8) >> 6)];\n\
                         float sc = float(sb.x);\n\
                         float bs = float(sb.y);\n\
                         float4 q0 = float4(float(pk & 0xfu), float((pk >> 4u) & 0xfu), float((pk >> 8u) & 0xfu), float((pk >> 12u) & 0xfu));\n\
                         float4 q1 = float4(float((pk >> 16u) & 0xfu), float((pk >> 20u) & 0xfu), float((pk >> 24u) & 0xfu), float(pk >> 28u));\n\
                         v0 = {ab_vec4_ty}(fma(q0, sc, bs));\n\
                         v1 = {ab_vec4_ty}(fma(q1, sc, bs));\n\
                     }}\n\
                     *((threadgroup {ab_vec4_ty}*)(b_tile + r * kStrideB + c8)) = v0;\n\
                     *((threadgroup {ab_vec4_ty}*)(b_tile + r * kStrideB + c8 + 4u)) = v1;\n\
                 }}",
                sched.block_threads
            ),
            QuantEncoding::Int4G32 => format!(
                "device const uchar* b_u8 = (device const uchar*)b;\n\
                 device const half* sc_ptr = (device const half*)w_scales;\n\
                 (void)w_outer;\n\
                 for (uint i = tid; i < kTileN * (kTileK >> 3); i += {}u) {{\n\
                     uint r = i / (kTileK >> 3);\n\
                     uint c8 = (i - r * (kTileK >> 3)) << 3;\n\
                     {ab_vec4_ty} v0 = {ab_vec4_ty}(0.0f);\n\
                     {ab_vec4_ty} v1 = {ab_vec4_ty}(0.0f);\n\
                     if (n0 + r < p.N && k0 + c8 + 7u < p.K) {{\n\
                         uint pk = *((device const uint*)(b_u8 + size_t(n0 + r) * (p.K >> 1) + ((k0 + c8) >> 1)));\n\
                         float sc = float(sc_ptr[size_t(n0 + r) * (p.K >> 5) + ((k0 + c8) >> 5)]);\n\
                         float4 q0 = float4(float(pk & 0xfu), float((pk >> 4u) & 0xfu), float((pk >> 8u) & 0xfu), float((pk >> 12u) & 0xfu)) - 8.0f;\n\
                         float4 q1 = float4(float((pk >> 16u) & 0xfu), float((pk >> 20u) & 0xfu), float((pk >> 24u) & 0xfu), float(pk >> 28u)) - 8.0f;\n\
                         v0 = {ab_vec4_ty}(q0 * sc);\n\
                         v1 = {ab_vec4_ty}(q1 * sc);\n\
                     }}\n\
                     *((threadgroup {ab_vec4_ty}*)(b_tile + r * kStrideB + c8)) = v0;\n\
                     *((threadgroup {ab_vec4_ty}*)(b_tile + r * kStrideB + c8 + 4u)) = v1;\n\
                 }}",
                sched.block_threads
            ),
            _ => format!(
                "for (uint i = tid; i < kTileN * kTileK; i += {}u) {{\n\
                     uint r = i / kTileK;\n\
                     uint c = i - r * kTileK;\n\
                     float v = (n0 + r < p.N && k0 + c < p.K) ? {b_load_fn}(b[size_t(n0 + r) * p.K + k0 + c]) : 0.0f;\n\
                     b_tile[r * kStrideB + c] = {ab_ty}(v);\n\
                 }}",
                sched.block_threads
            ),
        };

        let _ = writeln!(
            out,
            "    constexpr uint kSgM = {sg_m}u;\n\
             constexpr uint kSgN = {sg_n}u;\n\
             constexpr uint kSubM = {sub_m}u;\n\
             constexpr uint kSubN = {sub_n}u;\n\
             (void)kSgM; (void)kSubM; (void)kSubN;\n\
             threadgroup float sg_out[{active_sgs}u * 64u];\n\
             uint sg_r0 = (sg / kSgN) * (kSubM * 8u);\n\
             uint sg_c0 = (sg % kSgN) * (kSubN * 8u);"
        );
        // Scalar-unrolled simdgroup accumulators (zero local arrays -> zero Apple AGX register spills).
        for mi in 0..sub_m {
            for ni in 0..sub_n {
                let _ = writeln!(
                    out,
                    "    simdgroup_float8x8 acc_{mi}_{ni} = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);"
                );
            }
        }
        let _ = writeln!(
            out,
            "    for (uint k0 = 0u; k0 < p.K; k0 += kTileK) {{\n\
                 if (m0 + kTileM <= p.M && k0 + kTileK <= p.K && (p.K & 3u) == 0u) {{\n\
                     for (uint i = tid; i < kTileM * (kTileK >> 2); i += {}u) {{\n\
                         uint r = i / (kTileK >> 2);\n\
                         uint c4 = (i - r * (kTileK >> 2)) << 2;\n\
                         *((threadgroup {ab_vec4_ty}*)(a_tile + r * kStrideA + c4)) = {a_vec4_load};\n\
                     }}\n\
                 }} else {{\n\
                     for (uint i = tid; i < kTileM * kTileK; i += {}u) {{\n\
                         uint r = i / kTileK;\n\
                         uint c = i - r * kTileK;\n\
                         float v = (m0 + r < p.M && k0 + c < p.K) ? {a_load_fn}(a[size_t(m0 + r) * p.K + k0 + c]) : 0.0f;\n\
                         a_tile[r * kStrideA + c] = {ab_ty}(v);\n\
                     }}\n\
                 }}\n\
                 {b_tile_load}\n\
                 threadgroup_barrier(mem_flags::mem_threadgroup);\n\
                 if (sg < {active_sgs}u) {{\n\
                     for (uint kk = 0u; kk < kTileK; kk += 8u) {{",
            sched.block_threads, sched.block_threads
        );
        for mi in 0..sub_m {
            let mo = mi * 8;
            let _ = writeln!(
                out,
                "                {ab_mat_ty} ma_{mi};\n\
                 simdgroup_load(ma_{mi}, a_tile + (sg_r0 + {mo}u) * kStrideA + kk, kStrideA);"
            );
        }
        for ni in 0..sub_n {
            let no = ni * 8;
            let _ = writeln!(
                out,
                "                {ab_mat_ty} mb_{ni};\n\
                 simdgroup_load(mb_{ni}, b_tile + (sg_c0 + {no}u) * kStrideB + kk, kStrideB, ulong2(0), true);"
            );
        }
        for mi in 0..sub_m {
            for ni in 0..sub_n {
                let _ = writeln!(
                    out,
                    "                simdgroup_multiply_accumulate(acc_{mi}_{ni}, ma_{mi}, mb_{ni}, acc_{mi}_{ni});"
                );
            }
        }
        let _ = writeln!(
            out,
            "            }}\n\
                 }}\n\
                 threadgroup_barrier(mem_flags::mem_threadgroup);\n\
             }}"
        );

        let outer_expr = if matches!(
            weight_enc,
            QuantEncoding::Nvfp4 | QuantEncoding::Fp8E4m3 | QuantEncoding::Int8
        ) {
            "w_outer[c]"
        } else {
            "1.0f"
        };
        let epilogue_ctx = EpilogueContext {
            acc: "val",
            gate: "val",
            outer_scale: outer_expr,
            residual_expr: "float(residual[out_idx])",
            bias_expr: "0.0f",
            scatter_weight: "1.0f",
            out_buf: "out",
            out_scale_buf: "nullptr",
            out_idx: "out_idx",
            default_out_enc: effective_out,
            indent: "                    ",
        };
        let epilogue_src = emit_metal_epilogue(&program.epilogue, &epilogue_ctx);
        let _ = writeln!(
            out,
            "    if (sg < {active_sgs}u) {{\n\
                 threadgroup float* w_out = sg_out + sg * 64u;"
        );
        for mi in 0..sub_m {
            let mo = mi * 8;
            for ni in 0..sub_n {
                let no = ni * 8;
                let _ = writeln!(
                    out,
                    "        {{\n\
                         simdgroup_store(acc_{mi}_{ni}, w_out, 8u);\n\
                         simdgroup_barrier(mem_flags::mem_threadgroup);\n\
                         for (uint e = 0u; e < 2u; ++e) {{\n\
                             uint idx = lane + e * 32u;\n\
                             uint r = m0 + sg_r0 + {mo}u + (idx >> 3);\n\
                             uint c = n0 + sg_c0 + {no}u + (idx & 7u);\n\
                             if (r < p.M && c < p.N) {{\n\
                                 uint out_idx = r * p.N + c;\n\
                                 float val = w_out[idx];"
                );
                out.push_str(&epilogue_src);
                let _ = writeln!(
                    out,
                    "                }}\n\
                         }}\n\
                         simdgroup_barrier(mem_flags::mem_threadgroup);\n\
                     }}"
                );
            }
        }
        if can_use_mpp {
            let _ = writeln!(out, "    }}\n#endif\n}}");
        } else {
            let _ = writeln!(out, "    }}\n}}");
        }
        return [grid_x, grid_y, 1];
    }

    let _ = writeln!(
        out,
        "    threadgroup float c_tile[kTileM * kTileN];\n\
         for (uint i = tid; i < kTileM * kTileN; i += {}u) {{\n\
             uint r = m0 + i / kTileN;\n\
             uint c = n0 + i % kTileN;\n\
             float s = 0.0f;\n\
             if (r < p.M && c < p.N) {{\n\
                 for (uint kk = 0u; kk < p.K; ++kk) {{\n\
                     s = fma({a_load_fn}(a[size_t(r) * p.K + kk]), {b_load_fn}(b[size_t(c) * p.K + kk]), s);\n\
                 }}\n\
             }}\n\
             c_tile[i] = s;\n\
         }}\n\
         threadgroup_barrier(mem_flags::mem_threadgroup);\n\
         for (uint i = tid; i < kTileM * kTileN; i += {}u) {{\n\
             uint r = m0 + i / kTileN;\n\
             uint c = n0 + i % kTileN;\n\
             if (r < p.M && c < p.N) {{\n\
                 uint out_idx = r * p.N + c;\n\
                 float val = c_tile[i];",
        sched.block_threads, sched.block_threads
    );
    let epilogue_ctx = EpilogueContext {
        acc: "val",
        gate: "val",
        outer_scale: "1.0f",
        residual_expr: "float(residual[out_idx])",
        bias_expr: "0.0f",
        scatter_weight: "1.0f",
        out_buf: "out",
        out_scale_buf: "nullptr",
        out_idx: "out_idx",
        default_out_enc: effective_out,
        indent: "            ",
    };
    out.push_str(&emit_metal_epilogue(&program.epilogue, &epilogue_ctx));
    if can_use_mpp {
        let _ = writeln!(out, "        }}\n    }}\n#endif\n}}");
    } else {
        let _ = writeln!(out, "        }}\n    }}\n}}");
    }
    [grid_x, grid_y, 1]
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "General transposed / accumulating Metal simdgroup_matrix GEMM for training dX and dW."
)]
fn emit_tiled_gemm_general(
    out: &mut String,
    sym: &str,
    m: usize,
    n: usize,
    k: usize,
    weight_enc: QuantEncoding,
    act_enc: QuantEncoding,
    out_enc: QuantEncoding,
    trans_a: bool,
    trans_b: bool,
    accumulate: bool,
    program: &KernelProgram,
) -> [u32; 3] {
    let sched = &program.schedule;
    let tm: u32 = 32;
    let tn: u32 = 32;
    let tk: u32 = 16;
    let stride_a = tk + 8;
    let stride_b = tk + 8;
    let grid_x = (n as u32).div_ceil(tn);
    let grid_y = (m as u32).div_ceil(tm);
    let act_ty = act_enc.metal_storage_type();
    let w_ty = weight_enc.metal_storage_type();
    let out_ty = out_enc.metal_storage_type();
    let a_load = msl_load_fn(act_enc);
    let b_load = msl_load_fn(weight_enc);
    let c_store = msl_store_fn(out_enc);
    let c_load = msl_load_fn(out_enc);
    let ta_lit = if trans_a { "true" } else { "false" };
    let tb_lit = if trans_b { "true" } else { "false" };
    let acc_lit = if accumulate { "true" } else { "false" };
    let is_quant_b = matches!(
        weight_enc,
        QuantEncoding::Nvfp4
            | QuantEncoding::Int4G64
            | QuantEncoding::Int4G32
            | QuantEncoding::Fp8E4m3
            | QuantEncoding::Mxfp8
    );
    let quant_extra = if is_quant_b {
        ",\n    device const uchar* w_scales [[buffer(5)]],\n    device const float* w_outer [[buffer(6)]]"
    } else {
        ""
    };
    let b_elem_expr = if is_quant_b {
        match weight_enc {
            QuantEncoding::Fp8E4m3 => "decode_e4m3(b[b_row * b_cols + b_col])".to_owned(),
            QuantEncoding::Mxfp8 => {
                "decode_e4m3(b[b_row * b_cols + b_col]) * decode_ue8m0(w_scales[b_row * (b_cols / 32u) + (b_col / 32u)])".to_owned()
            }
            QuantEncoding::Nvfp4 => {
                "decode_e2m1((b[b_row * (b_cols / 2u) + (b_col / 2u)] >> ((b_col & 1u) * 4u)) & 0xFu) * decode_e4m3(w_scales[b_row * (b_cols / 16u) + (b_col / 16u)]) * (w_outer ? w_outer[0] : 1.0f)".to_owned()
            }
            QuantEncoding::Int4G64 => {
                "(float((b[b_row * (b_cols / 8u) + (b_col / 8u)] >> ((b_col & 7u) * 4u)) & 0xFu) * float(((device const half*)w_scales)[(b_row * (b_cols / 64u) + (b_col / 64u)) * 2u]) + float(((device const half*)w_scales)[(b_row * (b_cols / 64u) + (b_col / 64u)) * 2u + 1u]))".to_owned()
            }
            QuantEncoding::Int4G32 => {
                "(float(int((b[b_row * (b_cols / 2u) + (b_col / 2u)] >> ((b_col & 1u) * 4u)) & 0xFu) - 8) * float(((device const half*)w_scales)[b_row * (b_cols / 32u) + (b_col / 32u)]))".to_owned()
            }
            _ => format!("{b_load}(b[b_row * b_cols + b_col])"),
        }
    } else {
        format!("{b_load}(b[b_row * b_cols + b_col])")
    };

    let _ = writeln!(
        out,
        "struct {sym}_params {{\n\
             uint M;\n\
             uint N;\n\
             uint K;\n\
         }};\n\
         \n\
         kernel void {sym}(\n\
             device const {act_ty}* a [[buffer(0)]],\n\
             device const {w_ty}* b [[buffer(1)]],\n\
             device {out_ty}* out [[buffer(2)]],\n\
             device const {act_ty}* residual [[buffer(3)]],\n\
             constant {sym}_params& p [[buffer(4)]]{quant_extra},\n\
             uint2 tgid [[threadgroup_position_in_grid]],\n\
             uint tid [[thread_index_in_threadgroup]],\n\
             uint sg [[simdgroup_index_in_threadgroup]],\n\
             uint lane [[thread_index_in_simdgroup]]\n\
         ) {{\n\
             constexpr uint kTileM = {tm}u;\n\
             constexpr uint kTileN = {tn}u;\n\
             constexpr uint kTileK = {tk}u;\n\
             constexpr uint kStrideA = {stride_a}u;\n\
             constexpr uint kStrideB = {stride_b}u;\n\
             constexpr bool kTransA = {ta_lit};\n\
             constexpr bool kTransB = {tb_lit};\n\
             constexpr bool kAccum = {acc_lit};\n\
             constexpr uint kDefaultM = {m}u;\n\
             constexpr uint kDefaultN = {n}u;\n\
             constexpr uint kDefaultK = {k}u;\n\
             (void)residual; (void)lane; (void)kDefaultM; (void)kDefaultN; (void)kDefaultK;\n\
             threadgroup float a_tile[kTileM * kStrideA];\n\
             threadgroup float b_tile[kTileN * kStrideB];\n\
             threadgroup float sg_out[4 * 64];\n\
             uint m0 = tgid.y * kTileM;\n\
             uint n0 = tgid.x * kTileN;\n\
             simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n\
             simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n\
             simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n\
             simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n\
             uint sg_r = (sg / 2u) * 16u;\n\
             uint sg_c = (sg & 1u) * 16u;\n\
             for (uint k0 = 0; k0 < p.K; k0 += kTileK) {{\n\
                 for (uint idx = tid; idx < kTileM * kTileK; idx += {threads}u) {{\n\
                     uint r = idx / kTileK;\n\
                     uint c = idx % kTileK;\n\
                     uint gm = m0 + r;\n\
                     uint gk = k0 + c;\n\
                     float v = 0.0f;\n\
                     if (gm < p.M && gk < p.K) {{\n\
                         v = kTransA ? {a_load}(a[gk * p.M + gm]) : {a_load}(a[gm * p.K + gk]);\n\
                     }}\n\
                     a_tile[r * kStrideA + c] = v;\n\
                 }}\n\
                 for (uint idx = tid; idx < kTileN * kTileK; idx += {threads}u) {{\n\
                     uint r = idx / kTileK;\n\
                     uint c = idx % kTileK;\n\
                     uint gn = n0 + r;\n\
                     uint gk = k0 + c;\n\
                     float v = 0.0f;\n\
                     if (gn < p.N && gk < p.K) {{\n\
                         uint b_row = kTransB ? gn : gk;\n\
                         uint b_col = kTransB ? gk : gn;\n\
                         uint b_cols = kTransB ? p.K : p.N;\n\
                         v = {b_elem_expr};\n\
                     }}\n\
                     b_tile[r * kStrideB + c] = v;\n\
                 }}\n\
                 threadgroup_barrier(mem_flags::mem_threadgroup);\n\
                 if (sg < 4u) {{\n\
                     for (uint kk = 0; kk < kTileK; kk += 8u) {{\n\
                         simdgroup_float8x8 ma0, ma1, mb0, mb1;\n\
                         simdgroup_load(ma0, &a_tile[(sg_r + 0u) * kStrideA + kk], kStrideA);\n\
                         simdgroup_load(ma1, &a_tile[(sg_r + 8u) * kStrideA + kk], kStrideA);\n\
                         simdgroup_load(mb0, &b_tile[(sg_c + 0u) * kStrideB + kk], kStrideB, ulong2(0, 0), true);\n\
                         simdgroup_load(mb1, &b_tile[(sg_c + 8u) * kStrideB + kk], kStrideB, ulong2(0, 0), true);\n\
                         simdgroup_multiply_accumulate(acc00, ma0, mb0, acc00);\n\
                         simdgroup_multiply_accumulate(acc01, ma0, mb1, acc01);\n\
                         simdgroup_multiply_accumulate(acc10, ma1, mb0, acc10);\n\
                         simdgroup_multiply_accumulate(acc11, ma1, mb1, acc11);\n\
                     }}\n\
                 }}\n\
                 threadgroup_barrier(mem_flags::mem_threadgroup);\n\
             }}\n\
             if (sg < 4u) {{\n\
                 threadgroup float* sbuf = &sg_out[sg * 64u];\n\
                 simdgroup_float8x8 mats[4] = {{ acc00, acc01, acc10, acc11 }};\n\
                 for (uint q = 0; q < 4u; ++q) {{\n\
                     uint mr = sg_r + (q / 2u) * 8u;\n\
                     uint nc = sg_c + (q & 1u) * 8u;\n\
                     simdgroup_store(mats[q], sbuf, 8u);\n\
                     simdgroup_barrier(mem_flags::mem_threadgroup);\n\
                     for (uint e = lane; e < 64u; e += 32u) {{\n\
                         uint rr = e / 8u;\n\
                         uint cc = e % 8u;\n\
                         uint gm = m0 + mr + rr;\n\
                         uint gn = n0 + nc + cc;\n\
                         if (gm < p.M && gn < p.N) {{\n\
                             float val = sbuf[e];\n\
                             if (kAccum) val += {c_load}(out[gm * p.N + gn]);\n\
                             out[gm * p.N + gn] = {c_store}(val);\n\
                         }}\n\
                     }}\n\
                 }}\n\
             }}\n\
         }}",
        threads = sched.block_threads.max(128),
    );
    [grid_x.max(1), grid_y.max(1), 1]
}
