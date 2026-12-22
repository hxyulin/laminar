//! Apple Silicon Metal (Metal 4.0 Neural Accelerator `mpp::tensor_ops::matmul2d` + MSL 3.1
//! `simdgroup_half8x8` fallback) lowering for ModelOpt NVFP4 [`TiledGemmSpec`] kernels across
//! all [`OutputFusion`] topologies (`Single`, `MultiConcat` QKVG, `DualSwiGlu`, `LmHead`).

use std::fmt::Write as _;

use crate::dsl::{
    spec::QuantEncoding,
    tiled_gemm_ir::{OutputFusion, TiledGemmSpec},
};

/// Emits a ModelOpt NVFP4 [`TiledGemmSpec`] Apple Silicon Metal kernel using `laminar_metal::*`.
pub(crate) fn emit_modelopt_nvfp4_metal(
    out: &mut String,
    sym: &str,
    spec: &TiledGemmSpec,
    buffers: &[(&str, QuantEncoding, bool)],
    scalars: &[(&str, QuantEncoding)],
) -> [u32; 3] {
    let fusion = spec.output_fusion;
    let _ = writeln!(
        out,
        "\n// Composable TiledGemm IR (ModelOpt NVFP4, fusion={}) | A: {} | B: {} | C: {} | Apple Metal 4 NA + MSL 3.1",
        fusion.keyword(),
        spec.act_enc,
        spec.weight_enc,
        spec.out_enc
    );
    let _ = writeln!(out, "struct {sym}_params {{");
    for &(sname, enc) in scalars {
        let mty = match enc {
            QuantEncoding::I32 | QuantEncoding::U32 => "uint",
            QuantEncoding::F32 => "float",
            other => other.metal_storage_type(),
        };
        let _ = writeln!(out, "    {mty} {sname};");
    }
    let _ = writeln!(out, "}};\n");

    let mut sig_parts = Vec::with_capacity(buffers.len() + 6);
    for (idx, &(bname, enc, ro)) in buffers.iter().enumerate() {
        let const_q = if ro { "const " } else { "" };
        let mty = enc.metal_storage_type();
        sig_parts.push(format!("device {const_q}{mty}* {bname} [[buffer({idx})]]"));
    }
    let param_buf_idx = buffers.len();
    sig_parts.push(format!(
        "constant {sym}_params& p [[buffer({param_buf_idx})]]"
    ));
    sig_parts.push("uint3 tgid [[threadgroup_position_in_grid]]".to_owned());
    sig_parts.push("uint3 ntg [[threadgroups_per_grid]]".to_owned());
    sig_parts.push("uint tid [[thread_index_in_threadgroup]]".to_owned());
    sig_parts.push("uint sg [[simdgroup_index_in_threadgroup]]".to_owned());
    sig_parts.push("uint lane [[thread_index_in_simdgroup]]".to_owned());
    let sig_joined = sig_parts.join(",\n    ");

    let emit_kernel_header = |out: &mut String, fn_name: &str, m4_tg: u32, m3_tg: u32| {
        if m4_tg == m3_tg && m4_tg > 0 {
            let _ = writeln!(out, "[[max_total_threads_per_threadgroup({m4_tg})]]");
        } else if m4_tg > 0 && m3_tg > 0 {
            let _ = writeln!(
                out,
                "#if SIPHON_HAS_METAL4_MPP\n[[max_total_threads_per_threadgroup({m4_tg})]]\n#else\n[[max_total_threads_per_threadgroup({m3_tg})]]\n#endif"
            );
        }
        let _ = writeln!(
            out,
            "kernel void {fn_name}(\n    {sig_joined}\n) {{\n    (void)tgid; (void)ntg; (void)tid; (void)sg; (void)lane;"
        );
    };

    let (m4_tg, m3_tg) = match (spec.act_enc, spec.bm, fusion) {
        (QuantEncoding::Nvfp4 | QuantEncoding::Fp8E4m3, _, _) => (0, 0),
        (QuantEncoding::Bf16, 1, _) => (128, 128),
        (QuantEncoding::Bf16, bm, OutputFusion::DualSwiGlu) if bm >= 64 => (256, 256),
        (QuantEncoding::Bf16, bm, _) if bm >= 64 => (128, 128),
        (QuantEncoding::Bf16, _, OutputFusion::Single) => (256, 64),
        _ => (256, 128),
    };

    emit_kernel_header(out, sym, m4_tg, m3_tg);

    match (spec.act_enc, spec.bm) {
        (QuantEncoding::Nvfp4 | QuantEncoding::Fp8E4m3, _) => {
            emit_metal_stub(out, buffers);
        }
        (QuantEncoding::Bf16, 1) => emit_w4a16_gemv_metal(out, fusion, false),
        (QuantEncoding::Bf16, bm) if bm >= 64 => emit_w4a16_prefill_metal(out, fusion, buffers),
        _ => emit_w4a16_small_m_metal(out, fusion, false),
    }

    let _ = writeln!(out, "}}");

    // Emit dedicated zero-SMEM M=1 sibling for LmHead (avoids reserving 16 KiB dead SMEM
    // when M=1 takes the early-return GEMV branch inside the unified LmHead kernel).
    if spec.act_enc == QuantEncoding::Bf16
        && spec.bm > 1
        && spec.bm < 64
        && fusion == OutputFusion::LmHead
    {
        let _ = writeln!(out);
        emit_kernel_header(out, &format!("{sym}_m1"), 128, 128);
        emit_w4a16_lm_head_m1_metal(out);
        let _ = writeln!(out, "}}");
    }

    // Emit in-place residual-add sibling (`y += x @ W^T`) for Single GEMV / small-M GEMM
    // so o_proj / down_proj can fuse `residual += sub_out` with zero extra launch/round-trip.
    if spec.act_enc == QuantEncoding::Bf16 && fusion == OutputFusion::Single && spec.bm < 64 {
        let _ = writeln!(out);
        emit_kernel_header(out, &format!("{sym}_add"), m4_tg, m3_tg);
        if spec.bm == 1 {
            emit_w4a16_gemv_metal(out, fusion, true);
        } else {
            emit_w4a16_small_m_metal(out, fusion, true);
        }
        let _ = writeln!(out, "}}");
    }

    let gx = (spec.n as u32).div_ceil(spec.bn.max(1)).max(1);
    let gy = if spec.bm <= 1 {
        1
    } else {
        (spec.m as u32).div_ceil(spec.bm).max(1)
    };
    [gx, gy, 1]
}

fn emit_metal_stub(out: &mut String, buffers: &[(&str, QuantEncoding, bool)]) {
    let voids = buffers
        .iter()
        .map(|&(name, _, _)| format!("(void){name};"))
        .collect::<Vec<_>>()
        .join(" ");
    let _ = writeln!(out, "    {voids} (void)p;");
}

fn emit_qkvg_mux_metal(out: &mut String, block_n: u32, shift: u32, bx_expr: &str, set_n0: bool) {
    let mask = block_n - 1;
    let _ = writeln!(
        out,
        "    uint blk_q = (p.n_q + {mask}u) >> {shift}u;\n\
             uint blk_kv = (p.n_kv + {mask}u) >> {shift}u;\n\
             device const uchar* w_u8;\n\
             device const uchar* sc_u8;\n\
             device bfloat* y;\n\
             float gs2;\n\
             uint n;\n\
             uint local_bx;\n\
             if ({bx_expr} < blk_q) {{\n\
                 w_u8 = w_q; sc_u8 = sc_q; y = y_q; gs2 = p.gs2_q; n = p.n_q; local_bx = {bx_expr};\n\
             }} else if ({bx_expr} < blk_q + blk_kv) {{\n\
                 w_u8 = w_k; sc_u8 = sc_k; y = y_k; gs2 = p.gs2_k; n = p.n_kv; local_bx = {bx_expr} - blk_q;\n\
             }} else if ({bx_expr} < blk_q + 2u * blk_kv) {{\n\
                 w_u8 = w_v; sc_u8 = sc_v; y = y_v; gs2 = p.gs2_v; n = p.n_kv; local_bx = {bx_expr} - blk_q - blk_kv;\n\
             }} else {{\n\
                 w_u8 = w_g; sc_u8 = sc_g; y = y_g; gs2 = p.gs2_g; n = p.n_q; local_bx = {bx_expr} - blk_q - 2u * blk_kv;\n\
             }}"
    );
    if set_n0 {
        let _ = writeln!(out, "    uint n0 = local_bx * {block_n}u;");
    }
}

#[expect(
    clippy::too_many_lines,
    reason = "Emits ModelOpt NVFP4 M=1 GEMV for Single, MultiConcat, and DualSwiGlu with even and odd block counts."
)]
fn emit_w4a16_gemv_metal(out: &mut String, fusion: OutputFusion, add_inplace: bool) {
    if fusion == OutputFusion::DualSwiGlu {
        let _ = writeln!(
            out,
            "    uint row = tgid.x * 4u + sg;\n\
                 if (row >= p.n) return;\n\
                 uint half_k = p.k >> 1u, n_blk = p.k >> 4u;\n\
                 device const uchar* wg_b = w_gate + ulong(row) * ulong(half_k);\n\
                 device const uchar* wu_b = w_up + ulong(row) * ulong(half_k);\n\
                 device const uchar* sg_b = sc_gate + ulong(row) * ulong(n_blk);\n\
                 device const uchar* su_b = sc_up + ulong(row) * ulong(n_blk);\n\
                 float acc_g = 0.0f, acc_u = 0.0f;\n\
                 if ((n_blk & 1u) == 0u) {{\n\
                     uint n_pairs = n_blk >> 1u;\n\
                     device const uint4* wg = (device const uint4*)wg_b;\n\
                     device const uint4* wu = (device const uint4*)wu_b;\n\
                     device const ushort* sg_p = (device const ushort*)sg_b;\n\
                     device const ushort* su_p = (device const ushort*)su_b;\n\
                     for (uint pr = lane; pr < n_pairs; pr += 32u) {{\n\
                         device const bfloat4* xb = (device const bfloat4*)(x + ulong(pr) * 32ul);\n\
                         half4 x0 = half4(xb[0]), x1 = half4(xb[1]), x2 = half4(xb[2]), x3 = half4(xb[3]);\n\
                         half4 x4 = half4(xb[4]), x5 = half4(xb[5]), x6 = half4(xb[6]), x7 = half4(xb[7]);\n\
                         acc_g += laminar_metal::dot32_nvfp4_h4(x0, x1, x2, x3, x4, x5, x6, x7, wg[pr], sg_p[pr]);\n\
                         acc_u += laminar_metal::dot32_nvfp4_h4(x0, x1, x2, x3, x4, x5, x6, x7, wu[pr], su_p[pr]);\n\
                     }}\n\
                 }} else {{\n\
                     for (uint b = lane; b < n_blk; b += 32u) {{\n\
                         device const bfloat4* xb = (device const bfloat4*)(x + ulong(b) * 16ul);\n\
                         half4 x0 = half4(xb[0]), x1 = half4(xb[1]), x2 = half4(xb[2]), x3 = half4(xb[3]);\n\
                         uint2 a = *(device const uint2*)(wg_b + ulong(b) * 8ul);\n\
                         half dg = dot(half4(laminar_metal::E2M1_PAIR_H2[a.x & 255u], laminar_metal::E2M1_PAIR_H2[(a.x >> 8u) & 255u]), x0)\n\
                                 + dot(half4(laminar_metal::E2M1_PAIR_H2[(a.x >> 16u) & 255u], laminar_metal::E2M1_PAIR_H2[a.x >> 24u]), x1)\n\
                                 + dot(half4(laminar_metal::E2M1_PAIR_H2[a.y & 255u], laminar_metal::E2M1_PAIR_H2[(a.y >> 8u) & 255u]), x2)\n\
                                 + dot(half4(laminar_metal::E2M1_PAIR_H2[(a.y >> 16u) & 255u], laminar_metal::E2M1_PAIR_H2[a.y >> 24u]), x3);\n\
                         acc_g = fma(float(dg), laminar_metal::E4M3_POS_F[sg_b[b] & 0x7Fu], acc_g);\n\
                         uint2 c = *(device const uint2*)(wu_b + ulong(b) * 8ul);\n\
                         half du = dot(half4(laminar_metal::E2M1_PAIR_H2[c.x & 255u], laminar_metal::E2M1_PAIR_H2[(c.x >> 8u) & 255u]), x0)\n\
                                 + dot(half4(laminar_metal::E2M1_PAIR_H2[(c.x >> 16u) & 255u], laminar_metal::E2M1_PAIR_H2[c.x >> 24u]), x1)\n\
                                 + dot(half4(laminar_metal::E2M1_PAIR_H2[c.y & 255u], laminar_metal::E2M1_PAIR_H2[(c.y >> 8u) & 255u]), x2)\n\
                                 + dot(half4(laminar_metal::E2M1_PAIR_H2[(c.y >> 16u) & 255u], laminar_metal::E2M1_PAIR_H2[c.y >> 24u]), x3);\n\
                         acc_u = fma(float(du), laminar_metal::E4M3_POS_F[su_b[b] & 0x7Fu], acc_u);\n\
                     }}\n\
                 }}\n\
                 float g = simd_sum(acc_g) * p.gs2_gate;\n\
                 float u = simd_sum(acc_u) * p.gs2_up;\n\
                 if (lane == 0u) y[row] = bfloat(::silu_f32(g) * u);"
        );
        return;
    }

    let (bx_var, n_expr, gs2_expr) = if fusion == OutputFusion::MultiConcat {
        emit_qkvg_mux_metal(out, 8, 3, "tgid.x", false);
        ("local_bx", "n", "gs2")
    } else {
        ("tgid.x", "p.n", "p.gs2")
    };
    let store_stmt = if add_inplace {
        "y[row0] = bfloat(float(y[row0]) + acc0); if (has1) y[row1] = bfloat(float(y[row1]) + acc1);"
    } else {
        "y[row0] = bfloat(acc0); if (has1) y[row1] = bfloat(acc1);"
    };
    let _ = writeln!(
        out,
        "    uint row0 = {bx_var} * 8u + sg * 2u;\n\
             if (row0 >= {n_expr}) return;\n\
             uint row1 = row0 + 1u;\n\
             bool has1 = (row1 < {n_expr});\n\
             uint half_k = p.k >> 1u, n_blk = p.k >> 4u;\n\
             device const uchar* w0 = w_u8 + ulong(row0) * ulong(half_k);\n\
             device const uchar* s0 = sc_u8 + ulong(row0) * ulong(n_blk);\n\
             device const uchar* w1 = has1 ? (w_u8 + ulong(row1) * ulong(half_k)) : w0;\n\
             device const uchar* s1 = has1 ? (sc_u8 + ulong(row1) * ulong(n_blk)) : s0;\n\
             float acc0 = 0.0f, acc1 = 0.0f;\n\
             if ((n_blk & 1u) == 0u) {{\n\
                 uint n_pairs = n_blk >> 1u;\n\
                 device const uint4* w0_u4 = (device const uint4*)w0, *w1_u4 = (device const uint4*)w1;\n\
                 device const ushort* s0_u16 = (device const ushort*)s0, *s1_u16 = (device const ushort*)s1;\n\
                 for (uint pr = lane; pr < n_pairs; pr += 32u) {{\n\
                     device const bfloat4* xb = (device const bfloat4*)(x + ulong(pr) * 32ul);\n\
                     half4 x0 = half4(xb[0]), x1 = half4(xb[1]), x2 = half4(xb[2]), x3 = half4(xb[3]);\n\
                     half4 x4 = half4(xb[4]), x5 = half4(xb[5]), x6 = half4(xb[6]), x7 = half4(xb[7]);\n\
                     acc0 += laminar_metal::dot32_nvfp4_h4(x0, x1, x2, x3, x4, x5, x6, x7, w0_u4[pr], s0_u16[pr]);\n\
                     acc1 += laminar_metal::dot32_nvfp4_h4(x0, x1, x2, x3, x4, x5, x6, x7, w1_u4[pr], s1_u16[pr]);\n\
                 }}\n\
             }} else {{\n\
                 for (uint b = lane; b < n_blk; b += 32u) {{\n\
                     device const bfloat4* xb = (device const bfloat4*)(x + ulong(b) * 16ul);\n\
                     half4 x0 = half4(xb[0]), x1 = half4(xb[1]), x2 = half4(xb[2]), x3 = half4(xb[3]);\n\
                     uint2 a = *(device const uint2*)(w0 + ulong(b) * 8ul);\n\
                     half d0 = dot(half4(laminar_metal::E2M1_PAIR_H2[a.x & 255u], laminar_metal::E2M1_PAIR_H2[(a.x >> 8u) & 255u]), x0)\n\
                             + dot(half4(laminar_metal::E2M1_PAIR_H2[(a.x >> 16u) & 255u], laminar_metal::E2M1_PAIR_H2[a.x >> 24u]), x1)\n\
                             + dot(half4(laminar_metal::E2M1_PAIR_H2[a.y & 255u], laminar_metal::E2M1_PAIR_H2[(a.y >> 8u) & 255u]), x2)\n\
                             + dot(half4(laminar_metal::E2M1_PAIR_H2[(a.y >> 16u) & 255u], laminar_metal::E2M1_PAIR_H2[a.y >> 24u]), x3);\n\
                     acc0 = fma(float(d0), laminar_metal::E4M3_POS_F[s0[b] & 0x7Fu], acc0);\n\
                     if (has1) {{\n\
                         uint2 c = *(device const uint2*)(w1 + ulong(b) * 8ul);\n\
                         half d1 = dot(half4(laminar_metal::E2M1_PAIR_H2[c.x & 255u], laminar_metal::E2M1_PAIR_H2[(c.x >> 8u) & 255u]), x0)\n\
                                 + dot(half4(laminar_metal::E2M1_PAIR_H2[(c.x >> 16u) & 255u], laminar_metal::E2M1_PAIR_H2[c.x >> 24u]), x1)\n\
                                 + dot(half4(laminar_metal::E2M1_PAIR_H2[c.y & 255u], laminar_metal::E2M1_PAIR_H2[(c.y >> 8u) & 255u]), x2)\n\
                                 + dot(half4(laminar_metal::E2M1_PAIR_H2[(c.y >> 16u) & 255u], laminar_metal::E2M1_PAIR_H2[c.y >> 24u]), x3);\n\
                         acc1 = fma(float(d1), laminar_metal::E4M3_POS_F[s1[b] & 0x7Fu], acc1);\n\
                     }}\n\
                 }}\n\
             }}\n\
             acc0 = simd_sum(acc0) * {gs2_expr};\n\
             acc1 = simd_sum(acc1) * {gs2_expr};\n\
             if (lane == 0u) {{ {store_stmt} }}"
    );
}

fn emit_w4a16_lm_head_m1_metal(out: &mut String) {
    let _ = writeln!(
        out,
        "    uint half_k = p.k >> 1u, n_blk = p.k >> 4u;\n\
             uint row0 = tgid.x * 8u + sg * 2u;\n\
             if (row0 >= p.vocab) return;\n\
             uint row1 = row0 + 1u;\n\
             bool has1 = (row1 < p.vocab);\n\
             device const uchar* w0_b = w_u8 + ulong(row0) * ulong(half_k);\n\
             device const uchar* s0_b = sc_u8 + ulong(row0) * ulong(n_blk);\n\
             device const uchar* w1_b = has1 ? (w_u8 + ulong(row1) * ulong(half_k)) : w0_b;\n\
             device const uchar* s1_b = has1 ? (sc_u8 + ulong(row1) * ulong(n_blk)) : s0_b;\n\
             float acc0 = 0.0f, acc1 = 0.0f;\n\
             if ((n_blk & 1u) == 0u) {{\n\
                 uint n_pairs = n_blk >> 1u;\n\
                 device const uint4* w0 = (device const uint4*)w0_b;\n\
                 device const ushort* s0 = (device const ushort*)s0_b;\n\
                 device const uint4* w1 = (device const uint4*)w1_b;\n\
                 device const ushort* s1 = (device const ushort*)s1_b;\n\
                 for (uint pr = lane; pr < n_pairs; pr += 32u) {{\n\
                     device const bfloat4* xb = (device const bfloat4*)(x + ulong(pr) * 32ul);\n\
                     half4 x0 = half4(xb[0]), x1 = half4(xb[1]), x2 = half4(xb[2]), x3 = half4(xb[3]);\n\
                     half4 x4 = half4(xb[4]), x5 = half4(xb[5]), x6 = half4(xb[6]), x7 = half4(xb[7]);\n\
                     acc0 += laminar_metal::dot32_nvfp4_h4(x0, x1, x2, x3, x4, x5, x6, x7, w0[pr], s0[pr]);\n\
                     acc1 += laminar_metal::dot32_nvfp4_h4(x0, x1, x2, x3, x4, x5, x6, x7, w1[pr], s1[pr]);\n\
                 }}\n\
             }} else {{\n\
                 for (uint b = lane; b < n_blk; b += 32u) {{\n\
                     device const bfloat4* xb = (device const bfloat4*)(x + ulong(b) * 16ul);\n\
                     half4 x0 = half4(xb[0]), x1 = half4(xb[1]), x2 = half4(xb[2]), x3 = half4(xb[3]);\n\
                     uint2 a = *(device const uint2*)(w0_b + ulong(b) * 8ul);\n\
                     half d0 = dot(half4(laminar_metal::E2M1_PAIR_H2[a.x & 255u], laminar_metal::E2M1_PAIR_H2[(a.x >> 8u) & 255u]), x0)\n\
                             + dot(half4(laminar_metal::E2M1_PAIR_H2[(a.x >> 16u) & 255u], laminar_metal::E2M1_PAIR_H2[a.x >> 24u]), x1)\n\
                             + dot(half4(laminar_metal::E2M1_PAIR_H2[a.y & 255u], laminar_metal::E2M1_PAIR_H2[(a.y >> 8u) & 255u]), x2)\n\
                             + dot(half4(laminar_metal::E2M1_PAIR_H2[(a.y >> 16u) & 255u], laminar_metal::E2M1_PAIR_H2[a.y >> 24u]), x3);\n\
                     acc0 = fma(float(d0), laminar_metal::E4M3_POS_F[s0_b[b] & 0x7Fu], acc0);\n\
                     if (has1) {{\n\
                         uint2 c = *(device const uint2*)(w1_b + ulong(b) * 8ul);\n\
                         half d1 = dot(half4(laminar_metal::E2M1_PAIR_H2[c.x & 255u], laminar_metal::E2M1_PAIR_H2[(c.x >> 8u) & 255u]), x0)\n\
                                 + dot(half4(laminar_metal::E2M1_PAIR_H2[(c.x >> 16u) & 255u], laminar_metal::E2M1_PAIR_H2[c.x >> 24u]), x1)\n\
                                 + dot(half4(laminar_metal::E2M1_PAIR_H2[c.y & 255u], laminar_metal::E2M1_PAIR_H2[(c.y >> 8u) & 255u]), x2)\n\
                                 + dot(half4(laminar_metal::E2M1_PAIR_H2[(c.y >> 16u) & 255u], laminar_metal::E2M1_PAIR_H2[c.y >> 24u]), x3);\n\
                         acc1 = fma(float(d1), laminar_metal::E4M3_POS_F[s1_b[b] & 0x7Fu], acc1);\n\
                     }}\n\
                 }}\n\
             }}\n\
             float scale = p.gs2 * p.out_mul;\n\
             acc0 = simd_sum(acc0) * scale; acc1 = simd_sum(acc1) * scale;\n\
             if (p.softcap > 0.0f) {{ acc0 = p.softcap * tanh(acc0 / p.softcap); acc1 = p.softcap * tanh(acc1 / p.softcap); }}\n\
             if (lane == 0u) {{ logits[row0] = acc0; if (has1) logits[row1] = acc1; }}"
    );
}

#[expect(
    clippy::too_many_lines,
    reason = "Emits Apple Metal 4 NA 8-SG Split-K and MSL 3.1 simdgroup_half8x8 fallbacks for all 4 OutputFusion modes."
)]
fn emit_w4a16_small_m_metal(out: &mut String, fusion: OutputFusion, add_inplace: bool) {
    if fusion == OutputFusion::LmHead {
        let _ = writeln!(out, "    if (p.m == 1u) {{");
        emit_w4a16_lm_head_m1_metal(out);
        let _ = writeln!(
            out,
            "    return; }}\n    uint half_k = p.k >> 1u, n_blk = p.k >> 4u;"
        );
    }

    let _ = writeln!(out, "#if SIPHON_HAS_METAL4_MPP");
    if fusion == OutputFusion::DualSwiGlu {
        let _ = writeln!(
            out,
            "    uint n0 = tgid.x * 16u, m0 = tgid.y * 16u;\n\
                 if (n0 >= p.n || m0 >= p.m) return;\n\
                 uint half_k = p.k >> 1u, n_blk = p.k >> 4u;\n\
                 constexpr uint LD = 72u;\n\
                 threadgroup half s_w_all[8 * 16 * LD];\n\
                 threadgroup half* s_w = s_w_all + sg * (16u * LD);\n\
                 constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(16, 16, 64, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);\n\
                 mpp::tensor_ops::matmul2d<desc, execution_simdgroup> op;\n\
                 auto tA0 = tensor<device bfloat, dextents<int, 2>, tensor_inline>(const_cast<device bfloat*>(x) + ulong(m0) * ulong(p.k), dextents<int, 2>(int(p.k), int(p.m - m0)));\n\
                 auto tB = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(s_w, dextents<int, 2>(int(LD), 16)).slice(0, 0);\n\
                 auto cg = op.get_destination_cooperative_tensor<decltype(tA0.slice(0, 0)), decltype(tB), float>();\n\
                 auto cu = op.get_destination_cooperative_tensor<decltype(tA0.slice(0, 0)), decltype(tB), float>();\n\
                 #pragma clang loop unroll(full)\n\
                 for (int i = 0; i < cg.get_capacity(); ++i) {{ if (cg.is_valid_element(i)) {{ cg[i] = 0.0f; cu[i] = 0.0f; }} }}\n\
                 uint w_row_l = lane >> 1u, w_pr_l = lane & 1u, w_row_g = n0 + w_row_l;\n\
                 threadgroup half4* sw4 = (threadgroup half4*)(&s_w[w_row_l * LD + w_pr_l * 32u]);\n\
                 for (uint k0 = sg * 64u; k0 < p.k; k0 += 512u) {{\n\
                     uint blk0 = (k0 >> 4u) + w_pr_l * 2u;\n\
                     auto tA = tA0.slice(int(k0), 0);\n\
                     if (w_row_g < p.n && blk0 + 1u < n_blk) {{\n\
                         uint4 wv = *(device const uint4*)(w_gate + ulong(w_row_g) * ulong(half_k) + ulong(blk0) * 8ul);\n\
                         ushort sc_pair = *(device const ushort*)(sc_gate + ulong(w_row_g) * ulong(n_blk) + ulong(blk0));\n\
                         laminar_metal::unpack32_nvfp4_to_half4(sw4, wv, sc_pair);\n\
                     }} else {{ for (uint j = 0u; j < 8u; ++j) sw4[j] = half4(0.0h); }}\n\
                     simdgroup_barrier(mem_flags::mem_threadgroup);\n\
                     op.run(tA, tB, cg);\n\
                     simdgroup_barrier(mem_flags::mem_threadgroup);\n\
                     if (w_row_g < p.n && blk0 + 1u < n_blk) {{\n\
                         uint4 wv = *(device const uint4*)(w_up + ulong(w_row_g) * ulong(half_k) + ulong(blk0) * 8ul);\n\
                         ushort sc_pair = *(device const ushort*)(sc_up + ulong(w_row_g) * ulong(n_blk) + ulong(blk0));\n\
                         laminar_metal::unpack32_nvfp4_to_half4(sw4, wv, sc_pair);\n\
                     }} else {{ for (uint j = 0u; j < 8u; ++j) sw4[j] = half4(0.0h); }}\n\
                     simdgroup_barrier(mem_flags::mem_threadgroup);\n\
                     op.run(tA, tB, cu);\n\
                     simdgroup_barrier(mem_flags::mem_threadgroup);\n\
                 }}\n\
                 threadgroup_barrier(mem_flags::mem_threadgroup);\n\
                 threadgroup float* s_red_g = (threadgroup float*)s_w_all;\n\
                 threadgroup float* s_red_u = s_red_g + 8u * 256u;\n\
                 auto tCg = tensor<threadgroup float, dextents<int, 2>, tensor_inline>(s_red_g + sg * 256u, dextents<int, 2>(16, 16));\n\
                 auto tCu = tensor<threadgroup float, dextents<int, 2>, tensor_inline>(s_red_u + sg * 256u, dextents<int, 2>(16, 16));\n\
                 cg.store(tCg); cu.store(tCu);\n\
                 threadgroup_barrier(mem_flags::mem_threadgroup);\n\
                 if (tid < 256u) {{\n\
                     float gsum = 0.0f, usum = 0.0f;\n\
                     #pragma clang loop unroll(full)\n\
                     for (uint s = 0u; s < 8u; ++s) {{ gsum += s_red_g[s * 256u + tid]; usum += s_red_u[s * 256u + tid]; }}\n\
                     uint gm = m0 + (tid >> 4u), gn = n0 + (tid & 15u);\n\
                     if (gm < p.m && gn < p.n) y[ulong(gm) * ulong(p.n) + ulong(gn)] = bfloat(::silu_f32(gsum * p.gs2_gate) * (usum * p.gs2_up));\n\
                 }}\n\
             #else\n\
                 uint n0 = tgid.x * 32u, m0 = tgid.y * 16u;\n\
                 uint half_k = p.k >> 1u, n_blk = p.k >> 4u;\n\
                 threadgroup half s_x[16 * 64], s_wg[32 * 64], s_wu[32 * 64];\n\
                 uint sg_m = sg >> 1u, sg_n = sg & 1u;\n\
                 simdgroup_float8x8 ag0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n\
                 simdgroup_float8x8 ag1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n\
                 simdgroup_float8x8 au0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n\
                 simdgroup_float8x8 au1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n\
                 uint xm_l = tid >> 3u, xk_l = (tid & 7u) * 8u, xm_g = m0 + xm_l;\n\
                 bool is_up = (tid >= 64u);\n\
                 uint lt = tid & 63u, w_row_l = lt >> 1u, w_pr_l = lt & 1u, w_row_g = n0 + w_row_l;\n\
                 for (uint k0 = 0u; k0 < p.k; k0 += 64u) {{\n\
                     threadgroup half4* sx4 = (threadgroup half4*)(&s_x[xm_l * 64u + xk_l]);\n\
                     if (xm_g < p.m && k0 + xk_l + 7u < p.k) {{\n\
                         device const bfloat4* xp4 = (device const bfloat4*)(x + ulong(xm_g) * ulong(p.k) + ulong(k0 + xk_l));\n\
                         sx4[0] = half4(xp4[0]); sx4[1] = half4(xp4[1]);\n\
                     }} else {{ sx4[0] = half4(0.0h); sx4[1] = half4(0.0h); }}\n\
                     uint blk0 = (k0 >> 4u) + w_pr_l * 2u;\n\
                     threadgroup half4* sw4 = (threadgroup half4*)(is_up ? &s_wu[w_row_l * 64u + w_pr_l * 32u] : &s_wg[w_row_l * 64u + w_pr_l * 32u]);\n\
                     device const uchar* wp = is_up ? w_up : w_gate;\n\
                     device const uchar* sp = is_up ? sc_up : sc_gate;\n\
                     if (w_row_g < p.n && blk0 + 1u < n_blk) {{\n\
                         uint4 wv = *(device const uint4*)(wp + ulong(w_row_g) * ulong(half_k) + ulong(blk0) * 8ul);\n\
                         ushort sc_pair = *(device const ushort*)(sp + ulong(w_row_g) * ulong(n_blk) + ulong(blk0));\n\
                         laminar_metal::unpack32_nvfp4_to_half4(sw4, wv, sc_pair);\n\
                     }} else {{ for (uint j = 0u; j < 8u; ++j) sw4[j] = half4(0.0h); }}\n\
                     threadgroup_barrier(mem_flags::mem_threadgroup);\n\
                     for (uint kk = 0u; kk < 64u; kk += 8u) {{\n\
                         simdgroup_half8x8 a_mat, bg0, bg1, bu0, bu1;\n\
                         simdgroup_load(a_mat, s_x + (sg_m * 8u) * 64u + kk, 64u);\n\
                         simdgroup_load(bg0, s_wg + (sg_n * 16u + 0u) * 64u + kk, 64u, ulong2(0, 0), true);\n\
                         simdgroup_load(bg1, s_wg + (sg_n * 16u + 8u) * 64u + kk, 64u, ulong2(0, 0), true);\n\
                         simdgroup_load(bu0, s_wu + (sg_n * 16u + 0u) * 64u + kk, 64u, ulong2(0, 0), true);\n\
                         simdgroup_load(bu1, s_wu + (sg_n * 16u + 8u) * 64u + kk, 64u, ulong2(0, 0), true);\n\
                         simdgroup_multiply_accumulate(ag0, a_mat, bg0, ag0);\n\
                         simdgroup_multiply_accumulate(ag1, a_mat, bg1, ag1);\n\
                         simdgroup_multiply_accumulate(au0, a_mat, bu0, au0);\n\
                         simdgroup_multiply_accumulate(au1, a_mat, bu1, au1);\n\
                     }}\n\
                     threadgroup_barrier(mem_flags::mem_threadgroup);\n\
                 }}\n\
                 threadgroup float* og = (threadgroup float*)s_wg, *ou = (threadgroup float*)s_wu;\n\
                 simdgroup_store(ag0, og + (sg_m * 8u) * 32u + sg_n * 16u + 0u, 32u);\n\
                 simdgroup_store(ag1, og + (sg_m * 8u) * 32u + sg_n * 16u + 8u, 32u);\n\
                 simdgroup_store(au0, ou + (sg_m * 8u) * 32u + sg_n * 16u + 0u, 32u);\n\
                 simdgroup_store(au1, ou + (sg_m * 8u) * 32u + sg_n * 16u + 8u, 32u);\n\
                 threadgroup_barrier(mem_flags::mem_threadgroup);\n\
                 for (uint idx = tid; idx < 16u * 32u; idx += 128u) {{\n\
                     uint gm = m0 + (idx >> 5u), gn = n0 + (idx & 31u);\n\
                     if (gm < p.m && gn < p.n) y[ulong(gm) * ulong(p.n) + ulong(gn)] = bfloat(::silu_f32(og[idx] * p.gs2_gate) * (ou[idx] * p.gs2_up));\n\
                 }}\n\
             #endif"
        );
        return;
    }

    // Metal 4 NA 8-SG Split-K for Single, MultiConcat (QKVG), and LmHead.
    let (n_expr, gs2_expr) = match fusion {
        OutputFusion::MultiConcat => {
            emit_qkvg_mux_metal(out, 16, 4, "tgid.x", true);
            ("n", "gs2")
        }
        OutputFusion::LmHead => {
            let _ = writeln!(out, "    uint n0 = tgid.x * 16u;");
            ("p.vocab", "p.gs2")
        }
        _ => {
            let _ = writeln!(out, "    uint n0 = tgid.x * 16u;");
            ("p.n", "p.gs2")
        }
    };
    if fusion != OutputFusion::LmHead {
        let _ = writeln!(out, "    uint half_k = p.k >> 1u, n_blk = p.k >> 4u;");
    }
    let _ = writeln!(
        out,
        "    uint m0 = tgid.y * 16u;\n\
             if (n0 >= {n_expr} || m0 >= p.m) return;\n\
             constexpr uint LD = 72u;\n\
             threadgroup half s_w_all[8 * 16 * LD];\n\
             threadgroup half* s_w = s_w_all + sg * (16u * LD);\n\
             constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(16, 16, 64, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);\n\
             mpp::tensor_ops::matmul2d<desc, execution_simdgroup> op;\n\
             auto tA0 = tensor<device bfloat, dextents<int, 2>, tensor_inline>(const_cast<device bfloat*>(x) + ulong(m0) * ulong(p.k), dextents<int, 2>(int(p.k), int(p.m - m0)));\n\
             auto tB = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(s_w, dextents<int, 2>(int(LD), 16)).slice(0, 0);\n\
             auto c_coop = op.get_destination_cooperative_tensor<decltype(tA0.slice(0, 0)), decltype(tB), float>();\n\
             #pragma clang loop unroll(full)\n\
             for (int i = 0; i < c_coop.get_capacity(); ++i) {{ if (c_coop.is_valid_element(i)) c_coop[i] = 0.0f; }}\n\
             uint w_row_l = lane >> 1u, w_pr_l = lane & 1u, w_row_g = n0 + w_row_l;\n\
             threadgroup half4* sw4 = (threadgroup half4*)(&s_w[w_row_l * LD + w_pr_l * 32u]);\n\
             for (uint k0 = sg * 64u; k0 < p.k; k0 += 512u) {{\n\
                 uint blk0 = (k0 >> 4u) + w_pr_l * 2u;\n\
                 if (w_row_g < {n_expr} && blk0 + 1u < n_blk) {{\n\
                     uint4 wv = *(device const uint4*)(w_u8 + ulong(w_row_g) * ulong(half_k) + ulong(blk0) * 8ul);\n\
                     ushort sc_pair = *(device const ushort*)(sc_u8 + ulong(w_row_g) * ulong(n_blk) + ulong(blk0));\n\
                     laminar_metal::unpack32_nvfp4_to_half4(sw4, wv, sc_pair);\n\
                 }} else {{ for (uint j = 0u; j < 8u; ++j) sw4[j] = half4(0.0h); }}\n\
                 simdgroup_barrier(mem_flags::mem_threadgroup);\n\
                 auto tA = tA0.slice(int(k0), 0);\n\
                 op.run(tA, tB, c_coop);\n\
                 simdgroup_barrier(mem_flags::mem_threadgroup);\n\
             }}\n\
             threadgroup_barrier(mem_flags::mem_threadgroup);\n\
             threadgroup float* s_red = (threadgroup float*)s_w_all;\n\
             auto tC = tensor<threadgroup float, dextents<int, 2>, tensor_inline>(s_red + sg * 256u, dextents<int, 2>(16, 16));\n\
             c_coop.store(tC);\n\
             threadgroup_barrier(mem_flags::mem_threadgroup);\n\
             if (tid < 256u) {{\n\
                 float sum = 0.0f;\n\
                 #pragma clang loop unroll(full)\n\
                 for (uint s = 0u; s < 8u; ++s) sum += s_red[s * 256u + tid];\n\
                 uint gm = m0 + (tid >> 4u), gn = n0 + (tid & 15u);\n\
                 if (gm < p.m && gn < {n_expr}) {{"
    );
    if fusion == OutputFusion::LmHead {
        let _ = writeln!(
            out,
            "            float v = sum * (p.gs2 * p.out_mul);\n\
                         if (p.softcap > 0.0f) v = p.softcap * tanh(v / p.softcap);\n\
                         logits[ulong(gm) * ulong(p.vocab) + ulong(gn)] = v;\n\
                     }}\n\
                 }}\n\
             #else"
        );
    } else if add_inplace {
        let _ = writeln!(
            out,
            "            ulong di = ulong(gm) * ulong({n_expr}) + ulong(gn);\n\
                         y[di] = bfloat(float(y[di]) + sum * {gs2_expr});\n\
                     }}\n\
                 }}\n\
             #else"
        );
    } else {
        let _ = writeln!(
            out,
            "            y[ulong(gm) * ulong({n_expr}) + ulong(gn)] = bfloat(sum * {gs2_expr});\n\
                     }}\n\
                 }}\n\
             #else"
        );
    }

    // MSL 3.1 simdgroup_half8x8 fallbacks matching exact host grid/threadgroup launch sizes.
    let msl3_single_store = if add_inplace {
        "bfloat(float(y[di]) + s_out[idx] * p.gs2)"
    } else {
        "bfloat(s_out[idx] * p.gs2)"
    };
    match fusion {
        OutputFusion::Single => {
            let _ = writeln!(
                out,
                "    uint n0 = tgid.x * 16u, m0 = tgid.y * 16u;\n\
                     uint half_k = p.k >> 1u, n_blk = p.k >> 4u;\n\
                     threadgroup half s_x[16 * 64], s_w[16 * 64];\n\
                     simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n\
                     simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n\
                     uint xm_l = tid >> 2u, xk_l = (tid & 3u) * 16u, xm_g = m0 + xm_l;\n\
                     uint w_row_l = tid >> 2u, w_blk_l = tid & 3u, w_row_g = n0 + w_row_l;\n\
                     for (uint k0 = 0u; k0 < p.k; k0 += 64u) {{\n\
                         threadgroup half4* sx4 = (threadgroup half4*)(&s_x[xm_l * 64u + xk_l]);\n\
                         if (xm_g < p.m) {{\n\
                             if (k0 + xk_l + 15u < p.k) {{\n\
                                 device const bfloat4* xp4 = (device const bfloat4*)(x + ulong(xm_g) * ulong(p.k) + ulong(k0 + xk_l));\n\
                                 sx4[0] = half4(xp4[0]); sx4[1] = half4(xp4[1]); sx4[2] = half4(xp4[2]); sx4[3] = half4(xp4[3]);\n\
                             }} else {{\n\
                                 device const bfloat* xp = x + ulong(xm_g) * ulong(p.k);\n\
                                 threadgroup half* sx = &s_x[xm_l * 64u + xk_l];\n\
                                 for (uint j = 0u; j < 16u; ++j) sx[j] = (k0 + xk_l + j < p.k) ? half(float(xp[k0 + xk_l + j])) : half(0.0h);\n\
                             }}\n\
                         }} else {{ sx4[0] = half4(0.0h); sx4[1] = half4(0.0h); sx4[2] = half4(0.0h); sx4[3] = half4(0.0h); }}\n\
                         uint blk = (k0 >> 4u) + w_blk_l;\n\
                         threadgroup half4* sw4 = (threadgroup half4*)(&s_w[w_row_l * 64u + w_blk_l * 16u]);\n\
                         if (w_row_g < p.n && blk < n_blk) {{\n\
                             uint2 wv = *(device const uint2*)(w_u8 + ulong(w_row_g) * ulong(half_k) + ulong(blk) * 8ul);\n\
                             half2 s0 = half2(laminar_metal::E4M3_POS_H[sc_u8[ulong(w_row_g) * ulong(n_blk) + ulong(blk)] & 0x7Fu]);\n\
                             sw4[0] = half4(laminar_metal::E2M1_PAIR_H2[wv.x & 255u] * s0, laminar_metal::E2M1_PAIR_H2[(wv.x >> 8u) & 255u] * s0);\n\
                             sw4[1] = half4(laminar_metal::E2M1_PAIR_H2[(wv.x >> 16u) & 255u] * s0, laminar_metal::E2M1_PAIR_H2[wv.x >> 24u] * s0);\n\
                             sw4[2] = half4(laminar_metal::E2M1_PAIR_H2[wv.y & 255u] * s0, laminar_metal::E2M1_PAIR_H2[(wv.y >> 8u) & 255u] * s0);\n\
                             sw4[3] = half4(laminar_metal::E2M1_PAIR_H2[(wv.y >> 16u) & 255u] * s0, laminar_metal::E2M1_PAIR_H2[wv.y >> 24u] * s0);\n\
                         }} else {{ sw4[0] = half4(0.0h); sw4[1] = half4(0.0h); sw4[2] = half4(0.0h); sw4[3] = half4(0.0h); }}\n\
                         threadgroup_barrier(mem_flags::mem_threadgroup);\n\
                         for (uint kk = 0u; kk < 64u; kk += 8u) {{\n\
                             simdgroup_half8x8 a_mat, b0_mat, b1_mat;\n\
                             simdgroup_load(a_mat, s_x + (sg * 8u) * 64u + kk, 64u);\n\
                             simdgroup_load(b0_mat, s_w + 0u * 64u + kk, 64u, ulong2(0, 0), true);\n\
                             simdgroup_load(b1_mat, s_w + 8u * 64u + kk, 64u, ulong2(0, 0), true);\n\
                             simdgroup_multiply_accumulate(acc0, a_mat, b0_mat, acc0);\n\
                             simdgroup_multiply_accumulate(acc1, a_mat, b1_mat, acc1);\n\
                         }}\n\
                         threadgroup_barrier(mem_flags::mem_threadgroup);\n\
                     }}\n\
                     threadgroup float* s_out = (threadgroup float*)s_w;\n\
                     simdgroup_store(acc0, s_out + (sg * 8u) * 16u + 0u, 16u);\n\
                     simdgroup_store(acc1, s_out + (sg * 8u) * 16u + 8u, 16u);\n\
                     threadgroup_barrier(mem_flags::mem_threadgroup);\n\
                     for (uint idx = tid; idx < 16u * 16u; idx += 64u) {{\n\
                         uint gm = m0 + (idx >> 4u), gn = n0 + (idx & 15u);\n\
                         if (gm < p.m && gn < p.n) {{ ulong di = ulong(gm) * ulong(p.n) + ulong(gn); y[di] = {msl3_single_store}; }}\n\
                     }}"
            );
        }
        OutputFusion::MultiConcat => {
            emit_qkvg_mux_metal(out, 32, 5, "tgid.x", true);
            let _ = writeln!(
                out,
                "    if (n0 >= n) return;\n\
                     uint m0 = tgid.y * 16u, half_k = p.k >> 1u, n_blk = p.k >> 4u;\n\
                     threadgroup half s_x[16 * 64], s_w[32 * 64];\n\
                     uint sg_m = sg >> 1u, sg_n = sg & 1u;\n\
                     simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n\
                     simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n\
                     uint xm_l = tid >> 3u, xk_l = (tid & 7u) * 8u, xm_g = m0 + xm_l;\n\
                     uint w_row_l = tid >> 2u, w_blk_l = tid & 3u, w_row_g = n0 + w_row_l;\n\
                     for (uint k0 = 0u; k0 < p.k; k0 += 64u) {{\n\
                         threadgroup half4* sx4 = (threadgroup half4*)(&s_x[xm_l * 64u + xk_l]);\n\
                         if (xm_g < p.m) {{\n\
                             if (k0 + xk_l + 7u < p.k) {{\n\
                                 device const bfloat4* xp4 = (device const bfloat4*)(x + ulong(xm_g) * ulong(p.k) + ulong(k0 + xk_l));\n\
                                 sx4[0] = half4(xp4[0]); sx4[1] = half4(xp4[1]);\n\
                             }} else {{\n\
                                 device const bfloat* xp = x + ulong(xm_g) * ulong(p.k);\n\
                                 threadgroup half* sx = &s_x[xm_l * 64u + xk_l];\n\
                                 for (uint j = 0u; j < 8u; ++j) sx[j] = (k0 + xk_l + j < p.k) ? half(float(xp[k0 + xk_l + j])) : half(0.0h);\n\
                             }}\n\
                         }} else {{ sx4[0] = half4(0.0h); sx4[1] = half4(0.0h); }}\n\
                         uint blk = (k0 >> 4u) + w_blk_l;\n\
                         threadgroup half4* sw4 = (threadgroup half4*)(&s_w[w_row_l * 64u + w_blk_l * 16u]);\n\
                         if (w_row_g < n && blk < n_blk) {{\n\
                             uint2 wv = *(device const uint2*)(w_u8 + ulong(w_row_g) * ulong(half_k) + ulong(blk) * 8ul);\n\
                             half2 s0 = half2(laminar_metal::E4M3_POS_H[sc_u8[ulong(w_row_g) * ulong(n_blk) + ulong(blk)] & 0x7Fu]);\n\
                             sw4[0] = half4(laminar_metal::E2M1_PAIR_H2[wv.x & 255u] * s0, laminar_metal::E2M1_PAIR_H2[(wv.x >> 8u) & 255u] * s0);\n\
                             sw4[1] = half4(laminar_metal::E2M1_PAIR_H2[(wv.x >> 16u) & 255u] * s0, laminar_metal::E2M1_PAIR_H2[wv.x >> 24u] * s0);\n\
                             sw4[2] = half4(laminar_metal::E2M1_PAIR_H2[wv.y & 255u] * s0, laminar_metal::E2M1_PAIR_H2[(wv.y >> 8u) & 255u] * s0);\n\
                             sw4[3] = half4(laminar_metal::E2M1_PAIR_H2[(wv.y >> 16u) & 255u] * s0, laminar_metal::E2M1_PAIR_H2[wv.y >> 24u] * s0);\n\
                         }} else {{ sw4[0] = half4(0.0h); sw4[1] = half4(0.0h); sw4[2] = half4(0.0h); sw4[3] = half4(0.0h); }}\n\
                         threadgroup_barrier(mem_flags::mem_threadgroup);\n\
                         for (uint kk = 0u; kk < 64u; kk += 8u) {{\n\
                             simdgroup_half8x8 a_mat, b0_mat, b1_mat;\n\
                             simdgroup_load(a_mat, s_x + (sg_m * 8u) * 64u + kk, 64u);\n\
                             simdgroup_load(b0_mat, s_w + (sg_n * 16u + 0u) * 64u + kk, 64u, ulong2(0, 0), true);\n\
                             simdgroup_load(b1_mat, s_w + (sg_n * 16u + 8u) * 64u + kk, 64u, ulong2(0, 0), true);\n\
                             simdgroup_multiply_accumulate(acc0, a_mat, b0_mat, acc0);\n\
                             simdgroup_multiply_accumulate(acc1, a_mat, b1_mat, acc1);\n\
                         }}\n\
                         threadgroup_barrier(mem_flags::mem_threadgroup);\n\
                     }}\n\
                     threadgroup float* s_out = (threadgroup float*)s_w;\n\
                     simdgroup_store(acc0, s_out + (sg_m * 8u) * 32u + sg_n * 16u + 0u, 32u);\n\
                     simdgroup_store(acc1, s_out + (sg_m * 8u) * 32u + sg_n * 16u + 8u, 32u);\n\
                     threadgroup_barrier(mem_flags::mem_threadgroup);\n\
                     for (uint idx = tid; idx < 16u * 32u; idx += 128u) {{\n\
                         uint gm = m0 + (idx >> 5u), gn = n0 + (idx & 31u);\n\
                         if (gm < p.m && gn < n) y[ulong(gm) * ulong(n) + ulong(gn)] = bfloat(s_out[idx] * gs2);\n\
                     }}"
            );
        }
        OutputFusion::LmHead => {
            let _ = writeln!(
                out,
                "    uint n0 = tgid.x * 64u, m0 = tgid.y * 16u;\n\
                     threadgroup half s_x[16 * 64], s_w[64 * 64];\n\
                     uint sg_m = sg >> 1u, sg_n = sg & 1u;\n\
                     simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n\
                     simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n\
                     simdgroup_float8x8 acc2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n\
                     simdgroup_float8x8 acc3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n\
                     uint xm_l = tid >> 3u, xk_l = (tid & 7u) * 8u, xm_g = m0 + xm_l;\n\
                     uint w_row_l = tid >> 1u, w_pr_l = tid & 1u, w_row_g = n0 + w_row_l;\n\
                     for (uint k0 = 0u; k0 < p.k; k0 += 64u) {{\n\
                         threadgroup half4* sx4 = (threadgroup half4*)(&s_x[xm_l * 64u + xk_l]);\n\
                         if (xm_g < p.m) {{\n\
                             if (k0 + xk_l + 7u < p.k) {{\n\
                                 device const bfloat4* xp4 = (device const bfloat4*)(x + ulong(xm_g) * ulong(p.k) + ulong(k0 + xk_l));\n\
                                 sx4[0] = half4(xp4[0]); sx4[1] = half4(xp4[1]);\n\
                             }} else {{\n\
                                 device const bfloat* xp = x + ulong(xm_g) * ulong(p.k);\n\
                                 threadgroup half* sx = &s_x[xm_l * 64u + xk_l];\n\
                                 for (uint j = 0u; j < 8u; ++j) sx[j] = (k0 + xk_l + j < p.k) ? half(float(xp[k0 + xk_l + j])) : half(0.0h);\n\
                             }}\n\
                         }} else {{ sx4[0] = half4(0.0h); sx4[1] = half4(0.0h); }}\n\
                         uint blk0 = (k0 >> 4u) + w_pr_l * 2u;\n\
                         threadgroup half4* sw4 = (threadgroup half4*)(&s_w[w_row_l * 64u + w_pr_l * 32u]);\n\
                         if (w_row_g < p.vocab && blk0 + 1u < n_blk) {{\n\
                             uint4 wv = *(device const uint4*)(w_u8 + ulong(w_row_g) * ulong(half_k) + ulong(blk0) * 8ul);\n\
                             ushort sc_pair = *(device const ushort*)(sc_u8 + ulong(w_row_g) * ulong(n_blk) + ulong(blk0));\n\
                             laminar_metal::unpack32_nvfp4_to_half4(sw4, wv, sc_pair);\n\
                         }} else {{ for (uint j = 0u; j < 8u; ++j) sw4[j] = half4(0.0h); }}\n\
                         threadgroup_barrier(mem_flags::mem_threadgroup);\n\
                         for (uint kk = 0u; kk < 64u; kk += 8u) {{\n\
                             simdgroup_half8x8 a_mat, b0_mat, b1_mat, b2_mat, b3_mat;\n\
                             simdgroup_load(a_mat, s_x + (sg_m * 8u) * 64u + kk, 64u);\n\
                             simdgroup_load(b0_mat, s_w + (sg_n * 32u +  0u) * 64u + kk, 64u, ulong2(0, 0), true);\n\
                             simdgroup_load(b1_mat, s_w + (sg_n * 32u +  8u) * 64u + kk, 64u, ulong2(0, 0), true);\n\
                             simdgroup_load(b2_mat, s_w + (sg_n * 32u + 16u) * 64u + kk, 64u, ulong2(0, 0), true);\n\
                             simdgroup_load(b3_mat, s_w + (sg_n * 32u + 24u) * 64u + kk, 64u, ulong2(0, 0), true);\n\
                             simdgroup_multiply_accumulate(acc0, a_mat, b0_mat, acc0);\n\
                             simdgroup_multiply_accumulate(acc1, a_mat, b1_mat, acc1);\n\
                             simdgroup_multiply_accumulate(acc2, a_mat, b2_mat, acc2);\n\
                             simdgroup_multiply_accumulate(acc3, a_mat, b3_mat, acc3);\n\
                         }}\n\
                         threadgroup_barrier(mem_flags::mem_threadgroup);\n\
                     }}\n\
                     threadgroup float* s_out = (threadgroup float*)s_w;\n\
                     simdgroup_store(acc0, s_out + (sg_m * 8u) * 64u + sg_n * 32u +  0u, 64u);\n\
                     simdgroup_store(acc1, s_out + (sg_m * 8u) * 64u + sg_n * 32u +  8u, 64u);\n\
                     simdgroup_store(acc2, s_out + (sg_m * 8u) * 64u + sg_n * 32u + 16u, 64u);\n\
                     simdgroup_store(acc3, s_out + (sg_m * 8u) * 64u + sg_n * 32u + 24u, 64u);\n\
                     threadgroup_barrier(mem_flags::mem_threadgroup);\n\
                     float scale = p.gs2 * p.out_mul;\n\
                     for (uint idx = tid; idx < 16u * 64u; idx += 128u) {{\n\
                         uint gm = m0 + (idx >> 6u), gn = n0 + (idx & 63u);\n\
                         if (gm < p.m && gn < p.vocab) {{\n\
                             float v = s_out[idx] * scale;\n\
                             if (p.softcap > 0.0f) v = p.softcap * tanh(v / p.softcap);\n\
                             logits[ulong(gm) * ulong(p.vocab) + ulong(gn)] = v;\n\
                         }}\n\
                     }}"
            );
        }
        OutputFusion::DualSwiGlu => unreachable!("handled above"),
    }
    let _ = writeln!(out, "#endif");
}

#[expect(
    clippy::too_many_lines,
    reason = "Emits Apple M5+ Metal 4 NA BM=128 BN=64 double-buffered prefill kernels for Single, MultiConcat, and DualSwiGlu."
)]
fn emit_w4a16_prefill_metal(
    out: &mut String,
    fusion: OutputFusion,
    _buffers: &[(&str, QuantEncoding, bool)],
) {
    let _ = writeln!(
        out,
        "#if SIPHON_HAS_METAL4_MPP\n\
             uint lin = tgid.y * ntg.x + tgid.x;\n\
             constexpr uint GN = 8u;\n\
             uint g_ctas = GN * ntg.y;\n\
             uint gid = lin / g_ctas;\n\
             uint first_n = gid * GN;\n\
             uint gn_cnt = min(ntg.x - first_n, GN);\n\
             uint in_g = lin - gid * g_ctas;\n\
             uint bx = first_n + (in_g % gn_cnt);\n\
             uint m0 = (in_g / gn_cnt) * 128u;"
    );

    if fusion == OutputFusion::DualSwiGlu {
        let _ = writeln!(
            out,
            "    uint n0 = bx * 64u;\n\
                 if (n0 >= p.n || m0 >= p.m) return;\n\
                 uint half_k = p.k >> 1u, n_blk = p.k >> 4u;\n\
                 constexpr uint LD = 40u, SLOT = 64u * LD;\n\
                 threadgroup half s_wg_all[2 * SLOT], s_wu_all[2 * SLOT];\n\
                 constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(128, 64, 32, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);\n\
                 mpp::tensor_ops::matmul2d<desc, execution_simdgroups<8>> op;\n\
                 auto tA0 = tensor<device bfloat, dextents<int, 2>, tensor_inline>(const_cast<device bfloat*>(x) + ulong(m0) * ulong(p.k), dextents<int, 2>(int(p.k), int(p.m - m0)));\n\
                 auto tBg0 = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(s_wg_all, dextents<int, 2>(int(LD), 64)).slice(0, 0);\n\
                 auto tBg1 = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(s_wg_all + SLOT, dextents<int, 2>(int(LD), 64)).slice(0, 0);\n\
                 auto tBu0 = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(s_wu_all, dextents<int, 2>(int(LD), 64)).slice(0, 0);\n\
                 auto tBu1 = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(s_wu_all + SLOT, dextents<int, 2>(int(LD), 64)).slice(0, 0);\n\
                 auto cg = op.get_destination_cooperative_tensor<decltype(tA0.slice(0, 0)), decltype(tBg0), float>();\n\
                 auto cu = op.get_destination_cooperative_tensor<decltype(tA0.slice(0, 0)), decltype(tBu0), float>();\n\
                 #pragma clang loop unroll(full)\n\
                 for (int i = 0; i < cg.get_capacity(); ++i) {{ if (cg.is_valid_element(i)) {{ cg[i] = 0.0f; cu[i] = 0.0f; }} }}\n\
                 bool is_up = (tid >= 128u);\n\
                 uint ltid = tid & 127u;\n\
                 device const uchar* wp = is_up ? w_up : w_gate;\n\
                 device const uchar* sp = is_up ? sc_up : sc_gate;\n\
                 threadgroup half* sw_base = is_up ? s_wu_all : s_wg_all;\n\
                 uint buf = 0u;\n\
                 for (uint k0 = 0u; k0 < p.k; k0 += 32u) {{\n\
                     threadgroup half* sw_dst = sw_base + buf * SLOT;\n\
                     if (ltid < 64u) {{\n\
                         uint w_row_g = n0 + ltid, blk0 = k0 >> 4u;\n\
                         threadgroup half4* sw4 = (threadgroup half4*)(&sw_dst[ltid * LD]);\n\
                         if (w_row_g < p.n && blk0 + 1u < n_blk) {{\n\
                             uint4 wv = *(device const uint4*)(wp + ulong(w_row_g) * ulong(half_k) + ulong(blk0) * 8ul);\n\
                             ushort sc_pair = *(device const ushort*)(sp + ulong(w_row_g) * ulong(n_blk) + ulong(blk0));\n\
                             laminar_metal::unpack32_nvfp4_to_half4(sw4, wv, sc_pair);\n\
                         }} else {{ for (uint j = 0u; j < 8u; ++j) sw4[j] = half4(0.0h); }}\n\
                     }}\n\
                     threadgroup_barrier(mem_flags::mem_threadgroup);\n\
                     auto tA = tA0.slice(int(k0), 0);\n\
                     if (buf == 0u) {{ op.run(tA, tBg0, cg); op.run(tA, tBu0, cu); }}\n\
                     else           {{ op.run(tA, tBg1, cg); op.run(tA, tBu1, cu); }}\n\
                     buf ^= 1u;\n\
                 }}\n\
                 #pragma clang loop unroll(full)\n\
                 for (int i = 0; i < cg.get_capacity(); ++i) {{\n\
                     if (cg.is_valid_element(i)) {{\n\
                         auto idx = cg.get_multidimensional_index(i);\n\
                         uint gm = m0 + uint(idx[1]), gn = n0 + uint(idx[0]);\n\
                         if (gm < p.m && gn < p.n) y[ulong(gm) * ulong(p.n) + ulong(gn)] = bfloat(::silu_f32(cg[i] * p.gs2_gate) * (cu[i] * p.gs2_up));\n\
                     }}\n\
                 }}\n\
             #else\n\
                 uint n0 = tgid.x * 64u, m0_tile = tgid.y * 128u;\n\
                 if (n0 >= p.n || m0_tile >= p.m) return;\n\
                 uint half_k = p.k >> 1u, n_blk = p.k >> 4u;\n\
                 threadgroup half s_x[16 * 64], s_wg[64 * 64], s_wu[64 * 64];\n\
                 uint sg_m = sg >> 2u, sg_n = sg & 3u;\n\
                 uint xm_l = tid >> 4u, xk_l = (tid & 15u) * 4u;\n\
                 bool is_up = (tid >= 128u);\n\
                 uint lt = tid & 127u, w_row_l = lt >> 1u, w_pr_l = lt & 1u, w_row_g = n0 + w_row_l;\n\
                 for (uint m_sub = 0u; m_sub < 128u; m_sub += 16u) {{\n\
                     uint m0 = m0_tile + m_sub;\n\
                     if (m0 >= p.m) break;\n\
                     simdgroup_float8x8 ag0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n\
                     simdgroup_float8x8 ag1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n\
                     simdgroup_float8x8 au0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n\
                     simdgroup_float8x8 au1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n\
                     uint xm_g = m0 + xm_l;\n\
                     for (uint k0 = 0u; k0 < p.k; k0 += 64u) {{\n\
                         threadgroup half4* sx4 = (threadgroup half4*)(&s_x[xm_l * 64u + xk_l]);\n\
                         if (xm_g < p.m) {{\n\
                             if (k0 + xk_l + 3u < p.k) {{\n\
                                 sx4[0] = half4(*(device const bfloat4*)(x + ulong(xm_g) * ulong(p.k) + ulong(k0 + xk_l)));\n\
                             }} else {{\n\
                                 device const bfloat* xp = x + ulong(xm_g) * ulong(p.k);\n\
                                 threadgroup half* sx = &s_x[xm_l * 64u + xk_l];\n\
                                 for (uint j = 0u; j < 4u; ++j) sx[j] = (k0 + xk_l + j < p.k) ? half(float(xp[k0 + xk_l + j])) : half(0.0h);\n\
                             }}\n\
                         }} else {{ sx4[0] = half4(0.0h); }}\n\
                         uint blk0 = (k0 >> 4u) + w_pr_l * 2u;\n\
                         threadgroup half4* sw4 = (threadgroup half4*)(is_up ? &s_wu[w_row_l * 64u + w_pr_l * 32u] : &s_wg[w_row_l * 64u + w_pr_l * 32u]);\n\
                         device const uchar* wp = is_up ? w_up : w_gate;\n\
                         device const uchar* sp = is_up ? sc_up : sc_gate;\n\
                         if (w_row_g < p.n && blk0 + 1u < n_blk) {{\n\
                             uint4 wv = *(device const uint4*)(wp + ulong(w_row_g) * ulong(half_k) + ulong(blk0) * 8ul);\n\
                             ushort sc_pair = *(device const ushort*)(sp + ulong(w_row_g) * ulong(n_blk) + ulong(blk0));\n\
                             laminar_metal::unpack32_nvfp4_to_half4(sw4, wv, sc_pair);\n\
                         }} else {{ for (uint j = 0u; j < 8u; ++j) sw4[j] = half4(0.0h); }}\n\
                         threadgroup_barrier(mem_flags::mem_threadgroup);\n\
                         for (uint kk = 0u; kk < 64u; kk += 8u) {{\n\
                             simdgroup_half8x8 a_mat, bg0, bg1, bu0, bu1;\n\
                             simdgroup_load(a_mat, s_x + (sg_m * 8u) * 64u + kk, 64u);\n\
                             simdgroup_load(bg0, s_wg + (sg_n * 16u + 0u) * 64u + kk, 64u, ulong2(0, 0), true);\n\
                             simdgroup_load(bg1, s_wg + (sg_n * 16u + 8u) * 64u + kk, 64u, ulong2(0, 0), true);\n\
                             simdgroup_load(bu0, s_wu + (sg_n * 16u + 0u) * 64u + kk, 64u, ulong2(0, 0), true);\n\
                             simdgroup_load(bu1, s_wu + (sg_n * 16u + 8u) * 64u + kk, 64u, ulong2(0, 0), true);\n\
                             simdgroup_multiply_accumulate(ag0, a_mat, bg0, ag0);\n\
                             simdgroup_multiply_accumulate(ag1, a_mat, bg1, ag1);\n\
                             simdgroup_multiply_accumulate(au0, a_mat, bu0, au0);\n\
                             simdgroup_multiply_accumulate(au1, a_mat, bu1, au1);\n\
                         }}\n\
                         threadgroup_barrier(mem_flags::mem_threadgroup);\n\
                     }}\n\
                     threadgroup float* og = (threadgroup float*)s_wg;\n\
                     threadgroup float* ou = (threadgroup float*)s_wu;\n\
                     simdgroup_store(ag0, og + (sg_m * 8u) * 64u + sg_n * 16u + 0u, 64u);\n\
                     simdgroup_store(ag1, og + (sg_m * 8u) * 64u + sg_n * 16u + 8u, 64u);\n\
                     simdgroup_store(au0, ou + (sg_m * 8u) * 64u + sg_n * 16u + 0u, 64u);\n\
                     simdgroup_store(au1, ou + (sg_m * 8u) * 64u + sg_n * 16u + 8u, 64u);\n\
                     threadgroup_barrier(mem_flags::mem_threadgroup);\n\
                     for (uint idx = tid; idx < 16u * 64u; idx += 256u) {{\n\
                         uint gm = m0 + (idx >> 6u), gn = n0 + (idx & 63u);\n\
                         if (gm < p.m && gn < p.n) y[ulong(gm) * ulong(p.n) + ulong(gn)] = bfloat(::silu_f32(og[idx] * p.gs2_gate) * (ou[idx] * p.gs2_up));\n\
                     }}\n\
                     threadgroup_barrier(mem_flags::mem_threadgroup);\n\
                 }}\n\
             #endif"
        );
        return;
    }

    let (n_expr, gs2_expr) = if fusion == OutputFusion::MultiConcat {
        emit_qkvg_mux_metal(out, 64, 6, "bx", true);
        ("n", "gs2")
    } else {
        let _ = writeln!(out, "    uint n0 = bx * 64u;");
        ("p.n", "p.gs2")
    };
    let _ = writeln!(
        out,
        "    if (n0 >= {n_expr} || m0 >= p.m) return;\n\
             uint half_k = p.k >> 1u, n_blk = p.k >> 4u;\n\
             threadgroup half s_w_all[2 * 64 * 64];\n\
             constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(128, 64, 64, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);\n\
             mpp::tensor_ops::matmul2d<desc, execution_simdgroups<4>> op;\n\
             auto tA0 = tensor<device bfloat, dextents<int, 2>, tensor_inline>(const_cast<device bfloat*>(x) + ulong(m0) * ulong(p.k), dextents<int, 2>(int(p.k), int(p.m - m0)));\n\
             auto tB0 = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(s_w_all, dextents<int, 2>(64, 64));\n\
             auto tB1 = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(s_w_all + 64u * 64u, dextents<int, 2>(64, 64));\n\
             auto c_coop = op.get_destination_cooperative_tensor<decltype(tA0.slice(0, 0)), decltype(tB0), float>();\n\
             #pragma clang loop unroll(full)\n\
             for (int i = 0; i < c_coop.get_capacity(); ++i) {{ if (c_coop.is_valid_element(i)) c_coop[i] = 0.0f; }}\n\
             uint w_row_l = tid >> 1u, w_pr_l = tid & 1u, w_row_g = n0 + w_row_l;\n\
             uint buf = 0u;\n\
             for (uint k0 = 0u; k0 < p.k; k0 += 64u) {{\n\
                 threadgroup half* s_w = s_w_all + buf * (64u * 64u);\n\
                 uint blk0 = (k0 >> 4u) + w_pr_l * 2u;\n\
                 threadgroup half4* sw4 = (threadgroup half4*)(&s_w[w_row_l * 64u + w_pr_l * 32u]);\n\
                 if (w_row_g < {n_expr} && blk0 + 1u < n_blk) {{\n\
                     uint4 wv = *(device const uint4*)(w_u8 + ulong(w_row_g) * ulong(half_k) + ulong(blk0) * 8ul);\n\
                     ushort sc_pair = *(device const ushort*)(sc_u8 + ulong(w_row_g) * ulong(n_blk) + ulong(blk0));\n\
                     laminar_metal::unpack32_nvfp4_to_half4(sw4, wv, sc_pair);\n\
                 }} else {{ for (uint j = 0u; j < 8u; ++j) sw4[j] = half4(0.0h); }}\n\
                 threadgroup_barrier(mem_flags::mem_threadgroup);\n\
                 auto tA = tA0.slice(int(k0), 0);\n\
                 if (buf == 0u) op.run(tA, tB0, c_coop);\n\
                 else           op.run(tA, tB1, c_coop);\n\
                 buf ^= 1u;\n\
             }}\n\
             #pragma clang loop unroll(full)\n\
             for (int i = 0; i < c_coop.get_capacity(); ++i) {{\n\
                 if (c_coop.is_valid_element(i)) {{\n\
                     auto idx = c_coop.get_multidimensional_index(i);\n\
                     uint gm = m0 + uint(idx[1]), gn = n0 + uint(idx[0]);\n\
                     if (gm < p.m && gn < {n_expr}) y[ulong(gm) * ulong({n_expr}) + ulong(gn)] = bfloat(c_coop[i] * {gs2_expr});\n\
                 }}\n\
             }}\n\
         #else"
    );
    // MSL 3.1 4-SG (128-thread) simdgroup_half8x8 fallback matching exact (ceil(n/64), ceil(m/128)) grid.
    let (msl3_n_expr, msl3_gs2_expr) = if fusion == OutputFusion::MultiConcat {
        emit_qkvg_mux_metal(out, 64, 6, "tgid.x", true);
        ("n", "gs2")
    } else {
        let _ = writeln!(out, "    uint n0 = tgid.x * 64u;");
        ("p.n", "p.gs2")
    };
    let _ = writeln!(
        out,
        "    uint m0_tile = tgid.y * 128u;\n\
             if (n0 >= {msl3_n_expr} || m0_tile >= p.m) return;\n\
             uint half_k = p.k >> 1u, n_blk = p.k >> 4u;\n\
             threadgroup half s_x[16 * 64], s_w[64 * 64];\n\
             uint sg_m = sg >> 1u, sg_n = sg & 1u;\n\
             uint xm_l = tid >> 3u, xk_l = (tid & 7u) * 8u;\n\
             uint w_row_l = tid >> 1u, w_pr_l = tid & 1u, w_row_g = n0 + w_row_l;\n\
             for (uint m_sub = 0u; m_sub < 128u; m_sub += 16u) {{\n\
                 uint m0 = m0_tile + m_sub;\n\
                 if (m0 >= p.m) break;\n\
                 simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n\
                 simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n\
                 simdgroup_float8x8 acc2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n\
                 simdgroup_float8x8 acc3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n\
                 uint xm_g = m0 + xm_l;\n\
                 for (uint k0 = 0u; k0 < p.k; k0 += 64u) {{\n\
                     threadgroup half4* sx4 = (threadgroup half4*)(&s_x[xm_l * 64u + xk_l]);\n\
                     if (xm_g < p.m) {{\n\
                         if (k0 + xk_l + 7u < p.k) {{\n\
                             device const bfloat4* xp4 = (device const bfloat4*)(x + ulong(xm_g) * ulong(p.k) + ulong(k0 + xk_l));\n\
                             sx4[0] = half4(xp4[0]); sx4[1] = half4(xp4[1]);\n\
                         }} else {{\n\
                             device const bfloat* xp = x + ulong(xm_g) * ulong(p.k);\n\
                             threadgroup half* sx = &s_x[xm_l * 64u + xk_l];\n\
                             for (uint j = 0u; j < 8u; ++j) sx[j] = (k0 + xk_l + j < p.k) ? half(float(xp[k0 + xk_l + j])) : half(0.0h);\n\
                         }}\n\
                     }} else {{ sx4[0] = half4(0.0h); sx4[1] = half4(0.0h); }}\n\
                     uint blk0 = (k0 >> 4u) + w_pr_l * 2u;\n\
                     threadgroup half4* sw4 = (threadgroup half4*)(&s_w[w_row_l * 64u + w_pr_l * 32u]);\n\
                     if (w_row_g < {msl3_n_expr} && blk0 + 1u < n_blk) {{\n\
                         uint4 wv = *(device const uint4*)(w_u8 + ulong(w_row_g) * ulong(half_k) + ulong(blk0) * 8ul);\n\
                         ushort sc_pair = *(device const ushort*)(sc_u8 + ulong(w_row_g) * ulong(n_blk) + ulong(blk0));\n\
                         laminar_metal::unpack32_nvfp4_to_half4(sw4, wv, sc_pair);\n\
                     }} else {{ for (uint j = 0u; j < 8u; ++j) sw4[j] = half4(0.0h); }}\n\
                     threadgroup_barrier(mem_flags::mem_threadgroup);\n\
                     for (uint kk = 0u; kk < 64u; kk += 8u) {{\n\
                         simdgroup_half8x8 a_mat, b0_mat, b1_mat, b2_mat, b3_mat;\n\
                         simdgroup_load(a_mat, s_x + (sg_m * 8u) * 64u + kk, 64u);\n\
                         simdgroup_load(b0_mat, s_w + (sg_n * 32u +  0u) * 64u + kk, 64u, ulong2(0, 0), true);\n\
                         simdgroup_load(b1_mat, s_w + (sg_n * 32u +  8u) * 64u + kk, 64u, ulong2(0, 0), true);\n\
                         simdgroup_load(b2_mat, s_w + (sg_n * 32u + 16u) * 64u + kk, 64u, ulong2(0, 0), true);\n\
                         simdgroup_load(b3_mat, s_w + (sg_n * 32u + 24u) * 64u + kk, 64u, ulong2(0, 0), true);\n\
                         simdgroup_multiply_accumulate(acc0, a_mat, b0_mat, acc0);\n\
                         simdgroup_multiply_accumulate(acc1, a_mat, b1_mat, acc1);\n\
                         simdgroup_multiply_accumulate(acc2, a_mat, b2_mat, acc2);\n\
                         simdgroup_multiply_accumulate(acc3, a_mat, b3_mat, acc3);\n\
                     }}\n\
                     threadgroup_barrier(mem_flags::mem_threadgroup);\n\
                 }}\n\
                 threadgroup float* s_out = (threadgroup float*)s_w;\n\
                 simdgroup_store(acc0, s_out + (sg_m * 8u) * 64u + sg_n * 32u +  0u, 64u);\n\
                 simdgroup_store(acc1, s_out + (sg_m * 8u) * 64u + sg_n * 32u +  8u, 64u);\n\
                 simdgroup_store(acc2, s_out + (sg_m * 8u) * 64u + sg_n * 32u + 16u, 64u);\n\
                 simdgroup_store(acc3, s_out + (sg_m * 8u) * 64u + sg_n * 32u + 24u, 64u);\n\
                 threadgroup_barrier(mem_flags::mem_threadgroup);\n\
                 for (uint idx = tid; idx < 16u * 64u; idx += 128u) {{\n\
                     uint gm = m0 + (idx >> 6u), gn = n0 + (idx & 63u);\n\
                     if (gm < p.m && gn < {msl3_n_expr}) y[ulong(gm) * ulong({msl3_n_expr}) + ulong(gn)] = bfloat(s_out[idx] * {msl3_gs2_expr});\n\
                 }}\n\
                 threadgroup_barrier(mem_flags::mem_threadgroup);\n\
             }}\n\
         #endif"
    );
}
