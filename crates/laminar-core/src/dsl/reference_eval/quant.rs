//! Dynamic activation quantizers and NVFP4-to-AbsVQ re-quantization `f64` reference oracles.

use crate::dsl::eval_block_ir::EvalScalar;

use super::{
    bytes_to_f32, dequant_nvfp4_block16, f16_to_f64, f64_to_f16, fwht256_in_place_f64,
    run_f64_block_ir, u16_to_bytes,
};

/// Output bundle of [`ref_quant_act_nvfp4`].
#[derive(Clone, Debug, PartialEq)]
pub struct QuantActNvfp4Ref {
    /// Packed E2M1 nibbles `[m, k / 2]`.
    pub x_u8: Vec<u8>,
    /// Per-block-16 FP8 E4M3 scales `[m, k / 16]`.
    pub x_sc: Vec<u8>,
    /// Per-row F32 outer scales `[m]`.
    pub x_outer: Vec<f32>,
}

/// Pure `f64` reference for `laminar_quant_act_nvfp4` (Four-Over-Six NVFP4 activation quantizer).
#[must_use]
pub fn ref_quant_act_nvfp4(x: &[u16], m: usize, k: usize) -> QuantActNvfp4Ref {
    assert_eq!(x.len(), m * k);
    assert!(k.is_multiple_of(16), "NVFP4 k must be multiple of 16");
    let mut xb = u16_to_bytes(x);
    let mut x_u8 = vec![0u8; m * (k / 2)];
    let mut x_sc = vec![0u8; m * (k / 16)];
    let mut x_outer_b = vec![0u8; m * 4];
    run_f64_block_ir(
        "laminar_quant_act_nvfp4",
        &mut [&mut xb, &mut x_u8, &mut x_sc, &mut x_outer_b],
        &[EvalScalar::U32(m as u32), EvalScalar::U32(k as u32)],
    );
    QuantActNvfp4Ref {
        x_u8,
        x_sc,
        x_outer: bytes_to_f32(&x_outer_b),
    }
}

/// Output bundle of [`ref_quant_act_fp8_e4m3`].
#[derive(Clone, Debug, PartialEq)]
pub struct QuantActFp8Ref {
    /// Quantized FP8 E4M3 activations `[m, k]`.
    pub x_fp8: Vec<u8>,
    /// Per-row dynamic F32 scale `[m]` (`max(amax / 240.0, 1e-12)`).
    pub x_scale: Vec<f32>,
}

/// Pure `f64` reference for `laminar_quant_act_fp8_e4m3`.
#[must_use]
pub fn ref_quant_act_fp8_e4m3(x: &[u16], m: usize, k: usize) -> QuantActFp8Ref {
    assert_eq!(x.len(), m * k);
    let mut xb = u16_to_bytes(x);
    let mut x_fp8 = vec![0u8; m * k];
    let mut x_scale_b = vec![0u8; m * 4];
    run_f64_block_ir(
        "laminar_quant_act_fp8_e4m3",
        &mut [&mut xb, &mut x_fp8, &mut x_scale_b],
        &[EvalScalar::U32(m as u32), EvalScalar::U32(k as u32)],
    );
    QuantActFp8Ref {
        x_fp8,
        x_scale: bytes_to_f32(&x_scale_b),
    }
}

/// FP64 reference oracle for `laminar_quant_pack_nvfp4_b16_bf16`.
/// Returns `(dst_q[n_rows * dim / 2], dst_s[n_rows * dim / 16])`.
#[must_use]
pub fn ref_quant_pack_nvfp4_b16_bf16(src: &[u16], n_rows: usize, dim: usize) -> (Vec<u8>, Vec<u8>) {
    let mut src_b = u16_to_bytes(src);
    let mut dst_q = vec![0u8; n_rows * (dim / 2)];
    let mut dst_s = vec![0u8; n_rows * (dim / 16)];
    run_f64_block_ir(
        "laminar_quant_pack_nvfp4_b16_bf16",
        &mut [&mut src_b, &mut dst_q, &mut dst_s],
        &[EvalScalar::U32(n_rows as u32), EvalScalar::U32(dim as u32)],
    );
    (dst_q, dst_s)
}

const REF_ABSVQ_GRID9: [f64; 9] = [0.82, 0.88, 0.93, 0.97, 1.00, 1.03, 1.07, 1.13, 1.20];

fn dequant_nvfp4_row_f64(w_q: &[u8], w_s: &[u8], row: usize, k: usize, gs2: f64) -> Vec<f64> {
    let mut frow = vec![0.0_f64; k];
    for b in 0..(k / 16) {
        let vals = dequant_nvfp4_block16(
            &w_q[row * (k / 2) + b * 8..row * (k / 2) + (b + 1) * 8],
            w_s[row * (k / 16) + b],
            gs2,
        );
        frow[b * 16..(b + 1) * 16].copy_from_slice(&vals);
    }
    frow
}

fn extract_group_abs_and_signs(
    buf: &[f64; 256],
    g0: usize,
    n_v8: usize,
) -> ([f64; 256], [u8; 32], f64) {
    let mut sgns = [0u8; 32];
    let mut abs_g = [0.0_f64; 256];
    let mut ss = 0.0_f64;
    for v8 in 0..n_v8 {
        let mut sg = 0u8;
        for j in 0..8 {
            let v = buf[g0 + v8 * 8 + j];
            if v < 0.0 {
                sg |= 1u8 << j;
            }
            let av = v.abs();
            abs_g[v8 * 8 + j] = av;
            ss += av * av;
        }
        sgns[v8] = sg;
    }
    let rms = (ss / ((n_v8 * 8) as f64)).sqrt().max(1e-8);
    (abs_g, sgns, rms)
}

/// Shared FP64 reference encoder for 4D/8D AbsVQ (`vec_dim = 4`, `cb_k = 256` -> 96B/chunk;
/// `vec_dim = 8`, `cb_k = 4096|256|16` -> 80|64|48B/chunk).
#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "Unified GRID=9 CD=2 reference encoder across all 4 AbsVQ formats."
)]
fn quant_nvfp4_to_absvq(
    w_q: &[u8],
    w_s: &[u8],
    gs2_per_expert: &[f32],
    cb_u8: &[u8],
    rows: usize,
    k: usize,
    rows_per_expert: usize,
    group_shift: u32,
    vec_dim: usize,
    cb_k: usize,
    chunk_bytes: usize,
) -> (Vec<u8>, Vec<u16>) {
    assert_eq!(k % 256, 0);
    let n_chunks = k / 256;
    let group_size = 1usize << group_shift;
    let n_v8 = group_size / 8;
    let sub_per_v8 = 8 / vec_dim;
    let row_scales = k >> group_shift;
    let mut cb = vec![0.0_f64; cb_k * vec_dim];
    let mut hn2 = vec![0.0_f64; cb_k];
    for i in 0..cb_k {
        let mut s = 0.0_f64;
        for j in 0..vec_dim {
            let f = f64::from(cb_u8[i * vec_dim + j]) / 64.0;
            cb[i * vec_dim + j] = f;
            s += f * f;
        }
        hn2[i] = 0.5 * s;
    }

    let mut codes_out = vec![0u8; rows * n_chunks * chunk_bytes];
    let mut scales_out = vec![0u16; rows * row_scales];
    for r in 0..rows {
        let gs2 = f64::from(gs2_per_expert[r.checked_div(rows_per_expert).unwrap_or(0)]);
        let frow = dequant_nvfp4_row_f64(w_q, w_s, r, k, gs2);
        for ch in 0..n_chunks {
            let mut buf = [0.0_f64; 256];
            buf.copy_from_slice(&frow[ch * 256..(ch + 1) * 256]);
            fwht256_in_place_f64(&mut buf);
            let mut idxs = [0u16; 64];
            let mut sgns = [0u8; 32];
            for g in 0..(256 / group_size) {
                let g0 = g * group_size;
                let (abs_g, g_sgns, rms) = extract_group_abs_and_signs(&buf, g0, n_v8);
                let n_sub = n_v8 * sub_per_v8;
                let mut best_idxs = [0u16; 64];
                let mut cur_idxs = [0u16; 64];
                let mut best_s = f64_to_f16(rms);
                let mut best_err = f64::INFINITY;
                for &mult in &REF_ABSVQ_GRID9 {
                    let mut s = rms * mult;
                    for _cd in 0..2 {
                        let inv_s = if s > 1e-12 { 1.0 / s } else { 0.0 };
                        let mut num = 0.0_f64;
                        let mut den = 0.0_f64;
                        for (sub, slot) in cur_idxs.iter_mut().enumerate().take(n_sub) {
                            let off = sub * vec_dim;
                            let mut bs = f64::NEG_INFINITY;
                            let mut bi = 0usize;
                            for idx in 0..cb_k {
                                let c = &cb[idx * vec_dim..(idx + 1) * vec_dim];
                                let mut dot = 0.0_f64;
                                for j in 0..vec_dim {
                                    dot += abs_g[off + j] * c[j];
                                }
                                let sc = dot * inv_s - hn2[idx];
                                if sc > bs {
                                    bs = sc;
                                    bi = idx;
                                }
                            }
                            *slot = bi as u16;
                            for j in 0..vec_dim {
                                let cv = cb[bi * vec_dim + j];
                                num += abs_g[off + j] * cv;
                                den += cv * cv;
                            }
                        }
                        let opt_s = if den > 1e-12 { num / den } else { rms };
                        s = f16_to_f64(f64_to_f16(opt_s));
                    }
                    let mut err = 0.0_f64;
                    for (sub, &cur_bi) in cur_idxs.iter().enumerate().take(n_sub) {
                        let off = sub * vec_dim;
                        let bi = usize::from(cur_bi);
                        for j in 0..vec_dim {
                            let d = abs_g[off + j] - cb[bi * vec_dim + j] * s;
                            err += d * d;
                        }
                    }
                    if err < best_err {
                        best_err = err;
                        best_s = f64_to_f16(s);
                        best_idxs[..n_sub].copy_from_slice(&cur_idxs[..n_sub]);
                    }
                }
                let lane_base = g0 / 8;
                let idx_base = lane_base * sub_per_v8;
                idxs[idx_base..idx_base + n_sub].copy_from_slice(&best_idxs[..n_sub]);
                sgns[lane_base..lane_base + n_v8].copy_from_slice(&g_sgns[..n_v8]);
                scales_out[r * row_scales + ((ch * 256 + g0) >> group_shift)] = best_s;
            }
            let ch_out = &mut codes_out
                [(r * n_chunks + ch) * chunk_bytes..(r * n_chunks + ch + 1) * chunk_bytes];
            match chunk_bytes {
                96 => {
                    for ln in 0..32 {
                        ch_out[ln * 2] = idxs[ln * 2] as u8;
                        ch_out[ln * 2 + 1] = idxs[ln * 2 + 1] as u8;
                        ch_out[64 + ln] = sgns[ln];
                    }
                }
                80 => {
                    for p in 0..16 {
                        let i0 = idxs[2 * p];
                        let i1 = idxs[2 * p + 1];
                        ch_out[p * 3] = (i0 & 0xFF) as u8;
                        ch_out[p * 3 + 1] = (((i0 >> 8) & 0x0F) | ((i1 & 0x0F) << 4)) as u8;
                        ch_out[p * 3 + 2] = ((i1 >> 4) & 0xFF) as u8;
                    }
                    ch_out[48..80].copy_from_slice(&sgns);
                }
                64 => {
                    for ln in 0..32 {
                        ch_out[ln * 2] = idxs[ln] as u8;
                        ch_out[ln * 2 + 1] = sgns[ln];
                    }
                }
                48 => {
                    for p in 0..16 {
                        ch_out[p] = ((idxs[2 * p] & 0x0F) | ((idxs[2 * p + 1] & 0x0F) << 4)) as u8;
                    }
                    ch_out[16..48].copy_from_slice(&sgns);
                }
                _ => unreachable!(),
            }
        }
    }
    (codes_out, scales_out)
}

fn dequant_absvq_f64(
    codes: &[u8],
    scales: &[u16],
    cb_u8: &[u8],
    rows: usize,
    k: usize,
    group_shift: u32,
    chunk_bytes: usize,
) -> Vec<f64> {
    let n_chunks = k / 256;
    let row_scales = k >> group_shift;
    let mut out = vec![0.0_f64; rows * k];
    for r in 0..rows {
        for ch in 0..n_chunks {
            let src =
                &codes[(r * n_chunks + ch) * chunk_bytes..(r * n_chunks + ch + 1) * chunk_bytes];
            let mut buf = [0.0_f64; 256];
            for ln in 0..32 {
                let sc = f16_to_f64(scales[r * row_scales + ((ch * 256 + ln * 8) >> group_shift)])
                    / 64.0;
                if chunk_bytes == 96 {
                    let i0 = usize::from(src[ln * 2]);
                    let i1 = usize::from(src[ln * 2 + 1]);
                    let sgn = src[64 + ln];
                    for j in 0..4 {
                        let m0 = f64::from(cb_u8[i0 * 4 + j]) * sc;
                        let m1 = f64::from(cb_u8[i1 * 4 + j]) * sc;
                        buf[ln * 8 + j] = if ((sgn >> j) & 1) != 0 { -m0 } else { m0 };
                        buf[ln * 8 + 4 + j] = if ((sgn >> (j + 4)) & 1) != 0 { -m1 } else { m1 };
                    }
                } else {
                    let (idx, sgn) = match chunk_bytes {
                        80 => {
                            let po = (ln >> 1) * 3;
                            let i = if (ln & 1) == 0 {
                                usize::from(src[po]) | (usize::from(src[po + 1] & 0x0F) << 8)
                            } else {
                                usize::from(src[po + 1] >> 4) | (usize::from(src[po + 2]) << 4)
                            };
                            (i, src[48 + ln])
                        }
                        64 => (usize::from(src[ln * 2]), src[ln * 2 + 1]),
                        48 => {
                            let b = src[ln >> 1];
                            let i = usize::from(if (ln & 1) == 0 { b & 0x0F } else { b >> 4 });
                            (i, src[16 + ln])
                        }
                        _ => unreachable!(),
                    };
                    for j in 0..8 {
                        let m = f64::from(cb_u8[idx * 8 + j]) * sc;
                        buf[ln * 8 + j] = if ((sgn >> j) & 1) != 0 { -m } else { m };
                    }
                }
            }
            fwht256_in_place_f64(&mut buf);
            out[r * k + ch * 256..r * k + (ch + 1) * 256].copy_from_slice(&buf);
        }
    }
    out
}

/// FP64 reference oracle for `laminar_quant_nvfp4_to_absvq4d256`.
#[expect(clippy::too_many_arguments, reason = "Matches exact canonical ABI.")]
#[must_use]
pub fn ref_quant_nvfp4_to_absvq4d256(
    w_q: &[u8],
    w_s: &[u8],
    gs2_per_expert: &[f32],
    cb_u8: &[u8],
    rows: usize,
    k: usize,
    rows_per_expert: usize,
    group_shift: u32,
) -> (Vec<u8>, Vec<u16>) {
    quant_nvfp4_to_absvq(
        w_q,
        w_s,
        gs2_per_expert,
        cb_u8,
        rows,
        k,
        rows_per_expert,
        group_shift,
        4,
        256,
        96,
    )
}

/// FP64 reference oracle for `laminar_quant_nvfp4_to_absvq4096`.
#[expect(clippy::too_many_arguments, reason = "Matches exact canonical ABI.")]
#[must_use]
pub fn ref_quant_nvfp4_to_absvq4096(
    w_q: &[u8],
    w_s: &[u8],
    gs2_per_expert: &[f32],
    cb_u8: &[u8],
    rows: usize,
    k: usize,
    rows_per_expert: usize,
    group_shift: u32,
) -> (Vec<u8>, Vec<u16>) {
    quant_nvfp4_to_absvq(
        w_q,
        w_s,
        gs2_per_expert,
        cb_u8,
        rows,
        k,
        rows_per_expert,
        group_shift,
        8,
        4096,
        80,
    )
}

/// FP64 reference oracle for `laminar_quant_nvfp4_to_absvq8d256`.
#[expect(clippy::too_many_arguments, reason = "Matches exact canonical ABI.")]
#[must_use]
pub fn ref_quant_nvfp4_to_absvq8d256(
    w_q: &[u8],
    w_s: &[u8],
    gs2_per_expert: &[f32],
    cb_u8: &[u8],
    rows: usize,
    k: usize,
    rows_per_expert: usize,
    group_shift: u32,
) -> (Vec<u8>, Vec<u16>) {
    quant_nvfp4_to_absvq(
        w_q,
        w_s,
        gs2_per_expert,
        cb_u8,
        rows,
        k,
        rows_per_expert,
        group_shift,
        8,
        256,
        64,
    )
}

/// FP64 reference oracle for `laminar_quant_nvfp4_to_absvq8d16`.
#[expect(clippy::too_many_arguments, reason = "Matches exact canonical ABI.")]
#[must_use]
pub fn ref_quant_nvfp4_to_absvq8d16(
    w_q: &[u8],
    w_s: &[u8],
    gs2_per_expert: &[f32],
    cb_u8: &[u8],
    rows: usize,
    k: usize,
    rows_per_expert: usize,
    group_shift: u32,
) -> (Vec<u8>, Vec<u16>) {
    quant_nvfp4_to_absvq(
        w_q,
        w_s,
        gs2_per_expert,
        cb_u8,
        rows,
        k,
        rows_per_expert,
        group_shift,
        8,
        16,
        48,
    )
}

/// FP64 dequantizer for AbsVQ-4D-256 rows (`96 B/chunk`).
#[must_use]
pub fn ref_dequant_absvq4d256_f64(
    codes: &[u8],
    scales: &[u16],
    cb_u8: &[u8],
    rows: usize,
    k: usize,
    group_shift: u32,
) -> Vec<f64> {
    dequant_absvq_f64(codes, scales, cb_u8, rows, k, group_shift, 96)
}

/// FP64 dequantizer for AbsVQ-8D-4096 rows (`80 B/chunk`).
#[must_use]
pub fn ref_dequant_absvq4096_f64(
    codes: &[u8],
    scales: &[u16],
    cb_u8: &[u8],
    rows: usize,
    k: usize,
    group_shift: u32,
) -> Vec<f64> {
    dequant_absvq_f64(codes, scales, cb_u8, rows, k, group_shift, 80)
}

/// FP64 dequantizer for AbsVQ-8D-256 rows (`64 B/chunk`).
#[must_use]
pub fn ref_dequant_absvq8d256_f64(
    codes: &[u8],
    scales: &[u16],
    cb_u8: &[u8],
    rows: usize,
    k: usize,
    group_shift: u32,
) -> Vec<f64> {
    dequant_absvq_f64(codes, scales, cb_u8, rows, k, group_shift, 64)
}

/// FP64 dequantizer for AbsVQ-8D-16 rows (`48 B/chunk`).
#[must_use]
pub fn ref_dequant_absvq8d16_f64(
    codes: &[u8],
    scales: &[u16],
    cb_u8: &[u8],
    rows: usize,
    k: usize,
    group_shift: u32,
) -> Vec<f64> {
    dequant_absvq_f64(codes, scales, cb_u8, rows, k, group_shift, 48)
}
