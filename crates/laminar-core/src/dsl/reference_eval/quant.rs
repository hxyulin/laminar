//! Dynamic activation quantizers and NVFP4-to-AbsVQ re-quantization `f64` reference oracles.

use super::{
    bf16_to_f64, dequant_nvfp4_block16, f16_to_f64, f64_to_f16, f64_to_fp4_e2m1, f64_to_fp8_e4m3,
    fp4_e2m1_to_f64, fp8_e4m3_to_f64, fwht256_in_place_f64,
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
    let half_k = k / 2;
    let n_blk = k / 16;
    let mut x_u8 = vec![0u8; m * half_k];
    let mut x_sc = vec![0u8; m * n_blk];
    let mut x_outer = vec![0.0_f32; m];

    let eval_cand = |blk: &[f64; 16], sc: f64, inv: f64, outer: f64| -> (f64, [u8; 8]) {
        let mut err = 0.0_f64;
        let mut packed = [0u8; 8];
        for i in 0..8 {
            let n0 = f64_to_fp4_e2m1(blk[2 * i] * inv);
            let n1 = f64_to_fp4_e2m1(blk[2 * i + 1] * inv);
            packed[i] = n0 | (n1 << 4);
            let d0 = fp4_e2m1_to_f64(n0) * sc * outer - blk[2 * i];
            let d1 = fp4_e2m1_to_f64(n1) * sc * outer - blk[2 * i + 1];
            err += d0 * d0 + d1 * d1;
        }
        (err, packed)
    };

    for r in 0..m {
        let xr = &x[r * k..(r + 1) * k];
        let row_amax = xr
            .iter()
            .map(|&b| bf16_to_f64(b).abs())
            .fold(0.0_f64, f64::max);
        let encoder = if row_amax > 0.0 {
            (1536.0 / row_amax).min(f64::from(f32::MAX))
        } else {
            f64::from(f32::MAX)
        };
        let decoder = 1.0 / encoder;
        let outer = row_amax / 1536.0;
        x_outer[r] = outer as f32;
        let enc6 = encoder / 6.0;
        let enc4 = encoder / 4.0;

        for b in 0..n_blk {
            let mut blk = [0.0_f64; 16];
            let mut bmax = 0.0_f64;
            for j in 0..16 {
                let v = bf16_to_f64(xr[b * 16 + j]);
                blk[j] = v;
                bmax = bmax.max(v.abs());
            }
            let sc6_bits = f64_to_fp8_e4m3((bmax * enc6).min(448.0));
            let sc4_bits = f64_to_fp8_e4m3((bmax * enc4).min(448.0));
            let sc6 = fp8_e4m3_to_f64(sc6_bits);
            let sc4 = fp8_e4m3_to_f64(sc4_bits);
            let inv6 = if sc6 * decoder > 0.0 {
                (1.0 / (sc6 * decoder)).min(f64::from(f32::MAX))
            } else {
                f64::from(f32::MAX)
            };
            let inv4 = if sc4 * decoder > 0.0 {
                (1.0 / (sc4 * decoder)).min(f64::from(f32::MAX))
            } else {
                f64::from(f32::MAX)
            };
            let (e6, p6) = eval_cand(&blk, sc6, inv6, outer);
            let (e4, p4) = eval_cand(&blk, sc4, inv4, outer);
            let use4 = e4 < e6;
            x_sc[r * n_blk + b] = if use4 { sc4_bits } else { sc6_bits };
            x_u8[r * half_k + b * 8..r * half_k + (b + 1) * 8].copy_from_slice(if use4 {
                &p4
            } else {
                &p6
            });
        }
    }
    QuantActNvfp4Ref {
        x_u8,
        x_sc,
        x_outer,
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
    let mut x_fp8 = vec![0u8; m * k];
    let mut x_scale = vec![0.0_f32; m];
    for r in 0..m {
        let xr = &x[r * k..(r + 1) * k];
        let amax = xr
            .iter()
            .map(|&b| bf16_to_f64(b).abs())
            .fold(0.0_f64, f64::max);
        let scale = (amax / 240.0).max(1e-12);
        x_scale[r] = scale as f32;
        let inv = 1.0 / scale;
        for c in 0..k {
            x_fp8[r * k + c] = f64_to_fp8_e4m3(bf16_to_f64(xr[c]) * inv);
        }
    }
    QuantActFp8Ref { x_fp8, x_scale }
}

/// FP64 reference oracle for `laminar_quant_pack_nvfp4_b16_bf16`.
/// Returns `(dst_q[n_rows * dim / 2], dst_s[n_rows * dim / 16])`.
#[must_use]
pub fn ref_quant_pack_nvfp4_b16_bf16(src: &[u16], n_rows: usize, dim: usize) -> (Vec<u8>, Vec<u8>) {
    let n_blk = dim / 16;
    let half_d = dim / 2;
    let mut dst_q = vec![0u8; n_rows * half_d];
    let mut dst_s = vec![0u8; n_rows * n_blk];
    for r in 0..n_rows {
        for b in 0..n_blk {
            let mut blk = [0.0_f64; 16];
            let mut amax = 0.011_718_75_f64; // 6 * 2^-9
            for j in 0..16 {
                let v = bf16_to_f64(src[r * dim + b * 16 + j]);
                blk[j] = v;
                amax = amax.max(v.abs());
            }
            let sc_u8 = f64_to_fp8_e4m3((amax / 6.0).min(448.0));
            dst_s[r * n_blk + b] = sc_u8;
            let sc = fp8_e4m3_to_f64(sc_u8);
            let inv = if sc > 0.0 { 1.0 / sc } else { 0.0 };
            for j in 0..8 {
                let q0 = f64_to_fp4_e2m1(blk[2 * j] * inv);
                let q1 = f64_to_fp4_e2m1(blk[2 * j + 1] * inv);
                dst_q[r * half_d + b * 8 + j] = (q0 & 0xF) | ((q1 & 0xF) << 4);
            }
        }
    }
    (dst_q, dst_s)
}

const REF_ABSVQ_GRID9: [f64; 9] = [0.82, 0.88, 0.93, 0.97, 1.00, 1.03, 1.07, 1.13, 1.20];

/// FP64 reference oracle for `laminar_quant_nvfp4_to_absvq4d256`.
/// Returns `(codes_out[rows * (k/256) * 96], scales_out[rows * (k >> group_shift)])`.
#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "Matches the exact ABI and full GRID=9 CD=2 reference algorithm of laminar_quant_nvfp4_to_absvq4d256."
)]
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
    assert_eq!(k % 256, 0);
    let n_chunks = k / 256;
    let group_size = 1usize << group_shift;
    let n_v8 = group_size / 8;
    let row_scales = k >> group_shift;
    let mut cb = [[0.0_f64; 4]; 256];
    let mut hn2 = [0.0_f64; 256];
    for i in 0..256 {
        let mut s = 0.0_f64;
        for j in 0..4 {
            let f = f64::from(cb_u8[i * 4 + j]) / 64.0;
            cb[i][j] = f;
            s += f * f;
        }
        hn2[i] = 0.5 * s;
    }
    let mut codes_out = vec![0u8; rows * n_chunks * 96];
    let mut scales_out = vec![0u16; rows * row_scales];
    for r in 0..rows {
        let exp_idx = r.checked_div(rows_per_expert).unwrap_or(0);
        let gs2 = f64::from(gs2_per_expert[exp_idx]);
        let mut frow = vec![0.0_f64; k];
        for b in 0..(k / 16) {
            let vals = dequant_nvfp4_block16(
                &w_q[r * (k / 2) + b * 8..r * (k / 2) + (b + 1) * 8],
                w_s[r * (k / 16) + b],
                gs2,
            );
            frow[b * 16..(b + 1) * 16].copy_from_slice(&vals);
        }
        for ch in 0..n_chunks {
            let mut buf = [0.0_f64; 256];
            buf.copy_from_slice(&frow[ch * 256..(ch + 1) * 256]);
            fwht256_in_place_f64(&mut buf);
            let ch_out = &mut codes_out[(r * n_chunks + ch) * 96..(r * n_chunks + ch + 1) * 96];
            for g in 0..(256 / group_size) {
                let g0 = g * group_size;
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
                let rms = (ss / (group_size as f64)).sqrt().max(1e-8);
                let mut best_i0 = [0u8; 32];
                let mut best_i1 = [0u8; 32];
                let mut cur_i0 = [0u8; 32];
                let mut cur_i1 = [0u8; 32];
                let mut best_s = f64_to_f16(rms);
                let mut best_err = f64::INFINITY;
                for &mult in &REF_ABSVQ_GRID9 {
                    let mut s = rms * mult;
                    for _cd in 0..2 {
                        let inv_s = if s > 1e-12 { 1.0 / s } else { 0.0 };
                        let mut num = 0.0_f64;
                        let mut den = 0.0_f64;
                        for v8 in 0..n_v8 {
                            let off = v8 * 8;
                            let mut bs0 = f64::NEG_INFINITY;
                            let mut bi0 = 0usize;
                            let mut bs1 = f64::NEG_INFINITY;
                            let mut bi1 = 0usize;
                            for idx in 0..256 {
                                let sc0 = (abs_g[off] * cb[idx][0]
                                    + abs_g[off + 1] * cb[idx][1]
                                    + abs_g[off + 2] * cb[idx][2]
                                    + abs_g[off + 3] * cb[idx][3])
                                    * inv_s
                                    - hn2[idx];
                                if sc0 > bs0 {
                                    bs0 = sc0;
                                    bi0 = idx;
                                }
                                let sc1 = (abs_g[off + 4] * cb[idx][0]
                                    + abs_g[off + 5] * cb[idx][1]
                                    + abs_g[off + 6] * cb[idx][2]
                                    + abs_g[off + 7] * cb[idx][3])
                                    * inv_s
                                    - hn2[idx];
                                if sc1 > bs1 {
                                    bs1 = sc1;
                                    bi1 = idx;
                                }
                            }
                            cur_i0[v8] = bi0 as u8;
                            cur_i1[v8] = bi1 as u8;
                            for j in 0..4 {
                                num +=
                                    abs_g[off + j] * cb[bi0][j] + abs_g[off + 4 + j] * cb[bi1][j];
                                den += cb[bi0][j] * cb[bi0][j] + cb[bi1][j] * cb[bi1][j];
                            }
                        }
                        let opt_s = if den > 1e-12 { num / den } else { rms };
                        s = f16_to_f64(f64_to_f16(opt_s));
                    }
                    let mut err = 0.0_f64;
                    for v8 in 0..n_v8 {
                        let off = v8 * 8;
                        let bi0 = usize::from(cur_i0[v8]);
                        let bi1 = usize::from(cur_i1[v8]);
                        for j in 0..4 {
                            let d0 = abs_g[off + j] - cb[bi0][j] * s;
                            let d1 = abs_g[off + 4 + j] - cb[bi1][j] * s;
                            err += d0 * d0 + d1 * d1;
                        }
                    }
                    if err < best_err {
                        best_err = err;
                        best_s = f64_to_f16(s);
                        best_i0[..n_v8].copy_from_slice(&cur_i0[..n_v8]);
                        best_i1[..n_v8].copy_from_slice(&cur_i1[..n_v8]);
                    }
                }
                let lane_base = g0 / 8;
                for v8 in 0..n_v8 {
                    let ln = lane_base + v8;
                    ch_out[ln * 2] = best_i0[v8];
                    ch_out[ln * 2 + 1] = best_i1[v8];
                    ch_out[64 + ln] = sgns[v8];
                }
                scales_out[r * row_scales + ((ch * 256 + g0) >> group_shift)] = best_s;
            }
        }
    }
    (codes_out, scales_out)
}

/// FP64 reference oracle for `laminar_quant_nvfp4_to_absvq4096`.
/// Returns `(codes_out[rows * (k/256) * 80], scales_out[rows * (k >> group_shift)])`.
#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "Matches the exact ABI and full GRID=9 CD=2 reference algorithm of laminar_quant_nvfp4_to_absvq4096."
)]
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
    assert_eq!(k % 256, 0);
    let n_chunks = k / 256;
    let group_size = 1usize << group_shift;
    let n_v8 = group_size / 8;
    let row_scales = k >> group_shift;
    let mut cb = vec![[0.0_f64; 8]; 4096];
    let mut hn2 = vec![0.0_f64; 4096];
    for i in 0..4096 {
        let mut s = 0.0_f64;
        for j in 0..8 {
            let f = f64::from(cb_u8[i * 8 + j]) / 64.0;
            cb[i][j] = f;
            s += f * f;
        }
        hn2[i] = 0.5 * s;
    }
    let mut codes_out = vec![0u8; rows * n_chunks * 80];
    let mut scales_out = vec![0u16; rows * row_scales];
    for r in 0..rows {
        let exp_idx = r.checked_div(rows_per_expert).unwrap_or(0);
        let gs2 = f64::from(gs2_per_expert[exp_idx]);
        let mut frow = vec![0.0_f64; k];
        for b in 0..(k / 16) {
            let vals = dequant_nvfp4_block16(
                &w_q[r * (k / 2) + b * 8..r * (k / 2) + (b + 1) * 8],
                w_s[r * (k / 16) + b],
                gs2,
            );
            frow[b * 16..(b + 1) * 16].copy_from_slice(&vals);
        }
        for ch in 0..n_chunks {
            let mut buf = [0.0_f64; 256];
            buf.copy_from_slice(&frow[ch * 256..(ch + 1) * 256]);
            fwht256_in_place_f64(&mut buf);
            let mut idxs = [0u16; 32];
            let mut sgns = [0u8; 32];
            for g in 0..(256 / group_size) {
                let g0 = g * group_size;
                let mut g_sgns = [0u8; 32];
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
                    g_sgns[v8] = sg;
                }
                let rms = (ss / (group_size as f64)).sqrt().max(1e-8);
                let mut best_idxs = [0u16; 32];
                let mut cur_idxs = [0u16; 32];
                let mut best_s = f64_to_f16(rms);
                let mut best_err = f64::INFINITY;
                for &mult in &REF_ABSVQ_GRID9 {
                    let mut s = rms * mult;
                    for _cd in 0..2 {
                        let inv_s = if s > 1e-12 { 1.0 / s } else { 0.0 };
                        let mut num = 0.0_f64;
                        let mut den = 0.0_f64;
                        for (v8, idx_slot) in cur_idxs.iter_mut().enumerate().take(n_v8) {
                            let off = v8 * 8;
                            let mut bs = f64::NEG_INFINITY;
                            let mut bi = 0usize;
                            for idx in 0..4096 {
                                let c = &cb[idx];
                                let mut dot = 0.0_f64;
                                for j in 0..8 {
                                    dot += abs_g[off + j] * c[j];
                                }
                                let sc = dot * inv_s - hn2[idx];
                                if sc > bs {
                                    bs = sc;
                                    bi = idx;
                                }
                            }
                            *idx_slot = bi as u16;
                            for j in 0..8 {
                                num += abs_g[off + j] * cb[bi][j];
                                den += cb[bi][j] * cb[bi][j];
                            }
                        }
                        let opt_s = if den > 1e-12 { num / den } else { rms };
                        s = f16_to_f64(f64_to_f16(opt_s));
                    }
                    let mut err = 0.0_f64;
                    for (v8, &cur_bi) in cur_idxs.iter().enumerate().take(n_v8) {
                        let off = v8 * 8;
                        let bi = usize::from(cur_bi);
                        for j in 0..8 {
                            let d = abs_g[off + j] - cb[bi][j] * s;
                            err += d * d;
                        }
                    }
                    if err < best_err {
                        best_err = err;
                        best_s = f64_to_f16(s);
                        best_idxs[..n_v8].copy_from_slice(&cur_idxs[..n_v8]);
                    }
                }
                let lane_base = g0 / 8;
                idxs[lane_base..lane_base + n_v8].copy_from_slice(&best_idxs[..n_v8]);
                sgns[lane_base..lane_base + n_v8].copy_from_slice(&g_sgns[..n_v8]);
                scales_out[r * row_scales + ((ch * 256 + g0) >> group_shift)] = best_s;
            }
            let ch_out = &mut codes_out[(r * n_chunks + ch) * 80..(r * n_chunks + ch + 1) * 80];
            for p in 0..16 {
                let a = idxs[2 * p];
                let b = idxs[2 * p + 1];
                ch_out[p * 3] = (a & 0xFF) as u8;
                ch_out[p * 3 + 1] = ((a >> 8) as u8 & 0x0F) | (((b & 0x0F) as u8) << 4);
                ch_out[p * 3 + 2] = (b >> 4) as u8;
            }
            ch_out[48..80].copy_from_slice(&sgns);
        }
    }
    (codes_out, scales_out)
}

/// FP64 dequantizer for AbsVQ-4D-256 rows (for SQNR verification against NVFP4 source).
#[must_use]
pub fn ref_dequant_absvq4d256_f64(
    codes: &[u8],
    scales: &[u16],
    cb_u8: &[u8],
    rows: usize,
    k: usize,
    group_shift: u32,
) -> Vec<f64> {
    let n_chunks = k / 256;
    let row_scales = k >> group_shift;
    let mut out = vec![0.0_f64; rows * k];
    for r in 0..rows {
        for ch in 0..n_chunks {
            let src = &codes[(r * n_chunks + ch) * 96..(r * n_chunks + ch + 1) * 96];
            let mut buf = [0.0_f64; 256];
            for ln in 0..32 {
                let i0 = usize::from(src[ln * 2]);
                let i1 = usize::from(src[ln * 2 + 1]);
                let sgn = src[64 + ln];
                let sc = f16_to_f64(scales[r * row_scales + ((ch * 256 + ln * 8) >> group_shift)])
                    / 64.0;
                for j in 0..4 {
                    let m0 = f64::from(cb_u8[i0 * 4 + j]) * sc;
                    let m1 = f64::from(cb_u8[i1 * 4 + j]) * sc;
                    buf[ln * 8 + j] = if ((sgn >> j) & 1) != 0 { -m0 } else { m0 };
                    buf[ln * 8 + 4 + j] = if ((sgn >> (j + 4)) & 1) != 0 { -m1 } else { m1 };
                }
            }
            fwht256_in_place_f64(&mut buf);
            out[r * k + ch * 256..r * k + (ch + 1) * 256].copy_from_slice(&buf);
        }
    }
    out
}

/// FP64 dequantizer for AbsVQ-8D-4096 rows (for SQNR verification against NVFP4 source).
#[must_use]
pub fn ref_dequant_absvq4096_f64(
    codes: &[u8],
    scales: &[u16],
    cb_u8: &[u8],
    rows: usize,
    k: usize,
    group_shift: u32,
) -> Vec<f64> {
    let n_chunks = k / 256;
    let row_scales = k >> group_shift;
    let mut out = vec![0.0_f64; rows * k];
    for r in 0..rows {
        for ch in 0..n_chunks {
            let src = &codes[(r * n_chunks + ch) * 80..(r * n_chunks + ch + 1) * 80];
            let mut buf = [0.0_f64; 256];
            for ln in 0..32 {
                let po = (ln >> 1) * 3;
                let idx = if (ln & 1) == 0 {
                    usize::from(src[po]) | (usize::from(src[po + 1] & 0x0F) << 8)
                } else {
                    usize::from(src[po + 1] >> 4) | (usize::from(src[po + 2]) << 4)
                };
                let sgn = src[48 + ln];
                let sc = f16_to_f64(scales[r * row_scales + ((ch * 256 + ln * 8) >> group_shift)])
                    / 64.0;
                for j in 0..8 {
                    let m = f64::from(cb_u8[idx * 8 + j]) * sc;
                    buf[ln * 8 + j] = if ((sgn >> j) & 1) != 0 { -m } else { m };
                }
            }
            fwht256_in_place_f64(&mut buf);
            out[r * k + ch * 256..r * k + (ch + 1) * 256].copy_from_slice(&buf);
        }
    }
    out
}

/// Shared FP64 reference encoder for 8D AbsVQ (`K = 256` -> `64 B/chunk`, `K = 16` -> `48 B/chunk`).
#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "Matches the exact ABI and full GRID=9 CD=2 reference algorithm of laminar_quant_nvfp4_to_absvq8d{256,16}."
)]
fn ref_quant_nvfp4_to_absvq8d_small(
    w_q: &[u8],
    w_s: &[u8],
    gs2_per_expert: &[f32],
    cb_u8: &[u8],
    rows: usize,
    k: usize,
    rows_per_expert: usize,
    group_shift: u32,
    cb_k: usize,
) -> (Vec<u8>, Vec<u16>) {
    assert_eq!(k % 256, 0);
    assert!(cb_k == 256 || cb_k == 16);
    let chunk_bytes = if cb_k == 256 { 64usize } else { 48usize };
    let n_chunks = k / 256;
    let group_size = 1usize << group_shift;
    let n_v8 = group_size / 8;
    let row_scales = k >> group_shift;
    let mut cb = vec![[0.0_f64; 8]; cb_k];
    let mut hn2 = vec![0.0_f64; cb_k];
    for i in 0..cb_k {
        let mut s = 0.0_f64;
        for j in 0..8 {
            let f = f64::from(cb_u8[i * 8 + j]) / 64.0;
            cb[i][j] = f;
            s += f * f;
        }
        hn2[i] = 0.5 * s;
    }
    let mut codes_out = vec![0u8; rows * n_chunks * chunk_bytes];
    let mut scales_out = vec![0u16; rows * row_scales];
    for r in 0..rows {
        let exp_idx = r.checked_div(rows_per_expert).unwrap_or(0);
        let gs2 = f64::from(gs2_per_expert[exp_idx]);
        let mut frow = vec![0.0_f64; k];
        for b in 0..(k / 16) {
            let vals = dequant_nvfp4_block16(
                &w_q[r * (k / 2) + b * 8..r * (k / 2) + (b + 1) * 8],
                w_s[r * (k / 16) + b],
                gs2,
            );
            frow[b * 16..(b + 1) * 16].copy_from_slice(&vals);
        }
        for ch in 0..n_chunks {
            let mut buf = [0.0_f64; 256];
            buf.copy_from_slice(&frow[ch * 256..(ch + 1) * 256]);
            fwht256_in_place_f64(&mut buf);
            let mut idxs = [0u8; 32];
            let mut sgns = [0u8; 32];
            for g in 0..(256 / group_size) {
                let g0 = g * group_size;
                let mut g_sgns = [0u8; 32];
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
                    g_sgns[v8] = sg;
                }
                let rms = (ss / (group_size as f64)).sqrt().max(1e-8);
                let mut best_idxs = [0u8; 32];
                let mut cur_idxs = [0u8; 32];
                let mut best_s = f64_to_f16(rms);
                let mut best_err = f64::INFINITY;
                for &mult in &REF_ABSVQ_GRID9 {
                    let mut s = rms * mult;
                    for _cd in 0..2 {
                        let inv_s = if s > 1e-12 { 1.0 / s } else { 0.0 };
                        let mut num = 0.0_f64;
                        let mut den = 0.0_f64;
                        for (v8, idx_slot) in cur_idxs.iter_mut().enumerate().take(n_v8) {
                            let off = v8 * 8;
                            let mut bs = f64::NEG_INFINITY;
                            let mut bi = 0usize;
                            for idx in 0..cb_k {
                                let c = &cb[idx];
                                let mut dot = 0.0_f64;
                                for j in 0..8 {
                                    dot += abs_g[off + j] * c[j];
                                }
                                let sc = dot * inv_s - hn2[idx];
                                if sc > bs {
                                    bs = sc;
                                    bi = idx;
                                }
                            }
                            *idx_slot = bi as u8;
                            for j in 0..8 {
                                num += abs_g[off + j] * cb[bi][j];
                                den += cb[bi][j] * cb[bi][j];
                            }
                        }
                        let opt_s = if den > 1e-12 { num / den } else { rms };
                        s = f16_to_f64(f64_to_f16(opt_s));
                    }
                    let mut err = 0.0_f64;
                    for (v8, &cur_bi) in cur_idxs.iter().enumerate().take(n_v8) {
                        let off = v8 * 8;
                        let bi = usize::from(cur_bi);
                        for j in 0..8 {
                            let d = abs_g[off + j] - cb[bi][j] * s;
                            err += d * d;
                        }
                    }
                    if err < best_err {
                        best_err = err;
                        best_s = f64_to_f16(s);
                        best_idxs[..n_v8].copy_from_slice(&cur_idxs[..n_v8]);
                    }
                }
                let lane_base = g0 / 8;
                idxs[lane_base..lane_base + n_v8].copy_from_slice(&best_idxs[..n_v8]);
                sgns[lane_base..lane_base + n_v8].copy_from_slice(&g_sgns[..n_v8]);
                scales_out[r * row_scales + ((ch * 256 + g0) >> group_shift)] = best_s;
            }
            let ch_out = &mut codes_out
                [(r * n_chunks + ch) * chunk_bytes..(r * n_chunks + ch + 1) * chunk_bytes];
            if cb_k == 256 {
                for ln in 0..32 {
                    ch_out[ln * 2] = idxs[ln];
                    ch_out[ln * 2 + 1] = sgns[ln];
                }
            } else {
                for p in 0..16 {
                    ch_out[p] = (idxs[2 * p] & 0x0F) | ((idxs[2 * p + 1] & 0x0F) << 4);
                }
                ch_out[16..48].copy_from_slice(&sgns);
            }
        }
    }
    (codes_out, scales_out)
}

/// FP64 reference oracle for `laminar_quant_nvfp4_to_absvq8d256`.
/// Returns `(codes_out[rows * (k/256) * 64], scales_out[rows * (k >> group_shift)])`.
#[expect(
    clippy::too_many_arguments,
    reason = "Matches the exact ABI of laminar_quant_nvfp4_to_absvq8d256."
)]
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
    ref_quant_nvfp4_to_absvq8d_small(
        w_q,
        w_s,
        gs2_per_expert,
        cb_u8,
        rows,
        k,
        rows_per_expert,
        group_shift,
        256,
    )
}

/// FP64 reference oracle for `laminar_quant_nvfp4_to_absvq8d16`.
/// Returns `(codes_out[rows * (k/256) * 48], scales_out[rows * (k >> group_shift)])`.
#[expect(
    clippy::too_many_arguments,
    reason = "Matches the exact ABI of laminar_quant_nvfp4_to_absvq8d16."
)]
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
    ref_quant_nvfp4_to_absvq8d_small(
        w_q,
        w_s,
        gs2_per_expert,
        cb_u8,
        rows,
        k,
        rows_per_expert,
        group_shift,
        16,
    )
}

/// FP64 dequantizer for AbsVQ-8D-256 rows (`64 B/chunk` = `32 x [idx_u8, sgn_u8]`).
#[must_use]
pub fn ref_dequant_absvq8d256_f64(
    codes: &[u8],
    scales: &[u16],
    cb_u8: &[u8],
    rows: usize,
    k: usize,
    group_shift: u32,
) -> Vec<f64> {
    let n_chunks = k / 256;
    let row_scales = k >> group_shift;
    let mut out = vec![0.0_f64; rows * k];
    for r in 0..rows {
        for ch in 0..n_chunks {
            let src = &codes[(r * n_chunks + ch) * 64..(r * n_chunks + ch + 1) * 64];
            let mut buf = [0.0_f64; 256];
            for ln in 0..32 {
                let idx = usize::from(src[ln * 2]);
                let sgn = src[ln * 2 + 1];
                let sc = f16_to_f64(scales[r * row_scales + ((ch * 256 + ln * 8) >> group_shift)])
                    / 64.0;
                for j in 0..8 {
                    let m = f64::from(cb_u8[idx * 8 + j]) * sc;
                    buf[ln * 8 + j] = if ((sgn >> j) & 1) != 0 { -m } else { m };
                }
            }
            fwht256_in_place_f64(&mut buf);
            out[r * k + ch * 256..r * k + (ch + 1) * 256].copy_from_slice(&buf);
        }
    }
    out
}

/// FP64 dequantizer for AbsVQ-8D-16 rows (`48 B/chunk` = `16 B` 4-bit nibbles + `32 B` signs).
#[must_use]
pub fn ref_dequant_absvq8d16_f64(
    codes: &[u8],
    scales: &[u16],
    cb_u8: &[u8],
    rows: usize,
    k: usize,
    group_shift: u32,
) -> Vec<f64> {
    let n_chunks = k / 256;
    let row_scales = k >> group_shift;
    let mut out = vec![0.0_f64; rows * k];
    for r in 0..rows {
        for ch in 0..n_chunks {
            let src = &codes[(r * n_chunks + ch) * 48..(r * n_chunks + ch + 1) * 48];
            let mut buf = [0.0_f64; 256];
            for ln in 0..32 {
                let b = src[ln >> 1];
                let idx = usize::from(if (ln & 1) == 0 { b & 0x0F } else { b >> 4 });
                let sgn = src[16 + ln];
                let sc = f16_to_f64(scales[r * row_scales + ((ch * 256 + ln * 8) >> group_shift)])
                    / 64.0;
                for j in 0..8 {
                    let m = f64::from(cb_u8[idx * 8 + j]) * sc;
                    buf[ln * 8 + j] = if ((sgn >> j) & 1) != 0 { -m } else { m };
                }
            }
            fwht256_in_place_f64(&mut buf);
            out[r * k + ch * 256..r * k + (ch + 1) * 256].copy_from_slice(&buf);
        }
    }
    out
}
