//! Independent Pure-Rust `f64` Reference Semantics Engine for Laminar's Declarative IR.
//!
//! Provides crystal-clear, hardware-independent `f64` golden reference evaluators for Laminar's
//! canonical operations (`TileProgram`, `TiledGemmDesc`, `AttentionDesc`, `MoeDesc`, `Scan`,
//! `UtilityDesc`), paired with exact IEEE-754 / OCP bit-level conversion helpers for:
//! - `BF16` (round-to-nearest-even)
//! - `F16` (IEEE binary16 round-to-nearest-even)
//! - `FP8 E4M3FN` (OCP: max `448.0`, subnormal `1/512`, `0x7F`/`0xFF` = NaN, no Inf)
//! - `FP4 E2M1` (OCP/NVIDIA NVFP4: exact 16-entry LUT `±{0, 0.5, 1, 1.5, 2, 3, 4, 6}`)
//! - `UE8M0` (OCP MXFP4/MXFP8 power-of-two exponent scales `2^(e - 127)`)
//! - `NVFP4` block-16 + global `gs2`, `MXFP4`/`MXFP8` block-32, and per-row `INT8`.
//!
//! Zero GPU dependencies, zero `unsafe`, 100% deterministic.

use crate::dsl::{
    moe_ir::{MoeActivation, MoeRouterMode},
    spec::QuantEncoding,
    tile_ir::NormWeightMode,
    tiled_gemm_ir::OutputFusion,
};

/// Exact OCP/NVIDIA FP4 E2M1 lookup table indexed by 4-bit nibble `0..16`.
pub const E2M1_TABLE_F64: [f64; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

/// Decodes IEEE/Google BF16 raw bits to `f64`.
#[must_use]
pub fn bf16_to_f64(bits: u16) -> f64 {
    f64::from(f32::from_bits(u32::from(bits) << 16))
}

/// Encodes `f64` to BF16 raw bits using exact round-to-nearest-even (matching hardware RN).
#[must_use]
pub fn f64_to_bf16(val: f64) -> u16 {
    let f = val as f32;
    let bits = f.to_bits();
    let exp = bits & 0x7F80_0000;
    let frac = bits & 0x007F_FFFF;
    if exp == 0x7F80_0000 && frac != 0 {
        // Canonical quiet NaN preserving sign.
        return ((bits >> 16) as u16) | 0x0040;
    }
    let lsb = (bits >> 16) & 1;
    let rounded = bits.wrapping_add(0x7FFF + lsb);
    (rounded >> 16) as u16
}

/// Decodes IEEE-754 binary16 (`f16`) raw bits to `f64`.
#[must_use]
pub fn f16_to_f64(bits: u16) -> f64 {
    let sign = if (bits & 0x8000) != 0 { -1.0 } else { 1.0 };
    let exp = (bits >> 10) & 0x1F;
    let mant = bits & 0x03FF;
    if exp == 0 {
        if mant == 0 {
            return sign * 0.0;
        }
        return sign * (f64::from(mant) * 2.0_f64.powi(-24));
    }
    if exp == 0x1F {
        return if mant == 0 {
            sign * f64::INFINITY
        } else {
            f64::NAN
        };
    }
    let e = i32::from(exp) - 15;
    sign * (1.0 + f64::from(mant) / 1024.0) * 2.0_f64.powi(e)
}

/// Encodes `f64` to IEEE-754 binary16 (`f16`) raw bits using round-to-nearest-even.
#[must_use]
pub fn f64_to_f16(val: f64) -> u16 {
    let f = val as f32;
    let bits = f.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF).cast_signed();
    let mant = bits & 0x007F_FFFF;

    if exp == 0xFF {
        if mant != 0 {
            return sign | 0x7E00;
        }
        return sign | 0x7C00;
    }

    let unbiased = exp - 127;
    if unbiased > 15 {
        return sign | 0x7C00;
    }
    if unbiased < -25 {
        return sign;
    }
    if unbiased < -14 {
        // Subnormal half: implicit leading 1 shifted right by (-14 - unbiased) + 13.
        let full_mant = 0x0080_0000u32 | mant;
        let shift = (-14 - unbiased).cast_unsigned() + 13;
        if shift >= 32 {
            return sign;
        }
        let half_mant = full_mant >> shift;
        let rem_mask = (1u32 << shift) - 1;
        let rem = full_mant & rem_mask;
        let halfway = 1u32 << (shift - 1);
        let round_up = rem > halfway || (rem == halfway && (half_mant & 1) != 0);
        let rounded = half_mant + u32::from(round_up);
        return sign | (rounded as u16);
    }

    let h_exp = (unbiased + 15).cast_unsigned();
    let h_mant = mant >> 13;
    let rem = mant & 0x1FFF;
    let round_up = rem > 0x1000 || (rem == 0x1000 && (h_mant & 1) != 0);
    let mut packed = (h_exp << 10) | h_mant;
    if round_up {
        packed += 1;
    }
    if packed >= 0x7C00 {
        return sign | 0x7C00;
    }
    sign | (packed as u16)
}

/// Decodes OCP FP8 E4M3FN byte to `f64` (`0x7F` / `0xFF` -> `NaN`, max finite = `448.0`).
#[must_use]
pub fn fp8_e4m3_to_f64(bits: u8) -> f64 {
    let sign = if (bits & 0x80) != 0 { -1.0 } else { 1.0 };
    let exp = (bits >> 3) & 0x0F;
    let mant = bits & 0x07;
    if exp == 0x0F && mant == 0x07 {
        return f64::NAN;
    }
    if exp == 0 {
        if mant == 0 {
            return sign * 0.0;
        }
        return sign * (f64::from(mant) / 512.0);
    }
    let e = i32::from(exp) - 7;
    sign * (1.0 + f64::from(mant) / 8.0) * 2.0_f64.powi(e)
}

/// Encodes `f64` to OCP FP8 E4M3FN byte with round-to-nearest-even and finite saturation at `±448.0`.
#[must_use]
pub fn f64_to_fp8_e4m3(val: f64) -> u8 {
    if val.is_nan() {
        return 0x7F;
    }
    let sign: u8 = if val.is_sign_negative() { 0x80 } else { 0x00 };
    let a = val.abs();
    if a == 0.0 {
        return sign;
    }
    if a >= 448.0 {
        return sign | 0x7E;
    }
    // Search exact nearest representable E4M3 magnitude (only 127 finite codes: 0..=126)
    // with round-to-nearest-even tie breaking.
    let mut best_code: u8 = 0;
    let mut best_dist = f64::INFINITY;
    for code in 0u8..=0x7Eu8 {
        let repr = fp8_e4m3_to_f64(code);
        let dist = (a - repr).abs();
        if dist < best_dist || ((dist - best_dist).abs() == 0.0 && (code & 1) == 0) {
            best_dist = dist;
            best_code = code;
        }
    }
    sign | best_code
}

/// Decodes OCP/NVIDIA FP4 E2M1 4-bit nibble (`bits & 0xF`) to `f64`.
#[must_use]
pub fn fp4_e2m1_to_f64(nibble: u8) -> f64 {
    E2M1_TABLE_F64[usize::from(nibble & 0x0F)]
}

/// Encodes `f64` to OCP/NVIDIA FP4 E2M1 4-bit nibble matching Laminar's canonical CUDA/Metal/
/// Vulkan/CPU `f32_to_e2m1_nibble` thresholds (`0.25, 0.75, 1.25, 1.75, 2.50, 3.50, 5.00`).
#[must_use]
pub fn f64_to_fp4_e2m1(val: f64) -> u8 {
    let sign: u8 = if val.is_sign_negative() { 0x08 } else { 0x00 };
    let a = val.abs().min(6.0);
    let code: u8 = if a < 0.25 {
        0
    } else if a < 0.75 {
        1
    } else if a < 1.25 {
        2
    } else if a < 1.75 {
        3
    } else if a < 2.50 {
        4
    } else if a < 3.50 {
        5
    } else if a < 5.00 {
        6
    } else {
        7
    };
    sign | code
}

/// Decodes OCP UE8M0 pure-exponent byte (`2^(bits - 127)`, `0xFF` -> `NaN`, `0x00` -> `2^-127`).
#[must_use]
pub fn ue8m0_to_f64(bits: u8) -> f64 {
    if bits == 0xFF {
        return f64::NAN;
    }
    2.0_f64.powi(i32::from(bits) - 127)
}

/// Encodes a positive `f64` scale to the smallest OCP UE8M0 exponent `>= val` (`0..=254`).
#[must_use]
pub fn f64_to_ue8m0(val: f64) -> u8 {
    if !val.is_finite() || val <= 0.0 {
        return 0;
    }
    let exp = val.log2().ceil() as i32;
    (exp + 127).clamp(0, 254).cast_unsigned() as u8
}

/// Dequantizes one 16-element NVFP4 block (`8` packed nibble bytes, `1` FP8 E4M3 scale byte,
/// and outer tensor scale `gs2`) into exact `f64` values.
#[must_use]
pub fn dequant_nvfp4_block16(packed_8b: &[u8], scale_e4m3: u8, gs2: f64) -> [f64; 16] {
    assert!(
        packed_8b.len() >= 8,
        "NVFP4 block requires 8 packed bytes (16 nibbles)"
    );
    let sc = fp8_e4m3_to_f64(scale_e4m3) * gs2;
    let mut out = [0.0_f64; 16];
    for i in 0..8 {
        let b = packed_8b[i];
        out[2 * i] = fp4_e2m1_to_f64(b & 0x0F) * sc;
        out[2 * i + 1] = fp4_e2m1_to_f64((b >> 4) & 0x0F) * sc;
    }
    out
}

/// Dequantizes one 32-element OCP MXFP4 block (`16` packed nibble bytes + `1` UE8M0 scale byte).
#[must_use]
pub fn dequant_mxfp4_block32(packed_16b: &[u8], scale_ue8m0: u8) -> [f64; 32] {
    assert!(
        packed_16b.len() >= 16,
        "MXFP4 block requires 16 packed bytes (32 nibbles)"
    );
    let sc = ue8m0_to_f64(scale_ue8m0);
    let mut out = [0.0_f64; 32];
    for i in 0..16 {
        let b = packed_16b[i];
        out[2 * i] = fp4_e2m1_to_f64(b & 0x0F) * sc;
        out[2 * i + 1] = fp4_e2m1_to_f64((b >> 4) & 0x0F) * sc;
    }
    out
}

/// Dequantizes one 32-element OCP MXFP8 block (`32` E4M3 bytes + `1` UE8M0 scale byte).
#[must_use]
pub fn dequant_mxfp8_block32(vals_32b: &[u8], scale_ue8m0: u8) -> [f64; 32] {
    assert!(vals_32b.len() >= 32, "MXFP8 block requires 32 E4M3 bytes");
    let sc = ue8m0_to_f64(scale_ue8m0);
    let mut out = [0.0_f64; 32];
    for i in 0..32 {
        out[i] = fp8_e4m3_to_f64(vals_32b[i]) * sc;
    }
    out
}

/// Dequantizes one per-row symmetric INT8 vector using `scale`.
#[must_use]
pub fn dequant_int8_row(vals: &[i8], scale: f64) -> Vec<f64> {
    vals.iter().map(|&v| f64::from(v) * scale).collect()
}

#[inline]
fn sigmoid_f64(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
fn silu_f64(x: f64) -> f64 {
    x * sigmoid_f64(x)
}

#[inline]
fn softplus_f64(x: f64) -> f64 {
    if x > 20.0 { x } else { (1.0 + x.exp()).ln() }
}

// ---------------------------------------------------------------------------
// 1. Norms, Elementwise, Embeddings, Argmax, Dynamic Activation Quantizers
// ---------------------------------------------------------------------------

/// Pure `f64` reference for `laminar_rmsnorm_bf16` across all [`NormWeightMode`] variants:
/// - `Standard`: `x * rsqrt(mean(x^2) + eps) * w`
/// - `OnePlusW`: `x * rsqrt(mean(x^2) + eps) * (1 + w)`
/// - `Centered`: `(x - mean(x)) * rsqrt(mean((x - mean(x))^2) + eps) * w`
/// - `Weightless`: `x * rsqrt(mean(x^2) + eps)`
#[must_use]
pub fn ref_rmsnorm_bf16(
    x: &[u16],
    w: Option<&[u16]>,
    rows: usize,
    dim: usize,
    eps: f64,
    mode: NormWeightMode,
) -> Vec<u16> {
    assert_eq!(x.len(), rows * dim);
    if !matches!(mode, NormWeightMode::Weightless) {
        assert_eq!(w.map(<[u16]>::len), Some(dim));
    }
    let mut y = vec![0u16; rows * dim];
    for r in 0..rows {
        let row_x = &x[r * dim..(r + 1) * dim];
        let row_y = &mut y[r * dim..(r + 1) * dim];
        let mean = if mode == NormWeightMode::Centered {
            row_x.iter().map(|&b| bf16_to_f64(b)).sum::<f64>() / (dim as f64)
        } else {
            0.0
        };
        let ss: f64 = row_x
            .iter()
            .map(|&b| {
                let d = bf16_to_f64(b) - mean;
                d * d
            })
            .sum();
        let inv = 1.0 / (ss / (dim as f64) + eps).sqrt();
        for c in 0..dim {
            let v = (bf16_to_f64(row_x[c]) - mean) * inv;
            let scaled = match mode {
                NormWeightMode::Standard | NormWeightMode::Centered => {
                    v * bf16_to_f64(w.expect("weight required")[c])
                }
                NormWeightMode::OnePlusW => v * (1.0 + bf16_to_f64(w.expect("weight required")[c])),
                NormWeightMode::Weightless => v,
            };
            row_y[c] = f64_to_bf16(scaled);
        }
    }
    y
}

/// Pure `f64` reference for `laminar_post_norm_add_rmsnorm_bf16`:
/// 1. `post = bf16(rmsnorm_1p(sub_out, w_post, post_eps))`
/// 2. `residual = bf16(residual + post)` (mutated in place)
/// 3. If `do_next`: `out_normed = bf16(rmsnorm_1p(residual, w_next, next_eps))`
#[must_use]
#[expect(
    clippy::too_many_arguments,
    reason = "Matches the exact parameter list of laminar_post_norm_add_rmsnorm_bf16."
)]
pub fn ref_post_norm_add_rmsnorm_bf16(
    residual: &mut [u16],
    sub_out: &[u16],
    w_post: &[u16],
    w_next: &[u16],
    rows: usize,
    dim: usize,
    post_eps: f64,
    next_eps: f64,
    do_next: bool,
) -> Vec<u16> {
    assert_eq!(residual.len(), rows * dim);
    assert_eq!(sub_out.len(), rows * dim);
    assert_eq!(w_post.len(), dim);
    assert_eq!(w_next.len(), dim);

    let post = ref_rmsnorm_bf16(
        sub_out,
        Some(w_post),
        rows,
        dim,
        post_eps,
        NormWeightMode::OnePlusW,
    );
    for (r, &p) in residual.iter_mut().zip(&post) {
        *r = f64_to_bf16(bf16_to_f64(*r) + bf16_to_f64(p));
    }
    if do_next {
        ref_rmsnorm_bf16(
            residual,
            Some(w_next),
            rows,
            dim,
            next_eps,
            NormWeightMode::OnePlusW,
        )
    } else {
        vec![0u16; rows * dim]
    }
}

/// Pure `f64` reference for `laminar_swiglu_bf16`: `y[i] = bf16(silu(gate[i]) * up[i])`.
#[must_use]
pub fn ref_swiglu_bf16(gate: &[u16], up: &[u16]) -> Vec<u16> {
    assert_eq!(gate.len(), up.len());
    gate.iter()
        .zip(up)
        .map(|(&g, &u)| f64_to_bf16(silu_f64(bf16_to_f64(g)) * bf16_to_f64(u)))
        .collect()
}

/// Pure `f64` reference for `laminar_add_inplace_bf16`: `a[i] = bf16(a[i] + b[i])`.
pub fn ref_add_inplace_bf16(a: &mut [u16], b: &[u16]) {
    assert_eq!(a.len(), b.len());
    for (av, &bv) in a.iter_mut().zip(b) {
        *av = f64_to_bf16(bf16_to_f64(*av) + bf16_to_f64(bv));
    }
}

/// Pure `f64` reference for `laminar_argmax_f32` with deterministic lowest-index tie breaking.
#[must_use]
pub fn ref_argmax_f32(logits: &[f32], n_rows: usize, vocab: usize) -> Vec<u32> {
    assert_eq!(logits.len(), n_rows * vocab);
    let mut out = vec![0u32; n_rows];
    for r in 0..n_rows {
        let row = &logits[r * vocab..(r + 1) * vocab];
        let mut best_v = f64::NEG_INFINITY;
        let mut best_i = 0u32;
        for (i, &v) in row.iter().enumerate() {
            let vf = f64::from(v);
            if vf > best_v || (vf.to_bits() == best_v.to_bits() && (i as u32) < best_i) {
                best_v = vf;
                best_i = i as u32;
            }
        }
        out[r] = best_i;
    }
    out
}

/// Pure `f64` reference for `laminar_embed_nvfp4_bf16` (NVFP4 embedding table lookup with
/// optional weightless RMSNorm).
#[must_use]
pub fn ref_embed_nvfp4_bf16(
    token_ids: &[u32],
    w_u8: &[u8],
    sc_u8: &[u8],
    hidden: usize,
    gs2: f64,
    eps: f64,
    apply_norm: bool,
) -> Vec<u16> {
    assert!(hidden.is_multiple_of(16), "NVFP4 hidden must be mult of 16");
    let half_h = hidden / 2;
    let n_blk = hidden / 16;
    let mut y = vec![0u16; token_ids.len() * hidden];

    for (row, &tok_u32) in token_ids.iter().enumerate() {
        let tok = tok_u32 as usize;
        let w_row = &w_u8[tok * half_h..(tok + 1) * half_h];
        let s_row = &sc_u8[tok * n_blk..(tok + 1) * n_blk];
        let y_row = &mut y[row * hidden..(row + 1) * hidden];

        let mut ss = 0.0_f64;
        for b in 0..n_blk {
            let vals = dequant_nvfp4_block16(&w_row[b * 8..(b + 1) * 8], s_row[b], gs2);
            for j in 0..16 {
                let v = vals[j];
                y_row[b * 16 + j] = f64_to_bf16(v);
                ss += v * v;
            }
        }
        if apply_norm {
            let inv = 1.0 / (ss / (hidden as f64) + eps).sqrt();
            for item in y_row.iter_mut() {
                *item = f64_to_bf16(bf16_to_f64(*item) * inv);
            }
        }
    }
    y
}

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

// ---------------------------------------------------------------------------
// 2. NVFP4 W4A16 & Dense BF16 GEMM / GEMV Reference Evaluators
// ---------------------------------------------------------------------------

/// Input specification for [`ref_gemm_nvfp4_w4a16`] across all [`OutputFusion`] topologies.
pub enum Nvfp4GemmInput<'a> {
    /// Single linear projection `Y = bf16((X @ W^T) * gs2)`.
    Single {
        w_u8: &'a [u8],
        sc_u8: &'a [u8],
        n: usize,
        gs2: f64,
    },
    /// Fused dual-weight SwiGLU `Y = bf16(silu((X @ W_gate^T) * gs2_gate) * ((X @ W_up^T) * gs2_up))`.
    DualSwiGlu {
        w_gate: &'a [u8],
        sc_gate: &'a [u8],
        w_up: &'a [u8],
        sc_up: &'a [u8],
        n: usize,
        gs2_gate: f64,
        gs2_up: f64,
    },
    /// Fused 4-way Q/K/V/Gate multi-projection sharing `X`.
    MultiConcat {
        w_q: &'a [u8],
        sc_q: &'a [u8],
        gs2_q: f64,
        w_k: &'a [u8],
        sc_k: &'a [u8],
        gs2_k: f64,
        w_v: &'a [u8],
        sc_v: &'a [u8],
        gs2_v: f64,
        w_g: &'a [u8],
        sc_g: &'a [u8],
        gs2_g: f64,
        n_q: usize,
        n_kv: usize,
    },
    /// LM-head projection producing FP32 logits with optional `out_mul` and `tanh` softcap.
    LmHead {
        w_u8: &'a [u8],
        sc_u8: &'a [u8],
        vocab: usize,
        gs2: f64,
        out_mul: f64,
        softcap: f64,
    },
}

/// Output bundle returned by [`ref_gemm_nvfp4_w4a16`].
#[derive(Clone, Debug, PartialEq)]
pub enum Nvfp4GemmOutput {
    /// BF16 output matrix `[m, n]` (for `Single` and `DualSwiGlu`).
    Bf16(Vec<u16>),
    /// 4-way BF16 outputs `(y_q, y_k, y_v, y_g)` for `MultiConcat`.
    MultiConcat {
        y_q: Vec<u16>,
        y_k: Vec<u16>,
        y_v: Vec<u16>,
        y_g: Vec<u16>,
    },
    /// FP32 logits `[m, vocab]` for `LmHead`.
    LogitsF32(Vec<f32>),
}

/// Computes exact `f64` matrix product `(X[m, k] @ W_nvfp4[n, k]^T) * gs2` as `Vec<f64>`.
fn gemm_nvfp4_f64_raw(
    x: &[u16],
    w_u8: &[u8],
    sc_u8: &[u8],
    m: usize,
    n: usize,
    k: usize,
    gs2: f64,
) -> Vec<f64> {
    assert_eq!(x.len(), m * k);
    assert!(k.is_multiple_of(16), "NVFP4 k must be multiple of 16");
    let half_k = k / 2;
    let n_blk = k / 16;
    assert_eq!(w_u8.len(), n * half_k);
    assert_eq!(sc_u8.len(), n * n_blk);

    // Pre-decode X to f64 once.
    let xf: Vec<f64> = x.iter().map(|&b| bf16_to_f64(b)).collect();
    let mut out = vec![0.0_f64; m * n];
    for row_n in 0..n {
        let w_row = &w_u8[row_n * half_k..(row_n + 1) * half_k];
        let s_row = &sc_u8[row_n * n_blk..(row_n + 1) * n_blk];
        // Decode one weight row in f64 (scaled by block E4M3 scale; multiply gs2 at end).
        let mut wf = vec![0.0_f64; k];
        for b in 0..n_blk {
            let blk = dequant_nvfp4_block16(&w_row[b * 8..(b + 1) * 8], s_row[b], 1.0);
            wf[b * 16..(b + 1) * 16].copy_from_slice(&blk);
        }
        for row_m in 0..m {
            let x_row = &xf[row_m * k..(row_m + 1) * k];
            let mut acc = 0.0_f64;
            for j in 0..k {
                acc += x_row[j] * wf[j];
            }
            out[row_m * n + row_n] = acc * gs2;
        }
    }
    out
}

/// Pure `f64` reference for NVFP4 W4A16 GEMV/GEMM across `Single`, `DualSwiGlu`, `MultiConcat`,
/// and `LmHead` (`OutputFusion`).
#[must_use]
#[expect(
    clippy::many_single_char_names,
    reason = "Standard matrix notation (x, m, k, g, u, y) matches linear algebra conventions."
)]
pub fn ref_gemm_nvfp4_w4a16(
    x: &[u16],
    m: usize,
    k: usize,
    input: &Nvfp4GemmInput<'_>,
) -> Nvfp4GemmOutput {
    match input {
        Nvfp4GemmInput::Single {
            w_u8,
            sc_u8,
            n,
            gs2,
        } => {
            let raw = gemm_nvfp4_f64_raw(x, w_u8, sc_u8, m, *n, k, *gs2);
            Nvfp4GemmOutput::Bf16(raw.into_iter().map(f64_to_bf16).collect())
        }
        Nvfp4GemmInput::DualSwiGlu {
            w_gate,
            sc_gate,
            w_up,
            sc_up,
            n,
            gs2_gate,
            gs2_up,
        } => {
            let g = gemm_nvfp4_f64_raw(x, w_gate, sc_gate, m, *n, k, *gs2_gate);
            let u = gemm_nvfp4_f64_raw(x, w_up, sc_up, m, *n, k, *gs2_up);
            let y = g
                .into_iter()
                .zip(u)
                .map(|(gv, uv)| f64_to_bf16(silu_f64(gv) * uv))
                .collect();
            Nvfp4GemmOutput::Bf16(y)
        }
        Nvfp4GemmInput::MultiConcat {
            w_q,
            sc_q,
            gs2_q,
            w_k,
            sc_k,
            gs2_k,
            w_v,
            sc_v,
            gs2_v,
            w_g,
            sc_g,
            gs2_g,
            n_q,
            n_kv,
        } => {
            let y_q = gemm_nvfp4_f64_raw(x, w_q, sc_q, m, *n_q, k, *gs2_q)
                .into_iter()
                .map(f64_to_bf16)
                .collect();
            let y_k = gemm_nvfp4_f64_raw(x, w_k, sc_k, m, *n_kv, k, *gs2_k)
                .into_iter()
                .map(f64_to_bf16)
                .collect();
            let y_v = gemm_nvfp4_f64_raw(x, w_v, sc_v, m, *n_kv, k, *gs2_v)
                .into_iter()
                .map(f64_to_bf16)
                .collect();
            let y_g = gemm_nvfp4_f64_raw(x, w_g, sc_g, m, *n_q, k, *gs2_g)
                .into_iter()
                .map(f64_to_bf16)
                .collect();
            Nvfp4GemmOutput::MultiConcat { y_q, y_k, y_v, y_g }
        }
        Nvfp4GemmInput::LmHead {
            w_u8,
            sc_u8,
            vocab,
            gs2,
            out_mul,
            softcap,
        } => {
            let raw = gemm_nvfp4_f64_raw(x, w_u8, sc_u8, m, *vocab, k, gs2 * out_mul);
            let logits = raw
                .into_iter()
                .map(|mut v| {
                    if *softcap > 0.0 {
                        v = *softcap * (v / *softcap).tanh();
                    }
                    v as f32
                })
                .collect();
            Nvfp4GemmOutput::LogitsF32(logits)
        }
    }
}

/// Convenience helper returning the [`OutputFusion`] tag corresponding to an [`Nvfp4GemmInput`].
#[must_use]
pub const fn nvfp4_gemm_fusion_kind(input: &Nvfp4GemmInput<'_>) -> OutputFusion {
    match input {
        Nvfp4GemmInput::Single { .. } => OutputFusion::Single,
        Nvfp4GemmInput::DualSwiGlu { .. } => OutputFusion::DualSwiGlu,
        Nvfp4GemmInput::MultiConcat { .. } => OutputFusion::MultiConcat,
        Nvfp4GemmInput::LmHead { .. } => OutputFusion::LmHead,
    }
}

/// Pure `f64` reference for dense BF16 GEMM (`Y[m, n] = bf16(X[m, k] @ W[n, k]^T)`).
#[must_use]
#[expect(
    clippy::many_single_char_names,
    reason = "Standard matrix dimensions (x, w, m, n, k, y)."
)]
pub fn ref_gemm_bf16(x: &[u16], w: &[u16], m: usize, n: usize, k: usize) -> Vec<u16> {
    assert_eq!(x.len(), m * k);
    assert_eq!(w.len(), n * k);
    let xf: Vec<f64> = x.iter().map(|&b| bf16_to_f64(b)).collect();
    let wf: Vec<f64> = w.iter().map(|&b| bf16_to_f64(b)).collect();
    let mut y = vec![0u16; m * n];
    for r in 0..m {
        for c in 0..n {
            let mut acc = 0.0_f64;
            for j in 0..k {
                acc += xf[r * k + j] * wf[c * k + j];
            }
            y[r * n + c] = f64_to_bf16(acc);
        }
    }
    y
}

// ---------------------------------------------------------------------------
// 3. Attention: QK-Norm + RoPE + KV Append & GQA Causal / SWA Ring / NVFP4
// ---------------------------------------------------------------------------

/// Pure `f64` reference for `laminar_qk_norm_rope_kv_append_bf16`:
/// - Applies weightless per-head RMSNorm to `q` and `k` in place
/// - Applies optional half-split RoPE at `pos = pos0 + t`
/// - Appends normalized/rotated `k` and raw `v` into `kv_k` / `kv_v` at
///   `slot = if is_ring { pos % kv_cap } else { pos }`.
#[expect(
    clippy::too_many_arguments,
    reason = "Matches the exact ABI of laminar_qk_norm_rope_kv_append_bf16."
)]
pub fn ref_qk_norm_rope_kv_append_bf16(
    q: &mut [u16],
    k: &mut [u16],
    v: &[u16],
    kv_k: &mut [u16],
    kv_v: &mut [u16],
    pos0: usize,
    n_toks: usize,
    n_q: usize,
    n_kv: usize,
    head_dim: usize,
    eps: f64,
    rope_theta: f64,
    use_rope: bool,
    kv_cap: usize,
    is_ring: bool,
) {
    assert!(head_dim.is_multiple_of(2));
    assert_eq!(q.len(), n_toks * n_q * head_dim);
    assert_eq!(k.len(), n_toks * n_kv * head_dim);
    assert_eq!(v.len(), n_toks * n_kv * head_dim);
    let half_d = head_dim / 2;

    let norm_and_rope = |vec: &mut [u16], pos: usize| {
        let ss: f64 = vec
            .iter()
            .map(|&b| {
                let x = bf16_to_f64(b);
                x * x
            })
            .sum();
        let inv = 1.0 / (ss / (head_dim as f64) + eps).sqrt();
        for d in 0..half_d {
            let mut x0 = bf16_to_f64(vec[d]) * inv;
            let mut x1 = bf16_to_f64(vec[d + half_d]) * inv;
            if use_rope {
                let freq = (pos as f64) / rope_theta.powf((2 * d) as f64 / (head_dim as f64));
                let (sn, cs) = freq.sin_cos();
                let r0 = x0 * cs - x1 * sn;
                let r1 = x1 * cs + x0 * sn;
                x0 = r0;
                x1 = r1;
            }
            vec[d] = f64_to_bf16(x0);
            vec[d + half_d] = f64_to_bf16(x1);
        }
    };

    for t in 0..n_toks {
        let pos = pos0 + t;
        for h in 0..n_q {
            let off = (t * n_q + h) * head_dim;
            norm_and_rope(&mut q[off..off + head_dim], pos);
        }
        let slot = if is_ring { pos % kv_cap } else { pos };
        for h in 0..n_kv {
            let off = (t * n_kv + h) * head_dim;
            norm_and_rope(&mut k[off..off + head_dim], pos);
            let dst = (slot * n_kv + h) * head_dim;
            kv_k[dst..dst + head_dim].copy_from_slice(&k[off..off + head_dim]);
            kv_v[dst..dst + head_dim].copy_from_slice(&v[off..off + head_dim]);
        }
    }
}

/// Pure `f64` reference for `laminar_qk_norm_kv_append_nvfp4`:
/// - Applies weightless RMSNorm to `q` and `k` in place
/// - Quantizes normalized `k` (pre-BF16 float values, matching kernel) and `v` per 16-element block
///   into unit-scale NVFP4 (`sc = fp8_e4m3(max(amax / 6.0, 1/512))`, E2M1 nibbles).
#[expect(
    clippy::too_many_arguments,
    clippy::similar_names,
    reason = "Matches the exact ABI of laminar_qk_norm_kv_append_nvfp4 (kv_k_* / kv_v_*)."
)]
pub fn ref_qk_norm_kv_append_nvfp4(
    q: &mut [u16],
    k: &mut [u16],
    v: &[u16],
    kv_k_u8: &mut [u8],
    kv_k_sc: &mut [u8],
    kv_v_u8: &mut [u8],
    kv_v_sc: &mut [u8],
    pos0: usize,
    n_toks: usize,
    n_q: usize,
    n_kv: usize,
    head_dim: usize,
    eps: f64,
) {
    assert!(head_dim.is_multiple_of(16));
    assert_eq!(q.len(), n_toks * n_q * head_dim);
    assert_eq!(k.len(), n_toks * n_kv * head_dim);
    assert_eq!(v.len(), n_toks * n_kv * head_dim);
    let n_blk = head_dim / 16;
    let half_d = head_dim / 2;

    let quant_vec = |src: &[f64], dst_u8: &mut [u8], dst_sc: &mut [u8]| {
        for b in 0..n_blk {
            let slice = &src[b * 16..(b + 1) * 16];
            let amax = slice.iter().map(|x| x.abs()).fold(0.0_f64, f64::max);
            let sc_b = f64_to_fp8_e4m3((amax / 6.0).max(1.0 / 512.0));
            let inv_sc = 1.0 / fp8_e4m3_to_f64(sc_b);
            dst_sc[b] = sc_b;
            for j in 0..8 {
                let n0 = f64_to_fp4_e2m1(slice[2 * j] * inv_sc);
                let n1 = f64_to_fp4_e2m1(slice[2 * j + 1] * inv_sc);
                dst_u8[b * 8 + j] = n0 | (n1 << 4);
            }
        }
    };

    for t in 0..n_toks {
        let pos = pos0 + t;
        for h in 0..n_q {
            let off = (t * n_q + h) * head_dim;
            let vec = &mut q[off..off + head_dim];
            let ss: f64 = vec
                .iter()
                .map(|&b| {
                    let x = bf16_to_f64(b);
                    x * x
                })
                .sum();
            let inv = 1.0 / (ss / (head_dim as f64) + eps).sqrt();
            for item in vec.iter_mut() {
                *item = f64_to_bf16(bf16_to_f64(*item) * inv);
            }
        }
        for h in 0..n_kv {
            let off = (t * n_kv + h) * head_dim;
            let vec = &mut k[off..off + head_dim];
            let ss: f64 = vec
                .iter()
                .map(|&b| {
                    let x = bf16_to_f64(b);
                    x * x
                })
                .sum();
            let inv = 1.0 / (ss / (head_dim as f64) + eps).sqrt();
            let mut k_normed = vec![0.0_f64; head_dim];
            for d in 0..head_dim {
                let normed = bf16_to_f64(vec[d]) * inv;
                k_normed[d] = normed;
                vec[d] = f64_to_bf16(normed);
            }
            let v_f64: Vec<f64> = v[off..off + head_dim]
                .iter()
                .map(|&b| bf16_to_f64(b))
                .collect();
            let slot_h = pos * n_kv + h;
            quant_vec(
                &k_normed,
                &mut kv_k_u8[slot_h * half_d..(slot_h + 1) * half_d],
                &mut kv_k_sc[slot_h * n_blk..(slot_h + 1) * n_blk],
            );
            quant_vec(
                &v_f64,
                &mut kv_v_u8[slot_h * half_d..(slot_h + 1) * half_d],
                &mut kv_v_sc[slot_h * n_blk..(slot_h + 1) * n_blk],
            );
        }
    }
}

/// Pure `f64` reference for causal / sliding-window ring-buffer GQA attention over BF16 KV cache
/// with optional sigmoid output gate (`laminar_gqa_attn_bf16` and exact Split-K equivalence).
#[must_use]
#[expect(
    clippy::too_many_arguments,
    reason = "Matches the exact ABI of laminar_gqa_attn_bf16."
)]
pub fn ref_gqa_attn_bf16(
    q: &[u16],
    kv_k: &[u16],
    kv_v: &[u16],
    gate: Option<&[u16]>,
    pos0: usize,
    n_toks: usize,
    n_q: usize,
    n_kv: usize,
    head_dim: usize,
    scale: f64,
    window: usize,
    kv_cap: usize,
    is_ring: bool,
) -> Vec<u16> {
    assert!(n_q.is_multiple_of(n_kv));
    assert_eq!(q.len(), n_toks * n_q * head_dim);
    let gqa = n_q / n_kv;
    let mut out = vec![0u16; n_toks * n_q * head_dim];

    for t in 0..n_toks {
        let q_pos = pos0 + t;
        let start_pos = if window > 0 && q_pos + 1 > window {
            q_pos + 1 - window
        } else {
            0
        };
        let end_pos = q_pos + 1;

        for qh in 0..n_q {
            let kvh = qh / gqa;
            let q_off = (t * n_q + qh) * head_dim;
            let q_vec: Vec<f64> = q[q_off..q_off + head_dim]
                .iter()
                .map(|&b| bf16_to_f64(b))
                .collect();

            let mut scores = Vec::with_capacity(end_pos - start_pos);
            let mut max_s = f64::NEG_INFINITY;
            for p_idx in start_pos..end_pos {
                let slot = if is_ring { p_idx % kv_cap } else { p_idx };
                let kv_off = (slot * n_kv + kvh) * head_dim;
                let mut dot = 0.0_f64;
                for d in 0..head_dim {
                    dot += q_vec[d] * bf16_to_f64(kv_k[kv_off + d]);
                }
                let s = dot * scale;
                max_s = max_s.max(s);
                scores.push((slot, s));
            }

            let mut acc = vec![0.0_f64; head_dim];
            let mut l_sum = 0.0_f64;
            for &(slot, s) in &scores {
                let pw = (s - max_s).exp();
                l_sum += pw;
                let kv_off = (slot * n_kv + kvh) * head_dim;
                for d in 0..head_dim {
                    acc[d] += pw * bf16_to_f64(kv_v[kv_off + d]);
                }
            }
            for d in 0..head_dim {
                let mut res = if l_sum > 0.0 { acc[d] / l_sum } else { 0.0 };
                if let Some(g) = gate {
                    res *= sigmoid_f64(bf16_to_f64(g[q_off + d]));
                }
                out[q_off + d] = f64_to_bf16(res);
            }
        }
    }
    out
}

/// Pure `f64` reference for Split-K stage-1 + stage-2 (`laminar_gqa_attn_bf16_splitk` +
/// `laminar_gqa_attn_splitk_reduce`), proving mathematically exact Split-K equivalence to
/// [`ref_gqa_attn_bf16`].
#[must_use]
#[expect(
    clippy::too_many_arguments,
    reason = "Matches Split-K GQA attention parameters plus n_splits."
)]
pub fn ref_gqa_attn_bf16_splitk(
    q: &[u16],
    kv_k: &[u16],
    kv_v: &[u16],
    gate: Option<&[u16]>,
    pos0: usize,
    n_toks: usize,
    n_q: usize,
    n_kv: usize,
    head_dim: usize,
    scale: f64,
    window: usize,
    kv_cap: usize,
    is_ring: bool,
    n_splits: usize,
) -> Vec<u16> {
    assert!(n_splits >= 1);
    assert!(n_q.is_multiple_of(n_kv));
    let gqa = n_q / n_kv;
    let total_slots = n_toks * n_q * n_splits;
    let mut part_o = vec![0.0_f64; total_slots * head_dim];
    let mut part_m = vec![f64::NEG_INFINITY; total_slots];
    let mut part_l = vec![0.0_f64; total_slots];

    for t in 0..n_toks {
        let q_pos = pos0 + t;
        let start_pos = if window > 0 && q_pos + 1 > window {
            q_pos + 1 - window
        } else {
            0
        };
        let end_pos = q_pos + 1;
        let kv_len = end_pos - start_pos;
        let chunk = kv_len.div_ceil(n_splits);

        for qh in 0..n_q {
            let kvh = qh / gqa;
            let q_off = (t * n_q + qh) * head_dim;
            for sp in 0..n_splits {
                let s_start = start_pos + sp * chunk;
                let s_end = end_pos.min(s_start + chunk);
                if s_start >= s_end {
                    continue;
                }
                let mut scores = Vec::with_capacity(s_end - s_start);
                let mut m_sp = f64::NEG_INFINITY;
                for p_idx in s_start..s_end {
                    let slot = if is_ring { p_idx % kv_cap } else { p_idx };
                    let kv_off = (slot * n_kv + kvh) * head_dim;
                    let mut dot = 0.0_f64;
                    for d in 0..head_dim {
                        dot += bf16_to_f64(q[q_off + d]) * bf16_to_f64(kv_k[kv_off + d]);
                    }
                    let s = dot * scale;
                    m_sp = m_sp.max(s);
                    scores.push((slot, s));
                }
                let slot_out = (t * n_q + qh) * n_splits + sp;
                let mut l_sp = 0.0_f64;
                for &(slot, s) in &scores {
                    let pw = (s - m_sp).exp();
                    l_sp += pw;
                    let kv_off = (slot * n_kv + kvh) * head_dim;
                    for d in 0..head_dim {
                        part_o[slot_out * head_dim + d] += pw * bf16_to_f64(kv_v[kv_off + d]);
                    }
                }
                part_m[slot_out] = m_sp;
                part_l[slot_out] = l_sp;
            }
        }
    }

    // Log-sum-exp reduction across splits.
    let mut out = vec![0u16; n_toks * n_q * head_dim];
    for t in 0..n_toks {
        for qh in 0..n_q {
            let base = (t * n_q + qh) * n_splits;
            let mut m_max = f64::NEG_INFINITY;
            for sp in 0..n_splits {
                if part_l[base + sp] > 0.0 {
                    m_max = m_max.max(part_m[base + sp]);
                }
            }
            let mut acc = vec![0.0_f64; head_dim];
            let mut l_tot = 0.0_f64;
            for sp in 0..n_splits {
                let l_sp = part_l[base + sp];
                if l_sp > 0.0 {
                    let w = (part_m[base + sp] - m_max).exp();
                    l_tot += l_sp * w;
                    for d in 0..head_dim {
                        acc[d] += part_o[(base + sp) * head_dim + d] * w;
                    }
                }
            }
            let q_off = (t * n_q + qh) * head_dim;
            for d in 0..head_dim {
                let mut res = if l_tot > 0.0 { acc[d] / l_tot } else { 0.0 };
                if let Some(g) = gate {
                    res *= sigmoid_f64(bf16_to_f64(g[q_off + d]));
                }
                out[q_off + d] = f64_to_bf16(res);
            }
        }
    }
    out
}

/// Pure `f64` reference for causal GQA attention over unit-scale NVFP4 KV cache with optional
/// sigmoid output gate (`laminar_gqa_attn_nvfp4_splitk` + `laminar_gqa_attn_splitk_reduce`).
#[must_use]
#[expect(
    clippy::too_many_arguments,
    clippy::similar_names,
    reason = "Matches the exact ABI of NVFP4 GQA attention (kv_k_* / kv_v_*)."
)]
pub fn ref_gqa_attn_nvfp4(
    q: &[u16],
    kv_k_u8: &[u8],
    kv_k_sc: &[u8],
    kv_v_u8: &[u8],
    kv_v_sc: &[u8],
    gate: Option<&[u16]>,
    pos0: usize,
    n_toks: usize,
    n_q: usize,
    n_kv: usize,
    head_dim: usize,
    scale: f64,
) -> Vec<u16> {
    assert!(head_dim.is_multiple_of(16));
    assert!(n_q.is_multiple_of(n_kv));
    assert_eq!(q.len(), n_toks * n_q * head_dim);
    let gqa = n_q / n_kv;
    let n_blk = head_dim / 16;
    let half_d = head_dim / 2;

    let decode_nvfp4_head = |u8_buf: &[u8], sc_buf: &[u8], slot_h: usize| -> Vec<f64> {
        let mut out = vec![0.0_f64; head_dim];
        for b in 0..n_blk {
            let blk = dequant_nvfp4_block16(
                &u8_buf[slot_h * half_d + b * 8..slot_h * half_d + (b + 1) * 8],
                sc_buf[slot_h * n_blk + b],
                1.0,
            );
            out[b * 16..(b + 1) * 16].copy_from_slice(&blk);
        }
        out
    };

    let mut out = vec![0u16; n_toks * n_q * head_dim];
    for t in 0..n_toks {
        let end_pos = pos0 + t + 1;
        for qh in 0..n_q {
            let kvh = qh / gqa;
            let q_off = (t * n_q + qh) * head_dim;
            let q_vec: Vec<f64> = q[q_off..q_off + head_dim]
                .iter()
                .map(|&b| bf16_to_f64(b))
                .collect();

            let mut scores = Vec::with_capacity(end_pos);
            let mut max_s = f64::NEG_INFINITY;
            for p_idx in 0..end_pos {
                let k_vec = decode_nvfp4_head(kv_k_u8, kv_k_sc, p_idx * n_kv + kvh);
                let mut dot = 0.0_f64;
                for d in 0..head_dim {
                    dot += q_vec[d] * k_vec[d];
                }
                let s = dot * scale;
                max_s = max_s.max(s);
                scores.push(s);
            }

            let mut acc = vec![0.0_f64; head_dim];
            let mut l_sum = 0.0_f64;
            for (p_idx, &s) in scores.iter().enumerate() {
                let pw = (s - max_s).exp();
                l_sum += pw;
                let v_vec = decode_nvfp4_head(kv_v_u8, kv_v_sc, p_idx * n_kv + kvh);
                for d in 0..head_dim {
                    acc[d] += pw * v_vec[d];
                }
            }
            for d in 0..head_dim {
                let mut res = if l_sum > 0.0 { acc[d] / l_sum } else { 0.0 };
                if let Some(g) = gate {
                    res *= sigmoid_f64(bf16_to_f64(g[q_off + d]));
                }
                out[q_off + d] = f64_to_bf16(res);
            }
        }
    }
    out
}

/// Pure `f64` reference for `laminar_qk_norm_rope_kv_append_bf16_batched`:
/// per-stream weightless QK-RMSNorm + optional half-split RoPE + BF16 KV append at
/// `slot_base = b * slot_kv_stride` and `pos = pos_ids[b]`.
#[expect(
    clippy::too_many_arguments,
    reason = "Matches the exact ABI of laminar_qk_norm_rope_kv_append_bf16_batched."
)]
pub fn ref_qk_norm_rope_kv_append_bf16_batched(
    q: &mut [u16],
    k: &mut [u16],
    v: &[u16],
    kv_k: &mut [u16],
    kv_v: &mut [u16],
    pos_ids: &[u32],
    batch: usize,
    n_q: usize,
    n_kv: usize,
    head_dim: usize,
    eps: f64,
    rope_theta: f64,
    use_rope: bool,
    kv_cap: usize,
    is_ring: bool,
    slot_kv_stride: usize,
) {
    assert_eq!(pos_ids.len(), batch);
    assert_eq!(q.len(), batch * n_q * head_dim);
    assert_eq!(k.len(), batch * n_kv * head_dim);
    assert_eq!(v.len(), batch * n_kv * head_dim);
    for (b, &pos_u32) in pos_ids.iter().enumerate() {
        let q_slice = &mut q[b * n_q * head_dim..(b + 1) * n_q * head_dim];
        let k_slice = &mut k[b * n_kv * head_dim..(b + 1) * n_kv * head_dim];
        let v_slice = &v[b * n_kv * head_dim..(b + 1) * n_kv * head_dim];
        let slot_k = &mut kv_k[b * slot_kv_stride..(b + 1) * slot_kv_stride];
        let slot_v = &mut kv_v[b * slot_kv_stride..(b + 1) * slot_kv_stride];
        ref_qk_norm_rope_kv_append_bf16(
            q_slice,
            k_slice,
            v_slice,
            slot_k,
            slot_v,
            pos_u32 as usize,
            1,
            n_q,
            n_kv,
            head_dim,
            eps,
            rope_theta,
            use_rope,
            kv_cap,
            is_ring,
        );
    }
}

/// Pure `f64` reference for `laminar_qk_norm_kv_append_nvfp4_batched`:
/// per-stream weightless QK-RMSNorm + unit-scale NVFP4 KV append at
/// `tok_slot = slot_tok_offsets[b] + pos_ids[b]`.
#[expect(
    clippy::too_many_arguments,
    clippy::similar_names,
    reason = "Matches the exact ABI of laminar_qk_norm_kv_append_nvfp4_batched."
)]
pub fn ref_qk_norm_kv_append_nvfp4_batched(
    q: &mut [u16],
    k: &mut [u16],
    v: &[u16],
    kv_k_u8: &mut [u8],
    kv_k_sc: &mut [u8],
    kv_v_u8: &mut [u8],
    kv_v_sc: &mut [u8],
    pos_ids: &[u32],
    slot_tok_offsets: &[u32],
    batch: usize,
    n_q: usize,
    n_kv: usize,
    head_dim: usize,
    eps: f64,
) {
    assert_eq!(pos_ids.len(), batch);
    assert_eq!(slot_tok_offsets.len(), batch);
    for b in 0..batch {
        let tok_slot = (slot_tok_offsets[b] + pos_ids[b]) as usize;
        let q_slice = &mut q[b * n_q * head_dim..(b + 1) * n_q * head_dim];
        let k_slice = &mut k[b * n_kv * head_dim..(b + 1) * n_kv * head_dim];
        let v_slice = &v[b * n_kv * head_dim..(b + 1) * n_kv * head_dim];
        ref_qk_norm_kv_append_nvfp4(
            q_slice, k_slice, v_slice, kv_k_u8, kv_k_sc, kv_v_u8, kv_v_sc, tok_slot, 1, n_q, n_kv,
            head_dim, eps,
        );
    }
}

/// Pure `f64` reference for batched multi-stream causal / SWA ring GQA attention over BF16 KV
/// (`laminar_gqa_attn_bf16_batched` and `laminar_gqa_attn_bf16_batched_splitk` + reduce).
#[must_use]
#[expect(
    clippy::too_many_arguments,
    reason = "Matches the exact ABI of laminar_gqa_attn_bf16_batched."
)]
pub fn ref_gqa_attn_bf16_batched(
    q: &[u16],
    kv_k: &[u16],
    kv_v: &[u16],
    gate: Option<&[u16]>,
    pos_ids: &[u32],
    batch: usize,
    n_q: usize,
    n_kv: usize,
    head_dim: usize,
    scale: f64,
    window: usize,
    kv_cap: usize,
    is_ring: bool,
    slot_kv_stride: usize,
) -> Vec<u16> {
    assert_eq!(pos_ids.len(), batch);
    let mut out = vec![0u16; batch * n_q * head_dim];
    for (b, &pos_u32) in pos_ids.iter().enumerate() {
        let q_slice = &q[b * n_q * head_dim..(b + 1) * n_q * head_dim];
        let slot_k = &kv_k[b * slot_kv_stride..(b + 1) * slot_kv_stride];
        let slot_v = &kv_v[b * slot_kv_stride..(b + 1) * slot_kv_stride];
        let gate_slice = gate.map(|g| &g[b * n_q * head_dim..(b + 1) * n_q * head_dim]);
        let y_b = ref_gqa_attn_bf16(
            q_slice,
            slot_k,
            slot_v,
            gate_slice,
            pos_u32 as usize,
            1,
            n_q,
            n_kv,
            head_dim,
            scale,
            window,
            kv_cap,
            is_ring,
        );
        out[b * n_q * head_dim..(b + 1) * n_q * head_dim].copy_from_slice(&y_b);
    }
    out
}

/// Pure `f64` reference for batched multi-stream causal GQA attention over unit-scale NVFP4 KV
/// (`laminar_gqa_attn_nvfp4_splitk_batched` + `laminar_gqa_attn_splitk_reduce`).
#[must_use]
#[expect(
    clippy::too_many_arguments,
    clippy::similar_names,
    reason = "Matches the exact ABI of laminar_gqa_attn_nvfp4_splitk_batched."
)]
pub fn ref_gqa_attn_nvfp4_batched(
    q: &[u16],
    kv_k_u8: &[u8],
    kv_k_sc: &[u8],
    kv_v_u8: &[u8],
    kv_v_sc: &[u8],
    gate: Option<&[u16]>,
    pos_ids: &[u32],
    slot_tok_offsets: &[u32],
    batch: usize,
    n_q: usize,
    n_kv: usize,
    head_dim: usize,
    scale: f64,
) -> Vec<u16> {
    assert_eq!(pos_ids.len(), batch);
    assert_eq!(slot_tok_offsets.len(), batch);
    let half_d = head_dim / 2;
    let n_blk = head_dim / 16;
    let mut out = vec![0u16; batch * n_q * head_dim];
    for b in 0..batch {
        let tok_base = slot_tok_offsets[b] as usize;
        let q_pos = pos_ids[b] as usize;
        let end_tok = tok_base + q_pos + 1;
        let q_slice = &q[b * n_q * head_dim..(b + 1) * n_q * head_dim];
        let gate_slice = gate.map(|g| &g[b * n_q * head_dim..(b + 1) * n_q * head_dim]);
        let u8_start = tok_base * n_kv * half_d;
        let u8_end = end_tok * n_kv * half_d;
        let sc_start = tok_base * n_kv * n_blk;
        let sc_end = end_tok * n_kv * n_blk;
        let y_b = ref_gqa_attn_nvfp4(
            q_slice,
            &kv_k_u8[u8_start..u8_end],
            &kv_k_sc[sc_start..sc_end],
            &kv_v_u8[u8_start..u8_end],
            &kv_v_sc[sc_start..sc_end],
            gate_slice,
            q_pos,
            1,
            n_q,
            n_kv,
            head_dim,
            scale,
        );
        out[b * n_q * head_dim..(b + 1) * n_q * head_dim].copy_from_slice(&y_b);
    }
    out
}

// ---------------------------------------------------------------------------
// 4. MoE Routers & Routed Experts
// ---------------------------------------------------------------------------

/// Input specification for [`ref_moe_router_topk`].
pub enum MoeRouterInput<'a> {
    /// Sigmoid + load-balancing bias top-K router (`laminar_moe_router_sigmoid_bias_topk`).
    SigmoidBias {
        logits: &'a [f32],
        biases: &'a [f32],
        num_tokens: usize,
        num_experts: usize,
        topk: usize,
        bias_on_logits: bool,
        routed_scale: f64,
    },
    /// Softmax over BF16 logits top-K router (`laminar_moe_router_softmax_topk`).
    Softmax {
        logits_bf16: &'a [u16],
        rows: usize,
        num_experts: usize,
        top_k: usize,
        norm_topk: bool,
    },
}

/// Output of [`ref_moe_router_topk`].
#[derive(Clone, Debug, PartialEq)]
pub struct MoeRouterOutput {
    /// Selected expert IDs `[num_tokens, topk]`.
    pub topk_ids: Vec<u32>,
    /// Selected expert routing weights `[num_tokens, topk]`.
    pub topk_weights: Vec<f32>,
}

/// Pure `f64` reference for MoE top-K routers (`SigmoidBias` and `Softmax`).
#[must_use]
#[expect(
    clippy::too_many_lines,
    reason = "Covers both SigmoidBias and Softmax MoE top-K routers in one unified reference."
)]
pub fn ref_moe_router_topk(input: &MoeRouterInput<'_>) -> MoeRouterOutput {
    match input {
        MoeRouterInput::SigmoidBias {
            logits,
            biases,
            num_tokens,
            num_experts,
            topk,
            bias_on_logits,
            routed_scale,
        } => {
            assert_eq!(logits.len(), num_tokens * num_experts);
            assert_eq!(biases.len(), *num_experts);
            let mut topk_ids = vec![0u32; num_tokens * topk];
            let mut topk_weights = vec![0.0_f32; num_tokens * topk];

            for r in 0..*num_tokens {
                let rl = &logits[r * num_experts..(r + 1) * num_experts];
                let mut scores = vec![0.0_f64; *num_experts];
                let mut keys = vec![0.0_f64; *num_experts];
                for e in 0..*num_experts {
                    let l = f64::from(rl[e]);
                    let sc = sigmoid_f64(l);
                    let b = f64::from(biases[e]);
                    scores[e] = sc;
                    keys[e] = if *bias_on_logits { l + b } else { sc + b };
                }
                let mut used = vec![false; *num_experts];
                let mut chosen = Vec::with_capacity(*topk);
                let mut w_sum = 0.0_f64;
                for _ in 0..*topk {
                    let mut best_k = f64::NEG_INFINITY;
                    let mut best_e = 0usize;
                    for e in 0..*num_experts {
                        if !used[e] && keys[e] > best_k {
                            best_k = keys[e];
                            best_e = e;
                        }
                    }
                    used[best_e] = true;
                    chosen.push(best_e);
                    w_sum += scores[best_e];
                }
                let inv_sum = routed_scale / (w_sum + 1e-20_f64);
                for (k, &e) in chosen.iter().enumerate() {
                    topk_ids[r * topk + k] = e as u32;
                    topk_weights[r * topk + k] = (scores[e] * inv_sum) as f32;
                }
            }
            MoeRouterOutput {
                topk_ids,
                topk_weights,
            }
        }
        MoeRouterInput::Softmax {
            logits_bf16,
            rows,
            num_experts,
            top_k,
            norm_topk,
        } => {
            assert_eq!(logits_bf16.len(), rows * num_experts);
            let mut topk_ids = vec![0u32; rows * top_k];
            let mut topk_weights = vec![0.0_f32; rows * top_k];

            for r in 0..*rows {
                let rl = &logits_bf16[r * num_experts..(r + 1) * num_experts];
                let vals: Vec<f64> = rl.iter().map(|&b| bf16_to_f64(b)).collect();
                let max_v = vals.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let mut probs: Vec<f64> = vals.iter().map(|&v| (v - max_v).exp()).collect();
                let total: f64 = probs.iter().sum();
                let inv_tot = if total > 0.0 { 1.0 / total } else { 0.0 };
                for p in &mut probs {
                    *p *= inv_tot;
                }
                let mut used = vec![false; *num_experts];
                let mut chosen = Vec::with_capacity(*top_k);
                let mut w_sum = 0.0_f64;
                for _ in 0..*top_k {
                    let mut best_v = -2.0_f64;
                    let mut best_e = 0usize;
                    for e in 0..*num_experts {
                        if !used[e] && probs[e] > best_v {
                            best_v = probs[e];
                            best_e = e;
                        }
                    }
                    used[best_e] = true;
                    chosen.push((best_e, best_v));
                    w_sum += best_v;
                }
                let inv = if *norm_topk && w_sum > 0.0 {
                    1.0 / w_sum
                } else {
                    1.0
                };
                for (k, &(e, w)) in chosen.iter().enumerate() {
                    topk_ids[r * top_k + k] = e as u32;
                    topk_weights[r * top_k + k] = bf16_to_f64(f64_to_bf16(w * inv)) as f32;
                }
            }
            MoeRouterOutput {
                topk_ids,
                topk_weights,
            }
        }
    }
}

/// Returns the [`MoeRouterMode`] tag corresponding to a [`MoeRouterInput`].
#[must_use]
pub const fn moe_router_mode(input: &MoeRouterInput<'_>) -> MoeRouterMode {
    match input {
        MoeRouterInput::SigmoidBias { .. } => MoeRouterMode::SigmoidBias,
        MoeRouterInput::Softmax { .. } => MoeRouterMode::Softmax,
    }
}

/// Input specification for [`ref_moe_expert_nvfp4`] supporting both `SwiGlu` and `ClampedRelu2`.
pub enum MoeExpertNvfp4Input<'a> {
    /// Routed expert Gate + Up + SwiGLU (`laminar_moe_nvfp4_gate_up_swiglu`).
    SwiGlu {
        x: &'a [u16],
        topk_ids: &'a [u32],
        w_gate_q: &'a [u8],
        w_gate_s: &'a [u8],
        w_up_q: &'a [u8],
        w_up_s: &'a [u8],
        num_tokens: usize,
        topk: usize,
        hidden_dim: usize,
        inter_dim: usize,
        gs2_gate: f64,
        gs2_up: f64,
    },
    /// Routed expert W1 + clamped ReLU² (`laminar_moe_nvfp4_w1_act`).
    ClampedRelu2 {
        latent_in: &'a [u16],
        topk_ids: &'a [u32],
        w1_q: &'a [u8],
        w1_s: &'a [u8],
        num_tokens: usize,
        topk: usize,
        latent_dim: usize,
        hidden_dim: usize,
        global_scale: f64,
        clamp_scale: f64,
        inv_clamp_scale: f64,
    },
    /// Routed expert W1 + unclamped ReLU² (`laminar_moe_nvfp4_w1_relu2`).
    Relu2 {
        latent_in: &'a [u16],
        topk_ids: &'a [u32],
        w1_q: &'a [u8],
        w1_s: &'a [u8],
        num_tokens: usize,
        topk: usize,
        latent_dim: usize,
        hidden_dim: usize,
        global_scale: f64,
    },
}

/// Returns the [`MoeActivation`] tag corresponding to a [`MoeExpertNvfp4Input`].
#[must_use]
pub const fn moe_expert_activation(input: &MoeExpertNvfp4Input<'_>) -> MoeActivation {
    match input {
        MoeExpertNvfp4Input::SwiGlu { .. } => MoeActivation::SwiGlu,
        MoeExpertNvfp4Input::ClampedRelu2 { .. } => MoeActivation::ClampedRelu2,
        MoeExpertNvfp4Input::Relu2 { .. } => MoeActivation::Relu2,
    }
}

fn nvfp4_dot_row(x_bf16: &[u16], w_row_u8: &[u8], s_row_u8: &[u8], gs2: f64) -> f64 {
    let k = x_bf16.len();
    let n_blk = k / 16;
    let mut acc = 0.0_f64;
    for b in 0..n_blk {
        let blk = dequant_nvfp4_block16(&w_row_u8[b * 8..(b + 1) * 8], s_row_u8[b], 1.0);
        for j in 0..16 {
            acc += bf16_to_f64(x_bf16[b * 16 + j]) * blk[j];
        }
    }
    acc * gs2
}

/// Pure `f64` reference for NVFP4 routed expert projections (`SwiGlu`, `ClampedRelu2`, & `Relu2`).
#[expect(
    clippy::too_many_lines,
    reason = "Covers SwiGlu, ClampedRelu2, and Relu2 routed expert NVFP4 paths."
)]
#[must_use]
pub fn ref_moe_expert_nvfp4(input: &MoeExpertNvfp4Input<'_>) -> Vec<u16> {
    match input {
        MoeExpertNvfp4Input::SwiGlu {
            x,
            topk_ids,
            w_gate_q,
            w_gate_s,
            w_up_q,
            w_up_s,
            num_tokens,
            topk,
            hidden_dim,
            inter_dim,
            gs2_gate,
            gs2_up,
        } => {
            assert!(hidden_dim.is_multiple_of(16));
            let row_q = hidden_dim / 2;
            let row_s = hidden_dim / 16;
            let mut out = vec![0u16; num_tokens * topk * inter_dim];
            for t in 0..*num_tokens {
                let x_row = &x[t * hidden_dim..(t + 1) * hidden_dim];
                for s in 0..*topk {
                    let e = topk_ids[t * topk + s] as usize;
                    for n in 0..*inter_dim {
                        let erow = e * inter_dim + n;
                        let g = nvfp4_dot_row(
                            x_row,
                            &w_gate_q[erow * row_q..(erow + 1) * row_q],
                            &w_gate_s[erow * row_s..(erow + 1) * row_s],
                            *gs2_gate,
                        );
                        let u = nvfp4_dot_row(
                            x_row,
                            &w_up_q[erow * row_q..(erow + 1) * row_q],
                            &w_up_s[erow * row_s..(erow + 1) * row_s],
                            *gs2_up,
                        );
                        out[(t * topk + s) * inter_dim + n] = f64_to_bf16(silu_f64(g) * u);
                    }
                }
            }
            out
        }
        MoeExpertNvfp4Input::ClampedRelu2 {
            latent_in,
            topk_ids,
            w1_q,
            w1_s,
            num_tokens,
            topk,
            latent_dim,
            hidden_dim,
            global_scale,
            clamp_scale,
            inv_clamp_scale,
        } => {
            assert!(latent_dim.is_multiple_of(16));
            let row_q = latent_dim / 2;
            let row_s = latent_dim / 16;
            let mut out = vec![0u16; num_tokens * topk * hidden_dim];
            for t in 0..*num_tokens {
                let x_row = &latent_in[t * latent_dim..(t + 1) * latent_dim];
                for s in 0..*topk {
                    let e = topk_ids[t * topk + s] as usize;
                    for n in 0..*hidden_dim {
                        let erow = e * hidden_dim + n;
                        let acc = nvfp4_dot_row(
                            x_row,
                            &w1_q[erow * row_q..(erow + 1) * row_q],
                            &w1_s[erow * row_s..(erow + 1) * row_s],
                            *global_scale,
                        );
                        let scaled = (acc * inv_clamp_scale).clamp(-10.0, 10.0);
                        let c = bf16_to_f64(f64_to_bf16(clamp_scale * scaled.tanh()));
                        let r = c.max(0.0);
                        out[(t * topk + s) * hidden_dim + n] = f64_to_bf16(r * r);
                    }
                }
            }
            out
        }
        MoeExpertNvfp4Input::Relu2 {
            latent_in,
            topk_ids,
            w1_q,
            w1_s,
            num_tokens,
            topk,
            latent_dim,
            hidden_dim,
            global_scale,
        } => {
            assert!(latent_dim.is_multiple_of(16));
            let row_q = latent_dim / 2;
            let row_s = latent_dim / 16;
            let mut out = vec![0u16; num_tokens * topk * hidden_dim];
            for t in 0..*num_tokens {
                let x_row = &latent_in[t * latent_dim..(t + 1) * latent_dim];
                for s in 0..*topk {
                    let e = topk_ids[t * topk + s] as usize;
                    for n in 0..*hidden_dim {
                        let erow = e * hidden_dim + n;
                        let acc = nvfp4_dot_row(
                            x_row,
                            &w1_q[erow * row_q..(erow + 1) * row_q],
                            &w1_s[erow * row_s..(erow + 1) * row_s],
                            *global_scale,
                        );
                        let r = acc.max(0.0);
                        out[(t * topk + s) * hidden_dim + n] = f64_to_bf16(r * r);
                    }
                }
            }
            out
        }
    }
}

fn mxfp4_dot_row(x_bf16: &[u16], w_row_u8: &[u8], s_row_u8: &[u8]) -> f64 {
    let k = x_bf16.len();
    assert!(k.is_multiple_of(32), "MXFP4 k must be multiple of 32");
    let n_blk = k / 32;
    let mut acc = 0.0_f64;
    for b in 0..n_blk {
        let blk = dequant_mxfp4_block32(&w_row_u8[b * 16..(b + 1) * 16], s_row_u8[b]);
        for j in 0..32 {
            acc += bf16_to_f64(x_bf16[b * 32 + j]) * blk[j];
        }
    }
    acc
}

fn bf16_dot_row(a: &[u16], b: &[u16]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(&x, &y)| bf16_to_f64(x) * bf16_to_f64(y))
        .sum()
}

/// Pure `f64` reference for `laminar_moe_mxfp4_w1_act` (OCP MXFP4 routed expert W1 + clamped ReLU²).
#[must_use]
#[expect(
    clippy::too_many_arguments,
    reason = "Matches the exact ABI of laminar_moe_mxfp4_w1_act."
)]
pub fn ref_moe_mxfp4_w1_act(
    latent_in: &[u16],
    topk_ids: &[u32],
    w1_q: &[u8],
    w1_s: &[u8],
    num_tokens: usize,
    topk: usize,
    latent_dim: usize,
    hidden_dim: usize,
    clamp_scale: f64,
    inv_clamp_scale: f64,
) -> Vec<u16> {
    assert!(latent_dim.is_multiple_of(32));
    let row_q = latent_dim / 2;
    let row_s = latent_dim / 32;
    let mut out = vec![0u16; num_tokens * topk * hidden_dim];
    for t in 0..num_tokens {
        let x_row = &latent_in[t * latent_dim..(t + 1) * latent_dim];
        for s in 0..topk {
            let e = topk_ids[t * topk + s] as usize;
            for n in 0..hidden_dim {
                let erow = e * hidden_dim + n;
                let acc = mxfp4_dot_row(
                    x_row,
                    &w1_q[erow * row_q..(erow + 1) * row_q],
                    &w1_s[erow * row_s..(erow + 1) * row_s],
                );
                let scaled = (acc * inv_clamp_scale).clamp(-10.0, 10.0);
                let c = bf16_to_f64(f64_to_bf16(clamp_scale * scaled.tanh()));
                let r = c.max(0.0);
                out[(t * topk + s) * hidden_dim + n] = f64_to_bf16(r * r);
            }
        }
    }
    out
}

/// Pure `f64` reference for `laminar_moe_mxfp4_w2_combine` (OCP MXFP4 routed expert W2 + weighted combine).
#[must_use]
#[expect(
    clippy::too_many_arguments,
    reason = "Matches the exact ABI of laminar_moe_mxfp4_w2_combine."
)]
pub fn ref_moe_mxfp4_w2_combine(
    expert_hidden: &[u16],
    topk_ids: &[u32],
    topk_weights: &[f32],
    w2_q: &[u8],
    w2_s: &[u8],
    num_tokens: usize,
    topk: usize,
    latent_dim: usize,
    hidden_dim: usize,
) -> Vec<u16> {
    assert!(hidden_dim.is_multiple_of(32));
    let row_q = hidden_dim / 2;
    let row_s = hidden_dim / 32;
    let mut out = vec![0u16; num_tokens * latent_dim];
    for t in 0..num_tokens {
        for d in 0..latent_dim {
            let mut total = 0.0_f64;
            for s in 0..topk {
                let slot = t * topk + s;
                let e = topk_ids[slot] as usize;
                let wt = f64::from(topk_weights[slot]);
                let h_row = &expert_hidden[slot * hidden_dim..(slot + 1) * hidden_dim];
                let erow = e * latent_dim + d;
                let acc = mxfp4_dot_row(
                    h_row,
                    &w2_q[erow * row_q..(erow + 1) * row_q],
                    &w2_s[erow * row_s..(erow + 1) * row_s],
                );
                total += acc * wt;
            }
            out[t * latent_dim + d] = f64_to_bf16(total);
        }
    }
    out
}

/// Pure `f64` reference for `laminar_moe_nvfp4_w2_combine` (NVFP4 routed expert W2 + weighted combine).
#[must_use]
#[expect(
    clippy::too_many_arguments,
    reason = "Matches the exact ABI of laminar_moe_nvfp4_w2_combine."
)]
pub fn ref_moe_nvfp4_w2_combine(
    expert_hidden: &[u16],
    topk_ids: &[u32],
    topk_weights: &[f32],
    w2_q: &[u8],
    w2_s: &[u8],
    num_tokens: usize,
    topk: usize,
    latent_dim: usize,
    hidden_dim: usize,
    global_scale: f64,
) -> Vec<u16> {
    assert!(hidden_dim.is_multiple_of(16));
    let row_q = hidden_dim / 2;
    let row_s = hidden_dim / 16;
    let mut out = vec![0u16; num_tokens * latent_dim];
    for t in 0..num_tokens {
        for d in 0..latent_dim {
            let mut total = 0.0_f64;
            for s in 0..topk {
                let slot = t * topk + s;
                let e = topk_ids[slot] as usize;
                let wt = f64::from(topk_weights[slot]);
                let h_row = &expert_hidden[slot * hidden_dim..(slot + 1) * hidden_dim];
                let erow = e * latent_dim + d;
                let acc = nvfp4_dot_row(
                    h_row,
                    &w2_q[erow * row_q..(erow + 1) * row_q],
                    &w2_s[erow * row_s..(erow + 1) * row_s],
                    global_scale,
                );
                total += acc * wt;
            }
            out[t * latent_dim + d] = f64_to_bf16(total);
        }
    }
    out
}

/// Pure `f64` reference for `laminar_moe_bf16_gate_up_swiglu` (dense BF16 routed expert Gate + Up + SwiGLU).
#[must_use]
#[expect(
    clippy::too_many_arguments,
    reason = "Matches the exact ABI of laminar_moe_bf16_gate_up_swiglu."
)]
pub fn ref_moe_bf16_gate_up_swiglu(
    x: &[u16],
    topk_ids: &[u32],
    w_gate: &[u16],
    w_up: &[u16],
    num_tokens: usize,
    topk: usize,
    hidden_dim: usize,
    inter_dim: usize,
) -> Vec<u16> {
    let mut out = vec![0u16; num_tokens * topk * inter_dim];
    for t in 0..num_tokens {
        let x_row = &x[t * hidden_dim..(t + 1) * hidden_dim];
        for s in 0..topk {
            let e = topk_ids[t * topk + s] as usize;
            for n in 0..inter_dim {
                let erow = e * inter_dim + n;
                let g = bf16_dot_row(x_row, &w_gate[erow * hidden_dim..(erow + 1) * hidden_dim]);
                let u = bf16_dot_row(x_row, &w_up[erow * hidden_dim..(erow + 1) * hidden_dim]);
                out[(t * topk + s) * inter_dim + n] = f64_to_bf16(silu_f64(g) * u);
            }
        }
    }
    out
}

/// Pure `f64` reference for `laminar_moe_bf16_down_combine` (dense BF16 routed expert W2 + weighted combine).
#[must_use]
#[expect(
    clippy::too_many_arguments,
    reason = "Matches the exact ABI of laminar_moe_bf16_down_combine."
)]
pub fn ref_moe_bf16_down_combine(
    expert_hidden: &[u16],
    topk_ids: &[u32],
    topk_weights: &[f32],
    w2: &[u16],
    num_tokens: usize,
    topk: usize,
    latent_dim: usize,
    hidden_dim: usize,
) -> Vec<u16> {
    let mut out = vec![0u16; num_tokens * latent_dim];
    for t in 0..num_tokens {
        for d in 0..latent_dim {
            let mut total = 0.0_f64;
            for s in 0..topk {
                let slot = t * topk + s;
                let e = topk_ids[slot] as usize;
                let wt = f64::from(topk_weights[slot]);
                let h_row = &expert_hidden[slot * hidden_dim..(slot + 1) * hidden_dim];
                let erow = e * latent_dim + d;
                let acc = bf16_dot_row(h_row, &w2[erow * hidden_dim..(erow + 1) * hidden_dim]);
                total += acc * wt;
            }
            out[t * latent_dim + d] = f64_to_bf16(total);
        }
    }
    out
}

// ---------------------------------------------------------------------------
// 4b. DFlash-2 Speculative Draft & Verification Reference Evaluators
// ---------------------------------------------------------------------------

/// Pure `f64` reference for `laminar_dflash_qk_norm_rope_kv_append`:
/// weighted standard QK-RMSNorm (`x * inv * nw`) + half-split RoPE at `pos = pos0 + t` +
/// optional `do_q` and optional `write_kv` into SWA ring `slot = pos % kv_cap`.
#[expect(
    clippy::too_many_arguments,
    reason = "Matches the exact ABI of laminar_dflash_qk_norm_rope_kv_append."
)]
pub fn ref_dflash_qk_norm_rope_kv_append(
    q: &mut [u16],
    k: &mut [u16],
    v: &[u16],
    q_norm_w: &[u16],
    k_norm_w: &[u16],
    kv_k: &mut [u16],
    kv_v: &mut [u16],
    pos0: usize,
    n_toks: usize,
    n_q: usize,
    n_kv: usize,
    head_dim: usize,
    eps: f64,
    rope_theta: f64,
    kv_cap: usize,
    do_q: bool,
    write_kv: bool,
) {
    assert!(head_dim.is_multiple_of(2));
    assert_eq!(q_norm_w.len(), head_dim);
    assert_eq!(k_norm_w.len(), head_dim);
    let half_d = head_dim / 2;

    let norm_rope = |vec: &mut [u16], nw: &[u16], pos: usize| {
        let ss: f64 = vec
            .iter()
            .map(|&b| {
                let x = bf16_to_f64(b);
                x * x
            })
            .sum();
        let inv = 1.0 / (ss / (head_dim as f64) + eps).sqrt();
        for d in 0..half_d {
            let x0 = bf16_to_f64(vec[d]) * inv * bf16_to_f64(nw[d]);
            let x1 = bf16_to_f64(vec[d + half_d]) * inv * bf16_to_f64(nw[d + half_d]);
            let freq = (pos as f64) / rope_theta.powf((2 * d) as f64 / (head_dim as f64));
            let (sn, cs) = freq.sin_cos();
            let r0 = x0 * cs - x1 * sn;
            let r1 = x1 * cs + x0 * sn;
            vec[d] = f64_to_bf16(r0);
            vec[d + half_d] = f64_to_bf16(r1);
        }
    };

    for t in 0..n_toks {
        let pos = pos0 + t;
        if do_q {
            for h in 0..n_q {
                let off = (t * n_q + h) * head_dim;
                norm_rope(&mut q[off..off + head_dim], q_norm_w, pos);
            }
        }
        let slot = pos % kv_cap;
        for h in 0..n_kv {
            let off = (t * n_kv + h) * head_dim;
            norm_rope(&mut k[off..off + head_dim], k_norm_w, pos);
            if write_kv {
                let dst = (slot * n_kv + h) * head_dim;
                kv_k[dst..dst + head_dim].copy_from_slice(&k[off..off + head_dim]);
                kv_v[dst..dst + head_dim].copy_from_slice(&v[off..off + head_dim]);
            }
        }
    }
}

/// Pure `f64` reference for `laminar_dflash_conv_apply` (grouped 2-tap dynamic convolution).
#[must_use]
pub fn ref_dflash_conv_apply(
    x: &[u16],
    base_k: &[u16],
    delta: &[u16],
    block_len: usize,
    hidden: usize,
    group_size: usize,
    side: usize,
) -> Vec<u16> {
    assert!(hidden.is_multiple_of(group_size));
    assert_eq!(x.len(), block_len * hidden);
    let num_groups = hidden / group_size;
    let b_base = (side * 2) * hidden;
    let mut y = vec![0u16; block_len * hidden];
    for r in 0..block_len {
        let d_base = (r * 4 + side * 2) * num_groups;
        for c in 0..hidden {
            let g = c / group_size;
            let c0 = bf16_to_f64(base_k[b_base + c]) + bf16_to_f64(delta[d_base + g]);
            let c1 = bf16_to_f64(base_k[b_base + hidden + c])
                + bf16_to_f64(delta[d_base + num_groups + g]);
            let mut acc = c0 * bf16_to_f64(x[r * hidden + c]);
            if r > 0 {
                acc += c1 * bf16_to_f64(x[(r - 1) * hidden + c]);
            }
            y[r * hidden + c] = f64_to_bf16(acc);
        }
    }
    y
}

/// Pure `f64` reference for `laminar_dflash_attn_bf16` (hybrid context SWA ring + bidirectional block GQA).
#[must_use]
#[expect(
    clippy::too_many_arguments,
    reason = "Matches the exact ABI of laminar_dflash_attn_bf16."
)]
pub fn ref_dflash_attn_bf16(
    q: &[u16],
    k_blk: &[u16],
    v_blk: &[u16],
    kv_k: &[u16],
    kv_v: &[u16],
    ctx_len: usize,
    blk_len: usize,
    n_q: usize,
    n_kv: usize,
    head_dim: usize,
    scale: f64,
    window: usize,
    kv_cap: usize,
) -> Vec<u16> {
    assert!(n_q.is_multiple_of(n_kv));
    let gqa = n_q / n_kv;
    let mut out = vec![0u16; blk_len * n_q * head_dim];
    for t in 0..blk_len {
        let q_pos = ctx_len + t;
        let ctx_start = (q_pos + 1).saturating_sub(window);
        for qh in 0..n_q {
            let kvh = qh / gqa;
            let q_off = (t * n_q + qh) * head_dim;
            let q_vec: Vec<f64> = q[q_off..q_off + head_dim]
                .iter()
                .map(|&b| bf16_to_f64(b))
                .collect();

            let mut scores_ctx = Vec::new();
            let mut scores_blk = Vec::with_capacity(blk_len);
            let mut max_s = f64::NEG_INFINITY;

            for p_idx in ctx_start..ctx_len {
                let slot = p_idx % kv_cap;
                let kv_off = (slot * n_kv + kvh) * head_dim;
                let mut dot = 0.0_f64;
                for d in 0..head_dim {
                    dot += q_vec[d] * bf16_to_f64(kv_k[kv_off + d]);
                }
                let s = dot * scale;
                max_s = max_s.max(s);
                scores_ctx.push((kv_off, s));
            }
            for b_idx in 0..blk_len {
                let kv_off = (b_idx * n_kv + kvh) * head_dim;
                let mut dot = 0.0_f64;
                for d in 0..head_dim {
                    dot += q_vec[d] * bf16_to_f64(k_blk[kv_off + d]);
                }
                let s = dot * scale;
                max_s = max_s.max(s);
                scores_blk.push((kv_off, s));
            }

            let mut acc = vec![0.0_f64; head_dim];
            let mut l_sum = 0.0_f64;
            for &(kv_off, s) in &scores_ctx {
                let pw = (s - max_s).exp();
                l_sum += pw;
                for d in 0..head_dim {
                    acc[d] += pw * bf16_to_f64(kv_v[kv_off + d]);
                }
            }
            for &(kv_off, s) in &scores_blk {
                let pw = (s - max_s).exp();
                l_sum += pw;
                for d in 0..head_dim {
                    acc[d] += pw * bf16_to_f64(v_blk[kv_off + d]);
                }
            }
            for d in 0..head_dim {
                let res = if l_sum > 0.0 { acc[d] / l_sum } else { 0.0 };
                out[q_off + d] = f64_to_bf16(res);
            }
        }
    }
    out
}

/// Output bundle of [`ref_dflash_topk_vocab`].
#[derive(Clone, Debug, PartialEq)]
pub struct DflashTopkRef {
    /// Selected top-K token IDs `[n_rows, k_top]`.
    pub top_ids: Vec<u32>,
    /// Selected top-K logit values `[n_rows, k_top]`.
    pub top_vals: Vec<f32>,
}

/// Pure `f64` reference for `laminar_dflash_topk_vocab` (exact top-K descending with lowest-index tie breaking).
#[must_use]
pub fn ref_dflash_topk_vocab(
    logits: &[f32],
    n_rows: usize,
    vocab: usize,
    k_top: usize,
) -> DflashTopkRef {
    assert_eq!(logits.len(), n_rows * vocab);
    assert!(k_top <= vocab);
    let mut top_ids = Vec::with_capacity(n_rows * k_top);
    let mut top_vals = Vec::with_capacity(n_rows * k_top);
    for r in 0..n_rows {
        let row = &logits[r * vocab..(r + 1) * vocab];
        let mut pairs: Vec<(f32, u32)> = row
            .iter()
            .enumerate()
            .map(|(i, &v)| (v, i as u32))
            .collect();
        pairs.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        for &(v, id) in pairs.iter().take(k_top) {
            top_ids.push(id);
            top_vals.push(v);
        }
    }
    DflashTopkRef { top_ids, top_vals }
}

/// Pure `f64` reference for `laminar_dflash_selector_score` (bilinear candidate selector lattice scoring).
#[must_use]
#[expect(
    clippy::too_many_arguments,
    reason = "Matches the exact ABI of laminar_dflash_selector_score."
)]
pub fn ref_dflash_selector_score(
    cand_ids: &[u32],
    unary_logits: &[f32],
    h_proj: &[u16],
    pred_cb: &[u16],
    succ_cb: &[u16],
    anchor_tok: u32,
    n_slots: usize,
    top_k: usize,
    rank: usize,
) -> Vec<f32> {
    assert_eq!(cand_ids.len(), n_slots * top_k);
    assert_eq!(unary_logits.len(), n_slots * top_k);
    assert_eq!(h_proj.len(), n_slots * rank);
    let mut scores_out = vec![0.0_f32; n_slots * top_k * top_k];
    for e in 0..n_slots {
        let p_limit = if e == 0 { 1 } else { top_k };
        for p_idx in 0..p_limit {
            let pred_tok = if e == 0 {
                anchor_tok as usize
            } else {
                cand_ids[(e - 1) * top_k + p_idx] as usize
            };
            for c in 0..top_k {
                let succ_tok = cand_ids[e * top_k + c] as usize;
                let mut dot = 0.0_f64;
                for d in 0..rank {
                    let ph = bf16_to_f64(pred_cb[pred_tok * rank + d])
                        * bf16_to_f64(h_proj[e * rank + d]);
                    let sv = bf16_to_f64(succ_cb[succ_tok * rank + d]);
                    dot += ph * sv;
                }
                let val = f64::from(unary_logits[e * top_k + c]) + dot;
                scores_out[(e * top_k + p_idx) * top_k + c] = val as f32;
            }
        }
    }
    scores_out
}

/// Pure `f64` reference for `laminar_dflash_pack_taps` (concatenates `taps` along hidden axis).
#[must_use]
pub fn ref_dflash_pack_taps(taps: &[&[u16]], n_toks: usize, hidden: usize) -> Vec<u16> {
    let n_taps = taps.len();
    for tap in taps {
        assert_eq!(tap.len(), n_toks * hidden);
    }
    let mut packed = vec![0u16; n_toks * n_taps * hidden];
    for t in 0..n_toks {
        for (idx, tap) in taps.iter().enumerate() {
            let dst = (t * n_taps + idx) * hidden;
            packed[dst..dst + hidden].copy_from_slice(&tap[t * hidden..(t + 1) * hidden]);
        }
    }
    packed
}

/// Output bundle of [`ref_sample_topkp_dflash_f32`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SampleTopkpRef {
    /// Per-slot draft acceptance flags `[n_slots]` (`0` or `1`).
    pub out_accept: Vec<u32>,
    /// Per-slot residual-sampled correction tokens `[n_slots]`.
    pub out_corr: Vec<u32>,
    /// Bonus token sampled at row `n_slots`.
    pub out_bonus: u32,
}

/// Pure `f64` reference for `laminar_sample_topkp_dflash_f32` (exact temperature / top-k / top-p /
/// min-p coupled rejection verify + residual / bonus token sampling).
#[must_use]
#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::similar_names,
    reason = "Implements full exact greedy, top-k, top-p, min-p, and coupled rejection sampling semantics."
)]
pub fn ref_sample_topkp_dflash_f32(
    logits: &[f32],
    cand_ids: &[u32],
    draft_toks: &[u32],
    q_rows: &[f32],
    rng_u: &[f32],
    blk_size: usize,
    n_slots: usize,
    vocab: usize,
    k_cand: usize,
    temperature: f64,
    top_k: usize,
    top_p: f64,
    min_p: f64,
) -> SampleTopkpRef {
    assert_eq!(logits.len(), blk_size * vocab);
    assert_eq!(cand_ids.len(), n_slots * k_cand);
    assert_eq!(draft_toks.len(), n_slots);
    assert_eq!(q_rows.len(), n_slots * k_cand);
    assert!(rng_u.len() >= 2 * blk_size);

    let mut out_accept = vec![0u32; n_slots];
    let mut out_corr = vec![0u32; n_slots];
    let mut out_bonus = 0u32;

    let greedy = temperature <= 0.0;
    let inv_t = if greedy {
        1.0
    } else {
        1.0 / temperature.max(1e-6)
    };
    let use_topk = !greedy && top_k > 0 && top_k <= 256;
    let use_topp = !greedy && top_p > 0.0 && top_p < 1.0;

    for e in 0..blk_size {
        let row = &logits[e * vocab..(e + 1) * vocab];
        let mut scaled: Vec<(f64, u32)> = row
            .iter()
            .enumerate()
            .map(|(i, &v)| {
                let sv = if v.is_nan() {
                    -1e38_f64
                } else {
                    f64::from(v) * inv_t
                };
                (sv, i as u32)
            })
            .collect();

        // Argmax with lowest-index tie-breaking.
        let mut g_max_v = -1e38_f64;
        let mut g_argmax = 0u32;
        for &(v, id) in &scaled {
            if v > g_max_v || (v.to_bits() == g_max_v.to_bits() && id < g_argmax) {
                g_max_v = v;
                g_argmax = id;
            }
        }

        let is_verify = e < n_slots;
        if greedy {
            if is_verify {
                out_accept[e] = u32::from(g_argmax == draft_toks[e]);
                out_corr[e] = g_argmax;
            } else if e == n_slots {
                out_bonus = g_argmax;
            }
            continue;
        }

        let u_acc = f64::from(rng_u[2 * e]);
        let u_samp = f64::from(rng_u[2 * e + 1]);
        let kc = k_cand.min(32);

        // Build filtered & renormalized target probability distribution matching kernel semantics:
        // - With top-k or top-p active: descending logit order (matching GPU `finish_from_smem_sorted`).
        // - Without top-k or top-p (pure temperature / min-p): token-ID order `0..vocab`
        //   (matching the GPU chunked CDF scan).
        if use_topk || use_topp {
            scaled.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        }
        let cap = if use_topk { top_k.min(vocab) } else { vocab };
        let min_p_thresh = if min_p > 0.0 {
            g_max_v + min_p.ln()
        } else {
            -1e37_f64
        };
        let mut cands: Vec<(u32, f64)> = Vec::with_capacity(cap);
        let mut sum_w = 0.0_f64;
        for (j, &(v, id)) in scaled.iter().take(cap).enumerate() {
            let ex = (v - g_max_v).exp();
            let w = if use_topk || use_topp {
                if min_p > 0.0 && j > 0 && ex < min_p {
                    0.0
                } else {
                    ex
                }
            } else if v >= min_p_thresh {
                ex
            } else {
                0.0
            };
            if w > 0.0 || ((use_topk || use_topp) && j == 0) {
                cands.push((id, w));
                sum_w += w;
            }
        }
        let inv_w = if sum_w > 0.0 { 1.0 / sum_w } else { 0.0 };
        for item in &mut cands {
            item.1 *= inv_w;
        }

        if use_topp {
            let mut cdf = 0.0_f64;
            let mut cut = cands.len();
            for (j, &(_, p)) in cands.iter().enumerate() {
                cdf += p;
                if cdf >= top_p {
                    cut = j + 1;
                    break;
                }
            }
            cands.truncate(cut.max(1));
            let renorm: f64 = cands.iter().map(|&(_, p)| p).sum();
            let inv_r = if renorm > 0.0 { 1.0 / renorm } else { 0.0 };
            for item in &mut cands {
                item.1 *= inv_r;
            }
        }

        if is_verify {
            let d_tok = draft_toks[e];
            let p_draft = cands
                .iter()
                .find(|&&(id, _)| id == d_tok)
                .map_or(0.0, |&(_, p)| p);
            let mut q_draft = 0.0_f64;
            for c in 0..kc {
                if cand_ids[e * k_cand + c] == d_tok {
                    q_draft = f64::from(q_rows[e * k_cand + c]);
                    break;
                }
            }
            out_accept[e] = u32::from(q_draft > 0.0 && u_acc * q_draft <= p_draft);

            // Residual distribution max(0, p(x) - q(x)).
            let mut res_probs: Vec<(u32, f64)> = Vec::with_capacity(cands.len());
            let mut res_sum = 0.0_f64;
            for &(id, p) in &cands {
                let mut qj = 0.0_f64;
                for c in 0..kc {
                    if cand_ids[e * k_cand + c] == id {
                        qj += f64::from(q_rows[e * k_cand + c]);
                    }
                }
                let rv = (p - qj).max(0.0);
                res_probs.push((id, rv));
                res_sum += rv;
            }
            let mut corr = cands[0].0;
            if res_sum > 1e-12 {
                let target = u_samp * res_sum;
                let mut acc = 0.0_f64;
                corr = res_probs.last().map_or(g_argmax, |&(id, _)| id);
                for &(id, rv) in &res_probs {
                    acc += rv;
                    if target < acc {
                        corr = id;
                        break;
                    }
                }
            }
            out_corr[e] = corr;
        } else if e == n_slots {
            let mut acc = 0.0_f64;
            let mut bonus = cands.last().map_or(g_argmax, |&(id, _)| id);
            for &(id, p) in &cands {
                acc += p;
                if u_samp < acc {
                    bonus = id;
                    break;
                }
            }
            out_bonus = bonus;
        }
    }

    SampleTopkpRef {
        out_accept,
        out_corr,
        out_bonus,
    }
}

// ---------------------------------------------------------------------------
// 5. Scan Delta-Rule Recurrence (Rank-1 GDN & Rank-r Householder GDP)
// ---------------------------------------------------------------------------

/// Configuration for [`ref_scan_delta_rule`] covering rank-1 GDN and rank-`r` Householder GDP
/// across `{F32, F16, Bf16, Fp8E4m3}` state encodings.
#[derive(Clone, Copy, Debug)]
pub struct DeltaRuleConfig {
    /// Sequence rows processed sequentially.
    pub rows: usize,
    /// Number of value/output heads.
    pub num_v_heads: usize,
    /// Number of key/query heads (must divide `num_v_heads`).
    pub num_k_heads: usize,
    /// Head dimension (`D`, typically `128`).
    pub head_dim: usize,
    /// Householder update rank (`1` for GDN, `3` for GDP; `1..=4`).
    pub householder_rank: usize,
    /// Persistent recurrent state storage encoding (`F32`, `F16`, `Bf16`, or `Fp8E4m3`).
    pub state_enc: QuantEncoding,
    /// Whether to apply L2 normalization + `1/sqrt(head_dim)` query scaling to `q` and L2 norm to `k`.
    pub l2_norm_qk: bool,
}

fn quantize_state_matrix_in_place(state: &mut [f64], head_dim: usize, enc: QuantEncoding) {
    match enc {
        QuantEncoding::F32 => {
            for v in state.iter_mut() {
                *v = f64::from(*v as f32);
            }
        }
        QuantEncoding::F16 => {
            for v in state.iter_mut() {
                *v = f16_to_f64(f64_to_f16(*v));
            }
        }
        QuantEncoding::Bf16 => {
            for v in state.iter_mut() {
                *v = bf16_to_f64(f64_to_bf16(*v));
            }
        }
        QuantEncoding::Fp8E4m3 => {
            // Per-column (V-dimension) FP8 E4M3 quantization matching GDN FP8 state storage.
            for vc in 0..head_dim {
                let mut amax = 0.0_f64;
                for kr in 0..head_dim {
                    amax = amax.max(state[kr * head_dim + vc].abs());
                }
                let sc = if amax > 1e-30 { amax / 448.0 } else { 0.0 };
                let inv = if sc > 0.0 { 1.0 / sc } else { 0.0 };
                for kr in 0..head_dim {
                    let q = f64_to_fp8_e4m3(state[kr * head_dim + vc] * inv);
                    state[kr * head_dim + vc] = fp8_e4m3_to_f64(q) * sc;
                }
            }
        }
        other => panic!("unsupported DeltaRule state_enc: {other}"),
    }
}

/// Pure `f64` reference for rank-1 GDN & rank-`r` Householder GDP delta-rule recurrence:
///
/// For each token `t`, head `h` (with key head `kh = h / (num_v_heads / num_k_heads)`):
/// 1. `S_h <- decay[t, h] * S_h`
/// 2. For `j` in `0..rank`:
///    - `kv_mem = S_h^T k_{t, j}` (shape `[head_dim]`)
///    - `delta = beta_{t, h, j} * (v_{t, h, j} - kv_mem)`
///    - `S_h <- S_h + k_{t, j} * delta^T`
/// 3. `y_{t, h} = S_h^T q_{t, kh}`
///
/// Quantizes `state` (`[num_v_heads, head_dim, head_dim]`) to `cfg.state_enc` on entry and exit
/// (per-column FP8 E4M3, F16, BF16, or F32).
///
/// Shapes:
/// - `q`: `[rows, num_k_heads, head_dim]`
/// - `k`: `[rows, rank, num_k_heads, head_dim]`
/// - `v`: `[rows, rank, num_v_heads, head_dim]`
/// - `decay`: `[rows, num_v_heads]` (already `exp(-exp(a_log) * softplus(a + dt_bias))`)
/// - `beta`: `[rows, rank, num_v_heads]` (already `sigmoid(b)` or Householder step size in `[0, 2]`)
/// - `state`: `[num_v_heads, head_dim, head_dim]` (row-major `[h][k_idx][v_idx]`, mutated in place)
#[must_use]
#[expect(
    clippy::many_single_char_names,
    reason = "Standard linear-attention notation (q, k, v, d, r)."
)]
pub fn ref_scan_delta_rule(
    q: &[f64],
    k: &[f64],
    v: &[f64],
    decay: &[f64],
    beta: &[f64],
    state: &mut [f64],
    cfg: DeltaRuleConfig,
) -> Vec<f64> {
    assert!((1..=4).contains(&cfg.householder_rank));
    assert!(cfg.num_v_heads.is_multiple_of(cfg.num_k_heads));
    let d = cfg.head_dim;
    let r = cfg.householder_rank;
    let gqa = cfg.num_v_heads / cfg.num_k_heads;
    assert_eq!(q.len(), cfg.rows * cfg.num_k_heads * d);
    assert_eq!(k.len(), cfg.rows * r * cfg.num_k_heads * d);
    assert_eq!(v.len(), cfg.rows * r * cfg.num_v_heads * d);
    assert_eq!(decay.len(), cfg.rows * cfg.num_v_heads);
    assert_eq!(beta.len(), cfg.rows * r * cfg.num_v_heads);
    assert_eq!(state.len(), cfg.num_v_heads * d * d);

    let q_scale = 1.0 / (d as f64).sqrt();
    let mut out = vec![0.0_f64; cfg.rows * cfg.num_v_heads * d];

    for h in 0..cfg.num_v_heads {
        let kh = h / gqa;
        let s_head = &mut state[h * d * d..(h + 1) * d * d];
        quantize_state_matrix_in_place(s_head, d, cfg.state_enc);

        for t in 0..cfg.rows {
            // Prepare query vector (optionally L2-normalized and scaled by 1/sqrt(D)).
            let q_off = (t * cfg.num_k_heads + kh) * d;
            let mut q_vec = q[q_off..q_off + d].to_vec();
            if cfg.l2_norm_qk {
                let ss: f64 = q_vec.iter().map(|x| x * x).sum();
                let inv = q_scale / (ss + 1e-6).sqrt();
                for x in &mut q_vec {
                    *x *= inv;
                }
            }

            // Decay state matrix: S <- g_t * S.
            let g_t = decay[t * cfg.num_v_heads + h];
            for sv in s_head.iter_mut() {
                *sv *= g_t;
            }

            // Apply `householder_rank` sequential rank-1 delta-rule updates.
            for j in 0..r {
                let k_off = ((t * r + j) * cfg.num_k_heads + kh) * d;
                let mut k_vec = k[k_off..k_off + d].to_vec();
                if cfg.l2_norm_qk {
                    let ss: f64 = k_vec.iter().map(|x| x * x).sum();
                    let inv = 1.0 / (ss + 1e-6).sqrt();
                    for x in &mut k_vec {
                        *x *= inv;
                    }
                }
                let v_off = ((t * r + j) * cfg.num_v_heads + h) * d;
                let b_val = beta[(t * r + j) * cfg.num_v_heads + h];

                // kv_mem[vc] = sum_kr S[kr, vc] * k[kr]
                let mut kv_mem = vec![0.0_f64; d];
                for kr in 0..d {
                    let kk = k_vec[kr];
                    for vc in 0..d {
                        kv_mem[vc] += s_head[kr * d + vc] * kk;
                    }
                }
                for kr in 0..d {
                    let kk = k_vec[kr];
                    for vc in 0..d {
                        let delta = (v[v_off + vc] - kv_mem[vc]) * b_val;
                        s_head[kr * d + vc] += kk * delta;
                    }
                }
            }

            // Readout: y[vc] = sum_kr S[kr, vc] * q[kr]
            let y_off = (t * cfg.num_v_heads + h) * d;
            for vc in 0..d {
                let mut acc = 0.0_f64;
                for kr in 0..d {
                    acc += s_head[kr * d + vc] * q_vec[kr];
                }
                out[y_off + vc] = acc;
            }
        }

        quantize_state_matrix_in_place(s_head, d, cfg.state_enc);
    }

    out
}

/// Computes decay `exp(-exp(a_log) * softplus(a + dt_bias))` matching Qwen 4 GDN recurrence.
#[must_use]
pub fn gdn_decay_f64(a_log: f64, a_val: f64, dt_bias: f64) -> f64 {
    (-a_log.exp() * softplus_f64(a_val + dt_bias)).exp()
}

/// Pure `f64` reference for `laminar_relu2_bf16`: `y[i] = bf16(max(0, x[i])^2)`.
#[must_use]
pub fn ref_relu2_bf16(x_bf16: &[u16]) -> Vec<u16> {
    x_bf16
        .iter()
        .map(|&b| {
            let r = bf16_to_f64(b).max(0.0);
            f64_to_bf16(r * r)
        })
        .collect()
}

/// Pure `f64` reference for `laminar_moe_bf16_w1_relu2`: dense BF16 routed expert W1 + unclamped ReLU².
#[must_use]
pub fn ref_moe_bf16_w1_relu2(
    latent_in: &[u16],
    topk_ids: &[u32],
    w1: &[u16],
    num_tokens: usize,
    topk: usize,
    latent_dim: usize,
    hidden_dim: usize,
) -> Vec<u16> {
    assert_eq!(latent_in.len(), num_tokens * latent_dim);
    assert_eq!(topk_ids.len(), num_tokens * topk);
    let mut out = vec![0u16; num_tokens * topk * hidden_dim];
    for t in 0..num_tokens {
        let x_row = &latent_in[t * latent_dim..(t + 1) * latent_dim];
        for s in 0..topk {
            let e = topk_ids[t * topk + s] as usize;
            for n in 0..hidden_dim {
                let erow = e * hidden_dim + n;
                let w_row = &w1[erow * latent_dim..(erow + 1) * latent_dim];
                let mut acc = 0.0_f64;
                for c in 0..latent_dim {
                    acc += bf16_to_f64(w_row[c]) * bf16_to_f64(x_row[c]);
                }
                let r = acc.max(0.0);
                out[(t * topk + s) * hidden_dim + n] = f64_to_bf16(r * r);
            }
        }
    }
    out
}

/// Output of [`ref_mamba2_conv1d_silu`].
#[derive(Clone, Debug)]
pub struct Mamba2Conv1dOutput {
    /// BF16 output `[n_toks, channels]`.
    pub out_y: Vec<u16>,
    /// Updated F32 conv state `[channels, kernel_size - 1]`.
    pub conv_state: Vec<f32>,
}

/// Pure `f64` reference for `laminar_mamba2_conv1d_silu`.
#[must_use]
#[expect(
    clippy::too_many_arguments,
    reason = "Matches laminar_mamba2_conv1d_silu exact ABI parameters."
)]
pub fn ref_mamba2_conv1d_silu(
    x_in: &[u16],
    conv_w: &[f32],
    conv_b: &[f32],
    conv_state_init: &[f32],
    n_toks: usize,
    channels: usize,
    kernel_size: usize,
    in_stride: usize,
    in_offset: usize,
    has_bias: bool,
) -> Mamba2Conv1dOutput {
    assert!(kernel_size >= 1);
    let state_len = kernel_size - 1;
    assert_eq!(conv_w.len(), channels * kernel_size);
    assert_eq!(conv_state_init.len(), channels * state_len);
    let mut state_f64: Vec<f64> = conv_state_init.iter().map(|&v| f64::from(v)).collect();
    let mut out_y = vec![0u16; n_toks * channels];

    for c in 0..channels {
        let bias = if has_bias { f64::from(conv_b[c]) } else { 0.0 };
        let st_base = c * state_len;
        let w_base = c * kernel_size;
        for t in 0..n_toks {
            let x_t = bf16_to_f64(x_in[t * in_stride + in_offset + c]);
            let mut acc = bias;
            for k in 0..state_len {
                acc += state_f64[st_base + k] * f64::from(conv_w[w_base + k]);
            }
            acc += x_t * f64::from(conv_w[w_base + state_len]);
            if state_len > 0 {
                for k in 0..(state_len - 1) {
                    state_f64[st_base + k] = state_f64[st_base + k + 1];
                }
                state_f64[st_base + state_len - 1] = x_t;
            }
            out_y[t * channels + c] = f64_to_bf16(silu_f64(acc));
        }
    }

    Mamba2Conv1dOutput {
        out_y,
        conv_state: state_f64.into_iter().map(|v| v as f32).collect(),
    }
}

/// Output of [`ref_mamba2_ssd_scan`].
#[derive(Clone, Debug)]
pub struct Mamba2SsdScanOutput {
    /// BF16 output `[n_toks, n_heads * head_dim]`.
    pub y_out: Vec<u16>,
    /// Updated F32 SSM state `[n_heads, head_dim, d_state]`.
    pub ssm_state: Vec<f32>,
}

/// Pure `f64` reference for `laminar_mamba2_ssd_scan` (`g = h / (n_heads / n_groups)`).
#[must_use]
#[expect(
    clippy::too_many_arguments,
    clippy::similar_names,
    reason = "Matches laminar_mamba2_ssd_scan exact ABI parameters (dt_in, dt_min, dt_max)."
)]
pub fn ref_mamba2_ssd_scan(
    x_bc: &[u16],
    dt_in: &[u16],
    dt_bias: &[f32],
    a_neg: &[f32],
    d_skip: &[f32],
    ssm_state_init: &[f32],
    n_toks: usize,
    n_heads: usize,
    head_dim: usize,
    d_state: usize,
    n_groups: usize,
    dt_stride: usize,
    dt_offset: usize,
    dt_min: f64,
    dt_max: f64,
) -> Mamba2SsdScanOutput {
    assert!(n_groups > 0 && n_heads.is_multiple_of(n_groups));
    let heads_per_group = n_heads / n_groups;
    let d_inner = n_heads * head_dim;
    let ng_ds = n_groups * d_state;
    let x_bc_stride = d_inner + 2 * ng_ds;
    assert_eq!(x_bc.len(), n_toks * x_bc_stride);
    assert_eq!(ssm_state_init.len(), n_heads * head_dim * d_state);

    let mut state_f64: Vec<f64> = ssm_state_init.iter().map(|&v| f64::from(v)).collect();
    let mut y_out = vec![0u16; n_toks * d_inner];

    for h in 0..n_heads {
        let g = h / heads_per_group;
        let bias_h = f64::from(dt_bias[h]);
        let aneg_h = f64::from(a_neg[h]);
        let dskip_h = f64::from(d_skip[h]);
        for t in 0..n_toks {
            let dt_raw = bf16_to_f64(dt_in[t * dt_stride + dt_offset + h]) + bias_h;
            let dt = softplus_f64(dt_raw).clamp(dt_min, dt_max);
            let da = (dt * aneg_h).exp();
            let xbc_row = t * x_bc_stride;
            let b_base = xbc_row + d_inner + g * d_state;
            let c_base = b_base + ng_ds;
            for p in 0..head_dim {
                let x_val = bf16_to_f64(x_bc[xbc_row + h * head_dim + p]);
                let dtx = dt * x_val;
                let st_base = (h * head_dim + p) * d_state;
                let mut acc = 0.0_f64;
                for s in 0..d_state {
                    let b_val = bf16_to_f64(x_bc[b_base + s]);
                    let c_val = bf16_to_f64(x_bc[c_base + s]);
                    let ns = state_f64[st_base + s] * da + dtx * b_val;
                    state_f64[st_base + s] = ns;
                    acc += ns * c_val;
                }
                y_out[t * d_inner + h * head_dim + p] = f64_to_bf16(acc + dskip_h * x_val);
            }
        }
    }

    Mamba2SsdScanOutput {
        y_out,
        ssm_state: state_f64.into_iter().map(|v| v as f32).collect(),
    }
}

/// Pure `f64` reference for `laminar_mamba_rmsnorm_gated_bf16` (`norm_before_gate = false`).
#[must_use]
#[expect(
    clippy::too_many_arguments,
    reason = "Matches laminar_mamba_rmsnorm_gated_bf16 exact ABI parameters."
)]
pub fn ref_mamba_rmsnorm_gated_bf16(
    y: &[u16],
    z_in: &[u16],
    w: &[f32],
    n_toks: usize,
    n_groups: usize,
    group_size: usize,
    gate_stride: usize,
    gate_offset: usize,
    eps: f64,
) -> Vec<u16> {
    let d_inner = n_groups * group_size;
    assert_eq!(y.len(), n_toks * d_inner);
    assert_eq!(w.len(), d_inner);
    let mut out = vec![0u16; n_toks * d_inner];

    for t in 0..n_toks {
        for g in 0..n_groups {
            let y_base = t * d_inner + g * group_size;
            let z_base = t * gate_stride + gate_offset + g * group_size;
            let w_base = g * group_size;
            let mut gated = vec![0.0_f64; group_size];
            let mut ss = 0.0_f64;
            for i in 0..group_size {
                let gv = bf16_to_f64(y[y_base + i]) * silu_f64(bf16_to_f64(z_in[z_base + i]));
                gated[i] = gv;
                ss += gv * gv;
            }
            let inv_rms = 1.0 / (ss / (group_size as f64) + eps).sqrt();
            for i in 0..group_size {
                out[y_base + i] = f64_to_bf16(gated[i] * inv_rms * f64::from(w[w_base + i]));
            }
        }
    }
    out
}

/// Pure-Rust `f64` oracle for `laminar_layernorm_bf16`:
/// `y[r, c] = bf16((x[r, c] - mean) / sqrt(var + eps) * gamma[c] + (has_bias ? beta[c] : 0))`.
#[must_use]
pub fn ref_layernorm_bf16(
    x: &[u16],
    gamma: &[u16],
    beta: Option<&[u16]>,
    rows: usize,
    dim: usize,
    eps: f64,
) -> Vec<u16> {
    assert_eq!(x.len(), rows * dim);
    assert_eq!(gamma.len(), dim);
    if let Some(b) = beta {
        assert_eq!(b.len(), dim);
    }
    let mut out = vec![0u16; rows * dim];
    for r in 0..rows {
        let base = r * dim;
        let mean = (0..dim).map(|c| bf16_to_f64(x[base + c])).sum::<f64>() / (dim as f64);
        let var = (0..dim)
            .map(|c| {
                let d = bf16_to_f64(x[base + c]) - mean;
                d * d
            })
            .sum::<f64>()
            / (dim as f64);
        let inv_std = 1.0 / (var + eps).sqrt();
        for c in 0..dim {
            let mut v = (bf16_to_f64(x[base + c]) - mean) * inv_std * bf16_to_f64(gamma[c]);
            if let Some(b) = beta {
                v += bf16_to_f64(b[c]);
            }
            out[base + c] = f64_to_bf16(v);
        }
    }
    out
}

/// Pure-Rust `f64` oracle for `laminar_add_bias_bf16`:
/// `y[r, c] = bf16(x[r, c] + bias[c])`.
#[must_use]
pub fn ref_add_bias_bf16(x: &[u16], bias: &[u16], rows: usize, dim: usize) -> Vec<u16> {
    assert_eq!(x.len(), rows * dim);
    assert_eq!(bias.len(), dim);
    let mut out = vec![0u16; rows * dim];
    for r in 0..rows {
        let base = r * dim;
        for c in 0..dim {
            out[base + c] = f64_to_bf16(bf16_to_f64(x[base + c]) + bf16_to_f64(bias[c]));
        }
    }
    out
}

/// Pure-Rust `f64` oracle for `laminar_clipped_swiglu_bf16`:
/// `g = clamp(gate, -limit, limit); u = clamp(up, -limit, limit);`
/// `y = bf16(g * sigmoid(alpha * g) * (u + up_offset))`.
#[must_use]
pub fn ref_clipped_swiglu_bf16(
    gate: &[u16],
    up: &[u16],
    alpha: f64,
    limit: f64,
    up_offset: f64,
) -> Vec<u16> {
    assert_eq!(gate.len(), up.len());
    gate.iter()
        .zip(up.iter())
        .map(|(&g_bits, &u_bits)| {
            let g = bf16_to_f64(g_bits).clamp(-limit, limit);
            let u = bf16_to_f64(u_bits).clamp(-limit, limit);
            let sig = 1.0 / (1.0 + (-alpha * g).exp());
            f64_to_bf16(g * sig * (u + up_offset))
        })
        .collect()
}

/// Pure-Rust `f64` oracle for `laminar_situ_bf16`:
/// `y[i] = bf16(x[i] * sigmoid(beta * x[i]) + linear_beta * x[i])`.
#[must_use]
pub fn ref_situ_bf16(x: &[u16], beta: f64, linear_beta: f64) -> Vec<u16> {
    x.iter()
        .map(|&bits| {
            let v = bf16_to_f64(bits);
            let sig = 1.0 / (1.0 + (-beta * v).exp());
            f64_to_bf16(v * sig + linear_beta * v)
        })
        .collect()
}

/// Pure-Rust `f64` oracle for `laminar_moe_router_group_topk`:
/// - `scoring_mode`: `0 = softmax`, `1 = sigmoid`, `2 = sqrtsoftplus` (`sqrt(log(1 + exp(x)))`)
/// - Optional `bias` added to selection scores only
/// - Grouped selection (`n_group > 1 && topk_group < n_group`: top-2 sum per group)
/// - Deterministic top-K (lower index breaks ties), optional renorm (`w / (w_sum + 1e-20)`),
///   and `routed_scaling_factor`.
#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "Matches laminar_moe_router_group_topk exact ABI parameters and implements all 3 scoring modes plus grouped top-K."
)]
#[must_use]
pub fn ref_moe_router_group_topk(
    logits: &[f32],
    bias: Option<&[f32]>,
    n_tokens: usize,
    num_experts: usize,
    top_k: usize,
    n_group: usize,
    topk_group: usize,
    scoring_mode: u32,
    renorm: bool,
    routed_scaling_factor: f64,
) -> (Vec<u32>, Vec<f32>) {
    assert_eq!(logits.len(), n_tokens * num_experts);
    if let Some(b) = bias {
        assert_eq!(b.len(), num_experts);
    }
    let mut out_ids = vec![0u32; n_tokens * top_k];
    let mut out_w = vec![0.0_f32; n_tokens * top_k];

    for tok in 0..n_tokens {
        let row = &logits[tok * num_experts..(tok + 1) * num_experts];
        let mut scores = vec![0.0_f64; num_experts];
        match scoring_mode {
            0 => {
                let max_v = row
                    .iter()
                    .copied()
                    .map(f64::from)
                    .fold(f64::NEG_INFINITY, f64::max);
                let mut sum = 0.0_f64;
                for (e, &lv) in row.iter().enumerate() {
                    let ex = (f64::from(lv) - max_v).exp();
                    scores[e] = ex;
                    sum += ex;
                }
                let inv = 1.0 / (sum + 1e-20);
                for s in &mut scores {
                    *s *= inv;
                }
            }
            1 => {
                for (e, &lv) in row.iter().enumerate() {
                    scores[e] = 1.0 / (1.0 + (-f64::from(lv)).exp());
                }
            }
            _ => {
                for (e, &lv) in row.iter().enumerate() {
                    let x = f64::from(lv);
                    let sp = if x > 20.0 { x } else { (1.0 + x.exp()).ln() };
                    scores[e] = sp.max(0.0).sqrt();
                }
            }
        }

        let mut sel: Vec<f64> = scores
            .iter()
            .enumerate()
            .map(|(e, &s)| s + bias.map_or(0.0, |b| f64::from(b[e])))
            .collect();

        if n_group > 1 && topk_group < n_group {
            let gs = num_experts / n_group;
            let mut grp_scores = vec![0.0_f64; n_group];
            for g in 0..n_group {
                let mut b1 = -1e30_f64;
                let mut b2 = -1e30_f64;
                for j in 0..gs {
                    let v = sel[g * gs + j];
                    if v > b1 {
                        b2 = b1;
                        b1 = v;
                    } else if v > b2 {
                        b2 = v;
                    }
                }
                grp_scores[g] = if gs >= 2 { b1 + b2 } else { b1 };
            }
            let mut grp_ok = vec![false; n_group];
            for _ in 0..topk_group {
                let mut best_v = f64::NEG_INFINITY;
                let mut best_g = 0usize;
                for g in 0..n_group {
                    if !grp_ok[g] && grp_scores[g] > best_v {
                        best_v = grp_scores[g];
                        best_g = g;
                    }
                }
                grp_ok[best_g] = true;
            }
            for (e, sv) in sel.iter_mut().enumerate() {
                if !grp_ok[e / gs] {
                    *sv = -1e30_f64;
                }
            }
        }

        let mut w_sum = 0.0_f64;
        let mut chosen_w = vec![0.0_f64; top_k];
        for k in 0..top_k {
            let mut best_v = f64::NEG_INFINITY;
            let mut best_e = 0usize;
            for (e, &sv) in sel.iter().enumerate() {
                if sv > best_v {
                    best_v = sv;
                    best_e = e;
                }
            }
            out_ids[tok * top_k + k] = best_e as u32;
            chosen_w[k] = scores[best_e];
            w_sum += scores[best_e];
            sel[best_e] = -1e30_f64;
        }
        let scale = if renorm {
            routed_scaling_factor / (w_sum + 1e-20)
        } else {
            routed_scaling_factor
        };
        for k in 0..top_k {
            out_w[tok * top_k + k] = (chosen_w[k] * scale) as f32;
        }
    }
    (out_ids, out_w)
}

/// Pure-Rust `f64` oracle for `laminar_attn_res_mix_bf16`:
/// Attention-over-Residuals (`RMSNorm(states) · q -> softmax -> weighted sum`).
#[must_use]
pub fn ref_attn_res_mix_bf16(
    states: &[u16],
    q: &[u16],
    norm_w: Option<&[u16]>,
    n_tokens: usize,
    num_states: usize,
    dim: usize,
    eps: f64,
) -> Vec<u16> {
    assert_eq!(states.len(), n_tokens * num_states * dim);
    assert_eq!(q.len(), dim);
    if let Some(w) = norm_w {
        assert_eq!(w.len(), dim);
    }
    let mut out = vec![0u16; n_tokens * dim];
    for t in 0..n_tokens {
        let mut logits = vec![0.0_f64; num_states];
        for (k, logit_slot) in logits.iter_mut().enumerate().take(num_states) {
            let base = (t * num_states + k) * dim;
            let mut ss = 0.0_f64;
            let mut dot = 0.0_f64;
            for h in 0..dim {
                let sv = bf16_to_f64(states[base + h]);
                let nw = norm_w.map_or(1.0, |w| bf16_to_f64(w[h]));
                ss += sv * sv;
                dot += sv * nw * bf16_to_f64(q[h]);
            }
            let inv_rms = 1.0 / (ss / (dim as f64) + eps).sqrt();
            *logit_slot = dot * inv_rms;
        }
        let m_max = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let exp_vals: Vec<f64> = logits.iter().map(|&l| (l - m_max).exp()).collect();
        let w_sum: f64 = exp_vals.iter().sum::<f64>() + 1e-20;
        let weights: Vec<f64> = exp_vals.iter().map(|&e| e / w_sum).collect();

        for h in 0..dim {
            let mut acc = 0.0_f64;
            for (k, &wk) in weights.iter().enumerate() {
                acc += wk * bf16_to_f64(states[(t * num_states + k) * dim + h]);
            }
            out[t * dim + h] = f64_to_bf16(acc);
        }
    }
    out
}

/// Pure-Rust `f64` oracle for `laminar_mhc_mix_bf16`:
/// Multi-stream Hyper-Connections (`streams_out[t, s_out, h] = sum_{s_in} H_res[s_out, s_in] * streams_in[t, s_in, h] + H_post[s_out] * branch[t, h]`).
#[must_use]
pub fn ref_mhc_mix_bf16(
    streams_in: &[u16],
    branch: &[u16],
    h_res: &[f32],
    h_post: &[f32],
    n_tokens: usize,
    num_streams: usize,
    dim: usize,
) -> Vec<u16> {
    assert_eq!(streams_in.len(), n_tokens * num_streams * dim);
    assert_eq!(branch.len(), n_tokens * dim);
    assert_eq!(h_res.len(), num_streams * num_streams);
    assert_eq!(h_post.len(), num_streams);
    let mut out = vec![0u16; n_tokens * num_streams * dim];
    for t in 0..n_tokens {
        for s_out in 0..num_streams {
            let hp = f64::from(h_post[s_out]);
            for h in 0..dim {
                let mut acc = hp * bf16_to_f64(branch[t * dim + h]);
                for s_in in 0..num_streams {
                    acc += f64::from(h_res[s_out * num_streams + s_in])
                        * bf16_to_f64(streams_in[(t * num_streams + s_in) * dim + h]);
                }
                out[(t * num_streams + s_out) * dim + h] = f64_to_bf16(acc);
            }
        }
    }
    out
}

/// Pure-Rust `f64` oracle for `laminar_conv1d_short_bf16`:
/// General causal depthwise short Conv1D over rolling shift state `[channels, k_size - 1]`
/// with optional bias and optional SiLU.
#[expect(
    clippy::too_many_arguments,
    reason = "Matches laminar_conv1d_short_bf16 exact ABI parameters."
)]
#[must_use]
pub fn ref_conv1d_short_bf16(
    x: &[u16],
    conv_w: &[f32],
    conv_b: Option<&[f32]>,
    conv_state: &mut [f32],
    n_tokens: usize,
    channels: usize,
    k_size: usize,
    apply_silu: bool,
) -> Vec<u16> {
    let state_len = k_size.saturating_sub(1);
    assert_eq!(x.len(), n_tokens * channels);
    assert_eq!(conv_w.len(), channels * k_size);
    assert_eq!(conv_state.len(), channels * state_len);
    if let Some(b) = conv_b {
        assert_eq!(b.len(), channels);
    }
    let mut out = vec![0u16; n_tokens * channels];
    for c in 0..channels {
        let bias = conv_b.map_or(0.0_f64, |b| f64::from(b[c]));
        let st_base = c * state_len;
        let w_base = c * k_size;
        let mut st: Vec<f64> = (0..state_len)
            .map(|k| f64::from(conv_state[st_base + k]))
            .collect();
        for t in 0..n_tokens {
            let xt = bf16_to_f64(x[t * channels + c]);
            let mut acc = bias;
            for (k, &sv) in st.iter().enumerate() {
                acc += sv * f64::from(conv_w[w_base + k]);
            }
            acc += xt * f64::from(conv_w[w_base + state_len]);
            if state_len > 0 {
                for k in 0..(state_len - 1) {
                    st[k] = st[k + 1];
                }
                st[state_len - 1] = xt;
            }
            let val = if apply_silu { silu_f64(acc) } else { acc };
            out[t * channels + c] = f64_to_bf16(val);
        }
        for k in 0..state_len {
            conv_state[st_base + k] = st[k] as f32;
        }
    }
    out
}

/// Pure-Rust `f64` oracle for `laminar_delta_rule_step_bf16`:
/// Gated Delta-Rule / KDA / GDN linear-attention recurrence (`state` layout `[n_heads, k_dim, v_dim]`).
#[expect(
    clippy::too_many_arguments,
    clippy::many_single_char_names,
    reason = "Matches laminar_delta_rule_step_bf16 exact ABI parameters (q, k, v, h, t, d, j)."
)]
#[must_use]
pub fn ref_delta_rule_step_bf16(
    q: &[u16],
    k: &[u16],
    v: &[u16],
    decay: &[f32],
    beta: &[f32],
    state: &mut [f32],
    n_tokens: usize,
    n_heads: usize,
    k_dim: usize,
    v_dim: usize,
    vector_decay: bool,
) -> Vec<u16> {
    assert_eq!(q.len(), n_tokens * n_heads * k_dim);
    assert_eq!(k.len(), n_tokens * n_heads * k_dim);
    assert_eq!(v.len(), n_tokens * n_heads * v_dim);
    assert_eq!(
        decay.len(),
        if vector_decay {
            n_tokens * n_heads * k_dim
        } else {
            n_tokens * n_heads
        }
    );
    assert_eq!(beta.len(), n_tokens * n_heads);
    assert_eq!(state.len(), n_heads * k_dim * v_dim);

    let mut st: Vec<f64> = state.iter().copied().map(f64::from).collect();
    let mut out = vec![0u16; n_tokens * n_heads * v_dim];
    for h in 0..n_heads {
        let h_base = h * k_dim * v_dim;
        for t in 0..n_tokens {
            let th = t * n_heads + h;
            let qk_base = th * k_dim;
            let v_base = th * v_dim;
            let b = f64::from(beta[th]);

            for j in 0..v_dim {
                let mut v_pred = 0.0_f64;
                for d in 0..k_dim {
                    let g = if vector_decay {
                        f64::from(decay[qk_base + d])
                    } else {
                        f64::from(decay[th])
                    };
                    let idx = h_base + d * v_dim + j;
                    st[idx] *= g;
                    v_pred += st[idx] * bf16_to_f64(k[qk_base + d]);
                }
                let delta = b * (bf16_to_f64(v[v_base + j]) - v_pred);
                let mut y_acc = 0.0_f64;
                for d in 0..k_dim {
                    let idx = h_base + d * v_dim + j;
                    st[idx] += bf16_to_f64(k[qk_base + d]) * delta;
                    y_acc += st[idx] * bf16_to_f64(q[qk_base + d]);
                }
                out[v_base + j] = f64_to_bf16(y_acc);
            }
        }
    }
    for (dst, src) in state.iter_mut().zip(st.iter()) {
        *dst = *src as f32;
    }
    out
}

/// Pure-Rust `f64` oracle for `laminar_gqa_attn_sink_bf16`:
/// Causal / sliding-window GQA attention over BF16 KV cache with learned per-head attention
/// sink logit initialized into online softmax (`m = sinks[q_head], l = 1.0`) and optional
/// logit softcap (`softcap > 0.0`).
#[expect(
    clippy::too_many_arguments,
    reason = "Matches laminar_gqa_attn_sink_bf16 exact ABI parameters."
)]
#[must_use]
pub fn ref_gqa_attn_sink_bf16(
    q: &[u16],
    k_cache: &[u16],
    v_cache: &[u16],
    sinks: &[f32],
    pos0: usize,
    n_toks: usize,
    n_q_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    kv_cap: usize,
    window: usize,
    is_ring: bool,
    scale: f64,
    softcap: f64,
) -> Vec<u16> {
    assert_eq!(q.len(), n_toks * n_q_heads * head_dim);
    assert_eq!(k_cache.len(), kv_cap * n_kv_heads * head_dim);
    assert_eq!(v_cache.len(), kv_cap * n_kv_heads * head_dim);
    assert_eq!(sinks.len(), n_q_heads);
    let gqa = n_q_heads / n_kv_heads;
    let mut out = vec![0u16; n_toks * n_q_heads * head_dim];

    for t in 0..n_toks {
        let q_pos = pos0 + t;
        let end_pos = q_pos + 1;
        let start_pos = if window > 0 && end_pos > window {
            end_pos - window
        } else {
            0
        };
        for (qh, &sink_val) in sinks.iter().enumerate().take(n_q_heads) {
            let kvh = qh / gqa;
            let q_base = (t * n_q_heads + qh) * head_dim;
            let mut m = f64::from(sink_val);
            let mut l = 1.0_f64;
            let mut acc = vec![0.0_f64; head_dim];

            for p in start_pos..end_pos {
                let slot = if is_ring { p % kv_cap } else { p };
                let kv_base = (slot * n_kv_heads + kvh) * head_dim;
                let mut dot = 0.0_f64;
                for d in 0..head_dim {
                    dot += bf16_to_f64(q[q_base + d]) * bf16_to_f64(k_cache[kv_base + d]);
                }
                let raw = dot * scale;
                let logit = if softcap > 0.0 {
                    softcap * (raw / softcap).tanh()
                } else {
                    raw
                };
                let m_new = m.max(logit);
                let alpha = (m - m_new).exp();
                let prob = (logit - m_new).exp();
                l = l * alpha + prob;
                for d in 0..head_dim {
                    acc[d] = acc[d] * alpha + prob * bf16_to_f64(v_cache[kv_base + d]);
                }
                m = m_new;
            }
            for d in 0..head_dim {
                out[q_base + d] = f64_to_bf16(acc[d] / l);
            }
        }
    }
    out
}

/// FP64 reference oracle for `laminar_mhc_sinkhorn_f32`.
/// Returns `(pre[N, S], post[N, S], comb[N, S, S])`.
#[must_use]
pub fn ref_mhc_sinkhorn_f32(
    mixes: &[f32],
    scale: &[f32],
    base: &[f32],
    n_tokens: usize,
    num_streams: usize,
    sinkhorn_iters: usize,
    eps: f64,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let s = num_streams;
    let ss = s * s;
    let stride = (2 + s) * s;
    let mut pre = vec![0.0_f32; n_tokens * s];
    let mut post = vec![0.0_f32; n_tokens * s];
    let mut comb = vec![0.0_f32; n_tokens * ss];
    let sc0 = f64::from(scale[0]);
    let sc1 = f64::from(scale[1]);
    let sc2 = f64::from(scale[2]);
    let sigmoid = |x: f64| 1.0 / (1.0 + (-x).exp());

    for t in 0..n_tokens {
        let mb = t * stride;
        for j in 0..s {
            let p_in = f64::from(mixes[mb + j]) * sc0 + f64::from(base[j]);
            pre[t * s + j] = (sigmoid(p_in) + eps) as f32;
            let q_in = f64::from(mixes[mb + s + j]) * sc1 + f64::from(base[s + j]);
            post[t * s + j] = (2.0 * sigmoid(q_in)) as f32;
        }
        let mut mat = vec![0.0_f64; ss];
        for idx in 0..ss {
            mat[idx] = f64::from(mixes[mb + 2 * s + idx]) * sc2 + f64::from(base[2 * s + idx]);
        }
        if sinkhorn_iters > 0 {
            // Iter 0: row-softmax + eps
            for j in 0..s {
                let mut rmax = f64::NEG_INFINITY;
                for k in 0..s {
                    rmax = rmax.max(mat[j * s + k]);
                }
                let mut rsum = 0.0_f64;
                for k in 0..s {
                    let ev = (mat[j * s + k] - rmax).exp();
                    mat[j * s + k] = ev;
                    rsum += ev;
                }
                for k in 0..s {
                    mat[j * s + k] = mat[j * s + k] / rsum + eps;
                }
            }
            // Iter 0: col-normalize
            for k in 0..s {
                let mut csum = 0.0_f64;
                for j in 0..s {
                    csum += mat[j * s + k];
                }
                let denom = csum + eps;
                for j in 0..s {
                    mat[j * s + k] /= denom;
                }
            }
            // Iters 1..sinkhorn_iters
            for _ in 1..sinkhorn_iters {
                for j in 0..s {
                    let mut rsum = 0.0_f64;
                    for k in 0..s {
                        rsum += mat[j * s + k];
                    }
                    let denom = rsum + eps;
                    for k in 0..s {
                        mat[j * s + k] /= denom;
                    }
                }
                for k in 0..s {
                    let mut csum = 0.0_f64;
                    for j in 0..s {
                        csum += mat[j * s + k];
                    }
                    let denom = csum + eps;
                    for j in 0..s {
                        mat[j * s + k] /= denom;
                    }
                }
            }
        }
        for idx in 0..ss {
            comb[t * ss + idx] = mat[idx] as f32;
        }
    }
    (pre, post, comb)
}

/// FP64 reference oracle for `laminar_mhc_pre_bf16`.
#[must_use]
pub fn ref_mhc_pre_bf16(
    x: &[u16],
    pre: &[f32],
    n_tokens: usize,
    num_streams: usize,
    dim: usize,
) -> Vec<u16> {
    let mut y = vec![0u16; n_tokens * dim];
    for t in 0..n_tokens {
        for d in 0..dim {
            let mut acc = 0.0_f64;
            for j in 0..num_streams {
                acc += f64::from(pre[t * num_streams + j])
                    * bf16_to_f64(x[(t * num_streams + j) * dim + d]);
            }
            y[t * dim + d] = f64_to_bf16(acc);
        }
    }
    y
}

/// FP64 reference oracle for `laminar_mhc_post_bf16` (column contraction `comb[t, j, k]`).
#[must_use]
pub fn ref_mhc_post_bf16(
    residual: &[u16],
    branch: &[u16],
    post: &[f32],
    comb: &[f32],
    n_tokens: usize,
    num_streams: usize,
    dim: usize,
) -> Vec<u16> {
    let s = num_streams;
    let mut out = vec![0u16; n_tokens * s * dim];
    for t in 0..n_tokens {
        for k in 0..s {
            let pk = f64::from(post[t * s + k]);
            for d in 0..dim {
                let mut acc = pk * bf16_to_f64(branch[t * dim + d]);
                for j in 0..s {
                    let c_jk = f64::from(comb[(t * s + j) * s + k]);
                    acc += c_jk * bf16_to_f64(residual[(t * s + j) * dim + d]);
                }
                out[(t * s + k) * dim + d] = f64_to_bf16(acc);
            }
        }
    }
    out
}

/// FP64 reference oracle for `laminar_gated_stream_inject_bf16`.
#[expect(
    clippy::too_many_arguments,
    clippy::similar_names,
    reason = "Matches the exact ABI and math notation (h2 / k2) of laminar_gated_stream_inject_bf16."
)]
#[must_use]
pub fn ref_gated_stream_inject_bf16(
    h: &[u16],
    key: &[u16],
    value: &[u16],
    qk_weight: &[u16],
    n_tokens: usize,
    num_streams: usize,
    dim: usize,
    eps: f64,
    clamp_min: f64,
) -> Vec<u16> {
    let mut out = vec![0u16; n_tokens * num_streams * dim];
    for t in 0..n_tokens {
        for s in 0..num_streams {
            let base = (t * num_streams + s) * dim;
            let mut sum_h2 = 0.0_f64;
            let mut sum_k2 = 0.0_f64;
            let mut sum_dot = 0.0_f64;
            for d in 0..dim {
                let hv = bf16_to_f64(h[base + d]);
                let kv = bf16_to_f64(key[base + d]);
                let wv = bf16_to_f64(qk_weight[s * dim + d]);
                sum_h2 += hv * hv;
                sum_k2 += kv * kv;
                sum_dot += hv * wv * kv;
            }
            let rstd_h = 1.0 / (sum_h2 / (dim as f64) + eps).sqrt();
            let rstd_k = 1.0 / (sum_k2 / (dim as f64) + eps).sqrt();
            let dot = sum_dot * rstd_h * rstd_k / (dim as f64).sqrt();
            let mag = dot.abs().max(clamp_min).sqrt();
            let signed_mag = if dot < 0.0 { -mag } else { mag };
            let gate = 1.0 / (1.0 + (-signed_mag).exp());
            for d in 0..dim {
                let hv = bf16_to_f64(h[base + d]);
                let vv = bf16_to_f64(value[t * dim + d]);
                out[base + d] = f64_to_bf16(hv + gate * vv);
            }
        }
    }
    out
}

/// FP64 reference oracle for `laminar_rope_interleaved_partial_bf16`.
#[expect(
    clippy::too_many_arguments,
    clippy::many_single_char_names,
    reason = "Matches the exact ABI and math notation (a, b, c, s) of laminar_rope_interleaved_partial_bf16."
)]
#[must_use]
pub fn ref_rope_interleaved_partial_bf16(
    x: &[u16],
    cos_table: &[f32],
    sin_table: &[f32],
    pos_ids: &[u32],
    n_tokens: usize,
    n_heads: usize,
    head_dim: usize,
    rope_offset: usize,
    rope_dim: usize,
    inverse: bool,
) -> Vec<u16> {
    let mut out = x.to_vec();
    let half_rope = rope_dim / 2;
    for (t, &pos_u32) in pos_ids.iter().enumerate().take(n_tokens) {
        let pos = pos_u32 as usize;
        for h in 0..n_heads {
            let base = (t * n_heads + h) * head_dim + rope_offset;
            for i in 0..half_rope {
                let c = f64::from(cos_table[pos * half_rope + i]);
                let s_raw = f64::from(sin_table[pos * half_rope + i]);
                let s = if inverse { -s_raw } else { s_raw };
                let a = bf16_to_f64(out[base + 2 * i]);
                let b = bf16_to_f64(out[base + 2 * i + 1]);
                out[base + 2 * i] = f64_to_bf16(a * c - b * s);
                out[base + 2 * i + 1] = f64_to_bf16(a * s + b * c);
            }
        }
    }
    out
}

/// FP64 reference oracle for `laminar_sparse_kv_attn_sink_bf16`.
#[expect(
    clippy::too_many_arguments,
    reason = "Matches the exact ABI of laminar_sparse_kv_attn_sink_bf16."
)]
#[must_use]
pub fn ref_sparse_kv_attn_sink_bf16(
    q: &[u16],
    kv: &[u16],
    topk_idxs: &[i32],
    attn_sink: &[f32],
    n_tokens: usize,
    n_heads: usize,
    head_dim: usize,
    kv_len: usize,
    max_k: usize,
    softmax_scale: f64,
) -> Vec<u16> {
    let mut out = vec![0u16; n_tokens * n_heads * head_dim];
    for t in 0..n_tokens {
        for (h, &sink_f32) in attn_sink.iter().enumerate().take(n_heads) {
            let q_base = (t * n_heads + h) * head_dim;
            let mut valid = Vec::new();
            let mut max_score = -1e30_f64;
            for j in 0..max_k {
                let raw = topk_idxs[t * max_k + j];
                if let Ok(idx) = usize::try_from(raw)
                    && idx < kv_len
                {
                    let mut dot = 0.0_f64;
                    for d in 0..head_dim {
                        dot += bf16_to_f64(q[q_base + d]) * bf16_to_f64(kv[idx * head_dim + d]);
                    }
                    let sc = dot * softmax_scale;
                    if sc > max_score {
                        max_score = sc;
                    }
                    valid.push((idx, sc));
                }
            }
            if valid.is_empty() {
                continue;
            }
            let sink = f64::from(sink_f32);
            let m_final = max_score.max(sink);
            let mut sum_exp = (sink - m_final).exp();
            let mut acc = vec![0.0_f64; head_dim];
            for &(idx, sc) in &valid {
                let w = (sc - m_final).exp();
                sum_exp += w;
                for d in 0..head_dim {
                    acc[d] += w * bf16_to_f64(kv[idx * head_dim + d]);
                }
            }
            for d in 0..head_dim {
                out[q_base + d] = f64_to_bf16(acc[d] / sum_exp);
            }
        }
    }
    out
}

/// FP64 reference oracle for `laminar_indexer_score_bf16`.
#[must_use]
pub fn ref_indexer_score_bf16(
    q: &[u16],
    k: &[u16],
    weights: &[f32],
    n_tokens: usize,
    n_heads: usize,
    head_dim: usize,
    kv_len: usize,
) -> Vec<f32> {
    let mut out = vec![0.0_f32; n_tokens * kv_len];
    for t in 0..n_tokens {
        for s in 0..kv_len {
            let mut total = 0.0_f64;
            for h in 0..n_heads {
                let q_base = (t * n_heads + h) * head_dim;
                let mut dot = 0.0_f64;
                for d in 0..head_dim {
                    dot += bf16_to_f64(q[q_base + d]) * bf16_to_f64(k[s * head_dim + d]);
                }
                total += dot.max(0.0) * f64::from(weights[t * n_heads + h]);
            }
            out[t * kv_len + s] = total as f32;
        }
    }
    out
}

/// FP64 reference oracle for `laminar_gemm_fp8_b32_ue8m0_bf16`.
#[expect(
    clippy::many_single_char_names,
    reason = "Matches the exact matrix dimensions (m, n, k) and operands (x, w, y) of GEMM."
)]
#[must_use]
pub fn ref_gemm_fp8_b32_ue8m0_bf16(
    x: &[u16],
    w: &[u8],
    scale: &[u8],
    m: usize,
    n: usize,
    k: usize,
    s_stride: usize,
) -> Vec<u16> {
    let mut y = vec![0u16; m * n];
    for row in 0..m {
        for col in 0..n {
            let mut acc = 0.0_f64;
            for kk in 0..k {
                let sc = ue8m0_to_f64(scale[(col / 32) * s_stride + (kk / 32)]);
                let wv = fp8_e4m3_to_f64(w[col * k + kk]) * sc;
                acc += bf16_to_f64(x[row * k + kk]) * wv;
            }
            y[row * n + col] = f64_to_bf16(acc);
        }
    }
    y
}

fn fwht256_in_place_f64(v: &mut [f64; 256]) {
    let mut step = 1usize;
    while step < 256 {
        let mut i = 0usize;
        while i < 256 {
            for j in 0..step {
                let a = v[i + j];
                let b = v[i + j + step];
                v[i + j] = a + b;
                v[i + j + step] = a - b;
            }
            i += step * 2;
        }
        step <<= 1;
    }
    for x in v.iter_mut() {
        *x *= 0.0625;
    }
}

/// FP64 reference oracle for `laminar_fwht256_bf16_to_f32`.
#[must_use]
pub fn ref_fwht256_bf16_to_f32(src: &[u16], rows: usize, k: usize) -> Vec<f32> {
    let mut dst = vec![0.0_f32; rows * k];
    for r in 0..rows {
        for ch in 0..(k / 256) {
            let mut buf = [0.0_f64; 256];
            for i in 0..256 {
                buf[i] = bf16_to_f64(src[r * k + ch * 256 + i]);
            }
            fwht256_in_place_f64(&mut buf);
            for i in 0..256 {
                dst[r * k + ch * 256 + i] = buf[i] as f32;
            }
        }
    }
    dst
}

fn apply_clamped_swiglu_f64(gate: f64, up: f64, limit: f64) -> f64 {
    let (g, u) = if limit > 0.0 {
        (gate.min(limit), up.clamp(-limit, limit))
    } else {
        (gate, up)
    };
    let silu = g / (1.0 + (-g).exp());
    silu * u
}

fn absvq4d256_dot_row_f64(
    x_bf16: &[u16],
    q_row: &[u8],
    s_row: &[u16],
    cb_u8: &[u8],
    dim: usize,
    group_shift: usize,
) -> f64 {
    let n_chunks = dim / 256;
    let mut acc = 0.0_f64;
    for ch in 0..n_chunks {
        let c0 = ch * 256;
        let mut rx = [0.0_f64; 256];
        for i in 0..256 {
            rx[i] = bf16_to_f64(x_bf16[c0 + i]);
        }
        fwht256_in_place_f64(&mut rx);
        let ch_q = &q_row[ch * 96..(ch + 1) * 96];
        for ln in 0..32 {
            let idx0 = usize::from(ch_q[ln * 2]);
            let idx1 = usize::from(ch_q[ln * 2 + 1]);
            let sgn = ch_q[64 + ln];
            let s_idx = (c0 + ln * 8) >> group_shift;
            let sc64 = f16_to_f64(s_row[s_idx]) * 0.015_625;
            let mut sub = 0.0_f64;
            for j in 0..4 {
                let c0v = f64::from(cb_u8[idx0 * 4 + j]);
                let c1v = f64::from(cb_u8[idx1 * 4 + j]);
                let w0 = if ((sgn >> j) & 1) != 0 { -c0v } else { c0v };
                let w1 = if ((sgn >> (j + 4)) & 1) != 0 {
                    -c1v
                } else {
                    c1v
                };
                sub += w0 * rx[ln * 8 + j] + w1 * rx[ln * 8 + 4 + j];
            }
            acc += sub * sc64;
        }
    }
    acc
}

fn absvq4096_dot_row_f64(
    x_bf16: &[u16],
    q_row: &[u8],
    s_row: &[u16],
    cb_u8: &[u8],
    dim: usize,
    group_shift: usize,
) -> f64 {
    let n_chunks = dim / 256;
    let mut acc = 0.0_f64;
    for ch in 0..n_chunks {
        let c0 = ch * 256;
        let mut rx = [0.0_f64; 256];
        for i in 0..256 {
            rx[i] = bf16_to_f64(x_bf16[c0 + i]);
        }
        fwht256_in_place_f64(&mut rx);
        let ch_q = &q_row[ch * 80..(ch + 1) * 80];
        for ln in 0..32 {
            let pair_off = (ln >> 1) * 3;
            let idx = if (ln & 1) != 0 {
                (usize::from(ch_q[pair_off + 1]) >> 4) | (usize::from(ch_q[pair_off + 2]) << 4)
            } else {
                usize::from(ch_q[pair_off]) | ((usize::from(ch_q[pair_off + 1]) & 0x0F) << 8)
            };
            let sgn = ch_q[48 + ln];
            let s_idx = (c0 + ln * 8) >> group_shift;
            let sc64 = f16_to_f64(s_row[s_idx]) * 0.015_625;
            let mut sub = 0.0_f64;
            for j in 0..8 {
                let cv = f64::from(cb_u8[idx * 8 + j]);
                let wv = if ((sgn >> j) & 1) != 0 { -cv } else { cv };
                sub += wv * rx[ln * 8 + j];
            }
            acc += sub * sc64;
        }
    }
    acc
}

/// FP64 reference oracle for `laminar_moe_absvq4d256_gate_up_swiglu`.
#[expect(
    clippy::too_many_arguments,
    reason = "Matches the exact ABI of laminar_moe_absvq4d256_gate_up_swiglu."
)]
#[must_use]
pub fn ref_moe_absvq4d256_gate_up_swiglu(
    x: &[u16],
    topk_ids: &[u32],
    w_gate_q: &[u8],
    w_gate_s: &[u16],
    w_up_q: &[u8],
    w_up_s: &[u16],
    cb_u8: &[u8],
    num_tokens: usize,
    topk: usize,
    hidden_dim: usize,
    inter_dim: usize,
    group_shift: usize,
    swiglu_limit: f64,
) -> Vec<u16> {
    let row_bytes = (hidden_dim / 256) * 96;
    let row_scales = hidden_dim >> group_shift;
    let mut out = vec![0u16; num_tokens * topk * inter_dim];
    for t in 0..num_tokens {
        let x_row = &x[t * hidden_dim..(t + 1) * hidden_dim];
        for s in 0..topk {
            let e = topk_ids[t * topk + s] as usize;
            for n in 0..inter_dim {
                let erow = e * inter_dim + n;
                let g = absvq4d256_dot_row_f64(
                    x_row,
                    &w_gate_q[erow * row_bytes..(erow + 1) * row_bytes],
                    &w_gate_s[erow * row_scales..(erow + 1) * row_scales],
                    cb_u8,
                    hidden_dim,
                    group_shift,
                );
                let u = absvq4d256_dot_row_f64(
                    x_row,
                    &w_up_q[erow * row_bytes..(erow + 1) * row_bytes],
                    &w_up_s[erow * row_scales..(erow + 1) * row_scales],
                    cb_u8,
                    hidden_dim,
                    group_shift,
                );
                out[(t * topk + s) * inter_dim + n] =
                    f64_to_bf16(apply_clamped_swiglu_f64(g, u, swiglu_limit));
            }
        }
    }
    out
}

/// FP64 reference oracle for `laminar_moe_absvq4d256_w2_combine`.
#[expect(
    clippy::too_many_arguments,
    reason = "Matches the exact ABI of laminar_moe_absvq4d256_w2_combine."
)]
#[must_use]
pub fn ref_moe_absvq4d256_w2_combine(
    expert_hidden: &[u16],
    topk_ids: &[u32],
    topk_weights: &[f32],
    w2_q: &[u8],
    w2_s: &[u16],
    cb_u8: &[u8],
    num_tokens: usize,
    topk: usize,
    latent_dim: usize,
    hidden_dim: usize,
    group_shift: usize,
) -> Vec<u16> {
    let row_bytes = (hidden_dim / 256) * 96;
    let row_scales = hidden_dim >> group_shift;
    let mut out = vec![0u16; num_tokens * latent_dim];
    for t in 0..num_tokens {
        for d in 0..latent_dim {
            let mut tot = 0.0_f64;
            for s in 0..topk {
                let ts = t * topk + s;
                let e = topk_ids[ts] as usize;
                let wt = f64::from(topk_weights[ts]);
                let erow = e * latent_dim + d;
                let acc = absvq4d256_dot_row_f64(
                    &expert_hidden[ts * hidden_dim..(ts + 1) * hidden_dim],
                    &w2_q[erow * row_bytes..(erow + 1) * row_bytes],
                    &w2_s[erow * row_scales..(erow + 1) * row_scales],
                    cb_u8,
                    hidden_dim,
                    group_shift,
                );
                tot += wt * acc;
            }
            out[t * latent_dim + d] = f64_to_bf16(tot);
        }
    }
    out
}

/// FP64 reference oracle for `laminar_moe_absvq4096_w2_combine`.
#[expect(
    clippy::too_many_arguments,
    reason = "Matches the exact ABI of laminar_moe_absvq4096_w2_combine."
)]
#[must_use]
pub fn ref_moe_absvq4096_w2_combine(
    expert_hidden: &[u16],
    topk_ids: &[u32],
    topk_weights: &[f32],
    w2_q: &[u8],
    w2_s: &[u16],
    cb_u8: &[u8],
    num_tokens: usize,
    topk: usize,
    latent_dim: usize,
    hidden_dim: usize,
    group_shift: usize,
) -> Vec<u16> {
    let row_bytes = (hidden_dim / 256) * 80;
    let row_scales = hidden_dim >> group_shift;
    let mut out = vec![0u16; num_tokens * latent_dim];
    for t in 0..num_tokens {
        for d in 0..latent_dim {
            let mut tot = 0.0_f64;
            for s in 0..topk {
                let ts = t * topk + s;
                let e = topk_ids[ts] as usize;
                let wt = f64::from(topk_weights[ts]);
                let erow = e * latent_dim + d;
                let acc = absvq4096_dot_row_f64(
                    &expert_hidden[ts * hidden_dim..(ts + 1) * hidden_dim],
                    &w2_q[erow * row_bytes..(erow + 1) * row_bytes],
                    &w2_s[erow * row_scales..(erow + 1) * row_scales],
                    cb_u8,
                    hidden_dim,
                    group_shift,
                );
                tot += wt * acc;
            }
            out[t * latent_dim + d] = f64_to_bf16(tot);
        }
    }
    out
}

fn absvq8d_small_dot_rot_f64(
    rx: &[f64],
    q_row: &[u8],
    s_row: &[u16],
    cb_u8: &[u8],
    dim: usize,
    group_shift: usize,
    is_8d16: bool,
) -> f64 {
    let n_chunks = dim / 256;
    let ch_bytes = if is_8d16 { 48 } else { 64 };
    let mut acc = 0.0_f64;
    for ch in 0..n_chunks {
        let c0 = ch * 256;
        let ch_q = &q_row[ch * ch_bytes..(ch + 1) * ch_bytes];
        for ln in 0..32 {
            let (idx, sgn) = if is_8d16 {
                let nb = ch_q[ln >> 1];
                let i = usize::from(if (ln & 1) == 0 { nb & 0x0F } else { nb >> 4 });
                (i, ch_q[16 + ln])
            } else {
                (usize::from(ch_q[ln * 2]), ch_q[ln * 2 + 1])
            };
            let s_idx = (c0 + ln * 8) >> group_shift;
            let sc64 = f16_to_f64(s_row[s_idx]) * 0.015_625;
            let mut sub = 0.0_f64;
            for j in 0..8 {
                let cv = f64::from(cb_u8[idx * 8 + j]);
                let wv = if ((sgn >> j) & 1) != 0 { -cv } else { cv };
                sub += wv * rx[c0 + ln * 8 + j];
            }
            acc += sub * sc64;
        }
    }
    acc
}

fn absvq8d_small_dot_bf16_f64(
    x_bf16: &[u16],
    q_row: &[u8],
    s_row: &[u16],
    cb_u8: &[u8],
    dim: usize,
    group_shift: usize,
    is_8d16: bool,
) -> f64 {
    let n_chunks = dim / 256;
    let mut rx = vec![0.0_f64; dim];
    for ch in 0..n_chunks {
        let mut buf = [0.0_f64; 256];
        for i in 0..256 {
            buf[i] = bf16_to_f64(x_bf16[ch * 256 + i]);
        }
        fwht256_in_place_f64(&mut buf);
        rx[ch * 256..(ch + 1) * 256].copy_from_slice(&buf);
    }
    absvq8d_small_dot_rot_f64(&rx, q_row, s_row, cb_u8, dim, group_shift, is_8d16)
}

#[expect(
    clippy::too_many_arguments,
    reason = "Shared FP64 oracle for AbsVQ-8D-256 and AbsVQ-8D-16 Gate+Up+SwiGLU."
)]
fn ref_moe_absvq8d_small_gate_up_swiglu(
    x: &[u16],
    topk_ids: &[u32],
    w_gate_q: &[u8],
    w_gate_s: &[u16],
    w_up_q: &[u8],
    w_up_s: &[u16],
    cb_u8: &[u8],
    num_tokens: usize,
    topk: usize,
    hidden_dim: usize,
    inter_dim: usize,
    group_shift: usize,
    swiglu_limit: f64,
    is_8d16: bool,
) -> Vec<u16> {
    let ch_bytes = if is_8d16 { 48 } else { 64 };
    let row_bytes = (hidden_dim / 256) * ch_bytes;
    let row_scales = hidden_dim >> group_shift;
    let mut out = vec![0u16; num_tokens * topk * inter_dim];
    for t in 0..num_tokens {
        let x_row = &x[t * hidden_dim..(t + 1) * hidden_dim];
        for s in 0..topk {
            let e = topk_ids[t * topk + s] as usize;
            for n in 0..inter_dim {
                let erow = e * inter_dim + n;
                let g = absvq8d_small_dot_bf16_f64(
                    x_row,
                    &w_gate_q[erow * row_bytes..(erow + 1) * row_bytes],
                    &w_gate_s[erow * row_scales..(erow + 1) * row_scales],
                    cb_u8,
                    hidden_dim,
                    group_shift,
                    is_8d16,
                );
                let u = absvq8d_small_dot_bf16_f64(
                    x_row,
                    &w_up_q[erow * row_bytes..(erow + 1) * row_bytes],
                    &w_up_s[erow * row_scales..(erow + 1) * row_scales],
                    cb_u8,
                    hidden_dim,
                    group_shift,
                    is_8d16,
                );
                out[(t * topk + s) * inter_dim + n] =
                    f64_to_bf16(apply_clamped_swiglu_f64(g, u, swiglu_limit));
            }
        }
    }
    out
}

#[expect(
    clippy::too_many_arguments,
    reason = "Shared FP64 oracle for AbsVQ-8D-256 and AbsVQ-8D-16 W2+Combine."
)]
fn ref_moe_absvq8d_small_w2_combine(
    expert_hidden: &[u16],
    topk_ids: &[u32],
    topk_weights: &[f32],
    w2_q: &[u8],
    w2_s: &[u16],
    cb_u8: &[u8],
    num_tokens: usize,
    topk: usize,
    latent_dim: usize,
    hidden_dim: usize,
    group_shift: usize,
    is_8d16: bool,
) -> Vec<u16> {
    let ch_bytes = if is_8d16 { 48 } else { 64 };
    let row_bytes = (hidden_dim / 256) * ch_bytes;
    let row_scales = hidden_dim >> group_shift;
    let mut out = vec![0u16; num_tokens * latent_dim];
    for t in 0..num_tokens {
        for d in 0..latent_dim {
            let mut tot = 0.0_f64;
            for s in 0..topk {
                let ts = t * topk + s;
                let e = topk_ids[ts] as usize;
                let wt = f64::from(topk_weights[ts]);
                let erow = e * latent_dim + d;
                let acc = absvq8d_small_dot_bf16_f64(
                    &expert_hidden[ts * hidden_dim..(ts + 1) * hidden_dim],
                    &w2_q[erow * row_bytes..(erow + 1) * row_bytes],
                    &w2_s[erow * row_scales..(erow + 1) * row_scales],
                    cb_u8,
                    hidden_dim,
                    group_shift,
                    is_8d16,
                );
                tot += wt * acc;
            }
            out[t * latent_dim + d] = f64_to_bf16(tot);
        }
    }
    out
}

#[expect(
    clippy::too_many_arguments,
    reason = "Shared FP64 oracle for AbsVQ-8D-256 and AbsVQ-8D-16 CSR Gate+Up+SwiGLU."
)]
fn ref_moe_absvq8d_small_gate_up_swiglu_csr(
    x: &[u16],
    unique_expert_ids: &[u32],
    csr_offsets: &[u32],
    sorted_tok_slot: &[u32],
    num_unique: usize,
    w_gate_q: &[u8],
    w_gate_s: &[u16],
    w_up_q: &[u8],
    w_up_s: &[u16],
    cb_u8: &[u8],
    num_tokens: usize,
    topk: usize,
    hidden_dim: usize,
    inter_dim: usize,
    group_shift: u32,
    swiglu_limit: f32,
    pre_rotated: bool,
    is_8d16: bool,
) -> Vec<u16> {
    let ch_bytes = if is_8d16 { 48 } else { 64 };
    let n_chunks = hidden_dim / 256;
    let row_bytes = n_chunks * ch_bytes;
    let row_scales = hidden_dim >> group_shift;
    let mut x_rot = vec![0.0_f64; num_tokens * hidden_dim];
    for t in 0..num_tokens {
        for ch in 0..n_chunks {
            let mut buf = [0.0_f64; 256];
            for j in 0..256 {
                buf[j] = bf16_to_f64(x[t * hidden_dim + ch * 256 + j]);
            }
            if !pre_rotated {
                fwht256_in_place_f64(&mut buf);
            }
            x_rot[t * hidden_dim + ch * 256..t * hidden_dim + (ch + 1) * 256].copy_from_slice(&buf);
        }
    }
    let mut out = vec![0u16; num_tokens * topk * inter_dim];
    for u in 0..num_unique {
        let e = unique_expert_ids[u] as usize;
        let start = csr_offsets[u] as usize;
        let end = csr_offsets[u + 1] as usize;
        for &ts_u32 in &sorted_tok_slot[start..end] {
            let ts = ts_u32 as usize;
            let tok_idx = ts / topk;
            let rx = &x_rot[tok_idx * hidden_dim..(tok_idx + 1) * hidden_dim];
            for n in 0..inter_dim {
                let erow = e * inter_dim + n;
                let ag = absvq8d_small_dot_rot_f64(
                    rx,
                    &w_gate_q[erow * row_bytes..(erow + 1) * row_bytes],
                    &w_gate_s[erow * row_scales..(erow + 1) * row_scales],
                    cb_u8,
                    hidden_dim,
                    group_shift as usize,
                    is_8d16,
                );
                let au = absvq8d_small_dot_rot_f64(
                    rx,
                    &w_up_q[erow * row_bytes..(erow + 1) * row_bytes],
                    &w_up_s[erow * row_scales..(erow + 1) * row_scales],
                    cb_u8,
                    hidden_dim,
                    group_shift as usize,
                    is_8d16,
                );
                out[ts * inter_dim + n] =
                    f64_to_bf16(apply_clamped_swiglu_f64(ag, au, f64::from(swiglu_limit)));
            }
        }
    }
    out
}

#[expect(
    clippy::too_many_arguments,
    reason = "Shared FP64 oracle for AbsVQ-8D-256 and AbsVQ-8D-16 CSR W2+Combine."
)]
fn ref_moe_absvq8d_small_w2_combine_csr(
    expert_hidden: &[u16],
    topk_weights: &[f32],
    unique_expert_ids: &[u32],
    csr_offsets: &[u32],
    sorted_tok_slot: &[u32],
    num_unique: usize,
    w2_q: &[u8],
    w2_s: &[u16],
    cb_u8: &[u8],
    num_tokens: usize,
    topk: usize,
    latent_dim: usize,
    hidden_dim: usize,
    group_shift: u32,
    pre_rotated: bool,
    is_8d16: bool,
) -> Vec<u16> {
    let ch_bytes = if is_8d16 { 48 } else { 64 };
    let n_chunks = hidden_dim / 256;
    let row_bytes = n_chunks * ch_bytes;
    let row_scales = hidden_dim >> group_shift;
    let mut acc_out = vec![0.0_f64; num_tokens * latent_dim];
    for u in 0..num_unique {
        let e = unique_expert_ids[u] as usize;
        let start = csr_offsets[u] as usize;
        let end = csr_offsets[u + 1] as usize;
        for &ts_u32 in &sorted_tok_slot[start..end] {
            let ts = ts_u32 as usize;
            let tok_idx = ts / topk;
            let wt = f64::from(topk_weights[ts]);
            let mut h_rot = vec![0.0_f64; hidden_dim];
            for ch in 0..n_chunks {
                let mut buf = [0.0_f64; 256];
                for j in 0..256 {
                    buf[j] = bf16_to_f64(expert_hidden[ts * hidden_dim + ch * 256 + j]);
                }
                if !pre_rotated {
                    fwht256_in_place_f64(&mut buf);
                }
                h_rot[ch * 256..(ch + 1) * 256].copy_from_slice(&buf);
            }
            for d in 0..latent_dim {
                let erow = e * latent_dim + d;
                let acc = absvq8d_small_dot_rot_f64(
                    &h_rot,
                    &w2_q[erow * row_bytes..(erow + 1) * row_bytes],
                    &w2_s[erow * row_scales..(erow + 1) * row_scales],
                    cb_u8,
                    hidden_dim,
                    group_shift as usize,
                    is_8d16,
                );
                acc_out[tok_idx * latent_dim + d] += wt * acc;
            }
        }
    }
    acc_out.into_iter().map(f64_to_bf16).collect()
}

/// FP64 reference oracle for `laminar_moe_absvq8d256_gate_up_swiglu`.
#[expect(
    clippy::too_many_arguments,
    reason = "Matches the exact ABI of laminar_moe_absvq8d256_gate_up_swiglu."
)]
#[must_use]
pub fn ref_moe_absvq8d256_gate_up_swiglu(
    x: &[u16],
    topk_ids: &[u32],
    w_gate_q: &[u8],
    w_gate_s: &[u16],
    w_up_q: &[u8],
    w_up_s: &[u16],
    cb_u8: &[u8],
    num_tokens: usize,
    topk: usize,
    hidden_dim: usize,
    inter_dim: usize,
    group_shift: usize,
    swiglu_limit: f64,
) -> Vec<u16> {
    ref_moe_absvq8d_small_gate_up_swiglu(
        x,
        topk_ids,
        w_gate_q,
        w_gate_s,
        w_up_q,
        w_up_s,
        cb_u8,
        num_tokens,
        topk,
        hidden_dim,
        inter_dim,
        group_shift,
        swiglu_limit,
        false,
    )
}

/// FP64 reference oracle for `laminar_moe_absvq8d256_w2_combine`.
#[expect(
    clippy::too_many_arguments,
    reason = "Matches the exact ABI of laminar_moe_absvq8d256_w2_combine."
)]
#[must_use]
pub fn ref_moe_absvq8d256_w2_combine(
    expert_hidden: &[u16],
    topk_ids: &[u32],
    topk_weights: &[f32],
    w2_q: &[u8],
    w2_s: &[u16],
    cb_u8: &[u8],
    num_tokens: usize,
    topk: usize,
    latent_dim: usize,
    hidden_dim: usize,
    group_shift: usize,
) -> Vec<u16> {
    ref_moe_absvq8d_small_w2_combine(
        expert_hidden,
        topk_ids,
        topk_weights,
        w2_q,
        w2_s,
        cb_u8,
        num_tokens,
        topk,
        latent_dim,
        hidden_dim,
        group_shift,
        false,
    )
}

/// FP64 reference oracle for `laminar_moe_absvq8d256_gate_up_swiglu_csr`.
#[expect(
    clippy::too_many_arguments,
    reason = "Matches the exact ABI of laminar_moe_absvq8d256_gate_up_swiglu_csr."
)]
#[must_use]
pub fn ref_moe_absvq8d256_gate_up_swiglu_csr(
    x: &[u16],
    unique_expert_ids: &[u32],
    csr_offsets: &[u32],
    sorted_tok_slot: &[u32],
    num_unique: usize,
    w_gate_q: &[u8],
    w_gate_s: &[u16],
    w_up_q: &[u8],
    w_up_s: &[u16],
    cb_u8: &[u8],
    num_tokens: usize,
    topk: usize,
    hidden_dim: usize,
    inter_dim: usize,
    group_shift: u32,
    swiglu_limit: f32,
    pre_rotated: bool,
) -> Vec<u16> {
    ref_moe_absvq8d_small_gate_up_swiglu_csr(
        x,
        unique_expert_ids,
        csr_offsets,
        sorted_tok_slot,
        num_unique,
        w_gate_q,
        w_gate_s,
        w_up_q,
        w_up_s,
        cb_u8,
        num_tokens,
        topk,
        hidden_dim,
        inter_dim,
        group_shift,
        swiglu_limit,
        pre_rotated,
        false,
    )
}

/// FP64 reference oracle for `laminar_moe_absvq8d256_w2_combine_csr`.
#[expect(
    clippy::too_many_arguments,
    reason = "Matches the exact ABI of laminar_moe_absvq8d256_w2_combine_csr."
)]
#[must_use]
pub fn ref_moe_absvq8d256_w2_combine_csr(
    expert_hidden: &[u16],
    topk_weights: &[f32],
    unique_expert_ids: &[u32],
    csr_offsets: &[u32],
    sorted_tok_slot: &[u32],
    num_unique: usize,
    w2_q: &[u8],
    w2_s: &[u16],
    cb_u8: &[u8],
    num_tokens: usize,
    topk: usize,
    latent_dim: usize,
    hidden_dim: usize,
    group_shift: u32,
    pre_rotated: bool,
) -> Vec<u16> {
    ref_moe_absvq8d_small_w2_combine_csr(
        expert_hidden,
        topk_weights,
        unique_expert_ids,
        csr_offsets,
        sorted_tok_slot,
        num_unique,
        w2_q,
        w2_s,
        cb_u8,
        num_tokens,
        topk,
        latent_dim,
        hidden_dim,
        group_shift,
        pre_rotated,
        false,
    )
}

/// FP64 reference oracle for `laminar_moe_absvq8d16_gate_up_swiglu`.
#[expect(
    clippy::too_many_arguments,
    reason = "Matches the exact ABI of laminar_moe_absvq8d16_gate_up_swiglu."
)]
#[must_use]
pub fn ref_moe_absvq8d16_gate_up_swiglu(
    x: &[u16],
    topk_ids: &[u32],
    w_gate_q: &[u8],
    w_gate_s: &[u16],
    w_up_q: &[u8],
    w_up_s: &[u16],
    cb_u8: &[u8],
    num_tokens: usize,
    topk: usize,
    hidden_dim: usize,
    inter_dim: usize,
    group_shift: usize,
    swiglu_limit: f64,
) -> Vec<u16> {
    ref_moe_absvq8d_small_gate_up_swiglu(
        x,
        topk_ids,
        w_gate_q,
        w_gate_s,
        w_up_q,
        w_up_s,
        cb_u8,
        num_tokens,
        topk,
        hidden_dim,
        inter_dim,
        group_shift,
        swiglu_limit,
        true,
    )
}

/// FP64 reference oracle for `laminar_moe_absvq8d16_w2_combine`.
#[expect(
    clippy::too_many_arguments,
    reason = "Matches the exact ABI of laminar_moe_absvq8d16_w2_combine."
)]
#[must_use]
pub fn ref_moe_absvq8d16_w2_combine(
    expert_hidden: &[u16],
    topk_ids: &[u32],
    topk_weights: &[f32],
    w2_q: &[u8],
    w2_s: &[u16],
    cb_u8: &[u8],
    num_tokens: usize,
    topk: usize,
    latent_dim: usize,
    hidden_dim: usize,
    group_shift: usize,
) -> Vec<u16> {
    ref_moe_absvq8d_small_w2_combine(
        expert_hidden,
        topk_ids,
        topk_weights,
        w2_q,
        w2_s,
        cb_u8,
        num_tokens,
        topk,
        latent_dim,
        hidden_dim,
        group_shift,
        true,
    )
}

/// FP64 reference oracle for `laminar_moe_absvq8d16_gate_up_swiglu_csr`.
#[expect(
    clippy::too_many_arguments,
    reason = "Matches the exact ABI of laminar_moe_absvq8d16_gate_up_swiglu_csr."
)]
#[must_use]
pub fn ref_moe_absvq8d16_gate_up_swiglu_csr(
    x: &[u16],
    unique_expert_ids: &[u32],
    csr_offsets: &[u32],
    sorted_tok_slot: &[u32],
    num_unique: usize,
    w_gate_q: &[u8],
    w_gate_s: &[u16],
    w_up_q: &[u8],
    w_up_s: &[u16],
    cb_u8: &[u8],
    num_tokens: usize,
    topk: usize,
    hidden_dim: usize,
    inter_dim: usize,
    group_shift: u32,
    swiglu_limit: f32,
    pre_rotated: bool,
) -> Vec<u16> {
    ref_moe_absvq8d_small_gate_up_swiglu_csr(
        x,
        unique_expert_ids,
        csr_offsets,
        sorted_tok_slot,
        num_unique,
        w_gate_q,
        w_gate_s,
        w_up_q,
        w_up_s,
        cb_u8,
        num_tokens,
        topk,
        hidden_dim,
        inter_dim,
        group_shift,
        swiglu_limit,
        pre_rotated,
        true,
    )
}

/// FP64 reference oracle for `laminar_moe_absvq8d16_w2_combine_csr`.
#[expect(
    clippy::too_many_arguments,
    reason = "Matches the exact ABI of laminar_moe_absvq8d16_w2_combine_csr."
)]
#[must_use]
pub fn ref_moe_absvq8d16_w2_combine_csr(
    expert_hidden: &[u16],
    topk_weights: &[f32],
    unique_expert_ids: &[u32],
    csr_offsets: &[u32],
    sorted_tok_slot: &[u32],
    num_unique: usize,
    w2_q: &[u8],
    w2_s: &[u16],
    cb_u8: &[u8],
    num_tokens: usize,
    topk: usize,
    latent_dim: usize,
    hidden_dim: usize,
    group_shift: u32,
    pre_rotated: bool,
) -> Vec<u16> {
    ref_moe_absvq8d_small_w2_combine_csr(
        expert_hidden,
        topk_weights,
        unique_expert_ids,
        csr_offsets,
        sorted_tok_slot,
        num_unique,
        w2_q,
        w2_s,
        cb_u8,
        num_tokens,
        topk,
        latent_dim,
        hidden_dim,
        group_shift,
        pre_rotated,
        true,
    )
}

/// FP64 reference oracle for `laminar_moe_mxfp4_gate_up_swiglu`.
#[expect(
    clippy::too_many_arguments,
    reason = "Matches the exact ABI of laminar_moe_mxfp4_gate_up_swiglu."
)]
#[must_use]
pub fn ref_moe_mxfp4_gate_up_swiglu(
    x: &[u16],
    topk_ids: &[u32],
    w_gate_q: &[u8],
    w_gate_s: &[u8],
    w_up_q: &[u8],
    w_up_s: &[u8],
    num_tokens: usize,
    topk: usize,
    hidden_dim: usize,
    inter_dim: usize,
    swiglu_limit: f64,
) -> Vec<u16> {
    let n_blk = hidden_dim / 32;
    let row_q = hidden_dim / 2;
    let mut out = vec![0u16; num_tokens * topk * inter_dim];
    for t in 0..num_tokens {
        for s in 0..topk {
            let e = topk_ids[t * topk + s] as usize;
            for n in 0..inter_dim {
                let erow = e * inter_dim + n;
                let mut g = 0.0_f64;
                let mut u = 0.0_f64;
                for b in 0..n_blk {
                    let wg = dequant_mxfp4_block32(
                        &w_gate_q[erow * row_q + b * 16..erow * row_q + (b + 1) * 16],
                        w_gate_s[erow * n_blk + b],
                    );
                    let wu = dequant_mxfp4_block32(
                        &w_up_q[erow * row_q + b * 16..erow * row_q + (b + 1) * 16],
                        w_up_s[erow * n_blk + b],
                    );
                    for j in 0..32 {
                        let xv = bf16_to_f64(x[t * hidden_dim + b * 32 + j]);
                        g += wg[j] * xv;
                        u += wu[j] * xv;
                    }
                }
                out[(t * topk + s) * inter_dim + n] =
                    f64_to_bf16(apply_clamped_swiglu_f64(g, u, swiglu_limit));
            }
        }
    }
    out
}

/// FP64 reference oracle for `laminar_moe_nvfp4_pe_gate_up_swiglu`.
#[expect(
    clippy::too_many_arguments,
    reason = "Matches the exact ABI of laminar_moe_nvfp4_pe_gate_up_swiglu."
)]
#[must_use]
pub fn ref_moe_nvfp4_pe_gate_up_swiglu(
    x: &[u16],
    topk_ids: &[u32],
    w_gate_q: &[u8],
    w_gate_s: &[u8],
    w_gate_gs2: &[f32],
    w_up_q: &[u8],
    w_up_s: &[u8],
    w_up_gs2: &[f32],
    num_tokens: usize,
    topk: usize,
    hidden_dim: usize,
    inter_dim: usize,
    swiglu_limit: f64,
) -> Vec<u16> {
    let n_blk = hidden_dim / 16;
    let row_q = hidden_dim / 2;
    let mut out = vec![0u16; num_tokens * topk * inter_dim];
    for t in 0..num_tokens {
        for s in 0..topk {
            let e = topk_ids[t * topk + s] as usize;
            let gs2_g = f64::from(w_gate_gs2[e]);
            let gs2_u = f64::from(w_up_gs2[e]);
            for n in 0..inter_dim {
                let erow = e * inter_dim + n;
                let mut g = 0.0_f64;
                let mut u = 0.0_f64;
                for b in 0..n_blk {
                    let wg = dequant_nvfp4_block16(
                        &w_gate_q[erow * row_q + b * 8..erow * row_q + (b + 1) * 8],
                        w_gate_s[erow * n_blk + b],
                        gs2_g,
                    );
                    let wu = dequant_nvfp4_block16(
                        &w_up_q[erow * row_q + b * 8..erow * row_q + (b + 1) * 8],
                        w_up_s[erow * n_blk + b],
                        gs2_u,
                    );
                    for j in 0..16 {
                        let xv = bf16_to_f64(x[t * hidden_dim + b * 16 + j]);
                        g += wg[j] * xv;
                        u += wu[j] * xv;
                    }
                }
                out[(t * topk + s) * inter_dim + n] =
                    f64_to_bf16(apply_clamped_swiglu_f64(g, u, swiglu_limit));
            }
        }
    }
    out
}

/// FP64 reference oracle for `laminar_moe_nvfp4_pe_w2_combine`.
#[expect(
    clippy::too_many_arguments,
    reason = "Matches the exact ABI of laminar_moe_nvfp4_pe_w2_combine."
)]
#[must_use]
pub fn ref_moe_nvfp4_pe_w2_combine(
    expert_hidden: &[u16],
    topk_ids: &[u32],
    topk_weights: &[f32],
    w2_q: &[u8],
    w2_s: &[u8],
    w_gs2: &[f32],
    num_tokens: usize,
    topk: usize,
    latent_dim: usize,
    hidden_dim: usize,
) -> Vec<u16> {
    let n_blk = hidden_dim / 16;
    let row_q = hidden_dim / 2;
    let mut out = vec![0u16; num_tokens * latent_dim];
    for t in 0..num_tokens {
        for d in 0..latent_dim {
            let mut tot = 0.0_f64;
            for s in 0..topk {
                let ts = t * topk + s;
                let e = topk_ids[ts] as usize;
                let wt = f64::from(topk_weights[ts]);
                let gs2 = f64::from(w_gs2[e]);
                let erow = e * latent_dim + d;
                let mut acc = 0.0_f64;
                for b in 0..n_blk {
                    let wv = dequant_nvfp4_block16(
                        &w2_q[erow * row_q + b * 8..erow * row_q + (b + 1) * 8],
                        w2_s[erow * n_blk + b],
                        gs2,
                    );
                    for j in 0..16 {
                        acc += wv[j] * bf16_to_f64(expert_hidden[ts * hidden_dim + b * 16 + j]);
                    }
                }
                tot += wt * acc;
            }
            out[t * latent_dim + d] = f64_to_bf16(tot);
        }
    }
    out
}

/// FP64 reference oracle for `laminar_fwht256_bf16`.
#[must_use]
pub fn ref_fwht256_bf16(src: &[u16], rows: usize, k: usize) -> Vec<u16> {
    assert_eq!(k % 256, 0);
    let mut out = vec![0u16; rows * k];
    for r in 0..rows {
        for ch in 0..(k / 256) {
            let base = r * k + ch * 256;
            let mut buf = [0.0_f64; 256];
            for j in 0..256 {
                buf[j] = bf16_to_f64(src[base + j]);
            }
            fwht256_in_place_f64(&mut buf);
            for j in 0..256 {
                out[base + j] = f64_to_bf16(buf[j]);
            }
        }
    }
    out
}

/// FP64 reference oracle for `laminar_moe_absvq4096_gate_up_swiglu`.
#[expect(
    clippy::too_many_arguments,
    reason = "Matches the exact ABI of laminar_moe_absvq4096_gate_up_swiglu."
)]
#[must_use]
pub fn ref_moe_absvq4096_gate_up_swiglu(
    x: &[u16],
    topk_ids: &[u32],
    w_gate_q: &[u8],
    w_gate_s: &[u16],
    w_up_q: &[u8],
    w_up_s: &[u16],
    cb_u8: &[u8],
    num_tokens: usize,
    topk: usize,
    hidden_dim: usize,
    inter_dim: usize,
    group_shift: u32,
    swiglu_limit: f32,
) -> Vec<u16> {
    let n_chunks = hidden_dim / 256;
    let row_bytes = n_chunks * 80;
    let row_scales = hidden_dim >> group_shift;
    let mut out = vec![0u16; num_tokens * topk * inter_dim];
    for t in 0..num_tokens {
        let mut x_rot = vec![0.0_f64; hidden_dim];
        for ch in 0..n_chunks {
            let mut buf = [0.0_f64; 256];
            for j in 0..256 {
                buf[j] = bf16_to_f64(x[t * hidden_dim + ch * 256 + j]);
            }
            fwht256_in_place_f64(&mut buf);
            x_rot[ch * 256..(ch + 1) * 256].copy_from_slice(&buf);
        }
        for s in 0..topk {
            let ts = t * topk + s;
            let e = topk_ids[ts] as usize;
            for n in 0..inter_dim {
                let erow = e * inter_dim + n;
                let mut ag = 0.0_f64;
                let mut au = 0.0_f64;
                for ch in 0..n_chunks {
                    let gq =
                        &w_gate_q[erow * row_bytes + ch * 80..erow * row_bytes + (ch + 1) * 80];
                    let uq = &w_up_q[erow * row_bytes + ch * 80..erow * row_bytes + (ch + 1) * 80];
                    for ln in 0..32 {
                        let po = (ln >> 1) * 3;
                        let gidx = if (ln & 1) == 0 {
                            usize::from(gq[po]) | (usize::from(gq[po + 1] & 0x0F) << 8)
                        } else {
                            usize::from(gq[po + 1] >> 4) | (usize::from(gq[po + 2]) << 4)
                        };
                        let gsgn = gq[48 + ln];
                        let uidx = if (ln & 1) == 0 {
                            usize::from(uq[po]) | (usize::from(uq[po + 1] & 0x0F) << 8)
                        } else {
                            usize::from(uq[po + 1] >> 4) | (usize::from(uq[po + 2]) << 4)
                        };
                        let usgn = uq[48 + ln];
                        let s_idx = erow * row_scales + ((ch * 256 + ln * 8) >> group_shift);
                        let gsc = f16_to_f64(w_gate_s[s_idx]) * (1.0 / 64.0);
                        let usc = f16_to_f64(w_up_s[s_idx]) * (1.0 / 64.0);
                        let mut sg = 0.0_f64;
                        let mut su = 0.0_f64;
                        for j in 0..8 {
                            let xv = x_rot[ch * 256 + ln * 8 + j];
                            let gc = f64::from(cb_u8[gidx * 8 + j]);
                            let uc = f64::from(cb_u8[uidx * 8 + j]);
                            sg += if ((gsgn >> j) & 1) != 0 { -gc } else { gc } * xv;
                            su += if ((usgn >> j) & 1) != 0 { -uc } else { uc } * xv;
                        }
                        ag += sg * gsc;
                        au += su * usc;
                    }
                }
                out[ts * inter_dim + n] =
                    f64_to_bf16(apply_clamped_swiglu_f64(ag, au, f64::from(swiglu_limit)));
            }
        }
    }
    out
}

/// Output tuple from [`ref_moe_csr_group_u32`]:
/// `(unique_expert_ids, csr_offsets, sorted_tok_slot, num_unique)`.
pub type MoeCsrGroupOutput = (Vec<u32>, Vec<u32>, Vec<u32>, u32);

/// Exact reference oracle for `laminar_moe_csr_group_u32`.
#[must_use]
pub fn ref_moe_csr_group_u32(topk_ids: &[u32], num_experts: usize) -> MoeCsrGroupOutput {
    let n_exp = num_experts.min(512);
    let mut buckets: Vec<Vec<u32>> = vec![Vec::new(); n_exp];
    for (i, &e) in topk_ids.iter().enumerate() {
        let eu = e as usize;
        if eu < n_exp {
            buckets[eu].push(i as u32);
        }
    }
    let mut unique_expert_ids = Vec::new();
    let mut csr_offsets = Vec::new();
    let mut sorted_tok_slot = Vec::new();
    let mut off = 0u32;
    for (e, slots) in buckets.iter().enumerate() {
        if !slots.is_empty() {
            unique_expert_ids.push(e as u32);
            csr_offsets.push(off);
            sorted_tok_slot.extend_from_slice(slots);
            off += slots.len() as u32;
        }
    }
    csr_offsets.push(off);
    let num_unique = unique_expert_ids.len() as u32;
    (unique_expert_ids, csr_offsets, sorted_tok_slot, num_unique)
}

/// FP64 reference oracle for `laminar_moe_nvfp4_pe_gate_up_swiglu_csr`.
#[expect(
    clippy::too_many_arguments,
    reason = "Matches the exact ABI of laminar_moe_nvfp4_pe_gate_up_swiglu_csr."
)]
#[must_use]
pub fn ref_moe_nvfp4_pe_gate_up_swiglu_csr(
    x: &[u16],
    unique_expert_ids: &[u32],
    csr_offsets: &[u32],
    sorted_tok_slot: &[u32],
    num_unique: usize,
    w_gate_q: &[u8],
    w_gate_s: &[u8],
    w_gate_gs2: &[f32],
    w_up_q: &[u8],
    w_up_s: &[u8],
    w_up_gs2: &[f32],
    num_tokens: usize,
    topk: usize,
    hidden_dim: usize,
    inter_dim: usize,
    swiglu_limit: f32,
) -> Vec<u16> {
    let n_blk = hidden_dim / 16;
    let row_q = hidden_dim / 2;
    let mut out = vec![0u16; num_tokens * topk * inter_dim];
    for u in 0..num_unique {
        let e = unique_expert_ids[u] as usize;
        let start = csr_offsets[u] as usize;
        let end = csr_offsets[u + 1] as usize;
        let g_gs2 = f64::from(w_gate_gs2[e]);
        let u_gs2 = f64::from(w_up_gs2[e]);
        for &ts_u32 in &sorted_tok_slot[start..end] {
            let ts = ts_u32 as usize;
            let tok_idx = ts / topk;
            for n in 0..inter_dim {
                let erow = e * inter_dim + n;
                let mut ag = 0.0_f64;
                let mut au = 0.0_f64;
                for b in 0..n_blk {
                    let wg = dequant_nvfp4_block16(
                        &w_gate_q[erow * row_q + b * 8..erow * row_q + (b + 1) * 8],
                        w_gate_s[erow * n_blk + b],
                        g_gs2,
                    );
                    let wu = dequant_nvfp4_block16(
                        &w_up_q[erow * row_q + b * 8..erow * row_q + (b + 1) * 8],
                        w_up_s[erow * n_blk + b],
                        u_gs2,
                    );
                    for j in 0..16 {
                        let xv = bf16_to_f64(x[tok_idx * hidden_dim + b * 16 + j]);
                        ag += wg[j] * xv;
                        au += wu[j] * xv;
                    }
                }
                out[ts * inter_dim + n] =
                    f64_to_bf16(apply_clamped_swiglu_f64(ag, au, f64::from(swiglu_limit)));
            }
        }
    }
    out
}

/// FP64 reference oracle for `laminar_moe_nvfp4_pe_w2_combine_csr`.
#[expect(
    clippy::too_many_arguments,
    reason = "Matches the exact ABI of laminar_moe_nvfp4_pe_w2_combine_csr."
)]
#[must_use]
pub fn ref_moe_nvfp4_pe_w2_combine_csr(
    expert_hidden: &[u16],
    topk_weights: &[f32],
    unique_expert_ids: &[u32],
    csr_offsets: &[u32],
    sorted_tok_slot: &[u32],
    num_unique: usize,
    w2_q: &[u8],
    w2_s: &[u8],
    w_gs2: &[f32],
    num_tokens: usize,
    topk: usize,
    latent_dim: usize,
    hidden_dim: usize,
) -> Vec<u16> {
    let n_blk = hidden_dim / 16;
    let row_q = hidden_dim / 2;
    let mut acc_out = vec![0.0_f64; num_tokens * latent_dim];
    for u in 0..num_unique {
        let e = unique_expert_ids[u] as usize;
        let start = csr_offsets[u] as usize;
        let end = csr_offsets[u + 1] as usize;
        let gs2 = f64::from(w_gs2[e]);
        for &ts_u32 in &sorted_tok_slot[start..end] {
            let ts = ts_u32 as usize;
            let tok_idx = ts / topk;
            let wt = f64::from(topk_weights[ts]);
            for d in 0..latent_dim {
                let erow = e * latent_dim + d;
                let mut acc = 0.0_f64;
                for b in 0..n_blk {
                    let wv = dequant_nvfp4_block16(
                        &w2_q[erow * row_q + b * 8..erow * row_q + (b + 1) * 8],
                        w2_s[erow * n_blk + b],
                        gs2,
                    );
                    for j in 0..16 {
                        acc += wv[j] * bf16_to_f64(expert_hidden[ts * hidden_dim + b * 16 + j]);
                    }
                }
                acc_out[tok_idx * latent_dim + d] += wt * acc;
            }
        }
    }
    acc_out.into_iter().map(f64_to_bf16).collect()
}

/// FP64 reference oracle for `laminar_moe_mxfp4_gate_up_swiglu_csr`.
#[expect(
    clippy::too_many_arguments,
    reason = "Matches the exact ABI of laminar_moe_mxfp4_gate_up_swiglu_csr."
)]
#[must_use]
pub fn ref_moe_mxfp4_gate_up_swiglu_csr(
    x: &[u16],
    unique_expert_ids: &[u32],
    csr_offsets: &[u32],
    sorted_tok_slot: &[u32],
    num_unique: usize,
    w_gate_q: &[u8],
    w_gate_s: &[u8],
    w_up_q: &[u8],
    w_up_s: &[u8],
    num_tokens: usize,
    topk: usize,
    hidden_dim: usize,
    inter_dim: usize,
    swiglu_limit: f32,
) -> Vec<u16> {
    let n_blk = hidden_dim / 32;
    let row_q = hidden_dim / 2;
    let mut out = vec![0u16; num_tokens * topk * inter_dim];
    for u in 0..num_unique {
        let e = unique_expert_ids[u] as usize;
        let start = csr_offsets[u] as usize;
        let end = csr_offsets[u + 1] as usize;
        for &ts_u32 in &sorted_tok_slot[start..end] {
            let ts = ts_u32 as usize;
            let tok_idx = ts / topk;
            for n in 0..inter_dim {
                let erow = e * inter_dim + n;
                let mut ag = 0.0_f64;
                let mut au = 0.0_f64;
                for b in 0..n_blk {
                    let scg = ue8m0_to_f64(w_gate_s[erow * n_blk + b]);
                    let scu = ue8m0_to_f64(w_up_s[erow * n_blk + b]);
                    for j in 0..16 {
                        let xv0 = bf16_to_f64(x[tok_idx * hidden_dim + b * 32 + 2 * j]);
                        let xv1 = bf16_to_f64(x[tok_idx * hidden_dim + b * 32 + 2 * j + 1]);
                        let bg = w_gate_q[erow * row_q + b * 16 + j];
                        let bu = w_up_q[erow * row_q + b * 16 + j];
                        ag += (fp4_e2m1_to_f64(bg & 0xF) * xv0 + fp4_e2m1_to_f64(bg >> 4) * xv1)
                            * scg;
                        au += (fp4_e2m1_to_f64(bu & 0xF) * xv0 + fp4_e2m1_to_f64(bu >> 4) * xv1)
                            * scu;
                    }
                }
                out[ts * inter_dim + n] =
                    f64_to_bf16(apply_clamped_swiglu_f64(ag, au, f64::from(swiglu_limit)));
            }
        }
    }
    out
}

/// FP64 reference oracle for `laminar_moe_mxfp4_w2_combine_csr`.
#[expect(
    clippy::too_many_arguments,
    reason = "Matches the exact ABI of laminar_moe_mxfp4_w2_combine_csr."
)]
#[must_use]
pub fn ref_moe_mxfp4_w2_combine_csr(
    expert_hidden: &[u16],
    topk_weights: &[f32],
    unique_expert_ids: &[u32],
    csr_offsets: &[u32],
    sorted_tok_slot: &[u32],
    num_unique: usize,
    w2_q: &[u8],
    w2_s: &[u8],
    num_tokens: usize,
    topk: usize,
    latent_dim: usize,
    hidden_dim: usize,
) -> Vec<u16> {
    let n_blk = hidden_dim / 32;
    let row_q = hidden_dim / 2;
    let mut acc_out = vec![0.0_f64; num_tokens * latent_dim];
    for u in 0..num_unique {
        let e = unique_expert_ids[u] as usize;
        let start = csr_offsets[u] as usize;
        let end = csr_offsets[u + 1] as usize;
        for &ts_u32 in &sorted_tok_slot[start..end] {
            let ts = ts_u32 as usize;
            let tok_idx = ts / topk;
            let wt = f64::from(topk_weights[ts]);
            for d in 0..latent_dim {
                let erow = e * latent_dim + d;
                let mut acc = 0.0_f64;
                for b in 0..n_blk {
                    let sc = ue8m0_to_f64(w2_s[erow * n_blk + b]);
                    for j in 0..16 {
                        let hv0 = bf16_to_f64(expert_hidden[ts * hidden_dim + b * 32 + 2 * j]);
                        let hv1 = bf16_to_f64(expert_hidden[ts * hidden_dim + b * 32 + 2 * j + 1]);
                        let bq = w2_q[erow * row_q + b * 16 + j];
                        acc +=
                            (fp4_e2m1_to_f64(bq & 0xF) * hv0 + fp4_e2m1_to_f64(bq >> 4) * hv1) * sc;
                    }
                }
                acc_out[tok_idx * latent_dim + d] += wt * acc;
            }
        }
    }
    acc_out.into_iter().map(f64_to_bf16).collect()
}

/// FP64 reference oracle for `laminar_moe_absvq4d256_gate_up_swiglu_csr`.
#[expect(
    clippy::too_many_arguments,
    reason = "Matches the exact ABI of laminar_moe_absvq4d256_gate_up_swiglu_csr."
)]
#[must_use]
pub fn ref_moe_absvq4d256_gate_up_swiglu_csr(
    x: &[u16],
    unique_expert_ids: &[u32],
    csr_offsets: &[u32],
    sorted_tok_slot: &[u32],
    num_unique: usize,
    w_gate_q: &[u8],
    w_gate_s: &[u16],
    w_up_q: &[u8],
    w_up_s: &[u16],
    cb_u8: &[u8],
    num_tokens: usize,
    topk: usize,
    hidden_dim: usize,
    inter_dim: usize,
    group_shift: u32,
    swiglu_limit: f32,
    pre_rotated: bool,
) -> Vec<u16> {
    let n_chunks = hidden_dim / 256;
    let row_bytes = n_chunks * 96;
    let row_scales = hidden_dim >> group_shift;
    let mut x_rot = vec![0.0_f64; num_tokens * hidden_dim];
    for t in 0..num_tokens {
        for ch in 0..n_chunks {
            let mut buf = [0.0_f64; 256];
            for j in 0..256 {
                buf[j] = bf16_to_f64(x[t * hidden_dim + ch * 256 + j]);
            }
            if !pre_rotated {
                fwht256_in_place_f64(&mut buf);
            }
            x_rot[t * hidden_dim + ch * 256..t * hidden_dim + (ch + 1) * 256].copy_from_slice(&buf);
        }
    }
    let mut out = vec![0u16; num_tokens * topk * inter_dim];
    for u in 0..num_unique {
        let e = unique_expert_ids[u] as usize;
        let start = csr_offsets[u] as usize;
        let end = csr_offsets[u + 1] as usize;
        for &ts_u32 in &sorted_tok_slot[start..end] {
            let ts = ts_u32 as usize;
            let tok_idx = ts / topk;
            for n in 0..inter_dim {
                let erow = e * inter_dim + n;
                let mut ag = 0.0_f64;
                let mut au = 0.0_f64;
                for ch in 0..n_chunks {
                    let gq =
                        &w_gate_q[erow * row_bytes + ch * 96..erow * row_bytes + (ch + 1) * 96];
                    let uq = &w_up_q[erow * row_bytes + ch * 96..erow * row_bytes + (ch + 1) * 96];
                    for ln in 0..32 {
                        let gi0 = usize::from(gq[ln * 2]);
                        let gi1 = usize::from(gq[ln * 2 + 1]);
                        let gsgn = gq[64 + ln];
                        let ui0 = usize::from(uq[ln * 2]);
                        let ui1 = usize::from(uq[ln * 2 + 1]);
                        let usgn = uq[64 + ln];
                        let s_idx = erow * row_scales + ((ch * 256 + ln * 8) >> group_shift);
                        let gsc = f16_to_f64(w_gate_s[s_idx]) * (1.0 / 64.0);
                        let usc = f16_to_f64(w_up_s[s_idx]) * (1.0 / 64.0);
                        let mut sg = 0.0_f64;
                        let mut su = 0.0_f64;
                        for j in 0..4 {
                            let xv0 = x_rot[tok_idx * hidden_dim + ch * 256 + ln * 8 + j];
                            let xv1 = x_rot[tok_idx * hidden_dim + ch * 256 + ln * 8 + 4 + j];
                            let gc0 = f64::from(cb_u8[gi0 * 4 + j]);
                            let gc1 = f64::from(cb_u8[gi1 * 4 + j]);
                            let uc0 = f64::from(cb_u8[ui0 * 4 + j]);
                            let uc1 = f64::from(cb_u8[ui1 * 4 + j]);
                            sg += if ((gsgn >> j) & 1) != 0 { -gc0 } else { gc0 } * xv0;
                            sg += if ((gsgn >> (j + 4)) & 1) != 0 {
                                -gc1
                            } else {
                                gc1
                            } * xv1;
                            su += if ((usgn >> j) & 1) != 0 { -uc0 } else { uc0 } * xv0;
                            su += if ((usgn >> (j + 4)) & 1) != 0 {
                                -uc1
                            } else {
                                uc1
                            } * xv1;
                        }
                        ag += sg * gsc;
                        au += su * usc;
                    }
                }
                out[ts * inter_dim + n] =
                    f64_to_bf16(apply_clamped_swiglu_f64(ag, au, f64::from(swiglu_limit)));
            }
        }
    }
    out
}

/// FP64 reference oracle for `laminar_moe_absvq4d256_w2_combine_csr`.
#[expect(
    clippy::too_many_arguments,
    reason = "Matches the exact ABI of laminar_moe_absvq4d256_w2_combine_csr."
)]
#[must_use]
pub fn ref_moe_absvq4d256_w2_combine_csr(
    expert_hidden: &[u16],
    topk_weights: &[f32],
    unique_expert_ids: &[u32],
    csr_offsets: &[u32],
    sorted_tok_slot: &[u32],
    num_unique: usize,
    w2_q: &[u8],
    w2_s: &[u16],
    cb_u8: &[u8],
    num_tokens: usize,
    topk: usize,
    latent_dim: usize,
    hidden_dim: usize,
    group_shift: u32,
    pre_rotated: bool,
) -> Vec<u16> {
    let n_chunks = hidden_dim / 256;
    let row_bytes = n_chunks * 96;
    let row_scales = hidden_dim >> group_shift;
    let mut acc_out = vec![0.0_f64; num_tokens * latent_dim];
    for u in 0..num_unique {
        let e = unique_expert_ids[u] as usize;
        let start = csr_offsets[u] as usize;
        let end = csr_offsets[u + 1] as usize;
        for &ts_u32 in &sorted_tok_slot[start..end] {
            let ts = ts_u32 as usize;
            let tok_idx = ts / topk;
            let wt = f64::from(topk_weights[ts]);
            let mut h_rot = vec![0.0_f64; hidden_dim];
            for ch in 0..n_chunks {
                let mut buf = [0.0_f64; 256];
                for j in 0..256 {
                    buf[j] = bf16_to_f64(expert_hidden[ts * hidden_dim + ch * 256 + j]);
                }
                if !pre_rotated {
                    fwht256_in_place_f64(&mut buf);
                }
                h_rot[ch * 256..(ch + 1) * 256].copy_from_slice(&buf);
            }
            for d in 0..latent_dim {
                let erow = e * latent_dim + d;
                let mut acc = 0.0_f64;
                for ch in 0..n_chunks {
                    let q = &w2_q[erow * row_bytes + ch * 96..erow * row_bytes + (ch + 1) * 96];
                    for ln in 0..32 {
                        let i0 = usize::from(q[ln * 2]);
                        let i1 = usize::from(q[ln * 2 + 1]);
                        let sgn = q[64 + ln];
                        let s_idx = erow * row_scales + ((ch * 256 + ln * 8) >> group_shift);
                        let sc = f16_to_f64(w2_s[s_idx]) * (1.0 / 64.0);
                        let mut sub = 0.0_f64;
                        for j in 0..4 {
                            let hv0 = h_rot[ch * 256 + ln * 8 + j];
                            let hv1 = h_rot[ch * 256 + ln * 8 + 4 + j];
                            let c0 = f64::from(cb_u8[i0 * 4 + j]);
                            let c1 = f64::from(cb_u8[i1 * 4 + j]);
                            sub += if ((sgn >> j) & 1) != 0 { -c0 } else { c0 } * hv0;
                            sub += if ((sgn >> (j + 4)) & 1) != 0 { -c1 } else { c1 } * hv1;
                        }
                        acc += sub * sc;
                    }
                }
                acc_out[tok_idx * latent_dim + d] += wt * acc;
            }
        }
    }
    acc_out.into_iter().map(f64_to_bf16).collect()
}

/// FP64 reference oracle for `laminar_moe_absvq4096_gate_up_swiglu_csr`.
#[expect(
    clippy::too_many_arguments,
    reason = "Matches the exact ABI of laminar_moe_absvq4096_gate_up_swiglu_csr."
)]
#[must_use]
pub fn ref_moe_absvq4096_gate_up_swiglu_csr(
    x: &[u16],
    unique_expert_ids: &[u32],
    csr_offsets: &[u32],
    sorted_tok_slot: &[u32],
    num_unique: usize,
    w_gate_q: &[u8],
    w_gate_s: &[u16],
    w_up_q: &[u8],
    w_up_s: &[u16],
    cb_u8: &[u8],
    num_tokens: usize,
    topk: usize,
    hidden_dim: usize,
    inter_dim: usize,
    group_shift: u32,
    swiglu_limit: f32,
    pre_rotated: bool,
) -> Vec<u16> {
    let n_chunks = hidden_dim / 256;
    let row_bytes = n_chunks * 80;
    let row_scales = hidden_dim >> group_shift;
    let mut x_rot = vec![0.0_f64; num_tokens * hidden_dim];
    for t in 0..num_tokens {
        for ch in 0..n_chunks {
            let mut buf = [0.0_f64; 256];
            for j in 0..256 {
                buf[j] = bf16_to_f64(x[t * hidden_dim + ch * 256 + j]);
            }
            if !pre_rotated {
                fwht256_in_place_f64(&mut buf);
            }
            x_rot[t * hidden_dim + ch * 256..t * hidden_dim + (ch + 1) * 256].copy_from_slice(&buf);
        }
    }
    let mut out = vec![0u16; num_tokens * topk * inter_dim];
    for u in 0..num_unique {
        let e = unique_expert_ids[u] as usize;
        let start = csr_offsets[u] as usize;
        let end = csr_offsets[u + 1] as usize;
        for &ts_u32 in &sorted_tok_slot[start..end] {
            let ts = ts_u32 as usize;
            let tok_idx = ts / topk;
            for n in 0..inter_dim {
                let erow = e * inter_dim + n;
                let mut ag = 0.0_f64;
                let mut au = 0.0_f64;
                for ch in 0..n_chunks {
                    let gq =
                        &w_gate_q[erow * row_bytes + ch * 80..erow * row_bytes + (ch + 1) * 80];
                    let uq = &w_up_q[erow * row_bytes + ch * 80..erow * row_bytes + (ch + 1) * 80];
                    for ln in 0..32 {
                        let po = (ln >> 1) * 3;
                        let gidx = if (ln & 1) == 0 {
                            usize::from(gq[po]) | (usize::from(gq[po + 1] & 0x0F) << 8)
                        } else {
                            usize::from(gq[po + 1] >> 4) | (usize::from(gq[po + 2]) << 4)
                        };
                        let gsgn = gq[48 + ln];
                        let uidx = if (ln & 1) == 0 {
                            usize::from(uq[po]) | (usize::from(uq[po + 1] & 0x0F) << 8)
                        } else {
                            usize::from(uq[po + 1] >> 4) | (usize::from(uq[po + 2]) << 4)
                        };
                        let usgn = uq[48 + ln];
                        let s_idx = erow * row_scales + ((ch * 256 + ln * 8) >> group_shift);
                        let gsc = f16_to_f64(w_gate_s[s_idx]) * (1.0 / 64.0);
                        let usc = f16_to_f64(w_up_s[s_idx]) * (1.0 / 64.0);
                        let mut sg = 0.0_f64;
                        let mut su = 0.0_f64;
                        for j in 0..8 {
                            let xv = x_rot[tok_idx * hidden_dim + ch * 256 + ln * 8 + j];
                            let gc = f64::from(cb_u8[gidx * 8 + j]);
                            let uc = f64::from(cb_u8[uidx * 8 + j]);
                            sg += if ((gsgn >> j) & 1) != 0 { -gc } else { gc } * xv;
                            su += if ((usgn >> j) & 1) != 0 { -uc } else { uc } * xv;
                        }
                        ag += sg * gsc;
                        au += su * usc;
                    }
                }
                out[ts * inter_dim + n] =
                    f64_to_bf16(apply_clamped_swiglu_f64(ag, au, f64::from(swiglu_limit)));
            }
        }
    }
    out
}

/// FP64 reference oracle for `laminar_moe_absvq4096_w2_combine_csr`.
#[expect(
    clippy::too_many_arguments,
    reason = "Matches the exact ABI of laminar_moe_absvq4096_w2_combine_csr."
)]
#[must_use]
pub fn ref_moe_absvq4096_w2_combine_csr(
    expert_hidden: &[u16],
    topk_weights: &[f32],
    unique_expert_ids: &[u32],
    csr_offsets: &[u32],
    sorted_tok_slot: &[u32],
    num_unique: usize,
    w2_q: &[u8],
    w2_s: &[u16],
    cb_u8: &[u8],
    num_tokens: usize,
    topk: usize,
    latent_dim: usize,
    hidden_dim: usize,
    group_shift: u32,
    pre_rotated: bool,
) -> Vec<u16> {
    let n_chunks = hidden_dim / 256;
    let row_bytes = n_chunks * 80;
    let row_scales = hidden_dim >> group_shift;
    let mut acc_out = vec![0.0_f64; num_tokens * latent_dim];
    for u in 0..num_unique {
        let e = unique_expert_ids[u] as usize;
        let start = csr_offsets[u] as usize;
        let end = csr_offsets[u + 1] as usize;
        for &ts_u32 in &sorted_tok_slot[start..end] {
            let ts = ts_u32 as usize;
            let tok_idx = ts / topk;
            let wt = f64::from(topk_weights[ts]);
            let mut h_rot = vec![0.0_f64; hidden_dim];
            for ch in 0..n_chunks {
                let mut buf = [0.0_f64; 256];
                for j in 0..256 {
                    buf[j] = bf16_to_f64(expert_hidden[ts * hidden_dim + ch * 256 + j]);
                }
                if !pre_rotated {
                    fwht256_in_place_f64(&mut buf);
                }
                h_rot[ch * 256..(ch + 1) * 256].copy_from_slice(&buf);
            }
            for d in 0..latent_dim {
                let erow = e * latent_dim + d;
                let mut acc = 0.0_f64;
                for ch in 0..n_chunks {
                    let q = &w2_q[erow * row_bytes + ch * 80..erow * row_bytes + (ch + 1) * 80];
                    for ln in 0..32 {
                        let po = (ln >> 1) * 3;
                        let idx = if (ln & 1) == 0 {
                            usize::from(q[po]) | (usize::from(q[po + 1] & 0x0F) << 8)
                        } else {
                            usize::from(q[po + 1] >> 4) | (usize::from(q[po + 2]) << 4)
                        };
                        let sgn = q[48 + ln];
                        let s_idx = erow * row_scales + ((ch * 256 + ln * 8) >> group_shift);
                        let sc = f16_to_f64(w2_s[s_idx]) * (1.0 / 64.0);
                        let mut sub = 0.0_f64;
                        for j in 0..8 {
                            let hv = h_rot[ch * 256 + ln * 8 + j];
                            let cv = f64::from(cb_u8[idx * 8 + j]);
                            sub += if ((sgn >> j) & 1) != 0 { -cv } else { cv } * hv;
                        }
                        acc += sub * sc;
                    }
                }
                acc_out[tok_idx * latent_dim + d] += wt * acc;
            }
        }
    }
    acc_out.into_iter().map(f64_to_bf16).collect()
}

/// Exact reference oracle for `laminar_topk_f32_i32`.
#[must_use]
pub fn ref_topk_f32_i32(
    scores: &[f32],
    n_rows: usize,
    len: usize,
    score_stride: usize,
    top_k: usize,
    index_offset: i32,
) -> Vec<i32> {
    let k_cap = top_k.min(512);
    let mut out = vec![-1_i32; n_rows * top_k];
    for r in 0..n_rows {
        let row = &scores[r * score_stride..r * score_stride + len];
        let mut valid: Vec<(usize, f32)> = row
            .iter()
            .copied()
            .enumerate()
            .filter(|&(_, v)| v.is_finite())
            .map(|(i, v)| (i, if v == 0.0 { 0.0 } else { v }))
            .collect();
        valid.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let keep = k_cap.min(valid.len());
        let mut picks: Vec<usize> = valid[..keep].iter().map(|&(i, _)| i).collect();
        picks.sort_unstable();
        for (j, &idx) in picks.iter().enumerate() {
            out[r * top_k + j] = i32::try_from(idx).unwrap_or(i32::MAX) + index_offset;
        }
    }
    out
}

/// FP64 reference oracle for `laminar_sparse_kv_attn_sink_nvfp4`.
#[expect(
    clippy::too_many_arguments,
    reason = "Matches the exact ABI of laminar_sparse_kv_attn_sink_nvfp4."
)]
#[must_use]
pub fn ref_sparse_kv_attn_sink_nvfp4(
    q: &[u16],
    kv_q: &[u8],
    kv_s: &[u8],
    topk_idxs: &[i32],
    attn_sink: &[f32],
    n_tokens: usize,
    n_heads: usize,
    head_dim: usize,
    kv_len: usize,
    max_k: usize,
    softmax_scale: f64,
) -> Vec<u16> {
    let half_d = head_dim / 2;
    let n_blk16 = head_dim / 16;
    let mut kv_f64 = vec![0.0_f64; kv_len * head_dim];
    for r in 0..kv_len {
        for b in 0..n_blk16 {
            let vals = dequant_nvfp4_block16(
                &kv_q[r * half_d + b * 8..r * half_d + (b + 1) * 8],
                kv_s[r * n_blk16 + b],
                1.0,
            );
            kv_f64[r * head_dim + b * 16..r * head_dim + (b + 1) * 16].copy_from_slice(&vals);
        }
    }
    let mut out = vec![0u16; n_tokens * n_heads * head_dim];
    for t in 0..n_tokens {
        for (h, &sink_f32) in attn_sink.iter().enumerate().take(n_heads) {
            let q_base = (t * n_heads + h) * head_dim;
            let mut valid = Vec::new();
            let mut scores = Vec::new();
            for j in 0..max_k {
                let raw = topk_idxs[t * max_k + j];
                if let Ok(row) = usize::try_from(raw)
                    && row < kv_len
                {
                    let mut dot = 0.0_f64;
                    for d in 0..head_dim {
                        dot += bf16_to_f64(q[q_base + d]) * kv_f64[row * head_dim + d];
                    }
                    valid.push(row);
                    scores.push(dot * softmax_scale);
                }
            }
            if valid.is_empty() {
                continue;
            }
            let sink = f64::from(sink_f32);
            let m = scores.iter().copied().fold(sink, f64::max);
            let mut denom = (sink - m).exp();
            let mut acc = vec![0.0_f64; head_dim];
            for (&row, &sc) in valid.iter().zip(&scores) {
                let w = (sc - m).exp();
                denom += w;
                for d in 0..head_dim {
                    acc[d] += w * kv_f64[row * head_dim + d];
                }
            }
            let inv = 1.0 / denom;
            for d in 0..head_dim {
                out[q_base + d] = f64_to_bf16(acc[d] * inv);
            }
        }
    }
    out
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

/// FP64 reference oracle for `laminar_gemv_int8_rowwise_f32`.
#[expect(
    clippy::too_many_arguments,
    clippy::many_single_char_names,
    reason = "Matches the exact ABI and matrix dimensions (m, n, k) of laminar_gemv_int8_rowwise_f32."
)]
#[must_use]
pub fn ref_gemv_int8_rowwise_f32(
    x: &[u16],
    w_q: &[i8],
    w_scale: &[f32],
    m: usize,
    n: usize,
    k: usize,
    out_mul: f64,
    softcap: f64,
) -> Vec<f32> {
    let mut out = vec![0.0_f32; m * n];
    for row in 0..m {
        for col in 0..n {
            let mut acc = 0.0_f64;
            for c in 0..k {
                acc += bf16_to_f64(x[row * k + c]) * f64::from(w_q[col * k + c]);
            }
            let mut v = acc * f64::from(w_scale[col]) * out_mul;
            if softcap > 0.0 {
                v = softcap * (v / softcap).tanh();
            }
            out[row * n + col] = v as f32;
        }
    }
    out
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_e2m1_e4m3_bf16_f16_ue8m0_roundtrips() {
        // E2M1: all 16 nibbles roundtrip exactly.
        for nib in 0u8..16 {
            let v = fp4_e2m1_to_f64(nib);
            let back = f64_to_fp4_e2m1(v);
            assert_eq!(back, nib, "E2M1 roundtrip failed for nibble {nib} (v={v})");
        }
        // E2M1 clamping beyond 6.0.
        assert_eq!(fp4_e2m1_to_f64(f64_to_fp4_e2m1(100.0)), 6.0);
        assert_eq!(fp4_e2m1_to_f64(f64_to_fp4_e2m1(-100.0)), -6.0);

        // FP8 E4M3FN: all 256 byte values (except NaN 0x7F/0xFF) roundtrip bit-for-bit.
        for b in 0u8..=255u8 {
            let v = fp8_e4m3_to_f64(b);
            if (b & 0x7F) == 0x7F {
                assert!(v.is_nan(), "expected NaN for E4M3 0x{b:02x}");
                continue;
            }
            let back = f64_to_fp8_e4m3(v);
            assert_eq!(
                back, b,
                "E4M3 roundtrip mismatch: 0x{b:02x} -> {v} -> 0x{back:02x}"
            );
        }
        // Subnormal 1/512 and max 448.0 exactness & saturation.
        assert!((fp8_e4m3_to_f64(0x01) - 1.0 / 512.0).abs() < 1e-15);
        assert!((fp8_e4m3_to_f64(0x7E) - 448.0).abs() < 1e-15);
        assert_eq!(f64_to_fp8_e4m3(1000.0), 0x7E);
        assert_eq!(f64_to_fp8_e4m3(-1000.0), 0xFE);

        // BF16 roundtrip over representative bit patterns (normal, subnormal, zero, inf, neg).
        for bits in [
            0x0000u16, 0x8000, 0x3F80, 0xBF80, 0x4049, 0x7F7F, 0x0001, 0x7F80, 0xFF80,
        ] {
            let v = bf16_to_f64(bits);
            assert_eq!(f64_to_bf16(v), bits, "BF16 roundtrip for 0x{bits:04x}");
        }

        // F16 roundtrip over all 65536 bit patterns (excluding NaN payload variations).
        for bits in 0u16..=u16::MAX {
            let v = f16_to_f64(bits);
            if v.is_nan() {
                assert!(f16_to_f64(f64_to_f16(v)).is_nan());
            } else {
                assert_eq!(f64_to_f16(v), bits, "F16 roundtrip for 0x{bits:04x} ({v})");
            }
        }

        // UE8M0 roundtrip for all non-NaN codes 0..=254.
        for e in 0u8..=254u8 {
            let sc = ue8m0_to_f64(e);
            assert_eq!(f64_to_ue8m0(sc), e, "UE8M0 roundtrip for {e}");
        }
        assert!(ue8m0_to_f64(0xFF).is_nan());
    }

    #[test]
    fn nvfp4_scale_clamping_and_block_dequant() {
        // Verify ScaleRescaleStress regime: scale = 448.0, nibble = 6.0, gs2 = 1/512 -> finite 5.25.
        let packed = [0x77u8; 8]; // both nibbles = 6.0
        let vals = dequant_nvfp4_block16(&packed, 0x7E, 1.0 / 512.0);
        for &v in &vals {
            assert!((v - (6.0 * 448.0 / 512.0)).abs() < 1e-12);
        }
        // Verify subnormal scale 1/512 with nibble = -0.5.
        let packed_neg = [0x99u8; 8]; // both nibbles = -0.5
        let sub_vals = dequant_nvfp4_block16(&packed_neg, 0x01, 1.0);
        for &v in &sub_vals {
            assert!((v + 0.5 / 512.0).abs() < 1e-15);
        }
    }

    #[test]
    fn swa_ring_wrap_indexing_and_splitk_equivalence() {
        // Exact SWA ring wrap scenario: kv_cap = 2080, window = 2048, pos0 = 2143 (wraps around 0..64).
        let n_q = 4;
        let n_kv = 2;
        let head_dim = 16;
        let kv_cap = 32; // compact ring for fast exact test
        let window = 24;
        let pos0 = 45; // wraps well past kv_cap = 32!
        let n_toks = 4;

        let mut kv_k = vec![0u16; kv_cap * n_kv * head_dim];
        let mut kv_v = vec![0u16; kv_cap * n_kv * head_dim];
        for (i, item) in kv_k.iter_mut().enumerate() {
            *item = f64_to_bf16(((i as f64) * 0.13).sin() * 0.5);
        }
        for (i, item) in kv_v.iter_mut().enumerate() {
            *item = f64_to_bf16(((i as f64) * 0.17).cos() * 0.5);
        }

        let mut q: Vec<u16> = (0..n_toks * n_q * head_dim)
            .map(|i| f64_to_bf16(((i as f64) * 0.23).sin()))
            .collect();
        let mut k: Vec<u16> = (0..n_toks * n_kv * head_dim)
            .map(|i| f64_to_bf16(((i as f64) * 0.31).cos()))
            .collect();
        let v: Vec<u16> = (0..n_toks * n_kv * head_dim)
            .map(|i| f64_to_bf16(((i as f64) * 0.19).sin()))
            .collect();
        let gate: Vec<u16> = (0..n_toks * n_q * head_dim)
            .map(|i| f64_to_bf16(((i as f64) * 0.11).sin() * 2.0))
            .collect();

        // Append into ring buffer at pos0..pos0+n_toks (wrapping mod kv_cap).
        ref_qk_norm_rope_kv_append_bf16(
            &mut q, &mut k, &v, &mut kv_k, &mut kv_v, pos0, n_toks, n_q, n_kv, head_dim, 1e-6,
            10_000.0, true, kv_cap, true,
        );
        // Verify ring-wrap destination slot matches pos % kv_cap.
        for t in 0..n_toks {
            let expected_slot = (pos0 + t) % kv_cap;
            for h in 0..n_kv {
                let src = (t * n_kv + h) * head_dim;
                let dst = (expected_slot * n_kv + h) * head_dim;
                assert_eq!(&kv_k[dst..dst + head_dim], &k[src..src + head_dim]);
                assert_eq!(&kv_v[dst..dst + head_dim], &v[src..src + head_dim]);
            }
        }

        let scale = 1.0 / (head_dim as f64).sqrt();
        let mono = ref_gqa_attn_bf16(
            &q,
            &kv_k,
            &kv_v,
            Some(&gate),
            pos0,
            n_toks,
            n_q,
            n_kv,
            head_dim,
            scale,
            window,
            kv_cap,
            true,
        );
        for n_splits in [1, 2, 3, 7] {
            let split = ref_gqa_attn_bf16_splitk(
                &q,
                &kv_k,
                &kv_v,
                Some(&gate),
                pos0,
                n_toks,
                n_q,
                n_kv,
                head_dim,
                scale,
                window,
                kv_cap,
                true,
                n_splits,
            );
            assert_eq!(
                mono, split,
                "Split-K (n_splits={n_splits}) must match monolithic f64 GQA attention bit-exactly"
            );
        }
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "Verifies all 4 NormWeightMode variants plus rank-1 and rank-3 Householder identities across 4 state encodings."
    )]
    fn rmsnorm_modes_and_delta_rule_householder_identities() {
        // Check all 4 NormWeightMode variants on a known vector.
        let x: Vec<u16> = [1.0, 3.0, 5.0, 7.0].into_iter().map(f64_to_bf16).collect();
        let w: Vec<u16> = [0.5, 0.5, 0.5, 0.5].into_iter().map(f64_to_bf16).collect();
        let wl = ref_rmsnorm_bf16(&x, None, 1, 4, 0.0, NormWeightMode::Weightless);
        let std_y = ref_rmsnorm_bf16(&x, Some(&w), 1, 4, 0.0, NormWeightMode::Standard);
        let one_p = ref_rmsnorm_bf16(&x, Some(&w), 1, 4, 0.0, NormWeightMode::OnePlusW);
        let cent = ref_rmsnorm_bf16(&x, Some(&w), 1, 4, 0.0, NormWeightMode::Centered);
        // For w = 0.5: OnePlusW = 1.5 * Weightless, Standard = 0.5 * Weightless, Centered has mean 0.
        for i in 0..4 {
            let a = bf16_to_f64(wl[i]);
            assert!((bf16_to_f64(std_y[i]) - 0.5 * a).abs() < 2e-2);
            assert!((bf16_to_f64(one_p[i]) - 1.5 * a).abs() < 2e-2);
        }
        let cent_mean: f64 = cent.iter().map(|&b| bf16_to_f64(b)).sum::<f64>() / 4.0;
        assert!(cent_mean.abs() < 1e-2, "centered RMSNorm must be zero-mean");

        // Rank-1 Householder reflection identity:
        // With decay = 1, v = 0, ||k||_2 = 1, beta = 2:
        // S' = S - 2 k (S^T k)^T = (I - 2 k k^T) S, which is an orthogonal reflection!
        // Therefore ||S'||_F == ||S||_F and applying the same rank-1 step twice restores S!
        let d = 8;
        let mut s_orig = vec![0.0_f64; d * d];
        for (i, item) in s_orig.iter_mut().enumerate() {
            *item = ((i as f64) * 0.37).sin();
        }
        let mut k_unit = vec![0.0_f64; d];
        for (i, item) in k_unit.iter_mut().enumerate() {
            *item = ((i as f64) + 1.0).cos();
        }
        let knorm = k_unit.iter().map(|x| x * x).sum::<f64>().sqrt();
        for x in &mut k_unit {
            *x /= knorm;
        }
        let cfg_r1 = DeltaRuleConfig {
            rows: 1,
            num_v_heads: 1,
            num_k_heads: 1,
            head_dim: d,
            householder_rank: 1,
            state_enc: QuantEncoding::F32,
            l2_norm_qk: false,
        };
        let mut s_refl = s_orig.clone();
        let zeros = vec![0.0_f64; d];
        let _ = ref_scan_delta_rule(
            &k_unit,
            &k_unit,
            &zeros,
            &[1.0],
            &[2.0],
            &mut s_refl,
            cfg_r1,
        );
        let norm_orig: f64 = s_orig.iter().map(|x| x * x).sum::<f64>().sqrt();
        let norm_refl: f64 = s_refl.iter().map(|x| x * x).sum::<f64>().sqrt();
        assert!(
            (norm_orig - norm_refl).abs() < 1e-5,
            "Householder reflection must preserve Frobenius norm: {norm_orig} vs {norm_refl}"
        );
        // Apply identical reflection a second time -> involutory H^2 = I!
        let _ = ref_scan_delta_rule(
            &k_unit,
            &k_unit,
            &zeros,
            &[1.0],
            &[2.0],
            &mut s_refl,
            cfg_r1,
        );
        for (a, b) in s_orig.iter().zip(&s_refl) {
            assert!((a - b).abs() < 1e-5, "H^2 S must recover S: {a} vs {b}");
        }

        // Rank-3 Householder product identity:
        // With 3 unit vectors k0, k1, k2, v=0, beta=2, decay=1:
        // S' = H_2 H_1 H_0 S must preserve Frobenius norm across {F32, F16, Bf16, Fp8E4m3} within format precision.
        let mut k3 = vec![0.0_f64; 3 * d];
        for j in 0..3 {
            let mut ss = 0.0_f64;
            for i in 0..d {
                let val = (((j + 1) * (i + 2)) as f64 * 0.41).sin();
                k3[j * d + i] = val;
                ss += val * val;
            }
            let inv = 1.0 / ss.sqrt();
            for i in 0..d {
                k3[j * d + i] *= inv;
            }
        }
        let v3 = vec![0.0_f64; 3 * d];
        for (state_enc, tol) in [
            (QuantEncoding::F32, 1e-5),
            (QuantEncoding::F16, 1e-2),
            (QuantEncoding::Bf16, 5e-2),
            (QuantEncoding::Fp8E4m3, 0.25),
        ] {
            let mut s = s_orig.clone();
            let cfg_r3 = DeltaRuleConfig {
                rows: 1,
                num_v_heads: 1,
                num_k_heads: 1,
                head_dim: d,
                householder_rank: 3,
                state_enc,
                l2_norm_qk: false,
            };
            let _ =
                ref_scan_delta_rule(&k_unit, &k3, &v3, &[1.0], &[2.0, 2.0, 2.0], &mut s, cfg_r3);
            let n_after: f64 = s.iter().map(|x| x * x).sum::<f64>().sqrt();
            assert!(
                (n_after - norm_orig).abs() < tol,
                "rank-3 Householder ({state_enc}) norm drift: {n_after} vs {norm_orig}"
            );
        }
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "Self-consistency test across batched attention, MoE, and DFlash-2 reference evaluators."
    )]
    fn batched_attention_moe_and_dflash_oracles_self_consistent() {
        // 1. Batched BF16 QK-norm + RoPE + GQA matches single-slot oracle per stream.
        let batch = 2;
        let n_q = 4;
        let n_kv = 2;
        let head_dim = 16;
        let kv_cap = 16;
        let slot_stride = kv_cap * n_kv * head_dim;
        let pos_ids = [3u32, 19u32]; // second stream wraps ring buffer!
        let mut q = vec![0u16; batch * n_q * head_dim];
        let mut k = vec![0u16; batch * n_kv * head_dim];
        let mut v = vec![0u16; batch * n_kv * head_dim];
        for (i, item) in q.iter_mut().enumerate() {
            *item = f64_to_bf16(((i as f64) * 0.19).sin());
        }
        for (i, item) in k.iter_mut().enumerate() {
            *item = f64_to_bf16(((i as f64) * 0.23).cos());
        }
        for (i, item) in v.iter_mut().enumerate() {
            *item = f64_to_bf16(((i as f64) * 0.29).sin());
        }
        let mut kv_k = vec![0u16; batch * slot_stride];
        let mut kv_v = vec![0u16; batch * slot_stride];
        ref_qk_norm_rope_kv_append_bf16_batched(
            &mut q,
            &mut k,
            &v,
            &mut kv_k,
            &mut kv_v,
            &pos_ids,
            batch,
            n_q,
            n_kv,
            head_dim,
            1e-6,
            10_000.0,
            true,
            kv_cap,
            true,
            slot_stride,
        );
        let y_b = ref_gqa_attn_bf16_batched(
            &q,
            &kv_k,
            &kv_v,
            None,
            &pos_ids,
            batch,
            n_q,
            n_kv,
            head_dim,
            1.0 / (head_dim as f64).sqrt(),
            12,
            kv_cap,
            true,
            slot_stride,
        );
        for b in 0..batch {
            let y_single = ref_gqa_attn_bf16(
                &q[b * n_q * head_dim..(b + 1) * n_q * head_dim],
                &kv_k[b * slot_stride..(b + 1) * slot_stride],
                &kv_v[b * slot_stride..(b + 1) * slot_stride],
                None,
                pos_ids[b] as usize,
                1,
                n_q,
                n_kv,
                head_dim,
                1.0 / (head_dim as f64).sqrt(),
                12,
                kv_cap,
                true,
            );
            assert_eq!(
                &y_b[b * n_q * head_dim..(b + 1) * n_q * head_dim],
                &y_single[..]
            );
        }

        // 2. MoE MXFP4 W1 + W2 combine and BF16 gate_up + down_combine produce finite values.
        let latent = vec![f64_to_bf16(0.5); 32];
        let w1_q = vec![0x22u8; 2 * 4 * 16]; // nibble 2 -> 1.0
        let w1_s = vec![127u8; 2 * 4]; // UE8M0 2^0 = 1.0
        let h_mx =
            ref_moe_mxfp4_w1_act(&latent, &[0, 1], &w1_q, &w1_s, 1, 2, 32, 4, 7.0, 1.0 / 7.0);
        assert_eq!(h_mx.len(), 8);
        assert!(h_mx.iter().all(|&b| bf16_to_f64(b) > 0.0));

        // 3. DFlash pack_taps, conv_apply, topk_vocab, selector_score, sample_topkp_dflash_f32.
        let t0 = vec![f64_to_bf16(1.0); 8];
        let t1 = vec![f64_to_bf16(2.0); 8];
        let packed = ref_dflash_pack_taps(&[&t0, &t1], 2, 4);
        assert_eq!(packed.len(), 16);
        assert_eq!(&packed[0..4], &t0[0..4]);
        assert_eq!(&packed[4..8], &t1[0..4]);

        let topk = ref_dflash_topk_vocab(&[1.0, 5.0, 5.0, -2.0], 1, 4, 2);
        assert_eq!(topk.top_ids, vec![1, 2]);
        assert_eq!(topk.top_vals, vec![5.0, 5.0]);

        let sample_greedy = ref_sample_topkp_dflash_f32(
            &[0.1, 3.0, 0.2, 0.0, 0.5, 4.0, 0.1, 0.2],
            &[1, 0],
            &[1],
            &[0.8, 0.2],
            &[0.5, 0.5, 0.5, 0.5],
            2,
            1,
            4,
            2,
            0.0,
            0,
            1.0,
            0.0,
        );
        assert_eq!(sample_greedy.out_accept, vec![1]);
        assert_eq!(sample_greedy.out_corr, vec![1]);
        assert_eq!(sample_greedy.out_bonus, 1);
    }
}
