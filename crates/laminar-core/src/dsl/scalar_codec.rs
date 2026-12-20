//! Exact IEEE-754 / OCP bit-level scalar conversion and block-dequantization helpers.
//!
//! Always compiled into `laminar-core` (even without the `reference-eval` feature) so
//! `eval_block_ir`, `codec_proofs`, and `laminar-runtime::cpu_rust` share a single exact
//! implementation without pulling in the full `reference_eval` kernel oracle suite.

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
