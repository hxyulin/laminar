//! Automatic numerical parity and dtype/bitwidth-aware edge-case verification for GPU kernels.
//!
//! Provides a unified parametric [`NumberFormat`] algebra covering:
//! - Standard IEEE / ML floats (`F32`, `F16`, `Bf16`, `Fp8E4m3`, `Fp8E5m2`, `Fp4E2m1`, `Tf32`)
//!   AND arbitrary custom floating-point formats (`Float { exp_bits, mant_bits, has_inf, has_nan, bias }`).
//! - Standard AND arbitrary-bitwidth signed/unsigned integers (`Int { bits: 1..=64, signed }`),
//!   automatically bit-packed for sub-byte formats (`i4`, `u4`, `i2`, etc.).
//! - Unsigned power-of-two exponent scales (`UE8M0` for OCP `MXFP8`).
//! - Exhaustive LUT codebook indices (`LutCode { index_bits }`, e.g., `HINT4XL`).
//!
//! For every competing tactic during empirical autotuning:
//! 1. Synthesizes deterministic **NormalRandom** and **EdgeCases** (and optional **NonFinite**)
//!    device buffers tailored to each parameter's [`NumberFormat`].
//! 2. Poisons output buffers before launch (`0xA5`) so unwritten output lanes are caught immediately.
//! 3. Captures the reference tactic's output buffers as an oracle and verifies every competing
//!    tactic's outputs element-by-element (`max_abs_err`, `max_rel_err`, `cosine_similarity`,
//!    strict `NaN`/`Inf` agreement, and first failing index).

use std::fmt;

use laminar_core::dsl::QuantEncoding;
use serde::{Deserialize, Serialize};

/// Unified parametric numerical format descriptor supporting standard types, arbitrary
/// integer/float bitwidths, power-of-two exponent scales, and LUT codebooks.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum NumberFormat {
    /// IEEE-like or custom floating-point format with `1` sign bit + `exp_bits` + `mant_bits`.
    Float {
        /// Exponent bit count (e.g. `8` for f32/bf16, `5` for f16/e5m2, `4` for e4m3, `2` for e2m1).
        exp_bits: u8,
        /// Explicit significand/mantissa bit count (e.g. `23` for f32, `10` for f16, `7` for bf16, `3` for e4m3, `1` for e2m1).
        mant_bits: u8,
        /// Whether the all-ones exponent encodes `±Inf` (true for IEEE/bf16/e5m2, false for OCP e4m3fn/e2m1).
        has_inf: bool,
        /// Whether NaN encodings exist (true for IEEE/e4m3fn, false for e2m1).
        has_nan: bool,
        /// Optional custom exponent bias (`None` defaults to `(1 << (exp_bits - 1)) - 1`).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        bias: Option<i32>,
    },
    /// Signed (two's-complement) or unsigned integer of arbitrary bitwidth `1..=64`.
    Int {
        /// Total bitwidth (`1..=64`, e.g. `2`, `4`, `8`, `16`, `32`, `64`).
        bits: u8,
        /// `true` for signed two's-complement, `false` for unsigned.
        signed: bool,
    },
    /// Unsigned pure-exponent scale format (e.g. OCP `UE8M0`: `bits=8, bias=127`).
    UnsignedExp {
        /// Exponent bitwidth (`1..=16`).
        bits: u8,
        /// Exponent bias (`val = 2^(raw - bias)`).
        bias: i32,
    },
    /// Exhaustive LUT codebook index format (e.g. `HINT4XL` 4-bit code indices `0..16`).
    LutCode {
        /// Codebook index bitwidth (`1..=12`).
        index_bits: u8,
    },
}

impl NumberFormat {
    /// Standard IEEE-754 binary32 (`float`).
    pub const F32: Self = Self::Float {
        exp_bits: 8,
        mant_bits: 23,
        has_inf: true,
        has_nan: true,
        bias: None,
    };

    /// Standard IEEE-754 binary16 (`__half`).
    pub const F16: Self = Self::Float {
        exp_bits: 5,
        mant_bits: 10,
        has_inf: true,
        has_nan: true,
        bias: None,
    };

    /// Brain floating point 16-bit (`__nv_bfloat16`).
    pub const BF16: Self = Self::Float {
        exp_bits: 8,
        mant_bits: 7,
        has_inf: true,
        has_nan: true,
        bias: None,
    };

    /// OCP FP8 E4M3FN (no Inf, `0x7F`/`0xFF` = NaN, max finite = `448.0`).
    pub const FP8_E4M3: Self = Self::Float {
        exp_bits: 4,
        mant_bits: 3,
        has_inf: false,
        has_nan: true,
        bias: None,
    };

    /// OCP FP8 E5M2 (IEEE Inf + NaN).
    pub const FP8_E5M2: Self = Self::Float {
        exp_bits: 5,
        mant_bits: 2,
        has_inf: true,
        has_nan: true,
        bias: None,
    };

    /// NVIDIA NVFP4 E2M1 nibble (no Inf, no NaN, max finite = `6.0`).
    pub const FP4_E2M1: Self = Self::Float {
        exp_bits: 2,
        mant_bits: 1,
        has_inf: false,
        has_nan: false,
        bias: None,
    };

    /// OCP MXFP8 UE8M0 power-of-two scale byte (`2^(raw - 127)`, `0xFF` = NaN).
    pub const UE8M0: Self = Self::UnsignedExp { bits: 8, bias: 127 };

    /// Signed 8-bit integer (`int8_t`).
    pub const I8: Self = Self::Int {
        bits: 8,
        signed: true,
    };
    /// Unsigned 8-bit integer (`uint8_t`).
    pub const U8: Self = Self::Int {
        bits: 8,
        signed: false,
    };
    /// Signed 4-bit integer (`int4`, two's complement `-8..=7`).
    pub const I4: Self = Self::Int {
        bits: 4,
        signed: true,
    };
    /// Unsigned 4-bit integer (`uint4`, `0..=15`).
    pub const U4: Self = Self::Int {
        bits: 4,
        signed: false,
    };
    /// Signed 32-bit integer (`int32_t`).
    pub const I32: Self = Self::Int {
        bits: 32,
        signed: true,
    };
    /// Unsigned 32-bit integer (`uint32_t`).
    pub const U32: Self = Self::Int {
        bits: 32,
        signed: false,
    };
    /// Unsigned 64-bit integer (`uint64_t`).
    pub const U64: Self = Self::Int {
        bits: 64,
        signed: false,
    };

    /// Total storage bitwidth of one logical element.
    #[must_use]
    pub const fn total_bits(self) -> u8 {
        match self {
            Self::Float {
                exp_bits,
                mant_bits,
                ..
            } => 1 + exp_bits + mant_bits,
            Self::Int { bits, .. } | Self::UnsignedExp { bits, .. } => bits,
            Self::LutCode { index_bits } => index_bits,
        }
    }

    /// Exponent bias for floating-point formats (`(1 << (exp_bits - 1)) - 1` unless overridden).
    #[must_use]
    pub const fn effective_bias(self) -> i32 {
        match self {
            Self::Float { exp_bits, bias, .. } => match bias {
                Some(b) => b,
                None => (1i32 << (exp_bits.saturating_sub(1))) - 1,
            },
            Self::UnsignedExp { bias, .. } => bias,
            Self::Int { .. } | Self::LutCode { .. } => 0,
        }
    }

    /// Returns `true` if this format is floating-point or pure-exponent scale.
    #[must_use]
    pub const fn is_floating(self) -> bool {
        matches!(self, Self::Float { .. } | Self::UnsignedExp { .. })
    }

    /// Maps a Laminar [`QuantEncoding`] onto its exact payload [`NumberFormat`].
    #[must_use]
    pub const fn from_quant_encoding(enc: QuantEncoding) -> Self {
        match enc {
            QuantEncoding::F32 => Self::F32,
            QuantEncoding::Bf16 => Self::BF16,
            QuantEncoding::F16 => Self::F16,
            QuantEncoding::Fp8E4m3 | QuantEncoding::Mxfp8 => Self::FP8_E4M3,
            QuantEncoding::Int8 => Self::I8,
            QuantEncoding::Nvfp4 => Self::FP4_E2M1,
            QuantEncoding::Int4G32 => Self::I4,
            QuantEncoding::Int4G64 => Self::U4,
            QuantEncoding::I32 => Self::I32,
            QuantEncoding::U32 => Self::U32,
            QuantEncoding::U64 => Self::U64,
        }
    }

    /// Infers a [`NumberFormat`] from a CUDA C++ pointer parameter declaration & name
    /// (falling back gracefully for raw `.cu` / `Custom` kernels).
    #[must_use]
    pub fn from_cuda_type_and_name(
        cpp_decl: &str,
        param_name: &str,
        primary_enc: QuantEncoding,
    ) -> Self {
        let lower_ty = cpp_decl.to_ascii_lowercase();
        let lower_name = param_name.to_ascii_lowercase();

        if lower_ty.contains("__nv_bfloat16") || lower_ty.contains("bfloat16") {
            return Self::BF16;
        }
        if lower_ty.contains("__half") || lower_ty.contains("half") {
            return Self::F16;
        }
        if lower_ty.contains("__nv_fp8_e5m2") {
            return Self::FP8_E5M2;
        }
        if lower_ty.contains("__nv_fp8") {
            return Self::FP8_E4M3;
        }
        if lower_ty.contains("__nv_fp4") {
            return Self::FP4_E2M1;
        }
        if lower_ty.contains("float") {
            return Self::F32;
        }
        if lower_ty.contains("int8_t") && !lower_ty.contains("uint8_t") {
            return Self::I8;
        }
        if lower_ty.contains("uint8_t") {
            // Distinguish companion scale buffers from packed payload weights.
            if lower_name.contains("scale") || lower_name == "s" || lower_name.ends_with("_s") {
                return match primary_enc {
                    QuantEncoding::Mxfp8 => Self::UE8M0,
                    _ => Self::FP8_E4M3,
                };
            }
            if primary_enc.is_sub_byte() {
                return Self::from_quant_encoding(primary_enc);
            }
            if matches!(primary_enc, QuantEncoding::Fp8E4m3 | QuantEncoding::Mxfp8) {
                return Self::FP8_E4M3;
            }
            return Self::U8;
        }
        if lower_ty.contains("uint64_t") || lower_ty.contains("size_t") {
            return Self::U64;
        }
        if lower_ty.contains("uint32_t") || lower_ty.contains("unsigned") {
            return if primary_enc == QuantEncoding::Int4G64
                && (lower_name == "w" || lower_name.contains("weight"))
            {
                Self::U4
            } else {
                Self::U32
            };
        }
        if lower_ty.contains("int32_t") || lower_ty.contains("int") {
            return Self::I32;
        }
        Self::from_quant_encoding(primary_enc)
    }

    /// Generates canonical edge-case raw bit patterns for this format (in LSB-aligned `u64` words).
    ///
    /// - For any `Float { exp_bits, mant_bits, .. }`: `+0.0`, `-0.0`, `±min_subnormal`,
    ///   `±max_subnormal`, `±min_normal`, `±1.0`, `±(1.0 + 1 ULP)`, `±(1.0 - 1 ULP)`,
    ///   `±moderate_scale` (safe for multi-term dot products), `±max_finite`, and optionally
    ///   `±Inf` / `qNaN` when `include_non_finite` is true.
    /// - For any `Int { bits, signed }`: `0`, `1`, `MIN`, `MIN+1`, `MAX`, `MAX-1`, `-1` (signed),
    ///   midpoint `1 << (bits - 1)`, and alternating `MIN`/`MAX` stress pairs.
    /// - For `UnsignedExp`: `2^0`, `2^-1`, `2^+1`, `2^-4`, `2^+4`, min/max finite exponents.
    /// - For `LutCode`: exhaustive sweep across `0..(1 << index_bits)`.
    #[must_use]
    #[expect(
        clippy::too_many_lines,
        reason = "Generates canonical boundary bit patterns for Float, Int, UnsignedExp, and LutCode formats."
    )]
    pub fn edge_case_bits(self, include_non_finite: bool) -> Vec<u64> {
        match self {
            Self::Float {
                exp_bits,
                mant_bits,
                has_inf,
                has_nan,
                ..
            } => {
                let sign_bit = 1u64 << (u32::from(exp_bits) + u32::from(mant_bits));
                let exp_mask = (1u64 << u32::from(exp_bits)) - 1;
                let mant_mask = (1u64 << u32::from(mant_bits)) - 1;
                let bias = u64::from(self.effective_bias().max(0).cast_unsigned());
                let pack = |neg: bool, e: u64, m: u64| -> u64 {
                    (if neg { sign_bit } else { 0 })
                        | ((e & exp_mask) << u32::from(mant_bits))
                        | (m & mant_mask)
                };

                let max_finite_exp = if has_inf {
                    exp_mask.saturating_sub(1)
                } else {
                    exp_mask
                };
                let max_finite_mant = if !has_inf && has_nan {
                    mant_mask.saturating_sub(1)
                } else {
                    mant_mask
                };

                let mut vals = vec![
                    pack(false, 0, 0),                              // +0.0
                    pack(true, 0, 0),                               // -0.0
                    pack(false, bias, 0),                           // +1.0
                    pack(true, bias, 0),                            // -1.0
                    pack(false, bias, 1.min(mant_mask)),            // +1.0 + 1 ULP
                    pack(true, bias, 1.min(mant_mask)),             // -1.0 - 1 ULP
                    pack(false, bias.saturating_sub(1), mant_mask), // +1.0 - 1 ULP
                    pack(true, bias.saturating_sub(1), mant_mask),  // -1.0 + 1 ULP
                    pack(false, 0, 1.min(mant_mask)),               // +min_subnormal
                    pack(true, 0, 1.min(mant_mask)),                // -min_subnormal
                    pack(false, 0, mant_mask),                      // +max_subnormal
                    pack(true, 0, mant_mask),                       // -max_subnormal
                    pack(false, 1.min(max_finite_exp), 0),          // +min_normal
                    pack(true, 1.min(max_finite_exp), 0),           // -min_normal
                    // Alternating cancellation pair at 2.0 / -2.0 (if representable).
                    pack(false, (bias + 1).min(max_finite_exp), 0),
                    pack(true, (bias + 1).min(max_finite_exp), 0),
                    // Moderate-large value safely below overflow in reductions.
                    pack(
                        false,
                        bias.saturating_add((exp_mask / 4).max(1))
                            .min(max_finite_exp),
                        mant_mask,
                    ),
                    pack(
                        true,
                        bias.saturating_add((exp_mask / 4).max(1))
                            .min(max_finite_exp),
                        mant_mask,
                    ),
                    pack(false, max_finite_exp, max_finite_mant), // +max_finite
                    pack(true, max_finite_exp, max_finite_mant),  // -max_finite
                ];
                if include_non_finite {
                    if has_inf {
                        vals.push(pack(false, exp_mask, 0)); // +Inf
                        vals.push(pack(true, exp_mask, 0)); // -Inf
                    }
                    if has_nan {
                        let qnan_mant = if has_inf {
                            (1u64 << u32::from(mant_bits.saturating_sub(1))).max(1)
                        } else {
                            mant_mask
                        };
                        vals.push(pack(false, exp_mask, qnan_mant)); // qNaN
                    }
                }
                vals
            }
            Self::Int { bits, signed } => {
                let b = bits.clamp(1, 64);
                let mask = if b == 64 {
                    u64::MAX
                } else {
                    (1u64 << u32::from(b)) - 1
                };
                if signed {
                    let sign_bit = 1u64 << u32::from(b - 1);
                    let max_pos = sign_bit - 1;
                    let min_neg = sign_bit; // two's complement MIN (e.g. 0x80 for i8, 0x8 for i4)
                    vec![
                        0,
                        1 & mask,
                        mask,           // -1
                        min_neg & mask, // INT_MIN (asymmetric trap!)
                        max_pos & mask, // INT_MAX
                        min_neg & mask, // alternating MIN/MAX
                        max_pos & mask,
                        min_neg.wrapping_add(1) & mask, // INT_MIN + 1
                        max_pos.saturating_sub(1) & mask, // INT_MAX - 1
                        (sign_bit >> 1) & mask,         // +2^(b-2)
                        mask.wrapping_sub(1) & mask,    // -2
                    ]
                } else {
                    let mid = 1u64 << u32::from(b - 1);
                    vec![
                        0,
                        1 & mask,
                        mask, // UINT_MAX
                        0,    // alternating 0 / MAX
                        mask,
                        mask.saturating_sub(1), // MAX - 1
                        mid & mask,             // midpoint / affine zero-point
                        mid.saturating_sub(1),
                    ]
                }
            }
            Self::UnsignedExp { bits, bias } => {
                let b = bits.clamp(1, 16);
                let mask = (1u64 << u32::from(b)) - 1;
                let max_finite = mask.saturating_sub(1);
                let b_u = u64::from(bias.max(0).cast_unsigned());
                let mut vals = vec![
                    b_u.min(max_finite),                   // 2^0 = 1.0
                    b_u.saturating_sub(1).min(max_finite), // 2^-1 = 0.5
                    b_u.saturating_add(1).min(max_finite), // 2^1 = 2.0
                    b_u.saturating_sub(4).min(max_finite), // 2^-4
                    b_u.saturating_add(4).min(max_finite), // 2^4
                    0,                                     // min exponent
                    max_finite,                            // max finite exponent
                ];
                if include_non_finite {
                    vals.push(mask); // NaN scale
                }
                vals
            }
            Self::LutCode { index_bits } => {
                let count = 1u64 << u32::from(index_bits.clamp(1, 12));
                (0..count).collect()
            }
        }
    }

    /// Decodes a single raw LSB-aligned bit pattern into `f64` for numerical parity comparison.
    #[must_use]
    pub fn decode_to_f64(self, raw: u64) -> f64 {
        match self {
            Self::Float {
                exp_bits,
                mant_bits,
                has_inf,
                has_nan,
                ..
            } => {
                if exp_bits == 8 && mant_bits == 23 && has_inf && has_nan {
                    return f64::from(f32::from_bits(raw as u32));
                }
                if exp_bits == 8 && mant_bits == 7 && has_inf && has_nan {
                    return f64::from(f32::from_bits((raw as u32) << 16));
                }
                let sign_bit = 1u64 << (u32::from(exp_bits) + u32::from(mant_bits));
                let exp_mask = (1u64 << u32::from(exp_bits)) - 1;
                let mant_mask = (1u64 << u32::from(mant_bits)) - 1;
                let neg = (raw & sign_bit) != 0;
                let exp = (raw >> u32::from(mant_bits)) & exp_mask;
                let mant = raw & mant_mask;
                let bias = self.effective_bias();

                let mag = if exp == exp_mask && has_inf {
                    if mant == 0 {
                        f64::INFINITY
                    } else {
                        return f64::NAN;
                    }
                } else if exp == exp_mask && !has_inf && has_nan && mant == mant_mask {
                    return f64::NAN;
                } else if exp == 0 {
                    if mant == 0 {
                        0.0
                    } else {
                        let frac = (mant as f64) / f64::from(1u32 << u32::from(mant_bits));
                        frac * 2.0_f64.powi(1 - bias)
                    }
                } else {
                    let frac = 1.0 + (mant as f64) / f64::from(1u32 << u32::from(mant_bits));
                    frac * 2.0_f64.powi((exp as i32) - bias)
                };
                if neg { -mag } else { mag }
            }
            Self::Int { bits, signed } => {
                let b = bits.clamp(1, 64);
                let mask = if b == 64 {
                    u64::MAX
                } else {
                    (1u64 << u32::from(b)) - 1
                };
                let v = raw & mask;
                if signed {
                    let sign_bit = 1u64 << u32::from(b - 1);
                    if (v & sign_bit) != 0 {
                        let extended = v | !mask;
                        extended.cast_signed() as f64
                    } else {
                        v as f64
                    }
                } else {
                    v as f64
                }
            }
            Self::UnsignedExp { bits, bias } => {
                let b = bits.clamp(1, 16);
                let mask = (1u64 << u32::from(b)) - 1;
                let v = raw & mask;
                if v == mask {
                    f64::NAN
                } else {
                    2.0_f64.powi((v as i32) - bias)
                }
            }
            Self::LutCode { index_bits } => {
                let mask = (1u64 << u32::from(index_bits.clamp(1, 12))) - 1;
                (raw & mask) as f64
            }
        }
    }

    /// Encodes an `f64` value into a raw LSB-aligned bit pattern (used for normal-random synthesis).
    #[must_use]
    #[expect(
        clippy::too_many_lines,
        reason = "Encodes arbitrary Float, Int, UnsignedExp, and LutCode formats with rounding and clamping."
    )]
    pub fn encode_from_f64(self, val: f64) -> u64 {
        match self {
            Self::Float {
                exp_bits,
                mant_bits,
                has_inf,
                has_nan,
                ..
            } => {
                if exp_bits == 8 && mant_bits == 23 && has_inf && has_nan {
                    return u64::from((val as f32).to_bits());
                }
                if exp_bits == 8 && mant_bits == 7 && has_inf && has_nan {
                    // Round-to-nearest-even bf16 from f32.
                    let bits = (val as f32).to_bits();
                    let lsb = (bits >> 16) & 1;
                    let rounded = bits.wrapping_add(0x7FFF + lsb);
                    return u64::from(rounded >> 16);
                }
                let sign_bit = 1u64 << (u32::from(exp_bits) + u32::from(mant_bits));
                let exp_mask = (1u64 << u32::from(exp_bits)) - 1;
                let mant_mask = (1u64 << u32::from(mant_bits)) - 1;
                let bias = self.effective_bias();
                if val.is_nan() {
                    let m = if has_inf {
                        (1u64 << u32::from(mant_bits.saturating_sub(1))).max(1)
                    } else {
                        mant_mask
                    };
                    return (exp_mask << u32::from(mant_bits)) | m;
                }
                let neg = val.is_sign_negative();
                let abs = val.abs();
                if abs == 0.0 {
                    return if neg { sign_bit } else { 0 };
                }
                let max_finite_exp = if has_inf {
                    exp_mask.saturating_sub(1)
                } else {
                    exp_mask
                };
                let max_finite_mant = if !has_inf && has_nan {
                    mant_mask.saturating_sub(1)
                } else {
                    mant_mask
                };
                if abs.is_infinite() {
                    return if has_inf {
                        (if neg { sign_bit } else { 0 }) | (exp_mask << u32::from(mant_bits))
                    } else {
                        (if neg { sign_bit } else { 0 })
                            | (max_finite_exp << u32::from(mant_bits))
                            | max_finite_mant
                    };
                }
                let e_unbiased = abs.log2().floor() as i32;
                let e_biased = e_unbiased + bias;
                if e_biased <= 0 {
                    // Subnormal or underflow to zero.
                    let scaled =
                        (abs / 2.0_f64.powi(1 - bias)) * f64::from(1u32 << u32::from(mant_bits));
                    #[expect(
                        clippy::cast_sign_loss,
                        reason = "abs > 0 so scaled is strictly non-negative"
                    )]
                    let m = (scaled.round() as u64).min(mant_mask);
                    return (if neg { sign_bit } else { 0 }) | m;
                }
                let e_u = u64::from(e_biased.cast_unsigned());
                if e_u > max_finite_exp {
                    return (if neg { sign_bit } else { 0 })
                        | (max_finite_exp << u32::from(mant_bits))
                        | max_finite_mant;
                }
                let frac = (abs / 2.0_f64.powi(e_unbiased)) - 1.0;
                #[expect(
                    clippy::cast_sign_loss,
                    reason = "frac in [0, 1) so mantissa magnitude is non-negative"
                )]
                let mut m = (frac * f64::from(1u32 << u32::from(mant_bits))).round() as u64;
                let mut e_out = e_u;
                if m > mant_mask {
                    m = 0;
                    e_out += 1;
                    if e_out > max_finite_exp {
                        e_out = max_finite_exp;
                        m = max_finite_mant;
                    }
                }
                if e_out == max_finite_exp && m > max_finite_mant {
                    m = max_finite_mant;
                }
                (if neg { sign_bit } else { 0 }) | (e_out << u32::from(mant_bits)) | (m & mant_mask)
            }
            Self::Int { bits, signed } => {
                let b = bits.clamp(1, 64);
                let mask = if b == 64 {
                    u64::MAX
                } else {
                    (1u64 << u32::from(b)) - 1
                };
                if signed {
                    let max_v = if b == 64 {
                        i64::MAX
                    } else {
                        (1i64 << u32::from(b - 1)) - 1
                    };
                    let min_v = if b == 64 {
                        i64::MIN
                    } else {
                        -(1i64 << u32::from(b - 1))
                    };
                    let clamped = (val.round() as i64).clamp(min_v, max_v);
                    clamped.cast_unsigned() & mask
                } else {
                    let max_v = mask as f64;
                    #[expect(
                        clippy::cast_sign_loss,
                        reason = "value is clamped to >= 0.0 before casting to u64"
                    )]
                    let clamped = val.round().clamp(0.0, max_v) as u64;
                    clamped & mask
                }
            }
            Self::UnsignedExp { bits, bias } => {
                let b = bits.clamp(1, 16);
                let mask = (1u64 << u32::from(b)) - 1;
                let max_finite = mask.saturating_sub(1);
                if val.is_nan() {
                    return mask;
                }
                let e = u64::from(
                    (val.abs().max(1e-38).log2().round() as i32 + bias)
                        .max(0)
                        .cast_unsigned(),
                );
                e.min(max_finite)
            }
            Self::LutCode { index_bits } => {
                let mask = (1u64 << u32::from(index_bits.clamp(1, 12))) - 1;
                #[expect(
                    clippy::cast_sign_loss,
                    reason = "clamped non-negative before cast to u64"
                )]
                let v = val.round().clamp(0.0, mask as f64) as u64;
                v & mask
            }
        }
    }
}

impl fmt::Display for NumberFormat {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Float {
                exp_bits,
                mant_bits,
                has_inf,
                has_nan,
                ..
            } => write!(
                f,
                "fp{}(e{}m{}{}{})",
                1 + exp_bits + mant_bits,
                exp_bits,
                mant_bits,
                if *has_inf { "" } else { "fn" },
                if *has_nan { "" } else { "no_nan" }
            ),
            Self::Int { bits, signed } => {
                write!(f, "{}{bits}", if *signed { "i" } else { "u" })
            }
            Self::UnsignedExp { bits, bias } => write!(f, "ue{bits}m0(bias={bias})"),
            Self::LutCode { index_bits } => write!(f, "lut{index_bits}"),
        }
    }
}

/// Deterministic input pattern suite used to verify competing kernel tactics.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TestInputSuite {
    /// Well-conditioned deterministic pseudorandom values in a numerically safe range.
    NormalRandom,
    /// Format-specific boundary & stress values (`±0`, subnormals, `INT_MIN`/`INT_MAX`,
    /// `-1`, alternating cancellation pairs, sub-byte nibble extremes).
    EdgeCases,
    /// Explicit non-finite propagation check (`±Inf`, `qNaN`) verifying bit-consistent handling.
    NonFinite,
}

/// Element-wise numerical tolerance thresholds for comparing a candidate output against an oracle.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ParityTolerance {
    /// Maximum allowed absolute error `|cand - ref|`.
    pub atol: f64,
    /// Maximum allowed relative error `|cand - ref| / max(|ref|, 1e-12)`.
    pub rtol: f64,
    /// Minimum allowed cosine similarity across finite elements (`None` skips cosine check).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_cosine: Option<f64>,
    /// Require identical `NaN` and `±Inf` masks between reference and candidate.
    pub strict_non_finite: bool,
}

impl ParityTolerance {
    /// Chooses principled default parity tolerances directly from the output [`NumberFormat`].
    ///
    /// Integer and LUT outputs default to **exact bit-for-bit equality (`atol = 0, rtol = 0`)**.
    /// Floating-point formats scale automatically with their mantissa precision (`2^-(mant_bits - 2)`).
    #[must_use]
    pub fn for_format(fmt: NumberFormat) -> Self {
        match fmt {
            NumberFormat::Int { .. }
            | NumberFormat::LutCode { .. }
            | NumberFormat::UnsignedExp { .. } => Self {
                atol: 0.0,
                rtol: 0.0,
                min_cosine: None,
                strict_non_finite: true,
            },
            NumberFormat::Float { mant_bits, .. } => {
                let eps = 2.0_f64.powi(-i32::from(mant_bits));
                // Allow a few ULPs for FMA / split-K reduction reassociation.
                let tol = (eps * 16.0).clamp(1e-4, 0.25);
                Self {
                    atol: tol,
                    rtol: tol,
                    min_cosine: Some(if mant_bits >= 10 { 0.9999 } else { 0.999 }),
                    strict_non_finite: true,
                }
            }
        }
    }
}

/// Quantitative result of comparing one candidate output buffer against a reference oracle.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BufferParityMetrics {
    /// Parameter name of the verified output buffer.
    pub param_name: String,
    /// Test input suite that produced this buffer.
    pub suite: TestInputSuite,
    /// Decoded element format.
    pub format: NumberFormat,
    /// Total elements checked.
    pub num_elements: usize,
    /// Maximum absolute error `max |cand - ref|` across finite pairs.
    pub max_abs_err: f64,
    /// Maximum relative error `max |cand - ref| / max(|ref|, 1e-12)` across finite pairs.
    pub max_rel_err: f64,
    /// Cosine similarity across all finite pairs (`1.0` for identical zero vectors).
    pub cosine_similarity: f64,
    /// Count of indices where `NaN` presence disagreed between reference and candidate.
    pub nan_mismatches: usize,
    /// Count of indices where `±Inf` presence or sign disagreed.
    pub inf_mismatches: usize,
    /// Count of elements exceeding `atol + rtol * |ref|`.
    pub mismatch_count: usize,
    /// Optional diagnostic string describing the first failing element.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub first_mismatch: Option<String>,
    /// `true` iff every tolerance and non-finite invariant passed.
    pub passed: bool,
}

/// Complete numerical parity report across all output buffers and input suites for one candidate.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ParityReport {
    /// Per-(output-buffer, suite) verification results.
    pub checks: Vec<BufferParityMetrics>,
    /// `true` iff every check passed.
    pub passed: bool,
}

impl ParityReport {
    /// Returns a concise single-line rejection summary if parity failed, or `None` if all passed.
    #[must_use]
    pub fn failure_summary(&self) -> Option<String> {
        if self.passed {
            return None;
        }
        let fails: Vec<String> = self
            .checks
            .iter()
            .filter(|c| !c.passed)
            .take(2)
            .map(|c| {
                let detail = c.first_mismatch.as_deref().unwrap_or("tolerance exceeded");
                format!(
                    "{}[{:?}:{}] max_abs={:.3e} cos={:.6} ({detail})",
                    c.param_name, c.suite, c.format, c.max_abs_err, c.cosine_similarity
                )
            })
            .collect();
        Some(format!("parity mismatch: {}", fails.join("; ")))
    }
}

/// Synthesizes a deterministic host byte buffer of length `byte_len` packed with elements of `fmt`
/// according to `suite` and `seed`.
///
/// Handles sub-byte bit-packing (`bits < 8`, e.g., 4-bit `NVFP4`/`I4`/`U4` 2 per byte),
/// byte-aligned (`8`/`16`/`32`/`64`-bit), and arbitrary custom bitwidths cleanly.
#[must_use]
pub fn synthesize_buffer(
    fmt: NumberFormat,
    byte_len: usize,
    suite: TestInputSuite,
    seed: u64,
    bounded_index_max: Option<u64>,
) -> Vec<u8> {
    let mut bytes = vec![0u8; byte_len];
    if byte_len == 0 {
        return bytes;
    }
    let elem_bits = usize::from(fmt.total_bits().clamp(1, 64));
    let total_elems = (byte_len * 8) / elem_bits;
    let mut rng = SplitMix64::new(seed);

    let edge_patterns = fmt.edge_case_bits(suite == TestInputSuite::NonFinite);
    let mut bit_cursor = 0usize;

    for idx in 0..total_elems {
        let raw_bits: u64 = if let Some(max_idx) = bounded_index_max {
            // Keep routing/index buffers strictly in-bounds so kernels never OOB-fault.
            if max_idx == 0 {
                0
            } else {
                match suite {
                    TestInputSuite::NormalRandom => rng.next_u64() % max_idx,
                    TestInputSuite::EdgeCases | TestInputSuite::NonFinite => match idx % 4 {
                        0 => 0,
                        1 => max_idx - 1,
                        2 => (idx as u64) % max_idx,
                        _ => rng.next_u64() % max_idx,
                    },
                }
            }
        } else {
            match suite {
                TestInputSuite::NormalRandom => generate_normal_element(fmt, &mut rng),
                TestInputSuite::EdgeCases => {
                    // Mix systematic edge-case cycles (first 64 elements & periodic strides)
                    // with well-conditioned values so both boundary bugs and reduction bugs surface.
                    if idx < edge_patterns.len() * 2 || idx % 8 == 0 {
                        edge_patterns[idx % edge_patterns.len()]
                    } else {
                        generate_normal_element(fmt, &mut rng)
                    }
                }
                TestInputSuite::NonFinite => edge_patterns[idx % edge_patterns.len()],
            }
        };

        write_bits_le(&mut bytes, bit_cursor, elem_bits, raw_bits);
        bit_cursor += elem_bits;
    }
    bytes
}

fn generate_normal_element(fmt: NumberFormat, rng: &mut SplitMix64) -> u64 {
    match fmt {
        NumberFormat::Float { .. } => {
            // Uniform in [-0.5, 0.5] keeps multi-thousand-K dot products well inside FP16/BF16/FP8 range.
            let u = rng.next_f64_unit() - 0.5;
            fmt.encode_from_f64(u)
        }
        NumberFormat::Int { bits, signed } => {
            let b = bits.clamp(1, 64);
            if signed {
                let half = if b >= 8 {
                    16i64
                } else {
                    (1i64 << u32::from(b - 1)) - 1
                };
                let span = (2 * half + 1).max(1).cast_unsigned();
                let v = (rng.next_u64() % span).cast_signed() - half;
                fmt.encode_from_f64(v as f64)
            } else {
                let max_v = if b >= 8 {
                    32u64
                } else {
                    (1u64 << u32::from(b)) - 1
                };
                let v = rng.next_u64() % (max_v + 1);
                fmt.encode_from_f64(v as f64)
            }
        }
        NumberFormat::UnsignedExp { bias, .. } => {
            // Exponents in {2^-2, 2^-1, 2^0, 2^1} around bias.
            let delta = (rng.next_u64() % 4) as i32 - 2;
            u64::from((bias + delta).max(0).cast_unsigned())
        }
        NumberFormat::LutCode { index_bits } => {
            let mask = (1u64 << u32::from(index_bits.clamp(1, 12))) - 1;
            rng.next_u64() & mask
        }
    }
}

/// Compares `cand_bytes` against `ref_bytes` decoded element-by-element as `fmt` under `tol`.
#[must_use]
pub fn compare_buffers(
    param_name: impl Into<String>,
    suite: TestInputSuite,
    fmt: NumberFormat,
    ref_bytes: &[u8],
    cand_bytes: &[u8],
    tol: ParityTolerance,
) -> BufferParityMetrics {
    let param_name = param_name.into();
    let elem_bits = usize::from(fmt.total_bits().clamp(1, 64));
    let common_bytes = ref_bytes.len().min(cand_bytes.len());
    let num_elements = (common_bytes * 8) / elem_bits;

    let mut max_abs_err = 0.0_f64;
    let mut max_rel_err = 0.0_f64;
    let mut dot = 0.0_f64;
    let mut norm_r = 0.0_f64;
    let mut norm_c = 0.0_f64;
    let mut nan_mismatches = 0usize;
    let mut inf_mismatches = 0usize;
    let mut mismatch_count = 0usize;
    let mut first_mismatch: Option<String> = None;

    for idx in 0..num_elements {
        let bit_off = idx * elem_bits;
        let r_raw = read_bits_le(ref_bytes, bit_off, elem_bits);
        let c_raw = read_bits_le(cand_bytes, bit_off, elem_bits);
        let r = fmt.decode_to_f64(r_raw);
        let c = fmt.decode_to_f64(c_raw);

        if r.is_nan() || c.is_nan() {
            if r.is_nan() != c.is_nan() {
                nan_mismatches += 1;
                if first_mismatch.is_none() {
                    first_mismatch = Some(format!("idx={idx} ref={r} cand={c} (NaN mismatch)"));
                }
            }
            continue;
        }
        if r.is_infinite() || c.is_infinite() {
            if r.is_infinite() != c.is_infinite() || r.is_sign_positive() != c.is_sign_positive() {
                inf_mismatches += 1;
                if first_mismatch.is_none() {
                    first_mismatch = Some(format!("idx={idx} ref={r} cand={c} (Inf mismatch)"));
                }
            }
            continue;
        }

        let abs_err = (c - r).abs();
        let rel_err = abs_err / r.abs().max(1e-12);
        if abs_err > max_abs_err {
            max_abs_err = abs_err;
        }
        if rel_err > max_rel_err {
            max_rel_err = rel_err;
        }
        dot += r * c;
        norm_r += r * r;
        norm_c += c * c;

        let allowed = tol.atol + tol.rtol * r.abs();
        if abs_err > allowed {
            mismatch_count += 1;
            if first_mismatch.is_none() {
                first_mismatch = Some(format!(
                    "idx={idx} ref={r:.6} cand={c:.6} abs_err={abs_err:.3e} > {allowed:.3e}"
                ));
            }
        }
    }

    let cosine_similarity = if norm_r == 0.0 && norm_c == 0.0 {
        1.0
    } else if norm_r == 0.0 || norm_c == 0.0 {
        0.0
    } else {
        (dot / (norm_r.sqrt() * norm_c.sqrt())).clamp(-1.0, 1.0)
    };

    let non_finite_ok = !tol.strict_non_finite || (nan_mismatches == 0 && inf_mismatches == 0);
    let cosine_ok = tol
        .min_cosine
        .is_none_or(|min_c| cosine_similarity >= min_c);
    let passed = non_finite_ok && mismatch_count == 0 && cosine_ok;

    BufferParityMetrics {
        param_name,
        suite,
        format: fmt,
        num_elements,
        max_abs_err,
        max_rel_err,
        cosine_similarity,
        nan_mismatches,
        inf_mismatches,
        mismatch_count,
        first_mismatch,
        passed,
    }
}

fn write_bits_le(buf: &mut [u8], bit_offset: usize, bits: usize, val: u64) {
    if bits == 8 && bit_offset.is_multiple_of(8) {
        buf[bit_offset / 8] = val as u8;
        return;
    }
    if bits == 16 && bit_offset.is_multiple_of(8) {
        let i = bit_offset / 8;
        buf[i..i + 2].copy_from_slice(&(val as u16).to_le_bytes());
        return;
    }
    if bits == 32 && bit_offset.is_multiple_of(8) {
        let i = bit_offset / 8;
        buf[i..i + 4].copy_from_slice(&(val as u32).to_le_bytes());
        return;
    }
    if bits == 64 && bit_offset.is_multiple_of(8) {
        let i = bit_offset / 8;
        buf[i..i + 8].copy_from_slice(&val.to_le_bytes());
        return;
    }
    for b in 0..bits {
        let bit = (val >> b) & 1;
        let abs_bit = bit_offset + b;
        let byte_idx = abs_bit / 8;
        let bit_in_byte = abs_bit % 8;
        if bit != 0 {
            buf[byte_idx] |= 1u8 << bit_in_byte;
        } else {
            buf[byte_idx] &= !(1u8 << bit_in_byte);
        }
    }
}

fn read_bits_le(buf: &[u8], bit_offset: usize, bits: usize) -> u64 {
    if bits == 8 && bit_offset.is_multiple_of(8) {
        return u64::from(buf[bit_offset / 8]);
    }
    if bits == 16 && bit_offset.is_multiple_of(8) {
        let i = bit_offset / 8;
        return u64::from(u16::from_le_bytes([buf[i], buf[i + 1]]));
    }
    if bits == 32 && bit_offset.is_multiple_of(8) {
        let i = bit_offset / 8;
        return u64::from(u32::from_le_bytes([
            buf[i],
            buf[i + 1],
            buf[i + 2],
            buf[i + 3],
        ]));
    }
    if bits == 64 && bit_offset.is_multiple_of(8) {
        let i = bit_offset / 8;
        return u64::from_le_bytes([
            buf[i],
            buf[i + 1],
            buf[i + 2],
            buf[i + 3],
            buf[i + 4],
            buf[i + 5],
            buf[i + 6],
            buf[i + 7],
        ]);
    }
    let mut acc = 0u64;
    for b in 0..bits {
        let abs_bit = bit_offset + b;
        let byte_idx = abs_bit / 8;
        let bit_in_byte = abs_bit % 8;
        let bit = u64::from((buf[byte_idx] >> bit_in_byte) & 1);
        acc |= bit << b;
    }
    acc
}

struct SplitMix64(u64);

impl SplitMix64 {
    const fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_f64_unit(&mut self) -> f64 {
        // Uniform in [0.0, 1.0) using top 53 bits.
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parametric_number_format_edge_cases_cover_floats_arbitrary_ints_and_sub_byte() {
        // 1. OCP FP8 E4M3FN max finite must decode to 448.0, and NaN must decode to NaN.
        let fp8_edges = NumberFormat::FP8_E4M3.edge_case_bits(true);
        let fp8_vals: Vec<f64> = fp8_edges
            .iter()
            .map(|&b| NumberFormat::FP8_E4M3.decode_to_f64(b))
            .collect();
        assert!(fp8_vals.iter().any(|&v| (v - 448.0).abs() < 1e-9));
        assert!(fp8_vals.iter().any(|&v| (v + 448.0).abs() < 1e-9));
        assert!(fp8_vals.iter().any(|v| v.is_nan()));
        assert!(!fp8_vals.iter().any(|v| v.is_infinite()));

        // 2. NVFP4 E2M1 max finite must decode to ±6.0 with no Inf/NaN.
        let fp4_edges = NumberFormat::FP4_E2M1.edge_case_bits(true);
        let fp4_vals: Vec<f64> = fp4_edges
            .iter()
            .map(|&b| NumberFormat::FP4_E2M1.decode_to_f64(b))
            .collect();
        assert!(fp4_vals.iter().any(|&v| (v - 6.0).abs() < 1e-9));
        assert!(fp4_vals.iter().any(|&v| (v + 6.0).abs() < 1e-9));
        assert!(!fp4_vals.iter().any(|v| v.is_nan() || v.is_infinite()));

        // 3. Arbitrary signed 5-bit integer (`i5`: -16..=15) hits asymmetric MIN=-16 and MAX=15.
        let i5 = NumberFormat::Int {
            bits: 5,
            signed: true,
        };
        let i5_vals: Vec<f64> = i5
            .edge_case_bits(false)
            .iter()
            .map(|&b| i5.decode_to_f64(b))
            .collect();
        assert!(i5_vals.contains(&-16.0));
        assert!(i5_vals.contains(&15.0));
        assert!(i5_vals.contains(&-1.0));
        assert!(i5_vals.contains(&0.0));

        // 4. Custom FP6 E3M2 roundtrip + bit-packing roundtrip.
        let fp6 = NumberFormat::Float {
            exp_bits: 3,
            mant_bits: 2,
            has_inf: false,
            has_nan: false,
            bias: None,
        };
        assert_eq!(fp6.total_bits(), 6);
        let packed = synthesize_buffer(fp6, 24, TestInputSuite::EdgeCases, 42, None);
        let rep = compare_buffers(
            "out",
            TestInputSuite::EdgeCases,
            fp6,
            &packed,
            &packed,
            ParityTolerance::for_format(fp6),
        );
        assert!(rep.passed);
        assert_eq!(rep.num_elements, 32); // 24*8 / 6 = 32
    }

    #[test]
    fn parity_checker_enforces_exact_ints_and_catches_nan_and_float_drift() {
        // Exact integer parity: even a 1-LSB diff fails immediately.
        let a = synthesize_buffer(NumberFormat::I8, 64, TestInputSuite::EdgeCases, 7, None);
        let mut b = a.clone();
        b[13] = b[13].wrapping_add(1);
        let int_rep = compare_buffers(
            "out_i8",
            TestInputSuite::EdgeCases,
            NumberFormat::I8,
            &a,
            &b,
            ParityTolerance::for_format(NumberFormat::I8),
        );
        assert!(!int_rep.passed);
        assert_eq!(int_rep.mismatch_count, 1);

        // BF16 parity: injecting a NaN into candidate fails strictly even if all other lanes match.
        let ref_bf16 = synthesize_buffer(
            NumberFormat::BF16,
            64,
            TestInputSuite::NormalRandom,
            9,
            None,
        );
        let mut cand_bf16 = ref_bf16.clone();
        cand_bf16[4..6].copy_from_slice(&0x7FC0u16.to_le_bytes()); // qNaN
        let bf16_rep = compare_buffers(
            "out_bf16",
            TestInputSuite::NormalRandom,
            NumberFormat::BF16,
            &ref_bf16,
            &cand_bf16,
            ParityTolerance::for_format(NumberFormat::BF16),
        );
        assert!(!bf16_rep.passed);
        assert_eq!(bf16_rep.nan_mismatches, 1);
    }
}
