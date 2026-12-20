//! Unified parametric numerical & block-quantized format algebra for Laminar.
//!
//! Serves as the single source of truth across the entire compiler & runtime stack:
//! - Scalar element formats ([`NumberFormat`]): standard IEEE/ML floats (`F32`, `F16`, `BF16`,
//!   `FP8 E4M3FN`, `FP8 E5M2`, `FP4 E2M1`), arbitrary `(exp_bits, mant_bits)` custom floats,
//!   arbitrary `1..=64`-bit signed/unsigned integers, pure-exponent scales (`UE8M0`), LUT code
//!   indices, and user-defined [`CustomNumberFormat`] trait extensions.
//! - Per-block scaling & bias transforms ([`ScaleTransform`]): unscaled dense tensors, arbitrary
//!   `(group_size, scale_format, bias_format, zero_point_format, outer_scale_format)` affine or
//!   symmetric block quantization, and user-defined [`CustomBlockQuant`] trait extensions (e.g.
//!   [`Hint4XlBlockQuant`], GGUF super-blocks, or Hadamard-rotated codebooks).
//! - Complete tensor descriptors ([`TensorFormat`]) driving memory footprint calculation
//!   (`bytes_for`), roofline/solver BPP modeling, `.lam` codegen metadata, and coupled
//!   block-quant edge-case parity verification.

use std::{
    fmt,
    hash::{Hash, Hasher},
    sync::Arc,
};

use serde::{Deserialize, Deserializer, Serialize, Serializer};

use crate::{
    dsl::{BlockQuantSpec, QuantEncoding, QuantFormat, ScaleDType},
    dtype::DType,
};

/// Extensible scalar element format hook for user-defined or exotic number representations
/// (e.g. NormalFloat4 `NF4`, E3M2/E2M3 custom floats, logarithmic quantizers, or custom LUTs).
pub trait CustomNumberFormat: Send + Sync + fmt::Debug {
    /// Stable lowercase identifier used for equality, hashing, and JSON serialization.
    fn id(&self) -> &str;
    /// Storage bitwidth per logical element (`1..=64`).
    fn total_bits(&self) -> u8;
    /// Returns `true` for continuous/floating-point semantics, `false` for discrete integers/codes.
    fn is_floating(&self) -> bool;
    /// Decodes an LSB-aligned raw bit pattern into `f64` for numerical parity checks.
    fn decode_to_f64(&self, raw: u64) -> f64;
    /// Encodes an `f64` value into an LSB-aligned raw bit pattern.
    fn encode_from_f64(&self, val: f64) -> u64;
    /// Returns canonical boundary / stress bit patterns for automatic edge-case verification.
    fn edge_case_bits(&self, include_non_finite: bool) -> Vec<u64>;
    /// Underlying CUDA C++ storage element type used in emitted signatures.
    fn cuda_storage_type(&self) -> &'static str {
        "uint8_t"
    }
    /// Optional inline CUDA C++ expression decoding raw bits `x` to `float`.
    fn cuda_dequant_expr(&self) -> Option<&str> {
        None
    }
}

/// Lightweight fallback representation when a [`NumberFormat::Custom`] is deserialized from JSON
/// without a live runtime registry entry.
#[derive(Clone, Debug)]
struct DeserializedCustomNumber {
    id: String,
    total_bits: u8,
    is_floating: bool,
}

impl CustomNumberFormat for DeserializedCustomNumber {
    fn id(&self) -> &str {
        &self.id
    }

    fn total_bits(&self) -> u8 {
        self.total_bits
    }

    fn is_floating(&self) -> bool {
        self.is_floating
    }

    fn decode_to_f64(&self, raw: u64) -> f64 {
        let mask = bit_mask(self.total_bits);
        (raw & mask) as f64
    }

    fn encode_from_f64(&self, val: f64) -> u64 {
        let mask = bit_mask(self.total_bits);
        #[expect(
            clippy::cast_sign_loss,
            reason = "value is clamped non-negative before u64 cast"
        )]
        let v = val.round().clamp(0.0, mask as f64) as u64;
        v & mask
    }

    fn edge_case_bits(&self, _include_non_finite: bool) -> Vec<u64> {
        let mask = bit_mask(self.total_bits);
        vec![0, 1 & mask, mask >> 1, mask]
    }
}

/// Unified parametric scalar number format supporting standard IEEE/ML floats, arbitrary
/// `(exp_bits, mant_bits)` floats, arbitrary `1..=64`-bit integers, power-of-two exponent
/// scales (`UE8M0`), LUT codebook indices, and trait-backed [`Self::Custom`] extensions.
#[derive(Clone, Debug)]
pub enum NumberFormat {
    /// IEEE-like or custom floating-point format (`1` sign bit + `exp_bits` + `mant_bits`).
    Float {
        /// Exponent bit count (`8` for f32/bf16, `5` for f16/e5m2, `4` for e4m3, `2` for e2m1).
        exp_bits: u8,
        /// Explicit mantissa bit count (`23` for f32, `10` for f16, `7` for bf16, `3` for e4m3, `1` for e2m1).
        mant_bits: u8,
        /// Whether all-ones exponent encodes `±Inf` (`false` for OCP E4M3FN / E2M1).
        has_inf: bool,
        /// Whether NaN encodings exist (`false` for E2M1).
        has_nan: bool,
        /// Optional custom exponent bias (`None` defaults to `(1 << (exp_bits - 1)) - 1`).
        bias: Option<i32>,
    },
    /// Signed two's-complement or unsigned integer of arbitrary bitwidth `1..=64`.
    Int {
        /// Total bitwidth (`1..=64`).
        bits: u8,
        /// `true` for signed two's-complement, `false` for unsigned.
        signed: bool,
    },
    /// Unsigned pure-exponent scale format (e.g. OCP `UE8M0`: `bits = 8, bias = 127`).
    UnsignedExp {
        /// Exponent bitwidth (`1..=16`).
        bits: u8,
        /// Exponent bias (`val = 2^(raw - bias)`).
        bias: i32,
    },
    /// Exhaustive LUT codebook index format (e.g. 4-bit LUT indices `0..16`).
    LutCode {
        /// Codebook index bitwidth (`1..=12`).
        index_bits: u8,
    },
    /// Arbitrary user-defined scalar format implemented via [`CustomNumberFormat`].
    Custom(Arc<dyn CustomNumberFormat>),
}

impl PartialEq for NumberFormat {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (
                Self::Float {
                    exp_bits: e1,
                    mant_bits: m1,
                    has_inf: i1,
                    has_nan: n1,
                    bias: b1,
                },
                Self::Float {
                    exp_bits: e2,
                    mant_bits: m2,
                    has_inf: i2,
                    has_nan: n2,
                    bias: b2,
                },
            ) => e1 == e2 && m1 == m2 && i1 == i2 && n1 == n2 && b1 == b2,
            (
                Self::Int {
                    bits: b1,
                    signed: s1,
                },
                Self::Int {
                    bits: b2,
                    signed: s2,
                },
            ) => b1 == b2 && s1 == s2,
            (
                Self::UnsignedExp {
                    bits: b1,
                    bias: bi1,
                },
                Self::UnsignedExp {
                    bits: b2,
                    bias: bi2,
                },
            ) => b1 == b2 && bi1 == bi2,
            (Self::LutCode { index_bits: i1 }, Self::LutCode { index_bits: i2 }) => i1 == i2,
            (Self::Custom(a), Self::Custom(b)) => {
                a.id() == b.id() && a.total_bits() == b.total_bits()
            }
            _ => false,
        }
    }
}

impl Eq for NumberFormat {}

impl Hash for NumberFormat {
    fn hash<H: Hasher>(&self, state: &mut H) {
        std::mem::discriminant(self).hash(state);
        match self {
            Self::Float {
                exp_bits,
                mant_bits,
                has_inf,
                has_nan,
                bias,
            } => {
                exp_bits.hash(state);
                mant_bits.hash(state);
                has_inf.hash(state);
                has_nan.hash(state);
                bias.hash(state);
            }
            Self::Int { bits, signed } => {
                bits.hash(state);
                signed.hash(state);
            }
            Self::UnsignedExp { bits, bias } => {
                bits.hash(state);
                bias.hash(state);
            }
            Self::LutCode { index_bits } => index_bits.hash(state),
            Self::Custom(c) => {
                c.id().hash(state);
                c.total_bits().hash(state);
            }
        }
    }
}

#[derive(Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
enum NumberFormatSerde {
    Float {
        exp_bits: u8,
        mant_bits: u8,
        has_inf: bool,
        has_nan: bool,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        bias: Option<i32>,
    },
    Int {
        bits: u8,
        signed: bool,
    },
    UnsignedExp {
        bits: u8,
        bias: i32,
    },
    LutCode {
        index_bits: u8,
    },
    Custom {
        id: String,
        total_bits: u8,
        is_floating: bool,
    },
}

impl Serialize for NumberFormat {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let repr = match self {
            Self::Float {
                exp_bits,
                mant_bits,
                has_inf,
                has_nan,
                bias,
            } => NumberFormatSerde::Float {
                exp_bits: *exp_bits,
                mant_bits: *mant_bits,
                has_inf: *has_inf,
                has_nan: *has_nan,
                bias: *bias,
            },
            Self::Int { bits, signed } => NumberFormatSerde::Int {
                bits: *bits,
                signed: *signed,
            },
            Self::UnsignedExp { bits, bias } => NumberFormatSerde::UnsignedExp {
                bits: *bits,
                bias: *bias,
            },
            Self::LutCode { index_bits } => NumberFormatSerde::LutCode {
                index_bits: *index_bits,
            },
            Self::Custom(c) => NumberFormatSerde::Custom {
                id: c.id().to_owned(),
                total_bits: c.total_bits(),
                is_floating: c.is_floating(),
            },
        };
        repr.serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for NumberFormat {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let repr = NumberFormatSerde::deserialize(deserializer)?;
        Ok(match repr {
            NumberFormatSerde::Float {
                exp_bits,
                mant_bits,
                has_inf,
                has_nan,
                bias,
            } => Self::Float {
                exp_bits,
                mant_bits,
                has_inf,
                has_nan,
                bias,
            },
            NumberFormatSerde::Int { bits, signed } => Self::Int { bits, signed },
            NumberFormatSerde::UnsignedExp { bits, bias } => Self::UnsignedExp { bits, bias },
            NumberFormatSerde::LutCode { index_bits } => Self::LutCode { index_bits },
            NumberFormatSerde::Custom {
                id,
                total_bits,
                is_floating,
            } => Self::Custom(Arc::new(DeserializedCustomNumber {
                id,
                total_bits,
                is_floating,
            })),
        })
    }
}

impl NumberFormat {
    /// Standard IEEE-754 binary64 (`double`).
    pub const F64: Self = Self::Float {
        exp_bits: 11,
        mant_bits: 52,
        has_inf: true,
        has_nan: true,
        bias: None,
    };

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
    /// Unsigned 16-bit integer (`uint16_t`).
    pub const U16: Self = Self::Int {
        bits: 16,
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
    /// Signed 64-bit integer (`int64_t`).
    pub const I64: Self = Self::Int {
        bits: 64,
        signed: true,
    };
    /// Unsigned 64-bit integer (`uint64_t`).
    pub const U64: Self = Self::Int {
        bits: 64,
        signed: false,
    };

    /// Wraps a user-defined [`CustomNumberFormat`] implementation into a [`NumberFormat`].
    #[must_use]
    pub fn custom<T: CustomNumberFormat + 'static>(fmt: T) -> Self {
        Self::Custom(Arc::new(fmt))
    }

    /// Total storage bitwidth of one logical element.
    #[must_use]
    pub fn total_bits(&self) -> u8 {
        match self {
            Self::Float {
                exp_bits,
                mant_bits,
                ..
            } => 1 + exp_bits + mant_bits,
            Self::Int { bits, .. } | Self::UnsignedExp { bits, .. } => *bits,
            Self::LutCode { index_bits } => *index_bits,
            Self::Custom(c) => c.total_bits(),
        }
    }

    /// Exponent bias for floating-point / pure-exponent formats.
    #[must_use]
    pub fn effective_bias(&self) -> i32 {
        match self {
            Self::Float { exp_bits, bias, .. } => {
                bias.unwrap_or_else(|| (1i32 << exp_bits.saturating_sub(1)) - 1)
            }
            Self::UnsignedExp { bias, .. } => *bias,
            Self::Int { .. } | Self::LutCode { .. } | Self::Custom(_) => 0,
        }
    }

    /// Returns `true` if this format represents continuous floating-point or exponent values.
    #[must_use]
    pub fn is_floating(&self) -> bool {
        match self {
            Self::Float { .. } | Self::UnsignedExp { .. } => true,
            Self::Int { .. } | Self::LutCode { .. } => false,
            Self::Custom(c) => c.is_floating(),
        }
    }

    /// Maps a [`QuantEncoding`] onto its scalar payload [`NumberFormat`].
    #[must_use]
    pub const fn from_quant_encoding(enc: QuantEncoding) -> Self {
        match enc {
            QuantEncoding::F64 => Self::F64,
            QuantEncoding::F32 => Self::F32,
            QuantEncoding::Bf16 => Self::BF16,
            QuantEncoding::F16 => Self::F16,
            QuantEncoding::Fp8E4m3 | QuantEncoding::Mxfp8 => Self::FP8_E4M3,
            QuantEncoding::Int8 => Self::I8,
            QuantEncoding::Nvfp4 => Self::FP4_E2M1,
            QuantEncoding::Int4G32 => Self::I4,
            QuantEncoding::Int4G64 => Self::U4,
            QuantEncoding::U8 => Self::U8,
            QuantEncoding::U16 => Self::U16,
            QuantEncoding::I32 => Self::I32,
            QuantEncoding::U32 => Self::U32,
            QuantEncoding::I64 => Self::I64,
            QuantEncoding::U64 => Self::U64,
        }
    }

    /// Maps a graph [`DType`] onto its scalar payload [`NumberFormat`].
    #[must_use]
    pub const fn from_dtype(dtype: DType) -> Self {
        match dtype {
            DType::F64 => Self::F64,
            DType::F32 => Self::F32,
            DType::Bf16 => Self::BF16,
            DType::F16 => Self::F16,
            DType::Fp8E4m3 | DType::Mxfp8 => Self::FP8_E4M3,
            DType::Int8 => Self::I8,
            DType::Nvfp4 => Self::FP4_E2M1,
            DType::Int4 => Self::I4,
            DType::U8 => Self::U8,
            DType::U16 => Self::U16,
            DType::U32 => Self::U32,
            DType::I64 => Self::I64,
            DType::U64 => Self::U64,
            DType::I32 => Self::I32,
        }
    }

    /// Infers a [`NumberFormat`] from a CUDA C++ pointer parameter declaration & name.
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

    /// Generates canonical edge-case raw bit patterns for this format (LSB-aligned `u64` words).
    #[must_use]
    #[expect(
        clippy::too_many_lines,
        reason = "Generates canonical boundary bit patterns for Float, Int, UnsignedExp, LutCode, and Custom."
    )]
    pub fn edge_case_bits(&self, include_non_finite: bool) -> Vec<u64> {
        match self {
            Self::Float {
                exp_bits,
                mant_bits,
                has_inf,
                has_nan,
                ..
            } => {
                let sign_bit = 1u64 << (u32::from(*exp_bits) + u32::from(*mant_bits));
                let exp_mask = (1u64 << u32::from(*exp_bits)) - 1;
                let mant_mask = (1u64 << u32::from(*mant_bits)) - 1;
                let bias = u64::from(self.effective_bias().max(0).cast_unsigned());
                let pack = |neg: bool, e: u64, m: u64| -> u64 {
                    (if neg { sign_bit } else { 0 })
                        | ((e & exp_mask) << u32::from(*mant_bits))
                        | (m & mant_mask)
                };

                let max_finite_exp = if *has_inf {
                    exp_mask.saturating_sub(1)
                } else {
                    exp_mask
                };
                let max_finite_mant = if !*has_inf && *has_nan {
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
                    pack(false, (bias + 1).min(max_finite_exp), 0), // +2.0
                    pack(true, (bias + 1).min(max_finite_exp), 0),  // -2.0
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
                    if *has_inf {
                        vals.push(pack(false, exp_mask, 0));
                        vals.push(pack(true, exp_mask, 0));
                    }
                    if *has_nan {
                        let qnan_mant = if *has_inf {
                            (1u64 << u32::from(mant_bits.saturating_sub(1))).max(1)
                        } else {
                            mant_mask
                        };
                        vals.push(pack(false, exp_mask, qnan_mant));
                    }
                }
                vals
            }
            Self::Int { bits, signed } => {
                let b = (*bits).clamp(1, 64);
                let mask = bit_mask(b);
                if *signed {
                    let sign_bit = 1u64 << u32::from(b - 1);
                    let max_pos = sign_bit - 1;
                    let min_neg = sign_bit;
                    vec![
                        0,
                        1 & mask,
                        mask,
                        min_neg & mask,
                        max_pos & mask,
                        min_neg & mask,
                        max_pos & mask,
                        min_neg.wrapping_add(1) & mask,
                        max_pos.saturating_sub(1) & mask,
                        (sign_bit >> 1) & mask,
                        mask.wrapping_sub(1) & mask,
                    ]
                } else {
                    let mid = 1u64 << u32::from(b - 1);
                    vec![
                        0,
                        1 & mask,
                        mask,
                        0,
                        mask,
                        mask.saturating_sub(1),
                        mid & mask,
                        mid.saturating_sub(1),
                    ]
                }
            }
            Self::UnsignedExp { bits, bias } => {
                let b = (*bits).clamp(1, 16);
                let mask = bit_mask(b);
                let max_finite = mask.saturating_sub(1);
                let b_u = u64::from((*bias).max(0).cast_unsigned());
                let mut vals = vec![
                    b_u.min(max_finite),
                    b_u.saturating_sub(1).min(max_finite),
                    b_u.saturating_add(1).min(max_finite),
                    b_u.saturating_sub(4).min(max_finite),
                    b_u.saturating_add(4).min(max_finite),
                    0,
                    max_finite,
                ];
                if include_non_finite {
                    vals.push(mask);
                }
                vals
            }
            Self::LutCode { index_bits } => {
                let count = 1u64 << u32::from((*index_bits).clamp(1, 12));
                (0..count).collect()
            }
            Self::Custom(c) => c.edge_case_bits(include_non_finite),
        }
    }

    /// Decodes a single raw LSB-aligned bit pattern into `f64`.
    #[must_use]
    pub fn decode_to_f64(&self, raw: u64) -> f64 {
        match self {
            Self::Float {
                exp_bits,
                mant_bits,
                has_inf,
                has_nan,
                ..
            } => {
                if *exp_bits == 8 && *mant_bits == 23 && *has_inf && *has_nan {
                    return f64::from(f32::from_bits(raw as u32));
                }
                if *exp_bits == 8 && *mant_bits == 7 && *has_inf && *has_nan {
                    return f64::from(f32::from_bits((raw as u32) << 16));
                }
                let sign_bit = 1u64 << (u32::from(*exp_bits) + u32::from(*mant_bits));
                let exp_mask = (1u64 << u32::from(*exp_bits)) - 1;
                let mant_mask = (1u64 << u32::from(*mant_bits)) - 1;
                let neg = (raw & sign_bit) != 0;
                let exp = (raw >> u32::from(*mant_bits)) & exp_mask;
                let mant = raw & mant_mask;
                let bias = self.effective_bias();

                let mag = if exp == exp_mask && *has_inf {
                    if mant == 0 {
                        f64::INFINITY
                    } else {
                        return f64::NAN;
                    }
                } else if exp == exp_mask && !*has_inf && *has_nan && mant == mant_mask {
                    return f64::NAN;
                } else if exp == 0 {
                    if mant == 0 {
                        0.0
                    } else {
                        let frac = (mant as f64) / f64::from(1u32 << u32::from(*mant_bits));
                        frac * 2.0_f64.powi(1 - bias)
                    }
                } else {
                    let frac = 1.0 + (mant as f64) / f64::from(1u32 << u32::from(*mant_bits));
                    frac * 2.0_f64.powi((exp as i32) - bias)
                };
                if neg { -mag } else { mag }
            }
            Self::Int { bits, signed } => {
                let b = (*bits).clamp(1, 64);
                let mask = bit_mask(b);
                let v = raw & mask;
                if *signed {
                    let sign_bit = 1u64 << u32::from(b - 1);
                    if (v & sign_bit) != 0 {
                        (v | !mask).cast_signed() as f64
                    } else {
                        v as f64
                    }
                } else {
                    v as f64
                }
            }
            Self::UnsignedExp { bits, bias } => {
                let mask = bit_mask((*bits).clamp(1, 16));
                let v = raw & mask;
                if v == mask {
                    f64::NAN
                } else {
                    2.0_f64.powi((v as i32) - *bias)
                }
            }
            Self::LutCode { index_bits } => {
                let mask = bit_mask((*index_bits).clamp(1, 12));
                (raw & mask) as f64
            }
            Self::Custom(c) => c.decode_to_f64(raw),
        }
    }

    /// Encodes an `f64` value into an LSB-aligned raw bit pattern.
    #[must_use]
    #[expect(
        clippy::too_many_lines,
        reason = "Encodes arbitrary Float, Int, UnsignedExp, LutCode, and Custom formats."
    )]
    pub fn encode_from_f64(&self, val: f64) -> u64 {
        match self {
            Self::Float {
                exp_bits,
                mant_bits,
                has_inf,
                has_nan,
                ..
            } => {
                if *exp_bits == 8 && *mant_bits == 23 && *has_inf && *has_nan {
                    return u64::from((val as f32).to_bits());
                }
                if *exp_bits == 8 && *mant_bits == 7 && *has_inf && *has_nan {
                    let bits = (val as f32).to_bits();
                    let lsb = (bits >> 16) & 1;
                    let rounded = bits.wrapping_add(0x7FFF + lsb);
                    return u64::from(rounded >> 16);
                }
                let sign_bit = 1u64 << (u32::from(*exp_bits) + u32::from(*mant_bits));
                let exp_mask = (1u64 << u32::from(*exp_bits)) - 1;
                let mant_mask = (1u64 << u32::from(*mant_bits)) - 1;
                let bias = self.effective_bias();
                if val.is_nan() {
                    let m = if *has_inf {
                        (1u64 << u32::from(mant_bits.saturating_sub(1))).max(1)
                    } else {
                        mant_mask
                    };
                    return (exp_mask << u32::from(*mant_bits)) | m;
                }
                let neg = val.is_sign_negative();
                let abs = val.abs();
                if abs == 0.0 {
                    return if neg { sign_bit } else { 0 };
                }
                let max_finite_exp = if *has_inf {
                    exp_mask.saturating_sub(1)
                } else {
                    exp_mask
                };
                let max_finite_mant = if !*has_inf && *has_nan {
                    mant_mask.saturating_sub(1)
                } else {
                    mant_mask
                };
                if abs.is_infinite() {
                    return if *has_inf {
                        (if neg { sign_bit } else { 0 }) | (exp_mask << u32::from(*mant_bits))
                    } else {
                        (if neg { sign_bit } else { 0 })
                            | (max_finite_exp << u32::from(*mant_bits))
                            | max_finite_mant
                    };
                }
                let e_unbiased = abs.log2().floor() as i32;
                let e_biased = e_unbiased + bias;
                if e_biased <= 0 {
                    let scaled =
                        (abs / 2.0_f64.powi(1 - bias)) * f64::from(1u32 << u32::from(*mant_bits));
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
                        | (max_finite_exp << u32::from(*mant_bits))
                        | max_finite_mant;
                }
                let frac = (abs / 2.0_f64.powi(e_unbiased)) - 1.0;
                #[expect(
                    clippy::cast_sign_loss,
                    reason = "frac in [0, 1) so mantissa magnitude is non-negative"
                )]
                let mut m = (frac * f64::from(1u32 << u32::from(*mant_bits))).round() as u64;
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
                (if neg { sign_bit } else { 0 })
                    | (e_out << u32::from(*mant_bits))
                    | (m & mant_mask)
            }
            Self::Int { bits, signed } => {
                let b = (*bits).clamp(1, 64);
                let mask = bit_mask(b);
                if *signed {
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
                    #[expect(
                        clippy::cast_sign_loss,
                        reason = "value is clamped non-negative before cast to u64"
                    )]
                    let clamped = val.round().clamp(0.0, mask as f64) as u64;
                    clamped & mask
                }
            }
            Self::UnsignedExp { bits, bias } => {
                let mask = bit_mask((*bits).clamp(1, 16));
                let max_finite = mask.saturating_sub(1);
                if val.is_nan() {
                    return mask;
                }
                let e = u64::from(
                    (val.abs().max(1e-38).log2().round() as i32 + *bias)
                        .max(0)
                        .cast_unsigned(),
                );
                e.min(max_finite)
            }
            Self::LutCode { index_bits } => {
                let mask = bit_mask((*index_bits).clamp(1, 12));
                #[expect(
                    clippy::cast_sign_loss,
                    reason = "clamped non-negative before cast to u64"
                )]
                let v = val.round().clamp(0.0, mask as f64) as u64;
                v & mask
            }
            Self::Custom(c) => c.encode_from_f64(val),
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
            Self::Int { bits, signed } => write!(f, "{}{bits}", if *signed { "i" } else { "u" }),
            Self::UnsignedExp { bits, bias } => write!(f, "ue{bits}m0(bias={bias})"),
            Self::LutCode { index_bits } => write!(f, "lut{index_bits}"),
            Self::Custom(c) => write!(f, "custom({})", c.id()),
        }
    }
}

// ================================================================================================
// Tier 2: Arbitrary Per-Block Scaling, Affine Bias, Outer Scales & Custom Block Quantization
// ================================================================================================

/// Coupled block sample returned by [`CustomBlockQuant::synthesize_block_edge_cases`].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct BlockSample {
    /// Raw packed payload bytes for one block (`group_size` logical elements).
    pub payload_bytes: Vec<u8>,
    /// Raw companion block-scale bytes for this block.
    pub scale_bytes: Vec<u8>,
    /// Optional raw companion block-bias / zero-point bytes for this block.
    pub bias_bytes: Vec<u8>,
    /// Optional per-tensor/per-row F32 outer scale value paired with this block.
    pub outer_scale: Option<f32>,
}

/// Extensible block-quantization trait for custom nonlinear, rotated, LUT, or super-block schemes
/// (e.g. `HINT4XL` WHT+LUT4, `GGUF Q4_K`, `AWQ`, `GPTQ`, `EXL2`).
pub trait CustomBlockQuant: Send + Sync + fmt::Debug {
    /// Stable lowercase identifier (e.g. `"hint4xl"`).
    fn id(&self) -> &str;
    /// Logical scalar element format of the packed payload.
    fn payload_format(&self) -> NumberFormat;
    /// Logical elements per quantization block.
    fn group_size(&self) -> u32;
    /// Effective total storage bytes per logical element including scales/biases/headers.
    fn effective_bytes_per_elem(&self) -> f64;
    /// Metadata bytes per block (scales + optional biases/headers).
    fn metadata_bytes_per_group(&self) -> usize;
    /// Whether this scheme carries a companion F32 outer scale.
    fn has_outer_scale(&self) -> bool {
        false
    }
    /// Reference CPU dequantization of one block (`group_size` outputs into `out`).
    fn dequant_block(&self, payload: &[u8], scales: &[u8], outer: Option<f32>, out: &mut [f32]);
    /// Synthesizes one coupled edge-case block (keeping `payload × scale × outer` finite).
    fn synthesize_block_edge_cases(&self, group_idx: usize) -> BlockSample;
}

/// Built-in [`CustomBlockQuant`] descriptor for **HINT4XL** (`4.625` bits/weight = `0.578125 B/param`,
/// 4-bit LUT4 codebook + Walsh-Hadamard transform + per-block scales).
#[derive(Clone, Copy, Debug, Default)]
pub struct Hint4XlBlockQuant;

impl CustomBlockQuant for Hint4XlBlockQuant {
    #[expect(
        clippy::unnecessary_literal_bound,
        reason = "CustomBlockQuant::id returns &str so deserialized/dynamic implementations can return owned strings."
    )]
    fn id(&self) -> &str {
        "hint4xl"
    }

    fn payload_format(&self) -> NumberFormat {
        NumberFormat::LutCode { index_bits: 4 }
    }

    fn group_size(&self) -> u32 {
        16
    }

    fn effective_bytes_per_elem(&self) -> f64 {
        4.625 / 8.0
    }

    fn metadata_bytes_per_group(&self) -> usize {
        // 0.625 bits/elem * 16 elems = 10 bits amortized (~1.25 bytes/group).
        2
    }

    fn has_outer_scale(&self) -> bool {
        true
    }

    fn dequant_block(&self, payload: &[u8], scales: &[u8], outer: Option<f32>, out: &mut [f32]) {
        // Reference symmetric 4-bit LUT codebook centered around 0.
        const LUT16: [f32; 16] = [
            -1.0, -0.78, -0.60, -0.45, -0.32, -0.21, -0.11, -0.03, 0.03, 0.11, 0.21, 0.32, 0.45,
            0.60, 0.78, 1.0,
        ];
        let s = scales.first().map_or(1.0_f32, |&b| {
            NumberFormat::FP8_E4M3.decode_to_f64(u64::from(b)) as f32
        });
        let g = outer.unwrap_or(1.0);
        let mult = s * g;
        for (i, dst) in out.iter_mut().enumerate().take(16) {
            let byte = payload.get(i / 2).copied().unwrap_or(0);
            let nib = usize::from(if i % 2 == 0 { byte & 0x0F } else { byte >> 4 });
            *dst = LUT16[nib] * mult;
        }
    }

    fn synthesize_block_edge_cases(&self, group_idx: usize) -> BlockSample {
        // Exhaustively cycle all 16 LUT codes across the 8 packed bytes with a unique finite scale.
        let mut payload_bytes = Vec::with_capacity(8);
        for k in 0..8usize {
            let lo = ((group_idx + 2 * k) & 0x0F) as u8;
            let hi = ((group_idx + 2 * k + 1) & 0x0F) as u8;
            payload_bytes.push(lo | (hi << 4));
        }
        let scale_val = 0.25 + 0.125 * ((group_idx % 8) as f64);
        let scale_byte = NumberFormat::FP8_E4M3.encode_from_f64(scale_val) as u8;
        BlockSample {
            payload_bytes,
            scale_bytes: vec![scale_byte, 0],
            bias_bytes: Vec::new(),
            outer_scale: Some(1.0),
        }
    }
}

#[derive(Clone, Debug)]
struct DeserializedCustomBlockQuant {
    id: String,
    payload: NumberFormat,
    group_size: u32,
    effective_bpp: f64,
    metadata_bytes: usize,
    has_outer: bool,
}

impl CustomBlockQuant for DeserializedCustomBlockQuant {
    fn id(&self) -> &str {
        &self.id
    }

    fn payload_format(&self) -> NumberFormat {
        self.payload.clone()
    }

    fn group_size(&self) -> u32 {
        self.group_size
    }

    fn effective_bytes_per_elem(&self) -> f64 {
        self.effective_bpp
    }

    fn metadata_bytes_per_group(&self) -> usize {
        self.metadata_bytes
    }

    fn has_outer_scale(&self) -> bool {
        self.has_outer
    }

    fn dequant_block(&self, _payload: &[u8], _scales: &[u8], _outer: Option<f32>, out: &mut [f32]) {
        out.fill(0.0);
    }

    fn synthesize_block_edge_cases(&self, _group_idx: usize) -> BlockSample {
        let p_bytes =
            (self.group_size as usize * usize::from(self.payload.total_bits())).div_ceil(8);
        BlockSample {
            payload_bytes: vec![0; p_bytes],
            scale_bytes: vec![0; self.metadata_bytes],
            bias_bytes: Vec::new(),
            outer_scale: self.has_outer.then_some(1.0),
        }
    }
}

/// Arbitrary per-block scaling, bias, zero-point, outer-scale, or custom quantization transform.
#[derive(Clone, Debug)]
pub enum ScaleTransform {
    /// Unscaled dense tensor (`F32`, `BF16`, `F16`, `FP8`, `INT8`, `I32`, `U32`, `U64`).
    None,
    /// General per-block symmetric or affine scaling:
    /// `val = (payload - zero_point) * block_scale * outer_scale + block_bias`.
    BlockScaled {
        /// Number of logical elements sharing one block scale/bias (`>= 1`).
        group_size: u32,
        /// Per-group scale format (`FP8_E4M3`, `UE8M0`, `F16`, `BF16`, `F32`, or any [`NumberFormat`]).
        scale_format: Option<NumberFormat>,
        /// Optional per-group additive affine bias format (e.g. `F16` for `Q4G64`).
        bias_format: Option<NumberFormat>,
        /// Optional per-group zero-point format (e.g. `U4`/`I4`/`U8` for AWQ/GPTQ).
        zero_point_format: Option<NumberFormat>,
        /// Optional per-tensor/per-row outer scale format (e.g. `F32` for `NVFP4`).
        outer_scale_format: Option<NumberFormat>,
        /// `true` if scales live in a separate structure-of-arrays tensor; `false` if inline.
        soa_layout: bool,
    },
    /// Arbitrary custom block quantization scheme via [`CustomBlockQuant`].
    Custom(Arc<dyn CustomBlockQuant>),
}

impl PartialEq for ScaleTransform {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::None, Self::None) => true,
            (
                Self::BlockScaled {
                    group_size: g1,
                    scale_format: s1,
                    bias_format: b1,
                    zero_point_format: z1,
                    outer_scale_format: o1,
                    soa_layout: soa1,
                },
                Self::BlockScaled {
                    group_size: g2,
                    scale_format: s2,
                    bias_format: b2,
                    zero_point_format: z2,
                    outer_scale_format: o2,
                    soa_layout: soa2,
                },
            ) => g1 == g2 && s1 == s2 && b1 == b2 && z1 == z2 && o1 == o2 && soa1 == soa2,
            (Self::Custom(a), Self::Custom(b)) => {
                a.id() == b.id() && a.group_size() == b.group_size()
            }
            _ => false,
        }
    }
}

impl Eq for ScaleTransform {}

impl Hash for ScaleTransform {
    fn hash<H: Hasher>(&self, state: &mut H) {
        std::mem::discriminant(self).hash(state);
        match self {
            Self::None => {}
            Self::BlockScaled {
                group_size,
                scale_format,
                bias_format,
                zero_point_format,
                outer_scale_format,
                soa_layout,
            } => {
                group_size.hash(state);
                scale_format.hash(state);
                bias_format.hash(state);
                zero_point_format.hash(state);
                outer_scale_format.hash(state);
                soa_layout.hash(state);
            }
            Self::Custom(c) => {
                c.id().hash(state);
                c.group_size().hash(state);
            }
        }
    }
}

#[derive(Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
enum ScaleTransformSerde {
    None,
    BlockScaled {
        group_size: u32,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        scale_format: Option<NumberFormat>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        bias_format: Option<NumberFormat>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        zero_point_format: Option<NumberFormat>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        outer_scale_format: Option<NumberFormat>,
        soa_layout: bool,
    },
    Custom {
        id: String,
        payload: NumberFormat,
        group_size: u32,
        effective_bpp: f64,
        metadata_bytes: usize,
        has_outer: bool,
    },
}

impl Serialize for ScaleTransform {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let repr = match self {
            Self::None => ScaleTransformSerde::None,
            Self::BlockScaled {
                group_size,
                scale_format,
                bias_format,
                zero_point_format,
                outer_scale_format,
                soa_layout,
            } => ScaleTransformSerde::BlockScaled {
                group_size: *group_size,
                scale_format: scale_format.clone(),
                bias_format: bias_format.clone(),
                zero_point_format: zero_point_format.clone(),
                outer_scale_format: outer_scale_format.clone(),
                soa_layout: *soa_layout,
            },
            Self::Custom(c) => ScaleTransformSerde::Custom {
                id: c.id().to_owned(),
                payload: c.payload_format(),
                group_size: c.group_size(),
                effective_bpp: c.effective_bytes_per_elem(),
                metadata_bytes: c.metadata_bytes_per_group(),
                has_outer: c.has_outer_scale(),
            },
        };
        repr.serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for ScaleTransform {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let repr = ScaleTransformSerde::deserialize(deserializer)?;
        Ok(match repr {
            ScaleTransformSerde::None => Self::None,
            ScaleTransformSerde::BlockScaled {
                group_size,
                scale_format,
                bias_format,
                zero_point_format,
                outer_scale_format,
                soa_layout,
            } => Self::BlockScaled {
                group_size,
                scale_format,
                bias_format,
                zero_point_format,
                outer_scale_format,
                soa_layout,
            },
            ScaleTransformSerde::Custom {
                id,
                payload,
                group_size,
                effective_bpp,
                metadata_bytes,
                has_outer,
            } => {
                if id == "hint4xl" {
                    Self::Custom(Arc::new(Hint4XlBlockQuant))
                } else {
                    Self::Custom(Arc::new(DeserializedCustomBlockQuant {
                        id,
                        payload,
                        group_size,
                        effective_bpp,
                        metadata_bytes,
                        has_outer,
                    }))
                }
            }
        })
    }
}

/// Complete dynamic tensor format combining a scalar element [`NumberFormat`] with an
/// arbitrary per-block [`ScaleTransform`].
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct TensorFormat {
    /// Element storage representation.
    pub element: NumberFormat,
    /// Per-block scaling, affine bias, zero-point, outer scale, or custom block quantizer.
    pub scaling: ScaleTransform,
}

impl TensorFormat {
    /// Creates an unscaled dense tensor format for any [`NumberFormat`].
    #[must_use]
    pub const fn dense(element: NumberFormat) -> Self {
        Self {
            element,
            scaling: ScaleTransform::None,
        }
    }

    /// Creates a general symmetric block-scaled tensor format with arbitrary `group_size` and
    /// `scale_format`.
    #[must_use]
    pub const fn block_scaled(
        element: NumberFormat,
        group_size: u32,
        scale_format: NumberFormat,
        soa_layout: bool,
    ) -> Self {
        Self {
            element,
            scaling: ScaleTransform::BlockScaled {
                group_size,
                scale_format: Some(scale_format),
                bias_format: None,
                zero_point_format: None,
                outer_scale_format: None,
                soa_layout,
            },
        }
    }

    /// Creates a general affine block-scaled tensor format with arbitrary `group_size`,
    /// `scale_format`, and `bias_format`.
    #[must_use]
    pub const fn affine_block_scaled(
        element: NumberFormat,
        group_size: u32,
        scale_format: NumberFormat,
        bias_format: NumberFormat,
        soa_layout: bool,
    ) -> Self {
        Self {
            element,
            scaling: ScaleTransform::BlockScaled {
                group_size,
                scale_format: Some(scale_format),
                bias_format: Some(bias_format),
                zero_point_format: None,
                outer_scale_format: None,
                soa_layout,
            },
        }
    }

    /// Wraps a user-defined [`CustomBlockQuant`] scheme into a [`TensorFormat`].
    #[must_use]
    pub fn custom_block<T: CustomBlockQuant + 'static>(quant: T) -> Self {
        let element = quant.payload_format();
        Self {
            element,
            scaling: ScaleTransform::Custom(Arc::new(quant)),
        }
    }

    /// Standard FP32 dense format.
    #[must_use]
    pub const fn f32() -> Self {
        Self::dense(NumberFormat::F32)
    }

    /// Standard BF16 dense format.
    #[must_use]
    pub const fn bf16() -> Self {
        Self::dense(NumberFormat::BF16)
    }

    /// Standard FP16 dense format.
    #[must_use]
    pub const fn f16() -> Self {
        Self::dense(NumberFormat::F16)
    }

    /// Unscaled OCP FP8 E4M3FN.
    #[must_use]
    pub const fn fp8_e4m3() -> Self {
        Self::dense(NumberFormat::FP8_E4M3)
    }

    /// Unscaled signed INT8.
    #[must_use]
    pub const fn int8() -> Self {
        Self::dense(NumberFormat::I8)
    }

    /// NVIDIA NVFP4 (`FP4 E2M1`, `g=16`, `FP8 E4M3` SOA scales + `F32` outer scale).
    #[must_use]
    pub const fn nvfp4() -> Self {
        Self {
            element: NumberFormat::FP4_E2M1,
            scaling: ScaleTransform::BlockScaled {
                group_size: 16,
                scale_format: Some(NumberFormat::FP8_E4M3),
                bias_format: None,
                zero_point_format: None,
                outer_scale_format: Some(NumberFormat::F32),
                soa_layout: true,
            },
        }
    }

    /// OCP MXFP8 (`FP8 E4M3`, `g=32`, `UE8M0` SOA scales).
    #[must_use]
    pub const fn mxfp8() -> Self {
        Self::block_scaled(NumberFormat::FP8_E4M3, 32, NumberFormat::UE8M0, true)
    }

    /// Affine 4-bit group-64 (`U4`, `g=64`, `F16` scale + `F16` bias split SOA).
    #[must_use]
    pub const fn q4_g64() -> Self {
        Self::affine_block_scaled(
            NumberFormat::U4,
            64,
            NumberFormat::F16,
            NumberFormat::F16,
            true,
        )
    }

    /// Symmetric 4-bit group-32 (`I4`, `g=32`, `F16` inline scales).
    #[must_use]
    pub const fn q4_g32() -> Self {
        Self::block_scaled(NumberFormat::I4, 32, NumberFormat::F16, false)
    }

    /// HINT4XL (`4.625`-bpw LUT4 + WHT-16 custom block quantization).
    #[must_use]
    pub fn hint4xl() -> Self {
        Self::custom_block(Hint4XlBlockQuant)
    }

    /// Converts a built-in [`QuantEncoding`] into its canonical [`TensorFormat`].
    #[must_use]
    pub const fn from_quant_encoding(enc: QuantEncoding) -> Self {
        match enc {
            QuantEncoding::F64 => Self::dense(NumberFormat::F64),
            QuantEncoding::F32 => Self::f32(),
            QuantEncoding::Bf16 => Self::bf16(),
            QuantEncoding::F16 => Self::f16(),
            QuantEncoding::Fp8E4m3 => Self::fp8_e4m3(),
            QuantEncoding::Int8 => Self::int8(),
            QuantEncoding::Mxfp8 => Self::mxfp8(),
            QuantEncoding::Nvfp4 => Self::nvfp4(),
            QuantEncoding::Int4G32 => Self::q4_g32(),
            QuantEncoding::Int4G64 => Self::q4_g64(),
            QuantEncoding::U8 => Self::dense(NumberFormat::U8),
            QuantEncoding::U16 => Self::dense(NumberFormat::U16),
            QuantEncoding::I32 => Self::dense(NumberFormat::I32),
            QuantEncoding::U32 => Self::dense(NumberFormat::U32),
            QuantEncoding::I64 => Self::dense(NumberFormat::I64),
            QuantEncoding::U64 => Self::dense(NumberFormat::U64),
        }
    }

    /// Converts a graph [`DType`] into its canonical [`TensorFormat`].
    #[must_use]
    pub const fn from_dtype(dtype: DType) -> Self {
        match dtype {
            DType::F64 => Self::dense(NumberFormat::F64),
            DType::F32 => Self::f32(),
            DType::Bf16 => Self::bf16(),
            DType::F16 => Self::f16(),
            DType::Fp8E4m3 => Self::fp8_e4m3(),
            DType::Int8 => Self::int8(),
            DType::Mxfp8 => Self::mxfp8(),
            DType::Nvfp4 => Self::nvfp4(),
            DType::Int4 => Self::q4_g32(),
            DType::U8 => Self::dense(NumberFormat::U8),
            DType::U16 => Self::dense(NumberFormat::U16),
            DType::U32 => Self::dense(NumberFormat::U32),
            DType::I64 => Self::dense(NumberFormat::I64),
            DType::U64 => Self::dense(NumberFormat::U64),
            DType::I32 => Self::dense(NumberFormat::I32),
        }
    }

    /// Converts a [`BlockQuantSpec`] into its canonical [`TensorFormat`].
    #[must_use]
    pub const fn from_block_quant_spec(spec: BlockQuantSpec) -> Self {
        let element = match spec.format {
            QuantFormat::Nvfp4 => NumberFormat::FP4_E2M1,
            QuantFormat::Mxfp8 | QuantFormat::Fp8E4m3 => NumberFormat::FP8_E4M3,
            QuantFormat::Q4G64 => NumberFormat::U4,
            QuantFormat::Q4G32 => NumberFormat::I4,
            QuantFormat::Int8 => NumberFormat::I8,
            QuantFormat::Bf16 => NumberFormat::BF16,
            QuantFormat::F16 => NumberFormat::F16,
            QuantFormat::F32 => NumberFormat::F32,
        };
        let scaling = match spec.scale_dtype {
            ScaleDType::None => ScaleTransform::None,
            ScaleDType::Fp8E4m3 => ScaleTransform::BlockScaled {
                group_size: spec.group_size,
                scale_format: Some(NumberFormat::FP8_E4M3),
                bias_format: None,
                zero_point_format: None,
                outer_scale_format: if spec.has_global_scale {
                    Some(NumberFormat::F32)
                } else {
                    None
                },
                soa_layout: spec.soa_scales,
            },
            ScaleDType::Ue8m0 => ScaleTransform::BlockScaled {
                group_size: spec.group_size,
                scale_format: Some(NumberFormat::UE8M0),
                bias_format: None,
                zero_point_format: None,
                outer_scale_format: None,
                soa_layout: spec.soa_scales,
            },
            ScaleDType::F16 => ScaleTransform::BlockScaled {
                group_size: spec.group_size,
                scale_format: Some(NumberFormat::F16),
                bias_format: None,
                zero_point_format: None,
                outer_scale_format: None,
                soa_layout: spec.soa_scales,
            },
            ScaleDType::F16ScaleBias => ScaleTransform::BlockScaled {
                group_size: spec.group_size,
                scale_format: Some(NumberFormat::F16),
                bias_format: Some(NumberFormat::F16),
                zero_point_format: None,
                outer_scale_format: None,
                soa_layout: spec.soa_scales,
            },
            ScaleDType::F32 => ScaleTransform::BlockScaled {
                group_size: spec.group_size,
                scale_format: Some(NumberFormat::F32),
                bias_format: None,
                zero_point_format: None,
                outer_scale_format: None,
                soa_layout: spec.soa_scales,
            },
        };
        Self { element, scaling }
    }

    /// Quantization group size (`1` for unscaled dense tensors).
    #[must_use]
    pub fn group_size(&self) -> u32 {
        match &self.scaling {
            ScaleTransform::None => 1,
            ScaleTransform::BlockScaled { group_size, .. } => (*group_size).max(1),
            ScaleTransform::Custom(c) => c.group_size().max(1),
        }
    }

    /// Effective total storage bytes per logical element (payload + amortized per-group metadata).
    #[must_use]
    pub fn effective_bytes_per_elem(&self) -> f64 {
        match &self.scaling {
            ScaleTransform::None => f64::from(self.element.total_bits()) / 8.0,
            ScaleTransform::BlockScaled {
                group_size,
                scale_format,
                bias_format,
                zero_point_format,
                ..
            } => {
                let g = f64::from((*group_size).max(1));
                let payload_b = f64::from(self.element.total_bits()) / 8.0;
                let meta_bits = scale_format.as_ref().map_or(0, NumberFormat::total_bits)
                    + bias_format.as_ref().map_or(0, NumberFormat::total_bits)
                    + zero_point_format
                        .as_ref()
                        .map_or(0, NumberFormat::total_bits);
                payload_b + (f64::from(meta_bits) / 8.0) / g
            }
            ScaleTransform::Custom(c) => c.effective_bytes_per_elem(),
        }
    }

    /// Total storage bytes required for `elems` logical elements (payload + block scales/biases).
    #[must_use]
    pub fn bytes_for(&self, elems: usize) -> usize {
        let payload_bytes = elems
            .saturating_mul(usize::from(self.element.total_bits()))
            .div_ceil(8);
        match &self.scaling {
            ScaleTransform::None => payload_bytes,
            ScaleTransform::BlockScaled {
                group_size,
                scale_format,
                bias_format,
                zero_point_format,
                ..
            } => {
                let groups = elems.div_ceil((*group_size).max(1) as usize);
                let meta_bits_per_group =
                    usize::from(scale_format.as_ref().map_or(0, NumberFormat::total_bits))
                        + usize::from(bias_format.as_ref().map_or(0, NumberFormat::total_bits))
                        + usize::from(
                            zero_point_format
                                .as_ref()
                                .map_or(0, NumberFormat::total_bits),
                        );
                let meta_bytes = groups.saturating_mul(meta_bits_per_group).div_ceil(8);
                payload_bytes.saturating_add(meta_bytes)
            }
            ScaleTransform::Custom(c) => {
                #[expect(
                    clippy::cast_sign_loss,
                    reason = "effective_bytes_per_elem() is strictly positive"
                )]
                let approx = ((elems as f64) * c.effective_bytes_per_elem()).ceil() as usize;
                approx.max(payload_bytes)
            }
        }
    }
}

impl fmt::Display for TensorFormat {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.scaling {
            ScaleTransform::None => write!(f, "{}", self.element),
            ScaleTransform::BlockScaled {
                group_size,
                scale_format,
                bias_format,
                outer_scale_format,
                ..
            } => {
                write!(f, "BlockQuant<{}, g={group_size}", self.element)?;
                if let Some(sf) = scale_format {
                    write!(f, ", scale={sf}")?;
                }
                if let Some(bf) = bias_format {
                    write!(f, ", bias={bf}")?;
                }
                if let Some(of) = outer_scale_format {
                    write!(f, ", outer={of}")?;
                }
                f.write_str(">")
            }
            ScaleTransform::Custom(c) => {
                write!(f, "CustomQuant<{}, g={}>", c.id(), c.group_size())
            }
        }
    }
}

const fn bit_mask(bits: u8) -> u64 {
    if bits >= 64 {
        u64::MAX
    } else if bits == 0 {
        0
    } else {
        (1u64 << (bits as u32)) - 1
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Debug)]
    struct Nf4Custom;

    impl CustomNumberFormat for Nf4Custom {
        #[expect(
            clippy::unnecessary_literal_bound,
            reason = "CustomNumberFormat::id returns &str for dynamic/deserialized formats."
        )]
        fn id(&self) -> &str {
            "nf4"
        }

        fn total_bits(&self) -> u8 {
            4
        }

        fn is_floating(&self) -> bool {
            true
        }

        fn decode_to_f64(&self, raw: u64) -> f64 {
            const NF4: [f64; 16] = [
                -1.0, -0.6962, -0.5251, -0.3949, -0.2844, -0.1848, -0.0911, 0.0, 0.0796, 0.1609,
                0.2461, 0.3379, 0.4407, 0.5626, 0.7230, 1.0,
            ];
            NF4[(raw & 0x0F) as usize]
        }

        fn encode_from_f64(&self, val: f64) -> u64 {
            let mut best_i = 0u64;
            let mut best_d = f64::INFINITY;
            for i in 0..16u64 {
                let d = (self.decode_to_f64(i) - val).abs();
                if d < best_d {
                    best_d = d;
                    best_i = i;
                }
            }
            best_i
        }

        fn edge_case_bits(&self, _include_non_finite: bool) -> Vec<u64> {
            (0..16u64).collect()
        }
    }

    #[test]
    fn custom_number_format_and_arbitrary_block_quant_work_and_roundtrip_json() {
        let nf4 = NumberFormat::custom(Nf4Custom);
        assert_eq!(nf4.total_bits(), 4);
        assert!((nf4.decode_to_f64(0) + 1.0).abs() < 1e-6);
        assert!((nf4.decode_to_f64(15) - 1.0).abs() < 1e-6);

        // Arbitrary NF4 with group_size=128 and BF16 per-block scales!
        let tf = TensorFormat::block_scaled(nf4, 128, NumberFormat::BF16, true);
        assert_eq!(tf.group_size(), 128);
        assert!((tf.effective_bytes_per_elem() - (0.5 + 2.0 / 128.0)).abs() < 1e-9);
        assert_eq!(tf.bytes_for(256), 128 + 4);

        let json = serde_json::to_string(&tf).expect("serialize TensorFormat");
        let back: TensorFormat = serde_json::from_str(&json).expect("deserialize TensorFormat");
        assert_eq!(back.group_size(), 128);
        assert_eq!(back.element.total_bits(), 4);

        // Built-in HINT4XL custom block quant matches exact 4.625-bpw BPP.
        let h4 = TensorFormat::hint4xl();
        assert!((h4.effective_bytes_per_elem() - 0.578_125).abs() < 1e-9);
        let h4_json = serde_json::to_string(&h4).expect("serialize hint4xl");
        let h4_back: TensorFormat = serde_json::from_str(&h4_json).expect("deserialize hint4xl");
        assert_eq!(h4, h4_back);

        // Built-in NVFP4 matches exact 4.5 bits/elem (0.5625 B/elem).
        let nv4 = TensorFormat::nvfp4();
        assert!((nv4.effective_bytes_per_elem() - 0.5625).abs() < 1e-9);
        assert_eq!(nv4.bytes_for(1024), 512 + 64);
    }
}
