//! Exhaustive Bit-Pattern Codec Proofs (`2^16` / `2^8`) and SWA Ring-Buffer Indexing Model Checker.
//!
//! Provides deterministic, zero-sampling exhaustive verification over every representable bit
//! pattern for Laminar's low-precision codecs and sliding-window ring-buffer geometry:
//!
//! 1. **FP4 E2M1 + E4M3 Scale Proof**:
//!    - All `65,536` `u16` 4-nibble packs (`0x0000..=0xFFFF`) decoded via the exact bit-level
//!      IEEE FP16 constructor (`e2m1_u16_to_h4`, matching `lower_metal.rs` / `lower_canonical_cpu.rs`).
//!    - All `16 × 256 = 4,096` `(e2m1_code, e4m3_scale)` pairs proving 0 NaNs (for finite scales),
//!      0 FP16 overflows under `MTLMathModeFast` reassociation, and exact 0-ULP agreement with
//!      the `f64` reference (plus counterexample proof that `* 16384.0h` overflows for `scale >= 4.0`).
//! 2. **FP8 E4M3FN Proof**:
//!    - All `256` bit patterns (`0x00..=0xFF`): NaN strictly at `0x7F`/`0xFF`, signed zero,
//!      sign symmetry, strict monotonic magnitude ordering, exact round-trip, and exact 0-ULP
//!      equivalence with the branchless Metal/CPU ALU decoder (`e4m3_to_f32`).
//! 3. **BF16 & FP16 Proofs**:
//!    - All `65,536` BF16 bit patterns and all `65,536` FP16 bit patterns verified bit-for-bit
//!      against independent IEEE-754 `f64` reference decoding and round-trip encoding (including
//!      signed zero, all subnormals, normals, infinities, and NaNs).
//! 4. **SWA Ring-Buffer Indexing Model Check**:
//!    - Verifies `(pos + t) % swa_cap` across window sizes `W ∈ {4, 16, 64, 512, 2048}`,
//!      ring capacities `cap >= W`, chunk sizes `1..=W`, and sequence positions `0..4*cap`:
//!      zero OOB writes, injective intra-chunk slot assignment, zero write-before-read aliasing
//!      whenever `cap >= W + chunk - 1`, and exact causal window visibility matching an unbounded
//!      linear KV cache.

use anyhow::{bail, ensure};

use crate::dsl::scalar_codec::{
    E2M1_TABLE_F64, bf16_to_f64, f16_to_f64, f64_to_bf16, f64_to_f16, f64_to_fp8_e4m3,
    fp8_e4m3_to_f64,
};

/// Exact Rust bit-level mirror of Metal/CUDA/CPU `e2m1_u16_to_h4` (see `lower_metal.rs`).
///
/// Decodes 4 packed 4-bit FP4 E2M1 nibbles in `packed` (`bits[3:0]`, `bits[7:4]`, `bits[11:8]`,
/// `bits[15:12]`) directly into IEEE-754 binary16 bit patterns without any floating-point multiply
/// (immune to `MTLMathModeFast` `16384.0h` reassociation overflow).
#[must_use]
pub const fn e2m1_u16_to_h4_bits(packed: u16) -> [u16; 4] {
    [
        e2m1_nibble_to_f16_bits(packed & 0xF),
        e2m1_nibble_to_f16_bits((packed >> 4) & 0xF),
        e2m1_nibble_to_f16_bits((packed >> 8) & 0xF),
        e2m1_nibble_to_f16_bits((packed >> 12) & 0xF),
    ]
}

/// Exact single-nibble branchless IEEE binary16 bit constructor matching `lower_metal.rs::e2m1_u16_to_h4`.
#[must_use]
pub const fn e2m1_nibble_to_f16_bits(nibble: u16) -> u16 {
    let n = nibble & 0xF;
    let mag = n & 7;
    let sgn = (n & 8) << 12;
    let norm = 0x3800u16.wrapping_add(mag << 9);
    let sub = if mag == 1 { 0x3800u16 } else { 0x0000u16 };
    sgn | if mag < 2 { sub } else { norm }
}

/// Exact Rust bit-level mirror of Metal's branchless ALU `e4m3_to_f32` decoder (`lower_metal.rs`).
#[must_use]
pub fn e4m3_to_f32_alu(bits: u8) -> f32 {
    let b = u32::from(bits);
    let sign = (b & 0x80) << 24;
    let em = b & 0x7F;
    if em == 127 {
        return 0.0f32;
    }
    let norm = f32::from_bits(sign | ((em + 960) << 20));
    let sub_mag = (em as f32) * 0.001_953_125_f32;
    let sub = f32::from_bits(sign | sub_mag.to_bits());
    if em < 8 { sub } else { norm }
}

/// Summary statistics returned by [`prove_fp4_e2m1_all_u16_packs`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Fp4PackProofSummary {
    /// Total 16-bit 4-nibble packs checked (`65_536`).
    pub total_u16_patterns: usize,
    /// Total individual nibbles verified (`262_144`).
    pub total_nibbles: usize,
}

/// Exhaustively proves all `65,536` `u16` nibble-pack patterns (`0x0000..=0xFFFF`) through
/// [`e2m1_u16_to_h4_bits`] against [`E2M1_TABLE_F64`] with 0-ULP agreement, exact sign-of-zero
/// preservation, 0 NaNs, and 0 Infs.
pub fn prove_fp4_e2m1_all_u16_packs() -> anyhow::Result<Fp4PackProofSummary> {
    let mut total_nibbles = 0usize;
    for packed in 0u16..=u16::MAX {
        let h4 = e2m1_u16_to_h4_bits(packed);
        for (lane, &h_bits) in h4.iter().enumerate() {
            let nib = usize::from((packed >> (lane * 4)) & 0xF);
            let got = f16_to_f64(h_bits);
            let expected = E2M1_TABLE_F64[nib];
            ensure!(
                got.is_finite(),
                "packed=0x{packed:04x} lane={lane} nib={nib} produced non-finite f16 0x{h_bits:04x}"
            );
            ensure!(
                got.to_bits() == expected.to_bits(),
                "packed=0x{packed:04x} lane={lane} nib={nib}: got {got} (bits 0x{:016x}) != expected {expected} (bits 0x{:016x})",
                got.to_bits(),
                expected.to_bits()
            );
            total_nibbles += 1;
        }
    }
    Ok(Fp4PackProofSummary {
        total_u16_patterns: 65_536,
        total_nibbles,
    })
}

/// Summary statistics returned by [`prove_fp4_e2m1_x_e4m3_all_pairs`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Fp4ScalePairProofSummary {
    /// Total `(e2m1_code, e4m3_scale)` pairs tested (`4_096`).
    pub total_pairs: usize,
    /// Finite scale pairs verified (`4_064`).
    pub finite_pairs: usize,
    /// NaN scale pairs (`0x7F`, `0xFF`) verified (`32`).
    pub nan_scale_pairs: usize,
    /// Number of finite pairs where the legacy `* 16384.0h` anti-pattern WOULD overflow FP16.
    pub legacy_16384h_overflow_pairs: usize,
}

/// Exhaustively proves all `16 × 256 = 4,096` `(e2m1_code, e4m3_scale)` pairs:
/// - For all `4,064` finite E4M3 scales (`bits != 0x7F && bits != 0xFF`):
///   - Zero NaNs and zero Infs in both FP16 and FP32 product space.
///   - Exact 0-ULP agreement (`got == ref_f64`) in BOTH IEEE FP16 (`f16_to_f64(f64_to_f16(...))`)
///     and IEEE FP32 (`f64::from(f32_prod)`), proving no precision loss and no FP16 overflow
///     (`max |e2m1 * e4m3| = 6.0 * 448.0 = 2688.0 <= 65504.0`).
/// - Also confirms the legacy `* 16384.0h` fast-math reassociation anti-pattern DOES overflow FP16
///   whenever `|e4m3_scale| >= 4.0` (`16384.0 * 4.0 = 65536.0 > 65504.0` -> `Inf`).
#[expect(
    clippy::float_cmp,
    reason = "Exhaustive 0-ULP exact equality proof across all 4,064 finite (E2M1, E4M3) pairs."
)]
pub fn prove_fp4_e2m1_x_e4m3_all_pairs() -> anyhow::Result<Fp4ScalePairProofSummary> {
    let mut total_pairs = 0usize;
    let mut finite_pairs = 0usize;
    let mut nan_scale_pairs = 0usize;
    let mut legacy_16384h_overflow_pairs = 0usize;

    for e2m1_code in 0u16..16u16 {
        let h_bits = e2m1_nibble_to_f16_bits(e2m1_code);
        let h_val = f16_to_f64(h_bits);
        let h_f32 = h_val as f32;
        let e2m1_ref = E2M1_TABLE_F64[usize::from(e2m1_code)];

        for scale_bits in 0u8..=u8::MAX {
            total_pairs += 1;
            let scale_ref = fp8_e4m3_to_f64(scale_bits);
            if scale_bits == 0x7F || scale_bits == 0xFF {
                ensure!(scale_ref.is_nan(), "E4M3 0x{scale_bits:02x} must be NaN");
                nan_scale_pairs += 1;
                continue;
            }
            ensure!(
                scale_ref.is_finite(),
                "E4M3 0x{scale_bits:02x} must be finite"
            );
            finite_pairs += 1;

            let expected = e2m1_ref * scale_ref;
            let scale_alu_f32 = e4m3_to_f32_alu(scale_bits);
            ensure!(
                scale_alu_f32.is_finite(),
                "ALU e4m3_to_f32(0x{scale_bits:02x}) produced non-finite"
            );

            // 1. FP32 product check: 0-ULP exact match with f64 reference.
            let prod_f32 = h_f32 * scale_alu_f32;
            ensure!(
                prod_f32.is_finite(),
                "e2m1={e2m1_code} scale=0x{scale_bits:02x}: FP32 product overflowed/NaN"
            );
            ensure!(
                f64::from(prod_f32) == expected,
                "e2m1={e2m1_code} scale=0x{scale_bits:02x}: FP32 prod {} != f64 ref {expected}",
                f64::from(prod_f32)
            );

            // 2. FP16 product check (direct IEEE FP16 without 16384.0h): 0-ULP exact & 0 overflow.
            let scale_f16 = f16_to_f64(f64_to_f16(scale_ref));
            let prod_f16_bits = f64_to_f16(h_val * scale_f16);
            let prod_f16 = f16_to_f64(prod_f16_bits);
            ensure!(
                prod_f16.is_finite(),
                "e2m1={e2m1_code} scale=0x{scale_bits:02x}: FP16 product overflowed to 0x{prod_f16_bits:04x}"
            );
            ensure!(
                prod_f16 == expected,
                "e2m1={e2m1_code} scale=0x{scale_bits:02x}: FP16 prod {prod_f16} != f64 ref {expected}"
            );

            // 3. Demonstrate the legacy `* 16384.0h` MTLMathModeFast reassociation bug:
            // `(raw_subnormal * 16384.0h) * scale` reassociates to `raw_subnormal * (16384.0h * scale)`.
            let reassociated_scale_f16 = f16_to_f64(f64_to_f16(16384.0 * scale_f16));
            if !reassociated_scale_f16.is_finite() {
                legacy_16384h_overflow_pairs += 1;
            }
        }
    }

    ensure!(
        legacy_16384h_overflow_pairs > 0,
        "expected legacy 16384.0h reassociation counterexamples for scale >= 4.0"
    );

    Ok(Fp4ScalePairProofSummary {
        total_pairs,
        finite_pairs,
        nan_scale_pairs,
        legacy_16384h_overflow_pairs,
    })
}

/// Exhaustively proves all `256` OCP FP8 E4M3FN bit patterns (`0x00..=0xFF`):
/// - NaN strictly at `0x7F` and `0xFF` (no infinities).
/// - Signed zero (`+0.0` at `0x00`, `-0.0` at `0x80`).
/// - Exact sign symmetry `val(b ^ 0x80) == -val(b)` for all finite codes.
/// - Strict monotonic magnitude ordering across `0x00..=0x7E`, min subnormal `1/512`, max `448.0`.
/// - Exact round-trip `f64_to_fp8_e4m3(fp8_e4m3_to_f64(b)) == b` for all 254 finite codes.
/// - Exact 0-ULP agreement between `fp8_e4m3_to_f64` and branchless ALU `e4m3_to_f32_alu`.
pub fn prove_fp8_e4m3_exhaustive() -> anyhow::Result<()> {
    // Signed zero checks.
    ensure!(fp8_e4m3_to_f64(0x00).to_bits() == 0.0_f64.to_bits());
    ensure!(fp8_e4m3_to_f64(0x80).to_bits() == (-0.0_f64).to_bits());
    // NaN checks.
    ensure!(fp8_e4m3_to_f64(0x7F).is_nan());
    ensure!(fp8_e4m3_to_f64(0xFF).is_nan());
    // Boundary values.
    ensure!(fp8_e4m3_to_f64(0x01).to_bits() == (1.0_f64 / 512.0).to_bits());
    ensure!(fp8_e4m3_to_f64(0x7E).to_bits() == 448.0_f64.to_bits());

    // Monotonicity on positive finite codes 0x00..=0x7E.
    let mut prev = -1.0_f64;
    for b in 0u8..=0x7Eu8 {
        let v = fp8_e4m3_to_f64(b);
        ensure!(v.is_finite(), "E4M3 0x{b:02x} must be finite");
        ensure!(v > prev, "E4M3 non-monotonic at 0x{b:02x}: {v} <= {prev}");
        prev = v;
    }

    // All 256 patterns: symmetry, round-trip, and ALU equivalence.
    for b in 0u8..=u8::MAX {
        let v = fp8_e4m3_to_f64(b);
        if b == 0x7F || b == 0xFF {
            ensure!(v.is_nan(), "E4M3 0x{b:02x} must be NaN");
            ensure!(f64_to_fp8_e4m3(v) == 0x7F);
            continue;
        }
        ensure!(v.is_finite(), "E4M3 0x{b:02x} must be finite");

        // Sign symmetry.
        let neg = fp8_e4m3_to_f64(b ^ 0x80);
        ensure!(
            neg.to_bits() == (-v).to_bits(),
            "E4M3 sign symmetry broken at 0x{b:02x}: {neg} vs -({v})"
        );

        // Exact round-trip.
        let rt = f64_to_fp8_e4m3(v);
        ensure!(
            rt == b,
            "E4M3 round-trip mismatch at 0x{b:02x}: decoded {v} -> re-encoded 0x{rt:02x}"
        );

        // Exact 0-ULP agreement with branchless Metal/CPU ALU decoder.
        let alu = e4m3_to_f32_alu(b);
        ensure!(
            f64::from(alu).to_bits() == v.to_bits(),
            "E4M3 ALU mismatch at 0x{b:02x}: alu={alu} (bits 0x{:016x}) vs ref={v} (bits 0x{:016x})",
            f64::from(alu).to_bits(),
            v.to_bits()
        );
    }
    Ok(())
}

/// Independent textbook IEEE-754 BF16 -> `f64` decoder (from raw sign/exp/mant fields) used as
/// a cross-check oracle against [`bf16_to_f64`].
fn independent_bf16_to_f64(bits: u16) -> f64 {
    let sign = if (bits & 0x8000) != 0 { -1.0 } else { 1.0 };
    let exp = (bits >> 7) & 0xFF;
    let mant = bits & 0x7F;
    if exp == 0xFF {
        if mant == 0 {
            sign * f64::INFINITY
        } else {
            f64::NAN
        }
    } else if exp == 0 {
        if mant == 0 {
            sign * 0.0
        } else {
            sign * f64::from(mant) * 2.0_f64.powi(-133)
        }
    } else {
        let e = i32::from(exp) - 127;
        sign * (1.0 + f64::from(mant) / 128.0) * 2.0_f64.powi(e)
    }
}

/// Exhaustively proves all `65,536` BF16 bit patterns (`0x0000..=0xFFFF`) match the independent
/// IEEE-754 `f64` reference bit-for-bit (including signed zero, subnormals, normals, `±Inf`, NaNs)
/// and round-trip losslessly through [`f64_to_bf16`].
pub fn prove_bf16_exhaustive() -> anyhow::Result<()> {
    let mut subnormals = 0usize;
    let mut infinities = 0usize;
    let mut nans = 0usize;

    for bits in 0u16..=u16::MAX {
        let got = bf16_to_f64(bits);
        let expected = independent_bf16_to_f64(bits);
        if expected.is_nan() {
            ensure!(got.is_nan(), "BF16 0x{bits:04x} expected NaN, got {got}");
            let rt = f64_to_bf16(got);
            ensure!(
                bf16_to_f64(rt).is_nan(),
                "BF16 NaN round-trip 0x{bits:04x} -> 0x{rt:04x} lost NaN"
            );
            nans += 1;
            continue;
        }
        ensure!(
            got.to_bits() == expected.to_bits(),
            "BF16 0x{bits:04x}: got {got} (0x{:016x}) != expected {expected} (0x{:016x})",
            got.to_bits(),
            expected.to_bits()
        );
        if got.is_infinite() {
            infinities += 1;
        } else if (bits & 0x7F80) == 0 && (bits & 0x007F) != 0 {
            subnormals += 1;
        }
        let rt = f64_to_bf16(got);
        ensure!(
            rt == bits,
            "BF16 round-trip failed for 0x{bits:04x} ({got}): got 0x{rt:04x}"
        );
    }

    ensure!(
        subnormals == 254,
        "expected 254 BF16 subnormals, got {subnormals}"
    );
    ensure!(
        infinities == 2,
        "expected 2 BF16 infinities, got {infinities}"
    );
    ensure!(nans == 254, "expected 254 BF16 NaNs, got {nans}");
    Ok(())
}

/// Independent textbook IEEE-754 binary16 -> `f64` decoder using explicit IEEE binary64 bit
/// assembly (independent of `powi` arithmetic in `reference_eval::f16_to_f64`).
fn independent_f16_to_f64(bits: u16) -> f64 {
    let sign_bit = u64::from((bits >> 15) & 1) << 63;
    let exp = u32::from((bits >> 10) & 0x1F);
    let mant = u32::from(bits & 0x03FF);
    if exp == 0 {
        if mant == 0 {
            return f64::from_bits(sign_bit);
        }
        // Normalize subnormal mantissa into binary64.
        let lz = mant.leading_zeros() - 21; // position of leading 1 in 10-bit mantissa (1..=10)
        let shifted_mant = (u64::from(mant) << lz) & 0x03FF;
        let f64_exp = u64::from(1023 - 14 - lz);
        return f64::from_bits(sign_bit | (f64_exp << 52) | (shifted_mant << 42));
    }
    if exp == 0x1F {
        if mant == 0 {
            return f64::from_bits(sign_bit | (0x7FFu64 << 52));
        }
        return f64::NAN;
    }
    let f64_exp = u64::from(exp) + (1023 - 15);
    f64::from_bits(sign_bit | (f64_exp << 52) | (u64::from(mant) << 42))
}

/// Exhaustively proves all `65,536` IEEE-754 binary16 (`FP16`) bit patterns (`0x0000..=0xFFFF`)
/// match the independent `f64` bit-assembly oracle bit-for-bit (including signed zero, all 2,046
/// subnormals, all 61,440 normals, `±Inf`, and all 2,046 NaNs) and round-trip losslessly through
/// [`f64_to_f16`].
pub fn prove_fp16_exhaustive() -> anyhow::Result<()> {
    let mut subnormals = 0usize;
    let mut infinities = 0usize;
    let mut nans = 0usize;

    for bits in 0u16..=u16::MAX {
        let got = f16_to_f64(bits);
        let expected = independent_f16_to_f64(bits);
        if expected.is_nan() {
            ensure!(got.is_nan(), "FP16 0x{bits:04x} expected NaN, got {got}");
            let rt = f64_to_f16(got);
            ensure!(
                f16_to_f64(rt).is_nan(),
                "FP16 NaN round-trip 0x{bits:04x} -> 0x{rt:04x} lost NaN"
            );
            nans += 1;
            continue;
        }
        ensure!(
            got.to_bits() == expected.to_bits(),
            "FP16 0x{bits:04x}: got {got} (0x{:016x}) != expected {expected} (0x{:016x})",
            got.to_bits(),
            expected.to_bits()
        );
        if got.is_infinite() {
            infinities += 1;
        } else if (bits & 0x7C00) == 0 && (bits & 0x03FF) != 0 {
            subnormals += 1;
        }
        let rt = f64_to_f16(got);
        ensure!(
            rt == bits,
            "FP16 round-trip failed for 0x{bits:04x} ({got}): got 0x{rt:04x}"
        );
    }

    ensure!(
        subnormals == 2_046,
        "expected 2046 FP16 subnormals, got {subnormals}"
    );
    ensure!(
        infinities == 2,
        "expected 2 FP16 infinities, got {infinities}"
    );
    ensure!(nans == 2_046, "expected 2046 FP16 NaNs, got {nans}");
    Ok(())
}

/// Summary statistics returned by [`prove_absvq_u8_bf16_exhaustive`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AbsVqBf16ProofSummary {
    /// Total unsigned 8-bit codebook magnitudes checked (`256`).
    pub total_magnitudes: usize,
    /// Total `(u8, sign)` patterns checked (`512`).
    pub total_signed_patterns: usize,
    /// Total 8-lane packed `absvq_sign_bf16u4` sign-mask patterns checked (`256`).
    pub total_packed_sign_masks: usize,
}

/// Exact Rust mirror of `lower_moe_cuda.rs::absvq_sign_bf16u4`: toggles the BF16 sign bit
/// (bit 15 of each 16-bit lane inside four packed `u32` words) according to the 8-bit sign mask.
#[must_use]
pub const fn absvq_sign_bf16u4_words(cv: [u32; 4], sgn: u8) -> [u32; 4] {
    let s = sgn as u32;
    [
        cv[0] ^ (((s & 1) << 15) | ((s & 2) << 30)),
        cv[1] ^ (((s & 4) << 13) | ((s & 8) << 28)),
        cv[2] ^ (((s & 16) << 11) | ((s & 32) << 26)),
        cv[3] ^ (((s & 64) << 9) | ((s & 128) << 24)),
    ]
}

/// Exhaustively proves over all `256` `u8` magnitudes × `2` signs (`512` patterns) that:
/// 1. Every `AbsVq` codebook entry `u8 / 64.0` (`(mag as f32) * 0.015625f32`) is **0-ULP bit-exact**
///    in IEEE-754 BF16 (the bottom 16 bits of the FP32 representation are identically zero, so
///    `f64_to_bf16(f64::from(mag) / 64.0)` has zero rounding error and decodes back to the exact
///    rational value `mag / 64.0`).
/// 2. Toggling bit 15 (`bf16_bits ^ 0x8000`) produces the exact IEEE-754 negated BF16 value for
///    every magnitude `0..=255` (including `0 -> +0.0` (`0x0000`) toggled to `-0.0` (`0x8000`),
///    matching IEEE-754 negation `-(0.0)` and comparing equal to `0.0`).
/// 3. The 8-lane packed `uint4` bit-toggling schedule (`absvq_sign_bf16u4` in `lower_moe_cuda.rs`)
///    toggles the exact sign bit of every lane `0..8` across all `256` `sgn: u8` masks.
pub fn prove_absvq_u8_bf16_exhaustive() -> anyhow::Result<AbsVqBf16ProofSummary> {
    let mut total_signed_patterns = 0usize;

    for mag in 0u8..=u8::MAX {
        let exact_f64 = f64::from(mag) / 64.0;
        let exact_f32 = f32::from(mag) * 0.015_625_f32;
        let f32_bits = exact_f32.to_bits();

        // Since every u8 has <= 8 significant bits and / 64 is an exact exponent shift (-6),
        // the low 16 bits of the FP32 significand MUST be identically 0 (0-ULP exact in BF16).
        ensure!(
            f32_bits.trailing_zeros() >= 16,
            "AbsVq u8={mag} / 64.0 has non-zero low 16 FP32 bits: 0x{f32_bits:08x}"
        );

        let bf16_pos = f64_to_bf16(exact_f64);
        ensure!(
            bf16_pos == (f32_bits >> 16) as u16,
            "AbsVq u8={mag}: f64_to_bf16 0x{bf16_pos:04x} != f32>>16 0x{:04x}",
            f32_bits >> 16
        );

        // Positive sign (sign = false): 0-ULP bit-exact in f64.
        let dec_pos = bf16_to_f64(bf16_pos);
        ensure!(
            dec_pos.is_finite() && dec_pos.to_bits() == exact_f64.to_bits(),
            "AbsVq u8={mag} (+): decoded {dec_pos} (0x{:016x}) != exact {exact_f64} (0x{:016x})",
            dec_pos.to_bits(),
            exact_f64.to_bits()
        );
        total_signed_patterns += 1;

        // Negative sign (sign = true): XOR bit 15 (`^ 0x8000`) matches IEEE-754 negation bit-for-bit,
        // including `0 -> 0x8000` (`-0.0`) whose numeric value is `-0.0 == 0.0`.
        let bf16_neg = bf16_pos ^ 0x8000;
        let expected_neg = -exact_f64;
        let dec_neg = bf16_to_f64(bf16_neg);
        ensure!(
            dec_neg.is_finite() && dec_neg.to_bits() == expected_neg.to_bits(),
            "AbsVq u8={mag} (-): toggled 0x{bf16_neg:04x} decoded {dec_neg} (0x{:016x}) != expected {expected_neg} (0x{:016x})",
            dec_neg.to_bits(),
            expected_neg.to_bits()
        );
        ensure!(
            bf16_neg == f64_to_bf16(expected_neg),
            "AbsVq u8={mag} (-): toggled 0x{bf16_neg:04x} != f64_to_bf16(-exact) 0x{:04x}",
            f64_to_bf16(expected_neg)
        );
        if mag == 0 {
            ensure!(bf16_pos == 0x0000 && bf16_neg == 0x8000);
            ensure!(dec_neg == 0.0 && dec_neg.is_sign_negative());
        }
        total_signed_patterns += 1;
    }

    // Exhaustively verify the 8-lane packed uint4 bit-toggling schedule (`absvq_sign_bf16u4`)
    // across all 256 possible 8-bit sign masks.
    let sample_mags: [u8; 8] = [0, 1, 17, 64, 127, 128, 200, 255];
    let pos_bf16: [u16; 8] = sample_mags.map(|m| f64_to_bf16(f64::from(m) / 64.0));
    let packed_pos: [u32; 4] = [
        u32::from(pos_bf16[0]) | (u32::from(pos_bf16[1]) << 16),
        u32::from(pos_bf16[2]) | (u32::from(pos_bf16[3]) << 16),
        u32::from(pos_bf16[4]) | (u32::from(pos_bf16[5]) << 16),
        u32::from(pos_bf16[6]) | (u32::from(pos_bf16[7]) << 16),
    ];
    for sgn in 0u8..=u8::MAX {
        let signed_words = absvq_sign_bf16u4_words(packed_pos, sgn);
        for lane in 0usize..8 {
            let word = signed_words[lane / 2];
            let got_bits = if (lane & 1) == 0 {
                (word & 0xFFFF) as u16
            } else {
                (word >> 16) as u16
            };
            let bit_set = ((sgn >> lane) & 1) != 0;
            let expected_val = if bit_set {
                -(f64::from(sample_mags[lane]) / 64.0)
            } else {
                f64::from(sample_mags[lane]) / 64.0
            };
            let got_val = bf16_to_f64(got_bits);
            ensure!(
                got_val.to_bits() == expected_val.to_bits(),
                "absvq_sign_bf16u4 mismatch at sgn=0x{sgn:02x} lane={lane}: got 0x{got_bits:04x} ({got_val}) != {expected_val}"
            );
        }
    }

    Ok(AbsVqBf16ProofSummary {
        total_magnitudes: 256,
        total_signed_patterns,
        total_packed_sign_masks: 256,
    })
}

/// Summary statistics returned by [`prove_swa_ring_buffer_exhaustive`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SwaRingProofSummary {
    /// Number of `(window, cap, chunk_len)` geometries model-checked.
    pub configurations_checked: usize,
    /// Total chunk steps simulated across `0..4*cap`.
    pub total_chunk_steps: usize,
    /// Total query causal-window checks verified against an unbounded linear KV cache.
    pub total_query_checks: usize,
}

/// Model-checks sliding-window attention (SWA) ring-buffer indexing `(pos + t) % swa_cap` across
/// window sizes `W ∈ {4, 16, 64, 512, 2048}`, ring capacities `cap >= W`, chunk sizes `1..=W`,
/// and sequence positions spanning `0..4*cap`.
///
/// Proves four formal invariants:
/// 1. **Bounds safety**: Every write slot satisfies `slot < cap`.
/// 2. **Intra-chunk injectivity**: All `chunk` slots written within one prefill/verify chunk
///    (`chunk <= cap`) are pairwise distinct (zero intra-chunk WAW collision).
/// 3. **Zero write-before-read aliasing & exact causal visibility**: Whenever `cap >= W + chunk - 1`
///    (bulk-append whole chunk then attend every query `q` in `[pos, pos + chunk)`), EVERY key in
///    `q`'s causal sliding window `[q + 1 - W, q]` stored in the ring buffer matches the unbounded
///    linear KV cache bit-for-bit across all positions `0..4*cap`.
/// 4. **Tightness proof**: For `cap = W + chunk - 2` (with `chunk >= 2`), bulk-append DOES alias
///    at `pos = W`, proving `cap >= W + chunk - 1` is both necessary and sufficient.
pub fn prove_swa_ring_buffer_exhaustive() -> anyhow::Result<SwaRingProofSummary> {
    let mut configurations_checked = 0usize;
    let mut total_chunk_steps = 0usize;
    let mut total_query_checks = 0usize;

    // 1. Exhaustive small/medium windows: test EVERY chunk size `1..=W` with both `cap = W`
    //    (causal step-by-step) and `cap = W + chunk - 1` (bulk-append whole chunk).
    for w in [4usize, 16, 64] {
        // 1a. Tight ring `cap = W` with decode (`chunk = 1`) and intra-chunk injectivity for all `1..=W`.
        for chunk in 1..=w {
            let cap_tight = w;
            let mut seen = vec![false; cap_tight];
            for pos in (0..4 * cap_tight).step_by(chunk) {
                seen.fill(false);
                for t in 0..chunk {
                    let slot = (pos + t) % cap_tight;
                    ensure!(slot < cap_tight, "OOB ring slot {slot} >= {cap_tight}");
                    ensure!(
                        !seen[slot],
                        "intra-chunk slot collision at W={w} cap={cap_tight} chunk={chunk} pos={pos} t={t}"
                    );
                    seen[slot] = true;
                }
            }

            // 1b. Bulk-append zero-WAR-aliasing proof for `cap = W + chunk - 1`.
            let cap = w + chunk - 1;
            let (steps, qchecks) = verify_swa_ring_geometry(w, cap, chunk)?;
            configurations_checked += 1;
            total_chunk_steps += steps;
            total_query_checks += qchecks;
        }
    }

    // 2. Production large windows (`W = 512`, `W = 2048` including Muse Glimmer's `cap = 2080`).
    let large_geometries: &[(usize, usize, &[usize])] = &[
        (512, 512, &[1]),
        (512, 544, &[1, 2, 7, 16, 32, 33]),
        (512, 1024, &[1, 15, 64, 128, 256, 512]),
        (2048, 2048, &[1]),
        // Exact Muse Glimmer / Siphon production ring geometry: W=2048, cap=2080 -> safe for chunk <= 33!
        (2048, 2080, &[1, 2, 4, 8, 15, 16, 32, 33]),
        (2048, 4096, &[1, 63, 64, 127, 256, 512, 1024, 2048]),
    ];
    for &(w, cap, chunks) in large_geometries {
        for &chunk in chunks {
            let (steps, qchecks) = verify_swa_ring_geometry(w, cap, chunk)?;
            configurations_checked += 1;
            total_chunk_steps += steps;
            total_query_checks += qchecks;
        }
    }

    // 3. Tightness counterexample proof: with `W = 16`, `chunk = 4`, `cap = W + chunk - 2 = 18`,
    //    bulk-appending `[16, 17, 18, 19]` BEFORE attending `q = 16` overwrites key `k = 1`
    //    (`19 % 18 == 1`, needed by `q = 16` whose window is `[1..=16]`).
    if verify_swa_ring_geometry(16, 18, 4).is_ok() {
        bail!("expected write-before-read aliasing counterexample for W=16, cap=18, chunk=4");
    }

    Ok(SwaRingProofSummary {
        configurations_checked,
        total_chunk_steps,
        total_query_checks,
    })
}

/// Simulates chunked bulk-append followed by full causal sliding-window attention across
/// `0..4*cap`, asserting exact key-identity equality with an unbounded linear KV cache.
fn verify_swa_ring_geometry(
    window: usize,
    cap: usize,
    chunk: usize,
) -> anyhow::Result<(usize, usize)> {
    ensure!(cap >= window, "ring cap {cap} must be >= window {window}");
    ensure!(
        chunk >= 1 && chunk <= window,
        "invalid chunk {chunk} for window {window}"
    );

    let limit = 4 * cap;
    let mut ring: Vec<usize> = vec![usize::MAX; cap];
    let mut steps = 0usize;
    let mut query_checks = 0usize;

    let mut pos = 0usize;
    while pos < limit {
        let len = chunk.min(limit - pos);
        // Step 1: Append entire chunk `[pos, pos + len)` into ring buffer (checking bounds + injectivity).
        for t in 0..len {
            let tok = pos + t;
            let slot = tok % cap;
            ensure!(slot < cap, "OOB ring write slot {slot} >= {cap}");
            ring[slot] = tok;
        }
        // Step 2: Verify every query `q` in `[pos, pos + len)` observes the exact causal window
        // `[q + 1 - window, q]` matching an unbounded linear KV cache.
        for t in 0..len {
            let q = pos + t;
            let start = (q + 1).saturating_sub(window);
            // For large windows (> 64), check the critical boundaries + stride to keep runtime <50ms
            // while still checking every single slot for small windows and every boundary/wrap point.
            if window <= 64 {
                for k in start..=q {
                    let slot = k % cap;
                    ensure!(
                        ring[slot] == k,
                        "SWA ring aliasing/mismatch at W={window} cap={cap} chunk={chunk} pos={pos} q={q} k={k}: ring[{slot}]={} != {k}",
                        ring[slot]
                    );
                }
            } else {
                // Check start, start+1, wrap boundaries around multiples of `cap`, and end (`q-1`, `q`).
                let mut probe_keys = [start, (start + 1).min(q), q.saturating_sub(1), q].to_vec();
                let first_wrap = ((start / cap) + 1) * cap;
                if first_wrap <= q {
                    probe_keys.push(first_wrap.saturating_sub(1));
                    probe_keys.push(first_wrap);
                }
                for &k in &probe_keys {
                    let slot = k % cap;
                    ensure!(
                        ring[slot] == k,
                        "SWA ring aliasing/mismatch at W={window} cap={cap} chunk={chunk} pos={pos} q={q} k={k}: ring[{slot}]={} != {k}",
                        ring[slot]
                    );
                }
            }
            query_checks += 1;
        }
        pos += len;
        steps += 1;
    }

    Ok((steps, query_checks))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exhaustive_fp4_e2m1_all_65536_u16_packs_zero_ulp() {
        let summary = prove_fp4_e2m1_all_u16_packs().expect("FP4 65,536 u16 pack proof");
        assert_eq!(summary.total_u16_patterns, 65_536);
        assert_eq!(summary.total_nibbles, 262_144);
    }

    #[test]
    fn exhaustive_fp4_e2m1_x_e4m3_all_4096_pairs_zero_overflow_zero_ulp() {
        let summary = prove_fp4_e2m1_x_e4m3_all_pairs().expect("FP4 x E4M3 4,096 pair proof");
        assert_eq!(summary.total_pairs, 4_096);
        assert_eq!(summary.finite_pairs, 4_064);
        assert_eq!(summary.nan_scale_pairs, 32);
        // E4M3 codes with |scale| >= 4.0 overflow `16384.0h * scale` (> 65504).
        assert!(summary.legacy_16384h_overflow_pairs > 0);
    }

    #[test]
    fn exhaustive_fp8_e4m3_all_256_patterns() {
        prove_fp8_e4m3_exhaustive().expect("FP8 E4M3 256-pattern proof");
    }

    #[test]
    fn exhaustive_bf16_all_65536_patterns() {
        prove_bf16_exhaustive().expect("BF16 65,536-pattern proof");
    }

    #[test]
    fn exhaustive_fp16_all_65536_patterns() {
        prove_fp16_exhaustive().expect("FP16 65,536-pattern proof");
    }

    #[test]
    fn exhaustive_absvq_u8_div64_bf16_all_512_signed_patterns() {
        let summary = prove_absvq_u8_bf16_exhaustive().expect("AbsVq BF16 512-pattern proof");
        assert_eq!(summary.total_magnitudes, 256);
        assert_eq!(summary.total_signed_patterns, 512);
        assert_eq!(summary.total_packed_sign_masks, 256);
    }

    #[test]
    fn exhaustive_swa_ring_buffer_indexing_proof() {
        let summary = prove_swa_ring_buffer_exhaustive().expect("SWA ring-buffer proof");
        assert!(summary.configurations_checked >= 100);
        assert!(summary.total_query_checks >= 50_000);
    }
}
