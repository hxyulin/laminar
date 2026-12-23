//! Apple Silicon Metal (MSL 3.1/4.0) lowering for canonical **`T16` Lookup-Free INT8 Trellis**
//! (`S=10` 1,024-state tail-biting bitshift trellis, `MUL=0x9597`, `K in 2..=8`) O(1)-parallel
//! decode and MoE CSR kernels.
//!
//! Features:
//! - Direct unbranched 64-bit funnel-shift window extraction for all `K in 2..=8` (zero
//!   `simd_shuffle`, zero `sh == 0` branches, zero `reverse_bits`).
//! - 100% backwards-compatible magic-header dispatch on `cb_u8`:
//!   - `T16_METAL_QUAD_LUT_MAGIC` (`0x54313651`, `"T16Q"`): Quad `half4` LUT at `cb_u8 + 16`
//!     (`64 KiB` for `K=2`, `128 KiB` for `K=3`; 0 B on disk, built on host at load time).
//!   - `T16_METAL_PAIR_LUT_MAGIC` (`0x54313650`, `"T16P"`): Pair `half2` LUT at `cb_u8 + 16`
//!     for all `K in 2..=8` (`8 KiB` for `K=2,3`, `16 KiB` for `K=4,5`, `32 KiB` for `K=6,7`,
//!     `64 KiB` for `K=8`).
//!   - Fallback (`cb_u8 == nullptr` or zeroed dummy buffer): vectorized 16-bit `ushort4` ALU
//!     decode (`0 B` LUT).
//! - Dedicated `T == 1` low-register fast paths (zero thread-local accumulator arrays, single
//!   `kT16InvRms` scale after `simd_sum`, native FP16 `half4` dot products when `pre_rotated != 0`)
//!   and unrolled scalar `T_TILE=4` multi-token CSR loops (zero dynamic array indexing / stack spills).
//! - Exact ABI parity to `laminar_moe_qtip_v2_k*` on Metal.

#[cfg(feature = "backend-metal")]
use std::fmt::Write as _;

use super::lower_t16_cuda::{
    T16_GAUSS_INV_RMS_F64, T16_INV_RMS_F64, T16_MUL, T16_S12_STATE_BITS, T16_STATE_BITS,
    t16_gauss_decode_i8,
};
use super::scalar_codec::f64_to_f16;

/// Magic header word (`"T16Q"`, `0x5431_3651`) for Apple Silicon Metal Quad `half4` LUT at
/// `cb_u8 + 16` (`2^(10 + K + floor(K/2))` entries of `[f16; 4]`, for `K in {2, 3}`).
pub const T16_METAL_QUAD_LUT_MAGIC: u32 = 0x5431_3651;

/// Magic header word (`"T16P"`, `0x5431_3650`) for Apple Silicon Metal Pair `half2` LUT at
/// `cb_u8 + 16` (`2^(10 + floor(K/2))` entries of `[f16; 2]`, for all `K in 2..=8`).
pub const T16_METAL_PAIR_LUT_MAGIC: u32 = 0x5431_3650;

/// Magic header word (`"T12P"`, `0x5431_3250`) for Apple Silicon Metal `S=12` (4,096-state)
/// Pair `half2` LUT at `cb_u8 + 16` (`2^(12 + floor(K/2))` entries of `[f16; 2]`, `32 KiB` for
/// `K in {2, 3}`, `64 KiB` for `K in {4, 5}`, `128 KiB` for `K in {6, 7}`, `256 KiB` for `K = 8`).
pub const T16_METAL_PAIR12_LUT_MAGIC: u32 = 0x5431_3250;

/// Magic header word (`"T12C"`, `0x5431_3243`) for Apple Silicon Metal `S=12` (4,096-state)
/// Pair exact `char2` (`i8x2`) LUT at `cb_u8 + 16` (`2^(12 + floor(K/2))` entries of `[i8; 2]`,
/// **`16 KiB`** for `K in {2, 3}`, **`32 KiB`** for `K in {4, 5}`, `64 KiB` for `K in {6, 7}`,
/// `128 KiB` for `K = 8` — 2× smaller L1 footprint & bit-exact `INT8` values using `kT16GaussInvRms`).
pub const T16_METAL_PAIR12_I8_LUT_MAGIC: u32 = 0x5431_3243;

/// Scales an `INT8` Gaussian codebook value so multiplying by Metal's shared `kT16InvRms`
/// (`T16_INV_RMS_F32`) reproduces `t16_gauss_decode_i8(state, s_bits) * T16_GAUSS_INV_RMS_F64`.
#[inline]
#[must_use]
fn t16_gauss_metal_f16_bits(state: u32, s_bits: u32) -> u16 {
    let ratio = T16_GAUSS_INV_RMS_F64 / T16_INV_RMS_F64;
    f64_to_f16(f64::from(t16_gauss_decode_i8(state, s_bits)) * ratio)
}

/// Exact hardware-native signed `int8` decode for a 10-bit `T16` trellis state (`0..1024`).
#[inline]
#[must_use]
const fn t16_decode_i8_const(state: u32) -> i8 {
    let p = (state & ((1u32 << T16_STATE_BITS) - 1)).wrapping_mul(T16_MUL) & 0xFFFF;
    let u8v = ((p & 0xFF) + (p >> 8) + 1) >> 1;
    (u8v as u8 ^ 0x80).cast_signed()
}

/// Exact IEEE 754 binary16 bit pattern for any signed integer in `-128..=127`.
/// Every integer in `[-2048, 2048]` is represented with zero rounding error in `f16`.
#[inline]
#[must_use]
const fn i8_to_f16_bits(v: i8) -> u16 {
    if v == 0 {
        return 0;
    }
    let sign = if v < 0 { 0x8000u16 } else { 0u16 };
    let abs = v.unsigned_abs();
    let msb = abs.ilog2();
    let exp = (15 + msb) as u16;
    let mant = ((abs as u16) << (10 - msb)) & 0x03FF;
    sign | (exp << 10) | mant
}

/// Builds the Apple Silicon Metal Pair `half2` LUT buffer (`T16_METAL_PAIR_LUT_MAGIC`) for any
/// `k_bits in 2..=8`.
///
/// Layout: 16-byte header `[T16_METAL_PAIR_LUT_MAGIC, k_bits, 0, 0]` (little-endian `u32`)
/// followed by `2^(10 + k_bits / 2)` entries of `[f16; 2]` storing exact unscaled signed INT8
/// trellis values (`-128..=127`).
///
/// # Panics
///
/// Panics if `k_bits` is not in `2..=8`.
#[must_use]
pub fn build_t16_metal_pair_lut_bytes(k_bits: u32) -> Vec<u8> {
    assert!(
        matches!(k_bits, 2..=8),
        "T16 only supports k_bits in 2..=8, got {k_bits}"
    );
    let k_lo = k_bits / 2;
    let n_entries = 1usize << (T16_STATE_BITS + k_lo);
    let mut out = Vec::with_capacity(16 + n_entries * 4);
    out.extend_from_slice(&T16_METAL_PAIR_LUT_MAGIC.to_le_bytes());
    out.extend_from_slice(&k_bits.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    for idx in 0..n_entries {
        let u = idx as u32;
        let h0 = i8_to_f16_bits(t16_decode_i8_const(u & 0x3FF));
        let h1 = i8_to_f16_bits(t16_decode_i8_const((u >> k_lo) & 0x3FF));
        out.extend_from_slice(&h0.to_le_bytes());
        out.extend_from_slice(&h1.to_le_bytes());
    }
    out
}

/// Builds the L1-resident raw headerless `8 KiB` Pair `half2` LUT (`2048 * [f16; 2]`) shared by
/// `T16` `K=2` and `K=3` prefill kernels (`laminar_t16_k{2,3}_{gu,w2}_prefill_*`).
///
/// Note that the canonical prefill kernels accept BOTH this raw `8 KiB` buffer AND the headered
/// `T16_METAL_PAIR_LUT_MAGIC` buffer produced by [`build_t16_metal_pair_lut_bytes`].
#[must_use]
pub fn build_t16_metal_pair_lut_8k_raw_bytes() -> Vec<u8> {
    let n_entries = 1usize << (T16_STATE_BITS + 1);
    let mut out = Vec::with_capacity(n_entries * 4);
    for idx in 0..n_entries {
        let u = idx as u32;
        let h0 = i8_to_f16_bits(t16_decode_i8_const(u & 0x3FF));
        let h1 = i8_to_f16_bits(t16_decode_i8_const((u >> 1) & 0x3FF));
        out.extend_from_slice(&h0.to_le_bytes());
        out.extend_from_slice(&h1.to_le_bytes());
    }
    out
}

/// Builds the optimal Apple Silicon Metal `cb_u8` LUT buffer for `T16` (`S=10`, `MUL=0x9597`,
/// `k_bits in 2..=8`), generated on the host at load time (`0 B` on disk).
///
/// Format: 16-byte little-endian header `[magic: u32, k_bits: u32, 0u32, 0u32]` followed by
/// IEEE 754 `f16` decoded signed-INT8 values (`-128..=127`, unscaled by `T16_INV_RMS_F32`):
/// - `k_bits in 2..=3`: Quad `half4` LUT ([`T16_METAL_QUAD_LUT_MAGIC`]), `2^(10 + k_bits + 1)`
///   entries (`64 KiB` for `K=2`, `128 KiB` for `K=3`).
/// - `k_bits in 4..=8`: Pair `half2` LUT ([`T16_METAL_PAIR_LUT_MAGIC`]), `2^(10 + k_bits / 2)`
///   entries (`16 KiB` for `K=4,5`, `32 KiB` for `K=6,7`, `64 KiB` for `K=8`).
///
/// # Panics
///
/// Panics if `k_bits` is not in `2..=8`.
#[must_use]
pub fn build_t16_metal_lut_bytes(k_bits: u32) -> Vec<u8> {
    assert!(
        matches!(k_bits, 2..=8),
        "T16 only supports k_bits in 2..=8, got {k_bits}"
    );
    if k_bits <= 3 {
        let k_lo = k_bits / 2;
        let n_entries = 1usize << (T16_STATE_BITS + k_bits + k_lo);
        let mut out = Vec::with_capacity(16 + n_entries * 8);
        out.extend_from_slice(&T16_METAL_QUAD_LUT_MAGIC.to_le_bytes());
        out.extend_from_slice(&k_bits.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        for idx in 0..n_entries {
            let u = idx as u32;
            let h0 = i8_to_f16_bits(t16_decode_i8_const(u & 0x3FF));
            let h1 = i8_to_f16_bits(t16_decode_i8_const((u >> k_lo) & 0x3FF));
            let h2 = i8_to_f16_bits(t16_decode_i8_const((u >> k_bits) & 0x3FF));
            let h3 = i8_to_f16_bits(t16_decode_i8_const((u >> (k_bits + k_lo)) & 0x3FF));
            out.extend_from_slice(&h0.to_le_bytes());
            out.extend_from_slice(&h1.to_le_bytes());
            out.extend_from_slice(&h2.to_le_bytes());
            out.extend_from_slice(&h3.to_le_bytes());
        }
        out
    } else {
        build_t16_metal_pair_lut_bytes(k_bits)
    }
}

/// Builds the Apple Silicon Metal Pair `half2` LUT buffer ([`T16_METAL_PAIR_LUT_MAGIC`]) for
/// `S=10` Gaussian `T16` (`k_bits in 2..=8`). Values are pre-scaled by
/// `T16_GAUSS_INV_RMS_F64 / T16_INV_RMS_F64` so all Metal kernels reuse `kT16InvRms` unchanged.
///
/// # Panics
///
/// Panics if `k_bits` is not in `2..=8`.
#[must_use]
pub fn build_t16_metal_pair_lut_bytes_gauss(k_bits: u32) -> Vec<u8> {
    assert!(
        matches!(k_bits, 2..=8),
        "T16 only supports k_bits in 2..=8, got {k_bits}"
    );
    let k_lo = k_bits / 2;
    let n_entries = 1usize << (T16_STATE_BITS + k_lo);
    let mut out = Vec::with_capacity(16 + n_entries * 4);
    out.extend_from_slice(&T16_METAL_PAIR_LUT_MAGIC.to_le_bytes());
    out.extend_from_slice(&k_bits.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    for idx in 0..n_entries {
        let u = idx as u32;
        let h0 = t16_gauss_metal_f16_bits(u, T16_STATE_BITS);
        let h1 = t16_gauss_metal_f16_bits(u >> k_lo, T16_STATE_BITS);
        out.extend_from_slice(&h0.to_le_bytes());
        out.extend_from_slice(&h1.to_le_bytes());
    }
    out
}

/// Builds the L1-resident raw headerless `8 KiB` Pair `half2` LUT (`2048 * [f16; 2]`) for
/// `S=10` Gaussian `T16` (`K=2, 3`) prefill kernels.
#[must_use]
pub fn build_t16_metal_pair_lut_8k_raw_bytes_gauss() -> Vec<u8> {
    let n_entries = 1usize << (T16_STATE_BITS + 1);
    let mut out = Vec::with_capacity(n_entries * 4);
    for idx in 0..n_entries {
        let u = idx as u32;
        let h0 = t16_gauss_metal_f16_bits(u, T16_STATE_BITS);
        let h1 = t16_gauss_metal_f16_bits(u >> 1, T16_STATE_BITS);
        out.extend_from_slice(&h0.to_le_bytes());
        out.extend_from_slice(&h1.to_le_bytes());
    }
    out
}

/// Builds the optimal Apple Silicon Metal `cb_u8` LUT buffer for `S=10` Gaussian `T16`
/// (`k_bits in 2..=8`): Quad `half4` LUT for `K in {2, 3}` and Pair `half2` LUT for `K in 4..=8`.
///
/// # Panics
///
/// Panics if `k_bits` is not in `2..=8`.
#[must_use]
pub fn build_t16_metal_lut_bytes_gauss(k_bits: u32) -> Vec<u8> {
    assert!(
        matches!(k_bits, 2..=8),
        "T16 only supports k_bits in 2..=8, got {k_bits}"
    );
    if k_bits <= 3 {
        let k_lo = k_bits / 2;
        let n_entries = 1usize << (T16_STATE_BITS + k_bits + k_lo);
        let mut out = Vec::with_capacity(16 + n_entries * 8);
        out.extend_from_slice(&T16_METAL_QUAD_LUT_MAGIC.to_le_bytes());
        out.extend_from_slice(&k_bits.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        for idx in 0..n_entries {
            let u = idx as u32;
            let h0 = t16_gauss_metal_f16_bits(u, T16_STATE_BITS);
            let h1 = t16_gauss_metal_f16_bits(u >> k_lo, T16_STATE_BITS);
            let h2 = t16_gauss_metal_f16_bits(u >> k_bits, T16_STATE_BITS);
            let h3 = t16_gauss_metal_f16_bits(u >> (k_bits + k_lo), T16_STATE_BITS);
            out.extend_from_slice(&h0.to_le_bytes());
            out.extend_from_slice(&h1.to_le_bytes());
            out.extend_from_slice(&h2.to_le_bytes());
            out.extend_from_slice(&h3.to_le_bytes());
        }
        out
    } else {
        build_t16_metal_pair_lut_bytes_gauss(k_bits)
    }
}

/// Builds the Apple Silicon Metal `S=12` (4,096-state) Gaussian Pair `half2` LUT buffer
/// ([`T16_METAL_PAIR12_LUT_MAGIC`], `"T12P"`) for any `k_bits in 2..=8`.
///
/// Layout: 16-byte header `[T16_METAL_PAIR12_LUT_MAGIC, k_bits, 0, 0]` followed by
/// `2^(12 + floor(k_bits / 2))` entries of `[f16; 2]` (`32 KiB` for `K=2, 3`, `64 KiB` for
/// `K=4, 5`, `128 KiB` for `K=6, 7`, `256 KiB` for `K=8`).
///
/// # Panics
///
/// Panics if `k_bits` is not in `2..=8`.
#[must_use]
pub fn build_t12_metal_pair_lut_bytes(k_bits: u32) -> Vec<u8> {
    assert!(
        matches!(k_bits, 2..=8),
        "T16 only supports k_bits in 2..=8, got {k_bits}"
    );
    let k_lo = k_bits / 2;
    let n_entries = 1usize << (T16_S12_STATE_BITS + k_lo);
    let mut out = Vec::with_capacity(16 + n_entries * 4);
    out.extend_from_slice(&T16_METAL_PAIR12_LUT_MAGIC.to_le_bytes());
    out.extend_from_slice(&k_bits.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    for idx in 0..n_entries {
        let u = idx as u32;
        let h0 = t16_gauss_metal_f16_bits(u, T16_S12_STATE_BITS);
        let h1 = t16_gauss_metal_f16_bits(u >> k_lo, T16_S12_STATE_BITS);
        out.extend_from_slice(&h0.to_le_bytes());
        out.extend_from_slice(&h1.to_le_bytes());
    }
    out
}

/// Builds the L1-resident raw headerless `32 KiB` `S=12` Gaussian Pair `half2` LUT
/// (`8192 * [f16; 2]`) for `K=2, 3` Metal prefill/verify kernels.
#[must_use]
pub fn build_t12_metal_pair_lut_32k_raw_bytes() -> Vec<u8> {
    let n_entries = 1usize << (T16_S12_STATE_BITS + 1);
    let mut out = Vec::with_capacity(n_entries * 4);
    for idx in 0..n_entries {
        let u = idx as u32;
        let h0 = t16_gauss_metal_f16_bits(u, T16_S12_STATE_BITS);
        let h1 = t16_gauss_metal_f16_bits(u >> 1, T16_S12_STATE_BITS);
        out.extend_from_slice(&h0.to_le_bytes());
        out.extend_from_slice(&h1.to_le_bytes());
    }
    out
}

/// Builds the L1-optimal Apple Silicon Metal `S=12` (4,096-state) Gaussian Pair exact `char2`
/// (`i8x2`) LUT buffer ([`T16_METAL_PAIR12_I8_LUT_MAGIC`], `"T12C"`) for any `k_bits in 2..=8`.
///
/// Layout: 16-byte header `[T16_METAL_PAIR12_I8_LUT_MAGIC, k_bits, 0, 0]` followed by
/// `2^(12 + floor(k_bits / 2))` entries of `[i8; 2]` (**`16 KiB`** for `K=2, 3`, **`32 KiB`**
/// for `K=4, 5`, `64 KiB` for `K=6, 7`, `128 KiB` for `K=8`).
///
/// # Panics
///
/// Panics if `k_bits` is not in `2..=8`.
#[must_use]
pub fn build_t12_metal_pair_lut_i8_bytes(k_bits: u32) -> Vec<u8> {
    assert!(
        matches!(k_bits, 2..=8),
        "T16 only supports k_bits in 2..=8, got {k_bits}"
    );
    let k_lo = k_bits / 2;
    let n_entries = 1usize << (T16_S12_STATE_BITS + k_lo);
    let mut out = Vec::with_capacity(16 + n_entries * 2);
    out.extend_from_slice(&T16_METAL_PAIR12_I8_LUT_MAGIC.to_le_bytes());
    out.extend_from_slice(&k_bits.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    for idx in 0..n_entries {
        let u = idx as u32;
        out.push(t16_gauss_decode_i8(u, T16_S12_STATE_BITS).cast_unsigned());
        out.push(t16_gauss_decode_i8(u >> k_lo, T16_S12_STATE_BITS).cast_unsigned());
    }
    out
}

/// Builds the L1-optimal raw headerless `16 KiB` `S=12` Gaussian Pair `char2` (`i8x2`) LUT
/// (`8192 * [i8; 2]`) for `K=2, 3` Metal verify/prefill kernels.
#[must_use]
pub fn build_t12_metal_pair_lut_16k_i8_raw_bytes() -> Vec<u8> {
    let n_entries = 1usize << (T16_S12_STATE_BITS + 1);
    let mut out = Vec::with_capacity(n_entries * 2);
    for idx in 0..n_entries {
        let u = idx as u32;
        out.push(t16_gauss_decode_i8(u, T16_S12_STATE_BITS).cast_unsigned());
        out.push(t16_gauss_decode_i8(u >> 1, T16_S12_STATE_BITS).cast_unsigned());
    }
    out
}

/// Emits self-contained `laminar_t16_metal` helpers for `T16` (`S=10`, `MUL=0x9597`,
/// `K in 2..=8`) O(1)-parallel decode on Apple Silicon (Quad `half4` LUT, Pair `half2` LUT,
/// and vectorized `ushort4` 0 B LUT ALU fallback).
#[cfg(feature = "backend-metal")]
#[expect(
    clippy::too_many_lines,
    reason = "Single verbatim Metal helper namespace covering K=2..=8 unbranched extract, Quad/Pair LUT + ALU decode, and single/multi-token inner loops."
)]
pub(crate) fn emit_t16_decode_helpers_metal(out: &mut String) {
    out.push_str(
        r"
// --- Laminar T16 (S=10, MUL=0x9597, K=2..=8) O(1)-Parallel Metal Decode Helpers ---
namespace laminar_t16_metal {
constant uint kT16Mul = 0x9597u;
constant float kT16InvRms = 0.0192275058f;
constant float kT16GaussInvRms = 0.022765245f;
constant uint kT16QuadLutMagic = 0x54313651u;
constant uint kT16PairLutMagic = 0x54313650u;
constant uint kT16Pair12LutMagic = 0x54313250u;
constant uint kT16Pair12I8LutMagic = 0x54313243u;

inline float t16_inv_rms_for_mode(uint lut_mode) {
    return (lut_mode == 4u) ? kT16GaussInvRms : kT16InvRms;
}

inline float t16_load_scale_f32(device const uchar* base, ulong elem_idx, bool is_ue4m4) {
    if (is_ue4m4) {
        uchar b = base[elem_idx];
        return (b == 0u) ? 0.0f : float(as_type<half>(ushort((uint(b) << 6u) + 0x1000u)));
    }
    return float(((device const half*)base)[elem_idx]);
}

template <uint K_TOTAL>
inline uint t16_detect_lut_mode(device const uchar* cb_u8) {
    if (cb_u8 == nullptr) return 0u;
    uint magic = *(device const uint*)cb_u8;
    if (magic == kT16Pair12I8LutMagic) {
        uint lut_k = ((device const uint*)cb_u8)[1];
        if (lut_k == 0u || (lut_k >> 1u) == (K_TOTAL >> 1u)) return 4u;
    } else if (magic == kT16Pair12LutMagic) {
        uint lut_k = ((device const uint*)cb_u8)[1];
        if (lut_k == 0u || (lut_k >> 1u) == (K_TOTAL >> 1u)) return 3u;
    } else if (K_TOTAL <= 3u && magic == kT16QuadLutMagic) {
        uint lut_k = ((device const uint*)cb_u8)[1];
        if (lut_k == 0u || lut_k == K_TOTAL) return 2u;
    } else if (magic == kT16PairLutMagic) {
        uint lut_k = ((device const uint*)cb_u8)[1];
        if (lut_k == 0u || (lut_k >> 1u) == (K_TOTAL >> 1u)) return 1u;
    }
    return 0u;
}

template <uint K_TOTAL>
inline void t16_s10_extract_pair(
    device const uint* w32,
    uint lane,
    thread uint& win0,
    thread uint& win1
) {
    if (K_TOTAL <= 5u) {
        constexpr uint kWords = 4u * K_TOTAL;
        uint bit_off = lane * (4u * K_TOTAL);
        uint w0 = bit_off >> 5u;
        uint w1 = (w0 + 1u == kWords) ? 0u : (w0 + 1u);
        uint sh = bit_off & 31u;
        ulong pair = (ulong(w32[w1]) << 32ul) | ulong(w32[w0]);
        uint w = uint(pair >> sh);
        win0 = w;
        win1 = w >> (2u * K_TOTAL);
    } else if (K_TOTAL <= 7u) {
        constexpr uint kWords = 4u * K_TOTAL;
        uint bit_off = lane * (4u * K_TOTAL);
        uint w0 = bit_off >> 5u;
        uint w1 = (w0 + 1u == kWords) ? 0u : (w0 + 1u);
        uint sh = bit_off & 31u;
        ulong raw64 = ((ulong(w32[w1]) << 32ul) | ulong(w32[w0])) >> sh;
        win0 = uint(raw64);
        win1 = uint(raw64 >> (2u * K_TOTAL));
    } else {
        uint word0 = w32[lane];
        uint word1 = w32[(lane + 1u) & 31u];
        win0 = word0;
        win1 = (word0 >> 16u) | (word1 << 16u);
    }
}

template <uint K_TOTAL>
inline half4 t16_decode4_alu_half4(uint win) {
    constexpr uint kLo = K_TOTAL / 2u;
    ushort4 st = ushort4(
        ushort(win),
        ushort(win >> kLo),
        ushort(win >> K_TOTAL),
        ushort(win >> (K_TOTAL + kLo))
    ) & ushort4(0x3ffu);
    ushort4 p = st * ushort(0x9597u);
    ushort4 u8 = ((p & ushort(0xffu)) + (p >> ushort(8u)) + ushort(1u)) >> ushort(1u);
    return half4(short4(u8) - short(128));
}

template <uint K_TOTAL, uint LUT_MODE>
inline void t16_decode8_half4(
    uint win0,
    uint win1,
    device const uchar* cb_u8,
    thread half4& w0,
    thread half4& w1
) {
    constexpr uint kLo = K_TOTAL / 2u;
    if (LUT_MODE == 4u) {
        constexpr uint kPair12Mask = (1u << (12u + kLo)) - 1u;
        device const char2* plut = (device const char2*)(cb_u8 + 16u);
        w0 = half4(half2(plut[win0 & kPair12Mask]), half2(plut[(win0 >> K_TOTAL) & kPair12Mask]));
        w1 = half4(half2(plut[win1 & kPair12Mask]), half2(plut[(win1 >> K_TOTAL) & kPair12Mask]));
    } else if (LUT_MODE == 3u) {
        constexpr uint kPair12Mask = (1u << (12u + kLo)) - 1u;
        device const half2* plut = (device const half2*)(cb_u8 + 16u);
        w0 = half4(plut[win0 & kPair12Mask], plut[(win0 >> K_TOTAL) & kPair12Mask]);
        w1 = half4(plut[win1 & kPair12Mask], plut[(win1 >> K_TOTAL) & kPair12Mask]);
    } else if (LUT_MODE == 2u && K_TOTAL <= 3u) {
        constexpr uint kQuadMask = (1u << (10u + K_TOTAL + kLo)) - 1u;
        device const half4* qlut = (device const half4*)(cb_u8 + 16u);
        w0 = qlut[win0 & kQuadMask];
        w1 = qlut[win1 & kQuadMask];
    } else if (LUT_MODE == 1u) {
        constexpr uint kPairMask = (1u << (10u + kLo)) - 1u;
        device const half2* plut = (device const half2*)(cb_u8 + 16u);
        w0 = half4(plut[win0 & kPairMask], plut[(win0 >> K_TOTAL) & kPairMask]);
        w1 = half4(plut[win1 & kPairMask], plut[(win1 >> K_TOTAL) & kPairMask]);
    } else {
        w0 = t16_decode4_alu_half4<K_TOTAL>(win0);
        w1 = t16_decode4_alu_half4<K_TOTAL>(win1);
    }
}

inline void t16_load_x_rot_f4(
    device const bfloat* xt,
    uint lane,
    thread float4& x0,
    thread float4& x1
) {
    bfloat4 a0 = *(device const bfloat4*)(xt);
    bfloat4 a1 = *(device const bfloat4*)(xt + 4u);
    float rx[8] = { float(a0.x), float(a0.y), float(a0.z), float(a0.w), float(a1.x), float(a1.y), float(a1.z), float(a1.w) };
    laminar_moe_metal::fwht256_simd(rx, lane);
    x0 = float4(rx[0], rx[1], rx[2], rx[3]);
    x1 = float4(rx[4], rx[5], rx[6], rx[7]);
}

template <uint K_TOTAL, uint LUT_MODE>
inline void t16_gate_up_single_acc(
    device const bfloat* x_tok,
    device const uchar* gq_ptr,
    device const uchar* gs_ptr,
    device const uchar* uq_ptr,
    device const uchar* us_ptr,
    device const uchar* cb_u8,
    uint n_chunks,
    uint group_shift,
    uint pre_rotated,
    uint lane,
    thread float& ag_out,
    thread float& au_out
) {
    constexpr ulong kChBytes = 16ul * ulong(K_TOTAL);
    const bool is_ue4m4 = (group_shift & 0x80000000u) != 0u;
    const uint gshift = group_shift & 0x1fffffffu;
    float ag = 0.0f;
    float au = 0.0f;
    if (pre_rotated != 0u) {
        for (uint ch = 0u; ch < n_chunks; ++ch) {
            uint c0 = ch << 8u;
            uint s_idx = (c0 + lane * 8u) >> gshift;
            device const bfloat* xt = x_tok + c0;
            half4 x0 = half4(*(device const bfloat4*)(xt));
            half4 x1 = half4(*(device const bfloat4*)(xt + 4u));
            uint gw0, gw1;
            t16_s10_extract_pair<K_TOTAL>((device const uint*)(gq_ptr + ulong(ch) * kChBytes), lane, gw0, gw1);
            half4 wg0, wg1;
            t16_decode8_half4<K_TOTAL, LUT_MODE>(gw0, gw1, cb_u8, wg0, wg1);
            ag = fma(float(dot(wg0, x0) + dot(wg1, x1)), t16_load_scale_f32(gs_ptr, ulong(s_idx), is_ue4m4), ag);
            uint uw0, uw1;
            t16_s10_extract_pair<K_TOTAL>((device const uint*)(uq_ptr + ulong(ch) * kChBytes), lane, uw0, uw1);
            half4 wu0, wu1;
            t16_decode8_half4<K_TOTAL, LUT_MODE>(uw0, uw1, cb_u8, wu0, wu1);
            au = fma(float(dot(wu0, x0) + dot(wu1, x1)), t16_load_scale_f32(us_ptr, ulong(s_idx), is_ue4m4), au);
        }
    } else {
        for (uint ch = 0u; ch < n_chunks; ++ch) {
            uint c0 = ch << 8u;
            uint s_idx = (c0 + lane * 8u) >> gshift;
            float4 x0, x1;
            t16_load_x_rot_f4(x_tok + c0, lane, x0, x1);
            uint gw0, gw1;
            t16_s10_extract_pair<K_TOTAL>((device const uint*)(gq_ptr + ulong(ch) * kChBytes), lane, gw0, gw1);
            half4 wg0, wg1;
            t16_decode8_half4<K_TOTAL, LUT_MODE>(gw0, gw1, cb_u8, wg0, wg1);
            ag = fma(dot(float4(wg0), x0) + dot(float4(wg1), x1), t16_load_scale_f32(gs_ptr, ulong(s_idx), is_ue4m4), ag);
            uint uw0, uw1;
            t16_s10_extract_pair<K_TOTAL>((device const uint*)(uq_ptr + ulong(ch) * kChBytes), lane, uw0, uw1);
            half4 wu0, wu1;
            t16_decode8_half4<K_TOTAL, LUT_MODE>(uw0, uw1, cb_u8, wu0, wu1);
            au = fma(dot(float4(wu0), x0) + dot(float4(wu1), x1), t16_load_scale_f32(us_ptr, ulong(s_idx), is_ue4m4), au);
        }
    }
    ag_out = ag;
    au_out = au;
}

template <uint LUT_MODE>
inline void t16_emit_swiglu_row(
    device bfloat* expert_hidden,
    uint ts_v,
    uint inter_dim,
    uint out_n,
    float swiglu_limit,
    float ag_v,
    float au_v,
    uint lane
) {
    constexpr float inv_rms = (LUT_MODE == 4u) ? kT16GaussInvRms : kT16InvRms;
    float gv = simd_sum(ag_v) * inv_rms;
    float uv = simd_sum(au_v) * inv_rms;
    if (lane == 0u) {
        if (swiglu_limit > 0.0f) { gv = min(gv, swiglu_limit); uv = clamp(uv, -swiglu_limit, swiglu_limit); }
        expert_hidden[ulong(ts_v) * ulong(inter_dim) + ulong(out_n)] = bfloat(::silu_f32(gv) * uv);
    }
}

inline uint t16_fast_div_topk(uint tsv, uint topk, float inv_topk) {
    if (tsv < 0x00800000u) {
        uint q = uint(float(tsv) * inv_topk);
        return ((q + 1u) * topk <= tsv) ? (q + 1u) : ((q * topk > tsv) ? (q - 1u) : q);
    }
    return tsv / topk;
}

template <uint K_TOTAL, uint LUT_MODE>
inline void t16_gate_up_multi_prerot(
    device const bfloat* x,
    device const uint* sorted_tok_slot,
    device const uchar* gq_ptr,
    device const uchar* gs_ptr,
    device const uchar* uq_ptr,
    device const uchar* us_ptr,
    device const uchar* cb_u8,
    device bfloat* expert_hidden,
    uint start,
    uint end,
    uint topk,
    uint hidden_dim,
    uint inter_dim,
    uint out_n,
    uint n_chunks,
    uint group_shift,
    float swiglu_limit,
    uint lane
) {
    constexpr ulong kChBytes = 16ul * ulong(K_TOTAL);
    const bool is_ue4m4 = (group_shift & 0x80000000u) != 0u;
    const uint gshift = group_shift & 0x1fffffffu;
    float inv_topk = 1.0f / float(topk);
    uint idx = start;
    while (idx < end) {
        uint bc = min(4u, end - idx);
        if (bc == 1u) {
            uint ts0 = sorted_tok_slot[idx];
            uint tok0 = t16_fast_div_topk(ts0, topk, inv_topk);
            device const bfloat* x0p = x + ulong(tok0) * ulong(hidden_dim) + lane * 8u;
            float ag = 0.0f, au = 0.0f;
            for (uint ch = 0u; ch < n_chunks; ++ch) {
                uint c0 = ch << 8u;
                uint s_idx = (c0 + lane * 8u) >> gshift;
                half4 a0 = half4(*(device const bfloat4*)(x0p + c0));
                half4 a1 = half4(*(device const bfloat4*)(x0p + c0 + 4u));
                uint gw0, gw1, uw0, uw1;
                half4 wg0, wg1, wu0, wu1;
                t16_s10_extract_pair<K_TOTAL>((device const uint*)(gq_ptr + ulong(ch) * kChBytes), lane, gw0, gw1);
                t16_decode8_half4<K_TOTAL, LUT_MODE>(gw0, gw1, cb_u8, wg0, wg1);
                ag = fma(float(dot(wg0, a0) + dot(wg1, a1)), t16_load_scale_f32(gs_ptr, ulong(s_idx), is_ue4m4), ag);
                t16_s10_extract_pair<K_TOTAL>((device const uint*)(uq_ptr + ulong(ch) * kChBytes), lane, uw0, uw1);
                t16_decode8_half4<K_TOTAL, LUT_MODE>(uw0, uw1, cb_u8, wu0, wu1);
                au = fma(float(dot(wu0, a0) + dot(wu1, a1)), t16_load_scale_f32(us_ptr, ulong(s_idx), is_ue4m4), au);
            }
            t16_emit_swiglu_row<LUT_MODE>(expert_hidden, ts0, inter_dim, out_n, swiglu_limit, ag, au, lane);
        } else if (bc == 2u) {
            uint ts0 = sorted_tok_slot[idx];
            uint ts1 = sorted_tok_slot[idx + 1u];
            device const bfloat* x0p = x + ulong(t16_fast_div_topk(ts0, topk, inv_topk)) * ulong(hidden_dim) + lane * 8u;
            device const bfloat* x1p = x + ulong(t16_fast_div_topk(ts1, topk, inv_topk)) * ulong(hidden_dim) + lane * 8u;
            float ag0 = 0.0f, ag1 = 0.0f, au0 = 0.0f, au1 = 0.0f;
            for (uint ch = 0u; ch < n_chunks; ++ch) {
                uint c0 = ch << 8u;
                uint s_idx = (c0 + lane * 8u) >> gshift;
                float gsc = t16_load_scale_f32(gs_ptr, ulong(s_idx), is_ue4m4);
                float usc = t16_load_scale_f32(us_ptr, ulong(s_idx), is_ue4m4);
                half4 a0 = half4(*(device const bfloat4*)(x0p + c0));
                half4 a1 = half4(*(device const bfloat4*)(x0p + c0 + 4u));
                half4 b0 = half4(*(device const bfloat4*)(x1p + c0));
                half4 b1 = half4(*(device const bfloat4*)(x1p + c0 + 4u));
                uint gw0, gw1, uw0, uw1;
                half4 wg0, wg1, wu0, wu1;
                t16_s10_extract_pair<K_TOTAL>((device const uint*)(gq_ptr + ulong(ch) * kChBytes), lane, gw0, gw1);
                t16_decode8_half4<K_TOTAL, LUT_MODE>(gw0, gw1, cb_u8, wg0, wg1);
                ag0 = fma(float(dot(wg0, a0) + dot(wg1, a1)), gsc, ag0);
                ag1 = fma(float(dot(wg0, b0) + dot(wg1, b1)), gsc, ag1);
                t16_s10_extract_pair<K_TOTAL>((device const uint*)(uq_ptr + ulong(ch) * kChBytes), lane, uw0, uw1);
                t16_decode8_half4<K_TOTAL, LUT_MODE>(uw0, uw1, cb_u8, wu0, wu1);
                au0 = fma(float(dot(wu0, a0) + dot(wu1, a1)), usc, au0);
                au1 = fma(float(dot(wu0, b0) + dot(wu1, b1)), usc, au1);
            }
            t16_emit_swiglu_row<LUT_MODE>(expert_hidden, ts0, inter_dim, out_n, swiglu_limit, ag0, au0, lane);
            t16_emit_swiglu_row<LUT_MODE>(expert_hidden, ts1, inter_dim, out_n, swiglu_limit, ag1, au1, lane);
        } else {
            uint ts0 = sorted_tok_slot[idx];
            uint ts1 = sorted_tok_slot[idx + 1u];
            uint ts2 = sorted_tok_slot[idx + 2u];
            uint ts3 = (bc >= 4u) ? sorted_tok_slot[idx + 3u] : ts0;
            device const bfloat* x0p = x + ulong(t16_fast_div_topk(ts0, topk, inv_topk)) * ulong(hidden_dim) + lane * 8u;
            device const bfloat* x1p = x + ulong(t16_fast_div_topk(ts1, topk, inv_topk)) * ulong(hidden_dim) + lane * 8u;
            device const bfloat* x2p = x + ulong(t16_fast_div_topk(ts2, topk, inv_topk)) * ulong(hidden_dim) + lane * 8u;
            device const bfloat* x3p = x + ulong(t16_fast_div_topk(ts3, topk, inv_topk)) * ulong(hidden_dim) + lane * 8u;
            float ag0 = 0.0f, ag1 = 0.0f, ag2 = 0.0f, ag3 = 0.0f;
            float au0 = 0.0f, au1 = 0.0f, au2 = 0.0f, au3 = 0.0f;
            for (uint ch = 0u; ch < n_chunks; ++ch) {
                uint c0 = ch << 8u;
                uint s_idx = (c0 + lane * 8u) >> gshift;
                float gsc = t16_load_scale_f32(gs_ptr, ulong(s_idx), is_ue4m4);
                float usc = t16_load_scale_f32(us_ptr, ulong(s_idx), is_ue4m4);
                uint gw0, gw1, uw0, uw1;
                t16_s10_extract_pair<K_TOTAL>((device const uint*)(gq_ptr + ulong(ch) * kChBytes), lane, gw0, gw1);
                half4 wg0, wg1;
                t16_decode8_half4<K_TOTAL, LUT_MODE>(gw0, gw1, cb_u8, wg0, wg1);
                t16_s10_extract_pair<K_TOTAL>((device const uint*)(uq_ptr + ulong(ch) * kChBytes), lane, uw0, uw1);
                half4 wu0, wu1;
                t16_decode8_half4<K_TOTAL, LUT_MODE>(uw0, uw1, cb_u8, wu0, wu1);
                {
                    half4 a0 = half4(*(device const bfloat4*)(x0p + c0));
                    half4 a1 = half4(*(device const bfloat4*)(x0p + c0 + 4u));
                    ag0 = fma(float(dot(wg0, a0) + dot(wg1, a1)), gsc, ag0);
                    au0 = fma(float(dot(wu0, a0) + dot(wu1, a1)), usc, au0);
                }
                {
                    half4 a0 = half4(*(device const bfloat4*)(x1p + c0));
                    half4 a1 = half4(*(device const bfloat4*)(x1p + c0 + 4u));
                    ag1 = fma(float(dot(wg0, a0) + dot(wg1, a1)), gsc, ag1);
                    au1 = fma(float(dot(wu0, a0) + dot(wu1, a1)), usc, au1);
                }
                {
                    half4 a0 = half4(*(device const bfloat4*)(x2p + c0));
                    half4 a1 = half4(*(device const bfloat4*)(x2p + c0 + 4u));
                    ag2 = fma(float(dot(wg0, a0) + dot(wg1, a1)), gsc, ag2);
                    au2 = fma(float(dot(wu0, a0) + dot(wu1, a1)), usc, au2);
                }
                if (bc >= 4u) {
                    half4 a0 = half4(*(device const bfloat4*)(x3p + c0));
                    half4 a1 = half4(*(device const bfloat4*)(x3p + c0 + 4u));
                    ag3 = fma(float(dot(wg0, a0) + dot(wg1, a1)), gsc, ag3);
                    au3 = fma(float(dot(wu0, a0) + dot(wu1, a1)), usc, au3);
                }
            }
            t16_emit_swiglu_row<LUT_MODE>(expert_hidden, ts0, inter_dim, out_n, swiglu_limit, ag0, au0, lane);
            t16_emit_swiglu_row<LUT_MODE>(expert_hidden, ts1, inter_dim, out_n, swiglu_limit, ag1, au1, lane);
            t16_emit_swiglu_row<LUT_MODE>(expert_hidden, ts2, inter_dim, out_n, swiglu_limit, ag2, au2, lane);
            if (bc >= 4u) t16_emit_swiglu_row<LUT_MODE>(expert_hidden, ts3, inter_dim, out_n, swiglu_limit, ag3, au3, lane);
        }
        idx += bc;
    }
}

template <uint K_TOTAL, uint LUT_MODE>
[[noinline]] void t16_gate_up_multi_rot(
    device const bfloat* x,
    device const uint* sorted_tok_slot,
    device const uchar* gq_ptr,
    device const uchar* gs_ptr,
    device const uchar* uq_ptr,
    device const uchar* us_ptr,
    device const uchar* cb_u8,
    device bfloat* expert_hidden,
    uint start,
    uint end,
    uint topk,
    uint hidden_dim,
    uint inter_dim,
    uint out_n,
    uint n_chunks,
    uint group_shift,
    float swiglu_limit,
    uint lane
) {
    constexpr ulong kChBytes = 16ul * ulong(K_TOTAL);
    const bool is_ue4m4 = (group_shift & 0x80000000u) != 0u;
    const uint gshift = group_shift & 0x1fffffffu;
    uint idx = start;
    while (idx < end) {
        uint bc = min(4u, end - idx);
        uint ts0 = sorted_tok_slot[idx];
        uint ts1 = (bc >= 2u) ? sorted_tok_slot[idx + 1u] : ts0;
        uint ts2 = (bc >= 3u) ? sorted_tok_slot[idx + 2u] : ts0;
        uint ts3 = (bc >= 4u) ? sorted_tok_slot[idx + 3u] : ts0;
        device const bfloat* x0p = x + ulong(ts0 / topk) * ulong(hidden_dim) + lane * 8u;
        device const bfloat* x1p = x + ulong(ts1 / topk) * ulong(hidden_dim) + lane * 8u;
        device const bfloat* x2p = x + ulong(ts2 / topk) * ulong(hidden_dim) + lane * 8u;
        device const bfloat* x3p = x + ulong(ts3 / topk) * ulong(hidden_dim) + lane * 8u;
        float ag0 = 0.0f, ag1 = 0.0f, ag2 = 0.0f, ag3 = 0.0f;
        float au0 = 0.0f, au1 = 0.0f, au2 = 0.0f, au3 = 0.0f;
        for (uint ch = 0u; ch < n_chunks; ++ch) {
            uint c0 = ch << 8u;
            uint s_idx = (c0 + lane * 8u) >> gshift;
            float gsc = t16_load_scale_f32(gs_ptr, ulong(s_idx), is_ue4m4);
            float usc = t16_load_scale_f32(us_ptr, ulong(s_idx), is_ue4m4);
            uint gw0, gw1, uw0, uw1;
            t16_s10_extract_pair<K_TOTAL>((device const uint*)(gq_ptr + ulong(ch) * kChBytes), lane, gw0, gw1);
            half4 wg0, wg1;
            t16_decode8_half4<K_TOTAL, LUT_MODE>(gw0, gw1, cb_u8, wg0, wg1);
            t16_s10_extract_pair<K_TOTAL>((device const uint*)(uq_ptr + ulong(ch) * kChBytes), lane, uw0, uw1);
            half4 wu0, wu1;
            t16_decode8_half4<K_TOTAL, LUT_MODE>(uw0, uw1, cb_u8, wu0, wu1);
            float4 fwg0 = float4(wg0), fwg1 = float4(wg1);
            float4 fwu0 = float4(wu0), fwu1 = float4(wu1);
            {
                float4 a0, a1;
                t16_load_x_rot_f4(x0p + c0, lane, a0, a1);
                ag0 = fma(dot(fwg0, a0) + dot(fwg1, a1), gsc, ag0);
                au0 = fma(dot(fwu0, a0) + dot(fwu1, a1), usc, au0);
            }
            if (bc >= 2u) {
                float4 a0, a1;
                t16_load_x_rot_f4(x1p + c0, lane, a0, a1);
                ag1 = fma(dot(fwg0, a0) + dot(fwg1, a1), gsc, ag1);
                au1 = fma(dot(fwu0, a0) + dot(fwu1, a1), usc, au1);
            }
            if (bc >= 3u) {
                float4 a0, a1;
                t16_load_x_rot_f4(x2p + c0, lane, a0, a1);
                ag2 = fma(dot(fwg0, a0) + dot(fwg1, a1), gsc, ag2);
                au2 = fma(dot(fwu0, a0) + dot(fwu1, a1), usc, au2);
            }
            if (bc >= 4u) {
                float4 a0, a1;
                t16_load_x_rot_f4(x3p + c0, lane, a0, a1);
                ag3 = fma(dot(fwg0, a0) + dot(fwg1, a1), gsc, ag3);
                au3 = fma(dot(fwu0, a0) + dot(fwu1, a1), usc, au3);
            }
        }
        t16_emit_swiglu_row<LUT_MODE>(expert_hidden, ts0, inter_dim, out_n, swiglu_limit, ag0, au0, lane);
        if (bc >= 2u) t16_emit_swiglu_row<LUT_MODE>(expert_hidden, ts1, inter_dim, out_n, swiglu_limit, ag1, au1, lane);
        if (bc >= 3u) t16_emit_swiglu_row<LUT_MODE>(expert_hidden, ts2, inter_dim, out_n, swiglu_limit, ag2, au2, lane);
        if (bc >= 4u) t16_emit_swiglu_row<LUT_MODE>(expert_hidden, ts3, inter_dim, out_n, swiglu_limit, ag3, au3, lane);
        idx += bc;
    }
}

template <uint K_TOTAL, uint LUT_MODE>
inline void t16_gate_up_multi_loop(
    device const bfloat* x,
    device const uint* sorted_tok_slot,
    device const uchar* gq_ptr,
    device const uchar* gs_ptr,
    device const uchar* uq_ptr,
    device const uchar* us_ptr,
    device const uchar* cb_u8,
    device bfloat* expert_hidden,
    uint start,
    uint end,
    uint topk,
    uint hidden_dim,
    uint inter_dim,
    uint out_n,
    uint n_chunks,
    uint group_shift,
    float swiglu_limit,
    uint pre_rotated,
    uint lane
) {
    if (pre_rotated != 0u) {
        t16_gate_up_multi_prerot<K_TOTAL, LUT_MODE>(x, sorted_tok_slot, gq_ptr, gs_ptr, uq_ptr, us_ptr, cb_u8, expert_hidden, start, end, topk, hidden_dim, inter_dim, out_n, n_chunks, group_shift, swiglu_limit, lane);
    } else {
        t16_gate_up_multi_rot<K_TOTAL, LUT_MODE>(x, sorted_tok_slot, gq_ptr, gs_ptr, uq_ptr, us_ptr, cb_u8, expert_hidden, start, end, topk, hidden_dim, inter_dim, out_n, n_chunks, group_shift, swiglu_limit, lane);
    }
}

template <uint K_TOTAL, uint LUT_MODE>
[[noinline]] float4 t16_w2_t1_4rows_prerot(
    device const bfloat* expert_hidden,
    device const float* topk_weights,
    device const uint* unique_expert_ids,
    device const uint* csr_offsets,
    device const uint* sorted_tok_slot,
    device const uchar* w2_q,
    device const half* w2_s,
    device const uchar* cb_u8,
    uint n_uniq,
    uint latent_dim,
    uint hidden_dim,
    uint out_d0,
    uint r1,
    uint r2,
    uint r3,
    uint n_chunks,
    uint row_bytes,
    uint row_scales,
    uint group_shift,
    uint sg,
    uint lane
) {
    constexpr ulong kChBytes = 16ul * ulong(K_TOTAL);
    const bool is_ue4m4 = (group_shift & 0x80000000u) != 0u;
    const uint gshift = group_shift & 0x1fffffffu;
    ulong rb = ulong(row_bytes);
    ulong rs = ulong(row_scales);
    ulong rs_bytes = is_ue4m4 ? rs : (rs << 1ul);
    float tot0 = 0.0f, tot1 = 0.0f, tot2 = 0.0f, tot3 = 0.0f;
    for (uint u = sg; u < n_uniq; u += 4u) {
        uint start = csr_offsets[u];
        uint end = csr_offsets[u + 1u];
        if (start >= end) continue;
        uint expert_id = unique_expert_ids[u];
        ulong base_row = ulong(expert_id) * ulong(latent_dim) + ulong(out_d0);
        device const uchar* q0 = w2_q + base_row * rb;
        device const uchar* s0 = (device const uchar*)w2_s + base_row * rs_bytes;
        for (uint idx = start; idx < end; ++idx) {
            uint ts0 = sorted_tok_slot[idx];
            device const bfloat* h0 = expert_hidden + ulong(ts0) * ulong(hidden_dim) + lane * 8u;
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            for (uint ch = 0u; ch < n_chunks; ++ch) {
                uint c0 = ch << 8u;
                uint s_idx = (c0 + lane * 8u) >> gshift;
                half4 x0 = half4(*(device const bfloat4*)(h0 + c0));
                half4 x1 = half4(*(device const bfloat4*)(h0 + c0 + 4u));
                ulong ch_off = ulong(ch) * kChBytes;
                uint w0, w1;
                half4 wv0, wv1;
                t16_s10_extract_pair<K_TOTAL>((device const uint*)(q0 + ch_off), lane, w0, w1);
                t16_decode8_half4<K_TOTAL, LUT_MODE>(w0, w1, cb_u8, wv0, wv1);
                a0 = fma(float(dot(wv0, x0) + dot(wv1, x1)), t16_load_scale_f32(s0, ulong(s_idx), is_ue4m4), a0);
                t16_s10_extract_pair<K_TOTAL>((device const uint*)(q0 + ulong(r1) * rb + ch_off), lane, w0, w1);
                t16_decode8_half4<K_TOTAL, LUT_MODE>(w0, w1, cb_u8, wv0, wv1);
                a1 = fma(float(dot(wv0, x0) + dot(wv1, x1)), t16_load_scale_f32(s0, ulong(r1) * rs + ulong(s_idx), is_ue4m4), a1);
                t16_s10_extract_pair<K_TOTAL>((device const uint*)(q0 + ulong(r2) * rb + ch_off), lane, w0, w1);
                t16_decode8_half4<K_TOTAL, LUT_MODE>(w0, w1, cb_u8, wv0, wv1);
                a2 = fma(float(dot(wv0, x0) + dot(wv1, x1)), t16_load_scale_f32(s0, ulong(r2) * rs + ulong(s_idx), is_ue4m4), a2);
                t16_s10_extract_pair<K_TOTAL>((device const uint*)(q0 + ulong(r3) * rb + ch_off), lane, w0, w1);
                t16_decode8_half4<K_TOTAL, LUT_MODE>(w0, w1, cb_u8, wv0, wv1);
                a3 = fma(float(dot(wv0, x0) + dot(wv1, x1)), t16_load_scale_f32(s0, ulong(r3) * rs + ulong(s_idx), is_ue4m4), a3);
            }
            float tw = topk_weights[ts0];
            tot0 = fma(a0, tw, tot0);
            tot1 = fma(a1, tw, tot1);
            tot2 = fma(a2, tw, tot2);
            tot3 = fma(a3, tw, tot3);
        }
    }
    constexpr float inv_rms = (LUT_MODE == 4u) ? kT16GaussInvRms : kT16InvRms;
    return float4(
        simd_sum(tot0) * inv_rms,
        simd_sum(tot1) * inv_rms,
        simd_sum(tot2) * inv_rms,
        simd_sum(tot3) * inv_rms
    );
}

template <uint K_TOTAL, uint LUT_MODE>
[[noinline]] float4 t16_w2_t1_4rows_rot(
    device const bfloat* expert_hidden,
    device const float* topk_weights,
    device const uint* unique_expert_ids,
    device const uint* csr_offsets,
    device const uint* sorted_tok_slot,
    device const uchar* w2_q,
    device const half* w2_s,
    device const uchar* cb_u8,
    uint n_uniq,
    uint latent_dim,
    uint hidden_dim,
    uint out_d0,
    uint r1,
    uint r2,
    uint r3,
    uint n_chunks,
    uint row_bytes,
    uint row_scales,
    uint group_shift,
    uint sg,
    uint lane
) {
    constexpr ulong kChBytes = 16ul * ulong(K_TOTAL);
    const bool is_ue4m4 = (group_shift & 0x80000000u) != 0u;
    const uint gshift = group_shift & 0x1fffffffu;
    ulong rb = ulong(row_bytes);
    ulong rs = ulong(row_scales);
    ulong rs_bytes = is_ue4m4 ? rs : (rs << 1ul);
    float tot0 = 0.0f, tot1 = 0.0f, tot2 = 0.0f, tot3 = 0.0f;
    for (uint u = sg; u < n_uniq; u += 4u) {
        uint start = csr_offsets[u];
        uint end = csr_offsets[u + 1u];
        if (start >= end) continue;
        uint expert_id = unique_expert_ids[u];
        ulong base_row = ulong(expert_id) * ulong(latent_dim) + ulong(out_d0);
        device const uchar* q0 = w2_q + base_row * rb;
        device const uchar* s0 = (device const uchar*)w2_s + base_row * rs_bytes;
        for (uint idx = start; idx < end; ++idx) {
            uint ts0 = sorted_tok_slot[idx];
            device const bfloat* h0 = expert_hidden + ulong(ts0) * ulong(hidden_dim) + lane * 8u;
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            for (uint ch = 0u; ch < n_chunks; ++ch) {
                uint c0 = ch << 8u;
                uint s_idx = (c0 + lane * 8u) >> gshift;
                float4 x0, x1;
                t16_load_x_rot_f4(h0 + c0, lane, x0, x1);
                ulong ch_off = ulong(ch) * kChBytes;
                uint w0, w1;
                half4 wv0, wv1;
                t16_s10_extract_pair<K_TOTAL>((device const uint*)(q0 + ch_off), lane, w0, w1);
                t16_decode8_half4<K_TOTAL, LUT_MODE>(w0, w1, cb_u8, wv0, wv1);
                a0 = fma(dot(float4(wv0), x0) + dot(float4(wv1), x1), t16_load_scale_f32(s0, ulong(s_idx), is_ue4m4), a0);
                t16_s10_extract_pair<K_TOTAL>((device const uint*)(q0 + ulong(r1) * rb + ch_off), lane, w0, w1);
                t16_decode8_half4<K_TOTAL, LUT_MODE>(w0, w1, cb_u8, wv0, wv1);
                a1 = fma(dot(float4(wv0), x0) + dot(float4(wv1), x1), t16_load_scale_f32(s0, ulong(r1) * rs + ulong(s_idx), is_ue4m4), a1);
                t16_s10_extract_pair<K_TOTAL>((device const uint*)(q0 + ulong(r2) * rb + ch_off), lane, w0, w1);
                t16_decode8_half4<K_TOTAL, LUT_MODE>(w0, w1, cb_u8, wv0, wv1);
                a2 = fma(dot(float4(wv0), x0) + dot(float4(wv1), x1), t16_load_scale_f32(s0, ulong(r2) * rs + ulong(s_idx), is_ue4m4), a2);
                t16_s10_extract_pair<K_TOTAL>((device const uint*)(q0 + ulong(r3) * rb + ch_off), lane, w0, w1);
                t16_decode8_half4<K_TOTAL, LUT_MODE>(w0, w1, cb_u8, wv0, wv1);
                a3 = fma(dot(float4(wv0), x0) + dot(float4(wv1), x1), t16_load_scale_f32(s0, ulong(r3) * rs + ulong(s_idx), is_ue4m4), a3);
            }
            float tw = topk_weights[ts0];
            tot0 = fma(a0, tw, tot0);
            tot1 = fma(a1, tw, tot1);
            tot2 = fma(a2, tw, tot2);
            tot3 = fma(a3, tw, tot3);
        }
    }
    constexpr float inv_rms = (LUT_MODE == 4u) ? kT16GaussInvRms : kT16InvRms;
    return float4(
        simd_sum(tot0) * inv_rms,
        simd_sum(tot1) * inv_rms,
        simd_sum(tot2) * inv_rms,
        simd_sum(tot3) * inv_rms
    );
}

template <uint K_TOTAL, uint LUT_MODE>
inline void t16_w2_4rows_1tok_prerot(
    device const bfloat* h0,
    device const uchar* q0,
    device const uchar* s0,
    device const uchar* cb_u8,
    threadgroup float* s_sg,
    uint lt0,
    float tw0,
    uint r1,
    uint r2,
    uint r3,
    ulong rb,
    ulong rs,
    uint n_chunks,
    uint group_shift,
    uint lane
) {
    constexpr ulong kChBytes = 16ul * ulong(K_TOTAL);
    const bool is_ue4m4 = (group_shift & 0x80000000u) != 0u;
    const uint gshift = group_shift & 0x1fffffffu;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint ch = 0u; ch < n_chunks; ++ch) {
        uint c0 = ch << 8u;
        uint s_idx = (c0 + lane * 8u) >> gshift;
        half4 x0 = half4(*(device const bfloat4*)(h0 + c0));
        half4 x1 = half4(*(device const bfloat4*)(h0 + c0 + 4u));
        ulong ch_off = ulong(ch) * kChBytes;
        uint w0, w1;
        half4 wv0, wv1;
        t16_s10_extract_pair<K_TOTAL>((device const uint*)(q0 + ch_off), lane, w0, w1);
        t16_decode8_half4<K_TOTAL, LUT_MODE>(w0, w1, cb_u8, wv0, wv1);
        a0 = fma(float(dot(wv0, x0) + dot(wv1, x1)), t16_load_scale_f32(s0, ulong(s_idx), is_ue4m4), a0);
        t16_s10_extract_pair<K_TOTAL>((device const uint*)(q0 + ulong(r1) * rb + ch_off), lane, w0, w1);
        t16_decode8_half4<K_TOTAL, LUT_MODE>(w0, w1, cb_u8, wv0, wv1);
        a1 = fma(float(dot(wv0, x0) + dot(wv1, x1)), t16_load_scale_f32(s0, ulong(r1) * rs + ulong(s_idx), is_ue4m4), a1);
        t16_s10_extract_pair<K_TOTAL>((device const uint*)(q0 + ulong(r2) * rb + ch_off), lane, w0, w1);
        t16_decode8_half4<K_TOTAL, LUT_MODE>(w0, w1, cb_u8, wv0, wv1);
        a2 = fma(float(dot(wv0, x0) + dot(wv1, x1)), t16_load_scale_f32(s0, ulong(r2) * rs + ulong(s_idx), is_ue4m4), a2);
        t16_s10_extract_pair<K_TOTAL>((device const uint*)(q0 + ulong(r3) * rb + ch_off), lane, w0, w1);
        t16_decode8_half4<K_TOTAL, LUT_MODE>(w0, w1, cb_u8, wv0, wv1);
        a3 = fma(float(dot(wv0, x0) + dot(wv1, x1)), t16_load_scale_f32(s0, ulong(r3) * rs + ulong(s_idx), is_ue4m4), a3);
    }
    float v0 = simd_sum(a0), v1 = simd_sum(a1), v2 = simd_sum(a2), v3 = simd_sum(a3);
    if (lane == 0u) {
        s_sg[lt0] = fma(v0, tw0, s_sg[lt0]);
        s_sg[8u + lt0] = fma(v1, tw0, s_sg[8u + lt0]);
        s_sg[16u + lt0] = fma(v2, tw0, s_sg[16u + lt0]);
        s_sg[24u + lt0] = fma(v3, tw0, s_sg[24u + lt0]);
    }
}

template <uint K_TOTAL, uint LUT_MODE>
inline void t16_w2_4rows_2tok_prerot(
    device const bfloat* h0,
    device const bfloat* h1,
    device const uchar* q0,
    device const uchar* s0,
    device const uchar* cb_u8,
    threadgroup float* s_sg,
    uint lt0,
    uint lt1,
    float tw0,
    float tw1,
    uint r1,
    uint r2,
    uint r3,
    ulong rb,
    ulong rs,
    uint n_chunks,
    uint group_shift,
    uint lane
) {
    constexpr ulong kChBytes = 16ul * ulong(K_TOTAL);
    const bool is_ue4m4 = (group_shift & 0x80000000u) != 0u;
    const uint gshift = group_shift & 0x1fffffffu;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
    for (uint ch = 0u; ch < n_chunks; ++ch) {
        uint c0 = ch << 8u;
        uint s_idx = (c0 + lane * 8u) >> gshift;
        half4 x0a = half4(*(device const bfloat4*)(h0 + c0));
        half4 x1a = half4(*(device const bfloat4*)(h0 + c0 + 4u));
        half4 x0b = half4(*(device const bfloat4*)(h1 + c0));
        half4 x1b = half4(*(device const bfloat4*)(h1 + c0 + 4u));
        ulong ch_off = ulong(ch) * kChBytes;
        uint w0, w1;
        half4 wv0, wv1;
        float sc;

        sc = t16_load_scale_f32(s0, ulong(s_idx), is_ue4m4);
        t16_s10_extract_pair<K_TOTAL>((device const uint*)(q0 + ch_off), lane, w0, w1);
        t16_decode8_half4<K_TOTAL, LUT_MODE>(w0, w1, cb_u8, wv0, wv1);
        a0 = fma(float(dot(wv0, x0a) + dot(wv1, x1a)), sc, a0);
        b0 = fma(float(dot(wv0, x0b) + dot(wv1, x1b)), sc, b0);

        sc = t16_load_scale_f32(s0, ulong(r1) * rs + ulong(s_idx), is_ue4m4);
        t16_s10_extract_pair<K_TOTAL>((device const uint*)(q0 + ulong(r1) * rb + ch_off), lane, w0, w1);
        t16_decode8_half4<K_TOTAL, LUT_MODE>(w0, w1, cb_u8, wv0, wv1);
        a1 = fma(float(dot(wv0, x0a) + dot(wv1, x1a)), sc, a1);
        b1 = fma(float(dot(wv0, x0b) + dot(wv1, x1b)), sc, b1);

        sc = t16_load_scale_f32(s0, ulong(r2) * rs + ulong(s_idx), is_ue4m4);
        t16_s10_extract_pair<K_TOTAL>((device const uint*)(q0 + ulong(r2) * rb + ch_off), lane, w0, w1);
        t16_decode8_half4<K_TOTAL, LUT_MODE>(w0, w1, cb_u8, wv0, wv1);
        a2 = fma(float(dot(wv0, x0a) + dot(wv1, x1a)), sc, a2);
        b2 = fma(float(dot(wv0, x0b) + dot(wv1, x1b)), sc, b2);

        sc = t16_load_scale_f32(s0, ulong(r3) * rs + ulong(s_idx), is_ue4m4);
        t16_s10_extract_pair<K_TOTAL>((device const uint*)(q0 + ulong(r3) * rb + ch_off), lane, w0, w1);
        t16_decode8_half4<K_TOTAL, LUT_MODE>(w0, w1, cb_u8, wv0, wv1);
        a3 = fma(float(dot(wv0, x0a) + dot(wv1, x1a)), sc, a3);
        b3 = fma(float(dot(wv0, x0b) + dot(wv1, x1b)), sc, b3);
    }
    float va0 = simd_sum(a0), va1 = simd_sum(a1), va2 = simd_sum(a2), va3 = simd_sum(a3);
    float vb0 = simd_sum(b0), vb1 = simd_sum(b1), vb2 = simd_sum(b2), vb3 = simd_sum(b3);
    if (lane == 0u) {
        s_sg[lt0] = fma(va0, tw0, s_sg[lt0]);
        s_sg[8u + lt0] = fma(va1, tw0, s_sg[8u + lt0]);
        s_sg[16u + lt0] = fma(va2, tw0, s_sg[16u + lt0]);
        s_sg[24u + lt0] = fma(va3, tw0, s_sg[24u + lt0]);
        s_sg[lt1] = fma(vb0, tw1, s_sg[lt1]);
        s_sg[8u + lt1] = fma(vb1, tw1, s_sg[8u + lt1]);
        s_sg[16u + lt1] = fma(vb2, tw1, s_sg[16u + lt1]);
        s_sg[24u + lt1] = fma(vb3, tw1, s_sg[24u + lt1]);
    }
}

template <uint K_TOTAL, uint LUT_MODE>
inline void t16_w2_4rows_3tok_prerot(
    device const bfloat* h0,
    device const bfloat* h1,
    device const bfloat* h2,
    device const uchar* q0,
    device const uchar* s0,
    device const uchar* cb_u8,
    threadgroup float* s_sg,
    uint lt0,
    uint lt1,
    uint lt2,
    float tw0,
    float tw1,
    float tw2,
    uint r1,
    uint r2,
    uint r3,
    ulong rb,
    ulong rs,
    uint n_chunks,
    uint group_shift,
    uint lane
) {
    constexpr ulong kChBytes = 16ul * ulong(K_TOTAL);
    const bool is_ue4m4 = (group_shift & 0x80000000u) != 0u;
    const uint gshift = group_shift & 0x1fffffffu;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
    float c0v = 0.0f, c1v = 0.0f, c2v = 0.0f, c3v = 0.0f;
    for (uint ch = 0u; ch < n_chunks; ++ch) {
        uint c0 = ch << 8u;
        uint s_idx = (c0 + lane * 8u) >> gshift;
        half4 x0a = half4(*(device const bfloat4*)(h0 + c0));
        half4 x1a = half4(*(device const bfloat4*)(h0 + c0 + 4u));
        half4 x0b = half4(*(device const bfloat4*)(h1 + c0));
        half4 x1b = half4(*(device const bfloat4*)(h1 + c0 + 4u));
        half4 x0c = half4(*(device const bfloat4*)(h2 + c0));
        half4 x1c = half4(*(device const bfloat4*)(h2 + c0 + 4u));
        ulong ch_off = ulong(ch) * kChBytes;
        uint w0, w1;
        half4 wv0, wv1;
        float sc;

        sc = t16_load_scale_f32(s0, ulong(s_idx), is_ue4m4);
        t16_s10_extract_pair<K_TOTAL>((device const uint*)(q0 + ch_off), lane, w0, w1);
        t16_decode8_half4<K_TOTAL, LUT_MODE>(w0, w1, cb_u8, wv0, wv1);
        a0 = fma(float(dot(wv0, x0a) + dot(wv1, x1a)), sc, a0);
        b0 = fma(float(dot(wv0, x0b) + dot(wv1, x1b)), sc, b0);
        c0v = fma(float(dot(wv0, x0c) + dot(wv1, x1c)), sc, c0v);

        sc = t16_load_scale_f32(s0, ulong(r1) * rs + ulong(s_idx), is_ue4m4);
        t16_s10_extract_pair<K_TOTAL>((device const uint*)(q0 + ulong(r1) * rb + ch_off), lane, w0, w1);
        t16_decode8_half4<K_TOTAL, LUT_MODE>(w0, w1, cb_u8, wv0, wv1);
        a1 = fma(float(dot(wv0, x0a) + dot(wv1, x1a)), sc, a1);
        b1 = fma(float(dot(wv0, x0b) + dot(wv1, x1b)), sc, b1);
        c1v = fma(float(dot(wv0, x0c) + dot(wv1, x1c)), sc, c1v);

        sc = t16_load_scale_f32(s0, ulong(r2) * rs + ulong(s_idx), is_ue4m4);
        t16_s10_extract_pair<K_TOTAL>((device const uint*)(q0 + ulong(r2) * rb + ch_off), lane, w0, w1);
        t16_decode8_half4<K_TOTAL, LUT_MODE>(w0, w1, cb_u8, wv0, wv1);
        a2 = fma(float(dot(wv0, x0a) + dot(wv1, x1a)), sc, a2);
        b2 = fma(float(dot(wv0, x0b) + dot(wv1, x1b)), sc, b2);
        c2v = fma(float(dot(wv0, x0c) + dot(wv1, x1c)), sc, c2v);

        sc = t16_load_scale_f32(s0, ulong(r3) * rs + ulong(s_idx), is_ue4m4);
        t16_s10_extract_pair<K_TOTAL>((device const uint*)(q0 + ulong(r3) * rb + ch_off), lane, w0, w1);
        t16_decode8_half4<K_TOTAL, LUT_MODE>(w0, w1, cb_u8, wv0, wv1);
        a3 = fma(float(dot(wv0, x0a) + dot(wv1, x1a)), sc, a3);
        b3 = fma(float(dot(wv0, x0b) + dot(wv1, x1b)), sc, b3);
        c3v = fma(float(dot(wv0, x0c) + dot(wv1, x1c)), sc, c3v);
    }
    float va0 = simd_sum(a0), va1 = simd_sum(a1), va2 = simd_sum(a2), va3 = simd_sum(a3);
    float vb0 = simd_sum(b0), vb1 = simd_sum(b1), vb2 = simd_sum(b2), vb3 = simd_sum(b3);
    float vc0 = simd_sum(c0v), vc1 = simd_sum(c1v), vc2 = simd_sum(c2v), vc3 = simd_sum(c3v);
    if (lane == 0u) {
        s_sg[lt0] = fma(va0, tw0, s_sg[lt0]); s_sg[8u + lt0] = fma(va1, tw0, s_sg[8u + lt0]);
        s_sg[16u + lt0] = fma(va2, tw0, s_sg[16u + lt0]); s_sg[24u + lt0] = fma(va3, tw0, s_sg[24u + lt0]);
        s_sg[lt1] = fma(vb0, tw1, s_sg[lt1]); s_sg[8u + lt1] = fma(vb1, tw1, s_sg[8u + lt1]);
        s_sg[16u + lt1] = fma(vb2, tw1, s_sg[16u + lt1]); s_sg[24u + lt1] = fma(vb3, tw1, s_sg[24u + lt1]);
        s_sg[lt2] = fma(vc0, tw2, s_sg[lt2]); s_sg[8u + lt2] = fma(vc1, tw2, s_sg[8u + lt2]);
        s_sg[16u + lt2] = fma(vc2, tw2, s_sg[16u + lt2]); s_sg[24u + lt2] = fma(vc3, tw2, s_sg[24u + lt2]);
    }
}

template <uint K_TOTAL, uint LUT_MODE>
inline void t16_w2_4rows_4tok_prerot(
    device const bfloat* h0,
    device const bfloat* h1,
    device const bfloat* h2,
    device const bfloat* h3,
    device const uchar* q0,
    device const uchar* s0,
    device const uchar* cb_u8,
    threadgroup float* s_sg,
    uint lt0,
    uint lt1,
    uint lt2,
    uint lt3,
    float tw0,
    float tw1,
    float tw2,
    float tw3,
    uint r1,
    uint r2,
    uint r3,
    ulong rb,
    ulong rs,
    uint n_chunks,
    uint group_shift,
    uint lane
) {
    constexpr ulong kChBytes = 16ul * ulong(K_TOTAL);
    const bool is_ue4m4 = (group_shift & 0x80000000u) != 0u;
    const uint gshift = group_shift & 0x1fffffffu;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
    float c0v = 0.0f, c1v = 0.0f, c2v = 0.0f, c3v = 0.0f;
    float d0v = 0.0f, d1v = 0.0f, d2v = 0.0f, d3v = 0.0f;
    for (uint ch = 0u; ch < n_chunks; ++ch) {
        uint c0 = ch << 8u;
        uint s_idx = (c0 + lane * 8u) >> gshift;
        half4 x0a = half4(*(device const bfloat4*)(h0 + c0)), x1a = half4(*(device const bfloat4*)(h0 + c0 + 4u));
        half4 x0b = half4(*(device const bfloat4*)(h1 + c0)), x1b = half4(*(device const bfloat4*)(h1 + c0 + 4u));
        half4 x0c = half4(*(device const bfloat4*)(h2 + c0)), x1c = half4(*(device const bfloat4*)(h2 + c0 + 4u));
        half4 x0d = half4(*(device const bfloat4*)(h3 + c0)), x1d = half4(*(device const bfloat4*)(h3 + c0 + 4u));
        ulong ch_off = ulong(ch) * kChBytes;
        uint w0, w1;
        half4 wv0, wv1;
        float sc;

        sc = t16_load_scale_f32(s0, ulong(s_idx), is_ue4m4);
        t16_s10_extract_pair<K_TOTAL>((device const uint*)(q0 + ch_off), lane, w0, w1);
        t16_decode8_half4<K_TOTAL, LUT_MODE>(w0, w1, cb_u8, wv0, wv1);
        a0 = fma(float(dot(wv0, x0a) + dot(wv1, x1a)), sc, a0);
        b0 = fma(float(dot(wv0, x0b) + dot(wv1, x1b)), sc, b0);
        c0v = fma(float(dot(wv0, x0c) + dot(wv1, x1c)), sc, c0v);
        d0v = fma(float(dot(wv0, x0d) + dot(wv1, x1d)), sc, d0v);

        sc = t16_load_scale_f32(s0, ulong(r1) * rs + ulong(s_idx), is_ue4m4);
        t16_s10_extract_pair<K_TOTAL>((device const uint*)(q0 + ulong(r1) * rb + ch_off), lane, w0, w1);
        t16_decode8_half4<K_TOTAL, LUT_MODE>(w0, w1, cb_u8, wv0, wv1);
        a1 = fma(float(dot(wv0, x0a) + dot(wv1, x1a)), sc, a1);
        b1 = fma(float(dot(wv0, x0b) + dot(wv1, x1b)), sc, b1);
        c1v = fma(float(dot(wv0, x0c) + dot(wv1, x1c)), sc, c1v);
        d1v = fma(float(dot(wv0, x0d) + dot(wv1, x1d)), sc, d1v);

        sc = t16_load_scale_f32(s0, ulong(r2) * rs + ulong(s_idx), is_ue4m4);
        t16_s10_extract_pair<K_TOTAL>((device const uint*)(q0 + ulong(r2) * rb + ch_off), lane, w0, w1);
        t16_decode8_half4<K_TOTAL, LUT_MODE>(w0, w1, cb_u8, wv0, wv1);
        a2 = fma(float(dot(wv0, x0a) + dot(wv1, x1a)), sc, a2);
        b2 = fma(float(dot(wv0, x0b) + dot(wv1, x1b)), sc, b2);
        c2v = fma(float(dot(wv0, x0c) + dot(wv1, x1c)), sc, c2v);
        d2v = fma(float(dot(wv0, x0d) + dot(wv1, x1d)), sc, d2v);

        sc = t16_load_scale_f32(s0, ulong(r3) * rs + ulong(s_idx), is_ue4m4);
        t16_s10_extract_pair<K_TOTAL>((device const uint*)(q0 + ulong(r3) * rb + ch_off), lane, w0, w1);
        t16_decode8_half4<K_TOTAL, LUT_MODE>(w0, w1, cb_u8, wv0, wv1);
        a3 = fma(float(dot(wv0, x0a) + dot(wv1, x1a)), sc, a3);
        b3 = fma(float(dot(wv0, x0b) + dot(wv1, x1b)), sc, b3);
        c3v = fma(float(dot(wv0, x0c) + dot(wv1, x1c)), sc, c3v);
        d3v = fma(float(dot(wv0, x0d) + dot(wv1, x1d)), sc, d3v);
    }
    float va0 = simd_sum(a0), va1 = simd_sum(a1), va2 = simd_sum(a2), va3 = simd_sum(a3);
    float vb0 = simd_sum(b0), vb1 = simd_sum(b1), vb2 = simd_sum(b2), vb3 = simd_sum(b3);
    float vc0 = simd_sum(c0v), vc1 = simd_sum(c1v), vc2 = simd_sum(c2v), vc3 = simd_sum(c3v);
    float vd0 = simd_sum(d0v), vd1 = simd_sum(d1v), vd2 = simd_sum(d2v), vd3 = simd_sum(d3v);
    if (lane == 0u) {
        s_sg[lt0] = fma(va0, tw0, s_sg[lt0]); s_sg[8u + lt0] = fma(va1, tw0, s_sg[8u + lt0]);
        s_sg[16u + lt0] = fma(va2, tw0, s_sg[16u + lt0]); s_sg[24u + lt0] = fma(va3, tw0, s_sg[24u + lt0]);
        s_sg[lt1] = fma(vb0, tw1, s_sg[lt1]); s_sg[8u + lt1] = fma(vb1, tw1, s_sg[8u + lt1]);
        s_sg[16u + lt1] = fma(vb2, tw1, s_sg[16u + lt1]); s_sg[24u + lt1] = fma(vb3, tw1, s_sg[24u + lt1]);
        s_sg[lt2] = fma(vc0, tw2, s_sg[lt2]); s_sg[8u + lt2] = fma(vc1, tw2, s_sg[8u + lt2]);
        s_sg[16u + lt2] = fma(vc2, tw2, s_sg[16u + lt2]); s_sg[24u + lt2] = fma(vc3, tw2, s_sg[24u + lt2]);
        s_sg[lt3] = fma(vd0, tw3, s_sg[lt3]); s_sg[8u + lt3] = fma(vd1, tw3, s_sg[8u + lt3]);
        s_sg[16u + lt3] = fma(vd2, tw3, s_sg[16u + lt3]); s_sg[24u + lt3] = fma(vd3, tw3, s_sg[24u + lt3]);
    }
}

template <uint K_TOTAL, uint LUT_MODE>
[[noinline]] void t16_w2_multi_4rows_prerot(
    device const bfloat* expert_hidden,
    device const float* topk_weights,
    device const uint* unique_expert_ids,
    device const uint* csr_offsets,
    device const uint* sorted_tok_slot,
    device const uchar* w2_q,
    device const half* w2_s,
    device const uchar* cb_u8,
    threadgroup float* s_sg,
    uint n_uniq,
    uint t_base,
    uint t_end,
    uint topk,
    uint latent_dim,
    uint hidden_dim,
    uint out_d0,
    uint r1,
    uint r2,
    uint r3,
    uint n_chunks,
    uint row_bytes,
    uint row_scales,
    uint group_shift,
    uint sg,
    uint lane
) {
    float inv_topk = 1.0f / float(topk);
    const bool is_ue4m4 = (group_shift & 0x80000000u) != 0u;
    ulong rb = ulong(row_bytes);
    ulong rs = ulong(row_scales);
    ulong rs_bytes = is_ue4m4 ? rs : (rs << 1ul);
    for (uint u = sg; u < n_uniq; u += 4u) {
        uint start = csr_offsets[u];
        uint end = csr_offsets[u + 1u];
        if (start >= end) continue;
        uint expert_id = unique_expert_ids[u];
        ulong base_row = ulong(expert_id) * ulong(latent_dim) + ulong(out_d0);
        device const uchar* q0 = w2_q + base_row * rb;
        device const uchar* s0 = (device const uchar*)w2_s + base_row * rs_bytes;
        uint idx = start;
        while (idx < end) {
            uint ts0 = 0u, ts1 = 0u, ts2 = 0u, ts3 = 0u;
            uint lt0 = 0u, lt1 = 0u, lt2 = 0u, lt3 = 0u;
            uint bc = 0u;
            while (idx < end && bc < 4u) {
                uint tsv = sorted_tok_slot[idx++];
                uint tok = t16_fast_div_topk(tsv, topk, inv_topk);
                if (tok >= t_base && tok < t_end) {
                    uint lt = tok - t_base;
                    if (bc == 0u) { ts0 = tsv; lt0 = lt; }
                    else if (bc == 1u) { ts1 = tsv; lt1 = lt; }
                    else if (bc == 2u) { ts2 = tsv; lt2 = lt; }
                    else { ts3 = tsv; lt3 = lt; }
                    bc += 1u;
                }
            }
            if (bc == 0u) break;
            device const bfloat* h0 = expert_hidden + ulong(ts0) * ulong(hidden_dim) + lane * 8u;
            float tw0 = topk_weights[ts0] * ((LUT_MODE == 4u) ? kT16GaussInvRms : kT16InvRms);
            if (bc == 1u) {
                t16_w2_4rows_1tok_prerot<K_TOTAL, LUT_MODE>(h0, q0, s0, cb_u8, s_sg, lt0, tw0, r1, r2, r3, rb, rs, n_chunks, group_shift, lane);
            } else if (bc == 2u) {
                device const bfloat* h1 = expert_hidden + ulong(ts1) * ulong(hidden_dim) + lane * 8u;
                float tw1 = topk_weights[ts1] * ((LUT_MODE == 4u) ? kT16GaussInvRms : kT16InvRms);
                t16_w2_4rows_2tok_prerot<K_TOTAL, LUT_MODE>(h0, h1, q0, s0, cb_u8, s_sg, lt0, lt1, tw0, tw1, r1, r2, r3, rb, rs, n_chunks, group_shift, lane);
            } else if (bc == 3u) {
                device const bfloat* h1 = expert_hidden + ulong(ts1) * ulong(hidden_dim) + lane * 8u;
                device const bfloat* h2 = expert_hidden + ulong(ts2) * ulong(hidden_dim) + lane * 8u;
                float tw1 = topk_weights[ts1] * ((LUT_MODE == 4u) ? kT16GaussInvRms : kT16InvRms);
                float tw2 = topk_weights[ts2] * ((LUT_MODE == 4u) ? kT16GaussInvRms : kT16InvRms);
                t16_w2_4rows_3tok_prerot<K_TOTAL, LUT_MODE>(h0, h1, h2, q0, s0, cb_u8, s_sg, lt0, lt1, lt2, tw0, tw1, tw2, r1, r2, r3, rb, rs, n_chunks, group_shift, lane);
            } else {
                device const bfloat* h1 = expert_hidden + ulong(ts1) * ulong(hidden_dim) + lane * 8u;
                device const bfloat* h2 = expert_hidden + ulong(ts2) * ulong(hidden_dim) + lane * 8u;
                device const bfloat* h3 = expert_hidden + ulong(ts3) * ulong(hidden_dim) + lane * 8u;
                float tw1 = topk_weights[ts1] * ((LUT_MODE == 4u) ? kT16GaussInvRms : kT16InvRms);
                float tw2 = topk_weights[ts2] * ((LUT_MODE == 4u) ? kT16GaussInvRms : kT16InvRms);
                float tw3 = topk_weights[ts3] * ((LUT_MODE == 4u) ? kT16GaussInvRms : kT16InvRms);
                t16_w2_4rows_4tok_prerot<K_TOTAL, LUT_MODE>(h0, h1, h2, h3, q0, s0, cb_u8, s_sg, lt0, lt1, lt2, lt3, tw0, tw1, tw2, tw3, r1, r2, r3, rb, rs, n_chunks, group_shift, lane);
            }
        }
    }
}

template <uint K_TOTAL, uint LUT_MODE>
[[noinline]] void t16_w2_multi_4rows_rot(
    device const bfloat* expert_hidden,
    device const float* topk_weights,
    device const uint* unique_expert_ids,
    device const uint* csr_offsets,
    device const uint* sorted_tok_slot,
    device const uchar* w2_q,
    device const half* w2_s,
    device const uchar* cb_u8,
    threadgroup float* s_sg,
    uint n_uniq,
    uint t_base,
    uint t_end,
    uint topk,
    uint latent_dim,
    uint hidden_dim,
    uint out_d0,
    uint r1,
    uint r2,
    uint r3,
    uint n_chunks,
    uint row_bytes,
    uint row_scales,
    uint group_shift,
    uint sg,
    uint lane
) {
    constexpr ulong kChBytes = 16ul * ulong(K_TOTAL);
    const bool is_ue4m4 = (group_shift & 0x80000000u) != 0u;
    const uint gshift = group_shift & 0x1fffffffu;
    float inv_topk = 1.0f / float(topk);
    ulong rb = ulong(row_bytes);
    ulong rs = ulong(row_scales);
    ulong rs_bytes = is_ue4m4 ? rs : (rs << 1ul);
    for (uint u = sg; u < n_uniq; u += 4u) {
        uint start = csr_offsets[u];
        uint end = csr_offsets[u + 1u];
        if (start >= end) continue;
        uint expert_id = unique_expert_ids[u];
        ulong base_row = ulong(expert_id) * ulong(latent_dim) + ulong(out_d0);
        device const uchar* q0 = w2_q + base_row * rb;
        device const uchar* s0 = (device const uchar*)w2_s + base_row * rs_bytes;
        uint idx = start;
        while (idx < end) {
            uint ts0 = 0u, ts1 = 0u, lt0 = 0u, lt1 = 0u, bc = 0u;
            while (idx < end && bc < 2u) {
                uint tsv = sorted_tok_slot[idx++];
                uint tok = t16_fast_div_topk(tsv, topk, inv_topk);
                if (tok >= t_base && tok < t_end) {
                    if (bc == 0u) { ts0 = tsv; lt0 = tok - t_base; }
                    else { ts1 = tsv; lt1 = tok - t_base; }
                    bc += 1u;
                }
            }
            if (bc == 0u) break;
            device const bfloat* h0 = expert_hidden + ulong(ts0) * ulong(hidden_dim) + lane * 8u;
            float tw0 = topk_weights[ts0] * ((LUT_MODE == 4u) ? kT16GaussInvRms : kT16InvRms);
            if (bc == 1u) {
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                for (uint ch = 0u; ch < n_chunks; ++ch) {
                    uint c0 = ch << 8u;
                    uint s_idx = (c0 + lane * 8u) >> gshift;
                    float4 x0, x1;
                    t16_load_x_rot_f4(h0 + c0, lane, x0, x1);
                    ulong ch_off = ulong(ch) * kChBytes;
                    uint w0, w1;
                    half4 wv0, wv1;
                    t16_s10_extract_pair<K_TOTAL>((device const uint*)(q0 + ch_off), lane, w0, w1);
                    t16_decode8_half4<K_TOTAL, LUT_MODE>(w0, w1, cb_u8, wv0, wv1);
                    a0 = fma(dot(float4(wv0), x0) + dot(float4(wv1), x1), t16_load_scale_f32(s0, ulong(s_idx), is_ue4m4), a0);
                    t16_s10_extract_pair<K_TOTAL>((device const uint*)(q0 + ulong(r1) * rb + ch_off), lane, w0, w1);
                    t16_decode8_half4<K_TOTAL, LUT_MODE>(w0, w1, cb_u8, wv0, wv1);
                    a1 = fma(dot(float4(wv0), x0) + dot(float4(wv1), x1), t16_load_scale_f32(s0, ulong(r1) * rs + ulong(s_idx), is_ue4m4), a1);
                    t16_s10_extract_pair<K_TOTAL>((device const uint*)(q0 + ulong(r2) * rb + ch_off), lane, w0, w1);
                    t16_decode8_half4<K_TOTAL, LUT_MODE>(w0, w1, cb_u8, wv0, wv1);
                    a2 = fma(dot(float4(wv0), x0) + dot(float4(wv1), x1), t16_load_scale_f32(s0, ulong(r2) * rs + ulong(s_idx), is_ue4m4), a2);
                    t16_s10_extract_pair<K_TOTAL>((device const uint*)(q0 + ulong(r3) * rb + ch_off), lane, w0, w1);
                    t16_decode8_half4<K_TOTAL, LUT_MODE>(w0, w1, cb_u8, wv0, wv1);
                    a3 = fma(dot(float4(wv0), x0) + dot(float4(wv1), x1), t16_load_scale_f32(s0, ulong(r3) * rs + ulong(s_idx), is_ue4m4), a3);
                }
                float v0 = simd_sum(a0), v1 = simd_sum(a1), v2 = simd_sum(a2), v3 = simd_sum(a3);
                if (lane == 0u) {
                    s_sg[lt0] = fma(v0, tw0, s_sg[lt0]);
                    s_sg[8u + lt0] = fma(v1, tw0, s_sg[8u + lt0]);
                    s_sg[16u + lt0] = fma(v2, tw0, s_sg[16u + lt0]);
                    s_sg[24u + lt0] = fma(v3, tw0, s_sg[24u + lt0]);
                }
            } else {
                device const bfloat* h1 = expert_hidden + ulong(ts1) * ulong(hidden_dim) + lane * 8u;
                float tw1 = topk_weights[ts1] * ((LUT_MODE == 4u) ? kT16GaussInvRms : kT16InvRms);
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
                for (uint ch = 0u; ch < n_chunks; ++ch) {
                    uint c0 = ch << 8u;
                    uint s_idx = (c0 + lane * 8u) >> gshift;
                    float4 x0a, x1a, x0b, x1b;
                    t16_load_x_rot_f4(h0 + c0, lane, x0a, x1a);
                    t16_load_x_rot_f4(h1 + c0, lane, x0b, x1b);
                    ulong ch_off = ulong(ch) * kChBytes;
                    uint w0, w1;
                    half4 wv0, wv1;
                    float sc;

                    sc = t16_load_scale_f32(s0, ulong(s_idx), is_ue4m4);
                    t16_s10_extract_pair<K_TOTAL>((device const uint*)(q0 + ch_off), lane, w0, w1);
                    t16_decode8_half4<K_TOTAL, LUT_MODE>(w0, w1, cb_u8, wv0, wv1);
                    a0 = fma(dot(float4(wv0), x0a) + dot(float4(wv1), x1a), sc, a0);
                    b0 = fma(dot(float4(wv0), x0b) + dot(float4(wv1), x1b), sc, b0);

                    sc = t16_load_scale_f32(s0, ulong(r1) * rs + ulong(s_idx), is_ue4m4);
                    t16_s10_extract_pair<K_TOTAL>((device const uint*)(q0 + ulong(r1) * rb + ch_off), lane, w0, w1);
                    t16_decode8_half4<K_TOTAL, LUT_MODE>(w0, w1, cb_u8, wv0, wv1);
                    a1 = fma(dot(float4(wv0), x0a) + dot(float4(wv1), x1a), sc, a1);
                    b1 = fma(dot(float4(wv0), x0b) + dot(float4(wv1), x1b), sc, b1);

                    sc = t16_load_scale_f32(s0, ulong(r2) * rs + ulong(s_idx), is_ue4m4);
                    t16_s10_extract_pair<K_TOTAL>((device const uint*)(q0 + ulong(r2) * rb + ch_off), lane, w0, w1);
                    t16_decode8_half4<K_TOTAL, LUT_MODE>(w0, w1, cb_u8, wv0, wv1);
                    a2 = fma(dot(float4(wv0), x0a) + dot(float4(wv1), x1a), sc, a2);
                    b2 = fma(dot(float4(wv0), x0b) + dot(float4(wv1), x1b), sc, b2);

                    sc = t16_load_scale_f32(s0, ulong(r3) * rs + ulong(s_idx), is_ue4m4);
                    t16_s10_extract_pair<K_TOTAL>((device const uint*)(q0 + ulong(r3) * rb + ch_off), lane, w0, w1);
                    t16_decode8_half4<K_TOTAL, LUT_MODE>(w0, w1, cb_u8, wv0, wv1);
                    a3 = fma(dot(float4(wv0), x0a) + dot(float4(wv1), x1a), sc, a3);
                    b3 = fma(dot(float4(wv0), x0b) + dot(float4(wv1), x1b), sc, b3);
                }
                float va0 = simd_sum(a0), va1 = simd_sum(a1), va2 = simd_sum(a2), va3 = simd_sum(a3);
                float vb0 = simd_sum(b0), vb1 = simd_sum(b1), vb2 = simd_sum(b2), vb3 = simd_sum(b3);
                if (lane == 0u) {
                    s_sg[lt0] = fma(va0, tw0, s_sg[lt0]);
                    s_sg[8u + lt0] = fma(va1, tw0, s_sg[8u + lt0]);
                    s_sg[16u + lt0] = fma(va2, tw0, s_sg[16u + lt0]);
                    s_sg[24u + lt0] = fma(va3, tw0, s_sg[24u + lt0]);
                    s_sg[lt1] = fma(vb0, tw1, s_sg[lt1]);
                    s_sg[8u + lt1] = fma(vb1, tw1, s_sg[8u + lt1]);
                    s_sg[16u + lt1] = fma(vb2, tw1, s_sg[16u + lt1]);
                    s_sg[24u + lt1] = fma(vb3, tw1, s_sg[24u + lt1]);
                }
            }
        }
    }
}

} // namespace laminar_t16_metal
",
    );
}

/// Emits an Apple Silicon Metal CSR multi-token (`T == 1` low-register fast path + unrolled
/// `T_TILE=4` weight-reuse) Gate+Up+SwiGLU kernel for `T16` (`S=10`, `MUL=0x9597`,
/// `k_bits in 2..=8`).
///
/// Exact ABI match to `laminar_moe_qtip_v2_k*_gate_up_swiglu_csr` on Metal.
#[cfg(feature = "backend-metal")]
#[expect(
    clippy::too_many_lines,
    reason = "Single verbatim Metal Gate+Up+SwiGLU CSR kernel emitter covering K=2..=8 and T12C/T12P/Quad/Pair/ALU LUT modes."
)]
pub(crate) fn emit_t16_moe_gate_up_swiglu_csr_metal(
    out: &mut String,
    sym: &str,
    k_bits: u32,
    sig: &str,
    inter_dim: usize,
    top_k: usize,
) -> [u32; 3] {
    assert!(
        matches!(k_bits, 2..=8),
        "T16 only supports k_bits in 2..=8, got {k_bits}"
    );
    let ch_bytes = 16u32 * k_bits;
    let single_dispatch = if k_bits <= 3 {
        format!(
            "        if (lut_mode == 4u) {{\n\
                     laminar_t16_metal::t16_gate_up_single_acc<{k_bits}u, 4u>(x_tok, gq_ptr, gs_ptr, uq_ptr, us_ptr, cb_u8, n_chunks, p.group_shift, p.pre_rotated, lane, ag, au);\n\
                 }} else if (lut_mode == 3u) {{\n\
                     laminar_t16_metal::t16_gate_up_single_acc<{k_bits}u, 3u>(x_tok, gq_ptr, gs_ptr, uq_ptr, us_ptr, cb_u8, n_chunks, p.group_shift, p.pre_rotated, lane, ag, au);\n\
                 }} else if (lut_mode == 2u) {{\n\
                     laminar_t16_metal::t16_gate_up_single_acc<{k_bits}u, 2u>(x_tok, gq_ptr, gs_ptr, uq_ptr, us_ptr, cb_u8, n_chunks, p.group_shift, p.pre_rotated, lane, ag, au);\n\
                 }} else if (lut_mode == 1u) {{\n\
                     laminar_t16_metal::t16_gate_up_single_acc<{k_bits}u, 1u>(x_tok, gq_ptr, gs_ptr, uq_ptr, us_ptr, cb_u8, n_chunks, p.group_shift, p.pre_rotated, lane, ag, au);\n\
                 }} else {{\n\
                     laminar_t16_metal::t16_gate_up_single_acc<{k_bits}u, 0u>(x_tok, gq_ptr, gs_ptr, uq_ptr, us_ptr, cb_u8, n_chunks, p.group_shift, p.pre_rotated, lane, ag, au);\n\
                 }}"
        )
    } else {
        format!(
            "        if (lut_mode == 4u) {{\n\
                     laminar_t16_metal::t16_gate_up_single_acc<{k_bits}u, 4u>(x_tok, gq_ptr, gs_ptr, uq_ptr, us_ptr, cb_u8, n_chunks, p.group_shift, p.pre_rotated, lane, ag, au);\n\
                 }} else if (lut_mode == 3u) {{\n\
                     laminar_t16_metal::t16_gate_up_single_acc<{k_bits}u, 3u>(x_tok, gq_ptr, gs_ptr, uq_ptr, us_ptr, cb_u8, n_chunks, p.group_shift, p.pre_rotated, lane, ag, au);\n\
                 }} else if (lut_mode == 1u) {{\n\
                     laminar_t16_metal::t16_gate_up_single_acc<{k_bits}u, 1u>(x_tok, gq_ptr, gs_ptr, uq_ptr, us_ptr, cb_u8, n_chunks, p.group_shift, p.pre_rotated, lane, ag, au);\n\
                 }} else {{\n\
                     laminar_t16_metal::t16_gate_up_single_acc<{k_bits}u, 0u>(x_tok, gq_ptr, gs_ptr, uq_ptr, us_ptr, cb_u8, n_chunks, p.group_shift, p.pre_rotated, lane, ag, au);\n\
                 }}"
        )
    };
    let multi_dispatch = if k_bits <= 3 {
        format!(
            "    if (lut_mode == 4u) {{\n\
                     laminar_t16_metal::t16_gate_up_multi_loop<{k_bits}u, 4u>(x, sorted_tok_slot, gq_ptr, gs_ptr, uq_ptr, us_ptr, cb_u8, expert_hidden, start, end, p.topk, p.hidden_dim, p.inter_dim, out_n, n_chunks, p.group_shift, p.swiglu_limit, p.pre_rotated, lane);\n\
                 }} else if (lut_mode == 3u) {{\n\
                     laminar_t16_metal::t16_gate_up_multi_loop<{k_bits}u, 3u>(x, sorted_tok_slot, gq_ptr, gs_ptr, uq_ptr, us_ptr, cb_u8, expert_hidden, start, end, p.topk, p.hidden_dim, p.inter_dim, out_n, n_chunks, p.group_shift, p.swiglu_limit, p.pre_rotated, lane);\n\
                 }} else if (lut_mode == 2u) {{\n\
                     laminar_t16_metal::t16_gate_up_multi_loop<{k_bits}u, 2u>(x, sorted_tok_slot, gq_ptr, gs_ptr, uq_ptr, us_ptr, cb_u8, expert_hidden, start, end, p.topk, p.hidden_dim, p.inter_dim, out_n, n_chunks, p.group_shift, p.swiglu_limit, p.pre_rotated, lane);\n\
                 }} else if (lut_mode == 1u) {{\n\
                     laminar_t16_metal::t16_gate_up_multi_loop<{k_bits}u, 1u>(x, sorted_tok_slot, gq_ptr, gs_ptr, uq_ptr, us_ptr, cb_u8, expert_hidden, start, end, p.topk, p.hidden_dim, p.inter_dim, out_n, n_chunks, p.group_shift, p.swiglu_limit, p.pre_rotated, lane);\n\
                 }} else {{\n\
                     laminar_t16_metal::t16_gate_up_multi_loop<{k_bits}u, 0u>(x, sorted_tok_slot, gq_ptr, gs_ptr, uq_ptr, us_ptr, cb_u8, expert_hidden, start, end, p.topk, p.hidden_dim, p.inter_dim, out_n, n_chunks, p.group_shift, p.swiglu_limit, p.pre_rotated, lane);\n\
                 }}"
        )
    } else {
        format!(
            "    if (lut_mode == 4u) {{\n\
                     laminar_t16_metal::t16_gate_up_multi_loop<{k_bits}u, 4u>(x, sorted_tok_slot, gq_ptr, gs_ptr, uq_ptr, us_ptr, cb_u8, expert_hidden, start, end, p.topk, p.hidden_dim, p.inter_dim, out_n, n_chunks, p.group_shift, p.swiglu_limit, p.pre_rotated, lane);\n\
                 }} else if (lut_mode == 3u) {{\n\
                     laminar_t16_metal::t16_gate_up_multi_loop<{k_bits}u, 3u>(x, sorted_tok_slot, gq_ptr, gs_ptr, uq_ptr, us_ptr, cb_u8, expert_hidden, start, end, p.topk, p.hidden_dim, p.inter_dim, out_n, n_chunks, p.group_shift, p.swiglu_limit, p.pre_rotated, lane);\n\
                 }} else if (lut_mode == 1u) {{\n\
                     laminar_t16_metal::t16_gate_up_multi_loop<{k_bits}u, 1u>(x, sorted_tok_slot, gq_ptr, gs_ptr, uq_ptr, us_ptr, cb_u8, expert_hidden, start, end, p.topk, p.hidden_dim, p.inter_dim, out_n, n_chunks, p.group_shift, p.swiglu_limit, p.pre_rotated, lane);\n\
                 }} else {{\n\
                     laminar_t16_metal::t16_gate_up_multi_loop<{k_bits}u, 0u>(x, sorted_tok_slot, gq_ptr, gs_ptr, uq_ptr, us_ptr, cb_u8, expert_hidden, start, end, p.topk, p.hidden_dim, p.inter_dim, out_n, n_chunks, p.group_shift, p.swiglu_limit, p.pre_rotated, lane);\n\
                 }}"
        )
    };
    let _ = writeln!(
        out,
        "\n// T16 (K={k_bits}, S=10, {ch_bytes}B/256w) Metal CSR Multi-Token (T==1 fast path + T_TILE=4) Gate+Up+SwiGLU\n\
         kernel void {sym}(\n\
             {sig}\n\
         ) {{\n\
             (void)tid;\n\
             uint u = tgid.y;\n\
             if (u >= num_unique_out[0] || p.num_tokens == 0u || p.topk == 0u) return;\n\
             uint start = csr_offsets[u];\n\
             uint end = csr_offsets[u + 1u];\n\
             if (start >= end) return;\n\
             uint out_n = tgid.x * 4u + sg;\n\
             if (out_n >= p.inter_dim) return;\n\
             uint expert_id = unique_expert_ids[u];\n\
             uint n_chunks = p.hidden_dim >> 8u;\n\
             uint row_bytes = n_chunks * {ch_bytes}u;\n\
             bool is_ue4m4 = (p.group_shift & 0x80000000u) != 0u;\n\
             uint gshift = p.group_shift & 0x1fffffffu;\n\
             uint row_scales = p.hidden_dim >> gshift;\n\
             ulong rs_bytes = is_ue4m4 ? ulong(row_scales) : (ulong(row_scales) << 1ul);\n\
             ulong expert_row = ulong(expert_id) * ulong(p.inter_dim) + ulong(out_n);\n\
             device const uchar* gq_ptr = w_gate_q + expert_row * ulong(row_bytes);\n\
             device const uchar* gs_ptr = (device const uchar*)w_gate_s + expert_row * rs_bytes;\n\
             device const uchar* uq_ptr = w_up_q + expert_row * ulong(row_bytes);\n\
             device const uchar* us_ptr = (device const uchar*)w_up_s + expert_row * rs_bytes;\n\
             uint lut_mode = laminar_t16_metal::t16_detect_lut_mode<{k_bits}u>(cb_u8);\n\
             if (start + 1u == end) {{\n\
                 uint ts0 = sorted_tok_slot[start];\n\
                 device const bfloat* x_tok = x + ulong(ts0 / p.topk) * ulong(p.hidden_dim) + lane * 8u;\n\
                 float ag = 0.0f;\n\
                 float au = 0.0f;\n\
         {single_dispatch}\n\
                 float inv_rms = laminar_t16_metal::t16_inv_rms_for_mode(lut_mode);\n\
                 float gv = simd_sum(ag) * inv_rms;\n\
                 float uv = simd_sum(au) * inv_rms;\n\
                 if (lane == 0u) {{\n\
                     if (p.swiglu_limit > 0.0f) {{ gv = min(gv, p.swiglu_limit); uv = clamp(uv, -p.swiglu_limit, p.swiglu_limit); }}\n\
                     expert_hidden[ulong(ts0) * ulong(p.inter_dim) + ulong(out_n)] = bfloat(::silu_f32(gv) * uv);\n\
                 }}\n\
                 return;\n\
             }}\n\
         {multi_dispatch}\n\
         }}"
    );
    [
        u32::try_from(inter_dim.div_ceil(4)).unwrap_or(1).max(1),
        u32::try_from(top_k).unwrap_or(1).max(1),
        1,
    ]
}

/// Emits an Apple Silicon Metal 0-atomic deterministic CSR multi-token (split-`u` 4-row/simdgroup
/// activation-reuse + `T_TILE=4` weight-reuse) W2+Combine kernel for `T16` (`S=10`, `MUL=0x9597`,
/// `k_bits in 2..=8`).
///
/// Exact ABI match to `laminar_moe_qtip_v2_k*_w2_combine_csr` on Metal.
#[cfg(feature = "backend-metal")]
#[expect(
    clippy::too_many_lines,
    reason = "Single verbatim Metal W2+Combine kernel emitter covering K=2..=8, Quad/Pair/ALU dispatch, and T==1 / T>1 split-u 4-row paths."
)]
pub(crate) fn emit_t16_moe_down_combine_csr_metal(
    out: &mut String,
    sym: &str,
    k_bits: u32,
    sig: &str,
    hidden_dim: usize,
) -> [u32; 3] {
    assert!(
        matches!(k_bits, 2..=8),
        "T16 only supports k_bits in 2..=8, got {k_bits}"
    );
    let ch_bytes = 16u32 * k_bits;
    let t1_prerot_dispatch = if k_bits <= 3 {
        format!(
            "            if (lut_mode == 4u) {{\n\
                         part = laminar_t16_metal::t16_w2_t1_4rows_prerot<{k_bits}u, 4u>(expert_hidden, topk_weights, unique_expert_ids, csr_offsets, sorted_tok_slot, w2_q, w2_s, cb_u8, n_uniq, p.latent_dim, p.hidden_dim, out_d0, r1, r2, r3, n_chunks, row_bytes, row_scales, p.group_shift, sg, lane);\n\
                     }} else if (lut_mode == 3u) {{\n\
                         part = laminar_t16_metal::t16_w2_t1_4rows_prerot<{k_bits}u, 3u>(expert_hidden, topk_weights, unique_expert_ids, csr_offsets, sorted_tok_slot, w2_q, w2_s, cb_u8, n_uniq, p.latent_dim, p.hidden_dim, out_d0, r1, r2, r3, n_chunks, row_bytes, row_scales, p.group_shift, sg, lane);\n\
                     }} else if (lut_mode == 2u) {{\n\
                         part = laminar_t16_metal::t16_w2_t1_4rows_prerot<{k_bits}u, 2u>(expert_hidden, topk_weights, unique_expert_ids, csr_offsets, sorted_tok_slot, w2_q, w2_s, cb_u8, n_uniq, p.latent_dim, p.hidden_dim, out_d0, r1, r2, r3, n_chunks, row_bytes, row_scales, p.group_shift, sg, lane);\n\
                     }} else if (lut_mode == 1u) {{\n\
                         part = laminar_t16_metal::t16_w2_t1_4rows_prerot<{k_bits}u, 1u>(expert_hidden, topk_weights, unique_expert_ids, csr_offsets, sorted_tok_slot, w2_q, w2_s, cb_u8, n_uniq, p.latent_dim, p.hidden_dim, out_d0, r1, r2, r3, n_chunks, row_bytes, row_scales, p.group_shift, sg, lane);\n\
                     }} else {{\n\
                         part = laminar_t16_metal::t16_w2_t1_4rows_prerot<{k_bits}u, 0u>(expert_hidden, topk_weights, unique_expert_ids, csr_offsets, sorted_tok_slot, w2_q, w2_s, cb_u8, n_uniq, p.latent_dim, p.hidden_dim, out_d0, r1, r2, r3, n_chunks, row_bytes, row_scales, p.group_shift, sg, lane);\n\
                     }}"
        )
    } else {
        format!(
            "            if (lut_mode == 4u) {{\n\
                         part = laminar_t16_metal::t16_w2_t1_4rows_prerot<{k_bits}u, 4u>(expert_hidden, topk_weights, unique_expert_ids, csr_offsets, sorted_tok_slot, w2_q, w2_s, cb_u8, n_uniq, p.latent_dim, p.hidden_dim, out_d0, r1, r2, r3, n_chunks, row_bytes, row_scales, p.group_shift, sg, lane);\n\
                     }} else if (lut_mode == 3u) {{\n\
                         part = laminar_t16_metal::t16_w2_t1_4rows_prerot<{k_bits}u, 3u>(expert_hidden, topk_weights, unique_expert_ids, csr_offsets, sorted_tok_slot, w2_q, w2_s, cb_u8, n_uniq, p.latent_dim, p.hidden_dim, out_d0, r1, r2, r3, n_chunks, row_bytes, row_scales, p.group_shift, sg, lane);\n\
                     }} else if (lut_mode == 1u) {{\n\
                         part = laminar_t16_metal::t16_w2_t1_4rows_prerot<{k_bits}u, 1u>(expert_hidden, topk_weights, unique_expert_ids, csr_offsets, sorted_tok_slot, w2_q, w2_s, cb_u8, n_uniq, p.latent_dim, p.hidden_dim, out_d0, r1, r2, r3, n_chunks, row_bytes, row_scales, p.group_shift, sg, lane);\n\
                     }} else {{\n\
                         part = laminar_t16_metal::t16_w2_t1_4rows_prerot<{k_bits}u, 0u>(expert_hidden, topk_weights, unique_expert_ids, csr_offsets, sorted_tok_slot, w2_q, w2_s, cb_u8, n_uniq, p.latent_dim, p.hidden_dim, out_d0, r1, r2, r3, n_chunks, row_bytes, row_scales, p.group_shift, sg, lane);\n\
                     }}"
        )
    };
    let t1_rot_dispatch = if k_bits <= 3 {
        format!(
            "            if (lut_mode == 4u) {{\n\
                         part = laminar_t16_metal::t16_w2_t1_4rows_rot<{k_bits}u, 4u>(expert_hidden, topk_weights, unique_expert_ids, csr_offsets, sorted_tok_slot, w2_q, w2_s, cb_u8, n_uniq, p.latent_dim, p.hidden_dim, out_d0, r1, r2, r3, n_chunks, row_bytes, row_scales, p.group_shift, sg, lane);\n\
                     }} else if (lut_mode == 3u) {{\n\
                         part = laminar_t16_metal::t16_w2_t1_4rows_rot<{k_bits}u, 3u>(expert_hidden, topk_weights, unique_expert_ids, csr_offsets, sorted_tok_slot, w2_q, w2_s, cb_u8, n_uniq, p.latent_dim, p.hidden_dim, out_d0, r1, r2, r3, n_chunks, row_bytes, row_scales, p.group_shift, sg, lane);\n\
                     }} else if (lut_mode == 2u) {{\n\
                         part = laminar_t16_metal::t16_w2_t1_4rows_rot<{k_bits}u, 2u>(expert_hidden, topk_weights, unique_expert_ids, csr_offsets, sorted_tok_slot, w2_q, w2_s, cb_u8, n_uniq, p.latent_dim, p.hidden_dim, out_d0, r1, r2, r3, n_chunks, row_bytes, row_scales, p.group_shift, sg, lane);\n\
                     }} else if (lut_mode == 1u) {{\n\
                         part = laminar_t16_metal::t16_w2_t1_4rows_rot<{k_bits}u, 1u>(expert_hidden, topk_weights, unique_expert_ids, csr_offsets, sorted_tok_slot, w2_q, w2_s, cb_u8, n_uniq, p.latent_dim, p.hidden_dim, out_d0, r1, r2, r3, n_chunks, row_bytes, row_scales, p.group_shift, sg, lane);\n\
                     }} else {{\n\
                         part = laminar_t16_metal::t16_w2_t1_4rows_rot<{k_bits}u, 0u>(expert_hidden, topk_weights, unique_expert_ids, csr_offsets, sorted_tok_slot, w2_q, w2_s, cb_u8, n_uniq, p.latent_dim, p.hidden_dim, out_d0, r1, r2, r3, n_chunks, row_bytes, row_scales, p.group_shift, sg, lane);\n\
                     }}"
        )
    } else {
        format!(
            "            if (lut_mode == 4u) {{\n\
                         part = laminar_t16_metal::t16_w2_t1_4rows_rot<{k_bits}u, 4u>(expert_hidden, topk_weights, unique_expert_ids, csr_offsets, sorted_tok_slot, w2_q, w2_s, cb_u8, n_uniq, p.latent_dim, p.hidden_dim, out_d0, r1, r2, r3, n_chunks, row_bytes, row_scales, p.group_shift, sg, lane);\n\
                     }} else if (lut_mode == 3u) {{\n\
                         part = laminar_t16_metal::t16_w2_t1_4rows_rot<{k_bits}u, 3u>(expert_hidden, topk_weights, unique_expert_ids, csr_offsets, sorted_tok_slot, w2_q, w2_s, cb_u8, n_uniq, p.latent_dim, p.hidden_dim, out_d0, r1, r2, r3, n_chunks, row_bytes, row_scales, p.group_shift, sg, lane);\n\
                     }} else if (lut_mode == 1u) {{\n\
                         part = laminar_t16_metal::t16_w2_t1_4rows_rot<{k_bits}u, 1u>(expert_hidden, topk_weights, unique_expert_ids, csr_offsets, sorted_tok_slot, w2_q, w2_s, cb_u8, n_uniq, p.latent_dim, p.hidden_dim, out_d0, r1, r2, r3, n_chunks, row_bytes, row_scales, p.group_shift, sg, lane);\n\
                     }} else {{\n\
                         part = laminar_t16_metal::t16_w2_t1_4rows_rot<{k_bits}u, 0u>(expert_hidden, topk_weights, unique_expert_ids, csr_offsets, sorted_tok_slot, w2_q, w2_s, cb_u8, n_uniq, p.latent_dim, p.hidden_dim, out_d0, r1, r2, r3, n_chunks, row_bytes, row_scales, p.group_shift, sg, lane);\n\
                     }}"
        )
    };
    let multi_prerot_dispatch = if k_bits <= 3 {
        format!(
            "        if (lut_mode == 4u) {{\n\
                     laminar_t16_metal::t16_w2_multi_4rows_prerot<{k_bits}u, 4u>(expert_hidden, topk_weights, unique_expert_ids, csr_offsets, sorted_tok_slot, w2_q, w2_s, cb_u8, s_sg, n_uniq, t_base, t_end, p.topk, p.latent_dim, p.hidden_dim, out_d0, r1, r2, r3, n_chunks, row_bytes, row_scales, p.group_shift, sg, lane);\n\
                 }} else if (lut_mode == 3u) {{\n\
                     laminar_t16_metal::t16_w2_multi_4rows_prerot<{k_bits}u, 3u>(expert_hidden, topk_weights, unique_expert_ids, csr_offsets, sorted_tok_slot, w2_q, w2_s, cb_u8, s_sg, n_uniq, t_base, t_end, p.topk, p.latent_dim, p.hidden_dim, out_d0, r1, r2, r3, n_chunks, row_bytes, row_scales, p.group_shift, sg, lane);\n\
                 }} else if (lut_mode == 2u) {{\n\
                     laminar_t16_metal::t16_w2_multi_4rows_prerot<{k_bits}u, 2u>(expert_hidden, topk_weights, unique_expert_ids, csr_offsets, sorted_tok_slot, w2_q, w2_s, cb_u8, s_sg, n_uniq, t_base, t_end, p.topk, p.latent_dim, p.hidden_dim, out_d0, r1, r2, r3, n_chunks, row_bytes, row_scales, p.group_shift, sg, lane);\n\
                 }} else if (lut_mode == 1u) {{\n\
                     laminar_t16_metal::t16_w2_multi_4rows_prerot<{k_bits}u, 1u>(expert_hidden, topk_weights, unique_expert_ids, csr_offsets, sorted_tok_slot, w2_q, w2_s, cb_u8, s_sg, n_uniq, t_base, t_end, p.topk, p.latent_dim, p.hidden_dim, out_d0, r1, r2, r3, n_chunks, row_bytes, row_scales, p.group_shift, sg, lane);\n\
                 }} else {{\n\
                     laminar_t16_metal::t16_w2_multi_4rows_prerot<{k_bits}u, 0u>(expert_hidden, topk_weights, unique_expert_ids, csr_offsets, sorted_tok_slot, w2_q, w2_s, cb_u8, s_sg, n_uniq, t_base, t_end, p.topk, p.latent_dim, p.hidden_dim, out_d0, r1, r2, r3, n_chunks, row_bytes, row_scales, p.group_shift, sg, lane);\n\
                 }}"
        )
    } else {
        format!(
            "        if (lut_mode == 4u) {{\n\
                     laminar_t16_metal::t16_w2_multi_4rows_prerot<{k_bits}u, 4u>(expert_hidden, topk_weights, unique_expert_ids, csr_offsets, sorted_tok_slot, w2_q, w2_s, cb_u8, s_sg, n_uniq, t_base, t_end, p.topk, p.latent_dim, p.hidden_dim, out_d0, r1, r2, r3, n_chunks, row_bytes, row_scales, p.group_shift, sg, lane);\n\
                 }} else if (lut_mode == 3u) {{\n\
                     laminar_t16_metal::t16_w2_multi_4rows_prerot<{k_bits}u, 3u>(expert_hidden, topk_weights, unique_expert_ids, csr_offsets, sorted_tok_slot, w2_q, w2_s, cb_u8, s_sg, n_uniq, t_base, t_end, p.topk, p.latent_dim, p.hidden_dim, out_d0, r1, r2, r3, n_chunks, row_bytes, row_scales, p.group_shift, sg, lane);\n\
                 }} else if (lut_mode == 1u) {{\n\
                     laminar_t16_metal::t16_w2_multi_4rows_prerot<{k_bits}u, 1u>(expert_hidden, topk_weights, unique_expert_ids, csr_offsets, sorted_tok_slot, w2_q, w2_s, cb_u8, s_sg, n_uniq, t_base, t_end, p.topk, p.latent_dim, p.hidden_dim, out_d0, r1, r2, r3, n_chunks, row_bytes, row_scales, p.group_shift, sg, lane);\n\
                 }} else {{\n\
                     laminar_t16_metal::t16_w2_multi_4rows_prerot<{k_bits}u, 0u>(expert_hidden, topk_weights, unique_expert_ids, csr_offsets, sorted_tok_slot, w2_q, w2_s, cb_u8, s_sg, n_uniq, t_base, t_end, p.topk, p.latent_dim, p.hidden_dim, out_d0, r1, r2, r3, n_chunks, row_bytes, row_scales, p.group_shift, sg, lane);\n\
                 }}"
        )
    };
    let multi_rot_dispatch = if k_bits <= 3 {
        format!(
            "        if (lut_mode == 4u) {{\n\
                     laminar_t16_metal::t16_w2_multi_4rows_rot<{k_bits}u, 4u>(expert_hidden, topk_weights, unique_expert_ids, csr_offsets, sorted_tok_slot, w2_q, w2_s, cb_u8, s_sg, n_uniq, t_base, t_end, p.topk, p.latent_dim, p.hidden_dim, out_d0, r1, r2, r3, n_chunks, row_bytes, row_scales, p.group_shift, sg, lane);\n\
                 }} else if (lut_mode == 3u) {{\n\
                     laminar_t16_metal::t16_w2_multi_4rows_rot<{k_bits}u, 3u>(expert_hidden, topk_weights, unique_expert_ids, csr_offsets, sorted_tok_slot, w2_q, w2_s, cb_u8, s_sg, n_uniq, t_base, t_end, p.topk, p.latent_dim, p.hidden_dim, out_d0, r1, r2, r3, n_chunks, row_bytes, row_scales, p.group_shift, sg, lane);\n\
                 }} else if (lut_mode == 2u) {{\n\
                     laminar_t16_metal::t16_w2_multi_4rows_rot<{k_bits}u, 2u>(expert_hidden, topk_weights, unique_expert_ids, csr_offsets, sorted_tok_slot, w2_q, w2_s, cb_u8, s_sg, n_uniq, t_base, t_end, p.topk, p.latent_dim, p.hidden_dim, out_d0, r1, r2, r3, n_chunks, row_bytes, row_scales, p.group_shift, sg, lane);\n\
                 }} else if (lut_mode == 1u) {{\n\
                     laminar_t16_metal::t16_w2_multi_4rows_rot<{k_bits}u, 1u>(expert_hidden, topk_weights, unique_expert_ids, csr_offsets, sorted_tok_slot, w2_q, w2_s, cb_u8, s_sg, n_uniq, t_base, t_end, p.topk, p.latent_dim, p.hidden_dim, out_d0, r1, r2, r3, n_chunks, row_bytes, row_scales, p.group_shift, sg, lane);\n\
                 }} else {{\n\
                     laminar_t16_metal::t16_w2_multi_4rows_rot<{k_bits}u, 0u>(expert_hidden, topk_weights, unique_expert_ids, csr_offsets, sorted_tok_slot, w2_q, w2_s, cb_u8, s_sg, n_uniq, t_base, t_end, p.topk, p.latent_dim, p.hidden_dim, out_d0, r1, r2, r3, n_chunks, row_bytes, row_scales, p.group_shift, sg, lane);\n\
                 }}"
        )
    } else {
        format!(
            "        if (lut_mode == 4u) {{\n\
                     laminar_t16_metal::t16_w2_multi_4rows_rot<{k_bits}u, 4u>(expert_hidden, topk_weights, unique_expert_ids, csr_offsets, sorted_tok_slot, w2_q, w2_s, cb_u8, s_sg, n_uniq, t_base, t_end, p.topk, p.latent_dim, p.hidden_dim, out_d0, r1, r2, r3, n_chunks, row_bytes, row_scales, p.group_shift, sg, lane);\n\
                 }} else if (lut_mode == 3u) {{\n\
                     laminar_t16_metal::t16_w2_multi_4rows_rot<{k_bits}u, 3u>(expert_hidden, topk_weights, unique_expert_ids, csr_offsets, sorted_tok_slot, w2_q, w2_s, cb_u8, s_sg, n_uniq, t_base, t_end, p.topk, p.latent_dim, p.hidden_dim, out_d0, r1, r2, r3, n_chunks, row_bytes, row_scales, p.group_shift, sg, lane);\n\
                 }} else if (lut_mode == 1u) {{\n\
                     laminar_t16_metal::t16_w2_multi_4rows_rot<{k_bits}u, 1u>(expert_hidden, topk_weights, unique_expert_ids, csr_offsets, sorted_tok_slot, w2_q, w2_s, cb_u8, s_sg, n_uniq, t_base, t_end, p.topk, p.latent_dim, p.hidden_dim, out_d0, r1, r2, r3, n_chunks, row_bytes, row_scales, p.group_shift, sg, lane);\n\
                 }} else {{\n\
                     laminar_t16_metal::t16_w2_multi_4rows_rot<{k_bits}u, 0u>(expert_hidden, topk_weights, unique_expert_ids, csr_offsets, sorted_tok_slot, w2_q, w2_s, cb_u8, s_sg, n_uniq, t_base, t_end, p.topk, p.latent_dim, p.hidden_dim, out_d0, r1, r2, r3, n_chunks, row_bytes, row_scales, p.group_shift, sg, lane);\n\
                 }}"
        )
    };
    let _ = writeln!(
        out,
        "\n// T16 (K={k_bits}, S=10, {ch_bytes}B/256w) Metal CSR Multi-Token (split-u 4-row/sg + T_TILE=4) 0-Atomic W2+Combine\n\
         kernel void {sym}(\n\
             {sig}\n\
         ) {{\n\
             (void)tid;\n\
             uint t_base = tgid.y * 8u;\n\
             if (t_base >= p.num_tokens || p.topk == 0u) return;\n\
             uint out_d0 = tgid.x * 4u;\n\
             if (out_d0 >= p.latent_dim) return;\n\
             uint n_rows = min(4u, p.latent_dim - out_d0);\n\
             uint r1 = (n_rows > 1u) ? 1u : 0u;\n\
             uint r2 = (n_rows > 2u) ? 2u : 0u;\n\
             uint r3 = (n_rows > 3u) ? 3u : 0u;\n\
             uint n_uniq = num_unique_out[0];\n\
             uint n_chunks = p.hidden_dim >> 8u;\n\
             uint row_bytes = n_chunks * {ch_bytes}u;\n\
             uint row_scales = p.hidden_dim >> (p.group_shift & 0x1fffffffu);\n\
             uint lut_mode = laminar_t16_metal::t16_detect_lut_mode<{k_bits}u>(cb_u8);\n\
             threadgroup float s_out[128];\n\
             if (p.num_tokens == 1u) {{\n\
                 float4 part;\n\
                 if (p.pre_rotated != 0u) {{\n\
         {t1_prerot_dispatch}\n\
                 }} else {{\n\
         {t1_rot_dispatch}\n\
                 }}\n\
                 if (lane == 0u) {{\n\
                     s_out[sg * 4u + 0u] = part.x;\n\
                     s_out[sg * 4u + 1u] = part.y;\n\
                     s_out[sg * 4u + 2u] = part.z;\n\
                     s_out[sg * 4u + 3u] = part.w;\n\
                 }}\n\
                 threadgroup_barrier(mem_flags::mem_threadgroup);\n\
                 if (sg == 0u && lane < n_rows) {{\n\
                     float sum = s_out[lane] + s_out[4u + lane] + s_out[8u + lane] + s_out[12u + lane];\n\
                     latent_out[ulong(out_d0 + lane)] = bfloat(sum);\n\
                 }}\n\
                 return;\n\
             }}\n\
             uint tc = min(8u, p.num_tokens - t_base);\n\
             uint t_end = t_base + tc;\n\
             threadgroup float* s_sg = s_out + sg * 32u;\n\
             s_sg[lane] = 0.0f;\n\
             simdgroup_barrier(mem_flags::mem_threadgroup);\n\
             if (p.pre_rotated != 0u) {{\n\
         {multi_prerot_dispatch}\n\
             }} else {{\n\
         {multi_rot_dispatch}\n\
             }}\n\
             threadgroup_barrier(mem_flags::mem_threadgroup);\n\
             if (sg < n_rows && lane < tc) {{\n\
                 uint off = sg * 8u + lane;\n\
                 float sum = s_out[off] + s_out[32u + off] + s_out[64u + off] + s_out[96u + off];\n\
                 latent_out[ulong(t_base + lane) * ulong(p.latent_dim) + ulong(out_d0 + sg)] = bfloat(sum);\n\
             }}\n\
         }}"
    );
    [
        u32::try_from(hidden_dim.div_ceil(4)).unwrap_or(1).max(1),
        1,
        1,
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dsl::scalar_codec::f64_to_f16;

    #[test]
    fn t16_metal_i8_to_f16_exact_for_all_256_values() {
        for v in i8::MIN..=i8::MAX {
            assert_eq!(
                i8_to_f16_bits(v),
                f64_to_f16(f64::from(v)),
                "f16 mismatch for i8={v}"
            );
        }
    }

    #[test]
    fn t16_metal_lut_bytes_layout_and_values_k2_to_k8() {
        let expected_sizes: [(u32, u32, usize); 7] = [
            (2, T16_METAL_QUAD_LUT_MAGIC, 16 + (1 << 13) * 8),
            (3, T16_METAL_QUAD_LUT_MAGIC, 16 + (1 << 14) * 8),
            (4, T16_METAL_PAIR_LUT_MAGIC, 16 + (1 << 12) * 4),
            (5, T16_METAL_PAIR_LUT_MAGIC, 16 + (1 << 12) * 4),
            (6, T16_METAL_PAIR_LUT_MAGIC, 16 + (1 << 13) * 4),
            (7, T16_METAL_PAIR_LUT_MAGIC, 16 + (1 << 13) * 4),
            (8, T16_METAL_PAIR_LUT_MAGIC, 16 + (1 << 14) * 4),
        ];
        for (k, exp_magic, exp_len) in expected_sizes {
            let lut = build_t16_metal_lut_bytes(k);
            assert_eq!(lut.len(), exp_len, "LUT byte len mismatch for K={k}");
            let magic = u32::from_le_bytes(lut[0..4].try_into().unwrap());
            let hdr_k = u32::from_le_bytes(lut[4..8].try_into().unwrap());
            assert_eq!(magic, exp_magic);
            assert_eq!(hdr_k, k);

            let k_lo = k / 2;
            if k <= 3 {
                for probe in [0usize, 1, 7, 1023, 4095, (1 << (10 + k + k_lo)) - 1] {
                    let off = 16 + probe * 8;
                    let u = probe as u32;
                    let got = [
                        u16::from_le_bytes(lut[off..off + 2].try_into().unwrap()),
                        u16::from_le_bytes(lut[off + 2..off + 4].try_into().unwrap()),
                        u16::from_le_bytes(lut[off + 4..off + 6].try_into().unwrap()),
                        u16::from_le_bytes(lut[off + 6..off + 8].try_into().unwrap()),
                    ];
                    let exp = [
                        i8_to_f16_bits(t16_decode_i8_const(u & 0x3FF)),
                        i8_to_f16_bits(t16_decode_i8_const((u >> k_lo) & 0x3FF)),
                        i8_to_f16_bits(t16_decode_i8_const((u >> k) & 0x3FF)),
                        i8_to_f16_bits(t16_decode_i8_const((u >> (k + k_lo)) & 0x3FF)),
                    ];
                    assert_eq!(got, exp, "Quad LUT mismatch at K={k} idx={probe}");
                }
            } else {
                for probe in [0usize, 1, 7, 1023, (1 << (10 + k_lo)) - 1] {
                    let off = 16 + probe * 4;
                    let u = probe as u32;
                    let got = [
                        u16::from_le_bytes(lut[off..off + 2].try_into().unwrap()),
                        u16::from_le_bytes(lut[off + 2..off + 4].try_into().unwrap()),
                    ];
                    let exp = [
                        i8_to_f16_bits(t16_decode_i8_const(u & 0x3FF)),
                        i8_to_f16_bits(t16_decode_i8_const((u >> k_lo) & 0x3FF)),
                    ];
                    assert_eq!(got, exp, "Pair LUT mismatch at K={k} idx={probe}");
                }
            }

            // Also verify Pair LUT builder for every K in 2..=8.
            let plut = build_t16_metal_pair_lut_bytes(k);
            assert_eq!(plut.len(), 16 + (1 << (10 + k_lo)) * 4);
            assert_eq!(
                u32::from_le_bytes(plut[0..4].try_into().unwrap()),
                T16_METAL_PAIR_LUT_MAGIC
            );

            // Verify S=10 Gaussian and S=12 Gaussian LUT headers and sizes.
            let glut = build_t16_metal_lut_bytes_gauss(k);
            assert_eq!(glut.len(), exp_len);
            assert_eq!(
                u32::from_le_bytes(glut[0..4].try_into().unwrap()),
                exp_magic
            );

            let p12 = build_t12_metal_pair_lut_bytes(k);
            assert_eq!(p12.len(), 16 + (1 << (12 + k_lo)) * 4);
            assert_eq!(
                u32::from_le_bytes(p12[0..4].try_into().unwrap()),
                T16_METAL_PAIR12_LUT_MAGIC
            );
            assert_eq!(u32::from_le_bytes(p12[4..8].try_into().unwrap()), k);
        }
        assert_eq!(build_t16_metal_pair_lut_8k_raw_bytes_gauss().len(), 8192);
        assert_eq!(build_t12_metal_pair_lut_32k_raw_bytes().len(), 32768);
    }
}
