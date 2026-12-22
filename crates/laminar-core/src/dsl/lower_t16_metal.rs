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

use super::lower_t16_cuda::{T16_MUL, T16_STATE_BITS};

/// Magic header word (`"T16Q"`, `0x5431_3651`) for Apple Silicon Metal Quad `half4` LUT at
/// `cb_u8 + 16` (`2^(10 + K + floor(K/2))` entries of `[f16; 4]`, for `K in {2, 3}`).
pub const T16_METAL_QUAD_LUT_MAGIC: u32 = 0x5431_3651;

/// Magic header word (`"T16P"`, `0x5431_3650`) for Apple Silicon Metal Pair `half2` LUT at
/// `cb_u8 + 16` (`2^(10 + floor(K/2))` entries of `[f16; 2]`, for all `K in 2..=8`).
pub const T16_METAL_PAIR_LUT_MAGIC: u32 = 0x5431_3650;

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
constant uint kT16QuadLutMagic = 0x54313651u;
constant uint kT16PairLutMagic = 0x54313650u;

template <uint K_TOTAL>
inline uint t16_detect_lut_mode(device const uchar* cb_u8) {
    if (cb_u8 == nullptr) return 0u;
    uint magic = *(device const uint*)cb_u8;
    if (K_TOTAL <= 3u && magic == kT16QuadLutMagic) {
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
    if (K_TOTAL <= 6u) {
        constexpr uint kWords = 4u * K_TOTAL;
        uint bit_off = lane * (4u * K_TOTAL);
        uint w0 = bit_off >> 5u;
        uint w1 = (w0 + 1u == kWords) ? 0u : (w0 + 1u);
        uint sh = bit_off & 31u;
        ulong pair = (ulong(w32[w1]) << 32ul) | ulong(w32[w0]);
        uint w = uint(pair >> sh);
        win0 = w;
        win1 = w >> (2u * K_TOTAL);
    } else if (K_TOTAL == 7u) {
        constexpr uint kWords = 28u;
        uint bit_off = lane * 28u;
        uint w0 = bit_off >> 5u;
        uint w1 = (w0 + 1u == kWords) ? 0u : (w0 + 1u);
        uint sh = bit_off & 31u;
        ulong raw64 = ((ulong(w32[w1]) << 32ul) | ulong(w32[w0])) >> sh;
        win0 = uint(raw64);
        win1 = uint(raw64 >> 14u);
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
    if (LUT_MODE == 2u && K_TOTAL <= 3u) {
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
    device const half* gs_ptr,
    device const uchar* uq_ptr,
    device const half* us_ptr,
    device const uchar* cb_u8,
    uint n_chunks,
    uint group_shift,
    uint pre_rotated,
    uint lane,
    thread float& ag_out,
    thread float& au_out
) {
    constexpr ulong kChBytes = 16ul * ulong(K_TOTAL);
    float ag = 0.0f;
    float au = 0.0f;
    if (pre_rotated != 0u) {
        for (uint ch = 0u; ch < n_chunks; ++ch) {
            uint c0 = ch << 8u;
            uint s_idx = (c0 + lane * 8u) >> group_shift;
            device const bfloat* xt = x_tok + c0;
            half4 x0 = half4(*(device const bfloat4*)(xt));
            half4 x1 = half4(*(device const bfloat4*)(xt + 4u));
            uint gw0, gw1;
            t16_s10_extract_pair<K_TOTAL>((device const uint*)(gq_ptr + ulong(ch) * kChBytes), lane, gw0, gw1);
            half4 wg0, wg1;
            t16_decode8_half4<K_TOTAL, LUT_MODE>(gw0, gw1, cb_u8, wg0, wg1);
            ag = fma(float(dot(wg0, x0) + dot(wg1, x1)), float(gs_ptr[s_idx]), ag);
            uint uw0, uw1;
            t16_s10_extract_pair<K_TOTAL>((device const uint*)(uq_ptr + ulong(ch) * kChBytes), lane, uw0, uw1);
            half4 wu0, wu1;
            t16_decode8_half4<K_TOTAL, LUT_MODE>(uw0, uw1, cb_u8, wu0, wu1);
            au = fma(float(dot(wu0, x0) + dot(wu1, x1)), float(us_ptr[s_idx]), au);
        }
    } else {
        for (uint ch = 0u; ch < n_chunks; ++ch) {
            uint c0 = ch << 8u;
            uint s_idx = (c0 + lane * 8u) >> group_shift;
            float4 x0, x1;
            t16_load_x_rot_f4(x_tok + c0, lane, x0, x1);
            uint gw0, gw1;
            t16_s10_extract_pair<K_TOTAL>((device const uint*)(gq_ptr + ulong(ch) * kChBytes), lane, gw0, gw1);
            half4 wg0, wg1;
            t16_decode8_half4<K_TOTAL, LUT_MODE>(gw0, gw1, cb_u8, wg0, wg1);
            ag = fma(dot(float4(wg0), x0) + dot(float4(wg1), x1), float(gs_ptr[s_idx]), ag);
            uint uw0, uw1;
            t16_s10_extract_pair<K_TOTAL>((device const uint*)(uq_ptr + ulong(ch) * kChBytes), lane, uw0, uw1);
            half4 wu0, wu1;
            t16_decode8_half4<K_TOTAL, LUT_MODE>(uw0, uw1, cb_u8, wu0, wu1);
            au = fma(dot(float4(wu0), x0) + dot(float4(wu1), x1), float(us_ptr[s_idx]), au);
        }
    }
    ag_out = ag;
    au_out = au;
}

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
    float gv = simd_sum(ag_v) * kT16InvRms;
    float uv = simd_sum(au_v) * kT16InvRms;
    if (lane == 0u) {
        if (swiglu_limit > 0.0f) { gv = min(gv, swiglu_limit); uv = clamp(uv, -swiglu_limit, swiglu_limit); }
        expert_hidden[ulong(ts_v) * ulong(inter_dim) + ulong(out_n)] = bfloat(::silu_f32(gv) * uv);
    }
}

template <uint K_TOTAL, uint LUT_MODE>
inline void t16_gate_up_multi_loop(
    device const bfloat* x,
    device const uint* sorted_tok_slot,
    device const uchar* gq_ptr,
    device const half* gs_ptr,
    device const uchar* uq_ptr,
    device const half* us_ptr,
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
    constexpr ulong kChBytes = 16ul * ulong(K_TOTAL);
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
        if (pre_rotated != 0u) {
            for (uint ch = 0u; ch < n_chunks; ++ch) {
                uint c0 = ch << 8u;
                uint s_idx = (c0 + lane * 8u) >> group_shift;
                float gsc = float(gs_ptr[s_idx]);
                float usc = float(us_ptr[s_idx]);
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
                if (bc >= 2u) {
                    half4 a0 = half4(*(device const bfloat4*)(x1p + c0));
                    half4 a1 = half4(*(device const bfloat4*)(x1p + c0 + 4u));
                    ag1 = fma(float(dot(wg0, a0) + dot(wg1, a1)), gsc, ag1);
                    au1 = fma(float(dot(wu0, a0) + dot(wu1, a1)), usc, au1);
                }
                if (bc >= 3u) {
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
        } else {
            for (uint ch = 0u; ch < n_chunks; ++ch) {
                uint c0 = ch << 8u;
                uint s_idx = (c0 + lane * 8u) >> group_shift;
                float gsc = float(gs_ptr[s_idx]);
                float usc = float(us_ptr[s_idx]);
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
        }
        t16_emit_swiglu_row(expert_hidden, ts0, inter_dim, out_n, swiglu_limit, ag0, au0, lane);
        if (bc >= 2u) t16_emit_swiglu_row(expert_hidden, ts1, inter_dim, out_n, swiglu_limit, ag1, au1, lane);
        if (bc >= 3u) t16_emit_swiglu_row(expert_hidden, ts2, inter_dim, out_n, swiglu_limit, ag2, au2, lane);
        if (bc >= 4u) t16_emit_swiglu_row(expert_hidden, ts3, inter_dim, out_n, swiglu_limit, ag3, au3, lane);
        idx += bc;
    }
}

template <uint K_TOTAL, uint LUT_MODE>
inline float t16_w2_single_acc_prerot(
    device const bfloat* h_tok,
    device const uchar* q_ptr,
    device const half* s_ptr,
    device const uchar* cb_u8,
    uint n_chunks,
    uint group_shift,
    uint lane
) {
    constexpr ulong kChBytes = 16ul * ulong(K_TOTAL);
    float acc = 0.0f;
    for (uint ch = 0u; ch < n_chunks; ++ch) {
        uint c0 = ch << 8u;
        uint s_idx = (c0 + lane * 8u) >> group_shift;
        device const bfloat* ht = h_tok + c0;
        half4 x0 = half4(*(device const bfloat4*)(ht));
        half4 x1 = half4(*(device const bfloat4*)(ht + 4u));
        uint w0, w1;
        t16_s10_extract_pair<K_TOTAL>((device const uint*)(q_ptr + ulong(ch) * kChBytes), lane, w0, w1);
        half4 wv0, wv1;
        t16_decode8_half4<K_TOTAL, LUT_MODE>(w0, w1, cb_u8, wv0, wv1);
        acc = fma(float(dot(wv0, x0) + dot(wv1, x1)), float(s_ptr[s_idx]), acc);
    }
    return acc;
}

template <uint K_TOTAL, uint LUT_MODE>
inline float t16_w2_single_acc_rot(
    device const bfloat* h_tok,
    device const uchar* q_ptr,
    device const half* s_ptr,
    device const uchar* cb_u8,
    uint n_chunks,
    uint group_shift,
    uint lane
) {
    constexpr ulong kChBytes = 16ul * ulong(K_TOTAL);
    float acc = 0.0f;
    for (uint ch = 0u; ch < n_chunks; ++ch) {
        uint c0 = ch << 8u;
        uint s_idx = (c0 + lane * 8u) >> group_shift;
        float4 x0, x1;
        t16_load_x_rot_f4(h_tok + c0, lane, x0, x1);
        uint w0, w1;
        t16_s10_extract_pair<K_TOTAL>((device const uint*)(q_ptr + ulong(ch) * kChBytes), lane, w0, w1);
        half4 wv0, wv1;
        t16_decode8_half4<K_TOTAL, LUT_MODE>(w0, w1, cb_u8, wv0, wv1);
        acc = fma(dot(float4(wv0), x0) + dot(float4(wv1), x1), float(s_ptr[s_idx]), acc);
    }
    return acc;
}

template <uint K_TOTAL, uint LUT_MODE>
inline float t16_w2_t1_loop(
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
    uint out_d,
    uint n_chunks,
    uint row_bytes,
    uint row_scales,
    uint group_shift,
    uint pre_rotated,
    uint lane
) {
    float total = 0.0f;
    if (pre_rotated != 0u) {
        for (uint u = 0u; u < n_uniq; ++u) {
            uint start = csr_offsets[u];
            uint end = csr_offsets[u + 1u];
            if (start >= end) continue;
            uint expert_id = unique_expert_ids[u];
            ulong expert_row = ulong(expert_id) * ulong(latent_dim) + ulong(out_d);
            device const uchar* q_ptr = w2_q + expert_row * ulong(row_bytes);
            device const half* s_ptr = w2_s + expert_row * ulong(row_scales);
            for (uint idx = start; idx < end; ++idx) {
                uint ts0 = sorted_tok_slot[idx];
                device const bfloat* h_tok = expert_hidden + ulong(ts0) * ulong(hidden_dim) + lane * 8u;
                float acc = t16_w2_single_acc_prerot<K_TOTAL, LUT_MODE>(h_tok, q_ptr, s_ptr, cb_u8, n_chunks, group_shift, lane);
                total = fma(acc, topk_weights[ts0], total);
            }
        }
    } else {
        for (uint u = 0u; u < n_uniq; ++u) {
            uint start = csr_offsets[u];
            uint end = csr_offsets[u + 1u];
            if (start >= end) continue;
            uint expert_id = unique_expert_ids[u];
            ulong expert_row = ulong(expert_id) * ulong(latent_dim) + ulong(out_d);
            device const uchar* q_ptr = w2_q + expert_row * ulong(row_bytes);
            device const half* s_ptr = w2_s + expert_row * ulong(row_scales);
            for (uint idx = start; idx < end; ++idx) {
                uint ts0 = sorted_tok_slot[idx];
                device const bfloat* h_tok = expert_hidden + ulong(ts0) * ulong(hidden_dim) + lane * 8u;
                float acc = t16_w2_single_acc_rot<K_TOTAL, LUT_MODE>(h_tok, q_ptr, s_ptr, cb_u8, n_chunks, group_shift, lane);
                total = fma(acc, topk_weights[ts0], total);
            }
        }
    }
    return simd_sum(total) * kT16InvRms;
}

template <uint K_TOTAL, uint LUT_MODE>
inline void t16_w2_multi_loop(
    device const bfloat* expert_hidden,
    device const float* topk_weights,
    device const uint* unique_expert_ids,
    device const uint* csr_offsets,
    device const uint* sorted_tok_slot,
    device const uchar* w2_q,
    device const half* w2_s,
    device const uchar* cb_u8,
    threadgroup float* s_row,
    uint n_uniq,
    uint t_base,
    uint t_end,
    uint topk,
    uint latent_dim,
    uint hidden_dim,
    uint out_d,
    uint n_chunks,
    uint row_bytes,
    uint row_scales,
    uint group_shift,
    uint pre_rotated,
    uint lane
) {
    constexpr ulong kChBytes = 16ul * ulong(K_TOTAL);
    for (uint u = 0u; u < n_uniq; ++u) {
        uint expert_id = unique_expert_ids[u];
        uint start = csr_offsets[u];
        uint end = csr_offsets[u + 1u];
        ulong expert_row = ulong(expert_id) * ulong(latent_dim) + ulong(out_d);
        device const uchar* q_ptr = w2_q + expert_row * ulong(row_bytes);
        device const half* s_ptr = w2_s + expert_row * ulong(row_scales);
        uint idx = start;
        while (idx < end) {
            uint ts0 = 0u, ts1 = 0u, ts2 = 0u, ts3 = 0u;
            uint lt0 = 0u, lt1 = 0u, lt2 = 0u, lt3 = 0u;
            uint bc = 0u;
            while (idx < end && bc < 4u) {
                uint tsv = sorted_tok_slot[idx++];
                uint tok = tsv / topk;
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
            if (bc == 1u) {
                device const bfloat* h0 = expert_hidden + ulong(ts0) * ulong(hidden_dim) + lane * 8u;
                float acc = (pre_rotated != 0u)
                    ? t16_w2_single_acc_prerot<K_TOTAL, LUT_MODE>(h0, q_ptr, s_ptr, cb_u8, n_chunks, group_shift, lane)
                    : t16_w2_single_acc_rot<K_TOTAL, LUT_MODE>(h0, q_ptr, s_ptr, cb_u8, n_chunks, group_shift, lane);
                float v = simd_sum(acc) * kT16InvRms;
                if (lane == 0u) s_row[lt0] = fma(v, topk_weights[ts0], s_row[lt0]);
                continue;
            }
            device const bfloat* h0 = expert_hidden + ulong(ts0) * ulong(hidden_dim) + lane * 8u;
            device const bfloat* h1 = expert_hidden + ulong(ts1) * ulong(hidden_dim) + lane * 8u;
            device const bfloat* h2 = (bc >= 3u) ? (expert_hidden + ulong(ts2) * ulong(hidden_dim) + lane * 8u) : h0;
            device const bfloat* h3 = (bc >= 4u) ? (expert_hidden + ulong(ts3) * ulong(hidden_dim) + lane * 8u) : h0;
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            if (pre_rotated != 0u) {
                for (uint ch = 0u; ch < n_chunks; ++ch) {
                    uint c0 = ch << 8u;
                    uint s_idx = (c0 + lane * 8u) >> group_shift;
                    float sc = float(s_ptr[s_idx]);
                    uint w0, w1;
                    t16_s10_extract_pair<K_TOTAL>((device const uint*)(q_ptr + ulong(ch) * kChBytes), lane, w0, w1);
                    half4 wv0, wv1;
                    t16_decode8_half4<K_TOTAL, LUT_MODE>(w0, w1, cb_u8, wv0, wv1);
                    {
                        half4 x0 = half4(*(device const bfloat4*)(h0 + c0));
                        half4 x1 = half4(*(device const bfloat4*)(h0 + c0 + 4u));
                        a0 = fma(float(dot(wv0, x0) + dot(wv1, x1)), sc, a0);
                    }
                    {
                        half4 x0 = half4(*(device const bfloat4*)(h1 + c0));
                        half4 x1 = half4(*(device const bfloat4*)(h1 + c0 + 4u));
                        a1 = fma(float(dot(wv0, x0) + dot(wv1, x1)), sc, a1);
                    }
                    if (bc >= 3u) {
                        half4 x0 = half4(*(device const bfloat4*)(h2 + c0));
                        half4 x1 = half4(*(device const bfloat4*)(h2 + c0 + 4u));
                        a2 = fma(float(dot(wv0, x0) + dot(wv1, x1)), sc, a2);
                    }
                    if (bc >= 4u) {
                        half4 x0 = half4(*(device const bfloat4*)(h3 + c0));
                        half4 x1 = half4(*(device const bfloat4*)(h3 + c0 + 4u));
                        a3 = fma(float(dot(wv0, x0) + dot(wv1, x1)), sc, a3);
                    }
                }
            } else {
                for (uint ch = 0u; ch < n_chunks; ++ch) {
                    uint c0 = ch << 8u;
                    uint s_idx = (c0 + lane * 8u) >> group_shift;
                    float sc = float(s_ptr[s_idx]);
                    uint w0, w1;
                    t16_s10_extract_pair<K_TOTAL>((device const uint*)(q_ptr + ulong(ch) * kChBytes), lane, w0, w1);
                    half4 wv0, wv1;
                    t16_decode8_half4<K_TOTAL, LUT_MODE>(w0, w1, cb_u8, wv0, wv1);
                    float4 fw0 = float4(wv0), fw1 = float4(wv1);
                    {
                        float4 x0, x1;
                        t16_load_x_rot_f4(h0 + c0, lane, x0, x1);
                        a0 = fma(dot(fw0, x0) + dot(fw1, x1), sc, a0);
                    }
                    {
                        float4 x0, x1;
                        t16_load_x_rot_f4(h1 + c0, lane, x0, x1);
                        a1 = fma(dot(fw0, x0) + dot(fw1, x1), sc, a1);
                    }
                    if (bc >= 3u) {
                        float4 x0, x1;
                        t16_load_x_rot_f4(h2 + c0, lane, x0, x1);
                        a2 = fma(dot(fw0, x0) + dot(fw1, x1), sc, a2);
                    }
                    if (bc >= 4u) {
                        float4 x0, x1;
                        t16_load_x_rot_f4(h3 + c0, lane, x0, x1);
                        a3 = fma(dot(fw0, x0) + dot(fw1, x1), sc, a3);
                    }
                }
            }
            float v0 = simd_sum(a0) * kT16InvRms;
            float v1 = simd_sum(a1) * kT16InvRms;
            float v2 = (bc >= 3u) ? (simd_sum(a2) * kT16InvRms) : 0.0f;
            float v3 = (bc >= 4u) ? (simd_sum(a3) * kT16InvRms) : 0.0f;
            if (lane == 0u) {
                s_row[lt0] = fma(v0, topk_weights[ts0], s_row[lt0]);
                s_row[lt1] = fma(v1, topk_weights[ts1], s_row[lt1]);
                if (bc >= 3u) s_row[lt2] = fma(v2, topk_weights[ts2], s_row[lt2]);
                if (bc >= 4u) s_row[lt3] = fma(v3, topk_weights[ts3], s_row[lt3]);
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
            "        if (lut_mode == 2u) {{\n\
                     laminar_t16_metal::t16_gate_up_single_acc<{k_bits}u, 2u>(x_tok, gq_ptr, gs_ptr, uq_ptr, us_ptr, cb_u8, n_chunks, p.group_shift, p.pre_rotated, lane, ag, au);\n\
                 }} else if (lut_mode == 1u) {{\n\
                     laminar_t16_metal::t16_gate_up_single_acc<{k_bits}u, 1u>(x_tok, gq_ptr, gs_ptr, uq_ptr, us_ptr, cb_u8, n_chunks, p.group_shift, p.pre_rotated, lane, ag, au);\n\
                 }} else {{\n\
                     laminar_t16_metal::t16_gate_up_single_acc<{k_bits}u, 0u>(x_tok, gq_ptr, gs_ptr, uq_ptr, us_ptr, cb_u8, n_chunks, p.group_shift, p.pre_rotated, lane, ag, au);\n\
                 }}"
        )
    } else {
        format!(
            "        if (lut_mode == 1u) {{\n\
                     laminar_t16_metal::t16_gate_up_single_acc<{k_bits}u, 1u>(x_tok, gq_ptr, gs_ptr, uq_ptr, us_ptr, cb_u8, n_chunks, p.group_shift, p.pre_rotated, lane, ag, au);\n\
                 }} else {{\n\
                     laminar_t16_metal::t16_gate_up_single_acc<{k_bits}u, 0u>(x_tok, gq_ptr, gs_ptr, uq_ptr, us_ptr, cb_u8, n_chunks, p.group_shift, p.pre_rotated, lane, ag, au);\n\
                 }}"
        )
    };
    let multi_dispatch = if k_bits <= 3 {
        format!(
            "    if (lut_mode == 2u) {{\n\
                     laminar_t16_metal::t16_gate_up_multi_loop<{k_bits}u, 2u>(x, sorted_tok_slot, gq_ptr, gs_ptr, uq_ptr, us_ptr, cb_u8, expert_hidden, start, end, p.topk, p.hidden_dim, p.inter_dim, out_n, n_chunks, p.group_shift, p.swiglu_limit, p.pre_rotated, lane);\n\
                 }} else if (lut_mode == 1u) {{\n\
                     laminar_t16_metal::t16_gate_up_multi_loop<{k_bits}u, 1u>(x, sorted_tok_slot, gq_ptr, gs_ptr, uq_ptr, us_ptr, cb_u8, expert_hidden, start, end, p.topk, p.hidden_dim, p.inter_dim, out_n, n_chunks, p.group_shift, p.swiglu_limit, p.pre_rotated, lane);\n\
                 }} else {{\n\
                     laminar_t16_metal::t16_gate_up_multi_loop<{k_bits}u, 0u>(x, sorted_tok_slot, gq_ptr, gs_ptr, uq_ptr, us_ptr, cb_u8, expert_hidden, start, end, p.topk, p.hidden_dim, p.inter_dim, out_n, n_chunks, p.group_shift, p.swiglu_limit, p.pre_rotated, lane);\n\
                 }}"
        )
    } else {
        format!(
            "    if (lut_mode == 1u) {{\n\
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
             uint row_scales = p.hidden_dim >> p.group_shift;\n\
             ulong expert_row = ulong(expert_id) * ulong(p.inter_dim) + ulong(out_n);\n\
             device const uchar* gq_ptr = w_gate_q + expert_row * ulong(row_bytes);\n\
             device const half* gs_ptr = w_gate_s + expert_row * ulong(row_scales);\n\
             device const uchar* uq_ptr = w_up_q + expert_row * ulong(row_bytes);\n\
             device const half* us_ptr = w_up_s + expert_row * ulong(row_scales);\n\
             uint lut_mode = laminar_t16_metal::t16_detect_lut_mode<{k_bits}u>(cb_u8);\n\
             if (start + 1u == end) {{\n\
                 uint ts0 = sorted_tok_slot[start];\n\
                 device const bfloat* x_tok = x + ulong(ts0 / p.topk) * ulong(p.hidden_dim) + lane * 8u;\n\
                 float ag = 0.0f;\n\
                 float au = 0.0f;\n\
         {single_dispatch}\n\
                 float gv = simd_sum(ag) * laminar_t16_metal::kT16InvRms;\n\
                 float uv = simd_sum(au) * laminar_t16_metal::kT16InvRms;\n\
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

/// Emits an Apple Silicon Metal 0-atomic deterministic CSR multi-token (`T == 1` low-register
/// fast path + unrolled `T_TILE=4` weight-reuse) W2+Combine kernel for `T16` (`S=10`,
/// `MUL=0x9597`, `k_bits in 2..=8`).
///
/// Exact ABI match to `laminar_moe_qtip_v2_k*_w2_combine_csr` on Metal.
#[cfg(feature = "backend-metal")]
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
    let t1_dispatch = if k_bits <= 3 {
        format!(
            "        if (lut_mode == 2u) {{\n\
                     total = laminar_t16_metal::t16_w2_t1_loop<{k_bits}u, 2u>(expert_hidden, topk_weights, unique_expert_ids, csr_offsets, sorted_tok_slot, w2_q, w2_s, cb_u8, n_uniq, p.latent_dim, p.hidden_dim, out_d, n_chunks, row_bytes, row_scales, p.group_shift, p.pre_rotated, lane);\n\
                 }} else if (lut_mode == 1u) {{\n\
                     total = laminar_t16_metal::t16_w2_t1_loop<{k_bits}u, 1u>(expert_hidden, topk_weights, unique_expert_ids, csr_offsets, sorted_tok_slot, w2_q, w2_s, cb_u8, n_uniq, p.latent_dim, p.hidden_dim, out_d, n_chunks, row_bytes, row_scales, p.group_shift, p.pre_rotated, lane);\n\
                 }} else {{\n\
                     total = laminar_t16_metal::t16_w2_t1_loop<{k_bits}u, 0u>(expert_hidden, topk_weights, unique_expert_ids, csr_offsets, sorted_tok_slot, w2_q, w2_s, cb_u8, n_uniq, p.latent_dim, p.hidden_dim, out_d, n_chunks, row_bytes, row_scales, p.group_shift, p.pre_rotated, lane);\n\
                 }}"
        )
    } else {
        format!(
            "        if (lut_mode == 1u) {{\n\
                     total = laminar_t16_metal::t16_w2_t1_loop<{k_bits}u, 1u>(expert_hidden, topk_weights, unique_expert_ids, csr_offsets, sorted_tok_slot, w2_q, w2_s, cb_u8, n_uniq, p.latent_dim, p.hidden_dim, out_d, n_chunks, row_bytes, row_scales, p.group_shift, p.pre_rotated, lane);\n\
                 }} else {{\n\
                     total = laminar_t16_metal::t16_w2_t1_loop<{k_bits}u, 0u>(expert_hidden, topk_weights, unique_expert_ids, csr_offsets, sorted_tok_slot, w2_q, w2_s, cb_u8, n_uniq, p.latent_dim, p.hidden_dim, out_d, n_chunks, row_bytes, row_scales, p.group_shift, p.pre_rotated, lane);\n\
                 }}"
        )
    };
    let multi_dispatch = if k_bits <= 3 {
        format!(
            "    if (lut_mode == 2u) {{\n\
                     laminar_t16_metal::t16_w2_multi_loop<{k_bits}u, 2u>(expert_hidden, topk_weights, unique_expert_ids, csr_offsets, sorted_tok_slot, w2_q, w2_s, cb_u8, s_tot[sg], n_uniq, t_base, t_end, p.topk, p.latent_dim, p.hidden_dim, out_d, n_chunks, row_bytes, row_scales, p.group_shift, p.pre_rotated, lane);\n\
                 }} else if (lut_mode == 1u) {{\n\
                     laminar_t16_metal::t16_w2_multi_loop<{k_bits}u, 1u>(expert_hidden, topk_weights, unique_expert_ids, csr_offsets, sorted_tok_slot, w2_q, w2_s, cb_u8, s_tot[sg], n_uniq, t_base, t_end, p.topk, p.latent_dim, p.hidden_dim, out_d, n_chunks, row_bytes, row_scales, p.group_shift, p.pre_rotated, lane);\n\
                 }} else {{\n\
                     laminar_t16_metal::t16_w2_multi_loop<{k_bits}u, 0u>(expert_hidden, topk_weights, unique_expert_ids, csr_offsets, sorted_tok_slot, w2_q, w2_s, cb_u8, s_tot[sg], n_uniq, t_base, t_end, p.topk, p.latent_dim, p.hidden_dim, out_d, n_chunks, row_bytes, row_scales, p.group_shift, p.pre_rotated, lane);\n\
                 }}"
        )
    } else {
        format!(
            "    if (lut_mode == 1u) {{\n\
                     laminar_t16_metal::t16_w2_multi_loop<{k_bits}u, 1u>(expert_hidden, topk_weights, unique_expert_ids, csr_offsets, sorted_tok_slot, w2_q, w2_s, cb_u8, s_tot[sg], n_uniq, t_base, t_end, p.topk, p.latent_dim, p.hidden_dim, out_d, n_chunks, row_bytes, row_scales, p.group_shift, p.pre_rotated, lane);\n\
                 }} else {{\n\
                     laminar_t16_metal::t16_w2_multi_loop<{k_bits}u, 0u>(expert_hidden, topk_weights, unique_expert_ids, csr_offsets, sorted_tok_slot, w2_q, w2_s, cb_u8, s_tot[sg], n_uniq, t_base, t_end, p.topk, p.latent_dim, p.hidden_dim, out_d, n_chunks, row_bytes, row_scales, p.group_shift, p.pre_rotated, lane);\n\
                 }}"
        )
    };
    let _ = writeln!(
        out,
        "\n// T16 (K={k_bits}, S=10, {ch_bytes}B/256w) Metal CSR Multi-Token (T==1 fast path + T_TILE=4) 0-Atomic W2+Combine\n\
         kernel void {sym}(\n\
             {sig}\n\
         ) {{\n\
             (void)tid;\n\
             uint t_base = tgid.y * 8u;\n\
             if (t_base >= p.num_tokens || p.topk == 0u) return;\n\
             uint out_d = tgid.x * 4u + sg;\n\
             if (out_d >= p.latent_dim) return;\n\
             uint n_uniq = num_unique_out[0];\n\
             uint n_chunks = p.hidden_dim >> 8u;\n\
             uint row_bytes = n_chunks * {ch_bytes}u;\n\
             uint row_scales = p.hidden_dim >> p.group_shift;\n\
             uint lut_mode = laminar_t16_metal::t16_detect_lut_mode<{k_bits}u>(cb_u8);\n\
             if (p.num_tokens == 1u) {{\n\
                 float total = 0.0f;\n\
         {t1_dispatch}\n\
                 if (lane == 0u) {{\n\
                     latent_out[ulong(out_d)] = bfloat(total);\n\
                 }}\n\
                 return;\n\
             }}\n\
             threadgroup float s_tot[4][8];\n\
             uint tc = min(8u, p.num_tokens - t_base);\n\
             uint t_end = t_base + tc;\n\
             if (lane < 8u) s_tot[sg][lane] = 0.0f;\n\
             simdgroup_barrier(mem_flags::mem_threadgroup);\n\
         {multi_dispatch}\n\
             simdgroup_barrier(mem_flags::mem_threadgroup);\n\
             if (lane < tc) {{\n\
                 latent_out[ulong(t_base + lane) * ulong(p.latent_dim) + ulong(out_d)] = bfloat(s_tot[sg][lane]);\n\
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
        }
    }
}
